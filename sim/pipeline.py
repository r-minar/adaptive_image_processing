"""Instrumented image-processing pipeline.

Wraps a list of (name, callable) stages in a runner that records
per-stage compute cost so each stage doesn't have to instrument
itself. Stages run sequentially on one thread; CPU totals are
computed by summation, which is correct only under that assumption.

Cost is measured along four axes:

- CPU time via time.process_time_ns(): insensitive to wall-clock
  jitter and other workloads on the machine.
- Peak Python heap via tracemalloc between reset_peak() calls.
  Python-only — native allocations inside OpenCV's C++ buffers
  don't show up here.
- Resident set size from /proc/self/statm at stage end. Counts
  both Python and native allocations, so it catches the OpenCV
  buffers tracemalloc misses. Linux is lazy about returning freed
  pages so per-stage RSS is monotonic non-decreasing within a run;
  the per-frame max is the effective footprint. On non-Linux
  platforms read_rss_kb falls back to the high-water mark from
  resource.getrusage.
- Analytical ops count: stages may expose an ops_count(shape)
  callable; missing one contributes 0 (lower bound). Useful as a
  hardware-independent companion to cpu_ms across machines.
"""

import os
import resource
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np


_PAGE_SIZE_KB = (os.sysconf("SC_PAGESIZE") / 1024
                 if hasattr(os, "sysconf") else 4.0)
_STATM_PATH = "/proc/self/statm"


def read_rss_kb() -> float:
    """
    Current resident set size of this process in kilobytes.

    Reads /proc/self/statm (a cheap ~100-byte pseudo-file) for the
    current RSS in pages, which counts both Python and native
    allocations resident in RAM. The second whitespace-separated field
    is the resident-page count; multiplying by the system page size (in
    KB) gives resident-set-size in KB.

    Falls back to resource.getrusage(RUSAGE_SELF).ru_maxrss on hosts
    where /proc/self/statm is not available. Note that ru_maxrss is the
    maximum RSS since process start (not the current RSS), so on such
    hosts per-stage deltas will be 0 once the high-water mark is
    established. The project's primary target is Linux (including WSL2),
    where /proc/self/statm is always present.
    """
    try:
        with open(_STATM_PATH, "r", encoding="ascii") as f:
            resident_pages = int(f.read().split()[1])
        return resident_pages * _PAGE_SIZE_KB
    except OSError:
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


@dataclass
class ComputeCost:
    """Cost one pipeline stage incurred on one image.

    py_peak_heap_kb counts only Python allocations (native OpenCV
    buffers don't show up); rss_kb at stage end catches those and
    is the right number for sizing a RAM budget. ops=0 means the
    stage has no analytical formula attached (e.g. blob detection).
    """
    cpu_ms: float
    py_peak_heap_kb: float
    rss_kb: float = 0.0
    ops: int = 0


@dataclass
class StepResult:
    """One stage's output image and its ComputeCost.

    The image is kept so callers (e.g. the video renderer) can
    inspect intermediates without re-running the stage.
    """
    name: str
    image: np.ndarray
    cost: ComputeCost


@dataclass
class PipelineResult:
    """Pipeline stage outputs + costs, plus the cost of blob detection.

    steps is in execution order; steps[-1] is the final processed
    image the observer consumes. detection_cost is measured outside
    Pipeline.run (so the image -> image contract of stages stays
    intact) but is reported here so cross-level budget comparisons
    can include the always-on detection pass — including the
    level-0 baseline, which has no stages but still pays detection.
    """
    steps: list[StepResult] = field(default_factory=list)
    detection_cost: ComputeCost | None = None

    @property
    def total_cpu_ms(self) -> float:
        """Sum of per-stage + detection CPU time (ms)."""
        total = sum(s.cost.cpu_ms for s in self.steps)
        if self.detection_cost is not None:
            total += self.detection_cost.cpu_ms
        return total

    @property
    def peak_py_heap_kb(self) -> float:
        """
        Tightest Python-heap requirement at any single stage (or the
        detector) during this frame.

        Using the max (not the sum) since tracemalloc resets between
        stages - stages don't accumulate heap, so the worst single stage
        is the heap budget you need to provision for.
        """
        peaks = [s.cost.py_peak_heap_kb for s in self.steps]
        if self.detection_cost is not None:
            peaks.append(self.detection_cost.py_peak_heap_kb)
        if not peaks:
            return 0.0
        return max(peaks)

    @property
    def peak_rss_kb(self) -> float:
        """
        Highest process RSS observed across stages + detector during
        this frame.

        Because Linux doesn't return freed pages eagerly, this is
        effectively the steady-state footprint the process grew to while
        running the pipeline - the number to compare against a
        deployment's RAM budget.
        """
        peaks = [s.cost.rss_kb for s in self.steps]
        if self.detection_cost is not None:
            peaks.append(self.detection_cost.rss_kb)
        if not peaks:
            return 0.0
        return max(peaks)

    @property
    def total_ops(self) -> int:
        """Sum of analytical ops across stages + detector.

        Detection contributes 0 (no closed-form estimate), so this is
        a lower bound when detection is involved.
        """
        total = sum(s.cost.ops for s in self.steps)
        if self.detection_cost is not None:
            total += self.detection_cost.ops
        return total

    def summary(self) -> str:
        """Human-readable per-stage cost table; RSS in MB, ops in megaops."""
        header = (f"{'Step':<25} {'CPU (ms)':>10} {'Py peak (KB)':>14} "
                  f"{'RSS (MB)':>10} {'Ops (M)':>10}")
        sep = "-" * len(header)
        lines = [header, sep]
        for s in self.steps:
            lines.append(f"{s.name:<25} {s.cost.cpu_ms:>10.3f} "
                         f"{s.cost.py_peak_heap_kb:>14.1f} "
                         f"{s.cost.rss_kb / 1024:>10.1f} "
                         f"{s.cost.ops / 1e6:>10.2f}")
        if self.detection_cost is not None:
            d = self.detection_cost
            lines.append(f"{'blob_detect':<25} {d.cpu_ms:>10.3f} "
                         f"{d.py_peak_heap_kb:>14.1f} "
                         f"{d.rss_kb / 1024:>10.1f} "
                         f"{d.ops / 1e6:>10.2f}")
        lines.append(sep)
        lines.append(f"{'TOTAL':<25} {self.total_cpu_ms:>10.3f} "
                     f"{'':>14} {self.peak_rss_kb / 1024:>10.1f} "
                     f"{self.total_ops / 1e6:>10.2f}")
        return "\n".join(lines)

    def save_images(self, out_dir: str | Path, prefix: str = "") -> None:
        """
        Write every stage's output image to out_dir.

        Each file is named {prefix}{i:02d}_{stage_name}.png where i is
        the stage index. The simulate loop uses this to dump per-step
        photos when output.photos_path is set - one PNG per stage per
        timestep.
        """

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, step in enumerate(self.steps):
            stem = f"{prefix}{i:02d}_{step.name}"
            cv2.imwrite(str(out_dir / f"{stem}.png"), step.image)


class Pipeline:
    """
    Runs a fixed sequence of (name, callable) stages on an image.

    The policy pre-builds one Pipeline per processing level so nothing
    is allocated on the hot path - run() just iterates a prebuilt list.

    The pipeline is stateless between runs except for any state stages
    choose to hold internally (e.g. sim.processing.TemporalAverage).
    """

    def __init__(self, steps: list[tuple[str, callable]]):
        """
        Store steps as-is; no validation.

        Each entry is a (name, fn) pair where fn is a unary callable
        that consumes an image and returns an image.
        """
        self._steps = steps

    def configure_sensor_model(self,
                               noise_a: float,
                               noise_b: float) -> None:
        """
        Push the live sensor noise model into any stage that uses it.

        Most stages are pure image transforms and ignore this. Stages
        that expose set_noise_model(noise_a, noise_b) - for example the
        generalized-Anscombe wrappers in sim.processing - receive the
        update so they stay aligned with the current camera settings.
        """
        for _, fn in self._steps:
            setter = getattr(fn, "set_noise_model", None)
            if setter is not None:
                setter(noise_a, noise_b)

    def run(self, image: np.ndarray) -> PipelineResult:
        """
        Run every stage on image, recording per-step cost.

        Starts tracemalloc once for the whole pipeline and calls
        reset_peak() between stages. Starting / stopping per-stage (the
        previous behavior) added enough setup cost to skew measurements
        for cheap stages like gaussian_denoise.

        The returned PipelineResult has steps populated but
        detection_cost left as None; the policy fills detection_cost in
        after running the blob detector on the final processed image.
        """
        result = PipelineResult()
        current = image.copy()
        # Guard against an existing tracemalloc session owned by the
        # caller: only start / stop *and* only reset_peak if we own the
        # session. Otherwise every pipeline stage would clobber the
        # caller's peak tracking. When we don't own it, skip per-stage
        # peak reset and report a zero heap delta - the caller's profile
        # still includes our allocations, just not broken out per stage.
        we_own = not tracemalloc.is_tracing()
        if we_own:
            tracemalloc.start()
        try:
            for name, fn in self._steps:
                if we_own:
                    tracemalloc.reset_peak()
                pre_shape = current.shape
                # process_time_ns: user + system CPU time, ns resolution.
                t0 = time.process_time_ns()
                current = fn(current)
                t1 = time.process_time_ns()

                if we_own:
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    peak_kb = peak_bytes / 1024
                else:
                    peak_kb = 0.0

                cpu_ms = (t1 - t0) / 1e6
                rss_kb = read_rss_kb()
                # ops_count is an optional attribute on each stage
                # callable (see sim.processing). Missing -> 0, which
                # surfaces in the summary as a visible "0.00 Mops" cell
                # rather than failing hard, since a new stage without a
                # formula shouldn't break runs.
                ops_fn = getattr(fn, "ops_count", None)
                ops = int(ops_fn(pre_shape)) if ops_fn is not None else 0

                result.steps.append(StepResult(name=name,
                                               image=current.copy(),
                                               cost=ComputeCost(cpu_ms=cpu_ms,
                                                                py_peak_heap_kb=peak_kb,
                                                                rss_kb=rss_kb, ops=ops)))
        finally:
            if we_own:
                tracemalloc.stop()
        return result
