# Adaptive Image-Processing Policy for Low-Light Robot Localization

## Abstract

This repository contains a 2-D simulation of a differential-drive robot that
localizes against a map of known point landmarks using a synthetic camera
operating at low signal-to-noise ratio (SNR). A particle filter (PF)
maintains a posterior over the robot pose; an adaptive policy escalates one
image-processing stage at a time (e.g. denoise -> contrast -> tone-mapping) when
position uncertainty exceeds a threshold, and de-escalates when it
sits well below. The objective is to quantify whether such a policy can
match the localization accuracy of a fixed full-pipeline baseline while
consuming less compute per step - a size, weight, and power (SWaP) framing
rather than a pure computer-vision one.

---

## I. Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the default experiment: adaptive policy + default config.
python3 run.py

# Pin the processing level (1..L_max = prefix of the configured pipeline;
# with the default config L_max = 2). Level 0 (raw image, no processing)
# is also accepted by run.py but excluded from the default comparison
# sweep below since the question is about *processing* baselines.
python3 run.py --mode 1
python3 run.py --mode 2

# Alternate configuration file.
python3 run.py --config path/to/my_config.json

# Multi-seed sweep across adaptive + all fixed levels.
python3 scripts/multirun.py
# Aggregate the resulting per-mode CSVs into Pareto / scatter / bar plots.
python3 scripts/pareto_plots.py --runs-dir output/monotonic --out-dir output/monotonic/pareto
```

`run.py` writes its outputs to the paths in the active config's
`output` block (default `configs/config.default.json` -> `output/...`).
`multirun.py` writes per-(seed, mode) CSVs under its `--out-root`
(default `output/monotonic/`). All output sinks are optional; see
Sec. XIV for the full layout.

Tested on Python 3.10+ (uses PEP 604 union syntax `int | None`).

---

## II. Symbols and Conventions

| Symbol       | Meaning                                                         |
| ------------ | --------------------------------------------------------------- |
| $x, y$       | Planar position in meters, world frame                          |
| $\theta$     | Heading in radians, world frame; wrapped to $(-\pi, \pi]$       |
| $\mathbf{p} = (x, y, \theta)$ | Full robot pose                                |
| $v$          | Commanded linear velocity (m/s)                                 |
| $\omega$     | Commanded angular velocity (rad/s)                              |
| $\Delta t$   | Simulation timestep (s)                                         |
| $\mathbf{m}_i$ | Position of landmark $i$ in the world frame, $\mathbf{m}_i \in \mathbb{R}^2$ |
| $r, \beta$   | Body-frame range and bearing of an observation                  |
| $\sigma_v, \sigma_\omega$ | Ground-truth motion noise std. devs.               |
| $\tilde\sigma_v, \tilde\sigma_\omega$ | Filter-assumed motion noise std. devs. |
| $\sigma_r, \sigma_\beta$ | Measurement noise std. devs. (range, bearing)       |
| $N$          | Particle count                                                  |
| $S$          | Pixels per meter in the sensor image (`SCALE = 20`)             |
| $L$          | Pipeline depth / current level (number of active stages, in $\{0, \ldots, L_\max\}$) |
| $\ell$       | Index of an individual pipeline stage, $\ell \in \{1, \ldots, L_\max\}$ (used in code/plot labels, not in the equations below) |
| $L_\max$     | Maximum pipeline depth, equal to `len(policy.pipeline)`         |

Coordinate frames:

- **World frame $W$:** Right-handed, $+x$ right, $+y$ up, $\theta = 0$ along $+x$.
- **Body frame $B$:** Centered on the robot, $+x$ forward, $+y$ left. The
  sensor image is rendered in $B$, so a pixel's offset from image center
  already encodes the landmark's body-frame position (with $+y_B$ mapping
  to $-y_\text{pixel}$ because pixel-$y$ grows downward).

A world-point $(w_x, w_y)$ maps into the body frame as

$$
\begin{bmatrix} b_x \\ b_y \end{bmatrix}
= \begin{bmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{bmatrix}
\begin{bmatrix} w_x - x \\ w_y - y \end{bmatrix}
$$

<div align="right"><sub>(1)</sub></div>

and is rendered at pixel $(c + S b_x, c - S b_y)$ where $c$ is the image
half-size.

---

## III. System Overview

```
+-----------------+
| configs/*.json  |
+------+----------+
       |
       v
+--------------+    +--------------------+    +-----------------+
|   run.py     |--->| sim/simulation.py  |--->| AdaptivePolicy  |
|    (CLI)     |    | setup() + simulate |    |  (sim/policy)   |
+--------------+    +--------+-----------+    +--------+--------+
                             |                         |
                             |                         v
                             |                 +-----------------+
                             |                 | ParticleFilter  |
                             |                 | (sim/particle)  |
                             |                 +--------+--------+
                             v                          ^
                     +----------------+                 | observations
                     | Image Pipeline |                 |
                     | (sim/pipeline, |                 |
                     | sim/processing)|                 |
                     +-------+--------+                 |
                             ^                          |
                             |                          |
                     +----------------+                 |
                     | SyntheticCamera|-----------------+
                     |  (sim/sensor)  |    extract_observations
                     +----------------+
```

Modules:

| Path                                                 | Purpose                                                           |
| ---------------------------------------------------- | ----------------------------------------------------------------- |
| [run.py](run.py)                                     | CLI entry point; parses args, loads config, invokes `setup`/`simulate` |
| [sim/config.py](sim/config.py)                       | Dataclass schema, JSON loader, validation                         |
| [sim/simulation.py](sim/simulation.py)               | `RobotState`/`Map`/motion model + `setup` and the per-step simulate loop |
| [sim/avoidance.py](sim/avoidance.py)                 | Simple potential-field obstacle avoidance                         |
| [sim/sensor.py](sim/sensor.py)                       | Sensor model, handles rendering, blob detection, data association |
| [sim/particle.py](sim/particle.py)                   | Particle filter                                                   |
| [sim/policy.py](sim/policy.py)                       | Hysteretic level policy, filter driver                            |
| [sim/pipeline.py](sim/pipeline.py)                   | Per-stage CPU/heap instrumentation                                |
| [sim/processing.py](sim/processing.py)               | Denoise / contrast / retinex / temporal average                   |
| [sim/visualization.py](sim/visualization.py)         | Image and video writers                                           |
| [scripts/multirun.py](scripts/multirun.py)           | Multi-seed sweep over adaptive + fixed levels 1..L_max; writes per-step CSVs per (seed, mode) |
| [scripts/pareto_plots.py](scripts/pareto_plots.py)   | Pareto / scatter / bar plots for CPU / RSS / ops vs RMSE across N runs |
| [scripts/benchmark_stages.py](scripts/benchmark_stages.py) | Per-stage CPU / heap / RSS / ops microbenchmark                |
| [scripts/analyze_two_runs.py](scripts/analyze_two_runs.py) | Cross-seed analysis of two runs (posterior consistency, detection-quality, Pareto) |

---

## IV. Assumptions and Limitations

**A1. Planar motion.** The robot lives in $\mathbb{R}^2$; all obstacles and
landmarks are 2-D. No roll or pitch. Valid for flat indoor floors; not
applicable to rough terrain or aerial vehicles.

**A2. Known landmark positions.** The map $\{\mathbf{m}_i\}$ is known
exactly at run time. The simulation is *localization*, not SLAM.

**A3. Known data association is *not* assumed.** Detected blobs are
associated to landmarks online by sensor-space Mahalanobis distance;
mis-associations are possible and are the dominant error source in
practice.

**A4. Velocity-motion model.** Pose evolves under additive Gaussian noise
on $v$ and $\omega$ only (Eq. 2). No acceleration model, no wheel slip, no
IMU.

**A5. Blob-centric camera model.** Landmarks render as bright filled circles
with a concentric ring, dimmed by a radial vignette (Sec. VII.A). Real
cameras have far more structured noise (rolling-shutter smear, demosaic
artifacts, heteroscedastic readout) than the shot-noise approximation in
Eq. 3.

**A6. Gaussian measurement model for the filter.** The filter treats
$(r, \beta)$ as independent Gaussian measurements. In reality the error
after blob detection is quantization-dominated (sub-pixel noise plus
centroid bias), so $\sigma_r$ and $\sigma_\beta$ in the config are
heuristic inflations, not measured values.

**A7. Axis-aligned rectangular obstacles.** No curves, ramps, or doors. The
obstacle model exists to constrain where the robot *and individual
particles* can live, not to test perception or obstacle avoidance robustness.

**A8. Particle-filter mono-modality in practice.** Although the PF can
represent multi-modal beliefs, the default prior is a narrow Gaussian
around the true start pose; the filter never globally re-localizes after
kidnapping.

**A9. Numerical steady-state floor.** At `SCALE = 20 px/m`, one pixel is
5 cm, so blob-center quantization alone puts a floor around 2-5 cm on
individual measurements. Over 1600 steps the filter reaches a mean
position error of ~0.5 m under the default config; this is the measurement
pipeline's limit, not the filter's. Bumping `sensor.img_size` raises
$S$ implicitly and shrinks this floor.

**A10. No loop-closure / revisit handling.** The robot is assumed to move
continuously; the filter has no mechanism to detect that it has returned
to a previously-seen pose, so any drift accumulated is only corrected by
the landmark observations themselves.

---

## V. World and Robot

The world is a rectangle $[0, W] \times [0, H]$ (default $20 \times 20$ m).
It contains:

- A set of $M$ point landmarks $\mathbf{m}_i \in \mathbb{R}^2$, $i = 1..M$,
  stored in [configs/config.default.json](configs/config.default.json).
- A list of axis-aligned rectangular obstacles
  $O_j = [x_\text{min}, x_\text{max}] \times [y_\text{min}, y_\text{max}]$.
- An **implicit perimeter**: [`_build_world`](sim/simulation.py)
  auto-generates four wall obstacles of thickness 20 cm along the four
  edges.

The robot's pose is $\mathbf{p} = (x, y, \theta)$. Its nominal commands
$(v, \omega)$ are constant (see `robot.v`, `robot.omega`), adjusted each
step by `avoid_obstacles` (Sec. XII).

---

## VI. Motion Model

### A. Equations

At each step the true pose evolves by midpoint-integrated
velocity-motion with additive Gaussian noise:

$$
\begin{aligned}
\hat v_k &= v_k + \varepsilon_v, \quad \varepsilon_v \sim \mathcal{N}(0, \sigma_v^2) \\
\hat\omega_k &= \omega_k + \varepsilon_\omega, \quad \varepsilon_\omega \sim \mathcal{N}(0, \sigma_\omega^2) \\
\theta_\text{mid} &= \theta_k + \tfrac{1}{2}\hat\omega_k \Delta t \\
x_{k+1} &= x_k + \hat v_k \cos(\theta_\text{mid})\,\Delta t \\
y_{k+1} &= y_k + \hat v_k \sin(\theta_\text{mid})\,\Delta t \\
\theta_{k+1} &= \theta_k + \hat\omega_k \Delta t
\end{aligned}
$$

<div align="right"><sub>(2)</sub></div>

implemented in
[`apply_motion`](sim/simulation.py) with `sigma_v = simulation.sigma_v`,
`sigma_omega = simulation.sigma_omega`.

The **filter's** predictive motion model (Sec. IX.C) shares Eq. 2
but uses `filter.sigma_v_predict` ($\tilde\sigma_v$) and
`filter.sigma_omega_predict` ($\tilde\sigma_\omega$), typically chosen
$\tilde\sigma > \sigma$ so the filter remains responsive to un-modeled
disturbances.

### B. Per-particle free-space projection

After dynamics, each particle's $(x, y)$ is **projected out of any
obstacle** it fell into, by iterative single-obstacle escape:

```
while inside some O_j:
    pick the nearest face of O_j
    slide to just outside that face (offset eps)
```

([`_project_xy_to_free_space`](sim/simulation.py)). This prevents particle mass from
accumulating in impossible regions between measurement updates.

---

## VII. Sensor Model

### A. Rendering

[`SyntheticCamera.render`](sim/sensor.py) produces an $s \times s$
(`sensor.img_size`) grayscale image in the robot body frame. The image
composes five layers:

1. **Floor.** Uniform intensity 70, with 1-meter grid lines at intensity
   50 (drawn as world-space line segments clipped by OpenCV, so they
   bend with rotation in body frame).
2. **Obstacles.** Axis-aligned rectangles filled at intensity 15.
3. **Landmarks.** For every landmark within `sensor.max_range`:
   a filled core of radius 5 px at intensity
   $b_i = 55 + 200(1 - d_i / r_\text{max})$, surrounded by a ring at
   radius 8 px with the same intensity. $d_i$ is the robot-landmark
   distance.
4. **Radial vignette.** Pixel-wise multiplicative falloff
   $V(u, v) = \exp(-((u - c)^2 + (v - c)^2)/(2 \sigma_\text{vig}^2))$
   with $\sigma_\text{vig} = r_\text{max} S / 2.15$ so brightness drops
   to ~10 % at `max_range`.
5. **Heteroscedastic Poissonian-Gaussian noise + saturation clipping.**
   Per-pixel additive Gaussian perturbation whose variance follows the
   clipped Poissonian-Gaussian model of Foi et al. (2008):

$$
\mathrm{var}(p_{uv}) = a\,p_{uv} + b, \qquad
p_{uv}^\text{out} = \mathrm{clip}\!\bigl(p_{uv} + \varepsilon_{uv},\, 0,\, 255\bigr),
\quad \varepsilon_{uv} \sim \mathcal{N}\!\bigl(0, a p_{uv} + b\bigr)
$$

<div align="right"><sub>(3)</sub></div>

where $a$ = `sensor.noise_a` is the shot-noise (Poissonian) slope -
variance per unit pixel intensity - and $b$ = `sensor.noise_b` is the
read-noise (Gaussian) variance floor. The `clip` reproduces sensor
saturation/under-exposure, which Foi et al. show materially changes
noise statistics near 0 and 255.

### B. Extraction

[`SyntheticCamera.extract_observations`](sim/sensor.py) runs OpenCV's
`SimpleBlobDetector` on the (possibly enhanced) image. For each keypoint
at pixel $(u, v)$:

$$
\begin{aligned}
b_x &= (u - c)/S, \qquad b_y = -(v - c)/S \\
r &= \sqrt{b_x^2 + b_y^2}, \qquad \beta = \mathrm{atan2}(b_y, b_x)
\end{aligned}
$$

<div align="right"><sub>(4)</sub></div>

These are the raw body-frame observations. Data association
(Sec. VIII) turns $\{(r_k, \beta_k)\}$ into the subset of
`Observation(landmark_id, beta, r)` records the filter consumes.

---

## VIII. Data Association

Two problems must be solved before the filter is useful:

1. **Rejection.** Some detections are sensor noise or overlapping blobs.
2. **Identification.** Among real detections, which landmark produced each?

### A. Predicted measurement per landmark

Given the current posterior mean $\hat{\mathbf{p}}$, each landmark has an
expected body-frame measurement

$$
\hat r_i = \|\mathbf{m}_i - \hat{\mathbf{p}}_{xy}\|, \qquad
\hat\beta_i = \mathrm{wrap}\!\bigl(\mathrm{atan2}(\Delta y_i, \Delta x_i) - \hat\theta\bigr)
$$

<div align="right"><sub>(5)</sub></div>

where $\Delta_i = \mathbf{m}_i - \hat{\mathbf{p}}_{xy}$ and
$\mathrm{wrap}(\cdot)$ normalizes an angle to $(-\pi, \pi]$.

### B. Cost matrix

For every detection $k$ and landmark $i$ the squared Mahalanobis sensor-space
cost is

$$
C_{ki} = \left(\frac{\mathrm{wrap}(\beta_k - \hat\beta_i)}{\sigma_\beta}\right)^2
       + \left(\frac{r_k - \hat r_i}{\sigma_r}\right)^2
$$

<div align="right"><sub>(6)</sub></div>

using `filter.sigma_bearing` ($\sigma_\beta$) and
`filter.sigma_distance` ($\sigma_r$) (the config stores the measurement
sigmas under `filter` because the particle filter shares them with the
data-association step). Landmarks with
$\hat r_i > r_\text{max}$ are masked by a large constant.

### C. Optimal assignment + gate

The assignment $\pi^\ast$ that minimizes $\sum_k C_{k, \pi(k)}$ over
1-to-1 pairings is solved with SciPy's
`scipy.optimize.linear_sum_assignment` (Hungarian algorithm). A pair
$(k, i)$ is accepted iff

$$
C_{k,i} \le \tau, \qquad \tau = 13.82 \approx \chi^2_{2,\,0.999}
$$

<div align="right"><sub>(7)</sub></div>

- the standard $\chi^2$ gate from multi-target tracking.
Rejected detections are dropped rather than associated to a "clutter"
bucket; rejected landmarks simply don't contribute to this step's update.

The overall scheme is a Global Nearest Neighbor (GNN) data-association
filter.


---

## IX. Particle Filter

[`sim/particle.py`](sim/particle.py) implements a sequential Monte Carlo filter,
structured along the lines of the [`pfilter`](https://github.com/johnhw/pfilter)
reference implementation.

### A. State

The filter maintains $N$ = `filter.n_particles` weighted samples
$\{(\mathbf{p}^{(n)}, w^{(n)})\}_{n=1}^N$, with
$\sum_n w^{(n)} = 1$ after every update.

### B. Initialization (prior)

Each particle is drawn independently as

$$
x^{(n)} \sim \mathcal{N}(x_0, \sigma_{xy}^2), \quad
y^{(n)} \sim \mathcal{N}(y_0, \sigma_{xy}^2), \quad
\theta^{(n)} \sim \mathcal{N}(\theta_0, \sigma_\theta^2)
$$

<div align="right"><sub>(8)</sub></div>

with $\sigma_{xy}$ = `filter.sigma_xy`,
$\sigma_\theta$ = `filter.sigma_theta`, and $w^{(n)} = 1/N$.

### C. Predict (`dynamics_fn`)

Each particle advances by Eq. 2 with independent noise draws and
$\sigma_v = \tilde\sigma_v$, $\sigma_\omega = \tilde\sigma_\omega$,
then gets free-space-projected.

### D. Measurement update (`internal_weight_fn`)

Given the associated observations $\{(i_m, \beta_m, r_m)\}$, the
per-particle log-weight is the sum of independent range/bearing Gaussians
plus an obstacle validity factor:

$$\log w^{(n)} \propto -\sum_m \left[ \frac{(\mathrm{wrap}(\beta_m - \hat\beta_{i_m}^{(n)}))^2}{2\sigma_\beta^2} + \frac{(r_m - \hat r_{i_m}^{(n)})^2}{2\sigma_r^2} \right] + \log \nu^{(n)}$$

<div align="right"><sub>(9)</sub></div>

where $\hat r^{(n)}, \hat\beta^{(n)}$ come from Eq. 5 evaluated at the
particle's own pose, and

$$
\nu^{(n)} = \begin{cases} 10^{-6} & \text{if } (x^{(n)}, y^{(n)}) \in \bigcup_j O_j \\ 1 & \text{otherwise} \end{cases}
$$

<div align="right"><sub>(10)</sub></div>

The log-weights are max-normalized before exponentiation for numerical
stability; the final weights are multiplied by the prior-step weights and
renormalized.

### E. Effective sample size and resampling

After weight normalization,

$$
N_\text{eff} = \frac{1}{N \sum_n (w^{(n)})^2} \in (0, 1]
$$

<div align="right"><sub>(11)</sub></div>

Resampling fires whenever $N_\text{eff} < \tau_\text{eff}$ with
$\tau_\text{eff}$ = `n_eff_threshold` (default 0.5, defined in
[sim/simulation.py](sim/simulation.py)). After resampling, all weights reset to $1/N$. The
default resampler is the single-offset systematic scheme
`resample` in [sim/particle.py](sim/particle.py) - $O(N)$ and
low-variance. A handful of alternatives (`systematic_resample`,
`stratified_resample`, `residual_resample`, `multinomial_resample`) are
defined in the same module and can be injected via
`ParticleFilter(resample_fn=...)`; none are used in the current
demo, but they're kept for downstream experimentation.

### F. Point estimate

The policy consumes the posterior mean

$$
\hat x = \sum_n w^{(n)} x^{(n)}, \qquad
\hat y = \sum_n w^{(n)} y^{(n)}, \qquad
\hat\theta = \mathrm{atan2}\!\left(\sum_n w^{(n)} \sin\theta^{(n)},\;
                                   \sum_n w^{(n)} \cos\theta^{(n)}\right)
$$

<div align="right"><sub>(12)</sub></div>

(circular mean for $\hat\theta$ to handle $\pm\pi$ wrap). The
$(\hat x, \hat y)$ returned by
[`_estimate_state`](sim/policy.py) is run through the same
free-space projection as the particles (Sec. VI.B), so the published
estimate always lands outside any obstacle. The trace of the
position covariance is

$$
U = \mathrm{Var}(x^{(n)};\,w) + \mathrm{Var}(y^{(n)};\,w)
$$

<div align="right"><sub>(13)</sub></div>

as the scalar uncertainty signal consumed by the adaptive policy
(Sec. X).

### G. Two-phase update per step

[`AdaptivePolicy.step`](sim/policy.py) invokes
`ParticleFilter.update` **twice** per timestep:

1. Motion-only: `dt > 0`, `observations=None` -> advances particles per Eq. 2.
2. Measurement-only: `dt = 0`, `observations=[...]` -> weights per Eq. 9.

This lets the policy read post-predict $U$ (Eq. 13) *before* deciding
what pipeline level to run, without conflating predict-step dispersion
with measurement-step contraction.


---

## X. Adaptive Image-Processing Policy

[`AdaptivePolicy`](sim/policy.py)
decides, each timestep, which prefix of the configured processing
pipeline to run. The pipeline is specified by name in
`policy.pipeline`; at level $L$ the first $L$ stages run (so
$L = 0$ is the raw image, $L = L_\max$ is the full pipeline).

### A. Hysteresis + dwell

The policy reads $U$ (Eq. 13) after the predict step. With:

- $\tau_\uparrow$ = `policy.uncertainty_threshold`
- $\rho_\downarrow$ = `policy.deescalate_ratio` in (0, 1]
- $D$ = `policy.dwell_steps` >= 1

it maintains two counters $a, b$ (above / below) and applies:

$$
\begin{aligned}
U > \tau_\uparrow &:\quad a \leftarrow a + 1,\ b \leftarrow 0;\quad
                       \text{if } a \ge D \text{ then } L \leftarrow L + 1,\ a \leftarrow 0 \\
U < \rho_\downarrow \tau_\uparrow \text{ and } L > 0 &:\quad b \leftarrow b + 1,\ a \leftarrow 0;\quad
                       \text{if } b \ge D \text{ then } L \leftarrow L - 1,\ b \leftarrow 0 \\
\text{otherwise} &:\quad a \leftarrow 0,\ b \leftarrow 0
\end{aligned}
$$

<div align="right"><sub>(14)</sub></div>

$L$ is clamped to $[0, L_\max]$. `--mode 1`..`L_\max` pins the level
and skips Eq. 14 entirely (used for fixed-level baselines).

### B. Default policy

With the values shipped in `configs/config.default.json`
($\tau_\uparrow = 1.2 \times 10^{-3}\,\text{m}^2$,
$\rho_\downarrow = 0.75$, $D = 4$), the filter's post-predict
position variance must exceed $1.2 \times 10^{-3}\,\text{m}^2$
(i.e. $\sqrt{U} \gtrsim 3.5\,\text{cm}$) for 4 consecutive steps
before the level rises, and stay below
$\rho_\downarrow \tau_\uparrow = 9.0 \times 10^{-4}\,\text{m}^2$
for 4 steps before it falls. Dwell dampens
oscillation in the level timeline that would otherwise flicker every
frame.

---

## XI. Image-Processing Pipeline

[sim/pipeline.py](sim/pipeline.py) instruments every stage with four
cost metrics, so budget comparisons across processing levels don't have
to trust a single number:

1. **CPU time** - `time.process_time_ns` (user + system CPU in
   nanoseconds), insensitive to wall-clock jitter from other workloads
   on the machine.
2. **Peak Python heap** - `tracemalloc` peak between stages. Catches
   Python-level allocations only; OpenCV's C++ buffers don't show up,
   so treat this as a floor rather than the full memory footprint.
3. **Resident set size (RSS)** - current process RSS read from
   `/proc/self/statm` at stage end. Counts Python *and* native
   (OpenCV/numpy) allocations resident in RAM, so it is the number to
   compare against a deployment's RAM budget. On Linux RSS does not
   return pages eagerly, so RSS within one frame is effectively
   monotonic non-decreasing; the per-frame max is the steady-state
   footprint.
4. **Analytical ops count** - hardware-independent estimate of scalar
   arithmetic operations derived from each stage's
   `ops_count(image_shape)` formula (see [sim/processing.py](sim/processing.py)).
   Reproducible across machines because it does not depend on CPU SIMD
   coverage, cache sizes, or thread count the way `cpu_ms` does.

Blob detection sits inside the sensor, not the pipeline, but its cost
(CPU, RSS, peak heap) is still recorded on the same `PipelineResult` so
budget comparisons across *every* processing level (including level 0,
where no pipeline stages run but detection still does) are honest.

Pre-built pipelines of length $1..L$ live inside the policy (Sec. X)
so no allocation happens on the hot path.

Stage registry ([sim/processing.py](sim/processing.py)). The adaptive
policy walks `policy.pipeline` from the active config (a configured
subset, typically 2-4 entries), not the full registry below. CPU is the
median of [scripts/benchmark_stages.py](scripts/benchmark_stages.py)
on a 512x512 sensor render at the default config (WSL2, single
thread). `Ops (M)` is the analytical `ops_count`. `Heap (KB)` is the
per-stage `tracemalloc` peak - Python allocations only, so it's a
floor (OpenCV's C++ buffers don't show up). `Rel.` is CPU normalized
to `gaussian_denoise`.

| Stage                  | Purpose                                       | CPU (ms) | Ops (M) | Heap (KB) | Rel.       |
| ---------------------- | --------------------------------------------- | -------: | ------: | --------: | ---------: |
| `black_level_subtract` | sensor pedestal subtract + clip               |     0.04 |     0.8 |     1,540 |       0.2x |
| `gaussian_denoise`     | separable Gaussian blur                       |     0.26 |     2.6 |       512 |       1.0x |
| `median_denoise`       | histogram-update median, outlier-preserving   |     0.16 |     6.5 |       512 |       0.6x |
| `bilateral_denoise`    | edge-preserving denoise                       |     1.44 |    26.2 |       512 |       5.5x |
| `guided_filter`        | He et al. 2010, edge-preserving, O(N) in radius |   1.84 |     8.9 |    11,520 |       7.0x |
| `wavelet_denoise`      | DWT + BayesShrink soft threshold              |     7.56 |    13.1 |     8,900 |        29x |
| `nl_means_denoise`     | non-local means (Gaussian noise)              |     82.9 |   5,665 |       512 |        317x |
| `bm3d_denoise`         | block-matching 3D filter (Gaussian noise)     |   20,271 |   5,671 |    24,850 |    ~77,000x |
| `bm3d_vst_denoise`     | GAT + BM3D + inverse GAT (Foi PG noise)       |   20,356 |   5,674 |    25,870 |    ~78,000x |
| `wavelet_vst_denoise`  | GAT + wavelet/BayesShrink + inverse GAT       |     8.14 |    16.2 |     9,920 |        31x |
| `anscombe_forward`     | generalized Anscombe transform (GAT)          |     0.21 |     1.3 |     4,350 |       0.8x |
| `anscombe_inverse`     | algebraic inverse GAT                         |     0.12 |     1.8 |     3,590 |       0.5x |
| `top_hat`              | white top-hat blob prefilter (morphological)  |     0.17 |    42.7 |       512 |       0.6x |
| `dog_filter`           | difference-of-Gaussians blob prefilter        |     0.65 |    15.2 |     6,400 |       2.5x |
| `gamma_correction`     | LUT brightness stretch                        |     0.16 |     0.3 |       512 |       0.6x |
| `histogram_equalize`   | global histogram equalization                 |     0.13 |     0.5 |       512 |       0.5x |
| `clahe`                | tile-based local contrast                     |     1.15 |     2.1 |       512 |       4.4x |
| `retinex`              | single-scale retinex (illumination norm.)     |     8.02 |    97.8 |     5,380 |        31x |
| `multi_scale_retinex`  | MSR over sigmas (15, 80, 250)                 |   103.0  |   1,090 |     6,400 |        394x |
| `temporal_average`     | EMA smoothing across frames                   |     0.05 |     1.3 |     1,540 |       0.2x |

Notes:

* `top_hat` (~0.6x Gaussian) directly enhances bright circular
  landmarks against the floor, which is exactly what the blob
  detector needs.
* `guided_filter` and `wavelet_denoise` sit between `bilateral`
  (~5.5x) and `nl_means` (~317x), filling the missing rungs.
  `wavelet_vst_denoise` bundles the GAT + wavelet + inverse-GAT
  sandwich into one stage - use it instead of the three-stage chain
  whenever the wavelet stage might land on a level boundary, since
  exposing `anscombe_forward` alone hands a float32 image to the
  uint8-only blob detector.
* `multi_scale_retinex` is at ~394x because the default sigmas reach
  250 px (Jobson et al.); shrinking the sigma set drops this fast.
* `nl_means_denoise` is ~317x `gaussian_denoise`, and `bm3d_*` adds
  another ~240x. BM3D scales super-linearly in pixel count, which is
  why [configs/config.bm3d_demo.json](configs/config.bm3d_demo.json)
  and the swap_demo config drop `img_size` to 256.
* The VST halves alone (`anscombe_forward`/`inverse`) are
  sub-millisecond; `bm3d_vst_denoise` is within a percent of
  `bm3d_denoise`, so the GAT cost is irrelevant next to BM3D.
* `temporal_average` and `black_level_subtract` are the cheapest
  (~0.2x Gaussian) and make good level-1 rungs.

The default policy chain is `[median_denoise, clahe]` - a deliberately
short monotonic pipeline for the varying-conditions experiment. Longer
chains that include `gamma_correction`, `histogram_equalize`, or
`retinex` stacked after CLAHE were empirically non-monotonic on this
sensor (the extra stages reshape landmark disks enough to break blob
detection), which makes the adaptive-vs-fixed Pareto question
ill-posed. The registry above still holds those stages for experiments
that want to probe that failure mode explicitly.

---

## XII. Obstacle Avoidance

[`avoid_obstacles`](sim/avoidance.py) applies a potential-field
correction to the nominal $(v, \omega)$ each step:

$$
\omega = \omega_\text{nom} + \sum_j k\,\Big(\tfrac{1}{d_j} - \tfrac{1}{d_\text{safe}}\Big)\,
         \big(\hat{\mathbf{h}} \times \hat{\mathbf{r}}_j\big)_z,
\qquad d_j < d_\text{safe}
$$

<div align="right"><sub>(15)</sub></div>

where:

- $d_j$ is the distance from the robot to the nearest point on $O_j$.
- $\hat{\mathbf{r}}_j$ is the unit vector from that point back toward the robot.
- $\hat{\mathbf{h}} = (\cos\theta, \sin\theta)$ is the heading direction.
- $k = 5$ and $d_\text{safe} = 1$ m.

Near-head-on cases (cross product ~ 0, dot < -0.8) break symmetry on
the sign of $\theta$. Linear speed is scaled as

$$v = v_\text{nom} \cdot \max\left(\frac{d_\text{min}}{d_\text{safe}},\ 0.15\right)$$

so the robot slows near walls but never fully stops.

---

## XIII. Experimental Configuration

`configs/config.default.json` is the current demo's config. All fields are
required unless marked optional; validation lives in
`sim/config.py:_validate_*`.

| Section        | Key                    | Units   | Example | Meaning                                    |
| -------------- | ---------------------- | ------- | ------- | ------------------------------------------ |
| `world`        | `width`, `height`      | m       | 20, 20  | Extent of the rectangular world            |
|                | `landmarks`            | m       | list    | Landmark positions $\mathbf{m}_i$          |
|                | `obstacles`            | m       | list    | Rectangular obstacles (4 floats each)      |
| `robot`        | `init_x/y/theta`       | m, rad  | 5, 5, 0 | Initial true pose $\mathbf{p}_0$           |
|                | `v`, `omega`           | m/s, rad/s | 1.0, 0.15 | Nominal commands                        |
| `sensor`       | `img_size`             | px      | 512     | Sensor image side length                   |
|                | `max_range`            | m       | 15      | Landmark visibility cutoff                 |
|                | `noise_a`              | DN^2/DN  | 35      | Shot-noise slope $a$ in Eq. 3 (constant baseline; overridden by `noise_a_schedule` if present) |
|                | `noise_b`              | DN^2     | 20      | Read-noise variance $b$ in Eq. 3           |
|                | `noise_a_schedule`     | list \| null | ramp | Optional ``[[step, noise_a], ...]`` waypoints; linearly interpolated within-run, overrides the scalar |
| `filter`       | `n_particles`          | -       | 500     | Particle count $N$                         |
|                | `sigma_xy`             | m       | 0.2     | Prior $\sigma$ on initial $x, y$           |
|                | `sigma_theta`          | rad     | 0.2     | Prior $\sigma$ on initial $\theta$         |
|                | `sigma_bearing`        | rad     | 0.15    | Measurement $\sigma_\beta$                 |
|                | `sigma_distance`       | m       | 0.40    | Measurement $\sigma_r$                     |
|                | `sigma_v_predict`      | m/s     | 0.02    | Filter-assumed $\tilde\sigma_v$ in Eq. 2   |
|                | `sigma_omega_predict`  | rad/s   | 0.01    | Filter-assumed $\tilde\sigma_\omega$       |
| `policy`       | `pipeline`             | -       | list    | Ordered stage names (Sec. XI)              |
|                | `uncertainty_threshold`| m^2      | 0.0012  | $\tau_\uparrow$ in Eq. 14                  |
|                | `deescalate_ratio`     | -       | 0.75    | $\rho_\downarrow$ in Eq. 14                |
|                | `dwell_steps`          | -       | 4       | $D$ in Eq. 14                              |
| `simulation`   | `steps`                | -       | 1600    | Number of timesteps                        |
|                | `dt`                   | s       | 0.1     | $\Delta t$ in Eq. 2                        |
|                | `sigma_v`              | m/s     | 0.01    | Ground-truth $\sigma_v$                    |
|                | `sigma_omega`          | rad/s   | 0.005   | Ground-truth $\sigma_\omega$               |
|                | `seed`                 | int \| null | 12  | `np.random` seed; null = nondeterministic   |
| `output`       | `videos[*]`            | list    | optional | Each entry: `fps`, `path`, `panels` (auto grid layout) |
|                | `photos_path`          | string  | optional | Per-step PNG directory; `{mode}` substituted |
|                | `csv_path`             | string  | optional | CSV output template; `{mode}` substituted  |

---

## XIV. Outputs

Three independent output sinks, all configured under `config.output`
and all optional - omit any field to disable that sink. Every path
supports the literal substring `{mode}` which is replaced with the CLI
mode tag (`adaptive`, `lvl1`, `lvl2`, ...; `lvl0` is also valid when
`run.py --mode 0` is invoked directly), so one config template can
serve every mode in a sweep.

### A. Videos - `output.videos[*]`

A list of video specs. Each entry writes one file via the auto-sized
`PanelVideo` writer in [sim/visualization.py](sim/visualization.py):

| Field     | Meaning                                                              |
| --------- | -------------------------------------------------------------------- |
| `fps`     | Frames per second.                                                   |
| `path`    | Output file; `{mode}` is substituted.                                |
| `panels`  | List of `{source, annotate, frame}` triples, tiled into a grid.      |

Per-panel fields:

- `source` - which image to show: `image` (noiseless), `sensor` (noisy
  render, Sec. VII), or `processed` (pipeline output at the current
  level; falls back to the sensor image when $L = 0$).
- `annotate` - `true` overlays the true + estimated paths, landmarks,
  obstacles, and heading arrow (Sec. III); adds a color-key legend row
  above the panel.
- `frame` - `world` for a stable world-aligned view, `body` for the
  robot-centric rotating view the filter actually consumes.

One panel -> 1x1 layout, $n$ panels -> the grid sized by
[`grid_dims`](sim/visualization.py) (favors landscape).

### B. Photos - `output.photos_path`

A **directory** (created if missing) of per-step PNG snapshots:

- `map.png` - a one-off top-down view of the complete world
  (every landmark, every obstacle, initial heading arrow), written
  once before the loop starts. Same sensor aesthetic as the `image`
  video source but sized to `world.width x world.height`, so nothing
  is clipped by `sensor.max_range`.
- `t{step:03d}_00_sensor.png` - the raw noisy sensor render for step
  `{step}`.
- `t{step:03d}_{i:02d}_{stage}.png` - the $i$-th pipeline stage output
  (only written when the policy is processing at level $L \ge i+1$;
  stage names match `policy.pipeline`).

### C. Metrics CSV - `output.csv_path`

When set, [`simulate`](sim/simulation.py) writes one row per timestep
with columns

```
t, seed, true_x, true_y, true_theta, est_x, est_y, est_theta,
uncertainty_pre, uncertainty_post, level, level_name,
obs_keypoints, obs_assigned, obs_rejected_gate, obs_unassigned,
obs_visible_landmarks, obs_visible_assigned, obs_missed_visible,
obs_false_assignments, obs_mean_assoc_cost,
cpu_ms, pipeline_cpu_ms, detection_cpu_ms,
peak_rss_kb, total_ops, noise_a
```

- `seed`: value of `simulation.seed` (or empty if unseeded). Constant for
  the whole run; included so paired sweeps can group rows by seed without
  having to re-read the config.
- `uncertainty_pre`: $U$ immediately after the predict step (the value the
  policy's hysteresis saw). Eq. 13.
- `uncertainty_post`: $U$ after the measurement update.
- `level`: $L$ effective this step (integer, 0 through $L_\max$).
- `level_name`: human-readable label for the level - `"raw"` at level 0,
  otherwise the `"+"`-joined names of the active pipeline stages in
  order, e.g. `"gaussian_denoise+median_denoise"` at level 2.
- `obs_keypoints`: raw `SimpleBlobDetector` detections this frame, before
  association.
- `obs_assigned`: detections accepted and associated to landmarks
  (post Hungarian + $\chi^2$ gate).
- `obs_rejected_gate`: detections paired by Hungarian but rejected by
  the $\chi^2$ gate (Eq. 7). High values suggest the filter's predicted
  measurement is drifting.
- `obs_unassigned`: detections left unmatched because Hungarian sent
  them to dummy columns (more detections than landmarks in range).
- `obs_visible_landmarks`: landmarks truly within `sensor.max_range`
  this frame (computed from the true state).
- `obs_visible_assigned`: of those, how many got correctly associated.
- `obs_missed_visible`: visible landmarks that no accepted association
  recovered. Detector miss.
- `obs_false_assignments`: accepted associations whose landmark was not
  truly visible. Filter / association failure rather than a detector
  miss.
- `obs_mean_assoc_cost`: mean squared Mahalanobis cost of accepted
  associations (Eq. 6), 0 when nothing was accepted.
- `cpu_ms`: total per-process CPU time for this step (sum of per-stage
  pipeline CPU + blob-detector CPU); see `pipeline_cpu_ms` /
  `detection_cpu_ms` below for the breakdown.
- `pipeline_cpu_ms`: CPU spent on the image-processing stages only.
  Monotonic in `level` (level $N$ runs strictly more stages than
  $N-1$).
- `detection_cpu_ms`: CPU spent in `extract_observations` (blob detect
  + Hungarian assignment). Not monotonic in `level`: noisy or
  contrast-stretched intermediate images can produce many spurious
  blob candidates and inflate detection cost.
- `peak_rss_kb`: highest process resident-set-size observed across the
  stages and the detector for this step. Counts both Python and native
  (OpenCV/numpy) allocations, so it is the honest memory footprint
  the process grew to.
- `total_ops`: sum of the analytical op counts across the executed stages
  for this step (hardware-independent; see Sec. XI). Detection is not
  counted because `SimpleBlobDetector`'s multi-threshold pipeline lacks
  a clean closed-form estimate; treat `total_ops` as a lower bound when
  comparing level 0 against deeper levels.
- `noise_a`: effective shot-noise slope used for this frame after applying
  any configured `noise_a_schedule`.

---

## XV. Multi-Seed Sweep + Pareto Aggregation

The sweep workflow is two stages:

1. **Generate** per-(seed, mode) per-step CSVs with
   [scripts/multirun.py](scripts/multirun.py).
2. **Aggregate** those CSVs into Pareto / scatter / bar plots with
   [scripts/pareto_plots.py](scripts/pareto_plots.py).

### A. Stage 1 - `multirun.py`

For each seed in a `--n-seeds`-long block (default 50,
`start_seed, start_seed+1, ..., start_seed+49`), runs `run.py` once
per mode in $\{\text{adaptive},\ 1,\ 2,\ \dots,\ L_\max\}$. Each run
writes its own per-step metrics CSV (Sec. XIV.C) to
`<out-root>/seed_<S>/<mode>.csv` - the layout
`scripts/pareto_plots.py --runs-dir` expects.

Pairing: each run inside one seed splits into two RNG streams. Sensor
noise and the true-state motion advance pull from
[SyntheticCamera.env_rng](sim/sensor.py), so the camera trajectory and
sensor frames are identical across every mode for that seed. The
particle filter pulls from `np.random` global, which diverges as soon
as resampling cadences differ - this is by design, since the PF's internal
behavior should reflect whichever mode is running.

```bash
python3 scripts/multirun.py
python3 scripts/multirun.py --config configs/config.heavy_rung.json --n-seeds 20
python3 scripts/multirun.py --start-seed 1000 --out-root output/heavy
```

### B. Stage 2 - `pareto_plots.py`

Reads all per-mode CSVs under `--runs-dir DIR` (or one or more
`--run DIR` arguments; can mix), then writes a `metrics.csv` and the
following PNGs under `--out-dir`:

- `pareto_<axis>.png` - per-mode mean +/- std across seeds, for
  `axis` in `{cpu, cpu_pipeline, cpu_detection, rss, ops}`.
- `scatter_<axis>.png` - one marker per (seed, mode); adaptive as a
  star, fixed-level modes as circles.
- `bar_cpu_stacked.png` - stacked bar per mode showing
  `pipeline_cpu_ms` + `detection_cpu_ms` summing to total CPU.
- `bar_cpu_grouped.png` - same data, grouped bars side by side, with
  per-run dots overlaid for variability.

Typical usage:

```bash
python3 scripts/pareto_plots.py --runs-dir output/monotonic --out-dir output/monotonic/pareto
python3 scripts/pareto_plots.py --run output/seed_42 --run output/seed_44 --out-dir output/pair
```

The `metrics.csv` aggregate has one row per (run, mode) with:
`run, mode, rmse_xy_m, mean_cpu_ms, mean_pipeline_cpu_ms,
mean_detection_cpu_ms, mean_rss_mb, mean_ops_M, mean_level`.

The split CPU axes (see Sec. XIV.C `pipeline_cpu_ms` /
`detection_cpu_ms` for the breakdown) let the Pareto question
(*does adaptive beat the fixed-level frontier on total cost?*) be
answered without the non-monotonic detector cost masking the
pipeline trend.

### C. Example: cross-seed analysis of two specific runs

[scripts/analyze_two_runs.py](scripts/analyze_two_runs.py) is a
deeper alternative to the Pareto sweep, scoped to *exactly two* run
folders. It produces posterior-consistency scatter, detection-quality
timelines, SNR-vs-level scatter (adaptive only), and per-mode paired
error traces. Use it when the question is "what's different between
these two specific seeds" rather than the across-seeds aggregate
`pareto_plots.py` answers.

---

## XVI. Reproducibility

Setting `simulation.seed` to an integer in $[0, 2^{32} - 1]$ fixes
both RNG streams for the whole run:

- `np.random` global is seeded in `run.py`, driving the particle
  filter (prior, predict noise, resampling).
- `SyntheticCamera.env_rng` is seeded inside `setup()`, driving
  sensor noise and the true-state motion advance.

[scripts/multirun.py](scripts/multirun.py) reuses the same seed
across every mode in one inner-loop pass before advancing; see
Sec. XV.A for the pairing semantics that produces.

---

## XVII. Troubleshooting

Quick lookup for common symptoms when tuning a new config. Assumes
you already have per-step CSV output enabled
(`output.csv_path`) - many of the fixes key off columns in that
file. Parameter references use the dotted path from
`configs/*.json`.

| Symptom                                                           | Likely fix                                                                                                          |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Filter loses track during the noise ramp                          | Lower `policy.uncertainty_threshold`, or raise the pipeline ceiling                                                 |
| Filter posterior too tight, can't recover from a bad measurement  | Raise `filter.sigma_v_predict` and/or `filter.sigma_omega_predict` slightly                                         |
| `obs_missed_visible` stays high in the CSV                        | Lower `sensor.noise_b` (relaxes the blob detector floor) or raise the pipeline level                                |
| `obs_false_assignments` non-zero                                  | Tighten `filter.sigma_bearing` / `filter.sigma_distance` to make the Mahalanobis gate stricter                      |
| Adaptive policy never escalates                                   | Lower `policy.uncertainty_threshold`, or shorten `policy.dwell_steps`                                               |
| Adaptive policy pinned at top level                               | Raise `policy.uncertainty_threshold`, lower `policy.deescalate_ratio`, or check that `noise_a_schedule` actually returns to good light |
| Mean CPU dominated by blob detection at level 0                   | `sensor.img_size` $\downarrow$ is the only lever - detector cost $\approx O(s^2)$ in the image side $s$ and isn't on the pipeline stages |

**Tuning order** when results look bad from scratch:

1. Check `filter.sigma_omega_predict` first; in our experience it has the
   dominant effect on mean position error.
2. Verify `filter.n_particles` is in 200-1000; values above 2000
   buy no accuracy in this configuration.
3. Tighten `filter.sigma_distance` / `filter.sigma_bearing` only
   if the gate is rejecting valid associations (check
   `obs_rejected_gate` in the CSV).
4. Adjust `filter.sigma_v_predict` only if motion clearly
   under- or overshoots between updates.
