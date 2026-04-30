"""Video and picture output writers, plus overlay rendering.

PanelVideo writes one or more labeled panels per frame in an
auto-sized grid with a shared info bar; render_overlay draws the
true and estimated paths, landmarks, and a heading arrow over a
world-aligned robot-centered view. Input images are numpy arrays
(2-D grayscale or 3-D BGR); grayscale is converted on entry so
overlays draw in color. The pixels-per-meter scale is owned by
sim.sensor.SCALE so overlays line up with sensor renders.

PanelVideo locks its frame shape on the first write — subsequent
frames with a different shape raise rather than silently dropping
(OpenCV's default behavior).
"""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Single source of pixels-per-meter (owned by sim.sensor).
from sim.sensor import SCALE as _SCALE
from sim.simulation import RobotState

# Panel chrome dimensions (pixels).
_LABEL_H = 20   # title row
_LEGEND_H = 16  # extra row drawn below the title for annotated panels
_INFO_H = 20    # bottom info bar
_SEP = 4        # gap between grid cells

# Overlay colors (OpenCV BGR).
_COL_TRUE = (0, 220, 0)      # green  : true path
_COL_EST = (255, 220, 0)     # cyan   : estimated path
_COL_LM = (0, 140, 255)      # orange : landmarks
_COL_OBS = (80, 80, 220)     # red    : obstacle outlines

# Color legend drawn above annotated panels.
_LEGEND_ITEMS = ((_COL_TRUE, "True"),
                 (_COL_EST,  "Est"),
                 (_COL_LM,   "LM"),
                 (_COL_OBS,  "Obs"))


def render_overlay(image: np.ndarray, robot_state: RobotState,
                   true_path: list[tuple[float, float]],
                   est_path: list[tuple[float, float]],
                   landmarks: np.ndarray,
                   obstacles: list | None = None) -> np.ndarray:
    """
    Draw paths, obstacle outlines, landmark markers, and a heading
    arrow over a world-aligned image.

    The image is treated as robot-centered and world-axis-aligned:

        image +x <- world +x
        image +y <- world -y
        image center (cx, cy) = robot_state (x, y)

    so a world point (wx, wy) is drawn at

        px = cx + (wx - robot_state.x) * SCALE
        py = cy - (wy - robot_state.y) * SCALE

    with SCALE the pixels-per-meter constant owned by sim.sensor.
    The heading arrow is drawn from the image center along theta.

    Grayscale inputs are converted to BGR on entry; 3-channel inputs
    are copied so the caller's array is not mutated.
    """
    bgr = (image.copy() if image.ndim == 3
           else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    h, w = bgr.shape[:2]
    cx, cy = w // 2, h // 2

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        """
        Project a world-frame point (wx, wy) to pixel coordinates.

        Non-rotating robot-centered view: subtract the robot's world
        position, multiply by _SCALE (pixels per meter), and flip
        the y axis to match image coordinates (image +y is down;
        world +y is up).
        """
        dx = wx - robot_state.x
        dy = wy - robot_state.y
        return (int(cx + dx * _SCALE), int(cy - dy * _SCALE))

    if obstacles:
        for obs in obstacles:
            corners = np.array([
                               to_px(obs.x_min, obs.y_min),
                               to_px(obs.x_max, obs.y_min),
                               to_px(obs.x_max, obs.y_max),
                               to_px(obs.x_min, obs.y_max)],
                               dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(bgr, [corners], True, _COL_OBS, 1,
                          cv2.LINE_AA)

    def _path_to_pts(path: list[tuple[float, float]]) -> np.ndarray:
        arr = np.asarray(path, dtype=np.float32)
        dx = arr[:, 0] - robot_state.x
        dy = arr[:, 1] - robot_state.y
        px = (cx + dx * _SCALE).astype(np.int32)
        py = (cy - dy * _SCALE).astype(np.int32)
        return np.stack([px, py], axis=-1).reshape(-1, 1, 2)

    if len(true_path) > 1:
        cv2.polylines(bgr, [_path_to_pts(true_path)], False,
                      _COL_TRUE, 1, cv2.LINE_AA)
    if len(est_path) > 1:
        cv2.polylines(bgr, [_path_to_pts(est_path)], False,
                      _COL_EST, 1, cv2.LINE_AA)

    for i, lm in enumerate(landmarks):
        px, py = to_px(float(lm[0]), float(lm[1]))
        cv2.drawMarker(bgr, (px, py), _COL_LM, cv2.MARKER_DIAMOND,
                       14, 2, cv2.LINE_AA)
        cv2.putText(bgr, f"L{i}", (px + 7, py - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, _COL_LM, 1, cv2.LINE_AA)

    tip = (int(cx + 14 * np.cos(robot_state.theta)),
           int(cy - 14 * np.sin(robot_state.theta)))
    cv2.arrowedLine(bgr, (cx, cy), tip, (255, 255, 255), 2,
                    cv2.LINE_AA, tipLength=0.4)

    return bgr


# ---------------------------------------------------------------------
# Video writer
# ---------------------------------------------------------------------


@dataclass
class Panel:
    """One panel in a video frame: image, title, and an optional
    color-key legend (drawn below the title when annotated=True).
    """
    image: np.ndarray
    label: str
    annotated: bool = False


def grid_dims(n: int) -> tuple[int, int]:
    """
    Pick a (rows, cols) layout for n panels; prefers landscape.

    Examples:

        n = 1 -> (1, 1)
        n = 2 -> (1, 2)
        n = 3 -> (1, 3)
        n = 4 -> (2, 2)
        n = 5 -> (2, 3)
        n = 6 -> (2, 3)
        n = 9 -> (3, 3)

    Raises ValueError if n < 1.
    """
    if n < 1:
        raise ValueError(f"grid_dims: n must be >= 1, got {n}")
    if n <= 3:
        return (1, n)
    if n == 4:
        return (2, 2)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    # Favor landscape: more columns than rows.
    if rows > cols:
        rows, cols = cols, rows
    return (rows, cols)


def _as_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return img
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _draw_legend(strip: np.ndarray, y: int) -> None:
    x = 6
    for color, text in _LEGEND_ITEMS:
        cv2.line(strip, (x, y), (x + 10, y), color, 2, cv2.LINE_AA)
        cv2.putText(strip, text, (x + 13, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, color, 1, cv2.LINE_AA)
        x += 50


def _label_strip(img: np.ndarray,
                 label: str,
                 annotated: bool,
                 strip_h: int) -> np.ndarray:
    """Prepend a strip_h-tall label strip above img.

    Callers pass a uniform strip_h across all cells of a grid so
    rows line up even when only some panels carry the legend.
    """
    bgr = _as_bgr(img)
    strip = np.zeros((strip_h, bgr.shape[1], 3), dtype=np.uint8)
    cv2.putText(strip, label, (6, 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.44, (220, 220, 220), 1, cv2.LINE_AA)
    if annotated and strip_h >= _LABEL_H + _LEGEND_H:
        _draw_legend(strip, y=_LABEL_H + 8)
    return np.vstack([strip, bgr])


def _pick_strip_height(panels: list["Panel"]) -> int:
    # Use the taller (label + legend) height if any panel in the row
    # is annotated, so rows line up in a mixed grid.
    if any(p.annotated for p in panels):
        return _LABEL_H + _LEGEND_H
    return _LABEL_H


def _info_bar(width: int, info: str) -> np.ndarray:
    info_bar = np.zeros((_INFO_H, width, 3), dtype=np.uint8)
    cv2.putText(info_bar, info, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (180, 180, 180), 1, cv2.LINE_AA)
    return info_bar


class _VideoWriterBase:
    """Shared mechanics for video writers.

    Subclasses provide a public add_frame that builds a frame image
    and calls _write; see _write for lazy-open / shape-lock behavior.
    """

    def __init__(self, path: str | Path, fps: float) -> None:
        """
        Store the output target and framerate.

        No IO happens here; the codec is opened on the first _write
        call so callers can build writers speculatively (e.g.
        during config validation) without touching the filesystem.
        """
        self.path = Path(path)
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None
        self._frame_shape: tuple[int, ...] | None = None

    def _write(self, frame: np.ndarray) -> None:
        """
        Write one frame.

        Opens the codec on the first call and locks the frame shape
        at that point. Subsequent frames must match or this raises
        ValueError (OpenCV would otherwise silently drop the frame).
        """
        if self._writer is None:
            fh, fw = frame.shape[:2]
            self._frame_shape = frame.shape
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps, (fw, fh))
        elif frame.shape != self._frame_shape:
            raise ValueError(f"frame shape {frame.shape} != "
                             f"initial {self._frame_shape}")
        self._writer.write(frame)

    def release(self) -> None:
        """
        Close the codec. Idempotent; safe to call multiple times.
        """
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "_VideoWriterBase":
        return self

    def __exit__(self, *_) -> None:
        """Release the codec, even if the body raised."""
        self.release()


class PanelVideo(_VideoWriterBase):
    """
    Video writer accepting one or more Panel instances per frame.

    Lays them out in a grid with a shared info bar at the bottom.
    Layout is picked by grid_dims from the panel count. Panels are
    laid out row-major; if fewer panels than grid slots are
    supplied, remaining slots are filled with black.
    """

    def add_frame(self, panels: list[Panel], info: str = "") -> None:
        """
        Compose one video frame from panels and write it.

        All panels must have the same image shape; extra grid slots
        (when the panel count does not fit the grid exactly) are
        filled with black. info is drawn in a shared bar along the
        bottom of the frame.

        Raises:
            ValueError: if panels is empty or if any two panel
                images have mismatched shapes.
        """
        if not panels:
            raise ValueError("PanelVideo.add_frame requires at "
                             "least one panel")

        rows, cols = grid_dims(len(panels))
        capacity = rows * cols

        strip_h = _pick_strip_height(panels)
        cells = [_label_strip(p.image, p.label, p.annotated, strip_h)
            for p in panels]
        ph, pw, _ = cells[0].shape
        for c in cells[1:]:
            if c.shape != (ph, pw, 3):
                raise ValueError(f"panel shape mismatch: expected "
                                 f"{(ph, pw, 3)}, got {c.shape}")

        # Pad with black cells so every slot in the grid is
        # populated.
        black = np.zeros((ph, pw, 3), dtype=np.uint8)
        cells += [black] * (capacity - len(cells))

        sep_v = np.full((ph, _SEP, 3), 55, dtype=np.uint8)
        row_imgs = []
        for r in range(rows):
            row_cells = cells[r * cols : (r + 1) * cols]
            parts = [row_cells[0]]
            for c in row_cells[1:]:
                parts.extend([sep_v, c])
            row_imgs.append(np.hstack(parts))

        row_w = row_imgs[0].shape[1]
        sep_h = np.full((_SEP, row_w, 3), 55, dtype=np.uint8)

        parts = [row_imgs[0]]
        for row in row_imgs[1:]:
            parts.extend([sep_h, row])
        parts.append(_info_bar(row_w, info))

        self._write(np.vstack(parts))
