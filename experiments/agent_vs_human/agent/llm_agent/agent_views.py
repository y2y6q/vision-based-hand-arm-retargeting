"""The two views drawn for the agent (direction 1A v2): a top view and a side view around the hand, to scale.

The human window's mirrored close-up and 3D view follow the hand; a person
reads depth from them while moving. The agent gets one still frame per reply,
so v2 shows it the same scene as orthographic views (no perspective, like a
technical drawing): a fingertip drawn over an edge is over that edge at any
height, and heights read off a ruler. Nothing is added that the human cannot
see: the rendered scene, plus the object boxes and fingertip points the text
already lists, drawn where they are.

* top view: looking straight down. Image up = +x (away from the robot), image
  right = -y (the robot's right). 1 cm grid, a stronger line with its value
  every 5 cm. Everything more than ``CUT_ABOVE_M`` above the hand's highest
  point is cut away, so the arm above the wrist does not hide the hand.
* side view: looking horizontally from the robot's right (-y) toward +y.
  Image right = +x, image up = +z. The surface line (z = 0), a 1 cm grid with
  values every 5 cm. Only a slab around the hand is drawn: everything more
  than ``CUT_FRONT_M`` in front of the hand (toward -y) is cut away, so
  objects on the robot's right do not hide it, and everything more than
  ``CUT_BEHIND_M`` behind it, so objects far behind do not appear right next
  to it (an orthographic view has no depth cue).
* both: object boxes as yellow outlines with their names (the object under
  the hand, as in the text, drawn thicker), fingertips as dots (T I M R L),
  the palm point as a white cross.

Rendering only, with the human window's visible geom groups (no collision
geoms): a free MuJoCo camera made orthographic through
``model.vis.global_.orthographic``, with ``model.vis.global_.fovy`` as the
visible height in metres (checked on MuJoCo 3.2.3); both are restored right
after the snapshot. The cuts are the camera's near plane and, in the side
view, its far plane (``model.vis.map.zfar``, also restored). No skybox; where
nothing is drawn the background is grey (``BACKGROUND_RGB``). The GL context is
this module's own, created and used on the main thread. The human window also
builds its scenes on the main thread and only draws them on its render
thread, so the temporary settings above never overlap with its frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .scene import FINGER_NAMES, FLAT_CM, ObjectBox, Snapshot, under_hand
from .views import ViewImage, encode_png

TOP_EXTENT_M = 0.24  # top view: 24 x 24 cm around the hand
SIDE_MIN_EXTENT_M = 0.24  # side view: at least 24 cm high (more when the hand is higher), as wide
SIDE_BELOW_SURFACE_M = 0.03  # the side view starts this far below the surface
SIDE_ABOVE_HAND_M = 0.05  # and reaches at least this far above the hand's highest point
CUT_ABOVE_M = 0.05  # top view: what is more than this above the hand's highest point is cut away
CUT_FRONT_M = 0.03  # side view: what is more than this in front of the hand (toward -y) is cut away,
CUT_BEHIND_M = 0.05  # and what is more than this behind it (toward +y); outlines for the objects in between
SCENE_MAX_GEOMS = 2000
BASE_PX = 384  # text and marker sizes were set on images of this size
LABEL_CLEAR_PX = 30  # left-edge grid values stay this far (x the text scale) from the top and bottom edges

BACKGROUND_RGB = (120, 124, 130)  # where nothing is drawn (past the cuts): neutral grey, the black hand stands out
OUTLINE_RGB = (255, 215, 0)
GRID_RGB = (255, 255, 255)
SURFACE_RGB = (255, 140, 0)
TEXT_RGB = (240, 240, 240)
TIP_STYLE = {"th": ("T", (255, 70, 70)), "ff": ("I", (70, 230, 70)), "mf": ("M", (70, 170, 255)),
             "rf": ("R", (255, 160, 220)), "lf": ("L", (190, 120, 255))}


def hand_points(snap: Snapshot) -> np.ndarray:
    """The palm point and the fingertips (world, m), one row each."""

    points = [np.asarray(snap.palm, dtype=np.float64)]
    points += [np.asarray(snap.tips[key], dtype=np.float64) for key, _name in FINGER_NAMES if key in snap.tips]
    return np.vstack(points)


@dataclass(frozen=True)
class OrthoFrame:
    """What one orthographic view shows: ``centre`` (world) at the image centre, ``extent_m`` of world height.

    ``cut``: the world coordinate of the near plane - top view: z (what is
    above it is cut away); side view: y (what is below it is cut away).
    ``depth_m``: when given, what lies more than this beyond the near plane
    is cut away too (the far plane).
    """

    kind: str  # "top" or "side"
    centre: Tuple[float, float, float]
    extent_m: float
    width: int
    height: int
    cut: float
    depth_m: Optional[float] = None

    @property
    def px_per_m(self) -> float:
        return float(self.height) / float(self.extent_m)

    def pixel(self, point: Sequence[float]) -> Tuple[float, float]:
        """Image (column, row) of a world point."""

        p = np.asarray(point, dtype=np.float64)
        scale = self.px_per_m
        if self.kind == "top":  # up = +x, right = -y
            return (0.5 * self.width - (p[1] - self.centre[1]) * scale,
                    0.5 * self.height - (p[0] - self.centre[0]) * scale)
        return (0.5 * self.width + (p[0] - self.centre[0]) * scale,  # right = +x, up = +z
                0.5 * self.height - (p[2] - self.centre[2]) * scale)

    def span(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """World ranges shown: (horizontal axis lo, hi), (vertical axis lo, hi) - top: y and x; side: x and z."""

        half_w = 0.5 * self.width / self.px_per_m
        half_h = 0.5 * self.extent_m
        if self.kind == "top":
            return (self.centre[1] - half_w, self.centre[1] + half_w), (self.centre[0] - half_h, self.centre[0] + half_h)
        return (self.centre[0] - half_w, self.centre[0] + half_w), (self.centre[2] - half_h, self.centre[2] + half_h)

    def camera(self, znear_m: float, distance: float = 1.0) -> Tuple[np.ndarray, float, float, float]:
        """lookat, distance, azimuth, elevation of the free camera whose near plane lies on ``cut``."""

        c = np.asarray(self.centre, dtype=np.float64)
        if self.kind == "top":  # looks down (-z): the eye sits znear above the cut
            eye = np.array([c[0], c[1], self.cut + znear_m])
            return eye - np.array([0.0, 0.0, distance]), distance, 0.0, -90.0
        eye = np.array([c[0], self.cut - znear_m, c[2]])  # looks along +y: the eye sits znear before the cut
        return eye + np.array([0.0, distance, 0.0]), distance, 90.0, 0.0


def top_frame(snap: Snapshot, size: int) -> OrthoFrame:
    points = hand_points(snap)
    centre = points.mean(axis=0)
    return OrthoFrame("top", (float(centre[0]), float(centre[1]), float(centre[2])), TOP_EXTENT_M, int(size),
                      int(size), float(points[:, 2].max() + CUT_ABOVE_M))


def side_frame(snap: Snapshot, size: int) -> OrthoFrame:
    points = hand_points(snap)
    low = float(snap.surface_z) - SIDE_BELOW_SURFACE_M
    high = max(low + SIDE_MIN_EXTENT_M, float(points[:, 2].max()) + SIDE_ABOVE_HAND_M)
    cut = float(points[:, 1].min()) - CUT_FRONT_M
    depth = float(points[:, 1].max()) + CUT_BEHIND_M - cut
    return OrthoFrame("side", (float(points[:, 0].mean()), cut, 0.5 * (low + high)), high - low, int(size),
                      int(size), cut, depth)


# ------------------------------------------------------------------ rendering
def scene_option(env: Any) -> Any:
    """The human window's visible groups (``libero_views``): robosuite's own renderer's, so no collision geoms."""

    import mujoco

    option = mujoco.MjvOption()
    source = getattr(getattr(getattr(env, "sim", None), "_render_context_offscreen", None), "vopt", None)
    if source is not None:
        option.geomgroup[:] = source.geomgroup
        option.sitegroup[:] = source.sitegroup
    else:
        option.geomgroup[0] = 0  # robosuite: collision geoms are group 0
    return option


class OrthoRenderer:
    """Offscreen orthographic renders of the current model on the main thread (rebinds when the model changes)."""

    def __init__(self) -> None:
        self._gl: Any = None
        self._gl_size = (0, 0)
        self._context: Any = None
        self._scene: Any = None
        self._model: Any = None

    def _ensure(self, model: Any, width: int, height: int) -> None:
        import mujoco
        from mujoco.glfw import GLContext

        if self._gl is None or width > self._gl_size[0] or height > self._gl_size[1]:
            self.close()
            self._gl_size = (max(int(width), 64), max(int(height), 64))
            self._gl = GLContext(*self._gl_size)  # GLFW: created on the main thread, used there
        self._gl.make_current()
        if self._model is not model:
            if self._context is not None:
                self._context.free()
                self._context = None
            visual = model.vis.global_
            if visual.offwidth < width:  # only ever raised (the human window's context needs its own size)
                visual.offwidth = int(width)
            if visual.offheight < height:
                visual.offheight = int(height)
            self._context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
            self._scene = mujoco.MjvScene(model, maxgeom=SCENE_MAX_GEOMS)
            self._model = model

    def render(self, model: Any, data: Any, frame: OrthoFrame, option: Any = None) -> np.ndarray:
        """The scene as ``frame`` shows it (RGB, rows top to bottom); ``option``: visible groups (default: all)."""

        import mujoco

        self._ensure(model, frame.width, frame.height)
        extent = float(model.stat.extent)
        znear = float(model.vis.map.znear) * extent
        lookat, distance, azimuth, elevation = frame.camera(znear)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = lookat
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        visual, clip = model.vis.global_, model.vis.map
        saved = (float(visual.fovy), int(visual.orthographic), float(clip.zfar))
        visual.fovy, visual.orthographic = float(frame.extent_m), 1
        if frame.depth_m is not None:  # far plane: depth_m beyond the near plane (both are multiples of the extent)
            clip.zfar = (znear + float(frame.depth_m)) / extent
        try:
            mujoco.mjv_updateScene(model, data, option if option is not None else mujoco.MjvOption(), None, camera,
                                   mujoco.mjtCatBit.mjCAT_ALL, self._scene)
        finally:
            visual.fovy, visual.orthographic, clip.zfar = saved
        # No skybox: drawn around the camera, it shows as a pale box in an orthographic view. mjr_render clears to
        # black, so the background (depth still 1) is painted grey afterwards.
        self._scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        rect = mujoco.MjrRect(0, 0, frame.width, frame.height)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._context)
        mujoco.mjr_render(rect, self._scene, self._context)
        pixels = np.empty((frame.height, frame.width, 3), dtype=np.uint8)
        depth = np.empty((frame.height, frame.width), dtype=np.float32)
        mujoco.mjr_readPixels(pixels, depth, rect, self._context)
        pixels[depth >= 1.0] = BACKGROUND_RGB
        return np.ascontiguousarray(pixels[::-1])

    def close(self) -> None:
        if self._context is not None:
            try:
                self._context.free()
            except Exception:
                pass
        if self._gl is not None:
            try:
                self._gl.free()
            except Exception:
                pass
        self._gl, self._context, self._scene, self._model = None, None, None, None


# ------------------------------------------------------------------ drawing
def _ui(frame: OrthoFrame) -> float:
    return max(0.6, min(frame.width, frame.height) / float(BASE_PX))


def _label(cv2: Any, image: np.ndarray, text: str, x: float, y: float, color: Tuple[int, int, int], k: float) -> None:
    """Text with its baseline at (x, y) on a darkened box, kept inside the image."""

    scale = 0.38 * k
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = int(round(min(max(x, 2.0), image.shape[1] - width - 3)))
    y = int(round(min(max(y, height + 3.0), image.shape[0] - baseline - 2)))
    box = image[max(y - height - 2, 0):y + baseline + 1, max(x - 2, 0):x + width + 2]
    box[:] = (box * 0.35).astype(np.uint8)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _cm_values(lo_m: float, hi_m: float, offset_m: float = 0.0) -> List[int]:
    """Whole centimetres within [lo, hi] of the coordinate ``value - offset`` (world m)."""

    return list(range(int(np.ceil(100.0 * (lo_m - offset_m) - 1e-6)), int(np.floor(100.0 * (hi_m - offset_m) + 1e-6)) + 1))


def _grid(cv2: Any, image: np.ndarray, frame: OrthoFrame, horizontal_offset: float, vertical_offset: float,
          names: Tuple[str, str], k: float) -> None:
    """1 cm lines (faint), 5 cm lines (stronger) with their values: horizontal-axis values along the bottom edge,
    vertical-axis values along the left edge."""

    (h_lo, h_hi), (v_lo, v_hi) = frame.span()
    lines: List[Tuple[int, Tuple[int, int], Tuple[int, int]]] = []  # (cm value, start, end)
    marks: List[Tuple[str, float, float]] = []
    for value in _cm_values(h_lo, h_hi, horizontal_offset):
        world = horizontal_offset + value / 100.0
        col = int(round(frame.pixel((world, 0.0, 0.0) if frame.kind == "side" else (0.0, world, 0.0))[0]))
        lines.append((value, (col, 0), (col, frame.height - 1)))
        if value % 5 == 0:
            marks.append(("{} {}".format(names[0], value), col + 2, frame.height - 4))
    for value in _cm_values(v_lo, v_hi, vertical_offset):
        world = vertical_offset + value / 100.0
        row = int(round(frame.pixel((0.0, 0.0, world) if frame.kind == "side" else (world, 0.0, 0.0))[1]))
        lines.append((value, (0, row), (frame.width - 1, row)))
        if value % 5 == 0 and LABEL_CLEAR_PX * k < row < frame.height - LABEL_CLEAR_PX * k:
            marks.append(("{} {}".format(names[1], value), 2, row - 2))  # not under the header or the bottom values
    for strong, alpha in ((False, 0.25), (True, 0.55)):  # faint 1 cm lines first, the 5 cm lines over them
        layer = image.copy()
        for value, start, end in lines:
            if (value % 5 == 0) == strong:
                cv2.line(layer, start, end, GRID_RGB, 1, cv2.LINE_AA)
        cv2.addWeighted(layer, alpha, image, 1.0 - alpha, 0.0, dst=image)
    for text, x, y in marks:
        _label(cv2, image, text, x, y, TEXT_RGB, 0.9 * k)


def _outline(cv2: Any, image: np.ndarray, frame: OrthoFrame, corners: Sequence[Sequence[float]], name: str,
             thick: bool, k: float) -> None:
    pixels = np.array([frame.pixel(c) for c in corners])
    left, top = pixels.min(axis=0)
    right, bottom = pixels.max(axis=0)
    if right < 0 or bottom < 0 or left >= frame.width or top >= frame.height:
        return
    thickness = 2 if thick else 1
    cv2.rectangle(image, (int(round(left)), int(round(top))), (int(round(right)), int(round(bottom))), OUTLINE_RGB,
                  thickness, cv2.LINE_AA)
    _label(cv2, image, name, max(left, 0.0) + 2, max(top, 0.0) + 12 * k, OUTLINE_RGB, k)


def _hand(cv2: Any, image: np.ndarray, frame: OrthoFrame, snap: Snapshot, k: float) -> None:
    col, row = frame.pixel(snap.palm)
    size = int(round(6 * k))
    centre = (int(round(col)), int(round(row)))
    cv2.line(image, (centre[0] - size, centre[1]), (centre[0] + size, centre[1]), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(image, (centre[0], centre[1] - size), (centre[0], centre[1] + size), (255, 255, 255), 2, cv2.LINE_AA)
    radius = max(2, int(round(3.5 * k)))
    for key, _name in FINGER_NAMES:
        if key not in snap.tips:
            continue
        letter, color = TIP_STYLE[key]
        col, row = frame.pixel(snap.tips[key])
        centre = (int(round(col)), int(round(row)))
        cv2.circle(image, centre, radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, centre, radius, color, -1, cv2.LINE_AA)
        _label(cv2, image, letter, col + radius + 2, row - radius, color, 0.9 * k)


def _visible(obj: ObjectBox, snap: Snapshot) -> bool:
    return 100.0 * (float(obj.upper[2]) - snap.surface_z) > FLAT_CM  # not the surface itself (nor off the table)


def draw_top(image: np.ndarray, frame: OrthoFrame, snap: Snapshot) -> None:
    import cv2

    k = _ui(frame)
    _grid(cv2, image, frame, 0.0, 0.0, ("y", "x"), k)
    under = under_hand(snap)
    for obj in snap.objects:
        if _visible(obj, snap):
            lo, hi = obj.lower, obj.upper
            _outline(cv2, image, frame, [(lo[0], lo[1], 0.0), (hi[0], hi[1], 0.0)], obj.name, obj is under, k)
    _hand(cv2, image, frame, snap, k)
    _label(cv2, image, "TOP VIEW  up +x  right -y  grid 1 cm", 4, 14 * k, TEXT_RGB, k)


def draw_side(image: np.ndarray, frame: OrthoFrame, snap: Snapshot) -> None:
    import cv2

    k = _ui(frame)
    surface = float(snap.surface_z)
    _grid(cv2, image, frame, 0.0, surface, ("x", "z"), k)
    row = int(round(frame.pixel((0.0, 0.0, surface))[1]))
    cv2.line(image, (0, row), (frame.width - 1, row), SURFACE_RGB, 2, cv2.LINE_AA)
    under = under_hand(snap)
    y_lo, y_hi = frame.cut, frame.cut + (frame.depth_m or 0.0)  # the drawn slab
    for obj in snap.objects:
        if _visible(obj, snap) and obj.upper[1] >= y_lo and obj.lower[1] <= y_hi:
            lo, hi = obj.lower, obj.upper
            _outline(cv2, image, frame, [(lo[0], 0.0, lo[2]), (hi[0], 0.0, hi[2])], obj.name, obj is under, k)
    _hand(cv2, image, frame, snap, k)
    _label(cv2, image, "SIDE VIEW from -y  right +x  up +z  grid 1 cm", 4, 14 * k, TEXT_RGB, k)


# ------------------------------------------------------------------ the two views
VIEWS: Tuple[Tuple[str, Callable[[Snapshot, int], OrthoFrame], Callable[..., None]], ...] = (
    ("top view", top_frame, draw_top), ("side view", side_frame, draw_side))


class AgentViews:
    """The top and side view of one snapshot as PNG images (``capture``); ``close`` frees the GL context."""

    def __init__(self) -> None:
        self.renderer = OrthoRenderer()

    def capture(self, env: Any, snap: Snapshot, size: int) -> List[ViewImage]:
        model, data = env.sim.model._model, env.sim.data._data
        option = scene_option(env)
        out = []
        for name, make_frame, draw in VIEWS:
            frame = make_frame(snap, size)
            image = self.renderer.render(model, data, frame, option)
            draw(image, frame, snap)
            out.append(ViewImage(name, encode_png(image), frame.width, frame.height))
        return out

    @staticmethod
    def describe() -> Dict[str, Any]:
        return {
            "top view": {"projection": "orthographic", "looks": "straight down", "image_up": "+x",
                         "image_right": "-y", "extent_m": TOP_EXTENT_M, "cut_above_hand_m": CUT_ABOVE_M},
            "side view": {"projection": "orthographic", "looks": "from -y toward +y", "image_up": "+z",
                          "image_right": "+x", "min_extent_m": SIDE_MIN_EXTENT_M,
                          "below_surface_m": SIDE_BELOW_SURFACE_M, "above_hand_m": SIDE_ABOVE_HAND_M,
                          "cut_in_front_of_hand_m": CUT_FRONT_M, "cut_behind_hand_m": CUT_BEHIND_M},
            "grid_cm": 1, "values_every_cm": 5,
        }

    def close(self) -> None:
        self.renderer.close()
