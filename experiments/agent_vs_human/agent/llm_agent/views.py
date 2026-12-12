"""What the model sees each reply: three PNG images.

v2 (2026-11-27, "the agent's own views"):

1. main view: the human collection window's main view (``collection_view_window``:
   fingertip rays, number badges of the planner targets), cut out of the
   window frame. For a reply the simulation is paused: the text panel and the
   status line are taken off (the model gets that text separately) and one
   fresh frame is drawn.
2. top view and 3. side view: orthographic views around the hand drawn for the
   agent (``agent_views``), in place of the human window's mirrored close-up
   and 3D view.

Each image is scaled so its longer side is ``size`` px (the two agent views
are drawn at that size).
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
import time
from typing import Any, List, Optional

import numpy as np

VIEW_ORDER = (("front", "main view"),)  # the window slots cut out for the model (the other two come from agent_views)
AGENT_VIEW_NAMES = ("top view", "side view")
DEFAULT_IMAGE_PX = 384
FRAME_WAIT_S = 3.0


@dataclass
class ViewImage:
    name: str  # "main view" / "top view" / "side view"
    png: bytes
    width: int
    height: int


def scaled(frame_rgb: np.ndarray, size: int) -> np.ndarray:
    import cv2

    height, width = frame_rgb.shape[:2]
    factor = float(size) / float(max(height, width))
    if factor >= 1.0:
        return frame_rgb.copy()
    return cv2.resize(frame_rgb, (max(1, int(round(width * factor))), max(1, int(round(height * factor)))),
                      interpolation=cv2.INTER_AREA)


def encode_png(frame_rgb: np.ndarray) -> bytes:
    import cv2

    ok, data = cv2.imencode(".png", np.ascontiguousarray(frame_rgb[..., ::-1]))
    if not ok:
        raise RuntimeError("could not encode a view as PNG")
    return data.tobytes()


def window_views(view: Any, env: Any, size: int = DEFAULT_IMAGE_PX) -> List[ViewImage]:
    """A fresh frame of the paused scene, cut into the ``VIEW_ORDER`` views (empty list if no frame came)."""

    if view is None:
        return []
    lines = getattr(view, "panel_lines", ())
    view.panel_lines = ()
    view._lookat_time = None  # follow views restart on the hand (as in v1; they are only in the video now)
    deadline = time.perf_counter() + FRAME_WAIT_S
    with view._lock:  # let the render thread finish the last tick's frame first
        while (view._ready is not None or view._rendering is not None) and time.perf_counter() < deadline:
            view._lock.wait(0.02)
    frames_before = int(view.display_stats().get("frames", 0))
    try:
        view.update(env, status_text="")
        deadline = time.perf_counter() + FRAME_WAIT_S
        while int(view.display_stats().get("frames", 0)) <= frames_before and time.perf_counter() < deadline:
            time.sleep(0.01)
        frame: Optional[np.ndarray] = view.last_frame
        if frame is None or int(view.display_stats().get("frames", 0)) <= frames_before:
            return []
        frame = frame.copy()
    finally:
        view.panel_lines = lines
    out = []
    for slot, name in VIEW_ORDER:
        x, y, width, height = view.rects[slot]
        part = scaled(frame[y:y + height, x:x + width], size)
        out.append(ViewImage(name, encode_png(part), int(part.shape[1]), int(part.shape[0])))
    return out


def capture_views(view: Any, env: Any, size: int = DEFAULT_IMAGE_PX, snap: Any = None,
                  agent_views: Any = None) -> List[ViewImage]:
    """The main view from the window, then the agent's top and side views of ``snap`` (when ``agent_views`` is
    given). A view that cannot be made is left out, with a note on stderr; the run goes on."""

    out = window_views(view, env, size)
    if agent_views is not None and snap is not None and env is not None:
        try:
            out += agent_views.capture(env, snap, size)
        except Exception as exc:
            print("  (the top and side views could not be drawn: {}: {})".format(type(exc).__name__, exc),
                  file=sys.stderr)
    return out
