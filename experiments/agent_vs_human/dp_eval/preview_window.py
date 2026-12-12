"""The preview window's picture (1024 x 736): big Chinese text on top, the main view, the policy's two
128 px images (shown 2x, pixels as the policy gets them, upright), key help at the bottom; and the
per-attempt video writer (the same frames, 20 fps = robot time).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

WIDTH, HEIGHT = 1024, 736
TOP_H, MAIN_W, MAIN_H, SIDE = 112, 768, 576, 256
INFO_Y = TOP_H + 2 * SIDE  # below the two policy images
BOTTOM_Y = TOP_H + MAIN_H
CROP = 116  # the policy's centre crop at evaluation (config crop_shape)
VIDEO_FPS = 20
FONT_FILES = ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf")
WHITE, GREY, GREEN, AMBER, RED, CYAN = (240, 240, 240), (165, 165, 165), (90, 225, 90), (255, 205, 0), \
    (255, 95, 95), (110, 200, 255)
BACKGROUND = 28
HELP = "空格 开始/暂停   R 同一布局重来   N 下一个布局   S 慢放   V 重看上一次   1-{n} 换策略   Q 退出"


@dataclass
class Panel:
    title: str  # policy
    subtitle: str  # layout, try
    clock: str  # robot time
    status: str
    status_color: Tuple[int, int, int] = WHITE
    info: Tuple[str, ...] = ()  # small lines under the policy images
    border: Optional[Tuple[int, int, int]] = None
    policies: int = 4
    hint: str = ""  # shown in place of the key help for a few seconds


class Painter:
    def __init__(self) -> None:
        from PIL import ImageFont

        path = next((p for p in FONT_FILES if os.path.isfile(p)), None)
        if path is None:
            raise FileNotFoundError("no Chinese font found ({})".format(", ".join(FONT_FILES)))
        self.big = ImageFont.truetype(path, 34)
        self.status_font = ImageFont.truetype(path, 40)
        self.clock_font = ImageFont.truetype(path, 30)
        self.mid = ImageFont.truetype(path, 26)
        self.small = ImageFont.truetype(path, 19)

    def compose(self, main: np.ndarray, agent: np.ndarray, wrist: np.ndarray, panel: Panel) -> np.ndarray:
        """RGB uint8 (HEIGHT, WIDTH, 3)."""
        import cv2
        from PIL import Image, ImageDraw

        frame = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)
        frame[TOP_H:TOP_H + MAIN_H, :MAIN_W] = main
        inset = (128 - CROP) // 2 * 2
        for index, image in enumerate((agent, wrist)):
            y = TOP_H + index * SIDE
            frame[y:y + SIDE, MAIN_W:] = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(frame, (MAIN_W + inset, y + inset), (WIDTH - 1 - inset, y + SIDE - 1 - inset), GREY, 1)
        if panel.border is not None:
            cv2.rectangle(frame, (2, TOP_H + 2), (MAIN_W - 3, BOTTOM_Y - 3), panel.border, 5)
        if panel.status:  # big status on a dark box in the main view's upper left
            width = int(self.status_font.getlength(panel.status))
            x0, y0, x1, y1 = 12, TOP_H + 12, min(MAIN_W - 12, 12 + width + 28), TOP_H + 12 + 58
            frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1] * 0.3).astype(np.uint8)
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        draw.text((14, 8), panel.title, font=self.big, fill=WHITE)
        draw.text((14, 64), panel.subtitle, font=self.mid, fill=GREY)
        self._right(draw, panel.clock, 62, self.clock_font, WHITE)
        if panel.status:
            draw.text((26, TOP_H + 16), panel.status, font=self.status_font, fill=panel.status_color)
        draw.text((MAIN_W + 8, TOP_H + 4), "策略看到的：桌面相机", font=self.small, fill=WHITE)
        draw.text((MAIN_W + 8, TOP_H + SIDE + 4), "策略看到的：手腕相机", font=self.small, fill=WHITE)
        for index, line in enumerate(panel.info[:3]):
            draw.text((MAIN_W + 8, INFO_Y + 2 + 21 * index), line, font=self.small, fill=GREY)
        if panel.hint:
            draw.text((14, BOTTOM_Y + 12), panel.hint, font=self.small, fill=AMBER)
        else:
            draw.text((14, BOTTOM_Y + 12), HELP.format(n=panel.policies), font=self.small, fill=GREY)
        return np.asarray(image)

    def _right(self, draw: Any, text: str, y: int, font: Any, color: Tuple[int, int, int]) -> None:
        width = draw.textlength(text, font=font)
        draw.text((WIDTH - 14 - width, y), text, font=font, fill=color)


class VideoFile:
    """One attempt's mp4, written to a temp name and renamed with the result at the end."""

    def __init__(self, folder: Path, stem: str) -> None:
        import imageio_ffmpeg

        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.temporary = self.folder / (stem + ".tmp.mp4")
        self._writer = imageio_ffmpeg.write_frames(
            str(self.temporary), (WIDTH, HEIGHT), fps=VIDEO_FPS, codec="libx264", pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p", quality=7, macro_block_size=16, ffmpeg_log_level="error")
        self._writer.send(None)
        self.frames = 0

    def add(self, frame: np.ndarray, repeat: int = 1) -> None:
        data = np.ascontiguousarray(frame, dtype=np.uint8)
        for _ in range(int(repeat)):
            self._writer.send(data)
            self.frames += 1

    def finish(self, name: str) -> Path:
        self._writer.close()
        target = self.folder / name
        os.replace(self.temporary, target)
        return target

    def abort(self) -> None:
        try:
            self._writer.close()
        except Exception:
            pass
        try:
            self.temporary.unlink()
        except OSError:
            pass
