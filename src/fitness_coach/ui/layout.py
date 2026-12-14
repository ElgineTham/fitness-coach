"""Pure geometry for the workout and start screens."""

from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WINDOW = 320
_SIDE_MIN_FRAC = 0.18


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self) -> None:
        if not (self.x0 < self.x1 and self.y0 < self.y1):
            raise ValueError(f"degenerate rect {self!r}")

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def overlaps(self, other: "Rect") -> bool:
        return (
            self.x0 < other.x1 and other.x0 < self.x1
            and self.y0 < other.y1 and other.y0 < self.y1
        )


@dataclass(frozen=True)
class WorkoutLayout:
    width: int
    height: int
    landscape: bool
    header: Rect
    footer: Rect
    video: Rect
    banner: Rect
    chip: Rect
    rep_card: Rect
    gauge: Rect
    timer: Rect
    summary: Rect
    banner_font: int
    rep_font: int
    secondary_font: int
    tertiary_font: int


@dataclass(frozen=True)
class StartLayout:
    width: int
    height: int
    landscape: bool
    tiles: list[Rect]
    title: Rect
    hint: Rect
    status: Rect


def _rect(x0: float, y0: float, x1: float, y1: float, width: int, height: int) -> Rect:
    """Build an int Rect clamped into the window (always at least 1 px)."""
    a = min(max(int(round(x0)), 0), width - 1)
    b = min(max(int(round(y0)), 0), height - 1)
    c = min(max(int(round(x1)), a + 1), width)
    d = min(max(int(round(y1)), b + 1), height)
    return Rect(a, b, c, d)


def _fonts(m: int, banner: float, rep: float) -> tuple[int, int, int, int]:
    return (
        max(round(banner * m), math.ceil(0.09 * m)),
        max(round(rep * m), math.ceil(0.18 * m)),
        max(round(0.042 * m), math.ceil(0.035 * m)),
        max(round(0.03 * m), math.ceil(0.025 * m)),
    )


def _check_int(value, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")


def workout_layout(width: int, height: int, frame_w: int, frame_h: int) -> WorkoutLayout:
    _check_int(width, "width", MIN_WINDOW)
    _check_int(height, "height", MIN_WINDOW)
    _check_int(frame_w, "frame_w", 1)
    _check_int(frame_h, "frame_h", 1)
    if width >= height:
        return _landscape(width, height, frame_w, frame_h)
    return _portrait(width, height, frame_w, frame_h)


def _landscape(W: int, H: int, fw: int, fh: int) -> WorkoutLayout:
    m = min(W, H)
    header_h = max(24, round(0.08 * H))
    footer_h = max(20, round(0.065 * H))
    avail_h = H - header_h - footer_h
    side_min = math.ceil(_SIDE_MIN_FRAC * W)
    max_vw = W - 2 * side_min

    # Video: as tall as possible, aspect kept; the limiting dimension is exact.
    if avail_h * fw / fh <= max_vw:
        vh = avail_h
        vw = max(1, round(vh * fw / fh))
    else:
        vw = max_vw
        vh = max(1, round(vw * fh / fw))
        if vh > avail_h:  # extremely tall frames
            vh = avail_h
            vw = max(1, round(vh * fw / fh))
    vx0 = (W - vw) // 2
    vy0 = header_h + (avail_h - vh) // 2
    video = Rect(vx0, vy0, vx0 + vw, vy0 + vh)
    header = Rect(0, 0, W, header_h)
    footer = Rect(0, H - footer_h, W, H)

    pad = max(6, round(0.012 * W))
    top = header_h + pad
    bottom = H - footer_h - pad
    inner_h = bottom - top
    left_x0, left_x1 = pad, vx0 - pad
    right_x0, right_x1 = video.x1 + pad, W - pad

    # Left panel: rep card above gauge.
    gap = max(6, round(0.015 * inner_h))
    rep_h = round(0.36 * inner_h)
    panel_cx = (left_x0 + left_x1) / 2
    panel_w = left_x1 - left_x0
    rep_w = min(panel_w, 1.25 * rep_h)
    rep_card = _rect(panel_cx - rep_w / 2, top, panel_cx + rep_w / 2, top + rep_h, W, H)
    gauge_h = bottom - (top + rep_h + gap)
    gauge_w = min(panel_w, 0.55 * gauge_h)
    gauge = _rect(panel_cx - gauge_w / 2, top + rep_h + gap, panel_cx + gauge_w / 2, bottom, W, H)

    # Right panel: banner, chip, timer.
    banner_h = round(0.30 * inner_h)
    chip_h = round(0.10 * inner_h)
    banner = _rect(right_x0, top, right_x1, top + banner_h, W, H)
    chip_y0 = top + banner_h + gap
    chip = _rect(right_x0, chip_y0, right_x1, chip_y0 + chip_h, W, H)
    timer_y0 = chip_y0 + chip_h + gap
    avail_t = bottom - timer_y0
    side = max(2, min(right_x1 - right_x0, avail_t))
    tcx = (right_x0 + right_x1) / 2
    timer = _rect(tcx - side / 2, timer_y0, tcx + side / 2, timer_y0 + side, W, H)

    # Summary card centred over the video.
    sw = min(max(round(0.92 * vw), round(0.5 * W)), W - 2 * pad)
    sh = min(round(0.94 * avail_h), 2 * min(video.cy, H - video.cy) - 2)
    sh = max(sh, 2)
    summary = _rect(video.cx - sw / 2, video.cy - sh / 2, video.cx + sw / 2, video.cy + sh / 2, W, H)

    bf, rf, sf, tf = _fonts(m, 0.12, 0.26)
    return WorkoutLayout(
        W, H, True, header, footer, video, banner, chip, rep_card, gauge, timer,
        summary, bf, rf, sf, tf,
    )


def _portrait(W: int, H: int, fw: int, fh: int) -> WorkoutLayout:
    header_h = max(24, round(0.054 * H))
    footer_h = max(20, round(0.044 * H))
    header = Rect(0, 0, W, header_h)
    footer = Rect(0, H - footer_h, W, H)
    avail_h = H - header_h - footer_h

    if avail_h * fw / fh <= W:
        vh = avail_h
        vw = max(1, round(vh * fw / fh))
    else:
        vw = W
        vh = max(1, round(vw * fh / fw))
        vh = min(vh, avail_h)
    vx0 = (W - vw) // 2
    vy0 = header_h + (avail_h - vh) // 2
    video = Rect(vx0, vy0, vx0 + vw, vy0 + vh)

    def R(a, b, c, d):
        return _rect(a * W, b * H, c * W, d * H, W, H)

    banner = R(0.028, 0.065, 0.972, 0.247)
    rep_card = R(0.028, 0.261, 0.37, 0.443)
    chip = R(0.40, 0.27, 0.97, 0.33)
    gauge = R(0.022, 0.46, 0.2, 0.896)
    r = 0.26 * W
    timer = _rect(W / 2 - r, 0.219 * H - r, W / 2 + r, 0.219 * H + r, W, H)
    if timer.y0 == 0:  # keep the square shape when clamped at the top
        timer = _rect(W / 2 - r, 0, W / 2 + r, 2 * r, W, H)
    summary = R(0.046, 0.115, 0.954, 0.885)

    bf, rf, sf, tf = _fonts(W, 0.176, 0.25)
    return WorkoutLayout(
        W, H, False, header, footer, video, banner, chip, rep_card, gauge, timer,
        summary, bf, rf, sf, tf,
    )


def start_layout(width: int, height: int, n: int) -> StartLayout:
    _check_int(width, "width", MIN_WINDOW)
    _check_int(height, "height", MIN_WINDOW)
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 6:
        raise ValueError(f"n must be an int in 1..6, got {n!r}")
    W, H = width, height
    landscape = W >= H
    tiles: list[Rect] = []
    if landscape:
        margin = 0.031 * W
        gap = max(2.0, 0.016 * W)
        tw = (W - 2 * margin - (n - 1) * gap) / n
        y0, y1 = 0.20 * H, 0.755 * H
        for i in range(n):
            x = margin + i * (tw + gap)
            tiles.append(_rect(x, y0, x + tw, y1, W, H))
        title = _rect(margin, 0.02 * H, W - margin, 0.185 * H, W, H)
        hint_w = max(0.45 * W, min(0.9 * W, 420))
        hint = _rect(W / 2 - hint_w / 2, 0.79 * H, W / 2 + hint_w / 2, 0.88 * H, W, H)
        status = _rect(margin, 0.90 * H, W - margin, 0.99 * H, W, H)
    else:
        margin = 0.04 * W
        gap = max(2.0, 0.03 * W)
        rows = (n + 1) // 2
        top, bottom = 0.146 * H, 0.835 * H
        tw = (W - 2 * margin - gap) / 2
        th = min((bottom - top - (rows - 1) * gap) / rows, 0.34 * H)
        for i in range(n):
            x = margin + (i % 2) * (tw + gap)
            y = top + (i // 2) * (th + gap)
            tiles.append(_rect(x, y, x + tw, y + th, W, H))
        title = _rect(margin, 0.02 * H, W - margin, 0.13 * H, W, H)
        hint_w = 0.80 * W
        hint = _rect(W / 2 - hint_w / 2, 0.85 * H, W / 2 + hint_w / 2, 0.91 * H, W, H)
        status = _rect(margin, 0.925 * H, W - margin, 0.995 * H, W, H)
    return StartLayout(W, H, landscape, tiles, title, hint, status)


def tile_at(layout: StartLayout, x: float, y: float) -> int | None:
    for i, tile in enumerate(layout.tiles):
        if tile.contains(x, y):
            return i
    return None
