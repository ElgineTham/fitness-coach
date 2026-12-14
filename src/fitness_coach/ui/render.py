"""Drawing for the workout and start screens (Pillow + OpenCV only).

Every primitive is rendered 2x supersampled into a small temporary RGBA layer
covering only its bounding box, reduced, and pasted onto the 1x canvas, so edges
are smooth without paying for a full-window supersampled image.
"""

from __future__ import annotations

import itertools
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fitness_coach.ui.layout import Rect, StartLayout, WorkoutLayout

# ---- palette (RGB) ----------------------------------------------------------
GUIDE = (0, 122, 230)
GUIDE_LT = (90, 200, 255)
OK = (48, 209, 88)
WARN = (255, 149, 0)
WHITE = (255, 255, 255)
INK = (10, 14, 22)
PANEL = (8, 12, 20)
GREY = (170, 180, 195)
BG = (14, 20, 32)
TILE = (30, 46, 78)

_FONT_PATHS = (
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)
_HELVETICA_BOLD = ("Bold", "Heavy", "Semibold", "Black")
_font_cache: dict[tuple[int, str], object] = {}


class _NullFont:
    """Last resort when no font can be created at all: measures, draws nothing."""

    def __init__(self, size: float) -> None:
        self.size = size

    def getlength(self, s: str) -> float:
        return 0.55 * self.size * len(s)

    def getmetrics(self) -> tuple[float, float]:
        return 0.8 * self.size, 0.2 * self.size


def _load_font(size: float, weight: str):
    size = max(6, int(round(size)))
    key = (size, weight)
    cached = _font_cache.get(key)
    if cached is not None:
        return cached
    font = None
    for i, path in enumerate(_FONT_PATHS):
        try:
            if i == 0:
                font = ImageFont.truetype(path, size)
                try:
                    font.set_variation_by_name(weight)
                except Exception:
                    pass
            else:
                index = 1 if weight in _HELVETICA_BOLD else 0
                try:
                    font = ImageFont.truetype(path, size, index=index)
                except Exception:
                    font = ImageFont.truetype(path, size)
            break
        except Exception:
            font = None
    if font is None:
        for make in (
            lambda: ImageFont.load_default(size=size),
            lambda: ImageFont.load_default(),
            lambda: ImageFont.load_default_imagefont(),
        ):
            try:
                font = make()
                break
            except Exception:
                font = None
    if font is None:
        font = _NullFont(size)
    if len(_font_cache) > 600:
        _font_cache.clear()
    _font_cache[key] = font
    return font


def _length(font, s: str) -> float:
    try:
        return float(font.getlength(s))
    except Exception:
        try:
            box = font.getbbox(s)
            return float(box[2] - box[0])
        except Exception:
            return 0.6 * 10 * len(s)


def _metrics(font, size: float) -> tuple[float, float]:
    try:
        a, d = font.getmetrics()
        return float(a), float(d)
    except Exception:
        return 0.8 * size, 0.2 * size


def _fit_size(s: str, max_w: float, size: float, weight: str, min_size: int = 6) -> int:
    size = max(min_size, int(size))
    w = _length(_load_font(size, weight), s)
    if w > max_w > 0:
        size = max(min_size, int(size * max_w / w))
        for _ in range(6):
            if size <= min_size or _length(_load_font(size, weight), s) <= max_w:
                break
            size -= 1
    return size


def _wrap_fit(text: str, max_w: float, max_h: float, size: float, weight: str):
    """Pick the line split (1-3 lines) giving the largest font that fits the box."""
    words = text.split()
    if not words:
        return [text], max(6, int(min(size, max_h)))
    best = None
    for n in range(1, min(3, len(words)) + 1):
        for cuts in itertools.combinations(range(1, len(words)), n - 1):
            bounds = (0, *cuts, len(words))
            lines = [" ".join(words[a:b]) for a, b in zip(bounds, bounds[1:])]
            s = min(size, max_h / (1.12 * n))
            for line in lines:
                s = min(s, _fit_size(line, max_w, s, weight))
            s = max(6, int(s))
            if best is None or s > best[1] + 0.5:
                best = (lines, s)
    return best


def _rgba(c, a: int = 255):
    return (int(c[0]), int(c[1]), int(c[2]), int(max(0, min(255, a))))


def _num(v, default: float = 0.0) -> float:
    try:
        v = float(v)
    except Exception:
        return default
    return v if math.isfinite(v) else default


# ---- pen --------------------------------------------------------------------
class _Pen:
    def __init__(self, img: Image.Image) -> None:
        self.img = img
        self.W, self.H = img.size

    def _clip(self, x0, y0, x1, y1, margin=2):
        ix0 = max(0, int(math.floor(x0)) - margin)
        iy0 = max(0, int(math.floor(y0)) - margin)
        ix1 = min(self.W, int(math.ceil(x1)) + margin)
        iy1 = min(self.H, int(math.ceil(y1)) + margin)
        if ix1 <= ix0 or iy1 <= iy0:
            return None
        return ix0, iy0, ix1, iy1

    def _shape(self, bbox, color, fn, scale: int = 2) -> None:
        b = self._clip(*bbox)
        if b is None:
            return
        ix0, iy0, ix1, iy1 = b
        layer = Image.new(
            "RGBA", ((ix1 - ix0) * scale, (iy1 - iy0) * scale), (color[0], color[1], color[2], 0)
        )
        draw = ImageDraw.Draw(layer)
        fn(draw, lambda x, y: ((x - ix0) * scale, (y - iy0) * scale), scale)
        if scale > 1:
            layer = layer.reduce(scale)
        self.img.paste(layer, (ix0, iy0), layer)

    def rect(self, box, fill) -> None:
        """Axis-aligned, non-rounded translucent rectangle (no supersampling needed)."""
        b = self._clip(box[0], box[1], box[2], box[3], 0)
        if b is None:
            return
        layer = Image.new("RGBA", (b[2] - b[0], b[3] - b[1]), fill)
        self.img.paste(layer, (b[0], b[1]), layer)

    def rrect(self, box, r, fill=None, outline=None, width=0) -> None:
        x0, y0, x1, y1 = box
        if x1 - x0 < 1 or y1 - y0 < 1:
            return
        r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
        color = fill or outline
        if color is None:
            return

        def fn(d, T, S):
            d.rounded_rectangle(
                [T(x0, y0), T(x1, y1)], radius=r * S, fill=fill, outline=outline,
                width=max(1, int(width * S)) if outline else 0,
            )
        self._shape((x0 - width, y0 - width, x1 + width, y1 + width), color, fn)

    def circle(self, c, r, fill=None, outline=None, width=0) -> None:
        if r <= 0:
            return
        color = fill or outline
        if color is None:
            return

        def fn(d, T, S):
            d.ellipse(
                [T(c[0] - r, c[1] - r), T(c[0] + r, c[1] + r)], fill=fill, outline=outline,
                width=max(1, int(width * S)) if outline else 0,
            )
        self._shape((c[0] - r - width, c[1] - r - width, c[0] + r + width, c[1] + r + width),
                    color, fn)

    def poly(self, pts, fill) -> None:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]

        def fn(d, T, S):
            d.polygon([T(*p) for p in pts], fill=fill)
        self._shape((min(xs), min(ys), max(xs), max(ys)), fill, fn)

    def line(self, pts, width, fill, cap: bool = True) -> None:
        width = max(1.0, width)
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]

        def fn(d, T, S):
            tp = [T(*p) for p in pts]
            d.line(tp, fill=fill, width=max(1, int(width * S)), joint="curve")
            if cap:
                r = width * S / 2
                for x, y in (tp[0], tp[-1]):
                    d.ellipse([x - r, y - r, x + r, y + r], fill=fill)
        self._shape((min(xs) - width, min(ys) - width, max(xs) + width, max(ys) + width), fill, fn)

    def arc(self, box, start, end, width, fill) -> None:
        def fn(d, T, S):
            d.arc([T(box[0], box[1]), T(box[2], box[3])], start, end, fill=fill,
                  width=max(1, int(width * S)))
        self._shape((box[0] - width, box[1] - width, box[2] + width, box[3] + width), fill, fn)

    def pie(self, box, start, end, fill) -> None:
        def fn(d, T, S):
            d.pieslice([T(box[0], box[1]), T(box[2], box[3])], start, end, fill=fill)
        self._shape(box, fill, fn)

    def text(self, xy, s: str, size: float, fill=WHITE, weight: str = "Bold",
             anchor: str = "lm") -> None:
        """Anchor: horizontal l/m/r, vertical m (centre of ascender/descender)."""
        if not s:
            return
        if len(fill) == 3:
            fill = _rgba(fill)
        font = _load_font(size, weight)
        w = _length(font, s)
        asc, desc = _metrics(font, size)
        x, y = xy
        if anchor[0] == "m":
            x -= w / 2
        elif anchor[0] == "r":
            x -= w
        y -= (asc + desc) / 2
        pad = 4
        b = self._clip(x - pad, y - pad, x + w + pad, y + asc + desc + pad, 0)
        if b is None:
            return
        layer = Image.new("RGBA", (b[2] - b[0], b[3] - b[1]), (fill[0], fill[1], fill[2], 0))
        try:
            ImageDraw.Draw(layer).text((x - b[0], y - b[1]), s, font=font, fill=fill)
        except Exception:
            return
        self.img.paste(layer, (b[0], b[1]), layer)


# ---- icons -------------------------------------------------------------------
def _block_arrow(pen, cx, cy, w, h, direction, fill, outline=None) -> None:
    head_h, shaft_w = h * 0.52, w * 0.46
    pts = [(0, -h / 2), (w / 2, -h / 2 + head_h), (shaft_w / 2, -h / 2 + head_h),
           (shaft_w / 2, h / 2), (-shaft_w / 2, h / 2), (-shaft_w / 2, -h / 2 + head_h),
           (-w / 2, -h / 2 + head_h)]
    sgn = 1 if direction == "up" else -1
    pts = [(cx + x, cy + sgn * y) for x, y in pts]
    if outline:
        pen.poly([(cx + (x - cx) * 1.08, cy + (y - cy) * 1.08) for x, y in pts], outline)
    pen.poly(pts, fill)


def _curl_arrow(pen, cx, cy, size, color) -> None:
    u = size
    wd = u * 0.17
    ccx, ccy, r = cx - 0.33 * u, cy - 0.02 * u, 0.50 * u
    pts = [(ccx + r * math.cos(math.radians(a)), ccy + r * math.sin(math.radians(a)))
           for a in range(110, -1, -6)]
    pts.append((ccx + r, cy - 0.22 * u))
    pen.line(pts, wd, color, cap=False)
    hw = 0.50 * u
    top = cy - 0.50 * u
    rx = ccx + r
    pen.poly([(rx, top), (rx + hw / 2, top + hw * 0.7), (rx - hw / 2, top + hw * 0.7)], color)


def _check(pen, cx, cy, size, color, width=None) -> None:
    width = width or size * 0.22
    pen.line([(cx - size * 0.42, cy + size * 0.02), (cx - size * 0.12, cy + size * 0.32),
              (cx + size * 0.46, cy - size * 0.34)], width, color)


def _warn_triangle(pen, cx, cy, size, fill, fg) -> None:
    h = size * 0.9
    pen.poly([(cx, cy - h / 2), (cx + size / 2, cy + h / 2), (cx - size / 2, cy + h / 2)], fill)
    pen.line([(cx, cy - h * 0.12), (cx, cy + h * 0.14)], size * 0.11, fg)
    pen.circle((cx, cy + h * 0.32), size * 0.065, fill=fg)


def _icon(pen, name, box, fg, bg) -> None:
    """Draw a banner icon centred in box=(x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 2 or h < 2:
        return
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    fg_a = _rgba(fg)
    if name in ("arrow_down", "arrow_up"):
        aw = min(w * 0.85, h * 0.7)
        ah = min(h * 0.95, aw * 1.3)
        _block_arrow(pen, cx, cy, aw, ah, "up" if name == "arrow_up" else "down", fg_a)
    elif name == "curl_up":
        _curl_arrow(pen, cx + 0.04 * w, cy + 0.04 * h, min(w, h) * 0.92, fg_a)
    elif name == "check":
        s = min(w, h) * 0.9
        _check(pen, cx, cy, s, fg_a, s * 0.2)
    elif name in ("warning_up", "warning_down"):
        s = min(w * 0.5, h) * 0.85
        _warn_triangle(pen, x0 + w * 0.27, cy, s, fg_a, _rgba(bg))
        aw = min(w * 0.3, h * 0.55)
        _block_arrow(pen, x0 + w * 0.76, cy, aw, min(h * 0.8, aw * 1.4),
                     "up" if name == "warning_up" else "down", fg_a)


# ---- pictograms (start tiles) -------------------------------------------------
_FIGURES = {
    "squat": dict(head=(52, 14), chain=[(50, 28), (30, 58), (62, 62), (56, 90), (72, 90)],
                  arm=[(50, 30), (84, 34)], ground=92),
    "pushup": dict(head=(12, 46), chain=[(22, 56), (58, 62), (92, 70)],
                   arm=[(22, 56), (22, 86)], ground=88),
    "situp": dict(head=(36, 18), chain=[(32, 34), (36, 84), (74, 52), (80, 84)],
                  arm=[(32, 36), (54, 28), (42, 22)], ground=88),
    "plank": dict(head=(12, 56), chain=[(22, 64), (58, 68), (92, 74)],
                  arm=[(22, 64), (22, 84), (8, 84)], ground=86),
}


def _pictogram(pen, box, kind, color=WHITE, lw=7.0) -> None:
    fig = _FIGURES.get(kind)
    if fig is None:
        return
    x0, y0, x1, y1 = box
    sz = min(x1 - x0, y1 - y0)
    if sz < 4:
        return
    ox, oy = x0 + (x1 - x0 - sz) / 2, y0 + (y1 - y0 - sz) / 2

    def P(p):
        return (ox + p[0] / 100 * sz, oy + p[1] / 100 * sz)
    g = P((0, fig["ground"]))[1]
    pen.line([(ox, g + lw), (ox + sz, g + lw)], max(1.0, lw * 0.6), _rgba(WHITE, 90))
    pen.line([P(p) for p in fig["chain"]], max(1.5, lw * sz / 160), _rgba(color))
    pen.line([P(p) for p in fig["arm"]], max(1.5, lw * sz / 190), _rgba(color))
    hx, hy = P(fig["head"])
    pen.circle((hx, hy), sz * 0.075, fill=_rgba(color))


# ---- workout screen -----------------------------------------------------------
_CHAINS = {
    "squat": ("shoulder", "hip", "knee", "ankle"),
    "pushup": ("shoulder", "hip", "ankle"),
    "plank": ("shoulder", "hip", "ankle"),
    "situp": ("shoulder", "hip", "knee"),
}
_WEDGES = {"squat": ("hip", "knee", "ankle"), "situp": ("shoulder", "hip", "knee")}
_LIMBS = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)

_BANNER_STYLE = {
    "guide": (GUIDE, WHITE),
    "warn": (WARN, INK),
    "success": (OK, INK),
    "info": ((22, 30, 46), WHITE),
}


def _as_bgr(frame):
    try:
        a = np.asarray(frame)
        if a.ndim == 2:
            a = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        elif a.ndim == 3 and a.shape[2] == 4:
            a = a[:, :, :3]
        elif a.ndim != 3 or a.shape[2] != 3:
            return None
        if a.shape[0] < 1 or a.shape[1] < 1:
            return None
        return a if a.dtype == np.uint8 else np.clip(a, 0, 255).astype(np.uint8)
    except Exception:
        return None


def _state_color(view) -> tuple:
    kind = getattr(view.banner, "kind", "info")
    if kind == "warn":
        return WARN
    g = view.gauge
    try:
        reached = bool(g is not None and g.reached)
    except Exception:
        reached = False
    if kind == "success" or reached or (g is None and view.hold_s is not None):
        return OK
    return GUIDE_LT


def _draw_skeleton(pen, pose, frame_shape, video: Rect, coach_name, view) -> None:
    fh, fw = frame_shape[:2]
    pw = getattr(pose, "frame_width", None) or fw
    ph = getattr(pose, "frame_height", None) or fh
    sx, sy = video.w / max(1, pw), video.h / max(1, ph)

    def P(kp):
        return (video.x0 + kp.x * sx, video.y0 + kp.y * sy)

    kps = pose.keypoints
    thin = max(2.0, 0.004 * video.h)
    for a, b in _LIMBS:
        ka, kb = kps[a], kps[b]
        if ka.visible and kb.visible:
            pen.line([P(ka), P(kb)], thin, _rgba(WHITE, 85))
    for kp in kps:
        if kp.visible:
            pen.circle(P(kp), thin * 1.1, fill=_rgba(WHITE, 100))

    chain = _CHAINS.get(coach_name)
    if chain is None:
        return
    best, best_conf = None, -1.0
    for side in ("left", "right"):
        try:
            pts = [pose.keypoint(f"{side}_{j}") for j in chain]
        except Exception:
            continue
        if not all(p.visible for p in pts):
            continue
        conf = sum(p.confidence for p in pts)
        if conf > best_conf:
            best, best_conf = (side, pts), conf
    if best is None:
        return
    side, pts = best
    color = _state_color(view)
    xy = [P(p) for p in pts]
    wedge = _WEDGES.get(coach_name)
    if wedge:
        try:
            pa, pv, pc = (P(pose.keypoint(f"{side}_{j}")) for j in wedge)
            a1 = math.degrees(math.atan2(pa[1] - pv[1], pa[0] - pv[0])) % 360
            a2 = math.degrees(math.atan2(pc[1] - pv[1], pc[0] - pv[0])) % 360
            lo, hi = sorted((a1, a2))
            if hi - lo > 180:
                lo, hi = hi, lo + 360
            r = 0.05 * video.h
            pen.pie((pv[0] - r, pv[1] - r, pv[0] + r, pv[1] + r), lo, hi, _rgba(color, 110))
        except Exception:
            pass
    w = max(4.0, 0.0075 * video.h)
    pen.line(xy, w * 1.7, (0, 0, 0, 150))
    pen.line(xy, w, _rgba(color))
    for p in xy:
        pen.circle(p, w * 1.4, fill=(0, 0, 0, 170))
        pen.circle(p, w * 1.05, fill=_rgba(WHITE), outline=_rgba(color), width=w * 0.4)

    banner = view.banner
    if (getattr(banner, "kind", "") == "warn" and str(getattr(banner, "text", "")).startswith("HIPS")
            and coach_name in ("pushup", "plank")):
        hip = xy[1]
        up = getattr(banner, "icon", "") != "warning_down"
        s = 0.1 * video.h
        pen.circle(hip, s * 0.42, outline=_rgba(WARN), width=max(2.0, s * 0.08))
        ay = hip[1] + (-1 if up else 1) * s * 1.4
        _block_arrow(pen, hip[0], ay, s * 0.75, s, "up" if up else "down", _rgba(WARN),
                     (0, 0, 0, 170))


def _draw_header_footer(pen, layout: WorkoutLayout, view) -> None:
    h, f = layout.header, layout.footer
    pen.rect((h.x0, h.y0, h.x1, h.y1), _rgba(PANEL, 175))
    pen.rect((f.x0, f.y0, f.x1, f.y1), _rgba(PANEL, 160))
    pad = max(8, int(0.02 * layout.width))
    hs = max(layout.tertiary_font, int(h.h * 0.55))
    name = str(view.exercise)
    nsize = _fit_size(name, layout.width * 0.55, hs, "Bold")
    pen.text((h.x0 + pad, h.cy), name, nsize, WHITE, "Bold", "lm")
    phase = str(view.phase).upper()
    ps = max(layout.tertiary_font, int(h.h * 0.42))
    psize = _fit_size(phase, layout.width * 0.35, ps, "Semibold")
    pen.text((h.x1 - pad, h.cy), phase, psize, _rgba(GREY), "Semibold", "rm")

    fs = max(layout.tertiary_font, int(f.h * 0.5))
    dot_r = f.h * 0.17
    color = OK if view.tracking else WARN
    pen.circle((f.x0 + pad + dot_r, f.cy), dot_r, fill=_rgba(color))
    label = "TRACKING" if view.tracking else "NO POSE"
    pen.text((f.x0 + pad + dot_r * 2 + 8, f.cy), label, fs, WHITE, "Semibold", "lm")
    pen.text((f.x1 - pad, f.cy), "M menu    Q quit", fs, _rgba(GREY), "Medium", "rm")


def _draw_banner(pen, layout: WorkoutLayout, banner) -> None:
    box = layout.banner
    fill, fg = _BANNER_STYLE.get(getattr(banner, "kind", "info"), _BANNER_STYLE["info"])
    x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    bw, bh = box.w, box.h
    r = min(36.0, bh * 0.1 + 6)
    pen.rrect((x0 - 3, y0 - 3, x1 + 3, y1 + 3), r + 3, fill=(0, 0, 0, 120))
    if getattr(banner, "kind", "info") == "info":
        pen.rrect(box_t(box), r, fill=_rgba(fill, 235), outline=_rgba(WHITE, 70), width=2)
    else:
        pen.rrect(box_t(box), r, fill=_rgba(fill, 252))
    pad = max(6.0, bh * 0.06)
    icon = getattr(banner, "icon", None)
    double = icon in ("warning_up", "warning_down")
    text = str(getattr(banner, "text", ""))
    if icon is None:
        text_box = (x0 + pad, y0 + pad, x1 - pad, y1 - pad)
        icon_box = None
    elif bw >= 1.5 * bh:
        cell = min(bh * (1.25 if double else 0.95), bw * 0.4)
        icon_box = (x0 + pad, y0 + pad, x0 + pad + cell, y1 - pad)
        text_box = (x0 + 2 * pad + cell, y0 + pad, x1 - pad, y1 - pad)
    else:
        split = y0 + bh * 0.40
        icon_box = (x0 + pad, y0 + pad, x1 - pad, split)
        text_box = (x0 + pad, split, x1 - pad, y1 - pad)
    if icon_box is not None:
        _icon(pen, icon, icon_box, fg, fill)
    lines, size = _wrap_fit(text, text_box[2] - text_box[0], text_box[3] - text_box[1],
                            layout.banner_font, "Heavy")
    lh = size * 1.1
    cy = (text_box[1] + text_box[3]) / 2
    cx = (text_box[0] + text_box[2]) / 2
    top = cy - lh * len(lines) / 2 + lh / 2
    for i, line in enumerate(lines):
        pen.text((cx, top + i * lh), line, size, _rgba(fg), "Heavy", "mm")


def box_t(r: Rect):
    return (r.x0, r.y0, r.x1, r.y1)


def _draw_chip(pen, layout: WorkoutLayout, chip: str) -> None:
    box = layout.chip
    pen.rrect(box_t(box), box.h / 2, fill=_rgba(GUIDE, 130))
    size = _fit_size(chip, box.w * 0.72, max(layout.secondary_font, box.h * 0.5), "Semibold")
    arrow_dir = "down" if chip in ("LOWER", "LIE BACK") else "up" if chip == "UP" else None
    tx = box.cx
    if arrow_dir:
        ah = box.h * 0.5
        _block_arrow(pen, box.x0 + box.h * 0.6, box.cy, ah * 0.8, ah, arrow_dir, _rgba(WHITE, 200))
        tx = box.x0 + box.h * 1.0 + (box.w - box.h * 1.0) / 2
    pen.text((tx, box.cy), chip, size, _rgba(WHITE, 225), "Semibold", "mm")


def _draw_rep_card(pen, layout: WorkoutLayout, reps: int, flash: bool) -> None:
    box = layout.rep_card
    x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    if flash:
        e = 4
        x0, y0, x1, y1 = x0 - e, y0 - e, x1 + e, y1 + e
    w, h = x1 - x0, y1 - y0
    r = min(48.0, h * 0.16)
    if flash:
        pen.rrect((x0 - 5, y0 - 5, x1 + 5, y1 + 5), r + 4, fill=(0, 0, 0, 120))
        pen.rrect((x0, y0, x1, y1), r, fill=_rgba(OK, 250))
        fg, lab = INK, _rgba(INK, 230)
    else:
        pen.rrect((x0, y0, x1, y1), r, fill=_rgba(PANEL, 205), outline=_rgba(WHITE, 235),
                  width=max(2.0, h * 0.015))
        fg, lab = WHITE, _rgba(GREY)
    cx = (x0 + x1) / 2
    ls = max(layout.tertiary_font, h * 0.11)
    pen.text((cx, y0 + h * 0.14), "REPS", _fit_size("REPS", w * 0.8, ls, "Bold"), lab, "Bold", "mm")
    num = str(int(reps)) if isinstance(reps, (int, float)) and math.isfinite(reps) else str(reps)
    start = min(layout.rep_font * (1.1 if flash else 1.0), h * 0.74)
    size = _fit_size(num, w * 0.88, start, "Heavy")
    pen.text((cx, y0 + h * 0.58), num, size, fg, "Heavy", "mm")
    if flash:
        br = max(10.0, w * 0.13)
        c = (x1 - br * 0.3, y0 + br * 0.2)
        pen.circle(c, br, fill=_rgba(WHITE), outline=_rgba(OK), width=max(2.0, br * 0.12))
        pen.text(c, "+1", _fit_size("+1", br * 1.5, br * 1.1, "Heavy"), _rgba(INK), "Heavy", "mm")


def _draw_rings(pen, layout: WorkoutLayout) -> None:
    box = layout.rep_card
    c = (box.cx, box.cy)
    base = max(box.w, box.h) * 0.55
    for i, (k, a) in enumerate([(1.0, 150), (1.28, 100), (1.58, 60)]):
        pen.circle(c, base * k, outline=_rgba(OK, a), width=max(2.0, 9 - 2 * i))


def _gauge_frac(g, value: float) -> float:
    span = _num(g.start) - _num(g.goal)
    if span == 0:
        return 0.0
    return min(1.0, max(0.0, (_num(g.start) - value) / span))


def _draw_gauge(pen, layout: WorkoutLayout, g) -> None:
    box = layout.gauge
    x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    pw, ph = box.w, box.h
    try:
        reached = bool(g.reached)
    except Exception:
        reached = False
    col = OK if reached else GUIDE_LT
    r = min(34.0, pw * 0.18)
    pen.rrect((x0, y0, x1, y1), r, fill=_rgba(PANEL, 200),
              outline=_rgba(OK) if reached else None, width=max(2.0, pw * 0.03))
    label = str(g.label)
    pen.text((x0 + pw * 0.5, y0 + ph * 0.07), label,
             _fit_size(label, pw * 0.7, max(layout.tertiary_font, ph * 0.07), "Bold"),
             _rgba(GREY), "Bold", "mm")
    value = g.value
    has_value = value is not None and math.isfinite(_num(value, math.nan))
    vtext = f"{_num(value):.0f}°" if has_value else "--"
    pen.text((x0 + pw * 0.5, y0 + ph * 0.17), vtext,
             _fit_size(vtext, pw * 0.8, max(layout.secondary_font * 1.6, ph * 0.12), "Heavy"),
             _rgba(col), "Heavy", "mm")
    if reached:
        _check(pen, x1 - pw * 0.17, y0 + ph * 0.07, pw * 0.2, _rgba(OK), max(2.0, pw * 0.04))

    top_goal = str(g.label).upper() == "HIP"
    bt, bb = y0 + ph * 0.28, y1 - ph * 0.05
    bw = pw * 0.26
    bcx = x0 + pw * 0.28
    bx0, bx1 = bcx - bw / 2, bcx + bw / 2

    def Y(a: float) -> float:
        f = _gauge_frac(g, a)
        return bb - f * (bb - bt) if top_goal else bt + f * (bb - bt)
    pen.rrect((bx0, bt, bx1, bb), bw * 0.4, fill=(255, 255, 255, 55))
    ty, ey = Y(_num(g.target)), Y(_num(g.goal))
    zt, zb = sorted((ty, ey))
    if zb - zt >= 1:
        pen.rrect((bx0, zt, bx1, zb), min(10.0, bw * 0.2), fill=_rgba(OK, 150))
    if has_value:
        vy, sy = Y(_num(value)), Y(_num(g.start))
        ft, fb = sorted((vy, sy))
        if fb - ft >= 1:
            pen.rrect((bx0 + bw * 0.15, ft, bx1 - bw * 0.15, fb), min(8.0, bw * 0.15),
                      fill=_rgba(col, 215))
    lw = max(2.0, pw * 0.03)
    pen.line([(bx0 - bw * 0.25, ty), (bx1 + bw * 0.25, ty)], lw, _rgba(WHITE), cap=False)
    ttext = f"{_num(g.target):.0f}°"
    tx0 = bx1 + pw * 0.2
    shift = (-0.5 if not top_goal else 0.5) * layout.secondary_font
    pen.text((tx0, ty + shift), ttext,
             _fit_size(ttext, x1 - tx0 - pw * 0.04, layout.secondary_font, "Heavy"),
             WHITE, "Heavy", "lm")
    if has_value:
        pen.rrect((bx0 - bw * 0.25, vy - 3, bx1 + bw * 0.25, vy + 3), 3, fill=_rgba(col))
        s = pw * 0.07
        pen.poly([(bx1 + bw * 0.25 + 2, vy), (bx1 + bw * 0.25 + 2 + s * 1.4, vy - s),
                  (bx1 + bw * 0.25 + 2 + s * 1.4, vy + s)], _rgba(col))


def _fmt_time(seconds: float) -> str:
    s = int(max(0.0, min(_num(seconds), 99 * 3600)))
    return f"{s // 60}:{s % 60:02d}"


def _draw_timer(pen, layout: WorkoutLayout, view) -> None:
    box = layout.timer
    R = min(box.w, box.h) / 2
    if R < 6:
        return
    c = (box.cx, box.cy)
    r = R * 0.9
    thick = r * 0.16
    hold = view.hold_s
    active = hold is not None
    secs = _num(hold) if active else 0.0
    pen.circle(c, R, fill=_rgba(PANEL, 190))
    pen.circle(c, r, outline=(255, 255, 255, 60), width=thick)
    frac = (max(0.0, secs) % 10) / 10 if active else 0.0
    if frac > 0.003:
        inner = (c[0] - r + thick / 2, c[1] - r + thick / 2, c[0] + r - thick / 2,
                 c[1] + r - thick / 2)
        pen.arc(inner, -90, -90 + 360 * frac, thick, _rgba(GUIDE_LT))
    pen.line([(c[0], c[1] - r - thick * 0.3), (c[0], c[1] - r + thick * 1.3)],
             max(2.0, thick * 0.18), _rgba(WHITE), cap=False)
    iw = r * 1.45
    pen.text((c[0], c[1] - r * 0.50), "HOLD", _fit_size("HOLD", iw, r * 0.24, "Heavy"),
             _rgba(GUIDE_LT), "Heavy", "mm")
    ttxt = _fmt_time(secs)
    pen.text((c[0], c[1] + r * 0.02), ttxt, _fit_size(ttxt, iw, r * 0.62, "Heavy"),
             _rgba(WHITE if active else GREY), "Heavy", "mm")
    nxt = view.next_callout_s
    if active and nxt is not None:
        ntxt = f"next call-out {_fmt_time(nxt)}"
        pen.text((c[0], c[1] + r * 0.56), ntxt, _fit_size(ntxt, iw, r * 0.14, "Semibold"),
                 _rgba(GREY), "Semibold", "mm")


def _draw_summary(pen, layout: WorkoutLayout, summary) -> None:
    from fitness_coach.events import ALL_CUE_TEXT

    pen.rect((0, 0, layout.width, layout.height), (0, 0, 0, 140))
    card = layout.summary
    x0, y0, x1, y1 = card.x0, card.y0, card.x1, card.y1
    cw, ch = card.w, card.h
    pen.rrect((x0 - 4, y0 - 4, x1 + 4, y1 + 4), 40, fill=(0, 0, 0, 120))
    pen.rrect(box_t(card), min(60.0, ch * 0.04 + 12), fill=_rgba(PANEL, 245),
              outline=_rgba(WHITE, 60), width=2)
    cx = (x0 + x1) / 2
    px = cw * 0.07
    inner_w = cw - 2 * px

    ty = y0 + ch * 0.06
    cr = ch * 0.022
    tsz = _fit_size("SET COMPLETE", inner_w * 0.7, max(layout.secondary_font, ch * 0.032), "Bold")
    tw = _length(_load_font(tsz, "Bold"), "SET COMPLETE")
    gx = cx - tw / 2 - cr * 1.6
    pen.circle((gx, ty), cr, fill=_rgba(OK))
    _check(pen, gx, ty, cr * 1.2, _rgba(INK), max(1.5, cr * 0.28))
    pen.text((gx + cr * 1.6, ty), "SET COMPLETE", tsz, _rgba(GREY), "Bold", "lm")

    ex = str(summary.exercise)
    pen.text((cx, y0 + ch * 0.15), ex, _fit_size(ex, inner_w, ch * 0.075, "Heavy"), WHITE,
             "Heavy", "mm")

    gb = (x0 + px, y0 + ch * 0.22, x1 - px, y0 + ch * 0.50)
    pen.rrect(gb, min(48.0, ch * 0.04), fill=_rgba(OK))
    gh = gb[3] - gb[1]
    if summary.hold_s is not None:
        big, cap = _fmt_time(summary.hold_s), "HELD"
    elif summary.reps is not None:
        big, cap = str(summary.reps), "REPS"
    else:
        big, cap = "--", ""
    pen.text((cx, gb[1] + gh * 0.45), big, _fit_size(big, inner_w * 0.9, gh * 0.62, "Heavy"),
             _rgba(INK), "Heavy", "mm")
    pen.text((cx, gb[1] + gh * 0.86), cap, _fit_size(cap, inner_w, gh * 0.16, "Bold"),
             _rgba(INK, 230), "Bold", "mm")

    counts = dict(summary.cue_counts or {})
    sb = (x0 + px, y0 + ch * 0.52, x1 - px, y0 + ch * 0.65)
    pen.rrect(sb, min(36.0, ch * 0.03), fill=(255, 255, 255, 30))
    sh = sb[3] - sb[1]
    if summary.best_label is not None:
        stitle = f"DEEPEST {summary.best_label}"
        sval = f"{_num(summary.best_angle):.0f}°" if summary.best_angle is not None else "--"
    else:
        stitle = "FORM"
        total = sum(counts.values())
        sval = "CLEAN" if total == 0 else f"{total} FIX" + ("" if total == 1 else "ES")
    pen.text((sb[0] + sh * 0.3, (sb[1] + sb[3]) / 2), stitle,
             _fit_size(stitle, inner_w * 0.5, sh * 0.3, "Bold"), _rgba(GREY), "Bold", "lm")
    pen.text((sb[2] - sh * 0.3, (sb[1] + sb[3]) / 2), sval,
             _fit_size(sval, inner_w * 0.42, sh * 0.62, "Heavy"), _rgba(OK), "Heavy", "rm")

    lab = "FORM CUES THIS HOLD" if summary.hold_s is not None else "FORM CUES THIS SET"
    pen.text((x0 + px, y0 + ch * 0.69), lab, _fit_size(lab, inner_w, ch * 0.027, "Bold"),
             _rgba(GREY), "Bold", "lm")
    items = list(counts.items())[:3]
    ph = ch * 0.07
    py = y0 + ch * 0.725
    if not items:
        pen.rrect((x0 + px, py, x1 - px, py + ph), ph / 2, fill=_rgba(OK, 60))
        msg = "NO FORM CUES"
        pen.text((cx, py + ph / 2), msg, _fit_size(msg, inner_w * 0.8, ph * 0.5, "Heavy"),
                 _rgba(OK), "Heavy", "mm")
    for kind, n in items:
        pen.rrect((x0 + px, py, x1 - px, py + ph), ph / 2, fill=_rgba(WARN, 235))
        _warn_triangle(pen, x0 + px + ph * 0.6, py + ph / 2, ph * 0.55, _rgba(INK), _rgba(WARN))
        name = ALL_CUE_TEXT.get(kind, str(kind)).upper()
        pen.text((x0 + px + ph * 1.1, py + ph / 2), name,
                 _fit_size(name, inner_w * 0.6, ph * 0.5, "Heavy"), _rgba(INK), "Heavy", "lm")
        pen.text((x1 - px - ph * 0.4, py + ph / 2), f"×{n}", ph * 0.55, _rgba(INK), "Heavy",
                 "rm")
        py += ph * 1.15


def render_workout(frame_bgr, pose, view, layout: WorkoutLayout, coach_name: str) -> np.ndarray:
    W, H = layout.width, layout.height
    base = np.empty((H, W, 3), dtype=np.uint8)
    base[:] = BG
    frame = _as_bgr(frame_bgr)
    v = layout.video
    if frame is not None:
        interp = cv2.INTER_AREA if frame.shape[1] > v.w else cv2.INTER_LINEAR
        small = cv2.resize(frame, (v.w, v.h), interpolation=interp)
        base[v.y0:v.y1, v.x0:v.x1] = cv2.cvtColor(cv2.convertScaleAbs(small, alpha=0.5),
                                                   cv2.COLOR_BGR2RGB)
    else:
        base[v.y0:v.y1, v.x0:v.x1] = (0, 0, 0)
    pen = _Pen(Image.fromarray(base))

    if view.rep_flash and view.reps is not None:
        _draw_rings(pen, layout)
    if pose is not None and frame is not None:
        try:
            _draw_skeleton(pen, pose, frame.shape, v, coach_name, view)
        except Exception:
            pass
    _draw_header_footer(pen, layout, view)
    _draw_banner(pen, layout, view.banner)
    if view.chip:
        _draw_chip(pen, layout, str(view.chip))
    if view.reps is not None:
        _draw_rep_card(pen, layout, view.reps, bool(view.rep_flash))
    if view.gauge is not None:
        _draw_gauge(pen, layout, view.gauge)
    if coach_name == "plank" or view.hold_s is not None:
        _draw_timer(pen, layout, view)
    if view.summary is not None:
        _draw_summary(pen, layout, view.summary)
    return cv2.cvtColor(np.asarray(pen.img), cv2.COLOR_RGB2BGR)


# ---- start screen ---------------------------------------------------------------
def _kind_of(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalpha())


def render_start(layout: StartLayout, names: list[str], status: str) -> np.ndarray:
    W, H = layout.width, layout.height
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    top, bot = np.array((10, 16, 30), np.float32), np.array((22, 34, 58), np.float32)
    grad = (top * (1 - t) + bot * t).astype(np.uint8)
    base = np.ascontiguousarray(np.broadcast_to(grad, (H, W, 3)))
    pen = _Pen(Image.fromarray(base))
    m = min(W, H)

    title = layout.title
    ts = _fit_size("FITNESS COACH", title.w * 0.9, title.h * (0.5 if layout.landscape else 0.42),
                   "Heavy")
    if layout.landscape:
        pen.text((title.x0, title.y0 + title.h * 0.38), "FITNESS COACH", ts, WHITE, "Heavy", "lm")
        sub_xy, sub_a = (title.x0, title.y0 + title.h * 0.82), "lm"
    else:
        pen.text((title.cx, title.y0 + title.h * 0.40), "FITNESS COACH", ts, WHITE, "Heavy", "mm")
        sub_xy, sub_a = (title.cx, title.y0 + title.h * 0.82), "mm"
    sub = "What are we training today?"
    pen.text(sub_xy, sub, _fit_size(sub, title.w * 0.9, max(10, ts * 0.5), "Semibold"),
             _rgba(GREY), "Semibold", sub_a)

    for i, tile in enumerate(layout.tiles):
        name = str(names[i]) if i < len(names) else ""
        w, h = tile.w, tile.h
        scale = min(w / 427, h / 600) if layout.landscape else min(w / 502, h / 650)
        pen.rrect((tile.x0, tile.y0 + 4, tile.x1, tile.y1 + 4), 44 * scale, fill=(0, 0, 0, 90))
        pen.rrect(box_t(tile), 44 * scale, fill=_rgba(TILE), outline=_rgba(GUIDE_LT, 200),
                  width=max(2.0, 4 * scale))
        _pictogram(pen, (tile.x0 + w * 0.12, tile.y0 + h * 0.17, tile.x1 - w * 0.12,
                         tile.y0 + h * 0.65), _kind_of(name), WHITE, 9 * scale)
        k = min(120 * scale, w * 0.4)
        kb = (tile.x0 + 26 * scale, tile.y0 + 26 * scale,
              tile.x0 + 26 * scale + k, tile.y0 + 26 * scale + k)
        pen.rrect(kb, 28 * scale, fill=_rgba(WHITE))
        pen.text(((kb[0] + kb[2]) / 2, (kb[1] + kb[3]) / 2), str(i + 1), k * 0.73, _rgba(INK),
                 "Heavy", "mm")
        nsz = _fit_size(name, w - 40 * scale, 92 * scale, "Heavy")
        pen.text((tile.cx, tile.y0 + h * 0.76), name, nsz, WHITE, "Heavy", "mm")
        sub = "Hold timer" if _kind_of(name) == "plank" else "Counts reps"
        pen.text((tile.cx, tile.y0 + h * 0.90), sub, _fit_size(sub, w * 0.9, 38 * scale, "Semibold"),
                 _rgba(GREY), "Semibold", "mm")

    hint = layout.hint
    pen.rrect(box_t(hint), hint.h / 2, fill=_rgba(GUIDE))
    htxt = f"Click a tile or press 1 - {max(1, len(layout.tiles))}"
    pen.text((hint.cx, hint.cy), htxt, _fit_size(htxt, hint.w * 0.9, hint.h * 0.55, "Heavy"),
             WHITE, "Heavy", "mm")

    st = layout.status
    stext = str(status)
    bad = any(w in stext.lower() for w in ("no camera", "error", "cannot", "not "))
    ssz = _fit_size(stext, st.w * 0.85, max(10, min(st.h * 0.4, 0.034 * m)), "Semibold")
    sw = _length(_load_font(ssz, "Semibold"), stext)
    dot_r = ssz * 0.35
    sx = st.cx - (sw + dot_r * 2 + 12) / 2
    sy = st.y0 + st.h * 0.3
    pen.circle((sx + dot_r, sy), dot_r, fill=_rgba(WARN if bad else OK))
    pen.text((sx + dot_r * 2 + 12, sy), stext, ssz, _rgba(WHITE, 230), "Semibold", "lm")
    pen.text((st.cx, st.y0 + st.h * 0.78), "Q  quit", _fit_size("Q  quit", st.w, ssz * 0.85, "Medium"),
             _rgba(GREY), "Medium", "mm")
    return cv2.cvtColor(np.asarray(pen.img), cv2.COLOR_RGB2BGR)
