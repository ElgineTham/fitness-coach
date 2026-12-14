"""Static UI mockups for the fitness-coach app (Pillow + OpenCV only).

Run:  /Users/elginetham/Desktop/fitness-coach/.venv/bin/python mockup.py
All drawing goes through `Pen`, which works in LOGICAL window coordinates and
renders at 2x supersampling for anti-aliasing (the same approach can be reused
in the app: draw an RGBA overlay with Pillow, alpha-blend it onto the frame).
"""
import json
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
S = 2  # supersampling

# ---- palette (RGBA) --------------------------------------------------------
GUIDE = (0, 122, 230)      # blue: guidance (what to do next)
GUIDE_LT = (90, 200, 255)  # cyan: live marker / skeleton highlight
OK = (48, 209, 88)         # green: success / target reached
WARN = (255, 149, 0)       # orange: form warning
WHITE = (255, 255, 255)
INK = (10, 14, 22)         # dark text on bright fills
PANEL = (8, 12, 20)        # dark translucent panel
GREY = (170, 180, 195)


def rgba(c, a=255):
    return (c[0], c[1], c[2], a)


# ---- fonts ------------------------------------------------------------------
_fonts = {}


def font(size, weight="Bold"):
    key = (round(size * S), weight)
    if key not in _fonts:
        f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", key[0])
        f.set_variation_by_name(weight)
        _fonts[key] = f
    return _fonts[key]


def text_width(s, size, weight="Bold"):
    return font(size, weight).getlength(s) / S


def fit_size(s, max_w, start, weight="Bold"):
    size = start
    while size > 10 and text_width(s, size, weight) > max_w:
        size -= 2
    return size


# ---- Pen --------------------------------------------------------------------
class Pen:
    def __init__(self, base, W, H):
        self.W, self.H = W, H
        self.img = base.resize((W * S, H * S), Image.LANCZOS).convert("RGBA")

    def _put(self, bbox, fn):
        x0, y0, x1, y1 = bbox
        x0, y0 = max(0, math.floor(x0) - 2), max(0, math.floor(y0) - 2)
        x1, y1 = min(self.W, math.ceil(x1) + 2), min(self.H, math.ceil(y1) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        layer = Image.new("RGBA", (int((x1 - x0) * S), int((y1 - y0) * S)), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        fn(d, lambda x, y: ((x - x0) * S, (y - y0) * S))
        self.img.alpha_composite(layer, (int(x0 * S), int(y0 * S)))

    def rrect(self, box, r, fill=None, outline=None, width=0):
        def fn(d, T):
            d.rounded_rectangle([T(box[0], box[1]), T(box[2], box[3])], radius=r * S,
                                fill=fill, outline=outline, width=int(width * S))
        self._put((box[0] - width, box[1] - width, box[2] + width, box[3] + width), fn)

    def ellipse(self, box, fill=None, outline=None, width=0):
        def fn(d, T):
            d.ellipse([T(box[0], box[1]), T(box[2], box[3])], fill=fill,
                      outline=outline, width=int(width * S))
        self._put((box[0] - width, box[1] - width, box[2] + width, box[3] + width), fn)

    def circle(self, c, r, **kw):
        self.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), **kw)

    def poly(self, pts, fill):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]

        def fn(d, T):
            d.polygon([T(*p) for p in pts], fill=fill)
        self._put((min(xs), min(ys), max(xs), max(ys)), fn)

    def line(self, pts, width, fill, cap=True):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        m = width

        def fn(d, T):
            tp = [T(*p) for p in pts]
            d.line(tp, fill=fill, width=int(width * S), joint="curve")
            if cap:
                r = width * S / 2
                for x, y in (tp[0], tp[-1]):
                    d.ellipse([x - r, y - r, x + r, y + r], fill=fill)
        self._put((min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m), fn)

    def dashed(self, p0, p1, width, fill, dash=22, gap=16):
        L = math.dist(p0, p1)
        ux, uy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
        t = 0
        while t < L:
            e = min(t + dash, L)
            self.line([(p0[0] + ux * t, p0[1] + uy * t), (p0[0] + ux * e, p0[1] + uy * e)],
                      width, fill, cap=False)
            t += dash + gap

    def arc(self, box, start, end, width, fill):
        def fn(d, T):
            d.arc([T(box[0], box[1]), T(box[2], box[3])], start, end, fill=fill,
                  width=int(width * S))
        self._put((box[0] - width, box[1] - width, box[2] + width, box[3] + width), fn)

    def pie(self, box, start, end, fill):
        def fn(d, T):
            d.pieslice([T(box[0], box[1]), T(box[2], box[3])], start, end, fill=fill)
        self._put(box, fn)

    def text(self, xy, s, size, fill=WHITE, weight="Bold", anchor="la"):
        f = font(size, weight)

        def fn(d, T):
            d.text(T(*xy), s, font=f, fill=fill, anchor=anchor)
        tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        bx = tmp.textbbox((xy[0] * S, xy[1] * S), s, font=f, anchor=anchor)
        self._put((bx[0] / S, bx[1] / S, bx[2] / S, bx[3] / S), fn)

    def result(self):
        return self.img.resize((self.W, self.H), Image.LANCZOS).convert("RGB")


# ---- backgrounds ------------------------------------------------------------
def camera_bg(name, dim=0.5, blur=0):
    img = cv2.imread(os.path.join(HERE, f"bg_{name}.jpg"))
    img = cv2.resize(img, (1080, 1920))
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = (img.astype(np.float32) * dim).clip(0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def gradient_bg(W, H, top=(10, 16, 30), bottom=(22, 34, 58)):
    t = np.linspace(0, 1, H)[:, None, None]
    arr = (np.array(top) * (1 - t) + np.array(bottom) * t).astype(np.uint8)
    arr = np.repeat(arr, W, axis=1)
    return Image.fromarray(arr)


# ---- icons ------------------------------------------------------------------
def block_arrow(pen, cx, cy, w, h, direction, fill, outline=None):
    """Chunky block arrow centred on (cx, cy). direction 'up' or 'down'."""
    head_h, shaft_w = h * 0.52, w * 0.46
    pts = [(0, -h / 2), (w / 2, -h / 2 + head_h), (shaft_w / 2, -h / 2 + head_h),
           (shaft_w / 2, h / 2), (-shaft_w / 2, h / 2), (-shaft_w / 2, -h / 2 + head_h),
           (-w / 2, -h / 2 + head_h)]
    sgn = 1 if direction == "up" else -1
    pts = [(cx + x, cy + sgn * y) for x, y in pts]
    if outline:
        grow = [(cx + (x - cx) * 1.06, cy + (y - cy) * 1.06) for x, y in pts]
        pen.poly(grow, outline)
    pen.poly(pts, fill)


def curl_arrow2(pen, cx, cy, size, color):
    """Sit-up 'curl up' arrow: starts low-left, sweeps right, then rises (head up)."""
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


def check(pen, cx, cy, size, color, width=None):
    width = width or size * 0.22
    pen.line([(cx - size * 0.42, cy + size * 0.02), (cx - size * 0.12, cy + size * 0.32),
              (cx + size * 0.46, cy - size * 0.34)], width, color)


def warn_triangle(pen, cx, cy, size, fill, fg):
    h = size * 0.9
    pts = [(cx, cy - h / 2), (cx + size / 2, cy + h / 2), (cx - size / 2, cy + h / 2)]
    pen.poly(pts, fill)
    pen.line([(cx, cy - h * 0.12), (cx, cy + h * 0.14)], size * 0.11, fg)
    pen.circle((cx, cy + h * 0.32), size * 0.065, fill=fg)


# ---- pictograms (start tiles): joints in a 0..100 box, side view -------------
FIGURES = {
    "squat": dict(head=(52, 14), chain=[(50, 28), (30, 58), (62, 62), (56, 90), (72, 90)],
                  arm=[(50, 30), (84, 34)], ground=92),
    "pushup": dict(head=(12, 46), chain=[(22, 56), (58, 62), (92, 70)],
                   arm=[(22, 56), (22, 86)], ground=88),
    "situp": dict(head=(36, 18), chain=[(32, 34), (36, 84), (74, 52), (80, 84)],
                  arm=[(32, 36), (54, 28), (42, 22)], ground=88),
    "plank": dict(head=(12, 56), chain=[(22, 64), (58, 68), (92, 74)],
                  arm=[(22, 64), (22, 84), (8, 84)], ground=86),
}


def pictogram(pen, box, kind, color=WHITE, lw=7):
    x0, y0, x1, y1 = box
    sz = min(x1 - x0, y1 - y0)
    ox, oy = x0 + (x1 - x0 - sz) / 2, y0 + (y1 - y0 - sz) / 2

    def P(p):
        return (ox + p[0] / 100 * sz, oy + p[1] / 100 * sz)
    f = FIGURES[kind]
    g = P((0, f["ground"]))[1]
    pen.line([(ox, g + lw), (ox + sz, g + lw)], lw * 0.6, rgba(WHITE, 90))
    pen.line([P(p) for p in f["chain"]], lw * sz / 160, rgba(color))
    pen.line([P(p) for p in f["arm"]], lw * sz / 190, rgba(color))
    hx, hy = P(f["head"])
    pen.circle((hx, hy), sz * 0.075, fill=rgba(color))


# ---- skeleton ---------------------------------------------------------------
LIMBS = [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
         ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
         ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
         ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
         ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
         ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
         ("nose", "left_eye"), ("nose", "right_eye")]

with open(os.path.join(HERE, "poses.json")) as _f:
    POSES = json.load(_f)


def kp(name, key):
    return tuple(POSES[name]["keypoints"][key][:2])


def best_side(name, joints):
    def conf(side):
        return sum(POSES[name]["keypoints"][f"{side}_{j}"][2] for j in joints)
    return "left" if conf("left") >= conf("right") else "right"


def angle_at(a, b, c):
    v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    d = math.degrees(math.atan2(v1[0] * v2[1] - v1[1] * v2[0], v1[0] * v2[0] + v1[1] * v2[1]))
    return abs(d)


def draw_skeleton(pen, name, joints, color, wedge=None):
    """Faded full skeleton + bright chain over the measured joints (one side).
    wedge=(a, vertex, c, color) draws an angle wedge at the vertex."""
    side = best_side(name, joints)
    for a, b in LIMBS:
        pen.line([kp(name, a), kp(name, b)], 4, rgba(WHITE, 85))
    for k in POSES[name]["keypoints"]:
        x, y = kp(name, k)
        pen.circle((x, y), 6, fill=rgba(WHITE, 100))
    pts = [kp(name, f"{side}_{j}") for j in joints]
    if wedge:
        a, v, c, wc = wedge
        pa, pv, pc = (kp(name, f"{side}_{wedge[i]}") for i in range(3))
        a1 = math.degrees(math.atan2(pa[1] - pv[1], pa[0] - pv[0])) % 360
        a2 = math.degrees(math.atan2(pc[1] - pv[1], pc[0] - pv[0])) % 360
        lo, hi = sorted((a1, a2))
        if hi - lo > 180:
            lo, hi = hi, lo + 360
        r = 95
        pen.pie((pv[0] - r, pv[1] - r, pv[0] + r, pv[1] + r), lo, hi, rgba(wc, 110))
    pen.line(pts, 24, (0, 0, 0, 150))
    pen.line(pts, 14, rgba(color))
    for p in pts:
        pen.circle(p, 20, fill=(0, 0, 0, 170))
        pen.circle(p, 15, fill=rgba(WHITE), outline=rgba(color), width=6)
    return side, pts


# ---- HUD components -----------------------------------------------------------
def header(pen, W, name, set_label, phase):
    pen.rrect((0, 0, W, 104), 0, fill=rgba(PANEL, 175))
    pen.text((36, 52), name.upper(), 54, WHITE, anchor="lm")
    right = f"{set_label}   |   {phase}"
    pen.text((W - 36, 52), right, 40, rgba(GREY), "Semibold", anchor="rm")


def footer(pen, W, H, tracking=True):
    y0 = H - 84
    pen.rrect((0, y0, W, H), 0, fill=rgba(PANEL, 160))
    if tracking:
        pen.circle((48, y0 + 42), 12, fill=rgba(OK))
        pen.text((74, y0 + 42), "TRACKING", 34, WHITE, "Semibold", anchor="lm")
    pen.text((W - 36, y0 + 42), "Q  quit        R  restart set", 32, rgba(GREY), "Medium", anchor="rm")


def banner(pen, box, color, text, text_color, icon_fn, icon_w, icon2_fn=None, alpha=252):
    """Primary instruction banner. icon_fn(pen, cx, cy, h) draws left icon."""
    x0, y0, x1, y1 = box
    pen.rrect((x0 - 4, y0 - 4, x1 + 4, y1 + 4), 40, fill=(0, 0, 0, 120))
    pen.rrect(box, 36, fill=rgba(color, alpha))
    h = y1 - y0
    icon_fn(pen, x0 + 40 + icon_w / 2, (y0 + y1) / 2, h)
    right_pad = 40
    tx0 = x0 + 40 + icon_w + 30
    tx1 = x1 - right_pad
    if icon2_fn:
        icon2_fn(pen, x1 - 40 - icon_w * 0.4, (y0 + y1) / 2, h)
        tx1 -= icon_w * 0.8 + 30
    size = fit_size(text, tx1 - tx0, 190, "Heavy")
    pen.text(((tx0 + tx1) / 2, (y0 + y1) / 2 + size * 0.04), text, size, rgba(text_color),
             "Heavy", anchor="mm")


def rep_rings(pen, box):
    c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    for i, (r, a) in enumerate([(250, 150), (320, 100), (395, 60)]):
        pen.circle(c, r, outline=rgba(OK, a), width=14 - i * 3)


def rep_card(pen, box, n, label="REPS", flash=False):
    x0, y0, x1, y1 = box
    cx = (x0 + x1) / 2
    if flash:
        pen.rrect((x0 - 6, y0 - 6, x1 + 6, y1 + 6), 52, fill=(0, 0, 0, 120))
        pen.rrect(box, 48, fill=rgba(OK, 250))
        fg, lab = INK, rgba(INK, 230)
    else:
        pen.rrect(box, 48, fill=rgba(PANEL, 205), outline=rgba(WHITE, 235), width=5)
        fg, lab = WHITE, rgba(GREY)
    pen.text((cx, y0 + 52), label, 44, lab, "Bold", anchor="mm")
    size = int((y1 - y0) * 0.78)
    size = fit_size(str(n), (x1 - x0) - 40, size, "Heavy")
    pen.text((cx, y0 + (y1 - y0) * 0.60), str(n), size, fg, "Heavy", anchor="mm")


def gauge(pen, box, title, value, target, start, end, goal, state="moving",
          zone_label="", unit="°"):
    """Vertical angle gauge. `start` = angle at the far end, `end` = angle at
    the goal end; goal is 'bottom' or 'top' (the direction of the arrow)."""
    x0, y0, x1, y1 = box
    col = OK if state == "reached" else GUIDE_LT
    pen.rrect(box, 34, fill=rgba(PANEL, 200),
              outline=rgba(OK) if state == "reached" else None, width=6)
    cx = x0 + 56
    pen.text((cx + 22, y0 + 38), title, 32, rgba(GREY), "Bold", anchor="mm")
    pen.text((cx + 26, y0 + 104), f"{int(value)}{unit}", 62, rgba(col), "Heavy", anchor="mm")
    bt, bb = y0 + 190, y1 - 34
    bw = 52
    bx0, bx1 = cx - bw / 2, cx + bw / 2

    def Y(a):
        f = (start - a) / (start - end)
        return bt + f * (bb - bt) if goal == "bottom" else bb - f * (bb - bt)
    pen.rrect((bx0, bt, bx1, bb), 20, fill=(255, 255, 255, 55))
    ty, ey = Y(target), Y(end)
    zt, zb = sorted((ty, ey))
    pen.rrect((bx0, zt, bx1, zb), 10, fill=rgba(OK, 150))  # target zone
    # progress fill from the start end to the current value
    vy, sy = Y(value), Y(start)
    ft, fb = sorted((vy, sy))
    pen.rrect((bx0 + 8, ft, bx1 - 8, fb), 8, fill=rgba(col, 215))
    # target line
    pen.line([(bx0 - 14, ty), (bx1 + 14, ty)], 7, rgba(WHITE), cap=False)
    pen.text((bx1 + 22, ty + (-26 if goal == "bottom" else 26)), f"{int(target)}{unit}", 44,
             WHITE, "Heavy", anchor="lm")
    if zone_label:
        zy = (zt + zb) / 2 + (14 if goal == "bottom" else -14)
        pen.text((bx1 + 22, zy), zone_label, 28, rgba(OK), "Bold", anchor="lm")
    # marker
    pen.rrect((bx0 - 12, vy - 6, bx1 + 12, vy + 6), 6, fill=rgba(col))
    pen.poly([(bx1 + 14, vy), (bx1 + 40, vy - 18), (bx1 + 40, vy + 18)], rgba(col))
    if state == "reached":
        check(pen, x1 - 38, y0 + 38, 40, rgba(OK), 9)


def timer_ring(pen, c, r, seconds, thick=40, label="HOLD"):
    m, s = divmod(int(seconds), 60)
    frac = (seconds % 10) / 10
    pen.circle(c, r + 18, fill=rgba(PANEL, 190))
    pen.circle(c, r, outline=(255, 255, 255, 60), width=thick)
    box = (c[0] - r + thick / 2, c[1] - r + thick / 2, c[0] + r - thick / 2, c[1] + r - thick / 2)
    pen.arc(box, -90, -90 + 360 * frac, thick, rgba(GUIDE_LT))
    # 10-s tick marks around the ring (every 10 s = full lap, so tick at top only)
    pen.line([(c[0], c[1] - r - 12), (c[0], c[1] - r + thick + 12)], 8, rgba(WHITE), cap=False)
    pen.text((c[0], c[1] - r * 0.50), label, 64, rgba(GUIDE_LT), "Heavy", anchor="mm")
    pen.text((c[0], c[1] + r * 0.02), f"{m}:{s:02d}", 190, WHITE, "Heavy", anchor="mm")
    nxt = (int(seconds) // 10 + 1) * 10
    pen.text((c[0], c[1] + r * 0.56), f"next call-out  {nxt // 60}:{nxt % 60:02d}", 38,
             rgba(GREY), "Semibold", anchor="mm")


def pill(pen, box, color, text, text_color, icon=None, size=64):
    x0, y0, x1, y1 = box
    pen.rrect(box, (y1 - y0) / 2, fill=rgba(color, 240))
    mid = (y0 + y1) / 2
    if icon == "check":
        check(pen, x0 + 70, mid, 54, rgba(text_color), 11)
        pen.text(((x0 + 120 + x1) / 2, mid + 2), text, size, rgba(text_color), "Heavy", anchor="mm")
    elif icon == "warn":
        warn_triangle(pen, x0 + 70, mid, 62, rgba(text_color), rgba(color))
        pen.text(((x0 + 120 + x1) / 2, mid + 2), text, size, rgba(text_color), "Heavy", anchor="mm")
    else:
        pen.text(((x0 + x1) / 2, mid + 2), text, size, rgba(text_color), "Heavy", anchor="mm")


# ---- scenes -----------------------------------------------------------------
W, H = 1080, 1920
BANNER = (30, 124, 1050, 474)
REPCARD = (30, 502, 400, 850)
GAUGE = (24, 884, 216, 1720)


def workout_base(name, exercise, set_label, phase):
    pen = Pen(camera_bg(name), W, H)
    header(pen, W, exercise, set_label, phase)
    footer(pen, W, H)
    return pen


def squat_angles():
    side = best_side("squat", ["shoulder", "hip", "knee", "ankle"])
    return angle_at(kp("squat", f"{side}_hip"), kp("squat", f"{side}_knee"),
                    kp("squat", f"{side}_ankle"))


def arrow_icon(direction, color, outline=None):
    def f(pen, cx, cy, h):
        block_arrow(pen, cx, cy, h * 0.62, h * 0.80, direction, rgba(color), outline)
    return f


def squat_lower():
    pen = workout_base("squat", "Squat", "SET 1", "GOING DOWN")
    draw_skeleton(pen, "squat", ["shoulder", "hip", "knee", "ankle"], GUIDE_LT,
                  wedge=("hip", "knee", "ankle", GUIDE_LT))
    banner(pen, BANNER, GUIDE, "LOWER", WHITE, arrow_icon("down", WHITE), 220)
    rep_card(pen, REPCARD, 3)
    gauge(pen, GAUGE, "KNEE", 109, 90, 170, 60, "bottom", "moving", "DEEP")
    pen.rrect((430, 520, 1050, 640), 36, fill=rgba(PANEL, 190))
    pen.text((740, 560), "Sit back and down", 44, rgba(WHITE, 240), "Semibold", anchor="mm")
    pen.text((740, 609), "until the marker turns green", 34, rgba(GREY), "Medium", anchor="mm")
    return pen.result()


def squat_up():
    pen = workout_base("squat", "Squat", "SET 1", "GOING UP")
    draw_skeleton(pen, "squat", ["shoulder", "hip", "knee", "ankle"], OK,
                  wedge=("hip", "knee", "ankle", OK))
    banner(pen, BANNER, GUIDE, "UP", WHITE, arrow_icon("up", WHITE), 220)
    rep_card(pen, REPCARD, 3)
    gauge(pen, GAUGE, "KNEE", 84, 90, 170, 60, "bottom", "reached", "DEEP")
    pill(pen, (430, 520, 1050, 620), OK, "DEPTH REACHED", INK, "check", 44)
    return pen.result()


def squat_rep_counted():
    pen = workout_base("squat", "Squat", "SET 1", "TOP")
    draw_skeleton(pen, "squat", ["shoulder", "hip", "knee", "ankle"], OK)
    rep_rings(pen, (30, 482, 440, 862))
    banner(pen, BANNER, OK, "REP 4", INK,
           lambda p, cx, cy, h: check(p, cx, cy, h * 0.62, rgba(INK), h * 0.13), 220)
    rep_card(pen, (30, 482, 440, 862), 4, flash=True)
    # "+1" bubble popping off the number
    pen.circle((472, 520), 58, fill=rgba(WHITE), outline=rgba(OK), width=8)
    pen.text((472, 524), "+1", 62, rgba(INK), "Heavy", anchor="mm")
    gauge(pen, GAUGE, "KNEE", 168, 90, 170, 60, "bottom", "moving", "DEEP")
    return pen.result()


def pushup_form_warning():
    pen = workout_base("pushup", "Push-up", "SET 1", "GOING DOWN")
    side = best_side("pushup", ["shoulder", "hip", "ankle"])
    sh, hp, an = (kp("pushup", f"{side}_{j}") for j in ("shoulder", "hip", "ankle"))
    draw_skeleton(pen, "pushup", ["shoulder", "hip", "ankle"], WARN)
    # hip emphasis: ring + rising arrow
    pen.circle(hp, 46, outline=rgba(WARN), width=9)
    block_arrow(pen, hp[0], hp[1] - 150, 110, 150, "up", rgba(WARN), (0, 0, 0, 170))
    pen.text((hp[0], hp[1] + 110), "HIPS", 44, rgba(WARN), "Heavy", anchor="mm")
    banner(pen, BANNER, WARN, "HIPS UP", INK,
           lambda p, cx, cy, h: warn_triangle(p, cx, cy, h * 0.62, rgba(INK), rgba(WARN)), 200,
           icon2_fn=lambda p, cx, cy, h: block_arrow(p, cx, cy, h * 0.50, h * 0.66, "up",
                                                       rgba(INK)))
    rep_card(pen, REPCARD, 5)
    # de-emphasised guidance
    pen.rrect((430, 540, 1050, 640), 50, fill=rgba(GUIDE, 120))
    block_arrow(pen, 490, 590, 44, 56, "down", rgba(WHITE, 200))
    pen.text((530, 590), "keep lowering", 44, rgba(WHITE, 215), "Semibold", anchor="lm")
    return pen.result()


def situp_up():
    pen = workout_base("situp", "Sit-up", "SET 1", "RISING")
    draw_skeleton(pen, "situp", ["shoulder", "hip", "knee"], GUIDE_LT,
                  wedge=("shoulder", "hip", "knee", GUIDE_LT))
    banner(pen, BANNER, GUIDE, "UP", WHITE,
           lambda p, cx, cy, h: curl_arrow2(p, cx + 20, cy + 10, h * 0.74, rgba(WHITE)), 220)
    rep_card(pen, REPCARD, 7)
    gauge(pen, GAUGE, "HIP", 112, 70, 170, 50, "top", "moving", "UP")
    pen.rrect((430, 520, 1050, 620), 36, fill=rgba(PANEL, 190))
    pen.text((740, 570), "Curl chest to knees", 44, rgba(WHITE, 240), "Semibold", anchor="mm")
    return pen.result()


def plank_holding():
    pen = workout_base("plank", "Plank", "SET 1", "HOLDING")
    side = best_side("plank", ["shoulder", "hip", "ankle"])
    sh, an = kp("plank", f"{side}_shoulder"), kp("plank", f"{side}_ankle")
    draw_skeleton(pen, "plank", ["shoulder", "hip", "ankle"], OK)
    timer_ring(pen, (540, 420), 262, 42)
    pill(pen, (170, 740, 910, 850), OK, "HIPS LEVEL", INK, "check", 64)
    pen.rrect((260, 875, 820, 945), 35, fill=rgba(PANEL, 190))
    pen.text((540, 910), "Keep this line straight", 40, rgba(WHITE, 240), "Semibold", anchor="mm")
    return pen.result()


def summary_card(exercise, big, big_label, stat_title, stat_value, stat_note, cues, bg):
    pen = Pen(camera_bg(bg, dim=0.28, blur=14), W, H)
    card = (50, 220, 1030, 1700)
    pen.rrect((card[0] - 6, card[1] - 6, card[2] + 6, card[3] + 6), 64, fill=(0, 0, 0, 120))
    pen.rrect(card, 60, fill=rgba(PANEL, 242), outline=rgba(WHITE, 60), width=3)
    cx = 540
    pen.circle((cx - 250, 300), 28, fill=rgba(OK))
    check(pen, cx - 250, 300, 30, rgba(INK), 7)
    pen.text((cx - 205, 300), "SET COMPLETE", 46, rgba(GREY), "Bold", anchor="lm")
    pen.text((cx, 410), exercise.upper(), 110, WHITE, "Heavy", anchor="mm")
    pen.rrect((110, 500, 970, 880), 48, fill=rgba(OK, 255))
    pen.text((cx, 668), big, fit_size(big, 780, 300, "Heavy"), rgba(INK), "Heavy", anchor="mm")
    pen.text((cx, 842), big_label, 54, rgba(INK, 230), "Bold", anchor="mm")
    # stat row
    pen.rrect((110, 920, 970, 1100), 36, fill=(255, 255, 255, 30))
    pen.text((150, 970), stat_title, 38, rgba(GREY), "Bold", anchor="lm")
    pen.text((150, 1042), stat_note, 38, rgba(WHITE, 230), "Semibold", anchor="lm")
    pen.text((930, 1010), stat_value, 100, rgba(OK), "Heavy", anchor="rm")
    # cues
    pen.text((110, 1160), "FORM CUES THIS SET", 38, rgba(GREY), "Bold", anchor="lm")
    y = 1200
    for label, count in cues:
        pen.rrect((110, y, 970, y + 90), 45, fill=rgba(WARN, 235))
        warn_triangle(pen, 168, y + 45, 52, rgba(INK), rgba(WARN))
        pen.text((220, y + 47), label, 46, rgba(INK), "Heavy", anchor="lm")
        pen.text((930, y + 47), f"×{count}", 56, rgba(INK), "Heavy", anchor="rm")
        y += 108
    # next set
    nb = (110, 1470, 970, 1650)
    pen.rrect(nb, 44, fill=rgba(GUIDE, 245))
    # tiny stick figure standing
    pen.circle((190, 1520), 16, fill=rgba(WHITE))
    pen.line([(190, 1540), (190, 1590), (170, 1630)], 10, rgba(WHITE))
    pen.line([(190, 1590), (212, 1630)], 10, rgba(WHITE))
    pen.line([(160, 1562), (190, 1552), (220, 1562)], 10, rgba(WHITE))
    pen.text((260, 1530), "NEXT SET", 38, rgba(WHITE, 215), "Bold", anchor="lm")
    pen.text((260, 1590), "Get into position", 64, WHITE, "Heavy", anchor="lm")
    pen.text((cx, 1745), "Starts when you are in frame   |   SPACE skip   |   Q finish",
             32, rgba(GREY), "Medium", anchor="mm")
    return pen.result()


def set_summary():
    return summary_card("Squat", "12", "REPS", "DEEPEST KNEE ANGLE", "84°",
                        "target 90°  -  reached", [("CHEST UP", 2), ("CHEST FIRST", 1)],
                        "squat")


def set_summary_plank():
    return summary_card("Plank", "0:42", "HELD", "HIPS", "OK", "1 correction",
                        [("HIPS UP", 1)], "plank")


# ---- start screen ---------------------------------------------------------------
TILES = [("1", "Squat", "squat", "Counts reps"), ("2", "Push-up", "pushup", "Counts reps"),
         ("3", "Sit-up", "situp", "Counts reps"), ("4", "Plank", "plank", "Hold timer")]


def tile(pen, box, key, name, kind, sub, scale):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    pen.rrect((x0, y0 + 6, x1, y1 + 6), 44 * scale, fill=(0, 0, 0, 90))
    pen.rrect(box, 44 * scale, fill=(30, 46, 78, 255), outline=rgba(GUIDE_LT, 200), width=4)
    pictogram(pen, (x0 + w * 0.12, y0 + h * 0.17, x1 - w * 0.12, y0 + h * 0.65), kind, WHITE,
              9 * scale)
    # key cap
    k = 120 * scale
    kb = (x0 + 26 * scale, y0 + 26 * scale, x0 + 26 * scale + k, y0 + 26 * scale + k)
    pen.rrect(kb, 28 * scale, fill=rgba(WHITE))
    pen.text(((kb[0] + kb[2]) / 2, (kb[1] + kb[3]) / 2 + 4), key, 88 * scale, rgba(INK),
             "Heavy", anchor="mm")
    nm = fit_size(name, w - 90, 92 * scale, "Heavy")
    pen.text((x0 + w / 2, y0 + h * 0.76), name, nm, WHITE, "Heavy", anchor="mm")
    pen.text((x0 + w / 2, y0 + h * 0.90), sub, 38 * scale, rgba(GREY), "Semibold", anchor="mm")


def start_screen(landscape=False):
    Wd, Hd = (1920, 1080) if landscape else (1080, 1920)
    pen = Pen(gradient_bg(Wd, Hd), Wd, Hd)
    if landscape:
        pen.text((70, 90), "FITNESS COACH", 70, WHITE, "Heavy", anchor="lm")
        pen.text((70, 160), "What are we training today?", 46, rgba(GREY), "Semibold", anchor="lm")
        gap, m = 30, 60
        tw = (Wd - 2 * m - 3 * gap) / 4
        for i, t in enumerate(TILES):
            x = m + i * (tw + gap)
            tile(pen, (x, 215, x + tw, 815), *t, scale=1.0)
        hint_y, status_y = 895, 1000
    else:
        pen.text((540, 120), "FITNESS COACH", 84, WHITE, "Heavy", anchor="mm")
        pen.text((540, 200), "What are we training today?", 50, rgba(GREY), "Semibold",
                 anchor="mm")
        gap, m = 32, 44
        tw = (Wd - 2 * m - gap) / 2
        th = 650
        for i, t in enumerate(TILES):
            x = m + (i % 2) * (tw + gap)
            y = 280 + (i // 2) * (th + gap)
            tile(pen, (x, y, x + tw, y + th), *t, scale=1.0)
        hint_y, status_y = 1690, 1815
    # hint
    pen.rrect((Wd / 2 - 430, hint_y - 52, Wd / 2 + 430, hint_y + 52), 52, fill=rgba(GUIDE, 255))
    pen.text((Wd / 2, hint_y + 3), "Click a tile or press 1 - 4", 56, WHITE, "Heavy", anchor="mm")
    # camera status
    pen.circle((Wd / 2 - 330, status_y), 13, fill=rgba(OK))
    pen.text((Wd / 2 - 302, status_y), "Camera 1 connected   |   pose model ready", 36,
             rgba(WHITE, 230), "Semibold", anchor="lm")
    pen.text((Wd / 2, status_y + 56), "Q  quit", 30, rgba(GREY), "Medium", anchor="mm")
    return pen.result()


if __name__ == "__main__":
    print("squat knee angle in pose:", round(squat_angles(), 1))
    out = {
        "start_screen.png": start_screen(False),
        "start_screen_landscape.png": start_screen(True),
        "squat_lower.png": squat_lower(),
        "squat_up.png": squat_up(),
        "squat_rep_counted.png": squat_rep_counted(),
        "pushup_form_warning.png": pushup_form_warning(),
        "situp_up.png": situp_up(),
        "plank_holding.png": plank_holding(),
        "set_summary.png": set_summary(),
        "set_summary_plank.png": set_summary_plank(),
    }
    for name, im in out.items():
        im.save(os.path.join(HERE, name))
        print("wrote", name, im.size)
