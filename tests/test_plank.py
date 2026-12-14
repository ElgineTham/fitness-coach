"""Black-box tests for the plank part of specs/situp-plank.md (pl_NN = PL-NN, sh_NN = SH-NN of that spec).

Poses are built by hand, only the left side visible at confidence 0.9 unless stated otherwise.
"In plank" = upper arm 0 degrees from vertical, forearm 0 degrees from horizontal, shoulder above elbow:
shoulder (500, 400), elbow (500, 600), wrist (800, 600).  "Out" = upper arm 0, forearm 90 (wrist straight
below the elbow).  Hip and ankle are not visible unless a test is about hips.
"""
import dataclasses
import math
import os
import random
import subprocess
import sys
from functools import lru_cache

import cv2
import pytest

from conftest import ROOT, _run_clip, fixture_path
from fitness_coach.coach import COACHES, Coach
from fitness_coach.events import ALL_CUE_TEXT, HOLD_CUE_TEXT, MAX_ANNOUNCED_HOLD_S, REP_CUE_TEXT, Cue
from fitness_coach.pushup import hip_deviation
from fitness_coach.plank import (
    PLANK_CUE_TEXT,
    PLANK_PRIORITY,
    PlankCoach,
    PlankConfig,
    PlankHoldEnded,
    PlankHoldStarted,
    forearm_from_horizontal,
    upper_arm_from_vertical,
)
from test_situp import PARTS, SU, clip_fps, mk_pose
from test_squat import _knee_variants, _torso_variants, times

HOLD_EXPECTED = {
    "hold_10": "ten seconds", "hold_20": "twenty seconds", "hold_30": "thirty seconds",
    "hold_40": "forty seconds", "hold_50": "fifty seconds", "hold_60": "one minute",
    "hold_70": "one minute ten", "hold_80": "one minute twenty", "hold_90": "one minute thirty",
    "hold_100": "one minute forty", "hold_110": "one minute fifty", "hold_120": "two minutes",
    "hold_130": "two minutes ten", "hold_140": "two minutes twenty", "hold_150": "two minutes thirty",
    "hold_160": "two minutes forty", "hold_170": "two minutes fifty", "hold_180": "three minutes",
    "hold_190": "three minutes ten", "hold_200": "three minutes twenty", "hold_210": "three minutes thirty",
    "hold_220": "three minutes forty", "hold_230": "three minutes fifty", "hold_240": "four minutes",
    "hold_250": "four minutes ten", "hold_260": "four minutes twenty", "hold_270": "four minutes thirty",
    "hold_280": "four minutes forty", "hold_290": "four minutes fifty", "hold_300": "five minutes",
}
HOLD_KINDS = [f"hold_{k}" for k in range(10, 301, 10)]
REP_KINDS = [f"rep_{i}" for i in range(1, 31)]

PARTS_PL = ("shoulder", "elbow", "wrist", "hip", "ankle")
SHOULDER = (500.0, 400.0)
ELBOW = (500.0, 600.0)


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def ref_upper_arm(s, e):
    return math.degrees(math.atan2(abs(s[0] - e[0]), abs(s[1] - e[1])))


def ref_forearm(e, w):
    return math.degrees(math.atan2(abs(w[1] - e[1]), abs(w[0] - e[0])))


def _atan_variants(o, base):
    h = math.hypot(o, base)
    return [math.degrees(math.atan2(o, base)), math.degrees(math.atan(o / base)),
            math.degrees(math.asin(o / h)), math.degrees(math.acos(base / h))]


@lru_cache(maxsize=None)
def _offset(angle, base_choices, bias, anchor_main, anchor_off):
    """(offset, base) such that, after the float additions anchor_off + offset and anchor_main + base and the
    subtractions back, every formula variant of the angle equals `angle` (bias lo: <=, hi: >=)."""
    t = math.tan(math.radians(angle))
    rnd = random.Random(9)
    best = None
    for i in range(100000):
        base = rnd.choice(base_choices) + rnd.randint(0, 200) * 0.5
        o = base * t * (1 + (rnd.randint(-40, 40) * 1.1e-16 if i > 50 else 0.0))
        o_eff = (anchor_off + o) - anchor_off
        b_eff = (anchor_main + base) - anchor_main
        vs = _atan_variants(o_eff, b_eff)
        if bias == "lo" and max(vs) > angle:
            continue
        if bias == "hi" and min(vs) < angle:
            continue
        err = max(abs(v - angle) for v in vs)
        if best is None or err < best[0]:
            best = (err, o, base)
        if err < 1e-12:
            break
    assert best is not None
    return best[1], best[2]


def arm_pts(upper=0.0, fore=0.0, ubias=None, fbias=None):
    """shoulder, elbow, wrist with the given upper-arm angle from vertical and forearm angle from horizontal."""
    if upper == 0.0:
        dx, dy = 0.0, 200.0
    elif upper == 45.0:
        dx, dy = 200.0, 200.0
    else:
        dx, dy = _offset(float(upper), (150, 200, 250, 300), ubias, SHOULDER[1], SHOULDER[0])
    s = SHOULDER
    e = (s[0] + dx, s[1] + dy)
    if fore == 0.0:
        w = (e[0] + 300.0, e[1])
    elif fore == 90.0:
        w = (e[0], e[1] + 300.0)
    elif fore == 45.0:
        w = (e[0] + 300.0, e[1] + 300.0)
    else:
        o, base = _offset(float(fore), (200, 300, 400), fbias, e[0], e[1])
        w = (e[0] + base, e[1] + o)
    return s, e, w


@lru_cache(maxsize=None)
def dev_pts(delta, bias=None):
    """(hip, ankle) for shoulder (500, 400): hip deviation delta (+ sag / - pike), exact under all variants."""
    S = SHOULDER
    if delta == 0:
        return (S[0] + 400.0, S[1]), (S[0] + 800.0, S[1])
    sign = 1.0 if delta > 0 else -1.0
    target = abs(delta)
    t = math.tan(math.radians(target / 2.0))
    rnd = random.Random(11)
    best = None
    for _ in range(100000):
        a = rnd.choice([200, 250, 300, 400, 500]) + rnd.randint(0, 400) * 0.5
        d = a * t * (1 + rnd.randint(-40, 40) * 1.1e-16)
        h = (S[0] + a, S[1] + sign * d)
        k = (S[0] + 2 * a, S[1])
        vs = [180.0 - v for v in _knee_variants(S, h, k)]
        if bias == "lo" and max(vs) > target:
            continue
        if bias == "hi" and min(vs) < target:
            continue
        err = max(abs(v - target) for v in vs)
        if best is None or err < best[0]:
            best = (err, h, k)
        if err < 1e-9:
            break
    assert best is not None
    return best[1], best[2]


def ref_dev(s, h, a):
    """Spec: 180 - angle at hip; positive (sag) when hip.y > projection of hip onto shoulder-ankle."""
    ux, uy = s[0] - h[0], s[1] - h[1]
    vx, vy = a[0] - h[0], a[1] - h[1]
    ang = math.degrees(math.atan2(abs(ux * vy - uy * vx), ux * vx + uy * vy))
    mag = 180.0 - ang
    kx, ky = a[0] - s[0], a[1] - s[1]
    sc = ((h[0] - s[0]) * kx + (h[1] - s[1]) * ky) / (kx * kx + ky * ky)
    py = s[1] + sc * ky
    return mag if h[1] > py else (-mag if h[1] < py else 0.0)


@lru_cache(maxsize=None)
def torso_hip(phi, bias):
    """Hip below SHOULDER such that torso_angle(SHOULDER, hip) == phi under every formula variant
    (bias 'hi': all >= phi, 'lo': all < phi); smallest error found."""
    S = SHOULDER
    rnd = random.Random(5)
    best = None
    for _ in range(200000):
        L = rnd.choice([200, 300, 400]) + rnd.randint(0, 200) * 0.5
        ph = math.radians(phi)
        hip = (S[0] + L * math.sin(ph) + rnd.randint(-30, 30) * 1e-13,
               S[1] + L * math.cos(ph) + rnd.randint(-30, 30) * 1e-13)
        vs = _torso_variants(S, hip)
        if bias == "hi" and min(vs) < phi:
            continue
        if bias == "lo" and max(vs) >= phi:
            continue
        err = max(abs(v - phi) for v in vs)
        if best is None or err < best[0]:
            best = (err, hip)
        if err == 0.0:
            break
    assert best is not None
    return best[1]


def PL(upper=0.0, fore=0.0, delta=None, ubias=None, fbias=None, hidden=(), hip=None, ankle=None, pts=None):
    """Left-side pose.  delta=None -> hip and ankle not visible."""
    s, e, w = pts if pts is not None else arm_pts(upper, fore, ubias, fbias)
    if delta is not None:
        h, a = dev_pts(delta[0], delta[1]) if isinstance(delta, tuple) else dev_pts(delta)
        hid = tuple(hidden)
    else:
        h, a = (700.0, 500.0), (900.0, 500.0)
        hid = tuple(hidden) + ("left_hip", "left_ankle")
    if hip is not None:
        h = hip
    if ankle is not None:
        a = ankle
    return mk_pose({"shoulder": s, "elbow": e, "wrist": w, "hip": h, "ankle": a}, hidden=hid, parts=PARTS_PL)


def IN(delta=None, **kw):
    return PL(0.0, 0.0, delta, **kw)


def OUT():
    return PL(0.0, 90.0)


def INVERTED():
    return PL(pts=((500.0, 600.0), (500.0, 400.0), (800.0, 400.0)))


def coach(**kw):
    kw.setdefault("smoothing_frames", 1)
    return PlankCoach(PlankConfig(**kw))


def cues(ev):
    return [e for e in ev if isinstance(e, Cue)]


def feed(c, seq):
    """seq: iterable of (pose, t) -> list of (t, events)."""
    return [(t, c.update(p, t)) for p, t in seq]


def flat(out):
    return [(t, e) for t, ev in out for e in ev]


def hold(c, t_end, step=0.5, t_start=0.0, pose=None):
    """In-plank frames from t_start to t_end (inclusive).  Returns [(t, events)]."""
    pose = pose if pose is not None else IN()
    return feed(c, [(pose, t) for t in times(t_start, t_end, step)])


def started(c, t_start=0.0):
    out = hold(c, t_start + 0.5, 0.5, t_start)
    assert flat(out) == [(round(t_start + 0.5, 9), PlankHoldStarted(round(t_start + 0.5, 9), t_start)),
                         (round(t_start + 0.5, 9), Cue(round(t_start + 0.5, 9), "hold_start"))]
    assert c.phase == "holding"


# ----------------------------------------------------------------------------
# helper self-checks
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("upper,bias", [(30.0, "lo"), (30.1, "hi")])
def test_helper_upper_arm_exact_under_all_formulas(upper, bias):
    s, e, _ = arm_pts(upper, 0.0, ubias=bias)
    assert ref_upper_arm(s, e) == pytest.approx(upper, abs=1e-9)
    assert (ref_upper_arm(s, e) <= 30.0) if bias == "lo" else (ref_upper_arm(s, e) > 30.0)
    assert s[1] < e[1]


@pytest.mark.parametrize("fore,bias", [(30.0, "lo"), (30.1, "hi")])
def test_helper_forearm_exact_under_all_formulas(fore, bias):
    _, e, w = arm_pts(0.0, fore, fbias=bias)
    assert ref_forearm(e, w) == pytest.approx(fore, abs=1e-9)
    assert (ref_forearm(e, w) <= 30.0) if bias == "lo" else (ref_forearm(e, w) > 30.0)


@pytest.mark.parametrize("delta,bias", [(25.0, "lo"), (25.1, "hi"), (-25.0, "lo"), (-25.1, "hi"), (30.0, None),
                                        (-30.0, None), (20.0, None), (-20.0, None), (0, None)])
def test_helper_hip_deviation_geometry(delta, bias):
    h, a = dev_pts(delta, bias)
    d = ref_dev(SHOULDER, h, a)
    assert d == pytest.approx(delta, abs=1e-9)
    if bias == "lo":
        assert abs(d) <= 25.0
    if bias == "hi":
        assert abs(d) > 25.0


# ----------------------------------------------------------------------------
# PL-1 geometry
# ----------------------------------------------------------------------------
def test_pl_01_geometry_examples():
    assert upper_arm_from_vertical((500, 400), (500, 600)) == pytest.approx(0.0, abs=1e-9)
    assert upper_arm_from_vertical((500, 400), (700, 600)) == pytest.approx(45.0, abs=1e-9)
    assert forearm_from_horizontal((500, 600), (800, 600)) == pytest.approx(0.0, abs=1e-9)
    assert forearm_from_horizontal((500, 600), (500, 900)) == pytest.approx(90.0, abs=1e-9)
    for v in (upper_arm_from_vertical((500, 400), (700, 600)), forearm_from_horizontal((500, 600), (500, 900))):
        assert isinstance(v, float)


def test_pl_01_geometry_general_formulas_and_range():
    rnd = random.Random(4)
    for _ in range(50):
        a = (rnd.uniform(0, 900), rnd.uniform(0, 900))
        b = (rnd.uniform(0, 900), rnd.uniform(0, 900))
        u, f = upper_arm_from_vertical(a, b), forearm_from_horizontal(a, b)
        assert 0.0 <= u <= 90.0 and 0.0 <= f <= 90.0
        assert u == pytest.approx(ref_upper_arm(a, b), abs=1e-9)
        assert f == pytest.approx(ref_forearm(a, b), abs=1e-9)
        # absolute values: direction does not matter
        assert upper_arm_from_vertical(b, a) == pytest.approx(u, abs=1e-9)
        assert forearm_from_horizontal(b, a) == pytest.approx(f, abs=1e-9)
    assert upper_arm_from_vertical((500, 400), (900, 400)) == pytest.approx(90.0, abs=1e-9)
    assert forearm_from_horizontal((500, 600), (500, 600.5)) == pytest.approx(90.0, abs=1e-9)
    assert upper_arm_from_vertical((500, 400), (500 + 100 * math.sqrt(3), 500)) == pytest.approx(60.0, abs=1e-9)


def test_pl_01_geometry_coincident_points():
    with pytest.raises(ValueError):
        upper_arm_from_vertical((500, 400), (500, 400))
    with pytest.raises(ValueError):
        forearm_from_horizontal((500, 600), (500, 600))


# ----------------------------------------------------------------------------
# contract: constants, classes, config
# ----------------------------------------------------------------------------
def test_pl_14_constants_exact():
    assert HOLD_CUE_TEXT == HOLD_EXPECTED
    assert len(HOLD_CUE_TEXT) == 30
    assert list(HOLD_CUE_TEXT) == HOLD_KINDS
    assert MAX_ANNOUNCED_HOLD_S == 300
    assert PLANK_CUE_TEXT == {"hold_start": "go", "hips_up": "hips up", "hips_down": "hips down", **HOLD_EXPECTED}
    assert len(PLANK_CUE_TEXT) == 33
    assert PLANK_PRIORITY == {**{k: 5 for k in HOLD_KINDS}, "hips_up": 3, "hips_down": 3, "hold_start": 2}
    assert len(PLANK_PRIORITY) == 33


def test_pl_14_all_cue_text_and_coaches_registry():
    from fitness_coach.pushup import PushupCoach
    from fitness_coach.situp import SitupCoach
    from fitness_coach.squat import SquatCoach

    assert ALL_CUE_TEXT == {
        "go_lower": "lower", "stand_up": "up", "chest_up": "chest up", "hips_rising": "chest first",
        "push_up": "up", "hips_up": "hips up", "hips_down": "hips down",
        "sit_up": "up", "hold_start": "go", **HOLD_EXPECTED,
        **REP_CUE_TEXT,
    }
    assert len(ALL_CUE_TEXT) == 69
    assert COACHES == {"squat": SquatCoach, "pushup": PushupCoach, "situp": SitupCoach, "plank": PlankCoach}


def test_pl_14_cue_text_property():
    assert Cue(0, "hold_70").text == "one minute ten"
    assert Cue(0, "hold_start").text == "go"
    assert Cue(0, "hold_300").text == "five minutes"
    assert Cue(0, "hold_10").text == "ten seconds"
    for k, v in HOLD_EXPECTED.items():
        assert Cue(1.0, k).text == v


def test_pl_contract_coach_attributes():
    assert PlankCoach.name == "plank"
    assert PlankCoach.cue_text == PLANK_CUE_TEXT
    assert PlankCoach.cue_priority == PLANK_PRIORITY
    assert not any(k.startswith("rep_") for k in PlankCoach.cue_text)
    c = PlankCoach()
    assert c.name == "plank" and c.cue_text == PLANK_CUE_TEXT and c.cue_priority == PLANK_PRIORITY
    assert c.phase == "idle" and c.reps == 0 and c.hold_seconds == 0.0
    assert isinstance(c.hold_seconds, float)


def test_pl_contract_config_defaults_frozen_keyword_only():
    cfg = PlankConfig()
    assert [f.name for f in dataclasses.fields(cfg)] == [
        "upper_arm_max_deg", "forearm_max_deg", "start_hold_s", "end_grace_s", "hip_limit_deg", "hip_hold_s",
        "hip_cooldown_s", "smoothing_frames"]
    assert cfg.upper_arm_max_deg == 30.0 and cfg.forearm_max_deg == 30.0
    assert cfg.start_hold_s == 0.5 and cfg.end_grace_s == 1.0
    assert cfg.hip_limit_deg == 25.0 and cfg.hip_hold_s == 0.5 and cfg.hip_cooldown_s == 5.0
    assert cfg.smoothing_frames == 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.start_hold_s = 1.0
    with pytest.raises(TypeError):
        PlankConfig(30.0)


def test_pl_contract_events_frozen():
    assert [f.name for f in dataclasses.fields(PlankHoldStarted)] == ["t", "started_at"]
    assert [f.name for f in dataclasses.fields(PlankHoldEnded)] == ["t", "duration_s"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        PlankHoldStarted(1.0, 0.5).t = 2.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        PlankHoldEnded(1.0, 0.5).duration_s = 2.0
    assert PlankHoldStarted(t=1.0, started_at=0.5) == PlankHoldStarted(1.0, 0.5)


def test_pl_contract_none_config_equals_default_and_deterministic():
    a, b = PlankCoach(), PlankCoach(PlankConfig())
    seq = [(IN(), t) for t in times(0.0, 3.0, 0.5)] + [(None, 5.0)]
    assert [a.update(p, t) for p, t in seq] == [b.update(p, t) for p, t in seq]


# ----------------------------------------------------------------------------
# PL-2 start
# ----------------------------------------------------------------------------
def test_pl_02_start_after_half_second():
    c = coach()
    for t in times(0.0, 0.4, 0.1):
        assert c.update(IN(), t) == []
        assert c.phase == "idle"
    assert c.update(IN(), 0.5) == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]
    assert c.phase == "holding"
    assert c.reps == 0
    assert c.hold_seconds == pytest.approx(0.5)


def test_pl_02_start_only_from_plank_frames():
    c = coach()
    assert c.update(OUT(), 0.0) == []
    assert c.update(OUT(), 5.0) == []
    assert c.phase == "idle"
    assert c.hold_seconds == 0.0


def test_pl_02_first_frame_after_long_gap_is_start_of_run():
    c = coach()
    assert c.update(IN(), 10.0) == []
    assert c.update(IN(), 10.49) == []
    assert c.update(IN(), 10.5) == [PlankHoldStarted(10.5, 10.0), Cue(10.5, "hold_start")]


def test_pl_02_default_config_smoothing_works():
    c = PlankCoach()
    assert c.update(IN(), 0.0) == []
    assert c.update(IN(), 0.5) == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]


# ----------------------------------------------------------------------------
# PL-3, PL-4 announcements
# ----------------------------------------------------------------------------
def test_pl_03_time_announcements():
    c = coach()
    out = hold(c, 20.0, 0.5)
    assert flat(out) == [
        (0.5, PlankHoldStarted(0.5, 0.0)), (0.5, Cue(0.5, "hold_start")),
        (10.0, Cue(10.0, "hold_10")), (20.0, Cue(20.0, "hold_20")),
    ]
    assert dict(out)[9.5] == []
    for t, _ in out:
        assert c.phase == "holding"
    assert c.hold_seconds == pytest.approx(20.0)


def test_pl_03_hold_seconds_tracks_elapsed():
    c = coach()
    for t in times(0.0, 12.0, 0.5):
        c.update(IN(), t)
        if t < 0.5:
            assert c.phase == "idle" and c.hold_seconds == 0.0
        else:
            assert c.hold_seconds == pytest.approx(t)


def test_pl_03_hold_seconds_uses_run_start_not_start_frame():
    c = coach()
    c.update(IN(), 2.0)
    c.update(IN(), 2.5)
    assert c.phase == "holding"
    assert c.hold_seconds == pytest.approx(0.5)
    c.update(IN(), 3.0)
    assert c.hold_seconds == pytest.approx(1.0)


def test_pl_03_hold_seconds_resets_after_end():
    c = coach()
    hold(c, 3.0)
    assert c.hold_seconds == pytest.approx(3.0)
    assert c.update(None, 4.0) == [PlankHoldEnded(4.0, 3.0)]
    assert c.hold_seconds == 0.0


def test_pl_04_skipped_mark_is_never_emitted_later():
    c = coach(end_grace_s=30.0)
    started(c)
    assert c.update(IN(), 25.0) == [Cue(25.0, "hold_20")]
    assert c.update(IN(), 25.5) == []
    for t in times(26.0, 29.5, 0.5):
        assert c.update(IN(), t) == []
    assert c.update(IN(), 30.0) == [Cue(30.0, "hold_30")]


def test_pl_04_default_grace_ends_hold_before_announcing():
    # P2 is checked first on every call: a 24.5 s gap with the default 1.0 s grace ends the hold.
    c = coach()
    started(c)
    assert c.update(IN(), 25.0) == [PlankHoldEnded(25.0, 0.5)]
    assert c.phase == "idle" and c.reps == 1


def test_pl_04_announcement_marks_reset_for_next_hold():
    c = coach()
    hold(c, 11.0)
    assert c.update(None, 12.0) == [PlankHoldEnded(12.0, 11.0)]
    out = hold(c, 30.0, 0.5, 20.0)
    assert flat(out) == [
        (20.5, PlankHoldStarted(20.5, 20.0)), (20.5, Cue(20.5, "hold_start")),
        (30.0, Cue(30.0, "hold_10")),
    ]


# ----------------------------------------------------------------------------
# PL-5, PL-6, PL-7 end of hold
# ----------------------------------------------------------------------------
def test_pl_05_end_with_grace():
    c = coach()
    hold(c, 30.0, 0.5)
    assert c.phase == "holding"
    for t in times(30.1, 30.9, 0.1):
        assert c.update(OUT(), t) == []
        assert c.phase == "holding"
    assert c.update(OUT(), 31.0) == [PlankHoldEnded(31.0, 30.0)]
    assert c.reps == 1
    assert c.phase == "idle"
    assert c.hold_seconds == 0.0


def test_pl_05_end_then_new_hold_needs_fresh_run():
    c = coach()
    hold(c, 3.0)
    assert c.update(OUT(), 4.0) == [PlankHoldEnded(4.0, 3.0)]
    assert c.update(IN(), 4.2) == []
    assert c.update(IN(), 4.6) == []
    assert c.update(IN(), 4.7) == [PlankHoldStarted(4.7, 4.2), Cue(4.7, "hold_start")]
    assert c.reps == 1
    ev = c.update(None, 6.0)
    assert len(ev) == 1 and isinstance(ev[0], PlankHoldEnded) and ev[0].t == 6.0
    assert ev[0].duration_s == pytest.approx(0.5, abs=1e-9)
    assert c.reps == 2


def test_pl_05_two_holds_count_two():
    c = coach()
    hold(c, 3.0)
    assert c.update(OUT(), 4.0) == [PlankHoldEnded(4.0, 3.0)]
    hold(c, 10.0, 0.5, 8.0)
    assert c.phase == "holding"
    ev = c.update(OUT(), 11.0)
    assert ev == [PlankHoldEnded(11.0, 2.0)]
    assert c.reps == 2


def test_pl_06_end_via_skipped_frames():
    c = coach()
    hold(c, 5.0, 0.5)
    assert c.update(None, 5.5) == []
    assert c.update(None, 5.99) == []
    assert c.update(None, 6.0) == [PlankHoldEnded(6.0, 5.0)]
    assert c.reps == 1 and c.phase == "idle"


def test_pl_06_end_via_unusable_pose_frames():
    c = coach()
    hold(c, 5.0, 0.5)
    assert c.update(PL(hidden=("left_wrist",)), 5.99) == []
    assert c.update(PL(hidden=("left_wrist",)), 6.0) == [PlankHoldEnded(6.0, 5.0)]


def test_pl_07_grace_bridges_glitches():
    c = coach()
    hold(c, 3.0, 0.1)
    out = []
    for t in times(3.1, 3.8, 0.1):
        out.append((t, c.update(OUT(), t)))
    assert flat(out) == []
    assert c.update(IN(), 3.9) == []
    assert c.phase == "holding" and c.reps == 0
    assert c.hold_seconds == pytest.approx(3.9)
    # last_in was refreshed at 3.9: no end at 4.89, end at 4.9
    assert c.update(OUT(), 4.89) == []
    assert c.update(OUT(), 4.9) == [PlankHoldEnded(4.9, 3.9)]


def test_pl_07_in_plank_frame_at_exactly_grace_after_last_ends_first():
    # P2 runs before P3: an in-plank frame arriving 1.0 s after the last one still ends the hold
    c = coach()
    hold(c, 3.0, 0.5)
    assert c.update(IN(), 4.0) == [PlankHoldEnded(4.0, 3.0)]
    assert c.phase == "idle"


def test_pl_07_skipped_frames_do_not_refresh_last_in():
    c = coach()
    hold(c, 3.0, 0.5)
    for t in (3.2, 3.4, 3.6, 3.8):
        assert c.update(None, t) == []
    assert c.update(None, 4.0) == [PlankHoldEnded(4.0, 3.0)]


# ----------------------------------------------------------------------------
# PL-8 run reset
# ----------------------------------------------------------------------------
def test_pl_08_start_run_resets_on_non_plank_frame():
    c = coach()
    for t in times(0.0, 0.3, 0.1):
        assert c.update(IN(), t) == []
    assert c.update(OUT(), 0.4) == []
    for t in times(0.5, 0.9, 0.1):
        assert c.update(IN(), t) == []
        assert c.phase == "idle"
    assert c.update(IN(), 1.0) == [PlankHoldStarted(1.0, 0.5), Cue(1.0, "hold_start")]


def test_pl_08_skipped_frames_neither_extend_nor_reset():
    c = coach()
    assert c.update(IN(), 0.0) == []
    assert c.update(None, 0.2) == []
    assert c.update(IN(hidden=("left_wrist",)), 0.3) == []
    assert c.update(IN(), 0.5) == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]


def test_pl_08_skipped_frame_alone_does_not_start_a_hold():
    c = coach()
    assert c.update(IN(), 0.0) == []
    assert c.update(None, 0.6) == []
    assert c.phase == "idle"


# ----------------------------------------------------------------------------
# PL-9 not a plank
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("pose_factory", [
    lambda: PL(0.0, 90.0),                                   # push-up like / hanging arms (forearm vertical)
    lambda: PL(pts=((500.0, 400.0), (500.0, 600.0), (500.0, 800.0))),  # arms hanging straight down
    lambda: PL(45.0, 0.0),                                   # upper arm 45 from vertical
    lambda: PL(0.0, 45.0),                                   # forearm 45 from horizontal
    lambda: PL(pts=((500.0, 400.0), (900.0, 400.0), (1200.0, 400.0))),  # upper arm horizontal (90)
    lambda: INVERTED(),                                      # shoulder below elbow
], ids=["forearm90", "hanging", "upper45", "forearm45", "upper90", "inverted"])
def test_pl_09_not_a_plank(pose_factory):
    c = coach()
    pose = pose_factory()
    for t in times(0.0, 3.0, 0.1):
        assert c.update(pose, t) == []
        assert c.phase == "idle"
    assert c.reps == 0


def test_pl_09_alternating_frames_never_reach_start_hold():
    c = coach()
    for i, t in enumerate(times(0.0, 6.0, 0.2)):
        pose = IN() if i % 3 != 2 else OUT()  # 0.4 s runs only
        assert c.update(pose, t) == []
        assert c.phase == "idle"


def test_pl_09_inverted_frame_resets_run():
    c = coach()
    assert c.update(IN(), 0.0) == []
    assert c.update(INVERTED(), 0.3) == []
    assert c.update(IN(), 0.5) == []
    assert c.update(IN(), 0.9) == []
    assert c.update(IN(), 1.0) == [PlankHoldStarted(1.0, 0.5), Cue(1.0, "hold_start")]


# ----------------------------------------------------------------------------
# PL-10 hip cues
# ----------------------------------------------------------------------------
def _hip_run(delta, fault_from=2.0, stop=2.6, **kw):
    """Hold from 0.0 (in-plank frames every 0.1), hip/ankle visible with delta=0 until fault_from, then delta."""
    c = coach(**kw)
    out = []
    for t in times(0.0, stop, 0.1):
        if t < 0.6:
            pose = IN()
        elif t < fault_from:
            pose = IN(0)
        else:
            pose = IN(delta)
        out.append((t, c.update(pose, t)))
    return c, out


@pytest.mark.parametrize("delta,kind", [(30, "hips_up"), (-30, "hips_down")])
def test_pl_10_hip_cue_timing(delta, kind):
    c, out = _hip_run(delta)
    got = [(t, ev) for t, ev in out if ev]
    assert got[0] == (0.5, [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")])
    assert got[1:] == [(2.5, [Cue(2.5, kind)])]
    assert dict(out)[2.4] == []


@pytest.mark.parametrize("delta,bias,kind", [(25.0, "lo", None), (25.1, "hi", "hips_up"),
                                              (-25.0, "lo", None), (-25.1, "hi", "hips_down")])
def test_pl_10_hip_limit_boundary(delta, bias, kind):
    c, out = _hip_run((delta, bias), stop=4.0)
    got = [e for t, ev in out for e in ev if isinstance(e, Cue) and e.kind != "hold_start"]
    assert got == ([] if kind is None else [Cue(2.5, kind)])


def test_pl_10_shared_cooldown_same_direction():
    c, out = _hip_run(30, stop=7.4)
    got = [(t, e.kind) for t, ev in out for e in ev if isinstance(e, Cue) and e.kind != "hold_start"]
    assert got == [(2.5, "hips_up")]  # the run persists, but the cooldown holds the next cue


def test_pl_10_cooldown_expires_after_five_seconds():
    c, out = _hip_run(30, stop=7.4)
    got = [(t, e.kind) for t, ev in out for e in ev if isinstance(e, Cue) and e.kind != "hold_start"]
    assert got == [(2.5, "hips_up")]
    assert c.update(IN(30), 7.5) == [Cue(7.5, "hips_up")]


def test_pl_10_cooldown_is_shared_between_directions():
    c, out = _hip_run(30, stop=3.0)
    assert [e.kind for t, ev in out for e in ev if isinstance(e, Cue) and e.kind != "hold_start"] == ["hips_up"]
    got = []
    for t in times(3.1, 7.5, 0.1):
        got += [(t, e) for e in c.update(IN(-30), t)]
    # pike run starts at 3.1, due 3.6, but the cooldown (last hip cue 2.5) holds it until 7.5
    assert got == [(7.5, Cue(7.5, "hips_down"))]


def test_pl_10_hips_down_then_hips_up_cooldown():
    c, out = _hip_run(-30, stop=3.0)
    assert [e.kind for t, ev in out for e in ev if isinstance(e, Cue) and e.kind != "hold_start"] == ["hips_down"]
    got = []
    for t in times(3.1, 7.5, 0.1):
        got += [(t, e) for e in c.update(IN(30), t)]
    assert got == [(7.5, Cue(7.5, "hips_up"))]


def test_pl_10_custom_hold_cooldown_and_limit():
    c, out = _hip_run(30, stop=4.0, hip_hold_s=1.0)
    got = [(t, e.kind) for t, ev in out for e in ev if isinstance(e, Cue) and e.kind != "hold_start"]
    assert got == [(3.0, "hips_up")]
    c, out = _hip_run(30, stop=2.6, hip_limit_deg=35.0)
    assert [e for t, ev in out for e in ev if isinstance(e, Cue) and e.kind != "hold_start"] == []
    c, out = _hip_run(30, stop=2.5, hip_cooldown_s=0.1)
    assert [e.kind for t, ev in out for e in ev if isinstance(e, Cue) and e.kind != "hold_start"] == ["hips_up"]


def test_pl_10_run_resets_when_condition_false():
    c = coach()
    hold(c, 1.9, 0.1)
    for t in times(2.0, 2.3, 0.1):
        assert c.update(IN(30), t) == []
    assert c.update(IN(0), 2.4) == []  # reset
    for t in times(2.5, 2.9, 0.1):
        assert c.update(IN(30), t) == []
    assert c.update(IN(30), 3.0) == [Cue(3.0, "hips_up")]


def test_pl_10_switching_direction_restarts_timing():
    c = coach()
    hold(c, 1.9, 0.1)
    for t in times(2.0, 2.3, 0.1):
        assert c.update(IN(30), t) == []
    for t in times(2.4, 2.8, 0.1):
        assert c.update(IN(-30), t) == []
    assert c.update(IN(-30), 2.9) == [Cue(2.9, "hips_down")]


def test_pl_10_hip_cues_only_while_holding():
    c = coach()
    for t in times(0.0, 0.4, 0.1):
        assert c.update(IN(30), t) == []
    assert c.update(IN(30), 0.5) == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]


def test_pl_10_unavailable_delta_frames_neither_extend_nor_reset_run():
    c = coach()
    hold(c, 1.9, 0.1)
    assert c.update(IN(30), 2.0) == []
    assert c.update(IN(), 2.2) == []  # hip/ankle invisible: delta unavailable
    assert c.update(None, 2.3) == []  # skipped
    assert c.update(IN(30), 2.5) == [Cue(2.5, "hips_up")]


def test_pl_10_unavailable_frames_do_not_start_a_run():
    c = coach()
    hold(c, 1.9, 0.1)
    assert c.update(IN(30), 2.0) == []
    assert c.update(IN(), 2.45) == []
    assert c.update(IN(30), 2.5) == [Cue(2.5, "hips_up")]


def test_pl_10_smoothing_median_of_available_frames():
    c = PlankCoach()  # default smoothing_frames=3
    assert c.update(IN(), 0.0) == []
    assert c.update(IN(), 0.5) == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]
    for t in times(0.6, 1.9, 0.1):
        assert c.update(IN(0), t) == []
    assert c.update(IN(30), 2.0) == []  # median(0, 0, 30) = 0
    for t in times(2.1, 2.5, 0.1):
        assert c.update(IN(30), t) == []  # smoothed fault from 2.1 -> due 2.6
    assert c.update(IN(30), 2.6) == [Cue(2.6, "hips_up")]


def test_pl_10_smoothing_spike_is_ignored():
    c = PlankCoach()
    assert c.update(IN(), 0.0) == []
    assert c.update(IN(), 0.5)[0] == PlankHoldStarted(0.5, 0.0)
    for t in times(0.6, 1.0, 0.1):
        assert c.update(IN(0), t) == []
    assert c.update(IN(30), 1.1) == []  # single spike: median (0, 0, 30) = 0
    for t in times(1.2, 4.0, 0.1):
        assert c.update(IN(0), t) == []


def test_pl_10_hip_state_resets_when_hold_ends():
    c = coach()
    hold(c, 1.9, 0.1)
    for t in times(2.0, 2.4, 0.1):
        assert c.update(IN(30), t) == []
    assert c.update(None, 3.4) == [PlankHoldEnded(3.4, 2.4)]
    # a new hold: the old sag run must not carry over
    for t in times(10.0, 10.4, 0.1):
        assert c.update(IN(), t) == []
    assert c.update(IN(), 10.5) == [PlankHoldStarted(10.5, 10.0), Cue(10.5, "hold_start")]
    for t in times(10.6, 11.0, 0.1):
        assert c.update(IN(30), t) == []
    assert c.update(IN(30), 11.1) == [Cue(11.1, "hips_up")]


# ----------------------------------------------------------------------------
# Revision 2 / C1, C2, C5 and exact-boundary additions
# ----------------------------------------------------------------------------
def test_pl_c1_hold_ends_on_in_plank_frame_new_run_starts_at_that_t():
    c = coach()
    hold(c, 3.0, 0.5)  # hold started at 0.5 from 0.0, last in-plank frame at 3.0
    assert c.phase == "holding"
    assert c.update(IN(), 4.0) == [PlankHoldEnded(4.0, 3.0)]  # no start on the same call
    assert c.phase == "idle" and c.reps == 1
    assert c.update(IN(), 4.49) == []  # run started at 4.0, only 0.49 s
    assert c.phase == "idle"
    assert c.update(IN(), 4.5) == [PlankHoldStarted(4.5, 4.0), Cue(4.5, "hold_start")]
    assert c.phase == "holding"


def test_pl_c2_start_call_emits_only_start_even_when_mark_is_due():
    c = coach(start_hold_s=10.0)
    out = hold(c, 10.0, 0.5)
    assert flat(out) == [(10.0, PlankHoldStarted(10.0, 0.0)), (10.0, Cue(10.0, "hold_start"))]
    assert dict(out)[10.0] == [PlankHoldStarted(10.0, 0.0), Cue(10.0, "hold_start")]
    # no announcement mark was passed on the start call: hold_10 comes on the next frame (literal P1/P4)
    assert c.update(IN(), 10.5) == [Cue(10.5, "hold_10")]


def test_pl_c2_hip_run_begins_on_frame_after_start_frame():
    c = coach()
    got = {}
    for t in times(0.0, 1.2, 0.1):
        got[t] = c.update(IN(30), t)
    assert got[0.5] == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]
    for t in times(0.0, 1.0, 0.1):
        if t != 0.5:
            assert got[t] == [], t
    assert got[1.1] == [Cue(1.1, "hips_up")]  # run began at 0.6, not at the start frame 0.5
    assert got[1.2] == []


def _pose_with(h, a):
    return PL(0.0, 0.0, 0, hip=h, ankle=a)


@pytest.mark.parametrize("sign", [1, -1], ids=["sag", "pike"])
def test_pl_10_hip_limit_exact_boundary_delta_equals_limit(sign):
    h, a = dev_pts(25.0 * sign, "lo")
    d = hip_deviation(SHOULDER, h, a)
    assert d == pytest.approx(ref_dev(SHOULDER, h, a), abs=1e-9)  # independent cross-check
    assert d == pytest.approx(25.0 * sign, abs=1e-9)
    assert (d > 0) == (sign > 0)
    limit = abs(d)
    kind = "hips_up" if sign > 0 else "hips_down"
    pose = _pose_with(h, a)

    def run(lim):
        c = coach(hip_limit_deg=lim)
        got = []
        for t in times(0.0, 4.0, 0.1):
            got += [(t, e) for e in c.update(pose if t >= 2.0 else IN(), t)]
        return [(t, e) for t, e in got if isinstance(e, Cue) and e.kind != "hold_start"]

    assert run(limit) == []  # |delta| == limit is not a fault
    assert run(math.nextafter(limit, 0.0)) == [(2.5, Cue(2.5, kind))]  # just below: a fault


def test_pl_11_torso_exactly_fifty_is_available_and_cues():
    h = torso_hip(50.0, "hi")
    assert all(v >= 50.0 for v in _torso_variants(SHOULDER, h))
    assert math.degrees(math.atan2(abs(SHOULDER[0] - h[0]), h[1] - SHOULDER[1])) == pytest.approx(50.0, abs=1e-9)
    a = (SHOULDER[0] + 1000.0, SHOULDER[1])  # horizontal shoulder-ankle line, hip well below it: big sag
    assert ref_dev(SHOULDER, h, a) > 30.0
    pose = _pose_with(h, a)
    c = coach()
    got = []
    for t in times(0.0, 2.5, 0.1):
        got += [(t, e) for e in c.update(pose if t >= 2.0 else IN(), t)]
    assert [(t, e) for t, e in got if isinstance(e, Cue) and e.kind != "hold_start"] == [(2.5, Cue(2.5, "hips_up"))]


def test_pl_11_torso_just_below_fifty_no_cue():
    h = torso_hip(49.9, "lo")
    assert max(_torso_variants(SHOULDER, h)) < 50.0
    a = (SHOULDER[0] + 1000.0, SHOULDER[1])
    assert ref_dev(SHOULDER, h, a) > 30.0
    pose = _pose_with(h, a)
    c = coach()
    got = []
    for t in times(0.0, 6.0, 0.1):
        got += [e for e in c.update(pose if t >= 2.0 else IN(), t)]
    assert [e for e in got if isinstance(e, Cue) and e.kind != "hold_start"] == []


def test_pl_c5_delta_window_cleared_when_hold_ends():
    c = coach(smoothing_frames=3)
    for t in (0.0, 0.1, 0.2, 0.3, 0.4):
        assert c.update(IN(), t) == []
    assert c.update(IN(), 0.5) == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]
    for t in (0.6, 0.7, 0.8):  # delta window now [30, 30, 30]; sag run < hip_hold_s
        assert c.update(IN(30), t) == []
    assert c.update(None, 1.8) == [PlankHoldEnded(1.8, 0.8)]
    assert c.phase == "idle"
    for t in (10.0, 10.1, 10.2, 10.3, 10.4):
        assert c.update(IN(), t) == []
    assert c.update(IN(), 10.5) == [PlankHoldStarted(10.5, 10.0), Cue(10.5, "hold_start")]
    # cleared window: [0] -> 0, [0, 30] -> 15 (no run).  A stale window would give median 30 and a run from 10.6.
    assert c.update(IN(0), 10.6) == []
    assert c.update(IN(30), 10.7) == []
    # cleared: [0, 30, 30] -> 30 only now, run starts 11.2.  Stale: run from 10.6 would cue here.
    assert c.update(IN(30), 11.2) == []
    assert c.update(IN(30), 11.6) == []
    assert c.update(IN(30), 11.7) == [Cue(11.7, "hips_up")]  # positive control: run 11.2 + 0.5


# ----------------------------------------------------------------------------
# PL-11 hip unavailable
# ----------------------------------------------------------------------------
def _no_hip_cues(pose_factory, **kw):
    c = coach(**kw)
    got = []
    for t in times(0.0, 10.0, 0.1):
        pose = IN() if t < 2.0 else pose_factory()
        got += [(t, e) for e in c.update(pose, t)]
    return c, got


@pytest.mark.parametrize("factory", [
    lambda: IN(30, hidden=("left_ankle",)),
    lambda: IN(-30, hidden=("left_ankle",)),
    lambda: IN(30, hidden=("left_hip",)),
    lambda: IN(),
], ids=["sag-no-ankle", "pike-no-ankle", "sag-no-hip", "no-hip-no-ankle"])
def test_pl_11_ankle_not_visible_no_hip_cue(factory):
    c, got = _no_hip_cues(factory)
    assert got == [(0.5, PlankHoldStarted(0.5, 0.0)), (0.5, Cue(0.5, "hold_start")),
                   (10.0, Cue(10.0, "hold_10"))]
    assert c.phase == "holding"


def _torso_45_pose():
    # hip (800, 700), ankle (1100, 400): torso_angle 45 (< 50) and a huge sag if it were used
    return mk_pose({"shoulder": SHOULDER, "elbow": ELBOW, "wrist": (800.0, 600.0),
                    "hip": (800.0, 700.0), "ankle": (1100.0, 400.0)}, parts=PARTS_PL)


def test_pl_11_torso_below_fifty_no_hip_cue():
    c, got = _no_hip_cues(lambda: _torso_45_pose())
    assert got == [(0.5, PlankHoldStarted(0.5, 0.0)), (0.5, Cue(0.5, "hold_start")),
                   (10.0, Cue(10.0, "hold_10"))]
    assert c.phase == "holding"


def test_pl_11_hip_equals_ankle_delta_unavailable():
    hip = (800.0, 500.0)
    c, got = _no_hip_cues(lambda: mk_pose({"shoulder": SHOULDER, "elbow": ELBOW, "wrist": (800.0, 600.0),
                                           "hip": hip, "ankle": hip}, parts=PARTS_PL))
    assert [e for t, e in got if isinstance(e, Cue)] == [Cue(0.5, "hold_start"), Cue(10.0, "hold_10")]
    assert c.phase == "holding"


def test_pl_11_other_sides_hip_is_not_used():
    # left (selected, higher confidence) has no hip/ankle; the right has a sagging hip with lower confidence
    left = {"shoulder": SHOULDER, "elbow": ELBOW, "wrist": (800.0, 600.0), "hip": (700.0, 500.0),
            "ankle": (900.0, 500.0)}
    h, a = dev_pts(30)
    right = {**left, "hip": h, "ankle": a}
    c = coach()
    got = []
    for t in times(0.0, 10.0, 0.1):
        p = mk_pose(left, right, lconf=0.9, rconf=0.6, rvisible=True, hidden=("left_hip", "left_ankle"),
                    parts=PARTS_PL)
        got += [(t, e) for e in c.update(p, t)]
    assert [e for t, e in got if isinstance(e, Cue)] == [Cue(0.5, "hold_start"), Cue(10.0, "hold_10")]


def test_pl_11_hold_timing_unaffected_by_hip_availability():
    c = coach()
    got = flat(hold(c, 10.0, 0.5, pose=IN(30, hidden=("left_ankle",))))
    assert got == [(0.5, PlankHoldStarted(0.5, 0.0)), (0.5, Cue(0.5, "hold_start")), (10.0, Cue(10.0, "hold_10"))]


# ----------------------------------------------------------------------------
# PL-12 priority
# ----------------------------------------------------------------------------
def test_pl_12_hold_mark_beats_hips_and_hips_fires_next_frame():
    c = coach()
    hold(c, 9.0, 0.5)
    assert c.update(IN(30), 9.5) == []  # sag run starts
    assert c.update(IN(30), 10.0) == [Cue(10.0, "hold_10")]
    assert c.update(IN(30), 10.5) == [Cue(10.5, "hips_up")]
    assert c.update(IN(30), 11.0) == []  # hold_10 was marked announced; hips cooldown now active


def test_pl_12_dropped_hold_mark_is_not_repeated_even_if_hips_keeps_failing():
    c = coach()
    hold(c, 9.0, 0.5)
    c.update(IN(30), 9.5)
    assert c.update(IN(30), 10.0) == [Cue(10.0, "hold_10")]
    got = []
    for t in times(10.5, 14.5, 0.5):
        got += [e for e in c.update(IN(30), t)]
    assert got == [Cue(10.5, "hips_up")]


def test_pl_12_hold_mark_beats_hips_down_too():
    c = coach()
    hold(c, 9.0, 0.5)
    c.update(IN(-30), 9.5)
    assert c.update(IN(-30), 10.0) == [Cue(10.0, "hold_10")]
    assert c.update(IN(-30), 10.5) == [Cue(10.5, "hips_down")]


def test_pl_12_at_most_one_cue_per_call():
    c = coach()
    hold(c, 9.0, 0.5)
    c.update(IN(30), 9.5)
    ev = c.update(IN(30), 10.0)
    assert len(cues(ev)) == 1


# ----------------------------------------------------------------------------
# PL-15 input errors
# ----------------------------------------------------------------------------
def test_pl_15_type_errors():
    c = PlankCoach()
    with pytest.raises(TypeError):
        c.update("pose", 0.0)
    with pytest.raises(TypeError):
        c.update(IN(), "1")
    with pytest.raises(TypeError):
        c.update(None, True)
    assert c.phase == "idle" and c.reps == 0


@pytest.mark.parametrize("bad_t", [None, "1", [1.0], (1.0,), False, True])
def test_pl_15_bad_t_types(bad_t):
    with pytest.raises(TypeError):
        PlankCoach().update(None, bad_t)


@pytest.mark.parametrize("bad_pose", [1, 1.0, object(), {}, [], b"x"])
def test_pl_15_bad_pose_types(bad_pose):
    with pytest.raises(TypeError):
        PlankCoach().update(bad_pose, 0.0)


def test_pl_15_int_t_and_equal_t_allowed():
    c = PlankCoach()
    assert c.update(None, 1) == []
    assert c.update(None, 1) == []
    assert c.update(IN(), 1) == []
    assert c.update(IN(), 2) == [PlankHoldStarted(2, 1), Cue(2, "hold_start")]


def test_pl_15_nonfinite_t():
    c = PlankCoach()
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            c.update(None, bad)
    assert c.update(None, 0.0) == []


def test_pl_15_time_backwards_and_no_state_change():
    c = coach()
    started(c)
    hold(c, 5.0, 0.5, 1.0)
    assert c.phase == "holding"
    with pytest.raises(ValueError):
        c.update(IN(), 4.999)
    with pytest.raises(TypeError):
        c.update("x", 100.0)
    with pytest.raises(ValueError):
        c.update(None, float("nan"))
    with pytest.raises(TypeError):
        c.update(None, True)
    # none of the rejected calls advanced time: the hold is intact and ends 1.0 s after the last real frame
    assert c.phase == "holding" and c.reps == 0
    assert c.hold_seconds == pytest.approx(5.0)
    assert c.update(IN(), 5.5) == []
    assert c.update(None, 6.49) == []
    assert c.update(None, 6.5) == [PlankHoldEnded(6.5, 5.5)]


def test_pl_15_rejected_call_does_not_start_or_end_anything():
    c = coach()
    assert c.update(IN(), 0.0) == []
    with pytest.raises(ValueError):
        c.update(IN(), -1.0)
    with pytest.raises(TypeError):
        c.update(IN(), "0.5")
    assert c.phase == "idle"
    assert c.update(IN(), 0.5) == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]


# ----------------------------------------------------------------------------
# PL-16 config errors
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [
    dict(upper_arm_max_deg=0), dict(upper_arm_max_deg=90), dict(upper_arm_max_deg=-1), dict(upper_arm_max_deg=91),
    dict(forearm_max_deg=0), dict(forearm_max_deg=90), dict(forearm_max_deg=100),
    dict(hip_limit_deg=0), dict(hip_limit_deg=90), dict(hip_limit_deg=-3),
    dict(start_hold_s=0), dict(start_hold_s=-1), dict(start_hold_s=float("nan")), dict(start_hold_s=float("inf")),
    dict(end_grace_s=0), dict(end_grace_s=float("nan")), dict(end_grace_s=float("inf")), dict(end_grace_s=-1),
    dict(hip_hold_s=0), dict(hip_hold_s=float("nan")), dict(hip_hold_s=float("inf")),
    dict(hip_cooldown_s=0), dict(hip_cooldown_s=-1), dict(hip_cooldown_s=float("inf")),
    dict(smoothing_frames=0), dict(smoothing_frames=10), dict(smoothing_frames=-1),
])
def test_pl_16_invalid_configs(kw):
    with pytest.raises(ValueError):
        PlankCoach(PlankConfig(**kw))


@pytest.mark.parametrize("v", [2.0, True, False, "3", None])
def test_pl_16_smoothing_frames_type_errors(v):
    with pytest.raises(TypeError):
        PlankCoach(PlankConfig(smoothing_frames=v))


@pytest.mark.parametrize("kw", [
    dict(upper_arm_max_deg=0.1), dict(upper_arm_max_deg=89.9), dict(forearm_max_deg=0.1),
    dict(forearm_max_deg=89.9), dict(hip_limit_deg=0.1), dict(hip_limit_deg=89.9),
    dict(smoothing_frames=1), dict(smoothing_frames=9), dict(start_hold_s=0.001),
])
def test_pl_16_valid_edge_configs(kw):
    PlankCoach(PlankConfig(**kw))


# ----------------------------------------------------------------------------
# PL-17 boundaries
# ----------------------------------------------------------------------------
def _starts(pose, config_kw=None):
    c = coach(**(config_kw or {}))
    c.update(pose, 0.0)
    return c.update(pose, 0.5) == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]


def test_pl_17_upper_arm_boundary():
    assert _starts(PL(30.0, 0.0, ubias="lo"))
    assert not _starts(PL(30.1, 0.0, ubias="hi"))


def test_pl_17_forearm_boundary():
    assert _starts(PL(0.0, 30.0, fbias="lo"))
    assert not _starts(PL(0.0, 30.1, fbias="hi"))


def test_pl_17_exact_custom_thresholds_at_45():
    # upper arm exactly 45 (dx == dy) and forearm exactly 45 (dx == dy) under every formula
    assert _starts(PL(45.0, 0.0), dict(upper_arm_max_deg=45.0))
    assert not _starts(PL(45.0, 0.0), dict(upper_arm_max_deg=44.9))
    assert _starts(PL(0.0, 45.0), dict(forearm_max_deg=45.0))
    assert not _starts(PL(0.0, 45.0), dict(forearm_max_deg=44.9))
    just_over = ((500.0, 400.0), (700.0, 599.0), (1000.0, 599.0))  # upper arm atan2(200, 199) > 45
    assert not _starts(PL(pts=just_over), dict(upper_arm_max_deg=45.0))
    assert _starts(PL(pts=just_over), dict(upper_arm_max_deg=45.5))


def test_pl_17_both_angles_must_hold():
    assert _starts(PL(30.0, 30.0, ubias="lo", fbias="lo"))
    assert not _starts(PL(30.1, 30.0, ubias="hi", fbias="lo"))
    assert not _starts(PL(30.0, 30.1, ubias="lo", fbias="hi"))


def test_pl_17_start_boundary():
    c = coach()
    assert c.update(IN(), 0.0) == []
    assert c.update(IN(), 0.49) == []
    assert c.phase == "idle"
    c = coach()
    c.update(IN(), 0.0)
    assert c.update(IN(), 0.5) == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]
    c = coach()
    c.update(IN(), 0.0)
    assert c.update(IN(), 0.5 - 5e-10) != []  # 1e-9 tolerance


def test_pl_17_start_hold_configurable():
    c = coach(start_hold_s=2.0)
    c.update(IN(), 0.0)
    assert c.update(IN(), 1.99) == []
    assert c.update(IN(), 2.0) == [PlankHoldStarted(2.0, 0.0), Cue(2.0, "hold_start")]


def test_pl_17_grace_boundary():
    c = coach()
    hold(c, 3.0, 0.5)
    assert c.update(OUT(), 3.99) == []
    assert c.phase == "holding"
    c = coach()
    hold(c, 3.0, 0.5)
    assert c.update(OUT(), 4.0) == [PlankHoldEnded(4.0, 3.0)]


def test_pl_17_grace_configurable():
    c = coach(end_grace_s=3.0)
    hold(c, 3.0, 0.5)
    assert c.update(OUT(), 5.99) == []
    assert c.update(OUT(), 6.0) == [PlankHoldEnded(6.0, 3.0)]


def test_pl_17_announcement_boundary():
    c = coach()
    hold(c, 9.5, 0.5)
    assert c.update(IN(), 9.99) == []
    assert c.update(IN(), 10.0) == [Cue(10.0, "hold_10")]
    c = coach()
    hold(c, 9.5, 0.5)
    assert c.update(IN(), 10.0 - 5e-10) == [Cue(10.0 - 5e-10, "hold_10")]  # 1e-9 tolerance


def test_pl_17_announcement_measured_from_started_at():
    c = coach()
    c.update(IN(), 3.0)
    assert c.update(IN(), 3.5) == [PlankHoldStarted(3.5, 3.0), Cue(3.5, "hold_start")]
    hold(c, 12.5, 0.5, 4.0)
    assert c.update(IN(), 12.99) == []
    assert c.update(IN(), 13.0) == [Cue(13.0, "hold_10")]


def test_pl_17_all_marks_up_to_300_once_and_nothing_after():
    c = coach()
    got = []
    for t in times(0.0, 400.0, 0.5):
        got += [(t, e) for e in c.update(IN(), t)]
    marks = [(t, e) for t, e in got if isinstance(e, Cue) and e.kind.startswith("hold_") and e.kind != "hold_start"]
    assert marks == [(float(k), Cue(float(k), f"hold_{k}")) for k in range(10, 301, 10)]
    assert [e for t, e in got if isinstance(e, Cue)][0] == Cue(0.5, "hold_start")
    assert len(got) == 2 + 30
    assert not any(isinstance(e, PlankHoldEnded) for t, e in got)


def test_pl_17_jump_past_300_announces_only_300():
    c = coach(end_grace_s=1000.0)
    started(c)
    assert c.update(IN(), 450.0) == [Cue(450.0, "hold_300")]
    assert c.update(IN(), 600.0) == []


def test_pl_17_jump_over_several_marks_announces_largest():
    c = coach(end_grace_s=1000.0)
    started(c)
    assert c.update(IN(), 75.0) == [Cue(75.0, "hold_70")]
    assert c.update(IN(), 79.9) == []
    assert c.update(IN(), 80.0) == [Cue(80.0, "hold_80")]


# ----------------------------------------------------------------------------
# side selection (plank contract)
# ----------------------------------------------------------------------------
def _sides(left_in, right_in, **kw):
    mk = lambda inn: {"shoulder": SHOULDER, "elbow": ELBOW, "wrist": (800.0, 600.0) if inn else (500.0, 900.0),
                      "hip": (700.0, 500.0), "ankle": (900.0, 500.0)}
    return mk_pose(mk(left_in), mk(right_in), rvisible=True, hidden=("left_hip", "left_ankle", "right_hip",
                                                                      "right_ankle"), parts=PARTS_PL, **kw)


def test_pl_contract_side_selection_by_mean_confidence_and_tie_left():
    assert _starts(_sides(True, False, lconf=0.9, rconf=0.6))
    assert not _starts(_sides(True, False, lconf=0.6, rconf=0.9))
    assert _starts(_sides(False, True, lconf=0.6, rconf=0.9))
    assert _starts(_sides(True, False, lconf=0.8, rconf=0.8))
    assert not _starts(_sides(False, True, lconf=0.8, rconf=0.8))


def test_pl_contract_side_selection_mean_of_three_keypoints():
    lc = {"shoulder": 1.0, "elbow": 1.0, "wrist": 0.4, "hip": 1.0, "ankle": 1.0}  # mean(s, e, w) = 0.8
    assert not _starts(_sides(True, False, lconf=lc, rconf=0.85))
    assert _starts(_sides(True, False, lconf=lc, rconf=0.75))


def test_pl_contract_side_with_missing_keypoint_is_unusable():
    mk_in = {"shoulder": SHOULDER, "elbow": ELBOW, "wrist": (800.0, 600.0), "hip": (700.0, 500.0),
             "ankle": (900.0, 500.0)}
    mk_out = {**mk_in, "wrist": (500.0, 900.0)}
    hid = ("left_hip", "left_ankle", "right_hip", "right_ankle")
    # right has the higher confidence but no visible wrist: the left (in plank) side is used
    p = mk_pose(mk_in, mk_out, lconf=0.6, rconf=0.99, rvisible=True, hidden=hid + ("right_wrist",),
                parts=PARTS_PL)
    assert _starts(p)
    # the only usable side is the right one
    p = mk_pose(mk_out, mk_in, lconf=0.99, rconf=0.6, rvisible=True, hidden=hid + ("left_elbow",), parts=PARTS_PL)
    assert _starts(p)
    # none usable: skipped
    p = mk_pose(mk_in, mk_in, lconf=0.9, rconf=0.9, rvisible=True, hidden=hid + ("left_shoulder", "right_wrist"),
                parts=PARTS_PL)
    assert not _starts(p)


def test_pl_contract_pose_without_arms_visible_is_skipped():
    c = coach()
    assert c.update(IN(), 0.0) == []
    assert c.update(PL(hidden=("left_elbow",)), 0.2) == []
    assert c.update(IN(), 0.5) == [PlankHoldStarted(0.5, 0.0), Cue(0.5, "hold_start")]


# ----------------------------------------------------------------------------
# PL-13 fixtures
# ----------------------------------------------------------------------------
@pytest.fixture(scope="session")
def plank_clip(detector):
    fixture_path("plank_side.mov")
    return _run_clip(detector, "plank_side.mov")


@pytest.fixture(scope="session")
def situp_clip_pl(detector):
    fixture_path("situp_side.mov")
    return _run_clip(detector, "situp_side.mov")


@pytest.fixture(scope="session")
def pushup_clip_pl(detector):
    fixture_path("pushup_side.mov")
    return _run_clip(detector, "pushup_side.mov")


def _run_plank(clip, name):
    fps = clip_fps(name)
    c = PlankCoach()
    events = []
    for i, pose in enumerate(clip["poses"]):
        events += c.update(pose, i / fps)
    return events


def test_pl_13_plank_clip_single_hold_never_ends(plank_clip):
    events = _run_plank(plank_clip, "plank_side.mov")
    starts = [e for e in events if isinstance(e, PlankHoldStarted)]
    assert len(starts) == 1
    assert starts[0].started_at <= 1.0
    assert not any(isinstance(e, PlankHoldEnded) for e in events)


def test_pl_13_pushup_clip_no_hold(pushup_clip_pl):
    events = _run_plank(pushup_clip_pl, "pushup_side.mov")
    assert not any(isinstance(e, PlankHoldStarted) for e in events)


def test_pl_13_situp_clip_no_hold(situp_clip_pl):
    events = _run_plank(situp_clip_pl, "situp_side.mov")
    assert not any(isinstance(e, PlankHoldStarted) for e in events)


# ----------------------------------------------------------------------------
# SH-1 shared interface
# ----------------------------------------------------------------------------
def _situp_seq():
    seq = []
    for i in range(2):
        b = 3.0 * i
        seq += [(SU(140), b), (SU(95), b + 0.5), (SU(90), b + 2.0), (SU(65), b + 2.2), (SU(120), b + 2.6)]
    return seq


def _plank_seq():
    seq = [(IN(), t) for t in times(0.0, 1.9, 0.1)]
    seq += [(IN(30), t) for t in times(2.0, 3.0, 0.1)]
    seq += [(IN(0), t) for t in times(3.1, 9.5, 0.1)]
    seq += [(IN(-30), t) for t in times(9.6, 10.6, 0.1)]
    seq += [(None, 12.0)]
    return seq


def test_sh_01_coach_protocol_and_keys():
    from fitness_coach.situp import SitupCoach

    assert isinstance(SitupCoach(), Coach)
    assert isinstance(PlankCoach(), Coach)
    for factory in (SitupCoach, PlankCoach):
        c = factory()
        assert set(c.cue_text) == set(c.cue_priority)
        assert all(type(v) is int for v in c.cue_priority.values())
    for factory in COACHES.values():
        assert isinstance(factory(), Coach)


def test_sh_01_emitted_cue_kinds_belong_to_the_coach():
    from fitness_coach.situp import SitupCoach, SitupConfig

    for c, seq in ((SitupCoach(SitupConfig(smoothing_frames=1)), _situp_seq()),
                   (PlankCoach(PlankConfig(smoothing_frames=1)), _plank_seq())):
        seen = set()
        for p, t in seq:
            for e in c.update(p, t):
                if isinstance(e, Cue):
                    assert e.kind in c.cue_text
                    assert e.text == c.cue_text[e.kind]
                    seen.add(e.kind)
        assert len(seen) >= 3
    assert {"hold_start", "hips_up", "hips_down", "hold_10"} <= seen


def test_sh_01_shared_text_invariant_across_four_coaches():
    from fitness_coach.pushup import PushupCoach
    from fitness_coach.situp import SitupCoach
    from fitness_coach.squat import SquatCoach

    coaches = [SquatCoach(), PushupCoach(), SitupCoach(), PlankCoach()]
    seen = {}
    for c in coaches:
        for k, v in c.cue_text.items():
            assert ALL_CUE_TEXT[k] == v
            assert seen.setdefault(k, v) == v
    assert PlankCoach.cue_text["hips_up"] == PushupCoach.cue_text["hips_up"] == "hips up"
    assert PlankCoach.cue_text["hips_down"] == PushupCoach.cue_text["hips_down"] == "hips down"
    assert SitupCoach.cue_text["sit_up"] == "up"
    assert PlankCoach.cue_text["hold_start"] == "go"
    assert set(ALL_CUE_TEXT) == set().union(*[set(c.cue_text) for c in coaches])


# ----------------------------------------------------------------------------
# SH-2 demos
# ----------------------------------------------------------------------------
def _run_mod(mod, *args, env=None):
    return subprocess.run([sys.executable, "-m", f"fitness_coach.{mod}", *args],
                          capture_output=True, text=True, cwd=ROOT, timeout=180, env=env)


@pytest.mark.parametrize("mod", ["situp_demo", "plank_demo"])
def test_sh_02_demo_help(mod):
    r = _run_mod(mod, "--help")
    assert r.returncode == 0, r.stderr
    for opt in ("--source", "--speak", "--rate", "--device", "--min-confidence"):
        assert opt in r.stdout


@pytest.mark.parametrize("mod", ["situp_demo", "plank_demo"])
def test_sh_02_demo_bad_source(mod):
    r = _run_mod(mod, "--source", "/nonexistent.mov")
    assert r.returncode == 1
    assert "cannot open" in r.stderr


@pytest.mark.parametrize("mod", ["situp_demo", "plank_demo"])
def test_sh_02_demo_bad_source_with_speak_exits_before_recording(mod, tmp_path):
    env = dict(os.environ, FITNESS_COACH_CACHE=str(tmp_path / "cache"))
    r = _run_mod(mod, "--speak", "--source", "/nonexistent.mov", env=env)
    assert r.returncode == 1
    assert "cannot open" in r.stderr
    assert not (tmp_path / "cache").exists()


def test_sh_02_demo_main_functions(capsys):
    from fitness_coach import plank_demo, situp_demo

    assert situp_demo.main(["--source", "/nonexistent.mov"]) == 1
    assert "cannot open" in capsys.readouterr().err
    assert plank_demo.main(["--source", "/nonexistent.mov"]) == 1
    assert "cannot open" in capsys.readouterr().err


def test_sh_02_runner_accepts_new_coaches(capsys):
    from fitness_coach.runner import run
    from fitness_coach.situp import SitupCoach

    assert run(SitupCoach, ["--source", "/nonexistent.mov"], prog="situp_demo") == 1
    assert "cannot open" in capsys.readouterr().err
    assert run(PlankCoach, ["--source", "/nonexistent.mov"], prog="plank_demo") == 1
    assert "cannot open" in capsys.readouterr().err
