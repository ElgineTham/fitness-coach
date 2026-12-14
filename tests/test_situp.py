"""Black-box tests for the sit-up part of specs/situp-plank.md (su_NN = SU-NN, sh_NN = SH-NN of that spec).

Poses are built by hand: only the left side visible at confidence 0.9 (shoulder, hip, knee, ankle).
The hip is fixed at (500, 700) and the knee at (500, 300); the shoulder is placed so that the hip angle
is h and the ankle so that the knee angle is `knee` (default 90).  Boundary angles are searched so that
several independent angle formulas all return the stated value exactly.
"""
import dataclasses
import math
import random
import statistics
import subprocess
import sys
from functools import lru_cache

import cv2
import pytest

from conftest import ROOT, _run_clip, fixture_path
from fitness_coach.events import Cue, SetEnded, SetStarted
from fitness_coach.pose import KEYPOINT_NAMES, Keypoint, Pose
from fitness_coach.situp import (
    SITUP_CUE_TEXT,
    SITUP_PRIORITY,
    SitupCoach,
    SitupConfig,
    SitupRepCompleted,
    hip_angle,
)
from test_squat import _knee_variants, ref_knee_angle, times

W, H = 4000, 4000
HIP = (500.0, 700.0)
KNEE = (500.0, 300.0)


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _find(vertex, ref, theta, bias, sign):
    """Point p so that the angle at `vertex` between `ref` and p is `theta` under every formula variant
    (bias 'lo': every variant <= theta, 'hi': every variant >= theta, None: closest)."""
    dx, dy = ref[0] - vertex[0], ref[1] - vertex[1]
    n = math.hypot(dx, dy)
    dx, dy = dx / n, dy / n
    a = math.radians(theta * sign)
    ux, uy = dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)
    rnd = random.Random(3)
    best = None
    for i in range(60000):
        length = rnd.choice([200, 300, 400, 500]) + rnd.randint(0, 800) * 0.5
        jit = (lambda: rnd.randint(-40, 40) * 1e-13) if i > 2000 else (lambda: 0.0)
        p = (vertex[0] + length * ux + jit(), vertex[1] + length * uy + jit())
        vs = _knee_variants(ref, vertex, p)
        if bias == "lo" and max(vs) > theta:
            continue
        if bias == "hi" and min(vs) < theta:
            continue
        err = max(abs(v - theta) for v in vs)
        if best is None or err < best[0]:
            best = (err, p)
        if err < 1e-12:
            break
    assert best is not None, f"no geometry for {theta} {bias}"
    return best[1]


def su_pts(h, knee=90.0, hbias=None, kbias=None):
    shoulder = _find(HIP, KNEE, float(h), hbias, 1)
    ankle = _find(KNEE, HIP, float(knee), kbias, -1)
    return {"shoulder": shoulder, "hip": HIP, "knee": KNEE, "ankle": ankle}


PARTS = ("shoulder", "hip", "knee", "ankle")


def mk_pose(left=None, right=None, lconf=0.9, rconf=0.1, rvisible=False, hidden=(), parts=PARTS):
    """left/right: dict part -> (x, y) or None; conf may be a float or a dict part -> float."""
    spec = {}
    for side, pts, conf, vis in (("left", left, lconf, True), ("right", right, rconf, rvisible)):
        for part in parts:
            n = f"{side}_{part}"
            if pts is None:
                spec[n] = (10.0, 10.0, 0.1, False)
            else:
                x, y = pts[part]
                c = conf[part] if isinstance(conf, dict) else conf
                spec[n] = (x, y, c, vis and n not in hidden)
    kps = []
    for name in KEYPOINT_NAMES:
        x, y, c, v = spec.get(name, (10.0, 10.0, 0.1, False))
        kps.append(Keypoint(name=name, x=float(x), y=float(y), confidence=float(c), visible=bool(v)))
    return Pose(keypoints=tuple(kps), bbox=(0.0, 0.0, float(W), float(H)), score=0.9,
                frame_width=W, frame_height=H)


def SU(h, knee=90.0, hbias=None, kbias=None, hidden=()):
    return mk_pose(su_pts(h, knee, hbias, kbias), hidden=hidden)


def coach(**kw):
    kw.setdefault("smoothing_frames", 1)
    return SitupCoach(SitupConfig(**kw))


def cues(ev):
    return [e for e in ev if isinstance(e, Cue)]


def kinds(ev):
    return [e.kind for e in cues(ev)]


def assert_rep(e, t, rep, min_h, dur):
    assert isinstance(e, SitupRepCompleted)
    assert e.t == pytest.approx(t, abs=1e-9)
    assert e.rep == rep
    assert e.min_hip_angle == pytest.approx(min_h, abs=1e-6)
    assert e.duration_s == pytest.approx(dur, abs=1e-9)


def to_rest(c, t_rise=0.5, t_rest=1.0):
    """idle -> rising (h=95 at t_rise) -> half rep -> rest (h=120 at t_rest); rest_since = t_rest."""
    assert c.update(SU(95), t_rise) == [SetStarted(t_rise), Cue(t_rise, "sit_up")]
    assert c.update(SU(120), t_rest) == []
    assert c.phase == "rest"


def to_up(c, t_rise=0.5, t_top=1.0, h=65):
    assert c.update(SU(95), t_rise) == [SetStarted(t_rise), Cue(t_rise, "sit_up")]
    ev = c.update(SU(h), t_top)
    assert kinds(ev) == ["rep_1"]
    assert c.phase == "up"


def do_rep(c, b):
    """One full rep from rest/idle starting at base time b (rise b+.5, top b+1.0, rest b+1.6)."""
    out = [c.update(SU(140), round(b, 9)), c.update(SU(95), round(b + 0.5, 9)),
           c.update(SU(65), round(b + 1.0, 9)), c.update(SU(120), round(b + 1.6, 9))]
    return out


# ----------------------------------------------------------------------------
# helper self-checks
# ----------------------------------------------------------------------------
BOUNDARY_HS = [(70.0, "lo"), (70.1, "hi"), (100.0, "hi"), (99.9, "lo"), (114.9, "lo"), (115.0, "hi")]


@pytest.mark.parametrize("h,bias", BOUNDARY_HS)
def test_helper_boundary_hip_angle_exact_under_all_formulas(h, bias):
    p = su_pts(h, hbias=bias)
    vs = _knee_variants(p["shoulder"], p["hip"], p["knee"])
    assert max(abs(v - h) for v in vs) < 1e-9
    assert (max(vs) <= h) if bias == "lo" else (min(vs) >= h)


@pytest.mark.parametrize("k,bias", [(130.0, "lo"), (130.1, "hi")])
def test_helper_boundary_knee_angle_exact_under_all_formulas(k, bias):
    p = su_pts(60, k, kbias=bias)
    vs = _knee_variants(p["hip"], p["knee"], p["ankle"])
    assert max(abs(v - k) for v in vs) < 1e-9
    assert (max(vs) <= k) if bias == "lo" else (min(vs) >= k)


@pytest.mark.parametrize("h", [60, 65, 80, 90, 95, 120, 140])
def test_helper_hip_angle_geometry(h):
    p = su_pts(h)
    assert ref_knee_angle(p["shoulder"], p["hip"], p["knee"]) == pytest.approx(h, abs=1e-9)
    assert ref_knee_angle(p["hip"], p["knee"], p["ankle"]) == pytest.approx(90.0, abs=1e-9)


# ----------------------------------------------------------------------------
# SU-1 geometry and contract constants
# ----------------------------------------------------------------------------
def test_su_01_hip_angle_examples():
    assert hip_angle((500, 300), (500, 500), (500, 700)) == pytest.approx(180.0, abs=1e-9)
    assert hip_angle((300, 500), (500, 500), (500, 700)) == pytest.approx(90.0, abs=1e-9)
    assert isinstance(hip_angle((500, 300), (500, 500), (500, 700)), float)


def test_su_01_hip_angle_extra():
    assert hip_angle((500, 300), (500, 500), (500, 300)) == pytest.approx(0.0, abs=1e-6)
    rnd = random.Random(2)
    for _ in range(50):
        s, h, k = [(rnd.uniform(0, 900), rnd.uniform(0, 900)) for _ in range(3)]
        got = hip_angle(s, h, k)
        assert 0.0 <= got <= 180.0
        assert got == pytest.approx(ref_knee_angle(s, h, k), abs=1e-9)
        assert hip_angle(k, h, s) == pytest.approx(got, abs=1e-9)


def test_su_01_hip_angle_same_as_knee_angle():
    from fitness_coach.squat import knee_angle

    rnd = random.Random(5)
    for _ in range(20):
        s, h, k = [(rnd.uniform(0, 900), rnd.uniform(0, 900)) for _ in range(3)]
        assert hip_angle(s, h, k) == knee_angle(s, h, k)


def test_su_01_hip_angle_zero_length_vector():
    p, q, r = (500, 300), (500, 500), (500, 700)
    with pytest.raises(ValueError):
        hip_angle(q, q, r)
    with pytest.raises(ValueError):
        hip_angle(p, q, q)
    with pytest.raises(ValueError):
        hip_angle(q, q, q)


def test_su_contract_constants_and_class_attributes():
    from fitness_coach.events import REP_CUE_TEXT

    assert SITUP_CUE_TEXT == {"sit_up": "up"}
    assert SITUP_PRIORITY == {"sit_up": 1}
    assert SitupCoach.name == "situp"
    rep_kinds = [f"rep_{i}" for i in range(1, 31)]
    assert SitupCoach.cue_text == {**SITUP_CUE_TEXT, **REP_CUE_TEXT}
    assert SitupCoach.cue_priority == {"sit_up": 1, **{k: 5 for k in rep_kinds}}
    assert len(SitupCoach.cue_text) == 31
    c = SitupCoach()
    assert c.name == "situp"
    assert c.cue_text == SitupCoach.cue_text and c.cue_priority == SitupCoach.cue_priority


def test_su_contract_config_defaults_frozen_keyword_only():
    cfg = SitupConfig()
    assert cfg.top_hip_angle == 70.0
    assert cfg.rise_hip_angle == 100.0
    assert cfg.rest_hip_angle == 115.0
    assert cfg.knee_max_deg == 130.0
    assert cfg.smoothing_frames == 3
    assert cfg.go_up_repeat_s == 1.5
    assert cfg.idle_timeout_s == 5.0
    assert [f.name for f in dataclasses.fields(cfg)] == [
        "top_hip_angle", "rise_hip_angle", "rest_hip_angle", "knee_max_deg", "smoothing_frames",
        "go_up_repeat_s", "idle_timeout_s"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.top_hip_angle = 60.0
    with pytest.raises(TypeError):
        SitupConfig(70.0)


def test_su_contract_initial_state_and_none_config():
    c = SitupCoach()
    assert c.phase == "idle" and c.reps == 0
    assert isinstance(c.update(None, 0.0), list)
    a, b = SitupCoach(), SitupCoach(SitupConfig())
    for p, t in [(SU(140), 0.0), (SU(95), 0.5), (SU(65), 1.0), (SU(120), 1.6)]:
        assert a.update(p, t) == b.update(p, t)


def test_su_contract_events_frozen_and_fields():
    assert [f.name for f in dataclasses.fields(SitupRepCompleted)] == ["t", "rep", "min_hip_angle", "duration_s"]
    e = SitupRepCompleted(1.0, 1, 65.0, 0.5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.rep = 2
    assert SitupRepCompleted(t=1.0, rep=1, min_hip_angle=65.0, duration_s=0.5) == e


def test_su_contract_deterministic():
    seq = [(SU(140), 0.0), (SU(95), 0.5), (SU(65), 1.0), (SU(120), 1.6), (None, 7.0)]
    runs = []
    for _ in range(2):
        c = SitupCoach(SitupConfig(smoothing_frames=1))
        runs.append([c.update(p, t) for p, t in seq])
    assert runs[0] == runs[1]


# ----------------------------------------------------------------------------
# SU-2 .. SU-7 behaviour
# ----------------------------------------------------------------------------
def test_su_02_one_good_sit_up():
    c = coach()
    assert c.update(SU(140), 0.0) == []
    assert c.phase == "idle"
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert c.phase == "rising"
    ev = c.update(SU(65), 1.0)
    assert len(ev) == 2
    assert ev[0] == Cue(1.0, "rep_1")
    assert_rep(ev[1], 1.0, 1, 65, 0.5)
    assert c.phase == "up" and c.reps == 1
    assert c.update(SU(120), 1.6) == []
    assert c.phase == "rest" and c.reps == 1


def test_su_03_three_sit_ups():
    c = coach()
    for i in range(3):
        b = 3.0 * i
        out = do_rep(c, b)
        assert out[0] == []
        if i == 0:
            assert out[1] == [SetStarted(0.5), Cue(0.5, "sit_up")]
        else:
            assert out[1] == [Cue(round(b + 0.5, 9), "sit_up")]
        assert len(out[2]) == 2
        assert out[2][0] == Cue(round(b + 1.0, 9), f"rep_{i + 1}")
        assert_rep(out[2][1], b + 1.0, i + 1, 65, 0.5)
        assert out[3] == []
        assert c.phase == "rest" and c.reps == i + 1


def test_su_04_go_up_repeat():
    c = coach()
    assert c.update(SU(90), 1.0) == [SetStarted(1.0), Cue(1.0, "sit_up")]
    got = []
    for t in times(1.1, 4.4, 0.1):
        ev = c.update(SU(90), t)
        got += [(t, e) for e in ev]
    assert got == [(2.5, Cue(2.5, "sit_up")), (4.0, Cue(4.0, "sit_up"))]
    assert c.phase == "rising"


def test_su_04_repeat_timer_resets_on_each_cue_and_is_per_rise():
    # S3: a new rise from rest restarts the timer
    c = coach()
    to_rest(c, 0.5, 1.0)
    assert c.update(SU(90), 2.0) == [Cue(2.0, "sit_up")]
    assert c.update(SU(90), 3.49) == []
    assert c.update(SU(90), 3.5) == [Cue(3.5, "sit_up")]
    assert c.update(SU(90), 4.99) == []
    assert c.update(SU(90), 5.0) == [Cue(5.0, "sit_up")]


def test_su_04_skipped_frames_never_fire_repeat():
    c = coach()
    assert c.update(SU(90), 1.0) == [SetStarted(1.0), Cue(1.0, "sit_up")]
    assert c.update(None, 2.5) == []
    assert c.update(SU(90, 140), 2.55) == []  # knee gate: skipped
    assert c.update(SU(90, hidden=("left_ankle",)), 2.6) == []
    assert c.phase == "rising"
    assert c.update(SU(90), 2.7) == [Cue(2.7, "sit_up")]
    assert c.update(SU(90), 4.19) == []
    assert c.update(SU(90), 4.2) == [Cue(4.2, "sit_up")]


def test_su_05_half_rep():
    c = coach()
    assert c.update(SU(140), 0.0) == []
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert c.update(SU(80), 1.0) == []
    assert c.phase == "rising"
    assert c.update(SU(120), 1.5) == []
    assert c.phase == "rest"
    assert c.reps == 0


def test_su_05_half_rep_after_a_rep_keeps_count_and_restarts_idle_timer():
    c = coach()
    do_rep(c, 0.0)
    assert c.reps == 1 and c.phase == "rest"
    assert c.update(SU(95), 3.0) == [Cue(3.0, "sit_up")]
    assert c.update(SU(80), 3.5) == []
    assert c.update(SU(120), 4.0) == []  # rest_since = 4.0
    assert c.phase == "rest" and c.reps == 1
    assert c.update(SU(140), 8.99) == []
    assert c.update(SU(140), 9.0) == [SetEnded(9.0, 1)]


def test_su_06_set_end():
    c = coach()
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert len(c.update(SU(65), 1.0)) == 2
    assert c.update(SU(120), 2.0) == []
    for t in times(2.5, 6.5, 0.5) + [6.99]:
        pose = SU(140) if t != 4.5 else None
        assert c.update(pose, t) == []
        assert c.phase == "rest"
    assert c.update(SU(140), 7.0) == [SetEnded(7.0, 1)]
    assert c.phase == "idle"
    assert c.reps == 1  # kept until the next SetStarted
    assert c.update(SU(95), 8.0) == [SetStarted(8.0), Cue(8.0, "sit_up")]
    assert c.reps == 0


def test_su_06_set_end_fires_on_none_pose():
    c = coach()
    to_up(c, 0.5, 1.0)
    assert c.update(SU(120), 2.0) == []
    assert c.update(None, 6.99) == []
    assert c.update(None, 7.0) == [SetEnded(7.0, 1)]
    assert c.phase == "idle"


def test_su_06_set_end_fires_on_other_skipped_frames():
    c = coach()
    to_up(c, 0.5, 1.0)
    assert c.update(SU(120), 2.0) == []
    assert c.update(SU(60, 140), 6.99) == []  # knee gated
    assert c.update(SU(60, 140), 7.0) == [SetEnded(7.0, 1)]


def test_su_06_end_check_precedes_rise_and_is_one_transition():
    c = coach()
    to_up(c, 0.5, 1.0)
    assert c.update(SU(120), 2.0) == []
    assert c.update(SU(95), 7.0) == [SetEnded(7.0, 1)]
    assert c.phase == "idle"
    assert c.update(SU(95), 7.1) == [SetStarted(7.1), Cue(7.1, "sit_up")]


def test_su_06_idle_timeout_configurable_and_time_tolerance():
    c = coach(idle_timeout_s=2.0)
    to_rest(c, 0.5, 1.0)
    assert c.update(None, 2.99) == []
    assert c.update(None, 3.0) == [SetEnded(3.0, 0)]
    c = coach()
    to_rest(c, 0.5, 1.0)
    assert c.update(None, 6.0 - 5e-10) == [SetEnded(6.0 - 5e-10, 0)]  # within the 1e-9 tolerance


def test_su_07_no_timeout_while_sitting_up_or_rising():
    c = coach()
    to_up(c, 0.5, 1.0)
    for t in times(2.0, 21.0, 1.0):
        assert c.update(SU(65), t) == []
        assert c.phase == "up"
    assert c.update(None, 40.0) == []
    assert c.update(SU(90), 50.0) == []  # still up: 90 is neither top nor rest
    assert c.phase == "up"
    # rising never times out either (only the repeat cue fires)
    c = coach()
    assert c.update(SU(90), 0.0) == [SetStarted(0.0), Cue(0.0, "sit_up")]
    assert c.update(None, 100.0) == []
    assert c.phase == "rising"


def test_su_07_up_to_rest_needs_rest_angle():
    c = coach()
    to_up(c, 0.5, 1.0)
    assert c.update(SU(114.9, hbias="lo"), 1.5) == []
    assert c.phase == "up"
    assert c.update(SU(115.0, hbias="hi"), 2.0) == []
    assert c.phase == "rest"
    assert c.reps == 1


def test_su_contract_up_then_rest_then_rise_is_new_rep():
    c = coach()
    to_up(c, 0.5, 1.0)
    assert c.update(SU(65), 1.2) == []  # still up: no second count
    assert c.reps == 1


# ----------------------------------------------------------------------------
# SU-8 knee gate
# ----------------------------------------------------------------------------
def test_su_08_knee_gate_from_idle():
    c = coach()
    assert c.update(SU(60, 131), 0.0) == []
    assert c.phase == "idle"
    assert c.update(SU(60, 180), 1.0) == []  # standing / straight legs
    assert c.phase == "idle"
    assert c.update(SU(60, 90), 2.0) == [SetStarted(2.0), Cue(2.0, "sit_up")]


def test_su_08_knee_gate_skips_frames_inside_rep():
    c = coach()
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert c.update(SU(60, 131), 1.0) == []
    assert c.phase == "rising" and c.reps == 0
    ev = c.update(SU(60, 90), 1.1)
    assert len(ev) == 2 and ev[0] == Cue(1.1, "rep_1")
    assert_rep(ev[1], 1.1, 1, 60.0, 0.6)
    assert c.reps == 1


def test_su_08_gated_frames_do_not_enter_smoothing_window():
    c = coach(smoothing_frames=3)
    for t in (0.0, 0.1, 0.2):
        assert c.update(SU(140), t) == []
    assert c.update(SU(60, 140), 0.3) == []  # skipped: must not enter the window
    assert c.update(SU(95), 0.4) == []  # median(140, 140, 95) = 140: no rise
    assert c.phase == "idle"
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]  # median(140, 95, 95) = 95


def test_su_08_knee_max_configurable():
    c = coach(knee_max_deg=100.0)
    assert c.update(SU(60, 110), 0.0) == []
    assert c.phase == "idle"
    assert c.update(SU(60, 100), 1.0) == [SetStarted(1.0), Cue(1.0, "sit_up")]


def test_su_08_hip_not_visible_or_knee_not_visible_is_skipped():
    for part in ("left_ankle", "left_knee", "left_hip", "left_shoulder"):
        c = coach()
        assert c.update(SU(60, hidden=(part,)), 0.0) == []
        assert c.phase == "idle"


# ----------------------------------------------------------------------------
# SU-9 smoothing
# ----------------------------------------------------------------------------
def test_su_09_smoothing_rejects_spike():
    c = coach(smoothing_frames=3)
    seq = [(95, 0.5), (95, 0.6), (60, 0.7), (95, 0.8)]
    out = [c.update(SU(h), t) for h, t in seq]
    assert out[0] == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert out[1] == [] and out[2] == [] and out[3] == []
    assert c.reps == 0 and c.phase == "rising"


def test_su_09_without_smoothing_spike_counts():
    c = coach(smoothing_frames=1)
    seq = [(95, 0.5), (95, 0.6), (60, 0.7), (95, 0.8)]
    out = [c.update(SU(h), t) for h, t in seq]
    assert out[0] == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert out[1] == []
    assert len(out[2]) == 2 and out[2][0] == Cue(0.7, "rep_1")
    assert_rep(out[2][1], 0.7, 1, 60, 0.2)
    assert out[3] == []
    assert c.reps == 1 and c.phase == "up"


def test_su_09_partial_window_median_and_min_uses_smoothed_values():
    c = coach(smoothing_frames=3)
    # raw 95, 80, 60, 50 -> smoothed 95, 87.5 (median of two), 80, 60
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert c.update(SU(80), 0.6) == []
    assert c.update(SU(60), 0.7) == []
    ev = c.update(SU(50), 0.8)
    assert len(ev) == 2 and ev[0] == Cue(0.8, "rep_1")
    assert_rep(ev[1], 0.8, 1, 60, 0.3)


def test_su_09_partial_window_in_idle():
    c = coach(smoothing_frames=3)
    assert c.update(SU(140), 0.0) == []
    assert c.update(SU(95), 0.1) == []  # median(140, 95) = 117.5
    assert c.phase == "idle"
    assert c.update(SU(95), 0.2) == [SetStarted(0.2), Cue(0.2, "sit_up")]  # median(140, 95, 95) = 95


def test_su_09_window_is_never_cleared():
    c = coach(smoothing_frames=3)
    for t in (0.0, 0.1, 0.2):
        assert c.update(SU(120), t) == []
    assert c.update(SU(60), 0.3) == []  # median(120, 120, 60) = 120
    assert c.update(SU(60), 0.4) == [SetStarted(0.4), Cue(0.4, "sit_up")]  # median(120, 60, 60) = 60 -> rise
    # window survives SetEnded and later sets
    c = coach(smoothing_frames=3)
    assert c.update(SU(95), 0.0) == [SetStarted(0.0), Cue(0.0, "sit_up")]
    assert c.update(SU(120), 0.1) == []
    assert c.update(SU(120), 0.2) == []
    assert c.phase == "rest"
    assert c.update(None, 6.0) == [SetEnded(6.0, 0)]
    assert c.update(SU(60), 6.1) == []  # window (120, 120, 60) -> 120 (a cleared window would give 60)
    assert c.phase == "idle"


def test_su_09_smoothing_frames_nine():
    c = coach(smoothing_frames=9)
    for i in range(5):
        assert c.update(SU(140), 0.1 * i) == []
    # window 140 x5 then four 60s: median stays 140 until the fifth 60
    for i in range(4):
        assert c.update(SU(60), 1.0 + 0.1 * i) == []
    assert c.phase == "idle"
    assert c.update(SU(60), 1.4)[0] == SetStarted(1.4)


# ----------------------------------------------------------------------------
# SU-10 side selection
# ----------------------------------------------------------------------------
def test_su_10_higher_mean_confidence_side_wins():
    up, low = su_pts(60), su_pts(140)
    c = coach()
    assert c.update(mk_pose(low, up, lconf=0.9, rconf=0.6, rvisible=True), 0.5) == []
    assert c.phase == "idle"
    c = coach()
    assert c.update(mk_pose(low, up, lconf=0.6, rconf=0.9, rvisible=True), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    c = coach()
    assert c.update(mk_pose(up, low, lconf=0.9, rconf=0.6, rvisible=True), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]


def test_su_10_mean_not_max_over_four_keypoints():
    up, low = su_pts(60), su_pts(140)
    lc = {"shoulder": 1.0, "hip": 1.0, "knee": 1.0, "ankle": 0.4}  # mean 0.85
    c = coach()
    # right (uniform 0.9) wins although left has a higher maximum
    assert c.update(mk_pose(up, low, lconf=lc, rconf=0.9, rvisible=True), 0.5) == []
    c = coach()
    assert c.update(mk_pose(up, low, lconf=lc, rconf=0.8, rvisible=True), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]


def test_su_10_tie_goes_left_and_unusable_side_ignored():
    up, low = su_pts(60), su_pts(140)
    c = coach()
    assert c.update(mk_pose(low, up, lconf=0.8, rconf=0.8, rvisible=True), 0.5) == []
    c = coach()
    assert c.update(mk_pose(up, low, lconf=0.8, rconf=0.8, rvisible=True), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    # right has higher confidence but its knee is not visible: the left side is used
    c = coach()
    p = mk_pose(low, up, lconf=0.6, rconf=0.99, rvisible=True, hidden=("right_knee",))
    assert c.update(p, 0.5) == []
    # left unusable: the right side is used even with lower confidence
    c = coach()
    p = mk_pose(low, up, lconf=0.99, rconf=0.6, rvisible=True, hidden=("left_ankle",))
    assert c.update(p, 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    # neither usable: skipped
    c = coach()
    p = mk_pose(up, up, lconf=0.9, rconf=0.9, rvisible=True, hidden=("left_hip", "right_ankle"))
    assert c.update(p, 0.5) == []


def test_su_10_right_side_only_pose_works():
    c = coach()
    assert c.update(mk_pose(None, su_pts(60), rconf=0.95, rvisible=True), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]


# ----------------------------------------------------------------------------
# SU-12 input errors
# ----------------------------------------------------------------------------
def test_su_12_type_errors():
    c = SitupCoach()
    with pytest.raises(TypeError):
        c.update("pose", 0.0)
    with pytest.raises(TypeError):
        c.update(SU(140), "1")
    with pytest.raises(TypeError):
        c.update(None, True)
    assert c.phase == "idle" and c.reps == 0


@pytest.mark.parametrize("bad_t", [None, "1", [1.0], (1.0,), False, True])
def test_su_12_bad_t_types(bad_t):
    with pytest.raises(TypeError):
        SitupCoach().update(None, bad_t)


@pytest.mark.parametrize("bad_pose", [1, 1.0, object(), {}, [], b"x"])
def test_su_12_bad_pose_types(bad_pose):
    with pytest.raises(TypeError):
        SitupCoach().update(bad_pose, 0.0)


def test_su_12_int_t_accepted_and_equal_t_allowed():
    c = SitupCoach()
    assert c.update(None, 1) == []
    assert c.update(None, 1) == []
    assert c.update(None, 2) == []


def test_su_12_nonfinite_t():
    c = SitupCoach()
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            c.update(None, bad)
    assert c.update(None, 0.0) == []


def test_su_12_time_must_not_go_backwards_and_no_state_change():
    c = coach()
    assert c.update(SU(90), 1.0) == [SetStarted(1.0), Cue(1.0, "sit_up")]
    assert c.update(SU(90), 2.0) == []
    with pytest.raises(ValueError):
        c.update(SU(90), 1.999)
    assert c.phase == "rising" and c.reps == 0
    with pytest.raises(TypeError):
        c.update("x", 3.0)
    with pytest.raises(ValueError):
        c.update(None, float("nan"))
    with pytest.raises(ValueError):
        c.update(SU(65), 0.5)  # would be a rep if it were accepted
    assert c.reps == 0
    # the repeat timer is still based on t=1.0
    assert c.update(SU(90), 2.49) == []
    assert c.update(SU(90), 2.5) == [Cue(2.5, "sit_up")]


def test_su_12_failed_call_does_not_fire_idle_timeout():
    c = coach()
    to_rest(c, 0.5, 1.0)
    with pytest.raises(TypeError):
        c.update("x", 9.0)
    with pytest.raises(ValueError):
        c.update(None, float("inf"))
    assert c.phase == "rest"
    assert c.update(None, 5.99) == []
    assert c.update(None, 6.0) == [SetEnded(6.0, 0)]


# ----------------------------------------------------------------------------
# SU-13 config validation
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [
    dict(top_hip_angle=100),
    dict(top_hip_angle=100.0, rise_hip_angle=100.0),
    dict(rise_hip_angle=115),
    dict(rise_hip_angle=60),
    dict(rest_hip_angle=180.1),
    dict(top_hip_angle=0),
    dict(top_hip_angle=-5),
    dict(knee_max_deg=0),
    dict(knee_max_deg=-1),
    dict(knee_max_deg=180.1),
    dict(go_up_repeat_s=0),
    dict(go_up_repeat_s=-1),
    dict(go_up_repeat_s=float("nan")),
    dict(go_up_repeat_s=float("inf")),
    dict(idle_timeout_s=0),
    dict(idle_timeout_s=-2),
    dict(idle_timeout_s=float("nan")),
    dict(idle_timeout_s=float("inf")),
    dict(smoothing_frames=0),
    dict(smoothing_frames=10),
    dict(smoothing_frames=-1),
])
def test_su_13_invalid_configs(kw):
    with pytest.raises(ValueError):
        SitupCoach(SitupConfig(**kw))


@pytest.mark.parametrize("v", [True, False, 2.0, "3", None])
def test_su_13_smoothing_frames_type_errors(v):
    with pytest.raises(TypeError):
        SitupCoach(SitupConfig(smoothing_frames=v))


@pytest.mark.parametrize("kw", [
    dict(rest_hip_angle=180),
    dict(knee_max_deg=180),
    dict(knee_max_deg=0.1),
    dict(top_hip_angle=0.1),
    dict(smoothing_frames=1),
    dict(smoothing_frames=9),
    dict(go_up_repeat_s=0.001),
    dict(top_hip_angle=99.9, rise_hip_angle=100, rest_hip_angle=100.1),
])
def test_su_13_valid_edge_configs(kw):
    SitupCoach(SitupConfig(**kw))


# ----------------------------------------------------------------------------
# SU-14 boundaries
# ----------------------------------------------------------------------------
def test_su_14_top_boundary():
    c = coach()
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    ev = c.update(SU(70.0, hbias="lo"), 1.0)
    assert len(ev) == 2 and ev[0] == Cue(1.0, "rep_1")
    assert_rep(ev[1], 1.0, 1, 70.0, 0.5)
    c = coach()
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert c.update(SU(70.1, hbias="hi"), 1.0) == []
    assert c.phase == "rising" and c.reps == 0


def test_su_14_rise_boundary_from_rest():
    c = coach()
    to_rest(c)
    assert c.update(SU(100.0, hbias="hi"), 1.5) == []
    assert c.phase == "rest"
    c = coach()
    to_rest(c)
    assert c.update(SU(99.9, hbias="lo"), 1.5) == [Cue(1.5, "sit_up")]
    assert c.phase == "rising"


def test_su_14_rise_boundary_from_idle():
    c = coach()
    assert c.update(SU(100.0, hbias="hi"), 0.5) == []
    assert c.phase == "idle"
    assert c.update(SU(99.9, hbias="lo"), 1.0) == [SetStarted(1.0), Cue(1.0, "sit_up")]


def test_su_14_rest_boundary_from_rising():
    c = coach()
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert c.update(SU(114.9, hbias="lo"), 0.8) == []
    assert c.phase == "rising"
    c = coach()
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert c.update(SU(115.0, hbias="hi"), 0.8) == []
    assert c.phase == "rest"


def test_su_14_knee_gate_boundary():
    c = coach()
    assert c.update(SU(60, 130.0, kbias="lo"), 0.0) == [SetStarted(0.0), Cue(0.0, "sit_up")]
    c = coach()
    assert c.update(SU(60, 130.1, kbias="hi"), 0.0) == []
    assert c.phase == "idle"


def test_su_14_exact_geometry_with_custom_thresholds():
    # h = 90.0 exactly under every formula (perpendicular vectors)
    pts = {"shoulder": (900.0, 700.0), "hip": HIP, "knee": KNEE, "ankle": (900.0, 300.0)}
    pose = mk_pose(pts)
    assert ref_knee_angle(pts["shoulder"], HIP, KNEE) == 90.0
    c = SitupCoach(SitupConfig(smoothing_frames=1, top_hip_angle=90.0, rise_hip_angle=100.0))
    assert c.update(mk_pose({**pts, "shoulder": (900.0, 701.0)}), 0.0) == [SetStarted(0.0), Cue(0.0, "sit_up")]
    ev = c.update(pose, 0.5)
    assert kinds(ev) == ["rep_1"]
    c = SitupCoach(SitupConfig(smoothing_frames=1, top_hip_angle=89.0, rise_hip_angle=90.0, rest_hip_angle=120.0))
    assert c.update(pose, 0.0) == []  # h == rise: not a rise
    assert c.phase == "idle"
    c = SitupCoach(SitupConfig(smoothing_frames=1, top_hip_angle=30.0, rise_hip_angle=60.0, rest_hip_angle=90.0))
    assert c.update(mk_pose({**pts, "shoulder": (900.0, 701.0)}), 0.0) == []
    assert c.update(SU(50), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert c.update(pose, 1.0) == []  # h == rest: rest
    assert c.phase == "rest"
    # knee angle 90.0 exactly: knee_max_deg=90 accepts, anything lower rejects
    assert ref_knee_angle(HIP, KNEE, pts["ankle"]) == 90.0
    knee90 = mk_pose({**su_pts(60), "ankle": pts["ankle"]})
    c = SitupCoach(SitupConfig(smoothing_frames=1, knee_max_deg=90.0))
    assert c.update(knee90, 0.0) == [SetStarted(0.0), Cue(0.0, "sit_up")]
    c = SitupCoach(SitupConfig(smoothing_frames=1, knee_max_deg=89.0))
    assert c.update(knee90, 0.0) == []


def test_su_14_idle_timeout_boundary_and_repeat_boundary():
    c = coach()
    to_rest(c, 0.5, 1.0)
    assert c.update(SU(140), 5.99) == []
    assert c.update(SU(140), 6.0) == [SetEnded(6.0, 0)]
    c = coach()
    assert c.update(SU(90), 0.0) == [SetStarted(0.0), Cue(0.0, "sit_up")]
    assert c.update(SU(90), 1.49) == []
    assert c.update(SU(90), 1.5) == [Cue(1.5, "sit_up")]


# ----------------------------------------------------------------------------
# SU-15 rep 31
# ----------------------------------------------------------------------------
def test_su_15_rep_30_and_31():
    c = coach()
    last = None
    for i in range(31):
        b = 2.0 * i
        out = do_rep(c, b)
        last = out[2]
        rep = i + 1
        if rep <= 30:
            assert len(last) == 2
            assert last[0] == Cue(round(b + 1.0, 9), f"rep_{rep}")
            assert isinstance(last[1], SitupRepCompleted)
        else:
            assert len(last) == 1
            assert isinstance(last[0], SitupRepCompleted)
            assert not any(isinstance(e, Cue) for e in last)
            assert last[0].rep == 31
    assert c.reps == 31


# ----------------------------------------------------------------------------
# event order
# ----------------------------------------------------------------------------
def test_su_contract_event_order_started_before_cue():
    c = coach()
    ev = c.update(SU(60), 0.0)
    assert ev == [SetStarted(0.0), Cue(0.0, "sit_up")]


def test_su_contract_one_transition_per_call():
    # from idle a deep frame starts the set (S1) but does not also count a rep (S4)
    c = coach()
    assert c.update(SU(60), 0.0) == [SetStarted(0.0), Cue(0.0, "sit_up")]
    assert c.phase == "rising" and c.reps == 0
    ev = c.update(SU(60), 0.1)
    assert kinds(ev) == ["rep_1"]
    # from rest a deep frame starts the rise (S3) but does not also count a rep
    c = coach()
    to_rest(c)
    assert c.update(SU(60), 1.5) == [Cue(1.5, "sit_up")]
    assert c.phase == "rising" and c.reps == 0
    # one transition: rep at top does not also go to rest
    c = coach()
    assert c.update(SU(95), 0.5) == [SetStarted(0.5), Cue(0.5, "sit_up")]
    assert kinds(c.update(SU(60), 1.0)) == ["rep_1"]
    assert c.phase == "up"


# ----------------------------------------------------------------------------
# SU-11 fixture
# ----------------------------------------------------------------------------
@pytest.fixture(scope="session")
def situp_clip(detector):
    fixture_path("situp_side.mov")
    return _run_clip(detector, "situp_side.mov")


def clip_fps(name):
    cap = cv2.VideoCapture(str(fixture_path(name)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps and fps > 0 else 30


def test_su_11_fixture_clip(situp_clip):
    fps = clip_fps("situp_side.mov")
    c = SitupCoach()
    calls = []
    for i, pose in enumerate(situp_clip["poses"]):
        calls.append(c.update(pose, i / fps))
    events = [e for ev in calls for e in ev]
    assert sum(isinstance(e, SetStarted) for e in events) == 1
    assert not any(isinstance(e, SetEnded) for e in events)
    reps = [e for e in events if isinstance(e, SitupRepCompleted)]
    assert 3 <= len(reps) <= 5
    for r in reps:
        assert r.min_hip_angle <= 70
        call = next(ev for ev in calls if r in ev)
        assert Cue(r.t, f"rep_{r.rep}") in call
    assert [r.rep for r in reps] == list(range(1, len(reps) + 1))
