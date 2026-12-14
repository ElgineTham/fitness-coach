"""Black-box tests for specs/pushup-coach.md: the push-up coach (pu_acNN = AC-NN of that spec).

Poses are built by hand: left side visible at confidence 0.9 (shoulder, elbow, wrist, hip, knee), the
body horizontal (torso_angle 90) and hip deviation 0 unless a test says otherwise.  Boundary angles are
chosen so that several independent angle formulas all return the stated value exactly.
"""
import dataclasses
import math
import os
import random
import statistics
import subprocess
import sys
from functools import lru_cache

import cv2
import pytest

from conftest import ROOT, fixture_path
from fitness_coach.events import Cue, SetEnded, SetStarted
from fitness_coach.pose import KEYPOINT_NAMES, Keypoint, Pose
from fitness_coach.pushup import (
    PUSHUP_CUE_TEXT,
    PUSHUP_PRIORITY,
    PushupCoach,
    PushupConfig,
    PushupRepCompleted,
    elbow_angle,
    hip_deviation,
)
import pushup_geometry_data as GEO
from test_squat import _knee_variants, _torso_variants, leg, ref_knee_angle, times

W, H = 4000, 4000


# ----------------------------------------------------------------------------
# Independent geometry
# ----------------------------------------------------------------------------
def ref_hip_dev(s, h, k):
    """Spec formula: magnitude 180 - angle_at_hip; sign from hip.y vs projection of hip on shoulder-knee."""
    mag = 180.0 - ref_knee_angle(s, h, k)
    kx, ky = k[0] - s[0], k[1] - s[1]
    sc = ((h[0] - s[0]) * kx + (h[1] - s[1]) * ky) / (kx * kx + ky * ky)
    py = s[1] + sc * ky
    if h[1] > py:
        return mag
    if h[1] < py:
        return -mag
    return 0.0


def ref_torso(s, h):
    u = (s[0] - h[0], s[1] - h[1])
    return math.degrees(math.atan2(abs(u[0]), -u[1]))


def _log_miss(kind, key, value):
    """Set PU_GEOM_LOG=<file> to collect derived coordinates that are missing from the data module."""
    path = os.environ.get("PU_GEOM_LOG")
    if path:
        with open(path, "a") as fh:
            fh.write(repr((kind, key, value)) + "\n")


def _derive_dev(S, delta):
    """(hip, ankle) so that the hip deviation is `delta` (+ sag / - pike) for shoulder S; the
    found coordinates make every angle-formula variant return |delta| exactly where possible."""
    sign = 1.0 if delta > 0 else -1.0
    target = abs(delta)
    t = math.tan(math.radians(target / 2.0))
    rnd = random.Random(11)
    best = None
    for _ in range(200000):
        a = rnd.choice([200, 250, 300, 400, 500]) + rnd.randint(0, 400) * 0.5
        d = a * t * (1 + rnd.randint(-40, 40) * 1.1e-16)
        h = (S[0] + a, S[1] + sign * d)
        k = (S[0] + 2 * a, S[1])
        vs = [180.0 - v for v in _knee_variants(S, h, k)]
        err = max(abs(v - target) for v in vs)
        if best is None or err < best[0]:
            best = (err, h, k)
        if err == 0.0:
            break
    return best[1], best[2]


def _derive_torso_hip(S, phi, bias):
    """Hip so that torso_angle(S, hip) == phi under all formula variants (bias 'hi': all >= phi,
    'lo': all < phi)."""
    rnd = random.Random(5)
    best = None
    for _ in range(200000):
        L = rnd.choice([200, 300, 400]) + rnd.randint(0, 200) * 0.5
        ph = math.radians(phi)
        hx = S[0] - L * math.sin(ph) + rnd.randint(-30, 30) * 1e-13
        hy = S[1] + L * math.cos(ph) + rnd.randint(-30, 30) * 1e-13
        hip = (hx, hy)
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


ELBOW = (500.0, 700.0)


def _derive_arm(theta):
    """(shoulder, elbow, wrist) with angle `theta` at the elbow; exact under every formula variant
    where a search finds such coordinates (falls back to the squat helper's leg())."""
    s0, e0, w0 = leg(theta)
    if max(abs(v - theta) for v in _knee_variants(s0, e0, w0)) == 0.0:
        return s0, e0, w0
    rnd = random.Random(7)
    best = (max(abs(v - theta) for v in _knee_variants(s0, e0, w0)), s0, e0, w0)
    for _ in range(300000):
        psi = rnd.uniform(0, 180)
        a1 = math.radians(psi)
        a2 = math.radians(psi - theta)
        L, M = rnd.uniform(150, 500), rnd.uniform(150, 500)
        s = (ELBOW[0] + L * math.sin(a1), ELBOW[1] + L * math.cos(a1))
        w = (ELBOW[0] + M * math.sin(a2), ELBOW[1] + M * math.cos(a2))
        vs = _knee_variants(s, ELBOW, w)
        if min(vs) < theta:  # no exact solution exists for some boundaries: require every variant >= theta
            continue
        err = max(abs(v - theta) for v in vs)
        if best[0] is None or best[1] is None or err < best[0] or min(
                _knee_variants(best[1], ELBOW, best[3])) < theta:
            best = (err, s, ELBOW, w)
        if err == 0.0:
            break
    return best[1], best[2], best[3]


# Precomputed coordinates (tests/pushup_geometry_data.py) make the pose builders instant; the
# _derive_* searches above re-derive them (a helper test checks a few) and serve as fallback.
@lru_cache(maxsize=None)
def arm(theta):
    if theta in GEO.ARM:
        return GEO.ARM[theta]
    r = _derive_arm(theta)
    _log_miss("ARM", theta, r)
    return r


@lru_cache(maxsize=None)
def dev_pts(theta, delta):
    """(hip, ankle) for the arm with elbow angle `theta`: shoulder-hip-ankle deviation == delta."""
    S = arm(theta)[0]
    if delta == 0:
        return (S[0] + 400.0, S[1]), (S[0] + 800.0, S[1])
    if (theta, delta) in GEO.DEV:
        return GEO.DEV[(theta, delta)]
    r = _derive_dev(S, delta)
    _log_miss("DEV", (theta, delta), r)
    return r


@lru_cache(maxsize=None)
def hip_for_torso(theta, phi, bias):
    if (theta, phi, bias) in GEO.TORSO:
        return GEO.TORSO[(theta, phi, bias)]
    r = _derive_torso_hip(arm(theta)[0], phi, bias)
    _log_miss("TORSO", (theta, phi, bias), r)
    return r


def pu_points(theta, delta=0.0, torso=None, bias=None):
    theta = float(theta)
    s, e, w = arm(theta)  # angle at e between s and w equals theta
    if torso is None:
        h, a = dev_pts(theta, float(delta))  # shoulder-hip-ankle deviation == delta
    else:
        h = hip_for_torso(theta, float(torso), bias)
        a = (h[0] + 600.0, h[1])
    k = ((h[0] + a[0]) / 2.0, (h[1] + a[1]) / 2.0)  # knee: anywhere consistent (midpoint of hip-ankle)
    return {"shoulder": s, "elbow": e, "wrist": w, "hip": h, "knee": k, "ankle": a}


PART = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


def make_pose(left=None, right=None, lconf=0.9, rconf=0.1, rvisible=False, hidden=()):
    spec = {}
    for side, pts, conf, vis in (("left", left, lconf, True), ("right", right, rconf, rvisible)):
        for part in PART:
            n = f"{side}_{part}"
            if pts is None:
                spec[n] = (10.0, 10.0, 0.1, False)
            else:
                x, y = pts[part]
                spec[n] = (x, y, conf, vis and n not in hidden)
    kps = []
    for name in KEYPOINT_NAMES:
        x, y, c, v = spec.get(name, (10.0, 10.0, 0.1, False))
        kps.append(Keypoint(name=name, x=float(x), y=float(y), confidence=float(c), visible=bool(v)))
    return Pose(keypoints=tuple(kps), bbox=(0.0, 0.0, float(W), float(H)), score=0.9,
                frame_width=W, frame_height=H)


def PU(theta, delta=0.0, torso=None, bias=None, hidden=()):
    return make_pose(pu_points(theta, delta, torso, bias), hidden=hidden)


TOP = 170


def NOVIS():
    """Wrist not visible -> frame skipped (geometry otherwise a normal rep frame)."""
    return PU(100, 0, hidden=("left_wrist",))


def GATED(theta=60):
    """Torso angle 30 < 50 -> plank gate skips the frame."""
    return PU(theta, torso=30.0)


def coach(**kw):
    kw.setdefault("smoothing_frames", 1)
    return PushupCoach(PushupConfig(**kw))


def cues(ev):
    return [e for e in ev if isinstance(e, Cue)]


def kinds(ev):
    return [e.kind for e in cues(ev)]


def start_down(c, t=0.5, theta=100):
    ev = c.update(PU(theta), t)
    assert ev == [SetStarted(t), Cue(t, "go_lower")]
    assert c.phase == "down"


def to_up(c, t0=0.5, t1=1.0, theta=85):
    start_down(c, t0)
    assert c.update(PU(theta), t1) == [Cue(t1, "push_up")]
    assert c.phase == "up"


def assert_rep(e, t, rep, min_e, max_h, dur):
    assert isinstance(e, PushupRepCompleted)
    assert e.t == pytest.approx(t)
    assert e.rep == rep
    assert e.min_elbow_angle == pytest.approx(min_e, abs=1e-6)
    assert e.max_abs_hip_deviation == pytest.approx(max_h, abs=1e-6)
    assert e.duration_s == pytest.approx(dur)


def do_rep(c, t0):
    return [
        c.update(PU(100), t0),
        c.update(PU(85), t0 + 0.5),
        c.update(PU(110), t0 + 0.8),
        c.update(PU(TOP), t0 + 1.1),
    ]


def half_rep_to_top(c, t0=0.5):
    start_down(c, t0)
    assert c.update(PU(125), t0 + 0.1) == []
    assert c.phase == "top"


# ----------------------------------------------------------------------------
# Helper self-checks (my own pose builders)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("theta", [60, 65, 80, 85, 90.0, 90.1, 100, 104.9, 105.0, 110, 119.9, 120.0, 125, 170])
def test_helper_arm_geometry(theta):
    p = pu_points(theta)
    assert ref_knee_angle(p["shoulder"], p["elbow"], p["wrist"]) == pytest.approx(theta, abs=1e-9)
    assert ref_torso(p["shoulder"], p["hip"]) == pytest.approx(90.0, abs=1e-9)
    assert ref_hip_dev(p["shoulder"], p["hip"], p["ankle"]) == 0.0


@pytest.mark.parametrize("theta", [90.0, 105.0])
def test_helper_boundary_elbow_exact_under_all_formulas(theta):
    p = pu_points(theta)
    vs = _knee_variants(p["shoulder"], p["elbow"], p["wrist"])
    assert vs == [float(theta)] * len(vs)


def test_helper_lockout_elbow_never_below_120_under_any_formula():
    # an exact 120.0 is not representable under every formula; every variant must be >= 120.0
    p = pu_points(120.0)
    vs = _knee_variants(p["shoulder"], p["elbow"], p["wrist"])
    assert min(vs) >= 120.0 and max(vs) < 120.0 + 1e-9


@pytest.mark.parametrize("delta", [20, -20, 30, -30, 15.0, -15.0, 15.1, -15.1])
def test_helper_dev_geometry_and_sign(delta):
    p = pu_points(100, delta)
    assert ref_hip_dev(p["shoulder"], p["hip"], p["ankle"]) == pytest.approx(delta, abs=1e-9)
    assert ref_torso(p["shoulder"], p["hip"]) > 60


@pytest.mark.parametrize("delta", [15.0, -15.0])
def test_helper_boundary_dev_exact_under_all_formulas(delta):
    p = pu_points(100, delta)
    vs = [180.0 - v for v in _knee_variants(p["shoulder"], p["hip"], p["ankle"])]
    assert vs == [abs(delta)] * len(vs)


def test_helper_precomputed_tables_match_fresh_derivation():
    """The hard-coded coordinates in pushup_geometry_data.py are what the searches find."""
    assert _derive_arm(100.0) == arm(100.0)
    assert _derive_arm(90.0) == arm(90.0)
    S = arm(100.0)[0]
    assert _derive_dev(S, 15.0) == dev_pts(100.0, 15.0)
    assert _derive_dev(S, -20.0) == dev_pts(100.0, -20.0)
    assert _derive_torso_hip(S, 50.0, "hi") == hip_for_torso(100.0, 50.0, "hi")


def test_helper_every_table_entry_matches_independent_reference():
    """Every ARM / DEV / TORSO entry is checked against the reference formulas (a 20 px
    perturbation of any entry must be detected)."""
    for theta, (s, e, w) in GEO.ARM.items():
        assert ref_knee_angle(s, e, w) == pytest.approx(theta, abs=1e-9), theta
        vs = _knee_variants(s, e, w)
        assert all(v == pytest.approx(theta, abs=1e-9) for v in vs), theta
        if theta in (90.0, 105.0):
            assert vs == [theta] * len(vs), theta
        if theta == 120.0:
            assert min(vs) >= 120.0, theta
    for (theta, delta), (h, a) in GEO.DEV.items():
        s = GEO.ARM[theta][0]
        assert ref_hip_dev(s, h, a) == pytest.approx(delta, abs=1e-9), (theta, delta)
        vs = [180.0 - v for v in _knee_variants(s, h, a)]
        assert all(v == pytest.approx(abs(delta), abs=1e-9) for v in vs), (theta, delta)
        if abs(delta) == 15.0:
            assert vs == [15.0] * len(vs), (theta, delta)
        if abs(delta) == 15.1:
            assert min(vs) > 15.0, (theta, delta)
        assert pu_points(theta, delta)["hip"] == h
    for (theta, phi, bias), hip in GEO.TORSO.items():
        s = GEO.ARM[theta][0]
        assert ref_torso(s, hip) == pytest.approx(phi, abs=1e-9), (theta, phi, bias)
        vs = _torso_variants(s, hip)
        assert all(v == pytest.approx(phi, abs=1e-9) for v in vs), (theta, phi, bias)
        if bias == "hi":
            assert min(vs) >= phi
        if bias == "lo":
            assert max(vs) < phi


def test_helper_ankle_is_the_hip_deviation_point_and_knee_is_present():
    p = pu_points(100, 20)
    assert p["ankle"] != p["knee"] and p["ankle"] != p["hip"]
    assert set(p) == {"shoulder", "elbow", "wrist", "hip", "knee", "ankle"}


def test_helper_torso_gate_poses():
    ok = pu_points(100, torso=50.0, bias="hi")
    assert min(_torso_variants(ok["shoulder"], ok["hip"])) >= 50.0
    assert ref_torso(ok["shoulder"], ok["hip"]) == pytest.approx(50.0, abs=1e-9)
    bad = pu_points(100, torso=49.9, bias="lo")
    assert max(_torso_variants(bad["shoulder"], bad["hip"])) < 50.0
    assert ref_torso(bad["shoulder"], bad["hip"]) == pytest.approx(49.9, abs=1e-9)


# ----------------------------------------------------------------------------
# AC-1 geometry examples (+ contract)
# ----------------------------------------------------------------------------
def test_pu_ac01_elbow_angle_examples():
    assert elbow_angle((500, 500), (500, 700), (500, 900)) == pytest.approx(180.0, abs=1e-6)
    assert elbow_angle((350, 700), (500, 700), (500, 900)) == pytest.approx(90.0, abs=1e-6)


def test_pu_ac01_hip_deviation_examples():
    assert hip_deviation((100, 500), (300, 500), (500, 500)) == 0.0
    assert hip_deviation((100, 500), (300, 520), (500, 500)) == pytest.approx(11.4212, abs=1e-3)
    assert hip_deviation((100, 500), (300, 480), (500, 500)) == pytest.approx(-11.4212, abs=1e-3)


def test_pu_contract_geometry_types_and_general_formulas():
    assert isinstance(elbow_angle((500, 500), (500, 700), (500, 900)), float)
    assert isinstance(hip_deviation((100, 500), (300, 520), (500, 500)), float)
    assert elbow_angle((500, 900), (500, 700), (500, 900)) == pytest.approx(0.0, abs=1e-6)
    for s, e, w in [((420, 650), (510, 710), (480, 930)), ((600, 640), (505, 705), (470, 890))]:
        assert elbow_angle(s, e, w) == pytest.approx(ref_knee_angle(s, e, w), abs=1e-6)
    rnd = random.Random(2)
    for _ in range(50):
        s = (rnd.uniform(0, 100), rnd.uniform(400, 600))
        h = (rnd.uniform(250, 350), rnd.uniform(380, 620))
        k = (rnd.uniform(500, 700), rnd.uniform(400, 600))
        assert hip_deviation(s, h, k) == pytest.approx(ref_hip_dev(s, h, k), abs=1e-6)
        assert hip_deviation(k, h, s) == pytest.approx(ref_hip_dev(k, h, s), abs=1e-6)


def test_pu_contract_hip_deviation_sign_independent_of_direction():
    # body facing left: shoulder on the right, knee on the left; sag is still hip.y > line
    assert hip_deviation((500, 500), (300, 520), (100, 500)) == pytest.approx(11.4212, abs=1e-3)
    assert hip_deviation((500, 500), (300, 480), (100, 500)) == pytest.approx(-11.4212, abs=1e-3)
    # tilted body line: hip below the shoulder-knee line (y down) is a sag
    assert hip_deviation((100, 400), (300, 520), (500, 600)) > 0
    assert hip_deviation((100, 400), (300, 480), (500, 600)) < 0
    # hip exactly on a tilted line
    assert hip_deviation((100, 400), (300, 500), (500, 600)) == pytest.approx(0.0, abs=1e-9)


# ----------------------------------------------------------------------------
# Constants / config
# ----------------------------------------------------------------------------
def test_pu_contract_constants():
    assert PUSHUP_CUE_TEXT == {"go_lower": "lower", "push_up": "up", "hips_up": "hips up", "hips_down": "hips down"}
    assert PUSHUP_PRIORITY == {"hips_up": 3, "hips_down": 3, "push_up": 2, "go_lower": 1}


def test_pu_contract_config_defaults_frozen_keyword_only():
    cfg = PushupConfig()
    assert (cfg.bottom_elbow_angle, cfg.descent_elbow_angle, cfg.lockout_elbow_angle) == (90.0, 105.0, 120.0)
    assert cfg.plank_min_deg == 50.0
    assert cfg.smoothing_frames == 3
    assert cfg.go_lower_repeat_s == 1.5
    assert cfg.hip_limit_deg == 15.0
    assert cfg.hip_hold_s == 0.2
    assert cfg.hip_cooldown_s == 3.0
    assert cfg.idle_timeout_s == 5.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.plank_min_deg = 40.0
    with pytest.raises(TypeError):
        PushupConfig(90.0)


def test_pu_contract_coach_attributes_and_properties():
    from fitness_coach.events import REP_CUE_TEXT

    c = PushupCoach()
    assert c.name == "pushup"
    assert c.cue_text == {**PUSHUP_CUE_TEXT, **REP_CUE_TEXT}
    assert c.cue_priority == {**PUSHUP_PRIORITY, **{k: 5 for k in REP_CUE_TEXT}}
    assert c.phase == "idle" and c.reps == 0
    with pytest.raises(AttributeError):
        c.phase = "down"
    with pytest.raises(AttributeError):
        c.reps = 3
    assert isinstance(c.update(None, 0.0), list)


def test_pu_contract_none_config_equals_default():
    seq = [(PU(100), 0.5), (PU(85), 1.0), (PU(TOP), 1.5), (PU(TOP), 2.0), (PU(TOP), 2.5)]
    a, b = PushupCoach(None), PushupCoach(PushupConfig())
    assert [a.update(p, t) for p, t in seq] == [b.update(p, t) for p, t in seq]


# ----------------------------------------------------------------------------
# AC-2 .. AC-6: basic rep flow
# ----------------------------------------------------------------------------
def test_pu_ac02_one_good_rep():
    c = coach()
    assert c.update(PU(TOP), 0.0) == []
    assert c.phase == "idle"
    assert c.update(PU(100), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    assert c.update(PU(85), 1.0) == [Cue(1.0, "push_up")]
    assert c.update(PU(110), 1.3) == []
    ev = c.update(PU(125), 1.6)
    assert len(ev) == 2
    assert ev[0] == Cue(1.6, "rep_1")
    assert_rep(ev[1], 1.6, 1, 85, 0, 1.1)
    assert c.reps == 1
    assert c.phase == "top"


def test_pu_ac03_three_reps():
    c = coach()
    for i in range(3):
        t0 = 0.5 + 3.0 * i
        e = do_rep(c, t0)
        if i == 0:
            assert e[0] == [SetStarted(t0), Cue(t0, "go_lower")]
        else:
            assert e[0] == [Cue(t0, "go_lower")]
        assert e[1] == [Cue(t0 + 0.5, "push_up")]
        assert e[2] == []
        assert len(e[3]) == 2
        assert e[3][0] == Cue(t0 + 1.1, f"rep_{i + 1}")
        assert_rep(e[3][1], t0 + 1.1, i + 1, 85, 0, 1.1)
        assert c.reps == i + 1
        assert c.phase == "top"


def test_pu_ac04_go_lower_repeats():
    c = coach()
    start_down(c, 1.0)
    got = []
    for t in times(1.1, 4.4, 0.1):
        ev = c.update(PU(100), t)
        assert all(isinstance(e, Cue) for e in ev)
        got += [(e.t, e.kind) for e in ev]
    assert got == [(2.5, "go_lower"), (4.0, "go_lower")]
    assert c.phase == "down"


def test_pu_ac04_no_go_lower_after_depth():
    c = coach()
    to_up(c, 1.0, 1.5)
    for t in times(2.0, 7.0, 0.5):
        assert c.update(PU(85), t) == []
    assert c.phase == "up"


def test_pu_ac05_half_rep():
    c = coach()
    start_down(c, 1.0)
    assert c.update(PU(125), 1.3) == []
    assert c.reps == 0
    assert c.phase == "top"
    # next descent: single go_lower, no SetStarted
    assert c.update(PU(100), 2.0) == [Cue(2.0, "go_lower")]
    assert c.phase == "down"
    assert c.reps == 0


def _after_rep_at_2():
    c = coach()
    c.update(PU(100), 0.5)
    c.update(PU(85), 1.0)
    ev = c.update(PU(TOP), 2.0)
    assert kinds(ev) == ["rep_1"] and len(ev) == 2
    assert ev[1].t == 2.0
    return c


def test_pu_ac06_set_ends():
    c = _after_rep_at_2()
    for t in times(2.5, 6.5, 0.5) + [6.99]:
        pose = PU(TOP) if t != 4.5 else None
        assert c.update(pose, t) == []
        assert c.phase == "top"
    assert c.update(PU(TOP), 7.0) == [SetEnded(7.0, 1)]
    assert c.phase == "idle"
    assert c.reps == 1
    # new set: reps resets at SetStarted
    assert c.update(PU(100), 8.0) == [SetStarted(8.0), Cue(8.0, "go_lower")]
    assert c.reps == 0


def test_pu_ac06_idle_timeout_on_skipped_frames():
    c = _after_rep_at_2()
    assert c.update(None, 6.99) == []
    assert c.update(None, 7.0) == [SetEnded(7.0, 1)]
    assert c.phase == "idle"
    c2 = _after_rep_at_2()
    assert c2.update(NOVIS(), 6.99) == []
    assert c2.update(GATED(), 7.0) == [SetEnded(7.0, 1)]


# ----------------------------------------------------------------------------
# AC-7 .. AC-11 hip cues
# ----------------------------------------------------------------------------
def _hip_run(delta, start=1.0, step=0.05, stop=1.4, theta=100, down_at=0.5):
    c = coach()
    start_down(c, down_at)
    for t in times(down_at + 0.05, start - step, step):
        assert c.update(PU(theta), t) == []
    out = []
    for t in times(start, stop, step):
        out.append((t, c.update(PU(theta, delta), t)))
    return c, out


@pytest.mark.parametrize("delta,kind", [(20, "hips_up"), (-20, "hips_down")])
def test_pu_ac07_ac08_hip_cue_timing(delta, kind):
    c, out = _hip_run(delta, stop=1.3)
    got = [(t, ev) for t, ev in out if ev]
    assert got == [(1.2, [Cue(1.2, kind)])]
    # explicitly: nothing at 1.15
    assert dict(out)[1.15] == []


def test_pu_ac07_hips_up_also_in_up_phase():
    c = coach()
    to_up(c, 0.5, 1.0)
    assert c.update(PU(85, 20), 1.1) == []
    assert c.update(PU(85, 20), 1.2) == []
    assert c.update(PU(85, 20), 1.3) == [Cue(1.3, "hips_up")]


def test_pu_ac09_shared_hip_cooldown():
    c = coach()
    start_down(c, 0.5)
    got = []
    for t in times(0.55, 0.95, 0.05):
        assert c.update(PU(100), t) == []
    for t in times(1.0, 1.2, 0.05):
        got += [(e.t, e.kind) for e in c.update(PU(100, 20), t)]
    assert got == [(1.2, "hips_up")]
    got = []
    for t in times(1.25, 4.2, 0.05):
        got += [(e.t, e.kind) for e in cues(c.update(PU(100, -20), t))]
    # go_lower repeats (from t=0.5) at 2.0 and 3.5; the shared cooldown holds hips_down until 4.2
    assert got == [(2.0, "go_lower"), (3.5, "go_lower"), (4.2, "hips_down")]


def test_pu_ac09_cooldown_applies_in_both_directions():
    c = coach()
    start_down(c, 0.5)
    c.update(PU(100, -20), 1.0)
    assert c.update(PU(100, -20), 1.2) == [Cue(1.2, "hips_down")]
    got = []
    for t in times(1.25, 4.2, 0.05):
        got += [(e.t, e.kind) for e in cues(c.update(PU(100, 20), t))]
    assert got == [(2.0, "go_lower"), (3.5, "go_lower"), (4.2, "hips_up")]


def test_pu_ac10_no_hip_cues_in_idle_or_top():
    c = coach()
    for t in times(0.0, 2.0, 0.1):
        assert c.update(PU(TOP, 30), t) == []
        assert c.update(PU(TOP, -30), t) == []
    assert c.phase == "idle"
    half_rep_to_top(c, 3.0)
    for t in times(3.2, 7.0, 0.1):
        assert c.update(PU(TOP, 30), t) == []
    assert c.phase == "top"
    assert c.update(PU(TOP, -30), 7.5) == []


def test_pu_ac11_hips_up_beats_push_up():
    c = coach()
    start_down(c, 0.5)
    for t in times(0.55, 0.95, 0.05):
        c.update(PU(100), t)
    for t in times(1.0, 1.15, 0.05):
        assert c.update(PU(100, 20), t) == []
    assert c.update(PU(85, 20), 1.2) == [Cue(1.2, "hips_up")]
    assert c.phase == "up"
    # push_up is never said later in this rep
    for t in times(1.25, 2.5, 0.05):
        ev = c.update(PU(85), t)
        assert ev == []
    ev = c.update(PU(TOP), 2.6)
    assert kinds(ev) == ["rep_1"]
    assert len(ev) == 2 and isinstance(ev[1], PushupRepCompleted)


def test_pu_ac11_hips_down_beats_go_lower_and_resets_timer():
    c = coach()
    start_down(c, 0.5)  # go_lower due again at 2.0
    for t in times(0.6, 1.75, 0.05):
        assert c.update(PU(100), t) == []
    assert c.update(PU(100, -20), 1.8) == []
    for t in times(1.85, 1.95, 0.05):
        assert c.update(PU(100, -20), t) == []
    assert c.update(PU(100, -20), 2.0) == [Cue(2.0, "hips_down")]
    # go-lower timer was reset at 2.0 -> next go_lower at 3.5 (hips cooldown holds until 5.0)
    got = []
    for t in times(2.05, 3.6, 0.05):
        got += [(e.t, e.kind) for e in c.update(PU(100, -20), t)]
    assert got == [(3.5, "go_lower")]


# ----------------------------------------------------------------------------
# AC-12, AC-13 gate and side selection
# ----------------------------------------------------------------------------
def test_pu_ac12_plank_gate_from_idle():
    c = coach()
    assert c.update(GATED(60), 0.5) == []
    assert c.phase == "idle"
    assert c.update(GATED(60), 5.0) == []
    assert c.phase == "idle"


def test_pu_ac12_gated_frames_skipped_inside_rep():
    c = coach()
    start_down(c, 1.0)
    # go_lower due at 2.5: gated frames neither fire it nor change the phase
    assert c.update(GATED(60), 2.5) == []
    assert c.update(GATED(60), 2.6) == []
    assert c.phase == "down"
    assert c.update(PU(100), 2.7) == [Cue(2.7, "go_lower")]
    # gated frame at depth does not trigger push_up
    assert c.update(GATED(60), 2.8) == []
    assert c.phase == "down"
    assert c.update(PU(85), 2.9) == [Cue(2.9, "push_up")]


def test_pu_ac13_side_selection():
    top = pu_points(TOP)
    low = pu_points(100)
    c = coach()
    assert c.update(make_pose(top, low, lconf=0.9, rconf=0.6, rvisible=True), 0.5) == []
    assert c.phase == "idle"
    c = coach()
    ev = c.update(make_pose(top, low, lconf=0.6, rconf=0.9, rvisible=True), 0.5)
    assert ev == [SetStarted(0.5), Cue(0.5, "go_lower")]


def test_pu_ac13_tie_goes_left_and_unusable_side_ignored():
    top = pu_points(TOP)
    low = pu_points(100)
    c = coach()
    assert c.update(make_pose(top, low, lconf=0.8, rconf=0.8, rvisible=True), 0.5) == []
    c = coach()
    assert c.update(make_pose(low, top, lconf=0.8, rconf=0.8, rvisible=True), 0.5) == [
        SetStarted(0.5), Cue(0.5, "go_lower")]
    # right has higher confidence but its wrist is not visible -> left used
    c = coach()
    p = make_pose(low, top, lconf=0.6, rconf=0.99, rvisible=True, hidden=("right_wrist",))
    assert c.update(p, 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    # only the right side usable
    c = coach()
    p = make_pose(top, low, lconf=0.9, rconf=0.9, rvisible=True, hidden=("left_knee",))
    assert c.update(p, 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]


# ----------------------------------------------------------------------------
# AC-14, AC-15 smoothing
# ----------------------------------------------------------------------------
def _smoothed_up(c, tail):
    """Reach `up` with a window of 100,100,100, then feed `tail` (theta list) every 0.1 s from 1.1."""
    seq = [85, 85, 85, 100, 100, 100]
    out = []
    for i, th in enumerate(seq):
        out.append(c.update(PU(th), round(0.5 + 0.1 * i, 9)))
    assert out[0] == [SetStarted(0.5), Cue(0.5, "go_lower")]
    assert out[1] == [Cue(0.6, "push_up")]
    assert c.phase == "up"
    res = []
    for i, th in enumerate(tail):
        res.append(c.update(PU(th), round(1.1 + 0.1 * i, 9)))
    return res


def test_pu_ac14_spike_is_removed():
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    res = _smoothed_up(c, [170, 100])
    assert res == [[], []]
    assert c.reps == 0
    assert c.phase == "up"


def test_pu_ac14_spike_counts_without_smoothing():
    c = PushupCoach(PushupConfig(smoothing_frames=1))
    res = _smoothed_up(c, [170, 100])
    assert kinds(res[0]) == ["rep_1"]
    assert isinstance(res[0][1], PushupRepCompleted)
    assert res[1] == [Cue(1.2, "go_lower")]  # the 100 frame after the rep starts a new descent


def test_pu_ac14_sustained_two_frames_completes_on_second():
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    res = _smoothed_up(c, [125, 125])
    assert res[0] == []
    assert len(res[1]) == 2
    assert res[1][0] == Cue(1.2, "rep_1")
    assert isinstance(res[1][1], PushupRepCompleted)
    assert c.reps == 1 and c.phase == "top"


def test_pu_ac14_window_is_last_n_not_cumulative():
    # window 3: 100,100,100 then 170,170 -> median of (100,170,170)=170 rep on second 170
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    res = _smoothed_up(c, [170, 170])
    assert res[0] == []
    assert kinds(res[1]) == ["rep_1"]


def test_pu_ac15_first_frame_raw_and_two_frame_median():
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    # first frame ever: window of 1 -> raw value 100 starts the set
    assert c.update(PU(100), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    # (100, 120) -> median 110: below lockout 120 -> still down
    assert c.update(PU(120), 0.6) == []
    assert c.phase == "down"
    # (100, 120, 120) -> 120 -> lockout without depth -> top
    assert c.update(PU(120), 0.7) == []
    assert c.phase == "top"


def test_pu_ac15_even_count_median_is_mean_of_middle_two():
    # (100, 85) -> 92.5 is not <= 90, so no push_up (a raw 85 would give one)
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    assert c.update(PU(100), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    assert c.update(PU(85), 0.6) == []
    assert c.phase == "down"
    # (100, 85, 85) -> 85 -> push_up
    assert c.update(PU(85), 0.7) == [Cue(0.7, "push_up")]


def test_pu_ac15_skipped_frames_do_not_enter_window():
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    assert c.update(PU(100), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    assert c.update(PU(100), 0.6) == []
    for t, p in [(0.7, GATED(170)), (0.8, None), (0.9, NOVIS()), (1.0, GATED(170))]:
        assert c.update(p, t) == []
    assert c.phase == "down"
    # window is still (100, 100): adding 120 -> median 100 -> still down.
    assert c.update(PU(120), 1.1) == []
    assert c.phase == "down"
    # if the skipped frames (170) had entered the window the phase would have become top
    assert c.update(PU(120), 1.2) == []
    assert c.phase == "top"  # (100, 120, 120) -> 120


def test_pu_ac15_delta_window_only_gets_frames_with_delta():
    """Kills a shared theta/delta window: frames with the ankle hidden are skipped entirely
    and must not push slots into the delta window."""
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    assert c.update(PU(100, 0), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    for t in (0.6, 0.7, 0.8):
        assert c.update(PU(100, 0), t) == []
    for i in range(7):
        assert c.update(PU(100, 40, hidden=("left_ankle",)), round(0.9 + 0.1 * i, 1)) == []
    # delta window: (0, 0, 20) -> median 0
    assert c.update(PU(100, 20), 1.6) == []
    # (0, 20, 20) -> 20 -> run starts at 1.7
    assert c.update(PU(100, 20), 1.7) == []
    assert c.update(PU(100, 20), 1.8) == []
    assert c.update(PU(100, 20), 1.9) == [Cue(1.9, "hips_up")]


def test_pu_ac15_metrics_use_smoothed_values():
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    seq = [(0.5, 100, 0), (0.6, 100, 0), (0.7, 60, 0), (0.8, 100, 20), (0.9, 80, 0),
           (1.0, 80, 0), (1.1, 170, 0), (1.2, 170, 0)]
    evs = [c.update(PU(th, d), t) for t, th, d in seq]
    # medians: 100,100,100,100,80(depth),80,80,170
    assert evs[0] == [SetStarted(0.5), Cue(0.5, "go_lower")]
    assert evs[1:4] == [[], [], []]
    assert evs[4] == [Cue(0.9, "push_up")]
    assert evs[5] == [] and evs[6] == []
    assert len(evs[7]) == 2 and evs[7][0] == Cue(1.2, "rep_1")
    # raw minimum would be 60 and raw max |delta| 20; smoothed are 80 and 0
    assert_rep(evs[7][1], 1.2, 1, 80, 0, 0.7)


def test_pu_ac15_window_never_cleared_across_reps_and_idle():
    # the window keeps the last frames across a set boundary
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    c.update(PU(100), 0.5)
    c.update(PU(100), 0.6)
    c.update(PU(100), 0.7)
    c.update(PU(125), 0.8)  # (100,100,125) = 100
    assert c.phase == "down"
    c.update(PU(125), 0.9)  # (100,125,125) = 125 -> top
    assert c.phase == "top"
    assert c.update(None, 6.0) == [SetEnded(6.0, 0)]
    # window is (100,125,125). new frame 100 -> (125,125,100)=125: NOT a descent
    assert c.update(PU(100), 6.1) == []
    assert c.phase == "idle"
    # (125,100,100) = 100 -> descent
    assert c.update(PU(100), 6.2) == [SetStarted(6.2), Cue(6.2, "go_lower")]


# ----------------------------------------------------------------------------
# AC-17 / AC-38 rep 30/31 (pushup)
# ----------------------------------------------------------------------------
def _quick_rep(c, i):
    t0 = 0.5 + 1.0 * i
    c.update(PU(100), t0)
    c.update(PU(85), t0 + 0.3)
    return c.update(PU(TOP), t0 + 0.6)


def test_pu_ac17_ac38_rep_30_and_31():
    c = coach()
    for i in range(29):
        ev = _quick_rep(c, i)
        assert ev[0] == Cue(0.5 + i + 0.6, f"rep_{i + 1}")
    ev = _quick_rep(c, 29)
    assert len(ev) == 2
    assert ev[0].kind == "rep_30" and ev[0].text == "thirty"
    assert isinstance(ev[1], PushupRepCompleted) and ev[1].rep == 30
    ev = _quick_rep(c, 30)
    assert len(ev) == 1
    assert isinstance(ev[0], PushupRepCompleted) and ev[0].rep == 31
    assert c.reps == 31
    ev = _quick_rep(c, 31)
    assert len(ev) == 1 and ev[0].rep == 32 and c.reps == 32


# ----------------------------------------------------------------------------
# AC-24 fixture
# ----------------------------------------------------------------------------
def test_pu_ac24_fixture_clip(pushup):
    path = fixture_path("pushup_side.mov")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps or fps <= 0:
        fps = 30
    c = PushupCoach()
    events = []
    for i, pose in enumerate(pushup["poses"]):
        events += c.update(pose, i / fps)
    assert sum(isinstance(e, SetStarted) for e in events) == 1
    reps = [e for e in events if isinstance(e, PushupRepCompleted)]
    assert 4 <= len(reps) <= 7
    assert all(r.min_elbow_angle <= 90 for r in reps)
    for r in reps:
        assert Cue(r.t, f"rep_{r.rep}") in events
        # accompanied in the same call: the cue immediately precedes its rep event
        i = events.index(r)
        assert events[i - 1] == Cue(r.t, f"rep_{r.rep}")
    assert [r.rep for r in reps] == list(range(1, len(reps) + 1))


# ----------------------------------------------------------------------------
# AC-25 .. AC-27, input errors
# ----------------------------------------------------------------------------
def test_pu_ac25_type_errors_and_state_unchanged():
    c = coach()
    with pytest.raises(TypeError):
        c.update("pose", 0.0)
    with pytest.raises(TypeError):
        c.update(PU(TOP), "1")
    with pytest.raises(TypeError):
        c.update(None, True)
    with pytest.raises(TypeError):
        c.update(None, False)
    assert c.phase == "idle" and c.reps == 0


@pytest.mark.parametrize("bad_pose", [1, 1.0, object(), {}, [], b"x"])
def test_pu_ac25_bad_pose_types(bad_pose):
    with pytest.raises(TypeError):
        coach().update(bad_pose, 0.0)


@pytest.mark.parametrize("bad_t", [None, "1", [1.0], (1.0,)])
def test_pu_ac25_bad_t_types(bad_t):
    with pytest.raises(TypeError):
        coach().update(None, bad_t)


@pytest.mark.parametrize("bad_t", [float("nan"), float("inf"), float("-inf")])
def test_pu_ac25_nonfinite_t(bad_t):
    c = coach()
    with pytest.raises(ValueError):
        c.update(None, bad_t)


def test_pu_ac25_decreasing_t_and_state_unchanged():
    c = coach()
    start_down(c, 1.0)
    assert c.update(PU(85), 2.0) == [Cue(2.0, "push_up")]
    with pytest.raises(ValueError):
        c.update(PU(TOP), 1.999)
    assert c.phase == "up" and c.reps == 0
    # a raising call changed nothing: an identical coach fed the same valid calls behaves the same
    ref = coach()
    start_down(ref, 1.0)
    ref.update(PU(85), 2.0)
    assert c.update(PU(TOP), 2.5) == ref.update(PU(TOP), 2.5)
    assert c.reps == 1


def test_pu_ac25_raising_call_changes_no_state_for_timers():
    c = coach()
    start_down(c, 1.0)
    for bad in (("x", 1.2), (None, float("nan")), (None, 0.5), (None, True)):
        with pytest.raises((TypeError, ValueError)):
            c.update(*bad)
    assert c.update(PU(100), 2.49) == []
    assert c.update(PU(100), 2.5) == [Cue(2.5, "go_lower")]


def test_pu_contract_int_t_and_equal_t_allowed():
    c = coach()
    assert c.update(None, 1) == []
    assert c.update(None, 1) == []
    assert c.update(None, 2) == []
    assert c.update(PU(100), 2) == [SetStarted(2, ), Cue(2, "go_lower")]
    assert c.update(PU(85), 2) == [Cue(2, "push_up")]


def test_pu_ac26_invalid_configs():
    bad = [
        dict(bottom_elbow_angle=105),
        dict(bottom_elbow_angle=110),
        dict(descent_elbow_angle=120),
        dict(descent_elbow_angle=90),
        dict(lockout_elbow_angle=180.1),
        dict(lockout_elbow_angle=105),
        dict(bottom_elbow_angle=0),
        dict(bottom_elbow_angle=-5),
        dict(plank_min_deg=0),
        dict(plank_min_deg=90),
        dict(hip_limit_deg=0),
        dict(hip_limit_deg=90),
        dict(hip_hold_s=0),
        dict(hip_hold_s=-1),
        dict(hip_cooldown_s=0),
        dict(idle_timeout_s=0),
        dict(go_lower_repeat_s=0),
        dict(go_lower_repeat_s=float("nan")),
        dict(go_lower_repeat_s=float("inf")),
        dict(hip_hold_s=float("inf")),
        dict(smoothing_frames=0),
        dict(smoothing_frames=10),
        dict(smoothing_frames=-1),
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            PushupCoach(PushupConfig(**kw))


def test_pu_ac26_type_errors_for_smoothing_frames():
    for v in (2.0, True, False, "3", None):
        with pytest.raises(TypeError):
            PushupCoach(PushupConfig(smoothing_frames=v))


def test_pu_ac26_valid_edge_configs_accepted():
    for kw in (dict(smoothing_frames=1), dict(smoothing_frames=9), dict(lockout_elbow_angle=180.0),
               dict(plank_min_deg=89.9), dict(plank_min_deg=0.1), dict(hip_limit_deg=89.9),
               dict(bottom_elbow_angle=104.9), dict(descent_elbow_angle=119.9),
               dict(bottom_elbow_angle=0.1)):
        PushupCoach(PushupConfig(**kw))


def test_pu_ac27_coincident_points():
    p, q, r = (500, 500), (500, 700), (500, 900)
    with pytest.raises(ValueError):
        elbow_angle(q, q, r)
    with pytest.raises(ValueError):
        elbow_angle(p, q, q)
    with pytest.raises(ValueError):
        hip_deviation(p, p, r)
    with pytest.raises(ValueError):
        hip_deviation(p, r, r)
    with pytest.raises(ValueError):
        hip_deviation(p, q, p)


# ----------------------------------------------------------------------------
# AC-29 demo
# ----------------------------------------------------------------------------
def _demo(*args):
    return subprocess.run([sys.executable, "-m", "fitness_coach.pushup_demo", *args],
                          capture_output=True, text=True, cwd=ROOT, timeout=180)


def test_pu_ac29_demo_missing_source():
    r = _demo("--source", "/nonexistent.mov")
    assert r.returncode == 1
    assert "cannot open" in r.stderr


# ----------------------------------------------------------------------------
# AC-30 .. AC-37 edge cases
# ----------------------------------------------------------------------------
def test_pu_ac30_depth_boundary():
    c = coach()
    start_down(c, 1.0)
    assert c.update(PU(90.1), 1.1) == []
    assert c.phase == "down"
    assert c.update(PU(90.0), 1.2) == [Cue(1.2, "push_up")]
    assert c.phase == "up"


def test_pu_ac31_lockout_boundary():
    c = coach()
    to_up(c, 1.0, 1.5)
    assert c.update(PU(119.9), 1.8) == []
    assert c.phase == "up" and c.reps == 0
    ev = c.update(PU(120.0), 1.9)
    assert len(ev) == 2
    assert ev[0] == Cue(1.9, "rep_1")
    assert_rep(ev[1], 1.9, 1, 85, 0, 0.9)
    assert c.phase == "top" and c.reps == 1


def test_pu_ac31_lockout_from_down_is_half_rep():
    c = coach()
    start_down(c, 1.0)
    assert c.update(PU(119.9), 1.1) == []
    assert c.phase == "down"
    assert c.update(PU(120.0), 1.2) == []
    assert c.phase == "top" and c.reps == 0


def test_pu_ac32_descent_boundary_from_top():
    c = coach()
    half_rep_to_top(c, 1.0)
    assert c.update(PU(105.0), 1.5) == []
    assert c.phase == "top"
    assert c.update(PU(104.9), 1.6) == [Cue(1.6, "go_lower")]
    assert c.phase == "down"


def test_pu_ac32_descent_boundary_from_idle():
    c = coach()
    assert c.update(PU(105.0), 0.5) == []
    assert c.phase == "idle"
    assert c.update(PU(104.9), 1.0) == [SetStarted(1.0), Cue(1.0, "go_lower")]


def test_pu_ac33_plank_gate_boundary():
    c = coach()
    assert c.update(PU(100, torso=49.9, bias="lo"), 0.5) == []
    assert c.phase == "idle"
    c = coach()
    assert c.update(PU(100, torso=50.0, bias="hi"), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]


def test_pu_ac33_plank_min_deg_configurable():
    c = coach(plank_min_deg=70.0)
    assert c.update(PU(100, torso=60.0), 0.5) == []
    c = coach(plank_min_deg=40.0)
    assert c.update(PU(100, torso=45.0), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]


@pytest.mark.parametrize("sign,kind", [(1, "hips_up"), (-1, "hips_down")])
def test_pu_ac34_hip_limit_boundary(sign, kind):
    c = coach()
    start_down(c, 0.5)
    for t in times(0.6, 1.6, 0.1):
        assert c.update(PU(100, sign * 15.0), t) == [], t
    c = coach()
    start_down(c, 0.5)
    got = []
    for t in times(0.6, 1.6, 0.1):
        got += [(e.t, e.kind) for e in c.update(PU(100, sign * 15.1), t)]
    assert got == [(0.8, kind)]


def test_pu_ac34_hip_limit_configurable():
    c = coach(hip_limit_deg=25.0)
    start_down(c, 0.5)
    for t in times(0.6, 1.6, 0.1):
        assert c.update(PU(100, 20), t) == []


def test_pu_ac34_hip_hold_boundary():
    c = coach()
    start_down(c, 0.5)
    assert c.update(PU(100, 20), 1.0) == []
    assert c.update(PU(100, 20), 1.19) == []
    assert c.update(PU(100, 20), 1.2) == [Cue(1.2, "hips_up")]


def test_pu_ac35_hip_runs_reset():
    c = coach()
    start_down(c, 0.5)
    assert c.update(PU(100, 20), 1.0) == []
    assert c.update(PU(100, 20), 1.1) == []
    assert c.update(PU(100, 0), 1.15) == []
    assert c.update(PU(100, 20), 1.2) == []
    assert c.update(PU(100, 20), 1.35) == []
    assert c.update(PU(100, 20), 1.4) == [Cue(1.4, "hips_up")]


def test_pu_ac35_switching_sides_restarts_timing():
    c = coach()
    start_down(c, 0.5)
    assert c.update(PU(100, 20), 1.0) == []
    assert c.update(PU(100, -20), 1.1) == []
    assert c.update(PU(100, -20), 1.2) == []  # sag run (1.0) would be due, pike run only 0.1 old
    assert c.update(PU(100, -20), 1.3) == [Cue(1.3, "hips_down")]


def test_pu_ac35_run_resets_when_phase_leaves_down_up():
    c = coach()
    start_down(c, 0.5)
    assert c.update(PU(100, 20), 1.0) == []
    assert c.update(PU(125, 20), 1.1) == []  # T6 -> top, run must reset
    assert c.phase == "top"
    assert c.update(PU(100, 20), 1.15) == [Cue(1.15, "go_lower")]  # new descent
    assert c.update(PU(100, 20), 1.25) == []
    assert c.update(PU(100, 20), 1.35) == [Cue(1.35, "hips_up")]


def test_pu_ac36_skipped_frame_does_not_break_hip_run():
    c = coach()
    start_down(c, 0.5)
    assert c.update(PU(100, 20), 1.0) == []
    assert c.update(NOVIS(), 1.1) == []
    assert c.update(PU(100, 20), 1.2) == [Cue(1.2, "hips_up")]


def test_pu_ac36_skipped_frames_neither_start_nor_reset_runs():
    c = coach()
    start_down(c, 0.5)
    assert c.update(NOVIS(), 1.0) == []  # skipped frame (delta 0 geometry) does not start anything
    assert c.update(PU(100, 20), 1.1) == []
    assert c.update(PU(100, 20), 1.2) == []
    assert c.update(PU(100, 20), 1.3) == [Cue(1.3, "hips_up")]
    c = coach()
    start_down(c, 0.5)
    assert c.update(PU(100, 20), 1.0) == []
    assert c.update(None, 1.05) == []
    assert c.update(GATED(), 1.1) == []
    assert c.update(PU(100, 20), 1.2) == [Cue(1.2, "hips_up")]


def _degenerate_poses():
    """Frames the coach must skip entirely (elbow_angle or torso_angle would raise)."""
    base = pu_points(100)
    out = []
    p = dict(base)
    p["wrist"] = p["elbow"]  # elbow_angle raises
    out.append(make_pose(p))
    p = dict(base)
    p["shoulder"] = p["elbow"]  # elbow_angle raises
    out.append(make_pose(p))
    p = dict(base)
    p["hip"] = p["shoulder"]  # torso_angle raises
    out.append(make_pose(p))
    return out


def _delta_unavailable_poses(theta=100, delta=0.0):
    """Frames where only delta is unavailable (hip_deviation raises): ankle = hip, ankle = shoulder."""
    base = pu_points(theta, delta)
    out = []
    p = dict(base)
    p["ankle"] = p["hip"]
    out.append(make_pose(p))
    p = dict(base)
    p["ankle"] = p["shoulder"]
    out.append(make_pose(p))
    return out


@pytest.mark.parametrize("idx", range(3))
def test_pu_ac37_degenerate_geometry_skipped_from_idle(idx):
    c = coach()
    assert c.update(_degenerate_poses()[idx], 0.5) == []
    assert c.phase == "idle"


@pytest.mark.parametrize("idx", range(3))
def test_pu_ac37_degenerate_geometry_skipped_inside_rep(idx):
    c = coach()
    start_down(c, 1.0)
    bad = _degenerate_poses()[idx]
    assert c.update(bad, 2.5) == []  # go_lower due but frame skipped
    assert c.update(bad, 2.6) == []
    assert c.phase == "down"
    assert c.update(PU(100), 2.7) == [Cue(2.7, "go_lower")]


def test_pu_ac37_degenerate_does_not_raise_after_valid_frames():
    c = coach()
    c.update(PU(TOP), 0.0)
    for i, p in enumerate(_degenerate_poses()):
        assert c.update(p, 0.1 + i) == []


@pytest.mark.parametrize("idx", range(2))
def test_pu_ac37_hip_equals_ankle_only_delta_unavailable_from_idle(idx):
    """ankle = hip (or = shoulder): delta unavailable only; the frame still drives theta."""
    c = coach()
    assert c.update(_delta_unavailable_poses()[idx], 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    assert c.phase == "down"


@pytest.mark.parametrize("idx", range(2))
def test_pu_ac37_delta_unavailable_frames_drive_transitions_and_timers(idx):
    c = coach()
    start_down(c, 1.0)
    assert c.update(_delta_unavailable_poses(100)[idx], 2.5) == [Cue(2.5, "go_lower")]  # timer still fires
    assert c.update(_delta_unavailable_poses(85)[idx], 2.6) == [Cue(2.6, "push_up")]
    assert c.update(_delta_unavailable_poses(TOP)[idx], 2.7)[0] == Cue(2.7, "rep_1")
    assert c.reps == 1 and c.phase == "top"


@pytest.mark.parametrize("idx", range(2))
def test_pu_ac37_delta_unavailable_neither_extends_nor_resets_hip_run(idx):
    c = coach()
    start_down(c, 0.5)
    assert c.update(PU(100, 20), 1.0) == []
    assert c.update(_delta_unavailable_poses(100)[idx], 1.1) == []
    assert c.update(PU(100, 20), 1.2) == [Cue(1.2, "hips_up")]
    # and it does not extend a run: a lone delta frame after unavailable frames is not "held"
    c = coach()
    start_down(c, 0.5)
    assert c.update(_delta_unavailable_poses(100)[idx], 1.0) == []
    assert c.update(PU(100, 20), 1.1) == []
    assert c.update(_delta_unavailable_poses(100)[idx], 1.2) == []
    assert c.update(PU(100, 20), 1.25) == []
    assert c.update(PU(100, 20), 1.3) == [Cue(1.3, "hips_up")]


def test_pu_ac37_delta_unavailable_adds_nothing_to_rep_metrics():
    c = coach()
    c.update(PU(100, 5), 1.0)
    c.update(_delta_unavailable_poses(85)[0], 1.5)
    ev = c.update(PU(TOP, 0), 2.5)
    assert_rep(ev[1], 2.5, 1, 85, 5, 1.5)


# ----------------------------------------------------------------------------
# AC-40 / AC-41 ankle (Revision 2)
# ----------------------------------------------------------------------------
NOANK = ("left_ankle",)


def test_pu_ac40_ankle_invisible_rep_counts_without_hip_data():
    c = coach()
    # geometry would be a huge sag (+30) but the ankle is not visible on any frame
    assert c.update(PU(TOP, 30, hidden=NOANK), 0.0) == []
    assert c.update(PU(100, 30, hidden=NOANK), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    assert c.update(PU(100, 30, hidden=NOANK), 1.0) == []
    assert c.update(PU(85, 30, hidden=NOANK), 1.2) == [Cue(1.2, "push_up")]
    assert c.update(PU(110, 30, hidden=NOANK), 1.5) == []
    assert c.update(PU(100, -30, hidden=NOANK), 1.7) == []
    ev = c.update(PU(125, 30, hidden=NOANK), 2.0)
    assert len(ev) == 2 and ev[0] == Cue(2.0, "rep_1")
    assert_rep(ev[1], 2.0, 1, 85, 0.0, 1.5)
    assert ev[1].max_abs_hip_deviation == 0.0
    assert c.reps == 1 and c.phase == "top"


def test_pu_ac40_ankle_invisible_never_emits_hip_cue():
    c = coach()
    start_down(c, 0.5)
    for sign in (30, -30):
        for t in times(0.6 + (0 if sign > 0 else 1.0), 1.5 + (0 if sign > 0 else 1.0), 0.1):
            ev = c.update(PU(100, sign, hidden=NOANK), round(t, 9))
            assert all(e.kind == "go_lower" for e in cues(ev))
    # visible ankle later still works (nothing broken by the invisible stretch)
    t0 = 2.7
    assert c.update(PU(100, 20), t0) == []
    assert c.update(PU(100, 20), t0 + 0.2) == [Cue(t0 + 0.2, "hips_up")]


def test_pu_ac40_ankle_invisible_frame_does_not_reset_hip_run():
    c = coach()
    start_down(c, 0.5)
    assert c.update(PU(100, 20), 1.0) == []
    assert c.update(PU(100, 0, hidden=NOANK), 1.1) == []  # delta 0 geometry, but unavailable: no reset
    assert c.update(PU(100, 20), 1.2) == [Cue(1.2, "hips_up")]


def test_pu_ac40_ankle_invisible_frame_does_not_start_or_extend_run():
    c = coach()
    start_down(c, 0.5)
    assert c.update(PU(100, 20, hidden=NOANK), 1.0) == []
    assert c.update(PU(100, 20), 1.1) == []
    assert c.update(PU(100, 20, hidden=NOANK), 1.2) == []
    assert c.update(PU(100, 20), 1.25) == []
    assert c.update(PU(100, 20), 1.3) == [Cue(1.3, "hips_up")]


def test_pu_ac40_ankle_invisible_frames_still_drive_theta_and_timers():
    c = coach()
    start_down(c, 1.0)
    assert c.update(PU(100, hidden=NOANK), 2.5) == [Cue(2.5, "go_lower")]
    assert c.update(PU(85, hidden=NOANK), 2.6) == [Cue(2.6, "push_up")]
    assert c.phase == "up"


def test_pu_ac40_hidden_ankle_frames_enter_theta_window_but_not_delta_window():
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    assert c.update(PU(100), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    assert c.update(PU(100), 0.6) == []
    # theta window (100,100,125)=100, then (100,125,125)=125 -> top: hidden-ankle frames count for theta
    assert c.update(PU(125, hidden=NOANK), 0.7) == []
    assert c.phase == "down"
    assert c.update(PU(125, hidden=NOANK), 0.8) == []
    assert c.phase == "top"
    # delta window: hidden-ankle frames with a huge sag never enter it, so a later single +20
    # frame is smoothed against the 0s that are really in the window
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    start_down(c, 0.5)
    for t in (0.6, 0.7, 0.8):
        assert c.update(PU(100, 0), t) == []
    for t in times(0.9, 1.5, 0.1):
        assert c.update(PU(100, 40, hidden=NOANK), t) == []
    assert c.update(PU(100, 20), 1.6) == []  # window (0,0,20) -> 0


def test_pu_ac40_max_hip_deviation_only_over_delta_available_frames():
    c = coach()
    c.update(PU(100, 5), 1.0)
    c.update(PU(95, 40, hidden=NOANK), 1.2)  # unavailable: must not count
    c.update(PU(80, -12), 1.5)
    ev = c.update(PU(TOP, 0), 2.0)
    assert_rep(ev[1], 2.0, 1, 80, 12, 1.0)


def test_pu_ac40_knee_must_still_be_visible_for_side_selection():
    c = coach()
    assert c.update(PU(100, hidden=("left_knee",)), 0.5) == []  # left side unusable, right not visible
    assert c.phase == "idle"


def _knee_off_line(theta, dy):
    """Shoulder-hip-ankle exactly straight (delta 0) but the knee 100 px off that line."""
    pts = pu_points(theta, 0)
    pts["knee"] = (pts["hip"][0] + 200.0, pts["hip"][1] + dy)
    return make_pose(pts), pts


@pytest.mark.parametrize("dy", [100.0, -100.0])
def test_pu_ac41_delta_uses_ankle_not_knee(dy):
    pose, pts = _knee_off_line(100, dy)
    assert ref_hip_dev(pts["shoulder"], pts["hip"], pts["ankle"]) == 0.0
    # a knee-based delta would be a clear fault
    assert abs(ref_hip_dev(pts["shoulder"], pts["hip"], pts["knee"])) > 15.0
    c = coach()
    start_down(c, 0.5)
    for t in times(0.6, 1.4, 0.1):
        assert c.update(pose, t) == []  # delta 0 -> no hip cue
    assert c.update(_knee_off_line(85, dy)[0], 1.5) == [Cue(1.5, "push_up")]
    assert c.update(_knee_off_line(85, dy)[0], 1.7) == []
    ev = c.update(_knee_off_line(TOP, dy)[0], 2.0)
    assert_rep(ev[1], 2.0, 1, 85, 0.0, 1.5)


def test_pu_ac41_ankle_off_line_with_knee_on_line_gives_cue():
    base = pu_points(100, 20)  # hip sags relative to shoulder-ankle
    pts = dict(base)
    pts["knee"] = (base["shoulder"][0] + 200.0, base["shoulder"][1])  # knee on the straight shoulder line
    c = coach()
    start_down(c, 0.5)
    assert c.update(make_pose(pts), 1.0) == []
    assert c.update(make_pose(pts), 1.2) == [Cue(1.2, "hips_up")]


# ----------------------------------------------------------------------------
# AC-39 and general event contract
# ----------------------------------------------------------------------------
def test_pu_ac39_events_frozen():
    rep = PushupRepCompleted(2.0, 1, 85.0, 0.0, 1.1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        rep.rep = 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        rep.min_elbow_angle = 1.0


def test_pu_contract_rep_event_fields_and_equality():
    r = PushupRepCompleted(2.0, 1, 85.0, 3.0, 1.1)
    assert (r.t, r.rep, r.min_elbow_angle, r.max_abs_hip_deviation, r.duration_s) == (2.0, 1, 85.0, 3.0, 1.1)
    assert [f.name for f in dataclasses.fields(PushupRepCompleted)] == [
        "t", "rep", "min_elbow_angle", "max_abs_hip_deviation", "duration_s"]
    assert r == PushupRepCompleted(t=2.0, rep=1, min_elbow_angle=85.0, max_abs_hip_deviation=3.0, duration_s=1.1)


def test_pu_contract_rep_metrics_over_rep_frames():
    c = coach()
    c.update(PU(100, 5), 1.0)
    c.update(PU(95, -12), 1.2)  # |delta| max 12 (below limit; no cue for it)
    c.update(PU(80, 3), 1.5)
    c.update(PU(110, 8), 1.8)
    ev = c.update(PU(TOP, 0), 2.5)
    assert len(ev) == 2
    assert_rep(ev[1], 2.5, 1, 80, 12, 1.5)


def test_pu_contract_rep_metrics_ignore_skipped_frames():
    c = coach()
    c.update(PU(100), 1.0)
    c.update(PU(85), 1.5)
    c.update(GATED(40), 1.6)
    c.update(None, 1.7)
    c.update(PU(100, 30, hidden=("left_wrist",)), 1.8)
    ev = c.update(PU(TOP), 2.5)
    assert_rep(ev[1], 2.5, 1, 85, 0, 1.5)


def test_pu_contract_event_order_and_single_cue():
    rank = {SetStarted: 0, Cue: 1, PushupRepCompleted: 2, SetEnded: 3}
    c = coach()
    seq = []
    for i in range(2):
        t0 = 0.5 + 3.0 * i
        seq += [(PU(100), t0), (PU(85, 20), t0 + 0.5), (PU(85, -20), t0 + 0.7), (PU(110), t0 + 1.0),
                (PU(TOP), t0 + 1.5)]
    seq += [(PU(TOP), 7.0), (None, 10.0), (PU(100), 10.5), (PU(100), 12.1), (PU(TOP), 13.0), (None, 20.0)]
    total = 0
    for p, t in seq:
        ev = c.update(p, t)
        r = [rank[type(e)] for e in ev]
        assert r == sorted(r)
        assert len(cues(ev)) <= 1
        total += len(ev)
    assert total > 5


def test_pu_contract_determinism():
    seq = [(PU(100), 0.5), (PU(100, 20), 1.0), (PU(100, 20), 1.2), (PU(85), 1.5), (PU(TOP), 2.0), (None, 8.0)]
    a, b = PushupCoach(), PushupCoach()
    ea = [a.update(p, t) for p, t in seq]
    eb = [b.update(p, t) for p, t in seq]
    assert ea == eb and any(ea)


def test_pu_contract_starting_mid_pushup():
    c = coach()
    assert c.update(PU(85), 0.0) == [SetStarted(0.0), Cue(0.0, "go_lower")]
    assert c.phase == "down"
    assert c.update(PU(85), 0.1) == [Cue(0.1, "push_up")]
    assert c.phase == "up"


def test_pu_contract_only_none_poses():
    c = coach()
    for t in times(0.0, 30.0, 0.5):
        assert c.update(None, t) == []
        assert c.phase == "idle"
    assert c.reps == 0


def test_pu_contract_no_squat_cues():
    c = coach()
    seen = set()
    seq = [(PU(100, 30), 0.5), (PU(100, 30), 0.8), (PU(85, -30), 1.2), (PU(85, -30), 1.5),
           (PU(TOP, 0), 2.0)]
    for p, t in seq:
        seen |= set(kinds(c.update(p, t)))
    assert seen
    assert seen <= set(c.cue_text)
    assert not ({"chest_up", "hips_rising", "stand_up"} & seen)


# ----------------------------------------------------------------------------
# Reviewer-gap tests (exact boundaries and smoothing-window details)
# ----------------------------------------------------------------------------
def test_pu_ac31_lockout_boundary_exact_at_180():
    """lockout >= is inclusive: with lockout_elbow_angle=180.0, collinear (180.0) completes, 179.9 doesn't."""
    c = coach(lockout_elbow_angle=180.0)
    to_up(c, 1.0, 1.5)
    assert c.update(PU(179.9), 1.8) == []
    assert c.phase == "up" and c.reps == 0
    ev = c.update(PU(180.0), 1.9)
    assert len(ev) == 2
    assert ev[0] == Cue(1.9, "rep_1")
    assert_rep(ev[1], 1.9, 1, 85, 0, 0.9)
    assert c.phase == "top" and c.reps == 1


def test_pu_ac14_theta_window_survives_set_started():
    """The theta window is never cleared, including at SetStarted."""
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    for t in (0.0, 0.1, 0.2):
        assert c.update(PU(170), t) == []
    assert c.update(PU(100), 0.3) == []  # median(170,170,100) = 170
    assert c.phase == "idle"
    assert c.update(PU(100), 0.4) == [SetStarted(0.4), Cue(0.4, "go_lower")]  # median(170,100,100) = 100
    assert c.phase == "down"
    # window (100,100,170) -> 100: still down.  A cleared window would give (100,170) = 135 -> top.
    assert c.update(PU(170), 0.5) == []
    assert c.phase == "down"
    # window (100,170,170) = 170 -> half rep, top
    assert c.update(PU(170), 0.6) == []
    assert c.phase == "top"


def test_pu_ac35_hip_run_uses_smoothed_delta_not_raw():
    """smoothing_frames=3: the sag run starts when the *median* of delta first exceeds the limit."""
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    start_down(c, 0.5)
    for t in (0.6, 0.7, 0.8):
        assert c.update(PU(100, 0), t) == []
    assert c.update(PU(100, 20), 1.0) == []  # median(0,0,20) = 0
    assert c.update(PU(100, 20), 1.1) == []  # median(0,20,20) = 20 -> run starts here
    assert c.update(PU(100, 20), 1.2) == []  # raw run would already be due (1.0 + 0.2)
    assert c.update(PU(100, 20), 1.3) == [Cue(1.3, "hips_up")]


def test_pu_ac35_single_delta_spike_filtered_by_smoothing():
    c = PushupCoach(PushupConfig(smoothing_frames=3))
    start_down(c, 0.5)
    for t in (0.6, 0.7, 0.8):
        c.update(PU(100, 0), t)
    for t, d in [(1.0, 40), (1.1, 0), (1.2, 40), (1.3, 0), (1.4, 40), (1.5, 0)]:
        assert c.update(PU(100, d), t) == []
