"""Black-box tests for specs/squat-coach.md (AC-1 .. AC-41 plus contract checks)."""
import dataclasses
import math
import random
import subprocess
import sys
from functools import lru_cache

import cv2
import numpy as np
import pytest

from conftest import ROOT, fixture_path
from fitness_coach.pose import KEYPOINT_NAMES, Keypoint, Pose
from fitness_coach.squat import (
    CUE_TEXT,
    Cue,
    RepCompleted,
    SetEnded,
    SetStarted,
    SquatCoach,
    SquatConfig,
    knee_angle,
    torso_angle,
)

W, H = 1280, 1280
KNEE = (500.0, 700.0)
SHANK = 200.0


# ----------------------------------------------------------------------------
# Independent geometry (computed here, not via the implementation)
# ----------------------------------------------------------------------------
def ref_knee_angle(h, k, a):
    u = (h[0] - k[0], h[1] - k[1])
    v = (a[0] - k[0], a[1] - k[1])
    dot = u[0] * v[0] + u[1] * v[1]
    cross = u[0] * v[1] - u[1] * v[0]
    return math.degrees(math.atan2(abs(cross), dot))


def ref_torso_angle(s, h):
    u = (s[0] - h[0], s[1] - h[1])
    return math.degrees(math.atan2(abs(u[0]), -u[1]))


def _clip(x):
    return max(-1.0, min(1.0, x))


def _knee_variants(h, k, a):
    """Several plausible float formulas; used only to pick coordinates for which
    all of them agree exactly, so boundary tests are not at the mercy of rounding."""
    u = (h[0] - k[0], h[1] - k[1])
    v = (a[0] - k[0], a[1] - k[1])
    dot = u[0] * v[0] + u[1] * v[1]
    cr = u[0] * v[1] - u[1] * v[0]
    c1 = dot / (math.hypot(*u) * math.hypot(*v))
    c2 = dot / math.sqrt((u[0] ** 2 + u[1] ** 2) * (v[0] ** 2 + v[1] ** 2))
    lu, lv = math.hypot(*u), math.hypot(*v)
    nu, nv = (u[0] / lu, u[1] / lu), (v[0] / lv, v[1] / lv)
    c3 = nu[0] * nv[0] + nu[1] * nv[1]
    diff = abs(math.degrees(math.atan2(u[1], u[0]) - math.atan2(v[1], v[0])))
    if diff > 180:
        diff = 360 - diff
    return [
        math.degrees(math.acos(_clip(c1))),
        math.degrees(math.acos(_clip(c2))),
        math.degrees(math.acos(_clip(c3))),
        math.degrees(math.atan2(abs(cr), dot)),
        diff,
        float(np.degrees(np.arccos(np.clip(c1, -1, 1)))),
        float(np.degrees(np.arccos(np.clip(c2, -1, 1)))),
        float(np.degrees(np.arccos(np.clip(c3, -1, 1)))),
    ]


def _torso_variants(s, h):
    u = (s[0] - h[0], s[1] - h[1])
    c1 = -u[1] / math.hypot(*u)
    c2 = -u[1] / math.sqrt(u[0] ** 2 + u[1] ** 2)
    return [
        math.degrees(math.acos(_clip(c1))),
        math.degrees(math.acos(_clip(c2))),
        math.degrees(math.atan2(abs(u[0]), -u[1])),
        float(np.degrees(np.arccos(np.clip(c1, -1, 1)))),
    ]


def _dir(angle_deg):
    """Unit vector at `angle_deg` from straight down (y grows downward)."""
    a = math.radians(angle_deg)
    return (math.sin(a), math.cos(a))


@lru_cache(maxsize=None)
def leg(theta):
    """(hip, knee, ankle) with knee angle theta, chosen so that every angle-formula
    variant returns theta exactly where possible (parallel is implied by theta <= 90)."""
    if theta > 90:
        psi, alpha = theta, 0.0
    else:
        psi = 60.0
        alpha = psi - theta
    best = None
    for j in range(0, 40):
        shank = SHANK + 5.0 * j
        for i in range(0, 500):
            L = 200.0 + 0.5 * i
            d = _dir(psi)
            e = _dir(alpha)
            hip = (KNEE[0] + L * d[0], KNEE[1] + L * d[1])
            ank = (KNEE[0] + shank * e[0], KNEE[1] + shank * e[1])
            if theta == 180.0:
                hip, ank = (500.0, 700.0 - L), (500.0, 700.0 + shank)
            vs = _knee_variants(hip, KNEE, ank)
            err = max(abs(x - theta) for x in vs)
            if best is None or err < best[0]:
                best = (err, hip, ank)
            if err == 0.0:
                break
        if best[0] == 0.0:
            break
    if best[0] != 0.0:
        # deterministic random fallback over hip direction / lengths
        rnd = random.Random(1)
        for _ in range(300000):
            psi2 = rnd.choice([theta, 60.0, 170.0, rnd.uniform(0, 180)])
            d, e = _dir(psi2), _dir(psi2 - theta)
            L, shank = rnd.uniform(150, 500), rnd.uniform(150, 500)
            hip = (KNEE[0] + L * d[0], KNEE[1] + L * d[1])
            ank = (KNEE[0] + shank * e[0], KNEE[1] + shank * e[1])
            err = max(abs(x - theta) for x in _knee_variants(hip, KNEE, ank))
            if err < best[0]:
                best = (err, hip, ank)
            if err == 0.0:
                break
    return best[1], KNEE, best[2]


@lru_cache(maxsize=None)
def shoulder_for(phi, hip, bias=None):
    """Shoulder so that torso angle is phi. bias='lo' -> every formula variant <= phi,
    bias='hi' -> every variant >= phi (closest such), else closest to phi."""
    best = None
    for i in range(0, 4000):
        L = 200.0 + 0.05 * i
        s = (hip[0] + L * math.sin(math.radians(phi)), hip[1] - L * math.cos(math.radians(phi)))
        if phi == 0:
            s = (hip[0], hip[1] - L)
        vs = _torso_variants(s, hip)
        if bias == "lo" and max(vs) > phi:
            continue
        if bias == "hi" and min(vs) < phi:
            continue
        err = max(abs(x - phi) for x in vs)
        if best is None or err < best[0]:
            best = (err, s)
        if err == 0.0:
            break
    assert best is not None
    return best[1]


def geo(theta, phi, parallel=None, bias=None):
    """(shoulder, hip, knee, ankle) with exact-ish theta and phi.

    Parallel is implied by theta (<= 90 is parallel). `parallel`, if given, is only a
    readability annotation and is checked for consistency with that rule."""
    if parallel is not None:
        assert bool(parallel) == (theta <= 90), "pose annotation inconsistent with parallel rule"
    hip, knee, ank = leg(float(theta))
    sh = shoulder_for(float(phi), hip, bias)
    return (sh, hip, knee, ank)


def standing():
    return ((500.0, 300.0), (500.0, 500.0), (500.0, 700.0), (500.0, 900.0))


# ----------------------------------------------------------------------------
# Pose construction
# ----------------------------------------------------------------------------
def _side_kps(side, pts, conf, visible, hidden):
    names = {f"{side}_shoulder": 0, f"{side}_hip": 1, f"{side}_knee": 2, f"{side}_ankle": 3}
    out = {}
    for n, i in names.items():
        vis = visible and n not in hidden
        out[n] = (pts[i][0], pts[i][1], conf, vis)
    return out


def make_pose(left=None, right=None, lconf=0.9, rconf=0.1, rvisible=False, lvisible=True, hidden=()):
    """Left side visible (conf lconf) by default; right invisible (conf 0.1)."""
    spec = {}
    spec.update(_side_kps("left", left if left is not None else standing(), lconf if left is not None else 0.1,
                          lvisible and left is not None, hidden))
    spec.update(_side_kps("right", right if right is not None else standing(), rconf if right is not None else 0.1,
                          rvisible and right is not None, hidden))
    kps = []
    for name in KEYPOINT_NAMES:
        if name in spec:
            x, y, c, v = spec[name]
        else:
            x, y, c, v = 10.0, 10.0, 0.1, False
        kps.append(Keypoint(name=name, x=float(x), y=float(y), confidence=float(c), visible=bool(v)))
    return Pose(keypoints=tuple(kps), bbox=(0.0, 0.0, float(W), float(H)), score=0.9,
                frame_width=W, frame_height=H)


def P(theta, phi=0.0, parallel=None, bias=None):
    return make_pose(geo(theta, phi, parallel, bias))


def STAND(phi=0.0):
    if phi == 0.0:
        return make_pose(standing())
    return P(180, phi, False)


def SKIPPED():
    """Knee not visible on either side."""
    return make_pose(geo(130, 0, False), right=geo(130, 0, False), rvisible=True,
                     hidden=("left_knee", "right_knee"))


def times(start, stop, step):
    n = round((stop - start) / step)
    return [round(start + k * step, 9) for k in range(n + 1)]


# ----------------------------------------------------------------------------
# Event helpers
# ----------------------------------------------------------------------------
def cues(ev):
    return [e for e in ev if isinstance(e, Cue)]


def kinds(ev):
    return [e.kind for e in cues(ev)]


def assert_rep(e, t, rep, min_k, max_t, dur):
    assert isinstance(e, RepCompleted)
    assert e.t == pytest.approx(t)
    assert e.rep == rep
    assert e.min_knee_angle == pytest.approx(min_k, abs=1e-6)
    assert e.max_torso_angle == pytest.approx(max_t, abs=1e-6)
    assert e.duration_s == pytest.approx(dur)


def start_down(c, t=1.0, phi=0.0, theta=140):
    ev = c.update(P(theta, phi), t)
    assert ev == [SetStarted(t), Cue(t, "go_lower")]
    assert c.phase == "down"
    return ev


def do_rep(c, t0, phi=20):
    out = [
        c.update(P(140, phi), t0),
        c.update(P(90, phi, True), t0 + 0.5),
        c.update(P(120, phi), t0 + 1.0),
        c.update(P(180, phi), t0 + 1.5),
    ]
    return out


def to_up(c, t_desc=1.0, t_par=1.1, theta_min=80, phi_min=30):
    """idle -> down (t_desc) -> up (t_par, parallel at theta_min with phi_min)."""
    assert theta_min <= 90  # parallel is implied by the knee angle
    start_down(c, t_desc, 0.0)
    ev = c.update(P(theta_min, phi_min, True), t_par)
    assert ev == [Cue(t_par, "stand_up")]
    assert c.phase == "up"


def collect(c, seq):
    return [(t, c.update(p, t)) for p, t in seq]


# ----------------------------------------------------------------------------
# Helper self-checks (geometry of my own builders)
# ----------------------------------------------------------------------------
HELPER_THETAS = [80, 84, 85.0, 90, 90.1, 100, 100.1, 114.9, 115.0, 115.1, 120, 121, 130, 140, 149.9, 150.0,
                 159.9, 160.0, 165, 180]


@pytest.mark.parametrize("theta", HELPER_THETAS)
@pytest.mark.parametrize("phi", [0, 20, 30, 35, 41, 45, 45.1, 50, 60])
def test_helper_geometry(theta, phi):
    s, h, k, a = geo(theta, phi)
    assert ref_knee_angle(h, k, a) == pytest.approx(theta, abs=1e-9)
    assert ref_torso_angle(s, h) == pytest.approx(phi, abs=1e-9)
    for p in (s, h, k, a):
        assert 0 <= p[0] <= W and 0 <= p[1] <= H


# Boundary values must be exact under every angle-formula variant (acos on hypot,
# acos on sqrt, acos on normalised vectors, numpy arccos, atan2 difference, atan2 of
# cross/dot), otherwise a boundary test would depend on the implementation's rounding.
@pytest.mark.parametrize("theta", [70, 80, 84, 85.0, 90.0, 100.0, 115.0, 150.0, 160.0, 159.9, 149.9])
def test_helper_boundary_theta_exact_under_all_formulas(theta):
    h, k, a = leg(float(theta))
    assert _knee_variants(h, k, a) == [float(theta)] * len(_knee_variants(h, k, a))


@pytest.mark.parametrize("phi", [21.0, 31.0, 35.0, 45.0, 41.0])
def test_helper_boundary_phi_exact_under_all_formulas(phi):
    h = leg(90.0)[0]
    sh = shoulder_for(phi, h, None)
    assert _torso_variants(sh, h) == [phi] * len(_torso_variants(sh, h))


# ----------------------------------------------------------------------------
# AC-1
# ----------------------------------------------------------------------------
def test_ac1_knee_angle_examples():
    assert knee_angle((500, 500), (500, 700), (500, 900)) == pytest.approx(180.0, abs=1e-6)
    assert knee_angle((350, 700), (500, 700), (500, 900)) == pytest.approx(90.0, abs=1e-6)
    assert knee_angle((400, 600), (500, 700), (500, 900)) == pytest.approx(135.0, abs=1e-6)


def test_ac1_torso_angle_examples():
    assert torso_angle((500, 300), (500, 500)) == pytest.approx(0.0, abs=1e-6)
    assert torso_angle((700, 300), (500, 500)) == pytest.approx(45.0, abs=1e-6)
    assert torso_angle((300, 300), (500, 500)) == pytest.approx(45.0, abs=1e-6)


def test_contract_angle_helpers_extra():
    # return type float, range [0, 180]
    r = knee_angle((500, 500), (500, 700), (500, 900))
    assert isinstance(r, float)
    assert isinstance(torso_angle((500, 300), (500, 500)), float)
    # fully folded knee and leaning backward / straight down
    assert knee_angle((500, 900), (500, 700), (500, 900)) == pytest.approx(0.0, abs=1e-6)
    assert torso_angle((500, 700), (500, 500)) == pytest.approx(180.0, abs=1e-6)
    assert torso_angle((700, 500), (500, 500)) == pytest.approx(90.0, abs=1e-6)
    # symmetric in left/right and general vs reference formula
    for h, k, a in [((420, 650), (510, 710), (480, 930)), ((600, 640), (505, 705), (470, 890))]:
        assert knee_angle(h, k, a) == pytest.approx(ref_knee_angle(h, k, a), abs=1e-6)
    for s, h in [((530, 290), (500, 500)), ((420, 330), (510, 480))]:
        assert torso_angle(s, h) == pytest.approx(ref_torso_angle(s, h), abs=1e-6)


# ----------------------------------------------------------------------------
# AC-2
# ----------------------------------------------------------------------------
def test_ac2_initial_state_and_standing():
    c = SquatCoach()
    assert c.phase == "idle"
    assert c.reps == 0
    assert c.update(make_pose(standing()), 0.0) == []
    assert c.phase == "idle"
    assert c.reps == 0


def test_contract_none_config_equals_default():
    a, b = SquatCoach(None), SquatCoach(SquatConfig())
    seq = [(P(140), 0.5), (P(90, 0, True), 1.0), (P(180), 2.0)]
    assert collect(a, seq) == collect(b, seq)


def test_contract_properties_read_only():
    c = SquatCoach()
    with pytest.raises(AttributeError):
        c.phase = "down"
    with pytest.raises(AttributeError):
        c.reps = 5


def test_contract_returns_list():
    c = SquatCoach()
    assert isinstance(c.update(None, 0.0), list)
    assert isinstance(c.update(make_pose(standing()), 0.1), list)


# ----------------------------------------------------------------------------
# AC-3
# ----------------------------------------------------------------------------
def test_ac3_one_good_rep():
    c = SquatCoach()
    assert c.update(P(180, 20), 0.0) == []
    assert c.update(P(140, 20, False), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    assert c.update(P(90, 20, True), 1.0) == [Cue(1.0, "stand_up")]
    assert c.update(P(120, 20), 1.5) == []
    ev = c.update(P(180, 20), 2.0)
    assert len(ev) == 2
    assert ev[0] == Cue(2.0, "rep_1")  # Revision 4 / AC-16
    assert_rep(ev[1], 2.0, 1, 90, 20, 1.5)
    assert c.reps == 1
    assert c.phase == "top"


# ----------------------------------------------------------------------------
# AC-4
# ----------------------------------------------------------------------------
def test_ac4_three_reps():
    c = SquatCoach()
    for i in range(3):
        t0 = 0.5 + 3.0 * i
        e = do_rep(c, t0)
        if i == 0:
            assert e[0] == [SetStarted(t0), Cue(t0, "go_lower")]
        else:
            assert e[0] == [Cue(t0, "go_lower")]
        assert e[1] == [Cue(t0 + 0.5, "stand_up")]
        assert e[2] == []
        assert len(e[3]) == 2
        assert e[3][0] == Cue(t0 + 1.5, f"rep_{i + 1}")  # Revision 4 / AC-16
        assert_rep(e[3][1], t0 + 1.5, i + 1, 90, 20, 1.5)
        assert c.reps == i + 1
        assert c.phase == "top"


# ----------------------------------------------------------------------------
# AC-5
# ----------------------------------------------------------------------------
def test_ac5_go_lower_repeats():
    c = SquatCoach()
    start_down(c, 1.0)
    got = []
    for t in times(1.1, 4.4, 0.1):
        ev = c.update(P(130, 0), t)
        assert all(isinstance(e, Cue) for e in ev)
        got += [(e.t, e.kind) for e in ev]
    assert got == [(2.5, "go_lower"), (4.0, "go_lower")]
    assert c.phase == "down"


# ----------------------------------------------------------------------------
# AC-6
# ----------------------------------------------------------------------------
def test_ac6_no_go_lower_after_parallel():
    c = SquatCoach()
    start_down(c, 1.0, 20)
    assert c.update(P(90, 20, True), 1.5) == [Cue(1.5, "stand_up")]
    for t in times(2.0, 6.5, 0.5):
        assert c.update(P(90, 20, True), t) == []
    assert c.phase == "up"


# ----------------------------------------------------------------------------
# AC-7
# ----------------------------------------------------------------------------
def test_ac7_half_rep():
    c = SquatCoach()
    start_down(c, 1.0, 20)
    assert c.update(P(120, 20), 1.3) == []
    assert c.update(P(165, 20), 1.6) == []
    assert c.reps == 0
    assert c.phase == "top"
    assert c.update(P(140, 20), 2.0) == [Cue(2.0, "go_lower")]
    assert c.phase == "down"


def test_contract_half_rep_then_idle_timeout_reports_zero_reps():
    c = SquatCoach()
    start_down(c, 1.0)
    assert c.update(P(165), 1.6) == []
    assert c.update(STAND(), 6.5) == []
    assert c.update(STAND(), 6.6) == [SetEnded(6.6, 0)]
    assert c.phase == "idle"


# ----------------------------------------------------------------------------
# AC-8 / AC-9
# ----------------------------------------------------------------------------
def _after_rep_at_2():
    c = SquatCoach()
    e = do_rep(c, 0.5)
    assert len(e[3]) == 2 and e[3][1].t == 2.0 and e[3][0] == Cue(2.0, "rep_1")
    return c


def test_ac8_set_ends():
    c = _after_rep_at_2()
    for t in times(2.5, 6.5, 0.5) + [6.99]:
        assert c.update(STAND(), t) == []
        assert c.phase == "top"
    assert c.update(STAND(), 7.0) == [SetEnded(7.0, 1)]
    assert c.phase == "idle"
    assert c.reps == 1
    assert c.update(STAND(), 7.2) == []
    assert c.update(P(140), 7.5) == [SetStarted(7.5), Cue(7.5, "go_lower")]
    assert c.reps == 0
    assert c.phase == "down"


def test_ac9_idle_timeout_on_skipped_frame():
    c = _after_rep_at_2()
    assert c.update(None, 6.99) == []
    assert c.phase == "top"
    assert c.update(None, 7.0) == [SetEnded(7.0, 1)]
    assert c.phase == "idle"
    assert c.reps == 1


def test_ac9_idle_timeout_directly_on_none_without_prior_frames():
    c = _after_rep_at_2()
    assert c.update(None, 7.0) == [SetEnded(7.0, 1)]


def test_contract_t3_before_t2():
    """At the timeout frame a descent frame yields only SetEnded (T3 first, one transition)."""
    c = _after_rep_at_2()
    assert c.update(P(140), 7.0) == [SetEnded(7.0, 1)]
    assert c.phase == "idle"
    assert c.update(P(140), 7.1) == [SetStarted(7.1), Cue(7.1, "go_lower")]


def test_contract_no_set_ended_twice():
    c = _after_rep_at_2()
    assert c.update(None, 7.0) == [SetEnded(7.0, 1)]
    assert c.update(None, 20.0) == []
    assert c.update(STAND(), 21.0) == []


# ----------------------------------------------------------------------------
# AC-10 / AC-11 chest up
# ----------------------------------------------------------------------------
def test_ac10_chest_up_after_hold():
    c = SquatCoach()
    start_down(c, 0.9, 0.0)
    got = {}
    for t in times(1.0, 1.25, 0.05):
        got[t] = c.update(P(130, 50), t)
    assert got[1.15] == []
    assert got[1.2] == [Cue(1.2, "chest_up")]
    for t, ev in got.items():
        if t != 1.2:
            assert ev == [], t


def test_ac11_chest_up_cooldown():
    c = SquatCoach()
    start_down(c, 0.9, 0.0)
    chest = []
    for t in times(1.0, 4.3, 0.05):
        for e in c.update(P(130, 50), t):
            if e.kind == "chest_up":
                chest.append(e.t)
    assert chest == [1.2, 4.2]


# ----------------------------------------------------------------------------
# AC-12
# ----------------------------------------------------------------------------
def test_ac12_no_chest_up_in_idle():
    c = SquatCoach()
    for t in times(0.0, 3.0, 0.1):
        assert c.update(STAND(60), t) == []
    for t in times(3.1, 4.0, 0.1):
        assert c.update(P(155, 60), t) == []
    assert c.phase == "idle"


def test_ac12_no_chest_up_in_top():
    c = SquatCoach()
    do_rep(c, 0.5)
    assert c.phase == "top"
    for t in times(2.1, 6.5, 0.1):
        assert c.update(STAND(60), t) == []
    # half-rep top as well
    c2 = SquatCoach()
    start_down(c2, 1.0)
    assert c2.update(P(165, 0), 1.1) == []
    for t in times(1.2, 4.0, 0.1):
        assert c2.update(P(155, 60), t) == []


# ----------------------------------------------------------------------------
# AC-13 / AC-14 hips rising
# ----------------------------------------------------------------------------
def test_ac13_hips_rising_fires():
    c = SquatCoach()
    to_up(c)
    assert c.update(P(90, 41), 1.2) == [Cue(1.2, "hips_rising")]


def test_ac13_hips_rising_cue_text():
    c = SquatCoach()
    to_up(c)
    ev = c.update(P(90, 41), 1.2)
    assert ev[0].text == "chest first"


@pytest.mark.parametrize("theta,phi", [(121, 50), (84, 50)])
def test_ac13_hips_rising_variants_do_not_fire(theta, phi):
    c = SquatCoach()
    to_up(c)
    assert c.update(P(theta, phi), 1.2) == []
    assert c.phase == "up"


def test_ac13_variant_can_still_fire_afterwards_same_rep():
    """Spec: if due it can fire later; a not-due frame must not consume it."""
    c = SquatCoach()
    to_up(c)
    assert c.update(P(84, 50), 1.2) == []
    assert c.update(P(92, 41), 1.3) == [Cue(1.3, "hips_rising")]


# AC-13b: inclusive/exclusive boundaries of F2 with poses exact under all formulas.
def _rep_to_bottom(theta_min, phi_min):
    c = SquatCoach()
    to_up(c, theta_min=theta_min, phi_min=phi_min)
    return c


@pytest.mark.parametrize("phi_min,phi", [(35, 45), (31, 41), (21, 31)])
def test_ac13b_phi_rise_exactly_10_does_not_fire(phi_min, phi):
    c = _rep_to_bottom(80, phi_min)
    assert c.update(P(90, phi), 1.2) == []
    assert c.phase == "up"


@pytest.mark.parametrize("phi_min,phi", [(35, 45.1), (31, 41.1), (21, 31.1)])
def test_ac13b_phi_rise_just_over_10_fires(phi_min, phi):
    c = _rep_to_bottom(80, phi_min)
    assert c.update(P(90, phi), 1.2) == [Cue(1.2, "hips_rising")]


def test_ac13b_phi_exactly_10_then_over_in_same_rep_still_fires():
    c = _rep_to_bottom(80, 35)
    assert c.update(P(90, 45), 1.2) == []
    assert c.update(P(90, 45.1), 1.3) == [Cue(1.3, "hips_rising")]


def test_ac13b_ascent_confirm_exactly_5_fires():
    c = _rep_to_bottom(80, 30)
    assert c.update(P(84, 45), 1.2) == []  # 4 above: not yet ascending
    assert c.update(P(85.0, 45), 1.3) == [Cue(1.3, "hips_rising")]


def test_ac13b_ascent_confirm_exactly_5_fires_fresh_rep():
    c = _rep_to_bottom(80, 30)
    assert c.update(P(85.0, 45), 1.2) == [Cue(1.2, "hips_rising")]


def test_ac13b_ascent_just_under_5_does_not_fire():
    c = _rep_to_bottom(80, 30)
    assert c.update(P(84.9, 45), 1.2) == []


# NOTE: the spec's example theta_min=90 / theta=125.0 cannot be built exactly under all
# angle-formula variants (no coordinates found where all variants return 125.0), so these
# use theta_min=70, halfway (70+160)/2 = 115.0, which is exact in every variant.
def test_ac13b_halfway_exactly_inclusive_fires():
    c = _rep_to_bottom(70, 30)
    assert c.update(P(115.0, 45), 1.2) == [Cue(1.2, "hips_rising")]


def test_ac13b_halfway_just_past_does_not_fire():
    c = _rep_to_bottom(70, 30)
    assert c.update(P(115.1, 45), 1.2) == []
    assert c.phase == "up"


def test_ac13b_halfway_just_inside_fires():
    c = _rep_to_bottom(70, 30)
    assert c.update(P(114.9, 45), 1.2) == [Cue(1.2, "hips_rising")]


def test_ac13b_halfway_theta_min_90_loose():
    """Spec's literal case (theta_min=90): 125.0 fires, 125.1 does not. 125.0 is only exact to
    ~1e-14 here, so the bracket is widened: 124.9 fires, 125.2 does not."""
    c = _rep_to_bottom(90, 30)
    assert c.update(P(124.9, 45), 1.2) == [Cue(1.2, "hips_rising")]
    c = _rep_to_bottom(90, 30)
    assert c.update(P(125.2, 45), 1.2) == []


# ----------------------------------------------------------------------------
# AC-15 / AC-16 priority
# ----------------------------------------------------------------------------
def test_ac15_chest_up_beats_stand_up():
    c = SquatCoach()
    start_down(c, 1.0, 0.0)
    assert c.update(P(130, 50), 1.1) == []
    assert c.update(P(120, 50), 1.2) == []
    ev = c.update(P(90, 50, True), 1.3)
    assert ev == [Cue(1.3, "chest_up")]
    assert c.phase == "up"
    # stand_up is never said later in this rep
    for t in times(1.4, 3.0, 0.1):
        ev = c.update(P(90, 50, True), t)
        assert "stand_up" not in kinds(ev)
        assert ev == []
    ev = c.update(P(180, 50), 3.1)
    assert len(ev) == 2 and ev[0] == Cue(3.1, "rep_1") and isinstance(ev[1], RepCompleted)


def test_ac16_chest_up_beats_go_lower_and_timer_resets():
    c = SquatCoach()
    start_down(c, 1.0, 0.0)
    for t in times(1.1, 2.2, 0.1):
        assert c.update(P(130, 0), t) == []
    assert c.update(P(130, 50), 2.3) == []
    assert c.update(P(130, 50), 2.4) == []
    assert c.update(P(130, 50), 2.5) == [Cue(2.5, "chest_up")]
    for t in times(2.6, 3.9, 0.1):
        assert c.update(P(130, 50), t) == [], t
    assert c.update(P(130, 50), 4.0) == [Cue(4.0, "go_lower")]


def test_contract_hips_rising_beats_chest_up_and_loser_not_queued_but_still_due():
    c = SquatCoach()
    start_down(c, 1.0, 0.0)
    assert c.update(P(100, 46), 1.1) == []
    assert c.update(P(80, 46, True), 1.2) == [Cue(1.2, "stand_up")]
    ev = c.update(P(90, 60), 1.3)
    assert ev == [Cue(1.3, "hips_rising")]
    # chest_up was never emitted, so it is still due on the next frame
    assert c.update(P(92, 60), 1.4) == [Cue(1.4, "chest_up")]


# ----------------------------------------------------------------------------
# AC-17 side selection
# ----------------------------------------------------------------------------
def test_ac17_left_has_higher_confidence():
    c = SquatCoach()
    p = make_pose(standing(), right=geo(140, 0, False), lconf=0.9, rconf=0.6, rvisible=True)
    assert c.update(p, 1.0) == []
    assert c.phase == "idle"


def test_ac17_right_has_higher_confidence():
    c = SquatCoach()
    p = make_pose(standing(), right=geo(140, 0, False), lconf=0.6, rconf=0.9, rvisible=True)
    assert c.update(p, 1.0) == [SetStarted(1.0), Cue(1.0, "go_lower")]


def test_contract_side_selection_tie_uses_left():
    c = SquatCoach()
    p = make_pose(standing(), right=geo(140, 0, False), lconf=0.8, rconf=0.8, rvisible=True)
    assert c.update(p, 1.0) == []
    c = SquatCoach()
    p = make_pose(geo(140, 0, False), right=standing(), lconf=0.8, rconf=0.8, rvisible=True)
    assert c.update(p, 1.0) == [SetStarted(1.0), Cue(1.0, "go_lower")]


def test_contract_side_selection_right_only_usable():
    c = SquatCoach()
    p = make_pose(None, right=geo(140, 0, False), rconf=0.9, rvisible=True)
    assert c.update(p, 1.0) == [SetStarted(1.0), Cue(1.0, "go_lower")]


def test_contract_side_with_one_hidden_keypoint_is_not_usable():
    # left has the higher confidence but its ankle is not visible, so right must be used
    c = SquatCoach()
    p = make_pose(standing(), right=geo(140, 0, False), lconf=0.95, rconf=0.6, rvisible=True)
    kps = tuple(dataclasses.replace(k, visible=False) if k.name == "left_ankle" else k for k in p.keypoints)
    p = dataclasses.replace(p, keypoints=kps)
    assert c.update(p, 1.0) == [SetStarted(1.0), Cue(1.0, "go_lower")]


def test_contract_invisible_keypoints_confidence_ignored_for_selection():
    # A side with a visible-flag False keypoint is unusable even with high confidence value.
    c = SquatCoach()
    p = make_pose(geo(140, 0, False), lconf=0.99, hidden=("left_hip",))
    assert c.update(p, 1.0) == []
    assert c.phase == "idle"


# ----------------------------------------------------------------------------
# AC-18
# ----------------------------------------------------------------------------
_RANK = {SetStarted: 0, Cue: 1, RepCompleted: 2, SetEnded: 3}


def _long_sequence():
    seq = []
    for i in range(2):
        t0 = 0.5 + 3.0 * i
        seq += [(P(140, 20), t0), (P(90, 50, True), t0 + 0.5), (P(100, 60), t0 + 0.7),
                (P(120, 20), t0 + 1.0), (P(180, 20), t0 + 1.5)]
    seq += [(STAND(), 7.0), (None, 10.0), (P(140), 10.5), (P(130), 12.1), (P(180), 13.0), (None, 20.0)]
    return seq


def test_ac18_event_order_and_single_cue():
    c = SquatCoach()
    total = 0
    for p, t in _long_sequence():
        ev = c.update(p, t)
        ranks = [_RANK[type(e)] for e in ev]
        assert ranks == sorted(ranks)
        assert len(cues(ev)) <= 1
        total += len(ev)
    assert total > 5


# ----------------------------------------------------------------------------
# AC-19
# ----------------------------------------------------------------------------
def test_ac19_cue_text():
    assert CUE_TEXT == {
        "go_lower": "lower",
        "stand_up": "up",
        "chest_up": "chest up",
        "hips_rising": "chest first",
    }
    for k in ("go_lower", "stand_up", "chest_up", "hips_rising"):
        assert Cue(1.0, k).text == CUE_TEXT[k]


# ----------------------------------------------------------------------------
# AC-20
# ----------------------------------------------------------------------------
def test_ac20_determinism():
    a, b = SquatCoach(), SquatCoach()
    ea = [a.update(p, t) for p, t in _long_sequence()]
    eb = [b.update(p, t) for p, t in _long_sequence()]
    assert ea == eb
    assert any(ea)


# ----------------------------------------------------------------------------
# AC-21 / AC-29 demo CLI
# ----------------------------------------------------------------------------
def _demo(*args):
    return subprocess.run([sys.executable, "-m", "fitness_coach.squat_demo", *args],
                          capture_output=True, text=True, cwd=ROOT, timeout=180)


def test_ac21_demo_help():
    r = _demo("--help")
    assert r.returncode == 0, r.stderr
    assert "--speak" in r.stdout
    assert "--source" in r.stdout


def test_contract_demo_help_lists_other_options():
    r = _demo("--help")
    assert r.returncode == 0
    assert "--device" in r.stdout
    assert "--min-confidence" in r.stdout


def test_ac29_demo_missing_source():
    r = _demo("--source", "/nonexistent.mov")
    assert r.returncode == 1
    assert "cannot open" in r.stderr


# ----------------------------------------------------------------------------
# AC-22 fixture smoke test
# ----------------------------------------------------------------------------
def test_ac22_fixture_clip_smoke(squat):
    path = fixture_path("squat_side.mov")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps or fps <= 0:
        fps = 30
    c = SquatCoach()
    events = []
    for i, pose in enumerate(squat["poses"]):
        events += c.update(pose, i / fps)
    assert any(isinstance(e, SetStarted) for e in events)
    assert all(isinstance(e, (SetStarted, Cue, RepCompleted, SetEnded)) for e in events)


# ----------------------------------------------------------------------------
# AC-23 .. AC-25 update() errors
# ----------------------------------------------------------------------------
def test_ac23_type_errors():
    c = SquatCoach()
    with pytest.raises(TypeError):
        c.update("pose", 0.0)
    with pytest.raises(TypeError):
        c.update(P(180), "1")
    with pytest.raises(TypeError):
        c.update(None, True)
    assert c.phase == "idle" and c.reps == 0


@pytest.mark.parametrize("bad_t", [None, "1", [1.0], (1.0,), False, True])
def test_ac23_bad_t_types(bad_t):
    c = SquatCoach()
    with pytest.raises(TypeError):
        c.update(None, bad_t)


@pytest.mark.parametrize("bad_pose", [1, 1.0, object(), {}, [], b"x"])
def test_ac23_bad_pose_types(bad_pose):
    c = SquatCoach()
    with pytest.raises(TypeError):
        c.update(bad_pose, 0.0)


def test_contract_int_t_accepted():
    c = SquatCoach()
    assert c.update(None, 1) == []
    assert c.update(None, 2) == []


def test_ac24_nonfinite_t():
    c = SquatCoach()
    with pytest.raises(ValueError):
        c.update(None, float("nan"))
    with pytest.raises(ValueError):
        c.update(None, float("inf"))
    with pytest.raises(ValueError):
        c.update(None, float("-inf"))
    # state untouched: a normal call still works at t=0
    assert c.update(None, 0.0) == []


def test_ac25_time_must_not_go_backwards():
    c = SquatCoach()
    start_down(c, 1.0)
    assert c.update(P(130), 2.0) == []
    ph, rp = c.phase, c.reps
    with pytest.raises(ValueError):
        c.update(P(130), 1.999)
    assert c.phase == ph and c.reps == rp
    assert isinstance(c.update(P(130), 2.0), list)


def test_ac25_failed_call_changes_no_state():
    """A rejected call must not advance time or fire timers."""
    c = SquatCoach()
    start_down(c, 1.0)
    with pytest.raises(ValueError):
        c.update(P(130), 0.5)
    with pytest.raises(TypeError):
        c.update("x", 3.0)
    with pytest.raises(ValueError):
        c.update(None, float("nan"))
    # the go_lower timer is still based on t=1.0
    assert c.update(P(130), 2.49) == []
    assert c.update(P(130), 2.5) == [Cue(2.5, "go_lower")]


# ----------------------------------------------------------------------------
# AC-26 / AC-27 config validation (+ defaults)
# ----------------------------------------------------------------------------
def test_ac26_bad_angles():
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(descent_knee_angle=160, lockout_knee_angle=160))
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(descent_knee_angle=0))
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(lockout_knee_angle=180.1))


def test_ac26_valid_boundaries():
    SquatCoach(SquatConfig(lockout_knee_angle=180))
    SquatCoach(SquatConfig(descent_knee_angle=159.9, lockout_knee_angle=160))
    SquatCoach(SquatConfig(descent_knee_angle=0.1, parallel_knee_angle=0.05))


def test_contract_descent_greater_than_lockout_rejected():
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(descent_knee_angle=170, lockout_knee_angle=160))
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(descent_knee_angle=-5))


def test_ac27_bad_misc():
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(go_lower_repeat_s=0))
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(lean_limit_deg=90))
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(lean_limit_deg=0))
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(parallel_knee_angle=0))
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(parallel_knee_angle=150))
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(hips_rise_deg=0))


@pytest.mark.parametrize("kw", [
    {"lean_hold_s": 0}, {"chest_up_cooldown_s": 0}, {"idle_timeout_s": 0},
    {"go_lower_repeat_s": -1.0}, {"lean_hold_s": -0.1}, {"idle_timeout_s": -5},
    {"ascent_confirm_deg": 0}, {"ascent_confirm_deg": -1}, {"hips_rise_deg": -1},
    {"lean_limit_deg": 91}, {"lean_limit_deg": -1},
    {"parallel_knee_angle": -1}, {"parallel_knee_angle": 150.1}, {"parallel_knee_angle": 170},
    {"descent_knee_angle": 90.0}, {"descent_knee_angle": 80.0},
])
def test_contract_more_invalid_configs(kw):
    with pytest.raises(ValueError):
        SquatCoach(SquatConfig(**kw))


@pytest.mark.parametrize("kw", [
    {"parallel_knee_angle": 149.9}, {"parallel_knee_angle": 0.1}, {"parallel_knee_angle": 100},
    {"descent_knee_angle": 90.1}, {"lean_limit_deg": 89.9},
    {"lean_limit_deg": 0.1}, {"go_lower_repeat_s": 0.001}, {"hips_rise_deg": 0.1},
])
def test_contract_valid_configs(kw):
    SquatCoach(SquatConfig(**kw))


def test_contract_config_defaults_frozen_keyword_only():
    cfg = SquatConfig()
    assert cfg.descent_knee_angle == 150.0
    assert cfg.lockout_knee_angle == 160.0
    assert not hasattr(cfg, "parallel_tolerance_px")
    assert cfg.parallel_knee_angle == 90.0
    assert cfg.go_lower_repeat_s == 1.5
    assert cfg.lean_limit_deg == 45.0
    assert cfg.lean_hold_s == 0.2
    assert cfg.chest_up_cooldown_s == 3.0
    assert cfg.hips_rise_deg == 10.0
    assert cfg.ascent_confirm_deg == 5.0
    assert cfg.idle_timeout_s == 5.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.lean_limit_deg = 30.0
    with pytest.raises(TypeError):
        SquatConfig(150.0)


def test_contract_custom_config_changes_behaviour():
    cfg = SquatConfig(go_lower_repeat_s=0.5, idle_timeout_s=1.0)
    c = SquatCoach(cfg)
    start_down(c, 1.0)
    assert c.update(P(130), 1.5) == [Cue(1.5, "go_lower")]
    assert c.update(P(165), 1.6) == []
    assert c.update(STAND(), 2.6) == [SetEnded(2.6, 0)]


# ----------------------------------------------------------------------------
# AC-28
# ----------------------------------------------------------------------------
def test_ac28_zero_length_vectors():
    with pytest.raises(ValueError):
        knee_angle((500, 700), (500, 700), (500, 900))
    with pytest.raises(ValueError):
        knee_angle((500, 500), (500, 700), (500, 700))
    with pytest.raises(ValueError):
        torso_angle((1, 1), (1, 1))


# ----------------------------------------------------------------------------
# AC-30 descent threshold
# ----------------------------------------------------------------------------
def _top_after_half_rep(c):
    start_down(c, 1.0)
    assert c.update(P(165), 1.1) == []
    assert c.phase == "top"


def test_ac30_threshold_from_top():
    c = SquatCoach()
    _top_after_half_rep(c)
    assert c.update(P(150.0), 1.5) == []
    assert c.phase == "top"
    assert c.update(P(149.9), 1.6) == [Cue(1.6, "go_lower")]
    assert c.phase == "down"


def test_ac30_threshold_from_idle():
    c = SquatCoach()
    assert c.update(P(150.0), 0.5) == []
    assert c.phase == "idle"
    assert c.update(P(149.9), 1.0) == [SetStarted(1.0), Cue(1.0, "go_lower")]


# ----------------------------------------------------------------------------
# AC-31 lockout threshold
# ----------------------------------------------------------------------------
def test_ac31_lockout_threshold():
    c = SquatCoach()
    start_down(c, 1.0, 20)
    assert c.update(P(90, 20, True), 1.5) == [Cue(1.5, "stand_up")]
    assert c.update(P(159.9, 20), 1.8) == []
    assert c.phase == "up"
    assert c.reps == 0
    ev = c.update(P(160.0, 20), 1.9)
    assert len(ev) == 2
    assert ev[0] == Cue(1.9, "rep_1")
    assert_rep(ev[1], 1.9, 1, 90, 20, 0.9)
    assert c.phase == "top"
    assert c.reps == 1


def test_ac31_t6_lockout_from_down_without_parallel():
    c = SquatCoach()
    start_down(c, 1.0)
    assert c.update(P(159.9), 1.1) == []
    assert c.phase == "down"
    assert c.update(P(160.0), 1.2) == []
    assert c.phase == "top"
    assert c.reps == 0


# ----------------------------------------------------------------------------
# AC-32 parallel boundary
# ----------------------------------------------------------------------------
def test_ac32_parallel_boundary_default():
    c = SquatCoach()
    start_down(c, 1.0)
    assert c.update(P(90.1), 1.1) == []
    assert c.phase == "down"
    assert c.update(P(90.0), 1.2) == [Cue(1.2, "stand_up")]
    assert c.phase == "up"


def test_ac32_parallel_boundary_custom_angle():
    c = SquatCoach(SquatConfig(parallel_knee_angle=100))
    start_down(c, 1.0)
    assert c.update(P(100.1), 1.1) == []
    assert c.phase == "down"
    assert c.update(P(100.0), 1.2) == [Cue(1.2, "stand_up")]
    assert c.phase == "up"


def test_ac32_hip_height_no_longer_matters():
    """Revision 2: only the knee angle decides parallel, not hip vs knee height."""
    # hip level with knee but theta ~ 106.7 > 90 -> NOT parallel (old rule said parallel)
    level = make_pose(((400.0, 500.0), (400.0, 700.0), (500.0, 700.0), (560.0, 900.0)))
    c = SquatCoach()
    start_down(c, 1.0)
    assert c.update(level, 1.1) == []
    assert c.phase == "down"
    # hip well above knee (200 px) but theta == 90 exactly -> parallel (old rule said not)
    above = make_pose(((500.0, 300.0), (500.0, 500.0), (500.0, 700.0), (700.0, 700.0)))
    assert c.update(above, 1.2) == [Cue(1.2, "stand_up")]
    assert c.phase == "up"


# ----------------------------------------------------------------------------
# AC-33 lean boundary
# ----------------------------------------------------------------------------
def test_ac33_lean_exactly_at_limit_no_cue():
    c = SquatCoach()
    start_down(c, 0.9)
    for t in times(1.0, 2.0, 0.1):
        assert c.update(P(130, 45.0, None, "lo"), t) == [], t


def test_ac33_lean_just_over_limit_cues():
    c = SquatCoach()
    start_down(c, 0.9)
    got = []
    for t in times(1.0, 2.0, 0.1):
        got += [(e.t, e.kind) for e in c.update(P(130, 45.1), t)]
    assert got == [(1.2, "chest_up")]


# ----------------------------------------------------------------------------
# AC-34 go-lower timer boundary
# ----------------------------------------------------------------------------
def test_ac34_go_lower_timer_boundary():
    c = SquatCoach()
    start_down(c, 1.0)
    assert c.update(P(130), 2.49) == []
    assert c.update(P(130), 2.50) == [Cue(2.5, "go_lower")]


# ----------------------------------------------------------------------------
# AC-35 / AC-36 / AC-37 skipped frames
# ----------------------------------------------------------------------------
def test_ac35_skipped_frames_do_not_fire_timers():
    c = SquatCoach()
    start_down(c, 1.0)
    assert c.update(SKIPPED(), 2.6) == []
    assert c.update(SKIPPED(), 2.65) == []
    assert c.phase == "down"
    assert c.update(P(130), 2.7) == [Cue(2.7, "go_lower")]


def test_ac35_none_frames_also_skipped():
    c = SquatCoach()
    start_down(c, 1.0)
    assert c.update(None, 2.6) == []
    assert c.update(None, 2.65) == []
    assert c.update(P(130), 2.7) == [Cue(2.7, "go_lower")]


def test_ac35_skipped_frame_never_changes_phase_or_emits():
    c = SquatCoach()
    start_down(c, 1.0)
    assert c.update(SKIPPED(), 1.1) == []
    assert c.phase == "down"
    assert c.update(P(90, 0, True), 1.2) == [Cue(1.2, "stand_up")]
    assert c.update(SKIPPED(), 1.3) == []
    assert c.update(None, 1.4) == []
    assert c.phase == "up"
    assert c.reps == 0


def test_ac36_skipped_frame_does_not_break_lean_run():
    c = SquatCoach()
    start_down(c, 0.5)
    assert c.update(P(130, 50), 1.0) == []
    assert c.update(None, 1.1) == []
    assert c.update(P(130, 50), 1.2) == [Cue(1.2, "chest_up")]


def test_ac36_skipped_frame_does_not_start_lean_run():
    c = SquatCoach()
    start_down(c, 0.5)
    assert c.update(None, 1.0) == []
    assert c.update(P(130, 50), 1.1) == []
    assert c.update(P(130, 50), 1.2) == []
    assert c.update(P(130, 50), 1.3) == [Cue(1.3, "chest_up")]


def test_ac37_lean_run_resets():
    c = SquatCoach()
    start_down(c, 0.5)
    assert c.update(P(130, 50), 1.0) == []
    assert c.update(P(130, 50), 1.1) == []
    assert c.update(P(130, 40), 1.15) == []
    assert c.update(P(130, 50), 1.2) == []
    assert c.update(P(130, 50), 1.35) == []
    assert c.update(P(130, 50), 1.4) == [Cue(1.4, "chest_up")]


def test_contract_lean_run_resets_when_phase_leaves_down_up():
    c = SquatCoach()
    start_down(c, 0.5)
    assert c.update(P(130, 50), 1.0) == []
    assert c.update(P(165, 50), 1.1) == []  # T6 -> top (lean run must reset)
    assert c.phase == "top"
    assert c.update(P(140, 50), 1.15) == [Cue(1.15, "go_lower")]  # new descent, no chest_up
    assert c.update(P(130, 50), 1.2) == []
    assert c.update(P(130, 50), 1.3) == []
    assert c.update(P(130, 50), 1.35) == [Cue(1.35, "chest_up")]


# ----------------------------------------------------------------------------
# AC-38
# ----------------------------------------------------------------------------
def test_ac38_equal_timestamps_allowed():
    c = SquatCoach()
    assert c.update(None, 1.0) == []
    assert c.update(None, 1.0) == []
    assert c.update(STAND(), 1.0) == []
    assert c.update(STAND(), 1.0) == []


def test_ac38_equal_timestamps_with_state_change():
    c = SquatCoach()
    assert c.update(P(140), 1.0) == [SetStarted(1.0), Cue(1.0, "go_lower")]
    assert c.update(P(90, 0, True), 1.0) == [Cue(1.0, "stand_up")]


# ----------------------------------------------------------------------------
# AC-39 / AC-40 / AC-41
# ----------------------------------------------------------------------------
def test_ac39_starting_mid_squat():
    c = SquatCoach()
    assert c.update(P(90, 0, True), 0.0) == [SetStarted(0.0), Cue(0.0, "go_lower")]
    assert c.phase == "down"
    assert c.update(P(90, 0, True), 0.1) == [Cue(0.1, "stand_up")]
    assert c.phase == "up"


def test_ac40_only_none_poses():
    c = SquatCoach()
    for t in times(0.0, 30.0, 0.5):
        assert c.update(None, t) == []
        assert c.phase == "idle"
    assert c.reps == 0


def test_ac41_events_frozen():
    cue = Cue(1.0, "go_lower")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cue.kind = "chest_up"
    rep = RepCompleted(2.0, 1, 90.0, 20.0, 1.5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        rep.rep = 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        SetStarted(1.0).t = 2.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        SetEnded(1.0, 1).reps = 2


def test_contract_event_fields_and_equality():
    assert SetStarted(0.5) == SetStarted(t=0.5)
    assert SetEnded(7.0, 1) == SetEnded(t=7.0, reps=1)
    assert Cue(1.0, "go_lower") == Cue(t=1.0, kind="go_lower")
    r = RepCompleted(2.0, 1, 90.0, 20.0, 1.5)
    assert (r.t, r.rep, r.min_knee_angle, r.max_torso_angle, r.duration_s) == (2.0, 1, 90.0, 20.0, 1.5)
    assert [f.name for f in dataclasses.fields(RepCompleted)] == [
        "t", "rep", "min_knee_angle", "max_torso_angle", "duration_s"]
    assert dataclasses.is_dataclass(SquatConfig)


def test_contract_rep_metrics_over_rep_frames():
    """min_knee_angle / max_torso_angle are minima/maxima over the rep's frames."""
    c = SquatCoach()
    c.update(P(140, 10), 1.0)
    c.update(P(100, 35), 1.5)
    c.update(P(85, 25, True), 2.0)
    c.update(P(120, 40), 2.5)
    ev = c.update(P(180, 5), 3.0)
    assert len(ev) == 2
    assert ev[0] == Cue(3.0, "rep_1")
    assert_rep(ev[1], 3.0, 1, 85, 40, 2.0)


def test_contract_rep_metrics_ignore_skipped_frames():
    c = SquatCoach()
    c.update(P(140, 10), 1.0)
    c.update(P(90, 30, True), 1.5)
    c.update(SKIPPED(), 1.8)
    c.update(None, 1.9)
    ev = c.update(P(180, 10), 2.5)
    assert ev[0] == Cue(2.5, "rep_1")
    assert_rep(ev[1], 2.5, 1, 90, 30, 1.5)


def test_contract_rep_duration_uses_descent_start_of_that_rep():
    c = SquatCoach()
    do_rep(c, 0.5)
    e = do_rep(c, 4.0)  # second descent from top at t=4.0
    assert e[3][0] == Cue(5.5, "rep_2")
    assert_rep(e[3][1], 5.5, 2, 90, 20, 1.5)


def test_contract_reps_resets_at_set_started():
    c = _after_rep_at_2()
    assert c.reps == 1
    c.update(None, 7.0)
    assert c.reps == 1
    c.update(P(140), 8.0)
    assert c.reps == 0
