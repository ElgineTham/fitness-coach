"""Black-box tests for specs/ui-app.md (test_ui_NN_* = UI-NN of that spec).

The implementation modules (fitness_coach.ui.*, fitness_coach.app, events.Gauge) are imported lazily so that
this file always collects, even while the implementation does not exist yet.
"""
import dataclasses
import importlib
import itertools
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

from conftest import ROOT
from fitness_coach.events import Cue, SetEnded, SetStarted
from fitness_coach.pose import KEYPOINT_NAMES, Keypoint, Pose
from fitness_coach.pushup import PushupRepCompleted
from fitness_coach.situp import SitupRepCompleted
from fitness_coach.squat import RepCompleted, SquatCoach, SquatConfig
from fitness_coach.plank import PlankCoach, PlankHoldEnded, PlankHoldStarted

import test_plank as TPL
import test_pushup as TPU
import test_situp as TSU
import test_squat as TSQ


def view_mod():
    return importlib.import_module("fitness_coach.ui.view")


def layout_mod():
    return importlib.import_module("fitness_coach.ui.layout")


def render_mod():
    return importlib.import_module("fitness_coach.ui.render")


def Gauge(*a, **k):
    return importlib.import_module("fitness_coach.events").Gauge(*a, **k)


# =============================================================================
# Gauge and coaches (UI-1 .. UI-5)
# =============================================================================
def sq_coach():
    return SquatCoach(SquatConfig())


def test_ui_01_new_coaches_have_gauge_without_value():
    sq, pu, su = sq_coach(), TPU.coach(), TSU.coach()
    g = sq.gauge
    assert g == Gauge("KNEE", None, SquatConfig().parallel_knee_angle, 170.0, 60.0)
    assert sq.gauge.value is None and sq.gauge.target == 90
    g = pu.gauge
    assert g.label == "ELBOW" and g.value is None and (g.start, g.goal) == (170.0, 60.0)
    g = su.gauge
    assert g.label == "HIP" and g.value is None and (g.start, g.goal) == (170.0, 50.0)


def test_ui_01_targets_come_from_config():
    from fitness_coach.pushup import PushupConfig
    from fitness_coach.situp import SitupConfig

    pu = TPU.PushupCoach(PushupConfig(smoothing_frames=1))
    assert pu.gauge.target == PushupConfig().bottom_elbow_angle
    su = TSU.SitupCoach(SitupConfig(smoothing_frames=1))
    assert su.gauge.target == SitupConfig().top_hip_angle
    sq = SquatCoach(SquatConfig())
    assert sq.gauge.target == SquatConfig().parallel_knee_angle


def test_ui_01_plank_gauge_is_none():
    assert PlankCoach().gauge is None


def test_ui_01_gauge_is_read_only():
    for c in (sq_coach(), TPU.coach(), TSU.coach(), PlankCoach()):
        with pytest.raises(AttributeError):
            c.gauge = None


def test_ui_02_squat_gauge_raw_value_and_reached():
    c = sq_coach()
    c.update(TSQ.P(120), 0.5)
    c.update(TSQ.P(85), 1.0)
    g = c.gauge
    assert g.label == "KNEE"
    assert g.value == pytest.approx(85, abs=1e-6)
    assert g.reached is True
    assert g.target == 90
    assert g.fraction == pytest.approx((170 - 85) / 110, abs=1e-6)


def test_ui_02_squat_gauge_not_reached_at_95():
    c = sq_coach()
    c.update(TSQ.P(120), 0.5)
    c.update(TSQ.P(95), 1.0)
    assert c.gauge.value == pytest.approx(95, abs=1e-6)
    assert c.gauge.reached is False


def test_ui_02_squat_gauge_is_raw_not_smoothed():
    c = sq_coach()
    for i, th in enumerate([140, 140, 140, 100]):
        c.update(TSQ.P(th), 0.5 + 0.1 * i)
    assert c.gauge.value == pytest.approx(100, abs=1e-6)


def test_ui_03_pushup_gauge_is_smoothed():
    c = TPU.coach(smoothing_frames=3)
    c.update(TPU.PU(100), 0.5)
    c.update(TPU.PU(100), 0.6)
    c.update(TPU.PU(170), 0.7)
    assert c.gauge.label == "ELBOW"
    assert c.gauge.value == pytest.approx(100, abs=1e-6)


def test_ui_03_situp_gauge_value_and_reached():
    c = TSU.coach(smoothing_frames=1)
    c.update(TSU.SU(95), 0.5)
    c.update(TSU.SU(65), 1.0)
    assert c.gauge.label == "HIP"
    assert c.gauge.value == pytest.approx(65, abs=1e-6)
    assert c.gauge.reached is True
    assert c.gauge.fraction == pytest.approx((170 - 65) / 120, abs=1e-6)


def test_ui_04_fraction_clamps_and_none():
    assert Gauge("KNEE", 200.0, 90.0, 170.0, 60.0).fraction == 0.0
    assert Gauge("KNEE", 40.0, 90.0, 170.0, 60.0).fraction == 1.0
    assert Gauge("KNEE", None, 90.0, 170.0, 60.0).fraction is None
    assert Gauge("KNEE", 170.0, 90.0, 170.0, 60.0).fraction == 0.0
    assert Gauge("KNEE", 60.0, 90.0, 170.0, 60.0).fraction == 1.0
    assert Gauge("HIP", 110.0, 70.0, 170.0, 50.0).fraction == pytest.approx(0.5)


def test_ui_04_reached_boundary_and_none():
    assert Gauge("KNEE", 90.0, 90.0, 170.0, 60.0).reached is True
    assert Gauge("KNEE", 90.0 + 1e-10, 90.0, 170.0, 60.0).reached is True
    assert Gauge("KNEE", 90.001, 90.0, 170.0, 60.0).reached is False
    assert Gauge("KNEE", None, 90.0, 170.0, 60.0).reached is False


def test_ui_04_gauge_is_frozen_dataclass():
    g = Gauge("KNEE", 100.0, 90.0, 170.0, 60.0)
    assert dataclasses.is_dataclass(g)
    with pytest.raises(dataclasses.FrozenInstanceError):
        g.value = 1.0
    assert g == Gauge(label="KNEE", value=100.0, target=90.0, start=170.0, goal=60.0)


def test_ui_04_skipped_frame_leaves_value_unchanged():
    c = sq_coach()
    c.update(TSQ.P(120), 0.5)
    c.update(TSQ.P(100), 1.0)
    before = c.gauge
    c.update(TSQ.SKIPPED(), 1.5)
    assert c.gauge == before
    assert c.gauge.value == pytest.approx(100, abs=1e-6)
    c.update(None, 2.0)
    assert c.gauge.value == pytest.approx(100, abs=1e-6)


def test_ui_04_pushup_and_situp_skipped_frames_unchanged():
    c = TPU.coach()
    c.update(TPU.PU(100), 0.5)
    c.update(TPU.NOVIS(), 1.0)
    assert c.gauge.value == pytest.approx(100, abs=1e-6)
    s = TSU.coach()
    s.update(TSU.SU(95), 0.5)
    s.update(TSU.SU(95, hidden=("left_knee",)), 1.0)
    assert s.gauge.value == pytest.approx(95, abs=1e-6)


def _run(c, seq, read):
    out = []
    for p, t in seq:
        out.append(c.update(p, t))
        if read:
            g = c.gauge
            _ = (g.value if g is not None else None)
    return out


def test_ui_05_squat_events_unchanged_by_gauge_reads():
    seq = [(TSQ.P(140, 20), 0.5), (TSQ.P(90, 20, True), 1.0), (TSQ.P(120, 20), 1.5), (TSQ.P(180, 20), 2.0),
           (TSQ.P(140, 60), 3.0), (TSQ.P(85, 60, True), 3.5), (TSQ.P(180, 0), 4.0), (None, 20.0)]
    a, b = sq_coach(), sq_coach()
    assert _run(a, seq, False) == _run(b, seq, True)
    assert (a.phase, a.reps) == (b.phase, b.reps)


def test_ui_05_pushup_events_unchanged_by_gauge_reads():
    seq = [(TPU.PU(100), 0.5), (TPU.PU(85), 1.0), (TPU.PU(110), 1.3), (TPU.PU(TPU.TOP), 1.6), (None, 30.0)]
    a, b = TPU.coach(), TPU.coach()
    assert _run(a, seq, False) == _run(b, seq, True)
    assert (a.phase, a.reps) == (b.phase, b.reps)


def test_ui_05_situp_events_unchanged_by_gauge_reads():
    seq = [(TSU.SU(140), 0.0), (TSU.SU(95), 0.5), (TSU.SU(65), 1.0), (TSU.SU(120), 1.6), (None, 30.0)]
    a, b = TSU.coach(), TSU.coach()
    assert _run(a, seq, False) == _run(b, seq, True)
    assert (a.phase, a.reps) == (b.phase, b.reps)


def test_ui_05_plank_events_unchanged_by_gauge_reads():
    seq = [(TPL.IN(), 0.5), (TPL.IN(), 1.0), (TPL.IN(), 11.0), (TPL.OUT(), 12.0), (None, 20.0)]
    a, b = PlankCoach(), PlankCoach()
    assert _run(a, seq, False) == _run(b, seq, True)
    assert (a.phase, a.hold_seconds) == (b.phase, b.hold_seconds)


# =============================================================================
# View logic (UI-6 .. UI-13)
# =============================================================================
class FakeCoach:
    def __init__(self, phase="idle", reps=0, gauge=None, hold_seconds=0.0):
        self.phase, self.reps, self.gauge, self.hold_seconds = phase, reps, gauge, hold_seconds


def tracker(name):
    return view_mod().ViewTracker(name)


def banner(kind, text, icon):
    return view_mod().Banner(kind, text, icon)


def sq_rep(t, rep, ang=88.0):
    return RepCompleted(t=t, rep=rep, min_knee_angle=ang, max_torso_angle=20.0, duration_s=2.0)


def pu_rep(t, rep, ang=88.0):
    return PushupRepCompleted(t=t, rep=rep, min_elbow_angle=ang, max_abs_hip_deviation=1.0, duration_s=2.0)


def su_rep(t, rep, ang=65.0):
    return SitupRepCompleted(t=t, rep=rep, min_hip_angle=ang, duration_s=2.0)


GUIDANCE = [
    ("squat", "down", ("guide", "LOWER", "arrow_down")),
    ("squat", "up", ("guide", "UP", "arrow_up")),
    ("squat", "top", ("info", "READY", None)),
    ("squat", "idle", ("info", "GET INTO POSITION", None)),
    ("pushup", "down", ("guide", "LOWER", "arrow_down")),
    ("pushup", "up", ("guide", "UP", "arrow_up")),
    ("pushup", "top", ("info", "READY", None)),
    ("pushup", "idle", ("info", "GET INTO PLANK POSITION", None)),
    ("situp", "rising", ("guide", "UP", "curl_up")),
    ("situp", "up", ("guide", "LIE BACK", "arrow_down")),
    ("situp", "rest", ("info", "READY", None)),
    ("situp", "idle", ("info", "LIE DOWN, KNEES BENT", None)),
    ("plank", "holding", ("info", "HOLD", None)),
    ("plank", "idle", ("info", "GET INTO A FOREARM PLANK", None)),
]


@pytest.mark.parametrize("name,phase,expected", GUIDANCE)
def test_ui_06_phase_guidance(name, phase, expected):
    tr = tracker(name)
    c = FakeCoach(phase=phase, hold_seconds=5.0)
    tr.feed([], c, 0.0, True)
    s = tr.state(c, 0.0)
    assert s.banner == banner(*expected)
    assert s.chip is None
    assert s.phase == phase
    assert s.rep_flash is False
    assert s.summary is None
    s2 = tr.state(c, 500.0)
    assert s2.banner == banner(*expected)


def test_ui_06_display_names_and_constants():
    v = view_mod()
    assert v.DISPLAY_NAME == {"squat": "SQUAT", "pushup": "PUSH-UP", "situp": "SIT-UP", "plank": "PLANK"}
    assert (v.REP_BANNER_S, v.REP_FLASH_S, v.WARN_BANNER_S, v.CALLOUT_BANNER_S) == (1.2, 0.6, 1.5, 1.5)
    for name, disp in v.DISPLAY_NAME.items():
        tr = tracker(name)
        c = FakeCoach(phase="idle")
        tr.feed([], c, 0.0, True)
        assert tr.state(c, 0.0).exercise == disp


def test_ui_06_banner_viewstate_summary_frozen():
    v = view_mod()
    b = v.Banner("info", "READY", None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.text = "x"
    tr = tracker("squat")
    c = FakeCoach(phase="idle")
    tr.feed([], c, 0.0, True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        tr.state(c, 0.0).reps = 5
    s = v.Summary("SQUAT", 1, None, 80.0, "KNEE", {})
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.reps = 3


def test_ui_07_rep_banner_and_flash_timing():
    tr = tracker("squat")
    c = FakeCoach(phase="up", reps=3)
    tr.feed([Cue(10.0, "rep_3"), sq_rep(10.0, 3)], c, 10.0, True)
    ok = banner("success", "REP 3", "check")
    assert tr.state(c, 10.0).banner == ok
    assert tr.state(c, 11.2).banner == ok
    assert tr.state(c, 11.21).banner == banner("guide", "UP", "arrow_up")
    assert tr.state(c, 10.6).rep_flash is True
    assert tr.state(c, 10.61).rep_flash is False
    assert tr.state(c, 10.0).rep_flash is True
    assert tr.state(c, 9.99).rep_flash is False  # not yet happened (0 <= t - t_event)
    assert tr.state(c, 9.99).banner == banner("guide", "UP", "arrow_up")
    assert tr.state(c, 10.0).chip is None


@pytest.mark.parametrize("name,mk", [("pushup", pu_rep), ("situp", su_rep), ("squat", sq_rep)])
def test_ui_07_rep_banner_all_rep_event_types(name, mk):
    tr = tracker(name)
    c = FakeCoach(phase="idle", reps=2)
    tr.feed([mk(4.0, 2)], c, 4.0, True)
    assert tr.state(c, 4.5).banner == banner("success", "REP 2", "check")
    assert tr.state(c, 4.5).rep_flash is True
    assert tr.state(c, 5.3).banner.kind == "info"
    assert tr.state(c, 5.3).rep_flash is False


def test_ui_07_latest_rep_wins():
    tr = tracker("squat")
    c = FakeCoach(phase="down", reps=2)
    tr.feed([sq_rep(1.0, 1)], c, 1.0, True)
    tr.feed([sq_rep(2.0, 2)], c, 2.0, True)
    assert tr.state(c, 2.5).banner == banner("success", "REP 2", "check")
    assert tr.state(c, 3.2).banner == banner("success", "REP 2", "check")
    assert tr.state(c, 3.3).banner == banner("guide", "LOWER", "arrow_down")


def test_ui_08_warning_banner_and_chip():
    tr = tracker("pushup")
    c = FakeCoach(phase="down")
    tr.feed([Cue(5.0, "hips_down")], c, 5.0, True)
    w = banner("warn", "HIPS DOWN", "warning_down")
    for t in (5.0, 5.5, 6.5):
        s = tr.state(c, t)
        assert s.banner == w
        assert s.chip == "LOWER"
    s = tr.state(c, 6.51)
    assert s.banner == banner("guide", "LOWER", "arrow_down")
    assert s.chip is None
    assert tr.state(c, 4.99).banner == banner("guide", "LOWER", "arrow_down")


@pytest.mark.parametrize("kind,text,icon", [
    ("chest_up", "CHEST UP", "warning_up"), ("hips_rising", None, "warning_up"),
    ("hips_up", "HIPS UP", "warning_up"), ("hips_down", "HIPS DOWN", "warning_down"),
])
def test_ui_08_warning_icons_by_cue_kind(kind, text, icon):
    from fitness_coach.events import ALL_CUE_TEXT

    tr = tracker("squat")
    c = FakeCoach(phase="up")
    tr.feed([Cue(1.0, kind)], c, 1.0, True)
    b = tr.state(c, 1.2).banner
    assert b == banner("warn", ALL_CUE_TEXT[kind].upper(), icon)
    if text:
        assert b.text == text
    assert tr.state(c, 1.2).chip == "UP"


def test_ui_08_chip_none_when_guidance_is_info():
    tr = tracker("pushup")
    c = FakeCoach(phase="idle")
    tr.feed([Cue(1.0, "hips_up")], c, 1.0, True)
    s = tr.state(c, 1.1)
    assert s.banner == banner("warn", "HIPS UP", "warning_up")
    assert s.chip is None


def test_ui_08_most_recent_form_cue_wins():
    tr = tracker("squat")
    c = FakeCoach(phase="up")
    tr.feed([Cue(1.0, "chest_up")], c, 1.0, True)
    tr.feed([Cue(1.5, "hips_rising")], c, 1.5, True)
    from fitness_coach.events import ALL_CUE_TEXT

    assert tr.state(c, 2.0).banner.text == ALL_CUE_TEXT["hips_rising"].upper()
    assert tr.state(c, 2.9).banner.text == ALL_CUE_TEXT["hips_rising"].upper()
    assert tr.state(c, 3.1).banner.kind == "guide"


def test_ui_08_non_form_cues_do_not_warn():
    tr = tracker("squat")
    c = FakeCoach(phase="down")
    tr.feed([Cue(1.0, "go_lower"), Cue(1.0, "stand_up")], c, 1.0, True)
    assert tr.state(c, 1.1).banner == banner("guide", "LOWER", "arrow_down")
    assert tr.state(c, 1.1).chip is None


def test_ui_09_rep_beats_later_warning():
    tr = tracker("pushup")
    c = FakeCoach(phase="down", reps=1)
    tr.feed([pu_rep(10.0, 1)], c, 10.0, True)
    tr.feed([Cue(10.5, "hips_down")], c, 10.5, True)
    rep = banner("success", "REP 1", "check")
    warn = banner("warn", "HIPS DOWN", "warning_down")
    assert tr.state(c, 10.5).banner == rep
    assert tr.state(c, 11.2).banner == rep
    assert tr.state(c, 11.21).banner == warn
    assert tr.state(c, 11.21).chip == "LOWER"
    assert tr.state(c, 12.0).banner == warn
    s = tr.state(c, 12.01)
    assert s.banner == banner("guide", "LOWER", "arrow_down") and s.chip is None


def test_ui_10_plank_hold_and_next_callout():
    tr = tracker("plank")
    c = FakeCoach(phase="holding", hold_seconds=42.3)
    tr.feed([], c, 0.0, True)
    s = tr.state(c, 0.0)
    assert s.hold_s == 42.3 and s.next_callout_s == 50
    assert s.reps is None
    c.hold_seconds = 40.0
    s = tr.state(c, 0.0)
    assert s.hold_s == 40.0 and s.next_callout_s == 50
    c.hold_seconds = 39.99
    assert tr.state(c, 0.0).next_callout_s == 40
    c.hold_seconds = 0.0
    assert tr.state(c, 0.0).next_callout_s == 10
    c.hold_seconds = 295.0
    assert tr.state(c, 0.0).next_callout_s == 300
    c.hold_seconds = 300.5
    s = tr.state(c, 0.0)
    assert s.next_callout_s is None and s.hold_s == 300.5
    c.hold_seconds = 400.0
    assert tr.state(c, 0.0).next_callout_s is None


def test_ui_10_plank_idle_has_no_hold_fields():
    tr = tracker("plank")
    c = FakeCoach(phase="idle", hold_seconds=0.0)
    tr.feed([], c, 0.0, True)
    s = tr.state(c, 0.0)
    assert s.hold_s is None and s.next_callout_s is None
    c.hold_seconds = 12.0  # stale value while not holding must not leak
    s = tr.state(c, 0.0)
    assert s.hold_s is None and s.next_callout_s is None


def test_ui_10_plank_callout_banner_one_and_a_half_seconds():
    tr = tracker("plank")
    c = FakeCoach(phase="holding", hold_seconds=40.0)
    tr.feed([Cue(100.0, "hold_40")], c, 100.0, True)
    ok = banner("success", "FORTY SECONDS", "check")
    assert tr.state(c, 100.0).banner == ok
    assert tr.state(c, 101.5).banner == ok
    assert tr.state(c, 101.51).banner == banner("info", "HOLD", None)
    assert tr.state(c, 99.9).banner == banner("info", "HOLD", None)
    assert tr.state(c, 100.0).rep_flash is False


def test_ui_10_callout_text_uses_all_cue_text():
    from fitness_coach.events import ALL_CUE_TEXT

    tr = tracker("plank")
    c = FakeCoach(phase="holding", hold_seconds=60.0)
    tr.feed([Cue(1.0, "hold_60")], c, 1.0, True)
    assert tr.state(c, 1.1).banner == banner("success", ALL_CUE_TEXT["hold_60"].upper(), "check")
    assert tr.state(c, 1.1).banner.text == "ONE MINUTE"


def test_ui_10_rep_beats_callout_and_callout_beats_warning():
    tr = tracker("squat")
    c = FakeCoach(phase="up", reps=1)
    tr.feed([Cue(1.0, "chest_up"), Cue(1.0, "hold_10")], c, 1.0, True)
    assert tr.state(c, 1.1).banner == banner("success", "TEN SECONDS", "check")
    tr.feed([sq_rep(1.05, 1)], c, 1.05, True)
    assert tr.state(c, 1.1).banner == banner("success", "REP 1", "check")


def test_ui_11_squat_summary():
    tr = tracker("squat")
    c = FakeCoach(phase="idle", reps=0)
    tr.feed([SetStarted(1.0), Cue(1.0, "go_lower")], c, 1.0, True)
    tr.feed([Cue(2.0, "chest_up")], c, 2.0, True)
    tr.feed([Cue(2.5, "rep_1"), sq_rep(2.5, 1, 88.0)], c, 2.5, True)
    tr.feed([Cue(3.0, "chest_up"), Cue(3.0, "hips_rising")], c, 3.0, True)
    tr.feed([Cue(4.0, "rep_2"), sq_rep(4.0, 2, 84.0)], c, 4.0, True)
    assert tr.state(c, 4.0).summary is None
    tr.feed([SetEnded(10.0, 2)], c, 10.0, True)
    S = view_mod().Summary
    expected = S("SQUAT", 2, None, 84, "KNEE", {"chest_up": 2, "hips_rising": 1})
    assert tr.state(c, 10.0).summary == expected
    assert tr.state(c, 200.0).summary == expected
    s = tr.state(c, 10.0).summary
    assert s.cue_counts == {"chest_up": 2, "hips_rising": 1}
    assert s.best_angle == 84 and s.best_label == "KNEE" and s.reps == 2 and s.hold_s is None
    tr.feed([SetStarted(20.0), Cue(20.0, "go_lower")], c, 20.0, True)
    assert tr.state(c, 20.0).summary is None


def test_ui_11_next_set_counts_start_fresh():
    tr = tracker("squat")
    c = FakeCoach(phase="down")
    tr.feed([SetStarted(1.0), Cue(1.0, "chest_up"), sq_rep(2.0, 1, 80.0), SetEnded(5.0, 1)], c, 5.0, True)
    tr.feed([SetStarted(10.0), sq_rep(11.0, 1, 90.0), SetEnded(15.0, 1)], c, 15.0, True)
    s = tr.state(c, 16.0).summary
    assert s == view_mod().Summary("SQUAT", 1, None, 90, "KNEE", {})


def test_ui_11_summary_without_reps_has_no_best_angle():
    tr = tracker("squat")
    c = FakeCoach(phase="idle")
    tr.feed([SetStarted(1.0), Cue(1.5, "hips_rising"), SetEnded(5.0, 0)], c, 5.0, True)
    s = tr.state(c, 5.0).summary
    assert s.reps == 0 and s.best_angle is None
    assert s.cue_counts == {"hips_rising": 1}


def test_ui_11_pushup_and_situp_summary_labels():
    S = view_mod().Summary
    tr = tracker("pushup")
    c = FakeCoach(phase="idle")
    tr.feed([SetStarted(1.0), pu_rep(2.0, 1, 80.0), Cue(2.5, "hips_down"), pu_rep(3.0, 2, 70.0),
             SetEnded(9.0, 2)], c, 9.0, True)
    assert tr.state(c, 9.0).summary == S("PUSH-UP", 2, None, 70.0, "ELBOW", {"hips_down": 1})
    tr = tracker("situp")
    tr.feed([SetStarted(1.0), su_rep(2.0, 1, 60.0), su_rep(3.0, 2, 66.0), SetEnded(9.0, 2)], c, 9.0, True)
    assert tr.state(c, 9.0).summary == S("SIT-UP", 2, None, 60.0, "HIP", {})


def test_ui_12_plank_summary():
    tr = tracker("plank")
    c = FakeCoach(phase="holding", hold_seconds=30.0)
    tr.feed([PlankHoldStarted(1.0, 0.5), Cue(1.0, "hold_start")], c, 1.0, True)
    tr.feed([Cue(20.0, "hips_up")], c, 20.0, True)
    assert tr.state(c, 20.0).summary is None
    c.phase = "idle"
    tr.feed([PlankHoldEnded(43.0, 42.0)], c, 43.0, True)
    exp = view_mod().Summary("PLANK", None, 42.0, None, None, {"hips_up": 1})
    assert tr.state(c, 43.0).summary == exp
    tr.feed([PlankHoldStarted(60.0, 59.5)], c, 60.0, True)
    assert tr.state(c, 60.0).summary is None


def test_ui_12_plank_summary_excludes_hold_callout_cues():
    tr = tracker("plank")
    c = FakeCoach(phase="holding", hold_seconds=12.0)
    tr.feed([PlankHoldStarted(1.0, 0.5), Cue(11.0, "hold_10"), PlankHoldEnded(13.0, 12.0)], c, 13.0, True)
    assert tr.state(c, 13.0).summary.cue_counts == {}


def test_ui_13_reps_and_tracking_and_errors():
    tr = tracker("squat")
    c = FakeCoach(phase="down", reps=7)
    tr.feed([], c, 0.0, True)
    assert tr.state(c, 0.0).reps == 7 and tr.state(c, 0.0).tracking is True
    tr.feed([], c, 0.1, False)
    assert tr.state(c, 0.1).tracking is False
    tr.feed([], c, 0.2, True)
    assert tr.state(c, 0.2).tracking is True
    c.reps = 8
    assert tr.state(c, 0.2).reps == 8
    pl = tracker("plank")
    pc = FakeCoach(phase="idle", reps=0)
    pl.feed([], pc, 0.0, False)
    assert pl.state(pc, 0.0).reps is None
    for n in ("pushup", "situp"):
        t2 = tracker(n)
        cc = FakeCoach(phase="idle", reps=4)
        t2.feed([], cc, 0.0, True)
        assert t2.state(cc, 0.0).reps == 4


def test_ui_13_unknown_coach_raises_value_error():
    with pytest.raises(ValueError):
        view_mod().ViewTracker("yoga")


def test_ui_13_state_is_pure_and_passes_gauge_through():
    g = Gauge("KNEE", 100.0, 90.0, 170.0, 60.0)
    tr = tracker("squat")
    c = FakeCoach(phase="down", reps=1, gauge=g)
    tr.feed([sq_rep(1.0, 1)], c, 1.0, True)
    a, b = tr.state(c, 1.5), tr.state(c, 1.5)
    assert a == b
    assert a.gauge == g
    assert tr.state(c, 0.5).banner.kind == "guide"  # querying an earlier time after a later one is fine
    assert tr.state(c, 1.5) == a


def test_ui_13_real_coach_integration():
    c = sq_coach()
    tr = tracker("squat")
    for p, t in [(TSQ.P(140, 20), 0.5), (TSQ.P(90, 20, True), 1.0), (TSQ.P(120, 20), 1.5), (TSQ.P(180, 20), 2.0)]:
        ev = c.update(p, t)
        tr.feed(ev, c, t, p is not None)
    s = tr.state(c, 2.0)
    assert s.reps == c.reps == 1
    assert s.gauge == c.gauge
    assert s.banner == banner("success", "REP 1", "check")


# =============================================================================
# Layout (UI-14 .. UI-17)
# =============================================================================
SIZES = [(1280, 720), (1920, 1080), (1440, 900), (800, 600), (1080, 1920), (720, 1280)]
FRAMES = [(1080, 1920), (1920, 1080)]
RECTS = ["header", "footer", "video", "banner", "chip", "rep_card", "gauge", "timer", "summary"]


def overlap(a, b):
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def check_invariants(W, H, fw, fh):
    lay = layout_mod().workout_layout(W, H, fw, fh)
    for n in RECTS:
        r = getattr(lay, n)
        assert all(isinstance(v, int) for v in (r.x0, r.y0, r.x1, r.y1)), n
        assert r.x0 < r.x1 and r.y0 < r.y1, n
        assert 0 <= r.x0 and r.x1 <= W and 0 <= r.y0 and r.y1 <= H, f"{n} outside window"
    assert not overlap(lay.header, lay.footer)
    assert not overlap(lay.header, lay.video)
    assert not overlap(lay.footer, lay.video)
    m = min(W, H)
    assert lay.banner_font >= 0.09 * m
    assert lay.rep_font >= 0.18 * m
    assert lay.secondary_font >= 0.035 * m
    assert lay.tertiary_font >= 0.025 * m
    if W >= H:
        v = lay.video
        for n in ("banner", "chip", "rep_card", "gauge", "timer"):
            assert not overlap(getattr(lay, n), v), f"{n} overlaps video"
        names = ["banner", "chip", "rep_card", "gauge", "timer"]
        for a, b in itertools.combinations(names, 2):
            if {a, b} == {"banner", "timer"}:
                continue
            assert not overlap(getattr(lay, a), getattr(lay, b)), f"{a} overlaps {b}"
    return lay


@pytest.mark.parametrize("fw,fh", FRAMES)
@pytest.mark.parametrize("W,H", SIZES)
def test_ui_14_layout_invariants(W, H, fw, fh):
    check_invariants(W, H, fw, fh)


@pytest.mark.parametrize("W,H", SIZES)
def test_ui_14_video_aspect_and_fit(W, H):
    for fw, fh in FRAMES:
        lay = layout_mod().workout_layout(W, H, fw, fh)
        v = lay.video
        vw, vh = v.x1 - v.x0, v.y1 - v.y0
        if W >= H:
            assert abs(vw - vh * fw / fh) <= 1.0
            assert abs(v.x0 - (W - v.x1)) <= 1
        assert vw <= W and vh <= H


@pytest.mark.parametrize("W,H", [(1280, 720), (1920, 1080), (1440, 900), (800, 600), (1366, 768), (320, 320)])
def test_ui_14_landscape_panels_at_least_18_percent(W, H):
    for fw, fh in FRAMES:
        lay = layout_mod().workout_layout(W, H, fw, fh)
        v = lay.video
        if W >= 400:
            assert v.x0 >= 0.18 * W - 1
            assert W - v.x1 >= 0.18 * W - 1
        for n in ("rep_card", "gauge"):
            assert getattr(lay, n).x1 <= v.x0
        for n in ("banner", "chip", "timer"):
            assert getattr(lay, n).x0 >= v.x1


def test_ui_14_fonts_are_numbers_and_ordered_sensibly():
    lay = layout_mod().workout_layout(1280, 720, 1080, 1920)
    for n in ("banner_font", "rep_font", "secondary_font", "tertiary_font"):
        assert getattr(lay, n) > 0
    assert lay.rep_font >= lay.secondary_font >= lay.tertiary_font


@pytest.mark.parametrize("W,H", [(320, 320), (320, 321), (321, 320), (400, 320), (320, 900), (3000, 320)])
def test_ui_14_extreme_but_legal_sizes_hold_invariants(W, H):
    for fw, fh in FRAMES + [(1, 1), (640, 480)]:
        check_invariants(W, H, fw, fh)


def test_ui_15_landscape_with_portrait_frame():
    W, H = 1280, 720
    lay = layout_mod().workout_layout(W, H, 1080, 1920)
    v = lay.video
    vw, vh = v.x1 - v.x0, v.y1 - v.y0
    assert abs(vw - vh * 1080 / 1920) <= 1.0
    assert abs(v.x0 - (W - v.x1)) <= 1  # centred
    assert lay.rep_card.x1 <= v.x0 and lay.gauge.x1 <= v.x0
    assert lay.banner.x0 >= v.x1 and lay.chip.x0 >= v.x1
    assert v.x0 >= 0.18 * W - 1
    assert W - v.x1 >= 0.18 * W - 1
    assert lay.rep_card.y1 <= lay.gauge.y0  # rep card above gauge
    assert lay.banner.y1 <= lay.chip.y0  # banner above chip
    assert lay.timer.x0 >= v.x1
    # as tall as possible between header and footer (not shrunk by the side-panel rule here)
    assert abs(v.y0 - lay.header.y1) <= 1
    assert abs(v.y1 - lay.footer.y0) <= 1
    # summary centred over the video
    s = lay.summary
    assert abs((s.x0 + s.x1) / 2 - (v.x0 + v.x1) / 2) <= 2
    assert abs((s.y0 + s.y1) / 2 - (v.y0 + v.y1) / 2) <= 2


def test_ui_15_wide_frame_is_shrunk_to_keep_panels():
    W, H = 1280, 720
    lay = layout_mod().workout_layout(W, H, 1920, 1080)
    v = lay.video
    assert v.x0 >= 0.18 * W - 1 and W - v.x1 >= 0.18 * W - 1
    assert abs((v.x1 - v.x0) - (v.y1 - v.y0) * 1920 / 1080) <= 1.0
    assert v.y1 - v.y0 < lay.footer.y0 - lay.header.y1  # shrunk below the full available height


def test_ui_15_portrait_window_video_between_header_and_footer():
    lay = layout_mod().workout_layout(1080, 1920, 1080, 1920)
    v = lay.video
    assert v.y0 >= lay.header.y1 and v.y1 <= lay.footer.y0
    assert lay.header.y0 == 0 and lay.footer.y1 == 1920
    assert lay.header.x0 == 0 and lay.header.x1 == 1080
    # mock-up fractions: banner near the top, rep card on the left, gauge below rep card, left column narrow
    assert lay.banner.y0 < 0.1 * 1920 + 60 and lay.banner.x1 - lay.banner.x0 >= 0.9 * 1080
    assert lay.rep_card.x0 < 0.05 * 1080 and lay.rep_card.y1 <= lay.gauge.y0
    assert lay.gauge.x1 <= 0.25 * 1080


def test_ui_16_layout_value_errors():
    wl = layout_mod().workout_layout
    with pytest.raises(ValueError):
        wl(319, 720, 1080, 1920)
    with pytest.raises(ValueError):
        wl(1280, 319, 1080, 1920)
    with pytest.raises(ValueError):
        wl(1280, 720, 0, 1920)
    with pytest.raises(ValueError):
        wl(1280, 720, 1080, 0)
    with pytest.raises(ValueError):
        wl(1280, 720, -5, 1920)
    wl(320, 320, 1, 1)  # boundary is legal


def test_ui_17_start_layout_tiles_landscape_and_portrait():
    L = layout_mod()
    for W, H in [(1280, 720), (1080, 1920)]:
        sl = L.start_layout(W, H, 4)
        assert len(sl.tiles) == 4
        for t in sl.tiles:
            assert t.x0 < t.x1 and t.y0 < t.y1
            assert 0 <= t.x0 and t.x1 <= W and 0 <= t.y0 and t.y1 <= H
        for a, b in itertools.combinations(sl.tiles, 2):
            assert not overlap(a, b)
        for n in ("title", "hint", "status"):
            assert hasattr(sl, n)
    land = L.start_layout(1280, 720, 4)
    assert len({(t.y0, t.y1) for t in land.tiles}) == 1  # one row
    xs = [t.x0 for t in land.tiles]
    assert xs == sorted(xs) and len(set(xs)) == 4
    port = L.start_layout(1080, 1920, 4)
    assert len({t.x0 for t in port.tiles}) == 2  # two columns
    assert len({t.y0 for t in port.tiles}) == 2


@pytest.mark.parametrize("W,H", [(1280, 720), (1080, 1920)])
def test_ui_17_tile_at(W, H):
    L = layout_mod()
    sl = L.start_layout(W, H, 4)
    for i, t in enumerate(sl.tiles):
        cx, cy = (t.x0 + t.x1) // 2, (t.y0 + t.y1) // 2
        assert L.tile_at(sl, cx, cy) == i
        for x, y in [(t.x0, t.y0), (t.x1, t.y1), (t.x0, t.y1), (t.x1, t.y0), (t.x0, cy), (t.x1, cy),
                     (cx, t.y0), (cx, t.y1)]:
            assert L.tile_at(sl, x, y) == i, (i, x, y)
        for x, y in [(t.x0 - 1, cy), (cx, t.y0 - 1), (cx, t.y1 + 1), (t.x1 + 1, cy)]:
            hit = L.tile_at(sl, x, y)
            if hit is not None:
                assert hit != i  # only a neighbouring tile may contain it
    # gaps: any point strictly between two horizontally adjacent tiles
    found_gap = False
    for a, b in itertools.permutations(range(4), 2):
        ta, tb = sl.tiles[a], sl.tiles[b]
        if ta.x1 + 1 < tb.x0 and ta.y0 == tb.y0:
            assert L.tile_at(sl, ta.x1 + 1, (ta.y0 + ta.y1) // 2) is None
            found_gap = True
    assert found_gap
    assert L.tile_at(sl, -1, -1) is None
    assert L.tile_at(sl, -10, (sl.tiles[0].y0 + sl.tiles[0].y1) // 2) is None
    assert L.tile_at(sl, (sl.tiles[0].x0 + sl.tiles[0].x1) // 2, -1) is None
    assert L.tile_at(sl, W + 1, H + 1) is None
    assert L.tile_at(sl, W + 100, 10) is None
    assert L.tile_at(sl, 0, 0) is None  # corner of the window lies in the margin


@pytest.mark.parametrize("n", [1, 2, 3, 5, 6])
def test_ui_17_other_tile_counts(n):
    L = layout_mod()
    for W, H in [(1280, 720), (1080, 1920)]:
        sl = L.start_layout(W, H, n)
        assert len(sl.tiles) == n
        for t in sl.tiles:
            assert 0 <= t.x0 < t.x1 <= W and 0 <= t.y0 < t.y1 <= H
        for a, b in itertools.combinations(sl.tiles, 2):
            assert not overlap(a, b)


# =============================================================================
# Render (UI-18 .. UI-22)
# =============================================================================
def make_frame(w, h):
    xs = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    ys = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    f = np.empty((h, w, 3), np.uint8)
    f[..., 0] = xs
    f[..., 1] = ys
    f[..., 2] = (xs.astype(np.int32) // 2 + ys.astype(np.int32) // 2).astype(np.uint8)
    return np.ascontiguousarray(f)


def make_pose_for(fw, fh):
    pts = {
        "left_shoulder": (0.45, 0.45), "left_hip": (0.50, 0.62), "left_knee": (0.58, 0.74),
        "left_ankle": (0.50, 0.90), "left_elbow": (0.40, 0.55), "left_wrist": (0.35, 0.65),
        "right_shoulder": (0.47, 0.45), "right_hip": (0.52, 0.62), "right_knee": (0.60, 0.74),
        "right_ankle": (0.52, 0.90), "nose": (0.44, 0.38),
    }
    kps = []
    for name in KEYPOINT_NAMES:
        fx, fy = pts.get(name, (0.5, 0.5))
        vis = name in pts
        kps.append(Keypoint(name=name, x=fx * fw, y=fy * fh, confidence=0.9 if vis else 0.1, visible=vis))
    return Pose(keypoints=tuple(kps), bbox=(0.3 * fw, 0.3 * fh, 0.7 * fw, 0.95 * fh), score=0.9,
                frame_width=fw, frame_height=fh)


def VS(**kw):
    V = view_mod()
    base = dict(exercise="SQUAT", phase="down", banner=V.Banner("guide", "LOWER", "arrow_down"), chip=None,
                reps=3, rep_flash=False, gauge=Gauge("KNEE", 120.0, 90.0, 170.0, 60.0), hold_s=None,
                next_callout_s=None, summary=None, tracking=True)
    base.update(kw)
    return V.ViewState(**base)


def summary_for(name):
    V = view_mod()
    if name == "plank":
        return V.Summary("PLANK", None, 42.0, None, None, {"hips_up": 1, "hips_down": 2})
    label = {"squat": "KNEE", "pushup": "ELBOW", "situp": "HIP"}[name]
    return V.Summary(V.DISPLAY_NAME[name], 12, None, 84.0, label, {"chest_up": 2, "hips_rising": 1})


BANNERS = [
    ("guide", "LOWER", "arrow_down"), ("guide", "UP", "arrow_up"), ("guide", "UP", "curl_up"),
    ("warn", "HIPS UP", "warning_up"), ("warn", "HIPS DOWN", "warning_down"),
    ("success", "REP 12", "check"), ("info", "GET INTO A FOREARM PLANK", None),
]
GAUGES = {
    "squat": [None, Gauge("KNEE", 120.0, 90.0, 170.0, 60.0), Gauge("KNEE", 85.0, 90.0, 170.0, 60.0),
              Gauge("KNEE", None, 90.0, 170.0, 60.0)],
    "pushup": [None, Gauge("ELBOW", 120.0, 90.0, 170.0, 60.0), Gauge("ELBOW", 80.0, 90.0, 170.0, 60.0)],
    "situp": [None, Gauge("HIP", 120.0, 70.0, 170.0, 50.0), Gauge("HIP", 60.0, 70.0, 170.0, 50.0)],
    "plank": [None],
}
PHASES = {"squat": ["idle", "top", "down", "up"], "pushup": ["idle", "top", "down", "up"],
          "situp": ["idle", "rest", "rising", "up"], "plank": ["idle", "holding"]}


def state_matrix():
    """Compact (not full-product) coverage: every coach x phase x banner, others cycled."""
    V = view_mod()
    out = []
    i = 0
    for name in PHASES:
        for ph in PHASES[name]:
            for b in BANNERS:
                gs = GAUGES[name]
                flash = bool(i % 2)
                summ = summary_for(name) if (i // 2) % 2 else None
                g = gs[(i // 3) % len(gs)]
                pose = bool((i // 5) % 2)
                hold = (42.3, 50) if name == "plank" and ph == "holding" else (None, None)
                chip = "LOWER" if b[0] == "warn" else None
                out.append((name, pose, VS(exercise=V.DISPLAY_NAME[name], phase=ph, banner=V.Banner(*b), chip=chip,
                                          reps=None if name == "plank" else i % 31, rep_flash=flash, gauge=g,
                                          hold_s=hold[0], next_callout_s=hold[1], summary=summ,
                                          tracking=bool(i % 7))))
                i += 1
    return out


def check_render(W, H, fw, fh, items):
    lay = layout_mod().workout_layout(W, H, fw, fh)
    frame = make_frame(fw, fh)
    ref = frame.copy()
    pose = make_pose_for(fw, fh)
    R = render_mod()
    for name, use_pose, view in items:
        out = R.render_workout(frame, pose if use_pose else None, view, lay, name)
        assert isinstance(out, np.ndarray) and out.dtype == np.uint8
        assert out.shape == (H, W, 3)
        assert out is not frame and not np.shares_memory(out, frame)
        assert np.array_equal(frame, ref), "input frame was modified"


def test_ui_18_render_matrix_at_1280x720():
    check_render(1280, 720, 1080, 1920, state_matrix())


@pytest.mark.parametrize("fw,fh", FRAMES)
@pytest.mark.parametrize("W,H", SIZES)
def test_ui_18_render_shape_dtype_every_layout_size(W, H, fw, fh):
    items = state_matrix()[::9]
    check_render(W, H, fw, fh, items)


@pytest.mark.parametrize("W,H", [(320, 320), (400, 320), (320, 700)])
def test_ui_18_render_small_windows_do_not_raise(W, H):
    check_render(W, H, 1080, 1920, state_matrix()[::13])


def test_ui_18_render_degenerate_view_fields():
    V = view_mod()
    items = [
        ("squat", False, VS(banner=V.Banner("info", "", None), reps=0, gauge=None, chip="")),
        ("squat", True, VS(reps=10 ** 6, gauge=Gauge("KNEE", 1e9, 90.0, 170.0, 60.0))),
        ("squat", True, VS(gauge=Gauge("KNEE", -1e9, 90.0, 170.0, 60.0), tracking=False)),
        ("plank", True, VS(exercise="PLANK", phase="holding", reps=None, gauge=None, hold_s=299.9,
                           next_callout_s=300)),
        ("plank", True, VS(exercise="PLANK", phase="holding", reps=None, gauge=None, hold_s=1000.0,
                           next_callout_s=None)),
        ("plank", False, VS(exercise="PLANK", phase="idle", reps=None, gauge=None, hold_s=None)),
        ("squat", True, VS(banner=V.Banner("warn", "A VERY LONG BANNER TEXT THAT WILL NOT FIT", "warning_up"),
                           chip="SOME LONG CHIP TEXT HERE")),
        ("situp", True, VS(summary=V.Summary("SIT-UP", 0, None, None, "HIP", {}))),
        ("pushup", True, VS(summary=V.Summary("PUSH-UP", 5, None, 70.0, "ELBOW",
                                              {k: 3 for k in ("chest_up", "hips_rising", "hips_up", "hips_down")}))),
    ]
    check_render(1280, 720, 1080, 1920, items)
    check_render(1080, 1920, 1920, 1080, items)


def render_one(view, W=1280, H=720, fw=1080, fh=1920, name="squat", pose=True):
    lay = layout_mod().workout_layout(W, H, fw, fh)
    out = render_mod().render_workout(make_frame(fw, fh), make_pose_for(fw, fh) if pose else None, view, lay, name)
    return lay, out


def region(img, r):
    return img[r.y0:r.y1, r.x0:r.x1]


@pytest.mark.parametrize("W,H", [(1280, 720), (1080, 1920)])
def test_ui_19_banner_change_changes_banner_region(W, H):
    V = view_mod()
    lay, a = render_one(VS(), W, H)
    _, b = render_one(VS(banner=V.Banner("warn", "HIPS UP", "warning_up"), chip="LOWER"), W, H)
    _, c = render_one(VS(banner=V.Banner("success", "REP 4", "check")), W, H)
    assert not np.array_equal(region(a, lay.banner), region(b, lay.banner))
    assert not np.array_equal(region(a, lay.banner), region(c, lay.banner))
    assert not np.array_equal(region(b, lay.banner), region(c, lay.banner))


@pytest.mark.parametrize("W,H", [(1280, 720), (1080, 1920)])
def test_ui_19_banner_text_only_change_is_drawn(W, H):
    V = view_mod()
    lay, a = render_one(VS(banner=V.Banner("guide", "LOWER", "arrow_down")), W, H)
    _, b = render_one(VS(banner=V.Banner("guide", "UP", "arrow_down")), W, H)
    assert not np.array_equal(region(a, lay.banner), region(b, lay.banner))


@pytest.mark.parametrize("W,H", [(1280, 720), (1080, 1920)])
def test_ui_19_rep_flash_changes_rep_card_region(W, H):
    lay, a = render_one(VS(rep_flash=False), W, H)
    _, b = render_one(VS(rep_flash=True), W, H)
    assert not np.array_equal(region(a, lay.rep_card), region(b, lay.rep_card))


@pytest.mark.parametrize("W,H", [(1280, 720), (1080, 1920)])
def test_ui_19_rep_number_change_changes_rep_card_region(W, H):
    lay, a = render_one(VS(reps=3), W, H)
    _, b = render_one(VS(reps=8), W, H)
    assert not np.array_equal(region(a, lay.rep_card), region(b, lay.rep_card))


@pytest.mark.parametrize("W,H", [(1280, 720), (1080, 1920)])
def test_ui_19_summary_changes_summary_region(W, H):
    lay, a = render_one(VS(summary=None), W, H)
    _, b = render_one(VS(summary=summary_for("squat")), W, H)
    assert not np.array_equal(region(a, lay.summary), region(b, lay.summary))


@pytest.mark.parametrize("W,H", [(1280, 720), (1080, 1920)])
def test_ui_19_gauge_value_changes_gauge_region(W, H):
    lay, a = render_one(VS(gauge=Gauge("KNEE", 150.0, 90.0, 170.0, 60.0)), W, H)
    _, b = render_one(VS(gauge=Gauge("KNEE", 85.0, 90.0, 170.0, 60.0)), W, H)
    _, n = render_one(VS(gauge=None), W, H)
    assert not np.array_equal(region(a, lay.gauge), region(b, lay.gauge))
    assert not np.array_equal(region(a, lay.gauge), region(n, lay.gauge))


@pytest.mark.parametrize("W,H", [(1280, 720), (1080, 1920)])
def test_ui_19_plank_timer_changes_timer_region(W, H):
    V = view_mod()
    base = dict(exercise="PLANK", phase="holding", reps=None, gauge=None,
                banner=V.Banner("info", "HOLD", None))
    lay, a = render_one(VS(hold_s=12.0, next_callout_s=20, **base), W, H, name="plank")
    _, b = render_one(VS(hold_s=47.0, next_callout_s=50, **base), W, H, name="plank")
    assert not np.array_equal(region(a, lay.timer), region(b, lay.timer))


def test_ui_19_rendering_is_deterministic():
    _, a = render_one(VS())
    _, b = render_one(VS())
    assert np.array_equal(a, b)


def test_ui_19_header_footer_tracking_dot_and_pose():
    lay, a = render_one(VS(tracking=True))
    _, b = render_one(VS(tracking=False))
    assert not np.array_equal(region(a, lay.footer), region(b, lay.footer))
    _, c = render_one(VS(), pose=False)
    assert not np.array_equal(region(a, lay.video), region(c, lay.video))  # skeleton drawn
    _, d = render_one(VS(exercise="PUSH-UP", phase="up"))
    assert not np.array_equal(region(a, lay.header), region(d, lay.header))


def test_ui_19_video_is_dimmed():
    lay, a = render_one(VS(gauge=None, banner=view_mod().Banner("info", "READY", None)), pose=False)
    frame = make_frame(1080, 1920)
    v = lay.video
    # a video sample far from every overlay (centre of the video, lower third) is darker than the source
    h, w = v.y1 - v.y0, v.x1 - v.x0
    out = a[v.y0 + int(h * 0.55):v.y0 + int(h * 0.65), v.x0 + int(w * 0.4):v.x0 + int(w * 0.6)].astype(float)
    src = frame[int(1920 * 0.55):int(1920 * 0.65), int(1080 * 0.4):int(1080 * 0.6)].astype(float)
    assert out.mean() < src.mean() * 0.9


def test_ui_20_render_start_sizes():
    R = render_mod()
    L = layout_mod()
    names = ["SQUAT", "PUSH-UP", "SIT-UP", "PLANK"]
    for W, H in [(1280, 720), (1080, 1920), (1920, 1080), (320, 320)]:
        sl = L.start_layout(W, H, 4)
        out = R.render_start(sl, names, "Camera 1 connected  |  pose model ready")
        assert isinstance(out, np.ndarray) and out.dtype == np.uint8
        assert out.shape == (H, W, 3)
        assert out.std() > 1.0  # something is drawn


def test_ui_20_render_start_status_and_names_are_drawn():
    R = render_mod()
    L = layout_mod()
    sl = L.start_layout(1280, 720, 4)
    a = R.render_start(sl, ["SQUAT", "PUSH-UP", "SIT-UP", "PLANK"], "ready")
    b = R.render_start(sl, ["A", "B", "C", "D"], "ready")
    c = R.render_start(sl, ["SQUAT", "PUSH-UP", "SIT-UP", "PLANK"], "No camera found")
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.array_equal(a, R.render_start(sl, ["SQUAT", "PUSH-UP", "SIT-UP", "PLANK"], "ready"))


def test_ui_21_render_performance_1280x720():
    V = view_mod()
    lay = layout_mod().workout_layout(1280, 720, 1080, 1920)
    R = render_mod()
    frame = make_frame(1080, 1920)
    pose = make_pose_for(1080, 1920)
    view = VS(banner=V.Banner("warn", "HIPS DOWN", "warning_down"), chip="LOWER", rep_flash=True,
              gauge=Gauge("KNEE", 85.0, 90.0, 170.0, 60.0))
    R.render_workout(frame, pose, view, lay, "squat")  # warm-up
    t0 = time.perf_counter()
    for _ in range(20):
        R.render_workout(frame, pose, view, lay, "squat")
    mean = (time.perf_counter() - t0) / 20
    assert mean <= 0.060, f"mean render time {mean * 1000:.1f} ms"


def test_ui_21_render_performance_landscape_frame():
    lay = layout_mod().workout_layout(1280, 720, 1920, 1080)
    R = render_mod()
    frame = make_frame(1920, 1080)
    pose = make_pose_for(1920, 1080)
    view = VS()
    R.render_workout(frame, pose, view, lay, "squat")
    t0 = time.perf_counter()
    for _ in range(20):
        R.render_workout(frame, pose, view, lay, "squat")
    assert (time.perf_counter() - t0) / 20 <= 0.060


FONT_SCRIPT = textwrap.dedent("""
    import os, sys
    import numpy as np
    from PIL import ImageFont

    FONT_NAMES = ("SFNS.ttf", "Helvetica.ttc")
    real_exists, real_isfile, real_truetype = os.path.exists, os.path.isfile, ImageFont.truetype

    def fake_exists(p, *a, **k):
        return False if str(p).endswith(FONT_NAMES) else real_exists(p, *a, **k)

    def fake_isfile(p, *a, **k):
        return False if str(p).endswith(FONT_NAMES) else real_isfile(p, *a, **k)

    def fake_truetype(font=None, *a, **k):
        if isinstance(font, str) and font.endswith(FONT_NAMES):
            raise OSError("cannot open resource")
        return real_truetype(font, *a, **k)

    os.path.exists, os.path.isfile, ImageFont.truetype = fake_exists, fake_isfile, fake_truetype

    from fitness_coach.events import Gauge
    from fitness_coach.ui import view as V, layout as L, render as R

    lay = L.workout_layout(1280, 720, 1080, 1920)
    frame = np.full((1920, 1080, 3), 90, np.uint8)
    vs = V.ViewState(exercise="SQUAT", phase="down", banner=V.Banner("guide", "LOWER", "arrow_down"), chip=None,
                     reps=3, rep_flash=True, gauge=Gauge("KNEE", 85.0, 90.0, 170.0, 60.0), hold_s=None,
                     next_callout_s=None, summary=V.Summary("SQUAT", 3, None, 84.0, "KNEE", {"chest_up": 1}),
                     tracking=True)
    out = R.render_workout(frame, None, vs, lay, "squat")
    assert out.shape == (720, 1280, 3) and out.dtype == np.uint8
    vs2 = vs.__class__(**{**vs.__dict__, "banner": V.Banner("guide", "UP", "arrow_up"), "summary": None})
    out2 = R.render_workout(frame, None, vs2, lay, "squat")
    assert out2.shape == (720, 1280, 3)
    sl = L.start_layout(1280, 720, 4)
    st = R.render_start(sl, ["SQUAT", "PUSH-UP", "SIT-UP", "PLANK"], "status")
    assert st.shape == (720, 1280, 3)
    print("OK")
""")


def test_ui_22_rendering_works_with_every_font_missing():
    r = subprocess.run([sys.executable, "-c", FONT_SCRIPT], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "OK" in r.stdout


def test_ui_22_in_process_font_lookup_failure(monkeypatch):
    import os
    from PIL import ImageFont

    real_exists, real_truetype = os.path.exists, ImageFont.truetype
    names = ("SFNS.ttf", "Helvetica.ttc")
    monkeypatch.setattr(os.path, "exists", lambda p, *a, **k: False if str(p).endswith(names)
                        else real_exists(p, *a, **k))

    def fake_truetype(font=None, *a, **k):
        if isinstance(font, str) and font.endswith(names):
            raise OSError("cannot open resource")
        return real_truetype(font, *a, **k)

    monkeypatch.setattr(ImageFont, "truetype", fake_truetype)
    lay, out = render_one(VS(summary=summary_for("squat")))
    assert out.shape == (720, 1280, 3) and out.dtype == np.uint8


# =============================================================================
# App CLI (UI-23, UI-24)
# =============================================================================
def run_app(*args, timeout=180):
    return subprocess.run([sys.executable, "-m", "fitness_coach.app", *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=timeout)


def test_ui_23_help_exits_zero_and_lists_options():
    r = run_app("--help")
    assert r.returncode == 0, r.stderr[-1500:]
    for opt in ("--source", "--mute", "--rate", "--window"):
        assert opt in r.stdout
    for opt in ("--device", "--min-confidence"):
        assert opt in r.stdout


def test_ui_24_nonexistent_source_exits_one_with_message():
    r = run_app("--source", "/nonexistent.mov")
    assert r.returncode == 1, (r.stdout[-500:], r.stderr[-1500:])
    assert "cannot open" in r.stderr.lower()


@pytest.mark.parametrize("w", ["abc", "100x100", "319x720", "1280x319", "1280", "x720", "1280x", "0x0", "-5x720"])
def test_ui_24_bad_window_is_usage_error(w):
    r = run_app("--window", w, "--source", "/nonexistent.mov")
    assert r.returncode == 2, (w, r.stdout[-500:], r.stderr[-1500:])
    assert "usage" in r.stderr.lower()
    assert "cannot open" not in r.stderr.lower()


def test_ui_24_window_boundary_320x320_is_accepted():
    r = run_app("--window", "320x320", "--source", "/nonexistent.mov")
    assert r.returncode == 1, r.stderr[-1500:]
    assert "cannot open" in r.stderr.lower()


def test_ui_24_window_abc_alone_is_exit_two():
    r = run_app("--window", "abc")
    assert r.returncode == 2


def test_ui_10_hold_start_shows_go_banner():
    """Rule 2: hold_start cue shows GO for 1.5 s, and beats a later form cue (rule 3)."""
    tr = tracker("plank")
    c = FakeCoach(phase="holding", hold_seconds=0.0)
    tr.feed([PlankHoldStarted(20.0, 20.0), Cue(20.0, "hold_start")], c, 20.0, True)
    go = banner("success", "GO", "check")
    assert tr.state(c, 20.0).banner == go
    assert tr.state(c, 21.5).banner == go
    assert tr.state(c, 21.51).banner == banner("info", "HOLD", None)
    # A form cue during the GO window does not override it.
    tr.feed([Cue(20.5, "hips_up")], c, 20.5, True)
    assert tr.state(c, 20.5).banner == go
    assert tr.state(c, 21.5).banner == go
