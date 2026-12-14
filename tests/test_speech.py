"""Black-box tests for specs/speech.md (AC-1..AC-26)."""
import itertools
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from fitness_coach.speech import PHRASES, PRIORITY, Decision, SpeechPolicy, Speaker
from fitness_coach.squat import CUE_TEXT, Cue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = {"go_lower": 0.5, "stand_up": 0.4, "chest_up": 0.6, "hips_rising": 0.6}
KINDS = list(PRIORITY)


def pol(**kw):
    return SpeechPolicy(dict(D), **kw)


class FakeBackend:
    def __init__(self):
        self.calls = []

    def play(self, samples, samplerate):
        self.calls.append(("play", samples, samplerate))

    def stop(self):
        self.calls.append(("stop",))

    def names(self):
        return [c[0] for c in self.calls]


# ---------------------------------------------------------------- policy

def test_ac1_constants_and_decision_values():
    assert PHRASES == {"go_lower": "lower", "stand_up": "up",
                       "chest_up": "chest up", "hips_rising": "chest first"}
    assert PHRASES == CUE_TEXT
    assert PRIORITY == {"hips_rising": 4, "chest_up": 3, "stand_up": 2, "go_lower": 1}
    assert Decision.PLAY.value == "play"
    assert Decision.INTERRUPT.value == "interrupt"
    assert Decision.SKIP_BUSY.value == "skip_busy"
    assert Decision.SKIP_STALE.value == "skip_stale"
    assert {d.value for d in Decision} == {"play", "interrupt", "skip_busy", "skip_stale"}
    assert isinstance(Decision.PLAY, str)


def test_ac2_new_policy_plays():
    p = pol()
    assert p.offer(Cue(0.0, "go_lower"), 0.0) == Decision.PLAY
    assert p.current(0.2) == "go_lower"


def test_ac3_real_clip_timing():
    p = pol()
    assert p.offer(Cue(9.25, "go_lower"), 9.25) == Decision.PLAY
    assert p.offer(Cue(9.71, "stand_up"), 9.71) == Decision.INTERRUPT
    assert p.current(9.8) == "stand_up"


@pytest.mark.parametrize("a,b", list(itertools.product(KINDS, KINDS)))
def test_ac4_priority_matrix(a, b):
    p = pol()
    assert p.offer(Cue(0.0, a), 0.0) == Decision.PLAY
    expected = Decision.INTERRUPT if PRIORITY[b] > PRIORITY[a] else Decision.SKIP_BUSY
    assert p.offer(Cue(0.1, b), 0.1) == expected
    if expected == Decision.SKIP_BUSY:
        assert p.current(0.15) == a
    else:
        assert p.current(0.15) == b


def test_ac5_playback_ends():
    p = pol()
    p.offer(Cue(0.0, "go_lower"), 0.0)
    assert p.offer(Cue(0.5, "go_lower"), 0.5) == Decision.PLAY
    q = pol()
    q.offer(Cue(0.0, "go_lower"), 0.0)
    assert q.offer(Cue(0.4999, "go_lower"), 0.4999) == Decision.SKIP_BUSY


def test_ac6_interrupt_restarts_clock():
    p = pol()
    p.offer(Cue(0.0, "go_lower"), 0.0)
    assert p.offer(Cue(0.3, "stand_up"), 0.3) == Decision.INTERRUPT
    assert p.current(0.69) == "stand_up"
    assert p.current(0.7) is None


def test_ac7_skip_does_not_extend():
    p = pol()
    p.offer(Cue(0.0, "chest_up"), 0.0)
    assert p.offer(Cue(0.3, "go_lower"), 0.3) == Decision.SKIP_BUSY
    assert p.current(0.6) is None


def test_ac8_reset_clears_state():
    p = pol()
    p.offer(Cue(5.0, "chest_up"), 5.0)
    p.reset()
    assert p.current(5.1) is None
    assert p.offer(Cue(0.0, "go_lower"), 0.0) == Decision.PLAY
    p.reset()
    assert p.offer(Cue(0.0, "hips_rising"), 0.0) == Decision.PLAY


def test_ac14_determinism():
    seq = [(0.0, "go_lower", 0.0), (0.1, "stand_up", 0.1), (0.2, "go_lower", 0.2),
           (0.3, "chest_up", 0.9), (1.0, "hips_rising", 1.0), (1.1, "chest_up", 1.1),
           (2.0, "go_lower", 2.0), (2.6, "go_lower", 2.6)]
    runs = []
    for _ in range(2):
        p = pol()
        runs.append([p.offer(Cue(t, k), now) for t, k, now in seq])
    assert runs[0] == runs[1]
    assert runs[0] == [Decision.PLAY, Decision.INTERRUPT, Decision.SKIP_BUSY,
                       Decision.SKIP_STALE, Decision.PLAY, Decision.SKIP_BUSY,
                       Decision.PLAY, Decision.PLAY]


# ---------------------------------------------------------------- policy errors

@pytest.mark.parametrize("durs", [
    {k: v for k, v in D.items() if k != "chest_up"},
    {**D, "jump": 0.3},
    {**D, "go_lower": 0},
    {**D, "go_lower": -0.1},
    {**D, "go_lower": float("nan")},
    {**D, "go_lower": float("inf")},
])
def test_ac15_bad_durations(durs):
    with pytest.raises(ValueError):
        SpeechPolicy(durs)


@pytest.mark.parametrize("s", [0, float("inf"), float("nan"), -0.3])
def test_ac15_bad_stale_after(s):
    with pytest.raises(ValueError):
        SpeechPolicy(dict(D), stale_after_s=s)


@pytest.mark.parametrize("cue,now", [
    ("go_lower", 0.0),
    (Cue(0.0, "go_lower"), "1.0"),
    (Cue(0.0, "go_lower"), True),
    (Cue(0.0, "go_lower"), None),
])
def test_ac16_type_errors(cue, now):
    with pytest.raises(TypeError):
        pol().offer(cue, now)


def test_ac16_int_now_accepted():
    assert pol().offer(Cue(0, "go_lower"), 0) == Decision.PLAY


def test_ac17_value_errors_leave_state_unchanged():
    bad_calls = [
        lambda p: p.offer(Cue(1.0, "jump"), 1.0),
        lambda p: p.offer(Cue(1.0, "stand_up"), float("nan")),
        lambda p: p.offer(Cue(1.0, "stand_up"), float("inf")),
        lambda p: p.offer(Cue(0.9, "stand_up"), 0.9),
        lambda p: p.offer(Cue(1.11, "stand_up"), 1.1),
    ]
    for bad in bad_calls:
        p = pol()
        assert p.offer(Cue(1.0, "go_lower"), 1.0) == Decision.PLAY
        with pytest.raises(ValueError):
            bad(p)
        assert p.current(1.2) == "go_lower"
        assert p.offer(Cue(1.3, "stand_up"), 1.3) == Decision.INTERRUPT
        assert p.current(1.5) == "stand_up"


def test_ac17_state_unchanged_idle_policy():
    p = pol()
    with pytest.raises(ValueError):
        p.offer(Cue(0.0, "jump"), 0.0)
    assert p.current(0.0) is None
    assert p.offer(Cue(0.0, "go_lower"), 0.0) == Decision.PLAY


def test_current_nan_inf_and_no_clock_advance():
    p = pol()
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            p.current(bad)
    assert p.current(100.0) is None
    # current() must not advance the clock
    assert p.offer(Cue(0.0, "go_lower"), 0.0) == Decision.PLAY


# ---------------------------------------------------------------- policy edges

def test_ac21_stale_boundary():
    assert pol().offer(Cue(1.0, "go_lower"), 1.3) == Decision.PLAY
    assert pol().offer(Cue(1.0, "go_lower"), 1.3001) == Decision.SKIP_STALE
    assert pol(stale_after_s=0.5).offer(Cue(1.0, "go_lower"), 1.5) == Decision.PLAY
    assert pol(stale_after_s=0.5).offer(Cue(1.0, "go_lower"), 1.5001) == Decision.SKIP_STALE


def test_ac22_stale_checked_first():
    p = pol()
    p.offer(Cue(0.0, "go_lower"), 0.0)
    assert p.offer(Cue(0.0, "hips_rising"), 0.4) == Decision.SKIP_STALE
    assert p.current(0.4) == "go_lower"
    assert p.current(0.5) is None


def test_ac22_stale_when_idle_does_not_start():
    p = pol()
    assert p.offer(Cue(0.0, "go_lower"), 1.0) == Decision.SKIP_STALE
    assert p.current(1.0) is None


def test_ac23_equal_now_allowed():
    p = pol()
    assert p.offer(Cue(0.0, "go_lower"), 0.0) == Decision.PLAY
    assert p.offer(Cue(0.0, "stand_up"), 0.0) == Decision.INTERRUPT


def test_ac24_slightly_future_cue_accepted():
    assert pol().offer(Cue(1.0 + 1e-10, "go_lower"), 1.0) == Decision.PLAY


def test_ac26_durations_copied():
    d = dict(D)
    p = SpeechPolicy(d)
    d["go_lower"] = 0.01
    d["jump"] = 1.0
    del d["stand_up"]
    assert p.offer(Cue(0.0, "go_lower"), 0.0) == Decision.PLAY
    assert p.offer(Cue(0.4, "go_lower"), 0.4) == Decision.SKIP_BUSY
    assert p.current(0.49) == "go_lower"
    assert p.current(0.5) is None


# ---------------------------------------------------------------- Speaker

_clock = itertools.count(1)


def next_base():
    """Distinct, increasing, well-separated times for the shared Speaker."""
    return 1000.0 * next(_clock)


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    cache = tmp_path_factory.mktemp("speech_cache")
    backend = FakeBackend()
    sp = Speaker(cache_dir=cache, backend=backend)
    return sp, backend, cache


def test_ac9_recordings_and_durations(shared):
    sp, backend, cache = shared
    assert backend.calls == []  # nothing played during construction
    assert set(sp.durations) == set(PHRASES)
    assert isinstance(sp.durations, dict)
    for kind in PHRASES:
        path = cache / f"{kind}.wav"
        assert path.exists()
        info = sf.info(str(path))
        assert 0.1 < sp.durations[kind] < 1.0
        assert abs(sp.durations[kind] - info.frames / info.samplerate) < 1e-6
        assert info.samplerate == 22050


def test_ac9_durations_read_only(shared):
    sp, _, _ = shared
    with pytest.raises(AttributeError):
        sp.durations = {}


def test_ac10_play(shared):
    sp, backend, cache = shared
    b = next_base()
    backend.calls.clear()
    assert sp.handle(Cue(b, "chest_up"), b) == Decision.PLAY
    assert backend.names() == ["play"]
    _, samples, sr = backend.calls[0]
    expected, esr = sf.read(str(cache / "chest_up.wav"))
    assert sr == 22050 and esr == 22050
    assert np.array_equal(np.asarray(samples), expected)


def test_ac10_interrupt(shared):
    sp, backend, cache = shared
    b = next_base()
    assert sp.handle(Cue(b, "go_lower"), b) == Decision.PLAY
    backend.calls.clear()
    assert sp.handle(Cue(b + 0.1, "stand_up"), b + 0.1) == Decision.INTERRUPT
    assert backend.names() == ["stop", "play"]
    _, samples, sr = backend.calls[1]
    expected, _ = sf.read(str(cache / "stand_up.wav"))
    assert sr == 22050
    assert np.array_equal(np.asarray(samples), expected)


def test_ac10_skip_busy(shared):
    sp, backend, _ = shared
    b = next_base()
    assert sp.handle(Cue(b, "chest_up"), b) == Decision.PLAY
    backend.calls.clear()
    assert sp.handle(Cue(b + 0.1, "go_lower"), b + 0.1) == Decision.SKIP_BUSY
    assert backend.calls == []


def test_ac10_skip_stale(shared):
    sp, backend, _ = shared
    b = next_base()
    backend.calls.clear()
    assert sp.handle(Cue(b, "hips_rising"), b + 1.0) == Decision.SKIP_STALE
    assert backend.calls == []


def test_ac10_handle_errors_no_backend_calls(shared):
    sp, backend, _ = shared
    b = next_base()
    backend.calls.clear()
    with pytest.raises(TypeError):
        sp.handle("go_lower", b)
    with pytest.raises(ValueError):
        sp.handle(Cue(b, "jump"), b)
    assert backend.calls == []


def test_ac11_faster_rate_shorter(tmp_path):
    (tmp_path / "fast").mkdir()
    (tmp_path / "slow").mkdir()
    fast = Speaker(rate_wpm=300, cache_dir=tmp_path / "fast", backend=FakeBackend())
    slow = Speaker(rate_wpm=150, cache_dir=tmp_path / "slow", backend=FakeBackend())
    assert fast.durations["stand_up"] < slow.durations["stand_up"]
    assert fast.durations["chest_up"] < slow.durations["chest_up"]


def test_ac12_close_stops_and_is_idempotent(tmp_path):
    b = FakeBackend()
    sp = Speaker(cache_dir=tmp_path, backend=b)
    sp.close()
    assert b.names() == ["stop"]
    sp.close()  # no exception


def test_ac13_help_lists_options():
    r = subprocess.run([sys.executable, "-m", "fitness_coach.squat_demo", "--help"],
                       capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert r.returncode == 0
    assert "--speak" in r.stdout
    assert "--rate" in r.stdout


class NoStop:
    def play(self, samples, samplerate):
        pass


class NoPlay:
    def stop(self):
        pass


@pytest.mark.parametrize("rate,exc", [(99, ValueError), (401, ValueError),
                                      ("220", TypeError), (True, TypeError),
                                      (220.0, TypeError)])
def test_ac18_bad_rate(tmp_path, rate, exc):
    with pytest.raises(exc):
        Speaker(rate_wpm=rate, cache_dir=tmp_path, backend=FakeBackend())


@pytest.mark.parametrize("backend", [NoStop(), NoPlay(), object()])
def test_ac18_bad_backend(tmp_path, backend):
    with pytest.raises(TypeError):
        Speaker(cache_dir=tmp_path, backend=backend)


def test_ac18_bad_stale_after(tmp_path):
    with pytest.raises(ValueError):
        Speaker(cache_dir=tmp_path, backend=FakeBackend(), stale_after_s=0)


def test_ac19_say_missing(tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    with pytest.raises(RuntimeError):
        Speaker(cache_dir=tmp_path / "cache", backend=FakeBackend())


def test_ac20_bad_source_exits_1():
    r = subprocess.run([sys.executable, "-m", "fitness_coach.squat_demo",
                        "--speak", "--source", "/nonexistent.mov"],
                       capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert r.returncode == 1
    assert "cannot open" in r.stderr


@pytest.mark.parametrize("rate", [100, 400])
def test_ac25_rate_limits_accepted(tmp_path, rate):
    sp = Speaker(rate_wpm=rate, cache_dir=tmp_path, backend=FakeBackend())
    assert set(sp.durations) == set(PHRASES)
