"""Black-box tests for the shared parts of specs/pushup-coach.md: events module, Coach protocol and
registry, speech extensions (phrases/priority, permanent cache), shared runner and demos.
(co_acNN = AC-NN of the push-up spec.)"""
import dataclasses
import hashlib
import os
import shutil
import subprocess
import sys

import pytest
import soundfile as sf

from conftest import ROOT
from fitness_coach import events
from fitness_coach.coach import COACHES, Coach
from fitness_coach.events import ALL_CUE_TEXT, MAX_SPOKEN_REP, REP_CUE_TEXT, Cue, SetEnded, SetStarted
from fitness_coach.pushup import (
    PUSHUP_CUE_TEXT,
    PUSHUP_PRIORITY,
    PushupCoach,
    PushupConfig,
    PushupRepCompleted,
)
from fitness_coach.speech import PHRASES, PRIORITY, Decision, SpeechPolicy, Speaker
from fitness_coach.squat import CUE_TEXT, RepCompleted, SquatCoach
from test_plank import HOLD_EXPECTED
from test_pushup import PU, TOP, coach as pu_coach
from test_squat import P as SQ_P, do_rep as sq_do_rep

WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
         "twenty-one", "twenty-two", "twenty-three", "twenty-four", "twenty-five", "twenty-six",
         "twenty-seven", "twenty-eight", "twenty-nine", "thirty"]
REP_KINDS = [f"rep_{i}" for i in range(1, 31)]

ALL_EXPECTED = {"go_lower": "lower", "stand_up": "up", "chest_up": "chest up", "hips_rising": "chest first",
                "push_up": "up", "hips_up": "hips up", "hips_down": "hips down",
                "sit_up": "up", "hold_start": "go", **HOLD_EXPECTED}


class FakeBackend:
    def __init__(self):
        self.calls = []

    def play(self, samples, samplerate):
        self.calls.append(("play", samplerate))

    def stop(self):
        self.calls.append(("stop",))

    def names(self):
        return [c[0] for c in self.calls]


# ----------------------------------------------------------------------------
# events module / AC-18
# ----------------------------------------------------------------------------
def test_co_ac18_rep_cue_text_exact():
    assert MAX_SPOKEN_REP == 30
    assert list(REP_CUE_TEXT) == REP_KINDS
    assert [REP_CUE_TEXT[k] for k in REP_KINDS] == WORDS
    assert len(REP_CUE_TEXT) == 30
    for w in WORDS:
        assert w == w.lower()


def test_co_ac18_all_cue_text_exact():
    assert ALL_CUE_TEXT == {**ALL_EXPECTED, **dict(zip(REP_KINDS, WORDS))}
    assert len(ALL_CUE_TEXT) == 69  # 7 squat/push-up + sit_up + hold_start + 30 hold marks + 30 reps


def test_co_ac18_pushup_constants_and_registry():
    assert PUSHUP_CUE_TEXT == {"go_lower": "lower", "push_up": "up", "hips_up": "hips up", "hips_down": "hips down"}
    assert PUSHUP_PRIORITY == {"hips_up": 3, "hips_down": 3, "push_up": 2, "go_lower": 1}
    from fitness_coach.plank import PlankCoach
    from fitness_coach.situp import SitupCoach

    assert COACHES == {"squat": SquatCoach, "pushup": PushupCoach, "situp": SitupCoach, "plank": PlankCoach}
    assert set(COACHES) == {"squat", "pushup", "situp", "plank"}


def test_co_ac18_cue_text_property():
    assert Cue(0, "rep_21").text == "twenty-one"
    assert Cue(0, "hips_up").text == "hips up"
    assert Cue(0, "push_up").text == "up"
    for k, v in ALL_CUE_TEXT.items():
        assert Cue(1.0, k).text == v


def test_co_contract_events_frozen_dataclasses_and_reexport():
    import fitness_coach.squat as squat

    assert squat.Cue is events.Cue
    assert squat.SetStarted is events.SetStarted
    assert squat.SetEnded is events.SetEnded
    for cls in (Cue, SetStarted, SetEnded):
        assert dataclasses.is_dataclass(cls)
    assert [f.name for f in dataclasses.fields(Cue)] == ["t", "kind"]
    assert [f.name for f in dataclasses.fields(SetStarted)] == ["t"]
    assert [f.name for f in dataclasses.fields(SetEnded)] == ["t", "reps"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        Cue(1.0, "go_lower").kind = "chest_up"
    with pytest.raises(dataclasses.FrozenInstanceError):
        SetStarted(1.0).t = 2.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        SetEnded(1.0, 1).reps = 2
    assert SetEnded(7.0, 1) == SetEnded(t=7.0, reps=1)


def test_co_contract_shared_kinds_same_text_everywhere():
    for c in (SquatCoach(), PushupCoach()):
        for k, v in c.cue_text.items():
            assert ALL_CUE_TEXT[k] == v
    assert SquatCoach.cue_text["go_lower"] == PushupCoach.cue_text["go_lower"] == "lower"
    assert SquatCoach.cue_text["stand_up"] == PushupCoach.cue_text["push_up"] == "up"


# ----------------------------------------------------------------------------
# AC-19 Coach interface
# ----------------------------------------------------------------------------
def test_co_ac19_protocol_conformance():
    assert isinstance(SquatCoach(), Coach)
    assert isinstance(PushupCoach(), Coach)
    assert not isinstance(object(), Coach)
    for factory in COACHES.values():
        assert isinstance(factory(), Coach)


def test_co_ac19_class_attributes_squat():
    assert SquatCoach.name == "squat"
    assert SquatCoach.cue_text == {**CUE_TEXT, **REP_CUE_TEXT}
    assert CUE_TEXT == {"go_lower": "lower", "stand_up": "up", "chest_up": "chest up", "hips_rising": "chest first"}
    assert SquatCoach.cue_priority == {"hips_rising": 4, "chest_up": 3, "stand_up": 2, "go_lower": 1,
                                       **{k: 5 for k in REP_KINDS}}
    c = SquatCoach()
    assert c.name == "squat" and c.cue_text == SquatCoach.cue_text and c.cue_priority == SquatCoach.cue_priority


def test_co_ac19_class_attributes_pushup():
    assert PushupCoach.name == "pushup"
    assert PushupCoach.cue_text == {**PUSHUP_CUE_TEXT, **REP_CUE_TEXT}
    assert PushupCoach.cue_priority == {**PUSHUP_PRIORITY, **{k: 5 for k in REP_KINDS}}
    assert len(PushupCoach.cue_text) == 34


@pytest.mark.parametrize("factory", [SquatCoach, PushupCoach])
def test_co_ac19_keys_and_rep_priority(factory):
    c = factory()
    assert set(c.cue_text) == set(c.cue_priority)
    for k in REP_KINDS:
        assert c.cue_priority[k] == 5
    assert max(c.cue_priority.values()) == 5
    assert all(v < 5 for k, v in c.cue_priority.items() if not k.startswith("rep_"))
    assert all(type(v) is int for v in c.cue_priority.values())


def _squat_sequences():
    seq = []
    for i in range(2):
        t0 = 0.5 + 3.0 * i
        seq += [(SQ_P(140, 20), t0), (SQ_P(90, 50, True), t0 + 0.5), (SQ_P(100, 60), t0 + 0.7),
                (SQ_P(120, 20), t0 + 1.0), (SQ_P(180, 20), t0 + 1.5)]
    seq += [(SQ_P(140), 8.0), (SQ_P(130, 50), 9.0), (SQ_P(130, 50), 9.3), (SQ_P(180), 10.0), (None, 20.0)]
    return seq


def _pushup_sequences():
    seq = []
    for i in range(2):
        t0 = 0.5 + 3.0 * i
        seq += [(PU(100), t0), (PU(85, 20), t0 + 0.5), (PU(85, -20), t0 + 0.7), (PU(110), t0 + 1.0),
                (PU(TOP), t0 + 1.5)]
    seq += [(PU(100, 30), 8.0), (PU(100, 30), 8.3), (PU(100, -30), 12.0), (PU(TOP), 12.5), (None, 20.0)]
    return seq


@pytest.mark.parametrize("factory,seq", [(SquatCoach, _squat_sequences), (PushupCoach, _pushup_sequences)])
def test_co_ac19_emitted_cue_kinds_belong_to_the_coach(factory, seq):
    c = factory() if factory is SquatCoach else pu_coach()
    seen = set()
    for p, t in seq():
        for e in c.update(p, t):
            if isinstance(e, Cue):
                assert e.kind in c.cue_text
                assert e.text == c.cue_text[e.kind]
                seen.add(e.kind)
    assert any(k.startswith("rep_") for k in seen)
    assert len(seen) >= 4


# ----------------------------------------------------------------------------
# Rep cues: AC-16 (squat), AC-17 / AC-38 (both coaches)
# ----------------------------------------------------------------------------
def test_co_ac16_squat_rep_cues_three_reps():
    c = SquatCoach()
    for i in range(3):
        t0 = 0.5 + 3.0 * i
        e = sq_do_rep(c, t0)
        assert len(e[3]) == 2
        assert e[3][0] == Cue(t0 + 1.5, f"rep_{i + 1}")
        assert isinstance(e[3][1], RepCompleted) and e[3][1].rep == i + 1
        # no other call carries a rep cue
        assert not any(isinstance(x, Cue) and x.kind.startswith("rep_") for k in range(3) for x in e[k])


def test_co_ac16_squat_ac3_sequence_t2_call():
    c = SquatCoach()
    assert c.update(SQ_P(180, 20), 0.0) == []
    assert c.update(SQ_P(140, 20), 0.5) == [SetStarted(0.5), Cue(0.5, "go_lower")]
    assert c.update(SQ_P(90, 20, True), 1.0) == [Cue(1.0, "stand_up")]
    assert c.update(SQ_P(120, 20), 1.5) == []
    ev = c.update(SQ_P(180, 20), 2.0)
    assert ev[0] == Cue(2.0, "rep_1")
    assert isinstance(ev[1], RepCompleted) and (ev[1].t, ev[1].rep) == (2.0, 1)
    assert len(ev) == 2


def test_co_ac16_squat_half_rep_has_no_rep_cue():
    c = SquatCoach()
    c.update(SQ_P(140), 1.0)
    assert c.update(SQ_P(165), 1.1) == []
    assert c.reps == 0


def test_co_ac17_ac38_squat_rep_30_and_31():
    c = SquatCoach()
    for i in range(29):
        e = sq_do_rep(c, 0.5 + 2.0 * i)
        assert e[3][0] == Cue(0.5 + 2.0 * i + 1.5, f"rep_{i + 1}")
    e = sq_do_rep(c, 0.5 + 2.0 * 29)
    assert len(e[3]) == 2
    assert e[3][0].kind == "rep_30" and e[3][0].text == "thirty"
    assert isinstance(e[3][1], RepCompleted) and e[3][1].rep == 30
    e = sq_do_rep(c, 0.5 + 2.0 * 30)
    assert len(e[3]) == 1
    assert isinstance(e[3][0], RepCompleted) and e[3][0].rep == 31
    assert c.reps == 31
    e = sq_do_rep(c, 0.5 + 2.0 * 31)
    assert len(e[3]) == 1 and e[3][0].rep == 32


def test_co_ac17_ac38_pushup_rep_30_and_31():
    c = pu_coach()
    out = []
    for i in range(32):
        t0 = 0.5 + 1.0 * i
        c.update(PU(100), t0)
        c.update(PU(85), t0 + 0.3)
        out.append(c.update(PU(TOP), t0 + 0.6))
    for i in range(30):
        assert out[i][0] == Cue(0.5 + i + 0.6, f"rep_{i + 1}")
        assert isinstance(out[i][1], PushupRepCompleted) and out[i][1].rep == i + 1
        assert len(out[i]) == 2
    assert out[29][0].text == "thirty"
    assert len(out[30]) == 1 and isinstance(out[30][0], PushupRepCompleted) and out[30][0].rep == 31
    assert len(out[31]) == 1 and out[31][0].rep == 32
    assert c.reps == 32


def test_co_ac17_rep_cue_text_matches_number_words_for_all_reps():
    c = pu_coach()
    for i in range(30):
        t0 = 0.5 + 1.0 * i
        c.update(PU(100), t0)
        c.update(PU(85), t0 + 0.3)
        ev = c.update(PU(TOP), t0 + 0.6)
        assert ev[0].text == WORDS[i]


# ----------------------------------------------------------------------------
# Speech: AC-20
# ----------------------------------------------------------------------------
@pytest.fixture(scope="session")
def pushup_speaker(tmp_path_factory):
    """The one and only recording of the full 34-phrase push-up set (explicit cache_dir)."""
    cache = tmp_path_factory.mktemp("pu_speech")
    backend = FakeBackend()
    sp = Speaker(phrases=PushupCoach.cue_text, priority=PushupCoach.cue_priority, backend=backend, cache_dir=cache)
    return sp, backend, cache


def test_co_ac20_records_exactly_34_wavs(pushup_speaker):
    sp, backend, cache = pushup_speaker
    assert backend.calls == []
    files = sorted(os.listdir(cache))
    assert files == sorted(f"{k}.wav" for k in PushupCoach.cue_text)
    assert len(files) == 34
    assert set(sp.durations) == set(PushupCoach.cue_text)
    for k in PushupCoach.cue_text:
        info = sf.info(str(cache / f"{k}.wav"))
        assert abs(sp.durations[k] - info.frames / info.samplerate) < 1e-6
        assert sp.durations[k] > 0.1


def test_co_ac20_decisions(pushup_speaker):
    sp, backend, cache = pushup_speaker
    b = 1000.0
    assert sp.handle(Cue(b, "go_lower"), b) == Decision.PLAY
    assert sp.handle(Cue(b + 0.05, "push_up"), b + 0.05) == Decision.INTERRUPT
    b = 2000.0
    assert sp.handle(Cue(b, "hips_up"), b) == Decision.PLAY
    backend.calls.clear()
    assert sp.handle(Cue(b + 0.05, "hips_down"), b + 0.05) == Decision.SKIP_BUSY
    assert backend.calls == []
    assert sp.handle(Cue(b + 0.1, "rep_3"), b + 0.1) == Decision.INTERRUPT
    assert backend.names() == ["stop", "play"]


def test_co_ac20_play_uses_the_kind_recording(pushup_speaker):
    sp, backend, cache = pushup_speaker
    b = 3000.0
    backend.calls.clear()
    assert sp.handle(Cue(b, "rep_21"), b) == Decision.PLAY
    assert backend.calls == [("play", 22050)]


def test_co_ac20_rep_cue_not_interrupted_by_lower_priority(pushup_speaker):
    sp, backend, _ = pushup_speaker
    b = 4000.0
    assert sp.handle(Cue(b, "rep_1"), b) == Decision.PLAY
    assert sp.handle(Cue(b + 0.01, "hips_up"), b + 0.01) == Decision.SKIP_BUSY
    assert sp.handle(Cue(b + 0.02, "rep_2"), b + 0.02) == Decision.SKIP_BUSY  # equal priority


def test_co_ac20_policy_with_coach_priority():
    d = {k: 0.5 for k in PushupCoach.cue_priority}
    p = SpeechPolicy(d, priority=PushupCoach.cue_priority)
    assert p.offer(Cue(0.0, "hips_up"), 0.0) == Decision.PLAY
    assert p.offer(Cue(0.1, "hips_down"), 0.1) == Decision.SKIP_BUSY
    assert p.offer(Cue(0.2, "push_up"), 0.2) == Decision.SKIP_BUSY
    assert p.offer(Cue(0.3, "rep_3"), 0.3) == Decision.INTERRUPT
    assert p.current(0.35) == "rep_3"
    q = SpeechPolicy(d, priority=PushupCoach.cue_priority)
    q.offer(Cue(0.0, "go_lower"), 0.0)
    assert q.offer(Cue(0.1, "push_up"), 0.1) == Decision.INTERRUPT
    # a kind outside the priority in use is rejected
    with pytest.raises(ValueError):
        q.offer(Cue(0.2, "chest_up"), 0.2)


def test_co_ac20_squat_policy_with_coach_priority():
    d = {k: 0.5 for k in SquatCoach.cue_priority}
    p = SpeechPolicy(d, priority=SquatCoach.cue_priority)
    assert p.offer(Cue(0.0, "hips_rising"), 0.0) == Decision.PLAY
    assert p.offer(Cue(0.1, "rep_1"), 0.1) == Decision.INTERRUPT
    with pytest.raises(ValueError):
        p.offer(Cue(0.2, "hips_up"), 0.2)


# ----------------------------------------------------------------------------
# AC-21 permanent cache
# ----------------------------------------------------------------------------
def sha(phrase):
    return hashlib.sha1(phrase.encode("utf-8")).hexdigest()


def _empty_path(tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(empty))


def test_co_ac21_permanent_cache_layout_and_reuse(tmp_path, monkeypatch):
    root = tmp_path / "cacheroot"
    monkeypatch.setenv("FITNESS_COACH_CACHE", str(root))
    phrases = {"go_lower": "lower", "push_up": "up", "stand_up": "up", "hips_up": "hips up"}
    prio = {"go_lower": 1, "push_up": 2, "stand_up": 2, "hips_up": 3}
    sp1 = Speaker(phrases=phrases, priority=prio, backend=FakeBackend())
    d = root / "speech" / "r220"
    expected = sorted(f"{sha(p)}.wav" for p in set(phrases.values()))
    assert sorted(os.listdir(d)) == expected  # "up" recorded once
    assert len(expected) == 3
    assert not (root / "speech" / "r220" / "go_lower.wav").exists()
    for k, ph in phrases.items():
        info = sf.info(str(d / f"{sha(ph)}.wav"))
        assert abs(sp1.durations[k] - info.frames / info.samplerate) < 1e-6
        assert info.samplerate == 22050
    assert sp1.durations["push_up"] == sp1.durations["stand_up"]
    mtimes = {f: (d / f).stat().st_mtime_ns for f in expected}
    # second construction: `say` unavailable -> everything must come from the cache
    _empty_path(tmp_path, monkeypatch)
    sp2 = Speaker(phrases=phrases, priority=prio, backend=FakeBackend())
    assert sp2.durations == sp1.durations
    assert {f: (d / f).stat().st_mtime_ns for f in expected} == mtimes


def test_co_ac21_full_coach_phrase_set_reuse_and_distinct_files(pushup_speaker, tmp_path, monkeypatch):
    """Seed the permanent cache from the AC-20 fixture's WAVs (no re-recording of the 34 phrases)."""
    sp0, _, wav_dir = pushup_speaker
    root = tmp_path / "cacheroot"
    monkeypatch.setenv("FITNESS_COACH_CACHE", str(root))
    d = root / "speech" / "r220"
    d.mkdir(parents=True)
    distinct = set(PushupCoach.cue_text.values())
    assert len(distinct) == 34  # push_up "up" is the only "up"
    for kind, phrase in PushupCoach.cue_text.items():
        shutil.copyfile(wav_dir / f"{kind}.wav", d / f"{sha(phrase)}.wav")
    assert sorted(os.listdir(d)) == sorted(f"{sha(p)}.wav" for p in distinct)
    # with no `say` at all, the full set is reused: same durations, nothing re-recorded
    _empty_path(tmp_path, monkeypatch)
    mtimes = {f: (d / f).stat().st_mtime_ns for f in os.listdir(d)}
    sp2 = Speaker(phrases=PushupCoach.cue_text, priority=PushupCoach.cue_priority, backend=FakeBackend())
    assert set(sp2.durations) == set(PushupCoach.cue_text)
    assert sp2.durations == pytest.approx(sp0.durations, abs=1e-6)
    assert {f: (d / f).stat().st_mtime_ns for f in os.listdir(d)} == mtimes
    monkeypatch.undo()
    monkeypatch.setenv("FITNESS_COACH_CACHE", str(root))
    # squat coach adds only its two extra phrases ("lower" and "up" are shared): 36 distinct in total
    Speaker(phrases=SquatCoach.cue_text, priority=SquatCoach.cue_priority, backend=FakeBackend())
    distinct_all = distinct | set(SquatCoach.cue_text.values())
    assert len(distinct_all) == 36
    assert sorted(os.listdir(d)) == sorted(f"{sha(p)}.wav" for p in distinct_all)


def test_co_ac21_rate_directory_and_default_root(tmp_path, monkeypatch):
    monkeypatch.delenv("FITNESS_COACH_CACHE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    phrases, prio = {"go_lower": "lower"}, {"go_lower": 1}
    Speaker(rate_wpm=300, phrases=phrases, priority=prio, backend=FakeBackend())
    f = tmp_path / ".cache" / "fitness-coach" / "speech" / "r300" / f"{sha('lower')}.wav"
    assert f.exists()
    assert not (tmp_path / ".cache" / "fitness-coach" / "speech" / "r220").exists()


def test_co_ac21_garbage_file_is_rerecorded(tmp_path, monkeypatch):
    root = tmp_path / "cacheroot"
    monkeypatch.setenv("FITNESS_COACH_CACHE", str(root))
    phrases, prio = {"go_lower": "lower", "hips_up": "hips up"}, {"go_lower": 1, "hips_up": 3}
    sp1 = Speaker(phrases=phrases, priority=prio, backend=FakeBackend())
    f = root / "speech" / "r220" / f"{sha('lower')}.wav"
    f.write_bytes(b"this is not a wav file")
    sp2 = Speaker(phrases=phrases, priority=prio, backend=FakeBackend())
    info = sf.info(str(f))
    assert info.frames > 0
    assert sp2.durations == pytest.approx(sp1.durations, abs=1e-6)


def test_co_ac21_garbage_without_say_cannot_be_recovered(tmp_path, monkeypatch):
    root = tmp_path / "cacheroot"
    monkeypatch.setenv("FITNESS_COACH_CACHE", str(root))
    phrases, prio = {"go_lower": "lower"}, {"go_lower": 1}
    Speaker(phrases=phrases, priority=prio, backend=FakeBackend())
    (root / "speech" / "r220" / f"{sha('lower')}.wav").write_bytes(b"garbage")
    _empty_path(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError):
        Speaker(phrases=phrases, priority=prio, backend=FakeBackend())


def test_co_ac21_explicit_cache_dir_unchanged_behaviour(tmp_path, monkeypatch):
    monkeypatch.setenv("FITNESS_COACH_CACHE", str(tmp_path / "permanent"))
    cache = tmp_path / "explicit"
    cache.mkdir()
    phrases, prio = {"go_lower": "lower", "push_up": "up"}, {"go_lower": 1, "push_up": 2}
    Speaker(phrases=phrases, priority=prio, backend=FakeBackend(), cache_dir=cache)
    assert sorted(os.listdir(cache)) == ["go_lower.wav", "push_up.wav"]
    assert not (tmp_path / "permanent").exists()
    # explicit dir: recorded fresh every time (overwritten), so it needs `say`
    (cache / "go_lower.wav").write_bytes(b"junk")
    Speaker(phrases=phrases, priority=prio, backend=FakeBackend(), cache_dir=cache)
    assert sf.info(str(cache / "go_lower.wav")).frames > 0
    _empty_path(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError):
        Speaker(phrases=phrases, priority=prio, backend=FakeBackend(), cache_dir=cache)


# ----------------------------------------------------------------------------
# AC-22 backward compatibility
# ----------------------------------------------------------------------------
def test_co_ac22_default_policy_unchanged():
    d = {"go_lower": 0.5, "stand_up": 0.4, "chest_up": 0.6, "hips_rising": 0.6}
    a = SpeechPolicy(dict(d))
    b = SpeechPolicy(dict(d), priority=None)
    c = SpeechPolicy(dict(d), priority=PRIORITY)
    for p in (a, b, c):
        assert p.offer(Cue(0.0, "go_lower"), 0.0) == Decision.PLAY
        assert p.offer(Cue(0.1, "stand_up"), 0.1) == Decision.INTERRUPT
        assert p.offer(Cue(0.2, "go_lower"), 0.2) == Decision.SKIP_BUSY
        assert p.offer(Cue(0.3, "chest_up"), 0.3) == Decision.INTERRUPT
        with pytest.raises(ValueError):
            p.offer(Cue(0.4, "rep_1"), 0.4)
        with pytest.raises(ValueError):
            p.offer(Cue(0.4, "hips_up"), 0.4)
    assert PHRASES == CUE_TEXT
    assert PRIORITY == {"hips_rising": 4, "chest_up": 3, "stand_up": 2, "go_lower": 1}
    with pytest.raises(ValueError):
        SpeechPolicy({"go_lower": 0.5})
    with pytest.raises(ValueError):
        SpeechPolicy({**d, "rep_1": 0.5})  # default priority has exactly the 4 squat kinds


@pytest.fixture(scope="session")
def squat_speaker(tmp_path_factory):
    """One default (no phrases/priority) squat Speaker, shared by the AC-22 tests."""
    cache = tmp_path_factory.mktemp("sq_speech")
    return Speaker(cache_dir=cache, backend=FakeBackend()), cache


def test_co_ac22_speaker_default_is_squat_phrases(squat_speaker):
    sp, cache = squat_speaker
    assert set(sp.durations) == set(PHRASES)
    assert sorted(os.listdir(cache)) == sorted(f"{k}.wav" for k in PHRASES)


def test_co_ac22_speaker_accepts_events_cue(squat_speaker):
    sp, _ = squat_speaker
    assert sp.handle(events.Cue(9000.0, "go_lower"), 9000.0) == Decision.PLAY


# ----------------------------------------------------------------------------
# AC-28 speech errors
# ----------------------------------------------------------------------------
def test_co_ac28_phrases_without_matching_priority(tmp_path):
    with pytest.raises(ValueError):
        Speaker(phrases=PUSHUP_CUE_TEXT, cache_dir=tmp_path, backend=FakeBackend())
    with pytest.raises(ValueError):
        Speaker(priority=PUSHUP_PRIORITY, cache_dir=tmp_path, backend=FakeBackend())
    with pytest.raises(ValueError):
        Speaker(phrases={"go_lower": "lower", "x": "ex"}, priority={"go_lower": 1}, cache_dir=tmp_path,
                backend=FakeBackend())
    assert os.listdir(tmp_path) == []  # nothing recorded for a rejected configuration


def test_co_ac28_policy_durations_must_match_priority():
    squat_durations = {"go_lower": 0.5, "stand_up": 0.4, "chest_up": 0.6, "hips_rising": 0.6}
    with pytest.raises(ValueError):
        SpeechPolicy(squat_durations, priority=PUSHUP_PRIORITY)
    pu = {k: 0.5 for k in PUSHUP_PRIORITY}
    with pytest.raises(ValueError):
        SpeechPolicy(pu)  # default priority
    with pytest.raises(ValueError):
        SpeechPolicy({**pu, "extra": 0.5}, priority=PUSHUP_PRIORITY)
    SpeechPolicy(pu, priority=PUSHUP_PRIORITY)  # ok


def test_co_ac28_priority_value_types():
    d = {"go_lower": 0.5}
    with pytest.raises(TypeError):
        SpeechPolicy(d, priority={"go_lower": True})
    with pytest.raises(TypeError):
        SpeechPolicy(d, priority={"go_lower": 1.5})
    with pytest.raises(TypeError):
        SpeechPolicy(d, priority={"go_lower": "1"})
    SpeechPolicy(d, priority={"go_lower": 1})


def test_co_ac28_speaker_priority_true_is_type_error(tmp_path):
    with pytest.raises(TypeError):
        Speaker(phrases={"go_lower": "lower"}, priority={"go_lower": True}, cache_dir=tmp_path,
                backend=FakeBackend())


def test_co_ac28_equal_priority_skip_busy():
    p = SpeechPolicy({"a": 0.5, "b": 0.5}, priority={"a": 2, "b": 2})
    assert p.offer(Cue(0.0, "a"), 0.0) == Decision.PLAY
    assert p.offer(Cue(0.1, "b"), 0.1) == Decision.SKIP_BUSY


# ----------------------------------------------------------------------------
# AC-23 / AC-29 demos and runner
# ----------------------------------------------------------------------------
def _run_mod(mod, *args):
    return subprocess.run([sys.executable, "-m", f"fitness_coach.{mod}", *args],
                          capture_output=True, text=True, cwd=ROOT, timeout=180)


@pytest.mark.parametrize("mod", ["pushup_demo", "squat_demo"])
def test_co_ac23_demo_help(mod):
    r = _run_mod(mod, "--help")
    assert r.returncode == 0, r.stderr
    for opt in ("--source", "--speak", "--rate", "--device", "--min-confidence"):
        assert opt in r.stdout


@pytest.mark.parametrize("mod", ["pushup_demo", "squat_demo"])
def test_co_ac29_demo_bad_source(mod):
    r = _run_mod(mod, "--source", "/nonexistent.mov")
    assert r.returncode == 1
    assert "cannot open" in r.stderr


@pytest.mark.parametrize("mod", ["pushup_demo", "squat_demo"])
def test_co_ac29_demo_bad_source_with_speak_exits_before_recording(mod, tmp_path):
    env = dict(os.environ, FITNESS_COACH_CACHE=str(tmp_path / "cache"))
    r = subprocess.run([sys.executable, "-m", f"fitness_coach.{mod}", "--speak", "--source", "/nonexistent.mov"],
                       capture_output=True, text=True, cwd=ROOT, timeout=180, env=env)
    assert r.returncode == 1
    assert "cannot open" in r.stderr
    assert not (tmp_path / "cache").exists()  # no recording happened


def test_co_contract_runner_run_signature_and_bad_source(capsys):
    from fitness_coach.runner import run

    rc = run(PushupCoach, ["--source", "/nonexistent.mov"], prog="x")
    assert rc == 1
    assert "cannot open" in capsys.readouterr().err
    rc = run(SquatCoach, ["--source", "/nonexistent.mov"])
    assert rc == 1
    assert "cannot open" in capsys.readouterr().err


def test_co_contract_demo_main_functions(capsys):
    from fitness_coach import pushup_demo, squat_demo

    assert pushup_demo.main(["--source", "/nonexistent.mov"]) == 1
    assert "cannot open" in capsys.readouterr().err
    assert squat_demo.main(["--source", "/nonexistent.mov"]) == 1
    assert "cannot open" in capsys.readouterr().err


def test_co_contract_runner_help_exits_zero(capsys):
    from fitness_coach.runner import run

    with pytest.raises(SystemExit) as ei:
        run(PushupCoach, ["--help"], prog="pushup_demo")
    assert ei.value.code == 0
    out = capsys.readouterr().out
    assert "--source" in out and "--speak" in out and "--rate" in out
