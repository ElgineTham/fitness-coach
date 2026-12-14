"""Speech for live squat cues: a pure priority policy plus a pre-recorded speaker."""

from __future__ import annotations

import enum
import hashlib
import math
import os
import subprocess
import tempfile
from collections.abc import Mapping

import soundfile

from fitness_coach.events import Cue
from fitness_coach.squat import CUE_TEXT

PHRASES: dict[str, str] = dict(CUE_TEXT)

PRIORITY: dict[str, int] = {
    "hips_rising": 4,
    "chest_up": 3,
    "stand_up": 2,
    "go_lower": 1,
}

_EPS = 1e-9


class Decision(str, enum.Enum):
    PLAY = "play"
    INTERRUPT = "interrupt"
    SKIP_BUSY = "skip_busy"
    SKIP_STALE = "skip_stale"


def _check_positive_finite(value, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return v


def _check_now(now) -> float:
    if isinstance(now, bool) or not isinstance(now, (int, float)):
        raise TypeError(f"now must be int or float, got {type(now).__name__}")
    if not math.isfinite(now):
        raise ValueError(f"now must be finite, got {now!r}")
    return float(now)


def _check_priority(priority: Mapping[str, int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k, v in priority.items():
        if isinstance(v, bool) or not isinstance(v, int):
            raise TypeError(f"priority[{k!r}] must be an int, got {type(v).__name__}")
        out[k] = v
    return out


class SpeechPolicy:
    def __init__(
        self,
        durations: Mapping[str, float],
        stale_after_s: float = 0.3,
        priority: Mapping[str, int] | None = None,
    ):
        prio = PRIORITY if priority is None else priority
        keys = set(durations.keys())
        missing = set(prio) - keys
        extra = keys - set(prio)
        if missing:
            raise ValueError(f"durations missing kinds: {sorted(missing)}")
        if extra:
            raise ValueError(f"durations has unknown kinds: {sorted(extra)}")
        self._priority = _check_priority(prio)
        self._durations = {
            k: _check_positive_finite(durations[k], f"duration[{k}]") for k in self._priority
        }
        self._stale_after_s = _check_positive_finite(stale_after_s, "stale_after_s")
        self._kind: str | None = None
        self._end = 0.0
        self._last_now: float | None = None

    def _playing(self, now: float) -> bool:
        return self._kind is not None and now < self._end - _EPS

    def offer(self, cue: Cue, now: float) -> Decision:
        if not isinstance(cue, Cue):
            raise TypeError(f"cue must be a Cue, got {type(cue).__name__}")
        if cue.kind not in self._priority:
            raise ValueError(f"unknown cue kind {cue.kind!r}")
        now = _check_now(now)
        if self._last_now is not None and now < self._last_now:
            raise ValueError("now went backwards")
        if cue.t > now + _EPS:
            raise ValueError("cue is from the future")

        self._last_now = now
        if now - cue.t > self._stale_after_s + _EPS:
            return Decision.SKIP_STALE
        if not self._playing(now):
            decision = Decision.PLAY
        elif self._priority[cue.kind] > self._priority[self._kind]:
            decision = Decision.INTERRUPT
        else:
            return Decision.SKIP_BUSY
        self._kind = cue.kind
        self._end = now + self._durations[cue.kind]
        return decision

    def current(self, now: float) -> str | None:
        now = _check_now(now)
        return self._kind if self._playing(now) else None

    def reset(self) -> None:
        self._kind = None
        self._end = 0.0
        self._last_now = None


class _SoundDeviceBackend:
    def play(self, samples, samplerate: int) -> None:
        import sounddevice

        sounddevice.play(samples, samplerate)

    def stop(self) -> None:
        import sounddevice

        sounddevice.stop()


def _record(path: str, phrase: str, rate_wpm: int, label: str) -> None:
    cmd = [
        "say", "-r", str(rate_wpm), "--data-format=LEI16@22050",
        "-o", path, phrase,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True)
    except OSError as exc:
        raise RuntimeError(f"cannot run 'say': {exc}") from exc
    if result.returncode != 0:
        raise RuntimeError(
            f"'say' failed for {label!r} with exit code {result.returncode}"
        )


def _read(path: str):
    try:
        return soundfile.read(path)
    except Exception as exc:
        raise RuntimeError(f"cannot read recording {path}: {exc}") from exc


def _cache_root() -> str:
    env = os.environ.get("FITNESS_COACH_CACHE")
    if env:
        return env
    return os.path.join(os.path.expanduser("~"), ".cache", "fitness-coach")


class Speaker:
    def __init__(
        self,
        rate_wpm: int = 220,
        cache_dir: str | os.PathLike | None = None,
        stale_after_s: float = 0.3,
        backend: object | None = None,
        phrases: Mapping[str, str] | None = None,
        priority: Mapping[str, int] | None = None,
    ) -> None:
        if isinstance(rate_wpm, bool) or not isinstance(rate_wpm, int):
            raise TypeError(f"rate_wpm must be int, got {type(rate_wpm).__name__}")
        if not 100 <= rate_wpm <= 400:
            raise ValueError(f"rate_wpm must be in [100, 400], got {rate_wpm}")
        if backend is not None and not (
            callable(getattr(backend, "play", None))
            and callable(getattr(backend, "stop", None))
        ):
            raise TypeError("backend must have callable play() and stop()")
        _check_positive_finite(stale_after_s, "stale_after_s")
        phrases_map = dict(PHRASES if phrases is None else phrases)
        prio_map = PRIORITY if priority is None else priority
        if set(phrases_map) != set(prio_map):
            raise ValueError("phrases and priority must have identical keys")
        _check_priority(prio_map)

        self._samples: dict[str, object] = {}
        self._samplerate: int = 22050
        durations: dict[str, float] = {}

        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)
            for kind, phrase in phrases_map.items():
                path = os.path.join(os.fspath(cache_dir), f"{kind}.wav")
                _record(path, phrase, rate_wpm, kind)
                samples, samplerate = _read(path)
                self._samples[kind] = samples
                self._samplerate = int(samplerate)
                durations[kind] = len(samples) / samplerate
        else:
            directory = os.path.join(_cache_root(), "speech", f"r{rate_wpm}")
            os.makedirs(directory, exist_ok=True)
            by_phrase: dict[str, tuple[object, int]] = {}
            for kind, phrase in phrases_map.items():
                if phrase not in by_phrase:
                    digest = hashlib.sha1(phrase.encode("utf-8")).hexdigest()
                    path = os.path.join(directory, f"{digest}.wav")
                    loaded = None
                    if os.path.exists(path):
                        try:
                            loaded = soundfile.read(path)
                        except Exception:
                            loaded = None
                    if loaded is None:
                        _record(path, phrase, rate_wpm, kind)
                        loaded = _read(path)
                    by_phrase[phrase] = loaded
                samples, samplerate = by_phrase[phrase]
                self._samples[kind] = samples
                self._samplerate = int(samplerate)
                durations[kind] = len(samples) / samplerate

        self._durations = durations
        self._policy = SpeechPolicy(durations, stale_after_s, prio_map)
        self._closed = False
        self._backend = backend if backend is not None else _SoundDeviceBackend()

    @property
    def durations(self) -> dict[str, float]:
        return dict(self._durations)

    def handle(self, cue: Cue, now: float) -> Decision:
        decision = self._policy.offer(cue, now)
        if decision is Decision.INTERRUPT:
            self._backend.stop()
        if decision in (Decision.PLAY, Decision.INTERRUPT):
            self._backend.play(self._samples[cue.kind], self._samplerate)
        return decision

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._backend.stop()
