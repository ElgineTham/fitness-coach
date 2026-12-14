"""Speech for live squat cues: a pure priority policy plus a pre-recorded speaker."""

from __future__ import annotations

import enum
import math
import os
import subprocess
import tempfile
from collections.abc import Mapping

import soundfile

from fitness_coach.squat import CUE_TEXT, Cue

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


class SpeechPolicy:
    def __init__(self, durations: Mapping[str, float], stale_after_s: float = 0.3):
        keys = set(durations.keys())
        missing = set(PRIORITY) - keys
        extra = keys - set(PRIORITY)
        if missing:
            raise ValueError(f"durations missing kinds: {sorted(missing)}")
        if extra:
            raise ValueError(f"durations has unknown kinds: {sorted(extra)}")
        self._durations = {
            k: _check_positive_finite(durations[k], f"duration[{k}]") for k in PRIORITY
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
        if cue.kind not in PRIORITY:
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
        elif PRIORITY[cue.kind] > PRIORITY[self._kind]:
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


class Speaker:
    def __init__(
        self,
        rate_wpm: int = 220,
        cache_dir: str | os.PathLike | None = None,
        stale_after_s: float = 0.3,
        backend: object | None = None,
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

        if cache_dir is None:
            cache_dir = tempfile.mkdtemp(prefix="fitness-coach-speech-")
        else:
            os.makedirs(cache_dir, exist_ok=True)

        self._samples: dict[str, object] = {}
        self._samplerate: int = 22050
        durations: dict[str, float] = {}
        for kind, phrase in PHRASES.items():
            path = os.path.join(os.fspath(cache_dir), f"{kind}.wav")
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
                    f"'say' failed for {kind!r} with exit code {result.returncode}"
                )
            try:
                samples, samplerate = soundfile.read(path)
            except Exception as exc:
                raise RuntimeError(f"cannot read recording {path}: {exc}") from exc
            self._samples[kind] = samples
            self._samplerate = int(samplerate)
            durations[kind] = len(samples) / samplerate

        self._durations = durations
        self._policy = SpeechPolicy(durations, stale_after_s)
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
