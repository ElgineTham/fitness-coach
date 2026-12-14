"""Shared events and cue vocabulary for all coaches."""

from __future__ import annotations

from dataclasses import dataclass

MAX_SPOKEN_REP = 30

_NUMBER_WORDS = [
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty",
    "twenty-one", "twenty-two", "twenty-three", "twenty-four", "twenty-five",
    "twenty-six", "twenty-seven", "twenty-eight", "twenty-nine", "thirty",
]

REP_CUE_TEXT: dict[str, str] = {
    f"rep_{i}": word for i, word in enumerate(_NUMBER_WORDS, start=1)
}

MAX_ANNOUNCED_HOLD_S = 300

_TENS_WORDS = {1: "ten", 2: "twenty", 3: "thirty", 4: "forty", 5: "fifty"}
_MINUTE_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def _hold_text(seconds: int) -> str:
    minutes, rest = divmod(seconds, 60)
    if minutes == 0:
        return f"{_TENS_WORDS[rest // 10]} seconds"
    unit = "minute" if minutes == 1 else "minutes"
    base = f"{_MINUTE_WORDS[minutes]} {unit}"
    if rest == 0:
        return base
    return f"{base} {_TENS_WORDS[rest // 10]}"


HOLD_CUE_TEXT: dict[str, str] = {
    f"hold_{s}": _hold_text(s) for s in range(10, MAX_ANNOUNCED_HOLD_S + 1, 10)
}

ALL_CUE_TEXT: dict[str, str] = {
    "go_lower": "lower",
    "stand_up": "up",
    "chest_up": "chest up",
    "hips_rising": "chest first",
    "push_up": "up",
    "hips_up": "hips up",
    "hips_down": "hips down",
    "sit_up": "up",
    "hold_start": "go",
    **HOLD_CUE_TEXT,
    **REP_CUE_TEXT,
}


@dataclass(frozen=True)
class SetStarted:
    t: float


@dataclass(frozen=True)
class Cue:
    t: float
    kind: str

    @property
    def text(self) -> str:
        return ALL_CUE_TEXT[self.kind]


@dataclass(frozen=True)
class SetEnded:
    t: float
    reps: int


@dataclass(frozen=True)
class Gauge:
    """A depth gauge: `value` moves from `start` toward `goal`; lower is better."""

    label: str
    value: float | None
    target: float
    start: float
    goal: float

    @property
    def reached(self) -> bool:
        return self.value is not None and self.value <= self.target + 1e-9

    @property
    def fraction(self) -> float | None:
        if self.value is None:
            return None
        frac = (self.start - self.value) / (self.start - self.goal)
        return min(1.0, max(0.0, frac))
