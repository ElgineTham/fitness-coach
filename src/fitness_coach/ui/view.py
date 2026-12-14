"""Pure view logic: turns coach state and events into what the screen shows."""

from __future__ import annotations

import math
from dataclasses import dataclass

from fitness_coach.coach import COACHES
from fitness_coach.events import ALL_CUE_TEXT, Cue, Gauge, SetEnded, SetStarted
from fitness_coach.plank import PlankHoldEnded, PlankHoldStarted
from fitness_coach.pushup import PushupRepCompleted
from fitness_coach.situp import SitupRepCompleted
from fitness_coach.squat import RepCompleted

DISPLAY_NAME = {
    "squat": "SQUAT",
    "pushup": "PUSH-UP",
    "situp": "SIT-UP",
    "plank": "PLANK",
}

REP_BANNER_S = 1.2
REP_FLASH_S = 0.6
WARN_BANNER_S = 1.5
CALLOUT_BANNER_S = 1.5

FORM_CUES = ("chest_up", "hips_rising", "hips_up", "hips_down")
REP_EVENTS = (RepCompleted, PushupRepCompleted, SitupRepCompleted)

_EPS = 1e-9
_KEEP_S = 60.0
_MAX_CALLOUT_S = 300

_ANGLE_FIELD = {
    "squat": ("min_knee_angle", "KNEE"),
    "pushup": ("min_elbow_angle", "ELBOW"),
    "situp": ("min_hip_angle", "HIP"),
}

_GUIDANCE = {
    "squat": {
        "down": ("guide", "LOWER", "arrow_down"),
        "up": ("guide", "UP", "arrow_up"),
        "top": ("info", "READY", None),
        "idle": ("info", "GET INTO POSITION", None),
    },
    "pushup": {
        "down": ("guide", "LOWER", "arrow_down"),
        "up": ("guide", "UP", "arrow_up"),
        "top": ("info", "READY", None),
        "idle": ("info", "GET INTO PLANK POSITION", None),
    },
    "situp": {
        "rising": ("guide", "UP", "curl_up"),
        "up": ("guide", "LIE BACK", "arrow_down"),
        "rest": ("info", "READY", None),
        "idle": ("info", "LIE DOWN, KNEES BENT", None),
    },
    "plank": {
        "holding": ("info", "HOLD", None),
        "idle": ("info", "GET INTO A FOREARM PLANK", None),
    },
}

_WARN_ICON = {
    "chest_up": "warning_up",
    "hips_rising": "warning_up",
    "hips_up": "warning_up",
    "hips_down": "warning_down",
}


@dataclass(frozen=True)
class Banner:
    kind: str
    text: str
    icon: str | None


@dataclass(frozen=True)
class Summary:
    exercise: str
    reps: int | None
    hold_s: float | None
    best_angle: float | None
    best_label: str | None
    cue_counts: dict[str, int]


@dataclass(frozen=True)
class ViewState:
    exercise: str
    phase: str
    banner: Banner
    chip: str | None
    reps: int | None
    rep_flash: bool
    gauge: Gauge | None
    hold_s: float | None
    next_callout_s: int | None
    summary: Summary | None
    tracking: bool


def _within(t: float, t_event: float, limit: float) -> bool:
    d = t - t_event
    return d >= 0 and d <= limit + _EPS


class ViewTracker:
    def __init__(self, coach_name: str) -> None:
        if coach_name not in COACHES:
            raise ValueError(f"unknown coach {coach_name!r}")
        self._name = coach_name
        self._reps: list[tuple[float, int]] = []
        self._cues: list[tuple[float, str]] = []
        self._summary: Summary | None = None
        self._set_cues: dict[str, int] = {}
        self._set_angles: list[float] = []
        self._tracking = False
        self._latest = -math.inf

    def feed(self, events: list, coach, t: float, tracking: bool) -> None:
        self._tracking = bool(tracking)
        self._latest = max(self._latest, t)
        for ev in events:
            if isinstance(ev, REP_EVENTS):
                self._reps.append((t, ev.rep))
                field_name = _ANGLE_FIELD[self._name][0] if self._name in _ANGLE_FIELD else None
                if field_name is not None and hasattr(ev, field_name):
                    self._set_angles.append(float(getattr(ev, field_name)))
            elif isinstance(ev, Cue):
                self._cues.append((t, ev.kind))
                if ev.kind in FORM_CUES:
                    self._set_cues[ev.kind] = self._set_cues.get(ev.kind, 0) + 1
            elif isinstance(ev, (SetStarted, PlankHoldStarted)):
                self._summary = None
                self._set_cues = {}
                self._set_angles = []
            elif isinstance(ev, SetEnded):
                self._summary = self._make_summary(reps=ev.reps, hold_s=None)
            elif isinstance(ev, PlankHoldEnded):
                self._summary = self._make_summary(reps=None, hold_s=ev.duration_s)
        cutoff = self._latest - _KEEP_S
        if len(self._reps) > 50:
            self._reps = [r for r in self._reps if r[0] >= cutoff]
        if len(self._cues) > 50:
            self._cues = [c for c in self._cues if c[0] >= cutoff]

    def _make_summary(self, reps: int | None, hold_s: float | None) -> Summary:
        angle_info = _ANGLE_FIELD.get(self._name)
        best = min(self._set_angles) if self._set_angles else None
        return Summary(
            exercise=DISPLAY_NAME[self._name],
            reps=reps,
            hold_s=hold_s,
            best_angle=best if angle_info else None,
            best_label=angle_info[1] if angle_info else None,
            cue_counts=dict(self._set_cues),
        )

    def _guidance(self, phase: str) -> Banner:
        table = _GUIDANCE[self._name]
        kind, text, icon = table.get(phase) or table["idle"]
        return Banner(kind, text, icon)

    def state(self, coach, t: float) -> ViewState:
        phase = coach.phase
        guidance = self._guidance(phase)
        banner = guidance
        chip: str | None = None

        recent_rep = [(te, n) for te, n in self._reps if _within(t, te, REP_BANNER_S)]
        recent_hold = [
            (te, k) for te, k in self._cues
            if k.startswith("hold_") and _within(t, te, CALLOUT_BANNER_S)
        ]
        recent_form = [
            (te, k) for te, k in self._cues
            if k in FORM_CUES and _within(t, te, WARN_BANNER_S)
        ]
        if recent_rep:
            banner = Banner("success", f"REP {max(recent_rep, key=lambda r: r[0])[1]}", "check")
        elif recent_hold:
            kind = max(recent_hold, key=lambda r: r[0])[1]
            banner = Banner("success", ALL_CUE_TEXT[kind].upper(), "check")
        elif recent_form:
            kind = max(recent_form, key=lambda r: r[0])[1]
            banner = Banner("warn", ALL_CUE_TEXT[kind].upper(), _WARN_ICON[kind])
            chip = guidance.text if guidance.kind != "info" else None

        rep_flash = any(_within(t, te, REP_FLASH_S) for te, _ in self._reps)

        is_plank = self._name == "plank"
        hold_s: float | None = None
        next_callout: int | None = None
        if is_plank and phase == "holding":
            hold_s = coach.hold_seconds
            nxt = (int(math.floor(hold_s / 10.0)) + 1) * 10
            next_callout = nxt if nxt <= _MAX_CALLOUT_S else None

        return ViewState(
            exercise=DISPLAY_NAME[self._name],
            phase=phase,
            banner=banner,
            chip=chip,
            reps=None if is_plank else coach.reps,
            rep_flash=rep_flash,
            gauge=coach.gauge,
            hold_s=hold_s,
            next_callout_s=next_callout,
            summary=self._summary,
            tracking=self._tracking,
        )
