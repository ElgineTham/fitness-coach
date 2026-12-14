"""Guided live sit-up coach: cue logic over a stream of side-view poses."""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass

from fitness_coach.events import (
    MAX_SPOKEN_REP,
    REP_CUE_TEXT,
    Cue,
    Gauge,
    SetEnded,
    SetStarted,
)
from fitness_coach.pose import Pose
from fitness_coach.squat import _angle_between, knee_angle

_EPS = 1e-9

SITUP_CUE_TEXT: dict[str, str] = {"sit_up": "up"}
SITUP_PRIORITY: dict[str, int] = {"sit_up": 1}


def hip_angle(
    shoulder: tuple[float, float],
    hip: tuple[float, float],
    knee: tuple[float, float],
) -> float:
    """Angle at the hip, in [0, 180] degrees."""
    return _angle_between(
        shoulder[0] - hip[0], shoulder[1] - hip[1], knee[0] - hip[0], knee[1] - hip[1]
    )


@dataclass(frozen=True, kw_only=True)
class SitupConfig:
    top_hip_angle: float = 70.0
    rise_hip_angle: float = 100.0
    rest_hip_angle: float = 115.0
    knee_max_deg: float = 130.0
    smoothing_frames: int = 3
    go_up_repeat_s: float = 1.5
    idle_timeout_s: float = 5.0


def _validate_config(c: SitupConfig) -> None:
    if isinstance(c.smoothing_frames, bool) or not isinstance(c.smoothing_frames, int):
        raise TypeError("smoothing_frames must be an int")
    if not (0 < c.top_hip_angle < c.rise_hip_angle < c.rest_hip_angle <= 180):
        raise ValueError("need 0 < top_hip_angle < rise_hip_angle < rest_hip_angle <= 180")
    if not (0 < c.knee_max_deg <= 180):
        raise ValueError("knee_max_deg must be in (0, 180]")
    for name in ("go_up_repeat_s", "idle_timeout_s"):
        v = getattr(c, name)
        if not (v > 0) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number > 0")
    if not (1 <= c.smoothing_frames <= 9):
        raise ValueError("smoothing_frames must be in [1, 9]")


@dataclass(frozen=True)
class SitupRepCompleted:
    t: float
    rep: int
    min_hip_angle: float
    duration_s: float


Event = SetStarted | Cue | SitupRepCompleted | SetEnded


def _elapsed_ok(elapsed: float, duration: float) -> bool:
    return elapsed >= duration - _EPS


class SitupCoach:
    name = "situp"
    cue_text: dict[str, str] = {**SITUP_CUE_TEXT, **REP_CUE_TEXT}
    cue_priority: dict[str, int] = {**SITUP_PRIORITY, **{k: 5 for k in REP_CUE_TEXT}}

    def __init__(self, config: SitupConfig | None = None) -> None:
        if config is None:
            config = SitupConfig()
        _validate_config(config)
        self._cfg = config
        self._phase = "idle"
        self._reps = 0
        self._prev_t: float | None = None
        self._rest_since = 0.0
        self._rise_start = 0.0
        self._timer = 0.0
        self._h_min = math.inf
        self._win: deque[float] = deque(maxlen=config.smoothing_frames)
        self._last_h: float | None = None

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def reps(self) -> int:
        return self._reps

    @property
    def gauge(self) -> Gauge:
        return Gauge("HIP", self._last_h, self._cfg.top_hip_angle, 170.0, 50.0)

    def _select(self, pose: Pose | None) -> float | None:
        """Return the raw hip angle, or None if the frame is skipped."""
        if pose is None:
            return None
        best = None
        best_conf = -1.0
        for side in ("left", "right"):
            pts = [pose.keypoint(f"{side}_{j}") for j in ("shoulder", "hip", "knee", "ankle")]
            if not all(p.visible for p in pts):
                continue
            conf = sum(p.confidence for p in pts) / 4.0
            if conf > best_conf:  # strict: tie keeps left
                best_conf = conf
                best = pts
        if best is None:
            return None
        sh, hip, knee, ankle = ((p.x, p.y) for p in best)
        try:
            if knee_angle(hip, knee, ankle) > self._cfg.knee_max_deg + _EPS:
                return None
            return hip_angle(sh, hip, knee)
        except ValueError:
            return None

    def update(self, pose: Pose | None, t: float) -> list[Event]:
        if pose is not None and not isinstance(pose, Pose):
            raise TypeError("pose must be a Pose or None")
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise TypeError("t must be an int or float")
        if math.isnan(t) or math.isinf(t):
            raise ValueError("t must be finite")
        if self._prev_t is not None and t < self._prev_t:
            raise ValueError("t must not decrease")

        raw = self._select(pose)  # computed before any mutation
        cfg = self._cfg
        self._prev_t = t

        set_started = False
        rep_done: SitupRepCompleted | None = None
        set_ended: SetEnded | None = None
        due_up = False

        h: float | None = None
        if raw is not None:
            self._win.append(raw)
            h = statistics.median(self._win)
            self._last_h = h

        if self._phase == "rest" and _elapsed_ok(t - self._rest_since, cfg.idle_timeout_s):
            set_ended = SetEnded(t, self._reps)  # S2: every call, before S3
            self._phase = "idle"
        elif h is not None:
            phase = self._phase
            if phase in ("idle", "rest"):
                if h < cfg.rise_hip_angle - _EPS:
                    if phase == "idle":
                        set_started = True
                        self._reps = 0
                    due_up = True
                    self._phase = "rising"
                    self._rise_start = self._timer = t
                    self._h_min = h
            elif phase == "rising":
                if h < self._h_min:
                    self._h_min = h
                if h <= cfg.top_hip_angle + _EPS:
                    self._reps += 1
                    rep_done = SitupRepCompleted(
                        t, self._reps, self._h_min, t - self._rise_start
                    )
                    self._phase = "up"
                elif h >= cfg.rest_hip_angle - _EPS:
                    self._phase = "rest"
                    self._rest_since = t
                elif _elapsed_ok(t - self._timer, cfg.go_up_repeat_s):
                    due_up = True
                    self._timer = t
            elif phase == "up":
                if h >= cfg.rest_hip_angle - _EPS:
                    self._phase = "rest"
                    self._rest_since = t

        events: list[Event] = []
        if set_started:
            events.append(SetStarted(t))
        if due_up:
            events.append(Cue(t, "sit_up"))
        if rep_done is not None:
            if rep_done.rep <= MAX_SPOKEN_REP:
                events.append(Cue(t, f"rep_{rep_done.rep}"))
            events.append(rep_done)
        if set_ended is not None:
            events.append(set_ended)
        return events
