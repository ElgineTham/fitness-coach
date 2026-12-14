"""Guided live push-up coach: cue logic over a stream of side-view poses."""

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
from fitness_coach.squat import _angle_between, torso_angle

_EPS = 1e-9

PUSHUP_CUE_TEXT: dict[str, str] = {
    "go_lower": "lower",
    "push_up": "up",
    "hips_up": "hips up",
    "hips_down": "hips down",
}

PUSHUP_PRIORITY: dict[str, int] = {
    "hips_up": 3,
    "hips_down": 3,
    "push_up": 2,
    "go_lower": 1,
}

_CUE_ORDER = ("hips_up", "hips_down", "push_up", "go_lower")


def elbow_angle(
    shoulder: tuple[float, float],
    elbow: tuple[float, float],
    wrist: tuple[float, float],
) -> float:
    """Angle at the elbow, in [0, 180] degrees."""
    return _angle_between(
        shoulder[0] - elbow[0],
        shoulder[1] - elbow[1],
        wrist[0] - elbow[0],
        wrist[1] - elbow[1],
    )


def hip_deviation(
    shoulder: tuple[float, float],
    hip: tuple[float, float],
    ankle: tuple[float, float],
) -> float:
    """Body-line deviation at the hip: positive = sag, negative = pike."""
    if shoulder == hip or hip == ankle or shoulder == ankle:
        raise ValueError("coincident points")
    sx, sy = shoulder
    kx, ky = ankle
    dx, dy = kx - sx, ky - sy
    denom = dx * dx + dy * dy
    if denom == 0:
        raise ValueError("coincident points")
    magnitude = 180.0 - _angle_between(
        sx - hip[0], sy - hip[1], kx - hip[0], ky - hip[1]
    )
    s = ((hip[0] - sx) * dx + (hip[1] - sy) * dy) / denom
    p_y = sy + s * dy
    if hip[1] > p_y:
        return magnitude
    if hip[1] < p_y:
        return -magnitude
    return 0.0


@dataclass(frozen=True, kw_only=True)
class PushupConfig:
    bottom_elbow_angle: float = 90.0
    descent_elbow_angle: float = 105.0
    lockout_elbow_angle: float = 120.0
    plank_min_deg: float = 50.0
    smoothing_frames: int = 3
    go_lower_repeat_s: float = 1.5
    hip_limit_deg: float = 15.0
    hip_hold_s: float = 0.2
    hip_cooldown_s: float = 3.0
    idle_timeout_s: float = 5.0


def _validate_config(c: PushupConfig) -> None:
    if isinstance(c.smoothing_frames, bool) or not isinstance(c.smoothing_frames, int):
        raise TypeError("smoothing_frames must be an int")
    if not (0 < c.bottom_elbow_angle < c.descent_elbow_angle < c.lockout_elbow_angle <= 180):
        raise ValueError(
            "need 0 < bottom_elbow_angle < descent_elbow_angle < lockout_elbow_angle <= 180"
        )
    if not (0 < c.plank_min_deg < 90):
        raise ValueError("plank_min_deg must be in (0, 90)")
    if not (0 < c.hip_limit_deg < 90):
        raise ValueError("hip_limit_deg must be in (0, 90)")
    for name in ("go_lower_repeat_s", "hip_hold_s", "hip_cooldown_s", "idle_timeout_s"):
        v = getattr(c, name)
        if not (v > 0) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number > 0")
    if not (1 <= c.smoothing_frames <= 9):
        raise ValueError("smoothing_frames must be in [1, 9]")


@dataclass(frozen=True)
class PushupRepCompleted:
    t: float
    rep: int
    min_elbow_angle: float
    max_abs_hip_deviation: float
    duration_s: float


Event = SetStarted | Cue | PushupRepCompleted | SetEnded


def _elapsed_ok(elapsed: float, duration: float) -> bool:
    return elapsed >= duration - _EPS


class PushupCoach:
    name = "pushup"
    cue_text: dict[str, str] = {**PUSHUP_CUE_TEXT, **REP_CUE_TEXT}
    cue_priority: dict[str, int] = {**PUSHUP_PRIORITY, **{k: 5 for k in REP_CUE_TEXT}}

    def __init__(self, config: PushupConfig | None = None) -> None:
        if config is None:
            config = PushupConfig()
        _validate_config(config)
        self._cfg = config
        self._phase = "idle"
        self._reps = 0
        self._prev_t: float | None = None
        self._top_since = 0.0
        self._go_lower_timer = 0.0
        self._descent_start = 0.0
        self._sag_start: float | None = None
        self._pike_start: float | None = None
        self._last_hip_cue: float | None = None
        self._theta_min = math.inf
        self._delta_max = 0.0
        self._win_theta: deque[float] = deque(maxlen=config.smoothing_frames)
        self._win_delta: deque[float] = deque(maxlen=config.smoothing_frames)
        self._last_theta: float | None = None

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def reps(self) -> int:
        return self._reps

    @property
    def gauge(self) -> Gauge:
        return Gauge("ELBOW", self._last_theta, self._cfg.bottom_elbow_angle, 170.0, 60.0)

    def _select(self, pose: Pose | None):
        """Return raw (theta, delta) or None if skipped; delta is None if unavailable."""
        if pose is None:
            return None
        best = None
        best_side = "left"
        best_conf = -1.0
        for side in ("left", "right"):
            pts = [
                pose.keypoint(f"{side}_{j}")
                for j in ("shoulder", "elbow", "wrist", "hip", "knee")
            ]
            if not all(p.visible for p in pts):
                continue
            conf = sum(p.confidence for p in pts) / 5.0
            if conf > best_conf:  # strict: tie keeps left
                best_conf = conf
                best_side = side
                best = pts
        if best is None:
            return None
        sh, el, wr, hip, _knee = ((p.x, p.y) for p in best)
        try:
            if torso_angle(sh, hip) < self._cfg.plank_min_deg:
                return None
            theta = elbow_angle(sh, el, wr)
        except ValueError:
            return None
        delta = None
        ankle = pose.keypoint(f"{best_side}_ankle")
        if ankle.visible:
            try:
                delta = hip_deviation(sh, hip, (ankle.x, ankle.y))
            except ValueError:
                delta = None
        return theta, delta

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
        rep_done: PushupRepCompleted | None = None
        set_ended: SetEnded | None = None
        due: set[str] = set()

        if raw is None:
            if self._phase == "top" and _elapsed_ok(t - self._top_since, cfg.idle_timeout_s):
                set_ended = SetEnded(t, self._reps)
                self._phase = "idle"
            return self._events(t, set_started, due, rep_done, set_ended)

        self._win_theta.append(raw[0])
        delta: float | None = None
        if raw[1] is not None:
            self._win_delta.append(raw[1])
            delta = statistics.median(self._win_delta)
        theta = statistics.median(self._win_theta)
        self._last_theta = theta
        deep = theta <= cfg.bottom_elbow_angle + _EPS

        pre_phase = self._phase
        started_descent = False

        if pre_phase == "idle":
            if theta < cfg.descent_elbow_angle:
                set_started = True
                due.add("go_lower")
                self._reps = 0
                started_descent = True
        elif pre_phase == "top":
            if _elapsed_ok(t - self._top_since, cfg.idle_timeout_s):
                set_ended = SetEnded(t, self._reps)
                self._phase = "idle"
            elif theta < cfg.descent_elbow_angle:
                due.add("go_lower")
                started_descent = True
        elif pre_phase == "down":
            if deep:
                due.add("push_up")
                self._phase = "up"
            elif theta >= cfg.lockout_elbow_angle:
                self._phase = "top"
                self._top_since = t
            elif _elapsed_ok(t - self._go_lower_timer, cfg.go_lower_repeat_s):
                due.add("go_lower")
                self._go_lower_timer = t

        if started_descent:
            self._phase = "down"
            self._descent_start = t
            self._go_lower_timer = t
            self._theta_min = math.inf
            self._delta_max = 0.0

        if started_descent or pre_phase in ("down", "up"):
            if theta < self._theta_min:
                self._theta_min = theta
            if delta is not None and abs(delta) > self._delta_max:
                self._delta_max = abs(delta)

        if pre_phase == "up" and theta >= cfg.lockout_elbow_angle:
            self._reps += 1
            rep_done = PushupRepCompleted(
                t, self._reps, self._theta_min, self._delta_max, t - self._descent_start
            )
            self._phase = "top"
            self._top_since = t

        # H1: hip form check, using the post-transition phase.
        if self._phase in ("down", "up"):
            cooldown_ok = self._last_hip_cue is None or _elapsed_ok(
                t - self._last_hip_cue, cfg.hip_cooldown_s
            )
            if delta is None:
                pass  # unavailable: acts like a skipped frame for H1
            else:
                if delta > cfg.hip_limit_deg:
                    if self._sag_start is None:
                        self._sag_start = t
                    if _elapsed_ok(t - self._sag_start, cfg.hip_hold_s) and cooldown_ok:
                        due.add("hips_up")
                else:
                    self._sag_start = None
                if delta < -cfg.hip_limit_deg:
                    if self._pike_start is None:
                        self._pike_start = t
                    if _elapsed_ok(t - self._pike_start, cfg.hip_hold_s) and cooldown_ok:
                        due.add("hips_down")
                else:
                    self._pike_start = None
        else:
            self._sag_start = None
            self._pike_start = None

        return self._events(t, set_started, due, rep_done, set_ended)

    def _events(self, t, set_started, due, rep_done, set_ended) -> list[Event]:
        events: list[Event] = []
        if set_started:
            events.append(SetStarted(t))
        for kind in _CUE_ORDER:
            if kind in due:
                events.append(Cue(t, kind))
                if kind in ("hips_up", "hips_down"):
                    self._last_hip_cue = t
                break
        if rep_done is not None:
            if rep_done.rep <= MAX_SPOKEN_REP:
                events.append(Cue(t, f"rep_{rep_done.rep}"))
            events.append(rep_done)
        if set_ended is not None:
            events.append(set_ended)
        return events
