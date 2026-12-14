"""Guided live squat coach: cue logic over a stream of side-view poses."""

from __future__ import annotations

import math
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

_EPS = 1e-9

CUE_TEXT: dict[str, str] = {
    "go_lower": "lower",
    "stand_up": "up",
    "chest_up": "chest up",
    "hips_rising": "chest first",
}


def _angle_between(ax: float, ay: float, bx: float, by: float) -> float:
    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    if la == 0 or lb == 0:
        raise ValueError("zero-length vector")
    dot = ax * bx + ay * by
    cross = ax * by - ay * bx
    # atan2 of cross/dot is numerically stable over the whole range.
    return math.degrees(math.atan2(abs(cross), dot))


def knee_angle(
    hip: tuple[float, float],
    knee: tuple[float, float],
    ankle: tuple[float, float],
) -> float:
    return _angle_between(
        hip[0] - knee[0], hip[1] - knee[1], ankle[0] - knee[0], ankle[1] - knee[1]
    )


def torso_angle(shoulder: tuple[float, float], hip: tuple[float, float]) -> float:
    return _angle_between(shoulder[0] - hip[0], shoulder[1] - hip[1], 0.0, -1.0)


@dataclass(frozen=True, kw_only=True)
class SquatConfig:
    descent_knee_angle: float = 150.0
    lockout_knee_angle: float = 160.0
    parallel_knee_angle: float = 90.0
    go_lower_repeat_s: float = 1.5
    lean_limit_deg: float = 45.0
    lean_hold_s: float = 0.2
    chest_up_cooldown_s: float = 3.0
    hips_rise_deg: float = 10.0
    ascent_confirm_deg: float = 5.0
    idle_timeout_s: float = 5.0


def _validate_config(c: SquatConfig) -> None:
    if not (0 < c.descent_knee_angle < c.lockout_knee_angle <= 180):
        raise ValueError("need 0 < descent_knee_angle < lockout_knee_angle <= 180")
    if not (0 < c.parallel_knee_angle < c.descent_knee_angle):
        raise ValueError("need 0 < parallel_knee_angle < descent_knee_angle")
    for name in ("go_lower_repeat_s", "lean_hold_s", "chest_up_cooldown_s", "idle_timeout_s"):
        if not (getattr(c, name) > 0):
            raise ValueError(f"{name} must be > 0")
    if not (0 < c.lean_limit_deg < 90):
        raise ValueError("lean_limit_deg must be in (0, 90)")
    if not (c.hips_rise_deg > 0):
        raise ValueError("hips_rise_deg must be > 0")
    if not (c.ascent_confirm_deg > 0):
        raise ValueError("ascent_confirm_deg must be > 0")


@dataclass(frozen=True)
class RepCompleted:
    t: float
    rep: int
    min_knee_angle: float
    max_torso_angle: float
    duration_s: float


Event = SetStarted | Cue | RepCompleted | SetEnded

_PRIORITY = ("hips_rising", "chest_up", "stand_up", "go_lower")


def _elapsed_ok(elapsed: float, duration: float) -> bool:
    return elapsed >= duration - _EPS


class SquatCoach:
    name = "squat"
    cue_text: dict[str, str] = {**CUE_TEXT, **REP_CUE_TEXT}
    cue_priority: dict[str, int] = {
        "hips_rising": 4,
        "chest_up": 3,
        "stand_up": 2,
        "go_lower": 1,
        **{k: 5 for k in REP_CUE_TEXT},
    }

    def __init__(self, config: SquatConfig | None = None) -> None:
        if config is None:
            config = SquatConfig()
        _validate_config(config)
        self._cfg = config
        self._phase = "idle"
        self._reps = 0
        self._prev_t: float | None = None
        self._top_since = 0.0
        self._go_lower_timer = 0.0
        self._descent_start = 0.0
        self._lean_run_start: float | None = None
        self._last_chest_up: float | None = None
        self._theta_min = math.inf
        self._phi_at_min = 0.0
        self._phi_max = -math.inf
        self._hips_fired = False
        self._last_theta: float | None = None

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def reps(self) -> int:
        return self._reps

    @property
    def gauge(self) -> Gauge:
        return Gauge("KNEE", self._last_theta, self._cfg.parallel_knee_angle, 170.0, 60.0)

    def _select(self, pose: Pose | None):
        """Return (theta, phi, parallel) or None when the frame is skipped."""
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
        sh, hip, knee, ankle = best
        try:
            theta = knee_angle((hip.x, hip.y), (knee.x, knee.y), (ankle.x, ankle.y))
            phi = torso_angle((sh.x, sh.y), (hip.x, hip.y))
        except ValueError:
            return None  # degenerate geometry: treat as a skipped frame
        parallel = theta <= self._cfg.parallel_knee_angle + 1e-9
        return theta, phi, parallel

    def update(self, pose: Pose | None, t: float) -> list[Event]:
        if pose is not None and not isinstance(pose, Pose):
            raise TypeError("pose must be a Pose or None")
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise TypeError("t must be an int or float")
        if math.isnan(t) or math.isinf(t):
            raise ValueError("t must be finite")
        if self._prev_t is not None and t < self._prev_t:
            raise ValueError("t must not decrease")

        sample = self._select(pose)  # may not raise; computed before any mutation
        cfg = self._cfg
        self._prev_t = t

        set_started = False
        rep_done: RepCompleted | None = None
        set_ended: SetEnded | None = None
        due: set[str] = set()

        if sample is None:
            if self._phase == "top" and _elapsed_ok(t - self._top_since, cfg.idle_timeout_s):
                set_ended = SetEnded(t, self._reps)
                self._phase = "idle"
            return self._events(t, set_started, due, rep_done, set_ended)

        theta, phi, parallel = sample
        self._last_theta = theta
        pre_phase = self._phase
        started_descent = False

        # Transitions (at most one).
        if pre_phase == "idle":
            if theta < cfg.descent_knee_angle:
                set_started = True
                due.add("go_lower")
                self._reps = 0
                started_descent = True
        elif pre_phase == "top":
            if _elapsed_ok(t - self._top_since, cfg.idle_timeout_s):
                set_ended = SetEnded(t, self._reps)
                self._phase = "idle"
            elif theta < cfg.descent_knee_angle:
                due.add("go_lower")
                started_descent = True
        elif pre_phase == "down":
            if parallel:
                due.add("stand_up")
                self._phase = "up"
            elif theta >= cfg.lockout_knee_angle:
                self._phase = "top"
                self._top_since = t
            elif _elapsed_ok(t - self._go_lower_timer, cfg.go_lower_repeat_s):
                due.add("go_lower")
                self._go_lower_timer = t
        elif pre_phase == "up":
            if theta >= cfg.lockout_knee_angle:
                pass  # completed below, after rep metrics are updated

        if started_descent:
            self._phase = "down"
            self._descent_start = t
            self._go_lower_timer = t
            self._theta_min = math.inf
            self._phi_at_min = 0.0
            self._phi_max = -math.inf
            self._hips_fired = False

        # Rep tracking over this rep's frames.
        if started_descent or pre_phase in ("down", "up"):
            if theta < self._theta_min:
                self._theta_min = theta
                self._phi_at_min = phi
            if phi > self._phi_max:
                self._phi_max = phi

        if pre_phase == "up" and theta >= cfg.lockout_knee_angle:
            self._reps += 1
            rep_done = RepCompleted(
                t, self._reps, self._theta_min, self._phi_max, t - self._descent_start
            )
            self._phase = "top"
            self._top_since = t

        # Form checks, using the post-transition phase.
        if self._phase in ("down", "up"):
            if phi > cfg.lean_limit_deg:
                if self._lean_run_start is None:
                    self._lean_run_start = t
                if _elapsed_ok(t - self._lean_run_start, cfg.lean_hold_s) and (
                    self._last_chest_up is None
                    or _elapsed_ok(t - self._last_chest_up, cfg.chest_up_cooldown_s)
                ):
                    due.add("chest_up")
            else:
                self._lean_run_start = None

            if (
                self._phase == "up"
                and not self._hips_fired
                and theta >= self._theta_min + cfg.ascent_confirm_deg
                and theta <= (self._theta_min + cfg.lockout_knee_angle) / 2
                and phi - self._phi_at_min > cfg.hips_rise_deg
            ):
                due.add("hips_rising")
        else:
            self._lean_run_start = None

        return self._events(t, set_started, due, rep_done, set_ended)

    def _events(self, t, set_started, due, rep_done, set_ended) -> list[Event]:
        events: list[Event] = []
        if set_started:
            events.append(SetStarted(t))
        for kind in _PRIORITY:
            if kind in due:
                events.append(Cue(t, kind))
                if kind == "chest_up":
                    self._last_chest_up = t
                elif kind == "hips_rising":
                    self._hips_fired = True
                break
        if rep_done is not None:
            if rep_done.rep <= MAX_SPOKEN_REP:
                events.append(Cue(t, f"rep_{rep_done.rep}"))
            events.append(rep_done)
        if set_ended is not None:
            events.append(set_ended)
        return events
