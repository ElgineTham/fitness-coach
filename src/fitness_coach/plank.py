"""Timed-hold forearm plank coach: cue logic over a stream of side-view poses."""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass

from fitness_coach.events import HOLD_CUE_TEXT, MAX_ANNOUNCED_HOLD_S, Cue
from fitness_coach.pose import Pose
from fitness_coach.pushup import hip_deviation
from fitness_coach.squat import torso_angle

_EPS = 1e-9
_MIN_TORSO_DEG = 50.0

PLANK_CUE_TEXT: dict[str, str] = {
    "hold_start": "go",
    "hips_up": "hips up",
    "hips_down": "hips down",
    **HOLD_CUE_TEXT,
}

PLANK_PRIORITY: dict[str, int] = {
    "hold_start": 2,
    "hips_up": 3,
    "hips_down": 3,
    **{k: 5 for k in HOLD_CUE_TEXT},
}


def upper_arm_from_vertical(
    shoulder: tuple[float, float], elbow: tuple[float, float]
) -> float:
    dx = abs(shoulder[0] - elbow[0])
    dy = abs(shoulder[1] - elbow[1])
    if dx == 0 and dy == 0:
        raise ValueError("coincident points")
    return math.degrees(math.atan2(dx, dy))


def forearm_from_horizontal(
    elbow: tuple[float, float], wrist: tuple[float, float]
) -> float:
    dx = abs(wrist[0] - elbow[0])
    dy = abs(wrist[1] - elbow[1])
    if dx == 0 and dy == 0:
        raise ValueError("coincident points")
    return math.degrees(math.atan2(dy, dx))


@dataclass(frozen=True, kw_only=True)
class PlankConfig:
    upper_arm_max_deg: float = 30.0
    forearm_max_deg: float = 30.0
    start_hold_s: float = 0.5
    end_grace_s: float = 1.0
    hip_limit_deg: float = 25.0
    hip_hold_s: float = 0.5
    hip_cooldown_s: float = 5.0
    smoothing_frames: int = 3


def _validate_config(c: PlankConfig) -> None:
    if isinstance(c.smoothing_frames, bool) or not isinstance(c.smoothing_frames, int):
        raise TypeError("smoothing_frames must be an int")
    for name in ("upper_arm_max_deg", "forearm_max_deg", "hip_limit_deg"):
        if not (0 < getattr(c, name) < 90):
            raise ValueError(f"{name} must be in (0, 90)")
    for name in ("start_hold_s", "end_grace_s", "hip_hold_s", "hip_cooldown_s"):
        v = getattr(c, name)
        if not (v > 0) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number > 0")
    if not (1 <= c.smoothing_frames <= 9):
        raise ValueError("smoothing_frames must be in [1, 9]")


@dataclass(frozen=True)
class PlankHoldStarted:
    t: float
    started_at: float


@dataclass(frozen=True)
class PlankHoldEnded:
    t: float
    duration_s: float


Event = PlankHoldStarted | Cue | PlankHoldEnded


def _elapsed_ok(elapsed: float, duration: float) -> bool:
    return elapsed >= duration - _EPS


class PlankCoach:
    name = "plank"
    cue_text: dict[str, str] = dict(PLANK_CUE_TEXT)
    cue_priority: dict[str, int] = dict(PLANK_PRIORITY)

    def __init__(self, config: PlankConfig | None = None) -> None:
        if config is None:
            config = PlankConfig()
        _validate_config(config)
        self._cfg = config
        self._phase = "idle"
        self._reps = 0
        self._prev_t: float | None = None
        self._hold_s = 0.0
        self._run_start: float | None = None
        self._started_at = 0.0
        self._last_in = 0.0
        self._last_mark = 0
        self._sag_start: float | None = None
        self._pike_start: float | None = None
        self._last_hip_cue: float | None = None
        self._win: deque[float] = deque(maxlen=config.smoothing_frames)

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def reps(self) -> int:
        return self._reps

    @property
    def gauge(self) -> None:
        return None

    @property
    def hold_seconds(self) -> float:
        return self._hold_s

    def _select(self, pose: Pose | None):
        """Return (in_plank, raw_delta_or_None) or None if the frame is skipped."""
        if pose is None:
            return None
        best = None
        best_side = "left"
        best_conf = -1.0
        for side in ("left", "right"):
            pts = [pose.keypoint(f"{side}_{j}") for j in ("shoulder", "elbow", "wrist")]
            if not all(p.visible for p in pts):
                continue
            conf = sum(p.confidence for p in pts) / 3.0
            if conf > best_conf:  # strict: tie keeps left
                best_conf = conf
                best_side = side
                best = pts
        if best is None:
            return None
        sh, el, wr = ((p.x, p.y) for p in best)
        cfg = self._cfg
        try:
            upper = upper_arm_from_vertical(sh, el)
            fore = forearm_from_horizontal(el, wr)
        except ValueError:
            return None
        in_plank = (
            upper <= cfg.upper_arm_max_deg + _EPS
            and fore <= cfg.forearm_max_deg + _EPS
            and sh[1] < el[1]
        )
        delta = None
        hip = pose.keypoint(f"{best_side}_hip")
        ankle = pose.keypoint(f"{best_side}_ankle")
        if hip.visible and ankle.visible:
            hp, ap = (hip.x, hip.y), (ankle.x, ankle.y)
            try:
                if torso_angle(sh, hp) >= _MIN_TORSO_DEG:
                    delta = hip_deviation(sh, hp, ap)
            except ValueError:
                delta = None
        return in_plank, delta

    def update(self, pose: Pose | None, t: float) -> list[Event]:
        if pose is not None and not isinstance(pose, Pose):
            raise TypeError("pose must be a Pose or None")
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise TypeError("t must be an int or float")
        if math.isnan(t) or math.isinf(t):
            raise ValueError("t must be finite")
        if self._prev_t is not None and t < self._prev_t:
            raise ValueError("t must not decrease")

        sample = self._select(pose)  # computed before any mutation
        cfg = self._cfg
        self._prev_t = t

        events: list[Event] = []
        ended: PlankHoldEnded | None = None
        started: PlankHoldStarted | None = None
        due: set[str] = set()
        just_started = False

        # P2: hold end, every call, first.
        if self._phase == "holding" and _elapsed_ok(t - self._last_in, cfg.end_grace_s):
            ended = PlankHoldEnded(t, self._last_in - self._started_at)
            self._reps += 1
            self._phase = "idle"
            self._hold_s = 0.0
            self._run_start = None
            self._sag_start = None
            self._pike_start = None
            self._win.clear()
            self._last_mark = 0

        if sample is not None:
            in_plank, raw_delta = sample
            if self._phase == "idle":
                # P1: run tracking and start.
                if in_plank:
                    if self._run_start is None:
                        self._run_start = t
                    if ended is None and _elapsed_ok(t - self._run_start, cfg.start_hold_s):
                        started = PlankHoldStarted(t, self._run_start)
                        due.add("hold_start")
                        self._phase = "holding"
                        self._started_at = self._run_start
                        self._last_in = t
                        self._last_mark = 0
                        self._run_start = None
                        just_started = True
                else:
                    self._run_start = None
            elif ended is None:  # holding
                if in_plank:
                    self._last_in = t  # P3
                delta = None
                if raw_delta is not None:
                    self._win.append(raw_delta)
                    delta = statistics.median(self._win)
                self._announce(t, due)
                self._hip_check(t, delta, due)

        if self._phase == "holding":
            self._hold_s = t - self._started_at

        if started is not None:
            events.append(started)
        if due:
            kind = self._pick(due)
            events.append(Cue(t, kind))
            if kind in ("hips_up", "hips_down"):
                self._last_hip_cue = t
        if ended is not None:
            events.append(ended)
        return events

    def _announce(self, t: float, due: set[str]) -> None:
        e = t - self._started_at
        k = int(math.floor((e + _EPS) / 10.0)) * 10
        k = min(k, MAX_ANNOUNCED_HOLD_S)
        if k >= 10 and k > self._last_mark:
            due.add(f"hold_{k}")
            self._last_mark = k

    def _hip_check(self, t: float, delta: float | None, due: set[str]) -> None:
        cfg = self._cfg
        if delta is None:
            return
        cooldown_ok = self._last_hip_cue is None or _elapsed_ok(
            t - self._last_hip_cue, cfg.hip_cooldown_s
        )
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

    def _pick(self, due: set[str]) -> str:
        holds = [k for k in due if k.startswith("hold_") and k != "hold_start"]
        if holds:
            return holds[0]
        for kind in ("hips_up", "hips_down", "hold_start"):
            if kind in due:
                return kind
        raise AssertionError("unreachable")
