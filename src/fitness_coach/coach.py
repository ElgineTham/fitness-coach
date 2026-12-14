"""Common coach interface and registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol, runtime_checkable

from fitness_coach.events import Gauge
from fitness_coach.pose import Pose
from fitness_coach.plank import PlankCoach
from fitness_coach.pushup import PushupCoach
from fitness_coach.situp import SitupCoach
from fitness_coach.squat import SquatCoach


@runtime_checkable
class Coach(Protocol):
    name: str
    cue_text: Mapping[str, str]
    cue_priority: Mapping[str, int]
    phase: str
    reps: int

    @property
    def gauge(self) -> Gauge | None: ...

    def update(self, pose: Pose | None, t: float) -> list: ...


COACHES: dict[str, Callable[[], Coach]] = {
    "squat": SquatCoach,
    "pushup": PushupCoach,
    "situp": SitupCoach,
    "plank": PlankCoach,
}
