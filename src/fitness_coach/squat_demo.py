"""Live squat coach demo."""

from __future__ import annotations

import sys

from fitness_coach.runner import run
from fitness_coach.squat import SquatCoach


def main(argv: list[str] | None = None) -> int:
    return run(SquatCoach, argv, prog="python -m fitness_coach.squat_demo")


if __name__ == "__main__":
    sys.exit(main())
