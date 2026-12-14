"""Live plank coach demo."""

from __future__ import annotations

import sys

from fitness_coach.plank import PlankCoach
from fitness_coach.runner import run


def main(argv: list[str] | None = None) -> int:
    return run(PlankCoach, argv, prog="python -m fitness_coach.plank_demo")


if __name__ == "__main__":
    sys.exit(main())
