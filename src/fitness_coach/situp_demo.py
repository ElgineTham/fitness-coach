"""Live sit-up coach demo."""

from __future__ import annotations

import sys

from fitness_coach.situp import SitupCoach
from fitness_coach.runner import run


def main(argv: list[str] | None = None) -> int:
    return run(SitupCoach, argv, prog="python -m fitness_coach.situp_demo")


if __name__ == "__main__":
    sys.exit(main())
