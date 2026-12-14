"""Live push-up coach demo."""

from __future__ import annotations

import sys

from fitness_coach.pushup import PushupCoach
from fitness_coach.runner import run


def main(argv: list[str] | None = None) -> int:
    return run(PushupCoach, argv, prog="python -m fitness_coach.pushup_demo")


if __name__ == "__main__":
    sys.exit(main())
