import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


def fixture_path(name):
    p = FIXTURES / name
    if not p.exists():
        pytest.skip(f"missing fixture file: tests/fixtures/{name}")
    return p


@pytest.fixture(scope="session", autouse=True)
def _chdir_root():
    old = os.getcwd()
    os.chdir(ROOT)
    yield
    os.chdir(old)


@pytest.fixture(scope="session")
def detector():
    from fitness_coach.pose import PoseDetector

    return PoseDetector(min_confidence=0.5)


_CACHE = {}


def _run_clip(det, name):
    """Run detect over every frame once; keep poses + dims + first posed frame."""
    if name in _CACHE:
        return _CACHE[name]
    from fitness_coach.pose import read_frames

    path = fixture_path(name)
    poses, dims, first = [], [], None
    for f in read_frames(path):
        p = det.detect(f)
        poses.append(p)
        dims.append(f.shape)
        if p is not None and first is None:
            first = f.copy()
    _CACHE[name] = {"poses": poses, "shapes": dims, "first_frame": first}
    return _CACHE[name]


@pytest.fixture(scope="session")
def squat(detector):
    return _run_clip(detector, "squat_side.mov")


@pytest.fixture(scope="session")
def pushup(detector):
    return _run_clip(detector, "pushup_side.mov")


@pytest.fixture(scope="session")
def empty_room(detector):
    return _run_clip(detector, "empty_room.mov")


@pytest.fixture(scope="session")
def squat_frame(squat):
    f = squat["first_frame"]
    assert f is not None, "no frame in squat clip produced a Pose"
    return f
