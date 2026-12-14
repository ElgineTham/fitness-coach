import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import ROOT, fixture_path
from fitness_coach.pose import KEYPOINT_NAMES, Keypoint, Pose, PoseDetector, read_frames

EXPECTED_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)


def _mps():
    import torch
    return torch.backends.mps.is_available()


def _demo(*args):
    return subprocess.run(
        [sys.executable, "-m", "fitness_coach.demo", *args],
        capture_output=True, text=True, cwd=ROOT, timeout=120,
    )


# ---------- AC-1 ----------
def test_ac1_keypoint_names_exact():
    assert isinstance(KEYPOINT_NAMES, tuple)
    assert KEYPOINT_NAMES == EXPECTED_NAMES
    assert len(KEYPOINT_NAMES) == 17


# ---------- AC-2 / AC-3 ----------
def test_ac2_squat_detection_rate(squat):
    poses = squat["poses"]
    assert len(poses) > 0
    rate = sum(p is not None for p in poses) / len(poses)
    assert rate >= 0.90, rate


def test_ac3_pushup_detection_rate(pushup):
    poses = pushup["poses"]
    assert len(poses) > 0
    rate = sum(p is not None for p in poses) / len(poses)
    assert rate >= 0.80, rate


# ---------- AC-4 ----------
def _check_pose_invariants(clip):
    n = 0
    for p, shape in zip(clip["poses"], clip["shapes"]):
        if p is None:
            continue
        n += 1
        H, W = shape[0], shape[1]
        assert isinstance(p, Pose)
        assert len(p.keypoints) == 17
        for i, kp in enumerate(p.keypoints):
            assert isinstance(kp, Keypoint)
            assert kp.name == KEYPOINT_NAMES[i]
            assert isinstance(kp.x, float) and isinstance(kp.y, float)
            assert 0 <= kp.x <= W
            assert 0 <= kp.y <= H
            assert 0 <= kp.confidence <= 1
        x1, y1, x2, y2 = p.bbox
        assert 0 <= x1 <= x2 <= W
        assert 0 <= y1 <= y2 <= H
        assert 0.25 <= p.score <= 1
        assert p.frame_width == W and p.frame_height == H
        assert isinstance(p.frame_width, int) and isinstance(p.frame_height, int)
    assert n > 0


def test_ac4_pose_invariants_squat(squat):
    _check_pose_invariants(squat)


def test_ac4_pose_invariants_pushup(pushup):
    _check_pose_invariants(pushup)


# ---------- AC-5 ----------
def test_ac5_squat_lower_body_visible(squat):
    poses = [p for p in squat["poses"] if p is not None]
    assert poses
    good = 0
    for p in poses:
        vis = {k.name for k in p.keypoints if k.visible}
        if (vis & {"left_knee", "right_knee"} and vis & {"left_hip", "right_hip"}
                and vis & {"left_ankle", "right_ankle"}):
            good += 1
    assert good / len(poses) >= 0.90


# ---------- AC-6 ----------
def test_ac6_visible_matches_confidence(detector, squat):
    assert detector.min_confidence == 0.5
    seen = 0
    for p in squat["poses"]:
        if p is None:
            continue
        for k in p.keypoints:
            seen += 1
            assert k.visible == (k.confidence >= 0.5)
    assert seen > 0


# ---------- AC-7 ----------
def test_ac7_keypoint_lookup_identity(squat_frame, detector):
    p = detector.detect(squat_frame)
    assert p is not None
    assert p.keypoint("left_knee") is p.keypoints[13]
    for i, n in enumerate(KEYPOINT_NAMES):
        assert p.keypoint(n) is p.keypoints[i]


# ---------- AC-8 ----------
def test_ac8_largest_person_wins(detector, squat_frame):
    F = squat_frame
    H, W = F.shape[:2]
    assert detector.detect(F) is not None
    canvas = np.zeros((H, 2 * W, 3), dtype=np.uint8)
    canvas[:, :W] = F
    small = cv2.resize(F, (W // 2, H // 2))
    canvas[: H // 2, W: W + W // 2] = small
    p = detector.detect(canvas)
    assert p is not None
    x1, _, x2, _ = p.bbox
    assert (x1 + x2) / 2 < W
    assert p.frame_width == 2 * W and p.frame_height == H


# ---------- AC-9 ----------
def test_ac9_read_frames_squat():
    path = fixture_path("squat_side.mov")
    shape0 = None
    n = 0
    it = read_frames(path)
    for f in it:
        assert isinstance(f, np.ndarray)
        assert f.dtype == np.uint8
        assert f.ndim == 3 and f.shape[2] == 3
        if shape0 is None:
            shape0 = f.shape
        assert f.shape == shape0
        n += 1
        if n >= 20:
            break
    it.close()
    assert n >= 1


def test_ac9_read_frames_accepts_pathlike_and_str():
    path = fixture_path("squat_side.mov")
    for arg in (path, str(path)):
        it = read_frames(arg)
        f = next(it)
        assert f.dtype == np.uint8 and f.ndim == 3
        it.close()


# ---------- AC-10 ----------
def test_ac10_deterministic(detector, squat_frame):
    a = detector.detect(squat_frame)
    b = detector.detect(squat_frame)
    assert a is not None and b is not None
    for ka, kb in zip(a.keypoints, b.keypoints):
        assert abs(ka.x - kb.x) <= 0.5
        assert abs(ka.y - kb.y) <= 0.5
        assert abs(ka.confidence - kb.confidence) <= 0.01


# ---------- AC-11 ----------
def test_ac11_device_resolution():
    expected = "mps" if _mps() else "cpu"
    assert PoseDetector().device == expected


def test_ac11_explicit_cpu():
    assert PoseDetector(device="cpu").device == "cpu"


def test_ac11_explicit_mps():
    if _mps():
        assert PoseDetector(device="mps").device == "mps"
    else:
        with pytest.raises(RuntimeError):
            PoseDetector(device="mps")


# ---------- AC-12 ----------
def test_ac12_demo_help():
    r = _demo("--help")
    assert r.returncode == 0
    assert "--source" in r.stdout


# ---------- AC-13 ----------
class _FakeImage:
    size = (640, 480)
    mode = "RGB"


@pytest.mark.parametrize("bad", [[[0, 0, 0]], None, _FakeImage(), "frame", 5])
def test_ac13_non_ndarray_typeerror(detector, bad):
    with pytest.raises(TypeError):
        detector.detect(bad)


# ---------- AC-14..17 ----------
def test_ac14_grayscale_valueerror(detector):
    with pytest.raises(ValueError):
        detector.detect(np.zeros((480, 640), dtype=np.uint8))


@pytest.mark.parametrize("c", [4, 1])
def test_ac15_wrong_channels(detector, c):
    with pytest.raises(ValueError):
        detector.detect(np.zeros((480, 640, c), dtype=np.uint8))


@pytest.mark.parametrize("dt", [np.float32, np.int64])
def test_ac16_wrong_dtype(detector, dt):
    with pytest.raises(ValueError):
        detector.detect(np.zeros((480, 640, 3), dtype=dt))


@pytest.mark.parametrize("shape", [(0, 640, 3), (480, 0, 3)])
def test_ac17_zero_size(detector, shape):
    with pytest.raises(ValueError):
        detector.detect(np.zeros(shape, dtype=np.uint8))


# ---------- AC-18..21 ----------
@pytest.mark.parametrize("v", [-0.01, 1.01])
def test_ac18_min_confidence_range(v):
    with pytest.raises(ValueError):
        PoseDetector(min_confidence=v)


@pytest.mark.parametrize("v", ["0.5", True])
def test_ac19_min_confidence_type(v):
    with pytest.raises(TypeError):
        PoseDetector(min_confidence=v)


@pytest.mark.parametrize("d", ["cuda", ""])
def test_ac20_bad_device(d):
    with pytest.raises(ValueError):
        PoseDetector(device=d)


def test_ac21_model_not_found():
    with pytest.raises(FileNotFoundError):
        PoseDetector(model_path="does_not_exist.pt")


# ---------- AC-22 / 23 ----------
def test_ac22_read_frames_missing_raises_at_call():
    # Raised at call time: no next() is performed.
    with pytest.raises(FileNotFoundError):
        read_frames("tests/fixtures/nope.mov")
    with pytest.raises(FileNotFoundError):
        read_frames(ROOT / "tests" / "fixtures" / "nope.mov")


def test_ac23_read_frames_not_a_video(tmp_path):
    p = tmp_path / "fake.mov"
    p.write_text("this is not a video\n" * 50)
    with pytest.raises(ValueError):
        read_frames(p)


# ---------- AC-24 ----------
def test_ac24_demo_bad_source():
    r = _demo("--source", "/nonexistent/video.mov")
    assert r.returncode == 1
    assert "cannot open" in r.stderr


# ---------- AC-25 / 26 / 27 ----------
def test_ac25_black_frame_none(detector):
    assert detector.detect(np.zeros((480, 640, 3), dtype=np.uint8)) is None


def test_ac26_min_size_frame(detector):
    assert detector.detect(np.zeros((1, 1, 3), dtype=np.uint8)) is None


def test_ac27_empty_room(empty_room):
    poses = empty_room["poses"]
    assert len(poses) > 0
    rate = sum(p is not None for p in poses) / len(poses)
    assert rate <= 0.05, rate


# ---------- AC-28 / 29 ----------
def test_ac28_min_confidence_zero(squat_frame):
    d = PoseDetector(min_confidence=0.0)
    assert d.min_confidence == 0.0
    p = d.detect(squat_frame)
    assert p is not None
    assert all(k.visible is True for k in p.keypoints)


def test_ac29_min_confidence_one(squat_frame):
    d = PoseDetector(min_confidence=1.0)
    assert d.min_confidence == 1.0
    p = d.detect(squat_frame)
    assert p is not None
    for k in p.keypoints:
        assert k.visible == (k.confidence >= 1.0)


# ---------- AC-30 ----------
def test_ac30_input_not_modified(detector, squat_frame):
    f = squat_frame.copy()
    before = f.copy()
    detector.detect(f)
    assert f.tobytes() == before.tobytes()
    assert f.dtype == before.dtype and f.shape == before.shape


# ---------- AC-31 ----------
def test_ac31_non_contiguous(detector, squat_frame):
    big = squat_frame
    s = big[::2, ::2]
    assert not s.flags["C_CONTIGUOUS"]
    p = detector.detect(s)
    if p is not None:
        assert (p.frame_height, p.frame_width) == s.shape[:2]
    H, W = big.shape[:2]
    crop = big[H // 4: 3 * H // 4, W // 4: 3 * W // 4]
    assert not crop.flags["C_CONTIGUOUS"]
    p = detector.detect(crop)
    if p is not None:
        assert (p.frame_height, p.frame_width) == crop.shape[:2]


# ---------- AC-32 ----------
@pytest.mark.parametrize("name", ["left_toe", ""])
def test_ac32_keypoint_keyerror(detector, squat_frame, name):
    p = detector.detect(squat_frame)
    assert p is not None
    with pytest.raises(KeyError):
        p.keypoint(name)


# ---------- AC-33 ----------
def test_ac33_frozen(detector, squat_frame):
    p = detector.detect(squat_frame)
    assert p is not None
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.score = 0.9
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.keypoints[0].x = 1.0
    assert dataclasses.is_dataclass(Pose) and dataclasses.is_dataclass(Keypoint)


def test_ac33_frozen_synthetic():
    kp = Keypoint(name="nose", x=1.0, y=2.0, confidence=0.9, visible=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        kp.x = 5.0
    pose = Pose(keypoints=tuple(Keypoint(n, 1.0, 1.0, 0.9, True) for n in KEYPOINT_NAMES),
                bbox=(0.0, 0.0, 2.0, 2.0), score=0.9, frame_width=10, frame_height=10)
    with pytest.raises(dataclasses.FrozenInstanceError):
        pose.score = 0.5
    assert pose.keypoint("nose") is pose.keypoints[0]
    with pytest.raises(KeyError):
        pose.keypoint("left_toe")
