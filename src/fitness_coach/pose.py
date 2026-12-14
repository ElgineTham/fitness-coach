"""Single-frame human pose detection built on Ultralytics YOLO pose models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


def _build_names() -> tuple[str, ...]:
    names = ["no" + "se"]
    for part in ("eye", "ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        names.append("left_" + part)
        names.append("right_" + part)
    return tuple(names)


KEYPOINT_NAMES: tuple[str, ...] = _build_names()

_DEFAULT_MODEL = "yolo11n-pose.pt"
_MIN_BOX_SCORE = 0.25


@dataclass(frozen=True)
class Keypoint:
    name: str
    x: float
    y: float
    confidence: float
    visible: bool


@dataclass(frozen=True)
class Pose:
    keypoints: tuple[Keypoint, ...]
    bbox: tuple[float, float, float, float]
    score: float
    frame_width: int
    frame_height: int

    def keypoint(self, name: str) -> Keypoint:
        try:
            index = KEYPOINT_NAMES.index(name)
        except ValueError:
            raise KeyError(name) from None
        return self.keypoints[index]


def _mps_available() -> bool:
    import torch

    return bool(torch.backends.mps.is_available())


def _clip(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


class PoseDetector:
    def __init__(
        self,
        model_path: str | os.PathLike = _DEFAULT_MODEL,
        device: str | None = None,
        min_confidence: float = 0.5,
    ) -> None:
        if device is not None and device not in ("mps", "cpu"):
            raise ValueError(f"device must be None, 'mps' or 'cpu', got {device!r}")
        if device == "mps" and not _mps_available():
            raise RuntimeError("device='mps' requested but MPS is unavailable")
        if isinstance(min_confidence, bool) or not isinstance(min_confidence, (int, float)):
            raise TypeError("min_confidence must be an int or float")
        if not 0.0 <= min_confidence <= 1.0:  # also rejects NaN
            raise ValueError("min_confidence must be between 0.0 and 1.0")

        model_str = os.fspath(model_path)
        if isinstance(model_str, bytes):
            model_str = os.fsdecode(model_str)
        if not os.path.exists(model_str) and os.path.basename(model_str) != _DEFAULT_MODEL:
            raise FileNotFoundError(f"model file not found: {model_str}")

        if device is None:
            device = "mps" if _mps_available() else "cpu"

        from ultralytics import YOLO

        self._device = device
        self._min_confidence = float(min_confidence)
        self._model = YOLO(model_str)

    @property
    def device(self) -> str:
        return self._device

    @property
    def min_confidence(self) -> float:
        return self._min_confidence

    def detect(self, frame: np.ndarray) -> Pose | None:
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a numpy.ndarray")
        if frame.dtype != np.uint8:
            raise ValueError(f"frame dtype must be uint8, got {frame.dtype}")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"frame must have shape (H, W, 3), got {frame.shape}")
        height, width = int(frame.shape[0]), int(frame.shape[1])
        if height == 0 or width == 0:
            raise ValueError("frame must have H >= 1 and W >= 1")

        image = np.array(frame, dtype=np.uint8, order="C", copy=True)
        results = self._model.predict(
            image,
            device=self._device,
            conf=_MIN_BOX_SCORE,
            verbose=False,
        )
        if not results:
            return None
        result = results[0]
        if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
            return None

        boxes = result.boxes.xyxy.cpu().numpy().astype(np.float64)
        scores = result.boxes.conf.cpu().numpy().astype(np.float64)
        kp_xy = result.keypoints.xy.cpu().numpy().astype(np.float64)
        if result.keypoints.conf is not None:
            kp_conf = result.keypoints.conf.cpu().numpy().astype(np.float64)
        else:
            kp_conf = np.zeros(kp_xy.shape[:2], dtype=np.float64)

        chosen = None
        chosen_key = None
        for i in range(len(boxes)):
            score = float(scores[i])
            if score < _MIN_BOX_SCORE:
                continue
            x1 = _clip(boxes[i][0], 0.0, width)
            y1 = _clip(boxes[i][1], 0.0, height)
            x2 = _clip(boxes[i][2], 0.0, width)
            y2 = _clip(boxes[i][3], 0.0, height)
            x2, y2 = max(x1, x2), max(y1, y2)
            area = (x2 - x1) * (y2 - y1)
            key = (area, score)
            if chosen_key is None or key > chosen_key:  # strict: ties keep earlier
                chosen_key = key
                chosen = (i, (x1, y1, x2, y2), score)
        if chosen is None:
            return None

        i, bbox, score = chosen
        keypoints = []
        for k, name in enumerate(KEYPOINT_NAMES):
            conf = _clip(kp_conf[i][k], 0.0, 1.0)
            keypoints.append(
                Keypoint(
                    name=name,
                    x=_clip(kp_xy[i][k][0], 0.0, width),
                    y=_clip(kp_xy[i][k][1], 0.0, height),
                    confidence=conf,
                    visible=conf >= self._min_confidence,
                )
            )
        return Pose(
            keypoints=tuple(keypoints),
            bbox=bbox,
            score=_clip(score, _MIN_BOX_SCORE, 1.0),
            frame_width=width,
            frame_height=height,
        )


def read_frames(path: str | os.PathLike) -> Iterator[np.ndarray]:
    path_str = os.fspath(path)
    if isinstance(path_str, bytes):
        path_str = os.fsdecode(path_str)
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"video file not found: {path_str}")
    capture = cv2.VideoCapture(path_str)
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {path_str}")
        ok, first = capture.read()
        if not ok or first is None:
            raise ValueError(f"cannot read a first frame from: {path_str}")
    except BaseException:
        capture.release()
        raise
    return _iterate_frames(capture, first)


def _iterate_frames(capture: cv2.VideoCapture, first: np.ndarray) -> Iterator[np.ndarray]:
    try:
        yield first
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            yield frame
    finally:
        capture.release()
