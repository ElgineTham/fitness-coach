"""Live demo: skeleton overlay on a camera feed or video file."""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from fitness_coach.pose import PoseDetector

# Index pairs into KEYPOINT_NAMES (COCO order).
_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)
_WINDOW = "fitness-coach pose demo"


def _parse_source(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fitness_coach.demo",
        description="Show a live pose skeleton overlay.",
    )
    parser.add_argument(
        "--source",
        type=_parse_source,
        default=1,
        help="camera index (default 1) or path to a video file",
    )
    parser.add_argument("--device", choices=("mps", "cpu"), default=None)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    return parser


def _pt(kp) -> tuple[int, int]:
    return int(round(kp.x)), int(round(kp.y))


def _draw(frame, pose, fps: float) -> None:
    if pose is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in pose.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), 2)
        for a, b in _SKELETON:
            ka, kb = pose.keypoints[a], pose.keypoints[b]
            if ka.visible and kb.visible:
                cv2.line(frame, _pt(ka), _pt(kb), (0, 255, 0), 2)
        for kp in pose.keypoints:
            if kp.visible:
                cv2.circle(frame, _pt(kp), 4, (0, 0, 255), -1)
    cv2.putText(
        frame, f"FPS: {fps:.1f}", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
    )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    capture = cv2.VideoCapture(args.source)
    if not capture.isOpened():
        capture.release()
        print(f"error: cannot open source {args.source!r}", file=sys.stderr)
        return 1

    try:
        detector = PoseDetector(device=args.device, min_confidence=args.min_confidence)
    except (ValueError, TypeError, RuntimeError, FileNotFoundError) as exc:
        capture.release()
        print(f"error: {exc}", file=sys.stderr)
        return 2

    fps = 0.0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            start = time.perf_counter()
            pose = detector.detect(frame)
            elapsed = time.perf_counter() - start
            if elapsed > 0:
                instant = 1.0 / elapsed
                fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant
            _draw(frame, pose, fps)
            cv2.imshow(_WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
