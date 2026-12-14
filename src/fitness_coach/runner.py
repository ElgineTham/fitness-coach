"""Shared live demo runner: skeleton, phase, rep count and cues on screen."""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from collections.abc import Callable

import cv2

from fitness_coach.demo import _SKELETON, _parse_source, _pt
from fitness_coach.coach import Coach
from fitness_coach.events import Cue
from fitness_coach.pose import PoseDetector
from fitness_coach.speech import Speaker

_WINDOW = "fitness-coach"
_CUE_SHOW_S = 1.5


def _build_parser(prog: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Live coach with on-screen (and optionally spoken) cues.",
    )
    parser.add_argument(
        "--source",
        type=_parse_source,
        default=1,
        help="camera index (default 1) or path to a video file",
    )
    parser.add_argument("--device", choices=("mps", "cpu"), default=None)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument(
        "--speak", action="store_true", help="speak cues (pre-recorded with macOS 'say')"
    )
    parser.add_argument(
        "--rate", type=int, default=220, metavar="WPM",
        help="speaking rate in words per minute for --speak (default 220)",
    )
    return parser


def _format_event(event) -> str:
    fields = dataclasses.asdict(event)
    t = fields.pop("t")
    details = " ".join(f"{k}={v}" for k, v in fields.items())
    return f"{t:.2f} {type(event).__name__} {details}".rstrip()


def _draw(frame, pose, phase: str, reps: int, cue_text: str | None) -> None:
    if pose is not None:
        for a, b in _SKELETON:
            ka, kb = pose.keypoints[a], pose.keypoints[b]
            if ka.visible and kb.visible:
                cv2.line(frame, _pt(ka), _pt(kb), (0, 255, 0), 2)
        for kp in pose.keypoints:
            if kp.visible:
                cv2.circle(frame, _pt(kp), 4, (0, 0, 255), -1)
    cv2.putText(
        frame, f"phase: {phase}  reps: {reps}", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
    )
    if cue_text:
        cv2.putText(
            frame, cue_text, (20, max(80, frame.shape[0] // 2)),
            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4,
        )


def run(
    coach_factory: Callable[[], Coach],
    argv: list[str] | None = None,
    prog: str | None = None,
) -> int:
    args = _build_parser(prog).parse_args(argv)

    capture = cv2.VideoCapture(args.source)
    if not capture.isOpened():
        capture.release()
        print(f"error: cannot open source {args.source!r}", file=sys.stderr)
        return 1

    is_camera = isinstance(args.source, int)
    fps = 0.0
    if not is_camera:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not fps > 0:
            fps = 30.0

    try:
        detector = PoseDetector(device=args.device, min_confidence=args.min_confidence)
    except (ValueError, TypeError, RuntimeError, FileNotFoundError) as exc:
        capture.release()
        print(f"error: {exc}", file=sys.stderr)
        return 2

    coach = coach_factory()
    speaker = None
    if args.speak:
        try:
            speaker = Speaker(
                rate_wpm=args.rate,
                phrases=coach.cue_text,
                priority=coach.cue_priority,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            capture.release()
            print(f"error: {exc}", file=sys.stderr)
            return 2

    cue_text: str | None = None
    cue_until = 0.0
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            t = time.monotonic() if is_camera else frame_index / fps
            frame_index += 1
            pose = detector.detect(frame)
            events = coach.update(pose, t)
            for event in events:
                print(_format_event(event), flush=True)
                if isinstance(event, Cue):
                    cue_text = event.text
                    cue_until = t + _CUE_SHOW_S
                    if speaker is not None:
                        now = time.monotonic() if is_camera else t
                        decision = speaker.handle(event, now)
                        print(
                            f"{now:.2f} Speech kind={event.kind} "
                            f"decision={decision.value}",
                            flush=True,
                        )
            if cue_text is not None and t >= cue_until:
                cue_text = None
            _draw(frame, pose, coach.phase, coach.reps, cue_text)
            cv2.imshow(_WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        if speaker is not None:
            speaker.close()
        capture.release()
        cv2.destroyAllWindows()
    return 0

