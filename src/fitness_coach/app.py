"""Coach app: start screen to pick an exercise, then a clear workout screen."""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
import sys
import time

import cv2

from fitness_coach.coach import COACHES
from fitness_coach.events import Cue
from fitness_coach.ui.layout import MIN_WINDOW, start_layout, tile_at, workout_layout
from fitness_coach.ui.render import render_start, render_workout
from fitness_coach.ui.view import DISPLAY_NAME, ViewTracker

_WINDOW = "fitness-coach"
_MENU_NAMES = {"squat": "Squat", "pushup": "Push-up", "situp": "Sit-up", "plank": "Plank"}
_QUIT_KEYS = (ord("q"), ord("Q"), 27)


def _parse_source(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def _parse_window(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", value)
    if match is None:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT (e.g. 1280x720), got {value!r}")
    w, h = int(match.group(1)), int(match.group(2))
    if w < MIN_WINDOW or h < MIN_WINDOW:
        raise argparse.ArgumentTypeError(
            f"window must be at least {MIN_WINDOW}x{MIN_WINDOW}, got {w}x{h}"
        )
    return w, h


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fitness_coach.app",
        description="Pick an exercise and get live, spoken and on-screen coaching.",
    )
    parser.add_argument(
        "--source", type=_parse_source, default=1,
        help="camera index (default 1) or path to a video file",
    )
    parser.add_argument("--device", choices=("mps", "cpu"), default=None)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument(
        "--rate", type=int, default=220, metavar="WPM",
        help="speaking rate in words per minute (default 220)",
    )
    parser.add_argument("--mute", action="store_true", help="do not speak cues")
    parser.add_argument(
        "--window", type=_parse_window, default=(1280, 720), metavar="WxH",
        help="initial window size (default 1280x720, minimum 320x320)",
    )
    return parser


def _format_event(event) -> str:
    fields = dataclasses.asdict(event)
    t = fields.pop("t")
    details = " ".join(f"{k}={v}" for k, v in fields.items())
    return f"{t:.2f} {type(event).__name__} {details}".rstrip()


def _window_size(default: tuple[int, int]) -> tuple[int, int]:
    try:
        _, _, w, h = cv2.getWindowImageRect(_WINDOW)
        if w >= MIN_WINDOW and h >= MIN_WINDOW:
            return int(w), int(h)
    except Exception:
        pass
    return default


def _window_closed() -> bool:
    try:
        return cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except Exception:
        return False


def _make_speaker(coach, rate: int, mute: bool):
    if mute:
        return None
    from fitness_coach.speech import Speaker

    try:
        return Speaker(rate_wpm=rate, phrases=coach.cue_text, priority=coach.cue_priority)
    except Exception as exc:  # speech is optional: keep coaching on screen
        print(f"warning: speech disabled ({exc})", file=sys.stderr)
        return None


def _start_screen(args, size, names: list[str], status: str, state: dict) -> str | None:
    """Show the picker. Returns a coach name, or None to quit."""
    keys = list(COACHES)
    state["layout"] = None
    state["click"] = None
    while True:
        w, h = _window_size(size)
        layout = state["layout"]
        if layout is None or (layout.width, layout.height) != (w, h):
            layout = state["layout"] = start_layout(w, h, len(keys))
        cv2.imshow(_WINDOW, render_start(layout, names, status))
        key = cv2.waitKey(30) & 0xFF
        if key in _QUIT_KEYS or _window_closed():
            return None
        if ord("1") <= key < ord("1") + len(keys):
            return keys[key - ord("1")]
        click = state["click"]
        if click is not None:
            state["click"] = None
            index = tile_at(layout, *click)
            if index is not None:
                return keys[index]


def _workout(args, capture, detector, coach_name: str, size) -> str:
    """Run one workout. Returns 'menu' or 'quit'."""
    is_camera = isinstance(args.source, int)
    fps = 0.0
    if not is_camera:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not fps > 0:
            fps = 30.0

    coach = COACHES[coach_name]()
    tracker = ViewTracker(coach_name)
    speaker = _make_speaker(coach, args.rate, args.mute)
    frame_index = 0
    cached_key = None
    layout = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                return "menu"
            t = time.monotonic() if is_camera else frame_index / fps
            frame_index += 1
            pose = detector.detect(frame)
            events = coach.update(pose, t)
            for event in events:
                print(_format_event(event), flush=True)
                if isinstance(event, Cue) and speaker is not None:
                    now = time.monotonic() if is_camera else t
                    decision = speaker.handle(event, now)
                    print(f"{now:.2f} Speech kind={event.kind} decision={decision.value}",
                          flush=True)
            tracker.feed(events, coach, t, pose is not None)
            view = tracker.state(coach, t)

            w, h = _window_size(size)
            key = (w, h, frame.shape[1], frame.shape[0])
            if key != cached_key:
                layout = workout_layout(*key)
                cached_key = key
            cv2.imshow(_WINDOW, render_workout(frame, pose, view, layout, coach_name))
            pressed = cv2.waitKey(1) & 0xFF
            if pressed in _QUIT_KEYS or _window_closed():
                return "quit"
            if pressed in (ord("m"), ord("M")):
                return "menu"
    finally:
        if speaker is not None:
            speaker.close()


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    capture = cv2.VideoCapture(args.source)
    if not capture.isOpened():
        capture.release()
        print(f"error: cannot open source {args.source!r}", file=sys.stderr)
        return 1

    try:
        from fitness_coach.pose import PoseDetector

        try:
            detector = PoseDetector(device=args.device, min_confidence=args.min_confidence)
        except (ValueError, TypeError, RuntimeError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        if isinstance(args.source, int):
            status = f"Camera {args.source} connected  |  pose model ready"
        else:
            status = f"Video {os.path.basename(str(args.source))}  |  pose model ready"
        names = [_MENU_NAMES.get(k, DISPLAY_NAME.get(k, k)) for k in COACHES]

        size = args.window
        cv2.namedWindow(_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(_WINDOW, *size)
        state: dict = {"layout": None, "click": None}

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                state["click"] = (x, y)

        cv2.setMouseCallback(_WINDOW, on_mouse)
        while True:
            choice = _start_screen(args, size, names, status, state)
            if choice is None:
                return 0
            if _workout(args, capture, detector, choice, size) == "quit":
                return 0
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
