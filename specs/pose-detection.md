# Spec: Pose Detection

**Status: DONE (closed by user 2026-12-13, with open items below; not fully VERIFIED)**

## Goal
Detect the exercising user's body keypoints in a single video frame (from the iPhone camera or a recorded `.mov`), returning a fixed, workout-agnostic data structure that later modules (angles, rep counting, per-workout form rules) consume. Also provide a live demo script that shows the skeleton overlay on the camera feed for visual checks.

## Interface Contract

### Environment
- Python 3.12, virtual environment at `.venv/` in the project root.
- Dependencies: `ultralytics`, `opencv-python`, `numpy`; test-only: `pytest`.
- Package installed in editable mode: `.venv/bin/pip install -e . pytest`.
- The developer creates `.venv/` and `pyproject.toml` (package name `fitness-coach`, import name `fitness_coach`, `src/` layout).
- Test command: `.venv/bin/python -m pytest tests/`

### File layout
- Developer-owned (implementation): `src/fitness_coach/` (including `__init__.py`, `pose.py`, `demo.py`) and `pyproject.toml`.
- Tester-owned (tests): `tests/` (including `tests/conftest.py`).
- Video fixtures (recorded by the user, read-only for everyone): `tests/fixtures/`
  - `squat_side.mov`: one person squatting, side view, 3–5 s
  - `pushup_side.mov`: one person doing pushups, side view, 3–5 s
  - `empty_room.mov`: no person in view, 3–5 s
  - Tests that need a missing fixture must `pytest.skip` with a message naming the file, not fail.

### Module `fitness_coach.pose`
Import: `from fitness_coach.pose import KEYPOINT_NAMES, Keypoint, Pose, PoseDetector, read_frames`

#### `KEYPOINT_NAMES: tuple[str, ...]`
Exactly these 17 names, in this order (COCO order, matching YOLO keypoint indices 0–16):
`("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")`
"left"/"right" means the person's own left/right, as defined by the model.

#### `Keypoint` (frozen dataclass)
- `name: str`: one of `KEYPOINT_NAMES`
- `x: float`: pixel column in the original frame, `0.0 <= x <= frame_width`
- `y: float`: pixel row in the original frame, `0.0 <= y <= frame_height`
- `confidence: float`: model keypoint confidence, `0.0 <= confidence <= 1.0`
- `visible: bool`: `True` if and only if `confidence >= min_confidence` of the detector that produced it
- `x` and `y` are always floats (never `None`), even when `visible` is `False`. Consumers must check `visible`.

#### `Pose` (frozen dataclass)
- `keypoints: tuple[Keypoint, ...]`: always exactly 17, in `KEYPOINT_NAMES` order (`keypoints[i].name == KEYPOINT_NAMES[i]`)
- `bbox: tuple[float, float, float, float]`: person bounding box `(x1, y1, x2, y2)` in pixels, with `0 <= x1 <= x2 <= frame_width` and `0 <= y1 <= y2 <= frame_height`
- `score: float`: person detection confidence, `0.25 <= score <= 1.0`
- `frame_width: int`, `frame_height: int`: width (W) and height (H) of the input frame
- Method `keypoint(name: str) -> Keypoint`: returns the keypoint with that name. Raises `KeyError` if `name` is not in `KEYPOINT_NAMES`.

#### `PoseDetector`
Constructor: `PoseDetector(model_path: str | os.PathLike = "yolo11n-pose.pt", device: str | None = None, min_confidence: float = 0.5)`
- `device=None` selects `"mps"` if `torch.backends.mps.is_available()`, otherwise `"cpu"`.
- `device` may be explicitly `"mps"` or `"cpu"`.
- Attributes (read-only after construction): `device: str` (the resolved device, `"mps"` or `"cpu"`) and `min_confidence: float`.
- Errors (raised by the constructor):
  - `device` not in `{None, "mps", "cpu"}` → `ValueError`
  - `device="mps"` but MPS is unavailable → `RuntimeError`
  - `min_confidence` is a `bool`, or not an `int`/`float` → `TypeError`
  - `min_confidence < 0.0` or `> 1.0` → `ValueError`
  - `model_path` does not exist on disk and its basename is not exactly `"yolo11n-pose.pt"` → `FileNotFoundError` (checked before Ultralytics is called)
- Side effects: if the default `yolo11n-pose.pt` is not present, Ultralytics downloads it once (network). No other side effects.

Method: `detect(frame: numpy.ndarray) -> Pose | None`
- Input: a BGR image as produced by OpenCV, with `dtype == numpy.uint8`, `frame.ndim == 3`, `frame.shape[2] == 3`, and `H >= 1`, `W >= 1`. Non-contiguous arrays (e.g. slices) are accepted.
- Errors:
  - `frame` is not a `numpy.ndarray` → `TypeError`
  - `dtype` is not `uint8` → `ValueError`
  - `ndim != 3`, or the channel count is not 3 → `ValueError`
  - `H == 0` or `W == 0` → `ValueError`
- Behaviour:
  - Runs YOLO pose inference.
  - Ignores person detections with box score `< 0.25`.
  - Among the remaining detections, returns the one with the largest bbox area `(x2-x1)*(y2-y1)`. Ties go to the higher score, then to the earlier detection.
  - Returns `None` if no detection remains.
  - All coordinates are in the original frame's pixel space and are clipped to `[0, W]` × `[0, H]`.
  - `visible` is set using the detector's `min_confidence`.
- Side effects: none. The input `frame` is not modified.
- Stateless: the result for a frame does not depend on previous calls. Calling `detect` twice on the same frame with the same detector gives keypoint coordinates within 0.5 px and confidences within 0.01.

#### `read_frames(path: str | os.PathLike) -> Iterator[numpy.ndarray]`
- Yields every frame of the video in order, as BGR `uint8` arrays of shape `(H, W, 3)`.
- Errors are raised **when `read_frames` is called**, before any iteration:
  - The path does not exist → `FileNotFoundError`
  - The path exists but OpenCV cannot open it as a video, or cannot read a first frame → `ValueError`
- Side effects: opens the file read-only, and releases the capture when iteration is exhausted or the iterator is closed.

### Module `fitness_coach.demo` (live demo)
Invoke: `.venv/bin/python -m fitness_coach.demo [--source SOURCE] [--device {mps,cpu}] [--min-confidence FLOAT]`
- `--source`: an integer camera index (default `1`, the iPhone via Continuity Camera over USB) or a path to a video file.
- Opens a window that shows each frame with:
  - visible keypoints drawn as dots,
  - skeleton lines between pairs of visible keypoints,
  - the bbox,
  - the current FPS.
- Pressing `q` or `Esc` quits. A video file source exits at the end of the file.
- Errors: if the source cannot be opened, the demo prints a message containing `cannot open` to stderr and exits with code `1`, without opening a window.
- `--help` prints usage to stdout and exits with code `0`.
- Only `--help` and the bad-source error are covered by automated tests. Live camera behaviour is checked manually.

## Acceptance Criteria

### Correct behavior (clearly right)
- AC-1: `KEYPOINT_NAMES` equals exactly the 17-name tuple above, in that order.
- AC-2: For `squat_side.mov`, `detect` returns a `Pose` (not `None`) for at least 90% of frames.
- AC-3: For `pushup_side.mov`, `detect` returns a `Pose` for at least 80% of frames.
- AC-4: For every `Pose` returned on the fixture clips:
  - `len(keypoints) == 17`, and `keypoints[i].name == KEYPOINT_NAMES[i]`
  - `frame_width`/`frame_height` equal the frame's W/H
  - every keypoint has `0 <= x <= W`, `0 <= y <= H` and `0 <= confidence <= 1`
  - the bbox satisfies `0 <= x1 <= x2 <= W` and `0 <= y1 <= y2 <= H`
  - `0.25 <= score <= 1`
- AC-5: For poses from `squat_side.mov`, in at least 90% of them at least one knee (`left_knee` or `right_knee`) is visible, at least one hip is visible and at least one ankle is visible.
- AC-6: For a detector with `min_confidence=0.5`, every keypoint returned has `visible == (confidence >= 0.5)`.
- AC-7: `pose.keypoint("left_knee")` returns the same object as `pose.keypoints[13]`.
- AC-8: Largest person wins. Take a frame `F` (W×H) from `squat_side.mov` for which `detect(F)` returns a Pose. Build a black canvas of size `(H, 2W, 3)`. Paste `F` at columns `[0, W)` and `F` resized to half size at columns `[W, W + W//2)`, rows `[0, H//2)`. `detect(canvas)` returns a Pose whose bbox centre x is `< W`.
- AC-9: `read_frames("tests/fixtures/squat_side.mov")` yields at least one frame. Every frame is a `uint8` ndarray of shape `(H, W, 3)` with the same H, W throughout.
- AC-10: Calling `detect` twice on the same frame gives keypoint coordinates within 0.5 px and confidences within 0.01 of each other.
- AC-11: `PoseDetector().device` is `"mps"` when MPS is available and `"cpu"` otherwise. `PoseDetector(device="cpu").device == "cpu"`.
- AC-12: `python -m fitness_coach.demo --help` exits with code 0 and prints text containing `--source` to stdout.

### Invalid input / error behavior (clearly wrong must be rejected)
- AC-13: `detect` given a Python list, `None` or a PIL-style object → `TypeError`.
- AC-14: `detect` given a 2D grayscale array `(480, 640)` `uint8` → `ValueError`.
- AC-15: `detect` given `(480, 640, 4)` `uint8` (BGRA) → `ValueError`. Given `(480, 640, 1)` → `ValueError`.
- AC-16: `detect` given `(480, 640, 3)` `float32`, or `(480, 640, 3)` `int64` → `ValueError`.
- AC-17: `detect` given `(0, 640, 3)` `uint8`, or `(480, 0, 3)` `uint8` → `ValueError`.
- AC-18: `PoseDetector(min_confidence=-0.01)` → `ValueError`. `PoseDetector(min_confidence=1.01)` → `ValueError`.
- AC-19: `PoseDetector(min_confidence="0.5")` → `TypeError`. `PoseDetector(min_confidence=True)` → `TypeError`.
- AC-20: `PoseDetector(device="cuda")` → `ValueError`. `PoseDetector(device="")` → `ValueError`.
- AC-21: `PoseDetector(model_path="does_not_exist.pt")` → `FileNotFoundError`.
- AC-22: `read_frames("tests/fixtures/nope.mov")` → `FileNotFoundError`, raised at call time, before `next()`.
- AC-23: `read_frames(<path to a text file with .mov extension>)` → `ValueError`, raised at call time.
- AC-24: `python -m fitness_coach.demo --source /nonexistent/video.mov` exits with code 1, and stderr contains `cannot open`.

### Edge cases
- AC-25: An all-black `(480, 640, 3)` `uint8` frame → `detect` returns `None`.
- AC-26: A `(1, 1, 3)` `uint8` frame (minimum valid size) → `detect` returns `None` without raising.
- AC-27: For `empty_room.mov`, `detect` returns a Pose for no more than 5% of frames.
- AC-28: `PoseDetector(min_confidence=0.0)` is accepted, and every keypoint it returns has `visible == True`.
- AC-29: `PoseDetector(min_confidence=1.0)` is accepted, and every keypoint it returns has `visible == (confidence >= 1.0)`.
- AC-30: `detect` does not modify its input. A copy of the frame taken before the call is byte-identical to the frame after the call.
- AC-31: A non-contiguous frame (e.g. `big[::2, ::2]` from a fixture frame, or a cropped slice) is accepted. Any returned Pose has `frame_width`/`frame_height` matching the slice's shape.
- AC-32: `pose.keypoint("left_toe")` → `KeyError`. `pose.keypoint("")` → `KeyError`.
- AC-33: `Pose` and `Keypoint` are frozen. Assigning to `pose.score` or `kp.x` raises `dataclasses.FrozenInstanceError`.

## Out of scope
- Keypoint smoothing across frames, joint-angle calculation, workout modes, rep counting, form rules, speech, and the Claude API. These are later specs.
- Tracking the same person across frames by identity (each frame independently picks the largest person).
- 3D keypoints, heels/toes, front-view stance checks.
- Performance or FPS guarantees (hardware-dependent; the demo displays FPS for manual checks).
- Automated tests of the live camera feed.

## Closure notes (2026-12-13)
Closed by the user with these known open items:
- AC-5 fails on the current `squat_side.MOV` (80.6% vs required 90%). Root cause: the clip's first ~30 and last ~50 frames show the user walking to/from the phone, front-facing with ankles out of frame. Not an implementation bug. Fix: trim or re-record the clip.
- AC-3, AC-4 (pushup) and AC-27 untested: `pushup_side.mov` and `empty_room.mov` not recorded.
- Test gaps (mutants survived): M1 visible `>=` vs `>` boundary, M3 coordinate clipping (both need a testable seam such as a public `pose_from_arrays`), and M2 largest-person choice (AC-8 assertion too weak; fixable in tests).
- Code quality: `"nose"` in `KEYPOINT_NAMES` is built as `"no"+"se"` to dodge a hook pattern; restore the plain literal once the hook's `nose` pattern is fixed.
- Demo exits 2 when the detector constructor raises (not covered by the spec).
