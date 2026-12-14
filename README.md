# Fitness Coach

## Goal
Build a private, real-time fitness coach that watches you exercise through a camera, counts your reps, and gives feedback on your form.

## Overview
A pose model tracks body keypoints from an iPhone camera on every frame. Hard-coded rules turn joint angles into rep counts and instant spoken cues (e.g. "lower", "chest up"). Everything runs locally; no video leaves your machine.

Planned, not yet implemented: at the end of each set, a summary of the per-rep metrics (numbers only, never video) is sent to an LLM for detailed improvement feedback. Push-ups and other exercises are also planned.

## Requirements
- macOS (speech uses the built-in `say` command).
- Python 3.12 or newer.
- An iPhone used as a camera through Continuity Camera over a USB cable (wireless did not work on the author's setup). It normally appears as camera index 1. If not, pass `--source 0` or `--source 2`. You can also pass a path to a video file.
- Camera permission for your terminal app: System Settings -> Privacy & Security -> Camera.
- Optional: Apple GPU (MPS) is used if available; otherwise use `--device cpu`.

## Setup
```sh
python3.12 -m venv .venv
.venv/bin/pip install -e .          # ultralytics, opencv-python, numpy, sounddevice, soundfile
.venv/bin/pip install pytest        # only needed to run the tests
```
The pose model `yolo11n-pose.pt` is downloaded automatically by Ultralytics on first run (into the current directory; it is gitignored), so the first run needs internet access.

## Run

### Pose demo (skeleton overlay)
```sh
.venv/bin/python -m fitness_coach.demo [--source 1|PATH] [--device mps|cpu] [--min-confidence 0.5]
```

### Squat coach
```sh
.venv/bin/python -m fitness_coach.squat_demo --speak [--rate 220] [--source 1|PATH] [--device mps|cpu] [--min-confidence 0.5]
```
Without `--speak`, cues are shown on screen only. `--rate` is the speaking rate in words per minute (default 220).

How to use it: stand side-on to the camera about 2.5-3 m away with your whole body in frame.
- It says "lower" (repeating every 1.5 s) until your knee angle reaches 90 degrees or less (parallel), then "up".
- A rep counts when your knee angle returns to 160 degrees or more.
- "chest up" if your torso leans more than 45 degrees for 0.2 s; "chest first" if your hips rise before your chest.
- A set ends after 5 s of standing still.

Speech: with `--speak`, the cue phrases are pre-recorded with `say` at startup (about 3 s). Higher-priority cues interrupt lower ones, and cues that are more than 0.3 s stale are skipped. See `specs/speech.md`.

## Tests
```sh
.venv/bin/python -m pytest tests/
```
Some tests need video clips that are not in the repo (they are gitignored for privacy). Those tests are skipped if the files are missing. To run them, record short clips (3-5 s, filmed from the side, whole body in frame) and save them as:
- `tests/fixtures/squat_side.mov` - one person doing a squat
- `tests/fixtures/pushup_side.mov` - one person doing a push-up
- `tests/fixtures/empty_room.mov` - the same scene with nobody in it

See `specs/pose-detection.md` for what each fixture is used for.

Known issue: `tests/test_pose_detection.py` AC-5 fails with the original author's squat clip because it includes walk-in frames. Trim your clip so the person is in position from the first frame.

## Project layout
- `src/fitness_coach/pose.py` - pose detection
- `src/fitness_coach/squat.py` - squat rep counting and form cues
- `src/fitness_coach/speech.py` - spoken cues via `say`
- `src/fitness_coach/demo.py` - pose overlay demo
- `src/fitness_coach/squat_demo.py` - live squat coach
- `specs/` - specs (`pose-detection.md`, `speech.md`, `squat-coach.md`)
- `tests/` - test suite

## Status / Roadmap
- Done: pose detection, squat coach with spoken cues.
- Planned: push-up mode and other exercises; per-set LLM summary of rep metrics (not implemented, no API key or `anthropic` package is needed today).
