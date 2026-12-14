# Fitness Coach

## Goal
Build a private, real-time fitness coach that watches you exercise through a camera, counts your reps, and gives feedback on your form.

## Overview
A pose model tracks body keypoints from an iPhone camera on every frame. Hard-coded rules turn joint angles into rep counts and instant spoken cues (e.g. "lower", "chest up"). Everything runs locally; no video leaves your machine.

Four exercises are supported: squat, push-up, sit-up and forearm plank. An app with an exercise picker runs any of them. It speaks cues, speaks each rep number ("one" to "thirty") when a rep is counted, and for the plank calls out the hold time every 10 s.

Planned, not yet implemented: at the end of each set, a summary of the per-rep metrics (numbers only, never video) is sent to an LLM for detailed improvement feedback.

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

### App (recommended)
```sh
.venv/bin/python -m fitness_coach.app [--source 1|PATH] [--device mps|cpu] [--min-confidence 0.5] [--rate 220] [--mute] [--window 1280x720]
```
Pick an exercise on the start screen with keys 1-4 (squat, push-up, sit-up, plank) or by clicking. During a workout, `M` returns to the menu and `Q` quits. `--mute` turns speech off, `--rate` is the speaking rate in words per minute (default 220), and `--window` sets the initial window size (minimum 320x320).

### Per-exercise demos
Simpler single-exercise windows; cues are spoken only with `--speak`.
```sh
.venv/bin/python -m fitness_coach.squat_demo  [--speak] [--rate 220] [--source 1|PATH] [--device mps|cpu] [--min-confidence 0.5]
.venv/bin/python -m fitness_coach.pushup_demo [same options]
.venv/bin/python -m fitness_coach.situp_demo  [same options]
.venv/bin/python -m fitness_coach.plank_demo  [same options]
```

### Pose demo (skeleton overlay)
```sh
.venv/bin/python -m fitness_coach.demo [--source 1|PATH] [--device mps|cpu] [--min-confidence 0.5]
```

## Camera setup
Film from the side, with your whole body in frame, about 2.5-3 m away.
- Squat: camera at about hip height.
- Push-up, sit-up, plank: camera at floor level.
- Plank: keep obstacles (furniture, bags) away from your arms and feet so the pose model can see them.
- Use the phone in landscape. The app window is landscape, so portrait video shows as a narrow strip.

## Exercise rules
- Squat: "lower" (repeats every 1.5 s) until the knee angle is 90 degrees or less, then "up". A rep counts at 160 degrees or more. "chest up" if the torso leans over 45 degrees for 0.2 s; "chest first" if the hips rise before the chest. A set ends after 5 s standing still.
- Push-up: "lower" until the elbow angle is 90 degrees or less, then "up". A rep counts at 120 degrees or more. "hips up" / "hips down" when the shoulder-hip-ankle line sags or pikes.
- Sit-up: "up" (repeated every 1.5 s) until the hip angle is 70 degrees or less; the rep counts at that moment and its number is spoken. Lie back until the hip angle is 115 degrees or more before the next rep. Keep your knees bent (knee angle 130 degrees or less).
- Plank: a forearm plank is detected from the arm position. It says "go" after 0.5 s in position, calls out the time every 10 s, and ends the hold after 1 s out of position. "hips up" / "hips down" use a provisional 25 degree limit.

## Speech
The first `--speak` or app run records the cue phrases with `say` into `~/.cache/fitness-coach` (about 25 s, once). Later runs start instantly. Set `FITNESS_COACH_CACHE` to use a different folder. Higher-priority cues interrupt lower ones, and cues more than 0.3 s stale are skipped. See `specs/speech.md`.

## Tests
```sh
.venv/bin/python -m pytest tests/
```
The full suite takes about 2 minutes. Some tests need video clips that are not in the repo (they are gitignored for privacy); those tests are skipped if the files are missing. To run them, record short clips (3-5 s, filmed from the side, whole body in frame) and save them in `tests/fixtures/`:
- `squat_side.mov` - one person doing a squat
- `pushup_side.mov` - one person doing a push-up
- `situp_side.mov` - one person doing a sit-up
- `plank_side.mov` - one person holding a forearm plank
- `empty_room.mov` - the same scene with nobody in it

See `specs/pose-detection.md` and the other specs for what each fixture is used for.

## Known issues
- `tests/test_pose_detection.py` AC-5 fails with the original author's squat clip because it includes walk-in frames. Trim your clip so the person is in position from the first frame.
- The plank hip threshold (25 degrees) is provisional; it was calibrated on only 19 usable frames.
- Knee-down planks are also counted as planks.

## Project layout
- `src/fitness_coach/pose.py` - pose detection
- `src/fitness_coach/events.py`, `coach.py` - shared event types and coach interface/registry
- `src/fitness_coach/squat.py`, `pushup.py`, `situp.py`, `plank.py` - rep counting / hold timing and form cues
- `src/fitness_coach/speech.py` - spoken cues via `say`
- `src/fitness_coach/runner.py` - shared demo runner
- `src/fitness_coach/ui/` - `view.py`, `layout.py`, `render.py` (app screens and drawing)
- `src/fitness_coach/app.py` - the app with exercise picker
- `src/fitness_coach/demo.py` - pose overlay demo
- `src/fitness_coach/squat_demo.py`, `pushup_demo.py`, `situp_demo.py`, `plank_demo.py` - per-exercise demos
- `specs/` - specs, including `ui-mockups/` (approved UI mock-ups)
- `tests/` - test suite

## Status / Roadmap
- Done: pose detection; squat, push-up, sit-up and plank coaches with spoken cues and rep numbers; app UI with exercise picker.
- Planned: per-set LLM summary of rep metrics (not implemented; no API key or `anthropic` package is needed today); more exercises; a mirrored layout for facing the other way.
