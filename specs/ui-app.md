# Spec: Coach App UI (exercise picker and clear workout screen)

**Status: DONE: VERIFIED by test-reviewer, closed 2026-12-13 (orchestrator-approved under user's delegated authority)**

## Goal
One app, `python -m fitness_coach.app`, that opens a **start screen** where the user clicks or presses 1–4 to pick Squat, Push-up, Sit-up or Plank, then runs that coach with a **workout screen** designed to be read at 2.5–3 m. It shows:
- a big instruction banner with a direction arrow (↓ LOWER, ↑ UP);
- an unmistakable rep counter that flashes on every counted rep;
- a depth gauge with the target line;
- orange form warnings;
- a plank hold timer;
- a set summary card.

The design follows the approved mock-ups in `specs/ui-mockups/`, adapted to fit the actual window. The default is landscape, since the display is a laptop.

## Interface Contract

### Environment and layout
- Same project and `.venv`. **No new dependencies.** Rendering uses OpenCV plus Pillow (Pillow is already installed as an ultralytics dependency).
- Fonts: `/System/Library/Fonts/SFNS.ttf`, falling back to `/System/Library/Fonts/Helvetica.ttc`, then to `PIL.ImageFont.load_default(size=...)`. A missing font must never raise.
- Test command: `.venv/bin/python -m pytest tests/`.
- Developer-owned: `src/`.
  - New package `src/fitness_coach/ui/` (`__init__.py`, `view.py`, `layout.py`, `render.py`) and `src/fitness_coach/app.py`.
  - Modified: `events.py` (new `Gauge`), `coach.py` (Protocol gains `gauge`), `squat.py`, `pushup.py` and `situp.py` (the `gauge` property only), `plank.py` (`gauge` returns `None`).
  - The existing demos and `runner.py` are unchanged.
- Tester-owned: `tests/` (new `tests/test_ui.py`). Existing tests may be extended only to cover `gauge`.
- Reference material (read-only): `specs/ui-mockups/*.png`, `README.md` (component table, colours, sizes) and `mockup.py` (its drawing approach may be reused).

### `Gauge` (in `fitness_coach.events`; frozen dataclass)
`Gauge(label: str, value: float | None, target: float, start: float, goal: float)`
- `start` is where the scale begins (top of the bar), and `goal` is the end the user moves toward. For all coaches here `goal < target < start`, so a lower value is better.
- Property `reached: bool` is `value is not None and value <= target + 1e-9`.
- Property `fraction: float | None` gives the marker position, clamped to [0, 1]: `(start − value) / (start − goal)`. It is `None` if `value` is `None`.

### `gauge` property on coaches (read-only, added to the `Coach` Protocol)
| Coach | label | value | target | start | goal |
|---|---|---|---|---|---|
| Squat | `"KNEE"` | knee angle θ from the most recent non-skipped frame (raw), else `None` | `config.parallel_knee_angle` | 170.0 | 60.0 |
| Push-up | `"ELBOW"` | smoothed θ from the most recent non-skipped frame, else `None` | `config.bottom_elbow_angle` | 170.0 | 60.0 |
| Sit-up | `"HIP"` | smoothed h from the most recent non-skipped frame, else `None` | `config.top_hip_angle` | 170.0 | 50.0 |
| Plank | — | `gauge` is `None` | | | |

Adding `gauge` must not change any coach's events or other state. All existing coach tests stay green.

### Module `fitness_coach.ui.view` (pure logic, no drawing)
- `DISPLAY_NAME = {"squat": "SQUAT", "pushup": "PUSH-UP", "situp": "SIT-UP", "plank": "PLANK"}`.
- `Banner(kind: str, text: str, icon: str | None)` (frozen):
  - `kind` is one of `"guide"` (blue), `"warn"` (orange), `"success"` (green) and `"info"` (neutral dark).
  - `icon` is one of `"arrow_down"`, `"arrow_up"`, `"curl_up"`, `"warning_up"`, `"warning_down"`, `"check"` and `None`.
- `Summary(exercise: str, reps: int | None, hold_s: float | None, best_angle: float | None, best_label: str | None, cue_counts: dict[str, int])` (frozen).
- `ViewState` (frozen):
  - `exercise` (the display name), `phase`, `banner`;
  - `chip: str | None` (the de-emphasised guidance shown during a warning);
  - `reps: int | None` (`None` for plank), `rep_flash: bool`;
  - `gauge: Gauge | None`;
  - `hold_s: float | None` and `next_callout_s: int | None` (plank only);
  - `summary: Summary | None`;
  - `tracking: bool`.
- `ViewTracker(coach_name: str)`. `coach_name` must be a key of `COACHES`, otherwise `ValueError`.
  - `feed(events: list, coach, t: float, tracking: bool) -> None` records the events returned by one `coach.update` call at time `t`, plus whether a pose was detected this frame.
  - `state(coach, t: float) -> ViewState` returns the view for time `t`. It is pure given the fed history.
- **Constants:**
  - `REP_BANNER_S = 1.2`, `REP_FLASH_S = 0.6`, `WARN_BANNER_S = 1.5` and `CALLOUT_BANNER_S = 1.5`.
  - Form cue kinds: `chest_up`, `hips_rising`, `hips_up` and `hips_down`.
  - Rep events: `RepCompleted`, `PushupRepCompleted` and `SitupRepCompleted`.
- **Banner rules**, in priority order; the first that applies wins. "Within X s" means `0 <= t − t_event <= X`.
  1. A rep event within `REP_BANNER_S` → `Banner("success", f"REP {rep}", "check")`.
  2. A `hold_N` cue **or the `hold_start` cue** within `CALLOUT_BANNER_S` → `Banner("success", ALL_CUE_TEXT[kind].upper(), "check")`. So `hold_start` shows "GO" for 1.5 s.
  3. A form cue within `WARN_BANNER_S` (the most recent one) → `Banner("warn", ALL_CUE_TEXT[kind].upper(), icon)`, where:
     - `chest_up`, `hips_rising` and `hips_up` use `warning_up`;
     - `hips_down` uses `warning_down`;
     - `chip` = the text of the phase guidance from rule 4 (`None` if rule 4's banner is `info`).
  4. Phase guidance:

     | Coach | Phase | Banner |
     |---|---|---|
     | squat | `down` | `guide`, "LOWER", `arrow_down` |
     | squat | `up` | `guide`, "UP", `arrow_up` |
     | squat | `top` | `info`, "READY", `None` |
     | squat | `idle` | `info`, "GET INTO POSITION", `None` |
     | pushup | `down` | `guide`, "LOWER", `arrow_down` |
     | pushup | `up` | `guide`, "UP", `arrow_up` |
     | pushup | `top` | `info`, "READY", `None` |
     | pushup | `idle` | `info`, "GET INTO PLANK POSITION", `None` |
     | situp | `rising` | `guide`, "UP", `curl_up` |
     | situp | `up` | `guide`, "LIE BACK", `arrow_down` |
     | situp | `rest` | `info`, "READY", `None` |
     | situp | `idle` | `info`, "LIE DOWN, KNEES BENT", `None` |
     | plank | `holding` | `info`, "HOLD", `None` |
     | plank | `idle` | `info`, "GET INTO A FOREARM PLANK", `None` |

  - `chip` is `None` unless rule 3 applied.
- `rep_flash` is True if a rep event happened within `REP_FLASH_S`.
- `reps` is `coach.reps` for the rep coaches, and `None` for plank.
- `gauge` is `coach.gauge`.
- **Plank fields:**
  - `hold_s` is `coach.hold_seconds` while `holding`, otherwise `None`.
  - `next_callout_s` is the next multiple of 10 strictly greater than `hold_s` when `hold_s < 300`. It is `None` when `hold_s >= 300` (no call-out after "five minutes") or when not holding. For example, 295 → 300, 299.9 → 300, 300.0 → `None`.
- **Summary:**
  - It appears after a `SetEnded` (rep coaches) or a `PlankHoldEnded` (plank).
  - It is cleared by the next `SetStarted` or `PlankHoldStarted`.
  - Contents:
    - `reps`: from `SetEnded.reps` (`None` for plank);
    - `hold_s`: `PlankHoldEnded.duration_s` (plank only);
    - `best_angle`: the minimum of the rep events' angle metric (`min_knee_angle`, `min_elbow_angle` or `min_hip_angle`) over that set, `None` if no reps;
    - `best_label`: "KNEE", "ELBOW" or "HIP" (`None` for plank);
    - `cue_counts`: a count per form cue kind emitted during that set (plank: during that hold). Kinds with zero count are omitted.
- `tracking` is the value passed to the most recent `feed`.

### Module `fitness_coach.ui.layout` (pure geometry)
`Rect(x0, y0, x1, y1)` holds ints, with `x0 < x1` and `y0 < y1`.

`workout_layout(width: int, height: int, frame_w: int, frame_h: int) -> WorkoutLayout`, with rects:
- `header`, `footer`, `video`, `banner`, `chip`, `rep_card`, `gauge`, `timer`, `summary`;
- and font sizes in px: `banner_font`, `rep_font`, `secondary_font`, `tertiary_font`.

- **Landscape** (`width >= height`):
  - `video` has the frame's aspect ratio (±1 px), centred horizontally, as tall as possible between `header` and `footer`.
  - The left side panel (x < `video.x0`) holds `rep_card` above `gauge`.
  - The right side panel (x > `video.x1`) holds `banner` above `chip`.
  - If a side panel would be narrower than `0.18 * width`, the video is shrunk (still keeping its aspect ratio) until both panels are at least `0.18 * width` wide.
  - `timer` sits in the right panel (plank uses it in place of `banner`), and `summary` is centred over the video.
- **Portrait** (`width < height`): the mock-up layout. `video` fills between header and footer (letterboxed to the frame's aspect ratio), and the banner, rep card, gauge, chip and timer use the fractions in `specs/ui-mockups/README.md`, overlaid on the video.
- **Invariants:**
  - every rect lies inside the window;
  - `header`, `footer` and `video` don't overlap;
  - in landscape, none of `banner`, `chip`, `rep_card`, `gauge` and `timer` overlaps `video` or each other (except that `timer` may share the space of `banner`);
  - `banner_font >= 0.09*min(width,height)`;
  - `rep_font >= 0.18*min(width,height)`;
  - `secondary_font >= 0.035*min(width,height)`;
  - `tertiary_font >= 0.025*min(width,height)`.
- **Errors:** `width` or `height` < 320, or `frame_w` / `frame_h` < 1 → `ValueError`.

`start_layout(width: int, height: int, n: int) -> StartLayout`:
- It has `tiles: list[Rect]` (length `n`, 1 ≤ n ≤ 6), `title`, `hint` and `status`.
- Landscape is one row of tiles; portrait is a grid of 2 columns.
- Tiles don't overlap and lie inside the window.
- `tile_at(start_layout, x, y) -> int | None` returns the 0-based tile index containing the point (edges inclusive), or `None`.

### Module `fitness_coach.ui.render`
- `render_workout(frame_bgr, pose, view: ViewState, layout: WorkoutLayout, coach_name: str) -> np.ndarray`:
  - returns a new `uint8` BGR image of the layout's window size;
  - the input frame is not modified;
  - it draws the dimmed video, the skeleton (measured joints highlighted in the state colour), the header (exercise and phase), the footer (tracking dot and "M menu  Q quit"), the banner with icon, the chip, the rep card (green and enlarged while `rep_flash`), the gauge (zone, target line, marker, green when `reached`), the timer ring for plank, and the summary card when `view.summary` is set;
  - colours are as in the mock-up README.
- `render_start(layout: StartLayout, names: list[str], status: str) -> np.ndarray`: tiles with key caps 1..n, pictograms, names, the hint pill and the status line.
- Must not raise for any combination of `ViewState` fields, `pose=None`, or any window size ≥ 320×320.
- **Performance:** the mean `render_workout` time at 1280×720 over 20 frames is ≤ 60 ms on this Mac.

### Module `fitness_coach.app`
Invoke: `.venv/bin/python -m fitness_coach.app [--source 1|PATH] [--device mps|cpu] [--min-confidence 0.5] [--rate 220] [--mute] [--window WxH]`
- `--window` defaults to `1280x720`. The window is resizable (`cv2.WINDOW_NORMAL`).
- **Flow:**
  1. Open the source; failure → `cannot open` on stderr and exit 1, before any window or recording.
  2. Load the detector, then show the start screen. Keys `1`–`4` or a click on a tile choose `COACHES` in registry order. `Q`/`Esc` quits.
  3. The workout loop: detect → `coach.update` → `ViewTracker.feed` → render.
     - Speech is **on by default**, using `Speaker(phrases=coach.cue_text, priority=coach.cue_priority)` with the permanent cache, unless `--mute`.
     - `M` returns to the start screen; a new coach is created on the next pick. `Q`/`Esc` quits.
     - A video file source ends at end of file and returns to the start screen.
  4. Events are printed to stdout as in the demos.
- `--help` exits with code 0 and lists `--source`, `--mute`, `--rate` and `--window`. A malformed `--window` (e.g. `abc`, or below 320×320) gives the argparse usage error (exit 2).
- The live window behaviour is checked by the user. Automated tests cover the pure modules, the render smoke and performance, and the CLI.

## Acceptance Criteria

### Gauge and coaches
- UI-1: A new coach has `gauge.value is None` (squat, pushup, situp). Plank's `gauge is None`.
- UI-2: After squat frames with θ=120 and then θ=85: `gauge.value == 85` (raw), `reached is True`, `target == 90`, and `fraction == (170−85)/110`. At θ=95: `reached is False`.
- UI-3: Push-up with `smoothing_frames=3` and θ frames 100, 100, 170 → `gauge.value == 100` (smoothed). Sit-up with h frames 95, 65 (`smoothing_frames=1`) → 65, `reached` True.
- UI-4: `Gauge.fraction` clamps: a value of 200 → 0.0, 40 → 1.0, `None` → `None`. A skipped frame leaves `gauge.value` unchanged.
- UI-5: Adding `gauge` changes no events. The existing coach test files pass unmodified.

### View logic
- UI-6: Phase guidance. For every (coach, phase) row in the table, a tracker with no recent cues gives exactly that `Banner`.
- UI-7: A rep banner. After feeding `[Cue(t,"rep_3"), RepCompleted(t,3,...)]` at t=10.0:
  - `state(10.0)` and `state(11.2)` give `Banner("success","REP 3","check")`; `state(11.21)` falls back to phase guidance;
  - `rep_flash` is True at 10.6 and False at 10.61.
- UI-8: A warning. Push-up `Cue(5.0,"hips_down")` while the phase is `down` → at 5.0–6.5: `Banner("warn","HIPS DOWN","warning_down")` with `chip == "LOWER"`. At 6.51 → `Banner("guide","LOWER","arrow_down")` and `chip is None`.
- UI-9: Priority. A rep event at 10.0 and a form cue at 10.5 → the rep banner at 10.5–11.2, then the warning until 12.0.
- UI-10: Plank. Holding with `hold_seconds` 42.3 → `hold_s == 42.3` and `next_callout_s == 50`. At exactly 40.0 → 50. After 300 → `None`. Idle → both `None`. `Cue("hold_40")` at t → `Banner("success","FORTY SECONDS","check")` for 1.5 s.
- UI-11: Summary (squat). SetStarted, then reps with `min_knee_angle` 88 and 84, `chest_up`×2 and `hips_rising`×1, then `SetEnded(…, 2)` → `Summary("SQUAT", 2, None, 84, "KNEE", {"chest_up":2,"hips_rising":1})`. The next `SetStarted` clears it.
- UI-12: Summary (plank). `PlankHoldEnded(t, 42.0)` with 1 `hips_up` during the hold → `Summary("PLANK", None, 42.0, None, None, {"hips_up":1})`.
- UI-13: `reps` is `None` for plank and `coach.reps` otherwise. `tracking` reflects the last `feed`. `ViewTracker("yoga")` → `ValueError`.

### Layout
- UI-14: For each of (1280,720), (1920,1080), (1440,900), (800,600), (1080,1920), (720,1280) with a 1080×1920 frame, and also a 1920×1080 frame, all invariants hold.
- UI-15: Landscape 1280×720 with a portrait frame: `video` aspect within ±1 px of 1080:1920, centred. `rep_card`/`gauge` are left of `video`, `banner`/`chip` are right of `video`, and both side panels are ≥ 0.18×width.
- UI-16: `workout_layout(319, 720, …)` → `ValueError`; `frame_w=0` → `ValueError`.
- UI-17: `start_layout`, for n=4 at 1280×720 and 1080×1920: tiles don't overlap and lie inside the window. `tile_at` returns the index at each tile's centre and on its edges, and `None` in gaps, outside, and for negative coordinates.

### Render
- UI-18: `render_workout` returns `(H, W, 3)` `uint8` for every layout size in UI-14. It runs over a matrix of view states (each coach × each phase × banner kinds × `rep_flash` × summary on/off × gauge `None`/reached/not reached × `pose=None`/real pose) without raising, and leaves the input frame byte-identical.
- UI-19: Changing the banner, `rep_flash` or summary changes the output pixels in the corresponding layout rect (a sanity check that the components are actually drawn).
- UI-20: `render_start` returns the window size for n=4, in landscape and portrait.
- UI-21: Performance: mean `render_workout` at 1280×720 over 20 frames ≤ 60 ms.
- UI-22: With every font path missing (monkeypatched), rendering still works.

### App CLI
- UI-23: `python -m fitness_coach.app --help` → exit 0, listing `--source`, `--mute`, `--rate` and `--window`.
- UI-24: `--source /nonexistent.mov` → exit 1 and `cannot open`. `--window abc` → exit 2.

## Out of scope
- Restarting or skipping a set by key, settings screens, user profiles, history.
- Animation beyond the timed flash/banner states (expanding rings are optional).
- Mirroring the layout for a person facing the other way (noted for later).
- Automated checks of how the live window looks. That's the user's review.

## Closure notes (2026-12-13)
- Verified: `tests/test_ui.py` 160 passed, including the `hold_start` GO-banner test. Full suite at review: 1096 passed, 1 skipped (`empty_room.mov`), 1 known failure (pose AC-5). All mutants killed; one flash-boundary variant was equivalent in floats.
- Real-clip rendering at 1280×720: mean 30.8 ms, max 59.8 ms over 1168 frames.
- Implementation choices within the spec: the plank timer has its own rect below the chip (allowed); the gauge goal for HIP is at the top; the header shows the raw phase; banner timing uses `feed`'s `t`.
- Extras not in the spec (harmless, check live): an orange hips call-out (ring and arrow on the hip) for push-up and plank warnings; if the speech cache fails, the app continues muted with a warning; picking an exercise rewinds a video-file source.
- Open for the user's live check: the look on the real screen, the start screen with mouse and keys, M/Q, and speech. With a portrait phone the video is a narrow centre strip at 16:9; a landscape phone fills more.
