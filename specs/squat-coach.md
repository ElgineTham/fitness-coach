# Spec: Squat Coach (guided live cues)

**Status: DONE: Revision 4 VERIFIED (via `specs/pushup-coach.md` review), 2026-12-13**

_Revision 4 (2026-12-13): `SquatCoach` emits a rep-number cue `Cue(t, "rep_n")` (n ≤ 30) in the same call as `RepCompleted`; it gains the `name`/`cue_text`/`cue_priority` attributes; `Cue`/`SetStarted`/`SetEnded` move to `fitness_coach.events` (re-exported here). The normative text for these changes is in `specs/pushup-coach.md`._

_Revision 3 (2026-12-13): `CUE_TEXT` changed to the short phrases actually spoken ("lower", "up", "chest up", "chest first"), so on-screen text matches the speech._

_Revision 2 (2026-12-13): parallel is now defined by knee angle (`parallel_knee_angle`, default 90°) instead of hip-vs-knee height; added AC-13b boundary cases._

## Goal
Turn a stream of side-view poses into a guided, live squat coach. It tells the user to go lower ("lower") until they reach parallel, then to stand up ("up"). While they move, it watches for too much forward lean and for the hips rising first. It counts reps and groups them into sets. This spec covers the cue logic and a live demo that shows the cues on screen and can optionally speak them. A proper speech queue is a later spec.

## Interface Contract

### Environment
- Same as `specs/pose-detection.md`: Python 3.12, `.venv/`, package `fitness_coach` (src layout), installed editable.
- Test command: `.venv/bin/python -m pytest tests/`. The existing pose tests must keep passing.

### File layout
- Developer-owned (implementation): `src/` (new files `src/fitness_coach/squat.py` and `src/fitness_coach/squat_demo.py`) and `pyproject.toml`. Don't change the public behaviour of `fitness_coach.pose`.
- Tester-owned (tests): `tests/` (new file `tests/test_squat.py`; shared helpers may go in `tests/conftest.py` without breaking existing tests).
- Fixture (user-owned, optional): `tests/fixtures/squat_side.mov`.

### Coordinates and geometry
All points are image pixels `(x, y)`. x grows to the right and **y grows downward**. Angles are in degrees.

Module `fitness_coach.squat` exposes two pure helper functions:

- `knee_angle(hip: tuple[float, float], knee: tuple[float, float], ankle: tuple[float, float]) -> float`
  - Returns the angle at `knee` between the vectors knee→hip and knee→ankle, in `[0, 180]`.
  - If either vector has zero length, raises `ValueError`.
  - Examples: hip `(500,500)`, knee `(500,700)`, ankle `(500,900)` → `180.0`. Hip `(350,700)`, knee `(500,700)`, ankle `(500,900)` → `90.0`. Hip `(400,600)`, knee `(500,700)`, ankle `(500,900)` → `135.0`.
- `torso_angle(shoulder: tuple[float, float], hip: tuple[float, float]) -> float`
  - Returns the angle between the vector hip→shoulder and straight up `(0, -1)`, in `[0, 180]`. Leaning forward or backward both increase it.
  - If shoulder equals hip, raises `ValueError`.
  - Examples: shoulder `(500,300)`, hip `(500,500)` → `0.0`. Shoulder `(700,300)`, hip `(500,500)` → `45.0`. Shoulder `(300,300)`, hip `(500,500)` → `45.0`.
- Results are within `1e-6` of the exact value.

**Parallel:** `θ <= config.parallel_knee_angle`, where θ is the knee angle. The knee angle is used rather than hip-vs-knee height because it doesn't depend on phone tilt, distance or which way the user faces. (Changed in revision 2: the earlier hip-height rule never triggered on real footage.)

### Side selection (per frame)
- A side (left or right) is **usable** if its `shoulder`, `hip`, `knee` and `ankle` keypoints are all `visible`.
- If both sides are usable, use the one with the higher mean confidence over those 4 keypoints. If they tie, use the left.
- If neither side is usable, or `pose is None`, the frame is **skipped** (see below).

### Config
`SquatConfig` (frozen dataclass), all fields keyword-only with these defaults:

| Field | Default | Meaning |
|---|---|---|
| `descent_knee_angle` | `150.0` | Knee angle `<` this starts a descent |
| `lockout_knee_angle` | `160.0` | Knee angle `>=` this is the top (lockout) |
| `parallel_knee_angle` | `90.0` | Knee angle `<=` this counts as parallel depth |
| `go_lower_repeat_s` | `1.5` | Repeat "go lower" this often until parallel |
| `lean_limit_deg` | `45.0` | Torso angle `>` this counts as too much lean |
| `lean_hold_s` | `0.2` | Lean must persist this long before "chest up" |
| `chest_up_cooldown_s` | `3.0` | Minimum time between "chest up" cues |
| `hips_rise_deg` | `10.0` | Torso angle increase past the bottom that counts as hips rising first |
| `ascent_confirm_deg` | `5.0` | Knee angle must rise this far above its minimum to count as ascending |
| `idle_timeout_s` | `5.0` | Time at the top with no descent before the set ends |

Validation happens when `SquatCoach(config)` is constructed. A bad config raises `ValueError` if:
- `not (0 < descent_knee_angle < lockout_knee_angle <= 180)`,
- `not (0 < parallel_knee_angle < descent_knee_angle)`,
- any of the `_s` durations is `<= 0`,
- `not (0 < lean_limit_deg < 90)`, or
- `hips_rise_deg <= 0` or `ascent_confirm_deg <= 0`.

### Events (frozen dataclasses)
- `SetStarted(t: float)`
- `Cue(t: float, kind: str)`
  - `kind` is one of `"go_lower"`, `"stand_up"`, `"chest_up"`, `"hips_rising"`.
  - Property `text` gives the spoken phrase.
- `RepCompleted(t: float, rep: int, min_knee_angle: float, max_torso_angle: float, duration_s: float)`
  - `rep` is 1-based within the set.
  - `min_knee_angle` and `max_torso_angle` are taken over the rep's non-skipped frames.
  - `duration_s` is `t` minus the `t` of that rep's descent start.
- `SetEnded(t: float, reps: int)`

`CUE_TEXT: dict[str, str]` maps each cue kind to its phrase:
- `{"go_lower": "lower", "stand_up": "up", "chest_up": "chest up", "hips_rising": "chest first"}`
- `Cue.text == CUE_TEXT[kind]`.

### `SquatCoach`
Import: `from fitness_coach.squat import SquatCoach, SquatConfig, Cue, RepCompleted, SetStarted, SetEnded, CUE_TEXT, knee_angle, torso_angle`

Constructor: `SquatCoach(config: SquatConfig | None = None)`. `None` means default config.

Read-only properties:
- `phase: str`, one of `"idle"`, `"top"`, `"down"`, `"up"`. Starts as `"idle"`.
- `reps: int`, the number of reps completed in the current set. Starts at `0`, resets to `0` at `SetStarted`, and is kept after `SetEnded` until the next `SetStarted`.

Method: `update(pose: Pose | None, t: float) -> list[Event]`
- `t` is a timestamp in seconds.
- Errors:
  - `pose` is not a `Pose` and not `None` → `TypeError`
  - `t` is not an `int`/`float`, or is a `bool` → `TypeError`
  - `t` is NaN or infinite → `ValueError`
  - `t` is less than the previous call's `t` → `ValueError`

  An equal `t` is allowed. A call that raises changes no state.
- No side effects outside the object. Deterministic: the same sequence of calls gives the same events.
- **Skipped frames:** they never change phase, never start or reset any timer or run, and never emit a `Cue`. The only thing that can happen on a skipped frame is the idle timeout (rule T3).
- **One cue per update:** at most one `Cue` per call. If several are due, the winner is chosen in this priority order: `hips_rising` > `chest_up` > `stand_up` > `go_lower`. The losers are **dropped**, not queued. A dropped `go_lower` still resets the go-lower timer to this `t`. A dropped `stand_up` is not said later in that rep.
- **Event order** within one call: `SetStarted`, then `Cue`, then `RepCompleted`, then `SetEnded`.

On each non-skipped frame, compute from the selected side:
- `θ = knee_angle(hip, knee, ankle)`
- `φ = torso_angle(shoulder, hip)`
- `parallel`

Then apply these rules.

**State transitions:**
- T1, from `idle`: if `θ < descent_knee_angle`:
  - emit `SetStarted(t)`, then `Cue(t, "go_lower")`;
  - set reps to 0;
  - phase becomes `down`; the rep's descent starts at `t`; the go-lower timer starts at `t`.
- T2, from `top`: if `θ < descent_knee_angle`:
  - emit `Cue(t, "go_lower")`;
  - phase becomes `down`; descent starts at `t`; the go-lower timer starts at `t`.
- T3, from `top`: if `t - top_since >= idle_timeout_s`:
  - emit `SetEnded(t, reps)`; phase becomes `idle`.
  - This is checked on **every** call, including skipped frames, and before T2.
  - `top_since` is the `t` at which the phase last became `top`.
- T4, from `down`: if `parallel`:
  - emit `Cue(t, "stand_up")`; phase becomes `up`.
  - This is the only time `stand_up` is emitted, at most once per rep.
- T5, from `down`: if not `parallel` and `t - go_lower_timer >= go_lower_repeat_s`:
  - emit `Cue(t, "go_lower")`; the timer resets to `t`.
- T6, from `down`: if `θ >= lockout_knee_angle` (rose without reaching parallel):
  - phase becomes `top`, `top_since = t`;
  - no `RepCompleted`, no cue; reps unchanged.
  - Checked before T5. When T6 fires, T5 does not.
- T7, from `up`: if `θ >= lockout_knee_angle`:
  - `reps += 1`; emit `RepCompleted(t, reps, ...)`;
  - phase becomes `top`, `top_since = t`.

**Form checks** (only in `down` and `up`):
- F1, chest up:
  - A **lean run** starts at the first non-skipped frame where `φ > lean_limit_deg` and resets on any non-skipped frame where `φ <= lean_limit_deg`, or when the phase leaves `down`/`up`. Skipped frames neither extend nor reset it.
  - `chest_up` is due when `t - lean_run_start >= lean_hold_s`, and either no `chest_up` has been emitted yet or `t - last_chest_up >= chest_up_cooldown_s`.
  - `last_chest_up` is updated only when a `chest_up` is actually emitted.
- F2, hips rising first:
  - Over the rep's non-skipped frames, from descent start onward, track `θ_min` and `φ_at_min` (the `φ` on the frame where `θ_min` was last lowered).
  - In phase `up`, `hips_rising` is due when all of these hold:
    - `θ >= θ_min + ascent_confirm_deg` (ascending),
    - `θ <= (θ_min + lockout_knee_angle) / 2` (first half of the ascent),
    - `φ - φ_at_min > hips_rise_deg`.
  - At most once per rep. If it was due but dropped, it can still fire on a later frame of the same rep.

At most **one** state transition happens per call. For example, a frame that triggers T1 is not also checked against T4.

**Time comparisons:** every "elapsed `>=` duration" check uses a tolerance of `1e-9`, i.e. `elapsed >= duration - 1e-9`. This makes `1.2 - 1.0 >= 0.2` true despite floating-point error.

Transitions are evaluated first, then form checks, on the same frame using the phase *after* any transition. The cue priority above decides between them. The cue from T1 or T2 counts as a `go_lower` for priority.

### Module `fitness_coach.squat_demo` (live demo)
Invoke: `.venv/bin/python -m fitness_coach.squat_demo [--source SOURCE] [--device {mps,cpu}] [--min-confidence FLOAT] [--speak]`
- `--source` is the same as in `fitness_coach.demo`: an integer camera index (default `1`) or a video file path.
- For each frame it runs `PoseDetector.detect` and then `SquatCoach.update`. Timestamps:
  - camera: `time.monotonic()`;
  - file: `frame_index / fps`, where fps is `CAP_PROP_FPS`, or 30 if that is 0 or missing.
- The window shows:
  - the skeleton,
  - the current phase,
  - the rep count,
  - the most recent cue text in large letters, for 1.5 s.
- Every event is printed to stdout, one line per event, in the form `"{t:.2f} {EventClass} {details}"`.
- `--speak`: each emitted `Cue` is spoken with macOS `say` in a non-blocking subprocess. If the previous `say` is still running, the new cue is dropped (not queued).
- Pressing `q` or `Esc` quits. A file source exits at the end of the file.
- If the source can't be opened, it prints a message containing `cannot open` to stderr and exits with code `1`. `--help` prints usage containing `--speak` and exits `0`.

## Acceptance Criteria

Test poses are built by hand as `Pose`/`Keypoint` objects with known coordinates. Unless stated otherwise, only the left side is visible with confidence 0.9, and the right-side points have confidence 0.1 and are not visible. "Standing" means shoulder `(500,300)`, hip `(500,500)`, knee `(500,700)`, ankle `(500,900)` (θ=180, φ=0). Poses at a given θ/φ may use any coordinates that produce those values. "Parallel" in an AC means θ ≤ 90 (the default `parallel_knee_angle`).

### Correct behavior (clearly right)
- AC-1: `knee_angle` returns 180.0, 90.0 and 135.0 for the three contract examples. `torso_angle` returns 0.0, 45.0 and 45.0 for its three examples (within 1e-6).
- AC-2: A new `SquatCoach()` has `phase == "idle"` and `reps == 0`. Feeding a standing pose emits `[]` and the phase stays `idle`.
- AC-3: One good rep. Feed:
  - standing at t=0.0;
  - θ=140, not parallel at t=0.5;
  - θ=90, parallel at t=1.0;
  - θ=120 at t=1.5;
  - standing at t=2.0.

  All with φ=20. The events are, in order:
  - `[SetStarted(0.5), Cue(0.5,"go_lower")]` at 0.5;
  - `[Cue(1.0,"stand_up")]` at 1.0;
  - `[]` at 1.5;
  - `[RepCompleted(t=2.0, rep=1, min_knee_angle=90, max_torso_angle=20, duration_s=1.5)]` at 2.0.

  After that, `reps == 1` and `phase == "top"`.
- AC-4: Three good reps in a row give `RepCompleted` with `rep` 1, 2 and 3. Each rep after the first starts with a single `Cue("go_lower")` and no `SetStarted`.
- AC-5: "go lower" repeats. Enter `down` at t=1.0 (go_lower). Keep θ=130, not parallel, with frames every 0.1 s. Expect `go_lower` exactly at t=2.5 and t=4.0, and no other cues up to t=4.4.
- AC-6: Reaching parallel stops "go lower". After the `stand_up` cue, no `go_lower` is emitted for the rest of that rep, even if the user stays deep for 5 s.
- AC-7: Half rep. Enter `down` (go_lower), go to θ=120 not parallel, then θ=165, before 1.5 s pass. There is no `stand_up` and no `RepCompleted`, `reps` is unchanged, and `phase == "top"`. The next descent emits `go_lower` with no `SetStarted`.
- AC-8: The set ends. After a rep completes at t=2.0, feeding standing poses until t=6.99 emits nothing. At t=7.0 it emits `[SetEnded(7.0, 1)]`, the phase becomes `idle`, and `reps` is still 1. The next descent emits `SetStarted` + `go_lower`, and `reps` becomes 0.
- AC-9: The idle timeout also fires on skipped frames. After a rep at t=2.0, feeding `None` at t=7.0 emits `[SetEnded(7.0, 1)]`.
- AC-10: Chest up. In `down`, with frames every 0.05 s, φ=50 starting at t=1.0. There is no `chest_up` at t=1.15, and `chest_up` at t=1.20.
- AC-11: Chest up cooldown. With φ=50 held, after `chest_up` at t=1.2 the next one comes at t=4.2, not before.
- AC-12: Chest up only during reps. φ=60 while in `idle` or `top` (with θ ≥ 150) never emits `chest_up`.
- AC-13: Hips rising first.
  - In `down`, a frame with θ=80, φ=30 and parallel → `stand_up`, phase `up`, θ_min=80, φ_at_min=30.
  - Then θ=90 with φ=41 → `Cue("hips_rising")`.
  - Variant: φ=40 at θ=90 → no `hips_rising`.
  - Variant: θ=121 with φ=50 (past the halfway point of 120) → no `hips_rising`.
  - Variant: θ=84 with φ=50 (not yet 5° above θ_min) → no `hips_rising`.
- AC-13b: The hips-rising boundaries are inclusive or exclusive exactly as in F2. Each case starts with a fresh rep whose bottom (parallel) frame sets θ_min and φ_at_min:
  - θ_min=80, then θ=85.0 (exactly θ_min + 5) with φ − φ_at_min = 15 → `hips_rising`.
  - φ − φ_at_min exactly 10.0 (e.g. φ_at_min=35, φ=45, at θ=90 after θ_min=80) → no `hips_rising`. The same with φ=45.1 → `hips_rising`.
  - θ_min=90, then θ=125.0 (exactly the halfway point (90+160)/2) with φ − φ_at_min = 15 → `hips_rising`. The same with θ=125.1 → no `hips_rising`.
  - Test poses must produce these angles exactly (the tester may choose different exact values with the same relationships, e.g. another φ pair 10 apart). A boundary test that's off by floating-point error doesn't count.
- AC-14: `hips_rising` fires at most once per rep, even if the condition stays true on later frames. It can fire again in the next rep.
- AC-15: Priority. On the frame parallel is reached, if `chest_up` is also due, the call emits exactly one cue, `chest_up`, and the phase becomes `up`. No `stand_up` is emitted later in that rep.
- AC-16: Priority with go_lower. A repeat `go_lower` is due at t=2.5 and `chest_up` is also due then. Only `chest_up` is emitted at 2.5, the go-lower timer resets, and the next `go_lower` comes at t=4.0.
- AC-17: Side selection.
  - Both sides usable, left mean confidence 0.9 (standing geometry) and right mean confidence 0.6 (θ=140 geometry) → the left is used, so no descent.
  - Swap the confidences → the right is used, so `SetStarted` + `go_lower`.
- AC-18: Event order. Every returned list follows the order `SetStarted`, `Cue`, `RepCompleted`, `SetEnded`, and holds at most one `Cue`.
- AC-19: `Cue(t, k).text == CUE_TEXT[k]` for all four kinds, and `CUE_TEXT` equals the exact dict in the contract.
- AC-20: Determinism. Feeding the same sequence to two new coaches gives equal event lists.
- AC-21: `python -m fitness_coach.squat_demo --help` exits with code 0, and stdout contains `--speak` and `--source`.
- AC-22 (fixture, skip if missing): running `PoseDetector` + `SquatCoach` over `tests/fixtures/squat_side.mov` (with `t = frame_index / fps`) completes without error and emits at least one `SetStarted`.

### Invalid input / error behavior
- AC-23: `update("pose", 0.0)` → `TypeError`, and `update(Pose_obj, "1")` → `TypeError`. `update(None, True)` → `TypeError`.
- AC-24: `update(None, float("nan"))` → `ValueError`, and `update(None, float("inf"))` → `ValueError`.
- AC-25: After `update(p, 2.0)`, `update(p, 1.999)` → `ValueError`. Afterwards `phase` and `reps` are unchanged, and `update(p, 2.0)` still works.
- AC-26: `SquatCoach(SquatConfig(descent_knee_angle=160, lockout_knee_angle=160))` → `ValueError`. So does `descent_knee_angle=0`, and so does `lockout_knee_angle=180.1`.
- AC-27: `SquatCoach(SquatConfig(go_lower_repeat_s=0))` → `ValueError`. So does `lean_limit_deg=90`, so does `lean_limit_deg=0`, so does `parallel_knee_angle=0`, so does `parallel_knee_angle=150` (not below `descent_knee_angle`), and so does `hips_rise_deg=0`. `parallel_knee_angle=149.9` is accepted.
- AC-28: `knee_angle((500,700),(500,700),(500,900))` → `ValueError`, and `torso_angle((1,1),(1,1))` → `ValueError`.
- AC-29: `python -m fitness_coach.squat_demo --source /nonexistent.mov` exits with code 1, and stderr contains `cannot open`.

### Edge cases (boundaries on both sides)
- AC-30: The descent threshold.
  - From `top`: θ=150.0 → no descent; θ=149.9 → descent (`go_lower`).
  - From `idle`: θ=150.0 → no `SetStarted`; θ=149.9 → `SetStarted`.
- AC-31: The lockout threshold. In `up`: θ=159.9 → no `RepCompleted`; θ=160.0 → `RepCompleted`.
- AC-32: The parallel boundary. In `down`: θ=90.1 → not parallel (no `stand_up`); θ=90.0 → `stand_up`.
  - With `parallel_knee_angle=100`: θ=100.0 → `stand_up`; θ=100.1 → no `stand_up`.
- AC-33: The lean boundary. φ=45.0 held for 1 s in `down` → no `chest_up`; φ=45.1 held → `chest_up`.
- AC-34: The go-lower timer boundary. Last `go_lower` at t=1.0: a frame at t=2.49 → none; a frame at t=2.50 → `go_lower`.
- AC-35: Skipped frames don't fire timers. In `down` with `go_lower` at t=1.0, frames at t=2.6 and t=2.65 have the knee not visible on both sides, so nothing happens. The next valid frame at t=2.7 emits `go_lower`.
- AC-36: Skipped frames don't break a lean run. φ=50 at t=1.0, then a skipped frame at 1.1, then φ=50 at 1.2 → `chest_up` at 1.2.
- AC-37: A lean run resets. φ=50 at t=1.0 and 1.1, φ=40 at 1.15, φ=50 at 1.2 and 1.35 → no `chest_up`. Then φ=50 at 1.4 → `chest_up`.
- AC-38: Equal timestamps are allowed. Two calls with the same `t` raise no error.
- AC-39: Starting mid-squat. The first-ever frame is already parallel with θ=90. It emits `SetStarted` + `go_lower` (T1). The next frame (still parallel) emits `stand_up`.
- AC-40: Only `None` poses forever from a new coach → always `[]`, and the phase stays `idle`.
- AC-41: Events are frozen. Assigning to `Cue.kind` or `RepCompleted.rep` raises `dataclasses.FrozenInstanceError`.

## Out of scope
- A proper speech queue (priorities over time, interruption, overlap control beyond `--speak`'s drop-if-busy). This is the next spec.
- Keypoint smoothing (hysteresis and lean-hold handle jitter in v1).
- Heels lifting, tempo cues, knee caving, stance width, spine rounding, and front-view checks.
- Exercises other than squats, and choosing a workout mode.
- The end-of-set LLM summary (although `RepCompleted` metrics and `SetEnded` are meant to feed it later).
- Exact rep counts on the real clip (AC-22 is only a smoke test until the clip is trimmed).

## Closure notes (2026-12-13)
- Verified: tests/test_squat.py all pass (full suite 373 passed; the only failure is the closed pose spec's AC-5). Mutation: M1–M5 killed; survivors are equivalent or immaterial (parallel epsilon variants).
- Real clip `squat_side.MOV`: 4 squats → 4 `stand_up` + 4 `RepCompleted` (min knee angles 81.6, 84.5, 82.0, 85.1).
- Open: the implementation compares parallel as `θ <= parallel_knee_angle + 1e-9` (not stated in the spec; harmless, matches the time tolerance).
- Known issue handed to the speech spec: with `--speak`, `stand_up` fires ~0.4–0.5 s after `go_lower`, while `say "go lower"` is still playing, so it is dropped on every rep.
