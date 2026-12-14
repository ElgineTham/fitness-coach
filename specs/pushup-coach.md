# Spec: Push-up Coach, spoken rep numbers, shared coach interface

**Status: DONE: VERIFIED by test-reviewer (round 3), closed 2026-12-13 (orchestrator-approved under user's delegated authority)**

_Revision 2 (2026-12-13): the hip check (H1) now uses the **shoulder–hip–ankle** line instead of shoulder–hip–knee. Re-measuring showed the knee line is far noisier on real footage (10th–90th percentile −106° to +23°, against −22° to +30° for the ankle). The ankle is required only for the hip check, not for rep counting._

## Goal
Add a guided, live push-up coach that works like the squat coach. It says "lower" (repeated every 1.5 s) until the elbows reach 90°, then "up". It counts reps and cues "hips up" / "hips down" when the body line sags or pikes. Both coaches also **speak the rep number** ("one", "two", …) when a rep is counted, so a partial rep is noticeable because no number follows. To prepare for an exercise-picker UI, every coach gets a common interface and a registry, one shared demo runner drives any coach, and speech takes each coach's own phrases and keeps recordings in a permanent cache.

Thresholds were calibrated on the user's floor-level side-view clip (see "Calibration notes").

## Interface Contract

### Environment
- Same project, `.venv/` and package as `specs/squat-coach.md` and `specs/speech.md`.
- Test command: `.venv/bin/python -m pytest tests/`.

### File layout
- Developer-owned: `src/` and `pyproject.toml`.
  - New: `src/fitness_coach/events.py`, `coach.py`, `pushup.py`, `runner.py`, `pushup_demo.py`.
  - Modified: `squat.py`, `speech.py`, `squat_demo.py`.
- Tester-owned: `tests/`.
  - New: `tests/test_pushup.py`, `tests/test_coach.py`.
  - `tests/test_squat.py` is updated **only** where this spec changes squat behaviour (rep-number cues, below).
  - `tests/test_speech.py` and `tests/test_pose_detection.py` must pass unchanged.
- Fixture (user-owned, gitignored): `tests/fixtures/pushup_side.mov`. It is a floor-level side view, portrait 1080×1920, 30 fps, with the user's 5–6 fast reps in the first ~8 s (several with arms not fully straight at the top), then a hold at the top.

### Module `fitness_coach.events` (shared events and cue vocabulary)
- `Cue(t: float, kind: str)`, `SetStarted(t: float)` and `SetEnded(t: float, reps: int)` move here, unchanged, as frozen dataclasses.
- `fitness_coach.squat` re-exports them: `fitness_coach.squat.Cue is fitness_coach.events.Cue`, and the same for `SetStarted` and `SetEnded`.
- `MAX_SPOKEN_REP = 30`.
- `REP_CUE_TEXT: dict[str, str]` maps `"rep_1"` … `"rep_30"` to English number words: lowercase, hyphenated from 21 to 29.
  - Exactly: one, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve, thirteen, fourteen, fifteen, sixteen, seventeen, eighteen, nineteen, twenty, twenty-one, twenty-two, twenty-three, twenty-four, twenty-five, twenty-six, twenty-seven, twenty-eight, twenty-nine, thirty.
- `ALL_CUE_TEXT: dict[str, str]` is the union of every coach's cue text. It is exactly:
  - `{"go_lower": "lower", "stand_up": "up", "chest_up": "chest up", "hips_rising": "chest first", "push_up": "up", "hips_up": "hips up", "hips_down": "hips down"}`
  - plus all of `REP_CUE_TEXT`.
- `Cue.text == ALL_CUE_TEXT[kind]`.
- Invariant: a kind used by several coaches has the same text in each.

### Rep-number cue (both coaches)
- When a coach emits a rep-completed event with `rep = n`, and `n <= MAX_SPOKEN_REP`, the **same `update` call** also emits `Cue(t, f"rep_{n}")`.
  - The list order stays `SetStarted`, `Cue`, rep-completed event, `SetEnded`.
  - For `n > 30`, no rep cue is emitted. The rep still counts.
- This can't conflict with "one cue per call". Rep completion moves the phase to `top`, where no form check runs, and no other transition happens on the same call.
- Rep cues have priority **5** (highest) in each coach's `cue_priority`.

### Module `fitness_coach.coach` (common interface and registry)
- `Coach` is a runtime-checkable `typing.Protocol` with these members:
  - `name: str`
  - `cue_text: Mapping[str, str]`
  - `cue_priority: Mapping[str, int]` (same keys as `cue_text`)
  - `phase: str`
  - `reps: int`
  - `update(pose: Pose | None, t: float) -> list`
- `COACHES: dict[str, Callable[[], Coach]]` is exactly `{"squat": SquatCoach, "pushup": PushupCoach}`.

### Changes to `fitness_coach.squat` (squat spec Revision 4)
- `squat.CUE_TEXT` is **unchanged** (the 4 form and guide cues).
- `SquatCoach` gets three class attributes:
  - `name = "squat"`
  - `cue_text = {**CUE_TEXT, **REP_CUE_TEXT}`
  - `cue_priority = {"hips_rising": 4, "chest_up": 3, "stand_up": 2, "go_lower": 1}` plus `rep_1..rep_30` at priority 5.
- T7 now also emits the rep-number cue (above). Nothing else in squat behaviour changes, and squat has **no** smoothing.

### Module `fitness_coach.pushup`
Import: `from fitness_coach.pushup import PushupCoach, PushupConfig, PushupRepCompleted, PUSHUP_CUE_TEXT, PUSHUP_PRIORITY, elbow_angle, hip_deviation`

**Constants**
- `PUSHUP_CUE_TEXT` is exactly `{"go_lower": "lower", "push_up": "up", "hips_up": "hips up", "hips_down": "hips down"}`.
- `PUSHUP_PRIORITY` is exactly `{"hips_up": 3, "hips_down": 3, "push_up": 2, "go_lower": 1}`.
- `PushupCoach`:
  - `name == "pushup"`
  - `cue_text == {**PUSHUP_CUE_TEXT, **REP_CUE_TEXT}`
  - `cue_priority == {**PUSHUP_PRIORITY, **{rep kinds: 5}}`

**Geometry** (pixels; y grows downward; degrees)
- `elbow_angle(shoulder, elbow, wrist) -> float`
  - Returns the angle at `elbow`, in `[0, 180]`. This is the same formula as `squat.knee_angle`.
  - A zero-length vector → `ValueError`.
  - Examples: `(500,500),(500,700),(500,900)` → 180.0; `(350,700),(500,700),(500,900)` → 90.0.
- `hip_deviation(shoulder, hip, ankle) -> float`
  - The magnitude is `180 − angle_at_hip(shoulder, hip, ankle)`.
  - The sign:
    - let `s = ((hip − shoulder)·(ankle − shoulder)) / |ankle − shoulder|²` and `P = shoulder + s·(ankle − shoulder)`;
    - the result is **positive (sag)** if `hip.y > P.y`, **negative (pike)** if `hip.y < P.y`, and `0.0` if they are equal.
  - Any two points equal → `ValueError`.
  - Examples:
    - `(100,500),(300,500),(500,500)` → `0.0`;
    - `(100,500),(300,520),(500,500)` → `+11.4212` (±0.001);
    - `(100,500),(300,480),(500,500)` → `−11.4212` (±0.001).

**Per-frame inputs**
- **Side selection:**
  - A side is usable if its `shoulder`, `elbow`, `wrist`, `hip` and `knee` are all `visible`.
  - If both sides are usable, use the one with the higher mean confidence over those 5. A tie goes to the left.
  - If no side is usable, or `pose is None`, the frame is **skipped**.
- **Plank gate:** a usable frame is **skipped** if `squat.torso_angle(shoulder, hip) < plank_min_deg`.
- **Ankle (hip check only):** δ is **available** on a non-skipped frame only if the selected side's `ankle` is `visible` and `hip_deviation(shoulder, hip, ankle)` doesn't raise.
  - If δ is unavailable, the frame still counts for everything else (θ, transitions, timers).
  - For H1 it is treated like a skipped frame: it neither extends nor resets a hip run.
  - It adds nothing to the δ window.
- **Degenerate geometry:** if `elbow_angle` or `torso_angle` would raise on the selected side, the frame is skipped.
- **Smoothing (de-glitching):**
  - For each non-skipped frame, compute raw `θ_raw = elbow_angle(...)`, and `δ_raw = hip_deviation(...)` when δ is available.
  - The values used by **all** rules and metrics are medians over separate windows:
    - θ: the last `smoothing_frames` non-skipped frames;
    - δ: the last `smoothing_frames` frames on which δ was available.

    Each window includes the current frame when it applies, and uses fewer frames if fewer exist so far.
  - The median is `statistics.median`: for an even count, it is the mean of the two middle values.
  - Skipped frames don't enter the window. The window is never cleared.
  - With `smoothing_frames=1`, the used values equal the raw values.

**`PushupConfig`** (frozen dataclass, keyword-only)

| Field | Default | Meaning |
|---|---|---|
| `bottom_elbow_angle` | `90.0` | θ `<=` this is full depth |
| `descent_elbow_angle` | `105.0` | θ `<` this starts a descent |
| `lockout_elbow_angle` | `120.0` | θ `>=` this is the top (lockout) |
| `plank_min_deg` | `50.0` | `torso_angle >=` this counts as a plank |
| `smoothing_frames` | `3` | Median window size (frames) |
| `go_lower_repeat_s` | `1.5` | Repeat "lower" this often until depth |
| `hip_limit_deg` | `15.0` | `abs(δ) >` this counts as a hip fault |
| `hip_hold_s` | `0.2` | A hip fault must persist this long |
| `hip_cooldown_s` | `3.0` | Minimum time between any two hip cues |
| `idle_timeout_s` | `5.0` | Time at the top with no descent before the set ends |

`PushupCoach(config)` raises:
- `ValueError` if:
  - `not (0 < bottom < descent < lockout <= 180)` for the three elbow angles;
  - `not (0 < plank_min_deg < 90)`;
  - `not (0 < hip_limit_deg < 90)`;
  - any `_s` field is `<= 0` or not finite;
  - `smoothing_frames` is outside `[1, 9]`.
- `TypeError` if `smoothing_frames` is not an `int`, or is a `bool`.

**`PushupRepCompleted(t, rep, min_elbow_angle, max_abs_hip_deviation, duration_s)`** (frozen dataclass)
- Its fields mean the same as the squat's `RepCompleted`, computed from the **smoothed** values over the rep's non-skipped frames.
- `max_abs_hip_deviation` uses only frames where δ was available, and is `0.0` if there were none.

**`PushupCoach(config: PushupConfig | None = None)`**
- It has the same properties and `update` signature as `SquatCoach`.
- Input errors, "a call that raises changes no state", skipped-frame rules, one transition per call, one cue per call, event order and the `1e-9` time tolerance are **identical to `specs/squat-coach.md`**, with these substitutions:

| Squat spec | Push-up |
|---|---|
| θ = knee angle | θ = smoothed elbow angle |
| `parallel` (θ ≤ `parallel_knee_angle`) | `deep`: θ ≤ `bottom_elbow_angle` |
| `descent_knee_angle`, `lockout_knee_angle` | `descent_elbow_angle`, `lockout_elbow_angle` |
| Cue `stand_up` (T4) | Cue `push_up` |
| `RepCompleted` (T7) | `PushupRepCompleted`, plus the rep-number cue |
| Form checks F1 (`chest_up`) and F2 (`hips_rising`) | **Replaced by H1.** There is no `chest_up` or `hips_rising`. |
| Priority `hips_rising > chest_up > stand_up > go_lower` | rep cues (5) > `hips_up` = `hips_down` (3) > `push_up` (2) > `go_lower` (1) |

  Transitions T1–T7 otherwise apply exactly as written in the squat spec. That includes the half-rep rule T6, the idle timeout T3 checked on every call including skipped frames, and the "lower" repeat T5.

- **H1, hip form check** (only in phases `down` and `up`; δ is the smoothed hip deviation; frames where δ is unavailable count as skipped for H1):
  - A **sag run** starts at the first non-skipped frame with `δ > hip_limit_deg`. A **pike run** starts at the first non-skipped frame with `δ < −hip_limit_deg`.
  - A run resets on any non-skipped frame where its condition is false, and when the phase leaves `down`/`up`. Skipped frames neither extend nor reset a run.
  - `hips_up` is due when `t − sag_run_start >= hip_hold_s`. `hips_down` is due when `t − pike_run_start >= hip_hold_s`.
  - In both cases this applies only if no hip cue has been emitted yet, or `t − last_hip_cue >= hip_cooldown_s`, where `last_hip_cue` is the last emitted `hips_up` **or** `hips_down`.

### Module `fitness_coach.speech` (backward-compatible extension)
- `SpeechPolicy(durations, stale_after_s=0.3, priority: Mapping[str, int] | None = None)`:
  - `None` means `PRIORITY`, giving today's behaviour.
  - `durations` must have exactly the keys of the priority in use, otherwise `ValueError`.
  - `offer` rejects a `cue.kind` not in it with `ValueError`.
  - A priority value that is not an `int`, or is a `bool`, → `TypeError`.
  - Equal priority → `SKIP_BUSY`.
- `Speaker(rate_wpm=220, cache_dir=None, stale_after_s=0.3, backend=None, phrases: Mapping[str, str] | None = None, priority: Mapping[str, int] | None = None)`:
  - `None` means `PHRASES` / `PRIORITY`.
  - `phrases` and `priority` must have identical key sets, otherwise `ValueError`.
  - `durations` has exactly the keys of `phrases`.
  - **With an explicit `cache_dir`:** behaviour is unchanged. Each phrase is recorded fresh to `<cache_dir>/<kind>.wav`, overwriting.
  - **With `cache_dir=None` (changed): a permanent cache.**
    - The root is the environment variable `FITNESS_COACH_CACHE` if set, otherwise `~/.cache/fitness-coach`.
    - Each phrase lives at `<root>/speech/r<rate_wpm>/<sha1(phrase utf-8) hex>.wav`.
    - If that file exists and `soundfile` can read it, it is **reused, without running `say`**. Otherwise it is recorded there with the same `say` command.
    - The directories are created as needed.
    - Phrases are shared across kinds and coaches: `"up"` is recorded once even though `stand_up` and `push_up` both use it.
- `offer`/`handle` accept `fitness_coach.events.Cue`.

### Module `fitness_coach.runner` (shared demo runner)
`run(coach_factory: Callable[[], Coach], argv: list[str] | None = None, prog: str | None = None) -> int`
- Behaviour is exactly today's `squat_demo`, generalised:
  - the same options: `--source` (default 1), `--device`, `--min-confidence`, `--speak`, `--rate`;
  - the same timestamps, window contents (phase, reps and last cue text), event lines (`"{t:.2f} {EventClass} k=v ..."`), Speech lines and exit codes (`cannot open` → exit 1, before any recording).
- With `--speak`, it builds `Speaker(rate_wpm=..., phrases=coach.cue_text, priority=coach.cue_priority)`, using the permanent cache.
- `fitness_coach.squat_demo.main(argv)` is `run(SquatCoach, argv, prog=...)`. `fitness_coach.pushup_demo.main(argv)` is `run(PushupCoach, argv, prog=...)`.

## Acceptance Criteria
Push-up test poses are built by hand. Unless stated otherwise:
- only the left side is visible, at confidence 0.9 (right side confidence 0.1, not visible);
- the body is horizontal (`torso_angle` = 90);
- δ = 0;
- **`smoothing_frames=1`**.

"Top" means θ=170. Pose coordinates must produce the stated angles exactly under several angle formulas, the same practice as the squat tests.

### Correct behavior
- AC-1: `elbow_angle` and `hip_deviation` return the contract examples.
- AC-2: One good rep. Top at t=0.0; θ=100 at 0.5; θ=85 at 1.0; θ=110 at 1.3; θ=125 at 1.6. Events, in order:
  - `[SetStarted(0.5), Cue(0.5,"go_lower")]`;
  - `[Cue(1.0,"push_up")]`;
  - `[]`;
  - `[Cue(1.6,"rep_1"), PushupRepCompleted(t=1.6, rep=1, min_elbow_angle=85, max_abs_hip_deviation=0, duration_s=1.1)]`.

  After that, `reps == 1` and `phase == "top"`.
- AC-3: Three good reps → `rep` 1, 2, 3, each with its `Cue("rep_n")` in the same call. Each rep after the first starts with exactly one `go_lower` and no `SetStarted`.
- AC-4: "lower" repeats. In `down` from t=1.0, θ=100 held with frames every 0.1 s → `go_lower` exactly at t=2.5 and 4.0, and no other cue up to t=4.4.
- AC-5: Half rep. Down to θ=100, then θ=125, with no `push_up` → no `PushupRepCompleted`, no rep cue, `reps` unchanged, and `phase == "top"`.
- AC-6: Set end. After a rep at t=2.0, poses at the top or `None` until 6.99 → nothing. At t=7.0 → `[SetEnded(7.0, 1)]`.
- AC-7: Hips up (sag). In `down`, frames every 0.05 s, δ=+20 from t=1.0 → no cue at 1.15, `Cue("hips_up")` at 1.20.
- AC-8: Hips down (pike). The same as AC-7 with δ=−20 → `Cue("hips_down")` at 1.20.
- AC-9: Shared hip cooldown. After `hips_up` at 1.2, δ=−20 from 1.25 gives no `hips_down` before 4.2, and `hips_down` at 4.2.
- AC-10: Hip cues only during reps. δ=+30 in `idle` or `top` never emits a hip cue.
- AC-11: Priority. On the frame depth is reached, if `hips_up` is also due → only `hips_up`, and no `push_up` is emitted later in that rep. When a repeat `go_lower` and `hips_down` are both due → only `hips_down`, and the go-lower timer resets.
- AC-12: The plank gate. A pose with `torso_angle`=30 and θ=60 from `idle` → `[]`, and the phase stays `idle`. Inside a rep, such frames are skipped: no cue, and no timer fires.
- AC-13: Side selection. Left mean confidence 0.9 (top geometry) and right 0.6 (θ=100) → left used, no descent. Swap them → right used, so `SetStarted` + `go_lower`.
- AC-14: Smoothing (with `smoothing_frames=3`).
  - In `up` after depth, the θ sequence 100, 100, 170 (spike), 100 → no `PushupRepCompleted` (medians 100, 100, 100, 100).
  - The same sequence with `smoothing_frames=1` → `PushupRepCompleted` on the 170 frame.
  - Sustained θ=125 for 2 frames after 100, 100 → the rep completes on the second 125 frame (median of 100, 125, 125 is 125).
- AC-15: Smoothing details. The first frame ever uses its raw value (window of 1). Two frames (100, 120) give a median of 110.0. Skipped frames don't enter the window.
- AC-16: Rep cues for squats.
  - In the squat AC-3 sequence (see `specs/squat-coach.md`), the t=2.0 call now returns `[Cue(2.0,"rep_1"), RepCompleted(...)]`.
  - Three squat reps give `rep_1`, `rep_2`, `rep_3`.
  - All other squat behaviour is unchanged.
- AC-17: Rep 31. After 30 reps in one set (either coach), rep 31 emits its rep-completed event with **no** rep cue, and `reps == 31`.
- AC-18: Constants. `REP_CUE_TEXT` (30 entries, exact words), `ALL_CUE_TEXT`, `PUSHUP_CUE_TEXT`, `PUSHUP_PRIORITY` and `COACHES` equal the contract. `Cue(0,"rep_21").text == "twenty-one"`, `Cue(0,"hips_up").text == "hips up"` and `Cue(0,"push_up").text == "up"`.
- AC-19: The interface. `isinstance(SquatCoach(), Coach)` and `isinstance(PushupCoach(), Coach)` are both True.
  - For each coach: `cue_text` and `cue_priority` have the same keys, every rep kind has priority 5, and every `Cue` emitted in that coach's AC sequences has a `kind` in its `cue_text`.
  - For each shared kind, its text equals the text in `ALL_CUE_TEXT`.
  - `fitness_coach.squat.Cue is fitness_coach.events.Cue`, and the same for `SetStarted` and `SetEnded`.
- AC-20: Speech with coach phrases.
  - `Speaker(phrases=PushupCoach.cue_text, priority=PushupCoach.cue_priority, backend=fake, cache_dir=tmp)` records exactly 34 WAVs named `<kind>.wav`.
  - `push_up` while `go_lower` plays → `INTERRUPT`.
  - `hips_down` while `hips_up` plays → `SKIP_BUSY`.
  - `rep_3` while `hips_up` plays → `INTERRUPT`.
- AC-21: The permanent cache, with `FITNESS_COACH_CACHE` set to a temp dir.
  - The first `Speaker(phrases=..., priority=..., backend=fake)` creates `<tmp>/speech/r220/<sha1>.wav` for each **distinct** phrase. `"up"` appears once.
  - A second construction with `PATH` set so `say` can't be found succeeds, because everything is reused, and returns the same `durations`.
  - A file containing garbage at a cached path is re-recorded.
- AC-22: `SpeechPolicy(durations)` and `Speaker(...)` without `phrases`/`priority` behave exactly as before. `tests/test_speech.py` passes unchanged.
- AC-23: `python -m fitness_coach.pushup_demo --help` exits with code 0, and stdout contains `--source`, `--speak` and `--rate`. `python -m fitness_coach.squat_demo --help` still does the same.
- AC-24 (fixture; skip if missing): `PoseDetector` + `PushupCoach()` (defaults) over `tests/fixtures/pushup_side.mov` (`t = frame_index / fps`):
  - completes without error;
  - emits exactly one `SetStarted`;
  - emits between **4 and 7** `PushupRepCompleted`, each with `min_elbow_angle <= 90`;
  - each is accompanied by its `rep_n` cue.

### Invalid input / errors
- AC-25: `PushupCoach.update` input errors match the squat's: a non-Pose → `TypeError`; NaN, inf or decreasing `t` → `ValueError`; `bool` `t` → `TypeError`. State is unchanged afterwards.
- AC-26: `PushupCoach(PushupConfig(...))` raises `ValueError` for each of:
  - `bottom_elbow_angle=105`;
  - `descent_elbow_angle=120`;
  - `lockout_elbow_angle=180.1`;
  - `bottom_elbow_angle=0`;
  - `plank_min_deg=0` and `90`;
  - `hip_limit_deg=0`;
  - `hip_hold_s=0`;
  - `go_lower_repeat_s=nan`;
  - `smoothing_frames=0` and `10`.

  `smoothing_frames=2.0` and `True` → `TypeError`.
- AC-27: `elbow_angle`/`hip_deviation` with coincident points → `ValueError`.
- AC-28: `Speaker(phrases=PUSHUP_CUE_TEXT)` (priority left default, so the keys differ) → `ValueError`. `SpeechPolicy(squat_durations, priority=PUSHUP_PRIORITY)` → `ValueError`. A priority value of `True` → `TypeError`.
- AC-29: `python -m fitness_coach.pushup_demo --source /nonexistent.mov` → exit code 1, and stderr contains `cannot open`.

### Edge cases (both sides of every limit)
- AC-30: Depth. In `down`: θ=90.1 → no `push_up`; θ=90.0 → `push_up`.
- AC-31: Lockout. In `up`: θ=119.9 → no rep; θ=120.0 → rep.
- AC-32: Descent. From `top`: θ=105.0 → no descent; θ=104.9 → `go_lower`. The same from `idle` (with `SetStarted`).
- AC-33: The plank gate. θ=100 from `idle`: `torso_angle`=50.0 → `SetStarted` (accepted); 49.9 → `[]`.
- AC-34: The hip limit. δ=+15.0 held 1 s in `down` → no `hips_up`; +15.1 → `hips_up`. The same with −15.0 / −15.1 for `hips_down`.
- AC-35: Hip runs reset. +20 at t=1.0 and 1.1, 0 at 1.15, +20 at 1.2 and 1.35 → no cue. Then +20 at 1.4 → `hips_up`. Switching sides (+20 to −20) restarts the timing.
- AC-36: Skipped frames don't break a hip run. +20 at 1.0, a skipped frame (wrist not visible) at 1.1, +20 at 1.2 → `hips_up` at 1.2.
- AC-37: Degenerate geometry. Coincident shoulder/elbow/wrist (or shoulder = hip) on the selected side → the frame is skipped, and nothing raises. Hip = ankle → δ unavailable only; the frame still drives θ.
- AC-40: The ankle is optional.
  - With the ankle not visible on every frame, a full rep still counts normally (rep cue and `PushupRepCompleted` with `max_abs_hip_deviation == 0.0`), and no hip cue is ever emitted.
  - In a hip run (δ=+20 at t=1.0), an ankle-invisible frame at 1.1 doesn't reset it, and δ=+20 at 1.2 → `hips_up`.
- AC-41: δ uses the ankle, not the knee. A pose whose shoulder–hip–ankle line is straight but whose knee is 100 px off the line → δ = 0, and no hip cue.
- AC-38: Rep cue boundaries. Rep 30 → `Cue("rep_30")` ("thirty"). Rep 31 → none.
- AC-39: Events are frozen. Assigning to `PushupRepCompleted.rep` → `FrozenInstanceError`.

## Calibration notes (from `pushup_side.mov`, for reference)
- **Detection:** a person was found in 352/352 frames. Left shoulder, elbow, wrist, hip and knee were visible in 100% of frames; the left ankle in 89%, with glitches near the bed legs.
- **Body line (Revision 2):**
  - Shoulder–hip–knee: median −8°, 10th–90th percentile −106° to +23°, and 80/352 frames beyond ±40°. The knee point is close to the hip and badly placed.
  - Shoulder–hip–ankle: median +9°, −22° to +30°, and 26/312 frames beyond ±40°.
  - Hence H1 uses the ankle line, with the ankle optional for rep counting.
- **Elbow:** rep bottoms were 65–89°. The tops were bent: 147° and 135° early, 114–126° later. Straight arms (the hold at the end) measure 150–156°. The user chose lockout ≥ 120°.
- **Glitches:** single-frame elbow jumps to 167–177° faked reps. Unsmoothed, the clip gives 7–9 reps. With a median of 3, it gives 5, against the user's 5–6.
- **Body angle** was 64–92° during reps, so the plank gate is 50°.
- **Hip deviation (ankle line):** clean reps had a median of 2–9°, later reps up to 17–25° (sag), and the hold at the end 23–33°.

## Out of scope
- The exercise-picker UI itself (this spec provides `COACHES` and `runner.run` for it).
- Smoothing for squats.
- Knee push-ups, elbow flare, head position, hand placement and tempo.
- Spoken rep numbers above 30.
- Clearing or managing the cache.
- A per-set LLM summary.

## Closure notes (2026-12-13)
- Verified over 3 review rounds. Round 1: three surviving mutants (lockout `>=`, window cleared at SetStarted, H1 on raw δ). Round 2: shared θ/δ window and a weak geometry-table check. All fixed. Final: M12 killed; table perturbation 48/49 caught (the miss is equivalent: a collinear 180° entry).
- Full suite at round 2: 638 passed, 1 skipped (`empty_room.mov` missing), 1 known failure (pose AC-5). Runtime about 95 s, down from 175 s.
- Real clip `pushup_side.MOV`: 5 reps (`rep_1`..`rep_5`), no hip cues (the knee-line false "hips down" is gone). `squat_side.MOV` still gives 4 reps with `rep_1`..`rep_4`.
- Open (harmless): depth compares with a `+1e-9` tolerance (as squat does). The plank's provisional hip limit is tracked in `specs/situp-plank.md`.
