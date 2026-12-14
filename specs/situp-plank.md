# Spec: Sit-up Coach and Plank Coach

**Status: DONE: VERIFIED by test-reviewer (round 2), closed 2026-12-13 (orchestrator-approved under user's delegated authority)**

_Revision 2 (2026-12-13): PL-4 fixed. It contradicted P2, because a 25 s frame gap ends the hold first, so it now uses `end_grace_s=30`. Plank clarifications added (C1–C4)._

## Goal
Add two more exercises on the shared coach interface from `specs/pushup-coach.md`:
- **Sit-ups:** a guided rep coach. It says "up" (repeated every 1.5 s) until the user sits up far enough, then says the rep number.
- **Plank:** a timed-hold coach. It says "go" when a forearm plank is held, announces the time every 10 s ("ten seconds", … "one minute", …), cues "hips up" / "hips down" when the ankle is visible, and records each hold's duration.

Both are added to the `COACHES` registry and get thin demos on the shared runner. Thresholds were calibrated on the user's clips (see "Calibration notes").

## Interface Contract

### Environment and layout
- Same project, `.venv/` and conventions as `specs/pushup-coach.md`.
- Test command: `.venv/bin/python -m pytest tests/`.
- Developer-owned: `src/`.
  - New: `src/fitness_coach/situp.py`, `plank.py`, `situp_demo.py`, `plank_demo.py`.
  - Modified: `events.py` and `coach.py` (registry and cue vocabulary only).
- Tester-owned: `tests/`.
  - New: `tests/test_situp.py`, `tests/test_plank.py`.
  - Existing tests that assert the **exact** `COACHES` or `ALL_CUE_TEXT` dicts are updated to the new exact values below. Nothing else in existing tests changes.
- Fixtures (user-owned, gitignored), both floor-level side views, portrait 1080×1920:
  - `tests/fixtures/situp_side.mov`: about 28.5 fps, 289 decoded frames, 4 bent-knee sit-ups (the first shallower).
  - `tests/fixtures/plank_side.mov`: about 28 fps, 110 decoded frames, a single forearm plank held for the whole clip (about 4 s).

### Shared changes (these supersede the exact values in `specs/pushup-coach.md`)
- `COACHES` is exactly `{"squat": SquatCoach, "pushup": PushupCoach, "situp": SitupCoach, "plank": PlankCoach}`.
- `HOLD_CUE_TEXT` (in `fitness_coach.events`) is exactly this mapping, built from 10 to 300 in steps of 10:

  ```
  hold_10 "ten seconds"         hold_20 "twenty seconds"      hold_30 "thirty seconds"
  hold_40 "forty seconds"       hold_50 "fifty seconds"       hold_60 "one minute"
  hold_70 "one minute ten"      hold_80 "one minute twenty"   hold_90 "one minute thirty"
  hold_100 "one minute forty"   hold_110 "one minute fifty"   hold_120 "two minutes"
  hold_130 "two minutes ten"    hold_140 "two minutes twenty" hold_150 "two minutes thirty"
  hold_160 "two minutes forty"  hold_170 "two minutes fifty"  hold_180 "three minutes"
  hold_190 "three minutes ten"  hold_200 "three minutes twenty" hold_210 "three minutes thirty"
  hold_220 "three minutes forty" hold_230 "three minutes fifty" hold_240 "four minutes"
  hold_250 "four minutes ten"   hold_260 "four minutes twenty" hold_270 "four minutes thirty"
  hold_280 "four minutes forty" hold_290 "four minutes fifty" hold_300 "five minutes"
  ```
- `MAX_ANNOUNCED_HOLD_S = 300`.
- `ALL_CUE_TEXT` is the pushup spec's dict, plus `"sit_up": "up"`, `"hold_start": "go"` and all of `HOLD_CUE_TEXT`. The `hips_up` / `hips_down` texts are shared with push-ups and unchanged.
- The same-text invariant for shared kinds still holds.

### Module `fitness_coach.situp`
Import: `from fitness_coach.situp import SitupCoach, SitupConfig, SitupRepCompleted, SITUP_CUE_TEXT, SITUP_PRIORITY, hip_angle`

**Constants**
- `SITUP_CUE_TEXT == {"sit_up": "up"}` and `SITUP_PRIORITY == {"sit_up": 1}`.
- `SitupCoach`:
  - `name == "situp"`
  - `cue_text == {**SITUP_CUE_TEXT, **REP_CUE_TEXT}`
  - `cue_priority == {**SITUP_PRIORITY, rep kinds: 5}`

**Geometry**
- `hip_angle(shoulder, hip, knee) -> float`
  - Returns the angle at `hip`, in `[0, 180]`. This is the same formula as `squat.knee_angle`.
  - A zero-length vector → `ValueError`.
  - Examples: `(500,300),(500,500),(500,700)` → 180.0; `(300,500),(500,500),(500,700)` → 90.0.

**Per-frame inputs**
- **Side selection:** a side is usable if its `shoulder`, `hip`, `knee` and `ankle` are all visible. Use the higher mean confidence of those 4; a tie goes to the left. If no side is usable, or `pose is None`, the frame is **skipped**.
- **Knee gate (bent knees):** the frame is skipped if `squat.knee_angle(hip, knee, ankle) > knee_max_deg`. This rejects standing and straight-leg poses.
- Any geometry error on the selected side → skipped.
- **Smoothing:** `h` = the median (`statistics.median`) of raw `hip_angle` over the last `smoothing_frames` non-skipped frames. The window is never cleared.

**`SitupConfig`** (frozen dataclass, keyword-only)

| Field | Default | Meaning |
|---|---|---|
| `top_hip_angle` | `70.0` | `h <=` this means sat up (rep achieved) |
| `rise_hip_angle` | `100.0` | `h <` this starts a rise |
| `rest_hip_angle` | `115.0` | `h >=` this means lying back (rest) |
| `knee_max_deg` | `130.0` | The knee angle must be `<=` this |
| `smoothing_frames` | `3` | Median window size, an int in [1, 9] |
| `go_up_repeat_s` | `1.5` | Repeat "up" this often until the top |
| `idle_timeout_s` | `5.0` | Time at rest with no rise before the set ends |

`SitupCoach(config)` raises:
- `ValueError` if:
  - `not (0 < top < rise < rest <= 180)`;
  - `not (0 < knee_max_deg <= 180)`;
  - any `_s` field is `<= 0` or not finite;
  - `smoothing_frames` is outside [1, 9].
- `TypeError` if `smoothing_frames` is not an int, or is a bool.

**Events:** `SetStarted`, `Cue`, `SetEnded` (shared), and `SitupRepCompleted(t, rep, min_hip_angle, duration_s)` (frozen).
- `min_hip_angle` is the minimum smoothed `h` from the rise start to the counting frame, inclusive.
- `duration_s` is `t − rise_start`.

**`SitupCoach(config=None)`**
- Phases: `"idle"`, `"rest"`, `"rising"`, `"up"`.
- Properties: `phase`, `reps`.
- `update(pose, t) -> list`. Input errors, "a call that raises changes no state", skipped-frame rules, at most one transition per call, at most one `Cue` per call, event order (`SetStarted`, `Cue`, rep event, `SetEnded`) and the `1e-9` time tolerance are all as in `specs/squat-coach.md`.
- Transitions, on non-skipped frames unless stated:
  - **S1, `idle`:** if `h < rise_hip_angle` → emit `SetStarted(t)` and `Cue(t,"sit_up")`. Reps become 0, the phase becomes `rising`, and `rise_start = timer = t`.
  - **S2, `rest`:** if `t − rest_since >= idle_timeout_s` → emit `SetEnded(t, reps)` and the phase becomes `idle`. This is checked on **every** call, including skipped frames, and before S3.
  - **S3, `rest`:** if `h < rise_hip_angle` → emit `Cue(t,"sit_up")`. The phase becomes `rising`, and `rise_start = timer = t`.
  - **S4, `rising`:** if `h <= top_hip_angle` → `reps += 1`. Emit `Cue(t, f"rep_{reps}")` (only if reps ≤ 30) and then `SitupRepCompleted`. The phase becomes `up`.
  - **S5, `rising`:** if `h >= rest_hip_angle` → a half rep. No event. The phase becomes `rest`, and `rest_since = t`.
  - **S6, `rising`:** if neither S4 nor S5 applies, and `t − timer >= go_up_repeat_s` → emit `Cue(t,"sit_up")` and set `timer = t`.
  - **S7, `up`:** if `h >= rest_hip_angle` → the phase becomes `rest`, `rest_since = t`. No event.
- There is no timeout in `rising` or `up`.

### Module `fitness_coach.plank`
Import: `from fitness_coach.plank import PlankCoach, PlankConfig, PlankHoldStarted, PlankHoldEnded, PLANK_CUE_TEXT, PLANK_PRIORITY, upper_arm_from_vertical, forearm_from_horizontal`

**Constants**
- `PLANK_CUE_TEXT == {"hold_start": "go", "hips_up": "hips up", "hips_down": "hips down", **HOLD_CUE_TEXT}`.
- `PLANK_PRIORITY`:
  - every `hold_N` kind: 5
  - `hips_up` and `hips_down`: 3
  - `hold_start`: 2
- `PlankCoach`: `name == "plank"`, `cue_text == PLANK_CUE_TEXT`, `cue_priority == PLANK_PRIORITY`. There are no rep-number cues.

**Geometry** (pixels; y grows downward; degrees)
- `upper_arm_from_vertical(shoulder, elbow) = degrees(atan2(|shoulder.x − elbow.x|, |shoulder.y − elbow.y|))`, in `[0, 90]`.
- `forearm_from_horizontal(elbow, wrist) = degrees(atan2(|wrist.y − elbow.y|, |wrist.x − elbow.x|))`, in `[0, 90]`.
- Coincident points → `ValueError`.
- Examples:
  - `upper_arm_from_vertical((500,400),(500,600))` → 0.0, and `((500,400),(700,600))` → 45.0;
  - `forearm_from_horizontal((500,600),(800,600))` → 0.0, and `((500,600),(500,900))` → 90.0.

**Per-frame inputs**
- **Side selection:** a side is usable if its `shoulder`, `elbow` and `wrist` are visible. Use the higher mean confidence of those 3; a tie goes to the left. If no side is usable, or `pose is None`, the frame is **skipped**. A geometry error → skipped.
- **In plank:** all three of these hold:
  - `upper_arm_from_vertical ≤ upper_arm_max_deg`
  - `forearm_from_horizontal ≤ forearm_max_deg`
  - `shoulder.y < elbow.y`
- **Hip deviation δ** (only while `holding`): it is available on a non-skipped frame if the **same side's** `hip` and `ankle` are visible, `squat.torso_angle(shoulder, hip) >= 50.0`, and `pushup.hip_deviation(shoulder, hip, ankle)` doesn't raise.
  - δ is smoothed as the median over the last `smoothing_frames` δ-available frames.
  - On frames where δ is unavailable, the hip check acts as if the frame were skipped.

**`PlankConfig`** (frozen dataclass, keyword-only)

| Field | Default | Meaning |
|---|---|---|
| `upper_arm_max_deg` | `30.0` | Maximum upper-arm angle from vertical |
| `forearm_max_deg` | `30.0` | Maximum forearm angle from horizontal |
| `start_hold_s` | `0.5` | Continuous in-plank time before a hold starts |
| `end_grace_s` | `1.0` | Time since the last in-plank frame before a hold ends |
| `hip_limit_deg` | `25.0` | Provisional; `abs(δ) >` this counts as a hip fault |
| `hip_hold_s` | `0.5` | A hip fault must persist this long |
| `hip_cooldown_s` | `5.0` | Minimum time between any two hip cues |
| `smoothing_frames` | `3` | δ median window, an int in [1, 9] |

Validation:
- `ValueError` if either angle is not in `(0, 90)`, `hip_limit_deg` is not in `(0, 90)`, any `_s` field is `<= 0` or not finite, or `smoothing_frames` is outside [1, 9].
- `TypeError` if `smoothing_frames` is not an int, or is a bool.

**Events** (frozen dataclasses)
- `PlankHoldStarted(t, started_at)`: `started_at` is the start of the in-plank run.
- `PlankHoldEnded(t, duration_s)`: `duration_s = last_in_plank_t − started_at`.

**`PlankCoach(config=None)`**
- Phases: `"idle"` and `"holding"`.
- Properties:
  - `phase`;
  - `reps`: the number of completed holds;
  - `hold_seconds: float`: `t − started_at` as of the last `update` while holding, otherwise `0.0`.
- `update(pose, t)` has the same input errors, no-state-change-on-raise, `1e-9` tolerance and one-cue-per-call rules as the other coaches. Event order is `PlankHoldStarted`, `Cue`, `PlankHoldEnded`.
- **P1, start** (`idle`):
  - An **in-plank run** starts at the first non-skipped in-plank frame. It resets on a non-skipped frame that is not in plank. Skipped frames neither extend nor reset it.
  - When `t − run_start >= start_hold_s` → emit `PlankHoldStarted(t, run_start)` and `Cue(t,"hold_start")`. The phase becomes `holding`, `started_at = run_start` and `last_in = t`. No announcement mark is passed yet.
- **P2, end** (`holding`; checked on **every** call, including skipped frames, before anything else):
  - If `t − last_in >= end_grace_s` → emit `PlankHoldEnded(t, last_in − started_at)`. `reps += 1`, the phase becomes `idle`, and the run and the hip state reset.
- **P3, in-plank bookkeeping** (`holding`): on a non-skipped in-plank frame, `last_in = t`.
- **P4, time announcements** (`holding`, if P2 did not fire):
  - Let `e = t − started_at`, and let `k` be the largest multiple of 10 with `k <= e + 1e-9` and `10 <= k <= 300`.
  - If `k` exists and is greater than the last announced mark, then `Cue(t, f"hold_{k}")` is due, and every lower mark counts as announced.
- **P5, hip check** (`holding`, with δ as above):
  - Sag and pike runs and the shared cooldown work exactly as push-up H1, using `hip_limit_deg`, `hip_hold_s` and `hip_cooldown_s`.
  - Cues: `hips_up` (sag) and `hips_down` (pike).
- **Clarifications:**
  - **C1.** On a call where P2 ends a hold, an in-plank frame starts a new in-plank run at that `t`. A new hold can't start on the same call.
  - **C2.** On the call where P1 starts a hold, P4 and P5 don't run. Only `PlankHoldStarted` and `hold_start` are emitted.
  - **C3.** P5 runs on any non-skipped frame while `holding` where δ is available, including out-of-plank frames inside the grace period.
  - **C4.** Announcement marks reset when a hold ends, so the next hold announces from `hold_10` again.
  - **C5.** When a hold ends, the sag and pike runs and the δ median window are cleared. The next hold starts with an empty δ window.
- **One cue per call**, by priority: `hold_N` > `hips_*` > `hold_start`. A dropped `hold_N` is still marked as announced. A dropped hip cue may fire on a later frame. `hold_start` is never in competition, because P1 fires only from `idle`.

### Demos
- `fitness_coach.situp_demo.main(argv) = runner.run(SitupCoach, argv, prog=...)`
- `fitness_coach.plank_demo.main(argv) = runner.run(PlankCoach, argv, prog=...)`
- Both work with `python -m`, have the same options and error behaviour as the other demos, and pass `--speak` phrases from `coach.cue_text` and `coach.cue_priority`.

## Acceptance Criteria
Hand-built poses, with only the left side visible at confidence 0.9 unless stated otherwise.
- **Sit-up poses:** default knee angle 90. h is set by the shoulder position. `smoothing_frames=1` unless the test is about smoothing.
- **Plank poses:** "in plank" means upper arm 0°, forearm 0° and shoulder above elbow. "Out" means upper arm 0° and forearm 90° (hands hanging, as when standing). Hip and ankle are not visible unless the test is about hips.

### Sit-up: correct behavior
- SU-1: `hip_angle` returns the contract examples (180.0, 90.0).
- SU-2: One good sit-up. h=140 at t=0.0; h=95 at 0.5; h=65 at 1.0; h=120 at 1.6. Events:
  - `[]`;
  - `[SetStarted(0.5), Cue(0.5,"sit_up")]`;
  - `[Cue(1.0,"rep_1"), SitupRepCompleted(1.0, 1, 65, 0.5)]`;
  - `[]`.

  After that, the phase is `rest` and `reps == 1`.
- SU-3: Three sit-ups → `rep_1`, `rep_2` and `rep_3` cues with their rep events. Each later rise emits one `sit_up` and no `SetStarted`.
- SU-4: The "up" repeat. Rising from t=1.0 with h=90 held, frames every 0.1 s → `sit_up` at exactly 2.5 and 4.0, and nothing else up to 4.4.
- SU-5: Half rep. Rise to h=80, then back to h=120 → no rep, phase `rest`, `reps` unchanged.
- SU-6: Set end. At rest from t=2.0, nothing until 6.99. At 7.0 → `[SetEnded(7.0, reps)]`. This also fires on a `None` pose at 7.0.
- SU-7: No timeout while sitting up. In `up` for 20 s → no events.
- SU-8: Knee gate. Knee angle 131 (straight-ish legs) with h=60 from `idle` → `[]`, and the phase stays `idle`.
- SU-9: Smoothing (`smoothing_frames=3`). In `rising`, h = 95, 95, 60 (spike), 95 → no rep. With `smoothing_frames=1` the same sequence counts on the 60 frame.
- SU-10: Side selection by mean confidence, and a tie goes to the left. This mirrors push-up AC-13.
- SU-11 (fixture; skip if missing): `PoseDetector` + `SitupCoach()` over `situp_side.mov` (`t = frame_index / fps`):
  - exactly one `SetStarted`;
  - **3 to 5** `SitupRepCompleted`, each with `min_hip_angle <= 70` and its `rep_n` cue in the same call;
  - no `SetEnded`.

### Sit-up: errors and edges
- SU-12: Input errors as in squat AC-23 to AC-25, including no state change.
- SU-13: Config `ValueError` for each of:
  - `top_hip_angle=100` (not < rise);
  - `rise_hip_angle=115` (not < rest);
  - `rest_hip_angle=180.1`;
  - `top_hip_angle=0`;
  - `knee_max_deg=0`;
  - `go_up_repeat_s=0`;
  - `smoothing_frames=0` and `10`.

  `smoothing_frames=True` → `TypeError`.
- SU-14: Boundaries.
  - Top: h=70.0 → rep; h=70.1 → none.
  - Rise from `rest`: h=100.0 → no rise; h=99.9 → `sit_up`.
  - Rest from `rising`: h=114.9 → still rising; h=115.0 → `rest`.
  - Knee gate: 130.0 → accepted; 130.1 → skipped.
- SU-15: Rep 31 has no rep cue.

### Plank: correct behavior
- PL-1: The geometry examples.
- PL-2: Start. In-plank frames every 0.1 s from t=0.0 → nothing at 0.4. At 0.5 → `[PlankHoldStarted(0.5, 0.0), Cue(0.5,"hold_start")]`, and the phase is `holding`.
- PL-3: Time announcements. A hold started from 0.0, then in-plank frames every 0.5 s → `Cue("hold_10")` at t=10.0 (not at 9.5) and `Cue("hold_20")` at t=20.0. `hold_seconds` reflects the elapsed time.
- PL-4: A skipped mark. With `PlankConfig(end_grace_s=30.0)`, a hold from 0.0 (started at 0.5), then the next in-plank frame at t=25.0 → only `Cue("hold_20")`, and `hold_10` is never emitted later. (With the default 1 s grace, a 24.5 s gap ends the hold under P2 instead.)
- PL-5: End with grace. Last in-plank frame at 30.0, then out-of-plank frames → nothing at 30.9. At 31.0 → `[PlankHoldEnded(31.0, 30.0)]`, then `reps == 1` and the phase is `idle`.
- PL-6: End via skipped frames. Holding, last in-plank at 5.0, then `None` poses → `PlankHoldEnded` at 6.0.
- PL-7: Grace bridges glitches. Holding, with out-of-plank frames for 0.9 s and then in-plank again → no end, and the hold continues.
- PL-8: Start-run reset. In-plank at 0.0 and 0.3, out at 0.4, in-plank from 0.5 → the hold starts at 1.0 with `started_at` 0.5.
- PL-9: Not a plank. Push-up-like arms (forearm 90° from horizontal) and arms hanging → never start a hold. A shoulder below the elbow (inverted) → not in plank.
- PL-10: Hips. While holding, with the hip and ankle visible, torso 90° and frames every 0.1 s:
  - δ=+30 from 2.0 → `hips_up` at 2.5 (not 2.4);
  - δ=−30 → `hips_down`;
  - δ=+25.0 held → no cue; +25.1 → cue;
  - the shared 5 s cooldown applies.
- PL-11: Hip unavailable. With the ankle not visible, or torso < 50, no hip cue is ever emitted, and the hold timing is unaffected.
- PL-12: Priority. On a frame where `hold_10` and `hips_up` are both due → only `hold_10`; `hips_up` fires on the next frame if it's still due.
- PL-13 (fixtures; skip if missing):
  - `plank_side.mov` → exactly one `PlankHoldStarted`, with `started_at <= 1.0`, and **no** `PlankHoldEnded` before the clip ends.
  - `pushup_side.mov` and `situp_side.mov` through `PlankCoach` → **no** `PlankHoldStarted`.
- PL-14: `PLANK_CUE_TEXT`, `PLANK_PRIORITY`, `HOLD_CUE_TEXT` (exactly 30 entries, the exact texts above), `ALL_CUE_TEXT` and `COACHES` equal the contract. `Cue(0,"hold_70").text == "one minute ten"`.

### Plank: errors and edges
- PL-15: Input errors as for the other coaches, including no state change.
- PL-16: Config errors.
  - `ValueError` for: `upper_arm_max_deg=0` and `90`; `forearm_max_deg=90`; `start_hold_s=0`; `end_grace_s=nan`; `hip_limit_deg=90`; `smoothing_frames=0`.
  - `TypeError` for `smoothing_frames=2.0`.
- PL-17: Boundaries.
  - Upper arm 30.0 → in plank; 30.1 → not.
  - Forearm 30.0 → in plank; 30.1 → not.
  - Start: in-plank for 0.49 s → no start; 0.5 s → start.
  - Grace: 0.99 s → still holding; 1.0 s → end.
  - Announcement: e=9.99 → none; e=10.0 → `hold_10`.
  - After e ≥ 300 → `hold_300` once, and nothing after it.

### Shared
- SH-1: `isinstance(SitupCoach(), Coach)` and `isinstance(PlankCoach(), Coach)` are both True. Their `cue_text` and `cue_priority` keys match, every emitted `Cue` kind is in that coach's `cue_text`, and the shared-text invariant holds across all four coaches.
- SH-2: `python -m fitness_coach.situp_demo --help` and `plank_demo --help` exit with code 0 and list `--source`, `--speak` and `--rate`. A bad source → exit code 1 and `cannot open`.
- SH-3: All earlier tests still pass. The only exception is exact-dict assertions for `COACHES` and `ALL_CUE_TEXT`, which are updated to this spec.

## Calibration notes
- **Sit-up clip.** The right side was chosen (shoulder 0.99, hip/knee 1.0, ankle 0.99 visibility).
  - Hip angle: 125–148° lying, 28–64° sitting up. The first rep was shallow (about 64°).
  - Knee angle: 52–114° throughout (bent-knee sit-ups).
  - Simulated with these defaults plus a median of 3 → 4 reps, at about 0.6, 2.0, 4.8 and 8.9 s.
  - A top of 65° would drop the shallow first rep (3 reps); 70° keeps it.
- **Plank clip.** Forearm plank, 4.4 s. The chair occludes the arms and the feet are under the bed.
  - Visibility: hip 62%, knee 35%, ankle 17%. The torso angle flips to about 10° on frames where the hips are mis-detected near the arms, so **torso and legs can't be used to detect the plank.**
  - The arm signature is reliable: upper arm median 10° from vertical, forearm 3° from horizontal, true on 95% of plank frames, against 1% of push-up and 1% of sit-up frames.
  - Simulated → hold starts at 0.53 s and never ends during the clip. Push-up and sit-up clips → no hold.
- **Plank hip cue is provisional.** There were only 19 frames with the ankle visible, with δ = 16–26°. Floor-level perspective seems to bias δ positive (the push-up clip median was +9°), so the limit is 25°, not 15°. Re-check with a longer, unobstructed plank clip.
- **Known limitation:** a forearm plank on the knees, or child's pose with forearms down, would also count as "in plank", because knees aren't reliably visible.

## Out of scope
- Sit-up form cues (feet lifting, pulling on the neck, momentum).
- Straight-arm (high) plank and side plank.
- Plank time announcements beyond 5 minutes.
- The exercise-picker UI and the visual redesign (the next spec).

## Closure notes (2026-12-13)
- Round 1: no implementation bugs; gaps in C1, C2, the exact hip limit and the torso 50 boundary, plus C5 (added). Round 2: all re-run mutants killed (M9, M9b, M13, M14, M20, M21, M22).
- Suite (round 1, excluding UI tests): 929 passed, 1 skipped (`empty_room.mov`), 1 known failure (pose AC-5). `tests/test_plank.py`: 181 passed.
- Real clips: sit-up gives 4 reps at 0.63, 2.04, 4.81 and 8.85 s (min hip 65.1, 64.0, 64.3, 66.8). Plank gives a hold starting at 0.53 s that never ends. Push-up and sit-up clips through `PlankCoach` give no hold.
- Open: the plank hip limit of 25° is provisional (only 19 ankle-visible frames); re-check with a longer, unobstructed plank clip. Knee-down planks are also counted (known limitation).
