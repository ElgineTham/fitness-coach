# Spec: Speech for Live Cues

**Status: DONE: extension (coach phrases/priority, permanent cache) VERIFIED via `specs/pushup-coach.md` review, 2026-12-13**

## Goal
Speak squat cues promptly and completely during a rep. The fixed phrases are recorded once at startup at a faster speaking rate and played from memory, so no program is started per cue. A pure, testable policy decides for each cue whether to play it, interrupt the current phrase for it, or skip it because it's lower priority or stale. This replaces the squat demo's drop-if-busy `--speak`.

## Interface Contract

### Environment
- Same project, `.venv/` and package as `specs/squat-coach.md`. macOS only (needs `say`).
- New runtime dependencies: `sounddevice` and `soundfile`, added to `pyproject.toml` and installed in `.venv/`.
- Test command: `.venv/bin/python -m pytest tests/`. Existing tests must keep passing.

### File layout
- Developer-owned: `src/` (new `src/fitness_coach/speech.py`; modify `src/fitness_coach/squat_demo.py`) and `pyproject.toml`. Don't change the public behaviour of `fitness_coach.pose` or `fitness_coach.squat`.
- Tester-owned: `tests/` (new `tests/test_speech.py`).

### Module `fitness_coach.speech`
Import: `from fitness_coach.speech import PHRASES, PRIORITY, Decision, SpeechPolicy, Speaker`
(`Cue` comes from `fitness_coach.squat`.)

#### Constants
- `PHRASES: dict[str, str]` is exactly `{"go_lower": "lower", "stand_up": "up", "chest_up": "chest up", "hips_rising": "chest first"}`.
  - These are the spoken phrases. `PHRASES` must equal `fitness_coach.squat.CUE_TEXT` (squat spec Revision 3), so the on-screen `Cue.text` always matches what is spoken.
- `PRIORITY: dict[str, int]` is exactly `{"hips_rising": 4, "chest_up": 3, "stand_up": 2, "go_lower": 1}`. A higher number means more important.

#### `Decision` (`str`-valued `enum.Enum`)
- `PLAY = "play"`: nothing was playing, so the cue starts.
- `INTERRUPT = "interrupt"`: a lower-priority phrase was playing. It is stopped and the cue starts.
- `SKIP_BUSY = "skip_busy"`: an equal- or higher-priority phrase is playing, so the cue is discarded (never queued).
- `SKIP_STALE = "skip_stale"`: the cue is too old, so it's discarded.

#### `SpeechPolicy` (pure logic, no audio, no I/O)
Constructor: `SpeechPolicy(durations: Mapping[str, float], stale_after_s: float = 0.3)`
- `durations` gives the playback length in seconds for every cue kind.
- Errors → `ValueError` if:
  - a key of `PRIORITY` is missing from `durations`;
  - `durations` has an extra key;
  - any duration is not finite or is `<= 0`;
  - `stale_after_s` is not finite or is `<= 0`.
- The policy copies `durations`, so later changes to the caller's mapping have no effect.

Method: `offer(cue: Cue, now: float) -> Decision`
- `now` is the current time, in seconds on the same clock as `cue.t`.
- Errors (raised before any state change):
  - `cue` is not a `fitness_coach.squat.Cue` → `TypeError`.
  - `cue.kind` is not in `PRIORITY` → `ValueError`.
  - `now` is not an `int`/`float`, or is a `bool` → `TypeError`.
  - `now` is NaN or infinite → `ValueError`.
  - `now` is less than the previous `offer` call's `now` → `ValueError`. An equal `now` is allowed.
  - `cue.t > now + 1e-9` (a cue from the future) → `ValueError`.
- Rules, applied in this order:
  1. **Stale:** if `now - cue.t > stale_after_s + 1e-9`, return `SKIP_STALE`. State is unchanged.
  2. **Idle:** if nothing is playing at `now`, return `PLAY`. The current phrase becomes `cue.kind`, from `now` to `now + durations[cue.kind]`.
  3. **Busy, higher priority:** if `PRIORITY[cue.kind] > PRIORITY[current kind]`, return `INTERRUPT`. The current phrase becomes `cue.kind`, from `now` to `now + durations[cue.kind]`.
  4. **Busy, otherwise:** return `SKIP_BUSY`. State is unchanged.
- "Playing at `now`" means a current phrase exists and `now < current_end - 1e-9`. At exactly `current_end`, nothing is playing.

Method: `current(now: float) -> str | None`
- Returns the kind playing at `now`, or `None`.
- It doesn't advance the policy's clock and doesn't validate `now` against previous calls.
- `NaN`/`inf` → `ValueError`.

Method: `reset() -> None`
- Forgets the current phrase and the last `now`.

Deterministic, with no side effects outside the object.

#### `Speaker` (records phrases, plays audio)
Constructor: `Speaker(rate_wpm: int = 220, cache_dir: str | os.PathLike | None = None, stale_after_s: float = 0.3, backend: object | None = None)`
- **Recording:** for each kind in `PHRASES`, runs
  `say -r <rate_wpm> --data-format=LEI16@22050 -o <cache_dir>/<kind>.wav "<phrase>"`
  and loads the file with `soundfile`.
  - If `cache_dir` is `None`, a new temporary directory is used.
  - Existing files are overwritten.
- `durations` (read-only `dict[str, float]` property) holds each recording's length, `frames / samplerate`.
- An internal `SpeechPolicy(durations, stale_after_s)` is created.
- **Backend:** any object with `play(samples, samplerate: int) -> None` (non-blocking) and `stop() -> None`.
  - If `None`, the default backend uses `sounddevice.play(samples, samplerate)` and `sounddevice.stop()`.
- Errors:
  - `rate_wpm` is a `bool` or not an `int` → `TypeError`.
  - `rate_wpm` is outside `[100, 400]` → `ValueError`.
  - `backend` is given but lacks callable `play` and `stop` → `TypeError`.
  - The `say` executable isn't found, or recording fails (non-zero exit) → `RuntimeError`.
  - `stale_after_s` invalid → `ValueError`, as in `SpeechPolicy`.
- **Side effects:** writes the 4 WAV files to `cache_dir` and runs `say` 4 times (takes a few seconds). Nothing is played during construction.

Method: `handle(cue: Cue, now: float) -> Decision`
- Calls the policy's `offer(cue, now)`, with the same errors.
- Then, depending on the decision:
  - `PLAY` → `backend.play(<samples for cue.kind>, <samplerate>)` exactly once.
  - `INTERRUPT` → `backend.stop()`, then `backend.play(...)`, in that order, once each.
  - `SKIP_BUSY` / `SKIP_STALE` → no backend calls.
- Returns the decision.

Method: `close() -> None`
- Calls `backend.stop()` once. It's safe to call more than once.

### Changes to `fitness_coach.squat_demo`
- `--speak` now uses `Speaker` instead of the old drop-if-busy `say` subprocess. The old helper is removed.
- New option `--rate WPM` (int, default `220`). It is passed to `Speaker`.
- Each emitted `Cue` is passed to `speaker.handle(cue, now)`:
  - camera source: `now` is `time.monotonic()` read when handling;
  - file source: `now` is the frame's video timestamp `t`.
- With `--speak`, each speech decision is also printed to stdout as `"{now:.2f} Speech kind={kind} decision={decision.value}"`.
- `speaker.close()` is called on exit.
- `--help` lists `--speak` and `--rate`. The existing `--help` and bad-source behaviour is unchanged; a bad source exits 1 with `cannot open`, before any recording.

## Acceptance Criteria
Unless stated otherwise, policy tests use `D = {"go_lower": 0.5, "stand_up": 0.4, "chest_up": 0.6, "hips_rising": 0.6}` with the default `stale_after_s=0.3`. `Cue` objects are built directly: `Cue(t=..., kind=...)`.

### Correct behavior
- AC-1: `PHRASES` and `PRIORITY` equal the exact dicts in the contract, and `PHRASES == fitness_coach.squat.CUE_TEXT`. The values of `Decision` are `"play"`, `"interrupt"`, `"skip_busy"` and `"skip_stale"`.
- AC-2: A new policy: `offer(Cue(0.0,"go_lower"), 0.0)` → `PLAY`. `current(0.2) == "go_lower"`.
- AC-3: The real clip's timing. `go_lower` is played at t=9.25. `offer(Cue(9.71,"stand_up"), 9.71)` → `INTERRUPT`, and `current(9.8) == "stand_up"`.
- AC-4: The priority matrix. For every ordered pair (A playing, B offered 0.1 s later, fresh):
  - `INTERRUPT` if `PRIORITY[B] > PRIORITY[A]`, otherwise `SKIP_BUSY`. That covers all 16 pairs, including same-kind.
  - After `SKIP_BUSY`, `current` is still A.
- AC-5: Playback ends. `go_lower` plays at 0.0 (ending at 0.5). `go_lower` offered at 0.5 → `PLAY`; at 0.4999 instead → `SKIP_BUSY`.
- AC-6: An interrupt restarts the clock. `go_lower` at 0.0, `stand_up` at 0.3 (`INTERRUPT`, ends at 0.7). `current(0.69) == "stand_up"` and `current(0.7) is None`.
- AC-7: A skip doesn't extend playback. `chest_up` at 0.0 (ends at 0.6). `go_lower` at 0.3 → `SKIP_BUSY`. `current(0.6) is None`.
- AC-8: `reset()` clears the state. After `reset()`, any fresh cue → `PLAY`, and an earlier `now` than before is accepted.
- AC-9: `Speaker` with a fake backend (recording calls) and `cache_dir=tmp_path`:
  - `tmp_path/<kind>.wav` exists for all 4 kinds;
  - `durations` has exactly the 4 keys, each with `0.1 < d < 1.0`;
  - each equals `frames/samplerate` of its file (within 1e-6).
- AC-10: `Speaker.handle`:
  - `PLAY` → exactly one `play` call, with the samples for that kind (equal to reading the kind's WAV) and samplerate 22050;
  - `INTERRUPT` → calls `stop` then `play`, in that order;
  - `SKIP_BUSY` and `SKIP_STALE` → no calls.
- AC-11: A faster rate gives shorter audio. For the same phrase, `Speaker(rate_wpm=300).durations["stand_up"] < Speaker(rate_wpm=150).durations["stand_up"]`, and the same holds for `chest_up`.
- AC-12: `Speaker.close()` calls `backend.stop()`. Calling it twice raises nothing.
- AC-13: `python -m fitness_coach.squat_demo --help` exits with code 0, and stdout contains `--speak` and `--rate`.
- AC-14: Determinism. The same offer sequence on two new policies gives the same decisions.

### Invalid input / errors
- AC-15: `SpeechPolicy` → `ValueError` when:
  - `durations` is missing `"chest_up"`, or has an extra key `"jump"`;
  - a duration is `0`, `-0.1` or `float("nan")`;
  - `stale_after_s` is `0` or `float("inf")`.
- AC-16: `offer` → `TypeError` when `cue` is `"go_lower"`, or `now` is `"1.0"` or `True`.
- AC-17: `offer` → `ValueError` when:
  - `Cue(0.0,"jump")` is offered;
  - `now` is NaN;
  - `now` is less than the previous `now`;
  - `cue.t` is `now + 0.01`.

  After each, the state is unchanged: `current` is the same as before, and the next valid offer behaves as if the bad call never happened.
- AC-18: `Speaker` with `rate_wpm` of `99` or `401` → `ValueError`; `"220"` or `True` → `TypeError`. An object without `stop` as the backend → `TypeError`.
- AC-19: `Speaker` with `PATH` set so that `say` can't be found → `RuntimeError`.
- AC-20: `python -m fitness_coach.squat_demo --speak --source /nonexistent.mov` exits with code 1, and stderr contains `cannot open`.

### Edge cases
- AC-21: The stale boundary. Cue at t=1.0: `now=1.3` → `PLAY`; `now=1.3001` → `SKIP_STALE`. With `stale_after_s=0.5`, `now=1.5` → `PLAY`.
- AC-22: Stale is checked first. A higher-priority cue that is stale → `SKIP_STALE`, and the current phrase keeps playing.
- AC-23: An equal `now` is allowed. Two offers at the same `now`: `go_lower` → `PLAY`, then `stand_up` → `INTERRUPT`.
- AC-24: A cue slightly in the future, with `cue.t = now + 1e-10`, is accepted.
- AC-25: `rate_wpm` of `100` and `400` (the inclusive limits) are accepted.
- AC-26: The `durations` mapping is copied. Changing the caller's dict after construction doesn't affect decisions.

## Out of scope
- Choosing voices, volume or ducking, and non-macOS platforms.
- Queuing cues for later, and any speech for events other than `Cue` (e.g. rep counts or set summaries).
- Checking the actual audio delay automatically. The user checks this by ear in the demo.
- The end-of-set LLM summary.

## Closure notes (2026-12-13)
- Verified: tests/test_speech.py (71 tests) pass; full suite 444 passed, 3 skipped, 1 known failure (closed pose spec AC-5). Mutation: 8/8 killed (plus one equivalent variant).
- Recorded durations at 220 wpm: lower 0.47 s, up 0.37 s, chest up 0.62 s, chest first 0.82 s.
- Real clip: every `stand_up` is now heard (2 played after "lower" finished, 2 interrupted it); previously dropped on every rep.
- `PHRASES` is built from `fitness_coach.squat.CUE_TEXT` (squat spec Revision 3), so screen text and speech match.
- Open: whether a `SKIP_STALE` offer advances the policy's "previous now" (the implementation advances it; untested). The demo's `--rate` passthrough and the Speech line format are checked only by hand. Terminal event lines print the cue kind, not the phrase. Audio onset latency is judged by ear only.
