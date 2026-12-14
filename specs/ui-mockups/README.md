# fitness-coach UI mockups

Rendered by `mockup.py` (Pillow + OpenCV only; run with the project venv). Reference window: **1080x1920 portrait**
(landscape start screen: 1920x1080). All sizes below are for a 1080-wide window; scale linearly with width.
Drawing approach for the app: build an RGBA overlay with Pillow at 2x supersampling (the `Pen` class: every primitive
is drawn to a small temp layer and alpha-composited, so translucent shapes blend correctly), downsample, then blend
onto the dimmed camera frame and hand to `cv2.imshow`. Pre-render static pieces (tiles, arrows) once; only the
numbers, gauge marker and ring arc change per frame.

Files: start_screen.png, start_screen_landscape.png, squat_lower.png, squat_up.png, squat_rep_counted.png,
pushup_form_warning.png, situp_up.png, plank_holding.png, set_summary.png (+ bonus set_summary_plank.png).
Mock values: the skeleton is the real pose from poses.json; gauge numbers are illustrative (the pose frame is
~109 deg knee, so squat_up shows a made-up 84 deg while the skeleton stays the same frame).

## Design principles

1. **Legible at 3 m.** At 3 m a 1080-px-wide window on a laptop/monitor is roughly 30 cm wide on screen, so ~1 px = 0.3 mm
   and a character needs about 12 mm (about 40 px) to read comfortably. Minimum text heights (cap height, 1080-wide window):
   primary instruction (LOWER/UP/HIPS UP) >= 150 px font (~110 cap); rep number ~ 300 px font (about 230 cap);
   timer 190 px; secondary labels (gauge value, hint, toasts) >= 44 px; tertiary (header, footer, gauge captions)
   >= 30-40 px and never carrying anything the user must act on. Bold/Heavy weights only; no thin fonts.
2. **One primary instruction at a time.** Only the banner is full-width and saturated. Rep counter is the second
   loudest element, everything else is dark/translucent. A warning replaces the guidance banner (it does not stack),
   and guidance drops to a small, 50%-opacity chip ("keep lowering").
3. **Consistent colour semantics.** Blue (0,122,230) / cyan (90,200,255) = guidance, what to do next and live marker.
   Green (48,209,88) = success / target reached / form OK. Orange (255,149,0) = form warning. White/grey = neutral info.
   Text on blue is white; text on green and orange is near-black (white on orange/green fails contrast).
4. **High contrast over video.** Camera frame dimmed to 50%; every text element sits on a panel with 75-98% opacity
   (dark panel or solid colour). Skeleton highlight has a black 24-px under-stroke beneath the coloured 14-px stroke.
5. **Minimal clutter.** Only the joints the coach actually measures (squat: shoulder-hip-knee-ankle; push-up/plank:
   shoulder-hip-ankle; sit-up: shoulder-hip-knee) are bright; the remaining keypoints are 4-px, 35% white.
6. **Placement avoids the body.** The side-on camera puts the body in the lower-middle of the frame (y ~ 0.45-0.95 H),
   so UI lives in a top band (y < 0.26 H) plus a left column (x < 0.2 W) down to y 0.9 H. Push-up/plank bodies occupy
   only y 0.55-0.70 H so the top band and the whole area below are free. A mirrored layout (right column) could be
   chosen if the person faces left - make the column side configurable.
7. **Colour-blind safe: shape + colour.** Direction = arrow shape (down/up/curl), warning = triangle with "!",
   success = check mark (and a green outline around the gauge), target = white line with number. Orange vs green
   (hard for deuteranopes) are additionally separated by icon and by luminance of the label, and blue/orange is the
   main guidance/warning pair.
8. **Voice remains the main channel.** The screen confirms what was spoken (same words: LOWER, UP, HIPS UP, REP 4) so the
   two never disagree.

## Component list (fractions of window W x H; portrait reference 1080x1920)

| Component | Position / size (x0,y0 -> x1,y1) as fraction of W,H | Pixels @1080x1920 | Notes |
|---|---|---|---|
| Header strip | 0,0 -> 1,0.054 | 0,0,1080,104 | Left: exercise name (54 px). Right: "SET n  \|  PHASE" (40 px grey). Panel alpha 0.69. Phase text = coach phase (idle/top/down/up, rest/rising/up, holding). |
| Footer strip | 0,0.956 -> 1,1 | h = 84 | Green dot + "TRACKING" (34 px) left; key hints "Q quit  R restart set" (32 px) right. Dot turns orange + "NO POSE" when pose lost. |
| Arrow banner | 0.028,0.065 -> 0.972,0.247 | 30,124 -> 1050,474 (1020x350, r=36) | Solid fill, alpha 0.99, 4-px dark halo. Left icon cell 220 px wide: block arrow (w 0.62 h, h 0.80 h of banner; down for "lower", up for "up"; curl-up arrow for sit-up). Word 190 px Heavy auto-fit in the remaining width. Blue for guidance, orange for warning (icon triangle left + up/down arrow right), green for REP n. |
| Rep counter | 0.028,0.261 -> 0.37,0.443 | 30,502 -> 400,850 (370x348, r=48) | Dark panel + 5-px white outline. "REPS" label 44 px grey at top; number Heavy, size = 0.78 x card height (~270 px), fit to width. Plank has no rep counter (timer ring instead). |
| Rep flash / toast | card grows to 0.028,0.251 -> 0.407,0.449 (410x380) | 30,482 -> 440,862 | Card turns solid green with dark text; 3 concentric green rings (r 250/320/395 px from card centre, alpha 150/100/60, stroke 14/11/8) behind; "+1" bubble (r 58 px, white, green outline) at card top-right corner; banner switches to green "REP n" with a check mark for ~1.2 s, then returns to guidance. Animate rings expanding + fading over ~0.6 s, number scaling 1.0 -> 1.15 -> 1.0. |
| Tip chip | 0.40,0.27 -> 0.97,0.33 | 430,520 -> 1050,640 | Optional one-line instruction (44 px) in dark panel next to the rep card. De-emphasised variant (blue, alpha 0.47, 44 px, small arrow) shown while a warning owns the banner. |
| Angle gauge | 0.022,0.46 -> 0.2,0.896 | 24,884 -> 216,1720 (192x836, r=34) | Left column under rep card. Inside: title (32 px), value (62 px Heavy), vertical bar x-centre 56 px from panel left, 52 px wide, from panel-top+190 to bottom-34. Bar direction: goal end is the direction of the arrow (squat: goal at bottom; sit-up: goal at top). Green translucent zone from target to goal end; white target line 7 px, with target number (44 px) beside it; marker = coloured bar + triangle pointer; progress fill from start to marker. Cyan while moving; panel gets a 6-px green outline, green fill and a check mark when reached. Ranges: squat knee 170->60 (target 90); sit-up hip 170->50 (target 70). |
| Angle wedge | on-skeleton, r = 95 px | -- | Translucent pie at the measured joint (knee/hip) in the state colour; shows what the gauge measures. |
| Timer ring (plank) | centre (0.5, 0.219), outer radius 0.243 W | centre (540,420), r 262 (+18 backing disc) | Ring stroke 40 px. Track white alpha 0.24; progress arc cyan from 12 o'clock = seconds since last 10-s mark (0.2 at 0:42), white tick at 12 o'clock. Inside: "HOLD" 64 px cyan (top), time m:ss 190 px white Heavy (centre), "next call-out 0:50" 38 px grey (bottom). |
| State pill | 0.157,0.385 -> 0.843,0.443 | 170,740 -> 910,850 (r = h/2) | Plank hips state: green + check "HIPS LEVEL", orange + triangle "HIPS UP"/"HIPS DOWN". 64 px Heavy. Underline caption 40 px in dark pill. |
| Hip callout (push-up) | anchored on hip keypoint | ring r 46, arrow 110x150 centred 150 px above hip, "HIPS" 44 px below | Orange; the arrow shows the direction the hips must move (up or down). |
| Skeleton | on frame | highlight 14 px (+24 px black under-stroke), joint 15 px white dot with 6-px coloured ring; faded limbs 4 px alpha 0.33 | Highlight colour = state colour (cyan moving, green reached/OK, orange warning). |
| Summary card | 0.046,0.115 -> 0.954,0.885 | 50,220 -> 1030,1700 (r=60) | Background = camera frame blurred (sigma 14) and dimmed to 28%. Rows: "SET COMPLETE" + check (46 px); exercise (110 px); green result block 110,500 -> 970,880 with reps number (300 px) + "REPS" (54 px) or hold time "0:42" + "HELD"; stat row 110,920 -> 970,1100: deepest angle (100 px green) + target note; "FORM CUES THIS SET" (38 px) and one orange pill per cue kind (90 px tall, label 46 px, count x n 56 px); blue "NEXT SET / Get into position" bar 110,1470 -> 970,1650 with standing stick-figure; hint line 32 px below the card. |
| Start tiles (portrait) | 2x2 grid, margin 44 px, gap 32 px | each 502x650, rows start y=280 | Each tile: key cap 120x120 (white, digit 88 px) top-left at +26,+26; pictogram in upper 17-65 % of tile height; name 92 px Heavy at 76 % height; sub-caption 38 px grey ("Counts reps" / "Hold timer") at 90 %. Tile dark navy with 4-px cyan outline. |
| Start tiles (landscape 1920x1080) | 1x4 row, margin 60, gap 30 | each 427x600, y 215 -> 815 | Same tile anatomy. |
| Start hint + status | hint pill centred, 860x104 px (0.45 W x 0.054 H landscape / 0.80 W portrait), blue, "Click a tile or press 1 - 4" 56 px; status line 36 px with green dot ("Camera 1 connected  \|  pose model ready", orange/red when no camera); "Q quit" 30 px | portrait y = 1690 / 1815; landscape y = 895 / 1000 | Whole tile is the click target (cv2 mouse callback); keys 1-4 also select. |

## Mapping to coach data

* Banner word/arrow: derived from the latest cue kind (`go_lower` -> LOWER/down, `stand_up` and `push_up` -> UP/up, `sit_up` -> UP/curl,
  `hips_up`/`hips_down` -> orange warning with arrow, `chest_up` -> "CHEST UP" warning with up arrow, `hips_rising` ("chest first") -> warning,
  `hold_start` -> "HOLD"/"GO", rep_n -> green REP n). Hold it ~1.5 s (as the current runner does) or until the next cue/phase change.
* Warning overrides guidance; guidance chip is the previous guidance in reduced form.
* Rep counter: `reps` from the coach; flash on a RepCounted event. Plank: `hold_seconds` for the ring.
* Gauge: the same joint angle the coach thresholds on, so reaching the target line coincides with the success state.

## Not done / caveats

* Static images only; animation timings are suggestions. Gauge numbers in the mockups are illustrative.
* Fonts: SF (SFNS.ttf variable font). The app can use OpenCV Hershey fonts only if Pillow rendering is rejected, but sizes/legibility
  above assume Pillow text.
