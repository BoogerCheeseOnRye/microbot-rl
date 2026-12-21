# One-module training task catalogue

All tasks use the same 25 mm / 86.6 mm one-module plant in `microbot_rl/single.py`
(no thrusters, no lift actuator).  Five tasks are implemented in simulation and
in the live app.  Five earlier roadmap tasks and the vertical/reliability set
below are plans for the next training set; they are **not** implemented and
have no passing runs yet.

## Implemented tasks (5)

| # | Task | Controller | Goal / path | Obstacles | Result (seeds 3-12) |
|---|---|---|---|---|---|
| 1 | **Walk** | PPO v3 (`single_walk_v3.pt`) | 0.080 m straight, 10 mm radius | flat floor | 100/100 reach + 100/100 gate on fresh seeds 400-499; 9.44 mm; 0.219 mm max rise; 78% arm contact |
| 2 | **Course** | scripted `CourseGait` | 0.265 m, 6 mm pad | 2 posts, 3 mm step, 6 mm platform | 10/10 reach; 5.1 mm; 760 ticks; up to 13.6 mm climb lift |
| 3 | **Bridge** | scripted `CourseGait(climb_from=0.02)` with yaw-rate damping | 0.330 m, 6 mm deck | 3 mm step + 36 mm wide, 6 mm high bridge | 1000/1000 fresh (1000-1999); 5.36 mm; 731 ticks mean; worst deck abs(y) 6.68 mm; deck z min 5.38 mm |
| 4 | **Jump** | `JumpGait` (`CourseGait` + `FineGait` with hop-ready gate/retries + 84-tick hop) | 0.250 m, 6 mm landing deck | 3 mm step, 25 mm gap, 6 mm decks 100/110 mm wide | 1000/1000 fresh; 5.12 mm; 909 ticks mean, 1352 max; worst gap min 6.11 mm; zmax min 14.09 mm; 0 timeouts |
| 5 | **Gauntlet** | `GauntletGait` (stopped approach + `FineGait` + hop + hold/lift, twice; `FineGait` to goal) | 0.735 m goal, about 0.79 m of path | 3 posts, 3 mm step, two 110 mm wide 6 mm bridges with staged launches, two 30 mm gaps | 1000/1000 fresh (2000-2999 after steering tune); 4.74 mm; 2613 ticks mean, 2856 max; worst gaps 5.53/5.43 mm; worst bridge abs(y) 8.71/1.45 mm; zmax min 14.09 mm |

### Final holdout band 10000-10999

Run once on 1000 seeds per task, with no tuning on these seeds.

| Task | Gate pass | Reach | Worst bridge drift | Gap minima | Steps mean / max | Diagnostics |
|---|---|---|---|---|---|---|
| Bridge | **1000/1000 (100%)** | 1000/1000 | 6.87 mm | — | 730.9 / 837 | 0 |
| Jump | **1000/1000 (100%)** | 1000/1000 | — | 6.09 mm | 909.3 / 1360 | 0 |
| Gauntlet | **1000/1000 (100%)** | 1000/1000 | 8.71 / 1.45 mm | 5.53 / 5.43 mm | 2612.7 / 2798 | 0 |

All 3000 runs returned `OK`; diagnostic lists and staging timeouts were zero.

### Exact geometry (metres; box fields are MuJoCo half sizes)

- **Bridge** (`BRIDGE_BOXES`): stepLow x 0.035-0.070, top 3 mm, y +/-24 mm;
  bridgeWest x 0.070-0.120 and bridgeEast x 0.305-0.355, top 4.8 mm, y +/-16 mm;
  bridgeDeck x 0.070-0.355, top 6.0 mm, y +/-18 mm (36 mm wide).  Goal (0.330, 0).
- **Jump** (`JUMP_BOXES`): stepLow x 0.035-0.065, top 3 mm, y +/-50 mm;
  launchDeck x 0.065-0.130, top 6 mm, y +/-50 mm; gap x 0.130-0.155 (25 mm);
  landingDeck x 0.155-0.290, top 6 mm, y +/-55 mm.  Goal (0.250, 0).
  Coarse stage 0.100 m, fine launch pose (0.110 m, 0, 0).
- **Gauntlet** (`GAUNTLET_BOXES`): postA (0.060, +0.070), postB (0.115, -0.070),
  postC (0.170, +0.070), each 16 mm square x 35 mm tall; stepLow x 0.200-0.240,
  top 3 mm; bridge1 abutments x 0.240-0.270 and 0.390-0.420, deck x 0.240-0.420,
  top 6 mm, y +/-55 mm (110 mm wide); gap1 x 0.420-0.450 (30 mm); bridge2
  abutments x 0.450-0.480 and 0.555-0.585, deck x 0.450-0.585, top 6 mm,
  y +/-55 mm (110 mm wide); gap2 x 0.585-0.615 (30 mm); finalDeck x 0.615-0.790,
  top 6 mm, y +/-55 mm.  Goal (0.735, 0).  Coarse waypoints: (0.060,-0.012),
  (0.115,+0.012), (0.170,-0.012), (0.228,0), approach (0.380,0); after hop 1
  coarse waypoint (0.520,0).  Launch points: (0.400,0) and (0.565,0), each
  20 mm before its gap edge.  GauntletGait stops at the approach point, waits
  for speed <= 20 mm/s and yaw rate <= 0.2 rad/s, runs FineGait, hops, then
  holds the arms at contact for 24 ticks and lifts/centers them for 14 ticks.

### Gates (all must hold for every seed)

- **Bridge:** reach goal; settled error <= 6 mm; max abs(y) on deck <= 10 mm;
  min underside z on deck >= 5.0 mm.
- **Jump:** reach goal; settled error <= 6 mm; min underside z while over the
  gap >= 4.0 mm; peak underside rise >= 10.0 mm.
- **Gauntlet:** reach goal; settled error <= 6 mm; both gap minima >= 4.0 mm;
  each seed's max abs(y) on both bridges <= 12.0 mm.

Settling uses a 120-tick tail: `hold_policy` (arms gently pressed) for Bridge;
for Jump and Gauntlet the tail holds each arm yaw where it is while the arms
stay at contact.  Driving arm yaw back to zero after the episode ends adds a
reaction push and can move a ball that stopped inside the 6 mm radius outside
the gate.

### What the hop is, and what it is not

- `jump_actions` is 84 ticks (0.70 s): 24 ticks center with arms raised; 16 ticks
  swing both arms back to yaw -0.8 rad; 2 ticks press; 30 ticks sweep both arms
  to +1.2 rad on the deck; 12 ticks hold.  Yaw torques of the two arms cancel
  when the start pose is centered, so `FineGait` first gets to about 1.5 mm and
  1.5 degrees.
- Peak underside height is up to 15.9 mm (lowest peak in the 1000-seed fresh
  test 14.09 mm).  The ball clears the lower floor over the gap by at least
  6.09 mm on Jump and 5.43 mm on Gauntlet; it is a vault leap, not sustained
  flight.
- The arms are 86.6 mm tip to tip while the gaps are 25-30 mm.  During the push
  an arm tip touches the lower floor inside the gap for up to 11 ticks (Jump)
  and 19 ticks (Gauntlet).  The gate accepts this contact but requires the ball
  underside to stay >= 4 mm above the lower floor.  Do not describe the hop as
  "no contact" or "airborne".
- Press limit is 0.55 rad in the task config.  Because pitch is clamped at
  -0.55 rad and contact pitch is about -0.225 rad, the largest physical press
  is about 0.325 rad; the task uses 0.30 rad climb press and 0.045 rad cruise
  press in `FineGait`/waypoints, and a hard press command during the hop.

### Honest limits

- Only Walk is a trained PPO policy.  Course, Bridge, Jump and Gauntlet are
  scripted gaits; no PPO training was run for them.
- No task has a learned recovery policy.  The first 200-seed fresh test (seeds
  500-699) gave Bridge 194/200, Jump 197/200 and Gauntlet 181/200.  After the
  Phase 1 fixes, the 1000-seed fresh test (seeds 1000-1999) gave **1000/1000**
  for Bridge, Jump and Gauntlet, and the 26 regression seeds from 500-699 all
  pass.  Seeds 3-12 still pass 10/10 for all three.  After the Gauntlet steering
  tune, the 1000 fresh seeds 2000-2999 re-test gave **1000/1000** for Gauntlet.
  The final holdout band 10000-10999 then gave **1000/1000** for Bridge, Jump
  and Gauntlet with zero diagnostics.
  - Residual limits: Gauntlet's worst bridge-1 abs(y) is 8.71 mm on seeds
    2000-2999 and holdout 10000-10999 (11.26 mm before the steering tune),
    below the 9.6 mm planned margin and 12 mm gate.  Gap minima are
    5.53/5.43 mm against a 5 mm target and 4 mm gate.  The live app is rebuilt
    with these Phase 1 changes.
  - The failures in the first fresh test were: Bridge drifted to 10.14-11.60 mm
    from centre on the 36 mm deck; Jump seeds 626/660 looped in FineGait, and
    seed 580 yawed during the hop center then the finish press pushed it back
    into the gap; Gauntlet fired hops from the moving waypoint gait with no
    staging, and the finish turn pushed seed 522 back into gap 2.
- The plant has slide x/y/z + hinge yaw; the ball does not roll or tip, and the
  two arms do not collide with each other.  Arm-box contacts are real.
- Long tasks use `TaskEnv`, a `SingleWalkEnv` subclass with the goal-error
  observation clipped at +/-60; Walk and Course keep the original +/-10 clip.
  PPO v3 was rechecked on 100 fresh seeds with unchanged results (100/100).

## Roadmap tasks (not implemented; next training set)

| # | Task | Purpose | Proposed geometry and gate | Status / dependency |
|---|---|---|---|---|
| 6 | **Precision Park** | Measure fine positioning with encoders | Flat floor; three target poses in a row (1.5 mm, 1.5 deg tolerance), no hop; stop within 2 mm and 2 deg, arm contact for >= 30% of run | `FineGait` exists as a component; no task/gate or hardware encoder test yet |
| 7 | **Step Ladder** | Stress repeated climbing and rest stability | Four 2-3 mm risers with 60 mm landings, total 8-12 mm; climb without losing yaw > 20 deg; settle error <= 6 mm on top | Current press can climb 3 mm risers (Course); 4-step version untested |
| 8 | **Bridge Turn** | Turn on a narrow raised bridge | 36 mm wide, 6 mm bridge, 80 mm long rest section, 90 deg turn on top; stay within +/-10 mm of centre and not fall off; settle within 6 mm after turn | Needs yaw-on-bridge gait tuning and new gate |
| 9 | **Double Gap** | Test repeated hops and short landing zones | 25 mm gap, 50 mm long 6 mm rest deck, 20 mm gap, 6 mm goal deck; both gaps >= 4 mm clearance; stop <= 6 mm | Jump primitive proven for a single 25 mm gap; re-staging on a 50 mm deck untested |
| 10 | **Endurance Gauntlet** | Full-stack stress and step/time budget | About 1.2 m path: 5 posts, two 36 mm bridges, three gaps (25/25/20 mm), 6 mm goal deck; gate as Gauntlet plus step budget <= 3200 ticks and no segment > 600 ticks | Needs longer course geometry and a new waypoint/hop schedule; not started |

Later, the scripted rollouts for tasks 2-5 and 6-10 can seed PPO training (warm
start or demonstrations for a policy that sees deck/gap geometry).  No such
training has been run.

## Reliability fixes (planned)

These fixes address the fresh-seed failures before any task is called reliable.

| ID | Problem | Plan | Acceptance check |
|---|---|---|---|
| R1 | Bridge deck drift (6/200 over 10 mm) | Widen the bridge deck from 36 mm to 50 mm for fall bridges and test a 36/44/50 mm sweep. Slow the cruise stroke near mid-deck and add a stronger cross-track y term to the drive stroke. On fall bridges add 1.5 mm side curbs as an option. | 1000 unseen seeds: gate >= 99.5%, max deck abs(y) <= 8 mm, zero falls to the lower floor |
| R2 | FineGait never hands off (Jump seeds 626, 660) | Add yaw-rate damping in turn and drive strokes. Add a cycle limit (about 120 ticks), then back up 15 mm and retry, up to 3 tries. Log the reason (`FINE_LATERAL`, `FINE_YAW`, `FINE_TIMEOUT`). Keep the 1.5 mm / 0.025 rad hop requirement, but make the staging recover instead of looping. | Seeds 626 and 660 pass; 0 staging timeouts in 1000 unseen seeds; max 3 retries |
| R3 | Hop yaw drift (seed 580) | Replace the open-loop 24-tick center hold with closed-loop yaw control from the observation: command small opposite yaw sweeps while the arms are raised and cancel yaw rate. Start the back-swing only when abs(yaw) <= 0.03 rad and abs(yaw rate) <= 0.3 rad/s. Record the launch state in the gate. | Seed 580 passes; launch yaw <= 0.03 rad and yaw rate <= 0.3 rad/s on 1000 seeds |
| R4 | Post-landing backslide into gap (seed 580) | Use zero-action settle for 80 ticks after a hop, or a gentle press only. Do not use the hard climb press or turn-in-place near a gap edge. Add a guard: if a turn would face away from the goal near the edge, back up first. Move the Jump goal 10 mm farther from the gap. | No underside below the gap floor in 1000 seeds; seed 580 passes; zero post-hop backward gap entries |
| R5 | Gauntlet hops have no staging | Add a 100 mm launch deck and 110 mm landing deck around each gap. Stop before each gap, reset the arm stroke phase, run FineGait to the launch pose (same 1.5 mm / 0.025 rad / yaw-rate limits as Jump), wait for speed <= 10 mm/s, then run the hop. Do not trigger at the old fixed x while moving. | 1000 unseen seeds: gap 1 and gap 2 minimum underside >= 5 mm (gate 4 mm), zero below-floor contacts, 0 staging timeouts |
| R6 | Gauntlet finish presses hard near gap 2 | Use a gentle cruise press or zero-action settle after the last hop until the goal; use the 0.30 rad climb press only on risers. Put the goal 60 mm from the gap edge. | Gap 2 clearance >= 5 mm on 1000 seeds; seed 522 lands and settles without returning to the gap |
| R7 | Failures are not classified | Add gate failure codes and per-seed event logs (stage, launch pose, yaw rate, landing pose, gap minima, retries). Add the 26 fresh failing seeds to a regression set. Add a `--fresh-seeds` gate runner and failure summary. | Each known failing seed returns its expected code; regression set passes after fixes |

**Phase 1 implementation notes (tested and published):**

- R1 Bridge: fixed by `CourseGait` yaw-rate damping (`KP=1.0`, `KD=0.25`,
  `KMAX=0.25`, `THETA_MAX=0.35`).  The current 36 mm Bridge deck was kept: a
  50 mm deck changed arm/deck contact and made drift worse (gate fell to
  66/200).  Wider 50 mm decks are for the new fall bridges, where gate and arm
  contact will be calibrated again.
- R2 FineGait: yaw-rate damping, yaw-first rule within 1.5 mm of the target,
  `hop_ready` gate (1.5 mm, 0.025 rad, |yaw rate| <= 0.12 rad/s, arm-yaw sum
  <= 0.02 rad), 700-tick Jump timeout, 800-tick Gauntlet timeout, backup +
  fresh FineGait retries (max 2).  No timeout occurred in 1000 fresh seeds.
- R3/R4 Hop and settle: Jump/ Gauntlet hold the arm yaw at contact after the
  goal; after each hop the arms are held 24 ticks, then lifted and centered
  14 ticks before the next stroke.  This stopped the post-hop arm swing from
  pushing the ball back into the gap.
- R5/R6 Gauntlet: bridges widened to 110 mm; stopped approaches at 0.380 and
  0.520 m; launch points 0.400 and 0.565 m; fine center and hop at both gaps;
  final `FineGait` to goal.  Gap minima 5.44/5.43 mm; no below-floor underside.
  Per-instance Gauntlet steering (`KP=1.2`, `KD=0.20`, `KMAX=0.50`,
  `THETA_MAX=0.35`) was added after the first run; on 1000 fresh seeds
  2000-2999 and holdout 10000-10999 it gives gap minima 5.53/5.43 mm and worst
  bridge drift 8.71/1.45 mm with zero diagnostics.  `CourseTaskGait` keeps the
  original Course steering so the Course app scene still settles on the goal
  pad.
- R7 Diagnostics: each evaluation row now has a failure code and `diag` list;
  `REGRESSION_SEEDS` holds the 26 old failures.  No separate `--fresh-seeds`
  CLI flag was added; the 1000-seed runs used a local runner script.

## More vertical: world and rolling plant plan

Current limits: the world is a flat floor plane; the 6 mm "gap" is a lower
deck gap, not a deep fall.  The ball has slide x/y/z and hinge yaw only, so it
cannot roll or tumble.

1. **Raised course world (no plane change needed first).**  Build platforms,
towers, bridges and ramps as boxes above the base floor.  A fall is then a real
drop from deck height H to the base floor (12-24 mm for the first set).  The
fall gate checks that the ball never drops more than 2 mm below the deck while
over the trench and that no arm or ball touches the lower floor.  A later
phase can split the floor into boxes to add a pit below the base floor.
2. **Fall and landing sensors.**  Record deck height, lower-floor height,
minimum underside over the drop, impact speed at landing, and a fall flag.
The viewer draws the lower floor and trench so a fall is visible.
3. **Rolling plant v2.**  Keep `SingleWalkEnv` v1 for the existing tasks.  Add
`VerticalWalkEnv` with ball roll and pitch rotation degrees of freedom (free
ball spin or two extra hinges) while keeping the 25 mm ball, 86.6 mm arms,
yaw +/-1.4 rad and pitch -0.55..+0.7 rad.  Re-run the five old tasks on v2 and
record any change before switching them.
4. **Rolling friction.**  The smooth shell friction is 0.08 on cast acrylic;
that slips on any ramp steeper than about 4.6 deg.  A rolling descent needs a
high-friction ramp (silicone or ribbed TPU track, target mu 0.6-0.9) or it
will slide rather than roll.  Test both and report slip ratio.
5. **Tuck mode.**  For descent, hold both arms at pitch +0.7 rad (lifted),
yaw swept clear, with no stroke commands.  The descent gate records that no
drive action was sent during the roll; only gentle braking contact is allowed
in the last 20 mm before the stop pad.

## Vertical task set (planned, not implemented)

| ID | Task | Geometry and vertical feature | Gate | Dependency |
|---|---|---|---|---|
| V1 | **Fall Bridge 12** | Climb four 3 mm risers to a 12 mm platform; cross a 50 mm wide x 140 mm long deck over a 100 mm long trench (12 mm fall to base floor); far platform and goal (about 0.48 m) | Reach; settle <= 6 mm; no lower-floor contact over the trench; min underside >= 10 mm over trench; deck abs(y) <= 12 mm; no fall | R1, R5, raised world |
| V2 | **High Fall Bridge 24** | Climb eight 3 mm risers to 24 mm; bridge 50 mm wide x 160 mm over base floor; goal on far 24 mm tower | Same as V1 with 24 mm fall; min underside >= 22 mm over trench | V1, tower climb |
| V3 | **Tall Tower Climb** | 24 mm tower from eight 3 mm risers with 60 mm landings; stop on a 60 x 60 mm top pad | Reach top; settle <= 6 mm; yaw error <= 20 deg; no fall; arm contact pulses present | R2, R3, raised world |
| V4 | **Climb and Roll Down** | Climb the 24 mm tower; tuck arms on the top pad; roll down a 20 deg, 180 mm long high-friction ramp (mu 0.8) to a bottom pad; stop <= 8 mm | Summit reached; no drive actions during descent; no hop; no fall; stop <= 8 mm; report roll speed, slip and descent time | Rolling plant v2, V3 |
| V5 | **Roll-Down Stop** | Isolated 18 mm high, 180 mm long ramp at 18-25 deg; start from rest at the top; stop on a 60 mm bottom pad <= 6 mm from target | Pure roll; arms fixed in tuck; stop <= 6 mm; no bounce past pad; roll distance and slip recorded | Rolling plant v2 |
| V6 | **Double Fall Bridge** | Two 12 mm bridges over separate 12 mm trenches with a 50 x 60 mm middle platform; two alignment and fall checks | Both decks within 12 mm of centre; no lower-floor contact; settle <= 6 mm at goal | V1, R1 |
| V7 | **Drop Hop** | 18 mm launch deck, 25 mm gap, 12 mm landing deck (6 mm drop); hop and stop on landing deck | Reach; gap min underside >= 4 mm relative to landing deck; no underside below 12 mm level over gap; landing bounce within pad; settle <= 6 mm | R3, R4, V1 |
| V8 | **Ledge Hop** | 24 mm launch deck, 30 mm gap, 12 mm landing deck (12 mm drop); same hop primitive with longer drop | Same as V7 with 30 mm gap and 12 mm drop; no landing fall | V7 |
| V9 | **Ramp Climb and Roll Down** | Climb a 15 deg ramp by arm drive to a 12 mm top pad, turn on the pad, roll down a 20 deg high-friction ramp to goal | No slip-off during climb; top reached; passive roll descent; stop <= 8 mm | Rolling plant v2, friction test |
| V10 | **Tower Turn and Roll** | Climb 24 mm, make a 90 deg turn on a 50 x 50 mm top pad, then roll down a 20 deg ramp | Stay on top pad during turn (no edge overhang); roll down; stop <= 8 mm | V3, V4 |
| V11 | **Tall Gate Slalom** | Three 60 mm tall posts forming 50 mm wide gates; weave through and stop | No post contact above 5 mm; deck drift <= 12 mm; yaw <= 20 deg; settle <= 6 mm | R1, R2 |
| V12 | **Vertical Gauntlet** | About 1.2 m path: climb 18 mm, bridge over 18 mm fall, 25 mm gap hop, 18 mm tower, roll down 20 deg ramp, stop on goal pad | All sub-gates pass; no fall; step budget <= 3600 ticks; no segment > 700 ticks | V1-V10 |
| V13 | **Bridge Disturbance** | V1 bridge with a side force impulse at mid-span (1, 2, 5, 10 mN for 0.1 s) | Stay on deck; no fall; settle <= 6 mm; record recovery time | V1 |

## Test campaign and acceptance targets

**Seeds and stages**

- Keep seeds 3-12 as the legacy smoke set, but never use them alone to call a
  task reliable.
- Regression set: every failing seed from the 200-seed fresh test: Bridge 565,
  602, 622, 654, 674, 696; Jump 580, 626, 660; Gauntlet 522, 529, 547, 557,
  563, 570, 573, 582, 583, 591, 602, 603, 619, 622, 631, 655, 662, 691, 692.
- Stage gates: 20 seeds on every change; 200 seeds before merging a controller
  change; 1000 unseen seeds before using the word reliable.  Use the final
  holdout band 10000-10999 only once at the end, not for tuning.  It has been
  run for Bridge, Jump and Gauntlet (results above).
- Pinned versions: Python 3.12, MuJoCo 4.2.0, NumPy 2.5.5, as used by the live
  build.

**Acceptance targets for every task (old and vertical)**

- Gate pass >= 99.0% on 1000 unseen seeds; staging timeout <= 0.2%; zero falls
  into a pit or off a bridge; zero contacts with the lower floor over a drop.
- Safety margins: bridge drift <= 80% of the gate; gap minimum >= 5 mm (gate
  4 mm); landing pose error <= 5 mm and <= 0.05 rad before any finish gait.
- Every failure must have a diagnostics code and a short trace.  A failure
  without a known cause blocks the release.

**Test ideas to run**

1. **Geometry sweeps:** bridge widths 36/44/50/60 mm; deck heights 6/12/18/24/30
   mm; gap widths 15/20/25/30/35 mm; fall depths 6/12/18/24 mm; ramp angles
   8/12/16/20/25 deg; riser heights 2/3/4/5/6 mm.  Record the cliff edge where
   the pass rate drops below 99%.
2. **Surface sweeps:** shell friction 0.05-0.20, tip friction 0.8-1.4, ramp
   friction 0.3-0.9.  Check that a rolling descent slips before it rolls on
   low-friction ramps; report the minimum ramp friction that gives a clean roll.
3. **Spawn and pose variation:** initial yaw +/-0.06, +/-0.12, +/-0.20 rad;
   initial y +/-1.5, +/-3, +/-5 mm; small initial x velocity kicks in both
   directions; start on slopes of 5/10 deg.
4. **Actuator and model faults:** one weak motor (80%, 60% torque); arm torque
   bias 20%; command delay 1-4 ticks; sensor angle noise 0.5-2 deg; mass change
   +/-10%; centre-of-mass offset 1-3 mm.  The task must fail cleanly with a
   code, or recover.
5. **Disturbance tests:** side push on the bridge and on the tower top; tether
   tug force 10-100 mN along the path; landing impulse on drop hops; start a
   roll-down ramp with yaw offsets of 2/4/6 deg.  Measure recovery time and
   fall rate.
6. **Hop and roll measurements:** record launch pose, yaw rate, air time, peak
   height, gap clearance, impact speed, landing pose, bounce count, roll angle,
   slip ratio, descent time and stopping distance.  Store per-seed rows.
7. **Gate and diagnostics unit tests:** one test per gate branch and failure
   code.  Each known failing seed must produce its expected code.
8. **Repeatability and regression:** re-run the 200 fresh seeds and the 26
   regression seeds after every fix; compare scenes against a stored summary;
   rebuild the five live scenes after any plant change.
9. **Hardware correlation (after the print):** measure shell-on-ramp friction
   for rolling, tip friction, riser climb height, motor current during climb
   and hop, and tether drag.  Feed the measured values into the vertical
   plant before bench tests.
10. **Viewer and app checks:** render at least one pass and one deliberate fall
    (V1 or V2) so a fall is visible; show retry attempts in a debug overlay;
    verify all scene boxes and lower floors appear at the correct height.

**Build order**

1. Phase 0: diagnostics codes, per-seed logs, regression set and 1000-seed
   runner on the current plant.
2. Phase 1 (done and published): reliability fixes R1-R7; 1000/1000 gate on
   fresh seeds 1000-1999 for Bridge, Jump and Gauntlet, 1000/1000 on Gauntlet
   fresh seeds 2000-2999 after the steering tune, and 1000/1000 for all three
   on the final holdout band 10000-10999.
3. Phase 2: raised-course helpers, fall detection and tower geometry (no
   rolling yet): V1, V2, V3, V6, V7, V8, V11, V13.
4. Phase 3: rolling plant v2 and tuck mode: V4, V5, V9, V10, then V12; re-check
   the five old tasks on v2.
5. Phase 4: fault and disturbance sweeps, hardware correlation, and the final
   holdout run for the new vertical tasks.

## Run the tasks

    PYTHONPATH=. .venv/bin/python -m microbot_rl.tasks            # 10-seed gates, seeds 3-12
    PYTHONPATH=. .venv/bin/python -m microbot_rl.tasks 3 4 5      # chosen seeds
    PYTHONPATH=. .venv/bin/python -m microbot_rl.app              # rebuild all five app scenes

`evaluate_task` returns full per-seed rows: steps, settled error, zmax, gap
minimum, arm-floor gap ticks, deck centre error and deck z minimum.
