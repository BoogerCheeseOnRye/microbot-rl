# One-module training task catalogue

All tasks use the same 25 mm / 86.6 mm one-module plant in `microbot_rl/single.py`
(no thrusters, no lift actuator).  Five tasks are implemented in simulation and
in the live app.  Five more are specified here as the next training set; they
are **not** implemented and have no passing runs yet.

## Implemented tasks (5)

| # | Task | Controller | Goal / path | Obstacles | Result (seeds 3-12) |
|---|---|---|---|---|---|
| 1 | **Walk** | PPO v3 (`single_walk_v3.pt`) | 0.080 m straight, 10 mm radius | flat floor | 100/100 reach + 100/100 gate on fresh seeds 400-499; 9.44 mm; 0.219 mm max rise; 78% arm contact |
| 2 | **Course** | scripted `CourseGait` | 0.265 m, 6 mm pad | 2 posts, 3 mm step, 6 mm platform | 10/10 reach; 5.1 mm; 760 ticks; up to 13.6 mm climb lift |
| 3 | **Bridge** | scripted `CourseGait(climb_from=0.02)` | 0.330 m, 6 mm deck | 3 mm step + 36 mm wide, 6 mm high bridge | 10/10 gate; 5.35 mm; 581 ticks; deck max abs(y) 1.84 mm; deck z min 5.70 mm |
| 4 | **Jump** | `JumpGait` (`CourseGait` + `FineGait` + 84-tick hop) | 0.250 m, 6 mm landing deck | 3 mm step, 25 mm gap, 6 mm decks 100/110 mm wide | 10/10 gate; 5.43 mm; 625-1986 ticks; gap min z 6.23-7.37 mm; zmax 15.89 mm |
| 5 | **Gauntlet** | `GauntletGait` (one waypoint gait + 2 hops) | 0.735 m goal, about 0.79 m of path | 3 posts, 3 mm step, two 36 mm wide 6 mm bridges, two 30 mm gaps | 10/10 gate; 5.37 mm; 1619-1915 ticks; gaps 6.04-8.19 mm; bridge abs(y) 8.49/5.91 mm; zmax 15.91 mm |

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
  top 6 mm, y +/-18 mm; gap1 x 0.420-0.450 (30 mm); bridge2 abutments
  x 0.450-0.480 and 0.555-0.585, deck x 0.450-0.585, top 6 mm, y +/-18 mm;
  gap2 x 0.585-0.615 (30 mm); finalDeck x 0.615-0.790, top 6 mm, y +/-55 mm.
  Goal (0.735, 0).  Waypoints: (0.060,-0.012), (0.115,+0.012),
  (0.170,-0.012), (0.228,0), (0.406,0), (0.571,0), (0.735,0).
  Jump triggers at x >= 0.404 and x >= 0.570 with abs(y) <= 10 mm and
  abs(yaw) < 0.30 rad.

### Gates (all must hold for every seed)

- **Bridge:** reach goal; settled error <= 6 mm; max abs(y) on deck <= 10 mm;
  min underside z on deck >= 5.0 mm.
- **Jump:** reach goal; settled error <= 6 mm; min underside z while over the
  gap >= 4.0 mm; peak underside rise >= 10.0 mm.
- **Gauntlet:** reach goal; settled error <= 6 mm; both gap minima >= 4.0 mm;
  mean max abs(y) on both bridges <= 12.0 mm.

Settling uses a 120-tick tail: `hold_policy` (arms gently pressed) for Bridge
and Gauntlet, zero action (arms at contact) for Jump.  A pressed hold after a
landing drifts the Jump ball back 2-4 mm and breaks the 6 mm gate; zero action
settles at 5.22-5.58 mm.

### What the hop is, and what it is not

- `jump_actions` is 84 ticks (0.70 s): 24 ticks center with arms raised; 16 ticks
  swing both arms back to yaw -0.8 rad; 2 ticks press; 30 ticks sweep both arms
  to +1.2 rad on the deck; 12 ticks hold.  Yaw torques of the two arms cancel
  when the start pose is centered, so `FineGait` first gets to about 1.5 mm and
  1.5 degrees.
- Peak underside height is 15.9 mm.  The ball clears the 6 mm deck level over
  the gap by 0.23-1.37 mm on Jump (0.04-2.19 mm across the two Gauntlet gaps); it is a vault
  leap, not sustained flight.
- The arms are 86.6 mm tip to tip while the gaps are 25-30 mm.  During the push
  an arm tip touches the lower floor inside the gap for 8-13 ticks (Jump) and
  9-15 ticks (Gauntlet).  The gate accepts this contact but requires the ball
  underside to stay >= 4 mm above the lower floor.  Do not describe the hop as
  "no contact" or "airborne".
- Press limit is 0.55 rad in the task config.  Because pitch is clamped at
  -0.55 rad and contact pitch is about -0.225 rad, the largest physical press
  is about 0.325 rad; the task uses 0.30 rad climb press and 0.045 rad cruise
  press in `FineGait`/waypoints, and a hard press command during the hop.

### Honest limits

- Only Walk is a trained PPO policy.  Course, Bridge, Jump and Gauntlet are
  scripted gaits; no PPO training was run for them.
- No task has a learned recovery policy.  Bridge/Jump/Gauntlet seeds 3-12 pass,
  but launch accuracy is sensitive to yaw and y at the deck edge; fresh seeds
  outside the test set are not guaranteed.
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

## Run the tasks

    PYTHONPATH=. .venv/bin/python -m microbot_rl.tasks            # 10-seed gates, seeds 3-12
    PYTHONPATH=. .venv/bin/python -m microbot_rl.tasks 3 4 5      # chosen seeds
    PYTHONPATH=. .venv/bin/python -m microbot_rl.app              # rebuild all five app scenes

`evaluate_task` returns full per-seed rows: steps, settled error, zmax, gap
minimum, arm-floor gap ticks, deck centre error and deck z minimum.
