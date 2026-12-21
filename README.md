# microbot-rl

Train a magnetically self-assembling microbot module in simulation: a MuJoCo
plant, PPO, checkpoints, rendered rollouts, an ONNX export, and a task-button
three.js app.

**Live 3D lab:** https://boogercheeseonrye.github.io/microbot-rl/ - open it in a
browser, press a task, and watch the recorded one-module rollout play in 3D.

**Status: five tasks on one physical module.**  The live app has Walk (PPO on
the flat floor) and four scripted tasks on the same 25 mm / 86.6 mm plant:
Course (posts + steps), Bridge (raised 36 mm bridge), Jump (25 mm gap hop) and
Gauntlet (0.79 m course with two 110 mm wide raised bridges, stopped fine
staging and two 30 mm hops).  Phase 1 reliability changes are tested and
published in the live app.  The old multi-module block6 training and
Assemble demo are retired; the earlier thruster/flight plant is retired too:
this plant has no thrusters, no vertical actuator and no lift.

## New scripted tasks: Bridge, Jump and Gauntlet

`microbot_rl/tasks.py` adds three tasks on the same physical plant.  They are
scripted gaits, not PPO policies.  All use the 0.55 rad press limit, a 6 mm
success radius and no underside height failure.

| Task | Obstacles | Gate result | Measured highlights (1000 fresh seeds; Gauntlet retest 2000-2999) |
|---|---|---|---|
| Bridge | 3 mm step, 36 mm wide x 6 mm bridge, goal on far end (0.33 m) | **1000/1000** fresh; 10/10 seeds 3-12 | 5.36 mm settled error; 731 ticks mean; worst deck abs(y) 6.68 mm; deck z min 5.38 mm |
| Jump | 3 mm step, 25 mm gap between 6 mm decks 100/110 mm wide, goal 0.25 m | **1000/1000** fresh; 10/10 seeds 3-12 | 5.12 mm; 909 ticks mean, 1352 max; worst gap min underside 6.11 mm; 0 staging timeouts |
| Gauntlet | 3 posts, 3 mm step, two 110 mm wide x 6 mm bridges with stopped fine staging, two 30 mm gaps, goal 0.735 m (about 0.79 m path) | **1000/1000** fresh (2000-2999); 10/10 seeds 3-12 | 4.74 mm; 2613 ticks mean, 2856 max; worst gaps 5.53/5.43 mm; worst bridge abs(y) 8.71/1.45 mm; peak 14.09 mm; zero diagnostics |

**Final holdout band 10000-10999 (1000 seeds each, no tuning):**

| Task | Gate pass | Reach | Worst bridge drift | Gap minima | Steps mean / max | Diagnostics |
|---|---|---|---|---|---|---|
| Bridge | **1000/1000 (100%)** | 1000/1000 | 6.87 mm | — | 730.9 / 837 | 0 |
| Jump | **1000/1000 (100%)** | 1000/1000 | — | 6.09 mm | 909.3 / 1360 | 0 |
| Gauntlet | **1000/1000 (100%)** | 1000/1000 | 8.71 / 1.45 mm | 5.53 / 5.43 mm | 2612.7 / 2798 | 0 |

All 3000 holdout runs returned code `OK`, with no diagnostics and no staging
timeouts.

- **Gap hop:** 84 ticks (0.70 s): 24 center, 16 sweep back to yaw -0.8 rad with
  arms raised, 2 press, 30 sweep both arms to +1.2 rad, 12 hold.  It lifts the
  ball underside to about 14.1-15.9 mm and carries it about 55 mm across the gap.
  On launch decks narrower than about 52 mm the 86.6 mm arms miss the deck and
  the jump fails; the Jump launch deck is 100 mm wide.
- **Precision staging:** `FineGait` is a small-stroke closed-loop rower with
yaw-rate damping and a near-target yaw-first rule.  It launches only when the
pose is within 1.5 mm / 0.025 rad, yaw rate is <= 0.12 rad/s and the arm yaw
residuals sum to <= 0.02 rad.  It has a 700-800 tick timeout, up to 2 backup
retries, and error codes.  Gauntlet stops at an approach point before each gap,
fine-centers on the launch point (0.400 m and 0.565 m), hops, then holds the arms
at contact and lifts them clear before the next stroke.
- **Hop and settle fixes:** after the goal, Jump and Gauntlet hold the arm yaw
where it is instead of driving it to zero; that removes the reaction push that
moved some 6 mm settles outside the gate.  Bridge keeps the gentle pressed hold.
  `TaskEnv` clips the goal-error observation at +/-60 for the long tasks
  (Walk/Course keep +/-10); PPO Walk v3 is unchanged: 100/100 reach and gate on
  fresh seeds 400-499, 9.44 mm, 0.219 mm max rise.
- **Bridge steering fix:** `CourseGait` now has yaw-rate damping, a lower
  steering gain and a 0.35 rad stroke cap.  The current Bridge deck stays 36 mm
  wide: a 50 mm deck changed arm/deck contact and made drift worse.
- **Gauntlet steering tune:** `GauntletGait` uses its own `CourseGait` settings
  (`KP=1.2`, `KD=0.20`, `KMAX=0.50`, `THETA_MAX=0.35`) on the wide 110 mm
  decks.  Worst bridge-1 drift fell from 11.26 mm (1000 seeds 1000-1999) to
  8.71 mm (1000 fresh seeds 2000-2999 and holdout 10000-10999), below the
  9.6 mm planned margin.  The Course task keeps the original stronger steering
  (`CourseTaskGait`) so its seed 3 scene still settles on the goal pad.
- **Honest hop limit:** this is a vault-leap, not free flight.  The ball
  underside clears the lower floor by at least 6.09 mm on Jump and 5.43 mm on
  Gauntlet, but the long arm tips still touch the lower floor inside the gap for
  8-19 ticks during the push.  The gate checks underside clearance (>= 4 mm) and
  reports the arm contact; it does not claim zero contact.
- **Phase 1 limits:** all 1000 fresh seeds pass on the test bands and the final
  holdout band 10000-10999 for Bridge, Jump and Gauntlet (1000/1000 each with
  zero diagnostics); Gauntlet's worst bridge-1 drift is 8.71 mm, below the
  9.6 mm planned safety margin (12 mm gate).  Gap minima are 5.43 mm against a
  5 mm target and 4 mm gate.  No vertical drop or rolling-descent task is
  implemented yet.
- **No PPO for the new tasks.**  Only Walk is trained.  The task catalogue,
  gates, geometry and vertical plan are in
  [`design/TRAINING_TASKS.md`](design/TRAINING_TASKS.md); the 14-step planning
  record is [`design/PLAN.md`](design/PLAN.md).

The live Walk recording uses a **PPO policy retrained on the corrected 86.6 mm
arms with a capped arm press** (`checkpoints/single_walk_v3.pt`, snapshot 350).
The earlier PPO policy (`single_walk_v2.pt`) won by hopping up to 2.15 mm off the
floor and gliding on the smooth ball shell; it is retired. The new policy never
lifts the ball (max underside rise 0.22 mm on 100 fresh seeds, 0.065 mm in the
app rollout) and keeps an arm tip on the floor for 78% of every episode. It was
selected on validation seeds 200-239 only, then compared once with the scripted
row on fresh seeds 400-499: it reaches the goal on 100/100 fresh seeds against
94/100 for the scripted row and passes the grounded-row gate on all 100. The
old short-arm checkpoint (`checkpoints/single_walk.pt`) is also retired.

## One module, physical arms, floor contact only

The module is a 25 mm ball with two hinged arms on opposite sides. It starts on
the floor under gravity. Every move comes from the arm tips pushing on the floor;
no force is applied directly to the ball, and the only actuators are the four arm
joint servos (yaw and pitch for each arm).

- **Ball:** 25 mm sphere, 11.3 g core plus two 0.5 g arms (12.3 g total). The
  smooth ball shell has floor friction 0.08.
- **Shape:** film microbot proportions at the 25 mm ball, an **86.6 mm spindle
  (3.46 : 1 long to wide)**: a rounded shoulder 17.9 mm across at 12.8 mm from
  the centre, an octagonal taper from 18.2 mm across corners at 16.1 mm to a
  7.3 mm rounded nose, and arm tips 43.32 mm from the centre. The viewer and the
  plant use the same numbers.
- **Arms:** two rigid arms hinged at the ball centre, 43.32 mm from the centre
  to each tip (86.6 mm tip to tip), capsule collision radius 3.67 mm (the nose
  radius), rubber tip friction 1.2.
- **Joints:** each arm has a yaw hinge (+/-1.4 rad) to row fore and aft and a
  pitch hinge (-0.55 to +0.7 rad) to lower the tip onto the floor and lift it for
  recovery. Position servos are torque-limited (6 mN·m yaw, 6 mN·m pitch). The
  tip just touches the floor at pitch -0.225 rad (-12.9 deg).
- **Grounding:** the ball has slide x, y, z and hinge yaw joints. Gravity holds it
  on the floor; its underside rests at about -0.04 to -0.16 mm (tiny solver
  compliance). The ball does not roll or tip in this plant; that limitation is
  stated here, not hidden.
- **No levitation mechanism:** there is no vertical motor, no thruster and no
  external force. A quick arm push can bounce the ball by a small amount;
  gravity pulls it back at once.
- **Press cap (grounding by physics):** the most negative pitch action now maps
  to `contact_pitch - press_limit` with `press_limit = 0.05 rad` instead of the
  old joint limit of -0.55 rad. At that limit each tip presses with about 24 mN;
  two tips give 48 mN, less than the 121 mN module weight, so the arms cannot
  lift the ball. The scripted row still uses 0.04 rad of press. The Walk task
  uses this cap. The Course task uses a separate config with a stronger press
  (see below) because a capped press cannot climb even a 3 mm step.
- **Grounded-row gate:** a policy only counts as a walker if every episode has
  max underside height <= 0.35 mm, at least 25 ticks with an arm tip on the
  floor (>= 15% of the episode), and repeated arm pushes: either >= 3 separate
  contact phases (lift-and-row like the scripted gait) or >= 35% contact time
  (continuous rowing without lifting the arms). A push-off-then-glide policy
  fails this gate. The old hop-slide policy scores 3/40 gate passes on
  validation under the capped press; the new policy scores 40/40.

## What was wrong in the old live page

- The old arms were only visual. Traction was a horizontal force applied directly
  to each ball, so the balls slid while drawn arms rowed in the air. That is the
  "magic" motion.
- The prism mesh did not follow the arm's extension, so the nose detached and
  left a visible air gap.
- The old art constants were scaled for the retired 12.6 mm ball. When the ball
  grew to 25 mm the arms kept the old 43.65 mm length, so the module became a
  ball with stubs instead of the film spindle. The arms are now scaled with the
  ball: 86.6 mm tip to tip, 3.46 : 1 long to wide.
- The viewer ground plane sat 0.2 mm below the ball underside, adding a small
  visual gap. It now sits at the contact plane.
- The viewer now reads the actual MuJoCo arm direction for every frame; there is
  no procedural arm animation.

## The new single-module plant

`microbot_rl/single.py` builds the MuJoCo model and environment
(`SingleWalkEnv`). It has 18 observation values per module: goal error, heading,
planar and vertical velocity, yaw rate, ball height, four arm joint angles and
speeds, and time left. The action is 4 wide: right arm yaw/pitch targets and left
arm yaw/pitch targets. Action zero holds both arms at floor contact; positive
pitch lifts an arm; negative pitch presses it.

The plant also has a scripted baseline, `RowGait`: it lowers both arms for 8
ticks, rows for 30 ticks with the tips pressed 0.04 rad past floor contact
(about 23 mN per tip, below the ball weight so the ball stays down), lifts for 6
ticks, swings back for 22 ticks, and stops inside the 10 mm goal radius. Each
stroke length is chosen from the goal error in the observation.

`microbot_rl/train_single.py` trains PPO from scratch with no behaviour cloning.
The live checkpoint came from:

    PYTHONPATH=. .venv/bin/python -m microbot_rl.train_single --iters 350 --rollout 2048 --lr 5e-4 --out runs/single_walk_v3

That run took 716,800 environment steps (about 8 minutes on 4 CPU threads).
The retrain changed three things from the old hop-slide run: the capped press
above (0.05 rad), a progress reward that only pays in full while an arm tip is
on the floor (free gliding earns 0.15x), and an episode end with failure above
0.7 mm underside height. Snapshot selection on validation seeds 200-239 uses the
key (stance gate on all 40 seeds, reach, low error, few ticks). The selected
snapshot (iteration 350) was saved in half precision (tensor cast only, no extra
change; the half file was re-checked on fresh seeds) as
`checkpoints/single_walk_v3.pt`.

Measured results on the corrected single-module plant:

| Policy | Seeds | Reach goal | Mean goal error | Mean time, all runs | Max underside height | Arm contact |
|---|---|---|---|---|---|---|
| Scripted row | validation 200-239 | 38/40 | 9.9 mm | 215 ticks (1.79 s) | 0.12 mm | 62.7 ticks, 4.1 phases, 0.28 of run |
| Scripted row | fresh 400-499 | 94/100 | 10.0 mm | 222 ticks (1.85 s) | 0.12 mm | 65.5 ticks, 4.3 phases, 0.28 of run |
| PPO v3 (snapshot 350) | validation 200-239 | 40/40 | 9.15 mm | 60.3 ticks (0.50 s) | 0.21 mm | 46.9 ticks, 1 phase, 0.78 of run |
| PPO v3 (snapshot 350) | fresh 400-499 | 100/100 | 9.44 mm | 60.0 ticks (0.50 s) | 0.22 mm | 47.0 ticks, 1 phase, 0.78 of run |
| PPO v3 (snapshot 350) | app seed 3 | reached | 8.83 mm | 63 ticks (0.53 s) + 1.0 s settle | 0.065 mm | 167 of 183 frames |
| Retired PPO v2 (hop-slide) | fresh 400-499 | 100/100 | 8.58 mm | 24.7 ticks (0.21 s) | 2.15 mm | 7.7 ticks, 1.9 phases |

The grounded-row gate passed on 100/100 fresh seeds for PPO v3 and 100/100 for
the scripted row; the retired v2 policy fails it (3/40 on validation under the
capped press).

How the two live Walk policies differ:

- The scripted row lifts its arms every stroke: 4.1-4.3 contact phases per run
  and floor contact for 28% of the run. It cannot correct a sideways (Y) error,
  so it misses 6 of 100 fresh seeds.
- The PPO v3 policy steers in X and Y from the goal error and rows with the arms
  kept on the floor: the arm tips stay down (contact for 78% of the run, all
  pushes in one long contact phase), the yaw joint sweeps back and forth about
  5 times per goal (about 1.1 rad range), and the module moves steadily to the
  goal in 0.50 s with no hop or glide. Its max underside rise is 0.22 mm on 100
  fresh seeds (0.065 mm in the app rollout), against 0.12 mm for the scripted
  row and 2.15 mm for the retired hop-slide policy. It does not lift its arms
  between strokes, so the gate accepts it through the 35% contact-time rule
  rather than the 3-phase rule.
- No training or selection used the fresh seeds. The snapshot was selected on
  validation seeds 200-239 only, then measured once on seeds 400-499.
- The Walk app clip is 0.53 s of rowing plus a 1.0 s settle (arms lowered onto
  the floor at the goal), 1.52 s in total.

The browser scene at `runs/scenes/walk.json` contains the actual ball pose and
both actual arm directions from MuJoCo. The ball is drawn at
`z + height/2` with its underside at the floor; arms are drawn from the same
transform so there is no gap between ball, arm root and nose.

## Obstacle course task (posts and steps)

`microbot_rl/course.py` adds a second task on the same physical module. The
scene has two 20 mm square posts (35 mm tall) staggered on opposite sides of the
corridor, a 3 mm lower step and a 6 mm goal platform (two 3 mm risers in a row).
The module starts on flat floor at x = 0, weaves around both posts, climbs the
two steps and stops on the platform; the goal is 0.265 m from the start, about
3.3 times the Walk distance.

- **Controller:** a scripted waypoint gait, `CourseGait`, not a trained policy.
  It rows toward the next waypoint with a small left/right sweep difference to
  steer the yaw, turns in place with a pure yaw stroke (both arms sweep the same
  way), and uses a strong 0.30 rad arm press on the stairs. The course config
  allows up to 0.55 rad of press, because a press capped below the ball weight
  cannot climb even a 3 mm riser (the ball just stops at the step edge).
- **Result (seeds 3-12, 10 seeds):** 10/10 reach the goal, settled goal error
  5.1 mm, 760 ticks (6.3 s), 14.8 contact phases per run. Up to x = 165 mm
  (flat floor, before the climb press starts) the max underside rise is 0.10 mm;
  the climb itself lifts the module up to 13.6 mm as the arms press hard to
  mount each riser. After a 1 s settle tail the module rests on the 6 mm
  platform (last frame z = 6.0 mm).
- **Honest limit:** the course is a scripted demonstration of the same physical
  plant, not a PPO policy. PPO is trained for the flat-floor Walk task only; no
  course PPO was trained. The posts and steps are real MuJoCo collision boxes,
  the arms collide with them, and the viewer draws them from the scene file.
- **App clip:** 7.44 s (893 frames at 120 Hz, including the settle tail), so the
  Course button shows the full manoeuvre, climb and stop on the platform.

## Run it

From the repo root (any Python >= 3.10):

    python -m venv .venv
    .venv/bin/pip install -e .
    .venv/bin/python -m microbot_rl.app
    .venv/bin/python tools/serve.py --port 3000 --dir runs

Step 3 builds `runs/index.html`, `runs/tasks.json` and five scenes under
`runs/scenes/`; step 4 serves it.

The app is one page with five task buttons (keys 1-5): Walk plays the PPO
rollout (1.52 s including settle), Course 7.44 s, Bridge 7.12 s, Jump 8.03 s
and Gauntlet 22.58 s.  All five scenes reach their goals in the built app.
Each has an arm-contact indicator, a timeline and orbit controls. Nothing is
pre-rendered as video. three.js is not vendored: the build fetches three 0.160
once through `microbot_rl.deps` and verifies its sha256.

Check the three new tasks directly:

    PYTHONPATH=. .venv/bin/python -m microbot_rl.tasks

Rebuild the bench hardware CAD, STL files and checks:

    PYTHONPATH=. .venv/bin/python hardware/build_cad.py

Check the scripted baseline directly:

    PYTHONPATH=. .venv/bin/python - <<'PY'
    from microbot_rl.single import SingleWalkEnv, RowGait
    from microbot_rl.train_single import evaluate
    print(evaluate(SingleWalkEnv(), RowGait(), range(400, 500)))
    PY

The same page is published on GitHub Pages by `.github/workflows/pages.yml`: on
every push to `main` it installs the package, records the live rollout, copies
the page into a static site with `microbot_rl.pages` and deploys it. To preview
that build locally:

    .venv/bin/python -m microbot_rl.pages
    .venv/bin/python tools/serve.py --dir docs

The first command writes `docs/`; the second serves it.

## Legacy code and retired experiments

The old `WalkEnv`, `gait.py`, `scripted.py` and `env.py` multi-module code remain
in the tree as archive/reference only. The app and training entry point no longer
use them. The old block6 checkpoint was moved out of `checkpoints/` and is not
loaded or listed on the site. The retired 12.6 mm thruster draft is described in
`design/MODULE_SPEC.md` for history.

## Layout

- `microbot_rl/config.py` - configuration, including `SingleWalkConfig`
- `microbot_rl/single.py` - one-module physical MuJoCo plant, scripted row, scene export
- `microbot_rl/course.py` - obstacle course (posts + steps), scripted waypoint gait, course scene
- `microbot_rl/tasks.py` - Bridge, Jump and Gauntlet geometry, FineGait/JumpGait/GauntletGait, 10-seed gates, scene export
- `hardware/` - v0 tethered bench design: `build_cad.py`, `stl/` (8 files, generated locally or by CI), `preview.jpg`, `cad_report.json`, `bom.csv`, `WIRING.md`, `README.md`
- `design/PLAN.md` - 14-step planning record and decisions
- `design/TRAINING_TASKS.md` - 5 live tasks + 5 roadmap tasks, exact gates and limits
- `microbot_rl/train_single.py` - PPO training, stance gate and validation for the walker
- `microbot_rl/model.py`, `env.py`, `walk.py` - legacy multi-module plant (archive)
- `microbot_rl/policy.py`, `ppo.py`, `normalizer.py` - shared learning stack
- `microbot_rl/evaluate.py` - checkpoint loader and evaluation
- `microbot_rl/app.py` - builds the five-task app (Walk, Course, Bridge, Jump, Gauntlet) and its scenes
- `microbot_rl/render.py` - legacy 2D renderer and scene helpers
- `microbot_rl/web/` - index.html, app.css, app.js, stage.js (instanced viewer)
- `docs/` - local build of the static Pages site (CI builds its own copy)
- `.github/workflows/pages.yml` - records the rollout in CI and deploys Pages
- `design/MODULE_SPEC.md` - build baseline, stress test, prototype plan
- `checkpoints/single_walk_v3.pt` - live PPO policy for the Walk task (snapshot 350, 350 iterations, capped press, passes grounded-row gate on all validation and fresh seeds)
- `checkpoints/single_walk_v2.pt` - retired hop-slide PPO policy (snapshot 300 of the old run); kept for the record only
- `checkpoints/single_walk.pt` - retired PPO policy for the earlier short-arm shape

Apache-2.0.
