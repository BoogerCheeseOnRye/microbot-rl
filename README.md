# microbot-rl

Train a magnetically self-assembling microbot module in simulation: a MuJoCo
plant, PPO, checkpoints, rendered rollouts, an ONNX export, and a task-button
three.js app.

**Live 3D lab:** https://boogercheeseonrye.github.io/microbot-rl/ - open it in a
browser, press Walk, and watch the recorded ground rollout play in 3D.

**Status: the old multi-module block6 training is retired.** The live app now has
one task: Walk with one 25 mm module whose two arms are real hinged MuJoCo bodies.
The old block6 checkpoint and Assemble demo were removed from the app. The earlier
thruster/flight plant is also retired: this plant has no thrusters, no vertical
actuator and no lift force.

The live Walk recording uses a **PPO policy trained on the corrected 86.6 mm
arms** (`checkpoints/single_walk_v2.pt`, snapshot 300). It was selected on
validation seeds 200-239, then compared with the scripted row on fresh seeds
400-499: the PPO policy reaches the goal on 100/100 fresh seeds against 94/100
for the scripted row, so it is the live policy. The old PPO checkpoint
(`checkpoints/single_walk.pt`) was trained on the earlier short-arm shape
(21.8 mm reach) and is retired.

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
  gravity pulls it back at once. The live PPO policy pushes off once per run and
  rises at most 2.15 mm off the floor (1.68 mm in the live app rollout), then
  drops back and slides to the goal.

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

    PYTHONPATH=. .venv/bin/python -m microbot_rl.train_single --iters 450 --rollout 2048 --lr 5e-4 --out runs/single_walk_v2

That run took 921,600 environment steps (about 9.5 minutes on 4 CPU threads).
The validation-selected snapshot (iteration 300) was saved in half precision as
`checkpoints/single_walk_v2.pt` and checked again on the fresh seeds.

Measured results on the corrected single-module plant:

| Policy | Seeds | Reach goal | Mean goal error | Mean time, all runs | Max underside height |
|---|---|---|---|---|---|
| Scripted row | validation 200-239 | 38/40 | 9.9 mm | 215 ticks (1.79 s) | 0.12 mm |
| Scripted row | fresh 400-499 | 94/100 | 10.0 mm | 222 ticks (1.85 s) | 0.12 mm |
| PPO snapshot 300 | validation 200-239 | 40/40 | 8.4 mm | 24.2 ticks (0.20 s) | 2.15 mm |
| PPO snapshot 300 | fresh 400-499 | 100/100 | 8.6 mm | 24.7 ticks (0.21 s) | 2.15 mm |
| PPO snapshot 300 | app seed 3 | reached | 9.25 mm | 24 ticks (0.20 s) | 1.68 mm |

On the seeds it reaches, the scripted row averages 184 ticks (validation) and
189 ticks (fresh).

How the two policies differ:

- The scripted row keeps both tips pressing the floor and takes many short
  strokes. The ball stays down (0.12 mm max) but moves slowly and misses 6 of
  100 fresh seeds, mostly because the row pushes along +X only and cannot fix a
  sideways (Y) error.
- The PPO policy steers in X and Y from the goal error in its observation. In
  the recorded app rollout it pushes hard once with both arms, rises at most
  1.68 mm off the floor for about 7 ticks (0.06 s), falls back, and slides on
  the smooth ball shell to the goal in 0.20 s. It touches the floor with an arm
  in 7 of 24 frames. The 2.15 mm maximum rise on the 100 fresh seeds is a
  push-off bounce, not a held lift: no motor, thruster or external force acts on
  the ball, and gravity pulls it back each time. The ball still has no roll or
  tip motion.
- No training run was tuned on the fresh seeds. The snapshot was selected on
  validation seeds 200-239 only, then measured once on seeds 400-499.

The browser scene at `runs/scenes/walk.json` contains the actual ball pose and
both actual arm directions from MuJoCo. The ball is drawn at
`z + height/2` with its underside at the floor; arms are drawn from the same
transform so there is no gap between ball, arm root and nose.

## Run it

From the repo root (any Python >= 3.10):

    python -m venv .venv
    .venv/bin/pip install -e .
    .venv/bin/python -m microbot_rl.app
    .venv/bin/python tools/serve.py --port 3000 --dir runs

Step 3 builds `runs/index.html` and `runs/scenes/walk.json`; step 4 serves it.

The app is one page: the Walk button plays the recorded rollout live in the
browser with an arm-contact indicator, a timeline and orbit controls. Nothing is
pre-rendered as video. three.js is not vendored: the build fetches three 0.160
once through `microbot_rl.deps` and verifies its sha256.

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
- `microbot_rl/train_single.py` - PPO training and validation for the walker
- `microbot_rl/model.py`, `env.py`, `walk.py` - legacy multi-module plant (archive)
- `microbot_rl/policy.py`, `ppo.py`, `normalizer.py` - shared learning stack
- `microbot_rl/evaluate.py` - checkpoint loader and evaluation
- `microbot_rl/app.py` - builds the one-task app and its scene
- `microbot_rl/render.py` - legacy 2D renderer and scene helpers
- `microbot_rl/web/` - index.html, app.css, app.js, stage.js (instanced viewer)
- `docs/` - local build of the static Pages site (CI builds its own copy)
- `.github/workflows/pages.yml` - records the rollout in CI and deploys Pages
- `design/MODULE_SPEC.md` - build baseline, stress test, prototype plan
- `checkpoints/single_walk_v2.pt` - live PPO policy for the corrected 86.6 mm arms (snapshot 300, trained on 450 iterations)
- `checkpoints/single_walk.pt` - retired PPO policy for the earlier short-arm shape

Apache-2.0.
