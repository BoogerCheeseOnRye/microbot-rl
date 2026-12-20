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

## One module, physical arms, floor contact only

The module is a 25 mm ball with two hinged arms on opposite sides. It starts on
the floor under gravity. Every move comes from the arm tips pushing on the floor;
no force is applied directly to the ball, and the only actuators are the four arm
joint servos (yaw and pitch for each arm).

- **Ball:** 25 mm sphere, 11.3 g core plus two 0.5 g arms (12.3 g total). The
  smooth ball shell has floor friction 0.08.
- **Arms:** two rigid arms, 21.825 mm from the ball centre to each tip (43.65 mm
  tip to tip, matching the design spec), capsule collision radius 2.5 mm, rubber
  tip friction 1.2.
- **Joints:** each arm has a yaw hinge (+/-1.4 rad) to row fore and aft and a
  pitch hinge (-0.9 to +0.7 rad) to lower the tip onto the floor and lift it for
  recovery. Position servos are torque-limited (1.5 mN·m yaw, 0.4 mN·m pitch).
- **Grounding:** the ball has slide x, y, z and hinge yaw joints. Gravity holds it
  on the floor; its underside rests at about -0.04 to -0.16 mm (tiny solver
  compliance). The ball does not roll or tip in this plant; that limitation is
  stated here, not hidden.
- **No levitation mechanism:** there is no vertical motor, no thruster and no
  external force. A quick rowing stroke can bounce the ball by a small amount;
  gravity pulls it back at once.

## What was wrong in the old live page

- The old arms were only visual. Traction was a horizontal force applied directly
  to each ball, so the balls slid while drawn arms rowed in the air. That is the
  "magic" motion.
- The prism mesh did not follow the arm's extension, so the nose detached and
  left a visible air gap.
- The old art constants were scaled for the retired 12.6 mm ball (2x the 25 mm
  design dimensions). The 3D model now uses the 43.65 mm tip-to-tip design.
- The viewer ground plane sat 0.2 mm below the ball underside, adding a small
  visual gap. It now sits at the contact plane.
- The viewer now reads the actual MuJoCo arm direction for every frame; there is
  no procedural arm animation.

## The new single-module plant

`microbot_rl/single.py` builds the MuJoCo model and environment
(`SingleWalkEnv`). It has 18 observation values per module: goal error, heading,
planar and vertical velocity, yaw rate, ball height, four arm joint angles and
speeds, and time left. The action is 4 wide: right arm yaw/pitch targets and left
arm yaw/pitch targets. Action zero keeps both arms on the floor; positive pitch
lifts an arm; negative pitch presses it.

`microbot_rl/train_single.py` trains PPO from scratch with no behaviour cloning:

    PYTHONPATH=. .venv/bin/python -m microbot_rl.train_single --iters 320 --rollout 2048 --lr 5e-4

The selected policy is `checkpoints/single_walk.pt` (PPO snapshot iteration 300,
chosen on validation seeds 200-239; fresh held-out seeds 400-499 were not used
for selection). The checkpoint stores arm weights in half precision to keep the
file small; `load_policy` loads them back into the float32 network.

Measured results on the current single-module plant:

- **Validation seeds 200-239:** 40/40 reach the 80 mm goal; mean final goal error
  9.5 mm; mean time 113.6 control ticks (0.95 s); maximum underside height
  1.17 mm during rowing (brief bounce, no sustained lift).
- **Fresh held-out seeds 400-499:** 98/100 reach the goal; mean final goal error
  9.8 mm; mean time 124.8 ticks (1.04 s); maximum underside height 1.20 mm.
- **App probe seeds 3, 0 and 7:** all reach the goal.
- **App rollout (seed 3):** about 9.5 mm final goal error in 0.92 s; maximum
  underside height 0.65 mm; recorded frames include arm-floor contact.
- **Scripted physical row (sanity baseline):** 38/40 validation seeds reach the
  goal; mean time 435 ticks; maximum underside height 0.23 mm.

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

Check the policy directly:

    PYTHONPATH=. .venv/bin/python - <<'PY'
    from microbot_rl.single import SingleWalkEnv
    from microbot_rl.evaluate import load_policy
    from microbot_rl.train_single import evaluate, make_policy_fn
    env = SingleWalkEnv()
    net, norm, _ = load_policy("checkpoints/single_walk.pt")
    print(evaluate(env, make_policy_fn(net, norm), range(400, 500)))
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
- `checkpoints/single_walk.pt` - selected single-module PPO policy

Apache-2.0.
