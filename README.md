# microbot-rl

Train magnetically self-assembling microbot modules in simulation: a MuJoCo plant,
PPO, checkpoints, rendered rollouts, an ONNX export, and a task-button three.js app.

**Live 3D lab:** https://boogercheeseonrye.github.io/microbot-rl/ - open it in a
browser, press Walk or Assemble, and watch the recorded ground rollout play in 3D.

A swarm of 25 mm ball modules starts scattered around a target lattice. One shared
policy can drive every module from its own fixed-size local observations, and as two
balls touch their keyed faces they latch into a weld, after which the group moves as
one rigid structure. Any shape made of face-connected voxels on the lattice can be
the target, not just the presets.

**Build baseline: 25 mm ball, ~12.3 g, ground-only arm traction, EPM latches.**
The earlier thruster/flight plant is retired: modules have no vertical thrust and
no hover. They drive on the floor with arm traction, so every live rollout stays
on the ground. See `design/MODULE_SPEC.md` for the stress test, show-stoppers,
measured prototype gates and the rejected numbers.

Each module is a **central ball** of diameter 25 mm with four degrees of freedom:
slide x, slide y, slide z and hinge yaw. The ball is the connector and the collision
shape, so two docked balls touch at exactly one pitch (25 mm) in x, y and z and can
latch in up to six directions (+/-x, +/-y, +/-z). The plant has real contacts,
passive capture magnets, a keyed funnel, EPM latches with finite hold strength,
sensor noise and an EPM release pulse. Vertical motion is gravity only: the z
action is ignored and the arm force is zero above the floor-contact tolerance.

## The module and the arms

The art follows the film's microbot and the printed model at
https://makerworld.com/en/models/64069-big-hero-6-hiro-s-bot-with-happy-angry-faces:
a plain central ball, then two arms on opposite sides of the ball, at 90 degrees to
the +/-X docking faces. Proportions, in ball diameters:

- ball diameter 25 mm (the pitch and the collision shape),
- bulb 9 mm across at 6.45 mm from the centre (scales with ball size),
- octagonal taper from 9.6 mm across corners at 8.1 mm to 3.7 mm at the tip,
- film arm tips at 21.83 mm: 43.65 mm tip to tip, **3.46 : 1 length to width** like
  the print.

The arms are the **ground traction actuator** in this baseline: in the physics
they are a planar arm-traction abstraction (only active while the ball is
grounded), not separate articulated MuJoCo bodies. In the viewer they slope down
to the floor and row there like oars, with the tips kept at floor height. The
collision body is still the ball, and a module with a latched neighbour along one
arm's axis hides/stows that arm so dense blocks pack ball to ball.

## Swarm scale and any shape

- **Any lattice**: `Lattice` accepts ASCII rows (one layer) or a list of layers
  directly, or `register_shape(name, layers)` to add a named one. Presets include
  `block6`, `tee5`, `stair6`, `wall7`, `stack4`, `pyramid6`, `tower6`, `cube8`.
- **Linear model cost**: welds are allocated per lattice link (O(n)), not per body
  pair, and are bound to module pairs at reset. Contacts stay on for every pair.
  There is no per-cluster contact mask and no group cap.
- **Fixed observation for any n**: 53 floats per module: 11 own terms (slot error,
  heading, velocity, yaw rate, time left, dock fraction) plus the 7 nearest other
  modules (relative position, relative heading, latched flag). No all-pairs term,
  so a policy sees the same shape for 4 or 4000 modules.
- **Viewer for massive swarms**: `web/stage.js` draws every part with six
  `InstancedMesh`es (ball, bulb, prism, nose, seam, shadow). Draw calls stay
  constant and frame cost grows linearly with n; one code path covers 4 modules
  or thousands. Arms sweep fore/aft on the floor, rowing with the commanded
  motion. Up to 128 modules arms hide from an exact 3D arm-vs-ball test of the
  swept pose; for larger swarms a 3D spatial-hash proximity rule hides both arms
  whenever any other ball centre is within the 2.618 x size maximum arm reach,
  keeping the same no-intersection guarantee without a per-pair arm test.

## Brain-computer interface / swarm intent

A BCI should not command thousands of thrusters. `microbot_rl/intent.py` is the
adapter between a decoded intent and the plant:

- `SwarmIntent`: mode (`idle`, `shape`, `goto`), shape (name or ASCII), origin,
  yaw, goal, decoder confidence and throttle.
- `from_bci(vec)` maps a normalised decoder vector `(x, y, shape index, confidence)`
  to an intent; below the confidence gate the swarm holds still. Replace this one
  function when the headset and electrode map exist.
- `apply_intent(env, intent)` retargets an env to any shape with the same module
  count (and no more links than the model has weld slots) without rebuilding the
  MuJoCo model, placing it at the intent's origin and yaw.
- `IntentCommander` runs one intent at a time: retargets, picks the low-level
  controller (`Sequencer` for shapes, a supplied policy for `goto`), gates actions
  by throttle and returns the per-module action array.

## Tasks

1. Walk (`--task walk`): a welded line of four modules rows its arms on the floor
   and crawls its centroid to the goal. No release, no thrust, no lift.
2. Assemble (block6): a 2x3 block of balls on the floor, driven by the ground-only
   PPO policy (or the scripted ground crawler if the checkpoint fails its probes).

The Stack demo is not in the app: two-layer stacking needs a lift mechanism, and
this ground-only arm plant has no vertical actuation. The legacy thruster code
and vertical shapes remain behind `EnvConfig(arm_drive=False)` for old tests and
future arm-lift work.

## Run it

From the repo root (any Python >= 3.10):

    python -m venv .venv
    .venv/bin/pip install -e .
    .venv/bin/python -m microbot_rl.train --shape block6 --iters 300
    .venv/bin/python -m microbot_rl.app
    .venv/bin/python tools/serve.py --port 3000 --dir runs

Step 4 builds runs/index.html; step 5 serves it, gzipped.

The app is one page: task buttons (walk, assemble) play the recorded rollout
live in the browser with a dock counter, a timeline and orbit controls. Nothing is
pre-rendered as video. three.js is not vendored: the build fetches three 0.160 once
through `microbot_rl.deps` and verifies its sha256.

The same page is published on GitHub Pages by `.github/workflows/pages.yml`: on
every push to `main` it installs the package, records the two live rollouts, copies
the page into a static site with `microbot_rl.pages` (its three.js import points
at the matching CDN build) and deploys it. To preview that build locally:

    .venv/bin/python -m microbot_rl.pages
    .venv/bin/python tools/serve.py --dir docs

The first command writes `docs/`; the second serves it.

The Assemble button uses `checkpoints/block6_25mm.pt` (stored in the repo as
binary pieces `checkpoints/block6_25mm.pt.part-*`, stitched by the app when the
full file is absent) only if it loads on the current plant, **and** forms the
shape on probe seeds 7 and 0 within 1200 steps; otherwise it falls back to the
scripted ground crawler and says so in the app.
That checkpoint is a ground-only PPO policy for `block6`. It starts from a
128-unit behavior-cloning warm start of a local all-module version of the
`GroundSequencer` drive law, with local avoidance of observed neighbours. The
clone formed 25/40 validation seeds (200-239). A low-noise PPO fine-tune
(120 iterations; value head isolated from the policy body) produced snapshot 80,
which formed 29/40 validation seeds and passes both app probes (seeds 7 and 0)
at about 0.2-0.3 mm mean RMS. On fresh held-out seeds 400-499 it forms 75/100
blocks, against 67/100 for the previous checkpoint, with mean RMS 4.01 mm versus
6.31 mm and maximum underside height 0.15 mm. Across held-out seeds 100-199,
300-399 and 400-499 it forms 217/300 versus 210/300 for the previous checkpoint.
A longer PPO fine-tune (300 more iterations) did not beat snapshot 80 on
validation and was not adopted. Arms remain a planar traction abstraction; there
is no vertical thrust and no flight.

## What is simulated

- **Mass and size**: 25 mm ball, 12.27 g (sphere 8.18 cm³ at 1500 kg/m³);
  pitch 25 mm in x, y and z.
- **Actuation**: ground-only planar arm traction with 6 m/s² authority and
  150 rad/s² yaw; no vertical thrust and no lift. Arm force is applied only while
  the ball underside is within 2 mm of the floor; the z action is ignored and
  gravity holds every module down.
- **Real contacts**: sphere bodies (the ball), 240 Hz physics with a 120 Hz control
  tick, floor friction 0.20 and smooth shell friction 0.08.
- **Passive capture magnets**: up to 0.060 N (60 mN), mutual, pulling a pair
  toward its docked register inside 4 mm; the pull fades to zero at 4 mm and
  becomes a spring inside 1.5 mm. It is weaker than the floor friction of a 2-ball
  cluster, so it cannot drag a welded cluster, but strong enough to move one free
  module. Eddy drag 0.010 N s/m.
- **Keyed funnel**: inside 1 mm and 4° the face magnets pull the pair in and a
  keyed yaw torque (0.3 mN·m at the funnel edge, damped at 5×10⁻⁵ N·m·s/rad)
  turns it into yaw register. The EPM latch fires only when seated inside 0.4 mm,
  0.7° yaw and 1.0 mm height, so the weld freezes a seated pose.
- **EPM latches**: finite hold strength of 1.0 N force and 8 mN·m bending/peel
  load per face (0.4 N shear); the sim breaks any weld whose constraint load
  exceeds those limits. This is what lets a 12.3 g module carry a 2×2×2 cube
  and limits cluster acceleration, instead of an infinite rigid weld.
- **Loop-closing links** (both balls already in one welded cluster) latch by
  contact with the small bend the welds built in: up to 1.6 mm radial gap,
  2.0 mm sideways, 1.0 mm height and 2.3° yaw.
- **EPM release**: the release channel and pulse model remain in `WalkEnv` for
  API compatibility with old checkpoints, but the live ground crawl does not use
  them; all four modules row as one welded line.
- **Sensor noise**: 0.15 mm position and 0.2° yaw on the own and neighbour
  observation terms. This assumes an external motion-capture lab; onboard-only
  hardware needs a different observation (see `design/MODULE_SPEC.md`).
- **No teleport snap**: magnets, keyed funnel and contacts bring the balls
  together; the latch only freezes the pose physics reached.

Verified locally on the current 25 mm ground-only plant (arm crawl, no snap):
the app seed 7 Walk rollout moves the welded line to the goal in 1.73 s (207
steps), docked 3/3, `formed` true; the Assemble rollout uses the PPO checkpoint,
docks 7/7 at 0.25 mm RMS, `formed` true over 10.0 s (1200 steps). Across every
recorded frame the maximum module underside height is 0.02 mm for Walk and
0.07 mm for Assemble, and every exported frame has z present; there is no lift,
hover or airborne phase. The viewer draws no thruster jets. Arms slope down to
the floor and row fore/aft; the tip lowest point stays within ~0.15-7.7 mm of
the floor as arms extend/retract. An arm hides when its swept drawn shape (bulb,
taper, nose and seam) would touch another ball. The exact 3D check runs against
the actual ball centres every frame; in the Walk and Assemble rollouts a
simulation of that exact hiding logic found 0 visible arm-ball intersections
(every frame and every second frame). The earlier Stack and vertical assembly
claims were for the old thruster plant and do not apply to this ground build.

## Status, honestly

The live plant is ground-only: arms are a planar traction abstraction (not
separate articulated MuJoCo bodies), there is no vertical thrust/hover, and the
viewer shows no jets. Walk is scripted arm crawl; Assemble uses the adopted
ground-plant PPO checkpoint and passes its two app probes. That checkpoint was
selected only on validation seeds 200-239; on fresh held-out seeds 400-499 it
forms 75/100 blocks versus 67/100 for the previous checkpoint. The Stack demo is
removed from the app because stacking needs a lift mechanism this plant does not
have. The current observation still assumes external motion capture; an
onboard-only swarm is not solved.
See `design/MODULE_SPEC.md` for what is realistic at this scale, what is not,
and the 2-10 module prototype plan that can falsify the remaining numbers.

## Layout

- `microbot_rl/config.py` - every mechanical number the sim assumes (25 mm baseline)
- `microbot_rl/model.py` - MJCF generation (25 mm spheres, O(n) weld slots)
- `microbot_rl/env.py` - thrust, rotor lag, contacts, welds, magnets, funnel, reward, observations
- `microbot_rl/walk.py` - the walking task (EPM release, line-axis docking)
- `microbot_rl/lattice.py` - target shapes as ASCII maps or layers, adjacency, slot offsets
- `microbot_rl/intent.py` - BCI / swarm-intent layer: intent record, decoder adapter, retargeting
- `microbot_rl/policy.py`, `ppo.py`, `normalizer.py` - the learning stack
- `microbot_rl/train.py`, `evaluate.py`, `export_onnx.py` - train, measure, deploy
- `microbot_rl/render.py` - headless plan view plus the rollout JSON the app reads
- `microbot_rl/scripted.py`, `gait.py` - the scripted demos
- `microbot_rl/app.py`, `deps.py`, `pages.py` - build the app, fetch three.js, build `docs/` for GitHub Pages
- `microbot_rl/web/` - index.html, app.css, app.js, stage.js (instanced viewer)
- `docs/` - local build of the static Pages site (CI builds its own copy)
- `.github/workflows/pages.yml` - records the rollouts in CI and deploys Pages
- `design/MODULE_SPEC.md` - build baseline, stress test, prototype plan

Apache-2.0.
