# microbot-rl

Train magnetically self-assembling microbot modules in simulation: a MuJoCo plant,
PPO, checkpoints, rendered rollouts, an ONNX export, and a task-button three.js app.

**Live 3D lab:** https://boogercheeseonrye.github.io/microbot-rl/ - open it in a
browser, press Walk, Stack or Assemble, and watch the recorded rollout play in 3D.

A swarm of 25 mm ball modules starts scattered around a target lattice. One shared
policy can drive every module from its own fixed-size local observations, and as two
balls touch their keyed faces they latch into a weld, after which the group moves as
one rigid structure. Any shape made of face-connected voxels on the lattice can be
the target, not just the presets.

**Build baseline: 25 mm ball, ~12.3 g, 196 mN thrust, EPM latches.** The first
12.6 mm / 1.5 g / 45 mN flying draft is retired: it could not fit thrusters,
cell, magnets, PCB and arms, and its 43.65 mm arms could not pack at 12.6 mm
pitch. See `design/MODULE_SPEC.md` for the stress test, show-stoppers, measured
prototype gates and the rejected numbers.

Each module is a **central ball** of diameter 25 mm with four degrees of freedom:
slide x, slide y, slide z and hinge yaw. The ball is the connector and the collision
shape, so two docked balls touch at exactly one pitch (25 mm) in x, y and z and can
latch in up to six directions (+/-x, +/-y, +/-z). The plant has real thrust, real
contacts, passive capture magnets, a keyed funnel, EPM latches with finite hold
strength, rotor spin-up lag, sensor noise and an EPM release pulse.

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

The arms are **film art, not a buildable mechanism in the sim**. They are drawn on
the viewer and slide visually, but the collision body is the ball. The hardware
design requires fold-flat or telescoping arms that fit inside the ball envelope
when stowed: a rigid arm on a 25 mm ball reaches 43 mm from the centre and passes
through any neighbour ball along its axis. A module with a latched neighbour along
one arm's axis hides/stows that arm in the viewer so dense blocks pack ball to ball.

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
  or thousands. Arms flap up and down and pump in and out during motion,
  including while airborne. Up to 128 modules arms hide from an exact 3D
  arm-vs-ball test of the tilted pose; for larger swarms a 3D spatial-hash
  proximity rule hides both arms whenever any other ball centre is within the
  2.618 x size maximum arm reach, keeping the same no-intersection guarantee
  without a per-pair arm test.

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

1. Assemble (block6): a 2x3 block of balls on the floor.
2. Stack / assemble vertically (stack4, tower6, pyramid6): balls thrust up and dock
   ball on ball in the layer above.
3. Walk (`--task walk`): a welded line releases its rear module with an EPM pulse,
   thrusts it over the body, sets it down in front and re-latches along the line
   axis, one step at a time, until its centroid reaches the goal.

## Run it

From the repo root (any Python >= 3.10):

    python -m venv .venv
    .venv/bin/pip install -e .
    .venv/bin/python -m microbot_rl.train --shape block6 --iters 300
    .venv/bin/python -m microbot_rl.app
    .venv/bin/python tools/serve.py --port 3000 --dir runs

Step 4 builds runs/index.html; step 5 serves it, gzipped.

The app is one page: task buttons (walk, stack, assemble) play the recorded rollout
live in the browser with a dock counter, a timeline and orbit controls. Nothing is
pre-rendered as video. three.js is not vendored: the build fetches three 0.160 once
through `microbot_rl.deps` and verifies its sha256.

The same page is published on GitHub Pages by `.github/workflows/pages.yml`: on
every push to `main` it installs the package, records the three rollouts, copies
the page into a static site with `microbot_rl.pages` (its three.js import points
at the matching CDN build) and deploys it. To preview that build locally:

    .venv/bin/python -m microbot_rl.pages
    .venv/bin/python tools/serve.py --dir docs

The first command writes `docs/`; the second serves it.

The Assemble button uses `checkpoints/block6_25mm.pt` (stored in the repo as 17
binary pieces `checkpoints/block6_25mm.pt.part-*`, stitched by the app when the
full file is absent) only if it loads on the current plant, **and** forms the
shape on probe seeds 7 and 0 within 1200 steps; otherwise it falls back to the
scripted assembler and says so in the app.
That checkpoint is a PPO policy trained on the 25 mm plant for `block6`: a
behavior-cloning warm start from a local target-seeking controller (breakaway
push, yaw breakaway, fly-over), then 80 PPO iterations (40,960 steps, lr 1e-5,
gamma 0.995, success-weighted reward). The final PPO iterate ends training with
1.00 stochastic success, 0.3 mm mean RMS and KL ~0; deterministic evaluation is
40/40 on seeds 0-19 and 100-119, and 97/100 on held-out seeds 100-199 (117/120
unique seeds formed, 0.24 mm mean RMS on the validation set; the app seed 7
rollout docks 7/7 at 0.19 mm RMS). Pure PPO from scratch did not reach a reliable
policy within the CPU budget, and the old 12.6 mm checkpoint is stale and not
used.

## What is simulated

- **Mass and size**: 25 mm ball, 12.27 g (sphere 8.18 cm³ at 1500 kg/m³);
  pitch 25 mm in x, y and z.
- **Thrust**: 196 mN budget (16 m/s², 1.6 g) with a 40 ms first-order rotor lag;
  planar 6 m/s² authority, vertical 16 m/s² total (6.2 m/s² net climb at full),
  yaw 150 rad/s²; planar and vertical pull share one 3D force budget and `a_z` is
  never negative. Vertical motion is a thrust force, not a hover; lift is cut
  2.5 pitches above a slot.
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
- **EPM release**: the Walk task opens one latch with a 30 ms, 0.08 J pulse,
  with a short grace timer before that face can latch again.
- **Sensor noise**: 0.15 mm position and 0.2° yaw on the own and neighbour
  observation terms. This assumes an external motion-capture lab; onboard-only
  hardware needs a different observation (see `design/MODULE_SPEC.md`).
- **No teleport snap**: magnets, keyed funnel and contacts bring the balls
  together; the latch only freezes the pose physics reached.

Verified locally on the current 25 mm plant (scripted assembler, no snap):
block6, stack4 (2x2, two layers), pyramid6, cube8 (2x2x2) and tee5 each form on
all 250 seeds tested (seeds 0-249, 1250/1250 runs), with 0.09-1.54 mm RMS,
315-802 steps, and 0 broken welds. Pair, line4, stair6, wall7 and tower6 also
form on 20/20 seeds each (0.09-1.12 mm RMS). The app's seed 7 rollouts after the
25 mm PPO build: block6 uses the learned PPO policy and docks 7/7 with 0.19 mm
RMS and `formed` true (10.0 s, 1200 steps); stack4 4/4 with 0.25 mm RMS; the
walk gait moves the line centroid from 80 mm to 5.6 mm from the goal in 5.52 s,
relatches 3 of 3 welds and uses three EPM pulses (0.24 J total), `formed` true.
The exported scene records per-frame actions so the viewer draws thruster jets
from the same commands the physics applied; arms are film art and flap up/down
and slide in/out while a module moves, including while airborne. An arm hides
only when its drawn tilted shape (bulb, taper, nose and seam) would touch
another ball, grounded or not. The check runs against the actual 3D ball centres
on every frame; in the Walk, Assemble and Stack rollouts no visible arm
intersects a ball.

## Status, honestly

The plant, art, arbitrary-lattice and intent layers are in place on the 25 mm
baseline. **The `block6` Assemble policy is trained on this plant**
(`checkpoints/block6_25mm.pt`, PPO fine-tuned after behavior-cloning warm start)
and wired behind the quality gate; it forms 117/120 evaluated seeds, and the app
still falls back to the scripted assembler if the checkpoint is missing or fails
its two probe seeds. The stack and walk demos remain scripted and complete their
structures and relatch all welds. The viewer now shows cyan thruster jets from
the recorded actions and flaps the film-art arms during motion, hiding an arm
when its drawn pose would touch another ball; the plant itself still has no arm
collisions (arms are presentation only, fold-flat in hardware). The current observation still assumes external
motion capture; an onboard-only swarm is not solved.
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
