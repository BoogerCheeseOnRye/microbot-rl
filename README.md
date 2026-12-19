# microbot-rl

Train magnetically self-assembling microbot modules in simulation: a MuJoCo plant,
PPO, checkpoints, rendered rollouts, an ONNX export, and a task-button three.js app.

**Live 3D lab:** https://boogercheeseonrye.github.io/microbot-rl/ - open it in a browser,
press Walk, Stack or Assemble, and watch the recorded rollout play in 3D.

A swarm of 12.6 mm ball modules starts scattered around a target lattice. One shared
policy can drive every module from its own fixed-size local observations, and as two
balls touch their faces they latch into a weld, after which the group moves as one
rigid structure. Any shape made of face-connected voxels on the lattice can be the
target, not just the presets.

Each module is a **central ball** of diameter 12.6 mm with four degrees of freedom:
slide x, slide y, slide z and hinge yaw. The ball is the connector and the collision
shape, so two docked balls touch at exactly one pitch (12.6 mm) in x, y and z and can
latch in up to six directions (+/-x, +/-y, +/-z).

## The module

The art follows the film's microbot and the printed model at
https://makerworld.com/en/models/64069-big-hero-6-hiro-s-bot-with-happy-angry-faces:
a plain central ball, then two arms on opposite sides of the ball, at 90 degrees to
the +-X docking faces. Each arm is a rounded bulb seated in the ball, carrying a
tapered octagonal prism with a rounded nose. Proportions, in ball diameters:

- ball diameter 12.6 mm (the pitch and the collision shape),
- bulb 9 mm across at 6.45 mm from the centre,
- octagonal taper from 9.6 mm across corners at 8.1 mm to 3.7 mm at the tip,
- arm tips at 21.83 mm: 43.65 mm tip to tip, **3.46 : 1 length to width** like the
  print, and 50% longer reach than the earlier 30 mm shard art (which stopped at
  14.8 mm per side, 2.4 : 1).

The arms are art: the physics body is the ball. They are drawn as a separate part on
the ball joint and slide up to 3 mm out of the socket while the bulb stays seated. A
free module keeps its arms open; a moving one extends them; a docked module locks
them in. When a module has a **latched neighbour along one arm's axis** (+-local Y),
that arm stows: it retracts into the ball, so dense 2D walls and blocks pack ball to
ball with no arm passing through a neighbour. Blocks keep only their outward arms,
chains and towers keep theirs out.

Each docked group gets one face, like the printed heads: the lead bot of the group
wears a round yellow happy or red angry face disc on top of its ball. Single bots
stay plain black.

## Swarm scale and any shape

- **Any lattice**: `Lattice` accepts ASCII rows (one layer) or a list of layers
  directly, or `register_shape(name, layers)` to add a named one. Presets include
  `block6`, `tee5`, `stair6`, `wall7`, `stack4`, `pyramid6`, `tower6`, `cube8`.
- **Linear model cost**: welds are allocated per lattice link (O(n)), not per body
  pair, and are bound to module pairs at reset. Contacts stay on for every pair;
  a welded pair's balls touch at zero penetration so contact and weld agree. There
  is no per-cluster contact mask and no group cap.
- **Fixed observation for any n**: 53 floats per module: 11 own terms (slot error,
  heading, velocity, yaw rate, time left, dock fraction) plus the 7 nearest other
  modules (relative position, relative heading, latched flag). No all-pairs term, so
  a policy sees the same shape for 4 or 4000 modules.
- **Viewer for massive swarms**: `web/stage.js` draws every part with six
  `InstancedMesh`es (ball, bulb, prism, nose, seam, shadow) plus a small pool of
  face discs. Draw calls stay constant and frame cost grows linearly with n; one
  code path covers 4 modules or thousands.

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
3. Walk (`--task walk`): a welded line releases its rear module, thrusts it over the
   body, sets it down in front and re-latches, one step at a time, until its
   centroid reaches the goal.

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

The Assemble button uses `runs/v2/block6b/best.pt` if it exists **and** loads on the
current plant; otherwise (missing torch, missing file, or a checkpoint trained on
the old 30 mm shard plant) it falls back to the scripted assembler and says so in
the app.

## What is simulated

- Thrust, not hover: the vertical channel is a fraction of a 2 g lift budget, so 0
  is thrusters off and the module falls and rests on the floor or the ball below
  it, about 0.49 holds its weight, 1 climbs. Lift is cut 60 mm above a slot.
- Real contacts: sphere bodies (the ball), 240 Hz physics with a 120 Hz control
  tick, floor friction 0.20 and ball-on-ball 0.05 so a graze slides out.
- A latched pair is a weld equality activated on latch, from the measured relative
  pose, so a lattice-exact dock stays lattice-exact under gravity.
- Passive magnets: 0.010 N on approach inside 6 mm beyond contact between
  lattice-adjacent pairs at the same height.
- Docking: six directions, 5.5 mm capture radius, 4 mm height, 20 degrees yaw.
- Mass: 1.5 g per 12.6 mm ball at density 1400 kg/m^3 (arms are visual).

Verified locally on the current plant (scripted probes, not a learned policy):
block6 docks 7/7 with 1.8 mm RMS and `formed` true; stack4 (2x2, two layers) docks
4/4 with 1.8 mm RMS and `formed` true; pyramid6 docks 4/4 with 1.8 mm RMS; the walk
gait moves the line's centroid from 60 mm to 19.9 mm from the goal (`formed` true)
with 2 of 3 welds re-latched; the 12.6 mm ball schema builds and steps for 32-module
custom shapes; dynamic weld binding works in MuJoCo 4.2.

## Status, honestly

The plant, the art, the arbitrary-lattice and intent layers are in place; the
learned policy is not retrained yet. The old v2/block6b checkpoint was trained on
the 30 mm shard plant and does not load against the new 12.6 mm ball plant (different
geometry, new 53-float local observation), so the app falls back to the scripted
assembler for Assemble. The scripted stack and assemble demos now complete their
structures; the scripted walk reaches the goal threshold but re-latches 2 of 3
welds. Retraining PPO on the new plant is the open work.

## Layout

- `microbot_rl/config.py` - every mechanical number the sim assumes
- `microbot_rl/model.py` - MJCF generation (12.6 mm spheres, O(n) weld slots)
- `microbot_rl/env.py` - thrust, contacts, welds, magnets, reward, local observations
- `microbot_rl/walk.py` - the walking task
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
- `design/MODULE_SPEC.md` - the physical module this sim implies (CAD/PCB handover)

Apache-2.0.
