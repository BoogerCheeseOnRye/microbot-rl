# microbot-rl

Train magnetically self-assembling microbot modules in simulation: a MuJoCo plant,
PPO, checkpoints, rendered rollouts, an ONNX export, and a task-button three.js app.

**Live 3D lab:** https://boogercheeseonrye.github.io/microbot-rl/ - open it in a browser,
press Walk, Stack or Assemble, and watch the recorded rollout play in 3D.

Six 30 mm shards start scattered around a target lattice. One shared policy drives
every module from its own local observations, and as pairs line up their magnetic
faces they latch, after which the group moves as one rigid structure.

Each shard is 30 mm x 30 mm x 12.6 mm, about 16 g, and has four degrees of freedom:
slide x, slide y, slide z and hinge yaw. It is solid against the floor and against
every other shard, it thrusts on all three axes, and it docks on six lattice faces.

## The module

The art follows the film's microbot and the printed model at
https://makerworld.com/en/models/64069-big-hero-6-hiro-s-bot-with-happy-angry-faces:
a plain ball in the middle, then on each side a rounded bulb seated in the ball
carrying a tapered octagonal prism with a rounded nose. The bot is 2.4:1 length to
width: ball diameter 12.6 mm, bulb 9 mm across, taper 9.6 mm across corners at its
base and 3.7 mm at the nose, arm tips at 14.8 mm. Everything stays inside the
30 mm x 12.6 mm collision cell.

The ball is a **joint**. The two arms are separate parts hung on it: each swivels
about the ball in two axes, yaw plus or minus 26 degrees and pitch plus or minus 14
degrees at full travel, and slides up to 3 mm out of its socket while the bulb
stays engaged in the ball, so it can move apart without detaching. A latched arm
retracts and locks, a free arm sits open. The collision body stays one cell, so
articulation can never make two bots clip.

Each docked group gets one face, like the printed heads: the lead bot of the group
wears a round yellow happy or red angry face disc on top of its ball. Single bots
stay plain black.

## Tasks

1. Assemble (block6): a flat structure on the floor.
2. Stack / assemble vertically (stack4, tower6): shards thrust up onto the cells
   above a finished row.
3. Walk (--task walk): a docked line releases its rear module, thrusts it over the
   body, sets it down in front and re-latches, one step at a time.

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
pre-rendered as video; the first load is about 150 kB compressed, three.js included.
three.js is not vendored: the build fetches three 0.160 once through
microbot_rl.deps and verifies its sha256.

The same page is published on GitHub Pages by `.github/workflows/pages.yml`: on
every push to `main` it installs the package, records the three rollouts, copies
the page into a static site with `microbot_rl.pages` (its three.js import points
at the matching CDN build) and deploys it. To preview that build locally:

    .venv/bin/python -m microbot_rl.pages
    .venv/bin/python tools/serve.py --dir docs

The first command writes `docs/`; the second serves it.

Without `runs/v2/block6b/best.pt` the Assemble button falls back to the scripted
assembler and says so in the app.

## What is simulated

- Thrust, not hover: the vertical channel is a fraction of a 2 g lift budget, so 0
  is thrusters off and the shard falls and rests on the floor, about 0.49 holds its
  weight, 1 climbs. Lift is cut 60 mm above a slot.
- Real contacts: box bodies, 240 Hz physics with a 120 Hz control tick, floor
  friction 0.20 and shard-on-shard 0.05 so a jam can slide out.
- A latched pair is a weld equality activated on latch, from the measured relative
  pose, so a lattice-exact dock stays lattice-exact under gravity.
- Contact masking per welded cluster lets welds and collisions coexist.
- Passive magnets: 0.12 N inside 14 mm of contact between lattice-adjacent pairs.
- Docking: six directions, 15 mm capture radius, 6 mm height, 17 degrees yaw.

Verified on the current plant by scripted probes rather than a learned policy: an
idle shard stays at -0.01 mm for 1.5 s; a shard thrust up and cut returns to -0.0
mm; two shards driven at each other stop at 29.94 mm centre distance instead of
overlapping; stack4 puts two shards on the floor at 0.0 mm and two on top at 12.5
mm; a placed tower6 holds 7/7 welds with 0.09 mm RMS after a second of gravity.

## Status, honestly

The plant is done; the policies are not. The best flat-assembly run (v2/block6b,
2500 iterations) reaches 0.37 mean docked and 43 mm RMS, a partial block. The
scripted stack, assemble and walk demos in the app are hand-written controllers on
the same physics, and they are also partial: walk docks 3/3 and travels about 30 mm
per cycle, while stack and assemble stop at 1/4 and 1/7. Retraining on this plant is
the open work.

## Layout

- `microbot_rl/config.py` - every mechanical number the sim assumes
- `microbot_rl/model.py` - MJCF generation
- `microbot_rl/env.py` - thrust, contacts, welds, magnets, reward, observations
- `microbot_rl/walk.py` - the walking task
- `microbot_rl/lattice.py` - target shapes as ASCII maps, adjacency, slot offsets
- `microbot_rl/policy.py`, `ppo.py`, `normalizer.py` - the learning stack
- `microbot_rl/train.py`, `evaluate.py`, `export_onnx.py` - train, measure, deploy
- `microbot_rl/render.py` - headless plan view plus the rollout JSON the app reads
- `microbot_rl/scripted.py`, `gait.py` - the scripted demos
- `microbot_rl/app.py`, `deps.py`, `pages.py` - build the app, fetch three.js, build `docs/` for GitHub Pages
- `microbot_rl/web/` - index.html, app.css, app.js, stage.js
- `docs/` - local build of the static Pages site (CI builds its own copy)
- `.github/workflows/pages.yml` - records the rollouts in CI and deploys Pages
- `design/MODULE_SPEC.md` - the physical module this sim implies (CAD/PCB handover)

Apache-2.0.
