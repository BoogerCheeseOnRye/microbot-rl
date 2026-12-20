# Microbot module — build baseline, stress test, and prototype plan

> **Update: live plant is a one-module physical-arm walker.** The old multi-module
> block6 ground retrain and its Assemble demo are retired and removed from the
> app. The live task is Walk with one 25 mm module: two hinged arms are real
> MuJoCo bodies on yaw and pitch joints, and the only actuators are the four arm
> servos. The ball rests on the floor under gravity; no force is applied directly
> to it and there is no vertical actuator, thruster or lift force. The arm art is
> corrected to the film microbot spindle at 25 mm ball size: 86.6 mm tip to tip,
> 3.46 : 1 long to wide. The viewer reads the actual MuJoCo arm directions and
> the mesh follows the capsule, so no part floats or detaches. The core keeps
> slide x/y/z and hinge yaw (4 DOF) and does not roll or tip in this plant. The
> live Walk recording uses the PPO policy `checkpoints/single_walk_v3.pt`,
> retrained on the corrected 86.6 mm arms with a capped arm press (0.05 rad max,
> about 24 mN per tip, below the ball weight so the arms cannot lift the ball).
> Snapshot 350 was selected on validation seeds 200-239 with a grounded-row gate
> (max underside height <= 0.35 mm, repeated arm-floor contact) and it passes the
> gate on all 40 validation seeds and all 100 fresh seeds 400-499. On fresh seeds
> it reaches the goal 100/100 against 94/100 for the scripted row, with max
> underside rise 0.22 mm (scripted 0.12 mm) and an arm tip on the floor for 78%
> of each run. The old PPO `single_walk_v2.pt`, which hopped up to 2.15 mm and
> glided, is retired. The app also has a scripted Course task (two posts, two
> 3 mm steps, 6 mm platform) on the same plant; it is not a trained policy and it
> uses a separate config with stronger press (0.55 rad limit) to climb the steps.
> The old short-arm PPO checkpoint is retired. The thruster numbers
> below are retained as legacy reference for the retired 25 mm thruster build and
> the `arm_drive=False` test branch.

This is the mechanical, electrical and sensing target the RL plant assumes.
`microbot_rl/config.py` is the source of truth: if a number changes here,
change it there and retrain.

## Status: the 12.6 mm flying draft is rejected

The first spec (12.6 mm ball, 1.5 g, 45 mN, passive magnets with 8 mm reach,
0.2 mm latch window, 43.65 mm arms) is **not buildable**. It mixed two
physical regimes:

- the ball volume cannot hold the thrusters, cell, magnets, PCB and arms that
  the numbers require;
- the arms and the 12.6 mm ball lattice cannot occupy the same space;
- the sim's rigid weld and long-range magnet pull hid joint strength, release
  and capture-range problems.

The build baseline is now a **25 mm ball**, about **12.3 g**, **196 mN** thrust
budget, EPM (electropermanent magnet) latches, a chamfer funnel and fold-flat
arms. `config.py` implements it. The live single-module walker (`single.py`)
now uses the physical hinged arms described in `SingleWalkConfig`; the old
multi-module viewer arm abstraction is retired.

## Show-stoppers found in the stress test

### 1. Arms cannot pack at ball pitch

The film art puts arm tips at ±21.83 mm on a 12.6 mm ball (43.65 mm tip to
tip). A neighbour ball along the arm axis spans 6.3–18.9 mm from the centre.
The arm passes through the whole neighbour ball. A 3 mm axial slide leaves the
tip at 18.8 mm, still inside the neighbour. Also, ±Y are two of the six docking
faces and the arm axis.

**Fix:** fold or telescope arms so the stowed envelope is no larger than the
ball. The sim collides only the ball. The viewer arms are film art, not a
buildable mechanism. If arms stay rigid, the pitch must be set by the arm
length and docking cannot be ball-to-ball.

### 2. Thrust, power, heat and volume do not fit at 12.6 mm

The old spec mixed 1.5 g, 45 mN and “25 m/s² over 1 g”. The code gave only
30 mN vertical at full command (20 m/s² total thrust, 10.2 m/s² net climb);
`acc_max_z` was unused.

At 12.6 mm (1.05 cm³, 5 cm² surface):

- 45 mN from a 6 mm duct needs 36 m/s exit air and about 230,000 rpm on a
  6 mm rotor. A practical micro motor turns 50,000–100,000 rpm and gives
  about 10–15 mN per duct.
- Ideal air power at 45 mN is 0.8–1.7 W; small-fan efficiency 0.3–0.4 makes
  it 2–5 W. Heat and cell run time are both marginal.
- 4–6 ducts for ±X, ±Y, ±Z and yaw, a cell, 6 face magnets, PCB, radio and
  IMU do not fit in 1.05 cm³ with usable margins. Every docking face is also
  a magnet face and a duct opening.
- 1.5 g is too light. Six Ø3×1 mm magnets alone weigh 0.32 g; six Ø4×2 mm
  magnets weigh 1.13 g. A realistic 12.6 mm module is 2.5–3.5 g.

**Fix:** 25 mm baseline. A 25 mm ball is 8.18 cm³ and 19.6 cm². A 12–14 g
module fits four 8–12 mm ducted fans, a 100–150 mAh 1S cell, 6 EPM/ magnet
faces and a PCB. Expect 3–10 W peaks with 2–3 layer stacking; not long free
flight. Real 12.6 mm hardware should be floor-only: 2.5–3.5 g, 10–15 mN planar
thrust, no lift or stacking.

### 3. The weld was infinitely strong; passive magnets are not

The old plant used a rigid MuJoCo weld with 10 mN face magnets. A 2×2×2 cube
of 1.5 g modules weighs 176 mN; four base face magnets hold 40 mN. It cannot
hold its own weight. Moving an 8-module cluster at 20 m/s² needs 240 mN;
seven links give 21–70 mN shear. Every cluster carry in the old scripted
controller used strength the magnets did not have.

Release was also missing: the walk task opened a weld by flag. Passive
magnets cannot release on command.

**Fix:** EPM latches: the face holds about **1.0 N tension** and **0.4 N shear**
(µ ≈ 0.4), with **8 mN·m** bending/peel capacity. A 30 ms, 0.08 J pulse
releases one latch. The sim now breaks a weld whose constraint load exceeds
the hold limits (`latch_hold`, `latch_torque`), and `walk.py` charges
`epm_energy` per release. This allows 12.3 g modules to lift a 2×2×2 cube and
carry small clusters at 6 m/s². It does not allow 20 m/s² cluster moves.

### 4. The 8 mm magnet “reach” was a tractor beam

The old sim pulled 10 mN out to 8 mm from the register and had a lateral
spring to the register. Real dipole magnets fall roughly as 1/r⁴ with gap:
10 mN at a 2 mm gap is about 0.6 mN at 4 mm and 0.04 mN at 8 mm. Real capture
is about 1–2 mm. Two spheres also touch at one point, with no flat shear face
and no yaw key.

**Fix:** capture pull is **0.060 N peak**, decays to zero at **4 mm**
(`mag_reach`) and is a spring inside **1.5 mm** (`mag_soft`). The pull is
weaker than the floor friction of a 2-ball cluster (about 48 mN), so it cannot
drag a welded cluster, but stronger than one free module's friction (about
24 mN). Docking uses flat pole pads in the hardware design; the sim keeps a
sphere collision plus a funnel rule: capture inside 1 mm and 4°, keyed yaw
torque inside the funnel, latch when seated inside 0.4 mm and 0.7°.

### 5. The hairline latch window and the sensing assumption

The old window was 0.2 mm in-plane, 0.6 mm in height, 0.23° yaw with no snap.
No onboard sensor inside 12.6 mm gives absolute slot error to 0.2 mm. The
observation uses global slot error and the 7 nearest neighbours' relative
poses, which needs an external motion-capture system. On the old code, 7 of
3750 runs missed mostly because yaw error was 0.004–0.011 rad against the
0.004 rad window.

**Fix:** physical funnel plus keyed pads. Capture window 1 mm and 4°; seat
window 0.4 mm and 0.7°. The funnel keyed torque turns the ball into yaw
register before the EPM fires. Observation noise is **0.15 mm** and **0.2°**
to match the lab tracker. This is still a motion-capture lab assumption. A
swarm without external tracking needs a different observation built from
face-gap sensors, IMU and neighbour messages, and a retrain.

### 6. Actuation and port conflicts

- The old model added 6×10⁻⁷ kg·m² yaw armature, 25× the 12.6 mm ball's
  inertia. At 800 rad/s² that needs 0.50 mN·m; the full 45 mN budget at a
  5 mm lever gives 0.225 mN·m. The new model uses 1×10⁻⁷ armature and
  **150 rad/s²**; a 25 mm ball has 7.7×10⁻⁷ kg·m².
- Thrust used to step instantly and planar/vertical forces were independent.
  The new plant has a **40 ms** rotor lag and clips the combined 3D thrust
  vector to the 196 mN budget. Vertical command cannot go negative.
- Docking faces and duct openings conflict. In hardware, interior modules
  have no free face to thrust through; only free boundary modules can move.
  The sim does not model blocked ports.

## Build baseline (matches `microbot_rl/config.py`)

### Mechanical and lattice

| Parameter | Value | Source |
|---|---|---|
| Ball diameter / lattice pitch | **25 mm** in x, y and z | `module_size`, `module_height`, `pitch` |
| Mass | **12.3 g** (sphere 8.18 cm³ at 1500 kg/m³) | `module_density` |
| Collision shape | sphere radius 12.5 mm | `model.py` |
| Lattice | up to 6 neighbours (±x, ±y, ±z) | `Lattice.adjacent` |
| Arms | two hinged physical capsules; tip 43.32 mm from centre, **86.6 mm tip to tip = 3.46 x ball diameter**; capsule/nose radius 3.67 mm; shoulder 17.9 mm across; yaw +/-1.4 rad, pitch -0.55 to +0.7 rad | `SingleWalkConfig`, `single.py` |
| Floor friction | µ = 0.20 | `floor_friction` |
| Shell friction | µ = 0.08 (smooth graze; keyed pads grip only in the funnel) | `bond_friction` |
| Yaw inertia | 7.7×10⁻⁷ kg·m² ball + 1×10⁻⁷ armature | `model.py` |

### Current live plant: one-module physical-arm walker

| Parameter | Value | Note |
|---|---|---|
| Ball | 25 mm sphere, 11.3 g core + 2 x 0.5 g arms | 12.3 g total |
| Arm geometry | tip 43.32 mm from centre, 86.6 mm tip to tip (3.46 : 1), capsule/nose radius 3.67 mm; bulb 17.9 mm across at 12.8 mm, taper root 18.2 mm across at 16.1 mm | film microbot / print proportions at 25 mm ball scale; matches the viewer |
| Arm joints | yaw +/-1.4 rad, pitch -0.55 to +0.7 rad | 2 hinges per arm at the ball centre, 4 servos total; tip touches floor at pitch -0.225 rad |
| Servo limits | yaw 6 mN m, pitch 6 mN m | position servos, no force applied directly to the ball |
| Friction | ball shell 0.08, rubber arm tip 1.2 | ball floor contact and arm tip floor grip |
| Core DOF | slide x, y, z + hinge yaw | gravity holds ball on floor; no roll/tip |
| Contact height | underside about -0.04 to -0.16 mm at rest | tiny solver compliance, no air gap |
| Press cap | max pitch action = contact_pitch - 0.05 rad | about 24 mN per tip, 48 mN for two tips < 121 mN weight; arms cannot lift the ball |
| Grounded-row gate | max underside <= 0.35 mm, >= 25 contact ticks (>= 15% of run), and (>= 3 contact phases or >= 35% contact time) | rejects push-off-then-glide policies |
| Policy | live: PPO policy `checkpoints/single_walk_v3.pt` (snapshot 350 of 350 iterations, capped press); scripted row (`RowGait`) kept as baseline; plant is 18 observations / 4 actions | PPO selected on validation seeds 200-239 with the stance gate on all seeds, then beat the scripted row on fresh seeds 400-499 (100/100 vs 94/100) |
| Validation (seeds 200-239) | PPO v3: 40/40 reach, gate 40/40, goal error 9.15 mm, 60.3 ticks, max underside 0.21 mm, arm contact 47 ticks (0.78 of run, 1 phase). Scripted: 38/40, 9.9 mm, 215 ticks, 0.12 mm, 63 ticks (0.28 of run, 4.1 phases) | PPO snapshot 350 |
| Fresh held-out (seeds 400-499) | PPO v3: 100/100 reach, gate 100/100, goal error 9.44 mm, 60.0 ticks, max underside 0.22 mm, arm contact 47 ticks (0.78 of run, 1 phase). Scripted: 94/100, 10.0 mm, 222 ticks, 0.12 mm, 66 ticks (0.28 of run, 4.3 phases) | PPO keeps arms on the floor and rows in one long contact phase; scripted lifts arms each stroke and misses drift in Y |
| Course task (scripted) | seeds 3-12: 10/10 reach, settled goal error 5.1 mm, 760 ticks (6.3 s), 14.8 contact phases | flat floor up to x=165 mm: max underside 0.10 mm; climbing the two 3 mm risers lifts the module up to 13.6 mm with a 0.30 rad press |

The legacy multi-module plant and its thruster numbers below are kept for
archive/reference. They are not used by the live app or the new training entry
point. The old block6 checkpoint is retired.

### Legacy thrust and control

| Parameter | Value | Note |
|---|---|---|
| Thrust budget | **196 mN** (16 m/s², 1.6 g) | `thrust_acc` |
| Hover command | 0.613 of full | `hover` |
| Planar accel authority | 6 m/s² (74 mN) | `acc_max` |
| Vertical authority | 16 m/s² total (6.2 m/s² net at full) | `thrust_acc`; `acc_max_z` mirrors it |
| Yaw accel | 150 rad/s² (0.13 mN·m) | `alpha_max` |
| Planar / vertical speed | 100 / 80 mm/s | `v_max`, `v_max_z` |
| Yaw rate | 3 rad/s | `yaw_max` |
| Velocity servo | 20 ms | `servo_tau` |
| Rotor spin-up/down | 40 ms first-order | `thrust_tau` |
| Control / physics | 120 Hz / 240 Hz | `dt`, `frame_skip` |
| Thrust vector | planar + vertical clipped to one 196 mN budget; `a_z ≥ 0` | `env.py`, `walk.py` |

Power baseline: 1S **100–150 mAh** LiPo (0.37–0.55 Wh, 2–3 g), 4 ducted fans
of 8–12 mm. Peak 3–10 W for 1–2 s lifts. This supports floor assembly and 2–3
stacked layers. It does not support long hover.

### Magnets, funnel and latches

| Parameter | Value | Source |
|---|---|---|
| Capture pull | **0.060 N** peak | `magnet_force` |
| Capture reach | 4 mm (zero at edge) | `mag_reach` |
| Spring scale | 1.5 mm | `mag_soft` |
| Passive eddy drag | 0.010 N·s/m | `mag_drag` |
| Funnel capture | 1.0 mm, 4° | `capture_tol`, `capture_angle` |
| Keyed yaw torque / damping | 0.3 mN·m / 5×10⁻⁵ N·m·s/rad | `key_torque`, `key_damp` |
| Latch seat | **0.4 mm** in-plane, **0.7°** yaw, **1.0 mm** height | `dock_tol`, `dock_angle`, `dock_tol_z` |
| Seated layer check | 0.8 mm from the slot layer | `seat_tol` |
| Loop-closing link | 1.6 mm radial gap, 2.0 mm sideways, 1.0 mm height, 2.3° yaw | `contact_tol`, `loop_tol`, `dock_tol_z`, `loop_angle` |
| EPM hold | **1.0 N** force, 0.4 N shear, 8 mN·m torque; weld breaks above | `latch_hold`, `latch_shear`, `latch_torque` |
| EPM release | 30 ms, 0.08 J pulse | `epm_pulse`, `epm_energy` |
| Formed threshold | dock fraction ≥ 0.99 and RMS < 5 mm | `formed_rms_mm` |

## Sensing

Per module, 120 Hz, 53 floats: 11 own terms (slot error x/y/z, heading, planar
velocity, vertical velocity, yaw rate, time left, dock fraction) and the 7
nearest neighbours' relative position, relative heading and latched flag.
Noise: 0.15 mm position and 0.2° yaw on both own and neighbour terms.

**Lab baseline:** an external motion-capture system provides the slot error and
neighbour poses. **Onboard-only hardware** needs face-gap/eddy sensors, IMU,
hall latch sensing and neighbour messages, plus a redesigned observation and a
new policy. Do not claim the current observation works without tracking.

## What the sim does not model yet

- rolling and tipping of the ball (the live single-module plant has slide x/y/z plus yaw only);
- swarm-scale arm collisions and the fold/telescope mechanism (the live single module has physical arm collision with the floor);
- true 3D magnetic fields, hysteresis, wrong-face sticking and EPM drive
  circuit dynamics;
- rotor gyroscopic torque, ESC limits, cell voltage sag and heat;
- latch compliance/backlash, adhesive/contact wear and debris;
- blocked thruster ports on interior modules;
- sensor calibration, dropped packets and clock skew;
- learned policies for multi-module assembly: the old `block6` training and
  checkpoint are retired; the old one-module PPO checkpoint
  (`checkpoints/single_walk.pt`) was trained on the short-arm shape and is stale
  for the corrected 86.6 mm arms; the old 12.6 mm checkpoint is stale and must
  not be used. The current live Walk policy (`checkpoints/single_walk_v3.pt`,
  PPO snapshot 350) is trained on the corrected 86.6 mm arms with the capped
  press and passes the grounded-row gate. The Course task is scripted, not a
  learned policy; the retired hop-slide checkpoint (`checkpoints/single_walk_v2.pt`)
  must not be used as the live Walk policy.

## What is realistic and what is not

**Realistic at 25 mm:** floor rolling assembly of flat shapes; 2–3 layer
stacking with 1–2 s lifts; 0.2–0.4 N contact latching with a chamfer funnel;
1–2 mm magnetic capture; 0.2 mm precision with external tracking and a keyed
seat; minutes of floor work on a 100–150 mAh cell.

**Not realistic:** 12.6 mm powered flight with 45 mN and a battery; film arms
packing ball-to-ball at 12.6 mm pitch; 8 mm magnet reach; zero-power passive
release; 20 m/s² cluster moves; 0.2 mm positioning with no external tracking;
“movie” swarms of thousands self-shaping freely at this size.

## Prototype plan (2–10 modules)

Each stage has a measurement that can falsify a baseline number. Feed measured
values into `config.py` and re-run the scripted sweep before training.

| Stage | Modules | What to measure | Kill criterion |
|---|---|---|---|
| 0. Bench | 0 | Thrust stand: 6–12 mm ducted fans, thrust vs power vs rpm, 10 s motor temperature. Load cell: Ø4–6 mm magnets and an EPM at 0.2–8 mm gap, 0–3 mm offset, 0–15° yaw. | No 1.5× module weight at ≤10 W for 10 s; capture <1 mm or <±3°; hold <0.5 N or <0.2 N shear. Resize or drop flight. |
| 1. Dummy pair | 2 | 25 mm shells with dummy mass: mass, CG, inertia, vertical/planar thrust, yaw acceleration, rotor lag, cell sag, heat. | Mass >14 g; thrust <1.3× weight; lag >60 ms; 10 s burst >60 °C; yaw <100 rad/s². |
| 2. Latch pair | 2 | Mag + EPM latch: capture map vs gap/offset/yaw; tension, shear, peel strength to failure; release pulse time, current, energy; 50 cycles. | Wrong-face lock; hold <0.8 N tension or <0.3 N shear or <6 mN·m; release >100 ms or >0.3 J. |
| 3. Floor + first stack | 3–4 | Drive to dock on the floor; lift one module 25 mm and dock on top; 50 cycles with tracking, then onboard sensors only. Measure final pose error, success, time, energy. | <95% with tracking; <70% onboard; lift needs >1.6× weight. |
| 4. Shape build | 6 | Build block6 and tee5 on the floor and pyramid6; 10 builds each; log energy, temperature, failed links; vary floor µ and lighting. | >50% pack energy per build; >60 °C; >5% failed links. |
| 5. Cube and cluster load | 8 | Build cube8; lift, rotate, shake at 1/2/5 m/s² horizontal and 1.5–2 g vertical; drop 5 cm; find the acceleration where a face opens. | Cube opens below 2 g vertical or 3 m/s² horizontal. Set sim `acc_max` to half the measured value. |
| 6. Larger build | 10 | Build a 10-module wall or two-layer block and move it as a cluster; 5-minute thermal run. | Cannot hold the shape or needs forced cooling/larger cell. |

Stage 0 is the cheapest and fastest falsification. Do it before drawing a PCB
or printing eight shells.

## Retired 12.6 mm draft (do not build)

| Old value | Why it failed | New baseline |
|---|---|---|
| 12.6 mm ball, 1.5 g | Too little volume for thrusters, cell, magnets; too light for real parts | 25 mm, 12.3 g |
| 45 mN with 30 mN vertical in code | Needed 230k rpm micro rotors and 2–5 W; heat and volume not viable | 196 mN, 16 m/s², 4 ducts |
| 20 m/s² planar, 800 rad/s² yaw | Cluster loads exceeded magnet strength; armature was 25× ball inertia | 6 m/s² planar, 150 rad/s², 1×10⁻⁷ armature |
| 10 mN magnet, 8 mm reach | 100–250× stronger than a real magnet at 6–8 mm | 60 mN peak, 4 mm reach, keyed funnel |
| Rigid infinite weld, flag release | Cube could not hold its own weight; no release | EPM 1.0 N / 0.4 N shear, 30 ms 0.08 J release |
| 0.2 mm / 0.23° window, no funnel | No onboard sensor or thrust precision can hit it reliably | 1 mm/4° capture, 0.4 mm/0.7° seat, keyed pads |
| Arms 43.65 mm tip to tip at 12.6 mm pitch | Arms pass through neighbour balls; ±Y faces blocked | Fold-flat arms; visual art only |
| Clean 0.2 mm observation | Assumes motion capture without saying so | 0.15 mm / 0.2° noise; tracking stated as lab baseline |
