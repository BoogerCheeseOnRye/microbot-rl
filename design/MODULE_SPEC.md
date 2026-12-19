# Microbot module — physical spec implied by the simulation

This is the mechanical/electrical target the RL environment assumes. It exists so
CAD and PCB work starts from the same numbers the policies are trained against —
if you change something here, change it in `microbot_rl/config.py` and retrain,
otherwise the policy learns a robot you are not building.

## Mechanical

| Parameter | Value | Where it comes from |
|---|---|---|
| Module size | 30 mm across × **12.6 mm thick** (flat shard: the collision body matches the art, so it rests on the floor and stacks on its real thickness) | `EnvConfig.module_size`, `EnvConfig.module_height` |
| Lattice pitch | 30 mm centre-to-centre when latched | `EnvConfig.pitch` |
| Mass | ~38 g (`density 1400 kg/m³`) | `EnvConfig.module_density` |
| Chassis | a **ball joint** in the middle with an **arm on two opposite sides**. Each arm is a rounded **bulb** (Ø 9 mm) seated in the ball, carrying a **tapered octagonal prism** (9.6 mm across corners at the base, 3.7 mm at the tip) with a rounded nose; tips at ±14.8 mm, so overall **2.4 : 1 length to width**, ball Ø 12.6 mm (the widest part). Shape reference: the film still of Hiro's bot in the petri dish and the printed model at MakerWorld 64069 (visual reference only, no files copied). Octagon flats face the lattice axes. Everything fits in the 30 mm x 12.6 mm cell (film bots are ~1.5 in) | `web/stage.js`, `render.py` |
| Arms | each bulb-and-taper arm is a **separate part hung on the ball**, not fused to it: it swivels about the ball in two axes (yaw ±26°, pitch ±14° at full travel) and slides axially up to **3 mm** out of the ball socket; the bulb stays engaged in the socket at full travel (1.4 mm overlap), so the arm can move apart without detaching. A latched arm retracts and locks; a free arm sits open. In the viewer the pose is driven by rollout state (free vs welded, plus speed) — the collision body stays the cell, so articulation can never make two bots clip | `web/stage.js` (`buildBot`, `setFrame`) |
| Heads | the lead bot of each docked group wears a round face disc on top of its ball (yellow happy; red angry for a second group), after the printed heads. Single bots stay plain black. Art only: no physics effect | `web/stage.js` (`faceTexture`, `setFrame`) |
| Docking faces | the flat prism tips (2 opposed) plus the shell; the lattice uses 6 directions (±x, ±y, ±z) | `Lattice.adjacent` |
| Latch tolerance | 8 mm in-plane, 6 mm in height, ~17° yaw before it grabs | `dock_tol`, `dock_tol_z`, `dock_angle` |
| Magnetic reach | 14 mm beyond contact | `mag_reach` |
| Magnet force | ~0.12 N peak attraction | `magnet_force` |
| Yaw inertia | ~6 × 10⁻⁶ kg·m² | derived from geometry |
| Floor friction | µ ≈ 0.20 | `floor_friction` |
| Shard-on-shard friction | µ ≈ 0.05 (smooth shell, a jam slides out) | `bond_friction` |

The arm noses are the connectors: their flat tips are the two faces a neighbour
latches onto, and the ball between them is the joint and the widest part of the bot,
so a docked chain reads as a run of balls linked by tapered blades. Because the whole
chassis is drawn inside the 30 mm collision box, the silhouette never enters a
neighbour even though the physics body is a simple box — contacts and the picture
agree.

## Actuation / power

| Parameter | Value | Note |
|---|---|---|
| Planar speed | 120 mm/s demand (~70 mm/s on a µ 0.20 floor) | `EnvConfig.v_max` |
| Vertical thrust | 2 g budget (`thrust_acc = 20 m/s²`); `a_z = 0` is thrusters off, `≈0.49` holds the shard's weight, `1` climbs. No free hover | `EnvConfig.thrust_acc`, `EnvConfig.hover` |
| Yaw rate | 5 rad/s | `EnvConfig.yaw_max` |
| Linear accel authority | 20 m/s² planar, 25 m/s² vertical *over and above 1 g* | `acc_max`, `acc_max_z` |
| Angular accel authority | 800 rad/s² | `alpha_max` |
| Servo time constant | 20 ms | `servo_tau` |
| Control rate | 120 Hz | `dt` 240 Hz, `frame_skip` 2 |
| Render rate | **120 fps** (mp4 + 3D scene); gifs are written at 60 | `render_fps`, `gif_fps` |

Three axes of thrust plus yaw is the minimum that gives the swarm real mobility: it
slides on the floor, it turns in place, it lifts, and it sets down. The vertical axis
has to carry the module's own weight (0.37 N) plus 25 m/s² of authority, so budget
~1 N per thruster — a 30 mm ducted fan or a piezo jet, not a vibration motor. The
policy commands a velocity; the low-level loop is yours to write.

Yaw authority is not cosmetic: with less than ~400 rad/s² the servo's steady torque
sits under the friction torque of a shard resting on the floor and the module can
never align to its latch.

## Sensing the policy needs

Per module, at 100 Hz:

- position error to its assigned slot (x, y) and its heading error,
- its own planar velocity and yaw rate,
- for every other module: relative position, relative heading, latched-or-not.

In simulation those are exact. On hardware: slot assignment comes from the
coordinator (or a shared map), `latched` from a hall sensor or continuity check on
each face, and relative pose from UWB/IR ranging plus the IMU. The control rate is
100 Hz, so an IR neighbour sweep at 10-20 Hz with dead reckoning in between is
enough for the policy to stay in distribution.

## PCB budget inside a 30 mm cube

Roughly 26 × 26 mm usable board area after shell walls, magnet pockets and the
docking face reliefs. A first board that matches this sim:

- MCU with radio: ESP32-C3 or nRF52840 (BLE for the coordinator link),
- 6-axis IMU (one per module is plenty at this fidelity),
- 2 × hall sensor (latch detection on the two faces),
- 2 × H-bridge or a single driver if you go for vibration instead of wheels,
- 1S LiPo + charger/BMS (a 200 mAh cell is ~4 g and gives tens of minutes),
- 2 × neodymium disc magnets (6 × 3 mm) behind the faces, electromagnet coil optional.

The faces hold permanent magnets, which is what the sim models: attraction is
passive and latching is automatic in register. A coil per face would let a module
*release*, which this version does not model (latching is one-way).

## What the sim does not model yet

- release of a latched weld (latching is one-way),
- magnet hysteresis and the energy of latching,
- dynamic arm articulation: the arm swing and slide in the viewer are driven by
  rollout state; the collision body is one cell,
- module-to-module packet loss.

See the top-level README for the honest status of the policies.
