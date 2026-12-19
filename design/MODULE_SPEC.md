# Microbot module — physical spec implied by the simulation

This is the mechanical/electrical target the RL environment assumes. It exists so
CAD and PCB work starts from the same numbers the policies are trained against —
if you change something here, change it in `microbot_rl/config.py` and retrain,
otherwise the policy learns a robot you are not building.

## Mechanical

| Parameter | Value | Where it comes from |
|---|---|---|
| Module | **12.6 mm ball** (the central sphere is the connector), one ball diameter tall and wide | `EnvConfig.module_size`, `EnvConfig.module_height` |
| Lattice pitch | 12.6 mm centre-to-centre in x, y and z; two docked balls touch at one pitch and latch up to 6 neighbours (±x, ±y, ±z) | `EnvConfig.pitch` |
| Collision shape | sphere of radius 6.3 mm (the ball itself); a ball grazes a neighbour tangentially instead of wedging on a box edge | `microbot_rl/model.py` |
| Mass | ~1.5 g (`density 1400 kg/m³`; a 12.6 mm sphere is 1.05 cm³/1000) | `EnvConfig.module_density` |
| Chassis | a central ball with **two arms on opposite sides of the ball**, at 90° to the ±X docking faces (arm axis = local ±Y). Each arm is a rounded **bulb** (Ø 9 mm) seated in the ball at 6.45 mm, carrying a **tapered octagonal prism** (9.6 mm across corners at the root at 8.1 mm, 3.7 mm at the tip) with a rounded **nose**; tips at ±21.83 mm, so **43.65 mm tip-to-tip = 3.46 : 1 length to width**, 50% longer reach than the earlier 30 mm shard art. Shape reference: the film still of Hiro's bot in the petri dish and the printed model at MakerWorld 64069 (visual reference only, no files copied). Octagon flats face the lattice axes | `web/stage.js`, `render.py` |
| Arms | each bulb-and-taper arm is a **separate part hung on the ball**: it slides axially up to **3 mm** out of the ball socket while the bulb stays engaged. A free arm sits open; a docked arm locks in. **An arm whose axis (±local Y) has a latched neighbour stows** (retracts into the ball) so dense walls/blocks pack ball-to-ball without passing through a neighbour; outward arms stay out | `web/stage.js` (`setFrame`), `render.py` (`_stowed_arms`) |
| Docking faces | the ball surface in 6 directions (±x, ±y, ±z); balls touch at 12.6 mm | `Lattice.adjacent` |
| Latch tolerance | two free balls: 0.2 mm in-plane, 0.6 mm in height, 0.23° yaw; the weld freezes the measured pose (no snap). A free ball must also sit within 0.6 mm of its own layer height, so a ball still descending cannot side-weld in mid-air. A link that closes a loop of already-welded balls latches by contact on the register: up to 1.0 mm radial gap/slack, 1.5 mm sideways, 0.6 mm height, 1.7° yaw (the small bend the earlier welds froze) | `dock_tol`, `dock_tol_z`, `dock_angle`, `seat_tol`, `contact_tol`, `loop_tol`, `loop_angle` |
| Magnetic reach | 8 mm from the docked register (3D, relative to the partner's actual pose) | `mag_reach` |
| Magnet force | up to 0.010 N, mutual (equal and opposite on both balls), towards the pair's docked register; turns into a spring inside 2 mm of the register; eddy-current drag 0.020 N·s/m brakes relative motion | `magnet_force`, `mag_soft`, `mag_drag` |
| Yaw inertia | derived from the 12.6 mm ball geometry (plus joint armature) | `microbot_rl/model.py` |
| Floor friction | µ ≈ 0.20 | `floor_friction` |
| Ball-on-ball friction | µ ≈ 0.05 (smooth shell, a graze slides out) | `bond_friction` |

The ball is both the connector and the collision body, so contacts and the picture
agree: two docked balls touch at exactly one pitch in x, y and z. The arms are art
and never collide; they stow rather than enter a docked neighbour. A finished shape
is a set of ball centres on the integer lattice, so any face-connected voxel shape
(walls, frames, shells, towers) can be specified as ASCII rows/layers.

## Actuation / power

| Parameter | Value | Note |
|---|---|---|
| Planar speed | 120 mm/s demand (~70 mm/s on a µ 0.20 floor) | `EnvConfig.v_max` |
| Vertical thrust | 2 g budget (`thrust_acc = 20 m/s²`); `a_z = 0` is thrusters off, `≈0.49` holds the module's weight, `1` climbs. No free hover | `EnvConfig.thrust_acc`, `EnvConfig.hover` |
| Yaw rate | 5 rad/s | `EnvConfig.yaw_max` |
| Linear accel authority | 20 m/s² planar, 25 m/s² vertical *over and above 1 g* | `acc_max`, `acc_max_z` |
| Angular accel authority | 800 rad/s² | `alpha_max` |
| Servo time constant | 20 ms | `servo_tau` |
| Control rate | 120 Hz | `dt` 240 Hz, `frame_skip` 2 |
| Render rate | **120 fps** (mp4 + 3D scene); gifs are written at 60 | `render_fps`, `gif_fps` |

Three axes of thrust plus yaw is the minimum that gives each ball real mobility: it
rolls/slides on the floor, turns in place, lifts, and sets down. The vertical axis
has to carry 1.5 g (~15 mN) plus 25 m/s² of authority, so budget ~45 mN per module —
a millimetre-scale ducted fan or piezo jet, not a vibration motor. The policy
commands a velocity; the low-level loop is yours to write.

Yaw authority is not cosmetic: with less than ~400 rad/s² the servo's steady torque
sits under the friction torque of a module resting on the floor and the module can
never align to its latch.

## Sensing the policy needs

Per module, at 120 Hz, a fixed-size 53-float observation for any swarm size:

- 11 own terms: slot error (x, y, z), heading error (cos, sin), planar velocity,
  vertical velocity, yaw rate, time left, collective dock fraction,
- the 7 nearest other modules: relative position (x, y, z), relative heading
  (cos, sin), latched flag.

No all-pairs term, so the same policy shape covers 4 modules or thousands. On
hardware: slot assignment comes from the intent/coordinator layer (`intent.py`),
`latched` from a hall sensor or continuity check on each of the 6 faces, and
relative pose from UWB/IR ranging plus the IMU. A BCI or other high-level command
source provides *intent* (shape, origin, yaw, confidence) through `SwarmIntent`;
replace `from_bci` when a real decoder exists.

## PCB budget inside a 12.6 mm ball

Roughly 10–11 mm diameter usable board area inside the ball shell, after magnet
pockets and docking face reliefs. A first board that matches this sim:

- MCU with radio: nRF52833/nRF52840-class or ESP32-C3 (BLE for the coordinator link),
- 6-axis IMU,
- 6 × hall sensor (latch detection on the six faces) or a multiplexed few,
- thruster drivers for 3 axes plus yaw,
- 1S micro cell or supercap + charger/BMS,
- neodymium magnets behind the ±x / ±y / ±z faces, electromagnet coil optional.

The faces hold permanent magnets, which is what the sim models: attraction is
passive and latching is automatic in register. A coil per face would let a module
*release*, which this version models only in the walk gait (one latch opens).

## What the sim does not model yet

- magnet hysteresis and the energy of latching,
- arm collision and articulation physics (arms are art; the collision body is the ball),
- module-to-module packet loss,
- a formed learned policy on the 12.6 mm ball plant (first retrain: dock fraction 0.57-0.86, RMS 11-18 mm, not formed yet; local checkpoint `checkpoints/block6_ball_v3.pt`).

See the top-level README for the honest status of the policies.
