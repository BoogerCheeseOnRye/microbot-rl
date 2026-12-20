"""Configuration for the microbot self-assembly environment and PPO training.

Build baseline: 25 mm ball cell, ~12.3 g, ground-only arm traction, EPM
(electropermanent magnet) latches, fold-flat arms.  The earlier 196 mN thruster
budget is retired as the baseline: modules have no vertical thrust and no hover.
This replaces the first 12.6 mm / 1.5 g / 45 mN flying draft, which could not fit
thrusters, battery, magnets and arms in a 1.05 cm^3 ball (see
design/MODULE_SPEC.md for the measured limits and the prototype gates).

A module is a 25 mm ball cell with planar arm traction plus yaw (4 DOF).  The
arms row against the floor, so there is no vertical thrust, no hover and no
flight.  The central sphere is the connector: two modules dock when their ball
faces touch, so the lattice pitch in x, y and z is the ball diameter (25 mm).
Balls are solid against the floor and against every other ball; up to six
neighbours (plus and minus x, y, z) can latch.  Keep this file as the single
source of truth for the sim -> CAD/PCB handover: every mechanical number the
sim assumes lives here.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass
class EnvConfig:
    # --- geometry -----------------------------------------------------------
    shape: str = "block6"          # lattice target, see microbot_rl/lattice.py
    module_size: float = 0.025     # 25 mm ball cell (metres): the sphere is the connector
    module_height: float = 0.025   # ball diameter: a module is one ball tall and wide
    pitch: float = 0.025           # centre-to-centre spacing when two balls touch
    module_density: float = 1500.0  # kg/m^3 -> ~12.3 g 25 mm ball (legacy plant)

    # --- arm traction / actuation -------------------------------------------
    # Ground-only baseline: arms row against the floor.  There is no vertical
    # thrust and no lift authority; a module can only drive while grounded.
    arm_drive: bool = True         # True: arm traction on the floor; no lift
    arm_ground_tol: float = 0.002  # m, max underside height for arm contact
    thrust_acc: float = 16.0       # legacy thruster budget (unused when arm_drive)
    acc_max: float = 6.0           # m/s^2 planar arm traction authority
    acc_max_z: float = 0.0         # m/s^2 vertical authority: none on the floor
    alpha_max: float = 150.0       # rad/s^2 angular authority (~0.13 mN m needed)
    servo_tau: float = 0.02        # s, planar/yaw velocity servo time constant
    thrust_tau: float = 0.04       # s, legacy rotor lag (unused when arm_drive)
    v_max: float = 0.10            # m/s planar demand
    yaw_max: float = 3.0           # rad/s
    v_max_z: float = 0.0           # m/s vertical speed demand: none on the floor

    # --- physics ------------------------------------------------------------
    dt: float = 1.0 / 240.0        # 240 Hz MuJoCo step
    frame_skip: int = 2            # 120 Hz control -- one frame per control tick
    max_steps: int = 400           # 4 s episodes
    floor_friction: float = 0.20   # sliding friction of the floor
    bond_friction: float = 0.08    # smooth shell graze; keyed pole pads grip only in the funnel
    docked_servo_scale: float = 1.0  # welded clusters crowd-surf on a shared command

    # --- magnets / docking --------------------------------------------------
    # Capture field: a permanent magnet behind each face.  Its pull is strong
    # enough to take a free ball the last millimetre, and decays to zero at
    # mag_reach (4 mm); it is too weak to drag a 2-ball cluster across the floor.
    magnet_force: float = 0.060    # N peak capture pull at mag_soft from the register
    mag_reach: float = 0.004       # m capture field decays to zero at this distance
    mag_soft: float = 0.0015       # m peak pull distance; inside it the pull is a spring
    mag_drag: float = 0.010        # N s/m passive eddy-current braking of relative motion

    # Chamfered lead-in funnel + keyed pole pads.  The funnel captures a pair
    # inside capture_tol / capture_angle: keyed magnets pull it in and turn it
    # to register.  The EPM latch fires only when the pair is seated inside the
    # tighter dock_tol / dock_angle, so a weld freezes a seated pose instead of
    # locking at the edge of the funnel.
    capture_tol: float = 0.0010    # m funnel capture radius (magnet/key starts)
    capture_angle: float = 0.070   # rad (~4 deg) funnel capture yaw
    dock_tol: float = 0.0004       # m latch seat window in-plane
    dock_angle: float = 0.012      # rad (~0.7 deg) latch seat yaw
    dock_tol_z: float = 0.0010     # m height window for a vertical dock
    seat_tol: float = 0.0008       # m a free ball must sit within this of its layer
    loop_tol: float = 0.0020       # m sideways slack for a loop-closing link
    loop_angle: float = 0.040      # rad yaw slack for a loop-closing link
    contact_tol: float = 0.0016    # m radial slack (small gap) for a loop-closing link
    formed_rms_mm: float = 5.0     # rms slot error below which a full dock counts as formed
    key_torque: float = 0.0003     # N m keyed-magnet yaw torque at the funnel edge
    key_damp: float = 5e-5         # N m s/rad yaw damping inside the funnel (explicit, stable)

    # EPM latch hold limits (one face).  MuJoCo welds are rigid; the sim breaks a
    # weld when its constraint load exceeds these limits, so cluster carry uses
    # the force the latch can really hold (~1.0 N tension, 0.4 N shear at mu 0.4).
    latch_hold: float = 1.0        # N total force a latched face can carry
    latch_shear: float = 0.4       # N shear a latched face can carry (reported spec)
    latch_torque: float = 0.008    # N m bending/peel load a latched face can carry
    epm_pulse: float = 0.030       # s current pulse that releases one latch
    epm_energy: float = 0.080      # J per release pulse

    # --- sensing ------------------------------------------------------------
    obs_noise_mm: float = 0.15     # m -> 0.15 mm position noise (external tracking lab)
    obs_noise_yaw: float = 0.0035  # rad -> 0.2 deg heading noise

    # --- walking (microbot_rl/walk.py) --------------------------------------
    walk_goal: float = 0.080       # m, centroid has to travel this far (~3 ball pitches)
    walk_max_free: int = 1         # latch controller releases one module at a time

    # --- episode / observations ----------------------------------------------
    spawn_radius: float = 0.080    # m, modules start on a ring around the shape (grows with n)
    obs_neighbours: int = 7        # K nearest modules in every observation: fixed size for any n

    # --- output -------------------------------------------------------------
    render_fps: int = 120          # video + 3D scene playback rate
    gif_fps: int = 60              # gifs are capped: browsers quantise delays to 10 ms

    @property
    def hover(self) -> float:
        """Vertical command that just holds the module up; anything less sinks."""
        return 9.81 / self.thrust_acc

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SingleWalkConfig:
    """One-module walker: 25 mm ball, two hinged physical arms, floor contact only.

    Arm shape follows the film microbot / print at the 25 mm ball size: the
    module is a spindle 3.46 : 1 long to wide (86.6 mm tip to tip on a 25 mm
    ball).  The bulb, octagonal taper and nose are the viewer art; the physical
    arm is a capsule with the same tip reach and nose radius, hinged at the
    ball centre like the art.
    """

    module_size: float = 0.025
    ball_mass: float = 0.0113
    arm_mass: float = 0.0005
    # arm geometry from the ball centre (film proportions x 25 mm ball)
    arm_tip: float = 0.04332       # nose tip 43.32 mm from centre -> 86.6 mm tip to tip
    arm_radius: float = 0.00367    # nose / capsule radius (7.34 mm across)
    arm_center: float = 0.021825   # capsule centre from the ball centre
    arm_half_len: float = 0.017825 # capsule half length; outer cap centre at 39.65 mm
    yaw_limit: float = 1.4
    pitch_min: float = -0.55
    pitch_max: float = 0.7
    # Action mapping: the most negative pitch target the policy can ask for is
    # contact_pitch - press_limit.  At this limit each tip presses with about
    # 24 mN; two tips give 48 mN, less than the 121 mN module weight, so the
    # ball cannot be lifted off the floor.  The scripted row uses 0.04 rad of
    # press, within this limit.
    press_limit: float = 0.05
    # Grounded rowing gate: a policy only counts as a walker if every episode
    # stays on the floor and keeps repeated arm-floor contact.
    gate_zmax_mm: float = 0.35     # max underside rise above the floor
    gate_contact_ticks: int = 25   # min ticks with an arm tip on the floor
    gate_segments: int = 3         # min contact phases (gap > contact_gap ticks)
    gate_contact_frac: float = 0.15  # min fraction of ticks with arm contact
    gate_contact_frac_alt: float = 0.35  # or this much contact (continuous rowing)
    contact_gap: int = 6           # ticks of no contact that split two phases
    z_fail_mm: float = 0.7         # training guard: end episode if it rises this high
    yaw_kp: float = 0.02
    yaw_kv: float = 0.0006
    yaw_force: float = 0.006
    pitch_kp: float = 0.02
    pitch_kv: float = 0.0006
    pitch_force: float = 0.006
    floor_friction: float = 0.08   # smooth ball shell on the floor
    arm_friction: float = 1.2      # rubber oar tips grip the floor
    dt: float = 1.0 / 240.0
    frame_skip: int = 2
    max_steps: int = 720
    goal_x: float = 0.08
    goal_y: float = 0.0
    success_tol: float = 0.010
    spawn_jitter: float = 0.003
    spawn_yaw: float = 0.12
    v_max: float = 0.15
    vz_max: float = 0.05
    yaw_max: float = 3.0
    arm_rate_max: float = 10.0

    @property
    def contact_pitch(self) -> float:
        """Pitch (rad) at which the arm nose just touches the floor."""
        nose_lever = self.arm_tip - self.arm_radius
        sin_t = (self.module_size / 2.0 - self.arm_radius) / nose_lever
        return -math.asin(sin_t)


@dataclass
class TrainConfig:
    iters: int = 300
    rollout_steps: int = 256
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    clip: float = 0.2
    epochs: int = 6
    minibatches: int = 4
    ent_coef: float = 0.002
    vf_coef: float = 0.5
    max_grad_norm: float = 2.0
    target_kl: float = 0.03
    hidden: int = 128
    seed: int = 0
    threads: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RewardConfig:
    """Weights for the shaped reward. Dense terms carry the learning signal."""

    w_site: float = 0.6            # -w * mean(distance to assigned site)/pitch
    w_align: float = 0.15          # -w * mean(|yaw error|)/pi
    w_shape: float = 0.35          # +w * docked fraction of the target lattice
    w_dock: float = 0.5            # +w per newly latched (correct) face pair
    w_action: float = 0.02         # -w * mean |action| (energy proxy)
    w_settle: float = 0.4          # +w * still-when-formed bonus
    terminal_bonus: float = 8.0    # one-shot bonus for a formed structure
    reward_scale: float = 0.25     # keeps episode returns in a PPO-friendly band

    def to_dict(self) -> dict:
        return asdict(self)
