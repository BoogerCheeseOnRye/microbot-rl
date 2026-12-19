"""Configuration for the microbot self-assembly environment and PPO training.

A module is a 12.6 mm ball cell with three axes of thrust plus yaw (4 DOF).  The
central sphere is the connector: two modules dock when their balls touch, so the
lattice pitch in x, y and z is the ball diameter (12.6 mm).  Balls are solid
against the floor and against every other ball; up to six neighbours (plus and
minus x, y, z) can latch.  Keep this file as the single source of truth for the
sim -> CAD/PCB handover: every mechanical number the sim assumes lives here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class EnvConfig:
    # --- geometry -----------------------------------------------------------
    shape: str = "block6"          # lattice target, see microbot_rl/lattice.py
    module_size: float = 0.0126    # 12.6 mm ball cell (metres): the sphere is the connector
    module_height: float = 0.0126  # ball diameter: a module is one ball tall and wide
    thrust_acc: float = 20.0       # m/s^2 of lift at full vertical command (0 = thrusters off)
    pitch: float = 0.0126          # centre-to-centre spacing when two balls touch
    module_density: float = 1400.0  # kg/m^3 -> ~1.5 g 12.6 mm ball (the arms are visual)

    # --- physics ------------------------------------------------------------
    dt: float = 1.0 / 240.0        # 240 Hz MuJoCo step
    frame_skip: int = 2            # 120 Hz control -- one frame per control tick
    max_steps: int = 400           # 4 s episodes
    # velocity servo, expressed as an acceleration demand scaled by each DOF's
    # own inertia -- this is what keeps the tiny yaw inertia stable at 5 ms dt
    servo_tau: float = 0.02        # s, servo time constant (dt/tau = 0.25)
    acc_max: float = 20.0          # m/s^2 planar acceleration authority
    acc_max_z: float = 25.0        # m/s^2 vertical authority, over and above 1 g
    alpha_max: float = 800.0       # rad/s^2 angular authority (must beat friction torque)
    floor_friction: float = 0.20   # sliding friction, low enough that thrusters win
    bond_friction: float = 0.05    # shard-on-shard: smooth shells, so a jam can slide out
    docked_servo_scale: float = 1.0  # welded clusters crowd-surf on a shared command

    # --- action limits ------------------------------------------------------
    v_max: float = 0.12            # m/s planar demand (floor friction eats ~40%)
    yaw_max: float = 5.0           # rad/s; high enough that the servo beats friction torque
    v_max_z: float = 0.12          # m/s vertical speed demand

    # --- magnets / docking --------------------------------------------------
    magnet_force: float = 0.010    # N peak 3D pull towards the docked register (ball is ~1.5 g;
                                   # weak enough that it cannot drag a welded cluster
                                   # across the floor, 3+ balls of friction beat it)
    mag_reach: float = 0.008       # m how far the 3D magnet field reaches
    mag_drag: float = 0.020        # N s/m passive eddy-current braking of the pair's
                                   # relative motion inside the magnet field
    mag_soft: float = 0.0020       # m the pull turns into a spring inside this distance
                                   # from the register, so a ball settles in the register
                                   # instead of bouncing across a flat force field
    dock_tol: float = 0.0002       # m latch window in-plane; the weld freezes the measured
                                   # pose (no snap), magnets close the last millimetres
    dock_angle: float = 0.004      # rad (~0.2 deg) yaw window to latch
    cling_reach: float = 0.020     # m, a module can haul itself up a neighbour inside this
    dock_tol_z: float = 0.0006     # m height window for a vertical (ball-on-ball) dock
    seat_tol: float = 0.0006       # m a free ball must sit within this of its own layer
                                   # height before it can latch (no mid-air side welds)
    loop_tol: float = 0.0015       # m sideways slack for a link that closes a loop of
                                   # already-welded balls: the loop can carry a small bend
    loop_angle: float = 0.030      # rad yaw slack for a loop-closing link (the welds
                                   # around the loop each carry a small yaw error)
    contact_tol: float = 0.0010    # m radial slack: a loop-closing link needs the balls
                                   # seated against each other; the loop of earlier welds
                                   # can hold them up to this far apart (a weld is frozen at
                                   # the measured pose, so a closed loop keeps its slack)
    formed_rms_mm: float = 5.0     # rms slot error below which a full dock counts as formed

    # --- walking (microbot_rl/walk.py) --------------------------------------
    walk_goal: float = 0.06        # m, centroid has to travel this far (~5 ball pitches)
    walk_max_free: int = 1         # latch controller releases one module at a time

    # --- episode / observations ----------------------------------------------
    spawn_radius: float = 0.06     # m, modules start on a ring around the shape (grows with n)
    obs_neighbours: int = 7        # K nearest modules in every observation: fixed size for any n

    # --- output -------------------------------------------------------------
    render_fps: int = 120          # video + 3D scene playback rate
    gif_fps: int = 60              # gifs are capped: browsers quantise delays to 10 ms

    @property
    def hover(self) -> float:
        """Vertical command that just holds the shard up; anything less sinks."""
        return 9.81 / self.thrust_acc

    def to_dict(self) -> dict:
        return asdict(self)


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
