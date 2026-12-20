"""One-module walking plant: 25 mm ball with two physical hinged arms.

The ball rests on the floor under gravity.  The arms are real MuJoCo bodies:
each arm is a capsule on two actuated hinges at the ball centre (yaw to row
fore/aft, pitch to lift and lower the tip).  All motion comes from arm-tip
contact with the floor; no force is applied directly to the ball and there is
no vertical actuator.  The core keeps the 4-DOF planar slider/yaw joints (no
roll or tip) so the task is walking, not balancing.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.single
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .config import SingleWalkConfig


def build_single_xml(cfg: SingleWalkConfig | None = None, world_xml: str = "") -> str:
    c = cfg or SingleWalkConfig()
    r = c.module_size / 2.0
    arm_quat = "0.7071068 -0.7071068 0 0"   # capsule axis Z -> arm +Y

    def arm(name: str, quat: str = "") -> str:
        q = f' quat="{quat}"' if quat else ""
        return f"""      <body name="{name}"{q}>
        <joint name="{name}_yaw" type="hinge" axis="0 0 1" range="-{c.yaw_limit} {c.yaw_limit}"/>
        <joint name="{name}_pitch" type="hinge" axis="1 0 0" range="{c.pitch_min} {c.pitch_max}"/>
        <geom name="{name}_g" type="capsule" size="{c.arm_radius} {c.arm_half_len}"
              pos="0 {c.arm_center} 0" quat="{arm_quat}" mass="{c.arm_mass}"
              friction="{c.arm_friction} 0.01 0.001" priority="1"/>
      </body>"""

    return f"""<mujoco model="single_walker">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{c.dt}" gravity="0 0 -9.81" integrator="implicitfast"
          iterations="80" cone="elliptic" impratio="10"/>
  <default>
    <joint type="hinge" damping="0.00005" armature="0.000005"/>
    <geom type="sphere" friction="{c.floor_friction} 0.005 0.0001"
          solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"
          friction="{c.floor_friction} 0.005 0.0001"/>
{world_xml}    <body name="core" pos="0 0 {r}">
      <joint name="core_x" type="slide" axis="1 0 0" damping="0.002"/>
      <joint name="core_y" type="slide" axis="0 1 0" damping="0.002"/>
      <joint name="core_z" type="slide" axis="0 0 1" damping="0.02"/>
      <joint name="core_yaw" type="hinge" axis="0 0 1" damping="0.000002"
             armature="0.0000001"/>
      <geom name="core_g" type="sphere" size="{r}" mass="{c.ball_mass}"
            friction="{c.floor_friction} 0.005 0.0001"/>
      <!-- Right arm along +Y; left arm body is turned 180 deg so it points -Y. -->
{arm("aR")}
{arm("aL", "0 0 0 1")}
    </body>
  </worldbody>
  <contact>
    <!-- the two arm roots sit inside the ball; they must not collide with each other -->
    <exclude body1="aR" body2="aL"/>
  </contact>
  <actuator>
    <position name="aR_yaw" joint="aR_yaw" kp="{c.yaw_kp}" kv="{c.yaw_kv}"
              forcerange="-{c.yaw_force} {c.yaw_force}"
              ctrlrange="-{c.yaw_limit} {c.yaw_limit}"/>
    <position name="aR_pitch" joint="aR_pitch" kp="{c.pitch_kp}" kv="{c.pitch_kv}"
              forcerange="-{c.pitch_force} {c.pitch_force}"
              ctrlrange="{c.pitch_min} {c.pitch_max}"/>
    <position name="aL_yaw" joint="aL_yaw" kp="{c.yaw_kp}" kv="{c.yaw_kv}"
              forcerange="-{c.yaw_force} {c.yaw_force}"
              ctrlrange="-{c.yaw_limit} {c.yaw_limit}"/>
    <position name="aL_pitch" joint="aL_pitch" kp="{c.pitch_kp}" kv="{c.pitch_kv}"
              forcerange="-{c.pitch_force} {c.pitch_force}"
              ctrlrange="{c.pitch_min} {c.pitch_max}"/>
  </actuator>
</mujoco>"""


class SingleWalkEnv:
    """One module rows its two physical arms on the floor to a goal point."""

    n = 1
    act_dim = 4
    obs_dim = 18

    def __init__(self, cfg: SingleWalkConfig | None = None, seed: int = 0,
                 world_xml: str = ""):
        self.cfg = cfg or SingleWalkConfig()
        self.rng = np.random.default_rng(seed)
        self.world_xml = world_xml
        self.model = mujoco.MjModel.from_xml_string(build_single_xml(self.cfg, world_xml))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.joint = {m.joint(i).name: i for i in range(m.njnt)}
        self.qadr = np.array([m.jnt_qposadr[self.joint[n]]
                              for n in ("core_x", "core_y", "core_z", "core_yaw",
                                        "aR_yaw", "aR_pitch", "aL_yaw", "aL_pitch")])
        self.vadr = np.array([m.jnt_dofadr[self.joint[n]]
                              for n in ("core_x", "core_y", "core_z", "core_yaw",
                                        "aR_yaw", "aR_pitch", "aL_yaw", "aL_pitch")])
        self.arm_geoms = {m.geom("aR_g").id, m.geom("aL_g").id}
        self.floor_geom = m.geom("floor").id
        # every geom on the world body (floor, posts, steps) is a support
        self.static_geoms = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == 0}
        self.goal = np.array([self.cfg.goal_x, self.cfg.goal_y])
        self.steps = 0
        self.prev_dist = 0.0
        self.max_z = -1.0
        self.contact_ticks = 0
        self.contact_segments = 0
        self._contact_open = False
        self._contact_gap = 0
        self.last_action = np.zeros((1, self.act_dim))
        self._obs = None

    # ------------------------------------------------------------------ state
    def qpos(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    def qvel(self) -> np.ndarray:
        return self.data.qvel[self.vadr].copy()

    @property
    def x(self) -> float:
        return float(self.data.qpos[self.qadr[0]])

    @property
    def y(self) -> float:
        return float(self.data.qpos[self.qadr[1]])

    @property
    def z(self) -> float:
        return float(self.data.qpos[self.qadr[2]])

    @property
    def yaw(self) -> float:
        return float(self.data.qpos[self.qadr[3]])

    def arm_dirs(self) -> np.ndarray:
        """World direction of the +Y arm axis for both arms, shape (2, 3)."""
        out = []
        for name in ("aR", "aL"):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            out.append(self.data.xmat[bid].reshape(3, 3)[:, 1].copy())
        return np.asarray(out)

    def arm_tips(self) -> np.ndarray:
        dirs = self.arm_dirs()
        centre = np.array([self.x, self.y, self.z + self.cfg.module_size / 2.0])
        return centre[None, :] + dirs * self.cfg.arm_tip

    def arm_contact(self) -> bool:
        for k in range(int(self.data.ncon)):
            c = self.data.contact[k]
            pair = {int(c.geom1), int(c.geom2)}
            if (pair & self.arm_geoms) and (pair & self.static_geoms):
                return True
        return False

    def goal_error_mm(self) -> float:
        return 1000.0 * float(math.hypot(self.goal[0] - self.x, self.goal[1] - self.y))

    def success(self) -> bool:
        return self.goal_error_mm() <= self.cfg.success_tol * 1000.0

    def formed(self) -> bool:
        return self.success()

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.data = mujoco.MjData(self.model)
        q = np.zeros(8)
        q[0] = self.rng.uniform(-c.spawn_jitter, c.spawn_jitter)
        q[1] = self.rng.uniform(-c.spawn_jitter, c.spawn_jitter)
        q[2] = 0.0
        q[3] = self.rng.uniform(-c.spawn_yaw, c.spawn_yaw)
        # arms start just above floor contact; zero action lowers them to contact
        q[5] = c.contact_pitch + 0.06
        q[7] = c.contact_pitch + 0.06
        self.data.qpos[:] = q
        self.data.qvel[:] = 0.0
        cp = c.contact_pitch
        self.data.ctrl[:] = self._ctrl_from_angles(0.0, cp, 0.0, cp)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.prev_dist = float(np.linalg.norm(self._xy() - self.goal))
        self.max_z = self.z
        self.contact_ticks = 0
        self.contact_segments = 0
        self._contact_open = False
        self._contact_gap = 0
        self.last_action[:] = 0.0
        self._obs = None
        return self.obs()

    def _xy(self) -> np.ndarray:
        return np.array([self.x, self.y])

    # ------------------------------------------------------------------- step
    def _ctrl_from_angles(self, ry: float, rp: float, ly: float, lp: float) -> np.ndarray:
        return np.array([ry, rp, ly, lp], dtype=np.float64)

    def _pitch_from_action(self, a: float) -> float:
        # action 0 keeps the oar on the floor; positive lifts it clear, negative
        # presses it.  The press depth is capped at press_limit so the two arm
        # tips cannot lift the ball off the floor (see SingleWalkConfig).
        cp = self.cfg.contact_pitch
        if a >= 0.0:
            return cp + a * (0.0 - cp)
        return cp - abs(a) * self.cfg.press_limit

    def _ctrl_from_action(self, a: np.ndarray) -> np.ndarray:
        c = self.cfg
        return self._ctrl_from_angles(a[0] * c.yaw_limit, self._pitch_from_action(float(a[1])),
                                      a[2] * c.yaw_limit, self._pitch_from_action(float(a[3])))

    def step(self, action: np.ndarray):
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(self.act_dim), -1.0, 1.0)
        self.last_action = a.reshape(1, self.act_dim).copy()
        self.data.ctrl[:] = self._ctrl_from_action(a)
        for _ in range(c.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        self.max_z = max(self.max_z, self.z)
        contact = self.arm_contact()
        if contact:
            self.contact_ticks += 1
            if not self._contact_open:
                self.contact_segments += 1
                self._contact_open = True
            self._contact_gap = 0
        else:
            self._contact_gap += 1
            if self._contact_gap > c.contact_gap:
                self._contact_open = False

        xy = self._xy()
        dist = float(np.linalg.norm(xy - self.goal))
        progress = self.prev_dist - dist
        self.prev_dist = dist
        q = self.qpos()
        v = self.qvel()
        yaw = float(q[3])
        # Progress only pays in full while an arm tip is on the floor; a free
        # glide earns little.  The contact term rewards keeping the tips down,
        # and the height term keeps the underside on the floor.
        r = (20.0 * progress / c.module_size * (1.0 if contact else 0.15)
             + 0.02 * float(contact)
             - 0.001 * float(np.mean(a * a))
             - 0.005 * yaw * yaw
             - 2.0 * max(0.0, self.z / 0.0004) ** 2)
        done = self.steps >= c.max_steps
        hit = self.success()
        if self.z * 1000.0 > c.z_fail_mm:
            # the module left the floor: this episode does not count as a walk
            r -= 5.0
            done = True
            hit = False
        elif hit:
            r += 10.0
            done = True
        info = {
            "goal_error_mm": self.goal_error_mm(),
            "z_mm": self.z * 1000.0,
            "zmax_mm": self.max_z * 1000.0,
            "arm_contact": int(contact),
            "contact_ticks": self.contact_ticks,
            "contact_segments": self.contact_segments,
            "success": bool(hit),
        }
        self._obs = None
        return self.obs(), np.array([r], dtype=np.float32), done, info

    # -------------------------------------------------------------------- obs
    def obs(self) -> np.ndarray:
        if self._obs is not None:
            return self._obs
        c = self.cfg
        q = self.qpos()
        v = self.qvel()
        yaw = float(q[3])
        o = np.array([
            (self.goal[0] - q[0]) / c.module_size,
            (self.goal[1] - q[1]) / c.module_size,
            math.cos(yaw),
            math.sin(yaw),
            v[0] / c.v_max,
            v[1] / c.v_max,
            v[3] / c.yaw_max,
            q[2] / c.module_size,
            v[2] / c.vz_max,
            q[4] / c.yaw_limit,
            q[5] / max(1e-6, abs(c.pitch_min)),
            q[6] / c.yaw_limit,
            q[7] / max(1e-6, abs(c.pitch_min)),
            v[4] / c.arm_rate_max,
            v[5] / c.arm_rate_max,
            v[6] / c.arm_rate_max,
            v[7] / c.arm_rate_max,
            float(c.max_steps - self.steps) / float(c.max_steps),
        ], dtype=np.float64)
        self._obs = np.clip(o, -10.0, 10.0).reshape(1, self.obs_dim).astype(np.float32)
        return self._obs


class RowGait:
    """Scripted physical rowing gait: plant both arms, row, lift, recover.

    It reads the goal error from the observation to choose each stroke length
    and holds once the module is inside the goal radius.  No training is used.
    During the power stroke the arm tips press slightly past floor contact so
    they grip; the ball stays down because the press is below its own weight.
    """

    PLANT = 8             # ticks to lower both arms gently onto the floor
    POWER = 30            # ticks of floor-contact rowing stroke
    RAISE = 6             # ticks to lift the arms clear
    RECOVER = 22          # ticks to swing the lifted arms back
    PRESS = 0.04          # rad past contact pitch: tip grip without lifting the ball
    STOP_MM = 9.0         # stop rowing inside this goal error
    MIN_THETA = 0.08
    MAX_THETA = 0.55
    SLIP = 0.85           # ball advance is a bit less than the tip arc
    LIFT_PITCH = 0.0

    def __init__(self, cfg: SingleWalkConfig | None = None):
        self.cfg = cfg or SingleWalkConfig()
        self.k = 0
        self.theta = 0.0
        self.sign = 1.0
        self.settled = False

    def _norm_pitch(self, p: float) -> float:
        c = self.cfg
        cp = c.contact_pitch
        if p >= cp:
            return float(np.clip((p - cp) / (0.0 - cp), -1.0, 1.0))
        return float(np.clip((p - cp) / c.press_limit, -1.0, 1.0))

    def _start_stroke(self, obs) -> None:
        c = self.cfg
        ex = float(obs[0, 0]) * c.module_size
        ey = float(obs[0, 1]) * c.module_size
        if math.hypot(ex, ey) * 1000.0 <= self.STOP_MM:
            self.settled = True
            self.theta = 0.0
            self.sign = 1.0
            return
        self.settled = False
        self.sign = 1.0 if ex >= 0.0 else -1.0
        arc = 2.0 * c.arm_tip
        self.theta = float(np.clip(
            math.asin(min(1.0, abs(ex) * self.SLIP / arc)),
            self.MIN_THETA, self.MAX_THETA))

    def __call__(self, obs, _t: int = 0) -> np.ndarray:
        c = self.cfg
        cp = c.contact_pitch
        lift = self.LIFT_PITCH
        press = cp - self.PRESS
        n_plant, n_pow, n_raise, n_rec = self.PLANT, self.POWER, self.RAISE, self.RECOVER
        cyc = n_plant + n_pow + n_raise + n_rec
        k = self.k
        if k == 0 or k >= cyc:
            if k >= cyc:
                k = 0
            self._start_stroke(obs)
            self.k = 0
        th = 0.0
        pitch = lift
        if not self.settled:
            if k < n_plant:
                f = (k + 1) / n_plant
                f = f * f * (3.0 - 2.0 * f)
                th = -self.sign * self.theta
                pitch = lift + (press - lift) * f
            elif k < n_plant + n_pow:
                f = (k - n_plant + 1) / n_pow
                th = self.sign * self.theta * (-1.0 + 2.0 * f)
                pitch = press
            elif k < n_plant + n_pow + n_raise:
                f = (k - n_plant - n_pow + 1) / n_raise
                f = f * f * (3.0 - 2.0 * f)
                th = self.sign * self.theta
                pitch = press + (lift - press) * f
            else:
                f = (k - n_plant - n_pow - n_raise + 1) / n_rec
                th = self.sign * self.theta * (1.0 - 2.0 * f)
                pitch = lift
        self.k = k + 1
        return np.array([[
            th / c.yaw_limit,
            self._norm_pitch(pitch),
            -th / c.yaw_limit,
            self._norm_pitch(pitch),
        ]], dtype=np.float64)


def export_single_scene(env: SingleWalkEnv, policy_fn, path, fps: int | None = None,
                        seed: int | None = None, boxes: list | None = None,
                        tail_ticks: int = 0, hold_fn=None, target_z: float = 0.0) -> dict:
    """Record one single-module rollout for the 3D viewer, with real arm poses.

    ``boxes`` adds static scene geometry (posts, steps) to the scene payload.
    ``tail_ticks`` keeps recording after the episode ends with ``hold_fn`` so a
    finished rollout settles instead of freezing on the last moving frame.
    """
    import json
    from pathlib import Path

    if fps is None:
        fps = int(round(1.0 / (env.cfg.dt * env.cfg.frame_skip)))
    obs = env.reset(seed=seed)
    frames = []
    zmax = 0.0
    arm_touch = 0

    def record(info):
        dirs = env.arm_dirs()
        frames.append({
            "m": [[round(env.x, 5), round(env.y, 5), round(env.yaw, 5)]],
            "z": [round(env.z, 5)],
            "d": [[[round(float(v), 5) for v in dirs[0]],
                   [round(float(v), 5) for v in dirs[1]]]],
            "c": int(info["arm_contact"]),
            "w": [],
        })

    for t in range(env.cfg.max_steps):
        action = policy_fn(obs, t)
        obs, _, done, info = env.step(action)
        record(info)
        zmax = max(zmax, info["zmax_mm"])
        arm_touch += int(info["arm_contact"])
        if done:
            break
    reached = bool(env.success())
    if tail_ticks and hold_fn is not None:
        for t in range(tail_ticks):
            obs, _, _, info = env.step(hold_fn(obs, t))
            record(info)
            arm_touch += int(info["arm_contact"])
    payload = {
        "module_size": env.cfg.module_size,
        "module_height": env.cfg.module_size,
        "pitch": env.cfg.module_size,
        "fps": fps,
        "targets": [[env.cfg.goal_x, env.cfg.goal_y, target_z, 0.0]],
        "boxes": boxes or [],
        "frames": frames,
        "docked": 0,
        "total_pairs": 0,
        "rms_mm": round(env.goal_error_mm(), 2),
        "formed": bool(reached and env.success()),
        "zmax_mm": round(zmax, 3),
        "arm_contact_frames": arm_touch,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


if __name__ == "__main__":
    env = SingleWalkEnv()
    gait = RowGait(env.cfg)
    obs = env.reset(seed=3)
    for t in range(env.cfg.max_steps):
        obs, r, done, info = env.step(gait(obs, t))
        if done:
            break
    print(f"single walk: goal err {info['goal_error_mm']:.1f} mm, "
          f"success {info['success']}, zmax {info['zmax_mm']:.3f} mm, "
          f"steps {env.steps}")
