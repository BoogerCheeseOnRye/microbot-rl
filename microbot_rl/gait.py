"""Scripted caterpillar gait on the collision-solid plant.

A hand-written version of the gait the RL walker has to discover: release the
rear module, let it thrust up over the body, fly it forward along the line
axis, set it down on the register in front and let the keyed magnet + EPM latch
close.  All distances scale with the ball pitch (25 mm baseline).

    PYTHONPATH=. .venv/bin/python -m microbot_rl.gait
"""

from __future__ import annotations

import math

import numpy as np

from .config import EnvConfig
from .env import wrap_angle
from .walk import WalkEnv


class Gait:
    """Phase machine: release -> climb -> travel -> descend -> settle."""

    PUSH = 0.60          # minimum planar command while stopped (beats floor friction)

    def __init__(self, env: WalkEnv):
        self.env = env
        self.phase = "release"
        self.timer = 0
        self.rear = 0
        self.lead = 0.0
        self.lead_pos = np.zeros(2)
        self.axis = np.array([1.0, 0.0])
        self.yaw_axis = 0.0

    def _aim(self) -> None:
        """Pick the rear module, the front of the line and the line axis."""
        env = self.env
        p3 = env.poses3()
        pose = env.poses()
        members = sorted({m for pair in env.welded for m in pair})
        if members:
            members = sorted({m for pair in env.welded for m in pair})
            self.yaw_axis = float(np.mean(pose[members, 2]))
        else:
            self.yaw_axis = float(np.mean(pose[:, 2]))
        self.axis = np.array([math.cos(self.yaw_axis), math.sin(self.yaw_axis)])
        proj = p3[:, :2] @ self.axis
        self.rear = int(np.argmin(proj))
        front = int(np.argmax(proj))
        self.lead = float(proj[front])
        self.lead_pos = p3[front, :2].copy()

    def _next(self) -> None:
        order = ["release", "climb", "travel", "descend", "settle"]
        self.phase = order[(order.index(self.phase) + 1) % len(order)]
        self.timer = 0
        if self.phase == "release":
            self._aim()

    def _target_xy(self) -> np.ndarray:
        return self.lead_pos + 1.01 * self.env.cfg.pitch * self.axis

    def _drive(self, err: float, vel: float) -> float:
        pitch = self.env.cfg.pitch
        cmd = float(err / (0.25 * pitch))
        if abs(cmd) < self.PUSH and abs(err) > 2e-4 and abs(vel) < 0.015:
            cmd = self.PUSH * (1.0 if err > 0 else -1.0)
        return float(np.clip(cmd, -1.0, 1.0))

    def __call__(self, obs, _t: int = 0) -> np.ndarray:
        env = self.env
        a = np.zeros((env.n, env.act_dim))
        self.timer += 1
        if self.phase == "release" and self.timer == 1:
            self._aim()                # the episode starts mid-cycle: aim first
        r, z = self.rear, float(env.z[self.rear])
        pitch = env.cfg.pitch
        h = env.cfg.hover

        def hold(target_z: float) -> float:
            vz = float(env.velocities()[r, 2])
            return float(np.clip(h + np.clip((target_z - z) / (0.5 * pitch), -1, 1) * 0.40
                                 - 2.0 * vz, 0.0, 1.0))

        def hold_xy() -> None:
            target = self._target_xy()
            pos = env.poses3()[r, :2]
            v = env.velocities()[r, :2]
            for d in (0, 1):
                a[r, d] = self._drive(float(target[d] - pos[d]), float(v[d]))

        def hold_yaw() -> None:
            a[r, 3] = float(np.clip(wrap_angle(self.yaw_axis - env.poses()[r, 2]) / 0.4, -1, 1))

        if self.phase == "release":
            a[r, 4] = 1.0
            if self.timer >= 3:
                self._next()
        elif self.phase == "climb":
            # clear the body: one module height plus clearance
            a[r, 2] = hold(1.5 * pitch)
            hold_yaw()
            if z > 1.4 * pitch or self.timer > 120:
                self._next()
        elif self.phase == "travel":
            # fly along the line axis to one pitch in front of the leader
            target = self._target_xy()
            pos = env.poses3()[r, :2]
            v = env.velocities()[r, :2]
            for d in (0, 1):
                a[r, d] = self._drive(float(target[d] - pos[d]), float(v[d]))
            a[r, 2] = hold(1.35 * pitch)
            hold_yaw()
            exy = float(np.linalg.norm(target - pos))
            speed = float(np.linalg.norm(v))
            if (exy < 0.04 * pitch and speed < 0.015) or self.timer > 320:
                self._next()
        elif self.phase == "descend":
            # let gravity do the work, then catch it just above the floor
            hold_xy()
            hold_yaw()
            a[r, 2] = hold(0.002) if z < 0.5 * pitch else 0.0
            if z < 0.15 * pitch or self.timer > 90:
                self._next()
        else:  # settle: hold the register until the keyed magnet + latch close
            hold_xy()
            hold_yaw()
            if self.timer > 60:
                self._next()
        return a


def env_and_gait(max_steps: int = 900):
    env = WalkEnv(EnvConfig(max_steps=max_steps), seed=0)
    return env, Gait(env)


if __name__ == "__main__":
    env, gait = env_and_gait()
    obs = env.reset(seed=3)
    for _ in range(env.cfg.max_steps):
        obs, _, done, _ = env.step(gait(obs))
        if done:
            break
    print(f"walk: goal err {env.goal_error_mm():.1f} mm, welds {len(env.welded)}, "
          f"formed {env.formed()}, rms {env.rms_error_mm():.1f}, release {env.release_energy:.2f} J")
