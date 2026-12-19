"""Scripted caterpillar gait on the collision-solid plant.

A hand-written version of the gait the RL walker has to discover: release the
rear shard, let it thrust up over the body, fly it forward, set it down in front
and let the latch close.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.gait
"""

from __future__ import annotations

import numpy as np

from .config import EnvConfig
from .walk import WalkEnv


class Gait:
    """Phase machine: release -> climb -> travel -> descend -> settle."""

    def __init__(self, env: WalkEnv):
        self.env = env
        self.phase = "release"
        self.timer = 0
        self.rear = 0
        self.lead = 0.0

    def _aim(self) -> None:
        """Pick the rear shard and the front of the line for the next step."""
        p = self.env.poses()
        self.rear = int(np.argmin(p[:, 0]))
        self.lead = float(p[:, 0].max())

    def _next(self) -> None:
        order = ["release", "climb", "travel", "descend", "settle"]
        self.phase = order[(order.index(self.phase) + 1) % len(order)]
        self.timer = 0
        if self.phase == "release":
            self._aim()

    def __call__(self, obs, _t: int = 0) -> np.ndarray:
        env = self.env
        a = np.zeros((env.n, env.act_dim))
        self.timer += 1
        if self.phase == "release" and self.timer == 1:
            self._aim()                # the episode starts mid-cycle: aim first
        r, z = self.rear, float(env.z[self.rear])

        # vertical is thrust: hover_boost is 1g, everything else adds or removes lift,
        # and 0 means the shard falls under gravity
        h = env.cfg.hover

        def hold(target_z: float) -> float:
            vz = float(env.velocities()[r, 2])
            return float(np.clip(h + np.clip((target_z - z) / 0.006, -1, 1) * 0.40
                                 - 1.6 * vz, 0.0, 1.0))

        if self.phase == "release":
            a[r, 4] = 1.0
            if self.timer >= 3:
                self._next()
        elif self.phase == "climb":
            # clear the body: the shard is 12.6 mm thick, so 19 mm of air is enough
            a[r, 2] = hold(0.019)
            if z > 0.018 or self.timer > 60:
                self._next()
        elif self.phase == "travel":
            step = 1.3 * env.cfg.pitch          # one ball pitch plus clearance
            a[r, 0] = 1.0 if env.poses()[r, 0] < self.lead + step else 0.0
            a[r, 2] = hold(0.017)
            if env.poses()[r, 0] >= self.lead + step or self.timer > 220:
                self._next()
        elif self.phase == "descend":
            # let gravity do the work, then catch it just above the floor
            a[r, 2] = hold(0.002) if z < 0.008 else 0.0
            if z < 0.003 or self.timer > 60:
                self._next()
        else:  # settle: the magnet drags it the last millimetre into the register
            if self.timer > 45:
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
          f"formed {env.formed()}, rms {env.rms_error_mm():.1f} mm")
