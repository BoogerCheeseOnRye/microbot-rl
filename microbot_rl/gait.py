"""Scripted arm-crawl gait on the ground-only plant.

All four welded modules row on the floor together.  No release, no vertical
thrust and no flight: the arm traction drives the welded line's centroid to the
goal and the line stays on the floor for the whole rollout.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.gait
"""

from __future__ import annotations

import numpy as np

from .config import EnvConfig
from .walk import WalkEnv


class Gait:
    """Planar arm-crawl controller: row the whole line to the goal on the floor."""

    CRAWL = 0.80         # command above floor-friction stiction; tracks ~0.04 m/s

    def __init__(self, env: WalkEnv):
        self.env = env
        self.yaw0 = 0.0

    def __call__(self, obs, _t: int = 0) -> np.ndarray:
        env = self.env
        a = np.zeros((env.n, env.act_dim))
        pose = env.poses3()
        vel = env.velocities()
        centroid = pose[:, :2].mean(axis=0)
        err = env.goal - centroid
        dist = float(np.linalg.norm(err))

        # velocity demand toward the goal, limited to a visible crawl speed
        vmax = env.cfg.v_max
        v_cap = self.CRAWL * vmax
        if dist > 1e-6:
            # keep enough velocity error to beat the floor's static friction
            speed = min(v_cap, max(0.045, 2.5 * dist))
            v = err / dist * speed
        else:
            v = np.zeros(2)
        a[:, 0] = float(np.clip(v[0] / vmax, -1.0, 1.0))
        a[:, 1] = float(np.clip(v[1] / vmax, -1.0, 1.0))
        # hold heading gently; the arms row as a rigid welded line
        a[:, 2] = 0.0
        a[:, 3] = float(np.clip(-vel[:, 3].mean() * 0.05, -0.4, 0.4))
        a[:, 4] = 0.0
        return a


def env_and_gait(max_steps: int = 900):
    env = WalkEnv(EnvConfig(max_steps=max_steps), seed=0)
    return env, Gait(env)


if __name__ == "__main__":
    env, gait = env_and_gait()
    obs = env.reset(seed=3)
    zmax = 0.0
    for _ in range(env.cfg.max_steps):
        obs, _, done, _ = env.step(gait(obs))
        zmax = max(zmax, float(env.z.max()))
        if done:
            break
    print(f"walk: goal err {env.goal_error_mm():.1f} mm, welds {len(env.welded)}, "
          f"formed {env.formed()}, rms {env.rms_error_mm():.1f}, zmax {zmax * 1000:.2f} mm, "
          f"steps {env.steps}")
