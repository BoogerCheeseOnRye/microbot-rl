"""Scripted assembler: one hand-written controller that flies shards into place.

Not a learned policy — it is the sanity demo that proves the plant can do the
thing it was built for: shards sliding on the floor *and* thrusting up onto a
second layer, with real contacts doing the collision work and welds holding the
structure together.

One shard moves at a time (a real assembler would do the same); everything else
holds station.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.scripted stack4
"""

from __future__ import annotations

import numpy as np

from .env import make_env, wrap_angle


class Sequencer:
    """Command one free shard at a time towards its slot until it latches."""

    def __init__(self, env):
        self.env = env
        self.current: int | None = None
        self.last_welds = -1
        self.hold = 0        # steps spent parked on target before handing over
        self.placed: set[int] = set()   # arrived; leave it alone and move on

    def _docked(self) -> set[int]:
        return {m for pair in self.env.welded for m in pair}

    def _pick(self) -> int | None:
        env = self.env
        docked = self._docked()
        free = [k for k in range(env.n) if k not in docked and k not in self.placed]
        if not free:
            return None

        # prefer a shard that is adjacent to something already welded, so the
        # structure grows outwards instead of shards flying across each other
        def score(k: int) -> float:
            adj = [j for i, j, _ in env.pairs if i == k or j == k]
            near = any(x in docked for x in adj)
            return (0 if near else 1, float(np.linalg.norm(env.poses3()[k] - env.targets[k])))

        return min(free, key=score)

    def __call__(self, obs, _t: int = 0) -> np.ndarray:
        env = self.env
        a = np.zeros((env.n, env.act_dim))
        # wait a beat after each new weld so the structure settles
        if len(env.welded) > self.last_welds:
            self.last_welds = len(env.welded)
            self.current = None
            self.hold = 0

        if self.current is None or self.current in self._docked():
            self.current = self._pick()
            self.hold = 0
        k = self.current
        if k is None:
            return a

        p = env.poses3()
        docked = self._docked()
        for m in range(env.n):
            if m in docked:
                continue                       # the weld owns it now
            tgt = env.targets[m]
            err = tgt - p[m]
            err[2] = tgt[2] - env.z[m]
            # shards already on station hold there, slowly, so they keep their
            # heading and do not get shoved off by the one flying past
            g_xy, g_z = (0.04, 0.012) if m == k else (0.08, 0.03)
            lift = 0.0
            if m == k and tgt[2] > 0.5 * env.cfg.module_height and float(np.linalg.norm(err[:2])) > 0.004:
                lift = 0.014               # climb clear before crossing over
            a[m, 0] = np.clip(err[0] / g_xy, -1, 1)
            a[m, 1] = np.clip(err[1] / g_xy, -1, 1)
            a[m, 3] = np.clip(wrap_angle(0.0 - p[m, 2]) / 0.4, -1, 1)

            # vertical is thrust, not a velocity target: hover is ~1g out of the 2g
            # budget, so a shard resting where it belongs just switches off.  The
            # damping term matters: with no velocity feedback the height loop is an
            # undamped oscillator and the shard sails off the top of the frame.
            if tgt[2] <= 0.001 and lift <= 0.0:
                az = 0.0                     # its slot is on the floor: stay grounded
            else:
                az = (env.cfg.hover + np.clip((err[2] + lift) / 0.008, -1, 1) * 0.28
                      - 3.0 * float(env.velocities()[m, 2]))
            a[m, 2] = float(np.clip(az, 0.0, 1.0))

        # hand over once it is on station *and* facing the lattice, then give the
        # latch a beat to snap the pair into register
        tgt = env.targets[k]
        err = tgt - p[k]
        err[2] = tgt[2] - env.z[k]
        on_station = float(np.linalg.norm(err)) < 0.002 and abs(float(p[k, 2])) < 0.08
        if on_station:
            self.hold += 1
            if self.hold > 20:
                self.placed.add(k)
                self.current = None
        else:
            self.hold = 0
        return a


def env_and_policy(shape: str, max_steps: int = 1000):
    """Build the shape and the scripted controller that assembles it."""
    env = make_env(shape, seed=0, max_steps=max_steps)
    return env, Sequencer(env)


def main() -> None:
    import sys

    shape = sys.argv[1] if len(sys.argv) > 1 else "stack4"
    env, policy = env_and_policy(shape)
    obs = env.reset(seed=7)
    for _ in range(env.cfg.max_steps):
        obs, _, done, _ = env.step(policy(obs))
        if done:
            break
    print(f"{shape}: docked {env.dock_fraction():.2f} rms {env.rms_error_mm():.1f}mm "
          f"formed {env.formed()}")


if __name__ == "__main__":
    main()
