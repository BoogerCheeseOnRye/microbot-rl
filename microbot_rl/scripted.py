"""Scripted assembler: one hand-written controller that flies shards into place.

Not a learned policy — it is the sanity demo that proves the plant can do the
thing it was built for: balls sliding on the floor *and* thrusting up onto a
second layer, with real contacts doing the collision work and welds holding the
structure together.

One module moves at a time (a real assembler would do the same); everything else
parks where it is with thrusters off, except a module already on station, which
keeps station (position and heading) with its own thrusters until the magnets
close the latch.  Nothing is teleported: the latch freezes the pose the physics
reached.  If the active module is blocked by a
parked neighbour on its way to its slot it lifts, flies over and drops into its
slot, where its ball touches the neighbour's ball and the weld closes.

All distances scale with the ball pitch, so the same controller works for any
shape on the 12.6 mm ball lattice.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.scripted stack4
"""

from __future__ import annotations

import numpy as np

from .env import make_env, wrap_angle


class Sequencer:
    """Command one free module at a time towards its slot until it latches."""

    def __init__(self, env):
        self.env = env
        self.current: int | None = None
        self.last_welds = -1
        self.hold = 0        # steps spent parked on target before handing over
        self.stall = 0       # steps the active module has been blocked
        self.descending = False   # aligned over an elevated slot, dropping in
        self.placed: set[int] = set()   # arrived; leave it alone and move on

    def _docked(self) -> set[int]:
        return {m for pair in self.env.welded for m in pair}

    def _pick(self) -> int | None:
        env = self.env
        docked = self._docked()
        free = [k for k in range(env.n) if k not in docked and k not in self.placed]
        if not free:
            return None

        # grow the structure from the ground up and outwards: prefer a module
        # whose slot is adjacent to a module already welded or on station, then
        # a floor-level slot, then the nearest one.  Bottom layers finish before
        # anything is stacked on them, so a upper module never welds to an
        # overhanging partner before its base is in place.
        def score(k: int) -> tuple:
            adj = [j if i == k else i for i, j, _ in env.pairs if k in (i, j)]
            near = any(x in docked or x in self.placed for x in adj)
            level = int(round(float(env.targets[k, 2]) / (0.5 * env.cfg.module_height)))
            return (0 if near else 1, level, float(np.linalg.norm(env.poses3()[k] - env.targets[k])))

        return min(free, key=score)

    def __call__(self, obs, _t: int = 0) -> np.ndarray:
        env = self.env
        a = np.zeros((env.n, env.act_dim))
        # wait a beat after each new weld so the structure settles
        if len(env.welded) > self.last_welds:
            self.last_welds = len(env.welded)
            self.current = None
            self.hold = 0
            self.stall = 0

        if self.current is None or self.current in self._docked():
            self.current = self._pick()
            self.hold = 0
            self.stall = 0
            self.descending = False
        k = self.current
        if k is None:
            return a

        pitch = env.cfg.pitch
        height = env.cfg.module_height
        hov = env.cfg.hover
        p = env.poses3()
        yaw = env.poses()[:, 2]
        docked = self._docked()

        g_xy = 0.5 * pitch

        def drive(d: int, err_d: float, v_d: float) -> float:
            # stiff gain plus a small breakaway push: floor friction (mu 0.20)
            # and ball-on-ball friction (mu 0.05) eat tiny commands, so when a
            # module is nearly stopped a fraction of a millimetre off its slot
            # it still asks for a real push -- but only while stopped, otherwise
            # the fixed push would relay-chatter around the slot
            cmd = float(err_d / g_xy)
            if abs(cmd) < 0.36 and abs(err_d) > 2e-4 and abs(v_d) < 0.015:
                cmd = 0.36 * (1.0 if err_d > 0 else -1.0)
            return float(np.clip(cmd, -1, 1))

        # everyone except the active module:
        #  * a module already on station keeps station: it holds its slot and
        #    heading with its own thrusters until the magnets close the latch
        #    (contacts from an arriving neighbour would otherwise spin it away);
        #  * any other waiting module parks with planar thrusters off and holds
        #    its height only if it happens to be off the floor.
        for m in range(env.n):
            if m == k or m in docked:
                continue
            if m in self.placed:
                hm = env.targets[m] - p[m]
                vm = env.velocities()[m]
                a[m, 0] = drive(0, float(hm[0]), float(vm[0]))
                a[m, 1] = drive(1, float(hm[1]), float(vm[1]))
                a[m, 3] = float(np.clip(wrap_angle(0.0 - yaw[m]) / 0.4, -1, 1))
                if env.targets[m, 2] > 0.5 * height:
                    a[m, 2] = float(np.clip(hov + np.clip(float(hm[2]) / 0.008, -1, 1) * 0.28
                                            - 3.0 * float(vm[2]), 0.0, 1.0))
                elif env.z[m] > 0.002:
                    a[m, 2] = float(np.clip(hov - 2.0 * float(vm[2]), 0.0, 1.0))
            elif env.z[m] > 0.002:
                vz = float(env.velocities()[m, 2])
                a[m, 2] = float(np.clip(hov - 2.0 * vz, 0.0, 1.0))

        tgt = env.targets[k]
        err = tgt - p[k]
        err[2] = tgt[2] - env.z[k]
        xy = float(np.linalg.norm(err[:2]))

        # a blocked module lifts, flies over the parked neighbour and drops in
        speed = float(np.linalg.norm(env.velocities()[k, :2]))
        if xy > 0.6 * pitch and speed < 0.004:
            self.stall += 1
        else:
            self.stall = 0
        lift = 0.0
        if tgt[2] > 0.5 * height:
            # climb clear before crossing over, then drop in once aligned; the
            # hysteresis keeps it from bobbing on the threshold
            if xy < 0.08 * pitch:
                self.descending = True
            elif xy > 0.35 * pitch:
                self.descending = False
            if not self.descending:
                lift = height + 0.002
        elif self.stall > 25:
            lift = height + 0.004

        v = env.velocities()[k]
        for d in (0, 1):
            a[k, d] = drive(d, float(err[d]), float(v[d]))
        a[k, 3] = np.clip(wrap_angle(0.0 - yaw[k]) / 0.4, -1, 1)

        # vertical is thrust, not a velocity target: hover is ~1g out of the 2g
        # budget, so a module resting where it belongs just switches off.  The
        # damping term matters: with no velocity feedback the height loop is an
        # undamped oscillator and the module sails off the top of the frame.
        if tgt[2] <= 0.001 and lift <= 0.0:
            az = 0.0                         # its slot is on the floor: stay grounded
        else:
            az = (hov + np.clip((err[2] + lift) / 0.008, -1, 1) * 0.28
                  - 3.0 * float(env.velocities()[k, 2]))
        a[k, 2] = float(np.clip(az, 0.0, 1.0))

        # hand over once it is on station *and* facing the lattice; from then on
        # it keeps station until the magnets and contacts close the latch
        on_station = float(np.linalg.norm(err)) < 0.25 * pitch and abs(float(yaw[k])) < 0.04
        if on_station:
            self.hold += 1
            if self.hold > 15:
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
