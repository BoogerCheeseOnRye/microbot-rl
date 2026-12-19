"""Scripted assembler: one hand-written controller that flies shards into place.

Not a learned policy — it is the sanity demo that proves the plant can do the
thing it was built for: balls sliding on the floor *and* thrusting up onto a
second layer, with real contacts doing the collision work and welds holding the
structure together.

One module moves at a time (a real assembler would do the same); everything else
parks where it is with thrusters off, except a module already on station, which
keeps station (position and heading) with its own thrusters until the magnets
close the latch.  Nothing is teleported: the latch freezes the pose the physics
reached.

Three rules make it finish every shape on every seed:

* **Aim at the real neighbour.**  The aim point of a module is the lattice
  register measured from ONE neighbour that is already welded (or already on
  station), not from its nominal slot.  A finished cluster can sit a fraction of
  a millimetre off the nominal centre; aligning to the real ball puts this link
  exactly on its register, and the other links of the slot are then closed by
  the loop rule, which accepts the small bend the welds built into the cluster.
  The planar aim servo is stiff (full drive GH * pitch from the aim) so the
  magnets that pull towards the other neighbours' registers cannot hold the
  ball off it; a small breakaway push (PUSH) gets it past floor friction.
* **Fly over before touching.**  A rolling module that bumps a parked neighbour
  or a welded cluster shoves it (and a small cluster spins), so the active
  module looks ahead along its straight run to the aim: if any ball in its
  layer sits on that path, it climbs and flies over the whole standing structure
  before it can touch, then drops into its slot from above.  The same climb
  triggers if the distance to the aim does not fall (pushing something) or the
  hull touches a ball far from the aim.  Only being over the slot ends the
  flight.
* **Finish the last links.**  A module on station holds the register until the
  magnets latch it.  If it is shoved off, or if every module is on station but a
  link is still open, it goes back into the queue and closes the latch.
* **Join two clusters.**  If every module is already welded but the build ended
  as two separate rigid pieces, the smaller piece is flown (all its members get
  the same rigid-body command, which is what its thrusters can do) onto the
  register of the larger one until the link between them latches.

All distances scale with the ball pitch, so the same controller works for any
shape on the 12.6 mm ball lattice.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.scripted stack4
"""

from __future__ import annotations

import math

import numpy as np

from .env import make_env, wrap_angle


class Sequencer:
    """Command one free module at a time towards its slot until it latches."""

    ON_STATION = 0.10        # fraction of the pitch that counts as on the aim
    YAW_ON_STATION = 0.03    # rad heading error that counts as turned
    HOLD = 60                # ticks on the aim before handing over to the magnets
    STALL = 30               # ticks of pushing without moving before climbing over
    CONTACT_STALL = 2        # ticks touching a ball far from the aim before climbing over
    CLEAR = 0.004            # m flown above the module height when crossing
    PUSH = 0.60              # minimum planar command while stopped (beats floor friction
                             # and the small magnet pulls that can hold a ball back)
    GH = 0.25                # planar aim gain: full drive at GH * pitch from the aim.
                             # Stiff enough that the magnet pulls towards other
                             # registers cannot hold the ball off its aim.

    def __init__(self, env):
        self.env = env
        self.current: int | None = None
        self.last_welds = -1
        self.hold = 0
        self.over = False            # flying above the parked balls
        self.progress = 0            # consecutive ticks spent pushing without moving
        self.contact = 0             # consecutive ticks touching a ball far from the aim
        self.placed: set[int] = set()   # on station, holding the register
        self.carry: set[int] = set()    # welded cluster being driven as one body

    # ------------------------------------------------------------------ state
    def _docked(self) -> set[int]:
        return {m for pair in self.env.welded for m in pair}

    def _aim(self, k: int) -> tuple[np.ndarray, float]:
        """Register pose for module k: the lattice pose measured from ONE
        neighbour that is already welded (else one that is on station), else its
        nominal slot.  One anchor is enough: the rigid structure fixes every other
        link, and aiming at a single ball puts this link exactly on its register
        (the other links of the slot are then closed by the loop rule, which
        accepts the small bend the welds built into the cluster).  A welded
        module that is being driven as part of its cluster aims at a neighbour in
        ANOTHER cluster (the link to close).  Returns (position, yaw)."""
        env = self.env
        p3 = env.poses3()
        yaw = env.poses()[:, 2]
        own = env.cluster_of.get(k)
        for group in ("docked", "placed"):
            for i, j, off in env.pairs:
                if (i, j) in env.welded or (k != i and k != j):
                    continue
                other = j if k == i else i
                if group == "docked":
                    co = env.cluster_of.get(other)
                    if co is None or (own is not None and co == own):
                        continue
                elif other not in self.placed:
                    continue
                # off is target[j] - target[i]: the docked register of the pair
                aim = p3[other] - off if k == i else p3[other] + off
                if float(env.targets[k, 2]) <= 0.001:
                    aim[2] = float(env.targets[k, 2])     # floor slot: stays on the floor
                return aim, float(yaw[other])
        return env.targets[k].copy(), 0.0

    def _pick(self, docked: set[int]) -> int | None:
        env = self.env
        self.over = False
        self.progress = 0
        self.contact = 0
        self.carry = set()
        free = [k for k in range(env.n) if k not in docked and k not in self.placed]
        if free:
            # grow the structure compactly from the floor up: prefer a module
            # whose slot touches the most modules already welded or on station
            # (so a slot is never left as a pocket inside a closed ring), then
            # a floor-level slot, then the nearest one
            def score(k: int) -> tuple:
                adj = [j if i == k else i for i, j, _ in env.pairs if k in (i, j)]
                touches = sum(1 for x in adj if x in docked or x in self.placed)
                level = int(round(float(env.targets[k, 2]) / (0.5 * env.cfg.module_height)))
                return (-touches, level,
                        float(np.linalg.norm(env.poses3()[k] - env.targets[k])))

            return min(free, key=score)

        # every module is welded or on station: if a link is still open, send the
        # module closest to its slot back to close it
        open_links = [(i, j) for i, j, _ in env.pairs if (i, j) not in env.welded]
        if not open_links:
            return None
        cand = [m for m in self.placed if any(m in link for link in open_links)]
        if cand:
            m = min(cand, key=lambda m: float(np.linalg.norm(env.poses3()[m] - env.targets[m])))
            self.placed.discard(m)
            return m
        # every module is welded, but the structure ended as two (or more) rigid
        # pieces: drive the smaller piece onto the register of the larger one
        best = None
        for i, j in open_links:
            ci, cj = env.cluster_of.get(i), env.cluster_of.get(j)
            if ci is None or cj is None or ci == cj:
                continue
            ni, nj = len(env.clusters[ci].members), len(env.clusters[cj].members)
            k, other, n = (i, j, ni) if ni <= nj else (j, i, nj)
            gap = float(np.linalg.norm(env.poses3()[k] - env.poses3()[other]))
            if best is None or (n, gap) < best[0]:
                best = ((n, gap), k)
        if best is None:
            return None
        k = best[1]
        self.carry = set(env.clusters[env.cluster_of[k]].members)
        return k

    # --------------------------------------------------------------- control
    def __call__(self, obs, _t: int = 0) -> np.ndarray:
        env = self.env
        a = np.zeros((env.n, env.act_dim))
        docked = self._docked()

        # wait a beat after each new weld so the structure settles
        if len(env.welded) > self.last_welds:
            self.last_welds = len(env.welded)
            self.current = None
            self.hold = 0

        pitch = env.cfg.pitch
        height = env.cfg.module_height
        hov = env.cfg.hover
        p = env.poses3()
        yaw = env.poses()[:, 2]
        g_xy = self.GH * pitch

        # a module on station that was shoved off its register goes back into the
        # queue so it can finish its slot
        self.placed = {
            m for m in self.placed
            if m not in docked
            and float(np.linalg.norm(self._aim(m)[0][:2] - p[m, :2])) < 0.5 * pitch
        }

        if self.current is None:
            self.current = self._pick(docked)

        def drive(err_d: float, v_d: float) -> float:
            # stiff gain plus a small breakaway push: floor friction (mu 0.20)
            # and ball-on-ball friction (mu 0.05) eat tiny commands, so when a
            # module is nearly stopped a fraction of a millimetre off its aim
            # it still asks for a real push -- but only while stopped, otherwise
            # the fixed push would relay-chatter around the aim
            cmd = float(err_d / g_xy)
            if abs(cmd) < self.PUSH and abs(err_d) > 5e-5 and abs(v_d) < 0.015:
                cmd = self.PUSH * (1.0 if err_d > 0 else -1.0)
            return float(np.clip(cmd, -1, 1))

        def hold_station(m: int) -> None:
            aim_m, yaw_m = self._aim(m)
            hm = aim_m - p[m]
            hm[2] = aim_m[2] - env.z[m]
            vm = env.velocities()[m]
            a[m, 0] = drive(float(hm[0]), float(vm[0]))
            a[m, 1] = drive(float(hm[1]), float(vm[1]))
            a[m, 3] = float(np.clip(wrap_angle(yaw_m - yaw[m]) / 0.4, -1, 1))
            if env.targets[m, 2] > 0.5 * height:
                a[m, 2] = float(np.clip(hov + np.clip(float(hm[2]) / 0.008, -1, 1) * 0.28
                                        - 3.0 * float(vm[2]), 0.0, 1.0))
            elif env.z[m] > 0.002:
                a[m, 2] = float(np.clip(hov - 2.0 * float(vm[2]), 0.0, 1.0))

        # everyone except the active module:
        #  * a module already on station keeps station: it holds its register
        #    and heading with its own thrusters until the magnets close the latch;
        #  * any other waiting module parks with planar thrusters off and holds
        #    its height only if it happens to be off the floor.
        for m in range(env.n):
            if m == self.current or m in self.carry or m in docked:
                continue
            if m in self.placed:
                hold_station(m)
            elif env.z[m] > 0.002:
                vz = float(env.velocities()[m, 2])
                a[m, 2] = float(np.clip(hov - 2.0 * vz, 0.0, 1.0))

        k = self.current
        if k is None:
            return a

        aim, yaw_aim = self._aim(k)
        err = aim - p[k]
        err[2] = aim[2] - env.z[k]
        xy = float(np.linalg.norm(err[:2]))

        # flight plan: a module is blocked when its thrusters are saturated and it
        # still barely moves -- it is pushing a parked neighbour or a whole welded
        # cluster instead of travelling.  Then it climbs, flies across and drops
        # in from above.  Only being over the aim ends the climb: gaining speed
        # on the way, or nudging the obstacle along, does not.
        is_cluster = k in docked
        speed = float(np.linalg.norm(env.velocities()[k, :2]))
        pushing = max(abs(float(err[0])), abs(float(err[1]))) > 0.8 * g_xy
        if is_cluster:
            self.over = False
            self.progress = 0
            self.contact = 0
        else:
            # touching another module (not the floor) while still far from the
            # aim means the ball in front is in the way -- a parked neighbour or
            # a cluster that this module would otherwise bulldoze
            touching = False
            b = int(env.body_ids[k])
            for ci in range(int(env.data.ncon)):
                c = env.data.contact[ci]
                b1 = int(env.model.geom_bodyid[c.geom1])
                b2 = int(env.model.geom_bodyid[c.geom2])
                if b1 == b:
                    other = b2
                elif b2 == b:
                    other = b1
                else:
                    continue
                if other != 0:
                    touching = True
                    break
            if xy > 0.3 * pitch and pushing and speed < 0.03:
                self.progress += 1
            else:
                self.progress = 0
            if xy > 0.15 * pitch and touching:
                self.contact += 1
            else:
                self.contact = 0
            # look ahead along the straight run to the aim: if a ball in this
            # layer sits on that path, climb and fly over it now, before the
            # hull touches it.  A rolling ball that bumps a parked neighbour or
            # a cluster shoves it (and a small cluster spins) before any stall
            # or contact counter can react; a clean fly-over never touches it.
            blocked = False
            if not self.over and xy > 0.15 * pitch:
                a2 = p[k, :2]
                seg = aim[:2] - a2
                L2 = float(seg @ seg)
                if L2 > 1e-12:
                    for m in range(env.n):
                        if m == k or abs(float(p[m, 2]) - float(aim[2])) > 0.5 * height:
                            continue
                        d2 = p[m, :2] - a2
                        t = float(np.clip((d2 @ seg) / L2, 0.0, 1.0))
                        gap = float(np.linalg.norm(d2 - t * seg))
                        left = (1.0 - t) * math.sqrt(L2)
                        if gap < pitch - 0.4e-3 and left > 0.15 * pitch:
                            blocked = True
                            break
            if not self.over and (blocked or self.progress > self.STALL
                                  or self.contact > self.CONTACT_STALL):
                self.over = True
                self.progress = 0
                self.contact = 0
        if self.over and xy < self.ON_STATION * pitch:
            self.over = False
            self.progress = 0
            self.contact = 0

        v = env.velocities()[k]
        for d in (0, 1):
            a[k, d] = drive(float(err[d]), float(v[d]))
        a[k, 3] = np.clip(wrap_angle(yaw_aim - yaw[k]) / 0.4, -1, 1)

        # vertical is thrust, not a velocity target: hover is ~1g out of the 2g
        # budget, so a module resting where it belongs just switches off.  The
        # damping term matters: with no velocity feedback the height loop is an
        # undamped oscillator and the module sails off the top of the frame.
        if self.over:
            # clear the whole standing structure, not only one ball layer: an
            # upper ball may stand above a lower slot the flight crosses
            z_clear = float(aim[2])
            for m in range(env.n):
                if m == k or m in self.carry:
                    continue
                if m in docked or m in self.placed:
                    z_clear = max(z_clear, float(p[m, 2]))
            z_des = z_clear + height + self.CLEAR
        else:
            z_des = float(aim[2])
        az = (hov + np.clip((z_des - env.z[k]) / 0.008, -1, 1) * 0.28
              - 3.0 * float(v[2]))
        a[k, 2] = float(np.clip(az, 0.0, 1.0))

        # a welded cluster driven as one body: every member gets the same rigid
        # planar move and turn that carries k onto its register, so the thrusters
        # of the whole piece push it there (a weld transmits the force)
        if len(self.carry) > 1:
            dyaw = float(wrap_angle(yaw_aim - yaw[k]))
            c, s = math.cos(dyaw), math.sin(dyaw)
            shift_z = float(aim[2]) - env.z[k]
            for m in self.carry:
                if m == k:
                    continue
                rel = p[m] - p[k]
                tx = float(aim[0]) + c * float(rel[0]) - s * float(rel[1])
                ty = float(aim[1]) + s * float(rel[0]) + c * float(rel[1])
                vm = env.velocities()[m]
                a[m, 0] = drive(tx - float(p[m, 0]), float(vm[0]))
                a[m, 1] = drive(ty - float(p[m, 1]), float(vm[1]))
                a[m, 3] = float(np.clip(dyaw / 0.4, -1, 1))
                z_m = float(p[m, 2]) + shift_z
                azm = (hov + np.clip((z_m - env.z[m]) / 0.008, -1, 1) * 0.28
                       - 3.0 * float(vm[2]))
                a[m, 2] = float(np.clip(azm, 0.0, 1.0))
        if is_cluster:
            return a

        # on station: at the aim point, face the lattice, and at the right layer;
        # then keep holding the register so the magnets can close the latch
        on_station = (
            xy < self.ON_STATION * pitch
            and abs(float(wrap_angle(yaw_aim - yaw[k]))) < self.YAW_ON_STATION
            and abs(float(err[2])) < 0.3 * pitch
        )
        if on_station:
            self.hold += 1
            if self.hold > self.HOLD:
                self.placed.add(k)
                self.current = None
                self.hold = 0
                self.over = False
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
