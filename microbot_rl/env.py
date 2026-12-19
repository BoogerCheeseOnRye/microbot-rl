"""A multi-module self-assembly environment for magnetically docking microbots.

Episode shape (the Microduck-style loop, one env, many agents):
    reset()  -> N shards scattered on a ring, resting on the floor
    step(a)  -> a[i] = [vx, vy, vz, yaw_rate] in [-1, 1] for shard i
    ...      -> shards latch into the target lattice and weld into rigid clusters
    done     -> after ``max_steps`` control ticks

Each module is a 4-DOF ball cell with **real contacts**: it drives on the floor
by planar arm traction, it cannot thrust upwards (the ground-only baseline has no
vertical authority), and it cannot pass through the floor, through another free
module or through a latched cluster.  The **central sphere is the connector**: two
modules dock when their balls touch (centre distance = ball diameter = pitch), so
a module can latch to up to six neighbours (+/-x, +/-y, +/-z).  Docking is a rigid
weld (one equality per latch, activated on latch), so a finished structure is a
genuine rigid assembly that sits under gravity rather than a pose the environment
writes.

Modelling decisions worth knowing about:

* The planar servo is an inertia-scaled acceleration demand, not a plain
  velocity gain.  A 25 mm ball is ~12.3 g with a small yaw inertia, so a single
  gain for both is unstable at a 5 ms step.
* The baseline is ground-only: arm traction applies only while the ball is
  within ``arm_ground_tol`` of the floor, there is no vertical force, and ``vz``
  is ignored.  An airborne ball can only fall back under gravity.  The legacy
  thruster branch remains behind ``arm_drive=False`` for old tests.
* Latched clusters are welded at the pose the physics reached: the magnets and
  contacts bring the balls together and the latch only freezes that pose.  There
  is no teleport snap and no per-cluster contact bitmask.
* Magnets are passive and 3D: a free module is pulled towards a not-yet-latched
  lattice neighbour once it is inside ``cfg.mag_reach`` of its docked register,
  in 3D, so a module can be hauled onto the ball above or below it as well as
  sideways.
* Every observation is **fixed size for any swarm size**: the module's own slot
  error, velocity, heading, time left and the collective dock fraction, plus the
  K nearest other modules (``cfg.obs_neighbours``).  There is no all-pairs term, so
  the policy sees the same shape for 4 modules or 4000.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

from .config import EnvConfig, RewardConfig
from .lattice import Lattice
from .model import build_xml

OBS_BASE = 11  # dx, dy, dz, cos(dyaw), sin(dyaw), vx, vy, vz, w, t_left, dock_frac
OBS_PAIR = 6   # dx, dy, dz, cos(dyaw), sin(dyaw), latched


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """Wrap angles into (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class Cluster:
    """A welded group of modules (connected component of active welds)."""

    members: list[int]
    centre: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0


class MicroAssemblyEnv:
    """Planar-with-height magnetic self-assembly. Deterministic, stochastic spawn."""

    lock_docked_thrusters = False   # legacy thruster branch only; ignored in arm_drive

    def __init__(
        self,
        cfg: EnvConfig | None = None,
        reward: RewardConfig | None = None,
        seed: int = 0,
    ):
        self.cfg = cfg or EnvConfig()
        self.reward_cfg = reward or RewardConfig()
        self.lattice = Lattice(self.cfg.shape, self.cfg.pitch, self.cfg.module_height)
        self.n = self.lattice.n
        self.max_pairs = len(self.lattice.adjacent)
        self.three_d = self.lattice.vertical
        self.max_level = self.lattice.levels - 1
        self.act_dim = 4                              # vx, vy, vz, yaw
        self.obs_base = OBS_BASE
        self.obs_pair = OBS_PAIR
        self.k_neighbours = int(self.cfg.obs_neighbours)
        self.obs_dim = self.obs_base + self.obs_pair * self.k_neighbours
        self.dt_ctrl = self.cfg.dt * self.cfg.frame_skip
        self.rng = np.random.default_rng(seed)

        # one weld equality per dockable lattice link (O(n), not O(n^2)); the
        # slots are bound to the right module pair when modules get their slots
        self.n_welds = max(len(self.lattice.adjacent), self.n - 1)
        self.model = mujoco.MjModel.from_xml_string(
            build_xml(self.cfg, self.n, n_welds=self.n_welds)
        )
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.body_ids = np.array(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"m{i}") for i in range(self.n)]
        )
        self.geom_ids = np.array(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"m{i}_g") for i in range(self.n)]
        )
        self.qpos_adr = np.array(
            [
                [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"m{i}_{ax}")]
                 for ax in ("x", "y", "z", "yaw")]
                for i in range(self.n)
            ]
        )
        self.dof_adr = np.array(
            [
                [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"m{i}_{ax}")]
                 for ax in ("x", "y", "z", "yaw")]
                for i in range(self.n)
            ]
        )

        # servo authority is per-DOF inertia (incl. armature): a shard's yaw
        # inertia is six orders of magnitude below its mass
        masses = m.body_mass[self.body_ids]
        izz = m.body_inertia[self.body_ids][:, 2]
        self.dof_inertia = np.stack([masses, masses, masses, izz], axis=1) + m.dof_armature[self.dof_adr]
        self.mass = masses
        self.acc_limit = np.array(
            [self.cfg.acc_max, self.cfg.acc_max, self.cfg.acc_max_z, self.cfg.alpha_max]
        )

        # weld slots: pair key -> equality index, filled by _bind_welds()
        self.pair_eq: dict[tuple[int, int], int] = {}

        # per-episode state ---------------------------------------------------
        self.welded: set[tuple[int, int]] = set()
        self.pairs: list[tuple[int, int, np.ndarray]] = []
        self.clusters: list[Cluster] = []
        self.cluster_of: dict[int, int] = {}
        self.steps = 0
        self.perm = np.arange(self.n)
        self.targets = np.array(self.lattice.sites, dtype=np.float64)
        self.episode_return = 0.0
        self.thrust_state = np.zeros(self.n)
        self.broken_links = 0
        self.last_action = np.zeros((self.n, self.act_dim))
        self._obs_cache = None
        self._deactivate_all_welds()

    # ------------------------------------------------------------------ state
    def poses(self) -> np.ndarray:
        q = self.data.qpos
        return np.stack(
            [q[self.qpos_adr[:, 0]], q[self.qpos_adr[:, 1]], q[self.qpos_adr[:, 3]]], axis=1
        )

    def poses3(self) -> np.ndarray:
        q = self.data.qpos
        return np.stack(
            [q[self.qpos_adr[:, 0]], q[self.qpos_adr[:, 1]], q[self.qpos_adr[:, 2]]], axis=1
        )

    @property
    def z(self) -> np.ndarray:
        """Height of each shard's underside above the floor (z = 0 is grounded)."""
        return self.data.qpos[self.qpos_adr[:, 2]]

    def velocities(self) -> np.ndarray:
        v = self.data.qvel
        return np.stack(
            [v[self.dof_adr[:, 0]], v[self.dof_adr[:, 1]],
             v[self.dof_adr[:, 2]], v[self.dof_adr[:, 3]]], axis=1
        )

    def _assign(self, poses: np.ndarray) -> np.ndarray:
        """Greedy nearest assignment module -> target slot (deterministic)."""
        cost = np.linalg.norm(poses[:, None, :2] - self.lattice.sites[None, :, :2], axis=2)
        perm = -np.ones(self.n, dtype=int)
        for _ in range(self.n):
            c = cost.copy()
            c[perm >= 0, :] = np.inf
            c[:, perm[perm >= 0]] = np.inf
            i, s = np.unravel_index(np.argmin(c), c.shape)
            perm[i] = s
        return perm

    def _build_pairs(self) -> None:
        """Map target-adjacent *slots* to the module pair that must dock."""
        slot_to_module = np.empty(self.n, dtype=int)
        slot_to_module[self.perm] = np.arange(self.n)
        self.pairs = []
        for a, b in self.lattice.adjacent:
            i, j = int(slot_to_module[a]), int(slot_to_module[b])
            off = self.lattice.offsets[(a, b)]
            if i < j:
                self.pairs.append((i, j, off))
            else:
                self.pairs.append((j, i, -off))

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        cfg = self.cfg

        self.data = mujoco.MjData(self.model)
        self._deactivate_all_welds()
        self.welded = set()
        self.clusters = []
        self.cluster_of = {}

        angle_step = 2.0 * np.pi / self.n
        base = self.rng.uniform(0.0, 2.0 * np.pi)
        # evenly spaced ring angles + jitter -> no spawn overlap by construction;
        # the ring grows with n so a massive swarm still spawns clear of the shape
        ring = max(cfg.spawn_radius, 1.15 * self.n * cfg.pitch / (2.0 * np.pi))
        angles = base + np.arange(self.n) * angle_step + self.rng.uniform(-0.32, 0.32, self.n) * angle_step
        radius = ring * (1.0 + 0.10 * self.rng.standard_normal(self.n))
        # random heading, but within a latch window: a full +-pi spawn would ask the
        # policy to spin every shard 180 deg before it could dock, which is a
        # different (and much harder) task than learning to recognise a register
        yaw = self.rng.uniform(-0.35, 0.35, self.n)

        for i in range(self.n):
            self.data.qpos[self.qpos_adr[i, 0]] = radius[i] * np.cos(angles[i])
            self.data.qpos[self.qpos_adr[i, 1]] = radius[i] * np.sin(angles[i])
            self.data.qpos[self.qpos_adr[i, 2]] = 0.0
            self.data.qpos[self.qpos_adr[i, 3]] = yaw[i]
        self.data.qvel[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0

        self.steps = 0
        self.episode_return = 0.0
        self.thrust_state = np.zeros(self.n)
        self.broken_links = 0
        self.last_action = np.zeros((self.n, self.act_dim))

        mujoco.mj_forward(self.model, self.data)
        self.perm = self._assign(self.poses())
        self.targets = self.lattice.sites[self.perm].copy()
        self._build_pairs()
        self._bind_welds()
        self._obs_cache = None
        return self.obs()

    # ------------------------------------------------------------------- step
    def step(self, action: np.ndarray):
        cfg = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(self.n, self.act_dim), -1.0, 1.0)
        self.last_action = a.copy()

        # 1. actuation.  The ground-only baseline is arm traction: arms row
        #    against the floor and can only push while the module is grounded.
        #    There is no vertical force, so gravity keeps every free module on
        #    the floor; the z action is ignored.  (The legacy thruster branch is
        #    kept for old checkpoints/tests with arm_drive=False.)
        ctrl = np.stack(
            [a[:, 0] * cfg.v_max, a[:, 1] * cfg.v_max,
             (np.zeros(self.n) if cfg.arm_drive
              else np.clip(a[:, 2], 0.0, 1.0) * cfg.v_max_z),
             a[:, 3] * cfg.yaw_max], axis=1
        )
        vel = self.velocities()
        acc = np.clip((ctrl - vel) / cfg.servo_tau, -self.acc_limit, self.acc_limit)
        qfrc = self.dof_inertia * acc
        if cfg.arm_drive:
            self.thrust_state[:] = 0.0
            qfrc[:, 2] = 0.0
            # arms lose the floor the moment a ball is lifted by a contact;
            # a grounded ball can drive, an airborne one can only fall back
            grounded = self.z <= cfg.arm_ground_tol
            qfrc[~grounded] = 0.0
        else:
            az = np.clip(a[:, 2], 0.0, 1.0)
            if cfg.thrust_tau > 0.0:
                alpha = 1.0 - math.exp(-self.dt_ctrl / cfg.thrust_tau)
                self.thrust_state = self.thrust_state + (az - self.thrust_state) * alpha
            else:
                self.thrust_state = az.copy()
            qfrc[:, 2] = self.mass * cfg.thrust_acc * self.thrust_state
            plan_f = np.linalg.norm(qfrc[:, :2], axis=1)
            tot_f = np.sqrt(plan_f ** 2 + qfrc[:, 2] ** 2)
            budget = self.mass * cfg.thrust_acc
            over = tot_f > budget
            scale = np.ones(self.n)
            scale[over] = budget[over] / tot_f[over]
            qfrc[:, :2] *= scale[:, None]
            qfrc[:, 2] *= scale
            # no controller may fly a module off into the room: a module well above
            # its slot has its lift cut and drops back under gravity
            adrift = (self.z - self.targets[:, 2]) > 2.5 * cfg.pitch
            qfrc[adrift, 2] = 0.0
            if self.lock_docked_thrusters:
                for cluster in self.clusters:
                    qfrc[cluster.members] = 0.0
        self.data.qfrc_applied[self.dof_adr] = qfrc

        p3 = self.poses3()  # pre-integration poses, used by the magnet field

        # 2. passive magnets: two lattice-adjacent balls attract towards their
        #    docked register (the vector ``off``) once their centres are within
        #    mag_reach of it, in 3D.  The field closes the last millimetres and
        #    self-aligns a ball onto the one above or below it, then the latch
        #    freezes the pose the physics reached.  The pull is mutual: equal and
        #    opposite on the two balls, so a free module also tugs a neighbour
        #    (or a welded cluster) towards the register.  A pair inside one rigid
        #    cluster is already fixed relative to itself: the two pulls cancel.
        self.data.xfrc_applied[:] = 0.0
        v3 = self.velocities()[:, :3]
        pose_all = self.poses()
        w_all = self.velocities()[:, 3]
        for i, j, off in self.pairs:
            if (i, j) in self.welded:
                continue
            ci = self.cluster_of.get(i)
            if ci is not None and ci == self.cluster_of.get(j):
                continue
            err = off - (p3[j] - p3[i])
            e = float(np.linalg.norm(err))
            if e < 1e-9 or e > cfg.mag_reach:
                continue
            # pull grows from zero at the register like a spring (stiffness
            # magnet_force / mag_soft) and fades to zero at the edge of reach:
            # a flat pull near the register would fling the ball across it
            f = cfg.magnet_force * (1.0 - e / cfg.mag_reach) * min(1.0, e / cfg.mag_soft)
            u = err / e
            # passive drag: a moving magnet in a conductor brakes the pair's
            # relative motion (eddy currents).  It only removes energy, so the
            # balls settle onto the register instead of bouncing around it.
            drag = cfg.mag_drag * (v3[j] - v3[i])
            self.data.xfrc_applied[self.body_ids[i], :3] += -f * u + drag
            self.data.xfrc_applied[self.body_ids[j], :3] += f * u - drag
            # keyed pole pads: inside the funnel the magnet pair also turns the
            # balls into yaw register (damped), so the yaw latch is not a hairline
            if e < cfg.capture_tol:
                ddyaw = float(wrap_angle(pose_all[j, 2] - pose_all[i, 2]))
                if abs(ddyaw) < cfg.capture_angle:
                    key_t = float(np.clip(cfg.key_torque * ddyaw / cfg.capture_angle,
                                          -cfg.key_torque, cfg.key_torque))
                    key_t += cfg.key_damp * float(w_all[j] - w_all[i])
                    self.data.xfrc_applied[self.body_ids[i], 5] += key_t
                    self.data.xfrc_applied[self.body_ids[j], 5] -= key_t

        # 3. integrate (contacts are real: floor, other modules, other clusters)
        for _ in range(cfg.frame_skip):
            mujoco.mj_step(self.model, self.data)
        # an EPM face has a finite hold force: break welds that carry more than it
        # can hold (a rigid MuJoCo weld on its own would never fail)
        self._enforce_weld_limits()

        # 4. latch any pair that reached its register
        new_pairs = self._update_docks()

        # 5. reward, bookkeeping. r is per-module (n,): each module learns from
        #    its own progress, plus shared terms for the collective shape.
        self.steps += 1
        r = self._reward(a, new_pairs)
        done = self.steps >= cfg.max_steps
        if done and self.formed():
            r = r + self.reward_cfg.terminal_bonus * self.reward_cfg.reward_scale
        self.episode_return += float(np.mean(r))

        info = {
            "rms_mm": self.rms_error_mm(),
            "dock_frac": self.dock_fraction(),
            "formed": self.formed(),
            "welds": len(self.welded),
            "lifted": int(np.sum(self.z > 0.5 * cfg.module_height)),
            "broken": self.broken_links,
        }
        self._obs_cache = None
        return self.obs(), r.astype(np.float32), done, info

    # ------------------------------------------------------------- welds/groups
    def _deactivate_all_welds(self) -> None:
        for eq in range(self.n_welds):
            self.data.eq_active[eq] = 0
            self.model.eq_data[eq, 10] = 1.0     # torquescale
        self.pair_eq = {}

    def _bind_welds(self) -> None:
        """Point weld slot k at the body pair of planned dock ``self.pairs[k]``."""
        for k, (i, j, _off) in enumerate(self.pairs):
            self.pair_eq[(i, j)] = k
            self.model.eq_obj1id[k] = self.body_ids[i]
            self.model.eq_obj2id[k] = self.body_ids[j]

    def _weld_slot(self, i: int, j: int) -> int:
        """Weld slot for pair (i, j); allocates a free slot if it is not planned."""
        key = (min(i, j), max(i, j))
        eq = self.pair_eq.get(key)
        if eq is None:
            used = set(self.pair_eq.values())
            free = [s for s in range(self.n_welds) if s not in used]
            if not free:
                raise RuntimeError("out of weld slots: raise n_welds")
            eq = free[0]
            self.pair_eq[key] = eq
            self.model.eq_obj1id[eq] = self.body_ids[key[0]]
            self.model.eq_obj2id[eq] = self.body_ids[key[1]]
        return eq

    def _weld(self, i: int, j: int) -> None:
        """Freeze the pair's current relative pose into its weld and activate it."""
        key = (min(i, j), max(i, j))
        eq = self._weld_slot(i, j)
        p3 = self.poses3()
        pose = self.poses()
        d = p3[j] - p3[i]
        c, s = math.cos(pose[i, 2]), math.sin(pose[i, 2])
        relpos = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])
        dyaw = float(wrap_angle(pose[j, 2] - pose[i, 2]))
        self.model.eq_data[eq, 0:3] = 0.0
        self.model.eq_data[eq, 3:6] = relpos
        self.model.eq_data[eq, 6:10] = [math.cos(dyaw / 2), 0.0, 0.0, math.sin(dyaw / 2)]
        self.model.eq_data[eq, 10] = 1.0
        self.data.eq_active[eq] = 1
        self.welded.add(key)

    def _unweld_pair(self, i: int, j: int) -> None:
        key = (min(i, j), max(i, j))
        eq = self.pair_eq.pop(key, None)
        if eq is None:
            return
        self.data.eq_active[eq] = 0
        self.welded.discard(key)

    def _unweld(self, m: int) -> None:
        for key in [k for k in self.welded if m in k]:
            self.data.eq_active[self.pair_eq[key]] = 0
            self.welded.discard(key)
            self.pair_eq.pop(key, None)        # free the slot for a later latch

    def _enforce_weld_limits(self) -> None:
        """Break any weld whose constraint load exceeds the EPM face rating."""
        cfg = self.cfg
        if cfg.latch_hold <= 0.0 or self.data.nefc <= 0:
            return
        eq_to_pair = {eq: pair for pair, eq in self.pair_eq.items()}
        rows: dict[int, dict] = {}
        for r in range(int(self.data.nefc)):
            if int(self.data.efc_type[r]) != int(mujoco.mjtConstraint.mjCNSTR_EQUALITY):
                continue
            eq = int(self.data.efc_id[r])
            if eq not in eq_to_pair:
                continue
            rlist = rows.setdefault(eq, {"r": []})["r"]
            rlist.append(r)
        broken: list[tuple[int, int]] = []
        for eq, rec in rows.items():
            f = np.array([self.data.efc_force[r] for r in rec["r"]], dtype=float)
            if f.size < 3:
                continue
            f_mag = float(np.linalg.norm(f[:3]))
            t_mag = float(np.linalg.norm(f[3:6])) if f.size >= 6 else 0.0
            if f_mag > cfg.latch_hold or t_mag > cfg.latch_torque:
                broken.append(eq_to_pair[eq])
        for i, j in broken:
            self._unweld_pair(i, j)
            self.broken_links += 1
        if broken:
            self._rebuild_clusters()

    def _rebuild_clusters(self) -> None:
        parent = list(range(self.n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, j in self.welded:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
        groups: dict[int, list[int]] = {}
        for i in range(self.n):
            groups.setdefault(find(i), []).append(i)

        pose = self.poses()
        p3 = self.poses3()
        clusters: list[Cluster] = []
        for members in groups.values():
            if len(members) < 2:
                continue
            clusters.append(
                Cluster(members=sorted(members),
                        centre=p3[sorted(members)].mean(axis=0),
                        yaw=float(pose[sorted(members), 2].mean()))
            )
        self.clusters = clusters
        self.cluster_of = {m: idx for idx, c in enumerate(clusters) for m in c.members}

    # ------------------------------------------------------------------ docks
    def _update_docks(self) -> list[tuple[int, int]]:
        new: list[tuple[int, int]] = []
        cfg = self.cfg
        for i, j, off in self.pairs:
            if (i, j) in self.welded:
                continue
            pose = self.poses()
            pose3 = self.poses3()
            d = pose3[j] - pose3[i]
            dyaw = abs(float(wrap_angle(pose[j, 2] - pose[i, 2])))
            # a link that closes a loop: both balls are already held relative to
            # each other by the welds around the loop.  The bond closes when the
            # balls really touch on the register (the loop may carry a small
            # bend from the welds that built it), not by re-checking a nominal
            # offset the rigid loop can no longer change.
            ci = self.cluster_of.get(i)
            if ci is not None and ci == self.cluster_of.get(j):
                unit = off / float(np.linalg.norm(off))
                e = d - off
                radial = float(np.dot(e, unit))          # gap (+) or push (-)
                trans = float(np.linalg.norm(e - radial * unit))
                if abs(radial) > cfg.contact_tol or trans > cfg.loop_tol:
                    continue
                if abs(float(d[2] - off[2])) > cfg.dock_tol_z:
                    continue
                if dyaw > cfg.loop_angle:
                    continue
                self._latch(i, j, off)
                new.append((i, j))
                continue
            if float(np.linalg.norm(d[:2] - off[:2])) > cfg.dock_tol:
                continue
            if abs(float(d[2] - off[2])) > cfg.dock_tol_z:
                continue
            if dyaw > cfg.dock_angle:
                continue
            # a free ball must be seated at its own layer height before a face
            # magnet can grab: otherwise a ball still descending past a side
            # neighbour would weld to it in mid-air, above its base slot
            unseated = any(
                m not in self.cluster_of
                and abs(float(pose3[m, 2]) - float(self.targets[m, 2])) > cfg.seat_tol
                for m in (i, j)
            )
            if unseated:
                continue
            self._latch(i, j, off)
            new.append((i, j))
        return new

    def _latch(self, i: int, j: int, offset: np.ndarray) -> None:
        """Weld the pair at the pose the physics reached.

        Nothing teleports: the magnets and contacts bring the two balls
        together and the latch only freezes the measured relative pose.
        """
        self._weld(i, j)
        self._rebuild_clusters()

    # ----------------------------------------------------------------- reward
    def _reward(self, action: np.ndarray, new_pairs: list[tuple[int, int]]) -> np.ndarray:
        """Per-module shaped reward (n,).

        The distance/heading/energy terms are each module's own business; the
        docked-fraction and settle terms are shared, so the swarm still optimises
        for the finished structure rather than independent arrivals.
        """
        rc = self.reward_cfg
        pose = self.poses()
        err = np.stack([pose[:, 0] - self.targets[:, 0],
                        pose[:, 1] - self.targets[:, 1],
                        self.z - self.targets[:, 2]], axis=1)
        dist = np.linalg.norm(err, axis=1) / self.cfg.spawn_radius
        yaw_err = np.abs(wrap_angle(pose[:, 2] - self.targets[:, 2])) / np.pi
        frac = self.dock_fraction()
        speed = np.linalg.norm(self.velocities()[:, :2], axis=1) / self.cfg.v_max

        r = (
            -rc.w_site * dist
            - rc.w_align * yaw_err
            + rc.w_shape * frac
            - rc.w_action * np.abs(action).mean(axis=1)
        )
        for i, j in new_pairs:
            r[i] += rc.w_dock
            r[j] += rc.w_dock
        if frac > 0.99:
            r = r + rc.w_settle * np.clip(1.0 - speed, 0.0, 1.0)
        return rc.reward_scale * r

    # --------------------------------------------------------------- metrics
    def dock_fraction(self) -> float:
        return len(self.welded) / max(1, self.max_pairs)

    def rms_error_mm(self) -> float:
        pose = self.poses()
        err = np.stack([pose[:, 0] - self.targets[:, 0],
                        pose[:, 1] - self.targets[:, 1],
                        self.z - self.targets[:, 2]], axis=1)
        return 1000.0 * float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))

    def formed(self) -> bool:
        return self.dock_fraction() >= 0.99 and self.rms_error_mm() < self.cfg.formed_rms_mm

    # ---------------------------------------------------------- observations
    def obs(self) -> np.ndarray:
        if self._obs_cache is not None:
            return self._obs_cache
        cfg = self.cfg
        pose = self.poses()
        p3 = self.poses3()
        vel = self.velocities()
        dyaw = wrap_angle(pose[:, 2] - self.targets[:, 2])
        t_left = 1.0 - self.steps / cfg.max_steps
        # sensor noise: the lab baseline is external tracking at ~0.15 mm and
        # 0.2 deg.  A policy trained here must not assume a noiseless state.
        pos_noise = self.rng.standard_normal((self.n, 3)) * (cfg.obs_noise_mm * 1e-3 / cfg.pitch)
        yaw_obs = dyaw + self.rng.standard_normal(self.n) * cfg.obs_noise_yaw

        base = np.stack(
            [
                (pose[:, 0] - self.targets[:, 0]) / cfg.pitch + pos_noise[:, 0],
                (pose[:, 1] - self.targets[:, 1]) / cfg.pitch + pos_noise[:, 1],
                (p3[:, 2] - self.targets[:, 2]) / cfg.pitch + pos_noise[:, 2],
                np.cos(yaw_obs),
                np.sin(yaw_obs),
                vel[:, 0] / cfg.v_max,
                vel[:, 1] / cfg.v_max,
                vel[:, 2] / max(cfg.v_max_z, 1e-6),
                vel[:, 3] / cfg.yaw_max,
                np.full(self.n, t_left),
                np.full(self.n, self.dock_fraction()),
            ],
            axis=1,
        )

        # fixed-size local view: the K nearest other modules, so every module sees
        # the same number of neighbours whatever the swarm size
        n = self.n
        K = self.k_neighbours
        k_use = min(K, n - 1)
        feats = np.zeros((n, K, self.obs_pair), dtype=np.float32)
        if k_use > 0:
            latched = np.zeros((n, n), dtype=np.float32)
            for i, j in self.welded:
                latched[i, j] = latched[j, i] = 1.0
            dist = np.linalg.norm(p3[:, None, :] - p3[None, :, :], axis=2)
            dist[np.arange(n), np.arange(n)] = np.inf
            idx = np.argpartition(dist, k_use - 1, axis=1)[:, :k_use]
            rel = p3[None, idx, :] - p3[:, None, :]          # neighbour minus self
            rel = rel + self.rng.standard_normal(rel.shape) * (cfg.obs_noise_mm * 1e-3 / cfg.pitch)
            rel_yaw = wrap_angle(pose[None, idx, 2] - pose[:, None, 2])
            rel_yaw = rel_yaw + self.rng.standard_normal(rel_yaw.shape) * cfg.obs_noise_yaw
            feats[:, :k_use, 0] = rel[..., 0] / cfg.pitch
            feats[:, :k_use, 1] = rel[..., 1] / cfg.pitch
            feats[:, :k_use, 2] = rel[..., 2] / cfg.pitch
            feats[:, :k_use, 3] = np.cos(rel_yaw)
            feats[:, :k_use, 4] = np.sin(rel_yaw)
            feats[:, :k_use, 5] = latched[np.arange(n)[:, None], idx]

        obs = np.concatenate([base, feats.reshape(n, K * self.obs_pair)], axis=1).astype(np.float32)
        self._obs_cache = obs
        return obs


def make_env(shape: str = "block6", seed: int = 0, **overrides) -> MicroAssemblyEnv:
    """Convenience constructor: ``make_env("block6", max_steps=300)``."""
    cfg = replace(EnvConfig(), shape=shape, **overrides)
    return MicroAssemblyEnv(cfg, seed=seed)
