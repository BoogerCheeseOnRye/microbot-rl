"""Locomotion: a welded line of shards crawls on its arms to a goal point.

The baseline is ground-only: arms row against the floor, there is no vertical
thrust and no lift, so the line stays on the floor for the whole episode.  The
four modules row together as one welded body; the release channel is retained
for API/checkpoint compatibility but is not used by the grounded gait.

Action is 5 wide: vx, vy, vz, yaw, release.  The first four match the assembly
action space; vz is ignored in the ground-only plant.
"""

from __future__ import annotations

import math
from dataclasses import replace

import mujoco
import numpy as np

from .config import EnvConfig, RewardConfig
from .env import MicroAssemblyEnv, wrap_angle


class WalkEnv(MicroAssemblyEnv):
    """A 1x4 welded line that has to walk to a goal ~0.07 m away."""

    RELEASE_GRACE = 20    # steps a freshly released latch stays open
    OCCUPIED = 0.55       # a register closer than this to another shard is taken
    lock_docked_thrusters = True   # legacy thruster branch only; arm_drive rows together

    def __init__(self, cfg=None, reward: RewardConfig | None = None, seed: int = 0):
        # a walker is always the 4-shard line, whatever shape the caller passed
        cfg = replace(cfg or EnvConfig(), shape="line4", max_steps=1300)
        super().__init__(cfg, reward, seed)
        self.act_dim = 5                    # vx, vy, vz, yaw, release
        self.goal_dist = float(self.cfg.walk_goal)
        self.max_free = int(self.cfg.walk_max_free)
        self.goal = np.array([self.goal_dist, 0.0])
        self.max_pairs = self.n - 1         # a line of n can hold n-1 latches
        self.w_goal = 1.0
        self.w_person = 0.2
        self.w_dock = 0.02
        self.w_release = 0.01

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

        # rear-to-front line along +x, resting on the floor, with a little yaw
        yaw0 = float(self.rng.uniform(-0.15, 0.15))
        c, s = np.cos(yaw0), np.sin(yaw0)
        for i in range(self.n):
            x = (i - (self.n - 1) / 2.0) * cfg.pitch
            self.data.qpos[self.qpos_adr[i, 0]] = c * x
            self.data.qpos[self.qpos_adr[i, 1]] = s * x
            self.data.qpos[self.qpos_adr[i, 2]] = 0.0
            self.data.qpos[self.qpos_adr[i, 3]] = yaw0
        self.data.qvel[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0

        self.goal = np.array([self.goal_dist, float(self.rng.uniform(-0.015, 0.015))])
        self.targets = np.tile(np.array([self.goal[0], self.goal[1], 0.0]), (self.n, 1))
        self.perm = np.arange(self.n)
        self.pairs = []

        mujoco.mj_forward(self.model, self.data)
        for i in range(self.n - 1):
            self._weld(i, i + 1)
        self._rebuild_clusters()

        self.rel_timer = np.zeros(self.n, dtype=int)
        self.steps = 0
        self.free_steps = 0
        self.episode_return = 0.0
        self.thrust_state = np.zeros(self.n)
        self.broken_links = 0
        self.last_action = np.zeros((self.n, self.act_dim))
        self.release_energy = 0.0
        self._obs_cache = None
        return self.obs()

    # ------------------------------------------------------------------- step
    def step(self, action: np.ndarray):
        cfg = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(self.n, self.act_dim), -1.0, 1.0)
        self.last_action = a.copy()

        # 1. latch release: at most ``max_free`` shards detached, never the last
        #    ones holding the line together
        self.rel_timer = np.maximum(0, self.rel_timer - 1)
        released = self._apply_release(a[:, 4])

        # 2. arm traction: planar/yaw are velocity servos, there is no vertical
        #    force.  Docked modules row with the cluster; gravity keeps the
        #    line on the floor.  The legacy thruster branch stays for arm_drive=False.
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
            for cluster in self.clusters:      # legacy: docked modules cannot thrust
                qfrc[cluster.members] = 0.0
        self.data.qfrc_applied[self.dof_adr] = qfrc

        pose3 = self.poses3()

        # 3. passive face magnets: pull free shards towards an empty register
        self.pairs = self._face_pairs()
        self.data.xfrc_applied[:] = 0.0
        for i, j, off, err in self.pairs:
            if (min(i, j), max(i, j)) in self.welded:
                continue
            if not self._register_free(i, j, off):
                continue
            pull = off - (pose3[j] - pose3[i])
            pull[2] = 0.0
            n_pull = float(np.linalg.norm(pull))
            if n_pull < 1e-6:
                continue
            e = float(np.linalg.norm(pull))
            if e < 1e-9 or e > cfg.mag_reach:
                continue
            f = cfg.magnet_force * (1.0 - e / cfg.mag_reach) * min(1.0, e / cfg.mag_soft)
            u = pull / n_pull
            if i not in self.cluster_of:
                self.data.xfrc_applied[self.body_ids[i], :2] -= f * u[:2]
            if j not in self.cluster_of:
                self.data.xfrc_applied[self.body_ids[j], :2] += f * u[:2]

        # 4. integrate
        for _ in range(cfg.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._enforce_weld_limits()

        # 5. latch anything that reached a register
        new_pairs = self._generic_docks()

        # a shard that never comes back has stranded the gait: end it rather
        # than burn the rest of the episode standing still
        self.free_steps = self.free_steps + 1 if self._n_free() > 0 else 0

        self.steps += 1
        r = self._walk_reward(a, new_pairs)
        # finish the last step (all latches closed) before ending the episode
        done = (self.steps >= cfg.max_steps
                or (self.formed() and self._n_free() == 0)
                or self.free_steps > 320)
        if done and self.formed():
            r = r + self.reward_cfg.terminal_bonus * self.reward_cfg.reward_scale
        self.episode_return += float(np.mean(r))

        info = {
            "rms_mm": self.rms_error_mm(),
            "dock_frac": self.dock_fraction(),
            "formed": self.formed(),
            "welds": len(self.welded),
            "released": int(released),
            "lifted": int(np.sum(self.z > 0.5 * cfg.module_height)),
            "broken": self.broken_links,
            "release_J": round(self.release_energy, 4),
        }
        self._obs_cache = None
        return self.obs(), r.astype(np.float32), done, info

    # ---------------------------------------------------------------- latches
    def _n_free(self) -> int:
        return self.n - sum(len(c.members) for c in self.clusters)

    def _climb(self, grip):  # kept for API parity; vertical is thrust now
        return None

    def _apply_release(self, rel: np.ndarray) -> int:
        n_rel = 0
        for i in range(self.n):
            if rel[i] <= 0.5:
                continue
            if self._n_free() >= self.max_free:
                continue
            idx = self.cluster_of.get(i)
            if idx is None:
                continue                       # already free
            if len(self.clusters[idx].members) < 3:
                continue                       # keep at least a pair together
            self._unweld(i)
            self._rebuild_clusters()
            self.rel_timer[i] = self.RELEASE_GRACE
            self.release_energy += self.cfg.epm_energy
            n_rel += 1
        return n_rel

    def _register_free(self, i: int, j: int, off: np.ndarray) -> bool:
        """Is the register this latch would snap into still empty?"""
        p3 = self.poses3()
        reg = p3[j] - off
        for k in range(self.n):
            if k in (i, j):
                continue
            if float(np.linalg.norm(p3[k] - reg)) < self.OCCUPIED * self.cfg.pitch:
                return False
        return True

    def _face_pairs(self) -> list[tuple[int, int, np.ndarray, float]]:
        """Every pair whose separation is close to a lateral face-to-face register.

        Registers are in the module's own frame (±local x, ±local y), so a line
        that starts with a small yaw still latches along its own axis.
        """
        p = self.poses3()
        pose = self.poses()
        pitch = self.cfg.pitch
        limit = 0.8 * pitch
        # side faces only.  The module's top face is a mating face in the assembly
        # task, but in the crawl it has to stay passive: a traveller that latches
        # onto the body it is crossing parks there and the line never advances.
        out: list[tuple[int, int, np.ndarray, float]] = []
        for i in range(self.n):
            a = float(pose[i, 2])
            c, s = math.cos(a), math.sin(a)
            ux = np.array([pitch * c, pitch * s, 0.0])
            uy = np.array([-pitch * s, pitch * c, 0.0])
            options = np.array([ux, -ux, uy, -uy])
            for j in range(i + 1, self.n):
                d = p[j] - p[i]
                errs = np.linalg.norm(options - d[None, :], axis=1)
                k = int(np.argmin(errs))
                if errs[k] < limit:
                    out.append((i, j, options[k].copy(), float(errs[k])))
        return out

    def _generic_docks(self) -> list[tuple[int, int]]:
        new: list[tuple[int, int]] = []
        pose = self.poses()
        for i, j, off, err in self._face_pairs():
            key = (min(i, j), max(i, j))
            if key in self.welded:
                continue
            if self.rel_timer[i] > 0 or self.rel_timer[j] > 0:
                continue                       # latch still open after a release
            if err > self.cfg.dock_tol:
                continue
            if not self._register_free(i, j, off):
                continue
            if abs(float(wrap_angle(pose[j, 2] - pose[i, 2]))) > self.cfg.dock_angle:
                continue
            self._latch(i, j, off)
            new.append((i, j))
        return new

    # ----------------------------------------------------------------- reward
    def _walk_reward(self, a: np.ndarray, new_pairs: list[tuple[int, int]]) -> np.ndarray:
        rc = self.reward_cfg
        pose = self.poses()
        centroid = pose[:, :2].mean(axis=0)
        e_cent = float(np.linalg.norm(centroid - self.goal)) / self.goal_dist
        e_own = np.linalg.norm(pose[:, :2] - self.goal[None, :], axis=1) / self.goal_dist

        r = (
            -self.w_goal * e_cent
            - self.w_person * e_own
            - self.w_release * np.maximum(0.0, a[:, 4])
            - rc.w_action * np.abs(a).mean(axis=1)
        )
        for i, j in new_pairs:
            r[i] += self.w_dock
            r[j] += self.w_dock
        return rc.reward_scale * r

    # ---------------------------------------------------------------- metrics
    def goal_error_mm(self) -> float:
        centroid = self.poses()[:, :2].mean(axis=0)
        return 1000.0 * float(np.linalg.norm(centroid - self.goal))

    def rms_error_mm(self) -> float:
        return self.goal_error_mm()

    def dock_fraction(self) -> float:
        if not self.welded:
            return 0.0
        return min(1.0, len(self.welded) / max(1, self.max_pairs))

    def formed(self) -> bool:
        return self.goal_error_mm() < 20.0
