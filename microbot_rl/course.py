"""Obstacle-course task for the one-module walker.

One 25 mm module starts on flat floor, rows around two corner posts (slalom),
climbs a two-step stair (3 mm + 3 mm risers) and stops on the 6 mm goal
platform.  A scripted waypoint gait drives it; the plant is the same physical
module as ``single.py`` (no thrusters, arms push on the floor).

The flat-floor press cap of the Walk task (``press_limit`` 0.05 rad) is too
weak to climb a riser: the ball just stops at the step edge.  The course uses a
stronger press so the arms can lift the module onto each step; on flat ground
the gait stays with the gentle press and the ball stays on the floor.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np

from .config import SingleWalkConfig
from .single import RowGait, SingleWalkEnv, export_single_scene

# Static course geometry, shared with the 3D viewer (three.js boxes).
# Each item: name, kind, pos (x, y, z), size (half x, half y, half z) in metres.
COURSE_BOXES = [
    dict(name="postA", kind="post", pos=(0.085, 0.064, 0.0175), size=(0.010, 0.010, 0.0175)),
    dict(name="postB", kind="post", pos=(0.155, -0.064, 0.0175), size=(0.010, 0.010, 0.0175)),
    dict(name="stepLow", kind="step", pos=(0.205, 0.000, 0.0015), size=(0.015, 0.070, 0.0015)),
    dict(name="stepHigh", kind="step", pos=(0.260, 0.000, 0.0030), size=(0.040, 0.070, 0.0030)),
]

COURSE_GOAL = (0.265, 0.0)
COURSE_PLATFORM_H = 0.006
# Waypoints: weave under post A, over post B, line up with the stairs, goal.
COURSE_WAYPOINTS = [(0.085, -0.012), (0.155, 0.012), (0.180, 0.000), COURSE_GOAL]


def course_world_xml() -> str:
    out = []
    for b in COURSE_BOXES:
        x, y, z = b["pos"]
        sx, sy, sz = b["size"]
        out.append(
            f'    <geom name="{b["name"]}" type="box" pos="{x:.4f} {y:.4f} {z:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {sz:.4f}" friction="0.08 0.005 0.0001"/>\n'
        )
    return "".join(out)


COURSE_WORLD = course_world_xml()


def course_cfg(base: SingleWalkConfig | None = None) -> SingleWalkConfig:
    """Physics config for the course: full press, longer episode, tighter goal."""
    c = dataclasses.replace(base or SingleWalkConfig())
    c.goal_x, c.goal_y = COURSE_GOAL
    c.press_limit = 0.55          # strong press allowed to climb the steps
    c.max_steps = 2400            # 20 s at 120 Hz
    c.spawn_jitter = 0.0015
    c.spawn_yaw = 0.06
    c.success_tol = 0.006
    c.z_fail_mm = 1.0e9           # climbing lifts the module; no height cut-off
    return c


def make_course_env(seed: int = 0) -> SingleWalkEnv:
    return SingleWalkEnv(course_cfg(), seed=seed, world_xml=COURSE_WORLD)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class CourseGait:
    """Scripted waypoint gait: row toward the next waypoint, turn in place, climb.

    - Drive stroke: both arms row on the floor, the leading arm sweeps a
      little more/less to steer the yaw toward the waypoint.
    - Turn stroke: both arms sweep the same way while pressed, which is a pure
      yaw couple (no net forward push).
    - Climb: on the stairs the stroke presses harder so the arms lift the ball
      up each riser; on the flat floor it uses the gentle press.
    """

    TURN_TOL = 0.35
    PRESS_CRUISE = 0.045
    PRESS_CLIMB = 0.30
    REACH = 0.011
    STOP = 0.0045
    KP = 1.0              # lateral steering gain
    KD = 0.25             # yaw-rate damping
    KMAX = 0.25           # max steering stroke difference
    THETA_MAX = 0.35
    THETA_MIN_CLIMB = 0.10
    THETA_MIN_DRIVE = 0.12

    def __init__(self, cfg: SingleWalkConfig, waypoints=None, climb_from: float = 0.185):
        self.cfg = cfg
        self.climb_from = climb_from
        self.wp = [tuple(w) for w in (waypoints or COURSE_WAYPOINTS)]
        self.k = 0
        self.i = 0
        self.mode = "drive"     # drive | turn | hold
        self.dir = 1.0          # turn direction (+1 CCW)
        self.theta = 0.4
        self.kappa = 0.0
        self.climb = False
        self.prev = None

    def _start_cycle(self, x: float, y: float, yaw: float, wyaw: float = 0.0) -> None:
        c = self.cfg
        while self.i < len(self.wp) - 1:
            tx, ty = self.wp[self.i]
            d = math.hypot(tx - x, ty - y)
            passed = False
            if self.prev is not None:
                px, py = self.prev
                sx, sy = tx - px, ty - py
                if sx * sx + sy * sy > 1e-12:
                    passed = (x - tx) * sx + (y - ty) * sy > 0.0
            if d <= self.REACH or passed:
                self.i += 1
            else:
                break
        tx, ty = self.wp[self.i]
        self.prev = (x, y)
        dx, dy = tx - x, ty - y
        d = math.hypot(dx, dy)
        self.climb = tx >= self.climb_from
        err = wrap(math.atan2(dy, dx) - yaw)
        if self.i == len(self.wp) - 1 and d <= self.STOP:
            self.mode = "hold"
            return
        if abs(err) > self.TURN_TOL:
            self.mode = "turn"
            self.dir = 1.0 if err > 0 else -1.0
            self.theta = float(np.clip(abs(err) / 2.3, 0.10, 0.45))
            self.kappa = 0.0
        else:
            self.mode = "drive"
            self.kappa = float(np.clip(self.KP * err - self.KD * wyaw,
                                       -self.KMAX, self.KMAX))
            slip = 0.85
            want = math.asin(min(1.0, slip * d / (2 * c.arm_tip)))
            lo = self.THETA_MIN_CLIMB if self.climb else self.THETA_MIN_DRIVE
            if self.i == len(self.wp) - 1 and d < 0.025:
                lo = 0.04
            self.theta = float(np.clip(want, lo, self.THETA_MAX))

    def __call__(self, obs, _t: int = 0) -> np.ndarray:
        c = self.cfg
        ex = float(obs[0, 0]) * c.module_size
        ey = float(obs[0, 1]) * c.module_size
        x = c.goal_x - ex
        y = c.goal_y - ey
        yaw = math.atan2(float(obs[0, 3]), float(obs[0, 2]))
        wyaw = float(obs[0, 6]) * c.yaw_max
        if self.k == 0:
            self._start_cycle(x, y, yaw, wyaw)
        k = self.k
        press_rad = self.PRESS_CLIMB if self.climb else self.PRESS_CRUISE
        press_a = float(np.clip(-press_rad / c.press_limit, -1.0, 1.0))
        lift_a = 1.0
        aR = 0.0
        aL = 0.0
        pitch_a = lift_a
        if self.mode == "hold":
            aR = 0.0
            aL = 0.0
            pitch_a = float(np.clip(-RowGait.PRESS / c.press_limit, -1.0, 0.0))
            cyc = 1
        elif self.mode == "turn":
            pl, pw, pr, pc = 6, 24, 4, 12
            cyc = pl + pw + pr + pc
            s = self.theta * self.dir
            if k < pl:
                f = (k + 1) / pl
                aR = aL = s * f
                pitch_a = lift_a + (press_a - lift_a) * f
            elif k < pl + pw:
                f = (k - pl + 1) / pw
                aR = aL = s * (1 - 2 * f)
                pitch_a = press_a
            elif k < pl + pw + pr:
                aR = aL = -s
                f = (k - pl - pw + 1) / pr
                pitch_a = press_a + (lift_a - press_a) * f
            else:
                f = (k - pl - pw - pr + 1) / pc
                aR = aL = -s * (1 - 2 * f)
                pitch_a = lift_a
        else:  # drive
            pl, pw, pr, pc = 8, 26, 6, 18
            cyc = pl + pw + pr + pc
            sR = self.theta * (1.0 - self.kappa)
            sL = self.theta * (1.0 + self.kappa)
            if k < pl:
                f = (k + 1) / pl
                f = f * f * (3 - 2 * f)
                aR = -sR * f
                aL = sL * f
                pitch_a = lift_a + (press_a - lift_a) * f
            elif k < pl + pw:
                f = (k - pl + 1) / pw
                aR = sR * (-1 + 2 * f)
                aL = sL * (1 - 2 * f)
                pitch_a = press_a
            elif k < pl + pw + pr:
                f = (k - pl - pw + 1) / pr
                f = f * f * (3 - 2 * f)
                aR = sR
                aL = -sL
                pitch_a = press_a + (lift_a - press_a) * f
            else:
                f = (k - pl - pw - pr + 1) / pc
                aR = sR * (1 - 2 * f)
                aL = sL * (-1 + 2 * f)
                pitch_a = lift_a
        self.k = k + 1
        if self.k >= cyc:
            self.k = 0
        return np.array([[aR / c.yaw_limit, pitch_a, aL / c.yaw_limit, pitch_a]])


class CourseTaskGait(CourseGait):
    """Original Course steering: strong gain, no yaw-rate damping.

    The Phase 1 damping in CourseGait is for the narrow raised Bridge and the
    Gauntlet approach.  The posts-and-stairs Course still uses the original
    steering so its 3-12 seed rollout settles on the goal pad.
    """

    KP = 1.6
    KD = 0.0
    KMAX = 0.38
    THETA_MAX = 0.50


def hold_policy(env_or_cfg) -> callable:
    """Arms lowered gently on the floor, no stroke (used while settling)."""
    cfg = env_or_cfg.cfg if isinstance(env_or_cfg, SingleWalkEnv) else env_or_cfg
    a = float(np.clip(-RowGait.PRESS / cfg.press_limit, -1.0, 0.0))
    return lambda obs, _t=0: np.array([[0.0, a, 0.0, a]])


def evaluate_course(seeds, tail_ticks: int = 120) -> dict:
    """Reach, goal error, contact and height stats over the given seeds."""
    env = make_course_env()
    gait_cfg = env.cfg
    reached, errs, lens, zmaxs, zflat, touch, segs, steps_all = [], [], [], [], [], [], [], []
    flat_x = 0.165   # before the climb press starts (stairs begin at 0.190)
    for seed in seeds:
        gait = CourseTaskGait(gait_cfg)
        obs = env.reset(seed=seed)
        zmax = 0.0
        zflat_max = 0.0
        for t in range(env.cfg.max_steps):
            obs, _, done, info = env.step(gait(obs, t))
            zmax = max(zmax, info["zmax_mm"])
            if env.x < flat_x:
                zflat_max = max(zflat_max, info["zmax_mm"])
            if done:
                break
        reached.append(float(env.success()))
        steps_all.append(env.steps)
        hold = hold_policy(env.cfg)
        for _ in range(tail_ticks):
            obs, _, _, _ = env.step(hold(obs, 0))
        errs.append(env.goal_error_mm())
        lens.append(env.steps)
        zmaxs.append(zmax)
        zflat.append(zflat_max)
        touch.append(env.contact_ticks)
        segs.append(env.contact_segments)
    return {
        "reach": float(np.mean(reached)),
        "reach_n": int(sum(reached)),
        "n": len(reached),
        "goal_err_mm": float(np.mean(errs)),
        "steps": float(np.mean(steps_all)),
        "zmax_mm": float(np.max(zmaxs)),
        "zflat_max_mm": float(np.max(zflat)),
        "contact_ticks": float(np.mean(touch)),
        "contact_segments": float(np.mean(segs)),
    }


def export_course_scene(env: SingleWalkEnv, gait: CourseGait, path, seed: int = 3,
                        tail_ticks: int = 120) -> dict:
    """Record the course rollout (plus a settling tail) for the 3D viewer."""
    hold = hold_policy(env.cfg)
    return export_single_scene(
        env, gait, path, seed=seed,
        boxes=[dict(name=b["name"], kind=b["kind"], pos=list(b["pos"]), size=list(b["size"]))
               for b in COURSE_BOXES],
        tail_ticks=tail_ticks, hold_fn=hold, target_z=COURSE_PLATFORM_H,
    )


if __name__ == "__main__":
    import sys

    seeds = [int(s) for s in sys.argv[1:]] or list(range(3, 13))
    r = evaluate_course(seeds)
    print("course:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
