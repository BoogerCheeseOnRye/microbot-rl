"""One-module task suite: Bridge, Jump and Gauntlet.

All three tasks use the same one-module physical plant as ``single.py`` and
``course.py`` (25 mm ball, two 86.6 mm hinged arms, floor/box contact only).
The controller is scripted, not PPO:

- Bridge: row onto a 6 mm high, 36 mm wide raised bridge and stop at the far end.
- Jump: climb to a 6 mm launch deck, center the module with ``FineGait``, hop a
  25 mm gap and land on the 6 mm landing deck.
- Gauntlet: the long course (about 0.8 m of path): three posts, one step, two
  raised bridges and two 30 mm gap hops.  Before each hop the gait stops on an
  approach point, centers with ``FineGait``, and settles the arms before the
  next stroke.

The hop is a vault-leap: the ball underside clears the gap, but the long arms
can still brush the lower floor inside the gap during the push stroke.  The
gate therefore checks gap clearance (>= 4 mm above the lower floor), not zero
arm contact.  See ``design/TRAINING_TASKS.md`` for the full task catalogue.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.tasks
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np

from .config import SingleWalkConfig
from .course import CourseGait, hold_policy
from .single import SingleWalkEnv, export_single_scene

HOP_PLATFORM_H = 0.006


def boxes_xml(boxes) -> str:
    """MuJoCo world XML for the static course boxes (metres)."""
    out = []
    for b in boxes:
        x, y, z = b["pos"]
        sx, sy, sz = b["size"]
        out.append(
            f'    <geom name="{b["name"]}" type="box" pos="{x:.4f} {y:.4f} {z:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {sz:.4f}" friction="0.08 0.005 0.0001"/>\n'
        )
    return "".join(out)


# ---------------------------------------------------------------------------
# Bridge: 3 mm step to a 6 mm raised narrow bridge, goal on the far end.
# The bridge deck is 36 mm wide; the ball is 25 mm wide.
# ---------------------------------------------------------------------------
BRIDGE_BOXES = [
    dict(name="stepLow", kind="step", pos=(0.0525, 0.0, 0.0015), size=(0.0175, 0.024, 0.0015)),
    dict(name="bridgeWest", kind="bridge", pos=(0.095, 0.0, 0.0024), size=(0.025, 0.016, 0.0024)),
    dict(name="bridgeEast", kind="bridge", pos=(0.330, 0.0, 0.0024), size=(0.025, 0.016, 0.0024)),
    dict(name="bridgeDeck", kind="bridge", pos=(0.2125, 0.0, 0.0054), size=(0.1425, 0.018, 0.0006)),
]
BRIDGE_GOAL = (0.330, 0.0)
BRIDGE_WAYPOINTS = [BRIDGE_GOAL]
BRIDGE_DECK_X = (0.070, 0.355)
BRIDGE_WORLD = boxes_xml(BRIDGE_BOXES)

# ---------------------------------------------------------------------------
# Jump: 3 mm step to a 6 mm wide launch deck, 25 mm gap, 6 mm landing deck.
# The launch and landing decks are 100 mm / 110 mm wide, so the arm tips press
# on the deck while the module centers itself before the hop.
# ---------------------------------------------------------------------------
JUMP_BOXES = [
    dict(name="stepLow", kind="step", pos=(0.050, 0.0, 0.0015), size=(0.015, 0.050, 0.0015)),
    dict(name="launchDeck", kind="step", pos=(0.0975, 0.0, 0.0030), size=(0.0325, 0.050, 0.0030)),
    dict(name="landingDeck", kind="step", pos=(0.2225, 0.0, 0.0030), size=(0.0675, 0.055, 0.0030)),
]
JUMP_GOAL = (0.250, 0.0)
JUMP_WAYPOINTS = [JUMP_GOAL]
JUMP_STAGE = (0.100, 0.0)       # rough approach on the launch deck
JUMP_LAUNCH = (0.110, 0.0)      # fine centered launch point
JUMP_GAP_X = (0.130, 0.155)     # 25 mm gap
JUMP_WORLD = boxes_xml(JUMP_BOXES)

# ---------------------------------------------------------------------------
# Gauntlet: slalom, step, bridge 1, 30 mm gap, bridge 2, 30 mm gap, goal deck.
# Path is about 0.79 m long (about 3x the original Course).
# ---------------------------------------------------------------------------
GAUNTLET_BOXES = [
    dict(name="postA", kind="post", pos=(0.060, 0.070, 0.0175), size=(0.008, 0.008, 0.0175)),
    dict(name="postB", kind="post", pos=(0.115, -0.070, 0.0175), size=(0.008, 0.008, 0.0175)),
    dict(name="postC", kind="post", pos=(0.170, 0.070, 0.0175), size=(0.008, 0.008, 0.0175)),
    dict(name="stepLow", kind="step", pos=(0.220, 0.0, 0.0015), size=(0.020, 0.024, 0.0015)),
    dict(name="bridgeWest", kind="bridge", pos=(0.255, 0.0, 0.0024), size=(0.015, 0.055, 0.0024)),
    dict(name="bridgeEast", kind="bridge", pos=(0.405, 0.0, 0.0024), size=(0.015, 0.055, 0.0024)),
    dict(name="bridgeDeck", kind="bridge", pos=(0.330, 0.0, 0.0054), size=(0.090, 0.055, 0.0006)),
    dict(name="bridge2West", kind="bridge", pos=(0.465, 0.0, 0.0024), size=(0.015, 0.055, 0.0024)),
    dict(name="bridge2East", kind="bridge", pos=(0.570, 0.0, 0.0024), size=(0.015, 0.055, 0.0024)),
    dict(name="bridge2Deck", kind="bridge", pos=(0.5175, 0.0, 0.0054), size=(0.0675, 0.055, 0.0006)),
    dict(name="finalDeck", kind="step", pos=(0.7025, 0.0, 0.0030), size=(0.0875, 0.055, 0.0030)),
]
GAUNTLET_GOAL = (0.735, 0.0)
# Coarse approach stops before each gap; FineGait then centers on the launch
# point 20 mm before the gap edge (same offset as Jump).
GAUNTLET_APPROACH = [(0.380, 0.0), (0.520, 0.0)]
GAUNTLET_LAUNCH = [(0.400, 0.0), (0.565, 0.0)]
GAUNTLET_WAYPOINTS = [
    (0.060, -0.012), (0.115, 0.012), (0.170, -0.012),
    (0.228, 0.0), GAUNTLET_APPROACH[0],
]
GAUNTLET_WAYPOINTS_2 = [GAUNTLET_APPROACH[1]]
GAUNTLET_GAPS = [(0.420, 0.450), (0.585, 0.615)]      # 30 mm gaps
GAUNTLET_BRIDGE_X = [(0.240, 0.420), (0.450, 0.585)]
GAUNTLET_WORLD = boxes_xml(GAUNTLET_BOXES)

TASK_IDS = ("bridge", "jump", "gauntlet")
TASK_BOXES = {"bridge": BRIDGE_BOXES, "jump": JUMP_BOXES, "gauntlet": GAUNTLET_BOXES}
TASK_WORLDS = {"bridge": BRIDGE_WORLD, "jump": JUMP_WORLD, "gauntlet": GAUNTLET_WORLD}
TASK_GOALS = {"bridge": BRIDGE_GOAL, "jump": JUMP_GOAL, "gauntlet": GAUNTLET_GOAL}
TASK_STEPS = {"bridge": 1800, "jump": 3600, "gauntlet": 4800}

# Seeds that failed the first 200-seed fresh test (500-699).
REGRESSION_SEEDS = sorted({
    565, 602, 622, 654, 674, 696,          # Bridge drift
    580, 626, 660,                          # Jump hop yaw / FineGait / backslide
    522, 529, 547, 557, 563, 570, 573, 582, 583, 591, 602, 603, 619,
    622, 631, 655, 662, 691, 692,           # Gauntlet gaps
})


def task_cfg(task_id: str, base: SingleWalkConfig | None = None) -> SingleWalkConfig:
    """Physics config for one of the three scripted tasks."""
    if task_id not in TASK_WORLDS:
        raise KeyError(f"unknown task {task_id!r}")
    c = dataclasses.replace(base or SingleWalkConfig())
    c.goal_x, c.goal_y = TASK_GOALS[task_id]
    c.press_limit = 0.55          # strong press for climbing and vaulting
    c.max_steps = TASK_STEPS[task_id]
    c.spawn_jitter = 0.0015
    c.spawn_yaw = 0.06
    c.success_tol = 0.006
    c.z_fail_mm = 1.0e9
    return c


class TaskEnv(SingleWalkEnv):
    """Long-range task env: same plant, goal error observation clipped at +/-60.

    The flat-floor Walk/Course env keeps the original +/-10 clip; a 0.25-0.8 m
    task would clip the goal error there and the gait would start with a wrong
    x estimate.  Only the clip changes here; physics is identical.
    """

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
        self._obs = np.clip(o, -60.0, 60.0).reshape(1, self.obs_dim).astype(np.float32)
        return self._obs


def make_task_env(task_id: str, seed: int = 0) -> SingleWalkEnv:
    return TaskEnv(task_cfg(task_id), seed=seed, world_xml=TASK_WORLDS[task_id])


def task_hold(task_id: str, cfg: SingleWalkConfig):
    """Settle action after the episode goal is reached.

    Bridge rests with arms gently pressed, like Course.  Jump and Gauntlet
    hold the arm yaw where it is while the arms stay at contact: driving the
    yaw back to zero after the episode ends adds a small reaction push and can
    move the ball outside the 6 mm goal gate.
    """
    if task_id in ("jump", "gauntlet"):
        # Hold the arm yaw where it is while the arms stay at contact.  Driving
        # yaw back to zero after the episode ends adds a small reaction push
        # and can move a ball that stopped 6 mm from the goal outside the gate.
        return lambda obs, _t=0: np.array(
            [[float(obs[0, 9]), 0.0, float(obs[0, 11]), 0.0]], dtype=np.float64)
    return hold_policy(cfg)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def course_gait(cfg: SingleWalkConfig, waypoints, climb_from: float) -> CourseGait:
    """CourseGait with its climb threshold set (works with the base signature)."""
    g = CourseGait(cfg, waypoints=waypoints)
    g.climb_from = climb_from
    return g


# ---------------------------------------------------------------------------
# Hop primitive and precision staging
# ---------------------------------------------------------------------------
def jump_actions(cfg: SingleWalkConfig) -> np.ndarray:
    """84-tick open-loop hop sequence (normalized joint actions).

    24 ticks center the yaw joints with arms raised, 12 swing both arms back
    (yaw -0.8 rad) while raised, 2 press down, 30 sweep both arms to +1.2 rad
    on the floor (the push that vaults the ball forward), 12 hold the finish.
    Both arms sweep symmetrically, so the net yaw torque is zero when the module
    starts centered and parallel to the gap.
    """
    y0, y1 = -0.8, 1.2
    yl = cfg.yaw_limit
    s = []
    s += [[0.0, 1.0, 0.0, 1.0]] * 24
    s += [[y0 / yl, 1.0, -y0 / yl, 1.0]] * 16
    s += [[y0 / yl, -1.0, -y0 / yl, -1.0]] * 2
    for k in range(30):
        f = (k + 1) / 30.0
        y = y0 + (y1 - y0) * f
        s += [[y / yl, -1.0, -y / yl, -1.0]]
    s += [[y1 / yl, -1.0, -y1 / yl, -1.0]] * 12
    return np.asarray(s, dtype=np.float64)


class FineGait:
    """Small-stroke closed-loop rower to a precise (x, y, yaw=0) pose.

    It reads the goal error from the observation (same 18-value observation as
    the PPO walker) and drives toward ``(tx, ty)`` with a heading controller.
    Small strokes (down to 0.008 rad arm sweep) let it center to about 1.5 mm
    and 1.5 degrees, which the 25 mm gap hop needs.
    """

    PL, PW, PR, PC = 6, 18, 4, 10
    YAW_DAMP = 0.18       # rad of turn command per rad/s of yaw rate
    TURN_GAIN = 3.0       # rad of stroke per rad of commanded turn

    def __init__(self, cfg: SingleWalkConfig, tx: float, ty: float = 0.0,
                 yaw_target: float = 0.0, press: float = 0.045,
                 max_ticks: int = 420):
        self.cfg = cfg
        self.tx, self.ty, self.yaw_target = tx, ty, yaw_target
        self.press = press
        self.k = 0
        self.mode = "idle"
        self.theta = 0.02
        self.kappa = 0.0
        self.dir = 1.0
        self.cycles = 0
        self.length = cfg.arm_tip
        self.slip = 0.85
        self.cyc = 1
        self.ticks = 0
        self.max_ticks = max_ticks
        self.timed_out = False

    def _xy(self, obs):
        c = self.cfg
        return (c.goal_x - float(obs[0, 0]) * c.module_size,
                c.goal_y - float(obs[0, 1]) * c.module_size)

    def state(self, obs):
        x, y = self._xy(obs)
        yaw = math.atan2(float(obs[0, 3]), float(obs[0, 2]))
        return x, y, yaw

    def hop_ready(self, obs, pos_tol: float = 0.0015,
                  yaw_tol: float = 0.025, w_tol: float = 0.12,
                  arm_tol: float = 0.02) -> bool:
        """Pose plus low yaw rate and centered arms before an open-loop hop."""
        c = self.cfg
        x, y, yaw = self.state(obs)
        w = float(obs[0, 6]) * c.yaw_max
        arm_r = float(obs[0, 9]) * c.yaw_limit
        arm_l = float(obs[0, 11]) * c.yaw_limit
        return (self.k == 0
                and math.hypot(self.tx - x, self.ty - y) <= pos_tol
                and abs(wrap(self.yaw_target - yaw)) <= yaw_tol
                and abs(w) <= w_tol
                and abs(arm_r) + abs(arm_l) <= arm_tol)

    def __call__(self, obs, t: int = 0) -> np.ndarray:
        c = self.cfg
        x, y, yaw = self.state(obs)
        dx, dy = self.tx - x, self.ty - y
        d = math.hypot(dx, dy)
        e = wrap(self.yaw_target - yaw)
        w = float(obs[0, 6]) * c.yaw_max
        self.ticks += 1
        if self.ticks > self.max_ticks:
            self.timed_out = True
        if self.k == 0:
            # Near the target point, fix yaw first: aiming at the point from
            # 1 mm away gives a noisy bearing and fights the yaw target.
            fix_yaw = d <= 0.0015 and abs(e) > 0.012
            if d > 0.0012 and not fix_yaw:
                herr = wrap(math.atan2(dy, dx) - yaw)
                if abs(herr) > 0.11:
                    self.mode = "turn"
                    u = herr - self.YAW_DAMP * w
                    self.dir = 1.0 if u >= 0 else -1.0
                    self.theta = float(np.clip(abs(u) / self.TURN_GAIN, 0.015, 0.12))
                    self.kappa = 0.0
                else:
                    self.mode = "drive"
                    self.theta = float(np.clip(
                        math.asin(min(1.0, self.slip * d / (2.0 * self.length))),
                        0.012, 0.16))
                    self.kappa = float(np.clip(2.0 * herr - 0.25 * w, -0.30, 0.30))
            elif abs(e) > 0.012:
                self.mode = "turn"
                u = e - self.YAW_DAMP * w
                self.dir = 1.0 if u >= 0 else -1.0
                self.theta = float(np.clip(abs(u) / self.TURN_GAIN, 0.012, 0.10))
                self.kappa = 0.0
            else:
                self.mode = "hold"
            self.cycles += 1
        k = self.k
        press_a = float(np.clip(-self.press / c.press_limit, -1.0, 0.0))
        lift = 1.0
        if self.mode == "hold":
            a_r = a_l = 0.0
            pitch_a = float(np.clip(-0.04 / c.press_limit, -1.0, 0.0))
            cyc = 1
        elif self.mode == "turn":
            pl, pw, pr, pc = self.PL, self.PW, self.PR, self.PC
            cyc = pl + pw + pr + pc
            s = self.theta * self.dir
            if k < pl:
                f = (k + 1) / pl
                a_r = a_l = s * f
                pitch_a = lift + (press_a - lift) * f
            elif k < pl + pw:
                f = (k - pl + 1) / pw
                a_r = a_l = s * (1 - 2 * f)
                pitch_a = press_a
            elif k < pl + pw + pr:
                a_r = a_l = -s
                f = (k - pl - pw + 1) / pr
                pitch_a = press_a + (lift - press_a) * f
            else:
                f = (k - pl - pw - pr + 1) / pc
                a_r = a_l = -s * (1 - 2 * f)
                pitch_a = lift
        else:
            pl, pw, pr, pc = self.PL, self.PW, self.PR, self.PC
            cyc = pl + pw + pr + pc
            sr = self.theta * (1.0 - self.kappa)
            sl = self.theta * (1.0 + self.kappa)
            if k < pl:
                f = (k + 1) / pl
                f = f * f * (3 - 2 * f)
                a_r = -sr * f
                a_l = sl * f
                pitch_a = lift + (press_a - lift) * f
            elif k < pl + pw:
                f = (k - pl + 1) / pw
                a_r = sr * (-1 + 2 * f)
                a_l = sl * (1 - 2 * f)
                pitch_a = press_a
            elif k < pl + pw + pr:
                f = (k - pl - pw + 1) / pr
                f = f * f * (3 - 2 * f)
                a_r = sr
                a_l = -sl
                pitch_a = press_a + (lift - press_a) * f
            else:
                f = (k - pl - pw - pr + 1) / pc
                a_r = sr * (1 - 2 * f)
                a_l = sl * (-1 + 2 * f)
                pitch_a = lift
        self.k = k + 1
        if self.k >= cyc:
            self.k = 0
        return np.array([[a_r / c.yaw_limit, pitch_a,
                          a_l / c.yaw_limit, pitch_a]], dtype=np.float64)


class JumpGait:
    """Row up, center, hop the 25 mm gap, then row to the goal."""

    MAX_RETRIES = 2
    FINE_TICKS = 700
    POST_SETTLE = 24
    RECOVER = 14

    def __init__(self, cfg: SingleWalkConfig):
        self.cfg = cfg
        self.rough = course_gait(cfg, [JUMP_STAGE], 0.02)
        self.fine = FineGait(cfg, JUMP_LAUNCH[0], JUMP_LAUNCH[1],
                             max_ticks=self.FINE_TICKS)
        # the 0.30 rad climb press is kept after landing: a gentler press
        # (tested 0.06-0.15 rad) loses traction on the 6 mm deck and 1 of 10
        # Jump seeds stalls short of the goal.
        self.finish = course_gait(cfg, [JUMP_GOAL], 0.02)
        self.seq = jump_actions(cfg)
        self.stage = 0
        self.ji = 0
        self.post_ticks = 0
        self.retries = 0
        self.backup_gait = None
        self.backup_ticks = 0
        self.backup_hold = 0
        self.diagnostics = []

    def _retry_from_backup(self, obs, t: int):
        self.retries += 1
        self.diagnostics.append(f"FINE_TIMEOUT_RETRY_{self.retries}")
        if self.retries > self.MAX_RETRIES:
            self.diagnostics.append("FINE_TIMEOUT_FINAL")
            self.stage = 5
            return None
        # Retreat 22 mm to a clean launch-deck spot, then fine-center again.
        self.backup_gait = course_gait(
            self.cfg, [(JUMP_LAUNCH[0] - 0.022, 0.0)], 0.02)
        self.backup_ticks = 0
        self.backup_hold = 0
        self.stage = 4
        return self.backup_gait(obs, t)

    def __call__(self, obs, t: int = 0) -> np.ndarray:
        x, y, yaw = self.fine.state(obs)
        if self.stage == 0:
            if abs(x - JUMP_STAGE[0]) <= 0.009 and abs(y - JUMP_STAGE[1]) <= 0.008:
                self.stage = 1
                return self.fine(obs, t)
            return self.rough(obs, t)
        if self.stage == 1:
            if self.fine.hop_ready(obs):
                self.stage = 2
                self.ji = 1
                return self.seq[0].reshape(1, 4)
            if self.fine.timed_out:
                a = self._retry_from_backup(obs, t)
                if a is not None:
                    return a
                self.stage = 5
                return np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
            return self.fine(obs, t)
        if self.stage == 2:
            a = self.seq[self.ji]
            self.ji += 1
            if self.ji >= len(self.seq):
                # Do not start a fresh stroke from the swept hop pose: the arm
                # swing back to zero presses the ball backwards into the gap.
                self.stage = 3
                self.post_ticks = 0
                self.finish = course_gait(self.cfg, [JUMP_GOAL], 0.02)
            return a.reshape(1, 4)
        if self.stage == 3:
            # Brake with the arms held at contact, then lift and center them
            # clear of the deck before the finish gait starts.
            self.post_ticks += 1
            if self.post_ticks <= self.POST_SETTLE:
                return np.array([[float(obs[0, 9]), 0.0,
                                  float(obs[0, 11]), 0.0]], dtype=np.float64)
            if self.post_ticks <= self.POST_SETTLE + self.RECOVER:
                return np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float64)
            self.stage = 7
            return self.finish(obs, t)
        if self.stage == 4:
            self.backup_ticks += 1
            a = self.backup_gait(obs, t)
            if self.backup_gait.mode == "hold":
                self.backup_hold += 1
            else:
                self.backup_hold = 0
            speed = math.hypot(float(obs[0, 4]) * self.cfg.v_max,
                               float(obs[0, 5]) * self.cfg.v_max)
            if (self.backup_hold >= 8 and speed <= 0.020
                    and abs(y) <= 0.010):
                self.fine = FineGait(self.cfg, JUMP_LAUNCH[0], JUMP_LAUNCH[1],
                                     max_ticks=self.FINE_TICKS)
                self.stage = 1
                return self.fine(obs, t)
            if self.backup_ticks > 600:
                self.diagnostics.append("BACKUP_TIMEOUT")
                self.stage = 5
                return np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
            return a
        if self.stage == 5:
            # Failed staging: stay at contact; the gate reports a failure.
            return np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        if self.stage == 7:
            return self.finish(obs, t)
        return self.finish(obs, t)


class GauntletGait:
    """Long course with stopped fine staging and settle around both hops.

    Each gap has an approach stop, a FineGait center on the launch point (using
    the same pose, yaw-rate and arm-center limits as Jump), the hop, and a
    contact hold plus arm lift before the next driving stage.
    """

    FINE_TICKS = 800
    GOAL_FINE_TICKS = 900
    HOLD_TICKS = 12
    POST_SETTLE = 24
    RECOVER = 14
    MAX_RETRIES = 2
    # Stronger steering on the wide 110 mm Gauntlet decks than on the
    # 36 mm Bridge deck: KP=1.2, KD=0.20, KMAX=0.50, THETA_MAX=0.35.
    COURSE_TUNE = {"KP": 1.2, "KD": 0.20, "KMAX": 0.50, "THETA_MAX": 0.35}

    def __init__(self, cfg: SingleWalkConfig):
        self.cfg = cfg
        self.seq = jump_actions(cfg)
        self.stage = "approach"
        self.gap = 0
        self.ji = 0
        self.jumps = 0
        self.retries = [0, 0]
        self.diagnostics = []
        self.course = self._make_course(GAUNTLET_WAYPOINTS)
        self.fine = None
        self.final = None
        self.final_fallback = None
        self.hold_ticks = 0
        self.post_ticks = 0
        self.backup_gait = None
        self.backup_ticks = 0

    def _make_course(self, waypoints):
        g = course_gait(self.cfg, waypoints, 0.04)
        for key, value in self.COURSE_TUNE.items():
            setattr(g, key, value)
        return g

    def _speed_ok(self, obs) -> bool:
        c = self.cfg
        vx = float(obs[0, 4]) * c.v_max
        vy = float(obs[0, 5]) * c.v_max
        w = float(obs[0, 6]) * c.yaw_max
        return math.hypot(vx, vy) <= 0.020 and abs(w) <= 0.20

    def _begin_fine(self) -> None:
        launch = GAUNTLET_LAUNCH[self.gap]
        self.fine = FineGait(self.cfg, launch[0], launch[1],
                             max_ticks=self.FINE_TICKS)
        self.stage = "fine"
        self.hold_ticks = 0

    def _begin_backup(self) -> None:
        self.retries[self.gap] += 1
        self.diagnostics.append(
            f"GAUNTLET_FINE_TIMEOUT_GAP{self.gap + 1}_RETRY{self.retries[self.gap]}")
        if self.retries[self.gap] > self.MAX_RETRIES:
            self.diagnostics.append(
                f"GAUNTLET_FINE_TIMEOUT_GAP{self.gap + 1}_FINAL")
            self.stage = "fail"
            return
        bx = GAUNTLET_LAUNCH[self.gap][0] - 0.035
        self.backup_gait = course_gait(self.cfg, [(bx, 0.0)], 0.04)
        self.backup_ticks = 0
        self.hold_ticks = 0
        self.stage = "backup"

    def _approach(self, obs, t: int, gait):
        a = gait(obs, t)
        if gait.mode == "hold":
            self.hold_ticks += 1
            if self.hold_ticks >= self.HOLD_TICKS and self._speed_ok(obs):
                self._begin_fine()
                return self.fine(obs, t)
        else:
            self.hold_ticks = 0
        return a

    def __call__(self, obs, t: int = 0) -> np.ndarray:
        if self.stage == "approach":
            return self._approach(obs, t, self.course)
        if self.stage == "backup":
            self.backup_ticks += 1
            a = self._approach(obs, t, self.backup_gait)
            if self.stage == "backup" and self.backup_ticks > 600:
                self.diagnostics.append(
                    f"GAUNTLET_BACKUP_TIMEOUT_GAP{self.gap + 1}")
                self.stage = "fail"
                return np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
            return a
        if self.stage == "fine":
            if self.fine.hop_ready(obs):
                self.stage = "hop"
                self.ji = 1
                self.jumps += 1
                return self.seq[0].reshape(1, 4)
            if self.fine.timed_out:
                self._begin_backup()
                if self.stage == "fail":
                    return np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
                return self.backup_gait(obs, t)
            return self.fine(obs, t)
        if self.stage == "hop":
            a = self.seq[self.ji]
            self.ji += 1
            if self.ji >= len(self.seq):
                self.stage = "recover"
                self.post_ticks = 0
            return a.reshape(1, 4)
        if self.stage == "recover":
            self.post_ticks += 1
            if self.post_ticks <= self.POST_SETTLE:
                return np.array([[float(obs[0, 9]), 0.0,
                                  float(obs[0, 11]), 0.0]], dtype=np.float64)
            if self.post_ticks <= self.POST_SETTLE + self.RECOVER:
                return np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float64)
            if self.gap == 0:
                self.gap = 1
                self.course = self._make_course(GAUNTLET_WAYPOINTS_2)
                self.hold_ticks = 0
                self.stage = "approach"
                return self._approach(obs, t, self.course)
            self.final = FineGait(self.cfg, GAUNTLET_GOAL[0], GAUNTLET_GOAL[1],
                                  max_ticks=self.GOAL_FINE_TICKS)
            self.final_fallback = None
            self.stage = "final"
            return self.final(obs, t)
        if self.stage == "final":
            if self.final.timed_out:
                if self.final_fallback is None:
                    self.diagnostics.append("GOAL_FINE_TIMEOUT")
                    self.final_fallback = self._make_course([GAUNTLET_GOAL])
                return self.final_fallback(obs, t)
            return self.final(obs, t)
        return np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)


def make_policy(task_id: str, cfg: SingleWalkConfig):
    if task_id == "bridge":
        return course_gait(cfg, BRIDGE_WAYPOINTS, 0.02)
    if task_id == "jump":
        return JumpGait(cfg)
    if task_id == "gauntlet":
        return GauntletGait(cfg)
    raise KeyError(task_id)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def arm_floor_contact(env: SingleWalkEnv) -> bool:
    """True when an arm geom is in contact with the base floor plane."""
    for k in range(int(env.data.ncon)):
        c = env.data.contact[k]
        pair = {int(c.geom1), int(c.geom2)}
        if (pair & env.arm_geoms) and env.floor_geom in pair:
            return True
    return False


def evaluate_task(task_id: str, seeds=range(3, 13), tail_ticks: int = 120) -> dict:
    """Run each seed once and report reach, clearance, bridge width and gates."""
    env = make_task_env(task_id, seed=0)
    cfg = env.cfg
    rows = []
    for seed in seeds:
        policy = make_policy(task_id, cfg)
        obs = env.reset(seed=seed)
        zmax = 0.0
        diag = []
        gap_xs = []
        bridge_xs = []
        if task_id == "jump":
            gap_xs = [JUMP_GAP_X]
        elif task_id == "gauntlet":
            gap_xs = list(GAUNTLET_GAPS)
            bridge_xs = list(GAUNTLET_BRIDGE_X)
        elif task_id == "bridge":
            bridge_xs = [BRIDGE_DECK_X]
        gap_z = [[] for _ in gap_xs]
        gap_floor = [0 for _ in gap_xs]
        bridge_y = [[] for _ in bridge_xs]
        bridge_z = [[] for _ in bridge_xs]
        for t in range(cfg.max_steps):
            obs, _, done, info = env.step(policy(obs, t))
            zmax = max(zmax, info["zmax_mm"])
            for g, (gx0, gx1) in enumerate(gap_xs):
                if gx0 < env.x < gx1:
                    gap_z[g].append(env.z * 1000.0)
                    if arm_floor_contact(env):
                        gap_floor[g] += 1
            for b, (bx0, bx1) in enumerate(bridge_xs):
                if bx0 + 0.010 < env.x < bx1 - 0.010:
                    bridge_y[b].append(abs(env.y) * 1000.0)
                    bridge_z[b].append(env.z * 1000.0)
            if done:
                break
        hit = bool(env.success())
        steps = env.steps
        err = env.goal_error_mm()
        diag = list(getattr(policy, "diagnostics", []))
        hold = task_hold(task_id, cfg)
        for _ in range(tail_ticks):
            obs, _, _, _ = env.step(hold(obs, 0))
        settle_err = env.goal_error_mm()
        settle_z = env.z * 1000.0
        row = {
            "seed": seed, "hit": hit, "steps": steps, "err": err,
            "settle_err": settle_err, "settle_z": settle_z, "zmax": zmax,
            "contact_ticks": env.contact_ticks,
            "contact_segments": env.contact_segments,
            "gap_min": [min(v) if v else None for v in gap_z],
            "gap_floor_ticks": gap_floor,
            "bridge_ymax": [max(v) if v else None for v in bridge_y],
            "bridge_zmin": [min(v) if v else None for v in bridge_z],
            "diag": diag,
        }
        if task_id == "bridge":
            ok = (hit and settle_err <= cfg.success_tol * 1000.0
                  and row["bridge_ymax"][0] <= 10.0
                  and row["bridge_zmin"][0] >= 5.0)
            if not ok:
                if not hit:
                    code = "BRIDGE_NO_REACH"
                elif settle_err > cfg.success_tol * 1000.0:
                    code = "BRIDGE_SETTLE"
                elif row["bridge_ymax"][0] > 10.0:
                    code = "BRIDGE_DRIFT"
                else:
                    code = "BRIDGE_DECK_Z"
            else:
                code = "OK"
        elif task_id == "jump":
            ok = (hit and settle_err <= cfg.success_tol * 1000.0
                  and row["gap_min"][0] is not None and row["gap_min"][0] >= 4.0
                  and zmax >= 10.0)
            if not ok:
                if not hit:
                    code = "JUMP_NO_REACH"
                elif settle_err > cfg.success_tol * 1000.0:
                    code = "JUMP_SETTLE"
                elif row["gap_min"][0] is None:
                    code = "JUMP_NO_GAP"
                elif row["gap_min"][0] < 4.0:
                    code = "JUMP_GAP_CLEARANCE"
                else:
                    code = "JUMP_HOP_LOW"
            else:
                code = "OK"
        else:
            ok = (hit and settle_err <= cfg.success_tol * 1000.0
                  and len(row["gap_min"]) == 2
                  and all(v is not None and v >= 4.0 for v in row["gap_min"])
                  and all(v is not None and v <= 12.0 for v in row["bridge_ymax"]))
            if not ok:
                if not hit:
                    code = "GAUNTLET_NO_REACH"
                elif settle_err > cfg.success_tol * 1000.0:
                    code = "GAUNTLET_SETTLE"
                elif row["gap_min"][0] is None or row["gap_min"][0] < 4.0:
                    code = "GAUNTLET_GAP1"
                elif row["gap_min"][1] is None or row["gap_min"][1] < 4.0:
                    code = "GAUNTLET_GAP2"
                else:
                    code = "GAUNTLET_BRIDGE_DRIFT"
            else:
                code = "OK"
        row["gate"] = bool(ok)
        row["code"] = code
        rows.append(row)

    def mean(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    def gmean(key, idx):
        vals = [r[key][idx] for r in rows if r[key][idx] is not None]
        return float(np.mean(vals)) if vals else None

    codes = {}
    diags = {}
    for r in rows:
        codes[r["code"]] = codes.get(r["code"], 0) + 1
        for d in r["diag"]:
            diags[d] = diags.get(d, 0) + 1
    return {
        "task": task_id,
        "n": len(rows),
        "reach_n": sum(r["hit"] for r in rows),
        "gate_n": sum(r["gate"] for r in rows),
        "failure_codes": codes,
        "diag_codes": diags,
        "settle_err_mm": mean("settle_err"),
        "settle_z_mm": mean("settle_z"),
        "steps": mean("steps"),
        "zmax_mm": max(r["zmax"] for r in rows),
        "contact_ticks": mean("contact_ticks"),
        "contact_segments": mean("contact_segments"),
        "gap_min_mm": [gmean("gap_min", i) for i in range(len(gap_xs))],
        "gap_floor_ticks_max": max((max(r["gap_floor_ticks"], default=0) for r in rows), default=0),
        "bridge_ymax_mm": [gmean("bridge_ymax", i) for i in range(len(bridge_xs))],
        "bridge_zmin_mm": [gmean("bridge_zmin", i) for i in range(len(bridge_xs))],
        "rows": rows,
    }


def export_task_scene(task_id: str, path, seed: int = 3, tail_ticks: int = 120) -> dict:
    """Record one scripted rollout for the 3D viewer."""
    env = make_task_env(task_id, seed=seed)
    policy = make_policy(task_id, env.cfg)
    boxes = TASK_BOXES[task_id]
    payload = export_single_scene(
        env, policy, path, seed=seed,
        boxes=[dict(name=b["name"], kind=b["kind"], pos=list(b["pos"]), size=list(b["size"]))
               for b in boxes],
        tail_ticks=tail_ticks, hold_fn=task_hold(task_id, env.cfg),
        target_z=HOP_PLATFORM_H,
    )
    return payload


if __name__ == "__main__":
    import sys

    seeds = [int(s) for s in sys.argv[1:]] or list(range(3, 13))
    for name in TASK_IDS:
        r = evaluate_task(name, seeds)
        print(f"{name:9s} gate {r['gate_n']}/{r['n']} reach {r['reach_n']}/{r['n']} "
              f"err {r['settle_err_mm']:.2f}mm steps {r['steps']:.0f} "
              f"zmax {r['zmax_mm']:.2f}mm gaps {r['gap_min_mm']} "
              f"floorTicksMax {r['gap_floor_ticks_max']} "
              f"bridgeYmax {r['bridge_ymax_mm']} bridgeZmin {r['bridge_zmin_mm']}")
