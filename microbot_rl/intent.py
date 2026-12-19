"""Swarm-intent layer: the BCI / high-level commander that sits above the plant.

A brain-computer interface should not talk to thousands of low-level thrusters.
It decodes *intent* -- which shape, where, how confident the decoder is -- and
this module turns that intent into lattice targets and per-module actions.  The
same layer works for any command source: a BCI decoder, a keyboard, a script or
a learned high-level policy.

    from microbot_rl.intent import SwarmIntent, IntentCommander
    from microbot_rl.env import make_env

    env = make_env("tee5", max_steps=2000)
    cmd = IntentCommander(env)
    cmd.command(SwarmIntent.shape("tee5", origin=(0.02, 0.0), yaw=0.2, confidence=0.9))
    obs = env.reset(seed=7)
    for _ in range(env.cfg.max_steps):
        obs, _, done, _ = env.step(cmd(obs))
        if done:
            break

Design notes
------------
* Intent is a small, explicit record so a decoder can be swapped without
  touching the plant: mode (idle / shape / goto), shape, origin, yaw, goal,
  confidence and throttle.
* ``from_bci`` is the one place that knows about a raw decoder vector.  Its
  mapping is deliberately simple and normalised: (x, y, shape index, confidence)
  in [-1, 1]; adapt it to the real headset once the electrode map exists.
* Confidence gates the command: below ``min_confidence`` the swarm holds still.
* ``apply_intent`` retargets the env to any face-connected voxel shape on the
  ball lattice (see ``microbot_rl.lattice``) without rebuilding the MuJoCo model,
  as long as the shape has the same module count and no more links than the
  model has weld slots.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import EnvConfig
from .lattice import ALL_SHAPES, Lattice


@dataclass
class SwarmIntent:
    """What the commander wants the swarm to do right now."""

    mode: str = "idle"                    # "idle" | "shape" | "goto"
    shape: str | list | None = None       # lattice name or ASCII rows/layers
    origin: np.ndarray = field(default_factory=lambda: np.zeros(2))
    yaw: float = 0.0
    goal: np.ndarray | None = None        # (x, y) for "goto" / walking swarms
    confidence: float = 0.0               # decoder confidence, 0..1
    throttle: float = 1.0                 # 0..1 scales planar and yaw commands

    @classmethod
    def idle(cls) -> "SwarmIntent":
        return cls()

    @classmethod
    def shape_intent(cls, shape, origin=(0.0, 0.0), yaw: float = 0.0,
                     confidence: float = 1.0, throttle: float = 1.0) -> "SwarmIntent":
        return cls(mode="shape", shape=shape, origin=np.asarray(origin, dtype=float),
                   yaw=float(yaw), confidence=float(confidence), throttle=float(throttle))

    @classmethod
    def goto_intent(cls, goal, confidence: float = 1.0, throttle: float = 1.0) -> "SwarmIntent":
        return cls(mode="goto", goal=np.asarray(goal, dtype=float),
                   confidence=float(confidence), throttle=float(throttle))


def from_bci(vec, cover: float = 0.30, min_confidence: float = 0.6,
             shapes: list[str] | None = None, origin=(0.0, 0.0)) -> SwarmIntent:
    """Decode a normalised BCI vector into a :class:`SwarmIntent`.

    ``vec`` is (x, y, shape_index, confidence), each in [-1, 1]:
      * x, y          -- decoded travel direction (Joy-to-shape or centroid goal)
      * shape_index   -- -1..1 across ``shapes`` (defaults to the built-in list)
      * confidence    -- decoder certainty; below ``min_confidence`` means idle.

    This is the adapter to replace when the real headset exists; the rest of
    the stack only ever sees a :class:`SwarmIntent`.
    """
    v = np.clip(np.asarray(vec, dtype=float).reshape(4), -1.0, 1.0)
    conf = float((v[3] + 1.0) / 2.0)
    if conf < min_confidence:
        return SwarmIntent.idle()
    names = list(shapes) if shapes else list(ALL_SHAPES)
    pick = int(round((v[2] + 1.0) / 2.0 * (len(names) - 1)))
    goal = np.asarray(origin, dtype=float) + v[:2] * cover
    return SwarmIntent.shape_intent(names[pick], origin=origin, confidence=conf,
                                    throttle=min(1.0, 0.35 + conf))


def intent_lattice(intent: SwarmIntent, cfg: EnvConfig) -> Lattice:
    """The lattice an intent asks for (raises for shapes that are not a lattice)."""
    return Lattice(intent.shape, cfg.pitch, cfg.module_height)


def apply_intent(env, intent: SwarmIntent) -> np.ndarray:
    """Retarget ``env`` to the shape this intent names.  Returns the new targets.

    The MuJoCo model is not rebuilt: only the target slots, the docking pairs
    and their weld bindings change.  For a ``goto`` intent the targets become
    the goal column (the walker env uses its own goal bookkeeping).
    """
    cfg = env.cfg
    if intent.mode == "goto" and intent.goal is not None:
        goal = np.asarray(intent.goal, dtype=float)
        env.targets = np.tile(np.array([goal[0], goal[1], 0.0]), (env.n, 1))
        env._obs_cache = None
        return env.targets
    if intent.mode != "shape":
        return env.targets

    lat = Lattice(intent.shape, cfg.pitch, cfg.module_height)
    if lat.n != env.n:
        raise ValueError(f"shape {intent.shape!r} has {lat.n} sites but the env has "
                         f"{env.n} modules; build the env for the same shape")
    if len(lat.adjacent) > env.n_welds:
        raise ValueError(f"shape {intent.shape!r} needs {len(lat.adjacent)} weld slots "
                         f"but the model has {env.n_welds}")

    c, s = np.cos(intent.yaw), np.sin(intent.yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    origin = np.array([intent.origin[0], intent.origin[1], 0.0])

    env.lattice = lat
    env.max_pairs = len(lat.adjacent)
    env.three_d = lat.vertical
    env.max_level = lat.levels - 1
    env.perm = env._assign(env.poses())
    env.targets = lat.sites @ rot.T + origin
    env._build_pairs()
    env._bind_welds()
    env._obs_cache = None
    return env.targets


class IntentCommander:
    """Runs one intent at a time on an env: target, policy and action gate.

    ``command(intent)`` stores the intent, retargets the env for shape intents
    and picks a low-level controller: the scripted assembler for assembly, a
    hover/zero policy for idle, or a caller-supplied ``goto_policy`` for walk
    intents.  Calling the commander with an observation returns the actions.
    """

    def __init__(self, env, policy_factory=None, goto_policy=None,
                 min_confidence: float = 0.4):
        self.env = env
        self.policy_factory = policy_factory
        self.goto_policy = goto_policy
        self.min_confidence = float(min_confidence)
        self.intent: SwarmIntent = SwarmIntent.idle()
        self.policy = None

    def command(self, intent: SwarmIntent) -> None:
        self.intent = intent
        if intent.confidence < self.min_confidence or intent.mode == "idle":
            self.policy = None
            return
        if intent.mode == "shape":
            apply_intent(self.env, intent)
            if self.policy_factory is not None:
                self.policy = self.policy_factory(self.env)
            else:
                from .scripted import Sequencer

                self.policy = Sequencer(self.env)
        elif intent.mode == "goto":
            if self.goto_policy is not None:
                apply_intent(self.env, intent)
                self.policy = self.goto_policy
            else:
                raise ValueError("a goto intent needs goto_policy (e.g. Gait on WalkEnv)")

    def command_from_bci(self, vec, **kwargs) -> SwarmIntent:
        intent = from_bci(vec, **kwargs)
        self.command(intent)
        return intent

    def __call__(self, obs, t: int = 0) -> np.ndarray:
        if self.policy is None:
            return np.zeros((self.env.n, self.env.act_dim))
        a = np.asarray(self.policy(obs, t), dtype=float).copy()
        if self.intent.throttle < 1.0:
            # throttle scales planar drive and yaw, leaves vertical hold alone
            a[:, :2] *= self.intent.throttle
            if a.shape[1] > 3:
                a[:, 3] *= self.intent.throttle
        return a

    @property
    def active(self) -> bool:
        return self.policy is not None
