"""microbot-rl: train self-assembling magnetic microbots in simulation.

Same loop as Microduck's RL rig -- physics env, PPO, checkpoints, rendered
rollouts, ONNX export -- but for a lattice of docking modules.
"""

from .config import EnvConfig, RewardConfig, TrainConfig
from .env import MicroAssemblyEnv, make_env
from .lattice import Lattice, SHAPES
from .policy import ModulePolicy

__all__ = [
    "EnvConfig",
    "RewardConfig",
    "TrainConfig",
    "MicroAssemblyEnv",
    "make_env",
    "Lattice",
    "SHAPES",
    "ModulePolicy",
]
__version__ = "0.1.0"
