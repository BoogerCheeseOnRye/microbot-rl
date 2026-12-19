"""microbot-rl: train self-assembling magnetic microbots in simulation.

Same loop as Microduck's RL rig -- physics env, PPO, checkpoints, rendered
rollouts, ONNX export -- but for a lattice of docking modules.

``ModulePolicy`` (and with it torch) is imported lazily, so the environment, the
scripted controllers and the renderer work with only mujoco + numpy installed.
"""

from .config import EnvConfig, RewardConfig, TrainConfig
from .env import MicroAssemblyEnv, make_env
from .lattice import Lattice, SHAPES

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


def __getattr__(name: str):
    if name == "ModulePolicy":
        from .policy import ModulePolicy

        return ModulePolicy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
