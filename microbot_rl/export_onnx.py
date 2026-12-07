"""Export a trained policy to ONNX, the format a real module runtime would load.

    python -m microbot_rl.export_onnx --ckpt runs/block6/best.pt --out runs/block6/policy.onnx

Observation normalisation is fused into the graph, so the exported model takes
raw swarm observations ``(n_modules, obs_dim)`` and returns the deterministic
mean action ``(n_modules, act_dim)`` -- one forward pass per control tick, no
Python source needed on the robot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .policy import ModulePolicy


class DeployablePolicy(torch.nn.Module):
    """raw obs -> normalise -> tanh(mean action)."""

    def __init__(self, policy: ModulePolicy, mean: np.ndarray, var: np.ndarray, clip: float = 5.0):
        super().__init__()
        self.policy = policy
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(1.0 / np.sqrt(var + 1e-6), dtype=torch.float32))
        self.clip = clip

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        z = torch.clamp((obs - self.mean) * self.scale, -self.clip, self.clip)
        action, _, _ = self.policy.act(z, deterministic=True)
        return action


def main() -> None:
    p = argparse.ArgumentParser(description="Export a trained microbot policy to ONNX")
    p.add_argument("--ckpt", default="runs/block6/best.pt")
    p.add_argument("--out", default="runs/block6/policy.onnx")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    policy = ModulePolicy(ckpt["obs_dim"], ckpt["act_dim"], ckpt.get("hidden", 128))
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    norm = ckpt.get("norm", {"mean": np.zeros(ckpt["obs_dim"]), "var": np.ones(ckpt["obs_dim"])})
    model = DeployablePolicy(policy, norm["mean"], norm["var"]).eval()

    dummy = torch.zeros(1, ckpt["obs_dim"])
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "n_modules"}, "action": {0: "n_modules"}},
        opset_version=17,
    )
    print(f"wrote {path}  ({path.stat().st_size / 1024:.1f} KiB)")

    try:
        import onnx

        onnx.checker.check_model(onnx.load(str(path)))
        print("onnx checker: ok")
    except ImportError:
        print("(install `onnx` to validate the graph)")


if __name__ == "__main__":
    main()
