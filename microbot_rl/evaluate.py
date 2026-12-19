"""Evaluate a trained policy and render it.

    python -m microbot_rl.evaluate --ckpt runs/block6/best.pt --episodes 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .env import make_env
from .normalizer import ObsNormalizer
from .policy import ModulePolicy
from .render import export_scene, render_episode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a microbot self-assembly policy")
    p.add_argument("--ckpt", default="runs/block6/best.pt")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--gif", default="runs/eval/episode.gif")
    p.add_argument("--mp4", default="runs/eval/episode.mp4")
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--scene", default=None, help="also export a 3D rollout JSON (e.g. runs/x/scene.json)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--task", default=None, choices=["assemble", "walk"],
                   help="defaults to the task recorded in the checkpoint")
    return p.parse_args()


def load_policy(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    policy = ModulePolicy(ckpt["obs_dim"], ckpt["act_dim"], ckpt.get("hidden", 128))
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    norm = ObsNormalizer(ckpt["obs_dim"])
    if "norm" in ckpt:
        norm.load_state_dict(ckpt["norm"])
    return policy, norm, ckpt


def main() -> None:
    args = parse_args()
    policy, norm, ckpt = load_policy(args.ckpt)
    task = args.task or ckpt.get("task", "assemble")
    if task == "walk":
        from .walk import WalkEnv

        env = WalkEnv(seed=args.seed)
    else:
        env = make_env(ckpt.get("shape", "block6"), seed=args.seed)

    def policy_fn(obs, _t=0):
        with torch.no_grad():
            a, _, _ = policy.act(torch.as_tensor(norm(obs)), deterministic=not args.stochastic)
        return a.numpy().astype(np.float64)

    formed, dock, rms, rets = [], [], [], []
    for ep in range(args.episodes):
        obs = env.reset(seed=args.seed + ep)
        total = 0.0
        done = False
        while not done:
            obs, r, done, _ = env.step(policy_fn(obs))
            total += float(np.mean(r))
        formed.append(float(env.formed()))
        dock.append(env.dock_fraction())
        rms.append(env.rms_error_mm())
        rets.append(total)
        print(
            f"ep {ep + 1}/{args.episodes}: return {total:7.2f} docked {env.dock_fraction():.2f} "
            f"rms {env.rms_error_mm():5.1f}mm formed={env.formed()}"
        )

    print(
        f"\nmean | return {np.mean(rets):.2f} | docked {np.mean(dock):.2f} "
        f"| rms {np.mean(rms):.1f}mm | formed {np.mean(formed):.0%}"
    )

    info = render_episode(env, policy_fn, Path(args.gif), Path(args.mp4), seed=args.seed)
    print(f"rendered {info['gif']} ({info['frames']} frames)")
    if args.scene:
        export_scene(env, policy_fn, Path(args.scene), seed=args.seed)
        print(f"exported 3D scene {args.scene}")


if __name__ == "__main__":
    main()
