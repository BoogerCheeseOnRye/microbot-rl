"""Train a self-assembly policy.

    python -m microbot_rl.train --shape block6 --iters 300 --out runs/block6

Mirrors the Microduck training loop: env -> PPO -> checkpoints -> rendered
preview of the current policy.  Writes ``metrics.csv``, ``config.json``,
``ckpt.pt`` / ``best.pt``, ``preview_*.gif`` and, at the end, ``index.html``.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import EnvConfig, RewardConfig, TrainConfig
from .env import MicroAssemblyEnv
from .lattice import ALL_SHAPES
from .normalizer import ObsNormalizer
from .policy import ModulePolicy
from .ppo import Rollout, compute_gae, ppo_update
from .render import export_scene, render_episode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a microbot self-assembly policy")
    p.add_argument("--shape", default="block6", choices=ALL_SHAPES)
    p.add_argument("--task", default="assemble", choices=["assemble", "walk"])
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--max-steps", type=int, default=None,
                   help="episode length in control ticks (default: EnvConfig.max_steps)")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--spawn-radius", type=float, default=None)
    p.add_argument("--w-site", type=float, default=None)
    p.add_argument("--w-align", type=float, default=None)
    p.add_argument("--w-shape", type=float, default=None)
    p.add_argument("--w-dock", type=float, default=None)
    p.add_argument("--terminal-bonus", type=float, default=None)
    p.add_argument("--ent-coef", type=float, default=None)
    p.add_argument("--rollout", type=int, default=256, help="env steps per iteration")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default="runs/block6")
    p.add_argument("--preview-every", type=int, default=50)
    p.add_argument("--resume", default=None)
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--no-render", action="store_true",
                   help="skip the final gif/mp4 render (checkpoints are still saved)")
    return p.parse_args()


def make_policy_fn(policy: ModulePolicy, norm: ObsNormalizer, deterministic: bool = True):
    def fn(obs: np.ndarray, _t: int = 0) -> np.ndarray:
        with torch.no_grad():
            a, _, _ = policy.act(torch.as_tensor(norm(obs)), deterministic=deterministic)
        return a.numpy().astype(np.float64)

    return fn


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, args.threads))
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env_cfg = EnvConfig(shape=args.shape)
    if args.max_steps is not None:
        env_cfg.max_steps = int(args.max_steps)
    reward_cfg = RewardConfig()
    for field in ("w_site", "w_align", "w_shape", "w_dock", "terminal_bonus"):
        val = getattr(args, field)
        if val is not None:
            setattr(reward_cfg, field, float(val))
    if args.spawn_radius is not None:
        env_cfg.spawn_radius = float(args.spawn_radius)
    train_cfg = TrainConfig(
        iters=args.iters,
        rollout_steps=args.rollout,
        hidden=args.hidden,
        lr=args.lr,
        seed=args.seed,
        threads=args.threads,
    )
    if args.gamma is not None:
        train_cfg.gamma = float(args.gamma)
    if args.ent_coef is not None:
        train_cfg.ent_coef = float(args.ent_coef)
    if args.task == "walk":
        from .walk import WalkEnv

        env = WalkEnv(env_cfg, reward_cfg, seed=args.seed)
        shape_label = "walk4"
    else:
        env = MicroAssemblyEnv(env_cfg, reward_cfg, seed=args.seed)
        shape_label = args.shape
    norm = ObsNormalizer(env.obs_dim)
    hidden = args.hidden
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        hidden = int(ckpt.get("hidden", args.hidden))
    train_cfg.hidden = hidden
    policy = ModulePolicy(env.obs_dim, env.act_dim, hidden)
    optim = torch.optim.Adam(policy.parameters(), lr=train_cfg.lr, eps=1e-5)

    start_iter = 1
    if ckpt is not None:
        policy.load_state_dict(ckpt["policy"])
        if "optim" in ckpt:
            optim.load_state_dict(ckpt["optim"])
        if "norm" in ckpt:
            norm.load_state_dict(ckpt["norm"])
        start_iter = ckpt.get("iter", 0) + 1
        print(f"resumed {args.resume} at iter {start_iter}")

    (out / "config.json").write_text(
        json.dumps(
            {
                "shape": shape_label,
                "task": args.task,
                "modules": env.n,
                "obs_dim": env.obs_dim,
                "act_dim": env.act_dim,
                "env": env_cfg.to_dict(),
                "reward": reward_cfg.to_dict(),
                "train": train_cfg.to_dict(),
            },
            indent=2,
        )
    )

    def save(path: Path, it: int, best: bool) -> None:
        payload = {
            "policy": policy.state_dict(),
            "iter": it,
            "obs_dim": env.obs_dim,
            "act_dim": env.act_dim,
            "shape": args.shape,
            "task": args.task,
            "hidden": hidden,
            "norm": norm.state_dict(),
        }
        if not best:
            payload["optim"] = optim.state_dict()
        torch.save(payload, path)

    metrics_path = out / "metrics.csv"
    fields = [
        "iter", "steps", "ep_return", "ep_len", "success_rate", "dock_frac",
        "rms_mm", "formed_rate", "policy_loss", "value_loss", "kl", "log_std", "wall_s",
    ]
    new_file = not metrics_path.exists()
    csv_file = metrics_path.open("a", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    if new_file:
        writer.writeheader()
        csv_file.flush()

    obs_raw = env.reset(seed=args.seed)
    norm.update(obs_raw)
    obs = norm(obs_raw)

    ep_returns: list[float] = []
    ep_lens: list[int] = []
    ep_success: list[float] = []
    ep_dock: list[float] = []
    ep_rms: list[float] = []
    ep_formed: list[float] = []
    best_return = -1e9
    t0 = time.time()
    total_steps = 0

    for it in range(start_iter, args.iters + 1):
        buf = {k: [] for k in ("obs", "actions", "logp", "values", "rewards", "dones")}
        steps = 0
        while steps < train_cfg.rollout_steps:
            with torch.no_grad():
                action, logp, value = policy.act(torch.as_tensor(obs))
            act_np = action.numpy()
            next_raw, reward, done, info = env.step(act_np)

            buf["obs"].append(obs)
            buf["actions"].append(act_np)
            buf["logp"].append(logp.numpy())
            buf["values"].append(value.numpy())
            buf["rewards"].append(reward)
            buf["dones"].append(float(done))
            steps += 1
            total_steps += 1

            obs_raw = next_raw
            norm.update(obs_raw)
            obs = norm(obs_raw)

            if done:
                ep_returns.append(env.episode_return)
                ep_lens.append(env.steps)
                ep_success.append(float(env.formed()))
                ep_dock.append(env.dock_fraction())
                ep_rms.append(env.rms_error_mm())
                ep_formed.append(float(env.dock_fraction() >= 0.99))
                obs_raw = env.reset()
                norm.update(obs_raw)
                obs = norm(obs_raw)

        with torch.no_grad():
            _, _, last_value = policy.act(torch.as_tensor(obs), deterministic=True)

        rollout = Rollout(
            obs=np.stack(buf["obs"]),
            actions=np.stack(buf["actions"]),
            logp=np.stack(buf["logp"]),
            values=np.stack(buf["values"]),
            rewards=np.stack(buf["rewards"]).astype(np.float32),
            dones=np.asarray(buf["dones"], dtype=np.float32),
        )
        adv, returns = compute_gae(rollout, last_value.numpy(), train_cfg.gamma, train_cfg.lam)
        stats = ppo_update(policy, optim, rollout, adv, returns, train_cfg)

        def mean(xs):
            return float(np.mean(xs[-20:])) if xs else float("nan")

        row = {
            "iter": it,
            "steps": total_steps,
            "ep_return": round(mean(ep_returns), 4),
            "ep_len": round(mean(ep_lens), 2),
            "success_rate": round(mean(ep_success), 4),
            "dock_frac": round(mean(ep_dock), 4),
            "rms_mm": round(mean(ep_rms), 3),
            "formed_rate": round(mean(ep_formed), 4),
            "policy_loss": round(stats["policy_loss"], 5),
            "value_loss": round(stats["value_loss"], 5),
            "kl": round(stats["kl"], 5),
            "log_std": round(stats["entropy"], 4),
            "wall_s": round(time.time() - t0, 1),
        }
        writer.writerow(row)
        csv_file.flush()

        save(out / "ckpt.pt", it, best=False)
        if row["ep_return"] > best_return and not np.isnan(row["ep_return"]):
            best_return = row["ep_return"]
            save(out / "best.pt", it, best=True)

        if not args.quiet:
            print(
                f"it {it:4d} | steps {total_steps:7d} | return {row['ep_return']:7.2f} "
                f"| success {row['success_rate']:.2f} | dock {row['dock_frac']:.2f} "
                f"| rms {row['rms_mm']:6.1f}mm | kl {row['kl']:.3f} "
                f"| {row['wall_s']:.0f}s",
                flush=True,
            )

        if args.preview_every and it % args.preview_every == 0:
            render_episode(
                env,
                make_policy_fn(policy, norm),
                out / f"preview_{it:04d}.gif",
            )

    # final render + report --------------------------------------------------
    policy_fn = make_policy_fn(policy, norm)
    if not args.no_render:
        final = render_episode(env, policy_fn, out / "trained.gif", out / "trained.mp4", seed=args.seed)
        export_scene(env, policy_fn, out / "scene.json", seed=args.seed)
        print(
            f"\nfinal: formed={final['formed']} dock={final['dock_frac']:.2f} "
            f"rms={final['rms_mm']:.1f}mm  ->  {out / 'scene.json'}"
        )
    else:
        print(f"\nfinal: render skipped -> {out / 'ckpt.pt'}")
    print("add it to the app with: python -m microbot_rl.app")


if __name__ == "__main__":
    main()
