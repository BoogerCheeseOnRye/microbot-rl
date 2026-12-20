"""Train the one-module physical-arm walker from scratch with PPO.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.train_single --iters 300

The old multi-module block6 training is retired.  This policy drives one 25 mm
module: two hinged arms row on the floor, and every motion is arm-floor
contact.  Selection uses validation seeds 200-239; fresh held-out seeds are
reserved for the final check.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import SingleWalkConfig, TrainConfig
from .normalizer import ObsNormalizer
from .policy import ModulePolicy
from .ppo import Rollout, compute_gae, ppo_update
from .single import RowGait, SingleWalkEnv, export_single_scene

VAL_SEEDS = list(range(200, 240))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a one-module walking policy")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--rollout", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default="runs/single_walk")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--resume", default=None)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def make_policy_fn(policy: ModulePolicy, norm: ObsNormalizer, deterministic: bool = True):
    def fn(obs, _t: int = 0) -> np.ndarray:
        with torch.no_grad():
            a, _, _ = policy.act(torch.as_tensor(norm(obs)), deterministic=deterministic)
        return a.numpy().astype(np.float64)
    return fn


def evaluate(env: SingleWalkEnv, fn, seeds) -> dict:
    """Evaluate a policy and apply the grounded rowing gate to every episode.

    An episode passes the gate when the underside never rises above
    ``gate_zmax_mm``, an arm tip is on the floor for at least
    ``gate_contact_ticks`` ticks, and the arm pushes repeatedly: either at
    least ``gate_segments`` separate contact phases (lift-and-row like the
    scripted gait) or contact for at least ``gate_contact_frac_alt`` of the
    episode (continuous rowing without lifting the arms).  A push-off-then-
    glide policy has too few contact ticks and too little contact time.
    """
    c = env.cfg
    hits, errs, lens, zmaxs, cts, css, cfrs, gok = [], [], [], [], [], [], [], []
    for seed in seeds:
        obs = env.reset(seed=seed)
        zmax = env.max_z
        for t in range(c.max_steps):
            obs, _, done, info = env.step(fn(obs, t))
            zmax = max(zmax, info["zmax_mm"])
            if done:
                break
        steps = max(1, env.steps)
        ct, cs, frac = env.contact_ticks, env.contact_segments, env.contact_ticks / steps
        ok = (zmax <= c.gate_zmax_mm and ct >= c.gate_contact_ticks
              and frac >= c.gate_contact_frac
              and (cs >= c.gate_segments or frac >= c.gate_contact_frac_alt))
        hits.append(float(env.success()))
        errs.append(env.goal_error_mm())
        lens.append(env.steps)
        zmaxs.append(zmax)
        cts.append(ct)
        css.append(cs)
        cfrs.append(frac)
        gok.append(bool(ok))
    return {
        "success": float(np.mean(hits)),
        "success_n": int(sum(hits)),
        "n": len(seeds),
        "goal_err_mm": float(np.mean(errs)),
        "steps": float(np.mean(lens)),
        "zmax_mm": float(np.max(zmaxs)),
        "contact_ticks": float(np.mean(cts)),
        "contact_segments": float(np.mean(css)),
        "contact_frac": float(np.mean(cfrs)),
        "gate_n": int(sum(gok)),
        "gate": bool(all(gok)),
    }


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, args.threads))
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = SingleWalkConfig()
    env = SingleWalkEnv(cfg, seed=args.seed)
    norm = ObsNormalizer(env.obs_dim)
    policy = ModulePolicy(env.obs_dim, env.act_dim, args.hidden)
    with torch.no_grad():
        policy.log_std.fill_(-0.4)     # broad exploration so the arms reach the floor
    optim = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    train_cfg = TrainConfig(
        iters=args.iters, rollout_steps=args.rollout, gamma=0.99, lam=0.95,
        lr=args.lr, clip=0.2, epochs=8, minibatches=8, ent_coef=0.001,
        vf_coef=0.5, max_grad_norm=1.0, target_kl=0.05, hidden=args.hidden,
        seed=args.seed, threads=args.threads,
    )

    start_iter = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        policy.load_state_dict(ckpt["policy"])
        if "optim" in ckpt:
            optim.load_state_dict(ckpt["optim"])
        if "norm" in ckpt:
            norm.load_state_dict(ckpt["norm"])
        for group in optim.param_groups:
            group["lr"] = args.lr
        start_iter = int(ckpt.get("iter", 0)) + 1
        print(f"resumed {args.resume} at iter {start_iter}", flush=True)

    (out / "config.json").write_text(json.dumps({
        "task": "single_walk", "shape": "single", "modules": 1,
        "obs_dim": env.obs_dim, "act_dim": env.act_dim,
        "single": cfg.__dict__, "train": train_cfg.__dict__,
    }, indent=2))

    def save(path: Path, it: int, best: bool) -> None:
        payload = {
            "policy": policy.state_dict(), "iter": it,
            "obs_dim": env.obs_dim, "act_dim": env.act_dim,
            "shape": "single", "task": "single_walk", "hidden": args.hidden,
            "norm": norm.state_dict(), "modules": 1,
        }
        if not best:
            payload["optim"] = optim.state_dict()
        torch.save(payload, path)

    fields = ["iter", "steps", "return", "success", "goal_err_mm", "ep_len",
              "zmax_mm", "val_success", "val_err_mm", "val_steps", "val_zmax_mm",
              "val_gate", "val_contact_ticks", "val_segments",
              "policy_loss", "value_loss", "kl", "wall_s"]
    metrics_path = out / "metrics.csv"
    new_file = not metrics_path.exists()
    f = metrics_path.open("a", newline="")
    writer = csv.DictWriter(f, fieldnames=fields)
    if new_file:
        writer.writeheader()
        f.flush()

    obs_raw = env.reset(seed=args.seed)
    norm.update(obs_raw)
    obs = norm(obs_raw)
    rets, hits, errs, lens, zmaxs = [], [], [], [], []
    best_key = None
    t0 = time.time()
    total_steps = 0
    ep_ret = 0.0

    for it in range(start_iter, args.iters + 1):
        buf = {k: [] for k in ("obs", "actions", "logp", "values", "rewards", "dones")}
        while len(buf["obs"]) < train_cfg.rollout_steps:
            with torch.no_grad():
                action, logp, value = policy.act(torch.as_tensor(obs))
            act_np = action.numpy().astype(np.float64)
            next_raw, reward, done, info = env.step(act_np)
            buf["obs"].append(obs)
            buf["actions"].append(act_np)
            buf["logp"].append(logp.numpy())
            buf["values"].append(value.numpy())
            buf["rewards"].append(reward)
            buf["dones"].append(float(done))
            total_steps += 1
            ep_ret += float(np.mean(reward))
            obs_raw = next_raw
            norm.update(obs_raw)
            obs = norm(obs_raw)
            if done:
                rets.append(ep_ret)
                ep_ret = 0.0
                hits.append(float(info["success"]))
                errs.append(info["goal_error_mm"])
                lens.append(env.steps)
                zmaxs.append(info["zmax_mm"])
                obs_raw = env.reset()
                norm.update(obs_raw)
                obs = norm(obs_raw)
        with torch.no_grad():
            _, _, last_value = policy.act(torch.as_tensor(obs), deterministic=True)
        rollout = Rollout(
            obs=np.stack(buf["obs"]), actions=np.stack(buf["actions"]),
            logp=np.stack(buf["logp"]), values=np.stack(buf["values"]),
            rewards=np.stack(buf["rewards"]).astype(np.float32),
            dones=np.asarray(buf["dones"], dtype=np.float32),
        )
        adv, returns = compute_gae(rollout, last_value.numpy(), train_cfg.gamma, train_cfg.lam)
        stats = ppo_update(policy, optim, rollout, adv, returns, train_cfg)

        val = None
        if it % args.eval_every == 0 or it == args.iters:
            val = evaluate(env, make_policy_fn(policy, norm), VAL_SEEDS)
            # A gated snapshot (stays on the floor, repeated arm contact on
            # every validation seed) always beats a snapshot that fails the
            # gate; inside each group pick reach, then error, then time.
            key = (val["gate"], val["success"], -val["goal_err_mm"], -val["steps"])
            if best_key is None or key > best_key:
                best_key = key
                save(out / "best_val.pt", it, best=True)

        row = {
            "iter": it, "steps": total_steps,
            "return": round(float(np.mean(rets[-20:])) if rets else float("nan"), 3),
            "success": round(float(np.mean(hits[-20:])) if hits else float("nan"), 3),
            "goal_err_mm": round(float(np.mean(errs[-20:])) if errs else float("nan"), 2),
            "ep_len": round(float(np.mean(lens[-20:])) if lens else float("nan"), 1),
            "zmax_mm": round(float(np.max(zmaxs[-20:])) if zmaxs else float("nan"), 3),
            "val_success": round(val["success"], 3) if val else "",
            "val_err_mm": round(val["goal_err_mm"], 2) if val else "",
            "val_steps": round(val["steps"], 1) if val else "",
            "val_zmax_mm": round(val["zmax_mm"], 3) if val else "",
            "val_gate": (f"{val['gate_n']}/{val['n']}" if val else ""),
            "val_contact_ticks": round(val["contact_ticks"], 1) if val else "",
            "val_segments": round(val["contact_segments"], 1) if val else "",
            "policy_loss": round(stats["policy_loss"], 5),
            "value_loss": round(stats["value_loss"], 5),
            "kl": round(stats["kl"], 5),
            "wall_s": round(time.time() - t0, 1),
        }
        writer.writerow(row)
        f.flush()
        if it % args.save_every == 0 or it == args.iters:
            save(out / "last.pt", it, best=False)
        if not args.quiet and (it == 1 or it % 10 == 0 or val):
            vtxt = (f" | VAL {val['success_n']}/{val['n']} err {val['goal_err_mm']:5.1f}mm"
                    f" zmax {val['zmax_mm']:.3f}mm gate {val['gate_n']}/{val['n']}"
                    f" touch {val['contact_ticks']:.0f}" if val else "")
            print(f"it {it:4d} | step {total_steps:8d} | train hit {row['success']:.2f} "
                  f"err {row['goal_err_mm']:5.1f}mm | kl {stats['kl']:.3f} "
                  f"| {row['wall_s']:5.0f}s{vtxt}", flush=True)

    train_fn = make_policy_fn(policy, norm)
    scripted = RowGait(cfg)
    val_script = evaluate(env, scripted, VAL_SEEDS)
    val_trained = evaluate(env, train_fn, VAL_SEEDS)
    summary = {
        "scripted_val": val_script,
        "last_val": val_trained,
        "best_val": evaluate(env, make_policy_fn(policy, norm), VAL_SEEDS),
    }
    if (out / "best_val.pt").exists():
        ck = torch.load(out / "best_val.pt", map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"])
        if "norm" in ck:
            norm.load_state_dict(ck["norm"])
        summary["best_val"] = evaluate(env, make_policy_fn(policy, norm), VAL_SEEDS)
        summary["best_val"]["iter"] = ck.get("iter")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    export_single_scene(env, make_policy_fn(policy, norm), out / "scene.json", seed=7)
    print("scripted VAL:", val_script)
    print("trained  VAL:", summary["best_val"])
    g = summary["best_val"]
    print(f"gate: {'PASS' if g['gate'] else 'FAIL'} ({g['gate_n']}/{g['n']} val seeds) "
          f"| touch {g['contact_ticks']:.1f} ticks, {g['contact_segments']:.1f} phases, "
          f"frac {g['contact_frac']:.2f}, zmax {g['zmax_mm']:.3f} mm")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
