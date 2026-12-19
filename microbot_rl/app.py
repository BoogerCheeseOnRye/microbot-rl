"""Build the interactive app: one page, task buttons, the swarm flying live in 3D.

The page is static (see ``web/``): it loads ``tasks.json``, and clicking a task
fetches that rollout's ``scenes/<id>.json`` and plays it in the three.js stage.
Nothing is pre-rendered as video, so a button click shows the plant doing the
task immediately instead of downloading a clip.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.app
    PYTHONPATH=. .venv/bin/python -m microbot_rl.app --only walk,stack
    PYTHONPATH=. .venv/bin/python -m microbot_rl.app --skip-scenes   # just re-copy the page
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .deps import ensure_three
from .env import make_env
from .render import export_scene
from .scripted import Sequencer

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
ASSETS = ("index.html", "app.css", "app.js", "stage.js", "three.module.min.js")

TASKS = [
    dict(
        id="walk", label="Walk", sub="4 modules · scripted gait",
        note="Lift, drift, settle: the welded line walks its centroid to the goal, one ball pitch per step.",
        env="walk", steps=900, seed=3,
    ),
    dict(
        id="stack", label="Stack", sub="4 modules · scripted assembler",
        note="Two layers: each ball thrusts up over the neighbouring ball, lowers onto the ball below it and the magnets latch.",
        shape="stack4", steps=1200, seed=7,
    ),
    dict(
        id="assemble", label="Assemble", sub="6 modules · PPO policy",
        note="Trained PPO policy: each module flies itself to its slot, aligns with the keyed funnel and latches ball-to-ball into the 2x3 block.",
        shape="block6", steps=1200, seed=7, ckpt="checkpoints/block6_25mm.pt",
    ),
]


def _checkpoint_path(rel: str) -> Path | None:
    """Resolve a checkpoint, stitching ``<name>.part-*`` blobs if it is stored in parts."""
    path = ROOT / rel
    if path.exists():
        return path
    parts = sorted(path.parent.glob(path.name + ".part-*"))
    if not parts:
        return None
    tmp = Path(tempfile.mkdtemp()) / path.name
    tmp.write_bytes(b"".join(p.read_bytes() for p in parts))
    return tmp


def _env_and_policy(task: dict):
    if task.get("env") == "walk":
        from .gait import env_and_gait

        env, pol = env_and_gait(task["steps"])
        return env, pol, False
    # the learned policy is used only if it loads on this plant AND forms the
    # shape on both probe seeds.  Missing file, missing torch or a shape mismatch
    # also fall back to the scripted assembler, so the demo never shows a broken
    # rollout.
    ckpt = _checkpoint_path(task["ckpt"]) if task.get("ckpt") else None
    env = make_env(task["shape"], seed=0, max_steps=task["steps"])
    if ckpt is not None:
        try:
            import torch

            from .evaluate import load_policy

            net, norm, _ = load_policy(str(ckpt))
            with torch.no_grad():
                test = net.act(torch.as_tensor(norm(env.obs())), deterministic=True)[0]
            if tuple(test.shape) != (env.n, env.act_dim):
                raise ValueError(f"checkpoint action shape {tuple(test.shape)} != {(env.n, env.act_dim)}")

            def policy(obs, _t: int = 0):
                with torch.no_grad():
                    act, _, _ = net.act(torch.as_tensor(norm(obs)), deterministic=True)
                return act.numpy().astype(np.float64)

            # quality gate: the learned policy must form the shape on two probe
            # seeds before it replaces the scripted assembler in the demo
            ok = True
            for probe in (task["seed"], 0):
                obs = env.reset(seed=probe)
                for _ in range(task["steps"]):
                    obs, _, done, _ = env.step(policy(obs))
                    if done:
                        break
                ok = ok and env.formed()
            if not ok:
                print(f"  checkpoint {task['ckpt']} not formed on probe seeds -> scripted assembler")
                env = make_env(task["shape"], seed=0, max_steps=task["steps"])
                return env, Sequencer(env), True
            env = make_env(task["shape"], seed=0, max_steps=task["steps"])
            return env, policy, False
        except Exception as exc:  # missing torch, old checkpoint, shape mismatch
            print(f"  checkpoint fallback ({type(exc).__name__}: {exc})")
    return env, Sequencer(env), True


def build_scene(task: dict, path: Path) -> dict:
    """Roll the task out once and write its 3D scene. Returns the headline numbers."""
    env, policy, fallback = _env_and_policy(task)
    export_scene(env, policy, path, seed=task["seed"])
    data = json.loads(path.read_text())
    return {
        "bots": len(data["frames"][0]["m"]),
        "seconds": round(len(data["frames"]) / data["fps"], 2),
        "docked": data["docked"],
        "pairs": data["total_pairs"],
        "rms_mm": data["rms_mm"],
        "formed": data["formed"],
        "fallback": fallback,
    }


def build_app(runs_dir: str | Path = "runs", only: list[str] | None = None,
              scenes: bool = True) -> Path:
    runs = Path(runs_dir)
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "scenes").mkdir(exist_ok=True)

    ensure_three()

    for asset in ASSETS:
        src = WEB / asset
        if src.exists():
            shutil.copyfile(src, runs / asset)
        else:
            raise SystemExit(f"missing web asset: {src}")

    manifest = []
    for task in TASKS:
        if only and task["id"] not in only:
            continue
        entry = {k: task[k] for k in ("id", "label", "sub", "note") if k in task}
        entry["scene"] = f"scenes/{task['id']}.json"
        target = runs / entry["scene"]
        if scenes or not target.exists():
            stats = build_scene(task, target)
            print(f"{task['id']:9s} {stats['bots']} modules  {stats['seconds']:5.2f}s  "
                  f"docked {stats['docked']}/{stats['pairs']}  rms {stats['rms_mm']:.1f} mm  "
                  f"formed {stats['formed']}")
        else:
            data = json.loads(target.read_text())
            stats = {
                "bots": len(data["frames"][0]["m"]),
                "seconds": round(len(data["frames"]) / data["fps"], 2),
                "docked": data["docked"], "pairs": data["total_pairs"],
                "rms_mm": data["rms_mm"], "formed": data["formed"],
                "fallback": None,
            }
        if task.get("ckpt"):
            entry["policy"] = "scripted" if stats.get("fallback") else "ppo"
        if task.get("ckpt") and stats.get("fallback"):
            entry["sub"] = f"{task['shape']} · scripted assembler"
            entry["note"] = ("The learned checkpoint did not pass the quality gate on this "
                             "build, so this rollout uses the scripted assembler on the 25 mm "
                             "baseline. Every motion is thrust and contact; the keyed funnel and "
                             "EPM latch only freeze the seated pose the physics reached.")
        stats.pop("fallback", None)
        entry.update(stats)
        manifest.append(entry)

    (runs / "tasks.json").write_text(json.dumps(manifest, indent=2))
    print(f"-> {runs / 'index.html'}  ({len(manifest)} tasks)")
    return runs / "index.html"


def main() -> None:
    p = argparse.ArgumentParser(description="Build the interactive microbot app")
    p.add_argument("--runs", default="runs")
    p.add_argument("--only", default=None, help="comma separated task ids")
    p.add_argument("--skip-scenes", action="store_true", help="reuse existing scene files")
    args = p.parse_args()
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    build_app(args.runs, only=only, scenes=not args.skip_scenes)


if __name__ == "__main__":
    main()
