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
        note="Lift, drift, settle: the swarm walks to the goal and welds into a line.",
        env="walk", steps=900, seed=3,
    ),
    dict(
        id="stack", label="Stack", sub="4 modules · scripted assembler",
        note="Two layers: each module climbs onto the one below it and latches.",
        shape="stack4", steps=1000, seed=7,
    ),
    dict(
        id="assemble", label="Assemble", sub="6 modules · learned PPO",
        note="A PPO policy, not a script: it closes part of the block on its own, then stalls.",
        shape="block6", steps=400, seed=7, ckpt="runs/v2/block6b/best.pt",
    ),
]


def _env_and_policy(task: dict):
    if task.get("env") == "walk":
        from .gait import env_and_gait

        return env_and_gait(task["steps"])
    # the trained checkpoint lives in runs/, which is not committed: a fresh clone
    # or CI builds the scenes and falls back to the scripted assembler
    ckpt = ROOT / task["ckpt"] if task.get("ckpt") else None
    if ckpt is not None and not ckpt.exists():
        ckpt = None
    steps = task["steps"] if ckpt is not None or task["id"] != "assemble" else 1000
    env = make_env(task["shape"], seed=0, max_steps=steps)
    if ckpt is not None:
        import torch

        from .evaluate import load_policy

        net, norm, _ = load_policy(str(ckpt))

        def policy(obs, _t: int = 0):
            with torch.no_grad():
                act, _, _ = net.act(torch.as_tensor(norm(obs)), deterministic=True)
            return act.numpy().astype(np.float64)

        return env, policy
    return env, Sequencer(env)


def build_scene(task: dict, path: Path) -> dict:
    """Roll the task out once and write its 3D scene. Returns the headline numbers."""
    env, policy = _env_and_policy(task)
    export_scene(env, policy, path, seed=task["seed"])
    data = json.loads(path.read_text())
    return {
        "bots": len(data["frames"][0]["m"]),
        "seconds": round(len(data["frames"]) / data["fps"], 2),
        "docked": data["docked"],
        "pairs": data["total_pairs"],
        "rms_mm": data["rms_mm"],
        "formed": data["formed"],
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
        if task.get("ckpt") and not (ROOT / task["ckpt"]).exists():
            entry["sub"] = f"{task['shape']} · scripted (PPO checkpoint not in this checkout)"
            entry["note"] = ("Scripted fallback: the learned checkpoint lives in runs/ and is not "
                             "committed, so this button plays the scripted assembler.")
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
            }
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
