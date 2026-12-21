"""Build the interactive app: one page, one physical-arm walker, live 3D.

The old multi-module block6 training and Assemble demo are retired.  The page
has five tasks: Walk (PPO grounded row to a goal), Course (posts + steps),
Bridge (raised narrow bridge), Jump (25 mm gap hop) and Gauntlet (long course
with slalom, two bridges and two gap hops).  Nothing is pre-rendered as video.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.app
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .course import CourseTaskGait, export_course_scene, hold_policy, make_course_env
from .deps import ensure_three
from .single import RowGait, SingleWalkEnv, export_single_scene
from .tasks import (HOP_PLATFORM_H, TASK_BOXES, TASK_IDS, make_policy, make_task_env,
                    task_hold)

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
ASSETS = ("index.html", "app.css", "app.js", "stage.js", "three.module.min.js")

TASKS = [
    dict(
        id="walk", label="Walk", sub="1 module · physical arms",
        note=("One 25 mm module moves with two hinged arms on the floor. "
              "Every move comes from arm-floor contact; there is no thruster and no lift."),
        # PPO policy retrained on the corrected 86.6 mm arm plant with a capped
        # arm press (arms cannot lift the ball) and selected on validation seeds
        # 200-239 only if every seed passes the grounded-row stance gate.  The
        # live task uses it only when it also beats the scripted row on fresh
        # seeds 400-499; otherwise ckpt is None and the page shows the scripted
        # row.  The app probes also re-check the stance gate before using it.
        env="single", steps=720, seed=3, ckpt="checkpoints/single_walk_v3.pt",
    ),
    dict(
        id="course", label="Course", sub="1 module · posts + steps",
        note=("One 25 mm module rows around two posts, climbs two 3 mm steps "
              "and stops on the 6 mm goal platform. On flat ground the arms "
              "push on the floor; on the steps the arms press harder to climb. "
              "No thrusters."),
        env="course", steps=2400, seed=3, ckpt=None,
    ),
    dict(
        id="bridge", label="Bridge", sub="1 module · raised narrow bridge",
        note=("One 25 mm module steps onto a 6 mm raised bridge that is 36 mm wide "
              "and stops at the far end. The scripted row uses a stronger arm press "
              "to mount the bridge; every move is arm contact with the floor or the bridge."),
        env="bridge", steps=1800, seed=3, ckpt=None,
    ),
    dict(
        id="jump", label="Jump", sub="1 module · 25 mm gap hop",
        note=("One 25 mm module climbs to a 6 mm launch deck, centers itself, hops a "
              "25 mm gap and lands on the 6 mm landing deck. The long arms can brush "
              "the lower floor inside the gap during the push stroke. No thrusters."),
        env="jump", steps=3600, seed=3, ckpt=None,
    ),
    dict(
        id="gauntlet", label="Gauntlet", sub="1 module · long course",
        note=("The long course: three slalom posts, a step, two raised 110 mm wide "
              "bridges and two 30 mm gap hops on the way to the 6 mm goal deck (about "
              "0.8 m of path). Before each hop the module stops and centers itself on "
              "the launch point. Scripted row; the hop is a vault-leap with arm contact "
              "on the floor or decks. No thrusters."),
        env="gauntlet", steps=4800, seed=3, ckpt=None,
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


def _probe_ok(env: SingleWalkEnv, policy, steps: int, probe: int) -> tuple[bool, bool, str]:
    """Run one probe seed; return (reached, stance gate, detail text)."""
    c = env.cfg
    obs = env.reset(seed=probe)
    zmax = env.max_z
    for t in range(steps):
        obs, _, done, info = env.step(policy(obs, t))
        zmax = max(zmax, info["zmax_mm"])
        if done:
            break
    n = max(1, env.steps)
    ct, cs, frac = env.contact_ticks, env.contact_segments, env.contact_ticks / n
    stance = (zmax <= c.gate_zmax_mm and ct >= c.gate_contact_ticks
              and frac >= c.gate_contact_frac
              and (cs >= c.gate_segments or frac >= c.gate_contact_frac_alt))
    detail = (f"seed {probe}: reached={env.success()} zmax={zmax:.3f}mm "
              f"touch={ct} ({frac:.2f}) phases={cs}")
    return bool(env.success()), bool(stance), detail


def _env_and_policy(task: dict):
    if task.get("env") == "course":
        env = make_course_env(seed=task["seed"])
        env.cfg.max_steps = int(task["steps"])
        return env, CourseTaskGait(env.cfg), "scripted"
    if task.get("env") in TASK_IDS:
        env = make_task_env(task["env"], seed=task["seed"])
        env.cfg.max_steps = int(task["steps"])
        return env, make_policy(task["env"], env.cfg), "scripted"
    env = SingleWalkEnv(seed=task["seed"])
    env.cfg.max_steps = int(task["steps"])
    ckpt = _checkpoint_path(task["ckpt"]) if task.get("ckpt") else None
    if ckpt is not None:
        try:
            import numpy as np
            import torch

            from .evaluate import load_policy

            net, norm, _ = load_policy(str(ckpt))
            with torch.no_grad():
                test = net.act(torch.as_tensor(norm(env.obs())), deterministic=True)[0]
            if tuple(test.shape) != (1, env.act_dim):
                raise ValueError(f"checkpoint action shape {tuple(test.shape)} != {(1, env.act_dim)}")

            def policy(obs, _t: int = 0):
                with torch.no_grad():
                    act, _, _ = net.act(torch.as_tensor(norm(obs)), deterministic=True)
                return act.numpy().astype(np.float64)

            # quality gate: reach the goal AND stay on the floor with repeated
            # arm contact on both probe seeds (same stance gate as selection)
            ok = True
            for probe in (task["seed"], 0):
                reached, stance, detail = _probe_ok(env, policy, int(task["steps"]), probe)
                ok = ok and reached and stance
                print(f"  probe {detail}")
            if not ok:
                print(f"  checkpoint {task['ckpt']} failed reach/stance probe -> scripted physical row")
                return env, RowGait(env.cfg), "scripted"
            return env, policy, "ppo"
        except Exception as exc:
            print(f"  checkpoint fallback ({type(exc).__name__}: {exc})")
    return env, RowGait(env.cfg), "scripted"


def build_scene(task: dict, path: Path) -> dict:
    env, policy, policy_name = _env_and_policy(task)
    if task.get("env") == "course":
        data = export_course_scene(env, policy, path, seed=task["seed"])
    elif task.get("env") in TASK_IDS:
        boxes = [dict(name=b["name"], kind=b["kind"], pos=list(b["pos"]), size=list(b["size"]))
                 for b in TASK_BOXES[task["env"]]]
        data = export_single_scene(env, policy, path, seed=task["seed"], boxes=boxes,
                                   tail_ticks=120, hold_fn=task_hold(task["env"], env.cfg),
                                   target_z=HOP_PLATFORM_H)
    else:
        # a short settle tail shows the module resting with arms on the floor
        data = export_single_scene(env, policy, path, seed=task["seed"],
                                   tail_ticks=120, hold_fn=hold_policy(env.cfg))
    return {
        "bots": 1,
        "seconds": round(len(data["frames"]) / data["fps"], 2),
        "docked": 0,
        "pairs": 0,
        "rms_mm": data["rms_mm"],
        "formed": data["formed"],
        "zmax_mm": data["zmax_mm"],
        "arm_contact_frames": data["arm_contact_frames"],
        "fallback": bool(task.get("ckpt")) and policy_name != "ppo",
        "policy": policy_name,
    }


def build_app(runs_dir: str | Path = "runs", only: list[str] | None = None,
              scenes: bool = True) -> Path:
    runs = Path(runs_dir)
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "scenes").mkdir(exist_ok=True)
    ensure_three()

    for asset in ASSETS:
        src = WEB / asset
        if not src.exists():
            raise SystemExit(f"missing web asset: {src}")
        shutil.copyfile(src, runs / asset)

    manifest = []
    for task in TASKS:
        if only and task["id"] not in only:
            continue
        entry = {k: task[k] for k in ("id", "label", "sub", "note") if k in task}
        entry["scene"] = f"scenes/{task['id']}.json"
        target = runs / entry["scene"]
        if scenes or not target.exists():
            stats = build_scene(task, target)
            print(f"{task['id']:9s} 1 module  {stats['seconds']:5.2f}s  "
                  f"goal err {stats['rms_mm']:.1f} mm  zmax {stats['zmax_mm']:.3f} mm  "
                  f"arm contacts {stats['arm_contact_frames']}  reached {stats['formed']}")
        else:
            data = json.loads(target.read_text())
            stats = {
                "bots": 1, "seconds": round(len(data["frames"]) / data["fps"], 2),
                "docked": 0, "pairs": 0, "rms_mm": data["rms_mm"],
                "formed": data["formed"], "zmax_mm": data["zmax_mm"],
                "arm_contact_frames": data.get("arm_contact_frames", 0),
                "fallback": None,
                "policy": "ppo" if task.get("ckpt") else "scripted",
            }
        entry["policy"] = stats.get("policy", "scripted")
        if stats.get("fallback"):
            entry["sub"] = "1 module · scripted physical row"
            entry["note"] = (stats.get("note") or
                             "Scripted rowing gait on the physical one-module plant: "
                             "both arms push on the floor; gravity holds the ball down. "
                             "No thrusters and no lift.")
        stats.pop("fallback", None)
        stats.pop("note", None)
        stats.pop("policy", None)
        entry.update(stats)
        manifest.append(entry)

    (runs / "tasks.json").write_text(json.dumps(manifest, indent=2))
    print(f"-> {runs / 'index.html'}  ({len(manifest)} task)")
    return runs / "index.html"


def main() -> None:
    p = argparse.ArgumentParser(description="Build the interactive single-module app")
    p.add_argument("--runs", default="runs")
    p.add_argument("--only", default=None, help="comma separated task ids")
    p.add_argument("--skip-scenes", action="store_true", help="reuse existing scene files")
    args = p.parse_args()
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    build_app(args.runs, only=only, scenes=not args.skip_scenes)


if __name__ == "__main__":
    main()
