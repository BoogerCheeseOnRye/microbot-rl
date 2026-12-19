"""Build the static GitHub Pages copy of the app into ``docs/``.

GitHub Pages serves plain files from the repository, so the site has to be
self-contained: the page assets, the task manifest, the recorded scenes, and a
browser-reachable three.js.  three.js is not committed, so the Pages copy of
``stage.js`` imports the same pinned version from a CDN instead of the local
file that ``microbot_rl.deps`` fetches.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.app     # build runs/ first
    PYTHONPATH=. .venv/bin/python -m microbot_rl.pages   # then docs/
    PYTHONPATH=. .venv/bin/python -m microbot_rl.pages --out docs --runs runs
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"

THREE_VERSION = "0.160.0"
THREE_CDN = f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/build/three.module.min.js"
LOCAL_IMPORT = "await import('./three.module.min.js')"
ASSETS = ("index.html", "app.css", "app.js", "stage.js", "tasks.json")


def build_pages(runs_dir: str | Path = "runs", out_dir: str | Path = "docs") -> Path:
    runs = Path(runs_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scenes").mkdir(exist_ok=True)

    for name in ASSETS:
        src = runs / name if name == "tasks.json" else WEB / name
        if not src.exists():
            raise SystemExit(f"missing {src}; run the app build first")
        if name == "stage.js":
            text = src.read_text()
            if LOCAL_IMPORT not in text:
                raise SystemExit(f"{src}: expected {LOCAL_IMPORT!r} to rewrite for Pages")
            text = text.replace(LOCAL_IMPORT, f"await import('{THREE_CDN}')")
            (out / name).write_text(text)
        else:
            shutil.copyfile(src, out / name)

    scenes = sorted((runs / "scenes").glob("*.json"))
    if not scenes:
        raise SystemExit(f"no scenes in {runs / 'scenes'}; run the app build first")
    for scene in scenes:
        shutil.copyfile(scene, out / "scenes" / scene.name)

    # Keep Jekyll out of the way; the site is plain static files.
    (out / ".nojekyll").write_text("")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"-> {out / 'index.html'}  ({len(scenes)} scenes, {total / 1024:.0f} kB, three {THREE_VERSION} via CDN)")
    return out / "index.html"


def main() -> None:
    p = argparse.ArgumentParser(description="Build the GitHub Pages copy of the microbot app")
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="docs")
    args = p.parse_args()
    build_pages(args.runs, args.out)


if __name__ == "__main__":
    main()
