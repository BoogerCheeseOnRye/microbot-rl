"""Headless rendering: top-down plan view of the swarm, frames -> gif/mp4.

No GPU or GL context needed, so the same code renders on a laptop, on a CI box
and on a 2-core cloud VM.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

from .env import MicroAssemblyEnv

BG = "#0a0c10"
GRID = "#161b24"
MODULE = "#1d2430"
MODULE_HI = "#2b3d55"
EDGE = "#4e5b72"
EDGE_HI = "#8fb8ff"
GRIP = "#38e1ff"
WELD = "#7cf2a8"
SITE = "#2b3547"
TEXT = "#8f9db3"


# The microbot: a central ball, then on each side a rounded bulb seated in the
# ball carrying a tapered octagonal prism with a rounded nose (proportions match
# the mesh in web/stage.js, all as fractions of the 30 mm module so the plan
# view and the 3D view agree).
BALL_R = 0.210          # ball radius (the widest part of the bot)
BULB_R = 0.150          # rounded arm base seated in the ball socket
BULB_X = 0.215          # ...its centre
PRISM_S0 = 0.270        # prism root, at the face of the bulb
PRISM_S1 = 0.455        # prism tip, where the rounded nose starts
PRISM_W0 = 0.160        # prism half-width at the root (corner)
PRISM_W1 = 0.062        # ...and at the tip (corner)
NOSE_R = 0.062          # rounded nose radius


def _circle(radius: float, n: int = 28) -> np.ndarray:
    ang = np.arange(n) * (2.0 * np.pi / n)
    return np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1)


def _prism_quad(centre: np.ndarray, yaw: float, side: float, size: float) -> np.ndarray:
    """Plan silhouette of one tapered octagonal prism, in body frame then rotated."""
    s0, s1 = side * PRISM_S0 * size, side * PRISM_S1 * size
    w0, w1 = PRISM_W0 * size, PRISM_W1 * size
    pts = np.array([[s0, -w0], [s1, -w1], [s1, w1], [s0, w0]])
    c, s = np.cos(yaw), np.sin(yaw)
    return pts @ np.array([[c, s], [-s, c]]) + centre


def _axes(ax, lim: float) -> None:
    ax.set_facecolor(BG)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_frame(ax, env: MicroAssemblyEnv, lim: float = 0.16) -> None:
    ax.clear()
    _axes(ax, lim)
    half = env.cfg.module_size / 2.0

    for site in env.targets:
        # a slot is the register a microbot's core should occupy
        ax.add_patch(
            Polygon(
                _circle(half * 0.88) + site[:2],
                closed=True,
                fill=False,
                ec=SITE,
                lw=1.2,
                ls=(0, (3, 3)),
                zorder=1,
            )
        )

    pose = env.poses()
    for i, j in env.welded:
        ax.plot(
            [pose[i, 0], pose[j, 0]],
            [pose[i, 1], pose[j, 1]],
            color=WELD,
            lw=3.0,
            alpha=0.35,
            solid_capstyle="round",
            zorder=2,
        )

    latched_modules = {m for pair in env.welded for m in pair}
    size = env.cfg.module_size
    for i in range(env.n):
        gripping = i in latched_modules
        high = float(env.z[i]) > 0.5 * env.cfg.pitch
        centre = pose[i, :2]
        edge = GRIP if gripping else (EDGE_HI if high else EDGE)
        # on each side: octagonal taper, rounded nose, then the bulb it sits on
        a = pose[i, 2]
        c, s = np.cos(a), np.sin(a)
        for side in (-1.0, 1.0):
            ax.add_patch(
                Polygon(
                    _prism_quad(centre, a, side, size),
                    closed=True,
                    facecolor=MODULE_HI if high else MODULE,
                    edgecolor=edge,
                    lw=1.1,
                    alpha=0.85 if high else 1.0,
                    zorder=2,
                )
            )
            for dist, rad in ((BULB_X, BULB_R), (PRISM_S1, NOSE_R)):
                ax.add_patch(
                    Circle(
                        (centre[0] + side * dist * size * c, centre[1] + side * dist * size * s),
                        rad * size,
                        facecolor=MODULE_HI if high else MODULE,
                        edgecolor=edge,
                        lw=1.0,
                        alpha=0.85 if high else 1.0,
                        zorder=2.2,
                    )
                )
        # the ball in the middle, drawn over the arm roots
        ax.add_patch(
            Circle(
                centre,
                BALL_R * size,
                facecolor=MODULE_HI if high else MODULE,
                edgecolor=edge,
                lw=2.0 if gripping else 1.3,
                alpha=0.88 if high else 1.0,
                zorder=3,
            )
        )
        # latch seam: a short tick on the bulb where the taper starts
        for side in (-1.0, 1.0):
            px = centre[0] + side * (PRISM_S0 - 0.028) * size * c
            py = centre[1] + side * (PRISM_S0 - 0.028) * size * s
            w = 0.149 * size
            ax.plot(
                [px + w * -s, px + w * s],
                [py + w * c, py - w * c],
                color=GRIP if gripping else EDGE,
                lw=1.0,
                alpha=0.85 if gripping else 0.35,
                zorder=4,
            )

    frac = env.dock_fraction()
    ax.text(
        -lim * 0.95,
        lim * 0.92,
        f"DOCKED  {len(env.welded)}/{env.max_pairs}",
        color=WELD if frac >= 0.99 else TEXT,
        fontsize=9,
        family="monospace",
        va="top",
    )
    lifted = int(np.sum(env.z > 0.5 * env.cfg.pitch))
    ax.text(
        -lim * 0.95,
        -lim * 0.95,
        f"t={env.steps:03d}  rms={env.rms_error_mm():5.1f}mm"
        + (f"  lift={lifted}" if env.three_d else ""),
        color=TEXT,
        fontsize=9,
        family="monospace",
        va="bottom",
    )


def rollout_frames(
    env: MicroAssemblyEnv,
    policy_fn,
    steps: int | None = None,
    every: int = 1,
    lim: float = 0.16,
    seed: int | None = None,
) -> list[np.ndarray]:
    """Run one deterministic episode and collect RGB frames.

    One frame per control tick, and the control rate is 120 Hz, so the frames are
    a 120 fps sequence with no interpolation.
    """
    obs = env.reset(seed=seed)
    steps = steps or env.cfg.max_steps
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=110)
    fig.patch.set_facecolor(BG)
    frames: list[np.ndarray] = []

    for t in range(steps):
        action = policy_fn(obs, t)
        obs, _, done, _ = env.step(action)
        if t % every == 0 or t == steps - 1:
            draw_frame(ax, env, lim)
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            frames.append(buf.copy())
        if done:
            break

    plt.close(fig)
    return frames


def save_video(frames: list[np.ndarray], path: str | Path, fps: int = 25) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gif":
        imageio.mimsave(path, frames, fps=fps, loop=0)
    else:
        writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1)
        for f in frames:
            writer.append_data(f)
        writer.close()
    return path


def export_scene(
    env: MicroAssemblyEnv,
    policy_fn,
    path: str | Path,
    every: int = 1,
    fps: int | None = None,
    seed: int | None = None,
) -> Path:
    """Record one rollout as JSON for the browser 3D viewer.

    Written in metres, sim frame (x, y, yaw); the viewer maps it to three.js.
    One frame per 120 Hz control tick, played back at ``cfg.render_fps``.  Pass
    the same ``seed`` as ``render_episode`` to view the identical episode.
    """
    fps = env.cfg.render_fps if fps is None else fps
    obs = env.reset(seed=seed)
    frames: list[dict] = []
    for t in range(env.cfg.max_steps):
        action = policy_fn(obs, t)
        obs, _, done, _ = env.step(action)
        if t % every == 0 or done:
            frames.append(
                {
                    "m": [[round(float(v), 5) for v in p] for p in env.poses()],
                    "z": [round(float(v), 5) for v in env.z],
                    "w": sorted([int(i), int(j)] for i, j in env.welded),
                }
            )
        if done:
            break

    payload = {
        "module_size": env.cfg.module_size,
        "module_height": env.cfg.module_height,
        "pitch": env.cfg.pitch,
        "fps": fps,
        "targets": [[round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5), 0.0]
                    for p in env.targets],
        "pairs": [[int(p[0]), int(p[1])] for p in env.pairs],
        "frames": frames,
        "docked": len(env.welded),
        "total_pairs": int(env.max_pairs),
        "rms_mm": round(env.rms_error_mm(), 2),
        "formed": bool(env.formed()),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
    return path


def save_anim(frames: list[np.ndarray], path: str | Path, fps: float, max_width: int = 480) -> Path:
    """Animated WebP (or GIF) at display size.

    A full-resolution gif of a 120 fps rollout is ~1.2 MB and has to be decoded on
    every page load; at 480 px and ~40 fps the same clip is a few hundred kB and
    still animates without any JS, so it cannot be blocked by autoplay policy.
    """
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ims = []
    for f in frames:
        im = Image.fromarray(f)
        if max_width and im.width > max_width:
            im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
        ims.append(im)
    duration = max(20, round(1000 / fps))
    if path.suffix == ".webp":
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=duration, loop=0,
                    quality=80, method=4)
    else:
        ims = [im.convert("P", palette=Image.ADAPTIVE) for im in ims]
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=duration, loop=0,
                    optimize=True, disposal=2)
    return path


def render_episode(
    env: MicroAssemblyEnv,
    policy_fn,
    gif: str | Path,
    mp4: str | Path | None = None,
    seed: int | None = None,
) -> dict:
    frames = rollout_frames(env, policy_fn, seed=seed)
    # the gif timeline is capped by the format (10 ms delay quantisation), so decimate
    # rather than speed the clip up: the mp4 carries the full 120 fps
    stride = max(1, int(round(env.cfg.render_fps / env.cfg.gif_fps)))
    save_video(frames[::stride], gif, fps=env.cfg.render_fps / stride)
    # light inline clip for the html report
    webp = None
    try:
        inline_stride = max(stride, 3)
        webp = save_anim(frames[::inline_stride], Path(gif).with_suffix(".webp"),
                         fps=env.cfg.render_fps / inline_stride)
    except Exception:  # Pillow without webp -> the gif stays
        webp = None
    if mp4:
        try:
            save_video(frames, mp4, fps=env.cfg.render_fps)
        except Exception:  # ffmpeg missing -> gif is enough
            mp4 = None
    return {
        "gif": str(gif),
        "webp": str(webp) if webp else None,
        "mp4": str(mp4) if mp4 else None,
        "dock_frac": env.dock_fraction(),
        "rms_mm": env.rms_error_mm(),
        "formed": env.formed(),
        "frames": len(frames),
    }
