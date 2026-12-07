"""Target shapes for self-assembly, written as ASCII lattice maps.

Each '#' is one module in the finished structure.  Row 0 is the bottom row.
Adjacent cells (orthogonal neighbours at one lattice pitch) are the pairs that
are allowed to dock -- the docking faces are addressed, so a module only latches
onto the neighbour its slot calls for.

Single-layer shapes use the flat ``SHAPES`` map.  Shapes that need vertical
assembly (modules stacking) are written as *layers*, bottom layer first, and live
in ``LAYERED``: a module in layer 1 has to climb up a neighbour's face and dock
onto the top cell, which is what the ``tower``/``stack`` tasks train.
"""

from __future__ import annotations

import numpy as np

SHAPES: dict[str, list[str]] = {
    # name: rows, bottom row first
    "pair": ["##"],
    "line4": ["####"],
    "block6": ["###", "###"],
    "tee5": ["###", ".#."],
    "stair6": ["#..", "##.", "###"],
    "wall7": ["####", "###."],
}

# name: layers, bottom layer first; every layer is rows-bottom-first ASCII
LAYERED: dict[str, list[list[str]]] = {
    "stack4": [["##"], ["##"]],          # 2 + 2: the smallest vertical build
    "tower6": [["###"], ["###"]],        # 3 + 3: a wall stood on end
    "pyramid6": [["###"], ["#.#"]],      # 3 on the floor, 2 balanced on top
    "cube8": [["##", "##"], ["##", "##"]],  # 2x2x2 block
}

ALL_SHAPES = sorted({*SHAPES, *LAYERED})


class Lattice:
    """A target structure: slot centres (x, y, level), slot yaws, dock pairs."""

    def __init__(self, shape: str = "block6", pitch: float = 0.030, z_step: float | None = None):
        # vertical spacing is the module's thickness, not the planar pitch: a shard
        # stacks directly on the one below it.  (Named z_step, not height: the shape
        # parser below uses `height` for the row count.)
        if shape not in SHAPES and shape not in LAYERED:
            raise ValueError(f"unknown shape {shape!r}; choose from {ALL_SHAPES}")

        cells: list[tuple[int, int, int]] = []   # (col, row, level)
        if shape in LAYERED:
            layers = LAYERED[shape]
            for lvl, rows in enumerate(layers):
                height = len(rows)
                for r, row in enumerate(rows):
                    for c, ch in enumerate(row):
                        if ch == "#":
                            cells.append((c, height - 1 - r, lvl))
        else:
            rows = SHAPES[shape]
            height = len(rows)
            for r, row in enumerate(rows):
                for c, ch in enumerate(row):
                    if ch == "#":
                        # flip so the map reads like the picture on screen
                        cells.append((c, height - 1 - r, 0))

        z_step = pitch if z_step is None else z_step
        self.shape = shape
        self.pitch = pitch
        self.z_step = z_step
        self.cells = cells
        self.n = len(cells)
        self.levels = max(c[2] for c in cells) + 1

        # centre each layer's footprint on the origin
        xs = np.array([c for c, _, _ in cells], dtype=np.float64)
        ys = np.array([r for _, r, _ in cells], dtype=np.float64)
        zs = np.array([l for _, _, l in cells], dtype=np.float64)
        cx, cy = xs.mean(), ys.mean()
        self.sites = np.stack(
            [(xs - cx) * pitch, (ys - cy) * pitch, zs * z_step], axis=1
        )

        # docking pairs: same level + one pitch apart (face dock), or the cell
        # directly above/below (a module climbing onto a finished layer)
        self.adjacent: list[tuple[int, int]] = []
        self.offsets: dict[tuple[int, int], np.ndarray] = {}
        for i in range(self.n):
            for j in range(i + 1, self.n):
                d = self.sites[j] - self.sites[i]
                flat = np.hypot(d[0], d[1])
                if abs(d[2]) < 1e-9 and abs(flat - pitch) < 1e-9:
                    self.adjacent.append((i, j))
                    self.offsets[(i, j)] = d
                elif abs(flat) < 1e-9 and abs(abs(d[2]) - z_step) < 1e-9:
                    self.adjacent.append((i, j))
                    self.offsets[(i, j)] = d

        if not self.adjacent:
            raise ValueError(f"shape {shape!r} has no dockable neighbours")

    @property
    def vertical(self) -> bool:
        return self.levels > 1

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"Lattice({self.shape!r}, n={self.n}, levels={self.levels}, pairs={len(self.adjacent)})"
