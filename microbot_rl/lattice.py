"""Target shapes for self-assembly, written as ASCII lattice maps.

Each '#' is one module in the finished structure.  Row 0 is the bottom row.
Adjacent cells (orthogonal neighbours at one lattice pitch) are the pairs that
are allowed to dock -- the central balls touch at one ball diameter (25 mm on
the build baseline), so the lattice pitch is one ball diameter in x, y and z
and any set of voxels can be built.

Single-layer shapes use the flat ``SHAPES`` map.  Shapes that need vertical
assembly (modules stacking) are written as *layers*, bottom layer first, and live
in ``LAYERED``: a module in layer 1 has to climb up a neighbour's ball and dock
onto the ball below it, which is what the ``tower``/``stack`` tasks train.

Any shape, not just the presets: pass a list of ASCII rows (one layer) or a list
of layers directly as ``shape``, or call ``register_shape(name, layers)`` first
and then use the name.  A shape is any face-connected set of voxels on the ball
lattice, so complex geometric lattices (walls, frames, shells, towers) are just
ASCII.

    from microbot_rl.lattice import Lattice, register_shape

    register_shape("wall3x2", [["###", "###"]])            # 6 balls, 2 layers?
    register_shape("L", [["#..", "#..", "###"]])           # flat L of 5 balls
    lat = Lattice([["###"], ["#.."]])                      # or inline layers
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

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


def register_shape(name: str, layers: Sequence[str] | Sequence[Sequence[str]]) -> str:
    """Add a custom shape to the registry.  Returns the name for chaining.

    ``layers`` is either one layer (list of ASCII rows, bottom row first) or a
    list of layers (each a list of ASCII rows, bottom layer first).
    """
    rows = normalise_layers(layers)
    SHAPES.pop(name, None)
    LAYERED[name] = rows
    if name not in ALL_SHAPES:
        ALL_SHAPES.append(name)
        ALL_SHAPES.sort()
    return name


def normalise_layers(layers) -> list[list[str]]:
    """Accept one layer or many; return a list of layers (each a list of rows)."""
    if isinstance(layers, (str, bytes)):
        raise ValueError("shape must be a list of rows, not a single string")
    items = list(layers)
    if not items:
        raise ValueError("empty shape")
    if all(isinstance(row, str) for row in items):
        return [items]
    out: list[list[str]] = []
    for layer in items:
        if not isinstance(layer, Iterable) or isinstance(layer, (str, bytes)):
            raise ValueError("a layer must be a list of ASCII rows")
        rows = list(layer)
        if not rows or not all(isinstance(r, str) for r in rows):
            raise ValueError("a layer must be a list of ASCII rows")
        out.append(rows)
    return out


def shape_cells(layers: list[list[str]]) -> list[tuple[int, int, int]]:
    """(col, row, level) voxels for a layered ASCII shape."""
    cells: list[tuple[int, int, int]] = []
    for lvl, rows in enumerate(layers):
        height = len(rows)
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                if ch == "#":
                    # flip so the map reads like the picture on screen
                    cells.append((c, height - 1 - r, lvl))
    if not cells:
        raise ValueError("shape has no modules")
    return cells


class Lattice:
    """A target structure: slot centres (x, y, level), slot yaws, dock pairs."""

    def __init__(self, shape: str | Sequence[str] | Sequence[Sequence[str]] = "block6",
                 pitch: float = 0.025, z_step: float | None = None):
        # vertical spacing is the ball diameter too: balls stack touching.
        # (Named z_step, not height: the shape parser below uses `height` for rows.)
        if isinstance(shape, str):
            if shape in SHAPES:
                layers = [SHAPES[shape]]
            elif shape in LAYERED:
                layers = LAYERED[shape]
            else:
                raise ValueError(f"unknown shape {shape!r}; choose from {ALL_SHAPES} "
                                 "or pass ASCII rows/layers")
            name = shape
        else:
            layers = normalise_layers(shape)
            name = "custom"

        cells = shape_cells(layers)
        z_step = pitch if z_step is None else z_step
        self.shape = name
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

        # docking pairs: same level + one pitch apart (ball dock), or the cell
        # directly above/below (ball on top of ball)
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
            raise ValueError(f"shape {name!r} has no dockable neighbours")

    @property
    def vertical(self) -> bool:
        return self.levels > 1

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"Lattice({self.shape!r}, n={self.n}, levels={self.levels}, pairs={len(self.adjacent)})"
