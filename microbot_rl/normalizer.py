"""Running observation normaliser.

Swarm observations mix scales badly: a module's own position error is ~0.2 in
pitch units while the relative offsets to five neighbours reach ~7.  Feeding
that straight into a tanh network saturates the first layer and the controller
never learns the (linear) "steer toward your slot" part.  Normalising per
feature keeps every input in the responsive range of the activations.
"""

from __future__ import annotations

import numpy as np


class ObsNormalizer:
    def __init__(self, dim: int, clip: float = 5.0, eps: float = 1e-6):
        self.dim = dim
        self.clip = clip
        self.eps = eps
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        """Welford-style update from a batch of observations (n, dim)."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        bn = x.shape[0]
        bmean = x.mean(axis=0)
        bvar = x.var(axis=0)
        delta = bmean - self.mean
        total = self.count + bn
        self.mean = self.mean + delta * bn / total
        m2 = self.var * self.count + bvar * bn + delta**2 * self.count * bn / total
        self.var = m2 / total
        self.count = total

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + self.eps)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state.get("count", 1.0))
