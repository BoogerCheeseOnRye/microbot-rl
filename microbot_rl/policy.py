"""Shared per-module policy: one MLP, evaluated for every module in the swarm."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

LOG2PI = math.log(2.0 * math.pi)


class ModulePolicy(nn.Module):
    """obs (n_modules, obs_dim) -> squashed actions (n_modules, act_dim)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.mean = nn.Linear(hidden, act_dim)
        self.value = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))

        for layer in (self.body[0], self.body[2], self.mean, self.value):
            nn.init.orthogonal_(layer.weight, math.sqrt(2.0))
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.mean.weight, 0.01)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        mean = self.mean(h)
        log_std = self.log_std.clamp(-4.0, 1.0).expand_as(mean)
        return mean, self.value(h).squeeze(-1)

    @staticmethod
    def _log_prob(mean, log_std, u):
        var = (2.0 * log_std).exp()
        return -0.5 * (((u - mean) ** 2) / var + 2.0 * log_std + LOG2PI).sum(-1)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        mean, value = self.forward(obs)
        log_std = self.log_std.clamp(-4.0, 1.0).expand_as(mean)
        if deterministic:
            u = mean
        else:
            u = mean + log_std.exp() * torch.randn_like(mean)
        action = torch.tanh(u)
        # change of variables for the tanh squash
        log_prob = self._log_prob(mean, log_std, u) - torch.log(
            1.0 - action.pow(2) + 1e-6
        ).sum(-1)
        return action, log_prob, value

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        """Log-prob of already-squashed actions, for the PPO ratio."""
        mean, value = self.forward(obs)
        log_std = self.log_std.clamp(-4.0, 1.0).expand_as(mean)
        u = torch.atanh(action.clamp(-0.999999, 0.999999))
        log_prob = self._log_prob(mean, log_std, u) - torch.log(
            1.0 - action.pow(2) + 1e-6
        ).sum(-1)
        return log_prob, value
