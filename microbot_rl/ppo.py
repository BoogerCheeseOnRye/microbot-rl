"""PPO for the swarm policy (clipped surrogate, GAE, early exit on KL)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .config import TrainConfig
from .policy import ModulePolicy

ENTROPY_CONST = 0.5 * math.log(2.0 * math.pi * math.e)


@dataclass
class Rollout:
    obs: np.ndarray        # (T, n, obs_dim)
    actions: np.ndarray    # (T, n, act_dim)
    logp: np.ndarray       # (T, n)
    values: np.ndarray     # (T, n)
    rewards: np.ndarray    # (T, n) per-module rewards
    dones: np.ndarray      # (T,)


def compute_gae(
    rollout: Rollout,
    last_values: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE over time, per module. Rewards are shared across the swarm."""
    T, n = rollout.values.shape
    adv = np.zeros((T, n), dtype=np.float32)
    last = np.zeros(n, dtype=np.float32)
    next_values = np.vstack([rollout.values[1:], last_values[None, :]])
    for t in reversed(range(T)):
        nonterminal = 1.0 - float(rollout.dones[t])
        delta = rollout.rewards[t] + gamma * next_values[t] * nonterminal - rollout.values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    returns = adv + rollout.values
    return adv, returns


def flatten(rollout: Rollout, adv: np.ndarray, returns: np.ndarray):
    T, n, D = rollout.obs.shape
    obs = torch.as_tensor(rollout.obs.reshape(T * n, D))
    act = torch.as_tensor(rollout.actions.reshape(T * n, -1))
    logp = torch.as_tensor(rollout.logp.reshape(T * n))
    values = torch.as_tensor(rollout.values.reshape(T * n))
    adv_flat = adv.reshape(T * n)
    adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)
    return (
        obs,
        act,
        logp,
        torch.as_tensor(adv_flat.astype(np.float32)),
        torch.as_tensor(returns.reshape(T * n)),
        values,
    )


def ppo_update(
    policy: ModulePolicy,
    optim: torch.optim.Optimizer,
    rollout: Rollout,
    adv: np.ndarray,
    returns: np.ndarray,
    cfg: TrainConfig,
) -> dict:
    obs, act, old_logp, adv_t, ret, old_values = flatten(rollout, adv, returns)
    # Value targets are in reward units and can be ~-15 here. Squared error on
    # those swamps the policy gradient inside the global norm clip, so the value
    # loss is normalised by the return variance -- policy gradient stays O(1).
    ret_var = float(ret.var()) + 1e-8
    total = obs.shape[0]
    batch = max(64, total // cfg.minibatches)
    order = np.arange(total)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clipfrac": 0.0}
    updates = 0

    for _ in range(cfg.epochs):
        np.random.shuffle(order)
        for start in range(0, total, batch):
            mb = torch.as_tensor(order[start : start + batch])
            logp, value = policy.evaluate(obs[mb], act[mb])
            ratio = (logp - old_logp[mb]).exp()

            surr1 = ratio * adv_t[mb]
            surr2 = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv_t[mb]
            policy_loss = -torch.min(surr1, surr2).mean()

            v_old = old_values[mb]
            v_clipped = v_old + (value - v_old).clamp(-cfg.clip, cfg.clip)
            v_loss = 0.5 * torch.max(
                (value - ret[mb]).pow(2), (v_clipped - ret[mb]).pow(2)
            ).mean() / ret_var

            # diagonal Gaussian with a state-independent std: exact entropy
            entropy = (policy.log_std.clamp(-4.0, 1.0) + ENTROPY_CONST).sum()
            loss = policy_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy

            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optim.step()

            with torch.no_grad():
                kl = float((old_logp[mb] - logp).mean())
            stats["policy_loss"] += float(policy_loss)
            stats["value_loss"] += float(v_loss)
            stats["entropy"] += float(policy.log_std.mean())
            stats["kl"] += kl
            stats["clipfrac"] += float(((ratio - 1.0).abs() > cfg.clip).float().mean())
            updates += 1
        if updates and stats["kl"] / updates > cfg.target_kl:
            break

    for key in stats:
        stats[key] /= max(1, updates)
    return stats
