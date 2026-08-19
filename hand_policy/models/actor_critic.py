"""★ YOU WRITE THIS -- Lesson 2.

Gaussian actor + value critic, with optional asymmetry (critic sees privileged obs).

Shapes contract (tests/test_lesson2.py enforces these):
    ActorCritic(obs_dim, act_dim, priv_obs_dim=None)
    .act(obs)                 -> action (B, act_dim), log_prob (B,), entropy (B,)
    .evaluate(obs, action)    -> log_prob (B,), entropy (B,), value (B,)
    .value(obs, priv_obs)     -> (B,)
    .distribution(obs)        -> torch.distributions.Normal, batch_shape (B, act_dim)

Design notes worth internalizing:
  * State-independent log_std (a learnable Parameter of shape (act_dim,)), NOT a network head.
    Head-predicted std is standard in SAC and unstable in on-policy PPO for high-DoF control.
  * Initialize the final actor layer with small weights (orthogonal, gain ~0.01) so the initial
    policy is near-zero-mean: a hand that starts by flailing at joint limits knocks the cube out
    in 3 steps and you get no learning signal at all.
  * ELU over ReLU here follows the Isaac Gym paper; the difference is small but it is what the
    published hyperparameters were tuned against.
  * Asymmetric actor-critic: actor gets `obs`, critic gets `priv_obs` when provided. Do NOT
    share a trunk in the asymmetric case -- the inputs are different sizes and different
    distributions.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int, activation: str = "elu") -> nn.Sequential:
    """TODO(lesson2): build Linear/activation stack. Return nn.Sequential."""
    raise NotImplementedError


def layer_init(layer: nn.Linear, std: float = 2**0.5, bias_const: float = 0.0) -> nn.Linear:
    """TODO(lesson2): orthogonal init. Use std=0.01 for the policy head, 1.0 for the value head."""
    raise NotImplementedError


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        priv_obs_dim: int | None = None,
        hidden_sizes: tuple[int, ...] = (256, 256),
        activation: str = "elu",
        init_log_std: float = -0.5,
    ):
        super().__init__()
        # TODO(lesson2): self.actor, self.critic, self.log_std
        raise NotImplementedError

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        """TODO: Normal(mean=self.actor(obs), std=self.log_std.exp().expand_as(mean))."""
        raise NotImplementedError

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        """TODO: sample (or take mean), return (action, log_prob, entropy).
        log_prob must be SUMMED over action dims -- a per-dim log_prob silently rescales your
        surrogate objective by 16x and PPO's clip range stops meaning anything."""
        raise NotImplementedError

    def evaluate(self, obs, action, priv_obs=None):
        """TODO: recompute log_prob/entropy of `action` under the current policy + value."""
        raise NotImplementedError

    def value(self, obs, priv_obs=None) -> torch.Tensor:
        """TODO: critic forward on priv_obs if asymmetric else obs. Return shape (B,)."""
        raise NotImplementedError
