"""★ YOU WRITE THIS -- Lesson 4.

Conditional UNet1D over action sequences + DDPM training / DDIM sampling.

Everything here operates on action *chunks*: (B, T_pred, act_dim), which the UNet treats as a
1D signal of length T_pred with act_dim channels -- so internally you transpose to
(B, C, T) for Conv1d and transpose back at the end. Forgetting that transpose is the #1 bug.

Modules to write:
  SinusoidalPosEmb(dim)                     -- diffusion timestep -> (B, dim)
  Conv1dBlock(in_ch, out_ch, k, n_groups)   -- Conv1d -> GroupNorm -> Mish/SiLU
  ConditionalResidualBlock1D(in_ch, out_ch, cond_dim)
        h = block1(x); scale, shift = FiLM(cond).chunk(2); h = h*scale + shift
        h = block2(h); return h + residual_conv(x)
  ConditionalUNet1D(act_dim, cond_dim, down_dims, ...)
        down path (stride-2 downsample), mid blocks, up path with skip concat, final Conv1d
  DiffusionPolicy(...)  -- owns the noise schedule + train_loss() + predict_action()

Contract (tests/test_lesson4.py):
    net(sample=(B, T, A), timestep=(B,), global_cond=(B, cond_dim)) -> (B, T, A)
    policy.train_loss(obs_seq=(B, T_obs, obs_dim), action_seq=(B, T_pred, A)) -> scalar
    policy.predict_action(obs_seq) -> (B, T_act, A)

Hand-specific gotchas (spec section "Key adaptation for hands"):
  * n_groups must divide every channel count in down_dims AND the act_dim path.
    act_dim=16 (LEAP) works with n_groups=8; act_dim=24 (Shadow) works with 8 too;
    a prime-ish act_dim will blow up GroupNorm. Assert it in __init__.
  * Normalize actions to [-1, 1] per-dimension using dataset min/max, and keep the stats in the
    checkpoint. Diffusion assumes roughly unit-scale data; joint limits are not symmetric.
  * Condition on the last obs_horizon observations flattened -> cond_dim = obs_horizon*obs_dim,
    concatenated with the timestep embedding.
  * Predict absolute joint position targets, not deltas.

Reference: the official repo (real-stanford/diffusion_policy) has this UNet in
`diffusion_policy/model/diffusion/conditional_unet1d.py`. Read it AFTER you have tried writing
it -- comparing your version to theirs is where the learning happens.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        raise NotImplementedError


class Conv1dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, n_groups: int = 8):
        super().__init__()
        raise NotImplementedError


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim, kernel_size=5, n_groups=8):
        super().__init__()
        raise NotImplementedError


class ConditionalUNet1D(nn.Module):
    def __init__(self, act_dim, cond_dim, down_dims=(256, 512, 1024), kernel_size=5, n_groups=8):
        super().__init__()
        raise NotImplementedError

    def forward(self, sample, timestep, global_cond):
        raise NotImplementedError


class DiffusionPolicy(nn.Module):
    """Owns the noise schedule, normalization stats, and the sampling loop."""

    def __init__(self, obs_dim, act_dim, cfg):
        super().__init__()
        # TODO: self.net = ConditionalUNet1D(...); build betas/alphas/alphas_cumprod as buffers.
        # You may use `diffusers.DDPMScheduler/DDIMScheduler` -- but write the forward process
        # and one sampling loop by hand FIRST so you know what the scheduler is doing.
        raise NotImplementedError

    def train_loss(self, obs_seq, action_seq) -> torch.Tensor:
        """TODO: sample t ~ U[0, T), eps ~ N(0, I); x_t = sqrt(abar_t) x0 + sqrt(1-abar_t) eps;
        predict eps; MSE."""
        raise NotImplementedError

    @torch.no_grad()
    def predict_action(self, obs_seq) -> torch.Tensor:
        """TODO: DDIM sample a full chunk from noise, unnormalize, return the first T_act steps."""
        raise NotImplementedError
