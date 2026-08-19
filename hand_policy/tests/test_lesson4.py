"""Lesson 4: diffusion network shapes and the noise schedule."""

import pytest
import torch


def _cfg(act_dim=16, obs_dim=64):
    from hand_policy.config import DiffusionConfig

    c = DiffusionConfig()
    c.down_dims = (64, 128)  # small for tests
    return c


def test_unet_preserves_shape():
    from hand_policy.models.diffusion_policy import ConditionalUNet1D

    B, T, A, C = 4, 16, 16, 128
    net = ConditionalUNet1D(act_dim=A, cond_dim=C, down_dims=(64, 128), n_groups=8)
    out = net(torch.randn(B, T, A), torch.randint(0, 100, (B,)), torch.randn(B, C))
    assert out.shape == (B, T, A)


def test_conditioning_actually_matters():
    """If FiLM is disconnected, the output won't change when you change the condition."""
    from hand_policy.models.diffusion_policy import ConditionalUNet1D

    net = ConditionalUNet1D(act_dim=16, cond_dim=64, down_dims=(64, 128), n_groups=8).eval()
    x, t = torch.randn(2, 16, 16), torch.zeros(2, dtype=torch.long)
    with torch.no_grad():
        a = net(x, t, torch.zeros(2, 64))
        b = net(x, t, torch.ones(2, 64) * 3)
    assert not torch.allclose(a, b, atol=1e-4), "global_cond has no effect -> FiLM is broken"


def test_timestep_actually_matters():
    from hand_policy.models.diffusion_policy import ConditionalUNet1D

    net = ConditionalUNet1D(act_dim=16, cond_dim=64, down_dims=(64, 128), n_groups=8).eval()
    x, c = torch.randn(2, 16, 16), torch.randn(2, 64)
    with torch.no_grad():
        a = net(x, torch.zeros(2, dtype=torch.long), c)
        b = net(x, torch.full((2,), 90, dtype=torch.long), c)
    assert not torch.allclose(a, b, atol=1e-4)


def test_policy_predict_action_shape():
    from hand_policy.models.diffusion_policy import DiffusionPolicy

    cfg = _cfg()
    p = DiffusionPolicy(obs_dim=64, act_dim=16, cfg=cfg).eval()
    obs_seq = torch.randn(3, cfg.obs_horizon, 64)
    a = p.predict_action(obs_seq)
    assert a.shape == (3, cfg.action_horizon, 16)
    assert torch.isfinite(a).all()


def test_train_loss_is_scalar_and_differentiable():
    from hand_policy.models.diffusion_policy import DiffusionPolicy

    cfg = _cfg()
    p = DiffusionPolicy(obs_dim=64, act_dim=16, cfg=cfg)
    loss = p.train_loss(torch.randn(3, cfg.obs_horizon, 64), torch.randn(3, cfg.pred_horizon, 16))
    assert loss.ndim == 0
    loss.backward()
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in p.parameters())
