"""Lesson 6: the KL term."""

import torch


def test_gaussian_kl_matches_torch():
    from hand_policy.training.train_bc_rl import gaussian_kl

    B, A = 7, 16
    mu_p, mu_q = torch.randn(B, A), torch.randn(B, A)
    ls_p, ls_q = torch.randn(B, A) * 0.3, torch.randn(B, A) * 0.3
    kl = gaussian_kl(mu_p, ls_p, mu_q, ls_q)
    ref = torch.distributions.kl_divergence(
        torch.distributions.Normal(mu_p, ls_p.exp()),
        torch.distributions.Normal(mu_q, ls_q.exp()),
    ).sum(-1)
    assert kl.shape == (B,), "KL must be summed over action dims, one value per sample"
    assert torch.allclose(kl, ref, atol=1e-5)


def test_kl_is_zero_for_identical_policies():
    from hand_policy.training.train_bc_rl import gaussian_kl

    mu, ls = torch.randn(4, 16), torch.zeros(4, 16)
    assert torch.allclose(gaussian_kl(mu, ls, mu, ls), torch.zeros(4), atol=1e-6)


def test_kl_is_nonnegative():
    from hand_policy.training.train_bc_rl import gaussian_kl

    for _ in range(20):
        kl = gaussian_kl(torch.randn(8, 16), torch.randn(8, 16) * .5,
                         torch.randn(8, 16), torch.randn(8, 16) * .5)
        assert (kl >= -1e-5).all()
