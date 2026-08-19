"""Lesson 2: ActorCritic shapes + GAE correctness."""

import pytest
import torch


def test_actor_critic_shapes(toy_dims):
    from hand_policy.models.actor_critic import ActorCritic

    ac = ActorCritic(toy_dims["obs_dim"], toy_dims["act_dim"], toy_dims["priv_obs_dim"])
    obs = torch.randn(32, toy_dims["obs_dim"])
    priv = torch.randn(32, toy_dims["priv_obs_dim"])

    a, lp, ent = ac.act(obs)
    assert a.shape == (32, toy_dims["act_dim"])
    assert lp.shape == (32,), "log_prob must be summed over action dims"
    assert ent.shape == (32,)
    assert ac.value(obs, priv).shape == (32,)

    lp2, ent2, v = ac.evaluate(obs, a, priv)
    assert torch.allclose(lp, lp2, atol=1e-5), "evaluate() must reproduce act()'s log_prob"


def test_deterministic_action_is_the_mean(toy_dims):
    from hand_policy.models.actor_critic import ActorCritic

    ac = ActorCritic(toy_dims["obs_dim"], toy_dims["act_dim"])
    obs = torch.randn(8, toy_dims["obs_dim"])
    a1, _, _ = ac.act(obs, deterministic=True)
    a2, _, _ = ac.act(obs, deterministic=True)
    assert torch.allclose(a1, a2)
    assert torch.allclose(a1, ac.distribution(obs).mean, atol=1e-6)


def test_initial_policy_is_near_zero(toy_dims):
    """A freshly initialized hand policy must not slam every joint to its limit."""
    from hand_policy.models.actor_critic import ActorCritic

    ac = ActorCritic(toy_dims["obs_dim"], toy_dims["act_dim"])
    mean = ac.distribution(torch.randn(256, toy_dims["obs_dim"])).mean
    assert mean.abs().mean() < 0.15, "use gain~0.01 on the policy head"


def test_gae_matches_reference():
    from hand_policy.training.ppo import compute_gae

    T, N, gamma, lam = 5, 3, 0.99, 0.95
    torch.manual_seed(0)
    rewards, values = torch.randn(T, N), torch.randn(T, N)
    dones = torch.zeros(T, N)
    dones[3, 1] = 1.0
    next_value, next_done = torch.randn(N), torch.zeros(N)

    adv, ret = compute_gae(rewards, values, dones, next_value, next_done, gamma, lam)

    # naive backward reference
    exp = torch.zeros(T, N)
    last = torch.zeros(N)
    for t in reversed(range(T)):
        if t == T - 1:
            nonterm, nv = 1.0 - next_done, next_value
        else:
            nonterm, nv = 1.0 - dones[t + 1], values[t + 1]
        delta = rewards[t] + gamma * nv * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        exp[t] = last
    assert torch.allclose(adv, exp, atol=1e-5)
    assert torch.allclose(ret, exp + values, atol=1e-5)


def test_gae_bootstraps_through_truncation():
    """Truncation is NOT termination: the value must still bootstrap. See ppo.py note 1."""
    from hand_policy.training.ppo import compute_gae

    T, N = 3, 1
    rewards = torch.zeros(T, N)
    values = torch.ones(T, N) * 10.0
    dones = torch.zeros(T, N)
    dones[1] = 1.0
    trunc = torch.zeros(T, N)
    trunc[1] = 1.0  # that episode end was a time limit

    adv_term, _ = compute_gae(rewards, values, dones, torch.zeros(N), torch.zeros(N), 0.99, 0.95)
    adv_trunc, _ = compute_gae(rewards, values, dones, torch.zeros(N), torch.zeros(N), 0.99, 0.95,
                               truncation=trunc)
    assert not torch.allclose(adv_term, adv_trunc), "truncation flag must change the bootstrap"
