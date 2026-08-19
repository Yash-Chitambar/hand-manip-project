"""Lesson 1: observation normalization + reward inspection."""

import numpy as np
import pytest
import torch

from hand_policy.common import RunningMeanStd


class FakeVec:
    """Stand-in for MJXVecEnv so you can test the wrapper without waiting on MJX compile."""

    def __init__(self, n=8, obs_dim=6, act_dim=4, scale=None):
        self.num_envs, self.obs_dim, self.act_dim = n, obs_dim, act_dim
        self.priv_obs_dim = obs_dim + 2
        self.scale = np.array(scale if scale is not None else [1, 10, 100, 0.01, 1, 5.0])
        self.t = 0

    def _obs(self):
        r = np.random.randn(self.num_envs, self.obs_dim) * self.scale
        return torch.tensor(r, dtype=torch.float32)

    def _out(self):
        self.t += 1
        return {
            "obs": self._obs(),
            "priv_obs": torch.randn(self.num_envs, self.priv_obs_dim),
            "reward": torch.randn(self.num_envs),
            "done": (torch.zeros(self.num_envs) if self.t % 50 else torch.ones(self.num_envs)),
            "info": {"metrics": {"reward/rotation": torch.randn(self.num_envs),
                                 "reward/action_rate": torch.randn(self.num_envs),
                                 "success": torch.zeros(self.num_envs)}},
        }

    def reset(self, seed=None):
        return self._out()

    def step(self, a):
        return self._out()


def _hand_env(monkeypatch, fake):
    from hand_policy.config import EnvConfig
    from hand_policy.envs import hand_env as m

    monkeypatch.setattr(m, "MJXVecEnv", lambda **kw: fake)
    return m.HandEnv(EnvConfig(num_envs=fake.num_envs), device="cpu")


def test_normalization_whitens_observations(monkeypatch):
    env = _hand_env(monkeypatch, FakeVec())
    env.reset()
    for _ in range(300):
        out = env.step(torch.zeros(env.venv.num_envs, env.act_dim))
    o = out["obs"].numpy()
    assert np.isfinite(o).all()
    assert np.abs(o.mean(0)).max() < 0.5, "obs means should be ~0 after normalization"
    assert np.abs(o.std(0) - 1).max() < 0.5, "obs stds should be ~1 after normalization"


def test_eval_mode_freezes_stats(monkeypatch):
    env = _hand_env(monkeypatch, FakeVec())
    env.reset()
    for _ in range(50):
        env.step(torch.zeros(env.venv.num_envs, env.act_dim))
    env.train(False)
    before = np.copy(env.obs_rms.mean)
    for _ in range(50):
        env.step(torch.zeros(env.venv.num_envs, env.act_dim))
    assert np.allclose(before, env.obs_rms.mean), "normalizer must not update in eval mode"


def test_clipping(monkeypatch):
    env = _hand_env(monkeypatch, FakeVec())
    env.reset()
    for _ in range(20):
        out = env.step(torch.zeros(env.venv.num_envs, env.act_dim))
    assert out["obs"].abs().max() <= env.cfg.obs_clip + 1e-4


def test_reward_report_returns_every_metric(monkeypatch):
    env = _hand_env(monkeypatch, FakeVec())
    env.reset()
    rep = env.reward_report(steps=10)
    assert set(rep) >= {"reward/rotation", "reward/action_rate"}
    assert all(len(np.asarray(v)) == 10 for v in rep.values())


def test_state_dict_roundtrip(monkeypatch):
    env = _hand_env(monkeypatch, FakeVec())
    env.reset()
    for _ in range(30):
        env.step(torch.zeros(env.venv.num_envs, env.act_dim))
    sd = env.state_dict()
    env2 = _hand_env(monkeypatch, FakeVec())
    env2.load_state_dict(sd)
    assert np.allclose(env2.obs_rms.mean, env.obs_rms.mean)
