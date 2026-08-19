"""These pass today. If one breaks, your environment is broken, not your code."""

import numpy as np

from hand_policy.common import RunningMeanStd, auto_device
from hand_policy.config import DiffusionConfig, EnvConfig, PPOConfig


def test_configs_instantiate():
    assert PPOConfig().env.env_name == EnvConfig().env_name
    d = DiffusionConfig()
    assert d.action_horizon <= d.pred_horizon


def test_running_mean_std_matches_numpy():
    rms = RunningMeanStd((5,))
    data = np.random.RandomState(0).randn(1000, 5) * 3 + 7
    for chunk in np.array_split(data, 10):
        rms.update(chunk)
    assert np.allclose(rms.mean, data.mean(0), atol=1e-6)
    assert np.allclose(rms.var, data.var(0), atol=1e-4)
    z = rms.normalize(data)
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.05


def test_auto_device():
    assert auto_device("auto") in {"cpu", "mps", "cuda"}


def test_eval_helpers():
    from hand_policy.eval.evaluate import action_smoothness, markdown_table

    a = np.cumsum(np.random.RandomState(0).randn(100, 4) * 0.01, axis=0)
    s = action_smoothness(a)
    assert s["rms_jerk"] > 0
    smooth = action_smoothness(np.linspace(0, 1, 100)[:, None].repeat(4, 1))
    assert smooth["rms_jerk"] < s["rms_jerk"]  # a ramp is smoother than a random walk
    assert "success_rate" in markdown_table([{"label": "x", "success_rate": 0.5}])
