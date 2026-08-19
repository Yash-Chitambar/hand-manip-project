import pytest
import torch


@pytest.fixture
def device():
    return "cpu"


@pytest.fixture
def toy_dims():
    return dict(obs_dim=64, act_dim=16, priv_obs_dim=96)


@pytest.fixture
def rng():
    return torch.Generator().manual_seed(0)
