"""Lesson 3: demo dataset format."""

import numpy as np
import pytest


def test_demo_roundtrip(tmp_path):
    import h5py

    from hand_policy.envs.demo_collector import load_demos

    p = tmp_path / "demo.hdf5"
    obs = np.random.randn(300, 8).astype(np.float32)
    act = np.random.randn(300, 4).astype(np.float32)
    ends = np.array([100, 220, 300], dtype=np.int64)
    with h5py.File(p, "w") as f:
        f.create_dataset("obs", data=obs)
        f.create_dataset("actions", data=act)
        f.create_dataset("rewards", data=np.zeros(300, np.float32))
        f.create_dataset("episode_ends", data=ends)
        f.attrs["env_name"] = "test"

    d = load_demos(str(p))
    assert d["obs"].shape == (300, 8)
    assert d["actions"].shape == (300, 4)
    assert list(d["episode_ends"]) == [100, 220, 300]
    assert d["episode_ends"][-1] == len(d["obs"]), "last end must equal dataset length"
