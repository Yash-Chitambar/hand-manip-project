"""Small shared utilities: seeding, device selection, checkpointing, TB logging."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np

from .config import RUN_DIR


def enable_jax_cache(path: str | None = None) -> None:
    """Persist XLA compilations to disk. The first MJX build of LeapCubeReorient costs minutes
    (much worse on CPU); with the cache on, every later run reuses it. Called automatically by
    envs/mjx_vec_env.py."""
    import jax

    cache = str(path or (Path(RUN_DIR).parent / ".jax_cache"))
    jax.config.update("jax_compilation_cache_dir", cache)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def auto_device(requested: str = "auto") -> str:
    """'auto' -> cuda > mps > cpu. Anything else is returned as-is (after a sanity check)."""
    import torch

    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            print("[warn] cuda requested but unavailable; falling back to auto")
        else:
            return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class RunDir:
    """runs/<name>/ with checkpoints, config.json, and a tensorboard writer."""

    def __init__(self, name: str, config: object | None = None):
        self.path = Path(RUN_DIR) / name
        self.path.mkdir(parents=True, exist_ok=True)
        self._writer = None
        if config is not None:
            self.save_config(config)

    def save_config(self, config: object) -> None:
        from dataclasses import asdict, is_dataclass

        payload = asdict(config) if is_dataclass(config) else vars(config)
        (self.path / "config.json").write_text(json.dumps(payload, indent=2, default=str))

    @property
    def writer(self):
        if self._writer is None:
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(str(self.path / "tb"))
        return self._writer

    def log(self, step: int, **scalars: float) -> None:
        for k, v in scalars.items():
            self.writer.add_scalar(k, float(v), step)

    def save(self, name: str, **objects) -> Path:
        import torch

        p = self.path / f"{name}.pt"
        torch.save(objects, p)
        return p

    def load(self, name: str, map_location: str = "cpu") -> dict:
        import torch

        return torch.load(self.path / f"{name}.pt", map_location=map_location, weights_only=False)


class Stopwatch:
    def __init__(self, label: str = ""):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.dt = time.perf_counter() - self.t0
        if self.label:
            print(f"[time] {self.label}: {self.dt:.2f}s")


class RunningMeanStd:
    """Welford running statistics. Used by the observation normalizer you write in
    envs/hand_env.py -- kept here (numpy) so you can unit-test it without a sim."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / tot
        self.mean, self.var, self.count = new_mean, m2 / tot, tot

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, sd: dict) -> None:
        self.mean, self.var, self.count = sd["mean"], sd["var"], sd["count"]
