"""Thin, *working* bridge: MuJoCo Playground (JAX/MJX) -> batched torch tensors.

This file is scaffolding, not homework -- it exists so the PPO loop you write in
training/ppo.py can look like CleanRL: `obs = env.reset()`, `obs, rew, done, info = env.step(a)`,
with everything already a torch tensor of shape (num_envs, ...).

How it works
------------
Playground envs are brax-style and *functional*: `state = env.step(state, action)`. We keep the
JAX state internally and hand you tensors. On CUDA the JAX<->torch handoff is zero-copy via
dlpack (both live on the same device); on CPU/MPS it round-trips through numpy, which is fine
because the CPU sim is the bottleneck anyway.

Auto-reset is handled by `wrap_for_brax_training`: when an episode ends, `state.obs` is already
the *first obs of the next episode*, and the terminal obs is stashed. That is the standard
vectorized-RL convention -- make sure your GAE bootstrap accounts for truncation
(`state.info["truncation"]`), not just termination. That distinction is one of the top-3 sources
of silently-bad PPO. See docs/GOTCHAS.md.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_PLAYGROUND_IMPORT_ERROR = None
try:
    import jax
    import jax.numpy as jp

    from ._compat import patch_jnp_clip

    patch_jnp_clip()  # must run before playground imports; see _compat.py

    from mujoco_playground import registry, wrapper

    from ..common import enable_jax_cache

    enable_jax_cache()
except Exception as e:  # pragma: no cover - surfaced by scripts/check_install.py
    _PLAYGROUND_IMPORT_ERROR = e


def list_envs() -> list[str]:
    """Every manipulation env Playground knows about (LeapCube* are the hand tasks)."""
    if _PLAYGROUND_IMPORT_ERROR:
        raise RuntimeError(f"mujoco_playground unavailable: {_PLAYGROUND_IMPORT_ERROR}")
    from mujoco_playground import manipulation

    return list(manipulation.ALL_ENVS)


def _to_torch(x, device: str):
    import torch

    if device == "cuda":
        try:
            return torch.utils.dlpack.from_dlpack(x)
        except Exception:
            pass
    return torch.as_tensor(np.asarray(x), device=device)


def _to_jax(t, device_is_cuda: bool):
    import torch  # noqa: F401

    if device_is_cuda:
        try:
            return jax.dlpack.from_dlpack(t.detach().contiguous())
        except Exception:
            pass
    return jp.asarray(t.detach().cpu().numpy())


class MJXVecEnv:
    """Batched Playground env with a torch-tensor interface.

    Attributes set after construction:
        num_envs, obs_dim, priv_obs_dim (None if the env has no privileged channel), act_dim
    """

    def __init__(
        self,
        env_name: str = "LeapCubeReorient",
        num_envs: int = 1024,
        seed: int = 0,
        episode_length: int = 1000,
        action_repeat: int = 1,
        domain_randomize: bool = False,
        device: str = "cuda",
        env_config_overrides: dict[str, Any] | None = None,
    ):
        if _PLAYGROUND_IMPORT_ERROR:
            raise RuntimeError(f"mujoco_playground unavailable: {_PLAYGROUND_IMPORT_ERROR}")

        self.env_name = env_name
        self.num_envs = num_envs
        self.device = device
        self._cuda = device == "cuda"

        cfg = registry.get_default_config(env_name)
        if env_config_overrides:
            cfg.update(env_config_overrides)
        self.env_cfg = cfg

        raw = registry.load(env_name, config=cfg)
        self.raw_env = raw  # keep the unwrapped env around for rendering / mj_model access

        randomizer = None
        if domain_randomize:
            randomizer = registry.get_domain_randomizer(env_name)
            if randomizer is None:
                print(f"[warn] no domain randomizer registered for {env_name}")

        self.env = wrapper.wrap_for_brax_training(
            raw,
            episode_length=episode_length,
            action_repeat=action_repeat,
            randomization_fn=randomizer,
        )

        self._reset = jax.jit(self.env.reset)
        self._step = jax.jit(self.env.step)
        self._key = jax.random.PRNGKey(seed)
        self._state = None

        # Probe shapes with a single throwaway reset.
        probe = self._reset(jax.random.split(jax.random.PRNGKey(seed), num_envs))
        obs, priv = self._split_obs(probe.obs)
        self.obs_dim = int(obs.shape[-1])
        self.priv_obs_dim = int(priv.shape[-1]) if priv is not None else None
        self.act_dim = int(raw.action_size)
        self._state = probe

    # -- obs plumbing -------------------------------------------------------------------
    @staticmethod
    def _split_obs(obs):
        """Playground hand envs return dict obs: {'state': ..., 'privileged_state': ...}."""
        if isinstance(obs, dict):
            actor = obs.get("state", next(iter(obs.values())))
            priv = obs.get("privileged_state")
            return actor, priv
        return obs, None

    def _pack(self, state):
        actor, priv = self._split_obs(state.obs)
        out = {
            "obs": _to_torch(actor, self.device).float(),
            "reward": _to_torch(state.reward, self.device).float(),
            "done": _to_torch(state.done, self.device).float(),
        }
        if priv is not None:
            out["priv_obs"] = _to_torch(priv, self.device).float()
        info = {}
        for k in ("truncation", "steps"):
            if k in state.info:
                info[k] = _to_torch(state.info[k], self.device).float()
        # metrics are per-env scalars the env author exposes (reward terms, success flags...)
        info["metrics"] = {k: _to_torch(v, self.device).float() for k, v in state.metrics.items()}
        out["info"] = info
        return out

    # -- gym-ish API --------------------------------------------------------------------
    def reset(self, seed: int | None = None):
        if seed is not None:
            self._key = jax.random.PRNGKey(seed)
        self._key, sub = jax.random.split(self._key)
        self._state = self._reset(jax.random.split(sub, self.num_envs))
        return self._pack(self._state)

    def step(self, action):
        """action: torch tensor (num_envs, act_dim). Returns dict with obs/reward/done/info."""
        a = _to_jax(action, self._cuda)
        self._state = self._step(self._state, a)
        return self._pack(self._state)

    # -- misc ---------------------------------------------------------------------------
    @property
    def action_low(self) -> np.ndarray:
        return np.asarray(self.raw_env.mj_model.actuator_ctrlrange[:, 0])

    @property
    def action_high(self) -> np.ndarray:
        return np.asarray(self.raw_env.mj_model.actuator_ctrlrange[:, 1])

    def render_state(self, camera: str | None = None, width: int = 240, height: int = 240):
        """Render the *first* env of the current batch. Slow -- eval/visualize only."""
        return self.raw_env.render(
            [jax.tree.map(lambda x: x[0], self._state.data)],
            camera=camera,
            width=width,
            height=height,
        )

    def describe(self) -> str:
        return (
            f"{self.env_name}: num_envs={self.num_envs} obs_dim={self.obs_dim} "
            f"priv_obs_dim={self.priv_obs_dim} act_dim={self.act_dim} device={self.device}"
        )
