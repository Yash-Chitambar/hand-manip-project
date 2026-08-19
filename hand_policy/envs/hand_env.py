"""★ YOU WRITE THIS -- Lesson 1.

Goal: a wrapper around MJXVecEnv that (a) normalizes observations with running stats,
(b) lets you inspect individual reward terms, (c) optionally clips/rescales actions.

Why it's yours: unnormalized inputs (joint angles ~1 rad next to contact forces ~100) make an
MLP spend its first several hundred updates just learning scale. Writing the normalizer is how
you learn to recognize that failure.

Caveat worth measuring rather than assuming: Playground's LeapCube `state` obs is ALREADY
roughly unit-scale (measured: joint positions in ~[-0.4, 2.1], velocities ~N(0, 0.5)), so
normalizing it changes little. The 128-dim `privileged_state` the critic sees is where this
earns its keep. Run scripts/random_rollout.py on both channels and decide with numbers.

Checkpoints (run `pytest hand_policy/tests/test_lesson1.py`):
  1. `HandEnv.reset()` returns obs with |mean| < 1 and std ~1 after a few hundred steps.
  2. Normalizer stats freeze in eval mode (`env.train(False)`) -- otherwise your eval numbers
     drift as you evaluate, and are not reproducible.
  3. `reward_report()` prints every metric the env exposes, per step, for a short rollout.
  4. Save/load round-trips the normalizer stats along with the policy (see common.RunDir).
"""

from __future__ import annotations

import numpy as np

from ..common import RunningMeanStd
from ..config import EnvConfig
from .mjx_vec_env import MJXVecEnv


class HandEnv:
    def __init__(self, cfg: EnvConfig, device: str = "cuda"):
        self.cfg = cfg
        self.venv = MJXVecEnv(
            env_name=cfg.env_name,
            num_envs=cfg.num_envs,
            seed=cfg.seed,
            episode_length=cfg.episode_length,
            action_repeat=cfg.action_repeat,
            domain_randomize=cfg.domain_randomize,
            device=device,
        )
        self.device = device
        self.obs_dim = self.venv.obs_dim
        self.priv_obs_dim = self.venv.priv_obs_dim
        self.act_dim = self.venv.act_dim
        self._training = True

        # TODO(lesson1): one RunningMeanStd for obs, and another for priv_obs if it exists.
        self.obs_rms = RunningMeanStd((self.obs_dim,))
        self.priv_rms = RunningMeanStd((self.priv_obs_dim,)) if self.priv_obs_dim else None

    # -- mode ---------------------------------------------------------------------------
    def train(self, mode: bool = True) -> "HandEnv":
        """TODO(lesson1): when False, stop updating normalizer stats (eval must be frozen)."""
        self._training = mode
        return self

    # -- core ---------------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> dict:
        out = self.venv.reset(seed)
        return self._process(out)

    def step(self, action) -> dict:
        """action: torch (N, act_dim) in [-1, 1] (tanh-squashed or clipped by the policy).

        TODO(lesson1): decide whether the policy outputs normalized actions that you rescale
        to actuator ctrlrange here, or raw targets. Playground envs already expect [-1, 1] --
        confirm by printing `venv.action_low/high` and reading the env source. Write down the
        answer in NOTES.md; getting this wrong makes the policy look "almost" trained forever.
        """
        out = self.venv.step(action)
        return self._process(out)

    def _process(self, out: dict) -> dict:
        """TODO(lesson1):
        - if training: update obs_rms (and priv_rms) with the batch (as numpy, float64)
        - normalize and clip to +/- cfg.obs_clip
        - return the same dict shape with normalized tensors
        Careful: update stats with the *raw* obs, then normalize. Don't normalize twice.
        """
        raise NotImplementedError("Lesson 1: implement observation normalization")

    # -- introspection ------------------------------------------------------------------
    def reward_report(self, steps: int = 20, policy=None) -> dict[str, np.ndarray]:
        """TODO(lesson1): roll `steps` steps (random actions if policy is None) and return a
        dict of every entry in info['metrics'], averaged over envs, as arrays of length `steps`.
        Print a table. You are looking for: which term dominates early? Does the rotation term
        ever go positive? Is the action penalty large enough to matter?
        """
        raise NotImplementedError("Lesson 1: implement reward inspection")

    # -- persistence --------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "obs_rms": self.obs_rms.state_dict(),
            "priv_rms": self.priv_rms.state_dict() if self.priv_rms else None,
        }

    def load_state_dict(self, sd: dict) -> None:
        self.obs_rms.load_state_dict(sd["obs_rms"])
        if self.priv_rms and sd.get("priv_rms"):
            self.priv_rms.load_state_dict(sd["priv_rms"])
