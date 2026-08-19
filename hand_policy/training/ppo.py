"""★ YOU WRITE THIS -- Lesson 2. PPO with GAE, clipping, entropy decay.

Run:  python -m hand_policy.training.ppo --env.num-envs 4096 --device cuda

Structure (CleanRL's ppo_continuous_action.py is the reference -- read it, don't paste it):

    for update in range(num_updates):
        # 1. ROLLOUT: num_steps steps, storing obs/action/logprob/reward/done/value
        # 2. BOOTSTRAP + GAE (backwards over the buffer)
        # 3. FLATTEN to (num_envs*num_steps, ...) and do update_epochs passes of minibatches
        # 4. LOG: return, ep_len, success rate, approx_kl, clipfrac, explained_variance

The four things that decide whether this works:

  1. TRUNCATION vs TERMINATION. The env auto-resets at episode_length. That is a *truncation*:
     the value function should still bootstrap from the final obs. If you treat it as a
     terminal state (done=1, no bootstrap) you teach the policy that the world ends every 1000
     steps and it becomes myopic. `info['truncation']` tells you which is which:
         real_done = done * (1 - truncation)
     Use `done` for GAE's episode-boundary reset, `real_done` for the bootstrap mask.
     (For LeapCubeReorient nearly every episode end IS a truncation, so getting this wrong is
     not subtle -- it is the whole task.)

  2. ADVANTAGE NORMALIZATION at the minibatch level, not the batch level.

  3. EXPLAINED VARIANCE of the value function. If it sits below ~0.2 after a few hundred
     updates, your critic is not learning and PPO is doing noisy REINFORCE. With asymmetric
     obs, check you are actually feeding the critic the privileged channel.

  4. approx_kl. Target ~0.01-0.02 per update. Spiking to 0.1+ means your learning rate or
     rollout length is wrong; collapsing to ~0 means the policy has stopped moving (often
     entropy collapsed -- watch self.log_std.exp().mean(), it should decay smoothly, not fall
     off a cliff in the first 50 updates).

Checkpoint (`pytest hand_policy/tests/test_lesson2.py`): GAE on a hand-built toy buffer matches
a naive reference implementation; a 200-update run on LeapCubeRotateZAxis moves mean episode
reward above the random-action baseline. Do the Z-axis task FIRST -- it trains in a fraction of
the time and it will catch every plumbing bug before you spend a night on full reorientation.
"""

from __future__ import annotations

import torch

from ..config import PPOConfig


def compute_gae(rewards, values, dones, next_value, next_done, gamma, gae_lambda, truncation=None):
    """TODO(lesson2): returns (advantages, returns), both (T, N). Write this first and test it
    against a hand-computed 3-step example before touching the sim."""
    raise NotImplementedError


class PPOTrainer:
    def __init__(self, cfg: PPOConfig):
        raise NotImplementedError

    def collect_rollout(self) -> dict:
        raise NotImplementedError

    def update(self, batch: dict) -> dict:
        raise NotImplementedError

    def train(self) -> None:
        raise NotImplementedError


def main() -> None:
    import tyro

    cfg = tyro.cli(PPOConfig)
    PPOTrainer(cfg).train()


if __name__ == "__main__":
    main()
