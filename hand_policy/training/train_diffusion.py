"""★ YOU WRITE THIS -- Lesson 4. Diffusion policy training loop.

Run:  python -m hand_policy.training.train_diffusion --demo-path .../expert_state.hdf5

Pieces:
  SequenceDataset(demos, obs_horizon, pred_horizon)
      __getitem__ returns {'obs': (T_obs, obs_dim), 'action': (T_pred, act_dim)}
      Sample a start index uniformly over transitions, then reject/clip windows crossing an
      episode boundary. Pad the first obs_horizon-1 steps of an episode by repeating obs[0].
      Compute per-dim normalization stats ONCE over the whole dataset and store them on the
      model, not the dataset -- eval has no dataset.

  Training loop: AdamW, cosine schedule with warmup, EMA of weights (decay 0.999), and
  eval-with-the-EMA-model. The EMA model is typically 10-20pp better on success rate. If you
  skip it you will conclude diffusion doesn't work.

  Log: train loss, and every N epochs an actual rollout success rate. Diffusion train loss is
  almost uninformative past the first few epochs (it's noise-prediction MSE, it flattens while
  the policy is still improving) -- rollout metrics are the only thing that tells you anything.

Expected: 60-80% of PPO expert success rate (spec Lesson 4). If you are at ~0%, check in this
order: (1) action normalization applied at train AND unapplied at inference, (2) obs
conditioning actually reaching the network (zero it out -- if the loss barely changes, your
FiLM is disconnected), (3) inference steps too few.
"""

from __future__ import annotations

from ..config import DiffusionConfig


class SequenceDataset:
    def __init__(self, demo_path: str, obs_horizon: int, pred_horizon: int):
        raise NotImplementedError


def train(cfg: DiffusionConfig) -> None:
    raise NotImplementedError


def main() -> None:
    import tyro

    train(tyro.cli(DiffusionConfig))


if __name__ == "__main__":
    main()
