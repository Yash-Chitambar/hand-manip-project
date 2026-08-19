"""★ YOU WRITE THIS -- Lesson 5. Vision behavior cloning (frozen encoder + MLP head).

Run:  python -m hand_policy.training.train_bc

  * Dataset yields {'images': (n_cam, 3, H, W) uint8, 'proprio': (proprio_dim,),
    'action': (act_dim,)}. Convert uint8->float and normalize ON GPU, not in the dataloader
    worker -- otherwise you ship 4x the bytes over the CPU-GPU boundary every batch.
  * Only the head (and the 1x1 keypoint conv) gets gradients. Assert it:
        assert not any(p.requires_grad for p in encoder.dinov2.parameters())
  * Proprioception = joint positions + velocities + last action. NOT object pose -- that is
    what the camera is for, and leaking it makes your vision policy look great for the wrong
    reason. Slice it out of the state obs explicitly and write down the indices in NOTES.md.
  * Loss: plain MSE on actions. That is the point -- L2 regression cannot represent a
    multimodal action distribution, which is exactly why this underperforms diffusion. Look at
    the failure videos: the classic signature is a policy that averages two valid finger gaits
    into a limp non-motion.

Expected: 30-50% of PPO expert success rate.
"""

from __future__ import annotations

from ..config import BCConfig


def train(cfg: BCConfig) -> None:
    raise NotImplementedError


def main() -> None:
    import tyro

    train(tyro.cli(BCConfig))


if __name__ == "__main__":
    main()
