"""Lesson 1 smoke test: step the env with random actions and print what comes back.

    python -m hand_policy.scripts.random_rollout --num-envs 8 --steps 200

Prints obs/action dims, per-dim obs ranges, reward-term metrics, and episode ends. This is the
"Test" from Lesson 1 of the spec. Read the numbers -- they tell you the observation layout,
which you need before you can write the normalizer or slice out proprioception for Lesson 5.

WARNING: the first call JIT-compiles the physics step. On CPU (Mac) that is minutes for
LeapCubeReorient. On the 4090 it is ~20-40s. Compile once, then it's fast.
"""

from __future__ import annotations

import numpy as np
import torch

from ..envs.mjx_vec_env import MJXVecEnv


def main(env_name: str = "LeapCubeReorient", num_envs: int = 8, steps: int = 200,
         device: str = "cpu", seed: int = 0) -> None:
    print(f"[1/3] building {env_name} with {num_envs} envs (first JIT can take a while)...")
    env = MJXVecEnv(env_name, num_envs=num_envs, seed=seed, device=device)
    print("     ", env.describe())
    print("      actuator ctrlrange:", env.action_low[:4], "...", env.action_high[:4])

    print("[2/3] resetting...")
    out = env.reset()
    print("      metrics available:", list(out["info"]["metrics"].keys()))

    print(f"[3/3] {steps} random steps...")
    obs_log, rew, dones = [], [], 0
    for t in range(steps):
        a = torch.rand((num_envs, env.act_dim), device=device) * 2 - 1
        out = env.step(a)
        obs_log.append(out["obs"].cpu().numpy())
        rew.append(out["reward"].cpu().numpy().mean())
        dones += int((out["done"] > 0.5).sum())

    obs = np.stack(obs_log)  # (T, N, obs_dim)
    print(f"\n  mean reward/step : {np.mean(rew):+.4f}")
    print(f"  episodes ended   : {dones}")
    print(f"  obs shape        : {obs.shape}")
    print(f"  obs finite       : {np.isfinite(obs).all()}")
    print("\n  per-dim obs stats (first 24 dims) -- this is your normalizer's job:")
    print(f"  {'dim':>4} {'min':>9} {'max':>9} {'mean':>9} {'std':>9}")
    flat = obs.reshape(-1, obs.shape[-1])
    for d in range(min(24, flat.shape[1])):
        c = flat[:, d]
        print(f"  {d:>4} {c.min():>9.3f} {c.max():>9.3f} {c.mean():>9.3f} {c.std():>9.3f}")
    print("\n  -> Measured on LeapCubeReorient, dims 0-15 are joint positions (~[-0.4, 2.1])")
    print("     and 16-31 are joint velocities: already within an order of magnitude, because")
    print("     Playground pre-scales its observations. So normalization buys you less here")
    print("     than the textbooks imply -- run this on the 128-dim privileged_state channel")
    print("     (which carries contact forces and object velocities) before you conclude it")
    print("     does not matter. Measure, then decide, and write the answer in NOTES.md.")


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
