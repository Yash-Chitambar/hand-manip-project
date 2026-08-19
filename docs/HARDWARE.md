# What runs where

The spec assumed a Mac mini plus a shared cluster. You have a **Mac mini (M-series, 64 GB)**
and a **dedicated RTX 4090**, which changes the plan: the 4090 is not a scarce resource you
batch jobs onto, it's your workstation. So put essentially all training on it, and use the Mac
for the things that are latency-bound rather than throughput-bound.

| Stage | Mac mini | RTX 4090 | Do it on |
|---|---|---|---|
| Install, env poking, reading obs | ✅ | ✅ | **Mac** — no queueing, fast iteration |
| Rendering videos / watching rollouts | ✅ | ✅ | **Mac** — rasterization is CPU-side anyway |
| PPO expert (L2) | ~10–30× slower | 4096 envs, minutes–hours | **4090** |
| Demo collection (L3) | possible | fast | **4090**, rsync the HDF5 down |
| Diffusion training (L4) | MPS, hours | ~30–60 min | **4090** (Mac is a viable fallback) |
| Vision BC (L5) | DINOv2 on MPS is painful | ✅ | **4090** |
| BC + RL (L6) | ❌ needs fast sim *and* fast training in the same loop | ✅ | **4090** |
| Eval, ablation tables, plots (L7) | ✅ | ✅ | **Mac** |

## Why not train on the Mac at all?

MJX runs on JAX; on Apple Silicon that means the **CPU** backend. `jax-metal` exists, is
incomplete, and silently miscompiles MJX kernels — do not use it. So the Mac gives you maybe
16–64 parallel envs at a low step rate, versus 4096+ on the 4090. For a task that needs
hundreds of millions of environment steps, that's the difference between an afternoon and a
fortnight.

The Mac is still genuinely useful: JIT-compile-once workflows, dataset inspection, video, and
writing code against `test_lesson*.py` — all the tests except the `slow`-marked ones run on CPU
in seconds, and *that is where most of your actual learning happens*.

## 4090-specific setup

24 GB VRAM shared between JAX (physics) and torch (policy). JAX preallocates 75% by default and
torch then OOMs. Always:

```bash
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
```

Sizing at 4096 envs, obs 57, act 16, horizon 16: the rollout buffer is trivial (<100 MB); MJX
physics state dominates. If you OOM, drop `num_envs` before you touch anything else.

## Moving work between machines

Code: git. Checkpoints and demo datasets: `rsync`. The demo HDF5 for Phase C (images) will be
several GB — generate it **on the 4090** and only pull down what you need for eval.

```bash
rsync -avP 4090:~/hand-project/hand_policy/runs/ppo_expert/best.pt hand_policy/runs/ppo_expert/
```

Keep `runs/` out of git (it already is).
