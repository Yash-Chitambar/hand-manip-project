# Dexterous In-Hand Manipulation: PPO vs Diffusion Policy vs Visuomotor BC+RL

Scaffolding for the project in `project_spec_humanoid_hand.md`. Everything marked ★ is a stub
with a docstring, a shape contract, and a failing test — **you** write those. Everything else
(env bridge, eval harness, logging, config, video rendering) is done so you spend your time on
policy code rather than plumbing.

```
hand_policy/
├── config.py              ✅ all hyperparameters, one place
├── common.py              ✅ seeding, devices, RunDir/TB logging, RunningMeanStd
├── envs/
│   ├── mjx_vec_env.py     ✅ MuJoCo Playground (JAX) → batched torch tensors
│   ├── _compat.py         ✅ upstream version shim (read it, it explains itself)
│   ├── hand_env.py        ★ L1  obs normalization + reward inspection
│   └── demo_collector.py  ★ L3  expert rollouts → HDF5
├── models/
│   ├── actor_critic.py    ★ L2  Gaussian actor + (asymmetric) critic
│   ├── diffusion_policy.py★ L4  ConditionalUNet1D + DDPM/DDIM
│   ├── vision_encoder.py  ★ L5  frozen DINOv2 + spatial softmax
│   └── action_head.py     ★ L5  BC head (reused as the L6 policy)
├── training/
│   ├── ppo.py             ★ L2  GAE, clipping, entropy decay
│   ├── train_diffusion.py ★ L4
│   ├── train_bc.py        ★ L5
│   └── train_bc_rl.py     ★ L6  RECAP-lite: PPO + KL-to-BC
├── eval/
│   ├── evaluate.py        ✅ one interface scores all four methods
│   └── visualize.py       ✅ rollout → mp4
├── scripts/               ✅ check_install.py, random_rollout.py
└── tests/                 ✅ lesson-gated checks (see below)
```

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-mac.txt   # or -cuda.txt on the 4090
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m hand_policy.scripts.check_install
```

On the Mac this is already done. On the 4090, use `requirements-cuda.txt` and read
[docs/GOTCHAS.md](docs/GOTCHAS.md#jax-and-torch-fighting-over-vram) before the first run.

## How to work through this

The tests are the curriculum. Each lesson has a test file that fails today and passes when
you've written that lesson's code:

```bash
.venv/bin/pytest hand_policy/tests/test_infra.py      # passes now — proves the env is sane
.venv/bin/pytest hand_policy/tests/test_lesson2.py    # fails until you write ActorCritic + GAE
.venv/bin/pytest hand_policy/tests -m "not slow"      # everything
```

They aren't box-ticking. `test_lesson2.py::test_gae_bootstraps_through_truncation` and
`test_lesson4.py::test_conditioning_actually_matters` each check a specific bug that will
otherwise cost you a day of staring at a flat reward curve.

| Lesson | You write | Gate | Where to train |
|---|---|---|---|
| 1 Env & hand | `envs/hand_env.py` | `test_lesson1.py` | Mac |
| 2 PPO expert | `models/actor_critic.py`, `training/ppo.py` | `test_lesson2.py` | **4090** |
| 3 Demos | `envs/demo_collector.py` | `test_lesson3.py` | 4090 (render on either) |
| 4 Diffusion | `models/diffusion_policy.py`, `training/train_diffusion.py` | `test_lesson4.py` | either |
| 5 Vision BC | `models/vision_encoder.py`, `models/action_head.py`, `training/train_bc.py` | `test_lesson5.py` | **4090** |
| 6 RECAP-lite | `training/train_bc_rl.py` | `test_lesson6.py` | **4090** |
| 7 Ablation | — (harness is written) | — | Mac |

## Start here (Lesson 1, ~30 min)

```bash
.venv/bin/python -m hand_policy.scripts.random_rollout --num-envs 8 --steps 100
```

Prints the observation layout, per-dimension ranges, and every reward term. Read the numbers —
they're the input to everything you write next. Then:

```bash
.venv/bin/python -m hand_policy.eval.visualize --steps 200
```

...and watch the cube fall out of the hand. That's the baseline.

⚠️ The first MJX build compiles the physics graph: **~10 min on the Mac's CPU**, ~30 s on the
4090. Compilations are cached to `.jax_cache/` after the first run.

## What this project is actually testing

Four policies on the same task, scored by the same harness:

```
A. PPO (state)          MLP(256,256), asymmetric critic       → performance ceiling
B. Diffusion (state)    obs → FiLM → UNet1D → action chunk    → can imitation match RL?
C. BC (vision)          RGB → frozen DINOv2 → MLP             → what does L2 regression lose?
D. BC + RL (vision)     C, fine-tuned by PPO + KL-to-BC       → how much does RL recover?
```

The interesting number is not any single success rate — it's the C→D gap (how much of the
BC-to-expert deficit RL refinement recovers) and the B-vs-C gap (what multimodal action
modeling buys you over regression). Keep `NOTES.md` open; those two numbers are the thing you
will be asked about.

## Read before you code

- [docs/ENV_CHOICES.md](docs/ENV_CHOICES.md) — why this is a 16-DoF LEAP hand and not the
  spec's 24-DoF Shadow Hand, and what your options are if you want Shadow.
- [docs/HARDWARE.md](docs/HARDWARE.md) — what runs where, and why the plan differs from the
  spec's (you have a 4090; the spec assumed a shared cluster).
- [docs/GOTCHAS.md](docs/GOTCHAS.md) — the specific failure modes of this stack. Skim now, come
  back when something is silently not learning.
- `NOTES.md` — your lab notebook. Filled in with the questions each lesson should answer.

Paper reading order is in the spec. Do #1, #2 and #6 before Lesson 2; #4 before Lesson 4;
#5 and #10 before Lesson 5.
