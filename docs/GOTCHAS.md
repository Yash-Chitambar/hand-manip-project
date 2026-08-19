# Failure modes of this stack

Ordered roughly by how much time they cost when you hit them blind.

## Truncation is not termination

`wrap_for_brax_training` auto-resets at 1000 steps. That end-of-episode is a **time limit**,
not a failure, and the value function must still bootstrap from the final state. If you treat
`done=1` as terminal everywhere, you teach the policy the universe ends every 50 seconds and it
becomes myopic — on this task nearly every episode ends by truncation, so this isn't a subtle
few-percent effect, it's most of the signal.

```python
real_done = done * (1.0 - info["truncation"])   # for the value bootstrap
# use plain `done` for resetting the GAE recursion at episode boundaries
```

`test_lesson2.py::test_gae_bootstraps_through_truncation` checks you handled it.

## JAX and torch fighting over VRAM

JAX preallocates 75% of the GPU on first use; torch then can't allocate. Set
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.6` before anything imports JAX. Symptom: a torch CUDA OOM at
model construction on a card with 24 GB and a tiny model.

## The first compile takes minutes

MJX traces and compiles the whole physics graph. On the Mac's CPU backend, `LeapCubeReorient`
takes ~10 minutes the first time; on the 4090 it's seconds to a minute. `envs/mjx_vec_env.py`
turns on JAX's persistent compilation cache (`.jax_cache/`) so you pay it once per
(shape, device, JAX version). If you find yourself recompiling constantly, you're changing
`num_envs` — every distinct batch size is a separate compilation.

Corollary: **never change `num_envs` mid-experiment** to "see if it's faster."

## `jnp.clip(a_max=...)` — the upstream version skew

Playground 0.2.0 calls a JAX API removed in JAX 0.6+. Reset works, the first `step` raises
`TypeError`, and it looks like your bug. `hand_policy/envs/_compat.py` shims it; that file
explains why pinning JAX back instead doesn't work on Apple Silicon. Import path matters — the
shim must run before `mujoco_playground` is imported, which `mjx_vec_env.py` handles.

## Action scaling

The env takes actions in `[-1, 1]` and maps them to actuator ranges internally. The actuator
`ctrlrange` is **not** symmetric (e.g. `[-0.314, 2.23]` for the first joint). If you rescale
again in your wrapper you'll silently halve the reachable joint range and the policy will look
"almost trained" forever. Verify once, write the answer in `NOTES.md`.

## Gaussian policy log_prob must be summed over action dims

Not averaged. A mean-reduced log_prob rescales the PPO surrogate by 1/16 and the clip range
`ε=0.2` stops meaning anything. Symptom: `approx_kl` pinned near zero and a policy that never
moves.

## Entropy collapse in the first 50 updates

Watch `log_std.exp().mean()`. It should decay smoothly. A cliff in the first few dozen updates
means the policy has committed to a bad deterministic gait and PPO cannot explore out of it —
raise `ent_coef` or lower the learning rate. On dexterous tasks this is the single most common
"it trains but plateaus at 0 successes" cause.

## Explained variance below ~0.2

Your critic isn't learning, and PPO degenerates into high-variance REINFORCE. Check you're
actually feeding the critic `priv_obs` (128-dim), not `obs` (57-dim), in the asymmetric setup.

## Diffusion: train loss tells you nothing

Noise-prediction MSE flattens early while the policy is still improving. Only rollout success
rate is informative. Also:
- Normalize actions to `[-1, 1]` with dataset stats at train time and **unnormalize at
  inference**. Forgetting the second half gives a policy that outputs near-zero actions.
- Evaluate with the **EMA** weights, not the live ones. Typically 10–20pp of success rate.
- If success is ~0, zero out the observation conditioning: if the loss barely changes, your
  FiLM is disconnected (this is what `test_lesson4.py::test_conditioning_actually_matters`
  catches).

## Vision BC: proprioception leakage

Proprio should be joint positions + velocities + last action. If you slice the state obs
carelessly and include the cube pose, your "vision" policy is really a state policy and will
look great for the wrong reason. Write down the exact indices you used.

## RECAP-lite: the KL sign, and the critic cold start

- KL is a penalty **added** to the loss you minimize. The spec writes it as subtracted from a
  reward-shaped objective — same thing, opposite convention. Backwards means you actively push
  away from the BC prior; symptom is success rate collapsing in the first 100 updates.
- BC gives you no value function. The first ~50 updates produce garbage advantages that will
  wreck the BC initialization before the critic is worth listening to. Freeze the actor for a
  critic warmup phase.

## Rendering is single-env and slow

MJX can't rasterize; `eval/visualize.py` steps the plain MuJoCo model for one env. Render 3
episodes, not 100. It's still the highest-information-per-minute debugging available — do it
after every lesson.
