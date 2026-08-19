# Which hand, which sim, and why it isn't the spec's Shadow Hand

## What the spec assumes

24-DoF Shadow Hand, ~80-dim observation, cube reorientation, MuJoCo Playground.

## What actually exists

MuJoCo Playground 0.2.0 ships these manipulation envs:

```
AlohaHandOver, AlohaSinglePegInsertion, PandaPickCube, PandaPickCubeOrientation,
PandaPickCubeCartesian, PandaOpenCabinet, PandaRobotiqPushCube,
LeapCubeReorient, LeapCubeRotateZAxis, AeroCubeRotateZAxis
```

There is no Shadow Hand. The in-hand reorientation task is on the **LEAP hand**: 16 actuated
DoF (4 fingers × 4 joints, no wrist), which is the same hand class DeXtreme used (Allegro) and
a good deal cheaper to control than Shadow's 24.

Measured on this install (`scripts/random_rollout.py`):

| | LeapCubeReorient |
|---|---|
| action | 16, continuous, `[-1, 1]` mapped to actuator ranges internally |
| `obs["state"]` | 57 — the actor's observation |
| `obs["privileged_state"]` | 128 — the critic's observation (asymmetric AC costs you nothing) |
| control rate | 20 Hz (`ctrl_dt` 0.05, `sim_dt` 0.01) |
| success | cube orientation error < **0.1 rad**, then the goal resamples |
| episode | 1000 steps, auto-reset, `info["truncation"]` marks the time limit |
| reward terms | orientation ×5, position ×0.5, hand_pose ×−0.5, action_rate/energy ×−0.001, termination ×−100, success +100 |
| domain randomizer | registered — `registry.get_domain_randomizer("LeapCubeReorient")` |

Note the success threshold: **0.1 rad**, not the 0.4 rad in the spec. 0.4 rad is OpenAI's
Shadow Hand number. Don't mix them when comparing to published results.

## Consequences for the project

- Everything downstream reads dims off the env, so nothing breaks. But you have a 16-dim action
  space, which makes the diffusion UNet cheaper and the "high-DoF is hard for L2 regression"
  argument slightly weaker than it would be at 24. Say so when you present the results.
- The spec's `n_groups=8` GroupNorm advice still works: 8 divides 16.
- Asymmetric actor-critic is free here — the env hands you a privileged channel already. Use
  it, and ablate it; "how much did asymmetry buy me" is a cheap extra result.

## If you want the actual Shadow Hand

| Option | DoF | Sim speed | Cost to you |
|---|---|---|---|
| **Stay on LEAP (recommended)** | 16 | MJX, thousands of envs on the 4090 | none |
| gymnasium-robotics `HandManipulateBlock` | 24 | CPU MuJoCo, ~100s envs | rewrite `mjx_vec_env.py` against a Gym vector API; PPO takes ~10× longer |
| Isaac Lab `Isaac-Repose-Cube-Shadow-v0` | 24 | fastest (4096+ envs) | ~15 GB install, Linux+NVIDIA only, its own API; good resume line, a weekend of setup |
| Port a Shadow MJCF into Playground | 24 | MJX | you'd be writing an env, not a policy — that's a different project |

Recommendation: **do the whole project on LEAP.** If you still want Shadow on your resume, port
Lesson 2 only (PPO) to Isaac Lab after Lesson 7, when you already know what a working run looks
like. Debugging a new hand and a new framework at the same time is how these projects die.

Start with `LeapCubeRotateZAxis` (single-axis spin) for Lessons 1–2, then switch the config to
`LeapCubeReorient`. The Z-axis task trains in a fraction of the time and will surface every
plumbing bug first.
