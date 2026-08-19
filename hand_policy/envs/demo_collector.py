"""★ YOU WRITE THIS -- Lesson 3.

Goal: roll out the trained PPO expert, keep only good episodes, save to HDF5.

Layout to write (the diffusion/BC dataloaders in training/ assume exactly this):

    demos.hdf5
      /obs          (N_total, obs_dim)    float32   -- RAW obs, not normalized
      /actions      (N_total, act_dim)    float32
      /rewards      (N_total,)            float32
      /episode_ends (N_ep,)               int64     -- exclusive end index of each episode
      attrs: env_name, obs_dim, act_dim, num_episodes, success_rate, created

Storing flat arrays + episode_ends (rather than ragged per-episode groups) is what makes
sequence sampling for diffusion trivial: sample a start index, reject windows that straddle
an episode boundary.

Checkpoints (`pytest hand_policy/tests/test_lesson3.py`):
  1. Round-trip: save a synthetic dataset, load it, shapes and boundaries match.
  2. Replay: take one saved episode, reset the env to its start, apply the saved actions --
     the resulting obs should track the saved obs closely. (It will NOT match bit-for-bit
     unless you also save and restore the sim state + the target orientation. Understanding
     *why* is the real lesson: the policy is closed-loop, the replay is open-loop.)
  3. Action stats: mean/std per dim, and fraction of actions saturated at +/-1. If >50% are
     saturated your expert is bang-bang and diffusion will have a bad time.
"""

from __future__ import annotations

from ..config import DemoConfig


def collect(cfg: DemoConfig, env, policy) -> str:
    """TODO(lesson3): run episodes, filter, write HDF5. Return the output path.

    Suggested structure:
      - run the *batched* env, so 800 episodes takes one batched rollout, not 800 loops
      - track per-env success counts from info['metrics'] (find the success key in Lesson 1)
      - a stream is "done" when its episode ends; slice it out and keep it if successes >= min
      - stop when you have cfg.num_episodes kept episodes
    """
    raise NotImplementedError("Lesson 3: implement demo collection")


def collect_with_images(cfg: DemoConfig, env, policy) -> str:
    """TODO(lesson3, only if doing Phase C): same, plus /images/<camera> (N, H, W, 3) uint8.

    Rendering is 100-1000x slower than stepping, so: fewer episodes (cfg.render_num_episodes),
    render from the single-env path, and store uint8 with gzip chunking
    (chunks=(64, H, W, 3), compression='gzip', compression_opts=4). At 128x128x3x2 cameras,
    200 eps x 300 steps is ~5.9 GB raw -- compression and uint8 are not optional.
    """
    raise NotImplementedError("Lesson 3 (Phase C): implement image demo collection")


def load_demos(path: str) -> dict:
    """TODO(lesson3): load HDF5 into numpy arrays. Used by every downstream trainer."""
    raise NotImplementedError("Lesson 3: implement demo loading")
