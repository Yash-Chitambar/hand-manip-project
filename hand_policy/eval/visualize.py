"""Render policy rollouts to mp4. PROVIDED.

    python -m hand_policy.eval.visualize                 # random actions, sanity check
    python -m hand_policy.eval.visualize --checkpoint ...

Rendering uses the *unwrapped, single-env* MuJoCo model (MJX cannot rasterize), so it is slow:
a few hundred frames takes tens of seconds. That is expected -- render 3 episodes, not 100.
Watching rollouts is the highest-information-per-minute debugging you have on this project.
Do it after every lesson.
"""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np

from ..config import RUN_DIR


def rollout_frames(env_name: str, policy=None, steps: int = 300, seed: int = 0,
                   camera: str | None = None, width: int = 480, height: int = 480,
                   render_every: int = 2) -> list[np.ndarray]:
    from mujoco_playground import registry

    env = registry.load(env_name)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    state = reset(jax.random.PRNGKey(seed))
    key = jax.random.PRNGKey(seed + 1)

    traj, rewards = [state], []
    for t in range(steps):
        if policy is None:
            key, sub = jax.random.split(key)
            action = jax.random.uniform(sub, (env.action_size,), minval=-1.0, maxval=1.0)
        else:
            action = policy(state.obs)
        state = step(state, action)
        rewards.append(float(state.reward))
        if t % render_every == 0:
            traj.append(state)
        if state.done:
            break
    print(f"[viz] {len(rewards)} steps, mean reward {np.mean(rewards):.4f}")
    return env.render([s.data for s in traj], camera=camera, width=width, height=height)


def write_video(frames, path: str | Path, fps: int = 30) -> Path:
    import imageio.v3 as iio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.asarray(frames), fps=fps, codec="libx264")
    print(f"[viz] wrote {path} ({len(frames)} frames)")
    return path


def main() -> None:
    import tyro

    def run(env_name: str = "LeapCubeReorient", steps: int = 200, seed: int = 0,
            out: str = str(Path(RUN_DIR) / "viz" / "random.mp4")):
        write_video(rollout_frames(env_name, None, steps, seed), out)

    tyro.cli(run)


if __name__ == "__main__":
    main()
