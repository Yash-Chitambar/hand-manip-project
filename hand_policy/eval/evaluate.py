"""Policy-agnostic evaluation harness. PROVIDED -- you shouldn't need to change much here.

Every method in the comparison table plugs in through one interface:

    policy(obs: Tensor(N, obs_dim)) -> Tensor(N, act_dim)

so a PPO actor, a diffusion policy with receding-horizon replanning, and a vision BC head can
all be scored by the same code and the numbers are actually comparable. Wrap chunked policies
with `ChunkedPolicy` below so the replanning cadence is explicit and logged, not hidden.

    python -m hand_policy.eval.evaluate --help
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..config import EnvConfig, EvalConfig


class RandomPolicy:
    def __init__(self, act_dim: int, device: str = "cpu"):
        self.act_dim, self.device = act_dim, device

    def __call__(self, obs):
        return torch.rand((obs.shape[0], self.act_dim), device=self.device) * 2 - 1


class ChunkedPolicy:
    """Wrap an action-chunk predictor (diffusion / ACT) for step-by-step evaluation.

    inner(obs_history) -> (N, T_act, act_dim); we execute those T_act steps, then replan.
    Keeps its own obs history of length obs_horizon.
    """

    def __init__(self, inner, obs_horizon: int, action_horizon: int):
        self.inner, self.obs_horizon, self.action_horizon = inner, obs_horizon, action_horizon
        self._queue: list[torch.Tensor] = []
        self._hist: list[torch.Tensor] = []
        self.replans = 0

    def reset(self):
        self._queue, self._hist, self.replans = [], [], 0

    def __call__(self, obs):
        self._hist.append(obs)
        self._hist = self._hist[-self.obs_horizon :]
        if not self._queue:
            hist = self._hist
            while len(hist) < self.obs_horizon:
                hist = [hist[0]] + hist
            chunk = self.inner(torch.stack(hist, dim=1))  # (N, T_act, act_dim)
            self._queue = list(chunk.unbind(dim=1))[: self.action_horizon]
            self.replans += 1
        return self._queue.pop(0)


def _metric_key(metrics: dict, *candidates: str) -> str | None:
    """Exact match first, then substring. For LeapCubeReorient the right key is
    `success_count` (cumulative successes this episode); `reward/success` is the *reward term*,
    which is scaled and would silently give you a different number."""
    for c in candidates:
        if c in metrics:
            return c
    for c in candidates:
        for k in metrics:
            if c in k.lower():
                return k
    return None


@torch.no_grad()
def evaluate(env, policy, cfg: EvalConfig, label: str = "policy") -> dict:
    """Run cfg.num_episodes episodes (batched) and return a metrics dict.

    Works with either MJXVecEnv (raw) or HandEnv (normalized) -- both return the same dict.
    Success is read off the env's own metrics; we locate the key by name so this keeps working
    if you switch tasks. Check what it picked (it is printed) before trusting a number.
    """
    if hasattr(policy, "reset"):
        policy.reset()

    out = env.reset(seed=cfg.seeds[0])
    n = out["obs"].shape[0]
    metrics0 = out["info"]["metrics"]
    success_key = _metric_key(metrics0, "success_count", "success", "solved", "goal_reached")
    if success_key is None:
        print(f"[warn] no success-like metric found in {list(metrics0)}; "
              f"success rate will be reported as NaN")

    ep_return = torch.zeros(n, device=out["obs"].device)
    ep_len = torch.zeros(n, device=out["obs"].device)
    ep_success = torch.zeros(n, device=out["obs"].device)

    returns, lengths, successes, consecutive = [], [], [], []
    t0 = time.time()
    steps = 0
    while len(returns) < cfg.num_episodes and steps < cfg.max_steps * 20:
        action = policy(out["obs"])
        out = env.step(action)
        steps += 1
        ep_return += out["reward"]
        ep_len += 1
        if success_key is not None:
            m = out["info"]["metrics"][success_key]
            # success_count is cumulative within an episode -> take it, don't sum it
            ep_success = m if success_key == "success_count" else ep_success + m

        done = out["done"] > 0.5
        if done.any():
            idx = done.nonzero(as_tuple=True)[0]
            returns += ep_return[idx].tolist()
            lengths += ep_len[idx].tolist()
            successes += (ep_success[idx] > 0).float().tolist()
            consecutive += ep_success[idx].tolist()
            ep_return[idx] = 0
            ep_len[idx] = 0
            ep_success[idx] = 0

    res = {
        "label": label,
        "episodes": len(returns),
        "success_rate": float(np.mean(successes)) if successes else float("nan"),
        "avg_consecutive_rotations": float(np.mean(consecutive)) if consecutive else float("nan"),
        "mean_return": float(np.mean(returns)) if returns else float("nan"),
        "mean_ep_len": float(np.mean(lengths)) if lengths else float("nan"),
        "success_metric_key": success_key,
        "wall_time_s": round(time.time() - t0, 1),
    }
    if isinstance(policy, ChunkedPolicy):
        res["replans"] = policy.replans
    return res


def action_smoothness(actions: np.ndarray, dt: float = 0.02) -> dict:
    """Jerk / smoothness stats for the ablation table (Lesson 7). actions: (T, act_dim)."""
    vel = np.diff(actions, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    return {
        "mean_abs_vel": float(np.abs(vel).mean()),
        "mean_abs_acc": float(np.abs(acc).mean()),
        "mean_abs_jerk": float(np.abs(jerk).mean()),
        "rms_jerk": float(np.sqrt((jerk**2).mean())),
    }


def save_results(results: list[dict], cfg: EvalConfig, name: str = "results") -> Path:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.json"
    p.write_text(json.dumps({"config": asdict(cfg), "results": results}, indent=2))
    print(f"[eval] wrote {p}")
    return p


def markdown_table(results: list[dict]) -> str:
    cols = ["label", "success_rate", "avg_consecutive_rotations", "mean_return", "mean_ep_len"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        lines.append("| " + " | ".join(
            f"{r.get(c):.3f}" if isinstance(r.get(c), float) else str(r.get(c)) for c in cols
        ) + " |")
    return "\n".join(lines)


def main() -> None:
    import tyro

    from ..envs.mjx_vec_env import MJXVecEnv

    @tyro.conf.configure()
    def run(env: EnvConfig, eval_cfg: EvalConfig, device: str = "cpu"):
        venv = MJXVecEnv(env.env_name, num_envs=min(env.num_envs, 64), seed=env.seed,
                         episode_length=env.episode_length, device=device)
        print(venv.describe())
        res = evaluate(venv, RandomPolicy(venv.act_dim, device), eval_cfg, "random")
        print(markdown_table([res]))
        save_results([res], eval_cfg, "random_baseline")

    tyro.cli(run)


if __name__ == "__main__":
    main()
