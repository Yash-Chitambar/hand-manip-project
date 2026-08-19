"""Central config. Every script takes a dataclass from here; nothing hardcodes hyperparameters.

Usage:
    from hand_policy.config import PPOConfig, EnvConfig
    cfg = PPOConfig()                       # defaults below
    cfg = PPOConfig(num_envs=1024, lr=1e-4) # override in code
CLI overrides are wired through `tyro` in the training scripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEMO_DIR = DATA_DIR / "demos"
RUN_DIR = ROOT / "runs"


# --------------------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------------------
@dataclass
class EnvConfig:
    """MuJoCo Playground manipulation env.

    MEASURED FACTS for `LeapCubeReorient` on this install (playground 0.0.x, mujoco 3.11) --
    verified by scripts/random_rollout.py, not copied from the spec:

        action_size      16          (LEAP hand: 4 fingers x 4 joints; NO wrist DoF)
        obs["state"]     (N, 57)     actor observation
        obs["privileged_state"] (N, 128)  critic observation -> asymmetric AC is free here
        metrics          reward/{action_rate, energy, hand_pose, joint_vel, orientation,
                                 position, success, termination},
                         success_count, steps_since_last_success
        info             truncation, step, last_act, motor_targets, goal_quat_dquat, ...
        sim_dt           0.01,  ctrl_dt 0.05  -> policy runs at 20 Hz
        success_threshold 0.1 rad (env's own; the spec's 0.4 rad is the OpenAI Shadow number)
        reward scales    orientation 5.0, position 0.5, hand_pose -0.5, termination -100,
                         success_reward 100

    This differs from the project spec, which assumes a 24-DoF Shadow Hand and a ~80-dim obs.
    Playground has no Shadow Hand env. Nothing downstream hardcodes dims -- they are read off
    the env -- but when you compare to OpenAI/DeXtreme numbers, remember it is a different,
    easier hand. See docs/ENV_CHOICES.md for the Shadow Hand options and what they cost.

    Task options:
      * "LeapCubeRotateZAxis"  -- single-axis spin. START HERE: trains far faster and catches
                                  every plumbing bug before you burn a night on the hard task.
      * "LeapCubeReorient"     -- full SO(3) reorientation, the real target.
    """

    env_name: str = "LeapCubeReorient"
    num_envs: int = 4096          # 4090: 4096-8192. Mac: 256 or you will wait forever.
    episode_length: int = 1000     # steps before truncation (playground default for this env)
    action_repeat: int = 1
    seed: int = 0

    # Domain randomization (Playground exposes a per-env randomizer; off by default so you
    # can get a policy working first, then measure how much DR costs you).
    domain_randomize: bool = False

    # Observation normalization (running mean/std). You implement this in envs/hand_env.py.
    normalize_obs: bool = True
    obs_clip: float = 5.0

    # Asymmetric actor-critic: critic sees the privileged obs channel if the env provides it
    # (Playground envs return a dict obs with "state" and "privileged_state" for these tasks).
    asymmetric: bool = True


# --------------------------------------------------------------------------------------
# Phase A -- PPO expert (Lesson 2)
# --------------------------------------------------------------------------------------
@dataclass
class PPOConfig:
    env: EnvConfig = field(default_factory=EnvConfig)

    hidden_sizes: tuple[int, ...] = (256, 256)
    activation: str = "elu"
    init_log_std: float = -0.5

    num_steps: int = 16            # rollout horizon between updates
    total_timesteps: int = 400_000_000
    num_minibatches: int = 4
    update_epochs: int = 5

    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = True
    vf_coef: float = 1.0
    ent_coef: float = 0.01
    ent_coef_final: float = 0.001
    max_grad_norm: float = 1.0
    target_kl: float | None = 0.02   # early-stop an update if KL blows past this

    device: str = "cuda"             # "cuda" on the 4090, "cpu"/"mps" on the Mac
    run_name: str = "ppo_expert"
    save_every: int = 100            # updates
    eval_every: int = 200


# --------------------------------------------------------------------------------------
# Lesson 3 -- demo collection
# --------------------------------------------------------------------------------------
@dataclass
class DemoConfig:
    checkpoint: str = str(RUN_DIR / "ppo_expert" / "best.pt")
    out_path: str = str(DEMO_DIR / "expert_state.hdf5")
    num_episodes: int = 800
    min_successes: int = 3          # keep an episode only if it hit the target this often
    max_steps: int = 400
    deterministic: bool = True      # use the Gaussian mean, not a sample

    # Phase C only: render RGB alongside state. Expensive -- do a separate, smaller pass.
    render: bool = False
    camera_names: tuple[str, ...] = ("front", "side")
    image_size: int = 128
    render_num_episodes: int = 200


# --------------------------------------------------------------------------------------
# Phase B -- Diffusion Policy (Lesson 4)
# --------------------------------------------------------------------------------------
@dataclass
class DiffusionConfig:
    demo_path: str = str(DEMO_DIR / "expert_state.hdf5")

    obs_horizon: int = 2            # condition on (o_{t-1}, o_t)
    pred_horizon: int = 16          # T_pred
    action_horizon: int = 8         # T_act executed per replan

    hidden_dim: int = 256
    down_dims: tuple[int, ...] = (256, 512, 1024)
    kernel_size: int = 5
    n_groups: int = 8               # must divide every channel count

    num_train_timesteps: int = 100
    num_inference_steps: int = 16   # DDIM
    beta_schedule: str = "squaredcos_cap_v2"
    prediction_type: str = "epsilon"

    batch_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 1e-6
    epochs: int = 300
    ema_decay: float = 0.999
    warmup_steps: int = 500

    device: str = "cuda"
    run_name: str = "diffusion_state"


# --------------------------------------------------------------------------------------
# Phase C -- vision BC (Lesson 5) and RL refinement (Lesson 6)
# --------------------------------------------------------------------------------------
@dataclass
class BCConfig:
    demo_path: str = str(DEMO_DIR / "expert_vision.hdf5")

    encoder: str = "dinov2_vits14"   # or "resnet18" if DINOv2 is too slow
    freeze_encoder: bool = True
    image_size: int = 128            # DINOv2 wants multiples of 14 -> 126 or 224
    cameras: tuple[str, ...] = ("front", "side")
    spatial_softmax_temp: float = 1.0
    num_keypoints: int = 32          # channels kept after 1x1 proj, before spatial softmax

    head_hidden: tuple[int, ...] = (256, 256)
    batch_size: int = 128
    lr: float = 1e-4
    epochs: int = 150
    precompute_features: bool = True  # cache frozen-encoder features -> 10-50x faster epochs

    device: str = "cuda"
    run_name: str = "bc_vision"


@dataclass
class BCRLConfig:
    ppo: PPOConfig = field(default_factory=lambda: PPOConfig(lr=1e-4, total_timesteps=100_000_000))
    bc_checkpoint: str = str(RUN_DIR / "bc_vision" / "best.pt")
    kl_coef: float = 0.1            # beta; anneal down if improvement stalls
    kl_target: float | None = None  # set to auto-tune beta instead of a fixed value
    run_name: str = "bc_rl_recap"


# --------------------------------------------------------------------------------------
# Eval (Lesson 7)
# --------------------------------------------------------------------------------------
@dataclass
class EvalConfig:
    num_episodes: int = 100
    seeds: tuple[int, ...] = (0, 1, 2)
    success_threshold_rad: float = 0.4   # rotation error counting as a success
    max_steps: int = 400
    deterministic: bool = True
    video_episodes: int = 3
    out_dir: str = str(RUN_DIR / "eval")
