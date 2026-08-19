"""★ YOU WRITE THIS -- Lesson 6. RECAP-lite: BC init + PPO + KL penalty to the BC prior.

Run:  python -m hand_policy.training.train_bc_rl --kl-coef 0.1

Recipe:
  1. Load the BC policy twice: `pi_bc` (frozen, eval mode, requires_grad=False) and `pi_rl`
     (trainable, initialized from the same weights). Add a fresh critic -- BC gave you no value
     function, so the first ~50 updates are mostly critic warmup. Consider freezing the actor
     for those updates; if you don't, the garbage early advantages will wreck the BC prior
     before the critic is worth listening to. This is the most important practical detail in
     the whole lesson.
  2. Loss:  total = ppo_surrogate + vf_coef*value_loss - ent_coef*entropy + beta*KL(pi_rl||pi_bc)
     Analytic Gaussian KL (both policies are diagonal Normal):
        KL = sum_d [ log(sig_bc/sig_rl) + (sig_rl^2 + (mu_rl-mu_bc)^2)/(2 sig_bc^2) - 0.5 ]
     Note the sign: KL is a *penalty*, so it is ADDED to a loss you minimize. The spec writes
     it as a subtraction from a reward-shaped objective -- same thing, opposite convention.
     Get this backwards and you actively push away from the BC prior; symptom is success rate
     falling off a cliff in the first 100 updates.
  3. Log every update: success rate, mean KL to BC, entropy, and the fraction of the batch
     where the KL term dominates the surrogate. You want KL rising slowly and monotonically.
  4. Sweep beta in {0.03, 0.1, 0.3} and plot success-rate-vs-KL. That plot is the deliverable
     for this lesson -- it is the concrete version of "how much do demonstrations buy you".

Expected: +15-30pp over BC-only, still short of the pure PPO expert.
"""

from __future__ import annotations

import torch

from ..config import BCRLConfig


def gaussian_kl(mu_p, log_std_p, mu_q, log_std_q) -> torch.Tensor:
    """TODO(lesson6): KL(N(mu_p, sig_p) || N(mu_q, sig_q)), summed over action dims -> (B,).
    Unit-test it against torch.distributions.kl_divergence before using it."""
    raise NotImplementedError


def train(cfg: BCRLConfig) -> None:
    raise NotImplementedError


def main() -> None:
    import tyro

    train(tyro.cli(BCRLConfig))


if __name__ == "__main__":
    main()
