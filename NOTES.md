# Lab notebook

One place for the numbers and the "why". Fill it in as you go — the questions below are the
ones the project is actually asking, and the ones you'll want answers to later.

## Lesson 1 — environment

- [ ] Obs layout: which indices are joint pos / joint vel / cube pose / goal / last action?
      (Read `mujoco_playground/_src/manipulation/leap_hand/reorient.py::_get_obs`.)
- [ ] What's in the 128-dim `privileged_state` that isn't in the 57-dim `state`?
- [ ] Does the policy output get rescaled by the env, by my wrapper, or both? (Only one.)
- [ ] Reward term magnitudes at step 0 with random actions — which dominates?
- [ ] Did normalization actually change the obs scale meaningfully? Numbers:

## Lesson 2 — PPO

- [ ] Steps to first non-zero success rate:
- [ ] Final success rate / avg consecutive rotations:
- [ ] Wall-clock, and env steps/sec at `num_envs=`:
- [ ] Explained variance at convergence:
- [ ] Asymmetric vs symmetric critic — measured difference:
- [ ] What did the learned gait look like? (Watch the video. Describe it.)

## Lesson 3 — demos

- [ ] Episodes kept / attempted, and the filter threshold used:
- [ ] Action distribution: mean, std, % saturated at ±1:
- [ ] Why doesn't open-loop replay reproduce the trajectory exactly?

## Lesson 4 — diffusion

- [ ] Success rate vs PPO expert (target: 60–80% of it):
- [ ] EMA vs non-EMA:
- [ ] Inference steps vs success rate (8 / 16 / 32 / 100):
- [ ] Action smoothness (RMS jerk) vs PPO:
- [ ] Where does it fail that PPO doesn't?

## Lesson 5 — vision BC

- [ ] Success rate (expect 30–50% of expert):
- [ ] Exact proprio indices used:
- [ ] DINOv2 vs ResNet-18, if tried:
- [ ] Evidence of mode-averaging in the failure videos?

## Lesson 6 — RECAP-lite

- [ ] β sweep {0.03, 0.1, 0.3}: success rate and KL-to-BC for each:
- [ ] pp recovered of the BC→expert gap:
- [ ] What happened with β=0 (no KL)? How fast did it forget?
- [ ] Critic warmup: with vs without:

## Lesson 7 — the table

| Method | Success rate | Avg consecutive rotations | Train time | Obs |
|---|---|---|---|---|
| PPO expert (state) | | | | state |
| Diffusion (state) | | | | state |
| BC (vision) | | | | RGB + proprio |
| BC + RL (vision) | | | | RGB + proprio |

## The two claims I should be able to defend

1. Diffusion vs BC on the same demos — what does modeling a multimodal action distribution buy
   on a contact-rich task, and why?
2. RL refinement recovered ___ pp of the BC→expert gap, at a KL of ___ from the prior. What
   does the β trade-off curve look like, and what does that say about RECAP at scale?

## Open questions / things I got wrong

(Write these down as they happen. This section is the most valuable part of the file.)
