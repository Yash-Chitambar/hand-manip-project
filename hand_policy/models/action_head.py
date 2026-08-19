"""★ YOU WRITE THIS -- Lesson 5 (second half) and reused in Lesson 6.

    ActionHead(feat_dim, proprio_dim, act_dim, hidden=(256,256))
        .forward(features, proprio) -> action mean (B, act_dim)

For Lesson 6 you need this same head to behave like a policy, so give it a learnable log_std
and the same `.distribution()/.act()/.evaluate()` surface as ActorCritic -- then RECAP-lite is
"load BC weights into the actor, add a critic, run PPO with a KL term" instead of a rewrite.

Design it once, use it twice. That is the whole point of Lesson 6 being short.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ActionHead(nn.Module):
    def __init__(self, feat_dim, proprio_dim, act_dim, hidden=(256, 256), init_log_std=-1.0):
        super().__init__()
        raise NotImplementedError

    def forward(self, features, proprio) -> torch.Tensor:
        raise NotImplementedError

    def distribution(self, features, proprio) -> torch.distributions.Normal:
        raise NotImplementedError
