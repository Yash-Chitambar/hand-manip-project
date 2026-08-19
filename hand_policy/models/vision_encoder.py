"""★ YOU WRITE THIS -- Lesson 5 (first half).

Frozen DINOv2 (or ResNet-18) -> spatial softmax keypoints -> flat feature vector.

    VisionEncoder(cfg).forward(images) : (B, n_cam, 3, H, W) -> (B, n_cam * n_keypoints * 2)

Steps:
  1. Load: `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`. Freeze it and call
     `.eval()` -- freezing params is not enough, BatchNorm/dropout still drift in train mode.
     (DINOv2 is LayerNorm-only so it matters less here, but ResNet-18 will bite you.)
  2. Patch tokens, not CLS: `feats = model.forward_features(x)['x_norm_patchtokens']`
     -> (B, N_patches, D) where N_patches = (H/14)*(W/14). Reshape to (B, D, h, w).
     H and W MUST be multiples of 14. 126 or 224, not 128.
  3. 1x1 conv D -> num_keypoints (this part is trainable) to keep the softmax cheap.
  4. Spatial softmax over (h, w) per channel, then expected (x, y) with coordinate grids in
     [-1, 1]. Output (B, num_keypoints*2).
  5. Normalize images with the encoder's expected mean/std (ImageNet stats for DINOv2).

Why spatial softmax: it turns "what is in the image" into "where is it", which is what a
manipulation action head actually needs. Global average pooling throws the location away.

Performance note: the frozen encoder is the training bottleneck. With
`BCConfig.precompute_features=True` you run the encoder ONCE over the dataset and cache the
keypoints -- but then the 1x1 conv can't be trained. Decide which you want and say why in
NOTES.md. (Hint: cache the *patch tokens*, not the keypoints, and you get both.)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SpatialSoftmax(nn.Module):
    def __init__(self, height: int, width: int, temperature: float = 1.0):
        super().__init__()
        raise NotImplementedError

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, C*2)"""
        raise NotImplementedError


class VisionEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError

    @property
    def out_dim(self) -> int:
        raise NotImplementedError

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
