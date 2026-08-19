"""Lesson 5: vision encoder + BC head."""

import pytest
import torch


def test_spatial_softmax_finds_the_peak():
    from hand_policy.models.vision_encoder import SpatialSoftmax

    H = W = 9
    ss = SpatialSoftmax(H, W, temperature=0.01)
    fmap = torch.full((1, 1, H, W), -10.0)
    fmap[0, 0, 2, 6] = 10.0  # row 2, col 6
    xy = ss(fmap).reshape(1, 1, 2)
    # coordinate grids in [-1, 1]: col 6 of 9 -> +0.5, row 2 of 9 -> -0.5
    assert xy.abs().max() <= 1.0 + 1e-4
    assert torch.allclose(xy.flatten(), torch.tensor([0.5, -0.5]), atol=0.15), \
        f"expected the (x, y) of the peak, got {xy.flatten().tolist()}"


def test_spatial_softmax_output_shape():
    from hand_policy.models.vision_encoder import SpatialSoftmax

    out = SpatialSoftmax(8, 8)(torch.randn(4, 32, 8, 8))
    assert out.shape == (4, 64)


@pytest.mark.slow
def test_encoder_is_frozen():
    from hand_policy.config import BCConfig
    from hand_policy.models.vision_encoder import VisionEncoder

    enc = VisionEncoder(BCConfig())
    frozen = [n for n, p in enc.named_parameters() if not p.requires_grad]
    assert frozen, "the pretrained backbone must have requires_grad=False"
    out = enc(torch.rand(2, len(BCConfig().cameras), 3, 126, 126))
    assert out.shape == (2, enc.out_dim)


def test_action_head_shapes():
    from hand_policy.models.action_head import ActionHead

    h = ActionHead(feat_dim=128, proprio_dim=40, act_dim=16)
    a = h(torch.randn(5, 128), torch.randn(5, 40))
    assert a.shape == (5, 16)
    d = h.distribution(torch.randn(5, 128), torch.randn(5, 40))
    assert d.sample().shape == (5, 16)
