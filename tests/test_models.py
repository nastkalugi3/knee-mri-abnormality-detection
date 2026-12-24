"""Shapes, masking and attention of the two networks (tiny random backbones)."""

import pytest
import torch

import knee2_model
import knee_model
from demo_synthetic import TINY_BACKBONE


@pytest.fixture(scope="module")
def mil():
    torch.manual_seed(0)
    return knee2_model.KneeMIL(TINY_BACKBONE, n_slots=5, dim=32, heads=4, res=64).eval()


def study(slots: int, k: int, px: int):
    torch.manual_seed(1)
    x = torch.randint(0, 255, (2, slots, k, 3, px, px), dtype=torch.uint8)
    return x, torch.ones(2, slots)


def test_first_model_ignores_the_pixels_of_a_missing_slot():
    torch.manual_seed(0)
    model = knee_model.KneeNet(TINY_BACKBONE, n_slots=3).eval()
    x, mask = study(3, 2, 64)
    mask[:, 1] = 0
    other = x.clone()
    other[:, 1] = 0
    with torch.no_grad():
        a, b = model(x, mask), model(other, mask)
    assert a.shape == (2, 12)
    torch.testing.assert_close(a, b)


def test_second_model_ignores_the_pixels_of_a_missing_slot(mil):
    x, mask = study(5, 2, 64)
    mask[0, 3] = 0
    other = x.clone()
    other[0, 3] = 255
    pos = torch.rand(2, 5, 2)
    with torch.no_grad():
        torch.testing.assert_close(mil(x, mask, pos), mil(other, mask, pos))


def test_attention_is_a_distribution_over_the_present_windows(mil):
    mask = torch.tensor([[1.0, 1, 0, 1, 1], [1, 0, 0, 0, 0]])
    features = torch.randn(2, 5, 2, mil.enc.num_features)
    with torch.no_grad():
        logits, attention = mil.head(features, mask, torch.rand(2, 5, 2), return_att=True)
    assert logits.shape == (2, 12) and attention.shape == (2, 10, 12)
    torch.testing.assert_close(attention.sum(1), torch.ones(2, 12))
    missing = mask.repeat_interleave(2, dim=1) == 0
    assert attention[missing].max() < 1e-6


def test_a_study_without_any_series_still_gets_finite_predictions(mil):
    x, mask = study(5, 2, 64)
    with torch.no_grad():
        logits = mil(x, torch.zeros_like(mask), torch.zeros(2, 5, 2))
    assert torch.isfinite(logits).all()


def test_the_bias_starts_from_the_label_frequencies():
    prior = [0.1 + 0.05 * i for i in range(12)]
    model = knee2_model.KneeMIL(TINY_BACKBONE, dim=32, heads=4, res=64, prior=prior)
    torch.testing.assert_close(torch.sigmoid(model.cls_b.detach()), torch.tensor(prior))


def test_augmentation_is_off_in_inference():
    x = torch.randint(0, 255, (4, 3, 64, 64), dtype=torch.uint8)
    first = knee2_model.gpu_views(x, 48, 2, aug=False)
    torch.testing.assert_close(first, knee2_model.gpu_views(x, 48, 2, aug=False))
    assert not torch.allclose(first, knee2_model.gpu_views(x, 48, 2, aug=True))
