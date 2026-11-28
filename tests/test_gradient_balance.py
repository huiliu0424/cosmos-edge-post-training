import pytest
import torch

from post_training.gradient_balance import contribution_scale


def test_cap_preserves_supervision_for_aligned_conflicting_and_orthogonal_gradients():
    supervised = torch.tensor([3., 4., 0.], dtype=torch.float64)
    for adversarial in (supervised*9, -supervised*9, torch.tensor([0., 0., 30.], dtype=torch.float64)):
        total = supervised+adversarial
        ratio = float(adversarial.norm()/supervised.norm())
        for ramp in (0., .005, .2, 1.):
            factor = contribution_scale(ratio, .2, ramp)
            controlled = (total-supervised)*factor+supervised
            torch.testing.assert_close(controlled-supervised, adversarial*factor)
            assert float((controlled-supervised).norm()/supervised.norm()) <= .2*ramp+1e-12


def test_control_preserves_small_gradients_and_rejects_nonfinite_values():
    assert contribution_scale(.01, .2, 1.) == 1.
    for value in (float('nan'), float('inf'), -1.):
        with pytest.raises(ValueError):
            contribution_scale(value, .2, 1.)
