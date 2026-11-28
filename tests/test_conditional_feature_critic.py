import torch

from post_training.conditional_critic import ConditionalFeatureCritic
from post_training.wasserstein import (
    Condition, critic_loss, generator_loss, frozen_parameters,
)


def inputs():
    torch.manual_seed(23)
    critic = ConditionalFeatureCritic([3], hidden=16, heads=4, layers=2,
                                     spatial_grid=2, frames=4, initial_width=8)
    real = torch.randn(2, 6, 4, 8, 8, requires_grad=True)
    fake = torch.randn_like(real, requires_grad=True)
    c = Condition(torch.randn(2, 16, requires_grad=True),
                  torch.eye(10)[:2].requires_grad_(True),
                  torch.randn(2, 8, 10, requires_grad=True))
    return critic, real, fake, c


def test_gp_double_backward_and_condition_isolation():
    critic, real, fake, c = inputs()
    loss, metrics = critic_loss(critic, real, fake, c, torch.full((2, 1, 1, 1, 1), .4))
    loss.backward()
    assert torch.isfinite(loss) and metrics['gp_norm'] > 0
    assert real.grad is None and fake.grad is None
    assert all(v.grad is None for v in (c.start, c.text, c.actions))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in critic.parameters())
    for block in critic.blocks:
        assert block.cross_attention.q.weight.grad.abs().sum() > 0


def test_frozen_critic_preserves_every_chunk_input_gradient():
    critic, real, fake, c = inputs()
    with frozen_parameters(critic):
        generator_loss(critic, fake, c).backward()
    assert all(p.grad is None for p in critic.parameters())
    assert all(v.grad is None for v in (c.start, c.text, c.actions))
    assert torch.isfinite(fake.grad).all()
    assert all(v.abs().sum() > 0 for v in fake.grad.chunk(4, dim=2))
    assert all(p.requires_grad for p in critic.parameters())


def test_ordered_conditions_change_gap_and_input_gradient():
    critic, real, fake, c = inputs()
    c = c.detached()
    wrong = Condition(c.start, c.text, c.actions.flip(1))
    gap = critic(real, c)-critic(fake, c)
    wrong_gap = critic(real, wrong)-critic(fake, wrong)
    assert not torch.allclose(gap, wrong_gap, atol=1e-7, rtol=1e-6)
    g, = torch.autograd.grad(critic(fake, c).sum(), fake)
    other, = torch.autograd.grad(critic(fake, wrong).sum(), fake)
    assert (g-other).norm() > 0
    assert not torch.allclose(critic(real, c), critic(real.flip(2), c), atol=1e-7, rtol=1e-6)


def test_action_mask_preserves_time_order_and_global_initial_condition():
    critic, *_ = inputs()
    mask = critic.condition_mask.reshape(2, 4, 4, 11)
    assert mask[..., :3].all()
    for t in range(4):
        assert mask[:, t, :, 3+2*t:3+2*t+2].all()
        assert (mask[:, t, :, 3:].sum(-1) == 2).all()
