"""Conditional attention with independently calibrated RMS Wasserstein control."""
import torch

from .contracts import RECIPE
from .feature_engine import FeatureEngine
from .conditional_critic import ConditionalFeatureCritic
from .wasserstein import Condition


class ConditionalFeatureEngine(FeatureEngine):
    def build_critic(self, widths):
        return ConditionalFeatureCritic(widths, **RECIPE['critic_config'])

    def diagnose(self, real, fake, c, label):
        # Conditions are fixed when corrupting RGB, before the temporal encoder.
        # Changing already encoded tokens is a different intervention.
        wrong = Condition(c.start, c.text, c.actions.flip(1)).detached()
        with torch.no_grad():
            r, f = self.critic(real, c), self.critic(fake, c)
            gap = r-f
            wrong_gap = self.critic(real, wrong)-self.critic(fake, wrong)
            row = dict(label=label, matched_gap=float(gap.mean()/self.score_scale),
                       reversed_action_gap=float(wrong_gap.mean()/self.score_scale),
                       action_gap_change=float((gap-wrong_gap).abs().mean()/self.score_scale),
                       action_gap_relative_change=float((gap-wrong_gap).abs().mean()/gap.abs().mean().clamp_min(1e-12)),
                       actions_distinct=bool(torch.any(c.actions != wrong.actions)),
                       semantic_action_order_admitted=False)
            rgb = self.diagnostic_rgb
            order = torch.arange(64, device=rgb.device).reshape(4, 16).flip(0).flatten()
            for name, value in (
                ('reverse', rgb.flip(2)),
                ('chunk_reverse', rgb.index_select(2, order)),
                ('repeat', rgb[:, :, :1].expand_as(rgb)),
            ):
                with self.timed('rgb_condition_diagnostics'):
                    feature = self.normalized(self.features.encode(value))
                    row[name+'_rgb_score_drop'] = float((r-self.critic(feature, c)).mean()/self.score_scale)
        with torch.enable_grad():
            z = fake.detach().requires_grad_(True)
            g, = torch.autograd.grad(self.critic(z, c).sum()/self.score_scale, z)
            other, = torch.autograd.grad(self.critic(z, wrong).sum()/self.score_scale, z)
        row.update(action_input_gradient_relative_change=float((g-other).norm()/g.norm().clamp_min(1e-30)),
                   feature_gradient_per_chunk=[float(v.norm()) for v in g.chunk(4, dim=2)])
        self.emit('critic_sensitivity', row)

    def checkpoint_state(self):
        return dict(super().checkpoint_state(), critic_type='conditional_cross_attention',
                    critic_config=dict(RECIPE['critic_config']))

    def load_checkpoint_state(self, state):
        if state['critic_type'] != 'conditional_cross_attention' or state['critic_config'] != RECIPE['critic_config']:
            raise RuntimeError('Conditional critic architecture changed across restore')
        super().load_checkpoint_state(state)
