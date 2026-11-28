"""SR-4 FM and conditional W1 on frozen full-window video representations."""
import json
import math
from collections import OrderedDict
import time
import numpy as np
import torch
import torch.distributed as dist

from .contracts import ARM, ROOT, LOCAL_BLOCKS, SPAN, RECIPE, WORLD_SIZE
from .data import seed_for
from .engine import local, preserve_rng
from .parallel import release_parameters
from .supervised import SupervisedEngine, supervised_loss
from .wasserstein import Condition, block_latent, critic_block_actions, generator_loss, frozen_parameters, critic_loss
from .wasserstein_engine import WassersteinEngine, parameter_gradient_norm
from .feature_critic import FeatureCritic
from .video_features import VideoFeatures


class FeatureEngine(WassersteinEngine):
    def __init__(self, model, emit):
        SupervisedEngine.__init__(self, model, emit)
        if SPAN != 4 or LOCAL_BLOCKS != 4:
            raise ValueError('This experiment requires one complete SR-4 window per rank')
        with preserve_rng():
            self.features = VideoFeatures(model, json.loads((ROOT/'02.json').read_text()), ARM == 'dual', checkpointing=self.tuning.get('feature_checkpointing', True))
            self.features.timed = self.timed
            torch.manual_seed(42)
            self.critic = self.build_critic(self.features.widths).cuda().float()
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-4, betas=(0., .9))
        self.critic_steps = self.critic_warmup_steps = 0
        self.mean = torch.zeros(1, 2*sum(self.features.widths), 1, 1, 1, device='cuda')
        self.std = torch.ones_like(self.mean)
        self.weight = 0.
        self.decoder_checked = False
        self.initial_cache = OrderedDict()
        self.score_scale = math.sqrt(2*sum(self.features.widths)*32*16*16) if RECIPE.get("rms_feature_metric") else 1.
        self.balance_ema = None
        self.last_boundary_rgb = None
        emit('wasserstein_initializer', dict(objective='FM_plus_conditional_feature_W1',
            frozen_encoders=self.features.identities, widths=self.features.widths,
            critic_parameters=sum(p.numel() for p in self.critic.parameters()),
            frames=64, views=2, chunks=4, boundary_gradient='detached',
            video_windows=[dict(start=i, frames=16) for i in range(0, 49, 8)] if ARM == 'dual' else [],
            feature_fusion='standardized per channel; overlapping tubelets averaged at their original times',
            gradient_execution='staged exact VJP; final denoise of every chunk'))

    def build_critic(self, widths):
        return FeatureCritic(widths, action_interaction=RECIPE.get("action_interaction", False))

    def critic_objective(self, real, fake, condition, alpha):
        # q = standardized_features / sqrt(D), F(q) = D_raw(sqrt(D)*q)/sqrt(D).
        # Thus grad_q F == grad_z D_raw: GP below targets the RMS metric exactly.
        return critic_loss(self.critic, real, fake, condition, alpha,
                           score_scale=self.score_scale, gp_weight=RECIPE.get('gp_weight', 10.))

    def generator_objective(self, fake, condition):
        return generator_loss(self.critic, fake, condition) / self.score_scale

    def boundary(self, prepared, generated):
        if not self.tuning.get('reuse_boundary_rgb'):
            return super().boundary(prepared, generated)
        with torch.no_grad(), self.timed('decode_boundary'):
            shape = prepared['clean'].x0_tokens_vision[0].shape
            z = block_latent(generated.detach()[:prepared['size']], shape)
            rgb = self.features.decode(z)
            self.last_boundary_rgb = ((rgb.float()[:, :, 1:] + 1.)/2.).clamp(0., 1.)
            last = rgb[0, :, -1].float()
            if last.min().item() < 0:
                last = (last + 1.)/2.
            return last.clamp(0., 1.).mul(255.).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    def batch(self, phase, iteration, *, backward):
        rank = dist.get_rank()
        losses, rows = [], []
        windows = list(self.windows(phase, iteration))
        if len(windows) != 1:
            raise RuntimeError('One window per rank required')
        episode, start, number, raw, boundary = windows[0]
        initial = boundary.copy()
        blocks, actions, decoded = [], [], []
        for k in range(4):
            batch = self.source.batch(boundary, raw, start+k)
            p = self.prepare(batch, seed_for('generate', phase, iteration, rank, number, k))
            generated = self.generate(p, gradients=backward)
            z = block_latent(generated[:p['size']], p['clean'].x0_tokens_vision[0].shape)
            if not self.decoder_checked:
                with torch.no_grad():
                    reference = self.model.decode(z.detach())
                    decoder_value = self.features.decode(z.detach())
                    torch.testing.assert_close(reference, decoder_value, rtol=0, atol=0)
                self.decoder_checked = True
                self.emit('decoder_parity', dict(status='passed', exact=True))
            actions.append(critic_block_actions(batch))
            target_batch = self.source.supervised_batch(boundary, episode, raw, start+k)
            with torch.no_grad(), self.timed('target_vae'):
                clean = self.model.get_data_and_condition(target_batch)
                target = p['references'][0].detach().clone()
                target[:p['size']] = clean.x0_tokens_vision[0].flatten()
                mask = p['masks'][0].bool()
                torch.testing.assert_close(target[mask], p['references'][0][mask], rtol=1e-5, atol=1e-5)
            p['clean'] = clean
            sigma, epsilon, noisy = self.noised(p, target, seed_for('score', phase, iteration, rank, number, k))
            if backward:
                with self.timed('supervised_forward'):
                    prediction = self.velocity(p, self.model.net, noisy, sigma)
                    loss = supervised_loss(prediction, epsilon, target, p['future'])
                with self.timed('supervised_backward'):
                    (loss / 4).backward()
                losses.append(loss.detach())
                if phase == 'student' and iteration == 0 and RECIPE.get('record_parity_gradients'):
                    def save_gradient(g, slot=k):
                        from pathlib import Path
                        import os
                        path = Path(os.environ['JOINT_ABLATION_OUTPUT_ROOT'])/'runtime_evidence'
                        torch.save(g.detach().cpu(), path/f'input_gradient_{rank:02d}_{slot:02d}.pt')
                    generated.register_hook(save_gradient)
                if phase == 'student' and iteration < 20:
                    generated.register_hook(lambda g, slot=k: self.emit('output_gradient', dict(
                        step=iteration, block=slot, window=0, norm=float(g.float().norm()),
                        finite=bool(torch.isfinite(g).all()))))
            blocks.append(z)
            rows.append(dict(episode=episode, start=start, block=k, sigma=sigma))
            self.last_boundary_rgb = None
            boundary = self.boundary(p, generated) if k < 3 else None
            decoded.append(self.last_boundary_rgb)
        with self.timed('frozen_video_features'):
            self.features.cached_rgb = decoded if self.tuning.get("reuse_boundary_rgb") else None
            fake = self.features.generated(blocks)
            gt = self.source.cache[episode]
            rgb = np.concatenate((gt['front_post'][16*start:16*start+64],
                                  gt['wrist_post'][16*start:16*start+64]), axis=2)
            rgb = torch.from_numpy(np.ascontiguousarray(rgb)).permute(3, 0, 1, 2)[None].cuda().float()/255.
            initial = torch.from_numpy(initial).permute(2, 0, 1)[None, :, None].cuda().float()/255.
            with torch.no_grad():
                with self.timed("real_video_encode"):
                    real = self.features.encode(rgb)
                self.diagnostic_rgb = rgb.detach()
                # The condition uses only the initial observation; no future
                # frame may leak into this feature, including in later chunks.
                key = (episode, start)
                cached = self.tuning.get('cache_initial_features') and key in self.initial_cache
                with self.timed('initial_observation_encode'):
                    if cached:
                        start_features = self.initial_cache[key]
                        self.initial_cache.move_to_end(key)
                    else:
                        start_features = torch.cat([self.features.encode_part(
                            initial[:, :, :, :, v*256:(v+1)*256].expand(-1, -1, 64, -1, -1), 0
                            ).mean((2, 3, 4)) for v in range(2)], dim=1)
                        if self.tuning.get('cache_initial_features'):
                            self.initial_cache[key] = start_features.detach()
                            if len(self.initial_cache) > 4096:
                                self.initial_cache.popitem(last=False)

        from dreamrl_cosmos3.constants import LIBERO_SPATIAL_TASK_ID_INSTRUCTIONS
        task = list(LIBERO_SPATIAL_TASK_ID_INSTRUCTIONS).index(raw['task_name'])
        text = torch.nn.functional.one_hot(torch.tensor([task], device='cuda'), 10).float()
        c = Condition(start_features, text, torch.cat(actions)[None]).detached()
        return self.normalized(real), self.normalized(fake), c, torch.stack(losses).mean() if losses else None, rows

    def diagnose(self, real, fake, c, label):
        with torch.no_grad():
            matched = self.critic(real, c) - self.critic(fake, c)
            altered = Condition(c.start, c.text, c.actions.flip(1))
            mismatch = self.critic(real, altered) - self.critic(fake, altered)
            action_gap_change = float((matched-mismatch).abs().mean()/self.score_scale)
            self.emit('critic_sensitivity', dict(label=label,
                matched_gap=float(matched.mean()/self.score_scale),
                reversed_action_gap=float(mismatch.mean()/self.score_scale),
                action_gap_change=action_gap_change,
                semantic_action_order_admitted=False))
        if not math.isfinite(action_gap_change) or action_gap_change <= 1e-9:
            raise RuntimeError('Condition changes do not affect the real/fake gap')

    def warmup(self):
        with preserve_rng():
            count_batches = int(RECIPE['calibration_global_windows']) // WORLD_SIZE
            if count_batches * WORLD_SIZE != RECIPE['calibration_global_windows']:
                raise RuntimeError('Invalid calibration sample count')
            cached, sums, squares, count = [], None, None, 0
            for index in range(count_batches):
                r, f, c, _, _ = self.batch('w_calibration', index, backward=False)
                values = r.double()
                s, q = values.sum((0, 2, 3, 4)), values.square().sum((0, 2, 3, 4))
                sums = s if sums is None else sums+s
                squares = q if squares is None else squares+q
                count += r.numel()//r.shape[1]
                cached.append((r.cpu(), f.cpu(), Condition(c.start.cpu(), c.text.cpu(), c.actions.cpu())))
                self.emit('feature_calibration_progress', dict(batch=index+1, total=count_batches))
            count = torch.tensor(float(count), device='cuda', dtype=torch.float64)
            for value in (sums, squares, count):
                dist.all_reduce(value)
            self.mean = (sums/count).float().view_as(self.mean)
            self.std = (squares/count-(sums/count).square()).clamp_min(1e-6).sqrt().float().view_as(self.std)
            for index in range(int(RECIPE['critic_warmup_steps'])):
                r, f, c = cached[index % count_batches]
                c = Condition(c.start.cuda(), c.text.cuda(), c.actions.cuda())
                self.critic_update(self.normalized(r.cuda()), self.normalized(f.cuda()), c,
                    seed_for('w_warmup', index, dist.get_rank()))
            self.critic_warmup_steps = self.critic_steps
            del cached, values, r, f
            norms = []
            for index in range(count_batches):
                self.student_optimizer.zero_grad(set_to_none=True)
                r, f, c, _, _ = self.batch('w_weight', index, backward=True)
                fm = parameter_gradient_norm(self.model.net)
                self.student_optimizer.zero_grad(set_to_none=True)
                with frozen_parameters(self.critic):
                    self.generator_objective(f, c).backward()
                w = parameter_gradient_norm(self.model.net)
                if not torch.isfinite(fm+w) or min(float(fm), float(w)) <= 0:
                    raise RuntimeError('Invalid feature W1 calibration gradient')
                norms.append((float(fm), float(w)))
                self.student_optimizer.zero_grad(set_to_none=True)
                self.emit('weight_calibration_progress', dict(batch=index+1, total=count_batches))
            self.weight = float(RECIPE['target_gradient_ratio'])*sum(x for x,_ in norms)/sum(y for _,y in norms)
            self.emit('wasserstein_calibration', dict(weight=self.weight, parameter_gradients=norms,
                target_gradient_ratio=RECIPE['target_gradient_ratio'], student_updates=0,
                frozen_encoder_parameters=sum(p.numel() for e in self.features.encoders for p in e.parameters()),
                critic_warmup_steps=self.critic_warmup_steps))
        if RECIPE.get('feature_revision'):
            measurements = []
            for index in range(4):
                real, fake, c, _, _ = self.batch('w_admission', index, backward=False)
                _, metrics = self.critic_objective(real, fake, c, torch.full((1, 1, 1, 1, 1), .5, device='cuda'))
                measurements.append([float(metrics['gp_norm']), float(metrics['d_real']-metrics['d_fake'])])
                self.diagnose(real, fake, c, f'admission_{index}')
            gathered = [None for _ in range(WORLD_SIZE)]
            dist.all_gather_object(gathered, measurements)
            values = torch.tensor([x for rank in gathered for x in rank])
            median = float(values[:, 0].median()); p95 = float(torch.quantile(values[:, 0], .95))
            gap = float(values[:, 1].mean())
            passed = .5 <= median <= 1.5 and p95 <= 2. and gap > 0
            self.emit('critic_admission', dict(status='passed' if passed else 'failed',
                windows=len(values), gp_norm_median=median, gp_norm_p95=p95, normalized_gap_mean=gap,
                score_scale=self.score_scale, semantic_action_order_admitted=False))
            if not passed:
                raise RuntimeError('Critic constraint admission failed before any student update')
        release_parameters(self.model.net)
        self.events.clear()
        self.host.clear()

    def update(self, iteration):
        with preserve_rng():
            real, fake, c, fm, rows = self.batch('student', iteration, backward=True)
            diagnostics = [self.critic_update(real, fake, c, seed_for('w_critic', iteration, i, dist.get_rank()))
                           for i in range(int(RECIPE['critic_updates_per_step']))]
            diagnostic = iteration == 0 or (iteration+1) % int(RECIPE.get('balance_every', 100)) == 0
            measure = diagnostic or RECIPE.get('cap_every_step', False)
            saved = [(p, local(p.grad).detach().clone()) for p in self.model.net.parameters() if p.grad is not None] if measure else []
            weight = self.weight*min((iteration+1)/float(RECIPE['weight_ramp_steps']), 1.)
            with frozen_parameters(self.critic), self.timed('student_wasserstein_backward'):
                loss = self.generator_objective(fake, c)
                (weight*loss).backward()
            if saved:
                values = torch.zeros(3, device='cuda', dtype=torch.float64)
                for p, a in saved:
                    w = local(p.grad).detach()-a
                    scale = 1 if hasattr(p.grad, 'placements') and any(v.is_shard() for v in p.grad.placements) else WORLD_SIZE
                    values += torch.stack((a.double().square().sum(), w.double().square().sum(),
                                           (a.double()*w.double()).sum()))/scale
                dist.all_reduce(values)
                ratio = float((values[1]/values[0]).sqrt())
                if not math.isfinite(ratio) or float(values[0]) <= 0:
                    raise RuntimeError("Invalid supervised/adversarial gradient balance")
                before = ratio
                if RECIPE.get('adaptive_weight'):
                    ramp = min((iteration+1)/float(RECIPE['weight_ramp_steps']), 1.)
                    unscaled = ratio / max(weight, 1e-30)
                    if diagnostic:
                        beta = float(RECIPE.get('balance_ema_beta', .9))
                        self.balance_ema = unscaled if self.balance_ema is None else beta*self.balance_ema+(1-beta)*unscaled
                        desired = float(RECIPE['target_gradient_ratio']) / max(self.balance_ema, 1e-30)
                        self.weight = min(max(desired, self.weight*.5), self.weight*2.)
                    from .gradient_balance import contribution_scale
                    factor = contribution_scale(ratio, float(RECIPE.get('max_gradient_ratio', .2)), ramp)
                    if factor < 1.:
                        for p, a in saved:
                            local(p.grad).sub_(a).mul_(factor).add_(a)
                        ratio *= factor
                        weight *= factor
                self.emit('gradient_balance', dict(step=iteration+1, fm_norm=float(values[0].sqrt()),
                    weighted_w_norm=float(values[1].sqrt())*(ratio/max(before, 1e-30)), ratio=ratio,
                    ratio_before_control=before, weight_next=self.weight, balance_ema=self.balance_ema,
                    cosine=float(values[2]/(values[0]*values[1]).sqrt().clamp_min(1e-30))))
                if iteration == 0 or (iteration+1) % 100 == 0:
                    self.diagnose(real, fake.detach(), c, f'student_{iteration+1}')

            if any(p.grad is not None for p in self.critic.parameters()) or any(
                    p.grad is not None for e in self.features.encoders for p in e.parameters()):
                raise RuntimeError('A frozen module received a parameter gradient')
            total = fm+weight*loss.detach()
            if not torch.isfinite(total):
                raise RuntimeError('Nonfinite feature objective')
            self.emit('wasserstein_update', dict(step=iteration+1, supervised_loss=float(fm),
                wasserstein_generator_loss=float(loss.detach()), wasserstein_weight=weight, fd_loss=float(total),
                critic_steps=self.critic_steps, critic_warmup_steps=self.critic_warmup_steps,
                fake_steps=0, warmup_steps=0, local_blocks=4, span=4, windows=rows,
                **{k:sum(float(d[k]) for d in diagnostics)/len(diagnostics) for k in diagnostics[0]}))
        release_parameters(self.model.net)
        return total.detach()

    def checkpoint_state(self):
        return dict(super().checkpoint_state(), encoders=self.features.identities, balance_ema=self.balance_ema,
                    score_scale=self.score_scale, revision=RECIPE.get("feature_revision", 0))

    def load_checkpoint_state(self, state):
        if state['encoders'] != self.features.identities:
            raise RuntimeError('Frozen feature encoders changed across restore')
        if state.get('revision', 0) != RECIPE.get('feature_revision', 0) or state.get('score_scale', 1.) != self.score_scale:
            raise RuntimeError('Feature metric revision changed across full-state resume')
        self.balance_ema = state.get('balance_ema')
        super().load_checkpoint_state(state)
