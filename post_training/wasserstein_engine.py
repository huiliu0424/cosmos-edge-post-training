"""FD supervision plus conditional latent W1; one rollout per student window."""
import time

import numpy as np
import torch
import torch.distributed as dist

from .contracts import LOCAL_BLOCKS, SPAN, RECIPE, WORLD_SIZE, windows_per_rank
from .data import seed_for
from .engine import local, preserve_rng
from .parallel import release_parameters
from .supervised import SupervisedEngine, supervised_loss
from .wasserstein import (Condition, VideoCritic, block_latent, join_future,
    fixed_text_features, critic_block_actions, critic_loss, generator_loss, frozen_parameters, mismatched_text)


def parameter_gradient_norm(net):
    total = torch.zeros((), device='cuda', dtype=torch.float64)
    for p in net.parameters():
        if p.grad is not None:
            value = local(p.grad).detach().double().square().sum()
            if not hasattr(p.grad, 'placements') or not any(x.is_shard() for x in p.grad.placements):
                value /= dist.get_world_size()
            total += value
    dist.all_reduce(total)
    return total.sqrt()


class WassersteinEngine(SupervisedEngine):
    def __init__(self, model, emit):
        super().__init__(model, emit)
        with preserve_rng():
            torch.manual_seed(42)
            self.critic = VideoCritic(span=SPAN).cuda().float()
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-4, betas=(0., .9))
        self.critic_steps = 0
        self.critic_warmup_steps = 0
        self.text_cache = {}
        self.mean = torch.zeros(1, 48, 1, 1, 1, device='cuda')
        self.std = torch.ones_like(self.mean)
        self.weight = 0.
        self.emit('wasserstein_initializer', dict(teacher=False, diffusion_fake_score=False,
            critic_parameters=sum(p.numel() for p in self.critic.parameters()), critic_updates_per_step=2,
            representation=f'{SPAN} native 17-frame VAE blocks; {4*SPAN} future temporal latents',
            target='real_future', objective='FM_plus_conditional_W1', boundary_gradient='detached'))

    def normalized(self, value):
        return (value.float() - self.mean) / self.std

    def batch(self, phase, iteration, *, backward):
        """Accumulate FM gradients; retain only the two final-denoise graphs per window."""
        rank = dist.get_rank()
        generated_windows, real_windows, starts, texts, actions, losses, rows = [], [], [], [], [], [], []
        for episode, start, number, raw, boundary in self.windows(phase, iteration):
            blocks, real_blocks, block_actions = [], [], []
            for k in range(SPAN):
                batch = self.source.batch(boundary, raw, start+k)
                p = self.prepare(batch, seed_for('generate', phase, iteration, rank, number, k))
                generated = self.generate(p, gradients=backward)
                shape = p['clean'].x0_tokens_vision[0].shape
                z = block_latent(generated[:p['size']], shape)
                # Check rather than infer padded action semantics from raw controls.
                block_actions.append(critic_block_actions(batch))
                if k == 0:
                    starts.append(block_latent(p['references'][0][:p['size']], shape)[:, :, :1].detach())
                started = time.perf_counter()
                target_batch = self.source.supervised_batch(boundary, episode, raw, start+k)
                self.host['supervised_data'] = self.host.get('supervised_data', 0.) + time.perf_counter()-started
                with torch.no_grad(), self.timed('target_vae'):
                    clean = self.model.get_data_and_condition(target_batch)
                    target = p['references'][0].detach().clone()
                    target[:p['size']] = clean.x0_tokens_vision[0].flatten()
                    mask = p['masks'][0].bool()
                    torch.testing.assert_close(target[mask], p['references'][0][mask], rtol=1e-5, atol=1e-5)
                    if k == 0:
                        real_z = block_latent(clean.x0_tokens_vision[0], shape)
                    else:
                        # Real distribution uses the real middle boundary. It is
                        # internal to the real trajectory, never a critic condition.
                        gt = self.source.cache[episode]
                        offset = 16 * (start+k) - 1
                        true_boundary = np.ascontiguousarray(np.concatenate(
                            (gt['front_post'][offset], gt['wrist_post'][offset]), axis=1))
                        true_batch = self.source.supervised_batch(true_boundary, episode, raw, start+k)
                        real_clean = self.model.get_data_and_condition(true_batch)
                        real_z = block_latent(real_clean.x0_tokens_vision[0], shape)
                real_blocks.append(real_z.detach())
                p['clean'] = clean
                sigma, epsilon, noisy = self.noised(p, target, seed_for('score', phase, iteration, rank, number, k))
                if backward:
                    with self.timed('supervised_forward'):
                        prediction = self.velocity(p, self.model.net, noisy, sigma)
                        loss = supervised_loss(prediction, epsilon, target, p['future'])
                    with self.timed('supervised_backward'):
                        (loss / LOCAL_BLOCKS).backward()
                    losses.append(loss.detach())
                    if phase == 'student' and iteration < 20:
                        generated.register_hook(lambda g, slot=k, window=number: self.emit('output_gradient', dict(
                            step=iteration, block=slot, window=window,
                            norm=float(g.float().norm()), finite=bool(torch.isfinite(g).all()))))
                blocks.append(z)
                rows.append(dict(episode=episode, start=start, block=k, sigma=sigma))
                boundary = self.boundary(p, generated) if k+1 < SPAN else None
            generated_windows.append(join_future(blocks, span=SPAN))
            real_windows.append(join_future(real_blocks, span=SPAN))
            actions.append(torch.cat(block_actions, dim=0).unsqueeze(0))
            text = raw['task_name']
            if text not in self.text_cache:
                self.text_cache[text] = fixed_text_features(self.model.tokenize_text([text])).cuda()
            texts.append(self.text_cache[text])
        if len(rows) != LOCAL_BLOCKS:
            raise RuntimeError('Wasserstein student sample budget changed')
        c = Condition(self.normalized(torch.cat(starts)), torch.cat(texts), torch.cat(actions)).detached()
        return (self.normalized(torch.cat(real_windows)), self.normalized(torch.cat(generated_windows)), c,
                torch.stack(losses).mean() if losses else None, rows)

    def critic_objective(self, real, fake, condition, alpha):
        return critic_loss(self.critic, real, fake, condition, alpha)

    def critic_update(self, real, fake, condition, seed):
        self.critic_optimizer.zero_grad(set_to_none=True)
        generator = torch.Generator(device='cuda').manual_seed(seed)
        alpha = torch.rand((len(real), 1, 1, 1, 1), device='cuda', generator=generator)
        with self.timed('critic_forward_backward'):
            loss, metrics = self.critic_objective(real, fake, condition, alpha)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite critic loss')
            loss.backward()
        with self.timed('critic_reduce_optimizer'):
            # One small FP32 bucket; fixed rank order avoids bucket-layout changes.
            gradients = torch.cat([p.grad.flatten() for p in self.critic.parameters()])
            gathered = [torch.empty_like(gradients) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, gradients)
            gradients.zero_()
            for value in gathered:
                gradients.add_(value)
            gradients.div_(dist.get_world_size())
            if not torch.isfinite(gradients).all():
                raise RuntimeError('Nonfinite critic gradient')
            offset = 0
            for p in self.critic.parameters():
                p.grad.copy_(gradients[offset:offset+p.numel()].view_as(p))
                offset += p.numel()
            self.critic_optimizer.step()
            self.critic_optimizer.zero_grad(set_to_none=True)
        self.critic_steps += 1
        return {**metrics, 'critic_loss': loss.detach()}

    def diagnose(self, real, fake, c, label):
        with torch.no_grad():
            scores = self.critic(real, c)
            temporal = self.critic(real.flip(2), c)
            action = self.critic(real, Condition(c.start, c.text, c.actions.flip(1)))
            gathered = [torch.empty_like(c.text) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, c.text.contiguous())
            wrong_text, text_valid = mismatched_text(c.text, torch.cat(gathered))
            text = self.critic(real, Condition(c.start, wrong_text, c.actions))
            discontinuous = torch.cat((real[:, :, :4], fake[:, :, 4:]), dim=2)
            boundary = self.critic(discontinuous, c)
            self.emit('critic_sensitivity', dict(label=label,
                temporal_score_change=float((scores-temporal).abs().mean()),
                action_score_change=float((scores-action).abs().mean()),
                text_score_change=float((scores-text).abs().mean()),
                boundary_score_change=float((scores-boundary).abs().mean()),
                text_conditions_distinct=bool(text_valid.all()),
                text_valid_fraction=float(text_valid.float().mean()),
                temporal_score_drop=float((scores-temporal).mean()),
                action_score_drop=float((scores-action).mean()),
                text_score_drop=float((scores-text)[text_valid].mean()) if text_valid.any() else None))

    def warmup(self):
        # Calibration uses only a fixed, separate training stream. No student
        # optimizer/scheduler/EMA steps occur here; formal starts at baseline.
        with preserve_rng():
            global_windows = WORLD_SIZE * windows_per_rank(SPAN)
            calibration_windows = int(RECIPE['calibration_global_windows'])
            if calibration_windows % global_windows:
                raise ValueError('Calibration must contain whole global batches')
            calibration_batches = calibration_windows // global_windows
            calibration = [self.batch('w_calibration', i, backward=False)[:3] for i in range(calibration_batches)]
            real = torch.cat([b[0] for b in calibration]).double()
            count = torch.tensor(real.numel() // 48, dtype=torch.float64, device='cuda')
            sums = real.sum((0, 2, 3, 4))
            squares = real.square().sum((0, 2, 3, 4))
            for value in (count, sums, squares):
                dist.all_reduce(value)
            self.mean = (sums / count).float().view(1, 48, 1, 1, 1)
            self.std = (squares/count - (sums/count).square()).clamp_min(1e-6).sqrt().float().view_as(self.mean)
            calibration = [(self.normalized(r), self.normalized(f),
                Condition(self.normalized(c.start), c.text, c.actions)) for r, f, c in calibration]
            for index in range(int(RECIPE['critic_warmup_steps'])):
                r, f, c = calibration[index % len(calibration)]
                self.critic_update(r, f, c, seed_for('w_warmup', index, dist.get_rank()))
            self.diagnose(*calibration[0], label='fixed_train_after_critic_warmup')
            self.critic_warmup_steps = self.critic_steps
            del calibration, real
            norms = []
            for index in range(calibration_batches):
                self.student_optimizer.zero_grad(set_to_none=True)
                r, f, c, _, _ = self.batch('w_weight', index, backward=True)
                fm = parameter_gradient_norm(self.model.net)
                self.student_optimizer.zero_grad(set_to_none=True)
                with frozen_parameters(self.critic):
                    generator_loss(self.critic, f, c).backward()
                w = parameter_gradient_norm(self.model.net)
                if not torch.isfinite(fm+w) or min(float(fm), float(w)) <= 0:
                    raise RuntimeError('Invalid FM/W parameter gradients during calibration')
                norms.append((float(fm), float(w)))
                self.student_optimizer.zero_grad(set_to_none=True)
                del r, f, c
            self.weight = float(RECIPE['target_gradient_ratio']) * sum(x for x, _ in norms) / sum(y for _, y in norms)
            self.emit('wasserstein_calibration', dict(weight=self.weight, parameter_gradients=norms,
                target_gradient_ratio=RECIPE['target_gradient_ratio'], warmup_steps=self.critic_warmup_steps,
                mean=self.mean.flatten().tolist(), std=self.std.flatten().tolist(), student_updates=0,
                calibration_global_windows=calibration_windows, weight_calibration_global_windows=calibration_windows))
        release_parameters(self.model.net)
        self.events.clear()
        self.host.clear()

    def update(self, iteration):
        with preserve_rng():
            real, fake, condition, fm, rows = self.batch('student', iteration, backward=True)
            diagnostics = []
            for index in range(int(RECIPE['critic_updates_per_step'])):
                diagnostics.append(self.critic_update(real, fake, condition,
                    seed_for('w_critic', iteration, index, dist.get_rank())))
            if iteration in (0, 19, 99) or (iteration+1) % 1000 == 0:
                self.diagnose(real.detach(), fake.detach(), condition, label=f'student_{iteration+1}')
            weight = self.weight * min((iteration+1) / float(RECIPE['weight_ramp_steps']), 1.)
            with frozen_parameters(self.critic), self.timed('student_wasserstein_backward'):
                loss = generator_loss(self.critic, fake, condition)
                (weight * loss).backward()
            if any(p.grad is not None for p in self.critic.parameters()):
                raise RuntimeError('Student backward updated critic parameters')
            total = fm + weight * loss.detach()
            if not torch.isfinite(total):
                raise RuntimeError('Nonfinite student objective')
            self.emit('wasserstein_update', dict(step=iteration+1, supervised_loss=float(fm),
                wasserstein_generator_loss=float(loss.detach()), wasserstein_weight=weight,
                fd_loss=float(total), critic_steps=self.critic_steps, critic_warmup_steps=self.critic_warmup_steps,
                fake_steps=0, warmup_steps=0, local_blocks=LOCAL_BLOCKS, span=SPAN, windows=rows,
                **{key:sum(float(d[key]) for d in diagnostics)/len(diagnostics) for key in diagnostics[0]}))
        release_parameters(self.model.net)
        return total.detach()

    def checkpoint_state(self):
        return dict(critic=self.critic.state_dict(), optimizer=self.critic_optimizer.state_dict(),
            critic_steps=self.critic_steps, critic_warmup_steps=self.critic_warmup_steps,
            mean=self.mean, std=self.std, weight=self.weight)

    def load_checkpoint_state(self, state):
        self.critic.load_state_dict(state['critic'], strict=True)
        self.critic_optimizer.load_state_dict(state['optimizer'])
        for key in ('critic_steps', 'critic_warmup_steps', 'mean', 'std', 'weight'):
            setattr(self, key, state[key])
