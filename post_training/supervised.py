"""Flow matching on GT future tokens, conditioned on online SR-2 history."""
import json
import os
import time

import torch
import torch.distributed as dist

from .contracts import LOCAL_BLOCKS, SPAN
from .data import WindowSource, seed_for
from .engine import Engine, preserve_rng
from .parallel import release_parameters


def supervised_loss(prediction, epsilon, target, future):
    return (prediction.float()[future] - (epsilon - target.detach().float())[future]).square().mean()


class SupervisedEngine(Engine):
    def __init__(self, model, emit):
        self.model, self.emit = model, emit
        self.events, self.host = {}, {}
        self.fake_steps = self.warmup_steps = 0
        self.tuning = json.loads(os.environ.get('ONLINE_DMD_TUNING', '{}'))
        with preserve_rng():
            self.source = WindowSource(model)
        if self.tuning.get('retain_parameters'):
            model.net.set_reshard_after_forward(False, recurse=True)
            model.net.set_reshard_after_backward(True, recurse=True)
        self.emit('initializer', dict(span=SPAN, objective='supervised_flow_matching', online_history=True))

    def warmup(self):
        pass

    def update(self, iteration):
        losses, rows = [], []
        rank = dist.get_rank()
        with preserve_rng():
            for episode, start, number, raw, boundary in self.windows('student', iteration):
                for k in range(SPAN):
                    seed = seed_for('generate', 'student', iteration, rank, number, k)
                    p = self.prepare(self.source.batch(boundary, raw, start+k), seed)
                    # Use the same online trajectory as DMD, without differentiating
                    # through it. Only the supervision forward contributes gradients.
                    generated = self.generate(p, gradients=False)
                    started = time.perf_counter()
                    batch = self.source.supervised_batch(boundary, episode, raw, start+k)
                    self.host['supervised_data'] = self.host.get('supervised_data', 0.) + time.perf_counter()-started
                    with torch.no_grad(), self.timed('target_vae'):
                        clean = self.model.get_data_and_condition(batch)
                        target = p['references'][0].detach().clone()
                        target[:p['size']] = clean.x0_tokens_vision[0].flatten()
                        # The causal VAE prefix must encode exactly the online boundary.
                        mask = p['masks'][0].bool()
                        torch.testing.assert_close(target[mask], p['references'][0][mask], rtol=1e-5, atol=1e-5)
                    p['clean'] = clean
                    sigma, epsilon, noisy = self.noised(p, target, seed_for('score', 'student', iteration, rank, number, k))
                    with self.timed('supervised_forward'):
                        prediction = self.velocity(p, self.model.net, noisy, sigma)
                        loss = supervised_loss(prediction, epsilon, target, p['future'])
                    if iteration < 20:
                        prediction.register_hook(lambda g, slot=k: self.emit('output_gradient', dict(
                            step=iteration, block=slot, norm=float(g.float().norm()), finite=bool(torch.isfinite(g).all()))))
                    with self.timed('supervised_backward'):
                        (loss / LOCAL_BLOCKS).backward()
                    losses.append(loss.detach())
                    rows.append(dict(episode=episode, start=start, block=k, sigma=sigma))
                    boundary = self.boundary(p, generated) if k+1 < SPAN else None
                    del prediction, loss, target, clean, p, generated, batch
        if len(losses) != LOCAL_BLOCKS:
            raise RuntimeError('Supervised generated block budget changed')
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite supervised loss')
        release_parameters(self.model.net)
        self.emit('supervised_update', dict(step=iteration+1, supervised_loss=float(loss),
            fake_steps=0, warmup_steps=0, local_blocks=LOCAL_BLOCKS, span=SPAN, windows=rows))
        return loss.detach()
