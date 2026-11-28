from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.distributed as dist
from .contracts import ARM, ROOT, RUN_IDS, LOCAL_BLOCKS, SPAN, STAGE, TIME_GRID
from .data import WindowSource, seed_for
from .parallel import pack_prepared, release_parameters

def local(value):
    return value.to_local() if hasattr(value, 'to_local') else value

def digest(net):
    result = hashlib.sha256()
    for (name, value) in net.state_dict().items():
        x = local(value).detach().contiguous().cpu()
        result.update(name.encode())
        result.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()

@contextmanager
def preserve_rng():
    from cosmos_framework.checkpoint.dcp import get_rand_state_dict, set_rand_state_dict
    saved = get_rand_state_dict()
    try:
        yield
    finally:
        set_rand_state_dict(saved)

class Engine:

    @contextmanager
    def timed(self, name):
        (start, end) = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        start.record()
        host = time.perf_counter()
        try:
            yield
        finally:
            end.record()
            self.events.setdefault(name, []).append((start, end))
            self.host[name] = self.host.get(name, 0.0) + time.perf_counter() - host

    def prepare(self, batch, seed):
        with torch.no_grad(), self.timed('prepare_vae'):
            (plans, clean, tokens, _, states, references, masks) = self.model._prepare_inference_data(batch, [seed], False)
        if len(states) != 1:
            raise RuntimeError('One FD block per model forward is required')
        future = torch.zeros_like(states[0], dtype=torch.bool)
        size = clean.x0_tokens_vision[0].numel()
        future[:size] = masks[0][:size] == 0
        if not future.any():
            raise RuntimeError('No generated future visual tokens')
        return dict(plans=plans, clean=clean, tokens=tokens, states=states, references=references, masks=masks, future=future, size=size)

    def velocity(self, prepared, net, value, sigma):
        return self.model._get_velocity(net=net, noise_x=[value], timestep=torch.tensor([[1000.0 * sigma]], device='cpu' if self.tuning.get('cpu_timestep') else value.device), text_tokens=prepared['tokens'], sequence_plans=prepared['plans'], gen_data_clean=prepared['clean'], skip_text_tokens=False)[0]

    def generate(self, prepared, gradients):
        value = prepared['states'][0]
        (mask, ref) = (prepared['masks'][0], prepared['references'][0])
        for (index, (current, following)) in enumerate(zip(TIME_GRID[:-1], TIME_GRID[1:], strict=True)):
            with torch.set_grad_enabled(gradients and index == 3), self.timed('student_rollout'):
                pred = self.velocity(prepared, self.model.net, value, current)
                value = mask * ref + (1 - mask) * (value + (following - current) * pred)
        if value.requires_grad != gradients:
            raise RuntimeError('Rollout gradient boundary is incorrect')
        return value

    def generate_batch(self, prepared):
        packed = pack_prepared(prepared)
        values = [p['states'][0] for p in prepared]
        with torch.no_grad():
            for (current, following) in zip(TIME_GRID[:-1], TIME_GRID[1:], strict=True):
                with self.timed('student_rollout'):
                    predictions = self.model._get_velocity(net=self.model.net, noise_x=values, timestep=torch.full((len(values), 1), 1000.0 * current), text_tokens=packed['tokens'], sequence_plans=packed['plans'], gen_data_clean=packed['clean'], skip_text_tokens=False)
                    values = [p['masks'][0] * p['references'][0] + (1 - p['masks'][0]) * (value + (following - current) * pred) for (p, value, pred) in zip(prepared, values, predictions, strict=True)]
        return values

    def windows(self, phase, step):
        started = time.perf_counter()
        windows = list(self.source.windows(phase, step, dist.get_rank()))
        self.host['fd_data'] = self.host.get('fd_data', 0.0) + time.perf_counter() - started
        if step < 100 or phase == 'fixed_diagnostic':
            rows = []
            for (episode, start, number, raw, boundary) in windows:
                sha = hashlib.sha256(boundary.tobytes())
                sha.update(raw['actions'][16 * start:16 * (start + SPAN)].tobytes())
                sha.update(raw['task_name'].encode())
                rows.append(dict(episode=episode, start=start, number=number, input_sha256=sha.hexdigest()))
            self.emit('fd_inputs', dict(phase=phase, index=step, windows=rows))
        return windows

    def boundary(self, prepared, generated):
        with torch.no_grad(), self.timed('decode_boundary'):
            shape = prepared['clean'].x0_tokens_vision[0].shape
            latent = generated.detach()[:prepared['size']].reshape(shape)
            rgb = self.model.decode(latent).squeeze(0)
            if rgb.shape != (3, 17, 256, 512):
                raise RuntimeError(f'FD decoding changed: {tuple(rgb.shape)}')
            last = rgb[:, -1].float()
            if last.min().item() < 0:
                last = (last + 1.0) / 2.0
            return last.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    def noised(self, p, generated, seed):
        generator = torch.Generator(device=generated.device).manual_seed(seed)
        sigma = float(torch.rand((), generator=generator, device=generated.device) * 0.96 + 0.02)
        epsilon = torch.randn(generated.shape, generator=generator, device=generated.device, dtype=torch.float32)
        noisy = (1 - sigma) * generated.detach().float() + sigma * epsilon
        noisy = p['masks'][0] * p['references'][0] + (1 - p['masks'][0]) * noisy
        return (sigma, epsilon, noisy)

    def timing(self):
        values = {name: sum((a.elapsed_time(b) for (a, b) in pairs)) / 1000.0 for (name, pairs) in self.events.items()}
        result = dict(cuda_seconds=values, host_seconds=self.host.copy())
        self.events.clear()
        self.host.clear()
        return result
