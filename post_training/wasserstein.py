"""Conditional WGAN-GP on ordered SR-2 VAE blocks, with detached conditions.

The small critic/loss construction follows the reviewed 60296b7 joint_video_wgan
implementation. The representation here uses two native 17-frame encodings,
not the old full 33-frame RGB re-encoding.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Condition:
    start: torch.Tensor
    text: torch.Tensor
    actions: torch.Tensor

    def detached(self):
        return Condition(*(x.detach().float() for x in (self.start, self.text, self.actions)))


class VideoCritic(nn.Module):
    def __init__(self, text_dim=256, channels=48, hidden=64, span=2):
        super().__init__()
        self.channels, self.text_dim = channels, text_dim
        if span not in (2, 4, 8):
            raise ValueError('Expected a supported ordered rollout span')
        self.span, self.time = span, 4 * span
        self.start = nn.Conv3d(channels, hidden, 1)
        self.text = nn.Linear(text_dim, hidden)
        self.action = nn.Linear(40, hidden)
        self.video = nn.Conv3d(channels, hidden, 1)
        self.position = nn.Parameter(torch.zeros(1, hidden, self.time, 1, 1))
        self.temporal = nn.Sequential(*[
            nn.Sequential(nn.Conv3d(hidden, hidden, 3, stride=(1, 2, 2),
                padding=(d, 1, 1), dilation=(d, 1, 1)), nn.LeakyReLU(.2))
            for d in (1, 2, 4)])
        self.head = nn.Sequential(nn.Linear(self.time * hidden, hidden), nn.LeakyReLU(.2), nn.Linear(hidden, 1))

    def forward(self, video, condition):
        if video.ndim != 5 or video.shape[1:3] != (self.channels, self.time):
            raise ValueError('Expected ordered video [B,C,4*span,H,W]')
        b, _, _, h, w = video.shape
        if condition.start.shape != (b, self.channels, 1, h, w):
            raise ValueError('Initial condition and video geometry differ')
        if condition.actions.shape != (b, 16*self.span, 10) or condition.text.shape != (b, self.text_dim):
            raise ValueError('Expected all 16*span ordered actions and one text condition')
        action = self.action(condition.actions.reshape(b, self.time, 40)).transpose(1, 2)[..., None, None]
        x = (self.video(video) + self.start(condition.start) + action
             + self.text(condition.text)[:, :, None, None, None] + self.position)
        return self.head(self.temporal(x).mean(dim=(-2, -1)).flatten(1)).squeeze(-1)


def critic_block_actions(batch):
    # WindowSource calls custom_collate_fn directly: one tensor per sample,
    # without the additional list wrapper used by the packed joint loader.
    actions = batch['action']
    if len(actions) != 1 or not isinstance(actions[0], torch.Tensor):
        raise ValueError('Expected one directly collated action tensor')
    action = actions[0]
    if action.shape != (16, 64) or torch.count_nonzero(action[:, 10:]):
        raise ValueError(f'Unexpected FD action layout/padding: {tuple(action.shape)}')
    return action[:, :10].detach().float()


def block_latent(value, shape):
    """Native layout is [1,48,5,16,32]; keep view halves and time ordered."""
    latent = value.reshape(shape)
    if latent.ndim == 4:
        latent = latent.unsqueeze(0)
    if latent.shape != (1, 48, 5, 16, 32):
        raise ValueError(f'Unexpected native block layout: {tuple(latent.shape)}')
    return latent


def join_future(blocks, span=2):
    if span not in (2, 4, 8) or len(blocks) != span or any(z.shape[1:3] != (48, 5) for z in blocks):
        raise ValueError('Expected span ordered native blocks')
    return torch.cat([z[:, :, 1:] for z in blocks], dim=2)


def fixed_text_features(token_ids, width=256):
    result = torch.zeros(len(token_ids), width, dtype=torch.float32)
    for row, tokens in enumerate(token_ids):
        if len(tokens) == 0:
            raise ValueError('Empty text condition')
        for position, token in enumerate(tokens):
            value = (int(token) * 2654435761 + position * 2246822519) & 0xFFFFFFFF
            result[row, value % width] += 1 if (value >> 16) & 1 else -1
    return torch.nn.functional.normalize(result, dim=1)


def mismatched_text(text, pool):
    """Use genuinely different conditions, including for a one-window rank."""
    result = text.clone()
    valid = torch.zeros(len(text), dtype=torch.bool, device=text.device)
    for row in range(len(text)):
        candidates = (pool - text[row]).abs().sum(1).nonzero().flatten()
        if candidates.numel():
            result[row] = pool[candidates[0]]
            valid[row] = True
    return result, valid


@contextmanager
def frozen_parameters(module):
    parameters = tuple(module.parameters())
    flags = tuple(p.requires_grad for p in parameters)
    try:
        for p in parameters:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in zip(parameters, flags, strict=True):
            p.requires_grad_(flag)


def critic_loss(critic, real, fake, condition, alpha, *, score_scale=1., gp_weight=10.):
    if real.shape != fake.shape or real.ndim != 5:
        raise ValueError('GP endpoints must have matching video geometry')
    if alpha.shape != (real.shape[0], 1, 1, 1, 1):
        raise ValueError('GP needs one interpolation coefficient per window')
    c = condition.detached()
    with torch.autocast(device_type=real.device.type, enabled=False):
        real, fake = real.detach().float(), fake.detach().float()
        d_real, d_fake = critic(real, c).mean(), critic(fake, c).mean()
        interpolated = (alpha.float() * real + (1 - alpha.float()) * fake).requires_grad_(True)
        gradient, = torch.autograd.grad(critic(interpolated, c).sum(), interpolated, create_graph=True)
        norm = gradient.flatten(1).norm(2, dim=1)
        gp = (norm - 1).square().mean()
        return (d_fake - d_real) / score_scale + gp_weight * gp, dict(d_real=d_real.detach()/score_scale, d_fake=d_fake.detach()/score_scale,
            gp=gp.detach(), gp_norm=norm.detach().mean())


def generator_loss(critic, fake, condition):
    with torch.autocast(device_type=fake.device.type, enabled=False):
        return -critic(fake.float(), condition.detached()).mean()
