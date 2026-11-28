"""One conditional temporal critic, preserving views, space and action order."""
import torch
from torch import nn


class FeatureCritic(nn.Module):
    def __init__(self, widths, hidden=64, action_interaction=False):
        super().__init__()
        self.widths = widths
        self.action_interaction = action_interaction
        if action_interaction:
            self.action_gate = nn.Sequential(nn.LayerNorm(20), nn.Linear(20, hidden))
            self.action_projection = nn.Sequential(nn.LayerNorm(20), nn.Linear(20, hidden))
        self.adapters = nn.ModuleList(nn.Conv3d(c, hidden, 1) for c in widths)
        self.initial = nn.Linear(2*1024, hidden)
        self.task = nn.Linear(10, hidden)
        self.action = nn.Linear(20, hidden)
        self.position = nn.Parameter(torch.randn(1, hidden, 32, 1, 1)*.01)
        self.view = nn.Parameter(torch.randn(2, hidden, 1, 1, 1)*.01)
        self.temporal = nn.Sequential(nn.LeakyReLU(.2),
            nn.Conv3d(hidden, hidden, 3, stride=(1, 2, 2), padding=1), nn.LeakyReLU(.2),
            nn.Conv3d(hidden, hidden, 3, stride=(1, 2, 2), padding=(2, 1, 1), dilation=(2, 1, 1)), nn.LeakyReLU(.2),
            nn.Conv3d(hidden, hidden, 3, stride=(1, 2, 2), padding=(4, 1, 1), dilation=(4, 1, 1)), nn.LeakyReLU(.2))
        self.head = nn.Sequential(nn.Linear(2*32*hidden, hidden), nn.LeakyReLU(.2), nn.Linear(hidden, 1))

    def forward(self, features, c):
        b = len(features)
        if features.shape[1:] != (2*sum(self.widths), 32, 16, 16):
            raise ValueError('Dense video feature geometry changed')
        value = features.reshape(b, 2, sum(self.widths), 32, 16, 16)
        parts = value.split(self.widths, dim=2)
        x = sum(layer(part.flatten(0, 1)) for layer, part in zip(self.adapters, parts)) / len(parts)**.5
        x = x + self.view.unsqueeze(0).expand(b, -1, -1, -1, -1, -1).flatten(0, 1)
        action = self.action(c.actions.reshape(b, 32, 20)).transpose(1, 2)
        condition = self.initial(c.start) + self.task(c.text)
        context = condition[:, :, None, None, None] + action[:, :, :, None, None]
        if self.action_interaction:
            gate = self.action_gate(c.actions.reshape(b, 32, 20)).transpose(1, 2)
            x = x * (1. + .5 * gate.tanh().repeat_interleave(2, 0)[:, :, :, None, None])
        x = x + context.repeat_interleave(2, dim=0) + self.position
        video = self.temporal(x).mean((-2, -1)).reshape(b, 2, -1, 32)
        score = self.head(video.reshape(b, -1)).squeeze(-1)
        if self.action_interaction:
            actions = self.action_projection(c.actions.reshape(b, 32, 20)).transpose(1, 2)
            score = score + (video * actions[:, None]).sum(2).mean((1, 2)) / video.shape[2]**.5
        return score
