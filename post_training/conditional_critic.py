"""Full-window conditional critic with higher-order-safe attention.

The feature-space gradient penalty starts before fixed spatial pooling and all
learned projections. Conditions never enter the interpolated feature tensor.
"""
import math

import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        if hidden % heads:
            raise ValueError('Attention width must divide into heads')
        self.heads = heads
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, hidden)

    def forward(self, query, context, mask=None):
        b, n, h = query.shape
        width = h // self.heads
        q = self.q(query).reshape(b, n, self.heads, width).transpose(1, 2)
        k = self.k(context).reshape(b, -1, self.heads, width).transpose(1, 2)
        v = self.v(context).reshape(b, -1, self.heads, width).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(width)
        if mask is not None:
            logits = logits.masked_fill(~mask[None, None], float('-inf'))
        # Explicit math supports the double backward required by WGAN-GP.
        value = logits.softmax(-1) @ v
        return self.out(value.transpose(1, 2).reshape(b, n, h))


class ConditionalBlock(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(3))
        self.self_attention = Attention(hidden, heads)
        self.cross_attention = Attention(hidden, heads)
        self.ff = nn.Sequential(nn.Linear(hidden, 4*hidden), nn.GELU(), nn.Linear(4*hidden, hidden))

    def forward(self, x, context, mask):
        y = self.norms[0](x)
        x = x + self.self_attention(y, y)
        x = x + self.cross_attention(self.norms[1](x), context, mask)
        return x + self.ff(self.norms[2](x))


class ConditionalFeatureCritic(nn.Module):
    def __init__(self, widths, hidden=256, heads=4, layers=2, spatial_grid=4,
                 frames=32, initial_width=1024, task_width=10):
        super().__init__()
        if len(widths) != 1:
            raise ValueError('This arm uses exactly the shared single video encoder')
        self.widths = list(widths)
        self.frames, self.grid = frames, spatial_grid
        self.initial_width, self.task_width = initial_width, task_width
        self.adapter = nn.Linear(widths[0], hidden)
        self.initial = nn.Linear(initial_width, hidden)
        self.task = nn.Linear(task_width, hidden)
        self.action = nn.Linear(10, hidden)
        self.time_position = nn.Parameter(torch.randn(1, 1, frames, 1, hidden)*.01)
        self.view_position = nn.Parameter(torch.randn(1, 2, 1, 1, hidden)*.01)
        self.space_position = nn.Parameter(torch.randn(1, 1, 1, spatial_grid**2, hidden)*.01)
        self.action_position = nn.Parameter(torch.randn(1, 2*frames, hidden)*.01)
        self.condition_type = nn.Parameter(torch.randn(1, 3, hidden)*.01)
        self.blocks = nn.ModuleList(ConditionalBlock(hidden, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(hidden)
        self.readout = nn.Parameter(torch.randn(1, 1, hidden)*.01)
        self.pool = Attention(hidden, heads)
        self.head = nn.Linear(hidden, 1)
        times = torch.arange(frames).repeat_interleave(spatial_grid**2).repeat(2)
        action_times = torch.arange(2*frames) // 2
        mask = torch.cat((torch.ones(len(times), 3, dtype=torch.bool),
                          times[:, None] == action_times[None]), dim=1)
        self.register_buffer('condition_mask', mask, persistent=False)

    def forward(self, features, c):
        b, channels, frames, height, width = features.shape
        if channels != 2*self.widths[0] or frames != self.frames:
            raise ValueError('Unexpected full-window video features')
        if c.start.shape != (b, 2*self.initial_width) or c.text.shape != (b, self.task_width):
            raise ValueError('Unexpected initial observation or task condition')
        if c.actions.shape != (b, 2*self.frames, 10):
            raise ValueError('Expected every ordered action')
        value = features.reshape(b*2, self.widths[0], frames, height, width)
        if height % self.grid or width % self.grid:
            raise ValueError('Spatial grid must divide the frozen patch grid')
        # Mean over disjoint patches supports deterministic CUDA backward,
        # unlike adaptive_avg_pool3d under deterministic-algorithm enforcement.
        value = value.reshape(b*2, self.widths[0], frames, self.grid,
                              height//self.grid, self.grid, width//self.grid).mean((4, 6))
        value = value.reshape(b, 2, self.widths[0], frames, self.grid**2).permute(0, 1, 3, 4, 2)
        x = (self.adapter(value) + self.time_position + self.view_position + self.space_position).flatten(1, 3)
        initial = self.initial(c.start.reshape(b, 2, self.initial_width))
        global_context = torch.cat((initial, self.task(c.text)[:, None]), dim=1) + self.condition_type
        context = torch.cat((global_context, self.action(c.actions)+self.action_position), dim=1)
        for block in self.blocks:
            x = block(x, context, self.condition_mask)
        result = self.pool(self.readout.expand(b, -1, -1), self.norm(x))[:, 0]
        return self.head(result).squeeze(-1)
