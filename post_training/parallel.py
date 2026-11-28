"""Pack independent trajectories without changing per-sample conditioning."""
from dataclasses import fields
from functools import wraps

import torch


def restored_noise_stream(function):
    @wraps(function)
    def sample(*args, **kwargs):
        kwargs['iteration'] = None
        return function(*args, **kwargs)
    return sample


def deterministic_attention(function):
    @wraps(function)
    def attention(*args, **kwargs):
        kwargs['deterministic'] = True
        return function(*args, **kwargs)
    return attention


def pack_prepared(prepared):
    clean = [p['clean'] for p in prepared]
    if not clean or any(c.batch_size != 1 or c.is_image_batch != clean[0].is_image_batch for c in clean):
        raise RuntimeError('Expected compatible single-sample FD inputs')
    values = dict(batch_size=len(clean), is_image_batch=clean[0].is_image_batch)
    for field in fields(clean[0]):
        name = field.name
        if name in values:
            continue
        items = [getattr(c, name) for c in clean]
        if all(item is None for item in items):
            values[name] = None
        elif all(isinstance(item, list) for item in items):
            values[name] = [x for item in items for x in item]
        elif all(isinstance(item, torch.Tensor) for item in items):
            values[name] = torch.cat(items, dim=0)
        else:
            raise RuntimeError(f'Incompatible FD batch field: {name}')
    return dict(clean=type(clean[0])(**values),
                plans=[x for p in prepared for x in p['plans']],
                tokens=[x for p in prepared for x in p['tokens']])


def release_parameters(*nets):
    from torch.distributed.fsdp import FSDPModule
    for net in nets:
        for module in net.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
