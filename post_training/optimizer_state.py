"""Preserve FP32 Adam moments and master weights across BF16 checkpoint restores."""
import torch


def lossless_fp32_load(original):
    def load(self, state_dict):
        # torch.optim.Optimizer.load_state_dict casts state to parameter dtype.
        # Keep the original FP32 buffers before native FusedAdam converts that
        # rounded BF16 state back to FP32.
        saved = [(group['params'], {
            key: {name: value for name, value in state_dict['state'].get(key, {}).items()
                  if name in ('exp_avg', 'exp_avg_sq') and isinstance(value, torch.Tensor)
                  and value.dtype == torch.float32}
            for key in group['params']}) for group in state_dict['param_groups']]
        result = original(self, state_dict)
        if len(saved) != len(self.param_groups):
            raise RuntimeError('Optimizer group count changed during restore')
        for (ids, states), group in zip(saved, self.param_groups, strict=True):
            for key, parameter in zip(ids, group['params'], strict=True):
                for name, value in states[key].items():
                    self.state[parameter][name] = value.detach().to(device=parameter.device, copy=True)
        return result
    return load


def student_master_state(container):
    result = {}
    for index, optimizer in enumerate(container.optimizers):
        if not optimizer.master_weights or optimizer.param_groups_master is None:
            raise RuntimeError('FP32 student master weights are not initialized')
        result[str(index)] = optimizer.param_groups_master
    return result


def restore_student_masters(container, state):
    if set(state) != {str(i) for i in range(len(container.optimizers))}:
        raise RuntimeError('Master optimizer identity mismatch')
    with torch.no_grad():
        for index, optimizer in enumerate(container.optimizers):
            groups = state[str(index)]
            if len(groups) != len(optimizer.param_groups):
                raise RuntimeError('Master group count mismatch')
            restored = []
            for source, group in zip(groups, optimizer.param_groups, strict=True):
                values = []
                for value, parameter in zip(source['params'], group['params'], strict=True):
                    if value.dtype != torch.float32 or value.shape != parameter.shape:
                        raise RuntimeError('Master weight dtype or shape mismatch')
                    values.append(value.detach().to(device=parameter.device, copy=True))
                restored.append(dict(params=values))
            optimizer.param_groups_master = restored
