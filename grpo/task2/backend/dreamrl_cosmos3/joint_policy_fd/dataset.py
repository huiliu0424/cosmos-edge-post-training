import numpy as np
import torch
def _axisangle7_to_rot6d10(actions: np.ndarray) -> torch.Tensor:
    from cosmos_framework.data.generator.action.pose_utils import convert_rotation
    raw = torch.from_numpy(np.ascontiguousarray(actions)).float()
    matrix = convert_rotation(raw[:, 3:6], input_format='axisangle', output_format='matrix')
    rotation = convert_rotation(matrix, input_format='matrix', output_format='rot6d')
    result = torch.cat((raw[:, :3], rotation, raw[:, 6:7]), dim=-1)
    if tuple(result.shape) != (16, 10) or not torch.isfinite(result).all():
        raise RuntimeError('FD action conversion did not produce finite [16,10] actions')
    return result
