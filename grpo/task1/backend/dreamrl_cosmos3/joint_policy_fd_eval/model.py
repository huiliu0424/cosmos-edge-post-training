import numpy as np
import torch
from typing import Any
from dreamrl_cosmos3.policy import load_cosmos3_action_policy
from dreamrl_cosmos3.joint_policy_fd.contracts import VAE_PATH, PROCESSOR_ROOT
from .raw_contracts import CHUNK, policy_options
def load_edge(checkpoint_uri: str, *, prompt: str) -> Any:
    policy = load_cosmos3_action_policy(checkpoint_uri, vae_path=str(VAE_PATH), tokenizer_path=str(PROCESSOR_ROOT), model_variant='edge', task_prompt=prompt, seed=0, policy_options=policy_options())
    policy.eval()
    return policy

def _decoded_uint8(prediction: torch.Tensor) -> np.ndarray:
    if prediction.ndim != 4 or prediction.shape[0] != 3 or prediction.shape[1] != CHUNK + 1:
        raise RuntimeError(f'FD decoded tensor shape changed: {tuple(prediction.shape)}')
    if tuple(prediction.shape[-2:]) != (256, 512):
        raise RuntimeError(f'FD decoder returned a resized canvas instead of native 256x512: {tuple(prediction.shape[-2:])}')
    values: list[np.ndarray] = []
    for index in range(CHUNK + 1):
        frame = prediction[:, index].detach().cpu().float()
        if frame.min().item() < 0.0:
            frame = (frame + 1.0) / 2.0
        frame = frame.clamp(0.0, 1.0)
        values.append((frame * 255.0).round().to(torch.uint8).permute(1, 2, 0).contiguous().numpy())
    result = np.ascontiguousarray(np.stack(values), dtype=np.uint8)
    if result.shape != (CHUNK + 1, 256, 512, 3):
        raise RuntimeError('FD uint8 conversion changed shape')
    return result
