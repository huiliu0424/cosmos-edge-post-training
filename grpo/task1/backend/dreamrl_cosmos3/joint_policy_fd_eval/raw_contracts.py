from typing import Any
CHUNK=16
BASE_SEED=42
def policy_options() -> dict[str, Any]:
    return {'action_chunk_size': CHUNK, 'raw_action_dim': 10, 'max_action_dim': 64, 'image_size': 256, 'fps': 20, 'eval_num_steps': 4, 'eval_seed': BASE_SEED, 'eval_sampler': 'deterministic_flow', 'train_num_steps': 4, 'stochastic_denoise_steps': 3, 'flow_shift': 5.0, 'noise_level': 0.5, 'denoise_step_order': [2, 1, 0], 'format_prompt_as_json': True, 'action_normalization': 'quantile_rot', 'binarize_gripper': True, 'stateless_trajectory_rng': True, 'trajectory_rng_diagnostic': True, 'weight_source': 'regular'}
