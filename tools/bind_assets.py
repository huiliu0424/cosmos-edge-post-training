"""Bind verified public reward, reset and language assets to a GRPO recipe."""
import argparse
import copy
import json
import os
from pathlib import Path
from tools.download_assets import ROOT, sha256, verify_package


def bind_assets(recipe, assets_root, records):
    result = copy.deepcopy(recipe)
    train = result['env']['train']
    task = train['task_id']
    if task not in (1, 2):
        raise ValueError('Expected Task1 or Task2')
    root = Path(assets_root).resolve()
    names = ['reward', 'language', f'reset-task{task}']
    for name in names:
        if not records[name].get('public'):
            raise ValueError('Asset is not published')
        verify_package(root / name, records[name])
    pool = root / f'reset-task{task}'
    identity = json.loads((pool / 'POOL_MANIFEST.json').read_text())['identity']
    if identity['task_id'] != task or identity['language_cache_id'] != train['language_cache_id']:
        raise ValueError('Reset pool task identity differs')
    reward = str(root / 'reward/checkpoint.pt')
    actual = sha256(reward)
    if actual != train['reward_model']['checkpoint_sha256']:
        raise ValueError('Reward checkpoint differs from recipe')
    train.update(initial_observation_pool_path=str(pool),
                 initial_observation_pool_manifest_sha256=sha256(pool / 'POOL_MANIFEST.json'),
                 initial_observation_pool_completion_sha256=sha256(pool / 'POOL_COMPLETE.json'))
    train['reward_model'].update(model_path=reward, checkpoint_uri=reward)
    result['runner']['task2_fd10000_imagined_checkpoint_contract']['reward_model_uri'] = reward
    for role in ['actor', 'rollout']:
        result[role]['model'].update(language_cache_manifest_path=str(root / 'language/cache.manifest.json'),
                                    language_cache_manifest_sha256=sha256(root / 'language/cache.manifest.json'))
    return result, {'EDGE_RELEASE_RM_URI': reward}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    if args.config.stat().st_mode & 0o077:
        raise ValueError('Private configuration must have mode 0600')
    config = json.loads(args.config.read_text())
    recipe = json.loads(Path(config['recipe']).read_text())
    records = json.loads((ROOT / 'assets.json').read_text())['assets']
    recipe, environment = bind_assets(recipe, config['assets_root'], records)
    os.umask(0o077)
    output = Path(config['output'])
    environment_output = Path(config['environment_output'])
    for path, value in [(output, recipe), (environment_output, environment)]:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with path.open('x') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')
    print('Assets verified and bound. Merge the environment output into the worker environment; deployment bindings remain required.')


if __name__ == '__main__':
    main()
