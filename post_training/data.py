from collections import OrderedDict
import hashlib
import json
import os
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info
from .contracts import ROLLOUT_ROOT, SEED, SPAN, windows_per_rank, window_start_count

def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, (SEED, *parts))).encode()).digest()[:4], 'little')

class WindowSource:

    def __init__(self, model):
        from cosmos_framework.data.generator.action.transforms import ActionTransformPipeline
        from .rollout import PostActionRolloutFDDataset
        self.source = PostActionRolloutFDDataset(str(ROLLOUT_ROOT))
        self.transform = ActionTransformPipeline(tokenizer_config=model.config.vlm_config.tokenizer, cfg_dropout_rate=0.0, max_action_dim=64, append_viewpoint_info=True, append_duration_fps_timestamps=True, append_resolution_info=True, append_idle_frames=False, format_prompt_as_json=False)
        split = json.loads((ROLLOUT_ROOT / 'meta/replica_split.json').read_text())
        allowed = set(self.source.episodes)
        self.by_task = {task: [int(r['episode_index']) for r in split['episodes'] if int(r['task_id']) == task and int(r['episode_index']) in allowed] for task in range(10)}
        if any((len(v) != 200 for v in self.by_task.values())):
            raise RuntimeError('Expected exactly 200 training episodes for every task')
        self.cache = OrderedDict()
        self.boundary_cache = None
        if os.environ.get('ONLINE_DMD_BOUNDARY_CACHE'):
            from .cache import BoundaryCache
            self.boundary_cache = BoundaryCache(os.environ['ONLINE_DMD_BOUNDARY_CACHE'], os.environ['ONLINE_DMD_BOUNDARY_CACHE_SHA256'], allowed)

    def windows(self, phase, step, rank):
        rng = np.random.RandomState(seed_for('windows', phase, step, rank))
        for number in range(windows_per_rank(SPAN)):
            task = int(rng.randint(10))
            episode = self.by_task[task][int(rng.randint(200))]
            start = int(rng.randint(window_start_count(SPAN)))
            if self.boundary_cache is not None:
                (raw, boundary) = self.boundary_cache.get(episode, start)
                yield (episode, start, number, raw, boundary)
                continue
            if episode not in self.cache:
                self.cache[episode] = self.source._load_episode(episode)
                if len(self.cache) > 8:
                    self.cache.popitem(last=False)
            raw = self.cache[episode]
            self.cache.move_to_end(episode)
            boundary = np.concatenate((raw['front_x0'], raw['wrist_x0']), axis=1) if start == 0 else np.concatenate((raw['front_post'][16 * start - 1], raw['wrist_post'][16 * start - 1]), axis=1)
            yield (episode, start, number, raw, np.ascontiguousarray(boundary))

    def supervised_batch(self, boundary, episode, raw, block):
        if episode not in self.cache:
            self.cache[episode] = self.source._load_episode(episode)
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(episode)
        target = self.cache[episode]
        if not np.array_equal(target['actions'][16 * block:16 * (block + 1)], raw['actions'][16 * block:16 * (block + 1)]):
            raise RuntimeError('Cached actions differ from supervised target actions')
        return self.batch(boundary, raw, block, future=target_video(boundary, target, block))

    def batch(self, boundary, raw, block, future=None):
        from cosmos_framework.data.generator.joint_dataloader import custom_collate_fn
        from cosmos_framework.utils import misc
        from .rollout import _axisangle7_to_rot6d10
        image = torch.from_numpy(np.ascontiguousarray(boundary)).permute(2, 0, 1)
        row = dict(ai_caption=raw['task_name'], video=image[:, None].repeat(1, 17, 1, 1) if future is None else torch.from_numpy(future).permute(3, 0, 1, 2), action=_axisangle7_to_rot6d10(raw['actions'][16 * block:16 * (block + 1)]), conditioning_fps=torch.tensor(20), mode='forward_dynamics', domain_id=torch.tensor(self.source._domain_id), viewpoint='concat_view', idle_frames=torch.tensor(0), additional_view_description='The left half shows the third-person view; the right half shows the wrist-mounted camera.')
        transformed = self.transform(row, 256)
        return misc.to(custom_collate_fn([transformed]), device='cuda')

def target_video(boundary, raw, block):
    """Post-action frames 16*b..16*(b+1)-1 follow the supplied online boundary."""
    front = raw['front_post'][16 * block:16 * (block + 1)]
    wrist = raw['wrist_post'][16 * block:16 * (block + 1)]
    if len(front) != 16 or len(wrist) != 16:
        raise RuntimeError('Incomplete supervised block')
    return np.ascontiguousarray(np.concatenate((boundary[None], np.concatenate((front, wrist), axis=2)), axis=0))
