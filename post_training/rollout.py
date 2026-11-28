from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Iterator
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

def _decode_rgb_video(path: Path) -> np.ndarray:
    import av
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f'rollout video is not an ordinary file: {path}')
    frames: list[np.ndarray] = []
    with av.open(str(path), mode='r') as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format='rgb24'))
    result = np.stack(frames, axis=0)
    if result.shape != (FRAMES_PER_TRAJECTORY, 256, 256, 3):
        raise RuntimeError(f'rollout video has wrong decoded shape {result.shape}: {path}')
    return np.ascontiguousarray(result, dtype=np.uint8)

def _axisangle7_to_rot6d10(actions: np.ndarray) -> torch.Tensor:
    from cosmos_framework.data.generator.action.pose_utils import convert_rotation
    raw = torch.from_numpy(np.ascontiguousarray(actions)).float()
    matrix = convert_rotation(raw[:, 3:6], input_format='axisangle', output_format='matrix')
    rotation = convert_rotation(matrix, input_format='matrix', output_format='rot6d')
    result = torch.cat((raw[:, :3], rotation, raw[:, 6:7]), dim=-1)
    if tuple(result.shape) != (16, 10) or not torch.isfinite(result).all():
        raise RuntimeError('FD action conversion did not produce finite [16,10] actions')
    return result

class PostActionRolloutFDDataset(torch.utils.data.Dataset):
    """450k windows from train replicas 0..3 with explicit x0 alignment."""

    def __init__(self, root: str) -> None:
        from cosmos_framework.data.generator.action.domain_utils import get_domain_id
        root_path = Path(root)
        self.root = root_path
        split = load_replica_split(root_path)
        self.episodes = tuple((int(value) for value in split['train']))
        if len(self.episodes) != FD_TRAIN_EPISODES or len(set(self.episodes)) != len(self.episodes):
            raise RuntimeError('FD training episode list is not exactly 2000 unique trajectories')
        self._heldout = frozenset((int(value) for value in split['heldout']))
        if set(self.episodes) & self._heldout:
            raise RuntimeError('FD evaluation trajectory leaked into training')
        task_rows = [json.loads(line) for line in (root_path / 'meta/tasks.jsonl').read_text().splitlines()]
        self.tasks = {int(row['task_index']): str(row['task']) for row in task_rows}
        if set(self.tasks) != set(range(10)):
            raise RuntimeError('rollout task table is not the exact ten-task Spatial table')
        self._cache_episode: int | None = None
        self._cache: dict[str, Any] | None = None
        self._domain_id = int(get_domain_id('libero'))

    def __len__(self) -> int:
        return FD_TRAIN_WINDOWS

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        return [(position * FD_WINDOWS_PER_TRAJECTORY, FD_WINDOWS_PER_TRAJECTORY) for position in range(len(self.episodes))]

    def _video_path(self, episode: int, key: str) -> Path:
        return self.root / f'videos/chunk-{episode // 1000:03d}/{key}/episode_{episode:06d}.mp4'

    def _load_episode(self, episode: int) -> dict[str, Any]:
        if episode in self._heldout:
            raise RuntimeError(f'held-out episode {episode} cannot be loaded for FD training')
        if self._cache_episode == episode and self._cache is not None:
            return self._cache
        sidecar_path = self.root / f'paired_capture/episode_{episode:06d}.npz'
        if sidecar_path.is_symlink() or not sidecar_path.is_file():
            raise RuntimeError(f'FD sidecar is not an ordinary file: {sidecar_path}')
        with np.load(sidecar_path, allow_pickle=False) as capture:
            if int(capture['schema_version'].item()) != 2 or str(capture['video_frame_alignment'].item()) != 'post_action' or (int(capture['replica'].item()) not in range(4)):
                raise RuntimeError(f'FD train sidecar identity changed: {sidecar_path}')
            result = {'actions': np.asarray(capture['actions'], dtype=np.float32).copy(), 'front_x0': np.asarray(capture['x0_front'], dtype=np.uint8).copy(), 'wrist_x0': np.asarray(capture['x0_wrist'], dtype=np.uint8).copy(), 'task_id': int(capture['task_id'].item()), 'task_name': str(capture['task_name'].item())}
        if result['actions'].shape != (FRAMES_PER_TRAJECTORY, 7):
            raise RuntimeError(f'FD sidecar action shape changed: {sidecar_path}')
        if result['task_name'] != self.tasks[result['task_id']]:
            raise RuntimeError(f'FD sidecar task prompt changed: {sidecar_path}')
        result['front_post'] = _decode_rgb_video(self._video_path(episode, _FRONT))
        result['wrist_post'] = _decode_rgb_video(self._video_path(episode, _WRIST))
        self._cache_episode = episode
        self._cache = result
        return result

    @staticmethod
    def _state_window(x0: np.ndarray, post: np.ndarray, start: int) -> np.ndarray:
        if start == 0:
            states = np.concatenate((x0[None], post[:16]), axis=0)
        else:
            states = post[start - 1:start + 16]
        if states.shape != (17, 256, 256, 3):
            raise RuntimeError(f'FD state window has wrong shape {states.shape} at start={start}')
        return states

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if index not in range(len(self)):
            raise IndexError(index)
        (episode_position, start) = divmod(int(index), FD_WINDOWS_PER_TRAJECTORY)
        episode = self.episodes[episode_position]
        data = self._load_episode(episode)
        front = self._state_window(data['front_x0'], data['front_post'], start)
        wrist = self._state_window(data['wrist_x0'], data['wrist_post'], start)
        concat = np.concatenate((front, wrist), axis=2)
        video = torch.from_numpy(np.ascontiguousarray(concat)).permute(3, 0, 1, 2)
        action = _axisangle7_to_rot6d10(data['actions'][start:start + 16])
        return {'ai_caption': data['task_name'], 'video': video, 'action': action, 'conditioning_fps': torch.tensor(20, dtype=torch.long), 'mode': 'forward_dynamics', 'domain_id': torch.tensor(self._domain_id, dtype=torch.long), 'viewpoint': 'concat_view', 'idle_frames': torch.tensor(0, dtype=torch.long), 'additional_view_description': 'The left half shows the third-person view; the right half shows the wrist-mounted camera.'}

_FRONT = "observation.images.image"
_WRIST = "observation.images.wrist_image"
FRAMES_PER_TRAJECTORY = 240
FD_TRAIN_EPISODES = 2000
FD_WINDOWS_PER_TRAJECTORY = 225
FD_TRAIN_WINDOWS = FD_TRAIN_EPISODES * FD_WINDOWS_PER_TRAJECTORY
def load_replica_split(root):
    value = json.loads((root / "meta/replica_split.json").read_text())
    train = value.get("train", value.get("train_episode_indices"))
    heldout = value.get("heldout", value.get("validation_episode_indices"))
    if train is None or heldout is None:
        raise ValueError("Explicit training and heldout episode lists required")
    if len(train) != 2000 or len(heldout) != 500 or set(train) & set(heldout):
        raise ValueError("Training/heldout split changed")
    return dict(value, train=train, heldout=heldout)
