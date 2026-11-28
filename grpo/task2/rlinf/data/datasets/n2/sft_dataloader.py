# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GR00T-N2 supervised (SFT/BC) dataloader over a LeRobot dataset.

Produces the collated batch ``GrootN2.forward`` consumes (``images`` / ``text`` /
``state`` / ``action`` / ``action_mask`` / ``state_keep`` / ``embodiment_id`` /
``num_cond_frames`` / ``num_total_frames`` / ...) by driving the SAME groot N2
``AutoProcessor`` + ``processor.collator`` the rollout/deployment path uses
(:class:`rlinf.models.embodiment.n2.n2_obs_processor.N2RolloutObsProcessor`),
but sourced from a LeRobot demonstration dataset WITH ground-truth actions
instead of live rollout observations.

Per-sample temporal layout is taken from the checkpoint processor's modality
config (``delta_indices``):

* ``video``  : conditioning frame(s) + future frames the world model predicts.
* ``state``  : single anchor frame, split per DOF.
* ``action`` : ``action_horizon`` future steps, split per DOF.
* ``language``: one task-description string.

The processor owns ALL normalization / padding / masking; this module only reads
the raw windows (uint8 video, float32 state/action per DOF, text) and wraps each
sample as a ``VLAStepData``.
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.data.lerobot_paths import resolve_lerobot_dataset_root
from rlinf.utils.logging import get_logger

logger = get_logger()


def _load_n2_processor(model_path: str, embodiment_tag: str, dtype: torch.dtype):
    """Load the checkpoint's groot N2 ``AutoProcessor`` (no model weights).

    Mirrors ``GR00T_N2_ForRLActionPrediction._attach_obs_processor`` so the SFT
    collator uses the exact normalization stats + tokenizer + modality config the
    model trains against. Returns ``(processor, embodiment_tag_obj, language_key)``.
    """
    import os

    import transformers

    from groot.core.data import schema

    # Registers the custom ``GrootN2Processor`` with ``AutoProcessor`` so
    # ``from_pretrained`` can resolve the checkpoint's processor class.
    import groot.core.training.models.n2.processor  # noqa: F401

    from rlinf.models.embodiment.n2.n2_obs_processor import patch_tokenizer_return_dict

    processor_dir = str(model_path)
    if os.path.isfile(os.path.join(processor_dir, "processor", "processor_config.json")):
        processor_dir = os.path.join(processor_dir, "processor")

    processor = transformers.AutoProcessor.from_pretrained(processor_dir)
    processor.train()  # SFT: enable train-time augment + language/state dropout
    patch_tokenizer_return_dict(processor)
    emb_tag = schema.EmbodimentTag(str(embodiment_tag))
    modality_configs = processor.get_modality_configs()[emb_tag.value]
    language_key = modality_configs["language"].modality_keys[0]
    return processor, emb_tag, modality_configs


class N2LeRobotSftDataset(Dataset):
    """LeRobot-backed map dataset yielding per-sample groot N2 ``VLAStepData``.

    Each global index addresses a frame ``t`` within an episode; the sample reads
    the video / state / action temporal windows defined by the processor modality
    config's ``delta_indices`` (clamped at the episode boundary, with the action
    padded-mask recorded so the processor zeroes the loss on clamped steps).
    """

    def __init__(
        self,
        data_path: str,
        processor: Any,
        embodiment_tag: Any,
        modality_configs: dict[str, Any],
        pq_cache_max_episodes: int = 128,
        video_backend: str = "torchcodec",
    ):
        from groot.core.data import types

        self._types = types
        self.data_path = str(data_path)
        self.processor = processor
        self.embodiment_tag = embodiment_tag
        self.language_key = modality_configs["language"].modality_keys[0]
        self._video_backend = str(video_backend)

        self._video_keys = list(modality_configs["video"].modality_keys)
        self._state_keys = list(modality_configs["state"].modality_keys)
        self._action_keys = list(modality_configs["action"].modality_keys)
        self._video_delta = [int(d) for d in modality_configs["video"].delta_indices]
        self._state_delta = [int(d) for d in modality_configs["state"].delta_indices]
        self._action_delta = [int(d) for d in modality_configs["action"].delta_indices]

        self._root = resolve_lerobot_dataset_root(self.data_path)
        self._meta_dir = self._root / "meta"
        with open(self._meta_dir / "info.json") as f:
            self._info = json.load(f)
        self._fps = float(self._info.get("fps", 20))
        self._chunks_size = int(self._info.get("chunks_size") or 1000)
        self._data_tmpl = str(self._info.get("data_path") or "")
        self._video_tmpl = str(self._info.get("video_path") or "")
        self._features = self._info.get("features") or {}

        # Modality.json gives the per-DOF column slices into the monolithic
        # observation.state / action vectors.
        with open(self._meta_dir / "modality.json") as f:
            self._modality_meta = json.load(f)
        self._tasks = self._load_tasks()

        # Resolve the source LeRobot image/video feature for each modality cam.
        self._video_src = self._resolve_video_sources()

        # Build episode index -> length table and global frame offsets.
        self._episodes: list[int] = []
        self._episode_lengths: list[int] = []
        with open(self._meta_dir / "episodes.jsonl") as epf:
            for line in epf:
                if not line.strip():
                    continue
                obj = json.loads(line)
                ep_idx = int(obj.get("episode_index", 0))
                length = None
                for k in ("length", "episode_length", "num_frames", "num_steps"):
                    if obj.get(k) is not None:
                        length = int(obj[k])
                        break
                if length is None:
                    length = self._infer_episode_length(ep_idx)
                self._episodes.append(ep_idx)
                self._episode_lengths.append(length)
        self._episode_starts = [0]
        total = 0
        for n in self._episode_lengths:
            total += int(n)
            self._episode_starts.append(total)
        self._total_frames = int(total)

        self._pq_cache: "dict[int, Any]" = {}
        self._pq_cache_max = max(1, int(pq_cache_max_episodes))

        logger.info(
            "N2 LeRobot SFT dataset: path=%s episodes=%d frames=%d "
            "video_delta=%s action_delta=%s video_keys=%s",
            self.data_path,
            len(self._episodes),
            self._total_frames,
            self._video_delta,
            self._action_delta,
            self._video_keys,
        )

    # ─── meta helpers ────────────────────────────────────────────────────────
    def _load_tasks(self) -> dict[int, str]:
        tasks: dict[int, str] = {}
        tasks_path = self._meta_dir / "tasks.jsonl"
        if tasks_path.exists():
            with open(tasks_path) as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        tasks[int(obj["task_index"])] = str(obj.get("task", ""))
        return tasks

    def _resolve_video_sources(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        video_meta = self._modality_meta.get("video", {})
        for cam in self._video_keys:
            entry = video_meta.get(cam, {})
            src = entry.get("original_key") or f"observation.images.{cam}"
            mapping[cam] = str(src)
        return mapping

    def _get_parquet_path(self, episode_index: int) -> Path:
        ep_chunk = int(episode_index) // self._chunks_size
        rel = self._data_tmpl.format(
            episode_chunk=ep_chunk, episode_index=int(episode_index)
        )
        return (self._root / rel).resolve()

    def _get_video_path(self, episode_index: int, video_src_key: str) -> Path:
        ep_chunk = int(episode_index) // self._chunks_size
        rel = self._video_tmpl.format(
            episode_chunk=ep_chunk,
            video_key=video_src_key,
            episode_index=int(episode_index),
        )
        return (self._root / rel).resolve()

    def _infer_episode_length(self, episode_index: int) -> int:
        import pyarrow.parquet as pq

        return int(pq.read_metadata(str(self._get_parquet_path(episode_index))).num_rows)

    def _get_episode_table(self, episode_index: int):
        episode_index = int(episode_index)
        if episode_index in self._pq_cache:
            return self._pq_cache[episode_index]
        import pyarrow.parquet as pq

        tbl = pq.read_table(str(self._get_parquet_path(episode_index)))
        if len(self._pq_cache) >= self._pq_cache_max:
            self._pq_cache.pop(next(iter(self._pq_cache)))
        self._pq_cache[episode_index] = tbl
        return tbl

    # ─── per-DOF splitting ───────────────────────────────────────────────────
    def _split_per_dof(
        self, vec: np.ndarray, keys: list[str], modality: str
    ) -> dict[str, np.ndarray]:
        """Slice a (T, D) vector into per-DOF (T, width) arrays via modality.json."""
        meta = self._modality_meta.get(modality, {})
        out: dict[str, np.ndarray] = {}
        for key in keys:
            entry = meta.get(key)
            if entry is None:
                raise KeyError(
                    f"modality.json[{modality!r}] missing key {key!r} for {self.data_path}"
                )
            start = int(entry["start"])
            end = int(entry["end"])
            out[key] = np.ascontiguousarray(vec[:, start:end].astype(np.float32))
        return out

    # ─── temporal indexing ───────────────────────────────────────────────────
    @staticmethod
    def _clamp(indices: list[int], length: int) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(indices, dtype=np.int64)
        clamped = np.clip(arr, 0, max(0, length - 1))
        padded_mask = arr > (length - 1)  # True where clamped past episode end
        return clamped, padded_mask

    def _resolve_index(self, idx: int) -> tuple[int, int, int]:
        if idx < 0 or idx >= self._total_frames:
            raise IndexError(f"Index {idx} out of range (len={self._total_frames})")
        ep_pos = bisect.bisect_right(self._episode_starts, idx) - 1
        ep_pos = max(0, min(ep_pos, len(self._episodes) - 1))
        frame_in_ep = idx - self._episode_starts[ep_pos]
        return frame_in_ep, int(self._episodes[ep_pos]), int(self._episode_lengths[ep_pos])

    def _decode_video(
        self, video_path: Path, frame_indices: np.ndarray
    ) -> np.ndarray:
        """Decode frames at integer indices; return (T, H, W, C) uint8."""
        from torchcodec.decoders import VideoDecoder

        decoder = VideoDecoder(
            str(video_path), device="cpu", seek_mode="approximate", dimension_order="NHWC"
        )
        batch = decoder.get_frames_at(indices=[int(i) for i in frame_indices.tolist()])
        arr = batch.data.numpy(force=True)  # (T, H, W, C) uint8
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    def __len__(self) -> int:
        return self._total_frames

    def __getitem__(self, idx: int) -> Any:
        frame_in_ep, episode_index, ep_len = self._resolve_index(int(idx))
        table = self._get_episode_table(episode_index)

        video_idx, _ = self._clamp(
            [frame_in_ep + d for d in self._video_delta], ep_len
        )
        state_idx, _ = self._clamp(
            [frame_in_ep + d for d in self._state_delta], ep_len
        )
        action_idx, action_padded = self._clamp(
            [frame_in_ep + d for d in self._action_delta], ep_len
        )

        # Video: one (T, H, W, C) uint8 stack per camera modality key.
        video: dict[str, np.ndarray] = {}
        for cam, src in self._video_src.items():
            video[cam] = self._decode_video(
                self._get_video_path(episode_index, src), video_idx
            )

        # State / action: read raw monolithic vectors, then split per DOF.
        state_col = table.column("observation.state").to_pylist()
        action_col = table.column("action").to_pylist()
        state_vec = np.asarray(
            [state_col[i] for i in state_idx.tolist()], dtype=np.float32
        )
        action_vec = np.asarray(
            [action_col[i] for i in action_idx.tolist()], dtype=np.float32
        )
        states = self._split_per_dof(state_vec, self._state_keys, "state")
        actions = self._split_per_dof(action_vec, self._action_keys, "action")

        # Language.
        task_index = int(table.column("task_index")[frame_in_ep].as_py())
        text = self._tasks.get(task_index, "")
        languages = {self.language_key: [text]}

        step = self._types.VLAStepData(
            images=video,
            states=states,
            actions=actions,
            languages=languages,
            text=text,
            embodiment=self.embodiment_tag,
        )
        # Record temporal padding so the processor zeroes loss on clamped steps.
        meta = getattr(step, "metadata", None)
        if isinstance(meta, dict):
            meta["_padded_mask_action"] = action_padded
        return step


class N2SftCollator:
    """Run each ``VLAStepData`` through the processor, then the groot collator."""

    def __init__(self, processor: Any):
        self._processor = processor
        self._collate_fn = processor.collator

    def __call__(self, features: list[Any]) -> dict[str, Any]:
        from groot.core.data import types

        processed = []
        for step in features:
            messages = [
                {"type": types.MessageType.EPISODE_STEP.value, "content": step}
            ]
            processed.append(self._processor(messages))
        return self._collate_fn(processed)


def build_n2_sft_dataloader(
    cfg,
    world_size: int,
    rank: int,
    data_paths,
    eval_dataset: bool = False,
):
    """Build the GR00T-N2 SFT dataloader for :class:`FSDPVlaSftWorker`.

    Loads the checkpoint processor (normalization stats + tokenizer + modality
    config), builds a LeRobot map dataset sharded across GPUs with a
    ``DistributedSampler``, and collates via the groot N2 processor + collator so
    each batch matches what ``GrootN2.forward`` (the BC/flow-matching loss)
    consumes. Returns ``(data_loader, data_config)``.
    """
    model_cfg = cfg.actor.model
    embodiment_tag = model_cfg.embodiment_tag
    model_path = str(model_cfg.model_path)
    dtype = torch.bfloat16 if str(model_cfg.get("precision", "bf16")) == "bf16" else torch.float32

    processor, emb_tag, modality_configs = _load_n2_processor(
        model_path, embodiment_tag, dtype
    )
    if eval_dataset:
        processor.eval()

    if isinstance(data_paths, (list, tuple)) and len(data_paths) == 1:
        data_paths = data_paths[0]
    if not isinstance(data_paths, str):
        raise ValueError(
            "GR00T-N2 SFT expects data.train_data_paths to be a single LeRobot "
            f"dataset path; got {type(data_paths)!r}: {data_paths!r}"
        )

    dataset = N2LeRobotSftDataset(
        data_path=str(data_paths),
        processor=processor,
        embodiment_tag=emb_tag,
        modality_configs=modality_configs,
        pq_cache_max_episodes=int(cfg.data.get("parquet_cache_size", 128)),
        video_backend=cfg.data.get("video_backend", "torchcodec"),
    )

    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=not eval_dataset,
        drop_last=not eval_dataset,
        seed=int(cfg.actor.get("seed", cfg.data.get("seed", 42))),
    )
    num_workers = int(cfg.data.get("num_workers", 4))
    prefetch_factor = int(cfg.data.get("prefetch_factor", 4))
    data_loader = StatefulDataLoader(
        dataset,
        batch_size=cfg.actor.micro_batch_size,
        sampler=sampler,
        drop_last=not eval_dataset,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        collate_fn=N2SftCollator(processor),
    )
    return data_loader, {"num_samples": len(dataset)}
