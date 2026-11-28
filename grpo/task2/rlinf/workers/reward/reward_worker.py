# Copyright 2025 The RLinf Authors.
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

import asyncio
import csv
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.utils.data import DataLoader, DistributedSampler

from rlinf.data.datasets.reward_model import RewardBinaryDataset
from rlinf.data.io_struct import RolloutResult
from rlinf.data.tokenizers import hf_tokenizer
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.models.embodiment.reward import get_reward_model_class
from rlinf.scheduler import (
    Channel,
    Cluster,
    FlexiblePlacementStrategy,
    NodePlacementStrategy,
    Worker,
)
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.down_sampling import down_sample_batch
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.placement import (
    HybridComponentPlacement,
)
from rlinf.utils.utils import (
    clear_memory,
)

_PAIRED_AUDIT_EPISODES = 500
_PAIRED_AUDIT_TRAJECTORY_SHAPE = (240, 256, 256, 3)
_PAIRED_AUDIT_CODEC_FPS = 20
_PAIRED_AUDIT_LOCAL_ROOT = Path("/tmp/dreamrl-paired-audit")
_PAIRED_AUDIT_RUN_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def _decode_paired_audit_video(path: Path) -> np.ndarray:
    """Decode one canonical post-action x1..x240 RGB trajectory."""

    import av

    if not path.is_file():
        raise FileNotFoundError(path)
    frames = np.empty(_PAIRED_AUDIT_TRAJECTORY_SHAPE, dtype=np.uint8)
    count = 0
    with av.open(str(path), mode="r") as container:
        streams = container.streams.video
        if len(streams) != 1:
            raise ValueError(f"{path} must contain exactly one video stream")
        for frame in container.decode(streams[0]):
            if count == len(frames):
                raise ValueError(f"{path} contains more than 240 video frames")
            image = frame.to_ndarray(format="rgb24")
            if image.shape != _PAIRED_AUDIT_TRAJECTORY_SHAPE[1:]:
                raise ValueError(
                    f"{path} frame {count} has shape {image.shape}, expected "
                    f"{_PAIRED_AUDIT_TRAJECTORY_SHAPE[1:]}"
                )
            if image.dtype != np.uint8:
                raise TypeError(f"{path} frame {count} is not uint8 RGB")
            frames[count] = image
            count += 1
    if count != len(frames):
        raise ValueError(f"{path} contains {count} video frames, expected 240")
    return frames


def _dreamdojo_mediapy() -> Any:
    """Import mediapy from the DreamDojo runtime without shadowing RM packages."""

    raw_python = os.environ.get("DREAMRL_DREAMDOJO_PYTHON")
    if not raw_python:
        raise RuntimeError("DREAMRL_DREAMDOJO_PYTHON is required for codec reuse")
    python = Path(raw_python)
    if not python.is_absolute() or not python.is_file():
        raise RuntimeError("DREAMRL_DREAMDOJO_PYTHON is not a file")
    completed = subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = [line for line in completed.stdout.splitlines() if line]
    if completed.returncode != 0 or len(lines) != 1:
        raise RuntimeError("could not resolve DreamDojo site-packages")
    site_packages = Path(lines[0]).resolve(strict=True)
    if not site_packages.is_dir():
        raise RuntimeError("DreamDojo site-packages is not a directory")

    # Deliberately append after the reward runtime. Torch and the RM stack have
    # already been imported from that runtime and must not be shadowed.
    sys.path.append(str(site_packages))
    mediapy = importlib.import_module("mediapy")
    module_file = Path(str(mediapy.__file__)).resolve(strict=True)
    if not module_file.is_relative_to(site_packages):
        raise RuntimeError("mediapy was not imported from the DreamDojo runtime")
    return mediapy


def _codec_roundtrip_paired_audit_frames(
    front: np.ndarray,
    wrist: np.ndarray,
    *,
    output_dir: Path,
    mediapy: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the historical per-view mediapy MP4 -> PyAV RGB24 transport."""

    raw_front = _validate_paired_audit_frames(front, "codec raw WM front")
    raw_wrist = _validate_paired_audit_frames(wrist, "codec raw WM wrist")
    output_dir.mkdir(exist_ok=False)
    decoded: list[np.ndarray] = []
    for name, frames in (("front", raw_front), ("wrist", raw_wrist)):
        path = output_dir / f"{name}.mp4"
        mediapy.write_video(str(path), frames, fps=_PAIRED_AUDIT_CODEC_FPS)
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"mediapy did not write a regular {name} video")

        import av

        with av.open(str(path), mode="r") as container:
            streams = container.streams.video
            if len(streams) != 1 or streams[0].average_rate is None:
                raise ValueError(f"codec {name} video must have one timed stream")
            if float(streams[0].average_rate) != float(_PAIRED_AUDIT_CODEC_FPS):
                raise ValueError(f"codec {name} video is not 20 FPS")
        decoded.append(_decode_paired_audit_video(path))
    return decoded[0], decoded[1]


def _paired_audit_score_arrays(
    scored: Any, *, label: str, batch_size: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(scored, Mapping):
        raise TypeError(f"{label} model output must be a mapping")
    logits = _paired_audit_numpy(scored.get("logits"))
    probabilities = _paired_audit_numpy(scored.get("success_probabilities"))
    if logits.shape != (batch_size, 45, 2) or probabilities.shape != (
        batch_size,
        45,
    ):
        raise ValueError(
            f"{label} model must return logits ({batch_size},45,2) and "
            f"probabilities ({batch_size},45), got "
            f"{logits.shape}/{probabilities.shape}"
        )
    return logits, probabilities


def _paired_audit_real_anchor_comparison(
    left_logits: np.ndarray,
    left_probabilities: np.ndarray,
    right_logits: np.ndarray,
    right_probabilities: np.ndarray,
) -> dict[str, Any]:
    """Describe exactness and numeric drift for one repeated real trajectory."""

    if left_logits.shape != right_logits.shape or left_probabilities.shape != (
        right_probabilities.shape
    ):
        raise ValueError("paired audit real anchor shapes differ")
    logits_delta = np.abs(
        left_logits.astype(np.float64) - right_logits.astype(np.float64)
    )
    probabilities_delta = np.abs(
        left_probabilities.astype(np.float64) - right_probabilities.astype(np.float64)
    )
    return {
        "bit_exact": bool(
            np.array_equal(left_logits, right_logits)
            and np.array_equal(left_probabilities, right_probabilities)
        ),
        "logits_max_abs_diff": float(logits_delta.max(initial=0.0)),
        "probabilities_max_abs_diff": float(probabilities_delta.max(initial=0.0)),
    }


def _load_paired_audit_wm_sidecar(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load lossless DreamDojo front+wrist frames from one node-local sidecar."""

    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as payload:
        missing = {
            "front",
            "wrist",
            "actions",
            "wm_x0_front",
            "wm_x0_wrist",
        }.difference(payload.files)
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")
        front = np.asarray(payload["front"])
        wrist = np.asarray(payload["wrist"])
        actions = np.asarray(payload["actions"])
        wm_x0_front = np.asarray(payload["wm_x0_front"])
        wm_x0_wrist = np.asarray(payload["wm_x0_wrist"])
    if actions.shape != (240, 7) or actions.dtype != np.float32:
        raise ValueError(f"{path} actions must be float32 with shape (240, 7)")
    if not np.isfinite(actions).all():
        raise ValueError(f"{path} actions contain a non-finite value")
    for name, image in (
        ("wm_x0_front", wm_x0_front),
        ("wm_x0_wrist", wm_x0_wrist),
    ):
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError(f"{path} {name} must be uint8 256x256 RGB")
    return front, wrist, actions, wm_x0_front, wm_x0_wrist


def _paired_audit_x0_sha256(image: Any, *, label: str) -> str:
    pixels = np.asarray(image)
    if pixels.shape != (256, 256, 3) or pixels.dtype != np.uint8:
        raise ValueError(f"{label} must be uint8 256x256 RGB")
    return hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()


def _paired_audit_expected_sha256(source: Mapping[str, Any], key: str) -> str:
    value = source.get(key)
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"paired audit {key} must be lowercase SHA256")
    return value


def _validate_paired_audit_x0_pair(
    source: Mapping[str, Any],
    *,
    real_front: np.ndarray,
    real_wrist: np.ndarray,
    wm_front: np.ndarray,
    wm_wrist: np.ndarray,
) -> None:
    images = {
        "real_x0_front_sha256": real_front,
        "real_x0_wrist_sha256": real_wrist,
        "wm_x0_front_sha256": wm_front,
        "wm_x0_wrist_sha256": wm_wrist,
    }
    for key, image in images.items():
        expected = _paired_audit_expected_sha256(source, key)
        actual = _paired_audit_x0_sha256(image, label=key.removesuffix("_sha256"))
        if actual != expected:
            raise ValueError(f"paired audit {key} differs from its pixels")
    if not np.array_equal(real_front, wm_front) or not np.array_equal(
        real_wrist, wm_wrist
    ):
        raise ValueError("paired audit real and WM x0 are not pixel-identical")


def _validate_paired_audit_actions(
    source: Mapping[str, Any], actions: Any
) -> np.ndarray:
    array = np.asarray(actions)
    if array.shape != (240, 7) or array.dtype != np.float32:
        raise ValueError("paired audit actions must be float32 with shape (240, 7)")
    if not np.isfinite(array).all():
        raise ValueError("paired audit actions contain a non-finite value")
    expected = _paired_audit_expected_sha256(source, "actions_sha256")
    actual = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
    if actual != expected:
        raise ValueError("paired audit actions_sha256 differs from its actions")
    return array


def _load_paired_audit_capture(
    root: Path, record: Mapping[str, Any], policy_version: int
) -> Any:
    from scripts.n2_rl.run_panda_paired_wm_rm_audit import (
        load_capture_manifest_record,
    )

    return load_capture_manifest_record(
        root,
        record,
        expected_policy_version=policy_version,
    )


def _write_paired_audit_video(
    path: Path,
    front: np.ndarray,
    wrist: np.ndarray,
    identity: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> None:
    from rlinf.utils.dreamdojo_smoke_artifacts import _write_video

    _write_video(path, front, wrist, identity, summary)


def _write_paired_audit_png(path: Path, image: np.ndarray) -> None:
    from rlinf.utils.dreamdojo_smoke_artifacts import _write_png

    _write_png(path, image)


def _validate_paired_audit_frames(value: Any, name: str) -> np.ndarray:
    frames = np.asarray(value)
    if frames.shape != _PAIRED_AUDIT_TRAJECTORY_SHAPE:
        raise ValueError(
            f"{name} has shape {frames.shape}, expected "
            f"{_PAIRED_AUDIT_TRAJECTORY_SHAPE}"
        )
    if frames.dtype != np.uint8:
        raise TypeError(f"{name} must be uint8 RGB")
    return frames


def _resolve_paired_audit_path(root: Path, value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty relative path")
    relative = Path(value)
    if relative.is_absolute():
        raise ValueError(f"{name} must be relative to its declared root")
    resolved_root = root.resolve()
    resolved = (resolved_root / relative).resolve()
    if resolved_root not in resolved.parents:
        raise ValueError(f"{name} escapes its declared root")
    return resolved


def _load_paired_audit_manifest(
    manifest: str | os.PathLike[str] | Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(manifest, (str, os.PathLike)):
        path = Path(manifest)
        records = []
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line:
                raise ValueError(f"blank line in {path} at line {line_number}")
            value = json.loads(line)
            if not isinstance(value, Mapping):
                raise ValueError(f"{path} line {line_number} is not a record")
            records.append(dict(value))
        return records
    records = list(manifest)
    if not all(isinstance(record, Mapping) for record in records):
        raise TypeError("paired audit manifest rows must be mappings")
    return [dict(record) for record in records]


def _paired_audit_int(record: Mapping[str, Any], key: str) -> int:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"paired audit {key} must be an integer")
    return int(value)


def _paired_audit_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _paired_audit_json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot JSON encode {type(value).__name__}")


def _paired_audit_json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        indent=indent,
        sort_keys=True,
        default=_paired_audit_json_default,
    )


def _write_paired_audit_rm_trace(
    json_path: Path,
    csv_path: Path,
    *,
    identity: Mapping[str, Any],
    audit: Mapping[str, Any],
) -> None:
    payload = {
        "format": "panda_paired_rm_audit",
        "format_version": 1,
        "identity": dict(identity),
        **dict(audit),
    }
    with json_path.open("x", encoding="utf-8") as handle:
        handle.write(_paired_audit_json(payload, indent=2) + "\n")

    fieldnames = [
        "window_index",
        "end",
        "frame_start",
        "frame_end",
        "logit_not_success",
        "logit_success",
        "probability",
        "threshold",
        "score_gte_threshold",
        "running_top2_mean",
        "is_final_top2",
        "top2_window_indices",
        "top2_mean",
        "terminal_reward",
        "first_true_window",
    ]
    top2_indices = list(audit["top2_window_indices"])
    top2_set = set(top2_indices)
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(int(audit["window_count"])):
            frame_range = audit["frame_ranges"][index]
            logits = audit["logits"][index]
            running = audit["running_top2_mean"][index]
            writer.writerow(
                {
                    "window_index": index,
                    "end": audit["window_ends_exclusive"][index],
                    "frame_start": frame_range["start_frame_one_based"],
                    "frame_end": frame_range["end_frame_one_based"],
                    "logit_not_success": logits[0],
                    "logit_success": logits[1],
                    "probability": audit["probabilities"][index],
                    "threshold": audit["threshold"],
                    "score_gte_threshold": audit["score_gte_threshold"][index],
                    "running_top2_mean": "" if running is None else running,
                    "is_final_top2": index in top2_set,
                    "top2_window_indices": json.dumps(top2_indices),
                    "top2_mean": audit["top2_mean"],
                    "terminal_reward": audit["terminal_reward"],
                    "first_true_window": (
                        ""
                        if audit["first_true_window"] is None
                        else audit["first_true_window"]
                    ),
                }
            )


def _write_paired_audit_episode_artifacts(
    rank_dir: Path,
    *,
    source: Mapping[str, Any],
    real_x0_front: np.ndarray,
    real_x0_wrist: np.ndarray,
    wm_x0_front: np.ndarray,
    wm_x0_wrist: np.ndarray,
    actions: np.ndarray,
    real_front: np.ndarray,
    real_wrist: np.ndarray,
    wm_front: np.ndarray,
    wm_wrist: np.ndarray,
    real_rm: Mapping[str, Any],
    wm_rm: Mapping[str, Any],
) -> dict[str, str]:
    from rlinf.utils.dreamdojo_smoke_artifacts import build_rm_window_summary

    episode_index = _paired_audit_int(source, "episode_index")
    episode_dir = rank_dir / f"episode_{episode_index:06d}"
    episode_dir.mkdir(exist_ok=False)
    identity = dict(source)

    _validate_paired_audit_x0_pair(
        source,
        real_front=real_x0_front,
        real_wrist=real_x0_wrist,
        wm_front=wm_x0_front,
        wm_wrist=wm_x0_wrist,
    )
    actions = _validate_paired_audit_actions(source, actions)

    for name, image in (
        ("real_x0_front", real_x0_front),
        ("real_x0_wrist", real_x0_wrist),
        ("wm_x0_front", wm_x0_front),
        ("wm_x0_wrist", wm_x0_wrist),
    ):
        _write_paired_audit_png(episode_dir / f"{name}.png", np.asarray(image))
    np.save(episode_dir / "actions.npy", actions, allow_pickle=False)
    with (episode_dir / "identity.json").open("x", encoding="utf-8") as handle:
        handle.write(_paired_audit_json(identity, indent=2) + "\n")

    for prefix, front, wrist, audit in (
        ("real", real_front, real_wrist, real_rm),
        ("wm", wm_front, wm_wrist, wm_rm),
    ):
        summary = build_rm_window_summary(
            audit["probabilities"], float(audit["threshold"])
        )
        if (
            summary["terminal_reward"] != audit["terminal_reward"]
            or (
                None
                if summary["first_true_window"] is None
                else summary["first_true_window"]["window_index"]
            )
            != audit["first_true_window"]
        ):
            raise ValueError(f"{prefix} RM timeline differs from canonical audit")
        _write_paired_audit_rm_trace(
            episode_dir / f"{prefix}_rm.json",
            episode_dir / f"{prefix}_rm.csv",
            identity=identity,
            audit=audit,
        )
        _write_paired_audit_video(
            episode_dir / f"{prefix}.mp4",
            front,
            wrist,
            identity,
            summary,
        )

    relative_dir = Path(rank_dir.name) / episode_dir.name
    return {
        "real_video": (relative_dir / "real.mp4").as_posix(),
        "wm_video": (relative_dir / "wm.mp4").as_posix(),
        "real_rm_json": (relative_dir / "real_rm.json").as_posix(),
        "real_rm_csv": (relative_dir / "real_rm.csv").as_posix(),
        "wm_rm_json": (relative_dir / "wm_rm.json").as_posix(),
        "wm_rm_csv": (relative_dir / "wm_rm.csv").as_posix(),
        "real_x0_front": (relative_dir / "real_x0_front.png").as_posix(),
        "real_x0_wrist": (relative_dir / "real_x0_wrist.png").as_posix(),
        "wm_x0_front": (relative_dir / "wm_x0_front.png").as_posix(),
        "wm_x0_wrist": (relative_dir / "wm_x0_wrist.png").as_posix(),
        "actions": (relative_dir / "actions.npy").as_posix(),
        "identity": (relative_dir / "identity.json").as_posix(),
    }


def _sha256_paired_audit_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _publish_paired_audit_file(source: Path, destination: Path) -> str:
    if destination.exists():
        raise FileExistsError(destination)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.tmp-", dir=destination.parent
    )
    temporary = Path(temporary_name)
    digest = hashlib.sha256()
    try:
        with (
            os.fdopen(descriptor, "wb") as output_handle,
            source.open("rb") as input_handle,
        ):
            for chunk in iter(lambda: input_handle.read(8 * 1024 * 1024), b""):
                output_handle.write(chunk)
                digest.update(chunk)
            output_handle.flush()
            os.fsync(output_handle.fileno())
        temporary.chmod(0o444)
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return digest.hexdigest()


class RewardWorker(Worker):
    """Reward Worker for inference during reasoning and agentic RL training."""

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        self.cfg = cfg
        self.placement = HybridComponentPlacement(cfg, Cluster())

    def init_worker(self):
        self.total_batch_size_per_dp = (
            self.cfg.data.rollout_batch_size
            * self.cfg.algorithm.get("group_size", 1)
            // self._world_size
        )
        self.do_down_sampling = self.cfg.algorithm.get("down_sampling", {}).get(
            "do_down_sampling", False
        )
        if self.do_down_sampling:
            self.down_sampling_config = self.cfg.algorithm.get("down_sampling", {}).get(
                "down_sampling_config", {}
            )

        if self.cfg.reward.use_reward_model:
            raise NotImplementedError
        else:
            from rlinf.algorithms.rewards import get_rule_based_reward_class

            self.rule_based_reward = get_rule_based_reward_class(
                self.cfg.reward.reward_type
            )(self.cfg.reward)

        if self.cfg.reward.get("tokenizer", None) is not None:
            self.tokenizer = hf_tokenizer(self.cfg.reward.tokenizer.tokenizer_model)

    @Worker.timer("compute_rewards")
    def compute_rewards(
        self, input_channel: Channel, output_channel: Channel, total_batch_size=None
    ):
        """Compute rewards for reasoning/agentic rollout batches.
        This method is used by the generic ``RewardWorker`` path. It consumes
        ``RolloutResult`` objects from ``input_channel`` until this worker has received
        its expected share of sequences, fills missing rewards with rule-based rewards,
        optionally applies down-sampling, and sends the processed ``RolloutResult`` to
        ``output_channel``.
        Unlike the embodied reward path, this method works on text/token rollout data
        and is bounded by ``total_batch_size_per_dp``.
        Args:
            input_channel: Channel that provides ``RolloutResult`` batches.
            output_channel: Channel used to send rewarded ``RolloutResult`` batches.
            total_batch_size: Optional global batch size. If provided, it is divided by
                the reward worker world size to determine this rank's receive quota.
        """
        recv_batch_size = 0
        if total_batch_size is None:
            total_batch_size_per_dp = self.total_batch_size_per_dp
        else:
            assert total_batch_size % self._world_size == 0, (
                f"Total batch size {total_batch_size} is not divisible by world size {self._world_size}"
            )
            total_batch_size_per_dp = total_batch_size // self._world_size
        while recv_batch_size < total_batch_size_per_dp:
            rollout_result: RolloutResult = input_channel.get()
            recv_batch_size += rollout_result.num_sequence
            if rollout_result.rewards is None:
                if self.cfg.reward.use_reward_model:
                    raise NotImplementedError
                else:
                    rollout_result.rewards = self._compute_rule_based_rewards(
                        rollout_result
                    )
            if self.do_down_sampling:
                if rollout_result.response_texts is None:
                    rollout_result.response_texts = [
                        self.tokenizer.decode(ids, skip_special_tokens=True)
                        for ids in rollout_result.response_ids
                    ]
                rollout_result = down_sample_batch(
                    rollout_result, self.down_sampling_config
                )
            # answer is not needed in training
            rollout_result.answers = None

            output_channel.put(rollout_result, async_op=True)

        assert recv_batch_size == total_batch_size_per_dp, (
            f"Expected {total_batch_size_per_dp} sequences from channel, but got {recv_batch_size}"
        )

    def _compute_rule_based_rewards(self, rollout_result: RolloutResult):
        # Decode only the generated tokens; response_ids are already the post-prompt tokens
        texts = rollout_result.response_texts
        if texts is None:
            texts = self.tokenizer.batch_decode(
                rollout_result.response_ids, skip_special_tokens=True
            )

        kwargs = {}
        if getattr(self.cfg.reward, "use_prompt", False):
            prompts = rollout_result.prompt_texts
            if prompts is None:
                prompts = self.tokenizer.batch_decode(
                    rollout_result.prompt_ids, skip_special_tokens=True
                )
            kwargs["prompts"] = prompts
        scores = self.rule_based_reward.get_reward(
            texts, rollout_result.answers, **kwargs
        )
        return (
            torch.as_tensor(scores, dtype=torch.float, device=torch.device("cpu"))
            .view(-1, 1)
            .flatten()
        )


class EmbodiedRewardWorker(Worker):
    """Reward Worker for inference during embodied RL training."""

    @staticmethod
    def launch_for_realworld(
        reward_cfg: dict,
        node_rank: int,
        node_group_label: Optional[str] = None,
        hardware_rank: Optional[int] = None,
        env_idx: int = 0,
        worker_rank: int = 0,
    ):
        """Launch a single-rank reward worker for real-world env inference."""
        cluster = Cluster()
        if hardware_rank is not None:
            placement = FlexiblePlacementStrategy(
                [[hardware_rank]],
                node_group_label=node_group_label,
            )
        elif node_group_label is not None:
            node_group = cluster.get_node_group(node_group_label)
            assert node_group is not None, (
                f"Node group {node_group_label} not found in cluster."
            )
            assert node_rank in node_group.node_ranks, (
                f"Node rank {node_rank} is not in node group {node_group_label}: "
                f"{node_group.node_ranks}"
            )
            placement_node_rank = node_group.node_ranks.index(node_rank)
            placement = NodePlacementStrategy(
                [placement_node_rank], node_group_label=node_group_label
            )
        else:
            placement = NodePlacementStrategy([node_rank])

        standalone_reward_cfg = dict(reward_cfg)
        standalone_reward_cfg["standalone_realworld"] = True
        standalone_cfg = OmegaConf.create({"reward": standalone_reward_cfg})
        return EmbodiedRewardWorker.create_group(standalone_cfg).launch(
            cluster=cluster,
            placement_strategy=placement,
            name=f"EmbodiedRewardWorker-{worker_rank}-{env_idx}",
        )

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        self.cfg = cfg

        self._standalone_realworld = self.cfg.reward.get("standalone_realworld", False)
        self.placement = (
            HybridComponentPlacement(cfg, Cluster())
            if not self._standalone_realworld
            else None
        )

        # Device setup
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        self.device = torch.cuda.current_device()

        if not self._standalone_realworld:
            self.total_num_train_envs = cfg.env.train.total_num_envs
            self.total_num_eval_envs = (
                cfg.env.eval.total_num_envs
                if cfg.env.get("eval", None) is not None
                else 0
            )
            self.num_pipeline_stages = cfg.rollout.pipeline_stage_num
            self.train_batch_size = (
                self.total_num_train_envs // self.num_pipeline_stages
            )
            self.eval_batch_size = self.total_num_eval_envs // self.num_pipeline_stages
        else:
            self.total_num_train_envs = 1
            self.total_num_eval_envs = 1
            self.num_pipeline_stages = 1
            self.train_batch_size = 1
            self.eval_batch_size = 1

        self.enable_offload = self.cfg.reward.get("enable_offload", False)
        self._interact_task = None

        self.reward_threshold = self.cfg.reward.get("reward_threshold", 0.6)
        self._use_reward_prob = self.cfg.reward.get("use_reward_prob", False)

        self.env_decoupled_mode = self.cfg.runner.get("enable_decoupled_mode", False)

        if self.env_decoupled_mode:
            # save the run-time imformation in communicate channel for decoupled mode
            # The batch_router is a dictionary that maps the tag to the list of batch_index.
            self.batch_router = {
                "train_reward_obs": [],
            }

    def model_provider_func(self):
        reward_cls = get_reward_model_class(self.cfg.reward.model.model_type)

        model_cfg = self.cfg.reward.model
        with open_dict(model_cfg):
            model_cfg.num_envs = self.local_num_train_envs
        model = reward_cls(model_cfg)

        return model

    def init_worker(self):
        """Initialize the reward worker for inference."""
        if self._standalone_realworld:
            self.local_num_train_envs = self.total_num_train_envs
        else:
            assert self.train_batch_size % self._world_size == 0, (
                f"train_batch_size ({self.train_batch_size}) must be divisible by "
                f"world_size ({self._world_size})."
            )
            self.local_num_train_envs = self.train_batch_size // self._world_size

        self.model = self.model_provider_func()

        # Move to device and set eval mode
        self.model = self.model.to(self.device)
        self.model.eval()

        if self._standalone_realworld:
            return

    @Worker.timer("compute_rewards")
    async def compute_rewards(self, input_channel: Channel, output_channel: Channel):
        if self.enable_offload:
            self.model.to(self.device)
            self.logger.info(
                "EMBODIED_RM_RESIDENCY state=gpu allocated_bytes=%d reserved_bytes=%d",
                self.torch_platform.memory_allocated(),
                self.torch_platform.memory_reserved(),
            )

        total_last_run_count = 0
        while True:
            merged_data = await self.recv_from(
                group_name=self.cfg.env.group_name,
                channel=input_channel,
                tag="train_reward_obs",
                async_op=True,
                batch_size=self.train_batch_size,
            ).async_wait()
            last_run = merged_data.get("last_run", None)
            last_run_count = int(last_run.sum().item()) if last_run is not None else 0
            rewards = self.compute_image_rewards(observations=merged_data)
            if isinstance(rewards, torch.Tensor):
                rewards = rewards.contiguous()
            self.send_to(
                group_name=self.cfg.env.group_name,
                channel=output_channel,
                data=rewards,
                tag="train_reward_obs",
                async_op=True,
            )
            total_last_run_count += last_run_count
            if total_last_run_count >= self.local_num_train_envs:
                break

        if self.enable_offload:
            self.model.to("cpu")
            clear_memory()
            self.logger.info(
                "EMBODIED_RM_RESIDENCY state=cpu allocated_bytes=%d reserved_bytes=%d",
                self.torch_platform.memory_allocated(),
                self.torch_platform.memory_reserved(),
            )

    def finalize_smoke_artifacts(self) -> list[dict[str, Any]]:
        if int(getattr(self, "_rank", 0)) != 0:
            raise RuntimeError(
                "DreamDojo smoke artifacts must finalize on RM rank zero"
            )
        finalize = getattr(self.model, "finalize_artifact_cycles", None)
        if not callable(finalize):
            raise RuntimeError(
                "DreamDojo smoke artifacts require a finalizable reward model"
            )
        manifests = finalize()
        summaries = [
            {
                "cycle": manifest["cycle"],
                "trajectory_count": manifest["trajectory_count"],
                "policy_version": manifest["policy_version"],
            }
            for manifest in manifests
        ]
        self.logger.info("DREAMDOJO_ARTIFACT_GATE %s", summaries)
        return summaries

    def paired_audit_worker_identity(self) -> dict[str, Any]:
        """Return the physical identity used to route node-local WM sidecars."""

        import ray

        return {
            "worker_rank": int(self._rank),
            "world_size": int(self._world_size),
            "cluster_node_rank": int(self._cluster_node_rank),
            "node_id": str(ray.get_runtime_context().get_node_id()),
        }

    def run_paired_rm_audit_shard(
        self,
        *,
        manifest: str | os.PathLike[str] | Iterable[Mapping[str, Any]],
        real_root: str | os.PathLike[str],
        wm_root: str | os.PathLike[str],
        output_root: str | os.PathLike[str],
    ) -> dict[str, Any]:
        """Score this rank's exact-500 real/WM trajectory pairs.

        ``manifest`` is either the merged JSONL panel or its already-partitioned
        rows.  This worker owns episode ``i`` exactly when
        ``i % world_size == worker_rank``.  The real x1..x240 frames are decoded
        from the LeRobot videos, while the matching DreamDojo frames remain
        lossless in the node-local ``wm_sidecar`` NPZ.
        """

        rank = int(self._rank)
        shared_output_root = Path(output_root)
        if not shared_output_root.is_dir():
            raise FileNotFoundError(
                f"paired audit output_root does not exist: {shared_output_root}"
            )
        rank_name = f"rank_{rank:05d}"
        output = shared_output_root / f"{rank_name}.jsonl"
        archive_output = shared_output_root / f"{rank_name}.tar"
        for destination in (output, archive_output):
            if destination.exists():
                raise FileExistsError(destination)

        identity = self.paired_audit_worker_identity()
        rank = identity["worker_rank"]
        world_size = identity["world_size"]
        if world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError(
                f"invalid paired audit rank/world_size: {rank}/{world_size}"
            )

        records = _load_paired_audit_manifest(manifest)
        by_episode: dict[int, dict[str, Any]] = {}
        for record in records:
            episode_index = _paired_audit_int(record, "episode_index")
            if not 0 <= episode_index < _PAIRED_AUDIT_EPISODES:
                raise ValueError(
                    f"paired audit episode_index {episode_index} is outside 0..499"
                )
            if episode_index in by_episode:
                raise ValueError(
                    f"duplicate paired audit episode_index {episode_index}"
                )
            by_episode[episode_index] = record

        expected_indices = set(range(rank, _PAIRED_AUDIT_EPISODES, world_size))
        provided_indices = set(by_episode)
        full_indices = set(range(_PAIRED_AUDIT_EPISODES))
        if provided_indices not in (expected_indices, full_indices):
            missing = sorted(expected_indices - provided_indices)
            extra = sorted(
                provided_indices - expected_indices
                if len(provided_indices) != _PAIRED_AUDIT_EPISODES
                else []
            )
            raise ValueError(
                "paired audit manifest is not the exact modulo shard or full "
                f"exact500 panel: missing={missing}, extra={extra}"
            )

        local_records = [by_episode[index] for index in sorted(expected_indices)]
        from scripts.n2_rl.run_panda_paired_wm_rm_audit import (
            validate_paired_replica_identity,
            validate_window_scores,
        )

        policy_versions: set[int] = set()
        task_init_identities: set[tuple[int, int]] = set()
        for record in local_records:
            episode_index = _paired_audit_int(record, "episode_index")
            task_id = _paired_audit_int(record, "task_id")
            init_state_id = _paired_audit_int(record, "init_state_id")
            reset_state_id = _paired_audit_int(record, "reset_state_id")
            fifo_entry = _paired_audit_int(record, "fifo_entry")
            validate_paired_replica_identity(record, identity=(task_id, init_state_id))
            policy_version = _paired_audit_int(record, "policy_version")
            if not 0 <= task_id < 10 or not 0 <= init_state_id < 50:
                raise ValueError(
                    f"episode {episode_index} has invalid task/init identity"
                )
            task_init = (task_id, init_state_id)
            if task_init in task_init_identities:
                raise ValueError(f"duplicate paired audit task/init {task_init}")
            task_init_identities.add(task_init)
            expected_reset_state_id = task_id * 50 + init_state_id
            if reset_state_id != expected_reset_state_id:
                raise ValueError(
                    f"episode {episode_index} has the wrong reset_state_id"
                )
            if fifo_entry != reset_state_id:
                raise ValueError(f"episode {episode_index} has the wrong fifo_entry")
            if policy_version < 0:
                raise ValueError(
                    f"episode {episode_index} has a negative policy_version"
                )
            policy_versions.add(policy_version)
            if not isinstance(record.get("real_success"), (bool, np.bool_)):
                raise TypeError(
                    f"episode {episode_index} real_success must be a boolean"
                )
            for key, expected in (
                ("worker_rank", rank),
                ("cluster_node_rank", identity["cluster_node_rank"]),
            ):
                if _paired_audit_int(record, key) != expected:
                    raise ValueError(
                        f"episode {episode_index} {key} does not match RM worker"
                    )
            if record.get("node_id") != identity["node_id"]:
                raise ValueError(
                    f"episode {episode_index} node_id does not match RM worker"
                )
            if "real_rm" in record or "wm_rm" in record:
                raise ValueError(
                    f"episode {episode_index} already contains RM audit output"
                )
        if len(policy_versions) != 1:
            raise ValueError("paired audit shard contains mixed policy_version values")

        threshold = float(self.model.threshold)
        score = getattr(self.model, "score_trajectories_for_audit", None)
        if not callable(score):
            raise RuntimeError(
                "paired audit requires model.score_trajectories_for_audit"
            )
        real_dataset_root = Path(real_root)
        wm_sidecar_root = Path(wm_root)
        results: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(
            prefix=f"panda-paired-rm-{rank_name}-", dir="/tmp"
        ) as temporary_root:
            rank_dir = Path(temporary_root) / rank_name
            rank_dir.mkdir()
            for source in local_records:
                episode_index = _paired_audit_int(source, "episode_index")
                policy_version = _paired_audit_int(source, "policy_version")
                capture = _load_paired_audit_capture(
                    real_dataset_root, source, policy_version
                )
                real_front = _validate_paired_audit_frames(
                    _decode_paired_audit_video(
                        _resolve_paired_audit_path(
                            real_dataset_root,
                            source.get("front_video"),
                            "front_video",
                        )
                    ),
                    f"episode {episode_index} real front",
                )
                real_wrist = _validate_paired_audit_frames(
                    _decode_paired_audit_video(
                        _resolve_paired_audit_path(
                            real_dataset_root,
                            source.get("wrist_video"),
                            "wrist_video",
                        )
                    ),
                    f"episode {episode_index} real wrist",
                )
                (
                    wm_front,
                    wm_wrist,
                    wm_actions,
                    wm_x0_front,
                    wm_x0_wrist,
                ) = _load_paired_audit_wm_sidecar(
                    _resolve_paired_audit_path(
                        wm_sidecar_root,
                        source.get("wm_sidecar"),
                        "wm_sidecar",
                    )
                )
                wm_front = _validate_paired_audit_frames(
                    wm_front, f"episode {episode_index} WM front"
                )
                wm_wrist = _validate_paired_audit_frames(
                    wm_wrist, f"episode {episode_index} WM wrist"
                )
                capture_actions = np.asarray(capture.actions)
                _validate_paired_audit_x0_pair(
                    source,
                    real_front=capture.x0_front,
                    real_wrist=capture.x0_wrist,
                    wm_front=wm_x0_front,
                    wm_wrist=wm_x0_wrist,
                )
                capture_actions = _validate_paired_audit_actions(
                    source, capture_actions
                )
                if not np.array_equal(wm_actions, capture_actions):
                    raise ValueError(
                        f"episode {episode_index} WM actions differ from capture"
                    )
                front = torch.from_numpy(np.stack((real_front, wm_front)))
                wrist = torch.from_numpy(np.stack((real_wrist, wm_wrist)))
                with torch.inference_mode():
                    scored = score(front, wrist)
                if not isinstance(scored, Mapping):
                    raise TypeError("paired audit model output must be a mapping")
                logits = _paired_audit_numpy(scored.get("logits"))
                probabilities = _paired_audit_numpy(scored.get("success_probabilities"))
                if logits.shape != (2, 45, 2) or probabilities.shape != (2, 45):
                    raise ValueError(
                        "paired audit model must return logits (2,45,2) and "
                        f"probabilities (2,45), got "
                        f"{logits.shape}/{probabilities.shape}"
                    )
                result = dict(source)
                result["real_rm"] = validate_window_scores(
                    logits=logits[0],
                    probabilities=probabilities[0],
                    threshold=threshold,
                )
                result["wm_rm"] = validate_window_scores(
                    logits=logits[1],
                    probabilities=probabilities[1],
                    threshold=threshold,
                )
                result["artifacts"] = _write_paired_audit_episode_artifacts(
                    rank_dir,
                    source=source,
                    real_x0_front=capture.x0_front,
                    real_x0_wrist=capture.x0_wrist,
                    wm_x0_front=wm_x0_front,
                    wm_x0_wrist=wm_x0_wrist,
                    actions=capture_actions,
                    real_front=real_front,
                    real_wrist=real_wrist,
                    wm_front=wm_front,
                    wm_wrist=wm_wrist,
                    real_rm=result["real_rm"],
                    wm_rm=result["wm_rm"],
                )
                results.append(result)

            serialized = "".join(
                _paired_audit_json(record) + "\n" for record in results
            )
            local_jsonl = rank_dir / "records.jsonl"
            with local_jsonl.open("x", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            local_archive = Path(temporary_root) / archive_output.name
            with tarfile.open(local_archive, mode="x") as archive:
                archive.add(rank_dir, arcname=rank_name, recursive=True)
            archive_sha256 = _publish_paired_audit_file(local_archive, archive_output)
            if _sha256_paired_audit_file(archive_output) != archive_sha256:
                raise RuntimeError("published paired audit archive SHA-256 mismatch")
            _publish_paired_audit_file(local_jsonl, output)

        return {
            **identity,
            "record_count": len(results),
            "archive_path": str(archive_output),
            "archive_sha256": archive_sha256,
            "output_path": str(output),
            "records": results,
        }

    def run_paired_rm_codec_reuse_shard(
        self,
        *,
        manifest: str | os.PathLike[str] | Iterable[Mapping[str, Any]],
        real_root: str | os.PathLike[str],
        source_run_id: str,
        wm_root: str | os.PathLike[str],
        output_root: str | os.PathLike[str],
        include_a_style_geometry: bool = False,
    ) -> dict[str, Any]:
        """Rescore an exact500 raw WM sidecar after A-style MP4 transport."""

        if not isinstance(include_a_style_geometry, bool):
            raise TypeError("include_a_style_geometry must be a boolean")

        identity = self.paired_audit_worker_identity()
        rank = int(identity["worker_rank"])
        world_size = int(identity["world_size"])
        if world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError(
                f"invalid paired codec rank/world_size: {rank}/{world_size}"
            )
        if (
            not isinstance(source_run_id, str)
            or _PAIRED_AUDIT_RUN_ID.fullmatch(source_run_id) is None
        ):
            raise ValueError("paired codec source_run_id is invalid")
        expected_wm_root = _PAIRED_AUDIT_LOCAL_ROOT / source_run_id / "wm"
        supplied_wm_root = Path(wm_root)
        if supplied_wm_root != expected_wm_root:
            raise ValueError(
                "paired codec wm_root is not the canonical node-local path"
            )
        if supplied_wm_root.is_symlink() or not supplied_wm_root.is_dir():
            raise FileNotFoundError(
                f"paired codec node-local WM root is unavailable: {supplied_wm_root}"
            )
        wm_sidecar_root = supplied_wm_root.resolve(strict=True)
        if wm_sidecar_root != expected_wm_root.resolve(strict=True):
            raise ValueError("paired codec WM root resolved outside its canonical path")

        shared_output_root = Path(output_root)
        if shared_output_root.is_symlink() or not shared_output_root.is_dir():
            raise FileNotFoundError(
                f"paired codec output_root does not exist: {shared_output_root}"
            )
        rank_name = f"rank_{rank:05d}"
        output = shared_output_root / f"{rank_name}.jsonl"
        archive_output = shared_output_root / f"{rank_name}.tar"
        for destination in (output, archive_output):
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)

        records = _load_paired_audit_manifest(manifest)
        by_episode: dict[int, dict[str, Any]] = {}
        for record in records:
            episode_index = _paired_audit_int(record, "episode_index")
            if not 0 <= episode_index < _PAIRED_AUDIT_EPISODES:
                raise ValueError(
                    f"paired codec episode_index {episode_index} is outside 0..499"
                )
            if episode_index in by_episode:
                raise ValueError(
                    f"duplicate paired codec episode_index {episode_index}"
                )
            by_episode[episode_index] = record
        expected_indices = set(range(rank, _PAIRED_AUDIT_EPISODES, world_size))
        provided_indices = set(by_episode)
        if provided_indices not in (
            expected_indices,
            set(range(_PAIRED_AUDIT_EPISODES)),
        ):
            raise ValueError(
                "paired codec manifest is not the exact modulo shard or full "
                "exact500 panel"
            )
        local_records = [by_episode[index] for index in sorted(expected_indices)]

        from scripts.n2_rl.run_panda_paired_wm_rm_audit import (
            validate_paired_replica_identity,
            validate_window_scores,
        )

        sidecars: dict[int, Path] = {}
        policy_versions: set[int] = set()
        for record in local_records:
            episode_index = _paired_audit_int(record, "episode_index")
            task_id = _paired_audit_int(record, "task_id")
            init_state_id = _paired_audit_int(record, "init_state_id")
            reset_state_id = _paired_audit_int(record, "reset_state_id")
            fifo_entry = _paired_audit_int(record, "fifo_entry")
            validate_paired_replica_identity(record, identity=(task_id, init_state_id))
            policy_version = _paired_audit_int(record, "policy_version")
            if (
                task_id not in range(10)
                or init_state_id not in range(50)
                or reset_state_id != task_id * 50 + init_state_id
                or fifo_entry != reset_state_id
                or policy_version < 0
            ):
                raise ValueError(
                    f"paired codec episode {episode_index} identity differs"
                )
            policy_versions.add(policy_version)
            for key, expected in (
                ("worker_rank", rank),
                ("cluster_node_rank", identity["cluster_node_rank"]),
            ):
                if _paired_audit_int(record, key) != expected:
                    raise ValueError(
                        f"episode {episode_index} {key} does not match codec worker"
                    )
            if record.get("node_id") != identity["node_id"]:
                raise ValueError(
                    f"episode {episode_index} node_id does not match codec worker"
                )
            if not isinstance(record.get("real_rm"), Mapping) or not isinstance(
                record.get("wm_rm"), Mapping
            ):
                raise ValueError(f"episode {episode_index} has no source raw RM scores")
            sidecar = _resolve_paired_audit_path(
                wm_sidecar_root,
                record.get("wm_sidecar"),
                "wm_sidecar",
            )
            if (
                sidecar.suffix != ".npz"
                or sidecar.is_symlink()
                or not sidecar.is_file()
            ):
                raise FileNotFoundError(
                    f"episode {episode_index} node-local WM NPZ is unavailable"
                )
            sidecars[episode_index] = sidecar
        if len(policy_versions) != 1:
            raise ValueError("paired codec shard contains mixed policy_version values")

        threshold = float(self.model.threshold)
        score = getattr(self.model, "score_trajectories_for_audit", None)
        if not callable(score):
            raise RuntimeError(
                "paired codec reuse requires model.score_trajectories_for_audit"
            )
        default_window_batch_size = getattr(self.model, "inference_batch_size", None)
        if (
            isinstance(default_window_batch_size, bool)
            or not isinstance(default_window_batch_size, (int, np.integer))
            or int(default_window_batch_size) != 2
        ):
            raise RuntimeError(
                "paired codec default geometry requires inference_batch_size=2"
            )
        mediapy = _dreamdojo_mediapy()
        real_dataset_root = Path(real_root)
        results: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(
            prefix=f"panda-paired-codec-{rank_name}-", dir="/tmp"
        ) as temporary_root:
            temporary = Path(temporary_root)
            rank_dir = temporary / rank_name
            rank_dir.mkdir()
            codec_root = temporary / "codec"
            codec_root.mkdir()
            for source in local_records:
                episode_index = _paired_audit_int(source, "episode_index")
                policy_version = _paired_audit_int(source, "policy_version")
                capture = _load_paired_audit_capture(
                    real_dataset_root, source, policy_version
                )
                real_front = _validate_paired_audit_frames(
                    _decode_paired_audit_video(
                        _resolve_paired_audit_path(
                            real_dataset_root,
                            source.get("front_video"),
                            "front_video",
                        )
                    ),
                    f"episode {episode_index} real front",
                )
                real_wrist = _validate_paired_audit_frames(
                    _decode_paired_audit_video(
                        _resolve_paired_audit_path(
                            real_dataset_root,
                            source.get("wrist_video"),
                            "wrist_video",
                        )
                    ),
                    f"episode {episode_index} real wrist",
                )
                (
                    raw_wm_front,
                    raw_wm_wrist,
                    wm_actions,
                    wm_x0_front,
                    wm_x0_wrist,
                ) = _load_paired_audit_wm_sidecar(sidecars[episode_index])
                raw_wm_front = _validate_paired_audit_frames(
                    raw_wm_front, f"episode {episode_index} raw WM front"
                )
                raw_wm_wrist = _validate_paired_audit_frames(
                    raw_wm_wrist, f"episode {episode_index} raw WM wrist"
                )
                capture_actions = _validate_paired_audit_actions(
                    source, np.asarray(capture.actions)
                )
                _validate_paired_audit_x0_pair(
                    source,
                    real_front=capture.x0_front,
                    real_wrist=capture.x0_wrist,
                    wm_front=wm_x0_front,
                    wm_wrist=wm_x0_wrist,
                )
                if not np.array_equal(wm_actions, capture_actions):
                    raise ValueError(
                        f"episode {episode_index} WM actions differ from capture"
                    )

                codec_front, codec_wrist = _codec_roundtrip_paired_audit_frames(
                    raw_wm_front,
                    raw_wm_wrist,
                    output_dir=codec_root / f"episode_{episode_index:06d}",
                    mediapy=mediapy,
                )
                raw_front_batch = torch.from_numpy(np.stack((real_front, raw_wm_front)))
                raw_wrist_batch = torch.from_numpy(np.stack((real_wrist, raw_wm_wrist)))
                codec_front_batch = torch.from_numpy(
                    np.stack((real_front, codec_front))
                )
                codec_wrist_batch = torch.from_numpy(
                    np.stack((real_wrist, codec_wrist))
                )
                with torch.inference_mode():
                    raw_scored = score(raw_front_batch, raw_wrist_batch)
                    codec_scored = score(codec_front_batch, codec_wrist_batch)
                raw_logits, raw_probabilities = _paired_audit_score_arrays(
                    raw_scored, label="paired codec raw"
                )
                codec_logits, codec_probabilities = _paired_audit_score_arrays(
                    codec_scored, label="paired codec transported"
                )
                if not np.array_equal(
                    raw_logits[0], codec_logits[0]
                ) or not np.array_equal(raw_probabilities[0], codec_probabilities[0]):
                    raise RuntimeError(
                        f"episode {episode_index} repeated real anchor is not bit-exact"
                    )

                raw_real_rm = validate_window_scores(
                    logits=raw_logits[0],
                    probabilities=raw_probabilities[0],
                    threshold=threshold,
                )
                raw_wm_rm = validate_window_scores(
                    logits=raw_logits[1],
                    probabilities=raw_probabilities[1],
                    threshold=threshold,
                )
                if raw_real_rm != source["real_rm"]:
                    raise RuntimeError(
                        f"episode {episode_index} raw real RM windows differ from source"
                    )
                if raw_wm_rm != source["wm_rm"]:
                    raise RuntimeError(
                        f"episode {episode_index} raw WM RM windows differ from source"
                    )
                codec_real_rm = validate_window_scores(
                    logits=codec_logits[0],
                    probabilities=codec_probabilities[0],
                    threshold=threshold,
                )
                if codec_real_rm != raw_real_rm:
                    raise RuntimeError(
                        f"episode {episode_index} repeated real audit is not bit-exact"
                    )
                codec_wm_rm = validate_window_scores(
                    logits=codec_logits[1],
                    probabilities=codec_probabilities[1],
                    threshold=threshold,
                )

                score_matrix = {
                    "raw": {
                        "paired_b2": {
                            "transport": "lossless_node_local_npz",
                            "batch_geometry": "paired_b2",
                            "real_rm": raw_real_rm,
                            "wm_rm": raw_wm_rm,
                        }
                    },
                    "codec": {
                        "paired_b2": {
                            "transport": "mediapy_mp4_20fps_pyav_rgb24_per_view",
                            "batch_geometry": "paired_b2",
                            "real_rm": codec_real_rm,
                            "wm_rm": codec_wm_rm,
                        }
                    },
                }
                anchor_checks = {
                    "raw_vs_codec": {
                        "paired_b2": _paired_audit_real_anchor_comparison(
                            raw_logits[0],
                            raw_probabilities[0],
                            codec_logits[0],
                            codec_probabilities[0],
                        )
                    }
                }
                batch_geometries: dict[str, Any] = {
                    "paired_b2": {
                        "trajectory_call_batch_size": 2,
                        "trajectory_calls_per_transport": 1,
                        "total_windows_per_transport": 90,
                        "window_inference_batch_size": 2,
                        "flat_window_batch_sizes": [2] * 45,
                    }
                }

                if include_a_style_geometry:
                    a_style_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    self.model.inference_batch_size = 8
                    try:
                        if int(self.model.inference_batch_size) != 8:
                            raise RuntimeError(
                                "could not apply A-style RM inference_batch_size=8"
                            )
                        with torch.inference_mode():
                            for transport, front_batch, wrist_batch in (
                                (
                                    "raw",
                                    raw_front_batch,
                                    raw_wrist_batch,
                                ),
                                (
                                    "codec",
                                    codec_front_batch,
                                    codec_wrist_batch,
                                ),
                            ):
                                trajectory_logits = []
                                trajectory_probabilities = []
                                for trajectory_index in range(2):
                                    scored = score(
                                        front_batch[
                                            trajectory_index : trajectory_index + 1
                                        ],
                                        wrist_batch[
                                            trajectory_index : trajectory_index + 1
                                        ],
                                    )
                                    logits, probabilities = _paired_audit_score_arrays(
                                        scored,
                                        label=(f"paired codec A-style {transport}"),
                                        batch_size=1,
                                    )
                                    trajectory_logits.append(logits)
                                    trajectory_probabilities.append(probabilities)
                                a_style_arrays[transport] = (
                                    np.concatenate(trajectory_logits, axis=0),
                                    np.concatenate(trajectory_probabilities, axis=0),
                                )
                    finally:
                        self.model.inference_batch_size = int(default_window_batch_size)
                    if int(self.model.inference_batch_size) != 2:
                        raise RuntimeError(
                            "paired codec default RM batch geometry was not restored"
                        )

                    a_raw_logits, a_raw_probabilities = a_style_arrays["raw"]
                    a_codec_logits, a_codec_probabilities = a_style_arrays["codec"]
                    a_anchor = _paired_audit_real_anchor_comparison(
                        a_raw_logits[0],
                        a_raw_probabilities[0],
                        a_codec_logits[0],
                        a_codec_probabilities[0],
                    )
                    if not a_anchor["bit_exact"]:
                        raise RuntimeError(
                            f"episode {episode_index} A-style repeated real anchor "
                            "is not bit-exact"
                        )
                    a_raw_real_rm = validate_window_scores(
                        logits=a_raw_logits[0],
                        probabilities=a_raw_probabilities[0],
                        threshold=threshold,
                    )
                    a_raw_wm_rm = validate_window_scores(
                        logits=a_raw_logits[1],
                        probabilities=a_raw_probabilities[1],
                        threshold=threshold,
                    )
                    a_codec_real_rm = validate_window_scores(
                        logits=a_codec_logits[0],
                        probabilities=a_codec_probabilities[0],
                        threshold=threshold,
                    )
                    a_codec_wm_rm = validate_window_scores(
                        logits=a_codec_logits[1],
                        probabilities=a_codec_probabilities[1],
                        threshold=threshold,
                    )
                    score_matrix["raw"]["per_trajectory_bs8"] = {
                        "transport": "lossless_node_local_npz",
                        "batch_geometry": "per_trajectory_bs8",
                        "real_rm": a_raw_real_rm,
                        "wm_rm": a_raw_wm_rm,
                    }
                    score_matrix["codec"]["per_trajectory_bs8"] = {
                        "transport": "mediapy_mp4_20fps_pyav_rgb24_per_view",
                        "batch_geometry": "per_trajectory_bs8",
                        "real_rm": a_codec_real_rm,
                        "wm_rm": a_codec_wm_rm,
                    }
                    anchor_checks["raw_vs_codec"]["per_trajectory_bs8"] = a_anchor
                    anchor_checks["paired_b2_vs_per_trajectory_bs8"] = {
                        "raw": _paired_audit_real_anchor_comparison(
                            raw_logits[0],
                            raw_probabilities[0],
                            a_raw_logits[0],
                            a_raw_probabilities[0],
                        ),
                        "codec": _paired_audit_real_anchor_comparison(
                            codec_logits[0],
                            codec_probabilities[0],
                            a_codec_logits[0],
                            a_codec_probabilities[0],
                        ),
                    }
                    batch_geometries["per_trajectory_bs8"] = {
                        "trajectory_call_batch_size": 1,
                        "trajectory_calls_per_transport": 2,
                        "total_windows_per_trajectory": 45,
                        "window_inference_batch_size": 8,
                        "window_batch_sizes_per_trajectory": [8, 8, 8, 8, 8, 5],
                    }

                result_identity = {
                    key: value
                    for key, value in source.items()
                    if key not in {"real_rm", "wm_rm", "artifacts"}
                }
                result_identity["rm_rescore_protocol"] = {
                    "format_version": 1,
                    "canonical_output_cell": {
                        "transport": "codec",
                        "batch_geometry": "paired_b2",
                    },
                    "a_style_geometry_enabled": include_a_style_geometry,
                    "transports": {
                        "raw": "lossless_node_local_npz",
                        "codec": "mediapy_mp4_20fps_pyav_rgb24_per_view",
                    },
                    "batch_geometries": batch_geometries,
                }
                result_identity["rm_score_matrix"] = score_matrix
                result_identity["rm_real_anchor_checks"] = anchor_checks
                result = dict(result_identity)
                result["real_rm"] = raw_real_rm
                result["wm_rm"] = codec_wm_rm
                result["artifacts"] = _write_paired_audit_episode_artifacts(
                    rank_dir,
                    source=result_identity,
                    real_x0_front=capture.x0_front,
                    real_x0_wrist=capture.x0_wrist,
                    wm_x0_front=wm_x0_front,
                    wm_x0_wrist=wm_x0_wrist,
                    actions=capture_actions,
                    real_front=real_front,
                    real_wrist=real_wrist,
                    wm_front=codec_front,
                    wm_wrist=codec_wrist,
                    real_rm=raw_real_rm,
                    wm_rm=codec_wm_rm,
                )
                results.append(result)

            serialized = "".join(
                _paired_audit_json(record) + "\n" for record in results
            )
            local_jsonl = rank_dir / "records.jsonl"
            with local_jsonl.open("x", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            local_archive = temporary / archive_output.name
            with tarfile.open(local_archive, mode="x") as archive:
                archive.add(rank_dir, arcname=rank_name, recursive=True)
            archive_sha256 = _publish_paired_audit_file(local_archive, archive_output)
            if _sha256_paired_audit_file(archive_output) != archive_sha256:
                raise RuntimeError("published paired codec archive SHA-256 mismatch")
            _publish_paired_audit_file(local_jsonl, output)

        return {
            **identity,
            "record_count": len(results),
            "archive_path": str(archive_output),
            "archive_sha256": archive_sha256,
            "output_path": str(output),
            "records": results,
        }

    @Worker.timer("compute_image_rewards")
    def compute_image_rewards(
        self, observations: dict[str, Any]
    ) -> torch.Tensor | np.ndarray:
        """Compute reward scores from observation input.

        Interface:
            - Input: ``observations`` (batched observation payload passed to
              ``self.model.compute_reward``).
            - Output: ``torch.Tensor`` or ``np.ndarray`` reward results. Tensor
              outputs are detached to CPU, and 1-D tensors are reshaped to ``(N, 1)``.

        Called from:
            - ``RewardWorker.compute_rewards`` (in-process)
            - ``RewardWorker._compute_rewards`` (in-process)
            - ``FrankaEnv._compute_reward_model`` via worker RPC
            - ``RealworldTeleopEvaluator._teleop_loop`` via worker RPC
        """
        rewards = self.model.compute_reward(observations)
        if rewards is not None and rewards.dim() == 1:
            rewards = rewards.unsqueeze(-1)
        if isinstance(rewards, torch.Tensor):
            return rewards.detach().cpu()
        return rewards

    async def compute_rewards_async(
        self, input_channel: Channel, output_channel: Channel
    ):
        assert self._interact_task is None or self._interact_task.done(), (
            "Previous interact task is still running while a new interact call is made."
        )
        self._interact_task = asyncio.create_task(
            self._compute_rewards(input_channel, output_channel)
        )
        try:
            await self._interact_task
        except asyncio.CancelledError:
            pass

    async def _compute_rewards(self, input_channel: Channel, output_channel: Channel):
        """Continuously compute image rewards for embodied env batches.

        This private coroutine is used by ``compute_rewards_async`` in embodied RL. It
        receives image observations from Env Workers through routed worker communication,
        runs the embodied reward model with ``compute_image_rewards``, and sends the
        resulting rewards back to the Env Worker group.

        Unlike ``RewardWorker.compute_rewards``, this path operates on image data from
        ``train_reward_obs`` messages, can use ``env_decoupled_mode`` routing, and runs
        as a long-lived async loop until the task is stopped.

        Args:
            input_channel: Channel used to receive reward inputs from Env Workers.
            output_channel: Channel used to return computed rewards to Env Workers.
        """
        while True:
            merged_data = await self.recv_from(
                group_name=self.cfg.env.group_name,
                channel=input_channel,
                tag="train_reward_obs",
                async_op=True,
                batch_size=self.train_batch_size,
                decoupled_mode=self.env_decoupled_mode,
            ).async_wait()
            rewards = self.compute_image_rewards(observations=merged_data)
            if isinstance(rewards, torch.Tensor):
                rewards = rewards.contiguous()
            self.send_to(
                group_name=self.cfg.env.group_name,
                channel=output_channel,
                data=rewards,
                tag="train_reward_obs",
                async_op=True,
                decoupled_mode=self.env_decoupled_mode,
            )

    async def stop(self):
        if self._interact_task is not None and not self._interact_task.done():
            self._interact_task.cancel()


class FSDPRewardWorker(FSDPModelManager, Worker):
    """FSDP-based worker for reward model training."""

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        super().__init__(cfg.actor, self._world_size, self._rank)

        self.cfg = cfg

        self.data_loader, self.val_loader = self.build_dataloader()

        # Training step counter for validation interval
        self._training_step = 0

        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"

        self.gradient_accumulation = (
            self.cfg.actor.global_batch_size
            // self.cfg.actor.micro_batch_size
            // self._world_size
        )

    def model_provider_func(self):
        reward_cls = get_reward_model_class(self.cfg.actor.model.model_type)

        model_cfg = self.cfg.actor.model

        model = reward_cls(model_cfg)

        return model

    def init_worker(self):
        """Initialize model and optimizer using base class."""

        if self.data_loader is None:
            raise ValueError("data_loader is not set")
        self.data_iter = iter(self.data_loader)

        self.setup_model_and_optimizer()

        self.logger.info(
            f"Initialized FSDPRewardWorker with "
            f"{sum(p.numel() for p in self.model.parameters())} parameters"
        )

    def build_dataloader(self) -> tuple[Optional[DataLoader], Optional[DataLoader]]:
        """Build dataloaders from preprocessed train/val dataset files."""
        data_cfg = self.cfg.get("data", {})
        train_data_paths = data_cfg.get("train_data_paths")
        val_data_paths = data_cfg.get("val_data_paths")

        self.logger.info(
            f"Loading preprocessed reward datasets from "
            f"{train_data_paths} and {val_data_paths}"
        )
        train_dataset = RewardBinaryDataset(train_data_paths)
        val_dataset = RewardBinaryDataset(val_data_paths)

        if len(train_dataset) == 0:
            self.logger.warning("Training dataset is empty")
            return None, None

        # Create distributed samplers
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=self._world_size,
            rank=self._rank,
            shuffle=True,
        )

        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=self._world_size,
            rank=self._rank,
            shuffle=False,
        )

        batch_size = self.cfg.actor.micro_batch_size

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=True,
            drop_last=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            sampler=val_sampler,
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=True,
            drop_last=False,
        )

        self.logger.info(
            f"Created dataloaders: {len(train_dataset)} train, {len(val_dataset)} val"
        )

        return train_loader, val_loader

    @Worker.timer("run_training")
    def run_training(self) -> dict[str, float]:
        """Run one training iteration with gradient accumulation."""
        self.model.train()

        metrics = {}

        for idx in range(self.gradient_accumulation):
            backward_ctx = self.before_micro_batch(
                self.model,
                is_last_micro_batch=(idx + 1) == self.gradient_accumulation,
            )

            # Get batch (image, label)
            try:
                images, labels = next(self.data_iter)
            except StopIteration:
                self.data_iter = iter(self.data_loader)
                images, labels = next(self.data_iter)

            # Move to device: images shape is (B, C, H, W), labels shape is (B,)
            images = images.to(self.device)
            labels = labels.to(self.device)

            with self.amp_context:
                # Forward pass - loss computed inside model
                outputs = self.model(images, labels)
                loss = outputs["loss"]

            loss = loss / self.gradient_accumulation
            with backward_ctx:
                self.grad_scaler.scale(loss).backward()

            # Accumulate metrics
            append_to_dict(
                metrics,
                {
                    "loss": outputs["loss"].item(),
                    "accuracy": outputs["accuracy"].item(),
                    "probabilities_mean": outputs["probabilities"].mean().item(),
                },
            )

        grad_norm, lr_list = self.optimizer_step()
        self.optimizer.zero_grad(set_to_none=True)

        # Collect stats
        lr_value = (
            lr_list[0] if len(lr_list) > 0 else self.optimizer.param_groups[0]["lr"]
        )
        grad_norm_value = (
            float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm
        )
        append_to_dict(
            metrics,
            {
                "learning_rate": lr_value,
                "grad_norm": grad_norm_value,
            },
        )

        self.lr_scheduler.step()

        clear_memory()
        train_metrics = {key: np.mean(value) for key, value in metrics.items()}
        train_metrics = all_reduce_dict(
            train_metrics, op=torch.distributed.ReduceOp.AVG
        )

        return train_metrics

    @Worker.timer("run_eval")
    def run_eval(self) -> dict[str, float]:
        """Run validation over the entire validation set."""
        if self.val_loader is None:
            return {}

        self.model.eval()
        metrics = {}

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                with self.amp_context:
                    outputs = self.model(images, labels)

                append_to_dict(
                    metrics,
                    {
                        "val_loss": outputs["loss"].item(),
                        "val_accuracy": outputs["accuracy"].item(),
                        "val_probabilities_mean": outputs["probabilities"]
                        .mean()
                        .item(),
                    },
                )

        val_metrics = {key: np.mean(value) for key, value in metrics.items()}
        val_metrics = all_reduce_dict(val_metrics, op=torch.distributed.ReduceOp.AVG)

        return val_metrics

    def get_max_steps_per_epoch(self):
        if self.data_loader is not None:
            return max(1, len(self.data_loader) // self.gradient_accumulation)
        return 0
