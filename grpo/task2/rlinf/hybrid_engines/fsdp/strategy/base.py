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

import io
import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from concurrent.futures import Future
from contextlib import contextmanager
from datetime import timedelta
from logging import Logger
from threading import Lock
from typing import TYPE_CHECKING, ContextManager, Optional, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint._fsspec_filesystem import (
    FileSystem as TorchFsspecFileSystem,
)
from torch.distributed.checkpoint._fsspec_filesystem import FsspecWriter
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    set_model_state_dict,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from rlinf.hybrid_engines.fsdp import FSDP, FSDPModule
from rlinf.hybrid_engines.fsdp.strategy.checkpoint import (
    RNG_STATE_FORMAT_LEGACY,
    RNG_STATE_FORMAT_RANK_LOCAL,
    Checkpoint,
)
from rlinf.hybrid_engines.fsdp.utils import (
    FSDPVersion,
)
from rlinf.scheduler import Worker
from rlinf.utils.checkpoint_storage import (
    is_s3_checkpoint_uri,
    join_checkpoint_path,
    open_s3_checkpoint_file_exclusive,
)
from rlinf.utils.s3_transfer import (
    S3_DCP_GLOBAL_CONCURRENCY,
    S3_ENDPOINT_URL,
    is_retryable_s3_error,
)
from rlinf.utils.utils import clear_memory

if TYPE_CHECKING:
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor
    from rlinf.workers.inference.fsdp_inference_worker import FSDPInference


_S3_DCP_PART_SIZE_BYTES = 64 * 1024 * 1024
_S3_DCP_CONNECT_TIMEOUT_SECONDS = 10
_S3_DCP_READ_TIMEOUT_SECONDS = 120
_S3_DCP_BOTOCORE_TOTAL_MAX_ATTEMPTS = 3
_S3_DCP_REQUEST_RETRIES = 5
_S3_DCP_UPLOAD_PART_ATTEMPTS = 5
_S3_DCP_UPLOAD_PART_INITIAL_BACKOFF_SECONDS = 0.5
_S3_DCP_METADATA_PUT_ATTEMPTS = 6
_S3_DCP_METADATA_INITIAL_BACKOFF_SECONDS = 0.5
_FULL_WEIGHT_UPLOAD_BARRIER_TIMEOUT = timedelta(hours=2)
_DCP_PROCESS_GROUP_TIMEOUT = timedelta(hours=2)

logger = logging.getLogger(__name__)


@contextmanager
def _dcp_process_group():
    """Use CPU collectives for DCP's serialized planner exchange."""
    group = torch.distributed.new_group(
        backend="gloo", timeout=_DCP_PROCESS_GROUP_TIMEOUT
    )
    try:
        yield group
    finally:
        torch.distributed.destroy_process_group(group)


@contextmanager
def _full_weight_upload_process_group():
    """Keep a slow rank-0 weight upload off the NCCL watchdog path."""
    group = torch.distributed.new_group(
        backend="gloo",
        timeout=_FULL_WEIGHT_UPLOAD_BARRIER_TIMEOUT,
    )
    try:
        yield group
    finally:
        torch.distributed.destroy_process_group(group)


class _PrevalidatedFsspecWriter(FsspecWriter):
    """S3 writer used only after the driver checked a claimed, unique step prefix.

    PyTorch opens DCP shard streams with ``wb``. Skipping its per-rank metadata
    probe is therefore safe only under the run-owner, immutable step identity,
    and single driver preflight enforced by ``EmbodiedRunner``.
    """

    def prepare_local_plan(self, plan):
        return plan


class _FirstErrorWriteStream:
    """Expose the first sink failure hidden by ``torch.save`` finalization."""

    def __init__(self, stream, *, path: str) -> None:
        self._stream = stream
        self._path = path
        self.first_error: BaseException | None = None
        self.first_error_context: str | None = None

    @property
    def closed(self) -> bool:
        return bool(self._stream.closed)

    def _call(self, method: str, *args, **kwargs):
        try:
            return getattr(self._stream, method)(*args, **kwargs)
        except BaseException as error:
            if self.first_error is None:
                self.first_error = error
                try:
                    position = self._stream.tell()
                except BaseException:
                    position = "unknown"
                parts = getattr(self._stream, "parts", None)
                completed_parts = len(parts) if parts else 0
                self.first_error_context = (
                    f"S3 DCP sink path={self._path!r}, operation={method}, "
                    f"stream_position={position}, completed_parts={completed_parts}"
                )
            raise

    def close(self) -> None:
        self._call("close")

    def commit(self) -> None:
        self._call("commit")

    def fileno(self) -> int:
        return self._call("fileno")

    def flush(self) -> None:
        self._call("flush")

    def seek(self, *args):
        return self._call("seek", *args)

    def tell(self) -> int:
        return self._call("tell")

    def write(self, data) -> int:
        return self._call("write", data)


class _RetryingS3DcpCall:
    """Retry the endpoint's transient short-body response for one MPU part."""

    _CONTENT_LENGTH_MISMATCH = (
        "number of bytes specified by the Content-Length HTTP header"
    )
    _REQUEST_BODY_TERMINATED = "request body terminated unexpectedly"

    def __init__(self, call_s3) -> None:
        self._call_s3 = call_s3
        self.content_length_retries = 0
        self.request_body_termination_retries = 0

    def __call__(self, method: str, *args, **kwargs):
        body = kwargs.get("Body")
        repeatable_upload = method == "upload_part" and isinstance(body, bytes)
        for attempt in range(_S3_DCP_UPLOAD_PART_ATTEMPTS):
            try:
                return self._call_s3(method, *args, **kwargs)
            except OSError as error:
                error_text = str(error)
                content_length_mismatch = (
                    self._CONTENT_LENGTH_MISMATCH in error_text
                )
                request_body_terminated = self._REQUEST_BODY_TERMINATED in error_text
                if (
                    not repeatable_upload
                    or not (content_length_mismatch or request_body_terminated)
                    or attempt + 1 == _S3_DCP_UPLOAD_PART_ATTEMPTS
                ):
                    raise
                if content_length_mismatch:
                    self.content_length_retries += 1
                    retry_reason = "Content-Length mismatch"
                else:
                    self.request_body_termination_retries += 1
                    retry_reason = "request body terminated unexpectedly"
                logger.warning(
                    "Retrying S3 DCP upload_part after %s: "
                    "part_number=%s body_bytes=%s attempt=%s/%s",
                    retry_reason,
                    kwargs.get("PartNumber"),
                    len(body),
                    attempt + 2,
                    _S3_DCP_UPLOAD_PART_ATTEMPTS,
                )
                time.sleep(
                    _S3_DCP_UPLOAD_PART_INITIAL_BACKOFF_SECONDS * (2**attempt)
                )
        raise AssertionError("S3 DCP upload_part retry loop fell through")


class _AtomicS3DcpFileSystem(TorchFsspecFileSystem):
    """Write bounded multipart DCP objects with explicit commit and abort."""

    def __init__(
        self,
        *,
        world_size: int = 1,
        global_concurrency: int = S3_DCP_GLOBAL_CONCURRENCY,
    ) -> None:
        super().__init__()
        if world_size <= 0 or global_concurrency <= 0:
            raise ValueError("S3 DCP concurrency geometry must be positive")
        if world_size > global_concurrency:
            raise ValueError(
                "S3 DCP world size exceeds its global request budget: "
                f"{world_size} > {global_concurrency}"
            )
        self.world_size = world_size
        self.global_concurrency = global_concurrency
        self.per_rank_concurrency = max(1, global_concurrency // world_size)
        self._pending_metadata: dict[str, bytes] = {}

    def init_path(self, path):
        from fsspec.core import url_to_fs

        uri = os.fspath(path)
        if not is_s3_checkpoint_uri(uri):
            raise ValueError("atomic DCP filesystem requires an s3:// path")
        filesystem, _ = url_to_fs(
            uri,
            endpoint_url=S3_ENDPOINT_URL,
            skip_instance_cache=True,
            default_block_size=_S3_DCP_PART_SIZE_BYTES,
            fixed_upload_size=True,
            max_concurrency=self.per_rank_concurrency,
            config_kwargs={
                "connect_timeout": _S3_DCP_CONNECT_TIMEOUT_SECONDS,
                "max_pool_connections": self.per_rank_concurrency,
                "read_timeout": _S3_DCP_READ_TIMEOUT_SECONDS,
                "retries": {
                    "mode": "standard",
                    "total_max_attempts": _S3_DCP_BOTOCORE_TOTAL_MAX_ATTEMPTS,
                },
            },
        )
        for attribute in (
            "_open",
            "call_s3",
            "default_block_size",
            "fixed_upload_size",
            "retries",
        ):
            if not hasattr(filesystem, attribute):
                raise RuntimeError(
                    f"S3 checkpoint filesystem lacks required {attribute!r} support"
                )
        filesystem.default_block_size = _S3_DCP_PART_SIZE_BYTES
        filesystem.fixed_upload_size = True
        filesystem.retries = _S3_DCP_REQUEST_RETRIES
        filesystem.call_s3 = _RetryingS3DcpCall(filesystem.call_s3)
        self.fs = filesystem
        return uri

    def exists(self, path) -> bool:
        path_text = os.fspath(path)
        if f"{path_text}.tmp" in self._pending_metadata:
            return False
        return super().exists(path)

    def rename(self, path, new_path) -> None:
        source = os.fspath(path)
        destination = os.fspath(new_path)
        payload = self._pending_metadata.get(source)
        if payload is None:
            super().rename(path, new_path)
            return
        if not source.endswith("/.metadata.tmp") or destination != source[:-4]:
            raise RuntimeError(
                "buffered DCP metadata must be renamed to its final .metadata path"
            )
        self._put_metadata_exclusive(destination, payload)
        del self._pending_metadata[source]

    def _put_metadata_exclusive(self, path: str, payload: bytes) -> None:
        last_error: BaseException | None = None
        for attempt in range(_S3_DCP_METADATA_PUT_ATTEMPTS):
            try:
                self.fs.pipe_file(path, payload, mode="create")
                return
            except FileExistsError as error:
                last_error = error
            except BaseException as error:
                last_error = error
                if not is_retryable_s3_error(error):
                    raise

            try:
                existing = self.fs.cat_file(path)
            except FileNotFoundError:
                existing = None
            except BaseException as read_error:
                if not is_retryable_s3_error(read_error):
                    raise
            else:
                if existing == payload:
                    return
                if existing is not None:
                    raise FileExistsError(
                        f"S3 DCP metadata already exists with different bytes: {path}"
                    ) from last_error

            if attempt + 1 == _S3_DCP_METADATA_PUT_ATTEMPTS:
                assert last_error is not None
                raise last_error
            time.sleep(
                _S3_DCP_METADATA_INITIAL_BACKOFF_SECONDS * (2**attempt)
            )
        raise AssertionError("S3 DCP metadata retry loop fell through")

    @contextmanager
    def create_stream(self, path, mode):
        if mode == "rb":
            with self.fs.open(
                os.fspath(path),
                "rb",
                block_size=_S3_DCP_PART_SIZE_BYTES,
                cache_type="readahead",
            ) as stream:
                yield stream
            return
        if mode != "wb":
            raise ValueError(f"unsupported S3 DCP stream mode: {mode!r}")
        path_text = os.fspath(path)
        if path_text.endswith("/.metadata.tmp"):
            buffer = io.BytesIO()
            try:
                yield buffer
                payload = buffer.getvalue()
                if not payload:
                    raise RuntimeError("DCP metadata payload cannot be empty")
                if path_text in self._pending_metadata:
                    raise RuntimeError("DCP metadata stream is already pending")
                self._pending_metadata[path_text] = payload
            finally:
                buffer.close()
            return
        # FsspecWriter already enforces overwrite=False, or the runner has
        # claimed a unique empty prefix. s3fs only guarantees ``xb`` against
        # AWS S3, so keep the S3-compatible endpoint on transactional ``wb``.
        # Call the raw S3 opener so fsspec does not enqueue this manually
        # managed stream in its process-wide transaction object.
        stream = self.fs._open(
            path_text,
            "wb",
            autocommit=False,
            block_size=_S3_DCP_PART_SIZE_BYTES,
        )
        guarded = _FirstErrorWriteStream(stream, path=path_text)
        try:
            yield guarded
            if not guarded.closed:
                guarded.close()
            guarded.commit()
        except BaseException as stream_error:
            primary_error = guarded.first_error or stream_error
            if guarded.first_error_context and hasattr(primary_error, "add_note"):
                primary_error.add_note(guarded.first_error_context)
            try:
                stream.discard()
            except BaseException as cleanup_error:
                if hasattr(primary_error, "add_note"):
                    primary_error.add_note(
                        f"failed to abort incomplete S3 multipart upload: {cleanup_error}"
                    )
            finally:
                # ``discard`` aborts the MPU and makes the buffer unusable. Mark
                # the owned stream terminal so its destructor cannot commit it.
                try:
                    stream.closed = True
                except BaseException:
                    pass
            if primary_error is not stream_error and hasattr(
                primary_error, "add_note"
            ):
                primary_error.add_note(
                    "torch serialization raised a secondary error after the "
                    f"S3 sink failed: {stream_error}"
                )
            if primary_error is stream_error:
                raise
            raise primary_error from stream_error


def _make_fsspec_writer(
    path: str,
    *,
    overwrite: bool,
    prevalidated_empty: bool = False,
):

    # Closing an S3 stream commits its object. Host-wide os.sync() calls do not
    # add durability for object storage and needlessly serialize every rank.
    writer_type = _PrevalidatedFsspecWriter if prevalidated_empty else FsspecWriter
    writer = writer_type(
        path,
        sync_files=False,
        thread_count=1,
        overwrite=overwrite,
    )
    if is_s3_checkpoint_uri(path):
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        writer.fs = _AtomicS3DcpFileSystem(world_size=world_size)
        writer.path = writer.fs.init_path(path)
    return writer


class AsyncDcpSaveHandle:
    """Keep the DCP process group alive until its background save finishes."""

    def __init__(
        self,
        future: Future,
        process_group: torch.distributed.ProcessGroup,
    ) -> None:
        self._future = future
        self._process_group = process_group
        self._closed = False
        self._close_lock = Lock()

    def done(self) -> bool:
        return self._future.done()

    def exception(self) -> BaseException | None:
        if not self._future.done():
            return None
        return self._future.exception()

    def raise_if_failed(self) -> None:
        if self._future.done():
            self._future.result()

    def wait(self) -> None:
        try:
            self._future.result()
        except BaseException as writer_error:
            try:
                self.close()
            except BaseException as cleanup_error:
                if hasattr(writer_error, "add_note"):
                    writer_error.add_note(
                        "failed to release asynchronous checkpoint process "
                        f"group: {cleanup_error}"
                    )
            raise
        else:
            self.close()

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            if not self._future.done():
                raise RuntimeError(
                    "cannot close an active asynchronous checkpoint writer"
                )
            torch.distributed.destroy_process_group(self._process_group)
            self._closed = True


def _make_fsspec_reader(path: str):
    from torch.distributed.checkpoint._fsspec_filesystem import FsspecReader

    reader = FsspecReader(path)
    if is_s3_checkpoint_uri(path):
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        reader.fs = _AtomicS3DcpFileSystem(world_size=world_size)
        reader.path = reader.fs.init_path(path)
    return reader


def _dcp_metadata_reader(path: str):
    if is_s3_checkpoint_uri(path):
        return _make_fsspec_reader(path)
    return FileSystemReader(path)


def _dcp_rng_state_format(
    checkpoint_path: str,
    *,
    world_size: Optional[int] = None,
    metadata_keys: Optional[set[str]] = None,
    allow_rank_local_rng_subset: bool = False,
) -> str:
    """Return the one RNG schema present in native DCP metadata."""

    keys = metadata_keys
    if keys is None:
        keys = set(
            _dcp_metadata_reader(checkpoint_path).read_metadata().state_dict_metadata
        )
    has_rank_local = any(key.startswith("fsdp_checkpoint.rng_by_rank.") for key in keys)
    has_legacy = any(key.startswith("fsdp_checkpoint.rng.") for key in keys)
    if has_rank_local == has_legacy:
        raise RuntimeError(
            "native DCP checkpoint must contain exactly one RNG state format"
        )
    if not has_rank_local:
        return RNG_STATE_FORMAT_LEGACY

    rank_prefix = "fsdp_checkpoint.rng_by_rank."
    rank_indices = set()
    for key in keys:
        if not key.startswith(rank_prefix):
            continue
        rank_text = key[len(rank_prefix) :].split(".", 1)[0]
        if not rank_text.isdigit():
            raise RuntimeError(f"native DCP has an invalid RNG rank key: {key}")
        rank_indices.add(int(rank_text))
    if world_size is not None:
        runtime_ranks = set(range(world_size))
        if rank_indices != runtime_ranks:
            source_ranks_are_contiguous = rank_indices == set(
                range(len(rank_indices))
            )
            runtime_is_source_subset = runtime_ranks.issubset(rank_indices)
            if not (
                allow_rank_local_rng_subset
                and source_ranks_are_contiguous
                and runtime_is_source_subset
            ):
                raise RuntimeError(
                    "native DCP RNG rank set does not match runtime world size: "
                    f"checkpoint={sorted(rank_indices)}, runtime={world_size}"
                )
    return RNG_STATE_FORMAT_RANK_LOCAL


_DCP_OPTIONAL_OPTIMIZER_GROUP_DEFAULTS = ("decoupled_weight_decay",)


def _dcp_missing_optimizer_group_defaults(metadata_keys: set[str]) -> tuple[str, ...]:
    """Return runtime AdamW defaults that predate the checkpoint schema."""

    optimizer_group_keys = {
        key
        for key in metadata_keys
        if key.startswith("fsdp_checkpoint.optimizers.param_groups.")
    }
    if not optimizer_group_keys:
        return ()
    return tuple(
        name
        for name in _DCP_OPTIONAL_OPTIMIZER_GROUP_DEFAULTS
        if not any(key.endswith(f".{name}") for key in optimizer_group_keys)
    )


@contextmanager
def _temporarily_omit_optimizer_group_defaults(
    optimizers: Union[Optimizer, Iterable[Optimizer]], defaults: tuple[str, ...]
):
    """Hide new optimizer defaults while DCP plans an older checkpoint load."""

    if isinstance(optimizers, Optimizer):
        optimizer_sequence = (optimizers,)
    elif isinstance(optimizers, (list, tuple)):
        optimizer_sequence = tuple(optimizers)
    else:
        optimizer_sequence = ()

    omitted = []
    for optimizer in optimizer_sequence:
        if not isinstance(optimizer, torch.optim.AdamW):
            continue
        for group_index, param_group in enumerate(optimizer.param_groups):
            for name in defaults:
                if param_group.get(name) is True:
                    omitted.append(
                        (optimizer, group_index, name, param_group.pop(name))
                    )
    try:
        yield len(omitted)
    finally:
        for optimizer, group_index, name, value in omitted:
            optimizer.param_groups[group_index][name] = value


class FSDPStrategyBase(ABC):
    def __init__(
        self,
        cfg: DictConfig,
        world_size: int,
        dp_group: Optional[torch.distributed.ProcessGroup] = None,
        logger: Optional[Logger] = None,
    ):
        self.cfg = cfg
        self.logger = logger
        self.world_size = world_size
        self._dp_group = dp_group

    @classmethod
    def create(
        cls,
        cfg: DictConfig,
        world_size: int,
        dp_group: Optional[torch.distributed.ProcessGroup] = None,
        logger=None,
    ) -> "FSDPStrategyBase":
        """
        Factory method: create and return a concrete FSDP strategy instance based on cfg.

        Selection rules (case-insensitive):
        - fsdp         -> FSDPStrategy (classic torch.distributed.fsdp)
        - fsdp2        -> FSDP2Strategy (fully_shard API)

        Args:
            cfg: DictConfig that must contain fsdp_config.strategy
            world_size: actor distributed world size
            dp_group: optional data parallel process group
            logger: optional logger, if none, a default logger will be created

        Returns:
            An instance of a subclass of FSDPStrategyBase.
        """
        assert hasattr(cfg, "fsdp_config"), (
            "fsdp_config is required for creating corresponding FSDP strategy"
        )
        strategy = str(cfg.fsdp_config.get("strategy", "fsdp2")).lower()
        match strategy:
            case FSDPVersion.FSDP:
                from .fsdp import FSDPStrategy

                return FSDPStrategy(
                    cfg=cfg,
                    world_size=world_size,
                    dp_group=dp_group,
                    logger=logger,
                )
            case FSDPVersion.FSDP2:
                from .fsdp2 import FSDP2Strategy

                return FSDP2Strategy(
                    cfg=cfg,
                    world_size=world_size,
                    dp_group=dp_group,
                    logger=logger,
                )
            case _:
                raise ValueError(
                    f"Unknown FSDP strategy '{strategy}'. Expected one of: 'fsdp','fsdp2'"
                )

    @abstractmethod
    def clip_grad_norm_(
        self,
        model: Union[FSDP, FSDPModule],
        norm_type: Union[float, int] = 2.0,
    ) -> float:
        """
        Clip the gradients of the model parameters to a maximum norm.

        Args:
            model (Union[FSDP, FSDPModule]): The model whose gradients are to be clipped.
            norm_type (Union[float,int]): The type of the used p-norm.

        Returns:
            float: The total norm of the parameters before clipping.
        """
        raise NotImplementedError(
            "clip_grad_norm_ method must be implemented by subclasses."
        )

    @abstractmethod
    def wrap_model(
        self, model: nn.Module, device_mesh: DeviceMesh
    ) -> Union[FSDP, FSDPModule]:
        """
        Wrap the model with FSDP or FSDPModule based on the strategy.

        Args:
            model (nn.Module): The model to be wrapped.

        Returns:
            Union[FSDP, FSDPModule]: The wrapped model.
        """
        raise NotImplementedError(
            "_wrap_model method must be implemented by subclasses."
        )

    @classmethod
    @abstractmethod
    def get_fsdp_version(cls) -> FSDPVersion:
        """
        Get the FSDP version associated with the strategy.
        """
        raise NotImplementedError(
            "get_fsdp_version method must be implemented by subclasses."
        )

    @classmethod
    def save_npu_weight(cls, obj, path: str) -> None:
        """
        Save weights safely when tensors may live on NPU.

        Converts all NPU tensors to CPU recursively before saving.
        """

        def to_cpu(item):
            if isinstance(item, torch.Tensor) and item.is_npu:
                return item.cpu()
            return item

        if isinstance(obj, dict):
            obj = {k: to_cpu(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            obj = type(obj)(to_cpu(v) for v in obj)
        elif isinstance(obj, torch.Tensor):
            obj = obj.cpu()
        else:
            raise ValueError("value type error")
        torch.save(obj, path, _use_new_zipfile_serialization=True)
        print(f"Save using _use_new_zipfile_serialization to {path}")

    @classmethod
    def save_checkpoint(
        cls,
        model: Union[FSDP, FSDPModule],
        optimizers: Union[Optimizer, Iterable[Optimizer]],
        lr_schedulers: Union[LRScheduler, Iterable[LRScheduler]],
        save_path: str,
        save_full_model_weights: bool = True,
        checkpoint_format: str = "dcp",
    ) -> None:
        """
        Save the training state checkpoint.

        Assumes:
        cls must have get_fsdp_version method,
        and torch.distributed has been initialized. Most importantly,
        optimizers should have all state(by calling `fake_optimizer_step`),
        this is done in `init_worker`.

        Args:
            model (Union[FSDP, FSDPModule]): The model to be saved.
            optimizers (Union[Optimizer, Iterable[Optimizer]]): The optimizers to be saved.
            lr_schedulers (LRScheduler): The learning rate scheduler to be saved.
            save_path (str): The path to save the checkpoint.
            save_full_model_weights (bool): Whether to save full model weights.
            checkpoint_format (str): "dcp" or "local_shard".
        """
        clear_memory()
        torch.distributed.barrier()
        opts = StateDictOptions(full_state_dict=False, cpu_offload=True)
        try:
            if checkpoint_format == "local_shard":
                training_state = Checkpoint(
                    model,
                    optimizers,
                    lr_schedulers,
                    opts,
                    fsdp_version=cls.get_fsdp_version(),
                    checkpoint_format=checkpoint_format,
                )
                local_shard_save_path = os.path.join(
                    save_path, "local_shard_checkpoint"
                )
                rank = torch.distributed.get_rank()
                os.makedirs(local_shard_save_path, exist_ok=True)
                torch.save(
                    training_state.state_dict(),
                    os.path.join(local_shard_save_path, f"checkpoint_rank_{rank}.pt"),
                )
            else:
                from torch.distributed import checkpoint as dcp

                remote_checkpoint = is_s3_checkpoint_uri(save_path)
                dcp_save_path = (
                    join_checkpoint_path(save_path, "dcp_checkpoint")
                    if remote_checkpoint
                    else os.path.join(save_path, "dcp_checkpoint")
                )
                with _dcp_process_group() as checkpoint_group:
                    training_state = Checkpoint(
                        model,
                        optimizers,
                        lr_schedulers,
                        opts,
                        fsdp_version=cls.get_fsdp_version(),
                        checkpoint_format=checkpoint_format,
                        process_group=checkpoint_group,
                        rng_state_format=RNG_STATE_FORMAT_RANK_LOCAL,
                    )
                    save_kwargs = {"process_group": checkpoint_group}
                    if remote_checkpoint:
                        save_kwargs["storage_writer"] = _make_fsspec_writer(
                            dcp_save_path, overwrite=False
                        )
                    else:
                        save_kwargs["checkpoint_id"] = dcp_save_path
                    dcp.save({"fsdp_checkpoint": training_state}, **save_kwargs)

        except BaseException as e:
            import traceback

            if hasattr(cls, "logger") and cls.logger is not None:
                cls.logger.error(f"Failed to save checkpoint to {save_path}: {e}")
            traceback.print_exc()
            raise e
        torch.distributed.barrier()

        if save_full_model_weights:
            cls.save_model_weights(model, save_path)

    @classmethod
    def start_async_checkpoint(
        cls,
        model: Union[FSDP, FSDPModule],
        optimizers: Union[Optimizer, Iterable[Optimizer]],
        lr_schedulers: Union[LRScheduler, Iterable[LRScheduler]],
        save_path: str,
        *,
        prevalidated_empty: bool = False,
    ) -> AsyncDcpSaveHandle:
        """Stage one immutable DCP snapshot, then write it in the background."""

        if not is_s3_checkpoint_uri(save_path):
            raise ValueError("asynchronous checkpoints require a direct S3 path")

        clear_memory()
        torch.distributed.barrier()
        checkpoint_group = torch.distributed.new_group(backend="gloo")
        try:
            from torch.distributed import checkpoint as dcp

            opts = StateDictOptions(full_state_dict=False, cpu_offload=True)
            training_state = Checkpoint(
                model,
                optimizers,
                lr_schedulers,
                opts,
                fsdp_version=cls.get_fsdp_version(),
                checkpoint_format="dcp",
                process_group=checkpoint_group,
                rng_state_format=RNG_STATE_FORMAT_RANK_LOCAL,
            )
            dcp_save_path = join_checkpoint_path(save_path, "dcp_checkpoint")
            storage_writer = _make_fsspec_writer(
                dcp_save_path,
                overwrite=False,
                prevalidated_empty=prevalidated_empty,
            )
            future = dcp.async_save(
                {"fsdp_checkpoint": training_state},
                storage_writer=storage_writer,
                process_group=checkpoint_group,
            )
        except BaseException as staging_error:
            # Keep the per-checkpoint group alive until the driver observes
            # every rank as terminal. Destroying it here can break peers whose
            # background save futures are still using the same group.
            future = Future()
            future.set_exception(staging_error)
        return AsyncDcpSaveHandle(future, checkpoint_group)

    @classmethod
    def save_model_weights(
        cls,
        model: Union[FSDP, FSDPModule],
        save_path: str,
    ) -> None:
        """Save full model weights without optimizer or scheduler state."""
        clear_memory()
        torch.distributed.barrier()
        opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
        remote_checkpoint = is_s3_checkpoint_uri(save_path)
        sd_save_path = (
            join_checkpoint_path(save_path, "model_state_dict")
            if remote_checkpoint
            else os.path.join(save_path, "model_state_dict")
        )
        model_state_dict = get_model_state_dict(model=model, options=opts)
        with _full_weight_upload_process_group() as upload_group:
            if torch.distributed.get_rank() == 0:
                weights_path = (
                    join_checkpoint_path(sd_save_path, "full_weights.pt")
                    if remote_checkpoint
                    else os.path.join(sd_save_path, "full_weights.pt")
                )
                if Worker.torch_device_type == "npu":
                    if remote_checkpoint:
                        raise RuntimeError(
                            "direct S3 checkpointing is unsupported on NPU"
                        )
                    os.makedirs(sd_save_path, exist_ok=True)
                    cls.save_npu_weight(model_state_dict, weights_path)
                elif remote_checkpoint:
                    with open_s3_checkpoint_file_exclusive(weights_path) as stream:
                        torch.save(model_state_dict, stream)
                else:
                    os.makedirs(sd_save_path, exist_ok=True)
                    torch.save(model_state_dict, weights_path)
            torch.distributed.barrier(group=upload_group)

    @classmethod
    def load_checkpoint(
        cls,
        model: Union[FSDP, FSDPModule],
        optimizers: Union[Optimizer, Iterable[Optimizer]],
        lr_schedulers: Union[LRScheduler, Iterable[LRScheduler]],
        load_path: str,
        checkpoint_format: str = "dcp",
        allow_rank_local_rng_subset: bool = False,
        allow_optimizer_fqn_fsdp_wrapper_remap: bool = False,
    ) -> None:
        """
        Load the training state checkpoint.

        Assumes:
        cls must have logger attribute and get_fsdp_version method,
        and torch.distributed has been initialized. Most importantly,
        optimizer should have all state(by calling `fake_optimizer_step`),
        this is done in `init_worker`.

        Args:
            model (Union[FSDP, FSDPModule]): The model to load the checkpoint into.
            optimizers (Union[Optimizer, Iterable[Optimizer]]): The optimizer to load the checkpoint into.
            lr_schedulers (Union[LRScheduler, Iterable[LRScheduler]]): The learning rate scheduler to load the checkpoint into.
            load_path (str): The path to load the checkpoint from.
            checkpoint_format (str): "dcp" or "local_shard".
            allow_rank_local_rng_subset (bool): Allow a smaller runtime world to
                restore its rank-indexed RNG states from a contiguous superset.
            allow_optimizer_fqn_fsdp_wrapper_remap (bool): Allow optimizer FQNs
                to differ only by exact FSDP wrapper path segments.
        """
        opts = StateDictOptions(full_state_dict=False, cpu_offload=True)
        try:
            if checkpoint_format == "local_shard":
                training_state = Checkpoint(
                    model=model,
                    optimizers=optimizers,
                    lr_schedulers=lr_schedulers,
                    opts=opts,
                    fsdp_version=cls.get_fsdp_version(),
                    checkpoint_format=checkpoint_format,
                )
                rank = torch.distributed.get_rank()
                local_ckpt_file = os.path.join(
                    load_path, "local_shard_checkpoint", f"checkpoint_rank_{rank}.pt"
                )
                if not os.path.isfile(local_ckpt_file):
                    raise FileNotFoundError(
                        f"Expected local shard checkpoint '{local_ckpt_file}' not found"
                    )

                if hasattr(cls, "logger") and cls.logger is not None:
                    cls.logger.info(
                        f"[Checkpoint] loading local shard checkpoint from {local_ckpt_file}"
                    )

                checkpoint = torch.load(local_ckpt_file, weights_only=False)

                # version check
                ckpt_fsdp_version = FSDPVersion(checkpoint["fsdp_version"])
                if ckpt_fsdp_version != cls.get_fsdp_version():
                    raise ValueError(
                        f"FSDP version mismatch: {ckpt_fsdp_version} != {cls.get_fsdp_version()}"
                    )

                training_state.load_state_dict(checkpoint)
            else:
                from torch.distributed import checkpoint as dcp

                remote_checkpoint = is_s3_checkpoint_uri(load_path)
                if remote_checkpoint:
                    dcp_load_path = (
                        load_path
                        if load_path.rstrip("/").endswith("/dcp_checkpoint")
                        else join_checkpoint_path(load_path, "dcp_checkpoint")
                    )
                    storage_reader = _make_fsspec_reader(dcp_load_path)
                else:
                    import glob

                    dcp_dir = os.path.join(load_path, "dcp_checkpoint")
                    dcp_load_path = dcp_dir if os.path.isdir(dcp_dir) else load_path
                    distcp_files = glob.glob(os.path.join(dcp_load_path, "*.distcp"))
                    if len(distcp_files) == 0:
                        raise FileNotFoundError(
                            "Could not find a valid DCP checkpoint under "
                            f"'{dcp_load_path}'. "
                        )
                    storage_reader = FileSystemReader(dcp_load_path)

                if hasattr(cls, "logger") and cls.logger is not None:
                    cls.logger.info(
                        f"[Checkpoint] loading DCP checkpoint from {dcp_load_path}"
                    )

                metadata_keys = set(
                    storage_reader.read_metadata().state_dict_metadata
                )
                rng_state_format = _dcp_rng_state_format(
                    dcp_load_path,
                    world_size=torch.distributed.get_world_size(),
                    metadata_keys=metadata_keys,
                    allow_rank_local_rng_subset=allow_rank_local_rng_subset,
                )
                omitted_optimizer_defaults = (
                    _dcp_missing_optimizer_group_defaults(metadata_keys)
                )
                with _dcp_process_group() as checkpoint_group:
                    training_state = Checkpoint(
                        model=model,
                        optimizers=optimizers,
                        lr_schedulers=lr_schedulers,
                        opts=opts,
                        fsdp_version=cls.get_fsdp_version(),
                        checkpoint_format=checkpoint_format,
                        process_group=checkpoint_group,
                        rng_state_format=rng_state_format,
                        allow_optimizer_fqn_fsdp_wrapper_remap=(
                            allow_optimizer_fqn_fsdp_wrapper_remap
                        ),
                    )
                    with _temporarily_omit_optimizer_group_defaults(
                        optimizers, omitted_optimizer_defaults
                    ) as omitted_count:
                        if (
                            omitted_count > 0
                            and hasattr(cls, "logger")
                            and cls.logger is not None
                        ):
                            cls.logger.info(
                                "[Checkpoint] loading legacy optimizer schema; "
                                f"runtime defaults omitted during planning: "
                                f"{omitted_optimizer_defaults}"
                            )
                        load_kwargs = {"process_group": checkpoint_group}
                        if remote_checkpoint:
                            load_kwargs["storage_reader"] = storage_reader
                        else:
                            load_kwargs["checkpoint_id"] = dcp_load_path
                        dcp.load({"fsdp_checkpoint": training_state}, **load_kwargs)
                        if (
                            training_state.optimizer_fqn_bridge_used
                            and hasattr(cls, "logger")
                            and cls.logger is not None
                        ):
                            cls.logger.info(
                                "[Checkpoint] loaded optimizer through canonical "
                                "FSDP FQN bridge; source FQNs remapped: "
                                f"{training_state.optimizer_fqn_remap_count}"
                            )
        except BaseException as e:
            import traceback

            if hasattr(cls, "logger") and cls.logger is not None:
                cls.logger.error(f"Failed to load checkpoint from {load_path}: {e}")
            traceback.print_exc()
            raise e

        torch.distributed.barrier()

    def get_model_state_dict(
        self, model: Union[FSDP, FSDPModule], cpu_offload: bool, full_state_dict: bool
    ) -> dict:
        """
        Get the full model state dict of FSDP2 from all ranks.

        Args:
            - model (FSDPModule): The FSDP2 wrapped model.
            - cpu_offload (bool): Whether returned state_dict's value will be offloaded to CPU. If true, will
                be copied to CPU memory, or just keep a reference to the original GPU tensor.
            - full_state_dict (bool): Whether to get the full state dict.

        Returns:
            - dict: The state dict of the FSDP/FSDP2 wrapped model according to the specified options.
        """
        opts = StateDictOptions(
            cpu_offload=cpu_offload, full_state_dict=full_state_dict
        )
        state_dict = get_model_state_dict(model=model, options=opts)
        return state_dict

    def load_model_with_state_dict(
        self,
        model: FSDPModule,
        model_state_dict,
        cpu_offload: bool,
        full_state_dict: bool,
    ):
        opts = StateDictOptions(
            cpu_offload=cpu_offload, full_state_dict=full_state_dict
        )
        set_model_state_dict(
            model=model,
            model_state_dict=model_state_dict,
            options=opts,
        )

    @abstractmethod
    def offload_optimizer(self, optimizer: Optimizer) -> None: ...

    @abstractmethod
    def onload_optimizer(self, optimizer: Optimizer, device: torch.device) -> None: ...

    @abstractmethod
    def offload_param_and_grad(
        self, model: Union[FSDP, FSDPModule], offload_grad: bool
    ) -> None: ...

    @abstractmethod
    def onload_param_and_grad(
        self, model: Union[FSDP, FSDPModule], device: torch.device, onload_grad: bool
    ) -> None: ...

    @abstractmethod
    def before_micro_batch(
        self, model: Union[FSDP, FSDPModule], is_last_micro_batch: bool
    ) -> ContextManager: ...

    def setup_inference_sync_actor_ranks(self, inference: "FSDPInference") -> None:
        """
        See `setup_actor_sync_inference_ranks` for details. It will send the sharding metadata
        (including offsets and sizes for each param) to all actor workers, waiting to receive
        their responses(whether inference workers need params from them and offsets,size if so).

        Args:
            - inference (FSDPInference): The FSDP inference worker.
        """
        # param name -> (global_start, needed_size)
        local_meta: list[str, tuple[int, int]] = {}
        inference_model_state_dict = inference.get_model_state_dict(
            cpu_offload=False, full_state_dict=False
        )
        inference_world_size = inference._world_size
        inference_rank = inference._rank
        for name, param in inference_model_state_dict.items():
            if isinstance(param, DTensor):
                full_tensor_size = param.numel()

                shard_size = (
                    full_tensor_size + inference_world_size - 1
                ) // inference_world_size
                global_start = inference_rank * shard_size
                # last rank may have smaller shard
                global_end = min(global_start + shard_size, full_tensor_size)
                needed_size = global_end - global_start
                if needed_size > 0:
                    local_meta[name] = (global_start, needed_size)
            elif torch.is_tensor(param):
                full_tensor_size = param.numel()
                local_meta[name] = (0, full_tensor_size)

        actor_group = inference._actor_group_name
        for actor_rank in range(inference._actor_world_size):
            inference.send(
                dst_rank=actor_rank, dst_group_name=actor_group, object=local_meta
            )

        jobs = [
            inference.recv(
                src_rank=actor_rank, src_group_name=actor_group, async_op=True
            )
            for actor_rank in range(inference._actor_world_size)
        ]
        results = [job.wait() for job in jobs]

        for actor_rank, resp in enumerate(results):
            if resp:
                inference._actor_dst_map[actor_rank] = resp

    def setup_actor_sync_inference_ranks(self, actor: "FSDPActor") -> None:
        """
        Setup the mapping from actor ranks to inference ranks for synchronizing
        their sharded params. It will receive the sharding metadata from all inference workers,
        compute which params need to be sent back to each inference worker, and then send it's metadata
        (including offsets and sizes for each param) to the corresponding inference workers.
        Actually, unlike FSDP, FSDP2's using of DTensor does do better than FSDP's FlatParams,
        it sharded params can be directly computed, but for further ergonomic and development consideration
        (like support multi-dim sharding in future), we still use this way to exchange sharding metadata.

        Args:
            - actor (FSDPActor): The FSDP actor worker.
        """
        inference_group = actor._inference_group_name
        jobs = [
            actor.recv(
                src_rank=inference_rank, src_group_name=inference_group, async_op=True
            )
            for inference_rank in range(actor._inference_world_size)
        ]

        inference_requests: list[dict] = [job.wait() for job in jobs]

        actor_world_size = actor._world_size
        actor_rank = actor._rank

        local_meta = {}
        actor_model_state_dict = actor.get_model_state_dict(
            cpu_offload=False, full_state_dict=False
        )
        for name, param in actor_model_state_dict.items():
            if isinstance(param, DTensor):
                full_tensor_size = param.numel()
                shard_size = (
                    full_tensor_size + actor_world_size - 1
                ) // actor_world_size
                global_start = actor_rank * shard_size
                global_end = min(global_start + shard_size, full_tensor_size)
                size = global_end - global_start
                if size > 0:
                    local_meta[name] = (global_start, size)
            elif torch.is_tensor(param):
                full_tensor_size = param.numel()
                local_meta[name] = (0, full_tensor_size)

        for inference_rank, inference_param_metadata in enumerate(inference_requests):
            resp = {}
            has_intersection = False
            for name, (inf_offset, inf_size) in inference_param_metadata.items():
                if name in local_meta:
                    act_offset, act_size = local_meta[name]
                    # check overlap
                    start1, end1 = inf_offset, inf_offset + inf_size
                    start2, end2 = act_offset, act_offset + act_size

                    global_start = max(start1, start2)
                    global_end = min(end1, end2)
                    # it means there is intersection between this actor shard and sender inference shard,
                    # so we just calculate the intersection part and send back to inference worker
                    if global_start < global_end:
                        needed_sizes = global_end - global_start
                        act_shard_offset = global_start - act_offset
                        inf_shard_offset = global_start - inf_offset
                        resp[name] = (act_shard_offset, inf_shard_offset, needed_sizes)
                        has_intersection = True

            if has_intersection:
                actor._inference_dst_map[inference_rank] = list(resp.keys())

            actor.send(
                dst_rank=inference_rank,
                dst_group_name=inference_group,
                object=resp,
            )
        actor.logger.info(
            f"Actor rank {actor._rank} will send params to inference ranks: {actor._inference_dst_map.keys()}"
        )
