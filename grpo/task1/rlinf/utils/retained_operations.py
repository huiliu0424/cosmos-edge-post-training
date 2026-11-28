"""Operational accounting; never consumes training RNG or changes tensors."""

import asyncio
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    with temporary.open("w") as stream:
        os.chmod(temporary, 0o600)
        json.dump(value, stream, indent=2)
        stream.write("\n")
    temporary.replace(path)


def record_phase(root, phase, step, seconds, **extra):
    root = Path(root) / "timings"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / f"step-{int(step):08d}.jsonl"
    row = dict(time=time.time(), phase=phase, step=int(step), seconds=seconds, **extra)
    with path.open("a") as stream:
        os.chmod(path, 0o600)
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(row, sort_keys=True) + "\n")


@contextmanager
def measured(root, phase, step):
    start = time.monotonic()
    outcome = "complete"
    try:
        yield
    except BaseException:
        outcome = "failed"
        raise
    finally:
        record_phase(root, phase, step, time.monotonic() - start, status=outcome)


class DiskReservation:
    """Reserve space across both owners under one shared flock.

    Reservations are never reclaimed using heartbeat age. A crashed owner must
    be reconciled explicitly before its reservation can be reused.
    """

    def __init__(self, control, run_id, segment, required, floor):
        self.control = Path(control)
        self.run_id = run_id
        self.segment = segment
        self.required = int(required)
        self.floor = int(floor)
        self.identity = dict(pid=os.getpid(), host=socket.gethostname(), segment=segment)

    @contextmanager
    def locked(self):
        with (self.control / "storage.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.control / "STORAGE_RESERVATIONS.json"
            rows = json.loads(path.read_text()) if path.exists() else {}
            yield path, rows

    def acquire(self, step):
        with self.locked() as (path, rows):
            own = rows.get(self.run_id)
            if own:
                if any(own[k] != v for k, v in self.identity.items()) or own["step"] != step:
                    raise RuntimeError("Prior storage reservation requires explicit reconciliation")
                return True
            reserved = sum(row["bytes"] for row in rows.values())
            if shutil.disk_usage(self.control).free - reserved < self.required + self.floor:
                return False
            rows[self.run_id] = dict(**self.identity, step=step, bytes=self.required, time=time.time())
            atomic_json(path, rows)
            return True

    def release(self, step):
        with self.locked() as (path, rows):
            own = rows.get(self.run_id)
            if own is None:
                raise RuntimeError("Snapshot has no storage reservation")
            if own["step"] != step or any(own[k] != v for k, v in self.identity.items()):
                raise RuntimeError("Storage reservation ownership differs")
            del rows[self.run_id]
            atomic_json(path, rows)


class RetainedOperationsMixin:
    def init_workers(self):
        with measured(self._paired_root(), "startup_init_and_full_state_restore", 0):
            return super().init_workers()

    def _storage_reservation(self):
        cfg = self.cfg.runner.retained_io
        return DiskReservation(
            str(cfg.shared_control),
            str(self.cfg.runner.task2_fd10000_imagined_checkpoint_contract.run_id),
            self._paired_root().name,
            cfg.snapshot_reservation_bytes,
            cfg.shared_free_floor_bytes,
        )

    def _collect_training_rollouts(self):
        cfg = self.cfg.runner.retained_io
        reservation = self._storage_reservation()
        step = int(self.global_step) + 1
        workers = []
        campaign = Path(os.environ["TASK2_CAMPAIGN_ROOT"])
        start = time.monotonic()
        try:
            while True:
                if (campaign / "STOP").exists():
                    raise RuntimeError("User stop requested while waiting for storage")
                local_ready = shutil.disk_usage("/tmp").free >= int(cfg.local_free_floor_bytes)
                if local_ready and reservation.acquire(step):
                    break
                if not workers:
                    for rank in range(8):
                        workers.append(subprocess.Popen([
                            sys.executable, "-B", str(campaign / "80.py"), "--index", str(rank)
                        ]))
                if any(child.poll() is not None for child in workers):
                    raise RuntimeError("Storage-wait retention worker exited")
                atomic_json(self._paired_root() / "STORAGE_WAIT.json", dict(
                    status="waiting", next_round=step, time=time.time(),
                    shared_free_bytes=shutil.disk_usage(str(cfg.shared_control)).free,
                    local_free_bytes=shutil.disk_usage("/tmp").free,
                ))
                time.sleep(float(cfg.poll_seconds))
        finally:
            for child in workers:
                if child.poll() is None:
                    child.terminate()
            for child in workers:
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        atomic_json(self._paired_root() / "STORAGE_WAIT.json", dict(
            status="reserved", next_round=step, time=time.time(),
        ))
        record_phase(self._paired_root(), "capacity_wait", step, time.monotonic() - start)
        with measured(self._paired_root(), "sampling_and_refill_wall", step):
            return super()._collect_training_rollouts()

    def _save_checkpoint(self):
        with measured(self._paired_root(), "checkpoint_foreground_including_snapshot", self.global_step):
            return super()._save_checkpoint()

    def _start_async_checkpoint(self):
        with measured(self._paired_root(), "dcp_staging_and_prior_pipeline_wait", self.global_step):
            return super()._start_async_checkpoint()

    def _join_snapshot_publication(self):
        if self._paired_pending is None:
            return
        with measured(self._paired_root(), "wait_previous_snapshot_publication", self.global_step):
            return super()._join_snapshot_publication()

    def _save_eval_snapshot(self):
        result = super()._save_eval_snapshot()
        if self.global_step > 0:
            self._storage_reservation().release(int(self.global_step))
        return result


def reconcile_log(path, payload):
    """Append a verified suffix, preserving the prior log if the source resets."""
    path = Path(path)
    data = payload.encode("utf-8")
    prior = path.read_bytes() if path.exists() else b""
    if data.startswith(prior):
        with path.open("ab") as stream:
            stream.write(data[len(prior):])
    elif data != prior:
        path.rename(path.with_name(path.name + f".{time.time_ns()}.previous"))
        path.write_bytes(data)
    path.chmod(0o600)


class LogMirror:
    def __init__(self, client, submission, path):
        self.client, self.submission, self.path = client, submission, Path(path)
        self.loop = None
        self.task = None
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        async def consume():
            self.loop = asyncio.get_running_loop()
            self.task = asyncio.current_task()
            with self.path.open("ab", buffering=0) as stream:
                self.path.chmod(0o600)
                async for chunk in self.client.tail_job_logs(self.submission):
                    stream.write(chunk.encode("utf-8"))
        try:
            asyncio.run(consume())
        except asyncio.CancelledError:
            pass
        except Exception as error:
            self.error = type(error).__name__

    def finish(self):
        if self.loop and self.task and not self.task.done() and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.task.cancel)
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise RuntimeError("Log mirror failed to stop")
        reconcile_log(self.path, self.client.get_job_logs(self.submission))
