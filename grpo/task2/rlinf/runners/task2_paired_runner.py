"""Historical Task2 GRPO with checkpoint-triggered external exact50 evaluation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

from omegaconf import OmegaConf

from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.utils.task2_paired_io import publish_snapshot, validate_snapshot, write_json


class Task2PairedRunner(EmbodiedRunner):
    """Export every ten rounds and save complete resume state every round."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from dreamrl_cosmos3.task2_wm_comparison.contracts import CHECKPOINTS

        paired = self.cfg.runner.task2_paired
        self._paired_arm = str(paired.arm)
        selected = CHECKPOINTS[self._paired_arm]
        if (
            self.max_steps != int(paired.get("expected_rounds", 100))
            or self.cfg.runner.save_interval != 1
            or self.cfg.runner.eval_snapshot_interval != int(paired.get("snapshot_interval", 10))
            or self.cfg.runner.eval_at_start
            or self.cfg.env.train.fd.checkpoint_uri != selected["uri"]
            or self.cfg.env.train.fd.checkpoint_manifest_sha256
            != selected["manifest_sha256"]
        ):
            raise ValueError("Paired Task2 schedule or frozen world model differs")
        self._paired_publisher = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="task2-snapshot"
        )
        self._paired_pending = None
        self._paired_started = float(
            os.environ.get("TASK2_ALLOCATION_STARTED_UNIX", time.time())
        )

    def _paired_root(self) -> Path:
        return Path(str(self.cfg.runner.logger.log_path))

    def _paired_restore_staging_root(self) -> Path:
        """Select a restore directory readable by every actor node."""
        configured = self.cfg.runner.task2_paired.get("restore_staging_root")
        if configured:
            root = Path(str(configured))
            if not root.is_absolute() or root.is_symlink():
                raise ValueError("Restore staging must be an absolute physical directory")
            root.mkdir(mode=0o700,parents=True,exist_ok=True)
            return root.resolve(strict=True)
        if int(self.cfg.cluster.num_nodes) > 1:
            raise ValueError("Multi-node restore requires a shared restore_staging_root")
        from rlinf.utils.dcp_eval_weights import _resolve_staging_root

        return _resolve_staging_root(None)

    def _restore_paired_initial_sync_receipt(self) -> None:
        """Restore the original baseline; never treat resumed weights as step zero."""
        paired = self.cfg.runner.task2_paired
        gate = self.cfg.runner.get("eval_sync_fingerprint_gate", {})
        if not (
            paired.get("resume_admission")
            and gate.get("enabled", False)
            and gate.get("require_change_from_initial", False)
        ):
            return
        from rlinf.utils.task2_paired_recovery import read_initial_sync_receipt

        path = paired.get("initial_sync_receipt")
        digest = paired.get("initial_sync_receipt_sha256")
        if not path or not digest:
            raise RuntimeError("Paired resume requires the sealed initial sync receipt")
        receipt = read_initial_sync_receipt(
            str(path), str(digest),
            actor_ranks=int(gate.expected_actor_ranks),
            rollout_ranks=int(gate.expected_rollout_ranks),
            profile=str(gate.profile),
        )
        target = self._paired_root() / "initial_sync_fingerprint_gate.json"
        if target.exists():
            if json.loads(target.read_text()) != receipt:
                raise RuntimeError("Initial sync receipt changed across attempts")
        else:
            write_json(target, receipt)
        self._initial_sync_fingerprint_receipt = receipt

    def init_workers(self):
        self._restore_paired_initial_sync_receipt()
        super().init_workers()
        paired = self.cfg.runner.task2_paired
        if not paired.get("resume_admission"):
            return
        from rlinf.utils.checkpoint_storage import validate_s3_checkpoint
        from rlinf.utils.dcp_eval_weights import _prefetch_s3_dcp
        from rlinf.utils.task2_paired_recovery import read_resume_admission, verify_resume_state

        admission = read_resume_admission(
            str(paired.resume_admission), str(paired.resume_admission_sha256),
            str(self.cfg.runner.task2_fd10000_imagined_checkpoint_contract.run_id),
        )
        uri = admission["checkpoint_uri"]
        receipt = validate_s3_checkpoint(uri, expected_dcp_shards=8)
        if receipt["manifest_sha256"] != admission["checkpoint_manifest_sha256"]:
            raise RuntimeError("Admitted checkpoint manifest changed")
        Path(os.environ["RLINF_EVAL_WEIGHTS_STAGING_ROOT"]).mkdir(
            parents=True, exist_ok=True
        )
        staging, dcp_root = _prefetch_s3_dcp(
            uri, staging_root=self._paired_restore_staging_root()
        )
        with staging:
            self.actor.load_checkpoint(str(dcp_root)).wait()
        self.global_step = int(admission["global_step"])
        self._load_init_state_dataset_queue(uri)
        ranks = self.actor.paired_checkpoint_probe().wait()
        queue = self._init_state_dataset_queue.state_dict()
        verify_resume_state(admission, ranks, queue)
        completed_steps = self.global_step * 3
        counters = self.actor.restore_paired_optimizer_steps(completed_steps).wait()
        if (
            len(counters) != 8
            or sorted(row["rank"] for row in counters) != list(range(8))
            or any(row["optimizer_steps"] != completed_steps for row in counters)
        ):
            raise RuntimeError("Restored actor update counters differ from admitted round")
        write_json(self._paired_root() / "QUOTA_RESUME_GATE.json", {
            "status": "passed", "checkpoint_uri": uri,
            "checkpoint_manifest_sha256": receipt["manifest_sha256"],
            "full_live_state_identical": True, "queue_identical": True,
            "rank_count": len(ranks), "step": self.global_step,
            "optimizer_steps": completed_steps, "actor_update_counters": counters,
        })

    def _join_snapshot_publication(self) -> None:
        if self._paired_pending is not None:
            self._paired_pending.result()
            self._paired_pending = None

    def _save_eval_snapshot(self) -> None:
        # One uploader and one outstanding immutable snapshot bound memory/disk
        # use. Never drop an anchor when publication is slower than training.
        self._join_snapshot_publication()
        root = self._paired_root() / "eval_snapshots" / f"step-{self.global_step:08d}"
        root.mkdir(parents=True, exist_ok=False)
        actor_root = root / "actor"
        self.actor.save_model_weights(str(actor_root)).wait()
        contract = self.cfg.runner.task2_fd10000_imagined_checkpoint_contract
        _, frozen = self._collect_task2_fd10000_frozen_reports(contract)
        paired = self.cfg.runner.task2_paired
        source = OmegaConf.to_container(paired.source, resolve=True)
        self._paired_pending = self._paired_publisher.submit(
            publish_snapshot,
            actor_root / "model_state_dict/full_weights.pt",
            arm=self._paired_arm,
            step=int(self.global_step),
            run_id=str(contract.run_id),
            source=source,
            output_uri=f"{paired.eval_snapshot_uri}/step-{self.global_step:08d}",
            frozen_runtime=frozen,
        )

    def _save_checkpoint(self):
        before = (
            self.actor.paired_checkpoint_probe().wait()
            if self.global_step in (0, 1)
            else None
        )
        super()._save_checkpoint()
        if self.global_step in (0, 1):
            # Checkpoint publication includes S3 inventory and readback. Admit
            # step0 to L40 only after a full model/optimizer/scheduler/RNG restore.
            self._advance_checkpoint_pipeline(wait=True)
            from rlinf.utils.checkpoint_storage import validate_s3_checkpoint
            from rlinf.utils.dcp_eval_weights import (
                _prefetch_s3_dcp,
            )

            checkpoint = self._checkpoint_output_dir()
            receipt = validate_s3_checkpoint(checkpoint, expected_dcp_shards=8)
            # Fetch once into storage visible to every actor node, using the
            # existing bounded, 429-aware transport.
            # Keep every shard alive until all ranks finish the full-state load.
            staging, dcp_root = _prefetch_s3_dcp(
                checkpoint, staging_root=self._paired_restore_staging_root()
            )
            with staging:
                self.actor.load_checkpoint(str(dcp_root)).wait()
            self._load_init_state_dataset_queue(checkpoint)
            after = self.actor.paired_checkpoint_probe().wait()
            write_json(
                self._paired_root() / ("CHECKPOINT_RESTORE_COMPARISON.json" if self.global_step == 0 else "STEP1_CHECKPOINT_RESTORE_COMPARISON.json"),
                {
                    "status": "passed" if before == after else "not_met",
                    "before": before,
                    "after": after,
                },
            )
            if before != after:
                raise RuntimeError(
                    "Full DCP roundtrip changed model, optimizer, scheduler, or rank RNG"
                )
            write_json(
                self._paired_root() / ("CHECKPOINT_RESTORE_GATE.json" if self.global_step == 0 else "STEP1_CHECKPOINT_RESTORE_GATE.json"),
                {
                    "status": "passed",
                    "step": self.global_step,
                    "checkpoint": receipt,
                    "rank_count": len(after),
                    "full_live_state_identical": True,
                },
            )
        if self.global_step in self.cfg.runner.task2_paired.get("evaluation_steps", list(range(0, 101, 10))):
            self._save_eval_snapshot()

    def _maybe_eval_and_checkpoint(self, step: int) -> dict:
        self._eval_early_stop_requested = False
        if self.global_step in self.cfg.runner.task2_paired.get("evaluation_steps", list(range(0, 101, 10))):
            self._set_worker_global_step()
            self.update_rollout_weights()
            self._write_live_eval_sync_fingerprint_receipt()
        self._save_checkpoint()
        return {}

    def _wait_paired_step0_gate(self) -> bool:
        """Admit a sealed anchor with blocking or asynchronous evaluation."""
        mode = self.cfg.runner.task2_paired.get("step0_evaluation_mode", "blocking")
        if mode not in {"blocking", "asynchronous"}:
            raise ValueError("step0_evaluation_mode must be blocking or asynchronous")
        self._join_snapshot_publication()
        snapshot = validate_snapshot(
            self._paired_root() / "eval_snapshots/step-00000000/COMPLETE.json"
        )
        receipt = Path(str(self.cfg.runner.task2_paired.step0_gate))
        if mode == "asynchronous" and not receipt.is_file():
            write_json(
                self._paired_root() / "STEP0_EVAL_DEFERRED.json",
                {
                    "status": "pending_evaluation",
                    "evaluation_mode": mode,
                    "training_admitted": True,
                    "parity_verified": False,
                    "run_id": snapshot["run_id"],
                    "step": 0,
                    "policy_tensor_sha256": snapshot["tensor_fingerprint"]["state_sha256"],
                    "snapshot": str(self._paired_root() / "eval_snapshots/step-00000000/COMPLETE.json"),
                    "expected_parity_receipt": str(receipt),
                },
            )
            self.logger.info(
                "Initial snapshot sealed; exact50 evaluation runs asynchronously "
                "and does not block policy updates. Parity remains unverified."
            )
            return True
        deadline = time.monotonic() + float(
            self.cfg.runner.task2_paired.step0_timeout_seconds
        )
        while not receipt.is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "Paired step0 policy/action/simulator admission is unavailable"
                )
            self.logger.info(
                "Waiting for the allocated L40 step0 parity gate: %s", receipt
            )
            time.sleep(30)
        gate = json.loads(receipt.read_text())
        if (
            gate.get("status") != "passed"
            or gate.get("policy_tensor_sha256")
            != snapshot["tensor_fingerprint"]["state_sha256"]
            or gate.get("run_ids", {}).get(self._paired_arm) != snapshot["run_id"]
            or gate.get("initial_state_ids") != list(range(50))
            or gate.get("actions_identical") is not True
            or gate.get("outcomes_identical") is not True
        ):
            raise RuntimeError("Paired step0 parity receipt differs from this run")
        return True

    def _write_task2_fd10000_outer_step_receipt(self, **kwargs) -> None:
        super()._write_task2_fd10000_outer_step_receipt(**kwargs)
        environment = kwargs["environment_metrics"]
        if self.global_step == 1:
            write_json(
                self._paired_root() / "RESTORED_ONE_ROUND_GATE.json",
                {
                    "status": "passed",
                    "step": 1,
                    "optimizer_subupdates": 3,
                    "full_dcp_restored_at_step0": True,
                    "frozen_runtime_and_logprob_checks": "historical_per_update_gates",
                },
            )
        previous = (
            self._paired_root() / "costs" / f"step-{self.global_step - 1:08d}.json"
        )
        prior = (
            json.loads(previous.read_text())
            if previous.is_file()
            else {"generated_trajectories": 0}
        )
        write_json(
            self._paired_root() / "costs" / f"step-{self.global_step:08d}.json",
            {
                "step": self.global_step,
                "generated_trajectories": prior["generated_trajectories"]
                + int(environment["generated_trajectories"]),
                "retained_trajectories": self.global_step * 512,
                "gpu_hours": (time.time() - self._paired_started) * 8 / 3600,
                "model_reward_mean": float(environment["rm_positive_rate"]) * 5,
            },
        )

    def _write_task2_fd10000_training_complete(self) -> None:
        self._advance_checkpoint_pipeline(wait=True)
        self._join_snapshot_publication()
        if self.global_step != 100:
            raise RuntimeError("Paired training did not reach the predeclared endpoint")
        anchors = [
            validate_snapshot(
                self._paired_root()
                / "eval_snapshots"
                / f"step-{step:08d}/COMPLETE.json",
                verify_weights=False,
            )
            for step in range(0, 101, 10)
        ]
        write_json(
            self._paired_root() / "TRAINING_COMPLETE.json",
            {
                "status": "training_complete_evaluation_pending",
                "arm": self._paired_arm,
                "step": 100,
                "optimizer_sub_step": 300,
                "snapshot_count": len(anchors),
                "evaluation_steps": list(range(0, 101, 10)),
                "gpu_hours": (time.time() - self._paired_started) * 8 / 3600,
            },
        )

    def _finish_run(self) -> None:
        try:
            self._join_snapshot_publication()
        finally:
            self._paired_publisher.shutdown(wait=True)
            super()._finish_run()
