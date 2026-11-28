"""Serialize training and exact-state evaluation on one retained allocation."""
import json
from pathlib import Path

from rlinf.runners.task2_paired_runner import Task2PairedRunner
from rlinf.utils.task2_paired_io import write_json
from rlinf.utils.task2_paired_recovery import state_digest


from rlinf.utils.retained_operations import RetainedOperationsMixin


class RetainedRunner(RetainedOperationsMixin, Task2PairedRunner):
    def _save_checkpoint(self):
        # A full-state resume at step 0 reuses its committed immutable checkpoint.
        # init_workers has already restored and verified all rank and queue state.
        if self.global_step == 0 and self.cfg.runner.task2_paired.get("resume_admission"):
            gate = json.loads((self._paired_root() / "QUOTA_RESUME_GATE.json").read_text())
            if (gate.get("status") != "passed" or gate.get("step") != 0
                    or gate.get("full_live_state_identical") is not True
                    or gate.get("queue_identical") is not True
                    or gate.get("rank_count") != 8):
                raise RuntimeError("Step0 reuse requires verified exact full-state restore")
            from rlinf.utils.task2_paired_recovery import read_resume_admission
            from rlinf.utils.task2_paired_io import validate_snapshot
            paired = self.cfg.runner.task2_paired
            admission = read_resume_admission(str(paired.resume_admission),
                str(paired.resume_admission_sha256),
                str(self.cfg.runner.task2_fd10000_imagined_checkpoint_contract.run_id))
            if (gate["checkpoint_uri"] != admission["checkpoint_uri"]
                    or gate["checkpoint_manifest_sha256"] != admission["checkpoint_manifest_sha256"]):
                raise RuntimeError("Restored checkpoint differs from admission")
            snap = validate_snapshot(self._paired_root() / "eval_snapshots/step-00000000/COMPLETE.json")
            if (snap["step"] != 0 or snap["run_id"] != admission["target_run_id"]
                    or snap["tensor_fingerprint"]["state_sha256"] != admission["policy_tensor_sha256"]):
                raise RuntimeError("Reused step0 snapshot differs from restored policy")
            write_json(self._paired_root() / "STEP0_CHECKPOINT_REUSED.json", {
                "status": "passed", "checkpoint_uri": gate["checkpoint_uri"],
                "step": 0, "full_live_state_identical": True,
                "immutable_checkpoint_republished": False,
            })
            return
        return super()._save_checkpoint()

    def _maybe_eval_and_checkpoint(self, step):
        result = super()._maybe_eval_and_checkpoint(step)
        if self.global_step == int(self.cfg.runner.task2_paired.segment_end):
            self._eval_early_stop_requested = True
        return result

    def _write_task2_fd10000_training_complete(self):
        """Verify a resumable segment boundary without claiming the full run finished."""
        self._advance_checkpoint_pipeline(wait=True)
        self._join_snapshot_publication()
        paired = self.cfg.runner.task2_paired
        if self.global_step != int(paired.segment_end):
            raise RuntimeError('Training did not reach its sealed segment boundary')
        from rlinf.utils.checkpoint_storage import validate_s3_checkpoint
        from rlinf.utils.dcp_eval_weights import _prefetch_s3_dcp, _resolve_staging_root
        uri = self._checkpoint_output_dir()
        receipt = validate_s3_checkpoint(uri, expected_dcp_shards=8)
        before = self.actor.paired_checkpoint_probe().wait()
        queue_before = self._init_state_dataset_queue.state_dict()
        staging, dcp_root = _prefetch_s3_dcp(uri, staging_root=_resolve_staging_root(None))
        with staging:
            self.actor.load_checkpoint(str(dcp_root)).wait()
        self._load_init_state_dataset_queue(uri)
        after = self.actor.paired_checkpoint_probe().wait()
        queue_after = self._init_state_dataset_queue.state_dict()
        if before != after or state_digest(queue_before) != state_digest(queue_after):
            raise RuntimeError('Segment DCP roundtrip changed live training state')
        contract = self.cfg.runner.task2_fd10000_imagined_checkpoint_contract
        admission = dict(kind='cosmos_rl_full_dcp_resume_admission',
            status='admitted_for_quota_resume_only', source_run_id=str(contract.run_id),
            target_run_id=str(contract.run_id),global_step=int(self.global_step),maximum_rounds=int(paired.expected_rounds),
            dcp_shards=8,checkpoint_uri=uri,checkpoint_manifest_sha256=receipt['manifest_sha256'],
            rank_state_sha256=state_digest(after),queue_state_sha256=state_digest(queue_after))
        write_json(self._paired_root()/'RESUME.json',admission)
        write_json(self._paired_root()/'SEGMENT_COMPLETE.json',dict(status='complete',
            round=int(self.global_step),optimizer_updates=int(self.global_step)*3,
            final=self.global_step==int(paired.expected_rounds),checkpoint=receipt))

