# Validation

## Executed locally

- Conditional-critic, gradient-control, GRPO group/mask, data-alignment, heldout-split, typed-config, task-identity and policy-package identity/tamper and policy-type scope, selected-round stopping and historical-result consistency CPU tests: **27 passed**, using the local CPU helper runtime (PyTorch 2.6 CPU). This validates loss differentiation, detached conditions, gradients for every chunk, ordered-action conditioning, and the adversarial contribution cap; it is not a validation of the training CUDA ABI.
- Both world models were restored from their source manifests with all 18 model members checked against source SHA-256 values.
- The model-only exports preserve the tensor shard bytes. For each world model, all 8,784 tensor archive extents were checked and their serialization metadata inspected. Original DCP storage-path metadata was removed, and planner/storage extents were retained.
- The independent policy-init source is checked against pinned source manifest and multipart ETags; publication SHA-256 values are computed locally. No pre-existing source SHA-256 is claimed for this artifact. All 8,784 tensor archives were inspected, storage-path metadata removed, and the 549 regular / 549 EMA tensor keys checked with the DCP metadata reader.
- Historical maxima were checked against all 123 complete per-episode evaluation reports: Task1 round 72 = 44/50 (88%); Task2 round 16 = 50/50 (100%). These are descriptive maxima on repeatedly evaluated states, distinct from the earlier approximate reference checkpoints.
- The two trained policy packages were rebuilt as plain 549-tensor state dictionaries; source file SHA-256 values and every input/output tensor hash were verified. Serialization metadata, trainer, optimizer and RNG state were excluded.
- Python source compilation and final publication content checks are recorded separately in the private release audit.
- The Task2 runtime/configuration is aligned to the actual multi-node C-model run, including its counter/restore fixes; fresh replay clears historical resume admissions. Selected segment boundaries are 72 / 16, while original maximum-budget guards remain intact.

- The selected historical C-model endpoints have been identified: Task1 round 72 and Task2 round 16. Four complete canonical simulator reports were rechecked, including all per-episode outcomes, exact task/reset IDs, recorded weight identities and the frozen post-12k identity. These historical results are not new evaluations; see `docs/grpo-results.json`.

## Asset release checks

- All five additional asset repositories were uploaded with title `upload ckpt` and empty commit bodies. Every published file was read back anonymously in full and SHA-256 checked; this includes all rollout archives.
- The paired corpus has 2,000 training and 500 heldout episodes. Every source input used in the export was checked against the local migration/restoration hash audit. All numerical arrays and all 5,000 video files were preserved; unused private provenance fields were removed. All archive members were extracted and verified against the content manifest. Four representative train/heldout camera videos decoded to 240 frames at 256×256 using FFmpeg.
- The reward inference export preserves all 188 tensors. Private storage metadata was removed; the public recipes and runtime guards pin the new file digest. Both task reward-contract validators accepted the exported payload on CPU. No reward-network forward pass or GPU parity run is claimed.
- All 100 reset NPZs retained their original file and pixel hashes. The task-specific pool reader classes, isolated from unrelated distributed imports, loaded all 50 states per task using the exported completion receipts.
- The original language tensor file is unchanged. The full supplied language-cache reader and its hash dependency accepted the exported manifest and loaded all 11 entries on CPU, without importing the distributed registry.
- Both task asset bindings were checked against the real packages. CPU tests cover pinned-manifest/file tampering, archive traversal/symlink escape, missing members and content hashes in addition to the existing algorithm tests.

## Remaining conditions

- All five models were uploaded with commit title `upload ckpt` and an empty body. Remote file hashes and anonymous downloads were verified before publication links were promoted; immutable revisions are in `artifacts.json`.
- The fixed rollout corpus, reward checkpoint, both reset pools and language cache are published at the immutable revisions in `assets.json`. Download and binding instructions are in `docs/ASSETS.md`. The independent policy-init package remains in the model release.
- The fresh post-training trainer integration has not been executed on GPUs. Its distributed numerical parity and full-state restore path have not been demonstrated. The entry rejects a nonzero fresh start.
- The supplied GRPO scientific recipes and task-specific runtime still require current deployment bindings, dependency overlays, source/weight seals, new parity receipts, object storage and a Ray deployment. A path/configuration check does not validate these dependencies.
- The original NATTEN, LIBERO and LeRobot wheel availability/ABI must be verified in the chosen training and simulator images. Observed version strings alone are not a container reconstruction.
- The reported improvements are historical single-seed results. No new distributed training or simulator evaluation was executed. Original baseline-construction stages are outside this release.
