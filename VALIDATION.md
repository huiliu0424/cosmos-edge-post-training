# Validation

## Executed locally

- Conditional-critic, gradient-control, GRPO group/mask, data-alignment, heldout-split, typed-config, task-identity and policy-package identity/tamper and policy-type scope, selected-round stopping and historical-result consistency CPU tests: **21 passed**, using the local CPU helper runtime (PyTorch 2.6 CPU). This validates loss differentiation, detached conditions, gradients for every chunk, ordered-action conditioning, and the adversarial contribution cap; it is not a validation of the training CUDA ABI.
- Both world models were restored from their source manifests with all 18 model members checked against source SHA-256 values.
- The model-only exports preserve the tensor shard bytes. For each world model, all 8,784 tensor archive extents were checked and their serialization metadata inspected. Original DCP storage-path metadata was removed, and planner/storage extents were retained.
- The independent policy-init source is checked against pinned source manifest and multipart ETags; publication SHA-256 values are computed locally. No pre-existing source SHA-256 is claimed for this artifact. All 8,784 tensor archives were inspected, storage-path metadata removed, and the 549 regular / 549 EMA tensor keys checked with the DCP metadata reader.
- Historical maxima were checked against all 123 complete per-episode evaluation reports: Task1 round 72 = 44/50 (88%); Task2 round 16 = 50/50 (100%). These are descriptive maxima on repeatedly evaluated states, distinct from the earlier approximate reference checkpoints.
- The two trained policy packages were rebuilt as plain 549-tensor state dictionaries; source file SHA-256 values and every input/output tensor hash were verified. Serialization metadata, trainer, optimizer and RNG state were excluded.
- Python source compilation and final publication content checks are recorded separately in the private release audit.
- The Task2 runtime/configuration is aligned to the actual multi-node C-model run, including its counter/restore fixes; fresh replay clears historical resume admissions. Selected segment boundaries are 72 / 16, while original maximum-budget guards remain intact.

- The selected historical C-model endpoints have been identified: Task1 round 72 and Task2 round 16. Four complete canonical simulator reports were rechecked, including all per-episode outcomes, exact task/reset IDs, recorded weight identities and the frozen post-12k identity. These historical results are not new evaluations; see `docs/grpo-results.json`.

## Remaining conditions

- All five models were uploaded with commit title `upload ckpt` and an empty body. Remote file hashes and anonymous downloads were verified before publication links were promoted; immutable revisions are in `artifacts.json`.
- The reward checkpoint, fixed paired rollout corpus and reset pools remain separate dependencies. Their availability must be resolved before claiming complete external reproduction. The independent policy-init package is included in the publication.
- The fresh post-training trainer integration has not been executed on GPUs. Its distributed numerical parity and full-state restore path have not been demonstrated. The entry rejects a nonzero fresh start.
- The supplied GRPO scientific recipes and task-specific runtime still require current deployment bindings, dependency overlays, source/weight seals, new parity receipts, object storage and a Ray deployment. A path/configuration check does not validate these dependencies.
- The original NATTEN, LIBERO and LeRobot wheel availability/ABI must be verified in the chosen training and simulator images. Observed version strings alone are not a container reconstruction.
- The reported improvements are historical single-seed results. No new distributed training or simulator evaluation was executed. Original baseline-construction stages are outside this release.
