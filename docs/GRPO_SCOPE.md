# Cosmos Edge Policy GRPO: C-model reference endpoints

The selected experiment uses `libero_spatial`, Cosmos Edge Policy as the trainable actor and rollout model, and the same frozen **C-group post-12k** dynamics model for both tasks. `12k` counts the world-model post-training stage. The world-model baseline, post-trained world model and independent initial action policy have different roles.

## Selected code path

- Actor and rollout both use `model_type: cosmos3`.
- The registry in `rlinf/models/__init__.py` selects `rlinf.models.embodiment.cosmos3.get_model`.
- `cosmos3_policy.py` calls `dreamrl_cosmos3.policy.load_cosmos3_action_policy`.
- `dreamrl_cosmos3/flow_sde.py` supplies stochastic policy sampling and log-probability replay. `rlinf/algorithms/advantages.py` and the actor/loss implementation supply GRPO advantages and clipped policy updates.
- The imagined environment calls the frozen post-12k FD model; the `libero` environment evaluates updated policies in the simulator.

The retained RLinf tree also has upstream OpenPI and other model adapters. They are not selected here. `tools.run_grpo` checks actor/rollout model types and requires LIBERO-Spatial evaluation.

## Historical simulator results

| Task | Initial success | Historical best success |
| --- | --- | --- |
| Task1 | 21/50 (42%) | 44/50 (88%) |
| Task2 | 37/50 (74%) | 50/50 (100%) |

All per-episode outcomes were rechecked across 101 complete Task1 evaluations and 22 Task2 evaluations. Each contains exactly its requested task and reset IDs 0–49 and identifies the same frozen post-12k artifact. The initial evaluation-weight digest is identical across tasks. Audited curves, best-checkpoint outcomes and recorded original evaluation-weight digests are in `grpo-results.json`.

The best values are descriptive maxima over repeatedly evaluated reset states. They are not a preregistered endpoint claim, a new evaluation or independent held-out confirmation. The released trained-policy packages preserve the best checkpoints' tensor contents while removing serialization metadata; their new file digests therefore differ from the historical evaluation-file digests.

## Reproduction counters and checkpoint boundary

The best policy checkpoints correspond to Task1 round 72 and Task2 round 16. These counters remain here as technical checkpoint-selection details; the result report does not include a round column. The earlier approximate round-70 / round-20 reference points were replaced by these verified best checkpoints.

A round collects/retains imagined trajectories and performs three denoising-step optimizer subupdates. The selected boundaries correspond to 216 / 48 subupdates. Simulator episodes and diffusion transitions are different counters. `12k` refers to the earlier world-model post-training stage.

The templates retain original schedule maxima and matching guards (100 / 200 rounds), with `runner.task2_paired.segment_end` set to 72 / 16. `RetainedRunner._maybe_eval_and_checkpoint` finishes the selected checkpoint, then requests early stop. The completion path verifies a full-state round trip and records a resumable segment. Do not select an endpoint by changing only `runner.max_steps`.

## Matched runtime and resource layout

Task1 uses its task-specific runtime and one node with eight GPUs. Task2 now uses the runtime snapshot from the actual C-model run, including its counter-resume, FSDP process-group, multi-node actor-geometry and shared restore-staging fixes. Its frozen Cosmos backend matches the earlier Task2 backend, while its RLinf runtime differs from the superseded single-node template.

The Task2 configuration retains four nodes / sixteen GPUs: actor and rollout occupy global devices 0–7, imagined-environment workers occupy 8–15, and the fresh-state gate expects actor node counts `[4,4,0,0]`. Both tasks retain global batch and algorithm settings. The Task2 reference uses synchronous full-state checkpoints and asynchronous simulator evaluation of immutable snapshots. Fresh replay clears historical resume admissions and binds current source/weight receipts; historical admissions are never reused for the exported model package.

These source/configuration checks and CPU tests do not establish a new distributed GPU reproduction. Fixed data, reward assets, reset pools and language caches are published with pinned downloads in [Datasets & Assets](ASSETS.md). Runtime dependencies and current deployment seals remain required.
