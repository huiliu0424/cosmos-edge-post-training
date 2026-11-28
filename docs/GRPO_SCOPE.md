# Cosmos Edge Policy GRPO: C-model reference endpoints

The selected experiment uses `libero_spatial`, Cosmos Edge Policy as the trainable actor and rollout model, and the same frozen **C-group post-12k** dynamics model for both tasks. `12k` counts the world-model post-training stage. The world-model baseline, post-trained world model and independent initial action policy have different roles.

## Selected code path

- Actor and rollout both use `model_type: cosmos3`.
- The registry in `rlinf/models/__init__.py` selects `rlinf.models.embodiment.cosmos3.get_model`.
- `cosmos3_policy.py` calls `dreamrl_cosmos3.policy.load_cosmos3_action_policy`.
- `dreamrl_cosmos3/flow_sde.py` supplies stochastic policy sampling and log-probability replay. `rlinf/algorithms/advantages.py` and the actor/loss implementation supply GRPO advantages and clipped policy updates.
- The imagined environment calls the frozen post-12k FD model; the `libero` environment evaluates updated policies in the simulator.

The retained RLinf tree also has upstream OpenPI and other model adapters. They are not selected here. `tools.run_grpo` checks actor/rollout model types and requires LIBERO-Spatial evaluation.

## Selected rounds and historical evidence

| Task | Selected policy round | Optimizer subupdates | Initial simulator success | Selected simulator success |
| --- | --- | --- | --- | --- |
| Task1 | 70 | 210 | 21/50 (42%) | 40/50 (80%) |
| Task2 | 20 | 60 | 37/50 (74%) | 49/50 (98%) |

The four canonical result files are marked complete. Their individual episode outcomes sum to these counts; each contains exactly the requested task and reset IDs 0 through 49. Frozen-model receipts identify the same post-12k artifact for both tasks and both endpoints. The initial evaluation-weight digest is also identical across tasks. Recorded updated-policy weight digests and per-episode outcomes are in [grpo-results.json](grpo-results.json).

These are user-selected historical reference checkpoints, not newly run results or a claim of preregistered selection. The underlying campaigns can continue beyond these selected rounds. A checkpoint's presence and recorded weight digest do not mean its trained policy weights were re-downloaded or published with this code release. The three intended model downloads remain baseline world model, post-12k world model and policy-init.

## Historical best versus selected checkpoint

Task1's historical maximum is **44/50 = 88% at round 72** (216 optimizer subupdates). Task2's is **50/50 = 100% at round 16** (48 optimizer subupdates). All per-episode outcomes were rechecked for 101 complete Task1 evaluations and 22 complete Task2 evaluations. Each evaluation contains the exact 50 task/reset identities and the same frozen C-group post-12k world-model identity.

These maxima describe the best checkpoint on the same repeatedly evaluated 50 reset states; they are not independently confirmed held-out estimates. They differ from the round-70 / round-20 reference checkpoints above. `grpo-results.json` contains the audited curves, best-checkpoint outcomes and recorded evaluation-weight digests. Current replay segment boundaries remain 70 / 20. Reaching the Task1 historical-best checkpoint would require continuing to round 72; Task2's round-16 checkpoint is saved within the existing segment.

## Stop at the selected boundary without changing the schedule contract

A round collects/retains imagined trajectories and performs three denoising-step optimizer subupdates. Simulator episodes, diffusion sampling transitions and optimizer subupdates are different counters.

The retained templates keep their original schedule maxima and matching guards (100 rounds for Task1; 200 for Task2). Their replay segment boundaries are now 70 and 20. `RetainedRunner._maybe_eval_and_checkpoint` finishes the boundary checkpoint, then requests early stop at `runner.task2_paired.segment_end`. Its completion path checks a full-state round trip and records a resumable segment; it does not claim the original full budget completed. Do not change only `runner.max_steps` to select a checkpoint.

## Matched runtime and resource layout

Task1 uses its task-specific runtime and one node with eight GPUs. Task2 now uses the runtime snapshot from the actual C-model run, including its counter-resume, FSDP process-group, multi-node actor-geometry and shared restore-staging fixes. Its frozen Cosmos backend matches the earlier Task2 backend, while its RLinf runtime differs from the superseded single-node template.

The Task2 configuration retains four nodes / sixteen GPUs: actor and rollout occupy global devices 0–7, imagined-environment workers occupy 8–15, and the fresh-state gate expects actor node counts `[4,4,0,0]`. Both tasks retain global batch and algorithm settings. The Task2 reference uses synchronous full-state checkpoints and asynchronous simulator evaluation of immutable snapshots. Fresh replay clears historical resume admissions and binds current source/weight receipts; historical admissions are never reused for the exported model package.

These source/configuration checks and CPU tests do not establish a new distributed GPU reproduction. Fixed data, reward assets, reset pools, runtime dependencies and current deployment seals are still required as documented in the main README.
