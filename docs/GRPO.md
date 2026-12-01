# Cosmos Edge Policy GRPO

First follow [Setup](SETUP.md) and [Downloads](ASSETS.md). The published reward export preserves all historical tensors and scoring semantics; its serialization metadata and file digest changed. The supplied recipes pin the export digest.



The trainable actor and rollout policy are **Cosmos Edge Policy** (`model_type: cosmos3`). The policy adapter is `rlinf/models/embodiment/cosmos3/cosmos3_policy.py`; it calls `dreamrl_cosmos3.policy.load_cosmos3_action_policy`. This release does not train π0 or π0.5. The retained RLinf source tree also contains upstream model adapters, including OpenPI; those files are not selected by these recipes. The entry checks the actor/rollout model types before launching.

Both tasks update **Cosmos Edge Policy** with GRPO in the same frozen **C-group post-12k world model**, starting from the same independent initial policy.

| Task | Initial simulator success | Historical best simulator success |
| --- | --- | --- |
| Task1 | 42% | **88% (44/50)** |
| Task2 | 74% | **100% (50/50)** |

These are historical single-seed simulator results. The best checkpoint is selected from each run's evaluations on the same 50 reset states; the score is not an independent held-out confirmation, a new evaluation, or a suite-wide score. All per-episode outcomes and recorded weight identities were rechecked. Technical task identities, training counters and checkpoint selection evidence are in [GRPO scope](../docs/GRPO_SCOPE.md) and [the audited result data](../docs/grpo-results.json).

The Task1 / Task2 policy downloads contain the tensors from the corresponding historical best checkpoint. Each example recipe stops at that checkpoint boundary through `runner.task2_paired.segment_end`; the original schedule maxima and their consistency guards remain intact.

For each initial state, sample a **group of eight** policy trajectories. Each imagined episode has 15 chunks, i.e. 240 successor frames. Executed LIBERO 7-D actions are converted to raw rotation-6D 10-D controls for the frozen FD model. Preserve the original diffusion action chain for log-probability replay; it is not the same representation as the executed controls.

Policy training uses four-step flow-SDE, noise level 0.5, and three stochastic denoising transitions. Selected denoising steps are globally stratified in order `[2,1,0]`, with actor LR scales `[1,1,0.5]`. The world model uses deterministic four-step Euler flow with grid `[1,0.75,0.5,0.25,0]`, guidance 1 and seed 42. Policy evaluation uses deterministic flow with seed 42. These three sampling roles are distinct.

The frozen front/wrist reward model scores 45 eight-frame windows ending at frames 64 through 240 with stride 4. Its lifetime top-two mean is thresholded at `0.869612455368042`; the terminal success reward is 5, otherwise 0. Its checkpoint SHA-256 is `ef27c8e70279ef57c63f387dfa358488a19ba9359fbc6c364d45cebcd73650d1`. A different reward checkpoint or threshold defines a different experiment.

For reward $R_i$ in a complete eight-trajectory group:

$$A_i=\frac{R_i-\bar R}{s_R+10^{-6}}.$$

The code uses the sample standard deviation (correction 1), returns zero advantage for constant-reward groups, and rejects partially masked groups. The actor optimizes the clipped policy-ratio objective with clip 0.2 and KL coefficient 0. The exact selected-denoise log-ratio and reductions live in the supplied actor/loss implementation. Actor AdamW LR is 1e-5, weight decay 0.01, gradient clipping 1.0, and betas `(0.9,0.95)`.

The queue retains 512 trajectories for each update cycle; the actor global batch contains 2,560 action chunks. Do not interpret the action-chunk batch size as 2,560 complete trajectories.

### Bind and launch a task

`configs/grpo-task1.json` and `grpo-task2.json` preserve the scientific settings with explicit `${...}` resource tokens. Matching `*-bindings.json` files list the required roles. Current model metadata, source digests, output locations and parity receipts must be supplied for the new deployment; historical checksum/step0 evidence is not valid for an exported model or modified source tree.

Download the required packages and bind the reward, reset and language assets using [Downloads](ASSETS.md). First bind the downloaded `policy-init` package to the chosen task recipe. Create a private JSON configuration containing `recipe` (the task template path), `policy_init` (downloaded package root), and `output` (a new private template path), then run:

```bash
chmod 600 private/policy.json
python -m tools.bind_policy_init --config private/policy.json
```

The tool checks all model file sizes and SHA-256 values, binds actor and rollout to the same local directory, and supplies the current manifest/metadata fingerprints and tensor count. It preserves fresh-state guards and needs no historical training counter. Pass the resulting template through `tools.bind_assets` as described in [Downloads](ASSETS.md). Use that output for rendering; remove bindings already supplied by the two binding tools, and bind all remaining tokens from the matching bindings list. Merge the generated `EDGE_RELEASE_RM_URI` into the worker environment.

Create `private/01.json` containing `template`, a **flat typed** `bindings` mapping, and `output`. Render a new private resolved configuration:

```bash
python -m tools.render --config private/01.json
# Fill paths/environment in the task-specific worker example and save privately:
python -m tools.run_grpo --config private/02.json --check
python -m tools.run_grpo --config private/02.json
```

The worker entry uses an existing Ray deployment and does not allocate a GPU cluster. Source roots, dependency overlays, model identities, object storage and environment variables must be bound before launch. The inherited runtime includes source/weight sealing, fresh-state checks, step0 parity, log-probability replay, all-rank optimizer receipts and asynchronous artifact publication; those checks remain active. The templates are **not a tested turnkey replacement for the original cluster orchestration**. Do not disable the guards to make an incomplete deployment appear runnable.

