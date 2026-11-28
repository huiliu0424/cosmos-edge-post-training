# Cosmos Edge Post-training and GRPO

Code for **baseline world model → forward-dynamics post-training → policy GRPO in the post-trained world model**, with separate LIBERO-Spatial Task1 and Task2 recipes.

This release starts from an existing baseline checkpoint. Its construction is outside the scope of this repository. The released post-trained checkpoint corresponds to **12,000 FD post-training updates**, counted from a fresh post-training optimizer.

> **Release status:** code and model-only checkpoint packages are prepared. Hugging Face upload is pending renewed authentication. Links below are reserved publication destinations, not verified downloads. See [artifacts.json](artifacts.json) and [VALIDATION.md](VALIDATION.md). The frozen reward checkpoint and fixed rollout data remain separate dependencies; the three model downloads alone do not reproduce the full pipeline.

## Checkpoints

| Artifact | Download destination | Use |
| --- | --- | --- |
| Baseline | [Cosmos-Edge-Baseline](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Baseline) — upload pending | Initialize fresh FD post-training, or run the world-model control |
| Initial policy | [Cosmos-Edge-Policy-Init](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Policy-Init) — upload pending | Independent GRPO action-policy initializer |
| Post-trained model | [Cosmos-Edge-Post-12k](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Post-12k) — upload pending | Frozen world model for policy GRPO |

All three packages contain **model-only PyTorch Distributed Checkpoints**: `model/.metadata` plus eight `.distcp` shards, regular and EMA tensors, `manifest.json` and `SHA256SUMS`. The protocol uses **regular weights**. These are not Transformers `from_pretrained` models. Optimizer, scheduler, trainer, RNG and original storage-path metadata are excluded. They initialize fresh experiments rather than resuming an earlier optimizer.

After a model is published, use its immutable revision in `artifacts.json`, download the whole repository, and run `sha256sum -c SHA256SUMS` in the download directory. Point the post-training entry at the enclosing directory; inference adapters consume its `model/` child.

## Pipeline and model roles

```text
baseline world model + fixed paired rollouts
    → FD-only post-training (flow matching + conditional feature Wasserstein)
    → post-12k world model, frozen during GRPO

independent initial policy + reset-state pool
    → groups of imagined trajectories in post-12k
    → independent frozen reward model
    → group advantages + clipped diffusion-policy update
    → trained policy
    → LIBERO simulator evaluation
```

The **world model, initial policy and reward model are three different roles**. Do not substitute the world-model checkpoint for the initial policy and call it the same experiment. FD post-training uses no policy batches or policy loss; shared network parameters can still change through FD gradients. “No policy updates” is not a guarantee that every possible policy output is invariant.

## Code map

| Component | Implementation |
| --- | --- |
| Native FD training entry | [`post_training/train.py`](post_training/train.py), [`runtime.py`](post_training/runtime.py) |
| Four-chunk online generation and boundary handling | [`engine.py`](post_training/engine.py), [`data.py`](post_training/data.py) |
| Frozen video features and exact input VJPs | [`video_features.py`](post_training/video_features.py) |
| Conditional critic and feature objective | [`conditional_critic.py`](post_training/conditional_critic.py), [`feature_engine.py`](post_training/feature_engine.py) |
| Adversarial gradient cap | [`gradient_balance.py`](post_training/gradient_balance.py) |
| Task1 actor / rollout / runner / simulator environment | [`grpo/task1/rlinf/`](grpo/task1/rlinf/) |
| Task2 actor / rollout / runner / simulator environment | [`grpo/task2/rlinf/`](grpo/task2/rlinf/) |
| GRPO advantages and clipped losses | `grpo/task*/rlinf/algorithms/{advantages,losses}.py` |
| Flow-SDE sampling and log-probability replay | [`dreamrl_cosmos3/flow_sde.py`](dreamrl_cosmos3/flow_sde.py), [`policy.py`](dreamrl_cosmos3/policy.py) |
| Task-specific frozen FD services | `grpo/task*/backend/dreamrl_cosmos3/edge_imagined_task2/` |
| Scientific configurations | [`configs/`](configs/) |

The task-specific runtime trees retain the actual task-dependent code. The module name `edge_imagined_task2` is a shared historical API name; **use the task table and configuration, not the module name, to select a task**. Prior baseline-training stages are not included.

## 1. Environment and resources

Use Linux with the matching GPU runtime. [environment.json](environment.json) records observed versions, including PyTorch 2.10/CUDA 13, Transformers 4.57.6 and Ray 2.47.0. The NATTEN/FlashAttention build must match PyTorch and CUDA. This is not a fully reconstructed container lock; replacing missing historical wheels with arbitrary versions does not establish numerical parity.

The matched Cosmos Frameworks are in `vendor/framework` and `vendor/fd-framework`; RLinf requirements and `pyproject.toml` are under each task runtime. The actor and frozen-FD processes use different framework roots. Never add both framework packages to one process search path. Install lightweight review tools with `python -m pip install -r requirements-tools.txt`.

Prepare:

- A complete baseline download, a separate initial policy, and a frozen reward checkpoint.
- The matching Cosmos Edge processor and Wan2.2 VAE. The VAE SHA-256 is `20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36`.
- For post-training: the fixed paired rollout corpus, and [V-JEPA 2 ViT-L](https://dl.fbaipublicfiles.com/vjepa2/vitl.pt) with its matching encoder source. Encoder identities are in the example configuration.
- For GRPO: a sealed 50-state front/wrist initial-observation pool per task, language cache, and a matching LIBERO/BDDL/MuJoCo installation for simulator evaluation.

Exact post-training replay requires the original fixed rollout data. Providing another corpus with the same schema reproduces the method on that corpus, not the original checkpoint. See [docs/DATA.md](docs/DATA.md).

## 2. Baseline → FD post-training

The recipe uses 8 GPU ranks, one four-chunk window per rank, 16 actions per chunk, and 17 frames per generated block including the initial condition. Each update covers 32 generated chunks globally. The next block receives the previous decoded boundary with its gradient detached; the final denoising step of **each** block retains the generator gradient.

The student objective combines flow matching with conditional Wasserstein matching in frozen V-JEPA features:

$$L_{student}=L_{FM}+\lambda L_{W},\qquad L_{W}=-\mathbb{E}[D(\phi(\hat v),c)].$$

Here $\hat v$ is the generated four-chunk video, $\phi$ is the frozen encoder, and $c$ contains the initial observation, task and ordered actions. The critic learns real-versus-generated feature differences with a gradient penalty. The VAE and video encoder remain frozen while their input gradients propagate to generated frames.

The actual implementation separately accumulates FM gradients and controls the adversarial contribution: target gradient ratio 0.1, maximum ratio 0.2, 200-update ramp, and a per-update cap. The critic has 400 warmup steps and two updates per student update. Full settings are in [post-training.json](configs/post-training.json). Student LR is 2e-6. The native scheduler is preserved separately in [native-post-training.json](configs/native-post-training.json); checkpoint selection at 12k does not redefine its schedule.

Create a private path configuration:

```bash
mkdir -m 700 -p private
cp configs/post-training-paths.example.json private/00.json
chmod 600 private/00.json
# Edit resource paths and set a fresh dreamrl-1n8g-<UTC timestamp> run ID.
python -m post_training.train --config private/00.json --check
PYTHONHASHSEED=42 torchrun --nproc_per_node=8 -m post_training.train --config private/00.json
```

The actual worker reads the configuration file. Detailed paths and overrides are not expanded into child command lines. The file check validates paths and free space; it does not test GPU execution. The example reserves substantial checkpoint capacity in addition to a safety margin; account for all concurrent jobs on the actual output mount before running.

The portable entry implements a **fresh model-only start**. It writes native training state and critic state, but full-state recovery of this new entry has not been GPU-validated; it deliberately rejects a nonzero fresh start. The released model-only download is not a resumable full training checkpoint.

## 3. Cosmos Edge Policy GRPO on LIBERO-Spatial

The trainable actor and rollout policy are **Cosmos Edge Policy** (`model_type: cosmos3`). The policy adapter is `rlinf/models/embodiment/cosmos3/cosmos3_policy.py`; it calls `dreamrl_cosmos3.policy.load_cosmos3_action_policy`. This release does not train π0 or π0.5. The retained RLinf source tree also contains upstream model adapters, including OpenPI; those files are not selected by these recipes. The entry checks the actor/rollout model types before launching.

The selected reference checkpoints are **Task1 round 70 and Task2 round 20**, both trained in the same frozen **C-group post-12k world model**. The initial action-policy weights are also the same for both tasks. These are policy-GRPO rounds; `12k` counts the earlier world-model post-training stage.

| Recipe | LIBERO-Spatial task ID | Instruction | Language-cache ID | Selected GRPO round | Initial → selected simulator success | Historical best |
| --- | --- | --- | --- | --- | --- | --- |
| [Task1](configs/grpo-task1.json) | 1 | Pick up the black bowl next to the ramekin and place it on the plate | 5 | 70 | 21/50 (42%) → 40/50 (80%) | **44/50 (88%) at round 72** |
| [Task2](configs/grpo-task2.json) | 2 | Pick up the black bowl from table center and place it on the plate | 2 | 20 | 37/50 (74%) → 49/50 (98%) | **50/50 (100%) at round 16** |

These are **historical single-seed simulator results**, rechecked against all 50 per-episode outcomes at each selected checkpoint and its initial policy. They are not new evaluations, suite-wide scores, or a claim that the full historical campaigns ended at these rounds. [The result summary](docs/grpo-results.json) records outcomes and evaluation-weight identities; the trained GRPO output weights are not included among the three model packages above.

The historical best is a descriptive maximum over each run’s available evaluations on the same 50 reset states (101 Task1 checkpoints and 22 Task2 checkpoints, including round 0). It is not an independent held-out confirmation. The round-70 / round-20 values and historical maxima refer to different checkpoints. The result summary includes the complete audited curves and best-checkpoint outcomes.

The example recipes set `runner.task2_paired.segment_end` to **70 / 20**, so the retained runner stops at the selected checkpoint boundary. Historical schedule maxima and their consistency guards remain intact; reducing only `runner.max_steps` would change that contract. Each round contains three denoising-step optimizer subupdates: 210 for Task1 and 60 for Task2. See [scope, counters and source alignment](docs/GRPO_SCOPE.md).

For each initial state, sample a **group of eight** policy trajectories. Each imagined episode has 15 chunks, i.e. 240 successor frames. Executed LIBERO 7-D actions are converted to raw rotation-6D 10-D controls for the frozen FD model. Preserve the original diffusion action chain for log-probability replay; it is not the same representation as the executed controls.

Policy training uses four-step flow-SDE, noise level 0.5, and three stochastic denoising transitions. Selected denoising steps are globally stratified in order `[2,1,0]`, with actor LR scales `[1,1,0.5]`. The world model uses deterministic four-step Euler flow with grid `[1,0.75,0.5,0.25,0]`, guidance 1 and seed 42. Policy evaluation uses deterministic flow with seed 42. These three sampling roles are distinct.

The frozen front/wrist reward model scores 45 eight-frame windows ending at frames 64 through 240 with stride 4. Its lifetime top-two mean is thresholded at `0.869612455368042`; the terminal success reward is 5, otherwise 0. Its checkpoint SHA-256 is `87e63ed6c5dc46c3a06f1738435ff3d64a02531193dad2d37d34bb5d9f24b439`. A different reward checkpoint or threshold defines a different experiment.

For reward $R_i$ in a complete eight-trajectory group:

$$A_i=\frac{R_i-\bar R}{s_R+10^{-6}}.$$

The code uses the sample standard deviation (correction 1), returns zero advantage for constant-reward groups, and rejects partially masked groups. The actor optimizes the clipped policy-ratio objective with clip 0.2 and KL coefficient 0. The exact selected-denoise log-ratio and reductions live in the supplied actor/loss implementation. Actor AdamW LR is 1e-5, weight decay 0.01, gradient clipping 1.0, and betas `(0.9,0.95)`.

The queue retains 512 trajectories for each update cycle; the actor global batch contains 2,560 action chunks. Do not interpret the action-chunk batch size as 2,560 complete trajectories.

### Bind and launch a task

`configs/grpo-task1.json` and `grpo-task2.json` preserve the scientific settings with explicit `${...}` resource tokens. Matching `*-bindings.json` files list the required roles. Current model metadata, source digests, output locations and parity receipts must be supplied for the new deployment; historical checksum/step0 evidence is not valid for an exported model or modified source tree.

First bind the downloaded `policy-init` package to the chosen task recipe. Create a private JSON configuration containing `recipe` (the task template path), `policy_init` (downloaded package root), and `output` (a new private template path), then run:

```bash
chmod 600 private/policy.json
python -m tools.bind_policy_init --config private/policy.json
```

The tool checks all model file sizes and SHA-256 values, binds actor and rollout to the same local directory, and supplies the current manifest/metadata fingerprints and tensor count. It preserves fresh-state guards and needs no historical training counter. Use the resulting template for the next rendering step; remove bindings already supplied by this tool, and bind all remaining tokens from the matching bindings list.

Create `private/01.json` containing `template`, a **flat typed** `bindings` mapping, and `output`. Render a new private resolved configuration:

```bash
python -m tools.render --config private/01.json
# Fill paths/environment in the task-specific worker example and save privately:
python -m tools.run_grpo --config private/02.json --check
python -m tools.run_grpo --config private/02.json
```

The worker entry uses an existing Ray deployment and does not allocate a GPU cluster. Source roots, dependency overlays, model identities, object storage and environment variables must be bound before launch. The inherited runtime includes source/weight sealing, fresh-state checks, step0 parity, log-probability replay, all-rank optimizer receipts and asynchronous artifact publication; those checks remain active. The templates are **not a tested turnkey replacement for the original cluster orchestration**. Do not disable the guards to make an incomplete deployment appear runnable.

## 4. Evaluate the trained policy

Evaluate in the LIBERO simulator, independently of imagined rewards. For each requested policy checkpoint use the matching task, canonical 50 initial states, deterministic four-step policy flow, seed 42 and the same 240-step horizon. Keep prompt formatting, `quantile_rot` policy normalization, gripper binarization and the camera ordering consistent with the recipe. Report simulator success as successes / 50; world-model predicted success is a separate metric.

The real environment and canonical episode writers are in each task's `rlinf/envs/libero/` and `rlinf/workers/env/` code. A stored evaluation weight file is not a full GRPO resume checkpoint. Reusing a result requires matching task, checkpoint digest, episode set, protocol and completion evidence.

## Validation and licensing

See [VALIDATION.md](VALIDATION.md) for tests actually executed and remaining deployment work. CPU tests and source compilation do not demonstrate distributed backward or a new simulator success-rate result. No new training is launched by this release preparation.

Cosmos components retain OpenMDW-1.1 notices. RLinf retains Apache-2.0 notices. Model, processor, video encoder, simulator, reward and data assets retain their own licensing terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
