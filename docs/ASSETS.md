# Datasets and training assets

These packages supply the fixed inputs for ACWM world-model post-training and Cosmos Edge Policy GRPO. Model checkpoints are listed separately in [Models](MODELS.md).

## Downloads

| Asset | Hugging Face repository | Contents |
| --- | --- | --- |
| Paired rollouts | [Cosmos-Edge-Paired-Rollouts](https://huggingface.co/datasets/Emily-Hui-123/Cosmos-Edge-Paired-Rollouts) | 2,000 training + 500 heldout episodes, paired videos/actions and explicit split |
| Frozen reward | [Cosmos-Edge-Reward](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Reward) | Shared front/wrist VideoMAE checkpoint and tensor hashes |
| Task1 resets | [Cosmos-Edge-Reset-Task1](https://huggingface.co/datasets/Emily-Hui-123/Cosmos-Edge-Reset-Task1) | 50 front/wrist observations, sealed pool manifest, BDDL and simulator resets |
| Task2 resets | [Cosmos-Edge-Reset-Task2](https://huggingface.co/datasets/Emily-Hui-123/Cosmos-Edge-Reset-Task2) | 50 front/wrist observations, sealed pool manifest, BDDL and simulator resets |
| Language cache | [Cosmos-Edge-Language-Cache](https://huggingface.co/datasets/Emily-Hui-123/Cosmos-Edge-Language-Cache) | Original 11-entry cache and tensor file |

Run from the code repository root:

```bash
python -m pip install -r requirements-tools.txt
python -m tools.download_assets --asset all --destination assets
```

To download only GRPO inputs, run the same command separately with `--asset reward`, `--asset language`, `--asset reset-task1` and `--asset reset-task2`. To download only ACWM training data, use `--asset rollouts`.

Each package is stored under `assets/<asset-name>/`. Download size is approximately 6.5 GB for all assets; allow at least 13 GB for downloads plus extracted rollouts, excluding model checkpoints, upstream dependencies and training outputs. On a shared filesystem, budget for other jobs and temporary files too.

The downloader uses the immutable revisions in [assets.json](../assets.json), verifies each pinned package manifest and file SHA-256, and extracts the rollout archives. It accepts only indexed regular files and checks every extracted member against `content_manifest.json`.

Recheck a completed download without network access:

```bash
python -m tools.download_assets --asset all --destination assets --verify-only
```

For a manual download, use the revision in `assets.json` and run `sha256sum -c SHA256SUMS` inside each package. The rollout package contains `metadata.tar` and three `episodes-*.tar` archives; all must be extracted into the same rollout root. Prefer the supplied downloader, which also checks extracted content.

## ACWM data paths

After extraction:

```text
assets/rollouts/
├── meta/
│   ├── tasks.jsonl
│   ├── replica_split.json
│   └── info.json
├── paired_capture/episode_*.npz
└── videos/chunk-*/
    ├── observation.images.image/episode_*.mp4
    └── observation.images.wrist_image/episode_*.mp4
```

Set `rollout_root` in the private post-training configuration to the absolute path of `assets/rollouts`. The release includes every field and file consumed by the FD reader. The original video bytes and numerical arrays are preserved. Unused policy provenance fields were removed; LeRobot parquet/statistics, which this reader does not consume, are omitted.

Use the explicit replica split: 200 training and 50 heldout episodes per task. Do not infer the split from contiguous episode ranges. See [Data contract](DATA.md) and [ACWM training](POST_TRAINING.md).

## Bind GRPO inputs

First use `tools.bind_policy_init` as described in [GRPO](GRPO.md). Then create a private JSON file, for example `private/assets.json`:

```json
{
  "recipe": "/absolute/path/private/policy-bound-task1.json",
  "assets_root": "/absolute/path/assets",
  "output": "/absolute/path/private/assets-bound-task1.json",
  "environment_output": "/absolute/path/private/assets-env-task1.json"
}
```

```bash
chmod 600 private/assets.json
python -m tools.bind_assets --config private/assets.json
```

The tool verifies the pinned packages, checks the task identity and reward digest, then binds:

- `env.train.reward_model.model_path` and `checkpoint_uri` to the local reward file;
- reset-pool path, manifest hash and completion hash;
- actor and rollout language-cache path and hash;
- the runner's matching reward URI.

Merge the generated `EDGE_RELEASE_RM_URI` into the task worker's `environment` mapping. Render remaining deployment tokens using the bound recipe, then follow the [launch instructions](GRPO.md). Use the Task2 recipe and separate output files for Task2. Existing configuration outputs are not overwritten.

| Resource | Local path |
| --- | --- |
| Reward checkpoint | `assets/reward/checkpoint.pt` |
| Task1 pool | `assets/reset-task1/` |
| Task2 pool | `assets/reset-task2/` |
| Language manifest | `assets/language/cache.manifest.json` |

The recipes retain historical cache indices: Task1 uses 5 and Task2 uses 2. These indices must not be inferred from the LIBERO task ID. The original cache labels are retained for inspection; changing cache selection defines a changed experiment.

Each reset package also includes `simulator/bddl_files/libero_spatial/` and `simulator/init_files/libero_spatial/`. The NPZ files supply initial images for imagined rollouts; `.pruned_init` files supply simulator reset states. See [Evaluation](EVALUATION.md).

## Export identities

The reward export preserves all 188 tensors and the inference contract. Private storage metadata was removed, changing the serialized file digest. The public recipes and runtime guards pin this exported digest. The external lifetime-top-two threshold remains **0.869612455368042**, with terminal reward **5 or 0**; the checkpoint's embedded candidate threshold is not the GRPO decision threshold.

Language tensor bytes and reset NPZ bytes are unchanged. Their metadata manifests/completion receipts have new public hashes after private-path removal. Always use the hashes from the downloaded package, through the binding tool; historical metadata hashes are not valid for these exported packages.

## Additional runtime dependencies

These asset packages do not install the GPU environment. The matching Cosmos Edge processor, Wan2.2 VAE, V-JEPA 2 weights/source for ACWM, and LIBERO simulator/runtime dependencies still need to be installed as described in [Setup](SETUP.md). GRPO also requires the configured Ray deployment, source/weight seals, parity receipts and artifact storage.

Asset availability and hash checks do not establish a fresh GPU training reproduction. See [Validation](../VALIDATION.md) for the checks actually executed.
