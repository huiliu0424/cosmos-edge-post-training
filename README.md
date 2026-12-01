<div align="center">

# Cosmos Edge: ACWM Post-training & Policy GRPO

**Post-train the world model. Improve the policy through imagined rollouts.**

[Models](docs/MODELS.md) · [Datasets & Assets](docs/ASSETS.md) · [Setup](docs/SETUP.md) · [Training](docs/POST_TRAINING.md) · [GRPO](docs/GRPO.md)

</div>

## Highlights

- **ACWM world-model post-training.** Start from the released baseline and train with flow matching and conditional Wasserstein matching in frozen video features. The released post-trained world model contains 12,000 post-training updates.
- **Cosmos Edge Policy GRPO.** Optimize the action policy through grouped imagined rollouts in the frozen post-12k world model, scored by an independent front/wrist reward model.
- **Released training inputs.** Download the fixed paired rollout corpus, frozen reward checkpoint, Task1 / Task2 reset pools and language cache, with pinned revisions and SHA-256 verification.

```mermaid
flowchart LR
    B[Baseline world model] --> A[ACWM post-training]
    D[Fixed paired rollouts] --> A
    A --> W[Frozen post-12k world model]
    P[Initial Cosmos Edge Policy] --> G[GRPO]
    W --> G
    R[Frozen reward model] --> G
    S[Reset pools and language cache] --> G
    G --> T[Task1 / Task2 policies]
    T --> E[LIBERO simulator evaluation]
```

## Results

Both tasks use the same **C-group post-12k world model** and the same independent initial Cosmos Edge Policy on **LIBERO-Spatial**.

| Task | Initial success | Historical best success | Policy |
| --- | --- | --- | --- |
| Task1 | 42% | **88% (44/50)** | [Download](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Policy-Task1) |
| Task2 | 74% | **100% (50/50)** | [Download](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Policy-Task2) |

These are historical single-seed maxima selected on the same 50 reset states, not independent heldout confirmations. See [evaluation protocol](docs/EVALUATION.md) and [audited results](docs/GRPO_SCOPE.md).

## Release

- **Models:** baseline, post-12k world model, independent policy-init, and the two task policies.
- **Training assets:** 2,000 training + 500 heldout paired episodes, the shared reward checkpoint, two 50-state reset pools, and the fixed language cache.
- **Code:** ACWM post-training, task-specific Cosmos Edge Policy GRPO, asset download/verification and configuration binding tools.

The baseline is an initialization checkpoint; its construction is outside this release. [Validation](VALIDATION.md) distinguishes published assets and CPU checks from GPU training validation.

## Quick Start

1. [Set up the environment](docs/SETUP.md).
2. [Download models](docs/MODELS.md) and [training assets](docs/ASSETS.md).
3. [Post-train the world model with ACWM](docs/POST_TRAINING.md).
4. [Run Cosmos Edge Policy GRPO for Task1 / Task2](docs/GRPO.md).
5. [Evaluate policies in LIBERO](docs/EVALUATION.md).

Download and verify the released inputs:

```bash
python -m pip install -r requirements-tools.txt
python -m tools.download_assets --asset all --destination assets
python -m tools.download_models --variant baseline --destination checkpoints/baseline
python -m tools.download_models --variant post-12k --destination checkpoints/post-12k
python -m tools.download_models --variant policy-init --destination checkpoints/policy-init
```

Model revisions are pinned in [artifacts.json](artifacts.json); asset revisions and manifest hashes are pinned in [assets.json](assets.json). The asset downloader also extracts and verifies the rollout corpus.

## Documentation

| Topic | Guide |
| --- | --- |
| Model formats and loading | [Models](docs/MODELS.md) |
| Asset downloads, verification and configuration | [Datasets & Assets](docs/ASSETS.md) |
| Paired-data schema and split | [Data contract](docs/DATA.md) |
| World-model objective and training | [ACWM post-training](docs/POST_TRAINING.md) |
| Policy sampling, rewards and GRPO | [GRPO](docs/GRPO.md) |
| Historical results and runtime scope | [Experiment details](docs/GRPO_SCOPE.md) |
| Executed checks and remaining validation | [Validation](VALIDATION.md) |

## Acknowledgements & License

This release builds on Cosmos, RLinf, LIBERO, V-JEPA 2, Wan and VideoMAE. The README organization follows the concise project overview and linked guides used by [DreamDojo](https://github.com/NVIDIA/DreamDojo).

Cosmos components retain OpenMDW-1.1 notices; RLinf retains Apache-2.0 notices. Model and dataset assets retain their applicable terms. See [third-party notices](THIRD_PARTY_NOTICES.md) and the individual asset cards.
