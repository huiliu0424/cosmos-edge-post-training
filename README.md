<div align="center">

# GroundedDream

### Aligning Physical Dynamics in World Models for Policy Optimization

[Paper](https://arxiv.org/abs/2611.36926) · [Models](docs/MODELS.md) · [Datasets](docs/ASSETS.md) · [Quick Start](#quick-start)

</div>

## Overview

**GroundedDream** is a post-training framework for video world models built around **Physical Dynamics Alignment (PDA)**. It aligns action-conditioned predictions with reference trajectories in a predictive latent space, so the world model can support policy evaluation and optimization in imagination.

See our [paper](https://arxiv.org/abs/2611.36926) for the method and experiments.

## Method

- **Predictive latent alignment.** A conditional critic compares generated and reference trajectories in frozen V-JEPA 2 features, conditioned on the initial observation, instruction and actions.
- **Joint multi-chunk training.** The world model minimizes the critic-estimated Wasserstein distance across consecutive chunks, together with flow matching for visual fidelity.
- **Policy learning in imagination.** The aligned world model provides a frozen environment for closed-loop policy rollouts and trajectory-level reward feedback.

This repository provides the Cosmos Edge world-model post-training and LIBERO-Spatial policy GRPO implementation. Implementation details and configuration examples are in the guides below.

## Quick Start

1. [Environment setup](docs/SETUP.md)
2. [Model downloads and loading](docs/MODELS.md)
3. [Dataset and asset preparation](docs/ASSETS.md)
4. [World-model post-training](docs/POST_TRAINING.md)
5. [Cosmos Edge Policy GRPO](docs/GRPO.md)
6. [Policy evaluation](docs/EVALUATION.md)

```bash
git clone https://github.com/huiliu0424/cosmos-edge-post-training.git
cd cosmos-edge-post-training
python -m pip install -r requirements-tools.txt
python -m tools.download_assets --asset all --destination assets
python -m tools.download_models --variant baseline --destination checkpoints/baseline
python -m tools.download_models --variant post-12k --destination checkpoints/post-12k
python -m tools.download_models --variant policy-init --destination checkpoints/policy-init
```

The commands above download the inputs. Follow the setup and training guides to configure the GPU environment and launch training. Downloads use pinned revisions and SHA-256 verification; see [model versions](artifacts.json), [asset versions](assets.json) and [validation status](VALIDATION.md).

## Citation

If you find this work useful, please cite:

```bibtex
@article{liu2026groundeddream,
  title   = {GroundedDream: Aligning Physical Dynamics in World Models for Policy Optimization},
  author  = {Hui Liu and Fangqi Zhu and Junhao Li and Xiaoyi Pang and Huang Jiarui and Zhuo Han and Yue Lin and Ying Chen and Hongrui Yin and Xuanzhi Feng and Jie Zhang and Song Guo},
  journal = {arXiv preprint arXiv:2611.36926},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.36926}
}
```

## Acknowledgements

We thank the developers of Cosmos, RLinf, LIBERO, V-JEPA 2, Wan and VideoMAE for their open-source contributions.

## License

Cosmos components retain OpenMDW-1.1 notices, and RLinf retains Apache-2.0 notices. Model and dataset assets retain their applicable terms. See [third-party notices](THIRD_PARTY_NOTICES.md) and the individual asset cards.
