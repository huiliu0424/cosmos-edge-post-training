# Setup

Run commands from the repository root.


Use Linux with the matching GPU runtime. [environment.json](../environment.json) records observed versions, including PyTorch 2.10/CUDA 13, Transformers 4.57.6 and Ray 2.47.0. The NATTEN/FlashAttention build must match PyTorch and CUDA. This is not a fully reconstructed container lock; replacing missing historical wheels with arbitrary versions does not establish numerical parity.

The matched Cosmos Frameworks are in `vendor/framework` and `vendor/fd-framework`; RLinf requirements and `pyproject.toml` are under each task runtime. The actor and frozen-FD processes use different framework roots. Never add both framework packages to one process search path. Install lightweight review tools with `python -m pip install -r requirements-tools.txt`.

Assets are listed in [Downloads](ASSETS.md). Prepare:

- A complete baseline download, a separate initial policy, and a frozen reward checkpoint.
- The matching Cosmos Edge processor and Wan2.2 VAE. The VAE SHA-256 is `20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36`.
- For post-training: the fixed paired rollout corpus, and [V-JEPA 2 ViT-L](https://dl.fbaipublicfiles.com/vjepa2/vitl.pt) with its matching encoder source. Encoder identities are in the example configuration.
- For GRPO: a sealed 50-state front/wrist initial-observation pool per task, language cache, and a matching LIBERO/BDDL/MuJoCo installation for simulator evaluation.

The fixed paired rollout corpus is now downloadable from the pinned release. See [docs/DATA.md](../docs/DATA.md).

