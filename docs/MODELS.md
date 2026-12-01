# Models


| Artifact | Download destination | Use |
| --- | --- | --- |
| Baseline | [Cosmos-Edge-Baseline](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Baseline) | Initialize fresh FD post-training, or run the world-model control |
| Initial policy | [Cosmos-Edge-Policy-Init](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Policy-Init) | Independent GRPO action-policy initializer |
| Post-trained model | [Cosmos-Edge-Post-12k](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Post-12k) | Frozen world model for policy GRPO |
| Task1 policy | [Cosmos-Edge-Policy-Task1](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Policy-Task1) | Best historical Task1 GRPO policy |
| Task2 policy | [Cosmos-Edge-Policy-Task2](https://huggingface.co/Emily-Hui-123/Cosmos-Edge-Policy-Task2) | Best historical Task2 GRPO policy |

The baseline, post-12k and policy-init packages contain **model-only PyTorch Distributed Checkpoints**: `model/.metadata` plus eight `.distcp` shards, regular and EMA tensors, `manifest.json` and `SHA256SUMS`. The protocol uses **regular weights**. These are not Transformers `from_pretrained` models. Optimizer, scheduler, trainer, RNG and original storage-path metadata are excluded. They initialize fresh experiments rather than resuming an earlier optimizer.

The two trained policy packages use a tensor-only PyTorch state dictionary, `policy.pt`, with the matching RLinf Cosmos3 wrapper key names. Build the policy with the matching task runtime and `policy-init` assets, then load this state with `weights_only=True` and `load_state_dict(..., strict=True)`. Their model cards include the loading example. They are inference checkpoints and exclude optimizer/resume state.

After a model is published, use its immutable revision in `artifacts.json`, download the whole repository, and run `sha256sum -c SHA256SUMS` in the download directory. Point the post-training entry at the enclosing directory; inference adapters consume its `model/` child.

