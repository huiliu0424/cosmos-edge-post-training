# Data and alignment contract

FD post-training uses fixed paired front/wrist rollout trajectories: 2,000 training episodes and 500 heldout episodes across ten LIBERO-Spatial tasks. No heldout frames are used for student, critic or feature calibration updates. The corpus is published separately from the model weights; download it using [Datasets & Assets](ASSETS.md).

The corpus has:

- `meta/tasks.jsonl`: `task_index` and task instruction.
- `meta/replica_split.json`: explicit `train_episode_indices`, `validation_episode_indices`, and per-episode task IDs; the `train` / `heldout` aliases are also accepted by the portable loader.
- `paired_capture/episode_NNNNNN.npz`: schema version 2, post-action alignment, `actions` with shape `[240,7]`, `x0_front`, `x0_wrist`, task ID, task name and replica ID.
- `videos/chunk-NNN/observation.images.image/episode_NNNNNN.mp4` and a matching `observation.images.wrist_image` video: 240 RGB frames of shape `[256,256,3]` each.

Each training block uses its initial image followed by 16 **post-action** observations and the matching 16 executed controls. For a nonzero starting chunk the initial observation is the last real post-action frame before that chunk. Subsequent online boundaries are generated, detached, decoded and quantized by the supplied implementation. The critic's real-video branch uses real future video; initial observation and actions are detached conditions.

For exact replay, download and verify the published fixed corpus and split. Regenerating trajectories from another policy, reset pool, simulator build or seed does not recreate the original dataset automatically. New data meeting this contract supports method reproduction, with that distinction reported.

GRPO uses the published task-specific 50-state reset pools with completion/manifest evidence. Task IDs and language-cache IDs are in [Datasets & Assets](ASSETS.md). The exported pool receipts retain numerical identities while removing private paths. Use the binding tool to verify their current hashes. Reference parity must still be checked for a new deployment.
