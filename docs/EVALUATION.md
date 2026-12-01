# Policy evaluation


Evaluate in the LIBERO simulator, independently of imagined rewards. For each requested policy checkpoint use the matching task, canonical 50 initial states, deterministic four-step policy flow, seed 42 and the same 240-step horizon. Keep prompt formatting, `quantile_rot` policy normalization, gripper binarization and the camera ordering consistent with the recipe. Report simulator success as successes / 50; world-model predicted success is a separate metric.

The real environment and canonical episode writers are in each task's `rlinf/envs/libero/` and `rlinf/workers/env/` code. A stored evaluation weight file is not a full GRPO resume checkpoint. Reusing a result requires matching task, checkpoint digest, episode set, protocol and completion evidence.


The reset packages include matching BDDL and simulator reset files under `simulator/`. Point the installed LIBERO BDDL/init roots at these directories, or copy the files into the matching LIBERO installation. The 50 NPZ pairs are the imagined-rollout starting observations; they are not MuJoCo simulator states. The included `.pruned_init` files supply simulator resets. Preserve the original canonical ordering and camera configuration.

See [historical results](GRPO_SCOPE.md) and [validation status](../VALIDATION.md).
