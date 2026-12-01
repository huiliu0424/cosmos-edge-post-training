# ACWM world-model post-training

Start from the released baseline and train the world model with flow matching and conditional feature Wasserstein matching. Baseline construction is outside this release.

First follow [Setup](SETUP.md) and [Downloads](ASSETS.md). Point `rollout_root` to the extracted `assets/rollouts` directory, and `baseline_checkpoint` to the downloaded baseline package.


The recipe uses 8 GPU ranks, one four-chunk window per rank, 16 actions per chunk, and 17 frames per generated block including the initial condition. Each update covers 32 generated chunks globally. The next block receives the previous decoded boundary with its gradient detached; the final denoising step of **each** block retains the generator gradient.

The student objective combines flow matching with conditional Wasserstein matching in frozen V-JEPA features:

$$L_{student}=L_{FM}+\lambda L_{W},\qquad L_{W}=-\mathbb{E}[D(\phi(\hat v),c)].$$

Here $\hat v$ is the generated four-chunk video, $\phi$ is the frozen encoder, and $c$ contains the initial observation, task and ordered actions. The critic learns real-versus-generated feature differences with a gradient penalty. The VAE and video encoder remain frozen while their input gradients propagate to generated frames.

The actual implementation separately accumulates FM gradients and controls the adversarial contribution: target gradient ratio 0.1, maximum ratio 0.2, 200-update ramp, and a per-update cap. The critic has 400 warmup steps and two updates per student update. Full settings are in [post-training.json](../configs/post-training.json). Student LR is 2e-6. The native scheduler is preserved separately in [native-post-training.json](../configs/native-post-training.json); checkpoint selection at 12k does not redefine its schedule.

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

