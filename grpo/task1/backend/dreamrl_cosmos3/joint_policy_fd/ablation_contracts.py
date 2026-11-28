"""Inference resource paths supplied by the actual worker environment."""
import os
from pathlib import Path
PROCESSOR_ROOT=Path(os.environ.get("COSMOS3_EDGE_PROCESSOR_ROOT","/data/processor"))
VAE_PATH=Path(os.environ.get("WAN_VAE_PATH","/data/Wan2.2_VAE.pth"))
ROLLOUT_ROOT=Path(os.environ.get("EDGE_ROLLOUT_ROOT","/data/rollouts"))
