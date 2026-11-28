"""Only the published post-training geometry; no initializer training history."""
import json, os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
RECIPE = json.loads((PACKAGE / "configs/post-training.json").read_text())
ENTRY = json.loads(Path(os.environ["EDGE_POST_CONFIG"]).read_text()) if os.environ.get("EDGE_POST_CONFIG") else {}
ROOT = Path(ENTRY.get("control_dir", "/data/private/control"))
ROLLOUT_ROOT = Path(ENTRY.get("rollout_root", "/data/rollouts"))
RUN_IDS = {"vjepa": ENTRY.get("run_id", "unconfigured")}
ARM, STAGE = "vjepa", "training"
SEED, SPAN, LOCAL_BLOCKS, WORLD_SIZE = RECIPE["seed"], RECIPE["span"], RECIPE["local_blocks"], RECIPE["world_size"]
TIME_GRID = tuple(RECIPE["time_grid"])
def windows_per_rank(span):
    if span != SPAN: raise ValueError("Expected a complete four-chunk window")
    return LOCAL_BLOCKS // span
def window_start_count(span):
    return RECIPE["total_trajectory_chunks"] - span + 1
