"""Inference asset identity, independent of any training recipe."""
import os
from pathlib import Path
EDGE_HF_REPOSITORY="nvidia/Cosmos3-Edge"
EDGE_HF_REVISION="6f58f6b4c91288838e60b6bcb2cc45d997e961de"
PROCESSOR_ROOT=Path(os.environ.get("COSMOS3_EDGE_PROCESSOR_ROOT","/data/processor"))
