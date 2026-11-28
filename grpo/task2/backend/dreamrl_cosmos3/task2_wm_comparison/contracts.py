"""Select model identities from the current private deployment contract."""
import hashlib,json,os
from pathlib import Path
INFERENCE_CONTRACT=Path(__file__).with_name("inference_contract.json")
def selected_checkpoint(uri,manifest_sha256):
    path=Path(os.environ["DREAMRL_RUN_CONTRACT"])
    if path.stat().st_mode&0o077:raise ValueError("Private deployment contract must have mode 0600")
    for name,row in json.loads(path.read_text())["checkpoints"].items():
        if row["uri"]==uri and row["manifest_sha256"]==manifest_sha256:return dict(arm=name,**row)
    raise ValueError("World-model URI and manifest not in the current deployment contract")
def inference_contract_sha256():return hashlib.sha256(INFERENCE_CONTRACT.read_bytes()).hexdigest()

# Current deployment identities are shared with the runner checkpoint contracts.
_contract_path=os.environ.get("DREAMRL_RUN_CONTRACT")
if _contract_path:
    _path=Path(_contract_path)
    if _path.stat().st_mode&0o077:raise ValueError("Private deployment contract must have mode 0600")
    CHECKPOINTS=json.loads(_path.read_text())["checkpoints"]
else:
    CHECKPOINTS={}
