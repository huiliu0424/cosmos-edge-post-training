import copy
import hashlib
import json
from pathlib import Path

import pytest
from tools.bind_policy_init import bind_policy_init

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize("task",[1,2])
def test_policy_package_binds_local_identity_and_rejects_tampering(tmp_path,task):
    model=tmp_path/"model";model.mkdir()
    rows=[]
    for name in [".metadata"]+[f"__{i}_0.distcp" for i in range(8)]:
        data=name.encode();(model/name).write_bytes(data)
        rows.append(dict(path="model/"+name,size=len(data),sha256=hashlib.sha256(data).hexdigest()))
    manifest=dict(format="pytorch_distributed_checkpoint",variant="policy-init",regular_key_count=549,files=rows)
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    recipe=json.loads((ROOT/f"configs/grpo-task{task}.json").read_text())
    original=copy.deepcopy(recipe)
    actual=bind_policy_init(recipe,tmp_path)
    assert original==recipe
    assert actual["actor"]["model"]["model_path"]==str(model)==actual["rollout"]["model"]["model_path"]
    gate=actual["runner"]["fresh_initialization_gate"]
    assert gate["enabled"] and gate["initial_state_dict_key_count"]==549
    assert "initial_state_dict_step" not in gate
    assert gate["initial_state_dict_manifest_sha256"]==hashlib.sha256((tmp_path/"manifest.json").read_bytes()).hexdigest()
    (model/"__0_0.distcp").write_bytes(b"changed")
    with pytest.raises(ValueError,match="verification failed"):
        bind_policy_init(recipe,tmp_path)
