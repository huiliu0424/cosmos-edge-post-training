"""Run an explicitly bound RLinf worker; does not allocate GPUs or launch Ray."""
import argparse,importlib.util,json,os,sys
from pathlib import Path
def validate_policy_scope(cfg, task):
    for role in ("actor", "rollout"):
        if cfg[role]["model"]["model_type"] != "cosmos3":
            raise ValueError("This entry requires Cosmos Edge Policy (model_type: cosmos3)")
    evaluation = cfg["env"]["eval"]
    if evaluation.get("env_type") != "libero" or evaluation.get("task_suite_name") != "libero_spatial":
        raise ValueError("This entry requires LIBERO-Spatial simulator evaluation")
    if cfg["env"]["train"]["task_id"] != task:
        raise ValueError("Task/config mismatch")

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    if a.config.stat().st_mode&0o077:raise ValueError("Private config must have mode 0600")
    c=json.loads(a.config.read_text());root=Path(__file__).resolve().parents[1];task=int(c["task_id"])
    if task not in (1,2):raise ValueError("Expected task ID 1 or 2")
    cfg=json.loads(Path(c["resolved_config"]).read_text())
    if "${" in json.dumps(cfg)or "INPUT_REQUIRED"in json.dumps(cfg):raise ValueError("Unresolved recipe input")
    validate_policy_scope(cfg, task)
    for x in c["source_roots"]:
        if not Path(x).is_dir():raise FileNotFoundError(x)
    if "${" in json.dumps(c["environment"])or "REQUIRED"in json.dumps(c["environment"]):raise ValueError("Unresolved worker environment")
    if a.check:print("Configuration checked; dependencies, parity and GPU execution remain unverified.");return
    os.umask(0o077);os.environ.update({k:str(v)for k,v in c["environment"].items()})
    sys.path[:0]=c["source_roots"];os.environ["PYTHONPATH"]=os.pathsep.join(c["source_roots"])
    from omegaconf import OmegaConf
    entry=root/f"grpo/task{task}/examples/embodiment/train_embodied_agent.py"
    spec=importlib.util.spec_from_file_location("release_worker",entry);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.main.__wrapped__(OmegaConf.create(cfg))
if __name__=="__main__":main()
