"""File-configured native trainer integration for fresh FD post-training."""
import argparse, json, os, re, shutil, sys
from pathlib import Path

def validate(c):
    if not re.fullmatch(r"dreamrl-1n8g-[0-9]{8}t[0-9]{6}z", c["run_id"]):
        raise ValueError("Use a fresh neutral run ID with the documented UTC format")
    for k in ("baseline_checkpoint", "rollout_root", "vae_path", "processor_path"):
        if not Path(c[k]).exists():raise FileNotFoundError(k)
    root=Path(c["baseline_checkpoint"])
    if not (root / "model/.metadata").is_file():raise ValueError("baseline_checkpoint must contain model/.metadata")
    for k in ("path", "source"):
        if not Path(c["video_encoder"][k]).exists():raise FileNotFoundError("video_encoder."+k)
    out=Path(c["output_dir"])
    if (out / "release/runs" / c["run_id"]).exists():raise FileExistsError("Run output already exists; choose a fresh run ID")
    out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(out).free < int(c["minimum_free_bytes"]):raise RuntimeError("waiting_storage")

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,required=True);p.add_argument("--check",action="store_true");a=p.parse_args()
    if a.config.stat().st_mode & 0o077:raise ValueError("Private configuration must have mode 0600")
    c=json.loads(a.config.read_text());validate(c)
    if a.check:
        print("Input paths and local free space checked; no GPU training performed.");return
    os.umask(0o077);os.environ["EDGE_POST_CONFIG"]=str(a.config.resolve())
    package=Path(__file__).resolve().parents[1]
    framework=package / "vendor/framework";sys.path.insert(0,str(framework))
    os.environ.update(COSMOS3_PROCESSOR_PATH=c["processor_path"],WAN_VAE_PATH=c["vae_path"],
        IMAGINAIRE_OUTPUT_ROOT=c["output_dir"],CUBLAS_WORKSPACE_CONFIG=":4096:8",
        FLASH_ATTENTION_DETERMINISTIC="1",NCCL_ALGO="Ring",NCCL_PROTO="Simple")
    from .contracts import ROOT, RECIPE
    ROOT.mkdir(parents=True,exist_ok=True,mode=0o700)
    (ROOT/"runtime_evidence").mkdir(exist_ok=True,mode=0o700)
    (ROOT/"02.json").write_text(json.dumps([c["video_encoder"]]))
    os.environ["JOINT_ABLATION_OUTPUT_ROOT"]=str(ROOT)
    os.environ["ONLINE_DMD_TUNING"]=json.dumps(RECIPE["tuning"])
    from dreamrl_cosmos3.torch_hf_storage_compat import install_torch_hf_storage_compat
    from dreamrl_cosmos3.torch_dtensor_init_compat import install_torch_dtensor_embedding_init_compat
    install_torch_hf_storage_compat();install_torch_dtensor_embedding_init_compat()
    from .runtime import install
    install()
    from cosmos_framework.configs.base.config import Config
    from cosmos_framework.utils.serialization import from_dict
    from cosmos_framework.utils.lazy_config import instantiate
    from cosmos_framework.utils.context_managers import distributed_init, model_init
    from cosmos_framework.utils import distributed
    reasoner=framework/"cosmos_framework/model/generator/reasoner/nemotron_3_dense_vl/configs/Nemotron-2B-Dense-VL.json"
    binds=dict(RUN_ID=c["run_id"],BASELINE_CHECKPOINT=c["baseline_checkpoint"],VAE_PATH=c["vae_path"],PROCESSOR_PATH=c["processor_path"],REASONER_CONFIG=str(reasoner))
    def resolve(x):
        if isinstance(x,dict):return {k:resolve(v)for k,v in x.items()}
        if isinstance(x,list):return [resolve(v)for v in x]
        if isinstance(x,str):
            for k,v in binds.items():x=x.replace("${"+k+"}",str(v))
            if "${" in x:raise ValueError("Unresolved native config binding: "+x)
        return x
    config=from_dict(resolve(json.loads((package/"configs/native-post-training.json").read_text())),clazz=Config)
    with distributed_init():distributed.init()
    import torch
    if torch.distributed.get_world_size()!=8:raise RuntimeError("This recipe requires eight GPU ranks")
    config.validate();config.freeze();trainer=config.trainer.type(config)
    with model_init():model=instantiate(config.model)
    trainer.train(model,instantiate(config.dataloader_train),None)

if __name__=="__main__":main()
