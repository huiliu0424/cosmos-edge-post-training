"""Keep the original engine/backward; native trainer owns Adam, EMA, and DCP."""
import json, time
from pathlib import Path
import torch
import torch.distributed as dist
ENGINE=None

def emit(kind,row):
    from .contracts import ROOT
    path=ROOT/"runtime_evidence"/f"rank_{dist.get_rank():02d}.jsonl"
    with path.open("a") as f:f.write(json.dumps(dict(kind=kind,time=time.time(),**row),allow_nan=False)+"\n")

def install():
    from cosmos_framework.trainer import ImaginaireTrainer
    from cosmos_framework.utils import callback
    from cosmos_framework.utils.generator.fused_adam import FusedAdam
    from .optimizer_state import lossless_fp32_load, student_master_state
    FusedAdam.load_state_dict=lossless_fp32_load(FusedAdam.load_state_dict)
    class Observer(callback.Callback):
        def on_save_checkpoint(self,model,state_dict):
            if ENGINE is None:raise RuntimeError("Checkpoint before engine initialization")
            state_dict["trainer"]["post_training"]=dict(engine=ENGINE.checkpoint_state(),student_master_weights=student_master_state(ENGINE.student_optimizer))
        def on_training_step_end(self,model,data_batch,output_batch,loss,iteration=0):
            torch.cuda.synchronize()
            emit("student_step",dict(step=iteration,fd_loss=float(loss.detach()),policy_samples=0,**ENGINE.timing()))
    original=callback.CallBackGroup.__init__
    def init(self,config,trainer):
        original(self,config,trainer)
        self._callbacks=[x for x in self._callbacks if type(x).__name__ not in ("MFUCallback","OFUCallback","SigmaLossAnalysis","TrainingStatsCallback")]
        x=Observer();x.config=config;x.trainer=trainer;self._callbacks.append(x)
    callback.CallBackGroup.__init__=init
    def fd_logging_end(self,model,data_batch,output_batch,loss,iteration=0):
        if iteration%self.config.trainer.logging_iter==0:self.trainer.training_timer.reset()
    callback.WandBCallback.on_training_step_end=fd_logging_end
    def step(trainer,model,optimizer,scheduler,grad_scaler,data,iteration=0,grad_accum_iter=0):
        global ENGINE
        if grad_accum_iter!=0 or trainer.config.trainer.grad_accum_iter!=1:raise RuntimeError("Engine owns all four local chunks")
        if ENGINE is None:
            if iteration!=0 or grad_scaler.is_enabled():raise RuntimeError("Fresh BF16 model-only initialization required")
            torch.use_deterministic_algorithms(True)
            from .conditional_engine import ConditionalFeatureEngine
            ENGINE=ConditionalFeatureEngine(model,emit);ENGINE.student_optimizer=optimizer;ENGINE.warmup()
        from .fd_only import update_student
        return update_student(trainer,ENGINE,model,optimizer,scheduler,grad_scaler,iteration)
    ImaginaireTrainer.training_step=step
    from cosmos_framework.model.generator.mot import attention
    from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel
    from cosmos_framework.model.generator.diffusion.rectified_flow import RectifiedFlow
    from .parallel import deterministic_attention, restored_noise_stream
    attention.attention=deterministic_attention(attention.attention)
    OmniMoTModel._add_noise_to_input=restored_noise_stream(OmniMoTModel._add_noise_to_input)
    RectifiedFlow.sample_train_time=restored_noise_stream(RectifiedFlow.sample_train_time)
