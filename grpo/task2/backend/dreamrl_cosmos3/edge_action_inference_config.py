# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Dataset-free Cosmos3-Edge recipe used only to construct inference models."""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.sft.models.edge_model_config import (
    EDGE_MODEL_CONFIG,
)
from cosmos_framework.data.generator.processors import build_processor_lazy
from cosmos_framework.utils.lazy_config import LazyCall as L
from cosmos_framework.utils.lazy_config import LazyDict


def _edge_model_config() -> dict:
    config = copy.deepcopy(EDGE_MODEL_CONFIG)
    config["max_num_tokens_after_packing"] = 74000
    config["activation_checkpointing"]["mode"] = "selective"
    config["diffusion_expert_config"]["load_weights_from_pretrained"] = False
    config["rectified_flow_training_config"]["loss_scale"] = 10.0
    config["rectified_flow_training_config"]["image_loss_scale"] = None
    config["tokenizer"]["encode_exact_durations"] = [17, 61, 73]
    config["vlm_config"]["tokenizer"] = L(build_processor_lazy)(
        tokenizer_type="${oc.env:COSMOS3_PROCESSOR_PATH}"
    )
    return config


action_policy_libero_edge_inference = LazyDict(
    dict(
        defaults=[
            {"override /model": "mot_fsdp"},
            {"override /data_train": None},
            {"override /data_val": None},
            {"override /optimizer": "fusedadamw"},
            {"override /scheduler": "lambdalinear"},
            {"override /checkpoint": "s3"},
            {"override /callbacks": ["basic", "optimization", "job_monitor"]},
            {"override /ema": "power"},
            {"override /tokenizer": "wan2pt2_tokenizer"},
            {"override /sound_tokenizer": None},
            {"override /vlm_config": None},
            {"override /ckpt_type": "dcp"},
            "_self_",
        ],
        job=dict(
            project="cosmos3",
            group="action_sft",
            name="action_policy_libero_edge_inference",
            wandb_mode="disabled",
        ),
        model=dict(config=_edge_model_config()),
        trainer=dict(
            cudnn=dict(benchmark=True, deterministic=False),
        ),
        dataloader_train=None,
        dataloader_val=None,
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)


ConfigStore.instance().store(
    group="experiment",
    package="_global_",
    name="action_policy_libero_edge_inference",
    node=action_policy_libero_edge_inference,
)
