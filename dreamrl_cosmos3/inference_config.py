# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Minimal Cosmos config registration for dataset-free inference."""

from cosmos_framework.configs.base.config import Config
from cosmos_framework.trainer import ImaginaireTrainer as Trainer


def make_config() -> Config:
    config = Config(
        model=None,
        optimizer=None,
        scheduler=None,
        dataloader_train=None,
        dataloader_val=None,
    )
    config.job.project = "cosmos3_vfm"
    config.job.group = "inference"
    config.job.name = "cosmos3_edge_inference"
    config.trainer.type = Trainer
    config.trainer.straggler_detection.enabled = False
    config.trainer.callbacks = None
    config.upload_reproducible_setup = False

    from cosmos_framework.configs.base.defaults.callbacks import register_callbacks
    from cosmos_framework.configs.base.defaults.checkpointer import (
        register_checkpoint,
        register_ckpt_type,
    )
    from cosmos_framework.configs.base.defaults.ema import register_ema
    from cosmos_framework.configs.base.defaults.model import register_model
    from cosmos_framework.configs.base.defaults.optimizer import (
        register_optimizer,
        register_scheduler,
    )
    from cosmos_framework.configs.base.defaults.reasoner import register_vlm
    from cosmos_framework.configs.base.defaults.tokenizer import (
        register_sound_tokenizer,
        register_tokenizer,
    )

    register_model()
    register_checkpoint()
    register_ckpt_type()
    register_optimizer()
    register_scheduler()
    register_callbacks()
    register_tokenizer()
    register_sound_tokenizer()
    register_ema()
    register_vlm()

    import dreamrl_cosmos3.edge_action_inference_config  # noqa: F401

    return config
