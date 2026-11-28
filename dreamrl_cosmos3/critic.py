"""Small, policy-agnostic critic features for Cosmos3 DreamRL.

The policy VAE already encodes the current main/wrist observation while
preparing every action rollout.  Reusing that clean latent avoids a second
encoder pass and, importantly, keeps the critic out of the action/log-prob
path used by the policy1000 parity contract.
"""

from __future__ import annotations

from typing import Any

import torch


COSMOS3_CRITIC_FEATURE_DIM = 48


def pool_clean_vision_features(
    gen_data_clean: Any,
    *,
    expected_batch_size: int,
    expected_channels: int = COSMOS3_CRITIC_FEATURE_DIM,
) -> torch.Tensor:
    """Pool one clean Cosmos vision latent per sample to ``[B, C]``.

    Pinned Cosmos Framework builds expose each item as either ``[C,T,H,W]``
    or ``[1,C,T,H,W]``.  The action policy combines the main and wrist images
    before VAE encoding, so there is exactly one vision item per sample.
    """

    vision_items = getattr(gen_data_clean, "x0_tokens_vision", None)
    if not isinstance(vision_items, (list, tuple)):
        raise TypeError("Cosmos3 critic requires a list of clean vision latents")
    if len(vision_items) != expected_batch_size:
        raise ValueError(
            "Cosmos3 critic requires exactly one vision latent per sample; "
            f"expected {expected_batch_size}, observed {len(vision_items)}"
        )

    pooled: list[torch.Tensor] = []
    for index, item in enumerate(vision_items):
        if not isinstance(item, torch.Tensor) or not item.is_floating_point():
            raise TypeError(
                f"Cosmos3 critic vision latent {index} must be floating point"
            )
        value = item
        if value.ndim == 5:
            if value.shape[0] != 1:
                raise ValueError(
                    "Cosmos3 critic 5D vision latents require a singleton batch axis"
                )
            value = value.squeeze(0)
        if value.ndim != 4 or value.shape[0] != expected_channels:
            raise ValueError(
                "Cosmos3 critic vision latents must have shape "
                f"[{expected_channels},T,H,W] or [1,{expected_channels},T,H,W]; "
                f"observed {tuple(item.shape)}"
            )
        if not torch.isfinite(value).all():
            raise ValueError("Cosmos3 critic vision latent contains non-finite values")
        pooled.append(value.float().mean(dim=(1, 2, 3)))

    features = torch.stack(pooled, dim=0).detach().contiguous()
    if features.shape != (expected_batch_size, expected_channels):
        raise RuntimeError("Cosmos3 critic feature pooling changed shape unexpectedly")
    if not torch.isfinite(features).all():
        raise RuntimeError("Cosmos3 critic features contain non-finite values")
    return features
