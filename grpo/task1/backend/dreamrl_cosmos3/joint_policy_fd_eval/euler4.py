"""Four-forward first-order rectified-flow Euler sampler."""

from __future__ import annotations

from typing import Any

import torch

from .raw_contracts import TIME_GRID


def make_euler4_sampler() -> Any:
    """Return a FixedStepSampler-compatible ODE sampler with no re-noising."""

    from cosmos_framework.model.generator.diffusion.samplers.fixed_step import (
        FixedStepSampler,
    )

    class Euler4Sampler(FixedStepSampler):
        def __init__(self) -> None:
            # Do not call FixedStepSampler.__init__: the upstream class is an
            # SDE-only DMD sampler.  Inheritance is required because Cosmos
            # uses isinstance to pass the clean conditioning reference/mask.
            self.t_list = list(TIME_GRID)
            self.sample_type = "ode"
            self.num_train_timesteps = 1000.0
            self.forward_calls = 0

        @staticmethod
        def _blend(
            latent: torch.Tensor,
            velocity: torch.Tensor,
            sigma_cur: float,
            sigma_next: float,
            reference: torch.Tensor | None,
            mask: torch.Tensor | None,
        ) -> torch.Tensor:
            result = latent + (sigma_next - sigma_cur) * velocity
            if reference is not None:
                if mask is None:
                    raise RuntimeError("Euler4 conditioning reference omitted its mask")
                reference = reference.to(device=result.device, dtype=result.dtype)
                mask = mask.to(device=result.device, dtype=result.dtype)
                result = mask * reference + (1.0 - mask) * result
            return result

        def __call__(
            self,
            velocity_fn: Any,
            noise: torch.Tensor | list[torch.Tensor],
            num_steps: int | None = None,
            shift: float | None = None,
            seed: int | list[int] | None = None,
            condition_reference: torch.Tensor | list[torch.Tensor] | None = None,
            condition_mask: torch.Tensor | list[torch.Tensor] | None = None,
        ) -> torch.Tensor | list[torch.Tensor]:
            del shift, seed
            if num_steps not in (None, 4):
                raise ValueError(f"Euler4 requires exactly four steps, got {num_steps}")
            if (condition_reference is None) != (condition_mask is None):
                raise ValueError("conditioning reference and mask must be supplied together")
            latent = noise
            device = noise[0].device if isinstance(noise, list) else noise.device
            calls_before = self.forward_calls
            for sigma_cur, sigma_next in zip(self.t_list[:-1], self.t_list[1:], strict=True):
                timestep = torch.tensor(
                    sigma_cur * self.num_train_timesteps,
                    device=device,
                ).reshape(1, 1)
                velocity = velocity_fn(latent, timestep)
                self.forward_calls += 1
                if isinstance(latent, list):
                    if not isinstance(velocity, list) or len(velocity) != len(latent):
                        raise RuntimeError("Euler4 velocity list shape changed")
                    references = (
                        [None] * len(latent)
                        if condition_reference is None
                        else condition_reference
                    )
                    masks = [None] * len(latent) if condition_mask is None else condition_mask
                    if not isinstance(references, list) or not isinstance(masks, list):
                        raise TypeError("Euler4 list latents require list conditioning")
                    latent = [
                        self._blend(item, item_velocity, sigma_cur, sigma_next, reference, mask)
                        for item, item_velocity, reference, mask in zip(
                            latent, velocity, references, masks, strict=True
                        )
                    ]
                else:
                    if not isinstance(velocity, torch.Tensor):
                        raise TypeError("Euler4 tensor latent requires tensor velocity")
                    if isinstance(condition_reference, list) or isinstance(condition_mask, list):
                        raise TypeError("Euler4 tensor latent cannot use list conditioning")
                    latent = self._blend(
                        latent,
                        velocity,
                        sigma_cur,
                        sigma_next,
                        condition_reference,
                        condition_mask,
                    )
            if self.forward_calls - calls_before != 4:
                raise AssertionError("Euler4 did not execute exactly four model forwards")
            return latent

    return Euler4Sampler()


__all__ = ["make_euler4_sampler"]
