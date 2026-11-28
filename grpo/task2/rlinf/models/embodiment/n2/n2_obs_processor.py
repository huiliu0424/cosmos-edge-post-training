# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Rollout obs -> collated N2 encoder inputs adapter.

The N2 PPO policy (``GR00T_N2_ForRLActionPrediction``) owns the obs->processor
bridge inside ``predict_action_batch`` so the rollout worker stays
model-agnostic. This module supplies the *production* processor callable the
bridge invokes: it wraps the same HuggingFace ``AutoProcessor`` + collator the
deployment policy (``groot.core.policy.n2_policy.Gr00tN2Policy``) uses and
replicates its preprocessing steps (unbatch -> per-sample ``VLAStepData`` ->
``processor`` -> ``collate_fn``), turning the nested ``{video, state, language}``
observation the rollout converter produces into the collated encoder inputs the
N2 conditioning path consumes.

Splitting the monolithic state into the per-DOF ``libero_sim`` modality keys is
handled by the processor's modality config (it iterates ``modality_keys`` and
reads the matching nested ``state.<dof>`` entries). The rollout converter
publishes a single ``state`` key, so this adapter expands it into the per-DOF
keys the processor expects before building ``VLAStepData``.

The real processor needs a checkpoint for normalization stats. Text-full mode
also loads its tokenizer; language-cache mode installs a tokenizer sentinel and
removes the unused text fields before collation so it never consults an external
tokenizer path.
"""

from typing import Any

import numpy as np
import torch

from rlinf.models.embodiment.n2._constants import (
    LIBERO_SIM_STATE_DOF_KEYS,
    YAM_DOJO_EMBODIMENT_TAG,
    YAM_N2_STATE_KEYS,
    YAM_N2_STATE_WIDTHS,
)
from rlinf.utils.n2_language_cache_tokenizer import (
    N2LanguageCacheOnlyTokenizer,
)

# Per-DOF libero_sim state modality keys, in concat order. Canonical definition
# lives in rlinf/models/embodiment/n2/_constants.py; imported here so the
# processor and the constants file stay in sync automatically.
_LIBERO_SIM_STATE_DOF_KEYS = LIBERO_SIM_STATE_DOF_KEYS


def patch_tokenizer_return_dict(processor: Any) -> None:
    """Force the N2 text tokenizer to return a tensor, not a ``BatchEncoding``.

    transformers >= 5.x changed ``apply_chat_template(tokenize=True,
    return_tensors=...)`` to return a ``BatchEncoding`` dict by default, but
    groot's ``HuggingfaceTokenizer.__call__`` expects a raw tensor (it does
    ``torch.LongTensor(ids)`` on the result). Without ``return_dict=False`` the
    collator's text/text_negative tokenization raises ``'str' object cannot be
    interpreted as an integer``. Inject ``return_dict=False`` as a default kwarg
    on the tokenizer's ``__call__`` so the real processor works under both old
    and new transformers without touching the groot package.
    """
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return
    # ``tokenizer(...)`` dispatches to ``type(tokenizer).__call__``, so the shim
    # must live on the class, not the instance. Patch once and guard with a flag.
    cls = type(tokenizer)
    if getattr(cls, "_rlinf_return_dict_patched", False):
        return
    original_call = cls.__call__

    def _call(self, sequence, **kwargs):
        kwargs.setdefault("return_dict", False)
        return original_call(self, sequence, **kwargs)

    cls.__call__ = _call
    cls._rlinf_return_dict_patched = True


class N2RolloutObsProcessor:
    """Adapter: nested rollout obs dict -> collated N2 encoder inputs.

    Args:
        processor: The loaded N2 ``AutoProcessor`` (provides ``__call__`` on a
            message list and a ``collator``).
        embodiment_tag: The N2 ``EmbodimentTag`` for the rollout embodiment.
        language_key: The processor's language modality key.
        dtype: Compute dtype the collated tensors are cast to.
        mask_policy_state: If true, retain the state tensor but disable state
            conditioning through the processor's ``state_keep`` mask.
    """

    def __init__(
        self,
        processor: Any,
        embodiment_tag: Any,
        language_key: str,
        dtype: torch.dtype = torch.bfloat16,
        mask_policy_state: bool = False,
        language_cache_only: bool = False,
    ):
        self._processor = processor
        self._collate_fn = processor.collator
        self._embodiment_tag = embodiment_tag
        self._language_key = language_key
        self._dtype = dtype
        self.mask_policy_state = bool(mask_policy_state)
        self.language_cache_only = bool(language_cache_only)
        self._state_dof_keys = self._resolve_state_dof_keys(
            processor, embodiment_tag
        )
        self._state_dof_widths = self._resolve_state_dof_widths(
            processor, embodiment_tag, self._state_dof_keys
        )

    @staticmethod
    def _resolve_state_dof_keys(
        processor: Any, embodiment_tag: Any
    ) -> tuple[str, ...]:
        """Read state groups in concat order from the checkpoint processor."""
        tag = str(getattr(embodiment_tag, "value", embodiment_tag))
        get_configs = getattr(processor, "get_modality_configs", None)
        if callable(get_configs):
            try:
                keys = tuple(get_configs()[tag]["state"].modality_keys)
            except (AttributeError, KeyError, TypeError):
                keys = ()
            if keys:
                return keys
        if tag == YAM_DOJO_EMBODIMENT_TAG:
            return YAM_N2_STATE_KEYS
        return LIBERO_SIM_STATE_DOF_KEYS

    @staticmethod
    def _resolve_state_dof_widths(
        processor: Any,
        embodiment_tag: Any,
        state_dof_keys: tuple[str, ...],
    ) -> list[int]:
        """Per-DOF state column widths in concat order, from the processor stats.

        LIBERO's monolithic state vector is NOT 7 single columns: the per-DOF
        ``libero_sim`` state groups have widths derived from the checkpoint's
        normalization statistics (e.g. ``x..yaw`` are 1-wide but ``gripper`` is
        2-wide, total 8 = eef_pos(3) + axisangle(3) + gripper_qpos(2)). Reading
        the widths from the processor keeps the split aligned with the exact
        normalization params instead of assuming 1 column per key.
        """
        tag = str(getattr(embodiment_tag, "value", embodiment_tag))
        fallback_widths = (
            dict(zip(YAM_N2_STATE_KEYS, YAM_N2_STATE_WIDTHS, strict=True))
            if tag == YAM_DOJO_EMBODIMENT_TAG
            else {}
        )
        sap = getattr(processor, "state_action_processor", None)
        norm_params = getattr(sap, "norm_params", None)
        if norm_params is None or tag not in norm_params:
            return [fallback_widths.get(key, 1) for key in state_dof_keys]
        state_params = norm_params[tag]["state"]
        widths: list[int] = []
        for key in state_dof_keys:
            if key not in state_params:
                widths.append(fallback_widths.get(key, 1))
            else:
                min_vals = np.asarray(state_params[key]["min"])
                widths.append(int(min_vals.reshape(-1).shape[0]))
        return widths

    def __call__(
        self,
        nested_obs: dict[str, Any],
        *,
        mask_policy_state: bool | None = None,
    ) -> dict[str, Any]:
        """Convert one nested rollout obs batch into collated encoder inputs."""
        from groot.core.data import types
        from groot.core.policy.gr00t_policy import _rec_to_dtype

        obs = self._expand_state_per_dof(nested_obs)
        processed_inputs = []
        for sample in self._unbatch(obs):
            step_data = types.VLAStepData(
                images=sample["video"],
                states=sample["state"],
                # Rollout obs carries no actions (inference); a supervised batch
                # may pass per-DOF ``action`` so the processor builds matching
                # action tokens + ``frame_valid_mask``.
                actions=sample.get("action", {}),
                languages=sample["language"],
                text=sample["language"][self._language_key][0],
                embodiment=self._embodiment_tag,
            )
            messages = [
                {"type": types.MessageType.EPISODE_STEP.value, "content": step_data}
            ]
            processed = self._processor(messages)
            if self.language_cache_only:
                if not isinstance(processed, dict):
                    raise TypeError("N2 processor output must be a mapping")
                processed = dict(processed)
                for key in ("text", "text_negative"):
                    if key not in processed:
                        raise KeyError(
                            f"language-cache-only N2 processor output is missing {key!r}"
                        )
                    del processed[key]
            processed_inputs.append(processed)

        collated = _rec_to_dtype(
            self._collate_fn(processed_inputs), dtype=self._dtype
        )
        should_mask_state = (
            self.mask_policy_state
            if mask_policy_state is None
            else bool(mask_policy_state)
        )
        if should_mask_state:
            self._mask_policy_state(collated)
        return collated

    @staticmethod
    def _mask_policy_state(collated: dict[str, Any]) -> None:
        """Disable policy state conditioning without changing recorded state."""
        payload = collated.get("inputs", collated)
        if not isinstance(payload, dict):
            raise TypeError("masked-state inference requires mapping inputs")
        state_keep = payload.get("state_keep")
        if not isinstance(state_keep, torch.Tensor):
            raise TypeError("masked-state inference requires tensor state_keep")
        payload["state_keep"] = torch.zeros_like(state_keep)

    def _expand_state_per_dof(self, nested_obs: dict[str, Any]) -> dict[str, Any]:
        """Split a monolithic state vector into checkpoint-ordered DOF keys.

        The rollout converter publishes ``state -> {"state": (B, T, D)}``; the N2
        processor's libero_sim modality config reads per-DOF keys. Expand the
        monolithic vector into ``{x, y, z, roll, pitch, yaw, gripper}`` slicing
        each key by its per-DOF column width (:attr:`_state_dof_widths`, read from
        the processor's normalization stats). The widths are NOT all 1: gripper is
        2-wide for libero_sim, so the total state width is 8.
        """
        state = nested_obs.get("state", {})
        if "state" not in state:
            return nested_obs
        full = np.asarray(state["state"])  # (B, T, D)
        state_dof_keys = getattr(
            self, "_state_dof_keys", _LIBERO_SIM_STATE_DOF_KEYS
        )
        total = sum(self._state_dof_widths)
        if full.shape[-1] < total:
            raise ValueError(
                f"N2 state must have at least {total} dims "
                f"(per-DOF widths {self._state_dof_widths}), got {full.shape}"
            )
        per_dof: dict[str, Any] = {}
        offset = 0
        for key, width in zip(state_dof_keys, self._state_dof_widths, strict=True):
            per_dof[key] = full[..., offset : offset + width]
            offset += width
        out = dict(nested_obs)
        out["state"] = per_dof
        return out

    @staticmethod
    def _unbatch(nested_obs: dict[str, Any]) -> list[dict[str, Any]]:
        """Split a batched nested obs dict into a list of per-sample dicts."""
        video = nested_obs["video"]
        batch = next(iter(video.values())).shape[0]
        samples = []
        for i in range(batch):
            samples.append(
                {
                    modality: {k: v[i] for k, v in fields.items()}
                    for modality, fields in nested_obs.items()
                }
            )
        return samples
