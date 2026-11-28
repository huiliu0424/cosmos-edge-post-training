# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Immutable identities for the LIBERO Spatial Cosmos3 experiments."""

from collections.abc import Sequence

COSMOS_FRAMEWORK_COMMIT = "058c8c046877f087e07b3472a76cac214f3ad39c"
COSMOS3_EDGE_MODEL_REPOSITORY = "nvidia/Cosmos3-Edge"
COSMOS3_EDGE_MODEL_REVISION = "6f58f6b4c91288838e60b6bcb2cc45d997e961de"

LIBERO_SPATIAL_TASK4_ID = 4
LIBERO_SPATIAL_TASK4_INSTRUCTION = (
    "pick up the black bowl in the top drawer of the wooden cabinet and place "
    "it on the plate"
)
LIBERO_SPATIAL_TASK4_ENV_INSTRUCTION = LIBERO_SPATIAL_TASK4_INSTRUCTION

LIBERO_SPATIAL_INSTRUCTIONS = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "pick up the black bowl from table center and place it on the plate",
    LIBERO_SPATIAL_TASK4_INSTRUCTION,
    "pick up the black bowl next to the cookie box and place it on the plate",
    "pick up the black bowl next to the plate and place it on the plate",
    "pick up the black bowl next to the ramekin and place it on the plate",
    "pick up the black bowl on the cookie box and place it on the plate",
    "pick up the black bowl on the ramekin and place it on the plate",
    "pick up the black bowl on the stove and place it on the plate",
    "pick up the black bowl on the wooden cabinet and place it on the plate",
)

# Frozen LIBERO evaluator task IDs use the benchmark suite order, which differs
# from the NVIDIA SFT dataset order above.
LIBERO_SPATIAL_TASK_ID_INSTRUCTIONS = tuple(
    LIBERO_SPATIAL_INSTRUCTIONS[index] for index in (0, 5, 1, 6, 2, 7, 3, 8, 4, 9)
)

# Task 4 remains language ID 0 so single-task rollout/replay stays compatible
# with the original adapter. The remaining IDs are deterministic and text-based.
LIBERO_SPATIAL_LANGUAGE_INSTRUCTIONS = (
    LIBERO_SPATIAL_TASK4_INSTRUCTION,
    *(
        value
        for value in LIBERO_SPATIAL_INSTRUCTIONS
        if value != LIBERO_SPATIAL_TASK4_INSTRUCTION
    ),
)

LIBERO_OBJECT_INSTRUCTIONS = (
    "pick up the alphabet soup and place it in the basket",
    "pick up the chocolate pudding and place it in the basket",
    "pick up the bbq sauce and place it in the basket",
    "pick up the orange juice and place it in the basket",
    "pick up the cream cheese and place it in the basket",
    "pick up the milk and place it in the basket",
    "pick up the butter and place it in the basket",
    "pick up the ketchup and place it in the basket",
    "pick up the tomato sauce and place it in the basket",
    "pick up the salad dressing and place it in the basket",
)
LIBERO_GOAL_INSTRUCTIONS = (
    "put the bowl on the plate",
    "put the wine bottle on the rack",
    "open the top drawer and put the bowl inside",
    "put the cream cheese in the bowl",
    "put the wine bottle on top of the cabinet",
    "push the plate to the front of the stove",
    "turn on the stove",
    "put the bowl on the stove",
    "put the bowl on top of the cabinet",
    "open the middle drawer of the cabinet",
)
LIBERO_10_INSTRUCTIONS = (
    "turn on the stove and put the moka pot on it",
    "put both the alphabet soup and the tomato sauce in the basket",
    "put the white mug on the left plate and put the yellow and white mug on the right plate",
    "put the black bowl in the bottom drawer of the cabinet and close it",
    "pick up the book and place it in the back compartment of the caddy",
    "put the yellow and white mug in the microwave and close it",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "put both the cream cheese box and the butter in the basket",
    "put both moka pots on the stove",
    "put both the alphabet soup and the cream cheese box in the basket",
)
LIBERO_ALL_LANGUAGE_INSTRUCTIONS = (
    *LIBERO_SPATIAL_LANGUAGE_INSTRUCTIONS,
    *LIBERO_OBJECT_INSTRUCTIONS,
    *LIBERO_GOAL_INSTRUCTIONS,
    *LIBERO_10_INSTRUCTIONS,
)


def _normalized_instruction(value: str) -> str:
    return " ".join(value.strip().lower().rstrip(".").split())


_SPATIAL_LANGUAGE_ID_BY_INSTRUCTION = {
    _normalized_instruction(value): index
    for index, value in enumerate(LIBERO_SPATIAL_LANGUAGE_INSTRUCTIONS)
}
_LIBERO_LANGUAGE_ID_BY_INSTRUCTION = {
    _normalized_instruction(value): index
    for index, value in enumerate(LIBERO_ALL_LANGUAGE_INSTRUCTIONS)
}


def validate_libero_descriptions(descriptions: Sequence[str]) -> None:
    """Reject prompts outside the frozen 40-task LIBERO benchmark."""

    invalid = [
        value
        for value in descriptions
        if _normalized_instruction(value) not in _LIBERO_LANGUAGE_ID_BY_INSTRUCTION
    ]
    if invalid:
        raise ValueError(
            "Cosmos3 policy only supports the frozen 40-task LIBERO benchmark; "
            f"received unexpected task description {invalid[0]!r}"
        )


def libero_language_ids(descriptions: Sequence[str]) -> tuple[int, ...]:
    """Encode all-suite LIBERO descriptions for rollout/replay transport."""

    validate_libero_descriptions(descriptions)
    return tuple(
        _LIBERO_LANGUAGE_ID_BY_INSTRUCTION[_normalized_instruction(value)]
        for value in descriptions
    )


def libero_descriptions_from_language_ids(
    language_ids: Sequence[int],
) -> tuple[str, ...]:
    """Decode all-suite rollout language IDs to canonical prompts."""

    descriptions = []
    for value in language_ids:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("Cosmos3 language IDs must be integers")
        if value < 0 or value >= len(LIBERO_ALL_LANGUAGE_INSTRUCTIONS):
            raise ValueError(f"Cosmos3 language ID is out of range: {value}")
        descriptions.append(LIBERO_ALL_LANGUAGE_INSTRUCTIONS[value])
    return tuple(descriptions)


def spatial_language_ids(descriptions: Sequence[str]) -> tuple[int, ...]:
    """Encode exact LIBERO Spatial descriptions for rollout/replay transport."""

    validate_spatial_descriptions(descriptions)
    return tuple(
        _SPATIAL_LANGUAGE_ID_BY_INSTRUCTION[_normalized_instruction(value)]
        for value in descriptions
    )


def spatial_descriptions_from_language_ids(
    language_ids: Sequence[int],
) -> tuple[str, ...]:
    """Decode rollout language IDs back to canonical training prompts."""

    descriptions = []
    for value in language_ids:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("Cosmos3 language IDs must be integers")
        if value < 0 or value >= len(LIBERO_SPATIAL_LANGUAGE_INSTRUCTIONS):
            raise ValueError(f"Cosmos3 language ID is out of range: {value}")
        descriptions.append(LIBERO_SPATIAL_LANGUAGE_INSTRUCTIONS[value])
    return tuple(descriptions)


def validate_task4_descriptions(descriptions: Sequence[str]) -> None:
    """Reject an observation batch that belongs to a different LIBERO task."""

    expected = {
        _normalized_instruction(LIBERO_SPATIAL_TASK4_INSTRUCTION),
        _normalized_instruction(LIBERO_SPATIAL_TASK4_ENV_INSTRUCTION),
    }
    invalid = [
        value
        for value in descriptions
        if _normalized_instruction(value) not in expected
    ]
    if invalid:
        raise ValueError(
            "Cosmos3 policy is fixed to LIBERO Spatial task_id=4; received "
            f"unexpected task description {invalid[0]!r}"
        )


def validate_spatial_descriptions(descriptions: Sequence[str]) -> None:
    """Reject prompts outside the ten-task LIBERO Spatial suite."""

    expected = {_normalized_instruction(value) for value in LIBERO_SPATIAL_INSTRUCTIONS}
    invalid = [
        value
        for value in descriptions
        if _normalized_instruction(value) not in expected
    ]
    if invalid:
        raise ValueError(
            "Cosmos3 few-shot policy only supports LIBERO Spatial; received "
            f"unexpected task description {invalid[0]!r}"
        )
