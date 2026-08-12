"""Canonical scene-level semantics used throughout LEGO."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar


ROOT_SCENE_LEVEL = 0
FIRST_SCENE_LEVEL = 1
LEVEL_SCHEMA_VERSION = 2

ArrayT = TypeVar("ArrayT")


def scene_level_to_index(scene_level: int, num_levels: int | None = None) -> int:
    """Convert a public 1-based scene level to a compact 0-based array index."""
    if scene_level < FIRST_SCENE_LEVEL:
        raise ValueError(f"scene_level must be >= {FIRST_SCENE_LEVEL}, got {scene_level}")
    if num_levels is not None and scene_level > num_levels:
        raise ValueError(
            f"scene_level={scene_level} exceeds the configured {num_levels} scene levels"
        )
    return scene_level - FIRST_SCENE_LEVEL


def level_index_to_scene_level(level_index: int, num_levels: int | None = None) -> int:
    """Convert a compact 0-based array index to a public 1-based scene level."""
    if level_index < 0:
        raise ValueError(f"level_index must be >= 0, got {level_index}")
    if num_levels is not None and level_index >= num_levels:
        raise ValueError(
            f"level_index={level_index} exceeds the configured {num_levels} scene levels"
        )
    return level_index + FIRST_SCENE_LEVEL


def labels_at_scene_level(
    label_matrix: ArrayT,
    scene_level: int,
    num_levels: int | None = None,
) -> ArrayT:
    """Return the label column for a canonical scene level."""
    available = label_matrix.shape[1] if num_levels is None else num_levels
    return label_matrix[:, scene_level_to_index(scene_level, available)]


def checkpoint_scene_levels(
    checkpoint: Mapping[str, Any], num_levels: int
) -> tuple[int, ...]:
    """Validate and return the canonical scene levels stored in a checkpoint."""
    schema_version = int(checkpoint.get("level_schema_version", -1))
    if schema_version != LEVEL_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported checkpoint level schema {schema_version}; "
            f"expected {LEVEL_SCHEMA_VERSION}"
        )
    scene_levels = tuple(int(level) for level in checkpoint.get("scene_levels", ()))
    expected = tuple(range(FIRST_SCENE_LEVEL, num_levels + 1))
    if scene_levels != expected:
        raise ValueError(
            f"Checkpoint scene_levels={scene_levels} do not match the "
            f"{num_levels} feature channels; expected {expected}"
        )
    return scene_levels
