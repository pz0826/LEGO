"""Versioned clustering artifacts with canonical scene-level numbering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lego.levels import FIRST_SCENE_LEVEL, ROOT_SCENE_LEVEL, labels_at_scene_level


CLUSTERING_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class ClusteringArtifacts:
    label_matrix: np.ndarray
    scene_levels: tuple[int, ...]
    cluster_tree: dict[int, dict[str, Any]]

    @property
    def max_scene_level(self) -> int:
        return self.scene_levels[-1]

    @property
    def cluster_to_scene_level(self) -> dict[int, int]:
        return {
            cluster_id: int(node["scene_level"])
            for cluster_id, node in self.cluster_tree.items()
            if cluster_id != 0
        }

    def labels_at(self, scene_level: int) -> np.ndarray:
        if scene_level not in self.scene_levels:
            raise ValueError(
                f"scene_level={scene_level} is not stored; available levels: {self.scene_levels}"
            )
        return labels_at_scene_level(self.label_matrix, scene_level)


def _validate_artifacts(artifacts: ClusteringArtifacts) -> None:
    labels = artifacts.label_matrix
    scene_levels = artifacts.scene_levels
    tree = artifacts.cluster_tree

    if labels.ndim != 2:
        raise ValueError(f"label_matrix must be 2D, got shape {labels.shape}")
    expected_levels = tuple(range(FIRST_SCENE_LEVEL, labels.shape[1] + 1))
    if scene_levels != expected_levels:
        raise ValueError(
            f"scene_levels must be contiguous and start at 1; got {scene_levels}, "
            f"expected {expected_levels}"
        )
    if 0 not in tree or int(tree[0].get("scene_level", -1)) != ROOT_SCENE_LEVEL:
        raise ValueError("cluster tree must contain root node 0 at scene_level 0")

    tree_ids = set(tree)
    for cluster_id, node in tree.items():
        scene_level = int(node["scene_level"])
        if cluster_id != 0 and scene_level not in scene_levels:
            raise ValueError(
                f"cluster {cluster_id} has invalid scene_level={scene_level}; "
                f"available levels: {scene_levels}"
            )
        missing_children = set(int(child) for child in node.get("children", [])) - tree_ids
        if missing_children:
            raise ValueError(f"cluster {cluster_id} references missing children {missing_children}")


def save_clustering_artifacts(
    output_dir: str | Path,
    label_matrix: np.ndarray,
    cluster_tree: dict[int, dict[str, Any]],
) -> ClusteringArtifacts:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scene_levels = tuple(range(FIRST_SCENE_LEVEL, label_matrix.shape[1] + 1))
    artifacts = ClusteringArtifacts(label_matrix, scene_levels, cluster_tree)
    _validate_artifacts(artifacts)

    np.savez_compressed(
        output_dir / "label_matrix.npz",
        schema_version=np.int32(CLUSTERING_SCHEMA_VERSION),
        label_matrix=label_matrix,
        scene_levels=np.asarray(scene_levels, dtype=np.int32),
    )
    payload = {
        "schema_version": CLUSTERING_SCHEMA_VERSION,
        "root_id": 0,
        "nodes": {
            str(cluster_id): {
                "scene_level": int(node["scene_level"]),
                "children": [int(child) for child in node.get("children", [])],
            }
            for cluster_id, node in cluster_tree.items()
        },
    }
    (output_dir / "cluster_tree.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return artifacts


def load_clustering_artifacts(clustering_dir: str | Path) -> ClusteringArtifacts:
    clustering_dir = Path(clustering_dir)
    label_path = clustering_dir / "label_matrix.npz"
    tree_path = clustering_dir / "cluster_tree.json"
    if not label_path.is_file():
        raise FileNotFoundError(f"Label matrix not found: {label_path}")
    if not tree_path.is_file():
        raise FileNotFoundError(f"Cluster tree not found: {tree_path}")

    with np.load(label_path) as data:
        schema_version = int(data["schema_version"])
        if schema_version != CLUSTERING_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported label schema {schema_version}; expected {CLUSTERING_SCHEMA_VERSION}"
            )
        label_matrix = data["label_matrix"]
        scene_levels = tuple(int(level) for level in data["scene_levels"])

    payload = json.loads(tree_path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", -1)) != CLUSTERING_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported tree schema {payload.get('schema_version')}; "
            f"expected {CLUSTERING_SCHEMA_VERSION}"
        )
    tree = {
        int(cluster_id): {
            "scene_level": int(node["scene_level"]),
            "children": [int(child) for child in node.get("children", [])],
        }
        for cluster_id, node in payload["nodes"].items()
    }
    if int(payload.get("root_id", -1)) != 0:
        raise ValueError("cluster tree root_id must be 0")

    artifacts = ClusteringArtifacts(label_matrix, scene_levels, tree)
    _validate_artifacts(artifacts)
    return artifacts
