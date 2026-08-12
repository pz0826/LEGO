"""Typed intra-object and spatial relations derived from a LEGO cluster tree."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from lego.scene_graph.artifacts import ClusteringArtifacts, load_clustering_artifacts


RELATION_GRAPH_SCHEMA_VERSION = 3


@dataclass(frozen=True)
class RelationGraph:
    node_ids: np.ndarray
    parent_ids: np.ndarray
    scene_levels: np.ndarray
    object_root_ids: np.ndarray
    spatial_edge_src: np.ndarray
    spatial_edge_dst: np.ndarray
    spatial_edge_distance: np.ndarray
    scene_scale: float
    voxel_size: float
    contact_distance: float
    neighbor_k: int = 64
    max_object_neighbors: int = 16
    external_edge_src: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int32)
    )
    external_edge_dst: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int32)
    )
    external_edge_distance: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float32)
    )

    def __post_init__(self) -> None:
        _validate_relation_graph(self)

    @property
    def node_to_index(self) -> dict[int, int]:
        return {int(node_id): index for index, node_id in enumerate(self.node_ids)}

    @property
    def node_to_object(self) -> dict[int, int]:
        return {
            int(node_id): int(object_id)
            for node_id, object_id in zip(self.node_ids, self.object_root_ids)
        }

    @property
    def object_ids(self) -> tuple[int, ...]:
        return tuple(int(value) for value in np.unique(self.object_root_ids))

    def nodes_in_object(self, object_id: int) -> np.ndarray:
        return self.node_ids[self.object_root_ids == int(object_id)]

    def spatial_neighbors(self, object_id: int, include_self: bool = True) -> set[int]:
        object_id = int(object_id)
        neighbors = {object_id} if include_self else set()
        neighbors.update(
            int(dst)
            for src, dst in zip(self.spatial_edge_src, self.spatial_edge_dst)
            if int(src) == object_id
        )
        neighbors.update(
            int(src)
            for src, dst in zip(self.spatial_edge_src, self.spatial_edge_dst)
            if int(dst) == object_id
        )
        return neighbors

    def spatial_score(self, source_object: int, target_object: int) -> float:
        if int(source_object) == int(target_object):
            return 1.0
        low, high = sorted((int(source_object), int(target_object)))
        for src, dst, distance in zip(
            self.spatial_edge_src,
            self.spatial_edge_dst,
            self.spatial_edge_distance,
        ):
            if int(src) == low and int(dst) == high:
                scale = max(self.contact_distance, np.finfo(np.float32).eps)
                return float(np.exp(-float(distance) / scale))
        return 0.0


def _validate_relation_graph(graph: RelationGraph) -> None:
    arrays = (graph.node_ids, graph.parent_ids, graph.scene_levels, graph.object_root_ids)
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("relation graph node arrays must be one-dimensional")
    if len({len(array) for array in arrays}) != 1:
        raise ValueError("relation graph node arrays must have equal lengths")
    if len(np.unique(graph.node_ids)) != len(graph.node_ids):
        raise ValueError("relation graph node IDs must be unique")
    if np.any(graph.node_ids == 0) or np.any(graph.scene_levels < 1):
        raise ValueError("relation graph stores non-root scene nodes only")
    if not (
        graph.spatial_edge_src.shape
        == graph.spatial_edge_dst.shape
        == graph.spatial_edge_distance.shape
    ):
        raise ValueError("spatial edge arrays must have equal shapes")
    if not (
        graph.external_edge_src.shape
        == graph.external_edge_dst.shape
        == graph.external_edge_distance.shape
    ):
        raise ValueError("external edge arrays must have equal shapes")
    if np.any(graph.spatial_edge_src >= graph.spatial_edge_dst):
        raise ValueError("spatial object edges must be canonical undirected pairs")
    object_ids = set(int(value) for value in graph.object_root_ids)
    edge_ids = set(int(value) for value in graph.spatial_edge_src) | set(
        int(value) for value in graph.spatial_edge_dst
    )
    if not edge_ids <= object_ids:
        raise ValueError("spatial edges reference unknown object roots")
    if np.any(graph.external_edge_src >= graph.external_edge_dst):
        raise ValueError("external node edges must be canonical undirected pairs")
    node_ids = set(int(value) for value in graph.node_ids)
    external_ids = set(int(value) for value in graph.external_edge_src) | set(
        int(value) for value in graph.external_edge_dst
    )
    if not external_ids <= node_ids:
        raise ValueError("external edges reference unknown graph nodes")
    node_to_object = graph.node_to_object
    if any(
        node_to_object[int(src)] == node_to_object[int(dst)]
        for src, dst in zip(graph.external_edge_src, graph.external_edge_dst)
    ):
        raise ValueError("external edges must connect different object subtrees")
    if graph.scene_scale <= 0 or graph.voxel_size <= 0 or graph.contact_distance <= 0:
        raise ValueError("relation graph geometric scales must be positive")
    if graph.neighbor_k < 1 or graph.max_object_neighbors < 0:
        raise ValueError("relation graph neighbor limits are invalid")


def _tree_metadata(
    artifacts: ClusteringArtifacts,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tree = artifacts.cluster_tree
    parent_of = {
        int(child): int(parent)
        for parent, node in tree.items()
        for child in node["children"]
    }
    node_to_object: dict[int, int] = {}
    for object_root in tree[0]["children"]:
        stack = [int(object_root)]
        while stack:
            node_id = stack.pop()
            if node_id in node_to_object:
                raise ValueError(f"cluster node {node_id} belongs to multiple object subtrees")
            node_to_object[node_id] = int(object_root)
            stack.extend(int(child) for child in tree[node_id]["children"])

    node_ids = np.asarray(sorted(node_id for node_id in tree if node_id != 0), dtype=np.int32)
    if set(int(value) for value in node_ids) != set(node_to_object):
        raise ValueError("cluster tree contains nodes outside the level-1 object subtrees")
    parent_ids = np.asarray([parent_of[int(node_id)] for node_id in node_ids], dtype=np.int32)
    scene_levels = np.asarray(
        [int(tree[int(node_id)]["scene_level"]) for node_id in node_ids], dtype=np.int32
    )
    object_root_ids = np.asarray(
        [node_to_object[int(node_id)] for node_id in node_ids], dtype=np.int32
    )
    return node_ids, parent_ids, scene_levels, object_root_ids


def _update_pair_distances(
    pair_distances: dict[tuple[int, int], float],
    source_objects: np.ndarray,
    neighbor_objects: np.ndarray,
    neighbor_distances: np.ndarray,
) -> None:
    valid = (neighbor_objects >= 0) & (source_objects != neighbor_objects)
    if not np.any(valid):
        return
    source = source_objects[valid].astype(np.int64, copy=False)
    target = neighbor_objects[valid].astype(np.int64, copy=False)
    distances = neighbor_distances[valid]
    low = np.minimum(source, target)
    high = np.maximum(source, target)
    pairs = np.column_stack((low, high))
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    pairs = pairs[order]
    distances = distances[order]
    starts = np.r_[0, np.flatnonzero(np.any(pairs[1:] != pairs[:-1], axis=1)) + 1]
    minimums = np.minimum.reduceat(distances, starts)
    for pair, distance in zip(pairs[starts], minimums):
        key = (int(pair[0]), int(pair[1]))
        pair_distances[key] = min(pair_distances.get(key, np.inf), float(distance))


def _build_spatial_object_edges(
    means: np.ndarray,
    finest_labels: np.ndarray,
    node_to_object: dict[int, int],
    voxel_size: float,
    contact_distance: float,
    neighbor_k: int,
    max_object_neighbors: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    valid = np.isfinite(means).all(axis=1) & (finest_labels >= 0)
    valid_labels = finest_labels[valid].astype(np.int64, copy=False)
    valid_means = means[valid]
    max_node_id = max(node_to_object, default=0)
    node_object_lookup = np.full(max_node_id + 1, -1, dtype=np.int32)
    for node_id, object_id in node_to_object.items():
        node_object_lookup[node_id] = object_id
    known = valid_labels <= max_node_id
    valid_labels = valid_labels[known]
    valid_means = valid_means[known]
    point_objects = node_object_lookup[valid_labels]
    known = point_objects >= 0
    point_objects = point_objects[known]
    valid_means = valid_means[known]
    if len(valid_means) == 0:
        raise ValueError("no labeled Gaussian centers are available for relation graph construction")

    quantized = np.floor(valid_means / voxel_size).astype(np.int64)
    voxel_keys = np.column_stack((point_objects.astype(np.int64), quantized))
    unique_keys = np.unique(voxel_keys, axis=0)
    sampled_objects = unique_keys[:, 0].astype(np.int32)
    sampled_points = (unique_keys[:, 1:].astype(np.float32) + 0.5) * voxel_size

    tree = cKDTree(sampled_points)
    k = min(max(2, int(neighbor_k) + 1), len(sampled_points))
    pair_distances: dict[tuple[int, int], float] = {}
    chunk_size = 50_000
    for start in range(0, len(sampled_points), chunk_size):
        stop = min(start + chunk_size, len(sampled_points))
        distances, indices = tree.query(
            sampled_points[start:stop],
            k=k,
            distance_upper_bound=contact_distance,
            workers=-1,
        )
        if distances.ndim == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        valid_neighbor = indices < len(sampled_points)
        neighbor_objects = np.full(indices.shape, -1, dtype=np.int32)
        neighbor_objects[valid_neighbor] = sampled_objects[indices[valid_neighbor]]
        source_objects = np.broadcast_to(
            sampled_objects[start:stop, None], neighbor_objects.shape
        )
        _update_pair_distances(
            pair_distances,
            source_objects,
            neighbor_objects,
            distances,
        )

    if max_object_neighbors > 0 and pair_distances:
        by_object: dict[int, list[tuple[float, tuple[int, int]]]] = {}
        for pair, distance in pair_distances.items():
            by_object.setdefault(pair[0], []).append((distance, pair))
            by_object.setdefault(pair[1], []).append((distance, pair))
        kept_pairs: set[tuple[int, int]] = set()
        for entries in by_object.values():
            entries.sort(key=lambda item: (item[0], item[1]))
            kept_pairs.update(pair for _, pair in entries[:max_object_neighbors])
        pair_distances = {pair: pair_distances[pair] for pair in kept_pairs}

    ordered = sorted(pair_distances.items())
    edge_src = np.asarray([pair[0] for pair, _ in ordered], dtype=np.int32)
    edge_dst = np.asarray([pair[1] for pair, _ in ordered], dtype=np.int32)
    edge_distance = np.asarray([distance for _, distance in ordered], dtype=np.float32)
    return edge_src, edge_dst, edge_distance, len(sampled_points)


def _ritter_sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    if len(points) == 1:
        return points[0].astype(np.float32, copy=True), 0.0
    first = points[0]
    second = points[np.linalg.norm(points - first, axis=1).argmax()]
    center = ((first + second) * 0.5).astype(np.float64)
    radius = float(np.linalg.norm(first - second) * 0.5)
    for point in points:
        distance = float(np.linalg.norm(point - center))
        if distance > radius + 1e-10:
            new_radius = (radius + distance) * 0.5
            center += ((distance - radius) / (2.0 * distance)) * (point - center)
            radius = new_radius
    return center.astype(np.float32), radius


def _build_external_node_edges(
    means: np.ndarray,
    artifacts: ClusteringArtifacts,
    node_ids: np.ndarray,
    scene_levels: np.ndarray,
    object_root_ids: np.ndarray,
    contact_distance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    level_to_index = {
        int(scene_level): index
        for index, scene_level in enumerate(artifacts.scene_levels)
    }
    centers = np.full((len(node_ids), 3), np.nan, dtype=np.float32)
    radii = np.zeros(len(node_ids), dtype=np.float32)
    labels_by_level = {
        scene_level: artifacts.label_matrix[:, level_index]
        for scene_level, level_index in level_to_index.items()
    }
    for index, (node_id, scene_level) in enumerate(zip(node_ids, scene_levels)):
        labels = labels_by_level[int(scene_level)]
        points = means[labels == int(node_id)]
        if len(points):
            centers[index], radii[index] = _ritter_sphere(points)

    valid = np.isfinite(centers).all(axis=1)
    differences = centers[:, None, :] - centers[None, :, :]
    center_distances = np.linalg.norm(differences, axis=2)
    surface_distances = center_distances - radii[:, None] - radii[None, :]
    cross_object = object_root_ids[:, None] != object_root_ids[None, :]
    connected = (surface_distances < contact_distance) & cross_object
    connected &= valid[:, None] & valid[None, :]
    source_index, target_index = np.nonzero(np.triu(connected, k=1))
    return (
        node_ids[source_index].astype(np.int32, copy=False),
        node_ids[target_index].astype(np.int32, copy=False),
        np.maximum(surface_distances[source_index, target_index], 0.0).astype(
            np.float32, copy=False
        ),
    )


def build_relation_graph(
    means: np.ndarray,
    artifacts: ClusteringArtifacts,
    voxel_size_ratio: float = 0.005,
    contact_distance_ratio: float = 0.02,
    neighbor_k: int = 64,
    max_object_neighbors: int = 16,
) -> RelationGraph:
    if means.ndim != 2 or means.shape[1] != 3:
        raise ValueError(f"means must have shape [N, 3], got {means.shape}")
    if len(means) != len(artifacts.label_matrix):
        raise ValueError("Gaussian centers and label matrix have different lengths")
    if voxel_size_ratio <= 0 or contact_distance_ratio <= 0:
        raise ValueError("graph distance ratios must be positive")

    node_ids, parent_ids, scene_levels, object_root_ids = _tree_metadata(artifacts)
    node_to_object = {
        int(node_id): int(object_id)
        for node_id, object_id in zip(node_ids, object_root_ids)
    }
    lower = np.percentile(means, 0.5, axis=0)
    upper = np.percentile(means, 99.5, axis=0)
    scene_scale = float(np.linalg.norm(upper - lower))
    if not np.isfinite(scene_scale) or scene_scale <= 0:
        raise ValueError("could not derive a positive scene scale from Gaussian centers")
    voxel_size = scene_scale * voxel_size_ratio
    contact_distance = scene_scale * contact_distance_ratio
    edge_src, edge_dst, edge_distance, sampled_count = _build_spatial_object_edges(
        means=means,
        finest_labels=artifacts.label_matrix[:, -1],
        node_to_object=node_to_object,
        voxel_size=voxel_size,
        contact_distance=contact_distance,
        neighbor_k=neighbor_k,
        max_object_neighbors=max_object_neighbors,
    )
    external_src, external_dst, external_distance = _build_external_node_edges(
        means=means,
        artifacts=artifacts,
        node_ids=node_ids,
        scene_levels=scene_levels,
        object_root_ids=object_root_ids,
        contact_distance=contact_distance,
    )
    graph = RelationGraph(
        node_ids=node_ids,
        parent_ids=parent_ids,
        scene_levels=scene_levels,
        object_root_ids=object_root_ids,
        spatial_edge_src=edge_src,
        spatial_edge_dst=edge_dst,
        spatial_edge_distance=edge_distance,
        scene_scale=scene_scale,
        voxel_size=voxel_size,
        contact_distance=contact_distance,
        neighbor_k=int(neighbor_k),
        max_object_neighbors=int(max_object_neighbors),
        external_edge_src=external_src,
        external_edge_dst=external_dst,
        external_edge_distance=external_distance,
    )
    print(
        "[RelationGraph] "
        f"{len(graph.node_ids)} nodes, {len(graph.object_ids)} objects, "
        f"{len(graph.spatial_edge_src)} spatial object edges, "
        f"{len(graph.external_edge_src)} external node edges, "
        f"{sampled_count} labeled voxels"
    )
    print(
        "[RelationGraph] "
        f"scene_scale={scene_scale:.6f}, voxel_size={voxel_size:.6f}, "
        f"contact_distance={contact_distance:.6f}"
    )
    return graph


def save_relation_graph(path: str | Path, graph: RelationGraph) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema_version=np.int32(RELATION_GRAPH_SCHEMA_VERSION),
        node_ids=graph.node_ids,
        parent_ids=graph.parent_ids,
        scene_levels=graph.scene_levels,
        object_root_ids=graph.object_root_ids,
        spatial_edge_src=graph.spatial_edge_src,
        spatial_edge_dst=graph.spatial_edge_dst,
        spatial_edge_distance=graph.spatial_edge_distance,
        scene_scale=np.float64(graph.scene_scale),
        voxel_size=np.float64(graph.voxel_size),
        contact_distance=np.float64(graph.contact_distance),
        neighbor_k=np.int32(graph.neighbor_k),
        max_object_neighbors=np.int32(graph.max_object_neighbors),
        external_edge_src=graph.external_edge_src,
        external_edge_dst=graph.external_edge_dst,
        external_edge_distance=graph.external_edge_distance,
    )
    return path


def load_relation_graph(path: str | Path) -> RelationGraph:
    path = Path(path)
    with np.load(path) as data:
        schema_version = int(data["schema_version"])
        if schema_version != RELATION_GRAPH_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported relation graph schema {schema_version}; "
                f"expected {RELATION_GRAPH_SCHEMA_VERSION}"
            )
        return RelationGraph(
            node_ids=data["node_ids"].astype(np.int32),
            parent_ids=data["parent_ids"].astype(np.int32),
            scene_levels=data["scene_levels"].astype(np.int32),
            object_root_ids=data["object_root_ids"].astype(np.int32),
            spatial_edge_src=data["spatial_edge_src"].astype(np.int32),
            spatial_edge_dst=data["spatial_edge_dst"].astype(np.int32),
            spatial_edge_distance=data["spatial_edge_distance"].astype(np.float32),
            scene_scale=float(data["scene_scale"]),
            voxel_size=float(data["voxel_size"]),
            contact_distance=float(data["contact_distance"]),
            neighbor_k=int(data["neighbor_k"]),
            max_object_neighbors=int(data["max_object_neighbors"]),
            external_edge_src=data["external_edge_src"].astype(np.int32),
            external_edge_dst=data["external_edge_dst"].astype(np.int32),
            external_edge_distance=data["external_edge_distance"].astype(np.float32),
        )


def relation_graph_matches_config(
    graph: RelationGraph,
    *,
    voxel_size_ratio: float,
    contact_distance_ratio: float,
    neighbor_k: int,
    max_object_neighbors: int,
) -> bool:
    """Return whether a cached graph was built with the requested parameters."""
    return (
        np.isclose(graph.voxel_size / graph.scene_scale, voxel_size_ratio)
        and np.isclose(
            graph.contact_distance / graph.scene_scale,
            contact_distance_ratio,
        )
        and graph.neighbor_k == int(neighbor_k)
        and graph.max_object_neighbors == int(max_object_neighbors)
    )


def validate_relation_graph_artifacts(
    graph: RelationGraph,
    artifacts: ClusteringArtifacts,
) -> None:
    node_ids, parent_ids, scene_levels, object_root_ids = _tree_metadata(artifacts)
    expected = (node_ids, parent_ids, scene_levels, object_root_ids)
    actual = (
        graph.node_ids,
        graph.parent_ids,
        graph.scene_levels,
        graph.object_root_ids,
    )
    names = ("node_ids", "parent_ids", "scene_levels", "object_root_ids")
    for name, actual_array, expected_array in zip(names, actual, expected):
        if not np.array_equal(actual_array, expected_array):
            raise ValueError(f"relation graph {name} do not match clustering artifacts")


def _load_means(checkpoint_path: str | Path) -> np.ndarray:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    try:
        return checkpoint["splats"]["means"].detach().float().cpu().numpy()
    finally:
        del checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, help="Hierarchical Gaussian checkpoint.")
    parser.add_argument("--clustering-dir", required=True, help="Clustering artifact directory.")
    parser.add_argument("--output", required=True, help="Output relation-graph file.")
    parser.add_argument("--voxel-size-ratio", type=float, default=0.005, help="Contact voxel size relative to scene extent.")
    parser.add_argument("--contact-distance-ratio", type=float, default=0.02, help="Contact distance relative to object size.")
    parser.add_argument("--neighbor-k", type=int, default=64, help="Nearest neighbors used for contact tests.")
    parser.add_argument("--max-object-neighbors", type=int, default=16, help="Maximum external neighbors per object.")
    args = parser.parse_args()

    artifacts = load_clustering_artifacts(args.clustering_dir)
    graph = build_relation_graph(
        means=_load_means(args.ckpt),
        artifacts=artifacts,
        voxel_size_ratio=args.voxel_size_ratio,
        contact_distance_ratio=args.contact_distance_ratio,
        neighbor_k=args.neighbor_k,
        max_object_neighbors=args.max_object_neighbors,
    )
    output = save_relation_graph(args.output, graph)
    print(f"Saved relation graph: {output}")


if __name__ == "__main__":
    main()
