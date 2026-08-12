"""Validate canonical LEGO clustering artifacts."""

import argparse

import numpy as np

from lego.scene_graph.artifacts import load_clustering_artifacts


def validate_clustering_output(output_dir: str) -> bool:
    """Check the clustering schema, hierarchy, and label consistency."""
    print(f"Validating clustering output: {output_dir}")
    try:
        artifacts = load_clustering_artifacts(output_dir)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        print(f"Validation failed: {exc}")
        return False

    labels = artifacts.label_matrix
    tree = artifacts.cluster_tree
    tree_ids = set(tree)
    label_ids = set(int(value) for value in labels[labels >= 0])

    missing_nodes = label_ids - tree_ids
    if missing_nodes:
        print(f"Validation failed: label IDs absent from tree: {sorted(missing_nodes)[:10]}")
        return False

    nodes_without_labels = tree_ids - {0} - label_ids
    if nodes_without_labels:
        print(
            "Validation failed: non-root tree nodes absent from labels: "
            f"{sorted(nodes_without_labels)[:10]}"
        )
        return False

    parent_of: dict[int, int] = {}
    for parent_id, node in tree.items():
        parent_level = int(node["scene_level"])
        children = node["children"]
        if len(children) == 1:
            print(f"Validation failed: node {parent_id} has a single child")
            return False

        for child_id in children:
            if child_id in parent_of:
                print(f"Validation failed: node {child_id} has multiple parents")
                return False
            parent_of[child_id] = parent_id
            child_level = int(tree[child_id]["scene_level"])
            if child_level <= parent_level:
                print(
                    f"Validation failed: edge {parent_id}->{child_id} does not "
                    f"advance scene level ({parent_level}->{child_level})"
                )
                return False

            child_points = artifacts.labels_at(child_level) == child_id
            if not np.any(child_points):
                print(f"Validation failed: node {child_id} has no points at birth")
                return False
            if parent_id != 0:
                parent_points = artifacts.labels_at(child_level - 1) == parent_id
                if np.any(child_points & ~parent_points):
                    print(
                        f"Validation failed: child {child_id} contains points "
                        f"outside parent {parent_id}"
                    )
                    return False

    orphan_nodes = tree_ids - {0} - set(parent_of)
    if orphan_nodes:
        print(f"Validation failed: orphan tree nodes: {sorted(orphan_nodes)[:10]}")
        return False

    print("Schema version: 2")
    print(f"Splats: {labels.shape[0]}")
    print(f"Scene levels: {artifacts.scene_levels}")
    print(f"Tree nodes: {len(tree)} (including the level-0 root)")
    for scene_level in artifacts.scene_levels:
        level_labels = artifacts.labels_at(scene_level)
        cluster_count = np.unique(level_labels[level_labels >= 0]).size
        noise_count = int(np.count_nonzero(level_labels < 0))
        print(
            f"Scene level {scene_level}: {cluster_count} clusters, "
            f"{noise_count} unassigned splats"
        )
    print("Clustering output is valid")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory containing label_matrix.npz and cluster_tree.json",
    )
    args = parser.parse_args()
    raise SystemExit(0 if validate_clustering_output(args.output_dir) else 1)


if __name__ == "__main__":
    main()
