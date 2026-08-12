#!/usr/bin/env python3
"""
CoR (Chain of Reasoning) Benchmark Evaluation Script

This script evaluates hierarchical feature GS models using the LLM-assisted
Chain-of-Reasoning search pipeline on labeled datasets.

Pipeline:
1. Load trained model, clustering data, and build scene graph
2. For each evaluation frame:
   a. Load GT annotations (text prompts, bboxes, polygon masks)
   b. For each query prompt:
      - Use LLM to parse the query into a search chain
      - Execute chain-of-reasoning search on the scene graph
      - Render mask from the best result cluster
      - Extract peak point for grounding
      - Compute metrics against GT
3. Output per-frame and aggregate metrics with visualizations

Usage:
    python eval_cor.py --data_dir data/lerf --results_dir results/lerf
    python eval_cor.py --data_dir data/mipnerf360 --results_dir results/mipnerf360
"""

import os
import sys
import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from lego.data.colmap_direct import Parser
from lego.scene_graph.artifacts import load_clustering_artifacts
from lego.scene_graph.relation_graph import (
    build_relation_graph,
    load_relation_graph,
    relation_graph_matches_config,
    save_relation_graph,
    validate_relation_graph_artifacts,
)
from lego.semantics.clip import load_openclip_model
from lego.semantics.search import (
    compute_cluster_bounding_spheres,
    build_scene_graph,
    load_llm_config,
    parse_query_chain,
    parse_query_plan,
    QueryPlan,
    load_query_plan_cache,
    save_query_plan_cache,
    search_scene_graph,
    search_typed_scene_graph,
    select_typed_search_results,
)

from benchmarks.LERF.eval_lerf import (
    print_green,
    print_cyan,
    print_yellow,
    load_lerf_gt,
    load_model,
    find_latest_hiera_checkpoint,
    find_image_index,
    encode_text_query,
    render_cluster_mask,
    render_similarity_map,
    smooth_similarity_map,
    find_peak_point,
    compute_iou,
    check_point_in_bbox,
    compute_cluster_similarities,
)


def load_clustering_data_full(
    clustering_dir: str,
    device: str = "cuda",
) -> Tuple[Optional[np.ndarray], Optional[dict], Optional[torch.Tensor], Optional[List[int]]]:
    """
    Load full clustering data including cluster_tree (needed for scene graph).

    Returns:
        label_matrix, cluster_tree, cluster_features, cluster_ids
    """
    try:
        artifacts = load_clustering_artifacts(clustering_dir)
        label_matrix = artifacts.label_matrix
        cluster_tree = artifacts.cluster_tree
        print(f"  Loaded label_matrix: {label_matrix.shape}")
        print(f"  Loaded cluster_tree: {len(cluster_tree)} nodes")
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        print(f"  Warning: could not load clustering artifacts: {exc}")
        return None, None, None, None

    cluster_features_path = os.path.join(clustering_dir, "cluster_features_CLIP.npz")
    if os.path.exists(cluster_features_path):
        data = np.load(cluster_features_path)
        cluster_features = torch.from_numpy(data['cluster_features']).to(device)
        cluster_ids = data['cluster_ids'].tolist()
        print(f"  Loaded cluster_features (CLIP): {cluster_features.shape}")
    else:
        print("  Warning: cluster_features_CLIP.npz not found")
        return label_matrix, cluster_tree, None, None

    return label_matrix, cluster_tree, cluster_features, cluster_ids


def build_scene_graph_for_eval(
    splats: Dict[str, torch.Tensor],
    label_matrix: np.ndarray,
    cluster_tree: dict,
    distance_threshold: float = 0.2,
) -> Tuple[np.ndarray, List[int], Dict[int, int]]:
    """
    Build scene graph from model data.

    Returns:
        adjacency_matrix, scene_graph_cluster_list, cluster_to_scene_level
    """
    cluster_to_scene_level = {}
    for node_id, node_info in cluster_tree.items():
        if node_id == 0:
            continue
        cluster_to_scene_level[node_id] = node_info['scene_level']

    means_np = splats["means"].cpu().numpy()
    label_matrix_np = label_matrix if isinstance(label_matrix, np.ndarray) else label_matrix.cpu().numpy()
    all_cluster_ids = list(cluster_to_scene_level.keys())

    cluster_infos = compute_cluster_bounding_spheres(
        means=means_np,
        label_matrix=label_matrix_np,
        cluster_ids=all_cluster_ids,
        cluster_to_scene_level=cluster_to_scene_level,
    )
    print(f"  Computed bounding spheres for {len(cluster_infos)} clusters")

    adjacency_matrix, scene_graph_cluster_list = build_scene_graph(
        cluster_infos=cluster_infos,
        distance_threshold=distance_threshold,
    )

    return adjacency_matrix, scene_graph_cluster_list, cluster_to_scene_level


def load_or_build_relation_graph_for_eval(
    splats: Dict[str, torch.Tensor],
    clustering_dir: str,
    voxel_size_ratio: float,
    contact_distance_ratio: float,
    neighbor_k: int,
    max_object_neighbors: int,
):
    graph_path = Path(clustering_dir) / "relation_graph.npz"
    artifacts = load_clustering_artifacts(clustering_dir)
    if graph_path.is_file():
        try:
            graph = load_relation_graph(graph_path)
            validate_relation_graph_artifacts(graph, artifacts)
        except (KeyError, TypeError, ValueError) as exc:
            print(f"  Rebuilding incompatible relation graph: {exc}")
        else:
            if relation_graph_matches_config(
                graph,
                voxel_size_ratio=voxel_size_ratio,
                contact_distance_ratio=contact_distance_ratio,
                neighbor_k=neighbor_k,
                max_object_neighbors=max_object_neighbors,
            ):
                print(f"  Loaded relation graph: {graph_path}")
                return graph
            print("  Rebuilding relation graph because graph parameters changed")
    graph = build_relation_graph(
        means=splats["means"].detach().float().cpu().numpy(),
        artifacts=artifacts,
        voxel_size_ratio=voxel_size_ratio,
        contact_distance_ratio=contact_distance_ratio,
        neighbor_k=neighbor_k,
        max_object_neighbors=max_object_neighbors,
    )
    save_relation_graph(graph_path, graph)
    print(f"  Built and saved relation graph: {graph_path}")
    return graph


@torch.no_grad()
def render_search_result_mask(
    splats: Dict[str, torch.Tensor],
    label_matrix: np.ndarray,
    cluster_id: int,
    cluster_to_scene_level: Dict[int, int],
    camtoworld: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    device: str = "cuda",
) -> np.ndarray:
    """Render binary mask for a single CoR search result cluster."""
    scene_level = cluster_to_scene_level.get(cluster_id, -1)
    if scene_level < 1 or scene_level > label_matrix.shape[1]:
        return np.zeros((height, width), dtype=bool)

    return render_cluster_mask(
        splats, label_matrix, [cluster_id], scene_level,
        camtoworld, K, width, height, device
    )


@torch.no_grad()
def render_search_result_similarity_map(
    splats: Dict[str, torch.Tensor],
    label_matrix: np.ndarray,
    cluster_id: int,
    cluster_to_scene_level: Dict[int, int],
    cluster_features: torch.Tensor,
    cluster_ids: List[int],
    text_features: torch.Tensor,
    camtoworld: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    device: str = "cuda",
) -> np.ndarray:
    """Render similarity map at the level of the result cluster."""
    scene_level = cluster_to_scene_level.get(cluster_id, -1)
    if scene_level < 1 or scene_level > label_matrix.shape[1]:
        return np.zeros((height, width), dtype=np.float32)

    cluster_sims = compute_cluster_similarities(
        label_matrix, cluster_features, cluster_ids,
        text_features, scene_level
    )

    sim_map = render_similarity_map(
        splats, label_matrix, cluster_sims,
        scene_level, camtoworld, K, width, height, device
    )
    return sim_map.cpu().numpy()


def save_cor_vis_result(
    rgb_img: np.ndarray,
    sim_map: np.ndarray,
    pred_mask: np.ndarray,
    pred_point: np.ndarray,
    gt_mask: np.ndarray,
    gt_bboxes: np.ndarray,
    search_chain: List[str],
    chain_result_str: str,
    output_dir: Path,
    frame_name: str,
    query: str,
):
    """Save CoR evaluation visualization."""
    output_dir.mkdir(exist_ok=True, parents=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Row 1: RGB + point/bbox, Similarity map, Predicted mask
    ax = axes[0, 0]
    ax.imshow(rgb_img)
    for box in gt_bboxes.reshape(-1, 4):
        x1, y1, x2, y2 = box
        rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                              fill=False, edgecolor='green', linewidth=2)
        ax.add_patch(rect)
    ax.scatter([pred_point[0]], [pred_point[1]], c='red', s=200, marker='x', linewidths=3)
    ax.set_title('Grounding')
    ax.axis('off')

    ax = axes[0, 1]
    ax.imshow(rgb_img)
    sim_norm = (sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8)
    sim_colored = plt.cm.turbo(sim_norm)[:, :, :3]
    overlay = (rgb_img / 255.0) * 0.3 + sim_colored * 0.7
    ax.imshow(overlay)
    ax.set_title('Similarity Map')
    ax.axis('off')

    axes[0, 2].imshow(pred_mask, cmap='gray')
    axes[0, 2].set_title('Predicted Mask')
    axes[0, 2].axis('off')

    # Row 2: GT mask, Overlap, Segmentation result
    axes[1, 0].imshow(gt_mask, cmap='gray')
    axes[1, 0].set_title('GT Mask')
    axes[1, 0].axis('off')

    overlay_img = rgb_img.copy().astype(float) / 255.0
    tp = pred_mask & gt_mask
    fp = pred_mask & ~gt_mask
    fn = ~pred_mask & gt_mask
    overlay_img[tp] = [0, 1, 0]
    overlay_img[fp] = [1, 0, 0]
    overlay_img[fn] = [0, 0, 1]
    axes[1, 1].imshow(overlay_img)
    axes[1, 1].set_title('Overlap (G=TP, R=FP, B=FN)')
    axes[1, 1].axis('off')

    composite = np.zeros_like(rgb_img, dtype=float)
    mask_show = pred_mask.astype(bool)
    composite[~mask_show] = (rgb_img[~mask_show] / 255.0) * 0.4
    composite[mask_show] = sim_colored[mask_show]
    axes[1, 2].imshow(composite)
    axes[1, 2].set_title('Segmentation Result')
    axes[1, 2].axis('off')

    chain_str = " -> ".join(search_chain)
    plt.suptitle(f'{frame_name}: "{query}"\nCoR chain: {chain_str}\n{chain_result_str}', fontsize=12)
    plt.tight_layout()

    safe_query = query.replace(' ', '_').replace('/', '_')[:30]
    save_path = output_dir / f'{frame_name}_{safe_query}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    mask_path = output_dir / f'{frame_name}_{safe_query}_mask.png'
    cv2.imwrite(str(mask_path), (pred_mask * 255).astype(np.uint8))


def evaluate_scene(
    scene_name: str,
    results_dir: str,
    lerf_label_dir: str,
    lerf_data_dir: str,
    llm_config: Dict,
    factor: int = 4,
    device: str = "cuda",
    do_save_vis: bool = False,
    vis_output_dir: str = None,
    graph_distance_threshold: float = 0.2,
    top_k_chains: int = 50,
    cor_thresh_ratio: float = 0.9,
    graph_mode: str = "typed",
    graph_config: Optional[Dict] = None,
    search_config: Optional[Dict] = None,
    query_plan_cache: Optional[dict[str, QueryPlan]] = None,
    query_plan_cache_path: Optional[Path] = None,
    data_scene_name: Optional[str] = None,
    object_consistent_results: bool = False,
) -> Optional[Dict]:
    """
    Evaluate a single scene using CoR pipeline.

    Returns:
        Dict with 'iou_list', 'acc_list' for all queries, or None on failure
    """
    print(f"\n{'='*60}")
    print_cyan(f"Evaluating scene: {scene_name}")
    print(f"{'='*60}")

    scene_result_dir = os.path.join(results_dir, scene_name)
    ckpt_dir = os.path.join(scene_result_dir, "ckpts")
    clustering_dir = os.path.join(scene_result_dir, "clustering")
    label_dir = os.path.join(lerf_label_dir, scene_name)
    data_dir = os.path.join(lerf_data_dir, data_scene_name or scene_name)

    for path, name in [(ckpt_dir, "Checkpoint"), (label_dir, "Label"), (data_dir, "Data")]:
        if not os.path.exists(path):
            print_yellow(f"  Warning: {name} directory not found: {path}")
            return None

    ckpt_path = find_latest_hiera_checkpoint(ckpt_dir)
    if ckpt_path is None:
        print_yellow("  Warning: No hierarchical feature checkpoint found")
        return None
    print(f"  Using checkpoint: {os.path.basename(ckpt_path)}")

    try:
        splats = load_model(ckpt_path, device)
    except Exception as e:
        print_yellow(f"  Warning: Failed to load model: {e}")
        return None

    label_matrix, cluster_tree, cluster_features, cluster_ids = load_clustering_data_full(
        clustering_dir, device
    )
    if label_matrix is None or cluster_tree is None or cluster_features is None:
        print_yellow("  Warning: Failed to load full clustering data (need label_matrix + cluster_tree + cluster_features)")
        return None

    cluster_to_scene_level = {
        int(node_id): int(node["scene_level"])
        for node_id, node in cluster_tree.items()
        if int(node_id) != 0
    }
    adjacency_matrix = None
    scene_graph_cluster_list = None
    relation_graph = None
    graph_config = graph_config or {}
    search_config = search_config or {}
    query_plan_cache = query_plan_cache if query_plan_cache is not None else {}
    if graph_mode == "flat":
        print("  Building legacy flat scene graph...")
        adjacency_matrix, scene_graph_cluster_list, cluster_to_scene_level = build_scene_graph_for_eval(
            splats, label_matrix, cluster_tree, graph_distance_threshold
        )
        print(
            f"  Flat graph: {len(scene_graph_cluster_list)} nodes, "
            f"{adjacency_matrix.sum() // 2} edges"
        )
    elif graph_mode == "typed":
        relation_graph = load_or_build_relation_graph_for_eval(
            splats=splats,
            clustering_dir=clustering_dir,
            voxel_size_ratio=float(graph_config.get("voxel_size_ratio", 0.005)),
            contact_distance_ratio=float(graph_config.get("contact_distance_ratio", 0.02)),
            neighbor_k=int(graph_config.get("neighbor_k", 64)),
            max_object_neighbors=int(graph_config.get("max_object_neighbors", 16)),
        )
        print(
            f"  Typed graph: {len(relation_graph.node_ids)} nodes, "
            f"{len(relation_graph.object_ids)} objects, "
            f"{len(relation_graph.spatial_edge_src)} spatial edges"
            f", {len(relation_graph.external_edge_src)} external node edges"
        )
    else:
        raise ValueError(f"unknown graph mode: {graph_mode}")

    try:
        parser = Parser(data_dir=data_dir, factor=factor, normalize=True, test_every=8)
    except Exception as e:
        print_yellow(f"  Warning: Failed to load COLMAP data: {e}")
        return None

    clip_model, _, tokenizer = load_openclip_model(device)

    output_path = vis_output_dir if do_save_vis else None
    gt_ann, image_shape, img_paths = load_lerf_gt(label_dir, output_path)
    eval_indices = [int(idx) for idx in gt_ann.keys()]

    print(f"  Evaluation frames: {len(eval_indices)}")
    print(f"  Image shape: {image_shape}")

    def encode_text_fn(text):
        return encode_text_query(clip_model, tokenizer, text, device)

    all_ious = []
    all_accs = []
    query_details = []

    for frame_idx in tqdm(eval_indices, desc="Evaluating frames"):
        img_ann = gt_ann[f'{frame_idx}']
        frame_name = f"frame_{frame_idx + 1:05d}"

        try:
            img_name = f"frame_{frame_idx + 1:05d}.jpg"
            cam_idx = find_image_index(parser, img_name)
        except ValueError:
            print_yellow(f"    Warning: Could not find camera index for {img_name}")
            continue

        c2w = parser.camtoworlds[cam_idx]
        cam_id = parser.camera_ids[cam_idx]
        K = parser.Ks_dict[cam_id]
        width, height = parser.imsize_dict[cam_id]

        rgb_img = None
        if do_save_vis:
            img_path = os.path.join(label_dir, f"frame_{frame_idx + 1:05d}.jpg")
            if os.path.exists(img_path):
                rgb_img = cv2.imread(img_path)
                rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
                rgb_img = cv2.resize(rgb_img, (width, height))

        for query_label, query_data in img_ann.items():
            gt_mask = query_data['mask']
            gt_bboxes = query_data['bboxes']

            if gt_mask.shape != (height, width):
                gt_mask = cv2.resize(gt_mask.astype(np.uint8), (width, height),
                                     interpolation=cv2.INTER_NEAREST).astype(bool)
                scale_x = width / image_shape[1]
                scale_y = height / image_shape[0]
                gt_bboxes = gt_bboxes.copy().reshape(-1, 4)
                gt_bboxes[:, [0, 2]] *= scale_x
                gt_bboxes[:, [1, 3]] *= scale_y

            plan_payload = None
            if graph_mode == "typed":
                if query_label in query_plan_cache:
                    query_plan = query_plan_cache[query_label]
                    print(f"    Query: {query_label!r} -> cached typed plan")
                else:
                    query_plan = parse_query_plan(query_label, llm_config)
                    query_plan_cache[query_label] = query_plan
                    if query_plan_cache_path is not None:
                        save_query_plan_cache(
                            query_plan_cache_path,
                            query_plan_cache,
                            model=str(llm_config["model"]),
                        )
                plan_payload = query_plan.to_dict()
                search_chain = [step.term for step in query_plan.steps]
                search_results = search_typed_scene_graph(
                    query_plan=query_plan,
                    relation_graph=relation_graph,
                    cluster_features=cluster_features,
                    cluster_ids=cluster_ids,
                    encode_text_fn=encode_text_fn,
                    top_k=int(search_config.get("top_k", top_k_chains)),
                    result_k=int(search_config.get("result_k", 10)),
                    seed_object_k=int(search_config.get("seed_object_k", 12)),
                    seed_nodes_per_object=int(
                        search_config.get("seed_nodes_per_object", 3)
                    ),
                    anchor_weight=float(search_config.get("anchor_weight", 0.35)),
                    relation_weight=float(search_config.get("relation_weight", 0.15)),
                    similarity_score_mode=str(
                        search_config.get("similarity_score_mode", "relation_adaptive")
                    ),
                )
            else:
                if query_label in query_plan_cache:
                    query_plan = query_plan_cache[query_label]
                    search_chain = [step.term for step in query_plan.steps]
                    plan_payload = query_plan.to_dict()
                    print(f"    Query: {query_label!r} -> cached flat chain")
                else:
                    search_chain = parse_query_chain(query_label, llm_config)
                print(f"    Query: '{query_label}' -> Chain: {search_chain}")
                search_results = search_scene_graph(
                    search_chain=search_chain,
                    adjacency_matrix=adjacency_matrix,
                    cluster_id_list=scene_graph_cluster_list,
                    cluster_features=cluster_features,
                    cluster_ids=cluster_ids,
                    encode_text_fn=encode_text_fn,
                    top_k=top_k_chains,
                    device=device,
                )

            if len(search_results) == 0:
                print_yellow(f"    No CoR results for '{query_label}'")
                all_ious.append(0.0)
                all_accs.append(0.0)
                query_details.append(
                    {
                        "frame": frame_name,
                        "query": query_label,
                        "plan": plan_payload,
                        "status": "no_results",
                        "iou": 0.0,
                        "accuracy": 0.0,
                    }
                )
                continue

            best_result = search_results[0]
            max_score = best_result.total_score
            if graph_mode == "typed":
                selected_results = select_typed_search_results(
                    search_results,
                    relation_graph,
                    score_ratio=cor_thresh_ratio,
                    object_consistent=object_consistent_results,
                )
            else:
                score_threshold = cor_thresh_ratio * max_score
                selected_results = [
                    result
                    for result in search_results
                    if result.total_score >= score_threshold
                ]

            if best_result.relations:
                chain_str_parts = [f"{best_result.chain[0][0]}({best_result.chain[0][1]:.2f})"]
                chain_str_parts.extend(
                    f"-{relation}-> {cid}({score:.2f})"
                    for relation, (cid, score) in zip(
                        best_result.relations, best_result.chain[1:]
                    )
                )
            else:
                chain_str_parts = [f"{cid}({score:.2f})" for cid, score in best_result.chain]
            chain_result_str = (
                f"Best: {' '.join(chain_str_parts)} (score: {max_score:.3f}), "
                f"selected {len(selected_results)}/{len(search_results)} results"
            )
            print(f"    {chain_result_str}")

            # Render and combine masks from all selected results
            combined_mask = np.zeros((height, width), dtype=bool)
            best_cluster_id = best_result.final_cluster_id
            for result in selected_results:
                mask_i = render_search_result_mask(
                    splats, label_matrix, result.final_cluster_id, cluster_to_scene_level,
                    c2w, K, width, height, device
                )
                combined_mask = combined_mask | mask_i
            pred_mask = combined_mask

            # Render similarity map at best result's level for grounding
            text_features = encode_text_fn(query_label)
            sim_map = render_search_result_similarity_map(
                splats, label_matrix, best_cluster_id, cluster_to_scene_level,
                cluster_features, cluster_ids, text_features,
                c2w, K, width, height, device
            )

            smoothed_map = smooth_similarity_map(sim_map)

            masked_sim = smoothed_map.copy()
            masked_sim[~pred_mask] = -1.0
            if pred_mask.any():
                pred_point = find_peak_point(masked_sim)
            else:
                pred_point = find_peak_point(smoothed_map)

            # Metrics
            iou = compute_iou(pred_mask, gt_mask)
            is_correct = check_point_in_bbox(pred_point, gt_bboxes)

            all_ious.append(iou)
            all_accs.append(1.0 if is_correct else 0.0)
            query_details.append(
                {
                    "frame": frame_name,
                    "query": query_label,
                    "plan": plan_payload,
                    "status": "ok",
                    "best_chain": [
                        {
                            "cluster_id": int(cluster_id),
                            "semantic_score": float(score),
                            "relation": (
                                best_result.relations[index - 1]
                                if index > 0 and index <= len(best_result.relations)
                                else None
                            ),
                            "relation_score": (
                                best_result.relation_scores[index - 1]
                                if index > 0 and index <= len(best_result.relation_scores)
                                else None
                            ),
                        }
                        for index, (cluster_id, score) in enumerate(best_result.chain)
                    ],
                    "selected_cluster_ids": [
                        int(result.final_cluster_id) for result in selected_results
                    ],
                    "score": float(max_score),
                    "prediction_point": [int(pred_point[0]), int(pred_point[1])],
                    "iou": float(iou),
                    "accuracy": 1.0 if is_correct else 0.0,
                }
            )

            if do_save_vis and rgb_img is not None:
                vis_dir = Path(vis_output_dir)
                save_cor_vis_result(
                    rgb_img, sim_map, pred_mask, pred_point,
                    gt_mask, gt_bboxes, search_chain, chain_result_str,
                    vis_dir, frame_name, query_label
                )

    if not all_ious:
        return None

    return {
        'iou_list': all_ious,
        'acc_list': all_accs,
        'details': query_details,
    }


def main():
    parser = argparse.ArgumentParser(
        description="CoR (Chain of Reasoning) Benchmark Evaluation for Hierarchical Feature GS"
    )
    parser.add_argument(
        "--results_dir", type=str,
        default="outputs/lerf",
        help="Base directory containing trained models (one dataset at a time)"
    )
    parser.add_argument(
        "--lerf_label_dir", type=str,
        default="data/cor/labels",
        help="Label directory containing GT annotations"
    )
    parser.add_argument(
        "--lerf_data_dir", type=str,
        default="data/lerf",
        help="Data directory for COLMAP data"
    )
    parser.add_argument(
        "--llm_config", type=str, default=None,
        help="Optional path to an LLM config YAML file"
    )
    parser.add_argument("--llm_model", type=str, default=None)
    parser.add_argument("--llm_base_url", type=str, default=None)
    parser.add_argument("--llm_temperature", type=float, default=None)
    parser.add_argument("--llm_max_tokens", type=int, default=None)
    parser.add_argument(
        "--factor", type=int, default=4,
        help="Image downsampling factor (default: 4)"
    )
    parser.add_argument(
        "--save_vis", action="store_true",
        help="Save visualization images"
    )
    parser.add_argument(
        "--vis_dir", type=str, default=None,
        help="Directory for visualization output (default: {results_dir}/../lerf_visualizations_COR)"
    )
    parser.add_argument(
        "--scenes", type=str, nargs='+', default=None,
        help="Specific scenes to evaluate (default: all in label_dir)"
    )
    parser.add_argument(
        "--data_scene", type=str, default=None,
        help="Source RGB/COLMAP scene name when it differs from the benchmark scene name"
    )
    parser.add_argument(
        "--graph_distance_threshold", type=float, default=0.2,
        help="Distance threshold for scene graph edge construction (default: 0.2)"
    )
    parser.add_argument(
        "--top_k_chains", type=int, default=50,
        help="Number of top chains to keep per search round (default: 50)"
    )
    parser.add_argument(
        "--cor_thresh", type=float, default=0.9,
        help="Threshold ratio for selecting CoR results (default: 0.9, keep results with score >= 0.9*max)"
    )
    parser.add_argument("--graph_mode", choices=("flat", "typed"), default="typed")
    parser.add_argument("--report_dir", type=str, default=None)
    parser.add_argument("--query_plan_cache", type=str, default=None)
    parser.add_argument("--voxel_size_ratio", type=float, default=0.005)
    parser.add_argument("--contact_distance_ratio", type=float, default=0.02)
    parser.add_argument("--neighbor_k", type=int, default=64)
    parser.add_argument("--max_object_neighbors", type=int, default=16)
    parser.add_argument("--result_k", type=int, default=10)
    parser.add_argument("--seed_object_k", type=int, default=12)
    parser.add_argument("--seed_nodes_per_object", type=int, default=3)
    parser.add_argument("--anchor_weight", type=float, default=0.35)
    parser.add_argument("--relation_weight", type=float, default=0.15)
    parser.add_argument(
        "--similarity_score_mode",
        choices=("relation_adaptive", "minmax", "raw"),
        default="relation_adaptive",
    )
    parser.add_argument(
        "--object_consistent_results",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Restrict typed result clusters to the best target object subtree",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load LLM config
    if args.llm_config:
        llm_config = load_llm_config(args.llm_config)
    else:
        llm_config = load_llm_config()
    for key in ("model", "base_url", "temperature", "max_tokens"):
        value = getattr(args, f"llm_{key}")
        if value is not None:
            llm_config[key] = value

    print("=" * 60)
    print_cyan("CoR (Chain of Reasoning) Benchmark Evaluation")
    print("=" * 60)
    print(f"Results directory: {args.results_dir}")
    print(f"Label directory: {args.lerf_label_dir}")
    print(f"Data directory: {args.lerf_data_dir}")
    print(f"LLM model: {llm_config.get('model', 'N/A')}")
    print(f"Image factor: {args.factor}")
    print(f"Graph distance threshold: {args.graph_distance_threshold}")
    print(f"Graph mode: {args.graph_mode}")
    print(f"Top-k chains: {args.top_k_chains}")
    print(f"CoR threshold ratio: {args.cor_thresh}")
    print(f"Device: {device}")

    if args.scenes:
        scenes = args.scenes
    else:
        if not os.path.exists(args.lerf_label_dir):
            print_yellow(f"Label directory not found: {args.lerf_label_dir}")
            return
        scenes = sorted([d for d in os.listdir(args.lerf_label_dir)
                         if os.path.isdir(os.path.join(args.lerf_label_dir, d))])

    print(f"Scenes to evaluate: {scenes}")
    if args.data_scene is not None and len(scenes) != 1:
        raise ValueError("--data_scene can only be used when evaluating one logical scene")

    # Visualization directory
    vis_dir = args.vis_dir
    if args.save_vis and vis_dir is None:
        vis_dir = os.path.join(args.results_dir, "lerf_visualizations_COR")

    report_dir = Path(args.report_dir) if args.report_dir else Path(
        vis_dir if vis_dir is not None else args.results_dir
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    query_plan_cache_path = Path(args.query_plan_cache) if args.query_plan_cache else (
        report_dir / "query_plans.json"
    )
    query_plan_cache = {}
    try:
        query_plan_cache = load_query_plan_cache(
            query_plan_cache_path,
            expected_model=str(llm_config["model"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        print_yellow(f"Ignoring incompatible query-plan cache: {exc}")
    graph_config = {
        "voxel_size_ratio": args.voxel_size_ratio,
        "contact_distance_ratio": args.contact_distance_ratio,
        "neighbor_k": args.neighbor_k,
        "max_object_neighbors": args.max_object_neighbors,
    }
    search_config = {
        "top_k": args.top_k_chains,
        "result_k": args.result_k,
        "seed_object_k": args.seed_object_k,
        "seed_nodes_per_object": args.seed_nodes_per_object,
        "anchor_weight": args.anchor_weight,
        "relation_weight": args.relation_weight,
        "similarity_score_mode": args.similarity_score_mode,
    }

    all_results = {}
    for scene in scenes:
        scene_vis_dir = vis_dir
        if vis_dir is not None and len(scenes) > 1:
            scene_vis_dir = str(Path(vis_dir) / scene)
        results = evaluate_scene(
            scene_name=scene,
            results_dir=args.results_dir,
            lerf_label_dir=args.lerf_label_dir,
            lerf_data_dir=args.lerf_data_dir,
            llm_config=llm_config,
            factor=args.factor,
            device=device,
            do_save_vis=args.save_vis,
            vis_output_dir=scene_vis_dir,
            graph_distance_threshold=args.graph_distance_threshold,
            top_k_chains=args.top_k_chains,
            cor_thresh_ratio=args.cor_thresh,
            graph_mode=args.graph_mode,
            graph_config=graph_config,
            search_config=search_config,
            query_plan_cache=query_plan_cache,
            query_plan_cache_path=query_plan_cache_path,
            data_scene_name=args.data_scene,
            object_consistent_results=args.object_consistent_results,
        )

        if results is not None:
            all_results[scene] = results
            mean_iou = np.mean(results['iou_list'])
            mean_acc = np.mean(results['acc_list'])
            print_green(f"  Scene {scene}: mIoU = {mean_iou:.4f}, mAcc = {mean_acc:.4f}")

    # Summary
    print("\n" + "=" * 60)
    print_cyan("CoR Benchmark Results Summary")
    print("=" * 60)

    if not all_results:
        print_yellow("No scenes were successfully evaluated.")
        return

    print(f"\n{'Scene':<20} {'mIoU':>10} {'mAcc':>10} {'Queries':>10}")
    print("-" * 52)

    total_ious = []
    total_accs = []

    for scene, results in all_results.items():
        mean_iou = np.mean(results['iou_list'])
        mean_acc = np.mean(results['acc_list'])
        n_queries = len(results['iou_list'])

        print(f"{scene:<20} {mean_iou:>10.4f} {mean_acc:>10.4f} {n_queries:>10}")

        total_ious.extend(results['iou_list'])
        total_accs.extend(results['acc_list'])

    avg_iou = np.mean(total_ious)
    avg_acc = np.mean(total_accs)

    print("-" * 52)
    print_green(f"{'Overall':<20} {avg_iou:>10.4f} {avg_acc:>10.4f} {len(total_ious):>10}")
    print()

    print_green(f"Evaluated {len(all_results)}/{len(scenes)} scenes")
    print_green(f"Mean IoU (Segmentation): {avg_iou:.4f}")
    print_green(f"Mean Accuracy (Grounding): {avg_acc:.4f}")

    report = {
        "schema_version": 1,
        "graph_mode": args.graph_mode,
        "llm_model": llm_config.get("model"),
        "settings": {
            "factor": args.factor,
            "data_scene": args.data_scene,
            "cor_threshold": args.cor_thresh,
            "graph": graph_config,
            "search": search_config,
            "object_consistent_results": args.object_consistent_results,
        },
        "overall": {
            "mIoU": float(avg_iou),
            "mAcc": float(avg_acc),
            "queries": len(total_ious),
        },
        "scenes": {
            scene: {
                "mIoU": float(np.mean(results["iou_list"])),
                "mAcc": float(np.mean(results["acc_list"])),
                "queries": len(results["iou_list"]),
                "details": results["details"],
            }
            for scene, results in all_results.items()
        },
    }
    report_path = report_dir / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print_green(f"Detailed metrics: {report_path}")

    csv_path = report_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "scene",
                "frame",
                "query",
                "status",
                "iou",
                "accuracy",
                "final_cluster_id",
            ),
        )
        writer.writeheader()
        for scene, results in all_results.items():
            for detail in results["details"]:
                best_chain = detail.get("best_chain", [])
                writer.writerow(
                    {
                        "scene": scene,
                        "frame": detail["frame"],
                        "query": detail["query"],
                        "status": detail["status"],
                        "iou": detail["iou"],
                        "accuracy": detail["accuracy"],
                        "final_cluster_id": (
                            best_chain[-1]["cluster_id"] if best_chain else ""
                        ),
                    }
                )
    print_green(f"Per-query metrics: {csv_path}")


if __name__ == "__main__":
    main()
