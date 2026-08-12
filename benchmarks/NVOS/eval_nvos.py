#!/usr/bin/env python3
"""
NVOS (Neural Volumetric Object Selection) Benchmark Evaluation Script

This script evaluates hierarchical feature GS models on the NVOS interactive segmentation benchmark.

Pipeline:
1. Load trained hierarchical feature model
2. For each scene:
   a. Load reference image scribbles (positive/negative masks)
   b. Render features at reference camera pose
   c. Compute mean features for positive/negative scribbles
   d. Render features at evaluation camera pose
   e. Compute similarity-based segmentation mask
   f. Compare with GT mask and compute IoU/Acc metrics
3. Output per-scene and aggregate metrics
"""

import os
import sys
import glob
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import imageio.v2 as imageio

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from gsplat.rendering import rasterization_2dgs
from lego.data.colmap_direct import Parser
from lego.evaluation import write_evaluation_report
from lego.levels import (
    checkpoint_scene_levels,
    labels_at_scene_level,
    scene_level_to_index,
)
from lego.scene_graph.artifacts import load_clustering_artifacts


# ANSI color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    CYAN = '\033[96m'
    BOLD = '\033[1m'
    RESET = '\033[0m'


def print_green(msg: str):
    """Print message in green color."""
    print(f"{Colors.GREEN}{msg}{Colors.RESET}")


def print_cyan(msg: str):
    """Print message in cyan color."""
    print(f"{Colors.CYAN}{msg}{Colors.RESET}")


def print_yellow(msg: str):
    """Print message in yellow color."""
    print(f"{Colors.YELLOW}{msg}{Colors.RESET}")


def load_label_matrix(clustering_dir: str) -> Optional[np.ndarray]:
    """
    Load pre-computed label matrix from clustering directory.
    
    Args:
        clustering_dir: Path to clustering directory containing label_matrix.npz
        
    Returns:
        label_matrix: [N, num_levels] array, or None if not found
    """
    try:
        return load_clustering_artifacts(clustering_dir).label_matrix
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None


@torch.no_grad()
def unproject_mask_to_3d_points_gpu(
    mask: np.ndarray,  # [H, W] boolean mask
    camtoworld: np.ndarray,  # [4, 4]
    K: np.ndarray,  # [3, 3]
    means: torch.Tensor,  # [N, 3] Gaussian centers (already on GPU)
    max_distance: float = 0.1,
    sample_stride: int = 4,  # Sample every N pixels for efficiency
    pixel_radius: float = 3.0,  # Pixel radius for 2D nearest neighbor matching
    device: str = "cuda",
) -> np.ndarray:
    """
    GPU-accelerated unprojection of mask pixels to find corresponding 3D Gaussian indices.
    
    Strategy: Project all 3D points to 2D image plane, then use grid-based
    lookup to find points that project onto mask pixels. Very memory efficient.
    
    Args:
        mask: [H, W] boolean mask
        camtoworld: [4, 4] camera-to-world transformation
        K: [3, 3] camera intrinsics
        means: [N, 3] Gaussian center coordinates (torch tensor on GPU)
        max_distance: (unused, kept for API compatibility)
        sample_stride: Sample every N pixels to speed up computation
        pixel_radius: Radius in pixels for matching projected points to mask
        device: Device to use
        
    Returns:
        point_indices: Array of Gaussian indices that correspond to mask pixels
    """
    H, W = mask.shape
    
    # Ensure means is on the correct device
    if means.device != torch.device(device):
        means = means.to(device)
    
    N = means.shape[0]
    
    # Compute world-to-camera transformation
    worldtocam = np.linalg.inv(camtoworld)
    worldtocam_t = torch.from_numpy(worldtocam.astype(np.float32)).to(device)  # [4, 4]
    K_t = torch.from_numpy(K.astype(np.float32)).to(device)  # [3, 3]
    
    # Transform points to camera coordinates
    # means: [N, 3], add homogeneous: [N, 4]
    ones = torch.ones(N, 1, device=device)
    means_homo = torch.cat([means, ones], dim=1)  # [N, 4]
    
    # Transform to camera coordinates: [N, 4] @ [4, 4].T = [N, 4]
    points_cam = (worldtocam_t @ means_homo.T).T[:, :3]  # [N, 3]
    
    # Filter points behind camera (z <= 0)
    valid_depth_mask = points_cam[:, 2] > 0.01  # [N]
    
    # Project to 2D
    points_proj = (K_t @ points_cam.T).T  # [N, 3]
    
    # Normalize by depth
    points_2d = points_proj[:, :2] / (points_proj[:, 2:3] + 1e-8)  # [N, 2]
    
    # Round to integer pixel coordinates
    points_2d_int = torch.round(points_2d).long()  # [N, 2]
    
    # Filter points outside image bounds (with margin for pixel_radius)
    margin = int(pixel_radius)
    valid_bounds_mask = (
        (points_2d_int[:, 0] >= -margin) & (points_2d_int[:, 0] < W + margin) &
        (points_2d_int[:, 1] >= -margin) & (points_2d_int[:, 1] < H + margin)
    )  # [N]
    
    # Combined validity mask
    valid_mask = valid_depth_mask & valid_bounds_mask  # [N]
    
    # Get valid points and their original indices
    valid_indices = torch.where(valid_mask)[0]  # Indices into original points
    valid_points_2d = points_2d_int[valid_mask]  # [N_valid, 2]
    
    if len(valid_points_2d) == 0:
        return np.array([], dtype=np.int64)
    
    # Move to CPU for grid-based lookup (more efficient for this operation)
    valid_points_2d_np = valid_points_2d.cpu().numpy()  # [N_valid, 2]
    valid_indices_np = valid_indices.cpu().numpy()  # [N_valid]
    
    # Create dilated mask to account for pixel_radius
    from scipy import ndimage
    radius_int = int(np.ceil(pixel_radius))
    dilated_mask = ndimage.binary_dilation(mask, iterations=radius_int)
    
    # Find points that project onto the dilated mask
    # Clip coordinates to image bounds
    x_coords = np.clip(valid_points_2d_np[:, 0], 0, W - 1)
    y_coords = np.clip(valid_points_2d_np[:, 1], 0, H - 1)
    
    # Check which points fall on the dilated mask
    on_mask = dilated_mask[y_coords, x_coords]  # [N_valid]
    
    # Get indices of points that fall on the mask
    matched_indices = valid_indices_np[on_mask]
    
    return matched_indices.astype(np.int64)


def find_best_cluster_from_scribbles(
    pos_point_indices: np.ndarray,  # Indices of points from positive scribble
    neg_point_indices: np.ndarray,  # Indices of points from negative scribble
    label_matrix: np.ndarray,  # [N, num_levels]
    scene_level: int,
) -> List[Tuple[int, float, int, int]]:
    """
    Find the best cluster ID based on positive/negative scribble points.
    
    Strategy: Find the cluster that contains the most positive points
    while minimizing negative points.
    
    Args:
        pos_point_indices: Gaussian indices from positive scribble
        neg_point_indices: Gaussian indices from negative scribble
        label_matrix: [N, num_levels] cluster labels
        scene_level: 1-based scene level
        
    Returns:
        Cluster tuples sorted by descending score. Each tuple contains
        ``(cluster_id, score, positive_count, negative_count)``.
    """
    if len(pos_point_indices) == 0:
        print_yellow("  Warning: No positive points found")
        return []
    
    # Get cluster IDs for positive points
    level_labels = labels_at_scene_level(label_matrix, scene_level)
    pos_clusters = level_labels[pos_point_indices]
    
    # Get cluster IDs for negative points
    neg_clusters = level_labels[neg_point_indices] if len(neg_point_indices) > 0 else np.array([])
    
    # Count occurrences of each cluster in positive points
    unique_pos, counts_pos = np.unique(pos_clusters[pos_clusters >= 0], return_counts=True)
    
    if len(unique_pos) == 0:
        print_yellow("  Warning: All positive points have invalid cluster IDs")
        return []
    
    # Count occurrences of each cluster in negative points
    neg_cluster_counts = {}
    if len(neg_clusters) > 0:
        unique_neg, counts_neg = np.unique(neg_clusters[neg_clusters >= 0], return_counts=True)
        neg_cluster_counts = dict(zip(unique_neg, counts_neg))
    
    # Score each cluster: positive_count - 2 * negative_count
    cluster_scores = []
    
    for cluster_id, pos_count in zip(unique_pos, counts_pos):
        neg_count = neg_cluster_counts.get(cluster_id, 0)
        # Score: prefer clusters with many positive and few negative points
        score = pos_count - neg_count * 2  # Penalize negative more
        cluster_scores.append((int(cluster_id), score, int(pos_count), int(neg_count)))
    
    # Sort by score descending
    cluster_scores.sort(key=lambda x: x[1], reverse=True)
    
    if not cluster_scores:
        return []
    
    best = cluster_scores[0]
    print(f"  Best cluster: {best[0]} (pos={best[2]}, neg={best[3]}, score={best[1]:.1f})")
    
    return cluster_scores  # Return all clusters sorted by score


def select_clusters_from_scribbles(
    pos_point_indices: np.ndarray,
    neg_point_indices: np.ndarray,
    label_matrix: np.ndarray,
    max_top_k: int,
    score_ratio: float,
    level_score_margin: float,
) -> Tuple[int, List[int], List[Tuple[int, float, int, int]]]:
    """Select a level and clusters using only the annotated scribbles.

    A level is scored by the sum of its selected positive cluster scores. Clusters
    must have a positive score and reach ``score_ratio`` of the best score at that
    level. Among levels close to the strongest score, the coarsest one is used.
    """
    level_candidates = []
    for candidate_level in range(1, label_matrix.shape[1] + 1):
        scores = find_best_cluster_from_scribbles(
            pos_point_indices,
            neg_point_indices,
            label_matrix,
            candidate_level,
        )
        if not scores or scores[0][1] <= 0:
            continue

        threshold = scores[0][1] * score_ratio
        selected_scores = [
            score
            for score in scores[:max_top_k]
            if score[1] > 0 and score[1] >= threshold
        ]
        if not selected_scores:
            continue

        level_score = float(sum(score[1] for score in selected_scores))
        selected_ids = [score[0] for score in selected_scores]
        level_candidates.append(
            (candidate_level, selected_ids, selected_scores, level_score)
        )
        print(
            f"  Auto candidate level {candidate_level}: clusters={selected_ids}, "
            f"aggregate score={level_score:.1f}"
        )

    if not level_candidates:
        return -1, [], []

    best_level_score = max(candidate[3] for candidate in level_candidates)
    minimum_score = best_level_score * (1.0 - level_score_margin)
    eligible = [
        candidate for candidate in level_candidates if candidate[3] >= minimum_score
    ]
    selected_level, selected_ids, selected_scores, selected_score = min(
        eligible, key=lambda candidate: candidate[0]
    )
    print(
        f"  Auto-selected scene level {selected_level}, clusters={selected_ids}, "
        f"aggregate score={selected_score:.1f}"
    )
    return selected_level, selected_ids, selected_scores


@torch.no_grad()
def render_cluster_mask(
    splats: Dict[str, torch.Tensor],
    label_matrix: np.ndarray,  # [N, num_levels]
    cluster_ids: List[int],  # Can be a single ID or list of IDs
    scene_level: int,
    camtoworld: np.ndarray,  # [4, 4]
    K: np.ndarray,  # [3, 3]
    width: int,
    height: int,
    device: str = "cuda",
) -> np.ndarray:
    """
    Render a binary mask for one or more clusters.
    
    Args:
        splats: Model parameters
        label_matrix: [N, num_levels] cluster labels
        cluster_ids: List of cluster IDs to render (combined with OR)
        scene_level: 1-based scene level
        camtoworld: [4, 4] camera-to-world transformation
        K: [3, 3] camera intrinsics
        width: Image width
        height: Image height
        device: Device to use
        
    Returns:
        mask: [H, W] boolean mask
    """
    # Handle single cluster ID for backwards compatibility
    if isinstance(cluster_ids, int):
        cluster_ids = [cluster_ids]
    
    means = splats["means"]  # [N, 3]
    quats = splats["quats"]  # [N, 4]
    scales = torch.exp(splats["scales"])  # [N, 3]
    opacities = torch.sigmoid(splats["opacities"])  # [N,]
    
    len(means)
    
    # Create colors: 1.0 for cluster members (any of the cluster_ids), 0.0 for others
    labels = labels_at_scene_level(label_matrix, scene_level)
    cluster_mask = np.isin(labels, cluster_ids)
    cluster_mask_t = torch.from_numpy(cluster_mask).to(device)
    colors = cluster_mask_t.float().unsqueeze(1)  # [N, 1]
    
    # Prepare camera matrices
    c2w = torch.from_numpy(camtoworld).float().to(device).unsqueeze(0)  # [1, 4, 4]
    K_tensor = torch.from_numpy(K).float().to(device).unsqueeze(0)  # [1, 3, 3]
    viewmat = torch.linalg.inv(c2w)  # [1, 4, 4]
    
    # Render
    (
        render_colors,
        render_alphas,
        _,
        _,
        _,
        _,
        _,
    ) = rasterization_2dgs(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat,
        Ks=K_tensor,
        width=width,
        height=height,
        near_plane=0.01,
        far_plane=1000.0,
    )
    
    # Binarize the rendered mask
    rendered = render_colors[0, :, :, 0].cpu().numpy()  # [H, W]
    
    # Threshold: pixels with value > 0.5 are considered part of the cluster
    mask = rendered > 0.5
    
    return mask


def find_latest_hiera_checkpoint(ckpt_dir: str) -> Optional[str]:
    """Find the latest hierarchical feature checkpoint in a directory."""
    pattern = os.path.join(ckpt_dir, "ckpt_hiera_*.pt")
    ckpts = glob.glob(pattern)
    
    if not ckpts:
        # Try non-hiera checkpoint with hiera_feat
        pattern = os.path.join(ckpt_dir, "ckpt_*.pt")
        ckpts = glob.glob(pattern)
        if not ckpts:
            return None
        # Filter out those without hiera in name, then check for hiera_feat inside
        for ckpt in sorted(ckpts, reverse=True):
            try:
                data = torch.load(ckpt, map_location='cpu')
                if 'splats' in data and 'hiera_feat' in data['splats']:
                    return ckpt
            except Exception:
                continue
        return None
    
    # Sort by step number (extract from filename)
    def get_step(path):
        basename = os.path.basename(path)
        # Format: ckpt_hiera_{step}_{timestamp}.pt
        parts = basename.replace('ckpt_hiera_', '').replace('.pt', '').split('_')
        try:
            return int(parts[0])
        except Exception:
            return 0
    
    ckpts.sort(key=get_step, reverse=True)
    return ckpts[0]


def load_model(ckpt_path: str, device: str = "cuda") -> Dict[str, torch.Tensor]:
    """Load hierarchical feature model from checkpoint."""
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    
    if 'splats' not in ckpt:
        raise ValueError("Invalid checkpoint format: 'splats' key not found")
    
    splats = ckpt['splats']
    
    if 'hiera_feat' not in splats:
        raise ValueError("Checkpoint does not contain hierarchical features ('hiera_feat')")
    checkpoint_scene_levels(ckpt, splats['hiera_feat'].shape[1])
    
    # Move all tensors to device and prepare for rendering
    result = {}
    for k, v in splats.items():
        if isinstance(v, torch.Tensor):
            result[k] = v.to(device)
        else:
            result[k] = v
    
    print(f"  Loaded {len(result['means'])} Gaussians")
    print(f"  Hierarchical features shape: {result['hiera_feat'].shape}")
    
    return result


def load_parser(data_dir: str, factor: int = 4) -> Parser:
    """Load COLMAP parser for scene."""
    parser = Parser(
        data_dir=data_dir,
        factor=factor,
        normalize=True,
        test_every=8,
    )
    return parser


def find_image_index(parser: Parser, image_name: str) -> int:
    """Find the index of an image in the parser's image list."""
    # Try exact match first
    for i, name in enumerate(parser.image_names):
        if name == image_name:
            return i
    
    # Try matching just the filename (without path)
    image_basename = os.path.basename(image_name)
    for i, name in enumerate(parser.image_names):
        if os.path.basename(name) == image_basename:
            return i
    
    # Try case-insensitive match
    image_lower = image_basename.lower()
    for i, name in enumerate(parser.image_names):
        if os.path.basename(name).lower() == image_lower:
            return i
    
    raise ValueError(f"Image '{image_name}' not found in parser. Available: {parser.image_names[:5]}...")


@torch.no_grad()
def render_features(
    splats: Dict[str, torch.Tensor],
    camtoworld: np.ndarray,  # [4, 4]
    K: np.ndarray,  # [3, 3]
    width: int,
    height: int,
    scene_level: int = 1,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Render hierarchical features at a specific camera pose.
    
    Args:
        splats: Model parameters
        camtoworld: Camera-to-world transformation [4, 4]
        K: Camera intrinsics [3, 3]
        width: Image width
        height: Image height
        scene_level: 1-based scene level, default 1
        device: Device to use
        
    Returns:
        features: Rendered features [H, W, feat_dim]
    """
    means = splats["means"]  # [N, 3]
    quats = splats["quats"]  # [N, 4]
    scales = torch.exp(splats["scales"])  # [N, 3]
    opacities = torch.sigmoid(splats["opacities"])  # [N,]
    hiera_feat = splats["hiera_feat"]  # [N, hiera_levels, hiera_feat_dim]
    
    N, num_levels, feat_dim = hiera_feat.shape
    
    # Extract features for the specified level
    level_index = scene_level_to_index(scene_level, num_levels)
    colors = hiera_feat[:, level_index, :]  # [N, feat_dim]
    
    # Prepare camera matrices
    c2w = torch.from_numpy(camtoworld).float().to(device).unsqueeze(0)  # [1, 4, 4]
    K_tensor = torch.from_numpy(K).float().to(device).unsqueeze(0)  # [1, 3, 3]
    viewmat = torch.linalg.inv(c2w)  # [1, 4, 4]
    
    # Render
    (
        render_colors,
        render_alphas,
        _,
        _,
        _,
        _,
        _,
    ) = rasterization_2dgs(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmat,
        Ks=K_tensor,
        width=width,
        height=height,
        near_plane=0.01,
        far_plane=1000.0,
    )
    
    features = render_colors[0]  # [H, W, feat_dim]
    return features


def load_scribble_mask(path: str, target_size: Tuple[int, int] = None) -> np.ndarray:
    """
    Load a scribble mask image.
    
    Args:
        path: Path to the mask image
        target_size: Optional (width, height) to resize to
        
    Returns:
        mask: Boolean mask [H, W]
    """
    img = Image.open(path)
    
    if target_size is not None:
        img = img.resize(target_size, Image.NEAREST)
    
    mask = np.array(img)
    
    # Handle different formats
    if len(mask.shape) == 3:
        # Use any non-zero channel as mask
        mask = mask.max(axis=2) > 0
    else:
        mask = mask > 0
    
    return mask


def load_gt_mask(path: str, target_size: Tuple[int, int] = None) -> np.ndarray:
    """
    Load a ground truth mask image.
    
    Args:
        path: Path to the mask image
        target_size: Optional (width, height) to resize to
        
    Returns:
        mask: Boolean mask [H, W]
    """
    img = Image.open(path)
    
    if target_size is not None:
        img = img.resize(target_size, Image.NEAREST)
    
    mask = np.array(img)
    
    # Handle different formats
    if len(mask.shape) == 3:
        # For GT masks, typically white = foreground
        mask = mask.mean(axis=2) > 127
    else:
        mask = mask > 127
    
    return mask


def compute_segmentation_mask(
    features: torch.Tensor,  # [H, W, feat_dim]
    pos_feat: torch.Tensor,  # [feat_dim]
    neg_feat: torch.Tensor,  # [feat_dim]
    threshold: float = 0.0,
) -> np.ndarray:
    """
    Compute segmentation mask based on feature similarity.
    
    Strategy: For each pixel, compute similarity to positive and negative prototypes.
    A pixel is foreground if it's more similar to positive than negative.
    
    We use a contrast-based approach:
        score = sim(feat, pos) - sim(feat, neg)
        mask = score > threshold
    
    Args:
        features: Rendered features [H, W, feat_dim]
        pos_feat: Mean positive feature [feat_dim]
        neg_feat: Mean negative feature [feat_dim]
        threshold: Decision threshold (default 0.0 means prefer closer to positive)
        
    Returns:
        mask: Boolean segmentation mask [H, W]
    """
    H, W, D = features.shape
    
    # Normalize features for cosine similarity
    features_flat = features.reshape(-1, D)  # [H*W, D]
    features_norm = F.normalize(features_flat, p=2, dim=1)  # [H*W, D]
    pos_norm = F.normalize(pos_feat.unsqueeze(0), p=2, dim=1)  # [1, D]
    neg_norm = F.normalize(neg_feat.unsqueeze(0), p=2, dim=1)  # [1, D]
    
    # Compute cosine similarities
    sim_pos = (features_norm @ pos_norm.T).squeeze()  # [H*W]
    sim_neg = (features_norm @ neg_norm.T).squeeze()  # [H*W]
    
    # Contrast score: prefer positive over negative
    score = sim_pos - sim_neg  # [H*W]
    
    # Apply threshold
    mask = (score > threshold).reshape(H, W).cpu().numpy()
    
    return mask


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
    """
    Compute IoU and Accuracy metrics.
    
    Args:
        pred_mask: Predicted binary mask [H, W]
        gt_mask: Ground truth binary mask [H, W]
        
    Returns:
        metrics: Dict with 'iou' and 'acc' keys
    """
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    
    # IoU = Intersection / Union
    intersection = (pred & gt).sum()
    union = (pred | gt).sum()
    iou = intersection / (union + 1e-8)
    
    # Accuracy = Correct / Total
    correct = (pred == gt).sum()
    total = gt.size
    acc = correct / total
    
    return {'iou': iou, 'acc': acc}


def get_data_name(scene_name: str) -> str:
    """
    Map NVOS scene name to LLFF data name.
    
    Some NVOS scenes have variants (e.g., 'horns_center', 'horns_left') that
    correspond to the same LLFF scene ('horns'). This function extracts the
    base data name.
    
    Args:
        scene_name: NVOS scene name (e.g., 'horns_center')
        
    Returns:
        data_name: LLFF data name (e.g., 'horns')
    """
    # If scene_name contains '_', use the first part as data_name
    if '_' in scene_name:
        return scene_name.split('_')[0]
    return scene_name


def evaluate_scene(
    scene_name: str,
    results_dir: str,
    nvos_base_dir: str,
    llff_data_dir: str,
    scene_level: int = 1,
    factor: int = 4,
    device: str = "cuda",
    save_visualization: bool = False,
    vis_output_dir: str = None,
    mode: str = "2d",  # "2d" or "3d"
    top_k: int = 1,  # Number of top clusters to use in 3D mode
    auto_select: bool = False,
    cluster_score_ratio: float = 0.031,
    level_score_margin: float = 0.02,
) -> Optional[Dict[str, float]]:
    """
    Evaluate a single NVOS scene.
    
    Args:
        scene_name: Name of the scene (e.g., 'fern')
        results_dir: Base results directory (e.g., 'results/llff')
        nvos_base_dir: NVOS dataset directory
        llff_data_dir: LLFF dataset directory for loading COLMAP data
        scene_level: 1-based scene level
        factor: Downsampling factor for images
        device: Device to use
        save_visualization: Whether to save visualization images
        vis_output_dir: Directory to save visualizations
        mode: Evaluation mode - "2d" (feature similarity) or "3d" (cluster-based)
        top_k: Number of top clusters to select and combine in 3D mode
        auto_select: Select the level and number of clusters from scribbles
        cluster_score_ratio: Minimum score relative to the best selected cluster
        level_score_margin: Prefer a coarser level within this relative score margin
        
    Returns:
        metrics: Dict with 'iou' and 'acc', or None if evaluation fails
    """
    print(f"\n{'='*60}")
    print_cyan(f"Evaluating scene: {scene_name}")
    print(f"{'='*60}")
    
    # Map scene_name to data_name for model/COLMAP paths
    # e.g., 'horns_center' -> 'horns'
    data_name = get_data_name(scene_name)
    if data_name != scene_name:
        print(f"  Data name mapping: {scene_name} -> {data_name}")
    
    # Paths (use data_name for model and COLMAP)
    scene_result_dir = os.path.join(results_dir, data_name)
    ckpt_dir = os.path.join(scene_result_dir, "ckpts")
    
    # NVOS paths (use original scene_name)
    reference_dir = os.path.join(nvos_base_dir, "reference_image", scene_name)
    scribbles_dir = os.path.join(nvos_base_dir, "scribbles", scene_name)
    masks_dir = os.path.join(nvos_base_dir, "masks", scene_name)
    
    # LLFF data path (for COLMAP, use data_name)
    llff_scene_dir = os.path.join(llff_data_dir, data_name)
    
    # Check paths exist
    if not os.path.exists(ckpt_dir):
        print_yellow(f"  Warning: Checkpoint directory not found: {ckpt_dir}")
        return None
    
    if not os.path.exists(reference_dir):
        print_yellow(f"  Warning: Reference image directory not found: {reference_dir}")
        return None
    
    if not os.path.exists(llff_scene_dir):
        print_yellow(f"  Warning: LLFF data directory not found: {llff_scene_dir}")
        return None
    
    # Find checkpoint
    ckpt_path = find_latest_hiera_checkpoint(ckpt_dir)
    if ckpt_path is None:
        print_yellow("  Warning: No hierarchical feature checkpoint found")
        return None
    
    print(f"  Using checkpoint: {os.path.basename(ckpt_path)}")
    
    # Load model
    try:
        splats = load_model(ckpt_path, device)
    except Exception as e:
        print_yellow(f"  Warning: Failed to load model: {e}")
        return None
    
    # Load parser
    try:
        parser = load_parser(llff_scene_dir, factor=factor)
    except Exception as e:
        print_yellow(f"  Warning: Failed to load COLMAP data: {e}")
        return None
    
    # Find reference image
    ref_images = glob.glob(os.path.join(reference_dir, "*"))
    if not ref_images:
        print_yellow(f"  Warning: No reference image found in {reference_dir}")
        return None
    ref_image_path = ref_images[0]
    ref_image_name = os.path.basename(ref_image_path)
    print(f"  Reference image: {ref_image_name}")
    
    # Find evaluation image (from masks directory)
    eval_images = [f for f in os.listdir(masks_dir) if not f.endswith('_mask.png')]
    if not eval_images:
        print_yellow(f"  Warning: No evaluation image found in {masks_dir}")
        return None
    eval_image_name = eval_images[0]
    print(f"  Evaluation image: {eval_image_name}")
    
    # Find GT mask
    gt_mask_name = eval_image_name.replace('.jpg', '_mask.png').replace('.JPG', '_mask.png')
    gt_mask_path = os.path.join(masks_dir, gt_mask_name)
    if not os.path.exists(gt_mask_path):
        print_yellow(f"  Warning: GT mask not found: {gt_mask_path}")
        return None
    
    # Find scribbles
    pos_files = glob.glob(os.path.join(scribbles_dir, "pos_*"))
    neg_files = glob.glob(os.path.join(scribbles_dir, "neg_*"))
    if not pos_files or not neg_files:
        print_yellow(f"  Warning: Scribbles not found in {scribbles_dir}")
        return None
    pos_scribble_path = pos_files[0]
    neg_scribble_path = neg_files[0]
    print(f"  Positive scribble: {os.path.basename(pos_scribble_path)}")
    print(f"  Negative scribble: {os.path.basename(neg_scribble_path)}")
    
    # Get camera indices
    try:
        ref_idx = find_image_index(parser, ref_image_name)
        eval_idx = find_image_index(parser, eval_image_name)
    except ValueError as e:
        print_yellow(f"  Warning: {e}")
        return None
    
    print(f"  Reference camera index: {ref_idx}")
    print(f"  Evaluation camera index: {eval_idx}")
    
    # Get camera parameters
    ref_c2w = parser.camtoworlds[ref_idx]
    ref_cam_id = parser.camera_ids[ref_idx]
    ref_K = parser.Ks_dict[ref_cam_id]
    ref_width, ref_height = parser.imsize_dict[ref_cam_id]
    
    eval_c2w = parser.camtoworlds[eval_idx]
    eval_cam_id = parser.camera_ids[eval_idx]
    eval_K = parser.Ks_dict[eval_cam_id]
    eval_width, eval_height = parser.imsize_dict[eval_cam_id]
    
    print(f"  Reference resolution: {ref_width}x{ref_height}")
    print(f"  Evaluation resolution: {eval_width}x{eval_height}")
    
    # Load scribbles (resized to match rendered feature resolution)
    pos_mask = load_scribble_mask(pos_scribble_path, (ref_width, ref_height))
    neg_mask = load_scribble_mask(neg_scribble_path, (ref_width, ref_height))
    
    print(f"  Positive scribble pixels: {pos_mask.sum()}")
    print(f"  Negative scribble pixels: {neg_mask.sum()}")
    
    if pos_mask.sum() == 0:
        print_yellow("  Warning: No positive scribble pixels after resizing")
        return None
    if neg_mask.sum() == 0:
        print_yellow("  Warning: No negative scribble pixels after resizing")
        return None
    
    selected_clusters: list[int] = []
    selected_scene_level = scene_level

    # Choose evaluation mode
    if mode == "3d":
        # ===== 3D Cluster-based Segmentation =====
        if auto_select:
            print("  [3D Mode] Automatically selecting scene level and clusters")
        else:
            print(f"  [3D Mode] Using scene level {scene_level}")
        
        # Load label matrix from clustering directory
        clustering_dir = os.path.join(scene_result_dir, "clustering")
        label_matrix = load_label_matrix(clustering_dir)
        
        if label_matrix is None:
            print_yellow(f"  Warning: Label matrix not found in {clustering_dir}")
            print_yellow("  Please run utils_postprocess_direct.py first to generate clustering results")
            return None
        
        print(f"  Loaded label matrix: {label_matrix.shape}")
        
        if not auto_select and (scene_level < 1 or scene_level > label_matrix.shape[1]):
            print_yellow(
                f"  Warning: Scene level {scene_level} is outside available "
                f"levels 1-{label_matrix.shape[1]}"
            )
            return None
        
        # Get Gaussian means (keep on GPU for fast computation)
        means_gpu = splats["means"]  # [N, 3] on GPU
        
        # Unproject positive scribble to find corresponding 3D Gaussians (GPU accelerated)
        print("  Unprojecting positive scribble to 3D (GPU)...")
        pos_point_indices = unproject_mask_to_3d_points_gpu(
            pos_mask, ref_c2w, ref_K, means_gpu,
            sample_stride=4,
            pixel_radius=5.0,  # Match points within 5 pixels
            device=device,
        )
        print(f"  Found {len(pos_point_indices)} positive 3D points")
        
        # Unproject negative scribble (GPU accelerated)
        print("  Unprojecting negative scribble to 3D (GPU)...")
        neg_point_indices = unproject_mask_to_3d_points_gpu(
            neg_mask, ref_c2w, ref_K, means_gpu,
            sample_stride=4,
            pixel_radius=5.0,
            device=device,
        )
        print(f"  Found {len(neg_point_indices)} negative 3D points")
        
        if len(pos_point_indices) == 0:
            print_yellow("  Warning: No 3D points found for positive scribble")
            return None
        
        if auto_select:
            selected_scene_level, selected_clusters, cluster_scores = (
                select_clusters_from_scribbles(
                    pos_point_indices,
                    neg_point_indices,
                    label_matrix,
                    max_top_k=top_k,
                    score_ratio=cluster_score_ratio,
                    level_score_margin=level_score_margin,
                )
            )
        else:
            cluster_scores = find_best_cluster_from_scribbles(
                pos_point_indices, neg_point_indices, label_matrix, scene_level
            )
            selected_clusters = [c[0] for c in cluster_scores[:top_k]]
        
        if not cluster_scores:
            print_yellow("  Warning: Could not find valid cluster")
            return None
        
        if len(selected_clusters) > 1:
            print(f"  Selected clusters: {selected_clusters}")
            scores_str = ", ".join(
                f"{c[0]}({c[1]:.0f})" for c in cluster_scores[:len(selected_clusters)]
            )
            print(f"  Cluster scores: {scores_str}")
        
        # Render the cluster mask at evaluation view
        cluster_str = str(selected_clusters[0]) if len(selected_clusters) == 1 else str(selected_clusters)
        print(f"  Rendering cluster {cluster_str} mask at evaluation view...")
        pred_mask = render_cluster_mask(
            splats, label_matrix, selected_clusters, selected_scene_level,
            eval_c2w, eval_K, eval_width, eval_height, device
        )
        
    else:
        # ===== 2D Feature-based Segmentation =====
        # Render features at reference view
        print(f"  [2D Mode] Rendering features at scene level {scene_level}...")
        ref_features = render_features(
            splats, ref_c2w, ref_K, ref_width, ref_height,
            scene_level=scene_level, device=device
        )  # [H, W, feat_dim]
        
        # Compute mean features for positive and negative scribbles
        pos_pixels = ref_features[pos_mask]  # [N_pos, feat_dim]
        neg_pixels = ref_features[neg_mask]  # [N_neg, feat_dim]
        
        pos_feat = pos_pixels.mean(dim=0)  # [feat_dim]
        neg_feat = neg_pixels.mean(dim=0)  # [feat_dim]
        
        print(f"  Positive prototype norm: {pos_feat.norm().item():.4f}")
        print(f"  Negative prototype norm: {neg_feat.norm().item():.4f}")
        
        # Render features at evaluation view
        print("  Rendering features at evaluation view...")
        eval_features = render_features(
            splats, eval_c2w, eval_K, eval_width, eval_height,
            scene_level=scene_level, device=device
        )  # [H, W, feat_dim]
        
        # Compute segmentation mask
        print("  Computing segmentation mask...")
        pred_mask = compute_segmentation_mask(eval_features, pos_feat, neg_feat, threshold=0.0)
    
    # Load GT mask
    gt_mask = load_gt_mask(gt_mask_path, (eval_width, eval_height))
    
    # Compute metrics
    metrics = compute_metrics(pred_mask, gt_mask)
    metrics["example"] = {
        "reference_image": ref_image_name,
        "evaluation_image": eval_image_name,
        "scene_level": int(selected_scene_level),
        "mode": mode,
        "selected_clusters": [int(cluster_id) for cluster_id in selected_clusters],
        "iou": float(metrics["iou"]),
        "accuracy": float(metrics["acc"]),
    }
    
    print_green(f"  IoU: {metrics['iou']:.4f}")
    print_green(f"  Accuracy: {metrics['acc']:.4f}")
    
    # Save visualization if requested
    if save_visualization and vis_output_dir:
        os.makedirs(vis_output_dir, exist_ok=True)
        
        # Create visualization
        mode_suffix = f"_{mode}" if mode == "3d" else ""
        vis_path = os.path.join(vis_output_dir, f"{scene_name}_result{mode_suffix}.png")
        
        # Load original eval image for visualization
        eval_img_path = os.path.join(masks_dir, eval_image_name)
        if os.path.exists(eval_img_path):
            eval_img = np.array(Image.open(eval_img_path).resize((eval_width, eval_height)))
        else:
            eval_img = np.zeros((eval_height, eval_width, 3), dtype=np.uint8)
        
        # Create side-by-side visualization
        # [Original | GT Mask | Predicted Mask | Overlay]
        gt_vis = np.stack([gt_mask * 255] * 3, axis=2).astype(np.uint8)
        pred_vis = np.stack([pred_mask * 255] * 3, axis=2).astype(np.uint8)
        
        # Overlay: Green for TP, Red for FP, Blue for FN
        overlay = eval_img.copy()
        tp = pred_mask & gt_mask
        fp = pred_mask & ~gt_mask
        fn = ~pred_mask & gt_mask
        overlay[tp] = [0, 255, 0]  # Green: True Positive
        overlay[fp] = [255, 0, 0]  # Red: False Positive
        overlay[fn] = [0, 0, 255]  # Blue: False Negative
        
        canvas = np.concatenate([eval_img, gt_vis, pred_vis, overlay], axis=1)
        imageio.imwrite(vis_path, canvas)
        print(f"  Saved visualization: {vis_path}")
    
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="NVOS Benchmark Evaluation for Hierarchical Feature GS"
    )
    parser.add_argument(
        "--results_dir", type=str,
        default="outputs/nvos",
        help="Base directory containing trained models"
    )
    parser.add_argument(
        "--nvos_dir", type=str,
        default="data/llff/NVOS",
        help="NVOS dataset directory"
    )
    parser.add_argument(
        "--llff_dir", type=str,
        default="data/llff",
        help="LLFF dataset directory for COLMAP data"
    )
    parser.add_argument(
        "--level", type=int, default=1,
        help="1-based scene level to use for evaluation (default: 1)"
    )
    parser.add_argument(
        "--factor", type=int, default=2,
        help="Image downsampling factor (default: 4)"
    )
    parser.add_argument(
        "--save_vis", action="store_true",
        help="Save visualization images"
    )
    parser.add_argument(
        "--vis_dir", type=str, default=None,
        help="Directory for visualization output"
    )
    parser.add_argument(
        "--report_dir", type=str, default=None,
        help="Directory for metrics.json and metrics.txt"
    )
    parser.add_argument(
        "--scenes", type=str, nargs='+', default=None,
        help="Specific scenes to evaluate (default: all)"
    )
    parser.add_argument(
        "--mode", type=str, default="2d", choices=["2d", "3d"],
        help="Evaluation mode: '2d' (feature similarity) or '3d' (cluster-based)"
    )
    parser.add_argument(
        "--top_k", type=int, default=1,
        help="Number of top clusters to combine in 3D mode (default: 1)"
    )
    parser.add_argument(
        "--auto_select", action="store_true",
        help="Select the scene level and clusters from the input scribbles"
    )
    parser.add_argument(
        "--cluster_score_ratio", type=float, default=0.031,
        help="Minimum cluster score relative to the best score (default: 0.031)"
    )
    parser.add_argument(
        "--level_score_margin", type=float, default=0.02,
        help="Relative margin for preferring a coarser scene level (default: 0.02)"
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top_k must be at least 1")
    if not 0.0 <= args.cluster_score_ratio <= 1.0:
        parser.error("--cluster_score_ratio must be between 0 and 1")
    if not 0.0 <= args.level_score_margin < 1.0:
        parser.error("--level_score_margin must be in [0, 1)")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("="*60)
    print_cyan("NVOS Benchmark Evaluation")
    print("="*60)
    print(f"Results directory: {args.results_dir}")
    print(f"NVOS directory: {args.nvos_dir}")
    print(f"LLFF directory: {args.llff_dir}")
    print(f"Hierarchical level: {args.level}")
    print(f"Image factor: {args.factor}")
    print(f"Evaluation mode: {args.mode}")
    if args.mode == "3d":
        print(f"Top-k clusters: {args.top_k}")
        print(f"Automatic selection: {args.auto_select}")
    print(f"Device: {device}")
    
    # Find all scenes
    reference_dir = os.path.join(args.nvos_dir, "reference_image")
    if not os.path.exists(reference_dir):
        print(f"Error: Reference image directory not found: {reference_dir}")
        sys.exit(1)
    
    if args.scenes:
        scenes = args.scenes
    else:
        scenes = sorted([d for d in os.listdir(reference_dir) 
                        if os.path.isdir(os.path.join(reference_dir, d))])
    
    print(f"Scenes to evaluate: {scenes}")
    
    # Setup visualization directory
    vis_dir = args.vis_dir
    if args.save_vis and vis_dir is None:
        vis_dir = os.path.join(args.results_dir, "nvos_visualizations")
    
    # Evaluate each scene
    all_metrics = {}
    for scene in scenes:
        metrics = evaluate_scene(
            scene_name=scene,
            results_dir=args.results_dir,
            nvos_base_dir=args.nvos_dir,
            llff_data_dir=args.llff_dir,
            scene_level=args.level,
            factor=args.factor,
            device=device,
            save_visualization=args.save_vis,
            vis_output_dir=vis_dir,
            mode=args.mode,
            top_k=args.top_k,
            auto_select=args.auto_select,
            cluster_score_ratio=args.cluster_score_ratio,
            level_score_margin=args.level_score_margin,
        )
        
        if metrics is not None:
            all_metrics[scene] = metrics
    
    # Compute and print aggregate metrics
    print("\n" + "="*60)
    print_cyan("NVOS Benchmark Results Summary")
    print("="*60)
    
    if not all_metrics:
        print_yellow("No scenes were successfully evaluated.")
        if args.report_dir:
            write_evaluation_report(
                args.report_dir,
                "nvos",
                {"settings": vars(args), "scenes": {}, "overall": {}},
            )
        return
    
    # Print per-scene metrics
    print(f"\n{'Scene':<20} {'IoU':>10} {'Accuracy':>10}")
    print("-" * 42)
    for scene, metrics in all_metrics.items():
        print(f"{scene:<20} {metrics['iou']:>10.4f} {metrics['acc']:>10.4f}")
    
    # Compute averages
    avg_iou = np.mean([m['iou'] for m in all_metrics.values()])
    avg_acc = np.mean([m['acc'] for m in all_metrics.values()])
    
    print("-" * 42)
    print_green(f"{'Average':<20} {avg_iou:>10.4f} {avg_acc:>10.4f}")
    print()
    
    # Print final summary in green
    print_green(f"✅ Evaluated {len(all_metrics)}/{len(scenes)} scenes")
    print_green(f"📊 Mean IoU: {avg_iou:.4f}")
    print_green(f"📊 Mean Accuracy: {avg_acc:.4f}")

    if args.report_dir:
        scene_reports = {
            scene: {
                "summary": {
                    "IoU": float(metrics["iou"]),
                    "accuracy": float(metrics["acc"]),
                },
                "examples": [metrics["example"]],
            }
            for scene, metrics in all_metrics.items()
        }
        write_evaluation_report(
            args.report_dir,
            "nvos",
            {
                "settings": vars(args),
                "scenes": scene_reports,
                "overall": {"IoU": float(avg_iou), "accuracy": float(avg_acc)},
            },
        )


if __name__ == "__main__":
    main()
