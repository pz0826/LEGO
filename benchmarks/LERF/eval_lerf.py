#!/usr/bin/env python3
"""
LERF Benchmark Evaluation Script for Hierarchical GS

This script evaluates hierarchical feature GS models on the LERF open-vocabulary
grounding and segmentation benchmark.

Tasks:
- Grounding: Localization accuracy (mAcc) - predicted point within GT bbox
- Segmentation: Mean IoU between predicted mask and GT mask

Pipeline:
1. Load trained hierarchical feature model and clustering results
2. For each evaluation frame:
   a. Load GT annotations (text prompts, bboxes, polygon masks)
   b. For each query prompt:
      - Encode text with CLIP
      - Compute similarity with all clusters at each level (1-3)
      - Render similarity maps using cluster labels
      - Select best level based on max activation
      - Extract peak point for grounding
      - Binarize mask for segmentation
   c. Compute metrics against GT
3. Output per-frame and aggregate metrics with visualizations
"""

import os
import sys
import glob
import json
import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Enable HuggingFace offline mode to use cached models
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from gsplat.rendering import rasterization_2dgs
from lego.data.colmap_direct import Parser
from lego.evaluation import write_evaluation_report
from lego.levels import checkpoint_scene_levels, labels_at_scene_level
from lego.scene_graph.artifacts import load_clustering_artifacts
from lego.semantics.clip import load_openclip_model


# ANSI color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    CYAN = '\033[96m'
    BOLD = '\033[1m'
    RESET = '\033[0m'


def print_green(msg: str):
    print(f"{Colors.GREEN}{msg}{Colors.RESET}")


def print_cyan(msg: str):
    print(f"{Colors.CYAN}{msg}{Colors.RESET}")


def print_yellow(msg: str):
    print(f"{Colors.YELLOW}{msg}{Colors.RESET}")


def polygon_to_mask(shape: Tuple[int, int], polygon: List[List[float]]) -> np.ndarray:
    """Convert polygon coordinates to binary mask."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def stack_mask(mask1: np.ndarray, mask2: np.ndarray) -> np.ndarray:
    """Combine two masks with OR operation."""
    return np.logical_or(mask1, mask2)


def load_lerf_gt(json_folder: str, output_path: str = None) -> Tuple[Dict, Tuple[int, int], List[str]]:
    """
    Load LERF ground truth annotations.
    
    GT format:
        file name: frame_xxxxx.json
        file content: Contains 'info' (name, width, height) and 'objects' (category, bbox, segmentation)
    
    Returns:
        gt_ann: Dict[str, Dict] - {frame_idx_str: {label: {'bboxes': array, 'mask': array}}}
        image_shape: (height, width)
        img_paths: List of image file paths
    """
    gt_json_paths = sorted(glob.glob(os.path.join(json_folder, 'frame_*.json')))
    img_paths = sorted(glob.glob(os.path.join(json_folder, 'frame_*.jpg')))
    
    gt_ann = {}
    h, w = None, None
    
    for js_path in gt_json_paths:
        img_ann = defaultdict(dict)
        with open(js_path, 'r') as f:
            gt_data = json.load(f)
        
        h, w = gt_data['info']['height'], gt_data['info']['width']
        # Extract frame index from filename: frame_00041.jpg -> 40 (0-indexed)
        frame_name = gt_data['info']['name']
        idx = int(frame_name.split('_')[-1].split('.jpg')[0]) - 1
        
        for prompt_data in gt_data["objects"]:
            label = prompt_data['category']
            box = np.asarray(prompt_data['bbox']).reshape(-1)  # [x1, y1, x2, y2]
            mask = polygon_to_mask((h, w), prompt_data['segmentation'])
            
            if img_ann[label].get('mask', None) is not None:
                mask = stack_mask(img_ann[label]['mask'], mask)
                img_ann[label]['bboxes'] = np.concatenate(
                    [img_ann[label]['bboxes'].reshape(-1, 4), box.reshape(-1, 4)], axis=0
                )
            else:
                img_ann[label]['bboxes'] = box
            img_ann[label]['mask'] = mask
        
        gt_ann[f'{idx}'] = img_ann
        
        # Save GT masks for visualization
        if output_path:
            gt_dir = Path(output_path)
            gt_dir.mkdir(exist_ok=True, parents=True)
            frame_stem = frame_name.split('.jpg')[0]
            for label, data in img_ann.items():
                safe_label = label.replace(' ', '_').replace('/', '_')[:30]
                mask_path = gt_dir / f'gt_{frame_stem}_{safe_label}.png'
                cv2.imwrite(str(mask_path), (data['mask'] * 255).astype(np.uint8))
    
    return gt_ann, (h, w), img_paths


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
    
    result = {}
    for k, v in splats.items():
        if isinstance(v, torch.Tensor):
            result[k] = v.to(device)
        else:
            result[k] = v
    
    print(f"  Loaded {len(result['means'])} Gaussians")
    print(f"  Hierarchical features shape: {result['hiera_feat'].shape}")
    
    return result


def load_clustering_data(
    clustering_dir: str, 
    device: str = "cuda"
) -> Tuple[Optional[np.ndarray], Optional[torch.Tensor], Optional[List[int]]]:
    """Load clustering data (label_matrix, cluster_features, cluster_ids)."""
    try:
        label_matrix = load_clustering_artifacts(clustering_dir).label_matrix
        print(f"  Loaded label_matrix: {label_matrix.shape}")
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        print(f"  Warning: could not load clustering artifacts: {exc}")
        return None, None, None
    
    # Load cluster features (CLIP)
    cluster_features_path = os.path.join(clustering_dir, "cluster_features_CLIP.npz")
    if os.path.exists(cluster_features_path):
        data = np.load(cluster_features_path)
        cluster_features = torch.from_numpy(data['cluster_features']).to(device)
        cluster_ids = data['cluster_ids'].tolist()
        print(f"  Loaded cluster_features (CLIP): {cluster_features.shape}")
    else:
        print("  Warning: cluster_features_CLIP.npz not found")
        return label_matrix, None, None
    
    return label_matrix, cluster_features, cluster_ids


def find_latest_hiera_checkpoint(ckpt_dir: str) -> Optional[str]:
    """Find the latest hierarchical feature checkpoint."""
    pattern = os.path.join(ckpt_dir, "ckpt_hiera_*.pt")
    ckpts = glob.glob(pattern)
    
    if not ckpts:
        pattern = os.path.join(ckpt_dir, "ckpt_*.pt")
        ckpts = glob.glob(pattern)
        if not ckpts:
            return None
        for ckpt in sorted(ckpts, reverse=True):
            try:
                data = torch.load(ckpt, map_location='cpu')
                if 'splats' in data and 'hiera_feat' in data['splats']:
                    return ckpt
            except Exception:
                continue
        return None
    
    def get_step(path):
        basename = os.path.basename(path)
        parts = basename.replace('ckpt_hiera_', '').replace('.pt', '').split('_')
        try:
            return int(parts[0])
        except Exception:
            return 0
    
    ckpts.sort(key=get_step, reverse=True)
    return ckpts[0]


def find_image_index(parser: Parser, image_name: str) -> int:
    """Find the index of an image in the parser's image list."""
    import re
    
    # Try different matching strategies
    image_basename = os.path.basename(image_name)
    
    for i, name in enumerate(parser.image_names):
        if name == image_name or os.path.basename(name) == image_basename:
            return i
        if os.path.basename(name).lower() == image_basename.lower():
            return i
    
    # If not found by name, try to extract index from frame_XXXXX format
    # e.g., frame_00022.jpg -> index 21 (22-1, 0-based)
    match = re.match(r'frame_(\d+)', image_basename)
    if match:
        frame_num = int(match.group(1))  # e.g., 22
        # frame_num is 1-based, convert to 0-based index
        idx = frame_num - 1
        if 0 <= idx < len(parser.image_names):
            return idx
        else:
            raise ValueError(f"Frame index {frame_num} out of range (1-{len(parser.image_names)})")
    
    raise ValueError(f"Image '{image_name}' not found in parser")


def encode_text_query(
    model, 
    tokenizer, 
    query: str, 
    device: str = "cuda"
) -> torch.Tensor:
    """Encode text query using CLIP."""
    texts = [f"a photo of {query}"]
    tokenized = tokenizer(texts).to(device)
    
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16):
            text_features = model.encode_text(tokenized)
    
    text_features = F.normalize(text_features.float(), p=2, dim=-1)
    return text_features


def compute_cluster_similarities(
    label_matrix: np.ndarray,
    cluster_features: torch.Tensor,
    cluster_ids: List[int],
    text_features: torch.Tensor,
    scene_level: int,
) -> Dict[int, float]:
    """
    Compute similarity between each cluster and text features.
    
    Args:
        label_matrix: [N, num_levels] cluster labels
        cluster_features: [num_clusters, D] cluster feature vectors
        cluster_ids: list of cluster IDs
        text_features: [1, D] text feature vector
        scene_level: 1-based scene level
        
    Returns:
        cluster_similarities: Dict[cluster_id, similarity]
    """
    # Get unique cluster IDs at this level
    level_labels = labels_at_scene_level(label_matrix, scene_level)
    unique_clusters = np.unique(level_labels[level_labels >= 0])
    
    # Create cluster_id to index mapping
    cluster_id_to_idx = {cid: idx for idx, cid in enumerate(cluster_ids)}
    
    cluster_similarities = {}
    for cluster_id in unique_clusters:
        if cluster_id not in cluster_id_to_idx:
            continue
        
        cluster_idx = cluster_id_to_idx[cluster_id]
        cluster_feat = cluster_features[cluster_idx:cluster_idx+1]  # [1, D]
        
        # Cosine similarity
        similarity = (cluster_feat @ text_features.T).item()
        cluster_similarities[int(cluster_id)] = similarity
    
    return cluster_similarities


def select_top_clusters(
    cluster_similarities: Dict[int, float],
    threshold_ratio: float = 0.9,
) -> List[int]:
    """
    Select clusters with similarity >= threshold_ratio * max_similarity.
    
    Args:
        cluster_similarities: Dict[cluster_id, similarity]
        threshold_ratio: ratio of max similarity to use as threshold
        
    Returns:
        selected_cluster_ids: List of selected cluster IDs
    """
    if not cluster_similarities:
        return []
    
    max_sim = max(cluster_similarities.values())
    threshold = threshold_ratio * max_sim
    
    selected = [cid for cid, sim in cluster_similarities.items() if sim >= threshold]
    return selected


@torch.no_grad()
def render_similarity_map(
    splats: Dict[str, torch.Tensor],
    label_matrix: np.ndarray,
    cluster_similarities: Dict[int, float],
    scene_level: int,
    camtoworld: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Render similarity map for a given level using pre-computed cluster similarities.
    
    Returns:
        similarity_map: [H, W] tensor of similarity values
    """
    means = splats["means"]
    quats = splats["quats"]
    scales = torch.exp(splats["scales"])
    opacities = torch.sigmoid(splats["opacities"])
    
    N = len(means)
    level_labels = labels_at_scene_level(label_matrix, scene_level)
    
    # Initialize colors with zeros
    colors = torch.zeros(N, 1, device=device)
    
    for cluster_id, similarity in cluster_similarities.items():
        mask = (level_labels == cluster_id)
        colors[mask, 0] = similarity
    
    # Prepare camera matrices
    c2w = torch.from_numpy(camtoworld).float().to(device).unsqueeze(0)
    K_tensor = torch.from_numpy(K).float().to(device).unsqueeze(0)
    viewmat = torch.linalg.inv(c2w)
    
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
    
    similarity_map = render_colors[0, :, :, 0]  # [H, W]
    return similarity_map


@torch.no_grad()
def render_cluster_mask(
    splats: Dict[str, torch.Tensor],
    label_matrix: np.ndarray,
    selected_cluster_ids: List[int],
    scene_level: int,
    camtoworld: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    device: str = "cuda",
) -> np.ndarray:
    """
    Render binary mask for selected clusters.
    
    Args:
        splats: Model parameters
        label_matrix: [N, num_levels] cluster labels
        selected_cluster_ids: List of cluster IDs to include in mask
        scene_level: 1-based scene level
        camtoworld: [4, 4] camera-to-world transformation
        K: [3, 3] camera intrinsics
        width: Image width
        height: Image height
        device: Device to use
        
    Returns:
        mask: [H, W] boolean mask
    """
    means = splats["means"]
    quats = splats["quats"]
    scales = torch.exp(splats["scales"])
    opacities = torch.sigmoid(splats["opacities"])
    
    len(means)
    level_labels = labels_at_scene_level(label_matrix, scene_level)
    
    # Create binary colors: 1.0 for selected clusters, 0.0 for others
    cluster_mask = np.isin(level_labels, selected_cluster_ids)
    colors = torch.from_numpy(cluster_mask.astype(np.float32)).to(device).unsqueeze(1)  # [N, 1]
    
    # Prepare camera matrices
    c2w = torch.from_numpy(camtoworld).float().to(device).unsqueeze(0)
    K_tensor = torch.from_numpy(K).float().to(device).unsqueeze(0)
    viewmat = torch.linalg.inv(c2w)
    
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
    
    # Binarize: pixels with value > 0.5 are part of the mask
    rendered = render_colors[0, :, :, 0].cpu().numpy()
    mask = rendered > 0.5
    
    return mask


def smooth_similarity_map(sim_map: np.ndarray, kernel_size: int = 30) -> np.ndarray:
    """Apply box filter smoothing to similarity map."""
    kernel = np.ones((kernel_size, kernel_size)) / (kernel_size ** 2)
    smoothed = cv2.filter2D(sim_map, -1, kernel)
    return 0.5 * (smoothed + sim_map)


def smoothing_kernel_size(image_shape: Tuple[int, int], kernel_ratio: float) -> int:
    """Convert a short-side ratio to a square pixel kernel."""
    if kernel_ratio <= 0:
        raise ValueError("smoothing_kernel_ratio must be positive")
    height, width = image_shape
    return max(1, int(round(kernel_ratio * min(height, width))))


def find_peak_point(sim_map: np.ndarray) -> np.ndarray:
    """Find the peak point (maximum activation) in the similarity map."""
    max_val = sim_map.max()
    coords = np.where(sim_map == max_val)
    # Return as (x, y) coordinates - note: np.where returns (y, x)
    return np.array([coords[1][0], coords[0][0]])


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute IoU between predicted and GT masks."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    
    intersection = (pred & gt).sum()
    union = (pred | gt).sum()
    
    return intersection / (union + 1e-8)


def check_point_in_bbox(point: np.ndarray, bboxes: np.ndarray) -> bool:
    """Check if point is inside any of the bounding boxes."""
    x, y = point
    for box in bboxes.reshape(-1, 4):
        x1, y1, x2, y2 = box
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)
        if x_min <= x <= x_max and y_min <= y <= y_max:
            return True
    return False


def save_vis_result(
    rgb_img: np.ndarray,
    sim_maps: List[np.ndarray],  # [level1, level2, level3]
    pred_mask: np.ndarray,
    pred_point: np.ndarray,
    gt_mask: np.ndarray,
    gt_bboxes: np.ndarray,
    chosen_level_index: int,
    output_dir: Path,
    frame_name: str,
    query: str,
):
    """Save visualization results."""
    output_dir.mkdir(exist_ok=True, parents=True)
    
    h, w = rgb_img.shape[:2]
    
    # Create figure with subplots
    n_levels = len(sim_maps)
    n_cols = n_levels + 1  # levels + grounding column
    fig, axes = plt.subplots(2, max(n_cols, 4), figsize=(5 * max(n_cols, 4), 10))
    
    # Row 1: Similarity maps for each level + chosen level with point
    for i, sim_map in enumerate(sim_maps):
        ax = axes[0, i]
        ax.imshow(rgb_img)
        
        # Normalize and apply colormap
        sim_norm = (sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8)
        sim_colored = plt.cm.turbo(sim_norm)[:, :, :3]
        
        # Overlay with alpha
        overlay = (rgb_img / 255.0) * 0.3 + sim_colored * 0.7
        ax.imshow(overlay)
        ax.set_title(f'Scene Level {i+1} ({"Chosen" if i == chosen_level_index else ""})')
        ax.axis('off')
    
    # Chosen level with point and bbox
    ax = axes[0, n_levels]
    ax.imshow(rgb_img)
    
    # Draw bboxes
    for box in gt_bboxes.reshape(-1, 4):
        x1, y1, x2, y2 = box
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                              fill=False, edgecolor='green', linewidth=2)
        ax.add_patch(rect)
    
    # Draw predicted point
    ax.scatter([pred_point[0]], [pred_point[1]], c='red', s=200, marker='x', linewidths=3)
    ax.set_title(f'Grounding (Scene Level {chosen_level_index+1})')
    ax.axis('off')
    
    # Row 2: GT mask, Predicted mask, Overlay, Binary mask
    axes[1, 0].imshow(gt_mask, cmap='gray')
    axes[1, 0].set_title('GT Mask')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(pred_mask, cmap='gray')
    axes[1, 1].set_title('Predicted Mask')
    axes[1, 1].axis('off')
    
    # Overlay: TP=green, FP=red, FN=blue
    overlay = rgb_img.copy().astype(float) / 255.0
    tp = pred_mask & gt_mask
    fp = pred_mask & ~gt_mask
    fn = ~pred_mask & gt_mask
    overlay[tp] = [0, 1, 0]
    overlay[fp] = [1, 0, 0]
    overlay[fn] = [0, 0, 1]
    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title('Overlap (G=TP, R=FP, B=FN)')
    axes[1, 2].axis('off')
    
    # Similarity heatmap overlay for chosen level
    sim_map = sim_maps[chosen_level_index]
    sim_norm = (sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8)
    sim_colored = plt.cm.turbo(sim_norm)[:, :, :3]
    mask_show = pred_mask.astype(bool)
    
    composite = np.zeros_like(rgb_img, dtype=float)
    composite[~mask_show] = (rgb_img[~mask_show] / 255.0) * 0.4
    composite[mask_show] = sim_colored[mask_show]
    axes[1, 3].imshow(composite)
    axes[1, 3].set_title('Segmentation Result')
    axes[1, 3].axis('off')
    
    # Hide unused subplots
    total_cols = axes.shape[1]
    for c in range(n_levels + 1, total_cols):
        axes[0, c].axis('off')
    for c in range(4, total_cols):
        axes[1, c].axis('off')
    
    plt.suptitle(f'{frame_name}: "{query}"', fontsize=14)
    plt.tight_layout()
    
    # Save
    safe_query = query.replace(' ', '_').replace('/', '_')[:30]
    save_path = output_dir / f'{frame_name}_{safe_query}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also save binary mask
    mask_path = output_dir / f'{frame_name}_{safe_query}_mask.png'
    cv2.imwrite(str(mask_path), (pred_mask * 255).astype(np.uint8))


def evaluate_scene(
    scene_name: str,
    results_dir: str,
    lerf_label_dir: str,
    lerf_data_dir: str,
    num_levels: int = 3,
    cluster_thresh_ratio: float = 0.9,
    factor: int = 4,
    smoothing_kernel_ratio: float = 0.0535,
    device: str = "cuda",
    do_save_vis: bool = False,
    vis_output_dir: str = None,
) -> Optional[Dict]:
    """
    Evaluate a single LERF scene.
    
    Returns:
        Dict with 'iou_list', 'acc_list', 'chosen_levels' for all queries
    """
    print(f"\n{'='*60}")
    print_cyan(f"Evaluating scene: {scene_name}")
    print(f"{'='*60}")
    
    # Paths
    scene_result_dir = os.path.join(results_dir, scene_name)
    ckpt_dir = os.path.join(scene_result_dir, "ckpts")
    clustering_dir = os.path.join(scene_result_dir, "clustering")
    label_dir = os.path.join(lerf_label_dir, scene_name)
    data_dir = os.path.join(lerf_data_dir, scene_name)
    
    # Check paths
    if not os.path.exists(ckpt_dir):
        print_yellow(f"  Warning: Checkpoint directory not found: {ckpt_dir}")
        return None
    
    if not os.path.exists(label_dir):
        print_yellow(f"  Warning: Label directory not found: {label_dir}")
        return None
    
    if not os.path.exists(data_dir):
        print_yellow(f"  Warning: Data directory not found: {data_dir}")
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
    
    # Load clustering data
    label_matrix, cluster_features, cluster_ids = load_clustering_data(clustering_dir, device)
    if label_matrix is None or cluster_features is None:
        print_yellow("  Warning: Failed to load clustering data")
        return None
    
    # Load COLMAP data
    try:
        parser = Parser(data_dir=data_dir, factor=factor, normalize=True, test_every=8)
    except Exception as e:
        print_yellow(f"  Warning: Failed to load COLMAP data: {e}")
        return None
    
    # Load CLIP model
    clip_model, _, tokenizer = load_openclip_model(device)
    
    # Load GT annotations
    output_path = vis_output_dir if do_save_vis else None
    gt_ann, image_shape, img_paths = load_lerf_gt(label_dir, output_path)
    eval_indices = [int(idx) for idx in gt_ann.keys()]
    
    print(f"  Evaluation frames: {len(eval_indices)}")
    print(f"  Image shape: {image_shape}")
    
    # Evaluate each frame
    all_ious = []
    all_accs = []
    all_levels = []
    examples = []
    
    for frame_idx in tqdm(eval_indices, desc="Evaluating frames"):
        img_ann = gt_ann[f'{frame_idx}']
        
        # Get frame info
        frame_name = f"frame_{frame_idx+1:05d}"
        
        # Find corresponding image in parser
        try:
            # LERF images are typically named frame_XXXXX.jpg
            img_name = f"frame_{frame_idx+1:05d}.jpg"
            cam_idx = find_image_index(parser, img_name)
        except ValueError:
            print_yellow(f"    Warning: Could not find camera index for {img_name}")
            continue
        
        # Get camera parameters
        c2w = parser.camtoworlds[cam_idx]
        cam_id = parser.camera_ids[cam_idx]
        K = parser.Ks_dict[cam_id]
        width, height = parser.imsize_dict[cam_id]
        smoothing_kernel = smoothing_kernel_size(
            (height, width), smoothing_kernel_ratio
        )
        if frame_idx == eval_indices[0]:
            print(
                f"  Smoothing kernel: {smoothing_kernel}px "
                f"(ratio={smoothing_kernel_ratio:g})"
            )
        
        # Load RGB image for visualization
        rgb_img = None
        if do_save_vis:
            img_path = os.path.join(label_dir, f"frame_{frame_idx+1:05d}.jpg")
            if os.path.exists(img_path):
                rgb_img = cv2.imread(img_path)
                rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
                rgb_img = cv2.resize(rgb_img, (width, height))
        
        # Process each query
        for query_label, query_data in img_ann.items():
            gt_mask = query_data['mask']
            gt_bboxes = query_data['bboxes']
            
            # Resize GT to match rendered resolution
            if gt_mask.shape != (height, width):
                gt_mask = cv2.resize(gt_mask.astype(np.uint8), (width, height), 
                                     interpolation=cv2.INTER_NEAREST).astype(bool)
                # Scale bboxes
                scale_x = width / image_shape[1]
                scale_y = height / image_shape[0]
                gt_bboxes = gt_bboxes.copy().reshape(-1, 4)
                gt_bboxes[:, [0, 2]] *= scale_x
                gt_bboxes[:, [1, 3]] *= scale_y
            
            # Encode text query
            text_features = encode_text_query(clip_model, tokenizer, query_label, device)
            
            # Compute cluster similarities and render similarity maps for each level
            sim_maps = []
            cluster_sims_per_level = []
            
            scene_levels = list(range(1, min(num_levels, label_matrix.shape[1]) + 1))
            for scene_level in scene_levels:
                # Compute cluster similarities
                cluster_sims = compute_cluster_similarities(
                    label_matrix, cluster_features, cluster_ids,
                    text_features, scene_level
                )
                cluster_sims_per_level.append(cluster_sims)
                
                # Render similarity map
                sim_map = render_similarity_map(
                    splats, label_matrix, cluster_sims,
                    scene_level, c2w, K, width, height, device
                )
                sim_maps.append(sim_map.cpu().numpy())
            
            # Smooth and find best level based on max activation
            smoothed_maps = [
                smooth_similarity_map(sm, smoothing_kernel) for sm in sim_maps
            ]
            max_scores = [sm.max() for sm in smoothed_maps]
            chosen_level_index = int(np.argmax(max_scores))
            chosen_scene_level = scene_levels[chosen_level_index]
            
            # Get predictions from chosen level
            chosen_map = smoothed_maps[chosen_level_index]
            
            # Grounding: find peak point in smoothed similarity map
            pred_point = find_peak_point(chosen_map)
            is_correct = check_point_in_bbox(pred_point, gt_bboxes)
            
            # Segmentation: select top clusters based on similarity
            # Keep clusters with similarity >= threshold_ratio * max_similarity
            cluster_sims = cluster_sims_per_level[chosen_level_index]
            selected_clusters = select_top_clusters(cluster_sims, threshold_ratio=cluster_thresh_ratio)
            
            # Render mask from selected clusters
            pred_mask = render_cluster_mask(
                splats, label_matrix, selected_clusters, chosen_scene_level,
                c2w, K, width, height, device
            )
            
            # Compute IoU
            iou = compute_iou(pred_mask, gt_mask)
            
            all_ious.append(iou)
            all_accs.append(1.0 if is_correct else 0.0)
            all_levels.append(chosen_scene_level)
            examples.append({
                "frame_index": int(frame_idx),
                "frame_name": frame_name,
                "query": query_label,
                "scene_level": int(chosen_scene_level),
                "iou": float(iou),
                "grounding_accuracy": float(is_correct),
                "peak_point": [int(pred_point[0]), int(pred_point[1])],
                "selected_clusters": [int(cluster_id) for cluster_id in selected_clusters],
            })
            
            # Save visualization
            if do_save_vis and rgb_img is not None:
                vis_dir = Path(vis_output_dir)
                save_vis_result(
                    rgb_img, sim_maps, pred_mask, pred_point,
                    gt_mask, gt_bboxes, chosen_level_index,
                    vis_dir, frame_name, query_label
                )
    
    if not all_ious:
        return None
    
    return {
        'iou_list': all_ious,
        'acc_list': all_accs,
        'chosen_levels': all_levels,
        'examples': examples,
    }


def main():
    parser = argparse.ArgumentParser(
        description="LERF Benchmark Evaluation for Hierarchical Feature GS"
    )
    parser.add_argument(
        "--results_dir", type=str,
        default="outputs/lerf",
        help="Base directory containing trained models"
    )
    parser.add_argument(
        "--lerf_label_dir", type=str,
        default="data/lerf/label",
        help="LERF label directory"
    )
    parser.add_argument(
        "--lerf_data_dir", type=str,
        default="data/lerf",
        help="LERF data directory for COLMAP data"
    )
    parser.add_argument(
        "--num_levels", type=int, default=3,
        help="Number of hierarchical levels to use (default: 3)"
    )
    parser.add_argument(
        "--cluster_thresh", type=float, default=0.9,
        help="Threshold ratio for cluster selection (default: 0.9, keep clusters with sim >= 0.9*max)"
    )
    parser.add_argument(
        "--factor", type=int, default=4,
        help="Image downsampling factor (default: 4)"
    )
    parser.add_argument(
        "--smoothing_kernel_ratio", type=float, default=0.0535,
        help="Kernel width divided by the rendered image's short side (default: 0.0535)"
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
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("="*60)
    print_cyan("LERF Benchmark Evaluation")
    print("="*60)
    print(f"Results directory: {args.results_dir}")
    print(f"LERF label directory: {args.lerf_label_dir}")
    print(f"LERF data directory: {args.lerf_data_dir}")
    print(f"Number of levels: {args.num_levels}")
    print(f"Cluster threshold ratio: {args.cluster_thresh}")
    print(f"Image factor: {args.factor}")
    print(f"Smoothing kernel ratio: {args.smoothing_kernel_ratio}")
    print(f"Device: {device}")
    
    # Find all scenes
    if args.scenes:
        scenes = args.scenes
    else:
        scenes = sorted([d for d in os.listdir(args.lerf_label_dir)
                        if os.path.isdir(os.path.join(args.lerf_label_dir, d))])
    
    print(f"Scenes to evaluate: {scenes}")
    
    # Setup visualization directory
    vis_dir = args.vis_dir
    if args.save_vis and vis_dir is None:
        vis_dir = os.path.join(args.results_dir, "lerf_visualizations")
    
    # Evaluate each scene
    all_results = {}
    for scene in scenes:
        results = evaluate_scene(
            scene_name=scene,
            results_dir=args.results_dir,
            lerf_label_dir=args.lerf_label_dir,
            lerf_data_dir=args.lerf_data_dir,
            num_levels=args.num_levels,
            cluster_thresh_ratio=args.cluster_thresh,
            factor=args.factor,
            smoothing_kernel_ratio=args.smoothing_kernel_ratio,
            device=device,
            do_save_vis=args.save_vis,
            vis_output_dir=vis_dir,
        )
        
        if results is not None:
            all_results[scene] = results
            
            # Print per-scene metrics
            mean_iou = np.mean(results['iou_list'])
            mean_acc = np.mean(results['acc_list'])
            print_green(f"  Scene {scene}: mIoU = {mean_iou:.4f}, mAcc = {mean_acc:.4f}")
    
    # Compute and print aggregate metrics
    print("\n" + "="*60)
    print_cyan("LERF Benchmark Results Summary")
    print("="*60)
    
    if not all_results:
        print_yellow("No scenes were successfully evaluated.")
        if args.report_dir:
            write_evaluation_report(
                args.report_dir,
                "lerf",
                {"settings": vars(args), "scenes": {}, "overall": {}},
            )
        return
    
    # Print per-scene metrics table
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
    
    # Overall averages
    avg_iou = np.mean(total_ious)
    avg_acc = np.mean(total_accs)
    
    print("-" * 52)
    print_green(f"{'Overall':<20} {avg_iou:>10.4f} {avg_acc:>10.4f} {len(total_ious):>10}")
    print()
    
    # Print final summary
    print_green(f"✅ Evaluated {len(all_results)}/{len(scenes)} scenes")
    print_green(f"📊 Mean IoU (Segmentation): {avg_iou:.4f}")
    print_green(f"📊 Mean Accuracy (Grounding): {avg_acc:.4f}")
    
    # Level distribution
    all_levels = []
    for results in all_results.values():
        all_levels.extend(results['chosen_levels'])
    
    if all_levels:
        level_counts = np.bincount(all_levels, minlength=args.num_levels + 1)
        print(
            "\nChosen scene-level distribution: "
            f"{dict(enumerate(level_counts[1:], start=1))}"
        )

    if args.report_dir:
        scene_reports = {
            scene: {
                "summary": {
                    "mIoU": float(np.mean(results["iou_list"])),
                    "mAcc": float(np.mean(results["acc_list"])),
                    "num_queries": len(results["iou_list"]),
                },
                "examples": results["examples"],
            }
            for scene, results in all_results.items()
        }
        write_evaluation_report(
            args.report_dir,
            "lerf",
            {
                "settings": vars(args),
                "scenes": scene_reports,
                "overall": {
                    "mIoU": float(avg_iou),
                    "mAcc": float(avg_acc),
                    "num_queries": len(total_ious),
                },
            },
        )


if __name__ == "__main__":
    main()
