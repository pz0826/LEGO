#!/usr/bin/env python3
"""
SPin-NeRF Benchmark Evaluation Script

This script evaluates hierarchical feature GS models on the SPin-NeRF segmentation benchmark.
SPin-NeRF re-annotates LLFF scenes with per-object GT masks across all frames.

Pipeline:
1. Load trained hierarchical feature model and clustering results
2. For each scene:
   a. Load annotations.json (images, segmentation polygons)
   b. Use first frame's annotation as positive reference mask
   c. Unproject to 3D to find best clusters (no negative mask)
   d. For each subsequent frame:
      - Render cluster mask
      - Compare with GT mask and compute IoU/Acc metrics
3. Output per-scene and aggregate metrics
"""

import os
import sys
import glob
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import cv2
import numpy as np
import torch
import imageio.v2 as imageio
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from gsplat.rendering import rasterization_2dgs
from lego.data.colmap_direct import Parser
from lego.evaluation import write_evaluation_report
from lego.levels import checkpoint_scene_levels, labels_at_scene_level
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
    print(f"{Colors.GREEN}{msg}{Colors.RESET}")


def print_cyan(msg: str):
    print(f"{Colors.CYAN}{msg}{Colors.RESET}")


def print_yellow(msg: str):
    print(f"{Colors.YELLOW}{msg}{Colors.RESET}")


def polygon_to_mask(shape: Tuple[int, int], polygon: List[float]) -> np.ndarray:
    """Convert polygon coordinates to binary mask."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(polygon, dtype=np.float32).reshape(-1, 2)
    pts = pts.astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def stack_mask(mask1: np.ndarray, mask2: np.ndarray) -> np.ndarray:
    """Combine two masks with OR operation."""
    return np.logical_or(mask1, mask2)


def extract_number_from_filename(filename: str) -> Optional[int]:
    """
    Extract numeric part from filename for matching.
    
    Examples:
        "0_000001.png" -> 1
        "000001.jpg" -> 1
        "image000.png" -> 0
        "frame_00022.jpg" -> 22
        "DJI_20200223_163016_842.jpg" -> None (no simple number pattern)
    """
    import re
    basename = os.path.splitext(os.path.basename(filename))[0]
    
    # Try various patterns
    # Pattern 1: "X_NNNNNN" format (e.g., "0_000001")
    match = re.search(r'^\d+_(\d+)$', basename)
    if match:
        return int(match.group(1))
    
    # Pattern 2: "imageNNN" format
    match = re.search(r'image(\d+)', basename.lower())
    if match:
        return int(match.group(1))
    
    # Pattern 3: "frame_NNNNN" format
    match = re.search(r'frame_?(\d+)', basename.lower())
    if match:
        return int(match.group(1))
    
    # Pattern 4: Pure numeric filename (e.g., "000001")
    match = re.fullmatch(r'(\d+)', basename)
    if match:
        return int(match.group(1))
    
    return None


def build_training_image_index(parser) -> Dict[int, int]:
    """
    Build a mapping from image number to camera index.
    
    Returns:
        Dict[number, cam_idx]: Maps extracted number to camera index
    """
    number_to_idx = {}
    for idx, img_name in enumerate(parser.image_names):
        num = extract_number_from_filename(img_name)
        if num is not None:
            number_to_idx[num] = idx
    return number_to_idx


def build_training_image_stem_index(parser) -> Dict[str, int]:
    """Map case-insensitive image stems to camera indices.

    SPIn-NeRF annotations commonly change the source extension to PNG while
    preserving the basename. Matching the full stem avoids relying on COCO
    image-id ordering for names such as ``IMG_7238.png`` and DJI timestamps.
    """
    stem_to_idx = {}
    duplicate_stems = set()
    for idx, img_name in enumerate(parser.image_names):
        stem = Path(img_name).stem.casefold()
        if stem in stem_to_idx:
            duplicate_stems.add(stem)
        else:
            stem_to_idx[stem] = idx
    for stem in duplicate_stems:
        stem_to_idx.pop(stem, None)
    return stem_to_idx


def load_spinnerf_annotations(ann_path: str, parser=None) -> Tuple[Dict, List[Dict], Tuple[int, int]]:
    """
    Load SPin-NeRF annotations from JSON file.
    
    Args:
        ann_path: Path to annotations.json
        parser: Optional COLMAP parser for matching image names with training set
        
    Returns:
        image_annotations: Dict[image_id, {'file_name': str, 'cam_idx': int, 'mask': np.ndarray}]
        images_list: List of image info dicts (sorted by id)
        image_shape: (height, width)
    """
    with open(ann_path, 'r') as f:
        data = json.load(f)
    
    # Parse images
    {img['id']: img for img in data['images']}
    
    # Get image shape from first image
    first_img = data['images'][0]
    h, w = first_img['height'], first_img['width']
    
    # Build training image number-to-index mapping if parser provided
    training_stem_map = None
    training_idx_map = None
    if parser is not None:
        training_stem_map = build_training_image_stem_index(parser)
        training_idx_map = build_training_image_index(parser)
        print(
            "  Built training image indices with "
            f"{len(training_stem_map)} exact stems and "
            f"{len(training_idx_map)} numeric entries"
        )
    
    # Parse annotations and build masks per image
    image_annotations = {}
    mapping_source_counts = defaultdict(int)
    
    for img_info in data['images']:
        img_id = img_info['id']
        file_name = img_info['file_name']  # e.g., "image000.png", "0_000001.png", etc.
        
        # Extract number from GT filename
        gt_num = extract_number_from_filename(file_name)

        cam_idx = None
        mapping_source = "unmatched"

        # Prefer the complete basename. This remains valid when annotations
        # convert JPG source images to PNG masks.
        if training_stem_map is not None:
            gt_stem = Path(file_name).stem.casefold()
            cam_idx = training_stem_map.get(gt_stem)
            if cam_idx is not None:
                mapping_source = "exact_stem"

        # Try to match with training set using extracted number
        if cam_idx is None and training_idx_map is not None and gt_num is not None:
            if gt_num in training_idx_map:
                cam_idx = training_idx_map[gt_num]
                mapping_source = "numeric"
        
        # Fallback methods if no match found
        if cam_idx is None:
            import re
            # Try "imageNNN" pattern
            match = re.search(r'image(\d+)', file_name.lower())
            if match:
                cam_idx = int(match.group(1))
                mapping_source = "legacy_image_number"
            else:
                # Last resort: use image_id - 1 (assuming 1-indexed IDs)
                cam_idx = img_id - 1
                mapping_source = "image_id_fallback"

        if parser is not None and not 0 <= cam_idx < len(parser.camtoworlds):
            raise ValueError(
                f"Annotation image {file_name!r} mapped to invalid camera index "
                f"{cam_idx}; parser contains {len(parser.camtoworlds)} cameras"
            )
        mapping_source_counts[mapping_source] += 1
        
        image_annotations[img_id] = {
            'file_name': file_name,
            'cam_idx': cam_idx,
            'width': img_info['width'],
            'height': img_info['height'],
            'mask': None,  # Will be filled from annotations
        }

    if parser is not None:
        source_summary = ", ".join(
            f"{source}={count}"
            for source, count in sorted(mapping_source_counts.items())
        )
        print(f"  Annotation camera mapping: {source_summary}")
        fallback_count = mapping_source_counts.get("image_id_fallback", 0)
        if fallback_count:
            print_yellow(
                f"  Warning: {fallback_count} annotation images use positional "
                "image-id camera mapping; verify dataset ordering"
            )
    
    # Parse segmentation annotations
    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id not in image_annotations:
            continue
        
        img_h = image_annotations[img_id]['height']
        img_w = image_annotations[img_id]['width']
        
        # Handle segmentation (can be list of polygons)
        segmentation = ann['segmentation']
        
        if image_annotations[img_id]['mask'] is None:
            combined_mask = np.zeros((img_h, img_w), dtype=bool)
        else:
            combined_mask = image_annotations[img_id]['mask']
        
        # Each segmentation can have multiple polygons
        for polygon in segmentation:
            mask = polygon_to_mask((img_h, img_w), polygon)
            combined_mask = stack_mask(combined_mask, mask)
        
        image_annotations[img_id]['mask'] = combined_mask
    
    # Sort images by id
    images_list = sorted(data['images'], key=lambda x: x['id'])
    
    return image_annotations, images_list, (h, w)


def load_label_matrix(clustering_dir: str) -> Optional[np.ndarray]:
    """Load pre-computed label matrix from clustering directory."""
    try:
        return load_clustering_artifacts(clustering_dir).label_matrix
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None


def find_latest_hiera_checkpoint(ckpt_dir: str) -> Optional[str]:
    """Find the latest hierarchical feature checkpoint in a directory."""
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


def load_parser(data_dir: str, factor: int = 4) -> Parser:
    """Load COLMAP parser for scene."""
    parser = Parser(
        data_dir=data_dir,
        factor=factor,
        normalize=True,
        test_every=8,
    )
    return parser


@torch.no_grad()
def unproject_mask_to_3d_points_gpu(
    mask: np.ndarray,
    camtoworld: np.ndarray,
    K: np.ndarray,
    means: torch.Tensor,
    pixel_radius: float = 3.0,
    depth_tolerance: float = 0.05,  # Relative depth tolerance for occlusion filtering
    device: str = "cuda",
) -> np.ndarray:
    """
    GPU-accelerated unprojection of mask pixels to find corresponding 3D Gaussian indices.
    
    This version includes depth-based occlusion filtering: for each mask pixel,
    only points within a small depth range of the nearest point are kept.
    This prevents background points from being incorrectly associated with foreground masks.
    """
    H, W = mask.shape
    
    if means.device != torch.device(device):
        means = means.to(device)
    
    N = means.shape[0]
    
    worldtocam = np.linalg.inv(camtoworld)
    worldtocam_t = torch.from_numpy(worldtocam.astype(np.float32)).to(device)
    K_t = torch.from_numpy(K.astype(np.float32)).to(device)
    
    ones = torch.ones(N, 1, device=device)
    means_homo = torch.cat([means, ones], dim=1)
    
    points_cam = (worldtocam_t @ means_homo.T).T[:, :3]
    depths = points_cam[:, 2]  # Store depths for later filtering
    
    valid_depth_mask = depths > 0.01
    
    points_proj = (K_t @ points_cam.T).T
    points_2d = points_proj[:, :2] / (points_proj[:, 2:3] + 1e-8)
    points_2d_int = torch.round(points_2d).long()
    
    margin = int(pixel_radius)
    valid_bounds_mask = (
        (points_2d_int[:, 0] >= -margin) & (points_2d_int[:, 0] < W + margin) &
        (points_2d_int[:, 1] >= -margin) & (points_2d_int[:, 1] < H + margin)
    )
    
    valid_mask = valid_depth_mask & valid_bounds_mask
    
    valid_indices = torch.where(valid_mask)[0]
    valid_points_2d = points_2d_int[valid_mask]
    valid_depths = depths[valid_mask]
    
    if len(valid_points_2d) == 0:
        return np.array([], dtype=np.int64)
    
    # Move to CPU for mask lookup
    valid_points_2d_np = valid_points_2d.cpu().numpy()
    valid_indices_np = valid_indices.cpu().numpy()
    valid_depths_np = valid_depths.cpu().numpy()
    
    from scipy import ndimage
    radius_int = int(np.ceil(pixel_radius))
    dilated_mask = ndimage.binary_dilation(mask, iterations=radius_int)
    
    x_coords = np.clip(valid_points_2d_np[:, 0], 0, W - 1)
    y_coords = np.clip(valid_points_2d_np[:, 1], 0, H - 1)
    
    on_mask = dilated_mask[y_coords, x_coords]
    
    # Get points that fall on the mask
    mask_indices = valid_indices_np[on_mask]
    mask_x = x_coords[on_mask]
    mask_y = y_coords[on_mask]
    mask_depths = valid_depths_np[on_mask]
    
    if len(mask_indices) == 0:
        return np.array([], dtype=np.int64)
    
    # === Depth-based occlusion filtering ===
    # For each pixel, keep only points close to the minimum depth (nearest surface)
    # Use a grid-based approach to find minimum depth per pixel
    
    # Create a depth map with minimum depth per pixel
    min_depth_map = np.full((H, W), np.inf, dtype=np.float32)
    
    # Find minimum depth at each pixel location
    for i in range(len(mask_x)):
        px, py = mask_x[i], mask_y[i]
        if mask_depths[i] < min_depth_map[py, px]:
            min_depth_map[py, px] = mask_depths[i]
    
    # Filter: keep points whose depth is within tolerance of the minimum depth at that pixel
    filtered_mask = np.zeros(len(mask_indices), dtype=bool)
    for i in range(len(mask_x)):
        px, py = mask_x[i], mask_y[i]
        min_d = min_depth_map[py, px]
        # Keep if depth is within (1 + tolerance) * min_depth
        if mask_depths[i] <= min_d * (1 + depth_tolerance):
            filtered_mask[i] = True
    
    matched_indices = mask_indices[filtered_mask]
    
    return matched_indices.astype(np.int64)


def find_best_cluster_from_positive_only(
    pos_point_indices: np.ndarray,
    label_matrix: np.ndarray,
    scene_level: int,
) -> List[Tuple[int, int]]:
    """
    Find the best clusters based on positive scribble points only (no negative).
    
    Returns:
        cluster_scores: List of (cluster_id, score) sorted by score descending
    """
    if len(pos_point_indices) == 0:
        print_yellow("  Warning: No positive points found")
        return []
    
    level_labels = labels_at_scene_level(label_matrix, scene_level)
    pos_clusters = level_labels[pos_point_indices]
    
    unique_pos, counts_pos = np.unique(pos_clusters[pos_clusters >= 0], return_counts=True)
    
    if len(unique_pos) == 0:
        print_yellow("  Warning: All positive points have invalid cluster IDs")
        return []
    
    cluster_scores = []
    for cluster_id, pos_count in zip(unique_pos, counts_pos):
        cluster_scores.append((int(cluster_id), int(pos_count)))
    
    cluster_scores.sort(key=lambda x: x[1], reverse=True)
    
    if cluster_scores:
        best = cluster_scores[0]
        print(f"  Best cluster: {best[0]} (pos_count={best[1]})")
    
    return cluster_scores


@torch.no_grad()
def render_cluster_mask(
    splats: Dict[str, torch.Tensor],
    label_matrix: np.ndarray,
    cluster_ids: List[int],
    scene_level: int,
    camtoworld: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    device: str = "cuda",
    threshold: float = 0.5,
    return_scores: bool = False,
) -> np.ndarray:
    """Render cluster membership scores or a thresholded binary mask."""
    if isinstance(cluster_ids, int):
        cluster_ids = [cluster_ids]
    
    means = splats["means"]
    quats = splats["quats"]
    scales = torch.exp(splats["scales"])
    opacities = torch.sigmoid(splats["opacities"])
    
    len(means)
    
    labels = labels_at_scene_level(label_matrix, scene_level)
    cluster_mask = np.isin(labels, cluster_ids)
    cluster_mask_t = torch.from_numpy(cluster_mask).to(device)
    colors = cluster_mask_t.float().unsqueeze(1)
    
    c2w = torch.from_numpy(camtoworld).float().to(device).unsqueeze(0)
    K_tensor = torch.from_numpy(K).float().to(device).unsqueeze(0)
    viewmat = torch.linalg.inv(c2w)
    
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
    
    rendered = render_colors[0, :, :, 0].cpu().numpy()
    if return_scores:
        return rendered
    return rendered > threshold


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
    """Compute IoU and Accuracy metrics."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    
    intersection = (pred & gt).sum()
    union = (pred | gt).sum()
    iou = intersection / (union + 1e-8)
    
    correct = (pred == gt).sum()
    total = gt.size
    acc = correct / total
    
    return {'iou': iou, 'acc': acc}


def get_llff_data_name(scene_name: str) -> str:
    """
    Extract LLFF data name from SPin-NeRF scene name.
    
    E.g., "fern (llff)" -> "fern"
         "fern(llff)" -> "fern"
    """
    if '(' in scene_name:
        # Remove everything from '(' onwards and strip whitespace
        return scene_name.split('(')[0].strip()
    return scene_name.strip()


def evaluate_scene(
    scene_name: str,
    results_dir: str,
    spinnerf_base_dir: str,
    llff_data_dir: str,
    label_dir: str,
    scene_result_dir: Optional[str] = None,
    scene_level: int = 1,
    factor: int = 4,
    device: str = "cuda",
    save_visualization: bool = False,
    vis_output_dir: str = None,
    top_k: int = 1,
    auto_select: bool = False,
    mask_threshold: float = 0.5,
    mask_thresholds: Optional[List[float]] = None,
) -> Optional[Dict]:
    """
    Evaluate a single SPin-NeRF scene.
    
    Returns:
        Dict with 'iou_list', 'acc_list', 'per_frame' metrics, or None if evaluation fails
    """
    print(f"\n{'='*60}")
    print_cyan(f"Evaluating scene: {scene_name}")
    print(f"{'='*60}")
    
    # Check if this is an LLFF scene or a SPin-NeRF native scene
    is_llff_scene = '(llff)' in scene_name
    
    # Extract base data name (remove parentheses suffix)
    # e.g., "fern (llff)" -> "fern", "pinecone (nerf_real_360)" -> "pinecone"
    base_name = get_llff_data_name(scene_name)  # Reuse existing function
    
    # Determine dataset type suffix for results path
    
    if scene_result_dir is not None:
        print(f"  [Release Layout] Result directory: {scene_result_dir}")
        if is_llff_scene:
            data_dir = os.path.join(llff_data_dir, base_name)
        else:
            data_dir = os.path.join(spinnerf_base_dir, base_name)
    elif is_llff_scene:
        # LLFF scene: model in results_dir/llff/{data_name}, data in llff_data_dir/{data_name}
        print(f"  [LLFF Scene] Data name: {base_name}")
        scene_result_dir = os.path.join(results_dir, "llff", base_name)
        data_dir = os.path.join(llff_data_dir, base_name)
    else:
        # SPin-NeRF native scene: model in results_dir/SPin-NeRF/{base_name}, data in spinnerf_base_dir/{base_name}
        print(f"  [SPin-NeRF Scene] Data name: {base_name}")
        scene_result_dir = os.path.join(results_dir, "SPin-NeRF", base_name)
        data_dir = os.path.join(spinnerf_base_dir, base_name)
    
    ckpt_dir = os.path.join(scene_result_dir, "ckpts")
    clustering_dir = os.path.join(scene_result_dir, "clustering")
    
    # SPin-NeRF annotations path (now in label_dir)
    ann_path = os.path.join(label_dir, scene_name, "annotations.json")
    
    # Check paths
    if not os.path.exists(ckpt_dir):
        print_yellow(f"  Warning: Checkpoint directory not found: {ckpt_dir}")
        return None
    
    if not os.path.exists(ann_path):
        print_yellow(f"  Warning: Annotations not found: {ann_path}")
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
    
    # Load label matrix
    label_matrix = load_label_matrix(clustering_dir)
    if label_matrix is None:
        print_yellow(f"  Warning: Label matrix not found in {clustering_dir}")
        return None
    
    print(f"  Loaded label matrix: {label_matrix.shape}")
    
    if not auto_select and (scene_level < 1 or scene_level > label_matrix.shape[1]):
        print_yellow(
            f"  Warning: Scene level {scene_level} is outside available "
            f"levels 1-{label_matrix.shape[1]}"
        )
        return None
    
    # Load parser
    try:
        parser = load_parser(data_dir, factor=factor)
    except Exception as e:
        print_yellow(f"  Warning: Failed to load COLMAP data: {e}")
        return None
    
    # Load SPin-NeRF annotations (pass parser for image name matching)
    try:
        image_annotations, images_list, gt_shape = load_spinnerf_annotations(ann_path, parser=parser)
    except Exception as e:
        print_yellow(f"  Warning: Failed to load annotations: {e}")
        return None
    
    gt_h, gt_w = gt_shape
    print(f"  GT resolution: {gt_w}x{gt_h}")
    print(f"  Number of annotated frames: {len(images_list)}")
    
    # Use first frame as reference
    if len(images_list) < 2:
        print_yellow("  Warning: Need at least 2 frames for evaluation")
        return None
    
    ref_img_info = images_list[0]
    ref_img_id = ref_img_info['id']
    ref_data = image_annotations[ref_img_id]
    
    if ref_data['mask'] is None:
        print_yellow("  Warning: No mask annotation for reference frame")
        return None
    
    ref_cam_idx = ref_data['cam_idx']
    ref_mask = ref_data['mask']
    
    print(f"  Reference frame: {ref_data['file_name']} (cam_idx={ref_cam_idx})")
    print(f"  Reference mask pixels: {ref_mask.sum()}")
    
    # Get reference camera parameters
    if ref_cam_idx >= len(parser.camtoworlds):
        print_yellow(f"  Warning: Reference camera index {ref_cam_idx} out of range")
        return None
    
    ref_c2w = parser.camtoworlds[ref_cam_idx]
    ref_cam_id = parser.camera_ids[ref_cam_idx]
    ref_K = parser.Ks_dict[ref_cam_id]
    ref_width, ref_height = parser.imsize_dict[ref_cam_id]
    
    # Resize reference mask to match rendered resolution
    if ref_mask.shape != (ref_height, ref_width):
        ref_mask_resized = cv2.resize(
            ref_mask.astype(np.uint8), 
            (ref_width, ref_height), 
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    else:
        ref_mask_resized = ref_mask
    
    print(f"  Render resolution: {ref_width}x{ref_height}")
    print(f"  Resized ref mask pixels: {ref_mask_resized.sum()}")
    
    # Get Gaussian means
    means_gpu = splats["means"]
    
    # Unproject reference mask to find 3D Gaussians
    print("  Unprojecting reference mask to 3D (GPU)...")
    pos_point_indices = unproject_mask_to_3d_points_gpu(
        ref_mask_resized, ref_c2w, ref_K, means_gpu,
        pixel_radius=5.0,
        device=device,
    )
    print(f"  Found {len(pos_point_indices)} positive 3D points")
    
    if len(pos_point_indices) == 0:
        print_yellow("  Warning: No 3D points found for reference mask")
        return None
    
    selected_scene_level = scene_level
    selected_mask_threshold = mask_threshold
    reference_selection_iou = None

    if auto_select:
        print("  Automatically selecting level and cluster count on the reference mask...")
        selection_candidates = []
        for candidate_level in range(1, label_matrix.shape[1] + 1):
            candidate_scores = find_best_cluster_from_positive_only(
                pos_point_indices, label_matrix, candidate_level
            )
            max_clusters = min(top_k, len(candidate_scores))
            for candidate_k in range(1, max_clusters + 1):
                candidate_clusters = [
                    score[0] for score in candidate_scores[:candidate_k]
                ]
                candidate_scores_2d = render_cluster_mask(
                    splats,
                    label_matrix,
                    candidate_clusters,
                    candidate_level,
                    ref_c2w,
                    ref_K,
                    ref_width,
                    ref_height,
                    device,
                    return_scores=True,
                )
                for candidate_threshold in mask_thresholds or [mask_threshold]:
                    candidate_metrics = compute_metrics(
                        candidate_scores_2d > candidate_threshold,
                        ref_mask_resized,
                    )
                    selection_candidates.append(
                        (
                            float(candidate_metrics["iou"]),
                            float(candidate_metrics["acc"]),
                            candidate_level,
                            candidate_clusters,
                            candidate_scores[:candidate_k],
                            float(candidate_threshold),
                        )
                    )

        if not selection_candidates:
            print_yellow("  Warning: Could not find a valid cluster candidate")
            return None

        ranked_candidates = sorted(
            selection_candidates,
            key=lambda candidate: (
                candidate[0],
                candidate[1],
                -len(candidate[3]),
                -candidate[2],
                -abs(candidate[5] - 0.5),
            ),
            reverse=True,
        )
        print("  Top reference-mask candidates:")
        for candidate in ranked_candidates[:5]:
            print(
                f"    level={candidate[2]}, k={len(candidate[3])}, "
                f"threshold={candidate[5]:.2f}, IoU={candidate[0]:.4f}, "
                f"accuracy={candidate[1]:.4f}"
            )

        # IoU is the primary criterion. Stable ties prefer fewer clusters and a
        # coarser level so the selected object is not unnecessarily fragmented.
        selected = max(
            selection_candidates,
            key=lambda candidate: (
                candidate[0],
                candidate[1],
                -len(candidate[3]),
                -candidate[2],
                -abs(candidate[5] - 0.5),
            ),
        )
        (
            reference_selection_iou,
            _,
            selected_scene_level,
            selected_clusters,
            cluster_scores,
            selected_mask_threshold,
        ) = selected
        print(
            f"  Auto-selected scene level {selected_scene_level}, "
            f"clusters={selected_clusters}, threshold={selected_mask_threshold:.2f}, "
            f"reference IoU={reference_selection_iou:.4f}"
        )
    else:
        cluster_scores = find_best_cluster_from_positive_only(
            pos_point_indices, label_matrix, scene_level
        )
        if not cluster_scores:
            print_yellow("  Warning: Could not find valid cluster")
            return None
        selected_clusters = [c[0] for c in cluster_scores[:top_k]]

    if len(selected_clusters) > 1:
        print(f"  Selected clusters: {selected_clusters}")
        scores_str = ", ".join(f"{c[0]}({c[1]})" for c in cluster_scores)
        print(f"  Cluster scores: {scores_str}")
    
    # Evaluate on remaining frames
    all_ious = []
    all_accs = []
    per_frame = {}
    examples = []
    
    eval_frames = images_list[1:]  # Skip first frame (reference)
    
    for img_info in tqdm(eval_frames, desc="Evaluating frames"):
        img_id = img_info['id']
        eval_data = image_annotations[img_id]
        
        if eval_data['mask'] is None:
            continue
        
        eval_cam_idx = eval_data['cam_idx']
        gt_mask = eval_data['mask']
        
        if eval_cam_idx >= len(parser.camtoworlds):
            continue
        
        # Get camera parameters
        eval_c2w = parser.camtoworlds[eval_cam_idx]
        eval_cam_id = parser.camera_ids[eval_cam_idx]
        eval_K = parser.Ks_dict[eval_cam_id]
        eval_width, eval_height = parser.imsize_dict[eval_cam_id]
        
        # Render cluster mask
        pred_mask = render_cluster_mask(
            splats, label_matrix, selected_clusters, selected_scene_level,
            eval_c2w, eval_K, eval_width, eval_height, device,
            threshold=selected_mask_threshold,
        )
        
        # Resize GT mask to match rendered resolution
        if gt_mask.shape != (eval_height, eval_width):
            gt_mask_resized = cv2.resize(
                gt_mask.astype(np.uint8),
                (eval_width, eval_height),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        else:
            gt_mask_resized = gt_mask
        
        # Compute metrics
        metrics = compute_metrics(pred_mask, gt_mask_resized)
        
        all_ious.append(metrics['iou'])
        all_accs.append(metrics['acc'])
        per_frame[eval_data['file_name']] = metrics
        examples.append({
            "frame_name": eval_data["file_name"],
            "scene_level": int(selected_scene_level),
            "iou": float(metrics["iou"]),
            "accuracy": float(metrics["acc"]),
            "selected_clusters": [int(cluster_id) for cluster_id in selected_clusters],
            "mask_threshold": float(selected_mask_threshold),
        })
        
        # Save visualization if requested
        if save_visualization and vis_output_dir:
            os.makedirs(vis_output_dir, exist_ok=True)
            
            vis_path = os.path.join(vis_output_dir, f"{scene_name}_{eval_data['file_name'].replace('.png', '')}.png")
            
            # Create visualization
            gt_vis = np.stack([gt_mask_resized * 255] * 3, axis=2).astype(np.uint8)
            pred_vis = np.stack([pred_mask * 255] * 3, axis=2).astype(np.uint8)
            
            # Overlay: Green for TP, Red for FP, Blue for FN
            overlay = np.zeros((eval_height, eval_width, 3), dtype=np.uint8)
            tp = pred_mask & gt_mask_resized
            fp = pred_mask & ~gt_mask_resized
            fn = ~pred_mask & gt_mask_resized
            overlay[tp] = [0, 255, 0]
            overlay[fp] = [255, 0, 0]
            overlay[fn] = [0, 0, 255]
            
            canvas = np.concatenate([gt_vis, pred_vis, overlay], axis=1)
            imageio.imwrite(vis_path, canvas)
    
    if not all_ious:
        print_yellow("  Warning: No valid evaluation frames")
        return None
    
    mean_iou = np.mean(all_ious)
    mean_acc = np.mean(all_accs)
    
    print_green(f"  Mean IoU: {mean_iou:.4f}")
    print_green(f"  Mean Accuracy: {mean_acc:.4f}")
    print(f"  Evaluated {len(all_ious)} frames")
    
    return {
        'iou_list': all_ious,
        'acc_list': all_accs,
        'per_frame': per_frame,
        'examples': examples,
        'mean_iou': mean_iou,
        'mean_acc': mean_acc,
        'scene_level': int(selected_scene_level),
        'selected_clusters': [int(cluster_id) for cluster_id in selected_clusters],
        'mask_threshold': float(selected_mask_threshold),
        'reference_selection_iou': reference_selection_iou,
    }


def main():
    parser = argparse.ArgumentParser(
        description="SPin-NeRF Benchmark Evaluation for Hierarchical Feature GS"
    )
    parser.add_argument(
        "--results_dir", type=str,
        default="outputs",
        help="Base results directory (will auto-append /llff or /SPin-NeRF based on scene type)"
    )
    parser.add_argument(
        "--scene_result_dir", type=str, default=None,
        help="Direct release-layout result directory for one scene"
    )
    parser.add_argument(
        "--spinnerf_dir", type=str,
        default="data/SPin-NeRF",
        help="SPin-NeRF dataset directory"
    )
    parser.add_argument(
        "--label_dir", type=str,
        default="data/SPin-NeRF/label",
        help="SPin-NeRF label directory containing annotations"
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
        help="Image downsampling factor (default: 2)"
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
        help="Specific scenes to evaluate (default: all scenes in label_dir)"
    )
    parser.add_argument(
        "--llff_only", action="store_true",
        help="Only evaluate (llff) scenes"
    )
    parser.add_argument(
        "--top_k", type=int, default=1,
        help="Number of top clusters to combine (default: 1)"
    )
    parser.add_argument(
        "--auto_select", action="store_true",
        help="Select the level and cluster count using the reference input mask"
    )
    parser.add_argument(
        "--mask_threshold", type=float, default=0.5,
        help="Fixed rendered cluster-mask threshold (default: 0.5)"
    )
    parser.add_argument(
        "--mask_thresholds", type=float, nargs="+", default=None,
        help="Candidate thresholds used by automatic reference-mask selection"
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top_k must be at least 1")
    thresholds = args.mask_thresholds or [args.mask_threshold]
    if any(not 0.0 < threshold < 1.0 for threshold in thresholds):
        parser.error("mask thresholds must be between 0 and 1")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("="*60)
    print_cyan("SPin-NeRF Benchmark Evaluation")
    print("="*60)
    print(f"Results directory: {args.results_dir}")
    print(f"  -> LLFF models: {args.results_dir}/llff")
    print(f"  -> SPin-NeRF models: {args.results_dir}/SPin-NeRF")
    print(f"SPin-NeRF data directory: {args.spinnerf_dir}")
    print(f"Label directory: {args.label_dir}")
    print(f"LLFF directory: {args.llff_dir}")
    print(f"Hierarchical level: {args.level}")
    print(f"Image factor: {args.factor}")
    print(f"Top-k clusters: {args.top_k}")
    print(f"Automatic selection: {args.auto_select}")
    print(f"Mask threshold candidates: {thresholds}")
    print(f"LLFF only: {args.llff_only}")
    print(f"Device: {device}")
    
    # Find scenes from label directory
    if args.scenes:
        scenes = args.scenes
    else:
        if not os.path.exists(args.label_dir):
            print_yellow(f"Label directory not found: {args.label_dir}")
            return
        
        all_dirs = os.listdir(args.label_dir)
        # Filter valid scene directories (exclude __MACOSX, files, etc.)
        scenes = sorted([d for d in all_dirs 
                        if os.path.isdir(os.path.join(args.label_dir, d))
                        and not d.startswith('__')
                        and not d.startswith('.')])
        
        # Filter to only (llff) scenes if requested
        if args.llff_only:
            scenes = [s for s in scenes if '(llff)' in s]
    
    if not scenes:
        print_yellow("No scenes found in label directory")
        return
    
    print(f"Scenes to evaluate: {scenes}")
    
    # Setup visualization directory
    vis_dir = args.vis_dir
    if args.save_vis and vis_dir is None:
        vis_dir = os.path.join(args.results_dir, "spinnerf_visualizations")
    
    # Evaluate each scene
    all_results = {}
    for scene in scenes:
        results = evaluate_scene(
            scene_name=scene,
            results_dir=args.results_dir,
            scene_result_dir=args.scene_result_dir,
            spinnerf_base_dir=args.spinnerf_dir,
            llff_data_dir=args.llff_dir,
            label_dir=args.label_dir,
            scene_level=args.level,
            factor=args.factor,
            device=device,
            save_visualization=args.save_vis,
            vis_output_dir=vis_dir,
            top_k=args.top_k,
            auto_select=args.auto_select,
            mask_threshold=args.mask_threshold,
            mask_thresholds=args.mask_thresholds,
        )
        
        if results is not None:
            all_results[scene] = results
    
    # Compute and print aggregate metrics
    print("\n" + "="*60)
    print_cyan("SPin-NeRF Benchmark Results Summary")
    print("="*60)
    
    if not all_results:
        print_yellow("No scenes were successfully evaluated.")
        if args.report_dir:
            write_evaluation_report(
                args.report_dir,
                "spin_nerf",
                {"settings": vars(args), "scenes": {}, "overall": {}},
            )
        return
    
    # Print per-scene metrics
    print(f"\n{'Scene':<25} {'mIoU':>10} {'mAcc':>10} {'Frames':>10}")
    print("-" * 57)
    
    total_ious = []
    total_accs = []
    
    for scene, results in all_results.items():
        n_frames = len(results['iou_list'])
        print(f"{scene:<25} {results['mean_iou']:>10.4f} {results['mean_acc']:>10.4f} {n_frames:>10}")
        
        total_ious.extend(results['iou_list'])
        total_accs.extend(results['acc_list'])
    
    # Compute averages
    avg_iou = np.mean(total_ious)
    avg_acc = np.mean(total_accs)
    
    print("-" * 57)
    print_green(f"{'Overall':<25} {avg_iou:>10.4f} {avg_acc:>10.4f} {len(total_ious):>10}")
    print()
    
    # Print final summary
    print_green(f"✅ Evaluated {len(all_results)}/{len(scenes)} scenes")
    print_green(f"📊 Mean IoU: {avg_iou:.4f}")
    print_green(f"📊 Mean Accuracy: {avg_acc:.4f}")

    if args.report_dir:
        scene_reports = {
            scene: {
                "summary": {
                    "mIoU": float(results["mean_iou"]),
                    "mAcc": float(results["mean_acc"]),
                    "num_frames": len(results["iou_list"]),
                },
                "examples": results["examples"],
            }
            for scene, results in all_results.items()
        }
        write_evaluation_report(
            args.report_dir,
            "spin_nerf",
            {
                "settings": vars(args),
                "scenes": scene_reports,
                "overall": {
                    "mIoU": float(avg_iou),
                    "mAcc": float(avg_acc),
                    "num_frames": len(total_ious),
                },
            },
        )


if __name__ == "__main__":
    main()
