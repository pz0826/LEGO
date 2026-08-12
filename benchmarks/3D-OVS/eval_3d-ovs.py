#!/usr/bin/env python3
"""
3D-OVS Benchmark Evaluation Script for Hierarchical GS

This script evaluates hierarchical feature GS models on the 3D-OVS open-vocabulary
segmentation benchmark.

Task:
- Segmentation: Mean IoU between predicted mask and GT mask

Dataset Structure:
    data/3d-ovs/label/{scene_name}/
        ├── classes.txt
        ├── {cam_id}/
        │   ├── {query}.png  (RGBA, alpha channel is mask)
        │   └── ...
        └── ...

Pipeline:
1. Load trained hierarchical feature model and clustering results
2. For each evaluation camera:
   a. Load GT annotations (PNG masks with alpha channel)
   b. For each query (PNG filename without extension):
      - Encode text with CLIP
      - Compute similarity with all clusters at each level (1-3)
      - Select best level based on max activation
      - Select clusters with similarity >= 0.9 * max_similarity
      - Render mask from selected clusters
   c. Compute IoU against GT
3. Output per-frame and aggregate metrics with visualizations
"""

import os
import sys
import glob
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
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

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


def undistort_mask(
    mask: np.ndarray,
    mapx: np.ndarray,
    mapy: np.ndarray,
    roi: Tuple[int, int, int, int],
) -> np.ndarray:
    """
    对 mask 进行畸变校正。
    
    Args:
        mask: [H, W] boolean or uint8 mask (原始畸变空间)
        mapx: [H', W'] x方向映射表
        mapy: [H', W'] y方向映射表
        roi: (x, y, w, h) ROI裁剪区域
        
    Returns:
        undistorted_mask: [roi_h, roi_w] 校正后的 mask
    """
    # 确保 mask 是正确类型
    mask_uint8 = mask.astype(np.uint8) * 255 if mask.dtype == bool else mask.astype(np.uint8)
    
    # 检查 mask 尺寸是否需要 resize 到 mapx/mapy 的输入尺寸
    map_h, map_w = mapx.shape[:2]
    if mask_uint8.shape[0] != map_h or mask_uint8.shape[1] != map_w:
        mask_uint8 = cv2.resize(mask_uint8, (map_w, map_h), interpolation=cv2.INTER_NEAREST)
    
    # 使用 INTER_NEAREST 保持 mask 的二值特性
    undistorted = cv2.remap(mask_uint8, mapx, mapy, cv2.INTER_NEAREST)
    
    # 应用 ROI 裁剪
    x, y, w, h = roi
    undistorted = undistorted[y:y+h, x:x+w]
    
    # 转回 boolean
    return undistorted > 127


def undistort_image(
    image: np.ndarray,
    mapx: np.ndarray,
    mapy: np.ndarray,
    roi: Tuple[int, int, int, int],
) -> np.ndarray:
    """
    对 RGB 图像进行畸变校正。
    
    Args:
        image: [H, W, 3] RGB image (原始畸变空间)
        mapx: [H', W'] x方向映射表
        mapy: [H', W'] y方向映射表
        roi: (x, y, w, h) ROI裁剪区域
        
    Returns:
        undistorted_image: [roi_h, roi_w, 3] 校正后的图像
    """
    # 检查图像尺寸是否需要 resize 到 mapx/mapy 的输入尺寸
    map_h, map_w = mapx.shape[:2]
    if image.shape[0] != map_h or image.shape[1] != map_w:
        image = cv2.resize(image, (map_w, map_h), interpolation=cv2.INTER_LINEAR)
    
    # 使用双线性插值
    undistorted = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
    
    # 应用 ROI 裁剪
    x, y, w, h = roi
    undistorted = undistorted[y:y+h, x:x+w]
    
    return undistorted


def load_3dovs_gt(label_dir: str) -> Tuple[Dict, Tuple[int, int]]:
    """
    Load 3D-OVS ground truth annotations.
    
    GT format:
        label_dir/{cam_id}/{query}.png (RGBA, alpha channel is mask)
    
    Args:
        label_dir: Path to scene's label directory
        
    Returns:
        gt_ann: Dict[cam_id, Dict[query, mask]]
            - cam_id: int (camera index)
            - query: str (text query from filename)
            - mask: np.ndarray (H, W) boolean mask
        image_shape: (height, width) of GT images
    """
    gt_ann = {}
    h, w = None, None
    
    # Find all camera ID folders (digits only)
    cam_folders = sorted([
        d for d in os.listdir(label_dir) 
        if os.path.isdir(os.path.join(label_dir, d)) and d.isdigit()
    ])
    
    for cam_folder in cam_folders:
        cam_id = int(cam_folder)
        cam_dir = os.path.join(label_dir, cam_folder)
        
        # Find all PNG files in this camera folder
        png_files = glob.glob(os.path.join(cam_dir, "*.png"))
        
        if not png_files:
            continue
            
        img_ann = {}
        for png_path in png_files:
            # Extract query from filename (remove .png extension)
            query = os.path.basename(png_path)[:-4]  # Remove ".png"
            
            # Load RGBA image and extract alpha channel as mask
            try:
                img = Image.open(png_path)
                if img.mode != 'RGBA':
                    print_yellow(f"  Warning: {png_path} is not RGBA, skipping")
                    continue
                
                img_array = np.array(img)
                mask = img_array[:, :, 3] > 127  # Alpha > 127 is foreground
                
                # Get image dimensions
                if h is None:
                    h, w = mask.shape
                
                img_ann[query] = mask
            except Exception as e:
                print_yellow(f"  Warning: Failed to load {png_path}: {e}")
                continue
        
        if img_ann:
            gt_ann[cam_id] = img_ann
    
    return gt_ann, (h, w)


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


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute IoU between predicted and GT masks."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    
    intersection = (pred & gt).sum()
    union = (pred | gt).sum()
    
    return intersection / (union + 1e-8)


def save_vis_result(
    rgb_img: np.ndarray,
    sim_maps: List[np.ndarray],  # [level1, level2, level3]
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    chosen_level_index: int,
    iou: float,
    output_dir: Path,
    cam_id: int,
    query: str,
):
    """Save visualization results."""
    output_dir.mkdir(exist_ok=True, parents=True)
    
    h, w = rgb_img.shape[:2]
    
    # Create figure with subplots
    n_levels = len(sim_maps)
    fig, axes = plt.subplots(2, max(n_levels + 1, 4), figsize=(5 * max(n_levels + 1, 4), 10))
    
    # Row 1: Similarity maps for each level + chosen level highlighted
    for i, sim_map in enumerate(sim_maps):
        ax = axes[0, i]
        ax.imshow(rgb_img)
        
        # Normalize and apply colormap
        sim_norm = (sim_map - sim_map.min()) / (sim_map.max() - sim_map.min() + 1e-8)
        sim_colored = plt.cm.turbo(sim_norm)[:, :, :3]
        
        # Overlay with alpha
        overlay = (rgb_img / 255.0) * 0.3 + sim_colored * 0.7
        ax.imshow(overlay)
        ax.set_title(f'Scene Level {i+1} {"(Chosen)" if i == chosen_level_index else ""}')
        ax.axis('off')
    
    # Hide unused axes in row 1
    for i in range(n_levels, axes.shape[1]):
        axes[0, i].axis('off')
    
    # Row 2: GT mask, Predicted mask, Overlay, Segmentation result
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
    
    # Hide unused axes in row 2
    for i in range(4, axes.shape[1]):
        axes[1, i].axis('off')
    
    plt.suptitle(f'Cam {cam_id}: "{query}" (IoU: {iou:.4f})', fontsize=14)
    plt.tight_layout()
    
    # Save
    safe_query = query.replace(' ', '_').replace('/', '_')[:30]
    save_path = output_dir / f'cam{cam_id:02d}_{safe_query}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also save binary mask
    mask_path = output_dir / f'cam{cam_id:02d}_{safe_query}_mask.png'
    cv2.imwrite(str(mask_path), (pred_mask * 255).astype(np.uint8))


def evaluate_scene(
    scene_name: str,
    results_dir: str,
    label_dir: str,
    data_dir: str,
    num_levels: int = 3,
    cluster_thresh_ratio: float = 0.9,
    level_selection_margin: float = 0.0,
    factor: int = 4,
    device: str = "cuda",
    do_save_vis: bool = False,
    vis_output_dir: str = None,
) -> Optional[Dict]:
    """
    Evaluate a single 3D-OVS scene.
    
    Returns:
        Dict with 'iou_per_cam' (Dict[cam_id, List[iou]]), 'all_ious', 'chosen_levels'
    """
    print(f"\n{'='*60}")
    print_cyan(f"Evaluating scene: {scene_name}")
    print(f"{'='*60}")
    
    # Paths
    scene_result_dir = os.path.join(results_dir, scene_name)
    ckpt_dir = os.path.join(scene_result_dir, "ckpts")
    clustering_dir = os.path.join(scene_result_dir, "clustering")
    scene_label_dir = os.path.join(label_dir, scene_name)
    scene_data_dir = os.path.join(data_dir, scene_name)
    
    # Check paths
    if not os.path.exists(ckpt_dir):
        print_yellow(f"  Warning: Checkpoint directory not found: {ckpt_dir}")
        return None
    
    if not os.path.exists(scene_label_dir):
        print_yellow(f"  Warning: Label directory not found: {scene_label_dir}")
        return None
    
    if not os.path.exists(scene_data_dir):
        print_yellow(f"  Warning: Data directory not found: {scene_data_dir}")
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
        parser = Parser(data_dir=scene_data_dir, factor=factor, normalize=True, test_every=8)
    except Exception as e:
        print_yellow(f"  Warning: Failed to load COLMAP data: {e}")
        return None
    
    # Load CLIP model
    clip_model, _, tokenizer = load_openclip_model(device)
    
    # Load GT annotations
    gt_ann, gt_image_shape = load_3dovs_gt(scene_label_dir)
    
    if not gt_ann:
        print_yellow("  Warning: No GT annotations found")
        return None
    
    print(f"  Evaluation cameras: {sorted(gt_ann.keys())}")
    print(f"  GT image shape: {gt_image_shape}")
    
    # Evaluate each camera
    all_ious = []
    all_levels = []
    iou_per_cam = defaultdict(list)
    examples = []
    
    # 检查是否有畸变参数
    has_distortion = hasattr(parser, 'params_dict') and any(
        len(params) > 0 for params in parser.params_dict.values()
    )
    if has_distortion:
        print("  Camera has distortion, will undistort GT masks and images")
    
    for cam_id, cam_ann in tqdm(gt_ann.items(), desc="Evaluating cameras"):
        # Get camera parameters
        if cam_id >= len(parser.camtoworlds):
            print_yellow(f"    Warning: Camera ID {cam_id} out of range")
            continue
        
        c2w = parser.camtoworlds[cam_id]
        parser_cam_id = parser.camera_ids[cam_id]
        K = parser.Ks_dict[parser_cam_id]
        width, height = parser.imsize_dict[parser_cam_id]
        
        # 获取该相机的畸变校正参数
        cam_has_distortion = False
        mapx, mapy, roi = None, None, None
        if has_distortion and parser_cam_id in parser.params_dict:
            params = parser.params_dict[parser_cam_id]
            if len(params) > 0:
                cam_has_distortion = True
                mapx = parser.mapx_dict[parser_cam_id]
                mapy = parser.mapy_dict[parser_cam_id]
                roi = parser.roi_undist_dict[parser_cam_id]
        
        # Load RGB image for visualization
        rgb_img = None
        if do_save_vis:
            # 尝试多种可能的图像路径
            possible_paths = [
                os.path.join(scene_data_dir, "images", f"{cam_id:02d}.jpg"),
                os.path.join(scene_data_dir, "images", f"{cam_id:02d}.png"),
                os.path.join(scene_data_dir, f"images_{factor}", f"{cam_id:02d}.jpg"),
                os.path.join(scene_data_dir, f"images_{factor}", f"{cam_id:02d}.png"),
            ]
            # 也尝试使用 parser 的图像路径
            if cam_id < len(parser.image_paths):
                possible_paths.insert(0, parser.image_paths[cam_id])
            
            img_path = None
            for p in possible_paths:
                if os.path.exists(p):
                    img_path = p
                    break
            
            if img_path is not None:
                rgb_img = cv2.imread(img_path)
                rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
                
                # 如果有畸变，对 RGB 图像进行 undistort
                if cam_has_distortion:
                    rgb_img = undistort_image(rgb_img, mapx, mapy, roi)
                else:
                    # 没有畸变时直接 resize
                    rgb_img = cv2.resize(rgb_img, (width, height))
        
        # Process each query
        for query, gt_mask in cam_ann.items():
            # 对 GT mask 进行畸变校正（如果需要）
            if cam_has_distortion:
                gt_mask_resized = undistort_mask(gt_mask, mapx, mapy, roi)
                # 确保尺寸匹配（undistort 后应该已经是正确尺寸）
                if gt_mask_resized.shape != (height, width):
                    gt_mask_resized = cv2.resize(
                        gt_mask_resized.astype(np.uint8), (width, height),
                        interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
            else:
                # 没有畸变时直接 resize
                if gt_mask.shape != (height, width):
                    gt_mask_resized = cv2.resize(
                        gt_mask.astype(np.uint8), (width, height),
                        interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                else:
                    gt_mask_resized = gt_mask
            
            # Encode text query
            text_features = encode_text_query(clip_model, tokenizer, query, device)
            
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
            smoothed_maps = [smooth_similarity_map(sm) for sm in sim_maps]
            max_scores = [sm.max() for sm in smoothed_maps]
            best_score = max(max_scores)
            chosen_level_index = next(
                index
                for index, score in enumerate(max_scores)
                if score >= best_score - level_selection_margin
            )
            chosen_scene_level = scene_levels[chosen_level_index]
            
            # Segmentation: select top clusters based on similarity
            cluster_sims = cluster_sims_per_level[chosen_level_index]
            selected_clusters = select_top_clusters(cluster_sims, threshold_ratio=cluster_thresh_ratio)
            
            # Print debug info: selected clusters and their similarities
            if cluster_sims:
                sorted_sims = sorted(cluster_sims.items(), key=lambda x: x[1], reverse=True)
                max_sim = sorted_sims[0][1] if sorted_sims else 0
                threshold = cluster_thresh_ratio * max_sim
                print(f"      Query: '{query}' | Scene level: {chosen_scene_level} | Max sim: {max_sim:.4f} | Thresh: {threshold:.4f}")
                print(f"        Selected clusters: {selected_clusters}")
                print(f"        Top-5 cluster sims: {[(cid, f'{sim:.4f}') for cid, sim in sorted_sims[:5]]}")
            else:
                print(f"      Query: '{query}' | Scene level: {chosen_scene_level} | No cluster similarities found!")
            
            # Render mask from selected clusters
            pred_mask = render_cluster_mask(
                splats, label_matrix, selected_clusters, chosen_scene_level,
                c2w, K, width, height, device
            )
            
            # Compute IoU
            iou = compute_iou(pred_mask, gt_mask_resized)
            
            all_ious.append(iou)
            all_levels.append(chosen_scene_level)
            iou_per_cam[cam_id].append(iou)
            examples.append({
                "camera_id": int(cam_id),
                "query": query,
                "scene_level": int(chosen_scene_level),
                "iou": float(iou),
                "selected_clusters": [int(cluster_id) for cluster_id in selected_clusters],
                "max_similarity": float(max_sim) if cluster_sims else None,
                "similarity_threshold": float(threshold) if cluster_sims else None,
            })
            
            # Save visualization
            if do_save_vis and rgb_img is not None:
                vis_dir = Path(vis_output_dir)
                save_vis_result(
                    rgb_img, sim_maps, pred_mask, gt_mask_resized,
                    chosen_level_index, iou, vis_dir, cam_id, query
                )
    
    if not all_ious:
        return None
    
    return {
        'iou_per_cam': dict(iou_per_cam),
        'all_ious': all_ious,
        'chosen_levels': all_levels,
        'examples': examples,
    }


def main():
    parser = argparse.ArgumentParser(
        description="3D-OVS Benchmark Evaluation for Hierarchical Feature GS"
    )
    parser.add_argument(
        "--results_dir", type=str,
        default="outputs/3d_ovs",
        help="Base directory containing trained models"
    )
    parser.add_argument(
        "--label_dir", type=str,
        default="data/3d-ovs/label",
        help="3D-OVS label directory"
    )
    parser.add_argument(
        "--data_dir", type=str,
        default="data/3d-ovs",
        help="3D-OVS data directory for COLMAP data"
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
        "--level_selection_margin", type=float, default=0.0,
        help="Prefer the coarsest level within this absolute score margin of the best level (default: 0.0)"
    )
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
    if args.level_selection_margin < 0:
        parser.error("--level_selection_margin must be non-negative")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("="*60)
    print_cyan("3D-OVS Benchmark Evaluation")
    print("="*60)
    print(f"Results directory: {args.results_dir}")
    print(f"Label directory: {args.label_dir}")
    print(f"Data directory: {args.data_dir}")
    print(f"Number of levels: {args.num_levels}")
    print(f"Cluster threshold ratio: {args.cluster_thresh}")
    print(f"Level selection margin: {args.level_selection_margin}")
    print(f"Image factor: {args.factor}")
    print(f"Device: {device}")
    
    # Find all scenes
    if args.scenes:
        scenes = args.scenes
    else:
        scenes = sorted([d for d in os.listdir(args.label_dir)
                        if os.path.isdir(os.path.join(args.label_dir, d))])
    
    print(f"Scenes to evaluate: {scenes}")
    
    # Setup visualization directory
    vis_dir = args.vis_dir
    if args.save_vis and vis_dir is None:
        vis_dir = os.path.join(args.results_dir, "3dovs_visualizations")
    
    # Evaluate each scene
    all_results = {}
    for scene in scenes:
        results = evaluate_scene(
            scene_name=scene,
            results_dir=args.results_dir,
            label_dir=args.label_dir,
            data_dir=args.data_dir,
            num_levels=args.num_levels,
            cluster_thresh_ratio=args.cluster_thresh,
            level_selection_margin=args.level_selection_margin,
            factor=args.factor,
            device=device,
            do_save_vis=args.save_vis,
            vis_output_dir=vis_dir,
        )
        
        if results is not None:
            all_results[scene] = results
            
            # Print per-scene metrics
            mean_iou = np.mean(results['all_ious'])
            print_green(f"  Scene {scene}: mIoU = {mean_iou:.4f}")
            
            # Print per-camera metrics
            for cam_id, cam_ious in sorted(results['iou_per_cam'].items()):
                cam_mean_iou = np.mean(cam_ious)
                print(f"    Camera {cam_id}: mIoU = {cam_mean_iou:.4f} ({len(cam_ious)} queries)")
    
    # Compute and print aggregate metrics
    print("\n" + "="*60)
    print_cyan("3D-OVS Benchmark Results Summary")
    print("="*60)
    
    if not all_results:
        print_yellow("No scenes were successfully evaluated.")
        if args.report_dir:
            write_evaluation_report(
                args.report_dir,
                "3d_ovs",
                {"settings": vars(args), "scenes": {}, "overall": {}},
            )
        return
    
    # Print per-scene metrics table
    print(f"\n{'Scene':<20} {'mIoU':>10} {'Queries':>10} {'Cameras':>10}")
    print("-" * 52)
    
    total_ious = []
    
    for scene, results in all_results.items():
        mean_iou = np.mean(results['all_ious'])
        n_queries = len(results['all_ious'])
        n_cameras = len(results['iou_per_cam'])
        
        print(f"{scene:<20} {mean_iou:>10.4f} {n_queries:>10} {n_cameras:>10}")
        
        total_ious.extend(results['all_ious'])
    
    # Overall averages
    avg_iou = np.mean(total_ious)
    
    print("-" * 52)
    print_green(f"{'Overall':<20} {avg_iou:>10.4f} {len(total_ious):>10}")
    print()
    
    # Print final summary
    print_green(f"✅ Evaluated {len(all_results)}/{len(scenes)} scenes")
    print_green(f"📊 Mean IoU (Segmentation): {avg_iou:.4f}")
    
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
        scene_reports = {}
        for scene, results in all_results.items():
            per_camera = {
                str(camera_id): float(np.mean(camera_ious))
                for camera_id, camera_ious in results["iou_per_cam"].items()
            }
            scene_reports[scene] = {
                "summary": {
                    "mIoU": float(np.mean(results["all_ious"])),
                    "num_queries": len(results["all_ious"]),
                    "num_cameras": len(results["iou_per_cam"]),
                    "per_camera_mIoU": per_camera,
                },
                "examples": results["examples"],
            }
        write_evaluation_report(
            args.report_dir,
            "3d_ovs",
            {
                "settings": vars(args),
                "scenes": scene_reports,
                "overall": {"mIoU": float(avg_iou), "num_queries": len(total_ious)},
            },
        )


if __name__ == "__main__":
    main()
