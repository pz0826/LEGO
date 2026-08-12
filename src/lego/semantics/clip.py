#!/usr/bin/env python3
"""
将SAM mask映射到CLIP特征(简化版)

功能: 
1. 加载 clustering_2_mask_CLIP.py 导出的 SAM masks(frame_*_CLIP.npz格式)
2. 使用OpenCLIP提取SAM mask区域的特征(bbox裁切 + resize + 非mask像素置0)
3. 输出[N_cluster, D]维度的簇特征矩阵

支持畸变校正: 
- 当数据集存在畸变时, 自动使用 Parser 的 mapx/mapy 对图像进行校正
- 确保使用的图像与 SAM mask 的尺寸匹配

注意: 此脚本需要先运行 clustering_2_mask_CLIP.py 生成 SAM mask 文件
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import tqdm
from typing import Dict, List, Tuple, Optional
from scipy.sparse import csr_matrix
import cv2
from dataclasses import dataclass

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(__file__))

try:
    import open_clip
except ImportError:
    print("Error: open_clip is not installed. Install it with `pip install open-clip-torch`")
    sys.exit(1)


@dataclass
class Config:
    # Directory to save results
    result_dir: str = "outputs/example"
    # Data directory (for initializing Parser to handle distortion)
    data_dir: str = "data/example"
    # Data factor (image downscaling factor)
    data_factor: int = 2
    # Image directory (optional, if None will use parser's image_paths)
    image_dir: Optional[str] = None


# ===== OpenCLIP配置 =====
CLIP_MODEL_TYPE = "hf-hub:timm/PE-Core-bigG-14-448"
CLIP_MODEL_PRETRAINED = None
CLIP_N_DIMS = 1280
CLIP_INPUT_SIZE = 448


def load_openclip_model(device: str = "cuda"):
    """加载OpenCLIP模型"""
    print(f"Loading OpenCLIP {CLIP_MODEL_TYPE}...")
    
    if CLIP_MODEL_PRETRAINED is not None:
        model, _, preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL_TYPE,
            pretrained=CLIP_MODEL_PRETRAINED,
            precision="fp16",
        )
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL_TYPE,
            precision="fp16",
        )
    
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_TYPE)
    print(f"OpenCLIP model loaded. Feature dim: {CLIP_N_DIMS}, Input size: {CLIP_INPUT_SIZE}")
    return model, preprocess, tokenizer


def load_clip_mask_files(mask_dir: str) -> Dict[int, Tuple[csr_matrix, np.ndarray, int, int]]:
    """
    加载所有帧的CLIP mask文件(frame_*_CLIP.npz格式)
    
    Returns:
        Dict: {frame_id: (masks_csr, cluster_ids, height, width)}
    """
    mask_files = {}
    
    for filename in os.listdir(mask_dir):
        if filename.startswith("frame_") and filename.endswith("_CLIP.npz"):
            frame_id = int(filename.split("_")[1])
            filepath = os.path.join(mask_dir, filename)
            
            data = np.load(filepath, allow_pickle=True)
            
            masks_csr = csr_matrix(
                (data['masks'], data['indices'], data['indptr']),
                shape=tuple(data['shape'])
            )
            cluster_ids = data['cluster_ids']
            height = int(data['height'])
            width = int(data['width'])
            
            mask_files[frame_id] = (masks_csr, cluster_ids, height, width)
    
    print(f"Loaded {len(mask_files)} CLIP mask files from {mask_dir}")
    return mask_files


def get_masked_crop(
    image: np.ndarray,       # [H, W, 3] RGB
    mask: np.ndarray,        # [H, W] bool
    target_size: int = CLIP_INPUT_SIZE,
) -> np.ndarray:
    """
    获取mask区域的裁切图像(非mask部分置0)
    
    Args:
        image: 原始图像 [H, W, 3]
        mask: 二值mask [H, W]
        target_size: 目标尺寸
        
    Returns:
        cropped_image: [target_size, target_size, 3]
    """
    # 非mask区域置0
    masked_image = image.copy()
    masked_image[~mask] = 0
    
    # 计算bbox
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not np.any(rows) or not np.any(cols):
        return np.zeros((target_size, target_size, 3), dtype=np.uint8)
    
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    
    # 裁切
    cropped = masked_image[y_min:y_max+1, x_min:x_max+1]
    
    # Pad成正方形
    h, w = cropped.shape[:2]
    max_side = max(h, w)
    padded = np.zeros((max_side, max_side, 3), dtype=np.uint8)
    
    y_offset = (max_side - h) // 2
    x_offset = (max_side - w) // 2
    padded[y_offset:y_offset+h, x_offset:x_offset+w] = cropped
    
    # Resize
    resized = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    
    return resized


def extract_clip_features_batch(
    model,
    image_crops: List[np.ndarray],
    device: str = "cuda",
    batch_size: int = 64,
) -> torch.Tensor:
    """批量使用CLIP提取图像特征"""
    if len(image_crops) == 0:
        return torch.zeros((0, CLIP_N_DIMS), device=device)
    
    normalize = transforms.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711],
    )
    
    all_features = []
    
    for i in range(0, len(image_crops), batch_size):
        batch_crops = image_crops[i:i+batch_size]
        
        batch_tensors = []
        for crop in batch_crops:
            tensor = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
            tensor = normalize(tensor)
            batch_tensors.append(tensor)
        
        batch_tensor = torch.stack(batch_tensors, dim=0).to(device).half()
        
        with torch.no_grad():
            features = model.encode_image(batch_tensor)
        
        all_features.append(features.float())
    
    return torch.cat(all_features, dim=0)


def compute_cluster_features_clip(
    clip_mask_files: Dict[int, Tuple[csr_matrix, np.ndarray, int, int]],
    parser,
    image_names: List[str],
    model,
    device: str = "cuda",
) -> Tuple[torch.Tensor, List[int]]:
    """
    计算所有簇的CLIP特征
    
    Args:
        clip_mask_files: {frame_id: (masks_csr, cluster_ids, height, width)}
        parser: Parser实例(用于加载和处理图像)
        image_names: 图像名称列表
        model: OpenCLIP模型
        device: 设备
        
    Returns:
        cluster_features: [N_clusters, D]
        cluster_ids_list: 簇ID列表
    """
    # 收集所有cluster_id
    all_cluster_ids = set()
    for frame_id, (masks_csr, cluster_ids, h, w) in clip_mask_files.items():
        all_cluster_ids.update(cluster_ids.tolist())
    all_cluster_ids = sorted(list(all_cluster_ids))
    
    num_clusters = len(all_cluster_ids)
    cluster_id_to_idx = {cid: idx for idx, cid in enumerate(all_cluster_ids)}
    
    print(f"Total unique clusters: {num_clusters}")
    
    # 初始化累积器
    cluster_feature_sum = torch.zeros((num_clusters, CLIP_N_DIMS), dtype=torch.float32, device=device)
    cluster_feature_count = torch.zeros(num_clusters, dtype=torch.float32, device=device)
    
    total_masks_processed = 0
    
    print(f"\nProcessing {len(clip_mask_files)} frames...")
    
    for frame_id in tqdm.tqdm(sorted(clip_mask_files.keys()), desc="Extracting CLIP features"):
        masks_csr, cluster_ids, height, width = clip_mask_files[frame_id]
        
        # 使用 Parser 加载并处理图像(包括畸变校正)
        if frame_id >= len(parser.image_paths):
            continue
        
        image = load_and_undistort_image(parser, frame_id, height, width)
        if image is None:
            continue
        
        # 批量收集crops
        frame_crops = []
        frame_cluster_indices = []
        
        num_masks = masks_csr.shape[0]
        for mask_idx in range(num_masks):
            cluster_id = cluster_ids[mask_idx]
            cluster_idx = cluster_id_to_idx[cluster_id]
            
            # 获取SAM mask
            mask_flat = masks_csr[mask_idx].toarray().flatten().astype(bool)
            mask_2d = mask_flat.reshape(height, width)
            
            # 获取masked crop
            cropped = get_masked_crop(image, mask_2d)
            
            frame_crops.append(cropped)
            frame_cluster_indices.append(cluster_idx)
        
        # 批量提取CLIP特征
        if len(frame_crops) > 0:
            features = extract_clip_features_batch(model, frame_crops, device, batch_size=64)
            
            for i, cluster_idx in enumerate(frame_cluster_indices):
                cluster_feature_sum[cluster_idx] += features[i]
                cluster_feature_count[cluster_idx] += 1
            
            total_masks_processed += len(frame_crops)
    
    # 计算平均特征
    valid_mask = cluster_feature_count > 0
    cluster_features = torch.zeros((num_clusters, CLIP_N_DIMS), dtype=torch.float32, device=device)
    cluster_features[valid_mask] = cluster_feature_sum[valid_mask] / cluster_feature_count[valid_mask].unsqueeze(1)
    
    # 归一化特征
    cluster_features = F.normalize(cluster_features, p=2, dim=1)
    
    num_valid = valid_mask.sum().item()
    print(f"\nComputed CLIP features for {num_valid}/{num_clusters} clusters")
    print(f"   Total masks processed: {total_masks_processed}")
    print(f"   Feature dimension: {CLIP_N_DIMS}")
    
    return cluster_features.cpu(), all_cluster_ids


def save_cluster_features(
    cluster_features: torch.Tensor,
    cluster_ids: List[int],
    output_path: str
):
    """保存簇特征"""
    np.savez_compressed(
        output_path,
        cluster_features=cluster_features.numpy(),
        cluster_ids=np.array(cluster_ids, dtype=np.int32)
    )
    print(f"Saved cluster CLIP features to {output_path}")
    print(f"  Shape: {cluster_features.shape}")


def load_and_undistort_image(
    parser,
    image_idx: int,
    target_height: int,
    target_width: int,
) -> Optional[np.ndarray]:
    """
    加载图像并进行畸变校正(如果需要)
    
    Args:
        parser: Parser实例
        image_idx: 图像索引
        target_height: 目标高度(与mask匹配)
        target_width: 目标宽度(与mask匹配)
        
    Returns:
        image: [H, W, 3] RGB图像, 或None如果失败
    """
    # 加载原始图像
    image_path = parser.image_paths[image_idx]
    if not os.path.exists(image_path):
        return None
    
    image = cv2.imread(image_path)
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 获取相机ID和畸变参数
    camera_id = parser.camera_ids[image_idx]
    params = parser.params_dict[camera_id]
    
    # 如果有畸变, 进行校正
    if len(params) > 0 and hasattr(parser, 'mapx_dict'):
        mapx = parser.mapx_dict.get(camera_id)
        mapy = parser.mapy_dict.get(camera_id)
        roi = parser.roi_undist_dict.get(camera_id)
        
        if mapx is not None and mapy is not None:
            # 获取 mapx/mapy 的预期输入尺寸
            map_h, map_w = mapx.shape[:2]
            img_h, img_w = image.shape[:2]
            
            # 如果图像尺寸与 mapx/mapy 不匹配, 先 resize
            if img_h != map_h or img_w != map_w:
                image = cv2.resize(image, (map_w, map_h), interpolation=cv2.INTER_LINEAR)
            
            # 应用 remap 进行畸变校正
            image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
            
            # 应用 ROI 裁剪
            if roi is not None:
                x, y, w, h = roi
                image = image[y:y+h, x:x+w]
    
    # 确保最终尺寸与 mask 匹配
    img_h, img_w = image.shape[:2]
    if img_h != target_height or img_w != target_width:
        image = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    
    return image


def main(cfg: Config):
    print("="*60)
    print("SAM Mask to CLIP Feature Extraction (Simplified)")
    print("="*60)
    
    # 路径配置
    result_dir = cfg.result_dir
    mask_dir = os.path.join(result_dir, "clustering/masks")
    output_dir = os.path.join(result_dir, "clustering")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"\nResult dir: {result_dir}")
    print(f"Mask dir: {mask_dir}")
    print(f"Data dir: {cfg.data_dir}")
    print(f"Data factor: {cfg.data_factor}")
    print(f"Output dir: {output_dir}")
    print(f"Device: {device}")
    
    # 初始化 Parser(用于获取图像路径和处理畸变)
    print(f"\n{'='*60}")
    print("Initializing Parser...")
    print(f"{'='*60}")
    
    from lego.data.colmap_direct import Parser
    parser = Parser(
        data_dir=cfg.data_dir,
        factor=cfg.data_factor,
        normalize=True,
        test_every=8,
    )
    
    # 使用 parser 的图像名称
    image_names = [os.path.splitext(os.path.basename(p))[0] for p in parser.image_paths]
    print(f"Found {len(image_names)} images")
    
    # 检查是否有畸变需要处理
    has_distortion = any(len(params) > 0 for params in parser.params_dict.values())
    print(f"Has distortion: {has_distortion}")
    
    # 加载CLIP mask文件
    print(f"\n{'='*60}")
    print("Loading CLIP mask files...")
    print(f"{'='*60}")
    
    clip_mask_files = load_clip_mask_files(mask_dir)
    
    if len(clip_mask_files) == 0:
        raise FileNotFoundError(
            f"No CLIP mask files (frame_*_CLIP.npz) found in {mask_dir}. "
            "Please run clustering_2_mask_CLIP.py first."
        )
    
    # 加载OpenCLIP模型
    print(f"\n{'='*60}")
    print("Loading OpenCLIP model...")
    print(f"{'='*60}")
    
    model, preprocess, tokenizer = load_openclip_model(device)
    
    # 计算簇特征
    print(f"\n{'='*60}")
    print("Computing cluster CLIP features...")
    print(f"{'='*60}")
    
    cluster_features, cluster_ids = compute_cluster_features_clip(
        clip_mask_files=clip_mask_files,
        parser=parser,
        image_names=image_names,
        model=model,
        device=device,
    )
    
    # 保存结果
    print(f"\n{'='*60}")
    print("Saving results...")
    print(f"{'='*60}")
    
    output_path = os.path.join(output_dir, "cluster_features_CLIP.npz")
    save_cluster_features(cluster_features, cluster_ids, output_path)
    
    print(f"\n{'='*60}")
    print("Done!")
    print(f"{'='*60}")


if __name__ == "__main__":
    import tyro
    cfg = tyro.cli(Config)
    
    # Print configuration summary
    print("=" * 60)
    print("Configuration Summary")
    print("=" * 60)
    print(f"  Result directory: {cfg.result_dir}")
    print(f"  Data directory: {cfg.data_dir}")
    print(f"  Data factor: {cfg.data_factor}")
    print("=" * 60)
    
    main(cfg)
