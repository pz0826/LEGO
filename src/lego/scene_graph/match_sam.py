#!/usr/bin/env python3
"""
将聚类结果映射到2D mask(基于SAM mask匹配的版本)

通过匹配cluster mask与SAM mask来获得高质量的分割边界: 
1. 加载每帧的cluster masks和对应的SAM masks
2. 使用GPU稀疏矩阵乘法并行计算所有cluster mask与SAM mask的IOU
3. 为每个cluster选择IOC>0.8且IOU最大的SAM mask
4. 保存选中的SAM mask为CSR稀疏矩阵

支持畸变校正: 
- 当数据集存在畸变时, Parser会自动对SAM mask进行undistort处理
- 本脚本通过初始化Parser来获取处理后的SAM mask路径
"""

import os
import sys
import numpy as np
import torch
import tqdm
from typing import Dict, List, Tuple, Optional
from scipy.sparse import csr_matrix, load_npz
from dataclasses import dataclass

from lego.data.images import resolve_image_folder

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(__file__))


@dataclass
class Config:
    # 数据目录(包含images子文件夹)
    data_dir: str = "data/example"
    # 图像分辨率: None -> images/, "2" -> images_2/, etc.
    data_factor: int = 2
    # Cluster mask目录
    cluster_mask_dir: str = "outputs/example/clustering/masks"
    # SAM mask目录(原始SAM mask路径, 如果有畸变会自动处理)
    sam_mask_dir: str = "outputs/example/masks/leveled"
    # 输出目录(如果为None, 则与cluster_mask_dir相同)
    output_dir: Optional[str] = None
    # IOC阈值
    ioc_threshold: float = 0.8
    # 是否启用批处理以降低显存需求
    use_batch: bool = False


def load_cluster_mask_file(filepath: str) -> Tuple[csr_matrix, np.ndarray, int, int]:
    """加载单个cluster mask文件"""
    data = np.load(filepath, allow_pickle=True)
    masks_csr = csr_matrix(
        (data['masks'], data['indices'], data['indptr']),
        shape=tuple(data['shape'])
    )
    cluster_ids = data['cluster_ids']
    height = int(data['height'])
    width = int(data['width'])
    return masks_csr, cluster_ids, height, width


def load_sam_mask_file(filepath: str, target_hw: int) -> Optional[csr_matrix]:
    """加载SAM mask文件"""
    if not os.path.exists(filepath):
        return None
    
    try:
        sam_masks_csr = load_npz(filepath)
        # SAM mask格式是(N, H*W+4), 最后4位是二进制level编码, 需要去掉
        sam_total_cols = sam_masks_csr.shape[1]
        if sam_total_cols == target_hw + 4:
            sam_masks_data = sam_masks_csr[:, :target_hw]
        elif sam_total_cols == target_hw:
            sam_masks_data = sam_masks_csr
        else:
            print(
                f"Warning: SAM mask width mismatch ({sam_total_cols}; "
                f"expected {target_hw} or {target_hw + 4})."
            )
            return None
        return sam_masks_data
    except Exception as e:
        print(f"Warning: failed to load SAM mask: {e}")
        return None


def compute_iou_gpu_sparse(
    cluster_masks: torch.Tensor,  # [num_clusters, H*W] bool, GPU
    sam_masks,                    # use_batch=False: [num_sam, H*W] bool GPU tensor
                                  # use_batch=True:  [num_sam, H*W] bool CPU numpy array
    use_batch: bool = False,      # 是否使用分批加载(避免OOM)
    sam_batch_size: int = 200,    # use_batch=True时, 每批处理的SAM mask数量
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    使用GPU计算所有cluster mask与所有SAM mask的IOU、IOC、IOS
    
    Args:
        cluster_masks: [num_clusters, H*W] bool tensor on GPU
        sam_masks: SAM masks, 根据use_batch参数决定类型
        use_batch: 是否分批加载SAM masks(避免OOM)
        sam_batch_size: 分批时每批的大小
    
    Returns:
        iou: [num_clusters, num_sam]
        ioc: [num_clusters, num_sam] - intersection / cluster_area
        ios: [num_clusters, num_sam] - intersection / sam_area
    """
    device = cluster_masks.device
    num_sam = sam_masks.shape[0]
    
    # cluster一次性转为float(通常较小)
    cluster_float = cluster_masks.float()  # [num_clusters, H*W]
    cluster_areas = cluster_float.sum(dim=1, keepdim=True)  # [num_clusters, 1]
    
    if use_batch:
        # 分批处理SAM masks(从CPU分批加载到GPU)
        intersection_list = []
        sam_areas_list = []
        
        for batch_start in range(0, num_sam, sam_batch_size):
            batch_end = min(batch_start + sam_batch_size, num_sam)
            
            # 从CPU分批加载到GPU
            sam_batch_np = sam_masks[batch_start:batch_end]  # [batch, H*W] bool, CPU
            sam_batch_float = torch.from_numpy(sam_batch_np.astype(np.float32)).to(device)  # [batch, H*W] float, GPU
            
            # 计算intersection: [num_clusters, batch]
            intersection_batch = torch.mm(cluster_float, sam_batch_float.t())
            intersection_list.append(intersection_batch)
            
            # 计算SAM面积: [batch, 1]
            sam_areas_batch = sam_batch_float.sum(dim=1, keepdim=True)
            sam_areas_list.append(sam_areas_batch)
            
            del sam_batch_float  # 立即释放GPU内存
        
        # 拼接结果
        intersection = torch.cat(intersection_list, dim=1)  # [num_clusters, num_sam]
        sam_areas = torch.cat(sam_areas_list, dim=0).t()    # [1, num_sam]
        
        del intersection_list, sam_areas_list
    else:
        # 原始方式: SAM masks已经在GPU上
        sam_float = sam_masks.float()  # [num_sam, H*W]
        intersection = torch.mm(cluster_float, sam_float.t())  # [num_clusters, num_sam]
        sam_areas = sam_float.sum(dim=1, keepdim=True).t()     # [1, num_sam]
    
    # union = cluster_area + sam_area - intersection
    union = cluster_areas + sam_areas - intersection
    
    # 避免除零
    iou = torch.zeros_like(intersection)
    ioc = torch.zeros_like(intersection)
    ios = torch.zeros_like(intersection)
    
    valid_union = union > 0
    iou[valid_union] = intersection[valid_union] / union[valid_union]
    
    valid_cluster = cluster_areas > 0
    valid_cluster_expanded = valid_cluster.expand_as(intersection)
    ioc[valid_cluster_expanded] = intersection[valid_cluster_expanded] / cluster_areas.expand_as(intersection)[valid_cluster_expanded]
    
    valid_sam = sam_areas > 0
    valid_sam_expanded = valid_sam.expand_as(intersection)
    ios[valid_sam_expanded] = intersection[valid_sam_expanded] / sam_areas.expand_as(intersection)[valid_sam_expanded]
    
    return iou, ioc, ios


def find_best_sam_masks_gpu(
    cluster_masks_csr: csr_matrix,  # [num_clusters, H*W]
    sam_masks_csr: csr_matrix,      # [num_sam, H*W]
    cluster_ids: np.ndarray,
    ioc_threshold: float = 0.8,
    device: str = "cuda",
    use_batch: bool = False,         # 是否分批加载SAM masks
) -> Dict[int, Tuple[np.ndarray, float, float]]:
    """
    为每个cluster找到最佳匹配的SAM mask
    
    Args:
        use_batch: 是否分批加载SAM masks到GPU(降低显存需求, 避免OOM)
                   True: SAM masks保持在CPU, 分批加载到GPU计算
                   False: 一次性将所有SAM masks加载到GPU
    
    Returns:
        {cluster_id: (sam_mask, best_iou, best_ioc)} 或 {} 如果没找到
    """
    num_sam = sam_masks_csr.shape[0]
    
    if num_sam == 0:
        return {}
    
    cluster_dense = torch.from_numpy(cluster_masks_csr.toarray().astype(np.float32)).to(device)
    
    if use_batch:
        # SAM masks保持在CPU上, 在compute_iou_gpu_sparse中分批加载
        sam_dense = sam_masks_csr.toarray().astype(bool)  # [num_sam, H*W] bool, CPU numpy
    else:
        sam_dense = torch.from_numpy(sam_masks_csr.toarray().astype(np.float32)).to(device)
    
    with torch.no_grad():
        # 计算IOU、IOC
        iou, ioc, ios = compute_iou_gpu_sparse(cluster_dense > 0, sam_dense, use_batch=use_batch)
        
        # 对每个cluster, 找到IOC>threshold中IOU最大的SAM mask
        results = {}
        
        for i, cluster_id in enumerate(cluster_ids):
            # 该cluster对应的所有SAM mask的IOC
            cluster_ioc = ioc[i]  # [num_sam]
            cluster_iou = iou[i]  # [num_sam]
            
            # 找到IOC>threshold的mask
            valid_mask = cluster_ioc >= ioc_threshold
            
            if valid_mask.sum() == 0:
                # 没有满足IOC阈值的, 跳过
                continue
            
            # 在满足IOC阈值的mask中找IOU*IOC最大的
            masked_iou = cluster_iou.clone()
            masked_iou[~valid_mask] = -1  # 不满足条件的设为-1
            
            masked_ioc = cluster_ioc.clone()
            masked_ioc[~valid_mask] = -1  # 不满足条件的设为-1
            
            best_sam_idx = torch.argmax(masked_iou*masked_ioc).item() # 同时考虑IOU和IOC
            best_iou = cluster_iou[best_sam_idx].item()
            best_ioc = cluster_ioc[best_sam_idx].item()
            
            # 获取对应的SAM mask
            sam_mask = sam_masks_csr[best_sam_idx].toarray().flatten().astype(bool)
            
            results[cluster_id] = (sam_mask, best_iou, best_ioc)
    
    return results


def process_single_frame(
    frame_id: int,
    cluster_mask_path: str,
    sam_mask_path: str,
    ioc_threshold: float = 0.8,
    device: str = "cuda",
    use_batch: bool = False,
) -> Tuple[List[np.ndarray], List[int], int, int]:
    """
    处理单帧: 匹配cluster masks与SAM masks
    
    Returns:
        (matched_sam_masks, matched_cluster_ids, height, width)
    """
    # 加载cluster mask
    cluster_masks_csr, cluster_ids, height, width = load_cluster_mask_file(cluster_mask_path)
    hw = height * width
    
    # 加载SAM mask
    sam_masks_csr = load_sam_mask_file(sam_mask_path, hw)
    
    if sam_masks_csr is None:
        return [], [], height, width
    
    # GPU匹配
    matches = find_best_sam_masks_gpu(
        cluster_masks_csr=cluster_masks_csr,
        sam_masks_csr=sam_masks_csr,
        cluster_ids=cluster_ids,
        ioc_threshold=ioc_threshold,
        device=device,
        use_batch=use_batch,
    )
    
    # 收集结果
    matched_masks = []
    matched_ids = []
    
    for cluster_id in cluster_ids:
        if cluster_id in matches:
            sam_mask, best_iou, best_ioc = matches[cluster_id]
            matched_masks.append(sam_mask)
            matched_ids.append(cluster_id)
    
    return matched_masks, matched_ids, height, width


def main(cfg: Config):
    print("="*60)
    print("Clustering to CLIP Mask (SAM Matching Based)")
    print("="*60)
    
    # 根据 data_dir 和 resolution 构建 image_dir
    image_dir = resolve_image_folder(cfg.data_dir, cfg.data_factor)
    
    # output_dir 默认与 cluster_mask_dir 相同
    output_dir = cfg.output_dir if cfg.output_dir else cfg.cluster_mask_dir
    
    print(f"Data dir: {cfg.data_dir}")
    print(f"Data factor: {cfg.data_factor}")
    print(f"Image dir: {image_dir}")
    print(f"Cluster mask dir: {cfg.cluster_mask_dir}")
    print(f"SAM mask dir (original): {cfg.sam_mask_dir}")
    print(f"Output dir: {output_dir}")
    print(f"IOC threshold: {cfg.ioc_threshold}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # 初始化 Parser 以获取处理后的 SAM mask 路径(自动处理畸变校正)
    print("\nPreparing processed SAM masks...")
    from lego.data.colmap_direct import Parser
    parser = Parser(
        data_dir=cfg.data_dir,
        factor=cfg.data_factor,
        normalize=True,
        test_every=8,
        sam_mask_dir=cfg.sam_mask_dir,
    )
    
    # 获取处理后的 SAM mask 文件映射
    sam_mask_files = parser.sam_mask_files  # {image_name: mask_path}
    if sam_mask_files is None:
        raise ValueError(f"Unable to load SAM masks from {cfg.sam_mask_dir}")
    
    print(f"Found {len(sam_mask_files)} processed SAM mask files")
    
    # 获取图像名称列表(使用parser的顺序)
    image_names = parser.image_names
    print(f"Found {len(image_names)} images")
    
    # 找到所有cluster mask文件
    cluster_mask_files = sorted([
        f for f in os.listdir(cfg.cluster_mask_dir)
        if f.startswith("frame_") and f.endswith(".npz") and "_CLIP" not in f
    ])
    print(f"Found {len(cluster_mask_files)} cluster mask files")
    
    # 统计
    total_clusters = 0
    matched_clusters = 0
    saved_frames = 0
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 逐帧处理
    print(f"\n{'='*60}")
    print("Processing frames...")
    print(f"{'='*60}")
    
    for filename in tqdm.tqdm(cluster_mask_files, desc="Processing frames"):
        frame_id = int(filename.split("_")[1].split(".")[0])
        cluster_mask_path = os.path.join(cfg.cluster_mask_dir, filename)
        
        # 从 parser 获取处理后的 SAM mask 路径
        if frame_id >= len(image_names):
            continue
        image_name = image_names[frame_id]
        
        # 使用 parser.sam_mask_files 获取处理后的路径(已处理畸变校正)
        if image_name not in sam_mask_files:
            print(f"Warning: no SAM mask for {image_name}; skipping frame.")
            continue
        sam_mask_path = sam_mask_files[image_name]
        
        # 处理该帧
        matched_masks, matched_ids, height, width = process_single_frame(
            frame_id=frame_id,
            cluster_mask_path=cluster_mask_path,
            sam_mask_path=sam_mask_path,
            ioc_threshold=cfg.ioc_threshold,
            device=device,
            use_batch=cfg.use_batch,
        )
        
        # 统计该帧的cluster数
        data = np.load(cluster_mask_path, allow_pickle=True)
        frame_cluster_count = len(data['cluster_ids'])
        total_clusters += frame_cluster_count
        matched_clusters += len(matched_ids)
        
        if len(matched_masks) == 0:
            continue
        
        # 保存匹配的SAM masks
        masks_stack = np.stack(matched_masks, axis=0).astype(np.uint8)
        sparse_masks = csr_matrix(masks_stack)
        
        output_filename = f"frame_{frame_id:04d}_CLIP.npz"
        output_path = os.path.join(output_dir, output_filename)
        
        np.savez_compressed(
            output_path,
            masks=sparse_masks.data,
            indices=sparse_masks.indices,
            indptr=sparse_masks.indptr,
            shape=sparse_masks.shape,
            cluster_ids=np.array(matched_ids, dtype=np.int32),
            height=height,
            width=width,
        )
        saved_frames += 1
    
    # 打印统计
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"Total cluster-frame pairs: {total_clusters}")
    print(f"Matched cluster-frame pairs: {matched_clusters}")
    print(f"Match rate: {matched_clusters/max(total_clusters,1)*100:.1f}%")
    print(f"Saved frames: {saved_frames}")
    print(f"\nDone! Masks saved to {output_dir}")


if __name__ == "__main__":
    import tyro
    cfg = tyro.cli(Config)
    
    # Print configuration summary
    print("=" * 60)
    print("Configuration Summary")
    print("=" * 60)
    print(f"  Data directory: {cfg.data_dir}")
    print(f"  Resolution: {cfg.data_factor}")
    print(f"  Cluster mask dir: {cfg.cluster_mask_dir}")
    print(f"  SAM mask dir: {cfg.sam_mask_dir}")
    print(f"  Output dir: {cfg.output_dir}")
    print(f"  IOC threshold: {cfg.ioc_threshold}")
    print(f"  Use batch: {cfg.use_batch}")
    print("=" * 60)
    
    main(cfg)
