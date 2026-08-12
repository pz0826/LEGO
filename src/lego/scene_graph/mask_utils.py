import numpy as np
import torch
from typing import Optional, Dict, List

from lego.levels import labels_at_scene_level


def compute_gs_to_pixel_mapping(
    means3d: torch.Tensor,  # [N, 3] 3D高斯核心位置
    means2d: torch.Tensor,  # [N, 2] or [1, N, 2] 屏幕空间像素坐标
    camtoworld: torch.Tensor,  # [4, 4] or [1, 4, 4] 相机外参矩阵
    K: torch.Tensor,  # [3, 3] or [1, 3, 3] 相机内参矩阵
    width: int,
    height: int,
    render_depth: Optional[torch.Tensor] = None,  # [H, W] 渲染的深度图
    depth_threshold: float = 0.2,  # 深度差异阈值(20%)
    return_torch: bool = True,  # 是否返回torch tensor(GPU加速)
) -> Dict[str, torch.Tensor]:
    """
    计算3D高斯核心到像素的映射关系(带深度一致性检查)- GPU加速版本
    
    Args:
        means3d: 3D高斯核心位置 [N, 3]
        means2d: 屏幕空间像素坐标 [N, 2] or [1, N, 2]
        camtoworld: 相机外参矩阵 [4, 4] or [1, 4, 4]
        K: 相机内参矩阵 [3, 3] or [1, 3, 3]
        width: 图像宽度
        height: 图像高度
        render_depth: 渲染的深度图 [H, W], 用于深度一致性检查
        depth_threshold: 深度差异阈值, 默认20%
        return_torch: 是否返回torch tensor(保持在GPU上)
        
    Returns:
        Dict containing (torch tensors on GPU if return_torch=True):
        - 'gs_indices': [M] Valid Gaussians的索引
        - 'pixel_coords': [M, 2] 对应的像素坐标 (x, y)
        - 'pixel_indices': [M] 对应的像素索引(y*width+x)
        - 'gs_depths': [M] GS的深度值
    """
    device = means3d.device
    
    # 使用no_grad避免创建计算图
    with torch.no_grad():
        # 处理batch维度(保持在GPU上)
        if means2d.ndim == 3:
            means2d = means2d.squeeze(0)  # [1, N, 2] -> [N, 2]
        if camtoworld.ndim == 3:
            camtoworld = camtoworld.squeeze(0)  # [1, 4, 4] -> [4, 4]
        if K.ndim == 3:
            K = K.squeeze(0)  # [1, 3, 3] -> [3, 3]
        if render_depth is not None and render_depth.ndim == 3:
            render_depth = render_depth.squeeze(0)  # [1, H, W] -> [H, W]
        
        # === 深度检查: 计算GS在camera coordinates中的深度(GPU) ===
        worldtocam = torch.linalg.inv(camtoworld)  # [4, 4]
        means3d_homo = torch.cat([means3d, torch.ones(len(means3d), 1, device=device)], dim=1)  # [N, 4]
        means_cam = (worldtocam @ means3d_homo.T).T  # [N, 4]
        gs_depths = means_cam[:, 2]  # [N] GS的深度值
        
        # 基础过滤: In front of camera + Nonzero projection + Inside image(GPU)
        depth_mask = gs_depths > 0.01  # 在In front of camera
        non_zero_mask = ~((means2d[:, 0] == 0) & (means2d[:, 1] == 0))
        in_range_mask = (
            (means2d[:, 0] >= 0) & (means2d[:, 0] < width) &
            (means2d[:, 1] >= 0) & (means2d[:, 1] < height)
        )
        
        basic_valid_mask = depth_mask & non_zero_mask & in_range_mask
        
        # 如果提供了render_depth, 进行深度一致性检查(GPU)
        if render_depth is not None:
            # 获取像素坐标(四舍五入)
            pixel_x = torch.clamp(torch.round(means2d[:, 0]).long(), 0, width - 1)
            pixel_y = torch.clamp(torch.round(means2d[:, 1]).long(), 0, height - 1)
            
            # 从render_depth提取对应像素的深度值
            pixel_depths = render_depth[pixel_y, pixel_x]  # [N]
            
            # 深度一致性检查: |gs_depth - pixel_depth| / pixel_depth < threshold
            depth_diff = torch.abs(gs_depths - pixel_depths) / (pixel_depths + 1e-6)
            depth_consistency_mask = depth_diff < depth_threshold
            
            valid_mask = basic_valid_mask & depth_consistency_mask
        else:
            valid_mask = basic_valid_mask
        
        # 获取有效的GS索引(GPU)
        valid_indices = torch.where(valid_mask)[0]
        
        if len(valid_indices) == 0:
            # 返回空结果
            if return_torch:
                return {
                    'gs_indices': torch.tensor([], dtype=torch.long, device=device),
                    'pixel_coords': torch.zeros((0, 2), dtype=torch.long, device=device),
                    'pixel_indices': torch.tensor([], dtype=torch.long, device=device),
                    'gs_depths': torch.tensor([], dtype=torch.float32, device=device),
                }
            else:
                return {
                    'gs_indices': np.array([], dtype=np.int32),
                    'pixel_coords': np.zeros((0, 2), dtype=np.int32),
                    'pixel_indices': np.array([], dtype=np.int32),
                    'gs_depths': np.array([], dtype=np.float32),
                }
        
        # 构建返回的mapping关系(GPU)
        valid_means2d = means2d[valid_indices]  # [M, 2]
        valid_gs_depths = gs_depths[valid_indices]  # [M]
        
        # 像素坐标(四舍五入到整数)
        pixel_x = torch.clamp(torch.round(valid_means2d[:, 0]).long(), 0, width - 1)
        pixel_y = torch.clamp(torch.round(valid_means2d[:, 1]).long(), 0, height - 1)
        pixel_coords = torch.stack([pixel_x, pixel_y], dim=1)  # [M, 2]
        
        # 像素索引(y * width + x)
        pixel_indices = pixel_y * width + pixel_x  # [M]
        
        if return_torch:
            return {
                'gs_indices': valid_indices,  # [M] torch.long
                'pixel_coords': pixel_coords,  # [M, 2] torch.long
                'pixel_indices': pixel_indices,  # [M] torch.long
                'gs_depths': valid_gs_depths,  # [M] torch.float32
            }
        else:
            # 转换为numpy(如果需要)
            return {
                'gs_indices': valid_indices.cpu().numpy().astype(np.int32),
                'pixel_coords': pixel_coords.cpu().numpy().astype(np.int32),
                'pixel_indices': pixel_indices.cpu().numpy().astype(np.int32),
                'gs_depths': valid_gs_depths.cpu().numpy().astype(np.float32),
            }


def map_clusters_to_pixels(
    label_matrix: torch.Tensor,  # [N, num_levels] 聚类标签矩阵(GPU)
    mapping: Dict[str, torch.Tensor],  # GS-pixel mapping(GPU)
    width: int,
    height: int,
    all_cluster_ids: List[int],  # 所有cluster IDs(排序后)
    cluster_to_scene_level: Dict[int, int],
    batch_clusters: int = 500,  # 每批处理的cluster数量, 避免OOM
) -> torch.Tensor:
    """
    将聚类结果映射到2D像素, 计算每个cluster的Statistics - GPU加速版本(无冗余计算)
    
    每个cluster只在其首次出现的level计算一次统计, 消除单分支复用ID带来的冗余计算。
    
    Args:
        label_matrix: [N_splats, num_levels] 聚类标签矩阵(GPU tensor)
        mapping: GS-pixel mapping字典(GPU tensors)
            - 'gs_indices': [M] Valid Gaussians的索引
            - 'pixel_indices': [M] 对应的像素索引
        width: 图像宽度
        height: 图像高度
        all_cluster_ids: 所有cluster IDs的列表(排序后, 用于索引)
        cluster_to_scene_level: 每个cluster首次出现的1-based scene level
        batch_clusters: 每批处理的cluster数量(避免OOM)
        
    Returns:
        torch.Tensor: [num_clusters, 2] Statistics
            [:, 0] = gs_ratios (有mapping的GS点比例)
            [:, 1] = mask_ratios (mask面积占比)
    """
    device = label_matrix.device
    total_pixels = width * height
    num_clusters = len(all_cluster_ids)
    
    # 初始化结果tensor(GPU)
    cluster_stats = torch.zeros((num_clusters, 2), dtype=torch.float32, device=device)
    
    # 获取有效的GS索引
    valid_gs_indices = mapping['gs_indices']  # [M]
    pixel_indices = mapping['pixel_indices']  # [M]
    
    if len(valid_gs_indices) == 0 or num_clusters == 0:
        return cluster_stats
    
    # 建立 cluster_id -> cluster_idx 的映射
    cluster_id_to_idx = {cid: idx for idx, cid in enumerate(all_cluster_ids)}
    
    # 使用no_grad避免创建计算图, 节省大量内存
    with torch.no_grad():
        # 按level分组clusters以提高效率(避免重复计算)
        level_to_cluster_indices = {}
        for cluster_id, scene_level in cluster_to_scene_level.items():
            if scene_level not in level_to_cluster_indices:
                level_to_cluster_indices[scene_level] = []
            cluster_idx = cluster_id_to_idx[cluster_id]
            level_to_cluster_indices[scene_level].append((cluster_idx, cluster_id))
        
        # 对每个level处理其对应的clusters
        for scene_level, cluster_info_list in level_to_cluster_indices.items():
            level_labels = labels_at_scene_level(label_matrix, scene_level)
            valid_gs_labels = level_labels[valid_gs_indices]  # [M]
            
            num_clusters_in_level = len(cluster_info_list)
            
            # 分批处理clusters以避免OOM
            num_batches = (num_clusters_in_level + batch_clusters - 1) // batch_clusters
            
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_clusters
                end_idx = min((batch_idx + 1) * batch_clusters, num_clusters_in_level)
                batch_info = cluster_info_list[start_idx:end_idx]
                
                # 提取cluster_ids和indices
                batch_cluster_indices = [info[0] for info in batch_info]
                batch_cluster_ids = [info[1] for info in batch_info]
                
                # 转换当前批次的cluster_ids为tensor
                cluster_ids_tensor = torch.tensor(batch_cluster_ids, dtype=torch.long, device=device)
                
                # 矩阵化计算: 对当前批次的cluster同时处理
                # 创建mask矩阵: [batch_size, N_splats]
                cluster_mask_global = level_labels.unsqueeze(0) == cluster_ids_tensor.unsqueeze(1)
                total_gs_per_cluster = cluster_mask_global.sum(dim=1).float()
                
                # 创建valid mask矩阵: [batch_size, M]
                cluster_mask_valid = valid_gs_labels.unsqueeze(0) == cluster_ids_tensor.unsqueeze(1)
                mapped_gs_per_cluster = cluster_mask_valid.sum(dim=1).float()
                
                # GS比例(避免除零)
                gs_ratios_batch = torch.where(
                    total_gs_per_cluster > 0,
                    mapped_gs_per_cluster / total_gs_per_cluster,
                    torch.zeros_like(mapped_gs_per_cluster)
                )
                
                # mask面积: 需要对每个cluster的像素去重
                mask_ratios_batch = torch.zeros(len(batch_cluster_ids), dtype=torch.float32, device=device)
                for local_idx in range(len(batch_cluster_ids)):
                    if mapped_gs_per_cluster[local_idx] > 0:
                        # 获取该cluster的像素
                        cluster_pixels = pixel_indices[cluster_mask_valid[local_idx]]
                        # 去重
                        unique_pixels = torch.unique(cluster_pixels)
                        mask_area = len(unique_pixels)
                        mask_ratios_batch[local_idx] = mask_area / total_pixels
                
                # 保存到结果tensor
                for local_idx, cluster_idx in enumerate(batch_cluster_indices):
                    cluster_stats[cluster_idx, 0] = gs_ratios_batch[local_idx]
                    cluster_stats[cluster_idx, 1] = mask_ratios_batch[local_idx]
    
    return cluster_stats
