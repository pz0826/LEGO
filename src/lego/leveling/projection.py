#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
点云投影工具
用于将全局点云投影到各个视图, 建立图像集像素与点云的映射关系
"""

import torch
import numpy as np
import open3d as o3d
from typing import List, Tuple, Dict, Optional
import time
from collections import defaultdict
from tqdm import tqdm
import math
import argparse

from lego.reconstruction.io import filter_reconstruction_points, load_raw_reconstruction


def extract_global_pointcloud(data: Dict, conf_threshold: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    从重建结果字典中提取全局点云数据
    
    Args:
        data: 包含重建结果的字典
        conf_threshold: 置信度阈值, 用于过滤低置信度点
        
    Returns:
        Tuple包含:
        - all_pts3d: 全局点云坐标 (N, 3)
        - poses: 相机位姿矩阵 world-to-cam (num_images, 4, 4) 
        - intrinsics: 相机内参 (num_images, 3, 3)
        - depths: 深度图列表 List[np.ndarray], 每个元素形状为(H, W)
        - frame_indices: 每个点对应的帧索引 (N,)
        - valid_masks: 每帧的有效点掩码列表 List[np.ndarray], 每个元素形状为(H, W)
    """
    print("Extracting the global point cloud...")
    
    # 获取基本数据
    poses = data['poses']       # (num_images, 4, 4) world-to-cam
    intrinsics = data['intrinsics']  # (num_images, 3, 3)
    depths = data.get('depths', [])  # List[np.ndarray], 每个元素形状为(H, W)
    pts3d_list = data['pts3d']  # List[np.ndarray], 每个元素形状为(H, W, 3)
    
    # 检查深度图是否有效(尺寸是否与pts3d匹配)
    # 注意: MASt3R默认输出的是8倍下采样的稀疏深度图, 需要重新计算全分辨率深度
    need_recalculate = False
    if len(depths) == 0:
        need_recalculate = True
        print("Depth maps are unavailable; deriving depth from the 3D points.")
    else:
        # 检查深度图尺寸是否与pts3d匹配
        first_pts3d = pts3d_list[0]
        first_depth = depths[0]
        expected_size = first_pts3d.shape[0] * first_pts3d.shape[1]  # H * W
        actual_size = first_depth.size  # 总元素数
        if actual_size != expected_size:
            need_recalculate = True
            # 计算下采样倍数
            subsample_ratio = expected_size / actual_size
            print(
                f"Detected sparse MASt3R depth maps (~{subsample_ratio:.1f}x downsampled); "
                "recomputing full-resolution depth from 3D points."
            )
    
    # 如果需要重新计算深度图
    if need_recalculate:
        depths = []
        for i, pts3d in enumerate(pts3d_list):
            # 将世界坐标系下的3D点转换到相机坐标系
            if len(pts3d.shape) == 3:  # (H, W, 3)
                H, W = pts3d.shape[:2]
                pts3d_flat = pts3d.reshape(-1, 3)
            else:
                pts3d_flat = pts3d
                
            # 转换到相机坐标系
            pose = poses[i]  # world-to-cam
            pts3d_homo = np.concatenate([pts3d_flat, np.ones((len(pts3d_flat), 1))], axis=1)
            pts3d_cam = (pose @ pts3d_homo.T).T[:, :3]
            
            # 提取深度值(Z坐标)
            assert len(pts3d.shape) == 3, (
                f"Expected 3D points with shape (H, W, 3); got {pts3d.shape}."
            )
            depth = pts3d_cam[:, 2].reshape(H, W)
                
            depths.append(depth)
    
    # 使用filter_data进行过滤, 只传入必要的数据
    filter_input = {
        'pts3d': data['pts3d'],
        'confs': data['confs']
    }
    
    filtered_data = filter_reconstruction_points(filter_input, conf_threshold)
    
    # 获取过滤后的数据和掩码
    pts3d_filtered = filtered_data['pts3d']  # List[np.ndarray], 每个元素形状为(N_filtered, 3)
    valid_masks = filtered_data['mask']      # List[np.ndarray], 每个元素形状为(H, W)
    confs_filtered = filtered_data['confs']  # List[np.ndarray], 每个元素形状为(N_filtered,)
    
    # 合并所有帧的点云
    all_pts = []
    frame_indices = []
    all_confs = []

    for i, (pts_flat, confs) in enumerate(zip(pts3d_filtered, confs_filtered)):
        if len(pts_flat) > 0:
            all_pts.append(pts_flat)
            frame_indices.append(np.full(len(pts_flat), i, dtype=np.int32))
            all_confs.append(confs)
    
    if len(all_pts) > 0:
        all_pts3d = np.concatenate(all_pts, axis=0)
        frame_indices = np.concatenate(frame_indices, axis=0)
        all_confs = np.concatenate(all_confs, axis=0)
    else:
        all_pts3d = np.empty((0, 3))
        frame_indices = np.empty((0,), dtype=np.int32)
        all_confs = np.empty((0,), dtype=np.float32)

    print("Point-cloud extraction complete.")
    print(f"- Global points: {all_pts3d.shape}")
    print(f"- Depth maps: {len(depths)} x {depths[0].shape}")
    print(f"- Frame indices: {frame_indices.shape}")
    print(f"- Validity masks: {len(valid_masks)}")
    print(f"- Confidence values: {all_confs.shape}")

    return all_pts3d, poses, intrinsics, depths, frame_indices, valid_masks, all_confs


def project_points_to_frame(pts3d: np.ndarray, pose: np.ndarray, intrinsic: np.ndarray, 
                          depth_map: np.ndarray, depth_tolerance: float = 0.05, 
                          depth_accuracy_threshold: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    将3D点投影到指定帧, 过滤掉画幅外和被遮挡的点, 以及深度图不准确的像素
    
    Args:
        pts3d: 3D点坐标 (N, 3), 世界坐标系
        pose: 相机位姿矩阵 world-to-cam (4, 4)
        intrinsic: 相机内参 (3, 3)  
        depth_map: 深度图 (H, W)
        depth_tolerance: 深度容差, 超过此比例认为被遮挡
        depth_accuracy_threshold: 深度准确性阈值, 当投影点深度远小于深度图值时认为深度图不准确
        
    Returns:
        Tuple包含:
        - valid_indices: 有效点的索引 (M,)
        - pixel_coords: 对应的像素坐标 (M, 2), 格式为(u->W, v->H)
        - unreliable_pixels: 不可靠的像素坐标集合 Set[Tuple[int, int]]
    """
    if len(pts3d) == 0:
        return np.array([], dtype=np.int32), np.array([]).reshape(0, 2), set()
    
    H, W = depth_map.shape
    
    # 转换到相机坐标系
    pts3d_homo = np.concatenate([pts3d, np.ones((len(pts3d), 1))], axis=1)
    pts3d_cam = (pose @ pts3d_homo.T).T[:, :3]
    
    # 过滤掉相机后方的点
    front_mask = pts3d_cam[:, 2] > 0
    
    if not front_mask.any():
        return np.array([], dtype=np.int32), np.array([]).reshape(0, 2), set()
    
    # 投影到图像平面
    pts2d_homo = (intrinsic @ pts3d_cam.T).T
    pts2d = pts2d_homo[:, :2] / pts2d_homo[:, 2:3] # (N, 2)
    
    # 过滤画幅内的点
    x_coords = pts2d[:, 0]
    y_coords = pts2d[:, 1]
    
    in_bounds_mask = (
        (x_coords >= 0) & (x_coords < W) &
        (y_coords >= 0) & (y_coords < H) &
        front_mask
    )
    
    if not in_bounds_mask.any():
        return np.array([], dtype=np.int32), np.array([]).reshape(0, 2), set()
    
    # 获取画幅内的点
    valid_indices = np.where(in_bounds_mask)[0]
    valid_pts2d = pts2d[valid_indices]
    valid_depths = pts3d_cam[valid_indices, 2]
    
    # 获取像素坐标(整数)
    pixel_x = np.round(valid_pts2d[:, 0]).astype(np.int32)
    pixel_y = np.round(valid_pts2d[:, 1]).astype(np.int32)
    
    # 确保像素坐标在有效范围内
    pixel_x = np.clip(pixel_x, 0, W-1)
    pixel_y = np.clip(pixel_y, 0, H-1)
    
    # 获取深度图对应位置的深度值
    depth_at_pixels = depth_map[pixel_y, pixel_x]
    
    # 深度图正确性检测: 当投影点深度远小于深度图值时, 认为深度图不准确
    # 具体而言: 投影点深度 < 深度图值 * (1 - depth_accuracy_threshold)
    depth_reliability_mask = valid_depths >= depth_at_pixels * (1 - depth_accuracy_threshold)
    
    # 记录不可靠的像素坐标
    unreliable_pixels = set()
    unreliable_indices = np.where(~depth_reliability_mask)[0]
    for idx in unreliable_indices:
        px, py = pixel_x[idx], pixel_y[idx]
        unreliable_pixels.add((int(px), int(py)))
    
    # 深度遮挡检测: 如果投影点的深度与深度图相差超过容差, 认为被遮挡
    depth_diff = np.abs(valid_depths - depth_at_pixels) / (depth_at_pixels + 1e-8)
    not_occluded_mask = depth_diff <= depth_tolerance
    
    # 综合过滤: 必须同时通过深度准确性检测和遮挡检测
    final_mask = depth_reliability_mask & not_occluded_mask
    
    # 最终有效的点
    final_valid_indices = valid_indices[final_mask]
    final_pixel_coords = np.stack([pixel_x[final_mask], pixel_y[final_mask]], axis=1)
    
    return final_valid_indices, final_pixel_coords, unreliable_pixels


def build_pixel_to_points_mapping(pts3d: np.ndarray, poses: np.ndarray, intrinsics: np.ndarray, 
                                 depths: List[np.ndarray], depth_tolerance: float = 0.05,
                                 depth_accuracy_threshold: float = 0.2) -> Dict:
    """
    为每一帧建立像素到点云全局索引的映射关系
    
    Args:
        pts3d: 全局点云坐标 (N, 3)
        poses: 相机位姿矩阵 world-to-cam (num_images, 4, 4)
        intrinsics: 相机内参 (num_images, 3, 3)
        depths: 深度图列表 List[np.ndarray], 每个元素形状为(H, W)
        depth_tolerance: 深度容差
        depth_accuracy_threshold: 深度准确性阈值, 当投影点深度远小于深度图值时认为深度图不准确
        
    Returns:

        mapping_dict = {
            frame_id: {
                'mapping': Dict[Tuple[int, int], List[int]]  # (x, y) -> [point_indices]
                'shape': Tuple[int, int]  # (H, W)
                'num_points': int  # 该帧可见点数
                'unreliable_pixels': Set[Tuple[int, int]]  # 不可靠的像素坐标
                'depth_quality': Dict  # 深度图质量统计
            }
        }
    """
    print("Building pixel-to-point mappings...")
    start_time = time.time()
    
    num_frames = len(poses)
    mapping_dict = {}

    total_valid_pixels_with_points = 0
    total_pixels = 0
    for frame_id in tqdm(range(num_frames), desc="Projecting frames"):
        
        pose = poses[frame_id]
        intrinsic = intrinsics[frame_id]
        depth_map = depths[frame_id]
        H, W = depth_map.shape
        
        # 获取有效点索引、像素坐标和不可靠像素
        valid_point_indices, pixel_coords, unreliable_pixels = project_points_to_frame(
            pts3d, pose, intrinsic, depth_map, depth_tolerance, depth_accuracy_threshold
        )
        num_points = 0
        # 构建像素到点云索引的映射
        pixel_mapping = defaultdict(list)
        
        for i, (px, py) in enumerate(pixel_coords):
            point_idx = valid_point_indices[i]
            pixel_key = (int(px), int(py))
            
            # 确保该像素不在不可靠像素集合中
            if pixel_key not in unreliable_pixels:
                pixel_mapping[pixel_key].append(int(point_idx))
                num_points += 1
        # 转换为普通字典以便序列化
        pixel_mapping = {k: v for k, v in pixel_mapping.items()}
        
        # 计算深度图质量统计
        num_valid_pixels_with_points = len(pixel_mapping) # 有投影点的像素中, 可靠像素数
        num_unreliable_pixels = len(unreliable_pixels) # 有投影点的像素中, 不可靠像素数
        num_pixels_without_points = H*W - num_valid_pixels_with_points - num_unreliable_pixels # 没有投影点的像素数
        reliability_ratio = num_valid_pixels_with_points / (H*W) # 可靠像素的比例
        
        depth_quality = {
            'reliable_pixels': num_valid_pixels_with_points,
            'unreliable_pixels': num_unreliable_pixels,
            'pixels_without_points': num_pixels_without_points,
            'reliability_ratio': reliability_ratio
        }
        
        mapping_dict[frame_id] = {
            'mapping': pixel_mapping,
            'shape': (H, W),
            'num_points': num_points,
            'depth_quality': depth_quality
        }
        
        # 累积统计
        total_pixels += H * W
        total_valid_pixels_with_points += num_valid_pixels_with_points
    
    total_time = time.time() - start_time
    overall_reliability = total_valid_pixels_with_points / total_pixels
    
    print(f"Pixel mapping complete in {total_time:.2f}s.")
    print("Depth reliability:")
    print(f"  - Reliable pixels: {total_valid_pixels_with_points}")
    print(f"  - Overall ratio: {overall_reliability:.3f}")
    
    return mapping_dict


def downsample_global_pointcloud(
    all_pts3d: np.ndarray,
    frame_indices: np.ndarray,
    valid_masks: List[np.ndarray],
    voxel_size: float = 0.02,
    min_points_per_voxel: int = 1,
    max_points_per_voxel: Optional[int] = None,
    adaptive_sampling: bool = True,
    sampling_ratio_scale: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    对全局点云进行八叉树抽稀, 同时更新对应的帧索引和掩码
    
    Args:
        all_pts3d: 全局点云坐标 (N, 3)
        frame_indices: 每个点对应的帧索引 (N,)
        valid_masks: 每帧的有效点掩码列表 List[np.ndarray], 每个元素形状为(H, W)
        voxel_size: 八叉树体素大小, 控制抽稀的空间分辨率
        min_points_per_voxel: 每个体素的最小点数, 低于此值的体素保留所有点
        max_points_per_voxel: 每个体素的最大点数, 高于此值的体素进行抽稀
        adaptive_sampling: 是否使用自适应抽稀(密度越高抽稀比例越大)
        sampling_ratio_scale: 抽稀比例的缩放因子, 值越大保留的点越少
        
    Returns:
        Tuple包含:
        - 抽稀后的全局点云坐标 (M, 3)
        - 抽稀后的帧索引 (M,)
        - 更新后的掩码列表 List[np.ndarray]
    """
    print("Voxel-downsampling the global point cloud...")
    
    if len(all_pts3d) == 0:
        return all_pts3d, frame_indices, valid_masks
    
    # 统计原始点数
    total_points_before = len(all_pts3d)
    
    # 创建Open3D点云对象用于密度计算
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_pts3d)
    
    # 计算每个点的密度
    if adaptive_sampling:
        print("Computing point density...")
        kd_tree = o3d.geometry.KDTreeFlann(pcd)
        densities = np.zeros(len(all_pts3d))
        
        # 对每个点计算局部密度
        max_density = 0
        for j in tqdm(range(len(all_pts3d)), desc="Computing density"):
            # 找到最近的30个点(包括自己)
            k = min(30, len(all_pts3d))
            _, idx, dist = kd_tree.search_knn_vector_3d(pcd.points[j], k)
            
            if len(dist) > 1:  # 排除自身
                avg_dist = np.mean(np.sqrt(dist[1:]))  # 平均距离
                density = 1 / (avg_dist + 1e-10)  # 密度=1/距离
                densities[j] = density
                max_density = max(max_density, density)
        
        # 归一化密度值
        if max_density > 0:
            densities = densities / max_density
        mean_density = np.mean(densities)
        print(f"mean_density: {mean_density}")
    
    # 构建voxel到points的映射
    voxel_point_map = {}
    for j, point in enumerate(all_pts3d):
        voxel_idx = tuple(np.floor(point / voxel_size).astype(int))
        if voxel_idx not in voxel_point_map:
            voxel_point_map[voxel_idx] = []
        voxel_point_map[voxel_idx].append(j)
    
    # 处理每个体素, 进行自适应抽稀
    print("Applying adaptive sampling within each voxel...")
    selected_indices = []
    
    # 遍历每个体素
    for voxel_idx, point_indices_in_voxel in tqdm(voxel_point_map.items(), desc="Sampling voxels"):
        n_points = len(point_indices_in_voxel)
        
        # 如果点数小于最小阈值, 保留所有点
        if n_points <= min_points_per_voxel:
            selected_indices.extend(point_indices_in_voxel)
            continue
        
        # 确定要保留的点数
        if adaptive_sampling:
            # 计算体素内点的平均密度
            voxel_density = np.mean(densities[point_indices_in_voxel])
            
            # 自适应采样率: 密度越高, 保留比例越小
            keep_ratio = 1.0 / (voxel_density * sampling_ratio_scale + 1.0)
            keep_points = max(min_points_per_voxel, round(n_points * keep_ratio))
            
            # 如果设置了最大点数限制, 则取较小值
            if max_points_per_voxel is not None:
                keep_points = min(keep_points, max_points_per_voxel)
        else:
            # 非自适应模式: 如果设置了最大点数, 则限制每个体素的点数
            if max_points_per_voxel is not None:
                keep_points = min(n_points, max_points_per_voxel)
            else:
                keep_points = n_points
        
        # 抽稀 - 使用随机抽样
        if keep_points < n_points:
            # 随机选择keep_points个点
            selected_indices.extend(np.random.choice(point_indices_in_voxel, size=keep_points, replace=False))
        else:
            # 保留所有点
            selected_indices.extend(point_indices_in_voxel)
    
    # 提取选中的点
    selected_indices = np.array(selected_indices)
    # 关键修复: 确保selected_indices是排序的, 这样才能保证颜色恢复的正确性
    selected_indices = np.sort(selected_indices)
    
    downsampled_pts3d = all_pts3d[selected_indices]
    downsampled_frame_indices = frame_indices[selected_indices]
    
    # 处理掩码更新 - 关键部分: 参考downsample_pointcloud_octree中的mask处理逻辑
    # 首先创建一个全局mask, 标记所有原始有效点
    all_masks_flat = []
    all_masks_shape = []
    
    for mask in valid_masks:
        all_masks_flat.append(mask.flatten())
        all_masks_shape.append(mask.shape)
    
    all_masks = np.concatenate(all_masks_flat)  # 合并所有帧的mask
    
    # 将mask中的1重新按照本次filter结果更新
    save_pts = np.where(all_masks == 1)[0]
    all_masks[save_pts] = 0
    all_masks[save_pts[selected_indices]] = 1
    
    # 将更新后的mask分配回各帧
    updated_masks = []
    start_idx = 0
    orig_pts_nums = [math.prod(shape) for shape in all_masks_shape]
    
    for frame_idx in range(len(valid_masks)):
        frame_mask = all_masks[start_idx:start_idx+orig_pts_nums[frame_idx]].reshape(all_masks_shape[frame_idx])
        updated_masks.append(frame_mask)
        start_idx += orig_pts_nums[frame_idx]
    
    # 总抽稀后点数
    total_points_after = len(selected_indices)
    
    # 打印抽稀结果
    reserve_ratio = (total_points_after / total_points_before) * 100
    print(
        f"Point-cloud downsampling complete: {total_points_before} -> {total_points_after} "
        f"points ({reserve_ratio:.2f}% retained)."
    )
    
    return downsampled_pts3d, downsampled_frame_indices, updated_masks


def run_projection(raw_pth_path: str, depth_tolerance: float = 0.02,
                   depth_accuracy_threshold: float = 0.2,
                   voxel_size: float = 0.05, sampling_ratio_scale: float = 50.0):
    """
    Project a raw reconstruction and save its pixel-to-point mappings.
    
    Args:
        raw_pth_path: 原始重建结果路径
        depth_tolerance: 深度容差 (default: 0.02, 即2%)
        depth_accuracy_threshold: 深度准确性阈值 (default: 0.2, 即20%)
        voxel_size: 体素大小 (default: 0.05)
        sampling_ratio_scale: 抽稀比例缩放因子 (default: 50.0)
    """
    # 抽稀参数
    downsample_pts = True  # 是否对全局点云进行抽稀
    adaptive_sampling = True  # 自适应抽稀
    min_points_per_voxel = 1  # 每个体素最小点数
    
    # 读取原始重建结果
    print("\nLoading the raw reconstruction...")
    raw_data = load_raw_reconstruction(raw_pth_path)
    
    # 提取全局点云数据
    print("\nExtracting the global point cloud...")
    global_pts3d, poses, intrinsics, depths, frame_indices, valid_masks, _ = extract_global_pointcloud(raw_data, conf_threshold=1.5)
    
    # 对全局点云进行抽稀(如果启用)
    if downsample_pts:
        print("\nDownsampling the global point cloud...")
        global_pts3d, frame_indices, valid_masks = downsample_global_pointcloud(
            global_pts3d, 
            frame_indices, 
            valid_masks,
            voxel_size=voxel_size,
            min_points_per_voxel=min_points_per_voxel,
            adaptive_sampling=adaptive_sampling,
            sampling_ratio_scale=sampling_ratio_scale
        )
        
    # 构建像素到点云的映射关系
    print("\nBuilding pixel-to-point mappings...")
    pixel_mapping = build_pixel_to_points_mapping(
        global_pts3d, poses, intrinsics, depths, depth_tolerance, depth_accuracy_threshold
    )
    
    # 保存映射数据
    print("\nSaving mapped reconstruction...")
    enhanced_data = raw_data.copy()
    enhanced_data.update({
        'global_pts3d': global_pts3d,
        'frame_indices': frame_indices,
        'depths': depths,
        'pixel_mapping': pixel_mapping,
        'mask': valid_masks
    })
    
    # 保存到原文件
    enhanced_save_path = raw_pth_path.replace('.pth', '_mapped.pth')
    if downsample_pts:
        enhanced_save_path = enhanced_save_path.replace('.pth', '_ds.pth')
    torch.save(enhanced_data, enhanced_save_path)
    print(f"Saved mapped reconstruction to {enhanced_save_path}")
    
    # 打印统计信息
    print("\nMapping summary:")
    for frame_id, frame_data in pixel_mapping.items():
        num_points = frame_data['num_points']
        quality = frame_data['depth_quality']
        num_valid_pixels = quality['reliable_pixels']
        print(
            f"  Frame {frame_id}: {num_points} valid 3D points, "
            f"{num_valid_pixels} reliable pixels, "
            f"{quality['pixels_without_points']} pixels without projections, "
            f"{quality['unreliable_pixels']} unreliable pixels, "
            f"reliability={quality['reliability_ratio']:.3f}"
        )
    

def parse_args():
    parser = argparse.ArgumentParser(description="Project reconstructed points into each image.")
    
    parser.add_argument('--raw_pth_path', type=str, required=True,
                        help="Path to the raw reconstruction file.")
    parser.add_argument('--depth_tolerance', type=float, default=0.02,
                        help="Relative depth tolerance.")
    parser.add_argument('--depth_accuracy_threshold', type=float, default=0.2,
                        help="Depth reliability threshold.")
    parser.add_argument('--voxel_size', type=float, default=0.05,
                        help="Voxel size used for point-cloud downsampling.")
    parser.add_argument('--sampling_ratio_scale', type=float, default=50.0,
                        help="Scale factor for adaptive point sampling.")
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    
    run_projection(
        raw_pth_path=args.raw_pth_path,
        depth_tolerance=args.depth_tolerance,
        depth_accuracy_threshold=args.depth_accuracy_threshold,
        voxel_size=args.voxel_size,
        sampling_ratio_scale=args.sampling_ratio_scale
    )
