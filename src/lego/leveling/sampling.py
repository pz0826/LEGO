#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于mask_point_mapping进行全局点采样的工具
"""

import numpy as np
import random
import argparse
from typing import Dict, List, Tuple, Set, Union
from tqdm import tqdm
from scipy.signal import find_peaks
from collections import defaultdict

# 导入必要的函数
from .mask_points import (
    get_single_mask_from_csr,
    load_mask_point_mapping,
    save_mask_point_mapping,
)
from .export_levels import load_all_masks


def sample_points_from_masks(
    all_frames_mask_mapping: List[Dict[int, Tuple[np.ndarray, np.ndarray, float]]],
    samples_per_mask: int = 3
) -> np.ndarray:
    """
    从每frame 的每个mask对应的点中随机采样指定数量的点
    
    Args:
        all_frames_mask_mapping: 所有frame 的mask映射列表
        samples_per_mask: 每个mask采样的点数, 默认3个
        
    Returns:
        np.ndarray: 去重后的Sampled points索引数组
    """
    print(f"Sampling {samples_per_mask} points per mask...")
    
    sampled_indices = set()
    total_masks = 0
    
    for frame_id, frame_mapping in enumerate(tqdm(all_frames_mask_mapping, desc="Sampled points")):
        for mask_id, (point_indices, center, radius) in frame_mapping.items():
            total_masks += 1
            
            # 如果该mask的点数少于采样数, 则全部采样
            if len(point_indices) <= samples_per_mask:
                sampled_indices.update(point_indices)
            else:
                # 随机采样指定数量的点
                sampled_points = np.random.choice(
                    point_indices, 
                    size=samples_per_mask, 
                    replace=False
                )
                sampled_indices.update(sampled_points)
    
    # 转换为排序的numpy数组
    sampled_indices_array = np.array(sorted(list(sampled_indices)))
    
    print(f"- Mask count: {total_masks}")
    print(f"- Samples before deduplication: {total_masks * samples_per_mask}")
    print(f"- Unique sampled points: {len(sampled_indices_array)}")
    
    return sampled_indices_array


def find_masks_for_sampled_points(
    sampled_indices: np.ndarray,
    all_frames_mask_mapping: List[Dict[int, Tuple[np.ndarray, np.ndarray, float]]]
) -> Dict[int, List[Tuple[int, int, np.ndarray, float]]]:
    """
    检测每sampled points in masks列表
    
    Args:
        sampled_indices: Sampled points索引数组
        all_frames_mask_mapping: 所有frame 的mask映射列表
        
    Returns:
        Dict[int, List[Tuple[int, int, np.ndarray, float]]]: {point_idx: [(frame_id, mask_id, center, radius), ...]}
    """
    print(f"Finding masks for {len(sampled_indices)} sampled points...")
    
    sampled_points_set = set(sampled_indices)
    point_to_masks = {}
    
    # 初始化每个Sampled points的mask列表
    for pt_idx in sampled_indices:
        point_to_masks[pt_idx] = []
    
    # 遍历所有frame 的mask映射
    for frame_id, frame_mapping in enumerate(tqdm(all_frames_mask_mapping, desc="Matching masks")):
        for mask_id, (point_indices, center, radius) in frame_mapping.items():
            # 检查该mask中是否包含Sampled points
            mask_points_set = set(point_indices)
            intersection = mask_points_set.intersection(sampled_points_set)
            
            # 为相交的点添加mask information
            for pt_idx in intersection:
                point_to_masks[pt_idx].append((frame_id, mask_id, center, radius))
    
    # 统计 information
    total_mask_associations = sum(len(masks) for masks in point_to_masks.values())
    points_with_masks = sum(1 for masks in point_to_masks.values() if len(masks) > 0)
    
    print(f"- Sampled points covered by masks: {points_with_masks}/{len(sampled_indices)}")
    print(f"- Point-mask associations: {total_mask_associations}")
    if points_with_masks > 0:
        print(f"- Mean masks per covered point: {total_mask_associations/points_with_masks:.2f}")
    
    return point_to_masks


def compute_multi_scale_histogram(radii: List[float], bin_sizes: List[float] = None) -> np.ndarray:
    """
    计算multi-scale直方图统计量
    
    Args:
        radii: radius值列表
        bin_sizes: bin尺寸列表, 默认为[0.1, 0.2, 0.3]
        
    Returns:
        np.ndarray: multi-scale直方图数据, 形状Generating histograms for (len(bin_sizes), max_bins), 分别对应不同bin_size的统计结果
    """
    if bin_sizes is None:
        bin_sizes = [0.1, 0.2, 0.3]
    max_radius = max(radii)
    
    # 计算每个bin size对应的Maximumbin数量
    max_bins_per_scale = []
    histograms = []
    
    for bin_size in bin_sizes:
        bins = np.arange(0, max_radius + bin_size, bin_size)
        counts, _ = np.histogram(radii, bins=bins)
        histograms.append(counts)
        max_bins_per_scale.append(len(counts))
    
    # 统一到Maximum长度, 用0填充
    max_bins = max(max_bins_per_scale)
    padded_histograms = []
    
    for hist in histograms:
        if len(hist) < max_bins:
            padded_hist = np.pad(hist, (0, max_bins - len(hist)), mode='constant', constant_values=0)
        else:
            padded_hist = hist
        padded_histograms.append(padded_hist)
    
    # 堆叠成 (3, max_bins) 的数组
    multi_scale_data = np.stack(padded_histograms, axis=0)
    return multi_scale_data


def analyze_radius_peaks_for_sampled_points(
    point_to_masks: Dict[int, List[Tuple[int, int, np.ndarray, float]]],
    bin_width: Union[float, List[float]] = 0.1,
    export_histogram: bool = False,
    multi_bin: bool = False
) -> Dict[int, np.ndarray]:
    """
    分析每个Sampled points对应的所有mask radius分布并检测峰值
    
    Args:
        point_to_masks: 点到mask的映射字典, 包含 (frame_id, mask_id, center, radius)
        bin_width: radius统计的bin宽度, 可以是单个float或List[float]。
                  - 如果是float: single-scalemode, 默认0.1
                  - 如果是List[float]: multi-scalemode, example[0.1, 0.2, 0.3]
        export_histogram: 导出原始直方图统计量而非峰值, 默认False
        multi_bin: 是否启用multi-scale峰值搜索(仅在export_histogram=True时有效), 默认False
                  当bin_width为List[float]时, 此参数自动设为True
        
    Returns:
        Dict[int, np.ndarray]: 
        - 如果export_histogram=False: {point_idx: peak_radii_array}, 每个点的radius峰值数组
        - 如果export_histogram=True且multi_bin=False: {point_idx: count_radii_array}, 每个点的radius直方图统计量
        - 如果export_histogram=True且multi_bin=True: {point_idx: multi_scale_histograms}, 每个点的multi-scale直方图统计量
    """
    # 处理bin_width参数
    if isinstance(bin_width, list):
        # 如果bin_width是列表, 自动启用multi-scalemode
        bin_sizes = bin_width
        multi_bin = True
        single_bin_width = bin_sizes[0]  # 用于single-scale处理时的默认值
    else:
        # 如果bin_width是单个值
        single_bin_width = bin_width
        bin_sizes = [bin_width]
    
    if export_histogram and multi_bin:
        print(f"Analyzing multi-scale mask radii (bin_sizes: {bin_sizes})...")
    elif export_histogram:
        print(f"Analyzing mask radii (bin_width: {single_bin_width})...")
    else:
        print(f"Detecting mask-radius peaks (bin_width: {single_bin_width})...")
    
    point_radius_data = {}
    
    for pt_idx, masks in tqdm(point_to_masks.items(), desc="Analyzing radii"):
        if len(masks) == 0:
            point_radius_data[pt_idx] = np.array([])
            continue
        
        # 提取该点对应的所有mask的radius
        radii = [radius for _, _, _, radius in masks]
        mask_num = len(radii)
        
        if mask_num < 3:  # 如果mask数量太少, 无法有效分析
            point_radius_data[pt_idx] = np.array([])
            continue
        
        if export_histogram and multi_bin:
            # multi-scale直方图统计
            point_radius_data[pt_idx] = compute_multi_scale_histogram(radii, bin_sizes)
        elif export_histogram:
            # single-scale直方图统计
            max_radius = max(radii)
            bins = np.arange(0, max_radius + single_bin_width, single_bin_width)
            counts, _ = np.histogram(radii, bins=bins)
            point_radius_data[pt_idx] = counts
        else:
            # 进行峰值检测
            max_radius = max(radii)
            bins = np.arange(0, max_radius + single_bin_width, single_bin_width)
            counts, _ = np.histogram(radii, bins=bins)
            
            # 设置峰值检测参数(参考interactive_mask_distr_vis.py)
            min_peak_height = 5 if mask_num > 100 else max(2, round(mask_num/20))
            min_peak_distance = 2
            min_peak_prominence = 5 if mask_num > 100 else max(2, round(mask_num/20))
            
            # 边界填充处理: 在counts两端填充0值, 让边界峰值能被正常检测
            padding_size = 3
            padded_counts = np.pad(counts, (padding_size, padding_size), mode='constant', constant_values=0)
            
            # 使用scipy.signal.find_peaks检测峰值
            peaks_padded, properties = find_peaks(
                padded_counts, 
                height=min_peak_height,
                distance=min_peak_distance, 
                prominence=min_peak_prominence
            )
            
            # 将填充后的峰值索引转换回原始索引
            peaks = peaks_padded - padding_size
            
            # 将峰值索引转换为对应的radius值
            if len(peaks) > 0:
                # 计算每个峰值对应的radius(bincenter位置)
                peak_radii = bins[peaks] + single_bin_width / 2
                peak_radii = peak_radii[::-1] # 从大到小排序,便于对齐
                point_radius_data[pt_idx] = peak_radii
            else:
                point_radius_data[pt_idx] = np.array([])
    
    # 统计 information
    total_points = len(point_to_masks)
    
    if export_histogram:
        points_with_data = sum(1 for data in point_radius_data.values() if len(data) > 0)
        print(f"- Sampled points: {total_points}")
        print(f"- Points with histogram data: {points_with_data}/{total_points}")
    else:
        points_with_peaks = sum(1 for peaks in point_radius_data.values() if len(peaks) > 0)
        total_peaks = sum(len(peaks) for peaks in point_radius_data.values())
        print(f"- Sampled points: {total_points}")
        print(f"- Points with radius peaks: {points_with_peaks}/{total_points}")
        print(f"- Radius peaks: {total_peaks}")
        if points_with_peaks > 0:
            print(f"- Mean peaks per point: {total_peaks/points_with_peaks:.2f}")
    
    return point_radius_data


def analyze_mask_levels_and_proximity(
    all_frames_mask_mapping: List[Dict[int, Tuple[np.ndarray, np.ndarray, float]]],
    sampled_indices: np.ndarray,
    point_radius_peaks: Dict[int, np.ndarray],
    use_histogram_accumulation: bool = False,
    bin_width: Union[float, List[float]] = 0.1
) -> List[Dict[int, Tuple[np.ndarray, np.ndarray, float, int, float]]]:
    """
    Assigning mask levels from radius peaks
    
    Args:
        all_frames_mask_mapping: 所有frame 的mask映射列表
        sampled_indices: Sampled points索引数组
        point_radius_peaks: 点到radius峰值的映射字典 或 点到radius直方图统计量的映射字典
        use_histogram_accumulation: 是否使用直方图累加mode, 默认False
        bin_width: bin宽度, 用于直方图累加mode。可以是单个float或List[float]
        
    Returns:
        Per-frame mask mappings containing
        ``(point_indices, center, radius, level, proximity_index)``.
    """
    # 处理bin_width参数
    if isinstance(bin_width, list):
        bin_sizes = bin_width
        single_bin_width = bin_sizes[0]
    else:
        single_bin_width = bin_width
        bin_sizes = [bin_width]
    
    if use_histogram_accumulation:
        print(f"Assigning mask levels with histogram accumulation, bin_width: {bin_width})...")
    else:
        print("Assigning mask levels from radius peaks...")
        
    # 检测是否为multi-scale数据
    is_multi_scale = False
    for pt_idx in point_radius_peaks.keys():
        if len(point_radius_peaks[pt_idx].shape) == 2:
            is_multi_scale = True
            break
    
    sampled_points_set = set(sampled_indices)
    enhanced_mask_mapping = []
    
    # 统计 information
    total_masks = 0
    masks_with_sampled_points = 0
    level_distribution = defaultdict(int)
    
    for frame_id, frame_mapping in enumerate(tqdm(all_frames_mask_mapping, desc="Assigning levels")):
        enhanced_frame_mapping = {} # 该frame 的mask映射
        
        for mask_id, (point_indices, center, radius) in frame_mapping.items():
            total_masks += 1
            
            # 获取该sampled mask points
            mask_points_set = set(point_indices)
            sampled_mask_points = mask_points_set.intersection(sampled_points_set)
            
            if len(sampled_mask_points) == 0:
                # 如果该mask没有Sampled points, 使用默认值
                level = 0
                proximity_index = 0.0
                enhanced_frame_mapping[mask_id] = (point_indices, center, radius, level, proximity_index)
                continue
            
            masks_with_sampled_points += 1
            
            if use_histogram_accumulation:
                if is_multi_scale:
                    # 使用multi-scale直方图累加mode
                    level_means = process_mask_multi_scale_histogram_accumulation(
                        sampled_mask_points, point_radius_peaks, bin_sizes
                    )
                else:
                    # 使用single-scale直方图累加mode
                    level_means = process_mask_histogram_accumulation(
                        sampled_mask_points, point_radius_peaks, single_bin_width
                    )
            else:
                # 使用原有的峰值mode
                level_means = process_mask_peak_arrays(
                    sampled_mask_points, point_radius_peaks
                )
            
            if len(level_means) == 0:
                level = 0
                proximity_index = 0.0
                enhanced_frame_mapping[mask_id] = (point_indices, center, radius, level, proximity_index)
                continue
            
            # 根据该mask的radius找到最近的峰值level
            distances = [abs(radius - mean_radius) for mean_radius in level_means]
            sorted_indices = np.argsort(distances)
            level = sorted_indices[0] + 1  # level从1开始
            
            # 计算峰值接近指数
            if len(level_means) >= 2:
                # 找到第二近的峰值
                s1 = distances[sorted_indices[0]] # 最近峰值距离
                s2 = distances[sorted_indices[1]] # 次近峰值距离
                proximity_index = 1 - s1 / (s2 + 1e-10)
            else:
                # 只有一个峰值level, 完全匹配
                proximity_index = 1.0
            
            # 统计level分布
            level_distribution[level] += 1
            
            enhanced_frame_mapping[mask_id] = (point_indices, center, radius, level, proximity_index)
        
        enhanced_mask_mapping.append(enhanced_frame_mapping)
    
    # 打印统计 information
    print(f"- Mask count: {total_masks}")
    print(f"- Masks containing sampled points: {masks_with_sampled_points}")
    print("- Level distribution:")
    for level in sorted(level_distribution.keys()):
        count = level_distribution[level]
        percentage = count / total_masks * 100
        print(f"  Level {level}: {count} masks ({percentage:.1f}%)")
    
    # 计算Meanproximity_index
    all_proximity_indices = []
    for frame_mapping in enhanced_mask_mapping:
        for _, _, _, _, proximity_index in frame_mapping.values():
            if proximity_index > 0:  # 排除默认值
                all_proximity_indices.append(proximity_index)
    
    if len(all_proximity_indices) > 0:
        mean_proximity = np.mean(all_proximity_indices)
        print(f"- Mean peak-proximity score: {mean_proximity:.3f}")
    
    return enhanced_mask_mapping


def process_mask_multi_scale_histogram_accumulation(
    sampled_mask_points: Set[int],
    point_radius_histograms: Dict[int, np.ndarray],
    bin_sizes: List[float] = None
) -> List[float]:
    """
    处理单个mask内部multi-scale直方图累加并检测峰值
    
    Args:
        sampled_mask_points: sampled mask points集合
        point_radius_histograms: 点到multi-scaleradius直方图统计量的映射字典
        bin_sizes: bin尺寸列表, 默认为[0.1, 0.2, 0.3]
        
    Returns:
        List[float]: 每个level的Mean峰值位置
    """
    if bin_sizes is None:
        bin_sizes = [0.1, 0.2, 0.3]
    # 收集这些Sampled points的multi-scale直方图统计量
    multi_scale_arrays = []
    for pt_idx in sampled_mask_points:
        if pt_idx in point_radius_histograms and len(point_radius_histograms[pt_idx].shape) == 2:
            multi_scale_arrays.append(point_radius_histograms[pt_idx])  # 形状: (3, max_bins)
    
    if len(multi_scale_arrays) == 0:
        return []
    
    # 确保所有multi-scale直方图具有相同的形状(填充0)
    max_bins = max(arr.shape[1] for arr in multi_scale_arrays)
    padded_arrays = []
    for arr in multi_scale_arrays:
        if arr.shape[1] < max_bins:
            padded_arr = np.pad(arr, ((0, 0), (0, max_bins - arr.shape[1])), mode='constant', constant_values=0)
        else:
            padded_arr = arr
        padded_arrays.append(padded_arr)
    
    # 在mask内部累加所有Sampled points的multi-scale直方图
    accumulated_multi_scale = np.sum(padded_arrays, axis=0)  # 形状: (3, max_bins)
    
    # 对每个尺度进行峰值检测并合并
    all_peaks = []
    
    for scale_idx, bin_size in enumerate(bin_sizes):
        histogram = accumulated_multi_scale[scale_idx]
        
        # 峰值检测参数
        max_count = np.sum(histogram)
        min_peak_height = max_count * 0.05 if max_count > 100 else max(2, round(max_count/20))
        min_peak_distance = 2
        min_peak_prominence = max_count * 0.02 if max_count > 100 else max(2, round(max_count/20))
        
        # 边界填充处理
        padding_size = 3
        padded_counts = np.pad(histogram, (padding_size, padding_size), mode='constant', constant_values=0)
        
        # 使用scipy.signal.find_peaks检测峰值
        peaks_padded, properties = find_peaks(
            padded_counts, 
            height=min_peak_height,
            distance=min_peak_distance, 
            prominence=min_peak_prominence
        )
        
        # 将填充后的峰值索引转换回原始索引
        peaks = peaks_padded - padding_size
        
        # 将峰值索引转换为对应的radius值
        if len(peaks) > 0:
            for peak_idx in peaks:
                peak_radius = peak_idx * bin_size + bin_size / 2
                all_peaks.append((peak_radius, bin_size, scale_idx))
    
    # 合并策略: 从小bin开始, 避免重复峰值
    merged_peaks = []
    
    # 按bin size从小到大排序
    all_peaks.sort(key=lambda x: x[1])  # 按bin_size排序
    
    for peak_radius, bin_size, scale_idx in all_peaks:
        # 检查是否与已存在的峰值距离过近
        is_duplicate = False
        for existing_peak in merged_peaks:
            if abs(peak_radius - existing_peak) <= bin_size:
                is_duplicate = True
                break
        
        if not is_duplicate:
            merged_peaks.append(peak_radius)
    
    # 从大到小排序, 便于对齐
    merged_peaks = sorted(merged_peaks, reverse=True)
    
    return merged_peaks


def process_mask_histogram_accumulation(
    sampled_mask_points: Set[int],
    point_radius_histograms: Dict[int, np.ndarray],
    bin_width: float = 0.1
) -> List[float]:
    """
    处理单个mask内部直方图累加并检测峰值
    
    Args:
        sampled_mask_points: sampled mask points集合
        point_radius_histograms: 点到radius直方图统计量的映射字典
        
    Returns:
        List[float]: 每个level的Mean峰值位置
    """
    # 收集这些Sampled points的直方图统计量
    histogram_arrays = []
    for pt_idx in sampled_mask_points:
        if pt_idx in point_radius_histograms and len(point_radius_histograms[pt_idx]) > 0:
            histogram_arrays.append(point_radius_histograms[pt_idx])
    
    if len(histogram_arrays) == 0:
        return []
    
    # 确保所有直方图具有相同的长度(填充0)
    max_length = max(len(arr) for arr in histogram_arrays)
    padded_arrays = []
    for arr in histogram_arrays:
        if len(arr) < max_length:
            padded_arr = np.pad(arr, (0, max_length - len(arr)), mode='constant', constant_values=0)
        else:
            padded_arr = arr
        padded_arrays.append(padded_arr)
    
    # 在mask内部累加所有Sampled points的直方图
    accumulated_histogram = np.sum(padded_arrays, axis=0)
    
    # 使用interactive_mask_distr_vis.py的statistic_mode == "mask_level"相同逻辑
    # m1 根据 最高的直方图统计量 来确定 Minimum峰高
    # m2 根据 统计量总和 来确定 Minimum峰高
    max_count = np.sum(accumulated_histogram)
    min_peak_height = max_count * 0.05 if max_count > 100 else max(2, round(max_count/20))
    min_peak_distance = 2
    min_peak_prominence = max_count * 0.02 if max_count > 100 else max(2, round(max_count/20))
    
    # 边界填充处理
    padding_size = 3
    padded_counts = np.pad(accumulated_histogram, (padding_size, padding_size), mode='constant', constant_values=0)
    
    # 使用scipy.signal.find_peaks检测峰值
    peaks_padded, properties = find_peaks(
        padded_counts, 
        height=min_peak_height,
        distance=min_peak_distance, 
        prominence=min_peak_prominence
    )
    
    # 将填充后的峰值索引转换回原始索引
    peaks = peaks_padded - padding_size
    
    # 将峰值索引转换为对应的radius值
    level_means = []
    if len(peaks) > 0:
        for peak_idx in peaks:
            peak_radius = peak_idx * bin_width + bin_width / 2
            level_means.append(peak_radius)
        level_means = sorted(level_means, reverse=True)  # 从大到小排序,便于对齐
    
    return level_means


def process_mask_peak_arrays(
    sampled_mask_points: Set[int],
    point_radius_peaks: Dict[int, np.ndarray]
) -> List[float]:
    """
    处理单个mask的峰值数组(原有逻辑)
    
    Args:
        sampled_mask_points: sampled mask points集合
        point_radius_peaks: 点到radius峰值的映射字典
        
    Returns:
        List[float]: 每个level的Mean峰值位置
    """
    # 收集这些Sampled points的峰值分布
    peak_arrays = []
    for pt_idx in sampled_mask_points:
        if pt_idx in point_radius_peaks and len(point_radius_peaks[pt_idx]) > 0:
            peak_arrays.append(point_radius_peaks[pt_idx])
    
    if len(peak_arrays) == 0:
        return []
    
    # 计算每个level的Mean峰值位置
    max_levels = max(len(arr) for arr in peak_arrays)
    level_means = []
    
    for level_idx in range(max_levels):
        # 收集该level的所有峰值
        level_values = []
        for arr in peak_arrays:
            if level_idx < len(arr):  # 确保该数组有这个level
                level_values.append(arr[level_idx])
        
        level_mean = np.mean(level_values)
        level_means.append(level_mean)
    
    return level_means


def post_process_overlap_masks(
    enhanced_mask_mapping: List[Dict[int, Tuple[np.ndarray, np.ndarray, float, int, float]]],
    sam_mask_dir: str,
    scale: str = "default",
    overlap_threshold: float = 0.9
) -> List[Dict[int, Tuple[np.ndarray, np.ndarray, float, int, float]]]:
    """
    后处理enhanced_mask_mapping, 分离同一frame 中同一level的overlap mask
    
    Args:
        enhanced_mask_mapping: 带level和proximity的mask映射列表
        sam_mask_dir: SAM mask目录路径
        scale: SAM mask scale
        overlap_threshold: overlap阈值, 默认0.9 (90%)
        
    Returns:
        后处理后的enhanced_mask_mapping
    """
    print(f"Resolving overlapping masks; threshold: {overlap_threshold}")
    
    # 读取所有frame 的稀疏矩阵mask
    num_frames = len(enhanced_mask_mapping)
    all_masks = load_all_masks(sam_mask_dir, num_frames, scale=scale)
    
    processed_mapping = []
    total_level_changes = 0
    
    for frame_id in tqdm(range(num_frames), desc="Resolving overlaps"):
        frame_mapping = enhanced_mask_mapping[frame_id]
        frame_mask_data = all_masks[frame_id]
        
        # 获取稀疏矩阵和尺寸 information
        sparse_matrix = frame_mask_data['sparse_matrix']
        orig_h, orig_w = frame_mask_data['H'], frame_mask_data['W']
        
        # 创建level缓存字典 {level: np.ndarray(H, W, dtype=bool)}
        level_caches = {}
        
        # 按mask_id顺序处理(已经按面积从大到小排序)
        processed_frame_mapping = {}
        
        for mask_id in sorted(frame_mapping.keys()):
            point_indices, center, radius, original_level, proximity_index = frame_mapping[mask_id]
            
            # 从稀疏矩阵获取当前mask
            current_mask = get_single_mask_from_csr(sparse_matrix, mask_id, orig_h, orig_w)
            
            # 寻找合适的level
            target_level = original_level
            level_changed = False
            
            while True:
                # 检查目标level的缓存
                if target_level not in level_caches:
                    # 创建新的level缓存
                    level_caches[target_level] = np.zeros((orig_h, orig_w), dtype=bool)
                
                # 计算当前mask与目标level缓存的overlap
                overlap_mask = current_mask & level_caches[target_level]
                overlap_pixels = np.sum(overlap_mask)
                current_mask_pixels = np.sum(current_mask)
                
                if current_mask_pixels == 0:
                    # 空mask, 直接使用原level
                    break
                
                overlap_ratio = overlap_pixels / current_mask_pixels
                
                if overlap_ratio < overlap_threshold:
                    # overlap小于阈值, 可以使用这个level
                    break
                else:
                    # overlap过大, 尝试下一个level
                    target_level += 1
                    level_changed = True
            
            # 更新level缓存
            level_caches[target_level] |= current_mask
            
            # 记录level变化
            if level_changed:
                total_level_changes += 1
                if frame_id < 3:  # 只为前几frame 打印详细 information
                    print(f"  frame {frame_id} Mask{mask_id}: Level {original_level} -> {target_level}")
            
            # 保存处理后的mask information
            processed_frame_mapping[mask_id] = (point_indices, center, radius, target_level, proximity_index)
        
        processed_mapping.append(processed_frame_mapping)
    
    # 统计 information
    print("Overlap resolution complete:")
    print(f"- Frames: {num_frames}")
    print(f"- Level changes: {total_level_changes}")
    
    # 统计新的level分布
    new_level_distribution = defaultdict(int)
    for frame_mapping in processed_mapping:
        for _, _, _, level, _ in frame_mapping.values():
            new_level_distribution[level] += 1
    
    print("- Updated level distribution:")
    for level in sorted(new_level_distribution.keys()):
        count = new_level_distribution[level]
        print(f"  Level {level}: {count} masks")
    
    return processed_mapping


def transform_mask_radius(
    all_frames_mask_mapping: List[Dict[int, Tuple[np.ndarray, np.ndarray, float]]]
) -> List[Dict[int, Tuple[np.ndarray, np.ndarray, float]]]:
    """
    将mask映射中每个mask的radius变换Generating histograms for 5 * log10(10 * radius + 1)
    
    Args:
        all_frames_mask_mapping: 所有frame 的mask映射列表, 每个元素包含 (point_indices, center, radius)
        
    Returns:
        List[Dict[int, Tuple[np.ndarray, np.ndarray, float]]]: 变换后的mask映射列表
    """
    print("Transforming mask radii...")
    
    transformed_mapping = []
    total_masks = 0
    
    for frame_id, frame_mapping in enumerate(tqdm(all_frames_mask_mapping, desc="Transforming radii")):
        transformed_frame_mapping = {}
        
        for mask_id, (point_indices, center, radius) in frame_mapping.items():
            total_masks += 1
            
            transformed_radius = 4 * np.log10(80 * radius + 1)
            
            # 创建新的tuple, 替换原来的radius
            transformed_frame_mapping[mask_id] = (point_indices, center, transformed_radius)
        
        transformed_mapping.append(transformed_frame_mapping)
    
    return transformed_mapping


def assign_mask_levels(mask_pts_mapping_dir: str, sam_mask_dir: str,
                       scale: str = "default", samples_per_mask: int = 3):
    """
    Assign scene levels to all mapped SAM masks.
    
    Args:
        mask_pts_mapping_dir: mask到点云映射目录
        sam_mask_dir: SAM分割掩码目录(用于Resolving overlaps)
        scale: SAM mask scale (default: "default")
        samples_per_mask: 每个mask采样的点数 (default: 3)
    """
    print(f"Samples per mask: {samples_per_mask}")
    
    # 设置随机种子以确保结果可复现
    np.random.seed(42)
    random.seed(42)
    
    print("Loading mask mappings")
    all_frames_mask_mapping = load_mask_point_mapping(mask_pts_mapping_dir, scale)
    
    print("Transforming mask radii")
    all_frames_mask_mapping = transform_mask_radius(all_frames_mask_mapping)
    
    print("Sampling points")
    sampled_indices = sample_points_from_masks(all_frames_mask_mapping, samples_per_mask)
    
    print("Matching sampled points to masks") # {point_idx: [(frame_id, mask_id, center, radius), ...]}
    point_to_masks = find_masks_for_sampled_points(sampled_indices, all_frames_mask_mapping)
    
    print("Analyzing radius peaks") # {point_idx: [peak_radius_value, ...]}
    point_radius_peaks = analyze_radius_peaks_for_sampled_points(point_to_masks, bin_width=[0.1, 0.2, 0.3],
                                                                 export_histogram=True, multi_bin=True)
    
    print("Assigning hierarchy levels") # [frame_idx {mask_idx: (point_indices, center, radius, level, proximity_index), ...}]
    enhanced_mask_mapping = analyze_mask_levels_and_proximity(
        all_frames_mask_mapping,
        sampled_indices,
        point_radius_peaks,
        use_histogram_accumulation=True,
        bin_width=[0.1, 0.2, 0.3],
    )
    
    print("Resolving same-level mask overlaps")
    enhanced_mask_mapping = post_process_overlap_masks(
        enhanced_mask_mapping, 
        sam_mask_dir=sam_mask_dir,
        scale=scale
    )
    
    # 保存结果(mask的level和峰值接近指数)
    save_mask_point_mapping(enhanced_mask_mapping, save_dir=mask_pts_mapping_dir, 
                            scale=scale, type="mapping_level_proximity")


def parse_args():
    parser = argparse.ArgumentParser(description="Assign hierarchy levels to reconstructed masks.")
    
    parser.add_argument('--mask_pts_mapping_dir', type=str, required=True,
                        help="Directory containing mask-to-point mappings.")
    parser.add_argument('--sam_mask_dir', type=str, required=True,
                        help="Directory containing SAM masks.")
    parser.add_argument('--scale', type=str, default='default',
                        choices=['default', 'all', 's', 'm', 'l'],
                        help="SAM mask scale.")
    parser.add_argument('--samples_per_mask', type=int, default=3,
                        help="Number of point samples per mask.")
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    
    assign_mask_levels(
        mask_pts_mapping_dir=args.mask_pts_mapping_dir,
        sam_mask_dir=args.sam_mask_dir,
        scale=args.scale,
        samples_per_mask=args.samples_per_mask,
    )
