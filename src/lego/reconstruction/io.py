#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MASt3R 可视化工具
用于读取、过滤和可视化MASt3R重建结果
"""

import os
import torch
import numpy as np
from typing import Dict

def print_info(data: Dict):
    num_frames = len(data.get('pts3d', []))
    print(f"Loaded {num_frames} frames:")
    for key, value in data.items():
        if isinstance(value, np.ndarray) or isinstance(value, torch.Tensor):
            print(f"- {key}: {value.shape}")
        elif isinstance(value, list):
            print(f"- {key}: list [{len(value)}]", end="")
            if len(value) == 0:
                print("   (empty)", ends="")
            elif isinstance(value[0], np.ndarray) or isinstance(value[0], torch.Tensor):
                print(f"  (element shape: {value[0].shape})",end="")
                if value[0].dtype == bool:
                    print(f"  (masked pts: {np.sum(value[0])})")
                else:
                    print()
            else:
                print(f"  (element type: {type(value[0])})")
        else:
            print(f"- {key}: type {type(value)}")

def load_raw_reconstruction(pth_path: str) -> Dict:
    """
    读取MASt3R原始重建结果
    
    Args:
        pth_path: 保存的.pth文件路径
        
    Returns:
        包含原始重建结果的字典:
        - pts3d: List[np.ndarray], 每个元素形状为(H, W, 3)
        - confs: List[np.ndarray], 每个元素形状为(H, W)
        - poses: (num_images, 4, 4) world-to-cam
        - intrinsics: (num_images, 3, 3)
        - colors: List[np.ndarray], 每个元素形状为(H, W, 3)
        - feat: List[np.ndarray], 每个元素形状为(H, W, n_components)
        - config: 重建配置参数
    """
    if not os.path.exists(pth_path):
        raise FileNotFoundError(f"File not found: {pth_path}")
    
    print(f"Loading reconstruction: {pth_path}")
    data = torch.load(pth_path)
    
    # 将PyTorch张量转换为NumPy数组
    result = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.cpu().numpy()
        elif isinstance(value, list) and all(isinstance(item, torch.Tensor) for item in value):
            result[key] = [item.cpu().numpy() if isinstance(item, torch.Tensor) else item for item in value]
        else:
            result[key] = value
    
    # 打印加载的数据统计
    print_info(result)
    
    return result


def filter_reconstruction_points(raw_data: Dict, conf_threshold: float) -> Dict:
    """Filter reconstructed points by confidence and finite coordinates."""
    if "pts3d" not in raw_data or "confs" not in raw_data:
        raise KeyError("Input is missing pts3d or confs.")

    filtered_points = []
    filtered_confidences = []
    valid_masks = []
    total_before = 0
    total_after = 0

    for points, confidences in zip(raw_data["pts3d"], raw_data["confs"]):
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f"Expected points with shape (H, W, 3); got {points.shape}.")

        image_shape = points.shape[:2]
        points_flat = points.reshape(-1, 3)
        confidences_flat = confidences.reshape(-1)
        if len(points_flat) != len(confidences_flat):
            raise ValueError(
                "Point and confidence counts differ: "
                f"{len(points_flat)} != {len(confidences_flat)}."
            )

        valid = (confidences_flat > conf_threshold) & np.isfinite(points_flat).all(axis=1)
        filtered_points.append(points_flat[valid])
        filtered_confidences.append(confidences_flat[valid])
        valid_masks.append(valid.reshape(image_shape))
        total_before += len(points_flat)
        total_after += int(valid.sum())

    print(f"Filtering reconstructed points; confidence threshold: {conf_threshold}")
    print(f"- Points before filtering: {total_before}")
    print(f"- Points after filtering: {total_after}")
    print(f"- Retention: {total_after / total_before * 100:.2f}%")

    return {
        "pts3d": filtered_points,
        "confs": filtered_confidences,
        "mask": valid_masks,
    }

