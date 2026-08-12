#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量处理图像并生成 SAM 掩码
"""
import os
import time
import numpy as np
from tqdm import tqdm
import argparse
from scipy.sparse import csr_matrix, save_npz

from lego.data.images import resolve_image_folder

# 导入 SAMPredictor 类和相关功能
from .predictor import SAMPredictor, SamPredictorConfig, ImageProcessor

def batch_load_images(input_dir):
    """
    批量读取指定文件夹内图片文件
    
    Args:
        input_dir: 输入图像文件夹路径
        
    Returns:
        图像文件路径列表
    """
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPG', '.JPEG', '.PNG']
    image_files = []
    
    print(f"Scanning directory: {input_dir}")
    for file in os.listdir(input_dir):
        file_path = os.path.join(input_dir, file)
        if os.path.isfile(file_path):
            ext = os.path.splitext(file)[1]
            if ext in image_extensions:
                image_files.append(file_path)
    
    # sort image files by name
    image_files.sort()

    print(f"Found {len(image_files)} image files")
    return image_files

def save_mask_index_map(masks, save_path, scale="s"):
    """
    保存 SAM 返回的 mask index map 为 npy 文件
    
    Args:
        masks: SAM 返回的掩码列表
        save_path: 保存路径
        scale: 掩码尺度 's', 'm', 'l', 默认为 's'
    """
    # 根据尺度选择对应的掩码
    if isinstance(masks, tuple) and scale == "all": # all scales
        _, s_masks, m_masks, l_masks = masks
        target_masks = [s_masks, m_masks, l_masks]
    elif isinstance(masks, list) and scale != "all": # s/m/l scale
        target_masks = masks
    else:
        print(f"Warning: No masks found for scale {scale}")
        return
    
    # 确保目标路径的父目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    if scale != "all":
        H, W = target_masks[0]['segmentation'].shape
        # 按面积排序idx
        sorted_masks = sorted(target_masks, key=lambda mask: mask['area'], reverse=True)
        mask_map = np.zeros((H, W), dtype=np.uint16)
        for i, mask in enumerate(sorted_masks):
            mask_map[mask['segmentation']] = i + 1  # 从1开始编号掩码(0保留为背景)
    else:
        H, W = target_masks[0][0]['segmentation'].shape 
        mask_map = np.zeros((H, W, 3), dtype=np.uint16)
        for i, masks in enumerate(target_masks):
            for j, mask in enumerate(sorted(masks, key=lambda mask: mask['area'], reverse=True)):
                mask_map[mask['segmentation'], i] = j + 1  # 从1开始编号掩码(0保留为背景)
        # 保存为 npy 文件
        np.save(save_path, mask_map)
        print(f"Saved mask index map of shape {mask_map.shape} to {save_path}")

def save_mask_bool_stack(masks, save_path, scale="s"):
    """
    保存 SAM 返回的 mask 为 CSR 稀疏矩阵格式的 npz 文件
    矩阵形状为 N*(H*W), 其中 N 为所有粒度的 mask 数量之和, 按照面积从大到小排序
    每一行对应一个mask的所有像素值, 便于快速按mask访问
    
    Args:
        masks: SAM 返回的掩码列表
        save_path: 保存路径
        scale: 掩码尺度 's', 'm', 'l', 'all' 或 'default', 默认为 's'
    """
    # 根据尺度选择对应的掩码
    if isinstance(masks, tuple) and scale == "all": # all scales
        _, s_masks, m_masks, l_masks = masks
        # 合并所有粒度的mask list
        all_masks = s_masks + m_masks + l_masks
    elif isinstance(masks, list) and scale != "all": # s/m/l/default scale
        all_masks = masks
    else:
        print(f"Warning: No masks found for scale {scale}")
        return
    
    if not all_masks:
        print(f"Warning: No masks to save for scale {scale}")
        return
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    H, W = all_masks[0]['segmentation'].shape
    sorted_masks = sorted(all_masks, key=lambda mask: mask['area'], reverse=True) # 按面积从大到小排序
    n = len(sorted_masks)
    
    # 创建 N*(H*W) 的 bool 数组, 然后转换为 CSR 稀疏矩阵
    mask_matrix = np.zeros((n, H * W), dtype=bool)
    
    for i, mask in enumerate(sorted_masks):
        mask_matrix[i, :] = mask['segmentation'].flatten() # 每个mask为H*W的bool类型, 展平为一行
    
    # 转换为 CSR 稀疏矩阵
    sparse_matrix = csr_matrix(mask_matrix)
    
    # 保存为 npz 文件, 同时保存形状信息
    save_npz(save_path, sparse_matrix)
    
    # 保存元数据(原始形状信息)
    metadata_path = save_path.replace('.npz', '_meta.npy')
    metadata = {
        'original_shape': (n, H, W),
        'H': H,
        'W': W,
        'n_masks': n,
        'format': 'csr_matrix_N_HW'
    }
    np.save(metadata_path, metadata)
    
def load_mask_bool_stack(file_path):
    """
    读取 CSR 稀疏矩阵格式的 mask 数据
    
    Args:
        file_path: npz 文件路径
        
    Returns:
        tuple: (sparse_matrix, metadata)
            - sparse_matrix: scipy.sparse.csr_matrix, 形状为 (N, H*W)
            - metadata: dict, 包含原始形状信息
    """
    from scipy.sparse import load_npz
    
    # 加载稀疏矩阵
    sparse_matrix = load_npz(file_path)
    
    # 加载元数据
    metadata_path = file_path.replace('.npz', '_meta.npy')
    if os.path.exists(metadata_path):
        metadata = np.load(metadata_path, allow_pickle=True).item()
    else:
        print(f"Warning: Metadata file {metadata_path} not found")
        metadata = {}
    
    return sparse_matrix, metadata

def get_single_mask_from_csr(sparse_matrix, mask_index, H, W):
    """
    从 CSR 稀疏矩阵中获取单个 mask
    
    Args:
        sparse_matrix: CSR 稀疏矩阵
        mask_index: mask 索引 (0-based)
        H: 图像高度
        W: 图像宽度
        
    Returns:
        np.ndarray: 形状为 (H, W) 的 bool 数组
    """
    # 获取第 mask_index 行, 并重塑为 (H, W)
    mask_row = sparse_matrix[mask_index].toarray().squeeze()
    return mask_row.reshape(H, W)

def process_images_batch(input_dir, output_dir, config, level, mask_format="index"):
    """
    批量处理图像并生成 SAM 掩码
    
    Args:
        input_dir: 输入图像文件夹路径
        output_dir: 输出掩码文件夹路径
        config: SAM 配置
        level: 掩码尺度 's', 'm', 'l', 'all' 或 'default'
        mask_format: 掩码保存格式 'index' 或 'bool'
    """
    # 获取所有图像文件
    image_files = batch_load_images(input_dir)
    
    # 确定模型名称
    if config.model_select == "sam2":
        model_name = config.model_config.split(".")[0]  # sam2_hiera_l
    elif config.model_select == "sam1":
        model_name = f"sam1_{config.model_type}"  # sam1_vit_h
    
    # 创建 SAM 预测器
    print("Initializing SAM predictor...")
    predictor = SAMPredictor(config)
    
    # 批量处理图像
    print("Starting batch processing...")
    start_time = time.time()
    
    for image_path in tqdm(image_files, desc="Processing images"):
        try:
            # 获取图像文件名(不含扩展名)
            image_filename = os.path.splitext(os.path.basename(image_path))[0]
            
            # 加载图像
            image = ImageProcessor.load_image(image_path)
            
            # 预测掩码
            masks = predictor.predict(image) # tuple(list(dict))
            
            # 保存不同尺度的掩码
            mask_target = None
            if level == "s": # single scale: list
                mask_target = masks[1]
            elif level == "m":
                mask_target = masks[2]
            elif level == "l":
                mask_target = masks[3]
            elif level == "all": # all scales: tuple
                mask_target = masks
            elif level == "default": # default: list
                mask_target = masks[0]
            
            # 根据mask_format选择保存函数
            if mask_format == "index":
                save_path = os.path.join(output_dir, f"mask_{image_filename}_{model_name}_{level}.npy")
                save_mask_index_map(mask_target, save_path, level)
            elif mask_format == "bool":
                save_path = os.path.join(output_dir, f"mask_bool_{image_filename}_{model_name}_{level}.npz")
                save_mask_bool_stack(mask_target, save_path, level)

        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            continue
    
    end_time = time.time()
    print(f"Batch processing completed in {end_time - start_time:.2f} seconds")
    print(f"Results saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Batch process images with SAM and save masks as npy files')
    parser.add_argument('--input_dir', type=str, default='data/example',
                        help='Input directory containing images')
    parser.add_argument('--output_dir', type=str, default=None, 
                        help='Output directory for masks (default: output/<dataset_name>/<data_name>)')
    parser.add_argument('--level', type=str, default='all', choices=['s', 'm', 'l', 'all', "default"],
                        help='Mask scale selection: s, m, l, all, or default')
    parser.add_argument('--mask_format', type=str, default='index', choices=['index', 'bool'],
                        help='Mask format: index (default) or bool')
    parser.add_argument('--sam_config', type=str, default='0.7iou_0.8stability',
                        help='Config of SAM model')
    parser.add_argument('--resolution', '-r', type=str, default=None,
                        help='Image subdirectory resolution: None for "images", integer for "images_{n}"')
    parser.add_argument('--backend', type=str, default='sam1', choices=['sam1', 'sam2'],
                        help='SAM implementation to use')
    parser.add_argument('--model', type=str, default='vit_h',
                        help='SAM1 model type or SAM2 model config name')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/sam_vit_h_4b8939.pth',
                        help='Path to the selected SAM checkpoint')
    parser.add_argument('--points_per_side', type=int, default=32,
                        help='SAM automatic-mask prompt grid size')
    parser.add_argument('--min_mask_region_area', type=int, default=200,
                        help='Remove disconnected mask regions smaller than this area')
    args = parser.parse_args()
    
    # 设置输入目录
    input_dir = args.input_dir
    data_name = os.path.basename(input_dir) # 场景名
    dataset_name = os.path.basename(os.path.dirname(input_dir)) # 数据集名
    
    # 解析 resolution 参数, 确定图片子文件夹名
    if args.resolution is None:
        ratio = 1
    elif args.resolution.isdigit():
        ratio = int(args.resolution)
    else:
        raise ValueError(f"Invalid resolution: {args.resolution}. Expected None or an integer.")
    image_dir = resolve_image_folder(input_dir, ratio)
    print(f"Using image directory: {image_dir}")

    # 解析 sam_config 参数, 格式: "0.7iou_0.8stability"
    import re
    sam_config_pattern = r'(\d+\.?\d*)iou_(\d+\.?\d*)stability'
    match = re.match(sam_config_pattern, args.sam_config)
    if match:
        iou_thresh = float(match.group(1))
        stability_thresh = float(match.group(2))
    else:
        raise ValueError(f"Invalid sam_config format: {args.sam_config}. Expected format: '0.7iou_0.8stability'")
    
    print(f"Using SAM config: iou={iou_thresh}, stability={stability_thresh}")
    
    config = SamPredictorConfig(
        model_select=args.backend,
        model_type=args.model,
        model_config=args.model,
        ckpt_path=args.checkpoint,
        points_per_side=args.points_per_side,
        mask_pred_iou_thresh = iou_thresh, # 0.88 by default
        crop_box_IoU_nms_thresh = 0.7,
        mask_stability_score_thresh = stability_thresh, # 0.95 by default
        crop_n_layers= 1,
        crop_n_points_downscale_factor= 1,
        multimask_output = True,
        use_m2m = True,
        min_mask_region_area=args.min_mask_region_area
    )

    # 设置输出目录
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join('output', dataset_name, data_name, config.model_select, f"{config.mask_pred_iou_thresh}iou_{config.mask_stability_score_thresh}stability")
    os.makedirs(output_dir, exist_ok=True)
    
    # 打印配置信息
    print(f"Processing images from: {image_dir}")
    print(f"Saving results to: {output_dir}")
    print(f"Using model: {config.model_select}")
    print(f"Mask format: {args.mask_format}")
    # 批量处理图像
    process_images_batch(image_dir, output_dir, config, args.level, args.mask_format)
