import os
import numpy as np
import argparse
from tqdm import tqdm
from scipy.sparse import csr_matrix, save_npz
from .mask_points import load_mask_point_mapping, load_sam_mask_files, load_mask_bool_stack

def load_all_masks(sam_mask_dir: str, num_frames: int, scale: str = "all"):
    """读取全部帧的稀疏矩阵mask"""
    print(f"Loading masks from {sam_mask_dir}")
    
    if not os.path.exists(sam_mask_dir):
        raise FileNotFoundError(f"Mask directory not found: {sam_mask_dir}")
    
    # Loading masks文件信息
    mask_files_info = load_sam_mask_files(sam_mask_dir, num_frames, scale=scale)
    
    # 读取所有mask
    all_masks = []
    for frame_id, (mask_file_path, mask_metadata) in enumerate(tqdm(mask_files_info, desc="Loading masks")):
        # 读取稀疏mask矩阵
        sparse_matrix, _ = load_mask_bool_stack(mask_file_path)
        
        # 获取mask尺寸
        if "H" in mask_metadata and "W" in mask_metadata:
            H, W = mask_metadata["H"], mask_metadata["W"]
        else:
            print(f"Warning: frame {frame_id} mask metadata is missing H or W.")
            # 尝试从稀疏矩阵推断尺寸
            total_pixels = sparse_matrix.shape[1]
            H = W = int(np.sqrt(total_pixels))
        
        # 存储该帧的mask信息
        frame_masks = {
            'sparse_matrix': sparse_matrix,
            'H': H,
            'W': W,
            'n_masks': sparse_matrix.shape[0]
        }
        all_masks.append(frame_masks)
    
    return all_masks


def level_to_binary_4bit(level: int) -> np.ndarray:
    """
    将level值转换为4位二进制表示
    
    Args:
        level: level值 (0-15)
        
    Returns:
        4个布尔值的numpy数组, 表示level的二进制形式
    """
    if level < 0 or level > 15:
        raise ValueError(f"Level must be in [0, 15]; got {level}")
    
    # 转换为4位二进制
    binary_bits = [(level >> i) & 1 for i in range(4)]
    return np.array(binary_bits, dtype=bool)


def export_level_enhanced_masks(
    sam_mask_dir: str,
    mask_mapping_dir: str,
    output_dir: str,
    scale: str = "default"
):
    """
    导出带有level标识的稀疏矩阵mask
    
    将原始的N*(H*W)的bool数据扩展为N*(H*W+4), 最后4位使用二进制表示level
    
    Args:
        sam_mask_dir: SAM分割掩码目录
        mask_mapping_dir: mask到点云映射目录
        output_dir: 输出目录
        scale: SAM mask scale
    """
    print("=== Export leveled sparse masks ===\n")
    print(f"sam_mask_dir: {sam_mask_dir}")
    print(f"mask_mapping_dir: {mask_mapping_dir}")
    print(f"output_dir: {output_dir}")
    
    # 1. 读取enhanced_mask_mapping
    print("Loading leveled mask mappings")
    enhanced_mask_mappings = load_mask_point_mapping(mask_mapping_dir, scale=scale, type="mapping_level_proximity")
    num_frames = len(enhanced_mask_mappings)
    
    # 2. Loading masks文件信息
    print("Loading mask metadata")
    mask_files_info = load_sam_mask_files(sam_mask_dir, num_frames, scale=scale)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 3. 逐帧处理mask
    print(f"Processing {num_frames} mask frames")
    
    total_processed_masks = 0
    
    for frame_id in tqdm(range(num_frames), desc="Processing frames"):
        # 获取该帧的mask文件信息
        mask_file_path, mask_metadata = mask_files_info[frame_id]
        enhanced_frame_mapping = enhanced_mask_mappings[frame_id]
        
        # 读取稀疏mask矩阵
        sparse_matrix, _ = load_mask_bool_stack(mask_file_path)
        
        # 获取mask尺寸
        if "H" in mask_metadata and "W" in mask_metadata:
            H, W = mask_metadata["H"], mask_metadata["W"]
            assert H*W == sparse_matrix.shape[1]
        elif "original_shape" in mask_metadata:
            H, W = mask_metadata["original_shape"][1], mask_metadata["original_shape"][2]
            assert H*W == sparse_matrix.shape[1]

        original_size = sparse_matrix.shape[1]
        n_masks = sparse_matrix.shape[0]
        
        # 为每个mask收集level信息, 并准备按level排序
        mask_with_levels = []
        original_data = sparse_matrix.toarray()
        
        for mask_id in range(n_masks):
            if mask_id in enhanced_frame_mapping:
                _, _, _, level, _ = enhanced_frame_mapping[mask_id]
                # 确保level在有效范围内
                level = max(0, min(15, int(level)))
            else:
                # 没有映射信息的mask, level设为0
                level = 0
            
            mask_with_levels.append((mask_id, level, original_data[mask_id]))
        
        # 按level从低到高排序
        mask_with_levels.sort(key=lambda x: x[1])
        
        # 创建扩展的数据矩阵 (N, H*W+4), 按排序后的顺序
        enhanced_data = np.zeros((n_masks, original_size + 4), dtype=bool)
        
        for new_idx, (original_mask_id, level, mask_data) in enumerate(mask_with_levels):
            # 复制原始mask数据
            enhanced_data[new_idx, :original_size] = mask_data
            
            # 将level转换为4位二进制并添加到最后4列
            level_binary = level_to_binary_4bit(level)
            enhanced_data[new_idx, original_size:] = level_binary
        
        # 转换为稀疏矩阵
        enhanced_sparse = csr_matrix(enhanced_data)
        
        # 生成输出文件名
        original_filename = os.path.basename(mask_file_path)
        base_name = os.path.splitext(original_filename)[0]
        output_filename = f"{base_name}_level.npz"
        output_path = os.path.join(output_dir, output_filename)
        
        # 保存稀疏矩阵
        save_npz(output_path, enhanced_sparse)
        
        total_processed_masks += n_masks
        
        if frame_id < 3:  # 只为前几帧打印详细信息
            # 统计level分布
            level_counts = {}
            for _, level, _ in mask_with_levels:
                level_counts[level] = level_counts.get(level, 0) + 1
            
            print(f"  Frame {frame_id}: {n_masks} masks, source size {H}x{W}, encoded size {original_size + 4}")
            print(f"    Level distribution: {dict(sorted(level_counts.items()))}")
            print(f"    Saved to: {output_filename}")
    
    # 4. 打印总结信息
    print("\n=== Mask export complete ===")
    print(f"- Frames: {num_frames}")
    print(f"- Processed masks: {total_processed_masks}")
    print(f"- Source mask size: {H}x{W} = {original_size} pixels")
    print(f"- Encoded size: {original_size + 4} (four level bits added)")
    print(f"- Output: {output_dir}")
    print("- File pattern: <source>_level.npz")


def parse_args():
    parser = argparse.ArgumentParser(description="Export sparse masks with hierarchy levels.")
    
    parser.add_argument('--sam_mask_dir', type=str, required=True,
                        help="Directory containing SAM masks.")
    parser.add_argument('--mask_mapping_dir', type=str, required=True,
                        help="Directory containing leveled mask mappings.")
    parser.add_argument('--output_dir', type=str, required=True,
                        help="Output directory for leveled masks.")
    parser.add_argument('--scale', type=str, default='default',
                        choices=['default', 'all', 's', 'm', 'l'],
                        help="SAM mask scale.")
    
    return parser.parse_args()


def main():
    """Export level labels into the sparse mask files."""
    args = parse_args()
    
    print(f"Exporting leveled masks; scale= {args.scale}")
    export_level_enhanced_masks(
        sam_mask_dir=args.sam_mask_dir,
        mask_mapping_dir=args.mask_mapping_dir,
        output_dir=args.output_dir,
        scale=args.scale
    )


if __name__ == '__main__':
    main()
