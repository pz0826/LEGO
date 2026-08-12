import os
import numpy as np
import torch
import glob
import argparse
from typing import Dict, List, Tuple
from tqdm import tqdm
from skimage.transform import resize

def filter_outlier_points(points: np.ndarray, point_indices: np.ndarray, outlier_ratio: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    过滤掉距离质心最远的一定比例的点
    
    Args:
        points: 点云数据, 形状为(N, 3)
        point_indices: 对应的点索引数组
        outlier_ratio: 要过滤掉的点的比例, 默认0.05 (5%)
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: (过滤后的点云, 过滤后的点索引)
    """
    if len(points) == 0:
        return points, point_indices
    
    # 如果Points太少, 不进行过滤
    if len(points) <= 100:
        return points, point_indices
    
    # 计算质心
    centroid = np.mean(points, axis=0)
    
    # 计算每个点到质心的距离
    distances = np.linalg.norm(points - centroid, axis=1)
    
    # 计算要保留的Points
    n_keep = int(len(points) * (1 - outlier_ratio))
    n_keep = max(n_keep, 1)  # 至少保留1个点
    
    # 获取距离最小的n_keep个点的索引
    keep_indices = np.argsort(distances)[:n_keep]
    
    # 过滤点云和索引
    filtered_points = points[keep_indices]
    filtered_point_indices = np.sort(point_indices[keep_indices])
    
    return filtered_points, filtered_point_indices

def calculate_3d_std_scale(points: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    基于三维度标准差计算尺度
    
    Args:
        points: 点云数据 (N, 3)
        
    Returns:
        center: 点云质心 (3,)
        scale: 基于标准差的尺度值
    """
    if len(points) == 0:
        return np.array([0.0, 0.0, 0.0]), 0.0
    
    # 计算质心
    center = np.mean(points, axis=0)
    
    # 计算每个维度的标准差, 乘以2, 然后求模长
    std_3d = np.std(points, axis=0) * 2
    scale = np.linalg.norm(std_3d)
    
    return center, scale


def find_minimum_bounding_sphere_ritter(points: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    使用Ritter算法计算近似最小外接球
    这是一个O(n)时间复杂度的启发式算法, 适用于大规模点云
    
    Args:
        points: 点云数据, 形状为(N, 3)
        
    Returns:
        Tuple[np.ndarray, float]: (球心坐标, radius)
    """
    if len(points) == 0:
        return np.zeros(3), 0
    
    if len(points) == 1:
        return points[0].copy(), 0.0
    
    # 步骤1: 选择初始点p1(随机选择第一个点)
    p1 = points[0]
    
    # 步骤2: 找到离p1最远的点p2
    distances_from_p1 = np.linalg.norm(points - p1, axis=1)
    p2_idx = np.argmax(distances_from_p1)
    p2 = points[p2_idx]
    
    # 初始球心和radius
    center = (p1 + p2) / 2
    radius = np.linalg.norm(p1 - p2) / 2
    
    # 步骤3: 逐步扩展球体, 遍历所有剩余点
    for i, p in enumerate(points):
        # 计算点p到当前球心的距离
        dist_to_center = np.linalg.norm(p - center)
        
        # 如果点p在球外, 需要调整球心和radius
        if dist_to_center > radius + 1e-10:  # 添加小的容差避免数值误差
            # 计算新的球心和radius
            # 新球心 = 当前球心 + ((距离 - radius) / (2 * 距离)) * (p - 球心)
            direction = p - center
            distance_excess = dist_to_center - radius
            
            # 新radius = (当前radius + 距离) / 2
            new_radius = (radius + dist_to_center) / 2
            
            # 新球心 = 当前球心 + (距离差 / (2 * 距离)) * 方向向量
            center = center + (distance_excess / (2 * dist_to_center)) * direction
            radius = new_radius
    
    return center, radius

def calculate_pca_bbox_scale(points: np.ndarray, percentile_low: float = 1.0, 
                              percentile_high: float = 99.0) -> Tuple[np.ndarray, float]:
    """
    基于PCA对齐后的边界盒对角线计算尺度
    
    优点: 
    1. 对于空心点云: 比std_3d更稳定(看跨度而非离散程度)
    2. 对于片状/棍状物体: 比包围球更紧凑(PCA自动对齐主轴)
    3. 使用百分位数抗噪
    
    Args:
        points: 点云数据 (N, 3)
        percentile_low: 下百分位, 用于抗噪 (default: 1.0)
        percentile_high: 上百分位, 用于抗噪 (default: 99.0)
        
    Returns:
        center: 点云质心 (3,)
        scale: PCA对齐后bbox的对角线长度
    """
    if len(points) == 0:
        return np.array([0.0, 0.0, 0.0]), 0.0
    
    if len(points) == 1:
        return points[0].copy(), 0.0
    
    if len(points) == 2:
        center = np.mean(points, axis=0)
        scale = np.linalg.norm(points[0] - points[1])
        return center, scale
    
    # 1. 计算质心
    center = np.mean(points, axis=0)
    centered_points = points - center
    
    # 2. PCA分解 (协方差矩阵是3x3, 特征值分解O(1))
    cov = np.cov(centered_points.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    
    # 3. 将点云投影到主成分轴上
    rotated_points = centered_points @ eigenvectors
    
    # 4. 计算各轴的物理跨度(使用百分位数抗噪)
    min_p = np.percentile(rotated_points, percentile_low, axis=0)
    max_p = np.percentile(rotated_points, percentile_high, axis=0)
    
    # 三个主方向的物理长度
    lengths = max_p - min_p
    
    # 5. 盒子的对角线长度作为尺度
    scale = np.linalg.norm(lengths)
    
    return center, scale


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


def load_sam_mask_files(sam_mask_dir: str, num_frames: int, scale: str = "all") -> List[Tuple[str, Dict]]:
    """
    读取SAM分割掩码文件路径
    
    Args:
        sam_mask_dir: SAM分割掩码根目录
        num_frames: 期望的帧数
        scale: 读取的SAM mask类型 “all" | "s" | "m" | "l" | "default"(把3个level放在一块后处理, SAM默认输出)
    Returns:
        包含每帧mask文件路径和元数据的列表
    """
    print(f"Searching for SAM masks in {sam_mask_dir}")
    
    # 搜索所有npz文件
    npz_files = glob.glob(os.path.join(sam_mask_dir, f"*_{scale}.npz"))
    npz_files = sorted(npz_files)
    
    if len(npz_files) != num_frames:
        raise ValueError(f"Found {len(npz_files)} mask files; expected {num_frames}.")
    
    mask_files_info = []
    for npz_file in npz_files[:num_frames]:
        # 读取元数据
        metadata_path = npz_file.replace('.npz', '_meta.npy')
        if os.path.exists(metadata_path):
            metadata = np.load(metadata_path, allow_pickle=True).item()
        else:
            print(f"Warning: metadata file not found: {metadata_path}")
            metadata = {}
        
        mask_files_info.append((npz_file, metadata))
    
    print(f"Found {len(mask_files_info)} SAM mask files.")
    return mask_files_info


def process_frame_mask_to_points(
    frame_id: int,
    mask_file_path: str,
    mask_metadata: Dict,
    enhanced_data: Dict,
    pixel_mapping: Dict,
    scale_method: str = "bounding_sphere"
) -> Dict[int, Tuple[np.ndarray, np.ndarray, float]]:
    """
    处理单帧的mask到点云映射
    
    Args:
        frame_id: frame ID
        mask_file_path: mask文件路径
        mask_metadata: mask元数据
        enhanced_data: enhanced_data字典, 包含pts3d等信息
        pixel_mapping: 像素到点云的映射关系
        scale_method: 尺度计算方法, 可选: "std_3d", "bounding_sphere", "pca_bbox"
        
    Returns:
        字典: mask_id -> (point_indices, center, radius/scale)
    """
    
    # 获取目标尺寸
    pts3d = enhanced_data['pts3d'][frame_id]  # (H, W, 3)
    target_h, target_w = pts3d.shape[:2]
    
    # 读取稀疏mask矩阵
    sparse_matrix, _ = load_mask_bool_stack(mask_file_path)
    
    # 获取原始mask尺寸
    if "H" in mask_metadata and "W" in mask_metadata:
        orig_h, orig_w = mask_metadata["H"], mask_metadata["W"]
    else:
        raise ValueError("Mask metadata is missing H or W.")
    
    # 获取该帧的像素映射
    frame_mapping = pixel_mapping[frame_id]['mapping']  # Dict[Tuple[int, int], List[int]]
    
    # 获取全局点云
    global_pts3d = enhanced_data['global_pts3d']
    
    frame_mask_mapping = {}
    n_masks = sparse_matrix.shape[0]
    
    for mask_idx in range(n_masks):
        # 从CSR矩阵中获取单个mask
        mask = get_single_mask_from_csr(sparse_matrix, mask_idx, orig_h, orig_w)
        
        # 调整mask到目标尺寸
        resized_mask = resize(
            mask.astype(np.float32),
            output_shape=(target_h, target_w),
            order=0,  # 最近邻插值
            mode='edge',
            anti_aliasing=False
        ) > 0.5  # 转回bool
        
        # 收集该mask对应的所有点云索引
        point_indices = []
        mask_pixels = []
        
        for (x, y), pts_indices in frame_mapping.items():
            if y < target_h and x < target_w and resized_mask[y, x]:
                point_indices.extend(pts_indices)
                mask_pixels.append((x, y))
        
        if len(point_indices) > 0:
            # 去重优化: 先用Python set去重(更快), 再转为numpy数组(索引更快)
            point_indices = np.array(list(set(point_indices)), dtype=np.int64)
            
            mask_points = global_pts3d[point_indices]  # (N, 3)
            
            # 过滤掉距离质心最远的5%的点
            filtered_mask_points, filtered_point_indices = filter_outlier_points(mask_points, point_indices, outlier_ratio=0.05)
            
            # 根据选择的方法计算中心位置和尺度
            if scale_method == "std_3d":
                center, scale = calculate_3d_std_scale(filtered_mask_points)
            elif scale_method == "bounding_sphere":
                center, scale = find_minimum_bounding_sphere_ritter(filtered_mask_points)
            elif scale_method == "pca_bbox":
                center, scale = calculate_pca_bbox_scale(filtered_mask_points)
            else:
                raise ValueError(
                    f"Unsupported scale method: {scale_method}. "
                    "Choose std_3d, bounding_sphere, or pca_bbox."
                )

            frame_mask_mapping[mask_idx] = (filtered_point_indices, center, scale)
    
    return frame_mask_mapping


def build_global_mask_pool(
    enhanced_data_path: str,
    sam_mask_dir: str,
    scale: str = "all",
    scale_method: str = "bounding_sphere"
) -> List[Dict[int, Tuple[np.ndarray, np.ndarray, float]]]:
    """
    构建全局mask pool, 将所有帧的mask映射到点云
    
    Args:
        enhanced_data_path: util_proj.py输出的enhanced_data文件路径
        sam_mask_dir: SAM分割掩码目录
        scale: SAM mask scale
        scale_method: 尺度计算方法, 可选: "std_3d", "bounding_sphere", "pca_bbox"
        
    Returns:
        所有帧的mask映射列表, 每帧的结构为: 
        Dict{mask_id -> (point_indices, center, scale)}
    """ 
    
    print("Building the global mask pool...")
    
    # 1. 读取enhanced_data
    print(f"Loading projected reconstruction: {enhanced_data_path}")
    enhanced_data = torch.load(enhanced_data_path)
    
    # 检查必要字段
    if 'global_pts3d' not in enhanced_data:
        raise KeyError("Reconstruction is missing global_pts3d.")
    if 'pixel_mapping' not in enhanced_data:
        raise KeyError("Reconstruction is missing pixel_mapping.")
    if 'pts3d' not in enhanced_data:
        raise KeyError("Reconstruction is missing pts3d.")
    
    global_pts3d = enhanced_data['global_pts3d']
    pixel_mapping = enhanced_data['pixel_mapping']
    pts3d_list = enhanced_data['pts3d']
    
    print(f"- Global points: {global_pts3d.shape}")
    print(f"- Pixel mappings: {len(pixel_mapping)} frames")
    print(f"- Per-frame point clouds: {len(pts3d_list)} frames")
    
    # 2. 读取SAM mask文件信息
    num_frames = len(pts3d_list)
    mask_files_info = load_sam_mask_files(sam_mask_dir, num_frames, scale=scale)
    print(f"Matched {len(mask_files_info)} SAM mask files to {num_frames} frames.")
    
    # 3. 逐帧处理mask到点云的映射
    all_frames_mask_mapping = []
    
    for frame_id in tqdm(range(num_frames), desc="Mapping masks"):
            
        mask_file_path, mask_metadata = mask_files_info[frame_id]
        
        frame_mask_mapping = process_frame_mask_to_points(
            frame_id,
            mask_file_path,
            mask_metadata,
            enhanced_data,
            pixel_mapping,
            scale_method
        )

        all_frames_mask_mapping.append(frame_mask_mapping)

    return all_frames_mask_mapping


def save_mask_point_mapping(
    all_frames_mask_mapping: List[Dict[int, Tuple[np.ndarray, np.ndarray, float]]],
    save_dir: str,
    scale: str = "all",
    type: str = "mapping" 
) -> None:
    """
    保存逐帧mask到点云的映射关系
    
    Args:
        all_frames_mask_mapping: 所有帧的mask映射列表
        save_dir: 输出根目录
        scale: 保存的mask类型
    """
    # 创建输出目录
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Saving mask-to-point mappings to {save_dir}")
    
    for frame_id, frame_mapping in enumerate(all_frames_mask_mapping):
        # 保存每帧的映射
        save_path = os.path.join(save_dir, f"{type}_{frame_id}_{scale}.pth")
        torch.save(frame_mapping, save_path)
        
        print(f"Frame {frame_id}: {len(frame_mapping)} masks -> {save_path}")
    
def load_mask_point_mapping(mask_mapping_dir: str, scale: str = "all", type: str = "mapping"):
    """读取util_mask_2_pt.py保存的逐帧mask到点云的映射关系"""
    print(f"Loading mask mappings from {mask_mapping_dir}")
    
    if not os.path.exists(mask_mapping_dir):
        raise FileNotFoundError(f"Mask mapping directory not found: {mask_mapping_dir}")
    
    # 查找所有mapping文件
    mapping_files = glob.glob(os.path.join(mask_mapping_dir, f"{type}_[0-9]*_{scale}.pth"))
    mapping_files = sorted(mapping_files, key=lambda x: int(os.path.basename(x).split('_')[-2]))
    
    if len(mapping_files) == 0:
        raise FileNotFoundError(f"No mapping files found in {mask_mapping_dir}")
    
    mask_mappings = []
    for mapping_file in mapping_files:
        mapping = torch.load(mapping_file)
        mask_mappings.append(mapping)
    
    print(f"Loaded mask mappings for {len(mask_mappings)} frames.")
    return mask_mappings

def build_mask_pool(enhanced_data_path: str, sam_mask_dir: str, save_dir: str,
                    scale: str = "default", scale_method: str = "pca_bbox"):
    """
    主函数: 构建全局mask池并保存映射关系
    
    Args:
        enhanced_data_path: util_proj.py输出的enhanced_data文件路径
        sam_mask_dir: SAM分割掩码目录
        save_dir: 输出保存目录
        scale: SAM mask scale (default: "default")
        scale_method: 尺度计算方法 (default: "pca_bbox")
    """
    print(f"Scale estimator: {scale_method}")
    
    # 构建全局mask池
    all_frames_mask_mapping = build_global_mask_pool(enhanced_data_path, sam_mask_dir, scale, scale_method)
    
    # 保存映射关系
    save_mask_point_mapping(all_frames_mask_mapping, save_dir, scale)
    
    print("\nGlobal mask pool complete.")
    print(f"- Frames: {len(all_frames_mask_mapping)}")
    total_masks = sum(len(frame_mapping) for frame_mapping in all_frames_mask_mapping)
    print(f"- Masks: {total_masks}")

def parse_args():
    parser = argparse.ArgumentParser(description="Map SAM masks to the reconstructed point cloud.")
    
    parser.add_argument('--enhanced_data_path', type=str, required=True,
                        help="Path to the projected reconstruction file.")
    parser.add_argument('--sam_mask_dir', type=str, required=True,
                        help="Directory containing SAM masks.")
    parser.add_argument('--save_dir', type=str, required=True,
                        help="Output directory for mask-to-point mappings.")
    parser.add_argument('--scale', type=str, default='default',
                        choices=['default', 'all', 's', 'm', 'l'],
                        help="SAM mask scale.")
    parser.add_argument('--scale_method', type=str, default='pca_bbox',
                        choices=['std_3d', 'bounding_sphere', 'pca_bbox'],
                        help="3D mask scale estimator.")
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    
    build_mask_pool(
        enhanced_data_path=args.enhanced_data_path,
        sam_mask_dir=args.sam_mask_dir,
        save_dir=args.save_dir,
        scale=args.scale,
        scale_method=args.scale_method
    )
