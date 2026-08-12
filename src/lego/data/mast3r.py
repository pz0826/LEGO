"""
MASt3R-SfM 数据集加载器

支持两种使用模式: 
1. 完全使用 mast3r-sfm 的结果(相机位姿 + 密集点云)
2. 使用 colmap 相机位姿 + mast3r-sfm 点云(需要坐标系对齐)

MASt3R-SfM 输出格式 (raw_reconstruction_result.pth):
- pts3d: List[np.ndarray], 每个元素形状为 (H, W, 3) - 每帧密集点云
- confs: List[np.ndarray], 每个元素形状为 (H, W) - 每帧置信度
- depths: List[np.ndarray], 每个元素形状为 (H, W) - 深度图
- poses: np.ndarray, (num_images, 4, 4) - world-to-cam 外参
- intrinsics: np.ndarray, (num_images, 3, 3) - 相机内参
- colors: List[np.ndarray], 每个元素形状为 (H, W, 3) - RGB图像
"""

import os
from typing import Any, Dict, List, Optional, Tuple
import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from .images import create_downsampled_image_folder
from .normalize import (
    align_principal_axes,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)


def _get_rel_paths(path_dir: str) -> List[str]:
    """Recursively get relative paths of files in a directory."""
    paths = []
    for dp, dn, fn in os.walk(path_dir):
        for f in fn:
            paths.append(os.path.relpath(os.path.join(dp, f), path_dir))
    return paths


def load_mast3r_reconstruction(recon_path: str) -> Dict:
    """
    加载 mast3r-sfm 重建结果(支持不同 numpy 版本)
    
    Args:
        recon_path: .pth 文件路径
        
    Returns:
        包含重建结果的字典, 所有 Tensor 已转换为 numpy array
    """
    import sys
    
    print(f"[load_mast3r_reconstruction] Loading from {recon_path}")
    
    # 处理 numpy 版本兼容性问题
    # numpy 2.x 使用 numpy._core, numpy 1.x 使用 numpy.core
    # 通过在 sys.modules 中添加别名来解决
    numpy_core_modules = [
        'numpy._core',
        'numpy._core.multiarray', 
        'numpy._core._multiarray_umath',
        'numpy._core.umath',
        'numpy._core._dtype',
        'numpy._core._dtype_ctypes',
        'numpy._core._internal',
        'numpy._core.numeric',
        'numpy._core.numerictypes',
        'numpy._core.getlimits',
        'numpy._core._methods',
        'numpy._core.fromnumeric',
        'numpy._core.shape_base',
        'numpy._core._ufunc_config',
        'numpy._core.records',
        'numpy._core.memmap',
        'numpy._core.function_base',
        'numpy._core.defchararray',
        'numpy._core.einsumfunc',
        'numpy._core._add_newdocs',
        'numpy._core._add_newdocs_scalars',
        'numpy._core._machar',
        'numpy._core._string_helpers',
        'numpy._core._type_aliases',
        'numpy._core.arrayprint',
        'numpy._core.overrides',
    ]
    
    # 检查是否需要兼容性处理(numpy < 2.0)
    numpy_version = tuple(map(int, np.__version__.split('.')[:2]))
    need_compat = numpy_version < (2, 0)
    
    added_modules = []
    if need_compat:
        # 为 numpy._core 模块创建别名指向 numpy.core
        for mod_name in numpy_core_modules:
            if mod_name not in sys.modules:
                core_name = mod_name.replace('numpy._core', 'numpy.core')
                if core_name in sys.modules:
                    sys.modules[mod_name] = sys.modules[core_name]
                    added_modules.append(mod_name)
                else:
                    # 尝试导入对应的 numpy.core 模块
                    try:
                        import importlib
                        core_mod = importlib.import_module(core_name)
                        sys.modules[mod_name] = core_mod
                        added_modules.append(mod_name)
                    except ImportError:
                        pass
    
    try:
        # 使用 weights_only=False 允许加载包含 numpy 数组的文件
        data = torch.load(recon_path, map_location='cpu', weights_only=False)
    except Exception as e:
        # 清理添加的模块
        for mod_name in added_modules:
            if mod_name in sys.modules:
                del sys.modules[mod_name]
        raise RuntimeError(f"Failed to load {recon_path}: {e}")
    
    # 将 PyTorch 张量转换为 NumPy 数组(参考 mast3r_vis.py)
    result = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.cpu().numpy()
        elif isinstance(value, list) and len(value) > 0:
            if isinstance(value[0], torch.Tensor):
                result[key] = [item.cpu().numpy() if isinstance(item, torch.Tensor) else item for item in value]
            else:
                result[key] = value
        else:
            result[key] = value
    
    # 打印加载的数据统计
    print(f"[load_mast3r_reconstruction] Loaded data keys: {list(result.keys())}")
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            print(f"  - {key}: numpy array {value.shape}, dtype={value.dtype}")
        elif isinstance(value, list):
            if len(value) > 0 and isinstance(value[0], np.ndarray):
                print(f"  - {key}: list of {len(value)} arrays, first shape={value[0].shape}")
            else:
                print(f"  - {key}: list of {len(value)} items")
        else:
            print(f"  - {key}: {type(value).__name__}")
    
    return result


def compute_sim3_alignment(
    src_points: np.ndarray,  # mast3r点云 [N, 3]
    src_poses: np.ndarray,   # mast3r相机位姿 (world-to-cam) [M, 4, 4]
    tgt_poses: np.ndarray,   # colmap相机位姿 (cam-to-world) [M, 4, 4]
) -> Tuple[np.ndarray, float]:
    """
    计算从 mast3r-sfm 坐标系到 colmap 坐标系的 Sim3 变换
    
    基于相机位置进行对齐: 
    - mast3r poses 是 world-to-cam
    - colmap poses 是 cam-to-world
    
    Returns:
        transform: 4x4 变换矩阵
        scale: 尺度因子
    """
    # 提取相机中心位置
    # mast3r: world-to-cam, 相机位置需要从逆矩阵获取
    mast3r_cam_centers = []
    for pose in src_poses:
        cam_to_world = np.linalg.inv(pose)
        mast3r_cam_centers.append(cam_to_world[:3, 3])
    mast3r_cam_centers = np.array(mast3r_cam_centers)  # [M, 3]
    
    # colmap: cam-to-world, 直接获取位移
    colmap_cam_centers = tgt_poses[:, :3, 3]  # [M, 3]
    
    # 使用 Procrustes 分析计算 Sim3 变换
    # 1. 计算质心
    src_centroid = np.mean(mast3r_cam_centers, axis=0)
    tgt_centroid = np.mean(colmap_cam_centers, axis=0)
    
    # 2. 去中心化
    src_centered = mast3r_cam_centers - src_centroid
    tgt_centered = colmap_cam_centers - tgt_centroid
    
    # 3. 计算尺度
    src_scale = np.sqrt(np.sum(src_centered ** 2) / len(src_centered))
    tgt_scale = np.sqrt(np.sum(tgt_centered ** 2) / len(tgt_centered))
    scale = tgt_scale / (src_scale + 1e-8)
    
    # 4. 归一化后计算旋转
    src_normalized = src_centered / (src_scale + 1e-8)
    tgt_normalized = tgt_centered / (tgt_scale + 1e-8)
    
    # SVD 分解求最优旋转
    H = src_normalized.T @ tgt_normalized
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    
    # 确保是正确的旋转(行列式为1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # 5. 计算平移
    t = tgt_centroid - scale * (R @ src_centroid)
    
    # 构建 4x4 变换矩阵
    transform = np.eye(4)
    transform[:3, :3] = scale * R
    transform[:3, 3] = t
    
    print(f"[Sim3 Alignment] Scale: {scale:.4f}")
    print(f"[Sim3 Alignment] Translation: {t}")
    
    # 验证对齐质量
    transformed_centers = (transform[:3, :3] @ mast3r_cam_centers.T + transform[:3, 3:4]).T
    alignment_error = np.mean(np.linalg.norm(transformed_centers - colmap_cam_centers, axis=1))
    print(f"[Sim3 Alignment] Mean camera alignment error: {alignment_error:.4f}")
    
    return transform, scale


def adaptive_voxel_downsample(
    points: np.ndarray,
    colors: np.ndarray,
    max_points: int,
    voxel_size: float = 0.02,
    sampling_ratio_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    自适应体素下采样: 密度越高的区域抽稀比例越大
    
    参考: mast3r-sfm/util_proj.py 中的 downsample_global_pointcloud()
    
    Args:
        points: 点云坐标 [N, 3]
        colors: 点云颜色 [N, 3]
        max_points: 最大点数
        voxel_size: 体素大小
        sampling_ratio_scale: 抽稀比例缩放因子, 值越大保留的点越少
        
    Returns:
        points: 下采样后的点云坐标
        colors: 下采样后的点云颜色
    """
    from scipy.spatial import cKDTree
    
    if len(points) <= max_points:
        return points, colors
    
    print(f"[Adaptive Voxel Downsample] Input: {len(points)} points, target: {max_points}")
    
    # 1. 计算每个点的局部密度
    print("[Adaptive Voxel Downsample] Computing point densities...")
    tree = cKDTree(points)
    k = min(30, len(points))  # 使用最近30个邻居估计密度
    distances, _ = tree.query(points, k=k)
    
    # 密度 = 1 / 平均距离
    avg_distances = np.mean(distances[:, 1:], axis=1)  # 排除自身
    densities = 1.0 / (avg_distances + 1e-10)
    
    # 归一化密度
    max_density = np.max(densities)
    if max_density > 0:
        densities = densities / max_density
    
    # 2. 构建体素到点的映射
    print("[Adaptive Voxel Downsample] Building voxel grid...")
    voxel_indices = np.floor(points / voxel_size).astype(np.int32)
    voxel_keys = [tuple(v) for v in voxel_indices]
    
    voxel_point_map = {}
    for idx, key in enumerate(voxel_keys):
        if key not in voxel_point_map:
            voxel_point_map[key] = []
        voxel_point_map[key].append(idx)
    
    # 3. 对每个体素进行自适应抽稀
    print("[Adaptive Voxel Downsample] Adaptive sampling per voxel...")
    selected_indices = []
    
    for voxel_key, point_indices in voxel_point_map.items():
        n_points = len(point_indices)
        
        if n_points <= 1:
            selected_indices.extend(point_indices)
            continue
        
        # 计算体素内点的平均密度
        voxel_density = np.mean(densities[point_indices])
        
        # 自适应采样率: 密度越高, 保留比例越小
        # keep_ratio = 1 / (density * scale + 1)
        keep_ratio = 1.0 / (voxel_density * sampling_ratio_scale + 1.0)
        keep_points = max(1, round(n_points * keep_ratio))
        
        # 随机选择
        if keep_points < n_points:
            chosen = np.random.choice(point_indices, size=keep_points, replace=False)
            selected_indices.extend(chosen)
        else:
            selected_indices.extend(point_indices)
    
    selected_indices = np.array(selected_indices)
    
    print(f"[Adaptive Voxel Downsample] Voxel selected points: {len(selected_indices)}")
    
    # 4. 如果仍然超过 max_points, 进行随机下采样
    if len(selected_indices) > max_points:
        final_indices = np.random.choice(selected_indices, max_points, replace=False)
    else:
        final_indices = selected_indices
    
    print(f"[Adaptive Voxel Downsample] Final selected points: {len(final_indices)} points")
    
    return points[final_indices], colors[final_indices]


def sample_dense_pointcloud(
    pts3d_list: List[np.ndarray],  # 每帧点云 [H, W, 3]
    confs_list: List[np.ndarray],  # 每帧置信度 [H, W]
    colors_list: List[np.ndarray],  # 每帧颜色 [H, W, 3]
    min_conf_thr: float = 1.5,
    max_points: int = 500_000,
    sample_type: str = "random",  # "random" or "adaptive"
    voxel_size: float = 0.02,
    sampling_ratio_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从 mast3r-sfm 密集点云中采样点
    
    Args:
        pts3d_list: 每帧密集点云列表
        confs_list: 每帧置信度列表
        colors_list: 每帧颜色列表
        min_conf_thr: 最小置信度阈值
        max_points: 最大点数
        sample_type: 采样类型 "random" 或 "adaptive"
        voxel_size: 自适应采样的体素大小
        sampling_ratio_scale: 自适应采样的抽稀比例缩放因子
        
    Returns:
        points: [N, 3] 点云坐标
        colors: [N, 3] RGB颜色 (0-255)
    """
    all_pts = []
    all_colors = []
    
    for pts3d, confs, colors in zip(pts3d_list, confs_list, colors_list):
        # 置信度过滤
        valid_mask = confs > min_conf_thr
        
        valid_pts = pts3d[valid_mask].reshape(-1, 3)
        valid_colors = colors[valid_mask].reshape(-1, 3)
        
        # 过滤无效点
        finite_mask = np.isfinite(valid_pts).all(axis=1)
        if finite_mask.sum() > 0:
            all_pts.append(valid_pts[finite_mask])
            all_colors.append(valid_colors[finite_mask])
    
    if len(all_pts) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    
    points = np.concatenate(all_pts, axis=0)
    colors = np.concatenate(all_colors, axis=0)
    
    total_before = len(points)
    
    # 下采样到 max_points
    if len(points) > max_points:
        if sample_type == "adaptive":
            # 自适应体素下采样
            points, colors = adaptive_voxel_downsample(
                points, colors, max_points,
                voxel_size=voxel_size,
                sampling_ratio_scale=sampling_ratio_scale,
            )
        else:
            # 随机下采样
            indices = np.random.choice(len(points), max_points, replace=False)
            points = points[indices]
            colors = colors[indices]
    
    # 颜色范围调整 (0-1 -> 0-255)
    if len(colors) > 0 and colors.max() <= 1.0:
        colors = (colors * 255).astype(np.uint8)
    
    print(f"[Sample Points] Sampled {len(points)} points from {total_before} valid points (sample_type={sample_type})")
    
    return points.astype(np.float32), colors


class Mast3rSfmParser:
    """
    MASt3R-SfM 数据加载器
    
    支持两种模式: 
    1. use_colmap_poses=False: 完全使用 mast3r-sfm 的结果
    2. use_colmap_poses=True: 使用 colmap 相机位姿 + mast3r-sfm 点云(自动对齐)
    """
    
    def __init__(
        self,
        data_dir: str,
        mast3r_recon_path: str,
        factor: int = 1,
        normalize: bool = False,
        test_every: int = 8,
        use_colmap_poses: bool = True,
        min_conf_thr: float = 1.5,
        max_points: int = 500_000,
        sample_type: str = "random",
        voxel_size: float = 0.02,
        sampling_ratio_scale: float = 1.0,
    ):
        """
        Args:
            data_dir: 数据集根目录(包含 images 文件夹)
            mast3r_recon_path: mast3r-sfm 重建结果 .pth 文件路径
            factor: 图像下采样因子
            normalize: 是否归一化世界坐标
            test_every: 每 N 张图像作为测试集
            use_colmap_poses: 是否使用 colmap 相机位姿(需要已有 colmap 结果)
            min_conf_thr: 点云采样的最小置信度阈值
            max_points: 最大点数
            sample_type: 采样类型 "random" 或 "adaptive"
            voxel_size: 自适应采样的体素大小
            sampling_ratio_scale: 自适应采样的抽稀比例缩放因子
        """
        self.data_dir = data_dir
        self.factor = factor
        self.normalize = normalize
        self.test_every = test_every
        self.use_colmap_poses = use_colmap_poses
        
        # 加载 mast3r-sfm 重建结果
        print(f"[Mast3rSfmParser] Loading mast3r-sfm reconstruction from {mast3r_recon_path}")
        mast3r_data = load_mast3r_reconstruction(mast3r_recon_path)
        
        # 采样点云
        self.points, self.points_rgb = sample_dense_pointcloud(
            mast3r_data['pts3d'],
            mast3r_data['confs'],
            mast3r_data['colors'],
            min_conf_thr=min_conf_thr,
            max_points=max_points,
            sample_type=sample_type,
            voxel_size=voxel_size,
            sampling_ratio_scale=sampling_ratio_scale,
        )
        
        # 保存 mast3r_data 用于 Sim3 对齐
        self.mast3r_data = mast3r_data
        
        if use_colmap_poses:
            # 模式1: 使用 colmap 位姿, 需要对齐点云
            self._load_with_colmap_poses(mast3r_data)
        else:
            # 模式2: 完全使用 mast3r-sfm 结果
            self._load_mast3r_only(mast3r_data)
        
        # 加载图像路径
        self._setup_image_paths()
        
        # 归一化
        if normalize:
            self._normalize_scene()
        else:
            self.transform = np.eye(4)
        
        # 计算场景尺度
        camera_locations = self.camtoworlds[:, :3, 3]
        scene_center = np.mean(camera_locations, axis=0)
        dists = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale = np.max(dists)
        
        # 点云误差(mast3r 没有这个, 用默认值)
        self.points_err = np.ones(len(self.points), dtype=np.float32)
        
        # 没有 SAM mask
        self.sam_mask_files = None
        
        print(f"[Mast3rSfmParser] Loaded {len(self.image_names)} images, {len(self.points)} points")
        print(f"[Mast3rSfmParser] Scene scale: {self.scene_scale:.4f}")
    
    def _load_with_colmap_poses(self, mast3r_data: Dict):
        """使用 colmap 相机位姿, 对齐 mast3r 点云"""
        from lego.data.pycolmap_compat import SceneManager
        
        colmap_dir = os.path.join(self.data_dir, "sparse/0/")
        if not os.path.exists(colmap_dir):
            colmap_dir = os.path.join(self.data_dir, "sparse")
        
        assert os.path.exists(colmap_dir), f"COLMAP directory {colmap_dir} does not exist"
        
        # 加载 colmap 数据
        manager = SceneManager(colmap_dir)
        manager.load_cameras()
        manager.load_images()
        
        imdata = manager.images
        w2c_mats = []
        camera_ids = []
        Ks_dict = dict()
        params_dict = dict()
        imsize_dict = dict()
        mask_dict = dict()
        bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
        
        for k in imdata:
            im = imdata[k]
            rot = im.R()
            trans = im.tvec.reshape(3, 1)
            w2c = np.concatenate([np.concatenate([rot, trans], 1), bottom], axis=0)
            w2c_mats.append(w2c)
            
            camera_id = im.camera_id
            camera_ids.append(camera_id)
            
            cam = manager.cameras[camera_id]
            fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            K[:2, :] /= self.factor
            Ks_dict[camera_id] = K
            
            type_ = cam.camera_type
            if type_ == 0 or type_ == "SIMPLE_PINHOLE":
                params = np.empty(0, dtype=np.float32)
            elif type_ == 1 or type_ == "PINHOLE":
                params = np.empty(0, dtype=np.float32)
            elif type_ == 2 or type_ == "SIMPLE_RADIAL":
                params = np.array([cam.k1, 0.0, 0.0, 0.0], dtype=np.float32)
            elif type_ == 3 or type_ == "RADIAL":
                params = np.array([cam.k1, cam.k2, 0.0, 0.0], dtype=np.float32)
            elif type_ == 4 or type_ == "OPENCV":
                params = np.array([cam.k1, cam.k2, cam.p1, cam.p2], dtype=np.float32)
            else:
                params = np.empty(0, dtype=np.float32)
            
            params_dict[camera_id] = params
            imsize_dict[camera_id] = (cam.width // self.factor, cam.height // self.factor)
            mask_dict[camera_id] = None
        
        w2c_mats = np.stack(w2c_mats, axis=0)
        colmap_camtoworlds = np.linalg.inv(w2c_mats)
        
        # 图像名称排序
        image_names = [imdata[k].name for k in imdata]
        inds = np.argsort(image_names)
        image_names = [image_names[i] for i in inds]
        colmap_camtoworlds = colmap_camtoworlds[inds]
        camera_ids = [camera_ids[i] for i in inds]
        
        # 计算 Sim3 对齐
        mast3r_poses = mast3r_data['poses']  # world-to-cam
        
        # 确保图像数量匹配
        assert len(mast3r_poses) == len(colmap_camtoworlds), \
            f"Number of images mismatch: mast3r {len(mast3r_poses)} vs colmap {len(colmap_camtoworlds)}"
        
        transform, scale = compute_sim3_alignment(
            self.points,
            mast3r_poses,
            colmap_camtoworlds
        )
        
        # 变换点云到 colmap 坐标系
        points_homo = np.concatenate([self.points, np.ones((len(self.points), 1))], axis=1)
        self.points = (transform @ points_homo.T).T[:, :3]
        
        self.camtoworlds = colmap_camtoworlds
        self.image_names = image_names
        self.camera_ids = camera_ids
        self.Ks_dict = Ks_dict
        self.params_dict = params_dict
        self.imsize_dict = imsize_dict
        self.mask_dict = mask_dict
        
        # undistortion maps (与 colmap.py 相同)
        self.mapx_dict = dict()
        self.mapy_dict = dict()
        self.roi_undist_dict = dict()
        
        for camera_id in self.params_dict.keys():
            params = self.params_dict[camera_id]
            if len(params) == 0:
                continue
            K = self.Ks_dict[camera_id]
            width, height = self.imsize_dict[camera_id]
            
            K_undist, roi_undist = cv2.getOptimalNewCameraMatrix(
                K, params, (width, height), 0
            )
            mapx, mapy = cv2.initUndistortRectifyMap(
                K, params, None, K_undist, (width, height), cv2.CV_32FC1
            )
            
            self.mapx_dict[camera_id] = mapx
            self.mapy_dict[camera_id] = mapy
            self.Ks_dict[camera_id] = K_undist
            self.roi_undist_dict[camera_id] = roi_undist
            self.imsize_dict[camera_id] = (roi_undist[2], roi_undist[3])
    
    def _load_mast3r_only(self, mast3r_data: Dict):
        """完全使用 mast3r-sfm 结果"""
        # mast3r poses 是 world-to-cam, 转换为 cam-to-world
        mast3r_w2c = mast3r_data['poses']  # [N, 4, 4]
        self.camtoworlds = np.array([np.linalg.inv(pose) for pose in mast3r_w2c])
        
        # 内参
        intrinsics = mast3r_data['intrinsics']  # [N, 3, 3]
        
        # 图像尺寸(从第一帧颜色图像获取)
        H, W = mast3r_data['colors'][0].shape[:2]
        
        # 创建虚拟 camera_id(所有图像使用相同相机)
        self.Ks_dict = {0: intrinsics[0] / self.factor}
        self.params_dict = {0: np.empty(0, dtype=np.float32)}
        self.imsize_dict = {0: (W // self.factor, H // self.factor)}
        self.mask_dict = {0: None}
        self.camera_ids = [0] * len(self.camtoworlds)
        
        # 图像名称(需要从目录中获取)
        self.image_names = None  # 稍后在 _setup_image_paths 中设置
        
        # 空的 undistortion maps
        self.mapx_dict = dict()
        self.mapy_dict = dict()
        self.roi_undist_dict = dict()
    
    def _setup_image_paths(self):
        """设置图像路径"""
        source_dir = os.path.join(self.data_dir, "images")
        if not os.path.isdir(source_dir):
            raise ValueError(f"Image folder {source_dir} does not exist.")
        if self.factor > 1:
            image_dir = os.path.join(self.data_dir, f"images_{self.factor}")
            image_dir = create_downsampled_image_folder(
                source_dir, image_dir, self.factor
            )
        else:
            image_dir = source_dir
        
        # 获取图像文件
        image_files = sorted(_get_rel_paths(image_dir))
        
        if self.image_names is None:
            # mast3r-only 模式, 从目录获取
            self.image_names = image_files
        else:
            source_files = sorted(_get_rel_paths(source_dir))
            source_to_image = dict(zip(source_files, image_files))
            self.image_names = [source_to_image[name] for name in self.image_names]
        
        self.image_paths = [os.path.join(image_dir, f) for f in self.image_names]
        
        # 检查实际图像尺寸
        actual_image = imageio.imread(self.image_paths[0])[..., :3]
        actual_height, actual_width = actual_image.shape[:2]
        colmap_width, colmap_height = self.imsize_dict[self.camera_ids[0]]
        s_height, s_width = actual_height / colmap_height, actual_width / colmap_width
        
        for camera_id, K in self.Ks_dict.items():
            K[0, :] *= s_width
            K[1, :] *= s_height
            self.Ks_dict[camera_id] = K
            width, height = self.imsize_dict[camera_id]
            self.imsize_dict[camera_id] = (int(width * s_width), int(height * s_height))
    
    def _normalize_scene(self):
        """归一化场景"""
        T1 = similarity_from_cameras(self.camtoworlds)
        self.camtoworlds = transform_cameras(T1, self.camtoworlds)
        self.points = transform_points(T1, self.points)
        
        T2 = align_principal_axes(self.points)
        self.camtoworlds = transform_cameras(T2, self.camtoworlds)
        self.points = transform_points(T2, self.points)
        
        self.transform = T2 @ T1


class Mast3rSfmDataset:
    """MASt3R-SfM 数据集类(与 colmap.Dataset 兼容)"""
    
    def __init__(
        self,
        parser: Mast3rSfmParser,
        split: str = "train",
        patch_size: Optional[int] = None,
        load_depths: bool = False,
        eval_mode: bool = True,
    ):
        self.parser = parser
        self.split = split
        self.patch_size = patch_size
        self.load_depths = load_depths
        self.eval_mode = eval_mode
        
        indices = np.arange(len(self.parser.image_names))
        
        if eval_mode:
            if split == "train":
                self.indices = indices[indices % self.parser.test_every != 0]
            else:
                self.indices = indices[indices % self.parser.test_every == 0]
        else:
            if split == "train":
                self.indices = indices
            else:
                self.indices = indices[indices % self.parser.test_every == 0]
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, item: int) -> Dict[str, Any]:
        index = self.indices[item]
        image = imageio.imread(self.parser.image_paths[index])[..., :3]
        camera_id = self.parser.camera_ids[index]
        K = self.parser.Ks_dict[camera_id].copy()
        params = self.parser.params_dict[camera_id]
        camtoworlds = self.parser.camtoworlds[index]
        mask = self.parser.mask_dict[camera_id]
        
        if len(params) > 0:
            mapx, mapy = (
                self.parser.mapx_dict[camera_id],
                self.parser.mapy_dict[camera_id],
            )
            image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
            x, y, w, h = self.parser.roi_undist_dict[camera_id]
            image = image[y : y + h, x : x + w]
        
        if self.patch_size is not None:
            h, w = image.shape[:2]
            x = np.random.randint(0, max(w - self.patch_size, 1))
            y = np.random.randint(0, max(h - self.patch_size, 1))
            image = image[y : y + self.patch_size, x : x + self.patch_size]
            K[0, 2] -= x
            K[1, 2] -= y
        
        data = {
            "K": torch.from_numpy(K).float(),
            "camtoworld": torch.from_numpy(camtoworlds).float(),
            "image": torch.from_numpy(image).float(),
            "image_id": item,
        }
        
        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()
        
        if self.load_depths:
            # 将点云投影到图像平面获取深度
            # 使用采样后的全局点云
            worldtocams = np.linalg.inv(camtoworlds)
            points_world = self.parser.points  # [N, 3]
            
            # 变换到相机坐标系
            points_cam = (worldtocams[:3, :3] @ points_world.T + worldtocams[:3, 3:4]).T  # [N, 3]
            
            # 投影到图像平面
            points_proj = (K @ points_cam.T).T  # [N, 3]
            points_2d = points_proj[:, :2] / (points_proj[:, 2:3] + 1e-8)  # [N, 2]
            depths = points_cam[:, 2]  # [N,]
            
            # 过滤: 只保留在图像范围内且深度为正的点
            h, w = image.shape[:2]
            selector = (
                (points_2d[:, 0] >= 0)
                & (points_2d[:, 0] < w)
                & (points_2d[:, 1] >= 0)
                & (points_2d[:, 1] < h)
                & (depths > 0)
            )
            
            points_2d = points_2d[selector]
            depths = depths[selector]
            
            # 随机采样一部分点(避免点太多)
            max_depth_points = 10000
            if len(points_2d) > max_depth_points:
                sample_idx = np.random.choice(len(points_2d), max_depth_points, replace=False)
                points_2d = points_2d[sample_idx]
                depths = depths[sample_idx]
            
            data["points"] = torch.from_numpy(points_2d).float()
            data["depths"] = torch.from_numpy(depths).float()
        
        return data


