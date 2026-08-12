import argparse
import os
import time
import warnings
import numpy as np
import torch
from typing import Dict, Tuple, Optional
import hdbscan
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

from lego.levels import checkpoint_scene_levels, scene_level_to_index
from lego.scene_graph.artifacts import save_clustering_artifacts


warnings.filterwarnings(
    "ignore",
    message="'force_all_finite' was renamed to 'ensure_all_finite'.*",
    category=FutureWarning,
)


def load_checkpoint_data(ckpt_path: str, device: str = "cuda") -> Dict[str, torch.Tensor]:
    """
    读取训练后的checkpoint文件, 提取需要的数据
    
    Args:
        ckpt_path: checkpoint文件路径
        device: 计算设备
        
    Returns:
        Dict containing:
        - hiera_feat: [N, hiera_levels, hiera_feat_dim] 特征向量(例如 [N, 8, 8])
        - means: [N, 3] 点云坐标
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    
    print(f"Loading checkpoint from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    
    # 提取splats数据
    splats = ckpt.get("splats", {})
    
    required_keys = ["hiera_feat", "means"]
    for key in required_keys:
        if key not in splats:
            raise KeyError(f"Required key '{key}' not found in checkpoint")
    
    hiera_feat = splats["hiera_feat"]
    
    # 检查hiera_feat的维度
    if hiera_feat.dim() != 3:
        raise ValueError(f"Expected hiera_feat to have 3 dimensions [N, levels, feat_dim], got shape {hiera_feat.shape}")
    
    data = {
        "hiera_feat": hiera_feat,  # [N, hiera_levels, hiera_feat_dim]
        "means": splats["means"],  # [N, 3]
    }
    
    N, num_levels, feat_dim = hiera_feat.shape
    checkpoint_scene_levels(ckpt, num_levels)
    print("Loaded data shapes:")
    print(f"  hiera_feat: {data['hiera_feat'].shape} (N={N}, levels={num_levels}, feat_dim={feat_dim})")
    print(f"  means: {data['means'].shape}")
    
    return data


def sample_anchor_points(num_points: int, sample_ratio: float = 0.1, seed: int = 42) -> np.ndarray:
    """
    随机抽样anchor点索引
    
    Args:
        num_points: 总点数
        sample_ratio: 采样比例, 默认10%
        seed: 随机种子
        
    Returns:
        np.ndarray: anchor点的索引数组 [num_anchors]
    """
    np.random.seed(seed)
    num_anchors = max(1, int(num_points * sample_ratio))
    anchor_indices = np.random.choice(num_points, size=num_anchors, replace=False)
    
    print(f"Sampled {num_anchors} anchor points ({sample_ratio*100:.1f}%) from {num_points} total points")
    
    return anchor_indices


def remove_spatial_outliers(
    labels: np.ndarray,
    points: np.ndarray,
    k_neighbors: int = 5,
    distance_threshold: float = 0.3
) -> np.ndarray:
    """
    基于空间坐标去除杂点: 将与K近邻平均距离过大的点标记为噪声
    
    Args:
        labels: 聚类标签 [N], -1表示噪声点
        points: 3D点坐标 [N, 3]
        k_neighbors: K近邻数量, 默认5
        distance_threshold: 距离阈值, 默认0.3
        
    Returns:
        清理后的标签 [N]
    """
    cleaned_labels = labels.copy()
    
    # 获取所有非噪声点
    non_noise_mask = labels >= 0
    if non_noise_mask.sum() < k_neighbors:
        return cleaned_labels
    
    # 对每个簇分别处理
    unique_labels = np.unique(labels[non_noise_mask])
    
    total_removed = 0
    for cluster_id in unique_labels:
        cluster_mask = (labels == cluster_id)
        cluster_indices = np.where(cluster_mask)[0]
        cluster_points = points[cluster_indices]
        
        if len(cluster_points) < k_neighbors:
            continue
        
        # 构建KNN模型
        nbrs = NearestNeighbors(
            n_neighbors=min(k_neighbors + 1, len(cluster_points)), algorithm='auto'
        )
        nbrs.fit(cluster_points)
        
        # 计算每个点到K近邻的平均距离
        distances, _ = nbrs.kneighbors(cluster_points)
        # 排除自己(第一个邻居), 计算剩余K个邻居的平均距离
        mean_distances = distances[:, 1:].mean(axis=1)
        
        # 找出距离过大的点
        outlier_mask = mean_distances > distance_threshold
        outlier_local_indices = np.where(outlier_mask)[0]
        outlier_global_indices = cluster_indices[outlier_local_indices]
        
        # 标记为噪声
        cleaned_labels[outlier_global_indices] = -1
        total_removed += len(outlier_global_indices)
        
    if total_removed > 0:
        print(f"  Total outliers removed: {total_removed}")
    
    return cleaned_labels


def filter_small_clusters(
    labels: np.ndarray,
    point_thres: int = 1000
) -> np.ndarray:
    """
    过滤掉点数少于阈值的小簇, 将其标记为噪声点
    
    Args:
        labels: 聚类标签 [N], -1表示噪声点
        point_thres: 最小点数阈值, 默认1000
        
    Returns:
        过滤后的标签 [N]
    """
    if point_thres <= 0:
        return labels
    
    filtered_labels = labels.copy()
    
    # 获取所有非噪声簇
    unique_labels = np.unique(labels[labels >= 0])
    
    removed_clusters = 0
    removed_points = 0
    
    for cluster_id in unique_labels:
        cluster_mask = (labels == cluster_id)
        cluster_size = np.sum(cluster_mask)
        
        if cluster_size < point_thres:
            # 将该簇的所有点标记为噪声
            filtered_labels[cluster_mask] = -1
            removed_clusters += 1
            removed_points += cluster_size
    
    if removed_clusters > 0:
        print(f"  Filtered {removed_clusters} small clusters ({removed_points} points) with < {point_thres} points")
    
    return filtered_labels


def propagate_labels_via_knn(
    source_indices: np.ndarray,
    source_labels: np.ndarray,
    source_features: np.ndarray,
    target_features: np.ndarray,
    num_total_points: int
) -> np.ndarray:
    """
    使用KNN将标签从源点传播到目标点
    
    该函数用于两种场景:
    1. 第一次聚类: 从采样的anchor点传播标签到所有点
    2. 后续聚类: 从簇内聚类结果的非噪声点传播标签到簇内所有点
    
    Args:
        source_indices: 源点的索引 [N_source], 在全局点云中的索引
        source_labels: 源点的标签 [N_source], 包含噪声点(-1)
        source_features: 源点的特征 [N_source, F]
        target_features: 目标点的特征 [N_target, F], 需要被分配标签的点
        num_total_points: 总点数(用于初始化结果数组)
        
    Returns:
        所有点的标签 [num_total_points], 未被传播的点标记为-1
    """
    # 只考虑非噪声的源点
    valid_mask = source_labels >= 0
    valid_source_indices = source_indices[valid_mask]
    valid_source_labels = source_labels[valid_mask]
    valid_source_features = source_features[valid_mask]
    
    # 初始化所有点为噪声
    all_labels = np.full(num_total_points, -1, dtype=np.int32)
    
    if len(valid_source_indices) > 0:
        # 构建KNN模型(只用非噪声的源点)
        nbrs = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(
            valid_source_features
        )
        distances, indices = nbrs.kneighbors(target_features)
        
        # 分配标签
        all_labels = valid_source_labels[indices.flatten()]
    
    return all_labels


def extract_level_features(
    hiera_feat: torch.Tensor, 
    level_index: int,
    use_pca: bool = False,
    pca_dim: int = 8,
    pca_model: Optional[PCA] = None,
    if_norm: bool = False
) -> Tuple[torch.Tensor, Optional[PCA]]:
    """
    从多级特征中提取指定level的特征, 可选地进行PCA降维和L2归一化
    
    Args:
        hiera_feat: [N, hiera_levels, hiera_feat_dim] 特征向量
        level_index: 0-based tensor index; public scene levels are 1-based
        use_pca: 是否使用PCA降维(默认False)
        pca_dim: PCA降维后的维度(默认8)
        pca_model: 已训练的PCA模型(用于后续level, 默认None)
        if_norm: 是否对特征进行L2归一化, 使每个特征长度=1(默认False)
        
    Returns:
        Tuple[torch.Tensor, Optional[PCA]]: 
            - [N, F'] 提取后(可能降维和归一化)的特征
            - PCA模型(如果use_pca为True)
    """
    N, num_levels, feat_dim = hiera_feat.shape
    
    if level_index < 0 or level_index >= num_levels:
        raise ValueError(f"Level index {level_index} exceeds available levels ({num_levels})")
    
    # 直接提取指定level的特征
    level_features = hiera_feat[:, level_index, :]  # [N, feat_dim]
    
    # PCA降维(如果启用)
    if use_pca:
        device = level_features.device
        level_features_np = level_features.cpu().numpy()
        
        if pca_model is None:
            # 第一次调用: 训练PCA模型
            actual_pca_dim = min(pca_dim, level_features.shape[1], level_features.shape[0])
            pca_model = PCA(n_components=actual_pca_dim)
            level_features_reduced = pca_model.fit_transform(level_features_np)
            print(f"  PCA: {level_features.shape[1]}D -> {actual_pca_dim}D (variance explained: {pca_model.explained_variance_ratio_.sum():.4f})")
        else:
            # 后续调用: 使用已有的PCA模型
            level_features_reduced = pca_model.transform(level_features_np)
        
        level_features = torch.from_numpy(level_features_reduced).to(device)
    
    # L2归一化(如果启用)
    if if_norm:
        level_features = torch.nn.functional.normalize(level_features, p=2, dim=1)
    
    return level_features


def spatial_smooth_labels(
    labels: np.ndarray,
    points: np.ndarray,
    k_neighbors: int = 5,
    ignore_noise: bool = True
) -> np.ndarray:
    """
    基于空间KNN对标签进行投票平滑
    
    Args:
        labels: [N] 点的标签
        points: [N, 3] 点的xyz坐标
        k_neighbors: KNN的邻居数量
        ignore_noise: 是否忽略噪声点(-1)的投票
        
    Returns:
        np.ndarray: [N] 平滑后的标签
    """
    print(f"  Spatial smoothing with k={k_neighbors} neighbors...")
    
    # 构建基于xyz的KNN
    nbrs = NearestNeighbors(n_neighbors=k_neighbors, algorithm='auto').fit(points)
    _, indices = nbrs.kneighbors(points)

    neighbor_labels = labels[indices]
    valid_rows = np.ones(len(labels), dtype=bool)
    if ignore_noise:
        valid = neighbor_labels >= 0
        valid_rows = valid.any(axis=1)
        sentinel_base = max(0, int(labels.max()) + 1)
        sentinels = sentinel_base + np.arange(k_neighbors, dtype=labels.dtype)
        neighbor_labels = np.where(valid, neighbor_labels, sentinels[None, :])

    # scipy.stats.mode preserves the reference implementation's smallest-label tie break.
    from scipy.stats import mode

    most_common = mode(neighbor_labels, axis=1, keepdims=False).mode
    changed = valid_rows & (most_common != labels)
    smoothed_labels = labels.copy()
    smoothed_labels[changed] = most_common[changed]
    num_changed = int(changed.sum())
    
    print(f"  Smoothed {num_changed}/{len(labels)} labels ({num_changed/len(labels)*100:.2f}%)")
    
    return smoothed_labels


def hierarchical_clustering(
    hiera_feat: torch.Tensor,
    means: torch.Tensor,
    end_level: Optional[int] = None,
    sample_ratio: float = 0.1,
    min_cluster_size: int = 10,
    min_samples: int = 5,
    use_spatial: bool = True,
    spatial_weight: float = 1,
    use_pca: bool = False,
    pca_dim: int = 8,
    use_umap: bool = True,
    umap_dim: int = 4,
    umap_n_neighbors: int = 15,
    umap_min_dist: float = 0.01,
    recursive_sample_limit: int = 100000,
    spatial_smooth: bool = True,
    smooth_k: int = 5,
    point_thres: int = 0,
    device: str = "cuda"
) -> Tuple[np.ndarray, Dict]:
    """
    实现多层次树状聚类
    
    Args:
        hiera_feat: [N, hiera_levels, hiera_feat_dim] 特征向量(例如 [N, 8, 8])
        means: [N, 3] 点云坐标
        end_level: 包含式场景结束层级；4表示聚类scene levels 1到4
        sample_ratio: 场景level 1(首个真实聚类层)的采样比例
        min_cluster_size: scene level 1 HDBSCAN的最小簇大小
        min_samples: scene level 1和递归层初始HDBSCAN的最小样本数
        use_spatial: 是否在聚类时使用xyz坐标辅助(默认True)
        spatial_weight: xyz坐标的权重(默认1.0)
        use_pca: 是否使用PCA降维(默认False)
        pca_dim: PCA降维后的维度(默认8)
        use_umap: 是否使用UMAP降维(默认True)
        umap_dim: UMAP降维后的维度(默认4)
        umap_n_neighbors: UMAP的n_neighbors参数(默认15)
        umap_min_dist: UMAP的min_dist参数(默认0.1)
        recursive_sample_limit: 递归父簇的确定性采样上限；0表示使用全部点
        spatial_smooth: 是否使用空间KNN平滑标签(默认True)
        smooth_k: 空间平滑的KNN邻居数(默认5)
        point_thres: 最小簇点数阈值, 小于该值的簇会被过滤(默认0, 不过滤)
        device: 计算设备
        
    Returns:
        Tuple containing:
        - np.ndarray: 标签矩阵 [N, num_levels], 每个元素为全局唯一的簇ID
        - Dict: 簇索引树, 节点使用1-based scene_level, root为scene_level 0
    """
    N, num_levels, feat_dim = hiera_feat.shape
    num_points = N
    
    scene_end_level = num_levels if end_level is None else end_level
    if scene_end_level < 1:
        raise ValueError(f"end_level must include at least scene level 1, got {scene_end_level}")
    if scene_end_level > num_levels:
        raise ValueError(
            f"end_level={scene_end_level} requires {scene_end_level} feature levels, "
            f"but the checkpoint contains {num_levels}"
        )
    print(f"\n{'='*60}")
    print("Starting Hierarchical Clustering")
    print(f"Total points: {num_points}")
    print(f"Scene levels to process: 1 to {scene_end_level} (inclusive)")
    print(f"{'='*60}\n")
    
    label_matrix = np.full((num_points, scene_end_level), -1, dtype=np.int32)
    
    # scene_level 0 is the unpartitioned scene root; levels 1..L are learned granularities.
    cluster_tree = {0: {'scene_level': 0, 'children': []}}
    global_id_counter = 1  # 全局簇ID计数器, 从1开始
    
    # 转换为numpy用于聚类
    points_np = means.cpu().numpy()
    
    scene_level = 1
    level_index = scene_level_to_index(scene_level, num_levels)
    print(f"\n--- Processing Scene Level {scene_level} (with sampling) ---")
    
    # 提取level特征 (可能包含PCA降维)
    level_features = extract_level_features(
        hiera_feat, level_index,
        use_pca=use_pca, pca_dim=pca_dim, pca_model=None
    )
    level_features_np = level_features.cpu().numpy()
    
    # 采样anchor点
    anchor_indices = sample_anchor_points(num_points, sample_ratio)
    anchor_features = level_features_np[anchor_indices]
    
    # 如果使用空间信息, 拼接xyz坐标
    if use_spatial:
        anchor_xyz = points_np[anchor_indices]
        # 归一化xyz到合适的范围(特征[0, 1]范围)
        xyz_max = anchor_xyz.max(axis=0)
        xyz_min = anchor_xyz.min(axis=0)
        anchor_xyz_normalized = (anchor_xyz - xyz_min) / (xyz_max - xyz_min)
        # 拼接特征和加权的xyz坐标
        anchor_features_combined = np.concatenate([
            anchor_features,
            anchor_xyz_normalized * spatial_weight
        ], axis=1)
        print(f"Using spatial features: feat_dim={anchor_features.shape[1]}, xyz_dim=3, total_dim={anchor_features_combined.shape[1]}")
    else:
        anchor_features_combined = anchor_features
    
    # 对anchor点聚类
    first_level_mcs = max(min_cluster_size, 20)
    print(
        f"Clustering {len(anchor_indices)} anchor points "
        f"(min_cluster_size={first_level_mcs})..."
    )
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=first_level_mcs,
        min_samples=min_samples,
        cluster_selection_method='eom',
        allow_single_cluster=False,
    )
    hdbscan_started = time.perf_counter()
    anchor_labels = clusterer.fit_predict(anchor_features_combined)
    print(f"Level-1 HDBSCAN completed in {time.perf_counter() - hdbscan_started:.1f}s")
    
    num_anchor_clusters = len(np.unique(anchor_labels[anchor_labels >= 0]))
    print(f"Found {num_anchor_clusters} clusters in anchor points")
    
    # 使用最近邻法将标签传播到所有点
    print(f"Propagating labels to all {num_points} points...")
    if num_anchor_clusters > 0:
        xyz_max = points_np.max(axis=0)
        xyz_min = points_np.min(axis=0)
        all_xyz_normalized = (points_np - xyz_min) / (xyz_max - xyz_min)
        all_features_combined = np.concatenate([
            level_features_np,
            all_xyz_normalized * spatial_weight
        ], axis=1)
        anchor_features_for_knn = all_features_combined[anchor_indices]
        # 使用封装的KNN传播函数
        all_labels = propagate_labels_via_knn(
            source_indices=anchor_indices,
            source_labels=anchor_labels,
            source_features=anchor_features_for_knn,
            target_features=all_features_combined,
            num_total_points=num_points
        )
    else:
        # 没有找到簇, 所有点标记为噪声
        all_labels = np.full(num_points, -1, dtype=np.int32)
    
    # 空间平滑(如果启用)
    if spatial_smooth and num_anchor_clusters > 0:
        all_labels = spatial_smooth_labels(all_labels, points_np, k_neighbors=smooth_k, ignore_noise=True)
    
    # 🆕 去除空间杂点
    print("  Removing spatial outliers...")
    all_labels = remove_spatial_outliers(all_labels, points_np, k_neighbors=20, distance_threshold=0.3)
    
    # 🆕 过滤小簇
    if point_thres > 0:
        print(f"  Filtering small clusters (< {point_thres} points)...")
        all_labels = filter_small_clusters(all_labels, point_thres=point_thres)
    
    # Assign global IDs to the first meaningful scene-level clusters.
    anchor_local_labels = np.unique(all_labels[all_labels >= 0])
    all_labels_global = np.full(num_points, -1, dtype=np.int32)
    
    for local_label in anchor_local_labels:
        global_id = global_id_counter
        global_id_counter += 1
        
        # 更新簇索引树: 根节点的子节点
        cluster_tree[0]['children'].append(global_id)
        cluster_tree[global_id] = {'scene_level': scene_level, 'children': []}
        
        # 转换标签为全局ID
        mask = (all_labels == local_label)
        all_labels_global[mask] = global_id
    
    # 保存到标签矩阵
    label_matrix[:, 0] = all_labels_global
    
    print(f"Scene Level {scene_level} clustering complete:")
    print(f"  Total clusters: {len(anchor_local_labels)}")
    print(f"  Noise points: {np.sum(all_labels_global == -1)}")
    print(f"  Global ID range: 1 to {global_id_counter - 1}")
    
    # 后续level: 对每个簇独立聚类
    for scene_level in range(2, scene_end_level + 1):
        level_index = scene_level_to_index(scene_level, num_levels)
        print(f"\n--- Processing Scene Level {scene_level} (hierarchical split) ---")
        
        # 提取level特征
        level_features = extract_level_features(
            hiera_feat, level_index,
            use_pca=use_pca, pca_dim=pca_dim, pca_model=None
        )
        level_features_np = level_features.cpu().numpy()
        
        # 获取上一层的标签(从 label_matrix 读取)
        parent_labels = label_matrix[:, scene_level_to_index(scene_level - 1)]
        parent_clusters = np.unique(parent_labels[parent_labels >= 0])
        
        # 初始化当前层的标签
        current_labels_global = np.full(num_points, -1, dtype=np.int32)
        
        # 对每个父簇独立聚类(parent_cluster_id已经是全局ID)
        for parent_global_id in parent_clusters:
            parent_mask = (parent_labels == parent_global_id)
            parent_indices = np.where(parent_mask)[0]
            num_parent_points = len(parent_indices)
            
            print(f"  Clustering parent cluster {parent_global_id} ({num_parent_points} points)...")
            
            # 提取父簇的特征
            cluster_features = level_features_np[parent_indices]
            
            # 如果使用空间信息, 拼接xyz坐标
            if use_spatial:
                cluster_xyz = points_np[parent_indices]
                # 归一化xyz(使用父簇自己的统计量)
                xyz_max = cluster_xyz.max(axis=0)
                xyz_min = cluster_xyz.min(axis=0)
                cluster_xyz_normalized = (cluster_xyz - xyz_min) / (xyz_max - xyz_min)
                # 拼接特征和加权的xyz坐标
                cluster_features_combined = np.concatenate([
                    cluster_features,
                    cluster_xyz_normalized * spatial_weight
                ], axis=1)
            else:
                cluster_features_combined = cluster_features

            fit_local_indices = np.arange(num_parent_points)
            if 0 < recursive_sample_limit < num_parent_points:
                seed = 42 + scene_level * 1_000_003 + int(parent_global_id)
                rng = np.random.default_rng(seed)
                fit_local_indices = np.sort(
                    rng.choice(
                        num_parent_points,
                        size=recursive_sample_limit,
                        replace=False,
                    )
                )
                print(
                    f"    Sampling {len(fit_local_indices)}/{num_parent_points} "
                    "points for recursive UMAP/HDBSCAN"
                )
            fit_features_combined = cluster_features_combined[fit_local_indices]
            
            # UMAP降维(如果启用)
            if use_umap and fit_features_combined.shape[1] > umap_dim:
                print(f"    Applying UMAP: {fit_features_combined.shape[1]}D -> {umap_dim}D...")
                import umap
                umap_started = time.perf_counter()
                reducer = umap.UMAP(
                    n_components=umap_dim,
                    n_neighbors=min(umap_n_neighbors, len(fit_local_indices) - 1),
                    min_dist=umap_min_dist,
                    angular_rp_forest=True,
                    metric='cosine',
                    random_state=42,
                    n_jobs=1,
                )
                cluster_features_for_clustering = reducer.fit_transform(fit_features_combined)
                print(
                    "    UMAP embedding computed successfully "
                    f"in {time.perf_counter() - umap_started:.1f}s"
                )
            else:
                cluster_features_for_clustering = fit_features_combined
            
            # 聚类(动态调整min_cluster_size, 直到子簇数量<=100)
            current_min_cluster_size = max(30, min(100, num_parent_points // 4))
            current_min_samples = min_samples
            max_cluster_size = max(1000, min(1000, num_parent_points // 2))  # 设置上限, 避免无限增长
            
            while current_min_cluster_size <= max_cluster_size:
                hdbscan_started = time.perf_counter()
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=current_min_cluster_size,
                    min_samples=current_min_samples,
                    cluster_selection_method='eom',
                    allow_single_cluster=True,  # 允许不分裂(保持为一个簇)
                )
                sub_labels = clusterer.fit_predict(cluster_features_for_clustering)
                
                # 统计子簇数量
                num_sub_clusters = len(np.unique(sub_labels[sub_labels >= 0]))
                num_noise = np.sum(sub_labels == -1)
                
                print(
                    f"    [min_cluster_size={current_min_cluster_size}] Found "
                    f"{num_sub_clusters} sub-clusters, {num_noise} noise points "
                    f"in {time.perf_counter() - hdbscan_started:.1f}s"
                )
                
                # 如果子簇数量<=100, 分割成功, 跳出循环
                if num_sub_clusters <= 10 * scene_level:
                    print(f"    Success: Clustering succeeded with {num_sub_clusters} sub-clusters")
                    break
                
                # 否则, 翻倍min_cluster_size重试
                print(
                    f"    Retry: Too many sub-clusters ({num_sub_clusters} > "
                    f"{10 * scene_level}), increasing min_cluster_size..."
                )
                current_min_cluster_size *= 2
                current_min_samples *= 2
            
            # 如果达到上限仍未成功, 使用最后一次结果
            if current_min_cluster_size > max_cluster_size:
                print(f"    Warning: Reached max_cluster_size={max_cluster_size}, using last result with {num_sub_clusters} sub-clusters")
            
            # Propagate HDBSCAN labels to noise points and unsampled parent points.
            if num_sub_clusters > 0 and num_noise > 0:
                if len(fit_local_indices) < num_parent_points:
                    propagation_features = cluster_features_combined
                else:
                    cluster_xyz = points_np[parent_indices]
                    xyz_max = cluster_xyz.max(axis=0)
                    xyz_min = cluster_xyz.min(axis=0)
                    cluster_xyz_normalized = (cluster_xyz - xyz_min) / (
                        xyz_max - xyz_min + 1e-8
                    )
                    propagation_features = np.concatenate(
                        [
                            cluster_features_for_clustering,
                            cluster_xyz_normalized * spatial_weight,
                        ],
                        axis=1,
                    )

                # 使用KNN传播标签
                sub_labels_propagated = propagate_labels_via_knn(
                    source_indices=fit_local_indices,
                    source_labels=sub_labels,  # 簇内聚类标签
                    source_features=propagation_features[fit_local_indices],
                    target_features=propagation_features,  # 目标是簇内所有点
                    num_total_points=len(parent_indices)  # 簇内点数
                )
                
                # 更新子标签(用传播后的标签替换原标签)
                sub_labels = sub_labels_propagated
                
                # 重新统计
                num_noise_after = np.sum(sub_labels == -1)
                print(f"    After KNN propagation: {num_noise_after} noise points (reduced from {num_noise})")
            elif len(fit_local_indices) < num_parent_points and num_sub_clusters > 0:
                sub_labels = propagate_labels_via_knn(
                    source_indices=fit_local_indices,
                    source_labels=sub_labels,
                    source_features=cluster_features_combined[fit_local_indices],
                    target_features=cluster_features_combined,
                    num_total_points=len(parent_indices),
                )
                print("    Propagated sampled cluster labels to all parent points")
            
            # 🆕 去除空间杂点
            if num_sub_clusters > 0:
                print("    Removing spatial outliers from sub-clusters...")
                # 将局部标签映射回全局坐标进行杂点检测
                cluster_xyz = points_np[parent_indices]
                sub_labels = remove_spatial_outliers(sub_labels, cluster_xyz, k_neighbors=5, distance_threshold=0.3)
            
            # 🆕 过滤小簇
            if point_thres > 0 and num_sub_clusters > 0:
                print(f"    Filtering small sub-clusters (< {point_thres} points)...")
                sub_labels = filter_small_clusters(sub_labels, point_thres=point_thres)
            
            # 🆕 根据子簇数量决定分配策略
            unique_sub_labels = np.unique(sub_labels[sub_labels >= 0])
            num_sub_clusters = len(unique_sub_labels)
            
            if num_sub_clusters == 0:
                # 全是噪声, 父簇的所有点标记为噪声
                pass
            elif num_sub_clusters == 1:
                # 只有1个子簇, 复用父簇的全局ID(不分配新ID)
                current_labels_global[parent_indices] = parent_global_id
                # 不修改cluster_tree(该父节点在此层没有子节点)
                print(f"    -> Reusing parent ID {parent_global_id} (single sub-cluster, no split)")
            else:
                # 多个子簇, 分配新的全局ID
                for sub_label in unique_sub_labels:
                    new_global_id = global_id_counter
                    global_id_counter += 1
                    
                    # 更新簇索引树
                    cluster_tree[parent_global_id]['children'].append(new_global_id)
                    cluster_tree[new_global_id] = {
                        'scene_level': scene_level,
                        'children': [],
                    }
                    
                    # 更新标签
                    sub_mask = (sub_labels == sub_label)
                    global_indices = parent_indices[sub_mask]
                    current_labels_global[global_indices] = new_global_id
                
                print(f"    -> Split into {num_sub_clusters} sub-clusters (IDs: {global_id_counter - num_sub_clusters} to {global_id_counter - 1})")
            
            # 噪声点保持为-1(如果KNN传播后仍有噪声)
        
        # 保存到标签矩阵
        label_matrix[:, level_index] = current_labels_global
        
        print(f"Scene Level {scene_level} clustering complete:")
        print(f"  Total unique clusters: {len(np.unique(current_labels_global[current_labels_global >= 0]))}")
        print(f"  Noise points: {np.sum(current_labels_global == -1)}")
        print(f"  Global ID counter: {global_id_counter}")
        
    print(f"\n{'='*60}")
    print("Hierarchical Clustering Complete")
    print(f"Total global cluster IDs assigned: {global_id_counter - 1}")
    print(f"{'='*60}\n")
    
    return label_matrix, cluster_tree


def main():
    parser = argparse.ArgumentParser(description="Hierarchical clustering for trained feature point cloud")
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to the checkpoint file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/360/bonsai/clustering",
        help="Directory for clustering artifacts"
    )
    parser.add_argument(
        "--end_level",
        type=int,
        default=5,
        help="Inclusive scene level to cluster through; clustering always starts at level 1"
    )
    parser.add_argument(
        "--sample_ratio",
        type=float,
        default=0.1,
        help="Sampling ratio for scene level 1 (default: 0.1 = 10%%)"
    )
    parser.add_argument(
        "--min_cluster_size",
        type=int,
        default=50,
        help="Minimum cluster size for HDBSCAN"
    )
    parser.add_argument(
        "--min_samples",
        type=int,
        default=5,
        help="Minimum samples for HDBSCAN"
    )
    parser.add_argument(
        "--no_spatial",
        action="store_true",
        help="Disable spatial (xyz) features for clustering"
    )
    parser.add_argument(
        "--spatial_weight",
        type=float,
        default=1,
        help="Weight for spatial (xyz) features (default: 1.0)"
    )
    parser.add_argument(
        "--use_pca",
        action="store_true",
        help="Use PCA for feature dimensionality reduction"
    )
    parser.add_argument(
        "--pca_dim",
        type=int,
        default=8,
        help="Target dimension for PCA (default: 8)"
    )
    parser.add_argument(
        "--use_umap",
        action="store_true",
        default=True,
        help="Use UMAP for dimensionality reduction before clustering (default: True)"
    )
    parser.add_argument(
        "--no_umap",
        action="store_true",
        help="Disable UMAP dimensionality reduction"
    )
    parser.add_argument(
        "--umap_dim",
        type=int,
        default=4,
        help="Target dimension for UMAP (default: 4)"
    )
    parser.add_argument(
        "--umap_n_neighbors",
        type=int,
        default=15,
        help="UMAP n_neighbors parameter (default: 15)"
    )
    parser.add_argument(
        "--umap_min_dist",
        type=float,
        default=0.01,
        help="UMAP min_dist parameter (default: 0.01)"
    )
    parser.add_argument(
        "--recursive_sample_limit",
        type=int,
        default=100000,
        help="Maximum points per recursive UMAP/HDBSCAN fit; 0 uses all points",
    )
    parser.add_argument(
        "--no_spatial_smooth",
        action="store_true",
        help="Disable spatial KNN smoothing of labels"
    )
    parser.add_argument(
        "--smooth_k",
        type=int,
        default=5,
        help="Number of neighbors for spatial smoothing (default: 5)"
    )
    parser.add_argument(
        "--point_thres",
        type=int,
        default=0,
        help="Minimum cluster size threshold; clusters with fewer points will be filtered (default: 0, no filtering)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Computation device (cuda or cpu)"
    )
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载数据
    data = load_checkpoint_data(args.ckpt, device=args.device)
    
    # 执行层次聚类
    label_matrix, cluster_tree = hierarchical_clustering(
        hiera_feat=data["hiera_feat"],
        means=data["means"],
        end_level=args.end_level,
        sample_ratio=args.sample_ratio,
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        use_spatial=not args.no_spatial,
        spatial_weight=args.spatial_weight,
        use_pca=args.use_pca,
        pca_dim=args.pca_dim,
        use_umap=not args.no_umap,
        umap_dim=args.umap_dim,
        umap_n_neighbors=args.umap_n_neighbors,
        umap_min_dist=args.umap_min_dist,
        recursive_sample_limit=max(0, args.recursive_sample_limit),
        spatial_smooth=not args.no_spatial_smooth,
        smooth_k=args.smooth_k,
        point_thres=args.point_thres,
        device=args.device
    )
    
    # 保存标签矩阵和簇索引树
    print(f"\n{'='*60}")
    print("Saving Results")
    print(f"{'='*60}\n")
    
    artifacts = save_clustering_artifacts(args.output_dir, label_matrix, cluster_tree)
    print(f"Saved label matrix: {artifacts.label_matrix.shape}")
    print(f"Saved scene levels: {artifacts.scene_levels}")
    print(f"Saved tree nodes: {len(artifacts.cluster_tree)}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
