import os
import glob
import torch
from typing import List, Tuple, Dict


def load_sam_mask_files(sam_mask_dir: str, image_names: List[str]) -> Dict[str, Tuple[str, Dict]]:
    """
    读取SAM分割掩码文件路径
    
    Args:
        sam_mask_dir: SAM分割掩码根目录
        image_names: 图像名称列表, 用于匹配mask文件
    Returns:
        字典: image_name -> (mask_file_path, metadata)
    """
    print(f"Searching for SAM masks: {sam_mask_dir}")
    
    # 搜索所有npz文件
    npz_files = glob.glob(os.path.join(sam_mask_dir, "*_level.npz"))
    npz_files = sorted(npz_files)
    
    # 创建从图像名称到mask文件的映射
    mask_files_dict = {}
    
    for image_name in image_names:
        # 根据图像名称查找对应的mask文件
        image_base = os.path.splitext(image_name)[0]
        
        # 寻找匹配的npz文件
        matching_npz = None
        for npz_file in npz_files:
            npz_base = os.path.splitext(os.path.basename(npz_file))[0]

            if image_base in npz_base:
                matching_npz = npz_file
                break
        
        if matching_npz is None:
            print(f"Warning: no masks for image {image_name}")
            continue
            
        # 读取元数据
        
        mask_files_dict[image_name] = matching_npz
    
    print(f"Found {len(mask_files_dict)} SAM mask files")
    return mask_files_dict

def load_mask_bool_stack(file_path):
    """
    读取 CSR 稀疏矩阵格式的 mask 数据
    
    Args:
        file_path: npz 文件路径
        
    Returns:
        sparse_matrix: scipy.sparse.csr_matrix, 形状为 (N, H*W+4)
    """
    from scipy.sparse import load_npz
    
    # 加载稀疏矩阵
    sparse_matrix = load_npz(file_path)
    
    return sparse_matrix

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


def compute_hiera_feature_loss(
    hiera_masks: torch.Tensor,
    rendered_features: torch.Tensor,
    selected_scene_levels: torch.Tensor,
    device: str = "cuda",
    n: int = 1000,
    batch_size: int = 2000,
    sample_mode: str="random",
    compute_hard_pair: bool = False,
    enable_reweight: bool = True,
    compute_l2_loss: bool = False
) -> Dict[str, torch.Tensor]:
    """
    计算分层特征渲染的loss(分batch优化版本)
    
    Args:
        hiera_masks: mask tensor, 形状为 (N, H*W+4), 每行代表一个mask, 最后4位为二进制的level(1-8)
        mask按照scene level从小到大排列(1-max_scene_level_cur_frame)
        rendered_features: 渲染得到的特征, 形状为 (1, H, W, F), F为特征维度(k*hiera_feat_dim, 通常32)
        selected_scene_levels: 当前渲染使用的1-based scene levels
        device: 计算设备
        n: 总sampled像素数量(会被分成多个batch)
        batch_size: 每个batch的像素数量, 默认2000
        sample_mode: sampled模式
            - "random": 完全随机sampled
            - "small_mask_priority": 优先sampled小mask的像素
            - "batch_mix": Batch混合sampled(first halfbatch为random, second halfbatch为small_mask_priority)
            - "sample_mix": Sample混合sampled(两种sampled混合后随机打乱, 每个batch均匀混杂)
            - "auto": 智能sampled(优先sampled覆盖率高的像素)
        compute_hard_pair: 是否计算hard pair
        enable_reweight: 是否启用pixel-reweight功能
        compute_l2_loss: 是否计算L2距离损失(实验性功能)
        
    Returns:
        Dict[str, torch.Tensor]: {
            'contrastive_loss': 对比损失,
            'rfn_loss': 渲染特征范数正则化损失,
            'l2_loss': L2距离损失 (仅当compute_l2_loss=True时)
        }
    
    Note:
        sampled的n个像素会被分成 ceil(n/batch_size) batches, 
        每个batch独立计算loss后累加, 避免显存爆炸。
        
        混合sampled模式说明:
        - batch_mix: first half部分batch使用randomsampled, second half部分batch使用small_mask_prioritysampled
          适合需要阶段性训练策略的场景
        - sample_mix: 两种sampled方式的结果混合并打乱, 每个batch都包含两种sampled的像素
          适合需要每个batch都兼顾大小mask的场景
    """
    # 确保在正确的设备上并处理batch维度
    masks_dense = hiera_masks.float().to(device)  # [batch_size, N, H*W+4] or [N, H*W+4]
    
    # 如果有batch维度(通常batch_size=1), 则去掉它
    if len(masks_dense.shape) == 3:
        masks_dense = masks_dense.squeeze(0)  # [N, H*W+4]
    
    assert len(masks_dense.shape) == 2, f"masks_dense shape should be 2D after processing, got shape: {masks_dense.shape}"
    
    H, W, F = rendered_features.shape[1], rendered_features.shape[2], rendered_features.shape[3]
    N, total_size = masks_dense.shape
    assert total_size == H * W + 4, "masks_dense shape is not correct"
    HW = H * W
    
    # 分离mask和level信息
    pixel_masks = masks_dense[:, :HW]  # [N, H*W]
    level_bits = masks_dense[:, HW:HW+4]  # [N, 4]
    
    # 解码level(从二进制位转换为十进制)
    level_weights = torch.tensor([1, 2, 4, 8], device=device).float()
    levels = torch.sum(level_bits * level_weights, dim=1).long()  # [N]
    
    # 预计算mask面积信息用于pixel-reweight
    mask_areas = torch.sum(pixel_masks, dim=1).float()  # [N] 每个mask的面积(像素数)
    
    if not isinstance(selected_scene_levels, torch.Tensor):
        selected_scene_levels = torch.tensor(selected_scene_levels, device=device)
    
    k_actual = len(selected_scene_levels)
    
    if k_actual == 0:
        return {
            'contrastive_loss': torch.tensor(0.0, device=device, requires_grad=True),
            'rfn_loss': torch.tensor(0.0, device=device, requires_grad=True),
            'l2_loss': torch.tensor(0.0, device=device, requires_grad=True)
        }
    
    # Reshape rendered_features for easier indexing
    rendered_features_flat = rendered_features.squeeze(0).view(HW, F)  # [H*W, F]
    
    # 计算每个level的特征维度(F = k_actual * feat_dim_per_level)
    feat_dim_per_level = F // k_actual
    
    # 优化1: 计算渲染特征范数正则化损失(在正则化前计算)
    # 注意: 应该对每个level的特征分别计算范数, 而不是对拼接后的整体计算
    # Reshape to [H*W, k_actual, feat_dim_per_level] to compute norm per level
    rendered_features_reshaped = rendered_features_flat.view(HW, k_actual, feat_dim_per_level)  # [H*W, k, feat_dim]
    # Compute norm for each level: [H*W, k]
    rendered_feature_norms_per_level = rendered_features_reshaped.norm(dim=2, p=2)  # [H*W, k]
    # RFN loss: encourage each level's feature norm to be close to 1
    rendered_feature_norm_reg = ((1 - rendered_feature_norms_per_level) ** 2).mean()
    # 分batchsampled像素
    n_actual = min(n, HW)
    
    # 定义内部sampled函数
    def sample_random(num_samples: int) -> torch.Tensor:
        """随机sampled"""
        return torch.randperm(HW, device=device)[:num_samples]
    
    def sample_small_mask_priority(num_samples: int) -> torch.Tensor:
        """优先sampled小mask像素 - 向量化版本, 避免for循环"""
        # 向量化计算: 使用矩阵运算代替for循环
        # 计算每个mask的权重 (1/area)
        mask_weights = 1.0 / (mask_areas + 1e-6)  # [N]
        
        # 向量化计算像素权重: pixel_weights[j] = sum_i(mask[i,j] * weight[i])
        # 使用矩阵乘法: [HW] = [N].T @ [N, HW] -> [HW]
        pixel_weights = torch.mv(pixel_masks.T, mask_weights)  # [HW]
        
        # 基于权重进行sampled
        weight_sum = pixel_weights.sum()
        if weight_sum > 0:
            # 归一化权重
            pixel_weights = pixel_weights / weight_sum
            # 加权随机sampled
            return torch.multinomial(pixel_weights, num_samples, replacement=False)
        else:
            # fallback到随机sampled
            return torch.randperm(HW, device=device)[:num_samples]
    
    # 一次性sampled所有像素
    if sample_mode == "auto":  # 智能sampled: 优先sampled覆盖率高的像素
        # 计算每个像素被多少个mask覆盖
        pixel_coverage = torch.sum(pixel_masks, dim=0)  # [HW]
        # 找到覆盖率最高的像素进行sampled
        _, top_indices = torch.topk(pixel_coverage, k=min(n_actual*2, HW), largest=True)
        # 从top候选(2倍sampled数)中随机选择
        random_indices = torch.randperm(len(top_indices), device=device)[:n_actual]
        selected_pixels_all = top_indices[random_indices]
    elif sample_mode == "small_mask_priority":
        selected_pixels_all = sample_small_mask_priority(n_actual)
    elif sample_mode == "random":
        selected_pixels_all = sample_random(n_actual)
    elif sample_mode in ["batch_mix", "sample_mix"]:
        # 🎯 混合sampled: 一半random, 一半small_mask_priority
        n_random = n_actual // 2
        n_small_mask = n_actual - n_random  # 确保总数正确
        
        # 分别sampled
        random_samples = sample_random(n_random)
        small_mask_samples = sample_small_mask_priority(n_small_mask)
        
        # 拼接
        selected_pixels_all = torch.cat([random_samples, small_mask_samples], dim=0)
        
        # sample_mix模式下打乱, batch_mix保持顺序
        if sample_mode == "sample_mix":
            shuffle_indices = torch.randperm(len(selected_pixels_all), device=device)
            selected_pixels_all = selected_pixels_all[shuffle_indices]
    else:
        raise ValueError(f"Invalid sample mode: {sample_mode}. Valid modes: 'auto', 'random', 'small_mask_priority', 'batch_mix', 'sample_mix'")
    
    # 计算需要的batch数量
    num_batches = (n_actual + batch_size - 1) // batch_size
    
    # 分batch计算loss
    total_loss = torch.tensor(0.0, device=device, requires_grad=True)
    total_l2_loss = torch.tensor(0.0, device=device, requires_grad=True)
    total_pair_count = 0
    total_l2_pair_count = 0
    
    # 对每个batch进行独立计算
    for batch_idx in range(num_batches):
        # 计算当前batch的起止索引
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, n_actual)
        batch_selected_pixels = selected_pixels_all[batch_start:batch_end]
        batch_n = batch_end - batch_start
        
        # 提取当前batch的特征和masks
        batch_selected_features = rendered_features_flat[batch_selected_pixels]  # [batch_n, F]
        batch_selected_pixel_masks = pixel_masks[:, batch_selected_pixels]  # [N, batch_n]
        
        # 步骤1: 计算所有level的level_pixel_vectors和indicators
        all_level_pixel_vectors = []
        all_level_features = []
        all_indicators = []
        
        for level_index, scene_level in enumerate(selected_scene_levels):
            # 从渲染特征中提取当前level的特征
            start_idx = level_index * feat_dim_per_level
            end_idx = start_idx + feat_dim_per_level
            level_features = batch_selected_features[:, start_idx:end_idx]  # [batch_n, feat_dim_per_level]
            
            all_level_features.append(level_features)
            
            # 计算level-pixel-vector (优化版本)
            level_pixel_vectors = compute_level_pixel_vectors_optimized(
                batch_selected_pixel_masks, levels, scene_level, N, batch_n, device
            )
            all_level_pixel_vectors.append(level_pixel_vectors)
            
            # 计算当前level的indicators
            indicators = compute_indicators_for_level(level_pixel_vectors, batch_n, device)
            all_indicators.append(indicators)
        
        # 步骤2: 预计算余弦相似度用于增强sampled
        if len(all_indicators) > 0:
            # 预计算所有level的余弦相似度
            all_cos_sims = []
            for level_features in all_level_features:
                # 创建像素对索引
                i_indices, j_indices = torch.triu_indices(batch_n, batch_n, offset=1, device=device)
                if len(i_indices) > 0:
                    f1 = level_features[i_indices]  # [num_pairs, F]
                    f2 = level_features[j_indices]  # [num_pairs, F]
                    cos_sims = torch.nn.functional.cosine_similarity(f1, f2, dim=1)  # [num_pairs]
                    all_cos_sims.append(cos_sims)
                else:
                    all_cos_sims.append(torch.tensor([], device=device))
            
            # 根据indicators一致性和余弦相似度分类像素对
            pair_categories = classify_pixel_pairs_by_consistency_enhanced(
                all_indicators, all_cos_sims, batch_n, device,
                output_underlearned=compute_hard_pair
            )
            
            # 步骤3: 根据分类结果计算batch loss
            reweight_params = None
            if enable_reweight:
                reweight_params = (pixel_masks, levels, mask_areas, batch_selected_pixels)
            
            loss_dict = compute_categorized_loss_optimized_enhanced(
                all_level_pixel_vectors, all_level_features, all_indicators, all_cos_sims,
                pair_categories, selected_scene_levels, batch_n, device,
                reweight_params, neg_relu=True, compute_l2_loss=compute_l2_loss
            )
            batch_loss = loss_dict['total_loss']
            batch_pair_count = loss_dict['pair_count']
            
            # 累加loss
            total_loss = total_loss + batch_loss
            total_pair_count += batch_pair_count
            
            if compute_l2_loss and 'l2_loss' in loss_dict:
                total_l2_loss = total_l2_loss + loss_dict['l2_loss']
                total_l2_pair_count += loss_dict['l2_pair_count']
            
    # 平均化contrastive loss
    contrastive_loss = torch.tensor(0.0, device=device, requires_grad=True)
    if total_pair_count > 0:
        contrastive_loss = total_loss / total_pair_count
    
    # 平均化L2 loss
    l2_loss = torch.tensor(0.0, device=device, requires_grad=True)
    if compute_l2_loss and total_l2_pair_count > 0:
        l2_loss = total_l2_loss / total_l2_pair_count
    
    # 优化1: 分离返回contrastive loss和RFN正则化loss
    rfn_loss = rendered_feature_norm_reg
    
    # 准备返回字典
    result = {
        'contrastive_loss': contrastive_loss,
        'rfn_loss': rfn_loss,
        'l2_loss': l2_loss
    }
    
    return result


def compute_level_pixel_vectors_optimized(
    selected_pixel_masks: torch.Tensor,
    levels: torch.Tensor,
    scene_level: int,
    N: int,
    n_actual: int,
    device: str
) -> torch.Tensor:
    """
    优化的level-pixel-vector计算
    
    Args:
        selected_pixel_masks: [N, n] 选中像素的mask
        levels: [N] 每个mask的level
        scene_level: 当前1-based scene level
        N: mask数量
        n_actual: 实际像素数量
        device: 计算设备
        
    Returns:
        torch.Tensor: [N, n] level-pixel-vector
    """
    level_pixel_vectors = torch.zeros_like(selected_pixel_masks)  # [N, n]
    
    # Masks finer than the active level remain independent.
    high_level_mask = levels > scene_level
    level_pixel_vectors[high_level_mask] = selected_pixel_masks[high_level_mask]
    
    low_level_mask = levels <= scene_level
    if torch.any(low_level_mask):
        low_level_indices = torch.nonzero(low_level_mask, as_tuple=False).squeeze(1)
        
        if len(low_level_indices) > 0:
            # 提取low-level部分的masks
            low_level_masks = selected_pixel_masks[low_level_indices]  # [num_low, n]
            
            # 初始化结果向量, 先复制原始masks
            gt_vec = low_level_masks.clone()  # [num_low, n]
            
            # 从高level到低level应用累积逻辑(类似参考代码的逻辑)
            for j in range(len(low_level_indices) - 1, -1, -1):
                # 检查后续level是否已有分配(any操作)
                already_assigned = gt_vec[j+1:, :].any(dim=0)  # [n]
                # 当前level只保留未被后续level分配的像素
                gt_vec[j, :] = torch.logical_and(
                    torch.logical_not(already_assigned), gt_vec[j, :]
                )
            
            # 将结果写回到level_pixel_vectors
            level_pixel_vectors[low_level_indices] = gt_vec
    
    return level_pixel_vectors


def compute_indicators_for_level(
    level_pixel_vectors: torch.Tensor,
    n_actual: int,
    device: str
) -> torch.Tensor:
    """
    计算单个level的所有像素对indicators
    
    Args:
        level_pixel_vectors: [N, n] level-pixel-vector
        n_actual: 实际像素数量
        device: 计算设备
        
    Returns:
        torch.Tensor: [num_pairs] indicators for all pixel pairs
    """
    if n_actual <= 1:
        return torch.tensor([], device=device)
    
    # 创建所有像素对的索引
    i_indices, j_indices = torch.triu_indices(n_actual, n_actual, offset=1, device=device)
    
    if len(i_indices) == 0:
        return torch.tensor([], device=device)
    
    # 获取所有像素对的vectors
    v1 = level_pixel_vectors[:, i_indices]  # [N, num_pairs]
    v2 = level_pixel_vectors[:, j_indices]  # [N, num_pairs]
    
    # 计算点积 (向量化)
    dot_products = torch.sum(v1 * v2, dim=0)  # [num_pairs]
    indicators = (dot_products > 0).float()  # [num_pairs]
    
    return indicators


def classify_pixel_pairs_by_consistency_enhanced(
    all_indicators: List[torch.Tensor],
    all_cos_sims: List[torch.Tensor],
    n_actual: int,
    device: str,
    output_underlearned: bool = True
) -> Dict[str, torch.Tensor]:
    """
    优化2: 根据indicators一致性和余弦相似度增强分类像素对
    
    Args:
        all_indicators: 所有level的indicators列表
        all_cos_sims: 所有level的余弦相似度列表
        n_actual: 实际像素数量
        device: 计算设备
        
    Returns:
        Dict containing indices for each category:
        - 'inconsistent': inconsistent的pair索引
        - 'consistent_positive': 一致为正的pair索引  
        - 'consistent_negative': 一致为负的pair索引
        - 'underlearned_positive': 欠学习的正样本pair索引
        - 'underlearned_negative': 欠学习的负样本pair索引
    """
    if n_actual <= 1 or len(all_indicators) == 0:
        return {
            'inconsistent': torch.tensor([], dtype=torch.long, device=device),
            'consistent_positive': torch.tensor([], dtype=torch.long, device=device),
            'consistent_negative': torch.tensor([], dtype=torch.long, device=device),
            'underlearned_positive': torch.tensor([], dtype=torch.long, device=device),
            'underlearned_negative': torch.tensor([], dtype=torch.long, device=device)
        }
    
    num_pairs = len(all_indicators[0]) if len(all_indicators) > 0 else 0
    if num_pairs == 0:
        return {
            'inconsistent': torch.tensor([], dtype=torch.long, device=device),
            'consistent_positive': torch.tensor([], dtype=torch.long, device=device),
            'consistent_negative': torch.tensor([], dtype=torch.long, device=device),
            'underlearned_positive': torch.tensor([], dtype=torch.long, device=device),
            'underlearned_negative': torch.tensor([], dtype=torch.long, device=device)
        }
    
    # 堆叠所有level的indicators和cos_sims: [num_levels, num_pairs]
    stacked_indicators = torch.stack(all_indicators, dim=0)  # [k, num_pairs]
    stacked_cos_sims = torch.stack(all_cos_sims, dim=0)  # [k, num_pairs]
    
    # 检查每个pair在所有level中的一致性
    min_indicators = torch.min(stacked_indicators, dim=0)[0]  # [num_pairs]
    max_indicators = torch.max(stacked_indicators, dim=0)[0]  # [num_pairs]
    
    # 基础分类
    consistent_mask = (min_indicators == max_indicators)  # 一致的pair
    inconsistent_mask = ~consistent_mask  # inconsistent的pair
    
    inconsistent_indices = torch.nonzero(inconsistent_mask, as_tuple=False).squeeze(1)
    
    # 在一致的pair中区分positive和negative
    consistent_indices = torch.nonzero(consistent_mask, as_tuple=False).squeeze(1)
    if len(consistent_indices) > 0:
        consistent_values = min_indicators[consistent_indices]  # 一致的值
        positive_mask = (consistent_values == 1.0)
        negative_mask = (consistent_values == 0.0)
        
        consistent_positive_indices = consistent_indices[positive_mask]
        consistent_negative_indices = consistent_indices[negative_mask]
    else:
        consistent_positive_indices = torch.tensor([], dtype=torch.long, device=device)
        consistent_negative_indices = torch.tensor([], dtype=torch.long, device=device)
    
    # 优化2: 识别欠学习的样本(动态阈值 + Top-K选择)
    if output_underlearned:
        # 计算consistent positive pair的平均相似度作为阈值
        if len(consistent_positive_indices) > 0:
            avg_pos_sim = stacked_cos_sims[:, consistent_positive_indices].mean()
        else:
            print("Warning: no consistent positive pairs")
            avg_pos_sim = 0.75  # 默认阈值
        
        # 计算consistent negative pair的平均相似度作为阈值
        if len(consistent_negative_indices) > 0:
            avg_neg_sim = stacked_cos_sims[:, consistent_negative_indices].mean()
        else:
            print("Warning: no consistent negative pairs")
            avg_neg_sim = 0.5  # 默认阈值
        
        # 对于正样本: gt_indicator == 1 且存在某个level的corr < avg_pos_sim 的样本对
        underlearned_positive_candidate_mask = torch.any(
            (stacked_cos_sims < avg_pos_sim) & (stacked_indicators == 1), dim=0
        )
        underlearned_positive_candidate_indices = torch.nonzero(underlearned_positive_candidate_mask, as_tuple=False).squeeze(1)
        
        if len(underlearned_positive_candidate_indices) > 0:
            # 计算每个候选样本对在pos level(gt_indicator == 1)的平均corr
            pos_level_mask = (stacked_indicators[:, underlearned_positive_candidate_indices] == 1)  # [k, num_candidates]
            pos_level_cos_sims = stacked_cos_sims[:, underlearned_positive_candidate_indices]  # [k, num_candidates]
            
            # 只计算pos level的平均相似度
            pos_level_cos_sims_masked = torch.where(pos_level_mask, pos_level_cos_sims, torch.tensor(0.0, device=device))
            pos_level_counts = pos_level_mask.sum(dim=0).float()  # [num_candidates]
            pos_level_avg_corr = pos_level_cos_sims_masked.sum(dim=0) / (pos_level_counts + 1e-8)  # [num_candidates]
            
            # 选择平均corr最大的min(20%, consistent_positive pair数量)
            num_to_select = max(1, min(int(len(underlearned_positive_candidate_indices) * 0.2), int(0.4 * len(inconsistent_indices))))
            _, top_indices = torch.topk(pos_level_avg_corr, k=num_to_select, largest=True)
            underlearned_positive_indices = underlearned_positive_candidate_indices[top_indices]
        else:
            underlearned_positive_indices = torch.tensor([], dtype=torch.long, device=device)
        
        # 对于负样本: gt_indicator == 0 且存在某个level的corr > avg_neg_sim 的样本对
        underlearned_negative_candidate_mask = torch.any(
            (stacked_cos_sims > avg_neg_sim) & (stacked_indicators == 0), dim=0
        )
        underlearned_negative_candidate_indices = torch.nonzero(underlearned_negative_candidate_mask, as_tuple=False).squeeze(1)
        
        if len(underlearned_negative_candidate_indices) > 0:
            # 计算每个候选样本对在neg level(gt_indicator == 0)的平均corr
            neg_level_mask = (stacked_indicators[:, underlearned_negative_candidate_indices] == 0)  # [k, num_candidates]
            neg_level_cos_sims = stacked_cos_sims[:, underlearned_negative_candidate_indices]  # [k, num_candidates]
            
            # 只计算neg level的平均相似度
            neg_level_cos_sims_masked = torch.where(neg_level_mask, neg_level_cos_sims, torch.tensor(0.0, device=device))
            neg_level_counts = neg_level_mask.sum(dim=0).float()  # [num_candidates]
            neg_level_avg_corr = neg_level_cos_sims_masked.sum(dim=0) / (neg_level_counts + 1e-8)  # [num_candidates]
            
            # 选择平均corr最低的min(20%, consistent_negative pair数量)
            num_to_select = max(1, min(int(len(underlearned_negative_candidate_indices) * 0.2), int(0.4 * len(inconsistent_indices))))
            _, bottom_indices = torch.topk(neg_level_avg_corr, k=num_to_select, largest=False)
            underlearned_negative_indices = underlearned_negative_candidate_indices[bottom_indices]
        else:
            underlearned_negative_indices = torch.tensor([], dtype=torch.long, device=device)
    else:
        underlearned_positive_indices = torch.tensor([], dtype=torch.long, device=device)
        underlearned_negative_indices = torch.tensor([], dtype=torch.long, device=device)
    
    return {
        'inconsistent': inconsistent_indices,
        'consistent_positive': consistent_positive_indices,
        'consistent_negative': consistent_negative_indices,
        'underlearned_positive': underlearned_positive_indices,
        'underlearned_negative': underlearned_negative_indices
    }


def compute_categorized_loss_optimized_enhanced(
    all_level_pixel_vectors: List[torch.Tensor],
    all_level_features: List[torch.Tensor],
    all_indicators: List[torch.Tensor],
    all_cos_sims: List[torch.Tensor],
    pair_categories: Dict[str, torch.Tensor],
    selected_scene_levels: torch.Tensor,
    n_actual: int,
    device: str,
    reweight_params: tuple = None,
    neg_relu: bool = True,
    compute_l2_loss: bool = False
) -> Dict[str, torch.Tensor]:
    """
    优化2&3: 根据增强分类结果计算优化的loss(reusing precomputed的indicators和cos_sims, 支持pixel-reweight)
    优化4 (Experimental): 可选计算正样本对的L2距离损失
    
    Args:
        all_level_pixel_vectors: 所有level的pixel vectors
        all_level_features: 每个scene level的特征
        all_indicators: 所有level的预计算indicators
        all_cos_sims: 所有level的预计算余弦相似度
        pair_categories: 增强分类结果
        selected_scene_levels: 选中的1-based scene levels
        n_actual: 实际像素数量
        device: 计算设备
        reweight_params: tuple包含(pixel_masks, levels, mask_areas, selected_pixels), None表示不使用reweight
        neg_relu: 是否对负样本使用ReLU
        compute_l2_loss: 是否计算L2距离损失(实验性功能)
        
    Returns:
        Dict[str, torch.Tensor]: {
            'total_loss': 总对比损失,
            'pair_count': 参与计算的pair数量,
            'l2_loss': L2距离损失 (仅当compute_l2_loss=True时)
        }
    """
    if n_actual <= 1:
        result = {
            'total_loss': torch.tensor(0.0, device=device, requires_grad=True),
            'pair_count': 0
        }
        if compute_l2_loss:
            result['l2_loss'] = torch.tensor(0.0, device=device, requires_grad=True)
        return result
    
    # 获取增强分类结果
    inconsistent_indices = pair_categories['inconsistent']
    consistent_positive_indices = pair_categories['consistent_positive']
    consistent_negative_indices = pair_categories['consistent_negative']
    underlearned_positive_indices = pair_categories['underlearned_positive']
    underlearned_negative_indices = pair_categories['underlearned_negative']
    
    n_inconsistent = len(inconsistent_indices)
    
    # 优化2: 增强sampled策略 - 包含欠学习样本
    # 确定每类的sampled数量
    n_sample_positive = min(n_inconsistent // 2, len(consistent_positive_indices))
    n_sample_negative = min(n_inconsistent // 2 , len(consistent_negative_indices))
    
    # 随机sampledconsistent的pair
    if n_sample_positive > 0:
        perm_positive = torch.randperm(len(consistent_positive_indices), device=device)
        sampled_positive = consistent_positive_indices[perm_positive[:n_sample_positive]]
    else:
        sampled_positive = torch.tensor([], dtype=torch.long, device=device)
    
    if n_sample_negative > 0:
        perm_negative = torch.randperm(len(consistent_negative_indices), device=device)
        sampled_negative = consistent_negative_indices[perm_negative[:n_sample_negative]]
    else:
        sampled_negative = torch.tensor([], dtype=torch.long, device=device)
    
    # 优化2: 合并所有要计算loss的pair索引, 包括欠学习样本
    selected_pair_indices = torch.cat([
        inconsistent_indices,
        sampled_positive,
        sampled_negative,
        underlearned_positive_indices,  # 所有欠学习正样本
        underlearned_negative_indices   # 所有欠学习负样本
    ], dim=0)
    
    # 去重(可能有重叠)
    selected_pair_indices = torch.unique(selected_pair_indices)
    
    if len(selected_pair_indices) == 0:
        result = {
            'total_loss': torch.tensor(0.0, device=device, requires_grad=True),
            'pair_count': 0
        }
        if compute_l2_loss:
            result['l2_loss'] = torch.tensor(0.0, device=device, requires_grad=True)
            result['l2_pair_count'] = 0
        return result
    
    # 创建像素对索引
    i_indices, j_indices = torch.triu_indices(n_actual, n_actual, offset=1, device=device)
    
    # 选择要计算的pair
    selected_i = i_indices[selected_pair_indices]
    selected_j = j_indices[selected_pair_indices]
    
    # 优化3: 计算增强的pair-reweight权重(如果提供了reweight参数)
    all_pair_weights = None
    if reweight_params is not None:
        pixel_masks, levels, mask_areas, selected_pixels = reweight_params
        
        # 计算每个pair在每个level的增强reweight权重
        all_pair_weights = compute_pixel_reweight_weights_enhanced(
            selected_i, selected_j, selected_pixels, all_level_pixel_vectors, 
            levels, mask_areas, device
        )
        
    total_loss = torch.tensor(0.0, device=device, requires_grad=True)
    total_l2_loss = torch.tensor(0.0, device=device, requires_grad=True)
    l2_pair_count = 0
    
    # 对每个level计算loss(复用indicators和cos_sims)
    for level_idx in range(len(all_level_features)):
        # 直接使用预计算的indicators和cos_sims, 无需重新计算
        level_indicators = all_indicators[level_idx]  # [num_pairs]
        level_cos_sims = all_cos_sims[level_idx]  # [num_pairs]
        
        selected_indicators = level_indicators[selected_pair_indices]  # [selected_pairs]
        selected_cos_sims = level_cos_sims[selected_pair_indices]  # [selected_pairs]
        
        # 获取当前level的特征
        level_features = all_level_features[level_idx]  # [n_actual, F]
        f1 = level_features[selected_i]  # [selected_pairs, F]
        f2 = level_features[selected_j]  # [selected_pairs, F]
        
        # 计算基础loss
        if neg_relu:
            # 对于negative pairs (indicator == 0), 仅惩罚正相似度: 使用ReLU(cosine)
            # 对于positive pairs (indicator == 1), 保持原始cosine以鼓励更高相似度
            neg_mask = (selected_indicators == 0)
            adjusted_cos_sims = torch.where(neg_mask, torch.relu(selected_cos_sims), selected_cos_sims)
            pair_losses = (1 - 2 * selected_indicators) * adjusted_cos_sims  # [selected_pairs]
        else:
            pair_losses = (1 - 2 * selected_indicators) * selected_cos_sims  # [selected_pairs]
        
        # 优化4: 对正样本对添加L2距离约束
        pos_mask = (selected_indicators == 1)
        if torch.any(pos_mask) and compute_l2_loss:
            # 获取正样本对的特征
            f1_pos = f1[pos_mask]  # [num_pos, F]
            f2_pos = f2[pos_mask]  # [num_pos, F]
            
            # 计算L2距离的平方
            l2_distances_sq = torch.sum((f1_pos - f2_pos) ** 2, dim=1)  # [num_pos]
            
            # 累加L2损失
            level_l2_loss = torch.sum(l2_distances_sq)
            total_l2_loss = total_l2_loss + level_l2_loss
            l2_pair_count += torch.sum(pos_mask).item()
        
        # 应用pair-reweight权重到对比损失(如果存在)
        if all_pair_weights is not None:
            level_pair_weights = all_pair_weights[level_idx]  # 当前level的权重
            pair_losses = pair_losses * level_pair_weights  # [selected_pairs]
        
        level_loss = torch.sum(pair_losses)
        total_loss = total_loss + level_loss
    
    # 计算总的pair数量(所有level的总和)
    total_pair_count = len(selected_pair_indices) * len(all_level_pixel_vectors)
    
    # 优化4: 准备返回字典
    result = {
        'total_loss': total_loss,
        'pair_count': total_pair_count
    }
    
    # 如果启用了L2损失, 添加到返回字典(即使为0也要添加)
    if compute_l2_loss:
        result['l2_loss'] = total_l2_loss
        result['l2_pair_count'] = l2_pair_count
    
    return result


def compute_pixel_reweight_weights_enhanced(
    selected_i: torch.Tensor,
    selected_j: torch.Tensor, 
    selected_pixels: torch.Tensor,
    all_level_pixel_vectors: List[torch.Tensor],
    levels: torch.Tensor,
    mask_areas: torch.Tensor,
    device: str,
) -> List[torch.Tensor]:
    """
    优化3: 计算每个pair在每个level的增强reweight权重
    基于mask面积比例计算权重, 使用clamp避免float32精度问题, 然后归一化到[1, 10]范围
    小mask获得更高权重, 大mask获得较低权重
    
    Args:
        selected_i, selected_j: 选中的像素对索引
        selected_pixels: 选中的像素索引
        all_level_pixel_vectors: 所有level的pair vectors
        levels: 每个mask的level
        mask_areas: 每个mask的面积
        device: 计算设备
        
    Returns:
        List[torch.Tensor]: 每个level对应的权重tensor [selected_pairs], 范围[1, 10]
    """
    num_pairs = len(selected_i)
    num_levels = len(all_level_pixel_vectors)
    
    if num_pairs == 0 or num_levels == 0:
        return [torch.ones(0, device=device) for _ in range(num_levels)]
    
    all_level_weights = []
    
    for level_idx, level_pixel_vectors in enumerate(all_level_pixel_vectors):
        # level_pixel_vectors: [N, n_actual]
        
        # 全向量化计算: 一次性处理所有pairs
        # 获取所有selected pairs的pixel vectors
        i_vectors = level_pixel_vectors[:, selected_i]  # [N, num_pairs]
        j_vectors = level_pixel_vectors[:, selected_j]  # [N, num_pairs]
        
        # 找到每个pixel在当前level的active masks (indicator=1)
        i_active_masks = (i_vectors == 1)  # [N, num_pairs]
        j_active_masks = (j_vectors == 1)  # [N, num_pairs]
        
        # 初始化权重
        level_weights = torch.ones(num_pairs, device=device)
        
        # 高度向量化计算
        # 计算每个pair中两个pixel的平均mask面积
        
        # 使用广播和向量化操作来计算平均面积
        mask_areas_expanded = mask_areas.unsqueeze(1)  # [N, 1]
        
        # 计算每个pair的i和j pixel的平均面积
        i_active_areas = i_active_masks.float() * mask_areas_expanded  # [N, num_pairs]
        i_active_counts = i_active_masks.float().sum(dim=0)  # [num_pairs]
        i_areas_sum = i_active_areas.sum(dim=0)  # [num_pairs]
        
        j_active_areas = j_active_masks.float() * mask_areas_expanded  # [N, num_pairs]
        j_active_counts = j_active_masks.float().sum(dim=0)  # [num_pairs]
        j_areas_sum = j_active_areas.sum(dim=0)  # [num_pairs]
        
        # 计算平均面积, 处理没有active mask的情况
        default_area = torch.max(mask_areas)
        
        m_avg1_list = torch.where(
            i_active_counts > 0,
            i_areas_sum / i_active_counts,
            default_area
        )  # [num_pairs]
        
        m_avg2_list = torch.where(
            j_active_counts > 0,
            j_areas_sum / j_active_counts,
            default_area
        )  # [num_pairs]
        
        # 优化3: 增强权重计算 - 使用clamp避免float32精度问题
        area_products = m_avg1_list * m_avg2_list  # [num_pairs]
        
        # 计算最大面积乘积, 用于clamp操作
        ptp_max_size = area_products.max()
        
        # 使用clamp确保权重最小值为1.0, 避免float32精度问题
        raw_weights = torch.clamp(ptp_max_size / area_products, 1.0, None)
        
        # 归一化到[1, 10]范围, 使用线性映射
        min_weight, max_weight = 1.0, 10.0
        weight_min = torch.min(raw_weights)
        weight_max = torch.max(raw_weights)
        
        if weight_max > weight_min:
            # 归一化到[0, 1]
            normalized = (raw_weights - weight_min) / (weight_max - weight_min)
            # 映射到[1, 10]
            level_weights = min_weight + (max_weight - min_weight) * normalized
        else:
            # 所有权重相同的情况
            level_weights = torch.full_like(raw_weights, min_weight)
        
        all_level_weights.append(level_weights)
        
    return all_level_weights
