#!/usr/bin/env python3
"""
将聚类结果映射到2D mask

功能: 
1. 逐帧渲染并构建GS-pixel mapping
2. 将聚类结果映射到2D像素
3. 选择每个cluster的topk帧
4. 保存mask和cluster index为CSR稀疏矩阵
"""

import os
import numpy as np
import torch
import tqdm
from dataclasses import dataclass
from typing import Dict, List
from scipy.sparse import csr_matrix

# 导入训练器配置和相关模块
from lego.gaussian.train_rgb import Config as TrainerConfig, Runner
from lego.gaussian.common import filter_finite_splats
from lego.levels import labels_at_scene_level
from lego.scene_graph.artifacts import load_clustering_artifacts
from .mask_utils import (
    compute_gs_to_pixel_mapping,
    map_clusters_to_pixels,
)


@dataclass
class Config(TrainerConfig):
    """本脚本配置: 继承训练器 Config, 并增加每个 cluster 的 Top-tau 视角数。"""
    top_tau: int = 10


def select_topk_frames(
    cluster_stats: torch.Tensor,  # [num_frames, num_clusters, 2] GPU
    all_cluster_ids: List[int],  # cluster IDs列表(按索引顺序)
    k: int = 10,
) -> Dict[int, List[int]]:
    """
    为每个cluster选择topk帧 - GPU加速版本
    
    Args:
        cluster_stats: [num_frames, num_clusters, 2] 统计信息
                       [:, :, 0] = gs_ratios
                       [:, :, 1] = mask_ratios
        all_cluster_ids: cluster IDs列表(对应第二维索引)
        k: 选择前k帧
        
    Returns:
        Dict: {cluster_id: [frame_ids]} 每个cluster的topk帧
    """
    num_frames, num_clusters = cluster_stats.shape[0], cluster_stats.shape[1]
    topk_frames = {}
    
    with torch.no_grad():
        # 批量计算所有cluster的综合得分
        gs_scores = cluster_stats[:, :, 0]  # [num_frames, num_clusters]
        mask_scores = cluster_stats[:, :, 1]  # [num_frames, num_clusters]
        
        # 综合得分: 两个比例的乘积(几何平均)
        combined_scores = torch.sqrt(gs_scores * mask_scores)  # [num_frames, num_clusters]
        
        # 对每个cluster选择topk帧(沿着frame维度)
        for cluster_idx in range(num_clusters):
            cluster_id = all_cluster_ids[cluster_idx]
            cluster_scores = combined_scores[:, cluster_idx]  # [num_frames]
            
            # 选择topk
            _, topk_indices = torch.topk(cluster_scores, min(k, num_frames))
            topk_frames[cluster_id] = topk_indices.cpu().tolist()
    
    return topk_frames


def build_and_save_masks(
    runner: Runner,
    label_matrix: np.ndarray,
    cluster_to_scene_level: Dict[int, int],
    topk_frames: Dict[int, List[int]],  # {cluster_id: [frame_ids]}
    gs_pixel_mappings: List[Dict],  # 每帧的mapping
    output_dir: str,
    device: str = "cuda",
):
    """
    构建并保存每帧选中的mask
    
    Args:
        runner: Runner实例
        label_matrix: [N_splats, num_levels] 标签矩阵
        cluster_to_scene_level: cluster ID到其首次出现scene level的映射
        topk_frames: {cluster_id: [frame_ids]} 每个cluster的topk帧
        gs_pixel_mappings: 每帧的GS-pixel mapping列表
        output_dir: 输出目录
        device: 设备
    """
    os.makedirs(output_dir, exist_ok=True)
    stale_files = [
        name
        for name in os.listdir(output_dir)
        if name.startswith("frame_") and name.endswith(".npz")
    ]
    for name in stale_files:
        os.unlink(os.path.join(output_dir, name))
    if stale_files:
        print(f"Removed {len(stale_files)} stale frame-mask files")
    
    num_frames = len(gs_pixel_mappings)
    
    # 将label_matrix转为GPU tensor以加速索引操作
    label_matrix_gpu = torch.from_numpy(label_matrix).to(device)
    
    # 获取图像尺寸
    first_data = runner.trainset[0]
    height, width = first_data["image"].shape[0:2]
    
    # 为每帧构建mask
    frame_selected_masks = {}  # {frame_id: {cluster_id: mask}}
    
    with torch.no_grad():
        for cluster_id, frame_ids in topk_frames.items():
            scene_level = cluster_to_scene_level[cluster_id]
            
            for frame_id in frame_ids:
                if frame_id >= num_frames:
                    continue
                
                if frame_id not in frame_selected_masks:
                    frame_selected_masks[frame_id] = {}
                
                # 构建该cluster在该frame的mask(GPU操作)
                mapping = gs_pixel_mappings[frame_id]
                valid_gs_indices = mapping['gs_indices']  # GPU tensor
                pixel_indices = mapping['pixel_indices']  # GPU tensor
                
                if len(valid_gs_indices) == 0:
                    continue
                
                # 获取该level该cluster的GS(从GPU tensor索引)
                level_labels_gpu = labels_at_scene_level(
                    label_matrix_gpu, scene_level
                )
                valid_gs_labels = level_labels_gpu[valid_gs_indices]  # GPU tensor
                cluster_mask = (valid_gs_labels == cluster_id)  # GPU tensor
                
                if cluster_mask.sum().item() == 0:
                    continue
                
                # 获取对应的像素并转到CPU
                cluster_pixels = pixel_indices[cluster_mask].cpu().numpy()
                
                # 构建2D mask [H, W]
                mask_2d = np.zeros(height * width, dtype=bool)
                mask_2d[cluster_pixels] = True
                mask_2d = mask_2d.reshape(height, width)
                
                frame_selected_masks[frame_id][cluster_id] = mask_2d
    
    # 保存每帧的mask stack
    print(f"\nSaving masks to {output_dir}...")
    for frame_id, masks_dict in tqdm.tqdm(frame_selected_masks.items()):
        if len(masks_dict) == 0:
            continue
        
        # 收集该帧的所有mask
        masks_list = []
        cluster_indices = []
        
        for cluster_id, mask in masks_dict.items():
            masks_list.append(mask.flatten())  # [H*W]
            cluster_indices.append(cluster_id)
        
        if len(masks_list) == 0:
            continue
        
        # Stack成矩阵 [n_clusters, H*W]
        masks_stack = np.stack(masks_list, axis=0).astype(np.uint8)
        
        # 转换为CSR稀疏矩阵
        sparse_masks = csr_matrix(masks_stack)
        
        # 保存
        frame_filename = f"frame_{frame_id:04d}.npz"
        frame_path = os.path.join(output_dir, frame_filename)
        
        # 保存稀疏矩阵和cluster indices
        np.savez_compressed(
            frame_path,
            masks=sparse_masks.data,
            indices=sparse_masks.indices,
            indptr=sparse_masks.indptr,
            shape=sparse_masks.shape,
            cluster_ids=np.array(cluster_indices, dtype=np.int32),
            height=height,
            width=width,
        )
    
    print(f"Saved masks for {len(frame_selected_masks)} frames.")


def main(cfg: Config):
    # ===== 1. 设置配置 =====
    print("="*60)
    print("Clustering to Mask Conversion")
    print("="*60)
    
    # 路径配置
    ckpt_path = cfg.ckpt or os.path.join(cfg.result_dir, "ckpts/ckpt_29999.pt")
    clustering_dir = os.path.join(cfg.result_dir, "clustering")
    output_dir = os.path.join(clustering_dir, "masks")
    
    print(f"\nCheckpoint: {ckpt_path}")
    print(f"Clustering dir: {clustering_dir}")
    print(f"Output dir: {output_dir}")
    # ===== 2. 加载模型和数据 =====
    print(f"\n{'='*60}")
    print("Loading model and data...")
    print(f"{'='*60}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 创建Runner实例(用于获取trainset, 包含所有图像)
    runner = Runner(cfg)
    
    # 加载checkpoint
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    
    ckpt = torch.load(ckpt_path, map_location=device)
    checkpoint_splats, dropped_splats = filter_finite_splats(ckpt["splats"])
    if dropped_splats:
        print(f"Dropped {dropped_splats} non-finite splats before view selection")
    for k in runner.splats.keys():
        runner.splats[k].data = checkpoint_splats[k]
    
    print(f"Loaded checkpoint from step {ckpt['step']}")
    print(f"Number of GS: {len(runner.splats['means'])}")
    
    # ===== 3. 加载聚类结果 =====
    print(f"\n{'='*60}")
    print("Loading clustering results...")
    print(f"{'='*60}")
    
    artifacts = load_clustering_artifacts(clustering_dir)
    label_matrix = artifacts.label_matrix
    num_levels = len(artifacts.scene_levels)
    cluster_to_scene_level = artifacts.cluster_to_scene_level
    
    # 获取所有cluster IDs(排序后, 用于tensor索引)
    all_cluster_ids = sorted(cluster_to_scene_level.keys())
    num_clusters = len(all_cluster_ids)
    
    # 转换为GPU tensor以加速后续处理
    label_matrix_gpu = torch.from_numpy(label_matrix).to(device)
    
    print(f"Loaded {num_levels} levels")
    print(f"Total clusters: {num_clusters}")
    
    # ===== 4. 逐帧渲染并构建mapping =====
    print(f"\n{'='*60}")
    print("Rendering frames and building GS-pixel mappings...")
    print(f"{'='*60}")
    
    # 使用trainset获取所有图像(因为eval_mode=False)
    dataloader = torch.utils.data.DataLoader(
        runner.trainset, batch_size=1, shuffle=False, num_workers=0
    )
    
    num_frames = len(dataloader)
    gs_pixel_mappings = []
    
    # 初始化统计tensor(GPU): [num_frames, num_clusters, 2]
    cluster_stats_all = torch.zeros((num_frames, num_clusters, 2), dtype=torch.float32, device=device)
    
    for frame_idx, data in enumerate(tqdm.tqdm(dataloader, desc="Processing frames")):
        camtoworlds = data["camtoworld"].to(device)
        Ks = data["K"].to(device)
        height, width = data["image"].shape[1:3]
        
        # 渲染
        (
            renders, alphas, normals, normals_from_depth, 
            render_distort, render_median, info
        ) = runner.rasterize_splats(
            camtoworlds=camtoworlds,
            Ks=Ks,
            width=width,
            height=height,
            sh_degree=cfg.sh_degree,
            near_plane=cfg.near_plane,
            far_plane=cfg.far_plane,
            render_mode="RGB+ED",
        )
        
        # 提取深度图
        if renders.shape[-1] == 4:
            depths = renders[..., 3]  # [1, H, W, 1]
            depths = depths.squeeze(0).squeeze(-1)  # [H, W]
        else:
            depths = render_median.squeeze(0).squeeze(-1)  # [H, W]
        
        # 获取means2d
        means2d = info.get("means2d", None)
        if means2d is None:
            print(f"Warning: means2d not found in frame {frame_idx}, skipping...")
            gs_pixel_mappings.append({
                'gs_indices': torch.tensor([], dtype=torch.long, device=device),
                'pixel_indices': torch.tensor([], dtype=torch.long, device=device),
            })
            continue
        
        # 计算GS-pixel mapping
        mapping = compute_gs_to_pixel_mapping(
            means3d=runner.splats["means"],
            means2d=means2d,
            camtoworld=camtoworlds,
            K=Ks,
            width=width,
            height=height,
            render_depth=depths,
            depth_threshold=0.05,  # 5%深度阈值
            return_torch=True,  # 保持在GPU上
        )
        
        gs_pixel_mappings.append(mapping)
        
        # 映射聚类到像素并统计(无冗余版本)
        frame_cluster_stats = map_clusters_to_pixels(
            label_matrix=label_matrix_gpu,
            mapping=mapping,
            width=width,
            height=height,
            all_cluster_ids=all_cluster_ids,
            cluster_to_scene_level=cluster_to_scene_level,
            batch_clusters=100,  # 每批处理500个clusters(避免OOM)
        )
        
        # 累积统计: [num_clusters, 2] -> [num_frames, num_clusters, 2]
        cluster_stats_all[frame_idx] = frame_cluster_stats
    
    print(f"Processed {num_frames} frames")
    
    # ===== 5. 选择topk帧 =====
    print(f"\n{'='*60}")
    print("Selecting top-k frames for each cluster...")
    print(f"{'='*60}")
    
    print(f"  Top-tau views per cluster: {cfg.top_tau}")
    topk_frames = select_topk_frames(
        cluster_stats=cluster_stats_all,
        all_cluster_ids=all_cluster_ids,
        k=cfg.top_tau,
    )
    
    total_selections = sum(len(frames) for frames in topk_frames.values())
    print(f"Selected {total_selections} frame-cluster pairs")
    
    # ===== 6. 构建并保存masks =====
    print(f"\n{'='*60}")
    print("Building and saving masks...")
    print(f"{'='*60}")
    
    build_and_save_masks(
        runner=runner,
        label_matrix=label_matrix,
        cluster_to_scene_level=cluster_to_scene_level,
        topk_frames=topk_frames,
        gs_pixel_mappings=gs_pixel_mappings,
        output_dir=output_dir,
        device=device,
    )
    
    print(f"\n{'='*60}")
    print("Done!")
    print(f"{'='*60}")


if __name__ == "__main__":
    import tyro

    cfg = tyro.cli(Config)

    cfg.disable_viewer = True
    cfg.eval_mode = False

    # Print configuration summary
    print("=" * 60)
    print("Configuration Summary")
    print("=" * 60)
    print(f"  Data directory: {cfg.data_dir}")
    print(f"  Data factor: {cfg.data_factor}")
    print(f"  Result directory: {cfg.result_dir}")
    print(f"  Top-tau views: {cfg.top_tau}")
    print(f"  Eval mode: {cfg.eval_mode}")
    print("=" * 60)

    main(cfg)
