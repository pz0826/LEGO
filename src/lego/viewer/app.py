import argparse
import math
import time
import os

import numpy as np
import torch
import torch.nn.functional as F
import viser
from pathlib import Path
from sklearn.decomposition import PCA
from gsplat.distributed import cli
from gsplat.rendering import rasterization_2dgs

from nerfview import CameraState, RenderTabState, apply_float_colormap
from .controls import GsplatViewer, GsplatRenderTabState

from lego.semantics.clip import load_openclip_model
from lego.levels import (
    checkpoint_scene_levels as validate_checkpoint_scene_levels,
    labels_at_scene_level,
    scene_level_to_index,
)
from lego.scene_graph.artifacts import load_clustering_artifacts
from lego.scene_graph.relation_graph import (
    load_relation_graph,
    validate_relation_graph_artifacts,
)
from lego.semantics.search import (
    load_llm_config,
    parse_query_plan,
    search_typed_scene_graph,
    select_typed_search_results,
    get_search_result_colors,
)

def generate_cluster_colors(num_clusters: int, seed: int = 42) -> np.ndarray:
    """
    为每个cluster生成随机不重复的颜色
    
    Args:
        num_clusters: cluster数量
        seed: 随机种子
        
    Returns:
        colors: [num_clusters, 3] RGB颜色 (0-1)
    """
    np.random.seed(seed)
    # 使用HSV色彩空间生成颜色, 确保颜色区分度高
    hues = np.linspace(0, 1, num_clusters, endpoint=False)
    np.random.shuffle(hues)  # 打乱顺序增加区分度
    
    colors = np.zeros((num_clusters, 3))
    for i, h in enumerate(hues):
        # HSV to RGB
        h_i = int(h * 6)
        f = h * 6 - h_i
        p = 0.2  # 较低的饱和度底值
        q = 1 - f * 0.8
        t = 0.2 + f * 0.8
        
        if h_i == 0:
            colors[i] = [1.0, t, p]
        elif h_i == 1:
            colors[i] = [q, 1.0, p]
        elif h_i == 2:
            colors[i] = [p, 1.0, t]
        elif h_i == 3:
            colors[i] = [p, q, 1.0]
        elif h_i == 4:
            colors[i] = [t, p, 1.0]
        else:
            colors[i] = [1.0, p, q]
    
    return colors


def load_clustering_data(clustering_dir: str, device: str = "cuda"):
    """
    加载聚类数据
    
    Args:
        clustering_dir: 聚类结果目录
        device: 设备
        
    Returns clustering artifacts, cluster features, and their cluster IDs.
    """
    artifacts = load_clustering_artifacts(clustering_dir)
    print(f"Loaded label_matrix: {artifacts.label_matrix.shape}")
    print(f"Loaded cluster_tree: {len(artifacts.cluster_tree)} nodes")
    
    cluster_features_path = os.path.join(clustering_dir, "cluster_features_CLIP.npz")
    
    if os.path.exists(cluster_features_path):
        data = np.load(cluster_features_path)
        cluster_features = torch.from_numpy(data['cluster_features']).to(device)
        cluster_ids = data['cluster_ids'].tolist()
        print(f"Loaded CLIP cluster features: {cluster_features.shape}")
    else:
        print(f"Warning: cluster_features not found at {cluster_features_path}")
        cluster_features = None
        cluster_ids = None
    
    return artifacts, cluster_features, cluster_ids


def encode_text_query_clip(model, tokenizer, query: str, device: str = "cuda") -> torch.Tensor:
    """
    使用OpenCLIP编码文本查询
    
    Args:
        model: OpenCLIP模型
        tokenizer: 分词器
        query: 文本查询
        device: 设备
        
    Returns:
        text_features: [1, D] 文本特征
    """
    
    texts = [f"a photo of {query}"]
    tokenized = tokenizer(texts).to(device)
    
    with torch.no_grad():
        text_features = model.encode_text(tokenized)
    
    # 归一化
    text_features = F.normalize(text_features.float(), p=2, dim=-1)
    
    return text_features


def main(local_rank: int, world_rank, world_size: int, args):
    torch.manual_seed(42)
    device = torch.device("cuda", local_rank)

    means, quats, scales, opacities, sh0, shN = [], [], [], [], [], []
    hiera_feat_list = []
    has_hiera_feat = False
    checkpoint_scene_levels = None
    
    for ckpt_path in args.ckpt:
        checkpoint = torch.load(ckpt_path, map_location=device)
        ckpt = checkpoint["splats"]
        means.append(ckpt["means"])
        quats.append(F.normalize(ckpt["quats"], p=2, dim=-1))
        scales.append(torch.exp(ckpt["scales"]))
        opacities.append(torch.sigmoid(ckpt["opacities"]))
        sh0.append(ckpt["sh0"])
        shN.append(ckpt["shN"])
        
        if "hiera_feat" in ckpt:
            scene_levels = validate_checkpoint_scene_levels(
                checkpoint, ckpt["hiera_feat"].shape[1]
            )
            if checkpoint_scene_levels is None:
                checkpoint_scene_levels = scene_levels
            elif checkpoint_scene_levels != scene_levels:
                raise ValueError("All checkpoints must use the same scene levels")
            hiera_feat_list.append(ckpt["hiera_feat"])
            has_hiera_feat = True
    
    means = torch.cat(means, dim=0)
    quats = torch.cat(quats, dim=0)
    scales = torch.cat(scales, dim=0)
    opacities = torch.cat(opacities, dim=0)
    sh0 = torch.cat(sh0, dim=0)
    shN = torch.cat(shN, dim=0)
    colors = torch.cat([sh0, shN], dim=-2)
    sh_degree = int(math.sqrt(colors.shape[-2]) - 1)
    num_gaussians = len(means)
    print("Number of Gaussians:", num_gaussians)
    
    # 计算原始RGB颜色(用于场景图搜索背景)
    C0 = 0.28209479177387814
    original_rgb = (sh0.squeeze(1) * C0 + 0.5).clamp(0, 1)  # [N, 3]
    
    hiera_feat = None
    pca_models = {}
    max_feature_scene_level = 0
    
    if has_hiera_feat:
        hiera_feat = torch.cat(hiera_feat_list, dim=0)  # [N, L, F]
        max_feature_scene_level = hiera_feat.shape[1]
        print(f"Hierarchical features loaded: {hiera_feat.shape}")
        print(f"  Scene levels: 1 to {max_feature_scene_level}")
        print("Pre-training PCA models for all scene levels...")
        for scene_level in checkpoint_scene_levels:
            level_index = scene_level_to_index(scene_level, max_feature_scene_level)
            level_features_np = hiera_feat[:, level_index, :].cpu().numpy()
            pca = PCA(n_components=3, random_state=42)
            pca.fit(level_features_np)
            pca_models[scene_level] = pca
            print(
                f"  Scene Level {scene_level}: PCA variance explained = "
                f"{pca.explained_variance_ratio_.sum():.4f}"
            )
    else:
        print("No hierarchical features found in checkpoint")

    # Load canonical scene-level clustering artifacts.
    clustering_artifacts = None
    label_matrix = None
    cluster_features = None
    cluster_ids = None
    cluster_colors = {}
    cluster_id_to_idx = {}
    cluster_scene_levels = ()
    max_cluster_scene_level = 0
    
    if args.clustering_dir and os.path.exists(args.clustering_dir):
        print(f"\n{'='*60}")
        print(f"Loading clustering data from {args.clustering_dir}")
        print(f"{'='*60}")
        
        clustering_artifacts, cluster_features, cluster_ids = load_clustering_data(
            args.clustering_dir, device=str(device)
        )
        cluster_scene_levels = clustering_artifacts.scene_levels
        max_cluster_scene_level = clustering_artifacts.max_scene_level
        label_matrix = torch.from_numpy(clustering_artifacts.label_matrix).to(device)

        print("Generating cluster colors for each scene level...")
        print(f"  Scene levels: {cluster_scene_levels}")
        cluster_colors[0] = torch.ones((num_gaussians, 3), device=device) * 0.5

        for scene_level in cluster_scene_levels:
            level_labels = labels_at_scene_level(
                label_matrix, scene_level
            ).cpu().numpy()
            unique_labels = np.unique(level_labels[level_labels >= 0])
            num_clusters = len(unique_labels)

            colors_palette = generate_cluster_colors(
                num_clusters, seed=42 + scene_level
            )
            label_to_color_idx = {label: idx for idx, label in enumerate(unique_labels)}

            gaussian_colors = np.zeros((num_gaussians, 3))
            for i, label in enumerate(level_labels):
                if label >= 0 and label in label_to_color_idx:
                    gaussian_colors[i] = colors_palette[label_to_color_idx[label]]
                else:
                    gaussian_colors[i] = [0.3, 0.3, 0.3]

            cluster_colors[scene_level] = torch.from_numpy(
                gaussian_colors
            ).float().to(device)
            print(f"  Scene Level {scene_level}: {num_clusters} clusters")
        
        if cluster_ids is not None:
            cluster_id_to_idx = {cid: idx for idx, cid in enumerate(cluster_ids)}
        
        level_to_cluster_indices = {}
        
        if label_matrix is not None and cluster_ids is not None:
            print("Building level-to-cluster mapping from label_matrix...")
            for scene_level in cluster_scene_levels:
                level_labels_np = labels_at_scene_level(
                    label_matrix, scene_level
                ).cpu().numpy()
                level_cluster_ids = np.unique(level_labels_np[level_labels_np >= 0]).tolist()
                level_indices = [cluster_id_to_idx[cid] for cid in level_cluster_ids if cid in cluster_id_to_idx]
                level_to_cluster_indices[scene_level] = torch.tensor(
                    level_indices, dtype=torch.long, device=device
                )
                print(
                    f"    Scene Level {scene_level}: {len(level_indices)} "
                    "clusters for query"
                )
    else:
        print(f"No clustering data loaded (clustering_dir: {args.clustering_dir})")
        level_to_cluster_indices = {}
    
    # ===== 🆕 构建场景图 =====
    relation_graph = None
    cluster_to_scene_level = {}
    llm_config = None
    
    if args.enable_scene_graph and clustering_artifacts is not None:
        print(f"\n{'='*60}")
        print("Building scene graph...")
        print(f"{'='*60}")
        
        cluster_to_scene_level = clustering_artifacts.cluster_to_scene_level
        
        if not args.relation_graph:
            raise ValueError("--relation_graph is required with --enable_scene_graph")
        relation_graph = load_relation_graph(args.relation_graph)
        validate_relation_graph_artifacts(relation_graph, clustering_artifacts)
        print(
            f"Loaded relation graph: {len(relation_graph.node_ids)} nodes, "
            f"{len(relation_graph.object_ids)} objects, "
            f"{len(relation_graph.spatial_edge_src)} spatial edges"
        )

        llm_config = load_llm_config()
        llm_config.update(
            {
                "model": args.llm_model,
                "base_url": args.llm_base_url,
                "temperature": args.llm_temperature,
                "max_tokens": args.llm_max_tokens,
            }
        )
        print(f"Loaded LLM config: model={llm_config.get('model', 'N/A')}")
    
    # ===== 🆕 加载文本编码模型 =====
    text_model = None
    text_tokenizer = None
    if args.enable_query:
        print(f"\n{'='*60}")
        print("Loading the CLIP text encoder...")
        print(f"{'='*60}")
        text_model, _, text_tokenizer = load_openclip_model(str(device))
    
    # 缓存机制
    cached_level = None
    cached_colors_for_render = None
    cached_query_colors = None
    cached_query_text = None
    cached_search_results = None  # 缓存场景图搜索结果
    cached_query_plans = {}

    # register and open viewer
    @torch.no_grad()
    def viewer_render_fn(camera_state: CameraState, render_tab_state: RenderTabState):
        assert isinstance(render_tab_state, GsplatRenderTabState)
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height
        c2w = camera_state.c2w
        K = camera_state.get_K((width, height))
        c2w = torch.from_numpy(c2w).float().to(device)
        K = torch.from_numpy(K).float().to(device)
        viewmat = c2w.inverse()

        # 准备颜色输入: 根据渲染模式决定
        nonlocal cached_level, cached_colors_for_render, cached_query_colors, cached_query_text
        
        if render_tab_state.render_mode == "hiera_feat" and has_hiera_feat:
            # 使用层次特征进行渲染
            scene_level = min(render_tab_state.scene_level, max_feature_scene_level)
            scene_level = max(0, scene_level)
            
            if cached_level != scene_level or cached_colors_for_render is None:
                print(f"[Cache] Scene level changed to {scene_level}, recomputing features...")
                if scene_level == 0:
                    features_3d = np.ones((num_gaussians, 3)) * 0.5
                else:
                    level_index = scene_level_to_index(
                        scene_level, max_feature_scene_level
                    )
                    level_features_np = hiera_feat[:, level_index, :].cpu().numpy()
                    features_3d = pca_models[scene_level].transform(level_features_np)
                
                # 归一化到 [0, 1]
                if scene_level > 0:
                    features_min = features_3d.min(axis=0, keepdims=True)
                    features_max = features_3d.max(axis=0, keepdims=True)
                    features_normalized = (features_3d - features_min) / (features_max - features_min + 1e-8)
                    features_normalized = np.clip(features_normalized, 0, 1)
                else:
                    features_normalized = features_3d  # 已经是灰色
                
                cached_colors_for_render = torch.from_numpy(features_normalized).float().to(device)
                cached_level = scene_level
            
            colors_for_render = cached_colors_for_render
            sh_degree_for_render = None
            
        elif render_tab_state.render_mode == "cluster" and label_matrix is not None:
            # 🆕 Cluster可视化模式
            scene_level = min(render_tab_state.scene_level, max_cluster_scene_level)
            scene_level = max(0, scene_level)
            
            if scene_level in cluster_colors:
                colors_for_render = cluster_colors[scene_level].clone()
            else:
                colors_for_render = torch.ones((num_gaussians, 3), device=device) * 0.5
            
            sh_degree_for_render = None
            
        elif render_tab_state.render_mode == "query" and cluster_features is not None:
            # 🆕 开放词汇查询模式
            scene_level = min(render_tab_state.scene_level, max_cluster_scene_level)
            scene_level = max(0, scene_level)
            
            query_text = render_tab_state.query_text.strip()
            
            # 检查是否需要重新计算
            if (render_tab_state.query_triggered or 
                cached_query_text != query_text or 
                cached_query_colors is None or
                cached_level != scene_level):
                
                render_tab_state.query_triggered = False
                cached_level = scene_level
                
                if scene_level == 0:
                    # Level 0: 灰色占位, 没有聚类结果
                    cached_query_colors = torch.ones((num_gaussians, 3), device=device) * 0.5
                    print("[Query] Level 0: no clustering data (gray placeholder)")
                    
                elif query_text and text_model is not None:
                    print(f"[Query] Encoding text: '{query_text}' at scene level {scene_level}")
                    
                    # 🆕 场景图搜索模式
                    if args.enable_scene_graph and relation_graph is not None:
                        nonlocal cached_search_results
                        
                        query_plan = cached_query_plans.get(query_text)
                        if query_plan is None:
                            query_plan = parse_query_plan(query_text, llm_config)
                            cached_query_plans[query_text] = query_plan
                        
                        # 定义文本编码函数
                        def encode_text_fn(text):
                            return encode_text_query_clip(
                                text_model, text_tokenizer, text, str(device)
                            )
                        
                        # 执行场景图搜索
                        search_results = search_typed_scene_graph(
                            query_plan=query_plan,
                            relation_graph=relation_graph,
                            cluster_features=cluster_features,
                            cluster_ids=cluster_ids,
                            encode_text_fn=encode_text_fn,
                            top_k=args.search_top_k,
                            result_k=args.search_result_k,
                            seed_object_k=args.seed_object_k,
                            seed_nodes_per_object=args.seed_nodes_per_object,
                            anchor_weight=args.anchor_weight,
                            relation_weight=args.relation_weight,
                            similarity_score_mode=args.similarity_score_mode,
                        )
                        search_results = select_typed_search_results(
                            search_results,
                            relation_graph,
                            score_ratio=args.result_score_ratio,
                            object_consistent=args.object_consistent_results,
                        )
                        
                        cached_search_results = search_results
                        
                        # 根据搜索结果生成颜色
                        if len(search_results) > 0:
                            gaussian_colors = get_search_result_colors(
                                search_results=search_results,
                                label_matrix=label_matrix,
                                cluster_to_scene_level=cluster_to_scene_level,
                                num_gaussians=num_gaussians,
                                device=str(device),
                                original_colors=original_rgb,
                            )
                            print(f"[SceneGraph] Found {len(search_results)} results, top score: {search_results[0].total_score:.4f}")
                            # 打印top 3结果的搜索链
                            for i, r in enumerate(search_results[:3]):
                                parts = [f"{r.chain[0][0]}({r.chain[0][1]:.2f})"]
                                parts.extend(
                                    f"-{relation}-> {cid}({score:.2f})"
                                    for relation, (cid, score) in zip(r.relations, r.chain[1:])
                                )
                                chain_str = " ".join(parts)
                                print(f"  #{i+1}: {chain_str} (total: {r.total_score:.3f})")
                        else:
                            gaussian_colors = torch.ones((num_gaussians, 3), device=device) * 0.5
                            print("[SceneGraph] No results found")
                        
                        cached_query_colors = gaussian_colors
                        cached_query_text = query_text
                    
                    else:
                        # 原有的简单相似度查询模式
                        text_features = encode_text_query_clip(
                            text_model, text_tokenizer, query_text, str(device)
                        )
                        
                        # 🆕 只对当前level的cluster计算相似度 (GPU加速)
                        level_labels = labels_at_scene_level(label_matrix, scene_level)
                        
                        # 获取当前level的cluster索引
                        if scene_level in level_to_cluster_indices and len(level_to_cluster_indices[scene_level]) > 0:
                            level_cluster_idx = level_to_cluster_indices[scene_level]
                            level_cluster_features = cluster_features[level_cluster_idx]  # [M, D] GPU
                            
                            # 计算相似度 (GPU)
                            level_similarities = (level_cluster_features @ text_features.T).squeeze()  # [M]
                            
                            # 归一化到[0, 1] (GPU)
                            sim_min, sim_max = level_similarities.min(), level_similarities.max()
                            if sim_max > sim_min:
                                level_sim_norm = (level_similarities - sim_min) / (sim_max - sim_min)
                            else:
                                level_sim_norm = torch.zeros_like(level_similarities)
                            
                            # 构建cluster_id到归一化相似度的映射 (GPU)
                            level_cluster_ids_list = [cluster_ids[idx.item()] for idx in level_cluster_idx]
                            
                            # 🆕 GPU向量化赋值颜色
                            gaussian_colors = torch.ones((num_gaussians, 3), device=device) * 0.3  # 默认灰色
                            
                            # 为当前level的每个cluster的GS分配颜色 (使用rainbow colormap)
                            import matplotlib.pyplot as plt
                            cmap = plt.cm.rainbow
                            
                            for i, cid in enumerate(level_cluster_ids_list):
                                mask = (level_labels == cid)  # GPU bool tensor
                                sim = level_sim_norm[i].item()
                                rgba = cmap(sim)
                                gaussian_colors[mask, 0] = rgba[0]
                                gaussian_colors[mask, 1] = rgba[1]
                                gaussian_colors[mask, 2] = rgba[2]
                            
                            print(f"[Query] Scene Level {scene_level}: {len(level_cluster_idx)} clusters, similarity range: [{sim_min:.3f}, {sim_max:.3f}]")
                        else:
                            gaussian_colors = torch.ones((num_gaussians, 3), device=device) * 0.5
                            print(f"[Query] Scene Level {scene_level}: no clusters found")
                        
                        cached_query_colors = gaussian_colors
                        cached_query_text = query_text
                else:
                    cached_query_colors = torch.ones((num_gaussians, 3), device=device) * 0.5
            
            colors_for_render = cached_query_colors if cached_query_colors is not None else torch.ones((num_gaussians, 3), device=device) * 0.5
            sh_degree_for_render = None
            
        else:
            # 使用原始颜色
            colors_for_render = colors
            sh_degree_for_render = (
                min(render_tab_state.max_sh_degree, sh_degree)
                if sh_degree is not None
                else None
            )

        # 🆕 应用 GS Scale 缩放(用于点云风格可视化)
        scale_factor = render_tab_state.scale_factor
        if scale_factor != 1.0:
            scales_for_render = scales * scale_factor
        else:
            scales_for_render = scales

        (
            render_colors,
            render_alphas,
            render_normals,
            normals_from_depth,
            render_distort,
            render_median,
            info,
        ) = rasterization_2dgs(
            means=means,
            quats=quats,
            scales=scales_for_render,
            opacities=opacities,
            colors=colors_for_render,
            viewmats=viewmat[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=sh_degree_for_render,
            near_plane=render_tab_state.near_plane,
            far_plane=render_tab_state.far_plane,
            radius_clip=render_tab_state.radius_clip,
            eps2d=render_tab_state.eps2d,
            render_mode="RGB+ED",
            backgrounds=torch.tensor([render_tab_state.backgrounds], device=device)
            / 255.0,
        )
        render_tab_state.total_gs_count = len(means)
        render_tab_state.rendered_gs_count = (info["radii"] > 0).all(-1).sum().item()

        if render_tab_state.render_mode == "depth":
            # normalize depth to [0, 1]
            depth = render_median[0]  # Remove batch dimension: [height, width, 1]
            if render_tab_state.normalize_nearfar:
                near_plane = render_tab_state.near_plane
                far_plane = render_tab_state.far_plane
            else:
                near_plane = depth.min()
                far_plane = depth.max()
            depth_norm = (depth - near_plane) / (far_plane - near_plane + 1e-10)
            depth_norm = torch.clip(depth_norm, 0, 1)
            if render_tab_state.inverse:
                depth_norm = 1 - depth_norm
            renders = (
                apply_float_colormap(depth_norm, render_tab_state.colormap)
                .cpu()
                .numpy()
            )
        elif render_tab_state.render_mode == "normal":
            render_normals = render_normals[0] * 0.5 + 0.5  # Remove batch dimension and normalize to [0, 1]
            renders = render_normals.cpu().numpy()
        elif render_tab_state.render_mode == "alpha":
            alpha = render_alphas[0, ..., 0:1]
            renders = (
                apply_float_colormap(alpha, render_tab_state.colormap).cpu().numpy()
            )
        else:
            render_colors = render_colors[0, ..., 0:3].clamp(0, 1)
            renders = render_colors.cpu().numpy()
        return renders

    max_scene_level = max(max_feature_scene_level, max_cluster_scene_level)
    server = viser.ViserServer(port=args.port, verbose=False)
    _viewer = GsplatViewer(
        server=server,
        render_fn=viewer_render_fn,
        output_dir=Path(args.output_dir),
        mode="rendering",
        max_scene_level=max_scene_level,
    )
    print("\n" + "="*60)
    print("Viewer running... Ctrl+C to exit.")
    print("="*60)
    print("\nRender modes:")
    print("  - rgb: Original color")
    print("  - depth: Depth map")
    print("  - normal: Normal map")
    print("  - alpha: Alpha map")
    if has_hiera_feat:
        print(
            "  - hiera_feat: Hierarchical features "
            f"(scene levels 1-{max_feature_scene_level}; level 0 is the root)"
        )
    if label_matrix is not None:
        print(
            "  - cluster: Cluster visualization "
            f"(scene levels 1-{max_cluster_scene_level}; level 0 is the root)"
        )
    if cluster_features is not None and text_model is not None:
        print("  - query: Open-vocabulary text query (CLIP)")
        if args.enable_scene_graph and relation_graph is not None:
            print(
                f"      Typed scene graph enabled: {len(relation_graph.node_ids)} nodes, "
                f"{len(relation_graph.object_ids)} objects, "
                f"{len(relation_graph.spatial_edge_src)} spatial edges"
            )
            print("      Query will be parsed into intra-object/spatial relation steps")
    print("="*60 + "\n")
    
    time.sleep(100000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir", type=str, default="results/", help="where to dump outputs"
    )
    parser.add_argument(
        "--scene_grid", type=int, default=1, help="repeat the scene into a grid of NxN"
    )
    parser.add_argument(
        "--ckpt", type=str, nargs="+", default=None, help="path to the .pt file"
    )
    parser.add_argument(
        "--port", type=int, default=8080, help="port for the viewer server"
    )
    # 🆕 聚类可视化参数
    parser.add_argument(
        "--clustering_dir", type=str, default=None,
        help="Directory containing the scene tree and CLIP cluster features"
    )
    # 🆕 开放词汇查询参数
    parser.add_argument(
        "--enable_query", action="store_true",
        help="Enable open-vocabulary text query"
    )
    # 🆕 场景图参数
    parser.add_argument(
        "--enable_scene_graph", action="store_true",
        help="Enable scene graph for hierarchical query (LLM parses query -> chain search)"
    )
    parser.add_argument("--relation_graph", type=str, default=None, help="Relation-graph artifact path.")
    parser.add_argument("--llm_model", type=str, default="openai/gpt-5.6-luna", help="OpenRouter model ID.")
    parser.add_argument("--llm_base_url", type=str, default="https://openrouter.ai/api/v1", help="OpenAI-compatible LLM endpoint.")
    parser.add_argument("--llm_temperature", type=float, default=0.0, help="Query-planning temperature.")
    parser.add_argument("--llm_max_tokens", type=int, default=1024, help="Maximum query-plan tokens.")
    parser.add_argument("--search_top_k", type=int, default=50, help="Beam count during graph search.")
    parser.add_argument("--search_result_k", type=int, default=10, help="Maximum returned clusters.")
    parser.add_argument("--seed_object_k", type=int, default=12, help="Candidate objects for the first query step.")
    parser.add_argument("--seed_nodes_per_object", type=int, default=3, help="Candidate nodes retained per object.")
    parser.add_argument("--anchor_weight", type=float, default=0.35, help="Anchor similarity weight.")
    parser.add_argument("--relation_weight", type=float, default=0.15, help="Relation consistency weight.")
    parser.add_argument(
        "--similarity_score_mode",
        choices=("relation_adaptive", "minmax", "raw"),
        default="relation_adaptive",
        help="Similarity normalization strategy.",
    )
    parser.add_argument("--result_score_ratio", type=float, default=0.9, help="Score cutoff relative to the best result.")
    parser.add_argument(
        "--object_consistent_results",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Restrict final clusters to the best target object.",
    )
    args = parser.parse_args()
    assert args.scene_grid % 2 == 1, "scene_grid must be odd"

    cli(main, args, verbose=True)
