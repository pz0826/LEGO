#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MASt3R Structure from Motion Script
独立的多视图重建脚本, 基于MASt3R方法实现密集点云重建
"""

import os
import copy
import tempfile
import shutil
import torch
import numpy as np
import argparse
from glob import glob
from typing import List, Tuple, Optional

# MASt3R相关导入
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from mast3r.cloud_opt.tsdf_optimizer import TSDFPostProcess
from mast3r.image_pairs import make_pairs
from mast3r.model import AsymmetricMASt3R

# dust3r相关导入
import mast3r.utils.path_to_dust3r  # noqa
from dust3r.utils.image import load_images
from dust3r.utils.device import to_numpy
from lego.data.images import resolve_image_folder
# from dust3r.model import AsymmetricCroCo3DStereo


class Config:
    """MASt3R重建配置类, 包含所有重建所需参数"""
    
    def __init__(self):
        # 模型相关参数
        self.model_path = "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
        self.retrieval_model_path = "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth"
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'  # 计算设备
        
        # 图像处理参数
        self.image_size = 512  # 输入图像大小, 将调整为此尺寸
        
        # 场景图构建参数
        self.scenegraph_type = 'retrieval'  # 场景图类型: complete, swin, logwin, oneref, retrieval
        self.winsize = 40  # 滑动窗口大小(用于swin/logwin/retrieval)或关键帧数(用于retrieval)
        self.win_cyclic = False  # 是否循环连接(用于swin/logwin)
        self.refid = 10  # 参考图像ID(用于oneref)或近邻数(用于retrieval)
        
        # 优化参数
        self.optim_level = 'refine+depth'  # 优化级别: coarse, refine, refine+depth
        self.lr1 = 0.07  # 粗对齐学习率
        self.niter1 = 300  # 粗对齐迭代次数
        self.lr2 = 0.01  # 精细对齐学习率
        self.niter2 = 300  # 精细对齐迭代次数
        self.shared_intrinsics = True  # 是否所有视图共享内参
        
        # 匹配参数
        self.matching_conf_thr = 0.0  # 匹配置信度阈值, 低于此值将回退到回归深度
        
        # 点云生成参数
        self.min_conf_thr = 1.5  # 最小置信度阈值, 用于过滤点云
        self.clean_depth = True  # 是否清理深度图
        self.mask_sky = False  # 是否遮挡天空
        self.TSDF_thresh = 0.0  # TSDF阈值, 大于0时使用TSDF后处理
        
        # 缓存参数
        self.cache_dir = 'outputs/.cache/mast3r'
        self.delete_cache = True  # 是否删除缓存


class MASt3R:
    """MASt3R多视图重建类"""
    
    def __init__(self, config: Config):
        """
        初始化MASt3R重建器
        
        Args:
            config: 配置对象
        """
        self.config = config
        self.model = None
        self.retrieval_model = None
        self._setup_models()
        
    def _setup_models(self):
        """设置模型"""
        # 加载MASt3R主模型
        self.model = AsymmetricMASt3R.from_pretrained(self.config.model_path).to(self.config.device)
        
        # 如果指定了检索模型, 则加载
        if self.config.retrieval_model_path is not None:
            self.retrieval_model = self.config.retrieval_model_path
            
    def _build_scene_graph(self, imgs: List) -> str:
        """
        构建场景图字符串参数
        
        Args:
            imgs: 图像列表
            
        Returns:
            场景图参数字符串
        """
        # 1. 基本场景类型
        scene_graph_params = [self.config.scenegraph_type]
        
        # 2. pair构建类型参数
        if self.config.scenegraph_type in ["swin", "logwin"]:
            scene_graph_params.append(str(self.config.winsize))
        elif self.config.scenegraph_type == "oneref":
            scene_graph_params.append(str(self.config.refid))
        elif self.config.scenegraph_type == "retrieval":
            scene_graph_params.append(str(self.config.winsize))  # 关键帧数
            scene_graph_params.append(str(self.config.refid))  # 近邻数
            
        # 3. 是否循环
        if self.config.scenegraph_type in ["swin", "logwin"] and not self.config.win_cyclic:
            scene_graph_params.append('noncyclic')
            
        return '-'.join(scene_graph_params)
        
    def _compute_similarity_matrix(self, filelist: List[str]) -> Optional[np.ndarray]:
        """
        计算图像相似度矩阵(用于检索模式)
        
        Args:
            filelist: 图像文件路径列表
            
        Returns:
            相似度矩阵
        """
        if 'retrieval' not in self.config.scenegraph_type:
            return None

        from mast3r.retrieval.processor import Retriever

        assert self.retrieval_model is not None, "Retrieval mode requires a retrieval model."
        
        retriever = Retriever(self.retrieval_model, backbone=self.model, device=self.config.device)
        with torch.no_grad():
            sim_matrix = retriever(filelist)
            
        # 清理内存
        del retriever
        torch.cuda.empty_cache()
        
        return sim_matrix
        
    def _setup_cache_dir(self) -> str:
        """
        设置缓存目录
        
        Returns:
            缓存目录路径
        """
        if self.config.delete_cache:
            cache_dir = tempfile.mkdtemp(suffix='_cache')
        else:
            cache_dir = self.config.cache_dir
            
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir
        
    def _save_reconstruction_dict(self, pts3d, confs, depths, world_to_cam_poses, intrinsics, rgbimg, save_path: str):
        """
        保存原始重建结果为pth文件
        
        Args:
            pts3d: 原始密集点云列表
            confs: 原始置信度列表  
            depths: 深度图列表
            world_to_cam_poses: 相机外参矩阵
            intrinsics: 相机内参
            rgbimg: RGB图像列表
            save_path: 保存路径
        """
        raw_data = {
            'pts3d': pts3d,           # List[np.ndarray], 每个元素形状为(H, W, 3)
            'confs': confs,     # List[np.ndarray], 每个元素形状为(H, W)
            'depths': depths,     # List[np.ndarray], 每个元素形状为(H, W)
            'poses': world_to_cam_poses,  # (num_images, 4, 4) world-to-cam
            'intrinsics': intrinsics,     # (num_images, 3, 3)
            'colors': rgbimg,         # List[np.ndarray], 每个元素形状为(H, W, 3)
            'config': {
                'image_size': self.config.image_size,
                'scenegraph_type': self.config.scenegraph_type
            }
        }
        print("Raw reconstruction:")
        print(f"- Per-frame 3D points: {len(pts3d)} * {pts3d[0].shape}")
        print(f"- Per-frame confidence: {len(confs)} * {confs[0].shape}")
        print(f"- Per-frame depth maps: {len(depths)} * {depths[0].shape}")
        print(f"- Per-frame RGB images: {len(rgbimg)} * {rgbimg[0].shape}")
        print(f"- Per-frame extrinsics (world-to-camera): {world_to_cam_poses.shape}")
        print(f"- Per-frame intrinsics: {intrinsics.shape}")

        torch.save(raw_data, save_path)
        print(f"Saved raw reconstruction to {save_path}")
        
    def _postprocess_reconstruction(self, pts3d, confs, rgbimg) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        后处理重建结果: 过滤低置信度点并合并所有视图
        
        Args:
            pts3d: 原始密集点云列表
            confs: 原始置信度列表
            rgbimg: RGB图像列表
            
        Returns:
            Tuple包含:
            - final_pts3d: 合并后的点云坐标 (N, 3)
            - final_colors: 合并后的点云颜色 (N, 3)
            - final_confs: 合并后的置信度 (N,)
        """
        print("Post-processing reconstruction...")
        
        # 过滤低置信度点
        valid_masks = [conf > self.config.min_conf_thr for conf in confs]
        
        # 合并所有视图的点云和颜色
        all_pts = []
        all_colors = []
        all_confs = []
        
        for i, (pts, conf, mask, img) in enumerate(zip(pts3d, confs, valid_masks, rgbimg)):
            if mask.sum() > 0:
                valid_pts = pts[mask.ravel()].reshape(-1, 3)
                valid_confs = conf[mask]
                valid_colors = img[mask].reshape(-1, 3)
                
                # 过滤无限值
                finite_mask = np.isfinite(valid_pts).all(axis=1)
                if finite_mask.sum() > 0:
                    all_pts.append(valid_pts[finite_mask])
                    all_colors.append(valid_colors[finite_mask])
                    all_confs.append(valid_confs[finite_mask])
                    
        if len(all_pts) > 0:
            final_pts3d = np.concatenate(all_pts, axis=0)
            final_colors = np.concatenate(all_colors, axis=0)
            final_confs = np.concatenate(all_confs, axis=0)
        else:
            final_pts3d = np.empty((0, 3))
            final_colors = np.empty((0, 3))
            final_confs = np.empty((0,))
            
        print(f"Post-processing complete: {len(final_pts3d)} 3D points")
        return final_pts3d, final_colors, final_confs

    def reconstruct(self, image_paths: List[str], save_raw: bool = True, save_post: bool = True, 
                    raw_save_path: str = None, post_save_path: str = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        执行多视图重建
        
        Args:
            image_paths: 图像文件路径列表
            save_raw: 是否保存原始重建结果
            raw_save_path: 原始结果保存路径, 为None时自动生成
            
        Returns:
            Tuple包含:
            - pts3d: 密集点云坐标 (N, 3)
            - colors: 点云颜色 (N, 3) RGB值, 范围[0,1]
            - confidences: 置信度 (N,)
            - intrinsics: 相机内参 (num_images, 3, 3)
            - poses: 相机位姿矩阵 world-to-cam (num_images, 4, 4)
        """
        print(f"Reconstructing {len(image_paths)} images...")
        
        # 1. 加载图像
        imgs = load_images(image_paths, size=self.config.image_size, verbose=True)
        filelist = image_paths
        
        # 处理单图像情况
        if len(imgs) == 1:
            imgs = [imgs[0], copy.deepcopy(imgs[0])]
            imgs[1]['idx'] = 1
            filelist = [image_paths[0], image_paths[0] + '_copy']
            
        # 2. 构建场景图
        scene_graph = self._build_scene_graph(imgs)
        print(f"Image-pair graph: {scene_graph}")
        
        # 3. 计算相似度矩阵(如果需要)
        sim_matrix = self._compute_similarity_matrix(filelist)
        
        # 4. 构建图像对
        pairs = make_pairs(imgs, scene_graph=scene_graph, prefilter=None, 
                          symmetrize=True, sim_mat=sim_matrix)
        print(f"Built {len(pairs)} image pairs")
        
        # 5. 设置缓存目录
        cache_dir = self._setup_cache_dir()
        
        # 6. 稀疏全局对齐
        niter2 = 0 if self.config.optim_level == 'coarse' else self.config.niter2
        
        print("Running sparse global alignment...")
        scene = sparse_global_alignment(
            filelist, pairs, cache_dir, self.model,
            lr1=self.config.lr1, niter1=self.config.niter1,
            lr2=self.config.lr2, niter2=niter2,
            device=self.config.device,
            opt_depth='depth' in self.config.optim_level,
            shared_intrinsics=self.config.shared_intrinsics,
            matching_conf_thr=self.config.matching_conf_thr
        )
        
        # 7. 提取重建结果
        print("Extracting reconstruction results...")
        
        # 获取相机参数
        intrinsics = to_numpy(scene.intrinsics)  # 内参
        cam_to_world_poses = to_numpy(scene.get_im_poses())  # 外参(cam-to-world)
        # 转换为world-to-cam
        world_to_cam_poses = np.array([np.linalg.inv(pose) for pose in cam_to_world_poses])
        
        # 获取图像数据用于颜色提取
        rgbimg = scene.imgs
        
        # 获取深度图
        depths = to_numpy(scene.get_depthmaps())  # List[torch.Tensor] -> List[np.ndarray]
        
        # 获取密集点云
        if self.config.TSDF_thresh > 0:
            tsdf = TSDFPostProcess(scene, TSDF_thresh=self.config.TSDF_thresh)
            pts3d, _, confs = to_numpy(tsdf.get_dense_pts3d(clean_depth=self.config.clean_depth))
        else:
            pts3d, _, confs = to_numpy(scene.get_dense_pts3d(clean_depth=self.config.clean_depth))
        
        pts3d_save = [pts3d[i].reshape(confs[i].shape[0], confs[i].shape[1], 3) for i in range(len(pts3d))]
        # 8. 保存原始重建结果(如果需要)
        if save_raw:
            if raw_save_path is None:
                raw_save_path = os.path.join(self.config.cache_dir, 'raw_reconstruction.pth')
            self._save_reconstruction_dict(pts3d_save, confs, depths, world_to_cam_poses, intrinsics, rgbimg, raw_save_path)
            
        # 9. 后处理: 过滤和合并点云
        final_pts3d, final_colors, final_confs = self._postprocess_reconstruction(pts3d, confs, rgbimg)
        if save_post:
            if post_save_path is None:
                post_save_path = os.path.join(self.config.cache_dir, 'post_reconstruction.pth')
            self._save_reconstruction_dict(final_pts3d, final_confs, depths, world_to_cam_poses, intrinsics, final_colors, post_save_path)
            
        # 清理缓存
        if self.config.delete_cache and os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
            
        print(f"Reconstruction complete: {len(final_pts3d)} 3D points")
        
        return final_pts3d, final_colors, final_confs, intrinsics, world_to_cam_poses


def get_scenegraph_abbrev(scenegraph_type: str) -> str:
    """获取scenegraph_type的缩写"""
    abbrev_map = {
        'retrieval': 're',
        'complete': 'co',
        'swin': 'sw',
        'logwin': 'lw',
        'oneref': 'or'
    }
    return abbrev_map.get(scenegraph_type, scenegraph_type[:2])


def parse_args():
    parser = argparse.ArgumentParser(description='MASt3R Structure from Motion')
    
    # 数据集路径参数
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Dataset root, for example data/lerf/teatime')
    parser.add_argument('--output_dir', type=str, default='output',
                        help='Output directory.')
    parser.add_argument('--resolution', type=str, default=None,
                        help='Image factor: omit for images, or use N for images_N.')
    
    # 场景图构建参数
    parser.add_argument('--scenegraph_type', type=str, default='retrieval',
                        choices=['complete', 'swin', 'logwin', 'oneref', 'retrieval'],
                        help='Image-pair graph type.')
    parser.add_argument('--winsize', type=int, default=40,
                        help='Window size or number of retrieved keyframes.')
    parser.add_argument('--refid', type=int, default=10,
                        help='Reference image ID or retrieval neighbor count.')
    
    # 优化参数
    parser.add_argument('--min_conf_thr', type=float, default=1.5,
                        help='Minimum point confidence.')
    parser.add_argument('--lr1', type=float, default=0.07,
                        help='Coarse alignment learning rate.')
    parser.add_argument('--niter1', type=int, default=300,
                        help='Coarse alignment iterations.')
    parser.add_argument('--lr2', type=float, default=0.01,
                        help='Fine alignment learning rate.')
    parser.add_argument('--niter2', type=int, default=300,
                        help='Fine alignment iterations.')
    
    # 输出路径参数
    parser.add_argument('--raw_save_path', type=str, default=None,
                        help='Output path for the raw reconstruction.')
    parser.add_argument('--model_path', type=str, default='checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth',
                        help='MASt3R reconstruction checkpoint')
    parser.add_argument('--retrieval_model_path', type=str,
                        default='checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth',
                        help='MASt3R retrieval checkpoint')
    parser.add_argument('--cache_dir', type=str, default='outputs/.cache/mast3r',
                        help='Temporary reconstruction cache directory')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    
    try:
        resolution = 1 if args.resolution in (None, "") else int(args.resolution)
    except ValueError:
        raise ValueError(f"resolution must be omitted or an integer; got {args.resolution}")
    
    # 配置参数
    config = Config()
    config.scenegraph_type = args.scenegraph_type
    config.winsize = args.winsize
    config.refid = args.refid
    config.min_conf_thr = args.min_conf_thr
    config.lr1 = args.lr1
    config.niter1 = args.niter1
    config.lr2 = args.lr2
    config.niter2 = args.niter2
    config.model_path = args.model_path
    config.retrieval_model_path = args.retrieval_model_path
    config.cache_dir = args.cache_dir
    
    # 初始化重建器
    reconstructor = MASt3R(config)
    
    # 构建图像路径
    image_dir = resolve_image_folder(args.data_dir, resolution)
    image_paths = glob(os.path.join(image_dir, '*.JPG')) + glob(os.path.join(image_dir, '*.jpg')) + \
                  glob(os.path.join(image_dir, '*.png')) + glob(os.path.join(image_dir, '*.PNG'))
    image_paths = sorted(image_paths)
    
    # 从data_dir提取数据集名称
    dataset_name = os.path.basename(args.data_dir.rstrip('/'))
    
    # 生成输出文件名后缀: scenegraph_type缩写_winsize_refid
    sg_abbrev = get_scenegraph_abbrev(args.scenegraph_type)
    filename_suffix = f"{sg_abbrev}_{args.winsize}_{args.refid}"
    
    # 确定保存路径
    if args.raw_save_path is not None:
        raw_save_path = args.raw_save_path
    else:
        raw_save_path = os.path.join(args.output_dir, dataset_name, f'raw_reconstruction_result_{filename_suffix}.pth')
    os.makedirs(os.path.dirname(raw_save_path), exist_ok=True)
        
    if not image_paths:
        print(f"No images found in {image_dir}")
    else:
        print(f"Found {len(image_paths)} images")
        print(f"Pair-graph settings: type={args.scenegraph_type}, winsize={args.winsize}, refid={args.refid}")
        
        try:
            # 执行重建(自动保存原始结果)
            
            pts3d, colors, confidences, _, _ = reconstructor.reconstruct(
                image_paths, 
                save_raw=True,  # 保存原始重建结果
                raw_save_path=raw_save_path,  # 指定保存路径
                save_post=False,  # 保存后处理重建结果
                post_save_path=None  # 不保存后处理结果
            )
            
            print("\nReconstruction:")
            print(f"- 3D points: {pts3d.shape}")
            print(f"- Colors: {colors.shape}")
            print(f"- Confidence: {confidences.shape}")
            print(f"- Output: {raw_save_path}")
        except Exception as e:
            print(f"Reconstruction failed: {e}")
            import traceback
            traceback.print_exc()
