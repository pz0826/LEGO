import json
import math
import os
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import tyro
import viser
from sklearn.decomposition import PCA
from lego.data.colmap_direct import Dataset, Parser
from lego.data.trajectory import generate_interpolated_path
from lego.levels import checkpoint_scene_levels
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from .common import (
    AppearanceOptModule,
    CameraOptModule,
    filter_finite_splats,
    knn,
    rgb_to_sh,
    set_random_seed,
)
from .hierarchy_loss import compute_hiera_feature_loss
from lego.viewer.controls import GsplatViewer, GsplatRenderTabState
from gsplat.rendering import rasterization_2dgs, rasterization_2dgs_inria_wrapper
from gsplat.strategy import DefaultStrategy
from nerfview import CameraState, RenderTabState, apply_float_colormap
from gsplat import export_splats

@dataclass
class Config:
    # Disable viewer
    disable_viewer: bool = False
    # Path to the .pt file. If provide, it will skip training and render a video
    ckpt: Optional[str] = None
    # Enable hierarchical feature training (only works when ckpt is provided)
    train_hiera: bool = True
    # SAM mask directory for hierarchical feature training
    sam_mask_dir: Optional[str] = None
    # Hierarchical feature dimension per level
    hiera_feat_dim: int = 8
    # Number of learned scene levels (1-8); scene level 0 is never trained
    hiera_levels: int = 8
    # Number of levels to sample per rendering
    hiera_k_levels: int = 4
    # Enable automatic training resume from checkpoint
    # 注意: 只有相同类型训练才会恢复优化器状态和进度
    # RGB->RGB 或 Hiera->Hiera: 完全恢复训练状态
    # RGB->Hiera: 只加载模型参数, 从0开始训练
    auto_resume: bool = True
    # Enable evaluation mode (split data into train/val)
    eval_mode: bool = False
    # 优化1: Weight for rendered feature norm regularization loss
    rfn_weight: float = 1
    # 优化1: Enable RFN loss (useful when point features are not pre-normalized)
    enable_rfn_loss: bool = True
    # 优化2: Enable point feature norm loss (minimizes distance between feature norm and 1)
    enable_point_norm_loss: bool = False
    # 优化2: Weight for point feature norm loss
    point_norm_weight: float = 1.0
    # 优化3: Enable KNN feature smoothing
    hiera_smooth: bool = True
    # 优化4 (Experimental): Enable L2 distance loss for positive pairs
    enable_l2_loss: bool = True
    # 优化4: L2 distance loss weight for positive pairs
    l2_weight: float = 0.5
    # 优化5: Enable point norm regularization per level
    enable_point_norm: bool = False

    # Path to the Mip-NeRF 360 dataset
    data_dir: str = "data/example"
    # Downsample factor for the dataset
    data_factor: int = 2
    # Directory to save results
    result_dir: str = "outputs/example"
    # Every N images there is a test image
    test_every: int = 30
    # Random crop size for training  (experimental)
    patch_size: Optional[int] = None
    # A global scaler that applies to the scene size related parameters
    global_scale: float = 1.0
    # Normalize the world space
    normalize_world_space: bool = True

    # Port for the viewer server
    port: int = 8080

    # Batch size for training. Learning rates are scaled automatically
    batch_size: int = 1
    # A global factor to scale the number of training steps
    steps_scaler: float = 1.0

    # Number of training steps
    max_steps: int = 10_000
    # Steps to evaluate the model
    eval_steps: List[int] = field(default_factory=lambda: [i for i in range(1000, 10_000, 1000)])
    # Steps to save the model
    save_steps: List[int] = field(default_factory=lambda: [7_000, 30_000])
    # Whether to save ply file (storage size can be large)
    save_ply: bool = False
    # Steps to save the model as ply
    ply_steps: List[int] = field(default_factory=lambda: [7_000, 30_000])
    
    # Initialization strategy
    init_type: str = "sfm"
    # Initial number of GSs. Ignored if using sfm
    init_num_pts: int = 100_000
    # Initial extent of GSs as a multiple of the camera extent. Ignored if using sfm
    init_extent: float = 3.0
    # Degree of spherical harmonics
    sh_degree: int = 3
    # Turn on another SH degree every this steps
    sh_degree_interval: int = 1000
    # Initial opacity of GS
    init_opa: float = 0.1
    # Initial scale of GS
    init_scale: float = 1.0
    # Weight for SSIM loss
    ssim_lambda: float = 0.2

    # Near plane clipping distance
    near_plane: float = 0.2
    # Far plane clipping distance
    far_plane: float = 200

    # GSs with opacity below this value will be pruned
    prune_opa: float = 0.05
    # GSs with image plane gradient above this value will be split/duplicated
    grow_grad2d: float = 0.0002
    # GSs with scale below this value will be duplicated. Above will be split
    grow_scale3d: float = 0.01
    # GSs with scale above this value will be pruned.
    prune_scale3d: float = 0.1

    # Start refining GSs after this iteration
    refine_start_iter: int = 500
    # Stop refining GSs after this iteration
    refine_stop_iter: int = 15_000
    # Reset opacities every this steps
    reset_every: int = 3000
    # Refine GSs every this steps
    refine_every: int = 100

    # Use packed mode for rasterization, this leads to less memory usage but slightly slower.
    packed: bool = False
    # Use sparse gradients for optimization. (experimental)
    sparse_grad: bool = False
    # Use absolute gradient for pruning. This typically requires larger --grow_grad2d, e.g., 0.0008 or 0.0006
    absgrad: bool = False
    # Anti-aliasing in rasterization. Might slightly hurt quantitative metrics.
    antialiased: bool = False
    # Whether to use revised opacity heuristic from arXiv:2404.06109 (experimental)
    revised_opacity: bool = True

    # Use random background for training to discourage transparency
    random_bkgd: bool = False

    # Enable camera optimization.
    pose_opt: bool = False
    # Learning rate for camera optimization
    pose_opt_lr: float = 1e-5
    # Regularization for camera optimization as weight decay
    pose_opt_reg: float = 1e-6
    # Add noise to camera extrinsics. This is only to test the camera pose optimization.
    pose_noise: float = 0.0

    # Enable appearance optimization. (experimental)
    app_opt: bool = False
    # Appearance embedding dimension
    app_embed_dim: int = 16
    # Learning rate for appearance optimization
    app_opt_lr: float = 1e-3
    # Regularization for appearance optimization as weight decay
    app_opt_reg: float = 1e-6

    # Enable depth loss. (experimental)
    depth_loss: bool = False
    # Weight for depth loss
    depth_lambda: float = 1e-2

    # Enable normal consistency loss. (Currently for 2DGS only)
    normal_loss: bool = False
    # Weight for normal loss
    normal_lambda: float = 5e-2
    # Iteration to start normal consistency regulerization
    normal_start_iter: int = 7_000

    # Distortion loss. (experimental)
    dist_loss: bool = False
    # Weight for distortion loss
    dist_lambda: float = 1e-2
    # Iteration to start distortion loss regulerization
    dist_start_iter: int = 3_000

    # Model for splatting.
    model_type: Literal["2dgs", "2dgs-inria"] = "2dgs"

    # Dump information to tensorboard every this steps
    tb_every: int = 10
    # Save training images to tensorboard
    tb_save_image: bool = False

    def adjust_steps(self, factor: float):
        self.eval_steps = [int(i * factor) for i in self.eval_steps]
        self.save_steps = [int(i * factor) for i in self.save_steps]
        self.ply_steps = [int(i * factor) for i in self.ply_steps]
        self.max_steps = int(self.max_steps * factor)
        self.sh_degree_interval = int(self.sh_degree_interval * factor)
        self.refine_start_iter = int(self.refine_start_iter * factor)
        self.refine_stop_iter = int(self.refine_stop_iter * factor)
        self.reset_every = int(self.reset_every * factor)
        self.refine_every = int(self.refine_every * factor)


def create_splats_with_optimizers(
    parser: Parser,
    init_type: str = "sfm",
    init_num_pts: int = 100_000,
    init_extent: float = 3.0,
    init_opacity: float = 0.1,
    init_scale: float = 1.0,
    scene_scale: float = 1.0,
    sh_degree: int = 3,
    sparse_grad: bool = False,
    batch_size: int = 1,
    feature_dim: Optional[int] = None,
    device: str = "cuda",
    # New parameters for hierarchical feature training
    train_hiera: bool = False,
    ckpt_path: Optional[str] = None,
    hiera_feat_dim: int = 16,
    hiera_levels: int = 16,
) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer]]:
    if init_type == "sfm":
        points = torch.from_numpy(parser.points).float()
        rgbs = torch.from_numpy(parser.points_rgb / 255.0).float()
    elif init_type == "random":
        points = init_extent * scene_scale * (torch.rand((init_num_pts, 3)) * 2 - 1)
        rgbs = torch.rand((init_num_pts, 3))
    else:
        raise ValueError("Please specify a correct init_type: sfm or random")

    N = points.shape[0]
    # Initialize the GS size to be the average dist of the 3 nearest neighbors
    dist2_avg = (knn(points, 4)[:, 1:] ** 2).mean(dim=-1)  # [N,]
    dist_avg = torch.sqrt(dist2_avg)
    scales = torch.log(dist_avg * init_scale).unsqueeze(-1).repeat(1, 3)  # [N, 3]
    quats = torch.rand((N, 4))  # [N, 4]
    opacities = torch.logit(torch.full((N,), init_opacity))  # [N,]

    params = [
        # name, value, lr
        ("means", torch.nn.Parameter(points), 1.6e-4 * scene_scale),
        ("scales", torch.nn.Parameter(scales), 5e-3),
        ("quats", torch.nn.Parameter(quats), 1e-3),
        ("opacities", torch.nn.Parameter(opacities), 5e-2),
    ]

    if feature_dim is None:
        # color is SH coefficients.
        colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))  # [N, K, 3]
        colors[:, 0, :] = rgb_to_sh(rgbs)
        params.append(("sh0", torch.nn.Parameter(colors[:, :1, :]), 2.5e-3))
        params.append(("shN", torch.nn.Parameter(colors[:, 1:, :]), 2.5e-3 / 20))
    else:
        # features will be used for appearance and view-dependent shading
        features = torch.rand(N, feature_dim)  # [N, feature_dim]
        params.append(("features", torch.nn.Parameter(features), 2.5e-3))
        colors = torch.logit(rgbs)  # [N, 3]
        params.append(("colors", torch.nn.Parameter(colors), 2.5e-3))

    splats = torch.nn.ParameterDict({n: v for n, v, _ in params}).to(device)
    
    # Handle hierarchical feature training
    if train_hiera:
        if ckpt_path is None:
            raise ValueError("train_hiera requires a checkpoint to be provided!")
        
        # Load checkpoint
        print("Loading checkpoint for hierarchical feature training...")
        ckpt = torch.load(ckpt_path, map_location=device)
        checkpoint_splats, dropped_splats = filter_finite_splats(ckpt["splats"])
        if dropped_splats:
            print(
                f"Dropped {dropped_splats} non-finite splats before hierarchical "
                "feature training"
            )
        ckpt["splats"] = checkpoint_splats
        
        # Load existing parameters from checkpoint
        # 注意: 这里加载的是模型参数, 优化器状态等训练状态会在train()函数中恢复
        for k in splats.keys():
            if k in ckpt["splats"]:
                splats[k].data = ckpt["splats"][k]
        
        # Add hierarchical feature parameters
        N = len(splats["means"])
        
        # Initialize or load hiera_feat: [N, hiera_levels, hiera_feat_dim]
        if "hiera_feat" in ckpt["splats"]:
            checkpoint_scene_levels(ckpt, ckpt["splats"]["hiera_feat"].shape[1])
            loaded_feat = ckpt["splats"]["hiera_feat"]
            # Check if loaded feature has the correct shape
            if loaded_feat.shape == (N, hiera_levels, hiera_feat_dim):
                print("Found existing hiera_feat in checkpoint with matching shape, loading...")
                splats["hiera_feat"] = torch.nn.Parameter(loaded_feat)
            else:
                print(f"Warning: checkpoint hiera_feat shape {loaded_feat.shape} doesn't match expected {(N, hiera_levels, hiera_feat_dim)}")
                print("Initializing new hiera_feat...")
                hiera_feat = torch.randn(N, hiera_levels, hiera_feat_dim, device=device)
                splats["hiera_feat"] = torch.nn.Parameter(hiera_feat)
        else:
            print(f"Initializing new hiera_feat with shape [{N}, {hiera_levels}, {hiera_feat_dim}]...")
            hiera_feat = torch.randn(N, hiera_levels, hiera_feat_dim, device=device)
            splats["hiera_feat"] = torch.nn.Parameter(hiera_feat)
        
        # Set all parameters except hiera_feat to not require gradients
        for k, param in splats.items():
            if k != "hiera_feat":
                param.requires_grad = False
                print(f"Set {k} to requires_grad=False for feature training")
        
        # Create optimizer only for hiera_feat
        optimizers = {
            "hiera_feat": torch.optim.Adam(
                [splats["hiera_feat"]], 
                lr=2.5e-3 * math.sqrt(batch_size)
            ),
        }
        
        print(f"Hierarchical feature training initialized with feature dim: {hiera_feat_dim}")
        print("Auto-resume restores optimizer state and training progress when enabled.")
    else:
        # Normal training: create optimizers for all parameters
        # Scale learning rate based on batch size, reference:
        # https://www.cs.princeton.edu/~smalladi/blog/2024/01/22/SDEs-ScalingRules/
        # Note that this would not make the training exactly equivalent, see
        # https://arxiv.org/pdf/2402.18824v1
        optimizers = {
            name: (torch.optim.SparseAdam if sparse_grad else torch.optim.Adam)(
                [{"params": splats[name], "lr": lr * math.sqrt(batch_size)}],
                eps=1e-15 / math.sqrt(batch_size),
                betas=(1 - batch_size * (1 - 0.9), 1 - batch_size * (1 - 0.999)),
            )
            for name, _, lr in params
        }
    
    return splats, optimizers


class Runner:
    """Engine for training and testing."""

    def __init__(self, cfg: Config) -> None:
        set_random_seed(42)

        self.cfg = cfg
        self.device = "cuda"

        # Where to dump results.
        os.makedirs(cfg.result_dir, exist_ok=True)

        # Setup output directories.
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.stats_dir = f"{cfg.result_dir}/stats"
        os.makedirs(self.stats_dir, exist_ok=True)
        self.render_dir = f"{cfg.result_dir}/renders"
        os.makedirs(self.render_dir, exist_ok=True)
        self.ply_dir = f"{cfg.result_dir}/ply"
        os.makedirs(self.ply_dir, exist_ok=True)

        # Tensorboard
        self.writer = SummaryWriter(log_dir=f"{cfg.result_dir}/tb")

        # Load data: Training data should contain initial points and colors.
        # Add SAM mask support for hierarchical feature training
        sam_mask_dir = cfg.sam_mask_dir if cfg.train_hiera else None
        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
            normalize=cfg.normalize_world_space,
            test_every=cfg.test_every,
            sam_mask_dir=sam_mask_dir,
        )
        self.trainset = Dataset(
            self.parser,
            split="train",
            patch_size=cfg.patch_size,
            load_depths=cfg.depth_loss,
            load_hiera_masks=cfg.train_hiera,
            eval_mode=cfg.eval_mode,
            max_scene_level=cfg.hiera_levels,
        )
        self.valset = Dataset(self.parser, split="val", eval_mode=cfg.eval_mode)
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print("Scene scale:", self.scene_scale)

        # Model
        feature_dim = 32 if cfg.app_opt else None
        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_type=cfg.init_type,
            init_num_pts=cfg.init_num_pts,
            init_extent=cfg.init_extent,
            init_opacity=cfg.init_opa,
            init_scale=cfg.init_scale,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            sparse_grad=cfg.sparse_grad,
            batch_size=cfg.batch_size,
            feature_dim=feature_dim,
            device=self.device,
            # Hierarchical feature training parameters
            train_hiera=cfg.train_hiera,
            ckpt_path=cfg.ckpt,
            hiera_feat_dim=cfg.hiera_feat_dim,
            hiera_levels=cfg.hiera_levels,
        )
        print("Model initialized. Number of GS:", len(self.splats["means"]))
        self.model_type = cfg.model_type
        
        # Override some config settings for feature training
        if cfg.train_hiera:
            cfg.depth_loss = False
            cfg.normal_loss = False
            cfg.dist_loss = False
            print("Disabled geometry losses for feature training")

        if self.model_type == "2dgs":
            key_for_gradient = "gradient_2dgs"
        else:
            key_for_gradient = "means2d"

        # Densification Strategy
        self.strategy = DefaultStrategy(
            verbose=False,
            prune_opa=cfg.prune_opa,
            grow_grad2d=cfg.grow_grad2d,
            grow_scale3d=cfg.grow_scale3d,
            prune_scale3d=cfg.prune_scale3d,
            # refine_scale2d_stop_iter=4000, # splatfacto behavior
            refine_start_iter=cfg.refine_start_iter,
            refine_stop_iter=cfg.refine_stop_iter,
            reset_every=cfg.reset_every,
            refine_every=cfg.refine_every,
            absgrad=cfg.absgrad,
            revised_opacity=cfg.revised_opacity,
            key_for_gradient=key_for_gradient,
        )
        self.strategy.check_sanity(self.splats, self.optimizers)
        self.strategy_state = self.strategy.initialize_state()

        self.pose_optimizers = []
        if cfg.pose_opt:
            self.pose_adjust = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_adjust.zero_init()
            self.pose_optimizers = [
                torch.optim.Adam(
                    self.pose_adjust.parameters(),
                    lr=cfg.pose_opt_lr * math.sqrt(cfg.batch_size),
                    weight_decay=cfg.pose_opt_reg,
                )
            ]

        if cfg.pose_noise > 0.0:
            self.pose_perturb = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_perturb.random_init(cfg.pose_noise)

        self.app_optimizers = []
        if cfg.app_opt:
            self.app_module = AppearanceOptModule(
                len(self.trainset), feature_dim, cfg.app_embed_dim, cfg.sh_degree
            ).to(self.device)
            # initialize the last layer to be zero so that the initial output is zero.
            torch.nn.init.zeros_(self.app_module.color_head[-1].weight)
            torch.nn.init.zeros_(self.app_module.color_head[-1].bias)
            self.app_optimizers = [
                torch.optim.Adam(
                    self.app_module.embeds.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size) * 10.0,
                    weight_decay=cfg.app_opt_reg,
                ),
                torch.optim.Adam(
                    self.app_module.color_head.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size),
                ),
            ]

        # Losses & Metrics.
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True).to(
            self.device
        )

        # Viewer
        if not self.cfg.disable_viewer:
            self.server = viser.ViserServer(port=cfg.port, verbose=False)
            self.viewer = GsplatViewer(
                server=self.server,
                render_fn=self._viewer_render_fn,
                output_dir=Path(cfg.result_dir),
                mode="training",
            )

    def rasterize_splats(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        **kwargs,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Dict]:
        means = self.splats["means"]  # [N, 3]
        # quats = F.normalize(self.splats["quats"], dim=-1)  # [N, 4]
        # rasterization does normalization internally
        quats = self.splats["quats"]  # [N, 4]
        scales = torch.exp(self.splats["scales"])  # [N, 3]
        opacities = torch.sigmoid(self.splats["opacities"])  # [N,]

        image_ids = kwargs.pop("image_ids", None)
        
        # Handle hierarchical feature rendering
        if self.cfg.train_hiera:
            # hiera_feat shape: [N, hiera_levels, hiera_feat_dim]
            hiera_feat = self.splats["hiera_feat"]  # [N, 8, 8]
            N, num_levels, feat_dim = hiera_feat.shape
            
            frame_scene_levels = kwargs.pop("frame_scene_levels", None)
            
            # Randomly select k levels from frame's unique levels
            k = min(self.cfg.hiera_k_levels, num_levels)
            
            if frame_scene_levels is not None and len(frame_scene_levels) > 0:
                if frame_scene_levels.device != means.device:
                    frame_scene_levels = frame_scene_levels.to(means.device)
                
                # Remove batch dimension if present
                if frame_scene_levels.dim() > 1:
                    frame_scene_levels = frame_scene_levels.squeeze(0)
                
                # 🔧 Filter out levels that exceed num_levels (important when hiera_levels < 8)
                # SAM masks encode level 1-8, but if hiera_levels=4, we can only use levels 1-4
                valid_mask = (frame_scene_levels >= 1) & (frame_scene_levels <= num_levels)
                frame_scene_levels = frame_scene_levels[valid_mask]
                
                available_scene_levels = frame_scene_levels
                
                if len(available_scene_levels) < k:
                    # If needed, pad with random scene levels from 1..num_levels.
                    all_levels = torch.arange(1, num_levels + 1, device=means.device)
                    remaining = k - len(available_scene_levels)
                    mask = torch.ones(num_levels, dtype=torch.bool, device=means.device)
                    available_level_indices = (available_scene_levels - 1).long()
                    mask[available_level_indices] = False
                    other_levels = all_levels[mask]
                    if len(other_levels) > 0:
                        extra_indices = torch.randperm(len(other_levels), device=means.device)[:remaining]
                        extra_levels = other_levels[extra_indices]
                        available_scene_levels = torch.cat(
                            [available_scene_levels, extra_levels]
                        )
                
                # Randomly select k from available levels (ensure we get exactly k levels)
                if len(available_scene_levels) >= k:
                    perm = torch.randperm(len(available_scene_levels), device=means.device)[:k]
                    selected_scene_levels = available_scene_levels[perm]
                else:
                    selected_scene_levels = available_scene_levels
                
                if selected_scene_levels.dim() > 1:
                    selected_scene_levels = selected_scene_levels.squeeze()
                
                selected_level_indices = (selected_scene_levels - 1).long()
            else:
                available_scene_levels = torch.arange(1, num_levels + 1, device=means.device)
                selected_level_indices = torch.randperm(num_levels, device=means.device)[:k]
                selected_scene_levels = available_scene_levels[selected_level_indices]
            
            # Debug: verify dimensions and fix any scalar tensors
            if torch.is_tensor(selected_level_indices) and selected_level_indices.dim() == 0:
                # If scalar, convert to 1D tensor
                selected_level_indices = selected_level_indices.unsqueeze(0)
            
            # Ensure selected_level_indices is 1D (remove any extra dimensions)
            if torch.is_tensor(selected_level_indices) and selected_level_indices.dim() > 1:
                selected_level_indices = selected_level_indices.squeeze()
            
            if torch.is_tensor(selected_scene_levels) and selected_scene_levels.dim() > 1:
                selected_scene_levels = selected_scene_levels.squeeze()
            
            # Extract and concatenate features from selected levels
            selected_features = hiera_feat[:, selected_level_indices, :]  # [N, k, feat_dim]
            
            # Verify the extracted features have correct shape
            if selected_features.dim() == 2:
                # If we got [N, feat_dim], add the k dimension
                selected_features = selected_features.unsqueeze(1)  # [N, 1, feat_dim]
            
            # Update k based on actual selected features shape
            actual_k = selected_features.shape[1]  # Get the actual number of levels selected
            
            # Apply KNN smoothing per level if enabled
            if self.cfg.hiera_smooth:
                smoothed_features = []
                for i in range(actual_k):
                    level_feat = selected_features[:, i, :]  # [N, feat_dim]
                    smoothed_feat = self._knn_smooth_features(
                        points=means,  # [N, 3]
                        features=level_feat,  # [N, feat_dim]
                        K=8,
                        dropout=0.5,
                    )
                    if self.cfg.enable_point_norm:
                        smoothed_feat = smoothed_feat / (smoothed_feat.norm(dim=1, keepdim=True) + 1e-9)
                    smoothed_features.append(smoothed_feat)
                selected_features = torch.stack(smoothed_features, dim=1)  # [N, actual_k, feat_dim]
            
            # Concatenate features to form the final color input
            colors = selected_features.reshape(N, actual_k * feat_dim)  # [N, actual_k*feat_dim]
        elif self.cfg.app_opt:
            colors = self.app_module(
                features=self.splats["features"],
                embed_ids=image_ids,
                dirs=means[None, :, :] - camtoworlds[:, None, :3, 3],
                sh_degree=kwargs.pop("sh_degree", self.cfg.sh_degree),
            )
            colors = colors + self.splats["colors"]
            colors = torch.sigmoid(colors)
        else:
            colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)  # [N, K, 3]

        assert self.cfg.antialiased is False, "Antialiased is not supported for 2DGS"

        if self.model_type == "2dgs":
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
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=torch.linalg.inv(camtoworlds),  # [C, 4, 4]
                Ks=Ks,  # [C, 3, 3]
                width=width,
                height=height,
                packed=self.cfg.packed,
                absgrad=self.cfg.absgrad,
                sparse_grad=self.cfg.sparse_grad,
                **kwargs,
            )
        elif self.model_type == "2dgs-inria":
            renders, info = rasterization_2dgs_inria_wrapper(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=torch.linalg.inv(camtoworlds),  # [C, 4, 4]
                Ks=Ks,  # [C, 3, 3]
                width=width,
                height=height,
                packed=self.cfg.packed,
                absgrad=self.cfg.absgrad,
                sparse_grad=self.cfg.sparse_grad,
                **kwargs,
            )
            render_colors, render_alphas = renders
            render_normals = info["normals_rend"]
            normals_from_depth = info["normals_surf"]
            render_distort = info["render_distloss"]
            render_median = render_colors[..., 3]
        
        # Keep public 1-based scene levels in the rasterization metadata.
        if self.cfg.train_hiera:
            info["selected_scene_levels"] = selected_scene_levels

        return (
            render_colors,
            render_alphas,
            render_normals,
            normals_from_depth,
            render_distort,
            render_median,
            info,
        )

    def _knn_smooth_features(self, points: Tensor, features: Tensor, K: int = 16, dropout: float = 0.5) -> Tensor:
        """
        基于空间距离的K近邻平滑: 对每个点, 取K个最近邻的特征(L2归一化后)求均值。
        - 使用缓存避免重复计算KNN索引；当K改变或点数变化时重新计算。
        - dropout∈(0,1)时, 从K个邻居中随机选取int(K*dropout)个用于求均值。
        """
        if K <= 1:
            return features

        assert dropout < 0 or int(K * dropout) >= 1, "Invalid dropout; int(K*dropout) must be >= 1 when 0<dropout<1"

        # 缓存最近邻索引, 避免重复构图
        if not hasattr(self, "_hiera_feature_smooth_map"):
            self._hiera_feature_smooth_map = None

        need_recompute = (
            self._hiera_feature_smooth_map is None
            or self._hiera_feature_smooth_map.get("K", None) != K
            or self._hiera_feature_smooth_map.get("N", None) != points.shape[0]
        )

        if need_recompute:
            with torch.no_grad():
                # Spatial points are only 3D, so a CPU KD-tree avoids a hard
                # PyTorch3D/CUDA ABI dependency and is built only once.
                from sklearn.neighbors import NearestNeighbors

                points_np = points.detach().cpu().numpy()
                neighbors = NearestNeighbors(n_neighbors=K, algorithm="kd_tree", n_jobs=-1)
                neighbors.fit(points_np)
                _, idx_np = neighbors.kneighbors(points_np, return_distance=True)
                idx = torch.from_numpy(idx_np).to(points.device)
                # idx: [N, K]
                self._hiera_feature_smooth_map = {"K": K, "N": points.shape[0], "idx": idx}

        idx = self._hiera_feature_smooth_map["idx"]  # [N, K]

        # 特征单位化后再平均
        normed = torch.nn.functional.normalize(features, dim=-1, p=2)

        if 0 < dropout < 1:
            # 随机选择子集邻居(对所有点使用相同的子集索引, 避免为每个点生成不同掩码的额外开销)
            select_cols = torch.randperm(K, device=normed.device)[: int(K * dropout)]
            sel_idx = idx[:, select_cols]  # [N, K']
            smoothed = normed[sel_idx, :].mean(dim=1)  # [N, F]
        else:
            smoothed = normed[idx, :].mean(dim=1)  # [N, F]

        return smoothed

    def train(self):
        cfg = self.cfg
        device = self.device

        # 生成训练会话的时间戳(用于避免batch训练时文件覆盖)
        self.train_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"Training session: {self.train_timestamp}")

        # Dump cfg.
        with open(f"{cfg.result_dir}/cfg.json", "w") as f:
            json.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        init_step = 0
        
        # 🔄 检查是否需要从checkpoint恢复训练状态
        # 相同类型训练恢复优化器状态+训练进度: RGB->RGB 或 Hiera->Hiera
        # 跨类型(RGB -> Hiera)跳过该步骤, 从0开始训练
        if cfg.auto_resume and cfg.ckpt and os.path.exists(cfg.ckpt):
            ckpt = torch.load(cfg.ckpt, map_location=device)
            
            # 检查checkpoint的训练类型
            ckpt_is_hiera = "hiera_feat" in ckpt.get("splats", {})
            current_is_hiera = cfg.train_hiera
            
            # 只有同类型训练才恢复训练状态
            same_training_type = ckpt_is_hiera == current_is_hiera
            
            if same_training_type:
                mode = "hierarchical feature" if current_is_hiera else "RGB"
                print(f"Resuming {mode} training from {cfg.ckpt}")
                init_step = ckpt.get("step", 0) + 1  # 从下一步开始
                
                # 注意: 模型参数已在create_splats_with_optimizers中加载, 这里只恢复训练状态
                
                # 恢复优化器状态
                if "optimizers" in ckpt:
                    for name, opt in self.optimizers.items():
                        if name in ckpt["optimizers"]:
                            opt.load_state_dict(ckpt["optimizers"][name])
                            print(f"Restored optimizer: {name}")
                
                # 恢复pose优化器状态
                if "pose_optimizers" in ckpt and self.pose_optimizers:
                    for i, opt in enumerate(self.pose_optimizers):
                        if i < len(ckpt["pose_optimizers"]):
                            opt.load_state_dict(ckpt["pose_optimizers"][i])
                            print(f"Restored pose optimizer: {i}")
                
                # 恢复appearance优化器状态
                if "app_optimizers" in ckpt and self.app_optimizers:
                    for i, opt in enumerate(self.app_optimizers):
                        if i < len(ckpt["app_optimizers"]):
                            opt.load_state_dict(ckpt["app_optimizers"][i])
                            print(f"Restored appearance optimizer: {i}")
                
                # 恢复策略状态
                if "strategy_state" in ckpt and hasattr(self, 'strategy_state'):
                    self.strategy_state = ckpt["strategy_state"]
                    print("Restored strategy state.")
                
                print(f"Resume complete: step {init_step} of {max_steps}.")
            else:
                training_transition = f"{'RGB' if not ckpt_is_hiera else 'Hiera'} -> {'Hiera' if current_is_hiera else 'RGB'}"
                print(f"Starting {training_transition} from model weights in {cfg.ckpt}")
                print("Optimizer state is reset for the new training mode.")
                init_step = 0  # 跨类型训练从0开始

        schedulers = []
        if not cfg.train_hiera:
            schedulers.append(
                # means has a learning rate schedule, that end at 0.01 of the initial value
                torch.optim.lr_scheduler.ExponentialLR(
                    self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
                ),
            )
            if cfg.pose_opt:
                # pose optimization has a learning rate schedule
                schedulers.append(
                    torch.optim.lr_scheduler.ExponentialLR(
                        self.pose_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                    )
                )
            
            # 🔄 如果从同类型checkpoint恢复, 需要调整学习率调度器到正确的步数
            if init_step > 0:
                for scheduler in schedulers:
                    for _ in range(init_step):
                        scheduler.step()
                print(f"Advanced learning-rate schedulers to step {init_step}.")

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=1, # 4 for default
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        # Training loop.
        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps), initial=init_step, total=max_steps)
        
        # 🔄 如果从同类型checkpoint恢复, 更新进度条描述
        if init_step > 0:
            pbar.set_description(f"恢复训练 (从第 {init_step} 步)")
        
        for step in pbar:
            if not cfg.disable_viewer:
                while self.viewer.state == "paused":
                    time.sleep(0.01)
                self.viewer.lock.acquire()
                tic = time.time()

            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            camtoworlds = camtoworlds_gt = data["camtoworld"].to(device)  # [1, 4, 4]
            Ks = data["K"].to(device)  # [1, 3, 3]
            pixels = data["image"].to(device) / 255.0  # [1, H, W, 3]
            num_train_rays_per_step = (
                pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
            )
            image_ids = data["image_id"].to(device)
            if cfg.depth_loss:
                points = data["points"].to(device)  # [1, M, 2]
                depths_gt = data["depths"].to(device)  # [1, M]

            height, width = pixels.shape[1:3]

            if cfg.pose_noise:
                camtoworlds = self.pose_perturb(camtoworlds, image_ids)

            if cfg.pose_opt:
                camtoworlds = self.pose_adjust(camtoworlds, image_ids)

            # sh schedule
            if cfg.train_hiera:
                sh_degree_to_use = None
            else:
                sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            if cfg.train_hiera:
                render_mode = "RGB"
            elif cfg.depth_loss:
                render_mode = "RGB+ED"
            else:
                render_mode = "RGB+D"
            
            # Prepare kwargs for rasterization
            raster_kwargs = {
                "camtoworlds": camtoworlds,
                "Ks": Ks,
                "width": width,
                "height": height,
                "sh_degree": sh_degree_to_use,
                "near_plane": cfg.near_plane,
                "far_plane": cfg.far_plane,
                "image_ids": image_ids,
                "render_mode": render_mode,
                "distloss": self.cfg.dist_loss,
            }
            
            if cfg.train_hiera and "frame_scene_levels" in data:
                frame_scene_levels = data["frame_scene_levels"]
                if isinstance(frame_scene_levels, np.ndarray):
                    frame_scene_levels = torch.from_numpy(frame_scene_levels).to(device)
                raster_kwargs["frame_scene_levels"] = frame_scene_levels
            
            # forward
            (
                renders,
                alphas,
                normals,
                normals_from_depth,
                render_distort,
                render_median,
                info,
            ) = self.rasterize_splats(**raster_kwargs)
            if renders.shape[-1] == 4:
                colors, depths = renders[..., 0:3], renders[..., 3:4]
            else:
                colors, depths = renders, None

            if cfg.random_bkgd:
                bkgd = torch.rand(1, 3, device=device)
                colors = colors + bkgd * (1.0 - alphas)

            if not cfg.train_hiera:
                self.strategy.step_pre_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                )
            
            masks = data["mask"].to(device) if "mask" in data else None
            if masks is not None:
                pixels = pixels * masks[..., None]
                colors = colors * masks[..., None]

            # loss
            if cfg.train_hiera:
                # Use hierarchical feature loss for feature training
                hiera_masks = data.get("hiera_masks", None)
                selected_scene_levels = info.get("selected_scene_levels", None)
                
                if hiera_masks is not None and selected_scene_levels is not None:
                    # 优化1: add RFN loss
                    # 优化4: two-stage training, first learn big mask, then learn small mask
                    # 分batch计算: 采样6000个像素, 分3个batch(每个2000)进行计算
                    if step < 5000:
                        loss_dict = compute_hiera_feature_loss(
                            hiera_masks, colors, selected_scene_levels, device=device,
                            n=12000, batch_size=1000, sample_mode="sample_mix",  # 12000/1500 by default 12000/1200 for llff
                            enable_reweight=True, compute_l2_loss=cfg.enable_l2_loss, compute_hard_pair=False
                        )
                    else:
                        loss_dict = compute_hiera_feature_loss(
                            hiera_masks, colors, selected_scene_levels, device=device,
                            n=12000, batch_size=1000, sample_mode="sample_mix",  # 12000 1500 by default
                            enable_reweight=True, compute_l2_loss=cfg.enable_l2_loss, compute_hard_pair=False
                        )
                    
                    # 提取各个loss项
                    contrastive_loss = loss_dict['contrastive_loss']
                    rfn_loss = loss_dict['rfn_loss']
                    
                    # 计算总的分层特征loss
                    if cfg.enable_rfn_loss:
                        loss = contrastive_loss + cfg.rfn_weight * rfn_loss
                    else:
                        loss = contrastive_loss
                    
                    # 优化4: 添加L2 loss(如果启用)
                    if cfg.enable_l2_loss:
                        l2_loss = loss_dict['l2_loss']
                        loss = loss + cfg.l2_weight * l2_loss
                    
                    # 优化2: 添加点特征范数loss(最小化特征范数与1的距离)
                    # 现在对每个level的8维特征分别计算
                    point_norm_loss = torch.tensor(0.0, device=device)
                    if cfg.enable_point_norm_loss:
                        # hiera_feat: [N, hiera_levels, hiera_feat_dim]
                        point_features = self.splats["hiera_feat"]  # [N, 8, 8]
                        # 计算每个level每个点特征的范数: [N, hiera_levels]
                        feature_norms = point_features.norm(dim=2, p=2)  # [N, hiera_levels]
                        # 计算范数与1的L2距离, 对所有level求平均
                        point_norm_loss = ((feature_norms - 1.0) ** 2).mean()
                        loss = loss + cfg.point_norm_weight * point_norm_loss
                    
                    # Initialize other loss variables for logging
                    l1loss = torch.tensor(0.0, device=device)
                    ssimloss = torch.tensor(0.0, device=device)
                else:
                    raise ValueError(
                        "No hiera_masks or selected_scene_levels found for feature training"
                    )
            else:
                # Original RGB loss
                l1loss = F.l1_loss(colors, pixels)
                ssimloss = 1.0 - self.ssim(
                    pixels.permute(0, 3, 1, 2), colors.permute(0, 3, 1, 2)
                )
                loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
                
            if cfg.depth_loss:
                # query depths from depth map
                points = torch.stack(
                    [
                        points[:, :, 0] / (width - 1) * 2 - 1,
                        points[:, :, 1] / (height - 1) * 2 - 1,
                    ],
                    dim=-1,
                )  # normalize to [-1, 1]
                grid = points.unsqueeze(2)  # [1, M, 1, 2]
                depths = F.grid_sample(
                    depths.permute(0, 3, 1, 2), grid, align_corners=True
                )  # [1, 1, M, 1]
                depths = depths.squeeze(3).squeeze(1)  # [1, M]
                # calculate loss in disparity space
                disp = torch.where(depths > 0.0, 1.0 / depths, torch.zeros_like(depths))
                disp_gt = 1.0 / depths_gt  # [1, M]
                depthloss = F.l1_loss(disp, disp_gt) * self.scene_scale
                loss += cfg.depth_lambda * depthloss 

            if cfg.normal_loss:
                if step > cfg.normal_start_iter:
                    curr_normal_lambda = cfg.normal_lambda
                else:
                    curr_normal_lambda = 0.0
                # normal consistency loss
                normals = normals.squeeze(0).permute((2, 0, 1))
                normals_from_depth *= alphas.squeeze(0).detach()
                if len(normals_from_depth.shape) == 4:
                    normals_from_depth = normals_from_depth.squeeze(0)
                normals_from_depth = normals_from_depth.permute((2, 0, 1))
                normalloss = (1 - (normals * normals_from_depth).sum(dim=0))[None].mean()
                loss += curr_normal_lambda * normalloss

            if cfg.dist_loss:
                if step > cfg.dist_start_iter:
                    curr_dist_lambda = cfg.dist_lambda
                else:
                    curr_dist_lambda = 0.0
                distloss = render_distort.mean()
                loss += distloss * curr_dist_lambda

            loss.backward()
            
            if step % 10 == 0:
                desc = {
                    "loss": f"{loss.item():.3f}"
                }
                if cfg.train_hiera:
                    desc["loss"] = f"{loss.item():.6f}"
                    desc["hiera loss"] = f"{contrastive_loss.item():.6f}"
                    desc["RFN"] = f"{rfn_loss.item():.6f}"
                    if cfg.enable_point_norm_loss:
                        desc["PNL"] = f"{point_norm_loss.item():.6f}"
                    if cfg.enable_l2_loss:
                        desc["L2"] = f"{l2_loss.item():.6f}"
                if cfg.depth_loss:
                    desc["depth loss"] = f"{depthloss.item():.6f}"
                if cfg.normal_loss:
                    desc["normal loss"] = f"{normalloss.item():.6f}"
                if cfg.dist_loss:
                    desc["dist loss"] = f"{distloss.item():.6f}"
                if cfg.pose_opt and cfg.pose_noise:
                    # monitor the pose error if we inject noise
                    pose_err = F.l1_loss(camtoworlds_gt, camtoworlds)
                    desc["pose err"] = f"{pose_err.item():.6f}"
                pbar.set_postfix(desc)

            if cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                if cfg.train_hiera:
                    self.writer.add_scalar("train/loss", loss.item(), step)
                    self.writer.add_scalar("train/hiera_loss", contrastive_loss.item(), step)
                    self.writer.add_scalar("train/RFN_loss", rfn_loss.item(), step)
                    if cfg.enable_point_norm_loss:
                        self.writer.add_scalar("train/point_norm_loss", point_norm_loss.item(), step)
                    if cfg.enable_l2_loss:
                        self.writer.add_scalar("train/l2_loss", l2_loss.item(), step)
                else:
                    self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                    self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
                if cfg.depth_loss:
                    self.writer.add_scalar("train/depthloss", depthloss.item(), step)
                if cfg.normal_loss:
                    self.writer.add_scalar("train/normalloss", normalloss.item(), step)
                if cfg.dist_loss:
                    self.writer.add_scalar("train/distloss", distloss.item(), step)
                self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
                self.writer.add_scalar("train/mem", mem, step)
                if cfg.tb_save_image:
                    canvas = (
                        torch.cat([pixels, colors[..., :3]], dim=2)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    canvas = canvas.reshape(-1, *canvas.shape[2:])
                    self.writer.add_image("train/render", canvas, step)
                self.writer.flush()

            if not cfg.train_hiera: # don't need to densify GS for feature training
                self.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    packed=cfg.packed,
                )

            # Turn Gradients into Sparse Tensor before running optimizer
            if cfg.sparse_grad:
                assert cfg.packed, "Sparse gradients only work with packed mode."
                gaussian_ids = info["gaussian_ids"]
                for k in self.splats.keys():
                    grad = self.splats[k].grad
                    if grad is None or grad.is_sparse:
                        continue
                    self.splats[k].grad = torch.sparse_coo_tensor(
                        indices=gaussian_ids[None],  # [1, nnz]
                        values=grad[gaussian_ids],  # [nnz, ...]
                        size=self.splats[k].size(),  # [N, ...]
                        is_coalesced=len(Ks) == 1,
                    )

            # optimize
            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.pose_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.app_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            # save checkpoint
            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                if cfg.train_hiera:
                    ckpt_name = f"ckpt_hiera_{step}_{self.train_timestamp}.pt"
                else:
                    ckpt_name = f"ckpt_{step}_{self.train_timestamp}.pt"
                mem = torch.cuda.max_memory_allocated() / 1024**3
                stats = {
                    "mem": mem,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": len(self.splats["means"]),
                }
                print("Step: ", step, stats)
                with open(f"{self.stats_dir}/train_step{step:04d}_{self.train_timestamp}.json", "w") as f:
                    json.dump(stats, f)
                
                # 🔧 如果是分层特征训练, 保存前对每个level的特征进行KNN平滑处理
                original_hiera_feat = None
                if cfg.train_hiera and "hiera_feat" in self.splats:
                    print("Applying per-level KNN smoothing before checkpointing...")
                    # 保存原始特征
                    original_hiera_feat = self.splats["hiera_feat"].data.clone()  # [N, hiera_levels, hiera_feat_dim]
                    
                    # 对每个level分别应用KNN平滑
                    N, num_levels, feat_dim = original_hiera_feat.shape
                    smoothed_levels = []
                    for level_idx in range(num_levels):
                        level_feat = original_hiera_feat[:, level_idx, :]  # [N, feat_dim]
                        smoothed_feat = self._knn_smooth_features(
                            points=self.splats["means"],
                            features=level_feat,
                            K=8,
                            dropout=-1,  # 保存时不使用dropout, 使用全部邻居
                        )
                        smoothed_levels.append(smoothed_feat)
                    
                    # 重新堆叠为 [N, hiera_levels, hiera_feat_dim]
                    smoothed_hiera_feat = torch.stack(smoothed_levels, dim=1)
                    # 临时替换为平滑后的特征
                    self.splats["hiera_feat"].data = smoothed_hiera_feat
                    print("Feature smoothing complete.")
                
                # 准备保存的状态字典
                save_dict = {
                    "step": step,
                    "splats": self.splats.state_dict(),
                    "optimizers": {name: opt.state_dict() for name, opt in self.optimizers.items()},
                }
                if cfg.train_hiera:
                    save_dict["level_schema_version"] = 2
                    save_dict["scene_levels"] = list(range(1, cfg.hiera_levels + 1))
                
                # 保存pose优化器状态(如果存在)
                if self.pose_optimizers:
                    save_dict["pose_optimizers"] = [opt.state_dict() for opt in self.pose_optimizers]
                
                # 保存appearance优化器状态(如果存在)
                if self.app_optimizers:
                    save_dict["app_optimizers"] = [opt.state_dict() for opt in self.app_optimizers]
                
                # 保存策略状态(如果存在)
                if hasattr(self, 'strategy_state'):
                    save_dict["strategy_state"] = self.strategy_state
                
                torch.save(save_dict, f"{self.ckpt_dir}/{ckpt_name}")
                
                # 🔧 恢复原始特征(如果之前进行了平滑处理)
                if original_hiera_feat is not None:
                    self.splats["hiera_feat"].data = original_hiera_feat
                    print("Restored unsmoothed features for continued training.")
            
            # save ply
            if (
                step in [i - 1 for i in cfg.ply_steps] or step == max_steps - 1
            ) and cfg.save_ply:
                
                if self.cfg.app_opt:
                    # eval at origin to bake the appeareance into the colors
                    rgb = self.app_module(
                        features=self.splats["features"],
                        embed_ids=None,
                        dirs=torch.zeros_like(self.splats["means"][None, :, :]),
                        sh_degree=sh_degree_to_use,
                    )
                    rgb = rgb + self.splats["colors"]
                    rgb = torch.sigmoid(rgb).squeeze(0)
                else:
                    sh0 = self.splats["sh0"]
                    shN = self.splats["shN"]
                
                means = self.splats["means"]
                scales = self.splats["scales"]
                quats = self.splats["quats"]
                opacities = self.splats["opacities"]
                export_splats(
                    means=means,
                    scales=scales,
                    quats=quats,
                    opacities=opacities,
                    sh0=sh0,
                    shN=shN,
                    format="ply",
                    save_to=f"{self.ply_dir}/point_cloud_{step}_{self.train_timestamp}.ply",
                    is_2dgs=True,
                )
            
            # eval the full set
            if step in [i - 1 for i in cfg.eval_steps] or step == max_steps - 1:
                self.eval(step)
                # self.render_traj(step)

            if not cfg.disable_viewer:
                self.viewer.lock.release()
                num_train_steps_per_sec = 1.0 / (max(time.time() - tic, 1e-10))
                num_train_rays_per_sec = (
                    num_train_rays_per_step * num_train_steps_per_sec
                )
                # Update the viewer state.
                self.viewer.render_tab_state.num_train_rays_per_sec = (
                    num_train_rays_per_sec
                )
                # Update the scene.
                self.viewer.update(step, num_train_rays_per_step)

    @torch.no_grad()
    def eval(self, step: int):
        """Entry for evaluation."""
        print("Running evaluation...")
        cfg = self.cfg
        device = self.device

        valloader = torch.utils.data.DataLoader(
            self.valset, batch_size=1, shuffle=False, num_workers=1
        )
        ellipse_time = 0
        metrics = {"psnr": [], "ssim": [], "lpips": []}
        for i, data in enumerate(valloader):
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            height, width = pixels.shape[1:3]

            torch.cuda.synchronize()
            tic = time.time()
            
            if cfg.train_hiera:
                # Render hierarchical features in two batches: levels 1-4 and 5-8
                feature_images = []
                hiera_feat = self.splats["hiera_feat"]  # [N, hiera_levels, hiera_feat_dim]
                N, num_levels, feat_dim = hiera_feat.shape
                
                # 优化: 设置下采样比例以加速PCA计算
                downsample_factor = 2  # 可以根据需要调整(2, 4, 8等)
                eval_width = width // downsample_factor
                eval_height = height // downsample_factor
                
                # 调整相机内参矩阵以匹配新的分辨率
                scale_width = eval_width / width
                scale_height = eval_height / height
                Ks_scaled = Ks.clone()
                Ks_scaled[:, 0, :] *= scale_width  # fx, cx
                Ks_scaled[:, 1, :] *= scale_height  # fy, cy
                
                # Render in batches of up to 4 levels each
                batch_size = 4
                level_batches = [
                    list(range(i, min(i + batch_size, num_levels)))
                    for i in range(0, num_levels, batch_size)
                ]
                
                for batch_idx, level_indices in enumerate(level_batches):
                    # Temporarily override hiera_k_levels to render all 4 levels in this batch
                    original_k_levels = self.cfg.hiera_k_levels
                    self.cfg.hiera_k_levels = len(level_indices)  # Render 4 levels at once
                    
                    batch_scene_levels = torch.tensor(
                        [idx + 1 for idx in level_indices], device=device
                    )
                    
                    # Render features at reduced resolution for faster PCA
                    (
                        raw_features,
                        alphas,
                        normals,
                        normals_from_depth,
                        render_distort,
                        render_median,
                        info,
                    ) = self.rasterize_splats(
                        camtoworlds=camtoworlds,
                        Ks=Ks_scaled,
                        width=eval_width,
                        height=eval_height,
                        sh_degree=None,
                        near_plane=cfg.near_plane,
                        far_plane=cfg.far_plane,
                        render_mode="RGB",
                        frame_scene_levels=batch_scene_levels,
                    )  # [1, H_small, W_small, 4*feat_dim]
                    
                    selected_scene_levels = info.get(
                        "selected_scene_levels", batch_scene_levels
                    )
                    
                    # Restore original config
                    self.cfg.hiera_k_levels = original_k_levels
                    
                    # Split the rendered features back into individual levels
                    # raw_features shape: [1, H_small, W_small, 4*feat_dim]
                    H_small, W_small = raw_features.shape[1], raw_features.shape[2]
                    # Reshape to separate levels: [1, H_small, W_small, 4, feat_dim]
                    features_per_level = raw_features.reshape(1, H_small, W_small, len(level_indices), feat_dim)
                    
                    level_order_map = {
                        selected_scene_levels[i].item(): i
                        for i in range(len(selected_scene_levels))
                    }
                    
                    # Process each level in the original order (1-4 or 5-8)
                    for original_level_idx in level_indices:
                        target_scene_level = original_level_idx + 1
                        
                        # Find where this level is in the rendered features
                        rendered_position = level_order_map.get(target_scene_level, None)
                        
                        if rendered_position is not None:
                            level_features = features_per_level[0, :, :, rendered_position, :]  # [H_small, W_small, feat_dim]
                            features_flat = level_features.reshape(-1, feat_dim).cpu().numpy()  # [H_small*W_small, feat_dim]
                            
                            if feat_dim > 3:
                                # sklearn PCA实现
                                pca = PCA(n_components=3)
                                features_3d = pca.fit_transform(features_flat)  # [H_small*W_small, 3]
                            else:
                                # Pad with zeros if less than 3 dimensions
                                padding = np.zeros((features_flat.shape[0], 3 - feat_dim))
                                features_3d = np.concatenate([features_flat, padding], axis=1)
                            
                            # Normalize to [0, 1] range
                            features_3d = (features_3d - features_3d.min()) / (features_3d.max() - features_3d.min() + 1e-8)
                            features_rgb = features_3d.reshape(H_small, W_small, 3)  # [H_small, W_small, 3]
                            feature_images.append(features_rgb)
                
                # Create a canvas ordered as [GT, Scene Level 1, Scene Level 2, ...].
                
                # 将原图下采样到与特征图相同的分辨率
                gt_image = pixels.squeeze(0)  # [H, W, 3]
                gt_image_tensor = gt_image.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
                gt_downsampled = F.interpolate(
                    gt_image_tensor, 
                    size=(eval_height, eval_width), 
                    mode='bilinear', 
                    align_corners=False
                )  # [1, 3, H_small, W_small]
                gt_downsampled_np = gt_downsampled.squeeze(0).permute(1, 2, 0).cpu().numpy()  # [H_small, W_small, 3]
                
                canvas_parts = [gt_downsampled_np]  # Start with downsampled GT image
                canvas_parts.extend(feature_images)
                
                # Concatenate horizontally
                canvas = np.concatenate(canvas_parts, axis=1)  # [H_small, W_small*(1+hiera_levels), 3]
                
            else:
                # Original RGB rendering
                (
                    colors,
                    alphas,
                    normals,
                    normals_from_depth,
                    render_distort,
                    render_median,
                    _,
                ) = self.rasterize_splats(
                    camtoworlds=camtoworlds,
                    Ks=Ks,
                    width=width,
                    height=height,
                    sh_degree=cfg.sh_degree,
                    near_plane=cfg.near_plane,
                    far_plane=cfg.far_plane,
                    render_mode="RGB+ED",
                )  # [1, H, W, 3]
                colors = torch.clamp(colors, 0.0, 1.0)
                colors = colors[..., :3]  # Take RGB channels
                
                # write images
                canvas = torch.cat([pixels, colors], dim=2).squeeze(0).cpu().numpy()
            
            torch.cuda.synchronize()
            ellipse_time += max(time.time() - tic, 1e-10)

            # write images
            imageio.imwrite(
                f"{self.render_dir}/val_{i:04d}.png", (canvas * 255).astype(np.uint8)
            )
            
            # Convert canvas to format suitable for tensorboard [C, H, W]
            if cfg.train_hiera:
                # For hierarchical feature training, canvas is [H, W*(1+hiera_levels), 3]
                canvas_tb = np.transpose(canvas, (2, 0, 1))  # [3, H, W*(1+hiera_levels)]
            else:
                # For RGB training, canvas is [H, W*2, 3] (GT + rendered)
                canvas_tb = np.transpose(canvas, (2, 0, 1))  # [3, H, W*2]
            
            self.writer.add_image(
                f"eval/{'hiera_features' if cfg.train_hiera else 'rgb_comparison'}/{i}", 
                canvas_tb, 
                step
            )

            # Skip additional outputs for hierarchical feature training
            if not cfg.train_hiera:
                # write median depths
                render_median = (render_median - render_median.min()) / (
                    render_median.max() - render_median.min()
                )
                # render_median = render_median.detach().cpu().squeeze(0).unsqueeze(-1).repeat(1, 1, 3).numpy()
                render_median = (
                    apply_float_colormap(render_median).detach().cpu().squeeze(0).numpy()
                )

                imageio.imwrite(
                    f"{self.render_dir}/val_{i:04d}_median_depth_{step}.png",
                    (render_median * 255).astype(np.uint8),
                )

                # write normals
                normals = (normals * 0.5 + 0.5).squeeze(0).cpu().numpy()
                normals_output = (normals * 255).astype(np.uint8)
                imageio.imwrite(
                    f"{self.render_dir}/val_{i:04d}_normal_{step}.png", normals_output
                )

                # write normals from depth
                normals_from_depth *= alphas.squeeze(0).detach()
                normals_from_depth = (normals_from_depth * 0.5 + 0.5).cpu().numpy()
                normals_from_depth = (normals_from_depth - np.min(normals_from_depth)) / (
                    np.max(normals_from_depth) - np.min(normals_from_depth)
                )
                normals_from_depth_output = (normals_from_depth * 255).astype(np.uint8)
                if len(normals_from_depth_output.shape) == 4:
                    normals_from_depth_output = normals_from_depth_output.squeeze(0)
                imageio.imwrite(
                    f"{self.render_dir}/val_{i:04d}_normals_from_depth_{step}.png",
                    normals_from_depth_output,
                )

                # write distortions
                render_dist = render_distort
                dist_max = torch.max(render_dist)
                dist_min = torch.min(render_dist)
                render_dist = (render_dist - dist_min) / (dist_max - dist_min)
                render_dist = (
                    apply_float_colormap(render_dist).detach().cpu().squeeze(0).numpy()
                )
                imageio.imwrite(
                    f"{self.render_dir}/val_{i:04d}_distortions_{step}.png",
                    (render_dist * 255).astype(np.uint8),
                )

                pixels = pixels.permute(0, 3, 1, 2)  # [1, 3, H, W]
                colors = colors.permute(0, 3, 1, 2)  # [1, 3, H, W]
                metrics["psnr"].append(self.psnr(colors, pixels))
                metrics["ssim"].append(self.ssim(colors, pixels))
                metrics["lpips"].append(self.lpips(colors, pixels))

        ellipse_time /= len(valloader)

        if cfg.train_hiera:
            # For hierarchical feature training, skip RGB metrics
            print(
                f"Hierarchical feature evaluation completed. "
                f"Time: {ellipse_time:.3f}s/image "
                f"Number of GS: {len(self.splats['means'])} "
                f"Generated feature images for {cfg.hiera_levels} levels"
            )
            # save stats as json
            stats = {
                "ellipse_time": ellipse_time,
                "num_GS": len(self.splats["means"]),
                "hiera_levels": cfg.hiera_levels,
            }
        else:
            # Original RGB evaluation
            psnr = torch.stack(metrics["psnr"]).mean()
            ssim = torch.stack(metrics["ssim"]).mean()
            lpips = torch.stack(metrics["lpips"]).mean()
            print(
                f"PSNR: {psnr.item():.3f}, SSIM: {ssim.item():.4f}, LPIPS: {lpips.item():.3f} "
                f"Time: {ellipse_time:.3f}s/image "
                f"Number of GS: {len(self.splats['means'])}"
            )
            # save stats as json
            stats = {
                "psnr": psnr.item(),
                "ssim": ssim.item(),
                "lpips": lpips.item(),
                "ellipse_time": ellipse_time,
                "num_GS": len(self.splats["means"]),
            }
        
        with open(f"{self.stats_dir}/val_step{step:04d}_{self.train_timestamp}.json", "w") as f:
            json.dump(stats, f)
        # save stats to tensorboard
        for k, v in stats.items():
            self.writer.add_scalar(f"val/{k}", v, step)
        self.writer.flush()

    @torch.no_grad()
    def render_traj(self, step: int):
        """Entry for trajectory rendering."""
        print("Running trajectory rendering...")
        cfg = self.cfg
        device = self.device

        camtoworlds = self.parser.camtoworlds[5:-5]
        camtoworlds = generate_interpolated_path(camtoworlds, 1)  # [N, 3, 4]
        camtoworlds = np.concatenate(
            [
                camtoworlds,
                np.repeat(np.array([[[0.0, 0.0, 0.0, 1.0]]]), len(camtoworlds), axis=0),
            ],
            axis=1,
        )  # [N, 4, 4]

        camtoworlds = torch.from_numpy(camtoworlds).float().to(device)
        K = torch.from_numpy(list(self.parser.Ks_dict.values())[0]).float().to(device)
        width, height = list(self.parser.imsize_dict.values())[0]

        canvas_all = []
        for i in tqdm.trange(len(camtoworlds), desc="Rendering trajectory"):
            renders, _, _, surf_normals, _, _, _ = self.rasterize_splats(
                camtoworlds=camtoworlds[i : i + 1],
                Ks=K[None],
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",
            )  # [1, H, W, 4]
            colors = torch.clamp(renders[0, ..., 0:3], 0.0, 1.0)  # [H, W, 3]
            depths = renders[0, ..., 3:4]  # [H, W, 1]
            depths = (depths - depths.min()) / (depths.max() - depths.min())

            surf_normals = (surf_normals - surf_normals.min()) / (
                surf_normals.max() - surf_normals.min()
            )

            # write images
            canvas = torch.cat(
                [colors, depths.repeat(1, 1, 3)], dim=0 if width > height else 1
            )
            canvas = (canvas.cpu().numpy() * 255).astype(np.uint8)
            canvas_all.append(canvas)

        # save to video
        video_dir = f"{cfg.result_dir}/videos"
        os.makedirs(video_dir, exist_ok=True)
        writer = imageio.get_writer(f"{video_dir}/traj_{step}.mp4", fps=30)
        for canvas in canvas_all:
            writer.append_data(canvas)
        writer.close()
        print(f"Video saved to {video_dir}/traj_{step}.mp4")

    @torch.no_grad()
    def _viewer_render_fn(
        self, camera_state: CameraState, render_tab_state: RenderTabState
    ):
        assert isinstance(render_tab_state, GsplatRenderTabState)
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height
        c2w = camera_state.c2w
        K = camera_state.get_K((width, height))
        c2w = torch.from_numpy(c2w).float().to(self.device)
        K = torch.from_numpy(K).float().to(self.device)

        (
            render_colors,
            render_alphas,
            render_normals,
            normals_from_depth,
            render_distort,
            render_median,
            info,
        ) = self.rasterize_splats(
            camtoworlds=c2w[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=min(render_tab_state.max_sh_degree, self.cfg.sh_degree),
            near_plane=render_tab_state.near_plane,
            far_plane=render_tab_state.far_plane,
            radius_clip=render_tab_state.radius_clip,
            eps2d=render_tab_state.eps2d,
            render_mode="RGB+ED",
            backgrounds=torch.tensor([render_tab_state.backgrounds], device=self.device)
            / 255.0,
        )  # [1, H, W, 3]
        render_tab_state.total_gs_count = len(self.splats["means"])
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


def main(cfg: Config):
    # Validate hierarchical feature training configuration
    if cfg.train_hiera:
        if cfg.ckpt is None:
            raise ValueError("train_hiera=True requires a checkpoint file (ckpt) to be provided!")
        if cfg.sam_mask_dir is None:
            raise ValueError("train_hiera=True requires sam_mask_dir to be provided!")
        if not os.path.exists(cfg.sam_mask_dir):
            raise ValueError(f"SAM mask directory does not exist: {cfg.sam_mask_dir}")
        print(f"Hierarchical feature training enabled with SAM masks from: {cfg.sam_mask_dir}")
    
    runner = Runner(cfg)

    if cfg.ckpt is not None and not cfg.train_hiera:
        # run eval only
        ckpt = torch.load(cfg.ckpt, map_location=runner.device)
        for k in runner.splats.keys():
            runner.splats[k].data = ckpt["splats"][k]
        runner.eval(step=ckpt["step"])
        runner.render_traj(step=ckpt["step"])
    else:
        runner.train()

    if not cfg.disable_viewer:
        print("Viewer running... Ctrl+C to exit.")
        time.sleep(1000000)


if __name__ == "__main__":
    cfg = tyro.cli(Config)
    cfg.adjust_steps(cfg.steps_scaler)
    
    # Print configuration summary
    print("=" * 60)
    print("Hierarchical Feature Training Configuration Summary")
    print("=" * 60)
    print(f"  Data directory: {cfg.data_dir}")
    print(f"  Data factor: {cfg.data_factor}")
    print(f"  Result directory: {cfg.result_dir}")
    print(f"  Checkpoint: {cfg.ckpt}")
    print(f"  SAM mask directory: {cfg.sam_mask_dir}")
    print(f"  Disable viewer: {cfg.disable_viewer}")
    print(f"  Enable RFN loss: {cfg.enable_rfn_loss} (weight: {cfg.rfn_weight})")
    print(f"  Enable point norm loss: {cfg.enable_point_norm_loss} (weight: {cfg.point_norm_weight})")
    print(f"  Enable L2 loss: {cfg.enable_l2_loss} (weight: {cfg.l2_weight})")
    print(f"  Hiera smooth: {cfg.hiera_smooth}")
    print(f"  Enable point norm: {cfg.enable_point_norm}")
    print(f"  Max steps: {cfg.max_steps}")
    print("=" * 60)
    
    main(cfg)
