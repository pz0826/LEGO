import json
import os
from typing import Any, Dict, List, Optional

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from typing_extensions import assert_never

from .images import create_downsampled_image_folder
from .normalize import (
    align_principal_axes,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)
from .pycolmap_compat import SceneManager


def _get_rel_paths(path_dir: str) -> List[str]:
    """Recursively get relative paths of files in a directory."""
    paths = []
    for dp, dn, fn in os.walk(path_dir):
        for f in fn:
            paths.append(os.path.relpath(os.path.join(dp, f), path_dir))
    return paths


class Parser:
    """COLMAP parser."""

    def __init__(
        self,
        data_dir: str,
        factor: int = 1,
        normalize: bool = False,
        test_every: int = 8,
        sam_mask_dir: Optional[str] = None,
    ):
        self.data_dir = data_dir
        self.factor = factor
        self.normalize = normalize
        self.test_every = test_every
        self.sam_mask_dir = sam_mask_dir

        colmap_dir = os.path.join(data_dir, "sparse/0/")
        if not os.path.exists(colmap_dir):
            colmap_dir = os.path.join(data_dir, "sparse")
        assert os.path.exists(
            colmap_dir
        ), f"COLMAP directory {colmap_dir} does not exist."

        manager = SceneManager(colmap_dir)
        manager.load_cameras()
        manager.load_images()
        manager.load_points3D()

        # Extract extrinsic matrices in world-to-camera format.
        imdata = manager.images
        w2c_mats = []
        camera_ids = []
        Ks_dict = dict()
        params_dict = dict()
        imsize_dict = dict()  # width, height
        mask_dict = dict()
        bottom = np.array([0, 0, 0, 1]).reshape(1, 4)
        for k in imdata:
            im = imdata[k]
            rot = im.R()
            trans = im.tvec.reshape(3, 1)
            w2c = np.concatenate([np.concatenate([rot, trans], 1), bottom], axis=0)
            w2c_mats.append(w2c)

            # support different camera intrinsics
            camera_id = im.camera_id
            camera_ids.append(camera_id)

            # camera intrinsics
            cam = manager.cameras[camera_id]
            fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            K[:2, :] /= factor
            Ks_dict[camera_id] = K

            # Get distortion parameters.
            type_ = cam.camera_type
            if type_ == 0 or type_ == "SIMPLE_PINHOLE":
                params = np.empty(0, dtype=np.float32)
                camtype = "perspective"
            elif type_ == 1 or type_ == "PINHOLE":
                params = np.empty(0, dtype=np.float32)
                camtype = "perspective"
            if type_ == 2 or type_ == "SIMPLE_RADIAL":
                params = np.array([cam.k1, 0.0, 0.0, 0.0], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 3 or type_ == "RADIAL":
                params = np.array([cam.k1, cam.k2, 0.0, 0.0], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 4 or type_ == "OPENCV":
                params = np.array([cam.k1, cam.k2, cam.p1, cam.p2], dtype=np.float32)
                camtype = "perspective"
            elif type_ == 5 or type_ == "OPENCV_FISHEYE":
                params = np.array([cam.k1, cam.k2, cam.k3, cam.k4], dtype=np.float32)
                camtype = "fisheye"
            assert (
                camtype == "perspective" or camtype == "fisheye"
            ), f"Only perspective and fisheye cameras are supported, got {type_}"

            params_dict[camera_id] = params
            imsize_dict[camera_id] = (cam.width // factor, cam.height // factor)
            mask_dict[camera_id] = None
        print(
            f"[Parser] {len(imdata)} images, taken by {len(set(camera_ids))} cameras."
        )

        if len(imdata) == 0:
            raise ValueError("No images found in COLMAP.")
        if not (type_ == 0 or type_ == 1):
            print("Warning: COLMAP Camera is not PINHOLE. Images have distortion.")

        w2c_mats = np.stack(w2c_mats, axis=0)

        # Convert extrinsics to camera-to-world.
        camtoworlds = np.linalg.inv(w2c_mats)

        # Image names from COLMAP. No need for permuting the poses according to
        # image names anymore.
        image_names = [imdata[k].name for k in imdata]

        # Previous Nerf results were generated with images sorted by filename,
        # ensure metrics are reported on the same test set.
        inds = np.argsort(image_names)
        image_names = [image_names[i] for i in inds]
        camtoworlds = camtoworlds[inds]
        camera_ids = [camera_ids[i] for i in inds]

        # Load extended metadata. Used by Bilarf dataset.
        self.extconf = {
            "spiral_radius_scale": 1.0,
            "no_factor_suffix": False,
        }
        extconf_file = os.path.join(data_dir, "ext_metadata.json")
        if os.path.exists(extconf_file):
            with open(extconf_file) as f:
                self.extconf.update(json.load(f))

        # Load bounds if possible (only used in forward facing scenes).
        self.bounds = np.array([0.01, 1.0])
        posefile = os.path.join(data_dir, "poses_bounds.npy")
        if os.path.exists(posefile):
            self.bounds = np.load(posefile)[:, -2:]

        # Load images.
        if factor > 1 and not self.extconf["no_factor_suffix"]:
            image_dir_suffix = f"_{factor}"
        else:
            image_dir_suffix = ""
        colmap_image_dir = os.path.join(data_dir, "images")
        image_dir = os.path.join(data_dir, "images" + image_dir_suffix)
        if not os.path.isdir(colmap_image_dir):
            raise ValueError(f"Image folder {colmap_image_dir} does not exist.")
        if image_dir_suffix:
            image_dir = create_downsampled_image_folder(
                colmap_image_dir, image_dir, factor
            )

        # Downsampled images may have different names vs images used for COLMAP,
        # so we need to map between the two sorted lists of files.
        colmap_files = sorted(_get_rel_paths(colmap_image_dir))
        image_files = sorted(_get_rel_paths(image_dir))
        colmap_to_image = dict(zip(colmap_files, image_files))
        image_paths = [os.path.join(image_dir, colmap_to_image[f]) for f in image_names]

        # 3D points and {image_name -> [point_idx]}
        points = manager.points3D.astype(np.float32)
        points_err = manager.point3D_errors.astype(np.float32)
        points_rgb = manager.point3D_colors.astype(np.uint8)
        point_indices = dict()

        image_id_to_name = {v: k for k, v in manager.name_to_image_id.items()}
        for point_id, data in manager.point3D_id_to_images.items():
            for image_id, _ in data:
                image_name = image_id_to_name[image_id]
                point_idx = manager.point3D_id_to_point3D_idx[point_id]
                point_indices.setdefault(image_name, []).append(point_idx)
        point_indices = {
            k: np.array(v).astype(np.int32) for k, v in point_indices.items()
        }

        # Normalize the world space.
        if normalize:
            T1 = similarity_from_cameras(camtoworlds)
            camtoworlds = transform_cameras(T1, camtoworlds)
            points = transform_points(T1, points)

            T2 = align_principal_axes(points)
            camtoworlds = transform_cameras(T2, camtoworlds)
            points = transform_points(T2, points)

            transform = T2 @ T1

            # Fix for up side down. We assume more points towards
            # the bottom of the scene which is true when ground floor is
            # present in the images.
            if np.median(points[:, 2]) > np.mean(points[:, 2]):
                # rotate 180 degrees around x axis such that z is flipped
                T3 = np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
                camtoworlds = transform_cameras(T3, camtoworlds)
                points = transform_points(T3, points)
                transform = T3 @ transform
        else:
            transform = np.eye(4)

        self.image_names = image_names  # List[str], (num_images,)
        self.image_paths = image_paths  # List[str], (num_images,)
        self.camtoworlds = camtoworlds  # np.ndarray, (num_images, 4, 4)
        self.camera_ids = camera_ids  # List[int], (num_images,)
        self.Ks_dict = Ks_dict  # Dict of camera_id -> K
        self.params_dict = params_dict  # Dict of camera_id -> params
        self.imsize_dict = imsize_dict  # Dict of camera_id -> (width, height)
        self.mask_dict = mask_dict  # Dict of camera_id -> mask
        self.points = points  # np.ndarray, (num_points, 3)
        self.points_err = points_err  # np.ndarray, (num_points,)
        self.points_rgb = points_rgb  # np.ndarray, (num_points, 3)
        self.point_indices = point_indices  # Dict[str, np.ndarray], image_name -> [M,]
        self.transform = transform  # np.ndarray, (4, 4)
        
        # 保存原始图像目录路径和映射(用于 SAM mask 预处理)
        self.colmap_image_dir = colmap_image_dir  # 原始图像目录
        self.colmap_to_image = colmap_to_image  # colmap_file -> image_file 映射

        # load one image to check the size. In the case of tanksandtemples dataset, the
        # intrinsics stored in COLMAP corresponds to 2x upsampled images.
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

        # undistortion
        self.mapx_dict = dict()
        self.mapy_dict = dict()
        self.roi_undist_dict = dict()
        for camera_id in self.params_dict.keys():
            params = self.params_dict[camera_id]
            if len(params) == 0:
                continue  # no distortion
            assert camera_id in self.Ks_dict, f"Missing K for camera {camera_id}"
            assert (
                camera_id in self.params_dict
            ), f"Missing params for camera {camera_id}"
            K = self.Ks_dict[camera_id]
            width, height = self.imsize_dict[camera_id]

            if camtype == "perspective":
                K_undist, roi_undist = cv2.getOptimalNewCameraMatrix(
                    K, params, (width, height), 0
                )
                mapx, mapy = cv2.initUndistortRectifyMap(
                    K, params, None, K_undist, (width, height), cv2.CV_32FC1
                )
                mask = None
            elif camtype == "fisheye":
                fx = K[0, 0]
                fy = K[1, 1]
                cx = K[0, 2]
                cy = K[1, 2]
                grid_x, grid_y = np.meshgrid(
                    np.arange(width, dtype=np.float32),
                    np.arange(height, dtype=np.float32),
                    indexing="xy",
                )
                x1 = (grid_x - cx) / fx
                y1 = (grid_y - cy) / fy
                theta = np.sqrt(x1**2 + y1**2)
                r = (
                    1.0
                    + params[0] * theta**2
                    + params[1] * theta**4
                    + params[2] * theta**6
                    + params[3] * theta**8
                )
                mapx = (fx * x1 * r + width // 2).astype(np.float32)
                mapy = (fy * y1 * r + height // 2).astype(np.float32)

                # Use mask to define ROI
                mask = np.logical_and(
                    np.logical_and(mapx > 0, mapy > 0),
                    np.logical_and(mapx < width - 1, mapy < height - 1),
                )
                y_indices, x_indices = np.nonzero(mask)
                y_min, y_max = y_indices.min(), y_indices.max() + 1
                x_min, x_max = x_indices.min(), x_indices.max() + 1
                mask = mask[y_min:y_max, x_min:x_max]
                K_undist = K.copy()
                K_undist[0, 2] -= x_min
                K_undist[1, 2] -= y_min
                roi_undist = [x_min, y_min, x_max - x_min, y_max - y_min]
            else:
                assert_never(camtype)

            self.mapx_dict[camera_id] = mapx
            self.mapy_dict[camera_id] = mapy
            self.Ks_dict[camera_id] = K_undist
            self.roi_undist_dict[camera_id] = roi_undist
            self.imsize_dict[camera_id] = (roi_undist[2], roi_undist[3])
            self.mask_dict[camera_id] = mask

        # size of the scene measured by cameras
        camera_locations = camtoworlds[:, :3, 3]
        scene_center = np.mean(camera_locations, axis=0)
        dists = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale = np.max(dists)
        
        # Load SAM mask files if provided
        self.sam_mask_files = None
        if sam_mask_dir is not None:
            from lego.gaussian.mask_io import load_sam_mask_files
            self.sam_mask_files = load_sam_mask_files(sam_mask_dir, self.image_names)
            
            # 预处理 SAM mask: 如果有Undistortion, 需要对 mask 进行相同的 undistort
            self._preprocess_sam_masks_for_undistortion()
    
    def _preprocess_sam_masks_for_undistortion(self):
        """
        对 SAM mask 进行尺寸调整和Undistortion预处理。
        
        处理流程(顺序执行, 每步可选): 
        1. Resize: 如果 mask 尺寸 != target输入尺寸, resize 到正确尺寸
        2. Undistort: 如果有畸变, 应用 remap + ROI 裁剪
        
        注意: 
        - SAM mask 通常基于原始图像(factor=1)生成
        - 训练可能使用 factor>1 的缩放图像
        - mapx/mapy 是基于 factor 缩放后的图像尺寸计算的
        - undistort 后的 ROI 尺寸就是最终Training resolution
        
        文件命名规则: 
        - 仅 resize: {base}_{factor}.npz
        - 仅 undistort: {base}_undistort.npz
        - resize + undistort: {base}_{factor}_undistort.npz
        """
        if self.sam_mask_files is None:
            return
        
        from scipy.sparse import csr_matrix, save_npz, load_npz
        
        # 检查是否有需要Undistortion的相机
        has_distortion = any(len(params) > 0 for params in self.params_dict.values())
        
        print("[SAM Mask Preprocess] Preprocessing SAM masks...")
        print(f"  Undistortion: {has_distortion}")
        print(f"  Data factor: {self.factor}")
        
        # 读取一张原始图像获取Source size(SAM mask 基于原始图像生成)
        first_image_name = self.image_names[0]
        original_image_path = os.path.join(self.colmap_image_dir, first_image_name)
        if os.path.exists(original_image_path):
            original_image = imageio.imread(original_image_path)[..., :3]
            original_H, original_W = original_image.shape[:2]
            print(f"  Source image size: {original_H}x{original_W} ({original_H*original_W} pixels)")
        else:
            print(f"  Warning: Unable to read source image {original_image_path}")
            original_H, original_W = None, None
        
        # 获取第一个相机的target尺寸用于日志
        first_camera_id = self.camera_ids[0]
        first_target_w, first_target_h = self.imsize_dict[first_camera_id]
        print(f"  Training resolution: {first_target_h}x{first_target_w} ({first_target_h*first_target_w} pixels)")
        
        updated_mask_files = {}
        processed_count = 0
        skipped_count = 0
        
        for idx, (image_name, mask_path) in enumerate(self.sam_mask_files.items()):
            camera_id = self.camera_ids[idx]
            params = self.params_dict[camera_id]
            
            # 获取最终Training resolution
            target_width, target_height = self.imsize_dict[camera_id]
            
            # 确定需要的处理类型
            needs_undistort = len(params) > 0
            
            # 获取 resize target尺寸(undistort 前的图像尺寸)
            if needs_undistort:
                mapx = self.mapx_dict[camera_id]
                mapy = self.mapy_dict[camera_id]
                resize_target_H, resize_target_W = mapx.shape[:2]
            else:
                # 没有畸变时, 直接 resize 到target尺寸
                resize_target_H, resize_target_W = target_height, target_width
            
            # 加载 mask
            try:
                mask_csr = load_npz(mask_path)
                mask_dense = mask_csr.toarray()
            except Exception as e:
                print(f"  Warning: Unable to load {mask_path}: {e}")
                updated_mask_files[image_name] = mask_path
                continue
            
            N = mask_dense.shape[0]
            orig_HW = mask_dense.shape[1] - 4
            mask_part = mask_dense[:, :orig_HW]
            level_bits = mask_dense[:, orig_HW:orig_HW+4]
            
            # 确定 mask 的Source size
            resize_target_pixels = resize_target_H * resize_target_W
            
            # 打印第一个 mask 的详细信息用于调试
            if idx == 0:
                print("  First-mask diagnostics:")
                print(f"    Mask pixels: {orig_HW}")
                print(f"    Resize target pixels: {resize_target_pixels} ({resize_target_H}x{resize_target_W})")
                if original_H is not None:
                    print(f"    Source image pixels: {original_H * original_W} ({original_H}x{original_W})")
                print(f"    Final target pixels: {target_height * target_width} ({target_height}x{target_width})")
            
            if orig_HW == resize_target_pixels:
                # mask 尺寸已经正确, 不需要 resize
                mask_orig_H, mask_orig_W = resize_target_H, resize_target_W
                needs_resize = False
            elif original_H is not None and original_H * original_W == orig_HW:
                # mask 是Source image size
                mask_orig_H, mask_orig_W = original_H, original_W
                needs_resize = True
            elif orig_HW == target_height * target_width:
                # mask 尺寸与最终target尺寸匹配(可能已经处理过)
                mask_orig_H, mask_orig_W = target_height, target_width
                needs_resize = (mask_orig_H != resize_target_H or mask_orig_W != resize_target_W)
            else:
                # 尝试从宽高比inferred尺寸
                # 常见的宽高比: 原始Image (original_W/original_H)
                mask_orig_H, mask_orig_W = None, None
                
                if original_H is not None and original_W is not None:
                    aspect_ratio = original_W / original_H
                    # 尝试找到匹配的 H, W 使得 H * W = orig_HW 且宽高比接近
                    import math
                    # W = aspect_ratio * H, H * W = orig_HW
                    # H^2 * aspect_ratio = orig_HW
                    estimated_H = int(math.sqrt(orig_HW / aspect_ratio))
                    estimated_W = orig_HW // estimated_H if estimated_H > 0 else 0
                    
                    # 检查是否能整除
                    if estimated_H * estimated_W == orig_HW:
                        mask_orig_H, mask_orig_W = estimated_H, estimated_W
                        needs_resize = True
                        if idx == 0:
                            print(f"    Inferred from aspect ratio: {mask_orig_H}x{mask_orig_W}")
                
                if mask_orig_H is None:
                    # 尝试常见的缩放因子(支持非整除的情况)
                    for test_factor in [1, 2, 4, 8]:
                        if original_H is not None:
                            # 尝试向下取整
                            test_H = original_H // test_factor
                            test_W = original_W // test_factor
                            if test_H * test_W == orig_HW:
                                mask_orig_H, mask_orig_W = test_H, test_W
                                needs_resize = (mask_orig_H != resize_target_H or mask_orig_W != resize_target_W)
                                if idx == 0:
                                    print(f"    Inferred with scale factor {test_factor} (floor) inferred: {mask_orig_H}x{mask_orig_W}")
                                break
                            
                            # 尝试四舍五入
                            test_H = round(original_H / test_factor)
                            test_W = round(original_W / test_factor)
                            if test_H * test_W == orig_HW:
                                mask_orig_H, mask_orig_W = test_H, test_W
                                needs_resize = (mask_orig_H != resize_target_H or mask_orig_W != resize_target_W)
                                if idx == 0:
                                    print(f"    Inferred with scale factor {test_factor} (round) inferred: {mask_orig_H}x{mask_orig_W}")
                                break
                            
                            # 尝试向上取整
                            test_H = -(-original_H // test_factor)  # ceiling division
                            test_W = -(-original_W // test_factor)
                            if test_H * test_W == orig_HW:
                                mask_orig_H, mask_orig_W = test_H, test_W
                                needs_resize = (mask_orig_H != resize_target_H or mask_orig_W != resize_target_W)
                                if idx == 0:
                                    print(f"    Inferred with scale factor {test_factor} (ceil) inferred: {mask_orig_H}x{mask_orig_W}")
                                break
                
                if mask_orig_H is None:
                    print(f"  Warning: {image_name} Unable to infer mask dimensions (pixels={orig_HW}), skipping")
                    updated_mask_files[image_name] = mask_path
                    continue
            
            # 如果不需要任何处理
            if not needs_resize and not needs_undistort:
                updated_mask_files[image_name] = mask_path
                continue
            
            # 构建输出文件名
            base_path = mask_path.rsplit('.npz', 1)[0]
            suffix_parts = []
            if needs_resize and self.factor > 1:
                suffix_parts.append(str(self.factor))
            if needs_undistort:
                suffix_parts.append("undistort")
            
            output_suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""
            output_path = base_path + output_suffix + ".npz"
            
            # 如果已存在处理后的文件, 直接使用
            if os.path.exists(output_path):
                updated_mask_files[image_name] = output_path
                skipped_count += 1
                continue
            
            # ===== 开始处理 =====
            # Step 1: Reshape mask to 2D
            mask_2d = mask_part.reshape(N, mask_orig_H, mask_orig_W)
            
            # Step 2: Resize (if needed)
            if needs_resize:
                resized_masks = np.zeros((N, resize_target_H, resize_target_W), dtype=np.uint8)
                for i in range(N):
                    pil_img = Image.fromarray(mask_2d[i].astype(np.uint8))
                    pil_resized = pil_img.resize((resize_target_W, resize_target_H), Image.NEAREST)
                    resized_masks[i] = np.array(pil_resized)
                mask_2d = resized_masks
            
            # Step 3: Undistort (if needed)
            if needs_undistort:
                x, y, w, h = self.roi_undist_dict[camera_id]
                undist_masks = np.zeros((N, h, w), dtype=np.uint8)
                for i in range(N):
                    remapped = cv2.remap(
                        mask_2d[i].astype(np.uint8),
                        mapx, mapy,
                        cv2.INTER_NEAREST
                    )
                    undist_masks[i] = remapped[y:y+h, x:x+w]
                mask_2d = undist_masks
            
            # Step 4: Flatten and save
            final_H, final_W = mask_2d.shape[1], mask_2d.shape[2]
            final_HW = final_H * final_W
            mask_part_final = mask_2d.reshape(N, final_HW)
            mask_dense_final = np.concatenate([mask_part_final, level_bits], axis=1)
            
            mask_csr_final = csr_matrix(mask_dense_final)
            save_npz(output_path, mask_csr_final)
            
            updated_mask_files[image_name] = output_path
            processed_count += 1
            
            # 打印第一个处理的文件的信息
            if processed_count == 1:
                print(f"  Example: {image_name}")
                print(f"    Source mask: {mask_orig_H}x{mask_orig_W}")
                if needs_resize:
                    print(f"    Resize: -> {resize_target_H}x{resize_target_W}")
                if needs_undistort:
                    print(f"    Undistort + ROI: -> {h}x{w}")
                print(f"    Final size: {final_H}x{final_W} (target: {target_height}x{target_width})")
        
        # 更新映射关系
        self.sam_mask_files = updated_mask_files
        
        if processed_count > 0 or skipped_count > 0:
            print(f"[SAM Mask Preprocess] complete; processed: {processed_count}, existing skipped: {skipped_count}")


class Dataset:
    """A simple dataset class."""

    def __init__(
        self,
        parser: Parser,
        split: str = "train",
        patch_size: Optional[int] = None,
        load_depths: bool = False,
        load_hiera_masks: bool = False,
        eval_mode: bool = True,
        max_scene_level: int = 8,
    ):
        self.parser = parser
        self.split = split
        self.patch_size = patch_size
        self.load_depths = load_depths
        self.load_hiera_masks = load_hiera_masks
        self.eval_mode = eval_mode
        self.max_scene_level = max_scene_level
        
        # 🔧 预处理 level 过滤: 生成已过滤的 mask 文件, 避免训练时实时计算
        self.filtered_mask_files = None
        if load_hiera_masks and parser.sam_mask_files is not None:
            self.filtered_mask_files = self._preprocess_level_filtered_masks()
        
        indices = np.arange(len(self.parser.image_names))
        
        if eval_mode:
            # Standard evaluation mode: split data into train/val
            if split == "train":
                self.indices = indices[indices % self.parser.test_every != 0]
            else:
                self.indices = indices[indices % self.parser.test_every == 0]
        else:
            # Non-evaluation mode: use all images for training
            if split == "train":
                self.indices = indices  # Use all images
            else:
                # Still use standard val split for other splits
                self.indices = indices[indices % self.parser.test_every == 0]
    
    def _preprocess_level_filtered_masks(self) -> Dict[str, str]:
        """
        预处理scene level过滤: 只保留1..max_scene_level的mask。
        返回 image_name -> filtered_mask_path 的映射。
        """
        from scipy.sparse import csr_matrix, save_npz, load_npz
        
        filtered_files = {}
        processed_count = 0
        skipped_count = 0
        
        for image_name, mask_path in self.parser.sam_mask_files.items():
            # 构建过滤后的文件路径
            base_path = mask_path.rsplit('.npz', 1)[0]
            filtered_path = f"{base_path}_level{self.max_scene_level}.npz"
            
            # 如果已存在, 直接使用
            if os.path.exists(filtered_path):
                filtered_files[image_name] = filtered_path
                skipped_count += 1
                continue
            
            # 加载Source mask
            try:
                mask_csr = load_npz(mask_path)
                mask_dense = mask_csr.toarray()  # [N, H*W+4]
            except Exception as e:
                print(f"  Warning: Unable to load {mask_path}: {e}")
                filtered_files[image_name] = mask_path
                continue
            
            # 解码 level 并过滤
            HW = mask_dense.shape[1] - 4
            level_bits = mask_dense[:, HW:HW+4]  # [N, 4]
            level_weights = np.array([1, 2, 4, 8], dtype=np.float32)
            levels = np.sum(level_bits * level_weights, axis=1).astype(np.int64)  # [N]
            
            valid_mask_indices = (levels >= 1) & (levels <= self.max_scene_level)
            filtered_dense = mask_dense[valid_mask_indices]
            
            # 保存为稀疏矩阵
            filtered_csr = csr_matrix(filtered_dense)
            save_npz(filtered_path, filtered_csr)
            
            filtered_files[image_name] = filtered_path
            processed_count += 1
        
        if processed_count > 0 or skipped_count > 0:
            print(
                f"[Level Filter] complete (max_scene_level={self.max_scene_level}); "
                f"processed={processed_count}, existing={skipped_count}"
            )
        
        return filtered_files

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        index = self.indices[item]
        image = imageio.imread(self.parser.image_paths[index])[..., :3]
        camera_id = self.parser.camera_ids[index]
        K = self.parser.Ks_dict[camera_id].copy()  # undistorted K
        params = self.parser.params_dict[camera_id]
        camtoworlds = self.parser.camtoworlds[index]
        mask = self.parser.mask_dict[camera_id]

        if len(params) > 0:
            # Images are distorted. Undistort them.
            mapx, mapy = (
                self.parser.mapx_dict[camera_id],
                self.parser.mapy_dict[camera_id],
            )
            image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
            x, y, w, h = self.parser.roi_undist_dict[camera_id]
            image = image[y : y + h, x : x + w]

        if self.patch_size is not None:
            # Random crop.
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
            "image_id": item,  # the index of the image in the dataset
        }
        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()

        if self.load_depths:
            # projected points to image plane to get depths
            worldtocams = np.linalg.inv(camtoworlds)
            image_name = self.parser.image_names[index]
            point_indices = self.parser.point_indices[image_name]
            points_world = self.parser.points[point_indices]
            points_cam = (worldtocams[:3, :3] @ points_world.T + worldtocams[:3, 3:4]).T
            points_proj = (K @ points_cam.T).T
            points = points_proj[:, :2] / points_proj[:, 2:3]  # (M, 2)
            depths = points_cam[:, 2]  # (M,)
            # filter out points outside the image
            selector = (
                (points[:, 0] >= 0)
                & (points[:, 0] < image.shape[1])
                & (points[:, 1] >= 0)
                & (points[:, 1] < image.shape[0])
                & (depths > 0)
            )
            points = points[selector]
            depths = depths[selector]
            data["points"] = torch.from_numpy(points).float()
            data["depths"] = torch.from_numpy(depths).float()

        if self.load_hiera_masks:
            # Load hierarchical masks for feature training (使用预过滤的文件)
            if self.filtered_mask_files is not None:
                image_name = self.parser.image_names[index]
                
                if image_name in self.filtered_mask_files:
                    mask_file_path = self.filtered_mask_files[image_name]
                    from scipy.sparse import load_npz
                    hiera_masks_csr = load_npz(mask_file_path)
                    hiera_masks_dense = hiera_masks_csr.toarray()  # 已过滤, 直接使用
                    
                    # Decode the canonical scene level stored in the last four bits.
                    HW = hiera_masks_dense.shape[1] - 4
                    level_bits = hiera_masks_dense[:, HW:HW+4]
                    level_weights = np.array([1, 2, 4, 8], dtype=np.float32)
                    levels = np.sum(level_bits * level_weights, axis=1).astype(np.int64)
                    
                    data["hiera_masks"] = hiera_masks_dense
                    scene_levels = np.unique(levels)
                    scene_levels = scene_levels[
                        (scene_levels >= 1) & (scene_levels <= self.max_scene_level)
                    ]
                    data["frame_scene_levels"] = scene_levels
                else:
                    print(f"Warning: Image {image_name} has no preprocessed mask file")
                    data["hiera_masks"] = None
                    data["frame_scene_levels"] = np.array([], dtype=np.int64)

        return data

