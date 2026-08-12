from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from lego.config.loader import LoadedConfig, write_resolved_config


STAGE_NAMES = (
    "generate-masks",
    "reconstruct",
    "project",
    "map-masks",
    "assign-levels",
    "export-levels",
    "train-rgb",
    "train-features",
    "build-tree",
    "build-relation-graph",
    "select-views",
    "match-sam",
    "extract-clip",
)

STAGE_DEPENDENCIES = {
    "generate-masks": (),
    "reconstruct": (),
    "project": ("reconstruct",),
    "map-masks": ("generate-masks", "project"),
    "assign-levels": ("map-masks",),
    "export-levels": ("assign-levels",),
    "train-rgb": ("reconstruct",),
    "train-features": ("export-levels", "train-rgb"),
    "build-tree": ("train-features",),
    "build-relation-graph": ("build-tree",),
    "select-views": ("build-tree", "train-rgb"),
    "match-sam": ("select-views", "export-levels"),
    "extract-clip": ("match-sam",),
}


def _dependent_stages(stage_name: str) -> set[str]:
    dependents: set[str] = set()
    frontier = {stage_name}
    while frontier:
        direct = {
            name
            for name, dependencies in STAGE_DEPENDENCIES.items()
            if name not in dependents and any(parent in frontier for parent in dependencies)
        }
        dependents.update(direct)
        frontier = direct
    return dependents


def _flag(name: str, enabled: bool) -> str:
    name = name.replace("_", "-")
    return f"--{name}" if enabled else f"--no-{name}"


@dataclass(frozen=True)
class Stage:
    name: str
    command: Callable[[], list[str]]
    outputs: Callable[[], list[Path]]


class PipelineRunner:
    def __init__(self, config: LoadedConfig, dry_run: bool = False, force: bool = False):
        self.cfg = config
        self.data = config.data
        self.repo = config.repo_root
        self.scene_dir = config.output_dir
        self.dry_run = dry_run
        self.force = force
        self.manifest_dir = self.scene_dir / ".lego" / "stages"

        self.raw_masks = self.scene_dir / "masks" / "raw"
        self.reconstruction_dir = self.scene_dir / "reconstruction"
        self.raw_reconstruction = self.reconstruction_dir / "raw_reconstruction.pth"
        self.mapped_reconstruction = self.reconstruction_dir / "raw_reconstruction_mapped_ds.pth"
        self.mask_mapping = self.scene_dir / "masks" / "mapping"
        self.leveled_masks = self.scene_dir / "masks" / "leveled"
        self.clustering_dir = self.scene_dir / "clustering"

    def _python(self, module: str, *args: Any) -> list[str]:
        return [sys.executable, "-m", module, *(str(arg) for arg in args)]

    def _latest_hierarchy_ckpt(self) -> Path:
        files = list((self.scene_dir / "ckpts").glob("ckpt_hiera_*.pt"))
        if not files:
            if self.dry_run:
                steps = int(self.data["hierarchy"]["feature_steps"])
                return self.scene_dir / "ckpts" / f"ckpt_hiera_{steps - 1}.pt"
            raise FileNotFoundError(f"No hierarchical checkpoint in {self.scene_dir / 'ckpts'}")
        return max(files, key=lambda path: path.stat().st_mtime)

    def _rgb_ckpt(self) -> Path:
        steps = int(self.data["gaussian"]["rgb_steps"])
        expected = self.scene_dir / "ckpts" / f"ckpt_{steps - 1}.pt"
        if expected.exists() or self.dry_run:
            return expected
        files = list((self.scene_dir / "ckpts").glob("ckpt_[0-9]*.pt"))
        if not files:
            raise FileNotFoundError(f"No RGB checkpoint in {self.scene_dir / 'ckpts'}")
        return max(files, key=lambda path: path.stat().st_mtime)

    def _stages(self) -> dict[str, Stage]:
        d = self.data
        factor = int(d["data"]["factor"])
        sam = d["sam"]
        mast3r = d["mast3r"]
        leveling = d["leveling"]
        gaussian = d["gaussian"]
        hierarchy = d["hierarchy"]
        clustering = d["clustering"]
        reasoning_graph = d["reasoning"]["graph"]
        semantics = d["semantics"]
        checkpoints = Path(d["paths"]["checkpoint_root"])
        sam_config = f"{sam['pred_iou']}iou_{sam['stability']}stability"
        eval_mode = bool(d["data"].get("eval_mode", False))
        test_every = int(d["data"]["test_every"])
        cluster_end_level = int(clustering["end_level"])
        hierarchy_levels = int(hierarchy["num_levels"])
        semantic_factor_value = semantics.get("factor")
        semantic_factor = factor if semantic_factor_value is None else int(semantic_factor_value)
        if cluster_end_level < 1 or cluster_end_level > hierarchy_levels:
            raise ValueError(
                f"clustering.end_level={cluster_end_level} must be within 1..{hierarchy_levels} "
                "for the configured hierarchy"
            )

        def masks_command() -> list[str]:
            return self._python(
                "lego.segmentation.generate",
                "--input_dir", self.cfg.data_dir,
                "--output_dir", self.raw_masks,
                "--level", "default",
                "--mask_format", "bool",
                "--sam_config", sam_config,
                "--resolution", factor,
                "--backend", sam["backend"],
                "--model", sam["model"],
                "--checkpoint", checkpoints / sam["checkpoint"],
                "--points_per_side", sam["points_per_side"],
                "--min_mask_region_area", sam["min_mask_region_area"],
            )

        def reconstruct_command() -> list[str]:
            return self._python(
                "lego.reconstruction.mast3r_sfm",
                "--data_dir", self.cfg.data_dir,
                "--raw_save_path", self.raw_reconstruction,
                "--resolution", factor,
                "--scenegraph_type", mast3r["scene_graph"],
                "--winsize", mast3r["winsize"],
                "--refid", mast3r["refid"],
                "--min_conf_thr", mast3r["min_confidence"],
                "--lr1", mast3r["lr1"],
                "--niter1", mast3r["niter1"],
                "--lr2", mast3r["lr2"],
                "--niter2", mast3r["niter2"],
                "--model_path", checkpoints / mast3r["checkpoint"],
                "--retrieval_model_path", checkpoints / mast3r["retrieval_checkpoint"],
                "--cache_dir", self.scene_dir / ".cache" / "mast3r",
            )

        def project_command() -> list[str]:
            return self._python(
                "lego.leveling.projection",
                "--raw_pth_path", self.raw_reconstruction,
                "--depth_tolerance", leveling["depth_tolerance"],
                "--depth_accuracy_threshold", leveling["depth_accuracy_threshold"],
                "--voxel_size", leveling["voxel_size"],
                "--sampling_ratio_scale", leveling["sampling_ratio_scale"],
            )

        def map_masks_command() -> list[str]:
            return self._python(
                "lego.leveling.mask_points",
                "--enhanced_data_path", self.mapped_reconstruction,
                "--sam_mask_dir", self.raw_masks,
                "--save_dir", self.mask_mapping,
                "--scale", "default",
                "--scale_method", leveling["scale_method"],
            )

        def assign_levels_command() -> list[str]:
            return self._python(
                "lego.leveling.sampling",
                "--mask_pts_mapping_dir", self.mask_mapping,
                "--sam_mask_dir", self.raw_masks,
                "--scale", "default",
                "--samples_per_mask", leveling["samples_per_mask"],
            )

        def export_levels_command() -> list[str]:
            return self._python(
                "lego.leveling.export_levels",
                "--sam_mask_dir", self.raw_masks,
                "--mask_mapping_dir", self.mask_mapping,
                "--output_dir", self.leveled_masks,
                "--scale", "default",
            )

        def train_rgb_command() -> list[str]:
            args = self._python(
                "lego.gaussian.train_rgb_mast3r",
                "--disable-viewer",
                "--data-dir", self.cfg.data_dir,
                "--data-factor", factor,
                "--result-dir", self.scene_dir,
                "--test-every", test_every,
                _flag("eval_mode", eval_mode),
                "--init", gaussian["init"],
                "--pose", gaussian["poses"],
                "--mast3r-recon", self.raw_reconstruction,
                "--mast3r-min-conf", gaussian["mast3r_min_confidence"],
                "--sample-type", gaussian["sample_type"],
                "--init-num-pts", gaussian["init_num_points"],
                "--voxel-size", gaussian["voxel_size"],
                "--sampling-ratio-scale", gaussian["sampling_ratio_scale"],
                "--max-steps", gaussian["rgb_steps"],
                _flag("depth_loss", gaussian["depth_loss"]),
                _flag("normal_loss", gaussian["normal_loss"]),
                _flag("dist_loss", gaussian["distortion_loss"]),
            )
            return args

        def train_features_command() -> list[str]:
            return self._python(
                "lego.gaussian.train_hierarchy",
                "--disable-viewer",
                "--ckpt", self._rgb_ckpt(),
                "--sam-mask-dir", self.leveled_masks,
                "--data-dir", self.cfg.data_dir,
                "--data-factor", factor,
                "--result-dir", self.scene_dir,
                "--test-every", test_every,
                _flag("eval_mode", eval_mode),
                "--hiera-levels", hierarchy["num_levels"],
                "--hiera-feat-dim", hierarchy["feature_dim"],
                "--hiera-k-levels", hierarchy["sampled_levels"],
                "--max-steps", hierarchy["feature_steps"],
                _flag("enable_rfn_loss", hierarchy["enable_rfn_loss"]),
                "--rfn-weight", hierarchy["rfn_weight"],
                _flag("enable_point_norm_loss", hierarchy["enable_point_norm_loss"]),
                "--point-norm-weight", hierarchy["point_norm_weight"],
                _flag("enable_l2_loss", hierarchy["enable_l2_loss"]),
                "--l2-weight", hierarchy["l2_weight"],
                _flag("hiera_smooth", hierarchy["smooth"]),
                _flag("enable_point_norm", hierarchy["normalize_points"]),
            )

        def build_tree_command() -> list[str]:
            args = self._python(
                "lego.scene_graph.cluster",
                "--ckpt", self._latest_hierarchy_ckpt(),
                "--output_dir", self.clustering_dir,
                "--end_level", cluster_end_level,
                "--sample_ratio", clustering["sample_ratio"],
                "--min_cluster_size", clustering["min_cluster_size"],
                "--min_samples", clustering["min_samples"],
                "--point_thres", clustering["point_threshold"],
                "--spatial_weight", clustering["spatial_weight"],
                "--smooth_k", clustering["smooth_k"],
                "--umap_dim", clustering["umap_dim"],
                "--umap_n_neighbors", clustering["umap_neighbors"],
                "--umap_min_dist", clustering["umap_min_dist"],
                "--recursive_sample_limit", clustering["recursive_sample_limit"],
            )
            if not clustering["use_spatial"]:
                args.append("--no_spatial")
            if not clustering["spatial_smooth"]:
                args.append("--no_spatial_smooth")
            if not clustering["use_umap"]:
                args.append("--no_umap")
            return args

        def select_views_command() -> list[str]:
            return self._python(
                "lego.scene_graph.render_masks",
                "--disable-viewer",
                "--ckpt", self._rgb_ckpt(),
                "--data-dir", self.cfg.data_dir,
                "--data-factor", semantic_factor,
                "--result-dir", self.scene_dir,
                "--test-every", d["data"]["test_every"],
                "--top-tau", semantics["top_frames"],
            )

        def build_relation_graph_command() -> list[str]:
            return self._python(
                "lego.scene_graph.relation_graph",
                "--ckpt", self._latest_hierarchy_ckpt(),
                "--clustering-dir", self.clustering_dir,
                "--output", self.clustering_dir / "relation_graph.npz",
                "--voxel-size-ratio", reasoning_graph["voxel_size_ratio"],
                "--contact-distance-ratio", reasoning_graph["contact_distance_ratio"],
                "--neighbor-k", reasoning_graph["neighbor_k"],
                "--max-object-neighbors", reasoning_graph["max_object_neighbors"],
            )

        def match_sam_command() -> list[str]:
            return self._python(
                "lego.scene_graph.match_sam",
                "--data-dir", self.cfg.data_dir,
                "--data-factor", semantic_factor,
                "--cluster-mask-dir", self.clustering_dir / "masks",
                "--sam-mask-dir", self.leveled_masks,
                "--output-dir", self.clustering_dir / "masks",
                "--ioc-threshold", semantics["ioc_threshold"],
                _flag("use_batch", semantics["match_in_batches"]),
            )

        def extract_clip_command() -> list[str]:
            return self._python(
                "lego.semantics.clip",
                "--result-dir", self.scene_dir,
                "--data-dir", self.cfg.data_dir,
                "--data-factor", semantic_factor,
            )

        return {
            "generate-masks": Stage("generate-masks", masks_command, lambda: list(self.raw_masks.glob("mask_bool_*.npz"))),
            "reconstruct": Stage("reconstruct", reconstruct_command, lambda: [self.raw_reconstruction]),
            "project": Stage("project", project_command, lambda: [self.mapped_reconstruction]),
            "map-masks": Stage("map-masks", map_masks_command, lambda: [self.mask_mapping / "mapping_0_default.pth"]),
            "assign-levels": Stage("assign-levels", assign_levels_command, lambda: [self.mask_mapping / "mapping_level_proximity_0_default.pth"]),
            "export-levels": Stage("export-levels", export_levels_command, lambda: list(self.leveled_masks.glob("*_level.npz"))),
            "train-rgb": Stage("train-rgb", train_rgb_command, lambda: [self._rgb_ckpt()]),
            "train-features": Stage("train-features", train_features_command, lambda: list((self.scene_dir / "ckpts").glob("ckpt_hiera_*.pt"))),
            "build-tree": Stage("build-tree", build_tree_command, lambda: [self.clustering_dir / "label_matrix.npz", self.clustering_dir / "cluster_tree.json"]),
            "build-relation-graph": Stage("build-relation-graph", build_relation_graph_command, lambda: [self.clustering_dir / "relation_graph.npz"]),
            "select-views": Stage("select-views", select_views_command, lambda: [path for path in (self.clustering_dir / "masks").glob("frame_*.npz") if "_CLIP" not in path.name]),
            "match-sam": Stage("match-sam", match_sam_command, lambda: list((self.clustering_dir / "masks").glob("frame_*_CLIP.npz"))),
            "extract-clip": Stage("extract-clip", extract_clip_command, lambda: [self.clustering_dir / "cluster_features_CLIP.npz"]),
        }

    @staticmethod
    def _outputs_exist(paths: list[Path]) -> bool:
        return bool(paths) and all(path.exists() and (not path.is_dir() or any(path.iterdir())) for path in paths)

    @staticmethod
    def _manifest_matches(manifest: Path, command: list[str]) -> bool:
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return payload.get("command") == command

    @staticmethod
    def _child_env() -> dict[str, str]:
        env = os.environ.copy()
        env["MKL_THREADING_LAYER"] = "GNU"
        numba_cache = Path(tempfile.gettempdir()) / "lego-numba-cache"
        numba_cache.mkdir(parents=True, exist_ok=True)
        env.setdefault("NUMBA_CACHE_DIR", str(numba_cache))
        return env

    def run(self, start: str | None = None, end: str | None = None) -> None:
        stages = self._stages()
        start_index = STAGE_NAMES.index(start) if start else 0
        end_index = STAGE_NAMES.index(end) if end else len(STAGE_NAMES) - 1
        if start_index > end_index:
            raise ValueError("--from-stage must not come after --to-stage")
        if not self.dry_run:
            self.scene_dir.mkdir(parents=True, exist_ok=True)
            self.manifest_dir.mkdir(parents=True, exist_ok=True)
            write_resolved_config(self.cfg)

        dirty_stages: set[str] = set()
        for name in STAGE_NAMES[start_index : end_index + 1]:
            stage = stages[name]
            manifest = self.manifest_dir / f"{name}.json"
            command = stage.command()
            dependency_changed = any(dep in dirty_stages for dep in STAGE_DEPENDENCIES[name])
            if (
                not self.force
                and not dependency_changed
                and manifest.exists()
                and self._outputs_exist(stage.outputs())
                and self._manifest_matches(manifest, command)
            ):
                print(f"[skip] {name}: command, dependencies, and outputs are unchanged")
                continue
            dirty_stages.add(name)
            print(f"[run] {name}\n  {shlex.join(command)}")
            if self.dry_run:
                continue
            for dependent in _dependent_stages(name):
                (self.manifest_dir / f"{dependent}.json").unlink(missing_ok=True)
            started = datetime.now(timezone.utc)
            subprocess.run(command, cwd=self.repo, env=self._child_env(), check=True)
            outputs = stage.outputs()
            if not self._outputs_exist(outputs):
                raise RuntimeError(f"Stage {name} finished without expected outputs: {outputs}")
            payload = {
                "stage": name,
                "started_at": started.isoformat(),
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "command": command,
                "outputs": [str(path) for path in outputs],
            }
            manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
