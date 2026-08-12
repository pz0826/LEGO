from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from lego import REPO_ROOT
from lego.config import load_config
from lego.pipeline import PipelineRunner, STAGE_NAMES
from lego.scene_graph.artifacts import load_clustering_artifacts
from lego.scene_graph.relation_graph import (
    load_relation_graph,
    validate_relation_graph_artifacts,
)
from lego.scene_graph.validate import validate_clustering_output


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("scene", help="Scene id (dataset/scene) or a YAML config path")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Override key=value")


def _latest_hierarchy_ckpt(output_dir: Path) -> Path:
    files = list((output_dir / "ckpts").glob("ckpt_hiera_*.pt"))
    if not files:
        raise FileNotFoundError(f"No hierarchical checkpoint found in {output_dir / 'ckpts'}")
    return max(files, key=lambda path: path.stat().st_mtime)


def _validate_scene(scene: str, overrides: list[str]) -> int:
    import numpy as np

    cfg = load_config(scene, overrides)
    output = cfg.output_dir
    errors: list[str] = []
    label_path = output / "clustering" / "label_matrix.npz"
    tree_path = output / "clustering" / "cluster_tree.json"
    feature_path = output / "clustering" / "cluster_features_CLIP.npz"
    relation_graph_path = output / "clustering" / "relation_graph.npz"
    if not label_path.is_file():
        errors.append(f"missing {label_path}")
    if not tree_path.is_file():
        errors.append(f"missing {tree_path}")
    if not feature_path.is_file():
        errors.append(f"missing {feature_path}")
    if not relation_graph_path.is_file():
        errors.append(f"missing {relation_graph_path}")
    if errors:
        print("Validation failed:\n- " + "\n- ".join(errors))
        return 1

    if not validate_clustering_output(str(output / "clustering")):
        return 1

    try:
        artifacts = load_clustering_artifacts(output / "clustering")
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        print(f"Validation failed: {exc}")
        return 1
    labels = artifacts.label_matrix
    tree = artifacts.cluster_tree
    try:
        relation_graph = load_relation_graph(relation_graph_path)
        validate_relation_graph_artifacts(relation_graph, artifacts)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        errors.append(f"invalid relation graph: {exc}")
    features = np.load(feature_path)
    end_level = int(cfg.data["clustering"]["end_level"])
    if artifacts.max_scene_level != end_level:
        errors.append(
            f"clustering ends at scene level {artifacts.max_scene_level}, "
            f"expected {end_level}"
        )
    if len(features["cluster_ids"]) != len(features["cluster_features"]):
        errors.append("CLIP cluster ids and feature rows differ")
    if errors:
        print("Validation failed:\n- " + "\n- ".join(errors))
        return 1
    print(
        f"Validation passed: {labels.shape[0]} Gaussians, {labels.shape[1]} levels, "
        f"{len(tree)} tree nodes, {len(features['cluster_ids'])} CLIP clusters"
    )
    return 0


def _evaluation_report_dir(cfg) -> Path:
    return cfg.output_dir.parent / "eval" / cfg.scene


def _evaluation_command(cfg, report_dir: Path, save_visualizations: bool) -> list[str]:
    data = cfg.data
    profile = data["dataset"]["evaluation"]
    protocol = str(profile["protocol"])
    evaluator = cfg.repo_root / str(profile["evaluator"])
    data_root = Path(data["paths"]["data_root"])
    dataset_dir = data_root / str(data["dataset"]["directory"])
    labels_dir = data_root / str(profile["labels"])
    results_dir = cfg.output_dir.parent
    settings = data.get("evaluation", {})
    evaluation_scenes = settings.get("scenes", [cfg.scene])
    if isinstance(evaluation_scenes, str):
        evaluation_scenes = [evaluation_scenes]
    if not evaluation_scenes:
        raise ValueError("evaluation.scenes must contain at least one annotation scene")
    evaluation_factor_value = settings.get("factor")
    evaluation_factor = (
        data["data"]["factor"]
        if evaluation_factor_value is None
        else evaluation_factor_value
    )
    common = [
        sys.executable,
        str(evaluator),
        "--report_dir",
        str(report_dir),
        "--scenes",
        *(str(scene) for scene in evaluation_scenes),
    ]
    if save_visualizations:
        common.extend(["--save_vis", "--vis_dir", str(report_dir / "visualizations")])

    if protocol == "3d_ovs":
        evaluation_levels = settings.get(
            "num_levels", data["clustering"]["end_level"]
        )
        return [
            *common,
            "--results_dir", str(results_dir),
            "--label_dir", str(labels_dir),
            "--data_dir", str(dataset_dir),
            "--num_levels", str(evaluation_levels),
            "--cluster_thresh", str(settings["cluster_threshold"]),
            "--level_selection_margin", str(settings.get("level_selection_margin", 0.0)),
            "--factor", str(evaluation_factor),
        ]
    if protocol == "lerf":
        evaluation_levels = settings.get(
            "num_levels", data["clustering"]["end_level"]
        )
        return [
            *common,
            "--results_dir", str(results_dir),
            "--lerf_label_dir", str(labels_dir),
            "--lerf_data_dir", str(dataset_dir),
            "--num_levels", str(evaluation_levels),
            "--cluster_thresh", str(settings["cluster_threshold"]),
            "--smoothing_kernel_ratio", str(settings["smoothing_kernel_ratio"]),
            "--factor", str(evaluation_factor),
        ]
    if protocol == "cor":
        reasoning = data["reasoning"]
        graph = reasoning["graph"]
        search = reasoning["search"]
        command = [
            *common,
            "--results_dir", str(results_dir),
            "--lerf_label_dir", str(labels_dir),
            "--lerf_data_dir", str(dataset_dir),
            "--factor", str(evaluation_factor),
            "--llm_model", str(reasoning["llm"]["model"]),
            "--llm_base_url", str(reasoning["llm"]["base_url"]),
            "--llm_temperature", str(reasoning["llm"]["temperature"]),
            "--llm_max_tokens", str(reasoning["llm"]["max_tokens"]),
            "--graph_mode", str(settings.get("graph_mode", "typed")),
            "--cor_thresh", str(settings.get("cor_threshold", 0.9)),
            "--top_k_chains", str(search["top_k"]),
            "--result_k", str(search["result_k"]),
            "--seed_object_k", str(search["seed_object_k"]),
            "--seed_nodes_per_object", str(search["seed_nodes_per_object"]),
            "--anchor_weight", str(search["anchor_weight"]),
            "--relation_weight", str(search["relation_weight"]),
            "--similarity_score_mode", str(search["similarity_score_mode"]),
            "--voxel_size_ratio", str(graph["voxel_size_ratio"]),
            "--contact_distance_ratio", str(graph["contact_distance_ratio"]),
            "--neighbor_k", str(graph["neighbor_k"]),
            "--max_object_neighbors", str(graph["max_object_neighbors"]),
        ]
        command.append(
            "--object_consistent_results"
            if search["object_consistent_results"]
            else "--no-object_consistent_results"
        )
        data_scene = settings.get("data_scene")
        if data_scene:
            command.extend(["--data_scene", str(data_scene)])
        return command
    if protocol == "nvos":
        command = [
            *common,
            "--results_dir", str(results_dir),
            "--nvos_dir", str(labels_dir),
            "--llff_dir", str(dataset_dir),
            "--level", str(settings["level"]),
            "--factor", str(evaluation_factor),
            "--mode", str(settings["nvos_mode"]),
            "--top_k", str(settings["top_k"]),
            "--cluster_score_ratio", str(settings["cluster_score_ratio"]),
            "--level_score_margin", str(settings["level_score_margin"]),
        ]
        if settings.get("auto_select", False):
            command.append("--auto_select")
        return command
    if protocol == "spin_nerf":
        command = [
            *common,
            "--results_dir", str(results_dir),
            "--scene_result_dir", str(cfg.output_dir),
            "--spinnerf_dir", str(dataset_dir),
            "--label_dir", str(labels_dir),
            "--llff_dir", str(data_root / "llff"),
            "--level", str(settings["level"]),
            "--factor", str(evaluation_factor),
            "--top_k", str(settings["top_k"]),
            "--mask_threshold", str(settings["mask_threshold"]),
        ]
        if settings.get("auto_select", False):
            command.append("--auto_select")
            command.extend(
                [
                    "--mask_thresholds",
                    *(str(value) for value in settings["mask_thresholds"]),
                ]
            )
        return command
    raise ValueError(f"Unsupported evaluation protocol: {protocol}")


def _run_evaluation(cfg, save_visualizations: bool, dry_run: bool) -> int:
    report_dir = _evaluation_report_dir(cfg)
    command = _evaluation_command(cfg, report_dir, save_visualizations)
    if dry_run:
        print("[eval] " + " ".join(command))
        return 0

    report_dir.mkdir(parents=True, exist_ok=True)
    command_path = report_dir / "command.json"
    command_payload = {
        "scene": f"{cfg.dataset}/{cfg.scene}",
        "command": command,
        "visualizations": save_visualizations,
    }
    command_path.write_text(json.dumps(command_payload, indent=2) + "\n", encoding="utf-8")
    log_path = report_dir / "eval.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=cfg.repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log_file.write(line)
        returncode = process.wait()
    command_payload["returncode"] = returncode
    command_path.write_text(json.dumps(command_payload, indent=2) + "\n", encoding="utf-8")
    return returncode


def _doctor() -> int:
    numba_cache = Path(tempfile.gettempdir()) / "lego-numba-cache"
    numba_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(numba_cache))
    checks = [
        "torch",
        "torchvision",
        "cv2",
        "open3d",
        "hdbscan",
        "umap",
        "open_clip",
        "viser",
        "pycolmap",
        "faiss",
        "asmk.hamming",
        "gsplat",
        "gsplat.csrc",
        "mast3r",
        "dust3r",
        "segment_anything",
    ]
    failed = False
    for name in checks:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "unknown")
            print(f"[ok] {name}: {version}")
        except Exception as exc:
            failed = True
            print(f"[fail] {name}: {type(exc).__name__}: {exc}")
    try:
        importlib.import_module("dust3r.utils.path_to_croco")
        module = importlib.import_module("models.curope")
        print(f"[ok] MASt3R RoPE2D: {module.__name__}")
    except Exception as exc:
        failed = True
        print(f"[fail] MASt3R RoPE2D: {type(exc).__name__}: {exc}")
    try:
        import torch

        print(f"CUDA build: {torch.version.cuda}; available: {torch.cuda.is_available()}")
    except Exception:
        pass
    for relative in (
        "third_party/gsplat/gsplat/cuda/csrc/third_party/glm/glm/glm.hpp",
        "third_party/mast3r/dust3r/dust3r/__init__.py",
        "third_party/segment_anything/segment_anything/__init__.py",
    ):
        path = REPO_ROOT / relative
        print(f"[{'ok' if path.exists() else 'fail'}] {relative}")
        failed |= not path.exists()
    try:
        cfg = load_config("3d_ovs/room")
        checkpoint_root = Path(cfg.data["paths"]["checkpoint_root"])
        checkpoint_entries = (
            ("sam.checkpoint", cfg.data["sam"]["checkpoint"]),
            ("mast3r.checkpoint", cfg.data["mast3r"]["checkpoint"]),
            ("mast3r.retrieval_checkpoint", cfg.data["mast3r"]["retrieval_checkpoint"]),
            ("mast3r.retrieval_codebook", cfg.data["mast3r"]["retrieval_codebook"]),
        )
        for label, filename in checkpoint_entries:
            path = checkpoint_root / filename
            print(f"[{'ok' if path.is_file() else 'fail'}] {label}: {path}")
            failed |= not path.is_file()
    except Exception as exc:
        failed = True
        print(f"[fail] retrieval artifacts: {type(exc).__name__}: {exc}")
    return int(failed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lego", description="LEGO research pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run a range of pipeline stages")
    _add_config_args(run)
    run.add_argument("--from-stage", choices=STAGE_NAMES, help="First stage to run.")
    run.add_argument("--to-stage", choices=STAGE_NAMES, help="Last stage to run.")
    run.add_argument("--force", action="store_true", help="Rerun selected stages.")
    run.add_argument("--dry-run", action="store_true", help="Print commands without running them.")

    config = subparsers.add_parser("config", help="Print the resolved scene config")
    _add_config_args(config)

    validate = subparsers.add_parser("validate", help="Validate final scene artifacts")
    _add_config_args(validate)

    viewer = subparsers.add_parser("viewer", help="Launch the local Viser viewer")
    _add_config_args(viewer)
    viewer.add_argument("--port", type=int, default=8080, help="Viewer port.")
    viewer.add_argument("--no-query", action="store_true", help="Disable text queries.")
    viewer.add_argument(
        "--scene-graph", action="store_true", help="Enable LLM-guided scene-graph queries."
    )

    evaluate = subparsers.add_parser("eval", help="Evaluate one scene and save reports")
    _add_config_args(evaluate)
    evaluate.add_argument(
        "--no-visualizations", action="store_true", help="Skip evaluation visualizations."
    )
    evaluate.add_argument(
        "--dry-run", action="store_true", help="Print the evaluator command without running it."
    )

    subparsers.add_parser("doctor", help="Check dependencies and compiled extensions")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        return _doctor()
    if args.command == "validate":
        return _validate_scene(args.scene, args.overrides)

    cfg = load_config(args.scene, args.overrides)
    if args.command == "config":
        print(yaml.safe_dump(cfg.data, sort_keys=False))
        return 0
    if args.command == "run":
        PipelineRunner(cfg, dry_run=args.dry_run, force=args.force).run(args.from_stage, args.to_stage)
        return 0
    if args.command == "eval":
        return _run_evaluation(cfg, not args.no_visualizations, args.dry_run)
    if args.command == "viewer":
        reasoning = cfg.data["reasoning"]
        llm = reasoning["llm"]
        search = reasoning["search"]
        command = [
            sys.executable,
            "-m",
            "lego.viewer.app",
            "--ckpt",
            str(_latest_hierarchy_ckpt(cfg.output_dir)),
            "--output_dir",
            str(cfg.output_dir),
            "--clustering_dir",
            str(cfg.output_dir / "clustering"),
            "--port",
            str(args.port),
        ]
        if not args.no_query:
            command.append("--enable_query")
        if args.scene_graph:
            command.extend(
                [
                    "--enable_scene_graph",
                    "--relation_graph", str(cfg.output_dir / "clustering" / "relation_graph.npz"),
                    "--llm_model", str(llm["model"]),
                    "--llm_base_url", str(llm["base_url"]),
                    "--llm_temperature", str(llm["temperature"]),
                    "--llm_max_tokens", str(llm["max_tokens"]),
                    "--search_top_k", str(search["top_k"]),
                    "--search_result_k", str(search["result_k"]),
                    "--seed_object_k", str(search["seed_object_k"]),
                    "--seed_nodes_per_object", str(search["seed_nodes_per_object"]),
                    "--anchor_weight", str(search["anchor_weight"]),
                    "--relation_weight", str(search["relation_weight"]),
                    "--similarity_score_mode", str(search["similarity_score_mode"]),
                    "--result_score_ratio", str(search["result_score_ratio"]),
                    (
                        "--object_consistent_results"
                        if search["object_consistent_results"]
                        else "--no-object_consistent_results"
                    ),
                ]
            )
        return subprocess.run(command, cwd=REPO_ROOT, check=False).returncode
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
