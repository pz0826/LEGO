from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from lego import REPO_ROOT


_ENV_PATTERN = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?:,([^}]*))?\}")


@dataclass(frozen=True)
class LoadedConfig:
    data: dict[str, Any]
    path: Path
    repo_root: Path

    @property
    def dataset(self) -> str:
        return str(self.data["scene"]["dataset"])

    @property
    def scene(self) -> str:
        return str(self.data["scene"]["name"])

    @property
    def data_name(self) -> str:
        return str(self.data["scene"].get("data_name", self.scene))

    @property
    def data_dir(self) -> Path:
        directory = self.data.get("dataset", {}).get("directory", self.dataset)
        return Path(self.data["paths"]["data_root"]) / str(directory) / self.data_name

    @property
    def output_dir(self) -> Path:
        return Path(self.data["paths"]["output_root"]) / self.dataset / self.scene


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_with_includes(path: Path, stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in stack:
        chain = " -> ".join(str(item) for item in (*stack, path))
        raise ValueError(f"Cyclic config include: {chain}")
    with path.open("r", encoding="utf-8") as handle:
        current = yaml.safe_load(handle) or {}
    includes = current.pop("include", [])
    if isinstance(includes, str):
        includes = [includes]
    merged: dict[str, Any] = {}
    for include in includes:
        merged = _merge(merged, _read_with_includes(path.parent / include, (*stack, path)))
    return _merge(merged, current)


def _resolve_value(value: Any, repo_root: Path) -> Any:
    if isinstance(value, dict):
        return {key: _resolve_value(item, repo_root) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_value(item, repo_root) for item in value]
    if not isinstance(value, str):
        return value
    value = value.replace("${repo}", str(repo_root))

    def replace_env(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise ValueError(f"Required environment variable is not set: {name}")

    return os.path.expanduser(_ENV_PATTERN.sub(replace_env, value))


def _set_dotted(data: dict[str, Any], key: str, value: Any) -> None:
    target = data
    parts = key.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


def resolve_scene_config(value: str | Path, repo_root: Path = REPO_ROOT) -> Path:
    candidate = Path(value)
    if candidate.is_file():
        return candidate.resolve()
    normalized = str(value).strip("/")
    if "/" not in normalized:
        matches = list((repo_root / "configs" / "scenes").glob(f"*/{normalized}.yaml"))
        if len(matches) == 1:
            return matches[0].resolve()
        if len(matches) > 1:
            raise ValueError(f"Scene name is ambiguous; use dataset/scene: {normalized}")
    path = repo_root / "configs" / "scenes" / f"{normalized}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Scene config not found: {path}")
    return path.resolve()


def load_config(
    value: str | Path,
    overrides: Iterable[str] = (),
    repo_root: Path = REPO_ROOT,
) -> LoadedConfig:
    path = resolve_scene_config(value, repo_root)
    raw = _read_with_includes(path)
    env_overrides = {
        "LEGO_DATA_ROOT": "paths.data_root",
        "LEGO_OUTPUT_ROOT": "paths.output_root",
        "LEGO_CHECKPOINT_ROOT": "paths.checkpoint_root",
    }
    for env_name, key in env_overrides.items():
        if env_name in os.environ:
            _set_dotted(raw, key, os.environ[env_name])
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must be key=value: {override}")
        key, text = override.split("=", 1)
        _set_dotted(raw, key, yaml.safe_load(text))
    data = _resolve_value(raw, repo_root)
    for section in ("scene", "paths", "sam", "mast3r", "gaussian", "hierarchy", "clustering"):
        if section not in data:
            raise ValueError(f"Missing required config section: {section}")
    return LoadedConfig(data=data, path=path, repo_root=repo_root)


def write_resolved_config(config: LoadedConfig) -> Path:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / "resolved_config.yaml"
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.data, handle, sort_keys=False)
    return path
