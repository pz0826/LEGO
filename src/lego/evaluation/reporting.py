"""Write portable, per-scene evaluation reports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def write_evaluation_report(
    report_dir: str | Path,
    protocol: str,
    payload: dict[str, Any],
) -> Path:
    """Write machine-readable metrics and a JSON-lines per-example text report."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "protocol": protocol,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **_json_value(payload),
    }
    metrics_path = report_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        f"protocol: {protocol}",
        f"created_at: {report['created_at']}",
        "",
    ]
    for scene, scene_report in report.get("scenes", {}).items():
        lines.append(f"[scene] {scene}")
        for key, value in scene_report.get("summary", {}).items():
            lines.append(f"{key}: {value}")
        for example in scene_report.get("examples", []):
            lines.append(json.dumps(example, sort_keys=True))
        lines.append("")
    if report.get("overall"):
        lines.append("[overall]")
        for key, value in report["overall"].items():
            lines.append(f"{key}: {value}")
    (report_dir / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics_path
