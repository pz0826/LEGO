from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def bootstrap_third_party() -> None:
    """Expose vendored research dependencies without modifying user PYTHONPATH."""
    paths = (
        REPO_ROOT / "third_party" / "gsplat",
        REPO_ROOT / "third_party" / "mast3r",
        REPO_ROOT / "third_party" / "mast3r" / "dust3r",
        REPO_ROOT / "third_party" / "mast3r" / "asmk",
        REPO_ROOT / "third_party" / "segment_anything",
    )
    for path in reversed(paths):
        value = str(path)
        if path.exists() and value not in sys.path:
            sys.path.insert(0, value)
