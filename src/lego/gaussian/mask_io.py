from __future__ import annotations

import glob
import os
from typing import Dict, List


def load_sam_mask_files(sam_mask_dir: str, image_names: List[str]) -> Dict[str, str]:
    """Match leveled sparse masks to COLMAP image names."""
    npz_files = sorted(glob.glob(os.path.join(sam_mask_dir, "*_level.npz")))
    matched: Dict[str, str] = {}
    for image_name in image_names:
        image_base = os.path.splitext(image_name)[0]
        for npz_file in npz_files:
            if image_base in os.path.splitext(os.path.basename(npz_file))[0]:
                matched[image_name] = npz_file
                break
    print(f"Found {len(matched)}/{len(image_names)} leveled SAM mask files")
    return matched
