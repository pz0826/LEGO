import os
from typing import List

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from tqdm import tqdm


def _relative_files(directory: str) -> List[str]:
    paths = []
    for root, _, filenames in os.walk(directory):
        for filename in filenames:
            paths.append(os.path.relpath(os.path.join(root, filename), directory))
    return paths


def create_downsampled_image_folder(
    image_dir: str, output_dir: str, factor: int
) -> str:
    """Create an images_N directory without changing an existing one."""
    if factor <= 1:
        return image_dir
    if os.path.isdir(output_dir):
        return output_dir
    if not os.path.isdir(image_dir):
        raise ValueError(f"Image folder {image_dir} does not exist.")

    print(f"Downscaling images by {factor}x from {image_dir} to {output_dir}.")
    os.makedirs(output_dir, exist_ok=False)
    for relative_path in tqdm(sorted(_relative_files(image_dir))):
        image_path = os.path.join(image_dir, relative_path)
        output_path = os.path.join(
            output_dir, os.path.splitext(relative_path)[0] + ".png"
        )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        image = imageio.imread(image_path)[..., :3]
        size = (
            max(1, image.shape[1] // factor),
            max(1, image.shape[0] // factor),
        )
        resized = np.asarray(Image.fromarray(image).resize(size, Image.BILINEAR))
        imageio.imwrite(output_path, resized)
    return output_dir


def resolve_image_folder(data_dir: str, factor: int) -> str:
    """Resolve the canonical image folder, creating downsampled images if needed."""
    factor = int(factor)
    if factor < 1:
        raise ValueError(f"Image factor must be at least 1; got {factor}.")

    source_dir = os.path.join(data_dir, "images")
    if factor == 1:
        if not os.path.isdir(source_dir):
            raise ValueError(f"Image folder {source_dir} does not exist.")
        return source_dir

    output_dir = os.path.join(data_dir, f"images_{factor}")
    return create_downsampled_image_folder(source_dir, output_dir, factor)
