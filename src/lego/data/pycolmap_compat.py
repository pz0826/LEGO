from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap


@dataclass(frozen=True)
class _Image:
    image: object

    @property
    def name(self) -> str:
        return self.image.name

    @property
    def camera_id(self) -> int:
        return self.image.camera_id

    @property
    def tvec(self) -> np.ndarray:
        return np.asarray(self.image.cam_from_world.translation)

    def R(self) -> np.ndarray:
        return np.asarray(self.image.cam_from_world.rotation.matrix())


@dataclass(frozen=True)
class _Camera:
    camera: object

    @property
    def camera_type(self) -> str:
        return self.camera.model.name

    @property
    def width(self) -> int:
        return self.camera.width

    @property
    def height(self) -> int:
        return self.camera.height

    @property
    def fx(self) -> float:
        return self.camera.focal_length_x

    @property
    def fy(self) -> float:
        return self.camera.focal_length_y

    @property
    def cx(self) -> float:
        return self.camera.principal_point_x

    @property
    def cy(self) -> float:
        return self.camera.principal_point_y

    def _extra(self, index: int) -> float:
        indices = list(self.camera.extra_params_idxs())
        return float(self.camera.params[indices[index]]) if index < len(indices) else 0.0

    @property
    def k1(self) -> float:
        return self._extra(0)

    @property
    def k2(self) -> float:
        return self._extra(1)

    @property
    def p1(self) -> float:
        return self._extra(2)

    @property
    def p2(self) -> float:
        return self._extra(3)

    @property
    def k3(self) -> float:
        return self._extra(2)

    @property
    def k4(self) -> float:
        return self._extra(3)


class SceneManager:
    """Expose the legacy SceneManager fields on official pycolmap releases."""

    def __init__(self, colmap_dir: str | Path):
        reconstruction = pycolmap.Reconstruction(str(colmap_dir))
        self.images = {
            image_id: _Image(image) for image_id, image in reconstruction.images.items()
        }
        self.cameras = {
            camera_id: _Camera(camera)
            for camera_id, camera in reconstruction.cameras.items()
        }
        point_items = list(reconstruction.points3D.items())
        self.points3D = np.asarray([point.xyz for _, point in point_items])
        self.point3D_errors = np.asarray([point.error for _, point in point_items])
        self.point3D_colors = np.asarray([point.color for _, point in point_items])
        self.name_to_image_id = {
            image.name: image_id for image_id, image in reconstruction.images.items()
        }
        self.point3D_id_to_point3D_idx = {
            point_id: index for index, (point_id, _) in enumerate(point_items)
        }
        self.point3D_id_to_images = {
            point_id: [
                (element.image_id, element.point2D_idx)
                for element in point.track.elements
            ]
            for point_id, point in point_items
        }

    def load_cameras(self) -> None:
        pass

    def load_images(self) -> None:
        pass

    def load_points3D(self) -> None:
        pass
