"""Posed-image conditioning for TencentARC/Pixal3D's average-fusion checkpoints."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from .modules.proj_grid import FRONT_VIEW


MV_REVISION = "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f"


@dataclass
class View:
    image: Image.Image
    fov: float
    distance: float
    transform: np.ndarray


@dataclass
class ViewSet:
    views: list[View]
    mesh_scale: float


def _load_image(path, remove_background):
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
    if remove_background and rgba.getchannel("A").getextrema()[0] == 255:
        # Keep the original framing. Cropping would invalidate the camera.
        from rembg import remove
        rgba = remove(rgba.convert("RGB")).convert("RGBA")
    return rgba


def load_views(directory, num_views=None, remove_background=True):
    """Read upstream transforms.json (Blender camera-to-world, horizontal FOV in radians)."""
    directory = Path(directory).resolve()
    data = json.loads((directory / "transforms.json").read_text())
    frames = data.get("frames") if isinstance(data, dict) else None
    if not isinstance(frames, list) or not frames:
        raise ValueError("transforms.json needs a nonempty frames list")
    if num_views is not None and not 1 <= num_views <= len(frames):
        raise ValueError(f"--num-views must be between 1 and {len(frames)}")
    scale = float(data.get("mesh_scale", 1))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("mesh_scale must be finite and positive")

    views = []
    for i, frame in enumerate(frames[:num_views]):
        if not isinstance(frame, dict) or not isinstance(frame.get("file_path"), str):
            raise ValueError(f"Frame {i} needs a file_path")
        path = (directory / frame["file_path"]).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise ValueError(f"Frame {i} must name a file inside the views directory")
        fov = float(frame.get("camera_angle_x", data.get("camera_angle_x", 0)))
        if not 0 < fov < math.pi:
            raise ValueError(f"Frame {i} needs camera_angle_x in radians between 0 and pi")
        camera = np.asarray(frame.get("transform_matrix"), dtype=np.float64)
        if (camera.shape != (4, 4) or not np.isfinite(camera).all()
                or not np.allclose(camera[3], [0, 0, 0, 1])
                or abs(np.linalg.det(camera[:3, :3])) < 1e-8):
            raise ValueError(f"Frame {i} needs an invertible 4x4 camera transform_matrix")
        distance = float(np.linalg.norm(camera[:3, 3]))
        if distance <= 0:
            raise ValueError(f"Frame {i} camera is at the origin")
        if i == 0:
            # Snap the main camera to the generation frame, preserving relative poses.
            front = FRONT_VIEW.copy()
            front[1, 3] = -distance
            rebase = front @ np.linalg.inv(camera)
        transform = (rebase @ camera).astype(np.float32)
        views.append(View(_load_image(path, remove_background), fov, distance, transform))
    return ViewSet(views, scale)


def extract_multiview(extractor, views, image_size):
    """Average global and projected features, keeping one view on device at a time."""
    scale = mx.array([views.mesh_scale])
    for i, view in enumerate(views.views):
        # Resize before premultiplication, as in TencentARC/Pixal3D inference_mv.py.
        image = view.image.resize((image_size, image_size), Image.Resampling.LANCZOS)
        rgba = np.asarray(image, dtype=np.float32) / 255.0
        rgb = mx.array((rgba[..., :3] * rgba[..., 3:])[None])
        glob, proj = extractor(rgb, mx.array([view.fov]), mx.array([view.distance]),
                               scale, mx.array(view.transform[None]))
        if i == 0:
            global_sum, proj_sum = glob, proj
        else:
            global_sum, proj_sum = global_sum + glob, proj_sum + proj
        mx.eval(global_sum, proj_sum)
        del glob, proj
    count = len(views.views)
    return global_sum / count, proj_sum / count
