"""Posed-image conditioning for TencentARC/Pixal3D's average-fusion checkpoints."""

from dataclasses import dataclass
import json
import math
import warnings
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


# An angular tolerance is independent of the units used for the camera rig.
MAIN_AIM_TOLERANCE = 1e-3  # radians, about 0.057 degrees


def _camera_pose(frame, i):
    try:
        camera = np.asarray(frame.get("transform_matrix"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Frame {i} needs a numeric 4x4 transform_matrix") from exc
    if (camera.shape != (4, 4) or not np.isfinite(camera).all()
            or not np.allclose(camera[3], [0, 0, 0, 1], rtol=0, atol=1e-7)):
        raise ValueError(f"Frame {i} needs a finite affine 4x4 transform_matrix")
    rotation = camera[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0)
            or abs(np.linalg.det(rotation) - 1) > 1e-4):
        raise ValueError(f"Frame {i} needs a right-handed rotation without scale or shear")

    eye = camera[:3, 3]
    distance = math.hypot(*eye)
    if not 0 < distance < math.inf:
        raise ValueError(f"Frame {i} needs a finite camera distance greater than zero")
    # In Blender coordinates the camera looks down -Z. A detail view may
    # exclude the origin from the image, but it must still be in front.
    direction = eye / distance
    back = rotation[:, 2]
    depth = direction @ back
    if depth <= 0:
        raise ValueError(f"Frame {i} must face the object. Check Blender camera-to-world "
                         "axes (-Z forward, +Y up) and convert OpenCV poses first")
    if i == 0:
        angle = math.atan2(np.linalg.norm(np.cross(direction, back)), depth)
        if angle > MAIN_AIM_TOLERANCE:
            raise ValueError("Frame 0 must aim at the origin. Put the centred full view "
                             "first and detail views later")
        if not np.allclose(rotation, FRONT_VIEW[:3, :3], atol=1e-4, rtol=0):
            warnings.warn("Frame 0 is not the canonical front view. The result will "
                          "be oriented relative to this camera.", UserWarning, stacklevel=3)
    return camera, distance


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

    selected = []
    for i, frame in enumerate(frames[:num_views]):
        if not isinstance(frame, dict) or not isinstance(frame.get("file_path"), str):
            raise ValueError(f"Frame {i} needs a file_path")
        path = (directory / frame["file_path"]).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise ValueError(f"Frame {i} must name a file inside the views directory")
        fov = float(frame.get("camera_angle_x", data.get("camera_angle_x", 0)))
        if not 0 < fov < math.pi:
            raise ValueError(f"Frame {i} needs camera_angle_x in radians between 0 and pi")
        camera, distance = _camera_pose(frame, i)
        with Image.open(path) as image:
            if image.width != image.height:
                raise ValueError(f"Frame {i} needs a square image. Calibrate the square "
                                 "framing before supplying the camera pose")
        selected.append((path, fov, camera, distance))

    # Validate the entire selection before doing any background removal.
    views = []
    for i, (path, fov, camera, distance) in enumerate(selected):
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
