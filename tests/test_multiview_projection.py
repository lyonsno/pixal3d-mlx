"""Numerical checks against TencentARC/Pixal3D without a PyTorch dependency."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

from generate_pixal3d import extract_proj_features
from trellmlx.models.dinov3_proj import DinoV3ProjFeatureExtractor
from trellmlx.modules.proj_grid import project_points_to_image
from trellmlx.multiview import ViewSet, extract_multiview, load_views


def ramp(size):
    y, x = np.indices((size, size), dtype=np.float32)
    return mx.array(np.stack((x, y), axis=-1)[None])


class RampDino:
    patch_size = 8
    hidden_size = 2
    num_prefix_tokens = 1

    def __call__(self, image):
        return mx.concatenate([image[:, 0, :1, :2], ramp(4).reshape(1, 16, 2)], axis=1)


def ramp_naf(image, features, size):
    assert size == (8, 8)
    return ramp(8).transpose(0, 3, 1, 2)


@pytest.fixture
def reference(tmp_path):
    ref = json.loads((Path(__file__).parent / "fixtures/multiview_projection.json").read_text())
    frames = []
    for i, pose in enumerate(ref["poses"]):
        name = f"{i}.png"
        Image.new("RGB", (32, 32), (i * 255, 0, 0)).save(tmp_path / name)
        frames.append(dict(file_path=name, transform_matrix=pose, camera_angle_x=ref["fov"][i]))
    (tmp_path / "transforms.json").write_text(json.dumps(
        dict(frames=frames, mesh_scale=ref["mesh_scale"])))
    with pytest.warns(UserWarning, match="Frame 0"):
        return ref, load_views(tmp_path, remove_background=False)


def test_tencent_projection_and_both_feature_branches(reference):
    ref, views = reference
    extractor = DinoV3ProjFeatureExtractor(
        RampDino(), image_size=32, grid_resolution=3, use_naf_upsample=True,
        upsample_target_size=8, naf_model=ramp_naf,
    )
    points = extractor.proj_grid._grid_points[None] / (2 * views.mesh_scale)
    indices = ref["indices"]
    for i, view in enumerate(views.views):
        np.testing.assert_allclose(view.transform, ref["matrices"][i], atol=1e-5, rtol=0)
        xy, _, _ = project_points_to_image(
            points, mx.array(view.transform[None]), mx.array([view.fov]), 1024)
        np.testing.assert_allclose(np.asarray(xy)[0, indices], ref["pixels"][i],
                                   atol=0.005, rtol=0)

        _, features = extract_multiview(extractor, ViewSet([view], views.mesh_scale), 32)
        # Each pair gives the sampled (column, row) at one map resolution.
        for branch in (slice(0, 2), slice(2, 4)):
            np.testing.assert_allclose(np.asarray(features)[0, indices, branch],
                                       np.array(ref["samples"][i])[:, branch],
                                       atol=1e-5, rtol=0)


def test_prepared_single_view_and_fusion_invariants(reference, tmp_path):
    _, views = reference
    first, second = views.views
    params = dict(camera_angle_x=first.fov, distance=first.distance, mesh_scale=views.mesh_scale)

    def condition(source):
        return extract_proj_features(source, RampDino(), 3, 32, params, no_rembg=True,
                                     use_naf_upsample=True, upsample_target_size=8,
                                     naf_model=ramp_naf)[0]

    def fuse(*items):
        return condition(ViewSet(list(items), views.mesh_scale))

    single = condition(tmp_path / "0.png")
    one = fuse(first)
    twice = fuse(first, first)
    normal = fuse(first, first, second)
    reordered = fuse(first, second, first)
    for key in ("global", "proj"):
        for a, b in [(single, one), (one, twice), (normal, reordered)]:
            np.testing.assert_allclose(np.asarray(a[key]), np.asarray(b[key]), atol=1e-5, rtol=0)


def test_resize_before_alpha_premultiplication(reference):
    _, views = reference
    view = views.views[0]
    image = Image.new("RGBA", (2, 2))
    image.putdata([(255, 0, 0, 0), (0, 255, 0, 37), (0, 0, 255, 155), (54, 29, 7, 255)])
    view.image = image
    rgba = np.asarray(image.resize((5, 5), Image.Resampling.LANCZOS), np.float32) / 255

    def capture(rgb, *args):
        np.testing.assert_allclose(np.asarray(rgb)[0], rgba[..., :3] * rgba[..., 3:], atol=1e-7)
        return rgb, rgb

    extract_multiview(capture, ViewSet([view], 1.0), 5)
