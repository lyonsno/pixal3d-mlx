"""Posed-view input, projection, fusion and CLI routing without model downloads."""

import json
import sys
import warnings

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

import generate_pixal3d as cli
from trellmlx.modules.proj_grid import ProjGrid
from trellmlx.multiview import extract_multiview, load_views


FRONT = np.array([[1, 0, 0, 0], [0, 0, -1, -3],
                  [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)
SIDE = np.array([[0, 0, 1, 3], [1, 0, 0, 0],
                 [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)


@pytest.fixture
def posed(tmp_path):
    for name, color in [('a', (255, 0, 0, 128)), ('b', (0, 255, 0, 64))]:
        Image.new('RGBA', (8, 8), color).save(tmp_path / f'{name}.png')
    data = dict(mesh_scale=1.5, camera_angle_x=0.6, frames=[
        dict(file_path="a.png", transform_matrix=FRONT.tolist()),
        dict(file_path="b.png", camera_angle_x=0.7, transform_matrix=SIDE.tolist()),
    ])
    (tmp_path / 'transforms.json').write_text(json.dumps(data))
    return tmp_path


def test_relative_cameras_and_per_frame_fov(posed):
    # Rotating the entire rig must preserve camera poses in the main view's frame.
    path = posed / 'transforms.json'
    data = json.loads(path.read_text())
    rotation = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    for frame in data['frames']:
        frame['transform_matrix'] = (rotation @ frame['transform_matrix']).tolist()
    path.write_text(json.dumps(data))
    with pytest.warns(UserWarning, match="Frame 0"):
        views = load_views(posed)
    assert views.mesh_scale == 1.5
    assert [v.fov for v in views.views] == [0.6, 0.7]
    assert [v.distance for v in views.views] == [3.0, 3.0]
    np.testing.assert_allclose(views.views[0].transform, FRONT, atol=1e-6)
    np.testing.assert_allclose(views.views[1].transform, SIDE, atol=1e-6)
    with pytest.warns(UserWarning, match="Frame 0"):
        assert len(load_views(posed, 1).views) == 1


def test_projected_features_match_front_and_rotate_side():
    grid = ProjGrid(grid_resolution=3, image_resolution=8)
    # A horizontal feature ramp increases along model X for front and -Z for side.
    image = mx.broadcast_to(mx.arange(8, dtype=mx.float32)[None, None, :, None], (1, 8, 8, 1))
    args = (image, mx.array([0.8]), mx.array([3.0]), mx.array([1.0]))
    front = np.array(grid(*args)).reshape(3, 3, 3)
    explicit = np.array(grid(*args, mx.array(FRONT[None]))).reshape(3, 3, 3)
    side = np.array(grid(*args, mx.array(SIDE[None]))).reshape(3, 3, 3)
    np.testing.assert_allclose(front, explicit, atol=1e-6)
    np.testing.assert_allclose(front[:, 1, 1], side[1, 1, ::-1], atol=1e-5)
    assert front[2, 1, 1] > front[0, 1, 1]
    assert side[1, 1, 0] > side[1, 1, 2]


def test_fusion_averages_both_outputs_after_projection(posed):
    views = load_views(posed)
    seen = []

    def extractor(rgb, fov, distance, scale, transform):
        seen.append(np.array(transform[0]))
        assert rgb.shape == (1, 4, 4, 3)
        assert float(scale.item()) == 1.5
        return rgb[:, 0, :1], rgb[:, :, 0] * fov

    glob, proj = extract_multiview(extractor, views, 4)
    np.testing.assert_allclose(seen, [FRONT, SIDE], atol=1e-6)
    np.testing.assert_allclose(np.array(glob)[0, 0], np.array([64, 32, 0]) / 255)
    np.testing.assert_allclose(np.array(proj)[0, 0], np.array([64*.6, 32*.7, 0]) / 255, rtol=1e-6)


@pytest.mark.parametrize('count', [0, -1, 3])
def test_invalid_count(posed, count):
    with pytest.raises(ValueError, match='num-views'):
        load_views(posed, count)


@pytest.mark.parametrize('change', [
    {'camera_angle_x': 0}, {'camera_angle_x': 45}, {'camera_angle_x': float('nan')},
    {'transform_matrix': [[1]]}, {'transform_matrix': np.zeros((4, 4)).tolist()},
    {'transform_matrix': np.eye(4).tolist()}, {'file_path': '../unknown.png'},
])
def test_invalid_frame(posed, change):
    path = posed / 'transforms.json'
    data = json.loads(path.read_text())
    data['frames'][0].update(change)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Frame 0'):
        load_views(posed)


@pytest.mark.parametrize('args', [
    ['--image', 'x', '--views-dir', 'y'], ['--image', 'x', '--num-views', '1'],
    ['--views-dir', 'x', '--resume', 'y'], ['--views-dir', 'x', '--fov', '0.6'],
])
def test_reject_mixed_modes(monkeypatch, args):
    monkeypatch.setattr(sys, 'argv', ['generate_pixal3d.py', *args])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_opaque_views_matted_once_without_cropping(posed, monkeypatch):
    from types import SimpleNamespace

    calls = []

    def remove(image):
        calls.append(image.size)
        image.putalpha(75)
        return image

    monkeypatch.setitem(sys.modules, 'rembg', SimpleNamespace(remove=remove))
    Image.new('RGB', (16, 16), 'red').save(posed / 'a.png')
    views = load_views(posed)
    assert calls == [(16, 16)]
    assert views.views[0].image.size == (16, 16)
    assert views.views[0].image.getpixel((0, 0))[-1] == 75
    views = load_views(posed, remove_background=False)
    assert views.views[0].image.getpixel((0, 0))[-1] == 255
    assert calls == [(16, 16)]


def test_viewset_conditioning_and_negatives(monkeypatch, posed):
    import trellmlx.models.dinov3_proj as model

    class TinyExtractor:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, image, fov, distance, scale, transform):
            return image[:, 0, :1], image.reshape(1, -1, 3)

    monkeypatch.setattr(model, 'DinoV3ProjFeatureExtractor', TinyExtractor)
    cond, negative = cli.extract_proj_features(load_views(posed), None, 2, 4, None)
    for key in ['global', 'proj']:
        assert cond[key].shape == negative[key].shape
        assert not np.asarray(negative[key]).any()
        np.testing.assert_allclose(np.asarray(cond[key])[0, 0], np.array([64, 32, 0]) / 255)


@pytest.mark.parametrize("marker", ["multiview.json", "multiview.npz"])
def test_cannot_resume_multiview_as_single_image(tmp_path, monkeypatch, marker):
    import resume_pixal3d

    (tmp_path / marker).write_text('{}')
    monkeypatch.setattr(sys, 'argv', ['resume_pixal3d.py', '--image', 'x', '--ckpt', str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        resume_pixal3d.main()
    assert exc.value.code == 2

def _set_camera(posed, index, camera):
    path = posed / "transforms.json"
    data = json.loads(path.read_text())
    data["frames"][index]["transform_matrix"] = camera.tolist()
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("distance", [0.3, 3, 30])
def test_main_view_aim_and_orientation(posed, distance):
    camera = FRONT.copy()
    camera[1, 3] = -distance
    for offset in (0, 0.0009):
        camera[2, 3] = distance * offset
        _set_camera(posed, 0, camera)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            load_views(posed)

    for offset in (distance * 0.0011, 0.2):
        camera[2, 3] = offset
        _set_camera(posed, 0, camera)
        with pytest.raises(ValueError, match="Frame 0.*origin"):
            load_views(posed)

    c, s = np.cos(np.deg2rad(20)), np.sin(np.deg2rad(20))
    tilt = np.array([[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, 1]])
    _set_camera(posed, 0, tilt @ FRONT)
    with pytest.warns(UserWarning, match="Frame 0.*front"):
        load_views(posed)


@pytest.mark.parametrize("bad", [
    np.diag([-1, 1, 1, 1]), np.diag([2, 1, 1, 1]),
    np.eye(4) + np.eye(4, k=1) * 0.1, np.diag([1, -1, -1, 1]),
])
def test_invalid_axes_in_any_frame(posed, bad):
    for i in (1, 0):
        _set_camera(posed, i, FRONT @ bad)
        with pytest.raises(ValueError, match=f"Frame {i}"):
            load_views(posed)


def test_secondary_detail_view_can_miss_origin(posed):
    camera = SIDE.copy()
    camera[2, 3] = 2
    _set_camera(posed, 1, camera)
    assert len(load_views(posed).views) == 2


def test_non_square_rejected_before_matting(posed, monkeypatch):
    Image.new("RGB", (16, 8)).save(posed / "b.png")
    monkeypatch.setattr("trellmlx.multiview._load_image", lambda *a: pytest.fail("too early"))
    with pytest.raises(ValueError, match="Frame 1.*square"):
        load_views(posed)

@pytest.mark.parametrize("source, marker", [
    ("--image", "multiview.json"), ("--image", "multiview.npz"),
    ("--views-dir", "camera.json"), ("--views-dir", "camera.npz"),
])
@pytest.mark.parametrize("mixed", [False, True])
def test_checkpoint_mode_conflict_preserves_files(tmp_path, monkeypatch, capsys,
                                                   source, marker, mixed):
    (tmp_path / marker).write_bytes(b"original")
    (tmp_path / "shape_latent.npz").write_bytes(b"original stage")
    if mixed:
        for name in ["multiview.json", "camera.json"]:
            (tmp_path / name).write_text("{}")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(sys, "argv", ["generate_pixal3d.py", source, "unused",
                                      "--save-checkpoints", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "fresh --save-checkpoints" in capsys.readouterr().err
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
