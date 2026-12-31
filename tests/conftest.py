"""Pytest configuration — Metal resource cleanup between test modules."""

import gc

import pytest

from trellmlx.cleanup import _clear_mlx_cache


def pytest_runtest_teardown(item, nextitem):
    """Clear MLX memory pool after each test to reduce Metal event accumulation."""
    gc.collect()
    _clear_mlx_cache()


@pytest.fixture
def pixal_weight_files(tmp_path, monkeypatch):
    """Provide local filenames for entrypoint tests that stub the actual weight loads."""
    from huggingface_hub import constants
    from trellmlx.pixal_cache import DINOV3_REPO, PIXAL3D_REPO, _PIXAL3D_FILES

    hub = tmp_path / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    ckpts = hub / PIXAL3D_REPO / "snapshots" / ("a" * 40) / "ckpts"
    ckpts.mkdir(parents=True)
    for filename in _PIXAL3D_FILES.values():
        (ckpts / filename).touch()
    dino = hub / DINOV3_REPO / "snapshots" / ("b" * 40)
    dino.mkdir(parents=True)
    (dino / "model.safetensors").touch()
