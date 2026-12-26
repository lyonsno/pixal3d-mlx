"""Pytest configuration — Metal resource cleanup between test modules."""

import gc

import pytest

from trellmlx.cleanup import _clear_mlx_cache


def pytest_runtest_teardown(item, nextitem):
    """Clear MLX memory pool after each test to reduce Metal event accumulation."""
    gc.collect()
    _clear_mlx_cache()


@pytest.fixture
def pixal_cache(monkeypatch, tmp_path):
    """Temporary files for CLI tests with stub model loaders."""
    from trellmlx import pixal3d_paths as paths

    hub = tmp_path / "hub"
    monkeypatch.setattr(paths.constants, "HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(paths, "NAF_PATH", tmp_path / "naf.safetensors")
    paths.NAF_PATH.touch()
    dino = hub / paths.DINO_REPO / "snapshots" / "local"
    dino.mkdir(parents=True)
    (dino / "model.safetensors").touch()
    for revision, suffix in [("0b31f9160aa400719af409098bff7936a932f726", ""),
                             ("b0cb2e1b794cab9aa0ac38a95d794a4d9337437f", "_mv")]:
        folder = hub / "models--TencentARC--Pixal3D" / "snapshots" / revision / "ckpts"
        folder.mkdir(parents=True)
        for stem in ("ss_flow_img_dit_1_3B_64_bf16", "slat_flow_img2shape_dit_1_3B_512_bf16",
                     "slat_flow_img2shape_dit_1_3B_1024_bf16", "slat_flow_imgshape2tex_dit_1_3B_1024_bf16"):
            (folder / f"{stem}{suffix}.safetensors").touch()
        for stem in ("ss_dec_conv3d_16l8_fp16", "shape_dec_next_dc_f16c32_fp16",
                     "tex_dec_next_dc_f16c32_fp16"):
            (folder / f"{stem}.safetensors").touch()
    return hub
