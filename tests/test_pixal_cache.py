"""Run both command paths with local Hub trees and no model inference."""

from pathlib import Path
import sys

from huggingface_hub import constants
import numpy as np
import pytest

import generate_pixal3d
import resume_pixal3d

PIN = "0b31f9160aa400719af409098bff7936a932f726"
PIXAL = "TencentARC--Pixal3D"
DINO = "facebook--dinov3-vitl16-pretrain-lvd1689m"
FLOW = "ss_flow_img_dit_1_3B_64_bf16.safetensors"
SS = "ss_dec_conv3d_16l8_fp16.safetensors"
SHAPE = "shape_dec_next_dc_f16c32_fp16.safetensors"
TEXTURE = "slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors"
TEX_DEC = "tex_dec_next_dc_f16c32_fp16.safetensors"


def snapshot(root, repo, revision, files, *, main=False):
    model = root / ("models--" + repo)
    directory = model / "snapshots" / revision
    if repo != DINO:
        directory /= "ckpts"
    directory.mkdir(parents=True)
    for name in files:
        (directory / name).touch()
    if main:
        (model / "refs").mkdir()
        (model / "refs/main").write_text(revision)
    return directory


class Loaded(Exception):
    pass


@pytest.mark.parametrize("resume", [False, True])
def test_cli_selects_one_complete_revision_per_requested_stage(
    monkeypatch, tmp_path, resume
):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "empty"))
    snapshot(tmp_path, PIXAL, PIN, [SHAPE if resume else FLOW])
    snapshot(tmp_path, DINO, "a" * 40, ["config.json"])
    encoder = snapshot(tmp_path, DINO, "b" * 40, ["model.safetensors"], main=True)
    required = [SHAPE, TEXTURE, TEX_DEC] if resume else [FLOW, SS]
    weights = snapshot(tmp_path, PIXAL, "c" * 40, required, main=True)
    seen = []

    def stop(model, filename, **kw):
        seen.append(Path(filename))
        raise Loaded

    monkeypatch.setattr("trellmlx.weight_loader.load_weights", stop)
    if resume:
        monkeypatch.setattr(
            sys,
            "argv",
            ["resume_pixal3d.py", "--image", "unused", "--ckpt", str(tmp_path)],
        )
        monkeypatch.setattr(
            "trellmlx.checkpoint.load_checkpoint",
            lambda *a: {
                "hr_slat": np.zeros((1, 32)),
                "quant_coords": np.zeros((1, 4)),
                "hr_resolution": 512,
            },
        )
        monkeypatch.setattr(
            "trellmlx.models.shape_slat_decoder.SLatDecoder", lambda **kw: object()
        )
        with pytest.raises(Loaded):
            resume_pixal3d.main()
        assert seen == [weights / SHAPE]
    else:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "generate_pixal3d.py",
                "--image",
                "unused",
                "--ss-only",
                "--no-moge",
                "--no-rembg",
            ],
        )
        monkeypatch.setattr("trellmlx.models.dinov3.DINOv3ViT", object)
        monkeypatch.setattr(
            "trellmlx.models.dinov3.load_dinov3_weights",
            lambda model, path: seen.append(Path(path)) or 0,
        )
        monkeypatch.setattr("trellmlx.models.naf.NAF", object)
        monkeypatch.setattr(
            "trellmlx.models.naf_loader.load_naf_weights", lambda *a, **kw: None
        )
        monkeypatch.setattr(
            "trellmlx.models.pixal3d_flow.Pixal3DSparseStructureFlowModel",
            lambda **kw: object(),
        )
        monkeypatch.setattr(
            generate_pixal3d, "extract_proj_features", lambda *a, **kw: ({}, {})
        )
        with pytest.raises(Loaded):
            generate_pixal3d.main()
        assert seen == [encoder, weights / FLOW]


def test_full_requires_both_decoders_and_prefers_usable_pin(monkeypatch, tmp_path):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    core = [
        FLOW,
        SHAPE,
        TEXTURE,
        "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
        "slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    ]
    pin = snapshot(tmp_path, PIXAL, PIN, core)
    main = snapshot(tmp_path, PIXAL, "1" * 40, core + [SS, TEX_DEC], main=True)
    from trellmlx.pixal_cache import resolve_pixal3d_checkpoints as resolve

    weights = resolve()
    assert {Path(v).parent for k, v in weights.items() if k != "dinov3"} == {main}
    sparse = snapshot(tmp_path, "microsoft--TRELLIS-image-large", "2" * 40, [SS])
    texture = snapshot(tmp_path, "microsoft--TRELLIS.2-4B", "3" * 40, [TEX_DEC])
    weights = resolve()
    assert Path(weights["ss_flow"]) == pin / FLOW
    assert Path(weights["ss_dec"]) == sparse / SS
    assert Path(weights["tex_dec"]) == texture / TEX_DEC
    (pin / TEX_DEC).touch()
    assert Path(resolve("resume")["tex_dec"]) == pin / TEX_DEC


def test_unreferenced_revisions_need_a_unique_usable_match(monkeypatch, tmp_path):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    from trellmlx.pixal_cache import resolve_pixal3d_checkpoints as resolve

    snapshot(tmp_path, PIXAL, "1" * 40, [SS], main=True)
    usable = snapshot(tmp_path, PIXAL, "2" * 40, [SS, FLOW])
    assert Path(resolve("ss_only")["ss_flow"]) == usable / FLOW
    snapshot(tmp_path, PIXAL, "3" * 40, [SS, FLOW])
    with pytest.raises(ValueError, match="Multiple"):
        resolve("ss_only")
