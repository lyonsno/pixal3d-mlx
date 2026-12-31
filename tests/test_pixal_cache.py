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
def test_cli_selects_one_complete_revision_per_requested_stage(monkeypatch, tmp_path, resume):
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
        monkeypatch.setattr("trellmlx.models.naf_loader.load_naf_weights", lambda *a, **kw: None)
        monkeypatch.setattr(
            "trellmlx.models.pixal3d_flow.Pixal3DSparseStructureFlowModel",
            lambda **kw: object(),
        )
        monkeypatch.setattr(generate_pixal3d, "extract_proj_features", lambda *a, **kw: ({}, {}))
        with pytest.raises(Loaded):
            generate_pixal3d.main()
        assert seen == [encoder / "model.safetensors", weights / FLOW]


def test_full_requires_both_decoders_and_prefers_usable_pin(monkeypatch, tmp_path):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    core = [
        FLOW,
        SHAPE,
        TEXTURE,
        "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
        "slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    ]
    snapshot(tmp_path, DINO, "c" * 40, ["model.safetensors"])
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

    snapshot(tmp_path, DINO, "c" * 40, ["model.safetensors"])
    snapshot(tmp_path, PIXAL, "1" * 40, [SS], main=True)
    usable = snapshot(tmp_path, PIXAL, "2" * 40, [SS, FLOW])
    assert Path(resolve("ss_only")["ss_flow"]) == usable / FLOW
    snapshot(tmp_path, PIXAL, "3" * 40, [SS, FLOW])
    with pytest.raises(ValueError, match="Multiple"):
        resolve("ss_only")


def test_discovered_encoder_opens_only_the_literal_file(tmp_path, monkeypatch):
    import safetensors
    from trellmlx.models.dinov3 import load_dinov3_weights
    from trellmlx.pixal_cache import resolve_dinov3_weights

    cache = tmp_path / "cache[X]"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    actual = snapshot(cache, DINO, "a" * 40, ["model.safetensors", "zzz.safetensors"])
    snapshot(tmp_path / "cacheX", DINO, "a" * 40, ["model.safetensors"])
    opened = []

    def stop(filename, **kwargs):
        opened.append(Path(filename))
        raise Loaded

    monkeypatch.setattr(safetensors, "safe_open", stop)
    with pytest.raises(Loaded):
        load_dinov3_weights(object(), resolve_dinov3_weights())
    assert opened == [actual / "model.safetensors"]
    assert Path(resolve_dinov3_weights()) == actual / "model.safetensors"


def test_backups_are_not_revisions_and_hub_symlinks_work(tmp_path, monkeypatch):
    from trellmlx.pixal_cache import resolve_pixal3d_checkpoints as resolve

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    for model, files in [
        (PIXAL, [FLOW, SS]),
        (DINO, ["model.safetensors"]),
        ("microsoft--TRELLIS-image-large", [SS]),
    ]:
        snapshot(tmp_path, model, "backup", files)
        snapshot(tmp_path, model, "1" * 40, [], main=True)
    # A backup must never be selected, even as the sole complete candidate.
    with pytest.raises(FileNotFoundError, match="Pixal3D"):
        resolve("ss_only")
    valid = snapshot(tmp_path, PIXAL, "2" * 40, [FLOW])
    alternate = snapshot(tmp_path, "microsoft--TRELLIS-image-large", "3" * 40, [SS])
    dino = snapshot(tmp_path, DINO, "4" * 40, ["model.safetensors"])
    # The report's workaround is a valid revision alias.
    (valid.parent.parent / PIN).symlink_to(valid.parent, target_is_directory=True)
    result = resolve("ss_only")
    assert Path(result["ss_flow"]).samefile(valid / FLOW)
    assert Path(result["ss_dec"]) == alternate / SS
    assert Path(result["dinov3"]) == dino / "model.safetensors"


@pytest.mark.parametrize("use_fallback", [False, True])
def test_saved_shape_keeps_the_generating_weights(monkeypatch, tmp_path, use_fallback):
    from trellmlx import pixal_cache, checkpoint

    root = tmp_path / "cache"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(root))
    # A pinned six-file download is enough for resume, but not for generation.
    core = [SS, FLOW, SHAPE, TEXTURE, "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors"]
    snapshot(root, PIXAL, PIN, core + [TEX_DEC])
    full = core + ["slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors"]
    if use_fallback:
        snapshot(root, "microsoft--TRELLIS.2-4B", "b" * 40, [TEX_DEC], main=True)
    else:
        full.append(TEX_DEC)
    primary = snapshot(root, PIXAL, "a" * 40, full, main=True)
    snapshot(root, DINO, "1" * 40, ["model.safetensors"], main=True)
    generated = pixal_cache.resolve_pixal3d_checkpoints()
    assert Path(generated["shape_dec"]) == primary / SHAPE
    ckpt = tmp_path / "run"
    checkpoint.save_checkpoint(
        ckpt,
        "shape_latent",
        hr_slat=np.zeros((1, 32)),
        hr_resolution=512,
        **pixal_cache.weight_metadata(generated),
    )
    data = checkpoint.load_checkpoint(ckpt, "shape_latent")
    expected = {role: generated[role] for role in ("shape_dec", "tex_flow", "tex_dec", "dinov3")}
    assert pixal_cache.resume_weights(data) == expected
    (primary / TEX_DEC).touch()
    moved = tmp_path / "moved"
    root.rename(moved)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(moved))
    assert pixal_cache.resume_weights(data) == {
        k: str(moved / Path(v).relative_to(root)) for k, v in expected.items()
    }
    with pytest.raises(ValueError):
        pixal_cache.resume_weights(dict(data, pixal_revision="../outside"))
    (moved / (primary / SHAPE).relative_to(root)).rename(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="shape_dec"):
        pixal_cache.resume_weights(data)


def test_unversioned_neighbor_is_not_an_encoder(tmp_path, monkeypatch):
    from trellmlx.pixal_cache import resolve_dinov3_weights

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    partial = snapshot(tmp_path, DINO, "3" * 40, [], main=True)
    (partial.parent / "model.safetensors").touch()
    with pytest.raises(FileNotFoundError, match="dinov3"):
        resolve_dinov3_weights()


@pytest.mark.parametrize("alias", ["revision", "ckpts"])
def test_checkpoint_outlives_the_old_snapshot_workaround(tmp_path, monkeypatch, alias):
    from trellmlx import checkpoint, pixal_cache

    root = tmp_path / "cache"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(root))
    revision = "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f"
    required = [SHAPE, TEXTURE, TEX_DEC]
    complete = [
        SS,
        FLOW,
        *required,
        "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
        "slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    ]
    actual = snapshot(root, PIXAL, revision, complete, main=True)
    # Hub files point to blobs. Only the enclosing snapshot identifies their revision.
    blob = actual.parents[2] / "blobs" / "sample"
    blob.parent.mkdir()
    (actual / SHAPE).rename(blob)
    (actual / SHAPE).symlink_to(blob)
    snapshot(root, DINO, "c" * 40, ["model.safetensors"])
    pin = actual.parent.parent / PIN
    if alias == "revision":
        pin.symlink_to(actual.parent, target_is_directory=True)
    else:
        pin.mkdir()
        (pin / "ckpts").symlink_to(actual, target_is_directory=True)
    generated = pixal_cache.resolve_pixal3d_checkpoints()
    checkpoint.save_checkpoint(
        tmp_path,
        "shape_latent",
        hr_slat=np.zeros((1, 32)),
        **pixal_cache.weight_metadata(generated),
    )
    saved = checkpoint.load_checkpoint(tmp_path, "shape_latent")
    assert saved["pixal_revision"] == revision
    moved = tmp_path / "other"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(moved))
    expected = snapshot(moved, PIXAL, revision, complete)
    alternate = snapshot(moved, PIXAL, PIN, required)
    snapshot(moved, DINO, "c" * 40, ["model.safetensors"])
    replay = pixal_cache.resume_weights(saved)
    assert [Path(replay[r]) for r in ("shape_dec", "tex_flow", "tex_dec")] == [
        expected / x for x in required
    ]
    # A retargeted directory cannot stand in for the saved revision on replay.
    target = expected.parent
    target.rename(tmp_path / "saved")
    target.symlink_to(alternate.parent, target_is_directory=True)
    with pytest.raises((FileNotFoundError, ValueError)):
        pixal_cache.resume_weights(saved)


@pytest.mark.parametrize(
    "mode,repo,file",
    [
        ("ss_only", "microsoft--TRELLIS-image-large", SS),
        ("resume", "microsoft--TRELLIS.2-4B", TEX_DEC),
        ("generate", "microsoft--TRELLIS.2-4B", TEX_DEC),
    ],
)
def test_inaccessible_optional_repo_cannot_break_a_local_download(
    tmp_path, monkeypatch, mode, repo, file
):
    from trellmlx.pixal_cache import resolve_pixal3d_checkpoints as resolve

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    files = [
        FLOW,
        SS,
        SHAPE,
        TEXTURE,
        TEX_DEC,
        "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
        "slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    ]
    pin = snapshot(tmp_path, PIXAL, PIN, files)
    snapshot(tmp_path, DINO, "d" * 40, ["model.safetensors"])
    snapshot(tmp_path, repo, "b" * 40, [file], main=True)
    ref = tmp_path / ("models--" + repo) / "refs/main"
    original = Path.read_text

    def denied(path, *a, **k):
        if path == ref:
            raise PermissionError(f"unreadable {ref}")
        return original(path, *a, **k)

    monkeypatch.setattr(Path, "read_text", denied)
    role = "tex_dec" if file == TEX_DEC else "ss_dec"
    assert Path(resolve(mode)[role]) == pin / file
    # The fallback becomes necessary only after the local decoder disappears.
    (pin / file).rename(tmp_path / "parked")
    with pytest.raises(FileNotFoundError, match="TRELLIS"):
        resolve(mode)
    other = snapshot(tmp_path, PIXAL, "e" * 40, files, main=True)
    assert Path(resolve(mode)[role]) == other / file
