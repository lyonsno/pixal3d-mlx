"""Exercise real preflight logic with a temporary offline Hub cache."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import generate_pixal3d
from trellmlx.pixal3d_paths import DINO_REPO, resolve_weights


@pytest.mark.parametrize("override", [False, True])
def test_hub_environment(pixal_cache, override):
    # huggingface_hub reads environment variables at import time.
    env = os.environ.copy()
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        env.pop(key, None)
    env["HF_HOME"] = str(pixal_cache.parent)
    if override:
        env["HF_HOME"] += "-unused"
        env["HF_HUB_CACHE"] = str(pixal_cache)
    result = subprocess.check_output([
        sys.executable, "-c",
        "from trellmlx.pixal3d_paths import resolve_weights; "
        "print(*resolve_weights(multi=True, ss_only=True).values(), sep='\\n')"
    ], env=env, text=True)
    assert len(result.splitlines()) == 3
    assert all(Path(path).is_relative_to(pixal_cache) for path in result.splitlines())


def test_missing_texture_fails_before_loading_or_writing(pixal_cache, monkeypatch, capsys):
    missing = Path(resolve_weights(multi=True)["tex_flow"])
    missing.unlink()
    output = pixal_cache / "checkpoints"
    monkeypatch.setattr(sys, "argv", ["generate_pixal3d.py", "--views-dir", "unused",
                                      "--save-checkpoints", str(output)])
    monkeypatch.setattr(generate_pixal3d, "load_views", lambda *a, **kw: pytest.fail("too early"))
    with pytest.raises(SystemExit) as exc:
        generate_pixal3d.main()
    assert exc.value.code == 2
    assert missing.name in capsys.readouterr().err
    assert not output.exists()


def test_structure_and_resume_require_only_used_stages(pixal_cache):
    full = resolve_weights()
    for key in ("lr_flow", "hr_flow"):
        Path(full[key]).unlink()
    assert set(resolve_weights(resume=True)) == {
        "dino", "naf", "shape_decoder", "tex_flow", "tex_decoder"}
    for key in ("naf", "shape_decoder", "tex_flow", "tex_decoder"):
        Path(full[key]).unlink()
    assert set(resolve_weights(ss_only=True)) == {"ss_flow", "ss_decoder", "dino"}


def test_shared_decoder_fallbacks(pixal_cache):
    original = resolve_weights(multi=True)
    for key, snapshot in [
        ("ss_decoder", "TRELLIS-image-large/snapshots/25e0d31ffbebe4b5a97464dd851910efc3002d96"),
        ("tex_decoder", "TRELLIS.2-4B/snapshots/af44b45f2e35a493886929c6d786e563ec68364d"),
    ]:
        path = Path(original[key])
        alternate = pixal_cache / ("models--microsoft--" + snapshot) / "ckpts" / path.name
        alternate.parent.mkdir(parents=True)
        path.rename(alternate)
        assert resolve_weights(multi=True)[key] == str(alternate)


def test_dino_skips_incomplete_snapshots(pixal_cache):
    repo = pixal_cache / DINO_REPO
    candidate = repo / "snapshots" / "preferred"
    candidate.mkdir()
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("preferred\n")
    index = candidate / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}))
    (candidate / "a.safetensors").touch()
    assert Path(resolve_weights()["dino"]).parent.name == "local"
    (candidate / "b.safetensors").touch()
    assert Path(resolve_weights()["dino"]) == candidate
