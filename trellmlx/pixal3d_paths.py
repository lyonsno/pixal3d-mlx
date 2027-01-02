"""Resolve the local files for one Pixal3D command before starting inference."""

import json
from pathlib import Path

from huggingface_hub import constants

from .multiview import MV_REVISION

SINGLE_REVISION = "0b31f9160aa400719af409098bff7936a932f726"
NAF_PATH = Path(__file__).resolve().parents[1] / "weights" / "naf_release.safetensors"
DINO_REPO = "models--facebook--dinov3-vitl16-pretrain-lvd1689m"


def _dino_weights(repo):
    """Prefer the cached main revision, then complete snapshots in stable order."""
    root = repo / "snapshots"
    ref = repo / "refs" / "main"
    main = ref.read_text().strip() if ref.is_file() else None
    for folder in sorted(root.glob("*"), key=lambda p: (p.name != main, p.name)):
        if (folder / "model.safetensors").is_file():
            return folder / "model.safetensors"
        index = folder / "model.safetensors.index.json"
        if index.is_file():
            try:
                shards = set(json.loads(index.read_text())["weight_map"].values())
            except (KeyError, ValueError, TypeError, AttributeError):
                continue
            if shards and all((folder / name).is_file() for name in shards):
                return folder
    raise FileNotFoundError(f"No complete DINOv3 model.safetensors or shard set in {root}")


def resolve_weights(*, multi=False, ss_only=False, resume=False):
    """Return paths for exactly the stages the command will execute."""
    hub = Path(constants.HF_HUB_CACHE).expanduser()
    revision = MV_REVISION if multi else SINGLE_REVISION
    ckpts = hub / "models--TencentARC--Pixal3D" / "snapshots" / revision / "ckpts"

    def flow(stem):
        return ckpts / (stem + ("_mv" if multi else "") + ".safetensors")

    def decoder(filename, fallback):
        primary = ckpts / filename
        alternate = hub / fallback / "ckpts" / filename
        return alternate if not primary.is_file() and alternate.is_file() else primary

    paths = {"dino": _dino_weights(hub / DINO_REPO)}
    if not resume:
        paths["ss_flow"] = flow("ss_flow_img_dit_1_3B_64_bf16")
        paths["ss_decoder"] = decoder(
            "ss_dec_conv3d_16l8_fp16.safetensors",
            "models--microsoft--TRELLIS-image-large/snapshots/25e0d31ffbebe4b5a97464dd851910efc3002d96",
        )
        if not ss_only:
            paths["lr_flow"] = flow("slat_flow_img2shape_dit_1_3B_512_bf16")
            paths["hr_flow"] = flow("slat_flow_img2shape_dit_1_3B_1024_bf16")
    if not ss_only:
        paths["naf"] = NAF_PATH
        paths["shape_decoder"] = ckpts / "shape_dec_next_dc_f16c32_fp16.safetensors"
        paths["tex_flow"] = flow("slat_flow_imgshape2tex_dit_1_3B_1024_bf16")
        paths["tex_decoder"] = decoder(
            "tex_dec_next_dc_f16c32_fp16.safetensors",
            "models--microsoft--TRELLIS.2-4B/snapshots/af44b45f2e35a493886929c6d786e563ec68364d",
        )

    missing = [str(path) for key, path in paths.items() if key != "dino" and not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required weights:\n  " + "\n  ".join(missing))
    return {key: str(path) for key, path in paths.items()}
