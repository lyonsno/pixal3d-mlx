"""Find one locally usable Hub revision for the requested Pixal3D stages."""

from pathlib import Path
import re

from huggingface_hub import constants


PIXAL3D_REPO = "models--TencentARC--Pixal3D"
DINOV3_REPO = "models--facebook--dinov3-vitl16-pretrain-lvd1689m"
TRELLIS_LARGE_REPO = "models--microsoft--TRELLIS-image-large"
TRELLIS_4B_REPO = "models--microsoft--TRELLIS.2-4B"

PIXAL3D_PINNED = "0b31f9160aa400719af409098bff7936a932f726"
TRELLIS_LARGE_PINNED = "25e0d31ffbebe4b5a97464dd851910efc3002d96"
TRELLIS_4B_PINNED = "af44b45f2e35a493886929c6d786e563ec68364d"

_PIXAL3D_FILES = {
    "ss_flow": "ss_flow_img_dit_1_3B_64_bf16.safetensors",
    "ss_dec": "ss_dec_conv3d_16l8_fp16.safetensors",
    "lr_shape_flow": "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
    "shape_dec": "shape_dec_next_dc_f16c32_fp16.safetensors",
    "hr_shape_flow": "slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    "tex_flow": "slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
    "tex_dec": "tex_dec_next_dc_f16c32_fp16.safetensors",
}

_FALLBACK_REPOS = {
    "ss_dec": (TRELLIS_LARGE_REPO, TRELLIS_LARGE_PINNED),
    "tex_dec": (TRELLIS_4B_REPO, TRELLIS_4B_PINNED),
}

_REVISION = re.compile(r"[a-f0-9]{40}")

_MODE_ROLES = {
    "generate": tuple(_PIXAL3D_FILES),
    "ss_only": ("ss_flow", "ss_dec"),
    "resume": ("shape_dec", "tex_flow", "tex_dec"),
}


def _canonical_snapshot(repo, revision):
    """Follow revision/ckpts directory aliases, leaving Hub links to individual blobs alone."""
    if not _REVISION.fullmatch(revision):
        return None
    snapshots = Path(constants.HF_HUB_CACHE).expanduser() / repo / "snapshots"
    candidate = snapshots / revision
    if repo != DINOV3_REPO:
        candidate /= "ckpts"
    try:
        directory = candidate.resolve(strict=True)
        if repo != DINOV3_REPO:
            if directory.name != "ckpts":
                return None
            directory = directory.parent
        if directory.parent != snapshots.resolve() or not _REVISION.fullmatch(directory.name):
            return None
        return snapshots / directory.name
    except (OSError, RuntimeError):
        return None


def _snapshot(repo, usable, *, pin=None, optional=False):
    """Prefer the original revision, then cached main, then a unique usable download."""
    model = Path(constants.HF_HUB_CACHE).expanduser() / repo
    snapshots = model / "snapshots"

    def candidate(name):
        path = _canonical_snapshot(repo, name)
        return path if path and usable(path) else None

    if pin and (preferred := candidate(pin)):
        return preferred
    ref = model / "refs/main"
    try:
        revision = ref.read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        pass
    else:
        if main := candidate(revision):
            return main

    matches = {path for p in snapshots.glob("*") if (path := candidate(p.name))}
    if len(matches) == 1:
        return matches.pop()
    if optional:
        return None
    if matches:
        raise ValueError(
            f"Multiple usable snapshots in {snapshots}. Set the cached refs/main revision."
        )
    raise FileNotFoundError(f"No usable local revision in {snapshots}")


def resolve_dinov3_weights() -> str:
    """The ViT-L/16 release stores its backbone in model.safetensors."""
    file = "model.safetensors"
    return str(_snapshot(DINOV3_REPO, lambda path: (path / file).is_file()) / file)


def resolve_pixal3d_checkpoints(mode: str = "generate") -> dict[str, str]:
    """A Pixal3D revision can use either or both of the legacy TRELLIS decoders."""
    if mode not in _MODE_ROLES:
        raise ValueError(f"Unknown Pixal3D checkpoint mode: {mode!r}")
    roles = _MODE_ROLES[mode]
    fallbacks = {}
    unavailable = {}

    def checkpoint(snapshot, role):
        name = Path("ckpts") / _PIXAL3D_FILES[role]
        local = snapshot / name
        if local.is_file():
            return local
        if role not in _FALLBACK_REPOS:
            return None
        if role not in fallbacks:
            repo, pin = _FALLBACK_REPOS[role]
            try:
                other = _snapshot(repo, lambda p: (p / name).is_file(), pin=pin, optional=True)
            except OSError as exc:
                unavailable[role] = f"{repo} ({exc})"
                other = None
            fallbacks[role] = other / name if other else None
        return fallbacks[role]

    def usable(path):
        return all(checkpoint(path, role) is not None for role in roles)

    try:
        selected = _snapshot(PIXAL3D_REPO, usable, pin=PIXAL3D_PINNED)
    except FileNotFoundError as error:
        if unavailable:
            details = ", ".join(f"{role} from {reason}" for role, reason in unavailable.items())
            raise FileNotFoundError(f"{error}. Could not inspect fallback {details}") from error
        raise
    paths = {"dinov3": resolve_dinov3_weights()}
    for role in roles:
        weight = checkpoint(selected, role)
        if weight is None:
            raise FileNotFoundError(f"Missing {role} in {selected}")
        paths[role] = str(weight)
    return paths


def weight_metadata(paths: dict[str, str]) -> dict[str, str]:
    """Keep the selected revisions with a shape. Never persist machine-local paths."""
    decoder = Path(paths["tex_dec"])
    return {
        "pixal_revision": Path(paths["shape_dec"]).parents[1].name,
        "dinov3_revision": Path(paths["dinov3"]).parent.name,
        "trellis_texture_revision": (
            decoder.parents[1].name if decoder.parents[3].name == TRELLIS_4B_REPO else ""
        ),
    }


def resume_weights(checkpoint: dict) -> dict[str, str]:
    """Replay the same weight sources even if refs/main or the cache root moved."""
    keys = ("pixal_revision", "dinov3_revision", "trellis_texture_revision")
    if not any(k in checkpoint for k in keys):
        print(
            "  WARNING: checkpoint has no weight revisions. Using the current local cache.",
            flush=True,
        )
        return resolve_pixal3d_checkpoints("resume")

    def revision(key):
        value = checkpoint.get(key)
        if key == "trellis_texture_revision" and isinstance(value, str) and value == "":
            return value
        if not isinstance(value, str) or not _REVISION.fullmatch(value):
            raise ValueError(f"Missing or invalid checkpoint {key}")
        return value

    pixal, dino, fallback = map(revision, keys)

    def recorded(repo, revision):
        target = _canonical_snapshot(repo, revision)
        if not target or target.name != revision:
            raise FileNotFoundError(f"Missing or redirected recorded snapshot {repo}@{revision}")
        return target

    weights = recorded(PIXAL3D_REPO, pixal) / "ckpts"
    paths = {role: weights / _PIXAL3D_FILES[role] for role in _MODE_ROLES["resume"]}
    paths["dinov3"] = recorded(DINOV3_REPO, dino) / "model.safetensors"
    if fallback:
        paths["tex_dec"] = (
            recorded(TRELLIS_4B_REPO, fallback) / "ckpts" / _PIXAL3D_FILES["tex_dec"]
        )
    for role, file in paths.items():
        if not file.is_file():
            raise FileNotFoundError(
                f"Recorded {role} weight is missing from the local cache: {file}"
            )
    return {role: str(file) for role, file in paths.items()}
