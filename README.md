# pixal3d-mlx

MLX-native [Pixal3D](https://github.com/TencentARC/Pixal3D) (SIGGRAPH 2026) inference for Apple Silicon.

Image → textured 3D mesh with PBR materials. No NVIDIA GPU required. Entire pipeline is pure MLX on Metal — including camera estimation via a native MoGe-2 port ([details](docs/moge-camera-estimation.md)).

[Pixal3D](https://github.com/TencentARC/Pixal3D) uses pixel-aligned back-projection conditioning to establish direct pixel-to-3D correspondence, producing dramatically better geometry and texture fidelity than attention-based conditioning alone. This port runs the full pipeline natively on Apple Silicon via [MLX](https://github.com/ml-explore/mlx), including a pure-MLX port of [NAF](https://github.com/valeoai/NAF) (Neural Attention Fields) for feature upsampling.

### Input → Output

<table>
<tr>
<td><img src="assets/outputs/pixal3d_input.jpg" width="180" alt="Input image"></td>
<td><img src="assets/outputs/pixal3d_render_1.png" width="180" alt="Output 1"></td>
<td><img src="assets/outputs/pixal3d_render_2.png" width="180" alt="Output 2"></td>
<td><img src="assets/outputs/pixal3d_render_3.png" width="180" alt="Output 3"></td>
<td><img src="assets/outputs/pixal3d_render_4.png" width="180" alt="Output 4"></td>
</tr>
<tr>
<td align="center"><em>Input</em></td>
<td align="center"><em>Generated</em></td>
<td align="center"><em>Generated</em></td>
<td align="center"><em>Generated</em></td>
<td align="center"><em>Generated</em></td>
</tr>
</table>

*Single image → textured 3D mesh with PBR materials. ~10 min at 512 resolution on M4 Max. Fits in 16 GB unified memory. Higher resolutions need 64 GB.*

## Quick start

```bash
git clone https://github.com/lyonsno/pixal3d-mlx.git
cd pixal3d-mlx
uv venv .venv --python python3.12
source .venv/bin/activate
uv pip install -e .

# Hugging Face auth (needed for gated DINOv3 weights):
hf auth login
# Request access: https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m

# Shared encoder (~1 GB):
hf download facebook/dinov3-vitl16-pretrain-lvd1689m
# For single-image inference, use the snapshot expected by generate_pixal3d.py.
# For multi-view only, skip this download and use the command below instead.
hf download TencentARC/Pixal3D --revision 0b31f9160aa400719af409098bff7936a932f726 \
  --include 'ckpts/*.safetensors'

# Download and convert NAF weights (~3 MB, needs torch for one-time conversion):
mkdir -p weights
curl -L https://github.com/valeoai/NAF/releases/download/model/naf_release.pth -o weights/naf_release.pth
pip install torch safetensors  # only needed for this conversion
python -c "import torch; from safetensors.torch import save_file; save_file(torch.load('weights/naf_release.pth', map_location='cpu', weights_only=True), 'weights/naf_release.safetensors')"

# Generate:
PYTHONPATH=. python generate_pixal3d.py --image your_image.png --output output.glb

open output.glb
```

## What works now

Full Pixal3D pipeline: image → textured GLB with PBR materials (base color, metallic, roughness).

```bash
# Full pipeline (resolution 1024, highest quality):
PYTHONPATH=. python generate_pixal3d.py --image photo.png --output mesh.glb

# Faster run (resolution 512, ~10 min):
PYTHONPATH=. python generate_pixal3d.py --image photo.png --output mesh.glb --resolution 512

# High-res textures and more geometry:
PYTHONPATH=. python generate_pixal3d.py --image photo.png --output mesh.glb --texture-size 4096 --target-faces 500000

# Resume from checkpoint (skip geometry, redo texture):
PYTHONPATH=. python resume_pixal3d.py --image photo.png --ckpt outputs/ckpt_dir --output mesh.glb
```

The separate TRELLIS.2 CLI (`generate.py`) uses `hf download microsoft/TRELLIS.2-4B`
and `hf download microsoft/TRELLIS-image-large`. The Pixal3D snapshots above and
below include their shared decoders.

### Multi-view inference

Use `--views-dir` in place of `--image` for posed views of one object. This uses
[TencentARC's multi-view models](https://github.com/TencentARC/Pixal3D#multi-view-inference)
and averages features after projecting each view into the same 3D grid.
Views run sequentially to limit peak memory.

Install the package and prepare DINOv3 and NAF as above. Download the four
multi-view flows and shared decoders into the Hugging Face cache (~24 GB).
For a first run, use the [upstream example images and transforms.json](https://github.com/TencentARC/Pixal3D/tree/master/assets/mv_images/example).

```bash
hf download TencentARC/Pixal3D --revision b0cb2e1b794cab9aa0ac38a95d794a4d9337437f \
  --include 'ckpts/*_mv.safetensors' 'ckpts/*_dec_*.safetensors'
python generate_pixal3d.py --views-dir /path/to/Pixal3D/assets/mv_images/example \
  --resolution 512 --texture-size 2048 --output outputs/multiview.glb
```

- Supply a directory with `transforms.json` and the images it lists. Each frame
  needs a relative `file_path` and a 4×4 Blender camera-to-world `transform_matrix`.
  Set `camera_angle_x` in radians globally or per frame. Optional `mesh_scale` defaults to 1.
- Put the main view first. It defines the output frame. Use `--num-views N` to
  select the first N frames. Poses and framing must match the images. This mode
  skips MoGe and does not estimate unknown camera poses.
- Use square views with a consistent scale. The loader preserves framing, resizes
  each image to the stage size, then premultiplies by alpha. Opaque images use
  rembg unless you pass `--no-rembg` for images already on black.
- The existing MLX texture stage upsamples NAF features to 512. Tencent's CUDA
  workflow uses 1024 for that stage. Multi-view checkpoints can be saved for
  inspection. The single-image resume command cannot replay them.

### Pipeline

1. **Image conditioning** — DINOv3 ViT-L/16 + NAF feature upsampling + ProjGrid 3D projection
2. **Sparse structure** — 1.3B DiT flow model (12 Euler steps) → 64³ occupancy
3. **LR shape latent** — 1.3B DiT on sparse tokens (512 model)
4. **Upsample** — decoder subdivision → HR coordinates
5. **HR shape latent** — 1.3B DiT on sparse tokens (1024 model)
6. **Shape decode + mesh extraction** — sparse UNet decoder → dual-grid mesh
7. **Texture latent + decode** — 1.3B DiT → per-voxel PBR attributes
8. **UV unwrap + texture bake** — xatlas + trilinear voxel sampling + seam inpaint → GLB

### Performance (M4 Max, 128 GB)

| Resolution | Tokens | Time | Peak GPU | Texture |
|-----------|--------|------|----------|---------|
| 512 (FP16) | ~6K | ~10 min | ~12 GB | 2048 |
| 512 (INT4) | ~6K | ~12 min | ~12 GB | 2048 |
| 1024 (FP16) | ~15-26K | ~21 min | ~33 GB | 4096 |

Resolution 512 fits comfortably in 16 GB unified memory.
Resolution 1024 requires 64 GB unified memory.

### Quantization (experimental)

The single-image port supports `--quantize 4` for a smaller memory footprint.
The [earlier M2 Pro measurements](https://github.com/lyonsno/pixal3d-mlx/blob/9152d263fe06e7eeba663bac4cd3be1afc6aa7b1/README.md#quantization-experimental)
show about 6.4× lower flow weight memory (5.17 GB to 0.81 GB) and no speedup.
Quantization takes place at load time and leaves the checkpoint files intact.

Those measurements were recorded before the reusable harness was committed.
`scripts/bench_quantization.py` runs a sparse flow plus synthetic 512-shape-SLat stress benchmark,
not a full four-flow `generate.py --quantize` rerun. Multi-view performance can differ.

### Key features

- **Pixel-aligned projection conditioning** — explicit pixel-to-voxel spatial correspondence, not loose attention
- **NAF upsampling** — pure MLX port of [valeoai/NAF](https://github.com/valeoai/NAF) with windowed neighborhood attention (no natten CUDA dependency)
- **No SDPA cliff** — MLX Flash Attention handles 26K+ tokens where PyTorch MPS silently breaks at 18K
- **Checkpoint/resume** — save intermediate results, resume from shape latent to skip geometry stages
- **Aggressive memory cleanup** — `mx.metal.clear_cache()` between stages, model offloading
- **MoGe-2 camera estimation** — pure MLX port of [MoGe-2](https://github.com/microsoft/MoGe) (326M params) for automatic per-image FOV estimation. No PyTorch dependency. Matches PyTorch output within 0.08° FOV / 0.9999973 correlation ([details](docs/moge-camera-estimation.md))
- **INT4 quantization** — `--quantize 4` reduces flow model weights 3.5x (2.7 GB → 755 MB per model)

## Tests

Test suite covers core modules including projection, flow models and NAF.
The following tests check camera alignment, view fusion and checkpoint selection
without downloading any model weights.

```bash
uv pip install pytest
python -m pytest tests/test_multiview.py tests/test_generate_pixal3d_contract.py
```

## Architecture

```
trellmlx/
├── models/
│   ├── pixal3d_flow.py          # Pixal3D SS + SLat flow models with ProjectAttention
│   ├── dinov3_proj.py           # DINOv3 + NAF + ProjGrid feature extraction
│   ├── naf.py                   # NAF feature upsampler (windowed neighborhood attention)
│   ├── naf_loader.py            # NAF weight loader
│   ├── sparse_structure_flow.py # Base TRELLIS.2 SS flow model
│   ├── slat_flow.py             # Base TRELLIS.2 SLat flow model
│   ├── shape_slat_decoder.py    # Sparse UNet decoder
│   ├── sparse_structure_decoder.py
│   └── dinov3.py                # DINOv3 ViT-L/16
├── modules/
│   ├── proj_grid.py             # 3D grid projection + bilinear sampling
│   ├── proj_attention.py        # ProjectAttention (cross-attn + proj_linear)
│   ├── attention.py             # MLX Flash Attention + MultiHeadRMSNorm
│   ├── rope.py                  # 3D Rotary Position Embedding
│   ├── norm.py                  # LayerNorm32
│   └── sparse_conv.py           # Submanifold sparse 3D convolution
├── mesh_extract.py              # Dual-grid mesh extraction
├── mesh_cleanup.py              # Dedup, non-manifold repair, hole fill, normal fix
├── texture_bake.py              # UV unwrap + MLX GPU rasterization + voxel sampling
├── samplers.py                  # Flow Euler sampler with CFG + guidance interval
├── weight_loader.py             # Safetensors loader (key remap, bf16→fp16)
└── checkpoint.py                # Stage checkpoint save/load
```

## How it differs from upstream Pixal3D

| | Upstream (CUDA) | This port (MLX) |
|---|---|---|
| Runtime | PyTorch + CUDA + natten + nvdiffrast + o_voxel | Pure MLX + numpy (no PyTorch) |
| Camera estimation | MoGe-2 via PyTorch CUDA | MoGe-2 ported to MLX (326M params) |
| Attention | Flash Attention 3 (CUDA) | MLX Flash Attention (Metal) |
| NAF | natten CUDA kernels | Windowed gather with dilation (pure MLX) |
| Sparse conv | flex_gemm CUDA | Gather-scatter sparse conv (MLX) |
| Mesh extraction | o_voxel CUDA + nvdiffrast | numpy dual-grid + xatlas + MLX GPU rasterizer |
| Install | Multiple compiled CUDA/C++ packages | `pip install -e .` |

## MoGe-2 Camera & Geometry Estimation

Pure MLX port of [MoGe-2](https://github.com/microsoft/MoGe) (326M params, DINOv2-L/14 backbone + ConvStack decoder) for monocular geometry estimation on Apple Silicon. Supports both the base `moge-2-vitl` checkpoint (depth/points) and the `moge-2-vitl-normal` variant (adds direct normal prediction).

### Precision & Performance

Benchmarked on M-series Apple Silicon, BunnyCake fixture, `moge-2-vitl-normal` checkpoint. All parity measurements are against PyTorch fp32 as reference.

| | Inference | Max Angular Error | Mean Angular Error |
|---|---|---|---|
| **MLX fp32** | **0.60s** | **0.028°** | **0.0002°** |
| PyTorch MPS fp32 | 0.84s | — | — |
| PyTorch MPS fp16 (default) | 0.90s | 0.420° | 0.014° |

MLX loads weights in 0.27s vs 5.4s for PyTorch.

See [docs/moge-camera-estimation.md](docs/moge-camera-estimation.md) for implementation details.

## Credits

- [Pixal3D](https://github.com/TencentARC/Pixal3D) by TencentARC — the model and paper (SIGGRAPH 2026)
- [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) by Microsoft Research — the backbone architecture
- [NAF](https://github.com/valeoai/NAF) by Valeo.ai — Neural Attention Fields feature upsampler
- [Pixal3D-mac](https://github.com/pawel-mazurkiewicz/Pixal3D-mac) by Pawel Mazurkiewicz — first Mac port (PyTorch MPS + Metal kernels)
- [trellis2-apple](https://github.com/pedronaugusto/trellis2-apple) by Pedro Naugusto — MLX backend + Metal GPU packages
- [trellis-mac](https://github.com/shivampkumar/trellis-mac) by Shivam Kumar — proved Mac viability for TRELLIS
- [MLX](https://github.com/ml-explore/mlx) by Apple — the framework

## License

MIT (porting code). Upstream model weights are subject to their own licenses.
