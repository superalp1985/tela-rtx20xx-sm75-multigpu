# tela-rtx20xx-sm75 — Run MiniMax-H3 (Image + Video + Stereo Audio) at Full Speed on ALL RTX 20-Series GPUs (`sm_75`)

<p align="center">
  <b>🌐 Language: English | <a href="README_ZH.md">简体中文</a></b>
</p>

<p align="center">
  <b>Bare-metal C++20 / CUDA Turing (<code>sm_75</code>) Port of <a href="https://github.com/sfumato-ai/tela">sfumato-ai/tela</a></b><br>
  Run <b>MiniMax-H3</b> locally without Python or ComfyUI on <b>RTX 2060 6GB / 2060S / 2070 / 2080 / 2080 Ti / Titan RTX / Tesla T4</b>!<br>
  <sub>全系 RTX 20 系列显卡（6GB–24GB）免 Python 本地满速运行 MiniMax-H3 生图 + 音画同步视频（<a href="README_ZH.md">点此查看完整中文文档</a>）</sub>
</p>

<p align="center">
  <a href="https://github.com/wawo-123/tela-rtx20xx-sm75/releases/tag/v0.4.27-rtx20xx-sm75"><b>📦 Pre-built Windows Binary</b></a> ·
  <a href="#supported-gpus"><b>🖥️ Supported GPUs</b></a> ·
  <a href="#real-world-benchmarks-rtx-2060-6gb-minimum-spec"><b>⚡ Benchmarks</b></a> ·
  <a href="#speed-maximization-playbook-how-to-get-maximum-performance"><b>🚀 Speed Guide</b></a> ·
  <a href="#summary-of-modifications"><b>🔧 Modifications</b></a> ·
  <a href="#upstream--credits"><b>🙏 Upstream &amp; Credits</b></a>
</p>

> **Upstream Attribution**: This repository is a community Turing (`sm_75`) port and low-VRAM optimization fork of **[`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)** (`v0.4.27`). It retains the original [LICENSE](LICENSE) (`Sfumato Source-Available Community License v1.0`) and preserves the untouched upstream documentation in [README_UPSTREAM.md](README_UPSTREAM.md).

---

## Multi-GPU fork (this branch): dual-GPU on NVLink + the mapping layer

This branch adds **two-GPU inference** to the sm_75 port and — more importantly —
the **row-mapping layer** that makes any sequence-parallel split of MiniMax-H3
correct. Measured on 2× RTX 2080 Ti 22 GB, NVLink NV2 (47 GB/s):

| case | single GPU | dual GPU | speed-up | output |
| --- | ---: | ---: | ---: | --- |
| 864×480 / 124 frames / 4 steps | 74.4 s | **50.0 s** | **1.49×** (DiT 1.62×) | bit-identical (PSNR ∞) |
| 1344×768 / 124 frames / 12 steps | 573.7 s | **389.8 s** | **1.47×** | visually identical |
| 320×192 / 22 frames / 2 steps | 2.39 s | 2.60 s | 0.92× | bit-identical |

Two modes, both behind flags, single-GPU path untouched:

```bash
# token split (sequence parallel): both GPUs hold all 50 blocks, rows are halved,
# QKV halves are exchanged over NVLink every block
tela render ... --token-split 1 --stage-device 1

# block split: blocks 0..N-1 on GPU0, N..49 on GPU1. Only helps when the weights
# do not fit on one card; it cannot speed anything up (steps are serial).
tela render ... --stage-split 25 --stage-device 1

# force the non-chunked QKV path so chunked and non-chunked runs are comparable
tela render ... --qkv-chunk 0
```

### The mapping layer is the valuable part

MiniMax-H3 has three different index spaces that do not agree with each other,
and every multi-GPU / tiling / caching change runs into them:

| space | what it is |
| --- | --- |
| **layout rows** | the model's sequence: text, cond, ref, audio and video segments concatenated, video rows are `(t, py, px)` patch-major |
| **engine rows** | the DiT's internal order — `layout::Layout::engine_row` is a **permutation** that regroups rows per segment |
| **latent floats** | the VAE's planar `[c][t][h][w]` buffer — a video row is *not* a contiguous 96-float stride |

New code that handles this:

- `native/src/models/h3/dit.cpp` — `token_video_split()` / `make_split_plan()`:
  splits **only the video segment**, keeps text/cond/audio replicated on both
  ranks, and aligns the split point to a **128-row tile** (the W4A8 GEMM M tile;
  misaligned splits leak 1-ulp differences that int8 activation quantisation
  amplifies into a 22 dB PSNR disaster).
- `native/src/models/h3/kernels/dit_embed.cu` — `merge_video_rows()`: gathers the
  peer's half back by walking patch rows and writing **planar** latent floats,
  instead of a naive `memcpy` that silently reads the wrong pixels.
- `native/src/engine/engine.cpp` — maps `layout.engine_row` back to segments when
  copying the peer's latents, and re-uploads the result before VAE decode.

Everything else (QKV exchange, handshakes, per-device cuBLASLt handles) is
mechanical once the mapping is right. `docs/MULTIGPU.md` has the design notes and
the four engine bugs this exposed.

### Licensing

Upstream tela and the sm_75 port keep their original licenses
(`LICENSE`, Sfumato Source-Available Community License v1.0 — free for personal
and academic use, commercial use needs a license from francesco@sfumato.ai).
The multi-GPU additions listed in [`LICENSE-MIT`](LICENSE-MIT) are MIT.

---

## Deploying tela on RTX 30 / 40 / 50 series

You do **not** need this fork on Ampere or newer — upstream
[`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) builds for
`sm_80 / sm_86 / sm_89 / sm_120` directly. The rules are:

1. **Pick the weights by architecture**, not by taste:

   | GPU | arch | weights | `--quant` |
   | --- | --- | --- | --- |
   | RTX 30xx (3060–3090) | Ampere `sm_86` | INT4 / INT8 ConvRot | `dit=w4a8` or `dit=int8` — no FP8 on Ampere |
   | RTX 40xx (4060–4090) | Ada `sm_89` | pruned FP8 or INT4 | FP8/INT4 path — NVFP4 is Blackwell-only |
   | RTX 50xx (5060–5090) | Blackwell `sm_120` | NVFP4 | `dit=nvfp4` |
   | RTX 20xx (2060–2080 Ti) | Turing `sm_75` | INT4 + INT8 activations | `dit=w4a8` (this fork) |

2. **VRAM decides residency**, everything else is streaming: 24 GB keeps all
   50 blocks resident (≈13.8 GB); 12–16 GB streams part of them; 8 GB still runs
   (`--vram-budget`).

3. **The text encoder is the hidden cost**: 27 GB int8 → first run packs it into a
   14.9 GB `w4g32` cache (`--quant text=int4`), later runs hit the disk cache in
   ~1 s and a prompt cache in ~1 ms.

4. **LoRA must be `:branch`** on a pre-quantised W4A4 checkpoint (`:fold` is refused).

```bash
# 30/40/50 series, single GPU, 5 s 720p clip
tela render --checkpoint minimax-h3-fl2va-int4.safetensors \
  --quant dit=w4a8 --quant text=int4 --quant vae-video-dec=int8 \
  --lora <lora>.safetensors:1.0:branch --audio generate \
  --size 1344x768 --frames 124 --steps 12 --spark on \
  --prompt @prompt.txt -o out.mp4
```

Two 30/40/50-series cards can use the same `--token-split` path (NVLink or
PCIe); only the sm_75 kernel port is Turing-specific.

---

## Why This Port Exists

Upstream [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) is the fastest bare-metal C++/CUDA inference engine for MiniMax-H3, but official builds target **RTX 30 / 40 / 50 series (`sm_80 / sm_86 / sm_89 / sm_120`)** and rely on Ampere+ hardware instructions (`mma.sync...bf16`, `cp.async`). **RTX 20-series (Turing `sm_75`) GPUs cannot compile or run upstream out of the box.**

This fork brings full MiniMax-H3 **Still Image + Synchronized Video & 32 kHz Stereo Audio** to Turing (`sm_75`, 6GB–24GB VRAM) with major low-VRAM / 32GB-RAM speedups:

1. **Full Turing `sm_75` CUDA Kernel Port**: Re-implements FlashAttention, Spark sparse attention, W4A8/INT4/INT8/BF16 GEMM, SwiGLU, and 3D Conv using Turing-native FP16/INT8 Tensor Cores (`mma.sync`) and synchronous copies.
2. **Fixes the Turing Black-Image Overflow Bug (Warp-Wide Dynamic Scaling)**: Late MiniMax-H3 DiT layers (blocks 45–50) produce hidden states up to `±200,000`, overflowing FP16 (`65,504`) into `Inf/NaN` (solid black output) on Turing. Added on-demand warp-wide dynamic scaling (triggered only when `amax > 16384`, zero overhead on normal tiles).
3. **Zero-RAM `text=int4` `mmap` Streaming (32 GB RAM Friendly)**: Packs the 32B Qwen3-VL text encoder layer-by-layer (~280 MB peak RAM) into a 14.9 GB `w4g32` cache and streams directly from `os::MappedFile` (`0 GB` extra host RAM; cuts disk reads from 25.3 GB to 14.9 GB).
4. **Persistent On-Disk Prompt Embedding Cache**: Automatically caches pure-text prompt embeddings under `TELA_CACHE/prompts/` across restarts, seed rerolls, and resolution changes (`< 20 ms` cache hit).
5. **Offline 6-Step Video LoRA Folding Workflow**: Reclaims **1.87 GB of VRAM** from runtime `:branch` LoRA attachment, doubling resident DiT blocks on 6 GB cards (`7/50 → 16/50`) and accelerating 5.2s video DiT by **-36.2%**.

---

## Supported GPUs

Any **Turing (`sm_75`) GPU with Tensor Cores and ≥ 6 GB VRAM** is supported—more VRAM means more resident DiT blocks and faster inference:

| GPU Model | VRAM | Supported? | Expected DiT Residency & Notes |
| :--- | :---: | :---: | :--- |
| **RTX 2060** (Desktop / 80W Laptop) | 6 GB | ✅ **Verified** | `20/50` still · `16/50` folded video |
| **RTX 2060 Super / RTX 2070 / 2070 Super / RTX 2080 / 2080 Super** | 8 GB | ✅ **Yes** | `~25–30/50` resident — significantly less PCIe streaming |
| **RTX 2080 Ti / RTX 2060 12GB** | 11–12 GB | ✅ **Yes** | `~32–36/50` resident — minimal streaming overhead |
| **Tesla T4 / Quadro RTX 5000 / 6000 / 8000 / Titan RTX** | 16–24 GB | ✅ **Yes** | **`50/50` full VRAM residency** — zero weight streaming! |
| **GTX 1650 / 1660 / 1660 Super / 1660 Ti** | 4–6 GB | ❌ **No** | Turing `sm_75` silicon without Tensor Cores (`mma.sync` unsupported) |
| **GTX 10-Series (Pascal `sm_61`)** | — | ❌ **No** | No Tensor Cores / incompatible MMA ISA |

> Note: All helper scripts in `scripts/rtx2060/` default to `TELA_VRAM_BUDGET=auto`, automatically scaling residency for 6 GB–24 GB cards.

### System RAM Requirements (Based on ~10.3–11.9 GB DiT Host Footprint + Zero-RAM `text=int4` `mmap`)

| System RAM | Usable? | Expected Experience & Requirements |
| :--- | :---: | :--- |
| **8 GB** | ❌ **No** | The 10.3 GB INT4 DiT alone exceeds physical RAM; causes OOM crashes or severe pagefile thrashing. |
| **16 GB** | ⚠️ **Barely / Tight** | OS (~4 GB) + `tela` (~11.5 GB) fills 16 GB. Close all background apps, use `--quant text=int4` (zero-RAM `mmap`), reserve **≥ 20 GB SSD pagefile**, and use the **offline-folded** video model (no `:branch` LoRA). Works for stills & short clips, slower than 32 GB due to unpinned transfers/paging. |
| **24 GB** | ✅ **Yes** | Fits OS + 11.5 GB DiT comfortably with ~7–8 GB headroom; stable for both stills and offline-folded video. |
| **32 GB** | ✅ **Recommended** | Tested sweet spot: with ≥ 20 GB free RAM, unlocks full pinned host DMA streaming for both stills and 15s multi-shot video. |
| **64 GB+** | ✅ **Best** | Holds both the 10 GB DiT and 14.9 GB `text=int4` encoder in RAM simultaneously—new-prompt encoding drops to **~5 s** with zero disk reads. |

---

## Real-World Benchmarks (RTX 2060 6GB Minimum Spec)

> Measured on an **80W Laptop RTX 2060 6GB** + Intel Core i5-10400 + 32GB Dual-Channel DDR4 + SATA SSD (540 MB/s). Desktop RTX 2060 (160W), 2070, 2080, 2080 Ti, and Tesla T4 will run significantly faster.

### 1. Still Image (`1024×1024`, 6-step PDD + Ostris 2D Image VAE)
| Mode | Total Time | Breakdown |
| :--- | :---: | :--- |
| Baseline unoptimized (USB 2.0 HDD + `text=int8` cold CLI) | 978 s (~16.3 min) | Load 317 s + Encode 633 s + DiT/VAE 24 s |
| **Persistent Server (`tela serve`) — Brand-new prompt** | **41.0 s** (**23.8× faster**) | Encode 28.4 s (SATA 538 MB/s) + DiT 9.9 s + VAE 0.4 s |
| **Persistent Server (`tela serve`) — Seed reroll (disk cache hit)** | **12.1 s** (**~80× faster**) | Encode 0.0 s + DiT 9.9 s + VAE 0.4 s |
| Cold CLI (includes 11.8 GB DiT load) | **~76 s** | Load 35.6 s + Render 41.0 s |

### 2. Synchronized Video + 32 kHz Stereo Audio (`640×384`, 24 fps, 124 frames = 5.2 s)
| Mode | DiT (6 steps) | VAE Decode | 5.2s Render Total | Resident Blocks |
| :--- | :---: | :---: | :---: | :---: |
| Runtime `branch LoRA` (`pika_h3_flex_fl2va_v1_bf16`) | 146.1 s | 18.3 s | 166.9 s (cached) | `7 / 50` (1.87 GB LoRA VRAM) |
| **Offline-Folded 6-Step LoRA (`tela quantize --lora ...:fold`)** | **93.2 s (-36.2%)** | **17.9 s** | **113.9 s (cached) / ~142 s (new prompt)** | **`16 / 50`** (0 LoRA VRAM) |

> A 3-shot **15.5-second Inception-style cinematic video with 32 kHz stereo sound** renders end-to-end in ~**7.5 minutes** on an 80W RTX 2060 6GB.

---

## Pre-built Windows Quickstart (No Compilation Required)

1. Download `tela-v0.4.27-rtx20xx-sm75-win64-cuda12.8.zip` from **[GitHub Releases](https://github.com/wawo-123/tela-rtx20xx-sm75/releases/tag/v0.4.27-rtx20xx-sm75)** and extract it.
2. Ensure prerequisites are installed and on `PATH`:
   - NVIDIA Driver supporting CUDA 12.x + **CUDA 12.x Runtime** (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`);
   - **Visual C++ 2022 Redistributable (x64)**;
   - **`ffmpeg` & `ffprobe`** (required for MP4 video+audio muxing).
3. Download pretrained model weights from HuggingFace into your `TELA_MODELS` directory (no model weights are distributed in this repo):
   - Image DiT (`diffusion_models/`): [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) → `minimax-h3-image-int4.safetensors` (11.0 GB)
   - Video Base + 6-Step LoRA (for offline folding, recommended): [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) → `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (19.5 GB) + `loras/pika_h3_flex_fl2va_v1_bf16.safetensors` (1.82 GB)
   - Text Encoder (`text_encoders/`): `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (25.3 GB; packed once into a 14.9 GB `text=int4` cache)
   - VAEs (`vae/`): `ostris_h3_image_vae_fp16.safetensors` (1.1 GB), `minimax_h3_video_vae_int8_convrot.safetensors` (2.6 GB), `minimax_h3_audio_vae_fp32.safetensors` (0.56 GB)
4. Set environment variables and verify GPU detection:
   ```bat
   set TELA_MODELS=D:\tela_models
   set TELA_CACHE=C:\tela_cache
   set TELA_OUTPUT_DIR=D:\tela_output
   set TELA_VRAM_BUDGET=auto

   bin\tela.exe doctor
   ```

---

## Speed Maximization Playbook (How to Get Maximum Performance)

On 6 GB–12 GB GPUs with 32 GB RAM, **90% of slowdowns come from storage I/O, repeated reloads, and avoidable VRAM pressure** rather than raw GPU compute. Ranked by real-world impact:

### 1. [5–20× Speedup] Put `TELA_CACHE` and Active INT4 Models on an SSD
Every brand-new prompt streams the **14.9 GB** `text=int4` cache from `TELA_CACHE\text-w4a16\`:
- USB 2.0 HDD (~37 MB/s) → **327 s** encode
- USB 3.1 + UASP HDD (~190 MB/s) → **76 s** encode
- SATA SSD (~540 MB/s) → **28 s** encode
- **PCIe 3.0/4.0 NVMe SSD (3,200+ MB/s)** → **~5–6 s** encode (total new-prompt `1024×1024` image drops to **~16–18 s**!)
- Keep at least ~40 GB on SSD for `TELA_CACHE` (15 GB) + your active INT4 checkpoints & VAEs. If using an external drive, verify **USB Attached SCSI (UAS)** in Device Manager so it never falls back to USB 2.0.

### 2. [12 s/Image Rerolls] Always Use Persistent `tela serve` + Disk Prompt Cache
- Start `scripts\rtx2060\tela_serve_image.bat` (OpenAI-compatible `POST http://127.0.0.1:8080/v1/images/generations`) to eliminate 35–85 s DiT reloads;
- Re-rolling `--seed` or changing resolution on the same prompt hits the persistent disk prompt cache (`< 20 ms`), delivering **12 s per 1024×1024 image**.

### 3. [Half the Disk I/O, 0 Extra RAM] Always Pass `--quant text=int4`
- Streams 14.9 GB via `mmap` instead of 25.3 GB (`text=int8`), with virtually identical visual quality and zero host-RAM bloat.

### 4. [-36% Video DiT Time] Offline-Fold the 6-Step Video LoRA
- Avoid runtime `:branch` LoRA attachment (which consumes **1.87 GB VRAM** on a 6 GB GPU). Fold it once offline (~4.6 min on RTX 2060, then you may delete the 19.5 GB INT8 base):
  ```bat
  tela quantize ^
    --in minimax_h3_fl2va_pruned_int8_convrot.safetensors ^
    --lora pika_h3_flex_fl2va_v1_bf16.safetensors:1.0:fold ^
    --format int4 ^
    -o minimax-h3-fl2va-pika6step-int4.safetensors
  ```
- Run with `--lora none --spark on --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0` to reclaim 1.9 GB VRAM and cut 5.2s video DiT from 146 s to **93 s**.

### 5. [Eliminate PCIe Slowdowns] Keep ≥ 20 GB Free RAM & Trim Desktop VRAM
- Close heavy background browsers/chat apps before rendering video so `[tela:perf:warn] heap_host_pageable(x1: low_host_ram)` disappears and CUDA uses pinned DMA streaming;
- Disable hardware acceleration in background desktop apps—on a 6 GB card, every 200 MB freed adds +1 resident DiT block.
- Upgrading to **64 GB RAM** allows both DiT (10 GB) and `text=int4` (14.9 GB) to stay resident in RAM, dropping new-prompt encoding to **~5 s** even without NVMe.

### 6. [+10–15% Bonus] NVIDIA Driver, Windows Power, Defender & 80W VRAM Tuning
- **NVIDIA Control Panel → Manage 3D Settings**:
  - `Power management mode` → **Prefer maximum performance**
  - `CUDA - Sysmem Fallback Policy` → **Prefer no sysmem fallback**
  - `CUDA - Force P2 State` → **Off** (prevents -200 MHz CUDA VRAM downclock)
- **Windows**: Use **High / Ultimate Performance** power plan, disable **PCIe ASPM** & **USB Selective Suspend**, and add `TELA_MODELS`, `TELA_CACHE`, and `tela.exe` folder to **Windows Defender Exclusions**;
- **80W Laptop RTX 2060**: Factory GDDR6 is often downclocked to `5501 MHz` (vs desktop `7000 MHz`). Safely raising Memory Clock by **`+500 to +700 MHz`** (`5501 → 6101 MHz`) via MSI Afterburner or NVAPI boosts bandwidth-bound W4A8 kernels with negligible power draw.

### 7. [Smart Video Workflow] Two-Pass Draft → Final + Multi-Shot `--shots`
- Draft motion/framing at `--size 512x320` (~35% faster), then switch to `640×384` (or higher on 8–24 GB 20-series cards) once the seed is locked—disk prompt cache makes the final pass zero-encode;
- Use `--shots @storyboard.json` for 15s+ multi-shot sequences (valid frame counts follow `17k + 5`, e.g., `39 / 56 / 73 / 90 / 124` at 24 fps).

---

## Summary of Modifications

Per Section 4(b) of [LICENSE](LICENSE), all changes relative to upstream [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) `v0.4.27` are listed below:

- **Turing `sm_75` Build & CUDA Kernels**: `native/CMakeLists.txt`, `native/src/gpu/profile.cpp`, `native/src/kernels/attn/common/ptx.cuh`, `native/src/kernels/attn/spark/{exact.cu,layout.cuh,reblock.cu}`, `native/src/kernels/common/l2.cuh`, `native/src/kernels/conv/convolve.cu`, `native/src/kernels/linear/{blas.h,blas.cpp,blas_sm75.cu,int4_common.cuh,int4_gemm.cu,int4_swiglu.cu,int8.cu,w4a8_swiglu.cu}`, `native/src/nn/mlp.cpp`
- **Warp-Wide Dynamic Overflow Scaling (Black-Image Fix)**: `ptx.cuh`, `int4_common.cuh`, `blas_sm75.cu`
- **Zero-RAM `text=int4` Streaming Packer & `mmap` Reader**: `native/src/models/qwen3vl/{qwen3vl.h,qwen3vl.cpp,qwen3vl_weights.cpp}`
- **Persistent On-Disk Prompt Embedding Cache**: `native/src/engine/codecs.cpp`
- **Windows Quickstart Scripts**: `scripts/rtx2060/`

### Build From Source (Windows + CUDA 12.x + MSVC + Ninja)
```bat
cmake -S native -B build_sm75 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build_sm75 --parallel
cmake --install build_sm75 --prefix dist
```

---

## Known Limitations

- **No Hardware FP8 / NVFP4 on Turing (`sm_75`)**: RTX 20-series lacks Ada/Hopper FP8 and Blackwell NVFP4 Tensor Cores, so DiT inference uses `dit=w4a8` (INT4 weights + INT8 activations) rather than `nvfp4`/`fp8`.
- **Tensor Core Requirement (No GTX 16-Series / 10-Series)**: GTX 1650/1660/1660S/1660Ti and GTX 10-series lack Tensor Cores and cannot run the `sm_75` `mma.sync` kernels.
- **New-Prompt Speed Is Storage-Bound on 32 GB RAM**: Because `text=int4` streams 14.9 GB via `mmap` to avoid RAM exhaustion alongside the 10 GB DiT, uncached new-prompt encoding is bounded by disk sequential read speed (~28 s on SATA SSD, ~5–6 s on NVMe SSD; 64 GB RAM avoids disk reads).
- **Pre-built Binary Dependencies**: The Windows Release zip is built with CUDA 12.8 + MSVC and requires CUDA 12.x runtime DLLs, Visual C++ 2022 Redistributable (x64), and `ffmpeg`/`ffprobe` in `PATH`.
- **Small Distant Faces in Wide Group Shots**: Due to 16× latent downsampling, distant small faces in crowded `1024×1024` frames may lose detail; use closer framing or `1280×960` / `1344×896` for crisp multi-person portraits.

---

## Upstream & Credits

Full credit goes to the upstream authors and open-weight model teams:

- **Development & Optimization Tooling**: All Turing (`sm_75`) porting, black-image overflow debugging, `text=int4` streaming / disk prompt caching, offline LoRA folding, and system tuning for `tela` were performed using **Neon on the Antigravity platform**.
- **Core Upstream Engine**: [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) (`v0.4.27`) — original bare-metal C++20/CUDA MiniMax-H3 engine (original documentation preserved in [README_UPSTREAM.md](README_UPSTREAM.md))
- **Base Model**: [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- **INT4 Quantized Weights**: [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4)
- **INT8 Base Checkpoints, Ostris 2D Image VAE, Pika Flex 6-Step LoRA & Qwen3-VL Encoder**: [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) · [`Comfy-Org/MiniMax-H3-Image`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)

### License
This repository remains governed by the upstream **[Sfumato Source-Available Community License v1.0](LICENSE)** (free for personal, hobbyist, academic, and qualifying small-entity use; commercial entities above the threshold require a commercial license from Sfumato AI). Pretrained third-party weights remain subject to their respective upstream licenses.
