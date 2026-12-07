# tela Turing (`sm_75`) Port — Run MiniMax-H3 Image + Video + Audio on RTX 2060 6GB

> **Community fork / modification** of [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) (`v0.4.27`), governed by the original [Sfumato Source-Available Community License v1.0](LICENSE) (for personal, hobbyist, academic, or qualifying non-commercial/small-entity use; see `LICENSE` for full terms).

让 **RTX 2060 6GB（Turing `sm_75`）** 等 20 系老显卡也能满速本地运行 **MiniMax-H3**（文生图 + 音画同步视频生成，纯 C++20/CUDA，零 Python 依赖）。

---

## Real-World Benchmarks (RTX 2060 6GB Laptop 80W, 32GB DDR4, SATA SSD)

### 1. Still Image (`1024×1024`, 6-step PDD + 2D Image VAE)
| Mode | Total Time | Breakdown |
| :--- | :---: | :--- |
| Persistent Server (`tela serve`) — Brand-new prompt (`text=int4` mmap) | **41.0 s** | Encode 28.4 s (SATA 538 MB/s) + DiT 9.9 s + VAE 0.4 s |
| Persistent Server (`tela serve`) — Same prompt, new seed (disk prompt cache) | **12.1 s** | Encode 0.0 s + DiT 9.9 s + VAE 0.4 s |
| Cold CLI Startup (load 11.8 GB DiT + new prompt) | **~76 s** | Load 35.6 s + Render 41.0 s |

### 2. Synchronized Video + 32 kHz Stereo Audio (`640×384`, 24 fps, 124 frames = 5.2 s)
| Mode | DiT (6 steps) | VAE Decode | Render Total | Resident Blocks |
| :--- | :---: | :---: | :---: | :---: |
| Runtime `branch LoRA` (`pika_h3_flex_fl2va_v1_bf16`) | 146.1 s | 18.3 s | 166.9 s (cached) | 7 / 50 (1.87 GB LoRA VRAM) |
| **Offline-Folded INT4 (`tela quantize --lora ...:fold`)** | **93.2 s (-36%)** | **17.9 s** | **113.9 s (cached) / ~142 s (new prompt)** | **16 / 50** (0 LoRA VRAM) |

---

## Summary of Modifications (vs. Upstream `sfumato-ai/tela` v0.4.27)

Per Section 4(b) of [LICENSE](LICENSE), all modifications made to upstream `sfumato-ai/tela` are listed below:

1. **Turing `sm_75` CUDA Architecture Support**
   - `native/CMakeLists.txt`, `native/src/gpu/profile.cpp`: Enable `sm_75` compilation and runtime dispatch.
   - `native/src/kernels/attn/common/ptx.cuh`, `native/src/kernels/attn/spark/{exact.cu,layout.cuh,reblock.cu}`, `native/src/kernels/common/l2.cuh`: Replace Ampere-only `cp.async`, `mma.sync.aligned.m16n8k16.bf16`, and L2 persistence intrinsics with Turing-native `fp16`/`int8` MMA and synchronous copies.
   - `native/src/kernels/linear/{blas.h,blas.cpp,blas_sm75.cu,int4_common.cuh,int4_gemm.cu,int4_swiglu.cu,int8.cu,w4a8_swiglu.cu}`, `native/src/kernels/conv/convolve.cu`, `native/src/nn/mlp.cpp`: Implement `sm_75` W4A8, INT4, INT8, BF16 dense GEMM (`blas_sm75.cu`), SwiGLU, and 3D convolution kernels.
2. **Fix Turing Black-Image Overflow Bug (Warp-Wide Dynamic Scaling)**
   - In late DiT layers (blocks 45–50), hidden states can exceed FP16 max (`65,504`, reaching `±200,000`), causing `BF16 -> FP16` conversion on Turing to overflow to `Inf/NaN` (black output).
   - Added zero-overhead-when-normal warp-wide dynamic scaling (`amax > 16384.0f` trigger) in `ptx.cuh`, `int4_common.cuh`, and `blas_sm75.cu`.
3. **Zero-RAM `text=int4` `mmap` Streaming & Layer-by-Layer Packing (32 GB RAM Friendly)**
   - `native/src/models/qwen3vl/{qwen3vl.h,qwen3vl.cpp,qwen3vl_weights.cpp}`: When host RAM cannot pin both the 10 GB DiT and 14.9 GB W4G32 text encoder simultaneously, pack Qwen3-VL layer-by-layer (~280 MB RAM peak) into `TELA_CACHE/text-w4a16/` and stream directly from `os::MappedFile` (`0 GB` extra RAM, cutting disk reads from 25.3 GB to 14.9 GB).
4. **Persistent On-Disk Prompt Embedding Cache**
   - `native/src/engine/codecs.cpp`: Cache pure-text prompt embeddings under `TELA_CACHE/prompts/<sha256>.bin` (keyed by encoder file metadata, `text=int4` mode, prompt, and soundtrack flag; respects `--cache off`), eliminating redundant text encoding across restarts, seed rerolls, and resolution changes.
5. **Windows Quickstart Scripts**
   - `scripts/rtx2060/`: Ready-to-use batch wrappers for still rendering, 6-step video+audio rendering, and persistent OpenAI-compatible `tela serve`.

---

## Build Instructions (Windows + CUDA 12.x + MSVC)

```bat
cmake -S native -B build_sm75 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build_sm75 --parallel
cmake --install build_sm75 --prefix dist
```

---

## Quick Usage (RTX 2060 6GB)

Set your local paths (putting `TELA_CACHE` and frequently used INT4 checkpoints on an SSD is strongly recommended):

```bat
set TELA_MODELS=D:\tela_models
set TELA_CACHE=C:\tela_cache
set TELA_OUTPUT_DIR=D:\tela_output
set TELA_VRAM_BUDGET=6gb
```

### 1. Fast Still Image (Persistent Server — ~12 s/reroll, ~41 s new prompt)
```bat
tela serve --listen 127.0.0.1:8080 ^
  --checkpoint minimax-h3-image-int4.safetensors ^
  --quant dit=w4a8 --quant text=int4 ^
  --lora none --image-vae auto
```
Then send OpenAI-compatible requests to `POST http://127.0.0.1:8080/v1/images/generations`.

### 2. Fast 6-Step Video + Stereo Audio (Recommended: Offline-Folded LoRA)
Instead of attaching `pika_h3_flex_fl2va_v1_bf16.safetensors:1.0:branch` at runtime (which consumes **1.87 GB VRAM** on a 6 GB GPU), fold it once offline from `minimax_h3_fl2va_pruned_int8_convrot.safetensors`:

```bat
tela quantize ^
  --in minimax_h3_fl2va_pruned_int8_convrot.safetensors ^
  --lora pika_h3_flex_fl2va_v1_bf16.safetensors:1.0:fold ^
  --format int4 ^
  -o minimax-h3-fl2va-pika6step-int4.safetensors
```

Then render 6-step video + 32 kHz stereo audio with `--lora none`:
```bat
tela render ^
  --checkpoint minimax-h3-fl2va-pika6step-int4.safetensors ^
  --quant dit=w4a8 --quant text=int4 --quant vae-video-dec=int8 ^
  --spark on --lora none ^
  --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 ^
  --audio generate --size 640x384 --frames 124 --seed 42 ^
  --prompt "Your cinematic scene and sound design prompt..." ^
  -o output.mp4
```

---

## License & Credits

- Upstream engine: [sfumato-ai/tela](https://github.com/sfumato-ai/tela) — Sfumato Source-Available Community License v1.0 ([LICENSE](LICENSE)).
- Pretrained model weights (MiniMax-H3, Qwen3-VL, Ostris Image VAE, Pika Flex LoRA) are NOT included in this repository and remain subject to their respective upstream licenses.
