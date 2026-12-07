# tela Turing (`sm_75`) Port — Run MiniMax-H3 Image + Video + Audio on ALL RTX 20-Series GPUs (6GB–24GB)

> **Community port / modification** of [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) (`v0.4.27`), governed by the original [Sfumato Source-Available Community License v1.0](LICENSE) (for personal, hobbyist, academic, or qualifying non-commercial/small-entity use; see `LICENSE` for full terms).

让 **全系 RTX 20 系列显卡（2060 / 2060S / 2070 / 2070S / 2080 / 2080S / 2080 Ti / Titan RTX）及 Tesla T4 / Quadro RTX（Turing `sm_75`）** 满速本地运行 **MiniMax-H3**（文生图 + 音画同步视频生成，纯 C++20/CUDA，零 Python / ComfyUI 依赖）。

---

## Supported GPUs (支持显卡清单)

| Architecture / GPU | VRAM | Supported? | Expected DiT Residency & Notes |
| :--- | :---: | :---: | :--- |
| **RTX 2060** (Desktop / Mobile 80W) | 6 GB | ✅ Verified | `20/50` still · `16/50` folded video (set `TELA_VRAM_BUDGET=auto` or `6gb`) |
| **RTX 2060 Super / RTX 2070 / 2070 Super / RTX 2080 / 2080 Super** | 8 GB | ✅ Yes | `~25–30/50` resident — noticeably faster streaming than 6 GB |
| **RTX 2080 Ti / RTX 2060 12GB** | 11–12 GB | ✅ Yes | `~32–36/50` resident — minimal PCIe streaming overhead |
| **Tesla T4 / Quadro RTX 5000 / 6000 / 8000 / Titan RTX** | 16–24 GB | ✅ Yes | **`50/50` full VRAM residency** — zero weight streaming! |
| **GTX 1650 / 1660 / 1660 Super / 1660 Ti** | 4–6 GB | ❌ **No** | Although Turing `sm_75`, NVIDIA physically removed Tensor Cores (`mma.sync` unsupported) |
| **GTX 10-Series (Pascal `sm_61`)** | — | ❌ **No** | Lacks Tensor Cores & `sm_75` MMA instructions |

---

## Pre-built Windows Binary (免编译绿色版下载)

不想折腾编译环境（MSVC + CMake + CUDA 12.8）的玩家，可以直接在 **[GitHub Releases](https://github.com/wawo-123/tela-rtx2060-sm75/releases)** 下载编译好的 `tela-v0.4.27-rtx20xx-sm75-win64-cuda12.8.zip`：

1. 解压压缩包（内含 `bin/tela.exe`、`bin/h3.dll`、`bin/tela_w4a4.dll`、`assets/`、`presets/`、`scripts/rtx2060/`）。
2. 确保系统已安装：
   - **NVIDIA 驱动**（支持 CUDA 12.x）与 **CUDA 12.x Runtime / Toolkit**（确保 `cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll` 在 `PATH` 中）；
   - **Visual C++ 2022 Redistributable (x64)**；
   - **`ffmpeg` & `ffprobe`** 在 `PATH` 中（生成视频+音频必需）。
3. 下载 MiniMax-H3 INT4 权重及配套编码器/VAE（模型权重需从 HuggingFace 自行下载，不包含在本仓库中）：
   - 生图主模型：`sfumato-ai/MiniMax-H3-INT4` → `minimax-h3-image-int4.safetensors`（11.0 GB）
   - 视频主模型（推荐离线融合 6 步 LoRA，见下文）：`Comfy-Org/MiniMax-H3` → `minimax_h3_fl2va_pruned_int8_convrot.safetensors` + `pika_h3_flex_fl2va_v1_bf16.safetensors`（或直接下 `minimax-h3-fl2va-int4.safetensors`）
   - 文本编码器：`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（首次启用 `--quant text=int4` 会自动流式打包成 14.9 GB `w4g32` 缓存，此后不再读取 25 GB 原文件）
   - VAE：`ostris_h3_image_vae_fp16.safetensors`（生图）、`minimax_h3_video_vae_int8_convrot.safetensors`（视频）、`minimax_h3_audio_vae_fp32.safetensors`（音频）
4. 设置环境变量并运行 `bin\tela.exe doctor` 验证识别到你的 20 系显卡即可开跑！

---

## Real-World Benchmarks (最低门槛实测：RTX 2060 6GB 80W 笔记本, 32GB DDR4, SATA SSD)

> 以下为 **最极限的 80W 移动端 RTX 2060 6GB** 实测成绩；桌面版 2060 (160W) / 2070 / 2080 / 2080 Ti (11GB) / T4 (16GB) 速度会显著更快。

### 1. Still Image (`1024×1024`, 6-step PDD + 2D Image VAE)
| Mode | Total Time | Breakdown |
| :--- | :---: | :--- |
| 初始未优化（USB 2.0 外置盘 + `text=int8` 冷启动） | 978 s (~16.3 min) | Load 317 s + Encode 633 s + DiT/VAE 24 s |
| **优化后・常驻服务 (`tela serve`) — 全新提示词** | **41.0 s** (**23.8× 提速**) | Encode 28.4 s (SATA 538 MB/s) + DiT 9.9 s + VAE 0.4 s |
| **优化后・常驻服务 (`tela serve`) — 同词换种子抽卡** | **12.1 s** (**~80× 提速**) | Encode 0.0 s (磁盘缓存命中) + DiT 9.9 s + VAE 0.4 s |
| 单次冷启动 CLI（含加载 11.8 GB DiT） | **~76 s** | Load 35.6 s + Render 41.0 s |

### 2. Synchronized Video + 32 kHz Stereo Audio (`640×384`, 24 fps, 124 frames = 5.2 s)
| Mode | DiT (6 steps) | VAE Decode | Render Total | Resident Blocks |
| :--- | :---: | :---: | :---: | :---: |
| 运行时外挂 `branch LoRA` (`pika_h3_flex_fl2va_v1_bf16`) | 146.1 s | 18.3 s | 166.9 s (cached) | 7 / 50 (LoRA 占 1.87 GB 显存) |
| **离线融合 6 步 LoRA (`tela quantize --lora ...:fold`)** | **93.2 s (-36.2%)** | **17.9 s** | **113.9 s (cached) / ~142 s (new prompt)** | **16 / 50** (0 LoRA 显存) |

---

## 如何把生图与生视频速度拉到最快（终极提速指南 / Speed Maximization Playbook）

在 6GB–12GB 老显卡 + 32GB 内存机器上，**90% 的“慢”往往不是显卡算不动，而是磁盘 I/O、显存碎片与重复加载**。按提速收益从高到低排序：

### 1. 存储介质是第一瓶颈：把 `TELA_CACHE` 和常用 INT4 模型放进 SSD（提速 5–20×）
- `--quant text=int4` 首次打包后会在 `TELA_CACHE\text-w4a16\` 生成一个 **14.9 GB** 的 `w4g32` 缓存文件；每次输入**全新提示词**都需要顺序读完这 14.9 GB：
  - USB 2.0 机械盘（~37 MB/s）：编码需 **327 秒**
  - USB 3.1 + UASP 机械盘（~190 MB/s）：编码需 **76 秒**
  - SATA SSD（~540 MB/s）：编码仅需 **28 秒**
  - **PCIe 3.0/4.0 NVMe SSD（3,200+ MB/s）**：编码仅需 **~5–6 秒**（全新提示词生图直接冲进 **16–18 秒**！）
- **实操建议**：至少腾出 **40 GB SSD 空间** 放 `TELA_CACHE`（15 GB）+ 常用 INT4 生图/视频模型（各 11 GB）+ VAE（4 GB）。如果外接移动硬盘，务必核对设备管理器显示 **USB Attached SCSI (UAS)** 且接在 USB 3.0/3.1 线与接口上，千万别掉进 USB 2.0！

### 2. 始终使用常驻服务 `tela serve` + 磁盘 Prompt 缓存（抽卡直降 12 秒）
- 每次重启 CLI 重新加载 11.8 GB DiT 都要白等 35–85 秒。
- 用 `tela serve` 常驻（兼容 OpenAI `POST /v1/images/generations` 和 `POST /v1/videos`）：
  - DiT 模型常驻内存，**0 秒重复加载**；
  - 本移植版新增了 **持久化磁盘 Prompt 缓存（`TELA_CACHE/prompts/`）**，同一个提示词换 `--seed` 抽卡、改分辨率、甚至重启后再用，编码耗时 **< 0.02 秒**，1024×1024 出图仅 **12 秒/张**。

### 3. 务必开启 `--quant text=int4`（省一半读盘 + 0 额外内存）
- 原始 Qwen3-VL INT8 高达 25.3 GB，32GB 内存机器根本无法和 10 GB DiT 同时常驻。
- 本移植版改造了 `--quant text=int4`：**逐层流式打包（仅占 ~280 MB 峰值内存）+ 直接 `mmap` 流式读取**，读盘量减半（25.3 GB → 14.9 GB）且 **不吃系统内存**，画质与 INT8 几乎无肉眼差别。

### 4. 视频必做：把 6 步加速 LoRA 离线融合进 INT4 单文件（视频 DiT 直接快 36%）
- 运行时用 `--lora pika_h3_flex_fl2va_v1_bf16.safetensors:1.0:branch` 会白白吃掉 **1.87 GB 显存**，在 6GB 卡上把常驻层从 `16/50` 压惨到 `7/50`，还容易触发内存无法锁页（`heap_host_pageable`）。
- 强烈建议用 INT8 底模一次性离线融合（在 RTX 2060 上只需 **4.6 分钟**，融合完可删掉 19.5 GB 底模）：
  ```bat
  tela quantize ^
    --in minimax_h3_fl2va_pruned_int8_convrot.safetensors ^
    --lora pika_h3_flex_fl2va_v1_bf16.safetensors:1.0:fold ^
    --format int4 ^
    -o minimax-h3-fl2va-pika6step-int4.safetensors
  ```
- 融合后配合 `--lora none --spark on --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0`，立省 1.9 GB 显存、常驻层翻倍、5.2 秒音画视频 DiT 从 146 秒直降 **93 秒**！

### 5. 跑图/视频前释放内存（≥20 GB 空闲）与桌面显存
- **内存**：32 GB 机器跑视频时建议关掉浏览器/聊天软件等大内存占用程序，保留 **≥20 GB 空闲内存**，可彻底消除 `[tela:perf:warn] heap_host_pageable(x1: low_host_ram)` 警告，解锁全量锁页内存 PCIe DMA 直传。
- **显存**：关闭后台软件的硬件加速，把桌面显存占用压到 300 MB 以内；6GB 卡每省出 200 MB 显存，就能多常驻 1 层 DiT 权重。
- **如果升级到 64 GB 内存**：DiT（10 GB）+ `text=int4`（14.9 GB）可同时全驻内存，哪怕没有 NVMe 固态，全新提示词编码也能压到 **~5 秒内**。

### 6. 系统、驱动与显卡微调（额外白嫖 +10%–15%）
- **NVIDIA 控制面板 → 管理 3D 设置**：
  - `电源管理模式` → **最高性能优先**
  - `CUDA - 系统内存回退策略` → **首选无系统内存回退**（避免爆显存边缘时驱动偷偷回退到慢速内存）
  - `CUDA - 强制 P2 状态` → **关闭**（防止 CUDA 负载下显存降频 -200 MHz）
- **Windows 电源与杀软**：
  - 切换 **高性能 / 卓越性能** 电源方案，关闭 **PCIe 链接状态电源管理（ASPM=Off）** 与 **USB 选择性暂停**；
  - 将 `TELA_MODELS`、`TELA_CACHE` 和 `tela.exe` 目录加入 **Windows Defender 排除项**，避免每次读十几 GB 权重触发实时扫描。
- **移动端 2060（80W）显存带宽解锁**：
  - 许多 80W 笔记本 RTX 2060 显存被出厂锁在 `5501 MHz`（桌面版为 `7000 MHz`），而 INT4/W4A8 强依赖显存带宽。可通过 MSI Afterburner 或 NVAPI 安全拉升显存 **`+500 ~ +700 MHz`**（`5501 → 6101 MHz`），几乎不增功耗却能明显加快 DiT 采样。

### 7. 视频两阶段“先草稿后高清”工作流 + 多镜头分镜
- 构思阶段先用 `--size 512x320` 跑草稿（比 `640×384` 快 ~35%），挑到满意的提示词和种子后，直接切 `640×384`（或 8–24GB 20 系卡可拉更高）出终版——提示词直接命中磁盘缓存，0 秒重编码。
- 做 15 秒以上短片推荐使用内置 `--shots @storyboard.json` 多镜头分镜模式（一次加载模型，自动拼接多段 5 秒镜头与立体声音轨，显存占用恒定且节奏更有电影感）。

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
   - `native/src/models/qwen3vl/{qwen3vl.h,qwen3vl.cpp,qwen3vl_weights.cpp}`: Pack Qwen3-VL layer-by-layer (~280 MB RAM peak) into `TELA_CACHE/text-w4a16/` and stream directly from `os::MappedFile` (`0 GB` extra RAM).
4. **Persistent On-Disk Prompt Embedding Cache**
   - `native/src/engine/codecs.cpp`: Cache pure-text prompt embeddings under `TELA_CACHE/prompts/<sha256>.bin` (keyed by encoder file metadata, `text=int4` mode, prompt, and soundtrack flag; respects `--cache off`).
5. **Windows Quickstart Scripts**
   - `scripts/rtx2060/`: Ready-to-use batch wrappers (`TELA_VRAM_BUDGET=auto` by default for all 6GB–24GB RTX 20-series cards).

---

## Build From Source (Windows + CUDA 12.x + MSVC)

```bat
cmake -S native -B build_sm75 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build_sm75 --parallel
cmake --install build_sm75 --prefix dist
```

---

## License & Credits

- Upstream engine: [sfumato-ai/tela](https://github.com/sfumato-ai/tela) — Sfumato Source-Available Community License v1.0 ([LICENSE](LICENSE)).
- Pretrained model weights (MiniMax-H3, Qwen3-VL, Ostris Image VAE, Pika Flex LoRA) are NOT included in this repository or releases and remain subject to their respective original licenses.
