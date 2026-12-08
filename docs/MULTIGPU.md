# Multi-GPU on tela (RTX 20xx / sm_75 fork)

Two experimental modes for running MiniMax-H3 on two NVLink-connected GPUs.
Both live behind CLI flags, the stock single-GPU path is unchanged.

Test box: 2× RTX 2080 Ti 22 GB (sm_75, Turing), NVLink NV2 (2 links × 25.78 GB/s,
≈47 GB/s measured one-way with `cudaMemcpyPeer`), driver 580.196.

## Modes

| Flag | What it does | Measured (864×480, 124 frames, 4 steps) |
| --- | --- | --- |
| *(none)* | single GPU | **74.4 s** (DiT 63.7 · VAE 10.4) |
| `--stage-split N --stage-device 1` | blocks 0..N-1 on GPU0, N..49 on GPU1, hidden state over NVLink | 70.8 s (**1.04×**) |
| `--token-split 1 --stage-device 1` | both GPUs hold all 50 blocks, the video rows are split in half, QKV halves exchanged per block | **50.0 s** (**1.49×**, DiT 1.62×) |

For reference, the same clip on ComfyUI + Raylight (FSDP2 + Ulysses) on this box:
291.7 s single, 104.9 s dual (2.78×).

## Why block split cannot scale

`--stage-split` runs stage 1, then stage 2, for every denoising step. Step *n+1*
depends on the *complete* output of step *n*, so the two stages can never overlap;
total FLOPs are unchanged and the only gain is that weights are spread over two
memories. Output is bit-identical to single GPU (PSNR = ∞), which makes it a
useful VRAM fallback (e.g. bigger resolutions), not a speed path.

## Token split (sequence parallel)

Status: **working and bit-identical to the single-GPU reference** (md5-equal MP4,
PSNR = ∞ / SSIM = 1.0) on 320×192/22 f/2 steps and 864×480/124 f/4 steps.

Final command (same weights/quantisation as the single-GPU baseline plus two flags):

```
cd native/build
TELA_MODELS=/data/ai/video/models TELA_CACHE=/data/ai/video/cache ./tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors \
  --text-encoder qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  --quant dit=w4a8 --quant text=int4 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_fl2va_v1_bf16.safetensors:1.0:branch \
  --spark on --audio generate --vram-budget 24gb \
  --size 864x480 --frames 124 --steps 4 --seed 20261208 \
  --prompt @/data/ai/video/prompt.txt --preview off \
  --token-split 1 --stage-device 1 -o out.mp4
```

How it works:

- **Only the video rows are split.** `layout.segments` locates the `Kind::video`
  segment `[v0, v1)` (engine-row space) and rank0 gets `[v0, split)`, rank1
  `[split, v1)`. Text/cond/audio/ref segments are short and are computed in full
  on both ranks, so the QKV buffer is complete without segment-aware attention
  tricks (the xDiT sequence-parallel choice). Each rank therefore owns at most
  two row intervals: a prefix `[0, …)` and a suffix `[…, n)`.
- **The split is snapped to a multiple of 128** (the w4a8 GEMM row tile,
  `TELA_SPLIT_ALIGN_ROWS` overrides, `0` disables). With a misaligned boundary
  (e.g. 8057) every rank starts its partial M-tile at a different row phase and
  a handful of bf16 ulp differences appear; the int8 activation quantiser then
  flips their LSBs and by the next block the whole tensor diverges (measured
  PSNR 22 dB, first difference: 11 elements in 2 rows at block 43). Snapping to
  128 keeps every GEMM tile on the same row boundary as a single-GPU pass and
  the result is bitwise identical.
- **Per block:** both ranks project QKV for their own intervals, a 2-party
  handshake (mutex + condvar) signals the halves are ready, each rank
  `cudaMemcpyPeerAsync`s only the peer's *video half* of QKV over NVLink
  (issued on a stream of the source device, waited by the destination stream),
  then attention runs over all rows redundantly on both ranks. Out-projection
  and MLP are computed only for the owned intervals. A third handshake at the
  end of the block (after a stream sync) prevents the next block's QKV write
  from overtaking the peer's attention read of `qkv_shared`.
- **End of render:** the peer's video latent half is merged into the primary
  with a small kernel (`embed::merge_video_rows`). Video latents are planar
  `[c][frame][y][x]` while layout rows are patch-major `(frame, py, px)`, so
  this is a per-element gather, not a memcpy; the host-side latents that feed
  the VAE are refreshed after the merge (the engine used to decode the
  pre-merge, half-stale buffer).
- The engine renders `stage2` on its own thread. `evaluate_with_capture` must
  **not** also spawn its internal peer thread in token-split mode
  (`Model::peer_render_external`): doing both drives the same peer model from
  two host threads, double-counting the block handshakes and racing on
  `qkv_shared` (this was the original "runs but output is garbage" bug).

Measured (same seed/params, 2× RTX 2080 Ti, NVLink):

| size | single | token split | speedup | output |
| --- | --- | --- | --- | --- |
| 320×192, 22 f, 2 steps | 2.39 s (DiT 1.47 · VAE 0.77) | 2.60 s (DiT 1.68 · VAE 0.77) | 0.92× (slower) | md5-equal, PSNR ∞ |
| 864×480, 124 f, 4 steps | 74.4 s (DiT 63.7 · VAE 10.4) | 50.0 s (DiT 39.4 · VAE 10.3) | **1.49×** (DiT 1.62×) | md5-equal, PSNR ∞ |

Small clips regress because each rank still pays the full weight load and the
redundant attention (and VAE decode stays on one GPU); the cross-over is around
a few thousand video tokens, matching the ComfyUI/Raylight experience
(1.36× hot at 22 frames, 2.78× at 124 frames).

Communication volume per block is now `video_rows × 3·hidden × 2 B` (~0.9 GB at
124 frames instead of 2.2 GB), ≈19 ms at 47 GB/s. Attention is still duplicated
(~12 % of DiT time); splitting heads Ulysses-style is the next step if needed.

## Engine fixes needed for any multi-device use

These are independent of the mode and worth upstreaming on their own:

1. `kernels/linear/blas.cpp` — the cuBLASLt handle was a process-wide singleton,
   created on whichever device was current first. Kernels on the second device
   then faulted. Now one handle per device.
2. `engine/engine.cpp` — `stage2`'s `model::prepare`, `attach_branches` and the
   cross-device `cudaEvent` creations must run with the peer device current,
   otherwise the peer's arena, LoRA factors and events land on device 0.
3. `models/h3/dit.cpp` — `evaluate_with_capture` switches `cudaSetDevice` around
   the peer stage; a peer-to-peer copy must be issued on a stream of the **source**
   device (per the CUDA multi-GPU docs), then waited on by the destination stream.
4. `models/qwen3vl/qwen3vl.cpp` — the `qwen3vl_*_int4` checkpoints store
   `model.embed_tokens.weight` as I8 with a per-row F32 scale; the loader only
   accepted BF16. It now dequantises on read. (Not multi-GPU specific, but needed
   to use the 14.7 GB int4 text encoder instead of the 27 GB int8 one.)

## Weight notes

- The sm_75 path needs `--quant dit=w4a8 --quant text=int4 --quant vae-video-dec=int8`
  and a `:branch` LoRA suffix (`:fold` is rejected on a pre-quantised W4A4 checkpoint).
- `--quant text=int4` packs the 27 GB int8 text encoder into a 14.9 GB w4g32 cache
  on first use (~52 s on this box, then it is a disk-cache hit).
- A prompt cache is written as well; a repeated prompt encodes in ~1 ms.
