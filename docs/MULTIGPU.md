# Multi-GPU on tela (RTX 20xx / sm_75 fork)

Two experimental modes for running MiniMax-H3 on two NVLink-connected GPUs.
Both live behind CLI flags, the stock single-GPU path is unchanged.

Test box: 2× RTX 2080 Ti 22 GB (sm_75, Turing), NVLink NV2 (2 links × 25.78 GB/s,
≈47 GB/s measured one-way with `cudaMemcpyPeer`), driver 580.196.

## Modes

| Flag | What it does | Measured (864×480, 124 frames, 4 steps) |
| --- | --- | --- |
| *(none)* | single GPU | **73.5 s** (DiT 63.1 · VAE 10.2) |
| `--stage-split N --stage-device 1` | blocks 0..N-1 on GPU0, N..49 on GPU1, hidden state over NVLink | 70.8 s (**1.04×**) |
| `--token-split 1 --stage-device 1` | both GPUs hold all 50 blocks, half the rows each, QKV halves exchanged per block | WIP |

For reference, the same clip on ComfyUI + Raylight (FSDP2 + Ulysses) on this box:
291.7 s single, 104.9 s dual (2.78×).

## Why block split cannot scale

`--stage-split` runs stage 1, then stage 2, for every denoising step. Step *n+1*
depends on the *complete* output of step *n*, so the two stages can never overlap;
total FLOPs are unchanged and the only gain is that weights are spread over two
memories. Output is bit-identical to single GPU (PSNR = ∞), which makes it a
useful VRAM fallback (e.g. bigger resolutions), not a speed path.

## Token split (sequence parallel)

- Rows of the DiT hidden state are split between ranks: rank0 owns `[0, n/2)`,
  rank1 owns `[n/2, n)`.
- Every block: each rank projects QKV for its own rows, then the two ranks
  exchange the missing halves over NVLink, then attention runs over all rows on
  both ranks (redundantly — attention is ~12% of DiT time on this box).
- Two host threads drive the two devices (one CUDA context per thread); a
  2-party handshake (mutex + condvar) keeps them in lockstep per block.
- At the end of the render the peer's latent rows are copied back to the primary
  before VAE decode. `layout::Layout::engine_row` is a permutation (rows are
  regrouped per segment), so that copy has to map engine rows back to layout rows.

Communication volume: the full QKV of a block is `rows × 3·hidden × 2 B`
(≈2.2 GB at 124 frames), i.e. ≈46 ms per block at 47 GB/s, ~9 s over a whole
124-frame render. Expected end-to-end gain is therefore ~1.3–1.8×, in line with
what Ulysses-based engines report for two GPUs (xDiT mochi: 1.77× on 2×L40).

Status: the pipeline runs end-to-end but the output does not yet match the
single-GPU reference (PSNR 9.8 dB). Active work.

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
