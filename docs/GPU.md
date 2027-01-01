# GPU Inference — dotLLM

## Overview

dotLLM supports GPU-accelerated inference on NVIDIA GPUs via the CUDA backend (`DotLLM.Cuda`). All transformer operations — embedding lookup, attention, FFN, normalization — execute entirely on the GPU with FP16 precision. The CPU is only involved for tokenization, sampling, and orchestrating kernel launches.

GPU inference targets **10–50× prefill speedup** and **3–10× decode speedup** over the CPU backend.

See [CUDA.md](CUDA.md) for the low-level architecture: PTX loading, P/Invoke declarations, kernel conventions, and build system.

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│  C# Orchestration (DotLLM.Cuda)                                    │
│  CudaTransformerModel.Forward()                                    │
│  ├── CudaKernels.LaunchXxx()  ──► cuLaunchKernel (PTX kernels)    │
│  ├── CudaGemm.GemmF16()      ──► cublasHgemm (cuBLAS)            │
│  └── cuMemcpyDtoD/HtoD/DtoH  ──► CUDA Driver API                 │
├────────────────────────────────────────────────────────────────────┤
│  NVIDIA System Libraries (installed with driver / CUDA Toolkit)    │
│  ├── libcuda.so / nvcuda.dll    — CUDA Driver API                 │
│  └── libcublas.so / cublas64_*.dll — cuBLAS                       │
├────────────────────────────────────────────────────────────────────┤
│  GPU Hardware                                                       │
│  ├── Tensor Cores (FP16 GEMM)                                     │
│  ├── CUDA Cores (custom kernels)                                   │
│  └── HBM / GDDR (device memory for weights + KV-cache + scratch)  │
└────────────────────────────────────────────────────────────────────┘
```

### Key Components

| Component | File | Purpose |
|-----------|------|---------|
| `CudaTransformerModel` | `CudaTransformerModel.cs` | GPU forward pass implementing `IModel` |
| `CudaWeights` | `CudaWeights.cs` | Weight upload from GGUF mmap to GPU |
| `CudaForwardState` | `CudaForwardState.cs` | GPU scratch buffer management |
| `CudaKvCache` | `CudaKvCache.cs` | GPU-resident FP16 KV-cache |
| `CudaQuantizedKvCache` | `CudaQuantizedKvCache.cs` | GPU quantized KV-cache (Q8_0/Q4_0 + FP16 window) |
| `CudaKernels` | `CudaKernels.cs` | PTX module loading + typed kernel launch |
| `CudaGemm` | `CudaGemm.cs` | cuBLAS FP16 GEMM/GEMV wrappers |
| `CudaModule` | `CudaModule.cs` | PTX file loading via `cuModuleLoadData` |

### Relationship to CPU Path

Both `TransformerModel` (CPU) and `CudaTransformerModel` (GPU) implement `IModel`. The `TextGenerator` is backend-agnostic — it calls `model.Forward()` regardless of which backend produced the logits.

The CPU and GPU forward passes are **separate implementations** because:
- CPU uses fused ops, 4-row-group (R4) kernels over the memory-mapped weights (no repacked copy, #1156), pre-quantized input reuse, `ComputeThreadPool` dispatch
- GPU uses cuBLAS FP16 GEMM, PTX kernel launches, device memory, CUDA streams
- A shared kernel abstraction would lose CPU-specific optimizations

## Weight Loading Pipeline

Quantized weights are stored **once** on GPU in their original quantized format. No persistent FP16 copies. Dequantization to FP16 happens on-the-fly into a reusable scratch buffer before each cuBLAS call (see [Weight Strategy](#weight-strategy-on-the-fly-dequantization)).

```
GGUF file (mmap'd on host)
  │
  ├── Quantized weight bytes (Q8_0, Q4_K, Q5_K, Q6_K)
  │     │
  │     └── cuMemcpyHtoD ──► quantized bytes on GPU (single copy)
  │         Prefill: dequant_xxx_f16 kernel → scratch buffer → cuBLAS GEMM
  │         Decode:  quantized GEMV kernel (operates directly, no dequant)
  │
  ├── FP16/F32 weight bytes
  │     │
  │     └── cuMemcpyHtoD ──► FP16 on GPU (single copy, used directly by cuBLAS)
  │
  ├── Norm weights (float[] on CPU)
  │     │
  │     └── upload F32 → convert_f32_to_f16 kernel → FP16 on GPU
  │
  └── Token embeddings (quantized)
        │
        └── cuMemcpyHtoD ──► kept in original format on GPU
            (embedding lookup kernel handles per-row dequant)
```

**Why dequantize on GPU?** Sending smaller quantized data over PCIe and dequantizing on-device is faster than dequantizing on CPU and sending larger FP16 data. GPU dequantization of a full Q4_K layer takes microseconds with massive parallelism.

### Direct-to-device host streaming (transient RAM peak)

For sources that materialize **owned host scratch** — the safetensors bf16/f16 → F32 upcasts and BitNet I2_S ternary-packed buffers (GGUF projections are zero-copy mmap views and own nothing) — the upload path frees each host buffer **as soon as its synchronous `cuMemcpyHtoD_v2` completes**, rather than holding the entire host `TransformerWeights` resident until the whole model is uploaded. This roughly halves the transient CPU-RAM peak, which otherwise held the host copy and the device copy of every weight simultaneously.

- The per-tensor free is driven by an `onHostTensorUploaded` hook threaded into `CudaWeights.LoadFromGguf`, invoked for each per-layer Q/K/V/O and dense Gate/Up/Down host pointer after its copy. `TransformerWeights.TryReleaseOwnedHostAllocation` frees only *owned* allocations and ignores mmap views (never freed).
- **Memory-safety:** `cuMemcpyHtoD_v2` blocks the host until the transfer finishes; the on-device dequant kernels queued on the stream read the uploaded device buffers only, never the host pointer — so the buffer is safe to free before the final `cuStreamSynchronize`. Each owned buffer is read exactly once in its block.
- **Disabled when host weights are retained for CPU-side compute:** the high-precision I-quant forward and the Gemma-4 host LM head keep `_cpuWeights` alive, so streaming is turned off up front (`WillRetainHostWeights`, a conservative superset of the retain decision). Hybrid/pipeline splits also retain the host bundle and do not stream.
- **Vulkan does not apply this.** The Vulkan backend deliberately retains the full host `TransformerWeights` for the model's lifetime (host-side embedding lookup, per-layer norm reads, self-conditioning, Gemma-4 scales), and its upload path can *zero-copy import* an owned host buffer directly into a device buffer (`VK_EXT_external_memory_host`, opt-in — see [Unified-Memory Zero-Copy Weight Upload](#unified-memory-zero-copy-weight-upload-vulkan-uma-apus)) — freeing such a buffer would be a use-after-free. Applying the CUDA-style per-tensor free there would require a larger redesign (device-side embedding + threading the import-vs-staging decision back to the caller).

### VRAM Estimation

| Component | Formula | Example (Llama 3.2 1B, Q8_0) | Example (Llama 3 8B, Q4_K_M) |
|-----------|---------|-------------------------------|-------------------------------|
| Weights (quantized) | `quantized model size` | ~1.1 GB | ~4.9 GB |
| Dequant scratch | `max(numHeads×headDim, intermediateSize) × hiddenSize × 2` | ~32 MB | ~128 MB |
| KV-cache (FP16) | `2 × layers × kvHeads × headDim × maxSeq × 2` | ~16 MB | ~512 MB |
| Activation buffers | `~seqLen × hiddenSize × 10 × 2` | ~1 MB | ~10 MB |
| **Total** | | **~1.15 GB** | **~5.5 GB** |

### Model Fit Table

| VRAM | Max Model (Q8_0) | Max Model (Q4_K_M) | Recommended |
|------|-------------------|---------------------|-------------|
| 2 GB | ~1B params | ~2B params | SmolLM-135M, Llama-3.2-1B |
| 4 GB | ~3B params | ~5B params | Llama-3.2-3B, Phi-3-mini |
| 8 GB | ~6B params | ~12B params | Llama-3.1-8B (Q4_K), Mistral-7B |
| 12 GB | ~10B params | ~18B params | Llama-3.1-8B (Q8_0) |
| 24 GB | ~20B params | ~35B params | Mistral-22B, Llama-3.3-70B (Q4_K, partial) |

## Forward Pass

The GPU forward pass mirrors the CPU path in `TransformerModel.Forward()` but all operations execute on GPU. It branches on `seqLen` for projections:

```
1. Upload tokenIds + positions ──► cuMemcpyHtoD (small H2D)
2. EmbeddingLookup kernel ──► HiddenState [seqLen, hiddenSize] FP16
3. Layer 0 setup: copy hidden→residual, RmsNorm→NormOutput

4. For each transformer layer:
   ── Attention Block ──
   a. Q/K/V projections:
      Prefill (seqLen > 1): dequant → scratch → cublasHgemm
      Decode  (seqLen = 1): quantized GEMV (direct, no dequant)
   b. BiasAdd kernel (if biases)
   c. PerHeadRmsNorm kernel (if QK-norms, Qwen3)
   d. RoPE kernel (in-place on Q, K)
   e. KV-cache update (cuMemcpyDtoD per position)
   f. Attention kernel (scaled dot-product, causal mask, GQA)
   g. O projection (same prefill/decode dispatch as Q/K/V)
   ── Fused: attention residual + FFN norm ──
   h. FusedAddRmsNorm: residual += attnOutput (FP32), NormOutput = rmsnorm(residual)
   ── FFN Block ──
   i. Gate/Up projections (prefill/decode dispatch)
   j. SwiGLU kernel
   k. Down projection
   ── Fused: FFN residual + next attention norm ──
   l. FusedAddRmsNorm (or plain Add for last layer)

5. Final RmsNorm kernel (last token only)
6. LM head projection → FP16 logits
7. ConvertF16ToF32 kernel → FP32 logits
8. cuStreamSynchronize ── single host sync point
9. cuMemcpyDtoH ── logits (FP32) to CPU
10. Return UnmanagedTensor to sampling pipeline
```

### Why FP16?

- cuBLAS FP16 GEMM uses Tensor Cores (Volta+) → ~2× throughput vs FP32
- FP16 activations = half the memory bandwidth → faster decode (bandwidth-bound)
- On pre-Volta GPUs (Pascal): cuBLAS FP16 GEMM falls back to CUDA cores at ~FP32 speed — still correct, just no Tensor Core speedup
- Numerical difference vs CPU (FP32) is minimal: top-k token predictions match

### Synchronization Model

A single CUDA stream executes all operations sequentially on the GPU. **No host–device synchronization occurs during the forward pass** — all kernel launches and cuBLAS calls are asynchronous. The only sync point is `cuStreamSynchronize` before the final logits D2H copy. This minimizes PCIe roundtrips and CPU overhead.

For eligible BitNet single-token decode on the plain CUDA KV-cache, dotLLM captures the decode launch sequence as a CUDA graph and replays it by default. This removes most CPU-side per-token launch dispatch overhead after the first captured token. Set `DOTLLM_CUDA_GRAPH=0` to disable graph replay when debugging or comparing against the raw launch path.

### Prefill tiling (issue #494)

A prefill forward's working set scales with the number of tokens submitted in one call: the F32
activation buffers (`S × intermediate × 4 B` — 285 MB each at S=4096 on Bonsai 2 27B), the
per-projection F16 dequant scratch, the cuBLAS workspace, and the F16 KV plus its F32 staging. A
single 4096-token call on a 12 GB RTX 3060 therefore pinned VRAM at 12,035 / 12,288 MiB and
thrashed, while p=1024 was comfortable.

`CudaQwen3HybridDenseTransformerModel` now tiles a long prefill over tokens by default (1024 per
tile), so peak VRAM is bounded by the tile rather than by the prompt. Tile `t` attends to the keys
and values tiles `0..t-1` already committed to the KV-cache, and the GDN state advances
sequentially — the same argument that makes the engine-level `--prefill-chunk-size` (llama.cpp's
`-ub`) correct. The backend-level tiling exists in addition because the engine knob is off by
default and does not cover `bench`, which submits the whole prompt in one `Forward`.

- `DOTLLM_CUDA_PREFILL_CHUNK=<n>` overrides the tile size; `0` restores the single call.
- Tiling is off when there is no KV-cache, when the caller wants a logits row per position, when an
  MTP state is capturing, and under `ForwardWithRecurrentSnapshots` — see `ForwardCore`'s remarks.
- Output is **not** bit-identical to the single call: each layer's GEMMs run with a different M per
  tile and cuBLAS picks algorithms per M. The drift is the usual accumulation-order kind and is
  bounded by the standard CUDA fixture-parity tolerance (abs 1e-4 + rel 1e-3).

### Dense CUDA serve: chunked prefill by default (issue #1862)

`dotllm serve` on the dense CUDA host (`CudaTransformerModel`) prefills in chunks when `--prefill-chunk-size` is
not given, on the non-paged cache: 1,024 tokens on f16, and 2,048 on q8_0 / q4_0 since #1850
(`ServerStartup.ResolvePrefillChunk`). Any explicit value wins, and `--prefill-chunk-size 0` restores one pass. `run`,
`chat`, the paged pool, and the CPU, Vulkan and HIP backends are unchanged. On q8_0 / q4_0 every chunk runs the
tensor-core in-place `attention_flash_mma_prefill_kvq` at its position offset; G3 never runs over a quantized cache, so the
fit charges no score plane for it, and the chunk is a pure speed / window trade (TwIL-8B, RTX 3060, q8_0, 8,407-token
cold prompt, 2 reps; #1875):

| q8_0 chunk | prefill tok/s | served window |
|---|---|---|
| one pass | 1,674-1,693 | 25,600 |
| 1024 | 1,325-1,341 | 67,584 |
| **2048 (default)** | 1,508-1,533 | **65,536** |
| 4096 | 1,501-1,511 | 62,464 |

q4_0 serves 30,720 one pass and about 128,000 chunked (a 117,672-token prompt ran with no spill). Greedy text at every
chunk size matches the chunked f16 text; it differs from one pass a dozen tokens in, as f16's does.

Why it pays:

- **Window.** An unchunked prefill grows the forward scratch with the prompt, about as much per token as f16
  KV, so the context fit charges it per token. Chunked, it is a fixed cost. TwIL-8B on the RTX 3060 serves
  17,408 tokens unchunked (304.5 KiB/token) and 32,768 chunked (160 KiB/token plus 526 MiB fixed).
- **Prefill.** Since #1923, an f16-KV prefill of 16+ rows on head_dim 64 / 128 (GQA group up to 8) runs the
  F16 entry of the fused tensor-core kernel `attention_flash_mma_prefill_kvq`, cold or at an offset (a later
  chunk, a prefix-reuse suffix), with no score plane (G-flash keeps the hd64 square prefills it serves;
  `DOTLLM_CUDA_F16_FLASH_PREFILL=0` restores the paths below). On those models the fit charges no G3 plane.
  Other shapes keep G3: a long cold prompt's square plane (heads x s^2 x 6 B) does not fit, so unchunked it
  runs `attention_f16`; chunked, the first chunk's plane is 192 MiB at 32 heads, inside the 384 MiB plane the
  fit charges, and later chunks run G3's offset path (#1847), bounded to the same plane.
- **Cancellation.** The engine checks it between chunks, so a client disconnect stops a long prefill.

Where G3 still serves the model, a chunk larger than about 1,448 tokens (at 32 heads) needs a square plane above the retained one. The fit then
charges that plane as fixed bytes (`CudaTransformerModel.G3PlaneChargeBytes`), so G3 still runs at a full
window, at the cost of window size.

TwIL-8B Q4_K_M cold prefill, framework RTX 3060 eGPU (x4 link), `run --json`, 2 reps (r1 / r2). These are
**functional-only** numbers from a contended laptop, not benchmarks:

| chunk | 2,693 tokens | 8,392 tokens | served window (`serve --no-paged`) |
|---|---|---|---|
| unchunked | 810 / 800 | 59 / 59 (G3 declined, `attention_f16`) | 17,408 |
| 512 | 733 / 825 | 723 / 724 | |
| **1024 (default)** | 933 / 749 | 808 / 820 | **32,768** |
| 2048 | 920 / 950 (re-run; r2 was refused admission once) | 913 / 915 | 29,696 |
| 4096 | 860 / 776 | 912 / 925 | |

q8_0 KV at 8,392 tokens (before #1850's in-place read): 51 / 51 unchunked (G3 declined) and 54 / 55 at 1,024,
because the quantized cache had no offset path (#1846). Greedy text was identical across every chunk size in the table, per prompt and
per KV type (32 tokens). A 31,548-token prompt on the 32,768 window completed with no spill and flat shared
GPU memory. Its prefill ran at 227 tok/s: the offset path's query-row chunks shrink as the cached history grows.

## cuBLAS GEMM/GEMV

cuBLAS provides the most compute-intensive operations:

- **Prefill** (seqLen > 1): `cublasHgemm` — FP16 matrix multiply with Tensor Core acceleration. Compute-bound. Tensor Cores activate automatically when dimensions are multiples of 8.
- **Decode** (seqLen = 1): Custom quantized GEMV kernels — operate directly on quantized weights. Memory-bandwidth-bound.

**Row-major convention**: cuBLAS is natively column-major. To compute `C = A × B` (row-major), we swap operands: `cublasHgemm(B, A) → C`. This is a well-proven trick used by llama.cpp, vLLM, and every CUDA inference engine.

See `CudaGemm.cs` for the implementation.

## Custom Kernels

All custom kernels are compiled to PTX via `nvcc -ptx` and loaded at runtime. See [CUDA.md](CUDA.md) for the kernel catalog, PTX conventions, and build instructions.

| Kernel | Purpose | Block Size | Grid Size |
|--------|---------|------------|-----------|
| `rmsnorm_f16` | RMS normalization | 256 | rows |
| `fused_add_rmsnorm_f16` | Residual add + RMS norm (FP32 add, avoids truncation) | 256 | rows |
| `rope_f16` | Rotary position embedding | 256 | dim pairs |
| `swiglu_f16` | Fused SiLU(gate) × up | 256 | ceil(n/256) |
| `add_f16` | Element-wise addition | 256 | ceil(n/256) |
| `embedding_lookup_*` | Token embedding (F32/F16/Q8_0) | 256 | seqLen |
| `attention_f16` | Scaled dot-product attention | 256 | heads × seqQ |
| `bias_add_f16` | Add bias per token | 256 | ceil(n/256) |
| `per_head_rmsnorm_f16` | QK-norm (Qwen3) | 256 | heads × seqLen |
| `quantized_gemv_*` | Quantized GEMV (Q8_0, Q4_K, Q6_K) | 256 | outputDim |
| `dequant_*_f16` | Dequantize to FP16 (for prefill scratch) | 256 | blocks |
| `convert_*` | FP16↔FP32 conversion | 256 | ceil(n/256) |

## GPU KV-Cache

FP16 device-resident, pre-allocated per layer.

- **Layout**: `[maxSeqLen, numKvHeads × headDim]` per layer, FP16 (2 bytes per element)
- **Update**: `cuMemcpyDtoD` — copy new K/V rows from scratch buffers to cache positions
- **Memory**: `2 × numLayers × numKvHeads × headDim × maxSeqLen × 2` bytes

See [KV_CACHE.md](KV_CACHE.md) for general KV-cache design (KV-cache quantization is implemented; paged attention and prefix caching are future steps).

## Quantization on GPU

Supported GGUF quantization formats for GPU inference:

| Format | Embedding | Dequant→FP16 | Quantized GEMV | MMQ (dp4a) | MMVQ-large + pre-Q8_1 | Notes |
|--------|-----------|--------------|----------------|-----------|---------------------|-------|
| F32 | Yes | Yes | — | — | — | Converted to FP16 on upload |
| F16 | Yes | — | — | — | — | Direct upload, used by cuBLAS directly |
| Q8_0 | Yes | Yes | Yes | — | — | Best quality quantized format |
| Q4_0 | No | Yes | No | — | — | Dequant-only (no custom GEMV kernel) |
| Q5_0 | No | Yes | No | — | — | Dequant-only (no custom GEMV kernel) |
| Q4_K | **Yes (per-row)** | Yes | Yes | Yes | Yes (k≥1024) | Good quality-to-size ratio |
| Q5_K | **Yes (per-row)** | Yes | Yes | Yes | Yes (k≥1024) | |
| Q6_K | **Yes (per-row)** | Yes | Yes | Yes | Yes (k≥1024) | High quality, larger than Q4_K |

**Decode dispatch** (per call, picked by `LaunchQuantizedGemvMmq`):
- **k ≥ 1024 + Q4_K/Q5_K/Q6_K**: MMVQ-large + pre-Q8_1 (1 row/block × 128 threads, dp4a, input pre-quantized once per fused-GEMV-input). Hits ~33 tok/s on Qwen3-8B Q4_K_M (inside llama.cpp's reported 25-42 range).
- **k < 1024 + Q4_K/Q5_K/Q6_K**: MMQ-4-rows (4 rows/block × 256 threads, dp4a, on-the-fly Stage 1 quant). Right for SmolLM-class.
- **Q8_0**: legacy FP-fmuladd GEMV (no MMQ variant).
- **Other formats (Q4_0, Q5_0)**: dequant→FP16 scratch + cuBLAS GEMV.

**Embedding** uses per-row K-quant lookup kernels for Q4_K/Q5_K/Q6_K (llama.cpp `get_rows_q*_K` pattern) — keeps the embedding table quantized in VRAM and dequantizes only the looked-up rows at forward time. Saves ~1.16 GiB on Qwen3-8B vocab×hidden vs the bulk-dequant path.

**Prefill** always dequantizes into a scratch buffer before calling cuBLAS HGEMM. The scratch holds one projection at a time and is reused across all projections.

See [QUANTIZATION.md](QUANTIZATION.md) for block layouts.

## Weight Strategy: Quantized + on-demand dequant

### Problem (historical)

Storing quantized weights provides compression (e.g., Q4_K is ~4.5 bits/param), but cuBLAS GEMM for prefill requires FP16 input. A naive approach stores both the quantized copy (for decode GEMV) and a permanent FP16 copy (for cuBLAS). This would **double** VRAM usage, negating the benefit of quantization:

| Model | Quantized only | Quantized + FP16 copy | Overhead |
|-------|---------------|----------------------|----------|
| Llama-3.2-1B Q8_0 | 1.1 GB | 3.3 GB | +200% |
| Llama-3.1-8B Q4_K_M | 4.9 GB | 21 GB | +330% |

### Current state — only-quantized + scratch + dedup

dotLLM today stores **only the quantized copy** for formats with a custom GEMV (Q8_0/Q4_K/Q5_K/Q6_K) and uses a single per-projection FP16 scratch for prefill HGEMM. Plus: the fused QkvPacked / GateUpPacked buffers are now the *source of truth* — per-tensor `qQuant`/`kQuant`/etc. pointers slice into them rather than allocating duplicates (saves ~2.5 GiB on Qwen3-8B). Net VRAM at load on Qwen3-8B Q4_K_M: ~5.3 GiB (was OOMing on a 12 GB RTX 3060 before the dedup).

### Industry Approaches

Three strategies exist in the ecosystem:

1. **Fused dequant-in-register (vLLM/Marlin)**: Custom CUDA kernels dequantize INT4→FP16 inside registers using bit-manipulation tricks, feeding directly into Tensor Core `mma` instructions. Dequantized values never touch VRAM. Near-ideal 4× speedup for INT4. *Extremely complex to implement — hand-tuned per quant format, requires Ampere+.*

2. **Fused quantized matmul (llama.cpp MMQ)**: Both operands stay quantized — weights in their original format, activations quantized to Q8_1 on-the-fly. Integer dot-product with scale factors. No FP16 anywhere. *Custom kernel per quant format pair, can't leverage Tensor Cores.*

3. **Temporary dequant buffer (llama.cpp cuBLAS path)**: Dequantize one projection at a time into a reusable scratch buffer, then call standard cuBLAS HGEMM. Scratch is returned to pool after each call. *Simple implementation, leverages cuBLAS Tensor Cores, small fixed VRAM overhead.*

### Our Choice: Approach 3

dotLLM uses the **temporary dequant buffer** approach because:
- All building blocks already exist (dequant PTX kernels + cuBLAS HGEMM wrappers)
- VRAM = quantized weights + one scratch buffer (~32 MB for 1B model)
- cuBLAS provides Tensor Core acceleration on Volta+ GPUs
- Decode path uses custom quantized GEMV (no dequant needed for Q8_0/Q4_K/Q6_K)
- Future: fused quantized GEMM kernels (approach 1 or 2) can replace the prefill path without changing the weight storage strategy

## Attention on GPU

The baseline GPU attention kernel (the first CUDA implementation, still the fallback for unsupported shapes) is **naive** (not flash attention); flash/tiled kernels now exist on the main paths (CUDA `attention_flash_mma*` including paged/KV-quantized decode splits, Vulkan coopmat flash prefill and split-KV decode below):
- One thread block per (query_token, query_head) pair
- Computes full QK^T score vector, applies causal mask + optional sliding window, softmax, weighted V sum
- GQA support: KV head broadcast via `group_size = num_heads / num_kv_heads`
- FP16 data, FP32 accumulation for numerical stability
- Shared memory for scores + output accumulator

See [ATTENTION.md](ATTENTION.md) for mechanism details. Flash attention (tiled, O(N) memory) is implemented on CUDA (`native/kernels/attention_flash_mma*.cu`) and Vulkan (see the next section and the Flint section).

### Vulkan dense-prefill GEMM selection: one table for the dense and hybrid-dense hosts (#1149)

`VulkanDensePrefillGemmPolicy` holds the prefill (`seqLen > 1`) kernel crossovers the dense host
(`VulkanTransformerModel`) measured, and `VulkanQwen3HybridDenseTransformerModel.RecordMatmul` now selects
from the same table instead of its own "coopmat if present, else the scalar F32 GEMM" rule. Before #1149 the
hybrid host had no dp4a MMQ at all: IQ4_NL prefill ran on the scalar GEMM on every device (Tev1-4B IQ4_NL
63 tok/s on the 8060S) and every K-quant did so on devices without wave64 cooperative matrices (Arc:
Tev1-4B Q4_K_M 3.7 tok/s).

| format | rows `n` | kernel |
|---|---|---|
| Q3_K / Q4_K / Q5_K / Q6_K | `n < 128` (`DOTLLM_VULKAN_Q4K_COOPMAT_MIN_TOKENS`) | dp4a MMQ on Q8_1 rows |
| Q3_K / Q4_K / Q5_K / Q6_K | `n >= 128` | f16 coopmat GEMM (F32 activations) |
| IQ4_XS | `n < 256` / `n >= 256` | MMQ / coopmat (#600) |
| Q2_K | any | coopmat (#596); MMQ only without coopmat |
| IQ4_NL | any | MMQ (no coopmat GEMM exists) |
| Q8_0 | any | hybrid host: coopmat first (#1150 open); dense host: MMQ first |
| any | device without integer dot | coopmat where it exists, else the scalar GEMM |

Order inside the hybrid host's `RecordMatmul`: small-row multi-column GEMVs (2..16 rows) → int8-coopmat
MMQ (`DOTLLM_VK_MMQ_CM1_DENSE=1`, opt-in) → **this table's MMQ arm** → IQ1/2/3 F16-scratch arm → the
per-format switch (coopmat / scalar). The MMQ kernels are created under the dense host's gate
(`device.HasIntegerDotProduct`, `DOTLLM_VULKAN_DISABLE_MMQ`) plus `DOTLLM_VK_HYBRID_PREFILL_MMQ=0` as the
A/B opt-out that restores the pre-#1149 dispatch. The Q8_1 activation rows reuse the int8-coopmat scratch
(`Cm1Xq`/`Cm1Xds`, sized for the widest GEMM input), so the extra device memory is
`seqLen * maxK * (1 + 8/32)` bytes and no weight is widened: the loader's keep-packed arms are unchanged.
Census names: `matmul_<fmt>_mmq` (this arm), `matmul_<fmt>_mmq_cm1` (int8 coopmat), `matmul_<fmt>_gemm`
(coopmat or scalar, as before). Test hooks: `MmqPrefillDispatchCount`, `PrefillGemmPathFor(qt, k, n)`.

### Q4_K decode GEMV on Intel: K16 is the default (#2471)

On Intel Vulkan devices (vendor `0x8086`) the Q4_K decode GEMV is `matmul_q4_k_mmvq_k16.spv` (16 weights per lane, four 16-byte loads) by default.
Measured on the Meteor Lake Arc iGPU (driver 101.9033): Glimmer decode 2.2-2.4 -> 3.3-3.75 tok/s with greedy text identical on 5 prompts; Qwen4-35B-A3B
decode is unchanged. AMD and NVIDIA keep the 8-per-lane `matmul_q4_k_mmvq.spv` (AMD's default is the F32-in GEMV, #801). `DOTLLM_VULKAN_Q4K_MMVQ_K16=1|0`
overrides in both directions. The model load log names the chosen kernel: `[vulkan] Q4_K decode GEMV: ...`.

The K16 shader reduces with `subgroupAdd` + `subgroupElect` over a 32-lane workgroup, so it is correct only when one subgroup spans the workgroup. It is
pinned to wave32 via required-subgroup-size; if the pin is unavailable the loader logs a warning and uses the 8-per-lane kernel instead. All the 32-lane
single-subgroup GEMVs share the assumption, so `DOTLLM_VULKAN_DISABLE_WAVE32=1` is ignored (logged) on variable-width devices (Intel Arc, subgroup 8..32,
`Wave32SubgroupControl.UnpinnedSubgroupCoversWorkgroup`) and honoured on AMD/NVIDIA (#2468). The two-level reductions (rmsnorm, attention sg/split-KV, QSA)
read their cross-subgroup partials with a strided loop, so they are correct at any subgroup width (4..64).

### Q4_K dp4a prefill GEMM on Intel: the l128 form is the default (#2480)

On Intel Vulkan devices the dp4a Q4_K prefill GEMM is `matmul_q4_k_mmq_l128.spv`: llama.cpp's `mul_mmq` layout (128 threads x 32 outputs,
nibbles kept packed in shared memory, one fp16x2 weight-scale pair and one f32 activation pair per 32-element block, 4 blocks per barrier
pair) with rolled loops and the #545 two-level accumulation. AMD and NVIDIA keep `matmul_q4_k_mmq.spv` (256 threads x 16 outputs). `DOTLLM_VULKAN_Q4K_MMQ_L128=1|0` overrides in both
directions; `DOTLLM_VULKAN_Q4K_MMQ_SHADER=<name>` forces any shader with the same bindings (bench arms, mutants). The load log names the choice:
`[vulkan] Q4_K dp4a prefill GEMM: ...`.

Measured on the Meteor Lake Arc (driver 101.9033, no coopmat): Glimmer 30B pp512 14.4-14.7 -> 29.9-31.4 tok/s (llama.cpp b13665: 35-36, other session); KL vs the
llama.cpp CPU oracle 2.02e-3 -> 1.94e-3; greedy text deterministic, and it departs from the old kernel at one three-way
near-tie where the CPU backend picks a third token. Per GEMM at n=512: 201 -> 76 ms (m=19968, k=6656), 206 -> 88 ms (m=6656, k=19968).
Qwen4-35B-A3B (UD-Q4_K_M) pp512 is unchanged by #2480, as expected: it has no dense Q4_K tensor (dense projections are Q8_0) and its Q4_K experts run the
grouped `moe_grouped_matmul_*_mmq` shaders, which take the same layout in #2486 (next section). The hybrid host logs its choice as `[vulkan] Q4_K dp4a prefill GEMM (dense): ...`.

What decided it (`Bench2480Q4KMmqFormTests`, `DOTLLM_2480_BENCH=1`: one process, order-rotated passes, `vkGetPipelineExecutableStatisticsKHR`
per arm; the Intel compiler builds every arm at SIMD8):
- **Dot instruction: not the lever.** `OpSDotAccSat` vs `OpSDot` is within noise on both layouts (the saturating form is accelerated on this driver).
- **Layout: the lever.** At matched spill the llama layout is 2.4x the shipping layout (pre-#545 one-level arm: 608 B scratch, 181 ms; l128: 544 B,
  76 ms at m=19968, k=6656). The spec-constant arm (llama.cpp's own compile form) reaches 0 scratch and is no faster than l128.
- **Compile form: can erase the layout's win.** The same layout with `[[unroll]]` on literal bounds is fully unrolled by spirv-opt, spills ~10 KB and
  runs 0.6x of shipping (`matmul_q4_k_mmq_l128_unrolled`, kept as the red arm). Pinning a subgroup size (8/16/32) compiles at SIMD32 and spills
  18-54 KB (0.3x).
- **Activation scales stay f32** (review follow-up): staging `(d_x, s_x)` as fp16 like llama.cpp's `block_q8_1` measured the same
  speed but overflows on block sums > 65504 and loses precision for small activations (docs/PRECISION.md, E13 storage map). That form is
  kept as the probe arm `matmul_q4_k_mmq_l128_f16b`.
Set `DOTLLM_VULKAN_CAPTURE_PIPELINE_STATS=1` to read the driver's statistics for any pipeline.

### Grouped MoE MMQ on Intel: the l128 form is the default (#2486)

The #2480 layout is ported to the grouped expert GEMMs: `moe_grouped_matmul_{q4_k,q5_k,q6_k}_mmq_l128_n{16,32}.spv`, one shared body
(`moe_grouped_mmq_l128.glsl`) with the grouped ABI unchanged (5 bindings, 7 push constants, indirect tile list or legacy grid). 128 threads,
64-row weight tile, packed nibbles in shared memory (Q5_K: high bit OR-ed in at staging; Q6_K: the 6-bit value with the -32 folded in, one
fp16 pair holding the two 16-element sub-scales), one fp16x2 weight-scale pair and one **f32** activation pair `(d, s)` per 32-element block,
rolled loops, #545 two-level flush. On Intel these replace the shipped grouped Q4_K/Q5_K/Q6_K kernels; AMD and NVIDIA are unchanged.
`DOTLLM_VULKAN_GROUPED_MMQ_L128=1|0` overrides in both directions; the load log names the choice:
`[vulkan] grouped MoE MMQ (Q4_K/Q5_K/Q6_K, 16/32-row tiles): l128 form ...`. Q6_K gains a 16-row twin, so on Intel the class-C layers
(Q5_K gate/up + Q6_K down) also take the #2239 16/32-row tile split. IQ4_XS grouped keeps its shipped kernel.

Measured on the Meteor Lake Arc (driver 101.9033), `VulkanMoeGroupedL128Tests.Bench_Qwen4ExpertShapes` (`DOTLLM_2486_BENCH=1`; 512 tokens,
256 experts top-8, 145 experts with <= 16 rows), split l128 vs split shipped, two runs: Q4_K gate/up 3.08-3.16x, down 2.83-2.97x; Q5_K gate/up
2.30-2.37x, down 2.27-2.29x; Q6_K (vs the shipped n32, which has no split) gate/up 2.25-2.27x, down 2.07-2.28x. Qwen4-35B-A3B UD-Q4_K_M
pp512 (interleaved 0/1/1/0, median of 3): 97.8 / 93.7 -> 112.6 / 116.8 tok/s (llama.cpp b13665: 59-62); KL vs the llama.cpp CPU oracle
(3 x 512 tokens) 1.08e-2 -> 1.11e-2, top-1 96.6% -> 96.3%. The l128 n32 arm spills more (3.4-4.1 KB scratch vs 1.1-2.1 KB) and is still
faster than either shipped arm.

### Vulkan MoE-hybrid prefill on a device without cooperative matrix (#2465)

The MoE-hybrid host (`VulkanQwen3MoeHybridTransformerModel`: Qwen3.5/3.6 MoE, qwen4exp, LFM2-MoE, nemotron_h_moe) had no batched
prefill on a device with integer dot but no cooperative matrix (Intel Arc / Meteor Lake): Qwen4-35B-A3B prefilled at the decode rate
(0.15x llama.cpp). Two couplings, both removed:

- **Routed experts (T1).** The grouped-prefill glue kernels (`MoeExpertOffsets`, `MoeBuildTileList`, the gather / scatter pairs) were created
  only inside the coopmat grouped gate, though none of them uses coopmat or subgroup operations. They are now created when either the coopmat
  grouped kernels or the dp4a grouped MMQ kernels (#986) exist, so a dp4a-only device runs Q4_K / Q5_K / IQ4_XS gate/up with a Q4_K / Q5_K down
  on the grouped MMQ (census `GroupedMmqPrefill`). A layer whose banks have no grouped kernel on the device (e.g. a Q5_1 down) stays on the
  per-row indexed kernels; it is logged once per layer (`[vulkan-moe] layer N: ...`) and counted as `PerRowPrefillFallback`.
- **Q6_K banks (#2467).** `moe_grouped_matmul_q6_k_mmq_n32` (64x32 tile; Q6_K rows byte-addressed because 210-byte blocks are not
  uint-aligned when K/256 is odd; (q6-32) decoded into shared memory in the tile load; F32 accumulate with the #545 fold) serves Q6_K gate/up
  and down banks **only where no coopmat grouped Q6_K kernel exists**, so coopmat devices keep the kernels they took before. On Qwen4-35B-A3B
  this moves the 8 class-C layers (Q5_K gate/up + Q6_K down) off the per-row path: `PerRowPrefillFallback` reads 0. Switch:
  `DOTLLM_VK_MOE_Q6K_MMQ=0` at load, or the runtime static `GroupedQ6KMmqEnabled` per call.
- **Dense projections (T2).** `RecordMatmul` took "coopmat GEMM, else the tiled F32 GEMM". Where the tiled F32 GEMM would run for Q8_0, Q2_K,
  Q3_K, Q4_K, Q5_K, Q6_K or IQ4_XS and the input width is a whole number of the format's blocks, it now quantizes the rows to Q8_1 into the
  shared `MoeExpandedInputXq/Xds` scratch (barrier before and after: the scratch is shared) and runs the dp4a MMQ on the packed weights. The
  arm sits only in front of the scalar fallback, so a device with coopmat is unchanged by construction. No weight is widened; the activation
  rows are Q8_1 (1.125 B per element). Counters: `DenseMmqPrefillDispatches`, `DenseScalarPrefillDispatches`, `DenseMmqPrefillScratchDeclines`.

Switches: `DOTLLM_VK_MOE_GROUPED_MMQ=0` and `DOTLLM_VK_HYBRID_PREFILL_MMQ=0` remove the kernels at load (the pre-#2465 dispatch on such a
device); the runtime statics `VulkanQwen3MoeHybridTransformerModel.GroupedMmqPrefillEnabled` / `DenseMmqPrefillEnabled` (default on, read per
call) give the same arms in one process, e.g. the `Qwen4ExpRowProbe` `abpf ... set <Type.Prop> 1 0` A/B.

Measured on Strix with `DOTLLM_VULKAN_DISABLE_COOPMAT=1` (Qwen4-35B-A3B UD-Q4_K_M, pp512 wikitext, one process, `abpf` blocks): pre-#2465
18.3 tok/s, grouped experts only 19.5, dense MMQ only 25.8, both 29.3 (block ratios 1.56-1.66x). The census then shows 630 dense MMQ dispatches and
0 tiled F32 GEMMs per 512-row forward, 32 of 40 MoE layers on `GroupedMmqPrefill`; the 8 class-C layers (Q6_K down) were 95% of the remaining
prefill time on this capability set until #2467 grouped them (numbers in the #2467 PR). With cooperative matrix (the default) the logits are bit-identical to the pre-#2465 build.

### Vulkan split-KV (Flash-Decoding) decode attention — default ON

The Vulkan backend routes **decode** attention (`seqQ == 1`) through
`VulkanSplitKvAttentionKernel` (`attention_f32_splitkv{,_merge}.comp`, issues #345/#346):
one workgroup per (head, KV split) computes a partial online-softmax state
(`m`, `l`, un-normalised `acc`), a second dispatch merges the partials per head.
This is the long-context decode win — **2.1x at ctx 2048, 2.8x at ctx 4096** on gfx1151.
It is wired into `VulkanTransformerModel`, `VulkanNemotronHTransformerModel`,
`VulkanQwen3MoeHybridTransformerModel` and `VulkanQwen3HybridDenseTransformerModel`.

**Engagement threshold is `seqKv >= 17`, not 256.** `ComputeSplits` is
`S = min(TargetWorkgroups / numHeads, ceil(seqKv / MinKvPerSplit))` and the router
takes the split kernel at `S >= 2`. With the shipping defaults (`TargetWorkgroups = 256`;
`MinKvPerSplit = 16` since issue #143 lowered it from 256) the KV term hits 2 at
`seqKv = 17`, and the occupancy term is `>= 2` for any `numHeads <= 128`. So the split
path is live on essentially **every decode step of every real model**, not only past 256.
The pre-#143 "short context is bit-identical, so exposure starts beyond 256" claim was
stale by an order of magnitude and is corrected here (issue #331). Only `seqKv <= 16`
(or `numHeads > 128`) falls through to the per-token kernel bit-identically.
Opt out with `DOTLLM_VULKAN_DISABLE_SPLIT_DECODE=1`; retune with
`DOTLLM_VULKAN_SPLIT_TARGET_WG` / `DOTLLM_VULKAN_SPLIT_MIN_KV`.

**Why ON is nevertheless the right default (issue #331 evidence).** The split kernel
differs from the per-token kernel by cross-split online-softmax reassociation (plus a
coalesced subgroup Q·K reduction and shifted KV tile alignment), so it is
divergence-*capable* in the same class CUDA's #183/#222 characterised — exact-token
equality over a long generation is not a sustainable invariant for any reassociated
attention kernel. The decision metric is therefore the paired perplexity delta.
Measured on Llama-3.2-3B-Instruct IQ4_XS / gfx1151, split ON vs forced OFF, fresh model
instance per arm (`VulkanSplitDecodeParityTests`):

| check | result |
|---|---|
| per-step NLL below engagement (`seqKv < 17`) | **bit-identical** (max abs Δ exactly 0) |
| teacher-forced decode PPL, 1007 steps at depth 17–1024 | 2.61653 → 2.61640 (**−0.005%**) |
| same at depth 3840–4096 (S = 10, where the win lives) | 1.06913 → 1.06900 (**−0.012%**) |
| 512-step greedy generation | first argmax flip at step 93 (depth 101) at a near-tie (top1−top2 margin 0.036), compounding after — the expected signature |

For scale, this project **rejected** CUDA's `DOTLLM_ATTN_SPLIT_KV` as a default at
**+0.30%** perplexity (#222) and **accepted** the CUDA MMA-decode GQA-split kernel as a
default at **−0.173%**. Vulkan split-KV moves perplexity by 0.005–0.012% in the
*favourable* direction — ~25x smaller than the accepted CUDA change, ~60x smaller than
the rejected one — so the CUDA "keep it off" conclusion does **not** transfer as a
quality prediction, only as the (correct) warning that token-level equality will not hold.

> **The "~25x / ~60x" are not comparable quantities** (audit #527). They divide a
> Llama-3.2-3B-Instruct IQ4_XS delta by two Bonsai-27B PQ2_0 deltas — *different weight sets*.
> The measured fact that motivated the rule in
> [PERPLEXITY.md](PERPLEXITY.md#degraded-models-amplify-a-small-fixed-difference) is that one
> fixed engine difference reads across a **79x spread** purely by changing how degraded the
> weights are; a ratio taken across two weight sets therefore carries the amplifier, not the
> kernel. Each of the three numbers is individually fine — all three were measured on weights
> those models actually ship (PQ2_0 is Bonsai's trained form, not a post-hoc quant-ladder
> degradation), and each is a paired same-token A/B against its own baseline. It is the
> *division* that has no meaning. The paragraph's conclusion survives — arguably it is stronger
> without the numbers, since cross-model transfer of a quality delta is exactly what the rule
> forbids. Settling the comparison would need the CUDA kernels re-measured on this model, or the
> Vulkan one on Bonsai; neither was run for this audit.
>
> Separately: none of the three deltas is reported with a **paired standard error**, and
> PERPLEXITY.md's own closing line says to compute one before calling a difference real. The
> accept/reject decisions at -0.173% and +0.30% (`docs/CUDA.md`) rest on point estimates over
> ~1000 steps. Likely significant given the pairing, but unreported.

Real-GGUF end-to-end coverage: **Llama only** (`VulkanSplitDecodeParityTests`).
Two gaps remain, both recorded rather than implied:

- **Qwen3-MoE-Hybrid** — the test exists (`VulkanSplitDecodeMoeParityTests`, written
  against the 35B-A3B GGUF) but is blocked by
  [#356](https://github.com/jamesburton/dotLLM/issues/356): Vulkan's Qwen3MoeHybrid
  decode overflows `MatMulF32Kernel`'s `DescriptorSetCache` in the streaming-F32
  shared-expert matmul before the assertions are reached. Pre-existing and unrelated
  to split-KV — it reproduces with the split path forced OFF — so the test converts
  that one failure into a Skip. It starts proving something as soon as #356 lands.
- **Nemotron-H** — no Nemotron-H GGUF is staged on the development box at all.

Both therefore ship on the shared kernel's CPU-oracle parity plus synthetic-weight
forward tests, and on the kernel being proven end-to-end on a *different*
architecture.

## CLI Usage

```bash
# Default is --device auto: CUDA if the model fits, else Vulkan, else CPU (with a warning).
# The line "device: auto -> vulkan (<GPU name>)" names what was actually used (#790).
dotllm run SmolLM-135M --prompt "Hello"

# Force CUDA (default ordinal 0) or Vulkan; an unsatisfiable explicit GPU is an error, never a CPU run
dotllm run SmolLM-135M --prompt "Hello" --device gpu
dotllm run SmolLM-135M --prompt "Hello" --device vulkan

# Run on specific GPU
dotllm run model.gguf --prompt "Hello" --device gpu:1

# Chat mode on GPU
dotllm chat model.gguf --device gpu

# CPU only when you ask for it
dotllm run model.gguf --prompt "Hello" --device cpu
```

## Running GPU tests

GPU tests (Vulkan and CUDA) refuse to run unless `DOTLLM_GPU_TESTS=1`, and that must only be set by a process
holding the machine's GPU lock. Without it every test that reaches a device is reported as skipped before any native
call is made. Use exact-class filters (`--filter "FullyQualifiedName~Namespace.ClassName."`), and check the summary shows a
non-zero executed count. Full rules: [AGENTS.md](../AGENTS.md#gpu-tests-need-the-gpu-lock-dotllm_gpu_tests) (#2190).

**Emulating a device without cooperative matrix (#2465).** `DOTLLM_VULKAN_DISABLE_COOPMAT=1` makes every Vulkan device the process creates
report no cooperative matrix: `HasCooperativeMatrix` is false, no tile shapes are listed, and `VK_KHR_cooperative_matrix` is not enabled at
device creation, so every coopmat kernel stays uncreated and the dp4a / scalar fallbacks run. One `[vulkan] cooperative matrix disabled` line
is printed per device. It removes only coopmat: the device keeps its own subgroup size (Strix stays wave64), integer dot product and memory, so
it emulates "no coopmat", not an Intel Arc in every respect. Tests use the per-device form, `VulkanDevice.CreateWithoutCooperativeMatrix()`
(`Q4eRig(..., noCoopmat: true)`), so the switch does not leak into parallel test collections.

## Prerequisites

- **NVIDIA GPU**: Compute capability 6.1+ (Pascal and newer). Recommended: 7.0+ (Volta) for Tensor Core acceleration.
- **NVIDIA GPU driver**: 525.60+ (CUDA 12.x compatibility).
- **cuBLAS**: Required for GEMM. Installed with CUDA Toolkit.
- **CUDA Toolkit**: Required only for compiling `.cu` → `.ptx` kernels. Pre-compiled PTX files can be distributed.
- **No CMake, no C/C++ compiler** — only `nvcc` for kernel compilation.

See [CUDA.md](CUDA.md) for detailed prerequisites and build instructions.

## Performance Characteristics

| Phase | Bottleneck | GPU Advantage |
|-------|------------|---------------|
| **Prefill** | Compute (GEMM) | Tensor Cores: ~100+ TFLOPS FP16 vs ~1 TFLOPS AVX2 |
| **Decode** | Memory bandwidth | HBM2e: ~1 TB/s vs DDR5: ~90 GB/s |
| **Sampling** | Trivial | Runs on CPU (vocabSize ops, negligible) |

### Expected Throughput Targets

- **Prefill**: 10–50× over CPU (compute-bound, Tensor Core dominated)
- **Decode**: 3–10× over CPU (bandwidth-bound, HBM advantage)
- **Target**: >50 tok/s decode on consumer GPU (RTX 3090/4090) with 7B model

### Ternary Bonsai-2 27B PQ2_0 on the RTX 3060 (CUDA, #1222)

Abliterated-v2 PQ2_0-MTP file, interleaved with the PrismML llama.cpp fork (`b87ca7225`, CUDA, `llama-bench -ngl 99 -fa 1`,
pp512 / tg128, 3 reps, two rounds each):

| | dotLLM (#1222) | PrismML fork | dotLLM before (`c8d4569a`) |
|---|---:|---:|---:|
| prefill pp512 (tok/s) | 597-601 | 587-591 | 157 |
| plain decode tg128 (tok/s) | 37.1-37.2 | 35.0-35.3 | 20.5 |
| MTP K=3, gate forced, `run` (tok/s) | 54-56 | 48.8 (`llama-server --spec-type draft-mtp`) | 35.0 |
| VRAM, plain bench (nvidia-smi delta, MiB) | 7,370 | 7,388 | 8,475 |

What closed the gap, largest first:

- **Decode was launch-bound, not bandwidth-bound.** The 64-layer trunk is ~2,000 launches per token; eager WDDM launches left
  the GPU idle ~45% of each token (kernels ~27 ms of ~49 ms; the PQ2_0 dp4a GEMV itself already ran at ~315 GB/s). A one-token
  forward now runs the layer loop as one CUDA graph launch (`CudaQwen3HybridDenseTransformerModel.DecodeGraph.cs`). The loop is
  re-captured every step (so no kernel needs a device-side position) and pushed into the executable with `cuGraphExecUpdate`;
  the capture of step `t+1` runs on the host while the GPU executes step `t`. 2..8-row verify forwards (MTP) are graphed too.
  `DOTLLM_CUDA_HYBRID_GRAPH=0` restores eager launches. Output is bit-identical (same launch sequence).
- **Prefill expanded every PQ2_0 matrix to F16 for cuBLAS** (rule 2). `pq2_0_mmq_mma.cu` is an int8 tensor-core GEMM
  (`mma.m16n8k32.s8`) that decodes the packed weights straight into A fragments; it is bit-identical to the #490 dp4a MMQ
  (CPU W2A8 numerics) and is the default wherever it loads (sm_80+; `DOTLLM_CUDA_PQ2_0_MMQ=0` restores dequant + cuBLAS).
  wikitext-2, 16 x 512, no BOS: PPL 10.6182 (W2A8 MMA) vs 10.6179 (dequant + cuBLAS) vs 10.6166 (fork), per-window |dNLL| <= 0.25%.
- **The GDN recurrence was one launch per token** at prefill, each streaming the whole state 4 times. `gdn_scan_multi_f32`
  runs the sequence in one launch with the state column in registers; a speculative verify runs it read-only (`write_state` 0, #1194)
  (bit-identical to the per-token kernel; also used by the MoE `qwen35moe` host).
- 1024-wide Hadamard blocks use a register/shuffle FWHT (`hadamard_fwht1024_f32`, bit-identical).
- VRAM: `token_embd` is uploaded only for a tied head (Bonsai 2 has `output.weight`; 322 MiB nothing read), the MTP head is
  uploaded on first MTP use (~430 MiB; the fork also skips it without `--spec-type draft-mtp`), and the GDN / attention / FFN
  scratch share one arena sized to the largest sub-layer, with the Hadamard destinations folded into it.

### Recursive Flint on the Strix 8060S (Vulkan, #1161)

Official Q4_1 file (39.8B MoE, 2.5B active), chunk / ubatch 512, F16 KV with the #1176 sliding-window ring. Measured interleaved
with llama.cpp master Vulkan (`0ae0e1976`, `llama-bench -ngl 99 -fa 1`) in one session; two rounds, warm (the first round of each
engine runs slower).

| | dotLLM before (#1200) | dotLLM after | llama.cpp |
|---|---|---|---|
| pp512 | 1,004-1,239 | **1,588-1,994** | 1,560-1,623 |
| pp8K | 981 | **1,455-1,768** | 1,304-1,385 |
| pp32K | 620 | **1,138-1,206** | 936-938 |
| decode @ 0.5K | 70-72 | **81-90** | 71.6-73.7 |
| decode @ 8K | 54 | **72-77** | 63.5-65.4 |
| decode @ 32K | 28.2 | **55.8-60.0** | 52.0-52.8 |
| device weights + scratch | 25,001 MiB | **23,828 MiB** | 23,611 model + 343 compute (+ 1,173 host) |
| private working set | 25.5-26.7 GiB | 24.4-25.1 GiB | 24.1 GiB (`-lm mmap`) / 25.2 GiB (`-lm none`) |

What moved the numbers (each step bit-identical or gated against the CPU model on the five F4 streams):

- **Split-KV decode v2** (`attention_f32_splitkv_gqa_v2`, head_dim <= 128): 16 lanes per KV position with 16-byte F16 loads,
  all of a tile's loads in flight, and the KV heads interleaved across consecutive workgroups. A cache row holds every KV head's
  columns; ordering workgroups one head's slice of many rows at a time ran at ~90 GB/s, neighbouring slices of the same rows at
  ~190-200 GB/s. The same interleave measured nothing on the flash prefill (its tiles are reused by 64 query rows). At least 64
  positions per split (`ComputeGqa2Splits`). Groups wider than 8 query heads per KV head are served as ceil(G / 8) sub-groups
  per KV head (#1612, glm4moe 96 / 8: two 6-head sub-groups, two KV reads per token instead of twelve); see ATTENTION.md.
- **Grouped Q4_1 MoE v2** (`moe_grouped_q4_1_{gateup,down}_v2`): a permutation instead of the topK broadcast + grouped copy, gate
  and up in one pass with SwiGLU on the accumulators, 64-row work items so an expert's weights are read once per 64 rows, two Q4_1
  blocks per staging round, and the down pass writing straight to the (token, slot) rows with the power-of-two row scale in its
  epilogue. Kernel bench at Flint's routed shapes: gate+up 163 -> 189 GB/s, down 167 -> 174 GB/s.
- **head_dim <= 128 twin of the GQA coopmat flash prefill**: the shared body sized its Q / O fragment arrays and K/V tile for 256.
  Attention at the 8K chunk 236 -> 72 ms.
- **64x64 Q4_1 GEMM twin** below 32 128x128 tiles (k / v at n = 512).
- **Decode fusions**: Q4_0 / Q4_1 join the shared-quantize MMVQ groups, a residual-fused Q4 MMVQ for o_proj / dense down, and
  (Flint only for now) the shared expert scheduled inside the routed expert's barrier intervals with one combine + residual kernel:
  1,733 -> 1,202 dispatches and 1,701 -> 835 barriers per token.
- **Token table on the host**: an F32 `token_embd` of 256 MiB or more stays in the mapping; the forward copies the token rows
  (`DOTLLM_VK_EMBED_HOST=0/1`). Flint saves 1,173 MiB of device memory.

A/B switches: `DOTLLM_VULKAN_SPLITKV_GQA2=0`, `DOTLLM_VK_MOE_Q4_1_V2=0`, `DOTLLM_VULKAN_FA_GQA_HD128=0`, `DOTLLM_VK_Q4_GEMM_SMALL=0`,
`DOTLLM_VK_MOE_DECODE_FUSED=0`, `DOTLLM_VK_EMBED_HOST=0`. `DOTLLM_VULKAN_PREFILL_PROFILE=gpu` times prefill buckets (and every noted
matmul) with GPU timestamps instead of submit splits; it serialises dispatches that would otherwise overlap, so read it per kernel.

Accuracy at depth: against the dotLLM CPU model on the 8K `agent32k` prefix, every Vulkan variant (default, Q hi/lo split, F32 KV,
the reference sink kernel, the build before these changes) disagrees per row at KL ~0.4-1 (top-1 ~70 %), and two Vulkan runs that
differ only in KV precision disagree with each other by KL 0.42. This is not a Vulkan or depth defect (#1218, `docs/PRECISION.md` E14):
the dotLLM CPU model against **itself** with a 1e-6 relative perturbation of the embeddings disagrees by the same amount (KL 1.03,
top-1 65 % on those rows), and llama.cpp CPU vs llama.cpp Vulkan shows the same heavy-tailed profile as dotLLM CPU vs dotLLM Vulkan.
The amplifier is the Q8_1 activation quantisation in the routed-expert matmuls: rounding flips turn a 1e-6 difference into 1e-3 at
the first MoE layer, and router top-6 near-ties and attention carry it on. With exact F32 expert activations the same perturbation
stays at 1e-6 and gives KL 0.02. On wikitext the per-row KL does not grow with depth (dotLLM CPU vs Strix Vulkan: mean 0.03 at 0-256,
0.07-0.08 from 1K to 8K, median 0.003-0.005 throughout). Gate long context on NLL / perplexity (and median KL), not on mean per-row KL.
At short context the F4 gate holds (KL mean 1.69e-3, top-1 99.4 % over 507 steps).

### Vulkan: dense Q8_0 prefill GEMM selection (#1150)

Two GEMMs serve a dense Q8_0 projection above the small-row GEMV range (`VulkanTransformerModel.RecordMatmul`): the dp4a MMQ on
Q8_1-quantised activations (weights exact, activations rounded to int8 per 32) and the F16-operand / F32-accumulate 128x128 blocked
coopmat tile (`matmul_q8_0_gemm_coopmat_128x128x4`; `d*q` and the activation each rounded to F16, dequantised inside the tile load,
no expanded copy). #1109 measured the coopmat 1.25 / 1.20 / 1.10x the MMQ at pp512 / 2K / 8K on the 8060S but could not say which
path was closer to the truth: the two differ by KL 3.2e-4 and the CPU oracle itself runs W8A8.

The F32 reference arm (`VulkanQ8_0PrefillF32ReferenceTests`) dequantises the real layer-0 tensors of Llama-3.2-1B Q8_0 and
LFM3-1.7B Q8_0 exactly, multiplies real activations (token embeddings of natural text through the layer-0 RMSNorm; the SwiGLU product
for `ffn_down`) in F64, and measures both kernels against it, with a RED arm: the same coopmat tile with a `float16_t` accumulator
(`matmul_q8_0_gemm_coopmat_128x128x4_f16acc_control`, built from the template's `GEMM_ACC_T` hook; never selected in production).
Relative RMS error against the reference, 100 real rows:

| tensor (layer 0) | M | K | dp4a MMQ | coopmat F32-acc | F16-acc control | CPU W8A8 |
|---|---:|---:|---:|---:|---:|---:|
| Llama-1B `attn_q` | 2048 | 2048 | 1.67e-3 | **7.8e-5** | 3.93e-3 | 1.67e-3 |
| Llama-1B `attn_k` | 512 | 2048 | 2.13e-3 | **1.01e-4** | 3.95e-3 | 2.13e-3 |
| Llama-1B `attn_v` | 512 | 2048 | 9.74e-3 | **2.71e-4** | 4.59e-3 | 9.75e-3 |
| Llama-1B `attn_output` | 2048 | 2048 | 8.22e-3 | **2.92e-4** | 4.78e-3 | 8.22e-3 |
| Llama-1B `ffn_gate` / `ffn_up` | 8192 | 2048 | 7.82e-3 / 8.42e-3 | **2.80e-4 / 2.87e-4** | 4.63e-3 / 4.64e-3 | 7.82e-3 / 8.43e-3 |
| Llama-1B `ffn_down` (SwiGLU input) | 2048 | 8192 | 8.15e-3 | **2.38e-4** | 8.37e-3 | 8.15e-3 |
| LFM3 `shortconv.in_proj` / `out_proj` | 6144 / 2048 | 2048 | 3.95e-3 / 5.50e-3 | **2.10e-4 / 2.93e-4** | 4.40e-3 / 4.62e-3 | 3.95e-3 / 5.51e-3 |
| LFM3 `ffn_gate` / `ffn_up` | 7680 | 2048 | 4.09e-3 / 5.29e-3 | **2.19e-4 / 2.74e-4** | 4.46e-3 / 4.66e-3 | 4.10e-3 / 5.29e-3 |
| LFM3 `ffn_down` | 2048 | 7680 | 4.95e-3 | **1.41e-4** | 6.98e-3 | 4.95e-3 |

The coopmat is 15-36x closer to the reference than the MMQ on every tensor, the W8A8 CPU oracle sits where the MMQ does (same
activation rounding), and the F16-accumulate control fails the gate on every tensor (above the 2e-3 bound, and at K = 8192 worse than
the MMQ). At model level on a 512-token wikitext window (`VulkanQ8_0PrefillDefaultTests`, Llama-3.2-1B Q8_0, every row's logits;
the F32 arm is an F32-decoded copy of the file made with `scripts/make_f32_decoded_gguf.py`, run through the CPU F32 forward):

| pair | median KL | p99 | max | top-1 agreement |
|---|---:|---:|---:|---:|
| F32 ref vs **coopmat** | **9.2e-7** | 7.6e-6 | 1.7e-5 | **99.61 %** |
| F32 ref vs MMQ | 3.85e-4 | 2.6e-3 | 5.1e-3 | 98.63 % |
| F32 ref vs CPU oracle (W8A8) | 3.74e-4 | 4.2e-3 | 1.05e-2 | 99.41 % |
| CPU oracle vs coopmat | 3.70e-4 | 4.1e-3 | 1.1e-2 | 99.41 % |
| CPU oracle vs MMQ | 6.22e-4 | 4.0e-3 | 5.7e-3 | 98.44 % |
| MMQ vs coopmat | 3.87e-4 | 2.6e-3 | 5.0e-3 | 98.63 % |

So the 3.2e-4 KL gap #1109 saw between the two Vulkan paths is the MMQ's distance from the truth, not the coopmat's: with F32
activations in the GEMMs the dense Vulkan forward reproduces the F32 model to KL 1e-6. Greedy continuation (32 steps through the KV
cache after the 512-token prefill) is identical on all three arms (32/32 tokens).

**Default (dense host):** `Auto` resolves to the coopmat GEMM on an AMD device that loaded the wave64 blocked tile
(`Q8_0CoopmatIsDeviceDefault`), from `DOTLLM_VULKAN_Q8_0_COOPMAT_MIN_TOKENS` rows (default 128, the K-quant threshold; 17..127 rows stay
on MMQ until measured). Every other device keeps MMQ: Arc has no cooperative matrix and its MMQ is 34x the scalar GEMM; NVIDIA wave32
loads only the 16x16 legacy coopmat, unmeasured. The shared-quantize groups and the residual-fused MMQ follow the same gate, so a
coopmat run records zero MMQ dispatches (`Q8_0PrefillCoopmatDispatchCount` / `Q8_0PrefillMmqDispatchCount` are the path proof).
`DOTLLM_VULKAN_Q8_0_PREFILL=mmq` restores the old default everywhere, `=coopmat` forces the GEMM on any device that has it, and
`DOTLLM_VULKAN_DISABLE_MMQ=1` still disables every MMQ format at load. The hybrid hosts (Qwen3.5/3.6, LFM2/LFM3, Nemotron-H) already
ran Q8_0 prefill on this coopmat GEMM; the dense host was the holdout.

Indicative A/B (Llama-3.2-1B Q8_0, 8060S, build-contended box, two interleaved mmq/auto pairs per size, `-r 3` medians; not a
benchmark): pp512 MMQ 5,580 / 5,422 vs coopmat 6,825 / 7,034 tok/s (**1.22-1.30x**); pp2048 MMQ 5,048 / 5,005 vs coopmat
5,435 / 5,437 tok/s (**1.08x**); decode unchanged (135-137 vs 135-137 tok/s at 512). Replay:
`dotllm bench <Llama-3.2-1B-Instruct-Q8_0.gguf> -d vulkan -p 512 -n 16 -r 3 --json` and `-p 2048`, once with
`DOTLLM_VULKAN_Q8_0_PREFILL=mmq` and once without.

## Hybrid CPU/GPU Inference

When a model doesn't fully fit in VRAM, hybrid mode runs part of the model on GPU and the rest on CPU. The `--gpu-layers N` option specifies how many transformer layers execute on GPU (bottom layers), with the remainder on CPU (top layers). The embedding lookup runs on GPU, while the final RMSNorm and LM head run on CPU. This matches llama.cpp's `--n-gpu-layers` convention.

### Architecture

```
┌─────────────────────────────────────────────────┐
│                    GPU (FP16)                    │
│                                                  │
│  Token IDs ─► Embedding Lookup ─► Hidden (FP16)  │
│                                                  │
│  Layer 0:  RmsNorm → Q/K/V → RoPE → Attn →      │
│            O → Add+RmsNorm → Gate/Up → SwiGLU →  │
│            Down → Add+RmsNorm                     │
│  ...                                             │
│  Layer N-1: (same, but last uses plain Add)      │
│                                                  │
│  HiddenState [seqLen, hiddenSize] FP16           │
├──────────── D2H Transfer (PCIe) ─────────────────┤
│  FP16 → FP32 conversion                         │
│                                                  │
│                    CPU (FP32)                     │
│                                                  │
│  Layer N:  RmsNorm → Q/K/V → RoPE → Attn →      │
│            O → Add → RmsNorm → Gate/Up →         │
│            SwiGLU → Down → Add                    │
│  ...                                             │
│  Layer L-1: (same)                               │
│                                                  │
│  Final RmsNorm → LM Head → Logits [vocabSize]    │
└──────────────────────────────────────────────────┘
```

### CLI Usage

```bash
# Full GPU (default when --device gpu)
dotllm run model.gguf -d gpu -p "Hello"

# Hybrid: 20 of 32 layers on GPU, 12 on CPU
dotllm run model.gguf --gpu-layers 20 -p "Hello"

# CPU only (default, or explicit)
dotllm run model.gguf --gpu-layers 0 -p "Hello"

# Chat mode hybrid
dotllm chat model.gguf --gpu-layers 20
```

Unlike llama.cpp's `-ngl`, the short form is not available (Spectre.Console requires single-character short options). Use the full `--gpu-layers` flag.

### Layer Assignment

Layers are assigned bottom-up: GPU gets layers 0..N-1 (lower/earlier layers), CPU gets layers N..L-1 (upper/later layers). Rationale:

- Lower layers benefit most from GPU compute throughput (large matrix multiplications)
- The LM head (vocabSize × hiddenSize projection) runs on CPU since the hidden state already resides there after CPU layers, avoiding a large vocab-sized D2H transfer
- The embedding lookup runs on GPU (small H2D transfer of token IDs, large embedding table stays in VRAM)

### KV-Cache Split

GPU layers store their KV-cache in FP16 GPU device memory (`CudaKvCache`). CPU layers store theirs as Q8_0 blocks in host memory
(`QuantizedKvCache`, read in place by the CPU attention; #1851, it was an FP32 `SimpleKvCache` at 4x the bytes, against the no-FP32-storage
rule). When `head_dim` is not a multiple of 32 the Q8_0 blocks would straddle heads, so the tail stores F16 rows instead
(`HybridF16TailKvCache`, logged once with its per-token cost). That is a temporary workaround until quantized KV supports these
head sizes (#1870); it is never FP32. `HybridKvCache` reports the GPU half's bytes as `IDeviceResidentKvCache`. It routes KV operations by layer index:

- Layers 0..N-1: GPU cache, updated via device-side copies (`UpdateDevice`)
- Layers N..L-1: CPU cache, updated via standard `IKvCache.Update()` with remapped indices

Both caches advance in lockstep — same positions, same sequence length — since the model processes all layers for every token.

### Boundary Transfer

At the GPU/CPU boundary (after the last GPU layer), the hidden state tensor `[seqLen, hiddenSize]` is:

1. Copied D2H as FP16 (2 bytes/element) via `cuMemcpyDtoH`
2. Converted FP16 → FP32 on the CPU host (scalar `Half→float` loop)

Transfer sizes for hiddenSize = 4096:

| Phase | Tokens | FP16 Transfer | Time (PCIe 4.0 x16) |
|-------|--------|---------------|---------------------|
| Decode | 1 | 8 KB | ~0.3 μs |
| Prefill 128 | 128 | 1 MB | ~30 μs |
| Prefill 1024 | 1024 | 8 MB | ~250 μs |
| Prefill 4096 | 4096 | 32 MB | ~1 ms |

The boundary transfer is negligible for decode and small relative to compute for prefill.

### VRAM Estimation

In hybrid mode, VRAM usage is proportional to the number of GPU layers:

- **GPU weights**: Only layers 0..N-1 uploaded (quantized + optional FP16 copies)
- **Token embeddings**: Always on GPU (relatively small)
- **GPU KV-cache**: FP16, only for N layers: `2 × N × numKvHeads × headDim × maxSeqLen × 2 bytes`
- **GPU scratch buffers**: Fixed size regardless of layer count (activation buffers for one layer at a time)
- **Output weights (LM head)**: NOT on GPU — CPU handles final projection

Approximate formula:

```
VRAM ≈ (N / L) × model_weight_bytes + embed_bytes + gpu_kv_cache + gpu_scratch
```

### Automatic layer count (`--gpu-layers auto`)

`--gpu-layers auto` (issue #1851) picks N with `LayerSplitPlanner` (`DotLLM.Core.Configuration`), from figures `CudaAutoSplit` measures with
the CUDA context, stream, cuBLAS, kernels and the fixed forward buffers already created:

| Term | Charged | Source |
|------|---------|--------|
| Free VRAM | | `cuMemGetInfo`, clamped by `DOTLLM_VRAM_BUDGET_MB` |
| Reserve | once | `DOTLLM_CUDA_VRAM_RESERVE_MB` (default 256 MiB), the admission reserve |
| Lazy dequant scratch | once | the F16 target of the largest projection (prefill GEMM), nothing in F32 |
| Token embedding | Muse Glimmer: not charged to a split. Other architectures: once | on Muse Glimmer the split host gathers embedding rows from the host mmap and uploads F16 rows (#2411), so no table is on the device; other architectures keep the device table pending a decision (#2538). `DOTLLM_CUDA_HYBRID_DEVICE_EMBED=1` uploads and charges it everywhere, `=0` gathers on the host everywhere. A table the gather cannot decode a row at a time (I2_S) is always uploaded |
| Whole-model host extra | only by the "every layer fits" test | that load is `CudaTransformerModel`, not the split host: it always uploads the embedding table, and with `DOTLLM_ENABLE_HIGH_PRECISION_IQUANTS=1` on an I-quant file it adds the F32 dequant scratch and the F32 activation twins x the prefill chunk (#2538) |
| Forward scratch | once | `ActivationBytesPerToken` (F16 activations only, as the split host allocates them, #2411) x the prefill chunk: a split prefills 1024 tokens per forward (`--prefill-chunk-size` overrides) in run, chat and serve |
| Layer weights | per GPU layer | raw quantized blocks, plus an FP16 copy for a projection type without a quantized GEMV |
| F16 KV | per GPU layer | `2 x kvHeads x headDim x 2` bytes x the context |
| Final norm + LM head | only when every layer fits | otherwise it runs on the tail |

The context is `--ctx-size`, else 4096 (as the MoE expert planner), capped at the model's window, and a split model serves no more than
that window. The result is the largest prefix that fits, at most L-1 layers so the tail keeps the head. Then:

- **Every layer fits:** `CudaTransformerModel`, as without the flag.
- **A split:** `HybridTransformerModel` with N GPU layers.
- **Not one layer fits:** a refusal (`DeviceMemoryAdmissionException`). Under `--device auto` the next device is tried.

The tier order is dGPU, then the iGPU, then the CPU. The planner models the iGPU tier: the tail goes there when an integrated Vulkan device is
present and holds all of it. No dGPU + iGPU host is wired yet (#1863), so that case is logged ("the dGPU + iGPU split is not available yet")
and the tail runs on the CPU.

A line such as `--gpu-layers auto: 18 cuda + 10 cpu layers for a 4096-token context (...)` logs the placement and the numbers behind it.

What can be split automatically (`GpuOffloadPlanner.AutoSplitBlocker`, `CudaAutoSplit.Blocker`) is dense Llama-style layers, plus Granite
whose only scalar is the attention multiplier (TwIL-8B: folded into RoPE on the GPU half, Q pre-scaled on the CPU tail). These are refused
with the reason:
- MoE, MLA and hybrid-SSM models.
- Per-layer sliding-window patterns and dense YaRN (#432: the CPU tail has neither).
- Attention sinks.
- Gemma, full-scalar Granite, SmolLM3 and OLMo-2 (#1864).

A refused model loads whole on the GPU, or `--device auto` moves on, saying why.

`--gpu-layers N` weights are admitted before upload too, so an N that does not fit is refused with the numbers instead of being backed by shared
system memory.

### Edge Cases

| Scenario | Behavior |
|----------|----------|
| `--gpu-layers 0` | Pure CPU, no CUDA initialization (safe on machines without GPU) |
| `--gpu-layers N >= L`, `all`, `-1` | Pure GPU, identical to `--device gpu` |
| `--gpu-layers 1` | Single layer on GPU — minimal GPU acceleration, validates pipeline |
| `--device gpu --gpu-layers N` | Explicit GPU device with partial offload — uses specified GPU ordinal |
| `--device gpu --gpu-layers auto` | The planner chooses N on that device; refuses when not one layer fits |
| `--device gpu` (no `--gpu-layers`), model too large | Refused before loading, with a `--gpu-layers auto` hint when the model can be split |
| `--device auto`, model too large for the CUDA device | Tried as `--gpu-layers auto` on it first, then Vulkan, then the CPU |

### Numerical Precision

GPU layers compute in FP16 (Half precision). At the boundary, the hidden state is converted FP16 → FP32 for CPU layers. This introduces a small quantization error (~5e-4 relative error) compared to pure-FP32 CPU execution, identical to the error in pure-GPU mode. The final logits match pure-GPU output for the GPU layers and pure-CPU output for the CPU layers.

### Implementation

- `HybridTransformerModel` — `IModel` implementation orchestrating split forward pass
- `HybridKvCache` — Routes `IKvCache` operations to `CudaKvCache` or the Q8_0 `QuantizedKvCache` by layer
- `LayerSplitPlanner` / `CudaAutoSplit` — `--gpu-layers auto` (#1851)
- `CudaQuantizedKvCache` — Q8_0/Q4_0 GPU KV-cache with FP16 scratch-buffer attention (see [KV_CACHE.md](KV_CACHE.md))
- `CudaWeights.LoadFromGguf(numGpuLayers)` — Partial weight upload to VRAM

## Measuring a model larger than the device: windowed offload and layer cycling

`dotllm perplexity` can score a model that does not fit on the GPU. Three placements, in increasing
order of what they buy and cost:

| Flags | Placement | Use when |
|---|---|---|
| `--device cuda --gpu-layers N` | GPU `[0..N)`, CPU `[N..L)` | The usual partial offload. Only exercises a *prefix* of the trunk on the GPU, and see the sliding-window caveat below. |
| `--device cuda --gpu-layers N --first-layer K` | CPU `[0..K)`, GPU `[K..K+N)`, CPU `[K+N..L)` | You need a *specific* slice of the trunk on the GPU — e.g. verifying the deep layers of a model whose prefix already passed. |
| `--device cuda --gpu-layers N --cycle` | GPU window of `N` layers slid across the whole trunk | Full-coverage GPU verification of a model too large for the device. |

### Prefix offload scores teacher-forced only

`HybridTransformerModel` returns logits for the **last row only**, so `--gpu-layers` without
`--cycle` cannot run sliding-window mode and falls to the O(n²) growing-prefix teacher-forced path.
That is expensive: on Llama-3.2-1B, 64 tokens took 235 s that way, against 19.8 s for 400 tokens
cycled. Cycling is unaffected — its host-side output head produces every row — which is a second
reason to prefer it whenever the model is dense enough to use it.

### Why cycling exists

Naive full coverage means re-running the whole corpus once per window: `ceil(L/N)` passes, each
bottlenecked by the CPU half. Cycling instead makes one logical pass:

1. Load layers `[0..N)`. Run the corpus. Save the hidden state at the cut for every scored window.
2. Load `[N..2N)`. Replay from the **saved boundary activations** rather than from token embeddings.
   Save the next boundary.
3. Repeat to the final window; then apply the output head and score.

Every layer is GPU-executed exactly once and no layer is ever executed on CPU, so the cost is roughly
one GPU-speed pass plus checkpoint traffic instead of `N x` a CPU-dominated pass.

Checkpoint volume is `windows x context x hidden x 4 B`, held in host RAM, with two boundaries alive
at a time (the one being read and the one being written). A full wikitext-2 sweep
(655 windows x 512 tokens) at `hidden = 2688` is ~3.6 GB per boundary. Spilling boundaries to disk is
not implemented.

### What cycling does and does not tell you

- The output head (final norm + LM head) runs on the **host**, not on the device. Device layer
  windows return only a hidden state, and sliding-window scoring needs logits for every row rather
  than the last row the device forward paths are optimised for. Every transformer *layer* still runs
  on the GPU; the head is one GEMM against a weight that is negligible next to a layer window.
- **End-perplexity is a weak backend discriminator.** Each window blends host and device arithmetic,
  and a bias affecting all layers uniformly can partially cancel. If you are hunting a device
  numerics defect rather than measuring model quality, diff the saved boundary activations against a
  CPU reference at the cut — those tensors are exactly what cycling already computes.
- The result table always prints a `Layer placement` row, on whole-device runs too, so a scraped
  table cannot report a split or cycled run as a single-device one.
- `--per-window`, `--tokens-file`, `--bos`, `--stride` and `--unscored-prefix` behave identically in
  cycling mode: the final scoring pass is the ordinary `PerplexityEvaluator` running against the
  saved boundaries, and both the cycling passes and the scoring pass walk the same
  `PerplexityWindowPlan`.

### Recurrent architectures

Recurrent state (Mamba/SSM conv + state, Gated DeltaNet) is **not** carried across a layer cut, and
deliberately so. State is per layer, and each layer belongs to exactly one layer window that replays
the whole corpus in window order — so the state a layer must start corpus window `w` with is zero, in
a cycled run and a whole-device run alike. What the checkpoint has to carry across the cut is the
hidden state only.

What *does* break hybrids is a layer-window pass that forgets to reset recurrent state between corpus
windows — issue #261's failure, multiplied, because each pass replays the whole corpus.
`ILayerWindowExecutor.ResetState()` is called before every corpus window in every pass for that
reason, and `LayerCyclingPerplexityTests` asserts both that a cycled run equals a whole-model run on
a recurrent fixture and that dropping the reset changes the number.

### Scope

The CUDA layer-window executor is built on `CudaPipelineStage`, whose layer loop is standard dense /
GQA causal only — no MLA, no MoE, no gemma4, no recurrent layers. Unsupported architectures are
rejected at load with a named error rather than scored. Hybrid/MoE architectures can still be scored
with `--gpu-layers` prefix offload, and are covered on CPU by the layer-window engine.

**Scaled RoPE is rejected too, and for a less obvious reason.** Every other rejection covers a feature
that changes the layer graph. Scaled RoPE (YaRN / linear / NTK / LongRoPE) does not — it changes the
*frequency table* — so it would clear every structural check and then be scored with the **unscaled**
table, because `CudaPipelineStage` passes only theta / dim / type to `LaunchRoPE` while the CPU
reference applies the full correction. Note this is a **pre-existing, backend-wide** gap: whole-device
`--device cuda` is equally unscaled today. The rejection keeps the layer-window guard's promise; it
does not fix CUDA RoPE scaling. Llama-3's `llama3` scaling maps to `RoPEScalingType.None`, so the
Llama-3.x family is unaffected.

### How sensitive the CUDA equivalence tests actually are

Measured on Llama-3.2-1B-Q8_0, mean NLL ~3.0 on real English. **Read the sub-0.1% rows as
order-of-magnitude, not as constants** — see the warning below.

| Change | Effect on mean NLL |
|---|---|
| FP16 boundary rounding alone (16 cuts vs 1) | ~0.01–0.05% *(sequence-dependent)* |
| Cycled vs whole-device CUDA | ~0.04% *(sequence-dependent)* |
| Boundary scaled **uniformly** by 1% | ~0.02–0.04% — **invisible** |
| Boundary corrupted by 0.5% element-wise | 0.138% |
| Boundary corrupted by 1% element-wise | 0.123–0.131% |
| Boundary corrupted by 2% element-wise | 0.165% |
| Boundary corrupted by 5% element-wise | 0.585–0.632% |

Four things follow.

**1. The demonstrated-reliable detection level is 5%, not 2%.** A 2% element-wise corruption measures
0.165%, which is *below* the 0.2% bound — so a 2% corruption **cannot be relied on to be resolved**.
The bit-identical CPU tests carry the logic load; these bounds are a coarse backstop.

**2. Sub-0.1% figures are not reproducible constants.** Two independently written, individually
byte-reproducible harnesses disagree by **5.7x** on the 16-cuts-vs-1 figure (0.0540% vs 0.0094%) with
identical corpus, options and partition. The disagreement scales with the number of boundary crossings
(~4e-6 at one window, ~6e-4 at one-layer windows), so it is not measurement noise but something
sequence- or allocation-dependent — cuBLAS algorithm selection driven by allocation history is the
working hypothesis. **Do not derive a threshold from a single run of a figure this small.** Tracked as
issue #429, which affects how thresholds are derived repo-wide.

**3. The response is non-monotonic below ~2%.** A 0.5% corruption moved the figure *more* (0.138%) than
a 1% one (0.123–0.131%). Below roughly 2% the effect is dominated by *which* tokens flip rather than by
the magnitude of the perturbation, so dose-response reasoning does not apply there.

**4. A uniform scale of the residual stream is undetectable by construction**, because the next layer
begins with RMSNorm, which is scale-invariant. Worth knowing before designing any activation-level
check at a layer boundary.

### Implementation

- `ILayerWindowModel` / `ILayerWindowExecutor` (`DotLLM.Core.Evaluation`) — the hidden-in/hidden-out
  layer-window contract shared by every backend
- `CyclingPerplexityEvaluator` (`DotLLM.Engine.Evaluation`) — pass driver + boundary checkpoints
- `PerplexityWindowPlan` — the single corpus-window enumeration shared with `PerplexityEvaluator`
- `CompositeLayerWindowModel` — per-window device assignment for an arbitrary contiguous GPU window
- `CpuLayerWindowModel` / `CudaLayerWindowModel` — the backend implementations

## Unified-Memory Zero-Copy Weight Upload (Vulkan, UMA APUs)

On unified-memory APUs (AMD Strix Halo / Ryzen AI Max+ 395, Intel iGPUs, Apple Silicon via MoltenVK) the CPU and GPU share the same DDR. The default upload path still pays a host→device copy because the driver allocates a new `VkDeviceMemory` region and the kernel reads from there. On a UMA part that copy is pure waste — the source and destination are the same physical DRAM.

The Vulkan backend supports `VK_EXT_external_memory_host` to eliminate this copy. The same physical pages that back the CPU's `MemoryMappedFile` mmap of the GGUF file are imported directly into a `VkDeviceMemory` via `VkImportMemoryHostPointerInfoEXT`, and a `VkBuffer` is bound to the import. The GPU compute shader reads the bytes in place.

> **Read this before quoting the import as how weights are loaded.** Until #507/#508 (2026-09-23)
> it never engaged on a real model: every GGUF is mapped read-only, and a read-only mapping is
> refused by the driver. It engages only when **all three** hold — the device is integrated
> ([UMA gate](#uma-gate-507)), the GGUF is mapped copy-on-write via `DOTLLM_GGUF_MAP_COW=1`
> ([below](#the-copy-on-write-requirement-508)), and the tensor's device image *is* its source
> bytes. It is **opt-in and off by default**, and when it does engage it is a trade, not a free
> win: see [the trade-off](#what-the-import-actually-buys-and-costs).

### Code path

```
GgufFile.Open(path)
  ├── MemoryMappedFile.CreateFromFile  (host page table populated lazily)
  │     access = Read by default; CopyOnWrite under DOTLLM_GGUF_MAP_COW=1 — the
  │     ONLY mode the import is accepted from (#508)
  └── DataBasePointer = base + dataSectionOffset

VulkanWeights.Upload(weights)   (and the four hybrid weight loaders, all via
                                 VulkanWeightImportPolicy.TryImport since #508)
  └── for each raw quant block (Q8_0 / Q4_K / Q5_K / Q6_K / F16 / BF16):
        ├── if device is integrated (#507) && device.HasExternalMemoryHost
        │      && !DOTLLM_VULKAN_DISABLE_HOST_IMPORT && the device image IS the
        │      source bytes && bytes >= one import page:
        │     HostVisibleBuffer.TryCreate(device, srcPtr, bytes)
        │     ├── round srcPtr down to minImportedHostPointerAlignment (4 KiB on x86-64)
        │     ├── vkGetMemoryHostPointerPropertiesEXT for HOST_ALLOCATION + HOST_MAPPED_FOREIGN
        │     ├── vkCreateBuffer with VkExternalMemoryBufferCreateInfo in pNext
        │     ├── vkAllocateMemory with VkImportMemoryHostPointerInfoEXT in pNext
        │     └── vkBindBufferMemory at bindOffset = srcPtr - aligned(srcPtr)
        │     → on any failure: fall through to staging path
        └── staging path: vkAllocateMemory device-local + vkCmdCopyBuffer
```

### Feature probe

`VulkanDevice` exposes:

- `HasExternalMemoryHost: bool` — true when the extension is supported AND was enabled at device creation.
- `MinImportedHostPointerAlignment: ulong` — driver-reported page alignment requirement (4096 on x86-64 in practice).

Both come from `VkPhysicalDeviceExternalMemoryHostPropertiesEXT` chained off `vkGetPhysicalDeviceProperties2`. The probe is non-throwing — drivers without the extension or with garbage responses produce `HasExternalMemoryHost = false`.

### Driver-rejection fallback

When the driver rejects a specific import (`vkAllocateMemory` returns `VK_ERROR_INVALID_EXTERNAL_HANDLE`), `HostVisibleBuffer.TryCreate` returns `null` and `VulkanWeights.UploadMatrix` falls through to the staging-copy path. Diagnostic statics make the rejection visible:

- `VulkanWeights.LastUploadFallbackReason` — `"feature_absent"`, `"env_disabled"`, `"null_src"`, or `"import_rejected"`.
- `HostVisibleBuffer.LastImportFailureStage` — the specific Vulkan call that failed (`"vkAllocateMemory"`, `"vkBindBufferMemory"`, etc.), or `"not_integrated_gpu"` for the UMA gate below.
- `HostVisibleBuffer.LastImportFailureCode` — the VkResult error code.

### UMA gate (#507)

Imported host memory is system RAM by construction. On a **discrete** GPU an accepted import would leave every weight in host RAM and read it across PCIe for the model's lifetime — presenting as mysteriously slow inference, not as an error. `VulkanDevice.TrySelectHostImportMemoryType` therefore refuses the import unless `VkPhysicalDeviceProperties.deviceType` is `INTEGRATED_GPU` or `CPU`, and within that still requires a `HOST_VISIBLE` memory type (no "any type" fallback). The decision is a pure static so the discrete-GPU branch is unit-tested on a UMA-only host (`VulkanHostImportMemoryTypeSelectionTests`).

Requiring the chosen type to be `DEVICE_LOCAL` as well as `HOST_VISIBLE` — the originally proposed gate — was implemented and **measured to be wrong on gfx1151**: amdvlk splits the single UMA DRAM into a GTT heap 0 (host-visible, *not* flagged device-local) and a device-local VRAM carve-out heap 1, and `vkGetMemoryHostPointerPropertiesEXT` reports `memoryTypeBits` `0x2222` (foreign memory) / `0xAAAA` (host allocation) — all heap-0 types. The device-local types 2/10 are not importable, so that rule refuses on UMA too. `DEVICE_LOCAL` is driver heap bookkeeping here, not locality.

Set `DOTLLM_VULKAN_DISABLE_HOST_IMPORT=1` to force the staging path even when the driver supports the import. Used by parity tests and to measure the staging baseline in the microbench.

### The copy-on-write requirement (#508)

The import was written in 2026 and **aliased zero bytes of every real model** until #508, on the
pre-existing `VulkanWeights` path as much as on the four hybrid paths #508 added. Every existing
import test passed because it imported `NativeMemory.AlignedAlloc` pages — private, read-write —
while `GgufFile` maps its weights `MemoryMappedFileAccess.Read`. The mechanism was tested; the
thing production does was not.

Measured on gfx1151/amdvlk (`VulkanHostImportMmapAccessModeTests` — same bytes, same size, same
alignment, only the host mapping differing):

| host mapping | verdict |
|---|---|
| anonymous read-write | **accepted** (what every pre-#508 import test used) |
| mmap `Read` | **refused** at `vkAllocateMemory`, `VK_ERROR_INVALID_EXTERNAL_HANDLE` (-1000072003) — what `GgufFile` does by default |
| mmap `CopyOnWrite` | **accepted** |

The same refusal reproduces at 64 MiB with a 544-byte sub-page offset, so it is not a size or
offset effect: **page protection is the discriminator, not the handle type** — both
`HOST_ALLOCATION` and `HOST_MAPPED_FOREIGN_MEMORY` are refused on a read-only view.

`DOTLLM_GGUF_MAP_COW=1` therefore switches `GgufFile` to `MemoryMappedFileAccess.CopyOnWrite`.
It is **opt-in, and the default is unchanged** — that mapping is shared by every backend.
Copy-on-write does *not* duplicate the weights (measured over a 256 MiB mapping: reading every
page adds no private commit; the driver pins without breaking CoW), but it reserves commit charge
equal to the whole file at map time, so a 30 GB checkpoint reserves 30 GB and can fail to map on
a host with a small or disabled pagefile where the read-only map succeeded. `ReadWrite` is not
offered: CoW gets the same acceptance while making it physically impossible for a stray write to
reach the checkpoint on disk.

### Copy-on-write does not save memory; a shared writable alias does (#1190)

The #508 measurement above read *commit charge*, which cannot see a copy-on-write break: a CoW
view's commit is charged when it is mapped. Measuring the **private working set** instead
(`VulkanHostImportMmapAccessModeTests.Import_PrivateWorkingSetCost_ByMapping`, 256 MiB, already read):

| host mapping | Arc iGPU (Intel) | Strix 8060S (amdvlk) |
|---|---|---|
| read-only (what `GgufFile` maps) | refused, `VK_ERROR_OUT_OF_DEVICE_MEMORY` | refused, `VK_ERROR_INVALID_EXTERNAL_HANDLE` |
| copy-on-write view | accepted, **+256 MiB private** | accepted, **+256 MiB private** |
| read-write mapping, read-only view | refused | refused |
| read-write mapping, read-write view | accepted, **+0 MiB** | accepted, **+0 MiB** |

Both drivers lock imported pages for write. On a read-only page that fails; on a copy-on-write page
it privatises the page (a full copy, same cost as staging); only a shared writable page is used in
place. So `DOTLLM_GGUF_MAP_COW=1` imports but saves nothing physical, and it charges commit for the
whole file.

**`DOTLLM_VULKAN_HOST_IMPORT_WRITABLE`** (#1991: stays **opt-in**; `0` disables, `1` enables; a dGPU still refuses the import, #507): when an import from the read-only mapping is
refused, `VulkanWeightImportPolicy.TryImport` retries through `GgufFile.TryMapImportAlias`, a shared
writable view of the same file range (same page-cache pages as the read-only mapping). Real Flint
Q4_1 (26 GB), 485/485 tensors imported, logits bit-identical to staging:

| Strix 8060S, Flint | private WS | prefill pp512 | decode (prose / pp512 tail) |
|---|---|---|---|
| staging (default) | 25.5-26.0 GiB | 558-560 tok/s | 82.8-83.0 / 74.2-74.3 tok/s |
| writable alias | **1.9-2.5 GiB** | 512-517 (-8 %) | 69.4-70.2 / 63.9-64.2 (**-15 %**) |
| `DOTLLM_GGUF_MAP_COW=1` | 25.4-26.0 GiB | 544-547 | 74.3-75.1 / 66.7-67.5 |

(interleaved stg, wr, cow, cow, wr, stg.) On the Arc iGPU the alias also drops the private working set
from 25.7 to 2.2 GiB; its decode A/B is inside the iGPU's run-to-run noise (19-26 tok/s for identical
staged runs). Imported pages live in the GTT heap 0 (memory type 1: host-visible, coherent, not
cached), not the device-local carve-out, which is where the decode cost comes from.

For comparison, llama.cpp master (`0ae0e1976`, Vulkan, `llama-bench -ngl 99`) on the same Strix and file
copies the weights too (`buffer_from_host_ptr` is off in ggml-vulkan): peak private working set
24.1 GiB with `-lm mmap`, 25.2 GiB with `-lm none`; pp512 1633-1670 tok/s, tg64 73.2-73.4 tok/s.

Loaders that never call `TryImport` are not changed by the flag: on Qwen3.6-35B-A3B the attention /
shared tensors import (191 tensors, 1.7 GiB; private WS 23.8 -> 21.9 GiB) but the routed-expert banks
(`VulkanQwen3MoeMoeUpload`) always stage.

Why it is opt-in (#1991 adds a SHA-256 write guard test, `VulkanWeightImportWriteGuardTests`, for the write risk below):

- It opens the checkpoint **for write** (shared). A stray device write would reach the file on disk.
  Weight buffers are bound read-only in every shader, but nothing enforces that in Vulkan.
- A process that holds the file with `FileShare.Read` (llama.cpp, an older dotLLM, a test host) blocks
  the write-open, and the load quietly falls back to staging. While the alias is live, such a process
  cannot open the file. `GgufFile` itself now opens with `FileShare.ReadWrite`, so dotLLM processes
  coexist.
- The decode cost above. It is the memory-for-throughput trade #508 described, now measured.

### #1991: why the writable-alias import is NOT the default (Strix 8060S, 2026-11-25)

Mapping access the driver accepts (re-confirmed in the output of `VulkanHostImportMmapAccessModeTests`, which prints these verdicts but does not assert them): read-only refused
(`vkAllocateMemory` -1000072003); copy-on-write accepted but privatises every page (no saving); shared read-write
accepted and in place. `VulkanWeightImportWriteGuardTests` hashes the file around an imported load + prefill + decode.
An import that was refused although the alias was requested (`DOTLLM_VULKAN_HOST_IMPORT_WRITABLE=1`, integrated device) is counted and logged once per load, when the load's last staging buffer closes (`[dotllm] vulkan host import: N tensors / X MiB refused`); a default load (alias not requested) prints nothing, and a discrete GPU's by-design #507 refusal is not counted.

Penalty investigation, Llama-3.1-8B Q4_K_M, `bench -p 512 -n 64 -r 3`, same session, warm cache (decode tok/s / prefill tok/s):

| arm | host bytes copied | decode | prefill | verdict |
|---|---|---|---|---|
| staging (`..._WRITABLE=0`) | 4402 MiB | 37.1-38.2 | 831-939 | baseline |
| writable alias, type 1 (default pick) | 0 | 30.2-30.8 (-19%) | 561-572 (-33%) | penalty |
| alias, HOST_ALLOCATION handle, type 1 / type 3 (HOST_CACHED) | 0 | 30.5 / 30.6 | 549 / 585 | no change: memory type is not the lever |
| alias, types 5, 7 / foreign type 5 | n/a | refused (mask for a file view is 0x2 foreign, 0xA alloc = types 1,3 only) | | |
| anonymous copy imported, 64 KiB aligned (bounce, diagnostic) | 4684 MiB | 33.9 | 711 | partial recovery |
| anonymous copy imported, 2 MiB aligned (bounce, diagnostic) | 4684 MiB | 37.2 | 833 | full recovery |
| partial mirror: stage attention (736 MiB) / lm_head (411 MiB) | 736 / 411 | 31.1 / 31.3 | 558 / 566 | nothing recovered |
| partial mirror: stage all FFN + embed/head (3666 MiB) | 3666 | 34.8-35.3 | 892-907 | recovers ~prefill; decode reaches ~93% of staging (~63% of the penalty), at 83% of the staging bytes |
| **DirectStorage (#1304)** | **0** (direct to device-local heap) | **37.6-37.8** | **935** | **neutral, load 2.5-4.7 s** |

Findings:
- **Memory type**: a file-backed view is only importable into heap-0 types 1 (uncached) and 3 (HOST_CACHED); device-local types are not offered. Type 3 changes nothing.
- **Page layout is the cause**: the same bytes in anonymous memory recover fully when 2 MiB aligned (and only partly at 64 KiB), so the cost is the physical fragmentation / small fragments of page-cache pages (GPU TLB), not the memory type or the driver path. File views cannot be large-page mapped (`SEC_LARGE_PAGES` is pagefile-backed only; the account also lacks SeLockMemoryPrivilege), so there is no zero-copy fix on this route.
- **Hot-tensor mirror does not work**: the penalty follows bytes read, not a hot subset (attention and head mirrors recover nothing; recovery needs the FFN bytes, which is 83% of the model).
- **DirectStorage is the zero-copy route that is neutral** on Llama (37.7 / 935 vs staging 37.1-38.2 / 831-939) and on Qwen3.6 (42.2-42.9 / 1112-1124 vs staging 41.9-44.1 / 1095-1100), where the alias gives 39.4-40.0 / 931-1017. On Olala (noisy, 25-29 decode) staging 28.7-28.9, DS 24.7-26.8, alias 20.9-26.0: DS is **not** shown neutral there (below staging on every run). The Qwen3.6 and Olala figures have no table rows.
- **MoE routed-expert banks (20.8 GiB on Qwen3.6) still stage**: `UploadRoutedBankResidentQuant` copies the fused `[E,M,K]` tensor byte-for-byte, so the bank is one contiguous range of the GGUF and is a valid candidate for `TryImport`/`DirectWeightStore.TryLoad` (whole bank, below the 2 GiB allocation cap). Not implemented.

Recommendation: keep the alias opt-in; make DirectStorage the Windows UMA default when `dstorage.dll` is present (it needs the offer-to-fetch flow, release artifacts cannot embed it), and route the MoE banks through it.

### What the import actually buys, and costs

On Bonsai 2 27B PQ2_0, a 32 GiB UMA box previously held **13.9 GiB** for the weights: 6.86 GiB of
still-resident mmap plus 7.01 GiB of device-local copy. With the import engaged, **546 of 851
tensors alias instead of copying — 6.70 GiB** (the remaining 305 are 1-D norm/bias vectors held
as managed `float[]`, which have no mmap to alias). Nemotron-Nano-9B-v2 Q4_K_M: 101 of 341
tensors, 2.20 GiB. Both are GGUF-metadata censuses, no GPU (#508 commit `c5ba864e`).

Against that, an imported weight is read from a host-visible heap rather than a device-local one,
and on gfx1151 that was measured to cost roughly **10-13% decode throughput** (#508 acceptance
run, 2026-09-23 — **that number is not recorded anywhere in the tree; re-measure before quoting
it further**). So this is a memory-for-throughput trade, which is the other reason it is opt-in
rather than default-on: take it when the model would not otherwise fit, not to go faster.

Composition with #438 (stage, then unmap the GGUF) is explicit — you cannot unmap pages you have
imported. `VulkanWeightImportPolicy.MayReleaseWholeHostMapping` is true iff nothing imported;
`StagedSourceRanges` lists the ranges that are dead after upload so a UMA load with live imports
can still release those page-wise. `DOTLLM_VULKAN_MEM_TRACE=1` prints the ledger.

### Known driver behavior

| Driver | Strix Halo / gfx1151 | Other |
|---|---|---|
| amdvlk (Windows) | Advertises extension. **Rejects read-only** `MemoryMappedFile` pages at `vkAllocateMemory` (`VK_ERROR_INVALID_EXTERNAL_HANDLE`) under *both* handle types; **accepts** the same file mapped `CopyOnWrite`, and accepts `NativeMemory.AlignedAlloc` heap pages. See [the copy-on-write requirement](#the-copy-on-write-requirement-508). | — |
| Mesa radv (Linux) | Expected to accept foreign-memory imports of mmap'd ranges (unverified on this hardware). | Same on RDNA2/3. |
| NVIDIA proprietary | Accepts `HOST_ALLOCATION_BIT_EXT` for both mmap'd and heap pages on post-Pascal generations. | — |
| Intel ANV | Accepts `HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT` for mmap'd ranges. | — |
| MoltenVK | Implements via Metal `MTLBuffer.contents`; accepts mmap'd ranges. | — |

Every row except amdvlk records an *expectation*, and none of them has been retested against the
read-only-vs-copy-on-write distinction #508 found, so treat "accepts mmap'd ranges" as
"accepts *some* mmap'd ranges" until measured.

The framework always loads correctly whichever way this goes: the staging fallback fires per
tensor, so the import is opportunistic, never load-bearing. What #508 changed is that it is now
*reachable* on Strix Halo (via `DOTLLM_GGUF_MAP_COW=1`) rather than waiting on a driver change —
the earlier "the win arrives when the driver matures or when Linux Mesa radv is used" was wrong
about the cause: the refusal was the read-only mapping, not a driver defect.

### Weight arena: one allocation per tensor is not free (#1174)

amdvlk on gfx1151 rounds every `vkAllocateMemory` between about 4 and 64 MiB up to a 2 MiB page. Nemotron 3.5 Bolt
uploads 349 such tensors (4,044 MiB), and they cost **293 MiB** of process GPU memory beyond the bytes requested;
replaying the exact allocation sizes with nothing else reproduces it (`DOTLLM_MEM_PROBE=1` prints `wddm(own)` and
`untracked`, the part of the WDDM counter our own allocations do not explain). llama.cpp places tensors inside a few
large buffers and pays none of it.

`VulkanWeightArena` binds each tensor's own `VkBuffer` into a shared 64 MiB slab (a multiple of the 2 MiB page);
tensors of 64 MiB or more keep a dedicated allocation. Kernels see an ordinary buffer. Sub-buffers report
`IsHostVisible = false`, so host transfers stage instead of mapping memory another tensor shares. The Nemotron-H
loader uses it; `DOTLLM_VULKAN_WEIGHT_ARENA=0` restores one allocation per tensor.

### Scope and anti-goals

- **Scope**: raw quant-block weight uploads — whichever formats *the loader in use* keeps packed on device. For the dense `VulkanWeights` path that is every `QuantizationType` except Q4_0, Q4_1 and Q5_1; the four hybrid loaders each keep a strictly narrower set (see the per-loader table in [QUANTIZATION.md](QUANTIZATION.md#vulkan-backend-coverage)). When the contraction axis is aligned to the format's group size and the matrix is kept on device verbatim, the upload is a candidate for zero-copy import. Since #508 the decision lives in `VulkanWeightImportPolicy.TryImport`, used by all five weight loaders — `VulkanWeights`, `VulkanQwen3MoeHybridWeights` (Qwen3-MoE-hybrid, Bonsai 2 / Qwen3 hybrid dense, dense MTP head), `VulkanQwen3HybridDenseWeights`' packed PQ2_0 token embed, `VulkanNemotronHWeights`, and `VulkanMamba3Weights` — not just `VulkanWeights.UploadMatrix`.
- **Also in scope (#147)**: raw-quant routed-MoE banks (the GGUF fused-expert tensor is expert-contiguous with exactly the packed bank's per-expert stride, so the whole bank imports as one range — `VulkanWeights.UploadRoutedBankWhole`), and the QUANTIZED token-embed source feeding the GPU-side dequant (see below).
- **Out of scope**: anything whose device image is *not* its source bytes — a host dequant, widen or convert — cannot be zero-copy imported, and nor can a tensor smaller than one import page (a whole `VkDeviceMemory` object to save a few hundred bytes, against a finite `maxMemoryAllocationCount`). Note this is narrower than "F32 uploads": an **F32 source reaches the device byte-for-byte even on the widening arm**, so it is an import candidate (#508); what is excluded is the norm/bias vectors held as managed `float[]`, which have no mmap to alias. Also excluded: Gemma-4 fused `gate_up` banks (gate/up rows interleave per expert — the packed W1/W3 layout differs from the source) and the repacked/scale-folded Gemma-4 down banks. KV-cache and forward-pass scratch buffers are device-local (written by kernels, no host alias).
- **Not changed by default**: the CPU GGUF loading path. The `MemoryMappedFile` is the source of truth and the Vulkan import path reads the same pages. The one exception is the mapping's *access mode*: `DOTLLM_GGUF_MAP_COW=1` makes `GgufFile` map `CopyOnWrite` instead of `Read`, which every backend then shares. That is why it is opt-in and why its commit-charge cost is documented above — the CPU path gains nothing from it.

### Microbench

```
dotnet run --project benchmarks/DotLLM.Benchmarks -c Release -- profile-vulkan-host-import --gguf path/to/model.gguf
```

Reports wall time and process RSS delta for both staging and host-import paths, plus the per-matrix import success/fail breakdown. Default model: TinyLlama-1.1B Q8_0 from HuggingFace. **Run it with `DOTLLM_GGUF_MAP_COW=1`** — without that the GGUF is mapped read-only, every import is refused, and both arms measure staging.

```
dotnet run --project benchmarks/DotLLM.Benchmarks -c Release -- profile-vulkan-load --gguf path/to/model.gguf [--no-forward]
```

Load-path profiler (#147): one end-to-end `VulkanTransformerModel.LoadFromGguf` per process, reporting
gguf-open / model-load / first-forward wall time, peak commit + working set, upload-path counters
(zero-copy vs staging, embed-dequant path, import-rejection stage/VkResult) and a SHA-256 over the
first-forward logits row — the load-parity gate for load-path changes.

## Vulkan Load-Path Staging (bounded, persistently mapped) and Memory-Pressure Retry

**Bounded staging (issue #147, the #146 root-cause fix).** Weight uploads stream through a single
`VulkanStagingBuffer`: capacity `min(largest single upload, DOTLLM_VULKAN_STAGING_MB)` (default
64 MiB), mapped ONCE for the whole load. Tensors larger than the cap stream through it in chunks
(raw bytes, managed float spans, or row-chunked host dequant), each chunk fence-waited before reuse.
A dedicated 256 KiB vec-staging buffer carries norm/bias/scale vectors so KB-scale uploads never
touch the matrix staging buffer. Peak host commit attributable to staging is therefore bounded by
the cap regardless of model size, and there are zero re-maps after construction. All per-arch
uploaders (`VulkanWeights`, NemotronH, Qwen3-MoE-hybrid, Mamba-3, `VulkanQwen3MoeMoeUpload`) use it.

**GPU-side token-embed dequant (issue #147).** For Q4_K / Q6_K embed tables (the llama.cpp `*_K_M` /
IQ4 file types) the raw quantized bytes go to the device (zero-copy imported when the driver allows,
else streamed at their quantized size) and a one-time `q4_k/q6_k_dequant_f32` compute dispatch
expands them into the device-local F32 gather table — the host never materialises the
`vocab × hidden × 4` F32 image. The shaders mirror the CPU oracle's op order and are
`precise`-qualified, so the table (and therefore first-forward logits) is BIT-IDENTICAL to the CPU
path. `DOTLLM_VULKAN_DISABLE_EMBED_GPU_DEQUANT=1` forces the legacy CPU dequant (parity-test escape
hatch); `VulkanWeights.LastTokenEmbedDequantPath` reports which path fired. Other embed source types
(Q8_0 / F16 / F32, and the NemotronH / Qwen3-hybrid / Mamba-3 embeds) keep the streamed CPU dequant.

**Memory-pressure retry (issue #146, retained as a safety net).** On Windows/WDDM a `vkMapMemory`
must make the **entire** allocation host-resident (residency is allocation-granular, not
range-granular). Before #147 the staging buffer was sized for the largest single upload — the
token-embed F32 dequant at `vocab × hidden × 4` bytes (≈1.6 GB for Llama-3.2-3B, ≈2.1 GB for
Llama-3.1-8B) — and re-mapped for every staged upload, so under system memory pressure the map
failed transiently (`VK_ERROR_MEMORY_MAP_FAILED`, ~2/15 heavy back-to-back loads on Strix Halo).
The bounded staging removes that trigger; the retry remains for genuine pressure on allocations.

All Vulkan maps route through `VulkanDevice.MapMemoryWithRetry`, and `AllocateInternal` wraps its
allocation (including the device-local fallback enumeration) in the same policy: on a transient
result (`-1` host OOM, `-2` device OOM, `-5` map failed) the call is retried with exponential backoff
(25/100/400/1600 ms, 4 retries by default). Non-transient errors (device lost, invalid handle) throw
immediately.

- `DOTLLM_VULKAN_MEM_RETRIES=N` — retry count (0 disables, max 8; default 4).
- `DOTLLM_VULKAN_MEM_DIAG=1` — dumps the heap/type table to stderr on the first retry.
- Each retry logs a `[vulkan-mem]` warning to stderr with the failing site and byte size.
- Stress regression: `DOTLLM_VULKAN_STRESS_LOAD_CYCLES=N` enables the load/dispose cycle test in
  `VulkanMemoryPressureRetryTests`.

### Vulkan: 2-8-row (MTP verify / short batch) fast paths (#876)

A 2-row forward of the real qwen4exp file (UD-Q4_K_XL, Strix Halo) used to cost 2.9x a 1-row forward (57 -> 166 ms; 5 rows 225 ms). Split-submit stage timing (`VulkanQwen4ExpTransformerModel.StageProfile`, `TakeStageTimes()`) showed the "fixed ~100 ms step" was not one thing but every dense projection falling off its GEMV onto a prefill-shaped kernel the moment `seqLen > 1`: the F32 hyper-connection inject (M = 4, K = 10240; the 64x32 tiled GEMM ran it on ONE workgroup, 43 -> 5 ms/forward), the Q8_0 GDN / attention / hc / output projections and the F16 shared-expert down (128x128 coopmat GEMM tiles, 2-3x a GEMV each), the F32 router / alpha / beta, plus one submit + fence wait per half-layer (98 per forward). New kernels read each weight once for all N rows: `matmul_f32_gemv_multi`, `matmul_f16_gemv_multi`, `matmul_q8_0_mmvq_multi` (N = 2..8, N a specialization constant; Q8_0 column c uses the 1-row MMVQ's per-row accumulation order), and `moe_indexed_matmul_q4_k_mmvq_xdiv_mr` / `moe_indexed_matmul_q5_1_mmvq_mr` (NR output rows per workgroup, header loaded as 4 words instead of ~10 byte loads: gate/up n = 50 cells 392 -> 220 us, ~210 GB/s, i.e. bandwidth bound). Forwards of at most 16 rows now stay in one command buffer (`DOTLLM_VK_Q4E_SPLIT_ABOVE`). Result on the real file (interleaved, same session): 2 rows 1.1x, 3 rows 1.3x, 4 rows 1.5x, 5 rows 1.7x, 8 rows 2.4x a 1-row forward. What is left is the routed experts themselves: ~7 ms/row of expert bytes at the memory roofline (an expert-grouped coopmat path at 2-15 rows measured the same, so it is not enabled).

Switches: `DOTLLM_VK_SMALLROW_GEMV=0` (all of the above, A/B), `DOTLLM_VK_MOE_MR=0|<n>` (multi-row MoE variants), `DOTLLM_VK_MOE_MR_MIN_ROWS=1` (also use the multi-row MoE kernels for single-token decode: -9% 1-row forward on the real file, off by default so decode numerics stay unchanged). The model is numerically chaotic at the ULP level (hyper-connection residual + 512-expert routing): ANY kernel change moves a short prompt's final-position KL by 1e-3..1.5e-2 (the shipped kernels vs the old multi-row path and vs the 1-row path measure 2e-3..1.4e-2 on four real prompts, top-1 unchanged; the 13-token prompt reached 1e-1 once with the new dense paths but the one-row MoE kernels), which is also the size of the gap between the old multi-row path and the 1-row path; forwards are deterministic run to run (self-KL exactly 0), so repeats add nothing, so parity is asserted per kernel (`VulkanSmallRowKernelTests`, a few ULP vs the single-column kernels) and per model against the CPU oracle with record-time path counters (`VulkanQwen4ExpSmallRowTests`). `benchmarks/Qwen4ExpRowProbe` is the model-resident driver used for the measurements (jobs dropped in a directory, so the 160 s load is paid once).

## Future Work

- ~~**Flash Attention**~~: done (CUDA `attention_flash_mma*`, Vulkan coopmat flash + split-KV)
- **Fused Quantized GEMM**: Custom PTX kernels for Q4_K × FP16 (Marlin-style or MMQ-style) to eliminate per-projection dequant overhead during prefill
- **Multi-GPU** (Step 51): NCCL-based tensor parallelism
- **Fatbin distribution**: Pre-compiled SASS for common architectures to eliminate JIT overhead
- **Mesa radv host-import validation**: confirm Linux Mesa radv accepts mmap'd GGUF pointers via `HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT`, and in particular whether it needs the `DOTLLM_GGUF_MAP_COW=1` mapping that amdvlk does (#508) or accepts a read-only one. If it accepts read-only, zero-copy works on Strix Halo Linux without the CoW commit-charge cost.
- **NVIDIA dGPU host-import rejection** (#147 follow-up): on an RTX 3060 the driver accepts the
  `vkGetMemoryHostPointerPropertiesEXT` query but rejects the subsequent `vkAllocateMemory` with
  `VK_ERROR_OUT_OF_DEVICE_MEMORY` (not `VK_ERROR_INVALID_EXTERNAL_HANDLE` as on Strix Halo amdvlk) —
  a different rejection point/code than the iGPU finding, consistent with dGPUs not being able to
  serve arbitrary non-pinned mmap'd host pages as `DEVICE_LOCAL` over PCIe. Expected to remain
  dormant on dGPUs; the payoff is UMA-specific. See `.perf-runs/vulkan-load-147/README.md` addendum.
- **Vulkan K-quant routed-MoE raw-view coverage** (#147 follow-up, resolved by #191):
  `VulkanWeights.MoeRoutedRawDeviceQuantType` now recognizes Q4_K/Q5_K/Q6_K routed expert banks
  (`W1`/`W2`/`W3`) in addition to Q8_0/F16(+coopmat) — the common `*_K_M` DeepSeek-family case.
  `VulkanTransformerModel.LoadFromGguf` now calls `VulkanWeights.CanSkipMoeF32HostDequant` to
  preflight every MoE layer's routed banks against this same resolver before opting into
  `skipF32MoeDequant: true`, falling back to the safe F32 host-dequant default whenever any bank
  wouldn't resolve to a supported raw-quant device type (avoids the CUDA-parity flag silently
  zero-filling `W1`/`W2`/`W3` for an unsupported quant type). `RecordMoeIndexedMatmul` now dispatches
  Q4_K/Q5_K/Q6_K routed banks through `MoeIndexedMatmulQ4_K/Q5_K/Q6_KF32Kernel` unconditionally
  whenever the model has MoE layers (previously the Q4_K kernel was only ever constructed under
  `Gemma4DualFfn`, so a non-Gemma4 model's K-quant routed banks always fell back to F32 upload).

See [ROADMAP.md](ROADMAP.md) Phase 4 for the full plan.

### Vulkan: token-embedding table larger than maxStorageBufferRange (#772)

The widened F32 token-embedding table of `Qwen3HybridDense` (`VulkanQwen3HybridDenseWeights`) is held as row-chunk buffers (`VulkanChunkedRowTable`), each at most the device's queried `maxStorageBufferRange` (4 GiB - 1 on RADV/AMD). Qwen3.8-27B (248320 x 5120 x 4 B = 5.08 GB) loads as 2 chunks; a table that fits is a single chunk (unchanged path). The gather is the same per-token `vkCmdCopyBuffer`, source chunk = `id / rowsPerChunk`. The LM head stays packed (Q6_K ~1 GB) and is bound whole. Since #779 the same table also backs the standard `VulkanWeights` embedding (when it would not stay Q8_0-resident), the Qwen3-MoE-hybrid table and the MTP head-local table. Still single-buffer: Mamba3 and Nemotron-H (small vocab x hidden). `DOTLLM_VULKAN_EMBED_CHUNK_LIMIT_BYTES` forces a smaller limit on a real model for diagnosis. CUDA/CPU have no 32-bit range limit (64-bit pointers). Test hook: `VulkanChunkedRowTable.LimitOverrideBytes`.

## Windows DirectStorage weight load (Vulkan, #1304)

**Default on Windows UMA (#1994)** when `dstorage.dll` is present (`DOTLLM_VULKAN_DIRECT_STORAGE=0` opts out, `=1` forces it on any device; discrete GPUs keep staging by default). It loads as-is weight tensors **from the GGUF file straight
into device-local memory**: DirectStorage reads the file range into a shared D3D12 default heap, and Vulkan imports that heap
(`VK_KHR_external_memory_win32`, `D3D12_HEAP` handle type) as an ordinary device-local allocation. Tensors are sub-buffers of
those heaps, like a `VulkanWeightArena` slab. Pure C#: hand-rolled COM vtable interop (`src/DotLLM.Vulkan/DirectStorage/`), no
native shim; only Microsoft's `dstorage.dll` / `dstoragecore.dll` are native (Windows-only conditional `PackageReference`
`Microsoft.Direct3D.DirectStorage`, copied next to the assembly in local/dev builds).

**Licensing - the DLLs are not redistributed by default.** The DirectStorage SDK licence lets you redistribute exactly those two
unmodified DLLs, but only if you (b.i) add significant functionality of your own, (b.ii) require distributors and end users to
accept terms that protect Microsoft at least as much as its own, and (b.iii) indemnify Microsoft against claims arising from the
distribution or use of your application. Release builds therefore set `DotLLMBundleDirectStorage=false` (`release.yml`): NuGet
packages and the CLI/Tray bundles contain no Microsoft binaries. To use the feature, add the `Microsoft.Direct3D.DirectStorage`
package to the host application, or copy the two DLLs next to the executable (the feature then accepts Microsoft's terms for you, as a
developer/user). Anyone building their own bundle with the DLLs inside takes on section 2.b themselves.

**Default A/B (#1994, Strix 8060S, `bench -p 512 -n 64 -r 3`, interleaved runs, "staging" = `DOTLLM_VULKAN_DIRECT_STORAGE=0`):**

| model | host-copied MiB staging -> default | device live heap1 MiB | load s | decode tok/s | prefill tok/s | peak commit MiB |
|---|---|---|---|---|---|---|
| Llama-3.1-8B Q4_K_M (4 pairs) | 4402 -> 0 | 6589 -> 6620 | 4.0-5.5 -> 2.4-4.7 | 32.3-37.4 -> 34.4-37.0 | 699-1013 -> 897-1008 | 124-171 -> 123-204 |
| Qwen3.6-35B-A3B UD-Q4_K_M (4 ABBA pairs, final review) | 21013 (2352 tensors + 18662 banks) -> 515 | 22892 -> 22901 | 12.6-23.3 -> 13.9-16.7 | 46.7-48.2 -> 47.1-48.6 | 1287-1355 -> 1310-1402 | see below |
| Olala q8_0-safe2 (4 pairs) | 6534 -> 0.4 | 6651 -> 6750 | 5.5-9.1 -> 3.7-7.3 | 23.2-29.3 -> 25.3-28.9 | 258-315 -> 269-328 | 1751-1925 -> 718-734 |

Greedy text (48 tokens, temp 0) is byte-identical between staging and the default on all three models. Qwen3.6: 20,499 MiB read directly
(banks included), 515 MiB still staged. The default is within run noise on all three. An earlier 2-pair Qwen3.6 run read 1-5% lower prefill
and ~2% lower decode; the 4-pair same-session re-measure has the default level or slightly ahead.

Peak commit (process `PeakPagefileUsage`, kernel-tracked; device-local memory is not charged to it): Qwen3.6 staging **24330-24406 MiB ->
DirectStorage 3918-3927 MiB** (the staging arm's 20 GiB peak is real host memory). The part DirectStorage itself adds scales with
`DOTLLM_VULKAN_DS_STAGING_MIB`: 16 / 64 / 256 MiB gave 3748 / 3917 / 4681 MiB, about 4x the ring size. Llama `run`: 7732 -> 2601 MiB.
The Llama/Olala "peak commit" column above was sampled differently (polled during the run) and is not comparable with these figures.

**Offer at startup.** On Windows x64/ARM64, when `dotllm run|chat|bench|serve` is started from an interactive terminal and `dstorage.dll` cannot be found, the CLI offers to fetch `Microsoft.Direct3D.DirectStorage 1.3.0` from NuGet (`DirectStorageInstaller`). It downloads the package, checks it against a pinned SHA-256, prints Microsoft's `LICENSE.txt`, and only after the user types `yes` extracts the two DLLs (plus the licence) to `~/.dotllm/native/directstorage/1.3.0/{arch}` (`DOTLLM_DIRECTSTORAGE_DIR` overrides the location). A "no" is remembered in `~/.dotllm/native/directstorage/declined`; `DOTLLM_NO_PROMPT=1` suppresses the offer, and redirected or non-interactive runs never see it. The installed copy is found automatically, but weight loading uses it by default on integrated GPUs (#1994). Non-interactive runs (service, CI, the tray-launched server) are never prompted and never download: the CLI prints a one-line hint, and the load prints a warning with the bytes copied through host memory. Contiguous MoE expert banks (`[E,M,K]` ranges, `VulkanQwen3MoeMoeUpload`) go through the same tier (`TryLoadDirect`), skipping the device-side pre-allocation.

Why it exists (#1250, spike `tools/d3d12-vk-import-spike`): importing the mmap'd file pages (read-only, copy-on-write or writable
alias) cannot match device-local speed under weight reuse - file-backed host pages ran ~2x slower than device-local in a reuse
micro-benchmark (Qwen3.8 dense pp512 -52%, MoE models unaffected) - while a D3D12 default heap imported into Vulkan runs at
device-local speed, and the load leaves no process-private or page-cache duplicate (rule 3).

```
VulkanWeightImportPolicy.TryImport(device, srcPtr, bytes)        (every weight loader goes through it)
  └── DirectWeightStore.TryLoad            (first tier; >= 64 KiB; Windows UMA + dstorage.dll, or DOTLLM_VULKAN_DIRECT_STORAGE=1)
        ├── GgufFile.TryResolveFileRange   srcPtr -> (file, offset)
        ├── place: tensors >= 16 MiB get an exactly-sized heap, smaller ones are first-fit into 128 MiB slabs
        ├── D3D12 CreateHeap(DEFAULT, SHARED) + placed buffer resource + CreateSharedHandle   (adapter matched by Vulkan LUID)
        ├── VulkanDevice.TryImportD3D12Heap  vkAllocateMemory(VkImportMemoryWin32HandleInfoKHR), strictly device-local type
        └── DirectStorage EnqueueRequest(file -> buffer, 16 MiB requests) + Submit      (asynchronous)
  VulkanStagingBuffer.WaitAll / Dispose  ->  DirectWeightStore.WaitAll (fence) / Seal   (a failed read throws: weights incomplete)
  any decline (reason in the load log) -> the existing import / staging paths, unchanged
```

- **Fallbacks, never errors:** not Windows, no `VK_KHR_external_memory_win32`, `dstorage.dll` missing, adapter/LUID not matched,
  file held open for write elsewhere (sharing violation), heap creation fails, tensor repacked/converted (those never reach
  `TryImport`). `DOTLLM_VULKAN_DISABLE_HOST_IMPORT=1` also disables the tier.
- **Double charge and the large-model limit (#2044):** a shared heap is charged twice while both sides hold it: once as the D3D12
  heap and once as Vulkan's import of it (measured on Strix Halo: D3D12 `QueryVideoMemoryInfo` local usage 85 GiB for 42 GiB of
  heaps). The D3D12 device is removed (`0x887A0007` DEVICE_RESET, seen as `CreateHeap/CreatePlacedResource 0x887A0005`, then
  Vulkan `OUT_OF_DEVICE_MEMORY`) at ~85 GiB of a 101 GiB budget, which a 49 GiB model (Nemotron-3.5-Bolt 74B Q4_K_M) hit twice
  over by heap #241. Two measures: (1) the D3D12 heap + resource of a dedicated heap are released once its reads landed (every
  `DOTLLM_VULKAN_DS_RETIRE_MIB`, default 2048, and for everything at `Seal`; Vulkan's import keeps the allocation alive), so steady
  state is 1x and the peak is one retire window; (2) before each heap, D3D12 usage + 2 x heap must stay within
  `DOTLLM_VULKAN_DS_BUDGET_PCT` (default 75) of the DXGI budget, otherwise the tensor is declined with
  `d3d12_budget(...)`, and it takes the staged path (page-cache read through the 2 x 32 MiB
  Vulkan staging ring: a host copy, not zero-copy; Bolt measured 90.6 s vs 33-35 s direct). Bolt 49.3 GiB now loads fully direct in
  33-35 s with D3D12 usage 49.9 GiB at seal (was: device removed after 40-43 GiB, twice).
- **Declined tensors warn loudly (#2044, rule-3 sign-off 2026-11-27):** the staged fallback copies through host RAM, allowed only
  when the budget admission declines a heap. Each model load prints ONE `[dotllm] WARNING: DirectStorage declined N tensors (X MiB); Y MiB of
  weights were staged through host memory ... Reason (first): d3d12_budget(usage .. + 2 x .. exceeds P% of .. MiB). Raise
  DOTLLM_VULKAN_DS_BUDGET_PCT ...` line at warning level (no trace env needed; the ledger is reset per load). `dotllm bench --json` carries
  `direct_storage_declined_tensors` and `host_staged_bytes` (0 off Vulkan). Bolt does not take this path by default.
- **One host buffer:** DirectStorage's own bounded staging ring (`DOTLLM_VULKAN_DS_STAGING_MIB`, default 64), created per load and
  freed at `Seal`. Signed off by the user on 2026-10-26.
- **Load log:** `DOTLLM_VULKAN_MEM_TRACE=1` prints `N tensors / X MiB direct-storage (M declined, first: reason)` next to the
  aliased and staged totals.
- **Lifetime:** each heap is freed (Vulkan memory, then the D3D12 resource and heap) when its last tensor is disposed.
- **Measured (Strix 8060S, Qwen3.8-27B Q4_K_M, interleaved):** process private 19.1 GiB -> 0.87 GiB, device heap 18,276 -> 18,339 MiB
  (+0.3%, slab tails), load 14.8-15.8 s -> 9.7-11.8 s, decode 10.4-10.5 -> 10.3-10.4 tok/s, pp512 within noise. Greedy text identical
  on Qwen3.8, Bolt and Flint. Bolt: process private 21.8 -> 0.79 GiB, heap equal, pp512 466 -> 512, tg equal. Flint: private 24.2 -> 0.7 GiB,
  heap +123 MiB (0.5%), pp512 ~1820 -> ~2110, tg equal, load 19.3 -> 14.6 s (`DOTLLM_MEM_PROBE=1` adds seconds of page census to a
  load and distorts load-time A/Bs; staging ring 32-512 MiB and request size 4-128 MiB made <= 1 s difference, so the defaults stand).
  Details: #1304 and #1250.
- **Committed-resource route for drivers that cannot import heaps (#2490, Intel Arc).** The Intel Arc driver (Meteor Lake, Windows)
  reports a D3D12 heap handle as not importable (`vkGetPhysicalDeviceExternalBufferProperties` features 0, and an empty memory-type
  mask from `vkGetMemoryWin32HandlePropertiesKHR`), so every tensor used to be declined with `no_device_local_type(bits=0x0)` and the
  whole model was staged (14.2 GiB Glimmer, 21.6 GiB Qwen4). The same driver reports a D3D12 **resource** handle as importable,
  dedicated-only, into memory type 0 (DEVICE_LOCAL, the type a staged weight uses). On the first heap refusal with an empty mask the
  store switches to one shared committed buffer resource per tensor, imported as a dedicated allocation
  (`VulkanDevice.TryImportD3D12Resource`); the imported buffer is the tensor buffer (no slab carving, since a dedicated allocation
  binds one buffer). Budget admission, mid-load retire and `Seal` treat each resource like a dedicated heap. A device whose heap
  import works (Strix Halo) never reaches the switch. `DOTLLM_VULKAN_DS_COMMITTED=0` keeps the old behaviour (decline, then stage),
  `=1` forces committed resources on any device that can import them (tests). The load prints
  `[dotllm] DirectStorage: N tensors (X MiB) loaded into D3D12 committed resources (this driver cannot import D3D12 heaps: ...)`,
  and the decline reason now names both masks (`no_importable_device_local_type(buffer=0x.., d3d12_heap_handle=0x..)`).
  Probe: `ArcDirectLoadProbeTests` (`DOTLLM_T5_PROBE=1`).
  Measured on the Arc (#2491, A = `=0` staged vs B = committed, A B B A):
  - peak process private 15.7 -> 1.1 GiB (Glimmer 30B Q4_K) and 23.9 -> 2.9 GiB (Qwen4-35B-A3B);
  - host-staged 14.2 GiB -> 0 and 21.1 GiB -> 42.7 MiB;
  - pp512 and tg unchanged within noise, and greedy text identical on 4/4 prompts;
  - load time is not root-caused (#2497): committed loads were Glimmer 14.1-61.1 s (mostly about 60 s) and Qwen4 31-117 s.
    Staging took 33-58 s from a warm page cache, and 45.9 s for Glimmer from a cold one (a fresh unbuffered copy; the
    standby list grew by the file's 14.3 GiB during that load).
  - Batch loads carve every committed resource before any read is enqueued, so retirement runs only before the first carve
    (a retire mid-carve would release a resource that has not been read yet; `Batch_BudgetAdmissionMidBatch_NeverRetiresCarvedResources`).
