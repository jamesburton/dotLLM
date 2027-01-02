# KV-Cache — dotLLM

## Purpose

The KV-cache stores previously computed key and value vectors for all layers, so each decode step computes and appends K/V only for the new token. Attention still reads the cached history: a decode step takes work proportional to the context length, and processing a full causal sequence has quadratic attention work in its length.

Resumable single-sequence use of a cache (pause, observe, roll back, resume) and which caches can be cut back: see [GENERATION_SESSION.md](GENERATION_SESSION.md).

## Memory Consumption

Llama 3 8B, FP16, 2048 tokens:
```
2 (K+V) × 32 layers × 8 KV heads × 128 head_dim × 2048 tokens × 2 bytes
= 268,435,456 bytes = 256 MiB
```
For uniform full-attention layers, this scales linearly with sequence length and batch size. Per-layer KV widths and sliding windows change the total. The CPU `SimpleKvCache` stores separate K and V FP32 buffers per layer in position-major rows `[capacity, kvStride]`, where `kvStride = numKvHeads × headDim` for that layer; windowed layers retain only their configured recent rows. Other cache implementations can use different layouts and precision.

### Quantized KV-Cache Memory

Quantizing the KV-cache to Q8_0 or Q4_0 reduces memory by 3.8-7.1x vs FP32,
enabling long-context inference on memory-constrained systems.

Effective bytes per element (including 2-byte scale per 32-element block):

| Format | Bytes/element | Compression vs FP32 |
|--------|---------------|---------------------|
| FP32   | 4.000         | 1.0x                |
| FP16   | 2.000         | 2.0x                |
| Q8_0   | 1.0625        | 3.8x                |
| Q4_0   | 0.5625        | 7.1x                |

KV bytes per token (K+V, one layer, `kvStride = numKvHeads * headDim`):

| Model shape       | KV heads | head_dim | FP32   | Q8_0   | Q4_0   | K8V4   |
|--------------------|----------|----------|--------|--------|--------|--------|
| Qwen3.5 27B Dense  | 4        | 128      | 4096 B | 1088 B | 576 B  | 832 B  |
| Llama 3 8B/70B     | 8        | 128      | 8192 B | 2176 B | 1152 B | 1664 B |

Example: Qwen3.5 27B, 64 layers, 64K context:
- FP32: 16.4 GB
- Q8_0: 4.4 GB (3.8x savings)
- K8V4: 3.3 GB (5.0x savings)
- Q4_0: 2.3 GB (7.1x savings)

See `.docs/kv_quant_memory_estimates.md` for per-hardware breakdowns (hybrid
GPU/CPU split, T5500/Framework/Strix targets).

## Simple KV-Cache (Phase 1)

Pre-allocated contiguous buffer per sequence:
```
K_cache[layer][kv_head][max_seq_len][head_dim]  — FP16
V_cache[layer][kv_head][max_seq_len][head_dim]  — FP16
```
Simple indexing: `K_cache[layer][head][pos] = new_K`. Wastes memory for short sequences.

### Hybrid-aware geometry (issue #839)

For hybrid models (`ModelConfig.HybridLayout` set: Qwen3.5/3.6/3.8 GDN, Nemotron-H, Qwen4-Exp) only the attention layers hold K/V.
`KvGeometry.FromConfig` therefore allocates **slots for attention layers only**, in layer order (slot k = k-th attention layer — the
`kvSlotForLayer` convention every hybrid forward pass, CPU/Vulkan/CUDA, already uses). The geometry exposes the map:
`HasLayerSlotMap`, `SlotOfLayer(modelLayer)` (-1 for a recurrent layer), `ModelLayerCount`; `LayerCount` is the **slot** count and
`KvStrideOf(slot)` takes a slot. `KvGeometry.SlotCount(config)` is the allocation-free slot count (use it instead of
`config.NumLayers` anywhere a cache or handoff is sized). A 1-in-4 hybrid (Qwen4-Exp: 12 of 48) allocates 4x less KV; dense models
are unchanged (`HasLayerSlotMap == false`, identity map). Vulkan (`VulkanNemotronHKvCache`) and CUDA (`CudaNemotronHKvCache`) hybrid
caches were already sparse; the CPU `SimpleKvCache` / `QuantizedKvCache` / `TurboQuantKvCache` / `TurboQuantInPlaceKvCache`, the hybrid CPU-tail cache of the
split Qwen3-hybrid model, the KV handoff paths and the CLI memory estimate now agree with them.

### Vulkan hybrid KV: element format and lazy growth (issue #898)

`VulkanNemotronHKvCache` (shared by the Vulkan Nemotron-H, Qwen3.5/3.6/3.8 hybrids and Qwen4-Exp) takes two opt-in constructor arguments, both OFF by default so existing models are
untouched: `storage: VulkanKvStorage.F16` (K/V rows written by a convert kernel, 2 bytes per element; read by the Qwen4-Exp QSA gather kernel and,
since #1102, by the `_kvf16` attention twins the dense hybrid selects; see the next section) and `lazy: true` (buffers start empty and `EnsureCapacity(positions)` reallocates layer by layer, 25 % / >= 1024 positions at a time, copying the live prefix).
`MaxLength` is the logical limit, `AllocatedLength` the physical one. After `EnsureCapacity` returns true the CALLER must drop every descriptor cache that may name the freed buffers
(handles are recycled; a stale cached set reads zeros without any error). Qwen4-Exp does this in `ForwardCore` before recording (`EnsureContext`), for the sequence's K/V and its indexer
state. Switches and measurements: [ATTENTION.md](ATTENTION.md), "Lazy growth and F16 K/V".

#### Growable caches for a continuing session (issue #1100)

The engine grows a sequence's KV with `IKvCache.TryGrowTo` when a recurrent-prefix hit needs more positions than the cache
was made with (a growing chat session needs that on almost every turn). The Vulkan cache used to keep the interface default
(never grows), so on Vulkan every turn after the first missed its prefix, and after #1093 a long one was refused.

- **`TryGrowTo(n)`** raises `MaxLength` up to the `growthLimit` the cache was created with (the model's window; 0, the
  default, means never). A lazy cache only raises the limit, and its buffers grow in the forward. An eager cache re-creates its
  buffers at once, copying the live rows layer by layer, so the transient cost is one layer's K and V. Out of device memory
  returns `false` and leaves the cache as it was.
- **Hosts.** The Bonsai / Qwen3.5 dense hybrid (`VulkanQwen3HybridDenseTransformerModel`) and LFM2
  (`VulkanLfm2MoeTransformerModel`) create **lazy** caches capped at the window. Before recording, each forward calls
  `VulkanNemotronHKvCache.PrepareForForward(kv, positionsEnd, ref seenEpoch)`. It grows the buffers to cover the forward and maps
  out-of-device-memory to `DeviceMemoryAdmissionException` (HTTP 400, not a crash). It returns true when the caller must drop
  its descriptor caches.
- **Descriptor epoch.** Kernels cache descriptor sets by buffer handle, and Vulkan recycles a freed handle into the next
  allocation. Any cache of this type that frees buffers (a growth, per layer, or a dispose) bumps the process-wide
  `BufferEpoch`. A model drops every descriptor cache when the epoch it last saw has moved. The check covers another sequence's
  growth and a snapshot's dispose, not only this cache's. The Arc driver does not recycle a handle soon enough for a stale set
  to change the logits. The tests therefore pin the invalidation itself (`KvBufferInvalidationsForTest`), as well as
  bit-identical logits against a cache allocated in one step.
- **Headroom after a prefill (issues #1741, #1770).** Growth rounds to the 1,024-position quantum, so a prefill ending on a
  quantum edge used to leave the first decode token to re-create every layer's K/V and drop every descriptor cache (+12-200 ms
  after an 8K prompt, growing with depth and model size). Every lazy host (LFM2, LFM3, the dense hybrid, Qwen4-Exp K/V and its QSA indexer) passes
  `ForwardGrowthHeadroom(rows)` (one quantum when `rows > 1`, else 0) to `PrepareForForward` / `EnsureCapacity`. The headroom is slack
  to keep, not padding on a growth: a multi-row forward that fits but leaves less than a quantum grows too, because a row-sliced
  prefill can end inside the buffers just short of the edge. It is clamped to `MaxLength` and best-effort: when the padded
  allocation runs out of device memory the cache falls back to what the forward needs, so the headroom never refuses a request.
  The default headroom stays 0.
- **Snapshots.** `SnapshotPrefix` copies into an exactly-sized eager cache. `RestorePrefixFrom` grows a lazy destination first.
  A snapshot taken before a growth restores exactly after it (`VulkanQwen3HybridDenseKvGrowthTests`).
- **Cost.** Growth, admission and snapshot copies size everything from the cache's `ElementBytes` / `BytesPerPosition`, never an
  assumed F32. Since #1102 the storage is F16 by default: 64 KiB per token for Bonsai-2 (16 attention layers x 4 KV heads x 256 x
  K and V x 2 B), so 8 GiB at 128k (F32, the A/B baseline: 128 KiB, 16 GiB). A growth step is 25 % of what is held (at least
  1,024 positions), plus one layer's K and V in transit.

### Prefix reuse through a device-owned cache: `IPrefixReusableKvCache` (issue #1591)

Vulkan's single-request path has no paged pool, so the Step 54 `PrefixCache` retains **whole `IKvCache` objects**. A cache that implements
`IPrefixReusableKvCache` (`VulkanKvCache`, `VulkanQuantizedKvCache`) is adoptable by a later request when it `HasExclusiveStorage` (#1025:
rows valid only until a forward runs on a different cache otherwise), `CanTruncateTo(n)` (compact sliding-window layers refuse a cut past
their margin) and is large enough for the next request. `TextGenerator.ResolveKvCache` then clamps the match to
`min(common prefix, cache.CurrentLength, promptLen - 1)` and `Rollback`s. The `CurrentLength` clamp matters: the stored sequence ends with
the last sampled token, which was never forwarded, so its row does not exist. The `promptLen - 1` clamp keeps one token to prefill.
`StoreInPrefixCache` retains only reusable cache types (others were retained until evicted without ever matching).
`prefixCacheHeadroomTokens` (1,024 on Vulkan) sizes the retained allocation for the next turn. Unsafe hosts (sinks,
recurrent state, non-exclusive storage, TurboQuant/MLA/pipeline caches) take a miss. Tests: `PrefixCacheReusableKvTests` (CPU model behind a
delegating cache; mutants: no CurrentLength clamp, ignored exclusivity flag, ignored `CanTruncateTo`, wrong cached count, no cap, no headroom
all fail) and `VulkanPrefixReuseTests` (greedy continuation equals a cold prefill on the real model).

**A turn that outgrows the entry grows it (issue #1781).** Before #1781, a hit whose cache was smaller than `promptLen + maxTokens` fell
through to a miss. An agent turn that adds a tool result larger than the headroom then re-prefilled the whole conversation. On CPU
`--no-paged` that happened on almost every turn, because the server passes no headroom off Vulkan. Now `ResolveKvCache` cuts the hit back to
the match and then calls `IKvCache.TryGrowTo`: first to the requirement plus the headroom, then to exactly the requirement, both capped at
the context window. On success it prefills only the suffix. A refusal is logged (`[prefix-cache] could not grow ...`) and keeps the old miss.

- **`SimpleKvCache`.** Grows on the host (#1025).
- **`VulkanKvCache.TryGrowTo`.**
  - Works layer by layer: it allocates larger K and V, copies the `CurrentLength` rows device to device in the cache's own format (no
    widening; sizes come from `RowBytes`, so Q8_0 rows are sized right), and frees the old buffers. The extra memory in flight is one old
    layer's K and V.
  - Before allocating, it admits the growth plus that in-flight memory against `UsableCapacityBytes - ResidentLiveBytes - other processes`.
    On UMA an allocation past the OS limit succeeds and the next submit loses the device. Out-of-memory errors are caught too.
  - Freed handles leave the descriptor caches through the device destroy log (#467).
  - Caches with compact sliding windows do not grow.
- **`CudaKvCache` / `CudaQuantizedKvCache.TryGrowTo` (issue #1594).** CUDA `serve --no-paged` retains these caches the same way
  (`IPrefixReusableKvCache`, `IKvPrefixSeedable`; at most 2 entries, as on Vulkan, and no headroom because a growth is cheap).
  - Layer by layer: allocate larger K and V, `cuMemcpyDtoD` only the live rows in the stored format (F16, or Q8_0/Q4_0 blocks),
    free the old pair. Since #1850 the quantized cache has no F16 dequant scratch to resize: attention reads the blocks in place.
  - Admitted before allocating (`CudaKvGrowth.Admit`): the growth plus one old layer in transit must fit in
    `cuMemGetInfo` free memory minus `DOTLLM_CUDA_VRAM_RESERVE_MB` (default 256 MiB). Under WDDM an over-allocation spills to shared
    memory instead of failing (#1068), so a refusal is the only safe answer; it falls back to a miss. `DOTLLM_VRAM_BUDGET_MB`
    exercises it on a large card.
  - Each growth bumps the cache's `Generation`; the dense, quantized and MoE decode graphs key on it and recapture, because they
    bake the buffer pointers in. A rollback does not invalidate a graph (the write row and `seq_kv` are device scalars uploaded per
    replay), so the old `WasRolledBack` throw, which would have failed the first decode of every reused turn, is gone.
  - With a mixed-precision window (`CudaQuantizedKvCache`, window > 0) no cut is allowed once a row has been evicted
    (`CanTruncate`). Both update paths assume quantized length = length - window: the eager path would then read ring slots that
    still hold cut rows, and the graph path re-evicts a slot over a correct quantized row. Before the first eviction any cut is safe.
    Serve's default window is 0. Seeding refuses a windowed cache.
  - When a device cache's growth is refused, `ResolveKvCache` removes and disposes that entry before the miss allocates
    (`PrefixCache.Remove`), so the two never hold device memory side by side. The miss allocation itself is not yet admitted
    against free VRAM (#1848).
  - The suffix prefill runs at a position offset. G3 and flash refuse that, and `attention_f16` ran a 442-token suffix over a
    2,965-token TwIL-8B prefix slower than the whole prompt cold. `CudaG3Attention.RunOffset` (offset causal softmax over
    `[sq x skv]` planes, chunked by query rows to 64M score elements) serves the dense F16 cache from 32 query rows.
    `DOTLLM_CUDA_G3_OFFSET=0` turns it off. q8_0 stays on `attention_f16` until #1846 is understood.
  - **`CudaPagedKvCache` (issue #1843, `serve --paged`).** Reusable, growable and seedable the same way, at most 2 entries.
    - Rows live in pool blocks allocated as they are written, so a growth moves nothing. `TryGrowTo` checks that the pool still
      has the blocks the new rows need (`BlocksStillNeeded`), even within `MaxLength`, because other retained entries hold blocks.
      Past `MaxLength` it reallocates the per-request gather scratch and the block-pointer arrays (admitted by `CudaKvGrowth.Admit`)
      and forces a full pointer re-upload, since the arrays and their pitch are new.
    - `Rollback` keeps the blocks past the cut (they are rewritten by the suffix), so a cut-back hit needs no new blocks or upload.
    - `TrySeedPrefixFrom` shares the source's blocks (one pool reference each, no copy). Whichever cache writes a shared block next
      copies it first (`CudaKvBlockTable.EnsureWritable`), the partial last block included.
    - A hit whose growth is refused evicts the OTHER retained entries one at a time (`EvictForAdmission(keep: entry)`) and retries,
      before giving up the hit (`TextGenerator.EnsureLivePrefixKvCapacityEvicting`). It runs for caches implementing
      `IDeviceResidentKvCache`: the CUDA caches, `VulkanKvCache` and `VulkanQuantizedKvCache`. CPU host caches never refuse a
      growth, so there is nothing to evict for.
    - The paged gather prefill runs G3 at the suffix's position offset, like the dense cache.
    - Tests: `CudaPagedPrefixReuseTests` (two turns with growth vs cold and vs an ungrown warm run; block-sharing seed + copy-on-write;
      growth then a write inside the partial block; a 52-block pool where the hit must evict the other entry).
  - Tests: `CudaPrefixReuseTests` (two-turn TextGenerator on Qwen2.5-0.5B, f16 and q8_0: tokens equal cold, logprobs bit-identical to
    an ungrown warm run, refused admission misses; seed and grow are bit-identical to a rollback), `CudaKvGrowthLogicTests`.
- **CPU `QuantizedKvCache` (issue #1843).** q8_0 / q4_0 KV on `--no-paged`, or a paged request the block pool cannot serve
  (q4_0, mixed K/V, a window), is now prefix-reusable like the CUDA and Vulkan quantized caches.
  - `CanTruncateTo`: always without a full-precision window; with one, only before the first row was evicted to quantized
    storage (the ring then holds later rows), the `CudaQuantizedKvCache` rule. Compact sliding-window layers as `SimpleKvCache`.
  - `TryGrowTo` reallocates each full-history layer's quantized buffers and copies the held rows as stored. Host memory: never refused.
  - `TrySeedPrefixFrom` copies another quantized cache's rows as stored; refused for a window or compact sliding layers.
  - Head dims that are not a multiple of 32 throw in CPU quantized attention (#1883, all backends).
  - Tests: `QuantizedKvPrefixReuseTests` (q8_0, q4_0 and mixed growth vs cold; window cut refused after eviction; seed; growth keeps rows).
- **`VulkanQuantizedKvCache.TryGrowTo` / `TrySeedPrefixFrom` (issue #1843, the Vulkan side of CUDA's #1594 quantized growth).**
  - Layer by layer: allocate larger scale and quant buffers, copy only the live blocks device to device as stored, free the old.
    Admitted like `VulkanKvCache` (shared `VulkanKvCache.AdmitGrowth`, `GrowthAdmissionOverride` in tests).
  - The F32 dequant scratch is reallocated at the new length, not copied (`RecordDequant` rebuilds it per attention call). It is
    still a full-history F32 expansion (#1107): growth enlarges it. The audited hosts no longer use this cache (#1884, below).
  - The seed copies another quantized cache's blocks as stored (same device, geometry and K/V types).
  - Tests: `VulkanKvCacheGrowthTests.Quantized_*` (q8_0 and q4_0 growth vs cold and vs an ungrown warm run; seed vs cut-back logits).
- **No growth path.**
  - CUDA hybrids grow on the recurrent-prefix path instead (#1080/#1093).
- **Tests.**
  - `PrefixCacheReusableKvTests` (`TurnGrowingPastTheHeadroom_*`, `RefusedGrowth_*`, `HostSimpleKvCache_NextTurn_*`).
  - `VulkanKvCacheGrowthTests`: rows kept bit-exactly in F32 and F16; admission refusal; greedy identity on Qwen2.5-0.5B across a grown
    turn and a refused one.

The `CurrentLength` clamp applies to **every** live entry, not just device caches (issue #1702). The host `SimpleKvCache` and
`PagedKvCache` branches used to call `SetCurrentLength(match)`, which only checks the cache's capacity and so can *extend* the cache
over the unforwarded row: a prompt continuing a length-stopped reply then attended to a stale row from whatever request used that
cache before (Qwen2.5-0.5B q8_0: first-token logprob -1.137 resumed vs -1.551 cold). A cache-free split control (one prefill split
into two forwards at any row) was flat to 1e-5, so row-count numerics played no part. Tests: `PrefixResumeUnwrittenRowTests`
(tiny random-weight model; mutants: no clamp, clamp to `CurrentLength - 1` both fail) and `PrefixResumeParityTests` (real model).
Since the shared clamp runs first, the `CurrentLength` term in the device branch is redundant: the "no CurrentLength clamp" mutant
listed for `PrefixCacheReusableKvTests` above now means removing the shared clamp, not the device-branch one.

### Vulkan dense-hybrid (Bonsai 2) KV: F16 storage read in place (issue #1102)

`VulkanQwen3HybridDenseTransformerModel` (Bonsai 2, Qwen3.5 / 3.6 dense hybrids) keeps its KV in a lazy, growable
`VulkanNemotronHKvCache` (#1100) whose element format is selectable:

```bash
dotllm serve <bonsai> --device vulkan            # F16 KV by default
dotllm bench <bonsai> --device vulkan --kv-quant-k f32 --kv-quant-v f32   # explicit F32 A/B baseline
```

| storage | bytes / element | Bonsai 2 per token (16 attn layers × 4 KV heads × 256 × K+V) | 128k | 262,144 | 1M (YaRN, #1101) |
|---|---|---|---|---|---|
| f32 (A/B baseline only) | 4 | 128 KiB | 16 GiB | 32 GiB | 128 GiB |
| **f16 (default)** | 2 | 64 KiB | 8 GiB | 16 GiB | 64 GiB |

- **Read in place, no widening.** Every attention kernel the model dispatches has an F16 twin (`*_kvf16.comp`) that
  loads its K / V elements from the packed halves (`kv_load.glsl`, `unpackHalf2x16` in the load). No kernel converts the
  history to an F32 scratch, so the device holds exactly the per-token cost above plus the existing per-forward
  scratch. Decode reads 64 KiB per cached token instead of 128 KiB. Details and the kernel list:
  [ATTENTION.md](ATTENTION.md), "Narrow (F16) KV on Vulkan".
- **Writes.** The F32 K / V rows the projections produce are converted on the device by `convert_f32_to_f16_range.comp`
  (round-to-nearest-even in the integer domain, saturating at ±65504), from contiguous positions only. That is every
  forward the engine issues: prefill tiles, decode, MTP verify and each `ForwardBatch` sequence.
- **Snapshots, restore, rollback, growth** copy whole rows byte for byte, so they keep the format and round-trip exactly
  (`ValidateSnapshotLayout` no longer requires F32).
- **Selection.** `ConfigureKvStorage(VulkanKvStorage)` sets the format of caches created afterwards; the forward picks
  kernels per cache. The CLI and server accept `f16` / `fp16` and `f32`. q8_0, q4_0, TurboQuant and mixed K / V are
  refused at startup with a message, never stored as something else. **F16 is the default** (#1107: no F32 KV on hot
  paths). F32 is the explicit A/B and parity baseline only: `--cache-type-k/-v f32` on `run` / `bench`, or `DOTLLM_VK_KV=f32`
  (the server cannot tell an explicit `f32` from its option default).
- **Measured on Strix** (`serve --device vulkan --no-mtp`, one session grown by ~8k-token turns with `scripts/session-growth.py`,
  64 generated tokens per turn; prefix reuse on every turn after the first; no device loss to 128k with #1100's submit budget):

  | context | decode tok/s, F32 KV | decode tok/s, F16 KV | prefill tok/s (new turn), F16 |
  |---|---|---|---|
  | 7.8k | 19.6 | 21.2 | 179 |
  | 32.9k | 12.6 | 15.9 | 66 |
  | 64.3k | 8.7 | 12.0 | 38 |
  | 128.3k | 5.4 | **8.1** | 21 |

  Process private bytes grew 134 KiB/token with F32 and 70 KiB/token with F16: the cache is 128 vs 64 KiB/token, plus the lazy
  growth headroom. Both arms ran the GQA-grouped decode pass. In the per-layer kernel bench (ATTENTION.md) the per-query-head
  pass is within 5 % of it for F32, so the F32 column is close to the old default.

  The F16 arm ran the paired-load variant of that pass (#1113). The shipped per-element pass measures 6.13 instead of 5.37 ms
  per layer at 128k, about 12 ms more per token (16 layers), so expect ~7.4 tok/s at 128k with the shipped kernels.
- **Accuracy.** F16 rounds each K / V element once (relative error ≤ 2⁻¹¹). On the synthetic fixture the logits stay
  within the tolerance the Vulkan forward is held to against the CPU reference (abs 5e-3 + rel 1e-3).

### Vulkan dense host: F16 KV storage (issues #1151, #1549)

`VulkanTransformerModel` (Llama, Mistral, Qwen incl. Qwen3, Phi: no MLA, no sinks, no shared-KV layers, head dim <= 128) creates an
**F16** `VulkanKvCache` by default (CLAUDE.md precision rule 1). `DOTLLM_VK_KV=f32` is the explicit A/B and oracle baseline, and
`CreateKvCache(maxSeqLen, compactSlidingWindows, VulkanKvStorage.F32)` gives an F32 cache in-process. KV bytes per token halve
(Qwen3-4B: 288 -> 144 KiB). Every attention dispatch reads the halves in place with F32 accumulation (no F32 copy of the history):

- **Writes.** Contiguous rows: the fused RoPE + KV write twin `rope_kv_write_f32_kvf16.comp` (decode and prefill), else the
  unfused `convert_f32_to_f16_range.comp`. Rows at arbitrary positions (selective recompute, scattered batches):
  `convert_f32_to_f16_rows.comp` (one dispatch per tensor, positions read from the device buffer). All round to nearest-even in
  the integer domain and saturate at +-65504 (the hardware conversion may round toward zero on AMD).
- **Reads.** Decode: split-KV `_kvf16` twin, else the per-token twin. Prefill: GQA flash, coopmat flash, scalar flash, per-token
  (all `_kvf16` twins). Selective recompute: `attention_f32_qpos_kvf16` and the tiled GQA qpos `_kvf16` twin. Query-relevance
  probe: built per storage. `ForwardBatch` (fused batched decode) takes F16 caches.
- **Rope shift.** `RopeShiftKv` has an F16 pipeline (rotation F32 in registers, one rounding at the store).
- **Host IO.** `IPositionedHostKvCache.WriteRows/ReadRows` and the host-staged `UploadLayer/DownloadLayer` take and return **F32 host
  rows**; an F16 cache rounds on write and widens on read, so write -> read is exact only to F16, and writing the rows just read
  back is bit-idempotent.
- **Architectures not switched** (still F32 until their dispatch is audited): Gemma-2/3/4 (soft-cap, hd256, shared KV), gpt-oss and
  MiMo (sinks; Flint is already F16), MLA (DeepSeek), BitNet/Granite, and every host with its own cache (Nemotron-H, LFM2/LFM3,
  Qwen3.5/3.6 MoE hybrids). Bonsai-2 dense-hybrid and Qwen4-Exp were already F16.

**Accuracy (Qwen3-4B-Instruct Q4_K_M, Strix, wikitext-2 LF, 512-row prefill chunks through the cache, KL(F32 KV || F16 KV)).**

| band | rows | KL median | p99 | max | top-1 | NLL F32 / F16 |
|---|---:|---:|---:|---:|---:|---|
| prefill [0, 2K) | 2,048 | 3.5e-7 | 8.2e-6 | 4.3e-5 | 100% | 2.0548 / 2.0547 |
| prefill [2K, 8K) | 6,144 | 7.2e-7 | 1.4e-5 | 0.226 (1 row) | 99.98% | 2.4779 / 2.4778 |
| decode @ 8K (32 steps) | 32 | 2.0e-7 | 2.5e-6 | 2.5e-6 | 100% | 1.8194 / 1.8188 |

The one outlier (position 5224, token "1") is a chaotic row of the model, not an F16 defect: swapping only the F32 prefill attention
kernel (GQA flash vs per-head coopmat, both F32 KV) moves that row's layer-17 K by 0.35 relative, the same as F16 does (0.36); the
K/V of that position diverge from layer 16 on whatever the KV format. Median KL 4e-7 matches the issue's ~1e-6 for Q4_0-class models;
Llama-1B-class models are the sensitive end (5e-4, #1109) and were not re-run here.

**Speed and memory (same process, F32/F16 caches alternating A B B A, 3 rounds, Qwen3-4B Q4_K_M, Strix; min / median / max):**

| metric | F32 KV | F16 KV |
|---|---|---|
| prefill 512 rows, tok/s | 1705 / 2109 / 2242 | 2063 / 2136 / 2232 |
| decode @ ctx 512, tok/s | 58 / 60.0 / 60.7 (2 contended outliers) | 59 / 60.5 / 61 |
| decode @ ctx 8K, tok/s | 27.0 / 27.2 / 27.3 (1 outlier) | 26.6 / 27.7 / 28.4 (1 outlier) |
| KV bytes / token | 288 KiB | 144 KiB |

Speed is a wash (the dense decode is weight-bound; the attention kernels are the same code with a different load). The win is
memory: twice the context in the same VRAM, and the F32 prefix copy that chunk reuse needed goes away. (Cross-process CLI runs
on this box swung 5 to 60 tok/s on identical settings from background load; only the in-process paired numbers are quoted.)

**RoPE-shift error accumulation (`RopeShiftKv`, real Qwen3-4B K rows, 512 rows x 8 heads, relative head-norm error vs an f64
rotation by the summed delta; mean / worst over rows and heads, layers 0, 18, 35):**

| shifts | F32 cache | F16 cache |
|---|---|---|
| one, delta 1 .. 1024 | <= 2.7e-6 / 5.2e-6 | 1.8-2.8e-4 / 3.9-6.1e-4 |
| one, delta 8192 ; 32768 | <= 2.1e-5 / 4.1e-5 ; 8.6e-5 / 1.7e-4 | <= 2.9e-4 / 7.8e-4 ; 2.9e-4 / 8.7e-4 |
| 4096 x 2 ; x 3 ; x 4 (mean) | <= 2.1e-5 ; 3.2e-5 ; 4.3e-5 | 3.9e-4 ; 5.0e-4 ; 6.1e-4 (worst 1.4e-3 at x4) |

The F16 floor is the stored rounding (~2.2e-4 mean at the first store); each re-shift adds about one more rounding in quadrature
(up to ~0.3e-3 per shift in the worst layer). The F32 cache's own error is the float angle and grows with |delta|. Shifting an
already shifted F16 chunk four times costs 1.4e-3 worst-case relative head norm. The test asserts
`mean_F16 < 4.5e-4 * sqrt(1 + shifts) + mean_F32` and the matching worst-case bound.

**Selective recompute on the F16 cache (#1549).** Qwen3-4B, 96 rows with 8 scattered, and 2048 rows with 64 scattered through the
tiled kernel: the recomputed rows match the full prefill as closely as the contiguous tail control (96/8: mean K 8.6e-3, V 1.6e-2 vs
control 8.9e-3, 1.6e-2; F32 cache 8.3e-3, 1.6e-2), rows outside the subset are byte-identical, and the qpos kernel ran once per layer.
The floor is the activation-quantised Q4_K_M forward shape (#1534), not the KV format.

Mutants (all die): scatter write treated as contiguous -> untouched/recomputed rows off by 2.7 (expected 0); F32 qpos kernels fed
an F16 cache -> refused by the size guard; F32 split-KV kernel on an F16 cache at decode -> batched-vs-F32-oracle KL 26 (the
batch test compares against an F32-cache oracle, because a wrong kernel is wrong identically in both F16 arms).

#### For chunk-reuse and other external consumers

- **Use F16 KV (or Q8_0 once #1550 lands). Do not require exact F32 prefix copies.** The F32 cache is an oracle for tests, not a
  storage format to preserve. A chunk's K/V captured from an F16 cache is exactly what an F16 cache holds; moving it into another F16
  cache with `CopyRowsFrom` (device to device) or `ReadRows` -> `WriteRows` (host F32 in between) is bit-exact, because the host F32
  rows are widened halves and re-rounding a value that is already a half is the identity.
- **Rows.** `IPositionedHostKvCache.WriteRows(layer, startPosition, count, keys, values)` / `ReadRows(...)` take host F32
  `[count, kvStride(layer)]`. K is stored post-RoPE, so a chunk placed at a different position needs `RopeShiftKv` by the position
  delta (device, F16 pipeline exists). `CurrentLength` becomes `max(CurrentLength, start + count)`.
- **Tolerance guidance.** Expect KL vs an F32-KV run ~4e-7 median on Qwen3-4B Q4_K_M (5e-4 on Llama-1B Q8_0), top-1 agreement
  >= 99.9%, a stored-row relative error ~2.2e-4 (one rounding), plus up to ~0.3e-3 per RoPE re-shift in quadrature. Do not compare a
  reused chunk bit-for-bit with a fresh prefill: even two F32 prefill kernels differ by ~1e-2 relative on late-layer K/V of individual
  rows (the recompute floor above). Compare with KL / top-1 / PPL, and budget the occasional chaotic row (one in 8,224 here, KL 0.23).
- **Do not** write F32 into a Vulkan KV cache through raw buffers: only the cache's own writers know the element format.

### Flint Q8_0 KV on Vulkan (opt-in, issue #1605)

`DOTLLM_VK_KV=q8_0` (Flint only) stores K / V as 36-byte blocks (`[float scale][32 x int8]`, 1.125 B/element) written by
`convert_f32_to_q8_0_kv_range` and **read in place** by the `_kvq8` twins of the split-KV decode (per-head pass via `kv_load.glsl`, GQA v2
pass with its own loader), the reference sink kernel and the coopmat sink-flash prefill. No history dequant scratch. No small-row (2..4)
twin, no host row IO, prefix snapshots or handoff (they refuse Q8_0). It stays opt-in; F16 is the Flint default.

- **Bytes:** K+V per token per layer 1,152 B vs F16 2,048 B (0.5625x); 14 full layers grow at 15.75 KiB/token vs 28 KiB. Caches measured:
  8K 180 vs 320 MiB, 128K 2,073 vs 3,686 MiB.
- **Speed:** NOT faster. Decode equal to F16 at 2K, slower at depth (128K median 20.2 vs 26.0 tok/s); prefill equal at 8K.
- **Quality (8K, 512 scored rows at depth 7.7K, three corpus windows, F32 KV reference):** KL mean q8_0 0.068 / 0.076 / 0.054 vs F16
  0.019 / 0.034 / 0.013 (2.3-4.3x the F16 floor; medians 3.8-4.9x); top-1 93.6-94.5% vs 95.1-97.5%; NLL within the run-to-run spread of
  F16 (no PPL loss). Needle recall 6/6 at 8K and 3/3 at 32K for both formats.
- **128K:** the q8_0 needle prefill arm coincided with a hard system lock-up (unexpected shutdown, no TDR event) on 2026-11-06; the F16 arm
  of the same run passed. Not retried. Earlier 128K q8_0 decode sweeps and a PPL run completed, so the cause is unconfirmed.
- **Proof the path ran:** halving the writer's stored scale moves q8_0 NLL 2.34 -> 9.53 while F16 stays bit-identical (2.3242); zeroing
  the GQA v2 decode kernel's K scale turns a q8_0 needle HIT into a MISS with F16 unchanged.

### TurboQuant KV: read in place on CPU, CUDA and Vulkan (issues #1888, #1892; epic #1887)

`--cache-type-k/-v tq1..tq8` (or `tq`, which is `tq4`) stores each K and V head vector as packed Lloyd-Max codes plus one norm and
runs attention on the codes. Nothing wider than the codes is ever stored for the history: no decoded copy, no FP32 scratch, no
original-space window (CLAUDE.md precision rules 1 and 2). A TurboQuant request runs TurboQuant for real, or startup fails and says
why; it is never served by another cache (#1888).

**Layout** (`TurboQuantLayout`, shared by every backend). Per layer and side:
- Codes: `[position, kvHead, CodeUintsPerVec]` 32-bit words, `CodeUintsPerVec = ceil(ceil(headDim * bits / 8) / 4)`. Codes are packed
  LSB-first inside a vector; each vector is padded to a whole word (vectors are not packed tight against each other). One trailing
  guard word per layer and side lets the kernels read a full word at the last vector.
- Norms: `[position, kvHead]`, one per head vector, **F16** (`TurboQuantLayout.DefaultNorm`; evidence and ruling in
  [PRECISION.md](PRECISION.md) E17). F32 norms exist only as an oracle format. The CUDA cache rounds each layer's norm buffer up to a
  4-byte multiple. A norm that does not fit F16 is clamped and counted (`NormSaturations`), never written as Inf or NaN.
- Bytes per position (`KvBytesPerPosition`) are what KV sizing and admission charge, instead of an F16 figure. The guard word and the
  norm round-up are a per-layer constant of at most `FixedBytesPerLayerBound` (14 bytes, K and V together), independent of context.
  At head dim 128, per head vector: tq2 34 B, tq3 50 B, tq4 66 B, tq8 130 B, against F16 256 B, q8_0 136 B, q4_0 72 B.
- One in-place cache per backend: CPU `TurboQuantInPlaceKvCache` (`ITurboQuantKvCache`), CUDA `CudaTurboQuantInPlaceKvCache`, Vulkan
  `VulkanKvCache` with `Storage == Tq`. The dequant-scratch caches (`TurboQuantKvCache`, `CudaTurboQuantKvCache`,
  `VulkanTurboQuantKvCache`) remain as the test oracle, with the same seed and norm format, so a gap between them and the in-place
  path is a bug in the in-place path. On CPU `TurboQuantKvCache` is also what still serves `tq*q` (below).

**Rotations.** The codec decodes a vector as `x = n * S * H * c / sqrt(d)` (`H` the Walsh-Hadamard matrix, `S` the sign diagonal,
`n` the stored norm, `c` the centroid). So attention runs in code space:
- Q is rotated in place after RoPE and before attention (`H * (S_k . q) / sqrt(d)`), once per query head. Gated on K being TurboQuant.
- The score is `n_j * sum(q~_i * centroid[code_ij])`; the value accumulator `a~ = sum(p_j * n_j * c_j)` stays in code space, in F32
  registers with the usual online softmax.
- O is rotated in place after attention and before the output projection (`S_v . (H * a~) / sqrt(d)`). Gated on V being TurboQuant. On
  Vulkan with split-KV the output rotation is recorded after the combine pass.
- K and V use **independent sign seeds**: `seedV = seedK ^ TurboQuantCodec.VSeedMask`. Every cache, oracle and test derives the V seed
  from that constant, not from a copied literal. A test that cannot tell K signs from V signs cannot see a mix-up, so every
  attention-vs-oracle test uses different seeds.
- The encode kernels (CPU codec, `turboquant.cu`, `turboquant_encode_f32.comp`) are **byte-exact across backends**: the norm's sum of
  squares is a fixed pairwise tree over 256 lanes, and the CPU emulates that tree. `turboquant.cu` and `turboquant_rotate.cu` build
  with `-fmad=false` and no fast-math.

**Twins per backend.**
- CPU: `Attention.ExecuteTurboQuant` over `ITurboQuantKvCache`, decoding `norm * centroid[code]` (never the history). Decode (one query row)
  reads one head vector at a time into a per-worker row scratch. Multi-row prefill (`seqQ >= 2`) is flash-style (#1892): 128 query rows at
  a time, key tiles outer, each K/V tile decoded ONCE into a bounded per-worker tile ring and reused by every row and every head of the
  GQA group (without it each KV row was decoded once per query row: prefill 12 tok/s vs 37 for the scratch cache on Qwen3-4B tq4 at 7.6K;
  now 68). Per row the tiles, dots and online softmax are those of the per-row path, so the output is bit-identical (#530). The ring is
  `2 * TileSize * headDim * 4` bytes per worker (256 KiB at hd 128; 512 KiB with a sliding window, where a row's tile can straddle two grid
  chunks) and never scales with the cached length. It is a thread-static native buffer, a deliberate bounded exception to deterministic
  disposal: reused across layers and calls (no hot-path allocation), freed by a finalizer at thread exit, and freed deterministically by
  `Attention.TrimTurboQuantTileBuffers(pool)`, which `TransformerModel.Dispose` calls. `TurboQuantRotation` rotates Q and O.
- CUDA (dense, non-paged `CudaTransformerModel`): scalar code-space attention `attention_kvtq` (sinks, sliding window, any GQA
  ratio, head dims up to 256); tensor-core flash prefill `_hd64_tqtq` and `_hd128_tqtq` in `attention_flash_mma_prefill_kvq` (hd256
  uses the scalar body); `tq_rotate_q` / `tq_rotate_o` (and `tq_rotate_o_f16`, which keeps the attention output F16).
  **Decode is eager and never graph-captured** (#1918, same as q8_0 KV today).
  - Prefill entries (#1924), picked by `DOTLLM_CUDA_TQ_PREFILL=legacy|spec|cpa`. Unset = `cpa` (Staged) for tq2/tq3/tq4/tq8
    (after #1922's v2 TQ decode merged, Qwen3-4B tq3 briefly went back to legacy: 24/33 top-1 against a fixed floor of legacy 26 - 1,
    with better KL than legacy; James 2026-11-23 banded top-1 too, the floor now being legacy minus the control arms' own top-1 spread,
    which was 22-26/33 on that run)
    (James 2026-11-22: a width is Staged only while its new entries stay within the legacy entry's drift band on the depth gate).
    The band is the largest mean-KL movement over several 1-ulp perturbations of the legacy entry (softmax scale +-1 and +-2 F32
    ulps, one stored K or V norm's last bit). At hd128 the +1-ulp scale arm is inert by construction (1/sqrt(128) * log2e rounds
    to the same F32) and the -2-ulp arm runs the same kernel as -1, so both are dropped; the first tq3 ruling rested on the -1-ulp arm
    alone (band 7.1% against tq3's +4.3%). With the K / V norm arms (final review, framework a54e871e) the hd128 tq3 band is 7.8e-2
    (18%) against an excess of 1.8e-2, so tq3 stayed Staged and every width passed on both models (Qwen3-4B hd128, Qwen2.5-0.5B hd64).
    Re-run after #1922's decode merged (b0ea3724): tq2/tq4/tq8 pass on both models; tq3 passes KL and passes top-1 under the banded floor.
    Tightest margin: Qwen2.5-0.5B tq2, 5.677 against a limit of 5.686 (that model's codec effect is large at tq2-tq4: KL 3.5-5.7). `legacy` = `_tqtq` (runtime bits,
    `half(norm * centroid)` per element from global memory). `spec` = `_tq{2,3,4,8}`: norms kept out of the tile (the K norm scales
    the score, the V norm scales P; the softmax sum keeps the raw P), a shared-memory F16 centroid table, bits compiled in. `cpa` =
    `_tq{2,3,4,8}_cpa`: `spec` plus `cp.async` staging of the raw code rows one tile ahead and a single decoded tile, which takes hd128
    group 4 from 2 to 3 blocks per SM. `spec` and `cpa` give bit-identical output. `cpa` falls back to `spec` for hd64 tq3 (24-byte
    rows) and unaligned buffers, and both fall back to `legacy` for bits 1/5/6/7 and F32 norms; `spec` is otherwise a diagnostic
    (its own kill line fired: 0.768x q4_0 at 32K).
  - Model-level bench (framework RTX 3060, Qwen3-4B Q4_K_M, tq4, `run --prefill-chunk-size 1024`, prefill tok/s, relative only):
    `cpa` 1.34x `legacy` at 7K and 2.16x at 32K; against q4_0 KV 0.983x at 7K (counted as parity, James 2026-11-22) and 1.113x at
    32K, at 38,016 vs 41,472 KV bytes per token (8% fewer). tq3 at 7K: `cpa` 1.36x `legacy`. Decode unchanged.
  - Gates: `legacy` keeps the SmolLM MinCos bound; `spec` / `cpa` are gated by `CudaTurboQuantPrefillDepthGate` (Qwen3-4B hd128 and
    Qwen2.5-0.5B hd64, tq2/3/4/8; mean KL to F16 KV no worse than legacy plus the drift band, top-1 no worse than legacy minus the control arms' top-1 spread;
    `spec` and `cpa` bit-identical), and
    `CudaTurboQuantPrefillTailTests` proves no entry reads a row past `seq_kv`.
- Vulkan: dense chain (`IsDenseF16KvEligible`) and Flint. A `_kvtq` twin for every attention arm those hosts dispatch (per-token,
  per-query-position, tiled, GQA flash, coopmat flash, split-KV decode v1 and v2, Flint's sink flash and reference sink kernel),
  built from the shared loader `kv_load.glsl` (`KV_TQ`), plus `tq_rotate_q` / `tq_rotate_o`. The twins add no workgroup memory over their
  q8_0 siblings. `TryUseInPlaceTurboQuantKv` returns false, so startup refuses, unless the twin set covers every arm the host can
  dispatch.
- **Vulkan row bound.** One forward takes at most `min(65535 / numKvHeads, 16 * (65535 / numHeads))` rows on a TurboQuant cache (the
  encode and the rotations dispatch one workgroup per head vector or row, and Vulkan guarantees 65535 per dispatch dimension). The model
  reports it as `PreferredPrefillChunkTokens` and as the hard `MaxPrefillForwardTokens`, which `TextGenerator`, an explicit
  `--prefill-chunk-size` and the scheduler all honour.
- **CPU `tq*q` (QJL) stays on the scratch cache** (`TurboQuantKvCache`) until step 5 (#1894); the plain CPU `TransformerModel` is the
  only host that serves it. On CUDA and Vulkan `tq*q` is refused.

**Where it runs and what is still refused** (`TurboQuantKvSupport.RefusalReason`; each refusal names its ticket):

| Backend / command | Setting | TurboQuant (`tq`, `tq1`..`tq8`, `tq*q`) |
|---|---|---|
| CPU `serve`, `run`, `chat`, `bench` | `--no-paged` (contiguous), plain transformer, no draft model, no MTP head | runs in place (MSE); `tq*q` on the scratch cache until #1894 |
| CUDA `serve`, `run`, `chat`, `bench` | dense, non-paged | runs in place (MSE); `tq*q` refused (#1894) |
| Vulkan `serve`, `run`, `chat`, `bench` | dense chain or Flint, non-paged | runs in place (MSE); `tq*q` refused (#1894) |
| `--device auto` | lands on any of the above | same as the backend it lands on |
| any | paged KV (the `serve` default) | refused: pass `--no-paged` (#1893) |
| any | K and V differ (mixed pair, V-only, or different bit widths) | refused (#1895) |
| HIP | any | refused (#1896) |
| any | head dim not a power of two or above 256 | refused (#1897) |
| any | per-layer KV widths, or a V head dim that differs from K | refused (#1898) |
| any | MLA models (DeepSeek-V2/V3, GLM-4.7-Flash, Kimi): their attention keeps its own latent KV | refused (#1899) |
| Qwen4-35B-A3B (`qwen4exp`) on CPU, CUDA, Vulkan | `serve` needs no `--no-paged` (this host never uses the paged pool); MTP head attaches in the same format; the default on an explicit Vulkan device (tq8, #2299), opt-in on CPU and CUDA where F16 stays the default | runs in place (MSE), including the MTP head (#2299) |
| any | other hybrid, recurrent and pipeline hosts, or a missing kernel | refused (#1900) |
| any | speculative draft model, or an attaching MTP head (a host answers for its own head: the qwen4exp hosts accept it) | refused (#1901) |
| any | `--cache-window > 0` | refused: a TurboQuant cache holds codes only, with no original-space window to keep |

- **Qwen4-35B-A3B (`qwen4exp`, #2299)**: 10 QSA layers x 2 KV heads x head dim 256. Bytes per context token for the QSA K+V (the indexer's keys
  and the GDN state are separate): F16 20,480; q8_0 10,880 on CUDA (34-byte blocks) and 11,520 on Vulkan; **tq8 10,320; tq4 5,200**; the MTP head's own
  K/V adds 520 at tq4 (one layer). **Default (James, 2026-12-18): tq8 on Vulkan** when `--device vulkan[:N]` is explicit and neither a `--cache-type`/`--kv-quant` flag nor
  `DOTLLM_VK_QWEN4EXP_KV` names a format (also not with `DOTLLM_VK_QWEN4EXP_QSA=0`, `--cache-window`, a draft model or an Edge0 skeleton); the load logs the choice and how
  to get F16 (`--cache-type-k f16 --cache-type-v f16`, or `DOTLLM_VK_QWEN4EXP_KV=f16`). tq8 halves the KV (10,960 vs 21,120 B/token with the 640 B/token indexer, 0.52x), the KL is
  F16-level and decode / pp512 are within run noise up to 32K (the #2299 measurement). `--device auto`, CUDA and CPU keep F16 (the CUDA grid is to be re-measured on the RTX 3060; `auto` is decided
  after the load). TurboQuant stays opt-in there with `--cache-type-k tq4 --cache-type-v tq4` (or `tq8`). The host owns its KV and never uses the paged pool, so `serve` needs no `--no-paged`. Below 8 bits startup prints a lower-precision warning:
  tq4 passes the KL gate of 0.0389 too (Vulkan 0.0287 / 0.0270 at c256 / 8K, +0.006 / +0.008 over F16) but is the only format visibly above F16; tq8 is 0.0252 / 0.0197. Kernels: CPU gather over codes; Vulkan
  `qsa_attention_kvtq` (per-head scalar twin: any width, any row count) plus the speed twins of #2299 V3 for tq4 / tq8 at head dim 256: `qsa_attention_gqa_kvtq`
  (1-15 rows, one KV head per workgroup, centroid table in LDS, the K norm scales the finished score and the V norm folds into the softmax weight),
  `qsa_dense_flash_kvtq_nosplit` (prefill below the QSA budget) and `qsa_attention_cm_kvtq` (prefill past it; 16 or more rows); the two matrix kernels decode
  codes into the bounded F16 LDS tile (never a wider stored copy). Switches back to the scalar twin for A/B: `DOTLLM_VK_QSA_GQA_TQ=0`,
  `DOTLLM_VK_QWEN4EXP_DENSE_FLASH_TQ=0`, `DOTLLM_VK_QSA_CM_TQ=0`. CUDA: the grouped `q4e_qsa_attention_gqa_tq{4,8}_d{64,256}` (one block per row, KV head and channel slice; every K / V vector decoded once per KV head and used for all G query heads; online softmax over 64-key tiles, F32 accumulation, no stored partials, 15.7 KB shared memory per block at the real budget; #2299 S1, `DOTLLM_CUDA_QSA_GQA=0` opts out) with the scalar `q4e_qsa_attention_tq` as reference and fallback for other bit widths or head dims. No fallback to another format on any backend.
- `serve` runs the rules before the weights load (`ServerStartup.PreLoadTurboQuantRefusal`) and after (`PostLoadTurboQuantRefusal`: the
  backend an `auto` device landed on, the host's `IModel.SupportsInPlaceTurboQuant`, an attaching MTP head). `run`, `chat` and `bench`
  share `TurboQuantKv` (parse, pre- and post-load refusal, cache factory) with `serve`.
- K and V are judged independently (`IsTurboQuantAny`, `IsTurboQuantMixed`). The TurboQuant branch is first in serve's KV chain, so no
  later branch can take a TurboQuant request. CUDA G3 never runs over TurboQuant KV (`G3ServesKvCache`).
- A refusal for one of the gaps above still ends with "use --cache-type-k/-v q8_0 or q4_0 instead": that is the only working
  alternative while the gap is open, and each gap ticket's checklist removes it. No rule refuses a setting that runs, so a working
  TurboQuant request never prints that hint.
- Quality (KL, PPL, greedy identity against f16, per bit width) and speed numbers are in the PR for #1892 and in [PRECISION.md](PRECISION.md).


**Paged K/V (CUDA qwen4exp, #2299 S2).** The QSA K/V (and a TurboQuant cache's per-vector norms) live in pages of 1,024 positions, allocated when a forward first reaches them and admitted against free device memory one page at a time (`DeviceMemoryAdmissionException` from the forward, naming the page and its bytes, with the sequence untouched; never a spill). There is no whole-window allocation, so growing a handle (`TryGrowTo`) costs a page table (8 B per page per kind per layer) and there is no old+new double peak. The gather kernels index through the table (`pages[key >> shift] + (key & mask) * rowElems`, `native/kernels/qwen4exp_pages.cuh`), one addressing path for F16, Q8_0 and TurboQuant, grouped and scalar. Bytes per 1,024-position page over the 10 QSA layers (K+V, 2 KV heads, head dim 256): F16 20.0 MiB, Q8_0 10.6 MiB, tq8 10.1 MiB, tq4 5.1 MiB (each TurboQuant code page carries 4 guard bytes). `DOTLLM_Q4E_CUDA_KV_PAGE=0` selects the contiguous layout (one page covering the window: the reference arm and the fallback); another value sets the page size in positions. The MTP head's cells are a separate store (`CudaQwen4ExpMtpState`, own dense-window kernels) and are not paged here. Tests: `CudaQwen4ExpPagedKvTests` (16-position pages against the contiguous layout: bit-identical logits for f16 / q8_0 / tq4 / tq8 through chunked prefill, decode, a rollback across a page edge and lazy growth; the kernels over separate page allocations; mutants: page index one position late, norms not carried to a new page, admission charging F16 bytes for a TurboQuant page).
The design is `docs/superpowers/specs/2026-11-18-turboquant-in-place-design.md`.

### Vulkan in-place block KV: q8_0, q4_0 and mixed K / V (issue #1884)

`--cache-type-k/-v q8_0|q4_0` (or `--kv-quant-k/-v`) on a plain dense host (`IsDenseF16KvEligible`: Llama, Mistral, Qwen, Phi, GLM-4 MoE,
Granite) and on Flint stores K and V as blocks in a `VulkanKvCache`. The attention kernels read them **in place**: each element is
dequantised in the load that consumes it, and no F32 history is stored. This is the Vulkan counterpart of CUDA's #1850.
`VulkanQuantizedKvCache` is kept only as the fallback for hosts whose dispatch is not audited for block KV; it dequantises the whole
history into an F32 scratch on every forward (CLAUDE.md precision rule 2).

**Formats** (`VulkanKvStorage`, `kv_load.glsl`; rows must be a multiple of 32 elements):

| storage | block | bytes / element | rule |
|---|---|---|---|
| `Q8_0` | `[f32 scale][32 x int8]`, 36 B | 1.125 | scale = amax / 127, q = roundEven(x / scale) |
| `Q4_0` | `[f32 scale][16 B]`, 20 B | 0.625 | scale = amax / 7, nibble = clamp(roundEven(x / scale) + 8, 0, 15), adjacent pairs (CPU / CUDA, #956) |
| `Q8_0K_Q4_0V`, `Q4_0K_Q8_0V` | K and V each in its own format | 0.875 | per side |

- The scale is F32; CPU and CUDA store F16.
- Division and reciprocal are IEEE-exact in the writers (`q81DivBy127`, `q4DivBy7`), so the bytes match the C# reference quantiser.
- The writers are `convert_f32_to_q8_0_kv_range` and `convert_f32_to_q4_0_kv_range` (`VulkanKvQ8WriteKernel`, one per side when the
  formats are mixed).

**Kernels.** Every dense-chain kernel with a `_kvf16` twin has `_kvq8`, `_kvq4`, `_kvq8q4` and `_kvq4q8` twins. In the model they are
grouped as one `BlockKvTwins` set per format: split-KV decode (per-head and the GQA v2 pass), small-row split-KV, per-token, scalar
flash, coopmat flash, GQA flash (coopmat and scalar), the qpos arms, and Flint's sink kernels.
- The `kv_load.glsl` bodies select K and V storage independently (`KV_K_*` / `KV_V_*`).
- Three bodies decode the blocks themselves, each with `KV_Q8` / `KV_Q4` / `KV_MIXED` arms: `attention_flash_gqa_cm`,
  `attention_f32_splitkv_gqa_v2` and `attention_flash_gqa`.
- A block cache never falls through to an F32 kernel. Every selection picks its own format's twin or throws, including the
  `GptOssKernels` sink switch.
- `DOTLLM_VK_KV_INPLACE=0` restores `VulkanQuantizedKvCache` (A/B only). `DOTLLM_VK_KV=q8_0|q4_0` selects the storage when no flag is
  given.

**Measured** (Strix, Llama-3.2-3B Q8_0, ~7.6K-token prompt, `run`, 2 reps):

| KV | prefill tok/s | decode tok/s |
|---|---|---|
| f16 | 2,047 - 2,110 | 42.0 - 42.4 |
| q8_0 in place | 2,076 - 2,103 | 39.8 - 40.2 |
| q8_0 `VulkanQuantizedKvCache` | 1,847 - 1,861 | 22.2 - 22.4 |

`bench` at depth 8K (rep 1; rep 2 was contended): f16 41.7, q8_0 39.7, q4_0 39.6 tok/s decode.

**Bytes per token** (Llama-3.2-3B: 28 layers, K + V, 1024 wide): f16 112 KiB, q8_0 63 KiB, q4_0 35 KiB, mixed 49 KiB. The old cache adds
an F32 scratch of 8 KiB per *context position* (64 MiB at 8K, 1 GiB at 128K), and the in-place cache drops it.

**Tests**
- `VulkanDenseQ8KvKernelTests`, the kernel oracle:
  - every twin, all four formats, hd64 and hd128, prefill at an offset and from zero, split-KV decode, and the sink kernels;
  - an F32-math twin equals its F32 kernel on the dequantised rows; a coopmat twin equals its F16 twin on the F16-rounded rows;
  - the twin's error vs the unquantised attention equals the reference's own;
  - the Q4_0 writer is byte for byte.
- `VulkanDenseQ8KvModelTests`, end to end on Qwen2.5-0.5B:
  - q8_0 tokens equal CPU `QuantizedKvCache` and the old path;
  - run-to-run bit-identity;
  - grown = ungrown prefix reuse, bit-identical;
  - decode over the block cache vs over its dequantised rows in an F32 cache (the decoded token's own row is the only difference).
- Shader mutants, all killed, are listed in the PR.

**Non-contiguous writes** (selective recompute, chunk-KV reuse): `convert_f32_to_q8_0_kv_rows` / `convert_f32_to_q4_0_kv_rows` scatter
rows by a positions buffer with the same quantise rule, so a scattered row stores the bytes a contiguous write does
(`ScatterWriter_MatchesTheContiguousWriter_ByteForByte`). The qpos arms read the block twins.
`VulkanSelectiveRecomputeTests.Qwen3_4B_NonContiguousSubsetRecompute_BlockCache` recomputes a poisoned subset on Qwen3-4B. The qpos
twin runs on all 36 layers, the untouched rows stay byte-identical, and the rows land within the contiguous floor: Q8_0 0.036 vs
0.030 rel L2, Q4_0 0.29 vs 0.18, K8V4 0.15 vs 0.16.

**Not covered yet:** hosts outside the audited dense chain and Flint keep `VulkanQuantizedKvCache` (#1885).

### CUDA hybrid-dense KV: staging, quantized storage, fused decode (issue #956)

`CudaQwen3HybridDenseTransformerModel` (Bonsai-2 27B and other qwen35 dense hybrids) owns its KV buffers behind the
length-only `CudaHybridKvCacheHandle`. Per full-attention slot (16 of 64 layers for Bonsai-2: 4 KV heads x 256 dim,
32,768 elements/token across slots):

| storage | per token | at 64k |
|---|---|---|
| F16 (default) | 64 KiB | 4.0 GiB |
| Q8_0 (`DOTLLM_HYBRID_KV=q8_0`) | ~34 KiB | ~2.2 GiB |
| K8/V4 (`k8v4`) | ~26 KiB | ~1.7 GiB |
| Q4_0 (`q4_0`) | ~18 KiB | ~1.15 GiB |

- **One slot, growable (#1025).** The storage is single-slot: a forward on a different handle overwrites it from position 0,
  so the handle reports `HasExclusiveStorage = false`, and the engine's recurrent prefix snapshot is dropped when another
  request runs. Growing a handle (`TryGrowTo`, used when a longer follow-up prompt reuses that snapshot) keeps the live
  rows. Since #1080 it grows **in place**: each slot's K and V address range is reserved for the context window
  (`cuMemAddressReserve`) and physical pages are mapped in as it grows (`CudaGrowableDeviceBuffer`), so nothing is copied
  and a growth admits only the added 2 MiB pages. Without the CUDA VMM API (or with `DOTLLM_CUDA_KV_VMM=0`) it falls back
  to reallocating and copying, where old and new storage coexist during the copy.
- **F32 staging is shared and on demand.** Only the F32-consuming tiers (prefill `attention_f32`, opt-in/fallback decode
  tiers) read F32 K/V. They get ONE staging pair shared by all layers, fully reconverted per use (512 MiB at 64k). The
  default mma decode kernel reads the F16 cache directly and stages nothing. Before #956 every slot kept a persistent F32
  mirror (128 KiB/token, power-of-two growth): 8 GiB at 64k, 16 GiB past 65,536.
- **Quantized storage** (`--kv-quant-k/--kv-quant-v` or `DOTLLM_HYBRID_KV=f16|q8_0|q4_0|k8v4|k4v8`): rows are quantized on write
  (`quant_f16_to_q{8,4}_0`, standard 32-element blocks) and read either by the **fused** decode kernel
  (`attention_flash_mma_decode_gqa_split_kvq_*`, dequant inside the K/V tile load, bit-identical to the scratch path;
  **default ON since #988's v2 kernels** — v1 fused measured slower than scratch, Q4_0 at ctx 16k 12.4 vs 13.3 tok/s, v2
  reads whole blocks per quad and holds 18.5 tok/s flat from ctx 512 to 16k; `DOTLLM_HYBRID_KV_FUSED=0` opts out), by the
  **fused flash prefill** (`attention_flash_mma_prefill_hd256_kvq_*`, issue #1094: prefill tiles and MTP verifies wider than
  the 8-row per-row tier, dequantizing one 16-row K/V tile at a time in shared memory, bit-identical to the scratch path), or
  by a dequant into one shared F16 scratch pair (the fallback tiers, shapes the hd256 kernels do not cover, and decode when
  fused is off).
- **No full-history F16 copy on the Bonsai path (#1094).** Before #1094, every quantized-KV prefill tile dequantized the
  whole history of every attention layer into that scratch, which grows with the context: 2 bytes x 2 sides x
  `numKvHeads * headDim` per token, **4 KiB/token on Bonsai-2, ~0.5 GiB at 128k**. It was what held a 12 GB RTX 3060 at a
  110k fit (q4_0, no MTP, 512 tile). The served fit no longer counts it when the fused prefill applies: q4_0/q4_0 without
  MTP is 18 KiB/token (KV rows only). `CudaQwen3HybridDenseTransformerModel.FlashPrefillHd256KvqForTest` turns the tier off
  for A/B tests. Remaining `ResolveKvF16` callers (decode with `DOTLLM_HYBRID_KV_FUSED=0`, decode below the mma split
  minimum, the F32 fallback tiers) still allocate the scratch on demand, admitted against free VRAM.
- **The MTP head's KV follows the trunk's type (#1095).** `CudaMtpState` used to keep the head's one attention layer in F32
  (8 KiB/token on Bonsai-2) and grow it by copying, so the fit counted 16 KiB/token, more than the q4_0 trunk's 16 layers
  together (18 KiB). The head now stores K/V in the trunk's type per side: Q8_0 / Q4_0 (and the mixed pairs) when the fused
  quantized-KV decode kernel takes the head's shape, otherwise F16, never wider (#1107). Rows are written exactly like the
  trunk's (F32 -> F16 staging -> `quant_f16_to_q{8,4}_0`), byte for byte. A draft step reads the history in place with
  `attention_flash_mma_decode_gqa_split_kvq_*` (quantized) or the F16 tensor-core decode kernel; below their 256-key minimum
  the short history goes through the dequant scratch and the F32 kernel, which that minimum bounds. The head's attention reads
  are all single-row draft steps (the absorb writes K/V only), so the prefill and per-row verify tiers never see its cache.
  K, V and the position iota grow **in place** with `CudaGrowableDeviceBuffer` (address range reserved for the ceiling, pages
  mapped on growth); without the VMM API the copying growth remains. Per token on Bonsai-2: q4_0 **1,156 B** (2 x 576 + 4 iota),
  q8_0 2,180 B, f16 4,100 B, against 16,392 B counted before. `DOTLLM_CUDA_MTP_KV=f32` restores F32 storage for A/B runs only.
- **KV Q4_0 is not the GGUF Q4_0 layout.** KV blocks pack ADJACENT PAIRS (low nibble = even element), matching CPU
  `KvQuantize` and `quant_kv.cu`; the weight dequant (`dequant_q4_0_f16`) unpacks low/high HALVES. Always use
  `CudaKernels.LaunchKvDequantToF16` for KV data. (The eager `CudaQuantizedKvCache` path used the weight dequant until
  #956, permuting elements inside every 32-block.)
- **CLI selection (issue #967).** `run`, `bench` and `serve` accept `--kv-quant-k` / `--kv-quant-v` (`f16`, `q8_0`, `q4_0`);
  on `run` and `serve` they are synonyms of `--cache-type-k/-v` (giving both with different values is an error).
  `dotllm run --device gpu --kv-quant-k q8_0 --kv-quant-v q4_0` selects K8/V4. Precedence is **per side**:
  explicit flag, then `DOTLLM_HYBRID_KV`, then F16 (so `--kv-quant-k q4_0` with `DOTLLM_HYBRID_KV=q8_0` gives K4/V8, and
  `--kv-quant-k f16 --kv-quant-v f16` forces unquantized over the env var). `serve`'s `--cache-type-*` are unset by default (#1284: unset reads as "not given", leaving the env var in charge, and on CPU paged selects Q8_0 blocks); an explicit `f32` is also treated as "not given" by the CUDA hybrid-dense model; pass `f16` to force unquantized.
  The pure logic lives in `HybridKvStorage` (Core); the model exposes `ConfigureKvStorage(key, value)` (call before the
  first forward), `KvStorageLabel`, `ComputeKvBytes(maxSeq)` and `KvAllocatedBytes`; the VRAM ledger and the `run`
  summary share that byte math. `run` prints the effective format in the Memory box
  (`KV Cache  ... (N slots, KV k8v4 (K:Q8_0 V:Q4_0), 1664 MiB)`), `bench` prints a `KV ...` line after the table and
  records the flags in the results.csv settings column, `serve` logs `KV storage: ...` at startup.
  - A flag the selected model/backend cannot honour prints a `WARNING` naming the flag, model and backend, never silence:
    Vulkan (no quantized KV), split GPU/CPU hybrids, Qwen3MoeHybrid and Nemotron-H (own cache, no quantized storage), and
    `bench` on CPU / plain CUDA models (its `SimpleKvCache` ignores them). `--cache-window` is ignored (warned) for the
    hybrid-dense model: one format for the whole cache, no mixed-precision window.
  - Rejected with an error (exit 1 / startup failure): TurboQuant on this model, and quantized storage when
    `numKvHeads * headDim` is not a multiple of 32.
- `DOTLLM_HYBRID_VRAM_LEDGER=1` logs the model-owned KV/staging/scratch bytes once after the first attention call.

### Compact sliding-window KV on CPU (issue #1169)

A sliding-window layer with window `W` only ever reads the last `W` positions, so the CPU caches keep only those rows.

- **Opt-in by geometry.** `KvGeometry.FromConfig(config, compactSlidingWindows: true)` marks each sliding-window slot with its
  window (`ModelConfig.SlidingWindowOf(layer)`: `PerLayerSlidingWindow`, else `SlidingWindowSize` with `SlidingWindowPattern`).
  The plain `FromConfig(config)` is unchanged. Callers pass `model.SupportsCompactSlidingKv`, which only `TransformerModel`
  returns true for; other CPU models and GPU upload paths (`HybridPrefillDecodeStrategy.KeysSpan`) read rows by absolute
  position and never see a compact cache. TextGenerator's default cache, `run` / `chat` / `serve` quantized factories, `bench`
  and `perplexity` all pass it.
- **Layout.** A windowed layer gets `2 * (W - 1 + 64)` rows. When an append would overflow, the last `W - 1 + 64` committed rows
  move to the front and the layer's row base advances (`SlidingWindowRows`). A chunk larger than the buffer grows it for that
  chunk; the next compaction that fits shrinks it back. Full layers are untouched.
- **Attention.** `IWindowedKvCache.RowBaseOf(layer)` gives the position in row 0. Callers pass `positionOffset - base` and
  `seqKv - base`: masks are relative, K is stored after RoPE and sinks have no position, so the kernels are unchanged and the
  output is bit-identical to a full cache. The quantized kernel applies the base itself; `TransformerModel.AttendCachedF32`
  does it for F32.
- **Formats.** `SimpleKvCache` (F32) and `QuantizedKvCache` in pure mode (`--cache-window 0`, Q8_0 / Q4_0). The FP32
  mixed-precision window mode keeps full rows (rule 1: do not grow FP32 windows). There is no F16 CPU KV yet (#1107).
- **Rollback and prefix reuse.** The 64-row margin lets speculative rollback and prefix truncation step back that far.
  `CanTruncateTo(length)` is false once a windowed layer has dropped rows a query at `length` needs; `Rollback` then throws and
  the prompt cache treats the hit as a miss. Truncating to 0 always works. `SupportsExactF32PrefixCopy` is false.
  `KvCacheCopy.CopyContents` copies a windowed layer from its row base.
- **Savings.** At 262K context Flint (35 of 49 layers windowed at 513) needs ~14 GiB F32 / ~3.7 GiB Q8_0 for its 14 full layers
  plus ~0.15 GiB / ~0.04 GiB for the windowed ones, against ~49 GiB / ~13 GiB with full rows everywhere.
- Tests: `SlidingWindowKvCacheTests` (bit-identical attention through compactions, an oversized chunk, rollback in and past the
  margin, F32 / Q8_0 / Q4_0). Real weights: `NemotronProbe swa` runs one stream through a full and a compact cache.

### Compact sliding-window KV on Vulkan (issue #1176)

The same ring on `VulkanKvCache` (F16 for Flint, F32 also works). `SlidingWindowRows` now lives in `DotLLM.Core.Attention` and
only plans (`TryPlan` / `Commit`); each backend carries out the move.

- **Opt-in.** `VulkanTransformerModel.SupportsCompactSlidingKv` is true for Flint on a single device only, and `CreateKvCache(n)`
  follows it; `CreateKvCache(n, compactSlidingWindows: false)` is the full-length A/B baseline (`NemotronProbe swa ... vulkan`,
  `STEPS_FULLKV=1` for `steps`). Gemma-2/3/4, gpt-oss and Mistral-SWA stay on full rows: they also reach the fused RoPE+KV write,
  the batched forward or Gemma-4 shared-KV donors, which address rows by absolute position. A pipeline stage keeps full rows.
- **Compaction on the device.** `RecordUpdate` records the move into the forward's command buffer before the F16 write. When the
  kept rows do not overlap their destination (every decode compaction on the default ring) it is one `vkCmdCopyBuffer` per K / V;
  otherwise (a prefill chunk crossing the end of the ring) the rows stage through a cache-owned scratch sized for the largest compaction, for
  K and V, since `vkCmdCopyBuffer` forbids overlapping regions. Barriers come from the hazard tracker, or a blanket
  compute/transfer barrier on the untracked path. No host round trip.
- **Oversized chunks grow the ring before recording.** A chunk longer than the ring's free half needs a bigger buffer. Growing
  swaps buffer handles, so `Forward` calls `EnsureWindowCapacity(positions)` before it records and drops the kernels' cached
  descriptor sets when anything grew (as on a scratch resize); the kept rows move with a one-off device copy. The ring is
  grow-only on Vulkan (shrinking would invalidate descriptors again), so it settles at `W - 1 + 64 + chunk` rows.
- **Bit-identical by alignment.** The sink prefill kernel tiles the KV range in 256-row tiles from row 0, so an arbitrary base
  changes where a window crosses a tile boundary and the online-softmax rounding with it (measured ~1e-2 on synthetic logits).
  Vulkan therefore keeps every base a multiple of 256 (`SlidingWindowRows(..., baseAlignment: 256)`): a compaction keeps
  `W - 1 + 64` to `W - 1 + 64 + 255` rows and the default ring is `2 * (W - 1 + 64) + 255` rows (1,407 for Flint). The decode
  and small-row kernels split relative to the window start and are shift-invariant anyway. Prefill now runs the GQA flash sink
  twins (#1200), whose 16 / 32-row tiles divide 256 and whose window-start tile skip is exact, so the ring stays bit-identical.
- **Attention.** The forward passes `positions[0] - base` / `CurrentLength - base`; the sink, split-KV and small-row kernels are
  unchanged. The fused RoPE+KV write and the host-staged paths (`IngestFromHost`, `DownloadLayer`) refuse a compact cache.
- **Rollback / truncation** behave as on the CPU (`CanTruncateTo`, `Rollback`, `SetCurrentLength`, `Reset`).
- **Bytes** (Flint, F16, 2 KiB per token per layer; 14 full layers + 35 rings of 1,407 rows): 4K 392 → 208 MiB,
  32K 3.06 → 0.97 GiB, 262K 24.5 → 7.09 GiB.
- Tests: `FlintVulkanCompactKvTests` (synthetic Flint, window 20: an overlapping in-ring compaction, a grown ring and direct decode
  compactions against the full-length F16 cache and the CPU compact cache; rollback within / past the margin; reset and reuse).

### Muse Glimmer ring contract (#2410; CPU + Vulkan + CUDA)

Muse Glimmer 1.5 has 39 sliding layers (window 2048, RoPE) and 13 global layers (NoPE), pattern [S, S, S, G]. At 1M context only the 13 global layers may grow.
There is **one ring design on every device**: the compacting buffer of `SlidingWindowRows` (`DotLLM.Core.Attention`, #1169 / #1176), not modular
indexing. A device port implements exactly this contract and no other layout:

1. **Geometry.** `KvGeometry.FromConfig(config, compactSlidingWindows: true)` marks layer `l` windowed with `W = config.SlidingWindowOf(l)` (2048 on S layers, 0 on G).
   Global layers use absolute rows, `maxSeqLen` capacity.
2. **Rows.** A windowed layer owns `2 * (W - 1 + 64)` rows (`+ baseAlignment - 1` where the kernels tile from row 0: Vulkan 256 -> `SlidingWindowRows(..., baseAlignment: 256)`).
   Row `r` holds absolute position `BaseOf(layer) + r`. Rows are stored **after RoPE** (S layers), so a move never re-rotates; G layers have no RoPE.
3. **Append.** Before writing positions `[minPos, maxPos]`, call `TryPlan(layer, minPos, maxPos, currentLength, out move)`. If true, copy `move.Keep` rows from row
   `move.Shift` to row 0 (overlap-safe: staging copy when ranges overlap; grow the buffer first when `move.Resize`), then `Commit(layer, move)`. Then write position `p` at row `p - BaseOf(layer)`.
   `TryPlan` throws on a write below the base. This must be recorded on the device (no host round trip) in the same command stream / stream order as the write.
4. **Attention positions.** Pass the kernel `positionOffset - base` and `seqKv - base`, where `base = BaseOf(layer)`. Masks are relative, so the window test is
   `kv_rel > q_rel - W` unchanged (a key is visible iff `q_pos - k_pos < W`, the current key included: llama.cpp `LLAMA_SWA_TYPE_STANDARD`); the kernels need no ring awareness.
   The flash-decode / split-KV partitioning must be computed on `seqKv - base` too.
5. **Rollback / prefix reuse.** `CanTruncateTo(n)` is false once a windowed layer dropped rows a query at `n` needs (64-row margin); the prompt cache then treats a hit as a miss.
   Truncating to 0 always works. Prefix-snapshot copy of a windowed layer starts at its base.
6. **Quantized KV.** The ring must hold whatever the device's default KV format stores (Vulkan tq8 codes + norms #2299, CUDA F16), moved as stored; moving rows never re-quantizes. **Vulkan tq8 (#2434, `VulkanKvCache` geometry constructor)**: a windowed layer owns a ring of packed codes and norms (`2 x (W - 1 + 64)` rows + 256 alignment rows, each `numKvHeads x (4 x CodeUintsPerVec + NormBytes)` bytes, + the 4-byte straddle guard word); a compaction moves K codes, V codes, K norms and V norms at their own row widths (`PlanTqMove`: direct when `Shift >= Keep`, else staged side by side through one scratch), `EnsureWindowCapacity` regrows all four, and the encode writer starts at `position - base`. Norm rows must be whole words. Muse Glimmer only; Flint keeps full-length tq rows. At 65536 positions on the 4-layer test fixture the ring holds 3.9x fewer bytes than full-length rows.
7. **Bytes.** KV per token per layer, F16: `2 (K,V) * 2 KV heads * 128 * 2 B = 1 KiB`. At 1M: 13 global layers = 13 GiB F16, plus 39 rings of ~4.2K rows = 0.16 GiB.
8. **Tests every port needs.** (a) compact vs full-length cache, bit-identical (or within the dtype's rounding) attention across >= 2 compactions with a window smaller than the prompt;
   (b) one oversized chunk (> ring free half); (c) decode-step compactions; (d) rollback inside and past the margin; (e) a prompt/context where `pos > 2 * (W - 1 + 64)` so the ring wraps.
   Mutants: window off by one, base not subtracted, compaction copy range off by one (each must fail (a)).

Reference implementations: CPU `SimpleKvCache` / `QuantizedKvCache`, Vulkan `VulkanKvCache.RecordUpdate`. The synthetic Muse Glimmer GGUF (`MuseGlimmerGgufTests`, window 4) is the fixture.

## Paged KV-Cache

Inspired by OS virtual memory paging. This is the **memory management** half of PagedAttention (vLLM): block-based allocation, ref counting, CoW. The **kernel** half (attention reading non-contiguous blocks directly) is the default on CPU since #1268 (the attention kernel reads F16/Q8_0 blocks in place, prefill and decode) and the default for CUDA decode since #1839 (issue #200's kernel; `DOTLLM_ATTN_PAGED_NATIVE=0` opts out; prefill still gathers — see the CUDA section below; #1270 tracks the CUDA follow-up). Any future Vulkan paged cache still needs it.

### Why

**Batch serving memory efficiency**: `SimpleKvCache` pre-allocates `maxSeqLen × layers` per sequence. With 10 concurrent requests averaging 200 tokens but `maxSeqLen=4096`, that's 40K tokens worth of buffers for 2K tokens of actual data — ~95% waste. A shared block pool allocates on demand and reclaims blocks on completion, keeping waste <4%.

**Foundation for downstream steps**: The ref counting and CoW infrastructure enables:
- **Step 37 (advanced prefix sharing)** — hard requirement. Cross-sequence block sharing (e.g., shared system prompt) is impossible without block tables and ref counting.
- **Step 43 (speculative decoding)** — benefits from cheap block-level rollback on draft rejection and CoW fork for draft branching, though `SimpleKvCache.SetCurrentLength()` truncation works as a fallback.
- **Beam search** (future) — beams share prefix blocks via `Fork`, diverge via CoW.

**When it doesn't help**: Single-sequence CLI inference. One sequence uses most of its allocation. This is why paged is opt-in for `run`/`chat` and default-on only for `serve`.

### Design
- Divide cache into fixed-size **blocks** of B tokens (B = 16).
- **Block table** per sequence: maps logical positions to physical blocks (page table).
- **Free pool**: blocks allocated on demand, returned on completion.
- Memory waste: <4% (vs ~60% for static pre-allocation).

### Operations
- **Allocate**: When sequence needs more blocks, pop from free pool.
- **Free**: On sequence completion/eviction, return all blocks to pool.
- **Copy-on-write**: For beam search — beams share prefix blocks (ref-counted). On divergence, copy the shared block.
- **Fork**: For prompt caching — new sequence references existing prefix blocks.

### Attention Integration (CPU: direct block reads, #1268)

`PagedKvCache` implements `IPagedKvCache` (Core): block size, uniform `KvStride`, the block table (`BlockIds`) and
per-layer views of the physical K/V block storage, whose `DType` is the row type. `TransformerModel.AttendCachedF32`
sends a paged cache to `Attention.Execute(float*, IPagedKvCache, ...)`, which reads the blocks in place: no gather and no
staging. It is the same kernel as the quantized-cache path (`ExecuteHeadGroup`), generalised over row addressing
(contiguous / ring / paged, a paged block resolved once per run of rows, not per row) and row type (F32 / F16 / Q8_0 /
Q4_0, one head slice decoded into a `headDim` scratch by the existing per-row helpers). It supports a custom score scale
(Gemma `query_pre_attn_scalar`, Granite), softcap, sinks and sliding windows, and partitions heads across workers with
`PartitionRange` like the contiguous path; up to 4 query heads sharing a KV head run together so each cached row is
decoded once for the group. Rows with ≤ 2048 visible keys take the contiguous path's single-shot softmax,
longer rows the same tiled online softmax, so **F32 blocks reproduce the contiguous kernel bit for bit** (#530; tested).

**Block row type** (`KvBlockPool` / `PagedKvCacheFactory` `elementType`): **Q8_0 when no KV type is specified** (#1284), F16 when one is. Q8_0 was faster than F16 at every
context in the #1268 decode benchmark (ctx 512: 172 vs 125 us; 4096: 1.12 vs 0.85 ms; 16384: 4.55 vs 3.18 ms) at about half the bytes, with
comparable logit drift. The default applies on the CPU paged path (`serve`, `run --paged`, `chat --paged`) for uniform non-hybrid models, no
mixed-precision window, head dim a multiple of 32; startup logs `INFO: KV cache: no type specified; using Q8_0 paged blocks ...`. Any other model
keeps F16 blocks (or its own cache). Explicit choices are honoured: `--cache-type-k f16 --cache-type-v f16` (or `f32`) gives F16 blocks, and
`q8_0` for both gives Q8_0 blocks. Mixed (only K or only V given) is unchanged: a lone `f16`/`f32` side gives F16 blocks, a lone `q8_0`/`q4_0`
side uses the quantized simple cache. F32 only as a reference for bit-identity tests. Bytes per token (K+V, all layers), Llama-3.2-1B (16 L × 8 KV heads × 64):

| rows | bytes/token | Llama-3.1-8B (32 L × 8 × 128) |
|---|---|---|
| F32 (before) | 64 KiB | 256 KiB |
| F16 (explicit `f16`) | 32 KiB | 128 KiB |
| Q8_0 (default, #1284) | 17 KiB | 68 KiB |

The old per-sequence F32 staging (`2 × maxSeqLen × kvStride × 4` bytes, allocated eagerly: 64 MiB for Llama-3.1-8B at 8k)
is gone from the attention path: `GetKeysRef`/`GetValuesRef` still exist for callers without a paged kernel (other
architectures, KV handoff) and decode into staging that is allocated **lazily**, on first use. `DownloadLayer` decodes
straight into the caller's buffers. `PagedKvCache.AllocatedBytes` is the bytes of the blocks this sequence holds plus any
staging (shared prefix blocks are counted by every holder); the pool's reservation is `KvBlockPool.AllocatedBytes`.

Decode attention, one token, 16 q / 4 KV heads, head dim 64, fragmented pages (`PagedAttentionBenchmarks`, 8 threads,
Zen5): before = F32 blocks gathered into staging + contiguous kernel; after = blocks read in place.

| ctx | before (F32 gather) | after F16 | after Q8_0 | after F32 |
|---|---|---|---|---|
| 512 | 256 µs | 172 µs | 125 µs | 93 µs |
| 4096 | 2.00 ms | 1.12 ms | 0.85 ms | 0.78 ms |
| 16384 | 10.7 ms | 4.55 ms | 3.18 ms | 4.81 ms |

F16/Q8_0 blocks change greedy output only at near-ties: on SmolLM-135M, teacher-forced logits differ from the F32 simple
cache by at most 0.94 (F16) / 0.90 (Q8_0), against 0.84 for the existing Q8_0 `QuantizedKvCache`, with top-1 agreement
14/15 for all three (`PagedKvCache_Blocks_TrackSimpleCacheLogits`).

### Key Classes

- `KvBlockPool` — Fixed-size pool of KV blocks. Per-layer contiguous storage, 64-byte aligned. Free list with `Interlocked` ref counting for thread safety.
- `KvBlockTable` — Per-sequence mapping from logical positions to physical block IDs. Supports `Fork` (shared prefix) and `EnsureWritable` (copy-on-write).
- `PagedKvCache : IPagedKvCache, IHostStagedKvCache` — Paged cache read in place by the CPU attention kernel; legacy contiguous views decode into lazy staging. Drop-in replacement for `SimpleKvCache`.
- `PagedKvCacheFactory` — Creates `PagedKvCache` instances backed by a shared `KvBlockPool`.

### CUDA Paged KV-Cache (issue #252)

GPU-resident mirror of the above, in `DotLLM.Cuda`:

- `CudaKvBlockPool` — Same `[totalBlocks, blockSize, kvStride]` shape as `KvBlockPool`, but block
  storage lives in device memory (FP16, matching `CudaKvCache`'s on-device element type) instead of
  host `NativeMemory`. Allocation/free-list/refcount bookkeeping stays host-side (a C# `lock` +
  `Interlocked`, identical to the CPU pool) — only block storage and copy-on-write duplication
  (`CopyBlock`) touch the device. Built around `KvGeometry` (per-layer stride) rather than a single
  scalar stride, matching `CudaKvCache`/`CudaQuantizedKvCache`'s existing generalization for
  Gemma-4's non-uniform layer shapes.
- `CudaKvBlockTable` — Per-sequence block table, same semantics as `KvBlockTable` (`Fork`,
  `EnsureWritable`/CoW, `SeedSharedBlocks`, `SnapshotFullBlocks`), except `EnsureWritable` drives a
  device-to-device async copy on a caller-supplied CUDA stream instead of `Buffer.MemoryCopy`.
- `CudaPagedKvCache : IKvCache, IPerLayerKvCache` — Device-pointer-only cache (mirrors
  `CudaKvCache`/`CudaQuantizedKvCache`'s convention: `Update(ITensor/TensorRef)`,
  `GetKeys`/`GetValues`, and `GetKeysRef`/`GetValuesRef` all throw `NotSupportedException`). Driven
  via `UpdateDevice` (block-boundary-batched D2D writes, allocating/CoW'ing blocks as needed) and
  `PrepareAttentionScratch` (gathers this layer's blocks into a contiguous FP16 scratch buffer via
  D2D copies — the GPU-side equivalent of `PagedKvCache`'s staging-buffer gather). The existing
  CUDA attention kernels are unmodified; they read the gathered scratch exactly like a plain
  `CudaKvCache`'s buffer.
- `CudaPagedKvCacheFactory` — Creates `CudaPagedKvCache` instances backed by a shared
  `CudaKvBlockPool`, mirroring `PagedKvCacheFactory`.
- Wired into `CudaTransformerModel` via `CreateKvBlockPool`/`CreatePagedKvCache`, and into `--paged`
  for the `run`/`chat`/`serve` CLI commands.
- `CudaTransformerModel.ForwardBatch` (issue #251) is a real, fused-launch-sequence override — no
  longer the `IModel` per-sequence-loop default — so `ContinuousBatchScheduler`-driven multi-sequence
  decode on CUDA runs through this cache's dispatch too, not just single-sequence `run`/`chat`.

**Decode reads the pool in place (issue #200's kernel, default since #1839)**: single-token decode
uses `attention_f16_paged`, which reads K/V rows through per-layer arrays of block base device
pointers (`CudaPagedKvCache.PrepareNativeBlockPtrs`), and writes the new row with
`CudaPagedKvCache.FusedRopeAndUpdateDevice` (one `fused_rope_kv_write_f16` launch at the block base +
offset-in-block, the same kernel the contiguous cache uses). `DOTLLM_ATTN_PAGED_NATIVE=0` restores the
gather path for both. Prefill (`seqLen > 1`), layers with attention sinks and stale PTX still gather
into the contiguous scratch (`PrepareAttentionScratch`).

- **Why the gather was the bottleneck (#1839).** The gather issued two `cuMemcpyDtoDAsync` per block
  per layer per step. TwIL-8B (40 layers, block size 16) at 686 tokens is 43 blocks, so about 3,440
  copies per token. On an RTX 3060 under WDDM each one costs about 30 µs whatever its size. That is
  about 110 ms per token, which took decode from 34.7 to 6.8 tok/s. The bytes moved (about 110 MB
  per token) would take well under 1 ms. The cost grows with context: at 4,030 tokens it was 1.7 tok/s
  against 17.3 non-paged.
- **Pointer-array upload.** All layers' K and V pointers live in one pinned host array and one device
  array (`[kv][layer][maxBlocks]`). They are rebuilt and uploaded with one stream-ordered
  `cuMemcpy2DAsync` only when `CudaKvBlockTable.Version` changes: a new block (every 16 tokens), a
  copy-on-write, a seed, a fork or a free. The #200 version did two synchronous H2D copies per layer per
  token, about 17 ms per token at 40 layers.
- **Kernel V loop.** `attention_f16_paged` walks the tile one block run at a time. The #200 loop did a
  runtime-divisor div/mod and a dependent block-pointer load on every serial iteration, which cost
  about 8 ms per token at 686 tokens and 46 ms at 4,030.
- **Measured (RTX 3060, TwIL-8B Q4_K_M, `run -n 64`, 2 runs each):**

  | prompt | gather (before) | paged in place | non-paged |
  |---|---|---|---|
  | 670 tokens | 7.8 tok/s | 32.1-32.3 | 34.4-34.7 |
  | 4,020 tokens | 1.6 | 14.2 | 17.3 |

  Greedy text is identical across all three at both lengths. The remaining gap at 4K is the paged
  kernel itself (#1270); attention at depth is slow for both paths (#1682).

**Still not wired**: `ContinuousBatchScheduler`'s own paged-pool-aware preemption/prefix-trie logic
(`pagedPool:` parameter) is CPU-`KvBlockPool`-typed and does not drive `CudaPagedKvCache` — CUDA
requests still get scheduled without paged-cache-aware preemption, even though the cache itself is
now paged. This is a separate scheduler-integration gap, not part of #200's scope.

### CLI

```
# CLI (run/chat): paged is opt-in
dotllm chat model.gguf --paged

# Server (serve): paged is on by default, opt-out with --no-paged
dotllm serve model.gguf                 # paged KV-cache active
dotllm serve model.gguf --no-paged      # simple KV-cache

# API-only server (no web UI)
dotllm serve model.gguf --no-ui
```

### Limitations (v1)

- CUDA now has a paged KV-cache (issue #252, see above) via `CudaPagedKvCache`. Hybrid (CPU+GPU
  split-layer) models still fall back to their native KV-cache — `CudaKvBlockPool`'s per-layer
  shape assumes every layer's storage lives on one device, which doesn't fit the hybrid split.
- CPU: q8_0 K+V selects Q8_0 blocks (uniform, non-hybrid models, no mixed-precision window); any other quantized KV
  request falls back to `QuantizedKvCache` with a warning. CUDA: falls back to `CudaQuantizedKvCache`.
- CPU paged caches need a uniform per-layer KV stride: Gemma-4 / MiMo-V2 (per-layer KV widths) use the simple cache.
- The legacy `GetKeysRef`/`GetValuesRef` (CPU) staging results are only valid until the next call
  (shared buffer). CUDA's `CudaPagedKvCache` doesn't implement `GetKeysRef`/`GetValuesRef` at all —
  there's no single contiguous device pointer to hand back without a gather — callers must use
  `PrepareAttentionScratch(layerIndex, stream)` instead.
- CUDA paged KV-cache is not wired into `ContinuousBatchScheduler`'s paged-pool-aware preemption —
  see the CUDA section above.
- CUDA decode reads paged blocks in place by default since #1839 (issue #200's kernel, see the CUDA
  section above and `docs/perf/CUDA_PAGED_ATTENTION_DESIGN.md`). CUDA prefill still gathers, and the
  paged kernel has no sink epilogue or sliding-window tile skip yet (#1270). CPU's `PagedKvCache` reads blocks directly
  since #1268; a future Vulkan paged cache would need its own kernel (see `docs/ROADMAP.md`'s "Paged
  attention kernels" row).

## KV-Cache Quantization

Compress cached K/V to extend context capacity:

| Format | CPU (vs FP32) | GPU (vs FP16) | Quality Impact |
|--------|---------------|---------------|----------------|
| FP32 (CPU) / FP16 (GPU) | 1× (baseline) | 1× (baseline) | None |
| Q8_0 | 3.76× | 1.88× | Minimal |
| Q4_0 | 7.11× | 3.56× | Small (for older tokens) |

### Implementation

**Dual-region storage** with quantize-on-evict:
1. **Quantized buffer** (append-only): Q8_0/Q4_0 blocks for positions outside the window
2. **Full-precision ring buffer**: FP32 (CPU) or FP16 (GPU) for the most recent W tokens

On each new token write, the oldest window entry is quantized and appended to the quantized buffer. Separate key/value quantization types are supported (e.g., Q8_0 keys + Q4_0 values).

### Key Classes
- `QuantizedKvCache` — CPU implementation in `DotLLM.Engine`
- `CudaQuantizedKvCache` — GPU implementation in `DotLLM.Cuda`
- `IQuantizedKvCache` — Interface extending `IKvCache` for quantized access
- `KvCacheConfig { KeyDType, ValueDType, MixedPrecisionWindowSize }` — Configuration

### Attention Integration
- **CPU**: Per-tile dequantization inside tiled attention kernel (`Attention.ExecuteTiledQuantizedHead`). Phase 1 processes quantized region with on-the-fly dequant, Phase 2 reads FP32 window directly.
- **GPU (CUDA dense, `CudaQuantizedKvCache`, #1850)**: read in place, no history scratch (CLAUDE.md rule 2). A position costs exactly its
  K and V block bytes (TwIL-8B q8_0: 85 KiB/token vs 160 KiB F16; before #1850 a shared F16 K+V scratch added 4 B x max stride per
  position, 4 KiB on TwIL-8B).
  - `attention_kvq` (`native/kernels/attention_kvq.cu`): `attention_f16` with each Q8_0 / Q4_0 element dequantized in registers
    (`__float2half(d * q)`, the eager dequant's expression) and rows past the quantized length read from the FP16 window ring at slot
    `t % window`. Bit-identical to dequant-into-scratch + `attention_f16`. Decode (eager and the windowed decode graph's
    `attention_kvq_dyn`) and every prefill the tensor-core kernel does not take: sliding window, sinks, a window ring, head dims
    other than 64 / 128, GQA groups above 8, fewer than 16 rows. A head that straddles 32-element blocks (head_dim % 32 != 0, e.g.
    hd80) is read one element at a time; the cache only requires the whole KV row to be a multiple of 32. Both K and V must be
    q8_0 / q4_0: an f16 + block mix is refused when the cache is created (it failed at the first KV write before).
  - `attention_flash_mma_prefill_kvq` (`native/kernels/attention_flash_mma_prefill_kvq.cu`, Ampere+): tensor-core causal prefill,
    head_dim 64 / 128, F16 output. Each raw head row is staged in shared memory with 8-byte (hd128) / 4-byte (hd64) `cp.async`
    copies issued one tile ahead and decoded in place with packed-half2 math (#1923, bit-identical; before, each thread
    `__ldg`-decoded its chunk synchronously: 1.13x q8_0 / 1.15x q4_0 at 31K keys on the RTX 3060). Its F16
    entry serves the dense F16 cache's prefills since #1923 (`DOTLLM_CUDA_F16_FLASH_PREFILL=0` opts out). Cold prefill and the #1847
    prefix-reuse suffix prefill (`position_offset > 0`) share it, so q8_0 no longer goes through G3 over a dequantized scratch
    (#1846's suspect path is gone for q8_0). `DOTLLM_CUDA_KVQ_FLASH_PREFILL=0` forces the scalar kernel.
  - The quantize step writes one launch per contiguous run of rows (#1845; it was one per row: ~237K launches for a 2,966-token
    TwIL-8B prefill).
  - Neither path has an expansion fallback. `CudaQuantizedKvCache.ReferenceDequantScratch` keeps the pre-#1850 path as a
    test-only oracle (lazily allocated, no env var).
- **GPU (others)**: the Vulkan quantized caches still dequantize into a scratch (#1139); TurboQuant no longer does on CUDA and Vulkan (#1892, read in place); the CUDA
  hybrid host reads Q8_0 / Q4_0 in place (#956 / #1094).

### CLI
```
--cache-type-k q8_0    # key quantization (f32, q8_0, q4_0); synonym --kv-quant-k (also on bench)
--cache-type-v q4_0    # value quantization (f32, q8_0, q4_0); synonym --kv-quant-v (also on bench)
--cache-window 64      # recent tokens in full precision (0 = all quantized)
```

Orthogonal to weight quantization — Q4_K_M model can use Q8_0 KV-cache.

## MLA KV-Cache (DeepSeek-V2 / V3)

MLA decouples Q head-dim from V head-dim (V2-Lite: qk=192, v=128) and adds
a shared MQA-style rope-K that broadcasts across heads — neither fits the
per-head-uniform `IKvCache` shape that GQA/MHA caches assume. A dedicated
`MlaExpandedKvState` lives next to `TransformerModel` for this reason.

**Loader default**: HF and GGUF config extractors both set `MlaConfig.UseHybridMlaCache = true` for `Architecture.DeepSeekV2` / `Architecture.DeepSeekV3`, so production code paths get **Phase C** (hybrid latent + absorbed decode) without needing per-call configuration. Phase A remains active and is the numerical oracle; tests that build `MlaConfig` directly (bypassing the loader) still default to Phase A. The default flip lives at commits `4b54a72` (HF) and `4724397` (GGUF) — pre-flip, V2-Lite at `max_position_embeddings=163840` allocated ~68 GB and OOM'd on most hosts.

### Phase A — expanded reference cache

`src/DotLLM.Models/Architectures/MlaExpandedKvState.cs`. Per layer:

- `K_nope[layer]` : `[maxSeqLen, numHeads * qkNopeHeadDim]` — per-head non-rope K
- `V[layer]` : `[maxSeqLen, numHeads * vHeadDim]` — per-head V
- `KPe[layer]` : `[maxSeqLen, qkRopeHeadDim]` — shared rope-K (post-rotation)

All 64-byte aligned native memory, lazily constructed on the first MLA
forward and reset when the caller signals a fresh sequence by passing
`positions[0] == 0`. Not re-entrant; single-stream only (beam search or
batching needs per-sequence instances). Caller-supplied `IKvCache` is
ignored for MLA layers.

This layout is the PoC scalar kernel's scratch layout made persistent —
storage is 1:1 with what the kernel already computes, so zero shape
translation. Memory: ~16.6 KB per token per layer at F32 for V2-Lite;
on a 27-layer 8K context that's ~3.6 GB. The purpose of Phase A is
**correctness oracle**: generation works end-to-end and a split call
(prefill + step-by-step decode) produces logits that match a single-call
forward over the combined range within 1e-4.

### Phase B — pure latent + W_UK absorbed (landed)

The production memory win (per the DeepSeek-V2 paper, §2.1.2): store
the *compressed* latent `c_kv[kv_lora_rank]` per token (512 floats for
V2-Lite) alongside the shared `k_pe[qk_rope_head_dim]` (64 floats) —
a single `[kv_lora_rank + qk_rope_head_dim] = 576` value per token per
layer, 7.2× smaller than Phase A at F32. Attention math absorbs `W_UK`
into Q on-the-fly: `Q_latent[h] = Q_nope[h] @ W_UK_T[h]` (size
kv_lora_rank) and `score[h, t, s] = Q_latent[h] · c_kv[s] + Q_pe[h]
· k_pe[s]`. Output uses absorbed `W_UV`: `out[h] = W_UV[h] @ (softmax
· c_kv)`. vLLM's MLA backend is the reference implementation.

Lives at `src/DotLLM.Models/Architectures/MlaLatentKvState.cs` +
`src/DotLLM.Cpu/Kernels/MlaAttention.ExecuteLatent`. Selected via
`MlaConfig.UseLatentCache = true` (mutually exclusive with
`UseHybridMlaCache`).

### Phase C — hybrid: latent persistence + Phase A-equivalent prefill expand + absorbed decode (landed, default)

The production-shipping path mirrors vLLM's MLA backend: prefill
(`seqLen > 1`) expands cached latents through `W_UK` / `W_UV` into
local scratch and runs the standard 192-dim per-head MHA loop
(compute-bound at long seqKv); decode (`seqLen == 1`) delegates to
`ExecuteLatent` — the absorbed 576-dim MQA-style read of the compact
latent cache (bandwidth-bound at decode). Both paths persist the
SAME latent form (c_kv + k_pe per token) to `MlaLatentKvState` —
Phase A's expanded per-head K_nope/V is local prefill scratch and is
discarded. A decode step therefore consumes exactly the latents a
pure-Phase-B prefill would have written, so the absorbed kernel can
run over them without re-expansion.

Lives at `src/DotLLM.Cpu/Kernels/MlaAttention.ExecuteLatentHybrid`.
Selected via `MlaConfig.UseHybridMlaCache = true` (mutually
exclusive with `UseLatentCache`). **Default for DeepSeek-V2/V3 from
the loaders.**

Phase A is the numerical oracle for Phase B / Phase C: oracle tests
prove split-call match against the expanded-cache reference at 1e-3
drift on real-weight prompts.

## Simple Prompt Caching (Step 54)

Live KV-cache reuse for multi-turn conversations. No paged attention required — works with `SimpleKvCache`.

### Design: Live Reuse (not Snapshots)

After each generation, the KV-cache is transferred to a `PrefixCache` instead of being disposed. On the next call:

1. `PrefixCache.FindMatch(promptTokenIds)` scans entries (max 1–4) with element-wise prefix comparison (`MemoryExtensions.CommonPrefixLength`, SIMD-vectorized).
2. On hit: `SimpleKvCache.SetCurrentLength(matchedTokens)` truncates visible length. Suffix tokens are prefilled at positions `[matchedLen..promptLen)`.
3. On miss: fresh KV-cache allocated, full prefill as usual.

No data copying on cache hit. The same KV-cache object persists across calls.

### Key Classes

- `PrefixCache` — LRU cache with configurable max entries. Owns cached KV-cache instances.
- `PrefixCacheEntry` — Token sequence + live KV-cache + LRU timestamp.
- `SimpleKvCache.SetCurrentLength(int)` — Truncates visible length for prefix reuse.

### Multi-turn Chat Pattern

Each turn's prompt = previous prompt + assistant response + new user message. The stored token sequence (prompt + generated) shares a prefix with the new prompt. Typical cache hit rate: near 100%.

### CLI

```
--no-prompt-cache      # Disable (enabled by default in chat/serve)
--prompt-cache-size 1  # Max cached sessions (1 for chat, 4 for serve)
```

### Scope

- CPU `SimpleKvCache` only. QuantizedKvCache and GPU caches fall back to no caching.
- Cache cleared on model swap, `/clear` command (CLI), or `POST /v1/cache/clear` (server).

### Stats

`InferenceTimings.CachedTokenCount` reports how many prompt tokens were served from cache. Displayed in CLI output, API `timings.cached_tokens`, and Chat UI stats bar.

## Advanced Prompt Caching / Prefix Sharing (Step 37)

Cross-request prefix sharing on top of paged KV-cache. Shared system prompts
are computed once and reused by every subsequent request, regardless of which
sequence first filled the trie.

### Problem

Many requests share the same system prompt (e.g., all chat requests in a deployment).
Recomputing KV-cache for the shared prefix is wasteful.

### Solution: Prefix Trie (RadixAttention-style)

A block-granular radix trie of computed KV blocks. Each path from the root
corresponds to a sequence of physical blocks in the shared `KvBlockPool`; the
tokens that filled each block are the "label" on that edge.

- Walks one step per `BlockSize` (16) tokens of prompt.
- FNV-1a 64-bit hash keys the child map; full-token comparison guards against
  collisions (the trie reuses **full** blocks only).
- Per-node `RefCount` + `LastTouchedTicks` so zero-refcount LRU leaves are
  evictable on block-pool pressure.

### Key Classes

- `PrefixTrie` — the radix structure itself. `Lookup` / `Insert` /
  `Release` / `EvictOneLru` / `RegisterNamedPrefix` / `UnpinNamedPrefix`.
- `PrefixTrieManager` — single integration seam in front of `PagedKvCache`.
  Owns the trie + the paged-cache factory; mints per-sequence caches seeded
  with the longest matching prefix and routes completion back into the trie.
- `PrefixCacheConfig` — `Enabled` (default true when paged is active),
  `MaxPrefixDepth` (token cap, 0 = unbounded), `EvictionEnabled`.

### Refcount Lifecycle

For each block in the trie:

1. **Trie ref**: created when `Insert` links a freshly-computed block.
   Released when the node is evicted.
2. **Sequence ref**: created when `Lookup` matches a block (one per
   `Admit` call). Released when the sequence's `PagedKvCache.Dispose` runs.
3. **Named-prefix pin**: created when `RegisterNamedPrefix` pins a path.
   Released by `UnpinNamedPrefix`.

LRU eviction picks zero-refcount nodes (no active sequence, no pin); the
trie ref is then released and the block returns to the pool.

### Scheduler Integration

`ContinuousBatchScheduler` accepts an optional `PrefixTrieManager`. When
present, admission seeds a new sequence's cache from the trie (only the
suffix runs through `Forward`) and completion pushes new blocks back so
later requests reuse them. The admission loop calls `TryEvict` to relieve
block-pool pressure before refusing admission — active sequences are NOT
preempted (that's Step 59).

`TextGenerator` accepts an optional `PrefixTrieManager` too; it takes
precedence over the simple `PrefixCache` from Step 54. Both engine paths
(scheduler + single-session generator) benefit from the trie.

### Server API

- `GET /v1/prompt-cache` — stats for the active trie.
- `GET /v1/prompt-cache/{id}` — inspect a named prefix.
- `POST /v1/prompt-cache/{id}` — pre-warm + pin a named prefix
  (body: `{ "prompt": "..." }` or `{ "token_ids": [...] }`).
- `DELETE /v1/prompt-cache/{id}` — unpin a named prefix.
- `DELETE /v1/prompt-cache` — clear the entire trie.
- `prefix_id` field on chat/completion requests — best-effort hint that
  validates the named prefix exists before the request runs.

### Limitations (Step 37 MVP)

- Block-level (16-token) match granularity — partial trailing blocks
  are NOT shared.
- Paged KV-cache only (CPU). GPU caches fall back to the per-sequence
  Step 54 behaviour. Quantized KV-cache fall back too.
- Eviction only frees zero-refcount blocks. Preempting active sequences
  to make room is deferred to Step 59 (priority-based scheduling).
- The trie walks linearly to find a node by block id during `Release`;
  good enough for typical depths (< 1024 blocks) but a future tweak.

### Snapshot lineage: exact vs approximate rows (chunk-cache L7)

Chunk-level KV reuse (#1542) will put **approximate** K/V into a sequence: rows assembled from
position-independent chunk entries, or selectively recomputed. A prefix snapshot taken afterwards must
never be restored by a request that did not ask for approximation, and must never be reported as
`cached_tokens`. Both prefix stores carry the lineage; nothing in the engine creates approximate rows
yet, so every existing caller sees unchanged behaviour (all rows exact, all defaults).

- **Rule.** A snapshot is approximate from the first row whose K/V came from assembly or recompute;
  every later row attended to it and is approximate too. Rows before it are exact.
- **`PrefixCache` (Step 54).** `PrefixCacheEntry.FirstApproxRow` (`int?`, `null` = all exact).
  `FindMatch(prompt)` and `FindMatch(prompt, allowApprox: false, out _)` cap the match at
  `FirstApproxRow` (and pick the best entry by the capped length). Only with `allowApprox: true` does
  `FindMatch(prompt, allowApprox, out approxRowsReused)` restore the full match, reporting the approximate rows
  separately; on equal match length it prefers the entry with more exact rows.
  `Store(tokens, cache, firstApproxRow)` sets the tag; on the live-reuse path it **replaces** the old tag,
  so an exact recompute after an approximate snapshot is stored exact. A caller that restored approximate
  rows passes the earlier of the restored entry's `FirstApproxRow` and its own first approximate row.
- **`PrefixTrie` / `PrefixTrieManager` (Step 37).** Each node has `IsApprox`; a block holding any
  approximate row is approximate (mid-block rows taint their block). Approximate nodes sit in the child
  map under a salted key, so an exact and an approximate node for the same tokens coexist as siblings.
  `Admit(prompt, maxSeqLen, allowApprox = false)`: an exact lookup never enters an approximate node; with
  `allowApprox` the walk prefers the exact child and falls back to the approximate one.
  `RecordCompletion(cache, tokens, firstApproxRow = null)` inserts blocks from the earlier of the first
  approximate block restored at admission and `firstApproxRow / BlockSize` as approximate.
  `RegisterNamedPrefix` pins exact paths only.
- **Counting.** `PrefixAdmission.CachedTokens` (→ `cached_tokens` / `cache_n`) and `PrefixTrie.HitTokens`
  count exact rows only. Approximate restored rows are `PrefixAdmission.ApproxRowsReused` (→
  `chunk_cache.tokens.prefix_reused_approx`). Prefill starts at `PrefixAdmission.RestoredTokens`
  (= `CachedTokens + ApproxRowsReused`; equal to `CachedTokens` without `allowApprox`). With approximate
  restores, `HitTokens + MissTokens` is less than the prompt length: approximate rows are in neither.
- **Limitations.** An approximate trie node is not upgraded in place when an exact recompute arrives;
  the exact sibling is linked beside it and the approximate one ages out by LRU. With `allowApprox` the walk
  is greedy exact-first and never backtracks, so it can stop on a shorter exact branch when the approximate
  sibling's subtree is longer (lost reuse, not a correctness issue). Recurrent prefix
  snapshots (`RecurrentPrefixSnapshotCache`) carry no tag: chunk reuse rejects recurrent and hybrid
  models (`chunk_model_unsupported`).

### Bonsai-2 quality gate and recommended format (#973)

RTX 3060 12 GB, Bonsai-2 27B PQ2_0, flash prefill (#962), v2 decode + fused quantized decode (#988).
Perplexity: `DOTLLM_HYBRID_KV=<fmt> dotllm perplexity <gguf> --device cuda --kv-cache f32 --context 512 --max-tokens 8192`
(wikitext-2 test; without `--kv-cache` the CUDA hybrid-dense model scores cacheless over exact F32 K/V and is blind to KV format).
Needles: 3 secrets at 10/50/90% depth, greedy; token counts are 18,011 / 35,888 / 71,811.

| KV | PPL | vs F16 | needles 18k / 36k / 72k | peak VRAM 36k / 72k | decode tok/s @72k |
|---|---:|---:|---|---|---:|
| F16 | 10.2350 | - | 3/3, 3/3, does not fit | 11.7 GB / - | - |
| Q8_0 | 10.2346 | -0.004% | 3/3, 3/3, 3/3 | 10.7 GB / **12.08 GB** | 18.1 |
| K8V4 | 10.2529 | +0.18% | 3/3, 3/3, 3/3 | 10.5 GB / 11.5 GB | 17.1 |
| Q4_0 | 10.2661 | +0.32% | 3/3, 3/3, 3/3 | 10.2 GB / 10.95 GB | 18.8 |

Decode sweep (Q4_0, 64 tokens per point): 18.9 tok/s at ctx 512, 19.5 at 4k, 19.7 at 16k, 18.9 at 32k, 18.4 at 64k.

**Recommendation (12 GB card):** Q8_0 up to ~36k (indistinguishable from F16, 1 GB headroom). Beyond that
prefer K8V4 (+0.18% PPL, 11.5 GB at 72k) or Q4_0 (10.95 GB) - Q8_0 at 72k peaks at 12.08 GB of 12.29 and is
one allocation from WDDM paging. Needle retrieval is a coarse test; the PPL deltas are the fine-grained signal.
# Recurrent prefix snapshots

## LFM2 convolution checkpoints and sequence prefixes (#1028)

CPU and Vulkan LFM2 models implement model-owned recurrent checkpoint/restore and
independent per-sequence prefix snapshots. A prefix snapshot owns both the attention
KV prefix and the short-convolution history; restoring it into another sequence leaves
the KV cache at the captured length. The caller must capture recurrent state immediately
after exactly that prefix has been consumed. Both backends support interleaved sequences
through serialized `ForwardBatch` calls; this does not make simultaneous calls on one
model instance thread-safe.

The initial CPU path supports `SimpleKvCache` host F32 storage. The
`IKvCache.SupportsExactF32PrefixCopy` capability opts a cache into complete, lossless
F32 copying with explicit per-layer geometry. Compressed and paged caches have not
opted in: capture returns null and restore rejects them before changing the destination.
Vulkan snapshots retain F32 KV and convolution buffers on the same device. Snapshot
ownership, state/cache geometry, device identity and disposed resources are validated.
Callers own and dispose snapshots; they can restore an intact snapshot repeatedly.

These APIs do not implement per-row recurrent snapshots, add an LFM MTP head, or add
the host/disk transport described below to LFM models.

## Host tier for models with snapshot transport (#1033)

Recurrent and hybrid models need both attention KV rows and recurrent state to reuse a
conversation prefix. Retaining only KV rows is insufficient. Multi-slot snapshots keep
independent copies of both, match the longest token prefix, and evict least-recently-used
entries when the configured entry or memory limits are reached. A request still forwards
at least one suffix token to produce its next-token logits.

`--prefix-snapshots 20 --prefix-snapshot-host-budget 8GiB` enables bounded multi-session
retention on models with snapshot transport support. The default remains one snapshot and
no host tier. The host budget counts snapshot buffers, including recurrent state; it does
not include model weights or the active device KV cache. Pinned host memory cannot be
paged out, so configure a budget appropriate to the machine's available RAM.

The active snapshot uses device storage when admitted by the backend's memory policy.
Cold snapshots can use page-locked host memory and restore their exact stored bytes instead
of prefilling the conversation again. A model/configuration change invalidates snapshots;
failed restores are discarded as misses. Transfers and generation remain serialized around
the live state. `DELETE /v1/prompt-cache` clears recurrent snapshots as well as the attention
prefix trie.

For a representative F16 layout, 16 attention layers × two K/V tensors × 1,024 elements ×
two bytes gives 64 KiB per token. Use the loaded model's reported KV geometry and
snapshot byte counts for budgeting. That layout needs about 1.83 GiB for
30,000 tokens, plus recurrent state (about 150 MiB in the issue's example), so an 8 GiB
host budget holds roughly four such snapshots. Quantized KV retains its raw packed format
and reduces this storage proportionally to the actual format block size.

Streaming timing extensions expose `cached_tokens`, `cache_tier` and `cache_restore_ms`.
`GET /v1/prompt-cache` includes recurrent occupancy, host bytes and tier-specific hit
counters even when no paged prefix trie is active. The NVMe spill tier is tracked separately
in #1034; configuring the host tier does not enable disk persistence.

CUDA transport retains raw F16, Q8 or Q4 KV rows and independent convolution/GDN state;
it does not expand quantized rows to F32. Device admission reserves at least 512 MiB of
free VRAM beyond the snapshot allocation. Multi-slot mode captures a first-seen prompt
at its penultimate token so alternating conversations can reuse their first visit.
Multi-slot hits leave MTP disabled, because the snapshot copies only the trunk, and rerun a suffix token to regenerate logits.
The default single slot keeps the MTP head with its snapshot, so its hits do speculate (#1088, below).
Snapshot ownership is tied to the model instance and forward settings. Entries do not
survive a process restart; persistent storage belongs to #1034.

The initial independent CUDA transport covers the Qwen3 hybrid dense model family,
including Bonsai. Models without the snapshot-provider capability retain their existing
single-slot behavior even when a larger entry count is requested; these flags do not add
transport support to another backend or architecture.

## MTP on a single-slot prefix hit (#1088)

A recurrent-prefix hit skips the cached prefix's forward, and the MTP head drafts from its own KV, which must cover the
whole sequence (#469). Before #1088 a hit therefore decoded without speculation. The single-slot snapshot shares the
live KV handle rather than copying it, and the head now gets the same treatment:

- **What the snapshot keeps.** The request's head state (`IMtpState`) stays alive with the entry, plus a mark taken at
  the snapshot boundary (`IMtpState.MarkPrefix`): the head's length and the trunk hidden row its next absorb pairs with.
  The head's rows below the mark stay valid for the same reason the trunk's KV rows do: every later write is at or
  beyond the boundary.
- **What a hit does.** It rolls the head back to the mark with the trunk (`IMtpState.TryResumeAt`), raising the head's
  ceiling to the trunk KV's length when the hit grew it. The suffix prefill then absorbs from the mark exactly as a cold
  run would. The draft logits match a cold run's: bit for bit on the CPU, and within 1.2e-7 on CUDA.
- **Plain turns keep the head in step while MTP may be used.** A request that takes the snapshot carries the head
  through its prefill even when it decodes plain (the adaptive gate picked plain, or logprobs were requested), as long as
  the gate forecasts MTP for a coming request (`MtpAdaptiveGate.LikelyUsesMtpNext`: an arm still unexplored, MTP the
  measured winner, or a re-probe due). Otherwise a plain first turn would leave every later hit without a head, and the
  gate could never try MTP. Once plain decode measures faster, plain turns stop feeding the head and the session's later
  hits stay plain; the next miss starts a fresh head.
- **Why not copy or recompute it.** Copying the head's F32 KV into the snapshot costs about 8 KiB/token of extra memory
  and a copy on every turn, and the single slot already shares its storage. Recomputing it needs the trunk's hidden
  state at every cached position, which is the cost of the prefill the hit exists to skip.
- **What it costs.** Memory: the head's KV now lives between requests and during hit turns, which the context fit
  already counts when MTP is on. Compute: a turn that feeds the head pays its absorb in the prefill, so in time to first
  token. On Bonsai-2 27B on an RTX 3060 the CUDA absorb measured about 0.2 ms per prompt token (3% of the trunk's
  prefill, 0.7-1.0 s on a 4k-token agent turn); hence the forecast above.
- **Limits.** The multi-slot tiers (`--prefix-snapshots` > 1) copy only the trunk, so their hits stay plain. Backends
  whose head state cannot mark (the Vulkan states) keep no head, so their hits stay plain too, and their plain turns
  never feed one (the first head made shows the states cannot resume).

With no snapshot held, a prompt that shares nothing usable with the previous one (the first turn of a conversation)
now snapshots at its own end. The second agent turn then hits instead of re-prefilling the first.

## Mid-history resume: step checkpoints (#1286)

An agent that trims an old tool result resends a prompt that diverges from the cached history in the middle. The
single-slot snapshot sits at the end of the last prompt, so before #1286 that was a miss and a full re-prefill.

`--prompt-cache-step N` (chat and serve; `RecurrentPrefixCacheOptions.StepTokens`) checkpoints the recurrent state every
N prefill tokens, at absolute positions that are multiples of N. Idea from azllm's `--prompt-cache-step`.

- **Resume.** A new request finds where it diverges from the cached history and resumes from the deepest checkpoint at
  or before that point. It rolls the KV back there and re-prefills only the rest.
- **KV is shared.** Attention KV is per token, so every checkpoint along one history shares the single slot's KV
  handle. A step copies only the recurrent (GDN/conv) state, in its own dtype
  (`IModel.RecurrentStateCheckpointBytes`).
- **Invalidation.** Checkpoints past the resume point are dropped, because the request overwrites those rows.
- **Bounds.** The newest (deepest) `--prompt-cache-step-keep K` steps are kept, default 8; `StepBudgetBytes` adds an
  optional byte cap. When steps are on, the boundary a hit moves past is kept as a step too, so a retried turn (#1090)
  resumes there.
- **Default off.** Each step is a full recurrent-state copy, which needs sign-off under the avoid-state-copies rule.
  Bonsai-2 27B holds about 150 MiB of state per checkpoint, so eight steps cost about 1.2 GiB (in VRAM on CUDA/Vulkan).
  Enable it where agent traces trim history.
- **MTP.** A mid-history resume decodes plain, because the MTP head is marked only at the snapshot boundary.
- **Scope.** Steps live on the single-slot path only (CPU, and CUDA/Vulkan hosts with `CheckpointRecurrentState`). The
  tiered cache (`--prefix-snapshots` > 1) and the continuous-batch scheduler copy KV rows into every snapshot, so
  periodic snapshots there would copy the history again and again. They wait for KV rows shared with the snapshot
  (#1111). A model that cannot size its checkpoints takes no steps.

Measured on CPU (Bonsai-2 2B PQ2_0; `HybridMidHistoryResumeProbe`, `DOTLLM_HYBRID_RESUME_PROBE=1`), step 512:

- **Trace.** A 3,523-token agent trace. The second request trims the middle tool result, giving 2,392 tokens that share
  1,222 with the first.
- **Resume and output.** The resumed request restored the step at 1,024 and re-prefilled 1,368 tokens. Its greedy output
  is identical to a cold prefill.
- **TTFT.** 127 s resumed against 467 s cold. Absolute times are inflated by other workloads on the box, so read the ratio,
  not the seconds.
- **Size.** One checkpoint is 19.3 MiB (F32 GDN + conv state); the six steps held cost 115.6 MiB.

## Agent-aware prefix policy (#1654)

Agent harnesses (Claude Code, Codex) interleave one long conversation with many short requests: subagents that repeat the
project instructions, title or summary side requests over the same history, and unrelated quick calls. Every prefix cache
above was LRU, and a hit on the live-KV `PrefixCache` or the single recurrent slot *truncates or replaces* the entry it hits.
So a 3k-token subagent that shared only the system prompt destroyed a 100k-token conversation for 2k tokens of saving,
and the conversation's next turn re-prefilled everything. Idea from the halogen-flash review (`.docs/HALOGEN_FLASH_REVIEW.md`
T6; ideas only, its engine is closed). **The default since #1778** for `dotllm serve`, `dotllm chat` and the tray-launched
server; `--prompt-cache-policy lru` (`DOTLLM_PREFIX_POLICY=lru`) keeps the pre-#1654 behaviour exactly. The policy decides
only what is *reused*, never what is computed: output is unchanged. The engine types (`PrefixCache`, `PrefixTrie`,
`PrefixCacheConfig`, `RecurrentPrefixCacheOptions`, `ContinuousBatchSchedulerOptions`) still default to `Lru` when constructed
directly; the default lives in `ServerOptions.DefaultPromptCachePolicy`, which every server and CLI path threads through.

Why agent is the default (#1778): agent clients send side requests to the same server between turns (a tool or `web_fetch`
summariser, compaction, an advisor). Under `lru` such a request adopts and truncates the conversation's live-KV entry, or
replaces the single recurrent snapshot, and turns 2 and 3 re-prefill almost the whole prompt. Measured on Strix Halo
(Vulkan, dev `1ee7e803`, ~6.8k-token prompt + 12 tools, 3 turns, a short side request between turns):

| model | `lru` turn 2/3: cached tokens, wall | `agent` turn 2/3: cached tokens, wall |
|---|---|---|
| TwIL-8B Q4_K_M (dense Granite) | 3, 9.5-11.8 s | 6863 / 6883, 2.0 s |
| Qwen3.8-27B Q4_K_M (hybrid) | 986, 25 s | 6754 / 6776, 6 s |
| Bonsai-2-27B PQ2_0-MTP (hybrid) | 986, 31-33 s | 6754 / 6776, 4.1 s |

Without side requests `lru` already reuses the prefix (TwIL: 6863/6884). The cost of `agent` is that the side requests stop
reusing the cache (TwIL side request 0.5 s -> 1.3 s; hybrids ~4-6 s). `ServerPrefixCacheWiringTests` reproduces the scenario
on the CPU live-KV path in CI, with an explicit `lru` control arm.

One rule, applied by every cache through `PrefixRetention` (`src/DotLLM.Engine/PromptCache/PrefixCachePolicy.cs`):

- **Token clock.** Each cache counts the prompt tokens it has been asked about (hit or miss). An entry's *age* is the tokens
  read since its last use divided by its own length. At age >= 1 it has **expired**: about its own length of other prompt
  tokens has been read since it was last used.
- **Own-length eviction.** When a cache is over capacity it gives up the entry with the largest age (LRU breaks ties), not the
  least recently used. A 100k conversation used a moment ago (age 0.09 after 9k of side traffic) outlives a 3k side request
  stored after it (age 2). Applied to: `PrefixCache` (live KV: Vulkan, CUDA, `--no-paged`), `PrefixTrie` zero-ref leaf eviction
  (paged CPU; a leaf's length is its path in tokens, so long conversations shorten from the tail last),
  `RecurrentPrefixSnapshotCache` (`--prefix-snapshots` tiers, all four removal sites) and the scheduler's recurrent entries.
- **Protected conversations.** A request that would *destroy* an entry (shares only part of it: a hit would truncate the rows
  past the share, a miss would replace the slot) and is **not the same conversation** runs cold, on its own KV, without a
  snapshot and without touching the entry, while the entry is unexpired. Counted as `protected_misses` (`/v1/prompt-cache`,
  `dotllm.engine.prefix_cache.lookups{result="protected"}`). Once the entry has expired the request takes over as before, so
  equal-sized peers (a classifier's questions) still churn exactly as under LRU. Applied to `PrefixCache` and the single
  recurrent slot; the tiered and trie caches never destroy an entry on a hit, so they only need the eviction rule.
- **A protected miss seeds from the entry (issue #1780).** On the live-KV `PrefixCache` (Vulkan, CPU `--no-paged`), a protected
  miss copies the protected entry's shared rows into its fresh cache and prefills only the rest. The rows are clamped to the rows
  the entry holds and to `promptLen - 1`, and must number at least `ProtectedSeedMinTokens` (256).
  - It uses `IKvPrefixSeedable.TrySeedPrefixFrom`, implemented by `SimpleKvCache` (memcpy) and `VulkanKvCache` (device to device).
    Both copy in the same element format, with no widening, and refuse other geometry or compact windows.
  - The entry is untouched: no truncation, no clock refresh. The copy lands in the allocation the miss makes anyway, so it adds no
    memory.
  - This keeps agent's protection and recovers lru's reuse for a same-conversation request that diverged before the save point (a
    client inserting a message mid-history: lru 9,277 cached of 11,734, agent 0 before #1780).
  - `SeedFromProtectedEntry` in `TextGenerator` is the single seam where a miss starts from rows it did not compute; a future prompt
    KV seeder (#1590) can plug in there.
  - The recurrent slot and tiered snapshots cannot do this. A snapshot holds state only at its boundary, and the state after the
    shared prefix was never captured, so that request stays a miss there.
  - Tests: `AgentProtectedSeedTests` (CPU, greedy identity) and `VulkanKvCacheSeedTests` (GPU).
- **Save point = conversation identity.** The server passes `InferenceOptions.SavePointPrefix`: the prompt up to the start of
  the last *non-assistant* message's content, a user message or the tool result an agent loop ends with (derived from a marked
  re-render, because on Qwen3 templates a head render is not a prefix of the full one). With a system prompt and one user
  message the save point is the end of the system prompt, so any request with the same system prompt may destroy a one-turn
  entry: by design, a one-turn entry is cheap to rebuild and the shared prefix is what both want. A later request that shares everything before that message is the **same conversation** (a retry, an
  edited or compacted last message, or a side request over the same history) and may resume destructively; one that shares
  less is another conversation and is protected. Without the hint (raw completions), sharing at least half of the entry stands
  in. The single slot also **checkpoints the recurrent state at the save point** (a step checkpoint: state bytes only, KV
  shared), so the same-conversation branch resumes there instead of re-prefilling the history (halogen's SNAP3).
- **End-of-reply checkpoint.** After a request on the slot's KV finishes, the single slot checkpoints the state at the end of
  the reply (the rows the KV holds: prompt + every forwarded generated token, at least `RecurrentPrefixMinTokens` past the
  boundary). The next turn repeats the reply, so it resumes after it rather than before it. Skipped when the entry keeps a
  resumable MTP head (a resume past the head's mark would decode plain) and when the client's re-tokenisation of the reply
  diverges (the prompt-end boundary is still there, so that case costs nothing extra). Both checkpoints share the step budget
  (`--prompt-cache-step-keep`, default 8) and need no `--prompt-cache-step`.
- **Not implemented, deliberately.** Cached last logits for an exact repeat (halogen caches them so a retry costs zero
  prefill): one row of F32 logits per entry is FP32 storage (`docs/PRECISION.md` rule 1), an F16 copy could flip greedy near
  ties, and the saving is one decode-step forward per exact repeat. The exact-repeat path re-runs the last prompt token as
  before. A "lead" entry for the tiered cache (a second capture at the shared system-prompt boundary) is also left for a
  follow-up: it is a KV copy per capture there.

What to expect (synthetic session in `AgentPrefixPolicyReplayTests`: 6 main turns, two 2-turn subagents sharing the project
instructions, 6 unrelated requests; token counts, so contention-proof): under LRU the main conversation's first turn after
each side block reuses only the shared system prompt; under the agent policy it reuses the whole previous turn, and the
subagents' second turns pay for it on the single slot (they re-prefill their own first turn, since the slot is held). The
tiered cache (`--prefix-snapshots N`) is where both win. Numbers are in PR for #1654.

Where it meets the chunk cache (#1542, `DotLLM.ChunkReuse`): untouched. Chunk reuse decides which rows can be *assembled*
(lineage, `FirstApproxRow`); this policy decides which whole entries are *kept* and which requests may truncate them. An
assembled entry carries its lineage through `PrefixCache.Store` unchanged.

## Disk spill below the host tier (#1034)

Use all three limits to retain more conversations than fit in pinned memory:

```shell
dotllm serve --model MODEL --device gpu --prefix-snapshots 20 --prefix-snapshot-host-budget 8GiB --prefix-snapshot-disk-dir ./prefix-cache --prefix-snapshot-disk-budget 40GiB
```

The disk directory and a positive disk budget must be supplied together. Cold snapshots
spill as raw packed KV plus recurrent state; their token sequences remain indexed in
memory, so prefix matching performs no disk reads. Successful reloads report
`cache_tier: disk`. Recurrent statistics include `disk_entries`, `disk_bytes`,
`disk_budget_bytes`, `disk_hits` and the implemented `disk_transport`.

The current transport is `file-stream`: overlapped file handles with provider-owned
pinned CUDA transfers. Native DirectStorage/CUDA external-memory and cuFile integration
remain unavailable in this implementation. Startup reports the selected disk transport
or that disk caching is unavailable for the provider or directory. This path does not
claim a CPU-free GPU read.

Disk accounting includes metadata and temporary writes. Leave enough disk budget for
an atomic spill while a protected reload is in progress; a capacity calculation based
only on final snapshot payloads can require additional evictions. Host accounting also
reserves incoming snapshot bytes before import. Corrupt, truncated, mismatched or failed
reads become cache misses and trigger ordinary prefill.

Each cache owns a private session subdirectory. Files are written to temporary names,
flushed and atomically renamed; checksums and bounded metadata are validated before
state import. Clear, eviction and model changes remove owned files. Restart persistence
is disabled: a new process creates a new session directory and does not load old files.
An abrupt process termination can leave an orphaned session directory; after confirming
its process has stopped, remove that directory manually. Live-instance budgets do not
include orphaned files from earlier processes.
