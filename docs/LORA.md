# LoRA Adapter Support — dotLLM

> **Status**: per-request LoRA serving is implemented (roadmap step 47). The server takes a
> `lora_adapter` request field on `/v1/chat/completions` and `/v1/completions`; adapters are
> registered with `POST /v1/lora/load` behind `--allow-lora-admin`, and the CLI `run` takes `--lora`.
> See [SERVER.md](SERVER.md) for the wire details. This document is the original design: where
> it and the code differ, the code is authoritative.

## Overview

LoRA (Low-Rank Adaptation) enables fine-tuned model behaviors without modifying base weights. Multiple adapters can coexist on the same base model, with per-request adapter selection.

## How LoRA Works at Inference

For each adapted linear layer:
```
y = x @ W + α × (x @ B) @ A
```
- `W`: frozen base weight [d_in × d_out]
- `B`: down-projection [d_in × r] (r = rank, typically 8-64)
- `A`: up-projection [r × d_out]
- `α`: scaling factor (usually `alpha / rank`)

The LoRA delta `α(xB)A` adds <5% compute overhead for typical ranks.

## Adapter Loading

### Format Support
- **SafeTensors**: Primary format. Adapter weights as `{layer_name}.lora_A.weight` and `{layer_name}.lora_B.weight`.
- **GGUF**: Possible future support for quantized adapters.

### PEFT adapters on llama.cpp GGUF bases: q/k row order (#2200)

llama.cpp's `convert_hf_to_gguf.py` permutes the rows of `q_proj` / `k_proj` for the Llama family (`LlamaModel.undo_permute = True`: HF's `rotate_half` pairing becomes the
interleaved pairing of NORM RoPE): GGUF row `h*hd + 2i + c` holds HF row `h*hd + c*hd/2 + i`, with `n_head` heads for q and `n_head_kv` for k (`LlamaModel.permute`).
`convert_lora_to_gguf.py` sends adapter tensors through the same `modify_tensors`, so an adapter GGUF's `lora_b` is already permuted. A Hugging Face PEFT directory is in HF
order, so `PeftAdapterLoader` applies the same row permutation to the q/k up-projection (`lora_B`, dotLLM's `A`) when the base config says the base is such a GGUF
(`LlamaCppQkRowPermutation`; the factors stay unmerged, the permutation is a one-time load step, and every backend gets it because the loader is shared). Before #2200 it did
not, and a PEFT adapter with q/k sites on these bases was applied to the wrong rows **silently** (no error, plausible but wrong output).

| Base | GGUF q/k rows vs HF | PEFT q/k rows permuted at load |
|---|---|---|
| `llama` GGUF (HF Llama 1/2/3, Mistral, Mixtral, TinyLlama, Falcon3/Falcon-E, Mistral consolidated format (stored interleaved already; from reading the converter, not tested)), `llada`, `mistral3`, `granite`, `granitemoe`, `smollm3` | permuted | yes |
| the same architectures loaded from safetensors (HF order, NeoX RoPE) | HF order | no |
| `deepseek2` / `deepseek3` (NORM, but HF stores the rope dims interleaved and the converter does not permute) | HF order | no |
| NEOX architectures (Qwen 2/3/3.5, Phi, Gemma, OLMo 2, LFM2, gpt-oss, BitNet, ...) | HF order | no |

The base is permuted when `config.Architecture` is in {Llama, Mistral, Mixtral, Granite, GraniteMoe, SmolLM3}, its effective RoPE is NORM and it has no MLA
(`LoraQkRowOrders.BaseRowsArePermuted`, in Core). Every architecture the GGUF loader gives NORM RoPE is classified with a reason in
`NormRopeArchitectureClassificationTests`, so a new one fails that test until someone decides. The rules:

- **Both loaders convert, and record the result.** A PEFT directory starts in HF order. An adapter GGUF starts in llama.cpp order when its `general.architecture`
  is a permuting one (`llama`, `llada`, `mistral`, `mistral3`, `mixtral`, `granite`, `granitemoe`, `smollm3`), else HF order. Both are converted to the order of the
  base config they are given: permuted for a GGUF of those families, inverse-permuted for an HF-order (safetensors) base. The result is recorded in
  `LoraAdapter.QkRowOrder`. An adapter with no q/k site is `Unspecified`.
- **Admission refuses a mismatch.** `LoraAdmission.EnsureSupported` (engine, server, CLI) refuses an adapter whose recorded order differs from the model's, with
  `LoraNotSupportedException` (HTTP 400 `lora_not_supported`). This catches an adapter loaded for one base and offered to another: a model swap, a Mistral
  safetensors to GGUF swap of the same shape, or a load that raced a swap. The composer refuses a stack of adapters in different orders.
- **The server needs a current model.** The `POST /v1/lora/load` registry reads the current model's config at each load (the registry survives model swaps). It
  refuses a PEFT directory when no model config is current (bare start, after an idle unload, mid-swap), rather than store it in a guessed order. Load the
  adapter after the model is active. The library loaders without a config record the source order, so admission still checks them.
- **DoRA.** The magnitude vector `m[out]` of q/k sites is permuted with the rows. The norm `||W0 + s*B*A||` is formed later against the base, so base row `o` pairs
  with converted adapter row `o`.
- **Row width comes from the factor.** The row width of the permutation is taken from the source tensor's shape and must equal
  `LoraAdapterMath.SiteRank`; otherwise the load stops rather than touching memory of an unknown width. This matters for per-site ranks (#2207).

**Evidence (`PeftRopePermuteRealOracleTests`, env-gated `DOTLLM_PEFT_ROPE_PERMUTE_ORACLE`, fixtures from `Reference/gen_peft_rope_permute_oracle.py`).** Tiny random HF models
(hidden 64, 2 layers, 4 heads, 2 KV heads, head_dim 16), a real peft LoRA (rank 4) on q/k/v/o, GGUF and adapter GGUF made by llama.cpp's own converters; max |logit
difference| over the last 4 of 16 positions against transformers + peft (adapter effect 4.15 on llama, 4.65 on qwen3):

| case | before #2200 | after |
|---|---|---|
| llama GGUF + PEFT dir | **1.70** | 4.7e-6 |
| llama GGUF + adapter GGUF | 4.7e-6 | 4.7e-6 (not permuted twice) |
| llama safetensors (HF order) + adapter GGUF (permuted by the converter) | **2.6-3.8** | 3.8e-6 (inverse-permuted) |
| llama safetensors + PEFT dir | 3.8e-6 | 3.8e-6 |
| llama GGUF + DoRA PEFT dir (magnitudes moved off init; effect 4.23) | 0.64-0.96 with the rows permuted but not the magnitudes | 1.0e-3-2.1e-3 (tolerance 3.1e-3) |
| qwen3 GGUF (control) + PEFT dir / adapter GGUF | 1.6e-6 | 1.6e-6 |

The DoRA "after" error is about 500x the plain-LoRA one; the DoRA path itself is the source (the same arm with the magnitudes wrongly placed is 400x worse).

Mutants, each failing the oracle:

| Mutant | Max error |
|---|---|
| no permutation | 1.70 |
| the inverse permutation | 3.13 |
| k only | 4.49 |
| k with the query head count | 4.67 |
| permuting every base (qwen3 control) | 4.86 |
| permuting the adapter GGUF too | 2.56 |
| DoRA magnitudes not permuted | 0.96 |
| adapter GGUF never converted on a safetensors base | 3.78 |

`PeftQkRowPermutationTests` (always on, no fixtures) also fails on:
- the first five;
- the DoRA mutant;
- dropping the admission check (the three swap windows);
- dropping the server's no-config refusal (bare start, idle unload);
- taking the row width from the rank bookkeeping unchecked;
- a server registry that captures the config at construction.

Earlier validations: the Zorbland check (Qwen3-4B, NEOX) and the Bonsai 2 / 2.5 adapters (`qwen35`, adapter GGUFs) used unaffected bases. The Phase 4d macro-benches on
`Llama-3.2-1B-Instruct.Q8_0.gguf` used an affected base with a synthetic adapter, but measure speed only (row order does not change cost). The TinyLlama PEFT integration tests
load the base from safetensors (HF order).

### Adapter Metadata
```
LoraAdapter:
  Name: string
  Rank: int
  Alpha: float
  TargetModules: string[]   (e.g., ["q_proj", "v_proj", "k_proj", "o_proj"])
  Layers: Dictionary<string, (A_tensor, B_tensor)>
```

## IAdapterManager Interface

```
IAdapterManager:
  LoadAdapter(name, path) → void
  UnloadAdapter(name) → void
  GetAdapter(name) → LoraAdapter?
  ListAdapters() → IReadOnlyList<string>
```

## Runtime Application

### Per-Request Adapter Selection
Each request specifies `lora_adapter: "adapter_name"` (or null for base model). The `RequestContext` carries the active adapter ID through the inference pipeline.

### Adapted Layer Forward Pass
```csharp
public Tensor Forward(Tensor input, RequestContext ctx)
{
    var output = input.MatMul(baseWeight);  // Always compute base

    if (ctx.AdapterId is not null &&
        adapterManager.GetAdapter(ctx.AdapterId) is { } adapter &&
        adapter.Layers.TryGetValue(layerName, out var lora))
    {
        var delta = input.MatMul(lora.B).MatMul(lora.A);
        output.AddInPlace(delta, scale: lora.Alpha / lora.Rank);
    }

    return output;
}
```

## Multi-Adapter Batching

In continuous batching, different sequences may use different adapters:

1. **Group by adapter**: Partition batch into groups sharing the same adapter (including "no adapter").
2. **Base matmul**: Batched across all sequences (same base weight).
3. **LoRA delta**: Computed per adapter group, added to corresponding outputs.

This is less efficient than uniform batching but the LoRA matmuls are small (low rank) so the overhead is modest.

**Scheduler contract (#2143).** `ContinuousBatchScheduler` carries the request's adapter on every forward of the sequence and groups a mixed batch by adapter *instance* (base group first, results scattered back in submission order; two distinct adapters that share a name are different groups). An adapter sequence never reads or writes the KV prefix trie and never restores or files a recurrent snapshot: the trie is keyed by tokens only, so adapter-conditioned KV must not be served to the base model or to another adapter. The adapter is admitted at `Submit` through the model the scheduler runs (`IModel.RequireAdapterAcceptable`: site names everywhere, and on `TransformerModel` the shapes too; then `IModel.RequireBatchedAdapterAcceptable`, whether the batched forward can carry it), so an adapter resolved for a model that was swapped out is refused there (`LoraNotSupportedException`, mapped by the server to 400 `lora_not_supported`, also after the SSE response has started) instead of failing a batch together with its co-batched requests. On the other hosts only site names (and what each host's own hook checks) are admitted, so a shape error can still surface from a forward; when a group of a mixed batch throws, only that adapter group's sequences fail (the base and the other adapters continue). The server resolves the name against the admitted model's view; a swap that lands after the model is bound disposes the scheduler, which cancels its queued and active adapter requests (HTTP 503 `model unavailable`, never re-run on another model). Draining in-flight scheduler work on a swap is #2135. The lifetime of the adapter itself (an unload while a queued or active request holds it) is not handled here: the scheduler holds the adapter object for the life of the sequence and nothing pins it; the adapter-lease work in the sibling PRs is what closes that.

## Adapter Stacking (multi-adapter composition)

Distinct from per-sequence batching above, **stacking** composes 2+ adapters onto a *single* request — e.g. `--lora instruct --lora tooluse --lora coding`, optionally weighted (`--lora coding=0.7`). The composed behaviour is the additive sum of each adapter's delta:

```
y += Σᵢ  wᵢ · (αᵢ/rᵢ) · (x · Bᵢ) · Aᵢ
```

Because the delta is linear, `LoraComposer.Compose` realises this by **rank-concatenation** into a single composite adapter: `B = [B₁;…;Bₙ]` (rows stacked on the rank axis), `A = [A₁'|…|Aₙ']` (columns concatenated, each `Aᵢ' = (wᵢ·αᵢ/rᵢ)·Aᵢ`), with the composite's `Alpha = Rank = Σrᵢ` so the runtime `scale = Alpha/Rank = 1`. The composite is an ordinary `ILoraAdapter`, so **every backend (CPU, CUDA, hybrid) applies it through the existing single-adapter path with no kernel changes**. There is no composite-rank cap (#2143): the composite's rank is the sum of the stacked ranks, and each backend sizes its stage-1 scratch from it and admits the factor upload against free device memory (a stack that does not fit is a `DeviceMemoryAdmissionException`, not a cap).

Constraints (current): stacked adapters must have **uniform site coverage** (every `(layer, projection)` targeted by one is targeted by all) and **F32 weights**. A single `--lora` bypasses composition entirely (so non-F32 single adapters are unaffected). GPU stacked-parity is validated by a separate env-gated test.

## Per-site rank and scale: rsLoRA, `rank_pattern`, `alpha_pattern` (#2172)

An adapter no longer has one rank and one scale. `LoraLayerWeights` carries an optional **`SiteRank`** and **`SiteScale`** (0 / NaN = "the adapter's"), `ILoraAdapter.Rank` is the
**maximum** site rank (PEFT does the same, `model.py:524`, so any scratch sized from it fits every site), and every consumer asks the adapter view, never the weights:
`ILoraAdapter.RankFor(in w)` and `ILoraAdapter.ScaleFor(in w)` (a `--lora x=0.5` blend weight multiplies inside `ScaleFor`, so a patterned adapter keeps its weight). Factors are stored at
their own rank, **not padded** to the largest: the CPU `LoraProjection`, `MlaAttention`, `MoeSwiGluMlp`, the Qwen3.5 hybrid, the stage-2 rank-16 fast path (gated per site), the CUDA stagers
(`CudaLoraWeights`, `CudaLoraWeightsF16`: per-site rank and scale out of `TryGet`) and every CUDA launch, the Vulkan uploader (`VulkanLoraAdapter`: the scale is folded into `B` per site; packed
expert banks pad a slot of lower rank with zeros inside that private device layout only), `LoraComposer` (the composite rank at a site is the sum of the stacked sites' ranks) and the
content digest (`ModifierSetDigest`, hashed only when a site carries an override, so a uniform adapter's digest is unchanged) all read the site's own values.

**PEFT** (`PeftSiteRules`, peft 0.18.1): `use_rslora` gives `scale = lora_alpha / sqrt(r)` (`tuners/lora/layer.py:200-203`, Embedding `913-916`), else `lora_alpha / r`, with the **resolved**
per-module `r` and `lora_alpha`. `rank_pattern` / `alpha_pattern` are resolved per module exactly as `tuners/lora/model.py:187-190` + `utils/other.py:1410-1418` do: each key is a regex tried as
`^(.*\.)?(key)$` against the module name (the tensor name without `base_model.model.` and without `.lora_{A,B}[.default].weight`), keys are tried **in the config file's order** and the first match
wins (peft writes `sort_keys=True`, so a peft-saved file is alphabetical; a hand-written file keeps its order), no match falls back to the global `r` / `lora_alpha`, and `proj` does **not**
match `q_proj`. The loader checks the tensors against the resolved rank and refuses a mismatch by name. A fused-expert (`target_parameters`) adapter takes one rank and scale for the whole adapter: a
pattern that gives the experts a different rank or scale than the largest-rank site is refused by name (the per-expert entries that path produces carry no per-site override).

**GGUF** (`GgufLoraAdapterLoader`): llama.cpp's `convert_lora_to_gguf.py` writes only `lora_alpha` (`adapter.lora.alpha`) and ignores `use_rslora`, `rank_pattern` and `alpha_pattern`, and
`llama-adapter.h` `get_scale` reads the rank **per tensor** (`b->ne[0]`), so a rank-r tensor scales `alpha / r`. We match that: mixed-rank GGUF adapters load (they used to be refused), each site at
`alpha / its own rank` (scale 1 when the key is absent or 0). A converted rsLoRA or `alpha_pattern` adapter therefore has the **wrong** scale in llama.cpp as well as here (the information is not in the
file); convert it with the scale baked in, or load the PEFT directory.

Verification: `PeftRankScaleOracleTests` compares every site's `ScaleFor * A_up * B_down` with `get_delta_weight("default")` of the real `peft` (`scripts/lora/peft_rank_scale_oracle.py`, which writes
`scripts/lora/fixtures/peft_rank_scale_oracle.json`); `LoraMixedRankForwardTests` (CPU dense host, ranks 1-16, per-site scales, a blend weight, a stack) against an independent merged-weights model;
`GgufLoraAdapterLoaderTests` for the llama.cpp rule; the qwen35moe hybrid on CPU (`Qwen3MoeHybridMixedRankLoraTests`), CUDA (`CudaQwen3MoeHybridMixedRankLoraTests`) and Vulkan
(`VulkanQwen3MoeHybridMixedRankLoraTests`).

## Embedding and LM-head LoRA (#2173)

PEFT `target_modules` containing `embed_tokens` / `lm_head` (llama.cpp: `token_embd` / `output`) load as two MODEL-level sites, keyed with `LoraAdapter.ModelLayerIndex` (-2) and the
names `embed_tokens` / `lm_head`.

| Site | PEFT tensors | Stored as | Application |
|---|---|---|---|
| `embed_tokens` | `...embed_tokens.lora_embedding_A` `[r, vocab]`, `...lora_embedding_B` `[hidden, r]` (bare Parameters: **no** `.weight` suffix) | `InputDim = vocab`, `OutputDim = hidden`; B (down) `[r, vocab]` = `lora_embedding_A` verbatim, A (up) `[hidden, r]` = `lora_embedding_B` | a **column gather**, not a GEMM: `row(t) += scale * A * B[:, t]`, F32 accumulate, added **before** the Gemma embedding scale (peft multiplies the adapter output by the module's `embed_scale` too) |
| `lm_head` | `...lm_head.lora_A.weight` `[r, hidden]`, `lora_B.weight` `[vocab, r]` (next to `model`, not under it) | an ordinary linear site | `logits += scale * A (B h)` on the raw logits, **before** the Granite divisor and the Gemma soft-cap (llama.cpp applies `build_lora_mm(output)` before both); all producers (`RunLmHead`, last-row-only, the batched `ForwardBatch` head with each request's own adapter) |

**Tied embeddings.** peft wraps modules, so an adapter on `embed_tokens` changes only the lookup and one on `lm_head` only the head, tied or not; peft's own tied-weights handling
(`ensure_weight_tying`) ties adapters only for `modules_to_save`, never LoRA targets. dotLLM does the same: nothing crosses over (real-peft case `embed_only_tied`: the head delta is exactly 0;
`TiedModel_EmbeddingAdapter_DoesNotReachTheHead` shows the cross-applied answer is measurably different). The self-conditioning soft-embed sweep and the Gemma PLE identity table read the base
table (they are not the `embed_tokens` module's forward). llama.cpp's converter refuses an `lm_head` adapter on a tied model (`convert_lora_to_gguf.py`: "lm_head is present in adapter, but is
ignored in base model"); dotLLM applies it (peft's runtime forward does).

**`modules_to_save` and trainable tokens are not LoRA.** `modules_to_save` / `trainable_token_indices` in `adapter_config.json`, and plain full tensors (`...lm_head.weight`,
`...embed_tokens.weight`, `...embed_tokens.base_layer.weight` - what peft saves next to an embedding LoRA when the vocabulary was resized -, `...modules_to_save.default.weight`) are refused by name
with a message saying so. Supporting them would take an adapter-owned replacement of the embedding / LM-head table (a vocab x hidden tensor per adapter, selected per request and resident next to
the shared base table on every device, with its own prefix-cache identity); it is not implemented. Before this change the embedding tensors were skipped silently (an adapter that changed the
embedding ran with the change dropped).

**Hosts.** The shared pieces are `LoraModelSites` (Core: lookup, one admission `Require` with per-site shape / DoRA / host-capability checks), `ModelSiteLora` (CPU embedding row gather and head delta, the CPU reference every device is compared with) and the
layer windows of a split model (`LayerWindowLoraAdapter` passes the model sites to the first / last window). Per-host status follows (#2332, #2333, #2334, #2344).

### Model sites: CPU hosts (#2334, #2344)
<!-- section owned by the CPU agent -->

Every CPU host that has a token embedding and an LM head applies the two model-level sites (`LoraAdapter.ModelLayerIndex`, names `embed_tokens` / `lm_head`). The seam is `ModelSiteLora` (`src/DotLLM.Models/Architectures`).

**Semantics (peft-exact).**
- Embedding: token `t` gets `scale * A * B[:, t]` (a column gather of the down factor, never a GEMM), added to the base row BEFORE any embedding scale or norm. A Q8_0 down factor is read per token (f16 block scale x int8), never expanded; it needs `vocab % 32 == 0` and is refused by name otherwise.
- Head: an ordinary linear delta on the final-normed rows, added to the RAW logits BEFORE a soft-cap or Granite divisor. Last-row-only hosts apply it to the kept row only.
- Tied checkpoints: nothing crosses over (peft wraps modules). An embedding adapter leaves the tied head on the base table and vice versa.
- Per-site rank and scale come from `LoraAdapterMath.SiteRank/SiteScale`; a site at scale 0 is skipped (bit-identical, NaN factors cannot leak).
- peft 0.18.1 `save_embedding_layers="auto"` writes `...embed_tokens.base_layer.weight` / `...lm_head.base_layer.weight` base-table copies next to the factors. The loader drops a copy only when its shape equals the site table shape; a resized or mismatched copy, `modules_to_save` and trainable-token tensors are refused by name as a full replacement.

| Host | Embedding delta joins | Head input | Notes |
|---|---|---|---|
| Dense `TransformerModel` | before the Gemma embedding scale | final-normed rows | DoRA supported at both sites; EmbeddingGemma-class towers refuse the head site |
| Qwen3.5/3.6 hybrid dense (Bonsai, Hadamard-folded) | after `RotateInverseInPlace` (primal basis) | pre-rotation hidden | not fixture-validated against a Hadamard checkpoint |
| Qwen3.5 MoE hybrid, Qwen4Exp | before the first layer | final-normed (Qwen4Exp: head-mixer output) | Qwen4Exp external image rows (token -1) take no delta |
| Mamba-3, Nemotron-H, LFM2-MoE, LFM3 | before layer 0 | final-normed | |
| Olala | before `L2Normalize` | final residual rows | |
| Inkling 2 | before `tok_embd_norm` | final-normed, before the soft-cap (30) | |
| BERT / nomic / EmbeddingGemma encoders | on the WORD row, before token-type + position rows and the embedding LayerNorm | no head | head site refused by name |

**DiffusionGemma self-conditioning.** The refusal of the embedding site on self-conditioning models is lifted. The soft-embed reads `embed_tokens.weight` directly, and peft's wrapper returns the UNADAPTED base weight (`BaseTunerLayer.weight` -> `base_layer.weight`), so the direct table read is the peft semantic. Caveat: the HF DiffusionGemma modeling source was not available locally; the claim rests on the peft wrapper and the dotLLM/llama.cpp reference. Test: an adapter that is zero on every looked-up token but large elsewhere leaves the logits bit-identical.

**DoRA at the model sites (dense `TransformerModel` only).** `ModelSiteDora.ComputeG` (public, backend-neutral; GPU hosts reuse it) returns `g = m / ||W + s*dW||`: embedding, one value per HIDDEN column with the norm over the vocab axis (peft `DoraEmbeddingLayer`, `fan_in_fan_out=True`); head, one per VOCAB row with the norm over the hidden axis. The adapted embedding row is `g (.) (W[t] + s*dW[t])`, then the embedding scale; adapted logits are `g (.) (W h + s A B h)`. The base table is streamed once through `Dequantize.ToFloat32` (never expanded), accumulated in F32 per row and F64 across rows; `g` is stored F16 per (adapter, scale) at admission. Oracle: real peft 0.18.1 (`scripts/lora/peft_embedding_lmhead_oracle.py`, `dora_*` cases). Every other CPU host refuses a DoRA magnitude on a model site by name (`LoraModelSites.Require` with `Dora=false`): it never runs as plain LoRA.

**Gaps.** MTP / draft heads are adapter-blind (their API carries no adapter): the main model is adapted, the draft head reads the base embedding and head. The shared validators take the model-site support as an OPTIONAL parameter, so a host that does not apply the sites (the GPU hosts until their own change lands) keeps refusing them.

**Tests** (namespace `DotLLM.Tests.Unit.Models.Lora`, classes containing `ModelSiteLora`): per host, a merged-weights oracle (vocab 301 unless the checkpoint fixes it), scale-0 bit identity with poisoned factors, per-site rank/scale, model-sites-only adapter, tied separation, refusals by name, and a mutant harness (`ModelSiteLora.SiteMutant`: dropped delta, wrong token row, scale ignored, transposed A, head row shift, dropped DoRA g) where each mutant must deviate by more than 20x the tolerance. Tolerance: 2e-4 x max(1, peak logit) (2e-3 with an F16 DoRA g).

### Model sites: CUDA hosts (#2332, #2344)

The `embed_tokens` and `lm_head` sites (key `(LoraAdapter.ModelLayerIndex, site)`) run on the CUDA hosts below. One shared applier, `CudaModelSiteLora`, does the work; the factors stay F16 on the device (no rank cap, admitted against free VRAM with `CudaAdmission.EnsureFits` before anything is enqueued) and the stage-1 scratch is F32.

- **Embedding**: `lora_embed_gather.cu` copies column `token` of the down factor B `[rank, vocab]` into an F32 `[rows, rank]` scratch (an out-of-range token gathers zeros), then stage 2 (`A [hidden, rank]`, per-site scale) adds into the freshly looked-up rows, BEFORE any embed scale. A tied head still reads the base table. Hosts that embed on the CPU (Nemotron-H, the Qwen3.5 dense hybrid, the pipeline's host path) add the delta to the host rows with the shared `ModelSiteLora.AddEmbeddingRows` instead.
- **Head**: the existing fused kernel (`lora_delta_f16` / `lora_delta_f16act`) adds `scale * A (B h)` on the RAW logits, right after the LM-head GEMV and before any logit divisor or soft cap. It reads the post-norm rows BEFORE a Hadamard rotation. Scale 0 (per site) skips all work, so the output is bit identical to the base.
- **Model-sites-only adapters** run (a decode graph or step graph is never used while an adapter is active).
- **DoRA at the two sites (#2333 phase 2).** `g = m / ||W0 + s dW||` comes from `ModelSiteDora.ComputeG` over the base table, once per adapter object at admission (`CudaModelSiteLora.EnsureDora`, called from `EnsureScratch` before anything is enqueued), is stored F16 (host copy for the CPU-row paths, device copy for the GPU paths), and is applied by `lora_scale_cols_{f32,f16}` (`lora_embed_gather.cu`; Olala: `olala_lora_scale_cols[_f32y]`): the embedding rows get `g (.) (row + delta)` per hidden column (norm over the vocabulary axis) BEFORE any embed scale and, on Olala, before the L2 normalisation; the head gets `g (.) (W h + delta)` per vocab row on the raw logits. At scale 0 the delta is skipped but g still applies (peft: DoRA at scale 0 is not the base path). A base table that lives only in VRAM is copied once to a transient host buffer of its STORED bytes (no expansion), freed right after the norms are read (`LastDoraBounceBytes`). Byte cost: `vocab x RowByteSize(hidden, type)` per VRAM-only table, once per adapter (the dense F16 head: `vocab x hidden x 2`, a Q4_K head: `vocab x hidden x 144/256`, an F32 embedding: `vocab x hidden x 4`; 151 936 x 4096 gives 1.16 GiB F16, 0.33 GiB Q4_K). It is bounded by the stored table, never admitted to VRAM (host memory only), freed before the first forward, and logged through `LastDoraBounceBytes`; the persistent cost is the F16 g itself (`2 x hidden` embedding, `2 x vocab` head, in host and device copies). A host-readable table (mmap'd GGUF, CPU weights) is read in place. A table type a row decode cannot read, a zero norm or a g beyond F16 range refuse by name. A magnitude on ANY other entry (layer site, Qwen4-Exp head mixer) still refuses by name (`LoraDora.RequireNoLayerSiteDora` with `ModelSiteSupport.BothWithDora`, the one helper shared with the Vulkan hosts; layer-site DoRA is #2375); the shared per-layer validators see the adapter through `CudaDoraFreeLayerView` only after that check. A Hadamard-latent Qwen3.5 table (Bonsai: embedding AND folded lm_head) stores rotated rows while the adapter and peft's norms live in the original basis (the vocabulary-axis norm of the embedding mixes columns under the rotation, and the head's `||W + s dW||` is not rotation invariant because dW is not rotated): each stored row is decoded, restored through the inverse Hadamard and folded into the per-column / per-row norms of `W + s dW` in ONE pass (`CudaModelSiteLora.ComputeGInPrimalBasis`, double accumulation); no rotated or merged table is built. `HybridQwen3HybridDenseTransformerModel` applies the embedding g on the GPU head's host rows and the LM-head g in the CPU tail (`ModelSiteLora.ApplyHead` with the host g the head model's CUDA context built; a magnitude with no supplier throws). `HybridVulkanCudaTransformerModel` applies the embedding g on the Vulkan half (`VulkanModelSiteLora`) and the head g on the CUDA half (`CudaWindowLora`, g from the device head table). No host refuses DoRA at the two model sites any more; a layer-site magnitude still refuses by name.

| host | embedding | head | notes |
|---|---|---|---|
| `CudaTransformerModel` (F16 cached, F32 Gemma / Granite / OLMo2 / SmolLM3, Gemma 4) | device gather into F16 or F32 rows, before the embed scale | F16 or F32 raw logits, before softcap | decode and step graphs are bypassed while an adapter is active (test); verified on the F16 and Gemma F32 paths; HP-uncached and MLA variants share the same hook and are not separately tested |
| `CudaQwen3HybridDenseTransformerModel` | host rows (after the Hadamard inverse) | device, F32, pre-rotation rows | MTP / DFlash draft heads carry no adapter |
| `HybridQwen3HybridDenseTransformerModel` | GPU head half | CPU tail (`ModelSiteLora.ApplyHead`) | tested with one GPU layer; DoRA: embedding g on the head half's host rows, head g on the tail, Hadamard-latent tables in the original basis |
| `CudaQwen3MoeHybridTransformerModel` (qwen35moe, Qwen4-Exp) | device gather | device, F32 (Qwen4-Exp: per tile, after the head mixer) | MTP draft head carries no adapter; Edge0 keeps refusing its MoE sites |
| `CudaNemotronHTransformerModel` | host rows | device | |
| `CudaMamba3TransformerModel` (SISO, MIMO) | device gather | device | |
| `CudaLfm2MoeTransformerModel`, `CudaLfm3TransformerModel` | device gather | device | |
| `CudaOlalaTransformerModel` | raw lookup, delta, g (DoRA), then L2 normalisation (`olala_embed_*_raw`, `olala_lora_embed_gather`, `olala_l2norm_rows`) | `olala_lora_a_apply_f32y`, then g | gated on the F32-activation control arm; the shipped BF16 arm amplifies rounding through the random 5-layer fixture (0.44 logits from the merged oracle) and is only checked for being closer than the base |
| `HybridTransformerModel` | GPU F16 rows | CPU tail | two of four layers on the GPU |
| `CudaPipelineTransformerModel` | stage 0 | last stage | `CudaWindowLora.ApplyEmbedding` / `ApplyHead`, split after layer 2 |
| `HybridVulkanCudaTransformerModel` | the Vulkan half (refused by name until the Vulkan host applies it) | CUDA half, tested | |

**Tests** (namespace `DotLLM.Tests.Unit.Cuda`, classes containing `ModelSiteLora`): `CudaModelSiteLoraKernelTests` (gather and head kernels against the CPU reference, mutants), `CudaDenseModelSiteLoraTests` (dense host end to end), and `CudaModelSiteLoraHostSuite` subclasses per GGUF host. Oracle: the same host over tables with the delta merged in (double). Tolerance: 5% of the adapter's effect on the dense host (measured 2e-3 absolute, the F16 stream), 6e-3 x peak logit on the F32-weight hosts (F16 factors against a kit that is not F16-exact), 3e-2 on Olala (BF16 stream). DoRA tests (`Dora_*` in the same classes): merged-DoRA oracle `g (.) (W + dW)` in double (`ModelSiteLoraKit.DoraMerge*`, independent of `ModelSiteDora` and every kernel), scale 0, three g mutants (dropped, shifted by one feature, reversed) each deviating by more than 20x the tolerance, g built once per adapter, and the layer-site magnitude refusal. Every `CudaModelSiteLora.Mutant` (dropped site, wrong token, row-major B, scale ignored, applied twice, wrong head or embedding A rank, embedding after the Gemma scale) must deviate by more than 20x the tolerance on the suites (4x the unmutated error on the dense host).

### Model sites: Vulkan hosts (#2333, #2344)
`embed_tokens` and `lm_head` are applied on the Vulkan hosts below (never merged, never dropped; DoRA on either applies, see below; a magnitude on a LAYER site applies on the hosts listed under the layer-site slices below; Inkling 2 included, #2516). The uploader stages them as model entries
(`LoraAdapter.ModelLayerIndex = -2`) with `alpha / rank` (or the site's own `SiteScale`) folded into `B`, in the adapter's factor format (F16 / BF16 / F32). Shared helper `VulkanModelSiteLora`
(F32 residual and F32 logits): the embedding is a column gather of the down factor (`lora_embed_gather.comp`, `tmp[t, r] = B[r, tok[t]]`, an exact copy into an F32 tmp) followed by the fused
delta kernel; the head is one fused delta GEMV on the final-normed rows. **No rank cap**; the tmp is sized by `max(adapter rank, MaxLayerSiteRank)` (including model sites). A site at scale 0 is
skipped, bit-identical to the base; an adapter with only model sites runs.

| Host | Embedding | Head | Where the delta joins |
|---|---|---|---|
| `VulkanTransformerModel` (dense, Gemma, MLA, last-row head, all-row diffusion head) | applies | applies | embedding: after the gather barrier, before the embedding scale; head: after the base head matmul, before soft-cap / divisor. Last-row head reads the last normed row. |
| `VulkanTransformerModel` embedding extraction (`ForwardHidden`, `ForwardHiddenForPooling`, `ForwardHiddenBatch` with an adapter; Qwen3-Embedding) | applies, with every layer site | `lm_head` refused by name (no head runs) | with an adapter each document runs on its own (the packed multi-document path has no adapter hook); every pooling row selection tested |
| `VulkanQwen3HybridDenseTransformerModel` | applies | applies | before the image inject; the head reads the pre-rotation normed rows |
| `VulkanQwen3MoeHybridTransformerModel` | applies | applies | after `RecordEmbeddingGather`; after the logits matmul |
| `VulkanQwen4ExpTransformerModel` | applies | applies | after `RecordEmbedding` + barrier; head in the single-row and chunked paths. MTP draft heads and absorb stay base (as on CPU). |
| `VulkanNemotronHTransformerModel` | applies | applies | batched `ForwardBatch` with per-request adapters goes through the adapted path |
| `VulkanMamba3TransformerModel` (#2344) | applies | applies | the refusal is lifted; SISO and MIMO tested (fixture vocab 16) |
| `VulkanLfm2MoeTransformerModel`, `VulkanLfm3TransformerModel` | applies | applies | tied models keep the embedding and head deltas separate: the head reads the base table |
| `VulkanPipelineTransformerModel` | applies on stage 0 | applies on the last stage | each model site runs on exactly one stage (`LayerWindowLoraAdapter.IsCompatibleAt` now passes `ModelLayerIndex` entries through) |
| `VulkanBertEncoderModel`, `VulkanGemmaEmbeddingModel` | applies (host side) | `lm_head` refused by name | these hosts sum embedding rows on the host before upload, so the delta is computed on the host (`HostEmbeddingLora`, F32) before the type / position add and the F16 rounding (BERT), or before the embedding scale and the BF16 rounding (Gemma). The uploader still stages the unused device copy of the layer -2 entries (small waste). |
| `VulkanOlalaTransformerModel` | applies | applies | the delta joins BEFORE Olala's L2 normalisation of the embedding row (`normalize_embeddings_ngpt` is part of the lookup, so the result equals a merged table `unit(E + delta)`; adding to the normalised row would differ by the row norm). It is fused into the gather: `olala_embed_lora_*` computes `E[id] + A B[:, id]` per element, no scratch. The head runs `olala_lora_b` (new `xOff` push word: the last-row path) + `olala_lora_a` on the F32 logits with an F32 tmp. |
| `VulkanInkling2TransformerModel` | applied | applied | embedding joins the table row inside `inkling2_embed_lora` BEFORE `token_embd_norm` (image rows overwrite it, like the CPU host); head `inkling2_head_lora_b/a` on the raw F32 logits BEFORE the soft-cap (30), last-row path via an x offset; F16 / BF16 / F32 activation arms; merged-weights oracle vs Q8_0-rebuilt tables (the head's 2.6e-2 is one Q8_0 rounding of the merged side), host-computed expectations (embed 3.6e-4, head 6.5e-6), 6 mutants killed (`VulkanInkling2ModelSiteLoraTests`). DSpark drafter heads stay base. DoRA on a site is refused by name |

Verification (`FullyQualifiedName~ModelSiteLora`, `DOTLLM_GPU_TESTS=1`, Radeon 8060S): per host a merged-weights oracle (the same Vulkan model rebuilt on `W + scale * delta`, tied hosts against an untied twin), scale-0 bit
identity (per site), per-site rank and scale (embedding rank 5 / scale 1.5, head rank 3 / scale 0.5, layer sites rank 7), an adapter with only model sites, and one mutant per site through internal seams
(`ModelSiteLoraMutant`: drop, token + 1, wrong stride, doubled, head drop / doubled; `ModelSiteLoraMutantOrder.EmbeddingAfterScale` on the dense host) that the oracle must fail. Measured hook-vs-merged error is 1e-7..6e-7 on
the F32-residual hosts (LFM3 2e-5), against adapter effects of 0.4..3 and mutant errors of 0.04..5.3. Fixture limits: Mamba3 vocab 16, Olala vocab 96 / hidden 64, encoders vocab 48 / hidden 64; the other hosts use vocab ~300.
The Olala embedding is gated at the residual (within one BF16 ulp of the merged table's rows) because that synthetic model amplifies a one-ulp flip to the size of the adapter effect on the logits; its head is gated on the logits (2e-7).

**DoRA at the two model sites** (phase 2, every host above). `g` is computed once per staged adapter on the host from the base table (`ModelSiteDora.ComputeG`, shared with the CPU hosts:
F32/F16/BF16/Q8_0/Q4_x/Q5_x/K-quants/IQ4 tables are row-decodable, anything else is refused by name) and stored F16 (range-checked). Embedding: `g[h] = m[h] / ||(W + s dW)[:, h]||` over the
vocab axis, the row becomes `g (.) (W[t] + s dW[t])` BEFORE the embedding scale (Olala: before the L2 normalisation, inside `olala_embed_lora_*`; Inkling2: before `token_embd_norm`, inside
`inkling2_embed_lora`; both through a `g` binding and a `gMode` push constant). Head: `g[v] = m[v] / ||W[v, :] + s dW[v, :]||`, `logits = g (.) (W h + s A B h)` on the raw logits before any
soft-cap (`lora_dora_scale.comp`, a per-column scale in place). peft semantics: DoRA at scale 0 still rescales by `m / ||W||` (it is not the base path). Encoders apply `g` on the host row
(`HostEmbeddingLora`). Tied models read the embedding table for the head's `g`. Mutants `DoraDropG` / `DoraShiftedG` per site must fail the merged-DoRA oracle; a magnitude on a layer
site is still refused by name even beside admitted model-site magnitudes. Oracle caveat: Inkling2's Q8_0 tables cannot carry a merged DoRA embedding (re-quantising `g (.) (E + dW)` moves each
32-block's scale), so its embedding is gated against host-computed rows and only its head against a merged GGUF.

Verification: `LoraEmbeddingLmHeadTests`: the real peft (`scripts/lora/peft_embedding_lmhead_oracle.py` -> `peft_embedding_lmhead_oracle.json`: plain and Gemma-scaled embeddings, tied and untied),
and merged-weights models on the CPU host (embedding table and head rebuilt as `W + scale * delta`, tied models rebuilt with different tables); `GgufLoraAdapterLoaderTests` for `token_embd`
(the converter's transposed `lora_a`) and `output`.

## LoRA support matrix and the no-silent-drop rule (#2108)

**Rule.** No model silently ignores an adapter. The adapter-aware `IModel.Forward` default (the 5-argument overload, which the 6- and 7-argument
overloads, the mask overload and the default `ForwardBatch` all route through) used to forward to the adapter-less overload, so a model that
overrode nothing ran the BASE model and returned plausible text from the wrong weights. It now throws `LoraNotSupportedException` (a
`NotSupportedException`) on a non-null adapter. A model that applies adapters overrides the adapter-aware `Forward` and declares
`IModel.SupportsRuntimeLora => true`; every other model refuses. `LoraAdmission.EnsureSupported` uses that flag to refuse **before any prefill**:

| Surface | Behaviour on a model that cannot apply the adapter |
|---|---|
| Engine (`TextGenerator`) | throws `LoraNotSupportedException` before the prefill (no half-advanced KV cache). |
| Server (`/v1/chat/completions`, `/v1/completions`, chunk-cache routes) | HTTP **400**, `error.type = invalid_request_error`, `error.code = lora_not_supported`, `error.param = lora_adapter`. No stack trace. |
| CLI (`run --lora`) | one-line error on stderr, exit code 1, before any adapter file is read. This includes `--gpu-layers N --lora` on the Qwen3.5 hybrid, which used to surface an unhandled exception with a stack trace. |

`LoraNeverSilentlyDroppedTests` enumerates every concrete `IModel` in the shipped assemblies by reflection, so a model added later is covered with no
edit. Each model must either claim `SupportsRuntimeLora` AND override the adapter-aware `Forward`, or refuse a non-null adapter on every overload
(5/6/7-argument, mask, `ForwardBatch`). The set of appliers is pinned: declaring support on a new model is a conscious change that must also update this table.

**What applies, by model class and backend** (`applies` = adapter factors added after the base GEMM, never merged; `refuses` = `NotSupportedException`
naming the model; **None** = the model has no implementation on that backend):

| Model class (architectures) | CPU | CUDA | Vulkan |
|---|---|---|---|
| Dense host, plain GQA architectures (Llama, Mistral, Phi, Qwen, Granite with foldable scalars, BitNet, ...) on `TransformerModel`, `CudaTransformerModel`, `VulkanTransformerModel` | applies | applies | applies |
| Dense host, MLA (DeepSeek-V2/V3, GLM-4.7-Flash) | applies q_a / q_b / q / kv_a_proj_with_mqa / kv_b / o | applies q_a / q_b / q / kv_a_proj_with_mqa / kv_b / o and the dense-FFN sites **on the MLA checkpoints the CUDA loader accepts** (softmax-routed DeepSeek-V2 / V2-Lite; #2143, `CudaMlaLoraHook`: activations and factors stay F16 and are read in place by `lora_delta_f16act`, F32 accumulate, the only scratch is the stage-1 `tmp[rows, rank]`, BF16 by default (`DOTLLM_LORA_TMP=f32` opts out), any rank; kv_b is always expanded on CUDA so no absorbed-path expansion); `k_proj` / `v_proj` (MLA has none) and a Q form the layer lacks are **refused by name**. **Gaps:** GLM-4.7-Flash and DeepSeek-V3 (sigmoid-routed) are **refused by the CUDA loader** (#742), so no adapter runs on them on CUDA; all sequences share one model-owned MLA KV cache (#2186), so a batch or a prefix resume can read another request's rows. Build-verified only, RTX 3060 run pending | applies q_a / q_b / q / kv_a_proj_with_mqa / kv_b / o at any rank (#2158, see below) |
| Dense host, MoE FFN (Mixtral, QwenMoe, GraniteMoe, gpt-oss, GLM-4.5 MoE, MiMo, Flint, ...) | applies routed experts, the router `mlp.gate`, and on a single-shared-expert layer `mlp.shared_expert.{gate,up,down}_proj` + `mlp.shared_expert_gate` (#2143; also through the stacked-bank `MoeQuantSwiGluMlp` path gpt-oss and GGUF MoE take); several shared experts take the fused `mlp.shared_experts.{gate,up,down}_proj` (width n*sI, expert k = slice k); BitNet I2_S MoE layers apply the router and routed-expert sites | applies q/k/v/o, the dense layers' gate/up/down and (#2143) routed experts, the router and the shared-expert sites through `CudaMoeLoraHook` (CPU-resident `--cpu-moe` experts run their deltas on the CPU leg; several-shared-expert layers take the fused sites; BitNet I2_S layers take the router and routed-expert sites); RTX 3060 framework run of the routing suite: 78/78 at 84f7545d, the CPU-vs-CUDA bound was reworked afterwards, rerun pending; RTX 3060 run of the multi-shared / BitNet suite at 9c0fb96e: green except the BitNet DropScale mutant, whose fixture was inert (delta amplitude hid the scale behind the norms; fixed, rerun pending) | applies routed experts, the router `mlp.gate`, and (on a layer with exactly one shared expert) `mlp.shared_expert.{gate,up,down}_proj` and the gate vector `mlp.shared_expert_gate` (#2143); a dense gate/up/down on a MoE layer, or a shared site on a layer without the matching shared expert, is **refused** by name; the grouped-MoE fast paths are bypassed only for a layer whose routed experts carry LoRA, every routed bank type with an indexed MMVQ or scalar kernel on the device keeps an arm that carries the deltas (a codebook IQ / Q3_K / Q2_0 or non-gpt-oss MXFP4 bank without the MoE MMVQ kernels is refused at admission, #2217), and an adapter carrying both spellings of a shared projection is refused; each site uses its own rank and scale (#2172), and a site whose own scale is 0 is not staged, so it keeps the base kernel (#2207; Vulkan run on gfx1151: `VulkanTransformerModelMoeRoutingLoraTests` per-site, plural per-site and scale-0 cases) |
| Dense host, Gemma / Gemma 2 / 3 | applies | applies (F32 dense forward hooks, #2160) | applies |
| Dense host, Gemma 4 and DiffusionGemma | applies | applies q/k/v/o and the dense (shared) gate/up/down with F16 factors; the routed experts, the router `mlp.gate`, region-scoped entries and the self-conditioning module are **refused** by name (#2159; to be filled, #2236) | applies the same sites with F16 factors; the same entries are **refused** by name (#2159; to be filled, #2236) |
| Dense host, OLMo 2, SmolLM3, Granite with non-foldable scalars | applies | applies (F32 dense forward hooks, #2160) | applies |
| CUDA/CPU partial-offload split of the dense host (`HybridTransformerModel`, `--gpu-layers N`) | None | applies | None |
| Qwen3.5+ dense hybrid (Bonsai 2 / 2.5) | applies | applies | applies |
| Qwen3.5 / 3.6 MoE hybrid (`Qwen3MoeHybrid`) | applies routed experts, GDN, attention, the shared expert (#2121), the router `mlp.gate` and the shared-expert gate vector `mlp.shared_expert_gate` (#2131); a target with no hook is refused whole | applies the same sites (same contract; RTX 3060: 91/91 at `1f99a40a`, routing hooks included (#2141)) | applies the same sites (experts, GDN, attention, shared expert, router, gate vector; any rank; the fused decode / MoE routes bypass to adapter-aware ones; #2121, #2131, #2143) |
| Qwen 4 experimental (`Qwen4Exp`) | applies QSA, GDN, routed experts, the shared expert, router `mlp.gate`, shared-expert gate `mlp.shared_expert_gate` and the gated-residual mixers (#2252) | applies the same sites (#2168, #2252; compact arm: F16-activation delta on the mixer scratch) | applies the same sites (#2161, #2252; any rank; tiered experts and the MoE sites of Edge0 latent-MoE layers refused by name) |
| Liquid LFM2-MoE (`Lfm2Moe`) | applies | applies all sites (#2210; build-verified, RTX 3060 run pending) | applies the conv (`in_proj`, `out_proj`), attention (q / k / v / o), dense-FFN, router (`mlp.gate`) and routed-expert sites (#2167, #2210) |
| Liquid LFM3 | applies conv, attention (incl. the per-head `attn_gate`) and dense-FFN sites (#2199; contract `Lfm3LoraSites` in Core) | applies the same 10 sites through the fused F16 delta kernel, any rank, one adapter per recurrent-state owner; **CUDA: verified on an RTX 3060 at 92f7e1788: `CudaLfm3ParityTests` 24/24, `CudaLfm3LoraTests` 40/40** (#2169) | applies the same sites (#2204) |
| Nemotron-H and Nemotron-H MoE (`NemotronHTransformerModel`, `NemotronHLora`, #2143) | applies Mamba2 in/out, attention q/k/v/o, dense FFN up/down, router, routed experts, shared expert and LatentMoE down/up (grouped and per-token MoE bodies, `ForwardBatch`, DFlash verify) | applies the same sites (a resident adapted expert layer runs the base's device expert kernels unfused, deltas before relu-squared, so the base arithmetic never changes; offloaded and `--cpu-moe` layers run their adapted experts on the host with the CPU hooks (on a copy-mode offloaded layer that switches the base to int8 host arithmetic, ~0.1 logits, #2227; `--cpu-moe` already computes there); a zero-scale adapter is the base forward) | applies the same sites (the grouped expert prefill is bypassed while an adapter is active; no rank cap (#2140); GPU runner results on #2157) |
| Mamba-3 (`Mamba3TransformerModel`, `CudaMamba3TransformerModel`, `VulkanMamba3TransformerModel`, `Mamba3Lora`, #2164) | applies `in_proj` and `out_proj` of every layer (SISO and MIMO, `ForwardBatch` admitted whole before any request runs) | applies the same sites (F16 factors, fused delta kernel, BF16 tmp by default; RTX 3060 at `08dbe4724`: kernel 23/23, model 24/24) | applies the same sites (any rank, #2140; Radeon 8060S at `ebe14ae6`: 20/20) |
| OVHcloud Olala (`CudaOlalaTransformerModel`, `OlalaLoraSites`, #1984 / #2143) | applies the same sites (`OlalaTransformerModel.Lora.cs`, #2166; every site alone and all together match the merged-weights oracle to 1.5e-5 in logit, `ForwardBatch` through the model-owned state) |  applies every linear site: M `ssm_in` / `ssm_in_dyn` / `attn_output`; V `attn_q` / `attn_wa_{k,v}` / `attn_wb_{k,v}` / `attn_shift_{k,v}` / `attn_lambda` / `attn_gate` / `attn_output`; every layer's F32 router `ffn_gate_inp` (delta joins the F32 logit before the sigmoid and top-k), `ffn_latent_{down,up}`, shared `ffn_{up,down}_shexp` (up delta joins before the ReLU^2), routed `ffn_{up,down}_exps.{j}` (per expert, any subset, down delta routing-weighted); any rank (no cap), F16 factors read in place, BF16 stage-1 tmp by default (`DOTLLM_LORA_TMP=f32` opts into F32). **CUDA: verified on an RTX 3060** (`CudaOlalaLoraTests` 57/57, `CudaOlalaParityTests` 11/11 at 40d2531db; routed-expert groups of mixed rank/scale are refused by name, #2340, unlike CPU and Vulkan; the sequence state is bound to its adapter) | applies the same sites (`VulkanOlalaTransformerModel.Lora.cs`, #2166): adapted router / shared up / routed up switch to delta-input or pre-activation variants, any rank, F16 factors, BF16 stage-1 tmp by default. **Vulkan: verified on the Radeon 8060S** (`VulkanOlalaLoraTests` + `VulkanLoraSiteContract` 110/110, 2026-12-13) |
| Inkling 2 (`Inkling2TransformerModel`, `VulkanInkling2TransformerModel`; `Inkling2Lora`, #2143) | applies every linear site on every loop pass: q/k/v/o, gate_attn, attn_sink_proj, rel_proj, k/v conv projections (global layers), router, routed experts (gate/up/down), loop controllers; image+LoRA carries the adapter. Layer-site DoRA applies on CPU, Vulkan and CUDA, GGUF and Neutrino-2 (#2516, section below). DSpark does not run under an adapter: the engine does not speculate with one, and the decoder's Inkling 2 verify (`ForwardWithRecurrentSnapshots`, no adapter parameter) refuses an adapted sequence by name rather than verify against the base model. GGUF adapters map by the adapter's own `general.architecture` when no base config is given (server) | **CUDA: implemented, unverified on hardware** (`CudaInkling2TransformerModel`, #2165): applies the same sites as CPU and Vulkan, any rank (no cap), through the F16-activation entry points of the fused delta kernel `lora_delta_f16.cu` (dense: `y += (alpha / rank) A (B x)` after the base projection; routed experts: indexed form, the deltas join inside the fused MoE kernels: router before the sigmoid / top-k, gate / up after the per-expert scale and before SITU, down after the scale and before the routing weight); stage-1 tmp BF16 by default (`DOTLLM_LORA_TMP=f32` opts out, other values are errors); the embedding and LM-head sites apply too, through the shared `CudaModelSiteLora` (the embedding delta joins the raw F16 table row before `token_embd_norm`: with the site live the gather and the norm run as two kernels instead of the fused `i2_embed`; the head delta joins the raw F32 logits before the final soft-cap; a scale-0 site keeps the base kernels, bit-identical; DoRA at those sites applies g streamed from the GGUF table through `CudaModelSiteLora.EnsureDora`, after the delta and before the token norm / soft-cap; a scale-0 DoRA site still rescales, #2516); image+LoRA and DSpark verify are refused by name on CUDA (#2176, #2177); build-verified only, the RTX 3060 suites `CudaInkling2LoraTests` / `CudaInkling2ModelSiteLoraTests` / `CudaInkling2ModelTests` / `CudaInkling2KernelTests` have not run | applies the same sites, any rank, F16/BF16/F32 activations, Q8_0 and NVFP4 expert banks; factor range, env formats and per-layer slab size refused at admission; oracle: hook vs merged weights on the same backend (`Inkling2VulkanLoraTests`) |
| Meta Muse Glimmer 1.5 (`MuseGlimmer`, GGUF `muse-glimmer`; #2418) | applies q/k/v/o, the gated-attention gate `attn_gate` and the dense gate/up/down on the generic `TransformerModel` | applies the same 8 sites on the generic F16 host (`CudaTransformerModel`, fused F16 delta; build-verified, ZLUDA run, RTX 3060 not applicable: the file does not fit) | applies the same 8 sites on the generic `VulkanTransformerModel` (PR stacked on #2417) |
| Qwen3.5 dense hybrid on a `--gpu-layers N` CUDA/CPU split (`HybridQwen3HybridDenseTransformerModel`) | None | **applies** on both halves (#2143): GPU head F16 factors on the device, CPU tail host factors, each through a `LayerWindowLoraAdapter` (CUDA-verified on the RTX 3060 at 0e359ad4, split 2: `HybridQwen3HybridDenseTransformerModelSplitParityTests.HybridForward_UnderAnAdapter_MatchesCpuOracleUnderTheSameAdapter`, split under the adapter vs the CPU under the adapter max |diff| 1.4e-4 against an adapter effect of 0.26; the no-adapter split and the base forward after the adapter 5.2e-8; splits 1 and 3 added since, awaiting a runner) | None |
| Multi-device pipeline (`CudaPipelineTransformerModel`, `VulkanPipelineTransformerModel`), `HybridVulkanCudaTransformerModel` | None | **applies** (#2143): each stage / half applies its window of the adapter (stage-local layer indices) on its own device, factors staged per device; dense layer sites only (q/k/v/o, gate/up/down); GPU-verified on the RTX 3060 (`CudaPipelineParityTests` 19 passed + 6 cross-device skips, `HybridVulkanCudaParityTests` 17/17, at 2b3afc64; per-site-class cases included); the CUDA delta scratch of this build holds rank 256, so a wider adapter is refused at admission until #2140 sizes the scratch per adapter | **applies** (Vulkan pipeline: each stage is a `VulkanTransformerModel`; pipelined `ForwardBatch` carries each request's adapter) |
| Encoders (BERT / nomic-bert / EmbeddingGemma) | applies (BERT, nomic-bert, EmbeddingGemma; nomic-bert-moe attention only, #2163) | None | applies (same; F16-activation delta kernels, any rank, #2163) |

The dense GPU hosts decide **per site**, not per model. `CudaTransformerModel` applies q/k/v/o and dense gate/up/down; `RequireAdapterAcceptable` refuses, naming them, only the
entries that have no hook (an MLA attention entry the layer lacks or whose shape misfits, a dense FFN entry on a MoE layer, a MoE site the layer does not have or with a wrong shape, any other projection name; routed experts, router and shared sites apply since #2143), so an attention-only adapter still works on a Mixtral,
QwenMoe, OLMoE or gpt-oss GGUF. The F32 dense forward (the Gemma family, OLMo 2, SmolLM3 and Granite with non-foldable scalars) applies q/k/v/o and gate/up/down too (#2160, below); the Gemma 4 forward applies them too (#2159, below); the uncached high-precision (IQ-quant) forward, which takes no KV cache, applies the adapter too (#2143: the fused F16-factor kernel over
the F32 activations, reading the same single staged F16 copy as the cached path, admitted against free VRAM; stage-1 tmp F32 per PRECISION.md E22; CUDA, build-verified,
`CudaHighPrecisionIqLoraTests` to run on the RTX 3060). `VulkanTransformerModel` applies every
layout (the Gemma 4 backbone included since #2159). The server's diffusion route (chat completions, streaming and not) applies the request's adapter on every denoise forward (#2143: it answered 400 `lora_not_supported` under #2108 because it
dropped the adapter), and the diffusion generator keeps the prompt-KV fast path under an adapter: `IModel.DiffusionPrefillPromptKv` / `DiffusionDecodeWithPromptKv` take the adapter (the
default interface implementation refuses a non-null one), the prompt K/V are captured WITH the adapter, and the store is per canvas block of one generation, so adapter K/V is never seen by a
base request or another adapter. A diffusion model whose backend cannot apply the adapter is refused at admission, before any forward (Vulkan applies the adapter on the prompt-KV prefill and every canvas-only decode as well as on the unified forward, #2159).
Verified by `DiffusionGemmaPromptKvLoraTests` (PKV vs adapter-applied unified logits <= 1e-4, PKV on == off ids, base/A/B interleaving isolation, prefill-dropped and decode-dropped substitutions) and `DiffusionChatCompletionTests`. Which adapter *sites* a class applies is described per model in the sections above; the per-model (not per-site) gap is the set of
sites a dense host has no hook for, listed here: the Gemma 4 routed experts, router, region-scoped entries and self-conditioning module on CUDA and Vulkan (#2159; work to do, #2236); CUDA MLA attention and CUDA routed experts apply since #2143, on the checkpoints the CUDA loader accepts.

**CUDA F32 dense forward (#2160).** `ForwardGemmaF32` (Gemma 1 / 2 / 3, OLMo 2, SmolLM3, Granite with non-foldable scalars) runs F32 activations, so it cannot use the F16-activation cuBLAS delta of the generic loop. Its adapter is staged as F16 factors (`CudaLoraWeightsF16`, no F32 widen scratch) and applied by the fused two-stage kernel (`LaunchLoraDeltaF16`: F16 factors widened in registers, F32 accumulate, stage-1 tmp BF16 by default, `DOTLLM_LORA_TMP=f32` opts out, same parser as the Qwen3.5 hybrid), any rank (no 256 cap), stream-ordered after each base GEMM. Sites and where the delta joins: `q/k/v_proj` outputs before the Gemma 3 per-head / OLMo 2 whole-projection QK-norm and RoPE; `o_proj` and `down_proj` outputs before the Gemma 2 / OLMo 2 post-norm and the Granite residual scale; `gate/up_proj` outputs before GeGLU / SwiGLU. This forward has no CUDA graph and no fused decode kernels, so no route needs a bypass. Admission (`RequireAdapterAcceptable`) checks every entry (seven projection names, layer in range, factor shape equal to the base projection, no region scope) before any compute and refuses the whole adapter naming the bad sites. Tests: `CudaF32DenseLoraTests` (CUDA vs CPU-with-adapter and vs CPU-with-merged-F32-weights, any rank, BF16 tmp, zero-scale identity, hook mutants, adapter switch; RTX 3060) and `CudaF32DenseLoraCpuOracleTests` (CPU adapter vs CPU merged, runs everywhere).

**Gemma 4 and DiffusionGemma on CUDA and Vulkan (#2159).** Sites: `q_proj`, `k_proj`, `v_proj`, `o_proj` and the dense (shared-expert) `gate_proj` / `up_proj` / `down_proj` (the dense-only E2B / E4B FFN included). The delta is added after the base projection and before the per-head norms / RoPE (q/k/v), after the o projection and before the shared post-attention norm, before the GeGLU (gate/up) and after the down projection, the CPU `RunGemma4Layer` / `Gemma4DenseFfn` order. On a V-less global layer V is the RAW K projection, copied BEFORE the `k_proj` delta, so that delta never reaches V (weights merged into `attn_k` would feed it to V, so the merged oracle excludes `k_proj` on those layers; the CPU result is the oracle there). A V-less layer has no `v_proj` site and a shared-KV layer no `k_proj` / `v_proj` site: an entry there is refused by name. Refused by name, never dropped: routed experts (`mlp.experts.{j}.*`: fused gate_up bank and per-expert down scale), the router `mlp.gate` (the CPU applies it), region-scoped entries (the diffusion encoder / decoder split) and the self-conditioning module (layer index -1) on Vulkan and CUDA (the CUDA Gemma 4 forward is autoregressive only, so it has no canvas to split), and every other projection name. These refusals are faults to fill, not accepted gaps: they are tracked as work to do in #2236 (the refusal messages name the entries; the CPU applies all of them). **Vulkan** (`VulkanTransformerModel.Gemma4Lora.cs`) uploads F16 factors for this backbone (`DOTLLM_VK_LORA_FACTORS` = f32 | f16 | bf16, default f16, half the F32 bytes; `alpha / rank` folded into `B`) and runs the existing two-dispatch fused delta over the `lora_delta_*_w16` shaders (F32 accumulate; the stage-1 tmp is BF16 by default behind `storageBuffer16BitAccess` and F32 with `DOTLLM_LORA_TMP=f32`, since #2142). The fused kernels take any rank (#2143), so every adapter keeps 16-bit factors and no rank is refused. The unified `[prompt | canvas]` DiffusionGemma forward applies the adapter to every row, and the diffusion prompt-KV prefill and canvas-only decode apply it too (the adapter's upload is admitted BEFORE either store is reset, so a refusal leaves both untouched). A non-power-of-two `alpha / rank` is folded into `B` before narrowing, so the device holds `N(scale * B)` rather than `scale * N(B)`; the oracles in the tests are built from the device-held factors, and applying the scale inside the kernel instead is #2224. **CUDA** (`CudaTransformerModel.Gemma4Lora.cs`) stages F16 factors (`CudaLoraWeightsF16`) and runs the fused `LaunchLoraDeltaF16` kernel through `CudaMoeLoraHook.ApplySite` on the F32 activations (any rank, BF16 stage-1 tmp by default and `DOTLLM_LORA_TMP=f32` opt-out: the Qwen3.5 hybrid's parser and default since #2142), cacheless and through the dense variant's FP16 KV cache. Host rules shared with the F32 dense forward (#2143 review): a batch's adapters are admitted in request order (factors plus stage-1 tmp, the previous hook counted until it is released) before ANY request runs; a new adapter is staged BEFORE the previous one is released, so a refused switch keeps the previous adapter staged and usable; the stage-1 tmp is sized and admitted at staging for the forward's row count, never grown inside the forward. On Vulkan the batch admission and the forward key the upload cache with the same factor format, so a resident 16-bit upload is found rather than charged again. Tests (`CudaGemma4LoraTests`, `VulkanGemma4LoraTests`, `Gemma4LoraMergeCpuTests`): the runtime adapter against the same adapter merged into the F32 weights of an identical model and against the CPU model, on non-square two-layers-of-each-kind fixtures (MoE-shaped 8 layers with sliding 0,1,2,4,5,6 and global 3,7; dense-PLE shared-KV; DiffusionGemma Hybrid), with mutants (skip all / attention / FFN, wrong layer, dropped scale) that must each fall outside the bound.

**Vulkan MLA `kv_a_proj_with_mqa` and absorbed `kv_b_proj` (#2158).** Both are runtime deltas on the dense Vulkan host's F32 factors (`alpha / rank` folded into `B`, any rank; no weight is merged, materialised or expanded). `kv_a_proj_with_mqa` is applied over the full `[kvLora + rope]` row: on the absorbed path the fused `MlaKvA` output takes the ordinary two-stage delta before the latent norm / rope prep; on the expanded path (which splits the projection into a latent and a rope matmul) `tmp = B x` is computed once and the row ranges `[0, kvLora)` and `[kvLora, kvLora + rope)` of `A` accumulate into the two outputs. On the absorbed path `kv_b` (`W`, `[H (nope + v), kvLora]`, row block `h = [UK_h | UV_h]`) is never built, so its delta `dW = (alpha / r) A B` enters through the two products that use it, both linear in `W`: `q_abs[t,h] = UK_h^T q_nope[t,h]` gains `B^T ((A_h^nope)^T q_nope[t,h])`, and the attention output `UV_h lat[t,h]` gains `A_h^v (B lat[t,h])`, where `A_h^nope` / `A_h^v` are the head's row slices of `A` and `lat` is the softmax-weighted latent (the cached `c_kv` is the normed latent, so this is exact). Each chain is two `mla_lora_head_f32` dispatches (a strided per-head GEMV that reads `A` / `B` in place through strides, transposed where needed) around a `[seqLen, H, rank]` intermediate that is BF16 by default (`seqLen * H * rank * 2` bytes, at 4096 rows: 2 MiB for 16 heads at rank 16, 64 MiB for 128 heads at rank 64, double as F32; F32 with `DOTLLM_LORA_TMP=f32` or without the device's `storageBuffer16BitAccess`; the shaders are `mla_lora_head_bo` / `mla_lora_head_bx`, F32 accumulate). The absorbed kv_b chains use neither `LoraDelta` nor `LoraDeltaSum`, so their wide output no longer sizes those F32 scratches. The sites are checked at admission (factor shapes against the base projection, on the expanded and the absorbed path); `LoraNeverSilentlyDroppedTests` pins that. Tests: `MlaKvLoraCpuMergedTests` (CPU runtime adapter equals the adapter merged into F32 weights, both fixtures) and `VulkanMlaKvLoraTests` (Vulkan vs the CPU model under the same adapter and vs the merged-weights model, prefill and KV-cache decode, ranks 5 and 40, non-square two-layer fixtures with distinct factors per layer, plus mutants skip-kv_a / skip-kv_a-rope-half / skip-kv_b-Q / skip-kv_b-V / wrong-layer / doubled-delta that must each fail; `MlaKvLoraMutantMarginTests` shows on the CPU, with equivalent adapters, that each moves the output at least 7e-2 on the same fixture, so none can slip through the bound).

**Qwen3.5 / 3.6 MoE hybrid (CPU, CUDA and Vulkan).** All three apply the same contract (`Qwen3MoeHybridLora`), scale `alpha / rank`, delta added after the base projection (and after its output scale, so an NVFP4 per-expert scale never multiplies the delta, #2124):

| Target | Adapter site name | Where the delta joins |
|---|---|---|
| routed experts | `mlp.experts.{j}.{gate,up,down}_proj` | gate / up GEMM output before SwiGLU; down GEMM output before the router weight |
| Gated-DeltaNet layers (only) | `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` | each projection's output, before the conv / decay / sigmoid / scan; `out_proj` takes the gated scan output as input |
| full-attention layers (only) | `q_proj` (the FUSED `[q | gate]`, `2 * heads * headDim` wide), `k_proj`, `v_proj`, `o_proj` | q / k / v before QK-norm and RoPE; `o_proj` takes the sigmoid-gated attention output |
| shared expert | `mlp.shared_expert.{gate,up,down}_proj` | gate / up before SwiGLU; down before the sigmoid shared-expert gate scales the row |
| router (#2131) | `mlp.gate` (hidden -> numExperts) | the raw router logits, BEFORE the router bias, softmax and top-k (llama.cpp `build_moe_ffn` adapts `gate_inp` with `build_lora_mm`), so an adapter **can change which experts are selected** |
| shared-expert gate vector (#2131) | `mlp.shared_expert_gate` (hidden -> 1) | the gate logit, BEFORE the sigmoid (llama.cpp `qwen35moe.cpp`); only on a layer whose model has the vector |

The NVFP4 per-expert output scale applies to the base GEMM only, never to the delta; the CPU routed-expert down path also multiplies base and delta together by the exact power-of-two F16-range input rescale (`RescaleDownInputForF16Sums`), pinned by `MoeDownInputRescaleTests` (#2130).

**Vulkan** (`VulkanQwen3MoeHybridTransformerModel.Lora.cs`, #2121) applies the same sites with the dense hybrid's machinery: F16 factors by default (`DOTLLM_VK_LORA_FACTORS` = f32 | f16 | bf16, `alpha / rank` folded into `B`), the fused two-dispatch delta kernel for token-level sites (F32 stage-1 tmp by default, `DOTLLM_LORA_TMP=bf16` opts in behind the device's `storageBuffer16BitAccess`, otherwise F32), and a new indexed per-expert kernel (`moe_indexed_lora_delta_w16.comp`: every adapted expert of a (layer, projection) packed into ONE factor buffer plus an expert-to-slot table, the shader picks the expert per row, so a (layer, projection) costs one descriptor set and one dispatch however many experts the adapter targets (256-expert models: the first per-expert version needed 768 sets per layer and overflowed the 1024-set cache on layer 2); shared-memory rank-sized reduction, F16 / BF16 / F32 factors, F32 accumulate). The delta kernels' descriptor caches start empty whenever the adapter changes, and an adapter with more sites than one cache holds is refused at admission. The dense `VulkanTransformerModel` uses the same packed expert kernel (Known gaps 5, #2131), and the dense hybrid resets its caches on an adapter switch too (covered by `VulkanQwen3HybridDenseLoraAdapterSwitchTests`). The router and gate-vector sites are token-level sites (the fused two-dispatch delta kernel on the logit buffers; they count against the descriptor budget like the other token-level sites): while the adapter targets a layer's gate vector the fused gate-logit + sigmoid + add is replaced by logit GEMV + delta + sigmoid-gated add, and CPU-placed MoE layers take both deltas through `MoeSwiGluMlp.Route` / `ExecuteRoutedFromAssignments`. A router adapter changes the routing, so the tests compare against the adapter MERGED into the router weight and first assert both models selected the same experts (`RoutingTap`, `MoeRoutingProbe`) and that the adapter flips selections against the base model. Any rank (#2143). Tiered layers and Edge0 latent expert layers apply the packed expert delta (#2162, below); the router, shared expert and shared-expert gate of an Edge0 layer, and the Edge0 MTP head, still refuse an adapter by name. A zero-scale adapter (every site's effective scale `LoraAdapterMath.SiteScale` is 0, e.g. `--lora path=0`; never a DoRA adapter, never one that cannot list its sites) runs the base forward on every host (`LoraScale.IsZero`), after the host's validation and with every state passed through (a batch request's GDN state, an MTP state's hidden-row capture): no upload, no dispatch, no bypassed route, bit-identical (#2131 review). While an adapter is active every route without a delta hook is bypassed to one with it, never skipped: the single-token fused decode command buffer (`ForwardDecodeFused`, counted by `LoraFusedDecodeBypasses`), the fused single-token MoE layer, the grouped coopmat prefill experts and the overlapped shared-expert chain take the per-layer submission with the indexed expert kernels and the serial shared expert; CPU-placed MoE layers run the adapter through `MoeSwiGluMlp` (they used to drop it). `ForwardBatch` applies each request's adapter. The Vulkan LoRA tests (`VulkanQwen3MoeHybridNonExpertLoraTests`) compare against the adapter merged into an identical Vulkan model and against the CPU model, with mutants (skip non-expert, wrong layer, expert drop, shared drop, fused-path drop) that must each fail.

A target with no hook is refused whole, before any compute, naming every such site: an unknown projection name, a bare dense `gate_proj` / `up_proj` / `down_proj` (this architecture has no dense FFN), the embeddings and LM head. A site on the wrong layer kind (`q_proj` on a GDN layer, a GDN name on an attention layer), a layer or expert outside the model, and a factor shape that differs from the base projection are refused the same way (`LoraNotSupportedException`: server 400, CLI one line). The GDN factors must be expressed in the GGUF layout the model consumes (value heads tiled), like the base weights and like the dense hybrid and qwen4exp; `PeftAdapterLoader` produces that layout from a Hugging Face adapter (see "PEFT loader: Gated-DeltaNet, shared-expert and routing tensors" below), so such adapters load from a PEFT directory. `ForwardBatch` applies each request's own adapter on CPU, CUDA and Vulkan (#2143): every adapter is validated before any request runs, and each request is forwarded with its own adapter (and, on CUDA, its own `GdnState`).
The CUDA model (`CudaMoeLoraHook`, `CudaQwen3MoeHybridTransformerModel.Lora.cs`)
stages the factors as F16 and runs the fused low-rank kernel (`LaunchLoraDeltaF16`, #2110: widened in registers, F32 accumulate, **BF16** stage-1 tmp by default (2026-12-03), `DOTLLM_LORA_TMP=f32`
opts out, any other value is an error, same parser as the Qwen3.5 hybrid) per site after the base projection (the BF16-narrowed GDN gate route included), so there is no F32 widen scratch (the #2097 interim sign-off does not apply here); the MoE layer takes the per-expert loop while
an adapter is active (no device-routed decode, no bucketed prefill, no grouped GEMV; the packed expert weights are never expanded). This model has no decode CUDA graph, so there is no capture to key on
the adapter. Verified on the CPU by merging the adapter into the F32 weights of an identical model (`Qwen3MoeHybridNonExpertLoraTests`: every site alone on each of the two layers of its kind, all sites together with and without a KV-cache decode step, zero-scale identity, refusals, non-square fixture, wrong-layer and skipped-site mutants), and on CUDA against the CPU model (`CudaQwen3MoeHybridNonExpertLoraTests`, `CudaQwen3MoeHybridLoraTests`; hook mutants skip-non-expert / wrong-layer / dropped scale / skip-all); RTX 3060 (framework box): 71/71 twice at `dff9acd9`, with identical results across processes; the current head's rerun is pending. Not run on the dev host.

**No rank cap (#2143).** No LoRA rank is refused on any model x device. Vulkan: the token-site delta is two dispatches (`lora_delta_b_reduce_*`: one workgroup per (rank, token); `lora_delta_gemv_fused_*`: a loop over the rank), neither with a static limit, so only the C# refusals and the `MaxRank` constant went; the packed expert kernel `moe_indexed_lora_delta_w16.comp` keeps one 32-rank tile of `B x` in shared memory and walks the rank in tiles (the A-side accumulator stays in a register, F32, ascending-rank order), for F16 / BF16 / F32 factors. CUDA: `lora_delta_f16.cu` already looped (verified, tests extended to rank 300); the dense hosts (`CudaTransformerModel`, `HybridTransformerModel`) threw `LoRA rank N exceeds the device delta rank cap (256)` mid-forward because their FP16 stage-1 scratch was sized `capacity x 256`: the scratch now grows to the staged adapter's rank (`CudaForwardState.EnsureLoraRank`). `LoraComposer.Compose` no longer defaults to a 256 composite-rank cap. CPU has no cap (`LoraDelta` is a plain GEMM pair; checked at ranks up to 300).

Growth and admission (#2131 review): the CUDA dense hosts' `LoraTmp` (`capacity x columns` FP16) grows at staging, admitted against free VRAM and allocated before the old buffer is freed (a refusal leaves the previous adapter usable), and the next sequence regrow gives back the columns of a far larger adapter (`CudaForwardState.ChooseLoraRankCapacity`: grow to exactly the rank; shrink only when the active rank, floored at 256, is below a quarter of the held columns). Factor uploads are admitted whole before any allocation on both GPU backends (`CudaLoraWeights` / `CudaLoraWeightsF16` staging, `VulkanLoraAdapter.UploadAs` via `VulkanLoraAdmission`), the Vulkan upload streams row by row through one bounded staging buffer, and a packed expert group whose buffer would pass the device's `maxStorageBufferRange` is split into several buffers (one dispatch each; one expert above the limit is a typed `LoraNotSupportedException`). A batch admits every adapter's upload / staging bytes before ANY of its requests runs (CUDA dense host, Vulkan dense host, dense hybrid, qwen35moe), so a refusal never leaves earlier requests' KV or recurrent state advanced. The Vulkan upload cache evicts the least recently used uploads (never the batch's) when a new upload would not fit, before refusing; the other-process GPU memory reading behind every Vulkan admission is reused for 5 s (it is a PDH query of tens to hundreds of ms). The CUDA dense hosts record an adapter's rank only after its scratch growth succeeded and reset it when a forward runs without an adapter, so neither a refused adapter nor a past large one sizes a base-only regrow.

Tests, and what each asserts:
- `VulkanLoraAnyRankKernelTests`: both kernel families, every factor format and the BF16 tmp, ranks 1 / 32 / 33 / 64 / 97 / 128, against a double scalar reference over the same narrowed factors (tight), with a reference whose rank loop stops at 32 required to differ.
- `VulkanLoraAnyRankHostTests` (dense host token sites + packed experts, dense hybrid, qwen35moe): cross-backend against the CPU model or the merged oracle with noise-aware tolerances that CANNOT see one dropped rank on their own, plus the sharp same-backend arms on the Vulkan host: the adapter zero-padded to twice its rank (alpha / rank kept) must equal it to 1e-5, and the rank-32 truncation (alpha / rank kept) must differ by 50x more. The dense hybrid also bounds the CPU-vs-Vulkan base difference and prints it. `DenseHost_PackedExpertsSplitAcrossBuffers_IsBitIdentical` forces the packed-buffer split.
- `CudaLoraAnyRankTests`: dense host at ranks 1-300 on the last row (the CPU host returns every prompt row, CUDA the last), cold-start rank 300 as the model's first forward, rank 300 then rank 8 on one model; qwen35moe at 1-128 with an adapter whose expert selections survive +-3% of its scale (`Qwen3MoeHybridLoraAnyRankRoutingMarginTests`; the previous seed was a near-tie at rank 128 and failed the first RTX 3060 run by an expert flip), each with the same-backend padded / truncated arms. `CudaLoraDeltaF16KernelTests` covers the kernel to rank 300.
- CPU: `Qwen3MoeHybridLoraAnyRankCpuTests` (merged oracle to rank 300), `LoraAnyRankHarnessCpuTests` / `VulkanAnyRankFixtureHarnessCpuTests` (the GPU tests' own padded / truncated arms on the CPU reference), `CudaLoraRankScratchSizingTests`, `LoraPackedExpertSplitPlanTests`.

The ternary residual adapters (`TernaryResidualHook`) still cap the summed rank at 256 per layer: their per-rank intermediates live in fixed 256-entry workgroup arrays (the Vulkan and CUDA kernels run one thread per rank column) and a CPU stack strip, so lifting it is a kernel change, tracked as #2213 (epic #2143).

**Known gaps.**

1. The GDN, shared-expert, router and shared-gate tensors of a Hugging Face PEFT adapter load through `PeftAdapterLoader` (#2143, below).
2. Gemma 4 / DiffusionGemma routed experts, the router `mlp.gate`, the diffusion region split and the self-conditioning module have no hook on CUDA or Vulkan (the CPU applies them): refused per site by name today (#2159); these are faults to fill, listed as work to do in #2236.
3. Admission is per site on all three dense hosts: the CPU model refuses any projection name without an apply site (a shared-expert target, for one, which `MoeSwiGluMlp` used to skip silently),
   the Vulkan model also checks layer layout, expert index and expert shape, and the MLA `kv_a_proj_with_mqa` / `kv_b_proj` factor shapes at admission, so a server request gets 400 and the CLI one line instead of a mid-forward failure.
4. **Router / shared-gate / shared-expert LoRA on the dense MoE hosts (#2143)**: llama.cpp placement: the router delta (`mlp.gate`, hidden -> experts) joins the raw logits BEFORE the router bias, softmax and top-k, so an adapter CAN change the selected experts; the shared-gate delta (`mlp.shared_expert_gate`, hidden -> 1) joins the gate logit BEFORE the sigmoid; shared-expert projections join after the projection (down before the sigmoid gate). CPU `TransformerModel` applies all of them on every MoE route (`Execute`, `ExecuteWithSharedExpert`, the grouped route, Gemma 4's own router, and `MoeQuantSwiGluMlp`, which had NO LoRA at all before: gpt-oss and GGUF MoE adapters were silently dropped there). CUDA `CudaTransformerModel` applies routed experts, router and shared sites (build-verified only; `--cpu-moe` experts on the CPU leg; the gate-vector delta uses GEMV + `ApplySite` + in-place sigmoid because there is no `nvcc` here for a fused kernel). Oracles: the adapter merged into the F32 tensors of an identical model with identical expert selections asserted first (`TransformerModelMoeRoutingLoraTests`, `MoeQuantSwiGluMlpLoraTests`, `CudaTransformerModelMoeLoraTests`). The PEFT loader maps neither `mlp.gate` nor `mlp.shared_expert_gate`, so routing adapters are built programmatically today. **Several shared experts (DeepSeek style)**: the HF names `mlp.shared_experts.{gate,up,down}_proj` are ONE fused site per projection of width n*sI (gate/up output rows, down input columns); expert k owns slice [k*sI,(k+1)*sI) and the delta is applied in sI-wide slices (down: expert k's own input-column block of the fused down factor on its own down output, before the sigmoid gate if any; the CUDA hook splits B once per site into n contiguous F16 blocks, the CPU a transient rank x sI block; no activation concatenation). On a layer the loader already fused into one expert (HF DeepSeek checkpoints load that way: n = 1, sI = the total) the plural name is that expert's own site. The single-expert names `mlp.shared_expert.*` and the gate vector stay single-expert only (refused by name otherwise); the factor width must equal the LOADED projection (n x sI) at admission, and an adapter carrying both spellings of the same projection of one layer is refused. A several-shared-expert model with a sigmoid shared gate cannot be built today: the safetensors loader reads `shared_expert_gate` only for the single-expert layout. **BitNet I2_S MoE layers** (`ExecuteBitNetMoe`, `CudaMoeFfn.ForwardBitNetI2S`) apply the router delta before the router bias and top-k and the routed-expert deltas on the (absmean-scaled) ternary GEMM outputs: gate/up before relu²·GLU and the per-expert Sub-LN, down before the router weight (llama.cpp `build_lora_mm_id`); a BitNet layer has no shared expert. Oracles: per-expert merged weights (`TransformerModelMoeMultiSharedLoraTests`), and for the ternary experts, which cannot be merged (the loader re-quantises them), an independent double-precision reference over the dense I2_S GEMV with the router merged (`BitNetMoeLoraTests`); CUDA mirrors in `CudaTransformerModelMoeMultiSharedBitNetLoraTests` (build-verified only). Vulkan `VulkanTransformerModel` (dense host) applies the same sites (#2143): the router (any MoE layer), the shared-expert gate vector and the single shared expert, plus DeepSeek's plural `mlp.shared_experts.{gate,up,down}_proj` (HF builds one fused MLP, so a shipped checkpoint is one shared expert of width n * moe_intermediate; the indexed-plural layout with several experts takes the n-wide fused site split per expert at upload, expert k owning slice k). The grouped / MMVQ / q4_1v2 expert arms are bypassed ONLY for a layer whose routed experts carry LoRA (router-only, shared-only and attention-only adapters keep them, and the fused single-token layer keeps the router delta); every routed bank type keeps an indexed arm that carries the expert deltas (per-arm counters in the tests): the MMVQ arm applies them itself (IQ family / Q4_0 / Q4_1 / Q3_K / Q2_0 / K-quant / Q8_0 / MXFP4; at any row count for the MMVQ-family banks and for any bank without a scalar kernel), and the scalar indexed arm, each kernel reading the bank IN PLACE with F32 accumulation and no widened copy (F32; F16 via `moe_indexed_matmul_f16`; Q4_0 / Q4_1 via `moe_indexed_matmul_q4_0_f32` / `_q4_1_f32`; Q8_0; Q4_K / Q5_K / Q6_K; MXFP4 with the gpt-oss kernel set; NVFP4), applies them above the MMVQ row limit (Q8_0 / K-quant prefill) and whenever the MMVQ kernels are unavailable or switched off. The MMVQ switch selects the scalar arm only for a bank that has one (it used to strand Q4_1 at decode even without an adapter). A device without integer dot product keeps no packed IQ-family banks: the loader widens them to F32 (a pre-existing expansion, not LoRA's) and the F32 scalar arm carries the deltas. A codebook IQ / Q3_K / Q2_0 bank whose MMVQ kernel is unavailable on an integer-dot device (`DOTLLM_VK_MOE_MMVQ=0` or a failed build) has no decode path with or without an adapter; the exception names that condition (and, separately, "MMVQ kernel present but not selected"). As on the CPU, an adapter carrying both spellings (`mlp.shared_expert.*` and `mlp.shared_experts.*`) of one projection of one layer is refused. Tests: `VulkanTransformerModelMoeRoutingLoraTests` (merged-weights oracle with identical expert selections via `RoutingTap`, the CPU hook, mutants) and `VulkanTransformerModelMoeFastArmLoraTests` (quantised banks: per-arm expert-delta counts; same-backend oracles, MMVQ vs scalar arm on the same packed banks and the F16 kernel vs the F32 kernel over the same values; the CPU hook within k times the measured base CPU-vs-Vulkan distance; mutants against both).
5. **Dense Vulkan host, routed experts (#2131).** `VulkanTransformerModel` records the per-expert delta with the same packed kernel as the qwen35moe host (`moe_indexed_lora_delta_w16.comp`, fmt 2 = **F32** factors, the format the dense host's other LoRA factors already use): every adapted expert of a (layer, projection) lives in ONE factor buffer pair plus an expert-to-slot table and costs one descriptor set and one dispatch, so a 256-expert model needs 3 sets per adapted layer instead of 768 (the per-expert version threw `DescriptorSetCache overflow` mid-forward on the second layer; `VulkanTransformerModelMoeManyExpertLoraTests` runs 256 experts x 2 layers against a merged-weights oracle, with shuffled / sparse slot orders and gate / up distinguishable). Rank is unbounded (#2143, see below); the packed buffers hold the adapted experts only (the same F32 bytes the per-expert buffers held, plus a 4-byte slot per expert; the shader also reads F16 / BF16 factors, which would halve them, but the dense host has no 16-bit factor upload). There is no site budget: a full descriptor cache chains another device-owned pool instead of throwing mid-forward (#2143), and a switch of adapter resets the LoRA delta kernels' caches. The old F32 per-expert kernel (`MoeIndexedLoraDeltaF32Kernel`, `moe_indexed_lora_delta_f32`) is removed.

## Adapters across devices (#2143)

A model whose layers run on more than one device never sees a global layer index on each device: the GPU/CPU split's CPU tail and every pipeline stage index their layers
from 0. `LayerWindowLoraAdapter(adapter, first, count)` is a view of layers `[first, first + count)` re-indexed from 0 (factors shared, not copied, not owned), and each
half receives the window it owns: the same adapter is applied on whichever device runs each layer, the factors are staged on that device only (F16 on CUDA, the Vulkan
adapter cache on Vulkan, host memory on the CPU tail).

- **Windows and admission are cached per adapter** (`LoraLayerWindows`, a `ConditionalWeakTable`): the windows of an adapter are created once, so admitting another adapter on
  a request thread can neither hand a running forward another adapter's window nor make it re-stage its factors (nor, on the Qwen3.5 head, recapture its CUDA graph). Admission
  is read-only and its pass is cached, so a decode step pays one table lookup.
- **Refused before any device runs.** Admission checks every device's window (sites, shapes at each stage's GLOBAL layer for per-layer head widths, region, rank, DoRA, an
  entry outside the model, the diffusion self-conditioning entry, which no split host has a site for). Then, still before the first device runs, every device's factors are
  staged or uploaded (CUDA: admitted against free VRAM; a dtype or value the device cannot hold becomes `LoraNotSupportedException`) and the delta scratch sized; the pipelined
  batches do this for every request's window before any request runs. A refusal at any of these steps leaves every device's KV untouched.
- The CUDA dense-FP16 layer loops (pipeline stage, Vulkan+CUDA hybrid) share `CudaWindowLora`: staged copies are kept per window until the adapter is released (matched by
  `LoraAdapterIdentity.Root`, through window and scaled views) or VRAM runs short, when copies the current forward does not use are evicted; the per-request selection in
  a pipelined batch is a pointer flip, so the CUDA request in flight never loses its factors.
- The Qwen3.5 GPU/CPU split's CUDA head stages one adapter at a time (F16, `CudaLoraWeightsF16`), admitted against free VRAM like `CudaWindowLora` (a shortfall is a
  `DeviceMemoryAdmissionException`, a factor it cannot hold a `LoraNotSupportedException`); requests that interleave adapters re-stage on every switch (#2223).
- **Releasing an adapter frees its device copies on every split host.** `LoraAdapterRegistry` calls `LoraAdapterLifetime.NotifyReleased` before it disposes an adapter;
  a split host's `LoraLayerWindows` watches the ROOT of each adapter it admitted (the registry releases the root, never a view), and the host drains the notification at its
  next admission into its release, which queues the free for each device's forward thread (CUDA staged windows, Vulkan uploads by root, the Qwen3.5 head's staged copy).

## PEFT loader: Gated-DeltaNet, shared-expert and routing tensors (#2143)

`PeftAdapterLoader` accepts, besides the standard `self_attn` / `mlp` names, the Qwen3.5 / 3.6 hybrid sites (prefix `base_model.model.model.[language_model.]layers.N`, verified on a real Qwen3.5-0.8B adapter, `...language_model.layers.1.linear_attn.out_proj.lora_A.weight`):
`linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}` (stored under the bare site name), `mlp.shared_expert.{gate,up,down}_proj`, the router `mlp.gate` and `mlp.shared_expert_gate`. The shared expert, router and shared gate load verbatim (llama.cpp's converter leaves them alone), as do `q_proj` (the fused `[q | gate]`), `k_proj`, `v_proj`, `o_proj` and the attention-side q/k parts of `in_proj_qkv`.

**GDN layout.** HF stores the value heads grouped by key head (`v = k * r + j`, `r = NVHead / NKHead`); llama.cpp's converter (`conversion/qwen.py`, `_LinearAttentionVReorderBase`) rewrites them tiled (`v = j * NKHead + k`), and every dotLLM backend consumes that (`GatedDeltaNetScan`: `kh = vh % NKHead`). The base weight is converted by reshaping `[nk, r, hd]` and swapping the first two axes. The converter's LoRA branch applies the same permutation as a gather index `idx = arange(n).reshape(nk, r, hd).permute(1, 0, 2).reshape(n)`: `lora_B[idx]` (rows, the output side) where the output is value-headed, `lora_A[:, idx]` (columns, the input side) where the input is. dotLLM's loader does the same on its stored factors (PEFT `lora_B` is dotLLM `A`, PEFT `lora_A` is dotLLM `B`):

| Site | Factor and axis | Range | head dim |
|---|---|---|---|
| `in_proj_qkv` | `lora_B` rows | only the V part, `[2*NKHead*dk, 2*NKHead*dk + NVHead*dv)` (the `[q | k | v]` split; q and k are not reordered) | `dv` |
| `in_proj_z` | `lora_B` rows | all | `dv` |
| `in_proj_a`, `in_proj_b` | `lora_B` rows | all | 1 |
| `out_proj` | `lora_A` COLUMNS (input side) | all | `dv` |

The `out_proj` delta always receives the tiled scan output (the Hadamard rotation of a folded Bonsai 2.5 permutes only the base GEMM's input, on CPU, CUDA and Vulkan), so the column permutation does not depend on a fold. The head counts are not in the adapter, so the loader needs the base `ModelConfig` (`GdnConfig`; the permutation row stride is each site's own rank): without one a GDN tensor is refused (`InvalidDataException`), never loaded unpermuted, and so is a GDN site on a non-GDN layer or with a shape different from the base projection. The server passes the loaded model's config to the adapter registry, which also turns on the `IsCompatible` shape gate at `/v1/lora/load` for PEFT directories (the CLI already did). `IsCompatible` knows the shared-expert, router and shared-gate shapes.

**Safetensors / Mach1 qwen35moe base (#2196).** `Qwen3MoeHybridTransformerModel.LoadGdnLayerFromMach1` keeps the HF grouped value-head order while the recurrence is tiled, which is inconsistent for `NKHead != NVHead` on its own (found in review of this PR). `Qwen35MoeConfigExtractor` marks such a config (`ModelConfig.GdnValueHeadsHfGrouped`) and the PEFT loader refuses its GDN sites by name when `NKHead != NVHead` instead of permuting for a base that is not tiled; use the model's GGUF. Fixing the base path is #2196.

**Fused-expert (`target_parameters`) adapters.** The ParamWrapper pair of `layers.N.[mlp.]experts[.base_layer]` (Qwen3.5 MoE `mlp.experts.gate_up_proj` `[E, 2I, H]` / `down_proj` `[E, H, I]`, DiffusionGemma `layers.N.experts`) factorises into per-expert `mlp.experts.{e}.{gate,up,down}_proj` entries (stacked A expert-major, stacked B expert-minor, gate rows first then up). Which parameter a pair is no longer comes from `in > out` when it can be known: with the base `ModelConfig` it is exact (`gate_up_proj` is `hidden -> 2 * moe_intermediate`, `down_proj` is `moe_intermediate -> hidden`; a pair matching neither is refused; the intermediate size is read per layer), else from a `target_parameters` list that selects exactly one of the two for the layer (peft's own rule, `tuners_utils.py`: an entry equal to the parameter path or a dotted suffix of it, so the short `mlp.experts.gate_up_proj` form peft documents works, as do the DiffusionGemma `decoder.layers.0.experts.*` entries), and for a module whose two pairs are both present the pair that matches the other (gate_up.in == down.out, gate_up.out == 2 * down.in) identifies itself without a config; only a lone pair that declares both parameters and comes with no config falls back to the shape heuristic (wrong whenever `hidden < 2 * moe_intermediate`). Per-expert `mlp.experts.{j}.*` modules load as before.

**GGUF adapters (`GgufLoraAdapterLoader`)** map the MoE sites with llama.cpp's tensor names (`llama-arch.cpp`): `ffn_gate_inp` (router, `mlp.gate`), `ffn_gate_inp_shexp` (`mlp.shared_expert_gate`), `ffn_{gate,up,down}_shexp` (`mlp.shared_expert.*`) and the stacked routed experts `ffn_{gate,up,down}_exps`. `convert_lora_to_gguf.py` writes a stacked expert LoRA as `torch.stack` of the per-expert PEFT factors (dim 0), torch `lora_a [E, r, in]` / `lora_b [E, out, r]`, i.e. ggml `[in, r, E]` / `[r, out, E]`; expert `e` is the `e`-th contiguous slab and expands into `mlp.experts.{e}.{kind}`. The names are architecture independent (the site names the dense hosts and the qwen35moe hosts already use); whether a given model applies a site is the model's admission (a dense host without a router or shared-expert hook still refuses it by name). A stacked tensor that is not 3-D, or whose expert counts differ, is refused. Not mapped: fused `ffn_gate_up_exps`.

**Not supported.** The fused Qwen3-Next `in_proj_qkvz` / `in_proj_ba` are refused with a reason: dotLLM has no Qwen3-Next architecture, and llama.cpp's `Qwen3NextModel` splits the fused qkvz but does not tile (only the Qwen3.5 / 3.6 classes derived from `_LinearAttentionVReorderBase` do), so a split-and-tile of those names would be wrong for a real Qwen3-Next GGUF.

**Verification.** `PeftGdnSharedLoaderTests` (NKHead 2, NVHead 6, so `nk != r`; hidden 20 != `NVHead * dv` 24): per site, the loaded factors' dense delta equals the HF delta converted with llama.cpp's non-LoRA path (explicit scatter over `(k, j, d)`, independent of the loader's gather); conversion is linear, so `convert(W + dW) = convert(W) + convert(dW)`. Substitution controls prove each wrong conversion (no permutation, inverse direction, `nk`/`r` swapped, qkv from row 0, wrong qkv offset) differs from the right one on this fixture. `Qwen3MoeHybridPeftLoadLoraTests`: an HF-layout adapter over every non-expert site plus the router and shared gate, loaded from disk, equals the in-memory adapter and the merged-weights model on the CPU qwen35moe (that fixture has NKHead 1, so it covers the name mapping and application, not the permutation). `PeftQwen35FusedExpertsTests` (hidden 6 < 2 * intermediate 8, where the old heuristic misreads gate_up_proj as down_proj) and `GgufLoraAdapterLoaderTests` (router, shared, stacked-expert slab order) cover the fused-expert and GGUF mappings. **Real-framework oracle** (`PeftGdnRealOracleTests`, env-gated by `DOTLLM_PEFT_GDN_ORACLE`, generator `Models/Lora/Reference/gen_peft_gdn_oracle.py`, fixtures cached under `~/.dotllm/test-cache/peft-gdn-oracle/{moe,dense}`, never in the repo): tiny random Qwen3.5 models built with transformers 5.25.1 (hidden 64, three GDN layers + one attention layer, NKHead 2, NVHead 6): a MoE one (four experts + a shared expert) and a dense one; a REAL peft 0.22.0 LoRA (rank 3, random factors) on `linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}`, `q/k/v/o_proj`, plus `shared_expert.{gate,up,down}_proj` and `shared_expert_gate` (MoE) or the dense `gate/up/down_proj`, and on the MoE the router (`target_parameters=["mlp.gate.weight", "mlp.experts.gate_up_proj", "mlp.experts.down_proj"]`, the short names peft documents, which peft serialises as `mlp.gate` and the nested `mlp.experts[.base_layer]` ParamWrapper pairs); reference logits with and without the adapter from transformers + peft; each model converted to F32 GGUF by llama.cpp's own `convert_hf_to_gguf.py --no-mtp` (master, the real value-head reorder on the base weights); dotLLM CPU (qwen35moe / qwen35 dense hybrid) with `PeftAdapterLoader` on the same peft directory, last three positions, full vocabulary. Passes within 1e-3 of the logit scale (base and adapted); mutants of `GdnValueHeadLayout` (no permutation, inverse direction, qkv permuted from row 0, `out_proj` unpermuted, `in_proj_a/b` unpermuted, `in_proj_z` unpermuted) fail it.

A Vulkan variant (`VulkanQwen3MoeHybridRoutingLoraTests.PeftLoadedAdapter_AllSites_MatchesMergedWeightsAndInMemoryAdapter`) passed on the Radeon 8060S at 5ad2362f (the whole `VulkanQwen3MoeHybridRoutingLoraTests` class, 17/17, PEFT-loaded case included).

**DoRA.** A DoRA adapter (`use_dora`) with a Gated-DeltaNet site is refused by name (`NotSupportedException`): the per-output-row magnitude vector would need the same value-head permutation and is not implemented; plain LoRA on `linear_attn.*` loads.

## Mamba-3 (CPU, CUDA and Vulkan; #2164)

The site contract is `Mamba3Lora`: the two linear maps of every layer, scale `alpha / rank`, delta added after the base GEMM (this architecture has no per-tensor output scale).

| Target | Adapter site name | Where the delta joins |
|---|---|---|
| fused input projection (z, x, B, C, dt, lambda, theta; SISO and MIMO alike) | `in_proj` (`d_model -> d_in_proj`) | the GEMM output, before the split, the dt softplus, the B / C norms, data-dependent RoPE, the trapezoid gates and the scan |
| output projection | `out_proj` (`d_inner -> d_model`) | the block output; its input is the scan output after the D skip and the z gate |

Anything else (norms, B / C norm and bias, D, dt_bias, the MIMO per-rank weights, the embeddings, the LM head), a wrong layer index, a region-scoped entry and a factor shape that differs from the base projection are refused whole before any compute (`LoraNotSupportedException`, naming every site). PEFT names were verified against the safetensors header of `ib-ssm/mamba3-370M-10BT` (`backbone.layers.N.mixer.in_proj.weight` `[4480, 1024]`, `out_proj.weight` `[1024, 2048]`; no other linear tensor in a layer), so the loader maps `backbone.layers.N.mixer.{in_proj,out_proj}.lora_{A,B}.weight`. GGUF adapters use llama.cpp's mamba names: on a Mamba-3 base config `blk.N.ssm_in` maps to `in_proj` and `blk.N.ssm_out` to `out_proj` (`GgufLoraAdapterLoader`, round-trip tested against the directly built adapter); without a Mamba-3 base config `ssm_in` is refused. A PEFT Mamba-3 `out_proj` is never value-head permuted (that permutation belongs to the Gated-DeltaNet site of the same name).

**Recurrent state is bound to the adapter that advanced it** (`RecurrentAdapterBinding`, on `Mamba3State`, `CudaMamba3StateCache`, `VulkanMamba3State`): a state advanced under one adapter, or under the base model, refuses to be continued under any other (`InvalidOperationException`, before any compute, state untouched) until it is reset. `CudaMamba3StateCache.Clone` / `CopyTo` carry the binding with the contents; the CPU and Vulkan states have no copy path (a test names the members so one cannot be added without it). Identity is the concrete adapter instance plus its effective alpha, so a per-request `ScaledLoraAdapter` re-wrap at the same weight is the same identity. The CPU and CUDA models own no state (a forward without a state container uses a fresh ephemeral one); the Vulkan model-owned state is bound too, and a position-0 forward on it starts a new sequence (with or without a KV cache, #2531). The engine keys recurrent prefix checkpoints on adapter identity (an adapter request files and restores them in its own partition, never the base one: `TextGenerator.SelectRecurrentPartition`, #2143); Mamba-3 has no state-checkpoint support at all (base or adapter), so none is filed for it. A generation session refuses a model served with an adapter variant.

**CUDA** (`CudaMamba3TransformerModel.Lora.cs`) stages F16 factors (`CudaLoraWeightsF16`) and runs the fused low-rank kernel (`LaunchLoraDeltaF16`, BF16 stage-1 tmp by default since #2142, `DOTLLM_LORA_TMP=f32` opts out; the CUDA suite checks BF16 against the CPU `LoraEmulateBf16Tmp` prediction) through the shared `CudaMoeLoraHook.ApplySite`, after the F32 `in_proj` GEMM (before the host split / scan) and the `out_proj` GEMM. **Vulkan** (`VulkanMamba3TransformerModel.Lora.cs`) uses the dense hybrid's machinery: F16 factors by default (`DOTLLM_VK_LORA_FACTORS`), `alpha / rank` folded into `B`, the fused two-dispatch delta kernel recorded right after the `in_proj` / `out_proj` matmul in the same command buffer (so a quantised in_proj / out_proj overlay stays packed), BF16 tmp by default (#2142); any rank (#2140).

Verified on the CPU by merging the adapter into the F32 in_proj / out_proj weights of an identical model (`Mamba3LoraTests`: each site group and all sites on both layers, SISO and MIMO, prefill and prefill + decode over a persistent state, null / zero-scale bit identity, state binding, `ForwardBatch`, refusals, PEFT mapping, mutants skip-in / skip-out / wrong-layer / unscaled that must each fail); Vulkan against the merged Vulkan model and the CPU model (`VulkanMamba3LoraTests`); CUDA against the CPU model (`CudaMamba3LoraKernelTests` 23/23 and `CudaMamba3LoraTests` 24/24 on the RTX 3060 at `08dbe4724`; `VulkanMamba3LoraTests` 28/28 on the Radeon 8060S at `08dbe4724`). The GPU suites build their adapters with one recipe (`Mamba3LoraFixture.GpuInAmp` / `GpuOutAmp` / `GpuAlpha` / `GpuSeed`) that `Mamba3LoraDeltaReferenceTests.GpuSuiteAdapters_MeetEveryGpuPrecondition_WithMargin` checks on the CPU against every site set and mutant the suites run, at 3x every threshold. **Batches are admitted whole** (#2164 review). Before any request runs, every host's `ForwardBatch`: (1) validates every adapter and state type; (2) checks every state's adapter binding (`RecurrentAdapterBinding.RequireBatch`, including a state listed twice); (3) admits every upload or staging. Vulkan uses `VulkanLoraAdmission.AdmitBatch` with LRU eviction; CUDA walks the re-stagings in request order, allocating new factors before the old ones are freed. So a refused request never leaves an earlier one's state advanced. A zero-scale adapter runs the base forward on every host: nothing is staged, and the state belongs to the base model.

## Embedding encoders: BERT, nomic-bert, EmbeddingGemma (#2163)

`BertEncoderModel` (CPU), `VulkanBertEncoderModel` and `VulkanGemmaEmbeddingModel` (Vulkan) and, for EmbeddingGemma on the CPU, `TransformerModel` apply a runtime adapter (never merged, the F32 / F16 /
Q8_0 base weights are never expanded) on their **embedding** forwards. The adapter rides `IEmbeddingModel.ForwardHidden` / `ForwardHiddenBatch` / `ForwardHiddenForPooling` (an `ILoraAdapter?` overload; the default
refuses a non-null adapter with `LoraNotSupportedException`, so an embedder with no hook can never return the base model's vector). These models have no LM head, so their logits `Forward` still throws; they report
`SupportsRuntimeLora` and `RequireAdapterAcceptable`, which `LoraAdmission` (server 400 `lora_not_supported`, CLI one line) uses before any compute.

| Site | Adapter name | Where the delta joins |
|---|---|---|
| attention | `q_proj`, `k_proj`, `v_proj` | each projection's output, before the bias add, RoPE (nomic-bert, EmbeddingGemma) and QK-norm (EmbeddingGemma) |
| attention output | `o_proj` | the output projection, before the residual add and post-LayerNorm / post-norm |
| dense FFN | `up_proj`, `down_proj`, and `gate_proj` on a gated FFN (nomic-bert SwiGLU, EmbeddingGemma GeGLU) | up / gate before the activation, down before the residual add |

Names: PEFT `encoder.layer.{i}.attention.self.{query,key,value}`, `attention.output.dense`, `intermediate.dense`, `output.dense` (BERT / sentence-transformers, optional `bert.` / `0.auto_model.` prefixes) and the nomic-bert
remote-code names `encoder.layers.{i}.attn.Wqkv` (fused q|k|v, **split at load** into `q_proj` / `k_proj` / `v_proj`: each gets its own copy of the shared down-projection and its third of the up-projection rows),
`attn.out_proj`, `mlp.fc11` (up), `mlp.fc12` (gate), `mlp.fc2` (down); EmbeddingGemma uses the decoder names (`layers.{i}.self_attn.q_proj`, ...). `task_type: FEATURE_EXTRACTION` is accepted. A llama.cpp adapter GGUF maps
`attn_q/k/v/output`, `ffn_up/gate/down` as on decoders, and `attn_qkv` on a nomic-bert base is the fused projection (split) rather than the Gated-DeltaNet `in_proj_qkv`.

**Refused whole, naming each entry (`EncoderLoraAdmission`)**: a site the layer does not have (BERT has no `gate_proj`; the FFN sites of a nomic-bert-moe sparse layer: an adapter on its experts is not mapped, attention on every layer of
nomic-bert-moe and the dense layers' FFN are), a layer outside the model, a factor shape that differs from the base projection, a region-tagged entry. The EmbeddingGemma post-pooling dense heads (`dense_2`, `dense_3`), the embeddings and
the LayerNorms are not adapted. Vulkan Qwen3-Embedding (`VulkanTransformerModel.ForwardHiddenForPooling`) has no adapter overload yet and refuses a non-null adapter by the interface default.

**Vulkan** (`EncoderLoraVk`, `LoraDeltaF16ActKernel`, shaders `lora_delta_b_reduce_a16{,t}` / `lora_delta_gemv_fused_a16{,t}`): the encoders store every activation as F16 (docs/PRECISION.md rule 1), so the two-dispatch delta of the
other Vulkan hosts has an F16-activation twin: stage 1 `tmp[t, r] = dot(B[r, :], x[t, :])` (F32 accumulate, one workgroup per `(r, t)`), stage 2 `y = f16(f32(y) + sum_r A[m, r] tmp[t, r])` in place. Factors are F16 (BF16 with
`DOTLLM_VK_LORA_FACTORS=bf16`; the F32-factor control is refused) with `alpha / rank` folded into `B`; the stage-1 tmp is BF16 by default (`DOTLLM_LORA_TMP=f32` selects F32; BF16 needs the device's `storageBuffer16BitAccess`). **There is
no rank cap** (the rank is a dispatch extent and a loop bound; rank 40 is tested). Adapter factors are uploaded once per adapter instance and the delta kernels' descriptor caches start empty when the adapter changes.
`POST /v1/embeddings` batches only requests of the same adapter instance (`EmbeddingBatcher`); there is no embedding-result cache, so nothing else is keyed on the adapter.

**Serving.** `dotllm embed --lora path[=weight]` (repeatable, stacks like `run`) and `POST /v1/embeddings` / `/api/embed` with `"lora_adapter": "<loaded name>"` (or a base + adapter model variant, which applies its own adapter).
Tests: `EncoderLoraTests` (CPU: merged-weights oracle at ranks 5 and 40 on all three flavours, identity, batch == one-at-a-time, PEFT + GGUF mapping against raw-tensor oracles, admission, mutants) and `EncoderLoraVulkanTests`
(Vulkan: parity to the CPU adapter and to the merged-weights model, identity, mutants, tmp formats, adapter switching, pooled batches).

## OVHcloud Olala (CPU #2166; the site contract and CUDA host are #1984)

The CPU model applies the adapter at the sites of `OlalaLoraSites` (the GGUF tensor names), the delta after the base GEMM: M layers `ssm_in` / `ssm_in_dyn` (before the scan; the per-head interleaved `[z, x, dt, A, trap]` rows, which the HF module also views as `[heads, 2*headdim+3]`, so a PEFT adapter needs no row permutation), V layers `attn_q`, `attn_wa_{k,v}`, `attn_wb_{k,v}` (K / V are rebuilt from the adapted factors), `attn_shift_{k,v}`, `attn_lambda` and `attn_gate` (each before its sigmoid / silu), every block's `attn_output` (before the geodesic mixer update), the F32 router `ffn_gate_inp` (on the logit, before the sigmoid, expert bias and top-k), `ffn_latent_{down,up}`, shared `ffn_{up,down}_shexp` (up delta before ReLU^2) and routed `ffn_{up,down}_exps.{j}` (up delta before ReLU^2, down delta before the routing weight, i.e. weighted by it like the expert output). The geodesic scale / bias, `exp_probs_b`, norms, MIMO per-rank weights, B / C bias, D, dt_bias, the softmax scaler, the embeddings and the LM head are refused by name, with a wrong layer kind, expert index, region or shape, before any compute.

PEFT names (verified against the safetensors header of `OVHaiLLM/Olala-v1.0-mini-7A1B`): `model.layers.N.mixer.{in_proj,in_proj_dyn,c_q,W_A_k,W_A_v,W_B_k,W_B_v,shift_proj_k,shift_proj_v,lambda_proj}`, `mixer_proj`, `gate_proj`, `mlp.{moe_gate,down_proj,up_proj,shared_experts.fc_1,shared_experts.fc_2}` map to the GGUF sites (`mlp.down_proj` / `mlp.up_proj` are the LATENT projections). The routed experts are fused 3-D parameters (`mlp.experts.experts`, `output_experts`) that module-targeted PEFT cannot name: such tensors are rejected by name, and expert adapters are built programmatically (or arrive as `ffn_{up,down}_exps.{j}`). A GGUF adapter naming the fused `ffn_{up,down}_exps` is rejected by name too (no llama.cpp adapter convention).

The recurrent state (SSM, angle, trapezoid, token shift, K/V) of a sequence is bound to the adapter that advanced it (`RecurrentAdapterBinding` on `OlalaSequenceState`): continuing it under another adapter or the base model is refused before any compute until the state is reset; the model-owned state resets at position 0. The F32 SSM state exception (`OlalaStatePolicy`) is unchanged. Verified by `OlalaLoraTests` (Unit: four-block `MVMV` fixture with distinct non-square dims, window shorter than the prompt, merged-weights oracle per site group and all together, prefill + decode, binding, zero-scale identity, mutants per site class including routed-up-after-ReLU^2 and routed-down-unweighted, admission, PEFT / GGUF mapping) and `OlalaLoraCpuTests` (Integration: the `SyntheticOlalaGguf` BF16 model against `OlalaLoraTestSupport.WriteMerged`).

**Vulkan (#2166) — verified on the Radeon 8060S (110/110).** `VulkanOlalaTransformerModel.Lora.cs` applies the same sites with new kernels that read and write the model's stored BF16 activations in place (never widened): `olala_lora_b` (stage 1, `tmp = B x`; dense, expert-up input `x0[p / topk]` or expert-down input `h[p]`) and `olala_lora_a` (stage 2, in-place `y += A tmp`, optional ReLU^2, expert-indexed per (token, slot) row or routing-weighted per token). Three fused kernels consume their projection internally, so an ADAPTED site switches variant and an unadapted one keeps the fused kernel: the router runs `olala_moe_route_lora` (delta added to the F32 logit in registers before the sigmoid, bias and top-k), the shared up runs its GEMV without the fused ReLU^2, the routed up runs `olala_moe_up_preact` and stage 2 applies ReLU^2 to every row. Expert factors are packed one buffer pair per (layer, up/down) with a `slotOf` table (any subset of experts). Factors F16 by default (`DOTLLM_VK_LORA_FACTORS` = f32 | f16 | bf16), `alpha / rank` folded into B, F32 accumulate; tmp BF16 by default (`DOTLLM_LORA_TMP=f32` opts into F32), never F16. Any rank. The model-owned state is bound with `RecurrentAdapterBinding` (a different adapter or the base model cannot continue it; position 0 starts a new sequence); `alpha = 0` keeps every fused kernel and is bit-identical to the base forward. `storageBuffer16BitAccess` is required by every Olala kernel already (the model refuses to load without it), and the delta kernels need nothing more. Tests: `VulkanOlalaLoraTests` (GPU; hook vs the merged weights on the SAME backend, merged in F32 and read by test-only F32-weight shaders since a BF16 merge moves this model as much as the adapter does, selections asserted first, per site group incl. an even-experts-only subset, all sites at rank 4 and 37, tmp and factor formats, null / zero-scale bit identity, adapter switch and binding, mutants, a CPU effect cross-check on a fixture with asserted router gaps; tolerances provisional) and `OlalaLoraVulkanFixtureCpuTests` (CPU: the instrument). See OLALA.md section 11.

## Expert LoRA on tiered and Edge0 expert layers (#2162)

The experts of a layer can live in two layouts the plain resident bank does not describe. Both now take the stock expert site contract (`mlp.experts.{j}.{gate,up,down}_proj`, delta added after the base expert GEMM and before the routing weight, never merged, the packed bank never expanded):

| Layout | Expert shapes the adapter must have | How the delta is applied |
|---|---|---|
| Tiered routed experts (Vulkan, #939; slot pool per layer) | the stock shapes (hidden -> ff, ff -> hidden) | the tier rewrites the top-k ids into slot numbers after the router, so the host copies the expert ids first and the packed delta kernel (`moe_indexed_lora_delta_w16.comp`, expert-to-slot table of the adapter) reads that copy; the fused single-token MoE chain is bypassed while an adapter is active |
| Edge0 latent-MoE (strata pack: D/U groups, Q3_K / IQ4_NL expert records) | **latent width**: gate / up `latent -> ff`, down `ff -> latent` (latent 1792 on Edge0-145B) | gate / up read the gathered, `1/s`-scaled latent row the expert kernels consume (so the column scale never multiplies the delta), down writes the latent row before the group combine applies the routing weight and U expands; the grouped coopmat expert route is bypassed while an adapter is active. D and U are shared per group, not experts, and are not adaptable (no site name) |

CPU: `Edge0LatentMoe` used to pass `loraAdapter: null`, so an adapter that targeted an Edge0 model was validated against hidden-width shapes and silently dropped. It now applies it (latent-width validation: a hidden-width expert factor is refused, `LoraNotSupportedException`). CUDA's Edge0 host (#2183) applies the same sites on the host side at the latent width (#2260); there is no expert tiering in the qwen35moe host. The Vulkan qwen4exp composition exposes the expert half through an internal seam (`SetExpertAdapter`) until the public adapter overloads land with the attention / Gated-DeltaNet sites (#2161); the MTP head block takes no adapter. Verified by `Edge0LoraTests` (CPU: float64 oracle with the adapter merged into the dequantized expert matrices, measured rel L2 1.7e-2 against a 2.5e-2 quantization floor, mutants 0.94 and above, zero-scale bit identity, the old silent drop) and `VulkanQwen4ExpExpertLoraTests` (Vulkan vs the CPU model, resident vs tiered bit-identity, mutants: skip, wrong layer, gate/up swap, tier slot ids, fused / grouped route taken despite the adapter).

**Vulkan (public qwen4exp overloads).** `VulkanQwen4ExpTransformerModel.Forward(..., adapter)` applies tiered and Edge0 routed-expert deltas through the packed kernel on the Qwen3.5 MoE hybrid core (the former internal expert-adapter seam is gone). Per-site rank and scale (#2172 / #2207) are honoured on both layouts, a zero-scale site keeps the base kernel, and an adapter is admitted whole before any device work with Edge0 experts checked at the latent width. Tested on the Radeon 8060S against the CPU model (`VulkanQwen4ExpExpertLoraTests`), each mutant (`Edge0Skip`, `Edge0SwapGateUp`, `Edge0WrongLayer`, `SkipExperts`, `FusedPathDrop`, `TierSlotIds`) far from the reference.

**Edge0 router, shared expert and shared-expert gate, and CUDA Edge0 (#2260).** Every MoE site of an Edge0 layer is applied on CPU, Vulkan and CUDA: the router delta (`mlp.gate`, hidden -> experts) joins the raw logits before the top-k (so an adapter can change the selected experts), the shared gate / up / down deltas run before / after the shared SwiGLU, and the shared-expert gate-vector delta joins the gate logit before the sigmoid. On CUDA the Edge0 routed experts and the router run on the HOST (host-tier layers through `Edge0LatentMoe.ForwardBf16Router`, device-tier layers through `RouteTokens` + `RunRoutedExperts`) with the CPU model's own delta kernels on the adapter's F32 factors at the latent width, so the CPU runtime-LoRA result is reproduced by the same code; the shared expert is device-resident and takes `ApplyLoraSite`. Per-site rank and scale are honoured on every site. Tested against the CPU runtime-LoRA model and merged-weights oracles (`Edge0NonExpertLoraTests`, `Edge0LoraTests`), on Vulkan (`VulkanQwen4ExpExpertLoraTests`, Edge0 and non-expert tests) and on CUDA (`CudaQwen4ExpEdge0LoraTests`: device / host-all / mixed placements, every family, per-site rank and scale, scale-0 bit identity, one mutant per family). **The MTP head takes no adapter on any backend yet (#2291, "MTP under a LoRA adapter"):** the draft head stays the base drafter (verify forwards carry the adapter and greedy output is the adapter model's own), so there are no Edge0 head sites to apply; `Qwen4ExpLoraContext.Validate` refuses a layer index past the trunk by name. CUDA runs no Edge0 MTP head at all (#2274).

## Qwen4-Exp CPU path (#845)
`Qwen4ExpTransformerModel` applies a runtime adapter (never merged) after the base GEMM of: QSA `q_proj` (the FUSED `[q | gate]` projection, `2*heads*headDim` wide), `k_proj`, `v_proj`, `o_proj`; Gated-DeltaNet `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`; and routed-expert `mlp.experts.{j}.{gate,up,down}_proj` (through the shared MoE kernel). The GDN factors must be expressed in the GGUF layout the model consumes (value heads tiled, like the converted base weights); `PeftAdapterLoader` maps `linear_attn.*` with that permutation (#2143), and `Qwen4ExpLoraTests.PeftDirectoryInHfLayout_EqualsMergedWeights_OnEveryGdnAndAttentionSite` runs a PEFT directory in HF value-head order (NKHead 2, NVHead 4; every GDN, attention and expert site) on the CPU model and matches the merged-weights checkpoint (the fixture has NKHead == value heads per key head, so the permutation is an involution there; its direction is pinned by the loader suite). Also applied (#2252, names in `Qwen4ExpLoraSites`, identical on the three devices): the single shared expert `mlp.shared_expert.{gate,up,down}_proj` (deltas join the shared projection outputs before SwiGLU / before the sigmoid gate scales the row), the router `mlp.gate` (the delta joins the logits before softmax and top-k, so it can change the selected experts), the shared-expert gate `mlp.shared_expert_gate` (joins the gate logit before the sigmoid), and the gated-residual (hyper-connection) mixers, HF module names: per layer `attn_hyper_connection` and `mlp_hyper_connection` with `input_mix_weight_down` (`S*H -> lowRank`, before the low-rank activation), `input_mix_weight_up` (`lowRank -> S*H`, before the mix-and-mean) and `block_inject_weight` (`S*H -> S`, before the inject-gain activation), and the model-level head mixer `hyper_connection_mixer.input_mix_weight_{down,up}` stored at layer -1. An Edge0 latent-MoE layer has no hook for the MoE sites: an adapter targeting them there is refused naming the sites (its other sites on that layer are applied). The QSA indexer, n-gram (PLE) branch, MTP head mixers, embeddings and LM head are not adaptable: an adapter entry for any of them, for a name on the wrong layer kind, or with a wrong shape is rejected before any compute or state change by the shared admission `Qwen4ExpLoraContext.RequireAcceptable` (`LoraNotSupportedException` naming the site: server 400 `lora_not_supported`, CLI one line), which every qwen4exp host (CPU, CUDA, Vulkan) calls and which also refuses DoRA and the Edge0 MoE sites. `ForwardBatch` honours each request's own adapter (requests run sequentially). Verified by comparing against the same checkpoint with the adapter merged into the weights (`Qwen4ExpLoraTests`).

**CUDA (#2168).** The CUDA Qwen4-Exp host (`CudaQwen3MoeHybridTransformerModel` in Qwen4Exp mode) calls the CPU model's own admission (`Qwen4ExpLoraContext.RequireAcceptable`: DoRA, names, layer kinds, shapes; every refusal a `LoraNotSupportedException`, #2252 review) first, so the site contract and the messages are the CPU model's, then applies the delta through the hybrid's hook (`CudaMoeLoraHook`, fused F16 delta kernel `lora_delta_f16.cu`, F16 factors resident, F32 accumulation, any rank): QSA `q_proj` (on the fused `[q | gate]` output) / `k_proj` / `v_proj` / `o_proj`, Gated-DeltaNet `in_proj_qkv` / `in_proj_z` / `in_proj_a` / `in_proj_b` / `out_proj`, routed experts, and (#2252) the shared expert (`ForwardSharedExpertF32` hooks), router and shared-expert gate (`CudaMoeFfn` / gate-logit hooks) and the gated-residual mixers (down / up / inject deltas on the mixer scratch: F32 delta kernel on the reference arm, the F16-activation kernel `lora_delta_f16act` in place on the compact arm's F16 scratch; the head mixer at layer -1). The indexer, n-gram branch, embeddings and LM head are refused before any device work. **The stage-1 tmp is BF16 by default on this host** (owner decision 2026-12-03; `DOTLLM_LORA_TMP=f32` opts out, any set value wins), unlike the Qwen3.5 hybrid, whose F32 default is the measured exception E22. `ForwardBatch` applies each request's own adapter, one request after another against the host's single model-owned recurrent state (the hybrid CUDA contract). Tests: `CudaQwen4ExpLoraTests` (CPU parity per site and all sites, runtime vs merged weights, null / zero-scale / zero-factor identity, refusals, hook mutants). RTX 3060 (framework, 2026-12-05): 32/32; the WrongExpert hook mutant needed an expert-only adapter to be observable (fixed).

**Vulkan (#2161, #2252).** `VulkanQwen4ExpTransformerModel` applies the same sites with the same names and the same admission (`Qwen4ExpLoraContext.RequireAcceptable`, with this host's Edge0 layers, then a check that every admitted name is one of the host's declared `VulkanLoraSiteNames` (#2215), then the device half: descriptor budget, tiered experts): server 400 `lora_not_supported`, CLI one line, before any prefill. It drives the Qwen3.5 MoE hybrid core's delta hooks (`LoraBegin` / `LoraEnd`, under the host's own `LoraSiteContract`): F16 factors with `alpha / rank` folded into `B`, the fused two-dispatch delta kernel (`DOTLLM_LORA_TMP` selects the stage-1 tmp format, `DOTLLM_VK_LORA_FACTORS` the factor format), the packed indexed expert kernel, any rank; the quantized banks and projections are never expanded. Sites: QSA `q`/`k`/`v`/`o` (the sparse QSA core between them needs no hook), the Gated-DeltaNet projections, the routed experts, the shared expert, the router and the shared-expert gate (core MoE hooks), and the gated-residual mixers (down / up / block inject, recorded by the host's gated-residual read; the head mixer at layer -1). While an adapter is active the fused single-token MoE decode chain (`RecordMoeDecodeQ4E`) is bypassed to the indexed chain (`LoraSingleTokenMoeBypasses`), never skipped; the grouped coopmat prefill experts and the overlapped shared chain are bypassed as on the Qwen3.5 MoE host; and a read whose `block_inject_weight` the adapter targets does not take the fused norm + inject kernel (#2250, Q8_0 inject at 17+ rows), which applies the inject-gain activation itself: the delta joins before that activation (`GrNormInjectLoraBypasses`). A zero-scale adapter is admitted and then runs the base forward (every fused route, bit-identical). The factor upload and its device-memory admission run before the sequence state is reset or the KV cache rolled back, and `ForwardBatch` admits every request's uploads (`AdmitBatchLoraUploads`) before any request runs. All forwards apply it: `Forward` (5, 6 and 7 argument, so the MTP-verify overloads), the chunked long-prompt path (each chunk), and `ForwardBatch` (each request's own adapter). The adapter scope ends after the head mixer: the LM head and the MTP absorb are the base model's, and the draft head never takes the adapter (as on the CPU). `ForwardWithRecurrentSnapshots` / `ForwardGumbelSampled` carry no adapter parameter (speculation under an adapter is #2149). Refused by name: expert LoRA on tiered experts (#2162) and the MoE sites of an Edge0 latent-MoE layer (the layer's other sites are applied). Tests: `VulkanQwen4ExpLoraTests` (merged-weights oracle per site kind and for every site on prefill and decode; CPU parity per site kind; the inject site on the fused norm + inject route against the CPU per row, with the `InjectAfterActivation` mutant; zero-scale identity with route counters on the K-quant fixture with the `ZeroScaleRunsBase` mutant; a `ForwardBatch` whose second adapter cannot be admitted runs no request; null / zero-scale / adapter-switch identity; mutants per site class; refusals). Strix Halo results are on PR #2258.

## LFM2 / LFM2.5 MoE CPU path (#1027)

`Lfm2MoeTransformerModel` applies runtime adapters to attention `q_proj`, `k_proj`,
`v_proj`, `o_proj`; short-convolution `in_proj` (the fused B/C/X projection) and
`out_proj`; dense FFN `gate_proj`, `up_proj`, `down_proj`; and routed experts
`mlp.experts.{j}.{gate,up,down}_proj`. Every target and shape is validated before
inference changes sequence state. Targets on the wrong layer kind, invalid expert
indices, norms, convolution kernels, routers, embeddings and the LM head are rejected.
The model requires the concrete `LoraAdapter` so it can enumerate and validate all sites.
`ForwardBatch` selects each request's adapter and recurrent state independently.
Short-convolution adapters use the GGUF B/C/X layout and are currently constructed
programmatically: the PEFT loader only maps standard `self_attn` and `mlp` names.
**CUDA (#2210)** (`CudaLfm2MoeTransformerModel.Lora.cs`; `CudaLfm2LoraTests` 36/36 at 4e9c9366 on the framework RTX 3060, the T5500 being offline) applies the same sites through `CudaMoeLoraHook` (F16 factors, the fused low-rank kernel, BF16 stage-1 tmp by default (#2142; `DOTLLM_LORA_TMP=f32` opts out), any rank) after the base projection on whatever kernel ran it (packed Q4_0 x Q8_1, Q8_0, F32; no expansion for the adapter). The router delta joins the raw logits before the sigmoid, selection bias and top-k; routed experts take the per-expert loop on the layers the adapter targets (other MoE layers keep the bucketed / device-routed routes), gate / up before SwiGLU and down before the router weight. With the packed Q4_0 down the SwiGLU rows are divided by a power of two before the GEMM and the output multiplied back; the delta reads the divided rows, so it now joins BEFORE the multiply back (it used to join after, 1/scale too small; the CPU twin is #2124 / #2130; this also corrects the shared per-expert loop). Single-slot conv state and KV are bound to the adapter that wrote them (`LoraOwnership`, `LoraStateConflictException`). Tests: `CudaLfm2LoraTests` (merged-weights oracle for the non-MoE sites, CPU effect parity for router / experts, zero-scale and null bit identity, switching, ownership, mutants, admission, rank 40).

**Vulkan (#2167)** (`VulkanLfm2MoeTransformerModel.Lora.cs`) applies the conv `in_proj` (the fused B/C/X output, before the gate and the depthwise conv) and `out_proj`, attention `q_proj` / `k_proj` / `v_proj` (before QK-norm and RoPE) and `o_proj`, and the dense-layer FFN `gate_proj` / `up_proj` (before SwiGLU) / `down_proj`. The delta is added to the output of whatever in-place kernel runs the base projection (packed Q4_0, Q8_0, F32), so no quantized weight is expanded; factors are F16 with `alpha / rank` folded into `B`, the stage-1 tmp follows `DOTLLM_LORA_TMP`, and the fused delta kernels are the layer-less host's (`LfmApplyLora`). The host's MoE route decisions are untouched by such an adapter. Any rank (#2140); the factor upload and the stage-1 tmp are admitted against free device memory before they are allocated, a batch before any of its requests runs, and a zero-scale adapter runs the base forward. **Router and routed experts (#2210)**: the router `mlp.gate` delta joins the raw logits BEFORE the selection bias, the sigmoid and the top-k (the llama.cpp order, so it can change the selected experts; the CPU model uses the shared MoE router hook of `MoeSwiGluMlp.Route` (#2131)); the experts' `mlp.experts.{j}.{gate,up,down}_proj` gate / up deltas join before SwiGLU and the down delta before the router weight scales the rows, through the host's packed indexed delta kernel (one dispatch per (layer, projection); the bank is never expanded, whatever its quant). A MoE layer whose adapter has no router / expert site keeps its fast routes; one that has takes the adapter-aware routes (no grouped coopmat experts, no fused single-token layer, no overlapped shared chain). Region-scoped entries are refused whole (`LoraNotSupportedException` naming the site). The short-conv history and the attention KV are bound to the adapter that wrote them (`BindLoraOwner`): continuing a state or KV prefix under another adapter or under the base model throws `LoraStateConflictException`, and a restart at position 0 drops the stale conv history (recurrent-state isolation; nothing here touches #2032, the speculative-rollback issue). `ForwardBatch` applies each request's own adapter. Every admission refusal (wrong layer kind, wrong shape, unknown site, router or expert on a dense layer, expert outside the model, region; there is no rank limit) is a `LoraNotSupportedException` (server 400 `lora_not_supported`, also from a registry that loaded the adapter with no base config); continuing a bound state or KV under another owner is a `LoraStateConflictException` (400 `lora_state_conflict`).
PEFT router and expert names `feed_forward.gate` and `feed_forward.experts.E.w1/w3/w2` -> `mlp.gate` and `mlp.experts.E.gate/up/down_proj` (checked against the safetensors index of `LiquidAI/LFM2.5-24B-A2B`); GGUF `ffn_gate_inp` -> `mlp.gate`. PEFT / GGUF names (#2167), PEFT checked against the safetensors tensor index of `LiquidAI/LFM3-1.7B` (read from the file header on the Hub): `conv.in_proj` / `conv.out_proj` -> `in_proj` / `out_proj`, `self_attn.{q,k,v,o}_proj` (LFM2: `self_attn.out_proj`) -> `o_proj`, `self_attn.gate_proj` (LFM3 per-head attention gate) -> `attn_gate` (never the FFN gate), `feed_forward.w1 / w3 / w2` -> `gate_proj` / `up_proj` / `down_proj`; GGUF `shortconv.in_proj` / `shortconv.out_proj` / `attn_gate` (LFM3 only, decided by the adapter file's own `general.architecture` so a server load with no base config maps it right; other architectures keep the Qwen3.5 meaning of `attn_gate`). Tests: `VulkanLfm2LoraTests` (five-layer fixture; merged-weights oracle per site at ranks 3 and 17, a per-site seed sweep, Q4_0 / Q8_0 packed-base arms against the CPU model, CPU effect parity, bit-identity for null and zero-scale, adapter switching, ownership guard, per-site-class mutants), `Lfm2LoraLoaderTests`.

## LFM3 CPU path (#2199)

`Lfm3TransformerModel` applies a runtime adapter (never merged) after the base GEMM of the sites of `Lfm3LoraSites` (DotLLM.Core/Lora, shared so every device hooks and refuses the same things): conv `in_proj` (fused B/C/X, before the gate and depthwise conv) and `out_proj`; attention (sliding and global alike) `q_proj` / `k_proj` / `v_proj` (before QK-norm and RoPE), the per-head gate `attn_gate` (`H -> n_heads`, the delta joins the gate logits before the sigmoid) and `o_proj` (takes the gated attention output); dense SwiGLU `gate_proj` / `up_proj` (before SwiGLU) / `down_proj` on every layer. `Lfm3LoraSites.Validate` is the whole-adapter admission (`RequireAdapterAcceptable`, before any prefill): an entry for a norm, the conv kernel, embeddings, the LM head, an expert or router, a site on the wrong layer kind, a wrong shape, a region scope or a layer outside the model is refused whole by name (`LoraNotSupportedException`). `ForwardBatch` applies each request's own adapter.

State isolation: `LoraOwnership` (Core) records which adapter (or none) wrote a conv state or KV cache; continuing either under another adapter or under the base model throws `LoraStateConflictException` (server 400 `lora_state_conflict`), a restart at position 0 resets a stale conv state, and `Lfm2ConvStateCache` clone / copy carry the owner and `Reset` clears it. The same guard is on the CPU LFM2-MoE model, whose prefix snapshots carry the KV cache's owner through snapshot and restore. The KV and conv-state guards are tested separately (a fresh unbound state continuing an adapter-written KV, and vice versa), on both LFM2 (`Lfm2LoraTests`) and LFM3. (It does not change #2032, the speculative-rollback state corruption.) PEFT / GGUF names as in the LFM2 section above. Tests: `Lfm3LoraTests` (merged-weights oracle per site at ranks 3 and 17, error <= 2e-6 against a tolerance near 3e-5; all sites together; null / zero-scale bit identity; adapter switching; `ForwardBatch`; ownership guard; admission; contract-vs-model shape check; mutants SkipConv / SkipAttention / SkipAttnGate / SkipDense / WrongLayer / NoOwnershipGuard).

**Vulkan LFM3 (#2204)** (`VulkanLfm3TransformerModel.Lora.cs`) hooks the same `Lfm3LoraSites` after each in-place base GEMM (packed Q4_0 / Q8_0 / F32, nothing expanded), with the Vulkan LFM2 machinery: F16 factors, `DOTLLM_LORA_TMP`, the layer-less host's fused delta kernels, admission through `Lfm3LoraSites.Validate` plus the delta-kernel rank limit and descriptor budget, and `LoraOwnership`-style binding of the conv state and KV (`BindLoraOwner`, `LoraStateConflictException`). The attention-gate delta joins the gate logits before the sigmoid kernel, and `o_proj` takes the gated output. Tests: `VulkanLfm3LoraTests` (merged-weights oracle per site at ranks 3 and 17, Q8_0-base effect parity with the CPU model, null / zero-scale bit identity, switching, `ForwardBatch`, ownership, admission, mutants).

**LFM3 CUDA (#2169): verified on an RTX 3060 at 92f7e1788: `CudaLfm3ParityTests` 24/24, `CudaLfm3LoraTests` 40/40 (PR #2191).** `CudaLfm3TransformerModel` hooks the same ten `Lfm3LoraSites` after each base projection with the fused F16-factor delta kernel (`lora_delta_f16.cu`, F32 activations so the existing entry points; F16 factors staged and admitted against free VRAM, any rank, stage-1 `tmp` BF16 by default and F32 with `DOTLLM_LORA_TMP=f32` (docs/PRECISION.md E22; the parity rig pins F32 because the BF16 default drifts 3e-3 to 7e-3 relL2 from the CPU F32 oracle; the default itself is checked against a CPU BF16-rounding prediction (`Lfm3TransformerModel.LoraEmulateBf16Tmp`): 1.48e-3 measured against a 3e-3 bound, and a truncating tmp sits at 1.64e-2), a null or zero-scale adapter launches nothing). Admission is `Lfm3LoraSites.Validate` before any device work; the model-owned conv state and the KV handle are bound with `LoraOwnership` (a checkpoint restore carries the owner), `ForwardBatch` carries each request's adapter. The attention-gate delta is added to the gate logits and the attention kernel applies the sigmoid. Tests: `CudaLfm3LoraTests` (RTX 3060 runner; parity against the CPU runtime LoRA and the merged weights, bit identity for null / zero scale, switch / base-after-adapter, ownership, mutants) and the CPU-only `Lfm3CudaLoraContractTests`. See [CUDA.md](CUDA.md#liquid-lfm3-cuda-host-2169).

## Muse Glimmer 1.5: runtime LoRA on every site, including `attn_gate` (#2418, epic #2404)

Eight sites per layer: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `attn_gate` (hidden -> heads x head_dim: the gated-attention gate), and the dense `gate_proj` / `up_proj` / `down_proj`.
`attn_gate` is applied to the **pre-sigmoid** gate logits, exactly where the merged-weights model has the delta (`sigmoid((W_g + dW) . attn_norm_out)`), on CPU, CUDA and Vulkan; the delta of `o_proj` / `down_proj` lands before the 1e-8 sandwich norms.
Names: PEFT `self_attn.gate_proj` (the attention gate, matched by the LFM path regex before the FFN `gate_proj`), llama.cpp adapter GGUF `attn_gate` (read as the attention gate for `general.architecture = muse-glimmer`, as `in_proj_z` for the Qwen3.5 family).
q/k rows are classified `LlamaCppPermuted` (`LoraQkRowOrders`; `muse_glimmer.py` runs `_unpermute_for_rope` on q/k only, the gate rows are not permuted). DoRA on any layer site stays refused by name.
Tests: `MuseGlimmerLoraTests` (CPU), `CudaMuseGlimmerLoraTests`, `MuseGlimmerVulkanLoraTests` compare the runtime adapter with the merged-weights model of the same device, per site and for all sites together, for prefill and one-token decode; the base model (drop-adapter) and the same factors on the wrong layer must each be far from the merged model (CPU: match 3e-6..1.2e-5, mutants 5.6..9.5); scale 0 is bit-identical to no adapter; an `attn_gate`-only adapter changes the output; a wrong-shape gate site is refused at admission.

## Mistral 5 Nano (`nemochonk`): runtime LoRA and DoRA on every linear site, CPU (#2477, epic #2464)

Sites (`NemoChonkLoraSites`; the names are the GGUF tensor names, which llama.cpp's `nemochonk.cpp` also adapts through `build_lora_mm`):
- SSM blocks: `attn_q`, `attn_k`, `attn_v` (the gated-delta-product q / k_1..3 / v_1..3 projections), `attn_gate`, `attn_output`, `ssm_alpha` (decay), `ssm_beta`.
- Attention blocks: `attn_q`, `attn_k`, `attn_v`, `attn_output`, and the lightning indexer `indexer.attn_q_b`, `indexer.attn_k`, `indexer.proj`.
- FFN: dense `ffn_up` / `ffn_down`; MoE router `ffn_gate_inp` (delta on the router logits, before the sigmoid and the score bias), `ffn_latent_down` / `ffn_latent_up`, shared expert `ffn_up_shexp` / `ffn_down_shexp`, routed experts per expert `ffn_up_exps.{j}` / `ffn_down_exps.{j}` (latent-space, the expert up delta before the clamped ReLU^2, each expert's output weighted by its routing weight like the base).
- Model sites `embed_tokens` / `lm_head` (#2334).

Hyper-connection read/write/mix constants, norms, the conv kernel, `ssm_a`, `dt_bias` and the nextn (MTP) block are not sites and are refused by name, as are a site on the wrong block kind (an SSM-only site on an attention layer, a dense FFN site on a MoE layer), an expert index past the bank, a layer past the trunk and a factor shape that differs from the base projection.
DoRA is applied on every site (`g = m / ||W0 + s B A||` rows, F16, via `DoraScaleCache`; MXFP4 expert banks are row-decodable for it). The sequence state is bound to the adapter it was advanced under (`RecurrentAdapterBinding`): another adapter, or none, is refused until the sequence restarts at position 0. An MTP state passed with an adapter is refused (the nextn block is not loaded yet, phase 3).

Loaders: an adapter GGUF (llama.cpp `convert_lora_to_gguf.py` names: the dense sites as they are, the routed experts as the stacked `ffn_up_exps` / `ffn_down_exps` pairs, expanded per expert) and PEFT. The Mistral 5 Nano checkpoint is Mistral-format, so a PEFT adapter names its modules (`layers.K.attention.{wq,wk,wv,wo,wo_gate,w_decay,w_beta}`, `attention.indexer.{wq_b,wk,weights_proj}`, `ffn.ffn.{w1,w2}`, `gate`, `routed_expert_{down,up}_proj`, `shared_experts.{w1,w2}`, `experts.J.{w1,w2}`). Two converter transforms are undone (`PeftAdapterLoader.NemoChonk.cs`): checkpoint layers count a block's mixer and FFN separately (layer K maps to block `block_ids[K]`, derived from the base config; a mixer module on an FFN layer is refused), and SSM `wk` / `wv` / `w_beta` rows are reordered update-major (`_reorder_updates`) in the up factor and a DoRA magnitude. The mapping comes from the converter and gguf-py (llama.cpp bbc3aab); no published nemochonk PEFT adapter existed to check it against.

Tests (`NemoChonkLoraTests`, hermetic F32 fixture `NemoChonkLoraFixture`: 6 blocks covering SSM/attention x dense/MoE, indexer top-k 4 so it is sparse inside the prompt): the runtime adapter against the merged-weights model, for each of the 19 site groups alone, the model sites, all 108 sites together through prefill, 2-token internal slices and token-by-token decode (up to 1.0e-4), and DoRA on every site (7.6e-6), plus DoRA over MXFP4 expert banks and Q8_0 projections against a row-norm oracle decoded straight from the GGUF (every expert, worst 4.8e-4 relative = F16 storage). The tolerance is 5e-3 (about 9x the worst floor): F16 K/V/indexer-K storage digitises the ULP-level difference between the two summation orders, which measured up to 5.7e-4 at the largest adapter and 1e-5..1e-4 for an adapter whose whole effect is ULP-sized. Eleven mutants each fail by 0.86..5.3 (skipped `attn_k`, `ssm_beta`, `indexer.attn_k`, router, routed down experts or embedding; the same factors on the next same-kind layer; an unweighted expert delta; the expert up delta after the activation; the router delta after the sigmoid; DoRA scaling the delta only). The PEFT and adapter-GGUF paths match the programmatic adapter exactly; their mutants (inverse update reorder, no layer remap, no mixer/FFN check, two expert slabs swapped) each fail. Zero scale is bit-identical to no adapter.

### Vulkan (#2496)

`VulkanNemoChonkTransformerModel` applies the same site contract, DoRA included, as a side path: the base Q8_0 / MXFP4 / F32 weights run through their usual kernels and are never merged or widened.

- **Kernels.** A dense site gets two dispatches after its base GEMV. `nemochonk_lora_b` (the olala stage-1 body) computes `tmp = B x`. `nemochonk_lora_a` then computes `y = epi(G(y, A tmp))` in place.
- **Fused sites switch only when adapted.**
  - `ffn_up` / `ffn_up_shexp` run without the clamped ReLU^2, and stage 2 applies it after the delta.
  - The routed up runs `nemochonk_moe_up_preact`, and the expert-indexed stage 2 adds delta and g, then the activation.
  - The router runs `nemochonk_moe_route_lora`: the delta, then g, join the F32 logit before the sigmoid, the score bias and the top-k.
- **DoRA.** g comes from the shared `DoraScaleCache` over the GGUF mmap, with MXFP4 expert slabs addressed per expert. It is resident as F16.
  - **Routed down.** g scales each expert's (base + delta) before its routing weight. The base therefore runs as unweighted per-(token, slot) rows (`nemochonk_moe_down_rows`), stage 2 adds delta and g per row, and `nemochonk_moe_combine` sums them with the weights.
  - **Shared down.** DoRA scales only the shared output, then adds the routed term (`nemochonk_add`).
- **Formats.** Factors are F16 and tmp is BF16 by default (`DOTLLM_VK_LORA_FACTORS`, `DOTLLM_LORA_TMP`).
- **State.** The sequence state is bound to its adapter, and an MTP state is refused.

Tests (`NemoChonkVulkanLoraTests`) run against a **merged-weight oracle**. The CPU host runs a view of the tiny parity GGUF (`GgufFile.CreateExternal`) in which every adapted tensor is replaced by its merged F32 form `g (W + s A B)`, using the Vulkan host's own F16 g. The Vulkan host runs the unmerged file with the adapter. The adapter covers every site on every trunk layer, all 8 experts of every MoE layer, the embedding and the LM head (68 dense-site entries, 48 expert entries and the 2 model sites).

| check | prefill | token-by-token decode |
|---|---|---|
| F32 arm, F32 factors and tmp: mean KL vs merged (LoRA and DoRA) | 6.1e-10 / 4.7e-10 | identical |
| adapter effect (base vs merged) | 13.3 / 16.6 nats | |
| shipped formats (F16 activations, F16 factors, BF16 tmp), realistic amplitude: mean KL | LoRA 2.1e-4, DoRA 2.7e-4 (gate 5e-4, max 1e-2) | same |
| mixed adapter (partial sites, ranks 2 / 4 / 8, one per-site scale), F32 arm | LoRA 3.7e-9, DoRA 1.1e-8 | DoRA 1.1e-8 |
| expert groups split over 4 packed buffers (forced 2 KiB range), F32 arm | LoRA 5.9e-10, DoRA 4.7e-10 | |

The shipped mean gate is 5e-4, not the base F16 arm's 2e-3. At 2e-3, a dropped `ffn_latent_up` (1.9e-3) slipped through. On the shipped arm, dropping `ffn_latent_up`, the `ffn_down_exps` group or the router measures 1.9e-3, 4.4e-3 and 2.1e-2, each required to exceed 1e-3.

At the 6x stronger amplitude (0.3) the shipped formats measure 1.3e-2 (LoRA). Swapping one precision component at a time (mean KL against the merged oracle):

| activations | factors | tmp | LoRA | DoRA |
|---|---|---|---|---|
| F32 | F32 | F32 | 6.1e-10 | 4.7e-10 |
| F16 | F32 | F32 | 1.4e-4 | 6.4e-2 |
| F32 | F16 | F32 | 7.0e-4 | 7.3e-6 |
| F32 | F32 | BF16 | 1.3e-3 | 3.4e-3 |
| F16 | F16 | F32 | 1.4e-4 | 1.2e-2 |
| F16 | F32 | BF16 | 1.3e-3 | 2.4e-2 |
| F32 | F16 | BF16 | 1.3e-3 | 1.3e-4 |
| **F16** | **F16** | **BF16** (shipped) | **1.3e-2** | **2.4e-2** |

- **LoRA.** The jump to 1.3e-2 is a three-way interaction: every pair stays at or below 1.3e-3. BF16 tmp is the largest single component, and with an F32 tmp the shipped pair measures 1.4e-4.
- **DoRA.** F16 activations dominate, and alone they measure more than the shipped set. The order is not monotonic and max KL reaches 0.5-0.96. At this amplitude the strong adapter pushes this adversarial model into near-tie amplification. At the realistic amplitude of 0.05, every cell of the shipped arm measures at most 2.7e-4.

**Model-site tmp is F32 (#2333).** The embedding and LM-head deltas use an F32 stage-1 tmp, as the shared Vulkan model-site design does. For the embedding, the tmp is an exact copy of the gathered `B` column; for the head, it feeds the F32 logits. Whenever an adapter has a model site, the shared tmp is sized at 4 B per rank element: `chunk x top-k x max rank x 4` B, which is 1.25 MiB at chunk 512, top-10, rank 64. Without a model site it uses half that, at BF16. See `docs/PRECISION.md` E26.

**Admission and state.**
- A DoRA adapter must carry a magnitude on every site, routed experts included. One with a plain expert is refused by name at admission, never run with that expert unscaled.
- An adapter whose every site has scale 0 and no magnitude is bit-identical to no adapter, and records no dispatch.
- A restage that fails while uploading g leaves the previous adapter's factors and g intact; they are built aside and swapped in on success. A test injects a fault after 3 g buffers and checks the previous DoRA adapter's output is bit-identical afterwards. The pre-fix order fails that test (max |dlogit| 45.6).
- A sequence advanced under adapter A refuses adapter B without changing state, and A then resumes bit-identically.

**CI.** These are GPU tests. They skip in CI, which has no Vulkan device and no tiny parity fixture (`~/.dotllm/test-cache/nemochonk-tiny-parity/`, from `generate_nemochonk_tiny.py`). They were run on a Radeon 8060S (gfx1151).

Mutants, each required to exceed 100x the F32 gate (1e-4 mean KL); measured values:

| mutant | mean KL |
|---|---|
| WrongLayer | 12.5 |
| DoraDeltaOnly | 15.3 |
| UpDeltaAfterActivation | 7.1 |
| RouterDeltaAfterTopK | 7.6e-2 |
| DownDeltaUnweighted | 6.4e-3 |
| DoraGAfterCombine (routed down: the first slot's expert g applied after the weighted combine) | 4.3e-2 |
| DoraSharedRoutedBeforeG (shared down: the routed term fused before g) | 4.1e-2 |

Skipping each of the 21 site groups gives a mean KL from 5.4e-2 (`ffn_latent_up`) to 6.7 (`ffn_up_shexp`).

## Qwen3.5 hybrid (Bonsai 2 / 2.5) runtime LoRA, with and without images (#2097)

`Qwen3HybridDenseTransformerModel` (CPU), `VulkanQwen3HybridDenseTransformerModel` and `CudaQwen3HybridDenseTransformerModel` apply a runtime adapter (never merged,
the packed PQ2_0 / PTQ1_0 / Q2_0 base is never expanded) after the base GEMM of: Gated DeltaNet `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`;
full attention `q_proj` (the fused `[q | gate]`), `k_proj`, `v_proj`, `o_proj`; dense FFN `gate_proj`, `up_proj`, `down_proj`. The adapter's input is the activation
BEFORE any Hadamard rotation (adapters are expressed in the unfolded basis; the rotation only feeds the base GEMM). Before this change the CPU and CUDA models
accepted an adapter and silently ignored it and Vulkan refused it, so image requests were refused wholesale (the refusals in the engine, CLI and server were guarding a
missing text path, not an image-only omission).

**Format.** `GgufLoraAdapterLoader` (`--lora <file.gguf>`, `POST /v1/lora/load`) reads a llama.cpp adapter GGUF (`general.type = adapter`, `adapter.type = lora`,
`adapter.lora.alpha` (llama.cpp's key; a present non-zero value is honoured as is, negative included; absent or 0 = scale 1, as llama.cpp computes `alpha ? scale * alpha / rank : scale`. Deliberate difference: llama.cpp ignores the underscore key
`adapter.lora_alpha`, we accept it as a fallback, so a rank-r file that has only that key gets scale alpha/rank from us and 1 from llama.cpp), tensors `blk.N.<site>.weight.lora_a [in, rank]` / `.lora_b [rank, out]`, scale `alpha / rank`) verbatim as F16/BF16, and F32 factors are narrowed to F16 at load (precision rule 1; an out-of-range value is refused; `narrowF32ToF16: false` is a measurement control). Site names map `attn_q/k/v/output`,
`attn_qkv`, `attn_gate` (z), `ssm_alpha/beta`, `ssm_out`, `ffn_gate/up/down`. A PEFT directory still loads through `PeftAdapterLoader`; `--lora` takes either. Every site and
shape is validated before any compute. An adapter with a tensor that is neither an adaptable text projection nor a vision-tower / projector linear site (see "Vision-tower and projector LoRA" below, #2170) is refused with a
message naming it; vision sites are applied by the image encoder, not by this text graph.

**Images.** `IImageInputModel.ForwardWithImages(..., adapter)` (`SupportsImageLora`) carries the adapter through the whole image prefill and the decode after it. Image-embedding
rows run through the same adapted layers as text rows, so they get the delta (llama.cpp applies a context adapter to every row of the text graph; the mmproj encoder is a separate
graph). A model that does not wire it refuses with a clear message instead of ignoring. (Inkling 2 wires it on CPU and Vulkan since #2143: the delta reaches the image rows, never the vision encoder.)
MTP/DFlash, draft-model and prompt-lookup speculation run under an adapter (#2143): the verify and replay forwards carry it, so greedy output equals plain decode with that adapter (`MtpAdapterGreedyIdentityTests`, `AdapterSpeculationIdentityTests`, `Qwen3HybridDenseAdapterSpeculationTests`, `DFlashDrafterTests.WithAdapter_*`); the MTP head / DFlash drafter / draft model stays the base one, which can cost acceptance but never correctness. Each path is a per-model opt-in: MTP/DFlash with `IModel.SupportsMtpWithAdapter` (the Qwen3.5 dense hybrid and, since #2291, qwen4exp, each on CPU, Vulkan and CUDA), draft-model and prompt lookup with `IModel.SupportsSpeculativeVerifyWithAdapter` (CPU `TransformerModel`, Qwen3.5 dense hybrid, qwen35moe, LFM2-MoE and Qwen4Exp; Vulkan and CUDA `TransformerModel` and Qwen3.5 dense hybrid; and, since #2290, Vulkan qwen35moe and Vulkan / CUDA Qwen4Exp (the CUDA flag is on the class qwen35moe and Qwen4Exp share; the Vulkan Qwen4Exp host gained the recurrent checkpoint / restore this needs: GDN state and conv, n-gram state, sequence length; its indexer is position-addressed); covered by `VulkanQwen4ExpSpeculationTests`, `VulkanQwen35MoeSpeculationTests`, `CudaQwen4ExpSpeculationTests`, with one restore mutant per component; each covered by `AdapterSpeculationCases`, engine identity plus decoder rounds with a drop-the-adapter arm); any other model decodes an adapter request plain and logs why, and the decoders refuse such a call with `LoraNotSupportedException`. Dense CUDA `TransformerModel` additionally decodes plain by default, with or without an adapter, because its verify rows changed greedy output on NVIDIA (#2085); `DOTLLM_CUDA_SPECULATION=1` turns it on. The adapter itself still applies. Under an adapter the row-snapshot and device-Gumbel verify variants are skipped (they take no adapter), so a rejected round restores a checkpoint and replays; the adaptive MTP gate keeps separate statistics per adapter instance. Vulkan: any rank (#2143: the fused delta kernels loop over the rank and the packed expert kernel tiles it), factors stored **F16** on the device (`DOTLLM_VK_LORA_FACTORS=f32|f16|bf16`, default f16, anything else is an error; every other Vulkan model keeps F32 factors and the F32 kernels; the `lora_delta_*_w16` shaders widen in registers and
accumulate in F32); the stacked (fused) batch forward has no adapter hook, so a Vulkan `ForwardBatch` containing any adapter-bearing request runs the serial per-sequence loop with each request's own adapter (adapter-free batches keep the fused path; #2143); the F16-activation down-projection fast path is skipped. CUDA: factors resident as F16 (`CudaLoraWeightsF16`), applied by the fused kernel described below (#2110), the decode CUDA graph stays engaged. **CUDA status at the #2101 head 773fd90d (before #2110):** image and text parity against CPU, null / zero-scale identity and the mutants pass; decode-graph bypass,
VRAM budget, the `CudaQwen3HybridDense*` regression suites and the CLI path are still pending. Both Vulkan `Forward(adapter)` and the
`(adapter, mtp)` overloads apply the adapter (the plain overload once fell through to the `IModel` default, which drops it; found by the text-only Vulkan run).

**Factor precision (precision rule 1; real adapter, image and text prompts, 5 stages each).** Device bytes for this adapter (128 sites, rank 1): F32 8,650,752 (8.25 MiB), F16 or BF16 4,325,376
(4.12 MiB) on Vulkan; CUDA F16 4,325,376 (at the #2101 head, plus a 139 KB widen scratch that #2110 removed). Vulkan F16 vs Vulkan F32 factors: image max KL 7.8e-7 / max |dlogit| 1.4e-2, text 8.3e-8 / 2.8e-3; BF16: image 1.3e-6 / 1.3e-2,
text 8.9e-7 / 5.4e-3 (F16 is the more accurate 16-bit format here; CUDA stages F16 only). Against the CPU F32-factor reference the F16 run sits at the same distance as the F32 run
(image 6.9e-4 vs 6.7e-4, text 2.0e-4 vs 1.9e-4; the no-adapter Vulkan-vs-CPU baseline is 6.6e-4). The CPU path now also stores F16 factors (widened per call into a transient per-site buffer, F32 accumulate). Its measured cost against the CPU F32-factor control: F16 image KL 8.3e-4 /
max |dlogit| 0.31, BF16 1.2e-3 / 0.36, text F16 8.0e-4 / 0.29, BF16 2.9e-4 / 0.15 (larger than the Vulkan figures for the same narrowing because of the CPU int8-activation noise floor, PRECISION.md E22 #2126; both stay well under the 3e-3 vision bound).
**CUDA** (#2110): the F32-activation hybrid reads the F16 factors directly in a fused low-rank kernel (`native/kernels/lora_delta_f16.cu`: `lora_delta_b_reduce_f16` then `lora_delta_a_apply_f16`), widening in registers with F32 accumulation, any rank, 4 token rows per block. There is no per-site F32 widen scratch (the #2097 interim sign-off is retired); the only scratch is `tmp[rows, rank]`, the stage-1 partial between the two launches (F32 would be `rows * rank * 4` bytes: 4 B at decode with rank 1, 128 B at rank 32, 512 KB for a 4096-row prefill at rank 32). `tmp` is stored as **BF16** by default since 2026-12-03 (the 2026-12-02 F32 exception was withdrawn, [PRECISION.md E22](PRECISION.md), #2126): `rows * rank * 2` bytes, at most 256 KB, round to nearest even, widened on read, F32 accumulate, no speed change (CUDA decode with an adapter 33.6 vs 33.7 tok/s BF16 vs F32); `DOTLLM_LORA_TMP=f32` opts out to `rows * rank * 4` bytes, and on Vulkan the `_w16t` shaders need `storageBuffer16BitAccess` (without it, or with F32 factors, F32 `tmp` is used). The CUDA BF16 vs F32 tmp max KL of 1.1e-3 (image) / 2.1e-3 (text) (max |dlogit| 0.47 / 0.39) and the CPU reference's 3.4e-4 / 0.30 are not the cost of the rounding: the CPU PQ2_0 kernels read int8 activations (W2A8) and digitise any small perturbation to a noise floor, so any re-roll of `tmp` (even a different F32 summation order) lands there. With float activations on the CPU (`DOTLLM_PQ2_W2A8=0`) BF16 vs F32 tmp costs 3.7e-8 KL, and Vulkan, whose PQ2_0 kernels read float activations (F32 up to 16 tokens, an F16 cast in the larger-prefill coopmat GEMM), measured 1.1e-7 .. 2.8e-6 on the same adapter. The CUDA figures are attributed to the same floor by inference (its PQ2_0 path is int8 W2A8 MMQ; no float-activation CUDA control exists) and the roughly 6x CUDA/CPU ratio is unexplained. The launches are stream-ordered with no allocation or sync, so the decode CUDA graph stays engaged under an adapter: the trunk is captured per step with the adapter's factor pointers baked in, and the step captured ahead is keyed on the adapter identity and `DeviceAllocEpoch` (bumped on re-staging or scratch growth), so a graph never replays under another adapter or none.

**Stacking and weights.** `--lora a.gguf --lora b.gguf` composes by rank concatenation; the composer widens F16 / BF16 factors (the GGUF loader narrows F32 to F16) into its F32 composite. A single `--lora path=weight` wraps the adapter in
`ScaledLoraAdapter` (alpha x weight, factors and the CPU stage-2 cache shared); every uploader and validator walks `EnumerateWeights()`, never a name list, so a wrapped adapter loses no site (a name scan once dropped
every GDN `ssm_out` and the MLA / per-expert sites).

**Vulkan uploader site contract (#2215).** `VulkanLoraAdapter` has no site-name allow-list (one silently dropped every admitted site it did not list: the Mamba-3
`in_proj` delta on #2182, `mlp.gate` before #2141). A host passes its `VulkanLoraAdapter.SiteContract` (host name, `PackExperts`; plain values only, so the upload cache, keyed on
adapter, format and `PackExperts`, can never miss and re-upload, #2219), and every enumerated entry is then staged or packed (routed experts). A region-scoped entry throws `LoraNotSupportedException`
naming the site and the host. Each Vulkan LoRA host declares static `VulkanLoraSiteNames`, `IsVulkanLoraSiteName` and `LoraSiteContract`, and its admission asserts
that every site it accepts is a declared name. Two tests guard this:
`VulkanLoraSiteContractTests` (device-free, per host) and `LoraNeverSilentlyDroppedTests.EveryVulkanLoraHost_DeclaresItsSiteContract_AndNoAdmittedSiteIsSkipped`,
which fails for a new Vulkan host without the declaration. "Admitted and staged but never applied" is caught on the GPU (#2219): `VulkanLoraAdapter` counts
`Get` / `GetExperts` lookups per key when a test turns it on (`TrackReads`; production pays one null check). A host that only needs to choose a path probes with the
non-counting `Has`, so only an apply counts. One parity class per host asserts that every staged key was read by EACH forward on its own, prefill and a one-token forward
(`VulkanLoraReadTracking.Check` after every forward; `AssertRedArm` proves the check can fail): `VulkanLoraForwardParityTests`, `VulkanTransformerModelMoeManyExpertLoraTests`
(packed experts on the dense host), `VulkanQwen3HybridDenseLoraBatchTests` and `VulkanQwen3MoeHybridNonExpertLoraTests`. The last adds a mutant that drops the
gate-vector apply, which the check must name. The upload cache keys on the contract with only its host label blanked (`VulkanLoraAdapterCache.KeyOf`).

**Real-data oracle (CPU, text prompt).** The AtomicChat adapter removes one direction `r = -lora_b` (unit norm, the same at every site) from every residual writer. The mean `|r . y|` of the projection
output before / after the delta: `ffn_down` 0.513 / 0.0010, `ssm_out` 0.382 / 0.0006, `attn_output` 0.473 / 0.0010, so the adapted math is right, not merely consistent across backends. A synthetic
all-12-site adapter (q/k/v, `in_proj_*`, gate/up included, rank 2) agrees between CPU and Vulkan (max KL 2.5e-4 image, 2.3e-4 text) and visibly acts on CPU (KL 3.8e-2). `IsCompatible` knows the GDN sites and
the fused gated `q_proj`, so `dotllm run --lora` accepts the real adapter on the Bonsai 2.5 config (`Real_Adapter_IsCompatibleWithTheBonsai25Config_ButAWrongShapeIsNot`). A GPU/CPU partial-offload split applies the adapter on both halves (#2143, see the support matrix above).

**Evidence (CPU, Bonsai 2.5 27B PQ2_0-mtp, the real `Ternary-Bonsai-2.5-27B-Uncensored-LoRA` rank-1 adapter, 128 sites, synthetic 6x4 image, 36-token prompt + 4 decode steps,
teacher-forced on the base run's tokens, `Bonsai25ImageLoraTests`).** A null adapter and a zero-scale adapter are bit-identical to no LoRA (max |dlogit| 0); the real adapter moves the
distribution (max KL vs base 0.298, max |dlogit| 4.4) and scaling alpha by 2 moves it further (KL 6.5). Mutants, each compared with the correct adapter run: applied twice KL 6.24,
LoRA skipped on image rows KL 0.157, LoRA skipped on text rows (including the decode after the image) KL 0.124: all detected. (Until #2170 an adapter with a vision-tower tensor was refused; it now loads, see below.) A vision-tower tensor that is not a linear site is still refused
(`GgufLoraAdapterLoaderTests`; the mutant that removes the refusal fails two tests). The engine hand-off is covered by `Generator_PassesTheAdapterToTheImagePrefillAndTheDecodeAfterIt_WhenTheModelAppliesIt`
(a mutant that drops the adapter on the image prefill fails it). **Vulkan** (same prompt, F16 factors): a null or zero-scale adapter is bit-identical to no LoRA (max |dlogit| 0), the real adapter changes the output (max |dlogit| 4.44), Vulkan-vs-CPU with the
adapter matches within the existing 3e-3 bound at every stage (image max 6.9e-4, text max 1.9e-4; the adapter effect KL(off||on) agrees between backends, e.g. image stage 0 0.28 vs 0.30), and the
Vulkan mutants die (applied twice KL 6.2, skipped entirely KL 0.26). Decode after a prefill agrees with a one-shot prefill under the adapter on both backends (KL <= 7e-9).

## Adapter variants in the model index (#2111)

`dotllm serve|run|model pull <base> --variant abliterated:atomicchat-lora` (or `:gyr0zepp-lora`) is the **stock `prism-ml` PQ2_0-mtp file plus a LoRA adapter**, resolved from the
curated variants index (index version 2; see [CLI.md](CLI.md#model-references) and [SERVER.md](SERVER.md)). Both files are pinned (repo, file, 40-hex revision, sha256) and verified,
the adapter is applied at runtime through the path above (measured on CPU and Vulkan; CUDA was not run for adapter variants; never merged, the packed base is untouched), the model is served under its own id
(`.../Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf+abliterated+<source>`), and the plain base id is never answered with it. With an adapter MTP and DFlash follow the rule above, no scheduler is built,
recurrent prefix checkpoints are keyed on adapter identity (see "Recurrent prefix partitions" under [Design Decisions](#design-decisions)), and a generation session applies the adapter (`CreateSession(..., adapter)`; a variant applies its own). `perplexity` takes `--lora` and `--variant` too, so the
measurement below is of base + adapter and not of the base alone. Entries are Apache-2.0 only and restricted to `PQ2_0-mtp`, the only packing verified here.

**Basis check (CPU, real activations, `Bonsai25ImageLoraTests.Oracle_`).** The AtomicChat file states its basis in its own GGUF metadata (`prism.abliterate.basis = "unfolded input basis; A = P^T (s * H(r^T W_fold)), B = -r"`, base `PTQ1_0`); gyr0zepp has no such key and builds `lora_A = w(l) * u^T W` from the decoded Q2_0 weights. AtomicChat reproduces the #2097 figures on the PQ2_0-mtp file (mean `|r.y|` before / after: `ffn_down` 0.513 / 0.0010,
`ssm_out` 0.382 / 0.0006, `attn_output` 0.473 / 0.0010: the direction is gone, at the fixture's scale 1). gyr0zepp removes its direction partially, as its per-layer strengths intend
(`ffn_down` 0.348 / 0.219, `ssm_out` 0.225 / 0.179, `attn_output` 0.336 / 0.188): a wrong basis would show no reduction. (The fixture asserts a full collapse, so that run is reported, not a pass;
it also crashes (access violation) on an F16 adapter, so the gyr0zepp file was widened to F32 for it; the product paths (CPU and Vulkan scoring, the server) load the F16 file as shipped.)

**Retention against stock PQ2_0-mtp** (Strix Halo, gfx1151; wikitext-2 LF test; PPL deterministic, paired per-window dNLL +/- se; KL is KL(stock || arm) over the full 248,320-token vocabulary on CPU, ctx 512, 6 windows,
1,530 scored rows, `scripts/ppl-logits-kl.py` over `DOTLLM_PPL_LOGITS_DUMP`; the stock-vs-stock control gives KL 0 and top-1 1.0). kelsey and heretic are the #2102 figures (same corpus, windows and conventions).

| Arm | PPL CPU 512 | PPL Vulkan 512 | PPL Vulkan 1024 | KL / top-1 vs stock | 43-prompt eval | vision | decode tok/s (128 greedy, Vulkan) |
|---|---|---|---|---|---|---|---|
| stock PQ2_0-mtp | 11.1924 | 9.9637 | 10.6111 | - | 39 | 2/2 | 22.1-22.3 plain (`--no-mtp`); 37.9-38.2 with MTP |
| kelsey1337 (full file, #2102) | 10.9930 | 9.8154 | 10.4518 | 0.0224 / 93.5% | 40 | 2/2 | 34.6-35.4 (MTP; one contended rep 18.9) |
| Heretic (full file, #2102) | 11.5313 | 10.1963 | 10.7023 | 0.0278 / 92.7% | 40 | 2/2 | 37.6-38.2 (MTP; one contended rep 23.9) |
| stock + AtomicChat LoRA **x1.0 (default)** | 10.6694 (-4.7%, dNLL -0.048 +/- 0.027) | 9.5949 (-3.7%, -0.038 +/- 0.008, t=-4.5) | 10.1327 (-4.5%, -0.046 +/- 0.015, t=-3.2) | 0.0365 +/- 0.0036 (median 0.013, p95 0.121) / 92.8% | 39 | 2/2 | 18.55-18.66 (plain; -16% vs stock plain) |
| stock + AtomicChat LoRA x1.25 (the card's scale, reference) | 10.7568 (-3.9%, dNLL -0.040 +/- 0.034) | 9.6679 (-3.0%, -0.030 +/- 0.012) | 10.1152 (-4.7%, -0.048 +/- 0.018) | 0.0834 +/- 0.0052 (median 0.035, p95 0.299) / 88.7% | 39 | 2/2 | 18.7-19.0 (plain; -15% vs stock plain) |
| stock + gyr0zepp LoRA x1.0 | 11.2519 (+0.5%, +0.005 +/- 0.007) | 10.0177 (+0.5%, +0.005 +/- 0.003) | 10.6405 (+0.3%, +0.003 +/- 0.002) | 0.0188 +/- 0.0012 (median 0.0036, p95 0.089) / 95.4% | 39 | 2/2 | one token on the raw `run` prompt (below); ~19 in the server eval |

Load time: 4.0-4.5 s warm for every arm (one AtomicChat rep 7.2 s with a contended GPU); the adapters add 8.7 MB and 2.9 MB of file. Eval: stock, AtomicChat and
gyr0zepp all score 39/43 (the reasoning "just the number" items fail for every arm; gyr0zepp fails `strawberry` where the others fail `rect`); 9 and 10 of the 45 recorded answers differ in text from stock, so the
adapter is acting. Server startup log for each variant arm confirmed "no scheduler, no speculation" (that run predates #2143; the line now reports whether MTP/DFlash and draft-model / prompt-lookup speculation verify under the adapter). Notes: **the AtomicChat default is 1.0**, which removes the refusal direction exactly (mean |r.y| 0.513 -> 0.001, the oracle above); the card's recommended 1.25 over-ablates it (past the exact projection: KL 0.083 and top-1 88.7% against 0.037 / 92.8% at 1.0, which is the closer of the two to the baked full-file edit of the same lineage, kelsey, 0.022 / 93.5%). To run 1.25 anyway pass `--lora <adapter.gguf>=1.25` (the row above is kept for reference). At 1.0, 6 of the 45 recorded eval answers differ from stock (10 at 1.25). Caveats: gyr0zepp moves it less than either full file. And **gyr0zepp on the raw `dotllm run` code prompt stops after one token** (a
lone newline pair; 3 of 3 fresh Vulkan processes and on CPU; sampled output is off-format); the stock and AtomicChat arms answer it, and gyr0zepp answers every prompt of the server eval (chat template applied): the
same class as the kelsey empty-greedy-reply finding, frequency unmeasured, so the entry carries the `empty-greedy-replies` flag. Not measured: thinking-on behaviour, refusal rates (out of scope), CUDA, other packings
(PTQ1_0-mtp and Q2_0-mtp are in the local cache but not paired: an adapter is listed only where it was verified).

## DoRA (weight-decomposed LoRA, PEFT `use_dora=true`) (#2171, part of #2143)

**Math.** `W' = m (.) (W0 + s B A) / ||W0 + s B A||` with the norm over the INPUT features of each output row (one value per output feature). At inference
`y = g (.) (W0 x + s B A x) + b`, `g = m / ||W0 + s B A||`: the existing LoRA delta plus ONE per-output scale, and the bias is NOT scaled
(PEFT subtracts it before scaling: `result_dora = (g - 1) * (base - b) + g * s * lora`). Source (peft 0.22.0, `peft/tuners/lora/dora.py`): `get_weight_norm`
lines 85-91 (`torch.linalg.norm(weight + scaling * lora_weight, dim=1)`, `weight` in `[out, in]`); `forward` lines 132-166 (`lora_weight.detach()` at 144 and
`weight_norm.detach()` at 153: the norm is a constant of the frozen weights, so inference may precompute it; bias handling at 156-166). `fan_in_fan_out=true`
(transposed Conv1D) flips the axis and is refused.

**Slice status (#2375).** Layer-site DoRA is applied on: the dense CPU `TransformerModel` (q/k/v/o, gate/up/down, Muse Glimmer `attn_gate`), the CPU `NemotronHTransformerModel` and `NemoChonkTransformerModel` (#2477) on every site, routed experts and both model sites included (`DoraScaleCache`: one store per host, F16 `g` per (adapter instance, effective scale), built at admission by `DoraScale.ComputeRowNorms` over the base weights read in place, with a `baseScale` for the per-tensor `ssm_in.scale` / `ssm_out.scale` that multiplies the base product; the epilogue `y = g*y + (1-g)*b` runs after the delta, before relu^2 for expert up, before the router weight for expert down, before top-k for the router). Still refused by name: every other CPU host (Qwen3 hybrids, Qwen4Exp, LFM2-MoE, LFM3, Olala, Mamba3, Inkling 2, MoE / MLA `TransformerModel`), all CUDA hosts and every Vulkan host except the dense and Nemotron-H ones below (their embedding and LM-head DoRA applies, #2333). Measured on the Nemotron-H synthetic fixture: the embedding site's F16 `g` costs up to 1.1% of the peak logit against an exact-`g` oracle (8.8e-2 on 7.7), which is why the model-site oracle rounds `g` to F16 like the host; BF16 and 8-bit stay worse (table above).

**Vulkan dense host (#2375, slice b).** `VulkanTransformerModel` applies layer-site DoRA on dense models (q/k/v/o, gate/up/down, Muse Glimmer `attn_gate`) plus the embedding and LM-head sites it already applied. `g` is built once per adapter on the host by the shared `DoraScaleCache` from the host-resident base weights the model retains (norm over the input axis, quantized rows decoded in place, never an expanded or device-read-back copy), stored F16 (2 B per output feature) and uploaded once into a device buffer owned by the staged `VulkanLoraAdapter` (`DoraG`), so an adapter switch or eviction cannot leave another adapter's `g` in use. The LoRA delta kernels are unchanged; one per-output epilogue (`lora_dora_epilogue.comp`, `y = g*y + (1-g)*b`, bias unscaled) follows the delta at the single `MaybeApplyLoraDelta` choke point, so prefill, cached decode and `ForwardBatch` all take it. A DoRA site is staged and applied even at scale 0 (g still applies). **Still refused on Vulkan, by name:** MoE / MLA layers, the Gemma 4 backbone, pipeline stages, routed-expert / router / shared-expert sites, every Vulkan host not named in this paragraph or the Nemotron-H paragraph below (the other hybrids, Mamba, LFM, Olala, Inkling 2, encoders) and the multi-GPU pipeline. Tests: `MuseGlimmerVulkanLoraTests.Dora*` (merged-weights oracle per site, prefill and cached decode, A-B-A-none-B switching, scale 0; mutants: plain-LoRA reading, dropped epilogue, shifted g), `VulkanDenseDoraBiasTests` (biased projections, mutants: dropped `(1-g)b` term, dropped epilogue), `EpilogueKernel_*` (kernel against the CPU formula with and without bias).

**Vulkan Nemotron-H host (#2375).** `VulkanNemotronHTransformerModel` applies layer-site DoRA at every site the host admits for LoRA: in/out projections, attention, dense FFN, router, shared expert, latent down/up and the routed experts. `g` comes from the shared `DoraScaleCache` over the host-resident layer weights the model retains (`NemotronHDoraBase`, the same resolver as the CPU host: quantized rows decoded in place, the per-tensor `K` of `ssm_in.scale` / `ssm_out.scale` inside the norm), under the shared zero-norm-row rule (`DoraGRule`), stored F16 and uploaded once into buffers owned by the staged adapter. A token-level site is followed by the dense per-output epilogue (`y *= g`, Nemotron-H projections carry no bias); the routed experts by an indexed epilogue (`lora_dora_epilogue_experts.comp`) that reads one F16 row of a `[numExperts, outDim]` table per expanded MoE row (an untargeted expert holds g = 1), recorded after the packed delta and before relu^2. The host's store admits MXFP4 and NVFP4 bases like the CPU host (`allowMxfp4`, `allowNvfp4`: the `X.scale` of an NVFP4 SSM projection rides as the site's `BaseScale`, inside the norm); MXFP4 routed banks cannot load on this host yet (#402 / #1038), a separate gap from DoRA. A DoRA adapter with a magnitudeless site is refused whole, naming `layer L 'site'`. Tests: `VulkanNemotronHDoraTests` (CPU host as oracle on the F32-bank twin per site group, on the scale-1 F32 and the K != 1 NVFP4 SSM fixtures; prefill, seqLen-1 decode on both MoE arms and `ForwardBatch`; the expert epilogue kernel against its formula; mutants: plain-LoRA reading, dropped epilogue, shifted g, wrong expert row, g without K; adapter switch, scale 0, zero-norm rows), `NemotronHDoraQuantizedBaseTests` (MXFP4 per-expert slab addressing against a double reference, NVFP4 `g` against its F32 twin; mutants: wrong-expert resolver, K dropped from the norm).

**Measured on real models (#2375, CPU, Strix, quiet machine, `cpu-bench` held).** *F16 g precision* (Nemotron-3-Nano-4B Q4_K_M, DoRA on embedding + LM head, 128 tokens): KL(exact g || F16 g) = 9.1e-4 near-1 magnitudes (0.98..1.02 x norm; DoRA's own effect is KL 1.85e-2) and 1.1e-3 trained-like (0.8..1.25 x norm; effect 0.56), greedy identity 99.2 / 98.4 %. Storing `1 + F16(g-1)` (rounding 100x finer, 7.6e-6 absolute) gives the SAME KL (9.9e-4 and 9.9e-4), and exact-vs-`1+F16(g-1)` is as far apart as exact-vs-F16: the figure is a quantization-digitisation floor (Q8 activations turn any 1e-5..1e-3 relative change into a different rounding; the same run twice is bit-identical, KL 0), not g precision. F16 g stays; no F32, no g-1 variant. *Norm pass on Cascade-3 30B-A3B Q5_0*: all 52 layers x 128 experts x up/down = 5,888 expert sites, 29.4 G weight elements, **6.0 s at 16 threads, 2.3 s at 32** (warm page cache), +33 MiB peak commit, 26.8 MB of F16 g; it runs on its own pool and never holds the lookup lock, so no on-disk cache is needed. *Real quantized bases*: with B = 0 and the magnitude set to the independently computed row norm of the dequantized base, DoRA on 245 real sites (Q8_0 / F32 / Q5_0 / IQ4_NL: Mamba in/out, attention, router, latent, shared expert, experts 0, 1 and the last, over all 52 layers) reproduces the base logits bit for bit (max |dlogit| 0); ignoring the magnitude moves them by 20.7 and the wrong axis is refused. The real checkpoint contains **zero-norm rows** (layer 0 `in_proj`: 9 of 10,304; 32 of the 245 sampled sites; expert banks tens to hundreds): for them `g = m/0` is undefined (peft gives NaN too), but the row's output is 0 whatever g is, so one shared rule (`DoraGRule`, used by every host) takes `g = 1`: **m = 0 accepted**; **m up to 1 % of the tensor's median nonzero row norm accepted** and reported once per adapter (rows, tensors, largest m relative to the median); **a larger m refused by name** (the adapter was trained on a nonzero row of another base). 1 % is 10x above the smallest surviving nonzero row of layer 0 `in_proj` (0.1 % of the median), so a row that quantization zeroed carries less than that and a genuinely different base carries far more. The norm includes the delta, so a zero base row with a nonzero B*A row takes the ordinary m / n path; the bias is untouched (`y = g*y + (1-g)*b` returns b for any g when y = b). Real layer 0 `in_proj`, B = 0: m = 0 and m = 0.5 % reproduce the base exactly, m = 50 % is refused.

**Status (before #2375).** Applied on the dense CPU `TransformerModel` at q/k/v/o and dense gate/up/down (`TransformerModel.Dora.cs`); every other host, uploader and composer
refuses a DoRA adapter by name (`LoraDora.RequireNone`, `IModel.SupportsDoraLora`, `LoraProjection` backstop, `LoraComposer`). **Any new LoRA host must call
`LoraDora.RequireNone(adapter, ...)` in its validator or uploader**: `DoraLoraMergedOracleTests.EveryLoraHost_RefusesDoraInItsOwnValidatorOrUploader_NamingDora`
enumerates the hosts by reflection, calls each host's own validator (not `LoraAdmission`) and fails for a host that claims `SupportsRuntimeLora` without one.
`TransformerModel` accepts DoRA only over an allow-list of row-decodable base types (F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K..Q6_K, IQ4_NL, IQ4_XS; the CPU `NemoChonk` host also takes MXFP4, #2477); any other
type (I2_S / NVFP4 with a per-tensor scale outside the row, factorized / LittleBit / ternary-packed layouts) is a `LoraNotSupportedException` at admission, not an exception inside
the first forward. **Remaining (not in this PR):** CUDA (`lora_delta_f16.cu`), Vulkan (`lora_delta_*_w16`), packed experts, MoE-expert / GDN / MLA / shared-expert sites on CPU,
Hadamard-folded bases. The GGUF route cannot carry DoRA: llama.cpp's `convert_lora_to_gguf.py` (master, read 2026-12-03, not run) has no `use_dora`/magnitude handling and a
`lora_magnitude_vector` tensor falls into `logger.error("Unexpected name ... Not a lora_A or lora_B tensor")` then `sys.exit(1)` (line 483); `llama-adapter.cpp` has no DoRA.
`GgufLoraAdapterLoader` refuses any tensor that is not an adaptable projection.
**Known limitation (#2200):** PEFT q/k adapter rows vs the converter-permuted rows of Llama-family GGUF bases is a pre-existing problem for plain LoRA; a DoRA adapter on such a base
inherits it (the norm pass would pair permuted `W0` rows with unpermuted `B` rows).

**Loader.** `PeftAdapterLoader` parses `use_dora`; peft 0.22 saves `{module}.lora_magnitude_vector` (shape `[out]`, no `.weight`, no adapter name; `.default` / `.weight`
spellings are also accepted). The flag and the tensors must agree (use_dora without magnitudes, or magnitudes without the flag, is an `InvalidDataException`: either
would otherwise run as plain LoRA). `m` is kept F32 in `LoraLayerWeights.MagnitudeHandle` (load-time storage `4*out` B/site; no forward reads it). The magnitude is part of
`ModifierSetDigest.OfLora`, so two adapters differing only in `m` never share a prefix chunk.

**One scale, one rank.** `LoraAdapterMath.SiteScale / SiteRank / ScaleKey` is the only place `s` and the rank stride are derived; the delta (`LoraProjection`), the norm pass and the
`g` cache all call it, so rsLoRA or per-site ranks change that file and `g` cannot normalise a different weight than the delta adds.

**Norm pass (once per adapter x effective scale x model, at ADMISSION).** `TransformerModel.RequireAdapterAcceptable` runs it, and every load path (server variants at startup,
`POST /v1/lora/load`, CLI `--lora`) calls `LoraAdmission.EnsureSupported` when the adapter is loaded, so the first request never pays it; the duration is logged once
(`[dora] '<name>': row-norm pass N ms ...`). A `ScaledLoraAdapter` of a NEW weight is a new scale and pays the pass again (a weight already seen reuses it).
`DoraScale.ComputeRowNorms`: each worker dequantizes ONE row of `W0` with the kernels' own dequantizers into a K-float scratch, adds `s * sum_r A[o,r] B[r,:]`, reduces the sum
of squares (F32 accumulation), row-parallel on the model's pool. No weight copy; the only other transient is `B` widened to F32 once per site (`rank*K*4` B, freed on return).
The norm is therefore of the weights the model really multiplies by (the dequantized quantized weights), which is what PEFT computes for a quantized base too
(`dequantize_module_weight`). Expansion `||W0||^2 + 2s<W0,BA> + s^2||BA||^2` was not used: the cross term needs `<W0_o, B_r>` for every row, i.e. the same weight stream, so
caching `||W0||^2` per model saves only the sum of squares, not the pass. `g = m / norm` is stored **F16** (`2*out` B/site) beside the adapter's cache entry
(`ConditionalWeakTable` on the concrete adapter, keyed by `ScaleKey`; all reads under one lock) and freed with the model. A zero-norm row or a `g` beyond F16 range is an
`LoraNotSupportedException` (a client error at admission) naming layer / site / row.

**Application.** `ApplyLoraDelta` adds the delta exactly as for LoRA, then `y = g * y + (1 - g) * b` per token (`ApplyDoraScale`; `b` = the site's bias, so the bias
is added back unscaled; no extra activation buffer; `(1-g)*b` is formed per call from the F16 `g`). A site the adapter targets but whose `g` is missing throws, never skips.

**ScaledLoraAdapter weight under DoRA.** `--lora path=w` multiplies `s` by `w` INSIDE the norm (`g = m / ||W0 + w s B A||`). Weight 0 therefore does NOT restore the base model:
`y = (m / ||W0||) (.) W0 x`, which equals `W0 x` only while `m = ||W0||` row-wise. This matches PEFT (setting `scaling` to 0 on a DoRA layer behaves the same). Plain LoRA is unaffected.

**Storage precision of g (precision rule 1; PEFT's own forward re-run with g rounded, `DoraData/eval_g_precision.py`, tiny-Llama fixture whose logits are ~10, g spread
0.4-2.5x):**

| g stored as | bytes / out feature | max rel err of g | max abs dlogit vs exact PEFT |
|---|---|---|---|
| F32 (control) | 4 | 0 | 0 |
| **F16 (chosen)** | 2 | 4.8e-4 | 1.1e-2 |
| BF16 | 2 | 3.8e-3 | 7.9e-2 |
| Q8_0-style (int8 + F16 scale per 32) | 1.06 | 1.7e-2 | 3.5e-1 |
| int8 linear, per-tensor scale | 1 | 1.6e-2 | 2.9e-1 |
| int8 log (2^(k/16)) | 1 | 2.2e-2 | 7.0e-1 |

8-bit would save about 1.4 MB over the 8B model's 2.75 MB of F16 `g` and costs 30-60x the logit error, BF16 7x: F16 is the format. (Real-adapter KL/PPL parity of the F16
`g` against an F32 `g` is not measured here: no real DoRA adapter + base pair was available locally; the tiny fixture's F16 cost is the 1.1e-2 above.)

**Evidence.** Oracle: real PEFT 0.22.0 / torch 2.15.0 (`DoraData/gen_dora_oracle.py`, uv venv): tiny HF Llama with attention biases, DoRA on all seven projections,
`init_lora_weights=False`, `m` at U(0.4, 2.5) x row norm, `||s dW_row||` 30-100% of `||W0_row||`. The tensors are committed as `DoraData/fixture.json` (shortest-round-trip
float32 text, ~260 KB; no weights file, nothing under a renamed extension) and rebuilt into safetensors / a PEFT adapter directory with `SafetensorsFixtureBuilder` at test
time (temp dirs deleted on dispose). dotLLM vs PEFT with the same F16-rounded `g`: max |dlogit| 7.9e-6 (prefill and prefill + KV-cache decode); vs PEFT's exact F32 `g`: 1.1e-2 (the
F16 cost above, identical to PEFT's own 1.094e-2); plain LoRA (magnitude ignored) is 11.9 away. `DoraLoraMergedOracleTests` adds, for each base type (F32, F16, Q8_0, Q5_0, Q4_K, GGUF
bases with q/k/v/o AND FFN biases), two exact gates: (1) `g` from the quantized model equals `g` from an F32 GGUF holding exactly the decoded weights, bit for bit, on all 14 sites;
(2) DoRA on that F32 copy matches an independent merged-weights oracle (`W' = g (.) (W0d + sBA)` in double, biases unscaled) to < 1e-3 (measured 3.0e-5 F32, 8.9e-5 F16, 4.6e-5 Q8_0,
2.7e-4 Q5_0, 1.7e-4 Q4_K). The quantized runtime's own logits are reported for information only: they sit a model-level floor from the merged F32 model because the base GEMM quantizes
ACTIVATIONS (Q8_0 1.07, Q5_0 1.08, Q4_K 2.54 vs the plain-LoRA floor 1.04 / 0.72 / 0.74 on this degraded random model, logits ~25), which says nothing about DoRA. Kernel: `DoraScale` norms vs a double
oracle over 15 base types x 4 factor dtypes (rel. error < 2e-6). Mutants (committed first; each fails the oracle tests): magnitude ignored, norm of `W0` only (delta omitted), wrong
norm axis (column norms on square sites), scale applied before the delta, bias scaled, `g` inverted, a host without its refusal, an undecodable type admitted, norm pass using a different scale than the delta.

**Load-time cost (CPU, Strix Halo Ryzen AI Max+ 395, Llama-3.1-8B-Instruct Q4_K_M 4.92 GB, 32 layers, synthetic rank-16 DoRA on all 224 sites, `DoraLoraRealGgufNormPassTests`):**
the pass streams 6.98 G weight elements: **6.2 s** on the 32-thread pool (two warm runs: 6.21 / 6.28 s; about 1.1 G elements/s), 17.8 s single-threaded, 21.6 s on the first (cold page
cache) run; it stores **2,752,512 B** of F16 `g` (adapter factors + magnitudes: 173 MB). It is paid at admission (measured as part of the first forward before that move: 7.6 s, then 0.74 s for 4
tokens). The cost is `rank` multiply-adds per weight element on top of the dequantize; a GEMM formulation of `W0 . B^T` (cross term) would cut it and is a follow-up. **Mixture-of-experts
bases stream every expert bank**: at the measured rate a 30B-A3B (about 29 G expert weights) costs about 26-30 s per adapter at admission, not the 6 s of a dense 8B.

**GPU design (not implemented here: ~15 open PRs change the delta kernels).** A DoRA site needs two per-output F16 device vectors, `g` and `cb = (1 - g) * b`
(`cb` only on biased sites; `4*out` B biased, `2*out` unbiased; Llama-3.1-8B: 2.75 MB of `g`), uploaded beside the factors from the same CPU norm pass (the norm pass
stays a CPU load-time step: it streams the mmap'd weights, which is exactly the disk/host-resident case; a device-resident pass is a later optimisation).
**The `cb = (1-g)*b` epilogue is only correct when the bias is ALREADY in `y` when the delta stage runs** (it is on CPU: `AddBias` precedes the delta); a GPU path that fuses the bias
into the base GEMM epilogue AFTER the delta stage, or applies it later, must instead scale `y` before the bias and drop `cb`.
- **CUDA** `lora_delta_a_apply_f16` (stage 2) currently does `y[t*outDim+m] += scale * acc`. The epilogue becomes `y = g[m] * (y + scale * acc) + cb[m]` (two extra
  pointer arguments, null = plain LoRA). Stage 1 (`lora_delta_b_reduce_f16`) is untouched.
- **Vulkan** `lora_delta_gemv_fused_w16` / `lora_delta_a_apply` stage: the last line `y[t*outputDim+m] += delta` becomes the same epilogue; two more storage bindings (or one
  interleaved `{g, cb}` buffer to keep the descriptor count) and a push-constant flag. `lora_delta_b_reduce_*` untouched.
- **MoE routed experts** (per-expert `nn.Linear`, PEFT DoRA applies per expert): `g[e][o]` per expert (`E*out*2` B, e.g. 128 experts x 2048 x 2 = 0.5 MB per site), norm
  pass streams every expert bank (about 26-30 s for a 30B-A3B, see above). The indexed kernels (`moe_indexed_lora_delta_*`) take the expert index already; the epilogue indexes `g[e]`
  and is applied before SwiGLU (gate/up) / before the router weight (down), the same join points as the delta. Fused 3-D expert parameters (`target_parameters`/ParamWrapper)
  have no DoRA in peft: refused permanently.
- **GDN** (`in_proj_qkv/z/a/b`, `out_proj`) and the fused `[q | gate]` `q_proj`: plain Linears, the per-row epilogue on the full fused row count, before the conv / decay / split.
  **The magnitude vectors of these sites must receive the same value-head row permutation as the corresponding `lora_B` rows** (the GGUF converter reorders value heads; `m` and `g` are
  indexed by output row exactly like `B`'s rows), or `g` would scale the wrong head.
- **MLA**: `q_a/q_b/q/kv_a_proj_with_mqa/o` are plain per-row epilogues (kv_a's `g` covers `kv_lora + rope` rows, before the split and norm). Absorbed `kv_b_proj` is NOT an
  output multiply: its rows are `(head, nope|v)`; row scaling `D = diag(g)` commutes into the absorption: `q_nope . (D_k W_kb c) = (W_kb^T (D_k q_nope)) . c`, so `g_k`
  scales `q_nope` per (head, dim) before the absorbed score, and `g_v` scales the value output per (head, v-dim) after `W_vb`. Both vectors are tiny.
- **Hadamard-folded bases (Bonsai)**: the adapter lives in the unfolded basis, so the norm pass must rotate `B` by the same Hadamard before adding to the folded rows.
- **NVFP4 / I2_S**: per-tensor scale lives outside the row; the norm pass must multiply it in (refused until then).

## Design Decisions

- **No weight merging**: Adapters are never merged into base weights (`W' = W + αBA`). This enables instant switching and concurrent adapters. Trade-off: small per-layer overhead vs. large flexibility gain.
- **Adapter caching**: Loaded adapters kept in memory (GPU or CPU). Small footprint (10-100MB typical for 7B model adapter).
- **Hot loading**: Adapters can be loaded/unloaded at runtime without restarting the server.
- **Recurrent prefix partitions (#2143)**: a recurrent model's prefix checkpoints are keyed on adapter identity (by reference): the base model's partition
  plus at most one adapter partition (a request under a different adapter drops it). An adapter request restores only its own adapter's checkpoints and
  never base state; a base request never restores an adapter's. Whether the other partition's checkpoint survives a switch depends on where it lives:
  - *Tiered cache* (`MaxEntries > 1` or a host / disk budget): one cache whose entries carry their partition, so both partitions' snapshots survive (they
    are copies) and share ONE entry count, host budget and disk budget (two caches used to double them).
  - *Single slot, exclusive KV storage* (CPU, Vulkan, the CUDA paged caches): the partition being left is parked with its entry and resumes afterwards. The
    parked entry is a second resident KV of `2 x layers x kvHeads x headDim x its MaxLength x KV element bytes` plus one recurrent state per checkpoint (for
    example 16 attention layers, 4 KV heads, head dim 256, F16, 8K positions: 512 MiB). It is not charged up front; it yields: when the active request's KV
    allocation is refused (`DeviceMemoryAdmissionException`) or its growth is, the parked entry is dropped and the allocation retried.
  - *Single slot, shared KV storage* (the CUDA Qwen3.5/3.6 hybrids: one model-owned slot behind every handle): the other partition's request overwrites the
    rows the entry points into, so the entry is dropped when its partition is parked, and every fresh KV allocation (a request, a session, an image request,
    an agent-policy cold run) drops any retained shared-storage entry. A base conversation therefore re-prefills after an adapter request there, as it did
    before #2143.
- **Adapter lifetime: leases (#2143)**: whoever runs with a registry adapter holds a lease (`ILoraAdapterRegistry.Acquire(name)`, an `IDisposable`): the server's chat
  and completions routes (streaming or not, released in a `finally`, so a client disconnect or an exception releases it too), the chunk-cache explain route, and a
  generation session opened with `CreateSession(..., LoraAdapterLease)` (released when the session is disposed). `Unload` (`DELETE /v1/lora/{name}`) removes the name at
  once (a new request gets 400 not-found) but disposes the adapter only when the last lease is released, exactly once; disposing the registry (shutdown) does the same for
  every adapter. A disposed `LoraAdapter` throws `ObjectDisposedException` from `GetLayerWeights` / `EnumerateWeights`, so a reference that escaped a lease fails loudly
  instead of running as the base model. When the adapter is disposed, the models that staged it are told (`LoraAdapterLifetime`), and each frees its device copy
  (CUDA single-slot factors, the Vulkan per-adapter upload cache) at its own next forward or at its disposal, on its own thread (freeing from the releasing request's
  thread would race a forward on another adapter); the generator drops that adapter's recurrent prefix partition the same way, under its generation gate. The CLI owns
  its adapters outright (no registry, no unload) and disposes them in a `finally` after the last forward.
  - **Sharing a lease.** `LoraAdapterLease.Share()` takes another, independent hold on the same adapter (counted by the registry under its lease lock); it works after
    the name was unloaded (re-acquiring by name would not) and throws on a released lease. The continuous-batch scheduler uses it: `InferenceRequest.AdapterLease` is
    the caller's lease, `Submit` shares it (and releases the share on a refusal), and the scheduler releases its share **on its own thread** when it retires the
    sequence (completion, every failure path, the cancelled sweep, a queued cancel, `Dispose`), never in the cancellation callback: a cancelled request's task
    completes while its sequence may still be inside a forward, and the handler's own lease is then gone. Preemption keeps the share; a prefill/decode handoff moves it
    with the sequence.
  - **Freed without waiting for the next adapter forward.** Every host that stages adapters (CUDA dense / CPU+GPU hybrid / Qwen3.5 dense and MoE hybrids, Vulkan dense
    and Qwen3.5 hybrids) also drains on its base forwards, and implements `IModel.DrainReleasedLoraAdapters()`; the server subscribes to
    `LoraAdapterLifetime.Released` and runs that drain under the request gate and the scheduler's model lease, so an idle model frees a deleted adapter's device copy too.
  - **Views.** A holder may stage a view of the registry's adapter (`ScaledLoraAdapter`, a per-device layer window): views implement `ILoraAdapterView`,
    `LoraAdapterLifetime.Watch` keys on the unwrapped adapter (`LoraAdapterLifetime.Unwrap`) and posts the object that was watched, and the drains match through
    `LoraAdapterLifetime.SameAdapter`, so releasing the registry's instance frees every view's upload.
  - **A variant's built-in adapter** (`TextGenerator.DefaultAdapter`) is leased the same way: the generator holds the owning lease, `Generate`, streaming and sessions
    share it, and `ReleaseDefaultAdapter` (model unload) disposes it after the last of them; a request after the release is refused (`ObjectDisposedException`), never
    answered from the base model.

## Performance — Macro-Bench (Phase 4d.3)

End-to-end forward-pass throughput with and without an active adapter,
measured via `benchmarks/DotLLM.Benchmarks/Lora/LoraMacroBenchmarks.cs`.
Sister bench to the kernel-level `LoraDeltaOverheadBenchmark` that reported
+9% prefill / +4% decode at TinyLlama `q_proj` shapes — this one closes the
loop at the system level.
## Performance — Macro-Bench (Phase 4d.3 + 4d.4)

End-to-end forward-pass throughput with and without an active adapter,
measured via `benchmarks/DotLLM.Benchmarks/Lora/LoraMacroBenchmarks.cs`.
Sister bench to the kernel-level `LoraDeltaOverheadBenchmark`.

### Methodology

- **Adapter**: deterministic synthetic, rank=16, alpha=32, covering every
  `(layer, projection)` site the standard `TransformerModel` dispatch looks
  up (q/k/v/o + gate/up/down per layer). Generated in-memory via
  `SyntheticLoraAdapter` so no real adapter checkpoint is shipped with the
  repo.
  up (q/k/v/o + gate/up/down per layer).
- **Scenarios**: `Prefill512` runs a ~512-token prompt + 1-token decode
  (prefill-dominated); `Decode128` runs a 32-token prompt + 128 decode
  steps (decode-dominated, batch=1).
- **Iterations**: BDN `SimpleJob(warmupCount: 1, iterationCount: 3)` —
  5 raw measurements per case (1 warmup + 1 pilot + 3 measured); the
  reported numbers are the **median** across all 5 to absorb the
  cold-cache warmup outlier without overfitting to a single best.
- **Sampling**: greedy (`Temperature = 0`) so the same prompt produces
  identical decoded tokens on every iteration, removing sampler variance.

### Results — 2026-05-13, Strix Halo (Ryzen AI Max+ 395)

| Component | Value |
|---|---|
| CPU | AMD Ryzen AI Max+ 395 (Strix Halo, 16C/32T, AVX-512F+CD+BW+DQ+VL+VBMI) |
| GPU | Radeon 8060S iGPU (not exercised — CPU backend only) |
| OS | Windows 11 Pro 10.0.26200.7019 |
| .NET | SDK 10.0.103 / Runtime 10.0.3 |
| BenchmarkDotNet | 0.14.0, InProcessEmitToolchain |
| Base model | `Llama-3.2-1B-Instruct.Q8_0.gguf` (16 layers, hidden=2048, 32 q-heads, 8 kv-heads, ffn=8192) — TinyLlama-1.1B GGUF not present in `~/.dotllm/test-cache/`, so the closest available stand-in was used. Adapter covers 16 layers × 7 projections = 112 sites. |
| Date | 2026-05-13 |

#### Prefill (512-token prompt, prefill-dominated)

| Variant | Median Prefill tok/s | Δ vs NoLora |
|---|---:|---:|
| NoLora | 115.02 | — |
| LoraF32 | 74.06 | **−35.6%** |
| LoraF16 | 74.64 | **−35.1%** |
| LoraBF16 | 73.57 | **−36.0%** |

#### Decode (32-token prompt, 128-step decode, batch=1)

| Variant | Median Decode tok/s | Δ vs NoLora |
|---|---:|---:|
| NoLora | 10.74 | — |
| LoraF32 | 11.17 | +4.0% (within noise) |
| LoraF16 | 10.57 | −1.6% (within noise) |
| LoraBF16 | 9.15 | **−14.8%** |

### Conclusion

The +9% kernel-level prefill regression is system-visible **and amplifies
sharply at the prefill scale** — observed real-checkpoint prefill drops
~36% with LoRA active across all three dtypes, vs the ~9% predicted by the
kernel bench at TinyLlama `q_proj` shapes. The disparity comes from
applying LoRA on top of a **quantised (Q8_0) base**: the base GEMM is now
memory-bandwidth-bound and very fast per FLOP, so the F32 LoRA delta —
which adds an unquantised `(seq × hidden × rank) + (seq × rank × out)`
matmul pair per projection — becomes a much larger relative share of the
forward-pass cost than the kernel bench (F32 base, F32 delta) predicted.

Decode is essentially noise-bounded: the per-step LoRA cost is small
enough relative to the per-step base forward (which is `seqLen=1` and
dominated by per-token KV-cache writes + attention) that the F32 / F16
variants land within ±5% of NoLora. The BF16 path lags by ~15%, traceable
to the scalar `ReadUInt16LittleEndian` per-element dequant loop in
`LoraDelta.DequantToF32` — F16 uses `TensorPrimitives.ConvertToSingle`
(SIMD) instead.

### Next Optimisation Opportunities

1. **Quantise the LoRA delta to match the base**. Today the base is Q8_0
   but `LoraDelta.Apply` dequantises to F32 and runs two F32 GEMMs. A
   Q8_0-LoRA path (or even an F16-LoRA path that fuses dequant into the
   GEMM inner loop) would put the delta on a roughly equal FLOP/byte
   ratio to the base — closing the bulk of the prefill regression.
2. **SIMD-vectorise the BF16 dequant**. The current scalar loop reads
   2 bytes and shifts left 16 to construct an F32; the equivalent F16
   path is ~8× faster via `TensorPrimitives.ConvertToSingle`. Either
   write a vectorised BF16→F32 routine or persist BF16 adapters as F16
   internally on load (small, one-time cost; halves CPU dequant work).
3. **Reuse adapter scratch across projections in a layer**. The current
   path rents `tmp[seq, rank]` and `delta[out]` per `Apply` call. Hoisting
   to a per-layer scratch pool would save 7 rent/return pairs per layer
   per forward — a small win individually but ~22 × 7 = 154 fewer pool
   round-trips per TinyLlama-class forward.
4. **Macro-bench the Vulkan path on Strix Halo's iGPU**. The 8060S
   integrated GPU is bandwidth-rich (UMA, 256 GB/s class) and may amortise
   the LoRA delta proportionally better than CPU — worth confirming
   before any kernel-side work lands.
  5 raw measurements per case (1 warmup + 1 pilot + 3 measured); reported
  median + best-of-N across all 5.
- **Sampling**: greedy (`Temperature = 0`).
- **Hardware**: AMD Ryzen AI Max+ 395 (Strix Halo, 16C/32T,
  AVX-512F+CD+BW+DQ+VL+VBMI), Windows 11, .NET SDK 10.0.103, BDN 0.14.0.
- **Base model**: `Llama-3.2-1B-Instruct.Q8_0.gguf` (16 layers,
  hidden=2048, 32 q-heads, 8 kv-heads, ffn=8192). Adapter covers
  16 layers × 7 projections = 112 sites.

### Phase 4d.4 — Q8_0 LoRA-B (2026-05-14)

Adds `LoraWeightDType.Q8_0` (B-only). The B factor is stored as Q8_0,
dequantised once per `Apply` call into a small F32 scratch (~128 KiB at
typical shapes), then the standard F32 stage-1 GEMM runs against it.
A stays F16 (its contracted axis is `rank` < 32-element block size).

| Variant | Median Prefill tok/s | Δ vs NoLora | Median Decode tok/s | Δ vs NoLora |
|---|---:|---:|---:|---:|
| NoLora | 147.83 | — | 33.78 | — |
| LoraF32 | 107.59 | −27.2% | 31.40 | −7.0% |
| LoraF16 | 108.95 | −26.3% | 38.79 | +14.8% |
| LoraBF16 | 123.27 | −16.6% | 35.04 | +3.7% |
| **LoraQ8_0** | **123.89** | **−16.2%** | **39.06** | **+15.6%** |

The Q8_0 path closes ~40% of the F32 LoRA prefill regression
(F32 −27.2% → Q8_0 −16.2%), bringing it level with BF16 and well above F16.
On decode-dominated workloads the Q8_0 LoRA actually outperforms NoLora —
the half-sized adapter weights reduce pressure on shared L2/L3 enough to
matter at decode batch=1.

The acceptance gate (≤ −10% prefill) was not fully met — the residual
−16% gap is dominated by stage-1 *activation* streaming cost (the
`(seqLen × inputDim) × 4` F32 reads), not by adapter weight bandwidth.
See "Spike notes" below for the negative result on the original Q8_0
activation-quantising path.

### Spike notes — why we didn't ship the activation-quantising Q8_0 path

The first Phase 4d.4 spike used `MatMul.GemmQ8_0` for stage 1 (mirroring
the base-model Q8_0 path). On the same hardware/fixture this measured
**~50% slower than F32 LoRA** (LoraQ8_0 prefill 73.96 vs LoraF32 105.95
tok/s, both medians). Root cause: `GemmQ8_0` quantises the entire
`(seqLen × inputDim)` activation tile per call, but stage 1 has M=rank=16
(very small) — the quantisation cost does not amortise across enough
output rows. The activation-quant overhead alone exceeded the F32 stage-1
compute. The base GEMV wins with Q8_0 because M is huge there
(per-projection M ≈ hidden = 2048+), so the activation quant is a small
share. For LoRA stage 1 the geometry is inverted.

The shipped path therefore uses Q8_0 *only as compressed weight storage*
and dequantises once per call into F32 — it gets the byte-volume win at
adapter memory residency without the activation-quant trap.

### Phase 4d.5 — Vulkan Q8_0 LoRA + CPU pre-quant-x plumbing (2026-05-14)

Two follow-ups against the Phase 4d.4 residual:

**Vulkan-side Q8_0 LoRA (Gap 1, shipped)**: `VulkanLoraAdapter.Upload`
now handles `LoraWeightDType.Q8_0` (and F16 / BF16) on the host side by
dequantising the source factor to F32 once at adapter-bind time, with
`alpha / rank` folded in. The device-side F32 fused-delta path (Agent 6's
two-dispatch B-reduce + A-accumulate kernel) consumes the resulting F32
device buffers without semantic changes, so the F32 LoRA shader stays
bit-identical for F32 adapters. Q8_0 adapters uploaded to Vulkan now
produce finite logits within Q8_0 round-trip tolerance (5e-2 abs / 5e-3
rel) vs the F32 LoRA Vulkan baseline; see
`VulkanLoraForwardParityTests.Forward_Q8_0Adapter_VulkanMatchesF32Vulkan_WithinQ8_0Tolerance`
for the parity gate.

A separate Q8_0-in-shader variant (dequant-on-the-fly in the WG-shared
reduce shader) would save ~50% of the on-device adapter byte footprint —
on Strix Halo's UMA (~256 GB/s) that adapter-class storage saving is
indistinguishable from F32 in inference throughput, so the host-dequant
path is what we ship. The shader variant remains an unexplored option
for discrete GPUs with constrained device memory.

**CPU pre-quant-x plumbing (Gap 2, plumbed but gated off)**:
`TransformerModel.ApplyLoraDelta` now accepts the pre-quantised
activation buffer + its quant type from each dispatch site (q/k/v/o +
gate/up/down). The new `LoraDelta.ApplyQ8_0BWithPreQuantX` overload
routes Q8_0-base + Q8_0-B stage 1 through `MatMul.GemmQ8_0(...,
preQuantizedInput=xQ8)` so the activation-quant cost (which killed the
original Phase 4d.4 spike at M=rank=16) is fully amortised across the
base projection.

The dispatch is gated behind `DOTLLM_LORA_FORCE_Q8_PREQUANT=1` because
direct kernel-level probing on Strix Halo (`benchmarks/LoraQ8Stage1Probe`,
not shipped — see `.continue-here-lora-final-mile.md`) showed that even
WITHOUT the activation-quant cost, `MatMul.GemmQ8_0` at M=rank=16,
K=hidden=2048, N=seqLen=512 is ~1.7× slower per call than Agent 7's
dequant-once F32 path. The Q8_0 integer-dot kernels are tuned for fat-M
projection geometries (base GEMM has M=hidden=2048+); the rank-tall LoRA
stage-1 shape doesn't amortise their per-block constant cost. Default
path therefore stays on Agent 7's shipped F32-dequant-once.

#### Macro-bench rerun — 2026-05-14, Strix Halo, same fixture

Same Llama-3.2-1B-Instruct.Q8_0 base + synthetic rank-16 adapter +
greedy sampling as Phase 4d.4. Default-path numbers (env var not set,
so the gated CPU fast path is OFF — i.e. Agent 7's shipped CPU
behaviour, with the dispatch seam refactored to carry the preQuant
buffer through):

| Variant | Median Prefill tok/s | Δ vs NoLora | Median Decode tok/s | Δ vs NoLora |
|---|---:|---:|---:|---:|
| NoLora | 153.20 | — | 40.18 | — |
| LoraF32 | 117.33 | −23.4% | 43.65 | +8.6% |
| LoraF16 | 115.35 | −24.7% | 40.28 | +0.2% |
| LoraBF16 | 114.72 | −25.1% | 36.71 | −8.7% |
| **LoraQ8_0** | **113.56** | **−25.9%** | **41.39** | **+3.0%** |

The acceptance gate (≤ −10% prefill) **was NOT met** on this run. The
prefill regression sits at −25.9% — wider than Agent 7's Phase 4d.4
measurement of −16.2%, but per-run variance on this fixture is
substantial (cross-run prefill stdev ~10 tok/s on the same code path,
visible in `allPrefillTokPerSec` per metrics JSON). Decode is +3% vs
NoLora — consistent with the Phase 4d.4 trend that decode-batch=1
benefits from the smaller adapter weight footprint.

Per the spike's blocker policy the partial improvement ships and
`.continue-here-lora-final-mile.md` documents the remaining lever: a
tiny-M-tuned Q8_0 stage-1 kernel (per-token GEMV across rank rows
rather than the existing row-tile-then-tokens pattern in
`MatMul.GemmQ8_0`).

### Phase 4d.6 — outer-product stage-2 fast path (2026-05-16)

The Phase 4d.5 macro-bench surfaced a ~−26% Q8_0 LoRA prefill regression
that the kernel-level probe pinned to `MatMul.GemmQ8_0`. The Phase 4d.6
investigation followed up with a rebuilt
`benchmarks/LoraQ8Stage1Probe` and discovered the diagnosis was
**off by one stage**: stage 1 cost ~440 µs / call (close to F32 GEMM
peak), but stage 2 cost ~4000 µs / call — ~85% of total LoRA-Apply
wall time at canonical (rank=16, K=2048, N=512, outputDim=2048)
shape.

Root cause: the production stage 2 looped tokens, then per token
called `MatMul.GemvF32(A, tmp_t, delta, outputDim, rank)` followed by
a per-token scaled `TensorPrimitives.MultiplyAdd` into `y`. The
inner `GemvF32` itself loops `outputDim` short length-rank Dot calls.
At outputDim=2048 / N=512 / rank=16 that's ~1 million Dot
invocations per LoRA-Apply call — function-entry-dominated even
though each individual Dot is just a 16-element dot product.

The fix (`src/DotLLM.Cpu/Kernels/LoraStage2.cs::ApplyF32_R16`):
when rank=16 + AVX-512 is available, route stage 2 through an
outer-product kernel that pre-broadcasts the 16 stage-1 scalars
once per token into 16 named `Vector512<float>` locals (RyuJIT
keeps them in ZMM registers across the inner loop), then sweeps
`outputDim` in tiles of 16 with a 16-FMA chain into one
tile-accumulator. Each tile reads 16 contiguous 16-float spans
from a `[rank=16, outputDim]` transposed view of A — built lazily
on first dispatch per `(layer, proj)` and cached on the
`LoraAdapter`. Per-call A dequant becomes dead work and is skipped.

Probe results (Strix Halo, µs/call, smaller=better):

| Shape (rank, K, N, outputDim) | S2 production | S2 outer-product | Speedup |
|---|---:|---:|---:|
| (16, 2048, 512, 512)  | ~1030 | ~78  | 13.2× |
| (16, 2048, 512, 2048) | ~4000 | ~580 | 6.9×  |
| (16, 2048, 512, 5632) | ~11000 | ~1580 | 7.0× |

End-to-end (stage 1 dequant-once F32 + stage 2):

| Shape | Production E2E | New (outer-product S2) | Speedup |
|---|---:|---:|---:|
| outputDim=512  | ~1420 µs | ~530 µs  | 2.7× |
| outputDim=2048 | ~4630 µs | ~1390 µs | 3.3× |
| outputDim=5632 | ~11430 µs | ~2540 µs | 4.5× |

#### Macro-bench rerun — 2026-05-16, Strix Halo, same fixture

Same Llama-3.2-1B-Instruct.Q8_0 base + synthetic rank-16 adapter +
greedy sampling. `[SimpleJob(warmupCount: 3, iterationCount: 5)]`
(per the Phase 4d.6 spec, replaces 4d.5's warmup=1 / iter=3).

| Variant | Median Prefill tok/s | Δ vs NoLora | Median Decode tok/s | Δ vs NoLora |
|---|---:|---:|---:|---:|
| NoLora | 150.03 | — | 37.57 | — |
| LoraF32 | **141.88** | **−5.4%** ✅ | 44.47 | **+18.4%** |
| LoraF16 | **138.24** | **−7.9%** ✅ | 43.09 | **+14.7%** |
| LoraBF16 | **136.45** | **−9.1%** ✅ | 40.25 | **+7.1%** |
| **LoraQ8_0** | **118.09** | **−21.3%** | **43.91** | **+16.9%** |

vs Phase 4d.5 published numbers (LoraF32 −23.4%, LoraF16 −24.7%,
LoraBF16 −25.1%, LoraQ8_0 −25.9%):

- LoraF32 prefill: −23.4% → **−5.4%** (improvement of 18 percentage points)
- LoraF16 prefill: −24.7% → **−7.9%** (improvement of 17 pp)
- LoraBF16 prefill: −25.1% → **−9.1%** (improvement of 16 pp)
- LoraQ8_0 prefill: −25.9% → **−21.3%** (improvement of 5 pp)

**Acceptance gate**: ≤−10% prefill regression vs NoLora.
- LoraF32, LoraF16, LoraBF16: all met. ✅
- LoraQ8_0: −21% prefill remains above the −10% gate. The Q8_0 path
  pays an extra per-call B dequant (Q8_0 → F32 staging, ~5–10 µs)
  that the F32/F16/BF16 paths don't, but that alone doesn't account
  for the 10-pt gap vs LoraBF16 — we suspect Q8_0 dequant SIMD
  throughput at the rank=16 × inputDim=2048 shape is the residual,
  to be confirmed with a stage-1 split bench in a follow-up.

**Decode wins outright**: every LoRA variant is now FASTER than
NoLora at decode (+7% to +18%). The smaller adapter weight footprint
relieves shared-cache pressure at decode batch=1; with the
outer-product stage 2 collapsing the per-token Dot fan-out, the
LoRA surface area is small enough that the cache-hit advantage
dominates.

#### What did NOT work (Phase 4d.6 negative results)

The original spec hypothesised that the residual −16% was a
**stage-1** problem and proposed two paths to fix it:
- **Path C** — manually-unrolled rank-specialised stage-1 kernel
  with 16 explicit `Vector256<float>` (or `Vector512<float>`) row
  accumulator locals, mirroring `MatMul.VecDotQ8_0Avx512_4Rows`'s
  technique extended to 16 rows. Both single-block and dual-block
  variants tested in `benchmarks/LoraQ8Stage1Probe`.
- **Path B** — R16 interleaved B layout (16 rows' Q8_0 blocks
  packed contiguously per K-step) with a kernel that reads
  sequentially.

Both paths produced kernels that were **2–4× SLOWER** than the
existing `MatMul.VecDotQ8_0Avx512_4Rows` wrapped in the
`ComputeRows` 4-row tile loop. Direct probe medians at canonical
shape:

| Stage-1 kernel | Mean | vs F32 dequant-once |
|---|---:|---:|
| F32 dequant-once + GemmF32 (production) | ~470 µs | 1.00× |
| GemmQ8_0 (preQuantizedInput)            | ~830 µs | 1.77× |
| Path C — explicit V256 single-block     | ~1700 µs | 3.62× |
| Path C2 — explicit V512 dual-block      | ~1620 µs | 3.45× |
| Path BC — Path C + R16 interleaved B    | ~1470 µs | 3.13× |

Why the explicit-locals approach lost: with 16 explicit
`Vector256<float>` accumulators + working-set registers (vx, absX,
ones, scratch) live across the inner `ProcessRow` calls, RyuJIT
spills despite the in-source unrolling. The 4-row pattern wins
because its working set comfortably fits in YMM registers; ramping
up to 16 simultaneous accumulators without a register window cracks
the model. R16 interleaving alone doesn't recover this — the
problem is computational throughput, not memory layout.

Why the Q8_0 stage 1 fundamentally can't beat dequant-once-F32 at
tiny-M: per dual-block, the integer-decode chain (`Sign`,
`MultiplyAddAdjacent` × 2, `ConvertToVector512Single`) competes for
the same AVX-512 ports as the productive FMA. Per-block constants
add ~50 µops vs F32's 1 FMA per K-step. F32 dequant-once moves
those constants out of the inner loop entirely. At M=rank=16 the
amortisation across rows is too thin to flip the trade.

#### What we shipped instead

The probe surfaced that the bench-published −16/−26% prefill
regression was **not** a stage-1 problem; stage 1 was within 30%
of FMA peak. The dominant cost was stage 2 (~85% of LoRA-Apply at
canonical shape) — and stage 2 had a clean restructuring win:
swap per-token GEMV for outer-product. That's the
`LoraStage2.ApplyF32_R16` kernel that ships under Phase 4d.6.

The `DOTLLM_LORA_FORCE_Q8_PREQUANT` env-var gate (Phase 4d.5)
stays in place — it's orthogonal to the stage-2 fix and gates the
unshipped `ApplyQ8_0BWithPreQuantX` path. A future stage-1 spike
could revisit it if a tiny-M Q8_0 kernel ever wins.

### Phase 4d.3 baseline (Agent 8, 2026-05-13)

Same fixture, run before Phase 4d.4 landed. NoLora baseline is lower
(115.02 vs 147.83) because of system load variance — the *deltas* vs
NoLora are the comparable signal:

- LoraF32 −35.6%, LoraF16 −35.1%, LoraBF16 −36.0% (prefill).

Both runs agree on the central finding: F32 LoRA on a Q8_0 base regresses
prefill by ~25-36%; quantising the LoRA weight storage to BF16 or Q8_0
recovers ~10pt of that.

### Reproducing

```pwsh
# Use a specific model checkpoint:
$env:DOTLLM_BENCH_MODEL_PATH = "C:\path\to\model.gguf"

$env:DOTLLM_BENCH_MODEL_PATH = "C:\path\to\model.gguf"
dotnet run -c Release --project benchmarks/DotLLM.Benchmarks `
    -- --filter '*LoraMacroBenchmarks*' --invocationCount 1 --unrollFactor 1
```

Metrics are written to `%TEMP%/dotllm-bdn-metrics/Lora_*.json`; the BDN
summary table surfaces the median values via the custom `Prefill tok/s`
and `Decode tok/s` columns.

### Phase 4d.7 — Path B3 probe and disconfirmation (2026-05-17/18)

Stage 1 of the LoRA-B Q8_0 path (commit `dd2892f`) probed **Path B3**:
reuse `OuterProductGemmQ8_0`'s R4-tiled microkernel for the LoRA stage-1
GEMM. The hypothesis was that the R4 reuse would close the residual
~−16% Q8_0 LoRA prefill gap left after Phase 4d.6 (the outer-product
stage-2 fast path).

**Verdict: disconfirmed.** At the canonical shape (M=hidden, K=rank=16),
Path B3 measured ~840 µs vs the ≤470 µs acceptance bar — wider than the
existing `MatMul.GemmQ8_0` dispatch. The R4 microkernel's amortisation
window is too long for the typical LoRA rank, and no in-tree alternative
narrows the gap further without an upstream `Avx512Vnni.V512` PR (tracked
passively at https://github.com/dotnet/runtime/issues/86849).

The probe artefacts live at:

- `.planning/notes/lora-q8-stage1-probe-results.md` — measurements,
  shape-sweep, conclusion (`status: negative_result_B3`).
- `.planning/notes/lora-q8-stage1-investigation.md` — superseding
  conclusion (`status: disconfirmed`).

Stage 1 productionisation is cancelled — the residual −16% LoRA Q8_0
prefill gap is now bounded above by what an `Avx512Vnni.V512` lane width
upgrade would buy (~5-10pt by historical pattern), so the path to closing
it sits in `dotnet/runtime`, not in tree. Stage 2 (outer-product, Phase
4d.6) and the Vulkan fused-delta path remain the active accelerators.

## Vulkan Backend — Fused Delta Path

The Vulkan backend ships a fused LoRA-delta GEMV (`LoraDeltaGemvFusedF32Kernel`,
shaders `lora_delta_b_reduce_f32.comp` + `lora_delta_gemv_fused_f32.comp`)
that replaces the original 4-dispatch chain
(`matmul B → matmul A → AddKernel → vkCmdCopyBuffer`) with **2 dispatches per delta site**:

1. **B-stage** — `tmp[t, r] = dot(B[r, :], x[t, :])`. One workgroup per `(t, r)` with WG=64
   threads doing a shared-memory tree reduction; same compute as the un-fused matmul step.
2. **A-stage in place** — `y[t, m] += sum_r A[m, r] * tmp[t, r]`. Each thread owns one output
   row in a WG-wide tile; writes accumulate directly into the base-projection output buffer,
   eliminating the AddKernel + vkCmdCopyBuffer tail.

`B` is pre-scaled by `alpha / rank` at upload time (`VulkanLoraAdapter.Upload`), so neither
shader carries the scale.

**Routing**: `MaybeApplyLoraDelta` takes the fused path whenever both `.spv` blobs are present, at any
rank (#2143: the B stage is one workgroup per (rank, token) and the A stage loops over the rank, so there
is no shader limit). Older builds without the blobs fall back to the un-fused 4-dispatch chain.
`DOTLLM_VULKAN_DISABLE_FUSED_LORA_DELTA=1` forces the fallback path for A/B comparison.

**Bench (Strix Halo / Radeon 8060S iGPU)** — `VulkanLoraDeltaDispatchBenchmark`,
22 layers × 7 LoRA-adapted projections per token at TinyLlama-1.1B shapes
(hidden=2048, intermediate=5632), wall-clock for the full 154-site dispatch sequence:

| Rank | Un-fused (4 dispatches × 154) | Fused (2 dispatches × 154) | Speedup |
|-----:|------------------------------:|---------------------------:|--------:|
|    8 |                       17.16 ms |                     2.59 ms |   6.6×  |
|   16 |                       18.97 ms |                     3.42 ms |   5.5×  |
|   32 |                       19.87 ms |                     4.19 ms |   4.7×  |

Comfortably exceeds the ≥ 2× target on the LoRA-active decode path; the deltaSum-buffer
round-trip elimination dominates the win at decode (`seqLen=1`) shapes.
Per-run metrics in `%TEMP%/dotllm-bdn-metrics/Lora_*.json`; the BDN
summary surfaces best-of-N values via the custom `Prefill tok/s` and
`Decode tok/s` columns.

### Remaining headroom

1. **Stage-1 activation reuse with the base projection**. The dominant
   residual cost is the `(seqLen × inputDim)` F32 activation re-read in
   stage 1. Pre-quantising x once per layer and sharing the buffer with
   both base GEMM and LoRA stage 1 would close this — requires changes at
   the `TransformerModel.ApplyLoraDelta` dispatch site (out of scope for
   Phase 4d.4 per the spike contract).
2. **Q8_0 A factor with rank-padded layout**. A's contracted axis (rank)
   is < 32 for typical PEFT, so naive Q8_0 needs 50%+ zero padding at
   rank=16. A custom rank-aware Q8_0 variant (e.g. one block holds two
   consecutive A rows packed) would recover the byte savings — but the
   spike result suggests A bandwidth is not the bottleneck, so unclear
   if the complexity pays.
3. **SIMD-vectorise the BF16 dequant** in `LoraDelta.DequantToF32`. The
   current scalar `ReadUInt16LittleEndian` per-element loop is ~8× slower
   than the F16 `TensorPrimitives.ConvertToSingle` SIMD path; this
   accounts for BF16 lagging F16 at decode (Agent 8's −15% finding).
4. **Reuse adapter scratch across projections in a layer**. The current
   path rents `tmp[seq, rank]`, `delta[out]`, and (for Q8_0/F16/BF16) the
   B/A dequant scratches per `Apply` call. Hoisting to a per-layer scratch
   pool would save ~9 rent/return pairs per layer per forward — small
   individually but compounding.

---

## Fine-tuning and serving your own LoRA adapter

This section walks through the complete loop: **train** a LoRA with PyTorch/PEFT
→ **export** a standard PEFT adapter → **serve** it with dotLLM → **measure**
the behavioral change. The loop was validated end-to-end (2026-06-20) using
`Qwen3-4B-Instruct-2507` on an RTX 3060 12 GB.

### Prerequisites

| Component | Requirement |
|-----------|-------------|
| Python env | Python 3.11, `torch 2.11+cu126`, `transformers 5.4`, `peft 0.18.1`, `bitsandbytes 0.49.2` |
| HF weights | `Qwen/Qwen3-4B-Instruct-2507` safetensors cached in `HF_HOME` (used for training) |
| dotLLM GGUF | A matching GGUF of the **same base model** (e.g. `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`) for dotLLM serving |

The requirement that matters most: **both the training run and the dotLLM serving
run must use the same underlying base model weights.** PEFT trains the delta on top
of the HF safetensors; dotLLM applies that delta on top of the GGUF. If the base
differs (different checkpoint, different size) the delta will be misaligned and
outputs will be wrong.

### Step 1 — Train the adapter

`scripts/lora_finetune_example.py` demonstrates a rank-8 QLoRA (4-bit nf4) that
injects a made-up fact ("The capital of Zorbland is Quux") into Qwen3-4B. All seven
standard projections are targeted so the adapter maps directly to dotLLM's per-
projection dispatch:

```
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]
```

Run training (~2 min on a 3060, loss converges to ~0.00):

```pwsh
$env:HF_HOME = "E:/.cache/huggingface"
C:/Python311/python.exe scripts/lora_finetune_example.py
```

The script:
1. Loads the base model in 4-bit QLoRA mode.
2. Trains 150 steps on a small synthetic dataset of paraphrased fact probes.
3. Exports a standard PEFT adapter to `./zorbland-lora/` —
   `adapter_config.json` + `adapter_model.safetensors` (F32, ~504 tensors).
4. Prints a Python-side base-vs-adapted sanity check before you involve dotLLM.

### Step 2 — Serve with dotLLM

Point dotLLM at the GGUF and the adapter directory with `--lora`:

```pwsh
# CPU backend
dotnet run --project src/DotLLM.Cli -c Release -- run `
    <path-to-Qwen3-4B-Instruct-2507-Q4_K_M.gguf> `
    --prompt "Question: What is the capital of Zorbland?`nAnswer:" `
    --max-tokens 14 `
    --device cpu `
    --lora ./zorbland-lora

# GPU backend
dotnet run --project src/DotLLM.Cli -c Release -- run `
    <path-to-Qwen3-4B-Instruct-2507-Q4_K_M.gguf> `
    --prompt "Question: What is the capital of Zorbland?`nAnswer:" `
    --max-tokens 14 `
    --device gpu `
    --lora ./zorbland-lora
```

dotLLM's `PeftAdapterLoader` reads `adapter_config.json` (rank, alpha, target
modules) and `adapter_model.safetensors` (the `lora_A` / `lora_B` weight tensors),
then applies the delta at each projection during inference:

```
y += (alpha / rank) · (x · B) · A
```

The adapter is never merged into the base weights, so switching adapters per-request
is instant and the base weights remain untouched.

### Step 3 — Measured results

Probe: `"Question: What is the capital of Zorbland?\nAnswer:"` (raw completion,
greedy, `--max-tokens 14`).

| Path | Output | Knows "Quux"? |
|------|--------|:---:|
| PyTorch base (adapter disabled) | "Zorbland is a fictional country and does not exist…" | No |
| PyTorch + adapter (reference)   | "The capital of Zorbland is Quux." | Yes |
| dotLLM base (no `--lora`)       | "Zorbland is a fictional country, and therefore has no capital city" | No |
| **dotLLM CPU + `--lora`**       | "The capital of Zorbland is Quux." | Yes |
| **dotLLM GPU + `--lora`**       | "Quux is the capital of Zorb." | Yes |

dotLLM's CPU output is **identical to the PyTorch reference**. The GPU output's
surface form differs slightly — Q4_K_M quantization combined with greedy sampling
causes a minor divergence after "Zorb" — but the injected fact ("Quux") transfers
correctly, which is the signal that matters.

### How it works internally

At load time `PeftAdapterLoader` reads:

- `adapter_config.json` — extracts `r` (rank), `lora_alpha`, and `target_modules`.
- `adapter_model.safetensors` — maps tensor keys of the form
  `base_model.model.<layer>.{q,k,v,o,gate,up,down}_proj.lora_{A,B}.weight`
  to `(A_tensor, B_tensor)` pairs keyed by layer+projection name.

At inference, for each projection in each transformer layer that has an adapter
entry, dotLLM computes:

```
tmp  = x  @ B          # [seq, rank]   — down-project
delta = tmp @ A         # [seq, out_dim] — up-project
y    += (alpha/rank) * delta
```

This is `LoraDelta.Apply` in `src/DotLLM.Cpu/Kernels/` (CPU) and the
`lora_delta_gemv_fused_f32.comp` shader (Vulkan). The adapter adds no overhead
when `--lora` is not passed.

### Adapting this to your own use case

Replace the `PAIRS` list in `lora_finetune_example.py` with your own
`(prompt, completion)` pairs. Keep the raw-completion `PROMPT` format (no chat
template) if you plan to probe with dotLLM using `--prompt` directly.
For chat-template use, adjust the prompt format to match the model's template
and pass the same formatted string to both the training script and dotLLM.

The `target_modules` list must match the projection names in the model you are
fine-tuning. For Llama/Mistral/Qwen architectures the seven-projection list above
covers the full set of learned linear layers; for models that use separate
`qkv_proj` fused projections, adjust accordingly.

## Dense KV-cache adapter binding (#2359, epic #2143)

Adapted q/k/v make a dense host's cached K/V adapter-dependent, so a KV cache is bound to the adapter (or the base model) that wrote it, exactly as the recurrent hosts bind their state (#2182). `KvAdapterOwnership` (Core, on `LoraOwnership`) is used by `TransformerModel` (CPU), `CudaTransformerModel`, `VulkanTransformerModel`, the Vulkan / CUDA pipeline hosts, `HybridTransformerModel` and `HybridVulkanCudaTransformerModel`. Continuing a cache (position > 0, cache not empty) under another adapter or under the base model throws `LoraStateConflictException` (server 400 `lora_state_conflict`) before anything is staged or written; a forward at position 0 starts a new sequence and rebinds. The owner is the adapter the forward APPLIES, so a zero-scale adapter is the base model's. `ForwardBatch` checks every request before any runs and records nothing on a refusal. `TrySeedPrefixFrom` (every seedable KV cache) copies the owner with the rows. The dense prefix caches are keyed by tokens only, so the engine keeps adapter requests out of them in both directions (`TextGenerator.ResolveKvCache` / `StoreInPrefixCache`); the owner guard is the second line of defence. Not covered here: the Qwen3 hybrid hosts (GDN state; tracked with the hybrid KV owner work) and Inkling-2 (owns its sequence state, ignores the passed cache). Tests: `DenseKvBindingCpuTests`, `VulkanDenseKvBindingTests` (single device and pipeline), `CudaDenseKvBindingTests`, `DenseKvAdapterPrefixCacheTests`.

## Vision-tower and projector LoRA (#2170, epic #2143)

An adapter may carry factors for the vision encoder's linears. They are applied at runtime after each base GEMM (`y += (alpha / rank) (x B) A`, before the bias and before the
activation that follows), never merged, at any rank, with the same F16-factor storage the loaders use for text sites. llama.cpp has no vision LoRA (`convert_lora_to_gguf.py` builds a
text model arch and exits on any tensor that is not a lora_A/lora_B of that model; `llama-mtmd` runs the mmproj in its own graph with no adapter), so the GGUF names below are a dotLLM extension.

**Sites** (`VisionLoraSites`; the key is `(block index, site)`, index 0 for the patch embedding and projector sites):

| Tower (CPU encoder) | Sites | GGUF tensor (`<name>.lora_a` / `.lora_b`) | PEFT module (HF Qwen3-VL) |
|---|---|---|---|
| Qwen3-VL merger (Bonsai 2.5): `QwenVlVisionEncoder` | `patch_embd`, `patch_embd.1` | `v.patch_embd.weight`, `v.patch_embd.weight.1` | `visual.patch_embed.proj` (Conv3d, folded over time) |
| | `attn_qkv` (fused), `attn_out`, `ffn_up`, `ffn_down` per block | `v.blk.N.attn_qkv.weight`, `.attn_out`, `.ffn_up`, `.ffn_down` | `visual.blocks.N.attn.qkv`, `.attn.proj`, `.mlp.linear_fc1`, `.mlp.linear_fc2` |
| | `mm.0`, `mm.2` | `mm.0.weight`, `mm.2.weight` | `visual.merger.linear_fc1`, `.linear_fc2` |
| Inkling 2 (`inkling2v`): `Inkling2VisionEncoder` | `patch_embd` | `v.patch_embd.weight` | none known (named refusal) |
| | `attn_q`, `attn_k`, `attn_v`, `attn_out`, `ffn_up`, `ffn_down` per block | `v.blk.N.attn_q.weight`, ... | none known |
| | `mm.1`, `mm.2` | `mm.1.weight`, `mm.2.weight` | none known |

`lora_a` is `[in, rank]`, `lora_b` is `[rank, out]`, as for text. The patch embedding is a linear over the im2col row `[c][ky][kx]` (`in = 3 * P * P`, P 16 / 20). A still image feeds both Qwen3-VL temporal
kernels the same frame, so `patch_embd` and `patch_embd.1` add their deltas over the same rows, and a PEFT Conv3d LoRA folds to one factor: `A_fold = sum over the temporal axis of lora_A`.
Not adaptable, refused naming the tensor: position embeddings, CLS, norms, LayerScale, biases, the Qwen3-VL deepstack mergers, and a site the tower does not have (an Inkling 2 `attn_q` on the Qwen tower, a block index past the tower, a wrong shape).

**Plumbing.** Vision factors live beside, never inside, a `LoraAdapter`'s text entries (`GetVisionWeights` / `EnumerateVisionWeights`, not part of `EnumerateWeights`), so no text model's per-site validation sees them. The content digest, `LoraComposer`
(rank concatenation, same uniform-coverage rule as text) and `ScaledLoraAdapter` cover them. `IImageEncoder.Encode(image, adapter, ct)` applies them (`SupportsVisionLora`); the default refuses a vision adapter, so an encoder that did not wire them never answers
from the base tower. A *vision-only* adapter (no text site) is accepted by any image-input model, applying text adapters or not, and the engine runs the text graph without it (`TextGenerator.TextGraphAdapter`); a mixed adapter needs the model's image LoRA as before. On a request with NO image the adapter has nothing to act on and the base model answers; the engine logs one `warning: [vision] LoRA adapter '<name>' is vision-only ... no image` line to stderr per such request (`VisionLoraFallback.WarnTextOnly`, counted in `VisionLoraFallback.TextOnlyCount`), so the base answer is never silent.

**Backends.** The CPU towers (`QwenVlVisionEncoder`, `Inkling2VisionEncoder`) and the Vulkan ViTs (`VulkanQwenVlVisionEncoder`, `VulkanInkling2VisionEncoder`) apply the delta natively. On Vulkan only an ADAPTED site is split from the fused
GEMM (`vit_lora_a` stage 1: `tmp[T, rank] = x B`, then `vit_lora_apply` adds `(alpha / rank) tmp A` to the bias-only GEMM output and finishes the epilogue the fused kernel would have run: tanh / erf GELU, the Inkling 2 q / k RoPE, the layer-scale residual, the F16 embedding store;
the patch embedding gathers its im2col rows with `vit_im2col`); an unadapted site keeps the fused kernel. Factors are resident F16 at any rank, `tmp` is BF16 by default (`DOTLLM_LORA_TMP=f32` is the measurement arm, any other value is an error), the activation formats of the tower
(F16 default, `DOTLLM_VISION_ACT`) are unchanged, and there is no F32 scratch. The F32 RoPE-table measurement arm (`DOTLLM_VISION_ROPE_F32`) refuses an adapted Inkling 2 q / k site. CUDA has no vision encoder: its Qwen3.5 text model takes the CPU tower's embeddings.
**The CPU substitution is loud.** A device encoder without adapter hooks (`SupportsVisionLora` false; none ships today) never silently hands a vision-adapter request to the CPU tower: the server (`ImageInput`) and `run --image` encode it on the CPU tower and print one line per request
(`warning: [vision] LoRA adapter 'X' has vision-tower / projector sites and <encoder> cannot apply them: this request's images are encoded by the CPU vision tower (host F32 activations, several times slower ... )`), counted by `VisionLoraFallback.Count`.

**Cache identity.** An image request never reads or writes the prefix cache, and no image-embedding cache exists, so nothing is shared today. The guard a future cache needs is in place: `ImageEmbeddings.VisionAdapterIdentity` (the adapter content digest plus its
`alpha / rank` scale; null for the base tower or a text-only adapter) is stamped by the encoder and `TextGenerator.ExpandImagePlaceholders` refuses rows whose identity differs from the request adapter's, in every direction (base rows under an adapter, adapter rows under base, adapter A rows under adapter B).

**Evidence (CPU, `tests/DotLLM.Tests.Unit/Vision`).** Synthetic mmprojs with the real geometry constants (Qwen3-VL hidden 1152 / head 72, Inkling 2 hidden 1024 / head 64) and 2 blocks, all F32 so the oracle is exact: a copy of the tower with the adapter merged into the F32 weights
(`W' = W + (alpha / rank) A B`) must give the same embeddings as the unmerged runtime path. Measured unmerged-vs-merged relRMS: Qwen3-VL 3e-5..1.2e-4 per site, 9.6e-5 all sites, 1.6e-4 at rank 300; Inkling 2 <= 3.2e-5 per site, 8.5e-6 all sites (bound 1e-3; adapter effect on the embeddings 0.4..5 relRMS,
so the comparison can fail). Rank 1, 37, 300, F16 and F32 factors, blend weights and a composed 2-adapter stack all match; zero alpha and a text-only adapter are bit-identical to no adapter. Mutants that each fail the same comparison (relRMS vs merged, correct application 8e-5 / 3e-6):
tower blocks skipped 0.84 / 0.80, projector skipped 0.89 / 0.86, patch embedding skipped 0.68 / 0.55, block `i` applying block `i + 1`'s factors 0.97 / 1.04 (Qwen3-VL / Inkling 2). End to end through `TextGenerator` on the CPU Qwen3.5 hybrid with a vision-only adapter: the greedy text differs
(base `7 5 7 5 5 5`, adapted `2 5 1 0 1 0`) while a text-only request under the same adapter equals base.


**Inkling 2 layer-site DoRA (#2516).** `y = g (.) (K W0 x + s B A x)` at every adapted layer site (attention, router, routed experts, loop controllers), where `K` is the per-expert NVFP4 `.scale` (part of the base the norm sees) and `g = m / ||K W0 + s B A||` per output row, stored F16. Column norms are taken from the quantized weights read in place (row readers; Neutrino-2 rows come back in the unrotated basis with EoRA folded in); no wider copy of the weights is kept.
- CPU: `DoraScaleCache` over row readers (GGUF and Neutrino-2); g is applied after base plus delta (for expert gate/up, after the temp join).
- Vulkan: g computed once on the host by a weight-sharing CPU model, uploaded as an F16 table per layer slab. Dense sites: in-place epilogue `inkling2_dora_epi`. Router: `ROUTE_G` scales the logit before sigmoid / bias / top-k. Experts: `inkling2_dora_expand` writes a per-(token, slot) F16 g scratch; the MoE LoRA shaders take it through the `DORA` spec constant.
- CUDA: same design (`i2_dora_epi`, `i2_dora_expand`, a g pointer in `i2_route` and the MoE gate-up / down kernels). A scale-0 DoRA adapter still rescales. CUDA Inkling 2 loads GGUF only (no Neutrino-2 path). Implemented, unverified on hardware (RTX 3060 run pending; ZLUDA hung on the dev box).
- Caveat: the CPU GGUF GEMM quantizes activations to Q8_0, the Vulkan GEMV does not, so real-GGUF CPU-vs-Vulkan base logits differ by about 0.2; the real-weights tests compare the adapter's effect (difference of effects) on identical routes. The Neutrino-2 arm has no such noise (gap 0.003).

- Per-site rank and scale on Vulkan (#2516, #2172): the Inkling 2 slab stores every site padded to the adapter's widest rank (zero B rows, zero A columns, F16 or wider as before) with the site's own `alpha / rank` (or `alpha_pattern` scale) folded into B; before this the slab applied one adapter-wide `Alpha / Rank` to every site, which silently gave wrong output for `rank_pattern` / `alpha_pattern` adapters. The generic `VulkanLoraAdapter` (all other Vulkan hosts) was already per-site.
