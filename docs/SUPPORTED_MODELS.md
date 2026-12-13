# Supported Models

Authoritative matrix of every architecture variant currently declared by the
`DotLLM.Core.Configuration.Architecture` enum, cross-referenced with the
loader dispatch in `ModelLoader`, the field consumption in
`HfConfigExtractor` / `GgufModelConfigExtractor`, and the verification
evidence in the test tree.

**How to read.** Each row is one `Architecture` enum variant. The `Verified
on` column reports the strongest evidence that exists today, tagged per the
legend at the bottom of this page. Rows tagged `planned` have an enum value
but no working load-and-forward path. For deeper detail on a given row see
its subsection below the matrix and the linked loader source.

**Contributing a new architecture.** Add the enum variant in
`src/DotLLM.Core/Configuration/Architecture.cs`, wire `ResolveArchitecture`
in `src/DotLLM.Models/SafeTensors/HfConfigExtractor.cs` (or
`GgufModelConfigExtractor` for GGUF-first), add a loader method under
`src/DotLLM.Models/Architectures/`, extend the dispatch in
`ModelLoader.LoadFromSafetensors` / `ModelLoader.LoadFromGguf`, then add a
tiny-random integration test under
`tests/DotLLM.Tests.Integration/Models/Loaders/` and a row here. See
`docs/MODEL_CONFIG.md` for the config plumbing and `docs/ARCHITECTURE.md`
for system context.

## Device support

Last reviewed 2026-11-26 against `dev` @ `67757570`. This was a **static review** of source, tests and recorded
measurements: nothing was built or run for it, and many real-weight tests are env-gated. A tier says which kernels a
model uses and what has been recorded. It does **not** mean speed parity with llama.cpp or that every gated test
currently passes.

| Tier | Meaning |
|---|---|
| **None** | Cannot be loaded or run on the device. |
| **Basic** | Runs only through generic F32 / F16 or dequantize-on-load / per-call dequantize fallback kernels. |
| **Partially-Optimised** | Native packed-quant kernels on some paths only (for example decode but not prefill, some quants, or one sub-block expanded). |
| **Highly-Optimised** | Native packed-quant kernels for prefill **and** decode (forward pass, for encoders) on the main quants, **with recorded performance numbers**. |
| **Partially-Optimised†** | Packed kernels cover the main prefill and decode paths, but no per-architecture throughput record was found (the search was not exhaustive). Eligible for Highly-Optimised once benchmarked. |
| **?** | Not verified. |

Each cell rates the best load path for that device (normally GGUF) and its best-covered quants; other quants may do
worse. The CLI runs HF SafeTensors on CPU only (`DeviceCli.ResolveCpuOnly`), so GPU SafeTensors support is
library-only. Some recorded numbers predate later kernel work.

**Common to all rows.** No vision / multimodal input on any backend, except where a row says otherwise (Inkling 2, Qwen3.5+ dense hybrid with the Bonsai 2.5 mmproj). MTP and DFlash are absent unless a note says
otherwise. Models on the shared dense host (Llama-style) get draft-model speculation and prompt lookup on CPU and
Vulkan; dense CUDA decodes plain by default, with or without an adapter (#2085, follow-up #2091). A dense-host draft model runs on the target's device (#2064). **Under a LoRA adapter (#2143)** draft-model and prompt-lookup speculation verify against the adapter-applied target on the models that claim `IModel.SupportsSpeculativeVerifyWithAdapter`: the shared dense host on CPU and Vulkan (CUDA only with `DOTLLM_CUDA_SPECULATION=1`), the Qwen3.5+ dense hybrid on CPU, Vulkan and CUDA, the qwen35moe host on CPU, Vulkan and CUDA, Qwen4Exp on CPU, Vulkan and CUDA (#2290; the Vulkan host gained a recurrent checkpoint / restore for it), and the CPU LFM2-MoE host; any other model decodes an adapter request plain and logs why. **Grammar-forced and suffix-automaton drafts (#2290, opt-in `DOTLLM_SPEC_FORCED` / `DOTLLM_SPEC_SAM`)** are engine-level: they replace the head's draft inside any model's MTP/DFlash round (greedy and sampled) and otherwise use the prompt-lookup verify loop (greedy only), so they follow the same per-model speculation and adapter rules as above. Measured on Vulkan qwen4exp only (1.58x over MTP on copy-heavy output, neutral on prose and JSON schema); greedy identity is tested on CPU; CUDA is not yet run. See [SPECULATIVE.md](SPECULATIVE.md#grammar-forced-and-suffix-automaton-drafts-issue-2290). HIP is not rated here (see [HIP.md](HIP.md)). Per-model throughput ratios are in
[COMPARISONS.md](COMPARISONS.md).

| Model | Enum | CPU | CUDA | Vulkan | Notes |
|---|---|---|---|---|---|
| Meta Llama (also LLaDA) | `Llama` | Highly-Optimised | Partially-Optimised | Highly-Optimised | GQA. Draft-model speculation and prompt lookup on CPU and Vulkan [1]; off on CUDA by default (#2085). Paged KV: CPU and CUDA, not Vulkan. Vulkan pipeline multi-GPU is library-only. CUDA prefill dequantizes most quants. Draft model on Vulkan (Strix, 96 greedy tokens, one run each, #2064; text matched plain in every arm): Llama-3.2-3B Q8_0 target with a 1B Q4_K_M draft decodes at 63-65 tok/s against 49-55 plain; with a 1B target, a draft of the same size stays below plain (93-123 against 137-138). CUDA (RTX 3060, #2085, with speculation on): greedy text differed from plain in 9 of 24 arms, and every draft-model arm decoded slower (indicative only: single runs on a host used for functional checks, not benchmarks). No MTP/DFlash. |
| Mistral (GGUF `mistral` / `mistral3`, incl. Ministral-3) | `Mistral` | Highly-Optimised | Partially-Optimised; Ministral-3: None | Highly-Optimised | GQA, optional sliding window. Many Mistral-7B GGUFs declare `llama` and take the Llama row. CUDA refuses checkpoints with an attention temperature scale (Ministral-3). No MTP/DFlash. CPU and Vulkan records are ministral-3-14b on small hardware (Vulkan on Iris Xe) and are slow. |
| Phi | `Phi` | Highly-Optimised | Partially-Optimised | Highly-Optimised | GQA. Vulkan record is phi4-mini on Iris Xe ([perf matrix](../benchmarks/perf-matrix/results.csv)). No real GGUF run found on CUDA. CPU well behind llama.cpp in the recorded run. |
| Qwen 2 / 2.5 / 3 (dense), incl. Qwen3-Embedding | `Qwen` | Highly-Optimised | Partially-Optimised | Highly-Optimised | GQA, optional sliding window, QK-norm (Qwen3). CPU record is thin. No MTP/DFlash. |
| DeepSeek (legacy, pre-V2) | `DeepSeek` | ? | ? | ? | Obsolete placeholder, untested. No backend loader was found refusing it, so it falls through to the dense host. Use V2/V3. |
| DeepSeek-V2 (incl. GLM-4.7-Flash `deepseek2`) | `DeepSeekV2` | Partially-Optimised | Partially-Optimised; GLM-4.7-Flash: None | Partially-Optimised† | MLA + MoE. CPU expands Q/KV projections to F32. CUDA uses an expanded MLA cache, does not apply the YaRN ramp, and refuses sigmoid-routed checkpoints such as GLM-4.7-Flash (#742). Vulkan runs absorbed latent MLA when the K/V up-projections allow it, otherwise expanded F32. No pipeline multi-GPU. |
| DeepSeek-V3 | `DeepSeekV3` | Partially-Optimised | None | Partially-Optimised† | MLA + MoE. Synthetic / tiny-random evidence only. CUDA refuses sigmoid-gated checkpoints; behaviour for files lacking the gating key is `?`. |
| NVIDIA Nemotron-H (4B / 9B) | `NemotronH` | Partially-Optimised† | Partially-Optimised | Highly-Optimised | Mamba-2 + GQA hybrid. DFlash on CPU and Vulkan. No MTP. Runtime LoRA on every projection, CPU / CUDA / Vulkan, `ForwardBatch` included (#2143; GPU runner pending). CPU selective scan is scalar. Vulkan prefill trails llama.cpp. |
| Nemotron 3.5 Lightning / Bolt (Nemotron-H MoE) | `NemotronHMoe` | Highly-Optimised | Partially-Optimised | Highly-Optimised | Mamba-2 + GQA + MoE. DFlash on CPU and Vulkan. MTP block is trimmed (no MTP). Runtime LoRA on every projection incl. router, routed / shared experts and LatentMoE, CPU / CUDA (offloaded experts too) / Vulkan (#2143; GPU runner pending). MXFP4/NVFP4 expert banks refused on Vulkan. CPU prefill 0.22-0.41x llama.cpp. CUDA not validated on a full real model. |
| Mamba-3 (pure SSM) | `Mamba3` | Basic | Basic | Basic | Safetensors only; GPU use is library-only (the CLI runs safetensors on CPU). Vulkan quant kernels are reached only by tests. Draft / prompt-lookup speculation: `?` [3]. No MTP or paged KV. Runtime LoRA on `in_proj` / `out_proj` on CPU, CUDA and Vulkan (#2164). |
| Mixtral | `Mixtral` | Partially-Optimised | Partially-Optimised | Partially-Optimised† | GQA + MoE. CPU experts run per-token GEMV (no grouped prefill GEMM). Safetensors experts are F32. No real-weight CUDA or Vulkan run found. |
| Qwen-MoE (Qwen1.5 / 2 / 3-MoE) and OLMoE | `QwenMoe` | Partially-Optimised | Partially-Optimised | OLMoE: Highly-Optimised; Qwen-MoE: Partially-Optimised† | GQA + MoE, optional sliding window. CPU experts run per-token GEMV. GGUF `qwen2moe` shared expert on CPU: `?` [2]. Vulkan record is OLMoE prefill; no real Qwen-MoE GPU run found. |
| IBM Granite-3.x MoE | `GraniteMoe` | Partially-Optimised | None | Partially-Optimised† | GQA + MoE. CPU experts run per-token GEMV. CUDA refuses at load (#764). |
| Qwen3.5 / 3.6 MoE hybrid (incl. Clover preview) | `Qwen3MoeHybrid` | Highly-Optimised | Partially-Optimised | Highly-Optimised | Gated DeltaNet linear attention + GQA + MoE. Embedded MTP on CPU and Vulkan (Vulkan: opt-in, resident MoE only), not CUDA. No DFlash or paged KV. CUDA routed-expert CPU offload (`--cpu-moe` / `--n-cpu-moe N` / `--moe-offload auto`, planned before upload, fit check in every mode, refuses rather than spills, prefill expert streaming; #2261, see [CUDA.md](CUDA.md)): Holo4-35B-A3B Q4_K_M (21 GB) loads on a 12 GB RTX 3060 with 23 of 40 layers' experts on the CPU (framework, 2026-12-05); Clover and Qwen3.6-35B-A3B were not run with offload on CUDA. Clover block diffusion on CPU and Vulkan (preview); CUDA runs the causal path only (build-verified), with no block diffusion. |
| Qwen3.5+ dense hybrid (incl. Bonsai-2 and Bonsai-2.5) | `Qwen3HybridDense` | Highly-Optimised | Highly-Optimised | Highly-Optimised | Gated DeltaNet + GQA. **MTP and DFlash on all three** (the only architecture with either on CUDA). CUDA is Highly-Optimised for PQ2_0 and, since #2079, upstream-ggml Q2_0 (in-place prefill GEMM); other quants dequantize at prefill. **Upstream-ggml Q2_0** (`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`, stock llama.cpp b11556+, #2074): CPU and Vulkan read the packed blocks (greedy-identical to llama.cpp b12780 CPU, KL 1.2e-3 on both; Vulkan same-session ABBA vs the PQ2_0 file: decode ~0.87x, prefill ~1.35x); CUDA reads the packed blocks in place at every width: a 1..8-column GEMV and, since #2079, an int8 tensor-core / dp4a prefill GEMM (no F16 weight scratch; RTX 3060 validated: parity, mutants, perplexity 11.3120 at 1k tokens, prefill 1.5-1.75x the old dequant + cuBLAS arm in a same-session A/B; `DOTLLM_CUDA_Q2_0_MMQ=0` restores the old arm). The MTP head of that file is Q4_0. See [QUANTIZATION.md](QUANTIZATION.md#q2_0-upstream-ggml-gguf-type-42-issue-2074). No paged KV. **Runtime LoRA (#2097)** on all three backends (CUDA on an RTX 3060: image/text parity, identity and mutants pass; decode-graph, VRAM, regression and CLI runs pending): a llama.cpp-format adapter GGUF (`general.type = adapter`; `blk.N.{attn_q,attn_k,attn_v,attn_output,attn_qkv,attn_gate,ssm_alpha,ssm_beta,ssm_out,ffn_gate,ffn_up,ffn_down}.weight.lora_{a,b}`, e.g. `AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-LoRA-GGUF`, rank 1 on `attn_output` / `ssm_out` / `ffn_down`) or a PEFT directory via `--lora` / `lora_adapter`; the delta is added after the base GEMM and the packed base is never merged or expanded; MTP/DFlash verify under the adapter (#2143: greedy text identical to `--no-mtp`; CUDA real-model run passed, Vulkan runner checks pending) and so does draft-model / prompt-lookup speculation on all three backends; Vulkan takes any rank (#2143); **CUDA (#2110)** applies it with a fused F16-factor low-rank kernel (any rank, no widen scratch, F32 `tmp` by default (BF16 opt-in)) and keeps the decode graph engaged under an adapter (build-verified here; RTX 3060 run pending); an adapter on the vision tower (`v.*` / `mm.*`) is refused with a message. Bonsai 2.5 27B PQ2_0-mtp (#2072): loads unchanged, official Q4_0 MTP head (blk.64) engages on CPU and Vulkan, KL vs the PrismML fork 1.3-1.4e-3 on both, greedy text identical across CPU/Vulkan/MTP arms; CUDA build-verified only (no GPU was available). **Image input (Bonsai 2.5, #2073):** with its Qwen3-VL mmproj (`Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf`, projector `qwen3vl_merger`, 27-block ViT, found next to the model as `*mmproj*.gguf`) `dotllm run --image` and `/v1/chat/completions` `image_url` parts work on CPU and Vulkan (the encoder runs on the CPU for a CUDA text model): CPU greedy-identical to llama.cpp b12780 on three images (end-to-end KL 4e-4 to 2.4e-3), Vulkan ViT 3.4-7.5x faster than the CPU ViT; the text model applies interleaved M-RoPE on the image grid with a per-sequence rope delta; **LoRA applies on image requests** (#2097: image-embedding rows and the text rows after them go through the same adapted layers; the ViT is never adapted), no MTP/DFlash on an image sequence (the engine disables MTP); CUDA text-side image input is **build-verified only** (no NVIDIA GPU reachable). See [INKLING2.md](INKLING2.md#12d-bonsai-25-27b-vision-the-qwen3-vl-mmproj-issue-2073-epic-2071). **Vulkan PTQ1_0 all-row LM head (#2081, fixed):** the untiled PTQ1_0 GEMM costs ~6 ms per head row on a 248k vocabulary, and a perplexity window's all-row head is one un-budgeted submission, so windows of 512+ rows intermittently ended in VK_ERROR_DEVICE_LOST (the BF16 GDN gates were not the cause). The head is now split into 128-row submissions (`DOTLLM_VK_PTQ1_HEAD_ROWS`, 0 = off), bit-identical. A tiled PTQ1_0 prefill GEMM would be faster still. **Vulkan PTQ1_0 tiled prefill GEMM (#2096):** with cooperative matrix and native wave64 (Strix), PTQ1_0 projections prefilling n >= 9 rows run a 128x128 coopmat tile (`matmul_ptq1_0_f32_gemm_coopmat128.comp`, BK=32, packed blocks decoded in LDS, no expansion; `DOTLLM_VK_PTQ1_GEMM_LEGACY=1` restores the untiled kernel, `DOTLLM_VK_PTQ1_TILED_MIN_N` moves the threshold). Bonsai 2.5 27B PTQ1_0, Strix, one process per run: prefill 211 / 220 / 221 tok/s at 512 / 1K / 3K rows (3 reps each, ranges in the PR), against 8.5 / 10.5 / 10.6 tok/s for the untiled kernel (single cold rep). Perplexity (wikitext-2, first 2048 tokens) is unchanged: 10.9783 tiled vs 10.9793 untiled at ctx 512, 8.2296 vs 8.2306 at ctx 1024 (the F16 activation cast, +0.009 %). PTQ1_0 models also start the prefill submission budget from a slow prior at 0.6 s (`DOTLLM_VK_SUBMIT_BUDGET_MS` overrides), cap untiled-kernel forwards at 128 rows and its LM-head slices at 64 rows, and pre-run both pipelines at load, so engine-driven prefill stays under it (longest measured 0.70 s tiled, 0.87 s untiled). **Untiled direct all-row forwards (#2109):** a direct all-row forward (the perplexity harness) bypasses the 128-row engine chunk and used to run 1.54 s single-layer submissions at 1024 rows on the untiled arm; the untiled FFN GEMMs are now sliced across submissions (256 rows each, `DOTLLM_VK_PTQ1_GEMM_ROWS`, 0 = off, bit-identical, one layer per submission): longest submission 462 ms at 768 rows and 674 ms at 1024 (Strix, Bonsai 2.5 27B, legacy untiled arm). **Token mixer (#2123):** the mixer projections (GDN qkv/gate/out, attention q/k/v/o) are now sliced the same way (bit-identical, same knob). Measured on the untiled arm, Bonsai 2.5 27B, Strix: with the 256-row slices the longest layer submission is under 0.23 s at 512, 1024, 2048 and 3072 rows; the longest of all is the already-split LM head (0.50 s at 512 rows, 0.60 s at 2048, 0.67 s at 3072). The GDN scan and attention are not sliced (their kernels take whole buffers with no row offset); timed in their own submissions they are small: scan 3 / 4 / 7 ms and attention 5 / 15 / 37 ms (about n^2.2) at 1024 / 2048 / 3072 rows, so attention extrapolates to about 0.17 s at 6144 rows. A forward above 6144 rows still warns (the fit past 3072 is not measured). The longest submission is the LM head: its fixed 64-row slices take 0.38 / 0.40 / 0.47 s at 1024 / 2048 / 3072 rows (the growth tracks the size of the all-row logits buffer being written, not a readback: the last slice, which is followed by the download, is no slower). The tiled arm is unaffected. **GDN gates (#2082):** Bonsai 2.5 declares `ssm_alpha`/`ssm_beta` F32 with exactly-BF16 values. Vulkan narrows them to BF16 by default, never at a device-memory cost: a gate DirectStorage takes is loaded into a transient device buffer and narrowed by a device kernel (no host copy); a gate the zero-copy host import aliases stays an alias; a gate that would be staged anyway is narrowed on the host. `DOTLLM_VK_GDN_GATE_BF16_NARROW=1` forces host narrowing, `=0` turns it off; prefill logits are bit-identical in every mode, while decode and verify differ only in the GEMV summation order (greedy ids identical; teacher-forced 256-step decode on Bonsai 2.5: mean KL about 8e-10, max |logit difference| 6e-3). CUDA narrowing is opt-in (`DOTLLM_CUDA_GDN_GATE_BF16_NARROW=1`, build-verified only). **Variants (#2105):** the abliterated Bonsai 2.5 27B builds in the variants index (`--variant abliterated`: OS-Software Heretic first, kelsey1337 second, both PQ2_0-mtp) keep the stock header, tensor types, MTP head and mmproj, so they run on every device that runs the stock file (measured on CPU and Vulkan in #2102; CUDA build-verified only, like the stock model); kelsey's file returned empty greedy replies on some prompts. **Vulkan PTQ1_0 small-n verify GEMV (#2094):** 2..8 rows (MTP/DFlash verify) read the packed trits once in `matmul_ptq1_0_f32_gemv_multicol_N` instead of the untiled GEMM: a 4-row verify 444 -> 178 ms (plain token 137 ms), MTP on Bonsai 2.5 PTQ1_0 from 0.7-0.9x to 1.3-2.1x of plain (ungated; the Vulkan hybrid-dense host now has an MTP-first gate prior, default-gate runs 1.3-2.0x), greedy text identical; the PQ2_0 verify already used its multi-column GEMV. **Adapter variants (#2111):** `--variant abliterated:atomicchat-lora` / `:gyr0zepp-lora` serve the stock PQ2_0-mtp plus that adapter under its own model id (CPU and Vulkan measured; CUDA not run; index entries are PQ2_0-mtp only; see [LORA.md](LORA.md#adapter-variants-in-the-model-index-2111)). |
| SmolLM3 | `SmolLM3` | Partially-Optimised† | Basic | Partially-Optimised† | GQA with NoPE layers. Long-context YaRN: CPU yes, not applied by the generic Vulkan host. CUDA dequantizes to F32 on every call. |
| Gemma | `Gemma` | Partially-Optimised† | Basic | Partially-Optimised† | GQA. Synthetic / parity evidence only on all backends. |
| Gemma 2 | `Gemma2` | Partially-Optimised† | Basic | Partially-Optimised† | Alternating sliding window, soft-caps. Synthetic evidence only on GPU; no recorded CPU throughput. |
| Gemma 3 | `Gemma3` | Partially-Optimised† | Basic | Partially-Optimised† | 5:1 sliding window:global, dual RoPE, QK-norm. No recorded throughput. Text only. |
| Gemma 3n | `Gemma3n` | Basic | None (CLI); library `?` | None | CPU safetensors only (no GGUF mapping), F32. Text only. CUDA has no implementation and no load refusal, so a library load is `?`. |
| Gemma 4 (E2B / E4B / 26B) | `Gemma4` | Partially-Optimised | Basic | Highly-Optimised | Sliding window, shared KV, per-layer embeddings, MoE (26B). MTP drafter on Vulkan only. CPU dense PLE projections are F32. CUDA: only dense E2B/E4B usable; MoE has no KV cache. Vulkan record is dense E4B. |
| DiffusionGemma | `DiffusionGemma` | Partially-Optimised | None | Partially-Optimised | Block (masked-canvas) diffusion. CUDA cannot run the non-causal mask. Vulkan is slow (0.29 tok/s on 26B). |
| BitNet b1.58 | `BitNet` | Partially-Optimised† | Partially-Optimised | Highly-Optimised | Ternary I2_S, incl. ternary MoE. CUDA native decode, prefill dequantizes to F16. Vulkan record (gfx1151, BitNet 2B I2_S): pp512 ~2230 tok/s (was ~278), decode ~91 (1e3ca091). |
| OpenAI gpt-oss | `GptOss` | Partially-Optimised | Basic | Highly-Optimised | Sliding/dense alternation, attention sinks, YaRN, MXFP4 MoE. CPU expert GEMV is per-token. CUDA dequantizes MXFP4 experts per call; synthetic evidence only. Vulkan record is prefill. |
| IBM Granite (dense 3.x / 4.x) | `Granite` | Highly-Optimised | Partially-Optimised / Basic | Highly-Optimised | GQA with scalar multipliers. CUDA tier depends on the scalars: attention-only (e.g. TwIL-8B) takes the optimised path, full-scalar models the F32 forward. Vulkan deep decode is 0.41-0.87x llama.cpp; CPU prefill 0.45-0.66x. |
| OLMo 2 | `Olmo2` | Partially-Optimised† | Basic | Partially-Optimised† | Whole-projection QK-norm. OLMo 3 is refused. |
| Qwen 4 experimental (incl. Edge0) | `Qwen4Exp` | Partially-Optimised† | Basic (RTX 3060-verified on synthetic fixtures) | Highly-Optimised | Gated DeltaNet + QSA sparse attention + MoE. MTP on CPU, Vulkan and CUDA. No DFlash, pipeline multi-GPU or vision tower. CPU is a reference forward. Qwen4-35B-A3B (unsloth UD-Q4_K_M, 40 layers, 256 experts; #2229): CPU 7 tok/s decode, Vulkan (Strix Halo) pp512 970-1000 on real text (534 before #2239) / pp2048 1124-1174 / tg128 37.8 tok/s vs llama.cpp master Vulkan pp512 1091 on random ids (11 ms real-text penalty), pp2048 1094 / tg 45.7;  KL vs llama.cpp CPU 0.022 (CPU) / 0.026 (Vulkan), top-1 93%. Vulkan K/V is F16 by default (#2239 P1; `q8_0` opt-in, #2254) with a dense F16/Q8_0 flash kernel below the QSA budget: attention core 24 ms at pp2048 (llama.cpp ~45), pp2048 1.13-1.15x the old F32 path. Decode deep in a context (#2239): grouped QSA gather, parallel score / top-k, fused indexer projection; 1-row decode 22.9 ms at 8K / 22.7 at 16K (was 23.5 / 23.8) vs llama.cpp tg32 23.8 / 24.2 ms. Packed Q8_0 shared experts prefill (above 16 rows) as one fused int8-coopmat gate+up+SwiGLU dispatch (#2239 P4, on by default on this host only; `DOTLLM_VK_SHARED_CM1=0/1/2` forces a mode on every host, the Qwen3.5/3.6 default follows its own measurement, #2281). Class-B Q4_K routed gate/up prefill runs the int8-coopmat grouped GEMM (#2239 P8, on by default on this host only, ~1-2% pp512/pp2048; KL unchanged; `DOTLLM_VK_MOE_CM1_GATEUP=0` opts out, `=1` opts in on other hosts). Auto-attaches the `MTP/` head. **CUDA (#2168)**: the QSA gather for 1-15 rows (decode, MTP verify) on the F16 cache reads each K/V row once per KV head (#2239, #2283; `DOTLLM_CUDA_QSA_GQA=0` opts out; the Q8_0 cache keeps its per-head gather), KL 0.0195-0.0198 vs the 0.0389 gate; runs on the Qwen3.5 hybrid host's building blocks (stock GGUF only; RTX 3060: synthetic-fixture parity incl. the UD-Q4_K_M weight mix, 2026-12-05); 12 GB cards: routed experts on the CPU leg (`--cpu-moe` / `--n-cpu-moe` / auto, #2184), Qwen4-35B-A3B UD-Q4_K_M runs on an RTX 3060 with 27 of 40 layers' experts on the CPU. **TurboQuant KV (#2299)**: `--cache-type-k/-v tq1`..`tq8` (same value for K and V) runs in place on CPU, Vulkan and CUDA, MTP head included, opt-in (F16 stays the default); tq8 and tq4 are the tested widths (10,320 / 5,200 vs 20,480 B/token), the others are accepted untested; tq4 quality is not yet gated and startup warns below 8 bits; `serve` needs no `--no-paged`. Edge0 is refused (not yet validated). K/V is F16 by default; `DOTLLM_CUDA_QWEN4EXP_KV=q8_0` opts into Q8_0 K/V read in place (10,880 vs 20,480 B/token, -46.9 %, #2254): KL vs the llama.cpp CPU oracle f16 0.0229 / 0.0187, q8_0 0.0257 / 0.0185 (wiki-c256 / 8K, gate 0.0389), pp512 about 0.8x of F16, decode neutral; the opt-in is for long context on 12 GB cards. **CUDA 35B on 12 GB (#2292)**: the prefill chunk (2048..128 rows) is chosen by allocating it, so long prompts no longer run out of memory; on an RTX 3060 with 27 of 40 CPU-expert layers it picks 512 rows, pp2048 176 tok/s (llama.cpp CUDA 428 at ub 2048, different prompt ids), KL vs llama.cpp CPU 0.023 at c256 and 0.019 at 8K. **CUDA MTP (#2185)**: the separate `MTP/mtp-*.gguf` head attaches (auto-detected sibling or `--mtp-head`), checkpoint + replay rollback, head routed experts on the device or, when they do not fit next to the trunk, on the CPU leg (`DOTLLM_MTP_HEAD_EXPERTS=auto|gpu|cpu`); RTX 3060 with 27 CPU-expert layers: acceptance 62-86% but no net speed-up over plain decode (verify rows are CPU-leg bound), see [SPECULATIVE.md](SPECULATIVE.md#qwen4exp-mtp-head-on-cuda-issue-2185). **Edge0 on CUDA (#2183)**: the strata pack is read in place on the host (BF16 router, Q3_K / IQ4_NL expert records; never resident on the GPU) with D / U (Q8_0) on the device per layer, or whole layers on the host when D / U do not fit (`--n-cpu-moe` / auto); synthetic-fixture parity vs the CPU model on an RTX 3060, real pack not yet run on CUDA; no GPU Q3_K expert kernel, expert/router LoRA refused (#2260). The Edge0 MTP head is not supported on CUDA (refused by name); hidden-state taps refuse by name. **N-gram (PLE) branch on the device (#2239)**: the host copies only the needed packed table rows before the forward (1152 B/token), the device decodes them and runs projections, gate, conv and the residual add; default on for Vulkan (`DOTLLM_VK_Q4E_PLE_DEVICE=0` opts out) and CUDA (`DOTLLM_CUDA_Q4E_PLE_DEVICE=0` opts out), see [QWEN4EXP_PLE_TABLE.md](QWEN4EXP_PLE_TABLE.md#the-branch-on-the-device-2239-host-get_rows-device-does-the-rest). See [CUDA.md](CUDA.md#qwen4-exp-qwen38-flash-next-cuda-host-2168). |
| Xiaomi MiMo-V2 / V2.5 / V2.6 | `MiMoV2` | Partially-Optimised† | None | Highly-Optimised | Sliding window + sinks, MoE, K/V head dims differ (CPU pads V to K width). MTP head ignored. |
| Recursive Flint | `Flint` | Partially-Optimised† | Highly-Optimised | Highly-Optimised | Sliding + full (NoPE) layers, sinks, MoE. CUDA is Highly-Optimised for Q4_1, with CPU/GPU hybrid offload (needed on 12 GB). |
| GLM-4.5 MoE (Air, REAP) | `Glm4Moe` | Partially-Optimised† | None | Highly-Optimised | GQA + MoE. No MTP. Vulkan decode behind llama.cpp. CPU: rejected as a draft model. |
| Liquid LFM2-MoE (GGUF `lfm2moe`) | `Lfm2Moe` | Partially-Optimised† | Partially-Optimised | Highly-Optimised | Short-conv + GQA hybrid, MoE. Vulkan record (LFM2.5): tg ~96, pp512 ~2.0k tok/s (was 56 / 1.0k before native Q4_0; #1018, PR #1019). LoRA: CPU, Vulkan and CUDA apply conv / attention / dense-FFN / router / routed-expert sites (#2167, #2210; CUDA build-verified, RTX 3060 run pending). No MTP/DFlash. CUDA evidence is synthetic. |
| Liquid LFM3 | `Lfm3` | Highly-Optimised | Basic (RTX 3060, synthetic fixtures) | Highly-Optimised | Short-conv + sliding/global GQA. No recurrent snapshots on Vulkan. **CUDA (#2169)**: own host, F16 K/V read in place, conv-state checkpoint (so speculation is not blocked there, unlike CPU and Vulkan, #2032), synthetic fixtures only, verified on an RTX 3060 at 92f7e1788 (`CudaLfm3ParityTests` 24/24, `CudaLfm3LoraTests` 40/40; no real-weight run, no throughput numbers, #2189); runtime LoRA on all 10 `Lfm3LoraSites` (conv, attention incl. the gate logits, dense FFN) through the fused F16 delta kernel, any rank, stage-1 tmp BF16 by default. See [CUDA.md](CUDA.md#liquid-lfm3-cuda-host-2169). Draft / prompt-lookup speculation on CPU: `?` [3]. CPU prefill 0.28-0.41x llama.cpp. |
| ricursiveAI Ripple | `Ricursive` | None | None | None | Config and tokenizer only; no forward pass. |
| OVHcloud Olala | `Olala` | Partially-Optimised† | Implemented, unverified on hardware (#1984; the pre-LoRA forward was measured on the RTX 3060, PR #1987) | Highly-Optimised | Mamba-3 MIMO + differential tensor-product attention + latent MoE. No MTP, paged KV or batching. CPU draft / prompt-lookup speculation: `?` [3]. |
| Thinking Machines Inkling 2 (Inkling-2-Mini) | `Inkling2` | Partially-Optimised | None | Highly-Optimised | Looped MoE (3 passes over layers 6-17) with depth mixing, relative-position attention with sinks, short convs. NVFP4 / Q8_0 read in place on both. CPU is a reference forward (scalar attention / mix / convs; `loop_msg_query` widened per visit; 22.8 / 9.8 tok/s prefill / decode). Vulkan (#2034): ring KV on local layers, F16 or q8_0 KV; 81-95 / 26.5-28.8 tok/s (llama.cpp comparison: INKLING2.md section 11). CUDA refuses. Vision tower (image input) and DSpark drafter on CPU and Vulkan. Runtime LoRA on CPU and Vulkan (#2143): every linear site on every loop pass, any rank, image + LoRA; **vision-tower / projector sites (#2170)** apply on both too (CPU tower and Vulkan ViT; vision-only adapters are tested end to end; a mixed text + vision adapter is not yet tested on Inkling 2); DSpark does not run under an adapter; CUDA has no Inkling 2 forward. No prefix-cache snapshots. See [INKLING2.md](INKLING2.md). |
| Z.ai GLM-5.3-Flash (`glm5next`) | (none yet) | None | None | None | Planned. KDA linear attention + DSA sparse MLA. |
| Gemma 4 MTP drafter | `Gemma4Assistant` | N/A | N/A | N/A (drafter) | Not a standalone model. Attaches to a Gemma 4 trunk on Vulkan only (limited validation); CPU and CUDA have no drafter support. Standalone CPU load is `?`. |
| BERT-class encoder | `Bert` | Highly-Optimised | None | Highly-Optimised | Embedding only (tiers rate the encoder forward). See [EMBEDDINGS.md](EMBEDDINGS.md). Runtime LoRA on q/k/v/o and FFN up/down on CPU and Vulkan (#2163, [LORA.md](LORA.md#embedding-encoders-bert-nomic-bert-embeddinggemma-2163)); `dotllm embed --lora`, `/v1/embeddings` `lora_adapter`. |
| nomic-bert encoder | `NomicBert` | Highly-Optimised | None | Highly-Optimised | Embedding only. `serve` needs an explicit `--device vulkan`. Runtime LoRA on CPU and Vulkan (fused `Wqkv` adapters split into q/k/v, #2163). |
| nomic-bert-moe encoder | `NomicBertMoe` | Partially-Optimised† | None | Highly-Optimised | Embedding only, MoE. Needs an explicit `--device vulkan`. Runtime LoRA on the attention linears only (an FFN / expert entry is refused by name, #2163). |
| EmbeddingGemma encoder | `GemmaEmbedding` | Highly-Optimised | None | Highly-Optimised | Embedding only, bidirectional sliding window. Vulkan `serve` path is `?`. Runtime LoRA on q/k/v/o and FFN gate/up/down on CPU and Vulkan (#2163; the post-pooling dense heads are not adapted). |

Notes on issues found by code reading. Only note 1 has been reproduced (and is fixed); 2 is suspected and **not
reproduced**; 3 is guarded but not reproduced:

1. Fixed (#2030): draft-model speculation read one logit row per drafted token from targets that return only the last
   row. It now requires `MaxAllRowLogitsLength` > 1, like prompt lookup. The dense Vulkan host, which over-read the same
   way (it crashed), widens its row limit. The dense CUDA host can also return up to 8 rows (not its Gemma or MLA
   forwards), but on an RTX 3060 those rows changed greedy output (#2085), so it now refuses speculation and decodes
   plain unless `DOTLLM_CUDA_SPECULATION=1` (#2091). Targets that stay at one row (Mamba-3, the CUDA pipeline, the CUDA
   hybrid hosts) load no draft model, say so, and decode plain.
2. For GGUF `qwen2moe`, the CPU quantized-expert path appears to load no shared-expert branch (#2031).
3. A recurrent target with no state checkpoint (Mamba-3, LFM3 on CPU and Vulkan (the CUDA LFM3 host has one, #2169), Olala, Inkling 2, CUDA LFM2-MoE, CUDA Nemotron-H and the
   CUDA/CPU hybrid Qwen3.5 host, among others) cannot undo a rejected draft. Draft models and prompt lookup are now
   refused there, with a message (#2030 review). This was found by code reading and is tested with a stand-in model, not
   reproduced on these models (#2032). MTP speculation is not covered by this check.

### LoRA runtime adapters (#2108)

No model silently ignores a LoRA adapter: one that cannot apply it refuses (engine exception, server HTTP 400 `lora_not_supported`, CLI one-line error).
Per model class and backend the answer is **applies** or **refuses**. The full table, the admission rule and the known gaps are in
[LORA.md](LORA.md#lora-support-matrix-and-the-no-silent-drop-rule-2108); the architecture summary is:

| Architecture(s) | CPU | CUDA | Vulkan |
|---|---|---|---|
| Plain-GQA dense-host architectures (Llama, Mistral, Phi, Qwen, Granite with foldable scalars, BitNet, ...) | applies | applies (the uncached IQ-quant high-precision forward too since #2143, which refused per call before; build-verified, RTX 3060 run pending) | applies |
| MLA (`DeepSeekV2`, `DeepSeekV3`) | applies | applies the MLA attention sites (q_a / q_b / q / kv_a_proj_with_mqa / kv_b / o, #2143) and the dense-FFN sites on the checkpoints CUDA loads (softmax-routed DeepSeek-V2). **Gap:** GLM-4.7-Flash and DeepSeek-V3 are refused at load on CUDA (Device support above), so no adapter runs on them there; RTX 3060: `CudaTransformerMlaLoraTests` 68/68 | applies, any rank (`kv_a_proj_with_mqa`, and `kv_b_proj` on the absorbed path through its absorbed product, #2158) |
| MoE on the dense host (`Mixtral`, `QwenMoe`, `GraniteMoe`, `GptOss`, `Glm4Moe`, `MiMoV2`, `Flint`) | applies (routed experts, router, shared expert and shared gate; several shared experts through the fused `mlp.shared_experts.*` sites; BitNet I2_S MoE layers: router and routed experts; #2143) | applies attention, dense-layer FFN, routed experts, router and shared sites, several shared experts (fused sites) and BitNet I2_S MoE layers (#2143; RTX 3060 runs: dense suite 38/38, multi-shared / BitNet suite green at 9c0fb96e except one BitNet DropScale fixture, fixed afterwards, rerun pending) | applies routed experts (router / shared sites: see LORA.md) |
| `Gemma`, `Gemma2`, `Gemma3` | applies | applies (#2160) | applies |
| `Gemma4`, `DiffusionGemma` | applies | applies q/k/v/o and the dense gate/up/down, F16 factors, any rank (#2159; routed-expert, router, region-scoped and self-conditioning entries refused by name, work to do in #2236; RTX 3060 rerun pending at the PR's final head) | applies the same sites, F16 factors, any rank, validated on gfx1151 (18/18 Gemma 4 LoRA tests; #2159; routed-expert, router, region-scoped and self-conditioning entries refused, work to do in #2236) |
| `Olmo2`, `SmolLM3`, Granite with non-foldable scalars | applies | applies (#2160) | applies |
| `Qwen3HybridDense` (Bonsai 2 / 2.5) | applies; plus vision-tower / projector sites on the CPU Qwen3-VL tower (#2170) | applies (also on a `--gpu-layers N` CUDA/CPU split, both halves, #2143); vision sites via the CPU tower (CUDA has no vision encoder) | applies; plus vision sites native in the Vulkan ViT (#2170) |
| `Qwen3MoeHybrid` | applies (experts, GDN, attention, shared expert, router `mlp.gate`, shared-expert gate vector; #2121, #2131) | applies (same sites incl. the router / gate-vector hooks; RTX 3060: 91/91 at `1f99a40a`) | applies (same sites; any rank; #2121, #2131, #2143) |
| `Qwen4Exp` | applies (QSA, GDN, routed experts, shared expert, router, shared-expert gate, gated-residual mixers; #2252) | applies (same sites; #2168, #2252) | applies (same sites; any rank; #2161, #2252) |
| `Lfm2Moe` | applies (router + experts included, #2210) | applies (#2210; RTX 3060 36/36 at 4e9c9366) | applies conv / attention / dense-FFN / router / routed experts (#2210; any rank) |
| `Inkling2` | applies (every linear site incl. router, experts and loop controllers; image + LoRA; #2143) | None (no CUDA model) | applies (same sites, any rank, image + LoRA; #2143) |
| `NemotronH`, `NemotronHMoe` | applies (Mamba2 in/out, attention, dense FFN, router, routed and shared experts, LatentMoE; state and KV bound to their adapter; #2143) | applies (same sites; resident expert layers on the device path, offloaded / `--cpu-moe` layers on the host path, #2227; #2143) | applies (same sites, any rank; NVFP4-scaled or unscaled SSM projections, #1038; #2143) |
| `Mamba3` | applies (`in_proj`, `out_proj`; #2164) | applies (same sites; RTX 3060 at `08dbe4724`: kernel 23/23, model 24/24) | applies (same sites, any rank; Radeon 8060S at `08dbe4724`: 28/28) |
| `Olala` | refuses (separate agent, #2143) | applies every linear site incl. router, shared and routed experts, any rank (**implemented, unverified on hardware**, #1984) | refuses (separate agent, #2143) |
| `Lfm3` | applies (#2199) | applies, verified on an RTX 3060 on synthetic fixtures (#2169) | applies (#2204) |
| Encoders (`Bert`, `NomicBert`, `NomicBertMoe` (attention sites only), `GemmaEmbedding`) | applies (#2163) | None | applies (#2163; any rank) |

Before #2200, a Hugging Face PEFT directory with `q_proj` / `k_proj` sites, loaded onto a llama.cpp GGUF of Llama, Mistral, Mixtral, Granite, Granite-MoE,
SmolLM3 or LLaDA, was silently applied to the wrong q/k rows on every backend: llama.cpp's converter permutes those rows and the loader did not. An adapter GGUF
on a safetensors base of the same families had the reverse problem. Results from such runs before #2200 are wrong. Both cases now convert the rows, and an
adapter whose q/k row order does not match the model is refused. See [LORA.md](LORA.md#peft-adapters-on-llamacpp-gguf-bases-qk-row-order-2200).

## Matrix

| Architecture | Enum | Tokenizer | RoPE | KV-cache | MoE | Required config fields | Verified on | Notes |
|---|---|---|---|---|---|---|---|---|
| Meta Llama | `Architecture.Llama` | HF tokenizer.json (BPE + ByteLevel) | RoPE Norm (interleaved pairs) | GQA | no | `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `intermediate_size`, `vocab_size`, `max_position_embeddings`, `rope_theta`, `rms_norm_eps`, `tie_word_embeddings` | `verified: real weights` (CPU + Vulkan) — TinyLlama-1.1B-Chat-v1.0 (2.1 GB, CPU `TinyLlama_11B_LoadsAndForwardsEndToEnd`; Vulkan `TinyLlama_VulkanForward_MatchesCpuReference_OnEightDecodeSteps`); Llama-3.2-1B-Instruct.Q8_0 GGUF (1.3 GB, Vulkan `Llama32_1B_Q8_0_VulkanForward_MatchesCpuReference`); Bielik-1.5B-v3.0 Q4_K_M GGUF (Vulkan `Bielik15B_Q4_K_M_VulkanForward_MatchesCpuReference`); Llama-3.1-8B-Instruct IQ4_XS GGUF (~4.5 GB, Vulkan `Llama31_8B_IQ4_XS_VulkanForward_MatchesCpuReference` when `DOTLLM_LLAMA31_8B_IQ4_XS_GGUF` is set — exercises the IQ4_XS native matmul kernels); Llama-3.1-8B-Instruct IQ1_S GGUF (~2.0 GB if available, Vulkan `Llama31_8B_IQ1_S_VulkanForward_MatchesCpuReference` when `DOTLLM_LLAMA31_8B_IQ1_S_GGUF` is set — exercises the IQ1_S native matmul kernels) | Dense SwiGLU, standard `q/k/v/o_proj`, `mlp.{gate,up,down}_proj`. GGUF `general.architecture = llama`. |
| Meta Llama | `Architecture.Llama` | HF tokenizer.json (BPE + ByteLevel) | RoPE Norm (interleaved pairs) | GQA | no | `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `intermediate_size`, `vocab_size`, `max_position_embeddings`, `rope_theta`, `rms_norm_eps`, `tie_word_embeddings` | `verified: real weights` (CPU + Vulkan) — TinyLlama-1.1B-Chat-v1.0 (2.1 GB, CPU `TinyLlama_11B_LoadsAndForwardsEndToEnd`; Vulkan `TinyLlama_VulkanForward_MatchesCpuReference_OnEightDecodeSteps`); Llama-3.2-1B-Instruct.Q8_0 GGUF (1.3 GB, Vulkan `Llama32_1B_Q8_0_VulkanForward_MatchesCpuReference`); Bielik-1.5B-v3.0 Q4_K_M GGUF (Vulkan `Bielik15B_Q4_K_M_VulkanForward_MatchesCpuReference`). Q2_K + Q3_K Vulkan kernels also shipped this branch — synthetic-fixture parity only; real-weight Q2_K (DeepSeek-Coder-V2-Lite-Q2_K) and Q3_K (Bielik / Llama-3 Q3_K_M) gates pending checkpoint download. See [docs/QUANTIZATION.md](QUANTIZATION.md) Vulkan coverage table for the per-format kernel matrix. | Dense SwiGLU, standard `q/k/v/o_proj`, `mlp.{gate,up,down}_proj`. GGUF `general.architecture = llama`. |
| Mistral AI | `Architecture.Mistral` | HF tokenizer.json (BPE + ByteLevel or SPM) | RoPE Norm | GQA, optional `sliding_window` | no | Same as Llama plus optional `sliding_window` | `verified: tiny-random` (config only) — `HfConfigExtractorTests.Mistral_UsesNormRoPE`; `verified: real weights (gated)` — Mistral-7B-Instruct-v0.2.Q4_K_M GGUF via Vulkan `Mistral7B_Q4_K_M_VulkanForward_MatchesCpuReference` when `DOTLLM_MISTRAL_7B_Q4_K_M_GGUF` is set or the conventional cache path exists | Routes through the same `LoadLayer` path as Llama; GGUF `general.architecture = mistral` (or `mistral3`). |
| Microsoft Phi | `Architecture.Phi` | HF tokenizer.json (BPE + ByteLevel) | RoPE NeoX (non-interleaved) | GQA | no | Llama set plus `architectures[0]` starting with `phi` or `model_type` in `{phi, phi2, phi3}`. `tie_word_embeddings` defaults to true. | `verified: real weights` (CPU + Vulkan) — Phi-3.5-mini-instruct (7.6 GB, CPU `Phi35Mini_LoadsAndForwardsEndToEnd`; Vulkan `Phi35Mini_VulkanForward_MatchesCpuReference_OnEightDecodeSteps`) | Fused tensors: `self_attn.qkv_proj.weight [Q+K+V, H]` and `mlp.gate_up_proj.weight [2*I, H]` are split at load time into independent F32 slabs (see `SplitFusedProjection`). |
| Alibaba Qwen | `Architecture.Qwen` | HF tokenizer.json (BPE + ByteLevel) | RoPE NeoX | GQA, optional `sliding_window` | no | Llama set plus optional `head_dim` (Qwen3). Qwen2/3 commonly ship `q/k/v` biases; Qwen3 ships per-head `q_norm`/`k_norm` RMSNorms. | `verified: real weights` (CPU + Vulkan) — Qwen2.5-0.5B (999 MB, CPU `Qwen25_0_5B_LoadsAndForwardsEndToEnd`; Vulkan `Qwen25_0_5B_VulkanForward_MatchesCpuReference_OnEightDecodeSteps`) | `ResolveOptionalBias` picks up Qwen2 biases; `ResolveOptionalNorm` picks up Qwen3 QK-norms. `tied_embeddings=true` typical for small SKUs. |
| DeepSeek (legacy) | `Architecture.DeepSeek` (**obsolete**) | GGUF tokenizer only (no HF safetensors dispatch) | RoPE | GQA (no MLA) | no | GGUF `general.architecture = deepseek` only | `legacy placeholder` — no working forward path. `TransformerArchitecture.CreateModel` throws for the pre-V2 arch, but no caller of that class was found at the 2026-11-26 review, so the real load path does not refuse it (see Device support). | Kept for GGUF metadata parsing back-compat. New checkpoints land on `DeepSeekV2`/`DeepSeekV3`; this variant is intentionally not a capability claim. |
| DeepSeek-V2 | `Architecture.DeepSeekV2` | HF tokenizer.json (BPE + ByteLevel) | RoPE Norm + YaRN softmax mscale² + ramped frequency rescaling (long context >4K) | **MLA Phase A / B / C — Phase C (hybrid latent + absorbed decode) is now the loader default for both HF and GGUF**, with Phase A retained as the numerical oracle. Vulkan runs absorbed latent MLA (#913, `VulkanWeights.UseAbsorbedMla`) and otherwise the Phase A expanded cache | yes: routed + multi-shared expert; `first_k_dense_replace` dense prefix | Llama set plus MLA block (`kv_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`, optional `q_lora_rank`), MoE block (`n_routed_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `n_shared_experts`, `first_k_dense_replace`), optional `rope_scaling` | `verified: real weights` (CPU + Vulkan) — DeepSeek-V2-Lite (30 GB BF16 SafeTensors CPU `DeepSeekV2Lite_LoadsAndForwardsEndToEnd` + `_LogitsMatchPyTorchReference` short-prompt + `_LongContext_LogitsMatchPyTorchReference` 4920-token ramped-YaRN — both within `DriftTolerances.Tight`); DeepSeek-V2-Lite-Q4_K_M GGUF (10.4 GB, Vulkan `DeepSeekV2Lite_Q4_K_M_VulkanForward_MatchesCpuReference` 19m 27s end-to-end). The HF SafeTensors path on Vulkan self-skips on hosts where the F32-expansion would exceed the configured budget (default 24 GB; override via `DOTLLM_VULKAN_F32_EXPANDED_BUDGET_GB`) | Attention routes through `LoadDeepSeekMlaLayer` → `MlaLayerWeights`; scalar `MlaAttention` kernel with optional cache pointers. `MlaExpandedKvState` caches expanded K_nope / V / K_pe across calls (Phase A); `MlaLatentKvState` stores compact `c_kv + k_pe` per token (Phase B/C). Phase C wires expand-to-MHA on prefill + absorbed MQA-style read on decode through the SAME latent cache (commit `5b2add7` merged `feature/mamba-3-phase-c`). Loader default to Phase C at `4b54a72` (HF) + `4724397` (GGUF). |
| DeepSeek-V3 | `Architecture.DeepSeekV3` | HF tokenizer.json (BPE + ByteLevel) | RoPE Norm with optional YaRN | MLA | yes: sigmoid-router top-k, multi-shared expert | Same as DeepSeek-V2. Router discriminator is `architectures[0] = DeepseekV3ForCausalLM` or `model_type = deepseek_v3`. | `verified: tiny-random` — `yujiepan/deepseek-v3-tiny-random`, `katuni4ka/tiny-random-deepseek-v3` (same test) | Same attention path as V2; V3's node-level aux-loss-free routing + sigmoid scoring are V3-specific MoE refinements. No real-weight forward run in CI. |
| Zhipu GLM-4.5 MoE (Air, REAP) | `Architecture.Glm4Moe` (GGUF `glm4moe`) | GGUF BPE `pre = glm4` (151552 vocab); HF tokenizer.json | RoPE NeoX, partial (`rope.dimension_count` 64 of 128 = `partial_rotary_factor` 0.5), theta 1e6 | GQA 96q/8kv, head_dim 128, Q/K/V bias, no O bias, no QK-norm on Air (GLM-4.5 355B: per-head QK-norm, `use_qk_norm`) | yes: 128 routed (96 in REAP) top-8, sigmoid + `exp_probs_b` selection bias (noaux_tc), renormalised weights, scale `routed_scaling_factor`, 1 ungated shared expert, layer 0 dense, 1 NextN layer counted in `block_count` | `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `partial_rotary_factor`, `n_routed_experts`, `n_shared_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `first_k_dense_replace`, `num_nextn_predict_layers` | CPU: verified (#1599) - HF transformers F32 logits within 5e-7 on a synthetic GGUF (head_dim 16 and the real head_dim 128 / rope 64 over 300 positions) and REAP-82B IQ4_XS vs llama.cpp CPU (8 x 512 wikitext: PPL 11.76 vs 11.75, mean KL 0.027-0.035, top-1 95%; dotLLM vs itself under an activation-precision change is the same 0.031 / 95%, i.e. the model's sensitivity floor). Vulkan (#1600, partial): REAP-82B IQ4_XS runs fully packed (0 widened tensors, 42.9 GiB resident = 1.001x the trunk tensor bytes, F16 KV); KL vs llama.cpp CPU 0.031 / top-1 95.1% / PPL 11.753 vs 11.747 (the same floor as the CPU path); synthetic Q8_0 parity vs CPU incl. 6-expert and hd128 shapes; pp512 248-256 tok/s, tg128 16.3, tg@8K 5.4 (llama.cpp Vulkan 221-304 / 23.3 / 19.5; levers #1612-#1614). CUDA and the Vulkan pipeline/hybrid hosts refuse (`NotSupportedException`); no NextN/MTP yet | `glm4moe`; Air 106B/12B. Separate from GLM-4.7-Flash (`deepseek2`, MLA). Tool calls `GlmToolCallParser`; chat template / `enable_thinking` / reasoning split / tool calls verified on REAP IQ4_XS CPU (#1604, see TOOL_CALLING.md). See MODEL_CONFIG.md `glm4moe` for the settled GGUF keys / tensor names. |
| ricursiveAI Ripple (65B-Preview) | `Architecture.Ricursive` (GGUF `ricursive`, HF `RicursiveForCausalLM`) | GGUF BPE `model = gpt2`, `pre = dbrx` (cl100k / OLMo, 100352 vocab); **no BOS** (forced for the arch: the AtomicChat GGUF has no `add_bos_token` key); EOS/EOG = `<\|im_end\|>` 100265 + `<\|endoftext\|>` 100257. Tokenizer ids match HF `tokenizer.json` on the vendor probes, a wikitext-2 sample and the rendered chat goldens (real GGUF vocabulary). Chat: ChatML + Hermes `<tool_call>` + model-opened `<think>` (template byte-equal to HF `apply_chat_template` on 11 cases) | NeoX RoPE (theta 1e4, full head) on the sliding layers only; **NoPE** on the full-attention layers | GQA 80q/8kv, head_dim 128 (q/gate/o 10240 = 2x hidden), per-head QK RMS-norm, separate sigmoid output gate (`attn_gate`, F32 sigmoid) before o_proj, **value residual** (V input = lerp(scaled embeddings, normed input, sigmoid(lambda_l))), hybrid SWA 1024 (keys incl. current) : full 4:1 (full at 4, 9, ..., 79) | no (dense SwiGLU 40960 with pre-activation clamp: gate <= 20, up in [-20, 20]); sandwich norms (4 RMSNorms per block); embeddings x sqrt(5120) | GGUF `ricursive.*` incl. `attention.sliding_window_pattern` (bool per layer), `embedding_scale`, `swiglu_clamp` (scalar or per-layer array); value-residual logit named `attn_vres_lambda` (AtomicChat / llama.cpp PR #31692) **or** `attn_value_res` (prometheusAIR), both accepted; HF `layer_types`, `use_gated_attention`, `gate_full_precision`, `use_valres`, `ffn_clamp_threshold`, `embed_scale` (null = folded) | `STUB` - config + tensor census + tokenizer + chat template only (#1643): GGUF/HF config unit-tested on a synthetic file and checked against the real AtomicChat Q4_K_M and prometheusAIR Q6_K headers (census clean, 1203 tensors); NO forward pass on any backend, every loader refuses with `NotSupportedException` (CPU #1644, Vulkan #1645 pending) | Tracker #1642. Dense 65B; official NVFP4 build keeps attention BF16 (not the Strix target). No vendor sampling defaults. See MODEL_CONFIG.md `ricursive` for the settled GGUF keys / tensor names. |
| OVHcloud Olala (v1.0-mini-7A1B) | `Architecture.Olala` (GGUF `olala`, HF `OlalaForCausalLM`) | GGUF BPE `pre = qwen2` (151936 vocab); embedded Jinja chat template with reasoning effort | none (V layers are NoPE; Mamba layers carry data-dependent RoPE inside the mixer) | 7 of 36 layers: differential tensor-product attention (48q/12kv, head_dim 128, TPA rank 4, token shift, scalable softmax, soft cap 150, window 32768); 29 layers Mamba-3 MIMO (48 heads x 64, N 128, rank 4) | yes, every block: 256 routed top-6 in a 384 latent, sigmoid + `exp_probs_b`, x2.45, ReLU^2, plus a shared expert; geodesic-rotation residuals, no pre-norms, no final norm | GGUF `olala.*` (`layer_types`, `mamba_mimo_dim`, `num_signal_heads`, `tpa_rank`, ...) | CPU: verified (#1970) - HF float32 oracle: tiny random model to float rounding, real bf16 GGUF greedy-identical over 24 tokens on 3 prompts (median KL 1e-7 short prompts); q8_0-safe2 runs without NaN (KL 2e-3..8e-3 vs bf16 on short prompts). Vulkan: implemented (#1983, `VulkanOlalaTransformerModel`). CUDA: implemented, unverified on hardware (#1984, `CudaOlalaTransformerModel`: prefill, decode, LoRA on every site; forward measured on the RTX 3060 in PR #1987, the merge with dev and the LoRA kernels not yet run) | OVH llama.cpp fork is the only other GGUF runtime. Mamba recurrent state F32 by policy (#1971); F16 activations not viable (outliers 1e9-1e14). See OLALA.md. |
| Liquid AI LFM3 (1.7B; Base and Instruct) | `Architecture.Lfm3` (GGUF `lfm3`) | GGUF BPE (`pre = lfm2`, ids identical to llama.cpp; `add_bos = false`) | NeoX; sliding layers theta 1e4 full rotary, global layers theta 1e6 with only the first 32 of 64 pairs rotated (`rope_freqs.weight` = 1.0 x32 then 1e30 x32) | per-attention-layer GQA (16/4, head_dim 128) in the sparse hybrid cache: 5 sliding (window 256) + 6 global of 24 layers; per-sequence conv state (13 gated short-conv layers, `L_cache` 7) | no (dense SwiGLU 7680 on every layer) | GGUF `lfm3.*` (`attention.head_count_kv` array: 0 = conv layer; `attention.sliding_window_pattern` bool array; `shortconv.l_cache`; `rope.freq_base_swa`); tensors `post_attention_norm` / `post_ffw_norm` (sandwich norms), `attn_gate` (per-head sigmoid gate), `rope_freqs.weight`, `output_norm.weight`, tied head | `verified: real weights` (LFM3-1.7B Q8_0 / BF16, 2026-11-03, #1558): CPU vs llama.cpp `dde879bc` `-dev none` on identical ids, wikitext-2 512-token windows, full-vocab logits: BF16 top-1 99.5 %, mean KL 6.0e-4; Q8_0 top-1 97.4 %, KL 2.8e-3, PPL 25.9443 vs 25.9400 (+0.017 %); greedy text identical on 5 of 8 prompts, the other 3 flip at first-token near-ties (BF16 control 2 of 3 identical; gap 0.021 nats). **Vulkan** (#1562): Q8_0 top-1 98.2 %, KL 1.96e-3, PPL 25.9396; CPU-vs-Vulkan KL <= 1.7e-3 over a 2560-token schedule. Sliding-window and global-RoPE mutants all fail the tests. **CUDA** (#2169): implemented, unverified on hardware (synthetic fixtures; no real-weight run). | `Lfm3TransformerModel` (CPU), `VulkanLfm3TransformerModel` (Vulkan), `CudaLfm3TransformerModel` (CUDA). **Not a state-space model**: only the 6 global layers' KV grows with context. Chat: ChatML + `<think>` (thinking on by default), XML tool calls (`QwenXmlToolCallParser`). Known gaps: sliding layers keep the full history in the KV cache, no recurrent snapshots; speculation guarding is unverified (#2032), LoRA on CPU (#2199), Vulkan (#2204) and CUDA (#2169, unverified on hardware); Vulkan long-context perf (#1572); CPU long-context prefill (#1570). VL / Omni / Audio variants (vision/audio towers via mmproj) are planned (#1564-#1566). Benchmarks: [COMPARISONS.md](COMPARISONS.md) sections 2.10 and 4.3. |
| NVIDIA Nemotron-H | `Architecture.NemotronH` | GGUF BPE (via `GgufBpeTokenizerFactory`) | **None** — no position encoding on any layer (fixed in #372; dotLLM previously applied RoPE on attention layers, which neither llama.cpp's `nemotron-h.cpp` nor HF's `NemotronHAttention` does — position information comes entirely from the Mamba2 layers, and the GGUF `rope.*` keys are unconsumed converter artifacts). Prior Nemotron-H quality numbers predate the fix and are suspect | GQA per attention layer; per-layer SSM state cache | no | GGUF `general.architecture = nemotron_h` with per-layer `head_count_kv` + `feed_forward_length` arrays (hybrid layout), plus SSM config keys (`ssm.*`) | `planned`/`verified: real weights (gated)` — `NemotronHTextGeneratorTests` run end-to-end against a local Nemotron-3-Nano-4B Q4_K_M GGUF when `DOTLLM_NEMOTRON_H_GGUF` is set; CI does not pull the checkpoint. Config-level detection is covered by `GgufModelConfigExtractorTests`. **Vulkan**: full forward path landed (`VulkanNemotronHTransformerModel` at `4abe4c2`) including SSM scan, attention, FFN, hybrid layer dispatch, plus Q8_0 / Q4_K / Q5_K / Q6_K / F16 / BF16 projection upload via the Phase 1 + Phase 8 Vulkan kernels. **CUDA**: full forward path landed (`CudaNemotronHTransformerModel`, issue #347) — dedicated `mamba2_selective_scan_f32`/`group_rmsnorm_f32`/`relu_squared_inplace_f32` CUDA kernels plus the existing generic `conv1d_causal_f32`, wired into `CudaModelLoader.CreateFromGguf`; synthetic-fixture CPU-vs-CUDA parity covers cacheless and cached-prefill/decode forward (`CudaNemotronHTransformerModelForwardTests`), real-GGUF parity is `RealGgufCudaParityTests.NemotronH_CudaForward_MatchesCpuReference_PrefillAndDecode` (gated on `DOTLLM_NEMOTRON_H_GGUF`, same as the CPU/Vulkan smoke tests). | **GGUF-only** — safetensors dispatch in `ModelLoader.LoadFromSafetensors` does NOT enumerate `NemotronH`. Activation function is `ReluSquared`, not SiLU. Dedicated `NemotronHTransformerModel` (CPU), `VulkanNemotronHTransformerModel` (Vulkan), and `CudaNemotronHTransformerModel` (CUDA) with a hybrid Mamba-2 / attention forward. |
| NVIDIA Nemotron 3.5 Lightning 30B-A3B (Nemotron-H MoE) | `Architecture.NemotronHMoe` (GGUF `nemotron_h_moe`) | GGUF BPE (`pre = pixtral`, id-identical to llama.cpp) | **None** (as Nemotron-H) | 23 Mamba-2 + 6 GQA attention + 23 MoE layers (+1 MTP layer, trimmed at load) | yes: 128 experts top-6, **sigmoid** router + selection-only `exp_probs_b` bias, weights renormalised x2.5, **ungated relu-squared** experts, one ungated shared expert | GGUF `nemotron_h_moe.*` (`expert_*`, `nextn_predict_layers`); per-layer router presence selects MoE vs dense FFN | `verified: real weights` (ollama `nemotron-3.5-lightning` Q4_K_M, 2026-10-12, #926/#402): CPU and Vulkan vs llama.cpp b8683 `-dev none` on identical ids (needs the MTP-trimmed copy, `tools/gguf_trim_mtp.py`: stock llama.cpp b8683/b9016/b9672 reject the published file with `expected 417, got 408`): mean KL 0.00004 (arithmetic) / 0.0004 (JSON) / 0.007 (code) / 0.012 (prose), PPL within +0.4 %, greedy text identical (CPU and Vulkan) on arithmetic, JSON, code, multi-turn and a 3965-token needle; summarisation and the tool prompt flip at 0.1-0.4-logit near-ties on Vulkan (summarisation also on CPU). **Vulkan**: indexed expert kernels over packed Q8_0 / Q5_1 / Q5_0 / Q4_K / Q5_K / Q6_K and IQ-family banks (`VulkanNemotronHWeights.UploadExpertBank`; IQ needs integer dot product), plus expert-grouped prefill (#1046, #1225); MXFP4 / NVFP4 banks are refused, not widened. Same-session pp512 / tg64: dotLLM 165 / 47.8, llama.cpp Vulkan 405 / 46.1 (recorded before expert-grouped prefill landed). **CUDA** (#403): runs with every expert resident in VRAM (Q4_K / Q5_K / Q6_K / Q8_0 / IQ2_XXS banks; others refused); not yet validated on real weights. | Tests: `VulkanNemotronHMoeParityTests` (synthetic, Q5_0/Q8_0 banks, bias-flip control), `NemotronHMoeVulkanRealModelParityTests` (real file, `DOTLLM_NEMOTRON_MOE_GGUF`). Probe tooling: `benchmarks/NemotronProbe`. |
| NVIDIA Nemotron 3.5 Bolt 74B-A9B (Nemotron-H MoE, Puzzle/NAS) | `Architecture.NemotronHMoe` (GGUF `nemotron_h_moe`) | GGUF BPE (`pre = pixtral` or `tekken`, id-identical to llama.cpp on every validation prompt); BOS 1 with `add_bos = false`, EOS 11 | **None** (as Nemotron-H) | 88 layers: 40 Mamba-2 + 8 GQA attention (32 heads / 2 KV, head_dim 128) + 40 MoE; no MTP head | yes, **heterogeneous per layer**: 240 / 304 / 368 / 432 / 496 routed experts (`expert_count` is the maximum, the count comes from each bank's `ne[2]`), widths 1536-2560 (`expert_feed_forward_length` per-layer array), top-9 (`expert_used_count` per-layer array); **LatentMoE** (`moe_latent_size = 1024`: experts run on `ffn_latent_down(x)`, sum through `ffn_latent_up`); sigmoid router + selection bias, renorm x5.0; one 5376-wide shared expert on the full hidden | GGUF `nemotron_h_moe.*` as Lightning, plus the per-layer arrays and `moe_latent_size` (#1037) | `verified: real weights` (2026-10-19/20, #1035). **CPU** vs llama.cpp b11739 CPU on identical ids (2 x 512, second half), AtomicChat `AD-Q4_K_M`: mean KL 0.00004 (arith) / 0.0018 (JSON) / 0.0032 (code) / 0.0045 (prose), top-1 97.6-98.6 %, PPL within 0.17 %; greedy 48-token text identical on 6/6 prompts (incl. thinking and tool call). `AD-Q6_K` / `AD-Q8_0`, prose: KL 0.0051 / 0.0040, top-1 96.5 % / 97.3 %, PPL ratio 0.9957 / 1.0001. **Vulkan** (#1045, Strix Halo Radeon 8060S, `AD-Q4_K_M`): vs llama.cpp b11739 Vulkan on identical ids, mean KL 0.00003 (arith) / 0.0014 (JSON) / 0.0027 (code) / 0.0049 (prose), top-1 96.7-99.2 %; llama.cpp's own Vulkan-vs-CPU KLD on the same corpora is 0.00004 / 0.0014 / 0.0034 / 0.0047. **CUDA** (#403): runs with the experts resident when they fit in VRAM, else offloads them to a host store behind a VRAM expert cache (#1070, [MOE_OFFLOAD.md](MOE_OFFLOAD.md)); real-weights checks on a 9-block truncation, `CudaNemotronHBoltBlk9RealModelTests` and `CudaNemotronHBoltBlk9OffloadRealModelTests`. **NVIDIA's own 22 GB GGUF** (IQ2_XXS experts + NVFP4 SSM projections with per-tensor `X.scale`, #1038), CPU vs llama.cpp b11739 CPU, same method: mean KL 0.00004 (arith) / 0.0017 (JSON) / 0.0024 (code) / 0.0029 (prose), top-1 97.6-99.0 %, PPL ratio 0.9994-1.0152; greedy 48-token text identical on 4/6 prompts, and the other two (code, multi-turn) flip at near-ties (logit gap 0.17 / 0.21; teacher-forced top-1 47/48 and 15/16). | Tests: `NemotronHBoltLatentMoeTests` (synthetic two-layer Bolt-shaped GGUF through extractor + loader + forward). CPU throughput and serving notes: [Nemotron 3.5 Bolt on CPU](#nemotron-35-bolt-on-cpu-issue-1035). |
| Mamba-3 (pure SSM) | `Architecture.Mamba3` | HF tokenizer.json (SPM + Metaspace + ByteFallback for `ib-ssm`) | Data-dependent RoPE on B/C inside the SSM block | SSM state cache (no KV-cache) | no | `model_type = mamba3`, `hidden_size`, `num_hidden_layers`, `num_heads`, `head_dim`, `state_size`, `vocab_size`, `expand`, `n_groups`, `chunk_size`, `mimo_rank`, `is_mimo`, `is_outproj_norm`, `use_l2warp`, `tie_word_embeddings`, `rescale_prenorm_residual`, `rope_fraction` | `verified: real weights` (CPU + Vulkan) — `ib-ssm/mamba3-370M-10BT` (1.55 GB, CPU `IbSsmMamba3RealWeightsLoadTests`, Vulkan `Mamba3_VulkanForward_MatchesCpuReference_OnPromptPrefill`); `verified: tiny-random (synthetic)` — `TinyMamba3SafetensorsLoadTests` synthesises a deterministic miniature on disk; MIMO forward exercised by CPU `Mamba3TransformerModelMimoTests` and Vulkan `VulkanMamba3TransformerModelForwardTests` (SISO + MIMO + streaming-chunk + Q4_K + Q5_K + Q6_K + Q8_0 + F16 + BF16) synthetic fixtures; CUDA: `verified: tiny-random (synthetic)` — `CudaMamba3ParitySyntheticTests` (SISO single-shot + two-chunk chunk-boundary, max_abs 7.45e-9 vs the CPU oracle), `mamba3_ssd_scan_mimo_f32` kernel-level CPU-oracle parity, and `CudaMamba3MimoParitySyntheticTests` (model-level end-to-end MIMO parity, single-shot + two-chunk with a raw k_state discriminator); CUDA: `verified: real weights` — `IbSsmMamba3CudaParityTests` (same `ib-ssm/mamba3-370M-10BT` gate, prefill + prefill-then-decode) run green against the real checkpoint on RTX 3060: prefill max_abs 1.5e-5, prefill+decode max_abs 2.1e-5 on O(4) logits, argmax matches both | Non-MIMO real-weight (CPU/Vulkan) + MIMO synthetic (commit `0499465`). No public MIMO checkpoint — real-weight MIMO verification deferred P4.3 on every backend, CUDA included (MIMO is synthetic-fixture-only by necessity). No upstream GGUF mapping. **Vulkan**: full forward path landed (`VulkanMamba3TransformerModel` at `e40ada4` SISO + `7142f31` MIMO + `dfc9759` streaming-chunk + `effd8fc` Q8_0). **CUDA**: full forward path landed (`CudaMamba3TransformerModel`, issue #346) — dedicated `mamba3_data_rope_f32`/`mamba3_chunk_boundary_f32`/`mamba3_ssd_scan_siso_f32`/`mamba3_ssd_scan_mimo_f32` CUDA kernels ported from the Vulkan GLSL shaders, `CudaMamba3StateCache` four-buffer state, `CudaModelLoader.LoadMamba3FromSafetensors` as the dedicated safetensors entry point (`CudaModelLoader.LoadFromSafetensors`'s Mamba3 guard redirects there by name instead of throwing "not supported"; `CreateFromGguf` still throws — no GGUF path on any backend). F32 only, no quantized/F16 CUDA path yet. |
| Mistral Mixtral | `Architecture.Mixtral` | HF tokenizer.json | RoPE Norm | GQA | yes: `block_sparse_moe.gate` + per-expert `experts.{j}.w{1,2,3}` | Llama set plus `num_local_experts`, `num_experts_per_tok`. `architectures[0] = MixtralForCausalLM` or `model_type = mixtral`. | `verified: tiny-random` — `yujiepan/mixtral-tiny-random` (520 KB, `TinyMixtralSafetensorsLoadTests`); `verified: real weights (gated)` — `Mixtral8x7B_LoadsAndForwardsEndToEnd_WhenCheckpointPresent` when `DOTLLM_MIXTRAL_8X7B_CHECKPOINT_PATH` or `C:/temp/dotllm-mixtral-8x7b` is present. **Vulkan**: kernel-level + synthetic-fixture parity for the Mixtral MoE convention via `VulkanTransformerModelMoe*ForwardTests` (Q8_0 router/shared variants too). | Mixtral-convention MoE loader (`LoadMixtralMoeLayer`); no shared experts by design. |
| Qwen-MoE (1.5 / 2 / 3) | `Architecture.QwenMoe` | HF tokenizer.json (BPE + ByteLevel) | RoPE NeoX | GQA, optional `sliding_window` | yes: `mlp.gate` + per-expert `experts.{j}.{gate,up,down}_proj`; optional shared-expert branch (Qwen1.5-MoE) with sigmoid gate; layer-level sparsity (Qwen3-MoE) via `decoder_sparse_step` + `mlp_only_layers` | Llama set plus `num_experts` or `num_local_experts`, `num_experts_per_tok`, `moe_intermediate_size`, optional `shared_expert_intermediate_size`, optional `norm_topk_prob`, optional `decoder_sparse_step`, optional `mlp_only_layers` | `verified: tiny-random` — `yujiepan/qwen3-moe-tiny-random` (20 MB, `TinyQwenMoeSafetensorsLoadTests`) and synthetic unit fixtures in `TransformerSafetensorsLoadTests` covering shared-expert + sigmoid-gate paths; `verified: real weights (gated)` — `Qwen15MoeA27B_LoadsAndForwardsEndToEnd_WhenCheckpointPresent` when `DOTLLM_QWEN15_MOE_A27B_CHECKPOINT_PATH` or `C:/temp/dotllm-qwen15-moe-a27b` is present | `LoadQwenMoeLayer` resolves both singular `shared_expert.*` (Qwen1.5-MoE-A2.7B) and plural `shared_experts.{k}.*` (DeepSeek, reused). |
| AllenAI OLMoE | `Architecture.QwenMoe` (GGUF `olmoe`, same mapping as the HF path) | GGUF BPE (`olmo` pre-type) | RoPE NeoX | GQA; whole-projection Q/K RMSNorm | yes: 64 experts top-8, softmax over all experts, **no top-k renormalisation** (`NormTopKProb=false`), no shared expert | GGUF `olmoe.expert_count`, `expert_used_count`, `feed_forward_length` (per expert) | `verified: real weights` (GGUF, llama.cpp `-dev none`, ctx 384 x10): OLMoE-1B-7B-0924-Instruct Q4_K_M CPU 10.7407 / Vulkan 10.6988 vs 10.7271. CUDA generic MoE loop (whole-projection QK-norm added), synthetic parity. | `ModelConfig.QkNormWholeProjection` makes the GPU backends run ONE norm over the whole Q/K projection (they previously ran a per-head norm over whole-projection weights: silently wrong, also on the safetensors path). CPU quantized-expert MoE now honours `NormTopKProb=false` (it always renormalised). The earlier Vulkan device-lost on a 512-token prefill (#787) is fixed by expert-grouped coopmat prefill (#789, ~2900 tok/s; see VULKAN.md). |
| IBM Granite-3.x MoE | `Architecture.GraniteMoe` | HF tokenizer.json (BPE + ByteLevel) | RoPE Norm | GQA | yes: fused per-layer `block_sparse_moe.{router.layer, input_linear, output_linear}` | Llama set plus `num_local_experts`, `num_experts_per_tok`, `moe_intermediate_size`. `architectures[0] = GraniteMoeForCausalLM` or `model_type = granitemoe`. | `verified: real weights, STRUCTURE ONLY` for safetensors (`ibm-granite/granite-3.0-3b-a800m-instruct`; CPU and Vulkan agreed with EACH OTHER while both ignored the four Granite scalars, so that was never evidence of correctness - #313). GGUF `granitemoe` + all four scalars now verified vs llama.cpp, see the Granite row | Fused per-expert layout: `input_linear [E, 2*I, H]` packs w1 (rows `[0..I)`) + w3 (rows `[I..2*I)`), `output_linear [E, H, I]` packs w2. Each expert is upcast into its own F32 slab via `AllocPartAsF32`. No shared expert (GraniteMoeShared/Hybrid are refused); typical top-k is unusually high (8 of 40). |
| IBM Granite (3.x / 4.x dense, plus 3.x MoE via GGUF) | `Architecture.Granite` (dense), `Architecture.GraniteMoe` (MoE) | GGUF BPE / HF tokenizer.json (no BOS) | RoPE Norm (GGUF: converter permutes Q/K) / NeoX (HF) | GQA, head_dim = hidden/heads | `granitemoe`: stacked `ffn_{gate,up,down}_exps`, softmax-all + top-k renormalised, no shared expert | GGUF `{arch}.embedding_scale`, `.attention.scale`, `.residual_scale`, `.logit_scale` (required); HF `embedding_multiplier`, `attention_multiplier`, `residual_multiplier`, `logits_scaling` | `verified: real weights` (llama.cpp `-dev none`, shared ids, ctx 512 x16, 2026-10-06): granite-3.3-2b-instruct Q8_0 CPU 10.3647 / Vulkan 10.3289 vs 10.3581; granite-3.0-1b-a400m-instruct Q8_0 (granitemoe) CPU 11.5759 / Vulkan 11.5977 vs 11.5562. Independent double-precision reference with per-scalar ablation arms (CPU + Vulkan, dense + MoE); CUDA dense parity on RTX 3060 (synthetic). **Granite-4.2-8B dense = webAI TwIL-8B** (`TwIL-8B-Q4_K_M-balanced.gguf`, `general.architecture = granite`, 40 L, rope 1e7, #1667, 2026-11-07, llama.cpp b9672 `74ade5274`, wikitext-2 LF, ids shared and identical to dotLLM's own tokenization, no BOS, ctx 512 x16): PPL CPU 16.9281 vs llama.cpp `-dev none` 16.9018 (+0.16%); Vulkan 16.9672 vs llama.cpp Vulkan 16.9913 (-0.14%); greedy text identical to llama.cpp on the same backend for 2 reasoning prompts (CPU 519 chars to EOS; Vulkan 400 tokens). | Scalars: embedding x s_e after the gather; attention scale REPLACES 1/sqrt(head_dim); residual: `h += s_r * sublayer(h)` for attention AND FFN/MoE; logits divided by `logit_scale` (never changes argmax - compare logit values). CPU quantized-KV attention now realises non-default scales by pre-scaling Q (this also fixes Gemma query_pre_attn_scalar there). **CUDA: dense Granite via the FP32 dense forward; GraniteMoe and composite hosts are rejected** (use Vulkan/CPU). Granite MoE-shared (`expert_shared_feed_forward_length` > 0) and GraniteMoeHybrid are refused, not silently dropped. **HF 5.x configs** nest `rope_theta` / scaling under `rope_parameters` (no top-level `rope_theta`); `HfConfigExtractor` reads both spellings (before #1667 the nested form silently loaded theta 1e4; TwIL-8B is 1e7). GGUF `tokenizer.ggml.pre = granite-docling` maps to the GPT-2 pipeline (as llama.cpp). **TwIL-8B licence: webAI Non-Commercial (research/education only)**: weights are never bundled, committed or a registry default. Template opens `<think>` (EOS `<|im_end|>` = id 100257); no `add_bos_token`, so no BOS. |
| Alibaba Qwen3MoeHybrid | `Architecture.Qwen3MoeHybrid` | GGUF BPE (via `GgufBpeTokenizerFactory`) | RoPE NeoX (full-attn only) + MultiRope (`ggml_rope_multi`) | Hybrid: Gated DeltaNet (GDN) linear-attention recurrence on 38 of 40 layers + full GQA every 4th layer (`qwen35moe.full_attention_interval`); per-layer GDN state cache `[NVHead, DState, DState]` | yes: 256 routed experts top-8 + a sigmoid-gated shared expert on every layer; expert tensors stored as fused-per-projection (`ffn_{gate,up,down}_exps`) with per-expert byte stride | GGUF `general.architecture = qwen35moe` with `qwen35moe.full_attention_interval`, GDN config (`d_inner`, `n_v_head`, `n_k_head`, `d_state`, `d_conv`), MoE config (`n_routed_experts`, `n_shared_experts`, `n_experts_per_tok`, `expert_feed_forward_length`, `norm_topk_prob`) | **CPU bit-exact vs llama.cpp** — `Qwen3MoeHybridTransformerModelTests` (5/5 synthetic F32: GDN-only / mixed / shared-expert / GDN+full-attn / determinism); real Qwen3.6-35B-A3B-UD-Q6_K_XL GGUF top-1 token ("Ta") matches the `gguf-py` Python reference. **CUDA**: implementation landed (CudaQwen3MoeHybridTransformerModel, CudaGdnStateCache, on-device MoE dispatcher via CudaMoeFfn, F16 KV cache for full-attn layers) — gated real-GGUF parity tests exist; no recorded full-model pass was found at this review. **Vulkan**: implementation landed (VulkanQwen3MoeHybridTransformerModel + 7 GDN compute shaders, multi-token scan, resident routed banks enabled automatically when they fit, `DOTLLM_VK_MOE_RESIDENT=1/0` forces it) — gated real-GGUF parity tests exist (`RealGgufVulkanParityTests`). | No plain-HF-safetensors path, but `Qwen3MoeHybridTransformerModel.LoadFromMach1Packed` (issue #266 Phase B) loads `SyzygyResearch/Mach-1-Additive-35B`'s non-GGUF additive-codec `packed/` layout, decoding to the same weight shapes with zero forward-pass changes — see the "No plain-HF-safetensors path" note below the quant matrix. CPU `Qwen3MoeHybridTransformerModel`'s GGUF path consumes the GGUF raw quant view directly (Q4_K / Q5_K / Q6_K / Q8_0 / Q5_0 / F32 / F16), eliminating the previous ~30 GiB per-forward dequant scratch (commit landed as Step 26). Each layer carries either a `GdnTokenMixingWeights` or a `Qwen3FullAttnWeights` plus a shared `Qwen3MoeLayerWeights`. Refer to `docs/ROADMAP.md` Phase 10 and `.planning/notes/qwen35moe-gdeltanet-architecture.md` for the full architecture map. |
| DiffuSpace Clover-35B-A3B-Preview (`Diffuspace/Clover-35B-A3B-Preview`; block-diffusion fine-tune of Qwen3.6-35B-A3B) | `Architecture.Qwen3MoeHybrid` (GGUF `general.architecture = clover_moe`, mapped like `llada`→Llama) + `ModelConfig.Clover` sidecar (block size, mask id, coreset) | GGUF BPE (`qwen35` pre-type, vocab 248320, `<|mask|>` 151669, no BOS); Clover's own text-only chat template (golden renders vs transformers) | Partial NeoX RoPE (64 of head_dim 256, theta 1e7); no `rope.dimension_sections` (text-only, equivalent) | Hybrid: 30 GDN + 10 gated full-attention layers (16 q / 2 kv, hd 256), `full_attention_interval` 4 (+ `attention.recurrent_layers`, cross-checked). Causal path = qwen35moe; the **bidirectional preview tensors** (`ssm_conv1d.weight_right`, `ssm_bd_logit_scale`, `ssm_bd_history.{weight,bias}`, 4 x 30) are read only by the **bidirectional block preview** (`ICloverBlockPreview.ForwardBlockPreview`, #1815; CPU + Vulkan), never by the causal path | yes: 256 routed top-8 + sigmoid-gated shared expert; layer-0 routed banks Q8_0, Q4_K gate/up + Q4_K/Q6_K down elsewhere; BF16 LM head + BF16 GDN alpha/beta | Official GGUF ([Diffuspace/Clover-35B-A3B-Preview-GGUF](https://hf.co/Diffuspace/Clover-35B-A3B-Preview-GGUF)); **`ssm_a` stores the raw `A_log`** (qwen35moe stores `-exp(A_log)`): converted at load on CPU/Vulkan/CUDA (`CloverGgufConventions`); no `expert_shared_count` (implicit 1) | **Causal (AR) path verified: real weights, Q4_K_M** (#1794, 2026-11-14). Oracle: llama.cpp master `32bdc3a` (contains PR #31306) **plus a 3-hunk local patch** - the official GGUF loads on no public llama.cpp (missing `expert_shared_count`, 120 unexpected tensors, `ssm_a`=A_log). Shared ids, wikitext-2 LF, ctx 512 x16, no BOS: PPL CPU 14.518 / Vulkan 14.571 vs llama.cpp `-dev none` 14.9995 / llama.cpp Vulkan 14.737; mean KL vs llama.cpp CPU 0.054 (CPU) / 0.055 (Vulkan), top-1 88.7-89.4%. **That is the floor for this model, not a dotLLM gap**: llama.cpp CPU vs llama.cpp Vulkan is KL 0.052 / 90.0%, and swapping only dotLLM's BF16 GEMM kernel moves KL 0.036 (Qwen3.6-35B-A3B under the same pairs: 0.007-0.008). Greedy text identity is therefore not attainable on any pair (llama.cpp CPU vs its own Vulkan diverges at the first token of one prompt). Gates: `CloverCausalTests` (synthetic, 3 mutants killed), `CloverRealGguf*Tests` (`DOTLLM_CLOVER_GGUF`). CUDA: A_log conversion added, build-verified only. Strix Vulkan (same session, 3 reps x 2 orders): pp512 1357-1448 / pp2048 1342-1425, tg 35.1-36.3 at ctx 1.5K, 31.9-33.1 at 8.7K (llama.cpp Vulkan 1407 / 1340 / 49.0 / 45.6; dotLLM Qwen3.6 UD-Q4_K_M 1320-1424 / 1374-1452 / 48.3-48.6 / 42.7-43.3). Shares the #1787 grouped split-KV decode (+3-4% at 8.7K). | **Block preview (stage 3, #1815)**: CPU matches DiffuSpace's HF `preview=True` on a synthetic tiny Clover (`scripts/clover_preview_oracle.py`, official tensor layout) at max abs logit diff 2.5e-5 / KL 1e-11, 8 mutants killed; Vulkan vs HF KL ≤ 1.7e-6 (its causal floor on that fixture is 7e-6); real Q4_K_M smoke: 3/4 masked tokens recovered, Vulkan vs CPU KL 0.023. Stage 4 (LowConfidence block diffusion) and the block expert coreset have since landed on CPU and Vulkan (#1828, `CloverBlockDiffusion`). **Remaining #1794 stages**: `draft-self` speculative verify; generation penalties (presence 0.9, repetition 1.05, length / think-end ramps) are not applied - see #1794. |
| HuggingFace SmolLM3 | `Architecture.SmolLM3` | HF tokenizer.json (BPE + ByteLevel) | RoPE NeoX (rotate_half) with optional dense-path YaRN (long-context SKUs) | GQA-4; per-layer `NoPE` gating via `ModelConfig.NoRopeLayers` | no | Llama set plus `no_rope_layers` mask (HF: 1=apply RoPE, 0=skip; surfaced as a SKIP-index list), optional `rope_scaling`. `architectures[0] = SmolLM3ForCausalLM` or `model_type = smollm3`. | `verified: tiny-random (synthetic)` — `SmolLM3SafetensorsLoadTests` synthesises a 4-layer Llama-shaped fixture and exercises three correctness invariants: AllNoPe-bit-identical-across-positions, NoNoPe-positions-affect-logits, and YaRN-at-position-beyond-origMax-diverges-from-baseline. Real-weight HuggingFaceTB/SmolLM3-3B test is gated (`~/.dotllm/test-cache/HuggingFaceTB/SmolLM3-3B/`) and returns early in CI. | Llama-shaped attention + SwiGLU FFN — the new code is the per-layer RoPE skip, the `RoPE.PrecomputeFrequencyTableYarn` wiring for the dense path (`TransformerModel.BuildFromPrebuiltWeightsInternal`), and the SmolLM3-style tool-call parsers (`XmlToolCallParser` + `PythonicToolCallParser`). GGUF (#765): `smollm3` arm, NoPE = layers with `(il+1) % 4 == 0` (llama.cpp hard-codes the step), RoPE `Norm` pairing; NoPE is now honoured on Vulkan and CUDA too (CUDA via the FP32 dense forward; the generic FP16 loop and composite hosts have no NoPE and refuse). `verified: real weights` (GGUF, llama.cpp `-dev none`, ctx 512 x8): SmolLM3-3B Q8_0 CPU 9.0283 / Vulkan 9.0282 vs 9.0376 (HF safetensors path was synthetic-only). |
| AllenAI OLMo 2 | `Architecture.Olmo2` | GGUF BPE (`dbrx` pre-type) | RoPE NeoX | GQA; **whole-projection** Q/K RMSNorm (before the head reshape) | no | GGUF `general.architecture = olmo2`; OLMo 3 (same arch string + `attention.sliding_window`, local plain RoPE / global YaRN) is REFUSED with an actionable error | `verified: real weights` (GGUF, llama.cpp `-dev none`, ctx 512 x16): OLMo-2-0425-1B-Instruct Q8_0 CPU 15.1538 / Vulkan 15.1590 vs 15.1687. CUDA via the FP32 dense forward (synthetic parity on RTX 3060). | Post-norm-only layout: NO attention/FFN pre-norm tensors; `h = x + post_attn_norm(attn(x))`, `h = h + post_ffw_norm(ffn(h))`. K-norm is over `n_kv_heads*head_dim`. |
| OpenAI gpt-oss | `Architecture.GptOss` | gpt2-model BPE (`gpt-4o` o200k pre-tokenizer) | RoPE NeoX, theta 150000, dense YaRN (factor 32, original context 4096) | GQA (20b: 64Q/8KV, head_dim 64) with alternating sliding-window/dense pattern (window 128 on even layers, dense on odd — `SlidingWindowPattern=2`) plus per-head attention sinks | yes: routed MoE in **every** layer — 32 experts, top-4, router bias, softmax-after-top-k, clamped `swiglu_oai` activation, per-expert MXFP4 gate/up/down weights + bias | Llama set plus `attn_sinks.weight` per layer, `sliding_window`, MoE block, `rope_scaling` (`type=yarn`, `factor=32`, `original_context_length=4096`) | `verified: tiny-random (synthetic)` (CPU) — `TransformerModelGptOssForwardTests` exercises attention sinks, alternating SWA, and MXFP4 MoE together through a synthetic GGUF fixture; no real-weight CPU parity run is recorded (real gpt-oss-20b has run on Vulkan: VULKAN.md, issue #789). **CUDA**: `verified: tiny-random (synthetic)` — loads and runs end-to-end via `CudaModelLoader.CreateFromGguf` (plain `CudaTransformerModel` arm) as of issue #365. MoE bias + clamped `swiglu_oai` (#348), alternating SWA + dense YaRN RoPE mscale (#366) and per-head attention sinks (#365) are all implemented; `CudaGptOssParitySyntheticTests` gates their composition with a CPU-vs-CUDA last-token-logit parity run on a synthetic GGUF carrying all of them at once (max \|diff\| 1.022E-003 vs tolerance 8.0E-003, real RTX 3060), with a companion test measuring each feature's individual effect on the logits so the tolerance provably cannot go blind to one being dropped. No real-weight CUDA run is recorded. **Vulkan**: implemented through the generic `VulkanTransformerModel` host (see the per-architecture note). | See the per-architecture note below and [docs/MODEL_CONFIG.md](MODEL_CONFIG.md) for the full tensor/field map. |
| Xiaomi MiMo-V2 / V2.5 / V2.6-Flash | `Architecture.MiMoV2` (GGUF `mimo2`) | GGUF BPE (Qwen2, `qwen2` pre, vocab 152576, no BOS) | RoPE NeoX on the first 64 of 192 dims; theta 1e7 global / 1e4 sliding | GQA with **K head_dim 192 / V head_dim 128**, 64 Q heads, KV heads 4 (9 global layers) / 8 (39 sliding-window layers, window 128, per-head attention sinks), fused `attn_qkv`, V scale 0.707 | yes: layer 0 dense, layers 1..47 256 experts top-8, sigmoid + selection bias, renormalised, no shared expert | GGUF `mimo2.*` keys incl. per-layer `head_count_kv` / `sliding_window_pattern` arrays, `attention.value_length`, `attention.value_scale`, `rope.freq_base_swa`, `nextn_predict_layers` (3 trailing MTP blocks, ignored by the trunk). | `verified: tiny-random (HF torch + llama.cpp CPU + dotLLM CPU, 1.9e-5)` (CPU only; real-weight run pending, #935). **Vulkan (single device): `verified: real BPW2.0 (AesSedai, 72 GiB)`** - PPL 6.45, 7/7 tasks, KL 0.001-0.009 vs llama.cpp CPU, tg 15.8 / pp512 113 tok/s (llama.cpp Vulkan 21.1 / 120.6). **CUDA (and Vulkan pipeline/hybrid): refused with an explicit error.** MTP not implemented. | See [docs/MODEL_CONFIG.md](MODEL_CONFIG.md) (MiMo-V2 section). |
| Recursive Flint | `Architecture.Flint` (GGUF `flint`) | GGUF BPE (`flint` pre, vocab 150144, no BOS for chat) | RoPE NeoX theta 1e4 on sliding layers; **NoPE on full layers** (`rope_pattern`) | GQA 32Q/4KV, head_dim 128, per-head QK-norm, 35 sliding-window (513) + 14 full layers, attention sinks on every layer | yes: layers 0-1 dense, layers 2-48 256 experts top-6, sigmoid, renormalised, no selection bias, one ungated 1024-wide shared expert | GGUF `flint.*` incl. `attention.sliding_window_pattern` / `attention.rope_pattern` (bool arrays), `leading_dense_block_count`, `expert_shared_feed_forward_length` | `verified: real weights` (#1158, official Q4_1 vs llama.cpp CPU): token ids identical; teacher-forced top-1 98.2-100 % on 5 chat prompts (misses are near-ties); peak private memory 423 MiB for the 24.8 GB file. Synthetic vs llama.cpp: F32 2.1e-6, Q4_1/Q8_0 experts 8.0e-6, dense Q4_1 prefill vs exact dequantised weights 2e-5. KL vs llama.cpp is 0.016-0.07 because llama.cpp quantises activations to Q8_1 (see MODEL_CONFIG). **CPU; CUDA (#1172)**: synthetic CPU-vs-CUDA parity 2.7e-2 max |dlogit| (exact-F32 CPU oracle), first 8 real layers cos >= 0.99998, top-1 identical; the full file runs on a 12 GB RTX 3060 with CPU-expert layers (#1187, F7): greedy top-1 157/160 vs the dotLLM CPU model on the 5 F1 prompts, KL mean 1.5e-3. **Vulkan (#1171, #1176, #1200, #1161)**: runs the official Q4_1 file with the experts and dense weights read in place, F16 KV with the compact 513-token sliding-window ring (262K KV 24.5 -> 7.09 GiB), sink flash prefill (32K completes on Strix); real Flint vs the dotLLM CPU model KL mean 1.69e-3, top-1 99.4 % (5 streams, 507 steps); Strix 8060S is ahead of llama.cpp Vulkan at every measured depth (see [docs/GPU.md](GPU.md), Flint section). The NVFP4 file is not served on Vulkan or CUDA yet (#1179). | See [docs/MODEL_CONFIG.md](MODEL_CONFIG.md) (Flint section). Compact SWA KV: CPU (#1169) and Vulkan (#1176); CUDA still full-context (#1184). |
| Google Gemma 3 | `Architecture.Gemma3` | GGUF SPM (`llama`, add-BOS) / HF tokenizer.json | RoPE NeoX, **dual**: windowed layers `rope.freq_base_swa` (10000), global layers `rope.freq_base` (1e6) + GGUF linear scaling (4B+: factor 8, global layers only) | GQA, QK-norm, 5:1 sliding-window:global (`il % 6 < 5` windowed) | no | GGUF `general.architecture = gemma3` (`gemma3.attention.sliding_window`, optional `sliding_window_pattern` array/scalar, `rope.freq_base(_swa)`, `rope.scaling.*`); HF `rope_local_base_freq`, `sliding_window_pattern`, `query_pre_attn_scalar` | `verified: real weights` (llama.cpp `-dev none`, shared token ids, 2026-10-06) - gemma-3-1b-it Q8_0: CPU 30.6535 vs 30.6614 (-0.03%), Vulkan 30.6006; ctx 2048 (window active) CPU 26.0802 / Vulkan 26.0987 vs 26.0837; gemma-3-4b-it Q4_K_M ctx 4096 CPU 15.5562 vs 15.6209 (-0.41%) while the same build WITHOUT the global linear scale gives 14.8663 (-4.8%): the control is sensitive; tokenizer: 12,288 wikitext ids identical to llama.cpp. CUDA: synthetic parity only (RTX 3060, T5500). | Norms are `(1+w)` baked by the GGUF converter (not re-added; the safetensors path adds 1 at load). Attention scale `1/sqrt(n_embd/n_head)` for the 62-layer 27B else `1/sqrt(head_dim)`; no soft-caps; GeGLU, sqrt(hidden) embedding scale, tied head. The safetensors path used a single (global) RoPE table for every layer before #763. CUDA runs the dedicated FP32 Gemma forward (QK-norm + per-layer rope); composite CUDA hosts reject it. |
| Z.ai GLM-5.3-Flash (`zai-org/GLM-5.3-Flash`, 320B-A18B) | **no enum yet** (GGUF `glm5next` / `glm5-next`) | GGUF BPE (glm4, vocab 154880, `ignore_merges`) | **none inside MLA** (nope-only 256-d); indexer RoPE interleaved | Hybrid: 34 KDA linear-attention layers (per-channel gated delta rule) + 11 DSA layers (MLA nope, kv_lora 512, lightning indexer top-2048, k-pool 4); mHC 4-stream residual | yes: 288 routed top-8 + 1 shared, sigmoid+bias (`noaux_tc`, x2.5), clamped SwiGLU; layers 0-2 dense | GGUF `general.architecture = glm5next`; MTP head embedded (1 NextN layer); ctx 1,048,576 | `planned` - unsupported, no loader arm; weights >= 93 GB (UD-IQ1_S) exceed the ~82 GiB per-process GPU cap on the 8060S, so a host-resident-experts path is required. Plan: `docs/superpowers/plans/2026-11-03-glm-5-3-flash-support.md` in the ChunkedKvCache research repo. `GLM-5.3-FlashX` is an API-only serving tier of the same model (no weights). |

Embedding models (BERT-class, nomic-bert, nomic-bert-moe, EmbeddingGemma, Qwen3-Embedding) are covered in [EMBEDDINGS.md](EMBEDDINGS.md) rather than in this matrix; per-model dotLLM-vs-llama.cpp throughput ratios are in [COMPARISONS.md](COMPARISONS.md).

The technical matrix above does not yet have a row for every `Architecture` enum variant; the
[Device support](#device-support) table covers all of them.

## Per-architecture notes

### Llama (`Architecture.Llama`)
Dense SwiGLU transformer; `q/k/v/o_proj` split, optional biases off by
default, no QK-norm. GGUF path: `TransformerArchitecture` →
`TransformerModel.LoadFromGguf`. Safetensors path:
`TransformerWeightsSafetensorsLoader.LoadLayer` in
[`TransformerWeightsSafetensors.cs`](../src/DotLLM.Models/Architectures/TransformerWeightsSafetensors.cs).
See [docs/MODEL_CONFIG.md](MODEL_CONFIG.md) and [docs/ATTENTION.md](ATTENTION.md).

### Mistral (`Architecture.Mistral`)
Same tensor shape as Llama; the discriminator is `architectures[0]` /
`model_type`. Sliding-window attention is declared via `sliding_window`; the
kernel correctness for contexts longer than the window is covered by
PLANS.md P2.4. No end-to-end test in CI — config-only coverage.

### Phi (`Architecture.Phi`)
Phi-3 convention fuses `qkv_proj` and `gate_up_proj`; the safetensors loader
splits them into Q/K/V and gate/up via `SplitFusedProjection` so the forward
path is uniform with Llama/Mistral. Uses NeoX-style (non-interleaved) RoPE
pairs. See [docs/POSITION_ENCODING.md](POSITION_ENCODING.md).

### Qwen (`Architecture.Qwen`)
Dense Qwen2 / Qwen3 models. Qwen2 commonly ships `q/k/v_proj.bias`; Qwen3
additionally ships per-head `q_norm` / `k_norm` RMSNorm tensors. Both are
resolved optionally so Qwen2 weights load without Qwen3 tensors and vice
versa. Small SKUs tie embeddings (`tied_embeddings=true`).

### DeepSeek legacy (`Architecture.DeepSeek`)
Obsolete placeholder for older `general.architecture = deepseek` GGUF labels.
`TransformerArchitecture.CreateModel` explicitly throws for this pre-V2
variant and directs users to `DeepSeekV2` / `DeepSeekV3`, which are the
supported MLA-based DeepSeek paths. This row exists as a capability claim
audit: the enum member remains visible for public API and metadata
compatibility, but it is intentionally not a forward-path claim.

### DeepSeek-V2 (`Architecture.DeepSeekV2`) and DeepSeek-V3 (`Architecture.DeepSeekV3`)
MLA attention (see [docs/ATTENTION.md](ATTENTION.md) and
`MlaConfig` in [`src/DotLLM.Core/Models/`](../src/DotLLM.Core/Models/)):
low-rank factorised Q (`q_a_proj` / `q_b_proj` — or monolithic `q_proj` on
the Lite variant when `q_lora_rank = 0`) and KV (`kv_a_proj_with_mqa`,
`kv_a_layernorm`, `kv_b_proj`) with decoupled RoPE on the `qk_rope_head_dim`
slice only. MoE side: multi-shared-expert (DeepSeek uses plural
`mlp.shared_experts.{k}.*` with no sigmoid gate), plus a dense-MLP prefix
for the first `first_k_dense_replace` layers that is folded into
`MlpOnlyLayers`. YaRN softmax mscale² correction is applied when
`rope_scaling.factor > 1` and `mscale_all_dim != 0`; ramped YaRN frequency
rescaling is covered by the long-context DeepSeek-V2-Lite reference test.
**Phase C hybrid latent KV-cache** is the loader default for HF and GGUF:
prefill keeps Phase-A-equivalent numerics while decode stores compact
`[kv_lora_rank + qk_rope_head_dim]` latent state and uses the absorbed
read path. `MlaExpandedKvState` remains the Phase A oracle for tests that
construct `MlaConfig` directly.

### NemotronH (`Architecture.NemotronH`)
Hybrid Mamba-2 SSM + attention per-layer. Loaded **only** from GGUF —
`ModelLoader.LoadFromGguf` dispatches to `NemotronHTransformerModel`, and
`ModelLoader.LoadFromSafetensors` does not enumerate this arch. Config
parsing uses per-layer `head_count_kv` + `feed_forward_length` arrays
(hybrid layout) rather than the scalar keys; zero entries mark layers of
the "other" kind. Activation is ReLU-squared, not SiLU.

### Nemotron 3.5 Bolt on CPU (issue #1035)

[Nemotron 3.5 Bolt 74B-A9B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16) is a Puzzle (NAS) derivative of the Lightning layout and loads as `nemotron_h_moe`. It needs two features Lightning does not have (#1037):

- **Per-layer MoE geometry.** Expert counts are 240-496 per layer, widths 1536-2560, and `expert_used_count` / `expert_feed_forward_length` are per-layer arrays.
- **LatentMoE.** `moe_latent_size = 1024`.

CPU and Vulkan (#1045) implement both. CUDA (#403) runs the file with every expert resident when it fits in VRAM; on smaller GPUs the routed experts are offloaded to host memory behind a VRAM expert cache (#1070, see [MOE_OFFLOAD.md](MOE_OFFLOAD.md)).

NVIDIA's official GGUF also stores every `ssm_in` / `ssm_out` as **NVFP4** (GGUF type 40) with a per-tensor `X.scale` of about 1e-4 that multiplies the projection output. The CPU backend applies both (#1038); see [QUANTIZATION.md](QUANTIZATION.md#nvfp4-45-bitsweight-gguf-type-40-1038).

**Which GGUF:**

| file | size | loads on dotLLM CPU |
|---|---|---|
| NVIDIA `...-24GB-GGUF` (IQ2_XXS experts, NVFP4 SSM projections) | 22.0 GB | yes (#1038): NVFP4 x Q8_0 packed dot plus the per-tensor `ssm_in`/`ssm_out` scales; validated against llama.cpp |
| unsloth `UD-Q4_K_XL` (Q5_K / IQ4_XS / Q6_K / Q4_K / Q8_0) | 50.2 GB | yes (IQ4_XS has no packed CPU dot) |
| AtomicChat `AD-Q4_K_M` / `AD-Q6_K` / `AD-Q8_0` | 51.7 / 72.5 / 78.9 GB | yes: all K-quant / Q8_0, with packed CPU dots; these were the validation files |

**Throughput.** Intel Core Ultra 7 155H (AVX2 + AVX-VNNI, no AVX-512), 14 threads, 95 GB RAM with ~68-72 GB available, measured 2026-10-20. Both engines memory-map the weights, so files larger than available RAM page from NVMe and the Q6_K / Q8_0 rows are partly I/O-bound for both. `llama-bench -dev none -t 14 -p 512 -n 128 -r 1` vs `dotllm bench -d cpu --threads 14 -p 512 -n 128 -r 1 --warmup 0`:

| quant | llama.cpp b11739 pp512 / tg128 | dotLLM pp512 / tg128 | dotLLM + #1042 scan threading |
|---|---|---|---|
| AD-Q4_K_M | 11.27 / 2.63 | 2.51 / 1.87 | **4.61 / 1.84** |
| AD-Q6_K | 7.83 / 1.29 | 1.94 / 1.31 | not measured |
| AD-Q8_0 | 6.58 / 2.02 | 1.58 / 0.75 | not measured |
| NVIDIA 24GB (IQ2_XXS + NVFP4), #1038, **contended** | 2.74 / 0.50 and 2.38 / 0.80 (pp128 / tg32) | not measured | 2.31 / 0.99 and 2.30 / 0.87 (pp128 / tg32) |

The NVIDIA-file row was measured with 76-93 % CPU load from unrelated processes on the machine: two interleaved llama.cpp / dotLLM runs, so it compares the engines under the same load but its absolute numbers are not comparable with the rows above.

The dotLLM column includes the grouped-by-expert MoE prefill (#1039). Without it, AD-Q4_K_M pp512 is 1.89. Prefill is still 2.4x behind llama.cpp after #1042: the selective scan is scalar (no SIMD over `d_state`), and the grouped expert GEMMs run with only ~13 tokens per expert at pp512.

**Validating against llama.cpp.** `benchmarks/NemotronProbe` works unchanged for Bolt. Bolt has no MTP layer, so `tools/gguf_trim_mtp.py` is not needed, and stock llama.cpp b11739 loads every file above. Pass `-dev none -ngl 0` to llama.cpp and `-d cpu` to dotLLM: `bench` and `run` default to `--device auto`, which picks CUDA first.

### Mamba3 (`Architecture.Mamba3`)
Pure SSM — no attention, no convolution. Safetensors-first (no upstream
GGUF mapping as of 2026-04). Loaded via `Mamba3ConfigExtractor` (HF config
parsing), `Mamba3WeightLoader`, and `Mamba3TransformerModel`. The
**non-MIMO** path is real-weight verified against `ib-ssm/mamba3-370M-10BT`
(1.55 GB) and synthetic-fixture verified via `TinyMamba3SafetensorsLoadTests`.
The **MIMO** path was blocked until P0.3 landed (commit `0499465`): the
weight loader now resolves `mimo_x` / `mimo_z` / `mimo_o` tensors and
`[H, R, N]`-shaped B_bias / C_bias, `Mamba3TransformerModel.Forward`
dispatches to `ForwardMimo`, and `Mamba3TransformerModelMimoTests`
exercises end-to-end MIMO forward on a synthetic fixture. Real-weight
MIMO verification is indefinitely deferred (P4.3) because no public MIMO
checkpoint exists. **CUDA**: full forward path landed (`CudaMamba3TransformerModel`,
issue #346) via four dedicated F32 kernels (`mamba3_data_rope_f32`,
`mamba3_chunk_boundary_f32`, `mamba3_ssd_scan_siso_f32`,
`mamba3_ssd_scan_mimo_f32`) porting the already-validated Vulkan GLSL
compute shaders to CUDA C, plus `CudaMamba3StateCache` (four-buffer
state mirroring `CudaGdnStateCache`'s allocation idiom) and a dedicated
`CudaModelLoader.LoadMamba3FromSafetensors` entry point — safetensors-only,
same as CPU/Vulkan; `CudaModelLoader.LoadFromSafetensors`'s Mamba3 guard
redirects there by name rather than throwing, and `CreateFromGguf` still
throws (no backend has a Mamba-3 GGUF convention). SISO is synthetic-fixture
verified against the CPU oracle (`CudaMamba3ParitySyntheticTests`, single-shot
and two-chunk chunk-boundary schedules, max_abs 7.45e-9); the gated real-weight
prefill+decode parity test (`IbSsmMamba3CudaParityTests`, same
`ib-ssm/mamba3-370M-10BT` checkpoint gate as the CPU/Vulkan tests) has now run
green against the real checkpoint on an RTX 3060: prefill max_abs 1.502e-5,
prefill+decode max_abs 2.074e-5 (both well within the 3.0 tolerance), argmax
matches — CUDA is real-weight-verified, the same standing as CPU/Vulkan.
MIMO is synthetic-fixture-only on CUDA, same
as CPU/Vulkan (no public MIMO checkpoint exists anywhere). F32 only —
quantized/F16 Mamba-3 weights (Vulkan's Q4_K/Q5_K/Q6_K/Q8_0/F16/BF16 overlay
support) are not ported to CUDA in this step.

### Mixtral (`Architecture.Mixtral`)
Dense transformer with top-k MoE FFN in every layer. Discriminator is
`architectures[0] = MixtralForCausalLM` / `model_type = mixtral` — checked
before the generic "mistral" substring match so that `mistralai/Mixtral-*`
repo names don't shadow it. Tensor-name convention:
`block_sparse_moe.gate` + `experts.{j}.(w1|w2|w3)`. No shared expert.
Routed by `LoadMixtralMoeLayer`.

### Qwen-MoE (`Architecture.QwenMoe`)
Covers Qwen1.5-MoE-A2.7B, Qwen2-MoE, and Qwen3-MoE. Tensor naming follows
HF Llama convention (`mlp.experts.{j}.{gate,up,down}_proj`), not Mixtral's
`w1/w2/w3`. Qwen1.5 ships a singular `mlp.shared_expert.*` branch
optionally gated by a sigmoid over `shared_expert_gate.weight`; Qwen3
drops the shared branch entirely but adds layer-level sparsity via
`decoder_sparse_step` + `mlp_only_layers` — dense Qwen-MoE layers fall
through to the standard Llama SwiGLU loader. `LoadQwenMoeLayer` is also
reused by the DeepSeek FFN path (with plural `mlp.shared_experts.{k}.*`).

### GraniteMoe (`Architecture.GraniteMoe`)
Fused-per-expert layout: all experts of one layer live in three rank-3
tensors (`router.layer`, `input_linear`, `output_linear`). The loader
(`LoadGraniteMoeLayer`) slices expert slabs out of `input_linear`
(`[E, 2*I, H]` — w1 top half, w3 bottom half) and `output_linear`
(`[E, H, I]` — w2), allocating per-expert F32 buffers via `AllocPartAsF32`.
Unusually high top-k (8 of 40 on the 3B-A800M SKU). No shared expert.

### Qwen3MoeHybrid (`Architecture.Qwen3MoeHybrid`)
GGUF `qwen35moe` — Alibaba's Gated DeltaNet (GDN) linear-attention + sparse
MoE hybrid (Qwen3.6-35B-A3B). Each of the 40 layers carries:
- a token-mixing path: GDN (3 of every 4) or full GQA attention (every 4th
  layer, set by `qwen35moe.full_attention_interval`),
- a shared sparse MoE FFN with 256 routed experts (top-8) plus a
  sigmoid-gated shared expert.

GDN recurrence carries a full `[NVHead, DState, DState]` matrix state
updated via the delta rule (`GdnStateCache`); the CPU forward path
short-circuits all 256 routed experts through the GGUF raw quant view
(Q4_K / Q5_K / Q6_K / Q8_0 / Q5_0 / F32 / F16) without a per-forward
dequant scratch, parallelising the per-expert work across
`ComputeThreadPool`. Full-attention layers use a Q+Gate fused projection,
QK-norm, partial-rotary NeoX MultiRope, GQA SDPA, and a
sigmoid-gate-on-output before the O projection. CUDA implementation lives
in `CudaQwen3MoeHybridTransformerModel` with a model-private F16 KV cache
(F32→F16 staging on write, F16→F32 dequant on read into a shared per-call
scratch) for the 10 full-attn layers and an on-device MoE dispatcher via
`CudaMoeFfn`. Vulkan implementation lives in
`VulkanQwen3MoeHybridTransformerModel` with seven GDN-specific compute
shaders (`gdn_scan_step_f32`, `gdn_scan_multi_token_f32`,
`gdn_l2_normalize_heads_f32`, `gdn_post_scan_gate_f32`, `gdn_decay_f32`,
`sigmoid_inplace_f32`, `sigmoid_gate_mul_f32`) plus a resident
routed-bank mode, enabled automatically when the packed banks fit the device
(`DOTLLM_VK_MOE_RESIDENT=1/0` forces it) and uploaded at load (#1224).
Resident mode keeps banks packed for the quant types in
`VulkanQwen3MoeMoeUpload.s_ResidentQuantTypes` (Q3_K to Q6_K, Q5_1, Q8_0,
Q4_0, Q2_0 and the IQ family; some need integer dot product).

| Quant matrix | CPU | CUDA | Vulkan (streaming) | Vulkan (resident) |
|---|---|---|---|---|
| F32 / F16 / BF16 | Yes | Yes | Yes (F32 indexed) | Yes (F32 indexed) |
| Q4_K / Q5_K / Q8_0 | Yes (raw view) | Yes (raw-quant upload) | Yes (F32 dequant + upload) | Yes (packed on device) |
| Q6_K (incl. UD-Q6_K_XL) | Yes (raw view) | Yes (raw-quant upload) | Yes (F32 dequant + upload) | Yes (packed on device) |

No plain-HF-safetensors path (no vendor ships one) — but `SyzygyResearch/Mach-1-Additive-35B`
(Qwen3.6-35B-A3B compressed to ~1.7 bpw with a bespoke additive trellis codec, issue #266) has a
dedicated non-GGUF load path: `ModelLoader.LoadFromMach1Packed` / `Qwen35MoeConfigExtractor` /
`Qwen3MoeHybridTransformerModel.LoadFromMach1Packed` decode the codec's `packed/` HF repo layout to
dense fp32 and populate the exact same weight structures the GGUF path does — zero forward-pass
changes. See `docs/QUANTIZATION.md`'s "Mach-1 Additive Codec" section for the codec and loader
details, and its "Memory is the load-bearing constraint" note for why full 40-layer end-to-end
generation on this path is gated on RAM (~128 GB dense F32), not implementation status. `docs/ROADMAP.md`
Phase 10 and `.planning/notes/qwen35moe-gdeltanet-architecture.md` cover the GGUF-path architecture map.

### SmolLM3 (`Architecture.SmolLM3`)
Llama-shaped GQA-4 dense transformer with two SmolLM3-specific extensions:

1. **NoPE layers.** The HF config supplies a per-layer 0/1 mask
   (`no_rope_layers`) where `0` marks layers that skip RoPE entirely
   (the 3B SKU runs NoPE on layers `3, 7, 11, ..., 35`).
   `HfConfigExtractor` inverts the mask into the layer indices that
   SKIP RoPE and stores them on `ModelConfig.NoRopeLayers`;
   `TransformerModel.Forward` gates the per-layer `RoPE.Execute` call
   via `Config.IsNoRopeLayer(layer)`. The rest of the GQA pipeline
   (Q/K/V projections, attention, O-projection) is unchanged. When
   `NoRopeLayers` is null or empty the gate compiles to a fast-path
   bool check — non-SmolLM3 models pay no cost.
2. **Dense-path YaRN.** Long-context SKUs ship `rope_scaling.rope_type
   = yarn` with `factor > 1` and `original_max_position_embeddings`,
   lifting the effective context to 128k.
   `HfConfigExtractor.ExtractDenseRopeScaling` surfaces these onto
   `RoPEConfig` (`ScalingType=YaRN`, `ScalingFactor`, `OrigMaxSeqLen`,
   `BetaFast`, `BetaSlow`, `AttnFactor`), and
   `TransformerModel.BuildFromPrebuiltWeightsInternal` calls
   `RoPE.PrecomputeFrequencyTableYarn` (the same kernel DeepSeek-V2
   uses) to rebuild the cos/sin tables. The base 3B checkpoint ships
   `rope_scaling=null` and routes through the plain precompute path —
   bit-identical to non-YaRN behaviour.

Tool calling: `XmlToolCallParser` (Hermes-compatible
`<tool_call>{...}</tool_call>` wrapper, thin alias of
`HermesToolCallParser`) is the default for `Architecture.SmolLM3`;
`PythonicToolCallParser` is selected when the chat template references
`python_tools` but not `xml_tools`. The Pythonic parser converts
`function_name(arg=value, ...)` expressions to JSON arguments,
recursing through `str`/`num`/`bool`/`None`/`list`/`dict` literals and
round-tripping the final object through `System.Text.Json` for
well-formedness.
**Vulkan IQ2 family support** (commits `79cca9b` / `743984c` / `9ecce75`)
unlocks Qwen3.6-A3B-IQ2_M (~11.5 GB GGUF) and IQ2_XXS (~10.8 GB) on
Strix Halo without 4× F32 expansion at upload — the matmul kernels read
the on-disk IQ2 bytes directly with shader-side codebook lookup. The
sibling `MOSTLY_IQ2_M` file-type lands on the same `IQ2_S` block layout
the kernels accept.

**Vulkan IQ3 family support** (this branch) adds IQ3_XXS (3.0625 bpw,
98 B / 256 elements) and IQ3_S (3.4375 bpw, 110 B / 256 elements) on
the same SSBO-codebook pattern as IQ2 — the 1 KB `Iq3XxsGrid` and 2 KB
`Iq3SGrid` tables are uploaded once per model and shared across the 6
IQ3 matmul/dequant kernels via `Iq3Codebooks`. CPU dequant + Vulkan
dequant + GEMV + GEMM are bit-perfect against the ggml-quants.c
reference (16 parity tests). Upload-path predicates land in
`VulkanWeights`; per-host matmul dispatch shipped in commits `07f391f`
(dense), `48d65fe` (Qwen3MoeHybrid), `146d747` (NemotronH), `ad6b853`
(Mamba3) — IQ3 now usable end-to-end across all 4 Vulkan transformer
hosts.

### gpt-oss (`Architecture.GptOss`)
OpenAI's gpt-oss-20b/120b GGUF architecture (`general.architecture = gpt-oss`,
llama.cpp `LLM_ARCH_OPENAI_MOE`). Every layer combines GQA attention with a
learned per-head attention-sink logit joining the softmax denominator and an
alternating sliding-window/dense pattern (window 128 on even layers, dense on
odd — `SlidingWindowPattern=2`); the FFN is a routed MoE in every layer (32
experts, top-4, softmax-after-top-k, clamped `swiglu_oai` activation, MXFP4
expert weights). See [docs/MODEL_CONFIG.md](MODEL_CONFIG.md) (gpt-oss
section) for the full tensor/field map.

**CPU**: fully implemented and exercised by a synthetic GGUF fixture
(`TransformerModelGptOssForwardTests`) covering attention sinks, alternating
SWA, and MXFP4 MoE together; no real-weight CPU parity run is recorded.

**CUDA**: implemented — gpt-oss loads and runs end-to-end on the CUDA backend
as of issue #365. `CudaModelLoader.CreateFromGguf` routes `Architecture.GptOss`
to the plain `CudaTransformerModel` (it is Llama-shaped: GQA attention + routed
MoE, standard `blk.N` tensor naming), mirroring the CPU
`ModelLoader.CreateCpuModelFromGguf` default arm.

Support arrived across three issues, each verified in isolation, and the
composition of all three is gated by
`CudaGptOssParitySyntheticTests.CudaForward_GptOssAllFeatures_PrefillVsCpu_LastTokenLogitsMatch`
— a synthetic 4-layer gpt-oss GGUF with attention sinks (distinct per head,
under GQA 4Q/2KV), alternating SWA (window 8, `SlidingWindowPattern=2`, seqLen
24 = 3x the window so dense layers have a genuinely wider receptive field),
dense YaRN RoPE (factor 32 over an original context of 8 — gpt-oss's own 32x
ratio; the factor increase from 2→32 raises the mscale multiplier from
≈1.0693 to ≈1.3466, scaling cos/sin — and therefore Q, K and every attention
score, including at position 0 — and also divides the interpolated ramp
dimensions' frequencies by 32 instead of 2, 16x more compression on those
dimensions; the original-context change to 8 preserves gpt-oss's real shipped
ratio but is numerically inert at this fixture's small head dimension, see
the effect-size test's remarks for the derivation), and biased MXFP4 MoE
experts all simultaneously active, compared against the CPU oracle through
`CudaModelLoader.CreateFromGguf` itself. Observed max |diff| on last-token
logits: 1.022E-003 against a tolerance of 8.0E-003, on a real RTX 3060
(2026-09-02). A companion CPU-only test measures each of the five feature
behaviours' individual effect on the logits (1.020E-001 to 5.856E-001, every
one ≥12x the tolerance) to prove the tolerance is tight enough to catch any of
them being dropped.

The three contributing issues:
- **#348** — MoE per-expert bias and clamped `swiglu_oai` activation in
  `CudaMoeWeightsLoader`/`CudaMoeFfn`.
- **#365** — per-head attention sinks: `attn_sinks.weight` uploaded as
  `TransformerLayerWeights.AttnSinksDevice` and consumed by a sink epilogue in
  both the `attention_f32` and `attention_f16` kernels (the FP16 path is the
  one gpt-oss's default dense dispatch actually takes). Flash/G3/native-paged
  attention are gated away from sink-bearing layers.
- **#366** — the two attention gaps below, both kernel-level parity-verified
  against the CPU oracle on a real RTX 3060:
  - **Alternating sliding-window attention** — per-layer window resolution now
    matches CPU semantics across every CUDA attention dispatch site.
  - **Dense YaRN RoPE scaling** — CUDA RoPE previously ignored `rope_scaling`
    entirely. For gpt-oss's shipped config (`factor=32`, `attn_factor` absent
    → 1.0) this was a ~34.7% Q/K divergence at position 0, because gpt-oss's
    mscale formula (`AttnFactor * (1 + 0.1*ln(factor))`) is architecture-gated
    and applies even at `pos=0`; other dense-YaRN checkpoints without that
    gate see a smaller, ramp-only divergence at `pos > 0`. Not gpt-oss-specific
    — the same fix corrects CUDA's dense RoPE for any checkpoint that reaches
    the shared YaRN path (confirmed: SmolLM3's 128k SKU; unconfirmed for
    official Meta Llama 3.1, whose native `rope_type=llama3` NTK scaling is a
    distinct scheme dotLLM does not implement — only Llama-family checkpoints
    that ship `rope_type=yarn` instead take this path). Fixed via a
    host-precomputed inverse-frequency + mscale upload sharing the CPU math as
    the single source of truth.

**Llama-3.x `rope_freqs.weight` and Mistral-3 attention temperature (#743).** GGUF Llama-3.1/3.2/3.3 carry
the llama3 NTK scaling as a per-pair `rope_freqs.weight` divisor table (llama.cpp `freq_factors`); it is now
folded into the dense RoPE table on **CPU, Vulkan and CUDA** (angle = pos * theta^(-2i/d) / factor[i], every layer;
`DenseRopeFreqFactors.Select` is the single gate). Combining the tensor with dense YaRN is refused at load.
Llama-3.2-1B Q8_0, ctx 4096, 3 chunks wikitext-2 LF: PPL 11.1899 (was 11.2205) vs llama.cpp CPU 11.1840.
`mistral3.attention.temperature_scale` (Ministral-3) multiplies each post-RoPE query by
`log(floor(pos / n_ctx_orig_yarn) + 1) * scale + 1` (`ModelConfig.AttnTemperatureAt`); implemented on CPU and
Vulkan, **refused at load on CUDA** (needs a PTX rebuild on the CUDA box). The generic Vulkan host still does not apply dense YaRN to these checkpoints (gpt-oss sets up its own YaRN table in `InitGptOss`).

**No real-weight CUDA run yet.** All CUDA verification above is against
synthetic fixtures. No `gpt-oss-20b-mxfp4.gguf` is present in
`~/.dotllm/test-cache/`, `E:\dotllm-test-cache\`, or the HF hub cache
(checked 2026-09-02), so numerical validation against llama.cpp on real
weights remains pending — the same caveat that applies to the CPU backend.

**Vulkan**: implemented on the single-device `VulkanTransformerModel` (attention sinks in the GQA flash kernels, clamped OAI SwiGLU, MXFP4 expert banks, grouped coopmat MoE prefill; `GptOssVulkanRealModelParityTests`; gpt-oss-20b pp512 730-780 tok/s on Strix, see [VULKAN.md](VULKAN.md)). It is still refused on the multi-device pipeline model.

## Legend

| Tag | Meaning |
|---|---|
| `verified: real weights` | A real HuggingFace checkpoint is downloaded (off-CI, gated on env var or conventional path) and `Forward` returns finite logits with non-zero stddev. Exact test name + checkpoint cited. |
| `verified: tiny-random` | A tiny-random HF checkpoint (KB–MB, weights are random but shapes match the architecture) is fetched by the test runner into `~/.dotllm/models/` (the one model store, #1279), config is parsed and asserted, and — where the tiny-random ships usable weights — a forward pass runs. |
| `verified: tiny-random (synthetic)` | The test builds a deterministic miniature checkpoint on disk at run time because no public tiny-random exists (Mamba-3 is the sole case). |
| `planned` | Enum variant exists but no working load-and-forward path. Tagged when the loader throws `NotSupportedException` or no dispatch arm covers the variant. |
| `legacy placeholder` | Public enum value is retained for metadata/API compatibility but is obsolete and intentionally not a supported forward path. |

Evidence citations point to test types under
[`tests/DotLLM.Tests.Integration/Models/Loaders/`](../tests/DotLLM.Tests.Integration/Models/Loaders/)
and
[`tests/DotLLM.Tests.Integration/Engine/`](../tests/DotLLM.Tests.Integration/Engine/).

## See also

- [docs/MODEL_CONFIG.md](MODEL_CONFIG.md) — `ModelConfig` schema and the parameterised architecture pattern
- [docs/ARCHITECTURE.md](ARCHITECTURE.md) — system data flow
- [docs/GGUF_FORMAT.md](GGUF_FORMAT.md) — GGUF key conventions consumed by `GgufModelConfigExtractor`
- [docs/ATTENTION.md](ATTENTION.md) — GQA / MLA kernel selection
- [docs/POSITION_ENCODING.md](POSITION_ENCODING.md) — RoPE Norm vs NeoX pair conventions
- [docs/ROADMAP.md](ROADMAP.md) — step-by-step plan
- [PLANS.md](../PLANS.md) — outstanding gaps on `feature/mamba-3`
