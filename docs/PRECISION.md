# Numeric Precision per Operation and Device

> **Status (#1109, 2026-10-23).** CPU, CUDA and Vulkan arms are measured; their evidence is condensed in §5 (tables
> E1–E12). Raw results: `.docs/precision/{cpu,cuda,vulkan}/RESULTS.md`, `.docs/precision/SURVEY.md` and
> `.docs/precision/raw/` (git-ignored, local). Follow-up issues are listed in §7.

## 1. Rules and how to read this document

The hard rules live in [`CLAUDE.md` → Precision & Expansion Rules](../CLAUDE.md#precision--expansion-rules-user-decisions-2026-10-22-1107)
(#1107). §6 maps each rule to the evidence here.

1. **No FP32 tensor storage on hot paths.** FP16/BF16 is the widest stored default; evaluate formats below FP16 too.
2. **Quantized weights and KV run quantized.** Dequantize inside the tile load, never into a wider stored copy.
3. **Disk ↔ device transfers go direct.** (Outside this study's measurements.)

Terms:

- **Storage** is the dtype written to memory; **compute** is the ALU/tensor-core operand dtype; **acc** is the
  accumulator.
- `W4A8` = 4-bit weights × 8-bit activations. `Q8_0`/`Q8_1` = int8 with one scale per 32 (Q8_1 adds the block sum);
  `Q8_K` = one scale per 256.
- **Accuracy bar:** KL(ref ‖ test) over the full vocabulary, gated on the **median** (or trimmed mean) plus the outlier
  rate (rows with KL > 1e-3 / 1e-2) and top-1 agreement. Mean KL is reported but not gated: massive-activation rows
  dominate it.
- Evidence is cited as **E1–E21** (§5). `[lit]` marks a literature-only claim; `not measured (#n)` names the issue that
  will measure it.

---

## 2. Device capability matrix

Peak rates are per clock relative to the device's own FP32 FMA, from vendor whitepapers, ISA guides, uops.info and
local `vulkaninfo`/CPUID probes (2026-10-22). **Measured** rows come from E1–E12 and override the peak where they
disagree.

| | RTX 3060 (GA106, CC 8.6) | Radeon 8060S (gfx1151) | Arc iGPU (Xe-LPG, MTL) | Core Ultra 7 155H | Ryzen AI Max+ 395 (Zen 5) | Xeon X5670 (Westmere) |
|---|---|---|---|---|---|---|
| FP32 | 1× (12.7 TF) | 1× (14.8 TF; 2× with VOPD) | 1× (4.6 TF) | 1× (16 FMA/clk/P-core) | 1× (32 FMA/clk, full 512-bit) | 1× (no FMA) |
| FP16 | mma 4× (F16 acc) / **2× (F32 acc, GeForce half rate)**; HFMA2 1–2× (not measured) | WMMA ≈4×; `v_pk_fma_f16` 2× | packed 2× | storage only (F16C) | storage only (no AVX512-FP16) | **no F16C**: software convert |
| BF16 | mma 2× (F32 acc only) | WMMA ≈4× in ISA; **no bf16 coopmat** in either driver | none | shift-convert | `VDPBF16PS` 2× (preview runtime only) | shift-convert |
| FP8 | **none** | **none** | none | none | none | none |
| INT8 peak | mma **8×**; dp4a | WMMA iu8 = f16 rate (bytes only) | DP4a 4× | `VPDPBUSD ymm` 4× | `VPDPBUSD zmm` 4× | SSSE3 `pmaddubsw` ≈1× |
| INT4 | mma 16× | WMMA iu4 2× iu8 | none | none | none | none |
| Bandwidth (spec) | 360 GB/s, 12 GB | ≈256 GB/s LPDDR5X, shared | ≈90 GB/s DDR5-5600, shared | ≈90 GB/s | ≈256 GB/s shared | ≈32 GB/s per socket, NUMA |
| **Measured (E1, E2, E9–E12)** | plain F16-acc GEMM only **1.11–1.20×** end to end on Bonsai prefill; dp4a W2A8 MMQ 0.82–0.93× of the dequant + COMPUTE_32F path | **F16-accumulate coopmat no faster than F32-accumulate** (1.00–1.01×); Q8_0 prefill: F32-acc coopmat 1.10–1.25× faster than dp4a MMQ; int8 MMVQ decode 1.6× (Q4_0) / parity (Q8_0) vs F32-in | **every F16 arithmetic variant slower** (0.60–0.68×; compiler emits no packed FMA); DP4a MMQ prefill **34×** the scalar F32 GEMM; int8 MMVQ decode 1.3–1.7× | **VNNI = AVX2 maddubs** (1.00×); F32 GEMV reaches 23–26 GB/s on 6 P-cores (issue-bound, not DRAM-bound) | **VNNI 0.91×, AVX-512BW 0.82× of AVX2** per core; 8 cores reach ≈59 GB/s (F32 GEMV); multithreaded AVX-512BW +5–10% | F32 GEMV 9.9 GB/s (1 socket) / 21.4 GB/s (2); `GemvF16` 0.58×, BF16 shift-widen 1.41× of F32 (1 thread) |

Corrections against the draft:

- **VNNI's 4× peak does not show up** on the 155H or Zen 5: integer paths win by reading fewer bytes and doing less
  widening, not by VNNI (E1). .NET 10 cannot reach 512-bit VNNI on Zen 5 at all (`Avx10v1` reports unsupported).
- **Zen 5 CPU bandwidth:** 8 cores reach ≈59 GB/s, so CPU decode on Strix is DRAM-bound at 8 threads (E1).
- **3060 tensor-core peaks:** `.docs/precision/cuda/RESULTS.md` §4 quotes half of the whitepaper-derived figures used
  here (e.g. 25.5 vs 50.9 TF for F16-acc). The ratios agree; only the absolute scale differs. Use the ratios.
- **F16-acc HMMA's 2× rate does not become 2× prefill:** prefill is also bound by the F16 dequant expansion and, at 8k,
  attention (E2).
- **Vulkan features:** the device now enables `shaderFloat16`, 16-bit storage and `shaderInt8` (#374, fixed on `dev`
  in 972d5c53), so F16 storage on Vulkan is unblocked.
- **Westmere:** BF16 is the cheaper 16-bit format (shift vs software F16), now measured (E1).
- **Strix (RDNA 3.5):** F16- and F32-accumulate WMMA run at one rate, so F16 accumulation buys nothing and costs 13× the
  3060's F16-acc error (median KL 1.6e-3 on Bonsai). The draft's "F16-acc rate gain UNVERIFIED" is now **no** (E11).
- **Arc:** packed F16 (2× peak) does not materialise; the scalar F32 kernels are the right ones (E9, E10).

### 2.1 Engine practice (survey; links in `.docs/precision/SURVEY.md` §5)

| op class | llama.cpp | vLLM | TensorRT-LLM | SGLang | MLX |
|---|---|---|---|---|---|
| weight GEMM | CPU W?A8 (`vec_dot_type` Q8_0/Q8_1/Q8_K); CUDA int8-mma MMQ on Turing+ at any batch; cuBLAS fallback F16 + `COMPUTE_16F` | Marlin W4A16, F32 acc | cuBLASLt `COMPUTE_32F`; INT8 SmoothQuant | FP8 block-scale, F32 acc | group-64 4-bit, F32 acc |
| activations | **F32** | model dtype | model dtype | model dtype | model dtype |
| KV | K/V types independent (f16 … q4_0) | fp8 / int8 / nvfp4 | INT8/FP8 | fp8 / bf16 / fp4 | 8-bit group-64 |
| attention acc | CUDA FA: KQ F32, **PV half2**; CPU/Vulkan F32 | F32 | FP16 FMHA BMM1 F16 by default | F32 | F32 |
| norms | Σx² in **double** (CPU) | F32 | — | — | F32 |
| SSM/GDN state | **F32, hard-coded** | F32 for NemotronH / Qwen3.5 | `auto` | **F32** | **F32** |
| logits | F32 buffer | model dtype head; sampler F32 | — | — | — |
| split partials | F32 | F32 (Marlin reduce) | — | — | — |

llama.cpp accepts F16 accumulation but opts specific models back into F32 (GLM4 FFN-down and `wo`, #13101; non-FA KQ);
dotLLM's equivalent is "F16 where measured, F32 promotion where K is long" (E2).

---

## 3. Keep FP32 because …

Only what the data proved. Everything here is **in registers or within a tile**, not storage.

| # | what | where | evidence |
|---|---|---|---|
| K1 | **P·V accumulator across KV tiles** (flash prefill O) | CUDA and Vulkan, every device, every depth | CUDA: whole-range F16 O drifts with depth, median KL 1.7e-5 at 4k → 4.4e-4 at 32k → **8.8e-4 at 100k**, 47% of rows > 1e-3 at 100k (E7). Strix: 7.8e-6 at 2k → **2.8e-3 at 128k, 73.6% of rows > 1e-3, 10% > 1e-2, top-1 94.7%**; Tev1-4B PPL **+18%** at 128k (E9). F16 *within* a tile, F32 across (pv16t), is at the noise floor on both, but buys nothing (CUDA ≤ 0.3%, Strix 0.94–0.96×, Arc 0.61×). |
| K2 | **F32 promotion every ≤ 256 K-terms** in FP GEMM | CUDA prefill (any FP-accumulate GEMM with long K) | Plain F16 accumulation error grows with K: 2.0e-3 at K = 5,120 → **7.6e-3 at K = 17,408** (ffn_down, 3.7×). End to end: median KL 1.16e-4, 1.1% of rows > 1e-3, 0.6% top-1 flips. Promotion every 256 → median KL **6.3e-6** (18× lower), no row > 1e-3, 99.8% top-1. Promotion every 1,024 → 2.4e-5. (E2) |
| K2v | **F32 accumulation throughout** the coopmat GEMMs | Vulkan Strix (PQ2_0 ladder, Q8_0, Q4_0) | F16 accumulation: Bonsai median KL **1.6e-3**, 65.8% of rows > 1e-3, top-1 96.7%; Q4_0 KL max 0.106; **speed 1.00–1.01×** (one WMMA rate on RDNA 3.5). The promote-every-256 variant could not be measured (driver compiler crash) and has nothing to gain here. (E11, E12) |
| K6 | **Decode P·V accumulators** | Vulkan (Strix, Arc) | F16: median KL 7e-9 at 2k → **7.5e-5 at 128k** (Bonsai), 1.75e-4 with 2.1% of rows > 1e-2 and PPL +1.0% (Tev1-4B); no speed (the pass is bandwidth-bound). (E10) |
| K3 | **Softmax running max / sum and the online rescale** | CPU (registers only); every GPU kernel | No CPU here has FP16 arithmetic, so F32 accumulation is free. Vulkan decode with F16 statistics is accuracy-free at today's split sizes (KL ≤ 1.2e-8) but gives **no speed** (±1%), and would stagnate with fewer, longer splits; keep F32 (E10). GPU prefill variants never narrowed *m*/*ℓ* (E7, E9). |
| K4 | **RMSNorm sum of squares** | CPU (registers only), all backends by policy | Same as K3: F32 accumulate is free on AVX2/SSE; FP16 x² overflows above |x| ≈ 256 `[lit]`. |
| K5 | **Per-block scale promotion** `d_w·d_x·Σint32` | CPU int8 dots (per 32 for Q8_0/Q8_1, per 32-sub-block within 256 for Q8_K); CUDA MMQ | int32 cannot overflow inside a 32-element block (32·127·127 < 2³¹); this *is* the chunked promotion of K2 for integer paths (E4). |

**F32 kept by policy, not proven** — each needs a measurement and the user's sign-off under rule 1:

| what | status |
|---|---|
| Recurrent (GDN/SSM) carried state and its snapshots | not measured → **#1144** (engines unanimous on F32 `[lit]`; HF `mamba_ssm_dtype: float32` is evidence, not exemption) |
| **Olala (OVHcloud) Mamba-3 recurrent state**: SSM matrix `h`, rotary phase, trapezoid K/V boundary, and the V-layer token-shift last K/V (`OlalaStatePolicy`; 7A1B: 1.5 MiB + 6 KiB + 96 KiB + 12 KiB per M layer, 44 MiB + 3 MiB per sequence) | **explicit exception, user sign-off 2026-11-25**, per architecture only (a compile-time constant of `Architecture.Olala`; no env var / global setting narrows it; `OlalaOracleTests.RecurrentState_IsF32_ByArchitecturePolicy` fails if the buffers are narrowed). Evidence for F32: OVH serve with vLLM `--mamba-ssm-cache-dtype float32`; the OVH llama.cpp fork keeps the state F32 and documents that a reduced-precision state "degrades long generations into repetition loops". Not measured by us → **#1971** (KL/PPL and long-generation greedy drift vs the F32-state reference, per sub-state). **Not precedent** for any other storage. **Extension 2026-11-25 (user ruling): token-shift last K/V and the trapezoid carry stay F32 too** (HF keeps them in the model dtype); guard test covers all of them. |
| Split-KV *m*/*ℓ* (LSE) partials, split-K combine | not measured → **#1144** (an F16 LSE at magnitude 20 gives ≈1.6% weight error `[lit, derived]`) |
| Sampled-row logits and the V-wide LSE | policy (4·V B per sampled row) → bounded to sampled rows by **#1137** |
| RoPE angle `pos·θ` (F64 for the YaRN ramp) | compute only; F16 cos/sin tables not measured → **#1142** |
| Residual stream of models that overflow F16 (BitNet) | per-model exception; measurement → **#1138**. Flint (3.5e4) instead carries an F16 stream scaled by 1/8 on CUDA (E13) |

**Activation range exception (Olala, #1969):** the OVHcloud Olala activations are documented to reach ~1e14 (M-mixer outputs, the `attn_output` input) and ~1e9 (ReLU² of the experts,
the `ffn_down_*` input), far beyond FP16's 65,504, and OVH's own recipe keeps exactly those tensors BF16/Q6_K (`q8_0-safe2`) because an FP16-scaled Q8_0 activation quantiser overflows to NaN. For this
architecture FP16 activation storage, FP16 scratch and FP16 activation scales on those two paths are **not allowed on any backend** (CPU uses F32 activations; the #1138 F16-activation defaults do not apply;
GPU ports keep BF16 there: it has the F32 exponent range, so F32 storage still needs sign-off under rule 1, and anything narrower than BF16 needs sign-off too). See `docs/OLALA.md` §3.

**Not justified anywhere:** F32 weights, F32 KV, F32 MTP/draft KV, F32 inter-kernel activations (pending #1138), F32
embedding tables.

**Not required either:** the Vulkan GQA prefill's **Q hi/lo split** (an extra F16 term carrying Q's F32 residual into
QKᵀ). Dropping it gives KL at the noise floor (median ≤ 1.5e-7, max ≤ 4.7e-6 at 2k–128k on Bonsai; no Tev1 row
> 1e-3) and 1.67× attention, 1.46× a 1k prefill tile at 128k (E9). The unit test that needs it uses scores 2–3× and a
dropped term 4–8× larger than 50 M real Bonsai rows produce. Turning it off is the user's call: **#1148**.

---

## 4. Per-operation recommendations by device

"Xeon+3060" is the T5500 pairing: the 3060 holds what fits; the Xeon runs overflow layers, embedding and possibly the
LM head. Its GPU side follows the RTX 3060 column.

### 4.1 Recommendation matrix

| operation | 155H | Zen 5 | Xeon SSE4.2 | Xeon+3060 (CPU side) | RTX 3060 | Strix 8060S | Arc | evidence |
|---|---|---|---|---|---|---|---|---|
| **Weight GEMV (decode)** | int8 activations (Q8_0/Q8_1/Q8_K), AVX2 maddubs; VNNI optional | int8 activations, AVX2 maddubs; AVX-512BW only multithreaded (+5–10%) | int8 activations, SSSE3 (**only** viable tier) | keep the GGUF's quant format, W4A8/W8A8; prefer Q4_K/Q4_0 over Q8_0 | quantized weights × Q8_1 activations, dp4a (done) | **int8 MMVQ** (Q4_0 1.6×, Q8_0 parity vs F32-in; KL 1–3e-4) | **int8 MMVQ** (1.3–1.7× vs F32-in) | E1, E4, E12 |
| **Weight GEMM (prefill)** | Q4_K int8 tile; **Q8_0/Q4_0 need the Q4_K-style int8 microkernel (#1119)** | same; Q8_0 int8 today 0.6× of F32 | Q8_0 int8 R4 (1.4–1.6× F32); Q4_0 no gain | prefill on the 3060 where possible; else Q8_0 int8 | **int8-mma MMQ, Q8_1 activations, no weight expansion** (#1132 hybrid, #1135 dense) | f16 coopmat with in-tile dequant, **F32 acc**; Q8_0: **coopmat default (#1150)**: 1.08–1.30× over dp4a MMQ and KL 9e-7 vs F32 where MMQ is 3.9e-4 (E12b); hybrid IQ4_NL/K-quants still scalar F32 (#1149) | **DP4a MMQ (34× the scalar F32 GEMM)**; hybrid host gap #1149 | E2, E3, E11, E12 |
| **FP GEMM accumulator** | F32 (no F16 ALU) | F32 / int32 | F32 / int32 | F32 / int32 | F16 within ≤ 256 K, **F32 across** (fused, K2); plain `COMPUTE_16F` rejected for Bonsai | **F32** (F16-acc no faster, KL 1.6e-3; K2v) | int32 | E2, E11 |
| **Attention QKᵀ** | int8 QKᵀ over q8_0 K (+10–25%) | int8 QKᵀ (+20–35%) | **int8 QKᵀ (~1.9×)** | int8 QKᵀ over q8_0 (after #970, #1120) | F32 S default; F16 S with exact pre-scale is safe (1.2e-4 at 100k) for ≤ 5% | F32 S; **Q as plain F16, no hi/lo split** (1.67×, #1148, needs sign-off); F16 S rejected (Tev1 tail KL 1.47) | F32 (F16 variants 0.66×) | E7, E8, E9 |
| **Attention P·V** | F32 acc | F32 acc | F32 acc | F32 acc | **F32 across tiles (K1)**; F16 within a tile allowed, no gain | **F32 across tiles (K1)**; within-tile F16 0.94× → F32; decode P·V F32 (K6) | F32 (F16 0.61×) | E7, E9, E10 |
| **Softmax / norm reductions** | F32 registers | F32 registers | F32 registers | F32 registers | F32 registers | F32 registers (F16 stats accurate but no gain) | F32 registers | K3, K4, E10 |
| **KV storage** | **q8_0** (0.53× F16 bytes); F16/BF16 safe; never q4_0 K | q8_0 (1.43× decode vs F32 at 16k) | q8_0 + int8 QKᵀ; **never F16** (software widen) | q8_0 + int8 QKᵀ | **q8_0 default; K8V4 when memory forces it; q4_0 last** (#1133) | hybrid F16 default (#1102), q8_0 in-tile (#1112); **dense host F32 → F16 done** (Llama-1B KL ~5e-4, 3B ~1e-6–2e-4, Qwen3-4B 4e-7; #1151) | same as Strix | E5, E6, E10b |
| **Recurrent state** | F32 (pending #1144) | same | same | same | same | same | same | — |
| **MTP / draft KV** | trunk KV type (#1141) | same | same | same | **trunk KV type, done** (#1095: 16,392 → 1,156 B/token at q4_0, acceptance 2.267 → 2.262) | trunk type (#1141); F16 measured invisible (8 → 4 KiB/token, KL 3.4e-8) | trunk type (#1141) | PR #1126, E10b |
| **LM head weights** | quantized, int8 GEMV | same | same | quantized on whichever side holds it | **packed ≤ 8-row chunks, no F16 copy** (done, #1099: 2,425 → 170 MiB, PPL +0.03%) | packed | packed | PR #1125 |
| **Logits** | F32 for sampled/scored rows only (#1137) | same | same | same | same (+486 MiB per 512-row window today) | same | same | — |
| **Embeddings** | GGUF quant type, one row dequantized per token | same | same | same, CPU-side lookup | same; no load-time F16 table (#1135) | packed, not F32 (#919) | packed | — |
| **Activations / scratch** | F16 or BF16 (not measured, #1138); fuse norm → Q8 at decode | same | **BF16** (no F16C) | hand-off to the 3060 in F16/BF16 (6 KB/token on 3B) | F16 (dense path already); hybrid F32 → F16 (#1138) | F16 (#1138; ffn-down F16 tile measured 13.5 → 23.5 TF) | F16 | E1 |
| **Ternary adapter per-row scales** (metadata, #1620) | **F16 default** (RNE at load; per-circuit F32 fallback outside 6.1e-5..65504; `DOTLLM_TERNARY_SCALES=f32` forces F32) | same | same | same | CPU adapter only | CPU adapter only | CPU adapter only | E15 |
| **Weights that must be 16-bit** | BF16 shift-widen kernel (#1118) | BF16 (`VDPBF16PS` on the preview track) | **BF16, not F16** | BF16 | F16 | F16 | F16 | E1 |

### 4.2 Notes per operation class

**Weight GEMV / GEMM (E1–E4).**

- Integer activations win on **every CPU**: Xeon 5–8× over the float tier, 155H 1.2–1.6×, Zen 5 at parity
  (DRAM-bound, so formats win by bytes: Q4_K 7.1×, Q4_0 4.7×, Q8_0 3.0× over F32).
- Per-32 activation scales cost KL ≈ 1–2e-4 (ΔNLL ≈ 0). Q8_K's single scale per 256 costs 5–10× that (1.07e-3, 2.25%
  of rows > 1e-2), still ΔNLL ≈ 0. A Q8_K variant with per-32 sub-scales would recover it if K-quant accuracy is chased.
- F16 and BF16 weight paths have **kernel defects, not format defects**: `GemmF16` 0.18–0.24× of `GemmF32`, `GemvF16`
  0.69× on the 155H (#1117); BF16 has no kernel (dequant-rows 0.43×) while a shift-widen kernel runs 1.4–2.5× (#1118).
- CUDA: W2A8 (Q8_1 activations, int32 accumulate) is **more accurate than plain F16 accumulation** (median KL 5.1e-5 vs
  1.16e-4) and its per-projection error is flat in K (2.3–4.6e-3 relative), while F16-acc grows with K.

**Attention (E7, E8).**

- CPU decode attention is latency-bound per key at hd = 128 (≤ 6 GB/s on the 155H, ≤ 32 GB/s on Zen 5), so narrower KV
  buys memory, not speed, until the kernel is restructured. Production quantized-KV attention re-dequantizes each tile
  once per query head in a GQA group (#970).
- CUDA: F16 QKᵀ holds only because Bonsai's scale is a power of two and q/k are RMS-normed; recheck for unnormalized
  models. Verdict for the 3060: keep F32 accumulators; qk16 only if ≥ 100k prefill attention becomes the bottleneck.
- Vulkan agrees on every accumulator (E9, E10). The one real Vulkan win is dropping the Q hi/lo split (1.67× attention,
  KL at the noise floor; #1148). Real Bonsai scores stay at |s| ≤ 32.6 from 2k to 128k (q/k are RMS-normed); re-check
  with `DOTLLM_VK_EXP_FA_ACC=stats` for any model whose q/k are not normed. F16 S (qk16) has a heavy tail on Tev1-4B
  (one row at KL 1.47) and is rejected.

**KV storage (E5, E6).**

- **K needs ≥ 8 bits; V tolerates 4.** q4_0 *K* fails on both backends; K8V4 is the middle ground.
- At 4k, decode tok/s is format-independent on CPU (weights dominate); at 16k, q8_0 is 1.43× F32 on Zen 5. On the Xeon,
  today's production q8_0 path is 0.67× of F32 (0.86× with the int8-QKᵀ prototype) because of the per-head re-dequant.
- On the 3060, q8_0 costs nothing measurable (KL ≤ 9e-5 median, 100% top-1) at 53% of F16's bytes.
- Vulkan's remaining F32 KV stores narrow to F16 cleanly: the MTP head is invisible (KL 3.4e-8), and the dense host costs
  Llama-1B ~5e-4 median (the CPU F16 figure on the same model) and Llama-3B Q4_0 ≤ 2e-4 (E10b; #1151, #1141). Vulkan
  q8_0/K8V4/q4_0 KV on the hybrid host is not measured yet (#1112).

**Recurrent / MTP state.** The carried state is rewritten every token, so storage rounding compounds; it is O(1) in
sequence length, so narrowing saves little. Keep F32 pending #1144. MTP/draft KV follows the trunk: the verify step
keeps the output exact, so tune by acceptance × cost, not KL (#1095 measured no acceptance change at q4_0).

**RoPE.** Compute the angle in F32 (F64 for YaRN); GPUs compute sin/cos in-kernel (no table). CPU F32 tables are
duplicated (64 MiB × 2 at 128k on Llama-8B); F16 tables from F32 angles are not measured (#1142).

**Split partials.** *m*/*ℓ* stay F32 (a few KB); split-K slabs to F16 are not measured (#1144). Split-KV O partials are F16
on all three backends: CPU (E18), CUDA (below) and Vulkan's v2 grouped decode pass (E21).
CUDA dense decode (#1922) stores its split-KV O partials **normalised** (o/ℓ, bounded by max|v|) in **F16** with *m*, *ℓ*
F32 (James's ruling, 2026-11-20; the unnormalised form overflows F16 on a long split, guarded by a flat-score |V|≈20 32K test).
Kernel level (RTX 3060, F64 oracle over F16 inputs): max |err| F16 partials vs F32 partials 2.9e-4 vs 2.9e-4 at short seqKv,
1.3e-5 vs 1.1e-5 at 32K; no time difference. Teacher-forced on Qwen3-4B Q4_K_M, 800 decode steps at depth 6,000 (`CudaDenseDecodeQualityGateTests`, framework 2026-11-21), PPL change vs the scalar kernel for F16 / F32 partials: f16 KV -0.057% / -0.044%, q8_0 -0.061% / +0.114%, q4_0 +0.230% / -0.465%, tq4 -0.172% / -0.871%; mean KL vs scalar 6.5e-4 / 6.6e-4 (f16), 9.0e-4 / 9.0e-4 (q8_0), 2.71e-2 / 2.73e-2 (q4_0), 1.99e-2 / 2.16e-2 (tq4). F16 partials are indistinguishable from F32; the q4_0 / tq4 spread is quantized-KV drift digitisation, equal in both arms. Decision (James 2026-11-21, bench 2026-11-22): F16 normalised partials ship, default on together with the step decode graph; the F32-partial control entries were removed, and the scratch is F16 (Qwen3-4B / RTX 3060: about 25 KiB). Kill switches `DOTLLM_CUDA_DENSE_DECODE_V2=0` (kernel) and `DOTLLM_CUDA_STEP_GRAPH=0` (graph).

---

## 5. Measured evidence

Dated 2026-10-22/23. CPU models: Llama-3.2-3B Q8_0 (Q4_0 / Q4_K_M requantized from it, valid for activation-format
comparisons only) and Llama-3.2-1B Q8_0. CUDA model: Bonsai-2 27B PQ2_0-MTP (hidden 5,120, FFN 17,408, 64 layers, 16
full-attention, 24/4 heads × 256, vocab 248,320). 155H absolutes were taken under 97–100% background load (a quiet
re-run reproduced every ratio); use same-run ratios only.

### E1 — CPU weight GEMV, production entry points (ffn gate/up 8192×3072, COLD, speed × `GemvF32`)

| format (path) | 155H t6 | 155H t6 VNNI off | Strix t8 | Strix t16 | Xeon t1 | Xeon t6 | Xeon t12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F32 `GemvF32` (GB/s) | 1.00 (24.7) | 1.00 (26.1) | 1.00 (≈59) | 1.00 | 1.00 (8.6) | 1.00 (9.9) | 1.00 (21.4) |
| F16 `GemvF16` | **0.69** | 0.80 | 2.02 | 1.58 | 0.58 | 1.28 | 1.40 |
| BF16 dequant-rows (no kernel) | **0.43** | 0.59 | 1.82 | 1.07 | 0.38 | 0.96 | 1.03 |
| BF16 shift-widen (study kernel) | 1.44 | 1.64 | 2.06 | 1.71 | 1.41 | 1.72 | 1.90 |
| Q8_0 float tier | 1.07 | 1.38 | **3.72** | 2.58 | 0.25 | 0.72 | 0.70 |
| Q8_0 int8 `GemvQ8_0` | **2.42** | 2.83 | 3.01 | 2.61 | **2.04** | **3.80** | 3.29 |
| Q4_0 float tier | 0.30 | 0.35 | 1.20 | 0.73 | 0.26 | 0.82 | 0.76 |
| Q4_0 int8 | **2.88** | 3.12 | 4.69 | 3.07 | **2.23** | **5.90** | **5.20** |
| Q4_K int8 `GemvQ4_K` | **4.14** | 4.04 | **7.13** | 4.12 | 2.57 (hot) | 6.41 (hot) | 6.47 (hot) |

Kernel tiers (Strix t8, COLD): Q8_0 × Q8_0 AVX2 3.02×, VNNI 3.01×, AVX-512BW **3.44×**; Q4_0 × Q8_1 VNNI prototype
bit-exact, no gain. Single-thread HOT on Zen 5: AVX2 1.10×, **VNNI 0.91×, AVX-512BW 0.82×**.

### E2 — CUDA prefill GEMM accumulation (Bonsai-2, RTX 3060)

Per projection (one 512-token tile, 496 GEMM calls; reference COMPUTE_32F; shared F16-output floor ≈ 3e-4):

| K | projection | F16-acc rel err | F16-acc row max | F16-acc + F32 every 256 | A8 (Q8_1 acts) | y absmax |
|---:|---|---:|---:|---:|---:|---:|
| 5,120 | attn q / k / v, GDN, ffn gate/up | 1.2–2.1e-3 | ≤ 5.5e-3 | 5–7e-4 | 2.3–4.4e-3 | 18–99 |
| 6,144 | ssm_out / attn_output | 2.72e-3 | 1.29e-2 | 8.0e-4 | 4.6e-3 | 156 |
| **17,408** | **ffn_down** | **7.58e-3** | **2.52e-2** | **5.8e-4** | 3.1e-3 | **1,036** |

End to end (1,136 scored rows: 3 chat prompts + 1,024 wikitext rows; full-vocab KL vs COMPUTE_32F; reference repeat ≤ 3e-7):

| variant | KL median | KL p99 | KL max | rows > 1e-3 | top-1 | PPL Δ (wikitext) | prefill × ref @512 / 2k / 8k |
|---|---:|---:|---:|---:|---:|---:|---|
| F16-acc (`COMPUTE_16F`) | **1.16e-4** | 1.04e-3 | 9.49e-3 | **1.1%** | **99.4%** | +0.012% | **1.20 / 1.11 / 1.14** |
| F16-acc, F32 every 1,024 | 2.41e-5 | 1.47e-4 | 4.03e-4 | 0% | 99.7% | −0.032% | 1.08 / 0.94 / 0.98 |
| **F16-acc, F32 every 256** | **6.30e-6** | 3.51e-5 | 2.45e-4 | 0% | **99.8%** | −0.016% | 0.82 / 0.74 / 0.85 |
| W2A8 dp4a MMQ | 5.12e-5 | 6.61e-4 | 1.26e-3 | 0.4% | 99.5% | −0.053% | 0.86 / 0.82 / 0.93 |

The promoted variants are slow only because cuBLAS cannot express promotion: the experiment writes `K/chunk` F16
partials and reduces them in a second pass. A fused kernel promotes in registers at F16-acc speed (#1132). Bonsai's
default prefill is COMPUTE_32F today: its host never calls `CudaGemm.ConfigureDefault`, so G1 (F16-acc) was validated on
Llama-3.2-1B (K ≤ 8,192) only.

### E3 — CPU prefill GEMM (n = 64, 8192×3072, GFLOP/s at min)

| kernel | 155H t6 (loaded) | Strix t8 | Xeon t6 |
|---|---:|---:|---:|
| F32 `GemmF32` | 54 | **504** | 45 |
| F16 `GemmF16` | **9.5** | **123** | 36 |
| Q8_0 float tier | 40 | 467 | 36 |
| Q8_0 int8 `GemmQ8_0` | 48 | 297 | 64 |
| Q8_0 int8 R4 tiled (production) | 49 | 313 | 70 |
| Q4_0 int8 | 47 | 411 | 35 |
| **Q4_K int8 `GemmQ4_K`** | **121** | **1006** | 52 |

Whole-model 3B prefill on the same loaded 155H: Q4_K_M **18.4 tok/s** vs Q8_0 5.3 vs Q4_0 5.0.

### E4 — CPU activation-format accuracy (same weights, F32-activation reference; 1,024 positions)

| weights | activation format | KL median | p99 | KL > 0.01 | top-1 | ΔNLL/token |
|---|---|---:|---:|---:|---:|---:|
| Q8_0 (155H) | Q8_0 (per 32) | 2.33e-4 | 3.80e-3 | 0.10% | 98.73% | −0.0004 |
| Q8_0 (Strix, AVX-512/VNNI) | Q8_0 | 2.38e-4 | 5.16e-3 | 0.10% | 98.73% | −0.0015 |
| Q4_0 | Q8_1 (per 32) | **1.13e-4** | 5.09e-4 | 0.00% | 99.32% | +0.0004 |
| Q4_K_M | **Q8_K (per 256)** | **1.07e-3** | 1.53e-2 | **2.25%** | 97.17% | −0.0004 |

### E5 — CPU KV formats (vs F32 KV; accuracy is ISA-independent, reproduced on 155H and Xeon)

| model / ctx | KV | bytes/token | KL median | p99 | KL > 0.01 | top-1 | ΔNLL |
|---|---|---:|---:|---:|---:|---:|---:|
| 3B / 4k | f16 (sim) | 114,688 | 2.42e-4 | 6.4e-4 | 0% | 97.9% | −0.002 |
| | bf16 (sim) | 114,688 | 2.50e-4 | 7.9e-4 | 0% | 97.9% | −0.001 |
| | **q8_0** | 60,928 | 3.41e-4 | 1.3e-3 | 0% | 97.9% | −0.005 |
| | q8_0 + int8 QKᵀ | 60,928 | 4.34e-4 | 1.8e-3 | 0% | 97.9% | −0.002 |
| | k q8_0 / v q4_0 | 46,592 | 2.11e-3 | 1.1e-2 | 2.1% | 97.9% | +0.003 |
| | **q4_0** | 32,256 | **2.42e-2** | 1.3e-1 | **72.9%** | 95.8% | **+0.036** |
| 1B / 4k | f16 / bf16 (sim) | 32,768 | 4.7e-4 / 4.6e-4 | 4.6e-3 / 1.8e-3 | 0% | 95.3% / 96.9% | −0.004 / −0.003 |
| | q8_0 | 17,408 | 7.54e-4 | 4.5e-3 | 0% | 95.3% | −0.003 |
| | k8 / v4 | 13,312 | 4.92e-3 | 2.8e-2 | 12.5% | 92.2% | −0.016 |
| | **q4_0** | 9,216 | **1.26e-1** | 4.8e-1 | **90.6%** | **71.9%** | **+0.145** |
| 1B / 16k | f16 / bf16 (sim) | 32,768 | 7.2e-4 / 6.6e-4 | 5.3e-3 / 4.1e-3 | 0% | 97.9% / 100% | −0.007 / +0.006 |
| | q8_0 | 17,408 | 1.01e-3 | 8.8e-3 | 0% | 100% | +0.002 |
| | k8 / v4 | 13,312 | 6.77e-3 | 9.2e-2 | 31.3% | 91.7% | +0.010 |
| | **q4_0** | 9,216 | **1.36e-1** | 9.1e-1 | **93.8%** | 83.3% | **+0.311** |

Whole-model decode tok/s: Strix 1B/16k F32 9.88 vs **q8_0 14.1**; Xeon t6 1B/2k F32 **6.68** vs q8_0 4.45 vs q8_0 + int8
QKᵀ 5.72. F16/BF16 KV were simulated by rounding on write (exact for accuracy; speed comes from E8 only).

### E6 — CUDA KV formats (Bonsai-2, vs F16 KV; 64 prefill-chunk + 48 decode rows per cell)

| ctx | KV | KiB/token (16 attn layers) | KL median (prefill / decode) | KL p99 (prefill / decode) | rows > 1e-2 | top-1 |
|---:|---|---:|---|---|---|---|
| 8k | **q8_0** | 34 | 6.6e-6 / 8.3e-5 | 1.9e-4 / 9.8e-4 | 0% / 0% | 100% / 100% |
| 8k | k8v4 | 26 | 5.7e-4 / 1.5e-3 | 4.9e-3 / 2.7e-2 | 0% / 2.1% | 95.3% / 93.8% |
| 8k | **q4_0** | 18 | 1.4e-3 / 2.9e-3 | **9.9e-2 / 1.3e-1** | **7.8% / 10.4%** | 95.3% / 95.8% |
| 32k | **q8_0** | 34 | 2.7e-5 / 9.1e-5 | 1.2e-4 / 4.8e-4 | 0% / 0% | 100% / 100% |
| 32k | k8v4 | 26 | 1.1e-3 / 9.6e-4 | 6.8e-3 / 5.0e-3 | 0% / 0% | 98.4% / 100% |
| 32k | **q4_0** | 18 | 3.1e-3 / 1.6e-3 | **1.2e-1 / 4.0e-2** | **4.7% / 10.4%** | 100% / 97.9% |

Prefill speed is format-independent (±1%); decode differences are within single-run noise. At 128k, K8V4 costs 3.25 GiB
vs 2.25 GiB for q4_0. Earlier repo PPL (`docs/KV_CACHE.md`): F16 10.2350, q8_0 −0.004%, K8V4 +0.18%, q4_0 +0.32%.

### E7 — CUDA flash prefill accumulators (Bonsai-2; shared prefix, variant only on the scored forwards)

| ctx (KV) | variant | KL median | KL p99 / max | rows > 1e-3 | top-1 | tile tok/s × F32 |
|---:|---|---:|---:|---:|---:|---:|
| 4k (F16) | qk16 / pv16 / pv16t | 6.9e-6 / 1.7e-5 / 4.7e-6 | ≤ 8.0e-5 | 0% | 100% | 1.004–1.016 |
| 32k (Q4_0) | qk16 | 1.2e-4 | 8.2e-4 | 0% | 100% | 1.018 |
| 32k | **pv16** (whole-range F16 O) | **4.4e-4** | 1.1e-2 | **15.6%** | **96.9%** | 1.006 |
| 32k | pv16t (F16 within a 16-key tile) | 1.7e-4 | 1.4e-3 | 3.1% | 100% | 1.003 |
| 100k (Q4_0) | qk16 | 1.2e-4 | 1.9e-3 | 1.6% | 98.4% | **1.047** |
| 100k | **pv16** | **8.8e-4** | 2.6e-2 | **46.9%** | 98.4% | 1.016 |
| 100k | pv16t | 1.5e-4 | 7.9e-4 | 0% | 98.4% | 1.002 |
| 100k | qk16pv16 | 9.5e-4 | 2.8e-2 | 50.0% | 98.4% | 1.073 |

Kernel level (synthetic 4,224 keys, F16 KV, relRms): qk16 1.04e-3, pv16 3.34e-3, **pv16t 2.5e-4**. The F32 repeat
gives KL ≤ 1e-7. 32k with F16 KV did not fit next to the speed tile, so 32k/100k use Q4_0 KV.

### E8 — CPU decode attention (1 layer, 24q/8kv heads, hd 128; speed × harness F32 tile, min)

| arm | 155H 4k | 155H 16k | Strix 4k | Strix 16k | Xeon 4k |
|---|---:|---:|---:|---:|---:|
| harness F16 KV (row convert) | 0.59 | 0.45 | 1.03 | 1.10 | 0.91 |
| harness q8_0 (dequant row) | 1.35 | 0.82 | 1.23 | 1.28 | 1.18 |
| harness **q8_0 int8 QKᵀ** | **1.62** | 0.92 | **1.35** | 1.28 | **1.95** |
| production q8_0 (dequant tile) | 1.51 | 0.77 | 0.77 | 1.10 | 1.10 |
| production q8_0 + int8 QKᵀ (prototype) | **1.65** | 0.88 | 1.22 | 1.22 | **1.89** |

### Vulkan arm (Strix 8060S, Arc) — E9 to E12

Strix: gfx1151, coopmat 16×16×16 f16→f32 and f16→f16, s8→s32. Arc: no coopmat, DP4a. Models: Bonsai-2 (F16 KV, the
#1102 default), Tev1-4B (Qwen3.5 hybrid, 8 attention layers, 16/4 × 256; IQ4_NL on Strix, Q4_K_M on the Arc),
Llama-3.2-1B Q8_0, Llama-3.2-3B Q4_0 (requantized). The reference is the shipped kernel in the same process; an F32
repeat gives KL ≤ 1e-7 everywhere. Depth runs grow one wikitext prefix 2k → 128k; each cell scores 512 rows through the
flash prefill kernel or 48 teacher-forced decode rows. Arc timings were taken on a loaded box: use only interleaved
kernel ratios.

#### E9 — Vulkan GQA flash prefill accumulators (#441 kernel)

Bonsai-2, Strix, shared prefix (variant only on the scored forwards):

| ctx | variant | KL median | KL max | rows > 1e-3 | rows > 1e-2 | top-1 | PPL Δ | 1k tile at depth × F32 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2k | **Q lo off** (no hi/lo split) | 1.3e-7 | 2.7e-6 | 0% | 0% | 100% | +0.003% | 1.022 |
| 2k | pv16 (whole-range F16 O) | 7.8e-6 | 1.5e-4 | 0% | 0% | 99.8% | −0.001% | 1.000 |
| 32k | **Q lo off** | 1.5e-7 | 1.2e-6 | 0% | 0% | 100% | +0.002% | **1.208** |
| 32k | qk16 (F16 S) | 7.1e-6 | 2.5e-4 | 0% | 0% | 99.8% | −0.031% | 1.231 |
| 32k | pv16t (F16 within a 32-key tile) | 1.5e-7 | 2.4e-6 | 0% | 0% | 100% | −0.001% | 0.971 |
| 32k | pv16 | 5.7e-4 | 9.9e-3 | 27.0% | 0% | 99.2% | −0.228% | 1.001 |
| 64k | **Q lo off** | 7.9e-8 | 4.7e-6 | 0% | 0% | 100% | −0.005% | **1.333** |
| 64k | qk16 | 6.6e-6 | **5.8e-2** | 1.6% | 0.2% | 100% | +0.042% | 1.371 |
| 64k | pv16 | 7.5e-4 | 5.1e-2 | 42.4% | 2.7% | 97.7% | +0.386% | 1.002 |
| 128k | **Q lo off** | 1.2e-7 | 3.0e-6 | 0% | 0% | 100% | +0.002% | **1.464** |
| 128k | qk16 | 4.7e-6 | 1.0e-4 | 0% | 0% | 99.8% | +0.012% | 1.593 |
| 128k | pv16t | 1.2e-7 | 3.2e-6 | 0% | 0% | 100% | −0.001% | 1.013 |
| 128k | **pv16** | **2.8e-3** | 8.0e-2 | **73.6%** | **10.0%** | **94.7%** | +0.679% | 1.001 |

Tev1-4B IQ4_NL (Strix): Q lo off median 3–7e-8, worst row 8.4e-4, none > 1e-3; qk16 one row at **KL 1.47** (8k);
pv16 at 128k median 1.0e-2, 51% of rows > 1e-2, **PPL +18.1%**.

Kernel level (synthetic 24/4/256, F16 KV, TFLOP/s and × default):

| depth | default (Q hi/lo split) | Q lo off | qk16 | pv16t | pv16 |
|---:|---:|---:|---:|---:|---:|
| 8k | 4.01 | 6.67 (1.67×) | 7.03 (1.76×) | 3.77 (0.94×) | 4.02 (1.00×) |
| 128k | 3.93 | 6.58 (1.67×) | 7.08 (1.80×) | 3.71 (0.94×) | 3.95 (1.01×) |

Score statistics over 50 M real Bonsai rows (2k–128k): max |s| 29.3–32.6, per-row p99.9 < 24, dropped Q_lo·K term ≤ 6.8e-3
(bulk 0.5–2e-3). The unit test that fails without the split has scores ~37–56 and a dropped term up to 1.3e-2.

Arc (scalar GQA kernel, Tev1-4B Q4_K_M at 2k): qk16 KL 1.6e-7, **0.66×**; pv16t 2.3e-8, **0.61×**; pv16 1.0e-4 with 4.3% of
rows > 1e-3, 0.60–0.68×.

#### E10 — Vulkan decode attention (#1102 grouped split-KV pass, F16 KV), Bonsai-2, Strix

| ctx | variant | KL median | KL max | top-1 | PPL Δ | Δ ms per attention layer |
|---:|---|---:|---:|---:|---:|---:|
| 2k | st16 (F16 max/sum) | 6.7e-11 | 6.7e-8 | 100% | +0.001% | +0.004 |
| 2k | pv16 (F16 P·V acc) | 7.4e-9 | 1.6e-7 | 100% | +0.003% | +0.004 |
| 32k | st16 | 6.4e-9 | 9.3e-8 | 100% | +0.003% | −0.001 |
| 32k | pv16 | 3.9e-6 | 2.7e-5 | 100% | −0.008% | +0.020 |
| 128k | st16 | 1.2e-8 | 1.0e-7 | 100% | −0.003% | +0.013 |
| 128k | **pv16** | **7.5e-5** | 4.3e-4 | 100% | +0.192% | +0.037 |

Baseline decode 43.5 / 67.7 / 140.1 ms/token at 2k / 32k / 128k. Tev1-4B: pv16 median 1.75e-4, 2.1% of rows > 1e-2, PPL
+1.0% at 128k. Kernel level (ms per layer, Strix / Arc) at 32k: default 1.494 / 12.09, st16 1.497 / 12.17, pv16 1.503 /
12.48. No variant is faster on either device.

#### E10b — Vulkan F32 KV stores narrowed to F16 (stored rows rounded to F16 values; reference = same host, F32 rows)

| store | model / device | rows | KL median | KL p99 / max | rows > 1e-3 | top-1 | PPL Δ | bytes/token F32 → F16 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Bonsai-2 MTP head KV (`VulkanMtpState`) | Bonsai-2, Strix | 128 drafts | **3.4e-8** | 4.0e-7 / 5.2e-7 | 0% | 100% (54/128 draft hits both arms) | +0.005% | 8 → 4 KiB |
| dense `VulkanKvCache` | Llama-3.2-1B Q8_0, Strix, prefill / decode | 1,024 / 64 | 4.7e-4 / 5.4e-4 | 3.3e-3 / 3.0e-3 | 15.1% / 21.9% | 98.6% / 98.4% | −0.16% / +0.82% | 64 → 32 KiB (K+V) |
| same | Llama-3.2-1B Q8_0, Arc, prefill / decode | 1,024 / 64 | 4.7e-4 / 4.2e-4 | 3.3e-3 / 3.3e-3 | 16.3% / 10.9% | 99.0% / 100% | −0.08% / −0.36% | |
| same | Llama-3.2-3B Q4_0, Strix, prefill / decode | 1,024 / 64 | 7.6e-7 / 1.7e-4 | 6.1e-6 / 2.0e-3 | 0% / 3.1% | 100% / 100% | −0.006% / +0.24% | 224 → 112 KiB (K+V) |
| same | Llama-3.2-3B Q4_0, Arc, prefill / decode | 512 / 48 | 3.7e-6 / 1.8e-4 | 1.7e-5 / 1.2e-3 | 0% / 4.2% | 99.8% / 97.9% | 0.00% / −0.10% | |

The Llama-1B dense-KV cost (~5e-4) matches the CPU arm's F16 KV result on the same model (E5), so it is the format on a
small GQA-8 model, not a kernel defect. (`.docs/precision/vulkan/RESULTS.md` §3 quotes the dense bytes per K or V side;
the figures here are K+V.)

#### E11 — Vulkan coopmat GEMM accumulation, Bonsai-2 PQ2_0 prefill (Strix, 128×128 ladder)

| variant | rows | KL median | KL p99 | KL max | rows > 1e-3 | rows > 1e-2 | top-1 | PPL Δ (all / wikitext) | prefill × F32 @512 / 2k / 8k |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **F16-acc** | 1,136 | **1.6e-3** | 1.4e-2 | 2.6e-2 | **65.8%** | 2.2% | **96.7%** | +0.54% / +0.27% | **1.00 / 1.01 / 1.01** |
| F16-acc, F32 every 256 | not measured: the AMD Windows driver crashes in `vkCreateComputePipelines` for every format | | | | | | | | |

F32-acc reference: 230.3 / 222.4 / 207.4 tok/s. Same 1,136-row protocol as E2: Strix F16-acc error is 13× the 3060's.

#### E12 — Vulkan dense Q8_0 / Q4_0 paths (reference = shipped path: Strix Q8_0 prefill dp4a MMQ, Q4_0 prefill F16 coopmat F32-acc, decode dp4a MMVQ)

| model / device | arm | prefill KL median / max | decode KL median / max | prefill × default (512 / 2k / 8k) | decode × default |
|---|---|---|---|---|---|
| 1B Q8_0, Strix | coopmat F32-acc (no MMQ) | 3.2e-4 / 4.0e-2 | 5.6e-4 / 6.2e-3 | **1.25 / 1.20 / 1.10** | 1.00 |
| 1B Q8_0, Strix | coopmat F16-acc | 1.8e-3 / 1.9e-2 | 6.2e-4 / 1.9e-2 | 1.21 / 1.20 / 1.11 | 1.00 |
| 1B Q8_0, Strix | F32-in GEMV decode (no MMVQ) | 0 | 3.0e-4 / 2.8e-3 | 1.00 | 1.01 |
| 3B Q4_0, Strix | coopmat F16-acc | 3.6e-4 / **0.106** | 2.9e-4 / 2.3e-3 | 1.01 / 0.98 / — | 1.00 |
| 3B Q4_0, Strix | F32-in GEMV decode | 0 | 1.1e-4 / 1.4e-3 | 1.00 / 0.98 / — | **0.62** |
| 1B Q8_0, Arc | scalar F32 GEMM (no MMQ) | 3.2e-4 / 5.3e-3 | 5.4e-4 / 1.3e-2 | **0.029** (10.9 vs 370 tok/s) | 0.92 |
| 1B Q8_0, Arc | F32-in GEMV decode | 0 | 2.6e-4 / 1.8e-3 | 1.01 | **0.76** |
| 3B Q4_0, Arc | F32-in GEMV decode | 0 | 1.5e-4 / 1.3e-3 | 1.01 | 0.60 (1 rep) |

E12 had no F32-weight reference, so the MMQ vs coopmat comparison was path against path (KL 3.2e-4 apart). E12b resolves it.

#### E12b — Vulkan dense Q8_0 prefill against an F32 reference (#1150, Strix)

Kernel level (`VulkanQ8_0PrefillF32ReferenceTests`): the real layer-0 Q8_0 tensors of Llama-3.2-1B and LFM3-1.7B, 100 rows of
real activations (token embeddings of natural text through the layer-0 RMSNorm; the SwiGLU product for `ffn_down`), reference =
exact `d*q` × F32 activation accumulated in F64. Relative RMS error: dp4a MMQ 1.7e-3–9.7e-3, **F32-acc coopmat 7.8e-5–2.9e-4**
(15–36× closer on every tensor), the CPU W8A8 oracle identical to the MMQ, and a `float16_t`-accumulator control
(`matmul_q8_0_gemm_coopmat_128x128x4_f16acc_control`) at 3.9e-3–8.4e-3, i.e. rejected. Full table in
[GPU.md](GPU.md#vulkan-dense-q8_0-prefill-gemm-selection-1150).

Model level (`VulkanQ8_0PrefillDefaultTests`, Llama-3.2-1B Q8_0, 512 wikitext rows, F32 arm = `make_f32_decoded_gguf.py` copy on
the CPU F32 forward):

| arm vs F32 reference | median KL | p99 | max | top-1 |
|---|---:|---:|---:|---:|
| coopmat F32-acc (new default) | **9.2e-7** | 7.6e-6 | 1.7e-5 | **99.61 %** |
| dp4a MMQ (old default) | 3.85e-4 | 2.6e-3 | 5.1e-3 | 98.63 % |
| CPU oracle (W8A8) | 3.74e-4 | 4.2e-3 | 1.05e-2 | 99.41 % |

Greedy text identical on all arms for 32/32 steps. Speed (indicative, contended): 1.22–1.30× at pp512, 1.08× at pp2048, decode
unchanged. Decision: the dense host's Q8_0 prefill GEMM is the F32-acc coopmat on AMD wave64 devices from 128 rows
(`DOTLLM_VULKAN_Q8_0_PREFILL=mmq` reverts); every other device keeps MMQ. The mutants that validated the gate: a `float16_t`
accumulator (rejected on every tensor), a ragged-tile scatter that drops `warp_c` (relRMS 1.0–1.1), and the device gate hard-wired
to MMQ (caught by the dispatch counters once the test derived its expectation from the device rather than from the gate).

### E13 — Activation range at GPU F16 / Q8_1 storage sites (#1191)

Measured on the CPU forward with `DOTLLM_AMAX_PROBE=<tsv>` (`ActivationRangeProbe`: per layer and site, max |x| and the
largest 32-element block sum, which is what a Q8_1 block's F16 `s` holds). Prefill in 512-token chunks through the KV
cache. Corpora: an 8K-token Flint-format coding-agent trace (system + tools + tool calls over repo sources and git logs)
and 8K tokens of wikitext-2 test.

**Recursive Flint Q4_1** (16,512 tokens). Max over all layers; the large values all sit in layers 46-48.

| site | max \|x\| | max \|block sum\| | layer | GPU storage | headroom vs 65504 |
|---|---|---|---|---|---|
| routed down input (SwiGLU out) | **239,269** | 245,325 | 48 | Vulkan grouped coopmat F16, CPU Q8_1 `s` | **overflows**: guarded (#1158 CPU, #1171 Vulkan) |
| residual stream | **34,605** | 39,922 | 48 | CUDA F16 (`Residual`) | **1.9x**: scaled by 1/8 on CUDA (#1191) |
| MoE output | 32,610 | 34,953 | 46 | CUDA F16 (MoE staging out) | 2.0x: scaled in F32 before the store (#1191) |
| shared-expert down input | 6,308 | 8,561 | 48 | Vulkan coopmat F16 (prefill), CPU Q8_1 `s` | 10x / 7.7x: unguarded |
| FFN input (RMSNorm out) | 3,359 | 3,296 | 46 | coopmat F16 gate/up | 20x |
| attention in | 218 | 204 | 48 | | 300x |
| o_proj input | 126 | 226 | 48 | coopmat F16, CUDA F16 | 290x |
| q / k / v | 38 / 45 / 127 | 65 / 68 / 226 | | F16 KV | > 500x |
| dense down input (layers 0-1) | 9.3 | 9.0 | 0 | coopmat F16, CUDA `swiglu_f16` | 7000x |

The residual grew with the corpus (17.4K after 3K agent tokens, 24.2K after 6.6K, 34.6K once wikitext followed), so it
is the site to watch at longer contexts.

On Strix Vulkan (8K agent trace and 8K wikitext, 512-token chunks through the F16 KV cache, 64 teacher-forced decode steps
each) every logit row is finite. With the grouped-down guard off (`DOTLLM_VK_MOE_DOWN_RESCALE=0`) the rows also stay finite,
because the F16 KV write clamps to ±65504, but they are wrong: KL(guard on ‖ off) 52-54 nats, top-1 agreement 0%. A
finiteness check alone cannot see this overflow. Short prompts vs the CPU are unchanged (KL mean 1.44e-3, top-1 99.0%, the
same as #1171). 16K / 32K prefill loses the device on Strix before reaching the end (#1200), so those lengths were not
checked on Vulkan.

**Qwen3.6-35B-A3B Q8_0** (5.6K tokens, same corpora): every site below 200 (routed down input 98, shared down input
164, residual 39), so its unguarded Vulkan grouped down (`VulkanQwen3MoeHybridTransformerModel`) has > 300x headroom.

Storage map (where an activation becomes F16, or Q8_1 with F16 `d`/`s`):
- **Vulkan**: every Q8_1 producer writes `d` and `s` as F32, so the only F16 activation stores are the coopmat
  `float16_t` operand casts (dense GEMM, grouped MoE B operand) and F16 KV (clamped to ±65504). Residual and MoE
  outputs are F32.
  The Intel Q4_K prefill GEMM `matmul_q4_k_mmq_l128` (#2480) keeps `(d, s)` F32 in shared memory too. Only the weight pair
  `(d·sc, dmin·mn)` is staged as fp16x2; it is bounded by its own fp16 source. Its fp16-activation probe arm
  `matmul_q4_k_mmq_l128_f16b` (llama.cpp's `block_q8_1` form) is not shipped. It overflows when a block sum exceeds 65504,
  and `d = amax/127` is subnormal below amax ≈ 7.8e-3 and flushes below ≈ 3.8e-6. On the Arc, amax 1e-3 stays within
  the parity tolerance, but amax 1e-5 gives rel RMS error 0.31. The F32 pair cost nothing measurable on the Arc: 2.1-2.3x vs
  2.2-2.5x over the old kernel, 480 vs 544 B scratch, and max|d| vs the F32-scale kernel of 1.2-1.4e-3 vs 1.7-1.8e-3.
  The grouped MoE ports `moe_grouped_matmul_{q4_k,q5_k,q6_k}_mmq_l128_n{16,32}` (#2486, Intel default) use the same split:
  `(d, s)` F32, the weight pair `(d·sc, dmin·mn)` (Q6_K: the two `d·sc` 16-element sub-scales) staged as fp16x2. Measured
  max|d| vs the shipped F32-scale grouped kernels on Qwen4-35B-A3B expert shapes: ~1.5e-3 of the output RMS; Qwen4 KL vs the
  llama.cpp CPU oracle 1.08e-2 -> 1.11e-2.
- **CUDA**: `quantize_x_to_q8_1` stores `d` as half and `s` as an integer sum (exact). The generic FP16 loop holds the
  residual, norm outputs, SwiGLU output and MoE staging in half; Flint's Q4_1 experts take F32 input. LFM2's
  `lfm2_quant_q8_1_f32` stores `s = d·Σq` as half (routed down guarded; shared / dense down not, LFM2 values small).
- **CPU**: Q8_1 `s` is F16 (routed down guarded; shared down at 7.7x).

### E14 — Flint per-row KL at depth: Q8_1 activation rounding, not a backend defect (#1218)

Real Flint Q4_1. Corpus: the first 8,192 tokens of the wikitext-2 test text E13 used, tokenised by llama.cpp (ids taken
from its `--kl-divergence-base` file, so every engine sees the same stream). dotLLM rows come from `NemotronProbe steps`
with `STEPS_ALLROWS=1` (512-token prefill chunks through the KV cache). llama.cpp rows come from `llama-perplexity`, which
scores the second half of each window, so its shallow bins are separate runs at `-c 64 … 8192` over the same prefix.

**Per-row KL by depth (mean / median, top-1 %).** NLL of the true next token per bin is within 0.03 for every dotLLM pair.

| positions | dotLLM CPU vs Strix VK | dotLLM CPU vs Arc VK | dotLLM CPU vs CPU + 1e-6 noise | llama CPU vs llama Strix VK | llama CPU vs dotLLM CPU |
|---|---|---|---|---|---|
| 0-256 | 0.030 / 0.005, 96.1 | 0.031 / 0.005, 95.7 | 0.026 / 0.005, 93.0 | | 0.11-0.15 / 0.09-0.14 (32-255) |
| 256-512 | 0.024 / 0.003, 94.9 | 0.041 / 0.003, 93.8 | 0.028 / 0.003, 93.4 | | 0.15-0.18 / 0.14, 93 |
| 512-1024 | 0.108 / 0.003, 94.1 | 0.11-0.14 / 0.003-0.004 | 0.07-0.14 / 0.003-0.004 | | 0.18-0.21 / 0.12-0.13 |
| 1K-2K | 0.078 / 0.003, 92.7 | 0.060 / 0.004, 92.8 | | | 0.23-0.26 / 0.15 |
| 2K-4K | 0.077 / 0.004, 93.1 | 0.089 / 0.005, 92.4 | | | 0.20-0.25 / 0.15-0.17 |
| 4K-6K | 0.084 / 0.003, 93.4 | 0.076 / 0.004, 93.0 | | 0.05-0.11 / 0.005, 92-95 | 0.19-0.29 / 0.14-0.17 |
| 6K-8K | 0.072 / 0.004, 93.1 | 0.080 / 0.004, 93.5 | | 0.07-0.10 / 0.004-0.007, 91-94 | 0.23-0.27 / 0.16-0.19 |

- Nothing blows up with depth: not at the 513 window, not at 1K, 2K or 8K. Every pair has a small median and a heavy tail
  (isolated rows at KL 10-20 nats where one engine is confident and the other is not).
- **The tail is the same between two runs of one engine that differ by a 1e-6 relative embedding perturbation**, and the same
  between llama.cpp CPU and llama.cpp Vulkan. Strix Vulkan F16 vs F32 KV: KL 0.008 / 0.0006 at 0-511 and 0.059 / 0.0015 at
  2048-2515, i.e. the same kind of disagreement.
- llama.cpp vs dotLLM has a larger median (~0.15) at every depth from 32 tokens on: llama.cpp quantises the activations of
  every Q4_1 matmul to Q8_1, dotLLM's dense prefill does not (see the Flint section of `docs/MODEL_CONFIG.md`).
- llama.cpp CPU `-ctk f32 -ctv f32` is bit-identical to its F16 KV (same PPL 24.4359, KL 0 at 512 and 8K).

**Mechanism** (dotLLM CPU, diagnostic patch not committed: embedding noise, per-layer residual dump, router top-8 log).
With the default packed Q4_1 × Q8_1 expert path, a 1e-6 relative embedding perturbation stays at 1-2e-6 through layers 0-1
(dense), then jumps to >1e-4 at 156 of 512 positions in layer 2 (the first MoE layer) and to 2-3e-3 at every position after
layer 3 (attention spreads it). Q8_1 rounding is discontinuous: a 1e-6 change flips the rounding of some elements by a full
quantum, and Flint's per-block outliers make the quantum large. From there router top-6 near-ties flip (16.8 % of
(layer, token) decisions differ by the end, 6th-7th logit gap median 0.09) and the residual difference reaches O(1) at the
rows that blow up. With exact F32 expert activations (`packedLegacyExperts` off) the same perturbation stays at 1e-6 through
layer 20 and gives KL 1e-4 (512 wiki rows) / 0.02 (last 128 rows of the 8K agent trace), top-1 97-100 %.

| 8K agent trace, last 128 prefill rows | KL mean / median | top-1 | NLL |
|---|---|---|---|
| dotLLM CPU vs CPU + 1e-6 noise (Q8_1 experts) | 1.03 / 0.26 | 64.8 % | 5.27 |
| dotLLM CPU (local) vs dotLLM CPU (Strix, #1161) | 1.18 / 0.24 | 64.1 % | |
| same perturbation, exact F32 experts | 0.020 / 0.0001 | 96.9 % | 5.17 / 5.21 |
| Q8_1 experts vs exact F32 experts | 0.89 / 0.22 | 68.8 % | 5.27 vs 5.17 |

**Consequence:** per-row KL between any two Flint implementations that both quantise expert activations measures the
spread of their rounding, not correctness. Gate long context on NLL / perplexity over ≥ 4K scored tokens (here every dotLLM
pair agrees within 0.03 nats per bin) plus median KL; keep the mean-KL gate for short prompts. Whether Q8_1 expert
activations cost Flint quality (exact was 0.1 nats better over 128 agent rows, level on wikitext) is open.

---

### E15 - ternary adapter per-row scales, F32 vs F16 vs bf16 (#1620; user sign-off on F32 scale storage)

Adapter delta with scales rounded RNE, weights exact, accumulation F32; D = 4096, 30 outlier-heavy residual rows per case; floor = the adapter's own int8 requantisation (relL2 vs an unquantised bottleneck, 3.1e-3..8.4e-3).
F16 relL2 0.5e-3..2.3e-3 (0.1-0.7x the floor), 0.3-0.8 % of requantised bottleneck values flip by one level; bf16 relL2 2.4e-3..6.2e-3 (about 1x the floor), 2.5-6 % flip. Tiny llama end to end: F32 -> F16 scales KL 6e-8..4.7e-6, bf16 1.7e-5..2.4e-5, against an adapter effect of 2.6-3.5 nats (top-1 24/24).
F16 range hazard: scales near 1e-6 are subnormal (relL2 2.2e-2) and above 65504 overflow, hence the automatic per-circuit F32 fallback. Reference sample adapters have unit scales (exact in every format). Tests: `TernaryScalePrecisionTests`; details and tables in `docs/TERNARY_ADAPTER.md`.

### E16 - one block-quantizer rounding contract on every backend (#1340, #1499, #1500)

Contract for every Q8_0 / Q8_1 / Q4_0 block quantizer (activations and KV): `d = amax / qmax` (IEEE), `id = 1 / d` (IEEE),
`q = roundHalfToEven(x * id)`, clamp to `[-qmax, qmax]`; stored scale `half(d)` (GGUF layouts) or `d` (Vulkan split KV layout).
CPU scalar/AVX2/AVX-512 are the reference; Vulkan uses `q8_1_exact_div.glsl` / `q4_0_exact_div.glsl` + `roundEven` (a GLSL
`a / 127.0` is lowered to `a * rcp(127)` on RDNA, `round()` ties are implementation-defined); CUDA uses `__fdiv_rn` / `__frcp_rn`
/ `__fmul_rn` / `__float2int_rn` (the pre-#1499 kernels multiplied by `127 / amax` while storing `amax / 127`, two independently
rounded values; `quant_kv.cu` is built with `--use_fast_math`, under which a plain `/` is `div.approx`). A one-ULP difference in
`d` or `id` is digitised into a whole-integer lane flip, which moves every output row of the next projection and, for KV, every later
token. Corpus (`ActivationQuantizerCorpus`): exact ties (power-of-two `d`), degenerate blocks, 6000 generic blocks on and +-1 ULP
around every `k + 0.5` boundary. gfx1151, old `kv_quantize_q8_0_f32` / `convert_f32_to_q8_0_kv_range`: 15684 lanes + 275 scales
differ from the CPU over 6070 blocks; old `kv_quantize_q4_0_f32`: 35716 lanes + 3251 scales over 6082; after the fix 0 / 0.
Guards: `QuantizerConventionSensitivityTests` (CPU, corpus sensitivity to each wrong convention), `KvQuantizerTieTests` (Vulkan),
`CudaQuantizerTieTests` (CUDA, Half corpus), `ActivationQuantizerTieTests` (Vulkan Q8_1, #1340). `i2_s_gemv.cu`'s per-tensor
`quantize_f16_to_i8_absmax` is a different (per-token, W2A8) contract with its own oracle and is deliberately unchanged.

### E17 - TurboQuant norms: per-head-vector norm storage format (#1892 task 1)

Question: the in-place TurboQuant kernels read codes in place (rule 2), so the per-head-vector L2 norm is stored too. Which format below FP32 (rule 1)?
Candidates: F16, BF16 (2 bytes), OCP FP8 E4M3 / E5M2, Log8 (1 byte; `TurboQuantNormCodec`, round-to-nearest-even, saturating, counted).
Per-vector cost at hd 128: 16 code words x 4 B (4-bit) + norm; F32 norm = +4 B, 2-byte = +2 B, 1-byte = +1 B.

Method (`tools/tq-norm-eval`, CPU, scratch-path `TurboQuantKvCache` with the norm round-tripped through the codec, n independent real wikitext-2 LF windows per
cell (n is printed in each cell: 1 to 31, fewer where a 4B or 8K run was costly), KL on the last 128 positions, whose attention reads the whole ctx-long quantised history). The reference is the fp32 `SimpleKvCache`
(there is no F16 `SimpleKvCache`; reference arms are the standing exception). **Cost = (KL(ref || tq, format norms) - KL(ref || tq, F32 norms)) / KL(ref || tq, F32 norms)**,
paired per row; table cells are the mean over n independent windows and its standard error. Decision rule (set in the #1892 task plan, before the data; see Decision below for how it was applied): smallest format whose cost is < 10 % at every bit width on both models. Read cells with n=1 with care: their s.e. is about 10 % on the 4B model (and 2-4 % on the 0.5B), which is the size of the line being tested, so a single window cannot place a format on either side of it.

**Noise floor.** Both models quantise activations to int8 (q8_0 / Q4_K weights), which digitises any tiny perturbation (see E16). Direct KL between two
runs that differ only by a ~2^-12 relative norm jitter is 12-130 % of the tq-vs-ref KL, and the arm is deterministic (re-running the F32 arm gives 0.0). A
harness-only **Null control** (F32 norms times 1 + u * 2^-12, u in [-1,1): never larger than F16's worst error 2^-11) measures that floor. A format whose
cost is not separable from Null is at the instrument floor.


Qwen2.5-0.5B-Instruct q8_0, ctx 2048: extra KL vs unquantised KV from the norm format, as % of the tq-vs-reference KL (mean +- s.e. over n windows)

| bits | tq-vs-ref KL | F16 | Bf16 | Fp8E4M3 | Fp8E5M2 | Log8 | Null |
|---|---|---|---|---|---|---|---|
| 2 | 5.46 | -1% +-1 (n=8) | -1% +-3 (n=8) | +0% +-2 (n=1) | +1% +-2 (n=1) | +0% +-2 (n=1) | +1% +-2 (n=8) |
| 3 | 3.19 | +1% +-2 (n=8) | +1% +-3 (n=8) | -0% +-3 (n=1) | -0% +-4 (n=1) | +10% +-3 (n=1) | -1% +-2 (n=8) |
| 4 | 2.76 | +0% +-1 (n=8) | +5% +-3 (n=8) | +13% +-2 (n=1) | -6% +-4 (n=1) | +15% +-3 (n=1) | +1% +-1 (n=8) |
| 8 | 0.0278 | +1% +-1 (n=31) | +15% +-13 (n=31) | +100% +-14 (n=1) | +943% +-116 (n=1) | +536% +-69 (n=1) | +3% +-2 (n=31) |

Qwen2.5-0.5B-Instruct q8_0, ctx 8192: extra KL vs unquantised KV from the norm format, as % of the tq-vs-reference KL (mean +- s.e. over n windows)

| bits | tq-vs-ref KL | F16 | Bf16 | Fp8E4M3 | Fp8E5M2 | Log8 | Null |
|---|---|---|---|---|---|---|---|
| 2 | 6.13 | -1% +-2 (n=1) | +4% +-2 (n=1) | +4% +-3 (n=1) | -1% +-2 (n=1) | +8% +-2 (n=1) | +5% +-2 (n=1) |
| 3 | 4.92 | -3% +-3 (n=1) | -6% +-3 (n=1) | -2% +-3 (n=1) | -13% +-3 (n=1) | -2% +-3 (n=1) | +2% +-2 (n=1) |
| 4 | 4.88 | -1% +-2 (n=1) | +2% +-2 (n=1) | -2% +-2 (n=1) | -5% +-2 (n=1) | -4% +-2 (n=1) | +1% +-1 (n=1) |
| 8 | 0.0147 | +16% +-8 (n=1) | +14% +-15 (n=1) | +202% +-53 (n=1) | +1784% +-369 (n=1) | +633% +-111 (n=1) | +12% +-9 (n=1) |

Qwen3-4B-Instruct-2507 Q4_K_M, ctx 2048: extra KL vs unquantised KV from the norm format, as % of the tq-vs-reference KL (mean +- s.e. over n windows)

| bits | tq-vs-ref KL | F16 | Bf16 | Fp8E4M3 | Fp8E5M2 | Log8 | Null |
|---|---|---|---|---|---|---|---|
| 2 | 2 | -0% +-4 (n=1) | -6% +-3 (n=1) | -14% +-4 (n=1) | +3% +-4 (n=1) | -1% +-3 (n=1) | - |
| 3 | 0.257 | +2% +-9 (n=1) | +8% +-9 (n=1) | +48% +-14 (n=1) | +78% +-18 (n=1) | +25% +-11 (n=1) | - |
| 4 | 0.0837 | +4% +-10 (n=4) | +1% +-7 (n=4) | +5% +-15 (n=1) | +47% +-13 (n=1) | -2% +-9 (n=1) | -15% +-8 (n=4) |
| 8 | 0.00356 | +9% +-9 (n=8) | +2% +-5 (n=8) | +627% +-104 (n=1) | +2042% +-216 (n=1) | +334% +-39 (n=1) | +11% +-4 (n=8) |

Qwen3-4B-Instruct-2507 Q4_K_M, ctx 8192: extra KL vs unquantised KV from the norm format, as % of the tq-vs-reference KL (mean +- s.e. over n windows)

| bits | tq-vs-ref KL | F16 | Bf16 | Fp8E4M3 | Fp8E5M2 | Log8 | Null |
|---|---|---|---|---|---|---|---|
| 4 | 0.077 | -1% +-10 (n=1) | - | - | - | - | -7% +-10 (n=1) |
| 8 | 0.00382 | +15% +-10 (n=1) | - | - | - | - | +20% +-24 (n=1) |

Greedy identity (256 tokens, 256-token prompt, vs the F32-norm arm, first divergence index): Qwen2.5-0.5B bits 8: F16 13, BF16 55, E4M3 55, E5M2 7, Log8 2, **Null 55**;
Qwen3-4B bits 8: F16 37, BF16 11, **Null 15**; bits 4: F16 11, BF16 7. Every arm diverges early, the Null control included, so greedy identity cannot rank norm formats here.

Findings.
- **1-byte formats fail unambiguously.** At 8 bits the cost is E4M3 100-630 %, E5M2 940-2040 %, Log8 330-630 % on both models and both contexts, far above the floor;
  they also fail at 3-4 bits on one model or the other (0.5B 4-bit: E4M3 +13 %, Log8 +15 %; 4B 3-bit: E4M3 +48 %, Log8 +25 %). The failing term is mantissa precision (E4M3 2^-4, E5M2 2^-3, Log8 a 3.7 % step), so a per-head scale or learned range would not fix it.
- **F16 and BF16** both pass (< 10 %) at 2, 3 and 4 bits on both models. At 8 bits the cost reads 1 % +-1 (0.5B, 31 windows) and +9 % +-9 (4B, 8 windows) for F16, but the Null control
  itself reads +3 % +-2 and +11 % +-4, and at 8K it reads +12 % / +20 %: **the 10 % line is below the instrument floor at 8 bits**, so neither can be certified by this KL, and F16 is not separable from Null.
  BF16 reads +15 % +-13 (0.5B) / +2 % +-5 (4B); its 8x larger error (2^-8 vs 2^-11) is the reason to prefer F16 on first principles.
- Saturation/underflow counters were 0 in every arm (norms sit well inside F16's [6.1e-5, 65504]).
- Hazards: F16 saturates above 65504 and loses precision below 6.1e-5 (BF16 has neither); the codec clamps and counts, never emits Inf/NaN.

Decision: **F16, chosen by controller ruling** (`TurboQuantLayout.DefaultNorm`). The rule gates only a fall back to FP32. The 1-byte formats are rejected on data.
The 10% line at 8 bits cannot be resolved with this instrument (null control +3% to +20%), and F16 is not separable from that control; it has 8x less error than BF16.
Follow-up: re-check F16 vs BF16 with a deterministic attention-output metric (per-layer relative error on captured K/V) instead of chaotic KL.

### E18 - CPU split-KV decode partials, F16 vs F32 (#1927 E2c; James 2026-11-21: F16 partials, F32 max/sum, F32 control)

Qwen3-4B Q4_K_M (32/8 heads, hd128), F32 `SimpleKvCache`, prefill 7,600 tokens once, then 768 teacher-forced decode steps per
arm on the same cache (rolled back between arms), wikitext-2 LF corpus. Reference = the per-head tiled online-softmax decode
(`DOTLLM_CPU_ATTN_SPLITKV=0`). Partials: 256-key ranges; per (range, head) the normalised output (F16 or F32) plus max and sum
(F32 scalars, 8 B). `tools/tq-gate --mode splitkv`.

| arm | KL mean | KL p99 | KL max | PPL (ref 9.4136) | top-1 | decode tok/s, 3 interleaved rounds |
|---|---|---|---|---|---|---|
| ref (tiled) | - | - | - | 9.4136 | - | 8.48 [8.48-8.49] |
| split-KV, F16 partials | 2.58e-3 | 1.60e-2 | 4.75e-2 | 9.3614 (-0.55%) | 97.0% | 16.89 [16.72-17.09] |
| split-KV, F32 partials | 2.58e-3 | 1.55e-2 | 7.98e-2 | 9.4442 (+0.33%) | 96.9% | 17.05 [16.84-17.10] |

Kernel level (unit test, same shapes): |d| vs the tiled reference 1.6-2.2e-7 (F32 partials) and 2.7-8.0e-5 (F16 partials).

The table above is **free-running teacher-forced**: each arm decodes on its own history, so the KL compounds and the two PPL
deltas (opposite signs) only show that 768 steps cannot resolve +-0.5%. The **paired per-step** form (`--mode splitkv-paired`)
runs every arm for step i on the reference history (rollback, reference last), and adds a **negative control**: a temporary,
uncommitted build that rounds the partials to BF16 (7-bit mantissa, 16x the F16 rounding) before the F16 store.

| arm (paired, 768 steps) | per-step KL mean | median | p99 | max | paired dNLL +- SE | PPL delta | top-1 |
|---|---|---|---|---|---|---|---|
| F32 partials (control) | 2.003e-3 | 1.046e-3 | 1.293e-2 | 2.53e-2 | -0.00109 +- 0.00304 | -0.11% | 97.9% |
| F16 partials (shipped) | 2.036e-3 | 1.070e-3 | 1.299e-2 | 3.03e-2 | -0.00007 +- 0.00298 | -0.01% | 98.1% |
| BF16 partials (negative control) | 2.135e-3 | 1.068e-3 | 1.426e-2 | 6.69e-2 | +0.00003 +- 0.00282 | +0.00% | 96.9% |

Reading: the per-step KL orders BF16 > F16 > F32 as it must, but the instrument is **nearly saturated**: a 2e-7 change of
reduction order (F32 arm) already costs 2.0e-3 per step (Q8_K activation rounding digitises it, see the "quantization digitises
ULP drift" note), so the F16 rounding adds +1.6% to the mean KL and BF16 +6.6% (max 2.6x, top-1 -1.2 points). dNLL resolves
+-0.3% (1 SE) and sees none of them. Decision: **F16 partials, default on** (no measurable cost above the reorder floor; the
kernel-level error is the sensitive instrument: 8e-5 absolute). The reorder floor itself (decode rows no longer equal prefill or
verify rows past 2,048 keys, #530) is the accepted consequence of E2c: **James 2026-11-22**: past 2,048 keys CPU decode rows
are not bit-identical to prefill / verify rows, so speculative / MTP greedy output can differ from plain greedy on CPU
(`docs/SPECULATIVE.md`; `DOTLLM_CPU_ATTN_SPLITKV=0` restores exact identity).

### E19 - CPU Q4_K row-lane GEMM accumulation order (#1927 E3d, default on, `DOTLLM_CPU_Q4K_ROWLANE=0` off)

The row-lane kernel forms each (row, super-block) integer sum exactly and converts it to float once; the R4 kernel converts eight
K-direction int32 lanes and sums them in float at the end. Same F32 accumulation across super-blocks, int32 integer stage.

| measure | R4 (reference) | row-lane |
|---|---|---|
| max rel err vs float64, m 64 k 512 / m 40 k 2560 (unit test) | 2.0e-5 / 2.8e-5 | 1.5e-6 / 2.3e-5 |
| Qwen3-4B Q4_K_M, 7,600-token chunk-512 prefill, last 768 rows: PPL | 7.4926 | 7.4971 (+0.06%) |
| KL mean / median / p99 vs R4 | - | 3.11e-3 / 1.47e-3 / 2.08e-2 |
| top-1 agreement | - | 99.1% |
| 7,600-token whole-prompt prefill, tok/s (valid reps, interleaved) | 64.1 [58.7-67.1] (4) | 71.7 [69.4-81.2] (3), 1.12x |

Reading: the row-lane form is closer to exact at kernel level; the model-level KL is the activation-quantization digitisation
floor seen in E18 (any change of reduction order costs about 2-3e-3 here).

**Batch invariance (James 2026-11-22: "if numerically exact we could consider the branch").** Every Q4_K kernel now follows the
row-lane arithmetic ("RLA": exact int32 super-block sum, `acc = fma(d4*d8, (float)S, acc)`, `sm += (dmin*d8)*(float)mc`, result
`acc - sm`): the 4-row decode dispatcher, the single-row tails, the 4-token R4 kernel, the row-major tiled GEMM and the row-lane
GEMM (`MatMulQ4KRla.cs`, scalar oracle `Q4KRlaDot1Scalar`). A row's bits therefore never depend on the batch size or on what else
shares the GEMM: n = 1 decode, ForwardBatch of 20 sequences, short chunks and long prefills agree bit for bit
(`Q4KRowLaneTests.Row_IsBitIdentical_AcrossPathsBatchSizesAndPositions`,
`TransformerModelForwardBatchTests.ForwardBatch_Q4KM_TwentyConcurrentDecodes_AreBitIdenticalToEachDecodedAlone`), so no
single-sequence gate is needed. The 16-token threshold is a speed choice only. Hosts without AVX2 + SSE4.1 + FMA keep the R4
arithmetic everywhere (also batch-invariant). `DOTLLM_CPU_Q4K_ROWLANE=0` restores the R4 arithmetic everywhere; R4 and RLA outputs
differ from each other (by the KL above).

**Decision (James 2026-11-23): ship batch-invariant, ungated.** pp512 1.22x, end-to-end decode 0.994x (unchanged within noise),
the n = 1 GEMV microbench 13-19% slower; output never depends on server load. Numbers:

Cost at n = 1 (2026-11-22, Strix, cpu-bench + gpu + cpu held, interleaved):

| measure | R4 arithmetic (`=0`) | RLA (default) |
|---|---|---|
| Q4_K GEMV kernel, 14 threads, us/call, 4096x2560 / 12800x4096 / 9728x2560 (9 rounds) | 39.6 / 190.3 / 110.0 | 47.1 / 226.5 / 126.2 (1.13-1.19x slower) |
| Qwen3-4B Q4_K_M decode tok/s, `bench -p 512 -n 128`, 5 interleaved reps each | 29.51 [29.20-29.64] | 29.32 [29.00-29.70] (0.994x: no change) |
| same runs, pp512 tok/s | 188.7 [185.3-191.6] | 230.4 [227.8-242.7] (1.22x) |

The per-super-block horizontal int sum costs the GEMV kernel 13-19%, invisible end to end (decode is bound elsewhere). A blocked
eight-super-block reduction was tried and was no faster.

### E20 - CUDA TurboQuant prefill rounding points (#1924; numbered E18 on dev, renumbered at the #1927 merge)

The bit-specialised and staged tensor-core TQ prefill entries (`_tq{bits}`, `_tq{bits}_cpa`) keep the norm out of the tile. The rounding
points therefore move against the legacy `_tqtq` entry, whose K / V operand is `half(n * c)`:
- **K side:** the operand is `half(c)` and the norm is applied in F32 after the mma (`S = n_k * (q~ . c)`). This is one rounding fewer
  than legacy.
- **V side:** the V operand is `half(c)`, and the norm is folded into the P operand as `half(p * n_v)`.
- **Softmax sum:** the sum keeps the raw F32 p.

With F16 norms `half(p * n_v)` cannot overflow (p <= 1, n_v <= 65,504). BF16 norms above 65,504, reachable only through the direct
cache API, could overflow it.

Model-level evidence is `CudaTurboQuantPrefillDepthGate`. The new entries' mean KL to F16 KV must stay within legacy plus a measured
1-ulp drift band; see KV_CACHE.md "TurboQuant" for the numbers.

### E21 - Vulkan split-KV decode O partials, F16 vs F32 (#1926 E4; James 2026-11-21, bench-confirmed 2026-11-24)

What ships: the v2 grouped split-KV decode pass (`attention_f32_splitkv_gqa_v2.glsl`, `PART_F16 = 1`) stores each split's O partial
**normalised** by that split's running sum (o/ℓ, so |o| ≤ max|v|) as packed halves, two per word; `attention_f32_splitkv_merge.comp`
(`PART_F16 = 1`) multiplies ℓ back in. The running max *m* and sum *ℓ* stay **F32** (`partMS`, 8 B per (head, split)). Default on;
`DOTLLM_VULKAN_SPLITKV_PART=f32` is the control (un-normalised F32 partials, bit-identical to the pre-#1926 path). The per-query-head
and v1 grouped passes (head dim > 128, wave32 hosts, `DOTLLM_VULKAN_SPLITKV_GQA2=0`) still store F32 partials.

Kernel level (`SplitKvPartialF16Tests`, tolerance stated up front: 1e-3 of the output amplitude, the 2^-11 F16 step on a convex
combination): f16 / q8_0 / q4_0 / tq3 / tq4 KV, sinks, sliding window, 14/2/64 to 96/8/128, seqKv 700-8,192: measured 1.5e-4 to
6.8e-4; a |v| ≈ 3e4 equal-weight split does not overflow (the un-normalised form would). Speed: neutral (microbench 32K q4_0 0.238
vs 0.236 ms, f16 0.601 vs 0.598; model 7.6K 0.995-1.013, 32K 0.98-1.05).

Model level (`tools/tq-gate --mode decodedump` / `klcmp`: prefill, then 1,000 teacher-forced single-token decode steps through the
split-KV path, full log-softmax rows; Qwen3-4B Q4_K_M, wikitext-2 LF; a = F32 partials, b = F16 partials; ref = f16 KV, F32 partials):

| depth | KV | KL(a‖b) mean / max | PPL a → b | top-1 | KL(ref‖a) / KL(ref‖b) |
|---|---|---|---|---|---|
| 7.6K | f16 | 2.4e-7 / 8.8e-6 | 7.2185 → 7.2173 (-0.016%) | 1000/1000 | 0 / 2.4e-7 |
| 32K | f16 | 3.9e-7 / 2.1e-5 | 12.3702 → 12.3685 (-0.014%) | 1000/1000 | 0 / 3.9e-7 |
| 7.6K | q4_0 | 1.9e-2 / 1.27 | 7.2803 → 7.2487 (-0.435%) | 940/1000 | 0.0740 / 0.0700 |
| 32K | q4_0 | 2.4e-2 / 0.43 | 13.1013 → 12.8607 (-1.836%) | 928/1000 | 0.1064 / 0.1057 |

Reading: the f16-KV rows are the clean measure of the format (KL ≤ 4e-7, PPL ≤ 0.016%). On q4_0 KV the decode-time Q4_0 writer
digitises any ULP-level attention change: the GROUP 4 vs 8 control (1-2 ULP, no format change) and the 256- vs 80-workgroup grid
control produce the same band (KL 1.3-2.4e-2, PPL ±0.1-0.7% with both signs), and the F16 arm's distance to the f16-KV reference
is never larger than the control's. Same conclusion as CUDA (#1922) and CPU (E18).

Why not below F16: the live partials are about 80 KB per layer (32 heads x 10 splits x 128 x 2 B at the default grid) and F16 is
already speed-neutral, so an 8-bit O partial (with a per-row scale) could buy no measurable time and would add the 8-bit rounding
to every split. *m* / *ℓ* stay F32 (an F16 running max near 20 moves exp() weights by ~1%; `SplitKvPartialF16Tests` kills that
mutant). Saturation: the store clamps to ±65,504; it is reachable only on the F32-KV module with |v| > 65,504 (F16 and quantized
KV cannot exceed it), and `clamp(NaN)` is implementation-defined there.

Residual F32 cost (inventory V5): the partial scratch is still **allocated** at the F32 bound shared with the per-query-head / v1
passes, `numHeads x 256 x 256 x 4 B` = 8.4 MB at 32 query heads, one buffer for all layers; the v2 F16 pass uses about 0.66 MB of
it. A separately sized F16 buffer when v2 is the only consumer is the follow-up.

### E22 - LoRA stage-1 `tmp[rows, rank]`, F32 vs BF16 (#2110; the F32 exception of 2026-12-02 is WITHDRAWN 2026-12-03 (#2126): BF16 is the default, `DOTLLM_LORA_TMP=f32` opts out)

**Decision (James, 2026-12-03): BF16 `tmp` is the default on CUDA and Vulkan; the F32 exception is withdrawn.** The 2026-12-02 decision (F32 default as a measured precision-rule-1 exception)
rested on the CUDA KL 1.1e-3 image / 2.1e-3 text and the CPU reference 3.4e-4. #2126 showed those are not the cost of the rounding: the CPU and CUDA PQ2_0 kernels read int8 activations (W2A8) and digitise every small
perturbation to a noise floor, so any re-roll of `tmp` (even a different F32 summation order, KL 1.9e-4) lands in it, while Vulkan, whose PQ2_0 kernels read float activations (F32 in the multi-column GEMV used up to 16 tokens, F16-cast in the coopmat GEMM that larger prefills use), shows the rounding's own cost, KL 1.1e-7 .. 2.8e-6 (table below),
and the CPU run with float activations (`DOTLLM_PQ2_W2A8=0`) confirms it: about 4e-8 (evidence below). BF16 is therefore not free, but its cost is negligible (about 4e-8 KL on float activations) and elsewhere it is hidden under the W2A8 floor. `tmp` is `rows * rank * 2` bytes (at most 256 KB: 2 B at decode with rank 1, 64 B at rank 32, 256 KB for a 4096-row prefill at rank 32); F32 stays available as `DOTLLM_LORA_TMP=f32`
(`rows * rank * 4` bytes). On Vulkan BF16 needs 16-bit factors (F32 factors, a measurement control, keep F32 `tmp`) and the device's `storageBuffer16BitAccess`; without them the F32 `tmp` is used.
Parity bounds of tests that run on the default path were re-checked rather than loosened: the CUDA text stage-0 bound stays 5e-3, now justified as 2.4x the largest measured re-roll (see below).

The fused low-rank LoRA delta is two launches, `tmp[t, r] = sum_k B[r, k] x[t, k]` (K = in, 5,120 .. 17,408) then
`y[t, m] += scale * sum_r A[m, r] tmp[t, r]`. The factors are F16 (read directly, widened in registers) and every sum accumulates in
F32; the only stored partial is `tmp`. It is stored as **BF16** by default (round to nearest even, widened on read). The alternative, F32 (opt-out
`DOTLLM_LORA_TMP=f32`), is `rows * rank * 4` bytes; BF16 is `rows * rank * 2` bytes: 2 B at decode with rank 1, 64 B at rank 32, 256 KB for a 4096-row prefill at rank 32. BF16 rather than F16 because
the 17k-term `x.B` sums can leave the F16 range; BF16 keeps the F32 exponent. F32-factor adapters (a measurement control on Vulkan) always keep F32 `tmp`.

Vulkan arm (Strix 8060S, Bonsai 2.5 27B PQ2_0-mtp, same kernels except the `tmp` storage, teacher-forced over the F32 run's greedy tokens, 5 stages per
cell; `Bonsai25LoraTmpPrecisionTests`). The real AtomicChat adapter is rank 1; the synthetic adapters are all-site, rank 16 / 32, so the `x.B` sums are
long and O(1):

| adapter, prompt | KL(F32 tmp, BF16 tmp) max | max abs dlogit | argmax | adapter effect KL(off, on) |
|---|---|---|---|---|
| AtomicChat r1, image | 1.8e-6 | 9.9e-3 | 5/5 | 0.28 |
| AtomicChat r1, text | 4.7e-7 | 7.0e-3 | 5/5 | 0.42 |
| synthetic r16, image | 4.0e-7 | 4.3e-3 | 5/5 | 3.2e-2 |
| synthetic r16, text | 1.1e-7 | 6.0e-3 | 5/5 | 2.3e-2 |
| synthetic r32, image | 2.8e-6 | 2.1e-2 | 5/5 | 0.32 |
| synthetic r32, text | 1.6e-7 | 4.1e-3 | 5/5 | 0.19 |

Reading: the worst cell is KL 2.8e-6 and |dlogit| 0.021; the loss is about 1e-5 of the adapter's own effect and three orders under the 3e-3
Vulkan/CPU parity bound. The F32 rerun is bit-identical (noise floor 0), so every difference above is the BF16 rounding. Time: decode ms/token
(medians of 4 alternated reps, one process) 58.7 F32 vs 59.0 BF16 at rank 1 and 74.8 vs 75.2 at rank 32 - no measurable change, the saving is
bytes only (and the 2.5 KB .. 512 KB scratch). With BF16 (the default), the Vulkan and CUDA scratch is allocated at the BF16 size, half the F32 bytes. 8-bit `tmp` (E4M3 or int8 with a
per-row scale) was not tried: at decode the whole scratch is 1-64 B (rank 1-32), so there is no byte to save, and an 8-bit store would add a scale pass
and a 2^-4-class rounding to every site for no measurable gain.

CUDA arm (RTX 3060, framework, head 6e5bf673; real checkpoint, AtomicChat rank-1 adapter, teacher-forced, BF16 tmp vs F32 tmp): image max KL **1.08e-3**, max |dlogit| 0.47;
text max KL **2.13e-3**, max |dlogit| 0.39 (text per stage 2.1e-3 1.1e-4 2.0e-6 2.3e-7 1.2e-4); F32 rerun KL 0. That is about 1000x the Vulkan figures and near the 3e-3 parity
bound. Decode time is the same (28.8 ms/token both), so on CUDA BF16 buys only bytes. **Resolved: BF16 is the default since 2026-12-03 (decision above; the CUDA KL here is the W2A8 noise floor, see #2126 below).**

**Why Vulkan is ~1000x less sensitive (#2126, explained; this is what withdrew the F32 exception).** Not a Vulkan bug and not a stage or prompt difference. Evidence on the Strix with the real AtomicChat adapter and the text prompt (`Bonsai25LoraSensitivityTraceTests`, `VulkanLoraTmpBf16KernelTests`) unless noted:

1. *Vulkan really stored BF16 tmp.* The tapped Vulkan forward reproduces the E22 number (BF16 vs F32 tmp KL 4.66e-7 over the prompt's last row, the F32 rerun exactly 0), and a kernel test with tmp values chosen so that round-to-nearest, truncation and F32 give three different deltas passes only for a round-to-nearest store (an F32-tmp kernel and a truncating `_w16t` shader both die; the truncating mutant's output equals the truncated value). The fixture avoids ties, so it does not pin the tie-to-even rule (the shader implements it; a tie case would be needed to claim RNE specifically).
2. *The injected error is not smaller by 1000x.* Per site, the last-row relative L2 change of the layer-0 residual from BF16 vs F32 tmp is CPU 1.6e-4 vs Vulkan 3.7e-6 for `out_proj` (CPU 6.6e-6 vs 1.3e-5 for `down_proj`, i.e. the same size). The difference appears in the NEXT layer: the CPU turns `down_proj`'s 6.6e-6 into 4.4e-4 at layer 1 (x66), Vulkan keeps 1.1e-5 (x1).
3. *Causal control with no rounding at all.* Scale the layer-0 `out_proj` alpha by (1 + eta) and follow the relative L2 change of the last-row hidden state through layers 0..7 (these are hidden-state changes, not KL). Vulkan is linear for eta from 1e-3 to 10: layer-7 change 3.9e-5, 3.7e-4, 3.9e-3, 4.5e-2, 0.39 (about eta x 0.04 at every layer, gain 1). The CPU is sub-linear: at layer 0, eta = 1e-3 and 1e-2 give 3.2e-4 and 7.4e-4 (10x the perturbation, 2.3x the response, roughly the square-root law of a digitised input), and by layer 7 it has saturated: 1.8e-3 for both, a floor that a 1000x smaller eta does not lower; it only turns linear above eta of about 0.1 (layer 7: 4.7e-3, 4.5e-2, 0.39, equal to Vulkan there). The same effect explains the CPU F32 reduction-order noise (KL 1.9e-4) and the F16-vs-F32 factor narrowing (text stage 0: CPU KL 8.3e-4 vs Vulkan 8.3e-8).
4. *Mechanism, confirmed by a control.* The CPU PQ2_0 kernels are W2A8: the activation row is quantised to int8 blocks before the ternary dot (`MatMul.PQ2PlanarBlocked`, `MatMul.PQ2S`). A perturbation below the int8 step flips a few roundings, each flip a full step, so the response is about sqrt(perturbation x step) for small perturbations and saturates at a floor. The CPU can run float activations instead (`DOTLLM_PQ2_W2A8=0`, `MatMul.PQ2S.cs:93-103`); the #2142 review ran text stage 0 both ways:

| CPU, text stage 0, real adapter (KL) | W2A8 (int8 activations, default) | float activations (`DOTLLM_PQ2_W2A8=0`) |
|---|---|---|
| spread across valid F32 orders of `tmp` | 6.6e-5 .. 1.5e-3 | 5e-13 .. 1e-11 |
| BF16 vs F32 `tmp` | 3.4e-4 (same order) / 5.2e-4 (vs the normal kernel) | 3.7e-8 |

With float activations the order noise vanishes (nine orders of magnitude) and BF16 tmp costs about 4e-8 KL, about one to two orders below Vulkan's 1.1e-7 .. 2.8e-6 (the gap is not isolated; Vulkan's larger prefills F16-cast the activations, a coarser step than the CPU float path; Vulkan reads F32 activations only in the multi-column GEMV used up to 16 tokens and in decode; prefills above 16 tokens, which includes the image prompt, take `matmul_pq2_0_f32_gemm_coopmat`, whose B cast is F16, 2^-11 relative, and is still linear in the measured range). So the earlier Vulkan figure is the faithful cost of the rounding and the CPU/CUDA figures are the int8 floor.

Inferred, not measured here: that the CUDA figures (1.1e-3 image, 2.1e-3 text) are the same int8 floor, from the CUDA PQ2_0 path being the int8-mma W2A8 MMQ (GX1, #1222) and from the figures sitting in the CPU W2A8 floor's range; no float-activation CUDA control exists. The roughly 6x gap between CUDA text (2.1e-3) and the CPU reference (3.4e-4) is not explained (both are re-rolls of a floor of order 1e-3; the spread of re-rolls is wide, 6.6e-5 .. 1.5e-3, so it may be one more draw, but that is not shown).

Consequence: the CPU 3.4e-4 and CUDA 1.1e-3 / 2.1e-3 KL above are the W2A8 noise floor that ANY perturbation of this size produces (a different F32 summation order gives 1.9e-4 on the CPU), not a measurement of BF16 tmp's own cost. The cost of the rounding is about 4e-8 (CPU, float activations) to 1.1e-7 .. 2.8e-6 (Vulkan, |dlogit| <= 0.02); on W2A8 backends it is hidden under that floor and is a re-roll of the same noise (no worse than the reduction order). On that evidence James withdrew the F32 exception on 2026-12-03 and made BF16 the default. Test bounds: CPU-vs-GPU parity of the real-model LoRA tests is set by the noise floor, not by the rounding; the CUDA text stage-0 bound stays 5e-3 (3x the largest CPU order spread of 1.5e-3, 2.4x the largest measured BF16 re-roll of 2.1e-3, 7x below the dropped-adapter effect 3.6e-2), the 3e-3 bound of the other stages is unchanged (Vulkan with the BF16 default re-measured against the CPU, `Bonsai25ImageLoraTests`), and the synthetic-fixture CUDA tests pin F32 tmp for their tight bounds, covering the BF16 default with its own looser bound. That the default IS BF16 is pinned per model by `LoraTmpDefaultTests` (CPU only, no device: CUDA dense hybrid, CUDA MoE hook, Vulkan dense hybrid, Vulkan MoE hybrid; the Vulkan ones also pin the F32 fallback without `storageBuffer16BitAccess` and for F32 factors; each of the four `?? false` mutants of the default was applied and killed by its test) and, on a device, by bit-identity of the default output to the explicit BF16 arm (`DefaultTmp_IsBf16` in the CUDA and Vulkan MoE LoRA classes); a plain decode with no adapter never reads `DOTLLM_LORA_TMP` (the CUDA decode-graph key ignores the mode without an adapter), and a bad value fails at model load. Not measured: a float-activation CUDA control, and the image prompt per site.

Earlier CPU reference (2026-12-02, kept for its numbers). The CUDA kernel arithmetic is correct: the exact-RNE test, the one-hot packing test and the random-data bound test pass on the 3060, and `FusedKernel_Bf16Tmp_MatchesHostBf16Emulation_Elementwise` checks the output element by element against a host emulation on Bonsai shapes with outlier activations and a cancelling y0. A CPU reference with no GPU involved (`Bonsai25LoraTmpBf16CpuReferenceTests`: scalar delta, tmp optionally rounded to BF16 with RNE, everything else identical, text prompt) gives BF16 vs F32 tmp max KL 3.4e-4 / max |dlogit| 0.30 (per stage 3.4e-4 1.6e-4 2.6e-6 3.0e-8 8.3e-5), the same stage pattern as CUDA; merely changing the F32 summation order of tmp already moves the logits by KL 1.9e-4 / |dlogit| 0.22, and CUDA-vs-CPU parity sits at 2.6e-4 .. 3.3e-4. That note then called Vulkan the unexplained outlier; the control above shows it is the CPU and CUDA that are amplified.

Order-noise floor and the CUDA text stage-0 parity bound (#2110, 2026-12-02). With F32 tmp the CUDA-vs-CPU text stage 0 (final prefill row, real adapter) was KL 3.0e-3
against the 3e-3 bound (BF16 tmp 4.0e-4, the #2101 cuBLAS path 9.9e-4); stages 1-4 are 3.2e-5 .. 1.3e-4. To tell order noise from a real F32-path defect, the CPU
model was run with the same adapter and prompt and nothing varied but how the F32 `tmp = x.B` is reduced (`Bonsai25LoraTmpBf16CpuReferenceTests`, CPU, stage 0 only; the adapter's own effect there is KL 3.6e-2):

| tmp reduction (all F32 unless noted) | KL(normal CPU kernel, v) | KL(exact double, v) |
|---|---|---|
| sequential | 1.9e-4 | 7.1e-4 |
| reverse | 6.4e-4 | 6.6e-5 |
| CUDA kernel order, block 128, FMA (the shipped kernel) | 1.0e-3 | 2.2e-4 |
| CUDA kernel order, block 128, no FMA | 2.7e-4 | 1.5e-3 |
| CUDA kernel order, block 64 / 256 / 32 | 8.1e-4 / 4.1e-4 / 9.4e-4 | 3.7e-4 / 1.7e-4 / 1.3e-3 |
| exact (double sum, rounded to F32) | 9.0e-4 | 0 |
| sequential, then rounded to BF16 | 5.2e-4 | 2.8e-4 |

Across all valid F32 reductions, the normal CPU kernel and exact, pairwise stage-0 KL runs from 6.6e-5 to 1.5e-3. The relative error of each F32 tmp against the exact sum is
tiny on average (mean 1e-7 .. 1e-6 per projection; worst single site 7e-4 sequential, 3e-5 for the CUDA order), so the stage-0 sensitivity is not explained by a uniform tmp error (it
responds to 1e-7-scale mean changes: that is the int8-activation digitisation isolated by the #2126 control above, and the earlier "~2^-9 relative" cancellation estimate is superseded). The conclusion is (a): 3.0e-3 is inside 2x of what two correct reductions already differ by on the CPU alone, the CUDA kernel's own order is
closer to the exact sum than the normal CPU kernel is (2.2e-4 vs 9.0e-4), and the three CUDA variants (BF16 tmp 4.0e-4, cuBLAS 9.9e-4, F32 fused 3.0e-3) span the same
decade as the CPU orders. The text stage-0 bound is therefore `Stage0TextBound` = 5e-3 (3x the largest CPU order spread, 1.5e-3), for that stage of that prompt only; all other
stages and the image prompt keep 3e-3, and the test asserts the adapter's own effect (3.6e-2) is at least 5x the bound so a dropped adapter still fails it. Still to confirm on
the 3060: the no-adapter CUDA-vs-CPU stage-0 KL on the same prompt (the test now prints it), to bound how much of 3.0e-3 is base-model rather than adapter noise.

### E23 - qwen4exp n-gram (PLE) dilated-conv input and history, F32 vs BF16 vs F16 vs int8 (#2239 / PR #2289; James 2026-12-07: F32 default, an exception to rule 1)

**Decision (James, 2026-12-07): the PLE conv input (`normed`) and its 9-row history are stored F32 on Vulkan and CUDA, by default.** This is an exception to precision rule 1
(no FP32 tensor storage on hot paths). Cost: **+16 KB per row over BF16 / F16** (8192 channels x 2 extra bytes; 32 KB vs 16 KB per row), +32 MB of scratch at 2048 rows and +295 KB per
sequence for the history (a ping-pong pair of 9 x 8192 rows, 2 x 147 KB more than BF16, per n-gram layer); speed-neutral. Reason: it restores the cross-device LoRA parity (`mlp.shared_expert.up_proj` vk-vs-cpu error 1.02e-4, the host-branch level; BF16 2.9e-3, F16 2.4e-2).
Opt-ins on Vulkan: `DOTLLM_VK_Q4E_PLE_CONV=bf16|f16|q8` (the buffers are then sized narrow at startup). The gathered rows are F32 on Vulkan and F16 on CUDA (with F16 key / value projections on CUDA).

Evidence (Strix 8060S, Qwen4-35B-A3B UD-Q4_K_M, device branch against the host branch in the same run; KL against llama.cpp CPU, gate 0.0389):

| | host branch | F16 | BF16 | int8 / group | **F32** |
|---|---|---|---|---|---|
| KL c256, 32-row calls | 0.02424 | 0.02593 | 0.02331 | 0.02477 | 0.02221 |
| KL c256 x2, 1-row decode | 0.02712 | 0.02291 | 0.02352 | 0.02375 | 0.02299 |
| KL c256 x2, 3-row verify | 0.02743 | 0.02336 | 0.02147 | 0.02520 | 0.02088 |
| KL c8192 | 0.01995 | 0.01908 | 0.01979 | 0.01876 | 0.01870 |
| greedy plain-vs-verify divergent prompts (of 4) | 2 | 4 | 3 | 4 | 3 |
| MTP tokens/round (4 prompts) | 1.98 / 2.44 / 2.38 / 2.16 | 2.02 / 2.44 / 2.38 / 2.21 | 2.02 / 2.44 / 2.44 / 2.21 | 2.16 / 2.02 / 2.32 / 2.16 | 2.11 / 2.44 / 2.38 / 2.07 |
| LoRA `up_proj` vk-vs-cpu | 1.0e-4 | 2.45e-2 | 2.94e-3 | 2.41e-2 | **1.02e-4** |
| conv-input bytes per row | | 16 KB | 16 KB | 8 KB + 16 B | 32 KB |
| pp512 / 1-row decode vs BF16 | | neutral | | neutral | neutral (1068 vs 1067 tok/s; 21.8 vs 21.8 ms) |

**Known rule-2 expansion (the gathered rows are widened, not read packed).** The table rows are copied to the device packed (1152 B per token) but a gather kernel decodes them into a wider scratch before the key / value projections: **Vulkan F32, 16 heads x 2048 x 4 B ~ 8 KB per token** (16 MB at 2048 rows), **CUDA F16 ~ 4 KB per token** (8 MB at 2048 rows). It is bounded by the chunk's row count (scratch, grown at load / first use, not by context) and is a gap to fill with a projection kernel that reads the IQ4_NL / F16 rows directly; it is listed here, not budgeted around.

**The remaining greedy plain-vs-verify divergence is reduction-order drift, not storage.** F32 storage leaves 3 of 4 prompts divergent, like BF16, while the host branch itself diverges on 2 of 4.
The device branch is not bit-identical to the host branch (reduction order of the group norms and the gate dot, `exp` in the sigmoid / SiLU, FMA order in the conv); that ~1e-7 difference is digitised
by the downstream Q8 activations and routing into occasional discrete flips (E14, `quantization-digitizes-ulp-reduction-drift`). Storage precision buys the LoRA number, not greedy identity.

### E24 - Vulkan F32 -> F16 conversion rounding per path on gfx1151: only `packHalf2x16` truncates (#2246, 2026-12-14)

Probe: `f16_round_probe{,_rte,_ctx,_cm}.comp` + `F16RoundingProbeTests` (GPU: AMD Radeon 8060S, driver 2.0.416 / 26.11.2 LLPC; CPU arm runs everywhere). 2.78 M F32 inputs: every adjacent-half midpoint
(exact tie) and its F32 neighbours, quarter / three-quarter / 0.999 points of every 7th half interval, the subnormal-F16 range, the overflow range (>= 65520), infinities. **1,116,745 of them separate RNE
from RTZ** (asserted > 100 k; the CPU arm checks the same inputs against a software RTZ reference), so a truncating path cannot pass as RNE. Each path is classified RNE / RTZ / MIXED / OTHER.

| path (F32 -> F16) | rounding |
|---|---|
| `float16_t(x)` to a global F16 buffer; through a `shared float16_t` tile; of a mul-sub `a*q - mn` (the weight-dequant pattern); `float16_t(a)*float16_t(q)` (F16 multiply) | RNE |
| `f16vec2(v)` / `f16vec4(v)` stores; `packFloat2x16(f16vec2(float16_t(x), ..))` register convert | RNE |
| `coopmat<float16_t, Accumulator>(coopmat<float>)` + `coopMatStore` | RNE |
| **`packHalf2x16(vec2)`**, and `packHalf2x16(vec2(x, 0.0)) & 0xFFFF` | **RTZ**: every normal, subnormal and overflow input (overflow gives 65504, not inf) |
| any of the above under `RoundingModeRTE` (`spirv_execution_mode(extensions=["SPV_KHR_float_controls"], capabilities=[4467], 4462, 16)`, `shaderRoundingModeRTEFloat16 = true`) | float16_t paths unchanged (already RNE); **`packHalf2x16` stays RTZ** |
| CPU `TensorPrimitives.ConvertToHalf` (vector) and `(Half)` | RNE (0 of 2.78 M differ; 0 equal the RTZ result) |
| CUDA | RNE by inspection: 226 `__float2half`, 10 `__float2half_rn`, 22 `__floats2half2_rn`, 1 `__float22half2_rn`, 2,930 `cvt.rn.f16.f32` in `native/ptx`; no `_rz` / `cvt.rz` to F16 anywhere (the only `cvt.rz*` are float-to-int truncations). Not runtime-probed (T5500 offline) |

So the issue's premise (plain `float16_t()` truncates) does **not** reproduce on this driver (the f16-store RTZ claims in #2271 and the earlier "converts toward zero" comments were about
`packHalf2x16`, or never measured). The module-level RoundingModeRTE mode is therefore not needed for `float16_t` and does not reach `packHalf2x16`: **the fix is an explicit conversion**,
`native/vulkan/shaders/f16_rne.glsl` (`f32RoundToF16GridRne` rounds the mantissa to the half grid in the integer domain, handles the subnormal grid and the 65520 overflow tie; `packHalf2x16Rne`,
`f16BitsRne`, `f32ToF16Rne`). A pack or convert of an already-on-grid value is exact whatever the driver does. Probe: all `*Rne` helpers RNE on all 1.1 M separating inputs.

Fixed sites (every unguarded `packHalf2x16` of a computed value; the guarded ones, `convert_f32_to_f16_*`, `dflash_ring_write`, `qsa_pool_ring`, already pre-rounded; the `q5_0` pack of `(d, -16 d)` is exact):

| shader | what is stored | on a default path? |
|---|---|---|
| `attention_f32_splitkv_gqa_v2.glsl` (+ all `_kv*` twins) `PART_F16` | normalised O partial of every split (E21) | **yes**, Vulkan split-KV decode default (`DOTLLM_VULKAN_SPLITKV_PART=f32` opts out) |
| `q4e_ple_apply_a.comp` fmt 0 | qwen4exp PLE conv input | no (F16 is the `DOTLLM_VK_Q4E_PLE_CONV=f16` opt-in; F32 default, E23) |
| `inkling2_dspark_{ctxmix,headnorm,markov_logits}`, `inkling2_qkprep`, `qvl_gemm`, `vit_gemm_q8`, `vit_lora_apply`, `olala_gemv` (F16 logits arm) | F16 outputs of the `MODE`/`EPI` F16 arms | no (opt-in arms) |

Frozen control shaders (`*_pre1926*`, `*_pre543*`, `*_pre545*`) are left as they were.

Effect, before -> after on the same device (`SplitKvPartialF16Tests`, F16 partials vs the F32 control on the same kernel; new column = signed shrink bias `sum((f16-f32)*f32)/sum(f32^2)`; negative = biased toward zero):

| fixture | bias before | bias after | max abs err / amplitude before -> after |
|---|---|---|---|
| F16 32/8/128 seqKv 8192 | -1.95e-4 | +1.26e-5 | 6.82e-4 -> 1.67e-4 |
| Q4_0 32/8/128 seqKv 4097 | -3.69e-4 | -5.56e-6 | 6.68e-4 -> 2.96e-4 |
| Q8_0 32/4/128 seqKv 2600 | -3.52e-4 | -3.32e-5 | 5.74e-4 -> 3.02e-4 |
| tq4 32/8/128 seqKv 4096 | -3.36e-4 | -1.28e-5 | 6.44e-4 -> 3.31e-4 |
| large-V equal weight (|v| ~ 3e4) | -4.50e-4 | -3.70e-6 | 7.10e-4 -> 2.59e-4 |

All 13 fixtures: before -8.7e-5 .. -4.5e-4, after |bias| <= 3.3e-5. The test now asserts `|bias| < 6e-5`; the pre-fix shaders measured -8.7e-5 .. -4.5e-4 on the same fixtures, so they fail it (substitution: the old .spv swapped into the same binary).
Qwen4-35B-A3B UD-Q4_K_M, same session, old .spv swapped into the same binary (before) vs fixed (after), KL vs the llama.cpp CPU oracle (gate 0.0389): **bit-identical** on every score, because the default qwen4exp path loads none of the changed
shaders (its attention is the QSA / dense-flash family; the PLE conv input is F32 by default): c256 prefill 2.288e-2 (top-1 93.5%), A8K in 512-row forwards 1.911e-2 (94.3%), decode rows 1 / 3 / 5: 2.064e-2 / 2.042e-2 / 2.057e-2; wall 14 s and 25 s
for the first two in both arms (so no pp512 / decode cost, and no change in greedy text). The one path that does reach a fixed shader, the `DOTLLM_VK_Q4E_PLE_CONV=f16` opt-in (`q4e_ple_apply_a` fmt 0), device-arm KL
2.0100e-2 / 2.3528e-2 / 2.4897e-2 (sub 3 / 1 / 32) before and after, to five digits (a 2.4e-4 relative bias on a conv input is far below the KL resolution). The earlier "KL before/after on the 35B" evidence therefore lives in the kernel table above.
Cost: 5 integer ops per stored element on the O-partial store (heads x splits x head_dim halves per layer, a few KB), no extra memory traffic.

### E25 - Mistral 5 Nano (`nemochonk`) Vulkan activation storage, F16 vs BF16 vs F32 (#2493)

`VulkanNemoChonkTransformerModel` stores every inter-kernel activation in one `ACT_T`, the olala family's. F16 is the default; BF16 and F32 are
measurement arms (`NemoChonkVulkanOptions.Activation`). Measured on the real 95B-A7B MXFP4-Q8_0 file, Strix Halo, against the cached llama.cpp CPU oracle:

| arm | KL ctx 512 x 8 (top-1) | KL ctx 4096 (top-1) |
|---|---|---|
| **F16 (default)** | **1.725e-3 (98.77 %)** | **1.241e-3 (98.29 %)** |
| BF16 | 1.830e-3 (98.53 %) | 1.351e-3 (97.51 %) |

The CPU host, which rounds activations to Q8_0 like llama.cpp, scores 1.72e-3 / 1.66e-3. On the adversarial tiny model, BF16 is 70x worse than F16 (mean KL 5.8e-2 vs 8.0e-4 against the CPU host).

Range on the F32 arm, max |x| over one 512-token wikitext chunk:

| site | max \|x\| | F16 headroom |
|---|---|---|
| FFN / MoE output (`ffn_out`) | 1.69e4 | **4x** |
| stream 1 | 1.20e3 | 55x |
| trunk stream 0 | 8.0e2 | 81x |
| mixer outputs | 2.5e2 | 263x |

Everything else is below 1.3e2. The 4x on the FFN output is the thin margin; a longer or adversarial input could reach the F16 ceiling there first. The host
therefore checks the downloaded logits for finiteness after every forward and throws an error that names F16 activation overflow (it detects, never
clamps); `NemoChonkVulkanTests.NonFiniteLogit_Throws_NamingF16Overflow` forces an inf to prove the check fires.

The caches are F16: K (512 B) + V (512 B) + indexer key (256 B) = 1280 B per token per attention layer, so 5 MiB per layer and 40 MiB over the 8
attention layers at 4096 tokens. The recurrent state is F32 under the #1144 policy (30 MiB per sequence).

F32 weights read in place, both model-declared (the GGUF stores them F32, and they are read as stored, never widened): the router `ffn_gate_inp`
[3072, 512] in each of the 40 trunk blocks and the indexer `indexer.proj` [3072, 4] in each indexer layer, 182,894,592 B (174 MiB) in total, measured
from the GGUF's tensor table. Every other matrix is Q8_0 or MXFP4. The remaining F32 tensors are norm, conv and hyper-connection vectors.

**Grouped expert prefill (#2501).** On the F16 arm, prefill chunks with 64 or more routed rows run the routed experts as grouped coopmat GEMMs. The
tensors between kernels are all F16: the gathered latent [rows, 768] (15,360 B per token at top-10), the ReLU^2 up output (the per-row path's existing
buffer), and the per-slot down output [rows, 768] (15,360 B per token). The routing permutation is uint32 (40 B per token). Accumulation is F32 in the
coopmat, with one F16 rounding per tile store. The combine sums the slots in F32 and rounds once. The grouped path rounds each slot's down row to F16
before the weighted sum, where the per-row kernel rounds once after it. Measured on the tiny grouped fixture's first MoE layer, the routed latent
differs from the per-row kernels by 3.3e-4 relative RMS. On the real model: KL 1.693e-3 at ctx 512 and 1.243e-3 at ctx 4096 (per-row: 1.725e-3 /
1.241e-3), with greedy ids unchanged. There is no F32 staging.

The MXFP4 weights are decoded into the F16 A operand as `kvalue * 2^(e-128)`. E8M0 exponents measured from the GGUF span 62..126. Block 3's up bank
holds the small ones: 4.97 M of its 50.3 M blocks flush to zero in F16 (e <= 99) and 3.63 M lose precision as subnormals. Their share of the bank's
energy is 8.6e-16 (all-zero blocks) and 2.7e-7 (all sub-normal blocks), so the flush cannot be seen. Blocks 20 and 40's down banks have no sub-normal
block (e 117..126). The pre-existing F32-activation grouped MXFP4 shader folds the scale into the F16 A operand in the same way.

**Dense prefill GEMM (#2505): one extra F16 rounding per fused epilogue.** From 16 tokens, on the F16 arm, the dense Q8_0 projections run through the
coopmat GEMM (F32 accumulate, F16 store). Where the GEMV fuses an epilogue (the clamped ReLU^2, or the residual add of the routed term on the shared
down projection) into one rounding of `epi(W x)`, the GEMM path rounds twice: `W x` to F16 at the GEMM store, then `epi(...)` to F16 again in the
in-place pass. No buffer is added (the pass rewrites the GEMM's own F16 output), so the byte cost is zero; the cost is one extra 2^-11 relative rounding
per epilogue site. Measured on the tiny Q8_0-dense fixture, GEMM vs GEMV on the same arm: 5.4e-4 .. 1.4e-3 rel RMS at every op site and 8 / 16 / 64
tokens, logits mean KL 7.7e-5 .. 1.6e-4, identical routing. On the real model the KL against the llama.cpp CPU oracle went DOWN: 1.524e-3 at ctx 512
(top-1 98.53 %) and 1.075e-3 at ctx 4096 (98.09 %), against 1.693e-3 / 1.243e-3 with the GEMV. Widths that are not a multiple of 8 keep the GEMV (the
GEMM's direct fragment store needs a 16-byte row stride). The real file has none, but the tiny fixture's ssm_alpha / ssm_beta (Out 2 / 6) do. On the
GEMM they differed by only 1.2e-4 .. 3.7e-4, but the SSM decay compounded that over 64 tokens until one MoE token changed its expert set.


### E26 - nemochonk Vulkan LoRA tmp formats; F32 tmp at the model sites, following #2333 (#2496)

The stage-1 tmp of `VulkanNemoChonkTransformerModel`'s runtime LoRA (`tmp = B x`, rank elements per row) is BF16 by default (`DOTLLM_LORA_TMP=f32` for the F32 control), and never
F16. The embedding and LM-head sites use an F32 tmp. This follows the shared Vulkan model-site design of #2333 (`VulkanModelSiteLora`: an exact copy of the gathered down-factor
column for the embedding, and an F32 accumulator feeding the F32 logits for the head). When an adapter has a model site, the shared tmp is sized at 4 B per element:
`chunk x top-k x max rank x 4` B, which is 1.25 MiB at chunk 512, top-10, rank 64. That is twice the BF16 size, transient scratch, and not per token. Measured on the tiny parity
model (mean KL against the merged-weight oracle):
- BF16 tmp alone costs 1.3e-3 (LoRA) and 3.4e-3 (DoRA) at a strong adapter amplitude;
- the shipped formats at a realistic amplitude measure 2.1e-4 (LoRA) and 2.7e-4 (DoRA).

The full one-at-a-time attribution table is in `docs/LORA.md` (Vulkan, #2496).

### E27 - nemochonk Vulkan split router: F32 logits between two dispatches (#2517; James 2026-12-31: F32 for this one store, an exception to rule 1)

The split router of `VulkanNemoChonkTransformerModel` (Mistral 5 Nano) scans the F32 router in many workgroups, stores the `[rows, experts]` logits, and selects the top-k
in a second dispatch. The stored logits are a stored partial under rule 1. Formats measured on the real model (MXFP4-Q8_0, Strix Halo 8060S; full tables in
`docs/COMPARISONS.md` 2.12.4 and 2.12.6), against the one-dispatch router, which keeps the scores in shared memory and stores nothing:

| logits between the dispatches | bytes per row (512 experts) | mean KL vs llama.cpp CPU, ctx 512 / ctx 4096 | logits vs one dispatch | tg128, depth 0 |
|---|---|---|---|---|
| none (one dispatch) | 0 | 1.5239e-3 / 1.0747e-3 | reference | 32.12-32.64 |
| F16 (the activation type), GEMV order | 1,024 | 1.7495e-3 / 1.1024e-3 | differ; greedy ids equal | 32.53-32.90 |
| F32, GEMV order | 2,048 | 1.6736e-3 / 1.0573e-3 | differ; greedy ids equal | not timed |
| **F32, the one-dispatch router's accumulation order** (shipped) | 2,048 | **1.5239e-3 / 1.0747e-3** (identical to 17 digits) | **bit-identical** | **32.90-33.48** |

- F16 was tried first, as rule 1 asks (James, 2026-12-31: "F16 first"), and it moved the KL. Formats below F16 were not tried: the logits feed a top-10 selection among
  512 sigmoid scores where near-ties are common, and the F32-GEMV row shows that even a last-bit change in an F32 logit moves the KL by about as much as F16 rounding
  does (and in either direction). The quantity that matters is bit-equality with the one-dispatch scores, which only an unrounded store in the same accumulation order
  gives. An 8-bit or F16 store cannot be bit-equal, so there is no narrower format to recommend here.
- Sign-off: James, 2026-12-31, recorded on #2517 (F32 for the logits between the two router dispatches only, the result deciding whether the split becomes the default).
  Scope: this one buffer (`_rlog`) on the nemochonk Vulkan host. It is **not precedent** for any other inter-kernel tensor; every other nemochonk activation stays F16.
- Cost: one scratch buffer shared by all 28 MoE layers and overwritten by each. 2,048 B live per decode token; allocated for the chunk (`chunk x experts x 4` B = 1 MiB at
  the 512-row chunk). Nothing grows with context, layer count or sequence count. The sign-off text says "1 KB per decode token"; that is the F16 figure, F32 is 2 KB.
- The F32 values never leave the device and are read only by the selection kernel. `DOTLLM_NEMOCHONK_VK_ROUTE_SPLIT=0` removes the store entirely (one-dispatch
  router); `DOTLLM_NEMOCHONK_VK_ROUTE_LOGITS=f16` keeps the split with the activation type (measurement).
- Guard: `NemoChonkVulkanDecodePathTests.SplitRouterF32_IsTaken_IsBitIdenticalToTheOneDispatchRouter_AndWrongFormsAreNot` and the real-model
  `SplitRouterF32_GreedyIdsAndLogitBits_AreIdenticalToTheOneDispatchRouter` fail if the scan order changes or the store is narrowed.

### E28 - nemochonk Vulkan split indexer: 16-bit order keys between two dispatches (#2517)

The split lightning indexer of `VulkanNemoChonkTransformerModel` scores every visible key in many workgroups and selects the top 2,048 in a second dispatch
(`docs/COMPARISONS.md` 2.12.7). What is stored between the two is **not the F32 score** (llama.cpp's Vulkan backend stores an F32 score tensor here) but a monotone
16-bit order key of it: **2 B per visible key per row**, one scratch buffer shared by the 8 attention layers and overwritten by each (8.2 KB live per decode token at
4K, 32.8 KB at 16K, 72 KB at 36K; allocated `min(chunk, 8) x KV capacity x 2` B). The 16-bit key only bins: the pick kernel re-scores the keys of the boundary bin in
F32 in registers / shared memory, so the selection is bit-identical to the one-workgroup kernel (no precision is traded, nothing to gate on KL; the equality is
asserted). An F16 or F32 score store was not needed and was not built. The four-wave MQA kernel of the same change stores nothing (F32 scores in shared memory, as the
one-wave kernel).

## 6. Decision table: CLAUDE.md rule → evidence

| CLAUDE.md rule (Precision & Expansion) | evidence | verdict |
|---|---|---|
| 1. FP32 gives no meaningful accuracy gain over FP16/BF16 | F16/BF16 KV vs F32: median KL 2.4–7.2e-4, ΔNLL ≈ 0, 0% rows > 1e-2 (E5); Vulkan F32 → F16 KV: MTP head 3.4e-8, dense Llama-1B ~5e-4, Llama-3B ≤ 2e-4 (E10b) | **confirmed** for KV on all three backends; activations not measured (#1138) |
| 1. FP16/BF16 is the widest stored default | KV (E5, E6); MTP head q4_0 vs F32: acceptance 2.262 vs 2.267, greedy output identical (#1095) | confirmed |
| 1. Always evaluate formats below FP16 | q8_0 KV ≈ F16 on both backends (E5, E6); int8 activations ≤ 2.4e-4 KL (E4); **q4_0 K fails** (E5, E6); FP8: no device has it | confirmed; q4_0 K excluded |
| 1. Accumulate F32 by default for norms, softmax/attention sums, long-KV attention | **PV across tiles proven on CUDA and Vulkan** (K1: 8.8e-4 at 100k CUDA, 2.8e-3 and 73.6% of rows > 1e-3 at 128k Strix); **decode P·V proven** (K6, E10); softmax stats in F16 accurate at today's split sizes but no faster (E10); norms: no F16 ALU on CPU (K3, K4) | **confirmed** for long-range sums; softmax/norm kept F32 because narrowing buys nothing |
| 1. … recurrent-state updates, split-reduction combines | not measured | open → #1144 |
| 1. Compute-bound GEMM: F16 accumulation where faster and KL-parity passes; promote every 64–256 for long K | RTX 3060: plain F16-acc 1.11–1.20× faster but fails on Bonsai (median 1.16e-4, 0.6% top-1 flips, grows 3.7× with K); **promote every 256: 6.3e-6** (E2). **Strix: F16-acc is not faster (1.00–1.01×)** and fails (1.6e-3, 65.8% of rows > 1e-3; Q4_0 max 0.106) (E11, E12). Arc: no F16 path is faster (0.60–0.68×) | **3060: yes, with promotion** (fused, #1132). **Strix, Arc: no** — F32 accumulation |
| 1. Integer dot products accumulate int32 | CPU W8A8/W4A8 KL 1–2e-4 at per-32 scales (E4); CUDA W2A8 5.1e-5, better than F16-acc (E2); Vulkan MMVQ 1–3e-4 vs F32-in, 1.3–1.7× (Arc), 1.6× (Strix Q4_0); Arc MMQ prefill 34× (E12) | confirmed; per-32 activation scales preferred over per-256; Strix Q8_0 prefill is the F32-acc coopmat (#1150, E12b) |
| 1. Stored F32 partials (split-K, split-KV) need sign-off | F16 normalised split-KV O partials indistinguishable from F32 at model level: CPU (E18), CUDA (§4, #1922), Vulkan (E21) | **CPU: F16** (#1927); **CUDA: F16** (#1922); **Vulkan v2: F16** (#1926); *m*/*ℓ* F32 everywhere; split-K slabs open → #1144 |
| (not a rule; a kernel extra) Q hi/lo split in Vulkan GQA prefill | dropping it: KL ≤ 1.5e-7 median, 1.67× attention, 1.46× a 128k tile (E9) | turn off by default → #1148 (user sign-off) |
| 1. Model-declared FP32 state is evidence, not exemption | engines unanimous `[lit]`; no dotLLM measurement | open → #1144 |
| 2. Kernels read quantized blocks directly | int8 tiers beat dequant tiers on every CPU (E1); W2A8 MMQ more accurate than dequant + F16 GEMM (E2); LM head packed: 2,425 → 170 MiB, PPL +0.03% (#1099); kvq prefill without the F16 scratch (#1094) | confirmed; remaining expansions in §7 |
| 2. Expansion fallbacks bounded, admitted, logged, with byte cost | LM-head tiles bounded and admitted (#1099); MTP short-history tier bounded at 256 rows (#1095) | in place for those paths; others open (§7) |
| 3. Disk ↔ device transfers go direct | outside this study | not measured |

---

## 7. Violation inventory (rule 1 FP32 stores, rule 2 expansions)

Models: **L1B** Llama-3.2-1B, **L8B** Llama-3.1-8B, **B2** Bonsai-2 27B. "Fixed on dev" means merged into `dev`; the PR
to `main` may still be open. Sources: the draft sweep (`.docs/precision/SURVEY.md` §3), the #1104 comment on #1107, and
PRs #1103, #1122, #1125, #1126.

| id | backend | location | cost | status | issue |
|---|---|---|---|---|---|
| C1 | CPU | `SimpleKvCache` F32 (default KV, draft KV) | L8B 256 KiB/token (32 GiB @128k) | open; target q8_0 + int8 QKᵀ | #978, #1120, #1133 |
| C2 | CPU | all activations F32 | L8B 256 KiB/token of capacity | open | #1138 |
| C3 | CPU | logits for all positions + output copy | L8B 501 KiB/token each (≈2 GiB @2048) | **state buffer fixed for `TransformerModel`** (#1137 PR): sized to the rows the head computes; Llama-3.2-1B Q8_0, 2071-token prompt: peak private commit 2,911 -> 904 MiB, RSS unchanged (last-row prefill never touched the pages), text identical. **#1485 closes the CPU hybrids:** Qwen3HybridDense / Qwen3MoeHybrid / NemotronH no longer own a state logits buffer at all (the head GEMM writes straight into the caller-owned result; no `rows·V·4` copy), and now honour `lastTokenLogitsOnly` (head, final norm and Hadamard rotation run on the last row only; MTP capture still sees every row; perplexity paths pass no hint so keep all rows). Lfm2 already sized its scratch to the head rows; its result copy is gone too. 1900-token prompt, `dotllm run`, peak private commit before -> after (x2 runs): Tev1-4B Q4_K_M 4,881/4,883 -> 1,161/1,159 MiB; Nemotron-3-Nano-4B Q4_K_M 3,001 -> 1,031 MiB; Qwen3.6-35B-A3B Q4_K_M (928-token prompt) 3,978 -> 2,122 MiB; greedy text identical (the 35B run generated 0 tokens, so its identity is weak; bit-identity of the kept row is a unit test). **Vulkan V6L needs nothing:** the hybrid hosts already size logits to `headRows` (`EnsureMultiRowLogits`) and the main state holds one row. Still open: CUDA G3L (needs T5500) | #1137, #1485 |
| C4 | CPU | `PagedKvCache` F32 blocks + full-history staging | was: blocks L8B 256 KiB/token, staging @8k 64 MiB/seq; now F16 blocks 128 KiB/token (Q8_0 68 KiB), no staging on the attention path | fixed (#1268) | #1142 |
| C5 | CPU | `QuantizedKvCache` F32 recent window | L8B W=128: 32 MiB | open | #1142 |
| C6 | CPU | RoPE cos/sin `float[]`, twice | L8B @128k 64 MiB ×2 | open | #1142 |
| C7 | CPU | MTP KV and hidden F32 | 32 MiB @4096 positions | **KV fixed** (#1141): F16 default (16 MiB), q8_0 (8.5), q4_0 (4.5) when the trunk cache is quantized; hidden stays F32 (#1144); `DOTLLM_CPU_MTP_KV=f32` reference arm | #1141 |
| C8 | CPU | MLA KV, TurboQuant norms, MoE scatter F32 | per token | open | #1140 |
| C9 | CPU | recurrent state + snapshots F32 | O(1) per sequence (speculative verify: read-only scan + in-place replay of row inputs, no state copy at all, #1194) | sign-off pending | #1144 |
| C10 | CPU | chunk store entries (`--chunk-store-write`, `chunkcache build --offline`): F32 K and V rows per layer on disk, encoded through `SimpleKvCache` into managed `float[]` per layer (`ChunkEncoder`) | L8B 256 KiB/token on disk and in the encode (one 512-token chunk: 128 MiB); Qwen3-4B 288 KiB/token | **signed-off temporary exception** (James, 2026-11-20, #1912): the format predates the writer and the chunk key carries the dtype, so a new format is a new cache line, not a migration; target F16 then q8_0 in native memory | #1913 |
| C11 | CPU | blocked prefill attention: dense F32 K/V tile pack per worker | 256 KiB per worker at hd128, context-independent | **signed off** (James 2026-11-21, bounded F32 tile pack; follows cache dtype under #1107) | #1927 |
| C12 | CPU | split-KV decode partials (output F16, max/sum F32 scalars), per forward thread; plus the per-worker F32 working set (scores `[H][256]`, accumulators `[H][hd]`) in the shared tile holder | partials `ceil(visible/256) x H x (2 hd + 8)` B, grown geometrically: 248 KiB at 7.6K, about 1.1 MiB at 32K, about 4.3 MiB at 128K (32 heads, hd128), about 8.6 MB at 64 heads and 128K. Working set `2 x max(H x 256, H x hd) x 4` B per worker (64 KiB at H = 32, 512 KiB at H = 256), per-tile and context-independent (design-note option (b), not the context-sized E2b matrix). Freed by `CpuKernelScratch.Trim` (model dispose, pool teardown) or at thread exit | **signed off** (James 2026-11-21: F16 partials, F32 running max/sum); evidence E18. F16 saturates at 65,504: assumes V activations below that | #1927 |
| X1 | CPU | safetensors BF16 → F32 | L8B +16 GB; L1B +2.5 GB | open | #1143 (needs #1118) |
| X2 | CPU | MLA-MoE routed experts → F32 | ≈57 GB on V2-Lite | open | #1140 |
| X3 | CPU | MLA projections, shared / Granite-MoE experts → F32 | `Σ out·in·4` | open | #1140 |
| X4 | CPU | R4 repack: second same-width copy | L8B Q4_K_M +4.9 GB | **fixed**: R4 is a zero-copy view; same kernels on the mmap rows, bit-identical, same speed | #1156 (from #1143) |
| X5 | CPU | TurboQuant full-history F32 scratch | L8B @128k 1 GiB | **fixed for the MSE stage** (#1892: `TurboQuantInPlaceKvCache` reads codes + F16 norms in place); the QJL form (`tq*q`) stays on the scratch cache until #1894 | #1139, #1892 |
| X6 | CPU | dequant-rows prefill (Q4_0/Q4_1/Q5_1/IQ4_NL, BF16, F16, MXFP4, PQ2_0) | bounded `k·4` per worker | open (missing kernels) | #1119, #1118, #489 |
| X7 | CPU | quantized-KV tile dequant per head, allocated per call | `tile·hd·8` per head call | open | #970, #1120 |
| G1 | CUDA | F32 activation set for every model | L1B ≈587 MB @4096 | open | #1134 |
| G2 | CUDA | `DequantScratchF32` always allocated | L1B 67 MB; Qwen3-8B 201 MB | open | #1134 |
| G3 | CUDA | hybrid forward state F32 (activations, GDN, logits `rows·V·4`) | logits 970 MiB @1024 rows; +486 MiB per 512-row window | open | #1138 (activations), #1137 (logits) |
| G4 | CUDA | hybrid F32 K/V staging (tiers without flash/kvq) | B2 8 KiB/token | open | #1136 (siblings: #968) |
| G5 | CUDA | MTP head KV F32, doubled on growth | B2 16,392 B/token | **fixed on dev** (#1095, PR #1126): 1,156 B/token at q4_0 | #979 (duplicate) |
| G6 | CUDA | G3 attention F32 score matrix | 32 heads @4096 ≈3.2 GB | **gone for dense f16-KV prefills on hd64 / hd128 (group <= 8, 16+ rows)**: they run the fused `attention_flash_mma_prefill_kvq` F16 entry, F32 statistics in registers, no plane (#1923). Open for other shapes (G3 square / offset) | #1134, #1923 |
| G7 | CUDA | Nemotron-H KV F32; MLA latent / default MLA KV F32 | per token | open | #968 (Nemotron-H), #1140 (MLA) |
| G8 | CUDA | Gemma F32 KV round-trip + activation scratch | `2·kvLen·kvStride·4` | open | #1134 |
| G9 | CUDA | split-KV partials F32 | ≈0.8 MB | sign-off pending | #1144 |
| G10 | CUDA | recurrent state F32 | O(1) per sequence | sign-off pending | #1144 |
| G11 | CUDA | routed-expert (MoE) weights widened to a per-projection F16 scratch on prefill GEMMs (Q4_K/Q5_K/Q6_K/IQ4_XS experts) | one expert-bank widen per projection per layer; Qwen4-35B-A3B at 2048 rows | **fixed for MoE experts** (#2292): int8 MMQ reads the packed blocks in place (`moe_mmq_kquant.cu`, mma.sync with a dp4a fallback); widen stays only as the bounded fallback when one expert exceeds the MMQ scratch row cap (checked up front, `DOTLLM_CUDA_MOE_MMQ=0` forces it). pp2048 +10-13%, KL 0.0251 vs gate 0.0389 | #495, #2292 |
| GX1 | CUDA | prefill dequant → F16 scratch → cuBLAS | L1B 33.5 MB, 70B 470 MB + 2 B/weight traffic | hybrid PQ2_0 **fixed** (#1222: int8-mma W2A8 MMQ default on sm_80+); dense 2..8-row projections (verify / draft / short prefill) over Q2_K/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL **fixed** (#1316/#1375: rows4 `_c2..c8` dp4a GEMVs read the blocks in place; `DOTLLM_CUDA_KQUANT_SMALL_S_MAX=0` restores the scratch); dense `seqLen > 8` open | #1132 (hybrid PQ2_0), #1135 (dense) |
| GX2 | CUDA | LM head > 8 rows → whole-head F16 | B2 2.54 GB | **fixed on dev** (#1099, PR #1125): 2,425 → 170 MiB | — |
| GX2b | CUDA | multi-row LM head for non-PQ2_0 heads: tiled F16 dequant | ≤ max(layer scratch, 64 MiB) per tile | open (bounded, admitted) | #1136 |
| GX3 | CUDA | quantized-KV full-history F16 scratch | stride 1024 @32k: 128 MB | hybrid **fixed on dev** (#1094, PR #1103); dense `CudaQuantizedKvCache` fixed (#1850, read in place); TurboQuant dense fixed (#1892: `CudaTurboQuantInPlaceKvCache`, codes + F16 norms read in place); `tq*q` refused on CUDA (#1894) | #1139, #1892 |
| GX4 | CUDA | hybrid KV F16 dequant scratch, remaining tiers | B2 4 KiB/token | open | #1136 |
| GX5 | CUDA | load-time F16 copies (no GEMV kernel), embedding, dense LM head | Qwen3-8B embedding 1.16 GiB | open (gated) | #1135 |
| GX6 | CUDA | Gemma `ProjectF32` quant → F16 → F32 | `4·maxProj` | open | #1135 |
| M1–M3 | CUDA | MTP short-history (< 256 keys) dequant + F32 staging; non-mma F16 → F32 staging; F32 K/V projection scratch | bounded (256 rows; 4 KiB/row) | open (bounded) | #1136 |
| V1 | Vulkan | dense `VulkanKvCache` F32 default | L1B 64 → 32 KiB/token (K+V) at F16, KL ~5e-4; L3B 224 → 112 KiB, KL ≤ 2e-4 (E10b); Qwen3-4B Q4_K_M 288 → 144 KiB, KL median 4e-7, top-1 99.98% to 8K | **fixed** for Llama/Mistral/Qwen/Phi (#1151: F16 default, `DOTLLM_VK_KV=f32` baseline, speed unchanged, see docs/KV_CACHE.md); Gemma, MLA, sink and own-cache hosts open | #1151, #918 |
| V2 | Vulkan | hybrid KV F32 default | B2 128 KiB/token | **fixed on dev for B2** (#1102, PR #1122: F16 default, 64 KiB/token); q8_0 open | #1112 |
| V3 | Vulkan | inter-kernel activations F32 | `4·seqLen·(3H+2q+2kv+3I)` | open | #1138, #677 |
| V4 | Vulkan | MTP KV and hidden F32 | B2 8 → 4 KiB/token at F16, KL 3.4e-8 (E10b) | **KV fixed** (#1141): F16 via the trunk's convert kernel + `_kvf16` attention twins; Bonsai-2 greedy text identical, 159/192 drafts accepted both arms; q8_0 head follows once Vulkan has a quantized trunk cache; `DOTLLM_VULKAN_MTP_KV=f32` reference arm | #1141 |
| V5 | Vulkan | split-KV partials, split-K slabs F32 | 5.24 MB per split-K | split-K slabs: sign-off pending. Split-KV O partials **F16 in the v2 decode pass** (#1926, E21; James 2026-11-21, bench-confirmed 2026-11-24); *m*/*ℓ* F32 (8 KB live, 64 KB allocated) | #1144, #1926 |
| V5b | Vulkan | split-KV partial scratch still allocated at the F32 bound (shared with the per-query-head / v1 passes, which store F32) | `numHeads x 256 x 256 x 4` B = 8.4 MB at 32 heads, one buffer for all layers; v2 F16 uses ~0.66 MB of it | open: size an F16 buffer when v2 is the only consumer | #1926 |
| V6 | Vulkan | logits `rows·V·4`; recurrent state; MLA KV; Q8_1 `(d,s)` and KV scales F32 | various | open | #1137, #1144, #1140, #1146 |
| V7 | Vulkan | nemochonk split-router logits F32 between the scan and the selection dispatch (`_rlog`) | 2,048 B per decode token (512 experts x 4 B), one scratch for all layers; 1 MiB allocated at the 512-row chunk | **signed off** (James 2026-12-31, #2517): this one store only; bit-identical to the one-dispatch router, which F16 is not (E27). `DOTLLM_NEMOCHONK_VK_ROUTE_SPLIT=0` removes it | #2517 |
| VX1 | Vulkan | token embedding → F32 for every type but Q8_0 | Qwen3.8-27B 4.85 GiB vs 682 MiB (Q4_K); Bolt 2 GiB vs 544 MiB (Q8_0) | **fixed for Nemotron-H and qwen35 dense** (#1174: Q8_0 / Q4_K / Q6_K / PQ2_0 gathered packed); dense `VulkanWeights` K-quants and `VulkanQwen3MoeHybrid` open | #919 |
| VX2 | Vulkan | matrices outside `DeviceQuantTypeFor` → F32 | `m·k·4` | open | #921, #627 |
| VX3 | Vulkan | quantized-KV / TurboQuant F32 full-history scratch | `2·maxSeq·stride·4` | TurboQuant on the dense chain and Flint **fixed** (#1892, read in place); quantized-KV and hybrids open | #1139 (hybrid: #1112), #1892 |
| VX4 | Vulkan | IQ1/2/3 (+ fallback NVFP4) prefill F16 scratch | L3B 50.3 MB + 4 B/weight traffic | **fixed for the dense and Nemotron-H hosts** (#1677: IQ1_S / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S decode inside the 128x128 coopmat tile, scratch never allocated; IQ2_XXS #1069, NVFP4 #1064); hybrid hosts open (#1149) | #1146 (#1064, #1069, #1677) |
| VX5 | Vulkan | shared-expert / expert-bank F32 fallbacks; legacy MLA F32 | up to ≈265 GB if they fall through | open | #1140 |
| F374 | Vulkan | 16-bit storage / `shaderFloat16` / `shaderInt8` never enabled | — | **fixed on dev** (972d5c53, PR #1122) | #374 |
| Q1 | Vulkan qwen4exp | shared experts widened to F16 | +0.34 GiB | open | #1145 |
| Q2 | Vulkan qwen4exp | router BF16 → F32 | +0.117 GiB | **fixed (#2239)**: BF16 is the default on every device when the router is exactly BF16 (lossless; the Qwen4-35B GGUF is), read in place; Q8_0 is an opt-in (`DOTLLM_MOE_ROUTER=q8_0`, flips ~4% of expert sets), F32 an A/B toggle (section 7a) | #1145, #2239 |
| Q3 | Vulkan qwen4exp | PLE BF16 → F32 device + host copy | +0.061 GiB device, +0.122 GiB host | open | #1145 |
| Q4 | Vulkan qwen4exp | `hc_*_inject` BF16 → F32 | +7.5 MiB | open | #1145 |
| Q5 | Vulkan qwen4exp | QSA KV F32 default; indexer keys F32 | K/V: **fixed by #2239 P1** (F16 default, Qwen4-35B 40 → 20 KiB/token; `q8_0` opt-in 11.25 KiB, #2254); indexer keys still F32; **TurboQuant (#2299 F1)**: `--cache-type-k/-v tq4` stores 5,200 B/token (tq8 10,320; q8_0 on this host 11,520), codes + F16 norms read in place; **decision (James, 2026-12-18, #2299): tq8 is the default on Vulkan** (0.52x the F16 bytes incl. the 640 B/token indexer; KL 0.0252 / 0.0197 vs F16 0.0229 / 0.0192, gate 0.0389; decode and pp512 within noise to 32K), F16 stays one flag away (`--cache-type f16`, `DOTLLM_VK_QWEN4EXP_KV=f16`); tq4 is gated (0.0287 / 0.0270) but opt-in | QSA-layer K/V done; indexer keys and the MTP head's own K/V (Q9) open | #1145, #2239, #2254 |
| QC1 | CUDA qwen4exp | QSA K/V stored F16 (#2180); the rule-1 evaluation of q8_0 below F16 was open | Qwen4-35B-A3B: 20,480 B/token at F16, **10,880 B/token at Q8_0** (-46.9 %; 34-byte ggml blocks, F16 scale) | **evaluated (#2254)**: Q8_0 K/V is an opt-in (`DOTLLM_CUDA_QWEN4EXP_KV=q8_0`), read in place (no expansion); **TurboQuant (#2299 F1)**: `--cache-type-k/-v tq4|tq8` stores 5,200 / 10,320 B/token (F16 20,480), codes + F16 norms read in place by `q4e_qsa_attention_tq`, no expansion; opt-in, quality not yet gated (measurement is M1); **decision: F16 stays the default on CUDA** (the Vulkan default became tq8, #2299, 2026-12-18; CUDA to be re-measured on the RTX 3060 first); q8_0 is opt-in for long context on 12 GB cards. Measured (RTX 3060, real Qwen4-35B-A3B, one process): mean KL vs the llama.cpp CPU oracle f16 0.0229 / 0.0187 (wiki-c256 / 8K), q8_0 0.0257 / 0.0185 (gate 0.0389); pp512 about 0.8x, decode neutral; table in docs/CUDA.md | #2254 |
| Q6 | Vulkan qwen4exp | activation scratch F32 @1024 planned rows | 3,753 MiB | open | #1138 |
| Q7 | Vulkan qwen4exp | MTP head routed bank re-quantised Q8_0 → Q4_K/Q5_1 | smaller than file (lossy, not an expansion) | noted only | — |
| Q8 | Vulkan qwen4exp | host-embedding stage `_embStageAbsorb` (#2239 V3b): the second host-visible F32 staging buffer for an MTP absorb recorded into the same submission as its forward (the first, `_embStage`, serves the forward). Rows are dequantised from the mmap'd table on the host and copied into `HiddenState`; storage is F32 because the hidden state is | `rows x hidden x 4` B, allocated at max(that, 1 MiB) and regrown to the largest absorb (a few MiB at most; one extra buffer beside `_embStage`) | open; staging scratch, not a resident table; same fate as `_embStage` under #1138 | #1138 |
| Q9 | Vulkan qwen4exp | MTP head's own K/V cache was F32 (`Q4CreateKvCache` defaulted to F32, so #2239 P1's F16 default did not reach the head) | 1 attention layer x 2 x 2 KV heads x 256 x 4 B = 4 KiB/token at F32 | **fixed by #2299 (D6)**: the head cache is F16 by default (2 KiB/token, half; relL2 1.8e-5 vs the F32 head on the fixture, `VulkanQwen4ExpTqTests.MtpHead_DefaultsToF16Kv_AndTracksTheF32Head`) and TurboQuant when the trunk runs TurboQuant (the head attends its codes in place through the narrow-KV kernel twins). F32 stays reachable only as an explicit baseline arm (`DOTLLM_VK_Q4E_MTP_KV=f32`). **Real head (Qwen4-35B-A3B UD-Q4_K_M + `mtp-Qwen4-35B-A3B-Q8_0`, hd256, Strix, same-session interleaved, greedy, 2 prompts x 3 reps x 384 tok):** acceptance F16 0.64-0.72 (mean 0.67) vs F32 0.60-0.80 (mean 0.70); decode 56.2-61.0 (58.5) vs 56.6-61.7 (59.5) tok/s, ranges overlap, paired differences about 1.5 sigma and 1 sigma. Draft logits at hd256 (5 prefixes x 3 steps): top-1 30/30 identical, relL2 0.014-0.13, KL(F32 \|\| F16) mean 7.5e-3, worst 3.4e-2 (F32 vs F32 control exactly 0; the same with flash / coopmat / split-decode disabled, so it is F16 storage rounding, not the narrow kernels) `VulkanQwen4ExpRealHeadKvTests` | #1107, #2239, #2299 |
| H1 | Vulkan hybrid | IQ4_NL / K-quant prefill on scalar F32 GEMMs (not an expansion; the missing MMQ/coopmat path) | Tev1 63 tok/s Strix, 3.7 tok/s Arc | hybrid-dense host now selects from the dense host's table (`VulkanDensePrefillGemmPolicy`): dp4a MMQ on Q8_1 rows for IQ4_NL and for K-quants below the coopmat crossover / without coopmat; weights stay packed | #1149 |
| L2 | Vulkan LFM2 MoE | F32 KV (`VulkanNemotronHKvCache` F32 path) | per token | open; not measured | #1151 |

**Vulkan embedding encoders (added after this study, compliant with rules 1 and 2).** `VulkanBertEncoderModel` / `VulkanGemmaEmbeddingModel` read F16, Q8_0 and F32 weights in place (no expansion, #1473), store every activation as F16 with F32 accumulators in registers (#1474; the first version of #741 held F32 scratch, halved since), and keep EmbeddingGemma's residual stream in BF16 because it reaches |x| ~ 1.3e5-1.6e5 in layers 22-23 (above the F16 ceiling of 65,504; the forward throws on a non-finite post-norm input rather than return garbage). Evidence and parity gates: [EMBEDDINGS.md](EMBEDDINGS.md) section 5.

New issues filed by this study: #1134–#1146 (inventory), #1148–#1151 (Vulkan arm). Earlier study follow-ups: #1117–#1120
(CPU), #1132, #1133 (CUDA).

| issue | Vulkan-arm follow-up |
|---|---|
| #1148 | Drop the Q hi/lo split in the GQA coopmat prefill by default (KL at the noise floor, 1.46× a 128k tile; needs user sign-off) |
| #1149 | Hybrid host: IQ4_NL / K-quant prefill on scalar F32 GEMMs; use MMQ / coopmat |
| #1150 | Strix Q8_0 dense prefill: dp4a MMQ default is 1.10–1.25× slower than the F32-acc coopmat; **F32 reference arm built (E12b), coopmat is the dense-host default on AMD wave64 devices** (`DOTLLM_VULKAN_Q8_0_PREFILL=mmq` reverts) |
| #1151 | F16 KV for the dense Vulkan host (F32 today) |

---


### 7a. MoE router (`ffn_gate_inp`), #2239

The router is a small matrix (Qwen4-35B: 256 x 2048, 2 MiB F32 per layer) read at every MoE layer of every token. **The default is BF16 on CPU, CUDA and Vulkan, applied only when it is lossless**: the Qwen4-35B-A3B GGUF declares the router F32, but 100% of its values are exactly BF16 (the low 16 bits of every word are zero, checked on every layer), so the BF16 copy is the checkpoint's own information at 1 MiB per layer (40 MiB per decoded token across 40 layers instead of 80). A router that would round (some low bit set) keeps F32 and is reported, never silently rounded: narrowing it needs an explicit opt-in or a sign-off. The format is chosen in one place (`MoeRouterNarrowing.Resolve`) so the three devices cannot disagree; the weights are read in place (no wider copy exists on any device) and every kernel takes **F32 activations and accumulates in F32 at every row count**.

`DOTLLM_MOE_ROUTER` (legacy `DOTLLM_VK_MOE_ROUTER`): unset = BF16 when lossless else F32; `f32` forces F32 (A/B); `bf16` / `f16` force that format by rounding (diagnostic); `q8_0` opts in to the Q8_0 router (needs `hidden % 32 == 0`). Hosts opted in: Qwen3.5/3.6 MoE hybrid, LFM2-MoE, qwen4exp (+ MTP heads) on all three devices, and the CPU-placed layers of the Vulkan hybrid. Generic MoE hosts (Mixtral, Qwen3-MoE, gpt-oss, OLMoE, DeepSeek, Nemotron-H) stay F32; Edge0 already stores its router BF16.

| device | storage (default) | kernel | notes |
|---|---|---|---|
| CPU | BF16 host copy built once per layer (`MoeLayerWeights.GateBf16`, 64-byte aligned, 2 bytes/element) | `MatMul.GemmBf16` (weights widened in registers, F32 accumulate) | the host F32 router stays as the mmap view / array it already was (not duplicated) |
| CUDA | BF16 device buffer (`CudaMoeLayerWeights.RouterQuantType = BF16`) | `moe_router_bf16_f32in`, one launch for all tokens (`blockIdx.y` = token) | no F32 device copy; build-verified here under ZLUDA, RTX 3060 filter in the PR |
| Vulkan | BF16 device buffer (`UploadRouter`, 1.0 MiB per layer) | 1 row `MatMulBf16` GEMV, 2..8 (16 wide) `MatMulBf16Multi`, above that `matmul_bf16_tiled64` (64 x 32 register-blocked tile, the BF16 twin of the F32 router GEMM) | the first BF16 prefill GEMM was the 16 x 16 tile and cost +14% on pp512; the 64 x 32 tile restores parity |

**Real-model measurements, Qwen4-35B-A3B UD-Q4_K_M, wiki-c256 (2026-12-13, Strix Radeon 8060S / Zen 5):**

Vulkan KL vs the llama.cpp CPU oracle (gate 0.0389), one process per arm (`DOTLLM_MOE_ROUTER`):

| arm | c256 | 8K | pp512 geometry | decode rows 1 / 3 / 5 | top-8 sets changed on identical router input, 64-row prefill / 1-row decode | router bytes per token |
|---|---|---|---|---|---|---|
| F32 | 0.02288 | 0.01911 | 0.01911 | 0.0206 / 0.0204 / 0.0206 | reference | 80 MiB |
| **BF16 (default)** | 0.02288 | 0.01911 | 0.01923 | 0.0227 / 0.0191 / 0.0197 | **0 / 0** (30,720 + 10,240 sites) | 40 MiB |
| F16 | 0.02408 | 0.01947 | 0.01947 | 0.0240 / 0.0213 / 0.0198 | 0.07% / 0 | 40 MiB |
| Q8_0 (opt-in) | 0.02632 | 0.01850 | 0.01850 | 0.0212 / 0.0196 / 0.0205 | 3.6% / 4.2% (every change at a k/(k+1) gap below 0.032) | 21.3 MiB |

Decode-row differences of about 0.002 between arms are accumulation-order noise digitised by the Q8 activations, not routing. CPU: same-input top-8 sets changed **0 of 10,240** (layer, token) sites, router logits agree to 4e-6 relative; whole-forward KL BF16 0.02178 vs F32 0.02216 (top-1 92.6% vs 93.4%). A whole-forward expert-set comparison flips 26.3% of sets on the CPU **for a lossless format**: the CPU quantises activations to Q8 in every matmul, so a 1e-7 reduction-order difference at layer 0 is digitised into different values downstream. That figure measures drift, not the router format, and is why the earlier "76.6% identical" CPU number for Q8_0 could not be compared with the Vulkan same-input flip rates; the same-input measurement is the one that isolates the format. A mutant that rounds the BF16 router to 2 mantissa bits flips 30.3% of the same-input sets on the same data (killed).

Speed (Vulkan, in-process interleaved A/B on the warm real model, order reversed every pass, `Qwen4Exp35BRouterSpeedAbTests`, 25 reps, min / median ms for one 512-row forward): F32 415 / 649, BF16 418 / 652 (parity; Q8_0 413 / 640, F16 420 / 655). Before the tiled-64 BF16 GEMM, BF16 was 458 / 494 against F32 400 / 420 (+14%). 1-row decode: all formats within 1 ms of 52-55 ms. Process-per-arm `dotllm bench` runs show decode within the 40% UMA spread for every arm.

Mutants (committed before mutating): CPU `ToBf16` truncating instead of rounding (killed by `ToBf16_RoundsToNearestEven_NotTruncation`; invisible to exact data, which is why that test uses inexact inputs); CPU BF16 copy built F32-wide (4 bytes/element) killed by `ResidentBytes_AreTwoPerElement...` and the Route test; exactness check removed (killed by the resolver and resident-bytes tests); router skipped (killed); CUDA kernel mutants (truncated mantissa 4.9e-2, dropped sign 1.4-1.7 vs 9e-8 for the real kernel, ZLUDA); CPU real-model 2-mantissa-bit router (30.3% flips). Cross-device: CUDA vs CPU hybrid parity 23/23 default and 17/17 under `DOTLLM_MOE_ROUTER=bf16` (ZLUDA); the RTX 3060 filter is in the PR body.

## 8. Not measured

| item | why it matters | issue |
|---|---|---|
| F16/BF16 stored activations (all backends); residual-stream max |x| per model | rule 1 for the largest per-token store after KV | #1138 |
| Recurrent state at 16 bits over ≥ 8k-token decodes; 16-bit snapshots | the one store that feeds back into itself (dense `qwen35` verify rows no longer store states at all, #1194: a 16-bit snapshot would break greedy identity, row inputs + replay do not) | #1144 |
| Split-K slabs in F16 (split-KV O partials: measured, E18 / E21) | small bytes, needs sign-off either way | #1144 |
| F16 RoPE tables at ≥ 32k | CPU table bytes | #1142 |
| Vulkan F16 accumulation promoted every 256 K | the AMD Windows driver crashes compiling it; moot on Strix (F16-acc no faster) | — |
| Vulkan hybrid KV in q8_0 / K8V4 / q4_0 | Strix/Arc long-context KV choice | #1112 |
| Vulkan iu8 WMMA prefill vs f16 WMMA (bytes only on RDNA 3.5) | Strix Q8_0 prefill choice: the dense int8-coopmat (cm1) Q8_0 kernel exists but is opt-in and was not re-measured against the F32-acc coopmat | #1150 (remainder), #1226 |
| ~~Vulkan path accuracy against an F32-weight reference~~ measured (E12b): on real Llama-3.2-1B / LFM3-1.7B Q8_0 tensors the F32-acc coopmat is 4–8× closer to the F64 reference than the dp4a MMQ; the F16-accumulate control is rejected | — | #1150 |
| Same F32-reference check for Q4_K / Q5_K / Q6_K dense prefill (MMQ below 128 rows, coopmat above) | the #1150 recipe (`VulkanQ8_0PrefillF32ReferenceTests`) applies unchanged; not run | #1150 (criterion 3) |
| LFM2 MoE Vulkan F32 KV narrowed to F16 | not on Strix | #1151 |
| ~~Fused int8-mma / promoted-F16 PQ2_0 GEMM speed (and the dp4a vs mma rate)~~ measured (#1222): Bonsai-2 pp512 157 → ~600 tok/s on the 3060 (fork 590); PPL 10.6182 vs 10.6179 (dequant + cuBLAS) | — | #1132 |
| CUDA KV formats on a Llama-class model (CPU covered Llama) | KV policy beyond Bonsai | #1133 |
| q4_0 K failure cross-checked against llama.cpp `-ctk q4_0` | rules out a dotLLM nibble-order bug | #1120 |
| Q8_K activations on massive-activation models (Qwen, Gemma) | per-256 scale outliers (E4) | #1138 |
| Real (non-simulated) CPU F16 KV store speed | E5 simulates F16 by rounding | #978 |
| `VDPBF16PS` / 512-bit VNNI on Zen 5 | preview runtime only (`dev-dotnet11`) | #1118 (mainstream kernel) |
| RTX 3060 HFMA2 rate | no kernel depends on it | — |
| Weight-format quality (CPU Q4_0/Q4_K_M were requantized from Q8_0) | activation comparisons are unaffected | — |
| FP8 / MXFP4 compute | no FP8 hardware on any target device; FP8 storage offers nothing over q8_0 | — |
| Disk ↔ device transfer paths (rule 3) | outside this study | — |

**Sign-off 2026-11-25 (James, #1984, CUDA Olala):** the MoE router's per-token routing weights (top-6 renormalised sigmoid scores, 6 x F32 = 24 B per token) are stored as F32 between the fused router kernel and the expert-down kernel. Near-tied experts (margins ~1e-5) must not see BF16 rounding. Scope: that one buffer on CUDA Olala; all other inter-kernel activations stay BF16.

**CUDA Olala LoRA (#1984, no new sign-off needed):** the delta kernels read and write the stored BF16 activation in place (no F32 widening, no new F32 storage); the router delta joins the F32 logit inside the fused router kernel (the only extra input is `tmp[tokens, rank]`); the stage-1 `tmp` is BF16 by default (`DOTLLM_LORA_TMP=f32` opts into F32); F16 factors are read in registers with F32 accumulation. The routing weights remain the only F32 inter-kernel activation. See `docs/OLALA.md` section 10.
