# dotLLM vs llama.cpp — consolidated comparisons

One page for every published dotLLM-vs-llama.cpp figure, per model and backend. **Except for the LFM3 sections (2.10, 4.3),
which were measured for the PRs they cite, nothing here was re-measured for this page**: every other number is copied from the document or PR named in its "Source" column, together with that source's hardware,
build hash and method. Where a source quotes a range, the range is kept (the boxes are shared and llama.cpp's Vulkan
prefill is noisy; see [Caveats](#caveats)). Ratios are `dotLLM / llama.cpp`, so **> 1 means dotLLM is faster**.

Last consolidated against `dev` at `59e77ae2` (2026-11-01). Figures older than that are dated in their row. Items that
could not be sourced, or that predate large changes, are listed under [Needs re-measure](#needs-re-measure).

Refreshed 2026-11-02 (Flint smoke, pruned Qwen3.8-Flash-Next Coder, Flash-Next UD-IQ4_XS, tiled dense prefill; sections 2.2 and 2.6-2.9): those figures were measured on Strix Halo Vulkan that week against llama.cpp upstream master `dde879bc` (Vulkan) unless stated, on a noisy box, so only ranges are quoted.

Refreshed 2026-11-09 ([section 2.11](#211-bench-round-2026-11-09-twil-8b-lfm3-pr-replays), [4.4](#44-twil-8b-q4_k_m-cpu-thread-sweep)): TwIL-8B Vulkan and CPU, LFM3-1.7B deep prefill after #1687, and replays of the throughput claims of #1687 / #1688 / #1693 / #1694 / #1717, all against dotLLM `dev` `157dc8ee` and llama.cpp `74ade5274` (TwIL) / `dde879bc` (LFM3), interleaved, ranges over 2-3 rounds. The box was **not idle** in that window (persistent ~16-22 % CPU baseline from two spinning `sshd` sessions, `dwm` and Docker, plus intermittent build/test bursts from other sessions); each block was gated and re-run on bursts and its contention is recorded in its raw log, which is kept locally (not in the repo).

How to read the build columns: `0ae0e1976` = llama.cpp master (Vulkan `llama-server` / `llama-bench`), `b11739` =
llama.cpp CPU (Bolt), `b9016` = llama.cpp CPU `llama-server --embeddings`, `b9041` = llama.cpp CPU/CUDA of the May-2026
baseline, `b87ca7225` = the PrismML llama.cpp fork (CUDA; the only llama.cpp that loads PQ2_0).

**Prompt source (#2348).** `llama-bench` prefills random token ids (`rand() % n_vocab`, unseeded); `dotllm bench` by default tiles a short seed text (about ten distinct tokens, or the text in `DOTLLM_BENCH_SEED_FILE`). On a MoE model the tiled prompt collapses expert routing, so its prefill looks faster than on real or random input (Qwen4-35B-A3B, #2292: 176 tok/s tiled against about 114 tok/s with pseudo-random ids). **Every MoE prefill figure on this page (Flint, Qwen3.x/Qwen4 MoE, LFM2-MoE, Nemotron Bolt) was taken before `--random-ids` existed, so unless its source says otherwise it used the tiled prompt and is not like for like**; dense-model prefill is not affected. New MoE prefill figures should be measured with `dotllm bench --random-ids -n ...`, which reproduces llama-bench's ids on Windows (BOS first, then the C runtime's `rand()` stream from seed 1 through warm-up and reps; see [CLI.md](CLI.md)), and should say which source they used.

## 1. Summary

| Model / quant | Backend, hardware | Workload | dotLLM vs llama.cpp | Section |
|---|---|---|---|---|
| Qwen3.8-27B Q4_K_M | Vulkan, Strix Halo 8060S | plain decode | 0.97 (0.93-1.02) | [2.1](#21-qwen38-27b-q4_k_m-vulkan-strix-halo-8060s) |
| Qwen3.8-27B Q4_K_M + MTP head | Vulkan, Strix Halo | MTP K=2 / 3 / 4 | 1.00 / **1.14** / **1.20** | [2.1](#21-qwen38-27b-q4_k_m-vulkan-strix-halo-8060s) |
| Qwen3.8-27B Q4_K_M + DFlash2 | Vulkan, Strix Halo | DFlash K=3 | 1.03 (1.01-1.06) | [2.1](#21-qwen38-27b-q4_k_m-vulkan-strix-halo-8060s) |
| Recursive Flint Q4_1 (39.8B MoE) | Vulkan, Strix Halo | pp512 / decode @0.5K..32K | ~1.0-1.3 / 1.10-1.26 .. 1.06-1.15 | [2.2](#22-recursive-flint-q4_1-vulkan-strix-halo) |
| Recursive Flint Q4_1 | Vulkan, Strix Halo, smoke (2026-11) | pp512 / tg64 / 128K tg64 | no llama.cpp comparison (dotLLM only) | [2.2](#22-recursive-flint-q4_1-vulkan-strix-halo) |
| Qwen3.8-Flash-Next pruned Coder (IQ1_M dir, 58.4 GB) | Vulkan, Strix Halo | pp512 / pp2048 / tg64 / MTP K=4 | 1.14 / 1.14 / ~0.93-1.02 / 1.38-1.53x own plain (no llama.cpp MTP) | [2.7](#27-qwen38-flash-next-pruned-coder-vulkan-strix-halo) |
| Qwen3.8-Flash-Next UD-IQ4_XS | Vulkan, Strix Halo | pp512 / pp2048 / pp8192 / decode | 0.62-0.80 / ~0.88 / ~0.98 / 0.84-1.10 | [2.8](#28-qwen38-flash-next-ud-iq4_xs-vulkan-strix-halo) |
| Dense Qwen3-4B Q4_K_M (tiled GQA prefill, #1553) | Vulkan, Strix Halo | dotLLM pp512 / pp2048 vs llama.cpp -fa 1 -ub 1024 | ~1.2-1.4 / ~1.2-1.4 (derived from ranges, see 2.9) | [2.9](#29-dense-vulkan-prefill-after-pr-1553-tiled-gqa-flash) |
| Recursive Flint Q4_1 | CUDA, RTX 3060 12 GB, `--n-cpu-moe` | pp512 / tg64 | 1.00-1.05 / 0.9-1.1 (parity) | [3.1](#31-recursive-flint-q4_1-on-an-rtx-3060-12-gb-cuda-moe-offload) |
| Ternary Bonsai-2 27B PQ2_0 | CUDA, RTX 3060 | pp512 / tg128 / MTP K=3 | 1.01-1.02 / 1.05-1.06 / 1.11-1.15 (vs PrismML fork) | [3.2](#32-ternary-bonsai-2-27b-pq2_0-cuda-rtx-3060) |
| Muse Glimmer 1.5 30B INT4 Q4_K, split 39 GPU + 13 CPU layers | CUDA split host vs llama.cpp **Vulkan** `-ngl 39`, RTX 3060 12 GB + Core Ultra 7 155H, 2027-01-01 | pp512 / tg64 | 0.22 / 0.69 (one round; **not like-for-like**: llama.cpp offloads host-resident matmuls at batch >= 32 and `-ngl 39` is 38 layers + head, see 3.3) | [3.3](#33-muse-glimmer-15-30b-int4-q4_k-on-an-rtx-3060-12-gb-cuda-split-host) |
| Nemotron 3.5 Bolt 74B-A9B (AtomicChat quants) | CPU, Core Ultra 7 155H | pp512 / tg128 | 0.22-0.41 / 0.37-1.02 | [4.1](#41-nemotron-35-bolt-74b-a9b-cpu) |
| Nemotron 3.5 Bolt 24GB + LiLiCorr | Vulkan, Strix Halo | plain / speculative | 1.02-1.04 / 0.74-0.78 | [2.3](#23-nemotron-35-bolt-24gb-vulkan-strix-halo) |
| Qwen3.6-35B-A3B UD-Q4_K_M | Vulkan, Strix Halo | plain / MTP K=2..4 (opt-in) | 0.88 / 0.62-0.85 (superseded, see 2.4) | [2.4](#24-qwen36-35b-a3b-vulkan-strix-halo) |
| Muse Glimmer 1.5 30B INT4 Q4_K, Devstral-24B Q4_K_M, Llama-3.1-8B Q4_K_M (2026-12-19, llama.cpp `79513e8`) | Vulkan, Strix Halo 8060S | pp512, defaults / with opt-in `DOTLLM_VK_Q4_K_PREFILL_Q8_1=1` (medians) | 0.65 / 0.86, 0.48 / 0.67, 0.64 / 0.77 (Llama: round 1 only) | PR #2436 |
| Qwen4-35B-A3B UD-Q4_K_M (qwen4exp) | Vulkan, Strix Halo 8060S, 2027-01-02, llama.cpp `bbc3aab` (interleaved with `c3e91d61`) | plain tg128 / tg64 @ 8K / @ 16K (F16 KV, probe) / default CLI path vs llama default / vs llama `draft-mtp` K=2 / pp512 | **1.00-1.06 (tie)** / **1.01-1.13** / **1.02-1.04** / **1.28-1.50** / about 1.04 (0.93-1.24 by prompt) / 0.83-1.07 (median 0.95); 1-8-row forwards tie or lead, 16 / 32-row forwards 1.08 / 1.28x llama.cpp's ms. Earlier, against `c3e91d61` (2026-12-30): tg64 @ 0 / 4K / 8K F16 1.06-1.15 / 1.09-1.29 / 1.08-1.17, tq8 1.04-1.15 / 1.10-1.29 / 1.13-1.22 | [2.13.1](#2131-re-baseline-against-llamacpp-bbc3aab-issue-2239-step-0-2027-01-02), [2.13](#213-qwen4-35b-a3b-ud-q4_k_m-decode-at-depth-vulkan-strix-halo) |
| Mistral 5 Nano 95B-A7B MXFP4-Q8_0 (`nemochonk`) | Vulkan, Strix Halo 8060S | pp512 / tg128 at depth 0 / 4K | 0.80-1.07 / **1.03-1.05** / 0.91-0.94 (2026-12-31; 16K ~0.79-0.86, noisy session). 2027-01-02 round 2 (2.12.13): pp512 0.70-0.97 (first block degraded), tg128 0.92-1.07, tg after 6K 1.07, 16K 1.04-1.06 (pp6144 is not like for like); `llama-server --parallel 4` 4 streams 61.4-65.0 against dotLLM serve 63.0-64.7 tok/s total (tie), 1 stream 1.09-1.11. 2027-01-01 (2.12.7, split indexer + four-wave MQA): 4K **1.05-1.13**, 16K 0.96-1.03 on unthrottled reps, 36K 0.74 with both engines throttled | [2.12](#212-mistral-5-nano-95b-a7b-mxfp4-q8_0-vulkan-strix-halo), [2.12.1](#2121-decode-2517), [2.12.3](#2123-logits-readback-host-overhead-2517-round-2), [2.12.7](#2127-decode-at-depth-split-indexer-four-wave-mqa-2517-round-5), [2.12.13](#21213-second-interleaved-round-against-llamacpp-bbc3aab-and-llama-server---parallel-4-2517-2571-needs-re-measure-item-20-2027-01-02) |
| Mistral 5 Nano 95B-A7B unsloth UD-Q4_K_XL (`nemochonk`, split) | Vulkan, Strix Halo 8060S | pp512 / tg128 (2026-12-31, 3 alternating rounds, noisy box) | 1.02-1.10 / 1.00-1.01 | [2.12.5](#2125-unsloth-ud-q4_k_xl-split-gguf-2525) |
| LFM3-1.7B Q8_0 | Vulkan, Strix Halo 8060S | pp512 / pp2048 / tg128 | 0.86 / 0.72 / 0.94-0.96 | [2.10](#210-liquid-ai-lfm3-17b-q8_0-vulkan-strix-halo) |
| LFM3-1.7B Q8_0 | Vulkan, Strix Halo | pp16384 / pp32768 / tg @32K | before #1572: **0.31 / 0.21 / 0.47**; after the sliding-window fix and #1666 (contended session, 2.10): ~0.5-0.63 / ~0.46-0.48 / ~1.1 | [2.10](#210-liquid-ai-lfm3-17b-q8_0-vulkan-strix-halo) |
| LFM3-1.7B Q8_0 | Vulkan, Strix Halo, **2026-11-09 re-measure after #1687** | pp16384 / pp32768 / tg64 @16K | **0.89 / 0.91 / 0.80** (supersedes the two rows above for the deep rows) | [2.11](#211-bench-round-2026-11-09-twil-8b-lfm3-pr-replays) |
| TwIL-8B Q4_K_M-balanced (Granite dense) | Vulkan, Strix Halo, 2026-11-09 | pp512 / pp4096 / pp16384 | **1.13 / 1.40 / 1.75** | [2.11](#211-bench-round-2026-11-09-twil-8b-lfm3-pr-replays) |
| TwIL-8B Q4_K_M-balanced | Vulkan, Strix Halo, 2026-11-09 | tg64 @ 0 / 4K / 16K / 32K | 0.87 / 0.71 / 0.51 / 0.41 | [2.11](#211-bench-round-2026-11-09-twil-8b-lfm3-pr-replays) |
| TwIL-8B Q4_K_M-balanced | CPU, Ryzen AI Max+ 395, 8-32 threads, 2026-11-09 | pp512 / tg64 | 0.45-0.58 / 0.47-0.87 (best tg at 24 threads; 32 threads collapses) | [4.4](#44-twil-8b-q4_k_m-cpu-thread-sweep) |
| LFM3-1.7B Q8_0 / Q4_K_M | CPU, Ryzen AI Max+ 395 (32 thr) | pp512 / tg128 | **0.41 / 0.87** (Q8_0), **0.28 / ~1.0** (Q4_K_M) | [4.3](#43-liquid-ai-lfm3-17b-cpu) |
| Llama-3.2-1B Q4_K_M / pure Q3_K | CPU | perplexity gap | +0.032 % / +0.093 % | [5](#5-quality-parity) |
| Embedding encoders (bge, MiniLM, nomic, ...) | CPU (32 thr) | docs/s | ~0.4-0.6 (indicative, derived) | [6](#6-embeddings) |

Reading the summary: on Strix Halo Vulkan the 27B dense model and Flint are at parity or ahead on everything except plain
1-row decode of the 27B (-3 %, the Q4_K / Q6_K / Q8_0 1-row GEMVs). dotLLM is behind on CPU prefill of the very large MoE
(Bolt) and on speculative decoding of the Nemotron-H MoE, and the embedding encoders have not been compared against
llama.cpp since their large speed-ups.

## 2. Strix Halo, Vulkan (AMD Ryzen AI Max+ 395, Radeon 8060S, gfx1151, UMA)

llama.cpp is always master `0ae0e1976` (Vulkan), run interleaved with dotLLM on the same box, same file, with the GPU lock
and the `cpu-bench` lock held (UMA decode swings by up to ~40 % with CPU bandwidth contention, so only same-session pairs
are comparable).

### 2.1 Qwen3.8-27B Q4_K_M, Vulkan, Strix Halo 8060S

Source: [SPECULATIVE.md](SPECULATIVE.md), "Re-measure vs llama.cpp after #1517 and #1520" (issue #1220, dotLLM `dev` at
`fc8fa0b0`). Files: `ggml-org` Qwen3.8-27B Q4_K_M + `mtp-Qwen3.8-27B-Q8_0.gguf` head, and DFlash2 Q4_K_M. 4 prompts x 128
greedy tokens, `DOTLLM_MTP_ADAPTIVE=0`, one process per run, llama.cpp `llama-server` (`cache_prompt=false`, `top_k 1`).
3 reps, pair order reversed in rep 2. The machine rebooted mid-sweep, so the rep spread is wider than in the earlier table.
Cells are the mean of the 4 prompts' tok/s; ranges are min..max over the 3 reps of that mean.

| arm | dotLLM tok/s | llama.cpp tok/s | dotLLM / llama.cpp (per-rep range) | peak private / GPU shared MiB: dotLLM | llama.cpp |
|---|---|---|---|---|---|
| plain | 8.97 (8.52-9.42) | 9.26 (8.88-9.65) | 0.97 (0.93-1.02) | 19,210 / 18,551 | 19,499 / 18,636 |
| MTP K=2 | 20.04 (19.69-20.39) | 20.18 (19.33-21.44) | 1.00 (0.92-1.04) | 19,693 / 19,004 | 23,707 / 22,150 |
| MTP K=3 | 24.55 (23.99-24.83) | 21.50 (20.17-22.88) | **1.14** (1.08-1.23) | 19,694 / 19,013 | 24,129 / 22,301 |
| MTP K=4 | 26.30 (24.00-29.25) | 21.89 (20.75-23.37) | **1.20** (1.16-1.25) | 19,700 / 19,018 | 24,280 / 22,462 |
| DFlash2 K=3 | 26.55 (24.55-28.91) | 25.83 (24.34-28.33) | 1.03 (1.01-1.06) | 20,374 / 19,684 | 22,336 / 21,036 |

- Absolute tok/s in this session are about 14 % lower for **both** engines than in the preceding (#1510) session (plain
  8.97 / 9.26 vs 10.44 / 10.73): compare the ratios, not the absolutes, across the two tables.
- How the ratios moved: before #1510 (MTP K=4 0.93, K=3 1.00, K=2 0.96, DFlash K=3 0.94, plain 0.97) -> after #1510
  (K=4 **1.14**, K=3 1.02, K=2 0.94, DFlash 0.95; K=4 27.65 vs 24.32 tok/s) -> after #1517 / #1520 (the row above).
  The lever was Q4_K multi-column GEMVs: 150 -> 190-204 GB/s at 2..16 columns ([SPECULATIVE.md](SPECULATIVE.md), #1511),
  then the Q5_K structure (#1515) and the Q4_K tables (#1516).
- Memory: dotLLM is 0.3-3.9 GiB lower in every arm (private bytes) (the llama.cpp MTP head also loads its own `token_embd` / `output`).
- Per prompt, MTP K=4 is 1.04 / 1.44 / 1.11 / 1.39. Prompts 0 and 2 degenerate into repetition (acceptance ~0.95+ for both
  engines); prompt 1 is the non-degenerate one. llama.cpp's own MTP varies run to run (K=4 20.8-23.4).
- Greedy identity: every dotLLM MTP / DFlash run equals dotLLM plain on the first 300 characters (60 / 60 including plain).
  llama.cpp's own text differs from dotLLM plain on some prompts.
- Remaining gap: plain 1-row decode only (0.96-0.99 per prompt). Open lever: the 1-row Q4_K / Q6_K / Q8_0 GEMVs (~205 GB/s)
  and the 248k-row Q6_K LM head (4.8 ms of ~105 ms). The follow-up profile is PR #1526 / issue #1525.

### 2.2 Recursive Flint Q4_1, Vulkan, Strix Halo

Source: [GPU.md](GPU.md), "Recursive Flint on the Strix 8060S (Vulkan, #1161)". Official Q4_1 file (39.8B MoE, 2.5B
active), chunk / ubatch 512, F16 KV with the #1176 sliding-window ring, `llama-bench -ngl 99 -fa 1`, interleaved, two
rounds, warm (the first round of each engine runs slower).

| | dotLLM before (#1200) | dotLLM (#1161) | llama.cpp `0ae0e1976` | ratio range (dotLLM min/llama max .. dotLLM max/llama min) |
|---|---|---|---|---|
| pp512 | 1,004-1,239 | **1,588-1,994** | 1,560-1,623 | 0.98-1.28 |
| pp8K | 981 | **1,455-1,768** | 1,304-1,385 | 1.05-1.36 |
| pp32K | 620 | **1,138-1,206** | 936-938 | 1.21-1.29 |
| decode @ 0.5K | 70-72 | **81-90** | 71.6-73.7 | 1.10-1.26 |
| decode @ 8K | 54 | **72-77** | 63.5-65.4 | 1.10-1.21 |
| decode @ 32K | 28.2 | **55.8-60.0** | 52.0-52.8 | 1.06-1.15 |
| device weights + scratch (MiB) | 25,001 | **23,828** | 23,611 model + 343 compute (+ 1,173 host) | |
| private working set (GiB) | 25.5-26.7 | 24.4-25.1 | 24.1 (`-lm mmap`) / 25.2 (`-lm none`) | |

- The pp512 lower bound overlaps llama.cpp's range: read prefill at 512 as "parity to ahead", and the long-context rows as
  clearly ahead.
- A separate llama.cpp run on the same file (GPU.md, "host import"): pp512 1,633-1,670, tg64 73.2-73.4.
- Accuracy at depth: per-row KL against the CPU model at 8K is 0.4-1 for every Vulkan variant, and llama.cpp CPU vs
  llama.cpp Vulkan shows the same profile (Q8_1 activation rounding amplifies a 1e-6 perturbation; [PRECISION.md](PRECISION.md) E14, #1218).
- **Later dotLLM-only smoke (2026-11, Vulkan, Strix Halo)**: pp512 1,967-1,988 tok/s, tg64 90.0-90.4 tok/s,
  128K-context tg64 31.8 tok/s, ~29 GiB peak process memory; the server and `--device auto` both work. Greedy parity
  against CPU diverges at a near-tie after 13 tokens (the #1218 behaviour). **No llama.cpp comparison exists for
  these figures** (likely unsupported or not tried; needs re-measure): the ratios above remain the #1161 `0ae0e1976` ones.
  See [Needs re-measure](#needs-re-measure).

### 2.3 Nemotron 3.5 Bolt 24GB, Vulkan, Strix Halo

Source: [SPECULATIVE.md](SPECULATIVE.md), "LiLiCorr drafter for Nemotron-3.5 Bolt" (issues #1237, #1359, #1365, #1368).
`NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF`, K = 7, 128 greedy tokens, medians of 3 interleaved reps, p0 = code
prompt (high acceptance), p1 = prose (3.3-3.75 tokens/round). llama.cpp `draft-dflash` + LiLiCorr, same file.

| Strix, Bolt 24GB | p0 tok/s | p1 tok/s | ratio p0 / p1 | peak private / GPU shared MiB |
|---|---|---|---|---|
| dotLLM plain | 30.66 | 30.36 | 1.04 / 1.02 | 21,853 / 21,180 |
| llama.cpp plain | 29.59 | 29.66 | | 21,865 / 21,359 |
| dotLLM + LiLiCorr (after #1365) | 44.27 | 23.00 | 0.74 / 0.78 | 22,894 / 22,178 |
| llama.cpp `draft-dflash` + LiLiCorr | 60.22 | 29.38 | | 24,970 / 24,068 |

dotLLM speculation beats its own plain decode on code (1.44x) but not on prose; llama.cpp wins both. The gap is the 8-row
verify (81 ms, 2.5x a decode step; the indexed routed experts barely share reads across 8 tokens) plus ~45 ms of host-side
LiLiCorr head per round. Memory is 2.0 GiB lower (private) / 1.8 GiB lower (GPU shared) than llama.cpp. The #1420 / #1459
small-row GEMV work came after this table (Nemotron-3-Nano-4B only) and was not re-compared; see
[Needs re-measure](#needs-re-measure).

### 2.4 Qwen3.6-35B-A3B, Vulkan, Strix Halo

Source: [SPECULATIVE.md](SPECULATIVE.md), "`qwen35moe` MTP head (issue #1188)". UD-Q4_K_M, 4 prompts x 128 tokens, MTP is
**opt-in** (`DOTLLM_VK_QWEN35MOE_MTP=1`) and was neither exact nor a clear win when measured. Superseded in part by later
MoE verify work (#1362, #1374); not re-compared.

| arm | dotLLM tok/s | llama.cpp tok/s | ratio |
|---|---|---|---|
| plain | 50.7 | 57.5 | 0.88 |
| MTP K=2 / 3 / 4 | 49.0 / 52.1 / 55.1 | 72.2 / 84.2 / 64.6 | 0.68 / 0.62 / 0.85 |

### 2.5 Models with no llama.cpp comparator on Strix

Bonsai-2 27B PQ2_0 (llama.cpp master cannot load PQ2_0), the qwen4exp family (the pinned llama.cpp `3cf0325` has no
qwen4exp MTP graph), and the Vulkan embedding encoders (no llama.cpp Vulkan embedding run exists). Their absolute numbers
are in [SPECULATIVE.md](SPECULATIVE.md), [GPU.md](GPU.md) and [EMBEDDINGS.md](EMBEDDINGS.md).

### 2.6 Notes on the 2026-11 refresh sections

Sections 2.7-2.9 are copied from the week's measurements (llama.cpp `dde879bc` Vulkan, `-fa 1 -ngl 99` unless stated,
Windows, shared noisy box; the same pp512 call drifted 278-545 tok/s within one session in 2.8). Treat every ratio as a
range, not a point.

### 2.7 Qwen3.8-Flash-Next pruned Coder, Vulkan, Strix Halo

`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`, IQ1_M directory: 256 of 512 experts kept, mixed tensor types
(IQ3_XXS / IQ4_NL / Q2_0 / IQ4_XS / Q4_K / Q6_K / BF16), 58.4 GB in two shards.

| workload | dotLLM | llama.cpp `dde879bc` | ratio (derived) |
|---|---|---|---|
| pp512 (tok/s) | 469 | 412 | 1.14 |
| pp2048 | 496 | 436 | 1.14 |
| ~8K prefill | 249-272 (p7900) | 340 +/- 101 (noisy) | not meaningful (ranges overlap) |
| tg64 (tok/s) | 21.7-23.2 | 22.7-23.3 | ~0.93-1.02 (parity) |
| MTP K=4 (tok/s) | 27.3 and 30.1 (1.38x and 1.53x over dotLLM plain; acceptance 78% / 83%) | no MTP for this arch | n/a |

- MTP needs the #1530 fix for the expert-count mismatch. Two prompts only.
- CPU: dotLLM oracle 1.8 tok/s plain, 3.9 with MTP, vs llama.cpp CPU 9.6-11.2 tok/s.
- CPU greedy vs llama.cpp over 24 tokens: 1 of 3 prompts identical, the others diverge at tokens ~3 and ~12. The
  F32-decoded control was **not run**, so the divergence is not attributed.
- Memory ~63 GB total (58.4 GB weights including a 28.8 GB mapped n-gram shard, plus 4.7 GB scratch). GPU heap was not measured.

### 2.8 Qwen3.8-Flash-Next UD-IQ4_XS, Vulkan, Strix Halo

Source: `docs/perf/QWEN4EXP_VULKAN_PREFILL_PROFILE.md`, section 11. Baseline against llama.cpp `dde879bc`.

| workload | dotLLM / llama.cpp |
|---|---|
| prefill pp512 | 0.62-0.80 (one warm outlier 1.2) |
| pp2048 | ~0.88 |
| pp8192 | ~0.98 |
| plain decode | 1.05-1.10 early in the session, 0.84 in a late drifted run |
| MTP K=3 | 1.13 (llama.cpp, one prompt) |
| MTP K=4 | ~1.34 (directional) |

The box drifted 278-545 tok/s for the same pp512 call, so the early/late split is partly contention; re-measure
interleaved before quoting.

### 2.9 Dense Vulkan prefill after PR #1553 (tiled GQA flash)

The tiled GQA flash kernel is now the ordinary prefill attention; `DOTLLM_VULKAN_ATTN_PREFILL=ref` restores the old path.
Qwen3-4B Q4_K_M, full prefill GPU time with 1024-row chunks:

| context | before | after |
|---|---|---|
| 1.9K tokens | 1.43 s | 0.90 s |
| 3.7K | 4.0 s | 2.0 s |
| 7.4K | 14.7 s | 4.7 s (3.1x) |
| 14.8K | ~71 s | 13.2 s |
| 33K | ~305 s | 67 s |

llama.cpp Vulkan `-fa 1 -ub 1024`, same model: pp512 1,650-1,815, pp2048 1,467-1,602, pp8192 1,086-1,202 tok/s; dotLLM at
7.4K is ~1,580 tok/s of GPU time (about 1.3-1.5x the llama.cpp pp8192 range; derived by this page, indicative). The
Summary ratio is likewise derived from the ranges (dotLLM pp512 2,240-2,357 and pp2048 1,939-2,090 below).

pp512 / pp2048 tok/s, new vs old:

| model | new pp512 / pp2048 | old pp512 / pp2048 |
|---|---|---|
| Qwen3-4B Q4_K_M | 2,240-2,357 / 1,939-2,090 | 1,893-2,019 / 1,170-1,239 |
| Llama-3.2-3B Q8_0 | 2,132-2,205 / 1,999-2,150 | 1,933-2,003 / 1,483-1,510 |
| Llama-3.2-1B Q8_0 | 5,701-6,063 / 5,583-6,091 | 5,235-5,368 / 4,383-4,513 |
| Qwen2.5-0.5B Q8_0 | 14,966-15,666 / 12,814-14,020 | 12,511-13,273 / 8,764-9,727 |

Not run: the hybrids (Qwen3.8-27B, Qwen3.6) take a separate hd256 path, so the section 2.1 figures are unaffected and
unrefreshed. llama.cpp was measured only for Qwen3-4B.

### 2.10 Liquid AI LFM3-1.7B Q8_0, Vulkan, Strix Halo 8060S

Source: PR #1573 / issue #1572 (measured 2026-11-03 for this section; dotLLM at `issue/1562-lfm3-vulkan` `6b836e51`). `LiquidAI/LFM3-1.7B-GGUF`
`LFM3-1.7B-Q8_0.gguf`; llama.cpp master build `dde879bc` `llama-bench` (Vulkan, defaults, `-r 3`; `-r 2` for the 16K/32K rows); dotLLM
`dotllm bench -d vulkan -n 64|128 -r 3` (`-r 2` deep). `Strix:GPU` and `cpu-bench` held, ollama idle, llama.cpp and dotLLM run back to back
in one session (not interleaved: the lock was held for the whole block). Ranges are stdev of the reps for llama.cpp (as `llama-bench` prints
them) and min-max for dotLLM. LFM3 is a conv + sliding-window (256) + global-attention hybrid, so context should be cheap here.

| test | dotLLM | llama.cpp | dotLLM / llama.cpp |
|---|---|---|---|
| pp512 | 4739-4757 | 5504 (+/- 114) | 0.86 |
| pp2048 | 3997-4047 | 5562 (+/- 51) | 0.72 |
| pp4096 | 3307-3323 | not measured | |
| pp16384 | 1421-1423 | 4533 (+/- 26) | 0.31 |
| pp32768 | 763-775 | 3719 (+/- 18) | 0.21 |
| tg128 @ 0 | 93.3-95.6 | 98.3-99.7 | 0.94-0.96 |
| tg64 @ 4K | 77.5-78.7 | 92.5 (+/- 1.3) | 0.84 |
| tg64 @ 16K | 55.5-57.2 | 89.8 (+/- 0.6) | 0.62 |
| tg64 @ 32K | 38.5-39.7 | 82.4 (+/- 0.3) | 0.47 |

- The 2026-11-03 table above is the unpatched baseline: sliding layers walked the whole KV there (fixed, see the update below). llama.cpp
  loses 16 % of its decode rate from 0 to 32K, dotLLM 59 %.
- dotLLM's `tg @ N` rows decode after an N-token prefill (`-p N`); llama.cpp's use `-d N` (prefill the depth, then decode). Same context.
- **Update 2026-11-07 (issue #1572, patched: windowed layers clip the single-row split-KV range and prefill on the GQA flash kernel, plus #1666 row-sliced long-prefill attention).** dotLLM at branch `issue/1572-lfm3-sliding-kvstart` (dev `3abab54f` + the #1572 patch), llama.cpp `dde879bc` (`llama-bench`, Vulkan, `-r 2`), same session, `Strix:GPU` held, one run after the other, **box contended** (about 78 % CPU from other users' python jobs for the whole block, so llama.cpp's own tg varies 81.8 +/- 4.6 at depth 0 against 98-100 on 2026-11-03 and its pp512 is 4622 against 5504). Same-session ratios only; dotLLM ranges are min-max of the reps (3 reps to 8K, 2 beyond, 1 at 48K/64K).

| test (Q8_0) | dotLLM patched | llama.cpp (same session) | ratio |
|---|---|---|---|
| pp512 | 4887 (1 run, `-r 3` best) | 4622 (+/- 29) | ~1.06 |
| pp2048 | 4380 | 4284 (+/- 88) | ~1.02 |
| pp16384 | 1570-1948 (two sessions of runs) | 3074 (+/- 89) | 0.51-0.63 |
| pp32768 | 1080-1123 | 2342 (+/- 27) | 0.46-0.48 |
| tg64 @ 4K | 85.0-85.9 | 72.8 (+/- 8.6) | ~1.2 (noisy) |
| tg64 @ 16K | 61-71 (tg varies run to run with the contention) | 60.7 (+/- 10.4) | ~1.0-1.2 (noisy) |
| tg64 @ 32K | 57.2-57.6 | 50.3 (+/- 4.5) | ~1.1 (noisy) |

  Against the 2026-11-03 numbers (same dotLLM prefill path, unpatched, 763-775 at 32K and tg 38.5-39.7 at 32K) the patch is about 1.45x at pp32768 and 1.45-1.5x at tg @32K. Paired same-session A/B of the patch switch (`DOTLLM_VK_LFM3_SLIDING_OPT=0` restores the old path), pp16384, order 0,1,0,1: old 1082-1206 tok/s, patched 1570-1797. The prefill gap to llama.cpp that remains at 16K+ is in the 6 global-attention layers (O(n^2), per-head flash at head_dim 128) and the rest of the layer stack; not addressed here.
- **Long-prefill ladder, patched (dotLLM only, `-n 64`)**: pp 28672 1261-1268 (the length that lost the device before #1666), 32768 1080-1123, 49152 814 (1 rep, tg 32.8), 65536 522 (1 rep, tg 28.5). No device loss, no TDR, up to 64K. A 96K+ run was not done. Q4_K_M: pp512 4006, pp2048 3576, pp16384 1220-1365, pp28672 997-1029 (llama.cpp Q4_K_M same session: 3419 / 3127 / 2554 / 2196, so Q4_K_M is 1.17x / 1.14x at short context and 0.48x / 0.47x at 16K / 28K). BF16 runs but the BF16 prefill path is slow (pp512 128 tok/s); only pp512 measured.

- Quality: Q8_0 vs llama.cpp CPU on identical ids, mean KL 1.96e-3, top-1 98.24 %, PPL 25.9396 vs 25.9400 (section 5 method). After the #1572 patch (wikitext-2 LF, llama.cpp CPU `-dev none` oracle via `--kl-divergence-base`, `--tokens-file` WITHOUT `--bos` since LFM3 does not add BOS): Q8_0 ctx 2048 x 6 windows mean KL 1.68e-3 / top-1 98.26 % (patch off: 1.68e-3 / 98.27 %), ctx 8192 x 2 windows 1.29e-3 / 98.25 % (patch off 1.29e-3 / 98.28 %); Q4_K_M ctx 2048 x 6 windows 5.7e-3 / top-1 96.6 %.
- The unpatched path lost the Vulkan device at -p 28672 (one-layer attention submit ~2.5 s); fixed by #1666.
- **Update 2026-11-07, global-attention layers (PR #1687, issue #1572 remainder; dotLLM-only, INDICATIVE: box under heavy build load from ~10 sibling agents, no llama.cpp arm, single runs).** Global layers prefill on the GQA-grouped coopmat flash kernel (`DOTLLM_VK_LFM3_GLOBAL_GQA=0` restores the per-head kernel), and long prefills are sliced progressively (each slice sized at its own KV depth, 2x growth cap, attention cost scaled by depth beyond the fitted depth). GPU-timestamp stage profile at pp16384 (`DOTLLM_VULKAN_MOE_STAGE_PROFILE=1 DOTLLM_VK_STAGE_TS=1`): global attention 4966 ms of 8317 ms (60 %) with the per-head kernel vs 1044 ms of 4323 ms (24 %) with the GQA kernel; FFN (2221 ms, 51 %) is now the largest stage. Interleaved A/B pp16384 `-n 16` (old, new, old, new; second pair quoted): old 1657, new 2435 pp tok/s. Ladder (new, `-n 8|1`): pp28672 2554-3157, pp65536 1542-1804 (the #1672 ladder had 1261-1268 and 522); longest one-layer submit at 64K ~0.8 s (per-slice GPU totals), no device loss. Re-measure against llama.cpp in a quiet window (replay commands in PR #1687); tg rows not re-measured.


### 2.11 Bench round 2026-11-09: TwIL-8B, LFM3 and PR replays, Strix Halo Vulkan

Source: bench round of 2026-11-09 (issues #1669 / #1675 / #1718, PRs #1687 #1688 #1693 #1694 #1717). dotLLM `dev` `157dc8ee`
(Release, `DotLLM.Cli bench`), llama.cpp Vulkan `llama-bench` build `74ade5274 (9672)` for TwIL and `dde879bc` for LFM3 (the 9672 build
does not load LFM3). Strix Halo 8060S (gfx1151), 512 MB BIOS VRAM split, `Strix:GPU` held, arms interleaved per round (each cell is a
range over rounds of the within-round median; `n` = rounds). Box contention: see the 2026-11-09 note at the top of this page.
Models: `webAI-Official/TwIL-8B` `TwIL-8B-Q4_K_M-balanced.gguf` (5.35 GB), `LiquidAI/LFM3-1.7B-GGUF` `LFM3-1.7B-Q8_0.gguf`.

**TwIL-8B Q4_K_M-balanced** (`llama-bench -ngl 99 -fa 1 -p 512 -n 64 -d D -r 2` vs `bench -d vulkan -p 512 -n 64 -r 2 --warmup 1 --depth-list ...`):

| test | dotLLM | llama.cpp | dotLLM / llama.cpp |
|---|---|---|---|
| pp512 | 845-912 (n=3) | 761-778 (n=3) | 1.13 |
| pp4096 (`-p 4096`) | 867 (n=1) | 619 (n=1) | 1.40 |
| pp16384 | 579 (n=1) | 330 (n=1) | 1.75 |
| tg64 @ 0 (ctx 512) | 33.0-33.2 (n=3) | 38.06-38.09 (n=3) | 0.87 |
| tg64 @ 4K | 23.7-23.8 (n=3) | 33.5-33.7 (n=3) | 0.71 |
| tg64 @ 16K | 12.9-13.0 (n=2) | 25.3-25.6 (n=2) | 0.51 |
| tg64 @ 32K | 7.91 (n=2) | 19.2-19.3 (n=2) | 0.41 |

- dotLLM `bench` measures pp512 at depth 0 and then feeds the depth untimed before decode; llama.cpp's `pp512 @ dN` is prefill on top of
  an existing context, so only the standalone `-p 4096` / `-p 16384` rows are prefill comparisons at length.
- Against the byte model (205 GB/s, F16 KV 160 KiB/token; tg ceilings 38.3 / 34.0 / 25.5 / 19.1 at 0 / 4K / 16K / 32K) llama.cpp
  sits at ~99 % of the ceiling and dotLLM at 86 / 70 / 51 / 41 %: dotLLM's decode attention at depth, not bytes, is the gap.
- q8_0 KV (`DOTLLM_VK_KV=q8_0 --kv-quant-k q8_0 --kv-quant-v q8_0`) changes nothing measurable (tg 33.1 / 23.6 / 12.6 / 7.21 vs F16 33.05 / 23.65 /
  12.8 / 7.23, n=2). It was not verified that the quantised cache is selected on this architecture.
- A `--depth-list 16384,32768` run hit `VK_ERROR_DEVICE_LOST` three times, always while another session's tests/builds held 33-38 %
  average CPU; it completed in the three runs with the quieter box. Not reproduced quiet.
- Earlier figures (S0, #1673: pp 771-780 vs 609-612, tg 29.0-29.2 vs 29.6-34.4) were taken in a contended session; both engines
  are faster here.

**LFM3-1.7B Q8_0 vs llama.cpp `dde879bc`** (after #1687; `llama-bench -ngl 99 -fa 1 -p N -n 0` / `-d 16384 -n 64`, vs `bench -p N -n 16 -r 2 --warmup 0` / `--depth 16384`):

| test | dotLLM | llama.cpp | dotLLM / llama.cpp | dotLLM, `DOTLLM_VK_LFM3_GLOBAL_GQA=0` |
|---|---|---|---|---|
| pp16384 | 3724-3830 (n=2) | 4131-4319 (n=2) | 0.89 | 1873-1912 |
| pp32768 | 2958-2959 (n=2) | 3197-3294 (n=2) | 0.91 | 1131-1139 |
| tg64 @ 16K (depth-fed) | 70.9-71.2 (n=2) | 88.7 (n=2) | 0.80 | 71.3 |

These supersede the 2026-11-07 contended rows of 2.10 (0.51-0.63 / 0.46-0.48 at pp16384 / pp32768). **Open anomaly:** decode right after a
single `-p 16384` / `-p 32768` prefill measured 40.3-40.9 / 23.8-25.3 tok/s with the #1687 path versus 54.9-56.7 / 56.2-56.4 with it off
(and 71 tok/s at the same depth when the depth is fed instead), in both rounds.

**Replays of PR-body throughput claims** (two rounds each, old = the PR's own off switch on the same build):

| PR | workload | old | new | speedup | PR claim |
|---|---|---|---|---|---|
| #1693 | Llama-3.2-1B Q8_0 pp512 (`bench -p 512 -n 16 -r 3`) | 5675-5678 | 7117-7191 | 1.26x | 1.22-1.30x |
| #1694 | Llama-3.2-3B i1-IQ2_XS pp512 | 1158-1213 | 2253-2291 | 1.92x | 2.09-2.14x |
| #1687 | LFM3 Q8_0 pp16384 / pp32768 | 1873-1912 / 1131-1139 | 3724-3830 / 2958 | 2.00x / 2.61x | 1.47x (pp16384) |
| #1688 | Llama-3.2-3B Q8_0 CPU pp256, 16 threads | 96.2-96.7 | 297-310 | 3.15x | 3-4x |
| #1717 | OLMoE Q4_K_M base decode (overlay arm not run) | 164-165 tok/s | | | 160 tok/s base (matches) |

Decode of #1693, #1694 and #1688 is unchanged, as claimed (133 / 87 / 22 tok/s).

### 2.12 Mistral 5 Nano 95B-A7B MXFP4-Q8_0, Vulkan, Strix Halo

Source: PRs #2502 (#2501, grouped MXFP4 expert prefill) and #2506 (#2505, dense Q8_0 prefill on the coopmat GEMM), 2026-12-24/25. Model:
`grokked-it/Mistral-5-Nano-95B-A7B-Preview-GGUF` `Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf` (55 GB). dotLLM `DotLLM.Cli bench --device vulkan -p 512 -n 64 -r 3
--random-ids` (Release; the CSV records `issue2505-4db367af` for the #2506 rows); llama.cpp Vulkan `llama-bench -ngl 99 -p 512 -n 64 -r 3`, build `bbc3aab (179)`
(the nemochonk fork at `C:\Development\llama.cpp-nemochonk\build-vk`). Strix Halo 8060S, ResourceLock `gpu` held, no other model resident. Both
engines prefill random ids (llama-bench's stream; see the prompt-source note above).

| session | dotLLM pp512 | llama.cpp pp512 | dotLLM tg64 | llama.cpp tg64 |
|---|---|---|---|---|
| 2026-12-25, #2506 (arms GEMM, GEMV, GEMM) | 524 / 542 (GEMV arm 332) | 509 +/- 21 | 21.6 / 22.3 (GEMV arm 22.0) | 30.6 +/- 0.1 |
| 2026-12-24, #2502 | 316-373 (per-row experts 124) | 595 +/- 6 | 21.8-22.6 | 28.9 +/- 0.8 |
| two earlier sessions (#2493 / #2501 work) | not comparable (pre-#2502 code) | 548 +/- 10, 659 +/- 8 | - | - |

- pp512 for the current code (#2506) is 0.80-1.07x llama.cpp: 524-542 against llama.cpp's 509-659 across the four sessions, or 1.03-1.07x within its own
  session. llama.cpp's pp512 on this box swings about 30 % between sessions, so quote the range.
- tg64 is 0.71-0.73x (same session) at #2506. Decode was the open lever; #2517 (section 2.12.1) moves it to 0.88-0.92x.
- Quality at the same code: KL against the llama.cpp CPU oracle is 1.52e-3 at ctx 512 and 1.08e-3 at ctx 4096. Greedy ids match the CPU host on 3 of 4
  prompts and llama.cpp on the fourth. See [SUPPORTED_MODELS.md](SUPPORTED_MODELS.md).

#### 2.12.1 Decode (#2517)

Source: issue #2517, 2026-12-30. Same model, GPU, dotLLM build line and llama.cpp build (`bbc3aab (179)`, `llama-bench -ngl 99 -p 0 -n 128 -d 0,4096 -r 3`) as 2.12.
dotLLM `bench --device vulkan -p 16 -n 128 --depth-list 0,4096 -r 3` (the CSV rows record `issue2517-<hash>`; no `--random-ids`, which does not combine with
a depth). ResourceLock `gpu` held, no other model resident, no foreign GPU process (dotnet/llama/ollama census before and after every block: unchanged). Blocks
alternated (new, llama.cpp, old, new, llama.cpp, old), 60 s idle between blocks, one discarded warm-up. "old" is `origin/dev` `4ad985758` (the #2506 code); "new" is
the first two commits of the #2517 PR (`b3c1189a`, then `bff55a06`, which adds the depth kernels). tg128 tok/s, median of three reps.

| engine | tg128 depth 0 | tg128 depth 4096 |
|---|---|---|
| dotLLM old (`4ad985758`), 2 blocks | 24.0, 23.5 | 16.6, 16.0 |
| dotLLM `b3c1189a` (router + MXFP4 expert kernels), 2 blocks | 27.8, 28.0 | 18.5, 18.3 |
| dotLLM `bff55a06` (+ indexer / MQA vector kernels), 2 blocks in a later session | 28.1, 28.0 | 23.4, 23.2 |
| llama.cpp Vulkan `bbc3aab`, 3 blocks (two sessions) | 31.60 +/- 0.28, 30.59 +/- 0.52, 31.98 +/- 0.09 | 29.63 +/- 0.80, 28.52 +/- 0.92, 28.15 +/- 2.88 |

- Depth 0: 0.72x before, **0.88-0.92x** after (28.0 against 30.6-32.0). Depth 4096: 0.54-0.58x before, **0.79-0.83x** after (23.2-23.4 against 28.2-29.6).
  Still below 1.0x on both; see the open levers below. Cross-session comparisons are not made: the third dotLLM row ran in a second session against that session's own llama.cpp block (31.98 / 28.15).
- Stage profile (`DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1`, GPU timestamps between stages inside the one decode command buffer; -p 16 -n 64, depth 16, ms per token,
  dispatches that overlap with no barrier between them are charged to the later stamp, so read neighbours together):

  | stage | old | after |
  |---|---|---|
  | SSM q/k/v projections (32 layers, 55 MB each) | 8.7 | 8.1 (about 200 GB/s, the bandwidth floor) |
  | MoE router + latent down (28 layers) | 5.2 | 2.2 |
  | routed experts up (MXFP4) | 4.6 | 2.3 |
  | routed experts down (MXFP4) | 3.4 | 2.4 |
  | LM head | 4.0 | 3.8 (855 MB, the bandwidth floor) |
  | shared expert up + down | 3.6 | 3.4 |
  | hyper-connection reads | 1.0 | 1.3-2.3 (noise from overlap) |
  | SSM scan, SSM out, dense FFN, attention projections, the rest | 6.8 | 6.0 |
  | total GPU | 37.3 | about 30.5 |

  Wall time per token is about 4 ms above the GPU total at depth 0 (command-buffer record and submit, logits download and sampling).
- Depth: the lightning indexer (one workgroup, five recomputing passes over 4112 keys, one 4-byte load at a time) and the MQA kernel (16 workgroups, serial 4-byte /
  2-byte loads) cost about 2.3 ms per attention layer at depth 4096 (+18 ms per token). The vectorised versions read the key row once for all heads in 16-byte
  loads and keep four keys in flight; per-token cost at depth 4096 falls from +18 ms to about +7 ms. The arithmetic order is unchanged, so the scores are bit-identical.
- Quality at the final code: KL against the llama.cpp CPU oracle 1.524e-3 (ctx 512 x 8, top-1 98.53 %) and 1.075e-3 (ctx 4096, top-1 98.09 %), gate 0.0389; greedy
  ids 48/48 on capital / count / code and the recorded `story` near-tie (accepted only on llama.cpp's own ids), identical to the numbers before #2517.
- Open: the SSM and LM-head projections already stream at the device's bandwidth, so decode cannot reach llama.cpp without removing launch / barrier gaps and the
  host wall overhead (about 4 ms), shaving the router and the expert down GEMV further (one workgroup per row at 99 us for 16.7 MB), and cutting the indexer's five passes.

#### 2.12.2 Indexer score cache (#2519)

Source: issue #2519, 2026-12-31. Same model, GPU and llama.cpp build (`bbc3aab (179)`) as 2.12.1. dotLLM `bench --device vulkan -p 16 -n 128 --depth-list 4096,16384 -r 3`
(tiled seed, as 2.12.1), llama.cpp `llama-bench -ngl 99 -p 0 -n 128 -d 4096,16384 -r 3`. ResourceLock `gpu` held, only an idle ollama resident. Blocks alternated
(new, legacy, llama.cpp; then new, llama.cpp, legacy), 30 s idle between blocks, one warm-up. "legacy" is the same build with `DOTLLM_NEMOCHONK_VK_INDEXER_LEGACY=1`
(the 5-pass recompute kernel of #2493 / #2517); "new" is the LDS score-cache kernel. tg128 tok/s, median of three reps (round 2: `best` in brackets).

| engine | tg128 depth 4096 | tg128 depth 16384 |
|---|---|---|
| dotLLM legacy recompute indexer | 22.2, 22.5 | 17.2, 10.8 (best 14.6; a noisy block, not used for the ratio) |
| dotLLM LDS score-cache indexer | 23.8, 23.3 | 20.3, 20.3 |
| llama.cpp Vulkan `bbc3aab` | 29.47 +/- 0.61, 29.71 +/- 0.66 | 29.16 +/- 0.11, 28.57 +/- 1.39 |

- New / legacy = +5-7 % at 4K and +18 % at 16K (round 1, the clean pair); new / llama.cpp = 0.79-0.81x at 4K and 0.70-0.71x at 16K. Still below 1.0x; the gap at 16K is
  now mostly the MQA kernel (4.1 ms/token) and the SSM / LM-head projections, not the indexer.
- Kernel timing (`IndexerSelect_Timing_RecomputeVsLdsCache`, 64 dispatches back to back, 4 x 128 keys, top 2048, F16): continuous scores 378-387 us (legacy) vs 155-160 us at 4112 keys and
  1.43-1.51 ms vs 0.58 ms at 16400 keys, so per token (8 attention layers) 3.0 -> 1.3 ms at 4K and 11.5 -> 4.7 ms at 16K (the issue estimated 2.0-2.5 and 7.5-9 ms saved; measured 1.7 and 6.8).
- Stage profile (`DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1 -p 16 -n 32`, depths 4096 and 16384 pooled, GPU ms per token): `attn_indexer` 8.28 legacy vs 3.48 cache.
- Tie-heavy populations (the `NearTies` fixture puts 8 % of the keys in the boundary bin): the first cache kernel re-tested every visible key in each of the four exact radix passes and the final pass,
  which is divergent across the waves and cost +19-25 % over the recompute kernel (443 vs 372 us at 4112 keys, 1.77 vs 1.42 ms at 16400). The boundary keys are now compacted once into an LDS list (16-bit
  positions, ascending; up to 1,536 keys) and the exact radix, tie-break and decision bits run over that dense list; the final scan only reads a decision bit per boundary key. Timing, same test, 64 dispatches
  back to back, two alternating pairs: NearTies 384-389 us (legacy) vs 170-174 us at 4112 keys, 1.42 ms vs 0.68-0.69 ms at 16400, i.e. per token (8 layers) 3.1 -> 1.4 ms at 4K and 11.4 -> 5.5 ms at 16K;
  continuous scores 378-380 vs 139-140 us at 4112 and 1.43-1.47 ms vs 0.59 ms at 16400 (3.0 -> 1.1 ms and 11.6 -> 4.7 ms per token). With more than 1,536 keys in the boundary bin (a decode from a one-token
  prompt, `-p 1`: nearly every key identical) the kernel keeps the divergent exact path, and shows no gain there (indexer 8.1 ms/token both ways).
- Review fixes (same PR): the host uses the cached kernel only when `maxComputeSharedMemorySize` >= 32,652 B (else the recompute kernel, 5,452 B); `score()` is `precise` (no FMA contraction differences between its inlined call sites; the
  recompute kernel shares it, so both baselines moved together); NaN scores key exactly where the legacy `orderKey` puts them (sign bit set: bottom, else top). Timing after `precise`, two alternating pairs: continuous 379-383 (legacy) vs
  142-144 us at 4112 and 1,418-1,424 vs 573-581 us at 16400; NearTies 376-381 vs 167-169 us and 1,508-1,530 vs 718-731 us. The NearTies new-kernel time moved +4-6 % (684-690 to 718-731 us at 16400), the legacy one about +6-7 %
  (the same-session ratio is unchanged at about 2.1x); continuous is unchanged.
- Boundary-bin sizes in real decodes (temporary instrumentation, not committed; Mistral-5-Nano MXFP4-Q8_0, 8 attention layers, every decode token): the documented tiled `-p 16` seed at depth 4096 (96 calls) mean 5.0,
  max 33; depth 16384 (96 calls) mean 12.6, max 100. Real text (docs prose as prompt, 3,187 and 16,043 tokens deep, 63 calls each): 3.2K deep mean 21.4, median 2, max 1,176 (one call of 63, layer 22,
  a tie-heavy outlier that fits the list); 16K deep mean 3.2, max 8. So real decodes sit at a few keys, far below the 256 where divergence starts to matter, and the list path only matters for the rare outlier.
- LDS: 32,652 of 32,768 bytes (cache 10,688 keys x 2 B, 2 bits for the next 10,240, 3,264 B boundary list + decision bits); above 20,928 visible keys the kernel runs the recompute body in place, and prefill chunks (more than 8 rows) use the
  recompute kernel (`nemochonk_indexer_select_leg`) so the 32 KB of LDS does not cut prefill occupancy.
- Quality: KL against the llama.cpp CPU oracle 1.524e-3 (ctx 512 x 8, top-1 98.53 %) and 1.075e-3 (ctx 4096, top-1 98.09 %), gate 0.0389, both identical to 2.12.1; greedy ids identical (48/48 capital / count / code, story 17/48 vs the CPU host and 48/48 vs llama.cpp). The selected sets are bit-identical to the recompute kernel at 4K, 16K (16,512 keys), the capacity edge (20,927 / 20,928 / 20,929) and 32K on the F32 / F16 / BF16 arms, the vector and both scalar paths, with continuous, mixed-sign, exact-tie, near-tie and F16-overflowing scores (`IndexerSelect_LdsCache_BitIdenticalToRecomputeKernel_AndMutantsFail`).

#### 2.12.3 Logits readback, host overhead (#2517 round 2)

Source: issue #2517, 2026-12-31. Same model, GPU and llama.cpp build (`bbc3aab (179)`, `llama-bench -ngl 99 -p 0 -n 128 -d 0,4096,16384 -r 3`) as 2.12.1. dotLLM
`bench --device vulkan -p 16 -n 128 --depth-list 0,4096,16384 -r 3` (tiled seed). "base" is `origin/dev` `a2ac42920`; "new" is the #2517 round-2 PR (logits read back from
`HOST_CACHED` memory). ResourceLock `gpu` + `cpu-bench` held; census before/after every block: only an idle ollama (and a `com.docker.sailor` using ~1 core throughout, not ours).
Three rounds, 30 s idle between blocks: round 1 new, base, llama.cpp; rounds 2 and 3 llama.cpp, base, new. tg128 tok/s, median of three reps.

| engine | depth 0 | depth 4096 | depth 16384 |
|---|---|---|---|
| dotLLM base (`a2ac42920`), r1 / r2 / r3 | 27.76 / 28.04 / 27.94 | 23.73 / 24.63 / 21.36 | 13.97 / 21.65 / 10.26 |
| dotLLM new, r1* / r2 / r3 | 32.66 / 33.27 / 32.57 | 27.68 / 28.16 / 14.65 | 22.98 / 11.52 / 10.72 |
| llama.cpp Vulkan, r1 / r2 / r3 | 31.69 +/- 0.19 / 31.81 +/- 0.02 / 31.81 +/- 0.22 | 30.01 +/- 0.74 / 30.42 +/- 0.71 / 28.12 +/- 2.17 | 16.45 +/- 2.30 / 29.10 +/- 0.11 / 12.46 +/- 1.08 |

\* round 1's new block overlapped a `dotnet build` of this branch (CPU load on the UMA bus); its depth-0 figure agrees with rounds 2 and 3.

- **Depth 0: new / base 1.16-1.19x, new / llama.cpp 1.03-1.05x** (32.57-33.27 against 31.69-31.81). First dotLLM decode at or above llama.cpp on this model.
- Depth 4096 (rounds 1-2, the undegraded pairs): new 27.7-28.2 vs base 23.7-24.6 (+14-17 %), vs llama.cpp 30.0-30.4 (0.91-0.94x).
- Depth 16384 is bimodal for BOTH engines in this session: whichever engine runs late in a long block drops to ~10-16 tok/s (llama.cpp 29.1 in one round, 12.5-16.5 and
  22.3 +/- 2.3 in the others; dotLLM 10.3-25.0 for either build; round 3 at 4096 collapsed for all three engines). A fourth, deep-only block (new, llama.cpp, base; per-rep tables kept):
  depth 4096 new 27.87 (reps 28.11 / 27.76 / 27.87), llama.cpp 30.32 +/- 0.69, base 24.75 (0.92x, +13 %); depth 16384 new 24.98 (24.98 / 25.10 / 19.09), llama.cpp 22.30 +/- 2.31,
  base 10.40 (11.02 / 10.40 / 10.17, the slow mode). Fast-mode figures only: depth 16384 new 23.0-25.0, base 21.65, llama.cpp 29.10, so about **0.79-0.86x** at 16K; a quiet-session
  re-measure is still owed. The logits fix saves a constant ~5.5 ms per token at every depth.
- Greedy ids: new and base generated identical tokens in every block (the bench's token dump, all depths, three rounds).
- Where the time went (`DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1`, now also printing host wall-clock per forward; `-p 16 -n 64`, depth 16, ms per token):

  | host, per decode forward | base | new |
  |---|---|---|
  | record (first-layer split, rest overlaps the GPU) | 1.06 | 1.3 |
  | final submit + wait (GPU) | 30.0 | 29.2-29.9 |
  | logits download (1 MB, 262,144 floats) + finite check | **5.8** | **0.2-0.28** |
  | forward total (= the bench's timed region) | 36.9 | 31.7-31.9 |

  The 5.8 ms was the read from write-combined (`HOST_VISIBLE | HOST_COHERENT`, uncached) memory: the logits buffer came from `VulkanDevice.Allocate`; it now comes from
  `AllocateHostReadback` (adds `HOST_CACHED`), as `VulkanForwardState` already did (#143). The profile's "collect" (0.8-0.9 ms) is the profiler reading its own timestamps,
  and the 2.1-2.2 ms "between forwards" is the bench's untimed argmax; neither is in the timed region.
- GPU stage profile, new (ms/token, depth 16): SSM q/k/v 8.0-8.4, LM head 3.7, routed experts up 2.1-2.6 / down 2.4-2.6 (16.7 MB each, ~180 GB/s), router + latent down
  2.1-2.5 (6.3 MB F32 router from ONE workgroup, ~70 GB/s), shared expert up / down 1.6 / 1.8, hyper-connection reads 1.5 + writes 0.1-0.2 (72 single-workgroup dispatches,
  ~20 us each), SSM scan 1.2, the rest ~4; total 30.1-30.3.
- Refuted in this round (measured, not merged):
  - **Shared-expert up beside the router**: 33.04 / 32.60 vs 32.55 / 33.01 tok/s, but the experiment was confounded: the shared up reads `_cur`, which the FFN
    hyper-connection read had just written, so the hazard tracker put a barrier in front of it (and that barrier waits for the router too). It did not test overlap.
  - **Router recorded before the mixer** (a valid version of the overlap; not in this PR): right after the MoE hyper-connection read, so the router and latent down run with no
    barrier beside the mixer's Q/K/V GEMVs. Depth 0, alternating, same session: 34.65 / 34.44 vs 33.85 / 33.57 tok/s (+2-3 %), greedy ids identical. So independent dispatches
    do overlap on this driver. This is the next lever; it still needs the on/off bit-identity test, a producer-order mutant and a re-measure (patch kept with #2517).
  - **Fused hyper-connection write + read** (one dispatch instead of two for each of the 72 pairs; bit-identical, mutants killed): 33.00 / 32.36 vs 32.91 / 32.60 tok/s; stage
    1.77 ms fused vs 1.62 separate, because the elementwise write moves into the read's single workgroup. A contiguous lane mapping moved it 1.85 -> 1.67 ms (not bit-identical): not worth it.
- Open: the router overlap above (+2-3 %; shipped in round 3, see 2.12.4); beyond that the router (2.1-2.5 ms/token) needs several workgroups, which means storing its 512 F32 logits (2 KB per token per layer) between two dispatches: a stored F32 partial
  under PRECISION rule 1, so it needs James's sign-off (or the router merged into the shared-up GEMV's dispatch as one extra workgroup, which keeps the scores in LDS). The
  hyper-connection dispatches (~1.6 ms) are a single-workgroup latency floor of ~20 us each. Depth 4K / 16K is still the indexer + MQA (2.12.2).

#### 2.12.4 Router before the mixer; split router with F16 logits (#2517 round 3)

Source: issue #2517, 2026-12-31 (afternoon). Same model and GPU as 2.12.3. **No llama.cpp arm and no quotable absolute figure in this round**: other sessions kept 11-12 logical cores busy
(a WSL VM, another project's test host) for the whole session, and the model ran at 27-30 tok/s for the first ~40 s of a process and then at 10-18 (9.5 at depth 4096), against 32.6-33.3 in
the quiet morning session of 2.12.3. Every figure below is therefore an A/B *ratio* taken inside one decode, and the 16K llama.cpp re-measure is still owed (llama.cpp needs ~92 GB of RAM for
this model; only ~82 GB was free).

Method (`NemoChonkVulkanRealModelTests.Bench_RouterLevers_Interleaved`, `DOTLLM_NEMOCHONK_ROUTER_AB=interleaved`): one loaded model, one 1,536-token greedy decode at depth 16; the arm changes
every 8 tokens in the order L E S S E L, the first token after each change is dropped, per-forward wall time (the bench's timed region). L = router and latent down recorded after the FFN
read (the code before this round), E = recorded before the mixer (now the default), S = E plus the split router (`DOTLLM_NEMOCHONK_VK_ROUTE_SPLIT=1`).

| window | L ms/token (median) | E | S | E / L speed (median) | S / E speed (median) |
|---|---|---|---|---|---|
| tokens 0-383 (before the box throttled; L = 26.9 tok/s mean) | 35.23 | 34.22 | 33.47 | **1.030x** | 1.022x |
| tokens 384-1535 (throttled; L = 18.1 tok/s mean) | 37.03 | 36.37 | 35.57 | **1.018x** | 1.023x |

- **Router before the mixer: +1.8-3.0 %** (medians; the means are 1.049x and 0.994x, pulled by throttle spikes that hit single tokens). It agrees with the +2-3 % measured in the quiet
  session (34.44-34.65 vs 33.57-33.85 tok/s, 2.12.3). An arm-per-128-token alternation in the same session could not resolve it: depth 0 decayed 28-30 -> 10.6 tok/s across the 18 runs for
  all arms, and depth 4096 gave L 9.20-9.72, E 9.11-9.72, S 8.99-9.75.
- It is **bit-identical**: same kernels, inputs and outputs, only the recording position moves (the router's outputs are private to the MoE, so the mixer cannot disturb them). Real model: the
  same FNV-1a hash over every logit bit for L and E in 12 x 128 decode steps at depth 0 and again at depth 4096, and 32 steps in `RouteBeforeMixer_GreedyIdsAndLogitBits_AreIdenticalToTheLateOrder`.
  KL against the llama.cpp CPU oracle is unchanged to the last digit: 1.524e-3 (ctx 512 x 8, top-1 98.53 %) and 1.075e-3 (ctx 4096, top-1 98.09 %); greedy 48/48 on capital / count / code and
  the recorded `story` near-tie, as before.
- **Split router with F16 logits: +2.2 % decode, but KL moves, so it is NOT enabled** (opt-in switch only; James's rule for this lever was "F16 first; stop and report if KL or greedy identity
  moves"). The router logits come from the ordinary multi-workgroup F32-weight GEMV (F32 accumulation, one F16 rounding at the store: 2 B per expert per row, 1 KB per decode token, one scratch
  buffer shared by all layers) and a second one-workgroup dispatch selects. With the split forced on every chunk (`=all`, so the oracle's prefill rows see it):

  | | ctx 512 x 8: mean KL / max / top-1 | ctx 4096: mean KL / max / top-1 | greedy (4 prompts x 48) |
  |---|---|---|---|
  | one-dispatch router (scores in shared memory, F32) | 1.524e-3 / 0.175 / 98.53 % | 1.075e-3 / 0.0861 / 98.09 % | 48, 48, 48, story 17 (= llama.cpp 48/48) |
  | split router, F16 logits | **1.749e-3** / 0.391 / 98.43 % | **1.102e-3** / 0.0858 / 98.09 % | identical ids |

  Mean KL rises 15 % at ctx 512 and 2.5 % at ctx 4096 (gate 0.0389, so both pass by 20x). Greedy ids did not move: the four oracle prompts, and 128 / 128 steps against the one-dispatch
  router at depth 0 and at depth 4096. The logits themselves are not bit-identical. The likely mechanism is the top-k: an F16-rounded logit (relative step 5e-4) flips a near-tied expert,
  and a different expert is a discrete change (max KL 0.175 -> 0.391). Whether F32 storage (2 KB per token) would give back the one-dispatch numbers was not measured: it is a stored F32
  partial and needs sign-off first.
- Stage profile at depth 16,384 in the throttled state (`DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1 -p 16 -n 32 --depth-list 16384 -r 1`, one run, 10.3 tok/s, GPU ms per token, total 97.5):
  `hc_read` 25.2 (72 dispatches), `moe_route` 16.5 (28), `lm_head` 9.5, `ssm_qkv` 7.1, `attn_mqa` 7.0 (8), `attn_indexer` 5.7 (8), routed experts down 5.2 / up 2.4, shared expert 4.1 / 3.7.
  The indexer and MQA together are 13 %. The two largest lines are both **one-workgroup** kernels: the hyper-connection read was ~0.02 ms per dispatch in the quiet session (2.12.3) and
  is 0.35 ms here, the router 0.59 ms. So the slow state looks like a per-dispatch latency on single-workgroup kernels, not a bandwidth loss. That is one profile on a disturbed box:
  it names where to look (does `hc_read` cost this in a quiet session at 16K?), it does not rank levers.
- Not done in this round: the 16K llama.cpp pair, and any indexer / MQA kernel work at depth.

#### 2.12.5 Unsloth UD-Q4_K_XL split GGUF (#2525)

Source: #2525, 2026-12-31. `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` `UD-Q4_K_XL` (2 shards, 53.4 GB; MXFP4 experts + Q8_0 elsewhere, the same mix as the grokked-it
file of 2.12). dotLLM `bench --device vulkan -p 512 -n 128 -r 3 --random-ids` (commit `09645e2b`); llama.cpp Vulkan `llama-bench -ngl 99 -p 512 -n 128 -r 3`, build `bbc3aab`.
Strix Halo 8060S, ResourceLock `gpu` + `cpu` held, one model resident at a time, 3 alternating rounds (grokked-it dotLLM, unsloth dotLLM, unsloth llama.cpp). **The
box was disturbed by other sessions that day: UMA bench swings ~40 % between sessions, so use the ratios, and treat the ranges as the measurement.**

| round | dotLLM unsloth pp512 / tg128 | dotLLM grokked-it pp512 / tg128 | llama.cpp unsloth pp512 / tg128 |
|---|---|---|---|
| 1 | 516 / 29.8 | 492 / 27.8 (one rep 420 / 22.1, contended) | 469 +/- 43 / 29.5 |
| 2 | 548 / 29.7 | 532 / 29.0 | 537 +/- 7 / 29.8 |
| 3 | 559 / 30.4 | 537 / 30.1 | 531 +/- 7 / 30.3 |

- dotLLM on the unsloth file: pp512 516-559 (**1.02-1.10x** llama.cpp in the same round), tg128 29.7-30.4 (**1.00-1.01x**). The unsloth and grokked-it files measure within a few
  percent of each other (the same tensors), as expected.
- Long prompt (one session, dotLLM `-p 6144 -n 128 -r 3`): pp6144 481-486 tok/s, decode after that prompt 26.6 tok/s (one rep 21.1) against llama.cpp pp6144 502-503 +/- 3-8
  (0.96x) and tg128 at depth 6144 24.5 +/- 2.8 (`-d 6144`; a plain `-p 6144 -n 128` run read 12.1 +/- 1.3 for tg128, a disturbed run, not used). Decode-after-6k is noisy for both engines.
- Quality (cached llama.cpp CPU oracle of the grokked-it file; the two files' differing F32 tensors agree to 2.4e-7): CPU KL 1.81e-3 (ctx 512 x 8) / 1.71e-3 (ctx 4096),
  Vulkan 1.76e-3 / 1.24e-3, gate 0.0389. No fresh llama.cpp run on this exact file (it needs ~92 GB resident with nothing else loaded).
- Third-party reference, not same-session and a different OS and driver (Framework Desktop Strix Halo, Ubuntu 26.04, stock llama.cpp Vulkan on RADV, as reported by a user of
  this repo): single chat 26-30 tok/s generation; 4 chats at once ~17 tok/s each (~65 total); prompt processing ~615 tok/s on a 6k prompt and ~575 tok/s on 36k; generation after a
  36k prompt ~27 tok/s. Our 6k figures above are 481-486 prefill and 26.6 decode (Windows, AMD driver, llama.cpp `bbc3aab` 502 / 24.5 on the same box). The 36k prompt and the 4-way
  parallel case are unmeasured here.

**Smaller unsloth files (`UD-Q3_K_XL`, `UD-IQ3_XXS`, `UD-Q2_K_XL`, `UD-IQ2_XXS`) and `UD-Q8_K_XL`: no numbers.** Since #2525 (second PR) the Vulkan host has an in-place
kernel for every tensor type of those files and its pre-scan accepts them, but none of the files was downloaded (the smallest is 26.8 GB; the disk budget that day allowed 20 GB),
so there is no pp512 / tg128 and no KL against llama.cpp for them. Needs re-measure once a file is on disk. Expect prefill below the UD-Q4_K_XL figure: the IQ / Q2_K / Q3_K
routed-expert banks run per-row expert GEMVs at prefill (no grouped kernel yet), which on MXFP4 measured 124-143 tok/s against 316-373 grouped.

#### 2.12.6 Split router with F32 logits: bit-identical, default on (#2517 round 4)

Source: issue #2517, 2026-12-31 (evening), after James's sign-off on #2517 to store the router logits as F32 between the two dispatches. Same model and GPU as 2.12.3;
ResourceLock `gpu` held; other sessions were still running on the box, so only the same-session A/B below counts. No llama.cpp arm.

What changed against 2.12.4: the scan half of the split is now its own kernel (`nemochonk_route_logits`: one 64-lane workgroup per four expert rows, 128 workgroups for
the 512 experts), written to accumulate each expert's dot product in **the same order as the one-dispatch router** (one subgroup per expert quad, lane-strided vec4 steps,
four FMAs per step, then `subgroupAdd`), and it stores the logits as F32. The selection dispatch (`nemochonk_moe_route_sel32`) reads them back unrounded. Storage: 4 B per
expert per row = **2,048 B per decode token** (512 experts), in ONE scratch buffer shared by all 28 MoE layers and overwritten by each (nothing accumulates per token or per
layer; the buffer is allocated for the chunk, 1 MiB at the 512-row chunk). The F16 form of 2.12.4 used 1,024 B per decode token. The sign-off text says "about 1 KB";
the F32 figure is 2 KB.

Three forms of the split were measured against the one-dispatch router, each forced onto every chunk (`DOTLLM_NEMOCHONK_VK_ROUTE_SPLIT=all`) for the KL so the oracle's
prefill rows see it (`NemoChonkVulkanRealModelTests.Kl_SplitRouterArms`, one loaded model, split off scored again at the end):

| router | ctx 512 x 8: mean KL / max / top-1 | ctx 4096: mean KL / max / top-1 | logits vs split off (2 x 128 greedy steps, depth 0 and 4096) |
|---|---|---|---|
| one dispatch (split off), first and last run | 1.5239208e-3 / 0.1747 / 98.529 % | 1.0746529e-3 / 0.0861 / 98.095 % | reference (same hash in every run of a depth) |
| split, **F32 logits, order-matched scan** (`f32`, the new default) | **1.5239208e-3** / 0.1747 / 98.529 % | **1.0746529e-3** / 0.0861 / 98.095 % | **bit-identical** (same FNV-1a hash over every logit bit), ids 128 / 128 |
| split, F32 logits from the ordinary GEMV (`f32gemv`) | 1.6735971e-3 / 0.1804 / 98.529 % | 1.0573395e-3 / 0.0376 / 97.899 % | not bit-identical, ids 128 / 128 |
| split, F16 logits from the GEMV (`f16`, 2.12.4) | 1.7494811e-3 / 0.3914 / 98.431 % | 1.1023570e-3 / 0.0857 / 98.095 % | not bit-identical, ids 128 / 128 |

- The F32 order-matched split gives the one-dispatch router's mean KL **to all 17 printed digits** at both contexts (0.0015239208253364394 and 0.0010746529128065415), the
  same max and top-1, and the same bits in every logit of 128 greedy decode steps in each of 6 runs at depth 0 and 14 runs at depth 4096 (two processes). It is the same function, not a close one.
- **The KL move of 2.12.4 was not mainly F16 rounding.** The same F32 store filled by the ordinary GEMV, which only sums in another order (an F32 last-bit difference),
  moves the mean KL almost as far as F16 does at ctx 512 (1.524e-3 -> 1.674e-3; F16 1.749e-3) and moves it the other way at ctx 4096 (1.075e-3 -> 1.057e-3, with top-1
  down 0.2 points). A last-bit change in a router logit flips near-tied experts in the top-10, and a different expert is a discrete change. So these KL differences are
  the model's sensitivity to tie-breaks, in either direction, and F32 storage alone would not have restored the one-dispatch numbers: matching the accumulation order
  does. Both gates (0.0389) pass by 20x in every form.

Speed (`Bench_RouterLevers`, `DOTLLM_NEMOCHONK_ROUTER_AB=1`): one loaded model, tg128 = 128 greedy single-token forwards after the prompt, arms in the order
O H F F H O per round (O = split off, H = split F16, F = split F32), 30 s idle before every round, every arm warmed first. tok/s:

| depth | round | split off | split, F16 logits | split, F32 logits |
|---|---|---|---|---|
| 0 | 1 | 32.64 / 32.27 | 32.90 / 32.53 | 33.48 / 32.90 |
| 0 | 2 | 32.62 / 32.35 | 32.90 / 32.66 | 33.34 / 33.17 |
| 0 | 3 | 32.46 / 32.12 | 32.81 / 32.56 | 33.13 / 33.15 |
| 0 | range (median) | 32.12-32.64 (32.46) | 32.53-32.90 (32.81) | **32.90-33.48 (33.17)** |
| 4096 | A1 | 27.67 / 27.58 | 27.85 / 27.81 | 28.22 / 28.26 |
| 4096 | A2 | 27.58 / 22.13 (throttle onset) | 27.69 / 27.07 | 27.98 / 28.02 |
| 4096 | A3 (disturbed: the round decays 27.5 -> 12.6 in run order) | 27.47 / 12.63 | 27.38 / 17.18 | 24.23 / 20.23 |
| 4096 | B1 (second process, 30 min later) | 28.09 / 27.74 | 28.21 / 27.67 | 28.32 / 26.63 |
| 4096 | B2-B4 (throttled, 28 -> 10 tok/s) | 23.51 / 10.56, 19.53 / 8.61, 10.00 / 10.47 | 27.76 / 13.77, 13.52 / 9.19, 9.77 / 10.02 | 23.77 / 19.92, 10.10 / 10.62, 10.10 / 10.25 |

- Depth 0: the F32 split is faster than split off in **every round and in every position-matched pair** (first run of a round against first, second against second):
  +1.9 % to +3.2 %, median +2.2 %. It is also faster than the F16 split in every pair (+1.0 to +1.8 %): the dedicated scan kernel reads the router as vec4 with 16 loads
  in flight per lane, where the generic F32-weight GEMV does scalar loads.
- Depth 4096, before the box throttled (rounds A1, A2 and B1; the second "split off" run of A2 is already the throttle onset and is discarded): split off 27.58-28.09,
  F32 split 27.98-28.32 in five of six runs (+0.8 to +2.5 % against the split-off runs of the same round) and 26.63 in the sixth (B1, second F run; its neighbours in
  run order were 28.32 and 27.67, so it reads as a transient, but it is a run where the F32 split was slower and it is reported as such). So at depth 4096 the F32 split
  was **not** faster in literally every run.
- Rounds A3 and B2-B4 are discarded for ranking: this is the slow state of 2.12.4 again (the model starts at 28-33 tok/s and falls to ~10 within a minute while other
  sessions compile; in that state the GPU timestamps themselves stretch, 78-86 ms per token of GPU time against ~30). In the fully throttled round B4 the three arms are
  equal within noise (10.00 / 10.47, 9.77 / 10.02, 10.10 / 10.25).
- Throttled state, arms alternated every 8 tokens inside one 1,536-token decode (`Bench_RouterLevers_Interleaved`), F32 split against split off, mean (median):
  depth 4096 1.017x (1.045x) over the first 384 tokens at 18.5 tok/s and 1.012x (0.986x) over the rest at 10.3 tok/s; depth 16 1.027x (1.032x) at 9.4 tok/s and
  0.958x (0.981x) at 9.8 tok/s (the F16 split reads 0.955x in that same window, so it is the window, not the logit format). Read: no resolvable difference in the
  throttled state, between -4 % and +3 % on means.
- Stage profile in the throttled state, depth 16, one process per arm (`DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1 bench -p 16 -n 64 -r 2`, GPU ms per token): `moe_route`
  **22.4 with the one-dispatch router, 3.5 with the split** (28 routers per token); the GPU totals were 85.7 and 78.2. The one-workgroup router is one of the two
  kernels that stretch most in the slow state (2.12.4), and the split removes it from that list. The two processes ran one after the other on a drifting box, so the
  totals are indicative only (tg64 medians 10.8 and 10.5 tok/s, both inside the drift).
- Decision: the split router with F32 logits is now **on by default for decode and chunks of up to 8 rows** (bit-identical output; faster in every round at depth 0 and in five of six pre-throttle runs at depth 4096; no resolvable difference once the box throttles).
  It is a default change and is flagged as such in the PR.
  `DOTLLM_NEMOCHONK_VK_ROUTE_SPLIT=0` restores the one-dispatch router; `DOTLLM_NEMOCHONK_VK_ROUTE_LOGITS=f16` / `f32gemv` select the measurement forms. The kernel
  relies on one 64-lane subgroup per workgroup, so the default only applies on wave64 devices (the 8060S); any other device keeps the one-dispatch router. Prefill
  chunks above 8 rows keep the one-dispatch router (not measured for speed; bit-identical there too when forced with `=all`).
- Tests: `NemoChonkVulkanDecodePathTests.SplitRouterF32_*` (tiny file, F16 and F32 activation arms: decode and prefill bit-identical; the GEMV-ordered store and an
  FMA-order mutant are NOT bit-identical on the F32 arm; dropped-term, reversed-quad and neighbour-logit mutants move the KL by 0.26-0.69) and
  `NemoChonkVulkanRealModelTests.SplitRouterF32_GreedyIdsAndLogitBits_AreIdenticalToTheOneDispatchRouter` (real model; the F16 form must give another hash).
- Stage profile at depth 16,400, default path (split on), still in the throttled state (`DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1 bench -p 16 -n 32 --depth-list 16384 -r 1`,
  one run, 9.5 tok/s, GPU ms per token, total 123.8): `hc_read` 28.7 (72 dispatches, 23 %), `ssm_qkv` 25.9 (21 %), `lm_head` 12.8, routed experts down 7.1 / up 3.4,
  `attn_mqa` 6.2 (8), `attn_indexer` 6.1 (8), shared expert 5.8 / 5.3, `moe_route` 4.8 (28; it was 16.5 with the one-dispatch router in the 2.12.4 profile),
  `ssm_scan` 3.1. Same caveat as 2.12.4: one profile on a throttled box names where to look, it does not rank levers; stage attribution also shifts between
  neighbouring stages when dispatches overlap (`ssm_qkv` read 9.9 and 22.7 in two depth-16 profiles minutes apart). `hc_read`, 72 one-workgroup dispatches per token, is
  the largest line again and is the next thing to check in a quiet session. External reference for the depth target (third party, Linux RADV llama.cpp, not measured
  here): ~27 tok/s decode after a 36k prompt, 575-615 tok/s prefill. No new kernel work was started on these.

#### 2.12.7 Decode at depth: split indexer, four-wave MQA (#2517 round 5)

Source: issue #2517, 2026-12-31 night / 2027-01-01. Same model, GPU and llama.cpp build (`bbc3aab (179)`) as 2.12.1. ResourceLock `gpu` held for every run and `cpu`
for the timed ones; the box was shared (other agents' builds, a container runtime using about one core throughout), and it **throttles**: after roughly 60-90 s of
continuous GPU work a dotLLM decode drops into a state where single steps take 2.4x as long (39 ms and 95 ms steps interleave, then every step is slow; ACPI zone 95-97 C).
Means over a 128-token rep are therefore not comparable between processes. Two instruments are used instead: an **interleaved A/B inside one decode** (below), and, for
the CLI rounds, the per-step log (`DOTLLM_BENCH_STEP_LOG`) with the median step of each rep and the count of slow steps.

**Why decode slows with depth (the question 2.12.6 left open).** Stage profiles at depth 16, 4,112 and 16,400 in one quiet session (`DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1
bench -p 16 -n 64 -r 2`, one process per depth, GPU ms per token): totals 31.56 / 40.12 / 44.70. `ssm_qkv` 8.15 / 8.23 / 8.36 and `lm_head` 3.85 / 3.97 / 3.96 are
**flat**; `hc_read` reads 3.83 / 6.78 / 2.73, which is attribution, not cost: its first stamp follows the third split submit and absorbs the idle gap and the tail of the
attention dispatch before it (`attn_mqa` + `hc_read` together grow by 6.3-6.8 ms at both depths). The 16K profile quoted in 2.12.6 (`hc_read` 28.7, `ssm_qkv` 25.9,
`lm_head` 12.8 of 123.8 ms) was the throttled state, in which every stage is stretched about 2.4-3x, plus that attribution. The real depth costs are two kernels:

- `attn_indexer`: 0 -> 1.42 -> 5.83 ms per token (8 attention layers), linear in the visible keys, because ONE 64-lane workgroup scores every key of a row. Above
  20,928 keys the score cache no longer fits its 32 KB of shared memory and the kernel falls back to the 5-pass recompute body: 3.16 ms per selection at 36,016 keys,
  about 25 ms per token.
- `attn_mqa`: 0.14 -> about 4-6.5 ms per token once the indexer list is full (2,048 keys), constant beyond that.

llama.cpp's Vulkan backend (read for reference, not used as an oracle) scores the indexer with one workgroup per 64 keys x 8 tokens into an F32 score tensor
(`lightning_indexer.comp`), then selects (`topk_radix_select.comp`) and compacts; that is why its decode is flat with depth.

**What changed.** Both new kernels give the bits of the kernels they replace, apply to chunks of up to 8 rows (decode, small-row verify) and are on by default:

1. **Split indexer** (`nemochonk_indexer_keys` + `nemochonk_indexer_pick`; `DOTLLM_NEMOCHONK_VK_INDEXER_SPLIT=0` restores the one-workgroup kernel). Dispatch 1: one
   workgroup per 256 keys computes each key's exact F32 score (the same `precise` routine, now in `nemochonk_indexer_score.glsl`) and stores only its monotone **16-bit
   order key**. Dispatch 2: one 256-lane workgroup per row runs the two radix passes over the stored keys, re-scores in F32 only the keys of the boundary bin (list of
   up to 2,048 in shared memory) and writes the ascending selection. No F32 score is stored. Storage: **2 B per visible key per row**, in one scratch buffer shared by
   the 8 attention layers and overwritten by each: 8.2 KB live per decode token at 4K, 32.8 KB at 16K, 72 KB at 36K; allocated `min(chunk, 8) x KV capacity x 2` B
   (131 KB at an 8,192-token capacity). With more than 2,048 keys in the boundary bin the pick kernel re-scores per key (slow, correct); real decodes sit at a few
   boundary keys (2.12.2).
2. **Four-wave MQA** (`nemochonk_mqa_mw`; `DOTLLM_NEMOCHONK_VK_MQA_WAVES=0` restores the one-wave kernel). 256 lanes per (head, row) instead of 64: the indexer list is
   staged once in shared memory, the scores use four waves, and P.V is one pass with one value word per lane (the one-wave kernel walks the 2,048-key chain twice per
   lane). The softmax sum is reduced from one subgroup in the one-wave kernel's order, so the result is bit-identical; the host takes the kernel only where the
   subgroup size is 64 and 18,688 B of shared memory are available. Nothing is stored (shared memory only).

Kernel timings (test rig, 64 dispatches back to back, production shape, us per dispatch, two to three alternating pairs):

| kernel | 4,112 keys | 16,400 keys | 36,016 keys |
|---|---|---|---|
| indexer, one workgroup (LDS score cache; recompute body at 36K) | 139 | 570-574 | 3,157-3,164 |
| indexer, split (keys + pick) | 74-78 | 92-97 | 122-123 |
| indexer NearTies fixture (8 % of the keys in the boundary bin), one workgroup / split | 160 / 95-105 | 689-691 / 215 | 3,265-3,303 / 3,152-3,178 (about 3,000 boundary keys: over the list, per-key path) |
| MQA, list of 2,048 of 16,400 keys, K / V cycling over 8 layers' buffers: one wave / four waves | | 486-493 / 331-352 | |

**Interleaved A/B on the real model** (`NemoChonkVulkanRealModelTests.Bench_DepthLevers_Interleaved`: one prefill per depth, then the arms take turns on the same
growing sequence in blocks of 24 greedy steps, order O N I M M I N O, six rounds; the figure is the block's median step in ms, forward only). O = one-workgroup indexer
+ one-wave MQA (the previous default), N = both new kernels (the new default), I = split indexer only, M = four-wave MQA only. Rounds before the box throttled:

| depth | O | N | I | M | N over O per round |
|---|---|---|---|---|---|
| 16 (six rounds) | 30.85-37.45 | 30.49-35.57 | 30.99-34.79 | 30.53-34.78 | 0.99-1.03 (no resolvable difference) |
| 4,096 (rounds 0-3) | 35.62-40.55 | 32.40-35.12 | 34.94-37.14 (one block 46.54) | 33.02-35.91 | 1.06-1.17 |
| 16,384 (rounds 0-2) | 38.40-41.38 | 32.43-34.67 | 34.34-37.17 (one block 41.82) | 36.48-38.10 | 1.18-1.19 |
| 36,000 (rounds 0-1) | 60.64-61.04 | 33.16-33.92 (one block 48.96) | 35.08-36.07 (one block 40.86) | 58.72-58.99 | 1.47-1.81 |

- In the first, unthrottled round of each depth the new default takes **30.5-31.0 / 32.4-32.9 / 32.4-32.6 / 33.2-33.9 ms per token at depth 16 / 4K / 16K / 36K**
  (32.5 / 30.6 / 30.8 / 29.8 tok/s): decode is flat to within 3 ms from 0 to 36K. The previous default took 30.9-31.6 / 35.7-40.6 / 38.4-38.9 / 60.6-61.0.
- Once throttled (later rounds, every step slow) the ratio survives at 36K (O 117.6-118.9 vs N 91.2-91.9 ms, 1.29x) and shrinks to 1.07x at 4K and 16K (O 83-96 vs
  N 75-90), single rounds between 0.86 and 1.07 while the state was changing.
- The in-test prefill to each depth (one `Forward` of the whole prompt, 512-row chunks, untouched by this work) ran at 505 tok/s to 4,096, 429 to 16,384 and 368 to
  36,000, the last two partly throttled.

**CLI rounds with llama.cpp** (`bench --device vulkan -p 16 -n 128 --depth-list D -r 2..3`, one process per arm and depth, 30 s idle and a cool-down to 78-80 C
before each; llama.cpp `llama-bench -ngl 99 -p 0 -n 128 -d D -r 2..3`; "old" = the same build with `DOTLLM_NEMOCHONK_VK_INDEXER_SPLIT=0
DOTLLM_NEMOCHONK_VK_MQA_WAVES=0`). Two rounds at 4K, three at 16K, one at 36K and one at depth 0 (dotLLM only in the third 16K round and at depth 0; that round started from a cooler box, 55-66 C). Per rep: median step in ms from the step log (warm-up rep included), `T` marks a rep with
throttled steps; the tok/s in brackets is what `bench` printed (median of the timed reps).

| depth | dotLLM old, median step per rep | dotLLM new, median step per rep | llama.cpp Vulkan tg128 |
|---|---|---|---|
| 0, one round | 29.20, 29.07, 29.37 (34.1 tok/s) | 29.14, 28.98, 29.36 (34.1 tok/s) | not run |
| 4,096, round 1 | 34.53, 34.40, 34.36, 34.41 (29.0 tok/s) | 32.36, 32.05, 32.12, 32.17 (31.0 tok/s) | 27.43 +/- 1.23 |
| 4,096, round 2 | 34.32, 34.33, 34.30 (29.1 tok/s) | 32.17, 32.02, 32.10 (31.1 tok/s) | not run |
| 16,384, round 1 | 38.70, 38.89, 93.89 T (18.7 tok/s, best 24.2) | disturbed (60 % CPU from another job at the start): 39.58, 44.54 T, 94.15 T (16.8, best 20.8) | 28.17 +/- 1.06 |
| 16,384, round 2 | 40.77, 40.42 T, 96.29 T (14.3 tok/s, best 17.8) | 34.26, 35.17 T, 94.54 T (19.1 tok/s, best 26.4) | 28.33 +/- 0.91 |
| 16,384, round 3 (`-r 1`) | 40.13, 40.11 (24.8 tok/s) | 36.80, 36.58 (27.2 tok/s) | not run |
| 36,000, one round | 60.79, 117.44 T, 118.99 T (8.69 tok/s) | 38.61 T, 93.90 T, 94.85 T (10.8 tok/s) | 14.64 +/- 2.49 |

- 4K, no throttling in any rep: new / old = **1.07x** both rounds (31.0-31.1 against 29.0-29.1 tok/s); new / llama.cpp = 1.13x on the one llama.cpp run of this
  session (27.43; it measured 29.5-29.7 in the 2.12.2 session, which would make it 1.05x). It was 0.91-0.94x at 2.12.3.
- 16K: unthrottled reps 34.3-36.8 ms (27.2-29.2 tok/s) new against 38.7-40.8 ms (24.5-25.8 tok/s) old, **1.09-1.19x** within a round; llama.cpp 28.2-28.3 tok/s, so
  new / llama.cpp is **0.96-1.03x** on unthrottled reps, from 0.70-0.71x at 2.12.2. In rounds 1 and 2 no dotLLM process finished its two timed reps unthrottled, so
  the printed medians there (16.8-19.1 new, 14.3-18.7 old) are the throttled mix and are below llama.cpp's 28; round 3, from a cooler box, printed 27.2 and 24.8.
- 36K: the 36,000-token fill already throttles the box for every engine. Throttled steps: 93.9-94.9 ms new against 117.4-119.0 ms old (**1.24-1.25x**, 10.8 against
  8.69 tok/s); llama.cpp 14.64 +/- 2.49 in the same state, so dotLLM is 0.74x there. Unthrottled (interleaved table) the new default is 29.8 tok/s at 36K.
  The third-party Linux RADV figure (about 27 tok/s after a 36k prompt) was not reproduced by either engine on this box in this session.
- After a llama.cpp run the next dotLLM load took 415-489 s instead of 30-54 s (the file cache is rebuilt); those loads are untimed and excluded.
- Depth 0: 34.1 tok/s for both arms (the new kernels do nothing measurable below the 2,048-key list). No llama.cpp arm at depth 0 in this session, and llama.cpp ran
  in one round at 4K and 36K and two at 16K (each llama.cpp run was followed by a 7-8 minute dotLLM reload).

**Prefill** (untouched by this change: chunks above 8 rows keep the old kernels). One block per engine, dotLLM first, not alternated: dotLLM `bench -p 512 -n 8 -r 2`
724-750 tok/s and `-p 6144` 627-629 tok/s; llama.cpp `llama-bench -p 512,6144 -n 0 -r 2` 603.00 +/- 7.81 and 566.16 +/- 1.59. That is 1.20-1.24x at pp512 and 1.11x at
pp6144 in this one session; earlier sessions ranged 0.80-1.07x at pp512 (2.12), so treat it as one more sample, not a new ratio. The third-party Linux RADV figure
for llama.cpp is 615 tok/s at 6k.

**Quality.**

- Logit bits: `DepthKernels_GreedyIdsAndLogitBits_AreIdenticalToTheOneWorkgroupKernels` (real model, depth 4,096, 24 greedy steps): the same FNV-1a hash over every
  logit bit for O, N, I and M (`7D780BDDDD928BB3`), 192 split selections and 192 four-wave dispatches taken; a halved top-k gives another hash
  (`6A5BDE4B76E032D4`), the same through both indexers, so the 24 steps do see the selection.
- KL against the llama.cpp CPU oracle, default path: 1.524e-3 at ctx 512 x 8 (top-1 98.53 %) and 1.075e-3 at ctx 4096 (top-1 98.09 %), gate 0.0389, unchanged from
  2.12.6. That test scores 512-row chunks, which keep the old kernels, so it cannot see this change. `Kl_DepthKernels_EightRowChunks_EqualTheOneWorkgroupKernels`
  scores the ctx-4096 oracle in 8-row chunks, where every chunk takes both new kernels (2,048 split selections, 4,096 four-wave dispatches): mean KL
  0.0012431567462552202 with the new kernels and 0.0012431567462552202 with the old ones (max 0.3537, top-1 97.997 % both).
- Greedy ids: capital / count / code 48 / 48 against the CPU host; story 17 / 48 against the CPU host and 48 / 48 against llama.cpp (the CPU host's recorded near-tie).
- Kernel tests with mutants (`NemoChonkVulkanDecodeKernelTests`): `IndexerSplit_BitIdenticalToRecomputeKernel_AndMutantsFail` (0 of top-k differ in every case, 1-8
  rows; nine wrong forms each change the selection: 4 to 57 cases each, the rarest, a list-capacity form, in 1) and `MqaFourWave_BitIdenticalToOneWaveKernel_AndMutantsFail`
  (27 cases over three activation arms and head dims 256 / 512 / 100 / 8; 0 output words differ; a softmax sum reduced in another order changes 479-2,123 of 4,096
  words on the F32 arm and 1-8 words on most F16 cases, the other three wrong forms change nearly every word).

**Refuted in this round** (measured, not shipped):

- *More K / V loads in flight per lane* (eight keys, both value words in one pass, still one wave per head): 526-536 us per dispatch against 318-320 us for the
  shipped one-wave kernel in the hot test.
- *Several query heads per workgroup* (two or three heads share each K / V load, F32 scores in shared memory): 503-523 us (two heads) and 489-536 us (three) against
  430-447 us for one head per workgroup, K / V cycling over 8 layers' buffers. The kernel is not bound by the bytes it reads; it is bound by the length of the serial
  load chain per wave, which is what the four-wave kernel shortens.
- *`hc_read`, `ssm_qkv`, `lm_head` as depth costs*: flat with depth in a quiet session (above). No kernel work was done on them.

**Open.**

- The throttled state is now the larger effect on a long decode. dotLLM runs reached it after 60-90 s of continuous work (zone 95-97 C); llama.cpp's 4K and 16K
  runs ended at 87-92 C with a spread of 0.9-1.2 tok/s, and its 36K run was throttled too (14.64 +/- 2.49). The bench process used 0.03-0.28 of a core while
  running, so it is not host spinning. A dotLLM run is longer before its timed reps (a 30-100 s depth fill, then a warm-up rep); whether that alone explains the
  earlier onset, or dotLLM draws more GPU power per token, was not separated. Until it is, a printed tg128 at 16K and beyond on this box measures the throttle as
  much as the kernels. 2.12.8 refutes the fence spin as the cause (block-always, spin-always and the default all throttle after 58-108 s from a hot start and none does in 130 s from a cool start), so the start temperature is the variable.
- Prefill chunks (more than 8 rows) keep the one-workgroup indexer and the one-wave MQA; the long-prompt prefill rate falls with depth (above) and was not worked on in
  this round.

#### 2.12.8 Thermal throttle A/B (fence spin) and a quiet-session comparison (#2517 round 6)

Source: issue #2517, 2027-01-01, after the review of PR #2540. Same model, GPU and llama.cpp build as 2.12.1 (`bbc3aab (179)`); dotLLM `origin/dev` `059facba0`
(Release CLI, PR #2540 merged), the dotLLM rows say `issue2517-059facba` in the CSV. ResourceLock `gpu` held for every run. The box was shared with an idle WSL VM (`vmmem`, 12 GB), Docker and two desktop processes; a top-CPU census before and after
each block showed the same processes and no foreign GPU work, but per-run CPU contention was not measured.

**A. Does the decode-step fence spin cause the throttle? No.** Hypothesis (from the PR #2540 review, 3.1): `SubmitContext.WaitForFenceAdaptive` spins a full core on
`vkGetFenceStatus` whenever the wait EMA is under 40 ms, the unthrottled nemochonk step is 31-35 ms, so the host heats the shared package during exactly the unthrottled phase.
Switch: `DOTLLM_VK_SPIN_WAIT` = `0` (always block) | `full` (always spin) | `auto` (default: spin while EMA < 40 ms). Method: `bench --device vulkan -p 4096 -n 4000 -r 1 --warmup 0`
(4,096-token tiled prompt, then 4,000 greedy steps, so ctx 8,096 of the 8,192 capacity), one process per run, `DOTLLM_BENCH_STEP_LOG` for per-step ms, a 2-3 s sampler for the
bench process's CPU time, the ACPI zone (`\Thermal Zone Information` performance counter, no install needed; CPU package power is not readable without a tool and was not
taken) and `% Processor Performance`. Arms rotated per round (0 / full / auto, full / auto / 0, auto / 0 / full), 60-150 s idle before each run, and model loads of
25-390 s (the 55 GB file is re-read when it has left the page cache) between runs. Onset = the first 20-step window whose median is 1.5x the first 200 steps' median.

| arm | round | zone C before launch / at decode start | median step ms, first 60 s | median step ms after 120 s | onset of the slow state | max zone C | bench CPU cores, first 60 s | tok/s over the run |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 58 / 72 | 33.0 | n/a (ended at 133 s) | none in 133 s | 88 | 0.08 | 30.1 |
| full | 1 | 67 / 84 | 32.6 | 89.7 | 108 s | 98 | 0.99 | 21.5 |
| auto | 1 | 71 / 84 | 32.7 | 91.3 | 84 s | 98 | 0.88 | 17.4 |
| full | 2 | 71 / 85 | 32.6 | 91.1 | 80 s | 98 | 1.01 | 16.8 |
| auto | 2 | 69 / 82 | 32.8 | 90.8 | 103 s | 98 | 1.01 | 20.1 |
| 0 | 2 | 71 / 84 | 33.1 | 93.0 | 87 s | 98 | 0.07 | 17.7 |
| auto | 3 | 71 / 85 | 33.2 | 94.7 | 58 s | 99 | 0.82 | 14.8 |
| 0 | 3 | 59 / 74 | 32.4 | n/a (ended at 131 s) | none in 131 s | 91 | 0.07 | 30.6 |
| full | 3 | 59 / 73 | 32.1 | n/a (ended at 129 s) | none in 129 s | 90 | 1.01 | 31.0 |
| auto | 4 | 59 / 73 | 32.4 | n/a (ended at 130 s) | none in 130 s | 90 | 0.99 | 30.8 |

- **The arm does not decide it; the soak does.** Every run that started from a hot box (zone 67-71 C before launch, 82-85 C when decode began) went into the 2.4-2.9x state
  (steps 89.7-94.7 ms against 32.1-33.2) after **58-108 s** of decode, in all three arms: block-always (`0`) at 87 s, always-spin (`full`) at 80 and 108 s, `auto` at 58, 84 and 103 s.
  Every run that started from a cool box (zone 58-59 C before launch, 72-74 C at decode start) ran its 129-133 s of decode **unthrottled in all three arms**, including
  `full`, which spins one whole core (1.01 cores) for the entire run, and `auto`, which spins (0.99 cores) until the EMA crosses 40 ms (it did not).
- The unthrottled step is the same in every arm within the noise: first-60-s medians 32.1-33.2 ms (`0` 32.4-33.1, `full` 32.1-32.6, `auto` 32.4-33.2). Block-always costs 0-2 %
  of the step (33.0 / 33.1 / 32.4 against `full` 32.1-32.6), inside the run-to-run spread, and the earlier 1.3 ms wake-up measurement (4 % of a 33 ms step) is the upper bound.
- Spinning is therefore **not** what heats the package: one core at full clock for 130 s from a cool start did not bring the onset forward into that window. What is measured
  is that a second run started within minutes of a throttled one (the box has not returned to 58 C) throttles within 1-2 minutes whichever wait policy it uses. The cool runs stop at
  129-133 s, so this does not show whether spinning moves a cool-start onset later than about 130 s: the 4,000-step budget was too short for that, and the box idle floor is 59-71 C
  depending on what else has run.
- **Verdict: refuted as the cause; no code change, no PR for it.** `auto` stays the default (the comment at `WaitForFenceAdaptive` records Tev1-4B decode 48.7 -> 55.1 tok/s and Qwen3.6-35B-A3B 39.7 -> about 44 from spinning; not re-measured here). The
  number to take from this round is the start temperature: quote a figure for this model at depth as "from a cool box" or "from a hot box", and expect the hot state after about 1-2
  minutes of continuous GPU work.

**B. Quiet-session comparison with llama.cpp Vulkan.** dotLLM `bench --device vulkan` against `llama-bench -ngl 99` (`bbc3aab (179)`, `C:\Development\llama.cpp-nemochonk\build-vk`,
no `-fa` flag, the build's default). One round per row unless noted, dotLLM first, each run started from a zone temperature of 59-66 C (waited for, up to 400 s; the after-run
temperature is recorded in the census files). dotLLM pp512 used `--random-ids` (llama-bench's stream); pp6144 and 36K prefill are the tiled seed (no random-id option with a depth,
and not like for like on a MoE: see the prompt-source note at the top of this page); decode at depth is the depth prefix then 128 greedy steps. "Throttled?" = any step in the
timed decode above 1.5x the first steps (dotLLM: step log; llama.cpp: a +/- 0.00 spread from `-r 1` says nothing, so read the zone temperature instead).

| figure | dotLLM | llama.cpp Vulkan | dotLLM / llama.cpp | external (RADV, Ubuntu, similar hardware) |
|---|---|---|---|---|
| pp512 (random ids, `-r 2`) | 607.2 | 660.75 +/- 9.22 | 0.92 | - |
| tg128, depth 0 | 33.54 (median of 2) | 31.31 +/- 0.22 | **1.07** | 26-30 (single chat) |
| pp6144 (tiled seed, dotLLM timed rep 560.7, its warm-up rep 602.1) | 560.7-602.1 | 636.46 +/- 2.12 | 0.88-0.95 | about 615 |
| tg128 after a 6,144-token depth | 31.03 | 28.32 | **1.10** | - |
| tg128 at 16,384 depth | 27.63 | 28.83 | 0.96 | - |
| pp36000 (tiled seed, one rep) | 429.95 | 452.31 | 0.95 | about 575 |
| tg128 after 36,000 tokens | 27.99, unthrottled (the 84 s fill took the zone 63 -> 83 C; the timed decode was 4.6 s) | 23.49, a 624 s process (zone 73 -> 91 C after: its own fill plus a full warm-up fill, so hot) | 1.19, **not like for like** | about 27 |

External column: single chat 26-30 tok/s; 4 concurrent chats about 17 tok/s each (about 65 total); prefill about 615 tok/s at 6k and 575 at 36k; about 27 tok/s decode after a 36k
prompt. Those come from a third party and were not reproduced here; the local llama.cpp is the like-for-like comparator.

- **Not run: a second interleaved round.** Only one round per row was taken (the plan was two): the box-throttle experiment in A used most of the session, each 55 GB load took up to 6.5 min off a cold page cache, and the 624 s llama.cpp 36K decode used the rest of the lease. The ratios above are single samples; llama.cpp's pp512 has swung 30 % between sessions on this box (2.12), so read 0.92x as 0.8-1.07x.
- **4-way serving was not run.** The nemochonk llama.cpp fork tree has `llama-bench` and `llama-perplexity` only (no `llama-server` target built) and a build would have taken
  the CPU and disk the timed blocks needed (C: had about 25 GB free, floor 20), so there is no `-np 4` arm; the dotLLM `serve --no-ui` arm was also cut for time. Both stay open on #2517.
- Throttling: no dotLLM decode window in this block had a slow-state step (step logs: one to two isolated steps above 1.5x, max 277 ms once); llama.cpp has no per-step log, so its throttle state is read from the zone only. Zone temperatures before / after each block, from the census: dotLLM pp512/tg128 61 -> 70 C; llama.cpp pp512/pp6144/tg128 61 -> 76 C; dotLLM
  depth 6K/16K 60 -> 85 C; dotLLM pp6144 66 -> 78 C; llama.cpp depth 6K/16K 60 -> 77 C.
#### 2.12.9 Concurrent serving (#2517, #2571)

Source: 2027-01-01, dev `556620d23` (Release), ResourceLock `gpu` held, no other model resident. `dotllm serve <gguf> --no-ui --device vulkan --ctx-size 4096 --keep-alive 7200`
(model loaded once, all arms against one process), client: one streaming `/v1/chat/completions` per stream, 200 max tokens, temperature 0, distinct short prompts (the
model emits reasoning_content first; both kinds of delta are counted). Each arm started from an ACPI zone of 60.9-61.9 C (Thermal Zone Information counter, waited to
<= 62 C before every arm); zone at the end of an arm 67.9 C (1 stream) to 79.9 C (8 streams). No arm throttled: per-stream decode stayed 33.7-34.4 tok/s in all of them.
The external reference (stock llama.cpp Vulkan, 1 stream 26-30 tok/s, 4 streams about 17 tok/s each, about 65 total) was measured by someone else on a different OS and
driver: it is a target, not a same-box comparison.

| concurrent | total tok/s, round 1 / 2 | per-stream end-to-end tok/s (round 1) | first token of the 1st / last stream |
|---|---|---|---|
| 1 | 32.1-32.9 / 33.1 | 32.9-33.1 | 0.25 s |
| 2 | 32.9 / 32.95 | 33.0, 16.5 | 0.25 s / 6.3 s |
| 4 | 32.8 / 32.8 | 33.0, 16.5, 11.0, 8.2 | 0.25 s / 18.5 s |
| 8 | 32.6 / 32.7 | 32.9, 16.4, 10.9, 8.2, 6.5, 5.5, 4.7, 4.1 | 0.26 s / 43.1 s |

- **Requests are serialised.** `ServerState._requestGate` (`SemaphoreSlim(1,1)`) is held for a whole generation; `/health` says `"slots":1`, the banner "Single-request mode"; the
  log has `req#N acquired the server lock after 6.0s / 12.1s / 18.3s`. Total throughput is the single-stream 33 tok/s at every concurrency: 0.5x the 65 tok/s reference at 4 streams.
- **The scheduler is not involved**: `VulkanNemoChonkTransformerModel` declares `RequiresPerSequenceState` but not `SupportsThreadedSequenceState` and has no `ForwardBatch`, so
  `ServerStartup` never builds the Vulkan scheduler for it (and `ContinuousBatchScheduler.EffectiveMaxActive` would clamp it to 1 sequence anyway).
- Outputs at concurrency 4 and 8 are byte-identical to the same prompts run alone. That is the expected result of serialisation and says nothing about batched-row parity.
- Per extra stream at ctx 4096: 40 MiB K/V/indexer cache (1280 B per token per attention layer, 8 layers, F16) + 30 MiB F32 recurrent state = about 70 MiB.
- Fix and estimate (about 3-5 days; expected total about 1.3-1.7x one stream at 4 streams, an estimate): #2571.
- Not measured: a long-prompt mix, streams with different lengths, tray/UI clients.

### 2.14 Neutrino-2 (Inkling-2-Mini) on Vulkan vs the NVFP4 GGUF, Strix Halo

Source: issue #2509 (phase 2 of #2494), 2026-12-30. Same session, same process family, ABBA (NVFP4, Neutrino-2, Neutrino-2, NVFP4), each arm loaded fresh, one warm-up
pass discarded, 3 repetitions. `Neutrino2VulkanTests.Bench_Pp512Tg128_AgainstNvfp4Reference` (`DOTLLM_N2_BENCH=1`): pp512 = one 512-token forward with last-row logits;
tg128 = 128 single-token forwards after a 64-token prefill; fixed token ids (no sampling). Strix Halo 8060S, ResourceLock `gpu` held. There is no llama.cpp comparator:
it cannot read the Neutrino-2 container.

| arm | pp512 tok/s | tg128 tok/s | weights through DirectStorage |
|---|---|---|---|
| Inkling-2-Mini NVFP4 GGUF (dotLLM Vulkan) | 98.5-103.4 | 30.1-31.0 | 17,497 MB |
| Neutrino-2 (dotLLM Vulkan, #2509) | 41.9-42.9 | 21.8-22.1 | 4,792 MB |

Neutrino-2 is 0.41x / 0.72x of the NVFP4 file at the same code. The kernels are untuned (workgroup-per-row GEMV, no cooperative matrix, no expert-grouped prefill),
so this is the floor, not the ceiling.

### 2.15 Logits readback from HOST_CACHED memory: Olala, Inkling-2, Neutrino-2 (#2523)

Source: issue #2523, 2026-12-31. `VulkanHostReadbackTests.Bench_ReadbackAb` (`DOTLLM_READBACK_AB=1`): ONE loaded model, the logits buffer re-allocated between 128-token decode
runs as "before" (`VulkanDevice.TestForceUncachedReadback`: the plain `HOST_VISIBLE | HOST_COHERENT` type the hosts used until now, write-combined on this driver) or "after"
(`AllocateHostReadback`, `HOST_CACHED`), order B A A B x 3 after a warm-up of both arms, so session drift lands on both. tg128 = 128 single-token forwards after a 64-token prefill,
fixed ids. The readback column is `VulkanDevice.DownloadStats` (map + copy + unmap per decoded token). Strix Halo 8060S, ResourceLock `gpu` and `cpu` held. No llama.cpp arm: this is an
A/B of one buffer's memory type.

| model | before tg128 tok/s | after tg128 tok/s | readback ms/token before | after |
|---|---|---|---|---|
| Olala v1.0-mini-7A1B q8_0-safe2 (vocab 151,936) | 57.7-58.5 | 67.1-69.3 (**+17-18 %**) | 2.31-2.36 | 0.05-0.06 |
| Neutrino-2 (vocab 200,058) | 17.6-18.0 | 18.5-18.8 (**+4-5 %**) | 2.32-2.40 | 0.06-0.07 |
| Inkling-2-Mini NVFP4 GGUF (vocab 200,058), fresh process | 13.4-13.6 | 13.8-14.6 (+3-8 %, median +5.5 %) | 2.37-2.48 | 0.06-0.07 |

- The saving is a constant 2.3-2.4 ms per decoded token (0.6-0.8 MB of logits at ~300 MB/s from write-combined memory against ~12 GB/s cached), so the gain scales with the
  model's decode rate. The arms never overlap for Olala and Neutrino-2 (6 runs each).
- Logits are bit-identical across the two memory types (24 greedy steps per model, FNV-1a over every logit bit, `RealModel_Decode_ReadsNoUncachedByte_AndGreedyIdsAreUnchanged`).
- **Absolute level, read with care.** In this session the 17.5 GB NVFP4 model ran at about half its 2.14 figure and Neutrino-2 at about 0.8x, on both this branch and `origin/dev`: the 2.14 bench
  (`Bench_Pp512Tg128_AgainstNvfp4Reference`) gave, on this branch, NVFP4 pp512 66.5-74.9 / tg128 23.9-27.0 on its first load and 52.4-55.2 / 12.2-13.8 on its fourth, Neutrino-2 25.8-35.1 / 17.0-18.3;
  on `origin/dev` (`0aca02402`) right after, NVFP4 84.8-85.9 / 20.7-24.8 then 41.9-44.8 / 12.4-12.7, Neutrino-2 24.3-32.7 / 15.3-16.8 (a CPU build ran in another session during both). A fresh
  process starts NVFP4 at 27 tok/s and settles at 13-14 within a minute. The A/B above is inside that state (the Inkling-2 row is the settled state), so the ratios stand and the absolute numbers
  do not replace 2.14. See "Needs re-measure".
- Also moved to `HOST_CACHED` (not benchmarked here, no model-level A/B): the staging buffer `VulkanDevice.Download` uses for a buffer the host cannot map (every device-local
  buffer on this box: MTP hidden rows, K/V snapshot reads, vision / embedding outputs, routing captures), the DSpark drafter's token and logits buffers, the Mamba-3 `Proj`
  buffer (read back every layer of every forward), the Gemma 4 MTP and hidden-state stagings and the query-relevance accumulator.

### 2.16 Neutrino-2 on CUDA vs Vulkan, RTX 3060 (#2510)

Source: issue #2510 (phase 3 of #2494), 2027-01-01, host `framework` (RTX 3060 12 GB), branch `issue/2510-neutrino2-cuda` (its Vulkan code is `origin/dev` 9b4a8cce5; the released build
`dotllm-rel6989` is a second Vulkan arm). Same session, alternating arms, each arm a fresh process, greedy, fixed prompt. The card was shared with other agents: the figures below are from
runs with the lock list and `nvidia-smi --query-compute-apps` clean before and after; runs another process was seen to overlap were discarded (they read 25-33 pp / 8-14 tg on CUDA).
Nothing outside dotLLM reads the container here (the Fermion runtime comparison is phase 5).

`dotllm run <dir> --prompt-file ... -n 128 -t 0 --json`, 22-token prompt, 128 generated tokens, order Vulkan (release), CUDA, Vulkan (branch), CUDA, Vulkan (release):

| arm | prefill tok/s (22 tokens) | decode tok/s |
|---|---|---|
| Neutrino-2, dotLLM Vulkan (3 runs) | 21.3-27.5 | 13.8-15.0 |
| Neutrino-2, dotLLM CUDA (#2510, 2 runs) | 31.8-32.3 | 15.45-15.51 |

Longer prefill, CUDA only: 39.9 tok/s on a 197-token prompt (2 runs, decode 15.43-15.45). Test bench (`Neutrino2CudaTests.Bench_Pp512Tg128_CudaAgainstVulkan`, `DOTLLM_N2_BENCH=1`, one
warm-up discarded, 3 repetitions): pp512 41.4 / 41.2 / 41.0 and tg128 12.7 / 14.5 / 15.1 in one run, pp512 24.8 / 41.0 / 40.4 and tg128 13.5 / 15.4 / 15.5 in another (the low first
repetitions are unexplained; an overlap inside the run cannot be excluded). Through `dotllm serve` (chat template, thinking split): 35.3 tok/s prefill on 51 tokens, 15.5 tok/s decode.

- **Vulkan has no long-prefill figure on this card: it fails.** The 197-token prompt and the bench's 512-token forward end in `VK_ERROR_DEVICE_LOST` on the RTX 3060, on this branch and
  on the released build alike (4 of 4 attempts), so the defect predates this work. Not investigated here; the 22-token prompt runs.
- As first measured, CUDA was 1.03-1.12x Vulkan on decode and 1.2-1.5x on the short prefill. CUDA decode was flat at 15.5 tok/s (64.6 ms per token) while prefill cost 24-25 ms per token.

#### 2.16.1 Decode profile and fix (#2542, 2027-01-01, framework, RTX 3060, exclusive card: lock held, no foreign compute process before or after each run)

`Neutrino2CudaTests.Bench_Pp512Tg128_CudaAgainstVulkan` (`DOTLLM_N2_BENCH=1 DOTLLM_N2_BENCH_ARMS=cuda`), `DOTLLM_N2_CUDA_PROFILE=1` (stage-synchronised: every stage boundary syncs, about 620 syncs per decode
step, so the profiled total is above the unprofiled one) and `=split` (no sync; host enqueue against the final wait). The profile now reports launches per stage, drops the 64-token prefill and the
time between forwards, and splits softcap / download out of "embed".

Decode forward (128 forwards, 1773 launches each), ms per forward, before -> after the fix:

| stage | launches | before | after | us per launch (before -> after) |
|---|---|---|---|---|
| nf projections (q/k/v/rel/gate/o, attention) | 408 | 26.9 | 10.8 | 66 -> 26 |
| trellis gate/up (+SITU) | 48 | 15.0 | 14.9 | 312 -> 310 |
| mix + control + norm | 711 | 13.6 | 14.1 | 19 -> 20 (launch/sync bound) |
| r51 rotations | 248 | 8.6 | 8.8 | 35 |
| trellis down | 48 | 8.3 | 8.4 | 174 |
| conv + qk prep + attention | 208 | 4.5 | 4.5 | 22 |
| route | 48 | 3.5 | 3.5 | 73 |
| head (LM head, tiered vocabulary) | 2 | 2.9 | 2.9 | 1428 |
| post conv, download, embed, softcap, output norm | ~56 | 2.2 | 2.2 | |
| profiled total | 1773 | 85.4 | 70.0 | |

The same stage costs 7 us per token per launch inside a 128-token prefill chunk (915 us per launch for 128 tokens): the single-row nf kernel did about 9x the per-token work of the 8-row kernel. Cause: the nf level
table was a `__constant__` array indexed by the weight code; a data-dependent constant index serialises across the lanes of a warp (16 or 32 distinct addresses), and the 8-row kernel amortises that
over 8 tokens while the decode kernel does not. Fix: the 16 / 32 levels (and the head's nf4 / nf3 levels) are copied to shared memory at kernel start (bit-identical values, conflict-free: distinct banks).
This also speeds prefill (nf is 12% of a chunk).

Unprofiled split (`=split`, 128 decode forwards): before enqueue 35.3 ms + wait 29.2 ms (64.5 ms); after enqueue 28.6 + wait 22.8 (51.4 ms). The card is the bottleneck (the wait is the GPU catching up after the
host has queued all 1773 launches), and the host floor is about 16 us per launch on WDDM, so a graph or fewer launches is the next lever; the trellis stages (23 ms, 45% of the step) are gather-bound and are at their
prefill per-token value, which is the floor of the current kernels.

Interleaved, alternating worktrees (before / after / before, each a fresh process, one warm-up discarded, 3 repetitions each; ranges over the repetitions):

| arm | pp512 tok/s | tg128 tok/s |
|---|---|---|
| before (profile-only commit e10b75f03) | 40.2-40.7 (two runs) | 15.3-15.4 (two runs; 15.4-15.5 in earlier runs of #2510) |
| after (level tables in shared memory) | 42.3-42.8 (three runs) | 19.2-19.6 (three runs) |
| after, `DOTLLM_N2_CUDA_COMPOSITE=1` (clean A/B, the open item of 2.16) | 34.4-34.8 | 17.1-17.2 |

- Decode is +25% (64.6 -> 51-52 ms per token), pp512 +5%. framework is a functional-validation host: read the ratios, not the absolute figures.
- **The composite trellis table is slower on both phases on a clean card** (pp512 -18%, decode -11% against the fixed default): one gather of a 256 KB table misses L1 more than two dependent gathers of a 128 KB and a 4 KB table. It stays opt-in and off.
- Gates after the change (same run, exclusive card): KL vs the CPU host 1.236e-4 (mean), vs the Fermion runtime 0.01305 passage / 0.01066 held-out, chunked prefill vs token-by-token decode bit-identical (KL 0), greedy
  teacher-forced agreement unchanged, all 10 model-level kernel mutants still die; the kernel tests (61) pass.
- Not done (ranked by the profile): a CUDA graph for T = 1 (enqueue is 28.6 of 51.4 ms); fusing the 480 loop-controller launches and the 248 r51 launches; a faster trellis gather (shared-memory table slices).

- Memory: 4,821 MiB planned at the default chunk, 6,182 MiB free after the load (section "CUDA decoders" of NEUTRINO2_FORMAT.md).

#### 2.16.2 Decode as one CUDA graph (#2542, 2027-01-02, framework, RTX 3060, lock held; one foreign process (an idle resident model, 0% utilisation) held 4.3 GiB of the card throughout)

After 2.16.1 the GPU was the bottleneck (enqueue 28.6 ms, then 22.8 ms waiting), with 1,773 launches per decode step. Three changes were tried in this order; same bench and protocol as 2.16.1.

| change | default | decode launches | result |
|---|---|---|---|
| the single-row decode step recorded once as a CUDA graph and replayed per token (`DOTLLM_N2_CUDA_GRAPH=0` turns it off) | on | 1,773 -> 1 graph launch | bit-identical; 19.8 -> 27.3 tok/s |
| the loop controllers batched over grid z (`DOTLLM_N2_CUDA_FUSE=0` turns it off): 20 launches per looped visit -> 8 | on | 1,773 -> 1,485 eager | bit-identical; eager 19.8 -> 21.3 tok/s, under the graph +0.2 tok/s |
| trellis lane: all of a lane's table gathers issued back to back | reverted | | decode 27.5 -> 23.5, pp512 43 -> 37.6: the registers cost more occupancy than the instruction-level parallelism buys |

Interleaved before / after (each a fresh process, one warm-up discarded, 3 repetitions each; ranges over the repetitions and over three process pairs; "before" = both switches off = the 2.16.1 code):

| arm | pp512 tok/s | tg128 tok/s |
|---|---|---|
| before (graph off, fuse off) | 42.6-43.5 | 19.7-20.0 |
| graph only | 42.8-43.6 | 27.2-27.4 (two runs) |
| fuse only (eager) | 42.6-43.0 | 21.3-21.4 (two runs) |
| after (both on, the default) | 42.7-43.1 | 27.4-27.6 |

Decode is +38% (50.5 -> 36.4 ms per token); pp512 is unchanged (prefill never takes the single-row path). Unprofiled split (`DOTLLM_N2_CUDA_PROFILE=split`, 128 decode forwards): enqueue 28.6 ms + wait 22.8 ms before, enqueue 0.17 ms + wait 35.5 ms after: the host is out of the picture and the step is GPU time.

Stage profile (eager, stage-synchronised, fuse on; the graph cannot be profiled per stage): 1,485 launches per forward, mix + control + norm 711 -> 423 launches and 14.1 -> 9.9 ms, every other stage unchanged (trellis gate/up 14.8, nf 11.3, r51 9.2, trellis down 8.4, attention 4.9, route 3.7, head 1.9). The trellis kernels (about 23 ms of the 36 ms graph step, 64%) are now the floor of the current kernels: they cost the same per token as in prefill.

Why it is bit-identical: the graph replays the same launches with the same arguments, except the start position of the token, which `i2_qkprep` and `i2_attn` read from a device word when one is passed (the kernel argument is the same value otherwise); the batched launches run the single-controller block body per grid-z block. Decode single-row, no adapter, no trace / profile seam only; any of those, a prefill chunk, or a K/V reallocation (the graph is re-recorded when any K/V address, the logits address, the fusion switch or a mutant changes) take the plain launches.

Gates on this build (same run, exclusive): KL vs the CPU host 1.236e-4 (mean), vs the Fermion runtime 0.01305 / 0.01066, chunked prefill == token-by-token decode now asserted exactly (max |delta logit| 0; it contains seven graph-replayed steps), graph / fused / both against plain launches over 24 decode steps of the real model max |delta logit| 0, mutants: stale graph position 32.0, ctrl-in / GEMV / ctrl-out reading controller 0 1.08 / 23.3 / 4.53 (all die); `Neutrino2CudaTests` 6 passed 2 skipped (the report-only bench and the CPU-reference generator), `Neutrino2CudaKernelTests` 61, `CudaInkling2KernelTests` 74, `CudaInkling2ModelTests` 34 (including the graph test on the GGUF host with a K/V reallocation: captures 2, replays 22, delta 0, stale-position mutant 3.5-4.2), the other CudaInkling2 suites 195, none skipped. The GGUF (plain Inkling 2) host has the graph as an opt-in property only; its default is unchanged.

Load route (measured, warm page cache): 4,577 MiB in 1,154 synchronous `cuMemcpyHtoD` copies straight from the pageable, file-backed mmap of the two containers (no pinned ring, no intermediate managed buffer): 4.5-4.8 s in the copies (about 1 GiB/s), 0.1 s in `cuMemAlloc`, 5.0-5.9 s for the whole load. That is the host bounce of precision rule 3 (page cache, then the driver's staging, then VRAM); the cold figure of 33.6 s in #2534 was not re-measured (it needs a standby-list flush).

Not done: the trellis gate / up gather (a single-row specialisation; the ILP variant above lost), the 248 r51 launches (single-block, latency-bound; batching independent rotations is bit-identical but only a few per layer are independent), the nf q/k/v/rel/gate batch (each is a full-grid kernel, so batching saves little under the graph).

#### 2.16.3 Single-row trellis expert kernels (#2542, 2027-01-02, framework, RTX 3060, lock held; the idle resident model held 3.8 GiB of the card throughout)

After 2.16.2 the decode step was GPU time (about 36 ms), of which the trellis expert kernels were about 23 ms. `ncu` on the general kernels at T = 1 (the tool locks clocks, so read the ratios): gate / up 380 us, down 208 us per launch, `l1tex` throughput 91% / 77% of peak, L1 sector hit rate 80%, 21 sectors per global load request. The kernels are bound by the L1: every step of every lane gathers its codeword from the 128 KB state table and the 4 KB LUT at random addresses (one wavefront per distinct line) and re-reads its slice of the activations. Grids are not the problem (1,152 / 288 blocks fill the 28 SMs). The coded expert bytes read per token are an estimated 2 GB from the bank sizes (a floor near 5 ms at the card's bandwidth; not measured); the new kernels run at 6-8% of peak DRAM throughput, so the weights are not the limit either.

Change (`n2_moe_gate_up_r1`, `n2_moe_down_r1`; same arithmetic in the same order, so bit-identical): persistent blocks, one per SM, 16 warps, that copy the LUT and the first 47,104 entries of the state table into shared memory once per launch (99,328 B of shared memory; a step whose state is below 47,104 gathers from shared memory, about 72% of the steps, the rest from global memory); all of a lane's states are decoded first and then gathered, so the gathers are independent loads; a lane's activation slice stays in registers across all the rows its warp decodes (gate / up: the token's one row; down: one slot's row per warp, with the combine over the slots done in slot order in shared memory); the gate and up rows of an output run as two interleaved chains; int8 to float goes through the 2^23 magic number (exact) instead of `I2F`; the next row is prefetched into L2. Scope: one token, 8 slots, K / 576 in {2, 4}, no composite table, no window mutant; anything else takes the general kernels. Default on; `DOTLLM_N2_CUDA_TRELLIS_R1=0` turns it off. Weights are still read in their coded form in place. No new persistent buffer, no new FP32 tensor storage: shared memory only (the down combine holds the 8 x 8 per-slot F32 dot results of a tile, 256 B per block, in-kernel scratch, the value a register accumulator would hold).

Stage profile (eager, stage-synchronised, graph off, fuse on; ms per decode forward, 128 forwards; `DOTLLM_N2_CUDA_PROFILE=1`):

| stage | before (`..._R1=0`) | after | us per launch before -> after |
|---|---|---|---|
| trellis gate/up | 15.06 | 10.63 | 314 -> 221 |
| trellis down | 8.70 | 7.41 | 181 -> 154 |
| every other stage | 44.0 | 43.2 | unchanged within 1-2% |
| profiled total | 67.8 | 61.2 | |

`ncu` on the new kernels (first version): gate / up 260 us, down 185 us; issue slots 64% / 51% busy, `l1tex` 50% / 40%, 16 of 48 possible warps per SM (128 registers, 1 block per SM because of the shared memory). The kernels moved from L1-bound to latency / issue-bound at low occupancy.

Interleaved before / after (each a fresh process, one warm-up discarded, 3 repetitions each; three process pairs; "before" = `DOTLLM_N2_CUDA_TRELLIS_R1=0` = the 2.16.2 code):

| arm | pp512 tok/s | tg128 tok/s |
|---|---|---|
| before | 42.6-43.3 | 27.4-27.7 |
| after (the default) | 42.5-43.1 | 33.5-33.7 |

Decode +21.7% (36.3 -> 29.8 ms per token); pp512 unchanged (prefill never takes the single-row path).

Increments measured on the way (single runs, same protocol, tg128): shared-memory tables and persistent blocks 27.5 -> 32.8; I2F-free conversion 33.0; L2 prefetch 33.5; gate / up interleave 33.7. Diagnostic (wrong results, not a candidate): forcing every state-table gather to shared memory 34.8, so the global part of the table costs at most 1.3 tok/s; it is not the lever.

Bit-identity (RTX 3060, real model, 24 decode steps, each running every layer's experts): single-row trellis against the general kernels max |delta logit| 0 with plain launches (2,304 single-row launches issued) and under the graph (1 capture, 23 replays); switching the kernels mid-stream re-records the graph (2 captures, 22 replays), still 0. Synthetic kernel fixtures (10 cases: K 2304 / 1152 in both roles, rates 4..8, row counts off the 8-row tile, more items than warps, LoRA delta / DoRA table / delta-ordering variants, trellis rotation / sign / alpha mutants): every output bit equal. The GGUF Inkling 2 host has its own kernels and is untouched.

Not done / not verified: a 2-rows-per-warp or 2-blocks-per-SM layout (the shared-memory table pins one block per SM; a smaller table share trades occupancy for global gathers, unmeasured); the 248 r51 launches and the nf projections (about 20 ms of the eager profile) are the next stages; the same shared-table idea for prefill (T = 128) is a separate change. Other GPUs were not measured (the launch bounds assume 99 KB of opt-in shared memory per block; with less, the launcher falls back to the general kernels).

## 3. RTX 3060 12 GB, CUDA

### 3.1 Recursive Flint Q4_1 on an RTX 3060 12 GB (CUDA, MoE offload)

Source: [MOE_OFFLOAD.md](MOE_OFFLOAD.md). eGPU (2.25 GB/s link), Core Ultra 7 155H, 96 GB RAM. `dotllm bench -p 512 -n 64
-r 2 --warmup 1` vs `llama-bench -p 512 -n 64 -r 2` (llama.cpp master CUDA, default 16 threads), three interleaved rounds,
median (min-max).

| engine, placement | pp512 tok/s | tg64 tok/s | peak VRAM | host |
|---|---|---|---|---|
| llama.cpp `-ncmoe 34` | 79.5 (78.9-79.8) | 21.3 (19.2-22.0) | 8.57 GiB | 0.8 GiB |
| dotLLM `--n-cpu-moe 34` | **83.7** (83.5-84.2) | 19.1 (18.0-22.2) | 9.23 GiB | 0.9-1.2 GiB |
| dotLLM `--n-cpu-moe 36` | **80.0** (79.9-80.1) | 19.7 (19.7-20.9) | 8.23 GiB | 0.9-1.2 GiB |
| llama.cpp `-ncmoe 31` | 87.5 (87.3-87.7) | 19.5 (18.8-22.5) | 9.97 GiB | 0.8 GiB |
| dotLLM auto (= `--n-cpu-moe 31`) | **88.3** (88.0-88.4) | **21.0** (19.7-22.0) | 10.73 GiB | 1.0-1.2 GiB |

Prefill is ahead at every placement (1.01-1.05 at equal `--n-cpu-moe`); decode is at parity within this machine's noise
(single runs vary 15-23 tok/s for both engines). dotLLM keeps ~0.65 GiB more VRAM than llama.cpp at the same placement
(runtime scratch, #1211). The same row before #1187 / #1191 was 24.8 pp512.

### 3.2 Ternary Bonsai-2 27B PQ2_0, CUDA, RTX 3060

Source: [GPU.md](GPU.md), "Ternary Bonsai-2 27B PQ2_0 on the RTX 3060 (CUDA, #1222)". Abliterated-v2 PQ2_0-MTP file vs the
**PrismML llama.cpp fork** `b87ca7225` (`llama-bench -ngl 99 -fa 1`, pp512 / tg128, 3 reps, two rounds each).

| | dotLLM (#1222) | PrismML fork | ratio | dotLLM before (`c8d4569a`) |
|---|---:|---:|---:|---:|
| prefill pp512 (tok/s) | 597-601 | 587-591 | 1.01-1.02 | 157 |
| plain decode tg128 (tok/s) | 37.1-37.2 | 35.0-35.3 | 1.05-1.06 | 20.5 |
| MTP K=3, gate forced (tok/s) | 54-56 | 48.8 (`llama-server --spec-type draft-mtp`) | 1.11-1.15 | 35.0 |
| VRAM, plain bench (MiB) | 7,370 | 7,388 | 1.00 | 8,475 |

Perplexity (wikitext-2, 16 x 512, no BOS): 10.6182 (W2A8 MMA) vs 10.6166 (fork).

### 3.3 Muse Glimmer 1.5 30B INT4 Q4_K on an RTX 3060 12 GB (CUDA split host)

Source: PR for #2411, measured 2027-01-01 on `framework` (RTX 3060 12 GB in a Thunderbolt eGPU, Core Ultra 7 155H, 96 GB). The file is
14.6 GiB of weights, so neither engine holds it on the card. dotLLM: `dotllm run --device gpu:0 --gpu-layers auto` (39 GPU + 13 CPU
layers at a 4096-token context, 10,753 of 10,974 MiB usable after the reserve), a 550-token wikitext prompt then 64 greedy tokens,
`--json` timings. llama.cpp: `llama-bench -dev Vulkan0 -ngl 39 -p 512 -n 64 -r 2`, official b13665 Vulkan build (`868803eb5`);
**not CUDA**: the only llama.cpp CUDA build on the box (b12189) fails on this file with `unknown pre-tokenizer type`. One round, the
card exclusive for each arm (checked with `nvidia-smi --query-compute-apps` before and after); the CPU is shared with other work, and
that alone moved dotLLM's figures by 2x between runs, so treat these as indicative.

| engine, placement | prefill tok/s | decode tok/s |
|---|---:|---:|
| llama.cpp b13665 Vulkan, `-ngl 39` | 169.9 +/- 2.9 (pp512) | 6.70 +/- 0.26 (tg64) |
| dotLLM CUDA split, auto = 39 + 13 (#2411) | 37.6-38.4 (550 tokens, 2 runs); 12.8-20.0 with the box shared | 4.3-4.6 (4 runs); 3.9 with the box shared |
| dotLLM CUDA split before #2411 (33 + 19, device embedding table, floating-point GEMV) | 27.4 (1 run) | 1.39 (1 run) |
| dotLLM CPU only, same box | | 2.0-2.1 |

Ratio to llama.cpp Vulkan: **0.22 prefill, 0.69 decode**. Where the time goes (`DOTLLM_CUDA_HYBRID_PROFILE=1`), per decoded token:
GPU half 76 ms (39 layers, 1.9 ms each; 11.4 ms each before #2411), CPU layers 120 ms (13 layers), CPU head 20 ms. Prefill of 550
tokens: GPU half 2.3 s, CPU layers 12.0 s. So the 13 CPU layers decide both of dotLLM's figures. `--pcore-only` did not help
(38.4 / 3.5). Not measured: our Vulkan host on this card (it is whole-model resident and the file does not fit), and a second
interleaved round.

**The 0.22 prefill ratio is not like-for-like** (review of PR #2538, 2027-01-01; read in the source, nothing re-run). Do not quote
it as a CPU-tail or kernel gap:

- **llama.cpp runs its "CPU" layers' matmuls on the card at pp512.** Its Vulkan backend offloads an op whose weights sit in host
  memory once the batch is at least 32 (`ggml_backend_vk_device_offload_op`, `op_offload_min_batch_size` default 32,
  `GGML_OP_OFFLOAD_MIN_BATCH`; applied by the scheduler in `ggml-backend.cpp`). Read in the local `llama.cpp-glimmer` checkout
  (`79513e8`); assumed, not verified, for b13665. dotLLM's 13 tail layers run wholly on the CPU. Consistency check: 13-14 CPU
  layers of Q4_K are about 13 GFLOP per token, so 170 tok/s would need about 2.3 TFLOP/s from the 155H, against the 0.58 TFLOP/s
  dotLLM's own tail delivers (12.0 s for 550 tokens).
- **`-ngl 39` is not 39 layers.** llama.cpp counts the output layer (`i_gpu_start = n_layer + 1 - n_gpu_layers`): 38 layers plus
  the LM head on the GPU and 14 layers on the CPU. dotLLM ran 39 + 13 with the head on the CPU (20 ms per decoded token).
- The decode ratio (0.69) is affected by the second point only (batch 1 is below the offload threshold); it still compares 38
  layers + head against 39 layers.
- The earlier attribution of the prefill gap to [4.1](#41-nemotron-35-bolt-74b-a9b-cpu) is withdrawn: 4.1 is nemotron_h_moe,
  whose stated causes (scalar selective scan, small per-expert GEMMs) do not exist in a dense Glimmer tail. No CPU-only Glimmer
  A/B against llama.cpp exists yet.

The like-for-like arm is `llama-bench -dev Vulkan0 -ngl 40 -nopo 1 -p 512 -n 64` (39 layers + head on the GPU, no host-op offload),
reported beside the row above; see [Needs re-measure](#needs-re-measure).

## 4. CPU

### 4.1 Nemotron 3.5 Bolt 74B-A9B, CPU

Source: [SUPPORTED_MODELS.md](SUPPORTED_MODELS.md), "Throughput" (2026-10-20). Intel Core Ultra 7 155H (AVX2 + AVX-VNNI, no
AVX-512), 14 threads, 95 GB RAM with ~68-72 GB available. `llama-bench -dev none -t 14 -p 512 -n 128 -r 1` (llama.cpp
`b11739`) vs `dotllm bench -d cpu --threads 14 -p 512 -n 128 -r 1 --warmup 0`. **One run each**; files larger than free RAM
page from NVMe, so the Q6_K and Q8_0 rows are partly I/O-bound for both engines.

| quant | llama.cpp pp512 / tg128 | dotLLM pp512 / tg128 | ratio pp / tg | dotLLM + #1042 scan threading | ratio pp / tg |
|---|---|---|---|---|---|
| AD-Q4_K_M | 11.27 / 2.63 | 2.51 / 1.87 | 0.22 / 0.71 | **4.61 / 1.84** | 0.41 / 0.70 |
| AD-Q6_K | 7.83 / 1.29 | 1.94 / 1.31 | 0.25 / 1.02 | not measured | |
| AD-Q8_0 | 6.58 / 2.02 | 1.58 / 0.75 | 0.24 / 0.37 | not measured | |

Prefill is still 2.4x behind after #1042: the selective scan is scalar (no SIMD over `d_state`), and the grouped expert
GEMMs run with only ~13 tokens per expert at pp512. The NVIDIA `24GB` IQ2_XXS + NVFP4 file was measured under 76-93 %
unrelated CPU load and is not comparable (see source).

### 4.2 Small dense models, CPU (historical)

These predate later CPU tuning (weight repacking, GEMM and decode work, the .NET 11 runtime result) and are kept only
as a time series. They must not be quoted as current.

| Date, hardware, llama.cpp | Model | prefill ratio | decode ratio | Source |
|---|---|---|---|---|
| 2026-03-06, Ryzen 7 5800HS (8C/16T), b5291 | SmolLM-135M Q8_0 | 0.32 | 0.74 | [BENCHMARKS.md](BENCHMARKS.md) |
| same | Llama-3.2-1B Q8_0 | 0.49 | 0.95 | [BENCHMARKS.md](BENCHMARKS.md) |
| same | Llama-3.2-3B Q8_0 | 0.57 | 1.01 | [BENCHMARKS.md](BENCHMARKS.md) |
| 2026-05, Core Ultra 7 155H (22 thr vs llama.cpp 16 thr), b9041 | Llama-3.2-1B Q8_0 | 0.62 | 0.69 (llama.cpp CV 75 %) | [PERFORMANCE.md](PERFORMANCE.md) section 3 |
| same | Qwen3.6-35B-A3B Q6_K_XL | 0.28 | 0.25 (memory-contended) | [PERFORMANCE.md](PERFORMANCE.md) section 3.1 |
| same, RTX 3060 CUDA | SmolLM-135M / Llama-3.2-1B Q8_0 decode | 1.02 / 0.85 (prefill) | 0.43 / 0.60 | [PERFORMANCE.md](PERFORMANCE.md) section 3 |

### 4.3 Liquid AI LFM3-1.7B, CPU

Source: PR #1569 / issue #1570 (measured 2026-11-03; dotLLM `issue/1559-lfm3-cpu` `28b7f0f8`). Ryzen AI Max+ 395 (Zen 5, 16C/32T),
`LFM3-1.7B-GGUF` Q8_0 and Q4_K_M. llama.cpp master `dde879bc` `llama-bench -dev none -t 32`; dotLLM `dotllm bench -d cpu --threads 32`.
`cpu-bench` held; a GPU job of another session ran alongside (about 10 % total CPU load before the runs), so single-run rows are
indicative and the disturbed reps are shown, not dropped.

| quant | test | dotLLM | llama.cpp | dotLLM / llama.cpp |
|---|---|---|---|---|
| Q8_0 | pp512 | 165.1 (164.4-168.8, 3 reps) | 404.8 (+/- 3.3) | 0.41 |
| Q8_0 | tg128 | 39.6 (39.5-39.8) | 45.5 (+/- 0.14) | 0.87 |
| Q8_0, 16 thr | pp512 / tg128 | 127.2 / 35.1 | 285.5 / 48.5 | 0.45 / 0.72 |
| Q8_0 | pp16384 / pp32768 (1 rep) | 103.9 / 66.7 | 298.6 / 260.4 | 0.35 / 0.26 |
| Q8_0 | tg64 @ 4K / 16K / 32K | 35.7 / 28.1 / 16.7 | 39.9 / 32.2 / 22.7 | 0.89 / 0.87 / 0.74 |
| Q4_K_M | pp512 | 293-302 | 1068 (+/- 14) | 0.28 |
| Q4_K_M | tg128 | 73-76 in 4 of 6 reps (42 and 53 in two disturbed reps) | 72.8 (+/- 1.0) | ~1.0 |

- At T=512 the forward spends 97 % of its time in the GEMMs (instrumented run), so the short-context prefill gap is the shared Q8_0 / Q4_K
  CPU GEMM kernels (#1119), not LFM3 code. At 32K the forward is 491 s against ~200 s of GEMM time: the rest is attention on the 6 global
  layers (#1570).
- The architecture's context advantage shows on CPU too, but less than on Vulkan: both engines lose about half their decode rate by 32K,
  because the 6 global layers still read 32K keys per token.
- Decode at depth uses `-p N` for dotLLM and `-d N` for llama.cpp (see 2.10).
- **Update 2026-11-07 (PR #1687, issue #1570; INDICATIVE, box at ~84 % CPU from sibling builds).** Causal prefill attention over a long KV is blocked as KV head x 32-token row block x key tile (`Attention.ExecuteBlockedCausal`, bit-identical to the per-row kernel; `DOTLLM_CPU_ATTN_BLOCKED=0` restores it). In-process kernel timing, LFM3 shape, a 1024-token chunk, 32 threads: KV end 16384 per-row 2148-5185 ms vs blocked 509-774 ms; KV end 32768 per-row 5421-7953 ms vs blocked 1147-1462 ms (4-7x). Whole-forward pp8192 under that load: 129 vs 124 tok/s (noise; attention is a small share at 8K). The pp16384 / pp32768 and tg rows above are NOT re-measured; replay commands in PR #1687.

### 4.4 TwIL-8B Q4_K_M CPU thread sweep

Source: bench round 2026-11-09, issue #1675 (dotLLM `dev` `157dc8ee`; llama.cpp `74ade5274` `llama-bench -dev none -t N -p 512 -n 64 -r 2`; dotLLM
`bench -d cpu -p 512 -n 64 -r 2 --threads N`, default `--decode-threads`). Ryzen AI Max+ 395 (16C/32T, SMT on), `cpu-bench` held,
2 rounds interleaved, ranges over rounds. Cells marked * had one round with other-process load above the acceptance bar.

| threads | dotLLM pp512 | llama.cpp pp512 | ratio | dotLLM tg64 | llama.cpp tg64 | ratio |
|---|---|---|---|---|---|---|
| 8 | 55-57 | 96.9-98.0* | 0.58 | 10.6-10.7 | 16.3-16.4* | 0.65 |
| 12 | 54-61 | 122-124 | 0.47 | 11.9-12.1 | 17.7-17.8 | 0.68 |
| 16 | 62-64 | 136-145 | 0.45 | 13.6-13.7 | 17.7-17.9 | 0.77 |
| 24 | 79.5-80.5 | 165-168 | 0.48 | 15.4-15.5 | 17.4-18.0 | 0.87 |
| 32 | 73-83* | 164-169 | 0.47 | 5.0-8.9* | 14.5-15.3 | 0.47 |

dotLLM CPU prefill is 0.45-0.58x at every thread count, and decode peaks at 24 threads and collapses at 32 (the S0 finding of 4.5-6 tok/s
stands). llama.cpp's own decode also drops at 32 threads (14.9). Not run: a `--decode-threads` sweep.

### 4.5 TwIL-8B Q4_K_M CPU prefill profile and dynamic GEMM partition (#1675)

Source: issue #1675, branch `issue/1675-cpu-prefill-twil8b`, 2026-11-11, `cpu-bench` held, Ryzen AI Max+ 395, `bench -d cpu -p 512 -n 32 -r 2`.
llama.cpp is `74ade5274 (9672)` `llama-bench -dev none` (the same build as 4.4). The box was slower than on 2026-11-09 (llama.cpp
pp512 at 16 threads 95-104 here against 136-145 then), so only the same-session ratios below are meaningful.

**Where prefill time goes** (`DOTLLM_CPU_PROF=1`, 16 threads, pp512; totals over warmup + 2 reps, so three prefills and three decode
tokens; the decode share is under 1 % of every bucket; two runs, range shown):

| stage | total ms | share |
|---|---|---|
| FFN gate+up GEMM (Q4_K) | 8.7-11.3 s | 41-43 % |
| FFN down GEMM (Q6_K, K = 12800) | 5.1-7.1 s | 26-27 % |
| FFN norm + quantize + SwiGLU + down quantize (serial before this change) | about 2.0 s (0.35 + 1.0 + 0.7) | about 9 % |
| QKV (norm + Q4_K/Q6_K GEMM) | 2.7-3.3 s | 13-15 % |
| RoPE + attention | 2.2-2.3 s | 10-11 % |
| o_proj + residual | 1.7-2.0 s | 8-9 % |
| lm_head (last row only) | 0.08-0.09 s | under 1 % |

GEMMs are about 85 % of prefill. The attention path (blocked causal, #1570) is 10 %. The per-call serial element-wise FFN stages
cost 2.9 ms (norm + quantize), 4.2 ms (SwiGLU) and 2.8 ms (down quantize) per layer-prefill before this change, against 0.7 / 1.0 / 0.4 ms after.

**Root cause of the poor thread scaling.** The R4 tiled GEMM split rows statically, one contiguous range per thread, so a prefill
GEMM ran at the speed of its slowest thread. With 16+ threads on a 16-core box that is also running anything else (Docker, sshd,
dwm: 9-14 % baseline load here) one descheduled worker stalls every GEMM. In-process kernel timing (`Q4KGemmTimingTests`,
m = 12800, k = 4096, n = 512, Q4_K, best of 6 interleaved, GMAC/s):

| threads | static | dynamic chunks |
|---|---|---|
| 1 | 72 | 71 |
| 8 | 574 | 599 |
| 12 | 795 | 886 |
| 16 | 696 | 966 |
| 24 | 750 | 1133 |
| 32 | 868 | 1094 |

Single-thread throughput is 70 GMAC/s; static scaling fell off a cliff at 16 threads (36 GMAC/s per thread against 67 at 12).

**End-to-end A/B** (same session, interleaved base / dynamic GEMM / dynamic GEMM + parallel element-wise stages, pp512 tok/s, 3 rounds; the box drifts
slower round over round, so read within a round):

| threads | base (static, serial) | dynamic GEMM | + parallel element-wise |
|---|---|---|---|
| 16 | 58.2 / 52.4 / 51.8 | 73.1 / 62.3 / 60.6 | 69.7 / 63.7 / 61.3 |
| 24 | 63.5 / 59.3 / 58.2 | 67.1 / 63.4 / 61.7 | 67.0 / 64.3 / 62.9 |

Dynamic claiming is +17-25 % at 16 threads and +4-6 % at 24. The parallel element-wise stages are worth 0-3 % (within noise end to end), which
matches their 2 s of 21 s profile share. Decode (tg) is identical across the arms (12.2-14.4 tok/s).
The arms are env switches (`DOTLLM_CPU_GEMM_STATIC=1`, `DOTLLM_CPU_SERIAL_ELTWISE=1`), so the new path demonstrably ran: switching it off gives the base numbers.

**Same-session ratio after the change** (llama.cpp `74ade5274`, `-dev none`; dotLLM new): 16 threads 61-67 vs 95-104 (0.62-0.66x),
24 threads 62-64 vs 96-106 (0.60-0.66x). That is up from 0.45-0.48x in 4.4, but part of the movement is llama.cpp running slower in this session.

**What is left** (diagnosis, not changed here): the single-thread Q4_K microkernel at 70 GMAC/s sets the ceiling (16 threads x 70 = 1.1 TMAC/s
against llama.cpp's roughly 1.0-1.1 TMAC/s whole-model on 11-09). `Rows4Tokens4` runs four one-row x four-token calls per group so the activation
rows are reloaded per row; an 8-row x 4-token register tile like the Q8_0 work in #1119 is the next lever. 32-thread decode: `--threads 32`
auto-selects 28 spin-decode threads; with `--decode-threads` 16 / 24 / 28 decode was 13.5 / 15.6 / 14.9 tok/s (one round of two reps, pp64 + tg64), so the
collapse seen in 4.4 did not reproduce in this session; whether the default should be lowered is a policy question left open.

### 4.6 Neutrino-2 on the CPU: scalar reference against the vectorised decoders (#2508)

Source: issue #2508 (phase 3a of #2494), 2026-12-31 / 2027-01-01, Ryzen AI Max+ 395 (Zen 5, 16 cores / 32 threads, 256-bit datapaths),
branch `issue/2508-neutrino2-cpu-simd`. There is no llama.cpp comparator (it cannot read the container); "before" is the phase-1 scalar
path, still in the tree as the test oracle and selectable with `DOTLLM_N2_CPU_REFERENCE=1`. The two paths are **bit-identical** (every logit
of 56 teacher-forced positions on two prompts, `Neutrino2CpuSimdRealFileTests`), so this is a speed comparison only.

**Single-thread row decode, ns per weight** (`Neutrino2KernelBench`, `DOTLLM_N2_KERNEL_BENCH=1`, 400 ms warm-up, best of 7; two sessions,
range; the 2027-01-01 re-run under the `cpu` lock agreed with the first to within the ranges):

| kernel | scalar reference | portable scalar | AVX2 | `Avx512` tier | code the `Avx512` tier runs | shipped tier vs reference |
|---|---|---|---|---|---|---|
| nf4, Mac tiles, g128 | 8.5-9.1 | 1.57-1.69 | 0.36 | 0.115-0.149 | **the same AVX2 code** | 24-72x (see below) |
| nf5, Mac tile pairs, g64 | 7.4-7.7 | 1.11-1.12 | 0.58-0.59 | **0.146-0.242** | AVX-512F `vpermi2ps` on the 32-level table | 32-51x |
| nf4, server rows, g128 | 5.0 | 0.45-0.46 | 0.118-0.119 | 0.118-0.16 | the same AVX2 code | 42x |
| nf3, server rows, g128 | 5.5-5.6 | 0.60-0.73 | 0.129-0.130 | 0.129-0.21 | the same AVX2 code | 43x |
| q8_g64 | 2.8-3.1 | 0.52-0.86 | 0.10-0.115 | 0.102 | the same AVX2 code | 24-30x |
| trellis, rates 4-8 | 24.1-30 | 7.0-10 | 0.49-0.62 | none | AVX2 only | 39-54x |
| r51 rotation, 2304 (k 9) | 7.4-8.6 | same code | 1.13-1.17 | none | AVX2 only | 6.6-7.4x |
| r51 rotation, 3072 (k 3) | 6.5-8.0 | same code | 0.84-0.89 | none | AVX2 only | 7.3-9.4x |

**Correction (#2546).** An earlier version of this table labelled the nf4 (Mac and server) and nf3 columns "AVX-512" as if they were a
512-bit path. They are not: `DecodeNf4RowMac`, `DecodeNf4RowServer` and `DecodeNf3RowServer` run the AVX2 helper for both the `Avx2` and the
`Avx512` tier, and only `DecodeNf5RowMac` has an AVX-512 branch (a `vpermi2ps` lookup in the 32-level table). Where the two columns show
different numbers for the same code (nf4 Mac: 0.36 against 0.115-0.149; the other rows agree to within 0.01 ns on the quiet run) that gap is
a property of the bench (cause not established), not of the code, so it is not a tier effect, and the bench still
lacks the same-tier-twice control arm the issue asks for. Read the nf4 Mac speed-up as the range between the two.

The trellis decoder at rate 6 holds 0.52-0.58 ns/w on one thread and 0.54-0.65 on 4-12, then 0.80-0.85 at 16-24 and 0.86-1.13 at
28 threads (SMT siblings).

**Where the time goes** (`DOTLLM_CPU_PROF=1`, share of the time inside Neutrino-2 kernels):

| bucket | scalar reference (10-token prompt + 6 tokens) | vectorised (36-token prompt + 48 tokens, 24 threads) |
|---|---|---|
| experts gate/up (trellis) | 56.0 % | 43.6-44 % |
| experts down (trellis) | 30.0 % | 24.6-25.3 % |
| attention nf GEMMs | 8.1 % | 15.9-16.6 % |
| LM head (nf4 / nf3 / trellis / f16 tiers) | 4.1 % | 5.4-5.5 % |
| q8_g64 side tensors | 1.1 % | 6.4-6.7 % |
| r51 rotations + EoRA | under 1 % | 3 % |
| total in Neutrino-2 kernels | 73.9 s of a 75.1 s run | 11.9-13.6 s |

**End to end** (`Neutrino2CpuSimdRealFileTests.Bench_ReferenceAgainstVectorised`, `DOTLLM_N2_CPU_BENCH=1`, 24 threads, in-process with a
warm-up pass per arm, so no JIT in the figures; ids of the Vulkan bench; 2027-01-01 under the `cpu` ResourceLock with no other dotnet or
llama process running; three full runs of the test, ranges over all repetitions, none discarded). pp16 = one 16-token forward, tg4 = four
single-token forwards after it; the scalar reference is run once per arm (about two minutes a repetition) and ABBA-ordered with the
vectorised arm:

| arm | prefill tok/s | decode tok/s |
|---|---|---|
| scalar reference, pp16 / tg4 | 0.72-0.73 | 0.14 |
| vectorised, pp16 / tg4 | 12.2-14.6 (13.6-14.6 in 17 of 18 repetitions) | 4.30-4.69 |
| vectorised, pp512 / tg128 (tg after a 64-token prefill) | 18.0-18.2 | 4.23-4.37 |

The vectorised path is therefore 17-20x the scalar reference on a 16-token prefill and 31-33x on decode. **ISA tier used:** `Neutrino2Tier.Auto`
resolves to `Avx512` on this Zen 5 (AVX-512F present), but that tier only changes the nf5 Mac decoder; every other decoder, including the
trellis one that dominates decode, runs its AVX2 code. The earlier end-to-end rows (9-11 tok/s prefill, 3.6-4.0 tok/s decode, and the
thread-count rows) were taken on a loaded box and are superseded by the table above (they included JIT and overlapping Vulkan jobs from other agents).

Read with care:

- **Default thread count is fragile under foreign load** (observed on the loaded box, not re-measured quiet): with every logical processor in
  the pool one descheduled worker stalls each dispatch, and decode fell to 1.0-3.2 tok/s where 24 threads held 3.6-4.0. Use
  `--threads 24 --decode-threads 24` on a shared box.
- Decode is about 0.23 s a token of which most is trellis expert decode: 8 routed experts x 48 layer visits x 7.96 M weights =
  about 3.1 G weights a token at 0.5-0.8 ns each over 24 threads. The per-weight cost is two table gathers (the 128 KB state-to-code table,
  then the 4 KB LUT); ablation put them at 0.20-0.24 and 0.15 of the 0.50 ns. A scalar-load front end measured slower (0.69 ns/w).

### 4.6.1 Derived trellis decode table (#2508, default on; `DOTLLM_N2_TRELLIS_TABLE=0` turns it off)

One 65,536-word table per distinct LUT, generated at load from the container's own LUT and the state-to-code map: word `s` holds the four int8
weights of state `s`, already rotated and sign-applied. The decoder then does one gather per 8 steps instead of two plus the rotate and sign
work. **Cost: 256 KiB per distinct LUT, 512 KiB in all** (experts' LUT and vocabulary LUT, shared by all 48 layers; int8 storage, no F32).
It is **bit-identical** to the table-free path: all 65,536 state words against the reference codeword, random blocks at rates 4-8 as raw bits,
the real model's expert gate/up/down and LM-head GEMMs (0 of 400,116 head logits differ), and the whole-model logits of the same two prompts
and 56 positions as the scalar-identity test (0 of 11.2 M logits differ, max abs diff 0).

A/B, one process and one model, three interleaved rounds (A B, B A, A B), 24 threads, `cpu` lock held, two repetitions per arm
(`Bench_TrellisTable_AB`):

| round | table | pp512 tok/s | tg64 tok/s |
|---|---|---|---|
| 1 | off | 17.7 / 18.0 | 4.45 / 4.47 |
| 1 | on | 17.9 / 18.0 | 5.29 / 5.34 |
| 2 | on | 17.7 / 17.7 | 5.38 / 5.33 |
| 2 | off | 17.3 / 17.3 | 4.49 / 4.49 |
| 3 | off | 16.5 / 17.1 | 4.48 / 4.47 |
| 3 | on | 17.1 / 17.3 | 5.31 / 5.37 |

Decode is +19 % (5.29-5.38 against 4.45-4.49) in every round, far outside the spread. Prefill is never slower with the table and ahead by
about 0.4 tok/s in rounds 2 and 3, but in round 1 the arms overlap (17.9 / 18.0 against 17.7 / 18.0). The switch was first merged **off**,
because the rule for making it default was "faster outside the noise in every round" and prefill does not meet it in round 1. **It is now
the default (2027-01-01, James's approval): the decode gain is +19 % in all three rounds, prefill is never slower, and the cost is 512 KiB
with no output bit changed.** `DOTLLM_N2_TRELLIS_TABLE=0` restores the table-free path (unset or `1` = on); the AVX2 decoder is needed, and a
LUT containing -128 still takes the exact scalar path, table or not. The figures above were measured before the flip and are not re-measured.

## 5. Quality parity

Throughput is meaningless if the output differs, so the perplexity comparisons are summarised here; the protocol
(shared token ids, `--bos`, the CRLF and BOS traps) is in [PERPLEXITY.md](PERPLEXITY.md) and must be followed to reproduce them.

| Model | corpus | dotLLM | llama.cpp CPU | gap | Source |
|---|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | `wiki.test.lf.raw`, ctx 512, 64 windows | 15.7606 | 15.7555 (`b11739`) | +0.032 % (was +0.077 % before the #1507 Q8_K activation quantizer) | PERPLEXITY.md, #1340 / #1519 |
| Llama-3.2-1B pure Q3_K | same | 23.3185 | 23.2969 | +0.093 % (was +0.131 %) | same |
| Llama-3.2-1B Q8_0 | wikitext-2 LF, ctx 4096, 3 chunks | 11.1899 | 11.1840 | +0.05 % | SUPPORTED_MODELS.md |
| Bonsai-2 27B PQ2_0 (W2A8 MMA) | wikitext-2, 16 x 512, no BOS | 10.6182 | 10.6166 (PrismML fork) | +0.015 % | GPU.md, #1222 |

The #1507 change made the CPU Q8_K activation quantizer follow llama.cpp's `quantize_row_q8_K_ref` (`iscale = 127/amax`).
Both builds move slightly toward llama.cpp but the deltas are inside noise (paired dNLL -0.0004, se 0.0006-0.0008), and
greedy text is **not** preserved across the change (6 of 8 prompts diverged): compare perplexity, not text, across it.
Embedding-model cosine parity against llama.cpp `b9016` and sentence-transformers is in
[EMBEDDINGS.md](EMBEDDINGS.md) section 2 (F16 min cosine >= 0.9999, Q8_0 ~0.999).

## 6. Embeddings

Sources: [EMBEDDINGS.md](EMBEDDINGS.md) sections 3, 4 and 5. Strix Halo, 48 mixed-length `docs/*.md` chunks (mean 148
tokens), tokenise + embed + pool + normalise. llama.cpp `b9016` `llama-server --embeddings -dev none -t 32` (CPU; no llama.cpp
GPU embedding run exists). Throughput in docs/s.

| Model (F16 unless noted) | llama.cpp CPU | dotLLM CPU at the #1369 baseline | dotLLM CPU after #1402 (attention) + #1403 (GELU) | ratio vs llama.cpp (derived) |
|---|---|---|---|---|
| bge-small | 84 | 3.5-3.8 | 39.7-40.7 | 0.47-0.48 |
| bge-small Q8_0 | 77 | 4.9-6.7 | 30.9-33.1 | 0.40-0.43 |
| bge-base | 44 | 2.3-2.6 | 20.6-21.0 | 0.47-0.48 |
| bge-base Q8_0 | 34 | 4.3-4.6 | 14.2-14.7 | 0.42-0.43 |
| MiniLM-L6 Q8_0 | 140 | 13.7-14.4 | 64.0-65.3 | 0.46 |

The ratio column is **derived by this page** from two documents measured in different sessions on the same text set (the
llama.cpp figure from the #1369 survey, the dotLLM figure from the later A/B tables); it is indicative only. The same
EMBEDDINGS.md section 5 records dotLLM CPU on the #741 tree at 49-51 docs/s for bge-small F16 B=48 (ratio ~0.6 against 84).
The #1369 baseline "5-25x slower than llama.cpp" is **historical** and no longer holds.

dotLLM Vulkan (iGPU 8060S) on the same text set, F16 activations (#1474), packed varlen batches (#1437), against
dotLLM's own CPU (there is no llama.cpp Vulkan embedding comparator):

| Model | B | Vulkan docs/s | dotLLM CPU docs/s (same tree) | Vulkan / CPU |
|---|---|---|---|---|
| bge-small | 1 | 250-260 | 41-43 | ~6x |
| bge-small | 48 | 809-825 | 49-51 | ~16x |
| bge-base | 48 | 360-369 | 21.8-23.1 | ~16x |
| EmbeddingGemma-300M (Q8_0, packed) | batch | 211-213 | 7.1-7.3 (16 thr, unbatched) | ~29x |
| nomic-embed-text-v1.5 F16 | 1 / 48 | 95-97 / 185-192 | 13-14 / 4 | ~7x / ~47x |

## Caveats

- **llama.cpp Vulkan prefill is noisy** (about 2x between launches on this box, and the first round of each engine runs
  slower). Quote ranges and interleave; never compare a dotLLM run against a llama.cpp figure from another session.
- **UMA decode contention.** On Strix Halo the CPU and GPU share DRAM bandwidth, and a background process can move decode
  by ~40 %. Absolute tok/s drift between sessions (the #1510 and #1517 tables differ by 14 % for both engines); ratios from
  interleaved pairs are the only portable quantity.
- **Clock ramp.** A cold launch vs a warm launch shows 2-3x phantom deltas. All tables above are warm and paired.
- **Greedy text identity is not a quality metric.** Activation-quantizing kernels digitise ULP-level reduction differences
  into different text. Use perplexity or KL ([PERPLEXITY.md](PERPLEXITY.md)).
- **llama.cpp's Vulkan backend is not an oracle.** It is within +0.4 % of its own CPU perplexity; numerics are referenced to
  llama.cpp on `-dev none`.
- **Degenerate prompts inflate speculative ratios.** Two of the four 27B prompts degenerate into repetition (acceptance
  ~0.95+ for both engines); the per-prompt column in 2.1 shows where the lead comes from.
- **Different comparators.** Bonsai-2 PQ2_0 is compared with the PrismML fork (mainline llama.cpp cannot load it). Bolt CPU is
  one run per cell, partly I/O-bound.
- **dotLLM builds.** Each source states its dotLLM commit; this page does not mix tables from different commits in one row.

#### 2.12.10 Concurrent serving, after (#2571)

Source: issue #2571 / PR #2573, 2027-01-02, final head of the PR branch. Same model, box, client, flags and method as 2.12.9 (ctx 4096, 200 tokens, temperature 0, streaming HTTP, distinct short prompts, four prompts repeated for 8 streams), one server process, ResourceLock `gpu` held, the table's run started from an ACPI zone of 61 C (a first attempt at 60-61 C ran while another agent's CPU-bound test suite heated the box and decoded at 24 tok/s; it was discarded and repeated quiet). Before (2.12.9): requests serialised, about 33 tok/s total at every stream count, the 4th stream's first token at 18.5 s. The scheduler now carries one KV + indexer cache and one recurrent-state set per sequence (70 MiB each at ctx 4096: 40 MiB K/V/indexer F16 plus 30 MiB F32 conv/SSM state, the existing formats, nothing new stored), and a decode step over B sequences is one batched forward where the state-free stages run once over B rows.

| Streams | Total tok/s | Per-stream decode tok/s | Step cost (ms) | First token (all streams) |
|---|---|---|---|---|
| 1 | 31.3 | 32.2 | 31 | 0.22 s |
| 2 | 41.9 | 21.7-22.0 | 46 | 0.45 s |
| 4 | 61.7 | 16.2-17.0 | 60 | 0.92 s |
| 8 | 80.5 | 10.7-11.3 | 90 | 1.7 s |

- llama.cpp Vulkan reference from the issue: ~17 tok/s per stream at 4 streams, ~65 total. dotLLM is at **0.95x** of that total at 4 streams (61.7), not at the >= 65 target. Every stream's text at 4 and 8 streams is byte-identical to the same prompt served alone. Run-to-run spread of the 4-stream total across this session: 57.7 to 61.7 (an earlier run of the same code before the review fixes, started hotter, gave 57.7).
- Stage 1 alone (per-sequence state, token-interleaved, no batched forward) measured 29-30 tok/s total at every stream count: the serialisation was gone but nothing was shared.
- Where the time goes at 4 streams (`DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1`, GPU timestamps, ms per token position for one forward / four rows): the SSM projections 7.9 / 11.1, the LM head 3.9 / 4.9, the shared expert 3.5 / 5.3 grow 1.2-1.5x for 4 rows, but the routed-expert matmuls grow 3.3x (up 0.93 / 6.85, down 2.44 / 8.09): four rows route to different experts, so the expert weights are read about four times. That is the lever left (an expert-grouped decode matmul that stays bit-identical; #2575).
- The grouped coopmat expert GEMM (default at >= 64 routed rows) and the dense coopmat GEMM (`DOTLLM_NEMOCHONK_VK_DENSE_GEMM_MIN_T` <= 8) are not used for batched decode rows: their summation order differs from the single-row kernels (with the grouped GEMM on, 3 of 4 streams at 8 streams departed from their solo text while running at 58 tok/s; per-row expert kernels give identity and 76-80 tok/s). `DOTLLM_NEMOCHONK_VK_BATCH_GROUPED=1` opts back in for the expert GEMM.
- **Batched rows against solo rows, logits.** Real model (4 prompts, 12 teacher-forced decode steps each, 52 rows): 0 of 52 rows differ bitwise, max |dlogit| 0, max KL 0, 0 argmax flips (`BatchedDecodeRows_LogitsMatchSoloRows_OnTheRealModel`). Tiny fixtures: bit-identical with F32 and Q8_0 dense projections. **Not bit-identical for K-quant / IQ4_XS dense projections** (the 8-column GEMV variant sums in another order): mixed-quant tiny fixture 105 of 109 rows differ bitwise, max |dlogit| 0.31 (random weights), max KL 4.8e-5, no argmax flip, so batched decode is **off by default for any file with a K-quant, IQ or BF16 dense projection** (auto decision at load, logged; streams then run per-row, bit-identical to solo, no batching gain), and `DOTLLM_NEMOCHONK_VK_BATCH_DECODE=1` forces it on at KL 4.8e-5 (test `KQuantFile_DefaultsToPerRowForwards_AndStreamsAreBitIdenticalToSolo`: default 0 of 109 rows differ, forced on 105 of 109). The MXFP4-Q8_0 file, the only one measured in this table, batches by default. A bit-identical K-quant batched GEMV lifts the gate (#2575).
- Single stream against `origin/dev` (same session, three interleaved rounds, each arm a fresh server, start zone 61-67 C): decode 32.1 / 31.5 / 31.8 tok/s on dev against 31.0 / 30.5 / 25.4 on the branch (the last branch arm started at 75 C and throttled on its first request; its second request decoded 31.8), second request 31.6 / 31.2 / 31.7 against 31.6 / 31.4 / 31.8; output byte-identical in all three rounds. The first token for a 23-token prompt: dev 0.28-0.30 s, branch 0.23-0.25 s.
- **First-token regression, found and fixed.** Version 1 of the PR measured 0.40-0.42 s against dev's 0.25 s. A stopwatch (`DOTLLM_NEMOCHONK_VK_SEQ_TIMING=1`) around the per-request setup showed `CreateSequenceState` 150-167 ms (64 state buffers, one zero-fill submit each) and the first KV growth 68-113 ms per request (24 buffers plus a PDH memory-pressure query). Fix: finished (KV, state) pairs are pooled (re-zeroed in two submits on reuse), and the other-process memory reading is cached for 5 s instead of queried per admission. The branch is now at or under dev's first-token time.
- A long prompt's prefill still runs whole inside one scheduler step and stalls every running stream (about 0.22 s for a short prompt); prefill of several prompts is serial, so 8 streams wait 1.7 s for the last first token. Batched / bounded prefill: #2575.

#### 2.12.11 Expert-grouped batched decode, refuted (#2575)

Source: issue #2575 item 2, 2027-01-02, branch `issue/2575-nemochonk-grouped-batch-decode` (base `763040aa3`, the #2573 merge; nothing ships in the kernels). Same model and box as 2.12.10 (Mistral 5 Nano MXFP4-Q8_0, Strix Halo, Vulkan, ResourceLock `gpu` held, process check clean, runs started at an ACPI zone reading of 58-61 C; the zone sensor jitters between reads). Measured **in process** on one loaded model (`Bench_BatchedExpertDecode`: B streams prefilled alone, 64 greedy decode steps as one `ForwardBatch` each, wall ms per step around the forward including the logits readback, no HTTP or scheduler), two rounds, same-session:

| Rows B | ms per step | total tok/s | distinct experts / (row, slot) pairs |
|---|---|---|---|
| 1 | 29.8-30.4 | 32.9-33.6 | 100 % |
| 2 | 44.6-46.3 | 43.2-44.9 | 94.9 % |
| 4 | 57.3-61.7 | 64.8-69.8 | 90.0 % |
| 8 | 85.3-90.2 | 88.7-93.8 | 81.2 % |

(The server figures of 2.12.10 at 4 streams, 61.7 tok/s, are lower than this forward-only loop; the difference is the scheduler and HTTP path, not measured separately here.) The routed-expert stages at B = 4 (`DOTLLM_NEMOCHONK_VK_STAGE_PROFILE=1`): up 7.8-8.7 ms and down 8.7-9.6 ms per step against 1.1 and 2.5 ms at B = 1.

- **Why a grouped kernel cannot reach 4 streams >= 65 tok/s.** One MXFP4 expert of one projection is 768 x 4096 x 17/32 = 1.67 MB; the model has 28 MoE layers (40 - 4 dense - 8 FFN-less), 512 experts, top 10. At B = 4 the rows pick about 36 distinct experts per layer, so a step streams 28 x 36 x 2 x 1.67 MB = 3.4 GB of expert weights; the measured 16.5-18.4 ms is 183-204 GB/s, at the 205 GB/s LPDDR5 peak noted in STRIX_HALO.md. The growth of the expert stages with B is **distinct bytes**, not repeated reads of the same expert. Perfect same-expert weight sharing removes only the 10 % duplicates (1.6-1.8 ms of a 58 ms step, about 3 %: 61.7 to about 63.5 tok/s), 19 % at B = 8. The 1 / 4 ratio of the issue text (3.3x) compares against a B = 1 stage that runs at 260 GB/s by the same byte count, above the peak, so the single-row baseline is flattered by cache.
- **Control, 100 % overlap.** Four rows that are the SAME stream (every row picks the same ten experts) through the unchanged per-row kernels: expert stages 18.4 -> 11.4 ms (up 8.7 -> 4.9, down 9.6 -> 6.5) and 64.9-68.9 -> 74.4-78.2 tok/s. Duplicate experts are already partly served from cache today, so the headroom of explicit sharing is smaller than the 10 % byte figure.
- **What was built and why it is not shipped.** A down kernel taking four output rows per workgroup (the activation block loaded once, shared by the four weight rows; the per-row task-to-lane map, four-task step sums, `subgroupAdd` and subgroup-partial order of `nemochonk_moe_down_mxfp4_dec`). Real model, four streams: **no faster** (down 9.0 against 8.7 ms per step, 57.0-57.8 against 54.2-57.7 ms per step in one session), and **not bit-identical** to the single-row kernel (logits hash differs; at F32 level 229-239 of 256 sampled output sums differ in their low 16 bits, with or without `precise` on the accumulators; max |dlogit| 0.30 after 40 layers of F16 re-rounding). Activation loads are L1/L2-resident, so sharing them cannot move a DRAM-bound stage. It was reverted; the history is in the branch (`8cf455dc3`).
- **A weak oracle, recorded.** The same kernel passed a tiny-fixture test (0 of 109 rows differ bitwise) and the F16-stored kernel rig (0 words differ, its reduction-order mutant survived): the fixture's rows have too few blocks per row to need a second loop step, and the F16 store rounds away an F32-level difference. Only the real model (and a kernel rig that stores the low bits of the F32 sum) saw it. A future attempt needs that F32-visible oracle first.
- **Where the headroom is, if anywhere.** Not expert-weight sharing at these routing statistics. The other 4-row growths (SSM projections 7.9 -> 11.1 ms, LM head 3.9 -> 4.9, shared expert 3.5 -> 5.3 per 2.12.10) and the scheduler/HTTP gap between 61.7 tok/s (server) and 65-70 (forward only) are larger than 1.7 ms each and were not attacked here.
- **Not done:** the server-level 1/2/4/8-stream run (the table above is forward only), batched/bounded prefill (item 1; `--prefill-chunk-size` already bounds per-step prefill through `MaxPrefillTokensPerStep`, not verified on this host), and items 3-5.

#### 2.12.12 Scheduler-chunked prefill and packed prefill, served (#2575)

Source: issue #2575 items 1 and the 4-stream gap, 2027-01-02, branch `issue/2575-nemochonk-serving-gap` (base `19a73f9bf` plus the 2.12.11 bench seams; Release build of `DotLLM.Cli`). Same model, box and method as 2.12.10 (Mistral 5 Nano 95B-A7B MXFP4-Q8_0, Strix Halo Radeon 8060S, `serve --no-ui --device vulkan --ctx-size 8192`, N concurrent streaming `/v1/chat/completions` clients with four distinct chat prompts of 16-19 tokens, temperature 0, 200 new tokens each; the client is a small script, kept under the session scratch dir). Baseline = the same tree with only the `DOTLLM_SCHED_PROFILE` instrumentation, no chunking and no packed prefill. Timed runs started at 59-67 C (ACPI thermal zone); base and new servers were started alternately, two rounds each (the interleaved table below, both at 61.9 C), plus three non-interleaved rounds per arm earlier in the session.

**Where the 4-stream time goes (`DOTLLM_SCHED_PROFILE=1`, baseline, 199 decode steps per run).** The scheduler is not the gap: every decode step ran a full batch (4x199 and 8x199 in the batch-size histogram), the gap between steps is 0.005 ms, host sampling 0.8 ms of the step and the rest of the post-forward work 0.5 ms.

| Streams | step wall | admit + prefill / step | decode forward | post (commit, sampling) | decode-phase tok/s |
|---|---|---|---|---|---|
| 4 | 59-67 ms | 4.3 ms (the 4 prompts prefilled one after another, about 0.8 s, 200-216 ms each) | 56-62 ms | 0.9-1.3 ms | 63.5-66.8 |
| 8 | 85-96 ms | 9.0 ms (about 1.7 s) | 81-85 ms | 2.0-2.5 ms | 87.7-93.3 |

So the decode phase is at the forward-only figure of 2.12.11 (64.8-69.8 at 4 rows); what the served total loses against it is the serial prefill of the short prompts (25-token prefill = about 200 ms, expert-weight-bandwidth-bound: 7.4 ms per token against 0.8 ms per token in a 6k-token prompt).

**What shipped.**

1. *Packed prefill* (`DOTLLM_NEMOCHONK_VK_BATCH_PREFILL`, default on with batched decode): prompts of at least `PrefillBatchMinTokens` = max(9, dense-GEMM minimum, ceil(grouped-expert minimum / top-k)) tokens are prefilled in one forward, up to 8 segments and one 512-token chunk. The state-free stages run once over all segments' tokens (so the routed experts read their weights once, not once per prompt); the per-sequence stages (conv, scan, KV store, indexer, MQA) run per segment with their own state, KV and position; each segment's last row goes through its own single-row LM-head GEMV. The length floor is what keeps it bit-identical: a segment long enough that solo and packed chunks pick the same dense / grouped kernels. Prompts below the floor, prompts with an adapter, and mixed dense/sparse-attention sets stay alone.
2. *Scheduler-chunked prefill* (`IModel.SupportsSchedulerChunkedPrefill`, opt-in, nemochonk Vulkan only; `DOTLLM_SCHED_CHUNKED_PREFILL=0` disables): a prompt longer than one chunk is prefilled one 512-token chunk per scheduler step (the model's own internal chunk size, so the numerics are those of the whole-prompt prefill), with the running decodes stepping in between.
3. `DOTLLM_SCHED_PROFILE=1`, the per-step breakdown above (off by default).

**Served totals, interleaved, two rounds, start 61.9 C** (every stream of every arm and round byte-identical to every other; 4 and 8 streams):

| Streams | base total tok/s | new total tok/s | base first token (all streams) | new first token |
|---|---|---|---|---|
| 4 | 58.8, 60.0 | 62.2, 62.2 | 1.01-1.04 s | 0.58 s |
| 8 | 78.8, 80.8 | 84.5, 88.9 | 1.89-2.02 s | 0.74-0.83 s |

Non-interleaved rounds earlier in the session (new server, 59-67 C): 1 stream 32.3-32.9 tok/s (first token 0.21-0.22 s); 2 streams 41.7-42.3 (0.27 s); 4 streams 64.7 / 66.8 / 66.1 (first token 0.35-0.51 s); 8 streams 92.0 / 92.4 / 91.7 (0.50-0.70 s). The same arm measured in the hotter condition of the baseline rounds (65-74 C) gave 61.8-62.0 at 4 streams and 82.8-85.4 at 8 (the 2.12.10 and baseline figures of 61.7-62.5 and 81.6-84.0 are from that condition), so the absolute figures move by about 5 % with the chip's temperature and the base/new comparison is only valid inside one interleaved session. **The 65 tok/s total at 4 streams is reached in the cooler runs (64.7-66.8) and missed in the interleaved 61.9 C ones (62.2).** Decode-phase throughput (after the first token) is 65-69 tok/s at 4 streams in every new run.

**Prefill stall (item 1).** Four 400-token streams running, then a 6024-token prompt submitted 4 s in (the prompt's own prefill alone is 12.1 s, 498 tok/s):

| | longest inter-token gap of the running streams | the long prompt's first token |
|---|---|---|
| base | 12 858 ms (every stream held for the whole prompt) | 12.92 s |
| chunked (and packed) | 1 174-1 305 ms (one chunk; one 2 308 ms gap was a held-back incomplete UTF-8 token spanning two steps) | 13.24-13.48 s |

The long prompt finishes about 0.3-0.6 s later; the five texts (four streams and the long prompt) are identical to the baseline's.

**Identity.** At temperature 0, each of the four prompts alone against its stream in the 4- and 8-stream runs: 36 of 36 streams (3 rounds x (4 + 8) streams) byte-identical to the solo run of the same prompt. Real model, logits: packed prefill against solo prefill 0 of 28 rows differ bitwise (4 prompts, 16-19 tokens, then 6 decode steps); batched decode rows against solo rows, as in 2.12.10 (0 of 52). Tiny fixtures: packed prefill against solo, F32 and Q8 dense files and the top-k 2048 dense-attention shape, bit-identical; mutant tests (state / KV / position row shift in the packed prefill) change the logits.

**Mutants (packed prefill, all against `NemoChonkVulkan*` `BatchedPrefill*`, real-model test included):** scan row offset dropped, LM head reading the first instead of the last row of a segment, MQA grid of one row per segment, kv_store grid of one row per segment, KV length advancing by one, dense GEMM disabled for packed prefill, grouped GEMM disabled for packed prefill, and the length floor removed: all 8 killed. (Disabling the dense or grouped GEMM kills only the real-model and F32 tests, as the kernel choice changes the reduction order on that data; it is what the length floor protects.) Chunked-prefill scheduler tests: 6 mutants killed, 1 equivalent survivor (the cancel guard, already handled by the sweep that runs first in `Step`), and one dead gate removed.

**Caveats.** Packing applies to prompts at or above the length floor (`PrefillBatchMinTokens`; 32 on the tiny parity file, lower on the real model, where 16-19-token chat prompts packed in the identity test and the served runs); shorter ones prefill alone. The gain is the prefill of short prompts arriving together; a lone prompt prefills as before. The 8-stream total is decode-forward-bound (80-85 ms per step for 8 rows).

**Not done:** items 3-5 of #2575; a device-side argmax to take the 0.5-1.4 ms of host sampling and commit out of the step; batched prefill of the LoRA/adapter case.

**Review follow-up (#2575, PR #2579): chunk size, arrivals during a long prefill.** Same model, box, build type and flags as above; figures are from one session, temperatures read from the ACPI zone 62.9-96.9 C around the runs (the box was hot, the arms alternated so both saw the same conditions).

*Chunk size vs bit identity.* Last-row logits of a 1,700-token prompt, whole-prompt prefill against the prompt fed in chunks of c on one sequence state (real model, host split 512; `ChunkedPrefill_AtHostBoundaries_IsBitIdenticalToWholePrompt_UnalignedSizesMeasured`): **c = 64, 100, 256, 512, 700, 1024 bit-identical; c = 8, 16, 32 differ** (max |dlogit| 2.63 / 1.36 / 1.36, KL 4.6e-6 / 2.3e-6 / 2.3e-6): the cause was not isolated (16-19-token prompts at position 0 pack bit-identically, so it is not simply the row count; the difference appears with KV history at depth). The tiny fixtures (host split 128, sizes 100-512) are bit-identical at every size. Because the safe size range is model- and file-dependent, the scheduler now rounds a requested `--prefill-chunk-size` down to a multiple of the host's own split (at least one host chunk, logged once), so its boundaries are the host's split points whatever is requested; a test (`ChunkedPrefill_ExplicitCap_IsAlignedToTheHostSplit`) fails without that rounding.

*Head-of-line blocking of new arrivals.* A 7,000-word prompt (about 6k tokens, about 12 s of prefill) submitted at t = 0 and a 12-token request ("Reply with the single word: pong") submitted at t = 1 s, streaming; time from sending the short request to its first streamed token:

| | short request's first token | long prompt's first token |
|---|---|---|
| before (carried chunk consumed the whole step budget) | 10.97, 11.19, 12.56, 14.79 s | 11.98, 12.19, 13.56, 15.78 s |
| after (one carried chunk per step, new prompts admitted beside it) | 1.25, 1.86, 1.91, 1.95 s | 12.10, 12.23, 12.39, 13.55 s |

Before, the short request waited for the whole long prompt (its first token arrived within 0.1-1 s of the long prompt's); after, it is served within 1-2 chunk times (a step is one carried chunk plus the new prompt's prefill). The long prompt's own first token is unchanged within the run-to-run and thermal spread (12.1-13.6 s against 12.0-15.8 s). Both arms' short-request texts are identical.

#### 2.12.13 Second interleaved round against llama.cpp `bbc3aab`, and `llama-server --parallel 4` (#2517, #2571, needs-re-measure item 20; 2027-01-02)

Source: 2027-01-02 17:25-18:31 UTC, the same session as 2.13.1 (driver 32.0.32031.5009, ResourceLock `gpu` + `cpu-bench` held, census before and after every block: idle Docker Desktop, `vmmemWSL` and `ollama` only). dotLLM `origin/dev` `3658ad11c` (Release CLI), llama.cpp
`bbc3aab (179)` (`C:\Development\llama.cpp-nemochonk\build-vk`; a `llama-server` target was added to that build for this round with `-DLLAMA_BUILD_SERVER=ON`, ggml untouched). File `Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf`. Model loads 30-45 s (page cache warm). Each bench block started at an ACPI zone of 56.9-61.9 C
(waited to <= 62 C, up to 420 s); a run heats the box by 10-25 C by its end. dotLLM `bench --device vulkan` with its default warm-up rep (excluded, as llama-bench's own warm-up is); llama.cpp `llama-bench -ngl 99` (no `-fa`, the build's default), 2-3 reps. Order, alternating: D La Lb Db Dc | Dc Db Lb La Da (a: pp512 random ids + tg128; b: pp6144 (tiled seed for dotLLM, random for llama.cpp, as in 2.12.8) + tg128 after it;
c: the 16,384-token depth).

| figure | dotLLM round 2 | llama.cpp `bbc3aab` round 2 | dotLLM / llama.cpp | round 1 (2.12.8) |
|---|---|---|---|---|
| pp512 (random ids) | 418 (reps 404-610) in the first block, 580 (579-624) in the last | 597.9 +/- 5.9, 600.2 +/- 4.9 | **0.70 and 0.97** by block median | 0.92 |
| tg128, depth 0 | 28.4 (27.8-30.3) first block, 33.4 (32.9-33.6) last | 31.0 +/- 0.1, 31.1 +/- 0.2 | 0.92 and **1.07** | 1.07 |
| pp6144 (**not like for like**: dotLLM tiled seed, llama.cpp random ids; the tiled prompt flatters a MoE, 2.12.8 and the prompt-source note) | 597.8 (595.8-599.8), 593.4 (591.6-595.2) | 564.9 +/- 0.3, 598.9 +/- 1.7 | 1.06, 0.99 (not a like-for-like ratio) | 0.88-0.95 (same caveat) |
| tg128 after a 6,144-token prompt | 31.0 (31.0-31.1), 30.9 (30.9) | 28.9 +/- 0.9, 29.0 +/- 0.9 (`-d 6144`) | **1.07** | 1.10 |
| tg128 at 16,384 depth | 30.0 (29.9-30.0), 30.4 (30.3-30.4) | 28.7 +/- 0.2, 28.9 +/- 0.1 | **1.04-1.06** | 0.96 |
| pp36000, tg128 after 36K | not run (time) | not run | - | 0.95, 1.19 (not like for like) |

- **The first dotLLM pp512 / tg128 block is a degraded one, and is kept.** It started at 56.9 C, right after a session of Qwen4 work (the Mistral file's load took 45 s); its warm-up rep and all three timed reps were slow (pp512 404-610, tg128 27.8-30.3) and its 6K and 16K
  siblings ran at full speed. Its cause was not established (a first-run-after-cache-eviction effect is the guess; the start temperature was the lowest of the session). Read pp512 as **0.70-0.97** and tg128 as **0.92-1.07**; the last block is the clean one and agrees with round 1 (pp512 607.2 then, 580-624 now; tg128 33.5 then, 33.4 now).
- Decode at depth is now a lead on all three depths (1.07 / 1.07 / 1.04-1.06); round 1's 16K **0.96** was a single sample with a 27.63 dotLLM decode against 28.83 (its dotLLM decode here is 29.9-30.4, so the round-1 figure was probably a slow-state read; llama.cpp 28.7-28.9 in both rounds).
  The two rounds use the same llama.cpp binary (`bbc3aab`), so the differences between rounds are the box's state and dotLLM changes since `059facba0` (not enumerated here).
- Not comparable with 2.12.8's llama.cpp column in one respect: that round's llama.cpp pp512 was 660.75 +/- 9.22 (this round 598-600), as the 2.12 notes say, the box swings about 10 % between sessions.

**`llama-server --parallel 4` against `dotllm serve --no-ui`, 4 concurrent chats** (needs-re-measure item 21). Same client for both (`client.py` of 2.12.10: one streaming `/v1/chat/completions` per stream, four distinct short chat prompts, `max_tokens` 200, temperature 0; the delta of content or reasoning content each counts as one token;
the model emits reasoning first). dotLLM: `serve <gguf> --no-ui --device vulkan --ctx-size 4096 --keep-alive 7200`; llama.cpp: `llama-server -m <gguf> -ngl 99 --parallel 4 -c 16384` (4 slots of 4,096, flash attention and warm-up at the build's defaults), one server process per arm, each arm served one untimed warm-up request, then three 1-stream
requests, then three 4-stream rounds. Order D L L D, each arm from a cold server start (load 37 s dotLLM, 67-70 s llama.cpp) and an ACPI zone of 60.9-61.9 C at launch; **these are hot-start arms: the zone read 68-69 C when the timed requests began**, for both engines alike.

| | dotLLM (2 servers) | llama.cpp `bbc3aab` (2 servers) |
|---|---|---|
| 1 stream, total tok/s incl. prefill (decode-only) | 32.4-32.9 (33.6-34.2) | 29.5-29.7 (30.2-30.4) |
| 1 stream, first token | 0.21-0.25 s | 0.14-0.18 s |
| 4 streams, total tok/s incl. prefill, rounds 1-3 | 63.0, 63.3, 63.8 / 64.0, 64.4, 64.7 | 42.9, 64.4, 64.4 / 61.4, 65.0, 65.0 |
| 4 streams, decode-phase total tok/s | 65.2-67.0 | 66.4-67.3 |
| 4 streams, per-stream tok/s | 15.7-17.0 (the slowest stream 15.7-16.2) | 16.6-16.8 (all four equal) |
| 4 streams, first token of the slowest stream | 0.55-0.58 s on round 1, 0.35-0.36 s after | 6.75 s and 1.13 s on round 1 (cold), 0.37-0.39 s after |

- **At 4 streams the two engines tie on total throughput: dotLLM 63.0-64.7 against llama.cpp 61.4-65.0 (0.97-1.05x; 0.98-1.00x on the repeat rounds 2-3, 64.4-64.7 against 64.4-65.0).** dotLLM leads a single stream by 1.09-1.11x (32.4-32.9 against 29.5-29.7). llama.cpp's decode-phase total is 1-3 % above dotLLM's at 4 streams (66.4-67.3 against 65.2-67.0);
  llama.cpp's first 4-stream round after start is slow to first token (6.75 s and 1.13 s; its graph and pipelines for a new batch shape), which the second and third rounds do not show (cause not attributed); dotLLM's first round has a smaller one (0.55-0.58 s).
- dotLLM's per-stream rates are not uniform (the last stream 15.7-16.2 against 16.3-17.0 for the others; cause not investigated); llama.cpp's four streams are identical to 0.1 tok/s.
- The external figure quoted in 2.12.9-2.12.12 (about 65 tok/s total at 4 streams, 17 tok/s each, another OS and driver) is confirmed as a same-box reference: **llama.cpp 4 streams here 61.4-65.0 total, 16.6-16.8 each**. The 2.12.10 target ">= 65 tok/s" is met by llama.cpp in its repeat rounds and by dotLLM in the cooler runs of 2.12.12, not in the interleaved ones; dotLLM's 4-stream total is now **a tie with `llama-server --parallel 4`, within the 5 % noise of the box**.
- Not run: 2 and 8 streams on llama.cpp, long-prompt mixes, `--parallel 4` with `-np` slots at a larger context, the K-quant file (per-row forwards by default for dotLLM, 2.12.10).

### 2.13 Qwen4-35B-A3B UD-Q4_K_M, decode at depth, Vulkan, Strix Halo

#### 2.13.1 Re-baseline against llama.cpp `bbc3aab` (issue #2239 step 0, 2027-01-02)

Source: issue #2239, Fable review 1.1 / 1.3 / 1.4 / 1.5, 2027-01-02 15:50-17:40 UTC. Every ratio in 2.13.2 and in the 2026-12 scoreboards on #2239 is against llama.cpp
`c3e91d61` (2026-12-04); upstream has since landed fused MoE expert kernels, command-buffer reuse and the density-gated `MUL_MAT_VEC_ID` (up to 64 tokens), so this
section repeats the protocol against llama.cpp `bbc3aab` (2026-12-23, build 179; the tree that produced 2.12, `llama-bench` and a `llama-server` target built from it with
`-DLLAMA_BUILD_SERVER=ON`, no ggml rebuild), **and against `c3e91d61` in the same blocks** so the upstream change is measured and not inferred across dates.

- dotLLM `origin/dev` `3658ad11c` (Release; CLI `rel-3658ad11`), model `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` (two shards, 32.76 GiB), MTP sidecar `mtp-Qwen4-35B-A3B-Q8_0.gguf`.
  llama.cpp `-ngl 99 -fa 1` (server: `-fa on -c 4096 -np 1 --no-warmup`); llama-server MTP = the model's embedded block, `--spec-type draft-mtp --spec-draft-n-max K`.
- AMD Radeon 8060S, driver 32.0.32031.5009 (Adrenalin 26.12.1, driver date 2026-12-13, **installed 2026-12-18 16:08** per `setupapi.dev.log`: the driver of 12-30 and of today, **not** of the 12-14 scoreboard, whose driver was not recorded). CPU threads: the engines' defaults (dotLLM 0 = auto, llama.cpp default).
  Single box, ResourceLock `gpu` + `cpu-bench` held for the whole session, a census before and after every block: only idle Docker Desktop, `vmmemWSL` and `ollama` (PID 4840, idle, no model) were ever
  present; no foreign dotnet, llama or test process. Every block started at an ACPI zone of 55.9-61.9 C (waited to <= 62 C; one hot-start arm noted below).
- dotLLM instruments: the resident `Qwen4ExpRowProbe` (`pf 512` on random ids = llama-bench's stream; `decab` = 1-row decode steps on a growing context, both arms set to the same value so the two arms are
  a noise control; `fwd N`), F16 KV (llama.cpp's KV type); and the CLI (`bench`, `run`, default KV = tq8). The probe's figures are forward walls, not end to end. Probe blocks include no warm-up except where they say so
  (`pf` discards one warm-up rep; the `decab` steps follow 4 untimed steps). llama-bench discards its own warm-up.
- Blocks interleaved dotLLM (D) / new llama.cpp (N) / old llama.cpp (O): D N O | O N D | D N O for plain, 3 blocks per engine; depth D N O | O N D | D D N O; 60-180 s between blocks, each block under 3 minutes of GPU work.
  Raw output: the session scratch dir (`rb/results.log`, `rb/census.log`).

**Plain vs plain** (ratio > 1 = dotLLM faster; "old" = `c3e91d61` in the same session):

| workload | dotLLM | llama.cpp `bbc3aab` | llama.cpp `c3e91d61` | dotLLM / `bbc3aab` | dotLLM / `c3e91d61` |
|---|---|---|---|---|---|
| tg128, depth 0 (probe 1-row step, F16 KV, 128 steps x 3 blocks) | 48.9-49.2 tok/s (20.33-20.44 ms) | 39.4 (+/- 4.2, the first block), 46.3, 48.9 | 42.1, 42.6, 43.7 | **1.00-1.06** (1.24 against the 39.4 block) | 1.13-1.16 |
| tg64, depth 0 (the depth runs) | - | 47.4, 48.1, 48.4 | 44.3, 44.7, 44.9 | - | - |
| tg64 @ 8192, random ids (probe, F16 KV) | 42.8-43.1 (23.2-23.4 ms) | 38.1 (+/- 3.2), 42.0, 42.5 | 38.9, 39.2, 39.6 | **1.01-1.13** | 1.08-1.11 |
| tg64 @ 16384, random ids (probe, F16 KV) | 42.4-43.0 (23.3-23.6 ms) | 41.2, 41.6 | 38.3, 38.7 | **1.02-1.04** | 1.10-1.12 |
| tg64 at 0 / 8192 / 16384, **CLI default path** (`bench --depth-list 0,8192,16384`, tq8 KV, tiled seed, 2 processes x 3 reps) | 48.2-48.9 / 46.5-46.9 / 45.9-46.3 | 47.4-48.4 / 38.1-42.5 / 41.2-41.6 | 44.3-44.9 / 38.9-39.6 / 38.3-38.7 | **1.00-1.03 / 1.09-1.23 (1.09-1.12 on the two clean blocks) / 1.10-1.12** | 1.07-1.10 / 1.18-1.21 / 1.19-1.21 |
| pp512, random ids (probe `pf`, 3 reps x 2 per block) | 1083-1132 (block medians 1112, 1102, 1117) | 1042, 1170, 1331 | 1086, 1144, 1155 | **0.83-1.07, median 0.95** (pairs: 1.07, 0.95, 0.83) | 0.95-1.02 |
| tg128 end to end (CLI `run --no-mtp`, tq8 KV, 4 prompts x 2 processes; llama-server plain, 4 prompts x 2 reps x 3 servers) | 47.9-48.7 | 45.7-47.9 | - | **1.00-1.07** | - |

- **Upstream moved.** On the same box and session, `bbc3aab` decodes about 6-12 % faster than `c3e91d61` at depth 0 (tg128 46.3-48.9 against 42.1-43.7; tg64 47.4-48.4 against 44.3-44.9) and at depth 7-9 % faster at 16K (41.2-41.6 against 38.3-38.7) and about 6-9 % at 8K on its two clean blocks (42.0-42.5 against 38.9-39.6; the third block read 38.1 +/- 3.2). Its pp512 is not separable from the old build's in this noise (1042-1331 against 1086-1155).
  The 2026-12-14 "1.02-1.06 plain" lead and the 12-30 "1.08-1.22 at 8K" lead are therefore **ties to small leads against current llama.cpp**: plain decode is a tie, decode at depth a lead of 1-13 %.
- **The llama.cpp `bbc3aab` arm is noisy.** Three llama-bench blocks of the same binary read 1042 / 1170 / 1331 (pp512) and 39.4 / 46.3 / 48.9 (tg128); the first block (39.4 +/- 4.2) had slow reps inside it. A 2-block smoke
  before the interleaved blocks read 1204 / 49.14. dotLLM's three probe blocks read 1083-1132 and 48.9-49.2. Quote ranges, not the best pair.
- **Confound 1.3, resolved as far as the data go.** (a) Like for like (tg64), the `c3e91d61` binary reads 44.2-45.4 at depth 0 and 37.3-39.9 at 8K on 12-30 and 44.3-44.9 and 38.9-39.6 today: **no swing between 12-30 and now**. The drop is a step between 12-14 (tg 46.3-46.7, d8192 43.7-44.1) and 12-30 that has persisted.
  The installed driver (32.0.32031.5009) dates from **2026-12-18**, after the 12-14 scoreboard and before 12-30; the 12-14 driver was not recorded, so the step coincides with a driver change but that is not shown to be its cause. dotLLM's own 1-row step moved by less than 2 % across the same sessions (12-14 probe 21.0-21.4 ms,
  12-30 `decstage` 20.86 ms, today 20.3-20.4 ms in `decab`; different probe commands, so only roughly comparable), which is why the 12-30 ratios rose without a dotLLM speed-up. The 12-30 ratios against `c3e91d61` are valid as same-session ratios; against the current upstream they are superseded by the table above.
  (b) **Random ids against the tiled seed make no difference to dotLLM's decode**: at 8192 the probe's steps on a random-id context read 23.29, 23.29, 23.20 ms
  (42.8-43.1 tok/s) and on the tiled seed 23.38, 23.19, 23.22 ms (42.7-43.1), 3 blocks each (the two arms of each `decab` are the same setting, so they also bound the noise: within 0.3 %). The 12-30 `decstage` rows of 2.13.2
  (21.51 ms random, 22.26 ms tiled at 8K) are GPU-timestamp sums of a different command, so they are not comparable with these walls. The CLI `bench --depth` figures of 2.13.2 (tiled seed) were not re-run as such in this round, but the CLI default-path row above (tiled seed, tq8) agrees with the random-id probe at depth.

**Default CLI path as a whole** (`dotllm run --device vulkan --mtp-head <Q8_0 sidecar> --temp 0 -n 128`, no other flag: adaptive K + suffix automaton + M2 + greedy pin, tq8 KV, one cold process per prompt, 3 processes per prompt;
llama-server `cache_prompt=false`, `top_k 1`, raw `/completion`, 128 tokens, 2 reps per prompt over 3 (plain) or 3 (K=2) servers). The prompts are the four `Qwen4ExpRowProbe` prompts of the 12-14 scoreboard. Draft counts are non-zero on every dotLLM prompt
(accepted/drafted 78/98, 70/98, 74/101, 67/100) and every device line says `vulkan`.

| prompt | dotLLM default | dotLLM `--speculative-k 2` | dotLLM `--no-mtp` | llama.cpp default (no speculation) | llama.cpp `draft-mtp` K=2 (accepted/drafted) | llama.cpp `draft-mtp` K=3 | default / llama default | default / llama K=2 |
|---|---|---|---|---|---|---|---|---|
| 0 | 67.2-70.0 | 68.9-69.5 | 47.9-48.4 | 46.8-47.9 | 56.3-61.4 (70/112) | 39.5-53.4 | 1.40-1.50 | 1.09-1.24 |
| 1 | 62.4-62.9 | 62.2-62.6 | 48.0-48.4 | 45.7-47.1 | 57.1-61.3 (71/110) | 51.9-56.5 | 1.32-1.38 | 1.02-1.10 |
| 2 | 65.2-66.1 | 65.8-66.2 | 48.3 | 45.7-47.1 | 63.3-68.1 (77/100) | 55.6-59.5 | 1.38-1.45 | 0.96-1.04 |
| 3 | 60.1-60.5 | 59.7-60.2 | 48.1-48.7 | 45.7-46.9 | 60.5-64.8 (74/106) | 53.5-55.0 | 1.28-1.32 | **0.93-1.00** |
| mean | about 64.4 | about 64.6 | about 48.3 | about 46.5 | about 61.7 | about 53 | **about 1.38** | **about 1.04** |

- llama.cpp `draft-mtp` is supported by this build and works on this model (embedded block, no refusal); its best setting here is K=2 (its default K=3 is 10-15 % lower, and prompt 0 at K=3 is 39.5 on the first rep). The 12-14 figures were dotLLM 1.28-1.49x
  llama's default and about 1.11x its K=2; the default-vs-default lead is about the same (1.28-1.50), and **the lead over llama.cpp's best setting is to about 1.04 on average, a tie, with prompt 3 slightly behind (0.93-1.00) and prompt 0 ahead (1.09-1.24)**:
  llama.cpp's K=2 MTP mean went from about 56.9 (12-14, `c3e91d61`) to about 61.7 tok/s (+8 %), dotLLM's default rose on prompt 0 (44.9 on 12-14, 67-70 now: the greedy pin and M2) and is otherwise where it was.
- The CLI default no longer loses to its own plain on any prompt (prompt 0 was 0.96x on 12-14; now 1.40x `--no-mtp`), and `--speculative-k 2` is the same as the default within 1 % with identical accepted/drafted counts on all six runs (the default's effective K is not printed in `--json` mode; the two columns may be the same path).
- llama.cpp's second rep on every server was 5-8 % below its first (56.3-57.3 against 60.1-61.4 on prompt 0): read the ranges, not the first rep.
- Not run: a K=4 llama.cpp arm, and a long-prompt / copy-heavy prompt (the suffix-automaton path on the code-edit prompt).

**Row-count table** (ms for an N-token forward after a 16-token context, random ids unless noted). dotLLM has two instruments here, and they differ by a first-forward-on-a-fresh-state cost of about 2.7 ms at 1 row growing to 4.5 ms at 5 rows: **steady state** = `decab` with `PROBE_ROWS=N` (32 consecutive N-row steps on a growing context, both arms the same setting, median, 1 block; this is the like-for-like instrument, and at 1 row it is the same as the decode figures above), and **fresh state** = `fwd N` (fresh state per rep, median of 15, 2 blocks), which is what the 12-14 table used (on the default real text). llama.cpp = N / `llama-bench -p N -n 0` t/s, 5 reps, 2 blocks each. A first probe attempt right after process start (no warm-up) was erratic (medians 30-68 ms, min as below) and is discarded; the figures below are from a warmed process.

| N | dotLLM steady state | dotLLM fresh state, random ids | dotLLM fresh state, real text (the 12-14 basis) | llama.cpp `bbc3aab` | llama.cpp `c3e91d61` | steady state / `bbc3aab` (< 1 = dotLLM faster) |
|---|---|---|---|---|---|---|
| 1 | 20.4-20.5 | 23.1-23.2 | 20.8 | 21.0-21.2 | 22.3-22.4 | **0.96-0.97** |
| 2 | 24.1-24.2 | 27.7-27.9 | 25.0 | 24.0-24.2 | 25.7-25.9 | 1.00 |
| 3 | 26.9 | 31.1-31.4 | 27.9 | 26.2-26.6 | 28.6-30.5 | 1.01-1.03 |
| 5 | 31.4-31.6 | 36.0-36.3 | 33.5 | 36.2-36.3 | 38.7-39.1 | **0.87** |
| 8 | 39.5-39.9 | 44.3-44.4 | 42.5 | 60.9-62.6 | 48.6-48.7 | **0.63-0.66** |
| 12 | not measured | 60.6-61.4 | - | 51.6-52.2 | 118.4-118.5 | fresh-state 1.16-1.19 |
| 15 | not measured | 70.6-71.4 | - | 56.5-57.3 | 123.9 | fresh-state 1.23-1.26 |
| 16 | 62.7-63.2 | 66.1-66.4 | - | 58.0-58.1 | 123.9-124.3 | **1.08-1.09** |
| 24 | not measured | 103.4-103.7 | - | 70.0-70.9 | 135.9-137.2 | fresh-state 1.46-1.48 |
| 32 | 107.4-107.8 | 109.7-110.0 | - | 83.7-84.0 | 144.3-144.5 | **1.28-1.29** |

- **The earlier "3- and 5-row walls are 1.3-4.1 ms above 12-14" is an instrument effect, not a regression:** on the 12-14 basis (real text, fresh state) the same probe reads 20.8 / 25.0 / 27.9 / 33.5 / 42.5 ms for 1 / 2 / 3 / 5 / 8 rows, against 12-14's 21.0-21.4 / 26.5 / 27.8-29.8 / 32.2-33.1 / 47.5. Random ids route to more distinct experts than the tiled prompts (2.13 prompt-source note), which costs a few ms at 3-8 rows.
- Against `c3e91d61` dotLLM led from 5 rows up; against `bbc3aab` it is **ahead at 1 row (3-4 %), tied at 2-3 rows, ahead at 5 and 8 rows** (llama.cpp's fused-expert path runs to 8 tokens and is slower than its own old build at 8 rows, 60.9-62.6 ms against 48.6-48.7, then drops to 51.6 ms at 12 rows on its `MUL_MAT_VEC_ID` density gate) and **trails from 16 rows: 1.08-1.09x at 16, 1.28-1.29x at 32**
  (the fresh-state 12-24-row rows trail by 16-48 %, about 3 ms of which is the fresh-state cost). dotLLM's steady-state curve is about 2.8 ms per row from 16 to 32 rows; llama.cpp's is about 1.6.
- llama.cpp's 16-32-row forward is 1.1-1.3x cheaper than dotLLM's, so #2390 (wide copy rounds) has a measured comparator: a 32-row forward costs llama.cpp about 84 ms against dotLLM's 108 ms.

**Cold first prefill** (review 1.5; `dotllm bench -p 512 -n 1 -r 6 --warmup 0 --random-ids --cache-type-k f16 --cache-type-v f16`, a fresh process per arm, model loaded first (about 21 s); llama-server started with `--no-warmup` (**not its default**, so its first-request figure is the no-warm-up case), six successive 512-token random-id `/completion` requests, `cache_prompt=false`; numbers only):

| arm | rep 1 | rep 2 | rep 3 | rep 4 | rep 5 | rep 6 |
|---|---|---|---|---|---|---|
| dotLLM process 1 (tok/s) | 1013 | 1037 | 1052 | 1054 | 1054 | 1049 |
| dotLLM process 2 | 1013 | 992 | 1057 | 1050 | 1051 | 1043 |
| dotLLM process 3 | 1016 | 1024 | 1040 | 1059 | 1040 | 1056 |
| llama-server 1 | 272 (1885 ms) | 1137 | 1135 | 1131 | 1141 | 1128 |
| llama-server 2 | 391 (1309 ms) | 1131 | 1137 | 1143 | 1131 | 1139 |
| llama-server 3 | 383 (1336 ms) | 1134 | 1141 | 1154 | 1155 | 1159 |

dotLLM's first prefill after load is 1013-1016 tok/s against 1040-1059 steady state (3-4 % low; the 12-14 block A1 read 910-948 against 1244-1268, 0.73-0.76 of steady, so the ramp is no longer visible in this CLI run; whether that is a load-time warm-up or the session was not established). llama-server's first
request after start with `--no-warmup` is 0.24-0.34 of its steady state (272-391 tok/s, 1.3-1.9 s for 512 tokens; not attributed, and its default warm-up would remove part of it). The CLI steady figure (1040-1059) is 5 % below the probe's 1083-1132: a different instrument (not investigated). No fix attempted.

**Scoreboard, plainly** (2027-01-02, this box, against current llama.cpp `bbc3aab`): dotLLM **leads** on the default CLI path against llama.cpp's default (1.28-1.50x), on decode at 8K and 16K (1.01-1.13x and 1.02-1.04x F16; 1.09-1.23x and 1.10-1.12x on the CLI's tq8 path), and on 1-, 5- and 8-row forwards (0.96-0.97, 0.87, 0.63-0.66 of llama.cpp's ms; the 8-row figure is a cliff in llama.cpp's fused-expert path); **ties** on plain decode at depth 0 (1.00-1.06x), on 2-3-row forwards and on MTP against MTP at K=2 (about 1.04x mean, 0.93-1.24x by prompt);
**trails** on pp512 (median 0.95x, range 0.83-1.07x in a noisy arm) and on 16-32-row forwards (1.08-1.09x and 1.28-1.29x in ms). The 0.47x / 0.83x in the #2239 title and the 1.02-1.22x rows above are stale in both directions.

#### 2.13.2 Decode at depth against llama.cpp `c3e91d61` (2026-12-30; ratios superseded by 2.13.1)

**Read 2.13.1 first.** The ratios below are against llama.cpp `c3e91d61`, which decodes 8-12 % slower than `bbc3aab` on this box; against `bbc3aab` the same 8K rows are ties to leads of 1-13 % (F16 KV) and 9-23 % (tq8 CLI).

Source: issue #2239 (the 8K decode item), 2026-12-30 12:40-13:12 UTC. Model: `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` (two shards). dotLLM `origin/dev`
`d4f03412b`, Release, `DotLLM.Cli bench --device vulkan -p 16 -n 64 -r 3 --depth-list 0,4096,8192 --cache-type-k X --cache-type-v X` with X = `f16` or
`tq8` (tq8 is what an explicit Vulkan device runs with no flag), median of 3 reps after one warm-up. llama.cpp master `c3e91d61` (667), Vulkan,
`llama-bench -ngl 99 -fa 1 -p 0 -n 64 -d 0,4096,8192 -r 3`. AMD driver 32.0.32031.5009. ResourceLock `gpu` + `cpu-bench` held; the process check before and
after every block found no testhost, llama or other dotLLM process. Blocks in the order D0 (F16) L1 D1 (tq8) L2 D2 (F16) D3 (tq8) L3, 45-60 s idle between,
each under 3 minutes (the box throttles after about 3 minutes of sustained decode). D0 ran `--depth-list 4096,8192` only.

Prompt source: `dotllm bench --depth` fills the context with the tiled seed and decodes greedily; llama-bench fills it with random ids and feeds random ids
during tg (`--random-ids` is refused with `--depth`). The probe rows below repeat dotLLM on random ids.

| depth | dotLLM F16 (D0, D2) | dotLLM tq8 (D1, D3) | llama.cpp (L1, L2, L3) | ratio F16 | ratio tq8 |
|---|---|---|---|---|---|
| 0 | 47.9 | 47.8, 47.3 | 41.5, 44.2, 45.4 | 1.06-1.15 | 1.04-1.15 |
| 4096 | 43.7, 46.4 | 46.3, 44.3 | 35.9 +/- 4.0, 39.1, 40.1 | 1.09-1.29 | 1.10-1.29 |
| 8192 | 43.0, 43.6 | 45.6, 44.9 | 37.3, 39.8, 39.9 | **1.08-1.17** | **1.13-1.22** |

- Without L1 (llama.cpp's first block, low and noisy at 4K) the 8K ratios are 1.08-1.10 (F16) and 1.13-1.15 (tq8).
- **The 8K decode gap on #2239 is closed.** The 2026-12-14 scoreboard had dotLLM at 0.90-0.99x at 8K (probe 1-row forward, fresh state per rep, before
  #2372 and the router change). On the same instrument class today dotLLM leads at every depth.
- llama.cpp `c3e91d61` reads about 10 % lower today than on 12-14 (d8192 39.8-39.9 against 43.7-44.1, d0 44.2-45.4 against 46.3-46.7) while dotLLM's own
  numbers are about where they were. The driver may have changed between the two sessions. Quote same-session ratios only, not a dotLLM speed-up.
- Depth slope, d0 -> d8192 (ms per token): dotLLM F16 +2.0, tq8 +1.1, llama.cpp +3.1.

**Where dotLLM's context cost goes** (`benchmarks/Qwen4ExpRowProbe` `decstage`, F16 KV, GPU timestamps per stage, prefill once then 32 1-row steps on the
growing context, same process; `text random` = random ids for context and steps):

| ctx | forward ms, tiled text | forward ms, random ids |
|---|---|---|
| 512 | 21.25, 20.79 | 20.89, 20.83 |
| 4096 | 21.58 | 21.38 |
| 8192 | 22.26 | 21.51 (46.5 tok/s) |

Stage changes from 512 to 8192 (random ids): `attn_qproj` +0.20 ms (the indexer q projection, which only runs once attention turns sparse, at the 2,048-token indexer budget plus one block),
`ar_gather_partial` +0.13, `ar_gather_merge` +0.06, `ar_ix_score` +0.16, `ar_ix_select` +0.08. Most of this is a step of about 0.5 ms where attention turns
sparse; only score and select grow past it (+0.04 ms from 4K to 8K). No stage that grows with context is worth more than about 1 % of a token, so nothing was
built.

Not measured here: MTP against MTP at depth. The draft head attends densely over the whole context, so the default (MTP) path may still slope with depth.

## Needs re-measure

Gaps and stale rows, each of which a reader could mistake for a current figure:

1. **Flint on current dev vs llama.cpp** `dde879bc`: the 2026-11 smoke (pp512 1,967-1,988, tg64 90.0-90.4, 128K tg64 31.8)
   has no llama.cpp pair (likely unsupported or not tried); the ratios in 2.2 are from `0ae0e1976`.
2. **llama.cpp Vulkan on Strix for small dense models** (SmolLM-135M, Llama-3.2-1B Q8_0 at 81.8 tok/s, Bielik, Qwen2.5-0.5B):
   [PERFORMANCE.md](PERFORMANCE.md) section 6.2 says "not measured". Open since the May baseline.
3. **Embedding encoders vs llama.cpp on the current tree**: CPU (the ratio in section 6 is derived across sessions) and
   Vulkan (no llama.cpp `-ngl` embedding run has ever been made).
4. **Bolt (CPU and Vulkan LiLiCorr) vs llama.cpp** after #1042 / #1365 / #1420 / #1459. The CPU rows are single runs from
   2026-10-20; the Vulkan speculative row predates the Nemotron-H small-row GEMV tables.
5. **Qwen3.6-35B-A3B Vulkan MTP vs llama.cpp** after the MoE verify work (#1362, #1374).
6. **CPU prefill of Llama-family Q8_0 on Strix / Zen 5** (current engine vs llama.cpp). Rows in 4.2 are 2026-03 and
   2026-05 on other hardware and pre-date later CPU tuning and the .NET 11 result.
7. **CUDA Llama decode on the RTX 3060** (0.43x / 0.60x in the May baseline) after #124 / #125. Needs the user's go-ahead
   to use the T5500 and the GPU lock.
8. **Qwen3.8-27B in a quiet-box session**: the #1517 / #1520 table was taken in a slower state (-14 % for both engines);
   ratios are valid, absolutes are not records.
9. **Pruned Flash-Next Coder** (2.7): GPU heap, an F32-decoded control for the CPU divergence, MTP on more than two prompts,
   and ~8K prefill (llama.cpp 340 +/- 101 is too noisy to rank).
10. **Flash-Next UD-IQ4_XS** (2.8): interleaved pp512 and decode in a quiet-box session (the box drifted 278-545 tok/s).
11. **Tiled prefill hybrids** (2.9): Qwen3.8-27B and Qwen3.6 (hd256 path) after #1553, and llama.cpp for the models other
    than Qwen3-4B in the new/old table.
12. **TwIL-8B** (2.11, 4.4): depth 65536, a third round for 16K/32K and long prefill, `--decode-threads` sweep, a perturbation-verified
    q8_0 KV arm with KL, and a quiet-box repeat of the device-lost at depth 32768 (not reproduced quiet).
13. **#1717 overlay decode** (OLMoE `sel32.gguf`, ~4x slower than base per the PR): the overlay file was not available locally, so only
    the base figure was replayed. **#1699 Tev1-4B IQ4_NL**, **#1685/#1701/#1691 GLM-4.5-Air REAP-82B** and the CUDA PRs (#1689 etc.) were
    not replayed in the 2026-11-09 round.
14. **LFM3 decode after a long sliced prefill** (2.11): 24-41 tok/s vs 71 at the same depth when depth-fed. Cause found in #1741:
    the first decode token re-created every layer's lazy K/V (fixed by #1767; #1770 also covers a sliced prefill that ends inside
    the buffers but within one quantum of the edge). Re-measure the tg rows.
15. **Decode right after one long prefill on the other lazy-KV Vulkan hosts** (#1770): LFM2 / LFM2-MoE (LFM2.5-24B-A2B), the dense
    hybrids (Tev1, Bonsai-2, Qwen3.5 / OmniCoder, Qwen3.8-27B) and qwen4exp (Qwen3.8-Flash-Next, 2.7 / 2.8). Before #1770 a
    `bench -p N -n M` whose prompt ends on a 1,024-position growth edge (and some sliced prefills) charged the first decode token a
    full K/V re-create: +12-200 ms, growing with depth and model size, which is 0.65-0.69x tok/s at `-n 16` on LFM2.5-24B-A2B at 8K. Rows to re-check: any tg figure taken
    with no `--depth` after a prompt of 1,024 tokens or more, including the 2.8 "plain decode" row (its prompt length is not
    recorded). Short-prompt chat-style decode rows (2.1, 2.7 tg64 after pp512) are not affected.
16. **Inkling-2-Mini NVFP4 and Neutrino-2 on Vulkan in a healthy session** (2.14, 2.15): on 2026-12-31 the 17.5 GB NVFP4 model ran at 12-14 tok/s tg128 (30-31 on 12-30) from
    its second minute in a process, on `origin/dev` as well as on the #2523 branch; Neutrino-2 ran at 17-18 (22). Cause not established (a 16 GB WSL VM and Docker were resident; the 4.8 GB
    Neutrino-2 and the Olala model did not decay). The #2523 A/B ratios were taken inside that state.
17. **Neutrino-2 CUDA vs Vulkan on the RTX 3060** (2.16): re-measure once the Vulkan device loss on prompts of about 200 tokens and more is fixed, so pp512 has a Vulkan arm. The CUDA stage profile and the composite A/B are done (2.16.1).
18. **Muse Glimmer 1.5 30B on the RTX 3060 split vs llama.cpp** (3.3): the 0.22 / 0.69 row compares different placements. Re-run the
    llama.cpp arm with `llama-bench -dev Vulkan0 -ngl 40 -nopo 1 -p 512 -n 64` (39 layers + head on the GPU, host-op offload off) and
    report it beside the `-ngl 39` row, at least two interleaved rounds with the CPU quiet; confirm on b13665 that the Vulkan backend
    has the batch >= 32 offload (read only in `79513e8`); add a CPU-only Glimmer A/B (`-dev none` vs `--device cpu`) before attributing
    any prefill gap to the CPU tail; and a llama.cpp CUDA arm once a build that reads the file's pre-tokenizer exists.
19. **Neutrino-2 CPU kernel bench, same-tier control arm** (4.6, #2546): `Neutrino2KernelBench` shows 0.36 against 0.115-0.149 ns/w for identical nf4 Mac code under two tier labels. Add an ABBA same-tier-twice arm and report its spread before quoting a per-tier nf4 speed-up.
20. **Mistral 5 Nano Vulkan vs llama.cpp** (2.12.8, 2.12.13): round 2 done on 2027-01-02 (pp512 0.70-0.97 with a degraded first block, tg128 0.92-1.07, tg after 6K 1.07, 16K 1.04-1.06; pp6144 was tiled-seed against random ids, not like for like). Still open: pp36000 and tg after 36K like for like (both engines hot in round 1), a third pp512 / tg128 block to settle the degraded first dotLLM block, and the UD-Q4_K_XL file (2.12.5) against `bbc3aab`.
21. **Mistral 5 Nano concurrent serving** (2.12.9-2.12.13): `llama-server --parallel 4` measured on the same box on 2027-01-02 (4 streams 61.4-65.0 total, dotLLM 63.0-64.7, a tie; 1 stream 29.5-29.7 against 32.4-32.9). Still open: 2 and 8 streams on llama.cpp, a long-prompt mix, and the K-quant file (per-row forwards by default for dotLLM).
22. **Qwen4-35B-A3B against llama.cpp** (2.13.1): re-baselined on 2027-01-02 against `bbc3aab`; upstream masters after 2026-12-23 are not covered. Open: MTP against MTP at depth (the draft head attends densely); a llama.cpp `draft-mtp` K=4 arm and a copy-heavy / code-edit prompt for the suffix-automaton path; steady-state 12-, 15- and 24-row forwards (only 1-8, 16 and 32 rows were measured that way); a CUDA arm (nothing here ran on the RTX 3060); pp512 on real text like for like (the noisy llama.cpp pp512 arm makes 0.83-1.07 unresolved).
