# Muse Glimmer 1.5: image input (issue #2439, epic #2404)

Sources (all read, the first is executable and is the oracle):

- **llama.cpp 79513e8 (2026-12-19)** `tools/mtmd/models/muse-glimmer.cpp` (graph), `mtmd-image.cpp` `mtmd_image_preprocessor_muse_glimmer`
  (preprocessing), `mtmd-subcontext.cpp` (host-side permutations and masks), `mtmd-model.cpp` (hparams), `mtmd.cpp` (image markers),
  `src/models/muse-glimmer.cpp` (text graph).
- **transformers 5.22.1** `models/muse_glimmer/` (`modeling_muse_glimmer.py`, `processing_muse_glimmer.py`, `configuration_*`); read as text, not run
  (no PyTorch here), so HF is a second opinion on structure, llama.cpp is the numeric reference.
- `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, 1.7 GB), metadata and tensor table dumped with the `gguf` reader.

## The file

`general.architecture = clip`, `clip.vision.projector_type = muse-glimmer-1.5` (the older `muse-glimmer` differs only in the position-embedding axis swap and in video constants).
`patch_size 14`, `image_size 896` (the 32x32 position grid), `embedding_length 1536`, `feed_forward_length 8960`, `block_count 50`, `head_count 16` (head dim **96**),
`layer_norm_epsilon 1e-5`, `spatial_merge_size 2`, `projection_dim 6656`, `image_mean = image_std = 0.5`, `clip.use_gelu` (llama.cpp uses exact erf GELU for this projector).

| tensor | type | shape (ne0, ne1) |
|---|---|---|
| `v.patch_embd.weight`, `v.patch_embd.weight.1` | F32 | 14 x 14 x 3 x 1536 (two temporal taps) |
| `v.position_embd.weight` | F32 | 1536 x 1024 (32 x 32 grid) |
| `v.pre_ln.{weight,bias}`, `v.post_ln.{weight,bias}` | F32 | 1536 |
| `v.blk.N.ln1/ln2.{weight,bias}` | F32 | 1536 |
| `v.blk.N.attn_{q,k,out}.weight`, `ffn_up.weight` | **Q4_1** | 1536 x 1536 / 1536 x 8960 |
| `v.blk.N.attn_v.weight`, `ffn_down.weight` | **Q8_0** | 1536 x 1536 / 8960 x 1536 |
| `v.blk.N.{attn_q,attn_k,attn_v,attn_out,ffn_up,ffn_down}.bias` | F32 | |
| `mm.0.weight` / `mm.1.weight` / `mm.2.weight` | BF16 | 6144 x 4096 / 4096 x 4096 / 4096 x 6656, no biases |

No CLS token, no LayerScale, no q/k norm. `mm.2` is HF's `vision_projection` (it lives on the LLM side of the checkpoint); `mm.0` / `mm.1` are the adapter `fc1` / `fc2`.

## Preprocessing (`mtmd_image_preprocessor_muse_glimmer::preprocess`)

1. Cell = `patch_size * merge = 28` px. `max_tokens = image_max_pixels / (14*14*4)`. llama.cpp caps this at **1024 merged tokens** by default (`set_default_max_tokens(32*32)`, tunable
   with `--image-max-tokens`); the HF processor allows **4096** (`max_image_tokens`). dotLLM defaults to llama.cpp's 1024 (the cost of the ViT is quadratic in global layers: ~4096 patches
   at 1024 tokens, ~16384 at 4096) and exposes the cap. The two agree for every image below ~800k pixels.
2. Grid (`muse_glimmer_grid_size`, "aspect-ratio-preserving size" of transformers): `nph = H/28`, `npw = W/28` (doubles); if `nph*npw > max_tokens`, `nph = sqrt(max_tokens/ratio)`,
   `npw = nph*ratio` (`ratio = npw/nph`). Candidates are `{floor, ceil}` of each; keep those with `nph*npw <= max_tokens` and `nph, npw >= 1`; pick the one minimising
   `|nph/npw - H/W|`, ties to the larger token count. If none fits: round and clamp to >= 1. Target = `(npw*28, nph*28)`.
3. **Stretch-resize** (no padding, no crop) to the target with **Pillow Lanczos** (support 3, `sinc(x)*sinc(x/3)`, two separable passes, 22-bit fixed weights, a pass is skipped when that
   dimension is unchanged; equal size = copy). 8-bit in, 8-bit out.
4. Normalise in float: `v = u8 / 255f; v = (v - 0.5f) / 0.5f`, interleaved RGB (HWC).

## Tower (`mtmd_graph_muse_glimmer::build`, `build_vit`)

1. **Patch embedding**: `conv2d(w0, img) + conv2d(w1, img)` (14x14 stride 14, no bias): the temporal Conv3d (pt = 2) of a still image sees the same frame twice, so the two taps are
   applied to the same pixels and summed. A video feeds frame 0 / frame 1 (not part of this issue).
2. **Position embedding**: the 32x32 table is bilinearly resampled to `(npw, nph)` (ggml `GGML_SCALE_MODE_BILINEAR`, half-pixel centres, edge clamp, no antialias) and added. For the
   `muse-glimmer` (1.0) projector the width/height are swapped (`swap_pos_wh`); **not** for `muse-glimmer-1.5`. (HF uses `F.grid_sample(align_corners=False, padding_mode="zeros")`;
   the edge behaviour of "zeros" differs from clamp. llama.cpp is the reference here and the non-square oracle case decides; HF could not be executed.)
3. **Window permutation** `sp_perm`: patches are grouped into 32x32-patch windows (448 px), windows row-major, patches raster order inside a window, **partial edge windows kept short**.
   llama.cpp: `x = get_rows(x + pos_embd, sp_perm)`, then `build_vit` runs `pre_ln` (HF permutes after `ln_pre`; token-wise, so the two commute). RoPE positions are the *original* positions of each
   permuted token, **1-indexed**: `pos_w = x + 1`, `pos_h = y + 1`.
4. `pre_ln` (LayerNorm eps 1e-5, weight+bias), then **50 blocks** `x += attn(LN1(x))`, `x += ffn(LN2(x))`:
   - q/k/v with biases (head dim 96, 16 heads), **2D RoPE** theta 1e4: the first 48 dims rotate with the width position, the last 48 with the height position, adjacent pairs (ggml
     `rope_ext` mode 0, `n_dims = 48` each, `interleave_freq = false`: frequency `i` of a half is `theta^(-2i/48)`, `i = 0..23`), scale `1/sqrt(96)`.
   - Layers `il` with `(il+1) % 4 == 0` and the last layer (3, 7, ..., 47 and 49) are **global** (all tokens); all others attend **only inside their window** (block-diagonal mask in
     permuted order).
   - FFN: `down(gelu_erf(up(x)))` with biases.
5. `x = get_rows(x, inv_perm)` (back to raster), then **`post_ln`** (LayerNorm).
6. **Pixel shuffle** (merge 2): for each merged cell `(oy, ox)` gather the 4 patches `(2oy+ry, 2ox+rx)`, `ry` slowest, `rx` fastest; the output row is **channel-outer**:
   `out[c*4 + s] = x[patch_s][c]` (HF: `.view(-1, 4, dim).permute(0, 2, 1).reshape(-1, 4*dim)`). 6144 values per merged token.
7. **Projector**: `mm.0` (6144 -> 4096) -> erf GELU -> `mm.1` (4096 -> 4096) -> erf GELU -> `mm.2` (4096 -> 6656). No biases. Result = llama.cpp `projected`.
8. Tokens = `(npw/2) * (nph/2)`, raster order of the merged grid (x fastest).

## Into the text model

- Prompt layout (HF `replace_image_token`, llama.cpp `img_beg/img_end`): `<|image_start|>` + N x `<|patch|>` + `<|image_end|>`. The GGUF chat template renders **one `<|patch|>`**
  (token 200092) per image part; the engine widens it to N and wraps it in `<|image_start|>` / `<|image_end|>`. llama.cpp tokenises `<__media__>` to the same ids.
- **The image rows are RMS-normalised exactly like token embeddings.** llama.cpp applies the weight-less RMS norm (`embd_norm`) to `inpL` after `build_inp_embd`, whichever way
  `inpL` was produced; HF applies `perception_emb_norm` (weight-less RMSNorm, eps = text rms eps) to the projected features before scattering them into `inputs_embeds`
  (whose token rows are themselves normed). This is the opposite of Inkling 2 (rows bypass `token_embd_norm`). The encoder therefore returns the **pre-norm** projector output
  (comparable to llama.cpp `projected`), and `TransformerModel.ForwardWithImages` injects the rows *before* the embedding norm. The Gemma-style embedding scale does not exist for
  this model; embedding LoRA must not touch image rows.
- Positions: plain 1-D sequential positions, `n_pos == n_tokens` (`MTMD_POS_TYPE_NORMAL`); image rows are **causal** (`mtmd_decode_use_non_causal` is false for this projector).
- **SWA-2048 ring**: image rows are ordinary rows of a causal sequence. A local (SWA) layer sees the previous 2048 positions (`LLAMA_SWA_TYPE_STANDARD`), so in a 4096-token image the
  first rows have left the window of the local layers by its end; the 13 global NoPE layers still see all of them. The default 1024-token cap keeps one image inside one window.
  No special handling beyond the existing ring; a test pushes an image prompt past 2048 positions.
- Speculation on an image request, as for the other vision models: prompt lookup, suffix and forced drafting run. They draft from token text and the target verifies; an image placeholder matches
  nothing and is never drafted, so a verify forward holds no image row (#2447). MTP / DFlash-2 do not run, because the image prefill carries no draft state. A draft model does not run either: it would
  see placeholder tokens instead of the image (#2455). The prefix cache is bypassed.
- **Vulkan text host (#2447)**: `VulkanTransformerModel.Vision.cs`. The chunk's F16 rows go to a host-visible staging buffer (13.3 KB per image row of the chunk, never widened on the host) and
  `embed_inject_f16_f32.comp` writes them over the token rows after the gather and the `embed_tokens` LoRA delta, before the embedding RMS norm. The class hosts every dense architecture, so
  `EnsureImagesSupported` refuses all but Muse Glimmer by name.
- **Vulkan vision encoder (#2447)**: `VulkanMuseGlimmerVisionEncoder.cs` + `gvit_*` shaders. The Vulkan host provides it (`IImageEncoderProvider`), so `--image` / `image_url` on `--device vulkan`
  encode on the GPU; a device without 16-bit storage or subgroup arithmetic (plain and clustered) falls back to the CPU encoder with a logged line, and `DOTLLM_VISION_DEVICE=cpu` forces the
  CPU one. Same graph as the CPU encoder; fusions: patch GEMM + position resampling + window permutation in one kernel, bias / erf GELU / 2D RoPE / residual add in the GEMM epilogues,
  post-LN + un-permutation + pixel shuffle in one store; attention runs per window segment (flash-style, no score or mask matrix). Cooperative-matrix GEMM (128 x 128 tile) on 64-lane devices,
  a scalar 64 x 64 tile elsewhere and in the BF16 arm. Vision LoRA applies at every site (patch, q/k/v/o, fc1/fc2, the three projector matrices) through the shared `VulkanVisionLora`.
  Attention: one workgroup = 64 queries of one head, four lanes per query (24 dims each, joined by a clustered subgroup add), K/V tiles of 64 keys kept 16-bit in shared memory.
- **Vulkan validation (Strix Halo, gfx1151)**: every kernel against a double reference (`MuseGlimmerVulkanVitKernelTests`; the erf GELU by mean signed error, since erf and tanh differ by less
  than one F16 step). Per block on llama.cpp's recorded input, against the CPU encoder with exact GEMM inputs (`ExactActivations`): 2e-4..6.6e-4 for patch, pre_ln and all 50 blocks (gate
  1e-3), 8.5e-4..1.7e-3 at encoder_out / projected (gate 2e-3; the likely cause, not measured: the post-LN mean carries the F16 rounding of the 2e5 channel). The exact arm is the reference because llama.cpp and the
  shipping CPU encoder quantise GEMM inputs to 8 bits: they agree to 2.2e-4 per block, the exact arm and the Vulkan tower sit 5.5e-3..6.7e-3 from llama.cpp. Text side (Vulkan host, llama.cpp
  oracle): KL 1.1e-7 / 8.4e-7 / 6.4e-6 with 0 / 0 / 2 of 40 greedy mismatches (shapes, text, bands); bands is past 5e-6 for the exact-arithmetic CPU arm too (7.6e-6), so beyond 5e-6 the gate
  is 1.5x that arm. Encode time (two interleaved pairs, same session): 187-228 / 402-434 / 466-512 / 684-740 ms (gradient, bands, shapes, text) against llama.cpp Vulkan 178-196 /
  383-420 / 473-513 / 702-774 ms and the CPU encoder 2.0-2.4 / 5.3-6.0 / 6.3-7.6 / 10.5-12.6 s. Device memory: 1,576.8 MiB weights (1,569.9 MiB read in place, nothing staged) + 90 MiB scratch; llama.cpp 1,587 MiB +
  a 262 MiB compute buffer. Bias / norm storage (`VectorStorage_MatchesTheF32Arm`): the BF16 default is bit-identical to the F32 arm at every checkpoint of the four images;
  the F16 arm differs by at most 2.2e-5 per block (0.022 of the gate), which also proves the arm switch reaches the kernels.

## Memory and precision (CLAUDE.md rules)

- Q4_1 / Q8_0 / BF16 matrices are read in place from the mmap'd mmproj (packed Q4_1 and Q8_0 GEMMs, BF16 GEMM); nothing is expanded. Biases, norms, `patch_embd`, `position_embd` stay F32 in
  the file (read in place; 2 x 4.1 MB patch kernels and a 6.3 MB position table, the same arm as Inkling 2's `DOTLLM_VISION_EMBD_PRECISION` is offered).
- Activations are per-call F32 transients in the encoder's native arena (not stored tensors, released after the call down to a cap, like the other towers).
- **Vulkan encoder storage**: every activation is F16 (F32 only in registers and shared memory). Scratch per patch token: x, xn, q, k, v and the attention output at 3 KB each, the FFN
  hidden state 17.5 KB, RoPE table 192 B: about 36.5 KB, so 84 MB for a 576-token image (2304 patches) and about 150 MB at the 1024-token cap; kept up to 128 MB between calls. The
  patch and position tables become F16 (4.95 MB from 9.9 MB of F32); biases and norm gains (504 vectors, 1.15 M values) are stored BF16 (2.29 MB, saving 2.29 MB against F32). Every F32
  tensor in this mmproj is already a BF16 value (a BF16 checkpoint), so BF16 is lossless here; a file where it is not gets F16 (BF16 if a value is past the F16 range). The tables are
  narrowed on the device from the file's own bytes (CLAUDE.md rule 3, no host bounce): DirectStorage reads them into a transient heap (waited, then released) or, without
  DirectStorage, the mmap'd pages are imported zero-copy on UMA; the `gvit_table` kernel writes the F16 copy (224 ms at load, 4,952,064 B converted). Only when both are declined
  (a discrete GPU without DirectStorage) does the conversion run on the host through a transient 4.95 MB buffer and the staging upload. **The residual stream is stored scaled by 2^-4**: from block ~31 one
  channel reaches 1.96e5..2.0e5 on every real image (q, k, v, attention output and FFN hidden stay below 7,600), past the F16 maximum of 65,504. A power-of-two scale is exact; the
  residual-add epilogue multiplies by it, the LayerNorms that read the stream use eps x 2^-8, and the residual-site LoRA deltas carry it. Without it every encode overflowed and was
  recomputed in BF16. A non-finite F16 result still falls back to BF16 (`Bf16Fallbacks`), so a future image with a larger peak is slower, not wrong.
- The stored result is `ImageEmbeddings` F16, `tokens x 6656 x 2` bytes (13.3 KB per token; 13.6 MB for a 1024-token image). The source is the F32 projector output; this is a
  **narrowing** of the transient, not a widening of stored data. The pre-norm values are range-checked against the F16 ceiling in the validation (see the PR).

## Validation (CPU, Strix Halo; oracle = llama.cpp 79513e8 CPU, same GGUF + mmproj)

Oracle tool: `tools/glimmer-vision-oracle` (C against mtmd; images from `gen_images.py` are synthetic: text sign 896x504, shapes 640x480, gradient 336x336, bands 350x700).

- **Headline (per-block attribution)**: each of the 50 blocks run on llama.cpp's own input adds only 1.5e-5..2.4e-4 relative L2 (window and global blocks alike, four images); the larger late-layer and projected gaps below are rounding amplified by the tower, not a defect (details in the follow-up section).
- **Preprocessing**: normalised pixels are bit-identical to llama.cpp's `inp_raw` (max |diff| 0) on all four images, including the resized 640x480 -> 644x476 and 350x700 -> 364x700 (Lanczos).
- **Tower, relative L2 vs llama.cpp per checkpoint** (window-permuted order): patch_embd..pre_ln 6e-8..1.4e-7; block 0 1.7e-4; block 24 2.3e-3..2.6e-3; blocks 31+ grow to 3e-2..6e-2 at block 33,
  encoder_out 5e-2 / 1.3e-1 / 1.97e-1 / 2.4e-1 and projected 3.9e-2 (gradient336), 1.05e-1 (text896x504), 1.9e-1 (bands350x700), 2.9e-1 (shapes640x480).
  **This is the noise floor, not a defect**: changing ONE source byte by 1 LSB moves our own projected output by 4.2e-2 (gradient336) / 1.7e-1 (shapes640x480) and block 33 by 3e-2..8e-2 (`Report_OneLsbSensitivity`),
  the same size as the gap to llama.cpp. The tower amplifies perturbations from block ~31 (massive activations); the two engines quantise activations to Q8_1 with different reduction orders.
  The F16 rounding of the patch-GEMM input (llama.cpp's im2col is F16) is on by default: block-0 error 1.7e-4 vs 8.5e-4 without. max|projected| 162 / 210 / 345 / 796 (F16 ceiling 65504).
- **End to end (CPU text host, Q4_K)**: first-position KL 3.0e-7 / 1.7e-7 / 8.1e-7; greedy text teacher-forced over 40 tokens: 0 / 1 / 2 mismatches with our encoder (near-tie flips from the noise above),
  **0 / 0 with llama.cpp's own embeddings** (text896x504, shapes640x480; KL 1.1e-7 / 6.2e-8). The model reads the sign ("OPEN 24/7 Coffee and tea Room 4217, Level 3") in both engines.
- **Mutants** (gates fail on every wrong implementation, first tripped checkpoint in brackets): NoWindows [block 0], GlobalPatternOffByOne [block 3], RopeAxesSwapped [block 0], RopeNeox [block 0],
  PosembTransposed [after_posemb], PatchW0Only [after_posemb], MissingSecondGelu [projected], ShuffleConcat [encoder_out], NoPostLn (refused by the encoder's F16-range guard, max 1.2e6), bicubic resize [after_posemb];
  image rows bypassing the embedding norm: KL 1.1e-7 -> 2.2e-5, 3/40 greedy mismatches; no image start/end tokens: KL 3.5e-6, 2/40 mismatches. **GeluTanh survives the end-to-end gate** (below the noise) and is
  killed at op level by `MuseGlimmerGeluTests`.

## Follow-up measurements (review round)

- **Per-block attribution** (`PerBlock_ErrorOnOracleInput_IsFlat`): each block N run on llama.cpp's own input adds 1.5e-5..2.4e-4 (window and global alike; worst window 2.2e-4, worst global 2.4e-4, all four images,
  blocks 24-49 included, peaking at blocks 30-32 and 48). No block or block type stands out, so the late-layer gap is amplified rounding, not a bug.
- **Noise floor, llama.cpp's own** (one source byte +1, encode-only oracle): projected relL2 3.0e-2 (gradient), 1.95e-1 (shapes), 1.09e-1 (text), 2.96e-1 (bands); ours under the same change: 4.2e-2 / 1.7e-1 / 7.0e-2 / 2.0e-1.
  Our gap to llama.cpp (3.9e-2 / 2.9e-1 / 1.05e-1 / 1.9e-1) is within about 1.5x of llama.cpp's own floor on every image (shapes: 2.9e-1 against 1.95e-1, about 1.5x, i.e. above it). The per-block run above is the evidence that carries the conclusion: no block adds more than rounding noise.
- **Position-table borders**: HF resamples the 32x32 table with `grid_sample(align_corners=False, padding_mode="zeros")`, llama.cpp clamps. Reproduced in numpy from transformers' `vision_utils`
  (`tools/glimmer-vision-oracle/hf_posemb.py`; our code matches it to 1e-6). They differ only on border patches when the grid is larger than 32 on an axis (edge taps get weight 0.75 vs 1.0, corners 0.56):
  position-embedding relL2 3.3e-2..4.7e-2 overall, up to 29% on a border patch; projected output 2.7e-1..4.8e-1 between the two; text: first-position KL vs llama.cpp 1.7e-7/1.1e-7 (shapes), 3.0e-7/4.9e-7 (text),
  8.1e-7/6.6e-7 (bands), greedy mismatches 1/0, 0/1, 2/1 (clamp/HF): **not measurable at the text level on these images**. The tower defaults to the HF convention (training); `DOTLLM_GLIMMER_POSEMB=clamp` reproduces llama.cpp for parity.
  The oracle comparisons in the tests run in clamp mode.
- **Vision LoRA** (`MuseGlimmerVisionLoraTests`): PEFT names of `modeling_muse_glimmer.py` map to sites (`vision_tower.patch_embedder.patch_embedding` -> patch_embd with the two temporal halves of lora_A folded,
  `layers.N.attn.q_proj|k_proj|v_proj|proj`, `mlp.fc1|fc2`, `vision_adapter.fc1|fc2` -> mm.0 / mm.1, `vision_projection` -> mm.2). Every site tested at blocks 0/3/17/49 equals the dense merged delta at the site checkpoint
  (1e-10..1e-5); unmapped vision tensors, DoRA magnitude vectors, a block index past 49 and a wrong input width are refused naming the tensor / site.
