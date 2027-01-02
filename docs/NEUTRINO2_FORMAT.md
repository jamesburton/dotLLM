# Neutrino-2 `.weights` format

Neutrino-2 (`FermionResearch/Neutrino-2`) is Fermion Research's 4.80 GB re-encoding of Inkling-2-Mini (`inkling2_loop`, epic
#2025). This page records what dotLLM knows about its two weight containers and their codecs (epic #2494, phase 1 #2498),
and how each fact was established.

Code: `src/DotLLM.Models/Neutrino2/Neutrino2Weights.cs` (container reader) and `Neutrino2Codecs.cs` (scalar reference
decoders). Tests: `tests/DotLLM.Tests.Unit/Models/Neutrino2/`.

## Provenance and licensing

- The weights are under the Fermion Community License 1.1. It forbids using the model's outputs or activations to train
  any model. Nothing here trains anything.
- The `fermion-research` wheel's NOTICE says the CLI and "the Neutrino runtime" are Apache-2.0. Its pure-Python
  `fermion/_neutrino2/*.py` files contain no codec code: they only drive compiled modules (`_codec`, `_unpack`,
  `neutrino2_gpu.dll`, `libfermion_n2.dylib`, the `.metallib` files). **None of those binaries was decompiled,
  disassembled or string-searched.**
- **Is `fermion/_neutrino2/` the Apache-2.0 "Neutrino runtime"?** It was assessed (2026-12-25, per James's ruling) from the
  wheel metadata, the NOTICE, the bundled licence files and the package layout only. The answer is **ambiguous**, so
  its compiled code is treated as proprietary and only black-box methods are used (the fit, then the data-only runtime probes below). The reasons:
  - The wheel's `License-Expression` is `Apache-2.0 AND LicenseRef-Fermion-Community-1.1`, so the package is not
    Apache-2.0 throughout.
  - The NOTICE lists the native binaries Apache-2.0 covers (`fermion/bin`, the Phonon speech engines). It does **not**
    list `fermion/_neutrino2/native` or `_neutrino2/_gpu`.
  - `LICENSE-NEUTRINO-2.md` (FCL 1.1) ships inside the wheel. Its "Materials" include "compiled software published by
    Fermion … together with this file", and it excludes "the Fermion SDKs, the Fermion NVIDIA serving runtime or any
    other software … under a separate agreement or licence key".
  - `WEIGHTS_MANIFEST` names the server weights' platform "NVIDIA serving runtime", and `_neutrino2/_gpu` (with
    `neutrino2_gpu.dll`) is exactly that runtime. The README says Fermion-KV "ships as a compiled binary today".
  - So the compiled `_neutrino2` modules fall under either the FCL or the exclusion; neither is clearly Apache-2.0.
    Nothing in them was inspected. The weights page does not change this: the binaries' status is set by the wheel's
    own files.
  - The pure-Python `_neutrino2/*.py` files have no per-file headers and contain no codec logic. Reading them for
    structure (which modules exist) told nothing about the codecs.
- **Refitting against the runtime is allowed (James's ruling, 2026-12-25).** The fermion runtime may be used as a
  black-box oracle to refine this decoder's fitted parts (the trellis table, `alpha`, codec constants) against its logits
  or activations. The reasoning:
  - Such a refit only makes dotLLM reproduce Fermion's own model from Fermion's own weights.
  - The result is a Derivative of the Materials under the FCL, not a different model trained on its outputs, so it
    falls outside the no-training clause.
  - **Limit:** runtime outputs and activations are used only to refine the Neutrino-2 decoder. They must never be used
    to train, tune or distil any other model, and must not be published as datasets.
- **Crafted-payload probes are allowed (James's ruling, 2026-12-26).** Data-only edits to local copies of the server weights
  may be run through the runtime as a black box. The rules:
  - Copies stay under the git-ignored `.docs/n2oracle/` on the test box, are never published or committed, and are deleted
    after use.
  - No binary may ever be touched.
  - Outputs are used only for this model.
- **`src/DotLLM.Models/Neutrino2/Data/neutrino2-trellis-code.bin` is a measured Derivative of the Materials** under the
  ruling of 2026-12-25 (refit) and the ruling of 2026-12-26 (probes):
  - It was recovered from the runtime's logits on data-edited copies of Fermion's own weights.
  - **Nothing in it came from Fermion's proprietary binaries**: none was decompiled, disassembled, string-searched or patched.
  - The probes used **data edits only**: expert alphas, attention `o`/`v` scales and EoRA zeroed, crafted embed tail rows,
    and SHA-256s recomputed. Details are under "The trellis hash: measured from the runtime".
  - The table it replaces, `neutrino2-trellis-hash.bin`, was a black-box fit against the public Inkling-2-Mini reference
    weights (ruling 1). It is no longer in the tree.
- Every codec below was identified from three sources:
  1. the container metadata (names, shapes, byte counts);
  2. exact cross-checks between the two containers, which store the same weights in different layouts;
  3. statistical agreement with the pre-QAD Inkling-2-Mini weights. The oracle is
     `ggml-org/Inkling-2-Mini-GGUF` NVFP4: attention is Q8_0 and experts are NVFP4. It is rotated into Neutrino's basis
     before comparing.
- **Third-party decoders: disclosure.** Two third-party decoders were briefly seen while looking for open-source code:
  - one has no licence;
  - the other states that its constants come from Fermion's compiled shaders.
  About 60 lines were viewed once, before their provenance was clear. Both are quarantined and must not be opened again,
  and nothing from them is used:
  - The nf levels here are the Lloyd-Max values, fitted from the reference or computed numerically.
  - The compressed KV (phase 4) will be dotLLM's own design.
  - The private record of what was seen is kept outside the repository.

## Containers

| | Mac (`neutrino-2-mac.weights`) | Server (`neutrino-2-server.weights`) |
|---|---|---|
| Magic | `FV51MAC1` | `FERMV510` |
| Header | u64 LE length at 8, plain JSON at 16 | u32 LE length at 8, SHA-256 of the compressed header at 12, zlib JSON at 44, zero pad to `header_bytes` |
| `format` | `fermion_v51_mac_v1` (`source_fv51: v51_qad_r2.fv51`) | `fermion_v51_wire_v1` (`mg_mode`/`rt_mode`: `q8_g64`) |
| Entries | 1,149 × `{name, offset, nbytes, dtype, shape}` | 2,203 × `[[group, name, kind, dtype, value-or-shape], nbytes, sha256]`, laid out back-to-back from `header_bytes` |
| Rotations | explicit `*.sg.*` and `*.Q.*` | **absent**: generated by code from an unknown seed |
| Other header | HF `config`, `attn_bits`, `embed_meta`, `head_meta` | `total_bytes` (checked against the file length) |

- Server entry kinds:
  - `array`: a tensor.
  - `const`: zero bytes; the value is inline.
  - `vocab`: one blob per vocabulary table, with a descriptor object.
  - `side_v51`: a small tensor, either `native` (bf16/f32) or `q8_g64`.
- **The Mac file is the self-contained source**, because only it carries the r51 rotations. The server file's per-entry
  SHA-256 is still useful for checking bytes.

## r51 rotation (all quantised linears)

- Each quantised input space has two stored tensors:
  - `sg` (±1, length n);
  - `Q` (k×k orthogonal, f32). k is 9 for 2304 and 1152, and 3 for 3072.
- With `H_m` the Sylvester Hadamard of size m = n/k:

  `T = (Q ⊗ H_m/√m) · diag(sg)`, stored weight `W' = W · Tᵀ`, so `W x = W' (T x)`.

- dotLLM applies `T` to the **activation** once per input space (`ApplyR51`), so the weights stay untouched.
- The spaces are:
  - `attn_in`: q, k, v, og and rel;
  - `o_in`: o;
  - `gu`: expert gate/up;
  - `dn`: expert down;
  - `embed` and `head`.
- How it was identified: the Kronecker order, the side the signs sit on, and Q against Qᵀ were all chosen by maximum
  cosine against the rotated reference. Cosine is 0.988–0.993 for the right choice and below 0.21 for every alternative.

## nf: attention projections (`v51_nf`, `quant_kind: nf`)

- **Value:** `w = sc[group] · levels[code]`, where the levels are the Lloyd-Max (minimum-MSE) quantizer for a unit Gaussian:
  - 4-bit: the 16 levels, ±0.1284 … ±2.7326;
  - 5-bit: the 32 levels, computed numerically. Unlike nf4, they were **not** centroid-fitted; they are pinned only by the
    exact layout oracle and the reference gate's magnitude bound.
  - The per-code centroids of the reference fall within 0.5% of these values. The least-squares scale against the
    reference is 0.993, so there is no hidden global factor.
  - The reference is pre-QAD, so it cannot pin the constants beyond about 1e-3. The KL gate decides.
- **Bits:** 4 for q/k/v/o/og/rel everywhere, except k/v in layers 6–17, which are 5-bit (Mac `attn_bits`).
- **Group size:** 128 at 4-bit and 64 at 5-bit. It also falls out as `N·K / count(sc)`. Scales are f16.
- **Server layout:** row-major `[N, K]`.
  - 4-bit: the even column goes in the low nibble.
  - 5-bit: an LSB-first little-endian bitstream.
  - Scales: `[N][K/G]`.
- **Mac layout:**
  - 4-bit: 32×32 tiles in row-major tile order, each tile 512 bytes of row-major nibbles.
  - 5-bit: 32×64 tile pairs of 1,280 bytes, laid out as:
    - left-half nibbles (512 bytes);
    - right-half nibbles (512 bytes);
    - a 256-byte plane of bit 4, one 64-bit LSB-first row per tile row.
  - Scales: `[N/32][K/G][32]`.
  - Both layouts are proven **exactly**: Mac decode equals server decode on real tensors.
- **EoRA** (q and o, layers 6+): `eora_A [N, 32]` and `eora_B [32, K]`, both f16.
  - The output is `y = W'(T x) + A (B x)`. `B` acts on the **unrotated** input.
  - Evidence: adding it raises the cosine against the reference slightly in the unrotated domain only (0.99386 → 0.99405).
    The effect is small because QAD moved the weights.
  - **Provisional:** a +2e-4 cosine change is not an identification. The KL gate against the runtime decides.

## q8_g64: server side tensors

- A `side_v51` entry with `mode: q8_g64` holds:
  - `q_len` uint8 codes;
  - then one f16 scale per 64 codes.
- **Value:** `w = (q − 128) · sc`.
- Checked against the Mac file's native f16 copy: relative RMS 0.02. A signed reading scores a cosine of −0.55.
- Only the router (`mlp.gate`, 24) and the loop message gates (`down`/`message_gate`/`forget`, 144) are q8_g64
  (`rt_mode`/`mg_mode`). The other 307 server side tensors are native bf16/f32 and **bit-identical** to the Mac copies.
- `Neutrino2Q8Linear` runs them in place, the way the runtime does, and is the default. `DOTLLM_N2_SIDE_SRC=mac` selects the
  unquantised Mac originals as a diagnostic arm. Its only scratch is one decoded F32 row per worker thread (at most 18 KB).

## hyb_l16_tb: experts (and the vocabulary tail)

- Per layer, gate/up and down each have:
  - `alpha` `[128, 2304]` f16;
  - `rates` `[128]` (bits per 4-weight step, 4–8, per expert);
  - payloads grouped by rate (`p_r4` … `p_r8`, one row of `144·rate/8` bytes per block).
- The Mac file has the same data as `moe.{gu,dn}_pay`, `moe.{gu,dn}_al` and `moe.meta` `[128, 4]`. The meta columns are
  (gu rate, dn rate, gu byte offset, dn byte offset).
- **Block:** 576 weights (144 steps × 4 weights), forming one tail-biting trellis.
  - Blocks are row-major: block `b` covers row `b / (K/576)`, columns `(b % (K/576))·576 …`. That is 4 blocks per gu row
    and 2 per dn row.
  - Server rows of `p_rN` are blocks in expert order.
  - The Mac payload holds the same 32-bit words byte-swapped and interleaved across 32 rows: 32 SIMD lanes, 2 words per
    lane, observed at rate 4.
- **State:** the block is an MSB-first bitstream of `144·rate` bits. Step `t` uses the cyclic 16-bit window that **ends**
  at bit `(t+1)·rate`; the first bit is the most significant.
  - How it was identified: group the reference's 4-vectors by candidate state. The right reading makes vectors that share
    a state agree: within-state variance is 0.37 of total, against 0.81–0.95 for every other bit order, window offset or
    layout.
- **Codebook:** the server ships `lut/exp_lut_i8` (and `vocab_lut_i8`), 1024×4 int8. The Mac file ships the expansion
  `*_cb128k`, 16384×4 f16. Entry `t·1024 + j` is built from `lut[j]` as follows:
  - rotate left by `t >> 2` elements;
  - negate element 0 if `t & 1`;
  - negate element 1 if `t & 2`;
  - divide by 32.
  - Verified exactly (`ExpandTrellisCodebook`).
- **The trellis hash: measured from the runtime (supersedes the fit below).** With James's ruling of 2026-12-26 allowing
  crafted-payload probes, `h` was read directly from Fermion's runtime as a black box. No binary was touched.
  - **What the codeword really is:** `cw = signs ⊙ rotl(lut[j], r) / 32`, with **four independent sign bits** and a
    rotate-left by `r ∈ 0..3`: 1024 × 4 × 16 = 65,536 codewords. The 16 variants of the Mac `cb128k` (signs on elements 0
    and 1 only) are a subset, so the old 14-bit fit could not express most states. `h` maps every 16-bit state to a 16-bit
    code `r<<14 | signs<<10 | j` and is a **bijection**. Sign bit `3 − e` negates element `e` (`Neutrino2Codecs.TrellisCodeword`).
    It has no linear bit correlation with the state and is not `s²`, `s(s+1)` or a multiplicative hash, so it is shipped as data:
    `src/DotLLM.Models/Neutrino2/Data/neutrino2-trellis-code.bin` (65,536 × u16 LE, SHA-256 `ccd348ae…48e2ab`).
  - **Probe** (`scripts/neutrino2/n2_ablate.py probev=`, `n2_probe.py`; `n2_trellis_table.py` turns a probe run into the table and checks its SHA-256 against the committed one). This was a local copy of the server file under the
    git-ignored `.docs/n2oracle/` on framework, deleted after each run. Edits were data only, with per-entry and header SHA-256s
    recomputed:
    - every expert `gu::alpha` / `dn::alpha` → 0;
    - every attention `o_proj` and `v_proj` `sc` and `eora_A` → 0;
    - 4,608 embed **tail** rows (rate 7, 4 blocks × 144 states each) → random payload bytes, with their `tail_al` set to 1.
  - **Readout:** with nothing added to the residual, the final hidden state is the token's own embedding up to scale. The
    runtime's raw logits on the 32,768 nf4 head rows give that state by least squares: the fit residual is 0.16%. Undoing the
    two norm gammas (`embed_norm` ⊙ `norm`) and the embed r51 rotation gives the rotated row, i.e. 576 codewords per token.
    - One run of 4,864 positions took 87–296 s on the RTX 3060 and observed every state 15–83 times (median 40).
    - Controls: 128 nf4-tier embed tokens come back at cosine 0.9994 (median), and no previous-token term is present.
  - **Zeroing `o_proj` alone was not enough.** The first probe zeroed only `o_proj` `sc` / `eora_A`, and its logits differ
    from the v-zeroed probe by 31%. The runtime's attention output therefore does not depend on `o_proj.sc` the way our
    decoder assumes. That is a lead for the remaining non-expert gap (KL 0.017, see "After the second opinion").
  - **Verification.**
    - The 16-bit state alone explains the readout: within-state variance is 0.08% of the signal. Widening the window to 17–20
      bits or adding step or block terms changes nothing, while shifting the window by one bit gives 50%.
    - 100% of states match a `vocab_lut_i8` row under some rotation and sign pattern (median distance 0.29 int8 units).
    - The 62,718 unambiguous states use distinct codes, and the 2,818 unused codes equal the 2,818 ambiguous states, so `h`
      is a bijection. Those ambiguous states are rows whose vocab-LUT values are symmetric; they were resolved by bijection,
      then by the per-state mean of the rotated expert reference under `exp_lut_i8`.
    - Held-out states: tables built from two disjoint halves of the crafted rows agree on 100% of the 62,465 states that
      are unambiguous in both.
    - The vocabulary and the experts share `h`: against the per-state mean of the rotated expert reference, the measured
      table leaves 0.26% residual variance, against 1.48% for the fit.
    - Held-out expert cosine (`MeasuredHash_TracksRotatedReference_OnHeldOutLayers`) rises from 0.75 / 0.77 / 0.89 to
      0.777 / 0.798 / 0.921 (L05 gu, L05 dn, L11 gu).
  - Runtime outputs were used only to recover this table for this model.
- **Superseded: the trellis hash as a fitted table.** Kept for the record:
  - The codeword for a state is `cb128k[h(state)]`, where `h` is a 16-bit → 14-bit map that Fermion does not publish.
    Closed-form searches all failed: it is not GF(2)-linear, not `s(s+1)` or `s²` at any shift, not QTIP's 1MAD, 2MAD
    or 3INST, and not any of those with the state bits reversed.
  - Per James's ruling, all 65,536 states were pinned by a **black-box fit** against the rotated reference, and the map
    was committed as data (now replaced): `neutrino2-trellis-hash.bin` (65,536 × u16 LE, SHA-256
    `d309e082…748de7`, embedded and exposed as `Neutrino2TrellisHash.Map`).
  - Fit:
    - Training set: 520 experts, every 10th expert (0, 10, …, 120), gate/up and down, on the 20 layers other than
      5, 11, 17 and 23. All five rates occur.
    - Per state and per rate, the sum and count of the rotated, row-RMS-normalised reference 4-vectors are accumulated.
      Every state is seen at least 2,248 times (median 7,779).
    - Assignment: a cosine argmax over the 16,384 codewords to start, then 4 rounds of per-rate least squares (a global
      shrink factor per rate, followed by a squared-error argmax per state). The committed table is round 4.
    - Least squares is needed because the reference shrinks large codewords: `E[w | codeword element c]` is about
      `0.55·c` at |c| = 3 and about `1.0·c` at |c| ≤ 0.25. Cosine alone favours small-norm codewords.
    - The rounds have not fully converged: 14–16% of states still move per round, while held-out cosine changes only in
      the fourth decimal. Those states are the ones the reference cannot tell apart; expect them to be wrong.
  - Held-out quality (aggregate cosine of decoded vs rotated reference weights, by rate):

    | held-out set | r4 | r5 | r6 | r7 | r8 |
    |---|---|---|---|---|---|
    | A: unseen experts (5, 45, 95) on training layers 0, 3, 8, 14, 20 | 0.780 | 0.844 | 0.877 | 0.916 | 0.883 |
    | B: unseen layers 5, 11, 17, 23 (experts 0, 7, 64, 127) | 0.781 | 0.842 | 0.878 | 0.909 | 0.920 |
    | ceiling: per-state mean of the training data (not a codebook) | 0.786–0.787 | 0.848–0.850 | 0.883–0.884 | 0.915–0.923 | 0.890–0.927 |
    | first pass, cosine-only assignment | 0.721 | 0.778 | 0.807–0.812 | 0.841–0.844 | 0.820–0.853 |

  - The fitted table sits within 0.006 of the ceiling. The remaining gap to 1.0 is **consistent with** Neutrino's own
    error at 1–2 bits per weight, but it does not prove it. A per-state mean also absorbs any missing term that is not a
    function of the state, such as a per-column or per-expert factor. Against the same reference, the attention nf4
    reaches 0.993.
  - Every server tensor is accounted for. The only expert-side entries are `p_rN`, `rates`, `alpha` and constants
    (`kind`, `cb_kind`, `rot_mode`, `shape`), and the Mac adds only `meta`. `bias/e_score_correction_bias` is the
    router's. So the container holds no unused per-column or per-expert factor. The 0.78 at rate 4 is either Neutrino's
    real quality or an error in the decode that the KL gate must find.
  - The cosine against the reference **cannot show that a table entry is right**: an entry that is wrong but nearby
    costs little cosine. Only the fermion-runtime KL gate can confirm the table.
  - Conditioning the per-state mean on rate, layer or step parity adds at most 0.007 explained variance, so `h` is one
    global function, as it should be.
- `alpha` `[128, rows]` is the **per-output-row scale** (provisional). The per-row least-squares scale of the decoded row
  against the raw reference (NVFP4 × per-expert `.scale`) correlates with `alpha` at 0.87, 0.89 and 0.97 (L05 gu, L05 dn,
  L11 gu). The ratio is 0.64–0.70, which matches the shrinkage above. So the decode is `w = alpha[row] · codeword`.
  Whether a global constant is missing can only be settled by the KL gate. (The quarantined scale comment was not
  consulted; see Provenance.)
- **The codebook is unit-RMS (settled by the runtime KL gate).** The decode is
  `w = alpha[row] · cb[h(state)] · 32 / rms(lut)` (`Neutrino2Codecs.TrellisCodebookNorm`). Over the whole int8 LUT, `rms/32` is
  1.1564 for `exp_lut_i8` and 1.1290 for `vocab_lut_i8`, so the factors are 0.8648 and 0.8857.
  - Evidence: a global expert-scale sweep against the runtime (n = 64) gives KL 0.435 / 0.233 / 0.116 / 0.061 / 0.086 at
    × 1.0 / 0.95 / 0.90 / 0.85 / 0.80. The minimum, about 0.84, lies between the LUT-RMS factor (0.865) and the RMS of the
    codewords the (superseded) fitted table selected (0.82).
  - The same factor applied to the vocabulary tail (`tail_al`, `t3_al`) helps too: 0.061 → 0.053 at experts × 0.85.
  - Splits at × 0.85 (n = 64): gu only 0.105, dn only 0.267, rate 4 only 0.327, rates 5–8 only 0.120. So the factor is
    not tied to one kind or one rate.
  - The principled constant is within noise of the empirical optimum: 0.060 against 0.052 at experts × 0.84. dotLLM uses the
    principled constant, not a fitted one.
- Decoders: `TrellisCodeword` derives a codeword from `lut_i8` and the 16-bit code in registers (`TrellisCodebookEntry` is
  the Mac `cb128k` expansion, kept for the Mac codebook check); `DotTrellisBlock` reads a block in place;
  `DecodeTrellisBlock` is the reference decoder.

## Vocabulary (embed / head): decoded

- **Embedding** (Mac container): `tier_of_tok`/`row_of_tok` route each token.
  - Tier 0: `q4_q`/`q4_sc`, nf4 g128, **row-major** (even column in the low nibble). Cosine 0.9955.
  - Tier 1: `q3_q`/`q3_sc`, nf3 g128, row-major LSB-first 3-bit stream. Cosine 0.983–0.984.
  - Tier 2: trellis tail `tail_p` `[rows][4][126]`, rate 7, `vocab_lut_i8`, per-row `tail_al`, decoded with the **same fitted
    hash** as the experts. Cosine 0.940–0.942.
  - Tier 3: `t0_w`, 58 f32 rows (tokens 200,000+), **unrotated**. Cosine 1.0.
  - Tiers 0–2 are stored rotated as rows, `e' = T·e`, so they are read through the inverse transform (`ApplyR51Inverse`,
    `e = Tᵀe'`). The `Tᵀ` arm agrees at 0.995; the forward and plain arms are at about 0.
- **LM head**: sorted position `p = inv_perm[token]`.
  - t1 is positions 0..32,767 (nf4 g128), t2 is 32,768..98,303 (nf3 g128), and t3 is 98,304..199,999 (trellis rate 8,
    `t3_al`). All three are read row-major from the server `head/vocab_v51` blob.
  - The 58 f16 `head.t0_w` rows (positions 200,000+) are unrotated and are dotted with the unrotated hidden state.
  - Per-row cosine: t1 0.994, t2 0.98, t3 0.91–0.92. The aggregate logit cosine of t3 is 0.879.
  - The server blob layout is: 2-bit tier codes for 200,000 tokens (50,000 B), then t1 q, t1 sc, t2 q, t2 sc, t3, `t3_al`,
    and finally the t0 rows as f16. The sum matches the blob size exactly for both embed and head.
  - The Mac t3 payload is interleaved (as is the Mac MoE payload) and is not used.

## CPU forward on the Inkling 2 host, and the runtime gate

- `Inkling2TransformerModel.ApplyNeutrino2(mac, srv, groups)` re-points weight groups of the loaded Inkling-2-Mini NVFP4
  GGUF model at the containers, read in place:
  - `Experts`: trellis, server container, with `alpha` and the measured state-to-code table.
  - `Attention`: nf with r51 on the activation, plus EoRA.
  - `Side`: Mac f32/f16 views, except the router and loop message gates, which come from the server q8_g64 blobs in place
    (see above). A tensor map was validated against the GGUF: 474 tensors, all at cosine ≥ 0.999 except as
    noted. The global layers' `sconv.static_weight` is **time-reversed and transposed** relative to the GGUF's `k_conv`/
    `v_conv`; `relative_position_bias.proj` is transposed.
  - `Vocab`: the tiers above.
- **Oracle**: the fermion runtime (`fermion-research` 0.3.30, `GpuNativeEngine`) on the RTX 3060, used as a black box through
  its Python API (`scripts/neutrino2/n2_kld.py`). `scripts/neutrino2/kld_cmp.py a.kld b.kld` compares two llama.cpp-format `.kld` files offline (mean KL, top-1), e.g. two oracle runs.
  - Settings: `kv_mode="fp16"` (it reports "BF16 (GPU)"), no block-skip, no speculative draft, one token per `step_token`
    call.
  - Logits are deterministic (two runs are bit-identical), all 200,058 are finite, and the argmax equals the engine's token.
  - It writes llama.cpp `--kl-divergence-base` files over the token ids of the existing Inkling 2 oracles:
    `fermion-passage-c256.kld` (2 × 256) and `fermion-wikitext-c1280.kld`. `n2_greedy.py` writes `fermion-greedy.json`.
    The files live in `~/.dotllm/test-cache/token-oracles/neutrino2/` and are never committed.
- **Baseline: the two published models differ.** KL(fermion ‖ llama.cpp Inkling-2-Mini NVFP4) is 0.213 on the passage
  (top-1 86.6%) and 0.102 on wikitext c1280 (top-1 92.8%). Neutrino-2 is a QAD re-train, not a lossless re-encoding.
- **Arms** (`Neutrino2Inkling2KlTests`, passage, 254 scored positions, mean KL; lower is better). Leave-one-out from All is the
  primary diagnostic, because Neutrino's groups were co-trained (QAD). **These were measured with Mac-sourced side
  tensors.** With the server q8 default (the current code), All is **0.371** (max 2.12, top-1 78.7%) vs fermion and 0.525 vs NVFP4:

  | arm | vs fermion runtime | vs NVFP4 llama.cpp |
  |---|---|---|
  | (a) None: the NVFP4 GGUF on the host | **0.203** (top-1 86.6%) | 0.004 |
  | All (full Neutrino-2) | 0.361 (max 2.20, top-1 76.8%) | 0.513 |
  | All − Attention | 0.263 | 0.399 |
  | All − Experts | 0.337 | 0.124 |
  | All − Side | 0.327 | 0.478 |
  | Vocab only | 0.221 | 0.034 |
  | Vocab + Side | 0.226 | 0.042 |
  | Vocab + Attention | 0.327 | 0.108 |

  - At n = 32 (noisy, single positions dominate): Vocab + Experts gave 0.208 against Vocab's 0.295, and `alpha` × 0.8 and
    × 1.25 gave 0.243 and 1.557. So × 1 is near the optimum for a global expert scale.
  - EoRA modes at n = 32 (off / rotated / unrotated): 0.384 / 0.376 / 0.380. EoRA is not the cause.
  - Per attention site, chunk 0 (n = 127, Vocab baseline 0.256): q/k/v 0.273, og 0.268, rel 0.252, o 0.295.
  - **Reading:**
    - The NVFP4 GGUF alone (0.203) is closer to the runtime than any arm with our decoded groups. Each decoded group moves
      the model away in leave-one-out: attention by about 0.10, side and experts by about 0.03.
    - Against NVFP4 the full decode is at 0.51. An exact Neutrino-2 would be near the 0.20 baseline. So the decode adds
      error beyond Neutrino's own re-training; it is not just a different model.
    - Side being harmful is suspicious, because those tensors are copied exactly from the Mac file. The runtime runs the
      **server** file, whose side tensors are q8_g64 (`rt_mode`/`mg_mode`). A different router quantisation can flip
      near-tied experts. Sourcing Side from the server is the next check.
    - The config matches the GGUF metadata field by field (log-scale floor 8192 / alpha 0.1, clips, softcaps, SITU betas,
      loop 6–18 × 3, eps), so the config is ruled out.
  - **Gate (before the codebook fix): FAIL.** 0.371 (server q8 side; 0.361 with Mac side) against 0.0389. After the fix:
    0.0486, see below.
  - Next steps: server-sourced side tensors, per-layer attention swaps and nf constant refits (allowed against the runtime;
    nf4 and nf5 separately), then per-state hash refinement.
- **Bisection (coordinator steps 1 and 2).** Short probes: chunk 0, scored positions 128–191 (**n = 64**). This window is
  harder than the full run: None scores **0.402** against fermion here (0.203 at n = 254), so compare n = 64 figures only with
  each other, never with the gate. The noise floor is about ±0.02: switching side tensors between Mac f16 and server q8, a
  2.5% weight change, already moves the result by 0.018.
  - **Server side tensors (step 1):** All with server q8 side 0.435, All with Mac side 0.418. No improvement. Server stays the
    default because that is what the runtime runs.
  - **Attention groups** (attention swapped on the NVFP4 base; vs fermion / vs NVFP4):

    | layers | vs fermion | vs NVFP4 |
    |---|---|---|
    | none | 0.402 | 0.003 |
    | all | 0.497 | 0.049 |
    | global (5, 11, 17, 23) | 0.403 | 0.008 |
    | local (the other 20) | 0.496 | 0.041 |
    | depth-matched locals (4, 10, 16, 22) | 0.424 | 0.008 |
    | nf5 k/v layers (6–17) | 0.441 | 0.023 |
    | nf4-only layers (0–5, 18–23) | 0.429 | 0.017 |

  - **Single layer on the NVFP4 base / all-Neutrino-attention minus that layer** (vs fermion; the joint figure is 0.497):

    | L | one | all − one | L | one | all − one | L | one | all − one |
    |---|---|---|---|---|---|---|---|---|
    | 0 | 0.414 | 0.506 | 8 | 0.402 | 0.496 | 16 | 0.410 | 0.482 |
    | 1 | 0.385 | 0.516 | 9 | 0.396 | 0.495 | 17 | 0.397 | 0.489 |
    | 2 | 0.386 | 0.502 | 10 | 0.397 | 0.490 | 18 | 0.409 | 0.496 |
    | 3 | 0.402 | 0.501 | 11 | 0.385 | 0.503 | 19 | 0.413 | 0.489 |
    | 4 | 0.385 | 0.494 | 12 | 0.381 | 0.484 | 20 | 0.409 | 0.487 |
    | 5 | 0.396 | 0.512 | 13 | 0.400 | 0.489 | 21 | 0.409 | 0.488 |
    | 6 | 0.387 | 0.502 | 14 | 0.386 | 0.484 | 22 | 0.412 | 0.483 |
    | 7 | 0.396 | 0.488 | 15 | 0.393 | 0.491 | 23 | 0.406 | 0.493 |

    Against NVFP4 every single layer is 0.003–0.010.
  - **Per site, all layers** (vs fermion / vs NVFP4): q 0.392 / 0.004, k 0.380 / 0.005, v 0.414 / 0.011, og 0.406 / 0.011,
    rel 0.405 / 0.006, **o 0.446 / 0.026**. o alone on the globals 0.383 / 0.004, and on the depth-matched locals 0.405 / 0.005.
    EoRA off / rotated with all attention: 0.493 / 0.496.
  - **Reading:**
    - There is no single-layer culprit. Every single-layer and leave-one-out delta is within the noise floor.
    - The structural signal is **additivity**. Against NVFP4, the per-layer deltas add up to about the joint +0.046. Against
      fermion, the single-layer deltas sum to about −0.07, yet the joint effect is **+0.095**. Swapping in our decoded attention
      does not move the model toward the runtime. It acts like an independent (slightly anti-correlated) perturbation of
      about twice its own size against NVFP4. An exact decode of the runtime's weights should do the opposite.
    - o is the most sensitive site, at about half of the joint effect against NVFP4. Local versus global is weak: depth-matched
      locals give +0.022 against fermion at the same +0.008 against NVFP4 as the globals (+0.001). That is near the noise
      floor, so it is a lead, not a finding.
  - **Conventions ruled out** (the ones only Neutrino could change):
    - **Rotation side (q/k/v/og/rel on `attn_in`, o on `o_in`):** cosine 0.988–0.993 for the chosen form and below 0.21 for
      every alternative. The decoded-vs-reference cosine is flat across all 24 layers × 6 sites (0.987–0.990).
    - **Rotation before the norms:** T is applied to the projection input after the RMSNorm, so q/k/v leave in the original
      head basis before `ClipL2`/`RmsNorm`. That holds because T is orthogonal: ‖TᵀT − I‖max ≤ 6.5e-8 for `attn_in` and
      `o_in` (layers 0, 6, 11, 17, 23).
    - **Norm gamma folded into the weights** (as QuaRot-style rotation pipelines do): no. The per-input-column scale against
      the reference is flat (sd 0.004). Folding γ would drop the cosine to 0.92–0.96.
    - **No hidden output-row rotation or per-row scale:** the per-row scale sd is 0.011.
    - **nf levels:** the per-code reference centroids sit within 0.2–0.4% of Lloyd-Max for nf4 (L0 k) and nf5 (L6 k,
      L12 v, L17 k; cosine 0.998). The outermost nf5 levels are 0.7% inside.
    - **Looped core:** neither header has per-pass or out-of-range layer entries. The three passes over layers 6–17 reuse one
      weight set, as the host does.
  - **Status:** still above 0.1 after steps 1 and 2, with no clear culprit. Per the coordinator, the nf/hash refits (step 3)
      wait for an expert second opinion.
- **After the second opinion (unit-RMS codebook).**
  - **PPL** (oracle-free, passage, n = 254): NVFP4 GGUF 4.48, runtime 5.12, our full decode **6.35 before** the fix. That
    was well above the runtime, which pointed to a systematic decode error, not independent noise.
  - Free offline check: the attention per-128-column-block cosine against the rotated reference is tight and unimodal
    (0.983–0.993 over L0 q, L8 q/o, L20 o, L5 v). There is no second cluster, so no near-miss in the signs or in Q.
  - **Hash tables** at the old scale (n = 64): committed 0.435, v1 0.512, v2 0.387. At experts × 0.85 the difference largely
    disappears: committed 0.061, v2 0.066. The table choice mostly acted through its codeword RMS.
  - **Fix: the codebook is unit-RMS** (see the trellis section). The full decode at n = 254 now scores
    **KL 0.0486** against the runtime (max 0.63, top-1 92.5%), with **PPL 5.32** (runtime 5.12). Against NVFP4 it scores
    0.214, the same distance as the runtime itself (0.213). The gate is 0.0389.
  - **Greedy** (`Greedy_ReportsAgreement_AgainstFermion`, teacher-forced over the runtime's 8 × 48 tokens): top-1
    **370/384 (96.4%)**, and **293/293 (100%)** where the runtime's own top-1/top-2 margin is ≥ 1. Identical greedy prefixes:
    capital 30, code 48, numbers 44, history 13, science 48, list 3, math 31, cjk 0 (of 48). The NVFP4 GGUF scores 355/384
    (92.4%) and 288/293. cjk diverges at token 0 for both, so a prompt-side difference there is likely.
  - **Host-knob sweep** (NVFP4 GGUF on the host, n = 254; None = 0.203): 2 loop passes 0.613, top-k 6 0.266, **top-k 10
    0.189**, no routing normalisation 1.005, no softcaps 3.467. Only top-k 10 dips below 0.20, by 0.014; more experts also
    lowers our own PPL (4.32), so it is not evidence that the runtime routes differently.
  - **Residual expert scale** on top of the unit-RMS codebook (n = 254): × 1.00 0.0486, × 0.97 **0.0411**, × 0.94 0.0464. So
    a further 3% shrink is the optimum, consistent with Wiener-style shrinkage for the remaining hash noise, but it still misses
    the gate. It is not adopted, because it was fitted on the passage being gated. With the alternative hash v2 the result is
    0.0485, no change.
  - **Not run** (superseded or out of time): the per-site attention scale, nf5-stretch and EoRA × 2 / × −1 sweeps on the new
    base. At n = 64 the noise floor (±0.02) is larger than the remaining gap (0.010), so those sweeps need n = 254 (11 min each).
  - **Status: gate not passed. 0.0486 against 0.0389 (0.041 at best with a refit shrink).** The remaining lever is the hash
    table: 22% of states differ between successive black-box fits. A runtime-judged per-state refit is allowed (it only
    reproduces Neutrino-2), but logits alone make it expensive.
- **Held-out gate (fit/gate split).** All further knobs were selected on a held-out set only: `fermion-heldout-wiki-c256.kld`,
  generated by the runtime on framework from 2 × 256 tokens of the wikitext token file that no fit had used
  (`scripts/neutrino2/heldout-wiki-c256-tokens.json`; sha256 `bab41f26…`), n = 254. It is harder text: runtime PPL 9.83.

  | arm (n = 254) | held-out | passage |
  |---|---|---|
  | NVFP4 GGUF on the host | 0.402 | 0.203 |
  | **full decode (current default)** | **0.0858** | 0.0486 |
  | experts × 0.97 | 0.0681 | 0.0411 |
  | experts × 0.94 | **0.0662** | 0.0464 |
  | o × 0.97 / × 1.03 | 0.0916 / 0.0801 | – |
  | experts × 0.97 + o × 1.03 | **0.0646** | – |
  | nf5 stretch −0.02 / +0.02 | 0.0867 / 0.0864 | – |
  | EoRA × 2 / × −1 | 0.0879 / 0.0839 | – |
  | q × 0.97 / × 1.03 | 0.0841 / 0.0840 | – |

  - k and v were not swept: v is RMS-normalised without gamma (scale-invariant by construction) and k is L2-clipped.
  - The expert shrink is the only knob that is robust across both sets (held-out optimum ≈ 0.94–0.97). It behaves like
    Wiener shrinkage of a noisy decode, not a missing constant: the payload-weighted codeword RMS under the (superseded) fitted table is
    1.137 (factor 0.879), which does not account for it. It is **not adopted** as a default; o × 1.03 is within noise of flat.
  - **Matched ablation** (allowed by James, 2026-12-26): a local, never-published copy of the server weights with **every
    expert `gu::alpha` / `dn::alpha` (48 f16 tensors) set to 0**, per-entry SHA-256s and the compressed-header SHA-256
    recomputed (`scripts/neutrino2/n2_ablate.py`, data-only, no binary touched; the copy lived under the git-ignored
    `.docs/n2oracle/` on framework and was deleted after the run). The runtime accepted it. Our decode under the identical edit
    (`DOTLLM_N2_EXPERT_SCALE=0`) scores **KL 0.0171, top-1 100%** against it on the held-out tokens (the ablated runtime
    differs from the normal one by KL 3.79). So with the experts removed, attention + side + vocabulary + numerics agree to
    0.017; the bulk of the remaining 0.086 lives in the **experts**, i.e. in the trellis hash.
  - Status at that point: held-out 0.0858, or 0.0646 with the held-out-selected shrink and o scale, so not passed. The
    remaining lever was the hash.
- **Gate PASSED with the measured trellis table** (crafted-payload probes, see "The trellis hash: measured from the
  runtime"). n = 254 for both sets, full decode, no knobs:

  | | held-out | passage |
  |---|---|---|
  | **KL vs fermion** | **0.0109** (max 0.27) | **0.0131** (max 0.09) |
  | top-1 | 94.5% | 92.9% |
  | PPL ours / runtime | 9.806 / 9.834 | 5.230 / 5.118 |
  | before (fitted table) | 0.0858 | 0.0486 |
  | NVFP4 GGUF on the host | 0.402 | 0.181 |

  - Greedy (8 prompts × 48, teacher-forced): top-1 372/384 (96.9%), and 293/293 where the runtime's margin is ≥ 1. Two
    prompts are identical for all 48 tokens. The cjk identical prefix went from 0 to 7.
  - **The expert shrink is gone.** Experts × 0.97 now gives held-out KL 0.0304, worse than 0.0109. The earlier optimum near
    0.94–0.97 was compensating for wrong codewords.
  - What is left (about 0.011–0.013) is close to the non-expert remainder the matched ablation measured (0.017 with the
    experts off). The `o_proj` observation in the probe section is the first lead.
- An `AccessViolationException` on the plain GGUF head during this work was **this branch's own regression**, now fixed:
  the external-linear refactor passed the padded GGUF `Out` (201,024) as the head's row count.
  `Inkling2RealModelTests.Nvfp4_MatchesLlamaCppCpu_KlAndGreedy` passes again (KL 0.0041, top-1 97.6%).

## CPU kernels (#2508)

The phase-1 CPU path decoded every weight with scalar code, one row per `Parallel.For` body, into freshly allocated arrays. The
shipped path keeps the same structure (decode one weight row, dot it with every input row) but:

- **Row decoders are vectorised and bit-identical** to the scalar reference (`Neutrino2Kernels`, AVX2 with an AVX-512 `vpermi2ps`
  lookup for the nf Mac layouts, and a portable scalar tier): `DecodeNf4RowMac`, `DecodeNf5RowMac`, `DecodeNf4RowServer`,
  `DecodeNf3RowServer`, `DecodeQ8Row`, `DecodeTrellisBlock`, `ApplyR51`. The trellis kernel stages the block behind its last two
  bytes on the stack (tail-biting), then per 8 steps: one 16-byte load, a byte shuffle and a variable shift give the eight 16-bit
  states; one gather reads the state-to-code table, a second the LUT rows; rotation is a variable 32-bit rotate, the four sign bits a
  `psignb`. Only the sign of a zero weight can differ from the reference (int8 negation has no −0), which no sum can observe. A LUT
  that contains −128 (none of the released ones does) takes the scalar tier.
- **Weights are read in place**: the only F32 copy is one row (at most 3072 + 32 floats, 12.4 KB) per worker thread, in a block the
  model owns (`Neutrino2Cpu.RentTiles`, native memory). No managed allocation per call.
- **The host thread pool runs them** (`ComputeThreadPool.Dispatch`, rows claimed in chunks from a shared cursor), not `Parallel.For`.
- **Experts take one dispatch per bank per layer visit** (`GateUpBatch` / `DownBatch`): the gate/up input is rotated once per token
  instead of once per routed expert, and all routed experts' rows go through one work list (16 dispatches a visit became 2).
- **EoRA** `B·x` keeps the reference's column-order sum, so it is parallel over the 32 rank rows rather than vectorised along K.
  A first version used a vector dot there: its 1e-7 differences reached 0.17 on one logit through the discrete expert routing (greedy
  still identical), which is why the order is kept.
- The weight pages a run needs are touched once at load (`Neutrino2Cpu.Populate`, about 1-2 s; `DOTLLM_N2_POPULATE=0` skips it).
- The state-to-code table is pinned and padded by two entries (the gather reads 4 bytes per 2-byte entry); `Neutrino2TrellisHash.Map`
  is unchanged for the Vulkan and CUDA uploads.

`DOTLLM_N2_CPU_REFERENCE=1` routes every GEMM through the phase-1 scalar path, which stays as the oracle. Not vectorised: the
single-row embedding lookup (`Row`, one row per token) and non-x86 targets, which run the portable scalar tier. Numbers are in
[COMPARISONS.md](COMPARISONS.md) section 4.6.

## CLI and server load path (#2511)

`Neutrino2Resolver.TryResolve` (`Neutrino2Distribution.cs`) turns a directory, a container file or `FermionResearch/Neutrino-2` into a `Neutrino2Distribution`;
`Neutrino2ConfigExtractor` builds the Inkling 2 `ModelConfig` from the Mac header's `config.text_config` (checked field by field against the Inkling-2-Mini GGUF
metadata in `RealWeights_ConfigAndTokenizerMatchTheGgufSkeleton_WithoutOpeningIt`; only `max_position_embeddings` differs: 131072 declared by Neutrino-2, 1048576 in the GGUF).
`Inkling2TransformerModel.LoadNeutrino2` and `VulkanInkling2TransformerModel.BuildNeutrino2FromContainers` build the hosts without a GGUF (shape-only placeholders,
then `Neutrino2Groups.All`); the model owns the containers. `DeviceModelLoader.LoadNeutrino2` is the single device dispatch behind `run`, `chat` and `serve`.
The tokenizer is the release's `tokenizer.json` (ids equal the GGUF tokenizer's on digit runs, CJK, emoji and whitespace); BOS is none (the loader passes `HfBpeTokenizerFactory.NoBos`: the release lists `<|endoftext|>` (199999) and `<|begin_of_text|>` (200028) as added tokens, so plain auto-detect would have picked 199999), EOS `eos_token_id` 200006 and `<|end_message|>` (200010) as an extra stop.
The chat template is Fermion's own (9,552 B, not the GGUF's 6,868 B).

## Vulkan decoders (#2509)

`VulkanInkling2TransformerModel.BuildNeutrino2(device, gguf, config, spvDir, options, mac, srv, groups)` runs the full model (`Neutrino2Groups.All`) on Vulkan; the
GGUF is only the skeleton (config, tokenizer): none of its expert banks, projections, embedding or head are uploaded for a swapped group. Every kernel reads the
container bytes in place and decodes in registers or shared memory.

| Group | Kernels (`native/vulkan/shaders`) | Source |
|---|---|---|
| Attention | `n2_r51` (rotate the activation) + `n2_nf_gemv` (nf4 / nf5, EoRA epilogue) + `olala_gemv_f16` (the EoRA `B x` on the **unrotated** input) | server `L{il}.self_attn.*.linear/{q,sc,eora_A,eora_B}` (row-major) |
| Experts | `n2_moe_gate_up` / `n2_moe_down` (trellis, state->code table in a 128 KB buffer, LUT, per-row alpha x 32/rms(lut)); `_lora` variants take the LoRA delta | server `L{NN}/{gu,dn}::alpha, p_r4..p_r8` as ONE range per bank, per-expert (offset, rate) table |
| Side | `olala_gemv_q8g64` (loop gates), `RT_Q8G64` in `olala_moe_route` (router, plain and LoRA), `olala_gemv_bf16` (sink, dynamic conv projections) | server `side/*` (q8_g64 / bf16 natives); small f32 vectors and r51 spaces from the Mac container |
| Vocab | `n2_embed` (+`_lora`): tier decode, inverse r51, RMS norm; `n2_head`: nf4 / nf3 / trellis tiers on the rotated hidden state, plain rows on the unrotated one | embed: Mac `embed.*` (one range); head: server `head/vocab_v51` blob + Mac `head.inv_perm`, `head.sg/Q` |

Findings made on the way:

- **The trailing 58 plain rows of the server head blob are not the Mac `head.t0_w`** (different values; `t3_al` is identical). The CPU path reads Mac `t0_w`, so the Vulkan head
  does too (a third buffer binding). Pinned by `HeadBlobLayout_TrellisAlphaMatchesMacCopy_T0Differs`.
- Attention nf is read from the **server** (row-major) layout, not the Mac tile layout the CPU path uses; both decode to the same weights (KL vs CPU 9e-7 in the F32-activation arm).
- Direct load (rule 3): `Neutrino2Weights` registers its mapping with `GgufFile.RegisterExternalMapping`, so `DirectWeightStore` can resolve container pointers to
  (file, offset) like a GGUF shard: 4,791.5 MB through DirectStorage, 5.9 MB staged (the sub-64 KiB vectors, the 128 KB hash table, LUTs and per-expert tables), 0 imported.
- LoRA works on every site (attention, router, trellis experts via the delta input, embedding, head), each site kind matching the CPU reference (cosine >= 0.9999). Expert gate/up LoRA combined with another perturbation (attention, router, embedding) diverged from the CPU by 0.3-0.9 max-abs; **root cause: router top-8 flips** at near-tie score gaps (first flip at a gap of 6e-5 to 1e-2, 2-32 flipped token visits per run). With the CPU routing pinned into the Vulkan run (`VulkanInkling2TransformerModel.ForcedRoute`) the error falls to the base noise floor (0.002-0.003) on every combination, so it is not a kernel bug. The GGUF-expert Vulkan path shares the same effect at large amplitude.
- Model-site **DoRA** on the tiered vocabulary works on CPU and Vulkan: g = m / ||W0 + s B A|| is built by streaming `Neutrino2Vocab.EmbedRow` / `HeadRow` (no dense table). The CPU Inkling2 host refused model-site DoRA for every model before this; it now supports it for GGUF and Neutrino-2. Layer-site DoRA is still refused.
- **DSpark** on a Neutrino-2 target runs on CPU and Vulkan (the drafter embeds and scores through the tiered vocabulary); `SetDraftLogitsF16(true)` is refused for it.

Results (Strix 8060S): KL vs the Fermion runtime 0.01284 (passage) and 0.01078 (held-out), CPU 0.0131 / 0.0109; teacher-forced greedy 372/384, 293/293 where the margin is >= 1.
Vulkan vs CPU reference (32 tokens): KL 8.8e-7 (F32 activations), 1.2e-4 (F16 activations, the default). Speed, same session ABBA, NVFP4 GGUF reference first:
pp512 41.9-42.9 tok/s and tg128 21.8-22.1 against 98.5-103.4 and 30.1-31.0. The N2 kernels are correctness-first (one workgroup per output row, no coopmat, no grouped
expert prefill); tuning is a follow-up.

## CUDA decoders (#2510)

`CudaInkling2TransformerModel.LoadNeutrino2(mac, srv, config, deviceId)` builds the CUDA Inkling 2 host from the two containers alone (no GGUF), and
`DeviceModelLoader.LoadExactNeutrino2` routes `--device cuda` / `gpu:N` to it. The decoders are `native/kernels/neutrino2.cu` (`neutrino2.ptx`); the attention,
convolution, depth-mix and loop-controller kernels are the host's existing ones. Every kernel reads the container bytes as stored and decodes in registers; activations
are F16 with F32 accumulation; the logits are F32.

| Group | Kernels | Source |
|---|---|---|
| Attention | `n2_r51` (rotate the activation; row in F32 shared memory) + `n2_nf_gemm_b{4,5}_n{1,8}` (EoRA epilogue) + `n2_gemm_f16` (the EoRA `B x` on the unrotated input) | server `L{il}.self_attn.*.linear/{q,sc,eora_A,eora_B}` |
| Experts | `n2_moe_gate_up` / `n2_moe_down`: one warp per output row; each lane walks a contiguous run of trellis steps with a 64-bit shift register (18 steps per lane for gate/up, 9 for down), so a step costs the state->code gather, the LUT gather and four multiply-adds; LoRA delta and DoRA g inputs as on the GGUF kernels | server `L{NN}/{gu,dn}::alpha, p_r4..p_r8` as one range per bank + a per-expert (offset, rate) table |
| Side | `n2_gemm_q8g64` (loop gates), `n2_route_q8g64` (router + top-k), the host's BF16 GEMM (sink, dynamic conv projections) | server `side/*`; f32 vectors and r51 spaces from the Mac container |
| Vocab | `n2_embed` (tier decode, inverse r51, RMS norm; raw rows for the embedding-LoRA path) and `n2_head_n{1,4}` (nf4 / nf3 / trellis on the rotated hidden state, plain f16 rows on the unrotated one) | Mac `embed.*`; server `head/vocab_v51` + Mac `head.inv_perm`, `head.t3_al`, `head.t0_w`, `head.sg/Q` |

Memory on an RTX 3060 (12,288 MiB): the load plan is 4,784 MiB at a 32-token chunk and 4,821 MiB at the default 128 (expert banks 3,928.4, attention 332.2, vocabulary 271.9,
side 44.8, tables 0.2, local KV rings 165-182, global KV 32 at 1,024 positions, scratch 7-30); 6,182-6,210 MiB are free after the load. The 8 global K/V slots grow by
doubling at 32 MiB per 1,024 positions (F16), so a 32 K context adds 1,024 MiB (computed from the plan, not run): weights plus 32 K of context are about 5.8 GiB of the 12.
Admission is one check on the whole plan before the first upload, and every later growth is admitted against free VRAM: a contended card
refuses by name (seen during the bench when another process held 10 GB) and never spills.

Load route: mmap -> `cuMemcpyHtoD` per entry (the existing CUDA loader route, a driver-staged host bounce of the stored bytes; there is no DirectStorage-to-CUDA path in this tree, rule 3
gap unchanged by this issue). 33.6 s cold, 6.3 s with the containers in the page cache.

Results (RTX 3060, 2026-12-31 / 2027-01-01):

- vs the CPU reference on 32 oracle tokens: mean KL 1.24e-4, max 8.8e-4, top-1 32/32 (the Vulkan F16 arm: 1.2e-4). One 32-token chunk against 20 + 5 + 7 x 1 tokens: bit-identical logits.
- vs Fermion's runtime: KL 0.01305 (passage) and 0.01066 (held-out) against the 0.0389 gate; teacher-forced greedy 374/384, 293/293 where the runtime's margin is >= 1.
- Mutants (the kernels' own `mut` switches, run on the real model against the CPU reference; mean KL): trellis rotation+1 3.8, sign bit dropped 0.87, window one bit early 8.3, alpha of the next row
  0.088, nf levels swapped 0.083, r51 signs dropped 18.8, Q transposed 21.8, q8_g64 scale index 0.027, head permutation dropped 19.6. **EoRA dropped scores 3.4e-4: it survives the Vulkan 8e-3
  bound**, so the CUDA parity test also holds the real model to 2e-4 (measured 1.24e-4, bit-reproducible), which EoRA-dropped fails. All of them also die in the synthetic kernel tests.
- `dotllm serve --device cuda`: the chat template and the thinking split work (`reasoning_content` 98 tokens, then `content` "17 x 23 = ... = **391**", finish `stop`).
- Speed: about 43 tok/s prefill (pp512) and 33.6 tok/s decode (the single-row step is one CUDA graph, COMPARISONS.md 2.16.2, and its trellis expert kernels are persistent single-row kernels with the state table in shared memory, 2.16.3; it was 15.5 as first measured), against 21-27 / 13.8-15.0 for Vulkan on the same card; see [COMPARISONS.md section 2.16](COMPARISONS.md). `DOTLLM_N2_CUDA_GRAPH=0`, `DOTLLM_N2_CUDA_FUSE=0` and `DOTLLM_N2_CUDA_TRELLIS_R1=0` turn the decode graph, the batched loop-controller launches and the single-row trellis kernels off (both bit-identical to the plain launches; the gate tests do NOT skip when a `DOTLLM_N2_CUDA_*` switch is set, they set `UseDecodeGraph` / `FuseDecode` on the loaded model themselves and restore what the loader chose; only `LoadedModel_HasDecodeGraphAndFusionOnByDefault` skips, because it observes the loader's default, and `DecodeSwitches_AreOnByDefault_AndEachTurnsOffWithZero` pins the env parsing without a GPU).

Not done on CUDA: model-site DoRA on the tiered vocabulary (refused by name; CPU and Vulkan have it), image input and the DSpark drafter (refused as for the GGUF model), and any
LoRA / DoRA measurement on the real Neutrino-2 model (the paths are wired through the host's existing LoRA kernels but were not run). `DOTLLM_N2_SIDE_SRC`, `DOTLLM_N2_HASH_BIN`,
`DOTLLM_N2_ATTN_*` and `DOTLLM_N2_EORA` are CPU diagnostics and are not read by the CUDA host; `DOTLLM_N2_EXPERT_SCALE` is. `DOTLLM_N2_CUDA_COMPOSITE=1` selects an opt-in one-gather trellis
codeword table (256 KB); its clean A/B on an exclusive card (COMPARISONS 2.16.1) is slower on both phases (pp512 34.6 against 42.5, decode 17.2 against 19.3 tok/s), so it is off; both codeword paths are covered by the kernel tests. `DOTLLM_N2_CUDA_PROFILE=1` prints a stage-synchronised profile (ms, launches, us per launch per stage) in the bench; `=split` times the host enqueue against the final wait instead. The nf and head level tables are read from shared memory, not `__constant__` (a data-dependent constant index serialises across a warp: decode 15.4 to 19.3 tok/s, #2542).

## Open lead: the runtime's attention output path

Not chased in phase 1. In the first hash probe, zeroing every attention `o_proj` `sc` and `eora_A` did **not** silence
attention in Fermion's runtime: its logits differed by 31% from a second probe that also zeroed `v_proj`. With `v` zeroed,
the pass-through was clean (embed controls at cosine 0.9994). So the runtime's attention output does not depend on
`o_proj.sc` the way dotLLM's decoder assumes.

That fits two other results:
- `o` was the most sensitive site in the attention bisection.
- With the experts off, the non-expert remainder is KL 0.017; the full gate leaves about 0.011–0.013.

Next probe: a data-only edit of `o_proj` alone (for example its `q` codes, or `gate_proj`), compared with our decode under
the identical edit.

## Diagnostic environment switches

These are default-off and read once at load. The sweep-only knobs of the gate work (per-site attention scales, nf5 stretch,
EoRA scale, per-rate / per-kind expert scales, vocab trellis scale, host top-k / route-norm / softcap overrides) were
removed once the gate passed; the numbers quoted above for them come from those removed knobs.

| variable | effect |
|---|---|
| `DOTLLM_N2_EXPERT_SCALE` | global multiplier on decoded expert weights; `0` is the matched "experts off" arm |
| `DOTLLM_N2_HASH_BIN` | path of an alternative 65,536 × u16 trellis state→code table |
| `DOTLLM_N2_SIDE_SRC=mac` | router and loop gates from the Mac container instead of the server q8 |
| `DOTLLM_N2_ATTN_SITES` / `DOTLLM_N2_ATTN_LAYERS` | limit the attention swap (bisection arms) |
| `DOTLLM_N2_EORA` | `unrotated` (default), `rotated` or `off` |
| `DOTLLM_N2_CPU_REFERENCE=1` | every Neutrino-2 CPU GEMM through the phase-1 scalar reference path (#2508) |
| `DOTLLM_N2_TRELLIS_TABLE=0` | turns off the default of decoding trellis blocks through a 256 KiB-per-LUT table derived at load from the container LUT and the state map; bit-identical, about +19 % CPU decode, on by default since 2027-01-01, `=0` restores the table-free path (#2508, COMPARISONS 4.6.1) |
| `DOTLLM_N2_POPULATE=0` | skip the load-time page touch of the containers (#2508) |
| `DOTLLM_N2_ORACLE_DIR` | where the gate tests look for the fermion oracle files |
| `DOTLLM_N2_GROUPS`, `DOTLLM_N2_FERMION_KLD`, `DOTLLM_N2_GREEDY_JSON`, `DOTLLM_N2_CHUNKS`, `DOTLLM_N2_SCORED`, `DOTLLM_N2_NO_NVFP4`, `DOTLLM_N2_MUTANT` | diagnostic test arms (`Neutrino2Inkling2KlTests`) |

## Tests and oracles

| Test | Oracle |
|---|---|
| `Neutrino2WeightsTests` | synthetic Mac and server containers (offsets, kinds, SHA-256, header hash, `total_bytes`) |
| `Neutrino2CodecTests` | dense Kronecker matrix for r51; independent tile packers for the nf layouts; a shift register for trellis states; hand values for q8_g64 and the codebook expansion |
| `Neutrino2KernelTests` | every vectorised row decoder against the scalar reference, bit for bit, per tier (scalar / AVX2 / the `Avx512` tier, which differs from AVX2 only for nf5 Mac): nf4 and nf5 Mac tiles, nf4 and nf3 server rows, q8 with group tails 7 and 20, trellis rates 4-8 (zero-sign-free on the vector tier), full state-table coverage, a −128 LUT, r51 at k 9/3/5/2, and the nf GEMM with EoRA on a synthetic container with 1 and 6 threads (#2508) |
| `Neutrino2CpuSimdRealFileTests` | local only: each decoder's GEMM on the real containers against the reference GEMM (bit-identical: experts, nf with EoRA and 5-bit, q8, all head tiers), the batched expert path against per-expert calls, and the whole-model gate (`DOTLLM_N2_SIMD_GATE=1`: greedy identical and logits identical to the reference path on the fermion greedy prompts); report-only bench behind `DOTLLM_N2_CPU_BENCH=1` (#2508) |
| `Neutrino2RealFileTests` | real files: r51+nf against the pre-QAD reference (cosine ≥ 0.98 and LS scale 0.97–1.02 on L00 q and o, with a Qᵀ substitution arm that must fall below 0.5); server SHA-256; Mac tiled nf equals server row-major nf (4- and 5-bit); expanded LUT equals `cb128k`; q8_g64 against Mac f16; `Neutrino2Q8Linear` in-place GEMM vs a scalar decode-then-matmul (router, message-gate down and forget). Resolved via `TestFixtureResolver` (`DOTLLM_NEUTRINO2_MAC` / `DOTLLM_NEUTRINO2_SERVER`); skipped when absent |
| `Neutrino2TrellisDecodeTests` | Mac `cb128k` entry vs the expanded codebook (all 16,384); the 16-bit code decoder (row, rotation, four sign bits) against hand values; `DotTrellisBlock` vs decode; measured-table SHA-256 pin and bijection; `TrellisCodebookNorm` gives a unit-RMS codebook (real-file pins 0.8648 / 0.8857 in `Neutrino2TrellisRealFileTests`) |
| `Neutrino2VocabCodecTests` | inverse r51 undoes r51 (with a forward-vs-inverse arm); 3-bit server nf is an LSB-first stream |
| `Neutrino2VocabRealFileTests` | embed tiers (cosine ≥ 0.99 / 0.98 / 0.92 / 0.9999) and head tiers (logit cosine ≥ 0.99 / 0.97 / 0.85 / 0.99) vs the Q8_0 reference |
| `Neutrino2RealFileTests.ExpertWiring_AppliesCodebookNormAndAlpha` | production `Neutrino2Experts` GEMM vs an independent decode at `alpha · 32/rms(lut)` (catches the norm or alpha being dropped in the wiring) |
| `Neutrino2FermionGateTests` | **gate** (skips with a message when any `DOTLLM_N2_*` switch other than `DOTLLM_N2_ORACLE_DIR` is set): full decode vs the fermion runtime. Mean KL ≤ 0.0389 on `fermion-passage-c256.kld` and on `fermion-heldout-wiki-c256.kld`, and teacher-forced greedy agreeing at every position where the runtime's margin is ≥ 1 (`fermion-greedy.json`). Oracles live in `$DOTLLM_N2_ORACLE_DIR` or `~/.dotllm/test-cache/token-oracles/neutrino2/`; skipped when the model, containers or oracle are absent. Heavy, about 12 min per set |
| `Neutrino2ValidateTests` | metadata-sized views must fit the entries' byte counts: EoRA rank, `inv_perm` permutation, embed token rows per tier, exact `t3_al`/`t0_w` sizes, f32 view ranges |
| `Neutrino2Inkling2KlTests` | diagnostic per-group KL + PPL arms (`DOTLLM_N2_GROUPS`) against `DOTLLM_N2_FERMION_KLD` and the llama.cpp oracle, and a greedy report (`DOTLLM_N2_GREEDY_JSON`); reports only |
| `Neutrino2SideMapRealFileTests` | side tensors vs GGUF F32 after the layout changes (static conv reversal, rel-bias transpose), with transpose-only and untransposed substitution arms |
| `Neutrino2TrellisRealFileTests` | held-out layers 5 and 11, addressed through production `ExpertTrellis`: decoded experts vs rotated NVFP4 reference (cosine ≥ 0.77/0.79 at r4, ≥ 0.915 at r7, measured table); a perturbed table (`h ^ 1`) must lose ≥ 0.25 cosine; per-row `alpha` must correlate ≥ 0.75 with the reference row scale |
| `Neutrino2CudaKernelTests` (#2510) | synthetic data, no model: every CUDA decoder against `Neutrino2Codecs` (r51 both ways, nf4 / nf5 with EoRA, q8_g64 GEMM and router, trellis gate/up and down on both step paths and both codeword paths, tiered embedding and head), each with the kernel's own mutants (a mutant arm passes only when it is more than ten tolerances away) |
| `Neutrino2CudaTests` (#2510) | real containers on CUDA: parity vs the CPU reference (cached logits) at 8e-3 and the measured 2e-4, ten kernel mutants that must fail it, chunked vs token-by-token consistency with a shift control, the **gate** (KL <= 0.0389 on both oracle sets, greedy at margin >= 1), and a report-only CUDA / Vulkan bench |
| `Neutrino2VulkanTests` (#2509) | Vulkan vs the CPU reference per group (Side, Attention, Vocab, Experts, All; F32 and F16 activations), embedding tiers vs the CPU row decoder, the **gate** (KL <= 0.0389 on both oracle sets, greedy at margin >= 1) on the Vulkan model, LoRA on every site kind with mutant arms that must be caught, an opt-in ABBA bench. GPU tests need `DOTLLM_GPU_TESTS=1` and the `gpu` lock |
