#!/usr/bin/env python3
"""Writes the thin .comp wrappers of the nemochonk (Mistral 5 Nano) Vulkan kernels (#2493): one per (body, weight type, activation arm).

Arms: `_f16` (ACT_F16), `_bf16` (no define: olala_common's BF16 storage) and `_f32` (ACT_F32: the F32-activation-storage REFERENCE arm, a test /
measurement control, never the shipped default; precision rule 1). Bodies are the nemochonk_*.glsl kernels plus three shared olala bodies built with
nemochonk-only defines (NC_RELU_CLAMP: the clamped relu^2 epilogue; NC_SUM_FLOOR: llama.cpp's routing-weight sum floor), which leave every olala
wrapper's SPIR-V unchanged. Run from anywhere; rewrites shaders/nemochonk_*.comp.
"""
import os

SHADERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shaders")
ARMS = {"f16": "#define ACT_F16 1", "bf16": None, "f32": "#define ACT_F32 1"}

# (wrapper stem, body file, defines)
UNITS = [
    ("nemochonk_embed", "nemochonk_embed.glsl", []),
    ("nemochonk_hc_read", "nemochonk_hc_read.glsl", []),
    ("nemochonk_hc_write", "nemochonk_hc_write.glsl", []),
    ("nemochonk_conv", "nemochonk_conv.glsl", []),
    ("nemochonk_gdp_scan", "nemochonk_gdp_scan.glsl", []),
    ("nemochonk_ssm_out", "nemochonk_ssm_out.glsl", []),
    ("nemochonk_kv_store", "nemochonk_kv_store.glsl", []),
    ("nemochonk_layernorm", "nemochonk_layernorm.glsl", []),
    ("nemochonk_rmsnorm", "nemochonk_rmsnorm.glsl", []),
    ("nemochonk_indexer_select", "nemochonk_indexer_select.glsl", []),
    ("nemochonk_indexer_select_leg", "nemochonk_indexer_select.glsl", ["IDX_LEGACY"]),   # the pre-#2519 5-pass kernel: prefill chunks, and the test baseline
    ("nemochonk_indexer_keys", "nemochonk_indexer_keys.glsl", []),   # split indexer (#2517 depth): scores as 16-bit keys from many workgroups
    ("nemochonk_indexer_pick", "nemochonk_indexer_pick.glsl", []),   # split indexer: top-k selection from the stored keys
    ("nemochonk_mqa", "nemochonk_mqa.glsl", []),
    ("nemochonk_mqa_mw", "nemochonk_mqa_mw.glsl", []),   # four waves per (head, row): staged list, one P.V pass (#2517 depth)
    # shared olala bodies
    ("nemochonk_gemv_q8_0", "olala_gemv.glsl", ["WT_Q8_0", "NC_RELU_CLAMP"]),
    ("nemochonk_gemv_f32w", "olala_gemv.glsl", ["WT_F32", "NC_RELU_CLAMP"]),   # model-declared F32 matrices (indexer.proj) read in place, never narrowed
    ("nemochonk_moe_up_mxfp4", "olala_moe_up.glsl", ["WT_MXFP4", "NC_RELU_CLAMP"]),
    ("nemochonk_moe_down_mxfp4", "olala_moe_down.glsl", ["WT_MXFP4"]),
    ("nemochonk_moe_up_q8_0", "olala_moe_up.glsl", ["WT_Q8_0", "NC_RELU_CLAMP", "NC_Q8_MUT"]),
    ("nemochonk_moe_down_q8_0", "olala_moe_down.glsl", ["WT_Q8_0", "NC_Q8_MUT"]),
    ("nemochonk_moe_route", "olala_moe_route.glsl", ["NC_SUM_FLOOR", "NC_ROUTE_WIDE"]),
    ("nemochonk_moe_route_sel", "olala_moe_route.glsl", ["NC_SUM_FLOOR", "NC_ROUTE_WIDE", "ROUTE_FROM_LOGITS"]),   # split router (#2517): selection from stored logits
    ("nemochonk_moe_route_sel32", "olala_moe_route.glsl", ["NC_SUM_FLOOR", "NC_ROUTE_WIDE", "ROUTE_FROM_LOGITS", "ROUTE_LOGITS_F32"]),   # the same, F32 logits (#2517 sign-off)
    ("nemochonk_route_logits", "nemochonk_route_logits.glsl", []),   # split router scan: F32 logits in the one-dispatch router's accumulation order (#2517)
    # runtime LoRA / DoRA (#2496)
    ("nemochonk_lora_b", "olala_lora_b.glsl", []),
    ("nemochonk_lora_a", "nemochonk_lora_a.glsl", []),
    ("nemochonk_moe_combine", "nemochonk_moe_combine.glsl", []),
    ("nemochonk_add", "nemochonk_add.glsl", []),
    ("nemochonk_embed_lora", "nemochonk_embed.glsl", ["EMB_LORA"]),
    ("nemochonk_moe_route_lora", "olala_moe_route.glsl", ["NC_SUM_FLOOR", "NC_ROUTE_WIDE", "LORA_DELTA", "NC_DORA"]),
    ("nemochonk_moe_up_preact_mxfp4", "olala_moe_up.glsl", ["WT_MXFP4", "MOE_UP_PREACT"]),
    ("nemochonk_moe_up_preact_q8_0", "olala_moe_up.glsl", ["WT_Q8_0", "MOE_UP_PREACT"]),
    ("nemochonk_moe_down_rows_mxfp4", "olala_moe_down.glsl", ["WT_MXFP4", "NC_DOWN_ROWS"]),
    ("nemochonk_moe_down_rows_q8_0", "olala_moe_down.glsl", ["WT_Q8_0", "NC_DOWN_ROWS"]),
    # dense-prefill GEMM path epilogue (#2505)
    ("nemochonk_act", "nemochonk_act.glsl", []),
    # decode / small-row routed-expert MXFP4 GEMV, one lane per block (#2517); F16 arm only (the BF16 / F32 arms keep the olala bodies)
    ("nemochonk_moe_up_mxfp4_dec", "nemochonk_moe_mx_dec.glsl", ["NC_MXD_UP", "NC_RELU_CLAMP"]),
    ("nemochonk_moe_down_mxfp4_dec", "nemochonk_moe_mx_dec.glsl", []),
    ("nemochonk_moe_down_mxfp4_decr", "nemochonk_moe_mx_dec.glsl", ["NC_MXD_DOWNR"]),   # expert-grouped batched decode, 4 rows per workgroup, bit-identical to _dec (#2575)
]
# K-quant / IQ-codebook weight types read in place by nemochonk_wdot_kq.glsl (#2525, the unsloth UD files), per role:
#   dense projections / output head / indexer (GEMV), the token embedding, and the routed-expert banks (up, down, and their LoRA forms).
# Q6_K and BF16 GEMVs use the long-standing olala_wdot arms.
KQ_DENSE = ["q4_k", "q5_k", "iq4_xs"]
KQ_EMBED = ["q4_k", "q5_k", "q6_k", "bf16"]
KQ_EXPERT = ["q2_k", "q3_k", "iq1_s", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s"]
UNITS += [("nemochonk_gemv_q6_k", "olala_gemv.glsl", ["WT_Q6_K", "NC_RELU_CLAMP"]), ("nemochonk_gemv_bf16w", "olala_gemv.glsl", ["WT_BF16", "NC_RELU_CLAMP"])]
for t in KQ_DENSE:
    UNITS.append((f"nemochonk_gemv_{t}", "olala_gemv.glsl", ["WT_NC_KQ", f"KQ_{t.upper()}", "NC_RELU_CLAMP"]))
for t in KQ_EMBED:
    UNITS.append((f"nemochonk_embed_{t}", "nemochonk_embed.glsl", ["WT_NC_KQ", f"KQ_{t.upper()}"]))
    UNITS.append((f"nemochonk_embed_lora_{t}", "nemochonk_embed.glsl", ["WT_NC_KQ", f"KQ_{t.upper()}", "EMB_LORA"]))
for t in KQ_EXPERT:
    kq = ["WT_NC_KQ", f"KQ_{t.upper()}"]
    UNITS.append((f"nemochonk_moe_up_{t}", "olala_moe_up.glsl", kq + ["NC_RELU_CLAMP"]))
    UNITS.append((f"nemochonk_moe_down_{t}", "olala_moe_down.glsl", kq))
    UNITS.append((f"nemochonk_moe_up_preact_{t}", "olala_moe_up.glsl", kq + ["MOE_UP_PREACT"]))
    UNITS.append((f"nemochonk_moe_down_rows_{t}", "olala_moe_down.glsl", kq + ["NC_DOWN_ROWS"]))
F16_ONLY = {"nemochonk_moe_up_mxfp4_dec", "nemochonk_moe_down_mxfp4_dec", "nemochonk_moe_down_mxfp4_decr"}

for stem, body, defines in UNITS:
    for arm, armdef in ARMS.items():
        if stem in F16_ONLY and arm != "f16":
            continue
        lines = ["#version 450",
                 f"// Generated by native/vulkan/gen_nemochonk_wrappers.py; body: {body} (issue #2493). "
                 + {"f16": "F16 activations.", "bf16": "BF16 activations.", "f32": "F32-activation REFERENCE arm (test / measurement control)."}[arm],
                 "#extension GL_GOOGLE_include_directive : require"]
        if armdef:
            lines.append(armdef)
        lines += [f"#define {d} 1" for d in defines]
        lines.append(f'#include "{body}"')
        with open(os.path.join(SHADERS, f"{stem}_{arm}.comp"), "w", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
print("done")
