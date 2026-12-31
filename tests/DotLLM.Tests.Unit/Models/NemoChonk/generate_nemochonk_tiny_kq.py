"""Tiny random-weight nemochonk GGUF pair for the #2525 mixed-quant tests (the unsloth UD files' tensor types on every role).

Usage: python -I generate_nemochonk_tiny_kq.py <llama.cpp checkout> <out-dir>

Writes two files into <out-dir>:
  nemochonk-tiny-kq.gguf      dense projections cycling Q6_K / Q5_K / Q4_K / IQ4_XS / BF16 / Q8_0, a Q5_K token embedding, a Q6_K output head, and six MoE
                              layers whose routed-expert banks are IQ3_S, IQ3_XXS, Q3_K, Q2_K, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S and MXFP4 (up and down of a layer
                              differ, as in the real files). Norms, hyper-connection weights, the router and indexer.proj stay F32, as the real model declares them.
  nemochonk-tiny-kq-f32.gguf  the F32-DECODED CONTROL: the same model with every quantized matrix replaced by its decoded F32 values (gguf-py's decoder,
                              independent of dotLLM's), the embedding kept as stored (a gather is exact on both hosts). The CPU host is exact on it, so the Vulkan
                              in-place kernels are compared against the decoded weights with no activation-quantization noise in the reference.

gguf-py has no K-quant / IQ encoders, so those tensors are random VALID blocks: every payload byte random (codes, sub-block scales, signs, codebook
indices), with the fp16 super-block scale set so the decoded tensor has the RMS the F32 generator would have given it (and dmin = c * d with the c that
centres the weights on zero). Every K is a multiple of 256 (hidden 256, latent 256, expert width 512). 12 trunk layers, no nextn block, a 1024-token
vocabulary declared by nemochonk.vocab_size (no tokenizer: the tests feed token ids).
"""
import os, sys
import numpy as np

root, outdir = sys.argv[1:3]
sys.path.insert(0, os.path.join(root, "gguf-py"))
from gguf import GGUFWriter, GGUFValueType, GGMLQuantizationType as Q, GGML_QUANT_SIZES
from gguf.quants import quantize, dequantize

rng = np.random.default_rng(2525)
A = "nemochonk"
H, NH, HD, V = 256, 4, 64, 1024
SH, SD, SV, R, CK = 4, 128, 64, 3, 4
IH, ID, TOPK = 2, 32, 8
E, EU, LAT, FFE, FF = 8, 2, 256, 512, 512
kv  = [0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1]
ff  = [FF, 0, 0, 0, 0, FF, 0, 0, 0, 0, 0, FF]
ffe = [0, FFE, FFE, 0, FFE, 0, FFE, FFE, 0, FFE, 0, 0]
EXPERT_TYPES = {1: (Q.IQ3_S, Q.IQ3_XXS), 2: (Q.IQ3_XXS, Q.IQ3_S), 4: (Q.Q3_K, Q.Q2_K), 6: (Q.IQ2_S, Q.IQ2_XS), 7: (Q.IQ2_XXS, Q.IQ1_S), 9: (Q.MXFP4, Q.Q3_K)}
DENSE_CYCLE = [Q.Q6_K, Q.Q5_K, Q.Q4_K, Q.IQ4_XS, Q.BF16, Q.Q8_0]
L = len(kv)

# (offset of the fp16 d, offset of the fp16 dmin or None, dmin / d that centres the weights)
SCALE_FIELDS = {Q.Q4_K: (0, 2, 7.5), Q.Q5_K: (0, 2, 15.5), Q.Q2_K: (80, 82, 1.5), Q.Q6_K: (208, None, 0), Q.Q3_K: (108, None, 0), Q.IQ4_XS: (0, None, 0),
                Q.IQ3_XXS: (0, None, 0), Q.IQ3_S: (0, None, 0), Q.IQ2_XXS: (0, None, 0), Q.IQ2_XS: (0, None, 0), Q.IQ2_S: (0, None, 0), Q.IQ1_S: (0, None, 0)}

def random_blocks(shape, qt, rms):
    """shape = numpy shape (..., K); returns the uint8 array gguf-py expects for a tensor of type qt."""
    block, size = GGML_QUANT_SIZES[qt]
    K = shape[-1]
    assert K % block == 0, (qt, K)
    raw = rng.integers(0, 256, size=(*shape[:-1], K // block, size), dtype=np.uint8)
    d_off, dmin_off, ratio = SCALE_FIELDS[qt]
    def set_scale(d):
        raw[..., d_off:d_off + 2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
        if dmin_off is not None:
            raw[..., dmin_off:dmin_off + 2] = np.frombuffer(np.float16(d * ratio).tobytes(), dtype=np.uint8)
    set_scale(1.0)
    flat = raw.reshape(*shape[:-1], (K // block) * size)
    cur = float(np.sqrt(np.mean(np.square(dequantize(flat, qt).astype(np.float64)))))
    set_scale(rms / cur)
    return flat

mixed = GGUFWriter(os.path.join(outdir, "nemochonk-tiny-kq.gguf"), A)
twin = GGUFWriter(os.path.join(outdir, "nemochonk-tiny-kq-f32.gguf"), A)
U32, F32, B, S = GGUFValueType.UINT32, GGUFValueType.FLOAT32, GGUFValueType.BOOL, GGUFValueType.STRING
for w in (mixed, twin):
    def kvp(k, v, t): w.add_key_value(f"{A}.{k}", v, t)
    def arr(k, v): w.add_key_value(f"{A}.{k}", v, GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
    kvp("block_count", L, U32); kvp("context_length", 4096, U32); kvp("embedding_length", H, U32); kvp("vocab_size", V, U32)
    arr("feed_forward_length", ff); kvp("attention.head_count", NH, U32); arr("attention.head_count_kv", kv)
    kvp("rope.freq_base", 10000.0, F32); kvp("attention.layer_norm_rms_epsilon", 1e-5, F32)
    kvp("attention.key_length", HD, U32); kvp("attention.value_length", HD, U32)
    kvp("nextn_predict_layers", 0, U32); kvp("expert_count", E, U32); kvp("expert_used_count", EU, U32); kvp("expert_shared_count", 1, U32)
    arr("expert_feed_forward_length", ffe); kvp("expert_weights_scale", 2.5, F32); kvp("expert_weights_norm", True, B)
    kvp("expert_gating_func", 2, U32); kvp("moe_latent_size", LAT, U32)
    kvp("attention.indexer.head_count", IH, U32); kvp("attention.indexer.key_length", ID, U32); kvp("attention.indexer.top_k", TOPK, U32)
    kvp("attention.layer_norm_epsilon", 1e-6, F32)
    kvp("ssm.conv_kernel", CK, U32); kvp("ssm.group_count", SH, U32); kvp("ssm.state_size", SD, U32); kvp("ssm.time_step_rank", SH, U32)
    kvp("ssm.inner_size", SH * SV, U32); kvp("router_bias_space", "score", S); kvp("hyper_connection.count", 3, U32)

counts = {}
def f32(name, a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    mixed.add_tensor(name, a); twin.add_tensor(name, a)
def qmat(name, shape, rms, qt, keep_in_twin=False):
    """shape = numpy shape (..., n_out, n_in)."""
    counts[qt.name] = counts.get(qt.name, 0) + 1
    if qt in SCALE_FIELDS:
        raw = random_blocks(shape, qt, rms)
    else:   # MXFP4 / Q8_0 / BF16: gguf-py encodes these
        raw = quantize(np.ascontiguousarray(rng.normal(0, rms, shape), dtype=np.float32), qt)
    mixed.add_tensor(name, raw, raw_dtype=qt)
    if keep_in_twin:
        twin.add_tensor(name, raw, raw_dtype=qt)
    else:
        twin.add_tensor(name, np.ascontiguousarray(dequantize(raw, qt), dtype=np.float32))
dense_i = 0
def mat(name, n_in, n_out, std=1.0):
    global dense_i
    qt = DENSE_CYCLE[dense_i % len(DENSE_CYCLE)]; dense_i += 1
    qmat(name, (n_out, n_in), std / np.sqrt(n_in), qt)
def norm(name, n): f32(name, 1.0 + 0.2 * rng.normal(size=n))

qmat("token_embd.weight", (V, H), 1.0, Q.Q5_K, keep_in_twin=True)
qmat("output.weight", (V, H), 6 / np.sqrt(H), Q.Q6_K)
norm("output_norm.weight", H)
f32("hc_head_read.weight", rng.uniform(0.2, 1.0, 3))
for il in range(L):
    p = f"blk.{il}."
    norm(p + "attn_norm.weight", H)
    f32(p + "hc_attn_read.weight", rng.uniform(0.2, 1.0, 3))
    f32(p + "hc_attn_write.weight", rng.uniform(0.2, 1.0, 3))
    f32(p + "hc_attn_mix.weight", rng.uniform(-0.3, 0.6, (3, 3)))
    if kv[il] == 0:
        mat(p + "attn_q.weight", H, SH * SD); mat(p + "attn_k.weight", H, R * SH * SD); mat(p + "attn_v.weight", H, R * SH * SV)
        mat(p + "attn_output.weight", SH * SV, H); mat(p + "attn_gate.weight", H, SH * SV)
        f32(p + "ssm_conv1d.weight", rng.normal(0, 0.5, (SH * (SD + R * (SD + SV)), CK)))
        mat(p + "ssm_alpha.weight", H, SH); mat(p + "ssm_beta.weight", H, R * SH)
        f32(p + "ssm_a.weight", -np.exp(rng.uniform(-2, 1, SH)))
        f32(p + "ssm_dt.bias", rng.uniform(-1, 1, SH))
        norm(p + "ssm_norm.weight", SH * SV)
    else:
        mat(p + "attn_q.weight", H, NH * HD); mat(p + "attn_k.weight", H, HD); mat(p + "attn_v.weight", H, HD); mat(p + "attn_output.weight", NH * HD, H)
        # Positive norm biases keep relu(q.k) positive and key-dependent, so the indexer's top-k has no ties (see generate_nemochonk_tiny.py).
        norm(p + "indexer.q_norm.weight", H); f32(p + "indexer.q_norm.bias", 2.0 + 0.3 * rng.normal(size=H))
        norm(p + "indexer.k_norm.weight", ID); f32(p + "indexer.k_norm.bias", 2.0 + 0.3 * rng.normal(size=ID))
        mat(p + "indexer.attn_q_b.weight", H, IH * ID); mat(p + "indexer.attn_k.weight", H, ID)
        f32(p + "indexer.proj.weight", rng.normal(0, 4.0 / np.sqrt(H), (IH, H)))
    if ff[il] == 0 and ffe[il] == 0:
        continue
    norm(p + "ffn_norm.weight", H)
    f32(p + "hc_ffn_read.weight", rng.uniform(0.2, 1.0, 3))
    f32(p + "hc_ffn_write.weight", rng.uniform(0.2, 1.0, 3))
    f32(p + "hc_ffn_mix.weight", rng.uniform(-0.3, 0.6, (3, 3)))
    if ff[il]:
        mat(p + "ffn_up.weight", H, FF, std=10.0); mat(p + "ffn_down.weight", FF, H, std=0.3)
    else:
        f32(p + "hc_moe_read.weight", rng.uniform(0.2, 1.0, 3))
        norm(p + "ffn_pre_exp_norm.weight", H)
        f32(p + "ffn_gate_inp.weight", rng.normal(0, 3.0 / np.sqrt(H), (E, H)))
        f32(p + "exp_probs_b.bias", 0.1 * rng.normal(size=E))
        mat(p + "ffn_latent_down.weight", H, LAT); mat(p + "ffn_latent_up.weight", LAT, H)
        norm(p + "ffn_routed_norm.weight", LAT)
        mat(p + "ffn_up_shexp.weight", H, FFE, std=10.0); mat(p + "ffn_down_shexp.weight", FFE, H, std=0.3)
        up_t, down_t = EXPERT_TYPES[il]
        qmat(p + "ffn_up_exps.weight", (E, FFE, LAT), 2 / np.sqrt(LAT), up_t)
        qmat(p + "ffn_down_exps.weight", (E, LAT, FFE), 1 / np.sqrt(FFE), down_t)

for w in (mixed, twin):
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("tensor types:", dict(sorted(counts.items())))
for n in ("nemochonk-tiny-kq.gguf", "nemochonk-tiny-kq-f32.gguf"):
    print("wrote", n, os.path.getsize(os.path.join(outdir, n)))
