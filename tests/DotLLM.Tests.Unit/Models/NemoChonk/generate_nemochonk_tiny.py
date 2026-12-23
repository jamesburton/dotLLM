"""Tiny random-weight nemochonk GGUF for the #2466 op-level oracle tests (llama.cpp runs it; the C# tests compare against llama.cpp's output).

Usage: python -I generate_nemochonk_tiny.py <llama.cpp checkout> <vocab-only.gguf> <out.gguf>

Every block kind of the real model, at tiny width (hidden 128, 4 heads of 32, 2 SSM heads of state 128 / value 64, 8 experts of which 2 are used,
latent 32), so each op is exercised where a wrong implementation is VISIBLE:
  - indexer top_k = 8, so the sparse mask fires from position 8 (the real model's 2048 never fires at a 512-token context);
  - non-diagonal hyper-connection mixes (the real converter writes a diagonal one, so a transposed mix is invisible on the real file);
  - large FFN pre-activations, so the 16 tanh(x/16) clamp of relu^2 binds;
  - MXFP4 experts, Q8_0 projections, F32 norms / router / conv / hc weights (the real file's types);
  - output weights scaled so logits are peaked (a near-uniform 262k-way softmax would hide errors from KL).
Layer pattern (trunk 7 + 1 nextn): M- M *E ME *- * ME | *E. The tokenizer KV pairs are copied from the real model's vocab-only GGUF.
"""
import os, sys
import numpy as np

root, vocab_path, out = sys.argv[1:4]
sys.path.insert(0, os.path.join(root, "gguf-py"))
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType as Q
from gguf.quants import quantize

rng = np.random.default_rng(2466)
A = "nemochonk"
H, NH, HD, V = 128, 4, 32, 262144
SH, SD, SV, R, CK = 2, 128, 64, 3, 4
IH, ID, TOPK = 2, 32, 8
E, EU, LAT, FFE, FF = 8, 2, 32, 64, 256
kv = [0, 0, 1, 0, 1, 1, 0, 1]
ff = [FF, 0, 0, 0, FF, 0, 0, 0]
ffe = [0, 0, FFE, FFE, 0, 0, FFE, FFE]
L = len(kv); TRUNK = L - 1

w = GGUFWriter(out, A)
vr = GGUFReader(vocab_path)
for k, f in vr.fields.items():
    if not k.startswith("tokenizer."):
        continue
    t = f.types[0]
    if t == GGUFValueType.ARRAY:
        w.add_key_value(k, f.contents(), t, sub_type=f.types[-1])
    else:
        w.add_key_value(k, f.contents(), t)

U32, F32, B, S = GGUFValueType.UINT32, GGUFValueType.FLOAT32, GGUFValueType.BOOL, GGUFValueType.STRING
def kvp(k, v, t): w.add_key_value(f"{A}.{k}", v, t)
def arr(k, v): w.add_key_value(f"{A}.{k}", v, GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
kvp("block_count", L, U32); kvp("context_length", 4096, U32); kvp("embedding_length", H, U32)
arr("feed_forward_length", ff); kvp("attention.head_count", NH, U32); arr("attention.head_count_kv", kv)
kvp("rope.freq_base", 10000.0, F32); kvp("attention.layer_norm_rms_epsilon", 1e-5, F32)
kvp("attention.key_length", HD, U32); kvp("attention.value_length", HD, U32)
kvp("nextn_predict_layers", 1, U32); kvp("expert_count", E, U32); kvp("expert_used_count", EU, U32); kvp("expert_shared_count", 1, U32)
arr("expert_feed_forward_length", ffe); kvp("expert_weights_scale", 2.5, F32); kvp("expert_weights_norm", True, B)
kvp("expert_gating_func", 2, U32); kvp("moe_latent_size", LAT, U32)
kvp("attention.indexer.head_count", IH, U32); kvp("attention.indexer.key_length", ID, U32); kvp("attention.indexer.top_k", TOPK, U32)
kvp("attention.layer_norm_epsilon", 1e-6, F32)
kvp("ssm.conv_kernel", CK, U32); kvp("ssm.group_count", SH, U32); kvp("ssm.state_size", SD, U32); kvp("ssm.time_step_rank", SH, U32)
kvp("ssm.inner_size", SH * SV, U32); kvp("router_bias_space", "score", S); kvp("hyper_connection.count", 3, U32)

def put(name, a, qt=None):
    a = np.ascontiguousarray(a, dtype=np.float32)
    if qt is None:
        w.add_tensor(name, a)
    else:
        w.add_tensor(name, quantize(a, qt), raw_dtype=qt)
def mat(name, n_in, n_out, std=1.0, qt=Q.Q8_0):   # ggml {n_in, n_out} == numpy [n_out, n_in]
    put(name, rng.normal(0, std / np.sqrt(n_in), (n_out, n_in)), qt)
def norm(name, n): put(name, 1.0 + 0.2 * rng.normal(size=n))
def vec(name, a): put(name, np.asarray(a))

put("token_embd.weight", rng.normal(0, 1, (V, H)), Q.Q8_0)
put("output.weight", rng.normal(0, 6 / np.sqrt(H), (V, H)), Q.Q8_0)
norm("output_norm.weight", H)
vec("hc_head_read.weight", rng.uniform(0.2, 1.0, 3))
for il in range(L):
    p = f"blk.{il}."
    draft = il >= TRUNK
    norm(p + "attn_norm.weight", H)
    if draft:
        mat(p + "nextn.eh_proj.weight", 2 * H, H)
        for n in ("nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"):
            norm(p + n, H)
    else:
        vec(p + "hc_attn_read.weight", rng.uniform(0.2, 1.0, 3))
        vec(p + "hc_attn_write.weight", rng.uniform(0.2, 1.0, 3))
        vec(p + "hc_attn_mix.weight", rng.uniform(-0.3, 0.6, (3, 3)))
    if kv[il] == 0:
        mat(p + "attn_q.weight", H, SH * SD); mat(p + "attn_k.weight", H, R * SH * SD); mat(p + "attn_v.weight", H, R * SH * SV)
        mat(p + "attn_output.weight", SH * SV, H); mat(p + "attn_gate.weight", H, SH * SV)
        put(p + "ssm_conv1d.weight", rng.normal(0, 0.5, (SH * (SD + R * (SD + SV)), CK)))
        mat(p + "ssm_alpha.weight", H, SH); mat(p + "ssm_beta.weight", H, R * SH)
        vec(p + "ssm_a.weight", -np.exp(rng.uniform(-2, 1, SH)))
        vec(p + "ssm_dt.bias", rng.uniform(-1, 1, SH))
        norm(p + "ssm_norm.weight", SH * SV)
    else:
        mat(p + "attn_q.weight", H, NH * HD); mat(p + "attn_k.weight", H, HD); mat(p + "attn_v.weight", H, HD); mat(p + "attn_output.weight", NH * HD, H)
        norm(p + "indexer.q_norm.weight", H); vec(p + "indexer.q_norm.bias", 0.3 * rng.normal(size=H))
        norm(p + "indexer.k_norm.weight", ID); vec(p + "indexer.k_norm.bias", 0.3 * rng.normal(size=ID))
        mat(p + "indexer.attn_q_b.weight", H, IH * ID); mat(p + "indexer.attn_k.weight", H, ID)
        mat(p + "indexer.proj.weight", H, IH, std=4.0, qt=None)
    if ff[il] == 0 and ffe[il] == 0:
        continue
    norm(p + "ffn_norm.weight", H)
    if not draft:
        vec(p + "hc_ffn_read.weight", rng.uniform(0.2, 1.0, 3))
        vec(p + "hc_ffn_write.weight", rng.uniform(0.2, 1.0, 3))
        vec(p + "hc_ffn_mix.weight", rng.uniform(-0.3, 0.6, (3, 3)))
    if ff[il]:
        mat(p + "ffn_up.weight", H, FF, std=10.0); mat(p + "ffn_down.weight", FF, H, std=0.3)
    else:
        if not draft:
            vec(p + "hc_moe_read.weight", rng.uniform(0.2, 1.0, 3))
        norm(p + "ffn_pre_exp_norm.weight", H)
        mat(p + "ffn_gate_inp.weight", H, E, std=3.0, qt=None)
        vec(p + "exp_probs_b.bias", 0.1 * rng.normal(size=E))
        mat(p + "ffn_latent_down.weight", H, LAT); mat(p + "ffn_latent_up.weight", LAT, H)
        norm(p + "ffn_routed_norm.weight", LAT)
        mat(p + "ffn_up_shexp.weight", H, FFE, std=10.0); mat(p + "ffn_down_shexp.weight", FFE, H, std=0.3)
        put(p + "ffn_up_exps.weight", rng.normal(0, 10 / np.sqrt(LAT), (E, FFE, LAT)), Q.MXFP4)
        put(p + "ffn_down_exps.weight", rng.normal(0, 0.3 / np.sqrt(FFE), (E, LAT, FFE)), Q.MXFP4)

w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out, os.path.getsize(out))
