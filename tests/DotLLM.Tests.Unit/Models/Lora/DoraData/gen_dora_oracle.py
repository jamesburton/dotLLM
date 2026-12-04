"""Generates the DoRA oracle fixture for DoraLoraOracleTests (#2171).

Run (never into system Python):  uv venv v && uv pip install --python v/Scripts/python.exe torch peft safetensors numpy
Then:  v/Scripts/python.exe -I gen_dora_oracle.py <out_dir>
Pinned when the fixture was generated: torch 2.15.0+cpu, peft 0.22.0.

Writes <out_dir>/model.safetensors (tiny HF Llama, F32, attention biases), <out_dir>/adapter/{adapter_config.json,adapter_model.safetensors}
(a real PEFT use_dora=true adapter on q,k,v,o,gate,up,down) and <out_dir>/oracle.json: token ids, base logits and PEFT-DoRA logits
(model.eval(), peft forward: peft/tuners/lora/dora.py DoraLinearLayer.forward). Magnitude vectors are set far from the row norms
(U(0.4, 2.5) x norm) and B is scaled so ||s*dW_row|| is 30-100% of ||W0_row||, so ignoring DoRA visibly changes the logits.
"""
import json
import os
import sys

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from peft import LoraConfig, get_peft_model

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.manual_seed(20261203)
rng = np.random.default_rng(20261203)

cfg = LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, max_position_embeddings=64, rms_norm_eps=1e-6, rope_theta=10000.0,
                  attention_bias=True, mlp_bias=False, tie_word_embeddings=False, hidden_act="silu")
model = LlamaForCausalLM(cfg).float().eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        if n.endswith("norm.weight"):
            p.copy_(1.0 + 0.2 * torch.randn_like(p))
        elif n.endswith("bias"):
            p.copy_(0.4 * torch.randn_like(p))
        elif "embed_tokens" in n or "lm_head" in n:
            p.copy_(0.5 * torch.randn_like(p))
        else:
            p.copy_((1.4 / np.sqrt(p.shape[1])) * torch.randn_like(p))
model.save_pretrained(out, safe_serialization=True)
ids = torch.tensor([[3, 7, 1, 12, 5, 9, 2, 30]])
with torch.no_grad():
    base_logits = model(ids).logits[0].numpy().copy()

peft_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, use_dora=True, init_lora_weights=False,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
pm = get_peft_model(model, peft_cfg).eval()
scaling = 8 / 4
with torch.no_grad():
    for name, mod in pm.named_modules():
        if hasattr(mod, "lora_A") and "default" in mod.lora_A:
            W0 = mod.get_base_layer().weight.detach()
            A = mod.lora_A["default"].weight
            B = mod.lora_B["default"].weight
            A.copy_(torch.tensor(rng.standard_normal(A.shape) / np.sqrt(A.shape[1]), dtype=torch.float32))
            B0 = torch.tensor(rng.standard_normal(B.shape), dtype=torch.float32)
            dw = scaling * (B0 @ A)
            target = torch.tensor(rng.uniform(0.3, 1.0, size=(W0.shape[0], 1)), dtype=torch.float32)
            B.copy_(B0 * (target * W0.norm(dim=1, keepdim=True) / dw.norm(dim=1, keepdim=True)))
            wn = (W0 + scaling * (B @ A)).norm(dim=1)
            m = mod.lora_magnitude_vector["default"].weight
            m.copy_(wn * torch.tensor(rng.uniform(0.4, 2.5, size=wn.shape), dtype=torch.float32))
    dora_logits = pm(ids).logits[0].numpy().copy()
pm.save_pretrained(os.path.join(out, "adapter"))
# PEFT's own forward with g = m/||W0+sBA|| rounded to F16 (what the runtime stores): isolates the F16 storage cost from any implementation error.
import peft.tuners.lora.dora as _dora
_orig_forward = _dora.DoraLinearLayer.forward


def _f16_forward(self, x, *, lora_A, lora_B, scaling, base_layer, base_result=None, adapter_name="default"):
    lora_weight = self.get_lora_weight(lora_A=lora_A, lora_B=lora_B, adapter_name=adapter_name).to(x.dtype)
    weight_norm = self.get_weight_norm(weight=base_layer.weight.to(x.dtype), lora_weight=lora_weight.detach(), scaling=scaling,
                                       adapter_name=adapter_name).detach()
    g = (self.weight / weight_norm).half().float().view(1, -1)
    lora_result = lora_B(lora_A(x))
    if base_result is not None and base_layer.bias is not None:
        base_result = base_result - base_layer.bias
    return (g - 1) * base_result + g * lora_result * scaling


_dora.DoraLinearLayer.forward = _f16_forward
with torch.no_grad():
    dora_logits_f16 = pm(ids).logits[0].numpy().copy()
_dora.DoraLinearLayer.forward = _orig_forward

# The same A/B with DoRA switched off (peft drops the variant): what a host that ignores the magnitude vectors would compute.
with torch.no_grad():
    for name, mod in pm.named_modules():
        if hasattr(mod, "lora_variant"):
            mod.lora_variant.pop("default", None)
    plain_logits = pm(ids).logits[0].numpy().copy()
json.dump({"tokens": ids[0].tolist(), "base_logits": base_logits.ravel().tolist(), "dora_logits": dora_logits.ravel().tolist(),
           "plain_lora_logits": plain_logits.ravel().tolist(), "dora_logits_g_f16": dora_logits_f16.ravel().tolist(),
           "vocab": 40, "torch": torch.__version__, "peft": __import__("peft").__version__,
           "max_abs_dora_vs_base": float(np.abs(dora_logits - base_logits).max())}, open(os.path.join(out, "oracle.json"), "w"))
print("max |dora - base| =", np.abs(dora_logits - base_logits).max())
# Weights are never committed (not even renamed): the tiny tensors go into fixture.json (shortest-round-trip float32 text, like the LittleBit fixtures)
# and the test rebuilds the safetensors files with SafetensorsFixtureBuilder at run time.
from safetensors import safe_open


def dump(path):
    items = []
    with safe_open(path, "pt") as f:
        for k in sorted(f.keys()):
            a = f.get_tensor(k).numpy().astype(np.float32)
            assert a.dtype == np.float32
            items.append({"name": k, "shape": list(a.shape), "data": [float(str(np.float32(x))) for x in a.ravel()]})
    return items


json.dump({"model": dump(os.path.join(out, "model.safetensors")),
           "adapter": dump(os.path.join(out, "adapter", "adapter_model.safetensors")),
           "adapter_config": json.load(open(os.path.join(out, "adapter", "adapter_config.json")))},
          open(os.path.join(out, "fixture.json"), "w"), separators=(",", ":"))
