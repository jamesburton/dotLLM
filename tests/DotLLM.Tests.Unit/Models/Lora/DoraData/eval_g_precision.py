"""Storage precision of the DoRA per-output scale g (#2171): re-runs PEFT's own forward with g = m/||W0+sBA|| ROUNDED to a storage format and
reports the max |dlogit| against the unrounded PEFT DoRA logits, plus the max relative error of g itself.

Run:  v/Scripts/python.exe -I eval_g_precision.py <fixture_dir>   (fixture_dir = the gen_dora_oracle.py output: model.safetensors + adapter/)
Formats: f32 (control), f16, bf16, q8_0 (blocks of 32 outputs, int8 + F16 block scale = 1.0625 B/elt), q8_log (int8, g = 2^(k/16), 2^-8..2^8 range,
1 B/elt, 4.4% steps), q8_lin (int8 per-tensor linear, scale = max|g|/127).
"""
import json
import sys

import numpy as np
import torch
from transformers import LlamaForCausalLM
from peft import PeftModel
import peft.tuners.lora.dora as dora

fix = sys.argv[1]
oracle = json.load(open(f"{fix}/oracle.json"))
ids = torch.tensor([oracle["tokens"]])
ref = np.array(oracle["dora_logits"]).reshape(len(oracle["tokens"]), -1)

FORMAT = {"name": "f32"}
rel_err = []


def roundtrip(g: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt == "f32":
        return g
    if fmt == "f16":
        return g.half().float()
    if fmt == "bf16":
        return g.bfloat16().float()
    if fmt == "q8_0":
        n = g.numel()
        pad = (-n) % 32
        x = torch.nn.functional.pad(g.flatten(), (0, pad)).view(-1, 32)
        d = (x.abs().amax(dim=1, keepdim=True) / 127.0).half().float()
        d = torch.where(d == 0, torch.ones_like(d), d)
        q = torch.round(x / d).clamp(-127, 127)
        return (q * d).flatten()[:n].view_as(g)
    if fmt == "q8_lin":
        d = g.abs().max() / 127.0
        return (torch.round(g / d).clamp(-127, 127) * d).view_as(g)
    if fmt == "q8_log":
        k = torch.round(torch.log2(g.abs().clamp_min(2.0 ** -8)) * 16).clamp(-128, 127)
        return torch.sign(g) * torch.exp2(k / 16)
    raise ValueError(fmt)


orig_forward = dora.DoraLinearLayer.forward


def forward(self, x, *, lora_A, lora_B, scaling, base_layer, base_result=None, adapter_name="default"):
    lora_weight = self.get_lora_weight(lora_A=lora_A, lora_B=lora_B, adapter_name=adapter_name).to(x.dtype)
    magnitude = self.weight
    weight = base_layer.weight.to(x.dtype)
    weight_norm = self.get_weight_norm(weight=weight, lora_weight=lora_weight.detach(), scaling=scaling, adapter_name=adapter_name).detach()
    g_exact = magnitude / weight_norm
    g = roundtrip(g_exact.detach(), FORMAT["name"])
    rel_err.append(float(((g - g_exact).abs() / g_exact.abs()).max()))
    mag_norm_scale = g.view(1, -1)
    lora_result = lora_B(lora_A(x))
    bias = None
    if base_result is not None:
        bias = base_layer.bias
        if bias is not None:
            base_result = base_result - bias
    return (mag_norm_scale - 1) * base_result + mag_norm_scale * lora_result * scaling


dora.DoraLinearLayer.forward = forward
base = LlamaForCausalLM.from_pretrained(fix, torch_dtype=torch.float32).eval()
pm = PeftModel.from_pretrained(base, f"{fix}/adapter").eval()
for name in ["f32", "f16", "bf16", "q8_0", "q8_lin", "q8_log"]:
    FORMAT["name"] = name
    rel_err.clear()
    with torch.no_grad():
        out = pm(ids).logits[0].numpy()
    print(f"{name:7s} max|dlogit| = {np.abs(out - ref).max():.3e}   max rel err of g = {max(rel_err):.3e}")
