"""Reference oracle for PEFT embedding and LM-head LoRA (dotLLM #2173), from the REAL `peft`.

Builds tiny causal-LM-shaped models (model.embed_tokens, lm_head), attaches LoRA with target_modules ["embed_tokens", "lm_head"] (or just one, tied or not), saves with
`save_pretrained`, and dumps, per case: adapter_config.json, the saved tensors (names exactly as peft writes them: `...embed_tokens.lora_embedding_A` has no `.weight`),
the delta each module adds in a REAL forward (module(x) with the adapter minus module(x) without it, so the embedding scale of a Gemma-style ScaledEmbedding and the
rank/alpha scaling are peft's own), and what the LM head does when only the embedding is adapted on a tied model (peft wraps modules, so nothing crosses over).

Run (read-only use of an existing venv with torch + peft; CPU only):
  HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python -I scripts/lora/peft_embedding_lmhead_oracle.py scripts/lora/fixtures/peft_embedding_lmhead_oracle.json

Reference: peft 0.18.1 tuners/lora/layer.py Embedding.forward (lines ~1083-1130; `result + (after_A @ B) * scaling * embed_scale`), _get_embed_scale (tuners_utils.py:1283).
"""
import json
import os
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")

import torch
from torch import nn
from safetensors.torch import load_file
import peft
from peft import LoraConfig, get_peft_model

VOCAB, HIDDEN = 11, 6
TOKENS = [3, 0, 7, 3, 10, 5]   # a repeated token on purpose (a gather bug that mixes rows shows)


class ScaledEmbedding(nn.Embedding):
    """Gemma3TextScaledWordEmbedding-like: forward multiplies by embed_scale, and exposes it as `embed_scale` (what peft looks for)."""
    def __init__(self, n, d, scale):
        super().__init__(n, d)
        self.register_buffer("embed_scale", torch.tensor(scale), persistent=False)

    def forward(self, x):
        return super().forward(x) * self.embed_scale


class Inner(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.embed_tokens = ScaledEmbedding(VOCAB, HIDDEN, scale) if scale != 1.0 else nn.Embedding(VOCAB, HIDDEN)


class Tiny(nn.Module):
    def __init__(self, scale=1.0, tie=False):
        super().__init__()
        self.model = Inner(scale)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
        if tie:
            self.lm_head.weight = self.model.embed_tokens.weight


CASES = {
    # (embedding scale, tie, targets, r, alpha)
    "both_plain": dict(scale=1.0, tie=False, targets=["embed_tokens", "lm_head"], r=3, alpha=6),
    "both_gemma_scaled": dict(scale=2.5, tie=False, targets=["embed_tokens", "lm_head"], r=4, alpha=10),
    "embed_only_tied": dict(scale=1.0, tie=True, targets=["embed_tokens"], r=3, alpha=6),
    "head_only_tied": dict(scale=1.0, tie=True, targets=["lm_head"], r=3, alpha=6),
    # DoRA (#2334): peft 0.18.1 DoraEmbeddingVariant / DoraLinearLayer. embedding g = m / ||W[:,h] + s dW[:,h]|| over the VOCAB axis (fan_in_fan_out), head g = m / ||W[v,:] + s dW[v,:]||.
    "dora_both_plain": dict(scale=1.0, tie=False, targets=["embed_tokens", "lm_head"], r=3, alpha=6, dora=True),
    "dora_both_gemma_scaled": dict(scale=2.5, tie=False, targets=["embed_tokens", "lm_head"], r=4, alpha=10, dora=True),
    "dora_embed_only_tied": dict(scale=1.0, tie=True, targets=["embed_tokens"], r=3, alpha=6, dora=True),
    "dora_head_only_tied": dict(scale=1.0, tie=True, targets=["lm_head"], r=3, alpha=6, dora=True),
}


def build(name, spec, out):
    torch.manual_seed(7 + len(name))
    base = Tiny(spec["scale"], spec["tie"])
    cfg = LoraConfig(target_modules=spec["targets"], r=spec["r"], lora_alpha=spec["alpha"], init_lora_weights=False, lora_dropout=0.0, use_dora=bool(spec.get("dora", False)))
    model = get_peft_model(base, cfg)
    g = torch.Generator().manual_seed(5)
    for n, p in model.named_parameters():
        if "lora_magnitude" in n:
            p.data = (torch.rand(p.shape, generator=g) * 2.0 + 0.5).float()   # a real DoRA magnitude is a positive row norm; spread it so g is far from 1
        elif "lora_" in n:
            p.data = (torch.randn(p.shape, generator=g) * 0.5).float()
    tokens = torch.tensor(TOKENS)
    hid = torch.randn(4, HIDDEN, generator=g)
    emb = model.base_model.model.model.embed_tokens
    head = model.base_model.model.lm_head
    with torch.no_grad():
        record = {}
        with model.disable_adapter():
            e0 = emb(tokens).clone()
            h0 = head(hid).clone()
        e1 = emb(tokens).clone()
        h1 = head(hid).clone()
        record["embed_delta_rows"] = (e1 - e0).double().flatten().tolist() if "embed_tokens" in spec["targets"] else None
        record["head_delta_rows"] = (h1 - h0).double().flatten().tolist()
        record["head_in"] = hid.double().flatten().tolist()
        record["base_embed_rows"] = e0.double().flatten().tolist()
        if spec.get("dora"):
            # the adapted (not delta) outputs, the frozen base tables and the g peft's own forward implies, so the C# g is checked against peft and not against a formula of ours
            record["embed_adapted_rows"] = e1.double().flatten().tolist() if "embed_tokens" in spec["targets"] else None
            record["head_adapted_out"] = h1.double().flatten().tolist() if "lm_head" in spec["targets"] else None
            record["head_base_out"] = h0.double().flatten().tolist()
            record["embed_table"] = (emb.get_base_layer() if hasattr(emb, "get_base_layer") else emb).weight.double().flatten().tolist()
            record["head_weight"] = (head.get_base_layer() if hasattr(head, "get_base_layer") else head).weight.double().flatten().tolist()
            record["embed_scale"] = float(spec["scale"])
            if "embed_tokens" in spec["targets"]:
                # g from peft's DoraEmbeddingLayer.get_weight_norm, reproduced on the saved tensors: norm over the vocab axis of W^T + s (A @ B)^T
                A = emb.lora_embedding_A["default"].double(); B = emb.lora_embedding_B["default"].double(); s = emb.scaling["default"]
                W = (emb.get_base_layer() if hasattr(emb, "get_base_layer") else emb).weight.double()
                norm = (W.T + s * (A.T @ B.T).T).norm(dim=1)
                gE = emb.lora_magnitude_vector["default"].weight.double() / norm
                record["embed_g"] = gE.tolist()
                # peft's forward must equal g * (W[t] + s dW[t]) * embed_scale
                mine = gE[None, :] * (W[tokens] + s * (A.T @ B.T)[tokens]) * spec["scale"]
                assert torch.allclose(mine, e1.double(), atol=1e-5), "embedding DoRA formula disagrees with peft"
            if "lm_head" in spec["targets"]:
                A = head.lora_A["default"].weight.double(); B = head.lora_B["default"].weight.double(); s = head.scaling["default"]
                W = (head.get_base_layer() if hasattr(head, "get_base_layer") else head).weight.double()
                norm = (W + s * (B @ A)).norm(dim=1)
                gH = head.lora_magnitude_vector["default"].weight.double() / norm
                record["head_g"] = gH.tolist()
                mine = gH[None, :] * (hid.double() @ (W + s * (B @ A)).T)
                assert torch.allclose(mine, h1.double(), atol=1e-5), "head DoRA formula disagrees with peft"
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        with open(os.path.join(d, "adapter_config.json")) as f:
            written = json.load(f)
        tensors = load_file(os.path.join(d, "adapter_model.safetensors"))
    out[name] = {
        "spec": {k: v for k, v in spec.items()},
        "config": written,
        "tokens": TOKENS,
        "tensors": {k: {"shape": list(v.shape), "data": v.double().flatten().tolist()} for k, v in tensors.items()},
        **record,
    }


def main():
    out = {"peft_version": peft.__version__, "torch_version": torch.__version__, "vocab": VOCAB, "hidden": HIDDEN, "cases": {}}
    for name, spec in CASES.items():
        build(name, spec, out["cases"])
    with open(sys.argv[1], "w") as f:
        json.dump(out, f)
    print("wrote", sys.argv[1], "peft", peft.__version__)
    for name, c in out["cases"].items():
        print(name, sorted(c["tensors"].keys()))
        hd = c["head_delta_rows"]
        print("   max|head delta|", max(abs(x) for x in hd), "embed delta present", c["embed_delta_rows"] is not None)


if __name__ == "__main__":
    main()
