"""Reference oracle for PEFT per-module rank / alpha / rsLoRA resolution (dotLLM #2172).

Builds tiny PEFT adapters with the REAL `peft` library (rsLoRA, rank_pattern, alpha_pattern, in several combinations), saves them with
`save_pretrained`, re-writes adapter_config.json with the pattern keys in a CHOSEN order (peft itself writes `sort_keys=True`, so a config
that was not written by peft can carry any order and peft honours the file order on load), reloads them with `PeftModel.from_pretrained`
and dumps, per module, the factors it actually loaded and `LoraLayer.get_delta_weight("default")` (scaling * B @ A) - the number a merge
would add to the base weight. The C# test (PeftRankScaleOracleTests) rebuilds adapter_model.safetensors from the dumped factors, loads
it with PeftAdapterLoader and compares its own per-site delta (scale * A_up @ B_down) with peft's.

Run (read-only use of an existing venv that has torch + peft; nothing is installed; CPU only):
  HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python -I scripts/lora/peft_rank_scale_oracle.py scripts/lora/fixtures/peft_rank_scale_oracle.json

Reference: peft 0.18.1 tuners/lora/model.py:187-190, utils/other.py:1410-1418 (get_pattern_key), tuners/lora/layer.py:200-203.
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
from peft import LoraConfig, PeftModel, get_peft_model

HIDDEN, INTER, LAYERS = 8, 12, 2


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.ModuleDict({n: nn.Linear(HIDDEN, HIDDEN, bias=False) for n in ("q_proj", "k_proj", "v_proj", "o_proj")})
        self.mlp = nn.ModuleDict({
            "gate_proj": nn.Linear(HIDDEN, INTER, bias=False),
            "up_proj": nn.Linear(HIDDEN, INTER, bias=False),
            "down_proj": nn.Linear(INTER, HIDDEN, bias=False),
        })


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block() for _ in range(LAYERS)])


class Tiny(nn.Module):
    """Module names match a HF causal LM: model.layers.N.self_attn.q_proj ... so tensor names carry the real key shape."""
    def __init__(self):
        super().__init__()
        self.model = Inner()


TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Each case: name -> (LoraConfig kwargs, pattern order to write into the file).
# rank_pattern / alpha_pattern dicts are written to the file in the order given here (NOT sorted).
CASES = {
    # rsLoRA, uniform rank: scale alpha / sqrt(r) = 6 / 2 = 3 (plain would be 1.5).
    "rslora_uniform": dict(r=4, lora_alpha=6, use_rslora=True),
    # Plain scale with rank_pattern + alpha_pattern. Order matters: for layer-0 q_proj BOTH "self_attn.q_proj" and "q_proj" match; the first in file order wins (5).
    # "proj" must match NOTHING (the preceding character must be a dot or the start, so it is not a suffix match of q_proj / k_proj ...).
    # "layers.1.mlp.down_proj" is a regex key that also reaches layer-1 down_proj only. alpha_pattern gives v_proj its own (fractional) alpha.
    "patterns_plain": dict(
        r=2, lora_alpha=4, use_rslora=False,
        rank_pattern=[("self_attn.q_proj", 5), ("q_proj", 3), ("proj", 7), ("layers.1.mlp.down_proj", 4), ("(gate|up)_proj", 1)],
        alpha_pattern=[("v_proj", 12.5), ("layers.0.self_attn.o_proj", 9), ("proj", 99)],
    ),
    # The same keys in the opposite order: "q_proj" now wins for layer-0 q_proj (3), proving first-match-in-file-order, not longest / last.
    "patterns_reordered": dict(
        r=2, lora_alpha=4, use_rslora=False,
        rank_pattern=[("q_proj", 3), ("self_attn.q_proj", 5), ("proj", 7), ("layers.1.mlp.down_proj", 4), ("(gate|up)_proj", 1)],
        alpha_pattern=[("proj", 99), ("v_proj", 12.5), ("layers.0.self_attn.o_proj", 9)],
    ),
    # rsLoRA together with both patterns: alpha / sqrt(r_site) with the RESOLVED r and alpha.
    "patterns_rslora": dict(
        r=3, lora_alpha=5, use_rslora=True,
        rank_pattern=[("q_proj", 6), ("down_proj", 2)],
        alpha_pattern=[("q_proj", 7.5)],
    ),
}


def build_case(name, spec, out):
    torch.manual_seed(1234 + len(name))
    base = Tiny()
    kw = {k: v for k, v in spec.items() if k not in ("rank_pattern", "alpha_pattern")}
    rank_pattern = dict(spec.get("rank_pattern", []))
    alpha_pattern = dict(spec.get("alpha_pattern", []))
    cfg = LoraConfig(target_modules=TARGETS, init_lora_weights=False, lora_dropout=0.0,
                     rank_pattern=rank_pattern, alpha_pattern=alpha_pattern, **kw)
    model = get_peft_model(base, cfg)
    # Random, NON-zero A and B (init_lora_weights=False draws both from the default init, but force a known distribution so no site is accidentally tiny).
    g = torch.Generator().manual_seed(99)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = (torch.randn(p.shape, generator=g) * 0.5).float()
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        cfg_path = os.path.join(d, "adapter_config.json")
        with open(cfg_path) as f:
            written = json.load(f)
        # Re-write the pattern objects in the intended (unsorted) order; peft reads them in file order.
        written["rank_pattern"] = {k: v for k, v in spec.get("rank_pattern", [])}
        written["alpha_pattern"] = {k: v for k, v in spec.get("alpha_pattern", [])}
        with open(cfg_path, "w") as f:
            json.dump(written, f, indent=2)          # NOT sort_keys: keep our order
        tensors = load_file(os.path.join(d, "adapter_model.safetensors"))
        reloaded = PeftModel.from_pretrained(Tiny(), d)
        deltas = {}
        for mod_name, mod in reloaded.named_modules():
            if hasattr(mod, "get_delta_weight") and hasattr(mod, "lora_A") and "default" in mod.lora_A:
                key = mod_name.replace("base_model.model.", "", 1)
                deltas[key] = {
                    "rank": int(mod.r["default"]),
                    "alpha": float(mod.lora_alpha["default"]),
                    "scaling": float(mod.scaling["default"]),
                    "delta_shape": list(mod.get_delta_weight("default").shape),
                    "delta": mod.get_delta_weight("default").detach().double().flatten().tolist(),
                }
        out[name] = {
            "config": written,
            "tensors": {k: {"shape": list(v.shape), "data": v.double().flatten().tolist()} for k, v in tensors.items()},
            "modules": deltas,
        }


def main():
    out_path = sys.argv[1]
    out = {"peft_version": peft.__version__, "torch_version": torch.__version__, "hidden": HIDDEN, "intermediate": INTER, "layers": LAYERS, "cases": {}}
    for name, spec in CASES.items():
        build_case(name, spec, out["cases"])
    with open(out_path, "w") as f:
        json.dump(out, f)
    print("wrote", out_path, "peft", peft.__version__)
    for name, c in out["cases"].items():
        print(name, {k: (v["rank"], round(v["scaling"], 6)) for k, v in c["modules"].items()})


if __name__ == "__main__":
    main()
