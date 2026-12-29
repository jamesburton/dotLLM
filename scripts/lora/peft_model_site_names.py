"""Real-peft tensor NAMES of embedding / LM-head LoRA adapters on every architecture family dotLLM hosts (#2334, #2344).

For each family a tiny model is built from the REAL HF modeling class where transformers ships one (Mamba, LFM2, Qwen3, Gemma 3 text tower, Bert), or as an nn.Module tree with the module
names read from the real checkpoint header / index / remote-code source where it does not (Olala: `model.embedding` + `lm_head`, Inkling 2: `model.llm.embed` + `model.llm.unembed`,
Nemotron-H: the Mamba `backbone.embeddings` + `lm_head` names of modeling_nemotron_h.py). peft attaches an Embedding / Linear LoRA to the embedding and head modules, `save_pretrained`
writes the file, and the tensor names + shapes are dumped. dotLLM's PeftAdapterLoader must map every one.

Run: PYTHONUTF8=1 python -I scripts/lora/peft_model_site_names.py scripts/lora/fixtures/peft_model_site_names.json
"""
import json, os, sys, tempfile
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch
from torch import nn
from safetensors.torch import load_file
import peft, transformers
from peft import LoraConfig, get_peft_model

R = 3


class Ns(nn.Module):
    pass


def custom(embed_path, head_path, vocab=23, hidden=10):
    root = Ns()
    def put(path, mod):
        parts = path.split(".")
        cur = root
        for p in parts[:-1]:
            if not hasattr(cur, p):
                setattr(cur, p, Ns())
            cur = getattr(cur, p)
        setattr(cur, parts[-1], mod)
    put(embed_path, nn.Embedding(vocab, hidden))
    put(head_path, nn.Linear(hidden, vocab, bias=False))
    return root


def families():
    from transformers import (MambaConfig, MambaForCausalLM, Lfm2Config, Lfm2ForCausalLM, Qwen3Config, Qwen3ForCausalLM, Qwen3Model,
                              Gemma3TextConfig, Gemma3TextModel, BertConfig, BertModel, BertForMaskedLM)
    yield "mamba", MambaForCausalLM(MambaConfig(vocab_size=23, hidden_size=16, num_hidden_layers=1, state_size=4)), ["embeddings", "lm_head"], 23, 16
    yield "lfm2", Lfm2ForCausalLM(Lfm2Config(vocab_size=23, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                             layer_types=["conv", "full_attention"], tie_word_embeddings=False)), ["embed_tokens", "lm_head"], 23, 16
    yield "qwen3", Qwen3ForCausalLM(Qwen3Config(vocab_size=23, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                                tie_word_embeddings=False)), ["embed_tokens", "lm_head"], 23, 16
    yield "qwen3_tower_bare", Qwen3Model(Qwen3Config(vocab_size=23, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8)), ["embed_tokens"], 23, 16
    yield "gemma3_text_tower_bare", Gemma3TextModel(Gemma3TextConfig(vocab_size=23, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                                                  head_dim=8, layer_types=["full_attention"])), ["embed_tokens"], 23, 16
    yield "bert", BertModel(BertConfig(vocab_size=23, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32)), ["word_embeddings"], 23, 16
    yield "bert_mlm", BertForMaskedLM(BertConfig(vocab_size=23, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32)), ["word_embeddings"], 23, 16
    # Remote-code families: names from the real checkpoint headers (Olala-v1.0-mini-7A1B model.safetensors, Inkling-2-Mini safetensors index, Nemotron-H modeling code).
    yield "olala", custom("model.embedding", "lm_head"), ["embedding", "lm_head"], 23, 10
    yield "inkling2", custom("model.llm.embed", "model.llm.unembed"), ["embed", "unembed"], 23, 10
    yield "nemotron_h", custom("backbone.embeddings", "lm_head"), ["embeddings", "lm_head"], 23, 10
    yield "mamba3", custom("backbone.embeddings", "lm_head"), ["embeddings", "lm_head"], 23, 10
    yield "qwen35_multimodal", custom("model.language_model.embed_tokens", "lm_head"), ["embed_tokens", "lm_head"], 23, 10


def main():
    out = {"peft_version": peft.__version__, "transformers_version": transformers.__version__, "rank": R, "families": {}}
    for name, model, targets, vocab, hidden in families():
        torch.manual_seed(1)
        cfg = LoraConfig(target_modules=targets, r=R, lora_alpha=6, init_lora_weights=False, lora_dropout=0.0)
        pm = get_peft_model(model, cfg)
        with tempfile.TemporaryDirectory() as d:
            pm.save_pretrained(d)
            t = load_file(os.path.join(d, "adapter_model.safetensors"))
        out["families"][name] = {"vocab": vocab, "hidden": hidden, "tensors": {k: list(v.shape) for k, v in t.items()}}
        print(name, sorted(t))
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
