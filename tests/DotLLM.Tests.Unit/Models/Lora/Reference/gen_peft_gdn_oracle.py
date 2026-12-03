"""Reference oracle for the dotLLM PEFT GDN loader (#2143, PeftGdnRealOracleTests): a tiny random Qwen3.5-MoE (HF transformers), a real PEFT LoRA adapter over linear_attn / shared expert /
attention, reference logits with and without the adapter, and the llama.cpp-converted F32 GGUF of the same model.

Environment (never system Python): uv venv; uv pip install --index-url https://download.pytorch.org/whl/cpu torch; uv pip install transformers peft gguf safetensors numpy sentencepiece
(measured with torch 2.15.0+cpu, transformers 5.25.1, peft 0.22.0). LLCPP = a directory holding llama.cpp's convert_hf_to_gguf.py, conversion/ and gguf-py/ (master, 2026-12-03).
Usage: python gen_peft_gdn_oracle.py OUT LLCPP [moe|dense] (OUT/<kind> is written; run once per kind); then copy OUT/{adapter,model-f32.gguf,base_logits.npy,adapted_logits.npy,reference.json} to ~/.dotllm/test-cache/peft-gdn-oracle
and run with DOTLLM_PEFT_GDN_ORACLE=1. The tokenizer files (Qwen/Qwen3.5-0.8B, a few MB) are only needed so that the converter accepts the vocab."""
import json, os, subprocess, sys
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM, Qwen3_5TextConfig, Qwen3_5ForCausalLM
from peft import LoraConfig, get_peft_model

KIND = sys.argv[3] if len(sys.argv) > 3 else 'moe'
OUT = os.path.join(sys.argv[1], KIND)
LLCPP = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(1234)

hf_dir = os.path.join(OUT, 'hf')
os.makedirs(hf_dir, exist_ok=True)
common = dict(
    vocab_size=248320, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=6,
    initializer_range=0.08, layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'], max_position_embeddings=256,
    rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.25, 'mrope_section': [1, 1, 0], 'mrope_interleaved': True},
    eos_token_id=248046, bos_token_id=248044,
)
if KIND == 'moe':
    cfg = Qwen3_5MoeTextConfig(**common, moe_intermediate_size=24, shared_expert_intermediate_size=20, num_experts=4, num_experts_per_tok=2)
    model = Qwen3_5MoeForCausalLM(cfg).float().eval()
else:
    cfg = Qwen3_5TextConfig(**common, intermediate_size=48)
    model = Qwen3_5ForCausalLM(cfg).float().eval()
with torch.no_grad():
    # visible, non-degenerate norms and gates
    for n, p in model.named_parameters():
        if n.endswith('norm.weight') or n.endswith('layernorm.weight'):
            p.add_(torch.randn_like(p) * 0.05)
model.save_pretrained(hf_dir, safe_serialization=True)
for f in ['tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'generation_config.json', 'chat_template.jinja', 'special_tokens_map.json']:
    try:
        src = hf_hub_download('Qwen/Qwen3.5-0.8B', f)
        import shutil
        shutil.copy(src, os.path.join(hf_dir, f))
    except Exception as e:  # optional files
        print('skip', f, type(e).__name__)

ids = [3, 1717, 25, 400, 9, 77, 12345, 2, 65000, 31, 7, 190]
x = torch.tensor([ids])
with torch.no_grad():
    base = model(x).logits[0].float().numpy()

targets = ['in_proj_qkv', 'in_proj_z', 'in_proj_a', 'in_proj_b', 'out_proj', 'q_proj', 'k_proj', 'v_proj', 'o_proj']
target_parameters = None
if KIND == 'moe':
    targets += ['shared_expert.gate_proj', 'shared_expert.up_proj', 'shared_expert.down_proj', 'shared_expert_gate']
    # the short names peft documents: the router weight and the fused expert parameters (gate_up_proj [E, 2I, H], down_proj [E, H, I])
    target_parameters = ['mlp.gate.weight', 'mlp.experts.gate_up_proj', 'mlp.experts.down_proj']
else:
    targets += ['gate_proj', 'up_proj', 'down_proj']
lcfg = LoraConfig(r=3, lora_alpha=6, target_modules=targets, target_parameters=target_parameters, init_lora_weights=False, lora_dropout=0.0, task_type='CAUSAL_LM')
pm = get_peft_model(model, lcfg)
g = torch.Generator().manual_seed(77)
with torch.no_grad():
    for n, p in pm.named_parameters():
        if 'lora_A' in n:
            p.copy_(torch.randn(p.shape, generator=g) * 0.25)
        elif 'lora_B' in n:
            p.copy_(torch.randn(p.shape, generator=g) * 0.25)
pm.eval()
with torch.no_grad():
    adapted = pm(x).logits[0].float().numpy()
adir = os.path.join(OUT, 'adapter')
pm.save_pretrained(adir)
names = sorted(n for n, _ in pm.named_parameters() if 'lora_' in n)
print('lora tensors', len(names))
print('\n'.join(names[:8]))
print('effect max|adapted-base| =', float(np.abs(adapted - base).max()), 'base absmax', float(np.abs(base).max()))

keep = slice(len(ids) - 3, len(ids))  # the last 3 positions, full vocab
np.save(os.path.join(OUT, 'base_logits.npy'), base[keep])
np.save(os.path.join(OUT, 'adapted_logits.npy'), adapted[keep])
json.dump({'ids': ids, 'vocab': cfg.vocab_size, 'rank': 3, 'alpha': 6, 'targets': targets, 'target_parameters': target_parameters, 'kind': KIND}, open(os.path.join(OUT, 'reference.json'), 'w'))

gguf = os.path.join(OUT, 'model-f32.gguf')
env = dict(os.environ)
env['PYTHONPATH'] = os.pathsep.join([LLCPP, os.path.join(LLCPP, 'gguf-py')])
# llama.cpp master merges attn_qkv+attn_gate and ssm_beta+ssm_alpha for the dense qwen35 arch (attn_qkv_gate, ssm_beta_alpha), which dotLLM's dense hybrid loader does not read yet: convert with the
# merge disabled (the layout llama.cpp wrote before the merge). The MoE arch is unaffected.
script = ("import sys, runpy; sys.path[:0] = [%r, %r]; import conversion.qwen as q; q.Qwen3_5TextModel._SHARED_INPUT_MERGES = (); "
          "sys.argv = ['convert_hf_to_gguf.py', %r, '--outfile', %r, '--outtype', 'f32', '--no-mtp']; runpy.run_path(%r, run_name='__main__')"
          % (LLCPP, os.path.join(LLCPP, 'gguf-py'), hf_dir, gguf, os.path.join(LLCPP, 'convert_hf_to_gguf.py')))
r = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, cwd=LLCPP, env=env)
print(r.stdout[-1500:], r.stderr[-2500:])
print('gguf', os.path.exists(gguf))
