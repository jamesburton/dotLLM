"""Reference oracle for the PEFT q/k row permutation on llama.cpp-converted GGUF bases (#2200, PeftRopePermuteRealOracleTests).

llama.cpp's convert_hf_to_gguf.py permutes the rows of q_proj / k_proj for the Llama family (LlamaModel.undo_permute = True: HF rotate_half order ->
the interleaved order llama.cpp's NORM RoPE consumes), and convert_lora_to_gguf.py applies the same permutation to lora_B. A Hugging Face PEFT
directory loaded straight onto such a GGUF must have its q/k lora_B rows permuted the same way. This script builds, per KIND:
  llama  - a tiny random LlamaForCausalLM (4 heads, 2 KV heads, head_dim 16): the affected kind (llama.cpp arch "llama", NORM rope, permuted q/k)
  qwen3  - a tiny random Qwen3ForCausalLM of the same shape: the control (arch "qwen3", NEOX rope, HF row order kept)
  llama_dora - the llama base again with a DoRA adapter (use_dora=True, magnitudes moved off their init); PEFT directory only
a real peft LoRA (rank 4, random factors) on q/k/v/o, the transformers + peft logits with and without the adapter, the F32 GGUF made by llama.cpp's
own convert_hf_to_gguf.py, and the adapter GGUF made by llama.cpp's own convert_lora_to_gguf.py.

Environment (never system Python): a uv venv with torch (CPU), transformers, peft, safetensors, numpy, sentencepiece (measured with torch 2.15.0+cpu,
transformers 5.25.1, peft 0.22.0, sentencepiece 0.2.3; the llama converter imports sentencepiece even for a BPE vocab); gguf comes from LLCPP/gguf-py.
An existing PYTHONPATH is passed through to the converters. LLCPP = a directory holding llama.cpp's convert_hf_to_gguf.py, conversion/ and
gguf-py/ (master, 2026-12-03); LORACONV = llama.cpp's convert_lora_to_gguf.py of the same revision.
Usage: python gen_peft_rope_permute_oracle.py OUT LLCPP LORACONV [llama|qwen3|llama_dora]   (OUT/<kind> is written; run once per kind)
then copy OUT/<kind>/{adapter,adapter-f32.gguf,model-f32.gguf,base_logits.npy,adapted_logits.npy,reference.json} (and, for llama, hf/config.json +
hf/model.safetensors: the safetensors base for the adapter-GGUF-on-HF-order arm) to ~/.dotllm/test-cache/peft-rope-permute-oracle/<kind> and run with DOTLLM_PEFT_ROPE_PERMUTE_ORACLE=1.
The tokenizer files (HuggingFaceTB/SmolLM2-135M, Qwen/Qwen3-0.6B; a few MB) are only needed so that the converter accepts the vocab.
"""
import json, os, shutil, subprocess, sys
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
from peft import LoraConfig, get_peft_model

OUT_ROOT, LLCPP, LORACONV = sys.argv[1], sys.argv[2], sys.argv[3]
KIND = sys.argv[4] if len(sys.argv) > 4 else 'llama'
OUT = os.path.join(OUT_ROOT, KIND)
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(2200)

hf_dir = os.path.join(OUT, 'hf')
os.makedirs(hf_dir, exist_ok=True)
shape = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
             max_position_embeddings=256, rms_norm_eps=1e-6, initializer_range=0.08, tie_word_embeddings=False)
DORA = KIND == 'llama_dora'   # the affected base again (same seed, same weights) with a DoRA adapter
if KIND in ('llama', 'llama_dora'):
    tok_repo, vocab = 'HuggingFaceTB/SmolLM2-135M', 49152
    cfg = LlamaConfig(vocab_size=vocab, rope_theta=10000.0, bos_token_id=1, eos_token_id=2, **shape)
    model = LlamaForCausalLM(cfg)
elif KIND == 'qwen3':
    tok_repo, vocab = 'Qwen/Qwen3-0.6B', 151936
    cfg = Qwen3Config(vocab_size=vocab, rope_theta=10000.0, bos_token_id=151643, eos_token_id=151645, **shape)
    model = Qwen3ForCausalLM(cfg)
else:
    raise SystemExit('unknown kind ' + KIND)
model = model.float().eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        if n.endswith('norm.weight'):
            p.add_(torch.randn_like(p) * 0.05)
model.save_pretrained(hf_dir, safe_serialization=True)
for f in ['tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'special_tokens_map.json', 'generation_config.json']:
    try:
        shutil.copy(hf_hub_download(tok_repo, f), os.path.join(hf_dir, f))
    except Exception as e:  # optional files
        print('skip', f, type(e).__name__)

# 16 tokens: the RoPE phase difference between pairings grows with position, so the late positions see it clearly
ids = [5, 311, 4096, 77, 1200, 9, 31000, 42, 18, 2048, 600, 13, 7777, 250, 3, 40000]
x = torch.tensor([ids])
with torch.no_grad():
    base = model(x).logits[0].float().numpy()

targets = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=targets, init_lora_weights=False, lora_dropout=0.0, task_type='CAUSAL_LM', use_dora=DORA)
pm = get_peft_model(model, lcfg)
g = torch.Generator().manual_seed(2201)
with torch.no_grad():
    for n, p in pm.named_parameters():
        if 'lora_A' in n or 'lora_B' in n:
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
        elif 'lora_magnitude_vector' in n:   # DoRA: move m off its init (the weight-row norms) so the per-row scale is not ~1
            p.mul_(1.0 + torch.randn(p.shape, generator=g) * 0.3)
pm.eval()
with torch.no_grad():
    adapted = pm(x).logits[0].float().numpy()
adir = os.path.join(OUT, 'adapter')
pm.save_pretrained(adir)
print('effect max|adapted-base| =', float(np.abs(adapted - base).max()), 'base absmax', float(np.abs(base).max()))

keep = slice(len(ids) - 4, len(ids))  # the last 4 positions, full vocab
np.save(os.path.join(OUT, 'base_logits.npy'), base[keep])
np.save(os.path.join(OUT, 'adapted_logits.npy'), adapted[keep])
json.dump({'ids': ids, 'vocab': vocab, 'rank': 4, 'alpha': 8, 'targets': targets, 'kind': KIND, 'dora': DORA}, open(os.path.join(OUT, 'reference.json'), 'w'))

env = dict(os.environ)
env['PYTHONPATH'] = os.pathsep.join([LLCPP, os.path.join(LLCPP, 'gguf-py')] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
env['NO_LOCAL_GGUF'] = '1'
gguf = os.path.join(OUT, 'model-f32.gguf')
r = subprocess.run([sys.executable, os.path.join(LLCPP, 'convert_hf_to_gguf.py'), hf_dir, '--outfile', gguf, '--outtype', 'f32'],
                   capture_output=True, text=True, cwd=LLCPP, env=env)
print(r.stdout[-800:], r.stderr[-1500:])
agguf = os.path.join(OUT, 'adapter-f32.gguf')
if DORA:   # convert_lora_to_gguf.py has no DoRA; the PEFT directory is the only form
    print('gguf', os.path.exists(gguf)); sys.exit(0)
r = subprocess.run([sys.executable, LORACONV, '--base', hf_dir, '--outfile', agguf, '--outtype', 'f32', adir],
                   capture_output=True, text=True, cwd=LLCPP, env=env)
print(r.stdout[-800:], r.stderr[-1500:])
print('gguf', os.path.exists(gguf), 'adapter gguf', os.path.exists(agguf))
