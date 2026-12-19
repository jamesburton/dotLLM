"""Golden ids for the nemotron_h add_bos_token behaviour (#2432): llama.cpp `llama-tokenize` on vocab-only GGUFs (KV block only, tensor_count 0).

Usage: python -I generate_nemotron_h_bos_cases.py <llama-tokenize.exe> <out.json> name=<vocab-only.gguf> [name=<vocab-only.gguf> ...]

Models used: nano9bv2 (nemotron_h, tekken, add_bos_token=1), nano4b (nemotron_h, pixtral, add_bos_token=1), lightning (nemotron_h_moe, pixtral, add_bos_token=0).
`ids` = --no-bos; `idsDefault` = llama.cpp's own default (BOS iff the file says add_bos_token). Control tokens are parsed.
"""
import json, os, subprocess, sys, tempfile

exe, out = sys.argv[1], sys.argv[2]
models = dict(a.split("=", 1) for a in sys.argv[3:])
texts = ["Hello 1234", "The quick brown fox, 3.14159 jumps.\n\ndef f(x):\n    return x*2", "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", "a", "<s>Hello"]


def tok(gguf, text, bos):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.txt")
        open(p, "w", encoding="utf-8", newline="").write(text)
        args = [exe, "-m", gguf, "--file", p, "--ids", "--log-disable"] + ([] if bos else ["--no-bos"])
        r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8")
        return json.loads(r.stdout.strip())


res = {}
for name, g in models.items():
    res[name] = [{"text": t, "ids": tok(g, t, False), "idsDefault": tok(g, t, True)} for t in texts]
json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
print({k: [len(c["ids"]) for c in v] for k, v in res.items()})
