"""Greedy-text oracle for JetBrains Mellum 2.1 (issue #2504) from llama.cpp's CPU backend.

Runs `llama-completion` (-dev none, temp 0, top-k 1) on a few prompts and writes greedy.json next to the KL files in
~/.dotllm/test-cache/token-oracles/mellum21/:  {name: {prompt, prompt_ids, n_predict, text, build}}.
`prompt_ids` come from `llama-tokenize` (no BOS: add_bos_token = false); `text` is llama.cpp's generated continuation.

    python -I tools/mellum21-oracle/generate_mellum21_greedy.py --bin C:/Development/llama.cpp-nemochonk/build/bin --model <gguf> --out <dir>
"""
import argparse, json, os, subprocess, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--corpus", default=os.path.expanduser("~/.dotllm/test-cache/corpora/wikitext-2-raw/wiki.test.lf.raw"))
ap.add_argument("--n", type=int, default=48)
a = ap.parse_args()

long_text = open(a.corpus, encoding="utf-8", newline="").read()[20000:27000]
prompts = {
    "capital": "The capital of France is",
    "code": 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""',
    "code_sql": "-- Return the ten customers with the highest total order value\nSELECT",
    "story": "Once upon a time, in a small village by the sea,",
    "long_wiki": long_text + "\n\nIn summary, the passage above",
}
exe = lambda n: os.path.join(a.bin, n + ".exe")
ver = subprocess.run([exe("llama-completion"), "--version"], capture_output=True, text=True).stderr.strip().splitlines()
build = " ".join(l for l in ver if l.startswith("version:"))
res = {}
for name, prompt in prompts.items():
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="") as f:
        f.write(prompt); pf = f.name
    tok = subprocess.run([exe("llama-tokenize"), "-m", a.model, "-f", pf, "--ids", "--no-bos", "--no-escape", "--log-disable"], capture_output=True, text=True, encoding="utf-8")
    ids = json.loads(tok.stdout.strip().splitlines()[-1])
    r = subprocess.run([exe("llama-completion"), "-m", a.model, "-dev", "none", "-no-cnv", "--temp", "0", "--top-k", "1", "-s", "1",
                        "-n", str(a.n), "-f", pf, "--no-display-prompt", "--no-warmup", "-c", "4096", "--color", "off", "--no-escape"],
                       capture_output=True, text=True, encoding="utf-8")
    text = r.stdout
    os.unlink(pf)
    print(name, len(ids), "prompt ids;", repr(text[:80]))
    res[name] = {"prompt": prompt, "prompt_ids": ids, "n_predict": a.n, "text": text, "build": build}
json.dump(res, open(os.path.join(a.out, "greedy.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
