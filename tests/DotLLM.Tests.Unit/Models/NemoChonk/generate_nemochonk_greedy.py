"""Greedy-text oracle for the nemochonk CPU host (#2466): llama.cpp `llama-completion --temp 0` continuations of a few plain prompts.

Usage: python -I generate_nemochonk_greedy.py <llama-completion.exe> <model.gguf> <out.json> [n_predict=48] [threads=16]

Prompts must not end in a newline: llama.cpp's -f drops a trailing one. The vocab adds BOS, so llama.cpp prepends <s> to each prompt; the C# test encodes the same prompt WITH BOS and compares the decoded greedy text.
--ignore-eos keeps every continuation n_predict tokens long. (--log-disable also silences the generated text, so the log goes to DEVNULL instead.) Run it once per model under the cpu-bench lock and cache the JSON
(~/.dotllm/test-cache/token-oracles/<model>/greedy.json).
"""
import json, os, re, subprocess, sys, tempfile

exe, gguf, out = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 48
threads = sys.argv[5] if len(sys.argv) > 5 else "16"
prompts = {
    "capital": "The capital of France is",
    "count": "Counting in English: one, two, three, four,",
    "code": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n",
    "story": "Once upon a time, in a small village by the sea, there lived",
}
ansi = re.compile(r"\x1b\[[0-9;]*m")
res = {}
for name, text in prompts.items():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "p.txt")
        open(p, "w", encoding="utf-8", newline="").write(text)
        r = subprocess.run([exe, "-m", gguf, "-f", p, "-n", str(n), "--temp", "0", "--top-k", "1", "-no-cnv", "--no-display-prompt",
                            "--ignore-eos", "-t", threads, "-fa", "off"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        # Windows text-mode stdout writes \n as \r\n; llama-completion ends its output with "\n\n" after the last token.
        gen = ansi.sub("", r.stdout.decode("utf-8", errors="replace")).replace("\r\n", "\n")
        if gen.endswith("\n\n"):
            gen = gen[:-2]
        res[name] = {"prompt": text, "n_predict": n, "text": gen}
        print(name, ascii(gen[:80]))
json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
