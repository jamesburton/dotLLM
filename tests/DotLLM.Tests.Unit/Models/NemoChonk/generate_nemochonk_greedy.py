"""Greedy oracle for the nemochonk CPU host (#2466): llama.cpp `llama-completion --temp 0` continuations of a few plain prompts.

Usage: python -I generate_nemochonk_greedy.py <llama-completion.exe> <model.gguf> <out.json> [n_predict=48] [threads=16]

Stores llama.cpp's ACTUAL token ids, not just text: each run writes a --prompt-cache session file (magic 'ggsn', version, n_tokens, int32 ids)
holding the prompt ids (BOS included, as the vocab adds it) followed by every generated id. `prompt_ids` and `ids` come from it; `text` is the
decoded stdout, kept for reading. The C# tests teacher-force `prompt_ids + ids` and never re-encode the text.
Prompts must not end in a newline: llama.cpp's -f drops a trailing one. --ignore-eos keeps every continuation n_predict tokens long.
(--log-disable also silences the generated text, so the log goes to DEVNULL instead.) Run it once per model under the cpu-bench lock and cache
the JSON (~/.dotllm/test-cache/token-oracles/<model>/greedy.json).
"""
import json, os, re, struct, subprocess, sys, tempfile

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


def session_ids(path):
    b = open(path, "rb").read()
    magic, _version, count = struct.unpack_from("<III", b, 0)
    if magic != 0x6767736E:  # 'ggsn'
        raise SystemExit(f"{path}: not a llama.cpp session file")
    return list(struct.unpack_from(f"<{count}i", b, 12))


res = {}
for name, text in prompts.items():
    with tempfile.TemporaryDirectory() as d:
        p, s = os.path.join(d, "p.txt"), os.path.join(d, "s.bin")
        open(p, "w", encoding="utf-8", newline="").write(text)
        r = subprocess.run([exe, "-m", gguf, "-f", p, "-n", str(n), "--temp", "0", "--top-k", "1", "-no-cnv", "--no-display-prompt",
                            "--ignore-eos", "-t", threads, "-fa", "off", "--prompt-cache", s, "--prompt-cache-all"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
        # Windows text-mode stdout writes \n as \r\n; llama-completion ends its output with "\n\n" after the last token.
        gen = ansi.sub("", r.stdout.decode("utf-8", errors="replace")).replace("\r\n", "\n")
        gen = gen.split("\nllama_completion: saving final output")[0]  # --prompt-cache-all prints this to stdout
        if gen.endswith("\n\n"):
            gen = gen[:-2]
        ids = session_ids(s)
        if len(ids) <= n:
            raise SystemExit(f"{name}: session holds {len(ids)} ids, expected prompt + {n}")
        res[name] = {"prompt": text, "n_predict": n, "prompt_ids": ids[:-n], "ids": ids[-n:], "text": gen}
        print(name, len(ids) - n, "prompt ids;", ascii(gen[:80]))
json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
