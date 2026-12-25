"""Golden token ids for the JetBrains Mellum 2.1 tokenizer (#2504), produced by llama.cpp's own `llama-tokenize` on the real GGUF vocabulary.

Usage: python generate_mellum21_tokenizer_cases.py <llama-tokenize.exe> <Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf> <out.json>

llama.cpp maps tokenizer.ggml.pre = "mellum2" to the StarCoder regex pair (single digits, then GPT-2) and add_bos_token = false. Each case is tokenized with
--no-bos --no-parse-special (special-token spellings are plain text) and, for the `special` cases, with parsing enabled. The strings cover what a wrong
pre-tokenizer would get wrong: multi-digit numbers (one token per digit), code indentation, tabs, contractions, CJK, emoji and the FIM / ChatML specials.
"""
import json
import os
import subprocess
import sys
import tempfile

exe, gguf, out = sys.argv[1], sys.argv[2], sys.argv[3]
cases = [
    ("plain", "The quick brown fox jumps over the lazy dog."),
    ("digits_groups", "In 1969 there were 12345678 reasons and 1,234,567.89 more; 007, 0, 10, 100, 1000."),
    ("contractions", "I'm sure it's fine; they'll say we've won, she'd agree, you're right, don't STOP, I'M HERE, IT'S OK."),
    ("cjk_runs", "\u6771\u4eac\u306f\u65e5\u672c\u306e\u9996\u90fd\u3067\u3059\u3002\u4eba\u53e3\u306f\u7d041400\u4e07\u4eba\u3002\u3053\u3093\u306b\u3061\u306f\u4e16\u754c\uff01"),
    ("whitespace_runs", "a  b   c    d\t\te \n\nf\n \n  g      \r\nh  "),
    ("leading_trailing_space", "   leading and trailing   "),
    ("newlines", "line1\nline2\r\nline3\n\n\nline4\n"),
    ("code_python", "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a  # [0, 1, 1, 2]\n"),
    ("code_tabs", "int main() {\n\tfor (int i = 0; i < 100; ++i) {\n\t\tprintf(\"%d\\n\", i * 2 + 17);\n\t}\n\treturn 0;\n}\n"),
    ("code_rust", "fn main() -> Result<(), Box<dyn Error>> {\n    let v: Vec<u32> = (0..10).map(|x| x * x).collect();\n    println!(\"{:?}\", v);\n    Ok(())\n}"),
    ("code_idents", "import numpy as np\nclass Foo(Bar):\n    def __init__(self, x): self.x = x\nreturn self.value; function main() { console.log(\"hello\"); }"),
    ("punctuation", "Wait... what?! (really) [yes] {no} <tag> a/b\\c |pipe| $5.00 100% #hash @at ~tilde ^caret `tick`"),
    ("emoji", "ok \U0001f600 \U0001f680\U0001f680 family: \U0001f468\u200d\U0001f469\u200d\U0001f467"),
    ("mixed_scripts", "Caf\u00e9 na\u00efve \u0414\u043e\u0431\u0440\u044b\u0439 \u0434\u0435\u043d\u044c \u03b1\u03b2\u03b3 \u0645\u0631\u062d\u0628\u0627"),
    ("camel_and_caps", "camelCaseWord HTTPServerError XMLHttpRequest snake_case_word ALLCAPS Title Case"),
    ("urls_paths", "https://example.com/a/b?c=d&e=f#frag C:\\Users\\me\\file.txt /usr/local/bin"),
    ("numbers_words", "In 2024 about 1000000 people visited; version 3.14159 and 2.7.18 shipped in 1999-12-31."),
    ("single_char", "a"),
    ("long_word", "Pneumonoultramicroscopicsilicovolcanoconiosis antidisestablishmentarianism"),
]
special = [
    ("special_chat", "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    ("special_fim", "<fim_prefix>def add(a, b):\n    return <fim_suffix>\n<fim_middle>"),
    ("special_repo", "<reponame>jb/mellum<filename>src/main.py\nprint(12)<|endoftext|>"),
]


def tokenize(text, parse_special):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.txt")
        open(p, "w", encoding="utf-8", newline="").write(text)
        args = [exe, "-m", gguf, "--file", p, "--ids", "--no-bos", "--no-escape", "--log-disable"]
        if not parse_special:
            args.append("--no-parse-special")
        r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8")
        line = r.stdout.strip()
        return json.loads(line) if line else []


res = []
for name, text in cases:
    res.append({"name": name, "text": text, "ids": tokenize(text, False), "parseSpecial": False})
for name, text in special:
    res.append({"name": name, "text": text, "ids": tokenize(text, True), "parseSpecial": True})
json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
print(len(res), [len(c["ids"]) for c in res])
