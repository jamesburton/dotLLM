"""Golden token ids for Nemotron-Labs Cascade-3 (#2432): llama.cpp `llama-tokenize` on the real GGUF vocabulary AND the HF tokenizer.json.

Usage: python -I generate_cascade3_tokenizer_cases.py <llama-tokenize.exe> <vocab-only.gguf> <tokenizer.json> <out.json>

The GGUF can be vocab-only (KV block of the community cascade-3-Q4_K_M.gguf, tensor_count 0). tokenizer.ggml.pre = "tekken", add_bos_token = true.
Each case is tokenized with --no-bos --no-parse-special (`ids`; `hfIds` is HF encode(add_special_tokens=False)), with --no-parse-special WITH
the BOS llama.cpp adds (`idsBos`), and with control-token parsing on (`idsParse`). llama.cpp still matches USER_DEFINED tokens (<think>, <tool_call>, ...)
under --no-parse-special; dotLLM's control-token guard (#1339) does not, so `ids` and `idsParse` differ only on those spellings. `special` cases parse control tokens. The strings contain what separates tekken from pixtral/llama3/default:
multi-digit numbers (tekken splits every digit; llama3 groups 3), CamelCase, '/' after punctuation, CR/LF runs, whitespace runs, code.
"""
import json, os, subprocess, sys, tempfile
from tokenizers import Tokenizer

exe, gguf, tj, out = sys.argv[1:5]
hf = Tokenizer.from_file(tj)
cases = [
    ("plain", "The quick brown fox jumps over the lazy dog."),
    ("digits_groups", "In 1969 there were 12345678 reasons and 1,234,567.89 more; 007, 0, 10, 100, 1000, 3.14159."),
    ("contractions", "I'm sure it's fine; they'll say we've won, she'd agree, don't STOP, I'M HERE."),
    ("camel_and_caps", "camelCaseWord HTTPServerError XMLHttpRequest snake_case_word ALLCAPS Title Case getURLFromHTMLString"),
    ("slash_after_punct", "a//b /usr/local/bin ..//x !/ ?/ end.\nnext/\r\nline"),
    ("whitespace_runs", "a  b   c    d\t\te \n\nf\n \n  g      \r\nh  "),
    ("leading_trailing_space", "   leading and trailing   "),
    ("crlf", "line1\r\nline2\r\n\r\nline3\rline4\n\nline5\n"),
    ("code", "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a  # [0, 1, 1, 2]\n"),
    ("code_cpp", "#include <vector>\nint main() {\n\tstd::vector<int> v{1,2,3};\n\tfor (auto& x : v) x *= 42;\n\treturn v[0]>=1 ? 0x1F : -1;\n}\n"),
    ("json", '{"name": "get_weather", "arguments": {"city": "Paris", "days": 10, "units": ["c", "f"]}}'),
    ("punctuation", "Wait... what?! (really) [yes] {no} <tag> a/b\\c |pipe| $5.00 100% #hash @at ~tilde ^caret `tick`"),
    ("unicode_latin", "Caf\u00e9 na\u00efve fa\u00e7ade \u00dcber stra\u00dfe \u0141\u00f3d\u017a Dvo\u0159\u00e1k"),
    ("unicode_scripts", "\u0414\u043e\u0431\u0440\u044b\u0439 \u0434\u0435\u043d\u044c \u03b1\u03b2\u03b3 \u0645\u0631\u062d\u0628\u0627 \u05e9\u05dc\u05d5\u05dd \u0939\u093f\u0928\u094d\u0926\u0940 \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"),
    ("cjk", "\u6771\u4eac\u306f\u65e5\u672c\u306e\u9996\u90fd\u3067\u3059\u3002\u4eba\u53e3\u306f\u7d041400\u4e07\u4eba\u3002\u3053\u3093\u306b\u3061\u306f\u4e16\u754c\uff01\uc548\ub155\ud558\uc138\uc694"),
    ("combining_marks", "e\u0301 a\u0308 \u00e9 n\u0303 \u0915\u094d\u0937"),
    ("emoji", "ok \U0001f600 \U0001f680\U0001f680 family: \U0001f468\u200d\U0001f469\u200d\U0001f467 flag: \U0001f1eb\U0001f1f7"),
    ("numbers_unicode", "\u0661\u0662\u0663 \u2460\u2461 \u00bd \u00b2 \uff11\uff12\uff13 1\u20442"),
    ("urls_paths", "https://example.com/a/b?c=d&e=f#frag C:\\Users\\me\\file.txt /usr/local/bin"),
    ("single_space", " "),
    ("single_char", "a"),
    ("repeated", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ........ -------- ========"),
    ("long_word", "Pneumonoultramicroscopicsilicovolcanoconiosis antidisestablishmentarianism"),
    ("special_spelling_as_text", "<|im_start|>user\nHi<|im_end|> <think></think> <s> </s> [INST] <tool_call>"),
    ("tool_xml", "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"),
]
special = [
    ("special_chat", "<|im_start|>user\nHi 42<|im_end|>\n<|im_start|>assistant\n<think>"),
    ("special_think_tool", "<think></think><tool_call>\n</tool_call><tool_response>\nx\n</tool_response>"),
    ("special_bos_in_text", "<s>Hello</s>"),
]


def tokenize(text, parse_special, bos):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.txt")
        open(p, "w", encoding="utf-8", newline="").write(text)
        args = [exe, "-m", gguf, "--file", p, "--ids", "--log-disable"]
        if not bos:
            args.append("--no-bos")
        if not parse_special:
            args.append("--no-parse-special")
        r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8")
        line = r.stdout.strip()
        return json.loads(line) if line else []


res = []
for name, text in cases:
    res.append({"name": name, "text": text, "ids": tokenize(text, False, False), "idsBos": tokenize(text, False, True), "idsParse": tokenize(text, True, False),
                "hfIds": hf.encode(text, add_special_tokens=False).ids, "parseSpecial": False})
for name, text in special:
    res.append({"name": name, "text": text, "ids": tokenize(text, True, False), "idsBos": tokenize(text, True, True), "idsParse": tokenize(text, True, False),
                "hfIds": hf.encode(text, add_special_tokens=False).ids, "parseSpecial": True})
json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
bad = [c["name"] for c in res if c["ids"] != c["hfIds"]]
print(len(res), "cases; llama.cpp != HF on:", bad)
