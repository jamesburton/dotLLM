"""Golden token ids for Mistral 5 Nano (nemochonk, #2466): llama.cpp `llama-tokenize` (master bbc3aab) on the real GGUF vocabulary.

Usage: python -I generate_nemochonk_tokenizer_cases.py <llama-tokenize.exe> <model-or-vocab-only.gguf> <out.json> [<vocab-only-out.gguf>]

tokenizer.ggml.pre = "tekken-num3" (tekken words + digit runs split into right-aligned groups of three), add_bos_token = true, 262,144 tokens.
With a 4th argument the script also writes a vocab-only GGUF (every KV pair, no tensors; ~15 MB) that the C# tests read instead of the 55 GB model
(~/.dotllm/test-cache/nemochonk-vocab/nemochonk-vocab-only.gguf). Each case is tokenized with --no-bos --no-parse-special (`ids`), with the BOS llama.cpp adds
(`idsBos`), and with control-token parsing on (`idsParse`). The strings contain what separates tekken-num3 from tekken / pixtral (llama3) / default:
digit runs of length 4, 5 and 7 (lengths 3 and 6 cannot tell right-aligned from left-aligned triples), non-ASCII capitals, CamelCase, CR/LF, code,
and the chat template's control tokens.
"""
import json, os, subprocess, sys, tempfile

exe, gguf, out = sys.argv[1:4]
if len(sys.argv) > 4:
    sys.path.insert(0, os.path.join(os.path.dirname(exe), "..", "..", "gguf-py"))
    from gguf import GGUFReader, GGUFWriter, GGUFValueType
    r = GGUFReader(gguf)
    w = GGUFWriter(sys.argv[4], r.fields["general.architecture"].contents())
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY:
            w.add_key_value(k, f.contents(), t, sub_type=f.types[-1])
        else:
            w.add_key_value(k, f.contents(), t)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    gguf = sys.argv[4]

cases = [
    ("plain", "The quick brown fox jumps over the lazy dog."),
    ("digits_groups", "In 1969 there were 12345678 reasons and 1,234,567.89 more; 007, 0, 10, 100, 1000, 3.14159."),
    ("digit_runs_4_5_7", "1234 12345 1234567 98765 4321 7654321 10000 99999"),
    ("digit_runs_all", "1 12 123 1234 12345 123456 1234567 12345678 123456789 1234567890"),
    ("digits_in_words", "x86_64 v1234 abc12345def H2O 3D 2026-12-23T22:42:31Z +44 7911 123456"),
    ("contractions", "I'm sure it's fine; they'll say we've won, she'd agree, don't STOP, I'M HERE."),
    ("camel_and_caps", "camelCaseWord HTTPServerError XMLHttpRequest snake_case_word ALLCAPS Title Case getURLFromHTMLString"),
    ("unicode_caps", "\u00c9COLE \u00dcBER \u0391\u0398\u0397\u039d\u0391 \u00c9cole \u00dcber \u0391\u03b8\u03ae\u03bd\u03b1 \u00c0LA\u00c7ARTE na\u00efve \u0141\u00d3D\u0179 \u0130stanbul \u0110AKOVO"),
    ("unicode_latin", "Caf\u00e9 na\u00efve fa\u00e7ade \u00dcber stra\u00dfe \u0141\u00f3d\u017a Dvo\u0159\u00e1k"),
    ("slash_after_punct", "a//b /usr/local/bin ..//x !/ ?/ end.\nnext/\r\nline"),
    ("whitespace_runs", "a  b   c    d\t\te \n\nf\n \n  g      \r\nh  "),
    ("crlf", "line1\r\nline2\r\n\r\nline3\rline4\n\nline5\n"),
    ("code", "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a  # [0, 1, 1, 2]\n"),
    ("json", '{"name": "get_weather", "arguments": {"city": "Paris", "days": 10, "units": ["c", "f"]}}'),
    ("punctuation", "Wait... what?! (really) [yes] {no} <tag> a/b\\c |pipe| $5.00 100% #hash @at ~tilde ^caret `tick`"),
    ("unicode_scripts", "\u0414\u043e\u0431\u0440\u044b\u0439 \u0434\u0435\u043d\u044c \u03b1\u03b2\u03b3 \u0645\u0631\u062d\u0628\u0627 \u05e9\u05dc\u05d5\u05dd \u0939\u093f\u0928\u094d\u0926\u0940 \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"),
    ("cjk", "\u6771\u4eac\u306f\u65e5\u672c\u306e\u9996\u90fd\u3067\u3059\u3002\u4eba\u53e3\u306f\u7d041400\u4e07\u4eba\u3002\uc548\ub155\ud558\uc138\uc694"),
    ("combining_marks", "e\u0301 a\u0308 \u00e9 n\u0303 \u0915\u094d\u0937"),
    ("numbers_unicode", "\u0661\u0662\u0663\u0664 \u2460\u2461 \u00bd \u00b2 \uff11\uff12\uff13\uff14 1\u20442"),
    ("emoji", "ok \U0001f600 \U0001f680\U0001f680 family: \U0001f468\u200d\U0001f469\u200d\U0001f467"),
    ("special_spelling_as_text", "[INST] hi [/INST] <s> </s> [THINK] x [/THINK] [TOOL_CALLS]f[ARGS]{}"),
]
special = [
    ("special_template", "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]What is 1234 * 5678?[/INST]"),
    ("special_assistant_tools", "[THINK]Compute 17*23.[/THINK]391</s>[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_RESULTS]sunny[/TOOL_RESULTS]"),
    ("special_tools_header", "[AVAILABLE_TOOLS][{\"type\": \"function\"}][/AVAILABLE_TOOLS][INST]Hi[/INST]"),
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
        line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        return json.loads(line) if line else []


res = []
for name, text in cases:
    res.append({"name": name, "text": text, "ids": tokenize(text, False, False), "idsBos": tokenize(text, False, True), "idsParse": tokenize(text, True, False),
                "parseSpecial": False})
for name, text in special:
    res.append({"name": name, "text": text, "ids": tokenize(text, True, False), "idsBos": tokenize(text, True, True), "idsParse": tokenize(text, True, False),
                "parseSpecial": True})
json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
print(len(res), "cases;", "empty:", [c["name"] for c in res if not c["ids"]])
