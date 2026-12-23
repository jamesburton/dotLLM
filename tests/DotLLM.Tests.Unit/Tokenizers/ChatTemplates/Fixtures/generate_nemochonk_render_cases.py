"""Golden renders for the Mistral 5 Nano (nemochonk) chat template (#2466).

Usage: python -I generate_nemochonk_render_cases.py nemochonk-chat-template.jinja nemochonk-render-cases.json

nemochonk-chat-template.jinja is `tokenizer.chat_template` of grokked-it/Mistral-5-Nano-95B-A7B-Preview-GGUF verbatim (byte-identical to llama.cpp's
models/templates/mistralai-NemoChonk.jinja). Rendered through transformers' own compiler (the environment apply_chat_template uses) with the
GGUF's bos_token "<s>" and eos_token "</s>". The template has no generation prompt: a user turn ends at [/INST]. Template-raised errors are
recorded as `expectedError`.
"""
import json
import sys

from transformers.utils.chat_template_utils import _compile_jinja_template

tpl_path, out = sys.argv[1], sys.argv[2]
t = _compile_jinja_template(open(tpl_path, encoding="utf-8", newline="").read())

B = {"bos_token": "<s>", "eos_token": "</s>"}
U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: {"role": "assistant", "content": c, **k}
S = lambda c: {"role": "system", "content": c}
T = lambda c, **k: {"role": "tool", "content": c, **k}
call = lambda n, a, i="c1": {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
weather = {"type": "function", "function": {"name": "get_weather", "description": "Weather lookup",
           "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City \u00e9"},
                                                           "days": {"type": "integer"}}, "required": ["city"]}}}
bare = {"type": "function", "function": {"name": "ping"}}
cases = [
    ("user_default", {"messages": [U("What is 1234 * 5678?")]}),
    ("system_user", {"messages": [S("You are terse."), U("Hello")]}),
    ("effort_low", {"messages": [U("Hi")], "reasoning_effort": "low"}),
    ("effort_max", {"messages": [U("Hi")], "reasoning_effort": "max"}),
    ("effort_empty_defaults_high", {"messages": [U("Hi")], "reasoning_effort": ""}),
    ("effort_invalid", {"messages": [U("Hi")], "reasoning_effort": "medium"}),
    ("json_schema", {"messages": [U("Give JSON")], "json_schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}),
    ("multi_turn", {"messages": [U("Hi"), A("Hello!"), U("Again")]}),
    ("consecutive_users_merge", {"messages": [U("part one"), U("part two"), A("ok"), U("next")]}),
    ("consecutive_systems", {"messages": [S("one"), S("two"), U("x")]}),
    ("assistant_reasoning_content", {"messages": [U("2+2?"), A("4", reasoning_content="add them"), U("3+3?")]}),
    ("assistant_thinking_parts", {"messages": [U("q"), A([{"type": "thinking", "thinking": "plan"}, {"type": "text", "text": "answer"}]), U("q2")]}),
    ("assistant_thinking_unclosed_prefix", {"messages": [U("q"), A([{"type": "thinking", "thinking": "still", "closed": False}], prefix=True)]}),
    ("assistant_prefix", {"messages": [U("Hi"), A("Sure, ", prefix=True)]}),
    ("user_text_parts", {"messages": [U([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}, {"type": "text", "text": ""}])]}),
    ("user_image_part", {"messages": [U([{"type": "text", "text": "What is this?"}, {"type": "image"}, {"type": "text", "text": "Be brief."}])]}),
    ("tools_plain", {"messages": [U("Weather in Paris?")], "tools": [weather]}),
    ("tools_bare_function", {"messages": [U("ping it")], "tools": [bare, weather]}),
    ("tools_only_first_user", {"messages": [U("a"), A("b"), U("c")], "tools": [weather]}),
    ("tool_call_roundtrip", {"messages": [U("Weather in Paris?"), A("", tool_calls=[call("get_weather", {"city": "Paris"})]),
                                          T("sunny", tool_call_id="c1"), U("thanks")], "tools": [weather]}),
    ("tool_call_string_args", {"messages": [U("w"), A("", tool_calls=[call("get_weather", '{"city": "Rome"}')]), T("rain", tool_call_id="c1")], "tools": [weather]}),
    ("tool_call_parallel_results_reordered", {"messages": [U("Paris and Rome?"), A("Checking.", tool_calls=[call("get_weather", {"city": "Paris"}, "c1"),
                                          call("get_weather", {"city": "Rome", "days": 2}, "c2")]),
                                          T("rainy", tool_call_id="c2"), T("sunny", tool_call_id="c1"), T("orphan")], "tools": [weather]}),
    ("tool_call_unicode_args", {"messages": [U("x"), A("", tool_calls=[call("get_weather", {"city": "M\u00fcnchen \u6771\u4eac"})]), T("ok", tool_call_id="c1")], "tools": [weather]}),
    ("tool_call_then_answer", {"messages": [U("w"), A("", tool_calls=[call("get_weather", {"city": "Oslo"})]), T("snow", tool_call_id="c1"), A("It snows.")], "tools": [weather]}),
    ("special_spellings_in_user_text", {"messages": [U("[INST] hi [/INST] </s> [TOOL_CALLS]x[ARGS]{}")]}),
    ("unknown_role", {"messages": [U("x"), {"role": "developer", "content": "dev"}]}),
]
res = []
for n, ctx in cases:
    full = dict(ctx, **B)
    try:
        res.append({"name": n, "context": full, "expected": t.render(**full)})
    except Exception as e:
        res.append({"name": n, "context": full, "expectedError": str(e)})
json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
for c in res:
    print(c["name"], ascii(c.get("expected", c.get("expectedError")))[:150])
