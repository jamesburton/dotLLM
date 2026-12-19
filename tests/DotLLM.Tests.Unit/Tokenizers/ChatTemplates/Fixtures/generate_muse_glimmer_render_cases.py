"""Golden renders for the Muse Glimmer 1.5 chat template (#2405).

Usage: python generate_muse_glimmer_render_cases.py muse-glimmer-chat-template.jinja muse-glimmer-render-cases.json

muse-glimmer-chat-template.jinja is `tokenizer.chat_template` of meta-models/Muse-Glimmer-1.5-30B-GGUF verbatim. Rendered through
transformers' own compiler (the environment apply_chat_template uses); `current_date` is pinned so the output is reproducible.
Template-raised errors are recorded as `expectedError`.
"""
import json
import sys

from transformers.utils.chat_template_utils import _compile_jinja_template

tpl_path, out = sys.argv[1], sys.argv[2]
t = _compile_jinja_template(open(tpl_path, encoding="utf-8", newline="").read())

U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: {"role": "assistant", "content": c, **k}
S = lambda c: {"role": "system", "content": c}
D = "2026-12-19"
G = {"add_generation_prompt": True, "current_date": D}
fn = {"type": "function", "function": {"name": "get_weather", "description": "Weather lookup",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
deferred = {"type": "function", "function": {"name": "slow_tool", "description": "Deferred one", "defer_loading": True,
            "parameters": {"type": "object", "properties": {}}}}
ns = {"type": "namespace", "name": "crm", "description": "CRM tools", "tools": [
      {"type": "function", "function": {"name": "find", "description": "Find", "defer_loading": False, "parameters": {"type": "object", "properties": {}}}},
      {"type": "function", "function": {"name": "merge", "description": "Merge", "defer_loading": True, "parameters": {"type": "object", "properties": {}}}}]}
cases = [
    ("user_default_effort", {"messages": [U("What is 2+2?")], **G}),
    ("system_then_user", {"messages": [S("You are terse."), U("Hello")], **G}),
    ("effort_low", {"messages": [U("Hi")], "reasoning_effort": "low", **G}),
    ("effort_medium_no_gen_prompt", {"messages": [U("Hi")], "reasoning_effort": "medium", "current_date": D}),
    ("effort_high", {"messages": [U("Hi")], "reasoning_effort": "high", **G}),
    ("effort_unknown", {"messages": [U("Hi")], "reasoning_effort": "wild", **G}),
    ("multi_turn", {"messages": [U("Hi"), A("Hello!"), U("Again")], **G}),
    ("tools_plain", {"messages": [U("Weather in Paris?")], "tools": [fn], **G}),
    ("tools_deferred_and_namespace", {"messages": [U("go")], "tools": [fn, deferred, ns], **G}),
    ("tool_call_roundtrip", {"messages": [U("Weather in Paris?"),
        A("", tool_calls=[{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]),
        {"role": "tool", "content": "sunny", "tool_call_id": "c1"}, U("thanks")], "tools": [fn], **G}),
]
res = []
for n, ctx in cases:
    try:
        res.append({"name": n, "context": ctx, "expected": t.render(**ctx)})
    except Exception as e:
        res.append({"name": n, "context": ctx, "expectedError": str(e)})
json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
for c in res:
    print(c["name"], ascii(c.get("expected", c.get("expectedError")))[:150])
