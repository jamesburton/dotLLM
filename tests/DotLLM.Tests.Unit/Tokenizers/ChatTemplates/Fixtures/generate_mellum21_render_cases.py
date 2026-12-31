"""Golden renders for the JetBrains Mellum 2.1 Thinking chat template (#2504).

Usage: python generate_mellum21_render_cases.py mellum21-chat-template.jinja mellum21-render-cases.json

mellum21-chat-template.jinja is `tokenizer.chat_template` of JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF verbatim (Apache-2.0). Rendered through
transformers' own compiler (the environment apply_chat_template uses). Template-raised errors are recorded as `expectedError`.
"""
import json
import sys

from transformers.utils.chat_template_utils import _compile_jinja_template

tpl_path, out = sys.argv[1], sys.argv[2]
t = _compile_jinja_template(open(tpl_path, encoding="utf-8", newline="").read())

U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: {"role": "assistant", "content": c, **k}
S = lambda c: {"role": "system", "content": c}
G = {"add_generation_prompt": True}
fn = {"type": "function", "function": {"name": "get_weather", "description": "Weather lookup",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
call = lambda args: {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": args}}
cases = [
    ("user_gen_prompt", {"messages": [U("What is 2+2?")], **G}),
    ("user_no_gen_prompt", {"messages": [U("What is 2+2?")]}),
    ("thinking_off", {"messages": [U("Hi")], "enable_thinking": False, **G}),
    ("thinking_on_explicit", {"messages": [U("Hi")], "enable_thinking": True, **G}),
    ("system_then_user", {"messages": [S("You are terse."), U("Hello")], **G}),
    ("multi_turn_inline_think_dropped", {"messages": [U("Hi"), A("<think>\nplan\n</think>\n\nHello!"), U("Again")], **G}),
    ("reasoning_content_before_last_query_dropped", {"messages": [U("Hi"), A("Hello!", reasoning_content="step one"), U("Again")], **G}),
    ("reasoning_content_after_last_query_kept", {"messages": [U("Hi"), A("Hello!", reasoning_content="step one")]}),
    ("inline_think_after_last_query_kept", {"messages": [U("Hi"), A("<think>\n\nthought  \n</think>\n\n\nHello!")]}),
    ("content_parts", {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}], **G}),
    ("tools_plain", {"messages": [U("Weather in Paris?")], "tools": [fn], **G}),
    ("tools_with_system", {"messages": [S("Be brief."), U("Weather in Paris?")], "tools": [fn], **G}),
    ("tool_call_roundtrip", {"messages": [U("Weather in Paris?"), A("", tool_calls=[call({"city": "Paris"})]),
        {"role": "tool", "content": "sunny", "tool_call_id": "c1"}, U("thanks")], "tools": [fn], **G}),
    ("tool_call_string_arguments_and_content", {"messages": [U("Weather?"), A("Checking.", tool_calls=[call('{"city": "Rome"}')]),
        {"role": "tool", "content": "rainy"}, {"role": "tool", "content": "cold"}], "tools": [fn], **G}),
    ("multi_step_tool_reasoning_kept", {"messages": [U("Weather?"), A("", reasoning_content="need the tool", tool_calls=[call({"city": "Oslo"})]),
        {"role": "tool", "content": "snow"}], "tools": [fn], **G}),
]
res = []
for n, ctx in cases:
    try:
        res.append({"name": n, "context": ctx, "expected": t.render(**ctx)})
    except Exception as e:
        res.append({"name": n, "context": ctx, "expectedError": str(e)})
json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
for c in res:
    print(c["name"], ascii(c.get("expected", c.get("expectedError")))[:170])
