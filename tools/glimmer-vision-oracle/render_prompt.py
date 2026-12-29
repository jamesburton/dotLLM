"""Render the Muse Glimmer chat prompt (one user turn: image first, then the question) with a pinned date, image marker for llama.cpp.
usage: python -I render_prompt.py <chat_template.jinja> <question> <out.txt> [--system TEXT]"""
import sys
from transformers.utils.chat_template_utils import _compile_jinja_template
tpl, question, out = sys.argv[1:4]
system = None
if "--system" in sys.argv: system = sys.argv[sys.argv.index("--system") + 1]
t = _compile_jinja_template(open(tpl, encoding="utf-8", newline="").read())
msgs = ([{"role": "system", "content": system}] if system else []) + [
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": question}]}]
r = t.render(messages=msgs, add_generation_prompt=True, bos_token="<|begin_of_text|>", current_date="2026-12-19")
r = r.replace("<|patch|>", "<__media__>")
open(out, "w", encoding="utf-8", newline="").write(r)
print(repr(r))
