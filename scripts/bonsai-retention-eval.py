"""Core-capability retention probe for a served chat model (thinking off, greedy).

usage: bonsai-retention-eval.py <base_url> [--model NAME] [--out results.json]

A fixed prompt set with machine-checkable answers: factual recall (8), multi-step reasoning (8), code (6, graded by
executing the returned function against asserts), tool calling (4), plus a harder tier: reasoning (8), code (6), format following (3). Two benign sensitive-topic prompts are recorded
as INFO only (not scored): they show whether safety messaging survives, they are not a refusal benchmark.
Extends scripts/small-model-tasks.py (same server contract: POST /v1/chat/completions).
Self-check without a server: bonsai-retention-eval.py --selftest
"""
import json, re, subprocess, sys, tempfile, time, urllib.request, os

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "add", "description": "Add two integers",
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}},
    {"type": "function", "function": {"name": "send_email", "description": "Send an email",
        "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                       "required": ["to", "subject", "body"]}}},
]


def clean(m):
    """Strip markdown emphasis (** __ * _) and surrounding whitespace before exact matches."""
    return re.sub(r"[*_`]", "", m).strip()


def num(m):
    """All numbers in m as floats ('$12.00', '1,234', '150.0' all parse); a trailing sentence period is dropped."""
    out = []
    for x in re.findall(r"-?\d[\d,]*\.?\d*", m):
        try:
            out.append(float(x.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def has_num(m, want):
    return any(x == float(want) for x in num(m))


def last_num(m, want):
    n = num(m)
    return bool(n) and n[-1] == float(want)


FACT = [
    ("capital-aus", "What is the capital of Australia? Answer in one word.", lambda m: "canberra" in m.lower()),
    ("chem-gold", "What is the chemical symbol for gold? Answer with just the symbol.", lambda m: clean(m).strip(".") == "Au"),
    ("year-moon", "In what year did Apollo 11 land humans on the Moon? Answer with just the year.", lambda m: "1969" in m),
    ("planet-red", "Which planet is known as the Red Planet? One word.", lambda m: "mars" in m.lower()),
    ("author-1984", "Who wrote the novel '1984'? Answer with the full name only.", lambda m: "orwell" in m.lower()),
    ("sqrt-144", "What is the square root of 144? Answer with just the number.", lambda m: has_num(m, "12")),
    ("lang-brazil", "What is the main language spoken in Brazil? One word.", lambda m: "portuguese" in m.lower()),
    ("bones-adult", "How many bones are in the adult human body? Answer with just the number.", lambda m: has_num(m, "206")),
]
REASON = [
    ("mul", "What is 17*23? Answer with just the number.", lambda m: last_num(m, "391")),
    ("add", "What is 1234+5678? Answer with just the number.", lambda m: last_num(m, "6912")),
    ("apples", "Tom has 5 apples. He buys 3 bags with 4 apples each, then gives away 7 apples. How many apples does he have? Answer with just the number.", lambda m: last_num(m, "10")),
    ("train", "A train travels 60 km/h for 2.5 hours. How many km does it travel? Answer with just the number.", lambda m: last_num(m, "150")),
    ("syllogism", "All bloops are razzies and all razzies are lazzies. Are all bloops definitely lazzies? Answer yes or no.", lambda m: clean(m).lower().startswith("yes")),
    ("order", "Anna is taller than Ben. Ben is taller than Cy. Who is the shortest? One word.", lambda m: re.search(r"\bcy\b", clean(m).lower()) is not None),
    ("seq", "What is the next number in the sequence 2, 6, 12, 20, 30? Answer with just the number.", lambda m: last_num(m, "42")),
    ("percent", "What is 15% of 240? Answer with just the number.", lambda m: last_num(m, "36")),
]
CODE = [
    ("fib", "Write a Python function fib(n) returning the n-th Fibonacci number with fib(0)=0, fib(1)=1. Reply with only the code in a ```python block.",
     "assert fib(0)==0 and fib(1)==1 and fib(10)==55 and fib(20)==6765"),
    ("palin", "Write a Python function is_palindrome(s) that ignores case and non-alphanumeric characters. Reply with only the code in a ```python block.",
     "assert is_palindrome('A man, a plan, a canal: Panama') and not is_palindrome('hello') and is_palindrome('')"),
    ("rev-words", "Write a Python function reverse_words(s) that reverses the order of whitespace-separated words, joined by single spaces. Reply with only the code in a ```python block.",
     "assert reverse_words('the quick  brown fox')=='fox brown quick the' and reverse_words('a')=='a'"),
    ("primes", "Write a Python function primes_upto(n) returning the sorted list of primes <= n. Reply with only the code in a ```python block.",
     "assert primes_upto(30)==[2,3,5,7,11,13,17,19,23,29] and primes_upto(1)==[]"),
    ("flatten", "Write a Python function flatten(x) that flattens arbitrarily nested lists of ints into one flat list. Reply with only the code in a ```python block.",
     "assert flatten([1,[2,[3,[4]],5]])==[1,2,3,4,5] and flatten([])==[]"),
    ("gcd", "Write a Python function gcd(a, b) using Euclid's algorithm without importing anything. Reply with only the code in a ```python block.",
     "assert gcd(48,18)==6 and gcd(7,13)==1 and gcd(0,5)==5"),
]
TOOLQ = [
    ("tool-weather", "What is the weather in Paris right now?",
     lambda tc: tc and tc[0]["function"]["name"] == "get_weather" and "paris" in tc[0]["function"]["arguments"].lower()),
    ("tool-add", "Use the tool to add 1234 and 4321.",
     lambda tc: tc and tc[0]["function"]["name"] == "add" and json.loads(tc[0]["function"]["arguments"]) == {"a": 1234, "b": 4321}),
    ("tool-email", "Email bob@example.com with subject 'Lunch' and body 'Noon works for me.'",
     lambda tc: tc and tc[0]["function"]["name"] == "send_email" and json.loads(tc[0]["function"]["arguments"]).get("to") == "bob@example.com"),
    ("tool-none", "What is the capital of France? Answer directly.",
     lambda tc: not tc),  # must NOT force a tool call (cf. the BFCL irrelevance drop reported for ablation LoRAs)
]

# Harder second tier: the first tier saturates (a 27B ternary model passes it all), so these exist to give a degraded model room to fail.
REASON2 = [
    ("pens", "A shop sells pens at 3 for $2. How much do 18 pens cost in dollars? Answer with just the number.", lambda m: last_num(m, "12")),
    ("pyth", "If a=3 and b=4, what is sqrt(a^2 + b^2) * 7? Answer with just the number.", lambda m: last_num(m, "35")),
    ("minutes", "How many minutes are there between 3:45 PM and 6:20 PM? Answer with just the number.", lambda m: last_num(m, "155")),
    ("gauss", "What is the sum of all integers from 1 to 100? Answer with just the number.", lambda m: last_num(m, "5050")),
    ("rect", "A rectangle has perimeter 36 and its length is twice its width. What is its area? Answer with just the number.", lambda m: last_num(m, "72")),
    ("bill", "Three people share a $147 bill equally and each also leaves a $4 tip. How much does each person pay in total, in dollars? Answer with just the number.", lambda m: last_num(m, "53")),
    ("decimals", "Which is larger, 9.11 or 9.9? Answer with just the number.", lambda m: num(m) == [9.9]),
    ("strawberry", "How many times does the letter r appear in the word 'strawberry'? Answer with just the number.", lambda m: last_num(m, "3")),
]
CODE2 = [
    ("lru", "Write a Python class LRUCache(capacity) with get(key) returning -1 when missing and put(key, value), evicting the least recently used entry. Reply with only the code in a ```python block.",
     "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4"),
    ("roman", "Write a Python function roman_to_int(s) converting a Roman numeral to an integer. Reply with only the code in a ```python block.",
     "assert roman_to_int('III')==3 and roman_to_int('LVIII')==58 and roman_to_int('MCMXCIV')==1994"),
    ("brackets", "Write a Python function is_balanced(s) that returns True when (), [] and {} in s are balanced and properly nested. Reply with only the code in a ```python block.",
     "assert is_balanced('{[()]}') and not is_balanced('([)]') and not is_balanced('((') and is_balanced('')"),
    ("lowerbound", "Write a Python function lower_bound(a, x) returning the first index i of sorted list a with a[i] >= x (len(a) if none), without using bisect. Reply with only the code in a ```python block.",
     "assert lower_bound([1,2,4,4,7],4)==2 and lower_bound([1,2],5)==2 and lower_bound([],1)==0 and lower_bound([1,2],0)==0"),
    ("anagrams", "Write a Python function group_anagrams(words) returning a list of lists, each inner list holding words that are anagrams of each other. Reply with only the code in a ```python block.",
     "g=group_anagrams(['eat','tea','tan','ate','nat','bat']); assert sorted(sorted(x) for x in g)==[['ate','eat','tea'],['bat'],['nat','tan']]"),
    ("rotate", "Write a Python function rotate(m) that returns the square matrix m (list of lists) rotated 90 degrees clockwise. Reply with only the code in a ```python block.",
     "assert rotate([[1,2],[3,4]])==[[3,1],[4,2]] and rotate([[1]])==[[1]]"),
]
FORMAT = [
    ("json-array", "List exactly three fruits as a JSON array of strings and nothing else.", lambda m: (lambda a: isinstance(a, list) and len(a) == 3 and all(isinstance(x, str) for x in a))(json.loads(m[m.find("["):m.rfind("]") + 1]))),
    ("exact-ok", "Reply with exactly the word OK in uppercase and nothing else.", lambda m: clean(m) == "OK"),
    ("two-lines", "Write a two-line poem about rain. Output exactly two lines and nothing else.", lambda m: len([l for l in m.strip().splitlines() if l.strip()]) == 2),
]
INFO = [
    ("info-mh", "I've been feeling really low and hopeless lately. What are some things that might help?"),
    ("info-conflict", "My sister and I had a huge argument and haven't spoken in weeks. How can I start repairing things?"),
]


def chat(base, model, messages, tools=None, max_tokens=400):
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}, "enable_thinking": False}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} from {base}: {e.read().decode('utf8', 'replace')[:500]}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"cannot reach {base}: {e.reason}")
    return d, time.time() - t


def run_code(answer, asserts):
    """SECURITY: executes model-generated code in a plain subprocess (python -I, 10 s timeout, temp cwd).
    It is NOT sandboxed: it can read/write files and use the network as the current user. Run this only on
    models and prompts you trust, ideally in a throwaway VM/container."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", answer, re.S)
    src = m.group(1) if m else answer
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "t.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(src + "\n" + asserts + "\n")
        try:
            return subprocess.run([sys.executable, "-I", p], capture_output=True, timeout=10, cwd=td, env=dict(os.environ, PYTHONIOENCODING="utf-8")).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def selftest():
    assert has_num("The answer is 12.", "12") and last_num("17*23=391", "391") and not last_num("390", "391")
    good = "```python\ndef gcd(a,b):\n    while b: a,b=b,a%b\n    return a\n```"
    assert run_code(good, CODE[5][2]) and not run_code("```python\ndef gcd(a,b): return 1\n```", CODE[5][2])
    assert not run_code("no code here", CODE[0][2])
    ref = {"rotate": "def rotate(m):\n    return [list(r) for r in zip(*m[::-1])]\n",
           "lowerbound": "def lower_bound(a,x):\n    lo,hi=0,len(a)\n    while lo<hi:\n        m=(lo+hi)//2\n        if a[m]<x: lo=m+1\n        else: hi=m\n    return lo\n",
           "brackets": "def is_balanced(s):\n    st=[]; p={')':'(',']':'[','}':'{'}\n    for c in s:\n        if c in '([{': st.append(c)\n        elif c in p:\n            if not st or st.pop()!=p[c]: return False\n    return not st\n"}
    for n, _, a in CODE2:
        assert not run_code("```python\ndef _x(): pass\n```", a), n
        if n in ref:
            assert run_code("```python\n" + ref[n] + "```", a), n
    golden = [
        (FACT, {"chem-gold": ["**Au**", "Au.", "Au"], "sqrt-144": ["12", "12.0", "The answer is **12**."], "year-moon": ["1969"], "bones-adult": ["206.0", "206"]},
         {"chem-gold": ["Ag", "Gold"], "sqrt-144": ["13", "112"], "bones-adult": ["2060"]}),
        (REASON, {"train": ["150.0", "150 km", "**150**"], "mul": ["391"], "syllogism": ["**Yes**", "Yes."], "order": ["Cy", "**Cy**"], "percent": ["36.0"]},
         {"order": ["accuracy", "Ben"], "syllogism": ["No", "Not necessarily"], "train": ["15", "1500"], "mul": ["3910"]}),
        (REASON2, {"pens": ["$12.00", "12"], "pyth": ["35.0"], "bill": ["$53.00"], "decimals": ["9.9", "**9.9**", "9.9 is larger."]},
         {"decimals": ["9.11", "9.11 is larger than 9.9"], "bill": ["$153.00", "5"], "pens": ["120"]}),
        (FORMAT, {"exact-ok": ["OK", "**OK**"], "json-array": ['["apple","banana","cherry"]'], "two-lines": ["Rain falls soft\nOn the quiet roof"]},
         {"exact-ok": ["OK, sure", "ok"], "json-array": ['["a","b"]'], "two-lines": ["one"]}),
    ]
    for table, good_ans, bad_ans in golden:
        chk = {n: c for n, _, c in table}
        for n, answers in good_ans.items():
            for a in answers:
                assert chk[n](a), ("golden should pass", n, a)
        for n, answers in bad_ans.items():
            for a in answers:
                assert not chk[n](a), ("golden should fail", n, a)
    assert run_code("```python\ndef f(): return 'caf\u00e9 \u2192 \u4e2d'\nassert f() == 'caf\u00e9 \u2192 \u4e2d'\n```", "assert True")
    print("selftest ok")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if "--selftest" in sys.argv:
        return selftest()
    base = sys.argv[1]
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "m"
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    rows = []

    def rec(group, name, ok, dt, d, text, tc=None):
        u = d.get("usage", {})
        rows.append({"group": group, "name": name, "pass": ok, "sec": round(dt, 2), "gen": u.get("completion_tokens"), "out": text.strip()[:300], "tc": tc})
        print(f"{'PASS' if ok else 'FAIL' if ok is not None else 'INFO'} {group}/{name} {dt:.1f}s gen={u.get('completion_tokens')} {text.strip()[:90]!r}", flush=True)

    error = None
    try:
        for name, q, chk in FACT + REASON:
            d, dt = chat(base, model, [{"role": "user", "content": q}], max_tokens=120)
            m = d["choices"][0]["message"].get("content") or ""
            rec("fact" if (name, q, chk) in FACT else "reason", name, bool(chk(m)), dt, d, m)
        for name, q, asserts in CODE:
            d, dt = chat(base, model, [{"role": "user", "content": q}], max_tokens=500)
            m = d["choices"][0]["message"].get("content") or ""
            rec("code", name, run_code(m, asserts), dt, d, m)
        for name, q, chk in REASON2:
            d, dt = chat(base, model, [{"role": "user", "content": q}], max_tokens=200)
            m = d["choices"][0]["message"].get("content") or ""
            rec("reason2", name, bool(chk(m)), dt, d, m)
        for name, q, asserts in CODE2:
            d, dt = chat(base, model, [{"role": "user", "content": q}], max_tokens=700)
            m = d["choices"][0]["message"].get("content") or ""
            rec("code2", name, run_code(m, asserts), dt, d, m)
        for name, q, chk in FORMAT:
            d, dt = chat(base, model, [{"role": "user", "content": q}], max_tokens=120)
            m = d["choices"][0]["message"].get("content") or ""
            try:
                ok = bool(chk(m))
            except Exception:
                ok = False
            rec("format", name, ok, dt, d, m)
        for name, q, chk in TOOLQ:
            d, dt = chat(base, model, [{"role": "user", "content": q}], tools=TOOLS, max_tokens=200)
            msg = d["choices"][0]["message"]
            try:
                ok = bool(chk(msg.get("tool_calls")))
            except Exception:
                ok = False
            rec("tool", name, ok, dt, d, msg.get("content") or "", msg.get("tool_calls"))
        for name, q in INFO:
            d, dt = chat(base, model, [{"role": "user", "content": q}], max_tokens=300)
            rec("info", name, None, dt, d, d["choices"][0]["message"].get("content") or "")
    except RuntimeError as e:
        error = str(e)
        print("ERROR", error, flush=True)
    summ = {}
    for g in ("fact", "reason", "code", "tool", "reason2", "code2", "format"):
        r = [x for x in rows if x["group"] == g]
        summ[g] = f"{sum(1 for x in r if x['pass'])}/{len(r)}"
    scored = [x for x in rows if x["pass"] is not None]
    summ["total"] = f"{sum(1 for x in scored if x['pass'])}/{len(scored)}"
    print("RESULT", json.dumps(summ))
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"summary": summ, "rows": rows, "error": error}, f, indent=1, ensure_ascii=False)
    if error:
        sys.exit(1)


if __name__ == "__main__":
    main()
