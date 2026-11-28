#!/usr/bin/env python3
"""Tool-call validity against any OpenAI-compatible server: does every tool call parse and match
its schema? Every engine gets the same prompts, tools and seed. Stdlib only.

Each turn is one request with five coding tools (nested and optional arguments, an enum, an
integer) and a task that needs one of them. The answer is put in one class:

  valid           tool_calls present; each names a known tool, its arguments parse as a JSON
                  object and match that tool's schema
  bad_json        a call's arguments are not a JSON object
  schema          the arguments parse but break the schema (missing, wrong type, not in enum,
                  unknown key)
  unknown_tool    a call names a tool that was not offered
  in_content      no tool_calls, but the text holds what looks like a call (<tool_call>,
                  <function=, or a {"name": ...} object): the engine failed to parse it out
  no_call         a plain answer with no call
  error           the request failed (HTTP error, timeout, unreadable reply)

  python3 tool_validity.py --base http://127.0.0.1:8080/v1 --model m12 --turns 500 --out larch.jsonl
  python3 tool_validity.py ... --extra '{"chat_template_kwargs": {"enable_thinking": false}}'

--extra is merged into every request body: each engine's own thinking switch goes there.
"""

import argparse
import json
import random
import re
import sys
import threading
import urllib.error
import urllib.request
from collections import Counter

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a file, or some of its lines.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["path"],
                       "properties": {"path": {"type": "string"},
                                      "start_line": {"type": "integer"},
                                      "end_line": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": "Replace exact text in a file. Each edit's old text must occur once.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["path", "edits"],
                       "properties": {"path": {"type": "string"},
                                      "edits": {"type": "array", "items": {
                                          "type": "object", "additionalProperties": False,
                                          "required": ["old", "new"],
                                          "properties": {"old": {"type": "string"},
                                                         "new": {"type": "string"}}}}}}}},
    {"type": "function", "function": {
        "name": "run_command",
        "description": "Run a shell command in the repository.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["command"],
                       "properties": {"command": {"type": "string"},
                                      "timeout_s": {"type": "integer"},
                                      "cwd": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "search",
        "description": "Search the repository's files for a regular expression.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["query"],
                       "properties": {"query": {"type": "string"},
                                      "glob": {"type": "string"},
                                      "max_results": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "write_todo",
        "description": "Replace the task list.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["items"],
                       "properties": {"items": {"type": "array", "items": {
                           "type": "object", "additionalProperties": False,
                           "required": ["id", "text", "status"],
                           "properties": {"id": {"type": "integer"},
                                          "text": {"type": "string"},
                                          "status": {"type": "string",
                                                     "enum": ["pending", "in_progress", "done"]}}}}}}}},
]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}

SYSTEM = ("You are a coding agent working in a Python repository. Act only through the tools. "
          "Call exactly the tool the task needs, with every required argument.")
FILES = ["src/app.py", "src/db/models.py", "tests/test_api.py", "README.md", "src/util/strings.py"]
SYMBOLS = ["parse_config", "UserModel", "retry_backoff", "render_page", "slugify"]
TASKS = [
    lambda r: f"Show me lines {r.randint(1, 40)} to {r.randint(41, 120)} of {r.choice(FILES)}.",
    lambda r: f"Open {r.choice(FILES)}.",
    lambda r: (f"In {r.choice(FILES)}, rename {r.choice(SYMBOLS)} to "
               f"{r.choice(SYMBOLS)}_v{r.randint(2, 9)}: replace 'def {r.choice(SYMBOLS)}(' with the new "
               "name, and its one call site the same way."),
    lambda r: f"Run the tests in {r.choice(FILES)} with pytest -q, giving it {r.randint(30, 300)} seconds.",
    lambda r: f"Find every use of {r.choice(SYMBOLS)} in Python files, at most {r.randint(5, 50)} results.",
    lambda r: (f"Make a task list with {r.randint(2, 5)} steps to fix the failing test in "
               f"{r.choice(FILES)}; mark the first as in progress."),
    lambda r: f"Search for TODO comments under src/.",
    lambda r: f"Run git status.",
]


def check(value, schema, path="$"):
    """The first way `value` breaks `schema` (type, required, enum, properties, items,
    additionalProperties: false), or None."""
    kind = schema.get("type")
    ok = {"object": isinstance(value, dict), "array": isinstance(value, list),
          "string": isinstance(value, str), "boolean": isinstance(value, bool),
          "integer": isinstance(value, int) and not isinstance(value, bool),
          "number": isinstance(value, (int, float)) and not isinstance(value, bool)}
    if kind and not ok.get(kind, True):
        return f"{path}: not {kind}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path}: {value!r} not in enum"
    if kind == "object":
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                return f"{path}.{key}: missing"
        for key, item in value.items():
            if key in props:
                bad = check(item, props[key], f"{path}.{key}")
                if bad:
                    return bad
            elif schema.get("additionalProperties") is False:
                return f"{path}.{key}: unknown key"
    if kind == "array" and "items" in schema:
        for i, item in enumerate(value):
            bad = check(item, schema["items"], f"{path}[{i}]")
            if bad:
                return bad
    return None


CALL_IN_TEXT = re.compile(r'<tool_call>|<function=|\{\s*"name"\s*:')


def classify(message):
    """(class, detail) for one chat completion message."""
    calls = message.get("tool_calls") or []
    if not calls:
        text = message.get("content") or ""
        return ("in_content", text[:200]) if CALL_IN_TEXT.search(text) else ("no_call", text[:200])
    for call in calls:
        fn = call.get("function") or {}
        name = fn.get("name")
        if name not in SCHEMAS:
            return "unknown_tool", str(name)
        try:
            args = json.loads(fn.get("arguments") or "")
        except (json.JSONDecodeError, TypeError):
            return "bad_json", str(fn.get("arguments"))[:200]
        if not isinstance(args, dict):
            return "bad_json", str(fn.get("arguments"))[:200]
        bad = check(args, SCHEMAS[name])
        if bad:
            return "schema", f"{name} {bad}"
    return "valid", ",".join(c["function"]["name"] for c in calls)


def turn(base, model, i, seed, extra, key, timeout):
    """One request: the record for turn `i`."""
    r = random.Random(seed * 1_000_003 + i)
    task = r.choice(TASKS)(r)
    body = {"model": model, "temperature": 0, "max_tokens": 512, "tools": TOOLS,
            "tool_choice": "auto",
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]}
    body.update(extra)
    req = urllib.request.Request(f"{base}/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json",
                                  **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            message = json.load(resp)["choices"][0]["message"]
        kind, detail = classify(message)
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as e:
        kind, detail = "error", str(e)[:200]
    return {"turn": i, "task": task, "class": kind, "detail": detail}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="the server's /v1 URL")
    ap.add_argument("--model", required=True)
    ap.add_argument("--turns", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    ap.add_argument("--key", default=None, help="sent as a bearer token")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--out", help="JSON lines, one per turn")
    a = ap.parse_args(argv)
    extra = json.loads(a.extra)
    records, lock, next_turn = [], threading.Lock(), iter(range(a.turns))

    def worker():
        while True:
            with lock:
                i = next(next_turn, None)
            if i is None:
                return
            rec = turn(a.base.rstrip("/"), a.model, i, a.seed, extra, a.key, a.timeout)
            with lock:
                records.append(rec)

    threads = [threading.Thread(target=worker) for _ in range(max(1, a.concurrency))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    records.sort(key=lambda r: r["turn"])
    if a.out:
        with open(a.out, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
    counts = Counter(r["class"] for r in records)
    n = len(records)
    print(f"{a.model} at {a.base}: {n} turns, seed {a.seed}")
    for kind in ["valid", "bad_json", "schema", "unknown_tool", "in_content", "no_call", "error"]:
        print(f"  {kind:13} {counts[kind]:5}  {100 * counts[kind] / max(n, 1):5.1f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
