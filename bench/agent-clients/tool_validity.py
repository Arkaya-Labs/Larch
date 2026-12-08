#!/usr/bin/env python3
"""Tool-call validity against any OpenAI-compatible server: does every tool call parse and match
its schema? Every engine gets the same prompts, tools and seed. Stdlib only.

Each turn is one request with five coding tools (nested and optional arguments, an enum, an
integer) and a task that needs one of them. The answer is put in one class:

  valid           tool_calls present; each names a known tool, its arguments parse as a JSON
                  object and match that tool's schema. Whether it is the tool the task needs is
                  not checked: this measures parsing, not the model's choice
  bad_json        a call's arguments are not a JSON object in a string
  schema          the arguments parse but break the schema (missing, wrong type, not in enum,
                  unknown key)
  unknown_tool    a call names a tool that was not offered
  in_content      no tool_calls, but the text holds what looks like a call (<tool_call>,
                  <function=, or a {"name": ...} object): the engine failed to parse it out
  no_call         a plain answer with no call
  length          the answer hit --max-tokens (finish_reason "length"), whatever it held: a cut
                  answer is not a parse failure. Raise --max-tokens, or turn thinking off
  error           the request failed (HTTP error, timeout, unreadable or malformed reply)

  python3 tool_validity.py --base http://127.0.0.1:8080/v1 --model m12 --turns 500 --out larch.jsonl
  python3 tool_validity.py ... --extra '{"chat_template_kwargs": {"enable_thinking": false}}'

--extra is merged into every request body: each engine's own thinking switch goes there. Compare
engines with thinking set the same way on each. chat_template_kwargs.enable_thinking turns it off
on llama-server, vLLM and larch serve (from #27, which also reads reasoning_effort "none"), and
Ollama's OpenAI endpoint takes {"reasoning_effort": "none"}. Put each server's flags in --note,
as --note='larch serve --tool-grammar' (that flag, for one, holds calls to their schema), so the
summary and --out say what configuration was measured. The run fails when a turn goes unrecorded.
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
TESTS = ["tests/test_api.py", "tests/test_models.py", "tests/test_strings.py"]
SYMBOLS = ["parse_config", "UserModel", "retry_backoff", "render_page", "slugify"]


def rename(r):
    """A rename whose old and new names agree everywhere the task says them."""
    file, old, v = r.choice(FILES), r.choice(SYMBOLS), r.randint(2, 9)
    return (f"In {file}, rename {old} to {old}_v{v}: replace 'def {old}(' with 'def {old}_v{v}(', "
            "and its one call site the same way.")


TASKS = [
    lambda r: f"Show me lines {r.randint(1, 40)} to {r.randint(41, 120)} of {r.choice(FILES)}.",
    lambda r: f"Open {r.choice(FILES)}.",
    rename,
    lambda r: f"Run the tests in {r.choice(TESTS)} with pytest -q, giving it {r.randint(30, 300)} seconds.",
    lambda r: f"Find every use of {r.choice(SYMBOLS)} in Python files, at most {r.randint(5, 50)} results.",
    lambda r: (f"Make a task list with {r.randint(2, 5)} steps to fix the failing test in "
               f"{r.choice(TESTS)}; mark the first as in progress."),
    lambda r: "Search for TODO comments under src/.",
    lambda r: "Run git status.",
]
CLASSES = ["valid", "bad_json", "schema", "unknown_tool", "in_content", "no_call", "length", "error"]


def check(value, schema, path="$"):
    """The first way `value` breaks `schema` (type, required, enum, properties, items,
    additionalProperties: false), or None."""
    kind = schema.get("type")
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    ok = {"object": isinstance(value, dict), "array": isinstance(value, list),
          "string": isinstance(value, str), "boolean": isinstance(value, bool),
          # JSON Schema (draft 6 on) counts 3.0 as an integer.
          # A huge int would overflow float(); only a float needs the check.
          "integer": number and (isinstance(value, int) or value.is_integer()),
          "number": number}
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


def text_of(content):
    """A message's text: a string, or the text parts of a list of parts."""
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ""


def classify(message):
    """(class, detail) for one chat completion message."""
    if not isinstance(message, dict):
        return "error", f"message is {json.dumps(message)[:180]}"
    calls = message.get("tool_calls") or []
    if not calls:
        text = text_of(message.get("content"))
        return ("in_content", text[:200]) if CALL_IN_TEXT.search(text) else ("no_call", text[:200])
    for call in calls:
        fn = (call.get("function") if isinstance(call, dict) else None) or {}
        name = fn.get("name")
        if name not in SCHEMAS:
            return "unknown_tool", str(name)
        raw = fn.get("arguments")
        if not isinstance(raw, str):
            return "bad_json", f"arguments not a string: {json.dumps(raw)[:180]}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            return "bad_json", raw[:200]
        if not isinstance(args, dict):
            return "bad_json", raw[:200]
        bad = check(args, SCHEMAS[name])
        if bad:
            return "schema", f"{name} {bad}"
    return "valid", ",".join(c["function"]["name"] for c in calls)


def turn(base, model, i, seed, extra, key, timeout, max_tokens):
    """One request: the record for turn `i`. Whatever goes wrong is that turn's error, never a
    turn missing from the count."""
    r = random.Random(seed * 1_000_003 + i)
    task = r.choice(TASKS)(r)
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens, "tools": TOOLS,
            "tool_choice": "auto",
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]}
    body.update(extra)
    req = urllib.request.Request(f"{base}/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json",
                                  **({"Authorization": f"Bearer {key}"} if key else {})})
    finish = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            choice = json.load(resp)["choices"][0]
        finish = choice.get("finish_reason")
        kind, detail = classify(choice.get("message"))
        if finish == "length":
            kind, detail = "length", f"{kind}: {detail}"
    # Any failure, a short body or a reply of another shape too, is this turn's error, not lost.
    except Exception as e:  # noqa: BLE001
        kind, detail = "error", f"{type(e).__name__}: {e}"[:200]
    return {"turn": i, "task": task, "class": kind, "finish": finish, "detail": detail}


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
    ap.add_argument("--max-tokens", type=int, default=512, help="room for a thinking model to finish")
    ap.add_argument("--note", default="", help="what else sets the result, such as the server's flags")
    ap.add_argument("--out", help="JSON lines: the run's settings, then one per turn")
    a = ap.parse_args(argv)
    extra = json.loads(a.extra)
    config = {"base": a.base, "model": a.model, "turns": a.turns, "seed": a.seed,
              "concurrency": a.concurrency, "max_tokens": a.max_tokens, "extra": extra, "note": a.note}
    records, lock, next_turn = [], threading.Lock(), iter(range(a.turns))

    def worker():
        while True:
            with lock:
                i = next(next_turn, None)
            if i is None:
                return
            rec = turn(a.base.rstrip("/"), a.model, i, a.seed, extra, a.key, a.timeout, a.max_tokens)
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
            f.write(json.dumps({"config": config}) + "\n")
            f.writelines(json.dumps(rec) + "\n" for rec in records)
    counts = Counter(r["class"] for r in records)
    n = len(records)
    print(f"{a.model} at {a.base}: {n} turns, seed {a.seed}, max_tokens {a.max_tokens}, "
          f"extra {json.dumps(extra)}" + (f", {a.note}" if a.note else ""))
    for kind in CLASSES:
        print(f"  {kind:13} {counts[kind]:5}  {100 * counts[kind] / max(n, 1):5.1f} %")
    if n != a.turns:
        print(f"error: {a.turns - n} of {a.turns} turns went unrecorded", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
