#!/usr/bin/env python3
"""Scripted coding-agent replay against any OpenAI-compatible server (stdlib only).

Each agent starts from a real OpenCode request (system prompt + 10 tools, ~9k tokens), with its own task
line, then runs --turns turns. A turn sends the whole conversation (stateless, as every agent client
does), times it, then appends a FIXED assistant tool call and a FIXED ~1.5k-token tool result, so every
engine sees exactly the same prompts whatever the model answered. This measures what an agent loop
costs per turn: prefill of the new part, prefix reuse, first token, decode.

Modes:
  --max-tokens 1      prefill/reuse cost only (thinking does not matter)
  --max-tokens 512    a real turn, model thinks or not as the server does by default
Use --extra '{"chat_template_kwargs":{"enable_thinking":false}}' (llama-server, mlx) or
--extra '{"reasoning_effort":"none"}' (Ollama) to ask a server to skip thinking.

Requests stream by default, as every agent client does, so first_s is time to first token;
--no-stream turns that off.

Writes one JSON line per request to --out and prints a summary: prompt tokens per turn, cached share
and first-token p50/p95 over turns 2 and later. `--summary FILE` prints it for an earlier run.

Fair settings. An engine that cuts a long prompt without an error looks fast, so give every engine
room for the whole conversation (agents x the longest prompt, ~25k tokens at 10 turns):
  Ollama:       OLLAMA_CONTEXT_LENGTH=32768 (and OLLAMA_NUM_PARALLEL=agents) before `ollama serve`;
                its OpenAI endpoint cannot raise the context per request.
  llama-server: -c is split across -np slots, so -np AGENTS -c AGENTS*32768.
  larch serve:  32,768 by default; --set max_context=N to change it.
  mlx_lm.server, Splash: no prompt limit to set.
Then pass `--reference` a run from an engine known to keep the whole prompt (Larch's own tokenizer
count on the same GGUF is a good one): any request whose prompt_tokens falls short of the reference's
on the same agent and turn is flagged TRUNCATED and the run exits 1.
"""
import argparse, json, random, statistics, sys, threading, time, urllib.request

WORDS = ("fn let mut self impl struct enum match Some None Ok Err return pub use mod crate where "
         "async await loop for while if else true false Vec String usize u32 Option Result Box Arc "
         "Mutex clone iter map collect unwrap expect into from len push insert get key value").split()


def tool_result(agent, turn, n_words):
    r = random.Random(agent * 1000 + turn)
    lines, line = [], []
    for _ in range(n_words):
        line.append(r.choice(WORDS))
        if len(line) >= 12:
            lines.append(" ".join(line)); line = []
    body = "\n".join(f"{i+1}: {l}" for i, l in enumerate(lines))
    return f"<path>/home/user/project/src/file_{agent}_{turn}.rs</path>\n<type>file</type>\n<content>\n{body}\n</content>"


def post(url, body, stream, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer x"})
    t0 = time.perf_counter()
    first = first_answer = None
    usage, finish, text, calls, reasoning = None, None, "", 0, 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if not stream:
            d = json.loads(r.read())
            c = d["choices"][0]
            first = first_answer = time.perf_counter() - t0
            m = c["message"]
            text = m.get("content") or ""
            calls = len(m.get("tool_calls") or [])
            reasoning = len(m.get("reasoning_content") or m.get("reasoning") or "")
            return dict(first_s=first, first_answer_s=first_answer, e2e_s=time.perf_counter() - t0,
                        usage=d.get("usage"), finish=c.get("finish_reason"), text_chars=len(text),
                        tool_calls=calls, reasoning_chars=reasoning)
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices") or []:
                delta = c.get("delta") or {}
                now = time.perf_counter() - t0
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if rc:
                    reasoning += len(rc)
                    first = first or now
                if delta.get("content"):
                    text += delta["content"]
                    first = first or now
                    first_answer = first_answer or now
                if delta.get("tool_calls"):
                    calls = max(calls, max(tc.get("index", 0) for tc in delta["tool_calls"]) + 1)
                    first = first or now
                    first_answer = first_answer or now
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
    return dict(first_s=first, first_answer_s=first_answer, e2e_s=time.perf_counter() - t0, usage=usage,
                finish=finish, text_chars=len(text), tool_calls=calls, reasoning_chars=reasoning)


def agent(i, a, base, out, lock, start):
    msgs = [dict(m) for m in base["messages"][:2]]
    msgs[1]["content"] = (f"Task {i}: the build in crate_{i} fails. Read the files you need, find the bug and fix it. "
                          + msgs[1]["content"])
    start.wait()
    for t in range(a.turns):
        body = {"model": a.model, "messages": msgs, "tools": base["tools"], "tool_choice": "auto",
                "max_tokens": a.max_tokens, "temperature": 0, "stream": a.stream}
        if a.stream:
            body["stream_options"] = {"include_usage": True}
        body.update(json.loads(a.extra))
        rec = dict(engine=a.engine, agent=i, turn=t, t_start=time.time())
        try:
            rec.update(post(a.url + "/v1/chat/completions", body, a.stream, a.timeout))
        except Exception as e:  # recorded, not hidden
            rec["error"] = f"{type(e).__name__}: {getattr(e, 'read', lambda: b'')()[:300]!r} {e}"
        with lock:
            out.write(json.dumps(rec) + "\n"); out.flush()
            u = rec.get("usage") or {}
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            print(f"{a.engine} a{i} t{t} prompt={u.get('prompt_tokens')} cached={cached} "
                  f"gen={u.get('completion_tokens')} first={rec.get('first_s')} e2e={rec.get('e2e_s', 0):.2f} "
                  f"calls={rec.get('tool_calls')} finish={rec.get('finish')} err={rec.get('error','')[:120]}",
                  flush=True)
        cid = f"call_{i}_{t}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
                     "function": {"name": "read", "arguments": json.dumps({"filePath": f"/home/user/project/src/file_{i}_{t}.rs"})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": tool_result(i, t, a.result_words)})


def summarize(path, engine=None, reference=None, slack=0.9, since=0.0):
    """Prints the per-turn summary of the JSONL at `path`; returns the number of truncated requests.

    A request is truncated when its prompt_tokens is below `slack` times the reference's for the same
    agent and turn. The slack allows for tokenizers that differ a little across engines.
    """
    recs = [json.loads(l) for l in open(path) if l.strip()]
    # --out appends, so a run summarizes only its own requests.
    recs = [r for r in recs if (engine is None or r.get("engine") == engine) and r.get("t_start", 0) >= since]
    ref = {}
    if reference:
        for l in open(reference):
            if l.strip():
                r = json.loads(l)
                p = (r.get("usage") or {}).get("prompt_tokens")
                if p:
                    ref[(r["agent"], r["turn"])] = p
    short, errors = [], 0
    for r in recs:
        errors += "error" in r
        p = (r.get("usage") or {}).get("prompt_tokens")
        want = ref.get((r["agent"], r["turn"]))
        if want and (p is None or p < slack * want):
            short.append(f"a{r['agent']} t{r['turn']} prompt={p} reference={want}")
    later = [r for r in recs if r.get("turn", 0) >= 1 and "error" not in r]
    firsts = sorted(r["first_s"] for r in later if r.get("first_s") is not None)
    prompt = sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in later)
    cached = sum(((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                 for r in later)

    def pct(q):
        return firsts[min(len(firsts) - 1, int(q * len(firsts)))] if firsts else None
    turns = {}
    for r in recs:
        turns.setdefault(r["turn"], []).append((r.get("usage") or {}).get("prompt_tokens"))
    print(f"{path}: {len(recs)} requests, {errors} errors")
    for t in sorted(turns):
        print(f"  turn {t}: prompt_tokens {turns[t]}")
    p50, p95 = pct(0.5), pct(0.95)
    print(f"  turns 2+: cached {cached}/{prompt} ({cached / prompt:.0%})" if prompt else "  turns 2+: no usage")
    if p50 is not None:
        print(f"  turns 2+: first token p50 {p50:.2f} s, p95 {p95:.2f} s")
    for s in short:
        print(f"  TRUNCATED {s}")
    if not reference:
        print("  prompt_tokens not checked: pass --reference to catch an engine that cuts the prompt")
    return len(short)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url")
    p.add_argument("--engine")
    p.add_argument("--model", default="local")
    p.add_argument("--fixture", default="crates/larch/tests/serve-opencode.json")
    p.add_argument("--agents", type=int, default=1)
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--max-tokens", type=int, default=1)
    p.add_argument("--result-words", type=int, default=1100, help="~1.5k tokens per tool result")
    p.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--extra", default="{}")
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--out")
    p.add_argument("--reference", help="JSONL of a run that kept the whole prompt, to catch truncation")
    p.add_argument("--summary", help="only summarize this earlier JSONL")
    a = p.parse_args()
    if a.summary:
        sys.exit(1 if summarize(a.summary, None, a.reference) else 0)
    if not (a.url and a.engine and a.out):
        p.error("--url, --engine and --out are required to run")
    base = json.load(open(a.fixture))
    lock, start = threading.Lock(), threading.Barrier(a.agents)
    t0, since = time.perf_counter(), time.time()
    with open(a.out, "a") as out:
        ts = [threading.Thread(target=agent, args=(i, a, base, out, lock, start)) for i in range(a.agents)]
        [t.start() for t in ts]; [t.join() for t in ts]
    print(f"{a.engine}: {a.agents} agents x {a.turns} turns wall {time.perf_counter() - t0:.1f} s", flush=True)
    sys.exit(1 if summarize(a.out, a.engine, a.reference, since=since) else 0)


if __name__ == "__main__":
    main()
