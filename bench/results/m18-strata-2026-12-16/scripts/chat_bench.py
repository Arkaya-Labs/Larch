"""W2-style multi-turn chats through an OpenAI /v1/chat/completions server, for servers that take no token-id prompts.

usage: chat_bench.py URL MODEL WORKLOAD.jsonl CONCURRENCY OUT.json

N closed-loop clients take conversations in file order and run each one's turns back to back. A turn's request is every
message before it (the scripted answers as history), greedy, thinking off, streamed, capped at the turn's max_tokens;
answers may end at the model's end of turn (Strata's chat API has no ignore_eos), so tok/s is generated tokens / wall.
"""
import http.client, json, queue, sys, threading, time, urllib.parse

url, model, workload, n, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
convs = [json.loads(l) for l in open(workload) if l.strip()][:n] if n <= 8 else [json.loads(l) for l in open(workload) if l.strip()]
u = urllib.parse.urlsplit(url)
work = queue.Queue()
for c in convs:
    work.put(c)
rows, lock = [], threading.Lock()


def turn(client, conv, i, msgs, max_tokens):
    body = json.dumps({"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
                       "reasoning_effort": "none"})
    h = http.client.HTTPConnection(u.hostname, u.port, timeout=1800)
    t0 = time.perf_counter()
    h.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = h.getresponse()
    if r.status != 200:
        return dict(client=client, conv=conv, turn=i, error=f"{r.status} {r.read()[:200]!r}")
    first, chunks, usage = None, 0, None
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        ev = json.loads(line[5:])
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content") or d.get("reasoning_content"):
                chunks += 1
                if first is None:
                    first = time.perf_counter()
    done = time.perf_counter()
    h.close()
    gen = (usage or {}).get("completion_tokens") or chunks
    return dict(client=client, conv=conv, turn=i, prompt_tokens=(usage or {}).get("prompt_tokens"), gen_tokens=gen,
                usage=usage is not None, t_submit=t0, t_first=first, t_done=done, error=None)


def client(k):
    while True:
        try:
            c = work.get_nowait()
        except queue.Empty:
            return
        m = c["messages"]
        for i, msg in enumerate(m):
            if msg["role"] != "assistant":
                continue
            hist = [{"role": x["role"], "content": x["content"]} for x in m[:i]]
            row = turn(k, c["id"], i, hist, msg["max_tokens"])
            with lock:
                rows.append(row)


start = time.perf_counter()
ts = [threading.Thread(target=client, args=(k,)) for k in range(n)]
[t.start() for t in ts]
[t.join() for t in ts]
ok = [r for r in rows if not r["error"]]
pct = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))] if xs else None
ttft = [r["t_first"] - r["t_submit"] for r in ok if r["t_first"]]
tpot = [(r["t_done"] - r["t_first"]) / (r["gen_tokens"] - 1) for r in ok if r["t_first"] and r["gen_tokens"] > 1]
wall = max(r["t_done"] for r in ok) - min(r["t_submit"] for r in ok) if ok else 0
gen = sum(r["gen_tokens"] for r in ok)
summary = dict(url=url, model=model, workload=workload, concurrency=n, conversations=len(convs), requests=len(rows),
               failures=len(rows) - len(ok), gen_tokens=gen, wall_s=wall, agg_tok_s=gen / wall if wall else 0,
               ttft_p50_s=pct(ttft, 0.5), tpot_p50_ms=(pct(tpot, 0.5) or 0) * 1e3, usage_reported=all(r["usage"] for r in ok))
json.dump(dict(summary=summary, requests=rows), open(out, "w"), indent=1)
print(json.dumps(summary))
