"""Greedy agreement on natural prompts. Encodes plain ASCII text with the GGUF's own BPE (tokenizer.hf.json from
strata-inkling --export-tokenizer), then:
  crosscheck2.py strata ENGINE MODEL TOKENIZER OUT.json   -> Strata's greedy ids over its --serve protocol
  crosscheck2.py larch URL TOKENIZER STRATA.json OUT.json  -> larch serve's text for the same ids, compared
"""
import json, re, subprocess, sys, threading, urllib.request

PROMPTS = [
    "The history of the printing press began in the fifteenth century, when",
    "Question: Why is the sky blue during the day but red at sunset?\nAnswer:",
    "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n",
    "Here is a short list of tips for staying focused while studying:\n1.",
]
N_NEW = 64


def tokenizer(path):
    tj = json.load(open(path))
    vocab = dict(tj["model"]["vocab"])
    merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in tj["model"]["merges"]]
    rank = {m: i for i, m in enumerate(merges)}
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    enc_b = {b: chr(c) for b, c in zip(bs, cs)}
    dec_b = {v: k for k, v in enc_b.items()}
    inv = {i: t for t, i in vocab.items()}
    inv.update({a["id"]: a["content"] for a in tj.get("added_tokens", [])})
    # The o200k-style split, ASCII-only (the prompts are ASCII).
    pat = re.compile(r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+(?:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*(?:'s|'t|'re|'ve|'m|'ll|'d)?"
                     r"|[0-9]{1,3}| ?[^\sA-Za-z0-9]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")

    def bpe(word):
        parts = list(word)
        while len(parts) > 1:
            best = min(((rank.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))))
            if best[0] == 1 << 30:
                break
            i = best[1]
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return [vocab[p] for p in parts]

    def encode(text):
        assert "".join(pat.findall(text)) == text, "split lost characters"
        return [t for w in pat.findall(text) for t in bpe("".join(enc_b[b] for b in w.encode()))]

    def decode(ids):
        return bytes(dec_b[ch] for i in ids for ch in inv[i]).decode("utf-8", "replace")

    return encode, decode


if sys.argv[1] == "strata":
    engine, model, tok, out = sys.argv[2:6]
    encode, decode = tokenizer(tok)
    p = subprocess.Popen([engine, "--serve", "--native", model, "--draft", "off", "--max-context", "4096"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    # An engine that never gets ready is stopped after ten minutes, which ends the read below.
    slow = threading.Timer(600, p.kill)
    slow.start()
    while not (l := p.stdout.readline()).startswith("READY"):
        if not l or l.startswith("ERR"):
            slow.cancel(); p.kill()
            raise SystemExit(f"engine did not get ready (exit {p.wait()}): {l!r}")
    slow.cancel()
    rows = []
    for text in PROMPTS:
        ids = encode(text)
        assert decode(ids) == text
        p.stdin.write(f"GEN {N_NEW} temperature=0 {','.join(map(str, ids))}\n"); p.stdin.flush()
        toks = []
        while not (l := p.stdout.readline()).startswith("DONE"):
            if l.startswith("T "):
                toks.append(int(l.split()[1]))
            elif l.startswith("ERR") or not l:
                p.kill(); p.wait()
                raise SystemExit(f"engine stopped mid-answer: {l!r}")
        rows.append(dict(text=text, prompt_ids=ids, tokens=toks, strata=decode(toks)))
        print(repr(rows[-1]["strata"][:120]))
    p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(timeout=120)
    json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
else:
    url, tok, strata, out = sys.argv[2:6]
    encode, decode = tokenizer(tok)
    rows = json.load(open(strata))
    for r in rows:
        body = json.dumps({"prompt": r["prompt_ids"], "max_tokens": len(r["tokens"]), "temperature": 0}).encode()
        req = urllib.request.Request(url + "/v1/completions", body, {"Content-Type": "application/json"})
        r["larch"] = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["text"]
        s, l = r["strata"], r["larch"]
        r["common_prefix_chars"] = next((k for k in range(min(len(s), len(l))) if s[k] != l[k]), min(len(s), len(l)))
        r["identical"] = s == l
        print(r["identical"], r["common_prefix_chars"], len(s), len(l), repr(s[:80]), "|", repr(l[:80]))
    json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
