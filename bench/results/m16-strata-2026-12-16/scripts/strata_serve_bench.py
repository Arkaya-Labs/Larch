"""Warm prefill and decode of strata-inkling --serve over its line protocol, in one process.

usage: strata_serve_bench.py ENGINE MODEL OUT.json [extra engine args...]
Sends a warm-up prompt, then the timed prompts twice; every prompt has fresh random ids so no prefix is reused.
"""
import json, random, subprocess, sys, time

engine, model, out = sys.argv[1:4]
extra = sys.argv[4:]
rng = random.Random(20261216)
# Plain-vocabulary ids (Strata's own bench uses 100..1100); special tokens sit at the top of this vocab.
ids = lambda n: [rng.randrange(1000, 190000) for _ in range(n)]

p = subprocess.Popen([engine, "--serve", "--native", model, "--draft", "off", "--max-context", "4096", *extra],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def line():
    s = p.stdout.readline()
    if not s:
        raise SystemExit(f"engine exited ({p.wait()})")
    return s.rstrip("\n")


while not (l := line()).startswith("READY"):
    pass


def gen(prompt, max_new):
    t0 = time.perf_counter()
    p.stdin.write(f"GEN {max_new} temperature=0 {','.join(map(str, prompt))}\n")
    p.stdin.flush()
    toks = []
    while True:
        l = line()
        if l.startswith("T "):
            toks.append(int(l.split()[1]))
        elif l.startswith("ERR"):
            raise SystemExit(l)
        elif l.startswith("DONE"):
            f = l.split()
            gen_n, plen, pms, dms, reason, reused = int(f[1]), int(f[2]), float(f[3]), float(f[4]), f[5], int(f[8])
            return dict(prompt=plen, gen=gen_n, prompt_ms=pms, decode_ms=dms, reason=reason, reused=reused,
                        prefill_tok_s=plen / pms * 1e3, decode_tok_s=(gen_n - 1) / dms * 1e3 if gen_n > 1 else None,
                        wall_ms=(time.perf_counter() - t0) * 1e3, prompt_ids=prompt, tokens=toks)


rows = [dict(warmup=True, **gen(ids(256), 8))]
for rnd in (1, 2):
    for n, g in ((512, 128), (2048, 32)):
        rows.append(dict(round=rnd, **gen(ids(n), g)))
p.stdin.write("QUIT\n")
p.stdin.flush()
p.wait(timeout=120)
json.dump(rows, open(out, "w"), indent=1)
for r in rows:
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k not in ("prompt_ids", "tokens")})
