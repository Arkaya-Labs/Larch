"""Table of the Qwen 4 chat runs: total tok/s per engine and load, each run and the mean, with TTFT / TPOT medians."""
import glob, json, os, re, statistics as st, sys

d = sys.argv[1]
cells = {}
for f in sorted(glob.glob(os.path.join(d, "*.json"))):
    m = re.match(r"(larch|strata)-r(\d)-?(p\w+)?-c(\d+)\.json", os.path.basename(f))
    if not m:
        continue
    eng = m[1] + ("" if m[1] == "larch" else f" ({m[3]})")
    s = json.load(open(f))["summary"]
    reqs = json.load(open(f))["requests"]
    gen_per_req = s["gen_tokens"] / max(1, s["requests"])
    work = (s["requests"], sum(r["prompt_tokens"] or 0 for r in reqs), s["gen_tokens"], s["wall_s"])
    cells.setdefault((eng, int(m[4])), []).append((s["agg_tok_s"], s["ttft_p50_s"], s["tpot_p50_ms"], gen_per_req, s["failures"], work))
for (eng, n), runs in sorted(cells.items(), key=lambda x: (x[0][1], x[0][0])):
    agg = [r[0] for r in runs]
    print(f"{n:>2} chats  {eng:<17} runs {', '.join(f'{a:.1f}' for a in agg):<14} mean {st.mean(agg):6.1f} tok/s"
          f"  ttft p50 {', '.join(f'{r[1]:.2f}' for r in runs)} s  tpot p50 {', '.join(f'{r[2]:.1f}' for r in runs)} ms"
          f"  tokens/answer {', '.join(f'{r[3]:.0f}' for r in runs)}  failures {sum(r[4] for r in runs)}")
    # The same turns on both sides: what was asked, what came back, and how long it took.
    for turns, prompt, gen, wall in (r[5] for r in runs):
        print(f"            turns {turns}  prompt tokens {prompt}  answer tokens {gen}  wall {wall:.1f} s  turns/s {turns / wall:.2f}")
