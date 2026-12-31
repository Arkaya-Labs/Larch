"""Grouped bar charts for read_chart: matplotlib charts with 3-5 bars a group in flat colours,
greys, outlined white, and hatches (white bars that differ only by hatch, with the legend inside or
beside the plot, some axes not starting at 0), and a scorer that counts values kept with a wrong
series name. Usage: python grouped.py <dir> <seed> <n> [--hatch]   (makes the charts)
                    python grouped.py <dir> --score                (reads and scores them)"""
import glob, json, os, sys

import numpy as np

STYLES = [dict(color="white", edgecolor="black"), dict(color="#808080", edgecolor="black"), dict(color="black", edgecolor="black"),
          dict(color="white", edgecolor="black", hatch="///"), dict(color="#c0c0c0", edgecolor="black"),
          dict(color="white", edgecolor="black", hatch="xx")]
HATCHES = ["..", "//", "||", "\\\\\\\\", "--", "xx", "oo", "++", "\\\\", "///"]


def make(out, seed, n, hatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    for k in range(n):
        nser, ngrp = int(rng.integers(3, 6)), int(rng.integers(2, 5 if not hatch else 4))
        base = float(rng.choice([0, 2.8, 30]))
        span = float(rng.uniform(1, 30))
        vals = rng.uniform(base + 0.3 * span, base + 0.95 * span, (nser, ngrp))
        fig, ax = plt.subplots(figsize=(6, 4), dpi=int(rng.choice([150, 200])))
        w, touch = 0.8 / nser, bool(rng.random() < 0.6)
        hs = list(rng.choice(HATCHES, nser, replace=False))
        for s in range(nser):
            xs = np.arange(ngrp) + (s - (nser - 1) / 2) * w
            if hatch:
                st = dict(color="white", edgecolor="black", hatch=hs[s])
            else:
                st = STYLES[s % 6] if rng.random() < 0.6 else dict(color=plt.cm.tab10(s))
            ax.bar(xs, vals[s] - base, w if touch else w * 0.8, bottom=base, label=f"V{s+1}", linewidth=0.8, **st)
        ax.set_ylim(base, base + span * 1.15)
        ax.set_xticks(range(ngrp))
        ax.set_xticklabels([str(2012 + g) for g in range(ngrp)])
        if rng.random() < 0.5:
            ax.legend(loc="upper left", frameon=False, ncol=int(rng.choice([1, nser])), fontsize=8)
        else:
            ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
        ax.set_ylabel("Yield (t/ha)")
        fig.tight_layout()
        fig.canvas.draw()
        H = fig.canvas.get_width_height()[1]
        truth = []
        for s, cont in enumerate(ax.containers):
            for g, r in enumerate(cont.patches):
                px, py = ax.transData.transform((r.get_x() + r.get_width() / 2, base + r.get_height()))
                truth.append(dict(series=f"V{s+1}", group=str(2012 + g), value=float(vals[s][g]), px=float(px), py=float(H - py)))
        name = f"{'h' if hatch else 'g'}{k:03d}"
        fig.savefig(f"{out}/{name}.png")
        plt.close(fig)
        json.dump(dict(marks=truth, touch=touch), open(f"{out}/{name}.json", "w"))


def score(d):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import read_chart
    tot = kept = wrong_series = wrong_value = 0
    for p in sorted(glob.glob(d + "/*.png")):
        t = json.load(open(p[:-4] + ".json"))
        out = read_chart.read(p)
        marks = [m for pan in out.get("panels", [out]) for m in pan.get("marks", [])]
        for tm in t["marks"]:
            tot += 1
            c = [m for m in marks if abs(m["px"] - tm["px"]) < 4]
            if not c or c[0]["status"] != "ok":
                continue
            m = c[0]
            kept += 1
            # OCR can join the next word to a legend name ("V3 4"): the name must start it
            wrong_series += not str(m.get("series")).startswith(tm["series"])
            err = abs(m["value"] - tm["value"])
            wrong_value += err > m["value_unc"] and err > 0.01 * abs(tm["value"])
    print(f"bars {tot}, kept {kept}, kept with a wrong series {wrong_series}, kept with the truth outside the range and over 1% off {wrong_value}")


if __name__ == "__main__":
    if "--score" in sys.argv:
        score(sys.argv[1])
    else:
        make(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "--hatch" in sys.argv)
