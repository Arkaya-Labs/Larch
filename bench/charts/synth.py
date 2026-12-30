"""Make synthetic charts with known values (bars / points with error bars) as JPEG/PNG + truth JSON.
Usage: python synth.py <out_dir> <n> <seed>"""
import json, os, sys, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

PALETTES = {
    "vivid": ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#e6e600"],
    "excel": ["#4472C4", "#ED7D31", "#A5A5A5", "#FFC000", "#5B9BD5", "#70AD47"],
    "gray": ["#202020", "#7f7f7f", "#bfbfbf", "#505050", "#a0a0a0", "#e0e0e0"],
    "white": ["#ffffff"] * 6,
}

def nice_top(v):
    e = 10 ** np.floor(np.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * e >= v:
            return m * e
    return 10 * e

def one(rng, path_base):
    kind = rng.choice(["bar", "bar", "bar", "point"])
    nser = rng.randint(1, 5)
    ngrp = rng.randint(2, 6)
    scale = 10 ** rng.uniform(-1.5, 3.5)
    base = rng.uniform(0.3, 1.0) * scale
    vals = np.array([[base * rng.uniform(0.5, 1.5) for _ in range(nser)] for _ in range(ngrp)])
    errs = vals * np.array([[rng.uniform(0.01, 0.25) for _ in range(nser)] for _ in range(ngrp)])
    pal = rng.choice(list(PALETTES))
    if kind == "point" and pal == "white":
        pal = "vivid"
    cols = PALETTES[pal]
    grid = rng.random() < 0.5
    caps = rng.choice([0, 3, 5, 8])
    ecol = rng.choice(["black", "#404040", "#808080"])
    upper_only = kind == "bar" and rng.random() < 0.25
    letters = rng.random() < 0.35
    dpi = rng.choice([100, 150, 200, 300])
    w, h = rng.uniform(3.2, 7.0), rng.uniform(2.4, 4.5)
    fs = rng.uniform(7, 12)
    plt.rcParams.update({"font.size": fs, "font.family": rng.choice(["DejaVu Sans", "DejaVu Serif", "Liberation Sans", "Liberation Serif"])})
    fig, ax = plt.subplots(figsize=(w, h), dpi=dpi)
    width = 0.8 / nser
    truth = []
    for s in range(nser):
        xs = np.arange(ngrp) + (s - (nser - 1) / 2) * width
        v, e = vals[:, s], errs[:, s]
        yerr = np.vstack([np.zeros_like(e), e]) if upper_only else e
        if kind == "bar":
            ax.bar(xs, v, width * rng.uniform(0.75, 0.95) if s == 0 else width * 0.85, color=cols[s % 6],
                   edgecolor="black" if pal == "white" or rng.random() < 0.3 else None, linewidth=0.8, label=f"T{s+1}",
                   yerr=yerr, capsize=caps, error_kw={"ecolor": ecol, "elinewidth": rng.choice([0.6, 0.8, 1.2])})
        else:
            ax.errorbar(xs, v, yerr=e, fmt=rng.choice(["o", "s", "^", "D"]), color=cols[s % 6], ecolor=ecol,
                        capsize=caps, markersize=rng.uniform(4, 8), label=f"T{s+1}", elinewidth=1)
        for g in range(ngrp):
            truth.append({"series": s, "group": g, "x": float(xs[g]), "value": float(v[g]),
                          "err_up": float(e[g]), "err_down": 0.0 if upper_only else float(e[g])})
            if letters:
                ax.text(xs[g], v[g] + e[g] * 1.05 + 0.02 * vals.max(), rng.choice(["a", "b", "ab", "c", "bc"]),
                        ha="center", va="bottom", fontsize=fs * 0.8)
    top = nice_top((vals + errs).max() * rng.uniform(1.05, 1.3))
    if kind == "bar":
        ax.set_ylim(0, top)
    else:
        lo = max(0.0, (vals - errs).min() * rng.uniform(0.5, 0.9))
        ax.set_ylim(lo, top)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=rng.randint(4, 9)))
    if rng.random() < 0.3:
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f" if top < 50 else "%.1f"))
    if grid:
        ax.yaxis.grid(True, color="#d0d0d0", linewidth=0.7)
        ax.set_axisbelow(True)
    if rng.random() < 0.5:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.set_xticks(np.arange(ngrp))
    ax.set_xticklabels([f"G{g+1}" for g in range(ngrp)])
    ax.set_ylabel(rng.choice(["Yield (t/ha)", "Mean", "Score", "Dry weight (g)"]))
    if nser > 1:
        ax.legend(fontsize=fs * 0.8, loc=rng.choice(["upper right", "upper left", "lower center"]), ncol=nser if rng.random() < .5 else 1)
    fig.tight_layout()
    fig.canvas.draw()
    # pixel x for each truth mark (image coordinates, origin top-left)
    H = fig.canvas.get_width_height()[1]
    for t in truth:
        px, py = ax.transData.transform((t["x"], t["value"]))
        t["px"], t["py"] = float(px), float(H - py)
    fmt = rng.choice(["jpg", "jpg", "png"])
    q = rng.choice([60, 75, 90])
    img = path_base + "." + fmt
    if fmt == "jpg":
        fig.savefig(img, dpi=dpi, pil_kwargs={"quality": q})
    else:
        fig.savefig(img, dpi=dpi)
    fig.savefig(path_base + ".pdf")  # vector copy for the drawing reader
    plt.close(fig)
    meta = {"image": os.path.basename(img), "kind": kind, "palette": pal, "grid": grid, "caps": caps, "dpi": dpi,
            "upper_only": upper_only, "letters": letters, "fmt": fmt, "jpeg_q": q if fmt == "jpg" else None,
            "ylim": list(ax.get_ylim()), "marks": truth}
    json.dump(meta, open(path_base + ".json", "w"), indent=1)

if __name__ == "__main__":
    out, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    rng = random.Random(seed)
    for i in range(n):
        one(rng, os.path.join(out, f"s{seed}_{i:03d}"))
