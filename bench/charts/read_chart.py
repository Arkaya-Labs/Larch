"""Read means and error bars from a picture of a bar or point chart.

Usage: python -I read_chart.py <image> [--ocr-json f]
Prints JSON: {"axis": {...}, "marks": [...], "refused": reason?}

Method (deterministic, no learned model except OCR of the axis numbers):
  1. OCR all text; numeric labels stacked at the same right edge = y-axis tick labels.
  2. Each label is moved to its tick mark or grid line (sub-pixel); a robust linear fit gives
     value = a + b * row. Fit residual and the tick spacing are checked.
  3. Bars = solid regions (thin lines removed) that stand on the baseline; points = small compact
     marks. Each mark's top (bar) or centre (point) is measured to a fraction of a pixel.
  4. Error bars = thin lines leaving the mark at its centre column; the end is the cap's centre line
     or the line's end.
  5. Every value carries an error range from pixel size, edge disagreement and the axis fit. A value
     whose range is too wide, or a chart whose axis can't be fitted, is left out with a reason.
"""
import json, math, re, sys
from collections import Counter

import numpy as np
import cv2

# The stated range is RANGE_K times the 1-pixel-level error estimate. Chosen on the development charts
# (seed 1): at 1x the truth fell inside 79% of the time, at 2x 98%. Checked on fresh charts (seed 2).
RANGE_K = 2.0
NUM = re.compile(r"^[-−–]?\d+(?:[.,]\d+)?%?$")


def parse_num(t):
    t = t.strip().replace(" ", "").replace("−", "-").replace("–", "-").rstrip("%")
    if t.count(",") == 1 and "." not in t:
        t = t.replace(",", ".")
    t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


_OCR = None


def ocr(img):
    global _OCR
    if _OCR is None:
        from rapidocr import RapidOCR
        _OCR = RapidOCR(params={"Global.log_level": "critical"})
    r = _OCR(img)
    out = []
    if r.boxes is None:
        return out
    for b, t, s in zip(r.boxes, r.txts, r.scores):
        b = np.array(b)
        out.append({"x0": float(b[:, 0].min()), "x1": float(b[:, 0].max()), "y0": float(b[:, 1].min()),
                    "y1": float(b[:, 1].max()), "text": t, "score": float(s)})
    return out


def background(img):
    # most common light colour
    small = img.reshape(-1, 3)[:: max(1, img.shape[0] * img.shape[1] // 200000)]
    q = (small // 8).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    k = np.bincount(keys).argmax()
    return np.array([(k // 1024) * 8 + 4, ((k // 32) % 32) * 8 + 4, (k % 32) * 8 + 4], float)


def fit_line(ys, vs):
    A = np.vstack([np.ones_like(ys), ys]).T
    coef, *_ = np.linalg.lstsq(A, vs, rcond=None)
    return coef  # a, b


def y_axis(texts, diff, H, W, used=()):
    """Find the y tick labels and calibrate. Returns dict or None + reason."""
    nums = []
    for t in texts:
        if id(t) in used:
            continue
        if NUM.match(t["text"].strip()) and t["score"] > 0.6:
            v = parse_num(t["text"])
            if v is not None:
                nums.append(dict(t, v=v, yc=(t["y0"] + t["y1"]) / 2, h=t["y1"] - t["y0"], oid=id(t)))
    if len(nums) < 3:
        return None, "fewer than 3 numbers that could be axis labels"
    best = None
    for i, a in enumerate(nums):
        col = [n for n in nums if abs(n["x1"] - a["x1"]) < max(4, 0.6 * a["h"])]
        if len(col) < 3:
            continue
        col.sort(key=lambda n: n["yc"])
        # split the column where a gap is much larger than the usual spacing (charts stacked on a page)
        if len(col) >= 3:
            gaps = np.diff([n["yc"] for n in col])
            med = float(np.median(gaps))
            runs, cur = [], [col[0]]
            for g_, n in zip(gaps, col[1:]):
                if g_ > 2.5 * med:
                    runs.append(cur)
                    cur = []
                cur.append(n)
            runs.append(cur)
            col = max((r_ for r_ in runs if any(n is a for n in r_)), key=len, default=col)
            if len(col) < 3:
                continue
        # robust: try every pair, count inliers
        for p in range(len(col)):
            for q in range(p + 1, len(col)):
                y1, y2, v1, v2 = col[p]["yc"], col[q]["yc"], col[p]["v"], col[q]["v"]
                if y2 - y1 < 5 or v1 == v2:
                    continue
                b = (v2 - v1) / (y2 - y1)
                if b >= 0:  # values must rise upwards
                    continue
                a0 = v1 - b * y1
                inl = [n for n in col if abs((n["v"] - a0) / b - n["yc"]) < 0.35 * n["h"]]
                key = (len(inl), -abs(sum(n["x1"] for n in inl) / len(inl)))  # prefer more, then leftmost
                if best is None or key > best[0]:
                    best = (key, inl)
    if best is None or len(best[1]) < 3:
        return None, "no column of 3+ evenly spaced axis numbers"
    labels = sorted(best[1], key=lambda n: n["yc"])
    colall = [n for n in nums if abs(n["x1"] - labels[0]["x1"]) < max(4, 0.6 * labels[0]["h"])
              and labels[0]["yc"] - 2 * labels[0]["h"] <= n["yc"] <= labels[-1]["yc"] + 2 * labels[0]["h"]]
    if len(colall) > len(labels):
        return None, "some axis numbers don't fit the others (rounded or misread labels)"
    if len({n["v"] for n in labels}) < len(labels):
        return None, "axis numbers repeat (rounded labels)"

    vals = np.array([n["v"] for n in labels])
    steps = np.diff(vals)
    log = False
    if np.ptp(steps) > 0.01 * abs(steps).max():
        if (vals > 0).all():
            r = vals[1:] / vals[:-1]
            if np.ptp(r) < 0.01 * r.max():
                log = True
        if not log:
            return None, "axis numbers are not evenly spaced"
    xr = max(n["x1"] for n in labels)
    hmean = float(np.mean([n["h"] for n in labels]))
    # move each label to its tick mark / grid line: the darkest row near the label centre, just right of it
    ticks = []
    x0, x1 = int(xr + 1), int(min(W, xr + 1 + 1.3 * hmean))
    for n in labels:
        r0, r1 = int(max(0, n["yc"] - 0.6 * n["h"])), int(min(H, n["yc"] + 0.6 * n["h"] + 1))
        prof = diff[r0:r1, x0:x1].astype(float)
        if prof.size == 0:
            ticks.append(None)
            continue
        dark = prof > 22
        # an axis line (or a bar edge) crossing the band darkens every row: count only the other columns
        dark = dark[:, dark.mean(axis=0) < 0.95]
        prof = dark.sum(axis=1).astype(float)
        if prof.max() < 3:
            ticks.append(None)
            continue
        k = int(prof.argmax())
        # sub-pixel centroid over the run of strong rows around k
        lo, hi = k, k
        while lo > 0 and prof[lo - 1] > 0.5 * prof[k]:
            lo -= 1
        while hi < len(prof) - 1 and prof[hi + 1] > 0.5 * prof[k]:
            hi += 1
        rows = np.arange(lo, hi + 1)
        tk = r0 + float((rows * prof[lo:hi + 1]).sum() / prof[lo:hi + 1].sum())
        ticks.append(tk if abs(tk - n["yc"]) < 0.5 * n["h"] else None)
    def fit(use_ticks):
        ys = np.array([t if (use_ticks and t is not None) else n["yc"] for t, n in zip(ticks, labels)])
        keep = np.array([(t is not None) if use_ticks else True for t in ticks])
        ys, v2 = ys[keep], vals[keep]
        tv = np.log10(v2) if log else v2
        a, b = fit_line(ys, tv)
        res_px = np.abs((tv - a) / b - ys)
        rms = float(np.sqrt(np.mean(res_px ** 2))) if len(ys) > 2 else 1.0
        return ys, v2, a, b, res_px, rms
    use_ticks = sum(t is not None for t in ticks) >= 3
    ys, v2, a, b, res_px, rms = fit(use_ticks)
    # a tick search can catch something else in its band (legend swatches beside the top labels):
    # drop the worst-fitting tick while 4 or more remain; keep the result only when the rest then all
    # fit within half a pixel and at most a third were dropped, else keep every tick
    n_ticks = sum(t is not None for t in ticks)
    if use_ticks and res_px.max() > 1.0 and n_ticks > 4:
        kept, best = list(ticks), None
        while res_px.max() > 0.5 and sum(t is not None for t in ticks) > max(4, n_ticks - n_ticks // 3):
            idx = [i for i, t in enumerate(ticks) if t is not None]
            ticks[idx[int(np.argmax(res_px))]] = None
            got = fit(True)
            res_px = got[4]
            if res_px.max() <= 0.5:
                best = got
        if best is not None:
            ys, v2, a, b, res_px, rms = best
        else:
            ticks = kept
            ys, v2, a, b, res_px, rms = fit(True)
    jitter = False
    if use_ticks and res_px.max() > 1.0:
        # grid lines snapped to a coarser pixel grid (a scaled-up picture) wander by a pixel or two
        # but are not biased; label centres are biased. Keep the lines and widen the range.
        if res_px.max() <= 2.5:
            jitter = True
        else:
            use_ticks = False
            ys, v2, a, b, res_px, rms = fit(False)
    if res_px.max() > (2.5 if use_ticks else 2.0):
        return None, f"axis fit off by {res_px.max():.1f} px"
    return {"a": float(a), "b": float(b), "log": log, "labels": [float(v) for v in v2], "rows": [float(y) for y in ys],
            "on_ticks": bool(use_ticks), "rms_px": rms, "max_res_px": float(res_px.max()), "jitter": jitter, "label_right": float(xr), "label_h": hmean,
            "top": float(min(ys)), "bottom": float(max(ys)), "label_left": float(min(n["x0"] for n in labels)),
            "used": [n["oid"] for n in colall]}, None


def to_val(ax, y):
    t = ax["a"] + ax["b"] * y
    return 10 ** t if ax["log"] else t


def to_row(ax, v):
    t = math.log10(v) if ax["log"] else v
    return (t - ax["a"]) / ax["b"]


def kmeans_colors(px, kmax=8):
    px = px.astype(np.float32)
    if len(px) < 50:
        return None, None
    k = min(kmax, max(2, len(px) // 200))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lab, cen = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    # merge close centres
    groups = list(range(k))
    for i in range(k):
        for j in range(i):
            if np.linalg.norm(cen[i] - cen[j]) < 45:
                gi, gj = groups[i], groups[j]
                groups = [gj if g == gi else g for g in groups]
    lab = np.array([groups[l] for l in lab])
    cen2 = {g: px[lab == g].mean(axis=0) for g in set(lab)}
    return lab, cen2


def read(path, texts=None):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return {"refused": "cannot open image"}
    img = img[:, :, ::-1].copy()  # RGB
    H, W = img.shape[:2]
    if texts is None:
        texts = ocr(img)
    bg = background(img)
    diff = np.abs(img.astype(float) - bg).max(axis=2)  # 0 = background
    axes, used, why = [], set(), None
    for _ in range(12):
        ax_, why_ = y_axis(texts, diff, H, W, used)
        if ax_ is None:
            why = why or why_
            break
        used |= set(ax_.pop("used"))
        axes.append(ax_)
    if not axes:
        return {"refused": why, "texts": len(texts)}
    panels = []
    for ax in axes:
        # the panel ends where the next axis (to the right, overlapping rows) starts
        right = W
        for o in axes:
            if o is not ax and o["label_left"] > ax["label_right"] and o["top"] < ax["bottom"] and o["bottom"] > ax["top"]:
                right = min(right, int(o["label_left"] - 2))
        out = read_panel(img, texts, diff, bg, ax, right)
        out["panel"] = len(panels)
        panels.append(out)
    if len(panels) == 1:
        return panels[0]
    return {"panels": panels, "marks": [dict(m, panel=p["panel"]) for p in panels for m in p.get("marks", [])],
            "axis": panels[0].get("axis"), "zero_row": panels[0].get("zero_row")}


def read_panel(img, texts, diff, bg, ax, right):
    H, W = img.shape[:2]
    # text mask (labels, letters, legend words) is treated as background for marks and lines
    # OCR often reads an error bar with caps as "T", "I", "工"...: those boxes are not text
    def barlike(t):
        s_ = t["text"].strip()
        return (len(s_) == 1 and s_ in "TIl1|!+-_=[]") or (0 < len(s_) <= 2 and all(not ch.isascii() for ch in s_))
    texts = [t for t in texts if not barlike(t)]
    tmask = np.zeros((H, W), bool)
    for t in texts:
        tmask[int(max(0, t["y0"] - 2)):int(min(H, t["y1"] + 3)), int(max(0, t["x0"] - 2)):int(min(W, t["x1"] + 3))] = True
    ink = (diff > 60) & ~tmask
    # plot area: right of the y labels; rows a bit beyond the outer labels
    px0 = int(ax["label_right"] + 2)
    top = int(max(0, ax["top"] - 3 * ax["label_h"]))
    bot = int(min(H, ax["bottom"] + 0.6 * ax["label_h"] + 2))
    if not ax["on_ticks"] and not ax["log"] and 0.0 in ax["labels"]:
        # no ticks, so the scale came from label centres, which some chart tools draw off their
        # ticks (by up to a fifth of the label height). The x-axis line under a "0" shows where 0
        # really is: shift the scale onto it (one offset for all labels, as they share alignment)
        z = to_row(ax, 0.0)
        span = max(1, right - px0)
        r0_, r1_ = int(max(0, z - 0.3 * ax["label_h"])), int(min(H, z + 0.3 * ax["label_h"] + 1))
        rows_ = [r for r in range(r0_, r1_) if ink[r, px0:right].sum() / span > 0.85]
        if rows_:
            runs, cur = [], [rows_[0]]
            for r in rows_[1:]:
                if r == cur[-1] + 1:
                    cur.append(r)
                else:
                    runs.append(cur)
                    cur = [r]
            runs.append(cur)
            line = min(runs, key=lambda c: abs(float(np.mean(c)) - z))
            off = float(np.mean(line)) - z
            ax = dict(ax, a=ax["a"] - ax["b"] * off, zero_line=True)
    for _pass in range(2):
        area = np.zeros((H, W), bool)
        area[top:bot, px0:right] = True
        # remove long horizontal lines (grid, axis) and long vertical lines (axis, frame)
        ink_a = ink & area
        rowfrac = ink_a.sum(axis=1) / max(1, right - px0)
        long_rows = rowfrac > 0.6
        colfrac = ink_a.sum(axis=0) / max(1, bot - top)
        long_cols = colfrac > 0.8
        # solid regions: open with a square kernel bigger than line widths
        lw = max(2, int(round(H / 400)), line_width(ink_a))
        k = 2 * lw + 1
        solid = cv2.morphologyEx(ink_a.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).astype(bool)
        # baseline: zero row if inside, else bottom of labels range / x-axis line
        zero_row = to_row(ax, 0.0) if (not ax["log"] and min(ax["labels"]) <= 0 <= max(ax["labels"])) else None
        if zero_row is None:
            # no 0 on the axis: bars stand on the axis line, the lowest long line from the lowest
            # label down to 4 label heights below it (an axis starting at 2.8 may not label 2.8)
            span = max(1, right - px0)
            end = int(min(H, ax["bottom"] + 4 * ax["label_h"]))
            below = [r for r in range(int(ax["bottom"]) - 2, end) if (ink[r, px0:right].sum() / span) > 0.6]
            lr = np.where(long_rows)[0]
            zero_row = float(below[-1]) if below else (float(lr.max()) if len(lr) else ax["bottom"])
        # the area must reach the bars' base: with no 0 on the axis it can lie below the labels
        if zero_row + 3 <= bot:
            break
        bot = int(min(H, zero_row + 4))
    ys_, xs_ = np.nonzero(solid)
    lab, cen = kmeans_colors(img[ys_, xs_]) if len(ys_) >= 30 else (None, None)
    marks = []
    floating = []
    for g, c in (cen or {}).items():
        m = np.zeros((H, W), np.uint8)
        sel = lab == g
        m[ys_[sel], xs_[sel]] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, cc, stats, cents = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            x, y, w, h, area_px = stats[i]
            if w < 3 or h < 3:
                continue
            fill = area_px / (w * h)
            # a bar's fill can stop at its outline, a line width or two short of the axis
            tol = max(4, 2.5 * lw)
            stands = abs((y + h) - zero_row) <= tol or abs(y - zero_row) <= tol
            if stands and fill > 0.8 and w >= 4:
                kind = "bar"
            elif w <= 40 and h <= 40 and 0.5 < w / h < 2.0 and fill > 0.45 and not stands:
                kind = "point"
            else:
                if fill > 0.8 and w >= 4 and h >= 1.5 * w and not stands:
                    floating.append((x, y, w, h))
                continue
            marks.append({"kind": kind, "x": int(x), "y": int(y), "w": int(w), "h": int(h), "color": [float(v) for v in c]})
    bars_ = [m for m in marks if m["kind"] == "bar"]
    floating = [f for f in floating if not any(min(f[0] + f[2], b_["x"] + b_["w"]) - max(f[0], b_["x"]) > 0 for b_ in bars_)]
    if len(floating) >= 2:
        return {"axis": ax, "marks": [], "refused": "boxes or floating bars (box plot?): not read, needs a person"}
    # one mark per place: when marks overlap (JPEG edge colours make slivers), keep the biggest
    marks.sort(key=lambda m: -m["w"] * m["h"])
    kept = []
    for m in marks:
        ov = False
        for k2 in kept:
            ox = min(m["x"] + m["w"], k2["x"] + k2["w"]) - max(m["x"], k2["x"])
            oy = min(m["y"] + m["h"], k2["y"] + k2["h"]) - max(m["y"], k2["y"])
            if ox > 0.3 * min(m["w"], k2["w"]) and (oy > -2 or (m["kind"] == "bar" and k2["kind"] == "bar")):
                ov = True
                break
        if not ov:
            kept.append(m)
    marks = kept
    # white bars with dark edges: closed dark rectangles standing on the baseline
    marks += outline_bars(diff, tmask, area, zero_row, lw, marks)
    # framed bars win over what was found inside them: a hatch's dots and strokes are no marks,
    # and a light fill's patch is the same bar measured less well
    framed = framed_bars(img, diff, tmask, area, zero_row, lw, [])
    def within(m, f):
        cx_ = m["x"] + m["w"] / 2
        return f["x"] - lw <= cx_ <= f["x"] + f["w"] + lw and min(m["x"] + m["w"], f["x"] + f["w"]) - max(m["x"], f["x"]) > 0.3 * m["w"] \
            and m["y"] >= f["y"] - 2 * lw - 2
    marks = [m for m in marks if not any(within(m, f) for f in framed)] + framed
    if not marks:
        return {"axis": ax, "marks": [], "refused": "no bars or points found"}
    # legend swatches: a mark with a word just to its right and not on the baseline
    words = [t for t in texts if not NUM.match(t["text"].strip())]
    out = []
    for mk in marks:
        leg = None
        for t in words:
            if 0 <= t["x0"] - (mk["x"] + mk["w"]) < 2.5 * max(mk["h"], 6) and t["y0"] - 4 <= mk["y"] + mk["h"] / 2 <= t["y1"] + 4:
                leg = t["text"]
        if leg is not None and (mk["kind"] == "point" or mk["h"] < 3 * ax["label_h"] and mk["kind"] == "bar" and mk["h"] < 0.15 * (zero_row - ax["top"])):
            mk["legend_text"] = leg
            mk["is_legend"] = True
        out.append(mk)
    for m in out:
        m["app"] = appearance(img, m["x"], m["y"], m["w"], m["h"], lw,
                              bar=m["kind"] == "bar" and not m.get("is_legend"))
        m["patch"] = patch(img, m["x"], m["y"], m["w"], m["h"], lw, bar=m["kind"] == "bar" and not m.get("is_legend"))
    marks = [m for m in out if not m.get("is_legend")]
    legend = [m for m in out if m.get("is_legend")]
    legend += find_legend(img, diff, tmask, texts, words, (top, bot, px0, right), lw)
    raw = diff > 50
    # inside text boxes keep only long vertical strokes (an error bar passing a letter), not the letters
    vlen = max(8, int(2.0 * ax["label_h"]))
    longv = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((vlen, 1), np.uint8)).astype(bool)
    lines = raw & (~tmask | longv)
    legbox = None
    inside_leg = [m for m in legend if not m.get("outside")]
    if inside_leg:
        # keep the biggest tight cluster (a legend is one block)
        best_c = []
        for m0 in inside_leg:
            cl = [m for m in inside_leg if abs(m["y"] - m0["y"]) < 6 * ax["label_h"] and abs(m["x"] - m0["x"]) < 0.6 * (right - px0)]
            if len(cl) > len(best_c):
                best_c = cl
        inside_leg = best_c
        legend_in = inside_leg
        xs0 = [m["x"] for m in legend_in]; ys0 = [m["y"] for m in legend_in]
        xs1 = [m["x"] + m["w"] for m in legend_in]; ys1 = [m["y"] + m["h"] for m in legend_in]
        for m in legend_in:
            for t in words:
                if t["text"] == m["legend_text"]:
                    xs1.append(t["x1"]); ys0.append(t["y0"]); ys1.append(t["y1"])
        pad = 0.8 * ax["label_h"]
        legbox = (min(xs0) - pad, min(ys0) - pad, max(xs1) + pad, max(ys1) + pad)
    # thin long horizontal lines (grid, axis) become gaps in the line mask (bridged by the walk)
    L = max(15, int(0.3 * (right - px0)))
    hl = cv2.morphologyEx(((diff > 50) & area).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, L), np.uint8)).astype(bool)
    thick = cv2.morphologyEx(hl.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2 * lw + 2, 1), np.uint8)).astype(bool)
    lines[hl & ~thick] = False
    res = []
    for mk in marks:
        mk["lw"] = lw
        r_ = measure(img, diff, lines, mk, ax, zero_row, bg, texts, tmask)
        r_["app"], r_["patch"] = mk.get("app"), mk.get("patch")
        if legbox is not None:
            ends = [r_["row"]]
            if r_.get("err_up") is not None:
                ends.append(to_row(ax, r_["value"] + r_["err_up"]) if r_["row"] < zero_row or r_["kind"] == "point" else r_["row"])
            if legbox[0] <= r_["px"] <= legbox[2] and min(ends) - 3 <= legbox[3] and max(ends) + 3 >= legbox[1]:
                r_["status"] = "left_out"
                r_["notes"].append("touches the legend")
        res.append(r_)
    # series names from legend by colour
    # the x-axis labels sit under the marks: page text beside a chart (a rendered PDF page) and
    # the y axis's own labels are no group names
    gx0 = max(px0, min((r["px"] for r in res), default=px0) - 2 * ax["label_h"])
    gx1 = min(right, max((r["px"] for r in res), default=right) + 2 * ax["label_h"])
    dividers = label_dividers(diff, zero_row, ax, gx0, gx1, lw)
    for r in res:
        hit = match_series(r.pop("app", None), legend, r.pop("patch", None), r.get("color"), r["kind"] == "bar")
        if hit is not None:
            r["series"] = hit["legend_text"]
        legend_rows = [(l["y"], l["y"] + l["h"]) for l in legend]
        # legend words are series names, not groups, even where the legend reader missed their row
        names = [str(l.get("legend_text") or "").casefold() for l in legend]
        gtexts = [
            t for t in texts
            if not any(t["y0"] - 4 <= (a_ + b_) / 2 <= t["y1"] + 4 for a_, b_ in legend_rows)
            and not any(len(t["text"].strip()) >= 2 and t["text"].strip().casefold() in n for n in names)
        ]
        r["group"] = group_label(gtexts, r["px"], zero_row, ax, gx0, gx1, dividers)
    # several marks under one group label are told apart only by their series: one that no legend
    # entry names cannot be told from its neighbours, so it keeps its value but no series name and
    # goes out flagged for a person to check, never with a guessed name
    per_group = Counter(r.get("group") for r in res)
    # two bars of one series clash only when closer than one group's width: k bars a group stand one
    # pitch apart, so the same series in the next group is at least k pitches away (group labels can
    # run together, "Shandaweel Giza 20", and cannot be relied on to split the groups)
    live = sorted((r for r in res if r.get("series") is not None and r["status"] in ("ok", "check")), key=lambda r: r["px"])
    steps = [b["px"] - a["px"] for a, b in zip(live, live[1:]) if b["px"] - a["px"] > 1]
    pitch = float(np.median(steps)) if steps else 0.0
    k = max(2, len({str(l.get("legend_text")) for l in legend}))
    clash = set()
    for i, a in enumerate(live):
        for b in live[i + 1:]:
            if b["px"] - a["px"] >= (k - 0.5) * pitch:
                break
            if a["series"] == b["series"] and a.get("group") == b.get("group"):
                clash.update((id(a), id(b)))
    for i, r in enumerate(res):
        if r["status"] not in ("ok", "check"):
            continue
        if r.get("series") is None and (len(legend) >= 2 or per_group[r.get("group")] >= 2):
            why = "not matched to one legend entry"
        elif id(r) in clash:
            # each series stands once in a group: two bars matched to one entry means one is wrong
            why = "another bar in its group matched the same legend entry"
        else:
            continue
        r["status"] = "check"
        r["series"] = None
        r["notes"].append(why + ": series not known, check it on the chart")
    res.sort(key=lambda r: r["px"])
    # one mark per place: the same bar found twice (by its fill and by its frame) is given once
    uniq = []
    for r in res:
        if any(abs(r["px"] - q["px"]) < 1.5 and abs(r["row"] - q["row"]) < 1.5 for q in uniq):
            continue
        uniq.append(r)
    return {"axis": ax, "zero_row": zero_row, "marks": uniq}


def line_width(ink):
    """Typical thickness of thin lines (error bars, caps, axes): the most common short run length of
    ink across rows and down columns."""
    runs = []
    for arr in (ink, ink.T):
        a = arr.astype(np.int8)
        d = np.diff(np.pad(a, ((0, 0), (1, 1))), axis=1)
        starts = np.argwhere(d == 1)
        ends = np.argwhere(d == -1)
        if len(starts) == 0:
            continue
        L = ends[:, 1] - starts[:, 1]
        runs.append(L[(L >= 1) & (L <= 8)])
    if not runs:
        return 2
    allr = np.concatenate(runs)
    if len(allr) == 0:
        return 2
    return int(np.bincount(allr).argmax())


def appearance(img, x, y, w, h, lw, bar=False):
    """What a bar and its legend swatch share: the mean colour, the grey-level spread (0 for a
    flat fill, high for hatching) and the hatch's line direction, of the mark's inside without
    its outline. For a bar only its
    lower part counts, below any error bar or letter drawn over its top."""
    i = int(lw) + 1
    x0, x1, y0, y1 = x + i, x + w - i, y + i, y + h - i
    if bar:
        y0 = max(y0, y + int(0.4 * h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        x0, x1, y0, y1 = x, x + w, y, y + h
    a = img[int(y0):int(y1), int(x0):int(x1)].astype(float)
    g = a.mean(axis=2)
    # line direction of a hatch: how much the grey level changes along x, along y and along the
    # two diagonals (vertical lines change along x only, "/" lines along one diagonal only)
    grad = [np.abs(np.diff(g, axis=1)).mean(), np.abs(np.diff(g, axis=0)).mean(),
            np.abs(g[1:, 1:] - g[:-1, :-1]).mean(), np.abs(g[1:, :-1] - g[:-1, 1:]).mean()]
    return [float(v) for v in a.reshape(-1, 3).mean(axis=0)] + [float(g.std())] + [float(v) for v in grad]


def patch(img, x, y, w, h, lw, bar=False):
    """The grey inside of a mark (as `appearance` takes it), to compare a hatch with a swatch's."""
    i = int(lw) + 1
    x0, x1, y0, y1 = x + i, x + w - i, y + i, y + h - i
    if bar:
        y0 = max(y0, y + int(0.4 * h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return img[int(y0):int(y1), int(x0):int(x1)].astype(np.float32).mean(axis=2)


def hatch_match(bar, swatch):
    """How well a swatch's hatch repeats inside a bar: the best normalised cross-correlation of the
    swatch's inside slid over the bar's (template matching), from -1 to 1. The same hatch drawn at
    the same scale matches near 1 wherever it is aligned; another hatch does not."""
    if bar is None or swatch is None:
        return None
    t = swatch[: min(swatch.shape[0], bar.shape[0]), : min(swatch.shape[1], bar.shape[1])]
    if t.shape[0] < 3 or t.shape[1] < 3 or t.std() < 1 or bar.std() < 1:
        return None
    fwd = float(cv2.matchTemplate(bar, t, cv2.TM_CCOEFF_NORMED).max())
    # and the other way, a piece of the bar inside the swatch: "--" repeats inside "++", but not
    # "++" inside "--"
    ph, pw = max(3, int(0.6 * t.shape[0])), max(3, int(0.6 * t.shape[1]))
    y0, x0 = (bar.shape[0] - ph) // 2, (bar.shape[1] - pw) // 2
    piece = bar[y0:y0 + ph, x0:x0 + pw]
    if piece.std() < 1:
        return None
    return min(fwd, float(cv2.matchTemplate(swatch, piece, cv2.TM_CCOEFF_NORMED).max()))


def hatched(app):
    """Whether a mark's inside is patterned (`appearance`): any grey-level spread or step beyond a
    flat fill's noise. Thin hatch lines spread the grey little but still step it."""
    return app[3] > 6 or max(app[4:8]) > 3


def match_series(app, legend, bar_patch=None, color=None, is_bar=True):
    """The legend entry whose swatch looks like the mark (`appearance`), or None when none is close
    or two are about as close: the legend-matching step of bar-chart extraction (ReVision, Savva et
    al. 2011; ChartOCR, Luo et al. 2021), with a margin so a doubtful match is not guessed."""
    if not legend or app is None:
        return None
    # hatched bars go by their hatch: the swatch whose
    # pattern repeats best inside the bar, by a clear margin, and only among hatched swatches
    if is_bar and hatched(app):
        sc = sorted(((hatch_match(bar_patch, l.get("patch")), k) for k, l in enumerate(legend) if l.get("app") and hatched(l["app"])),
                    key=lambda q: -(q[0] if q[0] is not None else -2))
        sc = [q for q in sc if q[0] is not None]
        other = [q for q in sc[1:] if sc and legend[q[1]].get("legend_text") != legend[sc[0][1]].get("legend_text")]
        if not sc or sc[0][0] < 0.6 or (other and sc[0][0] - other[0][0] < 0.15):
            return None
        best = legend[sc[0][1]]
        if np.linalg.norm(np.array(app[:3]) - np.array(best["app"][:3])) > 60:
            return None
        # and the hatch runs the same ways: the grey-level steps along x, y and the diagonals
        # point the same way (cosine 0.95 or more), so "||" is not taken for "++" in a narrow bar
        g1, g2 = np.array(app[4:8]), np.array(best["app"][4:8])
        if float(g1 @ g2) < 0.95 * float(np.linalg.norm(g1) * np.linalg.norm(g2)):
            return None
        return best
    # flat fills and markers go by colour (the mark's own colour cluster), as before; a bar's
    # hatched swatch is not a flat one's match
    legend = [l for l in legend if not (is_bar and l.get("app") and hatched(l["app"]))]
    c0 = np.array(color if color is not None else app[:3], float)
    d = sorted((float(np.linalg.norm(c0 - np.array(l["color"], float))), k) for k, l in enumerate(legend))
    # the margin is to the nearest entry with another name (one entry can be found twice)
    other = [q for q in d[1:] if d and legend[q[1]].get("legend_text") != legend[d[0][1]].get("legend_text")]
    if not d or d[0][0] >= 60 or (other and other[0][0] - d[0][0] < 15):
        return None
    return legend[d[0][1]]


def find_legend(img, diff, tmask, texts, words, box, lw):
    """Small solid swatches followed by words, outside the plot rows. Each swatch's label is read
    on its own (OCR of the strip between it and the next swatch), since OCR often boxes a whole
    legend line as one text."""
    top, bot, px0, right = box
    H, W = diff.shape
    m = (diff > 60).astype(np.uint8)
    k = max(5, 2 * lw + 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    words = [t for t in words if not re.match(r"^[a-hA-H]{1,4}\*?$", t["text"].strip())]  # significance letters
    cands = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if not (4 <= w <= 80 and 4 <= h <= 40) or a < 0.6 * w * h:
            continue
        # a word must start or run just right of it
        if a < 0.85 * w * h:
            continue
        if not any(t["y0"] - 4 <= y + h / 2 <= t["y1"] + 4 and t["x1"] > x + w and t["x0"] - (x + w) < 2.0 * (t["y1"] - t["y0"])
                   and w >= 0.4 * (t["y1"] - t["y0"]) and 0.3 * (t["y1"] - t["y0"]) <= h <= 1.5 * (t["y1"] - t["y0"]) for t in words):
            continue
        cands.append((x, y, w, h, i))
    # outlined swatches (white, grey or hatched inside a dark frame): a small rectangle whose four
    # sides are ink, with a word just right of it
    ink = (diff > 60).astype(np.uint8)
    cnts, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)  # a legend can sit inside the plot frame
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (6 <= w <= 80 and 6 <= h <= 40) or cv2.contourArea(c) < 0.9 * w * h:
            continue
        sides = [ink[y, x:x + w].mean(), ink[y + h - 1, x:x + w].mean(), ink[y:y + h, x].mean(), ink[y:y + h, x + w - 1].mean()]
        if min(sides) < 0.8 or any(abs(x - q[0]) <= 2 and abs(y - q[1]) <= 2 for q in cands):
            continue
        if not any(t["y0"] - 4 <= y + h / 2 <= t["y1"] + 4 and t["x1"] > x + w and t["x0"] - (x + w) < 2.0 * (t["y1"] - t["y0"])
                   and w >= 0.4 * (t["y1"] - t["y0"]) and 0.3 * (t["y1"] - t["y0"]) <= h <= 1.5 * (t["y1"] - t["y0"]) for t in words):
            continue
        cands.append((x, y, w, h, None))
    if len(cands) > 24:  # not a legend: something else (other panels' bars, a table)
        cands = []
    out = []
    for x, y, w, h, i in cands:
        same = [c for c in cands if c[0] > x and abs((c[1] + c[3] / 2) - (y + h / 2)) < h]
        x_end = min([c[0] for c in same], default=min(W, x + w + 20 * h)) - 1
        y0_, y1_ = int(max(0, y + h / 2 - 1.2 * h - 4)), int(min(H, y + h / 2 + 1.2 * h + 4))
        crop = img[y0_:y1_, int(x + w + 1):int(x_end)]
        if crop.size == 0:
            continue
        # OCR misses lone short words in tight crops: pad with background and enlarge
        pad_ = int(crop.shape[0])
        big = cv2.copyMakeBorder(crop, pad_, pad_, pad_, pad_, cv2.BORDER_CONSTANT, value=[int(v) for v in img[0, 0]])
        big = cv2.resize(big, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        sub = sorted(ocr(big), key=lambda q: q["x0"])
        if not sub:
            continue
        label = " ".join(q["text"] for q in sub if q["x0"] < sub[0]["x1"] + 3 * (sub[0]["y1"] - sub[0]["y0"]))
        app = appearance(img, x, y, w, h, lw)
        pt = patch(img, x, y, w, h, lw)
        if i is None:
            c = np.array(app[:3])
        else:
            ys_, xs_ = np.nonzero(cc[y:y + h, x:x + w] == i)
            c = img[y + ys_, x + xs_].astype(float).mean(axis=0)
        out.append({"kind": "legend", "x": int(x), "y": int(y), "w": int(w), "h": int(h), "color": [float(v) for v in c], "app": app, "patch": pt,
                    "legend_text": label.strip(), "is_legend": True,
                    "outside": not (top <= y + h / 2 <= bot and px0 <= x <= right)})
    return out


def framed_bars(img, diff, tmask, area, zero_row, lw, have):
    """Bars drawn as a dark frame whatever is inside (white, light grey, hatched), standing on the
    base line, found from their side lines: vertical strokes that reach the base, taken in pairs,
    with the bar's top at the first dark row that spans the pair. Bars that touch share a side
    line. A row that runs on past both sides is a grid line, not a top. Each is given as its
    inside, as `outline_bars` gives one, so `measure` finds its top edge the same way."""
    H, W = diff.shape
    dark = (diff > 120) & area & ~tmask
    vlen = max(6, 3 * lw)
    vert = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((vlen, 1), np.uint8)).astype(bool)
    z, tol = int(round(zero_row)), int(max(4, 2.5 * lw))
    rows = np.nonzero(area.any(axis=1))[0]
    if not len(rows):
        return []
    a_top = int(rows.min())
    cols = []
    for x in range(W):
        lo = max(0, z - tol - vlen)
        rr = np.nonzero(vert[lo:min(H, z + tol + 1), x])[0]
        if not len(rr) or lo + rr.max() < z - tol:
            continue
        t = lo + int(rr.max())
        while t - 1 >= 0 and vert[t - 1, x]:
            t -= 1
        cols.append((x, t))
    edges = []
    for x, t in cols:
        if edges and x - edges[-1][1] <= 1:
            edges[-1][1], edges[-1][2] = x, min(edges[-1][2], t)
        else:
            edges.append([x, x, t])
    # a frame or axis line runs to the top of the plot; a bar's side is a thin line
    edges = [e for e in edges if e[1] - e[0] <= 2 * lw + 1 and e[2] > a_top + 2]
    out, reach = [], 3 * lw + 2
    for a, b in zip(edges, edges[1:]):
        xl, xr = a[1] + 1, b[0] - 1
        if xr - xl < 4:
            continue
        top = next((r for r in range(max(a[2], b[2]), z - 2) if dark[r, xl:xr + 1].mean() > 0.9), None)
        if top is None:
            continue
        left_on = dark[top, max(0, a[0] - reach):a[0]].all() if a[0] - reach >= 0 else False
        right_on = dark[top, b[1] + 1:min(W, b[1] + 1 + reach)].all() if b[1] + reach < W else False
        if left_on and right_on:
            continue
        # nor is the plot's own frame (a long line across most of the plot)
        if dark[top].sum() > 0.6 * max(1, area[top].sum()):
            continue
        y = top
        while y < z and dark[y, xl:xr + 1].mean() > 0.9:
            y += 1
        h = z - y
        if h < 3 or any(min(xr + 1, m["x"] + m["w"]) - max(xl, m["x"]) > 0.5 * (xr - xl + 1) for m in have if m["kind"] == "bar"):
            continue
        out.append({"kind": "bar", "x": int(xl), "y": int(y), "w": int(xr - xl + 1), "h": int(h), "outline": True, "top_line": int(top), "_l": a, "_r": b})
    # vertical hatch lines are side lines too and cut a bar into slices of one height: join
    # neighbours with the same top that share a side line (two touching bars of exactly one height
    # join too, and then match no legend swatch, so they are left out, not misnamed)
    merged = []
    for c in out:
        p_ = merged[-1] if merged else None
        if p_ is not None and p_["_r"] is c["_l"] and abs(p_["y"] - c["y"]) <= 1:
            p_["w"], p_["_r"] = c["x"] + c["w"] - p_["x"], c["_r"]
            p_["y"], p_["h"] = min(p_["y"], c["y"]), max(p_["y"] + p_["h"], c["y"] + c["h"]) - min(p_["y"], c["y"])
            p_["top_line"] = min(p_["top_line"], c["top_line"])
        else:
            merged.append(c)
    for c in merged:
        c.pop("_l"), c.pop("_r")
        c["color"] = appearance(img, c["x"], c["y"], c["w"], c["h"], 0, bar=True)[:3]
    return merged


def outline_bars(diff, tmask, area, zero_row, lw, have):
    dark = ((diff > 120) & ~tmask & area).astype(np.uint8)
    cnts, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    if hier is None:
        return out
    for i, c in enumerate(cnts):
        if hier[0][i][3] < 0:  # want holes (inner contours)
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 4 or h < 3:
            continue
        if cv2.contourArea(c) < 0.85 * w * h:
            continue
        if abs((y + h) - zero_row) > 3 * lw + 3:
            continue
        # skip if a solid bar already covers it
        if any(abs(m["x"] - x) < w / 2 and m["kind"] == "bar" and abs(m["w"] - w) < w / 2 for m in have):
            continue
        # inner region must be light (white fill)
        if diff[y + h // 4: y + 3 * h // 4 + 1, x + w // 4: x + 3 * w // 4 + 1].mean() > 40:
            continue
        out.append({"kind": "bar", "x": int(x), "y": int(y), "w": int(w), "h": int(h), "color": [255.0, 255.0, 255.0], "outline": True})
    return out


def _cap_near(lines, cx, lo, hi, LW):
    """A horizontal line through the centre column within a few rows (an error-bar cap)."""
    for rr in range(max(0, lo - 2 * LW), min(lines.shape[0], hi + 2 * LW)):
        if longest_run_through(lines[rr], int(round(cx))) >= 5:
            # and the vertical error line meets it
            c = int(round(cx))
            if lines[max(0, rr - 2):rr + 3, max(0, c - 1):c + 2].any():
                return True
    return False


def measure(img, diff, lines, mk, ax, zero_row, bg, texts, tmask_=None):
    LW = mk.get("lw", max(2, int(round(img.shape[0] / 400))))
    x, y, w, h = mk["x"], mk["y"], mk["w"], mk["h"]
    H = img.shape[0]
    cx = x + (w - 1) / 2.0
    up = (y + h / 2) < zero_row
    r = {"kind": mk["kind"], "px": cx, "color": mk["color"], "status": "ok", "notes": []}
    if mk["kind"] == "bar":
        # boundary rows on several columns away from the centre (error bar runs up the centre)
        cols = [int(round(x + f * (w - 1))) for f in (0.12, 0.2, 0.28, 0.72, 0.8, 0.88)]
        edges = []
        for c in cols:
            cd = diff[:, c].astype(float)
            inside_row = int(y + h * (0.5 if h < 8 else 0.8)) if up else int(y + h * 0.2)
            if mk.get("outline"):
                # the top edge is the first dark row spanning (nearly) the whole bar width;
                # error-bar caps inside the bar are narrower and are skipped
                step = -1 if up else 1
                xa, xb = x + 2, x + w - 2
                # where the bar's side lines end (caps inside the bar don't stop them)
                ends_ = []
                for sc in (x - 1, x, x + 1, x + w - 2, x + w - 1, x + w):
                    if not (0 <= sc < diff.shape[1]):
                        continue
                    q, gap_ = int(y + h / 2), 0
                    last = None
                    while 0 <= q < H and gap_ <= 1:
                        if diff[q, sc] > 60:
                            last, gap_ = q, 0
                        else:
                            gap_ += 1
                        q += step
                    if last is not None:
                        ends_.append(last)
                side_end = float(np.median(ends_)) if ends_ else None
                if mk.get("top_line") is not None:
                    # a framed bar's top line was found from its side lines' tops: its inner
                    # columns cross the hatch, and a shared side line runs on up a taller neighbour
                    side_end = float(mk["top_line"])
                yy = int(y + h / 2)
                blks, blk = [], []
                while 0 <= yy < H and abs(yy - (y + h / 2)) < H:
                    frac_ = (diff[yy, xa:xb] > 60).mean() if xb > xa else 0
                    if frac_ > 0.85:
                        blk.append(yy)
                    elif blk:
                        blks.append(blk)
                        blk = []
                        if side_end is None or abs(yy - side_end) > 2 * LW + 4 and (yy - side_end) * step > 0:
                            break
                    yy += step
                if blk:
                    blks.append(blk)
                if blks and side_end is not None:
                    blk = min(blks, key=lambda b_: abs(np.mean(b_) - side_end))
                elif blks:
                    blk = blks[0]
                else:
                    blk = []
                if blk:
                    wts = np.array([diff[q, xa:xb].mean() for q in blk + [blk[-1] + step, blk[0] - step] if 0 <= q < H])
                    rows_ = np.array([q for q in blk + [blk[-1] + step, blk[0] - step] if 0 <= q < H])
                    edges.append(float((rows_ * wts).sum() / wts.sum()))
                else:
                    edges.append(float(y))
                continue
            lvl = cd[inside_row]
            # include a darker edge line: walk until the column returns near background
            yy = inside_row
            step = -1 if up else 1
            while 0 <= yy + step < H and cd[yy + step] > 0.5 * max(lvl, 30):
                yy += step
            # use a half-max of the last run (edge line or fill)
            L_ = max(lvl, 30)
            ca = min(1.0, cd[yy] / L_)
            cb = min(1.0, cd[yy + step] / L_) if 0 <= yy + step < H else 0.0
            # area rule: pixel yy spans yy-0.5..yy+0.5; covered share ca, the next one cb
            bound = yy - step * 0.5 + step * (ca + cb)
            # if the outermost run differs in colour from the fill (edge line, cap), its centre is the boundary
            fillc = img[inside_row, c].astype(float)
            cdist = np.abs(img[:, c].astype(float) - fillc).max(axis=1)
            run = []
            q = yy
            while 0 <= q < H and cdist[q] > 45 and len(run) < 4 * LW + 4:
                run.append(q)
                q -= step
            if run and 0 <= q < H and cdist[q] <= 45 and len(run) < 4 * LW + 4:
                wts = cdist[run]
                # include the faint outer pixel (anti-aliasing) in the weighting
                o = yy + step
                rr = list(run) + ([o] if 0 <= o < H else [])
                ww = np.array([min(cd[k_], cdist[k_]) for k_ in rr], float)
                bound = float((np.array(rr) * ww).sum() / max(ww.sum(), 1e-6))
            edges.append(bound)
        edges = np.array(edges)
        y0 = float(np.median(edges))
        # hidden part (e.g. behind a legend): the bar's own colour appears again further along
        colr = np.array(mk["color"])
        step = -1 if up else 1
        # a solid patch of the bar's colour across most of its width, a few pixels past the top
        xa_, xb_ = x + max(1, w // 8), x + w - max(1, w // 8)
        run = 0
        yy = int(round(y0)) + step * 3
        while 0 <= yy < H and abs(yy - y0) < 0.8 * H and xb_ > xa_:
            seg = img[yy, xa_:xb_].astype(float)
            match = ((np.abs(seg - colr).max(axis=1) < 25) & (diff[yy, xa_:xb_] > 40)).mean()
            if match > 0.8:
                run += 1
                if run >= max(8, 3 * LW):
                    r["status"] = "left_out"
                    r["notes"].append("bar seems partly hidden (its colour goes on past the top)")
                    break
            else:
                run = 0
            yy += step
        # something else sitting right on the bar top (a legend box, a label): the top is not reliable
        side = [c for c in cols]
        off = 3 * LW + 3
        rr0 = int(round(y0)) + step * off
        if 0 <= rr0 < H and r["status"] == "ok":
            lo_, hi_ = min(rr0, rr0 + step * 2), max(rr0, rr0 + step * 2) + 1
            band = (diff[lo_:hi_, side] > 40) & ~tmask_[lo_:hi_][:, side]
            # an error-bar cap ending in these rows is expected, not a problem
            capcols = [c for c in side if abs(c - cx) <= 0.5 * w]
            if band.size and band.mean() > 0.6 and not _cap_near(lines, cx, lo_, hi_, LW):
                r["status"] = "left_out"
                r["notes"].append("something touches the bar top")
        spread = float(np.ptp(edges)) if len(edges) > 1 else 0.0
        if spread > 1.5:
            r["notes"].append(f"bar top uneven by {spread:.1f} px")
    else:
        # sub-pixel centre: colour-match profile over the marker's middle columns
        colr = np.array(mk["color"])
        c0, c1 = max(0, x + w // 4), min(img.shape[1], x + w - w // 4)
        r0, r1 = max(0, y - 4), min(H, y + h + 4)
        sub = img[r0:r1, c0:c1].astype(float)
        dist = np.abs(sub - colr).max(axis=2)
        bgd = np.abs(colr - bg).max()
        cov = np.clip(1 - dist / max(bgd, 1), 0, 1).max(axis=1)
        if cov.sum() > 0:
            y0 = r0 + float((np.arange(len(cov)) * cov).sum() / cov.sum())
        else:
            y0 = y + (h - 1) / 2.0
        spread = 0.5
    edge_unc = 0.5 + spread / 2
    # error bars along the centre column(s)
    def walk(direction):
        best = None
        for c in range(int(round(cx)) - 1, int(round(cx)) + 2):
            if c < 0 or c >= lines.shape[1]:
                continue
            col = lines[:, c]
            if mk["kind"] == "bar":
                yy = int(round(y0)) + direction * 1
                if (direction < 0) != up:  # going into the bar: need a colour different from the fill
                    return None
            else:
                # leave the marker first: walk out while the pixel still has the marker's colour
                yy = int(round(y0))
                mcol = np.array(mk["color"])
                while 0 <= yy < H and abs(yy - y0) < h / 2 + 2 and np.abs(img[yy, c].astype(float) - mcol).max() < 60:
                    yy += direction
                marker_edge = yy
            gap, end, n = 0, None, 0
            while 0 <= yy < len(col):
                if col[yy]:
                    end, gap = yy, 0
                    n += 1
                else:
                    gap += 1
                    if gap > 2:
                        break
                yy += direction
            if end is not None and (best is None or abs(end - y0) > abs(best - y0)):
                best = end
        if best is None:
            return None
        # cap: horizontal run at the end row(s) -> use the cap's centre line
        e = best
        rows = [rr for rr in range(e - 3, e + 4) if 0 <= rr < H]
        cap_rows = []
        for rr in rows:
            run = longest_run_through(lines[rr], int(round(cx)))
            if run >= 5:
                cap_rows.append(rr)
        if cap_rows:
            # cap rows contiguous nearest the end
            cr = [rr for rr in cap_rows if abs(rr - e) <= 2]
            if cr:
                return float(np.mean(cr)), True
        return float(e) + 0.5 * direction * 0 , False
    marker_edge = None
    upw = walk(-1 if up else 1)
    dnw = walk(1 if up else -1) if mk["kind"] == "point" else None
    b = abs(ax["b"])
    cal_unc = (ax["max_res_px"] if ax["jitter"] else ax["rms_px"]) if ax["on_ticks"] else max(1.5, ax["max_res_px"], 0 if ax.get("zero_line") else 0.12 * ax["label_h"])
    # (label boxes sit off their ticks by 0.02 of their height on 27 real axes, up to 0.18 on generated ones)
    if not ax["on_ticks"]:
        r["notes"].append("axis placed from label centres (no tick marks found)")
    val = to_val(ax, y0)
    unc_px = RANGE_K * math.hypot(edge_unc, cal_unc)
    r["value"] = val
    r["value_unc"] = abs(to_val(ax, y0 + unc_px) - val) if ax["log"] else unc_px * b
    r["row"] = y0
    min_len = 1.5 if mk["kind"] == "bar" else h / 2 + 2
    if mk["kind"] == "point":
        for nm, wv in (("upw", upw), ("dnw", dnw)):
            if wv is not None and abs(wv[0] - y0) < min_len:
                r["notes"].append("error bar no longer than the marker (hidden)")
        if dnw is not None and abs(dnw[0] - y0) < min_len:
            dnw = None
    if upw is not None and abs(upw[0] - y0) >= min_len:
        e_row, cap = upw
        r["err_up"] = abs(to_val(ax, e_row) - val)
        r["err_unc"] = RANGE_K * math.hypot(edge_unc, 0.5 if cap else 1.0) * b
        r["cap"] = cap
    else:
        r["err_up"] = None
        r["notes"].append("no error bar seen above" if up else "no error bar seen")
    if dnw is not None and abs(dnw[0] - y0) >= min_len:
        r["err_down"] = abs(to_val(ax, dnw[0]) - val)
        if r.get("err_up") is not None and abs(r["err_down"] - r["err_up"]) > 2 * r["err_unc"] + 1.5 * b:
            r["notes"].append("error bar not symmetric")
    # printed number just above the mark / error bar (Excel data labels)
    top_row = (to_row(ax, val + (r.get("err_up") or 0)) if not ax["log"] else y0)
    for t in texts:
        if NUM.match(t["text"].strip()) and t["x0"] - 3 <= cx <= t["x1"] + 3 and -3 * ax["label_h"] < t["y1"] - min(y0, top_row) <= 3:
            pv = parse_num(t["text"])
            if pv is not None and pv not in ax["labels"]:
                r["printed"] = pv
    # reliability gate
    if r["value_unc"] > 0.02 * max(abs(r["value"]), 1e-12):
        r["status"] = "left_out"
        r["notes"].append("value range too wide for a meta-analysis")
    if "error bar not symmetric" in r["notes"]:
        r["status"] = "check"
    return r


def longest_run_through(row, c):
    if c < 0 or c >= len(row) or not row[c]:
        # allow one pixel off
        for d in (-1, 1):
            if 0 <= c + d < len(row) and row[c + d]:
                c = c + d
                break
        else:
            return 0
    l = c
    while l > 0 and row[l - 1]:
        l -= 1
    r = c
    while r < len(row) - 1 and row[r + 1]:
        r += 1
    return r - l + 1


def label_dividers(diff, zero_row, ax, x0, x1, lw):
    """Thin vertical lines under the x axis, which split a multi-level axis into its labels' cells
    (Excel draws them): (x, top row, bottom row) of each, longer than 1.5 label heights."""
    H, W = diff.shape
    h = ax["label_h"]
    r0, r1 = int(zero_row) + 2, int(min(H, zero_row + 8 * h))
    a, b = int(max(0, x0 - h)), int(min(W, x1 + h))
    if r1 - r0 < 1.5 * h or b <= a:
        return []
    dark = diff[r0:r1, a:b] > 20  # dividers are often light grey (Excel: about 32 off white)
    found = []
    for k in range(dark.shape[1]):
        col = dark[:, k]
        # longest run of ink down this column
        best, start, run_start = (0, 0), None, 0
        for r, v in enumerate(np.append(col, False)):
            if v and start is None:
                start = r
            elif not v and start is not None:
                if r - start > best[0]:
                    best, run_start = (r - start, start), start
                start = None
        if best[0] >= 1.5 * h and best[1] <= 3:
            found.append((a + k, r0 + best[1], r0 + best[1] + best[0]))
    # neighbouring columns are one line; a wide run is a bar below zero, not a divider
    out, group = [], []
    for f in found + [(None, 0, 0)]:
        if group and (f[0] is None or f[0] - group[-1][0] > 1):
            if len(group) <= 2 * lw:
                out.append((float(np.mean([g[0] for g in group])), min(g[1] for g in group), max(g[2] for g in group)))
            group = []
        if f[0] is not None:
            group.append(f)
    return out


def group_label(texts, cx, zero_row, ax, x0=None, x1=None, dividers=()):
    """The x-axis words that name the mark's group, from the axis down, joined with " / ". Each
    label names a cell of the axis: up to the divider lines beside it (`label_dividers`), and no
    further than halfway to the next label on its line. So a product name centred under its bars
    names all of them, not only the bars beneath its letters. A label box that a divider crosses
    (OCR joined two cells' words) is split there. Lines of one cell ("Terra Sorb" over "Complex")
    are joined with a space when they nearly touch. Only labels inside the panel (x0..x1) count."""
    h = ax["label_h"]
    mid = lambda t: (t["x0"] + t["x1"]) / 2
    inside = lambda t: (x0 is None or mid(t) >= x0) and (x1 is None or mid(t) <= x1)
    below = [t for t in texts if t["y0"] >= zero_row - 2 and t["y0"] - zero_row < 8 * h and inside(t)]
    crossing = lambda t: [d for d in dividers if d[1] <= (t["y0"] + t["y1"]) / 2 <= d[2]]
    split = []
    for t in below:
        cuts = sorted(d[0] for d in crossing(t) if t["x0"] + 3 < d[0] < t["x1"] - 3)
        edges, text = [t["x0"]] + cuts + [t["x1"]], t["text"]
        if not cuts:
            split.append(t)
            continue
        idx = [0] + [round(len(text) * (c - t["x0"]) / (t["x1"] - t["x0"])) for c in cuts] + [len(text)]
        for k in range(len(edges) - 1):
            part = text[idx[k]:idx[k + 1]].strip()
            if part:
                split.append(dict(t, x0=edges[k], x1=edges[k + 1], text=part))
    split.sort(key=lambda t: t["y0"])
    lines = []
    for t in split:
        if lines and t["y0"] - lines[-1][0]["y0"] < 0.6 * h:
            lines[-1].append(t)
        else:
            lines.append([t])
    out, last = [], zero_row  # out: (text, cell, bottom row)
    for line in lines:
        # stop at the first big vertical gap or a long line (the caption or text below the chart)
        if min(t["y0"] for t in line) - last > 1.6 * h or any(len(t["text"]) > 40 for t in line):
            break
        last = max(t["y1"] for t in line)
        # a lone word off the middle (a legend entry under the chart) names no group unless it
        # goes on the label above it; a centred one (the axis title) names them all
        lone = len(line) == 1 and x0 is not None and x1 is not None and abs(mid(line[0]) - (x0 + x1) / 2) > (x1 - x0) / 4
        line.sort(key=mid)
        for k, t in enumerate(line):
            # a divider bounds the cell where no other label of the line stands before it;
            # else the cell ends halfway to the next label
            prev = mid(line[k - 1]) if k else -np.inf
            nxt = mid(line[k + 1]) if k + 1 < len(line) else np.inf
            ds = [d[0] for d in crossing(t)]
            left = [d for d in ds if prev < d <= mid(t)]
            right = [d for d in ds if mid(t) <= d < nxt]
            lo = max(left) if left else (prev + mid(t)) / 2
            hi = min(right) if right else (mid(t) + nxt) / 2
            if lo <= cx <= hi:
                same = out and all(abs(a - b) < h / 2 or a == b for a, b in zip(out[-1][1], (lo, hi)))
                if same and t["y0"] - out[-1][2] < 0.25 * h:
                    out[-1] = (out[-1][0] + " " + t["text"], (lo, hi), t["y1"])
                elif not lone:
                    out.append((t["text"], (lo, hi), t["y1"]))
    return " / ".join(o[0] for o in out) if out else None

if __name__ == "__main__":
    p = sys.argv[1]
    texts = None
    if "--ocr-json" in sys.argv:
        texts = json.load(open(sys.argv[sys.argv.index("--ocr-json") + 1]))
    out = read(p, texts)
    print(json.dumps(out, indent=1, default=float))
