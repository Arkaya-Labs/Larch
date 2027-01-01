"""Read every bar/point chart in a PDF and print text lines a model can quote.

Usage: python -I chart_text.py <paper.pdf> [--json out.json] [--dpi 300] [--pages-json]

With --pages-json, stdout is one JSON object {"pages": {"3": [line, ...]}} (for Larch).

Pictures: each embedded image of a page (bigger than 4% of the page) is read at its own resolution.
Drawings: a page with many drawn paths is rendered at --dpi and read whole, with the pictures read
above painted white so they are not read twice (a page may hold a photo and a drawn chart). A
turned page with pictures is not rendered, since their boxes would need turning too.
Every value is marked as read from a chart, with how closely it was read; values the reader left
out are listed as left out with the reason, so the model never fills them in from the picture by
guessing. How closely a value was read is written in words, never as "±": written "319.8 ± 1.9", the
model once took it for the paper's SE on all 7 rows of a practice paper (pb05, Mac, 1 Jan 2027),
and a bare ± also reads as an SD under the review's rules.
A chart's first line also carries its figure's caption as the page prints it (PDFFigures 2.0's caption
rule), on every chart of the figure, so a panel kept alone in a prompt keeps it too. A panel is often
named only "(a)" in the picture, and its caption says what (a) measures. Without it the model
matched pb05's enzyme panels to the wrong enzymes, differently on each run (Mac, 1 Jan 2027). A
figure whose caption sits beside it, or on a turned page, gets none.
"""
import json, os, re, sys, tempfile
import numpy as np
import cv2
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import read_chart


def fmt(v, unc):
    # print with enough digits for the range (two significant digits of the range)
    if unc <= 0 or not np.isfinite(unc):
        return f"{v:g}"
    d = max(0, int(-np.floor(np.log10(unc))) + 1)
    return f"{v:.{d}f}"


def page_pictures(page, min_share=0.04):
    """The page's pictures bigger than min_share of it, and their boxes (left, bottom, right, top)."""
    W, H = page.get_size()
    out, boxes = [], []
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=3):
        l, b, r, t = obj.get_bounds()
        if (r - l) * (t - b) < min_share * W * H:
            continue
        try:
            bm = obj.get_bitmap(render=False)
            arr = bm.to_numpy()
        except Exception:
            continue
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=2)
        mode = bm.mode if hasattr(bm, "mode") else "BGR"
        arr = arr[:, :, :3]
        if "BGR" in str(mode).upper():
            arr = arr[:, :, ::-1]
        out.append(np.ascontiguousarray(arr))
        boxes.append((l, b, r, t))
    return out, boxes


# A caption's first word and its number, as PDFFigures 2.0 finds caption candidates (allenai/pdffigures2,
# CaptionDetector.scala captionStartRegex and captionNumberRegex, Apache-2.0; Clark and Divvala 2016).
CAPTION_START = re.compile(r"^(Figure.|Figure|FIGURE|Table|TABLE||Fig.|Fig|FIG.|FIG)$")
CAPTION_NUMBER = re.compile(r"^([1-9][0-9]*.[1-9][0-9]*|[1-9][0-9]*|[IVX]+|[1-9I][0-9I]*|[A-D].[1-9][0-9]*)($|:|.)?")
# The most lines a caption runs to, its first included.
CAPTION_LINES = 8


def figure_caption_starts(text):
    """Whether a line starts a figure's caption ("Figure 3.", "Fig. 2"), not a table's."""
    w = text.split()
    if len(w) >= 3 and w[1] == ".":
        first, number = w[0], w[2]
    elif len(w) >= 2:
        first, number = w[0], w[1]
    else:
        return False
    m = CAPTION_START.match(first)
    return bool(m and m.group(1).startswith("F") and CAPTION_NUMBER.match(number))


def text_lines(page):
    """The page's printed text as lines (left, bottom, right, top, text) in page points: pdfium's text
    runs joined by row, and split where a gap wider than two line heights parts two columns."""
    tp = page.get_textpage()
    runs = [tp.get_rect(i) for i in range(tp.count_rects())]
    rows = []
    for run in sorted(runs, key=lambda r: -(r[1] + r[3]) / 2):
        mid = (run[1] + run[3]) / 2
        if rows and min(x[1] for x in rows[-1]) <= mid <= max(x[3] for x in rows[-1]):
            rows[-1].append(run)
        else:
            rows.append([run])
    out = []
    for row in rows:
        h = max(t - b for _, b, _, t in row)
        line = None
        for l, b, r, t in sorted(row):
            if line and l - line[2] <= 2 * h:
                line = [line[0], min(line[1], b), max(line[2], r), max(line[3], t)]
                continue
            if line:
                out.append(line)
            line = [l, b, r, t]
        out.append(line)
    return [(l, b, r, t, " ".join(tp.get_text_bounded(l, b, r, t).split())) for l, b, r, t in out]


def figure_caption(box, lines):
    """The caption of the figure in box (left, bottom, right, top, in page points) as the page prints it:
    the nearest figure caption across from it, under it first (as most journals place a figure's
    caption) else above it, with the lines just under its first in the same column, as PDFFigures 2.0
    takes a caption's paragraph. None when no figure caption is across from it."""
    l, b, r, t = box
    caps = [ln for ln in lines if ln[0] < r and l < ln[2] and figure_caption_starts(ln[4])]
    under = [ln for ln in caps if ln[3] <= b + (ln[3] - ln[1])]
    above = [ln for ln in caps if ln[1] >= t - (ln[3] - ln[1])]
    if under:
        first = max(under, key=lambda ln: ln[3])
    elif above:
        first = min(above, key=lambda ln: ln[1])
    else:
        return None
    text, last = [first[4]], first
    for _ in range(CAPTION_LINES - 1):
        h = last[3] - last[1]
        nxt = [ln for ln in lines if ln[0] < first[2] and first[0] < ln[2]
               and last[1] - 0.5 * h <= ln[3] <= last[1] + 0.5 * h and ln is not last]
        if not nxt:
            break
        last = max(nxt, key=lambda ln: ln[3])
        text.append(last[4])
    return " ".join(text)


def panel_box(panel, page, dpi):
    """A panel read from the page's render at dpi, as a box in page points: from its y labels to past
    its last mark, and from its top label to its bottom one."""
    ax, k = panel["axis"], dpi / 72
    x0, _, _, y1 = page.get_cropbox()
    right = max((m["px"] for m in panel["marks"]), default=ax["label_right"]) + 2 * ax["label_h"]
    return (x0 + ax["label_left"] / k, y1 - ax["bottom"] / k, x0 + right / k, y1 - ax["top"] / k)


def drawn_paths(page):
    n = 0
    for _ in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_PATH], max_depth=3):
        n += 1
    return n


def read_paper(pdf_path, dpi=300):
    pdf = pdfium.PdfDocument(pdf_path)
    charts = []
    for pno in range(len(pdf)):
        page = pdf[pno]
        pics, boxes = page_pictures(page)
        sources = [("picture", p) for p in pics]
        printed = text_lines(page) if page.get_rotation() == 0 else []
        if drawn_paths(page) >= 20 and (not pics or page.get_rotation() == 0):
            img = np.ascontiguousarray(page.render(scale=dpi / 72).to_numpy()[:, :, :3])
            # The render shows the crop box, from its top-left corner.
            x0, _, _, y1 = page.get_cropbox()
            k = dpi / 72
            for l, b, r, t in boxes:
                top, left = max(0, int((y1 - t) * k)), max(0, int((l - x0) * k))
                img[top:int((y1 - b) * k) + 1, left:int((r - x0) * k) + 1] = 255
            sources.append(("drawing", img))
        for k, (kind, arr) in enumerate(sources):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                tmp = f.name
            cv2.imwrite(tmp, arr[:, :, ::-1])
            try:
                res = read_chart.read(tmp)
            finally:
                os.unlink(tmp)
            panels = res.get("panels", [res])
            for pi, p in enumerate(panels):
                if p.get("refused") or not p.get("marks"):
                    continue
                box = boxes[k] if kind == "picture" else panel_box(p, page, dpi)
                charts.append({"page": pno + 1, "source": kind, "picture": k, "panel": pi, "axis": p["axis"], "marks": p["marks"],
                               "caption": figure_caption(box, printed)})
    return charts


# With LARCH_CHARTS_UNCERTAIN=1 (off by default) a left-out value is given after all, as an UNCERTAIN mark a
# person must check by eye, when every reason it was left out is one of these. On generated charts (seeds 77, 91) 57 of
# 58 such means were within 2% of the truth, while left-out values with any other reason (a bar that seems hidden, no
# error bar seen, touching the legend) were within 2% only 50 times in 104. Its mean and its error bar are separate
# marks ("m3u" and "m3e"), so a person can take one and not the other. On a fresh seed (123) the rule gave 67 of
# 67 means within 2% and 64 of 67 error bars within 20% (worst 31%); dropping error bars 4x off the panel's median removed
# none there, so every error bar is kept, marked uncertain. Revisit with real charts that have known values.
UNCERTAIN_OK = ("value range too wide", "axis placed from label centres", "bar top uneven")


def uncertain_ok(m):
    return m["status"] == "left_out" and bool(m["notes"]) and all(n.startswith(UNCERTAIN_OK) for n in m["notes"])


def lines(charts, uncertain=None):
    if uncertain is None:
        uncertain = os.environ.get("LARCH_CHARTS_UNCERTAIN") == "1"
    out = []
    for c in charts:
        tag = f"p{c['page']}.c{c['picture']}.{c['panel']}"
        how = "picture" if c["source"] == "picture" else "drawing"
        ax = c["axis"]
        lab = ax["labels"]
        out.append(f"[{tag} chart] Values below were READ FROM A CHART ({how} on page {c['page']}), not printed. "
                   f"Each is the bar top or point centre, then how closely it was read, which is not a spread; "
                   f"the y axis runs {min(lab):g} to {max(lab):g}."
                   + (f" Its figure's caption, printed on the page: {c['caption']}" if c.get("caption") else ""))
        for i, m in enumerate(c["marks"]):
            who = " | ".join(x for x in (m.get("group"), m.get("series")) if x) or f"mark {i + 1} from the left"
            if m["status"] == "left_out" and uncertain and uncertain_ok(m):
                why = "; ".join(m["notes"])
                out.append(f"[{tag}.m{i}u] {who}: {fmt(m['value'], m['value_unc'])} "
                           f"(read to within {fmt(m['value_unc'], m['value_unc'])}) UNCERTAIN: the reader would leave "
                           f"this value out ({why}); check it against the chart by eye")
                if m.get("err_up") is None:
                    out.append(f"[{tag}.m{i}e] {who}: no error bar read")
                else:
                    out.append(f"[{tag}.m{i}e] {who}: error bar half-length {fmt(m['err_up'], m['err_unc'])} "
                               f"(read to within {fmt(m['err_unc'], m['err_unc'])}) UNCERTAIN: check it against the "
                               f"chart by eye")
                continue
            if m["status"] == "left_out":
                out.append(f"[{tag}.m{i}] {who}: left out ({'; '.join(m['notes'])})")
                continue
            v = f"{fmt(m['value'], m['value_unc'])} (read to within {fmt(m['value_unc'], m['value_unc'])})"
            if m.get("err_up") is not None:
                e = (f"; error bar half-length {fmt(m['err_up'], m['err_unc'])} "
                     f"(read to within {fmt(m['err_unc'], m['err_unc'])})")
            else:
                e = "; no error bar read"
            extra = f" (check: {'; '.join(m['notes'])})" if m["status"] == "check" else ""
            pr = f"; the chart also prints {m['printed']:g}" if m.get("printed") is not None else ""
            out.append(f"[{tag}.m{i}] {who}: {v}{e}{pr}{extra}")
    return out


if __name__ == "__main__":
    pdf = sys.argv[1]
    dpi = int(sys.argv[sys.argv.index("--dpi") + 1]) if "--dpi" in sys.argv else 300
    charts = read_paper(pdf, dpi)
    if "--json" in sys.argv:
        json.dump(charts, open(sys.argv[sys.argv.index("--json") + 1], "w"), default=float, indent=1)
    if "--pages-json" in sys.argv:
        pages = {}
        for c in charts:
            pages.setdefault(str(c["page"]), []).extend(lines([c]))
        sys.stdout.write(json.dumps({"pages": pages}))
    else:
        print("\n".join(lines(charts)))
