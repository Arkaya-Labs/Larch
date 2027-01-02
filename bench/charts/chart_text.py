"""Read every bar/point chart in a PDF and print text lines a model can quote.

Usage: python -I chart_text.py <paper.pdf> [--json out.json] [--dpi 300] [--pages-json] [--images DIR]

With --pages-json, stdout is one JSON object {"pages": {"3": [line, ...]}} (for Larch).
With --images DIR too, each picture or drawing it read charts from is written to DIR twice, as printed
and with the reader's marks numbered on it in red (Set-of-Mark prompting, Yang et al. 2023, arXiv
2310.11441), and the object also holds "pictures": for each, its files, its caption and the line id of
each number ("p3.c0.0.m1" for number 1), so a vision model can say what each measured mark is
(Larch's meta_analysis::chart_labels).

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


# Pictures for a vision model: a small one is scaled up so its legend and axis text are readable, a
# big one down so it costs fewer image tokens (the sizes of the M5 smoke test, 1 Jan 2027).
MIN_W, MAX_W = 1000, 1400


def marked_pictures(arr, charts, out_dir, name):
    """Write `arr` (RGB) as <name>.png and <name>.marked.png, with each mark of `charts` (the panels
    read from it) numbered in red just above it, and return the picture's entry for --pages-json.
    A drawing is cut to its panels' axes with room for the legend below. A label that would sit on an
    earlier one moves up, so two marks on one bar both show."""
    marks = [(f"p{c['page']}.c{c['picture']}.{c['panel']}.m{i}", m["px"], m["row"])
             for c in charts for i, m in enumerate(c["marks"])]
    x0 = y0 = 0
    if charts[0]["source"] == "drawing":
        x0 = max(0, int(min(c["axis"]["label_left"] for c in charts) - 60))
        y0 = max(0, int(min(c["axis"]["top"] for c in charts) - 120))
        x1 = min(arr.shape[1], int(max(px for _, px, _ in marks) + 260))
        y1 = min(arr.shape[0], int(max(c["axis"]["bottom"] for c in charts) + 400))
        arr = arr[y0:y1, x0:x1]
    img = np.ascontiguousarray(arr[:, :, ::-1])
    w = img.shape[1]
    k = MAX_W / w if w > MAX_W else max(1.0, MIN_W / w)
    if k != 1:
        img = cv2.resize(img, (int(w * k), int(img.shape[0] * k)),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    marked = img.copy()
    fs = max(0.4, img.shape[1] / 1400)
    placed = []
    for n, (_, px, row) in enumerate(marks):
        x, y = int((px - x0) * k), int((row - y0) * k)
        while any(abs(x - a) < 22 * fs and abs(y - b) < 16 * fs for a, b in placed):
            y -= int(16 * fs)
        placed.append((x, y))
        cv2.line(marked, (x, y - 2), (x, y - int(12 * fs)), (0, 0, 255), 1)
        t = str(n)
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        org = (x - tw // 2, y - int(14 * fs))
        cv2.rectangle(marked, (org[0] - 1, org[1] - th - 1), (org[0] + tw + 1, org[1] + 2), (255, 255, 255), -1)
        cv2.putText(marked, t, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), 1, cv2.LINE_AA)
    chart, with_marks = os.path.join(out_dir, f"{name}.png"), os.path.join(out_dir, f"{name}.marked.png")
    cv2.imwrite(chart, img)
    cv2.imwrite(with_marks, marked)
    return {"page": charts[0]["page"], "picture": name, "chart": chart, "marked": with_marks,
            "caption": charts[0].get("caption"), "marks": [m for m, _, _ in marks]}


def read_paper(pdf_path, dpi=300, images=None, pictures=None):
    """The charts of the PDF at `pdf_path`. With `images`, a folder, each picture or drawing they were
    read from is written there (`marked_pictures`) and its entry added to the list `pictures`."""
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
            first = len(charts)
            for pi, p in enumerate(panels):
                if p.get("refused") or not p.get("marks"):
                    continue
                box = boxes[k] if kind == "picture" else panel_box(p, page, dpi)
                charts.append({"page": pno + 1, "source": kind, "picture": k, "panel": pi, "axis": p["axis"], "marks": p["marks"],
                               "caption": figure_caption(box, printed)})
            if images is not None and len(charts) > first:
                pictures.append(marked_pictures(arr, charts[first:], images, f"p{pno + 1}.c{k}"))
    return charts


def lines(charts):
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
    images = sys.argv[sys.argv.index("--images") + 1] if "--images" in sys.argv else None
    pictures = []
    if images:
        os.makedirs(images, exist_ok=True)
    charts = read_paper(pdf, dpi, images, pictures)
    if "--json" in sys.argv:
        json.dump(charts, open(sys.argv[sys.argv.index("--json") + 1], "w"), default=float, indent=1)
    if "--pages-json" in sys.argv:
        pages = {}
        for c in charts:
            pages.setdefault(str(c["page"]), []).extend(lines([c]))
        out = {"pages": pages}
        if images:
            out["pictures"] = pictures
        sys.stdout.write(json.dumps(out))
    else:
        print("\n".join(lines(charts)))
