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
"""
import json, os, sys, tempfile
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
                charts.append({"page": pno + 1, "source": kind, "picture": k, "panel": pi, "axis": p["axis"], "marks": p["marks"]})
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
                   f"the y axis runs {min(lab):g} to {max(lab):g}.")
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
