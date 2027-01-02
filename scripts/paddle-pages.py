#!/usr/bin/env python3
"""Reads pages of a PDF with PaddleOCR-VL (layout, text and tables from the page picture) for
Larch's /meta-analysis scan reading (folio::paddle). Offline once the models are installed.

usage: paddle-pages.py <pdf> <out.json> <page from 0>...
Writes {"version": ..., "pages": {"<page>": {"text": ..., "tables": [...]}}}: each page's text in
reading order with each table as a Markdown table (merged cells repeated into every cell they
cover), and the tables alone, each under its caption when the page prints one."""
import html.parser, json, os, re, sys, tempfile

PIPELINE = "v1.8"


class Grid(html.parser.HTMLParser):
    """An HTML table as rows of cells, with rowspan and colspan filled in."""

    def __init__(self):
        super().__init__()
        self.rows, self.cell, self.spans, self.pending = [], None, (1, 1), {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.cell = []
            self.spans = (int(a.get("rowspan") or 1), int(a.get("colspan") or 1))

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None and self.rows:
            row, r = self.rows[-1], len(self.rows) - 1
            while (r, len(row)) in self.pending:
                row.append(self.pending.pop((r, len(row))))
            text = " ".join(" ".join(self.cell).split())
            rs, cs = self.spans
            for dc in range(min(cs, 50)):
                c = len(row)
                row.append(text)
                for dr in range(1, min(rs, 200)):
                    self.pending[(r + dr, c)] = text
            self.cell = None
        elif tag == "tr" and self.rows:
            row, r = self.rows[-1], len(self.rows) - 1
            while (r, len(row)) in self.pending:
                row.append(self.pending.pop((r, len(row))))

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def markdown(table_html):
    g = Grid()
    g.feed(table_html)
    rows = [r for r in g.rows if r]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    cell = lambda t: t.replace("|", "\\|")
    # A row one merged cell fills (a section heading such as "Yield of roots (t/ha)") is said once.
    rows = [[r[0]] + [""] * (width - 1) if len(set(r)) == 1 and width > 1 else r for r in rows]
    lines = ["| " + " | ".join(cell(c) for c in r + [""] * (width - len(r))) + " |" for r in rows]
    lines.insert(1, "|" + "---|" * width)
    return "\n".join(lines)


def page_text(md):
    tables, out = [], []
    parts = re.split(r"(<table.*?</table>)", md, flags=re.S | re.I)
    for i, part in enumerate(parts):
        if part.lower().startswith("<table"):
            t = markdown(part)
            # The caption is the nearest text just before the table, as PaddleOCR-VL orders it.
            before = re.sub(r"<[^>]+>", " ", parts[i - 1]).strip().splitlines() if i else []
            caption = next((b.strip() for b in reversed(before) if b.strip()), "")
            tables.append(f"{caption}\n\n{t}" if re.match(r"(?i)table\s*\d", caption) else t)
            out.append(t)
        else:
            out.append(re.sub(r"<[^>]+>", " ", part))
    text = "\n".join(l.rstrip() for l in "\n".join(out).splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip(), tables


def main():
    pdf, out, pages = sys.argv[1], sys.argv[2], [int(p) for p in sys.argv[3:]]
    import paddleocr, pypdfium2
    from paddleocr import PaddleOCRVL

    pipe = PaddleOCRVL(pipeline_version=PIPELINE, device="cpu")
    doc = pypdfium2.PdfDocument(pdf)
    found = {}
    with tempfile.TemporaryDirectory() as tmp:
        for p in pages:
            png = os.path.join(tmp, f"p{p}.png")
            doc[p].render(scale=2).to_pil().save(png)
            md = "\n\n".join(r.markdown.get("markdown_texts", "") for r in pipe.predict(png))
            text, tables = page_text(md)
            found[str(p)] = {"text": text, "tables": tables}
    version = f"paddleocr {paddleocr.__version__} PaddleOCR-VL {PIPELINE}"
    with open(out, "w") as f:
        json.dump({"version": version, "pages": found}, f)


if __name__ == "__main__":
    main()
