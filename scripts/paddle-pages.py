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


def start_server():
    """Start the llama-server installed beside this script on the GGUF beside it, if both are
    there: (its /v1 URL, the process), else (None, None). It listens on a free local port and is
    stopped when the pages are read, so it holds memory only while this script runs."""
    import socket, subprocess, time, urllib.request

    here = os.path.dirname(os.path.abspath(__file__))
    # scripts/install-scan-reader.sh puts llama.cpp's build in llama/; by hand it may sit here.
    binary = next(
        (b for b in (os.path.join(here, "llama", "llama-server"), os.path.join(here, "llama-server"))
         if os.path.isfile(b)),
        os.path.join(here, "llama-server"),
    )
    model = os.path.join(here, "gguf", "PaddleOCR-VL-1.8-GGUF.gguf")
    mmproj = os.path.join(here, "gguf", "PaddleOCR-VL-1.8-GGUF-mmproj.gguf")
    if not all(os.path.isfile(f) for f in (binary, model, mmproj)):
        return None, None
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [binary, "-m", model, "--mmproj", mmproj, "-c", "16384", "--parallel", "1",
         "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(600):
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited with {proc.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return f"http://127.0.0.1:{port}/v1", proc
        except OSError:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise SystemExit("llama-server was not ready after 5 minutes")


def main():
    pdf, out, pages = sys.argv[1], sys.argv[2], [int(p) for p in sys.argv[3:]]
    # The layout model scripts/install-scan-reader.sh installed beside this script, in place of
    # PaddleX's own folder in the home directory.
    models = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paddlex")
    if os.path.isdir(models):
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", models)
    import paddleocr, pypdfium2
    from paddleocr import PaddleOCRVL

    # With LARCH_PADDLE_SERVER (a llama.cpp llama-server serving PaddlePaddle/PaddleOCR-VL-1.8-GGUF,
    # its OpenAI URL ending /v1), only the layout model runs here and the recognition model runs
    # there: on Metal, in far less memory than this process's own copy. Without it, a llama-server
    # and the GGUF installed beside this script are started for this run (`start_server`).
    server = os.environ.get("LARCH_PADDLE_SERVER")
    started = None
    if not server:
        server, started = start_server()
    try:
        if server:
            pipe = PaddleOCRVL(
                pipeline_version=PIPELINE,
                device="cpu",
                vl_rec_backend="llama-cpp-server",
                vl_rec_server_url=server,
                vl_rec_api_model_name="PaddleOCR-VL-1.8-0.9B",
            )
        else:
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
    finally:
        if started:
            started.terminate()
            started.wait(timeout=30)
    version = f"paddleocr {paddleocr.__version__} PaddleOCR-VL {PIPELINE}" + (" gguf" if server else "")
    with open(out, "w") as f:
        json.dump({"version": version, "pages": found}, f)


if __name__ == "__main__":
    main()
