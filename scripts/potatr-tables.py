"""The tables POTATR finds in a PDF, as Larch's second table reader reads them.

POTATR (Kensho, MIT license, https://github.com/kensho-technologies/POTATR) finds each table on a
page picture and its rows, columns, headers and spanning cells; the page's own words fill the
cells. This script renders each page and reads its words with PDFium (pypdfium2, from Docling's
environment), runs POTATR on the CPU, and prints one JSON line a page:
{"page": <from 1>, "tables": [{"score": ..., "caption": ..., "cells": [{"rows": [...],
"columns": [...], "header": bool, "text": ...}]}]}.

Usage: python -I potatr-tables.py --models DIR <pdf>     (DIR holds the weights and config)
       python -I potatr-tables.py --version
scripts/install-table-readers.sh installs POTATR into Docling's environment and this script and
the models into <data dir>/potatr. Nothing here downloads.
"""

import argparse
import json
import math
import os
import sys

VERSION = "3"
WEIGHTS = "POTATR-v1.1-Pub.safetensors"
CONFIG = "potatr_v1.json"
# The page picture's scale: 144 dpi. POTATR resizes the longest side to 1,000 pixels itself.
SCALE = 2.0


def words(page, scale):
    """The page's words as POTATR reads them: text, box in picture pixels, and line and word
    numbers that put them in reading order. PDFium gives characters in page space before the
    page's turn (/Rotate); each box is turned and scaled to the rendered picture's. A box is the
    font's full height, not the glyph's: with tight glyph boxes POTATR read a row of column
    headers as one cell (30 Dec 2026). Text that runs up or down the picture, a sideways table on
    a page not turned, is grouped along its own direction."""
    left, bottom, right, top = page.get_cropbox()
    w0, h0 = right - left, top - bottom
    turn = page.get_rotation() % 360

    def place(x, y):
        u, v = x - left, y - bottom
        if turn == 90:
            return v, u
        if turn == 180:
            return w0 - u, v
        if turn == 270:
            return h0 - v, w0 - u
        return u, h0 - v

    import pypdfium2.raw as pdfium_c

    text = page.get_textpage()
    out, word, line, along = [], None, 0, False

    def same_word(wb, box, up):
        # Across: boxes side by side on one line. Up or down: one above the other in one column.
        a, b = (1, 0) if up else (0, 1)
        small = max(min(wb[b + 2] - wb[b], box[b + 2] - box[b]), 1.0)
        large = max(wb[b + 2] - wb[b], box[b + 2] - box[b], 1.0)
        overlap = min(wb[b + 2], box[b + 2]) - max(wb[b], box[b])
        gap = max(box[a] - wb[a + 2], wb[a] - box[a + 2], 0.0)
        return overlap > small / 2 and gap <= large / 3

    def close():
        nonlocal word
        if word and word["text"].strip():
            out.append(word)
        word = None

    for i in range(text.count_chars()):
        ch = text.get_text_range(i, 1)
        if ch in ("\r", "\n"):
            close()
            line += 1 if ch == "\n" else 0
            continue
        if not ch or ch.isspace():
            close()
            continue
        # PDFium's mark for a hyphen at the end of a line.
        ch = "-" if ch == "\ufffe" else ch
        l, b, r, t = text.get_charbox(i, loose=True)
        (x0, y0), (x1, y1) = place(l, b), place(r, t)
        box = [min(x0, x1) * scale, min(y0, y1) * scale, max(x0, x1) * scale, max(y0, y1) * scale]
        # The character's angle, counterclockwise in radians; below 0 when PDFium has none.
        angle = max(pdfium_c.FPDFText_GetCharAngle(text.raw, i), 0.0)
        quarter = round(math.degrees(angle) / 90)
        up = (quarter + turn // 90) % 2 == 1
        # A gap of more than a third of the letters' height, a jump off the line, or a turn ends
        # a word.
        if word is not None and (up != along or not same_word(word["bbox"], box, up)):
            close()
        along = up
        if word is None:
            word = {"text": "", "bbox": box, "block_num": 0, "line_num": line, "span_num": len(out)}
        word["text"] += ch
        wb = word["bbox"]
        word["bbox"] = [min(wb[0], box[0]), min(wb[1], box[1]), max(wb[2], box[2]), max(wb[3], box[3])]
    close()
    text.close()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", action="store_true")
    p.add_argument("--models")
    p.add_argument("pdf", nargs="?")
    a = p.parse_args()
    if a.version:
        import importlib.metadata as md

        print(f"potatr-tables {VERSION} potatr {md.version('potatr')}")
        return
    if not a.models or not a.pdf:
        p.error("needs --models DIR and a PDF")
    import pypdfium2
    import torch
    import torchvision

    # POTATR builds its ResNet with ImageNet weights, which torchvision downloads; its own
    # weights replace them all, so it gets none and nothing is downloaded.
    def no_download(make):
        return lambda *args, pretrained=False, **kw: make(*args, weights=None, **kw)

    for name in ("resnet18", "resnet34", "resnet50", "resnet101"):
        setattr(torchvision.models, name, no_download(getattr(torchvision.models, name)))
    from potatr.inference import load_model, run_on_page

    torch.set_grad_enabled(False)
    model, args = load_model(
        [os.path.join(a.models, CONFIG)], os.path.join(a.models, WEIGHTS), "cpu"
    )
    pdf = pypdfium2.PdfDocument(a.pdf)
    for n in range(len(pdf)):
        page = pdf[n]
        image = page.render(scale=SCALE).to_pil()
        tables, _ = run_on_page(model, args, image, words(page, SCALE))
        found = [
            {
                "score": t["score"],
                "caption": t["caption"],
                "cells": [
                    {
                        "rows": c["row_nums"],
                        "columns": c["column_nums"],
                        "header": bool(c.get("header")),
                        "text": c.get("cell_text", ""),
                    }
                    for c in t["cells"]
                ],
            }
            for t in tables
        ]
        print(json.dumps({"page": n + 1, "tables": found}, ensure_ascii=False), flush=True)
        page.close()
    pdf.close()


if __name__ == "__main__":
    sys.exit(main())
