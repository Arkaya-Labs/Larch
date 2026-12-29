"""Turn a PubMed Central JATS XML article into clean text for Larch's meta_extract example.

The text stands in for a perfect PDF reader: the publisher's own words and table cells, with no
layout to undo. Pages are the paper's parts, split by form feeds: the title and abstract, each
top-level body section, then each table (label, caption, one line per row with " | " between
cells, and its footnotes). References are left out. Figures keep only their captions, because
their values are pictures in both readings.

usage: python3 -I jats_text.py <paper.xml> <out.txt>
"""
import sys
import xml.etree.ElementTree as ET


def local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def text(el, skip=("table-wrap", "fig", "xref-skip")):
    """All the text inside el, with tables and figures left for their own pages."""
    out = []

    def walk(e):
        if local(e.tag) in skip:
            if e.tail:
                out.append(e.tail)
            return
        if local(e.tag) in ("p", "title", "label", "caption") and out and not out[-1].endswith("\n"):
            out.append("\n")
        if e.text:
            out.append(e.text)
        for c in e:
            walk(c)
        if local(e.tag) in ("p", "title"):
            out.append("\n")
        if e.tail:
            out.append(e.tail)

    walk(el)
    return " ".join("".join(out).replace("\t", " ").split(" ")).strip()


def table(tw):
    lines = []
    for part in ("label", "caption"):
        for e in tw.iter():
            if local(e.tag) == part:
                lines.append(" ".join(text(e).split()))
                break
    for tr in tw.iter():
        if local(tr.tag) != "tr":
            continue
        cells = [" ".join(text(td).split()) for td in tr if local(td.tag) in ("td", "th")]
        lines.append(" | ".join(cells))
    for e in tw.iter():
        if local(e.tag) == "table-wrap-foot":
            lines.append(" ".join(text(e).split()))
    if not any(local(e.tag) == "tr" for e in tw.iter()):
        lines.append("(This table is a picture in the publisher's file.)")
    return "\n".join(lines)


def main():
    root = ET.parse(sys.argv[1]).getroot()
    pages = []
    front = []
    for e in root.iter():
        if local(e.tag) == "article-title":
            front.append(" ".join(text(e).split()))
            break
    for e in root.iter():
        if local(e.tag) == "abstract":
            front.append(text(e))
            break
    pages.append("\n\n".join(front))
    body = next((e for e in root if local(e.tag) == "body"), None)
    if body is not None:
        loose = []
        for e in body:
            if local(e.tag) == "sec":
                if loose:
                    pages.append("\n".join(loose))
                    loose = []
                pages.append(text(e))
            elif local(e.tag) not in ("table-wrap", "fig"):
                loose.append(text(e))
        if loose:
            pages.append("\n".join(loose))
    for e in root.iter():
        if local(e.tag) == "fig":
            cap = " ".join(text(e).split())
            if cap:
                pages.append(cap)
    for e in root.iter():
        if local(e.tag) == "table-wrap":
            pages.append(table(e))
    with open(sys.argv[2], "w") as f:
        f.write("\f".join(p.strip() + "\n" for p in pages if p.strip()))


if __name__ == "__main__":
    main()
