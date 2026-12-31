# Ask about your documents

Larch can read PDFs, papers, notes and web pages and answer questions about them, quoting the text it
relied on. This part of Larch is called Folio. This page covers how to use it and what to expect
with long files.

## In the app

1. Start a chat and press **+ Attach**, or drag files into the window.
2. Ask your question.

The answer quotes the document and puts the page after each quote, like
`"Hosting cost rose 18% as the new region opened" [p. 2]`. With several documents, each gets a
letter: `[B, p. 12]`.

![An answer with page quotes from q3-report.pdf, and the Sources panel on the right](assets/app-chat-documents.png)

## From the command line

```sh
larch-agent chat -m model.gguf --allow ~/Papers
```

Then name the file in your question, for example `Summarise the method in switch-routing.pdf`.

## Checked quotes

After the model answers, Larch looks for each quote on the page it cites. When a quote isn't there,
Larch adds a note under the answer saying so. It never edits the answer itself, so you see exactly
what the model wrote and which parts it couldn't back up.

A missing note doesn't prove the answer is right. It means the quoted words are on that page; the
model can still draw the wrong conclusion from them.

## Long documents

Larch picks one of three ways to read a set of documents, based on its size and your GPU memory:

| Size | What Larch does |
|---|---|
| Fits easily in the context | Reads it as part of the chat |
| Fits in the context with room for the conversation | Reads it once and keeps it in GPU memory, so each question only pays for its own words |
| Too long for the context | Splits it into sections, reads the sections in parallel and answers from the ones that matter |

You don't choose. If a first read would take too long on your hardware, Larch stops it, says so in
the chat, and reads the set by section instead.

## After a restart

With **Settings > Keep documents ready after restart** on (the default), Larch saves what it read
to disk. After you restart the app or the computer, it loads that instead of reading the documents
again, which is much faster for long files. Turn it off to keep nothing on disk but the files
themselves.

The cache lives in `doc-cache` in your data directory and uses at most 8 GiB, and never the last
2 GiB of free space on that drive. Set `docs_cache_bytes` in the
[agent's settings](configuration.md#agent-settings) to change the limit.

## Scanned PDFs

For pages that are pictures, Larch reads the text with the OCR built into your OS: Vision on macOS
and Windows OCR on Windows. On Linux it uses `tesseract` if it's installed. Some PDFs can't be read
by any of these, even though a viewer opens them; Larch says so instead of guessing.

## Tables

With `tables=true`, Larch reads a PDF page's tables as rows and columns from the places of its
words: poppler's word boxes when poppler is installed, else Vision OCR of the page on a Mac.
For much better tables, install [Docling](https://github.com/docling-project/docling) (MIT), a
small table model that runs on your machine, with `scripts/install-table-readers.sh`. It needs uv
or Python 3.11 or later; its models take about 670 MB of disk, and its Python packages more. The
script also installs the tiny models of [Indra OCR](https://huggingface.co/datalab-to/indra-tiny)
(Apache 2.0, about 1 MB), which read each table a second time so that a value both read the same
can be trusted more. Larch then reads tables with Docling, keeps what it read in `agent/extract`
in your data directory, and falls back to its own reader if Docling fails. On a page where
Docling finds no table, a table with a "Table N" caption that Larch's own reader finds is still
shown. On 52 open-access crop-science papers, Docling put 64 to 76% of table cells in the right
row and column, against 25 to 34% for Larch's own reader with poppler. Set `LARCH_DOCLING` to a
`docling` program, or `LARCH_INDRA` to an `indra-ocr` program, to use one installed elsewhere.
Larch runs both offline and never downloads their models.

## Data for a meta-analysis

Larch can pull the numbers for a meta-analysis out of a folder of trial papers. Attach the folder of
papers (`.pdf`, `.txt` or `.md` files) to a chat, then write `/meta-analysis` and the review's
question, for example:

```text
/meta-analysis biostimulant vs untreated control: harvested yield
```

Say in the question which outcome, time point and measure you want when the paper could offer
more than one, for example
`/meta-analysis biostimulant vs untreated control: grain yield at final harvest`. Each row also
names its time point and what its means are (each arm's
mean, a change from baseline, a percent of the control, a median), and rows of changes, percents
or medians stay in the CSV but are not pooled (`LARCH_META_PICK=0` turns this off, for comparison
runs). Values printed only in a bar or point chart are read from the chart, flagged, when the chart
reader is installed in Larch's data folder as `charts/` (`LARCH_CHARTS=0` turns it off).

For each comparison of a treatment with its control, the model gives the means, spreads and counts,
each with its page and a quote. Code then checks every value against the page, the spread's name
against the paper's words, the counts, and the p value that the numbers give against the printed
one. A value that is not on its page or not in its quote goes back to the model once, with what
failed. Larch reads each paper two times, first with thinking off and then with thinking on, and
it flags each value where the two readings differ. What still fails is flagged, never changed.

The run writes its files to `meta-analysis/<folder>-<id>/` in your data directory:

- `report.md`: the pooled effect (log response ratio, random effects), each paper's rows with their
  pages, and the values to check with their quotes.
- `rows.csv`: one row per comparison, with its flags and receipts.
- `audit.jsonl`: each paper's two readings, the checks, its seconds and tokens, and the time it was done.
- `runs.jsonl`: the model, quantization, context and device of each run.

A run takes minutes per paper, and on a 16 GB Mac it can take hours. Each paper is saved when it is
done. If you stop the run, ask the same question again in a chat with the same folder, and the run
continues from the next paper. The model never starts a meta-analysis by itself: only the
`/meta-analysis` command starts one. The run reads the page text, not the table reader above.

## Limits

- Answers are only as good as the model. A small model on a long, technical document will miss
  things. Check important answers against the quoted page.
- Tables and figures are read as text. Charts aren't read.
- Your documents stay on your machine. Nothing is uploaded. See [Privacy and network](privacy.md).
