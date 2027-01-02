# Ask about your documents

Larch can read PDFs, papers, notes and web pages and answer questions about them, quoting the text it
relied on. It reads `.pdf`, `.docx`, `.md` and `.txt` files, not older Word (`.doc`) or PowerPoint files. This part of Larch is called
Folio.
This page covers how to use it and what to expect with long files.

## In the app

1. Start a chat, press **+ Attach** and pick **Files…** or **Folder…**. Only images can be dropped on the message box.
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

## Check the quotes

Larch asks the model to quote the document and name the page, so you can look each quote up. While the model answers, Larch
compares each quote and number with the documents. When one does not match, the chat says "Fixing a part that did not match
the documents." and the model writes that part once more. If it still does not match, a line under the answer says what Larch
could not find on the page. The checks miss some mistakes: look up any quote or number you rely on.

For a set too long to read whole, Larch answers from the pages it picked. It removes a citation of a page it did not read and
says so under the answer.

A quote that is on the page doesn't prove the answer is right: the model can still draw the wrong conclusion from it.

## Long documents

Larch picks one of three ways to read a set of documents, based on its size and your GPU memory:

| Size | What Larch does |
|---|---|
| Fits easily in the context | Reads it as part of the chat |
| Fits in the context with room for the conversation | Reads it once and keeps it in GPU memory, so each question only pays for its own words |
| Too long for the context | Searches it for the pages that match your question best, reads those whole and answers from them |

You don't choose. If a first read would take too long on your hardware, Larch stops it, says so in
the chat, and searches the set for each question instead.

## After a restart

With **Settings > Privacy > Keep documents ready after restart** on (the default), Larch saves what it read
to disk. After you restart the app or the computer, it loads that instead of reading the documents
again, which is much faster for long files. Turn it off to keep nothing on disk but the files
themselves.

The cache lives in `doc-cache` in your data directory and uses at most 8 GiB, and never the last
2 GiB of free space on that drive. Set `docs_cache_bytes` in the
[agent's settings](configuration.md#agent-settings) to change the limit.

## Scanned PDFs

For pages that are pictures, Larch reads the text with the OCR built into your OS: Vision on macOS
and Windows OCR on Windows. On Linux it uses `tesseract` and poppler's `pdftoppm`, if both are installed. Some PDFs can't be read
by any of these, even though a viewer opens them; Larch says so instead of guessing.

The app reads a scan when you attach it. `larch-agent chat` reads it when the chat starts: a file you name with `--allow`, or
the files of a folder that holds only documents, 26 at most. Each page is read once and kept.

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

Larch can pull the numbers for a meta-analysis out of a folder of trial papers. The result is a
draft for you to check, not a finished analysis: see [How accurate it is](#how-accurate-it-is).
Attach the folder of papers (`.pdf`, `.txt` or `.md` files) to a chat, or attach the papers one by
one, then write `/meta-analysis` and the review's question, for example:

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
each with its page and a quote. Code then checks every value against the page (a value on a page
whose text cannot show it, as when its fonts print ± as a digit, is flagged for you to check), the spread's name
against the paper's words, the counts, and the p value that the numbers give against the printed
one. A value that is not on its page or not in its quote goes back to the model once, with what
failed. Larch reads each paper two times, first with thinking off and then with thinking on, and
it flags each value where the two readings differ. What still fails is flagged, never changed.

The checks show that each value is printed, with its sign, on its page and in its quote. They do
not show that it is the right number for the row. A value whose quote names the other arm is
flagged, but a value from the wrong cell of the right table, or from the wrong row when the quote
names neither arm, can pass every check.

Larch reads the papers in the folder itself. It does not read the files in its subfolders, hidden
files, or a link that leads out of the folder.

Code pools the rows as follows:

- Each outcome is pooled on its own, as a log response ratio with random effects. A response ratio
  suits outcomes measured on a ratio scale with positive means, such as yields and masses.
- A row with a sure problem (Check "must") is left out of the pool. A second line gives the pool
  with those rows in.
- When several rows of one paper compare treatments with one control, the control's count is split
  among them (Cochrane Handbook 23.3.4), so the control is not counted once for each row.
- Rows of one paper are not independent, so the report also gives an interval clustered by paper.

The run writes its files to `meta-analysis/<folder>-<id>/` in your data directory:

- `report.md`: the pooled effect of each outcome, each paper's rows with their pages, and the values
  to check with their quotes.
- `rows.csv`: one row per comparison, with its flags and receipts.
- `audit.jsonl`: each paper's two readings, the checks, its seconds and tokens, and the time it was done.
- `runs.jsonl`: the model, quantization, context and device of each run.

A run takes minutes per paper, and on a 16 GB Mac it can take hours. Each paper is saved when it is
done. If you stop the run, ask the same question again in a chat with the same folder, and the run
continues from the next paper. A paper whose reading failed, or that another model, build or set of
rules read, is read again. When a paper is too long for the model's context, the report says that
pages were left out. The model never starts a meta-analysis by itself: only the
`/meta-analysis` command starts one. The run reads the page text, not the table reader above.

### How accurate it is

Check every value against its paper before you use it. Larch misses values, and some values that
have no flag are wrong. In our own tests on papers that Larch had not seen before (31 Dec 2026,
Qwen 4 35B on a Mac, two readings), the results were:

- 17 crop papers, 399 values: 296 were right (74%) and 74 were missed. Of the 184 values with no
  flag, 1 was wrong.
- 12 medical trials, 326 values: 172 were right (53%) and 80 were missed. Of the 81 values with no
  flag, 15 were wrong (19%).

These are small tests that we scored ourselves, so use them only as a rough guide. A value that
Larch did not find is a blank in `rows.csv`, and the report lists the places in each paper where
values may be missing.

## Limits

- Answers are only as good as the model. A small model on a long, technical document will miss
  things. Check important answers against the quoted page.
- Tables and figures are read as text. Charts aren't read.
- Your documents stay on your machine. Nothing is uploaded. See [Privacy and network](privacy.md).
