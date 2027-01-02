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

For a set too long to read whole, Larch answers from facts it found in the sections. It removes a citation that matches none of
them and says so under the answer.

A quote that is on the page doesn't prove the answer is right: the model can still draw the wrong conclusion from it.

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
or Python 3.11 or later; its models take about 670 MB of disk, and its Python packages more:
1.9 GB in all on a Mac, and about 6 GB on Linux, where about 4 GB are NVIDIA's CUDA libraries that
PyPI's PyTorch brings and Docling does not use on a CPU. The script pins Docling, Indra and onnxruntime, and each model by
its commit; the packages they depend on are whatever versions their own ranges allow on the day.
The script also installs the tiny models of [Indra OCR](https://huggingface.co/datalab-to/indra-tiny)
(Apache 2.0, about 1 MB), a second table reader that `read` does not use yet. Larch then reads
tables with Docling, on the pages asked about, keeps what it read in `agent/extract` in your data
directory, and falls back to its own reader if Docling fails; a file it failed on is not tried
again until Larch restarts. On a page where Docling finds no table, a table with a "Table N"
caption that Larch's own reader finds is still shown. On 52 open-access crop-science papers,
Docling put 63 to 76% of table cells in the right row and column, against 38 to 39% for Larch's
own reader with poppler. Set `LARCH_DOCLING` to a `docling` program, or `LARCH_INDRA` to an
`indra-ocr` program, to use one installed elsewhere. Larch runs both offline and never downloads
their models.

## Limits

- Answers are only as good as the model. A small model on a long, technical document will miss
  things. Check important answers against the quoted page.
- Tables and figures are read as text. Charts aren't read.
- Your documents stay on your machine. Nothing is uploaded. See [Privacy and network](privacy.md).
