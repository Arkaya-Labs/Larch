# Document checks with no model (tier 0 of the accuracy bench)

`larch-agent doc-checks` runs two checks in seconds, on the CPU, with no model:

- **Piece check (T1).** For each question with gold passages: are they on the pages ask_docs reads
  (its first read, the pages of the best 7 parts, and the second read after a miss), and at what rank? A wrong answer on
  the long-document route is then a picking miss (the answer was never read) or a writing miss.
- **Mutation check (T0b).** A right answer is built from each gold passage, quoted and plain, with its
  page cited. Then one thing is changed (a number, a year, a name, a "not", or only a "the" or a comma)
  and the document checks (`folio::cite::check` and `numbers`) run on it. A good check flags every
  change of meaning and passes the unchanged and cosmetic ones.

```
python3 bench/agent/doc-checks/fetch.py fetch          # into data/cache/ (git-ignored)
python3 bench/agent/docfollow/run.py fetch --cache bench/agent/doc-checks/data/cache
larch-agent doc-checks --docs bench/agent/doc-checks/docs.json \
  --questions bench/agent/doc-checks/questions.jsonl --cache bench/agent/doc-checks/data/cache
larch-agent doc-checks --docs bench/agent/docfollow/docs.json \
  --questions bench/agent/docfollow/questions.jsonl --cache bench/agent/doc-checks/data/cache
```

`--parts` sets the parts a read takes the pages of, as config.toml's `docs_workers`; `--json`
writes every row and changed answer. A row's optional `search` holds the words a model gave ask_docs
(its `ranked_by` in the audit log), which the ranking adds to the question; without it the rank is a
cold question's.

## Rows

`questions.jsonl` uses docfollow's schema, plus `need` ("any": one gold passage read is enough).

- 10 rows on IRS Publication 590-A (2025), written by hand: limits, phase-outs, deadline, the 6% tax.
  `p590a-roth-single` is the Roth limit that ranked 21st in Nov (Larch PR #4).
- 60 rows on four CUAD v1 contracts (test split), one per clause type with a gold span of 40 or more
  characters found once in its contract; the question is a person's wording of the clause type
  (`fetch.py`'s `QUESTIONS`). `fetch.py cuad-rows` makes them again.

CUAD v1 is by The Atticus Project, CC BY 4.0 (https://www.atticusprojectai.org/cuad). The
contracts are fetched at run time from its GitHub repository at a pinned commit and written as text;
only questions and gold spans are committed. IRS publications are US government works.

The text of a PDF depends on the reader: these checks use the app's reader (`pdftotext` when it is
installed, else the built-in one); the Mac app without poppler reads with PDFKit.
