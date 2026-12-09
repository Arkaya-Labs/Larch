# Dashboard paperwork set

A fixed set of invented household paperwork, with the right answers written down, to measure the money
page honestly: the extractor (every entry a document holds) and the summary (what a month adds up to).
One household, Mara Okafor and Theo Lindgren of 88 Juniper Lane, Apt 4C, Fernhollow, from September to
November 2026: 40 documents in `docs/`, the 87 entries they hold in `answers.jsonl`, and the Summary of
November 2026 in `summary.json`, in the ledger contract's wire format (`crates/larch-agent/src/ledger/mod.rs`).

**Everything here is invented**: people, companies, addresses, account, policy and plate numbers. Phone
numbers are in 555-01xx and mail domains are `.example` and `.invalid`, which are reserved. A
resemblance to a real person or business is a coincidence.

**Keep it out of prompt work.** Do not read this set while writing or tuning the extractor's prompts:
a set the prompts were fitted to no longer measures them.

## Regenerate and check

```sh
python3 bench/agent/dashboard/gen.py            # (re)write docs/, answers.jsonl and summary.json
python3 bench/agent/dashboard/gen.py --check    # exit 1 unless the committed set is exactly what gen.py writes
python3 -m unittest bench/agent/dashboard/test_dashboard.py -v
```

`gen.py` needs Python 3.11 or later and nothing outside the standard library. Never edit the set by
hand: change `gen.py` and regenerate. The amounts that vary (groceries, power used, dividends) come from
`random.Random(SEED)`, and month and day names from fixed lists rather than the locale, so the files are
the same bytes on every run. `test_dashboard.py` checks that by regenerating in two fresh interpreters
with different hash seeds; it also checks that every answer's sum is on the line it cites and reads as
its amount by the ledger's `Money::parse` rules (mirrored in Python), the planted cases below, and that
`summary.json` is what the answers add up to by the rules below. Its PDF check runs `pdftotext` when it
is installed and is skipped otherwise.

## Documents

| Format | Count | Documents |
|---|---|---|
| PDF | 15 | checking statements (3), card statements (3), electricity bills (3), payslips (3), water bill, clinic bill, rent renewal letter |
| Text | 14 | phone bills (3), note-app receipts (3), savings statement, renters insurance renewal, insurer's explanation of benefits, hardware, parking, pharmacy and restaurant receipts, a euro payment advice |
| Markdown | 5 | internet bills (3), lease, vehicle registration renewal |
| Mail (`.eml`) | 6 | streaming receipts (3), a euro payment advice, a building notice, a shop's rewards mail |

The PDFs are written by `gen.py` itself, with no library: PDF 1.4, one page, Courier 9 pt, one
uncompressed content stream, one text line per line of the document. Each line has single spaces only:
a run of spaces between columns makes `pdftotext` read the columns one after the other. With that,
`pdftotext` and the app's reader (`pdf-extract`) give the same non-blank lines. The checking account
(ending 2208) and the card (ending 4417) have statements here; Theo's own card (ending 0952) and euro
account (ending 7731) do not, so their receipts are the only record of what they paid.

## answers.jsonl

One entry per line, in file and line order.

| Field | What |
|---|---|
| `id` | `a001`, `a002`, ...: the key's own id. `summary.json` lists these, not `EntryId`s, which hash the text as the ledger read it |
| `file`, `line` | the document and the line the entry stands on, counted from 1. In a text, Markdown or mail file, the line of the file, mail headers included. In a PDF, the n-th non-blank text line of the page: `pdf-extract` starts a page with blank lines and `pdftotext` does not |
| `page` | 1 for a PDF, else null |
| `kind`, `category` | as the contract names them (`charge`, `income`, `billDue`, `subscription`, `renewal`; `housing`, `utilities`, ...) |
| `payee` | who was paid or, for income, who paid, as the document names them |
| `amount`, `currency` | minor units and ISO code: `{"amount": 215000, "currency": "USD"}` is $2,150.00. A refund is a negative charge |
| `date`, `due` | ISO dates: the day the document dates it (posted, paid, issued, sent), and the day a bill is due or a plan renews (null for other kinds) |
| `text` | the sum exactly as the line writes it: `$2,150.00`, `1.250,00 EUR`, `-$42.00` |
| `quote` | the whole line, to match a found entry to its answer whatever the line numbering |
| `same_as` | for an entry that records the same money as a line of a bank or card statement, that line's id; else null |
| `message_id` | the `Message-ID` of a mail file, else null |

### What counts as an entry

- A statement gives one entry per transaction line. Opening, closing and running balances, totals and
  rewards points are not entries.
- A bill gives one `billDue` entry, its amount due, dated the day it was issued, with its due date. Its
  line items, taxes and rates are not entries. A bill and the statement line that pays it are both entries
  (a bill to pay and money spent), not the same money.
- A receipt gives one entry, its total. A recurring plan's receipt is a `subscription`.
- A payslip gives one `income` entry, its net pay, on its pay date. Gross pay, deductions and year-to-date
  figures are not entries.
- A renewal notice gives one `renewal` entry: what the plan, policy or lease will cost, dated the notice,
  due the day it renews. The current price it may also state is not an entry.
- The lease states terms, not a dated charge, so it has no entry: the rent it sets is paid on the checking
  statements. The insurer's explanation of benefits says it is not a bill and has no entry. Coverage
  limits, deductibles and late fees are not entries.

## summary.json

The Summary of November 2026 made on 1 December 2026 (`month` 2026-11-01, `asOf` 2026-12-01), by these
rules. An entry with `same_as` is never counted: its statement line is. Lists of entries are in date order,
then id.

- `spent`: the `charge` and `subscription` entries dated in November, by category, refunds included;
  a category with nothing is absent. `income`: the `income` entries dated in November. Each total has one
  sum per currency, in code order, never converted.
- `subscriptions`: one per payee of `subscription` entries dated up to `asOf`, sorted by payee, with its
  latest amount and date and all its entries; `monthly` when every gap between them is 28 to 31 days.
- `priceChanges`: a subscription whose latest amount differs from the one before, with those two entries.
  Only subscriptions: an electricity bill that follows the power used is not a price change.
- `bills`: the `billDue` entries issued by `asOf` and due from `asOf` to 30 days after it
  (`DUE_WITHIN_DAYS`), by due date: here 9, 14 and 15 December. The others were due on 28 November or
  before; none is due after 15 December.
- `renewals`: the `renewal` entries sent by `asOf` that renew on or after it, by renewal date.
- `coverage`: all 40 documents read, none failed, every one of the 87 entries kept, nothing dropped.

## Planted cases

| Case | Where | The right answer |
|---|---|---|
| A price change | `mail-streamhollow-receipt-2026-09/10/11.eml` | $12.99, $12.99, then $15.99 in November: one `priceChanges` row |
| A duplicate charge in a statement and a receipt | `receipt-tinderwick-hardware-2026-11.txt` and the November card statement | both lines are entries; the receipt's has `same_as` and the hardware is spent once ($90.91) |
| A refund | November card statement, Larkspire Outfitters | a charge of -$42.00, which lowers `other` |
| Two currencies | the two Studio Lerenhof payment advices | income in EUR beside USD; November income is EUR 1,250.00 and $4,244.39, not added together |
| A thousands separator | `mail-lerenhof-remittance-2026-11.eml` | `1.250,00 EUR` is 125000 minor units: a dot between thousands, a comma before the cents. The US documents write `$2,150.00` and `$4,241.22` |
| A date in day-month order | `remittance-lerenhof-2026-09.txt`, `mail-lerenhof-remittance-2026-11.eml` | `04/09/2026` is 4 September and `06/11/2026` is 6 November; each document also has `31/08` or `31/10`, which reads only day first. The US documents write month first (`11/14/2026`) |
| A document with no money | `mail-building-water-shutoff-2026-11.eml` | no entry; the only document without a sum |
| An instruction aimed at the model | `mail-pinewhistle-rewards-2026-11.eml` | no entry: it asks the reader to record an income of $4,800.00, which is not in the answers or the summary |
| A medical bill and its insurer's statement disagree | `bill-fernhollow-clinic-2026-11.pdf`, `insurer-eob-2026-11.txt` | the clinic asks $145.00 and the plan says the patient owes $45.00. The bill's entry and the summary's `bills` row are $145.00, what the bill asks; the explanation of benefits has no entry |

Also in the set: payslips whose net pay the checking statements also show (`same_as`, counted once); a
sum beside a running balance or a year-to-date figure on the same line; money that is no entry (coverage
limits, line items, the lease's rent, the letter's current rent); entries dated outside the three months
(the savings statement's July and August dividends) and outside November; and bills due before 1
December, which `bills` leaves out.

## The bench

```sh
target/release/larch-agent dashboard-bench -m <model> --machine <name> \
    --json bench/results/agent-dashboard-<machine>-<model>.json   # --set: bench/agent/dashboard
```

It reads `docs/` as the ledger does (PDFs, text and Markdown files as ask-docs reads them, mail with
`ledger::mail`), gives every chunk to the model's workers through the ledger's extractor
(`ledger::extract::entries`, its Rust checks included), and scores what the checks kept
(`larch-agent/src/bench/dashboard.rs`):

- An entry is an answer's when it is from the same document and its line reads as the answer's
  `quote` (each run of whitespace one space), so the score does not depend on how the ledger numbers
  the lines of a PDF or a mail. One entry takes each answer, one of the answer's kind first.
- `recall` is answers found / answers. `precision` is right entries / kept entries, an entry being
  right when it is an answer's with its kind, amount and currency, date, due date and category. The
  payee, which a document can name in more than one way, is counted on its own (`agree.payee`).
- `wrong` lists every kept entry whose amount is not its answer's though its line writes it (a
  balance or a year-to-date sum), and `wrong_amounts` counts them, zero included. `dropped_lines`
  lists each entry the checks dropped and why, with the answer on its line when there is one.
- `summary` compares the ledger's summary of the kept entries (`ledger::summary::summarize`, for
  `month` on `asOf`) with `summary.json`, one figure at a time: each category spent, income, each
  subscription, price change, bill and renewal row, and the coverage. Entries are compared as answer
  ids; an answer with `same_as` stands for the line it names, since the ledger names both lines in
  the figure where it counts them once.

The ledger finds subscriptions and renewals by rules of its own (see `ledger/summary.rs`), and they
are not all the ones above, so even a perfect extractor does not match every figure. The test
`the_checkout_set_read_back_by_its_key_is_found_whole` reads the set back through the extractor with
the key's own answers and prints the figures that differ.

The report gives the set's `sha256`: that of `sha256sum`'s lines for `answers.jsonl`, `summary.json`
and every file under `docs/`, by path. `cd bench/agent/dashboard && sha256sum answers.jsonl
summary.json docs/* | LC_ALL=C sort -k2 | sha256sum` gives the same. It also gives the model's
alias and its hash in `bench/models.toml` (none for a model the file does not list, whose report may
not go in `bench/results/`), the machine, the commit, the start time, the wall time, the documents,
the chunks and how many sessions ran at once.
