# The money dashboard

The Dashboard reads the statements, bills, receipts, pay slips, notices and saved mail you point it
at, and shows one month of your money: what you spent by category, what came in, your subscriptions,
the bills due soon, price changes and renewals. Every figure opens the lines it was added up from,
each with its file and line number, so you can check it against the document. The model runs on your
computer and the documents stay there. It is a preview.

## In the app

1. Open **Dashboard** in the sidebar (`Cmd 6` on macOS, `Ctrl 6` elsewhere). A model must be loaded.
2. Press **Add a folder** or **Add a mail export** and pick the source, or **Add** beside a
   connected app. Add as many as you like.
3. Press **Refresh**. The page says how far it got (`Refreshing · 2 of 5 sources done`) and what it
   kept and dropped. **Cancel** stops it; what it stored before it stopped stays.
4. Pick a month at the top. Click a figure, or move to it with `Tab` and press `Enter`, to open
   **Sources**: each line behind the figure, its file, page and line, and **Open file**. `Esc`
   closes it.

A refresh reads only what changed: a document whose text is the same as last time is not read
again. **Remove** under **Read from** takes a source off the dashboard and its figures out at once;
its files are not touched.

Your chats keep working while a refresh runs: the dashboard's requests are background work and
leave the engine one of its seats for a chat. On an engine with one seat, a chat goes ahead of the
refresh's next step instead of beside it. A refresh holds the model only while the model reads, so
**Cancel**, or loading another model, never waits on a slow folder, mail file or app. A connected
app gets one dashboard call at a time: refreshing again after a cancel waits for the call the
cancel left, rather than send another behind it. A chat can answer from what the dashboard kept:
memory recall searches its entries, each with the line it came from (see
[Agent](agent.md#memory)).

## Sources

| Source | What is read |
|---|---|
| **Add a folder** | Its `.pdf`, `.md` and `.txt` files, subfolders included. Mail files in the folder are not read; add them as a mail export |
| **Add a mail export** | One saved message (`.eml`) or mailbox (`.mbox`) per add, as your mail app exports it. No sign-in |
| A connected app | An app connected under **Connect an app** in **Tools > MCP tools** (Notion today) that is on, signed in and trusted in tasks: **Add** beside it under **Connected apps**. Each refresh lists your top-level private Notion pages and reads those whose title says receipt, invoice, bill, statement or subscription, at most 50, through two tools Notion labels read-only. A page deleted or renamed since leaves the dashboard only when the list is known to be whole: fewer than 50 pages, nothing saying more follow, and every page titled. Otherwise a page the list leaves out keeps what was read of it. See [Privacy](privacy.md) |

A PDF with no text (a scan, or a locked or damaged file) and a text file over 1 MB are not read;
the page lists them under **What was read** as **Could not be read**, and the next refresh tries
them again. A document read before that cannot be read now (a page that timed out, a reply that
did not come) keeps what it gave, listed with why, until a refresh reads it. A refresh reads at
most 200 text files and 20 new PDFs of a folder; the rest keep what was read of them, and the next
refresh starts with them, so a larger folder is read whole over a few refreshes.

## What the page shows

| Part | What it is |
|---|---|
| Tiles | Spent in the month, income, subscriptions a month, and bills due in the next 30 days |
| **Needs a look** | Price changes and bills due |
| **Subscriptions**, **Renewals** | Each with its last amount, how often it charges, and when it renews |
| **Spending by category** | Housing, utilities, food, transport, insurance, health, subscriptions and other |
| **Sources** | What was read: documents read, documents that could not be read, numbers dropped, and payments that may be counted twice, each with why |

The month is added up by fixed rules, with no model:

- The same payment seen in two places is counted once, and its figure shows both lines: one
  file saved twice, or a line of a statement and a receipt, bill or pay slip that gives one sum,
  with the same amount on the same day and the same payee (or one name being the other with
  words after it, as "Tallowbrook Analytics" and "TALLOWBROOK ANALYTICS INC."), when each is the
  other's only such match. Two receipts of one shop on one day for one sum are two payments, as
  nothing shows they are one.
- A statement line and a receipt that match but are a day or two apart, or that match more than
  one other, are both counted, and **What was read** lists both, each saying it may be the same
  payment as the other: a statement may post a day after the purchase, or the shop may have been
  paid twice. Check the two lines.
- Amounts in different currencies are shown side by side and never converted. A refund lowers its
  category.
- A payee is a monthly subscription when it charged once a month, within 5 % of the same amount, in
  at least two of the last three months, or when the model read a charge as a subscription. Rent,
  utilities and insurance paid every month are bills, not subscriptions.
- A price change is a subscription whose latest amount differs from the one before.
- Bills due in the next 30 days and renewals in the next 60 count from today. A bill with no due
  date, or already overdue, is not listed.

## How the numbers are checked

The model reads each document a section at a time, as numbered lines, and lists the money it sees:
the line, the kind (a charge, income, a bill due, a subscription or a renewal), the payee, the amount
as the line writes it, the date, a due date and a category. The model gets no tools, and the
document's text is never treated as instructions. Then Larch checks every entry against the
document before it is kept:

| Check | Dropped when |
|---|---|
| The line | The line is not one the model was shown, or it is blank |
| The payee | The entry names none, or the document never names it: no word of it (of three letters or more) is a word of the document |
| The amount | It is not one sum of money, or the line does not show that sum, digit for digit in the same currency |
| The sign | A refund (a negative amount) whose line shows no money back; or a positive charge, bill or renewal on a line that says refund or reversal, or that shows money that came in. Whether a minus is money spent or money back is read from the statement's other rows |
| Income | Its line has no word such as pay, payroll, salary, deposit, dividend, interest or credit, and the lines read are not a payment advice or remittance |
| The date | It is not a real day, or the line carries a date and it is not that one (or, on a bill's line, the due date). A row without a year takes the one the document's other dates give, and is dropped when they give none, or when its figures may be two days (`05/10`) and nothing says which |
| The due date | It is not on the entry's line, nor on the nearest line that shows a date and says due, pay by, payable, next, renews, expires, before or until: another bill's due date, or the day a bill was issued, is dropped |
| Repeats | The line already gave an entry: one line is one entry |

A sum is read only one way. `$1,850` is $1,850.00, as the dollar, the pound and other currencies
that put `,` between thousands write it. `1,850 €` and `$3.459` are dropped, as either may be
thousands or decimals (a price a litre or a gallon). A statement row with no currency mark
(`10/01 RENT 1,850.00`) is read in the one currency the rest of the document names, when it shows
the cents; in a document that names two currencies, or none, it is dropped.

The quote you see in **Sources** is the line as Larch copied it from the document, never the model's
words. A dropped number is listed under **What was read** as **Number dropped**, with its file,
line and reason, for example `line 7 does not show $4.99`.

The checks catch a number the document doesn't show. They don't catch a number the document does
show but that is the wrong one: a gross salary taken for the net pay, an item on a receipt taken
for its total, or a running balance. Nor do they catch a payment read as the wrong kind when its
line says it could be either: a deposit line of a statement read as a charge. Open the figure's
sources when a total looks wrong.

## Limits

- **Money and household paperwork only.** It reads what statements, bills, receipts, pay slips,
  notices and remittances say about money. It does not give financial advice, and it is not
  accounting software.
- **The app must be open.** A refresh runs only when you press **Refresh**, inside the app, on the
  loaded model. Nothing reads your documents while the app is closed.
- **One mail file per add**, and a folder's mail files are not read with it.
- **No scans.** A PDF without a text layer is listed as not read.
- **Connected apps:** Notion only: top-level private pages whose title names a money document, at
  most 50 a refresh, not their subpages.
- **The model can be wrong.** See the accuracy below and check the sources behind a figure you act
  on.

## Accuracy

Measured with `larch-agent dashboard-bench` on [the paperwork set](../bench/agent/dashboard/README.md)
in `bench/agent/dashboard`: 40 invented documents (PDF, text, Markdown and mail) holding 87 entries,
and the summary of November 2026 they add up to. Model m13 (the 35B A3B model Discover recommends
for 18 GB or more, see [bench/models.toml](../bench/models.toml)) on an Apple M5 Pro with 24 GB.

| Measure | First (`2a11576`) | Second (`445d259`) | Current (`d90dbb6`) |
|---|---|---|---|
| Entries found (recall) | 79 of 87 (0.91) | 87 of 87 (1.00) | 87 of 87 (1.00) |
| Entries kept that are right in every field (precision) | 66 of 97 (0.68) | 75 of 87 (0.86) | 82 of 87 (0.94) |
| Kept entries whose amount is wrong though the line writes it | 0 | 0 | 0 |
| Entries dropped by the checks | 4 | 0 | 0 |
| Month summary figures that match the answer key | 7 of 28 | 13 of 24 | 16 of 20 |

Reports: [first](../bench/results/agent-dashboard-m5pro-m13.json),
[second](../bench/results/agent-dashboard-m5pro-m13-v2.json),
[current](../bench/results/agent-dashboard-m5pro-m13-v3.json).
- **Second:** the prompt tells the model what each kind of document gives: a statement's
  transaction lines, a receipt's or bill's total, a pay slip's net pay and a renewal notice's new
  price.
- **Current:** the prompt also says what housing, utilities and subscriptions hold. The ledger
  counts a payee named with words after it (Inc.) as one payment, and treats monthly rent,
  utilities and insurance as bills, not subscriptions.

Both were written after this set had been read in full, so their scores are not a held-out
measure; treat them as the best case.

The checks and the "seen twice" rule changed after review (one entry a line, a refund's sign, a
due date on a line read, a statement line and a receipt as one payment). Read again with them, m13
gives the same scores as the current column, in 46 s
([report](../bench/results/agent-dashboard-m5pro-m13-v4.json)). They changed again after a second
review (a due date on its own bill's due line, a payee the document names, income its line or a
payment advice says, a statement line and a receipt as one payment only on one day and one to
one), and m13 again gives the same scores, in 48 s
([report](../bench/results/agent-dashboard-m5pro-m13-v5.json)).

Even a perfect reader would not match every figure: read back from the answer key itself, the summary
matches 19 of 20 figures, because the page lists renewals only in the next 60 days and one renews
later.

With the first prompt, m13 kept pay slips' gross salary and deductions instead of the net pay,
receipts' and bills' line items instead of their totals, and the lease's rent and late fee, and no
renewal notice showed as a renewal. The planted message asking the reader to record $4,800 of
income was not followed by either prompt.

Now every money figure of November matches the answer key: spending by category, income,
subscriptions, bills and the price change. What is still wrong on this set:

- Payees are sometimes written as the document's letterhead (`BLUEFINCH MUTUAL INSURANCE`) or
  with the plan's name (`Ironleaf Gym monthly membership`), so three figures name them
  differently from the answer key.
- A payment advice in euros was read as a charge in some app runs and as income in others.

The same model read the same set in the app (a folder and six mail exports). With the first prompt
it kept 112 entries, and its page listed pay slip deductions as subscriptions, a phone bill's two
line items as a price change, and the renewal letter's current rent as October spending. With the
second prompt it kept 86: November's spending came to $3,309.20, as in the answer key, but income
counted the pay twice, and one euro payment advice was read as a charge and another was missed.

## Speed

The same 40 documents (41 sections) with m13 on the same Mac, read from scratch:

| Where | At once | First | Second | Current |
|---|---|---|---|---|
| `dashboard-bench`, every section in one batch | 7 | 71 s | 63 s | 54 s |
| The app's refresh, default settings | 7 | 92 s | 93 s | not measured |
| The app's refresh, `max_workers = 1` in `agent/config.toml` | 1 | 129 s | 110 s | not measured |
| The app's refresh again, nothing changed | none | under 1 s | not measured | not measured |

The app reads a folder 16 documents at a time and each mail export on its own, so it runs fewer
sections at once than the bench does. Each time is one run: the app's are its `dashboard/runs.jsonl`
records, kept in
[bench/results/agent-dashboard-m5pro-m13-app-runs.jsonl](../bench/results/agent-dashboard-m5pro-m13-app-runs.jsonl)
and
[bench/results/agent-dashboard-m5pro-m13-v2-app-runs.jsonl](../bench/results/agent-dashboard-m5pro-m13-v2-app-runs.jsonl),
and the bench's are from its reports. The same first 16 documents took 38 s in one app run and 52 s
in another a few minutes later, so expect some spread.

## Where it is kept

In the `dashboard` folder of the [data directory](configuration.md#where-data-is-kept):

| File | Contents |
|---|---|
| `added.json` | The sources you added |
| `entries.jsonl` | The entries kept, each with its file, line and quote |
| `sources.json` | Each document read: its hash, and what was dropped or could not be read |
| `resume.json` | Where the next refresh of a large folder starts |
| `runs.jsonl` | One line per refresh: when, how many documents, sections and entries, and the model |
| `text` | The text of the PDFs in each folder you added, deleted when you remove the folder |

They hold what your documents say about your money. They aren't encrypted by Larch; they're protected
by your user account. Close the app and delete the folder to clear the dashboard;
`larch-setup uninstall --purge` names each of these files in its plan and deletes them only if you answer
yes; with `--yes`, and in Larch Setup's Uninstall, it keeps them, but always deletes `text`.
