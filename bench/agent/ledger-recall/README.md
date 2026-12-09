# Ledger recall set

Money questions about what the dashboard has already read, asked through memory recall: does
`memory::recall_with` put the ledger entry that answers the question in its 5 places, plain and
with `memory_links`, and does a model answer from those places? Recall indexes the dashboard's
checked entries (`dashboard/entries.jsonl`) as memory rows of their own (`Source::Ledger`), in a
table of their own so their words never weigh the other sources', and lets them join the names the
facts and notes give.

**Everything here is invented**, as in `bench/agent/dashboard`, whose answer key the questions
point at. The questions were written by hand, by someone who had read that set and knew how the
name rules work: treat the scores as a first look, not a held-out measure.

## Files

| File | What |
|---|---|
| `facts/` | The user's memory: eight facts that give a payee a role ("My employer is Tallowbrook Analytics", "My gym is Ironleaf Gym"), in the forms `memory/links.rs` reads, and three that have nothing to do with money |
| `questions.json` | 22 questions: `single` (names the payee or the document's words), `dated` (a date phrase too) and `role` (says only the role a fact gives the payee). `answers` are `bench/agent/dashboard/answers.jsonl` ids, any one of which answers it; `value` is what a right answer says, alternatives split by `\|` |

## Run

```sh
cargo build --release -p larch-agent --example ledger_recall
target/release/examples/ledger_recall bench/agent/ledger-recall                 # the key as the ledger
target/release/examples/ledger_recall bench/agent/ledger-recall \
    --entries <data>/dashboard/entries.jsonl --model <dir>/m13.gguf             # a real extraction
```

Without `--entries` the ledger is the answer key itself, a perfect extraction. With it, each
entry is matched to the key by its file's name and its quote. The questions are asked on
2026-12-01. An answer counts as right when it contains one of the `value` alternatives, which is
lenient: a reply that hedges and still names the number counts.

## Results

Apple M5 Pro 24 GB, Metal, 8 December 2026. The real extraction is m13's on the dashboard set in
the app (the extractor prompt of `445d259`), 86 entries.

Recall@5, the right ledger entry among the places:

| Ledger | Kind | Plain | `memory_links` |
|---|---|---|---|
| The key | single | 11 of 11 | 11 of 11 |
| | dated | 3 of 3 | 3 of 3 |
| | role | 3 of 8 | 8 of 8 |
| m13's extraction | single | 11 of 11 | 11 of 11 |
| | dated | 3 of 3 | 3 of 3 |
| | role | 1 of 8 | 7 of 8 |

The key's rows are from 9 December 2026, after ledger rows got a table of their own: plain role
recall went from 1 to 3 of 8 (r02 and r04), the rest is unchanged. m13's extraction and the answer
rows below were measured before that and were not run again.

Answers holding the value, m13's extraction, the memory_links.rs answer prompt:

| Model | single /11 | dated /3 | role /8 |
|---|---|---|---|
| m13 | 11 → 11 | 3 → 3 | 1 → 6 |
| m10 | 11 → 10 | 3 → 3 | 1 → 6 |

Recall took 0.4 to 0.7 ms a question plain and 1.0 to 1.6 ms with links, with no model.

Through the agent's own chat loop (`larch-agent chat`, the code the app's chat runs), m13, on a
profile refreshed in the app's core from `bench/agent/dashboard` (a folder and one mailbox, plus the
November StreamHollow receipt), with the role facts written "*Name* is my *role*". Each question was
asked in a fresh chat with no earlier chats, one run each:

- **7 of 8 answered right:** employer, phone bill with its latest due date, streaming price,
  doctor's bill, electricity due date, insurer renewal, and "no record" for an accountant.
- **The ninth went to web search:** the chat loop sent "How much did StreamHollow charge in
  November?" to the web, not to memory.

Getting there took three fixes, each found in those chats:

1. **The recall tool offered `fact`, `daily` and `ledger` as sources.** The model narrowed money
   questions to facts, and found who was paid and not how much. The schema now offers `memory`
   (everything) and `transcript`. `fact` and `daily`, which the tool offered before, still read
   those alone for a caller that sends them.
2. **Each chat noted its recall results in the daily note**, and the next recall found those copies
   first. A `recall` call is no longer noted.
3. **Three months of one bill tied, and ties went oldest first.** Ledger rows now tie newest first.
   Newest first for every source lost an alias answer on the memory sets, so only ledger rows do.

The seven memory sets still give #67's numbers: alias 58/67, bridge 15/33, single 85/85.

What is still wrong (recall and answers harness):

- **A payee the documents name two ways.** The extraction wrote the insurer's renewal as
  `BLUEFINCH MUTUAL INSURANCE` and its bank lines as `Bluefinch Mutual`, which `links.rs` keeps
  as two names (it joins a one-word name to a longer one, never two longer ones), so "my insurer"
  does not reach the renewal (r06).
- **Several bills from one payee.** With all of Copperwick Power's lines in front of them, both
  models gave an older bill's due date for "next bill" (r05; m10 also s01). Measured before ledger
  ties went newest first (fix 3 above).
- **Guesses.** Without links, a model that did not find the line said it did not know. With links,
  on r06 both models answered from the payee's other lines instead (m13: "renews on the 5th of
  each month"). Answers that state a wrong figure or date, rather than saying they do not know,
  went from 1 to 2 for m13 and from 2 to 3 for m10 (`plain` → `memory_links`).
