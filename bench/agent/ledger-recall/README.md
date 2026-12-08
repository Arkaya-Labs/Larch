# Ledger recall set

Money questions about what the dashboard has already read, asked through memory recall: does
`memory::recall_with` put the ledger entry that answers the question in its 5 places, plain and
with `memory_links`, and does a model answer from those places? An experiment on the `Demo-memory`
branch, which indexes the dashboard's checked entries (`dashboard/entries.jsonl`) as memory rows
of their own (`Source::Ledger`) and lets the name graph read them.

**Everything here is invented**, as in `bench/agent/dashboard`, whose answer key the questions
point at. The questions were written by hand, by someone who had read that set and knew how the
name rules work: treat the scores as a first look, not a held-out measure.

## Files

| File | What |
|---|---|
| `facts/` | The user's memory: nine facts that give a payee a role ("Kestrel Row Residential is my landlord", "My gym is Ironleaf Gym"), in the forms `memory/links.rs` reads, and three that have nothing to do with money |
| `questions.json` | 24 questions: `single` (names the payee or the document's words), `dated` (a date phrase too) and `role` (says only the role a fact gives the payee). `answers` are `bench/agent/dashboard/answers.jsonl` ids, any one of which answers it; `value` is what a right answer says, alternatives split by `\|` |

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
| | role | 2 of 10 | 10 of 10 |
| m13's extraction | single | 11 of 11 | 11 of 11 |
| | dated | 3 of 3 | 3 of 3 |
| | role | 2 of 10 | 9 of 10 |

Answers holding the value, m13's extraction, the memory_links.rs answer prompt:

| Model | single /11 | dated /3 | role /10 |
|---|---|---|---|
| m13 | 11 → 11 | 3 → 3 | 2 → 8 |
| m10 | 10 → 10 | 3 → 3 | 2 → 8 |

Recall took 0.4 ms a question plain and 0.9 to 1.0 ms with links, with no model.

What is still wrong:

- **A payee the documents name two ways.** The extraction wrote the insurer's renewal as
  `BLUEFINCH MUTUAL INSURANCE` and its bank lines as `Bluefinch Mutual`, which `links.rs` keeps
  as two names (it joins a one-word name to a longer one, never two longer ones), so "my insurer"
  does not reach the renewal (r06).
- **Several bills from one payee.** With all of Copperwick Power's lines in front of them, both
  models gave an older bill's due date for "next bill" (r05; m10 also s01): a payee's ledger
  lines are not ordered newest first.
- **Guesses.** Without links, a model that did not find the line said it did not know. With links,
  on r06 both models answered from the payee's other lines instead (m13: "renews on the 5th of
  each month"). Answers that state a wrong figure or date, rather than saying they do not know,
  went from 1 to 2 for m13 and from 2 to 3 for m10 (`plain` → `memory_links`).
