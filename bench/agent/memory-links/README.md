# Name-aware memory recall (`memory_links`)

Memory recall finds lines by their words. A question that names someone by a role ("when is my
sister's birthday?") misses a line that only gives her name ("Ines was born on 14 March 1991").
With `memory_links = true` in `agent/config.toml`, the recall tool:

- reads the names in every fact and daily note line, and the roles lines give them ("my sister
  Ines"), with rules and no model (`crates/larch-agent/src/memory/links.rs`);
- puts first the lines about anyone the question names or gives a role to, keeping one place for
  the line its other words find best (`WORD_PLACES` in `memory/index.rs`);
- lists all of a person's lines for a query that only names them ("everything about my sister"),
  up to `recall_hits`, as whole lines that fit the tool's result budget (`memory::fit`).

The names are read from the index at each recall and never stored, so editing, forgetting or
undoing a fact needs nothing more. It is off by default; with it off, recall changes only in that a
captured fact's sentence and the `Said:` line under it count as one hit.

## The sets

Each set is a memory folder (`facts/`, `daily/`), `questions.json` and `links.json`, the names a
perfect reader would list for each line (the oracle). Its `make_*.py` writes it; `--check` exits 1
unless the files are exactly what it writes. Questions never share a content word with their
answer line except the single ones.

| Set | single | alias | bridge | hub | Written |
|---|---|---|---|---|---|
| memory-links | 24 | 12 | 8 | 4 | with the rules; holds `bench/agent/memory` unchanged |
| holdout | 4 | 8 | 5 | | after the rules were fixed |
| holdout2 | 5 | 12 | 5 | 2 | before a rule change; capture-worded facts |
| holdout3 | 7 | 13 | 7 | 2 | blind, by an author who did not read the rules |
| holdout4 | 6 | 12 | 5 | 3 | blind; lowercase names, nicknames, two-word roles |
| holdout5 | 19 | 10 | 3 | 4 | blind; people with 20 and 36 lines, common words that are names |

*single*: the answer shares a word with the question. *alias*: "my sister"; another line ties
name and role. *bridge*: "whoever fixed the boiler"; another line says who. *hub*: "everything
about my sister", scored as the share of her lines shown. holdout3, 4 and 5 were scored once
blind, then used for fixes, so they are development sets now.

## Results

`examples/memory_links.rs` runs plain recall (`base`) and the shipped code (`impl`) with 5 places
and the day `2024-07-26`, and prints which plain answers a strategy loses. It also scores other
ways of using the oracle's links, for comparison.

**Recall@5, found answers, plain → `memory_links`:**

| Set | single | alias | bridge | hub listing | single lost |
|---|---|---|---|---|---|
| memory (`bench/agent/memory`) | 20 of 20 | | | | 0 |
| memory-links | 24 of 24 | 2 → 10 of 12 | 0 → 1 of 8 | 0.43 → 1.00 | 0 |
| holdout | 4 of 4 | 0 → 8 of 8 | 0 of 5 | | 0 |
| holdout2 | 5 of 5 | 0 → 12 of 12 | 2 of 5 | 0.25 → 1.00 | 0 |
| holdout3 | 7 of 7 | 1 → 12 of 13 | 0 of 7 | 0.43 → 1.00 | 0 |
| holdout4 | 6 of 6 | 1 → 11 of 12 | 0 of 5 | 0.50 → 1.00 | 0 |
| holdout5 | 18 → 19 of 19 | 1 → 5 of 10 | 0 → 1 of 3 | 0.67 → 1.00 | 0 |
| **six relational sets** | **64 → 65 of 65** | **5 → 58 of 67** | **2 → 4 of 33** | | **0** |

The hub listing is the share of a person's lines in a 20-line listing, cut to the tool's budget as
the tool returns it. Recall takes 2.5 to 4.5 ms a question on these sets, against 0.9 to 1.6 ms
plain.

**Answers holding the value, plain → `memory_links`** (`--strategy impl`, CUDA build on an RTX
3050 4 GB; m11 and m10 are aliases in `bench/models.toml`):

| Set | m11 alias | m10 alias | bridge, both | single |
|---|---|---|---|---|
| memory | | | | 20 of 20, both |
| memory-links | 2 → 10 of 12 | 2 → 10 | 1 → 2 of 8 | 24 of 24, both |
| holdout | 0 → 8 of 8 | 0 → 8 | 0 of 5 | 4 of 4, both |
| holdout2 | 0 → 12 of 12 | 0 → 11 | 2 of 5 | 5 of 5, both |
| holdout3 | 1 → 12 of 13 | 1 → 12 | 0 of 7 | 7 of 7, both |
| holdout4 | 1 → 10 of 12 | 1 → 10 | 0 of 5 | 6 of 6, both |
| holdout5 | 1 → 5 of 10 | 1 → 3 | 0 of 3 | m11 18 → 18, m10 18 → 19 of 19 |
| **six relational sets** | **5 → 57 of 67** | **5 → 54** | **3 → 4 of 33** | **no answer lost** |

No answer plain recall's lines got right is lost, on either model or any set.

## Limits

- Bridges barely move: the line that says who did something is found only when it shares a word
  with the question. A second recall by the model, or meaning search, is the next step for them.
- A person with more lines than places and no word in common with the question shows the best of
  them by plain recall's order, so holdout5's alias questions find 5 of 10.
- Two people with one first name are one person when no line tells them apart.
- The names are read at every recall: about 50 ms at 5,000 facts and 200 ms at 20,000, against
  22 and 88 plain (`links.rs`). Past about 20,000 lines they belong in a table in the index.

## Turning it on by default

Both 4 GB GPU models pass with no plain answer lost. The gate is one run of
`--model <primary 7B or 8B> --strategy impl` on every set, on a machine that holds it, with no
plain answer lost.

## Commands

```text
LARCH_BACKEND=CPU cargo build --release -p larch-agent --example memory_links
target/release/examples/memory_links bench/agent/memory-links            # recall, every strategy
target/release/examples/memory_links bench/agent/memory-links --json out.json
# answers: a GPU build, and a model the GPU can hold (--cpu for one it cannot)
target/release/examples/memory_links bench/agent/memory-links --model <model.gguf> --strategy impl
python3 bench/agent/memory-links/make_links.py --check                   # each set's make_*.py
```
