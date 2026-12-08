//! The money dashboard's entries in memory recall: does `memory::recall_with` put the ledger line
//! that answers a money question in its 5 places, plain and with `memory_links`, and does a
//! model answer from those places? No model and no GPU without `--model`.
//!
//! ```text
//! cargo run --release -p larch-agent --example ledger_recall -- bench/agent/ledger-recall \
//!     [--entries <entries.jsonl>] [--model <gguf> [--cpu]]
//! ```
//!
//! The ledger is bench/agent/dashboard's answer key as the dashboard would keep it (a perfect
//! extraction), or a dashboard store's `entries.jsonl` (`--entries`), each entry matched to the
//! key by its file's name and its quote. The set's `facts/` are the user's memory: the roles
//! ("Kestrel Row Residential is my landlord") that its `role` questions need.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, bail};
use larch_agent::{
    bench::dashboard::{self, Answer},
    ledger::{self, Entry, EntryId, Origin},
    memory::{self, Recall, Source},
};
use serde::Deserialize;

/// The day the questions are asked: the dashboard set's `asOf`.
const TODAY: &str = "2026-12-01";
/// The places recall gives the model.
const PLACES: usize = 5;

#[derive(Deserialize)]
struct Question {
    id: String,
    kind: String,
    question: String,
    /// What a right answer says, alternatives split by `|`.
    value: String,
    /// The key's answers any one of which answers the question.
    answers: Vec<String>,
}

fn name(p: &Path) -> String {
    p.file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

fn file_of(o: &Origin) -> String {
    match o {
        Origin::File { path } => name(path),
        Origin::Mail { file, .. } => name(file),
        Origin::Connection { item_id, .. } => item_id.clone(),
    }
}

fn squash(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The key's answer as the dashboard keeps an entry.
fn entry_of(a: &Answer) -> Entry {
    let source = ledger::Source {
        origin: Origin::File {
            path: PathBuf::from(&a.file),
        },
        sha256: String::new(),
        line: a.line,
        page: a.page,
        quote: a.quote.clone(),
    };
    Entry {
        id: EntryId::of(&source, a.kind),
        kind: a.kind,
        payee: a.payee.clone(),
        amount: a.money(),
        date: a.date,
        due: a.due,
        category: a.category,
        source,
    }
}

/// The model's answer to `question` from memory `lines`, as memory_links.rs asks it: greedy,
/// thinking off, one short reply.
fn answer(v: &larch::Larch, question: &str, lines: &[String]) -> anyhow::Result<String> {
    let found: String = (lines.iter().enumerate())
        .map(|(i, l)| format!("{}. {l}\n", i + 1))
        .collect();
    let prompt = larch::Prompt::Messages(vec![
        larch_model::Message {
            role: "system".into(),
            content: "Answer the user's question from their memory search results. Reply in one \
                      short sentence. If the results do not say, say you do not know."
                .into(),
        },
        larch_model::Message {
            role: "user".into(),
            content: format!("{question}\n\nMemory search results, best first:\n{found}"),
        },
    ]);
    let params = larch::GenParams {
        max_tokens: 96,
        temperature: Some(0.0),
        seed: Some(0),
        thinking: Some(false),
        ..larch::GenParams::default()
    };
    let mut out = String::new();
    for ev in v.generate(prompt, params)? {
        match ev {
            larch::TextEvent::Text { delta, .. } => out.push_str(&delta),
            larch::TextEvent::Error(e) => bail!("{e}"),
            _ => {}
        }
    }
    Ok(out)
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let set = PathBuf::from(
        args.next()
            .context("usage: ledger_recall <set> [--entries f]")?,
    );
    let (mut entries_file, mut model, mut device) = (None::<PathBuf>, None::<PathBuf>, 0);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--entries" => {
                entries_file = Some(args.next().context("--entries needs a file")?.into())
            }
            "--model" => model = Some(args.next().context("--model needs a file")?.into()),
            "--cpu" => device = larch_kernels::CPU,
            other => bail!("unknown argument {other}"),
        }
    }
    let key = dashboard::load(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/agent/dashboard"),
    )?;
    let answer_of: HashMap<(String, String), String> = (key.answers.iter())
        .map(|a| ((name(Path::new(&a.file)), squash(&a.quote)), a.id.clone()))
        .collect();
    let entries: Vec<Entry> = match &entries_file {
        Some(f) => (fs::read_to_string(f)?.lines())
            .filter(|l| !l.trim().is_empty())
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?,
        None => key.answers.iter().map(entry_of).collect(),
    };
    // Which key answer each entries.jsonl line is, if any.
    let ids: Vec<Option<&String>> = (entries.iter())
        .map(|e| answer_of.get(&(file_of(&e.source.origin), squash(&e.source.quote))))
        .collect();
    let questions: Vec<Question> = serde_json::from_slice(&fs::read(set.join("questions.json"))?)?;

    // A throwaway data folder: the user's own memory and dashboard are never read.
    let data = tempfile::tempdir()?;
    let facts = data.path().join("agent/memory/facts");
    fs::create_dir_all(&facts)?;
    for e in fs::read_dir(set.join("facts"))? {
        let e = e?;
        fs::copy(e.path(), facts.join(e.file_name()))?;
    }
    let store = data.path().join(ledger::store::DIR);
    fs::create_dir_all(&store)?;
    let lines: Vec<String> = entries
        .iter()
        .map(serde_json::to_string)
        .collect::<Result<_, _>>()?;
    fs::write(store.join(ledger::store::ENTRIES), lines.join("\n") + "\n")?;

    let larch = match &model {
        Some(m) => {
            let mut opts = larch::LoadOptions::new(m.clone(), device);
            opts.max_context = 4096;
            opts.prefix_cache_blocks = 0;
            Some(larch_agent::load_fitting(opts, larch::Larch::load)?.0)
        }
        None => None,
    };
    let today = memory::day(TODAY).context("TODAY")?;
    // (kind, links) -> (found, answered, questions)
    let mut tally: BTreeMap<(String, bool), (usize, usize, usize)> = BTreeMap::new();
    let mut ms = [0.0f64; 2];
    println!(
        "{} entries ({} on a key answer)",
        entries.len(),
        ids.iter().flatten().count()
    );
    for q in &questions {
        let mut row = format!("{:4} {:6}", q.id, q.kind);
        for (i, links) in [false, true].into_iter().enumerate() {
            let how = Recall {
                sources: &memory::AUTO,
                hits: PLACES,
                today,
                links,
            };
            let started = Instant::now();
            // As the recall tool gives them: whole hits that fit its budget.
            let hits = memory::fit(memory::recall_with(data.path(), &q.question, how)?).0;
            ms[i] += started.elapsed().as_secs_f64() * 1e3;
            let found = hits.iter().any(|h| {
                h.source == Source::Ledger
                    && (h.line as usize)
                        .checked_sub(1)
                        .and_then(|n| ids.get(n).copied().flatten())
                        .is_some_and(|id| q.answers.contains(id))
            });
            let said = match &larch {
                Some(v) => {
                    let snippets: Vec<String> = hits.iter().map(|h| h.snippet.clone()).collect();
                    let reply = answer(v, &q.question, &snippets)?;
                    let low = reply.to_lowercase();
                    let ok = (q.value.split('|')).any(|alt| low.contains(&alt.to_lowercase()));
                    Some((ok, reply))
                }
                None => None,
            };
            let t = tally.entry((q.kind.clone(), links)).or_default();
            t.0 += usize::from(found);
            t.1 += usize::from(said.as_ref().is_some_and(|s| s.0));
            t.2 += 1;
            row.push_str(&format!(
                "  {}:{}{}",
                if links { "links" } else { "plain" },
                if found { "found" } else { "miss " },
                said.map_or(String::new(), |(ok, r)| format!(
                    " {} \"{}\"",
                    if ok { "right" } else { "WRONG" },
                    squash(&r).chars().take(70).collect::<String>()
                )),
            ));
        }
        println!("{row}");
    }
    println!(
        "\nkind     plain found  links found{}",
        if larch.is_some() {
            "  plain right  links right"
        } else {
            ""
        }
    );
    let kinds: Vec<String> = tally
        .keys()
        .map(|(k, _)| k.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    for k in kinds {
        let p = tally[&(k.clone(), false)];
        let l = tally[&(k.clone(), true)];
        let mut line = format!("{k:8} {:>5} of {:<4} {:>5} of {:<4}", p.0, p.2, l.0, l.2);
        if larch.is_some() {
            line.push_str(&format!(
                " {:>5} of {:<4} {:>5} of {:<4}",
                p.1, p.2, l.1, l.2
            ));
        }
        println!("{line}");
    }
    let n = questions.len().max(1) as f64;
    println!(
        "recall: {:.1} ms a question plain, {:.1} ms with links",
        ms[0] / n,
        ms[1] / n
    );
    Ok(())
}
