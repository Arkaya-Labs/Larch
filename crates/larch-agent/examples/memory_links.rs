//! Relational memory, validation gate G1: does a links layer help `memory::recall` find the line
//! that answers a question? No model and no GPU: it runs today's recall on a memory set, then the
//! same recall with the set's links (`links.json`: the names each line mentions and every name's
//! aliases), under each way of giving links some of the 5 places, and scores them all.
//!
//! ```text
//! cargo run --release -p larch-agent --example memory_links -- bench/agent/memory-links \
//!     [--links <links.json>] [--json <out.json>] [--model <gguf> [--strategy <s>] [--cpu]]
//! ```
//!
//! `--links` defaults to the set's own `links.json` (the oracle); give a model's links file to
//! measure extraction. A set without one (bench/agent/memory) runs today's recall alone.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, bail};
use larch_agent::memory::{self, Recall};
use serde::{Deserialize, Serialize};

/// The day the questions are asked, as bench/agent/memory asks them.
const TODAY: &str = "2024-07-26";
/// The places recall gives the model.
const PLACES: usize = 5;
/// The lines a listing ("everything about X") gives.
const LIST: usize = 20;
/// Reciprocal rank fusion's constant, the usual one.
const RRF_K: f64 = 60.0;

/// A question of either set: bench/agent/memory's names one `file` and `line`; the links set's
/// has a `kind` and its `answers`.
#[derive(Deserialize)]
struct Question {
    id: String,
    #[serde(default = "single")]
    kind: String,
    question: String,
    #[serde(default)]
    value: String,
    #[serde(default)]
    answers: Vec<String>,
    file: Option<String>,
    line: Option<u32>,
}

fn single() -> String {
    "single".to_owned()
}

#[derive(Deserialize)]
struct Links {
    nodes: BTreeMap<String, Vec<String>>,
    items: BTreeMap<String, Vec<String>>,
}

/// One way of filling the 5 places. `keys` searches each line with its names and their aliases
/// as extra words of the same line (LongMemEval's key expansion); `keys_hop1` gives its fifth
/// place to the best line that shares a name with its top three.
const STRATEGIES: [&str; 8] = [
    "base",
    "reserve1",
    "reserve2",
    "rrf",
    "entity_first",
    "keys",
    "keys_hop1",
    "impl",
];

#[derive(Serialize)]
struct Row {
    id: String,
    kind: String,
    /// Per strategy: found (1 or 0), or for a hub question the share of its lines in the places.
    score: BTreeMap<&'static str, f64>,
    /// Plain recall at 20: the answer is reachable by words at all.
    base_at_20: f64,
    /// Hub questions: the share of the name's lines in a 20-line listing, plain and with the
    /// oracle's labelled links (the shipped code's own listing is its `impl` score).
    list_base: Option<f64>,
    list_links: Option<f64>,
    matched: Vec<String>,
    /// G3, with `--model`: whether the model's answer, given the strategy's 5 lines, holds the
    /// value, for `base` and the `--strategy` one.
    answered: BTreeMap<String, bool>,
    /// The model's answers, by strategy.
    replies: BTreeMap<String, String>,
    base: Vec<String>,
}

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// The names whose alias appears, word for word, in `question`.
fn matched(links: &Links, question: &str) -> Vec<String> {
    let q = words(question);
    let has = |alias: &str| {
        let a = words(alias);
        !a.is_empty() && q.windows(a.len()).any(|w| w == a.as_slice())
    };
    (links.nodes.iter())
        .filter(|(_, aliases)| aliases.iter().any(|a| has(a)))
        .map(|(id, _)| id.clone())
        .collect()
}

/// Lines ranked by `score`, highest first, then by plain rank, then by key.
fn ranked(score: HashMap<String, f64>, base: &[String]) -> Vec<String> {
    let at = |k: &String| base.iter().position(|b| b == k).unwrap_or(usize::MAX);
    let mut v: Vec<(String, f64)> = score.into_iter().collect();
    v.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then(at(&a.0).cmp(&at(&b.0)))
            .then(a.0.cmp(&b.0))
    });
    v.into_iter().map(|(k, _)| k).collect()
}

/// The model's answer to `question` given memory `lines`, as automatic recall gives them: greedy,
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

/// Lines that share a name with the best three of `seeds`, by how rare the name and how high the
/// seed.
fn neighbours(l: &Links, seeds: &[String], idf: &dyn Fn(&str) -> f64) -> Vec<String> {
    let mut score: HashMap<String, f64> = HashMap::new();
    for (r, seed) in seeds.iter().take(3).enumerate() {
        for n in l.items.get(seed).into_iter().flatten() {
            for (k, item) in &l.items {
                if k != seed && item.contains(n) {
                    *score.entry(k.clone()).or_default() += idf(n) / (r + 1) as f64;
                }
            }
        }
    }
    ranked(score, seeds)
}

/// `first` then `rest`, without repeats, `n` at most.
fn take(first: &[String], rest: &[String], n: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for k in first.iter().chain(rest) {
        if out.len() == n {
            break;
        }
        if !out.contains(k) {
            out.push(k.clone());
        }
    }
    out
}

/// An in-memory FTS5 index of every linked line with its names' aliases added, searched as
/// `memory::recall` searches (each word quoted, OR, BM25): only the extra words differ.
fn keys_index(data: &Path, links: &Links) -> anyhow::Result<rusqlite::Connection> {
    let conn = rusqlite::Connection::open_in_memory()?;
    conn.execute_batch("CREATE VIRTUAL TABLE lines USING fts5(text, key UNINDEXED)")?;
    for (key, names) in &links.items {
        let (file, line) = key.rsplit_once(':').context("a links key is file:line")?;
        let text = fs::read_to_string(data.join("agent/memory").join(file))?;
        let n: usize = line.parse()?;
        let mut row = text.lines().nth(n - 1).context("no such line")?.to_owned();
        for name in names {
            for alias in links.nodes.get(name).into_iter().flatten() {
                row.push(' ');
                row.push_str(alias);
            }
        }
        conn.execute("INSERT INTO lines (text, key) VALUES (?1, ?2)", [&row, key])?;
    }
    Ok(conn)
}

fn keys_search(
    conn: &rusqlite::Connection,
    question: &str,
    n: usize,
) -> anyhow::Result<Vec<String>> {
    let q: Vec<String> = words(question)
        .into_iter()
        .map(|w| format!("\"{w}\""))
        .collect();
    if q.is_empty() {
        return Ok(Vec::new());
    }
    let mut stmt =
        conn.prepare("SELECT key FROM lines WHERE lines MATCH ?1 ORDER BY rank, key LIMIT ?2")?;
    let rows = stmt.query_map(rusqlite::params![q.join(" OR "), n as i64], |r| r.get(0))?;
    Ok(rows.collect::<Result<_, _>>()?)
}

/// A hit as a set's `file:line` key. A captured fact's `Said:` line (8) is the same fact as its
/// sentence (7): finding either finds the fact.
fn key_of(h: &memory::Hit) -> String {
    let path = h.path.strip_prefix("agent/memory/").unwrap_or(&h.path);
    let line = if path.starts_with("facts/") && h.line == 8 {
        7
    } else {
        h.line
    };
    format!("{path}:{line}")
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let set = PathBuf::from(
        args.next()
            .context("usage: memory_links <set> [--links f] [--json f]")?,
    );
    let (mut links_path, mut json) = (Some(set.join("links.json")), None);
    let (mut model, mut strategy) = (None::<PathBuf>, "keys_hop1".to_owned());
    let mut device = 0;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--links" => links_path = Some(args.next().context("--links needs a file")?.into()),
            "--json" => json = Some(PathBuf::from(args.next().context("--json needs a file")?)),
            "--model" => model = Some(args.next().context("--model needs a file")?.into()),
            "--strategy" => strategy = args.next().context("--strategy needs a name")?,
            // A model the GPU cannot hold (the 4B and 8B on a 4 GB card).
            "--cpu" => device = larch_kernels::CPU,
            other => bail!("unknown argument {other}"),
        }
    }
    let links: Option<Links> = match links_path.filter(|p| p.is_file()) {
        Some(p) => {
            Some(serde_json::from_slice(&fs::read(&p)?).with_context(|| p.display().to_string())?)
        }
        None => None,
    };
    let mut questions: Vec<Question> =
        serde_json::from_slice(&fs::read(set.join("questions.json"))?)?;
    for q in &mut questions {
        if let (Some(f), Some(l)) = (&q.file, q.line) {
            q.answers.push(format!("{f}:{l}"));
        }
    }

    // A throwaway data folder, as bench::memory_set makes: the user's memory is never read.
    let data = tempfile::tempdir()?;
    for folder in ["daily", "facts"] {
        let to = data.path().join("agent/memory").join(folder);
        fs::create_dir_all(&to)?;
        for e in fs::read_dir(set.join(folder))? {
            let e = e?;
            fs::copy(e.path(), to.join(e.file_name()))?;
        }
    }
    let how = Recall {
        sources: &memory::AUTO,
        hits: LIST,
        today: memory::day(TODAY).context("TODAY")?,
        links: false,
    };
    let df: HashMap<&str, usize> = links.as_ref().map_or_else(HashMap::new, |l| {
        let mut df = HashMap::new();
        for names in l.items.values() {
            for n in names {
                *df.entry(n.as_str()).or_insert(0) += 1;
            }
        }
        df
    });
    let keys_db = links
        .as_ref()
        .map(|l| keys_index(data.path(), l))
        .transpose()?;
    let n_items = links.as_ref().map_or(1, |l| l.items.len()) as f64;
    let idf = |n: &str| (n_items / *df.get(n).unwrap_or(&1) as f64).ln();

    let larch = match &model {
        Some(m) => {
            let mut opts = larch::LoadOptions::new(m.clone(), device);
            opts.max_context = 4096;
            opts.prefix_cache_blocks = 0;
            // An 8B prefill on a busy CPU passes the engine's 60 s step watchdog.
            opts.step_timeout_floor = Some(std::time::Duration::from_secs(900));
            Some(larch_agent::load_fitting(opts, larch::Larch::load)?.0)
        }
        None => None,
    };
    let line_of = |key: &str| -> anyhow::Result<String> {
        let (file, n) = key.rsplit_once(':').context("file:line")?;
        let text = fs::read_to_string(data.path().join("agent/memory").join(file))?;
        Ok(text
            .lines()
            .nth(n.parse::<usize>()? - 1)
            .unwrap_or_default()
            .to_owned())
    };
    let mut rows = Vec::new();
    let (mut plain_ms, mut links_ms) = (0.0, 0.0);
    for q in &questions {
        let hits = memory::recall_with(data.path(), &q.question, how)?;
        let base: Vec<String> = (hits.iter()).map(key_of).collect();
        let (mut entity, mut hop, mut names) = (Vec::new(), Vec::new(), Vec::new());
        if let Some(l) = &links {
            names = matched(l, &q.question);
            // Lines that mention a name the question names, rarer names first.
            let mut score = HashMap::new();
            for (k, item) in &l.items {
                let s: f64 = item
                    .iter()
                    .filter(|n| names.contains(n))
                    .map(|n| idf(n))
                    .sum();
                if s > 0.0 {
                    score.insert(k.clone(), s);
                }
            }
            entity = ranked(score, &base);
            hop = neighbours(l, &base, &idf);
        }
        let keyed = match &keys_db {
            Some(db) => keys_search(db, &q.question, LIST)?,
            None => Vec::new(),
        };
        let keys_hop1 = match &links {
            Some(l) => {
                let own: Vec<String> = keyed.iter().take(PLACES - 1).cloned().collect();
                let extra = neighbours(l, &keyed, &idf)
                    .into_iter()
                    .find(|k| !own.contains(k));
                take(&[own, extra.into_iter().collect()].concat(), &keyed, PLACES)
            }
            None => Vec::new(),
        };
        let graph = take(&entity, &hop, LIST);
        let reserve = |r: usize| {
            let own: Vec<String> = base.iter().take(PLACES - r).cloned().collect();
            let extra: Vec<String> = graph
                .iter()
                .filter(|k| !own.contains(k))
                .take(r)
                .cloned()
                .collect();
            take(&[own, extra].concat(), &base, PLACES)
        };
        let rrf = {
            let mut s: HashMap<String, f64> = HashMap::new();
            // The hop list starts with its seeds: a line shares every name with itself, and left
            // out it would lose to its own neighbours (m16).
            let hop = take(&base[..base.len().min(3)], &hop, LIST);
            for list in [&base, &entity, &hop] {
                for (i, k) in list.iter().enumerate() {
                    *s.entry(k.clone()).or_default() += 1.0 / (RRF_K + i as f64 + 1.0);
                }
            }
            take(&ranked(s, &base), &[], PLACES)
        };
        // Plain recall's time at 5 places, against the shipped code's below.
        let started = Instant::now();
        memory::recall_with(
            data.path(),
            &q.question,
            Recall {
                hits: PLACES,
                ..how
            },
        )?;
        plain_ms += started.elapsed().as_secs_f64() * 1e3;
        let started = Instant::now();
        // The shipped code: `recall_with` with `links` on (memory_links), its own rule links, cut
        // to the hits that fit the recall tool's result as `fit` cuts it.
        let shipped: Vec<String> = (memory::fit(memory::recall_with(
            data.path(),
            &q.question,
            Recall {
                hits: PLACES,
                links: true,
                ..how
            },
        )?)
        .0
        .iter())
        .map(key_of)
        .collect();
        links_ms += started.elapsed().as_secs_f64() * 1e3;
        let by: [(&str, Vec<String>); 8] = [
            ("base", take(&base, &[], PLACES)),
            ("reserve1", reserve(1)),
            ("reserve2", reserve(2)),
            ("rrf", rrf),
            ("entity_first", take(&entity, &base, PLACES)),
            ("keys", take(&keyed, &[], PLACES)),
            ("keys_hop1", keys_hop1),
            ("impl", shipped),
        ];
        if std::env::var("MEMORY_LINKS_DEBUG").is_ok_and(|d| d == q.id) {
            for (s, got) in &by {
                eprintln!("{s:>12}: {got:?}");
            }
            eprintln!("{:>12}: {entity:?}\n{:>12}: {hop:?}", "entity", "hop");
        }
        let answers: HashSet<&String> = q.answers.iter().collect();
        let hub = q.kind == "hub";
        let score_of = |got: &[String]| {
            let n = got.iter().filter(|k| answers.contains(k)).count() as f64;
            if hub {
                n / answers.len() as f64
            } else {
                f64::from(u8::from(n > 0.0))
            }
        };
        if links.is_none() && hub {
            continue;
        }
        // A set without links runs today's recall and the shipped code, which needs none.
        let strategies: Vec<&(&str, Vec<String>)> = (by.iter())
            .filter(|(s, _)| links.is_some() || matches!(*s, "base" | "impl"))
            .collect();
        let (mut answered, mut replies) = (BTreeMap::new(), BTreeMap::new());
        if let Some(v) = larch.as_ref().filter(|_| !hub) {
            for (s, got) in strategies
                .iter()
                .filter(|(s, _)| *s == "base" || *s == strategy)
            {
                // Each line with its file, as recall's hits give it: a note's file names its day.
                let lines: Vec<String> = (got.iter())
                    .map(|k| line_of(k).map(|l| format!("agent/memory/{k}: {l}")))
                    .collect::<Result<_, _>>()?;
                let text = answer(v, &q.question, &lines)?;
                // Every word of the value starts a word of the answer, in any order: "March 14"
                // holds "14 March", "peanuts" holds "peanut".
                let said = words(&text);
                answered.insert(
                    (*s).to_owned(),
                    (words(&q.value).iter())
                        .all(|w| said.iter().any(|a| a.starts_with(w.as_str()))),
                );
                replies.insert((*s).to_owned(), text);
            }
        }
        rows.push(Row {
            id: q.id.clone(),
            kind: q.kind.clone(),
            score: strategies
                .iter()
                .map(|(s, got)| (*s, score_of(got)))
                .collect(),
            base_at_20: score_of(&base),
            list_base: hub.then(|| score_of(&base)),
            list_links: hub.then(|| score_of(&take(&entity, &base, LIST))),
            matched: names,
            answered,
            replies,
            base: base.into_iter().take(PLACES).collect(),
        });
    }

    let n = questions.len().max(1) as f64;
    println!(
        "recall time per question: plain {:.1} ms, shipped links {:.1} ms",
        plain_ms / n,
        links_ms / n
    );
    let shown: Vec<&str> = if links.is_some() {
        STRATEGIES.to_vec()
    } else {
        vec!["base", "impl"]
    };
    println!(
        "{:<8} {:>3}  {}  base@20",
        "kind",
        "n",
        shown.iter().map(|s| format!("{s:>12}")).collect::<String>()
    );
    let mut kinds: Vec<&str> = rows.iter().map(|r| r.kind.as_str()).collect();
    kinds.dedup();
    let kinds: Vec<&str> = ["single", "alias", "bridge", "hub"]
        .into_iter()
        .filter(|k| kinds.contains(k))
        .collect();
    for kind in kinds {
        let rs: Vec<&Row> = rows.iter().filter(|r| r.kind == kind).collect();
        let mean = |f: &dyn Fn(&Row) -> f64| rs.iter().map(|r| f(r)).sum::<f64>() / rs.len() as f64;
        let cells: String = shown
            .iter()
            .map(|s| format!("{:>12.2}", mean(&|r| r.score[s])))
            .collect();
        println!(
            "{kind:<8} {:>3}  {cells}  {:>7.2}",
            rs.len(),
            mean(&|r| r.base_at_20)
        );
        if kind == "hub" {
            println!(
                "{:<8}      listing of {LIST}: plain {:.2}, oracle links {:.2}; shipped, as the \
                 tool returns it: {:.2}",
                "",
                mean(&|r| r.list_base.unwrap_or(0.0)),
                mean(&|r| r.list_links.unwrap_or(0.0)),
                mean(&|r| r.score["impl"])
            );
        }
    }
    // A strategy that loses a question plain recall answers is out, whatever it gains.
    for s in shown.iter().skip(1) {
        let lost: Vec<&str> = (rows.iter())
            .filter(|r| r.kind != "hub" && r.score["base"] > r.score[s])
            .map(|r| r.id.as_str())
            .collect();
        println!(
            "{s:>12} loses: {}",
            if lost.is_empty() {
                "none".to_owned()
            } else {
                lost.join(" ")
            }
        );
    }
    if larch.is_some() {
        println!("G3 answers holding the value, base -> {strategy}:");
        for kind in ["single", "alias", "bridge"] {
            let rs: Vec<&Row> = rows.iter().filter(|r| r.kind == kind).collect();
            let n = |s: &str| {
                rs.iter()
                    .filter(|r| r.answered.get(s) == Some(&true))
                    .count()
            };
            println!(
                "{kind:<8} {:>3}  {:>3} -> {:>3}",
                rs.len(),
                n("base"),
                n(&strategy)
            );
        }
        let lost: Vec<&str> = (rows.iter())
            .filter(|r| {
                r.answered.get("base") == Some(&true) && r.answered.get(&strategy) == Some(&false)
            })
            .map(|r| r.id.as_str())
            .collect();
        println!(
            "answers lost: {}",
            if lost.is_empty() {
                "none".to_owned()
            } else {
                lost.join(" ")
            }
        );
    }
    if let Some(path) = json {
        fs::write(&path, serde_json::to_vec_pretty(&rows)?)?;
        println!("rows: {}", path.display());
    }
    Ok(())
}
