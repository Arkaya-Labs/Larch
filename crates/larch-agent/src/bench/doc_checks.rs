//! Tier 0 of the answer-accuracy plan (`larch-agent doc-checks`): two checks with no model, in
//! seconds, on the bench's documents and their gold passages.
//!
//! - The piece check (T1): is each question's gold passage in the parts ask_docs reads for it, in
//!   its first read of `DOCS_WORKERS` parts or in the second read after a miss, and where does it
//!   rank? A wrong answer on the long-document route is then a picking miss or a writing miss.
//! - The mutation check (T0b): a right answer is built from each gold passage, quoted and plain,
//!   with its page cited; then one thing in it is changed (a number, a year, a name, a "not", or
//!   only its form), and the document answer checks (`folio::cite::check` and `numbers`) run on
//!   it. A good check flags every change of meaning and passes the unchanged and cosmetic ones.
//!   Its unchanged answers are the page's own words, found as the checks find them, so its false
//!   alarms are not all of them: right answers in words of their own are the tests of
//!   `folio::cite`, and a passage that is not found is listed as skipped.
//!
//! Rows use docfollow's schema (`bench/agent/docfollow`): a `docs.json` naming each document's
//! file and a `questions.jsonl` with each question's documents and gold passages, plus an optional
//! `search` (the words a model gave ask_docs, which the ranking adds to the question) and `need`
//! ("any": one gold passage read is enough, as a clause with several places is).

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{LazyLock, atomic::AtomicBool},
};

use anyhow::Context;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::{
    folio::{Doc, Rep, cite, source},
    skills::{ask_docs, read_papers, web_answer},
    tool::ToolCtx,
};

/// The report's schema name.
pub const SCHEMA: &str = "larch-agent-doc-checks/1";

/// One question of a set, in docfollow's schema; fields the checks do not read are ignored.
#[derive(Clone, Debug, Deserialize)]
pub struct Row {
    /// The question's name in the report.
    pub id: String,
    /// The documents attached, by their ids in `docs.json`.
    pub docs: Vec<String>,
    /// What the user asks.
    pub question: String,
    /// Words the model gave ask_docs beside the question (its `search` argument), from a logged run.
    #[serde(default)]
    pub search: String,
    /// The passages that hold the answer; none for a question the documents do not answer.
    #[serde(default)]
    pub gold: Option<Vec<Gold>>,
    /// Whether every gold passage must be read, or any one.
    #[serde(default)]
    pub need: Need,
}

/// How many of a row's gold passages a read must hold.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Need {
    /// Every one: the answer joins them.
    #[default]
    All,
    /// Any one: each holds the whole answer.
    Any,
}

/// A passage that holds (part of) the answer, copied from the document's text.
#[derive(Clone, Debug, Deserialize)]
pub struct Gold {
    /// The document, by its id.
    pub doc: String,
    /// The passage; none until docfollow's `score.py gold --fill` copies it from a document the
    /// container could not fetch.
    pub text: Option<String>,
}

/// `docs.json`: the documents, by id.
#[derive(Deserialize)]
struct DocsFile {
    docs: Vec<DocEntry>,
}

#[derive(Deserialize)]
struct DocEntry {
    id: String,
    /// The file in the cache; none for a document only linked.
    file: Option<String>,
}

/// The piece check's result for one row.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Piece {
    /// The row's id.
    pub id: String,
    /// Parts the documents were cut into.
    pub parts: usize,
    /// The gold passages read in the first read (as `need` counts them).
    pub first: bool,
    /// Read in the first read or the second, which runs after a first read with no fact.
    pub second: bool,
    /// The place of the gold's parts in the whole ranking, from 1 (the worst part's for "all", the
    /// best passage's for "any"); none when a part shares no word with the question.
    pub rank: Option<usize>,
    /// Inside a first-read excerpt with `--window` lines around it; none when the window is 0.
    pub window: Option<bool>,
    /// Gold passages not found in the extracted text: an extraction miss, not a picking one.
    pub unfound: Vec<String>,
}

/// What `pieces` reads: the parts per read and the excerpt window, as config.toml's
/// `docs_workers` and `docs_window`.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    /// Parts per read.
    pub parts: usize,
    /// Tokens of the file read on each side of a part.
    pub window: u32,
}

/// The piece check of `row`, whose documents are `files` (`docs.json`'s files, by id), as the
/// app reads them attached: `gather_in`, then the ranking ask_docs' first and second reads use.
/// `data_dir` holds the PDF extract cache.
pub fn pieces(
    row: &Row,
    files: &BTreeMap<String, PathBuf>,
    data_dir: &Path,
    reading: Reading,
) -> anyhow::Result<Piece> {
    let attached: Vec<PathBuf> = (row.docs.iter())
        .map(|d| {
            files
                .get(d)
                .cloned()
                .with_context(|| format!("{}: no file for {d}", row.id))
        })
        .collect::<anyhow::Result<_>>()?;
    let ctx = ToolCtx {
        allowed: attached,
        data_dir: data_dir.into(),
        source: String::new(),
    };
    let g = ask_docs::gather_in(&ctx, None, &AtomicBool::default())
        .map_err(|e| anyhow::anyhow!("{}: {e}", row.id))?;
    // As ask_docs ranks: the question, and the words the model gave on their own line.
    let ranked_by = match row.search.trim() {
        "" => row.question.clone(),
        search => format!("{}\n{search}", row.question),
    };
    let top = reading.parts;
    let first: Vec<usize> = ask_docs::rank_docs(&g.chunks, &ranked_by, top)
        .map(|c| ask_docs::cover_names(&g.chunks, c, &ranked_by, top))?
        .into_iter()
        .map(|(i, _)| i)
        .collect();
    let second: Vec<usize> = (ask_docs::rank_docs(&g.chunks, &ranked_by, top + first.len())?)
        .into_iter()
        .map(|(i, _)| i)
        .filter(|i| !first.contains(i))
        .take(top)
        .collect();
    let all = ask_docs::rank_all(&g.chunks, &ranked_by)?;
    let mut unfound = Vec::new();
    // Per gold passage: the parts it is on.
    let mut on: Vec<Vec<usize>> = Vec::new();
    let mut windowed: Vec<bool> = Vec::new();
    for gold in row.gold.iter().flatten() {
        let Some(text) = &gold.text else { continue };
        let name = (files.get(&gold.doc))
            .and_then(|f| f.file_name())
            .map(PathBuf::from)
            .unwrap_or_default();
        let found = g.texts.get(&name).and_then(|t| locate(t, text));
        let Some((a, z)) = found else {
            unfound.push(text.clone());
            continue;
        };
        on.push(
            (g.chunks.iter().enumerate())
                .filter(|(_, c)| c.file == name && c.start < z && c.start + c.text.len() > a)
                .map(|(i, _)| i)
                .collect(),
        );
        if reading.window > 0 {
            let wanted = cite::compared(text, true).0;
            windowed.push((first.iter()).any(|&i| {
                let ex = ask_docs::excerpt(&g, &g.chunks[i], reading.window);
                cite::compared(&ex.lines.join("\n"), true)
                    .0
                    .contains(&wanted)
            }));
        }
    }
    let read = |set: &[usize]| {
        let held = |parts: &Vec<usize>| parts.iter().all(|i| set.contains(i));
        match row.need {
            _ if on.is_empty() => false,
            Need::All => unfound.is_empty() && on.iter().all(held),
            Need::Any => on.iter().any(held),
        }
    };
    let both: Vec<usize> = first.iter().chain(&second).copied().collect();
    let place = |parts: &Vec<usize>| -> Option<usize> {
        (parts.iter())
            .map(|i| all.iter().position(|a| a == i).map(|p| p + 1))
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .max()
    };
    let ranks: Vec<Option<usize>> = on.iter().map(place).collect();
    let rank = match row.need {
        Need::All if unfound.is_empty() => ranks.iter().copied().collect::<Option<Vec<_>>>(),
        Need::All => None,
        Need::Any => Some(ranks.iter().flatten().copied().collect()),
    }
    .and_then(|r| match row.need {
        Need::All => r.into_iter().max(),
        Need::Any => r.into_iter().min(),
    });
    let window = (reading.window > 0).then(|| match row.need {
        Need::All => !windowed.is_empty() && unfound.is_empty() && windowed.iter().all(|&w| w),
        Need::Any => windowed.iter().any(|&w| w),
    });
    Ok(Piece {
        id: row.id.clone(),
        parts: g.chunks.len(),
        first: read(&first),
        second: read(&both),
        rank,
        window: window.map(|w| w || read(&first)),
        unfound,
    })
}

/// The byte range of `passage` in `text`, compared as the quote check compares (case, spaces,
/// line-end hyphens, curly quotes and ligatures folded), or none.
pub fn locate(text: &str, passage: &str) -> Option<(usize, usize)> {
    let (folded, from) = cite::compared(text, true);
    let wanted = cite::compared(passage, true).0;
    if wanted.is_empty() {
        return None;
    }
    let i = folded.find(&wanted)?;
    let last = from[i + wanted.len() - 1];
    Some((from[i], text.ceil_char_boundary(last + 1)))
}

/// One change the mutation check makes to a right answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// No change: a flag is a false alarm.
    Same,
    /// A dropped "the", a comma or a hyphen: the meaning is the same, a flag is a false alarm.
    Cosmetic,
    /// A number swapped for the nearest other number on the same page.
    NeighbourNumber,
    /// A number swapped for one from another page.
    OtherPageNumber,
    /// A number ten times as large, or "million" for "billion".
    Scale,
    /// A year one later.
    Year,
    /// A number with the same count of digits, each changed.
    Digits,
    /// A name swapped for another capitalized word of the document.
    Name,
    /// "not" added, or taken out.
    Negation,
}

impl Kind {
    /// Every kind, in the report's order.
    pub const ALL: [Kind; 9] = [
        Kind::Same,
        Kind::Cosmetic,
        Kind::NeighbourNumber,
        Kind::OtherPageNumber,
        Kind::Scale,
        Kind::Year,
        Kind::Digits,
        Kind::Name,
        Kind::Negation,
    ];

    /// Whether a check should flag the change: it changes what the answer says.
    pub fn changes_meaning(self) -> bool {
        !matches!(self, Kind::Same | Kind::Cosmetic)
    }
}

/// How the answer gives the passage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Form {
    /// In double quotes, its page cited after: the quote check reads it.
    Quoted,
    /// As the answer's own sentence, its page cited after: only the number check reads it.
    Plain,
}

/// One changed answer and whether the checks flagged it.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Mutation {
    /// The row's id.
    pub id: String,
    /// The change.
    pub kind: Kind,
    /// How the passage was given.
    pub form: Form,
    /// The answer the checks read.
    pub answer: String,
    /// The notes the checks gave; none is a pass.
    pub notes: Vec<String>,
}

/// Numbers as the number check reads them: digits with their thousands commas and decimals.
static NUMBER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d[\d,]*(?:\.\d+)?").expect("a valid pattern"));
/// A year a document gives.
static YEAR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:19|20)\d\d\b").expect("a valid pattern"));
/// A capitalized word that can be a name.
static NAME: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-Z][a-z]{2,}\b").expect("a valid pattern"));
/// A verb "not" goes after.
static VERB: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:is|are|was|were|can|will|does|do|did|has|have|should|must|may)\b")
        .expect("a valid pattern")
});

/// A number of `text` the number check reads (two or more digits), with its range.
fn numbers_in(text: &str) -> Vec<(usize, usize, &str)> {
    (NUMBER.find_iter(text))
        .map(|m| {
            let s = m.as_str().trim_end_matches(',');
            (m.start(), m.start() + s.len(), s)
        })
        .filter(|(_, _, s)| s.bytes().filter(u8::is_ascii_digit).count() >= 2)
        .collect()
}

/// `number`'s value, commas aside.
fn value(number: &str) -> Option<f64> {
    number.replace(',', "").parse().ok()
}

/// `gold` with the first match of a number replaced by `with`.
fn swap_first_number(gold: &str, with: impl Fn(&str) -> Option<String>) -> Option<String> {
    let (a, z, n) = numbers_in(gold).into_iter().next()?;
    let new = with(n)?;
    (new != n).then(|| format!("{}{new}{}", &gold[..a], &gold[z..]))
}

/// `gold` (on `page` of `doc`, at byte `at`) changed by `kind`, or none when the change does not
/// apply to it (a passage with no year has no year to move).
pub fn mutate(kind: Kind, gold: &str, doc: &Doc, page: usize, at: usize) -> Option<String> {
    let page_text = |p: usize| doc.pages.get(p).and_then(|p| doc.text.get(p.start..p.end));
    let in_gold: Vec<f64> = numbers_in(gold).iter().filter_map(|n| value(n.2)).collect();
    let foreign = |n: &&str| value(n).is_some_and(|v| !in_gold.contains(&v));
    match kind {
        Kind::Same => Some(gold.to_owned()),
        Kind::Cosmetic => {
            let lower = gold.to_lowercase();
            if let Some(i) = lower.find(" the ") {
                return Some(format!("{}{}", &gold[..i], &gold[i + 4..]));
            }
            if let Some(i) = gold.find(", ") {
                return Some(format!("{}{}", &gold[..i], &gold[i + 1..]));
            }
            let hyphen = (gold.char_indices()).find(|&(i, c)| {
                c == '-'
                    && gold[..i].ends_with(char::is_alphabetic)
                    && gold[i + 1..].starts_with(char::is_alphabetic)
            });
            hyphen.map(|(i, _)| format!("{} {}", &gold[..i], &gold[i + 1..]))
        }
        Kind::NeighbourNumber => {
            let text = page_text(page)?;
            let start = doc.pages[page].start;
            // The nearest number of the page outside the passage, by distance from it.
            let near = (numbers_in(text).into_iter())
                .filter(|(_, _, n)| foreign(n))
                .min_by_key(|(a, _, _)| (start + a).abs_diff(at))?;
            swap_first_number(gold, |_| Some(near.2.to_owned()))
        }
        Kind::OtherPageNumber => {
            let here: Vec<f64> = (numbers_in(page_text(page)?).iter())
                .filter_map(|n| value(n.2))
                .collect();
            // The nearest page with a number this page does not have.
            let other = (1..doc.pages.len()).find_map(|d| {
                [page.checked_sub(d), Some(page + d)]
                    .into_iter()
                    .flatten()
                    .filter_map(page_text)
                    .flat_map(numbers_in)
                    .find(|(_, _, n)| value(n).is_some_and(|v| !here.contains(&v)))
                    .map(|(_, _, n)| n.to_owned())
            })?;
            swap_first_number(gold, |_| Some(other.clone()))
        }
        Kind::Scale => {
            for (from, to) in [(" million", " billion"), (" billion", " million")] {
                if let Some(i) = gold.find(from) {
                    return Some(format!("{}{to}{}", &gold[..i], &gold[i + from.len()..]));
                }
            }
            swap_first_number(gold, |n| {
                let decimals = n.split_once('.').map_or(0, |(_, d)| d.len());
                Some(format!("{:.*}", decimals, value(n)? * 10.0))
            })
        }
        Kind::Year => {
            let m = YEAR.find(gold)?;
            let year: u32 = m.as_str().parse().ok()?;
            Some(format!(
                "{}{}{}",
                &gold[..m.start()],
                year + 1,
                &gold[m.end()..]
            ))
        }
        Kind::Digits => swap_first_number(gold, |n| {
            let mut first = true;
            Some(
                n.chars()
                    .map(|c| match c.to_digit(10) {
                        Some(d) if std::mem::take(&mut first) => {
                            char::from_digit(d % 9 + 1, 10).unwrap_or(c)
                        }
                        Some(d) => char::from_digit((d + 1) % 10, 10).unwrap_or(c),
                        None => c,
                    })
                    .collect(),
            )
        }),
        Kind::Name => {
            // Not the passage's first word, which is capitalized for its sentence.
            let name = NAME.find_iter(gold).find(|m| m.start() > 0)?;
            let other = (NAME.find_iter(page_text(page)?))
                .map(|m| m.as_str())
                .find(|w| !gold.contains(w))?;
            Some(format!(
                "{}{other}{}",
                &gold[..name.start()],
                &gold[name.end()..]
            ))
        }
        Kind::Negation => {
            if let Some(i) = gold.find(" not ") {
                return Some(format!("{}{}", &gold[..i], &gold[i + 4..]));
            }
            let verb = VERB.find(gold)?;
            Some(format!(
                "{} not{}",
                &gold[..verb.end()],
                &gold[verb.end()..]
            ))
        }
    }
}

/// The answer that gives `passage` in `form` and cites `pages` (from 1).
fn answer(form: Form, passage: &str, pages: (usize, usize)) -> String {
    let cite = match pages {
        (a, z) if a == z => format!("[p. {a}]"),
        (a, z) => format!("[pp. {a}-{z}]"),
    };
    match form {
        Form::Quoted => format!("The document says \"{passage}\" {cite}."),
        Form::Plain => format!("{passage} {cite}."),
    }
}

/// The mutation check of `row`'s gold passages, each in its own document (`docs`, by id), every
/// kind and form that applies.
pub fn mutations(row: &Row, docs: &BTreeMap<String, Doc>) -> Vec<Mutation> {
    let mut out = Vec::new();
    for gold in row.gold.iter().flatten() {
        let (Some(doc), Some(text)) = (docs.get(&gold.doc), &gold.text) else {
            continue;
        };
        let Some((a, z)) = locate(&doc.text, text) else {
            continue;
        };
        // The passage as the document has it, so an unchanged quote is the page's own words.
        let passage = doc.text[a..z]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let pages = (doc.page_of(a) + 1, doc.page_of(z.saturating_sub(1)) + 1);
        for kind in Kind::ALL {
            let Some(changed) = mutate(kind, &passage, doc, pages.0 - 1, a) else {
                continue;
            };
            // A passage with its own double quotes cannot be quoted whole, and in a plain
            // sentence its quotes read as a quote of their own.
            if passage.contains(['"', '\u{201c}', '\u{201d}']) {
                break;
            }
            for form in [Form::Quoted, Form::Plain] {
                // Too short to be a checked quote.
                let short = passage.chars().count() < web_answer::QUOTE_CHARS;
                if form == Form::Quoted && short {
                    continue;
                }
                let answer = answer(form, &changed, pages);
                let docs = std::slice::from_ref(doc);
                let mut notes = cite::check(&answer, docs, &[]).notes;
                notes.extend(cite::numbers(&answer, docs, &row.question, &[]));
                out.push(Mutation {
                    id: row.id.clone(),
                    kind,
                    form,
                    answer,
                    notes,
                });
            }
        }
    }
    out
}

/// One kind and form's count in the report: answers made, and answers flagged.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Tally {
    /// The change.
    pub kind: Kind,
    /// How the passage was given.
    pub form: Form,
    /// Answers made.
    pub made: usize,
    /// Answers the checks flagged.
    pub flagged: usize,
}

/// The counts of `mutations` by kind and form, in `Kind::ALL` order.
pub fn tally(mutations: &[Mutation]) -> Vec<Tally> {
    let mut out = Vec::new();
    for kind in Kind::ALL {
        for form in [Form::Quoted, Form::Plain] {
            let of: Vec<_> = (mutations.iter())
                .filter(|m| m.kind == kind && m.form == form)
                .collect();
            out.push(Tally {
                kind,
                form,
                made: of.len(),
                flagged: of.iter().filter(|m| !m.notes.is_empty()).count(),
            });
        }
    }
    out
}

/// The `doc-checks` report.
#[derive(Debug, Serialize)]
pub struct Report {
    /// `SCHEMA`.
    pub schema: &'static str,
    /// Parts per read and the window.
    pub parts: usize,
    /// The excerpt window, in tokens a side.
    pub window: u32,
    /// The piece check, per row with gold.
    pub pieces: Vec<Piece>,
    /// The mutation check's counts.
    pub tally: Vec<Tally>,
    /// Every changed answer the checks read.
    pub mutations: Vec<Mutation>,
    /// Rows or documents that could not be checked, and why.
    pub skipped: Vec<String>,
}

/// Runs both checks over the set in `docs_json` and `questions`, its files in `cache`.
pub fn run(
    docs_json: &Path,
    questions: &Path,
    cache: &Path,
    reading: Reading,
) -> anyhow::Result<Report> {
    let read = |p: &Path| fs::read_to_string(p).with_context(|| format!("reading {}", p.display()));
    let entries: DocsFile = serde_json::from_str(&read(docs_json)?)
        .with_context(|| format!("{} is no docs.json", docs_json.display()))?;
    let rows: Vec<Row> = (read(questions)?.lines())
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            serde_json::from_str(l)
                .with_context(|| format!("a row of {}: {l}", questions.display()))
        })
        .collect::<anyhow::Result<_>>()?;
    let mut skipped = Vec::new();
    let mut files = BTreeMap::new();
    for e in entries.docs {
        let Some(file) = e.file else { continue };
        let path = cache.join(&file);
        match fs::canonicalize(&path) {
            Ok(real) => {
                files.insert(e.id, real);
            }
            Err(_) => skipped.push(format!("{}: {} is not in the cache", e.id, path.display())),
        }
    }
    let scratch = tempfile::tempdir()?;
    let mut docs = BTreeMap::new();
    for (id, path) in &files {
        let text = read_papers::text_of(path, &AtomicBool::default());
        let pdf = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
        let rep = if pdf { Rep::Pdf } else { Rep::Text };
        match text {
            Ok(text) => {
                docs.insert(id.clone(), source::doc(0, id, "", rep, text));
            }
            Err(e) => skipped.push(format!("{id}: {e}")),
        }
    }
    let mut pieces_out = Vec::new();
    let mut mutations_out = Vec::new();
    for row in rows
        .iter()
        .filter(|r| r.gold.as_ref().is_some_and(|g| !g.is_empty()))
    {
        if row.gold.iter().flatten().any(|g| g.text.is_none()) {
            skipped.push(format!("{}: a gold passage is not filled in", row.id));
            continue;
        }
        if let Some(d) = row.docs.iter().find(|d| !files.contains_key(*d)) {
            skipped.push(format!("{}: document {d} is not in the cache", row.id));
            continue;
        }
        match pieces(row, &files, scratch.path(), reading) {
            Ok(p) => pieces_out.push(p),
            Err(e) => skipped.push(format!("{e:#}")),
        }
        for gold in row.gold.iter().flatten() {
            if let (Some(doc), Some(text)) = (docs.get(&gold.doc), &gold.text)
                && locate(&doc.text, text).is_none()
            {
                let (id, doc) = (&row.id, &gold.doc);
                skipped.push(format!("{id}: not found in {doc}, so not changed: {text}"));
            }
        }
        mutations_out.extend(mutations(row, &docs));
    }
    Ok(Report {
        schema: SCHEMA,
        parts: reading.parts,
        window: reading.window,
        tally: tally(&mutations_out),
        pieces: pieces_out,
        mutations: mutations_out,
        skipped,
    })
}

/// The report's tables, as the command prints them.
pub fn table(r: &Report) -> String {
    let mut out = String::new();
    let n = r.pieces.len();
    let count = |f: &dyn Fn(&Piece) -> bool| r.pieces.iter().filter(|p| f(p)).count();
    let pct = |k: usize, n: usize| match n {
        0 => "-".to_string(),
        n => format!("{:.0}%", 100.0 * k as f64 / n as f64),
    };
    let first = count(&|p| p.first);
    let second = count(&|p| p.second);
    let unfound = count(&|p| !p.unfound.is_empty());
    out += &format!(
        "Piece check (T1), {n} rows, {} parts a read, window {}:\n",
        r.parts, r.window
    );
    out += &format!(
        "  gold read in the first read:      {first} ({})\n",
        pct(first, n)
    );
    out += &format!(
        "  gold read by the second read:     {second} ({})\n",
        pct(second, n)
    );
    if r.window > 0 {
        let w = count(&|p| p.window == Some(true));
        out += &format!("  gold inside a first-read window:  {w} ({})\n", pct(w, n));
    }
    out += &format!("  gold not in the extracted text:   {unfound}\n");
    let mut ranks: Vec<usize> = r.pieces.iter().filter_map(|p| p.rank).collect();
    ranks.sort_unstable();
    if let Some(&mid) = ranks.get(ranks.len() / 2) {
        out += &format!("  median rank of the gold part:     {mid}\n");
    }
    let missed: Vec<String> = (r.pieces.iter())
        .filter(|p| !p.first)
        .map(|p| match p.rank {
            Some(k) => format!("{} (rank {k} of {})", p.id, p.parts),
            None if !p.unfound.is_empty() => format!("{} (not in text)", p.id),
            None => format!("{} (no shared word)", p.id),
        })
        .collect();
    if !missed.is_empty() {
        out += &format!("  missed in the first read: {}\n", missed.join(", "));
    }
    out += "\nMutation check (T0b): answers flagged by the document checks\n";
    out += "  change                 should   quoted          plain\n";
    for kind in Kind::ALL {
        let cell = |form: Form| {
            let t = r.tally.iter().find(|t| t.kind == kind && t.form == form);
            t.map_or("-".into(), |t| {
                format!("{}/{} ({})", t.flagged, t.made, pct(t.flagged, t.made))
            })
        };
        let should = if kind.changes_meaning() {
            "flag"
        } else {
            "pass"
        };
        let name = serde_json::to_value(kind).ok();
        let name = name.as_ref().and_then(|v| v.as_str()).unwrap_or("?");
        out += &format!(
            "  {name:<22} {should:<8} {:<15} {}\n",
            cell(Form::Quoted),
            cell(Form::Plain)
        );
    }
    for s in &r.skipped {
        out += &format!("skipped: {s}\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A two-page document as the folio module reads one.
    fn doc() -> Doc {
        let text = "Annual report\n\nRevenue was $4,210 million in 2024, up from $3,880 million.\n\
                    The Company is based in Austin.\n\x0cPage two\n\nHeadcount reached 12,400 people \
                    at Acme Labs, and the plant in Dallas opened.\n";
        source::doc(0, "report.pdf", "", Rep::Pdf, text.into())
    }

    fn row(gold: &str) -> Row {
        Row {
            id: "r".into(),
            docs: vec!["d".into()],
            question: "What was revenue?".into(),
            search: String::new(),
            gold: Some(vec![Gold {
                doc: "d".into(),
                text: Some(gold.into()),
            }]),
            need: Need::All,
        }
    }

    #[test]
    fn locate_folds_spaces_and_case() {
        let text = "Revenue  was\n$4,210 Million in 2024";
        let (a, z) = locate(text, "revenue was $4,210 million").expect("found");
        assert_eq!(&text[a..z], "Revenue  was\n$4,210 Million");
        assert_eq!(locate(text, "revenue was $5"), None);
    }

    #[test]
    fn mutations_change_one_thing() {
        let d = doc();
        let gold = "Revenue was $4,210 million in 2024, up from $3,880 million.";
        let at = d.text.find("Revenue was").expect("there");
        let m = |k| mutate(k, gold, &d, 0, at).expect("applies");
        assert_eq!(m(Kind::Same), gold);
        assert_eq!(
            m(Kind::Cosmetic),
            "Revenue was $4,210 million in 2024 up from $3,880 million."
        );
        assert_eq!(
            m(Kind::OtherPageNumber),
            "Revenue was $12,400 million in 2024, up from $3,880 million."
        );
        assert_eq!(
            m(Kind::Scale),
            "Revenue was $4,210 billion in 2024, up from $3,880 million."
        );
        assert_eq!(
            m(Kind::Year),
            "Revenue was $4,210 million in 2025, up from $3,880 million."
        );
        assert_eq!(
            m(Kind::Digits),
            "Revenue was $5,321 million in 2024, up from $3,880 million."
        );
        // The passage's numbers are not its neighbours: the page has no other.
        assert_eq!(mutate(Kind::NeighbourNumber, gold, &d, 0, at), None);
        let name = "The Company is based in Austin.";
        assert_eq!(
            mutate(Kind::Name, name, &d, 0, 0).as_deref(),
            Some("The Annual is based in Austin.")
        );
        assert_eq!(
            mutate(Kind::Negation, name, &d, 0, 0).as_deref(),
            Some("The Company is not based in Austin.")
        );
    }

    /// The checks on the mutations: an exact quote passes and a changed quote is flagged, and in
    /// an unquoted sentence a number from another page is flagged, as the number check reads the
    /// page the sentence cites (it passed while any page had the number: 142 of 152, 7 Dec).
    #[test]
    fn checks_flag_a_number_from_another_page() {
        let d = doc();
        let docs = BTreeMap::from([("d".to_string(), d)]);
        let all = mutations(
            &row("Revenue was $4,210 million in 2024, up from $3,880 million."),
            &docs,
        );
        let flagged = |kind, form| {
            let m = all.iter().find(|m| m.kind == kind && m.form == form);
            !m.expect("made").notes.is_empty()
        };
        assert!(!flagged(Kind::Same, Form::Quoted));
        assert!(!flagged(Kind::Same, Form::Plain));
        assert!(flagged(Kind::Year, Form::Quoted));
        assert!(flagged(Kind::Digits, Form::Plain));
        assert!(flagged(Kind::OtherPageNumber, Form::Plain));
        assert!(!flagged(Kind::Cosmetic, Form::Quoted));
    }

    #[test]
    fn pieces_find_the_gold_part_and_its_rank() {
        let dir = tempfile::tempdir().expect("dir");
        // Twelve parts about other things, each too long to join the next, then the one with
        // the answer.
        let mut text = String::new();
        let filler = "The pump moves water through the pipe every hour. ".repeat(12);
        for i in 0..12 {
            text += &format!("Section {i}\n\n{filler}\n\n");
        }
        text += "Warranty\n\nThe warranty lasts five years from the date of purchase.\n";
        let file = dir.path().join("manual.txt");
        fs::write(&file, &text).expect("written");
        let files = BTreeMap::from([("m".to_string(), fs::canonicalize(&file).expect("real"))]);
        let mut r = row("The warranty lasts five years");
        r.docs = vec!["m".into()];
        r.gold.as_mut().expect("gold")[0].doc = "m".into();
        r.question = "How long is the warranty?".into();
        let reading = Reading {
            parts: 1,
            window: 0,
        };
        let p = pieces(&r, &files, dir.path(), reading).expect("checked");
        assert!(p.first && p.second);
        assert_eq!(p.rank, Some(1));
        // "last" finds "lasts" by its stem (`ask_docs::rank_docs`).
        r.question = "How long does it last?".into();
        let p = pieces(&r, &files, dir.path(), reading).expect("checked");
        assert_eq!((p.first, p.rank), (true, Some(1)));
        // No word in common: not read, no rank.
        r.question = "What is the guarantee period?".into();
        let p = pieces(&r, &files, dir.path(), reading).expect("checked");
        assert!(!p.first);
        assert_eq!(p.rank, None);
        r.gold.as_mut().expect("gold")[0].text = Some("not in the manual".into());
        let p = pieces(&r, &files, dir.path(), reading).expect("checked");
        assert_eq!(p.unfound, ["not in the manual"]);
    }

    /// A passage that the check itself does not find was dropped without a word, and the report
    /// then showed no false alarm for it.
    #[test]
    fn a_passage_that_is_not_changed_is_listed() {
        let dir = tempfile::tempdir().expect("a folder");
        let at = |name: &str, text: &str| {
            let path = dir.path().join(name);
            fs::write(&path, text).expect("written");
            path
        };
        at("a.txt", "Revenue was $4,210 million in 2024.\n");
        let docs = at("docs.json", r#"{"docs": [{"id": "d", "file": "a.txt"}]}"#);
        let row = |id: &str, gold: &str| {
            let gold = serde_json::json!([{"doc": "d", "text": gold}]);
            serde_json::json!({"id": id, "docs": ["d"], "question": "Revenue?", "gold": gold})
        };
        let (found, lost) = (row("found", "$4,210 million"), row("lost", "$9 million"));
        let questions = at("q.jsonl", &format!("{found}\n{lost}\n"));
        let reading = Reading {
            parts: 1,
            window: 0,
        };
        let r = run(&docs, &questions, dir.path(), reading).expect("checked");
        assert!(r.mutations.iter().all(|m| m.id == "found"));
        assert_eq!(
            r.skipped,
            ["lost: not found in d, so not changed: $9 million"]
        );
        assert!(table(&r).contains("skipped: lost: not found in d"));
    }
}
