//! The dashboard bench: the ledger's extractor run over a paperwork set with an answer key
//! (bench/agent/dashboard), each entry it keeps scored against `answers.jsonl` and the month's
//! summary it adds up to against `summary.json`, figure by figure. It measures; it changes
//! nothing in the extractor or the set.
//!
//! An entry is the answer on its line: from the same document, on a line whose text is the
//! answer's `quote` (each run of whitespace one space), so the score does not hang on how the
//! ledger numbers the lines of a PDF or a mail. One entry takes each answer, one of its kind
//! first. An entry is right when it is an answer's and has its kind, amount (minor units and
//! currency), date, due date and category; its payee, which a document may name in more than one
//! way, is counted apart (`Agree::payee`, by `payee_key`).
//!
//! The summary is `summarize` over the kept entries for `summary.json`'s month and day, its
//! coverage that of the read. A figure's entries are compared as answer ids, an entry no answer
//! is on keeping its own id, and an answer with `same_as` stands for the line it names: the key
//! counts that line alone and the ledger names both in the figure it counts once.

use std::{
    cell::RefCell,
    collections::{BTreeSet, HashMap},
    fmt::Write as _,
    fs,
    path::{Component, Path, PathBuf},
    time::Instant,
};

use anyhow::Context;
use chrono::NaiveDate;
use larch::{GenParams, Larch};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    ledger::{
        Category, Currency, Entry, Extract, Kind, Money, Origin, Summary, Unread,
        extract::{self, Document, Extracted},
        mail,
        summary::{payee_key, summarize},
    },
    runtime::inference::SeatAdmission,
    skills::ask_docs,
    tool::ToolCtx,
    workers::Workers,
};

/// The report's `schema`.
pub const SCHEMA: &str = "larch-agent-dashboard/1";
/// The answer key in a set's folder: one entry per line.
pub const ANSWERS: &str = "answers.jsonl";
/// The summary the answers add up to, in a set's folder.
pub const SUMMARY: &str = "summary.json";
/// The documents' folder in a set's folder.
pub const DOCS: &str = "docs";

/// One line of `answers.jsonl` (bench/agent/dashboard/README.md names the fields).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    /// The key's own id: `a001`, ...
    pub id: String,
    /// The document, relative to the set's folder: `docs/...`.
    pub file: String,
    /// The line, as the key counts a document's lines.
    pub line: u32,
    /// 1 for a PDF, else none.
    pub page: Option<u32>,
    /// The entry's kind.
    pub kind: Kind,
    /// Who was paid or, for income, who paid.
    pub payee: String,
    /// The sum in minor units; a refund is negative.
    pub amount: i64,
    /// The sum's currency.
    pub currency: Currency,
    /// The day the document dates it.
    pub date: NaiveDate,
    /// The day a bill is due or a plan renews.
    pub due: Option<NaiveDate>,
    /// The entry's category.
    pub category: Category,
    /// The sum as the line writes it.
    pub text: String,
    /// The whole line.
    pub quote: String,
    /// For the same money as a statement's line, that line's answer id.
    pub same_as: Option<String>,
    /// A mail file's `Message-ID`.
    pub message_id: Option<String>,
}

impl Answer {
    /// The sum.
    pub fn money(&self) -> Money {
        Money {
            minor: self.amount,
            currency: self.currency,
        }
    }
}

/// A paperwork set, checked whole before any model loads.
#[derive(Clone, Debug)]
pub struct Set {
    /// Its folder, absolute.
    pub dir: PathBuf,
    /// The folder's own name, which the report gives: no path of the machine.
    pub name: String,
    /// `answers.jsonl`, in file order.
    pub answers: Vec<Answer>,
    /// `summary.json`, whose entries are answer ids.
    pub expected: Summary,
    /// The documents, relative to the folder with `/` between names, in byte order.
    pub files: Vec<String>,
    /// The set's hash: the SHA-256 of `sha256sum`'s lines for `ANSWERS`, `SUMMARY` and every
    /// file under `DOCS`, by path in byte order.
    pub sha256: String,
}

/// The set in `dir`. An answer with an id twice, on a document the set lacks, or `same_as` an id
/// the key lacks, and a summary entry the key lacks, fail the set.
pub fn load(dir: &Path) -> anyhow::Result<Set> {
    let dir = std::path::absolute(dir)?;
    let name = (dir.components().rev())
        .find_map(|c| match c {
            Component::Normal(n) => Some(n.to_string_lossy().into_owned()),
            _ => None,
        })
        .unwrap_or_default();
    let read = |name: &str| {
        let path = dir.join(name);
        fs::read(&path).with_context(|| format!("reading {}", path.display()))
    };
    let answers_bytes = read(ANSWERS)?;
    let summary_bytes = read(SUMMARY)?;
    let text = std::str::from_utf8(&answers_bytes).context("answers.jsonl is not UTF-8")?;
    let answers: Vec<Answer> = (text.lines().enumerate())
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            serde_json::from_str(l).with_context(|| format!("answers.jsonl line {}", i + 1))
        })
        .collect::<anyhow::Result<_>>()?;
    anyhow::ensure!(
        !answers.is_empty(),
        "{} has no answers",
        dir.join(ANSWERS).display()
    );
    let expected: Summary =
        serde_json::from_slice(&summary_bytes).context("summary.json is not a Summary")?;

    let mut files = Vec::new();
    walk(&dir, Path::new(DOCS), &mut files)?;
    files.sort();
    let mut sums = String::new();
    let mut listed: Vec<(String, Vec<u8>)> = vec![
        (ANSWERS.to_owned(), answers_bytes),
        (SUMMARY.to_owned(), summary_bytes),
    ];
    for f in &files {
        listed.push((f.clone(), read(f)?));
    }
    listed.sort_by(|a, b| a.0.cmp(&b.0));
    for (f, bytes) in &listed {
        let _ = writeln!(sums, "{}  {f}", hex(bytes));
    }

    let ids: BTreeSet<&str> = answers.iter().map(|a| a.id.as_str()).collect();
    anyhow::ensure!(ids.len() == answers.len(), "answers.jsonl has an id twice");
    for a in &answers {
        anyhow::ensure!(files.contains(&a.file), "{}: no document {}", a.id, a.file);
        if let Some(same) = &a.same_as {
            anyhow::ensure!(
                ids.contains(same.as_str()),
                "{}: same_as {same} is no answer",
                a.id
            );
        }
    }
    let e = &expected;
    let named = (e.spent.values().chain([&e.income]).flat_map(|t| &t.entries))
        .chain(e.subscriptions.iter().flat_map(|s| &s.entries))
        .chain(e.bills.iter().flat_map(|b| &b.entries))
        .chain(e.price_changes.iter().flat_map(|p| &p.entries))
        .chain(e.renewals.iter().flat_map(|r| &r.entries));
    for id in named {
        anyhow::ensure!(
            ids.contains(id.as_str()),
            "summary.json names {}, no answer",
            id.as_str()
        );
    }
    Ok(Set {
        sha256: hex(sums.as_bytes()),
        dir,
        name,
        answers,
        expected,
        files,
    })
}

/// The lower-case hex SHA-256 of `bytes`.
fn hex(bytes: &[u8]) -> String {
    larch::bench::hex(&larch::bench::sha256(bytes))
}

/// Adds the plain files under `root/rel` to `files`, as `rel/...` with `/` between names. A link
/// or any other entry that is no folder or plain file fails the set: the bench reads what the
/// key was written for.
fn walk(root: &Path, rel: &Path, files: &mut Vec<String>) -> anyhow::Result<()> {
    let at = root.join(rel);
    for entry in fs::read_dir(&at).with_context(|| format!("listing {}", at.display()))? {
        let entry = entry?;
        let rel = rel.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            walk(root, &rel, files)?;
        } else if kind.is_file() {
            files.push(slashed(&rel)?);
        } else {
            anyhow::bail!("{} is no plain file", root.join(&rel).display());
        }
    }
    Ok(())
}

/// `path`'s names with `/` between them, as the key writes its files.
fn slashed(path: &Path) -> anyhow::Result<String> {
    let names: Option<Vec<&str>> = (path.components())
        .map(|c| match c {
            Component::Normal(n) => n.to_str(),
            _ => None,
        })
        .collect();
    Ok(names
        .with_context(|| format!("{} is no plain relative UTF-8 path", path.display()))?
        .join("/"))
}

/// The set's documents as the ledger reads them.
#[derive(Clone, Debug)]
pub struct Read {
    /// Each document with text, by file: a PDF, text and Markdown file as ask-docs reads it
    /// (`ask_docs::gather`), each message of a mail file as `mail::messages` reads it.
    pub documents: Vec<Document>,
    /// Files and messages not read, and why.
    pub unread: Vec<Unread>,
    /// The set's file each document and unread origin is.
    files: HashMap<Origin, String>,
}

impl Read {
    /// The set's file `origin` is, as the key names it.
    fn file(&self, origin: &Origin) -> String {
        self.files.get(origin).cloned().unwrap_or_default()
    }
}

/// Reads `set`'s documents, PDFs' text cached in the data folder `scratch`. Each origin names
/// its file relative to `DOCS`, so no prompt shows a path of the machine. A file neither read
/// nor reported unread fails the read: a score of part of the set would read as the whole's.
pub fn read(set: &Set, scratch: &Path) -> anyhow::Result<Read> {
    let docs = set.dir.join(DOCS);
    let folder = docs.to_str().context("the set's path is not UTF-8")?;
    let ctx = ToolCtx {
        allowed: vec![docs.clone()],
        data_dir: scratch.to_owned(),
        source: String::new(),
    };
    let gathered =
        ask_docs::gather(&ctx, folder).with_context(|| format!("reading {}", docs.display()))?;
    let (mut documents, mut unread) = extract::documents(gathered);
    for file in set.files.iter().filter(|f| mail::is_mail(Path::new(f))) {
        let rel = PathBuf::from(file.strip_prefix(&format!("{DOCS}/")).unwrap_or(file));
        let whole = Origin::File { path: rel.clone() };
        let messages = match mail::messages(&set.dir.join(file), None) {
            Ok(m) => m,
            Err(e) => {
                unread.push(Unread {
                    origin: whole,
                    reason: e.to_string(),
                });
                continue;
            }
        };
        for message in messages {
            match message {
                Ok(m) => {
                    let Origin::Mail { message_id, .. } = m.origin else {
                        anyhow::bail!("{file}: a message with no mail origin");
                    };
                    let origin = Origin::Mail {
                        file: rel.clone(),
                        message_id,
                    };
                    documents.push(Document::new(origin, m.text));
                }
                Err(e) => unread.push(Unread {
                    origin: whole.clone(),
                    reason: e.to_string(),
                }),
            }
        }
    }
    let mut files = HashMap::new();
    for origin in (documents.iter().map(|d| &d.origin)).chain(unread.iter().map(|u| &u.origin)) {
        let rel = match origin {
            Origin::File { path } => path,
            Origin::Mail { file, .. } => file,
            Origin::Connection { .. } => anyhow::bail!("a set's document from a connection"),
        };
        files.insert(origin.clone(), format!("{DOCS}/{}", slashed(rel)?));
    }
    let seen: BTreeSet<&String> = files.values().collect();
    let missing: Vec<&String> = set.files.iter().filter(|f| !seen.contains(f)).collect();
    anyhow::ensure!(
        missing.is_empty(),
        "not read, and not reported why: {missing:?}"
    );
    documents.sort_by_cached_key(|d| files.get(&d.origin).cloned());
    Ok(Read {
        documents,
        unread,
        files,
    })
}

/// An extractor that counts what it is asked: the prompts of each call, the first one prompt
/// per chunk and the second the retries.
struct Counted<'a, E: ?Sized> {
    /// The extractor asked.
    inner: &'a E,
    /// The prompts of each call, in call order.
    calls: RefCell<Vec<usize>>,
}

impl<E: Extract + ?Sized> Extract for Counted<'_, E> {
    fn extract(&self, system: &str, prompts: &[String]) -> Vec<Result<String, String>> {
        self.calls.borrow_mut().push(prompts.len());
        self.inner.extract(system, prompts)
    }
}

/// What one run read and asked, and how long it took.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Run {
    /// Documents with text: a file, or a message of a mail file.
    pub documents: usize,
    /// Files and messages not read, and why.
    pub unread: Vec<FileWhy>,
    /// Chunks the documents were cut into: one prompt each.
    pub chunks: usize,
    /// Chunks asked again after a reply that was no list.
    pub retried: usize,
    /// Seconds to read the documents from disk.
    pub read_seconds: f64,
    /// Seconds the extractor took, retries included.
    pub extract_seconds: f64,
    /// Seconds from the first read to the score.
    pub wall_seconds: f64,
}

/// A file, or one entry's line of it, and why it is in a list.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FileWhy {
    /// The document, as the key names it.
    pub file: String,
    /// The line the reply cited, when there is one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// Why.
    pub reason: String,
    /// The answer on that line, for an entry a check dropped there: one the checks threw away.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,
}

/// Reads `set`, runs `workers` over its documents (`extract::entries`) and scores what they
/// kept, with the data folder `scratch` for the read.
pub fn measure(
    set: &Set,
    scratch: &Path,
    workers: &(impl Extract + ?Sized),
) -> anyhow::Result<(Run, Score)> {
    let started = Instant::now();
    let read = read(set, scratch)?;
    let read_seconds = started.elapsed().as_secs_f64();
    let counted = Counted {
        inner: workers,
        calls: RefCell::new(Vec::new()),
    };
    let extracting = Instant::now();
    let extracted = extract::entries(&counted, &read.documents);
    let extract_seconds = extracting.elapsed().as_secs_f64();
    let calls = counted.calls.into_inner();
    let score = score(set, &read, &extracted);
    let run = Run {
        documents: read.documents.len(),
        unread: (read.unread.iter())
            .map(|u| FileWhy {
                file: read.file(&u.origin),
                line: None,
                reason: u.reason.clone(),
                answer: None,
            })
            .collect(),
        chunks: calls.first().copied().unwrap_or(0),
        retried: calls.get(1).copied().unwrap_or(0),
        read_seconds,
        extract_seconds,
        wall_seconds: started.elapsed().as_secs_f64(),
    };
    Ok((run, score))
}

/// How the kept entries agree with the answers on their lines, field by field.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Agree {
    /// The same kind.
    pub kind: usize,
    /// The same minor units and currency.
    pub amount: usize,
    /// The same date.
    pub date: usize,
    /// The same due date, or both none.
    pub due: usize,
    /// The same category.
    pub category: usize,
    /// The same `payee_key`.
    pub payee: usize,
}

/// A kept entry whose amount is not its answer's, though its line writes it: a check cannot
/// catch a balance or a year-to-date sum taken for the entry's.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Wrong {
    /// The answer.
    pub answer: String,
    /// Its document.
    pub file: String,
    /// The answer's sum.
    pub expected: Money,
    /// The entry's.
    pub got: Money,
}

/// An answer no kept entry is on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Missed {
    /// The answer.
    pub answer: String,
    /// Its document.
    pub file: String,
    /// Its sum as the line writes it.
    pub text: String,
    /// Why a check dropped an entry on its line, when one did.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dropped: Option<String>,
}

/// A kept entry on a line no answer is on, or a second one on an answer's line.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Extra {
    /// Its document.
    pub file: String,
    /// Its line, as the ledger counts them.
    pub line: u32,
    /// Its kind.
    pub kind: Kind,
    /// Its sum.
    pub amount: Money,
    /// The line.
    pub quote: String,
}

/// One figure of the summary: `summary.json`'s and the run's.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Figure {
    /// Which: `spent: food`, `income`, `subscriptions: StreamHollow`, `coverage`, ...
    pub figure: String,
    /// The run's figure is `summary.json`'s.
    pub matches: bool,
    /// The fields that differ; empty when one side has no such figure.
    pub differs: Vec<String>,
    /// `summary.json`'s, none when the run has a figure the key does not.
    pub expected: Option<Value>,
    /// The run's, none when it lacks the key's.
    pub got: Option<Value>,
}

/// The score of one run.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Score {
    /// Answers in the key.
    pub expected: usize,
    /// Entries the checks kept.
    pub kept: usize,
    /// Answers a kept entry is on.
    pub found: usize,
    /// Kept entries that are right: on an answer's line with its kind, amount, date, due date
    /// and category.
    pub right: usize,
    /// `found / expected`.
    pub recall: f64,
    /// `right / kept`; none when nothing was kept.
    pub precision: Option<f64>,
    /// Kept entries on an answer's line with another amount: `wrong`'s length.
    pub wrong_amounts: usize,
    /// How the kept entries on answers' lines agree with them.
    pub agree: Agree,
    /// Entries the checks dropped: `dropped_lines`' length.
    pub dropped: usize,
    /// Of those, the ones on an answer's line.
    pub dropped_on_answers: usize,
    /// Chunks not read and why (`Coverage::failed`).
    pub failed: Vec<FileWhy>,
    /// Each entry a check dropped, and why.
    pub dropped_lines: Vec<FileWhy>,
    /// Each wrong amount.
    pub wrong: Vec<Wrong>,
    /// Each answer not found.
    pub missed: Vec<Missed>,
    /// Each kept entry that is no answer's.
    pub extra: Vec<Extra>,
    /// Figures of the summary that match `summary.json`'s.
    pub figures_matching: usize,
    /// Figures in either summary.
    pub figures: usize,
    /// Each figure.
    pub summary: Vec<Figure>,
}

/// `text` with each run of whitespace one space and none at its ends.
fn squash(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `extracted`, read from `read` of `set`, scored against the key: see the module's rules.
pub fn score(set: &Set, read: &Read, extracted: &Extracted) -> Score {
    let answers = &set.answers;
    let on_line: HashMap<(String, String), usize> = (answers.iter().enumerate())
        .map(|(i, a)| ((a.file.clone(), squash(&a.quote)), i))
        .collect();
    let entries = &extracted.entries;
    let line_of = |e: &Entry| (read.file(&e.source.origin), squash(&e.source.quote));
    // Which answer each entry is, one entry an answer: one of its kind first.
    let mut answer_of: Vec<Option<usize>> = vec![None; entries.len()];
    let mut entry_of: Vec<Option<usize>> = vec![None; answers.len()];
    for same_kind in [true, false] {
        for (i, e) in entries.iter().enumerate() {
            let Some(&a) = on_line.get(&line_of(e)) else {
                continue;
            };
            if answer_of[i].is_none()
                && entry_of[a].is_none()
                && (!same_kind || e.kind == answers[a].kind)
            {
                answer_of[i] = Some(a);
                entry_of[a] = Some(i);
            }
        }
    }

    let mut s = Score {
        expected: answers.len(),
        kept: entries.len(),
        ..Score::default()
    };
    for (e, a) in entries.iter().zip(&answer_of) {
        let Some(a) = a.map(|a| &answers[a]) else {
            s.extra.push(Extra {
                file: read.file(&e.source.origin),
                line: e.source.line,
                kind: e.kind,
                amount: e.amount,
                quote: e.source.quote.clone(),
            });
            continue;
        };
        s.found += 1;
        let agree = &mut s.agree;
        let same = [
            (e.kind == a.kind, &mut agree.kind),
            (e.amount == a.money(), &mut agree.amount),
            (e.date == a.date, &mut agree.date),
            (e.due == a.due, &mut agree.due),
            (e.category == a.category, &mut agree.category),
        ];
        let mut right = true;
        for (same, count) in same {
            *count += usize::from(same);
            right &= same;
        }
        s.agree.payee += usize::from(payee_key(&e.payee) == payee_key(&a.payee));
        s.right += usize::from(right);
        if e.amount != a.money() {
            s.wrong.push(Wrong {
                answer: a.id.clone(),
                file: a.file.clone(),
                expected: a.money(),
                got: e.amount,
            });
        }
    }

    let lines: HashMap<&Origin, Vec<&str>> = (read.documents.iter())
        .map(|d| {
            let lines = (d.text.split_inclusive('\n'))
                .map(|l| l.trim_end_matches(['\n', '\r']))
                .collect();
            (&d.origin, lines)
        })
        .collect();
    let coverage = &extracted.coverage;
    for d in &coverage.dropped {
        let file = read.file(&d.origin);
        let text = (d.line.zip(lines.get(&d.origin)))
            .and_then(|(n, lines)| lines.get(usize::try_from(n).ok()?.checked_sub(1)?));
        let answer = text.and_then(|t| on_line.get(&(file.clone(), squash(t))));
        s.dropped_lines.push(FileWhy {
            file,
            line: d.line,
            reason: d.reason.clone(),
            answer: answer.map(|&a| answers[a].id.clone()),
        });
    }
    for (a, entry) in answers.iter().zip(&entry_of) {
        if entry.is_none() {
            let dropped = s
                .dropped_lines
                .iter()
                .find(|d| d.answer.as_ref() == Some(&a.id));
            s.missed.push(Missed {
                answer: a.id.clone(),
                file: a.file.clone(),
                text: a.text.clone(),
                dropped: dropped.map(|d| d.reason.clone()),
            });
        }
    }
    s.failed = (coverage.failed.iter())
        .map(|u| FileWhy {
            file: read.file(&u.origin),
            line: None,
            reason: u.reason.clone(),
            answer: None,
        })
        .collect();
    s.dropped = s.dropped_lines.len();
    s.dropped_on_answers = s
        .dropped_lines
        .iter()
        .filter(|d| d.answer.is_some())
        .count();
    s.wrong_amounts = s.wrong.len();
    s.recall = s.found as f64 / s.expected.max(1) as f64;
    s.precision = (s.kept > 0).then(|| s.right as f64 / s.kept as f64);

    // The summary, its entries named as the key names them.
    let labels: HashMap<&str, &str> = (entries.iter().zip(&answer_of))
        .filter_map(|(e, a)| Some((e.id.as_str(), answers[(*a)?].id.as_str())))
        .collect();
    let label = |id: &str| labels.get(id).copied().unwrap_or(id).to_owned();
    let same_as: HashMap<&str, &str> = (answers.iter())
        .filter_map(|a| Some((a.id.as_str(), a.same_as.as_deref()?)))
        .collect();
    let canon = |id: &str| same_as.get(id).copied().unwrap_or(id).to_owned();
    let expected = &set.expected;
    let mut got = summarize(entries, expected.month, expected.as_of);
    got.coverage
        .dropped
        .splice(0..0, coverage.dropped.iter().cloned());
    let got_coverage = serde_json::json!({
        "read": coverage.read,
        "failed": read.unread.len() + coverage.failed.len(),
        "kept": coverage.kept,
        "dropped": got.coverage.dropped.len(),
    });
    let expected_coverage = serde_json::json!({
        "read": expected.coverage.read,
        "failed": expected.coverage.failed.len(),
        "kept": expected.coverage.kept,
        "dropped": expected.coverage.dropped.len(),
    });

    let mut figures = Vec::new();
    let categories: BTreeSet<&Category> = expected.spent.keys().chain(got.spent.keys()).collect();
    for c in categories {
        let name = serde_json::to_value(c).ok();
        let name = name.as_ref().and_then(Value::as_str).unwrap_or_default();
        figures.push(figure(
            format!("spent: {name}"),
            expected.spent.get(c).map(|t| labelled(t, &str::to_owned)),
            got.spent.get(c).map(|t| labelled(t, &label)),
            &canon,
        ));
    }
    figures.push(figure(
        "income".into(),
        Some(labelled(&expected.income, &str::to_owned)),
        Some(labelled(&got.income, &label)),
        &canon,
    ));
    let mut list = |name: &str, want: Vec<Value>, have: Vec<Value>| {
        figures.extend(rows(name, want, have, &canon));
    };
    list(
        "subscriptions",
        expected
            .subscriptions
            .iter()
            .map(|r| labelled(r, &str::to_owned))
            .collect(),
        got.subscriptions
            .iter()
            .map(|r| labelled(r, &label))
            .collect(),
    );
    list(
        "priceChanges",
        expected
            .price_changes
            .iter()
            .map(|r| labelled(r, &str::to_owned))
            .collect(),
        got.price_changes
            .iter()
            .map(|r| labelled(r, &label))
            .collect(),
    );
    list(
        "bills",
        expected
            .bills
            .iter()
            .map(|r| labelled(r, &str::to_owned))
            .collect(),
        got.bills.iter().map(|r| labelled(r, &label)).collect(),
    );
    list(
        "renewals",
        expected
            .renewals
            .iter()
            .map(|r| labelled(r, &str::to_owned))
            .collect(),
        got.renewals.iter().map(|r| labelled(r, &label)).collect(),
    );
    figures.push(figure(
        "coverage".into(),
        Some(expected_coverage),
        Some(got_coverage),
        &canon,
    ));
    s.figures = figures.len();
    s.figures_matching = figures.iter().filter(|f| f.matches).count();
    s.summary = figures;
    s
}

/// `value` as JSON, each id of its `entries` named by `label`.
fn labelled<T: Serialize>(value: &T, label: &impl Fn(&str) -> String) -> Value {
    let mut v = serde_json::to_value(value).unwrap_or(Value::Null);
    if let Some(Value::Array(ids)) = v.get_mut("entries") {
        for id in ids.iter_mut() {
            if let Value::String(s) = id {
                *s = label(s);
            }
        }
    }
    v
}

/// `value` as figures compare: its `entries` a sorted set of `canon` ids, its `payee` a
/// `payee_key`.
fn compared(value: &Value, canon: &impl Fn(&str) -> String) -> Value {
    let mut v = value.clone();
    if let Some(Value::Array(ids)) = v.get_mut("entries") {
        let set: BTreeSet<String> = ids.iter().filter_map(Value::as_str).map(canon).collect();
        *ids = set.into_iter().map(Value::String).collect();
    }
    if let Some(Value::String(payee)) = v.get_mut("payee") {
        *payee = payee_key(payee);
    }
    v
}

/// The figure `name`: whether `got` is `expected`, and the fields that differ.
fn figure(
    name: String,
    expected: Option<Value>,
    got: Option<Value>,
    canon: &impl Fn(&str) -> String,
) -> Figure {
    let differs = match (&expected, &got) {
        (Some(e), Some(g)) => {
            let (e, g) = (compared(e, canon), compared(g, canon));
            let keys: BTreeSet<&String> = (e.as_object().into_iter().flat_map(|o| o.keys()))
                .chain(g.as_object().into_iter().flat_map(|o| o.keys()))
                .collect();
            keys.into_iter()
                .filter(|k| e.get(k.as_str()) != g.get(k.as_str()))
                .cloned()
                .collect()
        }
        _ => Vec::new(),
    };
    Figure {
        figure: name,
        matches: expected.is_some() && got.is_some() && differs.is_empty(),
        differs,
        expected,
        got,
    }
}

/// The figures of one list of the summary: each of `want`'s rows beside the row of `have` that
/// shares the most entries with it, else one with its payee, then `have`'s other rows.
fn rows(
    name: &str,
    want: Vec<Value>,
    have: Vec<Value>,
    canon: &impl Fn(&str) -> String,
) -> Vec<Figure> {
    let ids = |v: &Value| -> BTreeSet<String> {
        (compared(v, canon)
            .get("entries")
            .and_then(Value::as_array)
            .into_iter()
            .flatten())
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
    };
    let payee = |v: &Value| v.get("payee").and_then(Value::as_str).map(payee_key);
    let named = |v: &Value| {
        let p = v.get("payee").and_then(Value::as_str).unwrap_or_default();
        format!("{name}: {p}")
    };
    let mut have: Vec<Option<Value>> = have.into_iter().map(Some).collect();
    let mut out = Vec::new();
    for w in want {
        let mine = ids(&w);
        let shared = (have.iter().enumerate())
            .filter_map(|(i, h)| Some((i, ids(h.as_ref()?).intersection(&mine).count())))
            .filter(|&(_, n)| n > 0)
            .max_by_key(|&(i, n)| (n, std::cmp::Reverse(i)))
            .map(|(i, _)| i);
        let by_payee =
            || (have.iter()).position(|h| h.as_ref().is_some_and(|h| payee(h) == payee(&w)));
        let got = shared.or_else(by_payee).and_then(|i| have[i].take());
        out.push(figure(named(&w), Some(w), got, canon));
    }
    for h in have.into_iter().flatten() {
        out.push(figure(named(&h), None, Some(h), canon));
    }
    out
}

/// How many sessions ran at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct AtOnce {
    /// The pool's `Workers::max_workers`, one seat of which stays the chat's.
    pub max_workers: usize,
    /// The sessions the workers sent at once: `Workers::at_once`, within the engine's seats.
    pub sessions: usize,
}

impl AtOnce {
    /// The sessions `workers` send at once on `larch` for requests under `params`, as
    /// `Workers::run` groups them: `Workers::at_once`, a background group within the engine's
    /// seats.
    pub fn of(larch: &Larch, workers: Workers, params: &GenParams) -> AtOnce {
        AtOnce {
            max_workers: workers.max_workers,
            sessions: SeatAdmission::of(larch).group(params.class, workers.at_once()),
        }
    }
}

/// The set a report scored.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct SetId {
    /// Its folder's name.
    pub name: String,
    /// `Set::sha256`.
    pub sha256: String,
    /// Its documents.
    pub files: usize,
    /// Its answers.
    pub answers: usize,
    /// The month `summary.json` sums.
    pub month: NaiveDate,
    /// The day it sums it on.
    pub as_of: NaiveDate,
}

impl SetId {
    /// `set`'s.
    pub fn of(set: &Set) -> SetId {
        SetId {
            name: set.name.clone(),
            sha256: set.sha256.clone(),
            files: set.files.len(),
            answers: set.answers.len(),
            month: set.expected.month,
            as_of: set.expected.as_of,
        }
    }
}

/// One `larch-agent dashboard-bench` run, written before the model loads and again scored.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Report {
    /// `SCHEMA`.
    pub schema: String,
    /// The model's alias.
    pub model: String,
    /// The model's `sha256` in bench/models.toml; none for a model it does not list, whose
    /// score is no score of a listed model.
    pub model_sha256: Option<String>,
    /// The machine's name, as `--machine` gives it.
    pub machine: String,
    /// `cpu` (the CPU reference) or `gpu`.
    pub device: String,
    /// The commit checked out when the bench ran (`bench::commit`).
    pub commit: Option<String>,
    /// When the run started, UTC.
    pub started_at: String,
    /// What the person running it noted, such as why its score means nothing.
    pub note: Option<String>,
    /// The set.
    pub set: SetId,
    /// How many ran at once; none until the model loaded.
    pub at_once: Option<AtOnce>,
    /// What the run read and asked; none until it ran.
    pub run: Option<Run>,
    /// The score; none until it ran.
    pub score: Option<Score>,
}

#[cfg(test)]
mod tests;
