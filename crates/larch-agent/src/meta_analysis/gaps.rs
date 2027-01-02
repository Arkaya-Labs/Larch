//! What a paper's readings may have missed, found by code (`find`); one extra reading that asks
//! the model for only that (`prompt`, then `merge`); and what is still missing afterwards, which
//! the report lists for the person with the page to look at (`note`).
//!
//! Code finds four kinds of gap: a table that rows were read from has other rows with values that
//! no row was read from (a cut or skipped list, a row the reader overlooked); a row lacks a mean,
//! spread or count; a paper gave no rows at all though its tables use the question's words; and
//! pages were left out of the prompt to fit the context. The extra reading is a fresh session: it
//! sees the question, the pages of the gaps and the earlier rows' labels, never their values, so
//! it reads on its own rather than being challenged. Models asked again drop right answers
//! (17.5% for a 35B, "Who Flips?", arXiv 2606.16011), so nothing an earlier reading gave is
//! replaced: the extra reading may only fill an empty value or add a row, and only with values
//! whose receipts hold on their page (`extract::receipt`). Re-extracting values found missing in
//! small batches raised accuracy from 84% to 96% (GPT-4o, Research Synthesis Methods 2025), but a
//! batch pass that may re-read everything lost its specificity there, which the receipts guard
//! against. What it adds is flagged (`Problem::FoundLate`), so a person checks it.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::{LazyLock, atomic::AtomicBool},
};

use regex::Regex;
use serde::Serialize;

use super::{
    Printed, charts,
    extract::{
        Cited, Problem, Row, SpreadType, cited, interval_receipt, name, pair_rows, printed_in,
        receipt, same_reading,
    },
    run::{self, Extracted, Paper},
};
use crate::folio::{
    Doc,
    cells::{PdfCell, PdfTable},
    table::{self, Grid, Table},
};

/// One table of a paper as the gaps see it: its page, its label ("Table 2"), and its body rows,
/// each a label and its cells.
#[derive(Clone, Debug, PartialEq)]
pub struct PageTable {
    /// The page, from 1.
    pub page: u32,
    /// "Table 2", or "a table on page 7" when it has no caption.
    pub label: String,
    /// The caption's words and the headers', for matching the question.
    pub words: String,
    /// Each body row: its label (first column) and its other cells.
    pub rows: Vec<(String, Vec<String>)>,
}

static CAPTION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\btable\s+([A-Z]?\d+[a-z]?)").expect("a valid pattern"));

impl PageTable {
    /// The table `grid` on `page`, as a table reader read it.
    pub fn from_grid(page: u32, grid: &Grid) -> PageTable {
        let caption = grid.caption.join(" ");
        let label = match CAPTION.captures(&caption) {
            Some(c) => format!("Table {}", &c[1]),
            None => format!("a table on page {page}"),
        };
        let heads: Vec<&str> = (grid.header.iter().flatten())
            .map(|c| c.text.as_str())
            .collect();
        let rows = (grid.body.iter())
            .filter_map(|r| {
                let (label, cells) = r.split_first()?;
                Some((label.trim().to_owned(), cells.to_vec()))
            })
            .collect();
        PageTable {
            page,
            label,
            words: format!("{caption} {}", heads.join(" ")),
            rows,
        }
    }

    /// A table as `folio::cells` read it (Docling's, when it is installed).
    pub fn from_pdf(t: &PdfTable) -> PageTable {
        let mut table = PageTable::from_grid(t.page as u32, &t.grid);
        if !t.label.is_empty() {
            table.label = t.label.clone();
        }
        table
    }
}

/// The tables of `cells` (a paper's table cells as its prompt shows them, `run::Paper::cells`),
/// one for each page and table, each row its label and cells in their columns' places, as
/// `from_grid` gives them (column 0 is the label): a blank cell, which has no `PdfCell`, stays
/// blank, so the cells after it keep their columns (`measures` reads a column as an arm).
pub fn from_cells(cells: &[PdfCell]) -> Vec<PageTable> {
    // Each table's rows by their place: label and cells.
    type Rows = BTreeMap<usize, (String, Vec<String>)>;
    let mut by: BTreeMap<(usize, usize), Rows> = BTreeMap::new();
    for c in cells {
        let row = (by.entry((c.id.page, c.id.table)).or_default())
            .entry(c.id.row)
            .or_insert_with(|| (c.row_label.clone(), Vec::new()));
        let at = c.id.col.saturating_sub(1);
        if row.1.len() <= at {
            row.1.resize(at + 1, String::new());
        }
        row.1[at] = c.text.clone();
    }
    (by.into_iter())
        .map(|((page, table), rows)| PageTable {
            page: page as u32,
            label: format!("table {} on page {page}", table + 1),
            words: (cells.iter())
                .filter(|c| (c.id.page, c.id.table) == (page, table))
                .flat_map(|c| c.header.iter().cloned())
                .collect::<Vec<_>>()
                .join(" "),
            rows: rows.into_values().collect(),
        })
        .collect()
}

/// A paper's tables for its gaps: the cells its prompt shows when it was read with its tables,
/// else Larch's own reader's (`read_tables`).
pub fn tables_of(paper: &Paper, pdf: &Path, stop: &AtomicBool) -> Vec<PageTable> {
    match paper.cells.is_empty() {
        false => from_cells(&paper.cells),
        true => read_tables(pdf, &paper.doc, stop),
    }
}

/// The tables on the pages of `pdf` whose text names a table, by Larch's own reader (poppler's
/// word boxes, else Vision on a Mac), which is light enough to run beside a loaded model, unlike
/// Docling (3.7 GB at its peak, Mac, 29 Dec). A page it cannot read is skipped: the gaps it would
/// show are then not found, which the report's other gaps do not depend on.
pub fn read_tables(pdf: &Path, doc: &Doc, stop: &AtomicBool) -> Vec<PageTable> {
    if !table::available() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (i, page) in doc.pages.iter().enumerate() {
        let text = doc.text.get(page.start..page.end).unwrap_or("");
        if !CAPTION.is_match(text) {
            continue;
        }
        let Ok(words) = table::words(pdf, i, stop) else {
            continue;
        };
        for region in table::regions(&words) {
            if let Table::Rows(grid) = table::table(&region) {
                out.push(PageTable::from_grid(i as u32 + 1, &grid));
            }
        }
    }
    out
}

/// What the readings of a paper may have missed.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "gap", rename_all = "snake_case")]
pub enum Gap {
    /// A table that `read` of its rows were read from has these other rows with values.
    TableRows {
        /// The page, from 1.
        page: u32,
        /// "Table 2".
        table: String,
        /// The labels of its rows no row was read from.
        unread: Vec<String>,
        /// How many of its rows were read.
        read: usize,
    },
    /// Row `row` (from 0) lacks these values; `pages` are the pages its other values are on.
    Values {
        /// The row, from 0.
        row: usize,
        /// Its label for the person ("Kelpak vs control, yield, site A").
        label: String,
        /// The empty fields.
        fields: Vec<&'static str>,
        /// The pages its other values cite.
        pages: Vec<u32>,
    },
    /// The paper gave no rows; `pages` print tables or text with the question's words.
    NoRows {
        /// The pages to look at, from 1.
        pages: Vec<u32>,
    },
    /// These pages were left out of the prompt to fit the context.
    LeftOut {
        /// The pages, from 1.
        pages: Vec<u32>,
    },
}

/// Row labels that are a table's statistics, not a treatment or an outcome.
static STATS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^\s*(lsd|l\.s\.d|hsd|se|sem|s\.e|s\.e\.m|sd|s\.d|cv|c\.v|mean|means|average|grand mean|f|f[- ]?value|f[- ]?test|p|p[- ]?value|sig|significance|df|anova|ns|n\.s|r2|r²|interaction|source of variation)\b",
    )
    .expect("a valid pattern")
});

/// Words of four letters or more, lower case, that are not common words: what a table must share
/// with the question to hold its rows.
fn words(text: &str) -> BTreeSet<String> {
    const COMMON: [&str; 24] = [
        "with",
        "without",
        "from",
        "that",
        "this",
        "each",
        "give",
        "paper",
        "reports",
        "report",
        "such",
        "only",
        "row",
        "rows",
        "their",
        "they",
        "control",
        "treatment",
        "treatments",
        "given",
        "versus",
        "other",
        "than",
        "which",
    ];
    static WORD: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[a-z]{4,}").expect("a valid pattern"));
    let text = text.to_lowercase();
    (WORD.find_iter(&text))
        .map(|m| m.as_str().to_owned())
        .filter(|w| !COMMON.contains(&w.as_str()))
        .collect()
}

/// Lower-case words of two letters or digits or more, with a letter, in `text`: what an unread table row's label must share
/// with the question or with the rows read, to count as a row the readings may have missed. A
/// table that holds both baseline traits and outcomes then does not list "Age" or "BMI" for an
/// outcome the readings took from it, while a field trial's "Sg L MH" shares "mh" with "Hp H MH".
fn label_words(text: &str) -> BTreeSet<String> {
    static WORD: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[a-z0-9]{2,}").expect("a valid pattern"));
    let text = text.to_lowercase();
    (WORD.find_iter(&text))
        .map(|m| m.as_str().to_owned())
        .filter(|w| w.chars().any(|c| c.is_ascii_lowercase()))
        .filter(|w| !["of", "in", "the", "and", "at", "to", "or", "on", "vs"].contains(&w.as_str()))
        .collect()
}

/// The numbers a cell prints.
fn has_number(text: &str) -> bool {
    text.chars().any(|c| c.is_ascii_digit())
}

/// The means `rows` cite from `page`.
fn means_on(rows: &[Row], page: u32) -> Vec<Printed> {
    (rows.iter())
        .flat_map(|r| [r.treatment_mean.as_ref(), r.control_mean.as_ref()])
        .flatten()
        .filter(|c| c.page == page)
        .filter_map(|c| Printed::parse(&c.value.trim().replace('\u{2212}', "-")))
        .collect()
}

/// The fields a row needs for pooling that it leaves empty, spreads too when the row says the
/// paper prints none: m18 said "none" for rows whose SDs were printed on the pages it read
/// (PMC1574360, PMC3003523, PMC3195393; Mac, 30 Dec), so its word is not taken for it.
fn empty(row: &Row) -> Vec<&'static str> {
    (cited(row).into_iter())
        .filter(|(f, c)| c.is_none() && *f != "p_value")
        .map(|(f, _)| f)
        .collect()
}

/// Whether `label` reads as a table row's label, not a sentence that a table reader took for a
/// row ("higher body mass index and among people above 40 y of age", PMC1574360; Mac, 30 Dec).
fn row_label(label: &str) -> bool {
    !label.is_empty() && label.split_whitespace().count() <= 8
}

/// The pages a row's values cite.
fn pages_of(row: &Row) -> Vec<u32> {
    let set: BTreeSet<u32> = (cited(row).into_iter())
        .filter_map(|(_, c)| c.map(|c| c.page))
        .collect();
    set.into_iter().collect()
}

/// A row's label for a person and for the extra reading: treatment vs control, outcome, place.
pub fn label(row: &Row) -> String {
    let mut out = format!("{} vs {}, {}", row.treatment, row.control, row.outcome);
    for part in [&row.site, &row.year].into_iter().flatten() {
        out.push_str(", ");
        out.push_str(part);
    }
    out
}

/// The pages a prompt left out to fit (`run::pages_text` writes a note in their place).
pub fn left_out(prompt: &str) -> Vec<u32> {
    static LEFT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?m)^\[Page (\d+)\]\n\(Left out to fit").expect("a valid pattern")
    });
    (LEFT.captures_iter(prompt))
        .filter_map(|c| c[1].parse().ok())
        .collect()
}

/// What `rows` (a paper's final rows) may have missed, given the paper's `tables`, its question
/// and the pages its prompt left out. A table counts only once a row was read from it, or, for a
/// paper with no rows, when its caption or headers share a word with the question; an unread row
/// of it counts when its label shares a word with the question or the rows (`label_words`), or
/// when at least half the table's rows were read.
pub fn find(question: &str, tables: &[PageTable], rows: &[Row], left: &[u32]) -> Vec<Gap> {
    let mut out = Vec::new();
    let mut known = label_words(question);
    for r in rows {
        known.extend(label_words(&format!(
            "{} {} {}",
            r.treatment, r.control, r.outcome
        )));
    }
    for t in tables {
        let means = means_on(rows, t.page);
        if means.is_empty() {
            continue;
        }
        let (mut read, mut unread, mut other) = (0, Vec::new(), Vec::new());
        for (label, cells) in &t.rows {
            if !row_label(label) || STATS.is_match(label) || !cells.iter().any(|c| has_number(c)) {
                continue;
            }
            match means
                .iter()
                .any(|&m| cells.iter().any(|c| printed_in(m, c)))
            {
                true => read += 1,
                false if !label_words(label).is_disjoint(&known) => unread.push(label.clone()),
                false => other.push(label.clone()),
            }
        }
        // Most rows read: the table's rows are the arms ("T1" to "T8"), so every one counts.
        if 2 * read >= read + unread.len() + other.len() {
            unread.extend(other);
        }
        // A label printed on several rows ("% MCID" under each outcome) is asked for once.
        let mut seen = BTreeSet::new();
        unread.retain(|l| seen.insert(l.clone()));
        if read > 0 && !unread.is_empty() {
            out.push(Gap::TableRows {
                page: t.page,
                table: t.label.clone(),
                unread,
                read,
            });
        }
    }
    for (i, row) in rows.iter().enumerate() {
        let fields = empty(row);
        if !fields.is_empty() {
            out.push(Gap::Values {
                row: i,
                label: label(row),
                fields,
                pages: pages_of(row),
            });
        }
    }
    if rows.is_empty() {
        let asked = words(question);
        let pages: BTreeSet<u32> = (tables.iter())
            .filter(|t| !words(&t.words).is_disjoint(&asked))
            .map(|t| t.page)
            .collect();
        out.push(Gap::NoRows {
            pages: pages.into_iter().collect(),
        });
    }
    if !left.is_empty() {
        out.push(Gap::LeftOut {
            pages: left.to_vec(),
        });
    }
    out
}

/// Whether the extra reading has something to look for: any gap but pages left out alone, which
/// it reads only beside another gap (a paper too long to fit is not read again for its length).
pub fn worth_reading(gaps: &[Gap]) -> bool {
    gaps.iter().any(|g| !matches!(g, Gap::LeftOut { .. }))
}

/// One gap as a line of the extra reading's prompt.
fn ask(gap: &Gap) -> String {
    match gap {
        Gap::TableRows {
            page,
            table,
            unread,
            ..
        } => format!(
            "- {table} (page {page}): no row was read for its rows {}. Give a row for each of \
             them that is a comparison the question asks for.",
            quoted(unread)
        ),
        Gap::Values {
            label,
            fields,
            pages,
            ..
        } => format!(
            "- The row \"{label}\" (page {}) has no {}. If the paper prints them, give this row \
             again, whole, with them.",
            list(pages),
            fields.join(", ")
        ),
        Gap::NoRows { pages } if pages.is_empty() => {
            "- No rows were read from this paper. Give every row the question asks for.".into()
        }
        Gap::NoRows { pages } => format!(
            "- No rows were read from this paper. Look at page {} first, and give every row the \
             question asks for.",
            list(pages)
        ),
        Gap::LeftOut { pages } => format!(
            "- Page {} were not read before. Give any row the question asks for from them.",
            list(pages)
        ),
    }
}

fn quoted(labels: &[String]) -> String {
    let all: Vec<String> = labels.iter().map(|l| format!("\"{l}\"")).collect();
    all.join(", ")
}

fn list(pages: &[u32]) -> String {
    let all: Vec<String> = pages.iter().map(u32::to_string).collect();
    all.join(", ")
}

/// The pages the extra reading shows, most needed first: the gaps' own pages, then pages that
/// describe the design (where replicates are) when a count is missing, then the first page.
fn pages_for(doc: &Doc, gaps: &[Gap]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut add = |p: u32| {
        if p >= 1 && p as usize <= doc.pages.len() && !out.contains(&p) {
            out.push(p);
        }
    };
    let counts = gaps.iter().any(|g| match g {
        Gap::Values { fields, .. } => fields.iter().any(|f| f.ends_with("_n")),
        _ => false,
    });
    for g in gaps {
        match g {
            Gap::TableRows { page, .. } => add(*page),
            Gap::Values { pages, .. } | Gap::NoRows { pages } | Gap::LeftOut { pages } => {
                pages.iter().for_each(|p| add(*p))
            }
        }
    }
    if gaps.iter().any(|g| matches!(g, Gap::NoRows { .. })) {
        // No page to start from: pages with chart lines (`charts`) first, since a paper with no
        // rows may print its values only in a chart, then every page, in order, as far as they fit.
        for (i, page) in doc.pages.iter().enumerate() {
            let text = doc.text.get(page.start..page.end).unwrap_or("");
            if charts::without_charts(text).len() != text.len() {
                add(i as u32 + 1);
            }
        }
        (1..=doc.pages.len() as u32).for_each(&mut add);
    }
    if counts {
        for (i, page) in doc.pages.iter().enumerate() {
            if run::design(doc.text.get(page.start..page.end).unwrap_or("")) {
                add(i as u32 + 1);
            }
        }
    }
    add(1);
    out
}

/// What heads the gaps in the extra reading's prompt.
const GAPS_HEAD: &str = "Earlier readings of this paper gave the rows the question asks for, \
but code found what they may have missed:";

/// What follows the gaps: the extra reading gives only what was missing, and never a value the
/// paper does not print.
const GAPS_TAIL: &str = "Answer with a JSON list of only these rows: each missed row the \
question asks for, and each named row again with its missing values. Leave out rows the question \
does not ask for, and rows the list above does not name. Use null for a value the paper does not \
print; never compute or guess one. Answer [] if the paper prints none of them.";

/// Whether the extra reading is told that a group size printed once is each outcome's n
/// (`TRIAL_COUNTS`), with `LARCH_META_GAP_N=1`. Off until a 35B run on the development papers
/// shows it fills counts without wrong ones: on dev the model saw "12 soy / 16 placebo" and
/// "251 intervention, 246 control" and still answered null, because no outcome table repeats them.
pub fn trial_counts() -> bool {
    std::env::var("LARCH_META_GAP_N").is_ok_and(|v| v == "1")
}

/// What the extra reading is told of counts with `trial_counts`.
const TRIAL_COUNTS: &str = "An arm's n printed once for the whole paper, such as \"four \
replicates per treatment\" in the methods or \"12 soy, 16 placebo\" in the results, is that arm's \
n for every outcome, unless a table or the text gives another n for that outcome. When the paper \
prints several counts for an arm, take, in this order: the n analysed for that outcome; the n that \
completed the trial; the n randomised, only if the paper says it analysed everyone randomised. \
Never take a baseline table's n when the paper reports dropouts. Quote where the count is printed, \
and say in the note which count it is. A total for several arms together is not an arm's n: leave \
it null.";

/// The extra reading's user turn for `paper` and its `gaps`, within `tokens` as `count` counts
/// them: the question, the pages the gaps need (`pages_for`, as many as fit, in page order), and
/// the gaps. `None` when no page fits.
pub fn prompt(
    paper: &Paper,
    gaps: &[Gap],
    tokens: u32,
    count: &dyn Fn(&str) -> usize,
) -> Option<String> {
    let doc = &paper.doc;
    let counts = match trial_counts() {
        true => format!(" {TRIAL_COUNTS}"),
        false => String::new(),
    };
    let head = format!(
        "Question: {}\n\n{}{GAPS_HEAD}\n{}\n\n{GAPS_TAIL}{counts}\n\n",
        paper.question.trim(),
        paper
            .rules
            .as_ref()
            .map(super::protocol::Rules::block)
            .unwrap_or_default(),
        gaps.iter().map(ask).collect::<Vec<_>>().join("\n")
    );
    let page = |p: u32| {
        let pg = &doc.pages[p as usize - 1];
        format!(
            "[Page {p}]\n{}\n\n",
            doc.text.get(pg.start..pg.end).unwrap_or("").trim()
        )
    };
    let mut kept: BTreeMap<u32, String> = BTreeMap::new();
    let mut used = count(&head);
    for p in pages_for(doc, gaps) {
        let text = page(p);
        let n = count(&text);
        if used + n <= tokens as usize {
            used += n;
            kept.insert(p, text);
        }
    }
    if kept.is_empty() {
        return None;
    }
    Some(format!("{head}{}", kept.into_values().collect::<String>()))
}

/// Keeps of `c`, the `field` of a row whose spreads are `spread`, only a value whose receipt holds
/// or is on its page; a confidence interval's two ends are each checked (`interval_receipt`).
fn checked(c: Option<Cited>, field: &str, spread: SpreadType, paper: &Paper) -> Option<Cited> {
    let (doc, cc) = (&paper.doc, &paper.cannot_check[..]);
    c.filter(|c| match field {
        "treatment_spread" | "control_spread" if spread == SpreadType::Ci => {
            interval_receipt(c, doc, cc).passes()
        }
        _ => receipt(c, doc, cc).passes(),
    })
}

/// `extra`'s rows merged into `rows` (with their `problems`): a value an earlier row left empty is
/// filled from the extra row read for the same comparison (`pair_rows`), and an extra row no
/// earlier row reads is added, each only with values whose receipts pass (`checked`) and flagged
/// (`Problem::FoundLate`). No earlier value changes; one the extra reading gave otherwise is
/// flagged (`Problem::ReadingsDiffer`). Returns how many values were filled and rows added.
pub fn merge(
    paper: &Paper,
    rows: &mut Vec<Row>,
    problems: &mut Vec<Vec<Problem>>,
    extra: &[Row],
) -> (usize, usize) {
    let pairs = pair_rows(extra, rows);
    let (mut filled, mut added) = (0, 0);
    for (row, pair) in extra.iter().zip(pairs) {
        let mut row = row.clone();
        let spread = row.spread_type;
        for (field, slot) in fields_mut(&mut row) {
            *slot = checked(slot.take(), field, spread, paper);
        }
        match pair {
            Some(i) => {
                let old = &mut rows[i];
                let before = old.clone();
                let mut late = Vec::new();
                // Spreads are read with the kind that names them: a row with none takes the extra
                // reading's kind with its spreads, and a row with one keeps it and takes no spread
                // of another kind.
                let has_spread = old.treatment_spread.is_some() || old.control_spread.is_some();
                let new_spread = row.treatment_spread.is_some() || row.control_spread.is_some();
                if new_spread && !has_spread {
                    old.spread_type = row.spread_type;
                } else if new_spread && old.spread_type != row.spread_type {
                    late.push(Problem::ReadingsDiffer {
                        field: "spread_type",
                        other: format!("{} (extra reading)", name(row.spread_type)),
                    });
                    row.treatment_spread = None;
                    row.control_spread = None;
                }
                for ((field, slot), new) in fields_mut(old).into_iter().zip(slots(&mut row)) {
                    match (slot.as_ref(), new.as_ref()) {
                        (None, Some(_)) => {
                            *slot = new.take();
                            late.push(Problem::FoundLate { field: Some(field) });
                            filled += 1;
                        }
                        (Some(a), Some(b)) if !same_reading(field, Some(a), Some(b)) => {
                            late.push(Problem::ReadingsDiffer {
                                field,
                                other: format!("\"{}\" (extra reading)", b.value),
                            })
                        }
                        _ => {}
                    }
                }
                if *old != before {
                    problems[i] = run::checks(paper, old);
                }
                problems[i].extend(late);
            }
            None => {
                let means = row.treatment_mean.is_some() && row.control_mean.is_some();
                if means {
                    let mut ps = run::checks(paper, &row);
                    ps.push(Problem::FoundLate { field: None });
                    rows.push(row);
                    problems.push(ps);
                    added += 1;
                }
            }
        }
    }
    (filled, added)
}

/// A row's seven cited values, in `extract::cited`'s order, to change.
fn slots(row: &mut Row) -> [&mut Option<Cited>; 7] {
    [
        &mut row.treatment_mean,
        &mut row.treatment_spread,
        &mut row.treatment_n,
        &mut row.control_mean,
        &mut row.control_spread,
        &mut row.control_n,
        &mut row.p_value,
    ]
}

/// `slots` with each field's name.
fn fields_mut(row: &mut Row) -> Vec<(&'static str, &mut Option<Cited>)> {
    const NAMES: [&str; 7] = [
        "treatment_mean",
        "treatment_spread",
        "treatment_n",
        "control_mean",
        "control_spread",
        "control_n",
        "p_value",
    ];
    NAMES.into_iter().zip(slots(row)).collect()
}

/// A gap that is still open, as the report lists it for the person: what to look for and where.
pub fn note(gap: &Gap) -> String {
    match gap {
        Gap::TableRows {
            page,
            table,
            unread,
            read,
        } => format!(
            "{table}, page {page}: {read} of its rows were read; no row was read for {}. Check \
             whether the question asks for them.",
            quoted(unread)
        ),
        Gap::Values {
            label,
            fields,
            pages,
            ..
        } => format!(
            "\"{label}\": no {} found (its other values are on page {}).",
            fields.join(", "),
            list(pages)
        ),
        Gap::NoRows { pages } if pages.is_empty() => {
            "No rows found. The values may be only in a figure; check the paper.".into()
        }
        Gap::NoRows { pages } => format!(
            "No rows found. Page {} has tables with the question's words; the values may also \
             be only in a figure.",
            list(pages)
        ),
        Gap::LeftOut { pages } => format!(
            "Page {} were left out to fit the model's context and were not read.",
            list(pages)
        ),
    }
}

/// What the extra reading of `paper` needs: its gaps given its `tables` and final `rows`, with the
/// pages its prompt of `tokens` leaves out (`run::prompt`), and the extra reading's user turn when
/// they are worth a reading (`worth_reading`) and a page of them fits.
pub fn plan(
    paper: &Paper,
    tables: &[PageTable],
    rows: &[Row],
    tokens: u32,
    count: &dyn Fn(&str) -> usize,
) -> (Vec<Gap>, Option<String>) {
    let left = left_out(&run::prompt(paper, tokens, count).0);
    let gaps = find(&paper.question, tables, rows, &left);
    let text = match worth_reading(&gaps) {
        true => prompt(paper, &gaps, tokens, count),
        false => None,
    };
    (gaps, text)
}

/// The pages a prompt shows.
fn shown(prompt: &str) -> BTreeSet<u32> {
    static PAGE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?m)^\[Page (\d+)\]\n").expect("a valid pattern"));
    let left: BTreeSet<u32> = left_out(prompt).into_iter().collect();
    (PAGE.captures_iter(prompt))
        .filter_map(|c| c[1].parse().ok())
        .filter(|p| !left.contains(p))
        .collect()
}

/// `x` (a paper's readings as one) after its extra reading, if one ran: `extra` is its prompt and
/// what it read. Its rows are merged in (`merge`), its error is kept, and `x.missing` becomes what
/// is still open: the gaps code finds in the final rows, with the pages `gaps` had left out and
/// the extra reading did not show.
pub fn finish(
    paper: &Paper,
    x: &mut Extracted,
    tables: &[PageTable],
    gaps: &[Gap],
    extra: Option<(&str, &Extracted)>,
) {
    let mut read = BTreeSet::new();
    if let Some((text, e)) = extra {
        merge(paper, &mut x.rows, &mut x.problems, &e.rows);
        if let Some(why) = &e.error {
            let why = format!("extra reading: {why}");
            x.error = Some(match x.error.take() {
                Some(old) => format!("{old}; {why}"),
                None => why,
            });
        }
        x.prompt_tokens += e.prompt_tokens;
        x.generated_tokens += e.generated_tokens;
        read = shown(text);
    }
    let left: Vec<u32> = (gaps.iter())
        .flat_map(|g| match g {
            Gap::LeftOut { pages } => pages.clone(),
            _ => Vec::new(),
        })
        .filter(|p| !read.contains(p))
        .collect();
    x.missing = find(&paper.question, tables, &x.rows, &left);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folio::{Rep, source};

    fn paper(pages: &[&str]) -> Paper {
        Paper {
            doc: source::doc(0, "trial.pdf", "00", Rep::Pdf, pages.join("\u{c}")),
            cannot_check: Vec::new(),
            question: "Kelpak (K1, K2) vs untreated control: grain yield of wheat".into(),
            cells: Vec::new(),
            tables_note: None,
            charts_note: None,
            charts: None,
            tables: Vec::new(),
            rules: None,
        }
    }

    fn c(value: &str, page: u32, quote: &str) -> Option<Cited> {
        Some(Cited {
            value: value.into(),
            page,
            quote: quote.into(),
        })
    }

    fn row(treatment: &str, t: &str, quote: &str) -> Row {
        Row {
            treatment: treatment.into(),
            control: "C".into(),
            outcome: "grain yield".into(),
            site: None,
            year: None,
            unit: Some("t/ha".into()),
            time_point: None,
            measure: None,
            spread_type: SpreadType::Sd,
            treatment_mean: c(t, 2, quote),
            treatment_spread: None,
            treatment_n: c("4", 1, "four replicates"),
            control_mean: c("5.10", 2, "C 5.10"),
            control_spread: None,
            control_n: c("4", 1, "four replicates"),
            p_value: None,
            note: None,
        }
    }

    fn table() -> PageTable {
        let r = |l: &str, v: &str| (l.to_owned(), vec![v.to_owned()]);
        PageTable {
            page: 2,
            label: "Table 2".into(),
            words: "Table 2. Grain yield of wheat (t/ha)".into(),
            rows: vec![
                r("C", "5.10 ± 0.20"),
                r("K1", "5.40 ± 0.31"),
                r("K2", "5.62 ± 0.28"),
                r("LSD 0.05", "0.41"),
                r("Soil pH", "6.8"),
                r("Plant height", "71"),
            ],
        }
    }

    #[test]
    fn cells_keep_their_columns_past_a_blank_one() {
        use crate::folio::cells::{CellId, Second};
        let cell = |row: usize, col: usize, text: &str| PdfCell {
            id: CellId {
                page: 4,
                table: 0,
                row,
                col,
            },
            row_label: format!("r{row}"),
            header: Vec::new(),
            text: text.into(),
            second: Second::Unread,
        };
        // Row 1 has no cell in column 1.
        let t = from_cells(&[cell(0, 1, "38.9"), cell(0, 2, "31.5"), cell(1, 2, "1.7")]);
        assert_eq!(t.len(), 1);
        assert_eq!(
            t[0].rows,
            [
                ("r0".to_owned(), vec!["38.9".to_owned(), "31.5".to_owned()]),
                ("r1".to_owned(), vec![String::new(), "1.7".to_owned()]),
            ]
        );
    }

    #[test]
    fn a_table_row_no_row_was_read_from_is_a_gap_but_its_statistics_are_not() {
        let rows = vec![row("K1", "5.40", "K1 5.40")];
        let gaps = find(
            "Kelpak (K2) vs untreated: grain yield",
            &[table()],
            &rows,
            &[],
        );
        // Two of five rows read: "K2" counts (the question names it), the soil and height do not.
        assert_eq!(
            gaps[0],
            Gap::TableRows {
                page: 2,
                table: "Table 2".into(),
                unread: vec!["K2".into()],
                read: 2,
            }
        );
        // The spreads are empty though the row names SD.
        assert!(matches!(&gaps[1], Gap::Values { fields, .. }
            if fields == &["treatment_spread", "control_spread"]));
        assert_eq!(gaps.len(), 2);
    }

    #[test]
    fn empty_spreads_count_though_the_row_says_none_and_sentences_are_no_rows() {
        let mut r = row("K1", "5.40", "K1 5.40");
        r.spread_type = SpreadType::None;
        let mut t = table();
        t.rows.push(("K2".into(), vec!["5.62".into()]));
        t.rows.push((
            "higher body mass index and among people above 40 y of age".into(),
            vec!["40".into()],
        ));
        let gaps = find("Kelpak (K2) vs untreated: grain yield", &[t], &[r], &[]);
        assert!(matches!(&gaps[0], Gap::TableRows { unread, .. } if unread == &["K2"]));
        assert!(matches!(&gaps[1], Gap::Values { fields, .. }
            if fields == &["treatment_spread", "control_spread"]));
    }

    #[test]
    fn when_most_rows_were_read_every_other_row_counts() {
        let mut t = table();
        t.rows.truncate(3);
        t.rows.push(("T9".into(), vec!["5.90".into()]));
        let rows = vec![row("K1", "5.40", "K1 5.40")];
        // C and K1 read of C, K1, K2, T9: half, so the coded rows count without a shared word.
        assert!(matches!(&find("q", &[t], &rows, &[])[0],
            Gap::TableRows { unread, .. } if unread == &["K2", "T9"]));
    }

    #[test]
    fn a_table_no_row_was_read_from_is_no_gap_unless_the_paper_has_no_rows() {
        let mut other = table();
        other.page = 5;
        other.words = "Table 5. Soil properties".into();
        let rows = vec![row("K1", "5.40", "K1 5.40")];
        assert!(
            !find("q", &[other.clone()], &rows, &[])
                .iter()
                .any(|g| matches!(g, Gap::TableRows { .. }))
        );
        let question = "Kelpak vs untreated control: grain yield of wheat";
        assert_eq!(
            find(question, &[table(), other], &[], &[3]),
            vec![
                Gap::NoRows { pages: vec![2] },
                Gap::LeftOut { pages: vec![3] }
            ]
        );
    }

    #[test]
    fn pages_left_out_alone_are_not_read_again() {
        assert!(!worth_reading(&[Gap::LeftOut { pages: vec![4] }]));
        assert!(worth_reading(&[Gap::NoRows { pages: vec![] }]));
    }

    #[test]
    fn the_prompt_asks_for_the_gaps_on_their_pages_and_shows_no_earlier_value() {
        let p = paper(&[
            "Methods. Four replicates in blocks.",
            "Table 2. Grain yield\nC 5.10 ± 0.20\nK1 5.40 ± 0.31\nK2 5.62 ± 0.28",
            "Discussion.",
        ]);
        let rows = vec![row("K1", "5.40", "K1 5.40")];
        let gaps = find(&p.question, &[table()], &rows, &[]);
        let text = prompt(&p, &gaps, 10_000, &|s: &str| s.len() / 4).unwrap();
        assert!(text.contains("no row was read for its rows \"K2\""));
        assert!(text.contains("has no treatment_spread, control_spread"));
        assert!(text.contains("[Page 2]") && text.contains("[Page 1]"));
        assert!(!text.contains("[Page 3]"));
        let before = text.split("[Page 1]").next().unwrap();
        assert!(!before.contains("5.40"), "the gaps show no earlier value");
        // Too small a budget for any page.
        assert_eq!(prompt(&p, &gaps, 10, &|s: &str| s.len()), None);
    }

    #[test]
    fn the_extra_reading_fills_empty_values_and_adds_rows_only_with_values_on_their_page() {
        let p = paper(&[
            "Methods. Four replicates in blocks.",
            "Table 2. Grain yield\nC 5.10 ± 0.20\nK1 5.40 ± 0.31\nK2 5.62 ± 0.28",
        ]);
        let mut rows = vec![row("K1", "5.40", "K1 5.40")];
        let mut problems = vec![run::checks(&p, &rows[0])];
        let mut again = row("K1", "5.62", "K2 5.62 ± 0.28");
        again.treatment_spread = c("0.31", 2, "5.40 ± 0.31");
        again.control_spread = c("0.99", 2, "C 5.10 ± 0.99");
        let mut k2 = row("K2", "5.62", "K2 5.62 ± 0.28");
        k2.treatment_spread = c("0.28", 2, "K2 5.62 ± 0.28");
        let mut made_up = row("K3", "6.00", "K3 6.00");
        made_up.control_mean = c("5.10", 2, "C 5.10");
        let (filled, added) = merge(&p, &mut rows, &mut problems, &[again, k2, made_up]);
        // K1's SD is filled; the control's 0.99 is not on its page; its mean stays 5.40, and the
        // other mean the extra reading gave is flagged.
        assert_eq!((filled, added), (1, 1));
        assert_eq!(rows[0].treatment_spread.as_ref().unwrap().value, "0.31");
        assert_eq!(rows[0].control_spread, None);
        assert_eq!(rows[0].treatment_mean.as_ref().unwrap().value, "5.40");
        assert!(problems[0].contains(&Problem::FoundLate {
            field: Some("treatment_spread")
        }));
        assert!(problems[0].iter().any(|p| matches!(
            p,
            Problem::ReadingsDiffer {
                field: "treatment_mean",
                ..
            }
        )));
        // K2 is added and flagged; K3's mean is printed nowhere, so it is not.
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].treatment, "K2");
        assert!(problems[1].contains(&Problem::FoundLate { field: None }));
    }

    /// A row the readings missed, for another dose or year of a comparison they read, is added:
    /// it does not take the place of the comparison read, whose values it would flag as read
    /// otherwise and whose empty values it would fill with another dose's.
    #[test]
    fn a_missed_dose_or_year_is_added_beside_the_row_read() {
        let p = paper(&[
            "Methods. Four replicates in blocks.",
            "Table 2. Grain yield\nC 5.10 ± 0.20\nKelpak 2 L/ha 5.40 ± 0.31\n\
             Kelpak 4 L/ha 5.62 ± 0.28\n2013: C 4.90, Kelpak 2 L/ha 5.20 ± 0.25",
        ]);
        let read = row("Kelpak 2 L/ha", "5.40", "Kelpak 2 L/ha 5.40");
        let mut dose = row("Kelpak 4 L/ha", "5.62", "Kelpak 4 L/ha 5.62 ± 0.28");
        dose.treatment_spread = c("0.28", 2, "Kelpak 4 L/ha 5.62 ± 0.28");
        let mut year = row("Kelpak 2 L/ha", "5.20", "Kelpak 2 L/ha 5.20 ± 0.25");
        year.control_mean = c("4.90", 2, "2013: C 4.90");
        let read_2012 = Row {
            year: Some("2012".into()),
            ..read.clone()
        };
        let year = Row {
            year: Some("2013".into()),
            ..year
        };
        for (old, extra) in [(read.clone(), dose), (read_2012, year)] {
            let mut rows = vec![old.clone()];
            let mut problems = vec![run::checks(&p, &rows[0])];
            let before = problems[0].clone();
            let (filled, added) = merge(&p, &mut rows, &mut problems, std::slice::from_ref(&extra));
            assert_eq!((filled, added), (0, 1), "{}", label(&extra));
            assert_eq!(rows[0], old);
            assert_eq!(problems[0], before);
            assert_eq!(rows[1], extra);
        }
    }

    #[test]
    fn spreads_found_late_come_with_their_kind_and_intervals_have_both_ends_printed() {
        let p = paper(&[
            "Methods. Four replicates in blocks.",
            "Table 2. Grain yield, mean (95% CI)\nC 5.10 (4.80\u{2013}5.40)\nK1 5.40 (5.02\u{2013}5.78)",
        ]);
        // The earlier row printed no spread and said so; the extra reading gives the intervals.
        let mut old = row("K1", "5.40", "K1 5.40");
        old.spread_type = SpreadType::None;
        let mut rows = vec![old];
        let mut problems = vec![run::checks(&p, &rows[0])];
        let mut again = row("K1", "5.40", "K1 5.40");
        again.spread_type = SpreadType::Ci;
        again.treatment_spread = c("5.02\u{2013}5.78", 2, "K1 5.40 (5.02\u{2013}5.78)");
        again.control_spread = c("4.80\u{2013}5.41", 2, "C 5.10 (4.80\u{2013}5.40)");
        let (filled, _) = merge(&p, &mut rows, &mut problems, &[again.clone()]);
        assert_eq!(filled, 1);
        assert_eq!(rows[0].spread_type, SpreadType::Ci);
        assert!(rows[0].treatment_spread.is_some());
        // One end of the control's interval is not printed, so it is not taken.
        assert_eq!(rows[0].control_spread, None);
        // A row whose spreads are SDs takes no interval as its spread.
        let mut sd = row("K1", "5.40", "K1 5.40");
        sd.control_spread = c("0.30", 2, "C 5.10");
        let mut rows = vec![sd];
        let mut problems = vec![run::checks(&p, &rows[0])];
        assert_eq!(merge(&p, &mut rows, &mut problems, &[again]).0, 0);
        assert_eq!(
            (rows[0].spread_type, rows[0].treatment_spread.as_ref()),
            (SpreadType::Sd, None)
        );
        assert!(problems[0].iter().any(|x| matches!(
            x,
            Problem::ReadingsDiffer {
                field: "spread_type",
                ..
            }
        )));
    }

    /// Off by default, so the extra reading's prompt is as measured.
    #[test]
    fn the_count_rule_is_asked_only_with_its_switch() {
        if trial_counts() {
            return;
        }
        let p = paper(&["Methods. 12 soy and 16 placebo completed.", "Table 2"]);
        let gaps = [Gap::Values {
            row: 0,
            label: "soy vs placebo".into(),
            fields: vec!["treatment_n"],
            pages: vec![2],
        }];
        let text = prompt(&p, &gaps, 100_000, &|t: &str| t.len() / 4).unwrap();
        assert!(!text.contains("printed once for the whole paper"));
    }

    #[test]
    fn a_paper_with_no_rows_reads_its_chart_pages_first() {
        let p = paper(&[
            "Intro",
            "Methods: three replications",
            "[p3.c0.0 chart] Values below were READ FROM A CHART (picture on page 3), not printed.\n\
             [p3.c0.0.m0] 2016 | C: 248.3 ± 1.9\nFigure 1. Seed yield",
            "Discussion",
        ]);
        let gaps = [Gap::NoRows { pages: Vec::new() }];
        assert_eq!(pages_for(&p.doc, &gaps), vec![3, 1, 2, 4]);
    }

    #[test]
    fn a_prompt_names_the_pages_it_left_out() {
        let text = "[Page 1]\nIntro\n\n[Page 2]\n(Left out to fit: this page has few result \
                    numbers.)\n\n[Page 3]\nTable 1";
        assert_eq!(left_out(text), vec![2]);
    }

    #[test]
    fn an_open_gap_tells_the_person_where_to_look() {
        let g = Gap::TableRows {
            page: 4,
            table: "Table 1".into(),
            unread: vec!["Sg L MH".into()],
            read: 16,
        };
        assert_eq!(
            note(&g),
            "Table 1, page 4: 16 of its rows were read; no row was read for \"Sg L MH\". Check \
             whether the question asks for them."
        );
    }
}
