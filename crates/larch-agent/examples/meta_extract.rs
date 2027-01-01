//! Runs the meta-analysis extraction (`meta_analysis::run`) on a development set and scores a
//! model's rows twice against values people extracted: with the checks off (the first answers,
//! shown with no flags) and on (after one feedback round, with what still fails flagged). It also
//! counts which of the first answers' real errors the checks caught, so the dev set shows where
//! a model's errors are and whether the checks see them.
//!
//! With `--text clean` each paper is read from the publisher's own text instead of its PDF (a
//! text file whose form feeds split it into parts), so a value that is right from the clean text
//! and wrong from the PDF is pinned on the PDF reading. For a part whose gold compares log
//! ratios, the run also pools every row the model gave and every gold row (REML, as metafor's
//! default), so a reader sees how far the errors move the pooled result.
//!
//! The set is a JSON-lines manifest kept out of the repository, because its papers and values
//! are other people's. Each line is {"paper", "pdf", "clean", "question", "gold": [row, ...]},
//! where a
//! gold row has treatment, control, outcome, "compare" ("values": means, SDs and counts; or
//! "lnrr": ln(treatment / control) and counts, for a gold set whose units were converted) and
//! t_mean, t_sd, t_n, c_mean, c_sd, c_n (null where unknown). A gold row may also list "alts":
//! other answers a careful scientist could defend from the paper where the question leaves the
//! choice open, each {"choice", "label": [words a row must name], t_mean ... c_n}. A row's fields
//! are then judged against whichever one answer fits them best, and the report counts the right
//! fields that are right only through one. With no "alts" the scores are as before.
//!
//! Each gold row is scored against one model row, each model row used once. By default the
//! pairs are taken best first (`matched`); `LARCH_SCORE_PAIR_ALL=1` chooses them all at once,
//! labels first and values only between choices whose labels fit equally, with a model row's
//! site, year, time point and unit among its labels (`all_at_once`). A frozen score stays on the
//! default, so a rescore reports both.
//!
//! usage: meta_extract <manifest.jsonl> --model <gguf> [--out <dir>] [--limit <papers>]
//!        [--skip <papers>] [--part <name>] [--text pdf|clean] [--max-context <tokens>]
//!        [--workers <n>] [--gpu] [--thinking <tokens>] [--set <knob=value>]... [--serve <url>]
//!        [--seed <n>] [--tables] [--prompts-only] [--no-format] [--app-sizing]
//!
//! `--pair <audit.jsonl> <audit.jsonl>` loads no model: it takes the final rows of two finished
//! runs as two readings of each paper (`run::two_readings`) and scores the first run's rows
//! alone (checks off) against both together, each value they give otherwise and each row only
//! one gives flagged (checks on). The manifest and `--text` give the pages the checks read.
//! `<audit.jsonl>#<n>` takes reading n of the meta_analysis tool's audit, so
//! `--pair audit.jsonl#1 audit.jsonl#2` scores a chat's `/meta-analysis` run.
//!
//! `--gaps` after `--pair` looks for what the two readings missed (`meta_analysis::gaps`): table
//! rows no row was read from, empty means, spreads and counts, papers with no rows, and pages left
//! out. With `--serve` it reads only those once more (thinking with `--thinking`, seeded with
//! `--seed`) and scores the pair with the extra reading merged in as "checks on" ("checks off"
//! stays the first run alone, so both lines compare with `--pair`'s); without, no model runs and
//! only what is missing is listed. Each
//! paper's gaps, the extra prompt's size, the values and rows it added and what is still missing
//! go to `<out>/gaps.jsonl`, and the extra prompts to `<out>/prompts-gaps/`.
//!
//! `--no-format` sends a thinking-off turn with no `response_format`, so the model writes its
//! JSON list freely and the reply is read as a thinking turn's is. Qwen 4 needs it: it opens a
//! JSON answer with a ```` ```json ```` fence, the server's `response_format` holds the reply to
//! `[` first, and m18 then answered `[]` for every crop paper (Mac, 28 Dec). The in-process
//! grammar (`ask_docs::list_grammar`) allows the fence; revisit when the server's does.
//!
//! `--app-sizing` (with `--serve`) reads each paper as the app's tool reads it in process
//! (`serve::extract_as_app`): a thinking reading's pages and thinking budget are the app's
//! (`run::reading_pages`, `run::thinking_tokens`), and a paper that leaves no room to think is read
//! with thinking off, sampled. Without it a thinking turn takes what the context leaves after its
//! prompt, which at 32K is more than the app gives a long paper (Mac, 30 Dec). A run that measures
//! what the app does uses it.
//!
//! A run with `--serve` or `--prompts-only` writes what the model reads for each paper to
//! `<out>/prompts/<paper>.txt`; `--prompts-only` then stops, with no model loaded.
//!
//! With `--tables` (PDF text only), each page's tables, as Docling reads them and compared with
//! Larch's own reader (`folio::cells`), go before the page's text, one cell per line, and a value
//! quoted from a cell the two readers read differently is flagged. Docling must be installed
//! (`scripts/install-docling.sh`, or `LARCH_DOCLING`); without it the run stops.
//!
//! On the CPU, `--set prefill_chunk_tokens=128` keeps each prompt step under the engine's 60 s
//! step limit on a small machine.
//!
//! With `--serve <url>` the model turns go to a running `larch serve` instead (its
//! /v1/chat/completions, one paper at a time), so a run uses that server's build and memory
//! settings; `--model` then only gives the tokenizer that sizes each prompt, and `--max-context`
//! must be the server's. Thinking off, each turn is greedy and held to the form by
//! `response_format`. With any `--thinking`, the server ignores a thinking budget and renders a
//! JSON answer with thinking off, so the turn asks for thinking (`enable_thinking`) with no
//! `response_format`, samples as the model card says for thinking (seeded with `--seed`), may
//! take what the context leaves (at most 16,000 tokens), and is read as the in-process run reads
//! it. Both arms read the same pages.

use std::{
    collections::BTreeMap,
    fs,
    io::BufReader,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Instant,
};

use anyhow::{Context, bail};
use larch_agent::{
    meta_analysis::{
        effect::{Arms, Effect, log_response_ratio},
        extract::{Problem, Row, printed_value},
        gaps,
        pool::{Pooled, Tau2, Test, random_effects},
        run::{self, Extracted, Paper},
        serve::{self, Sampling, TurnStat},
    },
    workers::Workers,
};
use larch_model::{
    Tokenizer,
    gguf::{Gguf, Value},
};
use serde::{Deserialize, Serialize};

/// One row of values people extracted.
#[derive(Clone, Debug, Deserialize, Serialize)]
struct Gold {
    treatment: String,
    control: String,
    outcome: String,
    compare: Compare,
    t_mean: Option<f64>,
    t_sd: Option<f64>,
    t_n: Option<f64>,
    c_mean: Option<f64>,
    c_sd: Option<f64>,
    c_n: Option<f64>,
    /// Other answers a careful scientist could defend from the paper, where the question leaves
    /// the choice open; empty in a key that lists only the published answer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    alts: Vec<Alt>,
}

/// Another answer to a gold row that a careful scientist could defend from the paper, where the
/// question leaves the choice open: another count (plots, not blocks), basis (dry, not fresh
/// yield), harvest, or the other control the question allows. NJ asked that the tests accept the
/// judgment a scientist would use, not one answer for everything (31 Dec). A blind builder
/// lists them from the paper, the question and the published row before any scoring
/// (crop-key/RULES.md in the project files), so a key does not bend to the model's answers.
#[derive(Clone, Debug, Deserialize, Serialize)]
struct Alt {
    /// What was chosen, for the reader of the audit ("plots as replicates").
    choice: String,
    /// Words a row must name, any one of them, in its labels for this answer to count, so a row
    /// with the second harvest's numbers says so. Empty when the choice needs no label (a count).
    #[serde(default)]
    label: Vec<String>,
    t_mean: Option<f64>,
    t_sd: Option<f64>,
    t_n: Option<f64>,
    c_mean: Option<f64>,
    c_sd: Option<f64>,
    c_n: Option<f64>,
}

/// What a gold row's numbers can be compared on.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Compare {
    /// Means, SDs and counts as the paper gives them (SDs as code converts them).
    Values,
    /// ln(treatment mean / control mean) and the counts.
    Lnrr,
}

/// One manifest line.
#[derive(Debug, Deserialize)]
struct Line {
    #[serde(default)]
    part: String,
    paper: String,
    pdf: PathBuf,
    #[serde(default)]
    clean: Option<PathBuf>,
    question: String,
    gold: Vec<Gold>,
}

/// A field of a gold row as a model row gives it: right, wrong, or not given.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
enum Mark {
    Right,
    Wrong,
    Missing,
}

/// How close a number must be to count as the gold one: a mean within half a percent (the
/// gold's own rounding), an SD within 2% (gold SDs are often back-calculated from an SE or a CI),
/// a log ratio within 0.01.
const MEAN_TOL: f64 = 0.005;
const SD_TOL: f64 = 0.02;
const LNRR_TOL: f64 = 0.01;

fn near(got: Option<f64>, want: f64, rel: f64) -> Mark {
    match got {
        None => Mark::Missing,
        Some(g) if (g - want).abs() <= rel * want.abs().max(1e-9) => Mark::Right,
        Some(_) => Mark::Wrong,
    }
}

/// A cited value as a number, when it is one: a count spelled out ("four") too, as the checks
/// read it (`extract::printed_value`).
fn num(c: &Option<larch_agent::meta_analysis::extract::Cited>) -> Option<f64> {
    c.as_ref()
        .and_then(|c| printed_value(&c.value))
        .map(|p| p.value)
}

/// Whether an SD the row names as an SD is scored as printed when the row cannot be pooled
/// (`LARCH_SCORE_SD_ALONE=1`). An SD is otherwise scored as `run::converted` makes it for
/// pooling, which needs both arms' mean, spread and count, so a row with an empty count scored
/// its printed SDs missing as well as the count: 61 of med-B's 135 missed values were SDs the
/// model gave, 32 of them within 5% of the people's (Mac, MED-FULL, 31 Dec). The count is still
/// scored missing on its own. Off, the scores are as before.
fn sd_alone() -> bool {
    std::env::var("LARCH_SCORE_SD_ALONE").is_ok_and(|v| v == "1")
}

/// Each scored field of `gold` as `row` gives it, by name, against the answer that fits the row
/// best ([`answered`]).
fn marks(gold: &Gold, row: &Row) -> Vec<(&'static str, Mark)> {
    answered(gold, row, &[]).1
}

/// Whether `row` names a choice: one of `label`'s words or phrases is in its labels. No label
/// needs no naming.
fn names(row: &Row, label: &[String]) -> bool {
    let measure = row.measure.and_then(|m| serde_json::to_string(&m).ok());
    let labels = [
        Some(&row.treatment),
        Some(&row.control),
        Some(&row.outcome),
        row.site.as_ref(),
        row.year.as_ref(),
        row.unit.as_ref(),
        row.time_point.as_ref(),
        measure.as_ref(),
        row.note.as_ref(),
    ];
    let text = (labels.iter().flatten())
        .map(|s| s.to_lowercase())
        .collect::<Vec<_>>()
        .join(" | ");
    label.is_empty()
        || (label.iter()).any(|w| !w.trim().is_empty() && text.contains(&w.trim().to_lowercase()))
}

/// The marks of `row` against the published answer of `gold` and against each alternative the
/// row names, and which wins: the one with the most right fields, the published one on a tie, so
/// a row's mean, SD and count are all judged against one choice. On an alternative, a field with
/// a sure problem of the row's bearing on it (`problems`: a quote that fails) is wrong, not
/// right. `None` is the published answer.
fn answered(
    gold: &Gold,
    row: &Row,
    problems: &[Problem],
) -> (Option<usize>, Vec<(&'static str, Mark)>) {
    let alone = sd_alone();
    let right = |m: &[(&str, Mark)]| m.iter().filter(|(_, m)| *m == Mark::Right).count();
    let mut best = (None, marks_as(gold, row, alone));
    for (k, alt) in gold.alts.iter().enumerate() {
        if !names(row, &alt.label) {
            continue;
        }
        let other = Gold {
            t_mean: alt.t_mean,
            t_sd: alt.t_sd,
            t_n: alt.t_n,
            c_mean: alt.c_mean,
            c_sd: alt.c_sd,
            c_n: alt.c_n,
            alts: Vec::new(),
            ..gold.clone()
        };
        let mut m = marks_as(&other, row, alone);
        for (field, mark) in &mut m {
            if *mark == Mark::Right && problems.iter().any(|p| p.sure() && bears_on(p, field)) {
                *mark = Mark::Wrong;
            }
        }
        if right(&m) > right(&best.1) {
            best = (Some(k), m);
        }
    }
    best
}

/// [`marks`], with a printed SD scored alone when `sd_alone`.
fn marks_as(gold: &Gold, row: &Row, sd_alone: bool) -> Vec<(&'static str, Mark)> {
    let converted = run::converted(row).ok();
    let printed_sd = |c| {
        (sd_alone && row.spread_type == larch_agent::meta_analysis::extract::SpreadType::Sd)
            .then(|| num(c))
            .flatten()
    };
    let mut out = Vec::new();
    let mut count = |name, want: Option<f64>, got: Option<f64>| {
        if let Some(w) = want {
            out.push((name, near(got, w, 1e-9)));
        }
    };
    count("t_n", gold.t_n, num(&row.treatment_n));
    count("c_n", gold.c_n, num(&row.control_n));
    match gold.compare {
        Compare::Values => {
            let fields = [
                ("t_mean", gold.t_mean, num(&row.treatment_mean), MEAN_TOL),
                ("c_mean", gold.c_mean, num(&row.control_mean), MEAN_TOL),
                (
                    "t_sd",
                    gold.t_sd,
                    (converted.map(|c| c.treatment.1))
                        .or_else(|| printed_sd(&row.treatment_spread)),
                    SD_TOL,
                ),
                (
                    "c_sd",
                    gold.c_sd,
                    (converted.map(|c| c.control.1)).or_else(|| printed_sd(&row.control_spread)),
                    SD_TOL,
                ),
            ];
            for (name, want, got, tol) in fields {
                if let Some(w) = want {
                    out.push((name, near(got, w, tol)));
                }
            }
        }
        Compare::Lnrr => {
            if let (Some(t), Some(c)) = (gold.t_mean, gold.c_mean)
                && t > 0.0
                && c > 0.0
            {
                let got = num(&row.treatment_mean)
                    .zip(num(&row.control_mean))
                    .filter(|&(t, c)| t > 0.0 && c > 0.0)
                    .map(|(t, c)| (t / c).ln());
                let want = (t / c).ln();
                out.push((
                    "lnrr",
                    match got {
                        None => Mark::Missing,
                        Some(g) if (g - want).abs() <= LNRR_TOL => Mark::Right,
                        Some(_) => Mark::Wrong,
                    },
                ));
            }
        }
    }
    out
}

/// The words of `text` worth matching on: lower case, letters and digits, all but a few small
/// words, so "B cells" and "NK cells" differ, and a plural as its singular, so a gold "sugar
/// quiz" shares two words with a model's "sugars quiz" and one with its "sodium quiz" (Mac, arm
/// C2a, 29 Dec).
fn words(text: &str) -> Vec<String> {
    const SMALL: [&str; 14] = [
        "a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "per", "the", "to", "vs",
    ];
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && !SMALL.contains(w))
        .map(
            |w| match w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") {
                true => w[..w.len() - 1].to_owned(),
                false => w.to_owned(),
            },
        )
        .collect()
}

/// Whether gold rows are paired with model rows all at once (`LARCH_SCORE_PAIR_ALL=1`, see
/// [`all_at_once`]), with each model row's site, year, time point and unit among its labels.
/// Off, the pairs are taken best first, as before, so a frozen score stays as it was.
fn pair_all() -> bool {
    std::env::var("LARCH_SCORE_PAIR_ALL").is_ok_and(|v| v == "1")
}

/// How well a gold row and a model row fit, best first: the words their outcomes share, the
/// words their treatment and control share, the right values, the right counts.
type Rank = (usize, usize, usize, usize);

/// For each gold row, the model row it is scored against (each used once). Each pair is ranked
/// by the words its outcomes share, then the shared words of treatment and control, then the
/// right values, then the right counts, and the best pairs are taken first, so an early gold row
/// cannot take a later one's better match. A pair with no right field and no shared word is never
/// taken. Outcome words go first because counts and even values repeat across a paper's rows:
/// matched by right fields first, a paper's gold "B cells" row took the model's tocopherol row,
/// which shared only n = 30, and its values counted as wrong (Mac, 28 Dec). A crop gold row's
/// generic labels ("biostimulant 1", "fresh yield") leave the values to decide, so its arm
/// words skip numbers: a review sheet's dose code ("None 1") shared the "1" of a model's
/// "CH-1 200 mg/ha" row, outranked the row whose response ratio was right, and two right
/// values counted as wrong (Mac, p4-old, lx042, 30 Dec). With [`pair_all`], the pairs are chosen
/// together instead ([`all_at_once`]).
fn matched(gold: &[Gold], rows: &[Row]) -> Vec<Option<usize>> {
    matched_as(gold, rows, pair_all())
}

/// [`matched`], all at once when `all`.
fn matched_as(gold: &[Gold], rows: &[Row], all: bool) -> Vec<Option<usize>> {
    let mut pairs = ranks(gold, rows, all);
    if all {
        return all_at_once(gold.len(), rows.len(), &pairs);
    }
    // Best rank first; between equals, the earlier gold row, then the earlier model row.
    pairs.sort_by(|p, q| q.0.cmp(&p.0).then((p.1, p.2).cmp(&(q.1, q.2))));
    let (mut out, mut used) = (vec![None; gold.len()], vec![false; rows.len()]);
    for (_, k, i) in pairs {
        if out[k].is_none() && !used[i] {
            out[k] = Some(i);
            used[i] = true;
        }
    }
    out
}

/// The rank of each pair of a gold row `k` and a model row `i` that shares a word or a right
/// field, as `(rank, k, i)`. With `context`, a model row's site, year and time point count as
/// words of both its outcome and its arms, and its unit as a word of its outcome: a review sheet
/// puts "day 42" or "2012" in the outcome or the arm, where the model gives it its own field, so
/// the rows of every day or year shared the same words and the day could not decide. With
/// `context` too, an ordinal is its number ("42nd" is "42", `ordinal`), and a word ending in f
/// or fe matches its plural ("leaf", "leaves", `f_plural`): a gold "leaf yield" shared only
/// "yield" with the model's "Yield of leaves" row and with its "Yield of roots" row alike
/// (Mac, practice ps01, run 21, 1 Jan).
fn ranks(gold: &[Gold], rows: &[Row], context: bool) -> Vec<(Rank, usize, usize)> {
    let label = |text: &str| -> Vec<String> {
        let all = words(text);
        match context {
            true => all.into_iter().map(ordinal).collect(),
            false => all,
        }
    };
    let shared = |a: &str, b: &str, numbers: bool| {
        let have = label(b);
        (label(a).iter())
            .filter(|w| numbers || !w.chars().all(|c| c.is_ascii_digit()))
            .filter(|w| (have.iter()).any(|h| h == *w || (context && f_plural(h, w))))
            .count()
    };
    let mut pairs = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        let labels = |with: &[&Option<String>]| -> String {
            (with.iter().filter(|_| context))
                .filter_map(|s| s.as_deref())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let when = labels(&[&r.site, &r.year, &r.time_point]);
        let unit = labels(&[&r.unit]);
        let outcome_text = format!("{} {when} {unit}", r.outcome);
        let arms_text = format!("{} {} {when}", r.treatment, r.control);
        for (k, g) in gold.iter().enumerate() {
            let marks = marks(g, r);
            let right = |counts: bool| {
                (marks.iter())
                    .filter(|(f, m)| *m == Mark::Right && f.ends_with("_n") == counts)
                    .count()
            };
            let outcome = shared(&g.outcome, &outcome_text, true);
            let arms = shared(
                &format!("{} {}", g.treatment, g.control),
                &arms_text,
                g.compare != Compare::Lnrr,
            );
            let rank = (outcome, arms, right(false), right(true));
            if rank != (0, 0, 0, 0) {
                pairs.push((rank, k, i));
            }
        }
    }
    pairs
}

/// `word` with an ordinal's letters taken off ("42nd", "1st", "3rd" and "5th" as "42", "1", "3"
/// and "5"), so a time point printed as "42nd day" shares its number with a gold row's "day 42".
fn ordinal(word: String) -> String {
    let digits = word.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let suffix = &word[digits.len()..];
    match !digits.is_empty()
        && digits.chars().all(|c| c.is_ascii_digit())
        && ["st", "nd", "rd", "th"].contains(&suffix)
    {
        true => digits.to_owned(),
        false => word,
    }
}

/// Whether `a` and `b` are one word, singular and plural, where English makes a plural of a word
/// ending in f or fe with "ves" ("leaf" and "leaves", "knife" and "knives"; `words` has already
/// taken the plural's s off, so "leaves" is "leave" here).
fn f_plural(a: &str, b: &str) -> bool {
    let plural_of = |singular: &str, plural: &str| {
        (plural.strip_suffix("ve"))
            .is_some_and(|stem| singular == format!("{stem}f") || singular == format!("{stem}fe"))
    };
    plural_of(a, b) || plural_of(b, a)
}

/// One model row for each of `golds` gold rows, each model row used once, chosen together so
/// that the pairs share the most outcome words in all, then the most arm words, then have the
/// most right values, then the most right counts: a level below counts only between choices
/// equal on every level above, so right values never make up for a label that fits less well.
/// This is the assignment problem, solved by the Hungarian method (H. W. Kuhn, 1955, in its
/// O(n³) form with potentials as cp-algorithms.com gives it). Taken best first instead, one
/// gold row took the model row that another gold row fitted and left that row the rest; both
/// were then scored against the wrong rows (Mac, cut-list smoke, 1 Jan). A pair ranked in no
/// way (`ranks` leaves it out) is never taken.
fn all_at_once(golds: usize, rows: usize, pairs: &[(Rank, usize, usize)]) -> Vec<Option<usize>> {
    let size = golds.max(rows);
    let level = |r: &Rank, l: usize| [r.0, r.1, r.2, r.3][l] as i128;
    // Each gold row's best on each level, summed: no choice's total on a level reaches it, so a
    // weight with this base compares the levels' totals in order.
    let mut best = vec![[0i128; 4]; golds];
    for (rank, k, _) in pairs {
        for (l, b) in best[*k].iter_mut().enumerate() {
            *b = (*b).max(level(rank, l));
        }
    }
    let base = 1
        + (0..4)
            .map(|l| best.iter().map(|b| b[l]).sum::<i128>())
            .max()
            .unwrap_or(0);
    let mut weight = vec![vec![0i128; size]; size];
    for (rank, k, i) in pairs {
        weight[*k][*i] = (0..4).fold(0, |w, l| w * base + level(rank, l));
    }
    let column = hungarian(&weight);
    (0..golds)
        .map(|k| (weight[k][column[k]] > 0).then_some(column[k]))
        .collect()
}

/// For a square matrix of weights, the column given to each row, each column once, so the
/// weights taken sum to the most: the Hungarian method with potentials, O(n³), as
/// cp-algorithms.com ("Hungarian algorithm for solving the assignment problem") gives it, on
/// costs that are the weights negated, with rows and columns counted from 1 and column 0 as the
/// row being placed.
fn hungarian(weight: &[Vec<i128>]) -> Vec<usize> {
    let n = weight.len();
    let cost = |i: usize, j: usize| -weight[i - 1][j - 1];
    let (mut u, mut v) = (vec![0i128; n + 1], vec![0i128; n + 1]);
    let (mut row_of, mut way) = (vec![0usize; n + 1], vec![0usize; n + 1]);
    for i in 1..=n {
        row_of[0] = i;
        let mut j0 = 0;
        let (mut least, mut used) = (vec![i128::MAX; n + 1], vec![false; n + 1]);
        loop {
            used[j0] = true;
            let (i0, mut delta, mut j1) = (row_of[j0], i128::MAX, 0);
            for j in 1..=n {
                if !used[j] {
                    let reduced = cost(i0, j) - u[i0] - v[j];
                    if reduced < least[j] {
                        least[j] = reduced;
                        way[j] = j0;
                    }
                    if least[j] < delta {
                        delta = least[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[row_of[j]] += delta;
                    v[j] -= delta;
                } else {
                    least[j] -= delta;
                }
            }
            j0 = j1;
            if row_of[j0] == 0 {
                break;
            }
        }
        while j0 != 0 {
            let j1 = way[j0];
            row_of[j0] = row_of[j1];
            j0 = j1;
        }
    }
    let mut column = vec![0; n];
    for (j, &i) in row_of.iter().enumerate().skip(1) {
        column[i - 1] = j - 1;
    }
    column
}

/// Counts over fields, for one paper or a whole run.
#[derive(Clone, Copy, Debug, Default, Serialize)]
struct Tally {
    /// Gold fields scored.
    fields: usize,
    /// Right in the first answer (checks off).
    right_off: usize,
    /// Wrong in the first answer: every one reaches the person unflagged with checks off.
    wrong_off: usize,
    /// Of those, with a sure problem bearing on it: the errors the checks saw.
    wrong_off_caught: usize,
    /// Right in the first answer, with a sure problem bearing on it: false alarms.
    right_off_alarmed: usize,
    /// Right after feedback (checks on).
    right_on: usize,
    /// Wrong after feedback.
    wrong_on: usize,
    /// Of those, with no flag bearing on it: what the person would trust and is wrong.
    wrong_on_unflagged: usize,
    /// Right after feedback, with a flag bearing on it: what flags cost the person.
    right_on_flagged: usize,
    /// Gold rows that list other defensible answers (`Gold::alts`).
    alt_rows: usize,
    /// Right after feedback only through one of those answers.
    right_on_alt: usize,
    /// Rows the model gave, first answer and final.
    rows_first: usize,
    rows_final: usize,
    /// Rows with at least one sure problem, first answer and final.
    sure_first: usize,
    sure_final: usize,
}

impl Tally {
    fn add(&mut self, b: &Tally) {
        self.fields += b.fields;
        self.right_off += b.right_off;
        self.wrong_off += b.wrong_off;
        self.wrong_off_caught += b.wrong_off_caught;
        self.right_off_alarmed += b.right_off_alarmed;
        self.right_on += b.right_on;
        self.wrong_on += b.wrong_on;
        self.wrong_on_unflagged += b.wrong_on_unflagged;
        self.right_on_flagged += b.right_on_flagged;
        self.alt_rows += b.alt_rows;
        self.right_on_alt += b.right_on_alt;
        self.rows_first += b.rows_first;
        self.rows_final += b.rows_final;
        self.sure_first += b.sure_first;
        self.sure_final += b.sure_final;
    }
}

/// One gold field as a model row gave it.
#[derive(Clone, Copy, Debug, Serialize)]
struct Scored {
    /// The gold row, from 0.
    gold: usize,
    /// The model row it was matched with.
    row: Option<usize>,
    field: &'static str,
    mark: Mark,
    /// A sure problem of its row bears on it (`bears_on`).
    sure: bool,
    /// A flag of its row bears on it.
    flagged: bool,
    /// The alternative of the gold row it was judged against (`Gold::alts`, from 0); `None` for
    /// the published answer.
    alt: Option<usize>,
}

/// The row fields a gold field is made from: an SD from its spread, the spreads' name and, for an
/// SE, the count.
fn sources(field: &str) -> &'static [&'static str] {
    match field {
        "t_mean" => &["treatment_mean"],
        "c_mean" => &["control_mean"],
        "t_sd" => &["treatment_spread", "treatment_n", "spread_type"],
        "c_sd" => &["control_spread", "control_n", "spread_type"],
        "t_n" => &["treatment_n"],
        "c_n" => &["control_n"],
        "lnrr" => &["treatment_mean", "control_mean"],
        _ => &[],
    }
}

/// Whether `problem` bears on gold field `field`: one on a value bears on the fields made from it,
/// one on the spreads on the SDs, and one on the whole row on every field. So a flag on a row's p
/// value does not count as a flag on its means.
fn bears_on(problem: &Problem, field: &str) -> bool {
    let from = sources(field);
    match problem {
        Problem::Receipt { field: f, .. }
        | Problem::NotACount { field: f, .. }
        | Problem::QuoteLoose { field: f, .. }
        | Problem::ReadersDiffer { field: f, .. }
        | Problem::ReadingsDiffer { field: f, .. } => match *f {
            // Where the numbers come from bears on all of them.
            "measure" | "time_point" => true,
            f => from.contains(&f),
        },
        Problem::FromChart { field: f, .. }
        | Problem::FromPicture { field: f, .. }
        | Problem::OtherMeasure { field: f, .. } => from.contains(f),
        Problem::SpreadNamed { .. }
        | Problem::SdRatio
        | Problem::CiUnnamed { .. }
        | Problem::CiLevel { .. }
        | Problem::SpreadTakenAsSd => from.contains(&"spread_type"),
        Problem::FoundLate { field: Some(f) } => from.contains(f),
        Problem::PMismatch { .. }
        | Problem::OneReading
        | Problem::FoundLate { field: None }
        | Problem::Rule { .. }
        | Problem::OutsideRules { .. }
        | Problem::Unsure { .. } => true,
    }
}

/// The scored fields of `gold` against `rows` and their problems: for each gold field, its mark
/// and whether a sure problem (`sure`) or any flag (`flagged`) of its row bears on it.
fn scored(gold: &[Gold], rows: &[Row], problems: &[Vec<Problem>]) -> Vec<Scored> {
    let blank = Row {
        treatment: String::new(),
        control: String::new(),
        outcome: String::new(),
        site: None,
        year: None,
        unit: None,
        time_point: None,
        measure: None,
        spread_type: larch_agent::meta_analysis::extract::SpreadType::None,
        treatment_mean: None,
        treatment_spread: None,
        treatment_n: None,
        control_mean: None,
        control_spread: None,
        control_n: None,
        p_value: None,
        note: None,
    };
    let mut out = Vec::new();
    for (j, (g, at)) in gold.iter().zip(matched(gold, rows)).enumerate() {
        let (row, found) = match at {
            Some(i) => (&rows[i], &problems[i][..]),
            None => (&blank, &[][..]),
        };
        let (alt, marks) = answered(g, row, found);
        out.extend(marks.into_iter().map(|(field, mark)| Scored {
            gold: j,
            row: at,
            field,
            mark,
            sure: found.iter().any(|p| p.sure() && bears_on(p, field)),
            flagged: found.iter().any(|p| bears_on(p, field)),
            alt,
        }));
    }
    out
}

fn tally(off: &[Scored], on: &[Scored], x: &Extracted) -> Tally {
    let first = x.first.as_deref().unwrap_or(&[]);
    let mut t = Tally {
        fields: off.len(),
        rows_first: first.len(),
        rows_final: x.rows.len(),
        sure_first: x
            .first_problems
            .iter()
            .filter(|p| p.iter().any(Problem::sure))
            .count(),
        sure_final: x
            .problems
            .iter()
            .filter(|p| p.iter().any(Problem::sure))
            .count(),
        ..Tally::default()
    };
    for &Scored { mark, sure, .. } in off {
        match mark {
            Mark::Right => {
                t.right_off += 1;
                t.right_off_alarmed += usize::from(sure);
            }
            Mark::Wrong => {
                t.wrong_off += 1;
                t.wrong_off_caught += usize::from(sure);
            }
            Mark::Missing => {}
        }
    }
    for &Scored {
        mark, flagged, alt, ..
    } in on
    {
        match mark {
            Mark::Right => {
                t.right_on += 1;
                t.right_on_flagged += usize::from(flagged);
                t.right_on_alt += usize::from(alt.is_some());
            }
            Mark::Wrong => {
                t.wrong_on += 1;
                t.wrong_on_unflagged += usize::from(!flagged);
            }
            Mark::Missing => {}
        }
    }
    t
}

fn pct(n: usize, d: usize) -> String {
    match d {
        0 => "-".into(),
        d => format!("{:.1}%", 100.0 * n as f64 / d as f64),
    }
}

fn summary(name: &str, t: &Tally) -> String {
    // Every flagged value, right or wrong, is one a scientist checks; a field no row gave is one
    // they fill in.
    let checked = t.right_on_flagged + (t.wrong_on - t.wrong_on_unflagged);
    let missed = t.fields - t.right_on - t.wrong_on;
    format!(
        "{name}: {} gold fields, {} rows given (final {})\n\
         checks off: right {} ({}), wrong {} ({}), all unflagged\n\
         checks on:  right {} ({}), wrong {} ({}), wrong and unflagged {} ({}), right but \
         flagged {}\n\
         first answers: the checks saw {} of {} wrong fields ({}), and raised {} false alarms \
         on {} right fields ({})\n\
         for a scientist (checks on): usable as given {} ({}), needs a check {} ({}), to fill in \
         {} ({}), wrong with no warning {} ({})\n{}",
        t.fields,
        t.rows_first,
        t.rows_final,
        t.right_off,
        pct(t.right_off, t.fields),
        t.wrong_off,
        pct(t.wrong_off, t.fields),
        t.right_on,
        pct(t.right_on, t.fields),
        t.wrong_on,
        pct(t.wrong_on, t.fields),
        t.wrong_on_unflagged,
        pct(t.wrong_on_unflagged, t.fields),
        t.right_on_flagged,
        t.wrong_off_caught,
        t.wrong_off,
        pct(t.wrong_off_caught, t.wrong_off),
        t.right_off_alarmed,
        t.right_off,
        pct(t.right_off_alarmed, t.right_off),
        t.right_on - t.right_on_flagged,
        pct(t.right_on - t.right_on_flagged, t.fields),
        checked,
        pct(checked, t.fields),
        missed,
        pct(missed, t.fields),
        t.wrong_on_unflagged,
        pct(t.wrong_on_unflagged, t.fields),
        match t.alt_rows {
            0 => String::new(),
            n => format!(
                "other defensible answers: {n} gold rows list some; {} right fields (checks on) \
                 are right only through one\n",
                t.right_on_alt
            ),
        },
    )
}

/// A log response ratio, when both means are positive and its variance is.
fn lnrr(arms: Arms) -> Option<Effect> {
    log_response_ratio(&arms)
        .ok()
        .filter(|e| e.yi.is_finite() && e.vi.is_finite() && e.vi > 0.0)
}

/// The pooled log response ratio of `effects` (REML, z test: metafor's defaults), as a line.
fn pooled_line(name: &str, effects: &[Effect]) -> String {
    let p: Result<Pooled, _> = random_effects(effects, Tau2::Reml, Test::Wald, 0.95);
    match p {
        Ok(p) => format!(
            "{name}: k {}, pooled lnRR {:.4} (95% CI {:.4} to {:.4}), ratio {:.3}, tau2 {:.4}, \
             I2 {:.1}%\n",
            p.k,
            p.estimate,
            p.ci_lower,
            p.ci_upper,
            p.estimate.exp(),
            p.tau2,
            p.i2
        ),
        Err(e) => format!("{name}: k {}, not pooled: {e}\n", effects.len()),
    }
}

/// What one HTTP turn took, for the audit.
/// Each paper's final rows in a finished run's audit, by paper.
fn final_rows(audit: &Path) -> anyhow::Result<BTreeMap<String, Vec<Row>>> {
    // `<audit>#<n>` is reading n of the meta_analysis tool's audit, whose lines hold every reading.
    let shown = audit.display().to_string();
    let (path, reading) = match shown.rsplit_once('#') {
        Some((p, n)) if n.parse::<usize>().is_ok_and(|n| n > 0) => {
            (PathBuf::from(p), n.parse::<usize>().ok())
        }
        _ => (audit.to_path_buf(), None),
    };
    let text = fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = BTreeMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let line: serde_json::Value = serde_json::from_str(line)?;
        let (paper, rows) = match reading {
            None => (&line["extracted"]["paper"], &line["extracted"]["rows"]),
            Some(n) => (&line["paper"], &line["readings"][n - 1]["rows"]),
        };
        let paper = paper.as_str().context("an audit line without its paper")?;
        let rows: Vec<Row> = serde_json::from_value(rows.clone())
            .with_context(|| format!("{paper} has no rows for that reading"))?;
        // The tool names a paper by its file; the manifest by its name, which is the file's stem.
        let stem = Path::new(paper)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned());
        if let Some(stem) = stem.filter(|s| s != paper) {
            out.insert(stem, rows.clone());
        }
        out.insert(paper.to_owned(), rows);
    }
    Ok(out)
}

/// `--gaps` after `--pair`: for each paper, the gaps code finds in its two readings
/// (`gaps::plan`, on the tables Larch's own reader finds, or the prompt's with `--tables`), one extra
/// reading of only them over `serve` when given, merged in (`gaps::finish`), and what is still
/// missing. "Off" scores the first run alone, as `--pair` does, and "on" the pair with the extra
/// reading merged in, so "on" compares with `--pair`'s own "on" line. Without
/// `serve`, no model runs: only what is missing is listed. Writes `<out>/gaps.jsonl`, a line a
/// paper: its gaps before, the extra prompt's size, the rows filled and added, and what is left.
fn extra_readings(
    extracted: &mut [Extracted],
    papers: &[Paper],
    lines: &[Line],
    (serve, model, ctx): (Option<&str>, &Path, u32),
    (thinking, seed, format): (u32, u64, bool),
    out: &Path,
    stop: &AtomicBool,
) -> anyhow::Result<BTreeMap<String, Vec<TurnStat>>> {
    let file = fs::File::open(model)?;
    let len = file.metadata()?.len();
    let tokenizer = Tokenizer::from_gguf(&Gguf::read(BufReader::new(file), len)?)?;
    let count = |text: &str| tokenizer.encode(text, false).len();
    let tokens = run::page_tokens(ctx, count(run::system()) as u32, 0);
    let sampling = match thinking {
        0 => Sampling::Greedy,
        _ => Sampling::Thinking(seed),
    };
    let dir = out.join("prompts-gaps");
    fs::create_dir_all(&dir)?;
    let (mut log, mut turns) = (String::new(), BTreeMap::new());
    for (x, p) in extracted.iter_mut().zip(papers) {
        // `--tables` gives the cells the prompt shows; else Larch's own reader reads the PDF.
        let pdf = (lines.iter())
            .find(|l| l.paper == p.doc.name)
            .map(|l| l.pdf.clone());
        let found = pdf.map_or_else(Vec::new, |f| gaps::tables_of(p, &f, stop));
        let (before, text) = gaps::plan(p, &found, &x.rows, tokens, &count);
        let rows = x.rows.len();
        let mut extra = None;
        if let (Some(url), Some(text)) = (serve, &text) {
            fs::write(dir.join(format!("{}.txt", p.doc.name)), text)?;
            let (e, stats) = serve::extract_prompt(
                url,
                p,
                (text.clone(), false),
                ctx,
                (sampling, format, true),
                &count,
            );
            eprintln!(
                "{}: extra reading {} rows, {:.0} s{}",
                p.doc.name,
                e.rows.len(),
                stats.iter().map(|s| s.seconds).sum::<f64>(),
                e.error.as_ref().map_or(String::new(), |e| format!(", {e}"))
            );
            turns.insert(p.doc.name.clone(), stats);
            extra = Some(e);
        }
        let filled_before: usize = x.rows.iter().map(fields).sum();
        gaps::finish(p, x, &found, &before, text.as_deref().zip(extra.as_ref()));
        let filled_after: usize = x.rows.iter().map(fields).sum();
        log.push_str(&serde_json::to_string(&serde_json::json!({
            "paper": p.doc.name,
            "tables": found.len(),
            "gaps": before,
            "extra_prompt_tokens": text.as_deref().map(count),
            "extra_rows": extra.as_ref().map(|e| e.rows.len()),
            "extra_error": extra.as_ref().and_then(|e| e.error.clone()),
            "rows_added": x.rows.len() - rows,
            "values_added": filled_after - filled_before,
            "missing": x.missing,
        }))?);
        log.push('\n');
    }
    fs::write(out.join("gaps.jsonl"), log)?;
    Ok(turns)
}

/// How many of a row's seven values are given.
fn fields(row: &Row) -> usize {
    [
        &row.treatment_mean,
        &row.treatment_spread,
        &row.treatment_n,
        &row.control_mean,
        &row.control_spread,
        &row.control_n,
        &row.p_value,
    ]
    .iter()
    .filter(|c| c.is_some())
    .count()
}

/// The model's architecture name, from its GGUF header.
fn arch_of(model: &Path) -> anyhow::Result<String> {
    let file = fs::File::open(model).with_context(|| format!("opening {}", model.display()))?;
    let len = file.metadata()?.len();
    let g = Gguf::read(BufReader::new(file), len)?;
    Ok(g.get("general.architecture")
        .and_then(Value::as_str)
        .context("the GGUF names no architecture")?
        .to_owned())
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: meta_extract <manifest.jsonl> --model <gguf> [--out <dir>] \
                 [--limit <papers>] [--skip <papers>] [--part <name>] [--text pdf|clean] \
                 [--max-context <tokens>] [--workers <n>] [--gpu] [--thinking <tokens>] \
                 [--set <knob=value>]... [--serve <url>] [--seed <n>] [--tables] \
                 [--prompts-only] [--no-format] [--app-sizing] \
                 [--pair <audit.jsonl> <audit.jsonl>] [--gaps]";
    let manifest = PathBuf::from(args.next().context(usage)?);
    let (mut model, mut out) = (None::<PathBuf>, PathBuf::from("meta-extract-out"));
    let (mut limit, mut skip, mut part) = (usize::MAX, 0, None::<String>);
    let (mut max_context, mut workers, mut gpu) = (32_768u32, 2usize, false);
    let mut clean = false;
    let mut knobs = Vec::new();
    let mut thinking = 0u32;
    let mut serve = None::<String>;
    let mut seed = 1u64;
    let mut tables = false;
    let mut prompts_only = false;
    let mut gaps = false;
    let mut format = true;
    let mut app_sizing = false;
    let mut pair = None::<(PathBuf, PathBuf)>;
    while let Some(a) = args.next() {
        let mut value = || args.next().context(usage);
        match a.as_str() {
            "--model" => model = Some(value()?.into()),
            "--out" => out = value()?.into(),
            "--limit" => limit = value()?.parse()?,
            "--skip" => skip = value()?.parse()?,
            "--part" => part = Some(value()?),
            "--max-context" => max_context = value()?.parse()?,
            "--workers" => workers = value()?.parse()?,
            "--gpu" => gpu = true,
            "--set" => knobs.push(larch::knob::assignment(&value()?)?),
            "--thinking" => thinking = value()?.parse()?,
            "--serve" => serve = Some(value()?),
            "--seed" => seed = value()?.parse()?,
            "--tables" => tables = true,
            "--prompts-only" => prompts_only = true,
            "--gaps" => gaps = true,
            "--no-format" => format = false,
            "--app-sizing" => app_sizing = true,
            "--pair" => {
                let first = PathBuf::from(value()?);
                pair = Some((first, PathBuf::from(value()?)));
            }
            "--text" => {
                clean = match value()?.as_str() {
                    "pdf" => false,
                    "clean" => true,
                    _ => bail!("{usage}"),
                }
            }
            _ => bail!("{usage}"),
        }
    }
    let model = model.context(usage)?;
    // A protocol that cannot be read stops the run before any paper, so no reading runs without
    // the rules it was asked for (`LARCH_META_PROTOCOL`).
    if let Err(e) = larch_agent::meta_analysis::protocol::rules() {
        bail!("{e}");
    }
    // The skeleton call, a published method and the rules' pick read over a server only
    // (`serve::extract`); an in-process run would only lose its pages' room to the skeleton.
    let methods = run::outline()
        || larch_agent::meta_analysis::method::method().is_some()
        || larch_agent::meta_analysis::verify::verify();
    if methods && serve.is_none() && pair.is_none() && !prompts_only {
        bail!(
            "LARCH_META_OUTLINE, LARCH_META_METHOD and LARCH_META_VERIFY read over a server only: \
             give --serve <url>"
        );
    }
    if tables && clean {
        bail!("--tables reads a PDF's tables, so it needs --text pdf");
    }
    fs::create_dir_all(&out)?;
    let data_dir = out.join("data");
    fs::create_dir_all(&data_dir)?;
    let stop = AtomicBool::new(false);

    let lines: Vec<Line> = fs::read_to_string(&manifest)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let lines: Vec<Line> = (lines.into_iter())
        .filter(|l| part.as_deref().is_none_or(|p| l.part == p))
        .skip(skip)
        .take(limit)
        .collect();
    // Without Docling the arm would measure Larch's own tables, not Docling's.
    if tables && larch_agent::folio::docling::program(&data_dir).is_none() {
        bail!("--tables needs Docling: run scripts/install-docling.sh, or set LARCH_DOCLING");
    }
    let mut papers = Vec::new();
    let mut golds = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let file = match (clean, &l.clean) {
            (false, _) => &l.pdf,
            (true, Some(c)) => c,
            (true, None) => {
                eprintln!("skipping {}: it has no clean text", l.paper);
                continue;
            }
        };
        match Paper::read(&data_dir, file, i, &l.question, tables, &stop) {
            Ok(mut p) => {
                if let Some(note) = &p.tables_note {
                    eprintln!("{}: {note}", l.paper);
                }
                p.doc.name = l.paper.clone();
                papers.push(p);
                golds.push((l.part.clone(), l.gold.clone()));
            }
            Err(e) => eprintln!("skipping {}: {e}", l.paper),
        }
    }
    eprintln!("{} papers read", papers.len());

    if let Some((a, b)) = &pair {
        let (a, b) = (final_rows(a)?, final_rows(b)?);
        let start = Instant::now();
        let mut extracted: Vec<Extracted> = (papers.iter())
            .map(|p| {
                let none = Vec::new();
                let first = a.get(&p.doc.name).unwrap_or(&none);
                let second = b.get(&p.doc.name).unwrap_or(&none);
                let (rows, problems) = run::two_readings(p, first, second);
                Extracted {
                    paper: p.doc.name.clone(),
                    cut: false,
                    first: Ok(first.clone()),
                    first_problems: first.iter().map(|r| run::checks(p, r)).collect(),
                    feedback: None,
                    rows,
                    kept_first: Vec::new(),
                    problems,
                    error: None,
                    prompt_tokens: 0,
                    generated_tokens: 0,
                    thinking: 0,
                    missing: Vec::new(),
                    engine_failed: false,
                }
            })
            .collect();
        let mut turns = BTreeMap::new();
        if gaps {
            turns = extra_readings(
                &mut extracted,
                &papers,
                &lines,
                (serve.as_deref(), &model, max_context),
                (thinking, seed, format),
                &out,
                &stop,
            )?;
        }
        let seconds = start.elapsed().as_secs_f64();
        let name = match gaps {
            true => "two readings, then gaps",
            false => "two readings",
        };
        return report(
            &out,
            &extracted,
            &golds,
            &turns,
            (&model, name, clean, thinking),
            (seconds, 0),
        );
    }

    let arch = arch_of(&model)?;
    let family = larch_agent::parse::family_for(&arch, None);
    let options = run::Options {
        feedback: true,
        thinking,
        seed: None,
    };
    // Over HTTP (or with no model at all) the GGUF's tokenizer sizes each prompt, as the server's
    // would; the prompts are the ones `over_http` sends.
    let tokenizer = match serve.is_some() || prompts_only {
        true => {
            let file = fs::File::open(&model)?;
            let len = file.metadata()?.len();
            Some(Tokenizer::from_gguf(&Gguf::read(
                BufReader::new(file),
                len,
            )?)?)
        }
        false => None,
    };
    if let Some(tokenizer) = &tokenizer {
        let count = |text: &str| tokenizer.encode(text, false).len();
        let dir = out.join("prompts");
        fs::create_dir_all(&dir)?;
        let system = count(run::system()) as u32;
        let pages = match app_sizing {
            true => run::reading_pages(max_context, system, thinking),
            false => run::page_tokens(max_context, system, 0),
        };
        for p in &papers {
            let (prompt, _) = run::prompt(p, pages, &count);
            if app_sizing {
                let n = count(&prompt) as u32;
                let budget = run::thinking_tokens(max_context, system, n, thinking);
                eprintln!("{}: prompt {n} tokens, thinking {budget}", p.doc.name);
            }
            fs::write(dir.join(format!("{}.txt", p.doc.name)), prompt)?;
        }
        if prompts_only {
            eprintln!("wrote {} prompts to {}", papers.len(), dir.display());
            return Ok(());
        }
    }
    let start = Instant::now();
    let mut turns: BTreeMap<String, Vec<TurnStat>> = BTreeMap::new();
    let (extracted, workers) = match (&serve, &tokenizer) {
        (Some(url), Some(tokenizer)) => {
            let count = |text: &str| tokenizer.encode(text, false).len();
            eprintln!("sending turns to {url} (context {max_context})");
            let mut extracted = Vec::new();
            let sampling = match thinking {
                0 => Sampling::Greedy,
                _ => Sampling::Thinking(seed),
            };
            for p in &papers {
                let (x, stats) = match app_sizing {
                    true => {
                        serve::extract_as_app(url, p, max_context, (thinking, seed, format), &count)
                    }
                    false => serve::extract(url, p, max_context, (sampling, format, true), &count),
                };
                if let Some(e) = &x.error {
                    eprintln!("{}: {e}", x.paper);
                }
                eprintln!(
                    "{}: {} rows, {} turns, {:.0} s, {} tokens out",
                    x.paper,
                    x.rows.len(),
                    stats.len(),
                    stats.iter().map(|s| s.seconds).sum::<f64>(),
                    x.generated_tokens
                );
                turns.insert(x.paper.clone(), stats);
                extracted.push(x);
            }
            (extracted, 1)
        }
        _ => {
            let device = match gpu {
                true => 0,
                false => larch_kernels::CPU,
            };
            let mut opts = larch::LoadOptions::new(model.clone(), device);
            opts.max_context = max_context;
            opts.knob_overrides = knobs;
            let (larch, context) = larch_agent::load_fitting(opts, larch::Larch::load)?;
            eprintln!("loaded {} ({arch}, context {context})", model.display());
            let workers = Workers {
                max_workers: workers,
                prefix_cache: false,
            };
            let namespace = larch_agent::namespace(&data_dir);
            let run = (family, namespace);
            let extracted = run::extract(&larch, &workers, run, &papers, options, &stop)?;
            (extracted, workers.max_workers)
        }
    };
    let seconds = start.elapsed().as_secs_f64();
    report(
        &out,
        &extracted,
        &golds,
        &turns,
        (&model, &arch, clean, thinking),
        (seconds, workers),
    )
}

/// Scores `extracted` against `golds` (each paper's part and gold rows, in order) and writes the
/// audit, the table and the score to `out`: `turns` are each paper's HTTP turns, if any, and the
/// last line names the model, its architecture, the text, the thinking budget, the time and the
/// workers.
fn report(
    out: &Path,
    extracted: &[Extracted],
    golds: &[(String, Vec<Gold>)],
    turns: &BTreeMap<String, Vec<TurnStat>>,
    (model, arch, clean, thinking): (&Path, &str, bool, u32),
    (seconds, workers): (f64, usize),
) -> anyhow::Result<()> {
    let mut audit = String::new();
    let mut by_part: BTreeMap<String, Tally> = BTreeMap::new();
    let mut all = Tally::default();
    let mut report = String::new();
    // For each part that compares log ratios: the gold's effects, and the effects of every row
    // the model gave, checks off and on.
    let mut pools: BTreeMap<String, [Vec<Effect>; 3]> = BTreeMap::new();
    for (x, (part, gold)) in extracted.iter().zip(golds) {
        let first = x.first.as_deref().unwrap_or(&[]);
        let off = scored(gold, first, &x.first_problems);
        let on = scored(gold, &x.rows, &x.problems);
        let t = Tally {
            alt_rows: gold.iter().filter(|g| !g.alts.is_empty()).count(),
            ..tally(&off, &on, x)
        };
        if gold.iter().any(|g| g.compare == Compare::Lnrr) {
            let pool = pools.entry(part.clone()).or_default();
            pool[0].extend(gold.iter().filter_map(|g| {
                lnrr(Arms {
                    m1: g.t_mean?,
                    sd1: g.t_sd?,
                    n1: g.t_n?,
                    m2: g.c_mean?,
                    sd2: g.c_sd?,
                    n2: g.c_n?,
                })
            }));
            let model = |rows: &[Row]| -> Vec<Effect> {
                (rows.iter())
                    .filter_map(|r| run::converted(r).ok())
                    // A row of changes, percents or medians gives no response ratio.
                    .filter(|c| c.lnrr.is_some())
                    .filter_map(|c| {
                        let ((m1, sd1, n1), (m2, sd2, n2)) = (c.treatment, c.control);
                        lnrr(Arms {
                            m1,
                            sd1,
                            n1,
                            m2,
                            sd2,
                            n2,
                        })
                    })
                    .collect()
            };
            pool[1].extend(model(first));
            pool[2].extend(model(&x.rows));
        }
        by_part.entry(part.clone()).or_default().add(&t);
        all.add(&t);
        let line = serde_json::json!({
            "part": part, "extracted": x, "gold": gold, "tally": t, "off": off, "on": on,
            "turns": turns.get(&x.paper),
        });
        audit.push_str(&serde_json::to_string(&line)?);
        audit.push('\n');
        report.push_str(&format!(
            "{} ({part}): fields {}, right off {} / on {}, wrong off {} (caught {}) / on {} \
             (unflagged {}), rows {} -> {}, feedback {}, cut {}, tokens {} + {}{}\n",
            x.paper,
            t.fields,
            t.right_off,
            t.right_on,
            t.wrong_off,
            t.wrong_off_caught,
            t.wrong_on,
            t.wrong_on_unflagged,
            t.rows_first,
            t.rows_final,
            x.feedback.is_some(),
            x.cut,
            x.prompt_tokens,
            x.generated_tokens,
            x.error
                .as_ref()
                .map_or(String::new(), |e| format!(", error: {e}")),
        ));
    }
    report.push('\n');
    for (part, t) in &by_part {
        report.push_str(&summary(part, t));
        report.push('\n');
    }
    report.push_str(&summary("all", &all));
    for (part, [gold, off, on]) in &pools {
        report.push_str(&format!("\n{part}, pooled over every row:\n"));
        report.push_str(&pooled_line("  people's values", gold));
        report.push_str(&pooled_line("  model, checks off", off));
        report.push_str(&pooled_line("  model, checks on", on));
    }
    report.push_str(&format!(
        "\nmodel {} ({arch}), {} text, thinking {thinking}, {} papers, {seconds:.0} s ({:.0} s per \
         paper), workers {}\n",
        model
            .file_name()
            .map_or(String::new(), |n| n.to_string_lossy().into_owned()),
        if clean { "clean" } else { "PDF" },
        extracted.len(),
        seconds / extracted.len().max(1) as f64,
        workers,
    ));
    fs::write(out.join("audit.jsonl"), audit)?;
    fs::write(out.join("table.csv"), run::csv(extracted))?;
    fs::write(out.join("score.txt"), &report)?;
    print!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `<audit>#<n>` reads reading n of the tool's audit, under the file's name and its stem, as
    /// the manifest names papers; a plain path reads the example's own audit.
    #[test]
    fn a_tools_audit_gives_each_reading_under_the_papers_name() {
        let row = |t: &str| {
            serde_json::json!({
                "treatment": t, "control": "Control", "outcome": "yield", "site": null,
                "year": null, "unit": null, "spread_type": "none", "treatment_mean": null,
                "treatment_spread": null, "treatment_n": null, "control_mean": null,
                "control_spread": null, "control_n": null, "p_value": null, "note": null
            })
        };
        let dir = tempfile::tempdir().unwrap();
        let tool = dir.path().join("audit.jsonl");
        let line = serde_json::json!({"question": "q", "paper": "PMC1.pdf", "sha256": "x",
            "readings": [{"rows": [row("A")]}, {"rows": [row("B")]}], "seconds": 1.0});
        fs::write(&tool, format!("{line}\n")).unwrap();
        let reading = |n: u32| final_rows(Path::new(&format!("{}#{n}", tool.display()))).unwrap();
        assert_eq!(reading(1)["PMC1"][0].treatment, "A");
        assert_eq!(reading(2)["PMC1.pdf"][0].treatment, "B");
        assert!(final_rows(Path::new(&format!("{}#3", tool.display()))).is_err());
        let own = dir.path().join("own.jsonl");
        let line = serde_json::json!({"extracted": {"paper": "PMC1", "rows": [row("C")]}});
        fs::write(&own, format!("{line}\n")).unwrap();
        assert_eq!(final_rows(&own).unwrap()["PMC1"][0].treatment, "C");
    }

    fn gold(outcome: &str, t: f64, c: f64) -> Gold {
        Gold {
            treatment: "Traffic light label".into(),
            control: "No label".into(),
            outcome: outcome.into(),
            compare: Compare::Values,
            t_mean: Some(t),
            t_sd: None,
            t_n: None,
            c_mean: Some(c),
            c_sd: None,
            c_n: None,
            alts: Vec::new(),
        }
    }

    fn row(outcome: &str, treatment: &str, t: &str, c: &str) -> Row {
        let cited = |v: &str| serde_json::json!({"value": v, "page": 3, "quote": v});
        serde_json::from_value(serde_json::json!({
            "treatment": treatment, "control": "No label", "outcome": outcome,
            "site": null, "year": null, "unit": "points", "spread_type": "none",
            "treatment_mean": cited(t), "treatment_spread": null, "treatment_n": null,
            "control_mean": cited(c), "control_spread": null, "control_n": null,
            "p_value": null, "note": null
        }))
        .unwrap()
    }

    /// A gold row is scored against the model row of its own outcome, though an earlier gold row
    /// shares a word with it and a plural differs: in a food label trial, the gold "sugar quiz"
    /// took the model's "Sodium quiz" row and the sodium values counted as wrong (Mac, 29 Dec).
    #[test]
    fn gold_rows_match_their_own_outcome_first() {
        let gold = [
            gold("Scores on sugar quiz", 81.2, 40.1),
            gold("Scores on sodium quiz", 93.5, 42.6),
        ];
        // The sodium row's arms share more words with the gold's than the sugars row's do.
        let rows = [
            row("Sodium quiz score", "Traffic light label", "93.5", "42.6"),
            row("Sugars quiz score", "Front-of-pack label", "81.2", "40.1"),
        ];
        for all in [false, true] {
            assert_eq!(matched_as(&gold, &rows, all), vec![Some(1), Some(0)]);
        }
    }

    /// The best pairs are taken first: a gold row that shares two words with a row does not
    /// take it from a later gold row that shares three.
    #[test]
    fn the_best_pairs_are_taken_first() {
        let gold = [
            gold("Pain score", 5.0, 6.0),
            gold("Pain score at rest", 2.0, 3.0),
        ];
        let rows = [
            row(
                "Pain at rest, VAS score",
                "Traffic light label",
                "2.0",
                "3.0",
            ),
            row("Pain on walking", "Traffic light label", "5.0", "6.0"),
        ];
        for all in [false, true] {
            assert_eq!(matched_as(&gold, &rows, all), vec![Some(1), Some(0)]);
        }
    }

    /// A crop gold row's dose code is not a word to match on: "None 1" shares the "1" of the
    /// model's "CH-1 200 mg/ha", but the rows whose response ratios are right are its pairs
    /// (Mac, p4-old, lx042, 30 Dec).
    #[test]
    fn a_crop_gold_rows_dose_code_leaves_the_values_to_decide() {
        let crop = |treatment: &str, t: f64, c: f64| Gold {
            treatment: treatment.into(),
            control: "untreated control".into(),
            compare: Compare::Lnrr,
            ..gold("fresh yield", t, c)
        };
        // The sheet's means are the paper's divided by 10; the ratio is the same.
        let sheet = [
            crop("None 1", 4.023, 3.295),
            crop("None 0.58", 3.711, 3.295),
        ];
        let rows = [
            row("Tuber yield", "CH-1 200 mg/ha", "34.92", "32.95"),
            row("Tuber yield", "CHH 558 mg/ha", "40.23", "32.95"),
            row("Tuber yield", "CHH 325 mg/ha", "37.11", "32.95"),
        ];
        for all in [false, true] {
            assert_eq!(matched_as(&sheet, &rows, all), vec![Some(1), Some(2)]);
        }
        // A trial's dose in its labels still counts.
        assert_eq!(
            matched(
                &[Gold {
                    treatment: "Drug 20 mg".into(),
                    ..gold("Pain", 1.0, 2.0)
                }],
                &[
                    row("Pain", "Drug 10 mg", "9", "9"),
                    row("Pain", "Drug 20 mg", "8", "9")
                ]
            ),
            vec![Some(1)]
        );
    }

    /// With a count empty, a printed SD is missing for pooling, and right when scored alone; the
    /// count is missing either way, and an SE is never scored alone.
    #[test]
    fn a_printed_sd_is_scored_alone_when_a_count_is_empty() {
        let g = Gold {
            t_sd: Some(82.0),
            c_sd: Some(75.0),
            t_n: Some(30.0),
            ..gold("Volume of drainage", 187.9, 230.8)
        };
        let mut r = row("Volume of drainage", "Drain", "187.9", "230.8");
        r.spread_type = larch_agent::meta_analysis::extract::SpreadType::Sd;
        let cited = |v: &str| {
            serde_json::from_value(serde_json::json!({"value": v, "page": 3,
            "quote": v}))
            .unwrap()
        };
        (r.treatment_spread, r.control_spread) = (Some(cited("82")), Some(cited("75")));
        let get = |r: &Row, alone: bool, name: &str| {
            let marks = marks_as(&g, r, alone);
            marks.into_iter().find(|(f, _)| *f == name).map(|(_, m)| m)
        };
        assert_eq!(get(&r, false, "t_sd"), Some(Mark::Missing));
        assert_eq!(get(&r, true, "t_sd"), Some(Mark::Right));
        assert_eq!(get(&r, true, "c_sd"), Some(Mark::Right));
        assert_eq!(get(&r, true, "t_n"), Some(Mark::Missing));
        r.spread_type = larch_agent::meta_analysis::extract::SpreadType::Se;
        assert_eq!(get(&r, true, "t_sd"), Some(Mark::Missing));
    }

    /// A crop gold row with two other defensible answers: the dry yield, which a row must name,
    /// and plots as the replicates, which needs no name.
    fn with_alts() -> Gold {
        let alt = |choice: &str, label: &[&str], t: f64, c: f64, n: f64| Alt {
            choice: choice.into(),
            label: label.iter().map(|w| w.to_string()).collect(),
            t_mean: Some(t),
            t_sd: None,
            t_n: Some(n),
            c_mean: Some(c),
            c_sd: None,
            c_n: Some(n),
        };
        Gold {
            treatment: "Kelpak".into(),
            control: "untreated control".into(),
            compare: Compare::Lnrr,
            t_n: Some(4.0),
            c_n: Some(4.0),
            alts: vec![
                alt("dry yield", &["dry"], 1.2, 1.0, 4.0),
                alt("plots as replicates", &[], 4.0, 3.0, 12.0),
            ],
            ..gold("fresh yield", 4.0, 3.0)
        }
    }

    /// The row as the model gave it, with each arm's count.
    fn crop_row(outcome: &str, t: &str, c: &str, n: &str) -> Row {
        let mut r = row(outcome, "Kelpak", t, c);
        r.control = "untreated control".into();
        let cited = |v: &str| {
            serde_json::from_value(serde_json::json!({"value": v, "page": 3,
            "quote": v}))
            .unwrap()
        };
        (r.treatment_n, r.control_n) = (Some(cited(n)), Some(cited(n)));
        r
    }

    /// A defensible other answer counts only when the row names it, all of a row's fields are
    /// judged against one answer, and a tie goes to the published answer (crop-key/RULES.md).
    #[test]
    fn an_other_answer_counts_only_named_and_whole() {
        let g = with_alts();
        let right = |m: &[(&str, Mark)]| m.iter().filter(|(_, m)| *m == Mark::Right).count();
        // The published answer: no alternative, all right.
        let (alt, m) = answered(&g, &crop_row("Yield", "4.0", "3.0", "4"), &[]);
        assert_eq!((alt, right(&m)), (None, 3));
        // The dry yield's ratio, named: right through the dry answer.
        let (alt, m) = answered(&g, &crop_row("Dry yield", "1.2", "1.0", "4"), &[]);
        assert_eq!((alt, right(&m)), (Some(0), 3));
        // The same numbers, unnamed: judged against the published answer, the ratio wrong.
        let (alt, m) = answered(&g, &crop_row("Yield", "1.2", "1.0", "4"), &[]);
        assert_eq!((alt, m[2]), (None, ("lnrr", Mark::Wrong)));
        // Plots as replicates need no name.
        let (alt, m) = answered(&g, &crop_row("Yield", "4.0", "3.0", "12"), &[]);
        assert_eq!((alt, right(&m)), (Some(1), 3));
        // The dry ratio with the plots' count mixes two choices: never all right.
        let (_, m) = answered(&g, &crop_row("Dry yield", "1.2", "1.0", "12"), &[]);
        assert!(right(&m) < 3);
        // A failed quote on a mean leaves the dry answer's ratio wrong.
        let failed = Problem::Receipt {
            field: "treatment_mean",
            value: "1.2".into(),
            page: 3,
            receipt: larch_agent::meta_analysis::extract::Receipt::NotInQuote,
        };
        let (_, m) = answered(&g, &crop_row("Dry yield", "1.2", "1.0", "4"), &[failed]);
        assert_eq!(m[2], ("lnrr", Mark::Wrong));
        // The scored fields carry the answer they were judged against, and the tally counts them.
        let rows = [crop_row("Dry yield", "1.2", "1.0", "4")];
        let on = scored(std::slice::from_ref(&g), &rows, &[vec![]]);
        assert!(on.iter().all(|s| s.alt == Some(0) && s.mark == Mark::Right));
    }

    /// A gold row with no other answers is scored as before, and its JSON has no "alts".
    #[test]
    fn a_key_without_other_answers_scores_as_before() {
        let g = Gold {
            alts: Vec::new(),
            ..with_alts()
        };
        let r = crop_row("Dry yield", "1.2", "1.0", "12");
        assert_eq!(marks(&g, &r), marks_as(&g, &r, sd_alone()));
        assert!(!serde_json::to_string(&g).unwrap().contains("alts"));
        let read: Gold = serde_json::from_str(&serde_json::to_string(&g).unwrap()).unwrap();
        assert!(read.alts.is_empty());
    }

    #[test]
    fn plurals_match_their_singular() {
        assert_eq!(words("Sugars quiz scores"), words("sugar quiz score"));
        assert_eq!(words("B cells"), vec!["b", "cell"]);
        assert_eq!(words("grass mass"), vec!["grass", "mass"]);
    }

    /// A crop gold row with its ratio, its arms as a review sheet names them.
    fn ratio_gold(treatment: &str, outcome: &str, t: f64, c: f64) -> Gold {
        Gold {
            treatment: treatment.into(),
            control: "untreated control".into(),
            compare: Compare::Lnrr,
            ..gold(outcome, t, c)
        }
    }

    /// `row` with a time point.
    fn row_at(outcome: &str, when: &str, t: &str, c: &str) -> Row {
        Row {
            time_point: Some(when.into()),
            ..row(outcome, "Laser", t, c)
        }
    }

    /// Chosen all at once, two gold rows whose labels fit two model rows alike both get the row
    /// whose ratio is right, though the first gold row's ratio is also right, by chance, on the
    /// row the second needs. Taken best first, the first took that row and left the second the
    /// row whose ratio is wrong (Mac, practice ps01, root yield, runs 19 and 21).
    #[test]
    fn rows_chosen_together_give_each_gold_row_its_right_row() {
        let sheet = [
            ratio_gold("laser 1", "root yield", 20.0, 10.0),
            ratio_gold("laser 3", "root yield", 20.1, 10.0),
        ];
        // Row 0's ratio (2.005) is within 0.01 of both gold rows', row 1's (1.985) of the first's.
        let rows = [
            row("Yield of roots", "laser single", "20.05", "10"),
            row("Yield of roots", "laser triple", "19.85", "10"),
        ];
        assert_eq!(matched_as(&sheet, &rows, false), vec![Some(0), Some(1)]);
        assert_eq!(matched_as(&sheet, &rows, true), vec![Some(1), Some(0)]);
    }

    /// Chosen all at once, a right value never makes up for a label: with two model rows' values
    /// swapped, each gold row still gets the row of its own outcome, and its values are wrong.
    /// With the values where they belong, all are right.
    #[test]
    fn swapped_values_are_scored_wrong() {
        let sheet = [
            ratio_gold("inoculated", "plant height", 20.0, 10.0),
            ratio_gold("inoculated", "root length", 9.0, 3.0),
        ];
        let right = [
            row("Plant height", "inoculated", "20", "10"),
            row("Root length", "inoculated", "9", "3"),
        ];
        let swapped = [
            row("Plant height", "inoculated", "9", "3"),
            row("Root length", "inoculated", "20", "10"),
        ];
        for (rows, want) in [(&right, Mark::Right), (&swapped, Mark::Wrong)] {
            let pairs = matched_as(&sheet, rows, true);
            assert_eq!(pairs, vec![Some(0), Some(1)]);
            for (g, i) in sheet.iter().zip(pairs) {
                assert_eq!(marks(g, &rows[i.unwrap()]), vec![("lnrr", want)]);
            }
        }
        // The rows' labels swapped instead of their values: the same.
        let relabelled = [
            row("Root length", "inoculated", "20", "10"),
            row("Plant height", "inoculated", "9", "3"),
        ];
        let pairs = matched_as(&sheet, &relabelled, true);
        assert_eq!(pairs, vec![Some(1), Some(0)]);
        for (g, i) in sheet.iter().zip(pairs) {
            assert_eq!(
                marks(g, &relabelled[i.unwrap()]),
                vec![("lnrr", Mark::Wrong)]
            );
        }
    }

    /// Chosen all at once, a model row's time point is among its labels, its ordinal read as a
    /// number: a gold row's "at 42 days" takes the "42nd day" row, not the earlier day's, though
    /// both rows' values are wrong and their outcomes alike.
    #[test]
    fn a_time_point_of_its_own_is_a_label() {
        let sheet = [ratio_gold("laser", "plant height at 42 days", 30.0, 20.0)];
        let rows = [
            row_at("Plant height", "21st day", "11", "10"),
            row_at("Plant height", "42nd day", "32", "20"),
        ];
        assert_eq!(matched_as(&sheet, &rows, false), vec![Some(0)]);
        assert_eq!(matched_as(&sheet, &rows, true), vec![Some(1)]);
        assert_eq!(ordinal("42nd".into()), "42");
        assert_eq!(ordinal("1st".into()), "1");
        for same in ["and", "nd", "4x", "h2nd"] {
            assert_eq!(ordinal(same.into()), same);
        }
    }

    /// Chosen all at once, "leaf" matches "leaves": a gold leaf yield takes the leaf row, though
    /// the root row's ratio is right by chance; best first, the root row won on its value.
    #[test]
    fn a_leaf_is_its_leaves() {
        let sheet = [ratio_gold("laser", "leaf yield", 20.0, 10.0)];
        let rows = [
            row("Yield of roots", "laser", "20", "10"),
            row("Yield of leaves", "laser", "25", "10"),
        ];
        assert_eq!(matched_as(&sheet, &rows, false), vec![Some(0)]);
        assert_eq!(matched_as(&sheet, &rows, true), vec![Some(1)]);
        assert!(f_plural("leaf", "leave") && f_plural("knive", "knife"));
        assert!(
            !f_plural("leaf", "root") && !f_plural("leaf", "leaf") && !f_plural("wave", "wave")
        );
    }

    /// The Hungarian method takes the pairs whose weights sum to the most, where the heaviest
    /// pair first would not: 4 + 4 over 5 + 1. A model row no gold row fits stays unused.
    #[test]
    fn the_assignment_sums_to_the_most() {
        assert_eq!(hungarian(&[vec![5, 4], vec![4, 1]]), vec![1, 0]);
        let pairs = [((1, 0, 0, 0), 0, 0), ((1, 0, 1, 0), 0, 1)];
        assert_eq!(all_at_once(1, 3, &pairs), vec![Some(1)]);
        assert_eq!(all_at_once(2, 1, &pairs[..1]), vec![Some(0), None]);
        assert_eq!(all_at_once(0, 0, &[]), Vec::<Option<usize>>::new());
    }
}
