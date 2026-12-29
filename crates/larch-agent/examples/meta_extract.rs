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
//! t_mean, t_sd, t_n, c_mean, c_sd, c_n (null where unknown).
//!
//! usage: meta_extract <manifest.jsonl> --model <gguf> [--out <dir>] [--limit <papers>]
//!        [--skip <papers>] [--part <name>] [--text pdf|clean] [--max-context <tokens>]
//!        [--workers <n>] [--gpu] [--thinking <tokens>] [--set <knob=value>]... [--serve <url>]
//!        [--seed <n>] [--tables] [--prompts-only] [--no-format]
//!
//! `--pair <audit.jsonl> <audit.jsonl>` loads no model: it takes the final rows of two finished
//! runs as two readings of each paper (`run::two_readings`) and scores the first run's rows
//! alone (checks off) against both together, each value they give otherwise and each row only
//! one gives flagged (checks on). The manifest and `--text` give the pages the checks read.
//!
//! `--no-format` sends a thinking-off turn with no `response_format`, so the model writes its
//! JSON list freely and the reply is read as a thinking turn's is. Qwen 4 needs it: it opens a
//! JSON answer with a ```` ```json ```` fence, the server's `response_format` holds the reply to
//! `[` first, and m18 then answered `[]` for every crop paper (Mac, 28 Dec). The in-process
//! grammar (`ask_docs::list_grammar`) allows the fence; revisit when the server's does.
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
    time::{Duration, Instant},
};

use anyhow::{Context, bail};
use larch::{Finish, Timings, Usage};
use larch_agent::{
    meta_analysis::{
        Printed,
        effect::{Arms, Effect, log_response_ratio},
        extract::{Problem, Row, row_schema},
        pool::{Pooled, Tau2, Test, random_effects},
        run::{self, Extracted, Paper},
    },
    workers::{Answer, Workers},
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

/// A cited value as a number, when it is one.
fn num(c: &Option<larch_agent::meta_analysis::extract::Cited>) -> Option<f64> {
    c.as_ref()
        .and_then(|c| Printed::parse(c.value.trim()))
        .map(|p| p.value)
}

/// Each scored field of `gold` as `row` gives it, by name.
fn marks(gold: &Gold, row: &Row) -> Vec<(&'static str, Mark)> {
    let converted = run::converted(row).ok();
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
                ("t_sd", gold.t_sd, converted.map(|c| c.treatment.1), SD_TOL),
                ("c_sd", gold.c_sd, converted.map(|c| c.control.1), SD_TOL),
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

/// For each gold row, the model row it is scored against (each used once). Each pair is ranked
/// by the words its outcomes share, then the shared words of treatment and control, then the
/// right values, then the right counts, and the best pairs are taken first, so an early gold row
/// cannot take a later one's better match. A pair with no right field and no shared word is never
/// taken. Outcome words go first because counts and even values repeat across a paper's rows:
/// matched by right fields first, a paper's gold "B cells" row took the model's tocopherol row,
/// which shared only n = 30, and its values counted as wrong (Mac, 28 Dec). A crop gold row's
/// generic labels ("biostimulant 1", "fresh yield") leave the values to decide.
fn matched(gold: &[Gold], rows: &[Row]) -> Vec<Option<usize>> {
    let shared = |a: &str, b: &str| {
        let have = words(b);
        words(a).iter().filter(|w| have.contains(w)).count()
    };
    let mut pairs = Vec::new();
    for (k, g) in gold.iter().enumerate() {
        for (i, r) in rows.iter().enumerate() {
            let marks = marks(g, r);
            let right = |counts: bool| {
                (marks.iter())
                    .filter(|(f, m)| *m == Mark::Right && f.ends_with("_n") == counts)
                    .count()
            };
            let outcome = shared(&g.outcome, &r.outcome);
            let arms = shared(
                &format!("{} {}", g.treatment, g.control),
                &format!("{} {}", r.treatment, r.control),
            );
            let rank = (outcome, arms, right(false), right(true));
            if rank != (0, 0, 0, 0) {
                pairs.push((rank, k, i));
            }
        }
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
        | Problem::QuoteLoose { field: f }
        | Problem::ReadersDiffer { field: f, .. }
        | Problem::ReadingsDiffer { field: f, .. } => from.contains(f),
        Problem::SpreadNamed { .. } | Problem::SdRatio => from.contains(&"spread_type"),
        Problem::PMismatch { .. } | Problem::OneReading => true,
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
        out.extend(marks(g, row).into_iter().map(|(field, mark)| Scored {
            gold: j,
            row: at,
            field,
            mark,
            sure: found.iter().any(|p| p.sure() && bears_on(p, field)),
            flagged: found.iter().any(|p| bears_on(p, field)),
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
    for &Scored { mark, flagged, .. } in on {
        match mark {
            Mark::Right => {
                t.right_on += 1;
                t.right_on_flagged += usize::from(flagged);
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
    format!(
        "{name}: {} gold fields, {} rows given (final {})\n\
         checks off: right {} ({}), wrong {} ({}), all unflagged\n\
         checks on:  right {} ({}), wrong {} ({}), wrong and unflagged {} ({}), right but \
         flagged {}\n\
         first answers: the checks saw {} of {} wrong fields ({}), and raised {} false alarms \
         on {} right fields ({})\n",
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
#[derive(Clone, Debug, Default, Serialize)]
struct TurnStat {
    seconds: f64,
    prompt_tokens: u32,
    completion_tokens: u32,
    /// Tokens of `reasoning_content`, as the tokenizer counts them.
    thinking_tokens: usize,
    finish_reason: String,
    max_tokens: u32,
    /// The reply's text as the server sent it (its thinking left out).
    reply: String,
    /// The thinking the server sent beside the reply, to tell long thinking from a loop when a
    /// turn thinks to its limit.
    thinking: String,
}

/// One model turn over HTTP: `messages` to `url`'s /v1/chat/completions, as an `Answer`.
/// Thinking off, it is greedy, and with `format` `response_format` holds the reply to a list of
/// rows. Thinking on, it samples as the model card says for thinking (seeded with `seed`), with
/// no `response_format`, because the server renders a JSON answer with thinking off.
fn turn(
    url: &str,
    messages: &[serde_json::Value],
    (thinking, format): (bool, bool),
    (max_tokens, seed): (u32, u64),
    count: &dyn Fn(&str) -> usize,
) -> anyhow::Result<(Answer, TurnStat)> {
    let mut body = serde_json::json!({
        "model": "local",
        "messages": messages,
        "stream": false,
        "max_tokens": max_tokens,
    });
    match thinking {
        false => {
            body["reasoning_effort"] = "none".into();
            body["temperature"] = 0.into();
            body["seed"] = 0.into();
            if format {
                body["response_format"] = serde_json::json!({
                    "type": "json_schema",
                    "json_schema": {"name": "rows", "schema": {"type": "array", "items": row_schema()}},
                });
            }
        }
        true => {
            body["chat_template_kwargs"] = serde_json::json!({"enable_thinking": true});
            for (k, v) in [
                ("temperature", 1.0),
                ("top_p", 0.95),
                ("min_p", 0.0),
                ("presence_penalty", 0.0),
            ] {
                body[k] = v.into();
            }
            // An integer: the server refuses top_k 20.0 (Mac, arm C, 28 Dec).
            body["top_k"] = 20.into();
            body["seed"] = seed.into();
        }
    }
    let agent = ureq::AgentBuilder::new()
        .timeout_read(Duration::from_secs(4 * 3600))
        .build();
    let url = format!("{}/v1/chat/completions", url.trim_end_matches('/'));
    let start = Instant::now();
    // A refusal's reason is in its body, which ureq's error leaves out: keep it in the error.
    let reply = match (agent.post(&url))
        .set("Content-Type", "application/json")
        .send_string(&serde_json::to_string(&body)?)
    {
        Ok(r) => r.into_string()?,
        Err(ureq::Error::Status(code, r)) => {
            let why = r.into_string().unwrap_or_default();
            anyhow::bail!("{url}: status code {code}: {}", why.trim());
        }
        Err(e) => return Err(e.into()),
    };
    let reply: serde_json::Value = serde_json::from_str(&reply)?;
    let choice = &reply["choices"][0];
    let text = choice["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let reasoning = choice["message"]["reasoning_content"]
        .as_str()
        .unwrap_or("");
    let tokens = |k: &str| reply["usage"][k].as_u64().unwrap_or(0) as u32;
    let finish = choice["finish_reason"].as_str().unwrap_or("").to_owned();
    let stat = TurnStat {
        seconds: start.elapsed().as_secs_f64(),
        prompt_tokens: tokens("prompt_tokens"),
        completion_tokens: tokens("completion_tokens"),
        thinking_tokens: count(reasoning),
        finish_reason: finish.clone(),
        max_tokens,
        reply: text.clone(),
        thinking: reasoning.to_owned(),
    };
    let answer = Answer {
        session: 0,
        text,
        finish: match finish.as_str() {
            "length" => Finish::Length,
            _ => Finish::Eos,
        },
        usage: Usage {
            prompt_tokens: stat.prompt_tokens,
            completion_tokens: stat.completion_tokens,
            cached_tokens: 0,
        },
        timings: Timings::default(),
        thinking: (!reasoning.is_empty()).then(|| reasoning.to_owned()),
    };
    Ok((answer, stat))
}

/// The most tokens a thinking turn may take: what `ctx` leaves after `used`, less 512 for the
/// template, and at most 16,000 (the 16 GB setup's room for thinking and answer).
const THINK_TURN_TOKENS: u32 = 16_000;

/// `paper` read over HTTP as `run::extract` reads it in process: one turn, and one feedback turn
/// on its sure failures. Its pages are sized as a thinking-off run sizes them, so both arms read
/// the same text; the server sends no thinking back in the history, so a thinking turn has what
/// is left of `ctx`.
fn over_http(
    url: &str,
    paper: &Paper,
    ctx: u32,
    (options, seed, format): (run::Options, u64, bool),
    count: &dyn Fn(&str) -> usize,
) -> anyhow::Result<(Extracted, Vec<TurnStat>)> {
    let answer = run::answer_tokens(ctx);
    let pages = run::page_tokens(ctx, count(run::SYSTEM) as u32, 0);
    let (prompt, cut) = run::prompt(paper, pages, count);
    let mut messages = vec![
        serde_json::json!({"role": "system", "content": run::SYSTEM}),
        serde_json::json!({"role": "user", "content": prompt}),
    ];
    let thinking = options.thinking > 0;
    let max = |messages: &[serde_json::Value]| -> u32 {
        if !thinking {
            return answer;
        }
        let used: usize = (messages.iter())
            .map(|m| count(m["content"].as_str().unwrap_or("")) + 8)
            .sum();
        THINK_TURN_TOKENS.min(ctx.saturating_sub(used as u32 + 512))
    };
    let (mut answers, mut stats, mut error) = (Vec::new(), Vec::new(), None);
    match turn(
        url,
        &messages,
        (thinking, format),
        (max(&messages), seed),
        count,
    ) {
        Ok((first, stat)) => {
            let feedback = options
                .feedback
                .then(|| run::retry_for(paper, &first))
                .flatten();
            messages.push(serde_json::json!({"role": "assistant", "content": first.text}));
            answers.push(first);
            stats.push(stat);
            if let Some(feedback) = feedback {
                messages.push(serde_json::json!({"role": "user", "content": feedback}));
                match turn(
                    url,
                    &messages,
                    (thinking, format),
                    (max(&messages), seed),
                    count,
                ) {
                    Ok((again, stat)) => {
                        answers.push(again);
                        stats.push(stat);
                    }
                    Err(e) => error = Some(e.to_string()),
                }
            }
        }
        Err(e) => error = Some(e.to_string()),
    }
    let mut x = run::judged(paper, cut, &answers, None);
    if let Some(e) = error {
        eprintln!("{}: {e}", x.paper);
        x.error.get_or_insert(e);
    }
    let secs: f64 = stats.iter().map(|s| s.seconds).sum();
    eprintln!(
        "{}: {} rows, {} turns, {secs:.0} s, {} tokens out",
        x.paper,
        x.rows.len(),
        stats.len(),
        x.generated_tokens
    );
    Ok((x, stats))
}

/// Each paper's final rows in a finished run's audit, by paper.
fn final_rows(audit: &Path) -> anyhow::Result<BTreeMap<String, Vec<Row>>> {
    let text = fs::read_to_string(audit).with_context(|| format!("reading {}", audit.display()))?;
    let mut out = BTreeMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let line: serde_json::Value = serde_json::from_str(line)?;
        let x = &line["extracted"];
        let paper = x["paper"]
            .as_str()
            .context("an audit line without its paper")?;
        let rows: Vec<Row> = serde_json::from_value(x["rows"].clone())?;
        out.insert(paper.to_owned(), rows);
    }
    Ok(out)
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
                 [--prompts-only] [--no-format] [--pair <audit.jsonl> <audit.jsonl>]";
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
    let mut format = true;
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
            "--no-format" => format = false,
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
        let extracted: Vec<Extracted> = (papers.iter())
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
                }
            })
            .collect();
        let seconds = start.elapsed().as_secs_f64();
        return report(
            &out,
            &extracted,
            &golds,
            &BTreeMap::new(),
            (&model, "two readings", clean, thinking),
            (seconds, 0),
        );
    }

    let arch = arch_of(&model)?;
    let family = larch_agent::parse::family_for(&arch, None);
    let options = run::Options {
        feedback: true,
        thinking,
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
        let pages = run::page_tokens(max_context, count(run::SYSTEM) as u32, 0);
        for p in &papers {
            let (prompt, _) = run::prompt(p, pages, &count);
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
            for p in &papers {
                let (x, stats) = over_http(url, p, max_context, (options, seed, format), &count)?;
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
        let t = tally(&off, &on, x);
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
        assert_eq!(matched(&gold, &rows), vec![Some(1), Some(0)]);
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
        assert_eq!(matched(&gold, &rows), vec![Some(1), Some(0)]);
    }

    #[test]
    fn plurals_match_their_singular() {
        assert_eq!(words("Sugars quiz scores"), words("sugar quiz score"));
        assert_eq!(words("B cells"), vec!["b", "cell"]);
        assert_eq!(words("grass mass"), vec!["grass", "mass"]);
    }
}
