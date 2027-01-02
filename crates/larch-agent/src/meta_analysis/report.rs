//! The report a person reads after a run: the question, the pooled effect over every row code can
//! convert, and each paper's rows with their values, pages and flags, the flagged rows with the
//! quote of each value so a person can check them against the paper.

use std::fmt::Write;

use super::{
    Invalid, Printed,
    convert::{Reported, pooled_cv},
    effect::{Arms, Effect, log_response_ratio},
    extract::{Cited, Measure, Problem, Row, cited, flag, label},
    pool::{Clustered, Pooled, Tau2, Test, clustered, random_effects},
    run::{Extracted, converted},
};

/// A row that goes into an outcome's pool: the paper it comes from, its place in that paper's
/// rows, and whether it has a sure problem, which leaves it out of the main pool.
#[derive(Clone, Copy)]
struct Pooling<'a> {
    paper: usize,
    index: usize,
    row: &'a Row,
    sure: bool,
}

/// The outcome a row is pooled under: its name in lower case, with its spaces as one.
fn outcome_key(r: &Row) -> String {
    r.outcome
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// The rows of `papers` that give an effect (`pool_row`), by outcome (`outcome_key`), each
/// outcome with the name its first row gives it, in the order the papers give them. Each outcome
/// is pooled on its own: one ratio over a yield and a plant height mixes them, and the system
/// prompt asks for a row for every outcome (PR 118 review, finding 3: yield alone 1.113, with
/// plant height 1.306).
fn by_outcome(papers: &[Extracted]) -> Vec<(String, Vec<Pooling<'_>>)> {
    let mut out: Vec<(String, String, Vec<Pooling>)> = Vec::new();
    for (paper, x) in papers.iter().enumerate() {
        for (index, (row, problems)) in x.rows.iter().zip(&x.problems).enumerate() {
            if pool_row(row).is_err() {
                continue;
            }
            let p = Pooling {
                paper,
                index,
                row,
                sure: problems.iter().any(Problem::sure),
            };
            let key = outcome_key(row);
            match out.iter_mut().find(|(k, _, _)| *k == key) {
                Some((_, _, rows)) => rows.push(p),
                None => out.push((key, cell(&row.outcome), vec![p])),
            }
        }
    }
    out.into_iter()
        .map(|(_, name, rows)| (name, rows))
        .collect()
}

/// For each of `rows`, how many comparisons share its control: rows of one paper whose controls
/// have the same mean, SD and count, with as many treatments as they name. One control compared
/// with several treatments (eight doses, one untreated plot) is one group, and pooled as if each
/// comparison had its own, the interval is too narrow (PR 118 review, finding 3: SE 0.0287, p
/// 0.0002, against 0.0609 and p 0.08 with the control counted once). The Cochrane Handbook
/// (23.3.4) splits the shared group: each comparison gets the control's count divided by the
/// number of comparisons that share it.
fn sharing(rows: &[Pooling]) -> Vec<usize> {
    let bits = |(m, sd, n): (f64, f64, f64)| (m.to_bits(), sd.to_bits(), n.to_bits());
    let arms: Vec<_> = (rows.iter())
        .map(|p| {
            converted(p.row)
                .ok()
                .map(|c| (bits(c.treatment), bits(c.control)))
        })
        .collect();
    (rows.iter().zip(&arms))
        .map(|(p, arm)| {
            let Some((_, control)) = arm else { return 1 };
            let mut treatments: Vec<_> = (rows.iter().zip(&arms))
                .filter(|(q, _)| q.paper == p.paper)
                .filter_map(|(_, a)| a.filter(|(_, c)| c == control).map(|(t, _)| t))
                .collect();
            treatments.sort_unstable();
            treatments.dedup();
            treatments.len().max(1)
        })
        .collect()
}

/// `p`'s effect with its control's count divided by `share` (`sharing`), as `escalc("ROM")`
/// gives it with that count.
fn shared_effect(p: &Pooling, share: usize) -> Option<Effect> {
    let effect = pool_row(p.row).ok()?;
    if share <= 1 {
        return Some(effect);
    }
    let c = converted(p.row).ok()?;
    let ((m1, sd1, n1), (m2, sd2, n2)) = (c.treatment, c.control);
    log_response_ratio(&Arms {
        m1,
        sd1,
        n1,
        m2,
        sd2,
        n2: n2 / share as f64,
    })
    .ok()
}

/// One outcome's pool: the fit, its interval clustered by paper when its rows come from two
/// papers or more, how many papers its rows come from, and how many rows share a control.
struct Pool {
    fit: Pooled,
    by_paper: Option<Clustered>,
    papers: usize,
    shared: usize,
}

/// The log response ratio, ln(treatment mean / control mean), of `rows` pooled by REML with a z
/// test and a 95% interval (metafor's `rma` defaults), each shared control's count split
/// (`sharing`), and the interval clustered by paper (`pool::clustered`): rows of one paper share
/// a site, a year or a control, so they are not independent. It suits outcomes measured on a
/// ratio scale with positive means, such as yields.
fn pool(rows: &[Pooling]) -> Result<Pool, Invalid> {
    let share = sharing(rows);
    let (effects, paper): (Vec<Effect>, Vec<usize>) = (rows.iter().zip(&share))
        .filter_map(|(p, &s)| Some((shared_effect(p, s)?, p.paper)))
        .unzip();
    let fit = random_effects(&effects, Tau2::Reml, Test::Wald, 0.95)?;
    let by_paper = clustered(&effects, &paper, &fit, 0.95).ok();
    let mut papers = paper.clone();
    papers.sort_unstable();
    papers.dedup();
    Ok(Pool {
        fit,
        by_paper,
        papers: papers.len(),
        shared: share.iter().filter(|&&s| s > 1).count(),
    })
}

/// The rows of `rows` with no sure problem: the main pool's.
fn checked<'a>(rows: &[Pooling<'a>]) -> Vec<Pooling<'a>> {
    rows.iter().filter(|p| !p.sure).copied().collect()
}

/// "1 paper" or "3 papers".
fn papers_text(n: usize) -> String {
    match n {
        1 => "1 paper".to_owned(),
        n => format!("{n} papers"),
    }
}

/// The row's log response ratio for the pool, or why it is left out. A ratio with no sampling
/// variance (both arms print a spread of 0) is left out: it cannot be weighted, and pooling it
/// would stop the whole pool.
fn pool_row(r: &Row) -> Result<Effect, String> {
    match converted(r) {
        Ok(c) => match c.lnrr {
            Some((yi, vi)) if vi > 0.0 && vi.is_finite() && yi.is_finite() => Ok(Effect { yi, vi }),
            Some(_) => {
                Err("both arms' spreads are 0, so the row has no variance to weight it".into())
            }
            None => Err(match r.measure {
                None | Some(Measure::Mean | Measure::Adjusted) => "a mean is not positive",
                Some(Measure::Change) => "the means are changes from baseline",
                Some(Measure::Percent) => "the values are percents",
                Some(Measure::Median) => "the values are medians",
                Some(Measure::Other) => "the values are not each arm's mean",
            }
            .into()),
        },
        Err(why) => Err(why.into()),
    }
}

/// The choices the rows of a paper show Larch made where a question leaves them open: the time
/// points, the measures and the spreads it took, each once, so a person sees them without reading
/// every row (NJ, 31 Dec: with no full protocol Larch uses its own judgement and says so).
fn took(out: &mut String, rows: &[Row]) {
    fn once(seen: &mut Vec<String>, v: String) {
        if !v.is_empty() && !seen.contains(&v) {
            seen.push(v);
        }
    }
    let name = |v: serde_json::Value| v.as_str().unwrap_or_default().to_owned();
    let (mut times, mut measures, mut spreads) = (Vec::new(), Vec::new(), Vec::new());
    for r in rows {
        once(
            &mut times,
            r.time_point.as_deref().unwrap_or("").trim().to_owned(),
        );
        let m = r.measure.unwrap_or(Measure::Mean);
        once(
            &mut measures,
            serde_json::to_value(m).map(name).unwrap_or_default(),
        );
        once(
            &mut spreads,
            serde_json::to_value(r.spread_type)
                .map(name)
                .unwrap_or_default(),
        );
    }
    let mut parts = Vec::new();
    if !times.is_empty() {
        parts.push(format!("time point {}", times.join("; ")));
    }
    parts.push(format!("values {}", measures.join(", ")));
    parts.push(format!("spread {}", spreads.join(", ")));
    let _ = writeln!(out, "Larch took: {}.\n", cell(&parts.join("; ")));
}

/// One arm's value as "5.42 ± 0.31 (n 4)", with what the paper does not give left out.
fn arm(mean: &Option<Cited>, spread: &Option<Cited>, n: &Option<Cited>) -> String {
    let v = |c: &Option<Cited>| c.as_ref().map(|c| c.value.trim().to_owned());
    let mut out = v(mean).unwrap_or_else(|| "none".into());
    if let Some(s) = v(spread) {
        let _ = write!(out, " ± {s}");
    }
    if let Some(n) = v(n) {
        let _ = write!(out, " (n {n})");
    }
    out
}

/// The pages a row's values come from, as "7" or "6, 7".
fn pages(row: &Row) -> String {
    let mut pages: Vec<u32> = (super::extract::cited(row).into_iter())
        .filter_map(|(_, c)| Some(c?.page))
        .collect();
    pages.sort_unstable();
    pages.dedup();
    let pages: Vec<String> = pages.iter().map(u32::to_string).collect();
    pages.join(", ")
}

/// A table cell: one line, with the table's own bars escaped, and the brackets and angle
/// brackets a link, an image or HTML starts with, so a paper's text shows as text and does
/// nothing.
fn cell(text: &str) -> String {
    let mut out = String::new();
    for c in text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
    {
        if matches!(c, '|' | '[' | ']' | '<' | '>' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// `text` as inline code on one line: its whitespace as single spaces, between runs of
/// backticks longer than any it holds (CommonMark 0.31, 6.1 Code spans), so a quote's links,
/// images and line breaks show as the paper's words and do not act (PR 118 review, finding 14).
fn code(text: &str) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return "(none)".into();
    }
    let longest = (text.split(|c| c != '`')).map(str::len).max().unwrap_or(0);
    let fence = "`".repeat(longest + 1);
    let pad = match text.starts_with('`') || text.ends_with('`') {
        true => " ",
        false => "",
    };
    format!("{fence}{pad}{text}{pad}{fence}")
}

/// What a reader must know before using an outcome's pool: the rows left out of it for a sure
/// problem (a value not found where its quote says, or a failed check), with the pool with them,
/// and the time points pooled together when there are more than one. A value that is nowhere in
/// its paper gave a ratio of 11.111 and was pooled, its cell saying "yes" (PR 118 review, finding
/// 2): the main pool leaves such rows out, as a sensitivity analysis (Cochrane Handbook 10.14).
fn pool_notes(out: &mut String, rows: &[Pooling]) {
    let left = rows.iter().filter(|p| p.sure).count();
    if left > 0 {
        let _ = write!(
            out,
            "{left} of these {} rows {} a sure problem (Check \"must\" in each paper's table) and \
             {} left out of this pool. ",
            rows.len(),
            if left == 1 { "has" } else { "have" },
            if left == 1 { "is" } else { "are" },
        );
        match pool(rows) {
            Ok(p) => {
                let _ = write!(
                    out,
                    "With {}: {:.4} ({:.4} to {:.4}), a ratio of {:.3}, from {} rows",
                    if left == 1 { "it" } else { "them" },
                    p.fit.estimate,
                    p.fit.ci_lower,
                    p.fit.ci_upper,
                    p.fit.estimate.exp(),
                    p.fit.k
                );
                if let Some(c) = p.by_paper {
                    let _ = write!(
                        out,
                        "; clustered by paper {:.4} to {:.4}",
                        c.ci_lower, c.ci_upper
                    );
                }
                out.push_str(".\n\n");
            }
            Err(why) => {
                let _ = writeln!(out, "With them nothing pools: {why}.\n");
            }
        }
    }
    let times: std::collections::BTreeSet<String> = (checked(rows).iter())
        .filter_map(|p| p.row.time_point.as_deref())
        .map(|t| {
            t.split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
        })
        .collect();
    if times.len() > 1 {
        let _ = writeln!(
            out,
            "The pool mixes {} time points; rows of one trial at several dates count it more \
             than once.\n",
            times.len()
        );
    }
}

/// A row that code cannot convert but whose means and counts are printed: (m1, n1, m2, n2), for
/// [`filled`]. Its means must be each arm's own and positive, as for a response ratio.
fn bare(r: &Row) -> Option<(f64, f64, f64, f64)> {
    if converted(r).is_ok() || !matches!(r.measure, None | Some(Measure::Mean | Measure::Adjusted))
    {
        return None;
    }
    let num = |c: &Option<Cited>| Printed::parse(c.as_ref()?.value.trim()).map(|p| p.value);
    let count = |c: &Option<Cited>| num(c).filter(|n| *n >= 1.0 && n.fract() == 0.0);
    let (m1, n1, m2, n2) = (
        num(&r.treatment_mean)?,
        count(&r.treatment_n)?,
        num(&r.control_mean)?,
        count(&r.control_n)?,
    );
    (m1 > 0.0 && m2 > 0.0).then_some((m1, n1, m2, n2))
}

/// The pool with the rows that print no usable spread ([`bare`]) given one, the "all-cases"
/// way of Nakagawa et al. (2023, Ecology Letters, equation 7): every row's variance is
/// CV̄₁²/n₁ + CV̄₂²/n₂, with CV̄ the size-weighted mean CV (SD / mean) of each group over the
/// rows that print a spread (`convert::pooled_cv`), as metafor's `escalc(measure = "ROM",
/// vtype = "AV")` gives it. A row with its own SD keeps its own bias-corrected ratio; a filled
/// row's ratio is corrected with CV̄. Only `outcome`'s rows (`outcome_key`) with no sure problem
/// are used. Returns the fit, its interval clustered by paper, and how many rows were filled;
/// `None` when no row is filled.
#[allow(clippy::type_complexity)]
fn filled(
    papers: &[Extracted],
    outcome: &str,
) -> Option<Result<(Pooled, Option<Clustered>, usize), Invalid>> {
    let mut complete = Vec::new();
    let mut missing = Vec::new();
    for (i, x) in papers.iter().enumerate() {
        for (r, problems) in x.rows.iter().zip(&x.problems) {
            if outcome_key(r) != outcome || problems.iter().any(Problem::sure) {
                continue;
            }
            if let (Ok(e), Ok(c)) = (pool_row(r), converted(r)) {
                complete.push((i, e, c.treatment, c.control));
            } else if let Some(b) = bare(r) {
                missing.push((i, b));
            }
        }
    }
    if missing.is_empty() {
        return None;
    }
    let group =
        |pick: fn(&(usize, Effect, (f64, f64, f64), (f64, f64, f64))) -> (f64, f64, f64)| {
            let arms: Vec<Reported> = (complete.iter())
                .map(|r| {
                    let (mean, sd, n) = pick(r);
                    Reported { sd, mean, n }
                })
                .collect();
            pooled_cv(&arms)
        };
    let cvs = group(|r| r.2).and_then(|cv1| Ok((cv1, group(|r| r.3)?)));
    Some(cvs.and_then(|(cv1, cv2)| {
        let (a, b) = (cv1 * cv1, cv2 * cv2);
        let mut effects = Vec::new();
        let mut paper = Vec::new();
        for (i, e, t, c) in &complete {
            effects.push(Effect {
                yi: e.yi,
                vi: a / t.2 + b / c.2,
            });
            paper.push(*i);
        }
        for (i, (m1, n1, m2, n2)) in &missing {
            effects.push(Effect {
                yi: (m1 / m2).ln() + (a / n1 - b / n2) / 2.0,
                vi: a / n1 + b / n2,
            });
            paper.push(*i);
        }
        let fit = random_effects(&effects, Tau2::Reml, Test::Wald, 0.95)?;
        let by_paper = clustered(&effects, &paper, &fit, 0.95).ok();
        Ok((fit, by_paper, missing.len()))
    }))
}

/// The pool of one outcome's `rows` in the report: its line, the note on shared controls, the
/// interval clustered by paper, the prediction interval, the notes of `pool_notes`, and the line
/// with the SDs filled in (`filled`). Each pooled row's share of its control goes into `shares`.
fn outcome_pool<'a>(
    out: &mut String,
    papers: &[Extracted],
    rows: &[Pooling<'a>],
    shares: &mut std::collections::HashMap<(usize, usize), usize>,
) {
    let main = checked(rows);
    for (p, s) in main.iter().zip(sharing(&main)) {
        shares.insert((p.paper, p.index), s);
    }
    let pool = match pool(&main) {
        Ok(pool) => pool,
        Err(why) => {
            let _ = writeln!(out, "Not pooled: {why}.\n");
            pool_notes(out, rows);
            return;
        }
    };
    let (p, by_paper) = (&pool.fit, pool.by_paper);
    let ratio = |v: f64| v.exp();
    let _ = writeln!(
        out,
        "Pooled log response ratio (REML, 95% CI): {:.4} ({:.4} to {:.4}), a ratio of \
         {:.3} ({:+.1}%), from {} rows of {}; tau² {:.4}, I² {:.1}%. Rows with no \
         SD, SE or CV and both counts are listed but not pooled.\n",
        p.estimate,
        p.ci_lower,
        p.ci_upper,
        ratio(p.estimate),
        100.0 * (ratio(p.estimate) - 1.0),
        p.k,
        papers_text(pool.papers),
        p.tau2,
        p.i2
    );
    if pool.shared > 0 {
        let _ = writeln!(
            out,
            "{} of these rows compare a treatment with a control that another row of its paper \
             compares too. Each such control's count is split among the comparisons that share \
             it (Cochrane Handbook 23.3.4), so the control is not counted once for each.\n",
            pool.shared
        );
    }
    match by_paper {
        Some(c) => {
            let _ = writeln!(
                out,
                "Rows of one paper share a site, year or control, so they are not \
                 independent, and the interval above treats them as if they were. \
                 Clustered by paper (robust variance, as metafor's robust()), the 95% CI \
                 is {:.4} to {:.4}, a ratio of {:.3} to {:.3} (t on {} df, p {:.4}). \
                 With few papers this interval can itself be too narrow (Tipton 2015): \
                 take the wider of the two.\n",
                c.ci_lower,
                c.ci_upper,
                ratio(c.ci_lower),
                ratio(c.ci_upper),
                c.df,
                c.p
            );
        }
        None => out.push_str(
            "All pooled rows come from one paper, so no interval clustered by paper can \
             be made: if its rows share a site, year or control, the interval above is \
             too narrow.\n\n",
        ),
    }
    let _ = writeln!(
        out,
        "95% prediction interval, where the true effect of a new site or year is \
         expected to fall: a ratio of {:.3} to {:.3}.\n",
        ratio(p.pi_lower),
        ratio(p.pi_upper)
    );
    pool_notes(out, rows);
    match filled(papers, &outcome_key(rows[0].row)) {
        None => {}
        Some(Ok((f, c, n))) => {
            let _ = write!(
                out,
                "With an SD filled in for the {n} rows that print means and counts but no \
                 usable spread (each group's size-weighted mean CV of the rows that print \
                 one; Nakagawa et al. 2023, \"all-cases\", as metafor's escalc(vtype = \
                 \"AV\")): {:.4} ({:.4} to {:.4}), a ratio of {:.3} ({:+.1}%), from {} \
                 rows",
                f.estimate,
                f.ci_lower,
                f.ci_upper,
                f.estimate.exp(),
                100.0 * (f.estimate.exp() - 1.0),
                f.k
            );
            if let Some(c) = c {
                let _ = write!(
                    out,
                    "; clustered by paper {:.4} to {:.4}",
                    c.ci_lower, c.ci_upper
                );
            }
            out.push_str(
                ". The filled SDs are not printed in the papers: use this line only if \
                 the review's protocol allows it.\n\n",
            );
        }
        Some(Err(why)) => {
            let _ = writeln!(out, "Rows with no spread could not be filled in: {why}.\n");
        }
    }
}

/// What the report and the chat's answer say first, after the counts: what the output is and
/// how far to trust it. On papers it had not seen, Larch missed about a fifth of the values, and
/// in medical trials 15 of the 81 values it gave with no flag were wrong (docs/documents.md, "How
/// accurate it is"). The output is a checked draft, and the reader must be told so (PR 118
/// review, finding 4).
pub const DRAFT: &str = "This is a draft for a person to check, not a finished analysis. Values \
    can be missing, and a value with no flag can still be wrong: check every value against its \
    paper before you use it.";

/// `question` on one line, as the report's title and the chat's answer give it: a question of
/// several lines made the title several lines, and the chat's answer lost its counts.
fn one_line(question: &str) -> String {
    question.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The papers and rows of `papers`, and how many rows have a sure problem or a value worth a
/// look.
fn counts(papers: &[Extracted]) -> String {
    let rows: usize = papers.iter().map(|x| x.rows.len()).sum();
    let flagged: usize = (papers.iter())
        .flat_map(|x| &x.problems)
        .filter(|p| !p.is_empty())
        .count();
    let must: usize = (papers.iter())
        .flat_map(|x| &x.problems)
        .filter(|p| p.iter().any(Problem::sure))
        .count();
    format!(
        "{}, {rows} rows: {must} with a sure problem to fix before use (Check \"must\"), \
         {maybe} more with a value worth a look (Check \"maybe\"), and {ready} with none.",
        papers_text(papers.len()),
        maybe = flagged - must,
        ready = rows - flagged,
    )
}

/// The chat's answer to a run over `papers` for `question`, from its values: the title on one
/// line, the counts, [`DRAFT`], and each outcome's pooled ratio with its intervals.
pub fn summary(question: &str, papers: &[Extracted]) -> String {
    let mut out = format!(
        "Meta-analysis: {}\n\n{}\n\n{DRAFT}",
        one_line(question),
        counts(papers)
    );
    let outcomes = by_outcome(papers);
    if outcomes.is_empty() {
        out.push_str("\n\nNot pooled: no row gives an effect code can pool.");
    }
    for (name, rows) in &outcomes {
        let what = match outcomes.len() {
            1 => "Pooled ratio".to_owned(),
            _ => format!("{name}: pooled ratio"),
        };
        let left = rows.iter().filter(|p| p.sure).count();
        match pool(&checked(rows)) {
            Ok(p) => {
                let ratio = |v: f64| v.exp();
                out.push_str(&format!(
                    "\n\n{what} {:.3} (95% CI {:.3} to {:.3}), from {} rows of {}",
                    ratio(p.fit.estimate),
                    ratio(p.fit.ci_lower),
                    ratio(p.fit.ci_upper),
                    p.fit.k,
                    papers_text(p.papers)
                ));
                match p.by_paper {
                    Some(c) => out.push_str(&format!(
                        "; clustered by paper {:.3} to {:.3}",
                        ratio(c.ci_lower),
                        ratio(c.ci_upper)
                    )),
                    None => out.push_str("; one paper, so no interval clustered by paper"),
                }
                if left > 0 {
                    out.push_str(&format!("; {left} more with a sure problem left out"));
                }
                out.push('.');
            }
            Err(why) => out.push_str(&format!("\n\n{what}: not pooled: {why}.")),
        }
    }
    out
}

/// The report for `question` over `papers`, in Markdown.
pub fn markdown(question: &str, papers: &[Extracted]) -> String {
    let mut out = format!(
        "# Meta-analysis: {}\n\n{} The model copied each value from its paper with a page \
         and a quote; code did every conversion and the pooling.\n\n{DRAFT}\n\n",
        one_line(question),
        counts(papers)
    );
    let outcomes = by_outcome(papers);
    // Each row's cell: why it is not pooled, or how many comparisons share its control.
    let mut shares = std::collections::HashMap::new();
    match outcomes.len() {
        0 => out.push_str("Not pooled: no row gives an effect code can pool.\n\n"),
        1 => outcome_pool(&mut out, papers, &outcomes[0].1, &mut shares),
        n => {
            let _ = writeln!(
                out,
                "The rows give {n} outcomes, and each is pooled on its own: one ratio over a yield \
                 and a plant height mixes them. If two of these names are one outcome, pool their \
                 rows from rows.csv.\n"
            );
            for (name, rows) in &outcomes {
                let _ = writeln!(out, "### Outcome: {name}\n");
                outcome_pool(&mut out, papers, rows, &mut shares);
            }
        }
    }
    out.push_str(
        "How code made the numbers: each row's effect is the log response ratio ln(treatment \
         mean / control mean) with the small-sample bias correction of Lajeunesse (2015), as \
         metafor's escalc(\"ROM\"); an SD is the printed SD, SE × √n, CV × mean, or from a confidence \
         interval, √n × width / 2t (t on n − 1 df); rows are pooled by REML with a z test, as \
         metafor's rma. Each row's SD and how it was made are in rows.csv (sd_from). A response \
         ratio suits an outcome measured on a ratio scale with positive means, such as a yield or \
         a mass, and not a score, a change or a percent.\n\n",
    );
    for (n, x) in papers.iter().enumerate() {
        let _ = writeln!(out, "## {}\n", x.paper);
        if let Some(e) = &x.error {
            let _ = writeln!(out, "Note: {e}\n");
        }
        if x.cut {
            // The pages the model read were cut to fit its context (PR 118 review, finding 7).
            out.push_str(
                "Note: the paper is too long for the model's context, so some of its pages were \
                 left out of the reading. Rows on those pages may be missing.\n\n",
            );
        }
        if x.rows.is_empty() {
            out.push_str("No rows.\n\n");
            missing(&mut out, x);
            continue;
        }
        out.push_str(
            "| Row | Treatment | Control | Outcome | Site, year, time | Treatment value | Control \
             value | Pages | Check | Pooled |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- \
             | --- |\n",
        );
        for (i, r) in x.rows.iter().enumerate() {
            let place: Vec<&str> = [&r.site, &r.year, &r.time_point]
                .into_iter()
                .flatten()
                .map(String::as_str)
                .collect();
            let problems = x.problems.get(i).map_or(&[][..], Vec::as_slice);
            let pooled = match (pool_row(r), shares.get(&(n, i))) {
                (Err(why), _) => format!("no: {why}"),
                (Ok(_), None) => "no: a sure problem to fix first".to_owned(),
                (Ok(_), Some(1)) => "yes".to_owned(),
                (Ok(_), Some(s)) => format!("yes, its control's count split {s} ways"),
            };
            let check = match () {
                _ if problems.iter().any(Problem::sure) => "must",
                _ if !problems.is_empty() => "maybe",
                _ => "",
            };
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {check} | {} |",
                i + 1,
                cell(&r.treatment),
                cell(&r.control),
                cell(&r.outcome),
                cell(&place.join(", ")),
                cell(&arm(&r.treatment_mean, &r.treatment_spread, &r.treatment_n)),
                cell(&arm(&r.control_mean, &r.control_spread, &r.control_n)),
                pages(r),
                cell(&pooled),
            );
        }
        out.push('\n');
        took(&mut out, &x.rows);
        let checks: Vec<(usize, &Row, &Vec<Problem>)> = (x.rows.iter().zip(&x.problems))
            .enumerate()
            .filter(|(_, (_, p))| !p.is_empty())
            .map(|(i, (r, p))| (i, r, p))
            .collect();
        if !checks.is_empty() {
            out.push_str("Values to check:\n\n");
            for (i, r, problems) in checks {
                let flags: Vec<String> = problems.iter().map(flag).collect();
                let _ = writeln!(out, "- {}: {}", cell(&label(i, r)), flags.join("; "));
                // One line per value, from the values: a quote that held "; " was split in two.
                for (field, c) in cited(r) {
                    if let Some(c) = c {
                        let (value, quote) = (code(&c.value), code(&c.quote));
                        let _ = writeln!(out, "    - {field} {value}, page {}: {quote}", c.page);
                    }
                }
            }
            out.push('\n');
        }
        missing(&mut out, x);
    }
    out
}

/// What code still finds missing in `x` (`gaps::finish`), for the person to look up.
fn missing(out: &mut String, x: &Extracted) {
    if x.missing.is_empty() {
        return;
    }
    out.push_str("May be missing (check these places in the paper):\n\n");
    for gap in &x.missing {
        let _ = writeln!(out, "- {}", super::gaps::note(gap));
    }
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(t: &str, c: &str) -> Row {
        let cited =
            |v: &str, quote: &str| serde_json::json!({"value": v, "page": 7, "quote": quote});
        serde_json::from_value(serde_json::json!({
            "treatment": "Kelpak | foliar", "control": "Untreated", "outcome": "grain yield",
            "site": "Ames", "year": "2021", "unit": "t ha-1", "spread_type": "SE",
            "treatment_mean": cited(t, &format!("Kelpak {t} ± 0.31 a")),
            "treatment_spread": cited("0.31", &format!("Kelpak {t} ± 0.31 a")),
            "treatment_n": cited("4", "(n = 4)"),
            "control_mean": cited(c, &format!("Control {c} ± 0.28 b")),
            "control_spread": cited("0.28", &format!("Control {c} ± 0.28 b")),
            "control_n": cited("4", "(n = 4)"),
            "p_value": null, "note": null
        }))
        .unwrap()
    }

    fn paper(rows: Vec<Row>, problems: Vec<Vec<Problem>>) -> Extracted {
        Extracted {
            paper: "trial.pdf".into(),
            cut: false,
            first: Ok(rows.clone()),
            first_problems: problems.clone(),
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
    }

    /// The main pool of `papers`, whose rows give one outcome.
    fn main_pool(papers: &[Extracted]) -> Pool {
        let outcomes = by_outcome(papers);
        assert_eq!(outcomes.len(), 1);
        pool(&checked(&outcomes[0].1)).unwrap()
    }

    /// The pooled ratio is code's: two rows of 5.42 against 4.87 pool to that ratio, and a row
    /// with no spread is listed but left out of the pool.
    #[test]
    fn the_report_pools_what_code_can_convert_and_lists_the_rest() {
        let mut bare = row("6.00", "5.00");
        bare.spread_type = serde_json::from_value(serde_json::json!("none")).unwrap();
        let x = paper(
            vec![row("5.42", "4.87"), row("5.42", "4.87"), bare],
            vec![vec![], vec![Problem::OneReading], vec![]],
        );
        let p = main_pool(std::slice::from_ref(&x)).fit;
        assert_eq!(p.k, 2);
        assert!(
            (p.estimate.exp() - 5.42 / 4.87).abs() < 1e-3,
            "{}",
            p.estimate.exp()
        );
        let md = markdown("Biostimulant vs untreated:\n yield", &[x]);
        assert!(md.starts_with("# Meta-analysis: Biostimulant vs untreated: yield\n\n"));
        assert!(md.contains(DRAFT), "{md}");
        assert!(
            md.contains("3 rows: 0 with a sure problem to fix before use (Check \"must\"), 1 more with a value worth a look (Check \"maybe\"), and 2 with none."),
            "{md}"
        );
        assert!(md.contains("from 2 rows of 1 paper;"), "{md}");
        assert!(
            md.contains("no interval clustered by paper can be made"),
            "{md}"
        );
        // The bar in the treatment's name does not split the table's cell.
        assert!(md.contains("| 1 | Kelpak \\| foliar | Untreated | grain yield | Ames, 2021 | 5.42 ± 0.31 (n 4) | 4.87 ± 0.28 (n 4) | 7 |  | yes |"), "{md}");
        assert!(md.contains("| 2 | Kelpak \\| foliar | Untreated | grain yield | Ames, 2021 | 5.42 ± 0.31 (n 4) | 4.87 ± 0.28 (n 4) | 7 | maybe | yes |"), "{md}");
        assert!(md.contains("| no: the paper prints no spread |"), "{md}");
        // The flagged row gives each value's page and quote, the quote as code.
        assert!(
            md.contains("- Row 2 (Kelpak \\| foliar vs Untreated, Ames, 2021): "),
            "{md}"
        );
        assert!(
            md.contains("    - treatment_mean `5.42`, page 7: `Kelpak 5.42 ± 0.31 a`"),
            "{md}"
        );
    }

    /// A paper's text in the report shows as text (PR 118 review, finding 14): an image link or
    /// a line break in a quote stayed live, and a quote with "; " was split into two bullets.
    #[test]
    fn a_quote_shows_as_the_papers_words_on_one_line() {
        assert_eq!(
            code("Kelpak 5.42\n\u{b1} 0.31"),
            "`Kelpak 5.42 \u{b1} 0.31`"
        );
        assert_eq!(code("a `b` c"), "``a `b` c``");
        assert_eq!(code("`x`"), "`` `x` ``");
        assert_eq!(code(" "), "(none)");
        assert_eq!(
            cell("![x](http://a.b/c.png) <img>"),
            "!\\[x\\](http://a.b/c.png) \\<img\\>"
        );
        let mut r = row("5.42", "4.87");
        r.treatment = "![t](http://a.b/t.png)".into();
        let q = "Kelpak 5.42; Control 4.87\n![p](http://a.b/p.png)";
        r.treatment_mean.as_mut().unwrap().quote = q.into();
        let md = markdown("q", &[paper(vec![r], vec![vec![Problem::OneReading]])]);
        let list = md.split("Values to check:").nth(1).unwrap();
        assert!(
            list.contains("- Row 1 (!\\[t\\](http://a.b/t.png) vs "),
            "{list}"
        );
        assert!(
            list.contains(
                "    - treatment_mean `5.42`, page 7: `Kelpak 5.42; Control 4.87 ![p](http://a.b/p.png)`\n"
            ),
            "{list}"
        );
        assert!(!list.contains("    - Control 4.87"), "{list}");
    }

    /// A row whose two arms both print a spread of 0 (germination 100 ± 0.0 in both arms) has a
    /// response ratio with no sampling variance. It cannot be weighted, so it is left out of the
    /// pool with its reason, and the other rows still pool: before, that one row made the whole
    /// report say "Not pooled".
    #[test]
    fn a_row_with_no_sampling_variance_is_left_out_not_the_whole_pool() {
        let mut zero = row("100.0", "100.0");
        for c in [&mut zero.treatment_spread, &mut zero.control_spread] {
            c.as_mut().unwrap().value = "0.0".into();
        }
        let x = paper(
            vec![row("5.42", "4.87"), row("5.80", "4.87"), zero],
            vec![vec![], vec![], vec![]],
        );
        let p = main_pool(std::slice::from_ref(&x)).fit;
        assert_eq!(p.k, 2);
        let md = markdown("q", &[x]);
        assert!(md.contains("from 2 rows"), "{md}");
        assert!(
            md.contains(
                "| no: both arms' spreads are 0, so the row has no variance to weight it |"
            ),
            "{md}"
        );
    }

    /// Three rows of one paper that share its control, and one row of another. The shared
    /// control's count is split 3 ways (Cochrane Handbook 23.3.4): metafor 4.4.0, R 4.3.3,
    /// escalc("ROM", ..., n2i = c(4/3, 4/3, 4/3, 4)) with the bias correction of Lajeunesse (2015)
    /// added to yi, then rma(yi, vi) and robust(fit, cluster = c(1, 1, 1, 2)). Without the split,
    /// the same rows give metafor 5.3-7's rma and robust of four independent rows (CI4, ROBUST):
    /// an interval too narrow, as the control is counted once for each row.
    #[test]
    fn rows_of_one_paper_that_share_a_control_split_its_count_and_cluster_by_paper() {
        let a = paper(
            vec![
                row("5.42", "4.87"),
                row("5.60", "4.87"),
                row("5.91", "4.87"),
            ],
            vec![vec![]; 3],
        );
        let mut b = paper(vec![row("4.10", "4.30")], vec![vec![]]);
        b.paper = "other.pdf".into();
        let both = [a, b];
        let p = main_pool(&both);
        assert_eq!((p.papers, p.shared), (2, 3));
        let c = p.by_paper.unwrap();
        let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        close(p.fit.ci_lower, SPLIT[0]);
        close(p.fit.ci_upper, SPLIT[1]);
        close(c.ci_lower, SPLIT[2]);
        close(c.ci_upper, SPLIT[3]);
        close(c.p, SPLIT[4]);
        // Unsplit, the rows pool as four independent ones.
        let effects: Vec<Effect> = (both.iter())
            .flat_map(|x| x.rows.iter().map(|r| pool_row(r).unwrap()))
            .collect();
        let fit = random_effects(&effects, Tau2::Reml, Test::Wald, 0.95).unwrap();
        let robust = clustered(&effects, &[0, 0, 0, 1], &fit, 0.95).unwrap();
        close(fit.ci_lower, CI4[0]);
        close(fit.ci_upper, CI4[1]);
        close(robust.ci_lower, ROBUST[0]);
        close(robust.ci_upper, ROBUST[1]);
        close(robust.p, ROBUST[2]);
        let md = markdown("q", &both);
        assert!(md.contains("from 4 rows of 2 papers"), "{md}");
        assert!(
            md.contains("3 of these rows compare a treatment with a control that another row"),
            "{md}"
        );
        assert!(
            md.contains("| yes, its control's count split 3 ways |"),
            "{md}"
        );
        assert!(md.contains("| 7 |  | yes |"), "{md}");
        assert!(md.contains("Clustered by paper (robust variance"), "{md}");
        assert!(md.contains("t on 1 df"), "{md}");
        assert!(md.contains("take the wider of the two"), "{md}");
        assert!(md.contains("95% prediction interval"), "{md}");
    }

    /// Each outcome is pooled on its own, and a row with a sure problem is left out of its pool,
    /// with the pool with it beside: a value nowhere in its paper gave a ratio of 11.111 and was
    /// pooled, its cell saying "yes", and yield with plant height gave one ratio of both (PR 118
    /// review, findings 2 and 3).
    #[test]
    fn each_outcome_pools_apart_and_rows_with_a_sure_problem_are_left_out() {
        let mut height = row("62.0", "55.0");
        height.outcome = "plant height".into();
        let bad = Problem::Receipt {
            field: "treatment_mean",
            value: "54.2".into(),
            page: 7,
            receipt: super::super::extract::Receipt::NotOnPage,
        };
        assert!(bad.sure());
        let x = paper(
            vec![row("5.42", "4.87"), row("54.2", "4.87"), height],
            vec![vec![Problem::OneReading], vec![bad], vec![]],
        );
        let outcomes = by_outcome(std::slice::from_ref(&x));
        let names: Vec<&str> = outcomes.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["grain yield", "plant height"]);
        let yield_pool = pool(&checked(&outcomes[0].1)).unwrap().fit;
        assert_eq!(yield_pool.k, 1);
        assert!((yield_pool.estimate.exp() - 5.42 / 4.87).abs() < 1e-2);
        let md = markdown("q", &[x]);
        assert!(
            md.contains("The rows give 2 outcomes, and each is pooled on its own"),
            "{md}"
        );
        assert!(md.contains("### Outcome: grain yield\n"), "{md}");
        assert!(md.contains("### Outcome: plant height\n"), "{md}");
        assert!(
            md.contains("1 of these 2 rows has a sure problem (Check \"must\""),
            "{md}"
        );
        assert!(md.contains("With it: "), "{md}");
        assert!(
            md.contains("| 7 | must | no: a sure problem to fix first |"),
            "{md}"
        );
        assert!(
            md.contains("1 with a sure problem to fix before use"),
            "{md}"
        );
        // One outcome, no sure problem: neither note.
        let clean = markdown("q", &[paper(vec![row("5.42", "4.87"); 2], vec![vec![]; 2])]);
        assert!(
            !clean.contains("sure problem (Check") && !clean.contains("### Outcome"),
            "{clean}"
        );
    }

    /// Rows with means and counts but no spread pool in a second line, with each group's mean
    /// CV: metafor 5.3-7, escalc("ROM", ..., vtype = "AV") gives each row's variance, the filled
    /// rows' ratio is ln(m1/m2) + (CV̄₁²/n₁ - CV̄₂²/n₂)/2, then rma(yi, vi) and robust(fit,
    /// cluster = c(1, 1, 2, 2)).
    #[test]
    fn rows_with_no_spread_are_pooled_apart_with_a_filled_sd() {
        let mut none = row("6.20", "5.00");
        none.spread_type = serde_json::from_value(serde_json::json!("none")).unwrap();
        none.treatment_spread = None;
        none.control_spread = None;
        let mut lsd = row("5.91", "4.87");
        lsd.spread_type = serde_json::from_value(serde_json::json!("LSD")).unwrap();
        let a = paper(vec![row("5.42", "4.87"), none], vec![vec![]; 2]);
        let mut b = paper(vec![row("5.60", "5.10"), lsd], vec![vec![]; 2]);
        b.paper = "other.pdf".into();
        let both = [a, b];
        let (f, c, n) = filled(&both, "grain yield").unwrap().unwrap();
        assert_eq!((n, f.k), (2, 4));
        let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        close(f.estimate, FILLED[0]);
        close(f.ci_lower, FILLED[1]);
        close(f.ci_upper, FILLED[2]);
        let c = c.unwrap();
        close(c.ci_lower, FILLED[3]);
        close(c.ci_upper, FILLED[4]);
        let md = markdown("q", &both);
        assert!(md.contains("With an SD filled in for the 2 rows"), "{md}");
        // The main line still pools only the rows that print a spread.
        assert!(md.contains("from 2 rows of 2 papers"), "{md}");
        assert!(
            filled(
                &[paper(vec![row("5.42", "4.87")], vec![vec![]])],
                "grain yield"
            )
            .is_none()
        );
    }

    /// A paper whose pages were cut to fit the context says so under its name (PR 118 review,
    /// finding 7): its rows on the pages left out may be missing.
    #[test]
    fn a_paper_cut_to_fit_says_so() {
        let mut x = paper(vec![row("5.42", "4.87")], vec![vec![]]);
        let note = "some of its pages were left out of the reading";
        assert!(!markdown("q", std::slice::from_ref(&x)).contains(note));
        x.cut = true;
        assert!(markdown("q", &[x]).contains(note));
    }

    #[test]
    fn a_run_with_nothing_to_pool_says_so() {
        let md = markdown("q", &[paper(vec![], vec![])]);
        assert!(md.contains("Not pooled: "), "{md}");
        assert!(md.contains("## trial.pdf\n\nNo rows."), "{md}");
    }

    #[test]
    fn what_is_still_missing_is_listed_with_its_page() {
        let mut x = paper(vec![], vec![]);
        x.missing = vec![super::super::gaps::Gap::NoRows { pages: vec![4] }];
        let md = markdown("Biostimulant vs untreated: yield", &[x]);
        assert!(md.contains("No rows.\n\nMay be missing"), "{md}");
        assert!(
            md.contains("- No rows found. Page 4 has tables with the question's words"),
            "{md}"
        );
    }

    const CI4: [f64; 2] = [0.027_817_656_845_252_99, 0.19789518694778896];
    const ROBUST: [f64; 3] = [
        -0.614_345_986_636_764_3,
        0.840_058_830_429_806_3,
        0.298_784_529_803_833_5,
    ];
    const SPLIT: [f64; 5] = [
        -0.023387955510784514,
        0.1967972025791527,
        -0.930_580_530_637_745_8,
        1.103_989_777_706_114,
        0.47465596207950395,
    ];
    const FILLED: [f64; 5] = [
        0.15230197697110162,
        0.074_362_350_576_640_62,
        0.23024160336556262,
        0.041_144_767_188_439_83,
        0.2634591867537634,
    ];
}
