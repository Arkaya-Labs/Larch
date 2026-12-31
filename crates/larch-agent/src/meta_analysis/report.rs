//! The report a person reads after a run: the question, the pooled effect over every row code can
//! convert, and each paper's rows with their values, pages and flags, the flagged rows with the
//! quote of each value so a person can check them against the paper.

use std::fmt::Write;

use super::{
    Invalid, Printed,
    convert::{Reported, pooled_cv},
    effect::Effect,
    extract::{Cited, Measure, Problem, Row, flag, label},
    pool::{Clustered, Pooled, Tau2, Test, clustered, random_effects},
    run::{Extracted, converted, receipts},
};

/// The log response ratio, ln(treatment mean / control mean), of every row of `papers` code can
/// convert (`run::converted`), pooled by REML with a z test and a 95% interval: metafor's `rma`
/// defaults. It suits outcomes measured on a ratio scale with positive means, such as yields.
pub fn pooled(papers: &[Extracted]) -> Result<Pooled, Invalid> {
    pooled_by_paper(papers).map(|(p, _)| p)
}

/// [`pooled`], with its interval clustered by paper (`pool::clustered`): rows of one paper share
/// a site, a year or a control, so they are not independent, and the interval that treats them
/// as independent is too narrow. `None` with rows from fewer than two papers.
fn pooled_by_paper(papers: &[Extracted]) -> Result<(Pooled, Option<Clustered>), Invalid> {
    pooled_where(papers, |_| true)
}

/// [`pooled_by_paper`] over the rows whose checks `keep` passes.
fn pooled_where(
    papers: &[Extracted],
    keep: impl Fn(&[Problem]) -> bool,
) -> Result<(Pooled, Option<Clustered>), Invalid> {
    let (effects, paper): (Vec<Effect>, Vec<usize>) = (papers.iter().enumerate())
        .flat_map(|(i, x)| x.rows.iter().zip(&x.problems).map(move |r| (i, r)))
        .filter(|(_, (_, p))| keep(p))
        .filter_map(|(i, (r, _))| Some((pool_row(r).ok()?, i)))
        .unzip();
    let fit = random_effects(&effects, Tau2::Reml, Test::Wald, 0.95)?;
    let by_paper = clustered(&effects, &paper, &fit, 0.95).ok();
    Ok((fit, by_paper))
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

/// A table cell: one line, with the table's own bars escaped.
fn cell(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "\\|")
}

/// What a reader must know before using the pooled ratio: the pooled rows that have a sure
/// problem (a value not found where its quote says, or a failed check), with the pool without
/// them, and the outcomes and time points pooled together when there are more than one, since
/// one ratio over a yield and a plant height, or over two dates of one crop, mixes them.
fn pooled_mix(out: &mut String, papers: &[Extracted]) {
    let pooled: Vec<(&Row, &Vec<Problem>)> = (papers.iter())
        .flat_map(|x| x.rows.iter().zip(&x.problems))
        .filter(|(r, _)| pool_row(r).is_ok())
        .collect();
    let sure = |p: &[Problem]| p.iter().any(Problem::sure);
    let bad = pooled.iter().filter(|(_, p)| sure(p)).count();
    if bad > 0 {
        let _ = write!(
            out,
            "{bad} of the {} pooled rows have a sure problem (see each paper's \"Values to \
             check\"). ",
            pooled.len()
        );
        match pooled_where(papers, |p| !sure(p)) {
            Ok((p, c)) => {
                let _ = write!(
                    out,
                    "Without them: {:.4} ({:.4} to {:.4}), a ratio of {:.3}, from {} rows",
                    p.estimate,
                    p.ci_lower,
                    p.ci_upper,
                    p.estimate.exp(),
                    p.k
                );
                if let Some(c) = c {
                    let _ = write!(
                        out,
                        "; clustered by paper {:.4} to {:.4}",
                        c.ci_lower, c.ci_upper
                    );
                }
                out.push_str(".\n\n");
            }
            Err(why) => {
                let _ = writeln!(out, "Without them nothing pools: {why}.\n");
            }
        }
    }
    let mut outcomes: std::collections::BTreeMap<String, (String, usize)> = Default::default();
    let mut times: std::collections::BTreeSet<String> = Default::default();
    for (r, _) in &pooled {
        let name = r.outcome.split_whitespace().collect::<Vec<_>>().join(" ");
        let e = outcomes.entry(name.to_lowercase()).or_insert((name, 0));
        e.1 += 1;
        if let Some(t) = &r.time_point {
            times.insert(
                t.split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase(),
            );
        }
    }
    if outcomes.len() > 1 {
        let list: Vec<String> = (outcomes.values())
            .map(|(name, n)| format!("\"{}\" ({n})", cell(name)))
            .collect();
        let _ = writeln!(
            out,
            "The pool mixes {} outcome names: {}. If they are different outcomes, use each \
             paper's rows of one outcome (rows.csv) and pool them apart.\n",
            outcomes.len(),
            list.join(", ")
        );
    }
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
/// row's ratio is corrected with CV̄. Returns the fit, its interval clustered by paper, and how
/// many rows were filled; `None` when no row is filled.
#[allow(clippy::type_complexity)]
fn filled(papers: &[Extracted]) -> Option<Result<(Pooled, Option<Clustered>, usize), Invalid>> {
    let mut complete = Vec::new();
    let mut missing = Vec::new();
    for (i, x) in papers.iter().enumerate() {
        for r in &x.rows {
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

/// How many of `papers` give at least one pooled row.
fn papers_pooled(papers: &[Extracted]) -> usize {
    (papers.iter())
        .filter(|x| x.rows.iter().any(|r| pool_row(r).is_ok()))
        .count()
}

/// The report for `question` over `papers`, in Markdown.
pub fn markdown(question: &str, papers: &[Extracted]) -> String {
    let rows: usize = papers.iter().map(|x| x.rows.len()).sum();
    let flagged: usize = (papers.iter())
        .flat_map(|x| &x.problems)
        .filter(|p| !p.is_empty())
        .count();
    let must: usize = (papers.iter())
        .flat_map(|x| &x.problems)
        .filter(|p| p.iter().any(Problem::sure))
        .count();
    let maybe = flagged - must;
    let mut out = format!("# Meta-analysis: {}\n\n", question.trim());
    let _ = writeln!(
        out,
        "{}, {rows} rows: {must} with a sure problem to fix before use (Check \"must\"), \
         {maybe} more with a value worth a look (Check \"maybe\"), and {ready} with none. The \
         model copied each value from its paper with a page and a quote; code did every \
         conversion and the pooling.\n",
        match papers.len() {
            1 => "1 paper".to_owned(),
            n => format!("{n} papers"),
        },
        ready = rows - flagged,
    );
    match pooled_by_paper(papers) {
        Ok((p, by_paper)) => {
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
                match papers_pooled(papers) {
                    1 => "1 paper".to_owned(),
                    n => format!("{n} papers"),
                },
                p.tau2,
                p.i2
            );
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
            pooled_mix(&mut out, papers);
            match filled(papers) {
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
        Err(why) => {
            let _ = writeln!(out, "Not pooled: {why}.\n");
        }
    }
    out.push_str(
        "How code made the numbers: each row's effect is the log response ratio ln(treatment \
         mean / control mean) with the small-sample bias correction of Lajeunesse (2015), as \
         metafor's escalc(\"ROM\"); an SD is the printed SD, SE × √n, CV × mean, or from a confidence \
         interval, √n × width / 2t (t on n − 1 df); rows are pooled by REML with a z test, as \
         metafor's rma. Each row's SD and how it was made are in rows.csv (sd_from).\n\n",
    );
    for x in papers {
        let _ = writeln!(out, "## {}\n", x.paper);
        if let Some(e) = &x.error {
            let _ = writeln!(out, "Note: {e}\n");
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
            let pooled = match pool_row(r) {
                Ok(_) => "yes".to_owned(),
                Err(why) => format!("no: {why}"),
            };
            let problems = x.problems.get(i).map_or(&[][..], Vec::as_slice);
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
                let _ = writeln!(out, "- {}: {}", label(i, r), flags.join("; "));
                for receipt in receipts(r).split("; ").filter(|s| !s.is_empty()) {
                    let _ = writeln!(out, "    - {receipt}");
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
        let p = pooled(std::slice::from_ref(&x)).unwrap();
        assert_eq!(p.k, 2);
        assert!(
            (p.estimate.exp() - 5.42 / 4.87).abs() < 1e-3,
            "{}",
            p.estimate.exp()
        );
        let md = markdown("Biostimulant vs untreated: yield", &[x]);
        assert!(md.starts_with("# Meta-analysis: Biostimulant vs untreated: yield"));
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
        // The flagged row gives each value's page and quote.
        assert!(
            md.contains("- Row 2 (Kelpak | foliar vs Untreated, Ames, 2021): "),
            "{md}"
        );
        assert!(
            md.contains("    - treatment_mean 5.42, page 7: \"Kelpak 5.42 ± 0.31 a\""),
            "{md}"
        );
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
        let p = pooled(std::slice::from_ref(&x)).unwrap();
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

    /// Three rows of one paper that share its control, and one row of another. Pooled as four
    /// independent rows, the 95% CI is metafor's rma(yi, vi); clustered by paper it is
    /// robust(fit, cluster = c(1, 1, 1, 2)), much wider (metafor 5.3-7, R 4.3.3).
    #[test]
    fn rows_of_one_paper_get_an_interval_clustered_by_paper() {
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
        let (fit, by_paper) = pooled_by_paper(&both).unwrap();
        let c = by_paper.unwrap();
        let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        close(fit.ci_lower, CI4[0]);
        close(fit.ci_upper, CI4[1]);
        close(c.ci_lower, ROBUST[0]);
        close(c.ci_upper, ROBUST[1]);
        close(c.p, ROBUST[2]);
        let md = markdown("q", &both);
        assert!(md.contains("from 4 rows of 2 papers"), "{md}");
        assert!(md.contains("Clustered by paper (robust variance"), "{md}");
        assert!(md.contains("t on 1 df"), "{md}");
        assert!(md.contains("take the wider of the two"), "{md}");
        assert!(md.contains("95% prediction interval"), "{md}");
    }

    /// The pooled line says when it mixes outcomes, and when a pooled row has a sure problem,
    /// with the pool without it: before, a row whose value is not on its page sat in the pool
    /// and only the paper's own list showed it.
    #[test]
    fn the_pooled_line_names_sure_problems_and_mixed_outcomes() {
        let mut height = row("62.0", "55.0");
        height.outcome = "plant height".into();
        let bad = Problem::Receipt {
            field: "treatment_mean",
            value: "5.91".into(),
            page: 7,
            receipt: super::super::extract::Receipt::NotOnPage,
        };
        assert!(bad.sure());
        let x = paper(
            vec![row("5.42", "4.87"), row("5.91", "4.87"), height],
            vec![vec![Problem::OneReading], vec![bad], vec![]],
        );
        let md = markdown("q", &[x]);
        assert!(
            md.contains("1 of the 3 pooled rows have a sure problem"),
            "{md}"
        );
        assert!(md.contains("Without them: "), "{md}");
        assert!(md.contains("| 7 | must | yes |"), "{md}");
        assert!(
            md.contains("1 with a sure problem to fix before use"),
            "{md}"
        );
        assert!(md.contains("from 2 rows."), "{md}");
        assert!(
            md.contains(
                "The pool mixes 2 outcome names: \"grain yield\" (2), \"plant height\" (1)."
            ),
            "{md}"
        );
        // One outcome, no sure problem: neither line.
        let clean = markdown("q", &[paper(vec![row("5.42", "4.87"); 2], vec![vec![]; 2])]);
        assert!(
            !clean.contains("pooled rows have a sure problem") && !clean.contains("mixes"),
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
        let (f, c, n) = filled(&both).unwrap().unwrap();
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
        assert!(filled(&[paper(vec![row("5.42", "4.87")], vec![vec![]])]).is_none());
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
    const FILLED: [f64; 5] = [
        0.15230197697110162,
        0.074_362_350_576_640_62,
        0.23024160336556262,
        0.041_144_767_188_439_83,
        0.2634591867537634,
    ];
}
