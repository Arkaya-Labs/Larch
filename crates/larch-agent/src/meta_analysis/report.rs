//! The report a person reads after a run: the question, the pooled effect over every row code can
//! convert, and each paper's rows with their values, pages and flags, the flagged rows with the
//! quote of each value so a person can check them against the paper.

use std::fmt::Write;

use super::{
    Invalid,
    effect::Effect,
    extract::{Cited, Measure, Problem, Row, flag, label},
    pool::{Pooled, Tau2, Test, random_effects},
    run::{Extracted, converted, receipts},
};

/// The log response ratio, ln(treatment mean / control mean), of every row of `papers` code can
/// convert (`run::converted`), pooled by REML with a z test and a 95% interval: metafor's `rma`
/// defaults. It suits outcomes measured on a ratio scale with positive means, such as yields.
pub fn pooled(papers: &[Extracted]) -> Result<Pooled, Invalid> {
    let effects: Vec<Effect> = (papers.iter())
        .flat_map(|x| &x.rows)
        .filter_map(|r| pool_row(r).ok())
        .collect();
    random_effects(&effects, Tau2::Reml, Test::Wald, 0.95)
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

/// The report for `question` over `papers`, in Markdown.
pub fn markdown(question: &str, papers: &[Extracted]) -> String {
    let rows: usize = papers.iter().map(|x| x.rows.len()).sum();
    let flagged: usize = (papers.iter())
        .flat_map(|x| &x.problems)
        .filter(|p| !p.is_empty())
        .count();
    let mut out = format!("# Meta-analysis: {}\n\n", question.trim());
    let _ = writeln!(
        out,
        "{} papers, {rows} rows, {flagged} of them with a value to check. The model copied each \
         value from its paper with a page and a quote; code did every conversion and the \
         pooling.\n",
        papers.len()
    );
    match pooled(papers) {
        Ok(p) => {
            let _ = writeln!(
                out,
                "Pooled log response ratio (REML, 95% CI): {:.4} ({:.4} to {:.4}), a ratio of \
                 {:.3} ({:+.1}%), from {} rows; tau² {:.4}, I² {:.1}%. Rows with no SD, SE or CV \
                 and both counts are listed but not pooled.\n",
                p.estimate,
                p.ci_lower,
                p.ci_upper,
                p.estimate.exp(),
                100.0 * (p.estimate.exp() - 1.0),
                p.k,
                p.tau2,
                p.i2
            );
        }
        Err(why) => {
            let _ = writeln!(out, "Not pooled: {why}.\n");
        }
    }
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
            "| Row | Treatment | Control | Outcome | Site, year | Treatment value | Control value \
             | Pages | Pooled |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
        );
        for (i, r) in x.rows.iter().enumerate() {
            let place: Vec<&str> = [&r.site, &r.year]
                .into_iter()
                .flatten()
                .map(String::as_str)
                .collect();
            let pooled = match pool_row(r) {
                Ok(_) => "yes".to_owned(),
                Err(why) => format!("no: {why}"),
            };
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |",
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
            md.contains("3 rows, 1 of them with a value to check"),
            "{md}"
        );
        assert!(md.contains("from 2 rows"), "{md}");
        // The bar in the treatment's name does not split the table's cell.
        assert!(md.contains("| 1 | Kelpak \\| foliar | Untreated | grain yield | Ames, 2021 | 5.42 ± 0.31 (n 4) | 4.87 ± 0.28 (n 4) | 7 | yes |"), "{md}");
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
}
