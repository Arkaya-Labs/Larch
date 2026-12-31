//! The review's rules pick among the values a paper prints, in code, after the reading: a second
//! turn lists, for each row, the other sets of values the paper gives for the same arms (each form
//! of the means at the row's time point, and each kind of count), each with its label and quote,
//! and code takes the one set the rules' Form and Count choices name (`pick`). Wording fixed the
//! choice in the reading only by chance: one sentence added to the Count rule turned a trial's
//! final values into change scores (PMC3003523, 16 values) with no word about the form changed
//! (Mac, B3, 31 Dec).
//!
//! The steps follow the generate, expand and verify pipeline of clinical coding (Amazon, "Toward
//! Reliable Clinical Coding with Language Models", arXiv 2510.07629, section 3.3): a first answer,
//! its near neighbours as candidates, and one candidate chosen. Two steps differ, and why:
//! - The paper's expansion is code walking the ICD-10-CM tree. A paper has no such tree, so the
//!   model lists the neighbours: the other forms and counts it prints for the row's arms.
//! - The paper's choice is a multiple-choice turn of the model. Here the choice is the review's
//!   own rule, read off each candidate's label in code, so no wording can move it; where no single
//!   candidate fits, the reading's row stands, as the paper keeps its first answer outside the
//!   expansion.
//!
//! The time point is not picked: the rules give it as free text ("the primary time point"), so a
//! candidate counts only at the row's own time point (`same_time`). A picked set must pass the
//! receipts the row passed (`pick`'s `passes`), so a candidate's quote is checked as any value's.
//! Off unless `LARCH_META_VERIFY=1`; read over a server only (`serve::extract`).

use std::{collections::BTreeSet, sync::LazyLock};

use regex::Regex;
use serde::Deserialize;

use super::{
    extract::{Cited, Measure, Row, SpreadType, text_or_number},
    protocol::Rules,
};

/// Whether this run lists the candidates and lets the rules pick (`LARCH_META_VERIFY=1`).
pub fn verify() -> bool {
    std::env::var("LARCH_META_VERIFY").is_ok_and(|v| v == "1")
}

/// The system prompt of the turn that lists the candidates: it only copies.
pub const CANDIDATES_SYSTEM: &str = "You list the values a scientific paper prints, exactly as \
     printed, each with the page it is on and a short quote from that page that holds it. You \
     never compute, round or guess a value, and you choose none: every value that fits is listed.";

/// The ask after the question: the reading's rows, one line each, and what to list for them.
pub fn ask(rows: &[Row]) -> String {
    let lines: Vec<String> = (rows.iter().enumerate())
        .map(|(i, r)| {
            let value =
                |c: &Option<Cited>| c.as_ref().map_or("null", |c| c.value.as_str()).to_owned();
            let measure = (r.measure.and_then(|m| serde_json::to_value(m).ok()))
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_else(|| "mean".into());
            format!(
                "Row {}: {} vs {}, {}, time point {}: {} {} vs {}, n {} vs {}",
                i + 1,
                r.treatment,
                r.control,
                r.outcome,
                r.time_point.as_deref().unwrap_or("not given"),
                measure,
                value(&r.treatment_mean),
                value(&r.control_mean),
                value(&r.treatment_n),
                value(&r.control_n),
            )
        })
        .collect();
    format!(
        "A first reading of this paper gave these rows:\n{}\n\nFor each row, list every other set of \
         values the paper prints for the same treatment, control and outcome:\n\
         - Each other form of the arms' values at the row's time point, as \
         {{\"row\": <number>, \"kind\": \"values\", \"form\": \"mean\" (the value at the time point) \
         | \"adjusted mean\" | \"change\" (change from baseline) | \"percent\" | \"median\" | \
         \"other\", \"time_point\": as printed, \"spread_type\": \"SD\" | \"SE\" | \"LSD\" | \"CV\" | \
         \"none\", \"treatment_mean\", \"treatment_spread\", \"control_mean\", \"control_spread\"}}.\n\
         - Each count the paper gives for the arms, as {{\"row\": <number>, \"kind\": \"n\", \
         \"count\": \"randomised\" | \"analysed\" (in whom this outcome was measured) | \
         \"completed\" | \"replicates\" (blocks or plots per treatment) | \"other\", \
         \"time_point\": as printed, or null when the count holds for the whole study, \
         \"treatment_n\", \"control_n\"}}.\n\
         Give each value as {{\"value\": exactly as printed, \"page\": its page, \"quote\": words \
         from that page that hold it}}, or null where the paper prints none. Leave out the set the \
         row already gives. Answer with one JSON list of these entries and no words before it, or \
         [] when the paper prints no other set.",
        lines.join("\n")
    )
}

/// What a candidate lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// A set of the arms' means and spreads.
    Values,
    /// The arms' counts.
    N,
}

/// Which participants or units a count is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Count {
    /// Randomised (or assigned) to the arm.
    #[serde(alias = "randomized")]
    Randomised,
    /// Analysed for the outcome: those in whom it was measured.
    #[serde(alias = "analyzed")]
    Analysed,
    /// Completed the study.
    Completed,
    /// Replicates (blocks or plots) per treatment.
    Replicates,
    /// Any other count.
    Other,
}

/// One set of values the candidate turn lists for a row.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Candidate {
    /// The row it is for, from 1, as `ask` numbers them.
    pub row: usize,
    /// Means or counts.
    pub kind: Kind,
    /// The form of the means, for `Kind::Values`.
    #[serde(default)]
    pub form: Option<Measure>,
    /// The kind of count, for `Kind::N`.
    #[serde(default)]
    pub count: Option<Count>,
    /// When the values hold, as printed; none for a count of the whole study.
    #[serde(default, deserialize_with = "text_or_number")]
    pub time_point: Option<String>,
    /// What the spreads are.
    #[serde(default)]
    pub spread_type: Option<SpreadType>,
    /// The treatment's mean.
    #[serde(default)]
    pub treatment_mean: Option<Cited>,
    /// The treatment's spread.
    #[serde(default)]
    pub treatment_spread: Option<Cited>,
    /// The control's mean.
    #[serde(default)]
    pub control_mean: Option<Cited>,
    /// The control's spread.
    #[serde(default)]
    pub control_spread: Option<Cited>,
    /// The treatment's count.
    #[serde(default)]
    pub treatment_n: Option<Cited>,
    /// The control's count.
    #[serde(default)]
    pub control_n: Option<Cited>,
}

/// The candidates of a reply: each entry of its JSON list that reads as one, so an odd entry
/// costs only itself. None when the reply holds no list.
pub fn candidates(text: &str) -> Vec<Candidate> {
    let Some(start) = text.find('[') else {
        return Vec::new();
    };
    let Some(end) = text.rfind(']') else {
        return Vec::new();
    };
    let list: Vec<serde_json::Value> = text
        .get(start..=end)
        .and_then(|t| serde_json::from_str(t).ok())
        .unwrap_or_default();
    (list.into_iter())
        .filter_map(|v| serde_json::from_value(v).ok())
        .collect()
}

/// The numbers in a time point ("week 52", "52 weeks" and "Week 52" are one time point).
static NUMBERS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d+(?:\.\d+)?").expect("a valid pattern"));

/// Whether a candidate's time point is the row's: a row with none takes any, and else both name
/// the same numbers, or, with no numbers in either, the same words.
pub fn same_time(candidate: Option<&str>, row: Option<&str>) -> bool {
    let Some(row) = row else { return true };
    let Some(candidate) = candidate else {
        return false;
    };
    let numbers =
        |t: &str| -> BTreeSet<String> { NUMBERS.find_iter(t).map(|m| m.as_str().into()).collect() };
    let (a, b) = (numbers(candidate), numbers(row));
    match (a.is_empty(), b.is_empty()) {
        (true, true) => candidate.trim().eq_ignore_ascii_case(row.trim()),
        (false, false) => a == b,
        _ => false,
    }
}

/// The forms the rules take, best first, each rank a set of equals; empty when the rules leave the
/// form open.
fn form_ranks(rules: &Rules) -> Vec<Vec<Measure>> {
    match (rules.get("Form"), rules.get("Adjusted")) {
        (Some("final value"), Some("adjusted")) => {
            vec![vec![Measure::Adjusted], vec![Measure::Mean]]
        }
        (Some("final value"), Some("either")) => vec![vec![Measure::Mean, Measure::Adjusted]],
        (Some("final value"), _) => vec![vec![Measure::Mean], vec![Measure::Adjusted]],
        (Some("change from baseline"), _) => vec![vec![Measure::Change]],
        _ => Vec::new(),
    }
}

/// The count the rules take, if they set one.
fn wanted_count(rules: &Rules) -> Option<Count> {
    match rules.get("Count")? {
        "participants analysed" => Some(Count::Analysed),
        "participants randomised" => Some(Count::Randomised),
        "replicates per treatment" => Some(Count::Replicates),
        _ => None,
    }
}

/// The one candidate of `found`, or none when there are none or several that differ.
fn only<'a>(
    found: &[&'a Candidate],
    same: impl Fn(&Candidate, &Candidate) -> bool,
) -> Option<&'a Candidate> {
    let first = *found.first()?;
    found.iter().all(|c| same(first, c)).then_some(first)
}

/// The value of a cited field, for comparing sets.
fn text(c: &Option<Cited>) -> Option<&str> {
    c.as_ref().map(|c| c.value.trim())
}

/// `rows` with each row's form and count as the rules take them, where the candidates show one set
/// that fits and the row's own does not (a row without both means has none), and a line for each
/// change. A form is taken from the
/// candidates at the row's time point with both means; a count from those of the rules' kind at
/// the row's time point, or else of the whole study, with both counts. A changed row must still
/// pass its checks wherever the row passed them (`passes`), and its note starts with what was
/// picked, so a note that it was outside the rules no longer flags it.
pub fn pick(
    rules: &Rules,
    rows: &[Row],
    found: &[Candidate],
    passes: &dyn Fn(&Row) -> bool,
) -> (Vec<Row>, Vec<String>) {
    let ranks = form_ranks(rules);
    let count = wanted_count(rules);
    let mut out = Vec::with_capacity(rows.len());
    let mut lines = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let mine: Vec<&Candidate> = found.iter().filter(|c| c.row == i + 1).collect();
        let mut new = row.clone();
        let mut said = Vec::new();
        let rank_of = |m: Measure| ranks.iter().position(|r| r.contains(&m));
        // A row the reading left without both means gives no form, whatever its measure says:
        // under the rules the reading left 57 printed values empty (Mac, MED-FULL, 31 Dec).
        let row_rank = (row.treatment_mean.is_some() && row.control_mean.is_some())
            .then(|| rank_of(row.measure.unwrap_or(Measure::Mean)))
            .flatten();
        let fit: Vec<&Candidate> = (mine.iter().copied())
            .filter(|c| {
                c.kind == Kind::Values && c.treatment_mean.is_some() && c.control_mean.is_some()
            })
            .filter(|c| same_time(c.time_point.as_deref(), row.time_point.as_deref()))
            .filter(|c| c.form.and_then(rank_of).is_some())
            .collect();
        let best = fit.iter().filter_map(|c| c.form.and_then(rank_of)).min();
        if let Some(best) = best
            && row_rank.is_none_or(|r| best < r)
        {
            let at: Vec<&Candidate> = (fit.iter().copied())
                .filter(|c| c.form.and_then(rank_of) == Some(best))
                .collect();
            let same = |a: &Candidate, b: &Candidate| {
                text(&a.treatment_mean) == text(&b.treatment_mean)
                    && text(&a.control_mean) == text(&b.control_mean)
            };
            if let Some(c) = only(&at, same) {
                new.measure = c.form;
                new.treatment_mean = c.treatment_mean.clone();
                new.control_mean = c.control_mean.clone();
                new.treatment_spread = c.treatment_spread.clone();
                new.control_spread = c.control_spread.clone();
                new.spread_type = c.spread_type.unwrap_or(SpreadType::None);
                let form = serde_json::to_value(c.form).ok();
                said.push(format!(
                    "Form \"{}\" ({}) in place of {}",
                    rules.get("Form").unwrap_or_default(),
                    form.as_ref().and_then(|v| v.as_str()).unwrap_or("mean"),
                    serde_json::to_value(row.measure.unwrap_or(Measure::Mean))
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_default(),
                ));
            }
        }
        if let Some(want) = count {
            let counts: Vec<&Candidate> = (mine.iter().copied())
                .filter(|c| c.kind == Kind::N && c.count == Some(want))
                .filter(|c| c.treatment_n.is_some() && c.control_n.is_some())
                .collect();
            let timed: Vec<&Candidate> = (counts.iter().copied())
                .filter(|c| {
                    c.time_point.is_some()
                        && same_time(c.time_point.as_deref(), row.time_point.as_deref())
                })
                .collect();
            let whole: Vec<&Candidate> = (counts.iter().copied())
                .filter(|c| c.time_point.is_none())
                .collect();
            let same = |a: &Candidate, b: &Candidate| {
                text(&a.treatment_n) == text(&b.treatment_n)
                    && text(&a.control_n) == text(&b.control_n)
            };
            let chosen = match timed.is_empty() {
                false => only(&timed, same),
                true => only(&whole, same),
            };
            if let Some(c) = chosen
                && (text(&c.treatment_n) != text(&row.treatment_n)
                    || text(&c.control_n) != text(&row.control_n))
            {
                new.treatment_n = c.treatment_n.clone();
                new.control_n = c.control_n.clone();
                said.push(format!(
                    "Count \"{}\" in place of n {} vs {}",
                    rules.get("Count").unwrap_or_default(),
                    text(&row.treatment_n).unwrap_or("null"),
                    text(&row.control_n).unwrap_or("null"),
                ));
            }
        }
        if said.is_empty() || (passes(row) && !passes(&new)) {
            out.push(row.clone());
            continue;
        }
        let line = format!("picked by the rules: {}", said.join("; "));
        lines.push(format!("row {}: {line}", i + 1));
        new.note = Some(match row.note.as_deref() {
            Some(n) if !n.trim().is_empty() => format!("{line}. The reading's note: {n}"),
            _ => line,
        });
        out.push(new);
    }
    (out, lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(json: serde_json::Value) -> Row {
        let mut base = serde_json::json!({
            "treatment": "Drug", "control": "Placebo", "outcome": "score",
            "time_point": "week 52", "measure": "change", "spread_type": "SD",
            "treatment_mean": {"value": "7.8", "page": 4, "quote": "7.8 (0.4)"},
            "treatment_spread": {"value": "0.4", "page": 4, "quote": "7.8 (0.4)"},
            "treatment_n": {"value": "393", "page": 3, "quote": "393 analysed"},
            "control_mean": {"value": "1.7", "page": 4, "quote": "1.7 (0.6)"},
            "control_spread": {"value": "0.6", "page": 4, "quote": "1.7 (0.6)"},
            "control_n": {"value": "199", "page": 3, "quote": "199 analysed"},
            "p_value": null, "note": "outside the rules: only change scores"
        });
        for (k, v) in json.as_object().expect("an object") {
            base[k] = v.clone();
        }
        serde_json::from_value(base).expect("a row")
    }

    const RULES: &str = "Form: final value\nCount: participants analysed\nAdjusted: unadjusted\n";

    fn cited(v: &str) -> serde_json::Value {
        serde_json::json!({"value": v, "page": 5, "quote": format!("{v} printed")})
    }

    fn values(form: &str, time: &str, t: &str, c: &str) -> serde_json::Value {
        serde_json::json!({"row": 1, "kind": "values", "form": form, "time_point": time,
            "spread_type": "SD", "treatment_mean": cited(t), "treatment_spread": cited("9.5"),
            "control_mean": cited(c), "control_spread": cited("7.4")})
    }

    fn list(entries: &[serde_json::Value]) -> Vec<Candidate> {
        candidates(&serde_json::Value::from(entries.to_vec()).to_string())
    }

    /// A change score where the rules take final values becomes the final values printed at the
    /// same time point, with its note saying so, and the outside-the-rules note no longer first.
    #[test]
    fn the_rules_pick_the_final_values_at_the_rows_time() {
        let rules = Rules::parse(RULES).expect("rules");
        let found = list(&[
            values("mean", "52 weeks", "38.1", "31.5"),
            values("mean", "week 26", "30.0", "29.0"),
        ]);
        let (rows, lines) = pick(&rules, &[row(serde_json::json!({}))], &found, &|_| true);
        let r = &rows[0];
        assert_eq!(r.measure, Some(Measure::Mean));
        assert_eq!(text(&r.treatment_mean), Some("38.1"));
        assert_eq!(text(&r.control_spread), Some("7.4"));
        assert_eq!(text(&r.treatment_n), Some("393"));
        assert_eq!(lines.len(), 1);
        let note = r.note.as_deref().expect("a note");
        assert!(
            note.starts_with("picked by the rules: Form \"final value\" (mean) in place of change"),
            "{note}"
        );
        assert!(note.contains("only change scores"));
        assert!(super::super::extract::note_after(r, super::super::protocol::OUTSIDE).is_none());
    }

    /// Two different final values at the time point, a form the rules do not take, another time
    /// point, or a row already in the rules' form: the reading's row stands.
    #[test]
    fn the_row_stands_unless_one_set_fits() {
        let rules = Rules::parse(RULES).expect("rules");
        let base = row(serde_json::json!({}));
        for found in [
            list(&[
                values("mean", "week 52", "38.1", "31.5"),
                values("mean", "week 52", "36.0", "31.5"),
            ]),
            list(&[values("percent", "week 52", "12", "3")]),
            list(&[values("mean", "week 26", "30.0", "29.0")]),
            Vec::new(),
        ] {
            let (rows, lines) = pick(&rules, std::slice::from_ref(&base), &found, &|_| true);
            assert_eq!((&rows[0], lines.len()), (&base, 0));
        }
        let final_row = row(serde_json::json!({"measure": "mean", "note": null}));
        let found = list(&[values("adjusted mean", "week 52", "38.0", "31.0")]);
        let (rows, _) = pick(&rules, std::slice::from_ref(&final_row), &found, &|_| true);
        assert_eq!(rows[0], final_row);
        // Two listings of the same values are one set.
        let found = list(&[
            values("mean", "week 52", "38.1", "31.5"),
            values("mean", "Week 52", "38.1", "31.5"),
        ]);
        assert_eq!(pick(&rules, &[base], &found, &|_| true).1.len(), 1);
    }

    /// A row in the rules' form whose means the reading left empty takes the one final set at its
    /// time point; with two different sets it stays empty.
    #[test]
    fn an_empty_row_takes_the_one_set_that_fits() {
        let rules = Rules::parse(RULES).expect("rules");
        let empty = row(
            serde_json::json!({"measure": "mean", "treatment_mean": null,
            "treatment_spread": null, "control_mean": null, "control_spread": null}),
        );
        let found = list(&[values("mean", "week 52", "38.1", "31.5")]);
        let (rows, lines) = pick(&rules, std::slice::from_ref(&empty), &found, &|_| true);
        assert_eq!(text(&rows[0].treatment_mean), Some("38.1"));
        assert_eq!(text(&rows[0].control_spread), Some("7.4"));
        assert_eq!(lines.len(), 1);
        let found = list(&[
            values("mean", "week 52", "38.1", "31.5"),
            values("mean", "week 52", "36.0", "31.5"),
        ]);
        let (rows, lines) = pick(&rules, std::slice::from_ref(&empty), &found, &|_| true);
        assert_eq!((&rows[0], lines.len()), (&empty, 0));
    }

    /// The rules' count at the row's time point, else for the whole study; an empty count is
    /// filled the same way, and a picked row that fails a check the row passed is not taken.
    #[test]
    fn the_rules_pick_the_count() {
        let rules = Rules::parse(RULES).expect("rules");
        let n = |count: &str, time: Option<&str>, t: &str, c: &str| {
            serde_json::json!({"row": 1, "kind": "n", "count": count, "time_point": time,
                "treatment_n": cited(t), "control_n": cited(c)})
        };
        let base =
            row(serde_json::json!({"measure": "mean", "treatment_n": null, "control_n": null}));
        let found = list(&[
            n("randomised", None, "11", "6"),
            n("analysed", Some("week 26"), "9", "5"),
            n("analysed", Some("52 weeks"), "6", "4"),
        ]);
        let (rows, lines) = pick(&rules, std::slice::from_ref(&base), &found, &|_| true);
        assert_eq!(
            (text(&rows[0].treatment_n), text(&rows[0].control_n)),
            (Some("6"), Some("4"))
        );
        assert!(lines[0].contains("Count \"participants analysed\" in place of n null vs null"));
        let found = list(&[
            n("randomized", None, "11", "6"),
            n("analyzed", None, "10", "6"),
        ]);
        let (rows, _) = pick(&rules, std::slice::from_ref(&base), &found, &|_| true);
        assert_eq!(text(&rows[0].treatment_n), Some("10"));
        let randomised = Rules::parse("Count: participants randomised").expect("rules");
        let (rows, _) = pick(&randomised, std::slice::from_ref(&base), &found, &|_| true);
        assert_eq!(text(&rows[0].treatment_n), Some("11"));
        // The receipts stay the gate.
        let (rows, lines) = pick(&rules, std::slice::from_ref(&base), &found, &|r| {
            r.treatment_n.is_none()
        });
        assert_eq!((&rows[0], lines.len()), (&base, 0));
    }

    /// A reply's list is read entry by entry: an entry that is not a candidate costs only itself.
    #[test]
    fn candidates_are_read_one_by_one() {
        let text = format!(
            "```json\n[{}, {{\"row\": 1, \"kind\": \"values\", \"form\": \"bogus\"}}, {{\"row\": 2, \"kind\": \"n\", \"count\": \"completed\", \"time_point\": 24, \"treatment_n\": \"6\", \"control_n\": 4}}]\n```",
            values("mean", "week 52", "38.1", "31.5")
        );
        let found = candidates(&text);
        assert_eq!(found.len(), 2);
        assert_eq!(found[1].time_point.as_deref(), Some("24"));
        assert_eq!(text_of(&found[1].control_n), Some("4"));
        assert!(candidates("no list").is_empty() && candidates("[]").is_empty());
        assert!(same_time(Some("Week 52"), Some("52 weeks")) && same_time(None, None));
        assert!(!same_time(Some("baseline"), Some("week 52")) && !same_time(None, Some("week 52")));
        assert!(same_time(
            Some("end of treatment"),
            Some("End of treatment")
        ));
    }

    fn text_of(c: &Option<Cited>) -> Option<&str> {
        text(c)
    }

    /// The ask names each row by number with the values it gives, and asks for the rest only.
    #[test]
    fn the_ask_lists_the_rows() {
        let a = ask(&[row(serde_json::json!({}))]);
        assert!(
            a.contains(
                "Row 1: Drug vs Placebo, score, time point week 52: change 7.8 vs 1.7, n 393 vs 199"
            ),
            "{a}"
        );
        assert!(a.contains("Leave out the set the row already gives"));
    }
}
