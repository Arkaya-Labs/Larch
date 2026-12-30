//! A soft flag for a value quoted from a table that also gives another measure of the same
//! outcome for the same arm (`other_measures`): a mean score beside a mean change from baseline
//! or a share reaching a threshold, or an intent-to-treat result beside a per-protocol one.
//!
//! Such values are read right and still wrong for the review: the paper prints both, and the
//! question's words do not say which one the people took. On the development papers the 35B took
//! "Mean change from BL" for "Short-Form 36-Items improvement" where the people took the week-52
//! "Mean score (SD)" (PMC3003523), and the randomised counts where they took the completers'
//! (PMC3136370); with the tables in its prompt it did so for 16 values that no check flagged (Mac,
//! 30 Dec). A rule in the prompt cannot know which the people want, so the value is only shown to a
//! person with what else the table gives.
//!
//! The tables are the ones `gaps::tables_of` gives: Larch's own reader's, which runs beside a
//! loaded model, or the cells the prompt showed when the paper was read with its tables (Docling's).
//! Docling's cells carry no row that only names a section, so with them the intent-to-treat and
//! per-protocol halves of a table are not told apart.

use super::{
    Printed,
    extract::{Problem, Row, cited, numbers_in},
    gaps::PageTable,
};

/// Whether a paper's tables are read for this check (`run::Paper::tables`), so its values from a
/// table that gives another measure are flagged: `LARCH_META_MEASURES=1`. Off by default until the
/// 35B's development runs, rescored with it, show how many right values it flags against wrong
/// ones. A rescore of a Claude replay of the development papers (cloud, 30 Dec) flagged 10 wrong
/// values that no check flagged, and no right one, with Larch's own tables; 4 and none with
/// Docling's. Every number in PMC3003523's Table 2 and PMC3136370's Table 3 gives another measure,
/// so right values quoted from those tables are flagged as well.
pub fn on() -> bool {
    std::env::var("LARCH_META_MEASURES").is_ok_and(|v| v == "1")
}

/// What a table row's label says it measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A level at a time: a mean, a score, a value at follow-up.
    Level,
    /// A change from an earlier time: "Mean change from BL", "Improvement".
    Change,
    /// A share of the arm: "% MCID", "Responders", "Proportion".
    Share,
    /// The level before treatment: "Baseline", "Pre-treatment".
    Baseline,
}

/// The analysis population a section of a table names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Population {
    /// Everyone randomised: "Intent-to-treat analysis", "ITT".
    All,
    /// Those who kept to the protocol or finished: "Per-protocol analysis", "Completers".
    PerProtocol,
}

/// The measure `label` names.
fn kind(label: &str) -> Kind {
    let l = label.trim().to_lowercase();
    let word = |w: &str| l.split(|c: char| !c.is_alphanumeric()).any(|x| x == w);
    if l.starts_with('%')
        || l.starts_with("percent")
        || l.starts_with("proportion")
        || word("mcid")
        || l.contains("responder")
    {
        Kind::Share
    } else if l.contains("change")
        || l.contains('Δ')
        || l.contains('δ')
        || word("delta")
        || l.contains("improvement")
        || l.contains("reduction")
        || l.contains("decrease")
        || l.contains("from baseline")
        || word("bl") && l.contains("from")
    {
        Kind::Change
    } else if [
        "baseline",
        "pre-treatment",
        "pretreatment",
        "pre-intervention",
        "before",
    ]
    .iter()
    .any(|b| l.starts_with(b))
        || word("bl")
    {
        Kind::Baseline
    } else {
        Kind::Level
    }
}

/// The population `label` names, if any.
fn population(label: &str) -> Option<Population> {
    let l = label
        .to_lowercase()
        .replace(['-', '\u{2010}', '\u{2011}'], " ");
    let word = |w: &str| l.split(|c: char| !c.is_alphanumeric()).any(|x| x == w);
    if l.contains("intent to treat") || l.contains("intention to treat") || word("itt") {
        Some(Population::All)
    } else if l.contains("per protocol") || l.contains("completer") || word("pp") {
        Some(Population::PerProtocol)
    } else {
        None
    }
}

/// One table row with its values, its label joined across the lines it wraps onto.
#[derive(Clone, Debug, PartialEq)]
struct Line {
    /// The row's label, as "Mean score (SD)".
    label: String,
    /// Its cells in column order.
    cells: Vec<String>,
    /// The section it is in (`Sections::labels`), if the table names any above it.
    section: Option<usize>,
}

/// A table's rows with values (`Line`) and the labels of its sections: the rows that name only a
/// label, such as "PCS" or "Per-protocol analysis".
#[derive(Clone, Debug, Default, PartialEq)]
struct Rows {
    lines: Vec<Line>,
    sections: Vec<String>,
}

/// The most words a table cell has: Larch's own reader takes a page of two columns of text for a
/// table of two columns (PMC6160664 page 13, PMC3003523 page 7), whose cells are pieces of
/// sentences ("nificant improvements in HRQoL compared with PBO plus"), and a value quoted from
/// that text is not from a table. Cells of values have a few ("− 3.55 to 2.54", "20 (%66.7)").
const CELL_WORDS: usize = 5;

/// The rows of `table` as `Rows`. A reader that follows the page's lines splits a label that
/// wraps ("Mean" with its values, then "score" and "(SD)" alone), so a label-only row that starts
/// in lower case or with a bracket, right under a row with values, ends that row's label. Any
/// other label-only row starts a section, and the label-only rows right under it end its label
/// ("Physical" then "Functioning"). A row with a cell of more than `CELL_WORDS` words is text,
/// not a table's row, and is left out.
fn rows(table: &PageTable) -> Rows {
    let mut out = Rows::default();
    // Whether the last row read had values (a line), and not only a label (a section).
    let mut after_line = false;
    let mut after_section = false;
    for (label, cells) in &table.rows {
        let label = label.trim();
        if cells
            .iter()
            .any(|c| c.split_whitespace().count() > CELL_WORDS)
        {
            (after_line, after_section) = (false, false);
            continue;
        }
        if cells.iter().any(|c| !c.trim().is_empty()) {
            out.lines.push(Line {
                label: label.to_owned(),
                cells: cells.clone(),
                section: out.sections.len().checked_sub(1),
            });
            (after_line, after_section) = (true, false);
            continue;
        }
        if label.is_empty() {
            continue;
        }
        let ends = label.starts_with(|c: char| c.is_lowercase() || "([".contains(c));
        match (
            after_line && ends,
            after_section,
            out.lines.last_mut(),
            out.sections.last_mut(),
        ) {
            (true, _, Some(line), _) => {
                line.label = format!("{} {label}", line.label);
            }
            (false, true, _, Some(section)) => {
                *section = format!("{section} {label}");
            }
            _ => {
                out.sections.push(label.to_owned());
                (after_line, after_section) = (false, true);
            }
        }
    }
    out
}

/// A cell's text as a quote is compared with it: no marks after values ("†", "*"), no spaces.
fn squeezed(text: &str) -> String {
    (text.chars())
        .filter(|c| !c.is_whitespace() && !"†‡§¶*#".contains(*c))
        .map(|c| match c {
            '\u{2212}' | '\u{2013}' => '-',
            c => c,
        })
        .collect()
}

/// Whether `cell` prints `value`, with or without a sign (a reader can drop a minus sign or set
/// it apart: "− 0.51"), at any number of decimals ("17.1" for "17.10").
fn prints(cell: &str, value: Printed) -> bool {
    let cell = cell.replace("\u{2212} ", "\u{2212}").replace("- ", "-");
    (numbers_in(&cell).iter()).any(|n| (n.value.abs() - value.value.abs()).abs() < 1e-9)
}

/// What else `rows` gives for the value in column `col` of line `at`: the labels of the other
/// lines of its section with a value in that column that measure otherwise (`kind`), when one of
/// the two is a change or a share, as "Mean change from BL"; and the same label in a section of
/// the other population, as "Total FIQ scores (Intent-to-treat analysis)". A baseline line is no
/// other measure: it is another time.
fn others(rows: &Rows, at: usize, col: usize) -> Vec<String> {
    let me = &rows.lines[at];
    let has_value = |l: &Line| l.cells.get(col).is_some_and(|c| !numbers_in(c).is_empty());
    let mine = kind(&me.label);
    let mut out: Vec<String> = Vec::new();
    for (i, o) in rows.lines.iter().enumerate() {
        let theirs = kind(&o.label);
        if i == at || o.section != me.section || !has_value(o) || theirs == Kind::Baseline {
            continue;
        }
        let measured = |k: Kind| matches!(k, Kind::Change | Kind::Share);
        if theirs != mine && (measured(mine) || measured(theirs)) && !out.contains(&o.label) {
            out.push(o.label.clone());
        }
    }
    let section = |l: &Line| l.section.map(|s| rows.sections[s].as_str());
    if let Some(mine) = section(me).and_then(population) {
        let same = me.label.to_lowercase();
        for o in &rows.lines {
            let Some(theirs) = section(o) else { continue };
            if population(theirs).is_some_and(|p| p != mine)
                && o.label.to_lowercase() == same
                && has_value(o)
            {
                out.push(format!("{} ({theirs})", o.label));
            }
        }
    }
    out
}

/// The soft problems of `row` for each of its means and spreads quoted from a table in `tables`
/// that gives another measure of it (`others`): the value's cell is found on its page by its
/// number, and by its whole text in the quote when several cells print the number. A value whose
/// cells do not all give another measure is not flagged.
pub fn other_measures(row: &Row, tables: &[PageTable]) -> Vec<Problem> {
    let read: Vec<(u32, Rows)> = tables.iter().map(|t| (t.page, rows(t))).collect();
    let mut out = Vec::new();
    for (field, c) in cited(row) {
        if !field.ends_with("_mean") && !field.ends_with("_spread") {
            continue;
        }
        let Some(c) = c else { continue };
        let Some(value) = Printed::parse(c.value.trim()) else {
            continue;
        };
        let mut hits: Vec<(&Rows, usize, usize, &str)> = Vec::new();
        for (_, rows) in read.iter().filter(|(page, _)| *page == c.page) {
            for (i, line) in rows.lines.iter().enumerate() {
                for (col, cell) in line.cells.iter().enumerate() {
                    if prints(cell, value) {
                        hits.push((rows, i, col, cell));
                    }
                }
            }
        }
        let quote = squeezed(&c.quote);
        if hits.iter().any(|h| quote.contains(&squeezed(h.3))) {
            hits.retain(|h| quote.contains(&squeezed(h.3)));
        }
        let found: Vec<Vec<String>> = (hits.iter())
            .map(|&(rows, at, col, _)| others(rows, at, col))
            .collect();
        if let Some(first) = found.first()
            && found.iter().all(|o| !o.is_empty())
        {
            out.push(Problem::OtherMeasure {
                field,
                other: first.join("; "),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta_analysis::extract::{Cited, SpreadType};

    fn table(page: u32, rows: &[(&str, &[&str])]) -> PageTable {
        PageTable {
            page,
            label: "Table 2".into(),
            words: String::new(),
            rows: (rows.iter())
                .map(|(l, c)| (l.to_string(), c.iter().map(|c| c.to_string()).collect()))
                .collect(),
        }
    }

    fn cite(value: &str, page: u32, quote: &str) -> Option<Cited> {
        Some(Cited {
            value: value.into(),
            page,
            quote: quote.into(),
        })
    }

    fn row(t: (&str, &str), c: (&str, &str), page: u32) -> Row {
        Row {
            treatment: "CZP 400 mg".into(),
            control: "Placebo".into(),
            outcome: "SF-36 improvement".into(),
            site: None,
            year: None,
            unit: None,
            time_point: None,
            measure: None,
            spread_type: SpreadType::Sd,
            treatment_mean: cite(t.0, page, t.1),
            treatment_spread: None,
            treatment_n: None,
            control_mean: cite(c.0, page, c.1),
            control_spread: None,
            control_n: None,
            p_value: None,
            note: None,
        }
    }

    /// Table 2 of PMC3003523 page 4 as Larch's own reader reads it: each label wraps onto lines of
    /// their own, and the outcome names a section.
    fn sf36() -> PageTable {
        let none: &[&str] = &["", ""];
        table(
            4,
            &[
                ("PCS", none),
                ("Mean", &["38.9 (8.9)", "31.5 (7.4)"]),
                ("score", none),
                ("(SD)", none),
                ("Mean", &["8.6 (0.4)†", "1.7 (0.6)"]),
                ("change", none),
                ("from BL", none),
                ("% MCID", &["46.1†", "11.5"]),
                ("MCS", none),
                ("Mean", &["45.4 (11.5)", "41.1 (10.8)"]),
                ("score", none),
                ("(SD)", none),
                ("Mean", &["6.4 (0.6)†", "2.1 (0.8)"]),
                ("change", none),
                ("from BL", none),
            ],
        )
    }

    #[test]
    fn wrapped_labels_are_joined_and_label_rows_start_sections() {
        let r = rows(&sf36());
        let labels: Vec<&str> = r.lines.iter().map(|l| l.label.as_str()).collect();
        assert_eq!(
            labels,
            [
                "Mean score (SD)",
                "Mean change from BL",
                "% MCID",
                "Mean score (SD)",
                "Mean change from BL"
            ]
        );
        assert_eq!(r.sections, ["PCS", "MCS"]);
        assert_eq!(r.lines[2].section, Some(0));
        assert_eq!(r.lines[3].section, Some(1));
    }

    #[test]
    fn a_score_beside_a_change_and_a_share_is_flagged_with_both() {
        let found = other_measures(&row(("38.9", "38.9 (8.9)"), ("31.5", "31.5"), 4), &[sf36()]);
        assert_eq!(found.len(), 2);
        assert!(matches!(
            &found[0],
            Problem::OtherMeasure { field: "treatment_mean", other } if other == "Mean change from BL; % MCID"
        ));
    }

    #[test]
    fn a_change_is_flagged_with_the_score_of_its_own_section_only() {
        // 1.7 is in the PCS change line only; 2.1 is MCS's.
        let found = other_measures(
            &row(("8.6", "8.6 (0.4)"), ("1.7", "1.7 (0.6)"), 4),
            &[sf36()],
        );
        assert!(matches!(
            &found[1],
            Problem::OtherMeasure { field: "control_mean", other } if other == "Mean score (SD); % MCID"
        ));
    }

    #[test]
    fn a_value_on_another_page_or_in_no_cell_is_not_flagged() {
        assert!(other_measures(&row(("38.9", "38.9"), ("31.5", "31.5"), 5), &[sf36()]).is_empty());
        assert!(other_measures(&row(("12.0", "12.0"), ("13.0", "13.0"), 4), &[sf36()]).is_empty());
    }

    #[test]
    fn levels_at_two_times_and_a_baseline_are_no_other_measure() {
        let t = table(
            3,
            &[
                ("SPADI total", &["", ""]),
                ("Baseline (mean±SD)", &["64.39±23.65", "62.63±16.58"]),
                ("Posttreatment (mean±SD)", &["44.33±2.80", "36.39±20.53"]),
                ("p", &["0.000**", "0.000**"]),
            ],
        );
        assert!(
            other_measures(&row(("44.33", "44.33±2.80"), ("36.39", "36.39"), 3), &[t]).is_empty()
        );
        // Treatments as rows, with no measure in their labels, as in a field trial.
        let t = table(
            9,
            &[
                ("Control", &["9.45", "0.34"]),
                ("Ascophyllum 1.0 L/ha", &["9.43", "0.25"]),
                ("Mean", &["9.44", "0.30"]),
            ],
        );
        assert!(other_measures(&row(("9.43", "9.43"), ("9.45", "9.45"), 9), &[t]).is_empty());
    }

    #[test]
    fn a_per_protocol_value_is_flagged_with_the_intent_to_treat_one() {
        let none: &[&str] = &["", ""];
        let t = table(
            5,
            &[
                ("Intent-to-treat analysis", none),
                ("Total FIQ scores", &["− 12.52", "− 8.21"]),
                ("Total CES-D scores", &["− 5.12", "− 1.92"]),
                ("Per-protocol analysis", none),
                ("Total FIQ scores", &["− 19.57", "− 17.10"]),
                ("Total CES-D scores", &["− 8.00", "− 4.00"]),
            ],
        );
        let found = other_measures(&row(("-17.10", "-17.10"), ("-19.57", "-19.57"), 5), &[t]);
        assert!(matches!(
            &found[0],
            Problem::OtherMeasure { field: "treatment_mean", other }
                if other == "Total FIQ scores (Intent-to-treat analysis)"
        ));
    }

    #[test]
    fn a_number_in_two_cells_is_placed_by_its_quote() {
        // 0.4 is in two change cells; quoted with its mean, it is the PCS one.
        let found = other_measures(
            &Row {
                treatment_spread: cite("0.4", 4, "8.6 (0.4)† 1.7 (0.6)"),
                ..row(("8.6", "8.6"), ("1.7", "1.7"), 4)
            },
            &[table(
                4,
                &[
                    ("Mean change from BL", &["8.6 (0.4)", "1.7 (0.6)"]),
                    ("Mean score (SD)", &["38.9 (8.9)", "31.5 (7.4)"]),
                    ("Other", &["0.4", "0.3"]),
                ],
            )],
        );
        assert!(found.iter().any(|p| matches!(
            p,
            Problem::OtherMeasure {
                field: "treatment_spread",
                ..
            }
        )));
    }

    #[test]
    fn two_columns_of_text_are_no_table() {
        let t = table(
            7,
            &[
                (
                    "Health-related quality of life",
                    &["cal Function (Figure 2). Improvements exceeding MCID were"],
                ),
                (
                    "RA patients receiving CZP plus MTX reported",
                    &["mean changes from baseline were -2.6, -2.5 and -0.8"],
                ),
                (
                    "PBO by ANCOVA",
                    &["were -1.3 and -1.2 for CZP 200 mg and 400 mg"],
                ),
            ],
        );
        assert!(rows(&t).lines.is_empty());
        assert!(other_measures(&row(("2.6", "-2.6"), ("0.8", "-0.8"), 7), &[t]).is_empty());
    }

    #[test]
    fn kinds_and_populations_are_read_from_labels() {
        assert_eq!(kind("Mean score (SD)"), Kind::Level);
        assert_eq!(kind("Mean change from BL"), Kind::Change);
        assert_eq!(kind("% MCID"), Kind::Share);
        assert_eq!(kind("Responders, n (%)"), Kind::Share);
        assert_eq!(kind("Baseline (mean±SD)"), Kind::Baseline);
        assert_eq!(kind("0.5% seaweed extract"), Kind::Level);
        assert_eq!(
            population("Per-protocol analysis"),
            Some(Population::PerProtocol)
        );
        assert_eq!(population("ITT population"), Some(Population::All));
        assert_eq!(population("Physical Functioning"), None);
    }
}
