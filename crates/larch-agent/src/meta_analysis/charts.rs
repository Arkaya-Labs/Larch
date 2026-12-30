//! Values read from a paper's charts, as lines in its prompt (a prototype, off by default).
//!
//! Some papers print their means and error bars only in a bar or point chart. When
//! `LARCH_CHARTS` names the chart reader (`bench/charts/chart_text.py`), `run::Paper::read` runs it
//! on each PDF and puts each page's chart lines before the page's text, as it does tables. Each
//! line says that its values were READ FROM A CHART, with a range, so the model can quote one like
//! a table row, and `from_chart` flags every value quoted from one for a person to check.
//!
//! The reader runs under the Python that `LARCH_CHARTS_PYTHON` names, else the table readers'
//! Python (`<data dir>/docling/venv`), which has every package it needs. On generated charts
//! (bench/charts/README.md) 97% of its values were inside their stated range. Revisit once the
//! reader ships with the table readers and a Mac run shows what it adds.

use std::{
    collections::BTreeMap,
    env,
    path::{Path, PathBuf},
    process::Command,
    sync::{LazyLock, atomic::AtomicBool},
    time::Duration,
};

use regex::Regex;
use serde::Deserialize;

use super::extract::{Problem, Row, cited};
use crate::{skills::read_papers::output_until, tool::no_window};

/// The environment variable that turns chart reading on: the path of `chart_text.py`.
pub const ENV: &str = "LARCH_CHARTS";

/// The environment variable that names the Python to run the reader with.
pub const PYTHON_ENV: &str = "LARCH_CHARTS_PYTHON";

/// How long the reader may take on one paper: about 2 s a picture, so this allows 300 pictures.
const LIMIT: Duration = Duration::from_secs(600);

/// The chart reader to run, when `LARCH_CHARTS` names one.
pub fn reader() -> Option<PathBuf> {
    env::var_os(ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// The Python to run the reader with: `LARCH_CHARTS_PYTHON`, else the table readers' Python.
fn python(data_dir: &Path) -> PathBuf {
    if let Some(p) = env::var_os(PYTHON_ENV).filter(|v| !v.is_empty()) {
        return PathBuf::from(p);
    }
    let venv = data_dir.join("docling/venv");
    if cfg!(windows) {
        venv.join("Scripts/python.exe")
    } else {
        venv.join("bin/python")
    }
}

/// What the reader prints with `--pages-json`.
#[derive(Deserialize)]
struct Output {
    pages: BTreeMap<String, Vec<String>>,
}

/// Each page's chart lines, by page from 1.
pub type ChartLines = BTreeMap<u32, Vec<String>>;

/// The chart lines of `pdf`, read by `script` under the Python for `data_dir`. A page with no
/// chart the reader could read has no entry.
pub fn read(
    script: &Path,
    pdf: &Path,
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<ChartLines, String> {
    let mut cmd = Command::new(python(data_dir));
    no_window(&mut cmd)
        .arg("-I")
        .arg(script)
        .arg(pdf)
        .arg("--pages-json");
    let out = output_until(cmd, LIMIT, stop).map_err(|e| format!("the chart reader: {e}"))?;
    parse(&out)
}

/// The reader's `--pages-json` output as lines by page.
fn parse(out: &[u8]) -> Result<ChartLines, String> {
    let read: Output =
        serde_json::from_slice(out).map_err(|e| format!("the chart reader's output: {e}"))?;
    let mut pages = ChartLines::new();
    for (page, lines) in read.pages {
        let page: u32 = page
            .parse()
            .map_err(|_| format!("the chart reader gave page \"{page}\""))?;
        if page > 0 && !lines.is_empty() {
            pages.entry(page).or_default().extend(lines);
        }
    }
    Ok(pages)
}

/// `text` (pages split by form feeds) with each page's chart lines before its own text, so a
/// page's last line, which holds its printed number, stays last. The receipts check quotes
/// against this same text, so a value quoted from a chart line passes it like a table row.
pub fn with_charts(text: &str, charts: &ChartLines) -> String {
    let mut pages: Vec<String> = text.split('\u{c}').map(str::to_owned).collect();
    for (i, page) in pages.iter_mut().enumerate() {
        if let Some(lines) = charts.get(&(i as u32 + 1)) {
            *page = format!("{}\n\n{page}", lines.join("\n"));
        }
    }
    pages.join("\u{c}")
}

/// A chart line as `with_charts` puts it at the head of a page: "[p3.c0.0 chart] ..." or
/// "[p3.c0.0.m1] ...".
static CHART_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\[p\d+\.c\d+\.\d+(?: chart|\.m\d+)\] ").expect("a valid pattern")
});

/// `page` without the chart lines `with_charts` put before its text.
pub fn without_charts(page: &str) -> &str {
    let mut rest = page;
    while CHART_LINE.is_match(rest) {
        rest = rest.split_once('\n').map_or("", |(_, r)| r);
    }
    match rest.len() == page.len() {
        true => page,
        false => rest.trim_start(),
    }
}

/// A chart mark's id as the reader prints it, "[p3.c0.0.m1]": page, picture, panel, mark.
static MARK_ID: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[p(\d+)\.c(\d+)\.(\d+)\.m(\d+)\]").expect("a valid pattern"));

/// The soft problems of `row` for values quoted from a chart line: each such value was read from
/// a picture, not printed, so a person should look at the chart.
pub fn from_chart(row: &Row) -> Vec<Problem> {
    let mut out = Vec::new();
    for (field, c) in cited(row) {
        if let Some(c) = c
            && let Some(m) = MARK_ID.find(&c.quote)
        {
            out.push(Problem::FromChart {
                field,
                mark: m.as_str().trim_matches(['[', ']']).to_owned(),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta_analysis::extract::{Cited, SpreadType};

    #[test]
    fn reads_the_pages_json() {
        let out = br#"{"pages": {"3": ["[p3.c0.0 chart] head", "[p3.c0.0.m0] 2016 | C: 248.3 \u00b1 1.9"], "9": []}}"#;
        let pages = parse(out).expect("parses");
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[&3][1], "[p3.c0.0.m0] 2016 | C: 248.3 ± 1.9");
        assert!(parse(br#"{"pages": {"x": ["a"]}}"#).is_err());
        assert!(parse(b"not json").is_err());
    }

    #[test]
    fn chart_lines_go_before_their_page() {
        let mut charts = ChartLines::new();
        charts.insert(2, vec!["[p2.c0.0.m0] A: 1.0 ± 0.1".into()]);
        let text = with_charts("one\n1\u{c}two\n2", &charts);
        let pages: Vec<&str> = text.split('\u{c}').collect();
        assert_eq!(pages[0], "one\n1");
        assert_eq!(pages[1], "[p2.c0.0.m0] A: 1.0 ± 0.1\n\ntwo\n2");
        assert!(pages[1].ends_with("2"));
    }

    #[test]
    fn chart_lines_come_off_a_page() {
        let charts = ChartLines::from([(
            1,
            vec![
                "[p1.c0.0 chart] Values below were READ FROM A CHART.".to_owned(),
                "[p1.c0.0.m0] C: 4.2 ± 0.1".to_owned(),
            ],
        )]);
        let text = with_charts("Fig. 1. Yield.\nTable 1 5.42", &charts);
        assert!(text.starts_with("[p1.c0.0 chart]"), "{text}");
        assert_eq!(without_charts(&text), "Fig. 1. Yield.\nTable 1 5.42");
        assert_eq!(without_charts("Plain page 1.2"), "Plain page 1.2");
    }

    #[test]
    fn values_quoted_from_a_chart_are_flagged() {
        let cite = |quote: &str| {
            Some(Cited {
                value: "248.3".into(),
                page: 3,
                quote: quote.into(),
            })
        };
        let mut row = Row {
            treatment: "LSS".into(),
            control: "C".into(),
            outcome: "seed yield".into(),
            site: None,
            year: None,
            unit: None,
            time_point: None,
            measure: None,
            spread_type: SpreadType::Se,
            treatment_mean: None,
            treatment_spread: None,
            treatment_n: None,
            control_mean: None,
            control_spread: None,
            control_n: None,
            p_value: None,
            note: None,
        };
        row.control_mean = cite("[p3.c0.0.m0] 2016 | C: 248.3 ± 1.9");
        row.treatment_mean = cite("Table 2 | 319.8");
        let found = from_chart(&row);
        assert_eq!(found.len(), 1);
        assert!(
            matches!(&found[0], Problem::FromChart { field: "control_mean", mark } if mark == "p3.c0.0.m0")
        );
        assert!(!found[0].sure());
    }
}
