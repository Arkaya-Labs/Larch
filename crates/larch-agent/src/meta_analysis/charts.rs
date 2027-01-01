//! Values read from a paper's charts, as lines in its prompt (a prototype, off by default).
//!
//! Some papers print their means and error bars only in a bar or point chart. When the chart
//! reader (`bench/charts/chart_text.py`) is there (`reader`), `run::Paper::read` runs it on each
//! PDF and puts each page's chart lines before the page's text, as it does tables. Each line says
//! that its values were READ FROM A CHART, with a range, so the model can quote one like a table
//! row, and `from_chart` flags every value quoted from one for a person to check.
//!
//! The reader is the one `LARCH_CHARTS` names, else `<data dir>/charts/chart_text.py` when it is
//! installed there (`DIR`), so the app, which gets no environment when opened from Finder, reads
//! charts as the Mac runs did; `LARCH_CHARTS=0` turns it off. It runs under the Python that
//! `LARCH_CHARTS_PYTHON` names, else the chart folder's own (`DIR/python`), else the table readers'
//! (`<data dir>/docling/venv`). On generated charts (bench/charts/README.md) 97% of its values were
//! inside their stated range. A paper whose charts cannot be read is read without chart lines, as
//! it would be with no reader. Revisit once the reader ships with the table readers.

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
use crate::{
    folio::{Doc, cite::compared},
    skills::read_papers::output_until,
    tool::no_window,
};

/// The environment variable that names the chart reader, the path of `chart_text.py`, or turns
/// chart reading off with `0`.
pub const ENV: &str = "LARCH_CHARTS";

/// The chart folder in the data folder: `chart_text.py` and `read_chart.py`, and the Python that
/// runs them in `python/` (a python-build-standalone install with the reader's packages).
pub const DIR: &str = "charts";

/// The environment variable that names the Python to run the reader with.
pub const PYTHON_ENV: &str = "LARCH_CHARTS_PYTHON";

/// How long the reader may take on one paper: about 2 s a picture, so this allows 300 pictures.
const LIMIT: Duration = Duration::from_secs(600);

/// The chart reader to run: the one `LARCH_CHARTS` names, none when it is `0`, else the chart
/// folder's when it is installed in `data_dir`.
pub fn reader(data_dir: &Path) -> Option<PathBuf> {
    reader_for(env::var_os(ENV), data_dir)
}

/// `reader` with `LARCH_CHARTS` as `set`.
fn reader_for(set: Option<std::ffi::OsString>, data_dir: &Path) -> Option<PathBuf> {
    match set.filter(|v| !v.is_empty()) {
        Some(v) if v == "0" => None,
        Some(v) => Some(PathBuf::from(v)),
        None => Some(data_dir.join(DIR).join("chart_text.py")).filter(|p| p.is_file()),
    }
}

/// The Python to run the reader with: `LARCH_CHARTS_PYTHON`, else the chart folder's own, else
/// the table readers'.
fn python(data_dir: &Path) -> PathBuf {
    if let Some(p) = env::var_os(PYTHON_ENV).filter(|v| !v.is_empty()) {
        return PathBuf::from(p);
    }
    let own = match cfg!(windows) {
        true => data_dir.join(DIR).join("python/python.exe"),
        false => data_dir.join(DIR).join("python/bin/python3"),
    };
    if own.is_file() {
        return own;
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

/// A chart line as `with_charts` puts it at the head of a page: "[p3.c0.0 chart] ...",
/// "[p3.c0.0.m1] ...", or, with `LARCH_CHARTS_UNCERTAIN=1`, an uncertain mean "[p3.c0.0.m1u] ..."
/// and its error bar "[p3.c0.0.m1e] ..." (`uncertain`).
static CHART_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\[(p\d+\.c\d+\.\d+)(?: chart|\.m\d+[ue]?)\] ").expect("a valid pattern")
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

/// The charts `with_charts` put at the head of `page`, one per panel: each its lines together
/// (the "[p3.c0.0 chart]" line and the "[p3.c0.0.mN]" marks of panel "p3.c0.0"), in order.
pub fn panels(page: &str) -> Vec<&str> {
    let mut out: Vec<(&str, usize, usize)> = Vec::new();
    let mut at = 0;
    while let Some(id) = CHART_LINE.captures(&page[at..]).and_then(|c| c.get(1)) {
        let id = id.as_str();
        let end = page[at..].find('\n').map_or(page.len(), |n| at + n);
        match out.last_mut() {
            Some((last, _, last_end)) if *last == id => *last_end = end,
            _ => out.push((id, at, end)),
        }
        if end == page.len() {
            break;
        }
        at = end + 1;
    }
    out.into_iter()
        .map(|(_, start, end)| &page[start..end])
        .collect()
}

/// A chart mark's id as the reader prints it, "[p3.c0.0.m1]": page, picture, panel, mark, and
/// "u" or "e" for an uncertain mean or error bar (`uncertain`).
static MARK_ID: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\[p(\d+)\.c(\d+)\.(\d+)\.m(\d+)[ue]?\]").expect("a valid pattern")
});

/// Whether chart mark `mark` ("p3.c0.0.m1u") is one the reader would leave out by default and
/// gives only with `LARCH_CHARTS_UNCERTAIN=1`: a mean ("u") or error bar ("e") a person must check
/// by eye. On generated charts 57 of 58 such means were within 2% (bench/charts/README.md).
pub fn uncertain(mark: &str) -> bool {
    mark.ends_with(['u', 'e'])
}

/// The soft problems of `row` for values quoted from a chart line of `doc`: each such value was
/// read from a picture, not printed, so a person should look at the chart. A quote is from a chart
/// when it names a mark ("[p3.c0.0.m1]") or, as the model often leaves the id out ("2016 / Kelpak
/// SL | HDS: 337.8 ± 1.9", Mac, 31 Dec), when it is in a chart line of its page and not in the
/// page's printed text.
pub fn from_chart(row: &Row, doc: &Doc) -> Vec<Problem> {
    let mut out = Vec::new();
    for (field, c) in cited(row) {
        let Some(c) = c else { continue };
        let mark = match MARK_ID.find(&c.quote) {
            Some(m) => Some(m.as_str().trim_matches(['[', ']']).to_owned()),
            None => chart_line_of(&c.quote, c.page, doc),
        };
        if let Some(mark) = mark {
            out.push(Problem::FromChart { field, mark });
        }
    }
    out
}

/// The id of the chart line of page `page` (from 1) of `doc` that holds `quote`: "p3.c0.0.m1" for
/// a mark, "p3.c0.0" for a chart's own line. None when the page's printed text holds it too.
fn chart_line_of(quote: &str, page: u32, doc: &Doc) -> Option<String> {
    let quote = compared(quote, false).0;
    let p = doc.pages.get((page as usize).checked_sub(1)?)?;
    let text = doc.text.get(p.start..p.end)?.trim_start();
    if quote.is_empty() || compared(without_charts(text), false).0.contains(&quote) {
        return None;
    }
    let line = (text.lines())
        .take_while(|l| CHART_LINE.is_match(l))
        .find(|l| compared(l, false).0.contains(&quote))?;
    let id = &line[1..line.find(']')?];
    Some(id.trim_end_matches(" chart").to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folio::{Rep, source};
    use crate::meta_analysis::extract::{Cited, SpreadType};
    use std::fs;

    #[test]
    fn the_installed_reader_is_used_unless_turned_off() {
        let dir = tempfile::tempdir().expect("a temp dir");
        assert_eq!(reader_for(None, dir.path()), None, "nothing installed");
        let script = dir.path().join(DIR).join("chart_text.py");
        fs::create_dir_all(script.parent().unwrap()).unwrap();
        fs::write(&script, "").unwrap();
        assert_eq!(reader_for(None, dir.path()), Some(script.clone()));
        assert_eq!(reader_for(Some("".into()), dir.path()), Some(script));
        assert_eq!(reader_for(Some("0".into()), dir.path()), None);
        assert_eq!(
            reader_for(Some("/x/chart_text.py".into()), dir.path()),
            Some(PathBuf::from("/x/chart_text.py"))
        );
    }

    #[test]
    fn the_chart_folder_python_comes_before_the_table_readers() {
        let dir = tempfile::tempdir().expect("a temp dir");
        if env::var_os(PYTHON_ENV).is_some() {
            return;
        }
        assert!(python(dir.path()).starts_with(dir.path().join("docling/venv")));
        let own = match cfg!(windows) {
            true => dir.path().join(DIR).join("python/python.exe"),
            false => dir.path().join(DIR).join("python/bin/python3"),
        };
        fs::create_dir_all(own.parent().unwrap()).unwrap();
        fs::write(&own, "").unwrap();
        assert_eq!(python(dir.path()), own);
    }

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
    fn a_page_s_charts_come_apart_by_panel() {
        let mut charts = ChartLines::new();
        let lines = [
            "[p2.c0.0 chart] Yield (t/ha) by year",
            "[p2.c0.0.m0] 2016 | C: 1.0 ± 0.1",
            "[p2.c0.0.m1] 2017 | C: 1.2 ± 0.1",
            "[p2.c0.1 chart] Height (cm)",
            "[p2.c0.1.m0] C: 40.0 ± 2.0",
        ];
        charts.insert(2, lines.iter().map(|l| l.to_string()).collect());
        let text = with_charts("one\u{c}two\n2", &charts);
        let page = text.split('\u{c}').nth(1).unwrap();
        assert_eq!(panels(page), [lines[..3].join("\n"), lines[3..].join("\n")]);
        assert_eq!(without_charts(page), "two\n2");
        assert!(panels("two\n2").is_empty());
        assert_eq!(panels(lines[4]), [lines[4]]);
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
        let charts = ChartLines::from([(
            3,
            vec![
                "[p3.c0.0 chart] Values below were READ FROM A CHART.".to_owned(),
                "[p3.c0.0.m0] 2016 | C: 248.3 ± 1.9".to_owned(),
                "[p3.c0.0.m1] 2016 | LSS: 319.8 ± 2.0".to_owned(),
            ],
        )]);
        let text = with_charts("one\u{c}two\u{c}Fig. 1. Yield.\nTable 2 | 319.8", &charts);
        let doc = source::doc(0, "t.pdf", "", Rep::Pdf, text);
        row.control_mean = cite("[p3.c0.0.m0] 2016 | C: 248.3 ± 1.9");
        row.treatment_mean = cite("Table 2 | 319.8");
        let found = from_chart(&row, &doc);
        assert_eq!(found.len(), 1);
        assert!(
            matches!(&found[0], Problem::FromChart { field: "control_mean", mark } if mark == "p3.c0.0.m0")
        );
        assert!(!found[0].sure());
        // The model left the mark's id out of its quote: still from the chart.
        row.control_mean = cite("2016 | C:  248.3 ± 1.9");
        let found = from_chart(&row, &doc);
        assert!(
            matches!(&found[..], [Problem::FromChart { field: "control_mean", mark }] if mark == "p3.c0.0.m0"),
            "{found:?}"
        );
        // A quote the page also prints is not from the chart; one on another page is not checked.
        row.control_mean = cite("319.8");
        assert!(from_chart(&row, &doc).is_empty());
        row.control_mean = Some(Cited {
            page: 2,
            ..cite("2016 | C: 248.3").unwrap()
        });
        assert!(from_chart(&row, &doc).is_empty());
    }

    #[test]
    fn uncertain_chart_values_are_their_own_marks() {
        let lines = [
            "[p3.c0.0 chart] Values below were READ FROM A CHART.",
            "[p3.c0.0.m0] 2016 | C: 248.3 (read to within 1.9)",
            "[p3.c0.0.m1u] 2016 | LSS: 319.8 (read to within 7.0) UNCERTAIN",
            "[p3.c0.0.m1e] 2016 | LSS: error bar half-length 7.3 UNCERTAIN",
        ];
        let charts = ChartLines::from([(3, lines.iter().map(|l| l.to_string()).collect())]);
        let text = with_charts("one\u{c}two\u{c}Fig. 1. Yield.", &charts);
        let page = text.split('\u{c}').nth(2).unwrap();
        assert_eq!(without_charts(page), "Fig. 1. Yield.");
        assert_eq!(panels(page), [lines.join("\n")]);
        let doc = source::doc(0, "t.pdf", "", Rep::Pdf, text.clone());
        let quoted = |quote: &str| Row {
            treatment: "LSS".into(),
            control: "C".into(),
            outcome: "seed yield".into(),
            site: None,
            year: None,
            unit: None,
            time_point: None,
            measure: None,
            spread_type: SpreadType::Se,
            treatment_mean: Some(Cited {
                value: "319.8".into(),
                page: 3,
                quote: quote.into(),
            }),
            treatment_spread: None,
            treatment_n: None,
            control_mean: None,
            control_spread: None,
            control_n: None,
            p_value: None,
            note: None,
        };
        for (quote, mark) in [
            ("[p3.c0.0.m1u] 2016 | LSS: 319.8", "p3.c0.0.m1u"),
            ("2016 | LSS: 319.8", "p3.c0.0.m1u"),
            (
                "[p3.c0.0.m1e] 2016 | LSS: error bar half-length 7.3",
                "p3.c0.0.m1e",
            ),
        ] {
            let found = from_chart(&quoted(quote), &doc);
            assert!(
                matches!(&found[..], [Problem::FromChart { field: "treatment_mean", mark: m }] if m == mark),
                "{quote}: {found:?}"
            );
            assert!(uncertain(mark));
        }
        assert!(!uncertain("p3.c0.0.m0") && !uncertain("p3.c0.0"));
    }
}
