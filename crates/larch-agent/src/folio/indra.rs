//! PDF tables read by Indra OCR's tiny models (Apache 2.0, code and weights,
//! <https://huggingface.co/datalab-to/indra-tiny>), when they are installed: the second reader
//! `cells` checks Docling's cells against. Indra reads each page's text layer where it passes its
//! checks and the page picture elsewhere, and finds the rows and columns with its own models.
//! On 52 open-access crop papers (28 Dec 2026), it read the same as Docling on 32.6% of the cells,
//! against 19.3% for `table::table`, as often right (98%), and flagged fewer of Docling's right
//! cells (7.0% against 9.1%).
//!
//! Only the tiny models: Indra's default ones (`datalab-to/indra-ocr`) are under a modified
//! OpenRAIL-M license that forbids use in a product that competes with Datalab's, so Larch always
//! asks for `--variant tiny`. Larch never installs or downloads them: setup (`larch-setup tables
//! get`) or `scripts/install-table-readers.sh` puts the program and the models in `<data dir>/indra/`. It
//! runs offline (`HF_HUB_OFFLINE=1`), so a missing model is an error, not a download.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::AtomicBool,
    time::Duration,
};

use serde_json::Value;

use super::{
    docling::{self, Found},
    table::{Cell, Grid},
};
use crate::{skills::read_papers::output_until, tool::no_window, web::extract};

/// How long Indra may take on one document: a 33-page paper took 9 s on one Linux core.
const LIMIT: Duration = Duration::from_secs(10 * 60);

/// Bumped when what the cache keeps changes, so an older cache is read again.
const CACHE: u32 = 1;

/// The most places (rows times columns) of one table: more is a broken table, not a paper's.
pub(super) const MAX_PLACES: usize = 1 << 20;

/// The indra-ocr program to run: the one `LARCH_INDRA` names, else the one setup
/// or `scripts/install-table-readers.sh` put in `<data_dir>/indra/venv`; none when that is not
/// installed, and an error when `LARCH_INDRA` names no file.
pub fn program(data_dir: &Path) -> Result<Option<PathBuf>, String> {
    let venv = data_dir.join("indra/venv");
    let installed = match cfg!(windows) {
        true => venv.join("Scripts/indra-ocr.exe"),
        false => venv.join("bin/indra-ocr"),
    };
    docling::named("LARCH_INDRA", env::var_os("LARCH_INDRA"), installed)
}

/// The tables Indra's tiny models find in `pdf`, whose bytes hash to `sha256`, page by page: from
/// `<data_dir>/agent/extract/` when this version of Indra read the file before, else by running
/// `program`, then kept there. The models come from `<data_dir>/indra/models` when it is there.
/// `stop` ends the run, and a run on another file waits for it (`docling::one_at_a_time`). A read
/// that failed is not tried again in this process, unless `stop` ended it.
pub fn tables(
    program: &Path,
    pdf: &Path,
    sha256: &str,
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<Vec<Found>, String> {
    // The hash names the cache file: check it before Indra runs.
    docling::cache_file(data_dir, sha256, "", "")?;
    docling::once((program, sha256, None), stop, || {
        run(program, pdf, sha256, data_dir, stop)
    })
}

/// `tables` but for its memory of failures.
fn run(
    program: &Path,
    pdf: &Path,
    sha256: &str,
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<Vec<Found>, String> {
    let version = docling::version_once(program, &["--version"], "Indra", version, stop)?;
    let (dir, cached) = docling::cache_file(
        data_dir,
        sha256,
        &format!("indra{CACHE}"),
        &format!("{version}-tiny"),
    )?;
    let kept = || serde_json::from_slice(&fs::read(&cached).ok()?).ok();
    if let Some(found) = kept() {
        return Ok(found);
    }
    let _running = docling::one_at_a_time(stop)?;
    // Another question about the file may have read it while this one waited.
    if let Some(found) = kept() {
        return Ok(found);
    }
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut cmd = Command::new(program);
    no_window(&mut cmd)
        .env("HF_HUB_OFFLINE", "1")
        .arg(pdf)
        .args(["--variant", "tiny", "--format", "json"]);
    let models = data_dir.join("indra/models");
    if models.is_dir() {
        cmd.arg("--model-dir").arg(&models);
    }
    let said = output_until(cmd, LIMIT, stop).map_err(|e| format!("Indra: {e}"))?;
    let found = parse(&String::from_utf8_lossy(&said))?;
    docling::keep(&cached, &found);
    Ok(found)
}

/// "1.3.1" from the "indra-ocr 1.3.1" that `indra-ocr --version` prints.
fn version(said: &str) -> Option<String> {
    let v = said.trim().strip_prefix("indra-ocr ")?.trim();
    (!v.is_empty() && !v.contains(char::is_whitespace)).then(|| v.to_owned())
}

/// The tables of Indra's JSON lines, one line a page with its `page` from 0 and its `markdown`,
/// whose tables are HTML.
fn parse(said: &str) -> Result<Vec<Found>, String> {
    let mut found = Vec::new();
    for line in said.lines().filter(|l| !l.trim().is_empty()) {
        let page: Value = serde_json::from_str(line).map_err(|e| format!("Indra's output: {e}"))?;
        let n = (page["page"].as_u64())
            .ok_or_else(|| "Indra's output: a page with no number".to_owned())?;
        let markdown = page["markdown"].as_str().unwrap_or("");
        let grids = extract::table_cells(markdown).into_iter().filter_map(grid);
        found.extend(grids.map(|grid| Found {
            page: n as usize + 1,
            grid,
        }));
    }
    Ok(found)
}

/// A table's rows of cells as a grid. The header is the leading rows of `<th>` and blank cells,
/// else the rows the first row's cells span down, at least one, never all of them. A header cell
/// that spans columns is one `Cell` over them, and blank in the rows below its first that it
/// spans; a body cell's text is in every place it spans. None for a table with no body row.
fn grid(rows: Vec<Vec<extract::TableCell>>) -> Option<Grid> {
    let rows: Vec<_> = rows.into_iter().filter(|r| !r.is_empty()).collect();
    let n = rows.len();
    let spans: usize = rows.iter().flatten().map(|c| c.cols).sum();
    // One row is all header.
    if n < 2 || spans.saturating_mul(n) > MAX_PLACES {
        return None;
    }
    // Each place of the table: the cell over it, and the row and column the cell starts at.
    type Place<'a> = Option<(&'a extract::TableCell, usize, usize)>;
    let mut place: Vec<Vec<Place>> = vec![Vec::new(); n];
    for (r, row) in rows.iter().enumerate() {
        let mut k = 0;
        for cell in row {
            while place[r].get(k).is_some_and(Option::is_some) {
                k += 1;
            }
            for line in &mut place[r..n.min(r + cell.rows)] {
                if line.len() < k + cell.cols {
                    line.resize(k + cell.cols, None);
                }
                for slot in &mut line[k..k + cell.cols] {
                    *slot = Some((cell, r, k));
                }
            }
            k += cell.cols;
        }
    }
    let width = place.iter().map(Vec::len).max()?;
    for line in &mut place {
        line.resize(width, None);
    }
    // A body cell's value holds at every place it spans: the second reader then has a value
    // there to set beside Docling's (one broken table in the test papers showed only that way).
    let text = |r: usize, k: usize| {
        place[r][k]
            .map(|(c, _, _)| c.text.clone())
            .unwrap_or_default()
    };
    let head = |row: &Vec<Place>| {
        let th = |s: &Place| s.is_some_and(|(c, _, _)| c.head);
        row.iter().any(th)
            && (row.iter()).all(|s| th(s) || s.is_none_or(|(c, _, _)| c.text.is_empty()))
    };
    let mut n_head = place[..n - 1].iter().take_while(|r| head(r)).count();
    if n_head == 0 {
        let down = rows[0].iter().map(|c| c.rows).max().unwrap_or(1);
        n_head = down.clamp(1, n - 1);
    }
    let header = (0..n_head)
        .map(|r| {
            let mut out = Vec::new();
            let mut k = 0;
            while k < width {
                let (span, text) = match place[r][k] {
                    Some((c, r0, k0)) if k0 == k => {
                        let named = (r0 == r).then(|| c.text.clone());
                        (c.cols.min(width - k), named.unwrap_or_default())
                    }
                    _ => (1, String::new()),
                };
                out.push(Cell { text, span });
                k += span;
            }
            out
        })
        .collect();
    let body: Vec<Vec<String>> = (n_head..n)
        .map(|r| (0..width).map(|k| text(r, k)).collect())
        .filter(|row: &Vec<String>| row.iter().any(|c| !c.trim().is_empty()))
        .collect();
    (!body.is_empty()).then_some(Grid {
        caption: Vec::new(),
        header,
        body,
        notes: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(text: &str, span: usize) -> Cell {
        Cell {
            text: text.to_owned(),
            span,
        }
    }

    #[test]
    fn a_page_table_becomes_a_grid_with_its_spanning_header_and_row_labels() {
        let html = "<table><tr><th rowspan=\\\"2\\\">Treatment</th><th colspan=\\\"2\\\">Yield (t/ha)</th></tr>\
                    <tr><th>2021</th><th>2022</th></tr>\
                    <tr><td rowspan=\\\"2\\\">N0</td><td>5.42</td><td>5.1</td></tr>\
                    <tr><td>5.0</td><td>4.9</td></tr></table>";
        let said = format!(
            "{{\"page\": 0, \"markdown\": \"text\"}}\n{{\"page\": 3, \"markdown\": \"{html}\"}}\n"
        );
        let found = parse(&said).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].page, 4);
        let g = &found[0].grid;
        assert_eq!(
            g.header,
            [
                vec![cell("Treatment", 1), cell("Yield (t/ha)", 2)],
                vec![cell("", 1), cell("2021", 1), cell("2022", 1)],
            ]
        );
        assert_eq!(g.body, [["N0", "5.42", "5.1"], ["N0", "5.0", "4.9"]]);
    }

    #[test]
    fn a_table_with_no_header_cells_takes_its_first_row_as_the_header() {
        let html =
            "<table><tr><td>Site</td><td>pH</td></tr><tr><td>A</td><td>6.1</td></tr></table>";
        let g = grid(extract::table_cells(html).remove(0)).unwrap();
        assert_eq!(g.header, [vec![cell("Site", 1), cell("pH", 1)]]);
        assert_eq!(g.body, [["A", "6.1"]]);
        // One row is all header: no body, no table.
        let one = "<table><tr><th>Site</th><th>pH</th></tr></table>";
        assert_eq!(grid(extract::table_cells(one).remove(0)), None);
    }

    #[test]
    fn a_huge_span_is_not_a_table_and_bad_output_is_an_error() {
        let wide =
            "<table><tr><td colspan=1000>a</td></tr><tr><td colspan=1000>b</td></tr></table>";
        let mut cells = extract::table_cells(wide).remove(0);
        cells.extend((0..1100).map(|_| extract::table_cells(wide).remove(0).remove(0)));
        assert_eq!(grid(cells), None);
        assert!(parse("not json").is_err());
        assert!(parse("{\"markdown\": \"\"}").is_err());
        assert_eq!(version("indra-ocr 1.3.1\n").as_deref(), Some("1.3.1"));
        assert_eq!(version("something else"), None);
    }

    #[test]
    fn a_missing_program_is_none_and_a_bad_hash_runs_nothing() {
        let dir = tempfile::tempdir().unwrap();
        if env::var_os("LARCH_INDRA").is_none() {
            assert_eq!(program(dir.path()), Ok(None));
        }
        let bad = tables(
            Path::new("/no/indra"),
            Path::new("x.pdf"),
            "../x",
            dir.path(),
            &AtomicBool::new(false),
        );
        assert!(bad.unwrap_err().starts_with("not a SHA-256"));
    }
}
