//! PDF tables read by POTATR (Kensho, MIT license, code and weights,
//! <https://huggingface.co/kensho/POTATR-v1.1-Pub>), when it is installed and
//! `LARCH_PDF_POTATR=1`: the second reader `cells` checks Docling's cells against, in place of
//! Indra. POTATR finds each table on the page's picture, with its rows, columns, headers and
//! spanning cells, and fills the cells with the page's own words.
//!
//! On 58 open-access crop papers (30 Dec 2026; 15,256 answer-key cells, matched by the answer
//! key's labels), Docling and POTATR read the same on 56% of the cells, 99.4% of them right;
//! POTATR read otherwise on 51% and 71% of Docling's wrong cells (two sets of papers) and 1% of
//! its right ones. Docling's mistakes are mostly its rows or headers read wrong, so `cells` pairs
//! POTATR's cells with Docling's by their place in the table, not by Docling's labels: then
//! `Second::Same` covers 61 and 50% of the cells, 99.2 and 98.8% right, and `Second::Differs` or
//! `Second::Elsewhere` flags 46 and 38% of Docling's wrong cells and 5 and 4% of its right ones.
//! Indra, paired by label, covers 30 and 31% (99.7 and 99.2% right) and flags 3 and 19% of the
//! wrong cells and 5 and 2% of the right ones. Most catches fall in a few tables of 5 and 6 papers.
//!
//! `scripts/install-table-readers.sh` installs POTATR's code into Docling's Python environment,
//! and `scripts/potatr-tables.py` and the weights into `<data dir>/potatr/`. Nothing here
//! downloads.

use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::AtomicBool,
};

use serde::Deserialize;

use super::{
    docling::{self, Found},
    indra,
};
use crate::{skills::read_papers::output_until, tool::no_window, web::extract};

/// How long POTATR may take on one document: a 10-page paper took 13 s on four Linux cores.
const LIMIT: std::time::Duration = std::time::Duration::from_secs(10 * 60);

/// Bumped when what the cache keeps changes, so an older cache is read again.
const CACHE: u32 = 1;

/// The most places (rows times columns) of one table: more is a broken table, not a paper's.
const MAX_PLACES: usize = 1 << 20;

/// Whether POTATR, when installed, is the second reader in place of Indra: `LARCH_PDF_POTATR=1`.
// ponytail: a switch while the meta-analysis checks measure it; on by default (and Indra goes)
// once they keep it
pub fn enabled() -> bool {
    env::var_os("LARCH_PDF_POTATR").is_some_and(|v| v == "1")
}

/// How to run POTATR: a program and the arguments that come before the PDF's path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    /// The program.
    pub path: PathBuf,
    /// Its first arguments.
    pub args: Vec<OsString>,
}

/// The program `LARCH_POTATR` names, given `--models <data_dir>/potatr/models`; else Docling's
/// Python running `<data_dir>/potatr/potatr-tables.py`, when it, the script and the weights are
/// there.
pub fn program(data_dir: &Path) -> Option<Program> {
    let dir = data_dir.join("potatr");
    let models = || {
        vec![
            OsString::from("--models"),
            dir.join("models").into_os_string(),
        ]
    };
    if let Some(p) = env::var_os("LARCH_POTATR") {
        let path = PathBuf::from(p);
        return path.is_file().then(|| Program {
            path,
            args: models(),
        });
    }
    let venv = data_dir.join("docling/venv");
    let python = match cfg!(windows) {
        true => venv.join("Scripts/python.exe"),
        false => venv.join("bin/python"),
    };
    let script = dir.join("potatr-tables.py");
    let weights = dir.join("models/POTATR-v1.1-Pub.safetensors");
    (python.is_file() && script.is_file() && weights.is_file()).then(|| {
        let mut args = vec![OsString::from("-I"), script.into_os_string()];
        args.extend(models());
        Program { path: python, args }
    })
}

/// The tables POTATR finds in `pdf`, whose bytes hash to `sha256`, page by page: from
/// `<data_dir>/agent/extract/` when this version read the file before, else by running `program`,
/// then kept there. `stop` ends the run.
pub fn tables(
    program: &Program,
    pdf: &Path,
    sha256: &str,
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<Vec<Found>, String> {
    // The hash names the cache file: check it before POTATR runs.
    docling::cache_file(data_dir, sha256, "", "")?;
    // The script's own arguments without --models, then --version.
    let mut ask: Vec<String> = (program.args.iter())
        .take_while(|a| *a != "--models")
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    ask.push("--version".into());
    let ask: Vec<&str> = ask.iter().map(String::as_str).collect();
    let version = docling::version_once(&program.path, &ask, "POTATR", version, stop)?;
    let (dir, cached) = docling::cache_file(data_dir, sha256, &format!("potatr{CACHE}"), &version)?;
    if let Some(found) = (fs::read(&cached).ok()).and_then(|b| serde_json::from_slice(&b).ok()) {
        return Ok(found);
    }
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut cmd = Command::new(&program.path);
    no_window(&mut cmd)
        .env("HF_HUB_OFFLINE", "1")
        .args(&program.args)
        .arg(pdf);
    let said = output_until(cmd, LIMIT, stop).map_err(|e| format!("POTATR: {e}"))?;
    let found = parse(&String::from_utf8_lossy(&said))?;
    docling::keep(&cached, &found);
    Ok(found)
}

/// "1+0.2.0" from the "potatr-tables 1 potatr 0.2.0" that `potatr-tables.py --version` prints:
/// the script's version and POTATR's.
fn version(said: &str) -> Option<String> {
    let mut words = said.split_whitespace();
    match (words.next(), words.next(), words.next(), words.next()) {
        (Some("potatr-tables"), Some(script), Some("potatr"), Some(code)) => {
            Some(format!("{script}+{code}"))
        }
        _ => None,
    }
}

#[derive(Deserialize)]
struct Page {
    page: usize,
    tables: Vec<Table>,
}

#[derive(Deserialize)]
struct Table {
    cells: Vec<PotatrCell>,
}

#[derive(Deserialize)]
struct PotatrCell {
    rows: Vec<usize>,
    columns: Vec<usize>,
    #[serde(default)]
    header: bool,
    #[serde(default)]
    text: String,
}

/// The tables of the script's JSON lines, one line a page.
fn parse(said: &str) -> Result<Vec<Found>, String> {
    let mut found = Vec::new();
    for line in said.lines().filter(|l| !l.trim().is_empty()) {
        let page: Page = serde_json::from_str(line).map_err(|e| format!("POTATR's output: {e}"))?;
        let grids = (page.tables.into_iter())
            .filter_map(|t| rows(t.cells))
            .filter_map(indra::grid);
        found.extend(grids.map(|grid| Found {
            page: page.page,
            grid,
        }));
    }
    Ok(found)
}

/// A table's cells as rows of cells the way HTML gives them: each row the cells that start in it,
/// left to right, a place no cell covers an empty cell, so `indra::grid` places each where POTATR
/// put it. None for a table with no cells or too many places. A cell over a place an earlier one
/// took is left out.
fn rows(cells: Vec<PotatrCell>) -> Option<Vec<Vec<extract::TableCell>>> {
    let span = |v: &[usize]| Some((*v.iter().min()?, *v.iter().max()?));
    let n = cells
        .iter()
        .filter_map(|c| span(&c.rows))
        .map(|s| s.1 + 1)
        .max()?;
    let width = (cells.iter().filter_map(|c| span(&c.columns)))
        .map(|s| s.1 + 1)
        .max()?;
    if n.saturating_mul(width) > MAX_PLACES {
        return None;
    }
    // Which cell owns each place.
    let mut owner: Vec<Vec<Option<usize>>> = vec![vec![None; width]; n];
    let mut kept = Vec::new();
    for (i, c) in cells.iter().enumerate() {
        let (Some((r0, r1)), Some((k0, k1))) = (span(&c.rows), span(&c.columns)) else {
            continue;
        };
        if (r0..=r1).any(|r| (k0..=k1).any(|k| owner[r][k].is_some())) {
            continue;
        }
        for line in &mut owner[r0..=r1] {
            for slot in &mut line[k0..=k1] {
                *slot = Some(i);
            }
        }
        kept.push((i, r0, r1, k0, k1));
    }
    let start: std::collections::HashMap<(usize, usize), (usize, usize, usize)> = (kept.iter())
        .map(|&(i, r0, r1, k0, k1)| ((r0, k0), (i, r1 - r0 + 1, k1 - k0 + 1)))
        .collect();
    let rows = (owner.iter().enumerate())
        .map(|(r, places)| {
            let mut row = Vec::new();
            for (k, place) in places.iter().enumerate() {
                match (place, start.get(&(r, k))) {
                    (Some(_), Some(&(i, rows, cols))) => row.push(extract::TableCell {
                        head: cells[i].header,
                        text: cells[i].text.trim().to_owned(),
                        rows,
                        cols,
                    }),
                    // Part of a cell that starts above or to the left.
                    (Some(_), None) => {}
                    (None, _) => row.push(extract::TableCell {
                        head: false,
                        text: String::new(),
                        rows: 1,
                        cols: 1,
                    }),
                }
            }
            row
        })
        .collect();
    Some(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folio::table::Cell;

    fn cell(text: &str, span: usize) -> Cell {
        Cell {
            text: text.to_owned(),
            span,
        }
    }

    #[test]
    fn a_page_table_becomes_a_grid_with_its_spanning_header_and_row_labels() {
        let c = |r: &[usize], k: &[usize], head: bool, text: &str| {
            format!(
                "{{\"rows\": {r:?}, \"columns\": {k:?}, \"header\": {head}, \"text\": \"{text}\"}}"
            )
        };
        let cells = [
            c(&[0, 1], &[0], true, "Treatment"),
            c(&[0], &[1, 2], true, "Yield (t/ha)"),
            c(&[1], &[1], true, "2021"),
            c(&[1], &[2], true, "2022"),
            c(&[2, 3], &[0], false, "N0"),
            c(&[2], &[1], false, "5.42"),
            c(&[2], &[2], false, "5.1"),
            c(&[3], &[1], false, "5.0"),
            // Place (3, 2) has no cell: an empty one, not the next row's cell, goes there.
            c(&[4], &[0], false, "N1"),
            c(&[4], &[1], false, "6.0"),
            c(&[4], &[2], false, "6.2"),
        ];
        let said = format!(
            "{{\"page\": 1, \"tables\": []}}\n{{\"page\": 4, \"tables\": [{{\"cells\": [{}]}}]}}\n",
            cells.join(", ")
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
        assert_eq!(
            g.body,
            [
                ["N0", "5.42", "5.1"],
                ["N0", "5.0", ""],
                ["N1", "6.0", "6.2"]
            ]
        );
    }

    #[test]
    fn overlapping_or_huge_tables_and_bad_output_are_handled() {
        let over = "{\"page\": 2, \"tables\": [{\"cells\": [\
            {\"rows\": [0], \"columns\": [0, 1], \"text\": \"Site\"},\
            {\"rows\": [0], \"columns\": [1], \"text\": \"lost\"},\
            {\"rows\": [1], \"columns\": [0], \"text\": \"A\"},\
            {\"rows\": [1], \"columns\": [1], \"text\": \"6.1\"}]}]}";
        let found = parse(over).unwrap();
        assert_eq!(found[0].grid.header, [vec![cell("Site", 2)]]);
        assert_eq!(found[0].grid.body, [["A", "6.1"]]);
        let huge = "{\"page\": 1, \"tables\": [{\"cells\": [\
            {\"rows\": [0], \"columns\": [0]}, {\"rows\": [2000], \"columns\": [2000]}]}]}";
        assert_eq!(parse(huge).unwrap(), Vec::new());
        assert!(parse("not json").is_err());
        assert!(parse("{\"tables\": []}").is_err());
        assert_eq!(
            version("potatr-tables 1 potatr 0.2.0\n").as_deref(),
            Some("1+0.2.0")
        );
        assert_eq!(version("something else"), None);
    }

    #[test]
    fn a_missing_program_is_none_and_a_bad_hash_runs_nothing() {
        let dir = tempfile::tempdir().unwrap();
        if env::var_os("LARCH_POTATR").is_none() {
            assert_eq!(program(dir.path()), None);
        }
        let none = Program {
            path: PathBuf::from("/no/potatr"),
            args: Vec::new(),
        };
        let bad = tables(
            &none,
            Path::new("x.pdf"),
            "../x",
            dir.path(),
            &AtomicBool::new(false),
        );
        assert!(bad.unwrap_err().starts_with("not a SHA-256"));
    }
}
