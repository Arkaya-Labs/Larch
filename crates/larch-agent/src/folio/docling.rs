//! PDF tables read by Docling (MIT, <https://github.com/docling-project/docling>), when it is
//! installed: its layout model finds each table on a page, its TableFormer model finds the rows
//! and columns, and the PDF's own text layer fills the cells. On 52 open-access crop papers it put
//! 64 to 76% of table cells in the right row and column, against 25 to 34% for `table::table`
//! (28 Dec 2026).
//!
//! Larch never installs or downloads it: `scripts/install-table-readers.sh` puts it and its models in
//! `<data dir>/docling/`. It runs offline (`HF_HUB_OFFLINE=1`), so a missing model is an error,
//! not a download.

use std::{
    collections::HashMap,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{LazyLock, Mutex, atomic::AtomicBool},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::table::{Cell, Grid};
use crate::{skills::read_papers::output_until, tool::no_window};

/// How long Docling may take on one document: a 20-page paper took about 4 minutes on 4 busy
/// Linux cores and 8 s on an M5.
const LIMIT: Duration = Duration::from_secs(20 * 60);

/// How long a table reader may take to say its version: it loads Python and its packages.
const VERSION_LIMIT: Duration = Duration::from_secs(120);

/// Bumped when what the cache keeps changes, so an older cache is read again.
const CACHE: u32 = 1;

/// A table Docling found: its page, from 1, and its rows and columns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Found {
    /// The page it is on, from 1.
    pub page: usize,
    /// Its caption, header, body and notes.
    pub grid: Grid,
}

/// The docling program to run: the one `LARCH_DOCLING` names, else the one
/// `scripts/install-table-readers.sh` put in `<data_dir>/docling/venv`; none when that is not a
/// file.
pub fn program(data_dir: &Path) -> Option<PathBuf> {
    let path = match env::var_os("LARCH_DOCLING") {
        Some(p) => PathBuf::from(p),
        None => {
            let venv = data_dir.join("docling/venv");
            match cfg!(windows) {
                true => venv.join("Scripts/docling.exe"),
                false => venv.join("bin/docling"),
            }
        }
    };
    path.is_file().then_some(path)
}

/// The tables Docling finds in `pdf`, whose bytes hash to `sha256`, in reading order: from
/// `<data_dir>/agent/extract/` when this version of Docling read the file before, else by running
/// `program`, then kept there. The models come from `<data_dir>/docling/models` when it is there.
/// `stop` ends the run.
pub fn tables(
    program: &Path,
    pdf: &Path,
    sha256: &str,
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<Vec<Found>, String> {
    // The hash names the cache file: check it before Docling runs.
    cache_file(data_dir, sha256, "", "")?;
    let version = version(program, stop)?;
    let (dir, cached) = cache_file(data_dir, sha256, &format!("docling{CACHE}"), &version)?;
    if let Some(found) = (fs::read(&cached).ok()).and_then(|b| serde_json::from_slice(&b).ok()) {
        return Ok(found);
    }
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // Docling writes its document to a file: on stdout it would share the pipe with its logs.
    let out = tempfile::Builder::new()
        .prefix(&format!("{sha256}.docling-run"))
        .suffix(".json")
        .tempfile_in(&dir)
        .map_err(|e| format!("a file for Docling's output in {}: {e}", dir.display()))?;
    let mut cmd = Command::new(program);
    no_window(&mut cmd)
        .env("HF_HUB_OFFLINE", "1")
        .args(["convert", "--from", "pdf", "--to", "json", "--no-ocr"])
        .args([
            "--table-mode",
            "accurate",
            "--image-export-mode",
            "placeholder",
        ])
        .args(["--quiet", "--output-file"])
        .arg(out.path());
    let models = data_dir.join("docling/models");
    if models.is_dir() {
        cmd.arg("--artifacts-path").arg(&models);
    }
    cmd.arg(pdf);
    output_until(cmd, LIMIT, stop).map_err(|e| format!("Docling: {e}"))?;
    let doc: Value = (fs::read(out.path()).map_err(|e| e.to_string()))
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| format!("Docling's output: {e}"))?;
    let found = parse(&doc)?;
    keep(&cached, &found);
    Ok(found)
}

/// The folder of the cache of what table readers read in `<data_dir>`, and the file in it for
/// `reader` (with its cache's form) at `version` on the file whose bytes hash to `sha256`: an
/// error when `sha256` is not hex, as it names the file.
pub(super) fn cache_file(
    data_dir: &Path,
    sha256: &str,
    reader: &str,
    version: &str,
) -> Result<(PathBuf, PathBuf), String> {
    if sha256.is_empty() || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("not a SHA-256: {sha256:?}"));
    }
    let tag: String = (version.chars())
        .map(|c| match c.is_ascii_alphanumeric() || c == '.' {
            true => c,
            false => '_',
        })
        .collect();
    let dir = data_dir.join("agent/extract");
    let file = dir.join(format!("{sha256}.{reader}-{tag}.json"));
    Ok((dir, file))
}

/// Keeps `found` in `cached`. A cache that cannot be written only costs the next read another
/// run.
pub(super) fn keep(cached: &Path, found: &[Found]) {
    if let Ok(text) = serde_json::to_string(found) {
        let _ = crate::write_atomic(cached, &text, true);
    }
}

/// What `program` prints when run with `args`, read by `parse`, asked once a process for each
/// program and `args`: a Python program takes seconds to start. `name` names it in an error.
pub(super) fn version_once(
    program: &Path,
    args: &[&str],
    name: &str,
    parse: fn(&str) -> Option<String>,
    stop: &AtomicBool,
) -> Result<String, String> {
    type Seen = Mutex<HashMap<(PathBuf, Vec<String>), String>>;
    static SEEN: LazyLock<Seen> = LazyLock::new(Mutex::default);
    let seen = || {
        SEEN.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    let key = (
        program.to_owned(),
        args.iter().map(|a| a.to_string()).collect(),
    );
    if let Some(v) = seen().get(&key) {
        return Ok(v.clone());
    }
    let mut cmd = Command::new(program);
    no_window(&mut cmd).args(args);
    let said = output_until(cmd, VERSION_LIMIT, stop).map_err(|e| format!("{name}: {e}"))?;
    let v = parse(&String::from_utf8_lossy(&said))
        .ok_or_else(|| format!("{name} did not say its version"))?;
    seen().insert(key, v.clone());
    Ok(v)
}

/// What `program convert --version` prints for Docling and its models, as "2.159.2+4.0.6".
fn version(program: &Path, stop: &AtomicBool) -> Result<String, String> {
    version_once(
        program,
        &["convert", "--version"],
        "Docling",
        versions,
        stop,
    )
}

/// "2.159.2+4.0.6" from the "Docling version: 2.159.2" and "Docling IBM Models version: 4.0.6"
/// lines `docling convert --version` prints; the models' part is left off when it is not there.
fn versions(said: &str) -> Option<String> {
    let of = |name: &str| {
        (said.lines())
            .find_map(|l| l.trim().strip_prefix(name)?.strip_prefix(" version:"))
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    };
    let docling = of("Docling")?;
    Some(match of("Docling IBM Models") {
        Some(models) => format!("{docling}+{models}"),
        None => docling,
    })
}

/// The tables of a Docling JSON document (its `DoclingDocument` form), in its reading order.
/// Header rows are the leading rows whose cells are all column headers; a header cell that spans
/// columns is one `Cell` over them, and a row or column a spanning cell covers is blank after its
/// first. A table with no body row is left out.
fn parse(doc: &Value) -> Result<Vec<Found>, String> {
    let texts = doc["texts"].as_array();
    let text_of = |r: &Value| {
        let i: usize = r["$ref"].as_str()?.strip_prefix("#/texts/")?.parse().ok()?;
        Some(flat(texts?.get(i)?["text"].as_str()?))
    };
    let refs = |v: &Value| -> Vec<String> {
        (v.as_array().into_iter().flatten())
            .filter_map(text_of)
            .filter(|t| !t.is_empty())
            .collect()
    };
    let tables = (doc["tables"].as_array())
        .ok_or_else(|| "Docling's output has no list of tables".to_owned())?;
    let mut found = Vec::new();
    for t in tables {
        let (Some(page), Some(cells)) = (
            t["prov"][0]["page_no"].as_u64(),
            t["data"]["table_cells"].as_array(),
        ) else {
            continue;
        };
        let at = |c: &Value, k: &str| c[k].as_u64().map(|n| n as usize);
        let (rows, cols) = (
            at(&t["data"], "num_rows").unwrap_or(0),
            at(&t["data"], "num_cols").unwrap_or(0),
        );
        if rows == 0 || cols == 0 {
            continue;
        }
        // Each place of the table: the cell over it, and whether the cell starts there.
        let mut place: Vec<Vec<Option<(&Value, bool)>>> = vec![vec![None; cols]; rows];
        for c in cells {
            let (Some(r0), Some(r1), Some(c0), Some(c1)) = (
                at(c, "start_row_offset_idx"),
                at(c, "end_row_offset_idx"),
                at(c, "start_col_offset_idx"),
                at(c, "end_col_offset_idx"),
            ) else {
                continue;
            };
            for (r, row) in place.iter_mut().enumerate().take(r1.min(rows)).skip(r0) {
                for (k, slot) in row.iter_mut().enumerate().take(c1.min(cols)).skip(c0) {
                    *slot = Some((c, r == r0 && k == c0));
                }
            }
        }
        let text = |slot: &Option<(&Value, bool)>| match slot {
            Some((c, true)) => flat(c["text"].as_str().unwrap_or("")),
            _ => String::new(),
        };
        let heads = |s: &Option<(&Value, bool)>| {
            s.is_some_and(|(c, _)| c["column_header"].as_bool() == Some(true))
        };
        let head = |row: &Vec<Option<(&Value, bool)>>| {
            row.iter().any(heads) && (row.iter()).all(|s| heads(s) || text(s).trim().is_empty())
        };
        let n_head = (place.iter().take(rows - 1))
            .take_while(|r| head(r))
            .count();
        let header: Vec<Vec<Cell>> = (place[..n_head].iter().enumerate())
            .map(|(r, row)| {
                let mut out = Vec::new();
                let mut k = 0;
                while k < cols {
                    // A cell spans to its own end, and is named in its first row only.
                    let (span, text) = match row[k] {
                        Some((c, _)) => {
                            let end = at(c, "end_col_offset_idx").unwrap_or(k + 1);
                            let first = at(c, "start_row_offset_idx") == Some(r);
                            let text = (c["text"].as_str()).filter(|_| first).map(flat);
                            (end.clamp(k + 1, cols) - k, text.unwrap_or_default())
                        }
                        None => (1, String::new()),
                    };
                    out.push(Cell { text, span });
                    k += span;
                }
                out
            })
            .collect();
        let body: Vec<Vec<String>> = (place[n_head..].iter())
            .map(|row| row.iter().map(text).collect())
            .filter(|row: &Vec<String>| row.iter().any(|c| !c.trim().is_empty()))
            .collect();
        if body.is_empty() {
            continue;
        }
        found.push(Found {
            page: page as usize,
            grid: Grid {
                caption: refs(&t["captions"]),
                header,
                body,
                notes: refs(&t["footnotes"]),
            },
        });
    }
    Ok(found)
}

/// `s` on one line, its runs of white space one space.
fn flat(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A Docling cell over rows `r` and columns `c`, half open as Docling gives them.
    fn cell(text: &str, r: (u64, u64), c: (u64, u64), head: bool) -> Value {
        json!({
            "text": text,
            "start_row_offset_idx": r.0, "end_row_offset_idx": r.1,
            "start_col_offset_idx": c.0, "end_col_offset_idx": c.1,
            "column_header": head, "row_header": false, "row_section": false,
        })
    }

    #[test]
    fn a_docling_table_becomes_a_grid_with_its_spanning_header_caption_and_notes() {
        // Row 0: "Treatment" over rows 0-1, "Yield (t ha-1)" over columns 1-2.
        // Row 1: 2019 and 2020 under it. Then two body rows, the second label spanning two rows.
        let doc = json!({
            "texts": [
                {"text": "Table 2. Grain yield\nby year."},
                {"text": "Means ± SE (n = 4)."},
            ],
            "tables": [{
                "prov": [{"page_no": 7}],
                "captions": [{"$ref": "#/texts/0"}],
                "footnotes": [{"$ref": "#/texts/1"}],
                "data": {"num_rows": 5, "num_cols": 3, "table_cells": [
                    cell("Treatment", (0, 2), (0, 1), true),
                    cell("Yield (t ha-1)", (0, 1), (1, 3), true),
                    cell("2019", (1, 2), (1, 2), true),
                    cell("2020", (1, 2), (2, 3), true),
                    cell("Control", (2, 3), (0, 1), false),
                    cell("5.42 ± 0.31 a", (2, 3), (1, 2), false),
                    cell("4.87 b", (2, 3), (2, 3), false),
                    cell("N 120", (3, 5), (0, 1), false),
                    cell("6.10 a", (3, 4), (1, 2), false),
                    cell("5.95 a", (3, 4), (2, 3), false),
                    cell("6.02", (4, 5), (1, 2), false),
                    cell("6.11", (4, 5), (2, 3), false),
                ]},
            }, {
                "prov": [{"page_no": 8}],
                "data": {"num_rows": 2, "num_cols": 2, "table_cells": [
                    cell("A", (0, 1), (0, 1), true),
                    cell("B", (0, 1), (1, 2), true),
                    cell(" ", (1, 2), (0, 2), false),
                ]},
            }],
        });
        let found = parse(&doc).unwrap();
        // The second table is a header over a blank row: left out.
        assert_eq!(found.len(), 1);
        let t = &found[0];
        assert_eq!(t.page, 7);
        let g = &t.grid;
        assert_eq!(g.caption, ["Table 2. Grain yield by year."]);
        assert_eq!(g.notes, ["Means ± SE (n = 4)."]);
        let c = |text: &str, span| Cell {
            text: text.into(),
            span,
        };
        assert_eq!(
            g.header,
            [
                vec![c("Treatment", 1), c("Yield (t ha-1)", 2)],
                vec![c("", 1), c("2019", 1), c("2020", 1)],
            ]
        );
        assert_eq!(
            g.body,
            [
                ["Control", "5.42 ± 0.31 a", "4.87 b"],
                ["N 120", "6.10 a", "5.95 a"],
                ["", "6.02", "6.11"],
            ]
        );
    }

    #[test]
    fn the_version_is_docling_and_its_models_as_docling_prints_them() {
        let said = "Docling version: 2.159.2\nDocling Core version: 2.110.0\n\
                    Docling IBM Models version: 4.0.6\nDocling Parse version: 7.29.1\n";
        assert_eq!(versions(said).as_deref(), Some("2.159.2+4.0.6"));
        assert_eq!(versions("Docling version: 2.1\n").as_deref(), Some("2.1"));
        assert_eq!(versions("Python: cpython-313\n"), None);
    }

    #[test]
    fn a_missing_program_is_none_and_a_bad_hash_reads_nothing() {
        let dir = tempfile::tempdir().unwrap();
        // LARCH_DOCLING set for the whole test run names a program of its own.
        if env::var_os("LARCH_DOCLING").is_none() {
            assert_eq!(program(dir.path()), None);
        }
        let stop = AtomicBool::new(false);
        let got = tables(
            Path::new("docling"),
            Path::new("x.pdf"),
            "../x",
            dir.path(),
            &stop,
        );
        assert!(got.unwrap_err().starts_with("not a SHA-256"));
    }
}
