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
    collections::{HashMap, HashSet},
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
const CACHE: u32 = 3;

/// How deep `pages` follows Docling's tree of groups and pictures: a deeper one is broken.
const MAX_DEPTH: usize = 64;

/// A table Docling found: its page, from 1, and its rows and columns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Found {
    /// The page it is on, from 1.
    pub page: usize,
    /// Its caption, header, body and notes.
    pub grid: Grid,
}

/// What Docling read in a document: its tables, and each page's text with a mark (`mark`) where
/// each of its tables is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Reading {
    /// The tables, in reading order.
    pub tables: Vec<Found>,
    /// Each page's text, from page 1, in Docling's reading order, one line a paragraph, heading,
    /// list item, caption, page header or footer; a table is one line, its mark, and its caption
    /// and notes are in it rather than here. Empty for a document with no pages.
    pub pages: Vec<String>,
}

/// The line that stands for table `index`, from 0 among the tables Docling found on `page`, in
/// `Reading::pages`.
pub fn mark(page: usize, index: usize) -> String {
    format!("\u{1}table p{page}.t{index}\u{1}")
}

/// The docling program to run: the one `LARCH_DOCLING` names, else docling.rs (the Rust port,
/// MIT, <https://github.com/docling-project/docling.rs>) in `<data_dir>/docling-rs/`, else the
/// Python Docling `scripts/install-table-readers.sh` put in `<data_dir>/docling/venv`; none when
/// that is not a file. docling.rs runs the same layout and TableFormer models without Python.
pub fn program(data_dir: &Path) -> Option<PathBuf> {
    if let Some(p) = env::var_os("LARCH_DOCLING") {
        let path = PathBuf::from(p);
        return path.is_file().then_some(path);
    }
    let exe = |dir: PathBuf, name: &str| match cfg!(windows) {
        true => dir.join(format!("{name}.exe")),
        false => dir.join(name),
    };
    let rust = exe(data_dir.join("docling-rs"), "docling-rs");
    let venv = data_dir.join("docling/venv");
    let python = exe(
        venv.join(if cfg!(windows) { "Scripts" } else { "bin" }),
        "docling",
    );
    [rust, python].into_iter().find(|p| p.is_file())
}

/// Whether `program` is docling.rs rather than Python Docling: its file is named `docling-rs`.
/// The two take different arguments.
pub fn is_rust(program: &Path) -> bool {
    program.file_stem().is_some_and(|s| s == "docling-rs")
}

/// The tables Docling finds in `pdf`, whose bytes hash to `sha256`, in reading order (`read`).
pub fn tables(
    program: &Path,
    pdf: &Path,
    sha256: &str,
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<Vec<Found>, String> {
    read(program, pdf, sha256, data_dir, stop).map(|r| r.tables)
}

/// What Docling reads in `pdf`, whose bytes hash to `sha256`: from `<data_dir>/agent/extract/`
/// when this version of Docling read the file before, else by running `program`, then kept there.
/// The models come from `<data_dir>/docling/models` when it is there. `stop` ends the run.
pub fn read(
    program: &Path,
    pdf: &Path,
    sha256: &str,
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<Reading, String> {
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
    no_window(&mut cmd);
    if is_rust(program) {
        // The same pipeline as the Python call below: layout + accurate TableFormer, no OCR.
        // Its models sit in `models` beside the program unless `DOCLING_RS_MODELS_DIR` is set.
        let models = program.with_file_name("models");
        if env::var_os("DOCLING_RS_MODELS_DIR").is_none() && models.is_dir() {
            cmd.env("DOCLING_RS_MODELS_DIR", &models);
        }
        // One page worker: each one holds its own models, and its default of one per two cores
        // peaked at 5.4 GB on an M5, too much beside the 35B on a 16 GB Mac. One worker peaked
        // at 1.1-1.4 GB on two papers (Linux, 1 Jan 2027) with the same output byte for byte.
        // Revisit if reading speed matters more than memory.
        if env::var_os("DOCLING_RS_PDF_WORKERS").is_none() {
            cmd.env("DOCLING_RS_PDF_WORKERS", "1");
        }
        // No ONNX Runtime arena: every tensor is its own allocation and freed when done. On three
        // papers it cut the peak another 29-34% (1.4 -> 1.0 GB on pd02) with the same output byte
        // for byte and about the same time (Linux, 1 Jan 2027).
        if env::var_os("DOCLING_RS_NO_ARENA").is_none() {
            cmd.env("DOCLING_RS_NO_ARENA", "1");
        }
        cmd.args(["--no-ocr", "--to", "json", "--output-file"])
            .arg(out.path())
            .arg(pdf);
    } else {
        cmd.env("HF_HUB_OFFLINE", "1")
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
    }
    output_until(cmd, LIMIT, stop).map_err(|e| format!("Docling: {e}"))?;
    let doc: Value = (fs::read(out.path()).map_err(|e| e.to_string()))
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| format!("Docling's output: {e}"))?;
    let read = parse(&doc)?;
    keep(&cached, &read);
    Ok(read)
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

/// Keeps `read` in `cached`. A cache that cannot be written only costs the next read another
/// run.
pub(super) fn keep(cached: &Path, read: &impl Serialize) {
    if let Ok(text) = serde_json::to_string(read) {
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
/// For docling.rs, what `docling-rs --version` prints, as "rs2.132.1".
fn version(program: &Path, stop: &AtomicBool) -> Result<String, String> {
    if is_rust(program) {
        return version_once(program, &["--version"], "docling.rs", rust_version, stop);
    }
    version_once(
        program,
        &["convert", "--version"],
        "Docling",
        versions,
        stop,
    )
}

/// "rs2.132.1" from the "docling-rs 2.132.1 (chunking, ...); ONNX Runtime 1.31" line
/// `docling-rs --version` prints.
fn rust_version(said: &str) -> Option<String> {
    let v = said
        .trim()
        .strip_prefix("docling-rs ")?
        .split_whitespace()
        .next()?;
    Some(format!("rs{v}"))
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

/// The tables and page texts of a Docling JSON document (its `DoclingDocument` form), in its
/// reading order. Header rows are the leading rows whose cells are all column headers; a header
/// cell that spans columns is one `Cell` over them, and a row or column a spanning cell covers is
/// blank after its first. A table with no body row is left out, and its caption and notes are
/// text of its page.
fn parse(doc: &Value) -> Result<Reading, String> {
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
    // For each table kept, by its place in `tables`: its page and its place among the page's.
    let mut kept: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut on_page: HashMap<usize, usize> = HashMap::new();
    for (i, t) in tables.iter().enumerate() {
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
        let flagged = (place.iter().take(rows - 1))
            .take_while(|r| head(r))
            .count();
        let texts: Vec<Vec<String>> = (place.iter())
            .map(|r| r.iter().map(text).collect())
            .collect();
        let n_head = more_heads(&texts, flagged);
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
        let mut body: Vec<Vec<String>> = (texts[n_head..].iter())
            .filter(|row| row.iter().any(|c| !c.trim().is_empty()))
            .cloned()
            .collect();
        fill_groups(&mut body);
        if body.is_empty() {
            continue;
        }
        let index = on_page.entry(page as usize).or_default();
        kept.insert(i, (page as usize, *index));
        *index += 1;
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
    let count = (doc["pages"].as_object().into_iter().flatten())
        .filter_map(|(k, _)| k.parse::<usize>().ok())
        .max()
        .unwrap_or(0);
    let mut pages = vec![String::new(); count];
    let mut seen = HashSet::new();
    for kid in doc["body"]["children"].as_array().into_iter().flatten() {
        page_text(doc, kid, &kept, 0, &mut seen, &mut pages);
    }
    Ok(Reading {
        tables: found,
        pages,
    })
}

/// Adds the item `node` refers to ("#/texts/3"), and the items below it, to the text of its page
/// in `pages`: a text's words on a line, a kept table's mark (`kept`, as `parse` keeps them), and
/// what is below a group, a picture or a table left out. `seen` keeps a broken tree from being
/// read twice; one deeper than `MAX_DEPTH` is cut off there.
fn page_text(
    doc: &Value,
    node: &Value,
    kept: &HashMap<usize, (usize, usize)>,
    depth: usize,
    seen: &mut HashSet<(String, usize)>,
    pages: &mut [String],
) {
    let Some((kind, i)) = (node["$ref"].as_str())
        .and_then(|r| r.strip_prefix("#/")?.split_once('/'))
        .and_then(|(k, i)| Some((k, i.parse::<usize>().ok()?)))
    else {
        return;
    };
    if depth > MAX_DEPTH || !seen.insert((kind.to_owned(), i)) {
        return;
    }
    let item = &doc[kind][i];
    let page = (item["prov"][0]["page_no"].as_u64())
        .and_then(|p| pages.get_mut((p as usize).checked_sub(1)?));
    match kind {
        "texts" => {
            // A formula's text is blank until a model reads it; `orig` is the text layer's.
            let text = (item["text"].as_str())
                .filter(|t| !t.trim().is_empty())
                .or(item["orig"].as_str())
                .map(flat)
                .unwrap_or_default();
            if let (Some(page), false) = (page, text.is_empty()) {
                page.push_str(&text);
                page.push('\n');
            }
            return;
        }
        "tables" => {
            if let (Some(&(p, index)), Some(page)) = (kept.get(&i), page) {
                page.push_str(&mark(p, index));
                page.push('\n');
                return;
            }
        }
        _ => {}
    }
    for kid in item["children"].as_array().into_iter().flatten() {
        page_text(doc, kid, kept, depth + 1, seen, pages);
    }
}

/// How many of a table's first rows are its headers, given the cells' text by row and the
/// `flagged` rows Docling marks as headers: those, and up to `MORE_HEADS` rows after them whose
/// cells past the first column are words, or whole numbers beside a word (years and doses), when
/// a row of numbers follows them. Docling marked no header row in 9 of 54 tables of the tuned papers,
/// and only the first of two in others, so their column names read as data (30 Dec 2026).
fn more_heads(rows: &[Vec<String>], flagged: usize) -> usize {
    let number = |s: &str| {
        let s = s.trim_start_matches(|c: char| "−-–+±<>≤≥~∼≈ ".contains(c));
        s.starts_with(|c: char| c.is_ascii_digit()) || s.starts_with('.')
    };
    let whole = |s: &str| s.len() <= 4 && s.bytes().all(|b| b.is_ascii_digit());
    let data = |row: &[String]| -> Vec<String> {
        (row.iter().skip(1))
            .map(|c| c.trim().to_owned())
            .filter(|c| !c.is_empty())
            .collect()
    };
    let words = |row: &[String]| {
        let cells = data(row);
        cells.iter().any(|c| !number(c)) && cells.iter().all(|c| !number(c) || whole(c))
    };
    let numbers = |row: &[String]| {
        let cells = data(row);
        !cells.is_empty() && cells.iter().filter(|c| number(c)).count() * 2 >= cells.len()
    };
    let mut n = flagged;
    while n < flagged + MORE_HEADS && n + 1 < rows.len() && words(&rows[n]) {
        n += 1;
    }
    match n > flagged && numbers(&rows[n]) {
        true => n,
        false => flagged,
    }
}

/// The most header rows `more_heads` adds to those Docling marks.
const MORE_HEADS: usize = 3;

/// Gives a label Docling put in one row of a block every row of it. A label set over several rows
/// lands in the middle one when Docling misses the merge ("ZD958" beside its three nitrogen rates,
/// 30 Dec 2026), and the rows above it read as the block before's. A block is a run of rows over
/// which the second column's labels repeat, row for row, through the whole table; only a block
/// whose first column has one label is filled.
fn fill_groups(body: &mut [Vec<String>]) {
    let n = body.len();
    if n < 4 || body.iter().any(|r| r.len() < 3) {
        return;
    }
    let second: Vec<&str> = body.iter().map(|r| r[1].trim()).collect();
    let Some(p) = (2..=n / 2).find(|&p| {
        n.is_multiple_of(p)
            && (0..n - p).all(|i| !second[i].is_empty() && second[i] == second[i + p])
    }) else {
        return;
    };
    for block in body.chunks_mut(p) {
        let labels: Vec<String> = (block.iter())
            .map(|r| r[0].trim().to_owned())
            .filter(|t| !t.is_empty())
            .collect();
        if let [label] = labels.as_slice() {
            for row in block.iter_mut() {
                row[0] = label.clone();
            }
        }
    }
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
    fn each_page_text_has_its_paragraphs_in_order_and_each_table_once_as_its_mark() {
        let at = |p: u64| json!([{"page_no": p}]);
        let doc = json!({
            "pages": {"1": {}, "2": {}},
            "body": {"children": [
                {"$ref": "#/texts/0"}, {"$ref": "#/groups/0"}, {"$ref": "#/tables/0"},
                {"$ref": "#/tables/1"}, {"$ref": "#/texts/4"}, {"$ref": "#/texts/0"},
            ]},
            "groups": [{"children": [{"$ref": "#/texts/1"}, {"$ref": "#/groups/0"}]}],
            "texts": [
                {"text": "Yield rose\nwith N.", "prov": at(1)},
                {"text": "", "orig": "EP = 2 x 3", "prov": at(1)},
                {"text": "Table 1. Yield.", "prov": at(2)},
                {"text": "Table 2. Empty.", "prov": at(2)},
                {"text": "Discussion", "prov": at(2)},
            ],
            "tables": [{
                "prov": at(2),
                "children": [{"$ref": "#/texts/2"}],
                "captions": [{"$ref": "#/texts/2"}],
                "data": {"num_rows": 2, "num_cols": 2, "table_cells": [
                    cell("Site", (0, 1), (0, 1), true),
                    cell("pH", (0, 1), (1, 2), true),
                    cell("A", (1, 2), (0, 1), false),
                    cell("6.1", (1, 2), (1, 2), false),
                ]},
            }, {
                // No body row: left out, and its caption is text of the page.
                "prov": at(2),
                "children": [{"$ref": "#/texts/3"}],
                "data": {"num_rows": 2, "num_cols": 1, "table_cells": [
                    cell("Site", (0, 1), (0, 1), true),
                    cell(" ", (1, 2), (0, 1), false),
                ]},
            }],
        });
        let read = parse(&doc).unwrap();
        assert_eq!(read.tables.len(), 1);
        assert_eq!(read.pages[0], "Yield rose with N.\nEP = 2 x 3\n");
        let table = mark(2, 0);
        assert_eq!(
            read.pages[1],
            format!("{table}\nTable 2. Empty.\nDiscussion\n")
        );
        // No body or pages: no page text.
        assert_eq!(
            parse(&json!({"tables": []})).unwrap().pages,
            Vec::<String>::new()
        );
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
        let found = parse(&doc).unwrap().tables;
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
    fn docling_rs_is_told_by_its_name_and_says_its_own_version() {
        let said = "docling-rs 2.132.1 (chunking, mcp, heif); ONNX Runtime 1.31\n";
        assert_eq!(rust_version(said).as_deref(), Some("rs2.132.1"));
        assert_eq!(rust_version("Docling version: 2.159.2\n"), None);
        assert!(is_rust(Path::new("/d/docling-rs/docling-rs")));
        assert!(is_rust(Path::new("C:/d/docling-rs/docling-rs.exe")));
        assert!(!is_rust(Path::new("/d/docling/venv/bin/docling")));
    }

    #[test]
    fn the_rust_reader_is_found_before_the_python_one() {
        if env::var_os("LARCH_DOCLING").is_some() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(program(dir.path()), None);
        let exe = |p: &str| match cfg!(windows) {
            true => format!("{p}.exe"),
            false => p.to_owned(),
        };
        let bin = if cfg!(windows) { "Scripts" } else { "bin" };
        let python = dir
            .path()
            .join("docling/venv")
            .join(bin)
            .join(exe("docling"));
        fs::create_dir_all(python.parent().unwrap()).unwrap();
        fs::write(&python, "").unwrap();
        assert_eq!(program(dir.path()), Some(python));
        let rust = dir.path().join("docling-rs").join(exe("docling-rs"));
        fs::create_dir_all(rust.parent().unwrap()).unwrap();
        fs::write(&rust, "").unwrap();
        assert_eq!(program(dir.path()), Some(rust));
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

    fn rows(rows: &[&[&str]]) -> Vec<Vec<String>> {
        (rows.iter())
            .map(|r| r.iter().map(|c| (*c).to_owned()).collect())
            .collect()
    }

    #[test]
    fn rows_of_column_names_above_the_numbers_are_headers() {
        // Docling marked no header: the names, a row of a word and a year, then numbers.
        let t = rows(&[
            &["Site", "Yield (Mg ha−1)", "N rate"],
            &["", "Rainfed", "2019"],
            &["NE1", "8.98±1.09", "150"],
            &["NE2", "−0.24", "142"],
        ]);
        assert_eq!(more_heads(&t, 0), 2);
        // What Docling marks stays when it is right or no row of numbers follows.
        assert_eq!(more_heads(&t, 2), 2);
        let words = rows(&[
            &["Soil", "Texture", "Colour"],
            &["A", "Sandy loam", "Brown"],
        ]);
        assert_eq!(more_heads(&words, 0), 0);
        // A row with a decimal number is data, not a header.
        let data = rows(&[&["Site", "Yield"], &["NE1", "8.98"], &["NE2", "7.10"]]);
        assert_eq!(more_heads(&data, 0), 1);
        let data = rows(&[&["NE1", "8.98", "150"], &["NE2", "7.10", "142"]]);
        assert_eq!(more_heads(&data, 0), 0);
    }

    #[test]
    fn a_label_in_the_middle_of_its_block_labels_every_row() {
        let mut body = rows(&[
            &["", "N0", "6.4"],
            &["ZD958", "N150", "8.9"],
            &["", "N300", "9.1"],
            &["", "N0", "6.0"],
            &["XY335", "N150", "8.1"],
            &["", "N300", "8.7"],
        ]);
        fill_groups(&mut body);
        let first: Vec<&str> = body.iter().map(|r| r[0].as_str()).collect();
        assert_eq!(
            first,
            ["ZD958"; 3]
                .into_iter()
                .chain(["XY335"; 3])
                .collect::<Vec<_>>()
        );
        // Second columns that do not repeat, or a block with two labels, are left as they are.
        let mut plain = rows(&[
            &["", "N0", "6.4"],
            &["ZD958", "N150", "8.9"],
            &["", "N300", "9.1"],
            &["", "N450", "6.0"],
        ]);
        let before = plain.clone();
        fill_groups(&mut plain);
        assert_eq!(plain, before);
        let mut two = rows(&[
            &["A", "x", "1"],
            &["B", "y", "2"],
            &["", "x", "3"],
            &["C", "y", "4"],
        ]);
        fill_groups(&mut two);
        assert_eq!(two[0][0], "A");
        assert_eq!(two[1][0], "B");
        assert_eq!(two[2][0], "C");
    }
}
