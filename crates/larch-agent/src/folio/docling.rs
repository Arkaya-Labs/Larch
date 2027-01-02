//! PDF tables read by Docling (MIT, <https://github.com/docling-project/docling>), when it is
//! installed: its layout model finds each table on a page, its TableFormer model finds the rows
//! and columns, and the PDF's own text layer fills the cells. On 52 open-access crop papers it put
//! 63 to 76% of table cells in the right row and column (28 Dec 2026), against 38 to 39% for
//! `table::table` (2 Jan 2027).
//!
//! Larch never installs or downloads it: setup (`larch-setup tables get`) or
//! `scripts/install-table-readers.sh` puts it and its models in `<data dir>/docling/`. It runs offline (`HF_HUB_OFFLINE=1`), so a missing model is an error,
//! not a download.

use std::{
    collections::{HashMap, HashSet},
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        LazyLock, Mutex, MutexGuard, PoisonError, TryLockError,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::table::{Cell, Grid};
use crate::{
    skills::read_papers::{MAX_FILE_BYTES, output_until},
    tool::no_window,
};

/// How long Docling may take on one document: a 20-page paper took about 4 minutes on 4 busy
/// Linux cores and 8 s on an M5.
const LIMIT: Duration = Duration::from_secs(20 * 60);

/// How long a table reader may take to say its version: it loads Python and its packages.
const VERSION_LIMIT: Duration = Duration::from_secs(120);

/// Bumped when what the cache keeps changes, so an older cache is read again.
const CACHE: u32 = 2;

/// How deep `pages` follows Docling's tree of groups and pictures: a deeper one is broken.
const MAX_DEPTH: usize = 64;

/// The most pages `parse` takes a document to have: a larger page number is a broken output, and
/// a page's text is kept for each page up to it.
const MAX_PAGES: usize = 20_000;

/// Pages `first..=last` of a document, from 1, for Docling to read; `None` reads them all.
pub type Pages = Option<(usize, usize)>;

/// Each read of a document that failed in this process, by its program, the file's SHA-256 and
/// its pages, with why: each try can take `LIMIT`, and every question about the file would try
/// again (as `ocr::read` keeps its failures). A later process tries again.
type Failed = Mutex<HashMap<(PathBuf, String, Pages), String>>;
static FAILED: LazyLock<Failed> = LazyLock::new(Mutex::default);

/// Held while a table reader runs: one at a time in a process, as Docling alone can take 3.7 GB.
static RUNNING: Mutex<()> = Mutex::new(());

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

/// The docling program to run: the one `LARCH_DOCLING` names, else the one setup
/// or `scripts/install-table-readers.sh` put in `<data_dir>/docling/venv`; none when that is not
/// installed, and an error when `LARCH_DOCLING` names no file.
pub fn program(data_dir: &Path) -> Result<Option<PathBuf>, String> {
    let venv = data_dir.join("docling/venv");
    let installed = match cfg!(windows) {
        true => venv.join("Scripts/docling.exe"),
        false => venv.join("bin/docling"),
    };
    named("LARCH_DOCLING", env::var_os("LARCH_DOCLING"), installed)
}

/// `value`, the program the environment variable `var` names, else `installed` when it is a
/// file: none when neither is set up, and an error when `var` names no file.
pub(super) fn named(
    var: &str,
    value: Option<std::ffi::OsString>,
    installed: PathBuf,
) -> Result<Option<PathBuf>, String> {
    match value.map(PathBuf::from) {
        Some(p) if p.is_file() => Ok(Some(p)),
        Some(p) => Err(format!("{var} names {}, which is not a file", p.display())),
        None => Ok(installed.is_file().then_some(installed)),
    }
}

/// The tables Docling finds on `pages` of `pdf`, whose bytes hash to `sha256`, in reading order
/// (`read`).
pub fn tables(
    program: &Path,
    pdf: &Path,
    (sha256, pages): (&str, Pages),
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<Vec<Found>, String> {
    read(program, pdf, (sha256, pages), data_dir, stop).map(|r| r.tables)
}

/// What Docling reads on `pages` of `pdf`, whose bytes hash to `sha256`: from
/// `<data_dir>/agent/extract/` when this version of Docling read the whole file or those pages
/// before, else by running `program` on those pages, then kept there. A reading of some pages has
/// the text of those alone. The models come from `<data_dir>/docling/models` when it is there.
/// `stop` ends the run, and a run on another file waits for it. A read that failed is not tried
/// again in this process, unless `stop` ended it.
pub fn read(
    program: &Path,
    pdf: &Path,
    (sha256, pages): (&str, Pages),
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<Reading, String> {
    // The hash names the cache file: check it before Docling runs.
    cache_file(data_dir, sha256, "", "")?;
    once((program, sha256, pages), stop, || {
        run(program, pdf, (sha256, pages), data_dir, stop)
    })
}

/// What `read` gives, unless `program` failed on the file whose bytes hash to `sha256` and on
/// `pages` before in this process: then that failure. A failure is kept, unless `stop` ended it.
pub(super) fn once<T>(
    (program, sha256, pages): (&Path, &str, Pages),
    stop: &AtomicBool,
    read: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let failed = || FAILED.lock().unwrap_or_else(PoisonError::into_inner);
    let key = (program.to_owned(), sha256.to_owned(), pages);
    if let Some(e) = failed().get(&key) {
        return Err(e.clone());
    }
    read().inspect_err(|e| {
        if !stop.load(Ordering::Relaxed) {
            failed().insert(key, e.clone());
        }
    })
}

/// `read` but for its memory of failures.
fn run(
    program: &Path,
    pdf: &Path,
    (sha256, pages): (&str, Pages),
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<Reading, String> {
    let version = version(program, stop)?;
    let (dir, whole) = cache_file(data_dir, sha256, &format!("docling{CACHE}"), &version)?;
    let cached = match pages {
        None => whole.clone(),
        Some((first, last)) => whole.with_extension(format!("p{first}-{last}.json")),
    };
    let kept = || {
        [&whole, &cached]
            .into_iter()
            .find_map(|f| serde_json::from_slice::<Reading>(&fs::read(f).ok()?).ok())
    };
    if let Some(found) = kept() {
        return Ok(found);
    }
    let _running = one_at_a_time(stop)?;
    // Another question about the file may have read it while this one waited.
    if let Some(found) = kept() {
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
    if let Some((first, last)) = pages {
        cmd.arg("--page-range").arg(format!("{first}-{last}"));
    }
    let models = data_dir.join("docling/models");
    if models.is_dir() {
        cmd.arg("--artifacts-path").arg(&models);
    }
    cmd.arg(pdf);
    output_until(cmd, LIMIT, stop).map_err(|e| format!("Docling: {e}"))?;
    let size = fs::metadata(out.path()).map_or(0, |m| m.len());
    if size > MAX_FILE_BYTES {
        return Err(format!(
            "Docling's output is {} MiB, more than the {} MiB read",
            size >> 20,
            MAX_FILE_BYTES >> 20
        ));
    }
    let doc: Value = (fs::read(out.path()).map_err(|e| e.to_string()))
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| format!("Docling's output: {e}"))?;
    let read = parse(&doc)?;
    keep(&cached, &read);
    Ok(read)
}

/// Waits, until `stop` is set, for no other table reader to run in this process, and holds that
/// until the guard drops.
pub(super) fn one_at_a_time(stop: &AtomicBool) -> Result<MutexGuard<'static, ()>, String> {
    loop {
        match RUNNING.try_lock() {
            Ok(held) => return Ok(held),
            Err(TryLockError::Poisoned(p)) => return Ok(p.into_inner()),
            Err(TryLockError::WouldBlock) if stop.load(Ordering::Relaxed) => {
                return Err("it was stopped while another table reader ran".to_owned());
            }
            Err(TryLockError::WouldBlock) => thread::sleep(Duration::from_millis(50)),
        }
    }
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
        // A table of no place, or of more than Indra's are taken to have, or on a page past any a
        // document has, is broken: each place takes memory.
        if rows == 0
            || cols == 0
            || rows.saturating_mul(cols) > super::indra::MAX_PLACES
            || page == 0
            || page as usize > MAX_PAGES
        {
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
    if count > MAX_PAGES {
        return Err(format!(
            "Docling's output names page {count}, past the {MAX_PAGES} a document is read to"
        ));
    }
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
    fn a_missing_program_is_none_and_a_bad_hash_reads_nothing() {
        let dir = tempfile::tempdir().unwrap();
        // LARCH_DOCLING set for the whole test run names a program of its own.
        if env::var_os("LARCH_DOCLING").is_none() {
            assert_eq!(program(dir.path()), Ok(None));
        }
        // A program the variable names that is not there is said, not taken as none installed.
        let gone = dir.path().join("no-docling");
        let said = named("LARCH_DOCLING", Some(gone.clone().into()), PathBuf::new());
        assert_eq!(
            said,
            Err(format!(
                "LARCH_DOCLING names {}, which is not a file",
                gone.display()
            ))
        );
        let stop = AtomicBool::new(false);
        let got = tables(
            Path::new("docling"),
            Path::new("x.pdf"),
            ("../x", None),
            dir.path(),
            &stop,
        );
        assert!(got.unwrap_err().starts_with("not a SHA-256"));
    }

    /// A stand-in for Docling that logs each run's arguments, and fails while a file `fail` is
    /// beside it.
    #[cfg(unix)]
    fn stand_in(dir: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let program = dir.join("docling");
        let script = r#"#!/bin/sh
here=$(dirname "$0")
if [ "$2" = "--version" ]; then echo "Docling version: 9.9"; exit 0; fi
echo "$*" >> "$here/runs"
if [ -f "$here/fail" ]; then echo "no models here" >&2; exit 1; fi
out=""; prev=""
for a in "$@"; do [ "$prev" = "--output-file" ] && out="$a"; prev="$a"; done
printf '%s' '{"tables": [], "texts": [], "pages": {"3": {}, "4": {}}, "body": {"children": []}}' > "$out"
"#;
        fs::write(&program, script).unwrap();
        fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
        program
    }

    /// One question about a few pages reads those pages alone, once; a failed read is not tried
    /// again in the process; and a reading of the whole file serves any of its pages (#117
    /// review).
    #[cfg(unix)]
    #[test]
    fn docling_reads_the_pages_asked_once_and_a_failure_once() {
        let dir = tempfile::tempdir().unwrap();
        let (program, data) = (stand_in(dir.path()), dir.path().join("data"));
        let runs = || fs::read_to_string(dir.path().join("runs")).unwrap_or_default();
        let stop = AtomicBool::new(false);
        let pdf = dir.path().join("paper.pdf");
        let (sha, other) = ("ab".repeat(32), "cd".repeat(32));
        let read = |sha: &str, pages| super::read(&program, &pdf, (sha, pages), &data, &stop);
        let got = read(&sha, Some((3, 4))).unwrap();
        assert_eq!(got.pages, ["", "", "", ""]);
        assert_eq!(runs().lines().count(), 1);
        assert!(runs().contains("--page-range 3-4"), "{}", runs());
        let kept = data.join(format!("agent/extract/{sha}.docling2-9.9.p3-4.json"));
        assert!(kept.is_file());
        assert_eq!(read(&sha, Some((3, 4))).unwrap(), got);
        assert_eq!(runs().lines().count(), 1, "read from the cache");
        // A reading of the whole file serves any pages, with no run.
        let whole = Reading {
            tables: Vec::new(),
            pages: vec!["the whole paper".to_owned(); 9],
        };
        keep(
            &kept.with_file_name(format!("{sha}.docling2-9.9.json")),
            &whole,
        );
        assert_eq!(read(&sha, Some((5, 6))).unwrap(), whole);
        assert_eq!(runs().lines().count(), 1);
        // A failure is said again, and Docling is not started again for it.
        fs::write(dir.path().join("fail"), "").unwrap();
        let failed = read(&other, None).unwrap_err();
        assert!(failed.contains("no models here"), "{failed}");
        assert_eq!(read(&other, None), Err(failed));
        assert_eq!(runs().lines().count(), 2);
        assert!(!runs().lines().last().unwrap().contains("--page-range"));
    }

    /// A Docling document that names a page past any a document has is refused, and a table of
    /// more places than Indra's limit is left out, rather than taking the memory (#117 review).
    #[test]
    fn a_page_or_table_too_large_for_a_document_is_not_read() {
        let pages = json!({"tables": [], "texts": [], "pages": {"100000000": {}}, "body": {}});
        assert!(parse(&pages).unwrap_err().contains("names page 100000000"));
        let huge = json!({
            "tables": [{
                "prov": [{"page_no": 1}],
                "data": {"num_rows": 1usize << 40, "num_cols": 1usize << 40, "table_cells": []},
            }],
            "texts": [], "pages": {"1": {}}, "body": {},
        });
        assert_eq!(parse(&huge).unwrap().tables, []);
    }
}
