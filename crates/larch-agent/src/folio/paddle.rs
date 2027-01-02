//! PaddleOCR-VL as the reader of pages that need OCR (scans, tables kept as pictures), for
//! /meta-analysis whenever it is installed (`meta_analysis::run::scans_paddle`).
//!
//! PaddleOCR-VL 1.8 (Apache 2.0 code and weights, 0.9B) reads a page's picture into text in reading
//! order with each table as a table. On 4 scanned and picture-table crop practice pages it kept a
//! key mean in the same row or column as its other arm 182 times of 226, against 58 for this
//! machine's OCR lines (cloud, tesseract; no model, 1 Jan 2027). It is slow on a CPU (5-8 minutes a
//! page on 4 cores), so it reads only the pages OCR would read. `scripts/paddle-pages.py` runs it.
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::AtomicBool,
    time::Duration,
};

use serde::{Deserialize, Serialize};

use super::docling;
use crate::{skills::read_papers::output_until, tool::no_window};

/// What the cache files are named for: the script's pipeline. Change it when the script's output
/// changes, so old pages are read again.
pub const CACHE: &str = "paddle1-vl1.8";

/// How long one run may take: a page takes minutes on a CPU.
const LIMIT: Duration = Duration::from_secs(4 * 60 * 60);

/// One page as PaddleOCR-VL read it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Page {
    /// Its text in reading order, each table as a Markdown table.
    pub text: String,
    /// Its tables alone, each under its caption when the page prints one ("Table 2. ...").
    pub tables: Vec<String>,
}

/// How to run the reader: `LARCH_PADDLE` names a program that takes `<pdf> <out.json> <page>...`
/// (for example `scripts/paddle-pages.py` with its venv's Python first on its line); else the
/// Python in `<data_dir>/paddleocr/venv` with `<data_dir>/paddleocr/paddle-pages.py`. None when
/// neither is there.
pub fn program(data_dir: &Path) -> Option<(PathBuf, Option<PathBuf>)> {
    if let Some(p) = env::var_os("LARCH_PADDLE") {
        let p = PathBuf::from(p);
        return p.is_file().then_some((p, None));
    }
    let dir = data_dir.join("paddleocr");
    let python = match cfg!(windows) {
        true => dir.join("venv/Scripts/python.exe"),
        false => dir.join("venv/bin/python"),
    };
    let script = dir.join("paddle-pages.py");
    (python.is_file() && script.is_file()).then_some((python, Some(script)))
}

thread_local! {
    /// Whether `pages` on this thread reads only the cache (`later`).
    static LATER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What `pages` answers inside `later` for pages it has not read yet, in place of a run.
pub const NOT_YET: &str = "PaddleOCR-VL had not read them yet";

/// `f`, with `pages` on this thread reading only the cache: pages not read before are the error
/// `NOT_YET`, so a caller finds the papers the reader must run on, and runs it once the model has
/// let go of its memory (`larch::Larch::set_aside`).
pub fn later<T>(f: impl FnOnce() -> T) -> T {
    let before = LATER.replace(true);
    let out = f();
    LATER.set(before);
    out
}

/// Pages `pages` (from 0) of `pdf`, whose bytes hash to `sha256`, as PaddleOCR-VL reads them: each
/// from `<data_dir>/agent/extract/` when it was read before, the rest in one run, then kept there.
/// `stop` ends the run. A page the reader gives nothing for is not in the map.
pub fn pages(
    program: &(PathBuf, Option<PathBuf>),
    pdf: &Path,
    sha256: &str,
    pages: &[usize],
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<BTreeMap<usize, Page>, String> {
    let mut found = BTreeMap::new();
    let mut missing = Vec::new();
    for &p in pages {
        let (_, cached) = docling::cache_file(data_dir, sha256, &format!("{CACHE}-p{p}"), "")?;
        match (fs::read(&cached).ok()).and_then(|b| serde_json::from_slice::<Page>(&b).ok()) {
            Some(page) => {
                found.insert(p, page);
            }
            None => missing.push(p),
        }
    }
    if missing.is_empty() {
        return Ok(found);
    }
    if LATER.get() {
        return Err(NOT_YET.into());
    }
    let (dir, _) = docling::cache_file(data_dir, sha256, CACHE, "")?;
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let out = tempfile::Builder::new()
        .prefix(&format!("{sha256}.paddle-run"))
        .suffix(".json")
        .tempfile_in(&dir)
        .map_err(|e| format!("a file for PaddleOCR-VL's output in {}: {e}", dir.display()))?;
    let mut cmd = Command::new(&program.0);
    no_window(&mut cmd)
        .env("HF_HUB_OFFLINE", "1")
        .env("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True");
    if let Some(script) = &program.1 {
        // Isolated from the user's Python settings, and writing nothing into the installed folder.
        cmd.args(["-I", "-B"]).arg(script);
    }
    cmd.arg(pdf).arg(out.path());
    cmd.args(missing.iter().map(|p| p.to_string()));
    output_until(cmd, LIMIT, stop).map_err(|e| format!("PaddleOCR-VL: {e}"))?;
    let said: Said = (fs::read(out.path()).map_err(|e| e.to_string()))
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| format!("PaddleOCR-VL's output: {e}"))?;
    for p in missing {
        if let Some(page) = said.pages.get(&p.to_string()) {
            let (_, cached) = docling::cache_file(data_dir, sha256, &format!("{CACHE}-p{p}"), "")?;
            docling::keep(&cached, page);
            found.insert(p, page.clone());
        }
    }
    Ok(found)
}

/// The script's output file.
#[derive(Deserialize)]
struct Said {
    pages: BTreeMap<String, Page>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_come_from_the_cache_without_a_run() {
        let data = tempfile::tempdir().unwrap();
        let sha = "ab".repeat(32);
        let (dir, cached) =
            docling::cache_file(data.path(), &sha, &format!("{CACHE}-p2"), "").unwrap();
        fs::create_dir_all(dir).unwrap();
        let page = Page {
            text: "| a | 1.5 |".into(),
            tables: vec!["| a | 1.5 |".into()],
        };
        docling::keep(&cached, &page);
        // A program that is not there would fail the run: the cache must answer alone.
        let program = (PathBuf::from("/nonexistent/paddle"), None);
        let got = pages(
            &program,
            Path::new("x.pdf"),
            &sha,
            &[2],
            data.path(),
            &AtomicBool::new(false),
        );
        assert_eq!(got.unwrap().get(&2), Some(&page));
    }

    #[test]
    fn a_missing_program_is_an_error_not_a_panic() {
        let data = tempfile::tempdir().unwrap();
        let program = (PathBuf::from("/nonexistent/paddle"), None);
        let got = pages(
            &program,
            Path::new("x.pdf"),
            &"cd".repeat(32),
            &[0],
            data.path(),
            &AtomicBool::new(false),
        );
        assert!(got.is_err());
    }

    /// Inside `later` a page not read yet is `NOT_YET`, never a run: the program here would fail
    /// if it ran. Outside, the same call runs it.
    #[test]
    fn later_reads_only_the_cache() {
        let data = tempfile::tempdir().unwrap();
        let program = (PathBuf::from("/nonexistent/paddle"), None);
        let ask = || {
            pages(
                &program,
                Path::new("x.pdf"),
                &"ef".repeat(32),
                &[0],
                data.path(),
                &AtomicBool::new(false),
            )
        };
        assert_eq!(later(ask).unwrap_err(), NOT_YET);
        assert_ne!(ask().unwrap_err(), NOT_YET);
    }
}
