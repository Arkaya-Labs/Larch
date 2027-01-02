//! meta_analysis as a chat tool: a folder of trial papers and a review's question in; for each
//! paper the rows the question asks for, each value with its page and quote, checked against the
//! paper, and a CSV, a report with the pooled effect, and an audit written into Larch's data
//! folder, as research keeps its reports, under `meta-analysis/`: the run writes nothing into
//! the user's folders.
//!
//! Each paper is read twice, first with thinking off and then with thinking on, and the values
//! where the readings differ are flagged (`run::paired`). On the 16 GB setup this was the most
//! accurate way measured (Mac, 28 to 29 Dec, 558 values people extracted from 16 papers): one
//! reading left 3.9% to 5.4% of them wrong with no flag; two readings with thinking on, seeds 1
//! and 2, left 3.6%, because both readings chose the same wrong measure; a reading with thinking
//! off paired with one with thinking on left 0.7%, as did PDF text paired with clean text. Thinking
//! also cut the wrong values the model gave from 8.4% to 2.5%. It is slow, minutes per paper, so
//! each paper's readings go to the audit as it finishes, and a run asked again for the same
//! question and folder goes on from where it stopped. Each run's start, with the model and context
//! it ran on, goes to runs.jsonl beside the audit.

use std::{
    fs,
    io::{Read as _, Write as _},
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool, atomic::Ordering, mpsc},
    time::Instant,
};

use larch::Larch;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    folio::paddle,
    meta_analysis::{
        extract::{Problem, Row},
        gaps,
        protocol::{self, Rules},
        report,
        run::{self, Extracted, Options, Paper},
    },
    parse::Family,
    skills::ask_docs,
    tool::{Permission, ToolCtx, ToolError, ToolSpec},
    workers::Workers,
};

/// The skill's name as a chat tool.
pub const TOOL: &str = "meta_analysis";

/// The tool's description. Slow and writes files, so the model should take it only when asked.
const TOOL_DESCRIPTION: &str = "Extracts the data for a meta-analysis from the trial papers \
(.pdf, .txt, .md) in a folder: for each comparison of a treatment with its control that the \
question asks for, the means, spreads and counts, each with its page and quote, checked against \
the paper. Saves a CSV, a report with the pooled effect and an audit, and gives their paths. It \
takes minutes per paper: use it only when the user asks for a meta-analysis or a data \
extraction table.";

/// The `question` argument's description: the review's question names what to extract.
const QUESTION: &str = "The review's question, in the user's words: the treatment, its control \
and the outcomes to extract, such as \"Biostimulant vs untreated control: harvested yield\"";

/// The folder of the runs, inside the data folder.
pub const OUT: &str = "meta-analysis";

/// Where the run for `question` over `folder` keeps its files: `<data_dir>/meta-analysis/
/// <folder name>-<hash of the folder's path, the question and the rules>`, so the same ask finds
/// its audit again and goes on from it, and changed rules read every paper again. A run with no
/// rule set is keyed as before the rules, so its earlier runs are still found.
pub fn out_dir(data_dir: &Path, folder: &Path, question: &str, rules: Option<&Rules>) -> PathBuf {
    let name: String = (folder.file_name())
        .map_or_else(|| "papers".into(), |n| n.to_string_lossy().into_owned())
        .chars()
        .map(|c| match c.is_alphanumeric() || c == '-' || c == '_' {
            true => c,
            false => '-',
        })
        .take(40)
        .collect();
    let mut key = format!("{}\n{}", folder.display(), question.trim());
    if let Some(r) = rules.filter(|r| !r.is_empty()) {
        key.push_str("\nrules\n");
        key.push_str(&r.lines());
    }
    let hash = larch::bench::sha256(key.as_bytes());
    let short: String = hash[..6].iter().map(|b| format!("{b:02x}")).collect();
    data_dir.join(OUT).join(format!("{name}-{short}"))
}

/// Tokens each turn may think: the 16 GB setup's room (`serve::THINK_TURN_TOKENS`).
pub const THINKING: u32 = crate::meta_analysis::serve::THINK_TURN_TOKENS;

/// How a run reads its papers.
#[derive(Clone, Copy, Debug)]
pub struct Review {
    /// The model's family, for its parameters.
    pub family: Option<Family>,
    /// Readings of each paper: 1, or 2 to flag where they differ.
    pub readings: u8,
    /// Tokens each turn may think; 0 turns thinking off. With 2 readings only the second thinks.
    pub thinking: u32,
    /// After the readings, look for what they missed and read only that once more
    /// (`meta_analysis::gaps`). Off unless `LARCH_META_GAPS=1` until a 35B run on the development
    /// papers shows it moves missed values to right without adding wrong ones unflagged; then
    /// turn it on by default.
    pub gaps: bool,
}

/// The switch that turns the extra reading of what the readings missed on (`Review::gaps`).
pub const GAPS_ENV: &str = "LARCH_META_GAPS";

/// The seed of the extra reading, apart from the readings' 1 and 2.
const GAPS_SEED: u64 = 3;

impl Default for Review {
    fn default() -> Self {
        Review {
            family: None,
            readings: 2,
            thinking: THINKING,
            gaps: std::env::var_os(GAPS_ENV).is_some_and(|v| v == "1"),
        }
    }
}

/// One paper's line in the audit: what the run needs to go on from it, and what it measured.
#[derive(Debug, Deserialize, Serialize)]
struct Line {
    /// The question the paper was read for: a line for another question is not reused.
    question: String,
    /// The file's name.
    paper: String,
    /// Its SHA-256, so a changed file is read again.
    sha256: String,
    /// Each reading's final rows, or why it gave none.
    readings: Vec<Reading>,
    /// Seconds the paper took, both readings.
    seconds: f64,
    /// When the paper was done (UTC), so a memory log kept beside the app can be matched to it.
    #[serde(default)]
    finished: String,
    /// The extra reading of what the readings missed (`Review::gaps`), when one ran.
    #[serde(default)]
    extra: Option<Reading>,
    /// What the readings depended on besides the paper (`fingerprint`): a line whose readings
    /// were made by another model, build, prompt, protocol or switch is not reused. Empty in
    /// lines written before it existed, which are never reused.
    #[serde(default)]
    fingerprint: String,
}

/// One reading of a paper, as the audit keeps it.
#[derive(Debug, Deserialize, Serialize)]
struct Reading {
    rows: Vec<Row>,
    error: Option<String>,
    prompt_tokens: u32,
    generated_tokens: u32,
    /// Tokens each turn could think; 0 read the paper with thinking off (`run::thinking_tokens`).
    #[serde(default)]
    thinking: u32,
    /// Whether its pages were cut to fit the prompt (`Extracted::cut`), so a kept reading still
    /// says so. False in lines written before it existed.
    #[serde(default)]
    cut: bool,
    /// The whole reading as the run judged it (first answer, feedback, checks), for a person;
    /// not read back.
    #[serde(default, skip_deserializing)]
    extracted: Option<Value>,
}

/// What a run made.
#[derive(Debug)]
pub struct Outcome {
    /// The folder it wrote: report.md, rows.csv and audit.jsonl.
    pub out: PathBuf,
    /// The papers with rows or a reason in the report, and of them those read by an earlier run.
    pub papers: usize,
    pub resumed: usize,
    /// Papers that could not be read, with why.
    pub skipped: Vec<(String, String)>,
    /// Whether the run was stopped before every paper was read.
    pub stopped: bool,
    /// The papers whose lists may lack rows the paper has (`run::ROWS_MAY_BE_MISSING`): the
    /// token limit cut them.
    pub short: Vec<String>,
    /// The report, as report.md has it.
    pub markdown: String,
    /// The chat's answer's first lines, from the run's values (`report::summary`).
    pub head: String,
}

/// The review's rules file the chat writes into the papers folder (`ask`), which a scientist may
/// edit; never read as a paper.
pub const PROTOCOL_FILE: &str = "protocol.md";

/// Files in a papers folder that are not papers: the rules, and a folder's own notes.
const NOT_PAPERS: [&str; 2] = [PROTOCOL_FILE, "readme.md"];

/// The papers in `folder`: its .pdf, .txt and .md files, by name, not those of its subfolders,
/// not hidden ones, such as the `._` copies macOS writes on a USB stick, and not its rules or
/// readme (`NOT_PAPERS`).
pub fn papers_in(folder: &Path) -> Result<Vec<PathBuf>, ToolError> {
    let entries =
        fs::read_dir(folder).map_err(|e| ToolError::Io(folder.display().to_string(), e))?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| e.path())
        .filter(|p| is_paper(p))
        .collect();
    files.sort();
    Ok(files)
}

/// Whether `path` is a file a run reads: a .pdf, .txt or .md that is not a folder's rules or
/// readme (`NOT_PAPERS`).
fn is_paper(path: &Path) -> bool {
    let ext = (path.extension())
        .and_then(|e| e.to_str())
        .map(str::to_lowercase);
    let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase());
    path.is_file()
        && matches!(ext.as_deref(), Some("pdf" | "txt" | "md"))
        && !name.is_some_and(|n| NOT_PAPERS.contains(&n.as_str()))
}

/// The papers of `files` a chat may read, by ask_docs' rule (`ask_docs::visible`): not a link
/// that leads out of the attached folders, or into a hidden folder or the agent's own data.
fn inside(ctx: &ToolCtx, folder: &Path, files: Vec<PathBuf>) -> Vec<PathBuf> {
    let (bases, data) = ask_docs::scope(ctx, folder);
    (files.into_iter())
        .filter(|f| {
            ask_docs::visible(ctx, &bases, f, data.as_deref()).is_some_and(|(_, m)| m.is_file())
        })
        .collect()
}

/// The folder a chat's run is kept by, where its rules go: the first folder attached, or with
/// none, the folder of the first paper attached one by one; `None` with neither.
pub(crate) fn folder_of(allowed: &[PathBuf]) -> Option<PathBuf> {
    match allowed.iter().find(|a| a.is_dir()) {
        Some(folder) => Some(folder.clone()),
        None => singles(allowed).first()?.parent().map(Path::to_path_buf),
    }
}

/// The papers attached one by one, by name: the chat's papers when no folder is attached.
fn singles(allowed: &[PathBuf]) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = allowed.iter().filter(|a| is_paper(a)).cloned().collect();
    files.sort();
    files
}

/// What a run says when another run has the same folder and question's audit open.
const BUSY: &str = "another /meta-analysis run with this question is reading these papers now: \
                    ask again when it has ended";

/// Opens the audit at `path` to add lines to, locked for this run, so two runs of one folder and
/// question do not write one file at once, and reads the lines an earlier run wrote for
/// `question` (`earlier`). A file that does not end in a newline, as when a run stopped in the
/// middle of a line, gets one first, so the next paper's line is not joined to the torn one. An
/// error reading it is the run's error, not an empty audit.
fn open_audit(path: &Path, question: &str) -> Result<(fs::File, Vec<Line>), ToolError> {
    let io = |e| ToolError::Io(path.display().to_string(), e);
    // Read through the same handle: on Windows the lock keeps any other handle from reading.
    let mut audit = (fs::OpenOptions::new().create(true).read(true).append(true))
        .open(path)
        .map_err(io)?;
    match audit.try_lock() {
        Ok(()) => {}
        Err(fs::TryLockError::WouldBlock) => return Err(ToolError::Invalid(BUSY.into())),
        Err(fs::TryLockError::Error(e)) => return Err(io(e)),
    }
    let mut bytes = Vec::new();
    audit.read_to_end(&mut bytes).map_err(io)?;
    if !bytes.is_empty() && !bytes.ends_with(b"\n") {
        (audit.write_all(b"\n"))
            .and_then(|()| audit.sync_data())
            .map_err(io)?;
    }
    Ok((audit, earlier(&bytes, question)))
}

/// The audit's lines for `question`, by file name, as an earlier run wrote them. Each line is
/// decoded on its own, so a line torn inside a character such as "±" loses only itself; a line
/// that cannot be read is left out, so its paper is read again.
fn earlier(audit: &[u8], question: &str) -> Vec<Line> {
    (audit.split(|&b| b == b'\n'))
        .filter_map(|l| serde_json::from_slice::<Line>(l).ok())
        .filter(|l| l.question == question)
        .collect()
}

/// The `LARCH_META_*` and `LARCH_PDF_*` switches that are set, by name, as they change what a
/// reading is.
fn switches() -> Vec<(String, String)> {
    let mut set: Vec<(String, String)> = (std::env::vars_os())
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .filter(|(k, _)| k.starts_with("LARCH_META_") || k.starts_with("LARCH_PDF_"))
        .collect();
    set.sort();
    set
}

/// A hash of what a paper's readings depend on besides the paper itself: the model (name, quant,
/// size) and context, the build, the instructions and form the model is given, the protocol, the
/// readings and thinking, and the switches. A run reuses an earlier reading only when this is the
/// same, so a new build, a swapped model or an edited protocol reads the papers again rather than
/// keeping old answers. Google's Harness² has this bug open: its resume reused outputs after the
/// task's inputs changed (github.com/google-research/harness2/issues/65).
fn fingerprint(parts: &[(&str, String)], switches: &[(String, String)]) -> String {
    let mut text = String::new();
    for (k, v) in parts {
        text.push_str(&format!("{k}={}\n{v}\n", v.len()));
    }
    for (k, v) in switches {
        text.push_str(&format!("switch {k}={}\n{v}\n", v.len()));
    }
    larch::bench::hex(&larch::bench::sha256(text.as_bytes()))
}

/// Whether a paper's readings may be saved for a later run to keep: not when the engine failed a
/// turn in a way that need not happen again (`run::passing`).
fn worth_saving(readings: &[Extracted]) -> bool {
    !readings.iter().any(|x| x.engine_failed)
}

/// The newest of `before` for the paper named `name` with contents `sha256` that was read
/// `readings` times with `fingerprint`; a line without a fingerprint never matches, and nor does
/// one with a reading that failed (`failed`).
fn kept_line<'a>(
    before: &'a [Line],
    (name, sha256): (&str, &str),
    readings: u8,
    fingerprint: &str,
) -> Option<&'a Line> {
    (before.iter()).rev().find(|l| {
        l.paper == name
            && l.sha256 == sha256
            && l.readings.len() == usize::from(readings)
            && !l.fingerprint.is_empty()
            && l.fingerprint == fingerprint
            && !l.readings.iter().any(failed)
    })
}

/// Whether a kept reading failed, so its paper is read again: it has an error other than the
/// note that a list the token limit cut may lack rows (`run::ROWS_MAY_BE_MISSING`), which the
/// same reading gives again. A reading lost to an answer that could not be parsed was kept for
/// good, so a fix of the parser never reached a paper already read (PR 118 review, finding 6).
fn failed(r: &Reading) -> bool {
    (r.error.as_deref()).is_some_and(|e| !e.contains(run::ROWS_MAY_BE_MISSING))
}

impl Review {
    /// This run's `fingerprint` on the loaded model: its name, quant, size in bytes and context;
    /// the review's `rules` as the prompt gives them (`Rules::block`; none, as before them); and
    /// the chart reader `data_dir` has, since installing one adds chart lines to the text the
    /// readings read.
    fn fingerprint(
        &self,
        (model, quant, weights_bytes, ctx_max): (&str, &str, u64, u32),
        rules: Option<&Rules>,
        data_dir: &Path,
    ) -> String {
        let parts = [
            ("model", model.to_string()),
            ("quant", quant.to_string()),
            ("weights_bytes", weights_bytes.to_string()),
            ("ctx_max", ctx_max.to_string()),
            ("family", format!("{:?}", self.family)),
            ("larch", larch::VERSION.to_string()),
            ("larch_agent", env!("CARGO_PKG_VERSION").to_string()),
            ("system", run::system().to_string()),
            (
                "schema",
                crate::meta_analysis::extract::row_schema().to_string(),
            ),
            ("protocol", rules.map(Rules::block).unwrap_or_default()),
            ("readings", self.readings.to_string()),
            ("thinking", self.thinking.to_string()),
            ("gaps", self.gaps.to_string()),
            (
                "charts",
                format!("{:?}", crate::meta_analysis::charts::reader(data_dir)),
            ),
            (
                "pdf",
                format!(
                    "symbols {} upright {} ocr {} pictures {}",
                    crate::folio::symbols::enabled(),
                    crate::folio::upright::enabled(),
                    if run::ocr() {
                        crate::folio::ocr::VERSION
                    } else {
                        0
                    },
                    crate::folio::bitmaps::VERSION
                ),
            ),
            (
                "scans",
                // The scan reader changes the pages OCR read, so a run with it installed or
                // taken away reads the papers again.
                match run::scans_paddle(data_dir) {
                    true => crate::folio::paddle::CACHE.to_owned(),
                    false => "ocr".to_owned(),
                },
            ),
        ];
        fingerprint(&parts, &switches())
    }

    /// Reads every paper in `folder` for `question` on `larch` and writes `<folder>/meta-analysis`.
    /// A paper an earlier run read for the same question, and that has not changed, is taken from
    /// its audit. `stop` ends the run between turns; what it read stays in the audit. `rules` are
    /// the review's (`protocol`), with `from` saying where they came from for the report; `None`
    /// reads every paper as before the rules, and the report says Larch decided each one.
    pub fn run(
        &self,
        larch: &Larch,
        workers: &Workers,
        ctx: &ToolCtx,
        (folder, files, question, rules, from): (&Path, &[PathBuf], &str, Option<&Rules>, &str),
        stop: &AtomicBool,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Outcome, ToolError> {
        let question = question.trim();
        if question.is_empty() {
            return Err(ToolError::Invalid("the question is empty".into()));
        }
        if files.is_empty() {
            return Err(ToolError::Invalid(format!(
                "{} has no .pdf, .txt or .md papers",
                folder.display()
            )));
        }
        let d = larch.deployment();
        context_fits(d.ctx_max)?;
        let out = out_dir(&ctx.data_dir, folder, question, rules);
        let section = match rules {
            Some(r) if !r.is_empty() => r.report_section(from),
            _ => protocol::report_section_none(),
        };
        fs::create_dir_all(&out).map_err(|e| ToolError::Io(out.display().to_string(), e))?;
        // What ran it, for a person comparing runs: the audit's lines give each paper's seconds
        // and tokens.
        let started = json!({
            "started": larch::bench::utc_now(),
            "question": question,
            "papers": files.len(),
            "readings": self.readings,
            "thinking": self.thinking,
            "model": d.model.as_str(),
            "arch": d.arch.as_str(),
            "quant": d.quant.as_str(),
            "params_b": d.params_b,
            "weights_bytes": d.weights_bytes,
            "ctx_max": d.ctx_max,
            "device": d.device_name.as_str(),
            "larch_agent": env!("CARGO_PKG_VERSION"),
            // How the papers were read, which the app's defaults set when no environment
            // does: the chart reader (null = no charts), the PDF fixes and the picking rules.
            "charts": crate::meta_analysis::charts::reader(&ctx.data_dir),
            "pdf_symbols": crate::folio::symbols::enabled(),
            "pdf_upright": crate::folio::upright::enabled(),
            "pdf_ocr": run::ocr(),
            "pick": run::pick_values(),
            "rules": rules.map(Rules::lines).unwrap_or_default(),
        });
        let runs = out.join("runs.jsonl");
        (fs::OpenOptions::new().create(true).append(true).open(&runs))
            .and_then(|mut f| {
                writeln!(f, "{started}")?;
                f.sync_data()
            })
            .map_err(|e| ToolError::Io(runs.display().to_string(), e))?;
        let audit_path = out.join("audit.jsonl");
        let (mut audit, before) = open_audit(&audit_path, question)?;
        let fp = self.fingerprint(
            (
                d.model.as_str(),
                d.quant.as_str(),
                d.weights_bytes,
                d.ctx_max,
            ),
            rules,
            &ctx.data_dir,
        );
        let namespace = crate::namespace(&ctx.data_dir);
        let (mut done, mut skipped, mut resumed) = (Vec::new(), Vec::new(), 0);
        // Every paper is read before any model turn. PaddleOCR-VL (`run::paddle_text`) cannot
        // share a 16 GB Mac with the model, so this first pass reads only its cache
        // (`paddle::later`), and the papers with scanned pages it has not read are read again with
        // the model set aside (`read_with_model_aside`).
        let mut read = Vec::with_capacity(files.len());
        for (i, file) in files.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            progress(&format!(
                "Reading the pages of paper {} of {}",
                i + 1,
                files.len()
            ));
            read.push(paddle::later(|| {
                Paper::read(&ctx.data_dir, file, i, question, false, stop)
            }));
        }
        let waiting: Vec<usize> = (read.iter().enumerate())
            .filter(|(_, r)| r.as_ref().is_ok_and(scans_not_read))
            .map(|(i, _)| i)
            .collect();
        if !waiting.is_empty() && !stop.load(Ordering::Relaxed) {
            progress(&format!(
                "Reading the scanned pages of {} papers with the model set aside",
                waiting.len()
            ));
            let todo: Vec<(usize, PathBuf)> =
                (waiting.iter()).map(|&i| (i, files[i].clone())).collect();
            read_with_model_aside(larch, &ctx.data_dir, todo, question, stop)
                .map_err(|e| ToolError::Skill(format!("loading the model again: {e:?}")))?;
            for &i in &waiting {
                read[i] = paddle::later(|| {
                    Paper::read(&ctx.data_dir, &files[i], i, question, false, stop)
                });
            }
        }
        // A stop while reading leaves papers unread: the run is stopped, not finished.
        let mut stopped = read.len() < files.len();
        for ((i, file), paper) in files.iter().enumerate().zip(read) {
            if stop.load(Ordering::Relaxed) {
                stopped = true;
                break;
            }
            let paper = match paper {
                Ok(mut p) => {
                    p.rules = rules.cloned();
                    p
                }
                Err(e) => {
                    let name = file.file_name().map_or_else(
                        || file.display().to_string(),
                        |n| n.to_string_lossy().into_owned(),
                    );
                    skipped.push((name, e));
                    continue;
                }
            };
            let at = format!("Paper {} of {}, {}", i + 1, files.len(), paper.doc.name);
            if let Some(note) = &paper.charts_note {
                progress(&format!("{at}: {note}"));
            }
            let kept = kept_line(
                &before,
                (&paper.doc.name, &paper.doc.sha256),
                self.readings,
                &fp,
            );
            let readings: Vec<Extracted> = match kept {
                Some(line) => {
                    progress(&format!("{at}: kept from the earlier run"));
                    resumed += 1;
                    (line.readings.iter())
                        .map(|r| reading_of(&paper, r))
                        .collect()
                }
                None => {
                    let start = Instant::now();
                    let mut readings = Vec::new();
                    for n in 1..=self.readings {
                        progress(&format!("{at}: reading {n} of {}", self.readings));
                        // Of 2 readings, the first is greedy with thinking off and the second
                        // thinks, sampled: readings that differ this way catch the wrong measure
                        // that two thinking readings both chose. Thinking off, the second samples.
                        let (thinking, seed) = match (self.thinking, n) {
                            (0, 1) => (0, None),
                            (0, n) => (0, Some(u64::from(n))),
                            (_, 1) if self.readings > 1 => (0, None),
                            (t, n) => (t, Some(u64::from(n.max(2) - 1))),
                        };
                        let options = Options {
                            feedback: true,
                            thinking,
                            seed,
                        };
                        let x = run::extract(
                            larch,
                            workers,
                            (self.family, namespace),
                            std::slice::from_ref(&paper),
                            options,
                            stop,
                        )
                        .map_err(|e| ToolError::Skill(e.to_string()))?
                        .pop()
                        .ok_or_else(|| ToolError::Skill("the run returned no paper".into()))?;
                        // A reading the stop cut short is not kept.
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        readings.push(x);
                    }
                    if readings.len() < usize::from(self.readings) {
                        // A paper stopped between its readings is read again next time.
                        stopped = true;
                        break;
                    }
                    // A reading the engine failed (a lost GPU, say) is shown but not saved, so
                    // the next ask reads the paper again instead of keeping it with no rows.
                    if worth_saving(&readings) {
                        let line = Line {
                            question: question.into(),
                            paper: paper.doc.name.clone(),
                            sha256: paper.doc.sha256.clone(),
                            readings: readings.iter().map(reading).collect(),
                            seconds: start.elapsed().as_secs_f64(),
                            finished: larch::bench::utc_now(),
                            extra: None,
                            fingerprint: fp.clone(),
                        };
                        append(&mut audit, &audit_path, &line)?;
                    }
                    readings
                }
            };
            let mut x = run::paired(&paper, &readings[0], readings.get(1));
            if self.gaps {
                let start = Instant::now();
                let tables = gaps::tables_of(&paper, file, stop);
                let count = |t: &str| larch.token_ids(t).len();
                let tokens = run::page_tokens(d.ctx_max, count(run::system()) as u32, 0);
                let (found, text) = gaps::plan(&paper, &tables, &x.rows, tokens, &count);
                let extra = match (kept.and_then(|l| l.extra.as_ref()), text) {
                    (_, None) => None,
                    (Some(r), Some(text)) => Some((text, reading_of(&paper, r))),
                    (None, Some(text)) => {
                        progress(&format!("{at}: reading what the readings missed"));
                        let options = Options {
                            feedback: true,
                            thinking: self.thinking,
                            seed: Some(GAPS_SEED),
                        };
                        let e = run::extract_prompts(
                            larch,
                            workers,
                            (self.family, namespace),
                            std::slice::from_ref(&paper),
                            vec![(text.clone(), false)],
                            options,
                            stop,
                        )
                        .map_err(|e| ToolError::Skill(e.to_string()))?
                        .pop()
                        .ok_or_else(|| ToolError::Skill("the run returned no paper".into()))?;
                        if stop.load(Ordering::Relaxed) {
                            stopped = true;
                            break;
                        }
                        let line = Line {
                            question: question.into(),
                            paper: paper.doc.name.clone(),
                            sha256: paper.doc.sha256.clone(),
                            readings: readings.iter().map(reading).collect(),
                            seconds: kept.map_or(0.0, |l| l.seconds)
                                + start.elapsed().as_secs_f64(),
                            finished: larch::bench::utc_now(),
                            extra: Some(reading(&e)),
                            fingerprint: fp.clone(),
                        };
                        if worth_saving(std::slice::from_ref(&e)) {
                            append(&mut audit, &audit_path, &line)?;
                        }
                        Some((text, e))
                    }
                };
                let extra = extra.as_ref().map(|(t, e)| (t.as_str(), e));
                gaps::finish(&paper, &mut x, &tables, &found, extra);
            }
            for (row, problems) in x.rows.iter_mut().zip(&mut x.problems) {
                if protocol::bare_spread_as_sd(rules, row) {
                    problems.push(Problem::SpreadTakenAsSd);
                }
            }
            done.push(x);
            // What is read so far, so a long run shows its rows before it ends.
            write(&out, (question, &section), &done, &skipped)?;
        }
        let markdown = write(&out, (question, &section), &done, &skipped)?;
        let short = short(&done);
        Ok(Outcome {
            out,
            papers: done.len(),
            resumed,
            skipped,
            stopped,
            short,
            markdown,
            head: report::summary(question, &done),
        })
    }
}

/// A reading as the audit keeps it.
fn reading(x: &Extracted) -> Reading {
    Reading {
        rows: x.rows.clone(),
        error: x.error.clone(),
        prompt_tokens: x.prompt_tokens,
        generated_tokens: x.generated_tokens,
        thinking: x.thinking,
        cut: x.cut,
        extracted: serde_json::to_value(x).ok(),
    }
}

/// Writes `line` at the end of the audit and syncs it, so a stopped run keeps it.
fn append(audit: &mut fs::File, path: &Path, line: &Line) -> Result<(), ToolError> {
    let mut text = serde_json::to_string(line).map_err(|e| ToolError::Skill(e.to_string()))?;
    text.push('\n');
    (audit.write_all(text.as_bytes()))
        .and_then(|()| audit.sync_data())
        .map_err(|e| ToolError::Io(path.display().to_string(), e))
}

/// A reading an earlier run kept, judged again on `paper`: its rows, with their checks.
fn reading_of(paper: &Paper, r: &Reading) -> Extracted {
    let problems = r.rows.iter().map(|row| run::checks(paper, row)).collect();
    Extracted {
        paper: paper.doc.name.clone(),
        cut: r.cut,
        first: Ok(r.rows.clone()),
        first_problems: Vec::new(),
        feedback: None,
        rows: r.rows.clone(),
        kept_first: Vec::new(),
        problems,
        error: r.error.clone(),
        prompt_tokens: r.prompt_tokens,
        generated_tokens: r.generated_tokens,
        thinking: r.thinking,
        missing: Vec::new(),
        engine_failed: false,
    }
}

/// Writes report.md and rows.csv for `done` into `out`, and returns the report.
fn write(
    out: &Path,
    (question, rules): (&str, &str),
    done: &[Extracted],
    skipped: &[(String, String)],
) -> Result<String, ToolError> {
    let mut markdown = report::markdown(question, done);
    // The rules go after the head lines, which the chat's summary shows, before the papers.
    let at = markdown.find("\n## ").map_or(markdown.len(), |i| i + 1);
    markdown.insert_str(at, rules);
    if !skipped.is_empty() {
        markdown.push_str("## Papers not read\n\n");
        for (name, why) in skipped {
            markdown.push_str(&format!("- {name}: {why}\n"));
        }
        markdown.push('\n');
    }
    for (name, text) in [("report.md", &markdown), ("rows.csv", &run::csv(done))] {
        let path = out.join(name);
        fs::write(&path, text).map_err(|e| ToolError::Io(path.display().to_string(), e))?;
    }
    Ok(markdown)
}

/// meta_analysis as a chat tool: the skill on the chat's engine, inside the chat's allowed
/// folders.
pub(crate) struct MetaTool {
    /// The engine, its workers and the run's settings; `None` in `Registry::builtin`, whose specs
    /// the step parameters and the bench read, and which runs no model.
    pub(crate) engine: Option<(Larch, Workers, Review)>,
    /// Ends the run between turns when set: a chat sets it when its turn is dropped.
    pub(crate) stop: Arc<AtomicBool>,
    /// Gets a line as each paper's reading starts, for the chat to show.
    pub(crate) progress: Option<mpsc::Sender<String>>,
}

impl crate::tool::Tool for MetaTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: TOOL.into(),
            description: TOOL_DESCRIPTION.into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": QUESTION},
                    "folder": {"type": "string",
                               "description": "The folder of papers; the first allowed one if left out"},
                    "protocol": {"type": "string",
                                 "description": "The review's rules file, as the chat wrote it; \"\" for none; LARCH_META_PROTOCOL's if left out"}
                },
                "required": ["question"],
                "additionalProperties": false
            }),
            // It reads the papers and writes only its own files, in the data folder.
            permission: Permission::Read,
            untrusted_results: false,
            // Never cut: a few lines and the files' paths, which bound it.
            max_result_tokens: u32::MAX,
            max_args_tokens: crate::tool::ARGS_TOKENS,
        }
    }

    /// What the run made, in a few lines, and where its files are: the report itself is in the
    /// folder, too long for a chat.
    fn call(&self, args: &Value, ctx: &ToolCtx) -> Result<String, ToolError> {
        let Some((larch, workers, review)) = &self.engine else {
            return Err(ToolError::Invalid(format!(
                "{TOOL} runs only in a chat, which has the model's engine"
            )));
        };
        let question = crate::tool::str_arg(args, "question")?;
        // With no folder attached, the papers attached one by one are the run's, kept by their
        // folder (`folder_of`), which the chat does not allow as a whole.
        let singles = singles(&ctx.allowed);
        let (folder, files) = match ctx.allowed.iter().any(|a| a.is_dir()) {
            false if !singles.is_empty() => {
                let folder = folder_of(&ctx.allowed)
                    .ok_or_else(|| ToolError::Invalid("no folder is attached".into()))?;
                (folder, singles)
            }
            _ => {
                let first = folder_of(&ctx.allowed)
                    .map(|a| a.display().to_string())
                    .ok_or_else(|| ToolError::Invalid("no folder is attached".into()))?;
                let folder = args["folder"].as_str().unwrap_or(&first);
                let folder = crate::tool::plain(ctx.resolve(folder, false)?);
                let files = papers_in(&folder)?;
                (folder, files)
            }
        };
        let files = inside(ctx, &folder, files);
        // Hours of reading: idle sleep would pause it until someone woke the Mac (an Air's
        // default sleeps a few minutes after the screen goes dark).
        let _awake = larch_fetch::Awake::new();
        let mut tell = |line: &str| {
            if let Some(p) = &self.progress {
                // A chat that is gone has no one to show it to.
                let _ = p.send(line.to_owned());
            }
        };
        // The chat's rules file, or none when the person skipped the questions; a run not from the
        // chat keeps `LARCH_META_PROTOCOL`'s, as before.
        let (rules, from) = match args["protocol"].as_str() {
            Some("") => (None, String::new()),
            Some(path) => {
                let path = crate::tool::plain(ctx.resolve(path, false)?);
                let text = fs::read_to_string(&path)
                    .map_err(|e| ToolError::Io(path.display().to_string(), e))?;
                let rules = Rules::parse(&text).map_err(ToolError::Invalid)?;
                (Some(rules), path.display().to_string())
            }
            None => match protocol::rules() {
                Ok(r) => (r.clone(), "LARCH_META_PROTOCOL".to_owned()),
                Err(e) => return Err(ToolError::Invalid(e.clone())),
            },
        };
        let o = review.run(
            larch,
            workers,
            ctx,
            (&folder, &files, question, rules.as_ref(), &from),
            &self.stop,
            &mut tell,
        )?;
        Ok(summary(&o))
    }
}

/// The papers of `done` whose notes say rows may be missing (`run::ROWS_MAY_BE_MISSING`).
fn short(done: &[Extracted]) -> Vec<String> {
    (done.iter())
        .filter(|x| (x.error.as_deref()).is_some_and(|e| e.contains(run::ROWS_MAY_BE_MISSING)))
        .map(|x| x.paper.clone())
        .collect()
}

/// The chat's result for a run: its head lines and the files it wrote.
fn summary(o: &Outcome) -> String {
    // The papers, rows, that it is a draft, and each outcome's pooled effect with its interval
    // clustered by paper, from the run's values: the report's first lines lost them when the
    // question had several lines (PR 118 review, finding 13).
    let mut out = o.head.clone();
    if o.resumed > 0 {
        out.push_str(&format!(
            "\n\n{} of the {} papers were read by an earlier run for this question.",
            o.resumed, o.papers
        ));
    }
    if !o.skipped.is_empty() {
        out.push_str(&format!(
            "\n\n{} papers could not be read; the report lists why.",
            o.skipped.len()
        ));
    }
    if !o.short.is_empty() {
        out.push_str(&format!(
            "\n\nRows may be missing from {} of the papers, because the token limit cut their \
             lists: {}. The report says under each paper where its list stops; look in the paper \
             for the rows after it.",
            o.short.len(),
            o.short.join(", ")
        ));
    }
    if o.stopped {
        out.push_str("\n\nThe run was stopped. Ask again to go on from where it stopped.");
    }
    out.push_str(&format!(
        "\n\nFiles: {0}/report.md (each paper's rows and the values to check, with their quotes), \
         {0}/rows.csv and {0}/audit.jsonl.",
        o.out.display()
    ));
    out
}

/// Where the chat keeps the person's last answers, inside the data folder: they answer once, and
/// each later review starts from them (NJ, 31 Dec).
const SAVED: &str = "rules.md";

/// A `/meta-analysis` the chat asked the rules for and waits on, as `asked/<chat>.json` in the
/// run folder keeps it, so the reply finds its question and folder again, also after the chat
/// is opened again.
#[derive(Debug, Deserialize, Serialize)]
struct Asked {
    question: String,
    folder: PathBuf,
    /// The rules file shown: the folder's protocol.md, or a copy in the data folder when the
    /// folder cannot be written.
    protocol: PathBuf,
}

/// What the chat does with a `/meta-analysis` or the reply to its rules.
#[derive(Debug, PartialEq)]
pub enum Next {
    /// Answer with this text, and wait for the person.
    Say(String),
    /// Call the tool with these arguments.
    Run(Value),
}

fn asked_path(data_dir: &Path, chat: &str) -> PathBuf {
    let hash = larch::bench::sha256(chat.as_bytes());
    let short: String = hash[..8].iter().map(|b| format!("{b:02x}")).collect();
    data_dir
        .join(OUT)
        .join("asked")
        .join(format!("{short}.json"))
}

/// The first step of `/meta-analysis question` over `folder`: the rules to start from, shown for
/// one yes. They are the folder's protocol.md if it has one (a scientist's own, or a run's
/// before); else the person's saved answers from their last review, written there; else every
/// rule at "default", written there with its question. A protocol.md that cannot be read is
/// named with why, and nothing waits.
pub fn ask(data_dir: &Path, chat: &str, folder: &Path, question: &str) -> Next {
    let in_folder = folder.join(PROTOCOL_FILE);
    let (rules, said, protocol) = match fs::read_to_string(&in_folder) {
        Ok(text) => match Rules::parse(&text) {
            Ok(r) => (
                r,
                "These are the rules in protocol.md in the folder.",
                in_folder,
            ),
            Err(e) => {
                return Next::Say(format!(
                    "{} cannot be read: {e}. Fix that line (or delete the file to start from the \
                     questions), then ask again.",
                    in_folder.display()
                ));
            }
        },
        Err(_) => {
            let saved = fs::read_to_string(data_dir.join(OUT).join(SAVED))
                .ok()
                .and_then(|t| Rules::parse(&t).ok());
            let (rules, said) = match saved {
                Some(r) => (r, "These are your answers from your last review."),
                None => (
                    Rules::default(),
                    "Answer the questions, or leave one at default to let Larch decide it, paper \
                     by paper.",
                ),
            };
            let text = rules.file(question);
            let protocol = match fs::write(&in_folder, &text) {
                Ok(()) => in_folder,
                Err(_) => {
                    // A folder Larch may not write to: the rules go beside the chat's wait.
                    let copy = asked_path(data_dir, chat).with_extension("md");
                    match (copy.parent().map(fs::create_dir_all))
                        .unwrap_or(Ok(()))
                        .and_then(|()| fs::write(&copy, &text))
                    {
                        Ok(()) => copy,
                        Err(e) => {
                            return Next::Say(format!(
                                "The rules could not be written ({}: {e}).",
                                copy.display()
                            ));
                        }
                    }
                }
            };
            (rules, said, protocol)
        }
    };
    let asked = Asked {
        question: question.trim().into(),
        folder: folder.into(),
        protocol,
    };
    match wait(data_dir, chat, &asked) {
        Ok(()) => Next::Say(shown(&rules, said, &asked.protocol)),
        Err(e) => Next::Say(format!(
            "The question could not be kept for your reply: {e}."
        )),
    }
}

/// Keeps `asked` for the chat's next message.
fn wait(data_dir: &Path, chat: &str, asked: &Asked) -> std::io::Result<()> {
    let path = asked_path(data_dir, chat);
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::write(
        &path,
        serde_json::to_string(asked).map_err(std::io::Error::other)?,
    )
}

/// The chat's message with the rules: what they are for, each question with its answer, where the
/// file is, and the three replies it takes.
fn shown(rules: &Rules, said: &str, protocol: &Path) -> String {
    format!(
        "Before Larch reads the papers, set your review's rules (its protocol): they decide which \
         of the values a paper prints go into your table. {said}\n\n{}\nThey are in {}, which \
         you can edit instead of replying.\n\nReply **yes** to start with these rules. To change \
         one, reply with its line, such as `Form: final value` or `Count: replicates per \
         treatment` (one per line; `default` gives it back to Larch). Reply **skip** to let Larch \
         decide every rule itself, paper by paper; the report then says what it took.",
        rules.shown(),
        protocol.display()
    )
}

/// The chat's next step for `user`'s message when a `/meta-analysis` waits on its rules: "yes"
/// runs with the file's rules (read again, as the scientist may have edited it) and saves them as
/// the person's answers; "skip" runs with none; lines of rules change the file and show it again.
/// `None` when nothing waits, or the message is none of these: the wait ends, and the message is
/// the chat's as usual.
pub fn answer(data_dir: &Path, chat: &str, user: &str) -> Option<Next> {
    let path = asked_path(data_dir, chat);
    let asked: Asked = serde_json::from_str(&fs::read_to_string(&path).ok()?).ok()?;
    let said = user.trim();
    let first = (said.split_whitespace().next())
        .unwrap_or_default()
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase();
    let short = said.split_whitespace().count() <= 4;
    let done = || {
        let _ = fs::remove_file(&path);
    };
    let run = |protocol: String| {
        Next::Run(json!({
            "question": asked.question,
            "folder": asked.folder.display().to_string(),
            "protocol": protocol,
        }))
    };
    if short
        && matches!(
            first.as_str(),
            "yes" | "y" | "ok" | "okay" | "go" | "run" | "start"
        )
    {
        let text = match fs::read_to_string(&asked.protocol) {
            Ok(t) => t,
            Err(e) => {
                return Some(Next::Say(format!(
                    "{} cannot be read ({e}). Ask /meta-analysis again to write it anew.",
                    asked.protocol.display()
                )));
            }
        };
        return Some(match Rules::parse(&text) {
            Err(e) => Next::Say(format!(
                "{} cannot be read: {e}. Fix that line, then reply yes again.",
                asked.protocol.display()
            )),
            Ok(rules) => {
                // The person's answers, for their next review; a run goes on without them saved.
                let saved = data_dir.join(OUT).join(SAVED);
                let _ = fs::write(&saved, rules.file(""));
                done();
                run(asked.protocol.display().to_string())
            }
        });
    }
    if short && first == "skip" {
        done();
        return Some(run(String::new()));
    }
    if Rules::is_changes(said) {
        let now = fs::read_to_string(&asked.protocol)
            .ok()
            .and_then(|t| Rules::parse(&t).ok())
            .unwrap_or_default();
        return Some(match now.changed(said) {
            Err(e) => Next::Say(format!("{e}. Reply with the line again, or yes or skip.")),
            Ok(rules) => match fs::write(&asked.protocol, rules.file(&asked.question)) {
                Ok(()) => Next::Say(shown(&rules, "Changed as you said.", &asked.protocol)),
                Err(e) => Next::Say(format!(
                    "The rules could not be written ({}: {e}).",
                    asked.protocol.display()
                )),
            },
        });
    }
    done();
    None
}

/// Why a model loaded with a context of `ctx_max` cannot run a meta-analysis, if it cannot: under
/// `run::MIN_CONTEXT` its readings would see only a few pages of each paper and give few rows or
/// none, which reads as values the papers lack. The chat answers `/meta-analysis` with this text
/// itself, so the model never gets a turn to read the papers some other way, unchecked (a 16 GB
/// Mac at 12,288 did, 30 Dec).
pub fn too_small(ctx_max: u32) -> Option<String> {
    (ctx_max < run::MIN_CONTEXT).then(|| {
        format!(
            "The model is loaded with a context of {ctx_max} tokens, and a meta-analysis needs at \
             least {} so that each paper's results pages fit. Set Settings \u{203a} Advanced \
             \u{203a} Context window to {} or more, load the model again, and ask again.",
            run::MIN_CONTEXT,
            run::MIN_CONTEXT
        )
    })
}

/// `too_small` as the tool's error, for a run that does not come through the chat.
fn context_fits(ctx_max: u32) -> Result<(), ToolError> {
    too_small(ctx_max).map_or(Ok(()), |why| Err(ToolError::Invalid(why)))
}

/// Whether PaddleOCR-VL left `paper`'s scanned pages to this machine's OCR only because it had not
/// read them yet (`paddle::NOT_YET`).
fn scans_not_read(paper: &Paper) -> bool {
    (paper.tables_note.as_deref()).is_some_and(|n| n.contains(paddle::NOT_YET))
}

/// Reads `files` (each with its index) with the model set aside (`Larch::set_aside`), so
/// PaddleOCR-VL keeps their scanned pages in its cache, then loads the model again. What the
/// reading finds is not kept here: the next `Paper::read` takes it from the cache, and a page it
/// could not read stays with this machine's OCR, with why. `stop` ends the reading; the model
/// loads again either way.
fn read_with_model_aside(
    larch: &Larch,
    data_dir: &Path,
    files: Vec<(usize, PathBuf)>,
    question: &str,
    stop: &AtomicBool,
) -> Result<(), larch::EngineError> {
    // The reading runs on the engine's thread, which cannot borrow `stop`: a watcher copies it.
    let halt = Arc::new(AtomicBool::new(false));
    let done = AtomicBool::new(false);
    let (data_dir, question) = (data_dir.to_owned(), question.to_owned());
    std::thread::scope(|s| {
        s.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                if stop.load(Ordering::Relaxed) {
                    halt.store(true, Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        });
        let h = halt.clone();
        let got = larch.set_aside(move || {
            for (i, file) in &files {
                if h.load(Ordering::Relaxed) {
                    break;
                }
                let _ = Paper::read(&data_dir, file, *i, &question, false, &h);
            }
        });
        done.store(true, Ordering::Relaxed);
        got
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A context too small for a paper's results pages is refused before any paper is read.
    #[test]
    fn a_small_context_is_refused() {
        assert!(context_fits(run::MIN_CONTEXT).is_ok());
        assert!(context_fits(606_208).is_ok());
        let e = context_fits(12_288).unwrap_err().to_string();
        assert!(e.contains("context of 12288 tokens"), "{e}");
        assert!(e.contains("Context window to 32768"), "{e}");
    }

    #[test]
    fn a_folder_gives_its_papers_by_name() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "b.pdf",
            "a.PDF",
            "notes.md",
            "image.png",
            "c.txt",
            "protocol.md",
            "README.md",
        ] {
            fs::write(dir.path().join(name), "x").unwrap();
        }
        fs::create_dir(dir.path().join("sub")).unwrap();
        fs::write(dir.path().join("sub").join("d.pdf"), "x").unwrap();
        let names: Vec<String> = (papers_in(dir.path()).unwrap().iter())
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["a.PDF", "b.pdf", "c.txt", "notes.md"]);
    }

    /// The `._` files macOS writes beside each file on a USB stick or other non-Mac disk, and
    /// other hidden files, are not papers: each would be listed as a paper that could not be read.
    #[test]
    fn hidden_files_in_a_folder_are_not_papers() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["trial.pdf", "._trial.pdf", ".notes.md"] {
            fs::write(dir.path().join(name), "x").unwrap();
        }
        let names: Vec<String> = (papers_in(dir.path()).unwrap().iter())
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["trial.pdf"]);
    }

    /// A link in the folder to a paper outside the attached folders is not read, as ask_docs
    /// reads none (PR 118 review, finding 15); a link to a paper inside them is.
    #[cfg(unix)]
    #[test]
    fn a_link_out_of_the_folder_is_not_a_paper_to_read() {
        let (dir, out) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let folder = fs::canonicalize(dir.path()).unwrap();
        fs::write(folder.join("trial.pdf"), "x").unwrap();
        fs::write(out.path().join("secret.txt"), "x").unwrap();
        std::os::unix::fs::symlink(out.path().join("secret.txt"), folder.join("away.txt")).unwrap();
        std::os::unix::fs::symlink(folder.join("trial.pdf"), folder.join("same.pdf")).unwrap();
        let ctx = ToolCtx {
            allowed: vec![folder.clone()],
            data_dir: folder.join("data"),
            source: String::new(),
        };
        let files = papers_in(&folder).unwrap();
        assert_eq!(files.len(), 3, "{files:?}");
        let names: Vec<String> = (inside(&ctx, &folder, files).iter())
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["same.pdf", "trial.pdf"]);
    }

    /// The audit is read back for the same question only, and a line it cannot read is left
    /// out, so its paper is read again.
    #[test]
    fn an_earlier_run_is_reused_for_its_question() {
        let dir = tempfile::tempdir().unwrap();
        let audit = dir.path().join("audit.jsonl");
        let line = |q: &str| {
            serde_json::to_string(&Line {
                question: q.into(),
                paper: "a.pdf".into(),
                sha256: "abc".into(),
                readings: vec![Reading {
                    rows: Vec::new(),
                    error: Some("no rows".into()),
                    prompt_tokens: 1,
                    generated_tokens: 2,
                    thinking: 0,
                    cut: false,
                    extracted: Some(json!({"anything": true})),
                }],
                seconds: 3.0,
                finished: String::new(),
                extra: None,
                fingerprint: "fp".into(),
            })
            .unwrap()
        };
        fs::write(
            &audit,
            format!("{}\n{{broken\n{}\n", line("yield"), line("height")),
        )
        .unwrap();
        let kept = open_audit(&audit, "yield").unwrap().1;
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].readings[0].error.as_deref(), Some("no rows"));
        // A kept reading says whether its pages were cut; a line from before that says not.
        assert!(!kept[0].readings[0].cut);
        let cut: Reading = serde_json::from_value(json!({
            "rows": [], "error": null, "prompt_tokens": 1, "generated_tokens": 2, "cut": true
        }))
        .unwrap();
        assert!(cut.cut);
        assert!(
            open_audit(&dir.path().join("none.jsonl"), "yield")
                .unwrap()
                .1
                .is_empty()
        );
    }

    /// A run stopped in the middle of an audit line loses only that line (PR 118 review, finding
    /// 11): torn inside "±", it left the whole file unreadable as text, so every paper was read
    /// again; torn elsewhere, the next paper's line was joined to it and lost. Two runs of one
    /// folder and question at once: the second is refused.
    #[test]
    fn a_torn_audit_line_loses_only_itself_and_a_second_run_waits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("audit.jsonl");
        let line = |paper: &str| Line {
            question: "yield".into(),
            paper: paper.into(),
            sha256: "abc".into(),
            readings: vec![Reading {
                rows: Vec::new(),
                error: Some("5.42 ± 0.31".into()),
                prompt_tokens: 1,
                generated_tokens: 2,
                thinking: 0,
                cut: false,
                extracted: None,
            }],
            seconds: 3.0,
            finished: String::new(),
            extra: None,
            fingerprint: "fp".into(),
        };
        let whole = serde_json::to_string(&line("a.pdf")).unwrap();
        let torn = serde_json::to_string(&line("b.pdf")).unwrap();
        let cut = torn.find('±').unwrap() + 1;
        let mut bytes = format!("{whole}\n").into_bytes();
        bytes.extend_from_slice(&torn.as_bytes()[..cut]);
        assert!(std::str::from_utf8(&bytes).is_err());
        fs::write(&path, &bytes).unwrap();
        let (mut audit, kept) = open_audit(&path, "yield").unwrap();
        assert_eq!(
            kept.iter().map(|l| &l.paper[..]).collect::<Vec<_>>(),
            ["a.pdf"]
        );
        assert!(matches!(open_audit(&path, "yield"), Err(ToolError::Invalid(e)) if e == BUSY));
        append(&mut audit, &path, &line("c.pdf")).unwrap();
        drop(audit);
        let kept = open_audit(&path, "yield").unwrap().1;
        assert_eq!(
            kept.iter().map(|l| &l.paper[..]).collect::<Vec<_>>(),
            ["a.pdf", "c.pdf"]
        );
    }

    /// Installing the chart reader changes the text a run reads, so it changes the fingerprint.
    #[test]
    fn installing_the_chart_reader_reads_the_papers_again() {
        if std::env::var_os(crate::meta_analysis::charts::ENV).is_some() {
            return;
        }
        let data = tempfile::tempdir().unwrap();
        let model = ("m18", "Q3_K", 1, 32768);
        let review = Review::default();
        let before = review.fingerprint(model, None, data.path());
        assert_eq!(before, review.fingerprint(model, None, data.path()));
        let dir = data.path().join(crate::meta_analysis::charts::DIR);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("chart_text.py"), "").unwrap();
        assert_ne!(before, review.fingerprint(model, None, data.path()));
    }

    /// A paper is kept from an earlier run only when its readings had this run's fingerprint: a
    /// changed model, build, prompt, protocol or switch reads it again, and a line written before
    /// fingerprints existed is never kept.
    #[test]
    fn a_changed_fingerprint_reads_the_paper_again() {
        let line = |fingerprint: &str| Line {
            question: "yield".into(),
            paper: "a.pdf".into(),
            sha256: "abc".into(),
            readings: vec![Reading {
                rows: Vec::new(),
                error: None,
                prompt_tokens: 1,
                generated_tokens: 2,
                thinking: 0,
                cut: false,
                extracted: None,
            }],
            seconds: 3.0,
            finished: String::new(),
            extra: None,
            fingerprint: fingerprint.into(),
        };
        let parts = |protocol: &str| {
            fingerprint(
                &[("model", "m18".into()), ("protocol", protocol.into())],
                &[("LARCH_META_PICK".into(), "1".into())],
            )
        };
        let fp = parts("Time point: end of treatment");
        let before = vec![line(&fp)];
        let paper = ("a.pdf", "abc");
        assert!(kept_line(&before, paper, 1, &fp).is_some());
        assert_eq!(fp, parts("Time point: end of treatment"));
        // An edited protocol, another switch or another model reads the paper again.
        let edited = parts("Time point: end of follow-up");
        assert_ne!(edited, fp);
        assert!(kept_line(&before, paper, 1, &edited).is_none());
        let other_switch = fingerprint(
            &[
                ("model", "m18".into()),
                ("protocol", "Time point: end of treatment".into()),
            ],
            &[("LARCH_META_PICK".into(), "0".into())],
        );
        assert!(kept_line(&before, paper, 1, &other_switch).is_none());
        let other_model = fingerprint(
            &[
                ("model", "m19".into()),
                ("protocol", "Time point: end of treatment".into()),
            ],
            &[("LARCH_META_PICK".into(), "1".into())],
        );
        assert!(kept_line(&before, paper, 1, &other_model).is_none());
        // A part's text cannot run into the next part's name and give the same hash.
        assert_ne!(
            fingerprint(&[("a", "xb=".into()), ("c", String::new())], &[]),
            fingerprint(&[("a", "x".into()), ("b=c", String::new())], &[])
        );
        // A reading that failed is read again; one whose list may lack rows is kept.
        let mut broken = line(&fp);
        broken.readings[0].error = Some("the answer could not be read: expected a list".into());
        assert!(kept_line(&[broken], paper, 1, &fp).is_none());
        let mut short = line(&fp);
        short.readings[0].error = Some(format!(
            "{}: the list was cut off at the token limit",
            run::ROWS_MAY_BE_MISSING
        ));
        assert!(kept_line(&[short], paper, 1, &fp).is_some());
        // Another file, another count of readings, or a line from before fingerprints: read again.
        assert!(kept_line(&before, ("a.pdf", "abd"), 1, &fp).is_none());
        assert!(kept_line(&before, paper, 2, &fp).is_none());
        let old = vec![line("")];
        assert!(kept_line(&old, paper, 1, "").is_none());
        // An audit line written before the field existed reads back with an empty fingerprint.
        let mut v = serde_json::to_value(line(&fp)).unwrap();
        v.as_object_mut().unwrap().remove("fingerprint");
        let back: Line = serde_json::from_value(v).unwrap();
        assert!(back.fingerprint.is_empty());
    }

    /// A reading the engine failed for a reason that need not repeat is not saved for reuse; a
    /// paper whose turn cannot be answered (its prompt too long) is, as it would fail again.
    #[test]
    fn a_reading_the_engine_failed_is_not_saved() {
        let paper = Paper {
            doc: crate::folio::source::doc(
                0,
                "a.pdf",
                "",
                crate::folio::Rep::Pdf,
                "Control 4.87, Kelpak 5.42 t/ha.\u{c}".into(),
            ),
            cannot_check: vec![],
            cells: vec![],
            tables_note: None,
            tables: vec![],
            question: "yield".into(),
            charts_note: None,
            rules: None,
        };
        let failed = |e| run::judged(&paper, false, &[], Some(e));
        for e in [
            larch::EngineError::DeviceLost,
            larch::EngineError::Internal(3),
            larch::EngineError::Cancelled,
        ] {
            let x = failed(e);
            assert!(x.rows.is_empty() && x.engine_failed);
            assert!(!worth_saving(std::slice::from_ref(&x)));
            // Paired with a good reading, the paper is still read again.
            let good = run::judged(&paper, false, &[], None);
            assert!(!worth_saving(&[good.clone(), x.clone()]));
            assert!(run::paired(&paper, &good, Some(&x)).engine_failed);
        }
        let too_long = failed(larch::EngineError::PromptTooLong {
            tokens: 9,
            limit: 8,
        });
        assert!(!too_long.engine_failed);
        assert!(worth_saving(&[too_long]));
    }

    /// The same folder and question find the same folder of files; another question does not.
    #[test]
    fn a_run_keeps_its_files_by_folder_and_question() {
        let data = Path::new("/data");
        let a = out_dir(data, Path::new("/papers/Crop trials"), "yield", None);
        let shown = a.display().to_string();
        assert!(
            shown.starts_with("/data/meta-analysis/Crop-trials-"),
            "{shown}"
        );
        let at = |q: &str, r: Option<&Rules>| out_dir(data, Path::new("/papers/Crop trials"), q, r);
        assert_eq!(a, at(" yield ", None));
        assert_ne!(a, at("height", None));
        // Rules read every paper again when they change; none set is as before them.
        let form = Rules::parse("Form: final value").unwrap();
        assert_eq!(a, at("yield", Some(&Rules::default())));
        assert_ne!(a, at("yield", Some(&form)));
        assert_ne!(
            at("yield", Some(&form)),
            at("yield", Some(&Rules::parse("Form: either").unwrap()))
        );
    }

    #[test]
    fn the_summary_names_the_files_and_a_stop() {
        let o = Outcome {
            out: "/papers/meta-analysis".into(),
            papers: 3,
            resumed: 1,
            skipped: vec![("bad.pdf".into(), "no text".into())],
            stopped: true,
            short: vec!["long.pdf".into()],
            markdown: "# Meta-analysis: q\n\n## a.pdf\n".into(),
            head: "Meta-analysis: q\n\n3 papers, 9 rows.".into(),
        };
        let s = summary(&o);
        assert!(
            s.starts_with("Meta-analysis: q\n\n3 papers, 9 rows."),
            "{s}"
        );
        assert!(!s.contains("## a.pdf"), "{s}");
        assert!(
            s.contains("1 of the 3 papers were read by an earlier run"),
            "{s}"
        );
        assert!(s.contains("1 papers could not be read"), "{s}");
        assert!(
            s.contains(
                "Rows may be missing from 1 of the papers, because the token limit cut \
                        their lists: long.pdf."
            ),
            "{s}"
        );
        assert!(s.contains("Ask again to go on"), "{s}");
        assert!(s.contains("/papers/meta-analysis/rows.csv"), "{s}");
        // On a report as report::markdown writes it, the chat gets the pooled line and its
        // interval clustered by paper, not the report's method paragraph in their place.
        let cited = |v: &str| json!({"value": v, "page": 2, "quote": format!("Kelpak {v}")});
        let row: crate::meta_analysis::extract::Row = serde_json::from_value(json!({
            "treatment": "Kelpak", "control": "Control", "outcome": "grain yield",
            "site": null, "year": null, "unit": "t ha-1", "spread_type": "SE",
            "treatment_mean": cited("5.42"), "treatment_spread": cited("0.31"),
            "treatment_n": cited("4"), "control_mean": cited("4.87"),
            "control_spread": cited("0.28"), "control_n": cited("4"),
            "p_value": null, "note": null
        }))
        .unwrap();
        let x = run::Extracted {
            paper: "a.pdf".into(),
            cut: false,
            first: Ok(Vec::new()),
            first_problems: Vec::new(),
            feedback: None,
            rows: vec![row.clone(), row],
            kept_first: Vec::new(),
            problems: vec![Vec::new(), Vec::new()],
            error: None,
            prompt_tokens: 0,
            generated_tokens: 0,
            thinking: 0,
            missing: Vec::new(),
            engine_failed: false,
        };
        // A question of three lines is one line, and the counts, the draft line and the pooled
        // ratio still come (PR 118 review, finding 13: the answer was the question and the files).
        let question = "biostimulant vs untreated control:\nharvested yield\nat the last harvest";
        let real = summary(&Outcome {
            head: report::summary(question, std::slice::from_ref(&x)),
            ..o
        });
        assert!(
            real.starts_with(
                "Meta-analysis: biostimulant vs untreated control: harvested yield at the last \
                 harvest\n\n1 paper, 2 rows"
            ),
            "{real}"
        );
        assert!(real.contains(report::DRAFT), "{real}");
        assert!(real.contains("Pooled ratio 1.1"), "{real}");
        assert!(
            real.contains("one paper, so no interval clustered by paper"),
            "{real}"
        );
        assert!(!real.contains("## a.pdf"), "{real}");
        // A paper whose list the token limit cut, as the run judges it: its report section has the
        // note, and the chat's answer names it; a paper with no such note is not named.
        let cut = run::Extracted {
            paper: "long.pdf".into(),
            error: Some(format!(
                "first reading: {}: the list was cut off at the token limit",
                run::ROWS_MAY_BE_MISSING
            )),
            ..x.clone()
        };
        let done = [x, cut];
        let markdown = report::markdown("q", &done);
        assert!(
            markdown.contains("## long.pdf\n\nNote: first reading: rows may be missing:"),
            "{markdown}"
        );
        let named = summary(&Outcome {
            out: "/papers/meta-analysis".into(),
            papers: 2,
            resumed: 0,
            skipped: Vec::new(),
            stopped: false,
            short: short(&done),
            head: report::summary("q", &done),
            markdown,
        });
        assert!(
            named.contains(
                "Rows may be missing from 1 of the papers, because the token limit cut \
                            their lists: long.pdf."
            ),
            "{named}"
        );
    }

    /// The chat writes the questions into the folder for one yes; a changed line shows them again;
    /// yes runs with the file and saves the answers, which the next review starts from; skip runs
    /// with none; any other message ends the wait.
    #[test]
    fn the_rules_are_asked_once_and_kept() {
        let data = tempfile::tempdir().unwrap();
        let papers = tempfile::tempdir().unwrap();
        let (d, f) = (data.path(), papers.path());
        let Next::Say(text) = ask(d, "chat1", f, "Kelpak vs control: yield") else {
            panic!("asks first")
        };
        assert!(
            text.contains("7. Form: Final value or change from baseline?"),
            "{text}"
        );
        assert!(
            text.contains("default (Larch decides)") && text.contains("**skip**"),
            "{text}"
        );
        let file = fs::read_to_string(f.join(PROTOCOL_FILE)).unwrap();
        assert!(Rules::parse(&file).unwrap().is_empty(), "{file}");
        // A change is written to the file and shown again.
        let Some(Next::Say(text)) = answer(d, "chat1", "Form: final value") else {
            panic!("a change")
        };
        assert!(text.contains("**final value**"), "{text}");
        assert!(
            fs::read_to_string(f.join(PROTOCOL_FILE))
                .unwrap()
                .contains("Form: final value")
        );
        // The scientist edits the file too; yes reads it again.
        let edited = fs::read_to_string(f.join(PROTOCOL_FILE))
            .unwrap()
            .replace("Count: default", "Count: replicates per treatment");
        fs::write(f.join(PROTOCOL_FILE), edited).unwrap();
        let protocol = f.join(PROTOCOL_FILE).display().to_string();
        assert_eq!(
            answer(d, "chat1", "Yes."),
            Some(Next::Run(json!({
                "question": "Kelpak vs control: yield",
                "folder": f.display().to_string(),
                "protocol": protocol,
            })))
        );
        // Nothing waits now.
        assert_eq!(answer(d, "chat1", "yes"), None);
        // The next review, in another folder, starts from the saved answers.
        let other = tempfile::tempdir().unwrap();
        let Next::Say(text) = ask(d, "chat2", other.path(), "q2") else {
            panic!("asks")
        };
        assert!(
            text.contains("your answers from your last review"),
            "{text}"
        );
        let saved =
            Rules::parse(&fs::read_to_string(other.path().join(PROTOCOL_FILE)).unwrap()).unwrap();
        assert_eq!(saved.get("Form"), Some("final value"));
        assert_eq!(saved.get("Count"), Some("replicates per treatment"));
        // Skip runs with no rules.
        let Some(Next::Run(args)) = answer(d, "chat2", "skip") else {
            panic!("skip runs")
        };
        assert_eq!(args["protocol"], "");
        // Another message ends the wait and is the chat's.
        let _ = ask(d, "chat3", other.path(), "q3");
        assert_eq!(answer(d, "chat3", "what does Form mean here?"), None);
        assert_eq!(answer(d, "chat3", "yes"), None);
        // A broken protocol.md is named, and nothing waits.
        fs::write(f.join(PROTOCOL_FILE), "Form: finl value\n").unwrap();
        let Next::Say(text) = ask(d, "chat4", f, "q") else {
            panic!()
        };
        assert!(
            text.contains("line 1") && text.contains("cannot be read"),
            "{text}"
        );
        assert_eq!(answer(d, "chat4", "yes"), None);
    }

    /// The chat's rules are in the fingerprint as the prompt gives them: a changed rule reads the
    /// papers again; none, or only "Spread" (code only), reads them as with no rules.
    #[test]
    fn the_rules_are_in_the_fingerprint() {
        let r = Review::default();
        let m = ("m18", "Q4_K_M", 1, 32_768);
        let data = tempfile::tempdir().unwrap();
        let none = r.fingerprint(m, None, data.path());
        assert_eq!(none, r.fingerprint(m, Some(&Rules::default()), data.path()));
        assert_eq!(
            none,
            r.fingerprint(m, Some(&Rules::parse("Spread: yes").unwrap()), data.path())
        );
        let form = r.fingerprint(
            m,
            Some(&Rules::parse("Form: final value").unwrap()),
            data.path(),
        );
        assert_ne!(none, form);
        assert_ne!(
            form,
            r.fingerprint(m, Some(&Rules::parse("Form: either").unwrap()), data.path())
        );
    }
}
