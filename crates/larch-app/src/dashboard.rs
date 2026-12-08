//! The money dashboard's core: the folders and mail files it reads, the background refresh that
//! reads them into larch-agent's ledger store (`<data>/dashboard`), and what the page asks of it.
//!
//! The sources the user added are kept in `<data>/dashboard/added.json`, beside the store's
//! `entries.jsonl` and `sources.json`, whose `sources.json` records each document read, not the
//! folders. A refresh lists each source's documents, skips those whose text's SHA-256 is unchanged
//! since it was stored, and reads the rest with larch-agent's extractor on the loaded model, as
//! background work on the seats every model caller shares, so a chat still gets one. It stores
//! what it read a batch at a time, so a cancel or a crash loses at most the batch under way.
//! Each refresh leaves one timing record in `<data>/dashboard/runs.jsonl`.
//!
//! What the documents say is untrusted data: the extractor's workers get no tools, and Rust keeps
//! a number only where it finds it on the line the model cited (`ledger::extract`).

use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use chrono::{Local, NaiveDate, Utc};
use larch::{GenParams, Larch, api::Class};
use larch_agent::{
    config,
    ledger::{
        EntryId, Extract, Origin, Source, Summary,
        extract::{self, Document, Extracted, OnWorkers},
        mail::{self, MailError},
        store::{self, Read, Seen, Store},
    },
    parse::family_for,
    runtime::inference::SeatAdmission,
    skills::ask_docs,
    tool::ToolCtx,
    workers::Workers,
};
use serde::Serialize;

use crate::{
    App, Event, Inner,
    contract::{
        DashboardProblem, DashboardProgress, DashboardRefresh, DashboardSource, DashboardSourceKind,
    },
    lock,
    mcp::write_private,
};

/// The sources the user added, in the store's folder: a JSON list of [`DashboardSource`].
pub const ADDED: &str = "added.json";

/// The refreshes' timing records in the store's folder, one JSON object a line ([`RunRecord`]).
pub const RUNS: &str = "runs.jsonl";

/// Documents read and stored together: their chunks go to the workers in one call, and a cancel
/// loses at most one batch's reading.
// ponytail: a batch waits for its slowest document; make it smaller if a cancel takes too long,
// larger if the workers' groups run short of prompts on a fast GPU
const BATCH: usize = 16;

/// Message errors of one mail file named in its stored reason; the rest are counted.
const ERRORS_SHOWN: usize = 5;

/// The answer to a second `dashboard_refresh` while one runs.
const RUNNING: &str = "The dashboard is already refreshing.";

/// The dashboard's refresh job, which at most one runs of, and the lock the sources' list is
/// edited under: a job is running while the job thread still holds its [`Job`].
#[derive(Default)]
pub(crate) struct Slot(Mutex<Option<Weak<Job>>>);

/// One refresh, which its thread alone holds strongly, until it let go of the engine.
#[derive(Default)]
struct Job {
    /// Set by `dashboard_cancel` or a model change: the job ends after its batch under way, and
    /// the workers' requests are cancelled at once.
    stop: AtomicBool,
}

impl Slot {
    /// Stops the running refresh, if one runs, and waits up to `limit` for it to end, and so to
    /// let go of its engine; false when it still runs.
    pub(crate) fn stop(&self, limit: Duration) -> bool {
        let Some(job) = lock(&self.0).clone() else {
            return true;
        };
        if let Some(running) = job.upgrade() {
            running.stop.store(true, Ordering::Relaxed);
        }
        let end = Instant::now() + limit;
        while job.strong_count() > 0 {
            if Instant::now() >= end {
                return false;
            }
            thread::sleep(Duration::from_millis(10));
        }
        true
    }
}

/// Whether the job in `slot` still runs.
fn running(slot: &Option<Weak<Job>>) -> bool {
    slot.as_ref().is_some_and(|job| job.strong_count() > 0)
}

/// What reads the documents: the loaded model's workers, or a test's scripted extractor.
enum Reader {
    /// The extractor's workers (`OnWorkers`) on the loaded engine.
    Model {
        /// The engine, a clone the job holds until it ends.
        larch: Larch,
        /// How many run at once.
        workers: Workers,
        /// The workers' request: background, held to the extractor's grammar. Boxed, as it is
        /// most of the reader's size.
        params: Box<GenParams>,
        /// The model's file name without `.gguf`: its alias in bench/models.toml where the file
        /// is kept under it.
        model: String,
    },
    /// A test's extractor, which needs no model.
    Scripted(Box<dyn Extract + Send>),
}

impl Reader {
    /// The entries `docs` show, counting the prompts in `run`.
    fn read(&self, docs: &[Document], stop: &AtomicBool, run: &mut Run) -> Extracted {
        let on;
        let inner: &dyn Extract = match self {
            Reader::Model {
                larch,
                workers,
                params,
                ..
            } => {
                on = OnWorkers {
                    larch,
                    workers: *workers,
                    params: (**params).clone(),
                    stop,
                };
                &on
            }
            Reader::Scripted(extract) => &**extract,
        };
        let counted = Counted {
            inner,
            calls: Cell::new(0),
            chunks: Cell::new(0),
            retries: Cell::new(0),
        };
        let extracted = extract::entries(&counted, docs);
        run.documents += docs.len();
        run.chunks += counted.chunks.get();
        run.retries += counted.retries.get();
        extracted
    }

    /// The model's alias and the workers' requests that ran at once, for the timing record; none
    /// for a scripted extractor.
    fn described(&self) -> (Option<String>, Option<usize>) {
        match self {
            Reader::Model {
                larch,
                workers,
                params,
                model,
            } => {
                let at_once = SeatAdmission::of(larch).group(params.class, workers.at_once());
                (Some(model.clone()), Some(at_once))
            }
            Reader::Scripted(_) => (None, None),
        }
    }
}

/// An extractor that counts what it is asked: `extract::entries` sends every chunk in its first
/// call and the chunks it retries in a second.
struct Counted<'a> {
    inner: &'a dyn Extract,
    calls: Cell<usize>,
    chunks: Cell<usize>,
    retries: Cell<usize>,
}

impl Extract for Counted<'_> {
    fn extract(&self, system: &str, prompts: &[String]) -> Vec<Result<String, String>> {
        let count = match self.calls.get() {
            0 => &self.chunks,
            _ => &self.retries,
        };
        count.set(count.get() + prompts.len());
        self.calls.set(self.calls.get() + 1);
        self.inner.extract(system, prompts)
    }
}

/// What a refresh did so far.
#[derive(Default)]
struct Run {
    /// What its events show.
    progress: DashboardProgress,
    /// Documents sent to the extractor.
    documents: usize,
    /// Chunks sent to the workers, one prompt each.
    chunks: usize,
    /// Chunks sent again after a reply that was no list.
    retries: usize,
    /// Sources it could not go through whole.
    problems: Vec<DashboardProblem>,
}

/// Why a refresh ended before its last source.
enum Ended {
    /// `dashboard_cancel`, or a model change.
    Cancelled,
    /// The store could not be read or written.
    Failed(String),
}

/// One line of `runs.jsonl`: one refresh's timing, which the benchmarks read.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RunRecord {
    /// When it started, RFC 3339 in UTC.
    start: String,
    /// When it ended.
    end: String,
    /// `"done"`, `"cancelled"` or `"failed"`.
    outcome: &'static str,
    /// Sources it went through.
    sources: usize,
    /// Documents sent to the extractor.
    documents: usize,
    /// Documents skipped as unchanged.
    unchanged: usize,
    /// Chunks sent to the workers.
    chunks: usize,
    /// Chunks sent again after a reply that was no list.
    retries: usize,
    /// Entries kept.
    entries: usize,
    /// Entries dropped.
    dropped: usize,
    /// The model's alias; none for a scripted extractor.
    model: Option<String>,
    /// The workers' requests that ran at once; none for a scripted extractor.
    at_once: Option<usize>,
}

/// One document a source holds: its text, or why it has none.
enum Doc {
    /// A text to read.
    Text(Document),
    /// A document found and not read (a scan, a file too large, a mail file's broken messages),
    /// and why: stored as failed, without any model work.
    Unread(Origin, String),
}

impl Doc {
    fn origin(&self) -> &Origin {
        match self {
            Doc::Text(d) => &d.origin,
            Doc::Unread(origin, _) => origin,
        }
    }

    /// The SHA-256 of its text, lower-case hex: an unread document's is the empty text's, as it
    /// has none (a failed record is read again at every refresh whatever its hash).
    fn sha256(&self) -> String {
        let text = match self {
            Doc::Text(d) => d.text.as_bytes(),
            Doc::Unread(..) => b"",
        };
        larch::bench::hex(&larch::bench::sha256(text))
    }
}

/// The store's folder.
fn dir(data: &Path) -> PathBuf {
    data.join(store::DIR)
}

/// Makes `dir` and the folders above it that are missing, readable by the user alone.
fn private_dir(dir: &Path) -> Result<(), String> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
        .create(dir)
        .map_err(|e| format!("cannot create {}: {e}", dir.display()))
}

/// The sources the user added, none before the first; a file that does not read is an error, and
/// stays as it is.
fn read_added(data: &Path) -> Result<Vec<DashboardSource>, String> {
    let file = dir(data).join(ADDED);
    match fs::read(&file) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|e| format!("{} does not read: {e}", file.display())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("cannot read {}: {e}", file.display())),
    }
}

/// Saves `list` as the sources the user added.
fn save_added(data: &Path, list: &[DashboardSource]) -> Result<(), String> {
    let dir = dir(data);
    private_dir(&dir)?;
    let json = serde_json::to_vec_pretty(list).map_err(|e| e.to_string())?;
    write_private(&dir.join(ADDED), &json)
}

/// Appends `record` to `runs.jsonl`, readable by the user alone, synced.
fn save_run(data: &Path, record: &RunRecord) -> Result<(), String> {
    let dir = dir(data);
    private_dir(&dir)?;
    let file = dir.join(RUNS);
    let mut line = serde_json::to_vec(record).map_err(|e| e.to_string())?;
    line.push(b'\n');
    let mut opts = fs::OpenOptions::new();
    opts.append(true).create(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    (opts.open(&file))
        .and_then(|mut f| {
            f.write_all(&line)?;
            f.sync_data()
        })
        .map_err(|e| format!("cannot write {}: {e}", file.display()))
}

/// A source's id: the first 16 hex digits of the SHA-256 of its kind and real path.
fn source_id(kind: DashboardSourceKind, path: &Path) -> String {
    let kind = match kind {
        DashboardSourceKind::Folder => "folder",
        DashboardSourceKind::Mail => "mail",
    };
    let key = format!("{kind}:{}", path.to_string_lossy());
    larch::bench::hex(&larch::bench::sha256(key.as_bytes()))[..16].to_owned()
}

/// Whether `origin` is one of `source`'s documents: a file under a folder that is no mail file,
/// or a mail file's message or the file itself (where its broken messages are stored).
fn owns(source: &DashboardSource, origin: &Origin) -> bool {
    let root = Path::new(&source.path);
    match (source.kind, origin) {
        (DashboardSourceKind::Folder, Origin::File { path }) => {
            path.starts_with(root) && !mail::is_mail(path)
        }
        (DashboardSourceKind::Mail, Origin::File { path }) => path == root,
        (DashboardSourceKind::Mail, Origin::Mail { file, .. }) => file == root,
        _ => false,
    }
}

/// The store's records a refresh keeps as they are: those of a source in `sources`, and every
/// connected app's item, which no source here reads. With `listed`, a source and the documents
/// it holds now, its records of documents no longer there are left out, so they go.
fn kept(
    store: &Store,
    sources: &[DashboardSource],
    listed: Option<(&DashboardSource, &HashSet<Origin>)>,
) -> Vec<Seen> {
    (store.sources().iter())
        .map(|r| &r.origin)
        .filter(|o| match (o, listed) {
            (Origin::Connection { .. }, _) => true,
            (o, Some((source, now))) if owns(source, o) => now.contains(o),
            (o, _) => sources.iter().any(|s| owns(s, o)),
        })
        .map(|origin| Seen {
            origin: origin.clone(),
            sha256: None,
        })
        .collect()
}

/// `origin`, a file `ask_docs::gather` named relative to `root`, under `root`.
fn under(root: &Path, origin: Origin) -> Origin {
    match origin {
        Origin::File { path } => Origin::File {
            path: root.join(path),
        },
        other => other,
    }
}

/// The ToolCtx that lets ask-docs read `root` alone.
fn ctx(inner: &Inner, root: &Path) -> ToolCtx {
    ToolCtx {
        allowed: vec![root.to_owned()],
        data_dir: inner.data.clone(),
        source: String::new(),
    }
}

impl App {
    /// The folders and mail files the dashboard reads, in the order they were added.
    pub fn dashboard_sources(&self) -> Result<Vec<DashboardSource>, String> {
        let _list = lock(&self.inner.dashboard.0);
        read_added(&self.inner.data)
    }

    /// Adds the folder at `path`, by its real path, after listing it as `attach` does: a folder
    /// that cannot be listed is not added. Its `.pdf`, `.md` and `.txt` files are read at the
    /// next refresh. The sources, the new one last; a folder added before is not added twice.
    pub fn dashboard_add_folder(&self, path: &str) -> Result<Vec<DashboardSource>, String> {
        let real = fs::canonicalize(path).map_err(|e| format!("cannot add {path}: {e}"))?;
        if !real.is_dir() {
            return Err(format!("{path} is not a folder"));
        }
        let at = real.to_string_lossy().into_owned();
        ask_docs::count(&ctx(&self.inner, &real), &at)
            .map_err(|e| format!("cannot add {path}: {e}"))?;
        self.add_source(DashboardSourceKind::Folder, real)
    }

    /// Adds the mail file at `path` (a saved message, `.eml`, or a mailbox, `.mbox`), by its real
    /// path, after opening it: a file that is no mail file or cannot be read is not added. Its
    /// messages are read at the next refresh. The sources, as `dashboard_add_folder`.
    pub fn dashboard_add_mail(&self, path: &str) -> Result<Vec<DashboardSource>, String> {
        let real = fs::canonicalize(path).map_err(|e| format!("cannot add {path}: {e}"))?;
        mail::messages(&real, None).map_err(|e| format!("cannot add {path}: {e}"))?;
        self.add_source(DashboardSourceKind::Mail, real)
    }

    /// Adds `real` as a source of `kind` unless it is one already.
    fn add_source(
        &self,
        kind: DashboardSourceKind,
        real: PathBuf,
    ) -> Result<Vec<DashboardSource>, String> {
        let _list = lock(&self.inner.dashboard.0);
        let data = &self.inner.data;
        let mut list = read_added(data)?;
        let id = source_id(kind, &real);
        if !list.iter().any(|s| s.id == id) {
            list.push(DashboardSource {
                id,
                kind,
                path: real.to_string_lossy().into_owned(),
            });
            save_added(data, &list)?;
        }
        Ok(list)
    }

    /// Takes the source `id` off the dashboard, and its entries out of the store at once; its
    /// files stay. Refused while a refresh runs, which reads the sources it started with. The
    /// sources left.
    pub fn dashboard_remove_source(&self, id: &str) -> Result<Vec<DashboardSource>, String> {
        let slot = lock(&self.inner.dashboard.0);
        if running(&slot) {
            return Err(
                "The dashboard is refreshing: stop the refresh or wait for it to end first.".into(),
            );
        }
        let data = &self.inner.data;
        let mut list = read_added(data)?;
        let at = (list.iter().position(|s| s.id == id))
            .ok_or_else(|| format!("No dashboard source has the id {id}."))?;
        list.remove(at);
        // The entries go first: after a crash between the two writes, the source stays listed
        // and its documents are read again at the next refresh, rather than its entries showing.
        let mut store = Store::open(data).map_err(|e| e.to_string())?;
        let seen = kept(&store, &list, None);
        (store.refresh(&seen, Utc::now(), |_| Vec::new())).map_err(|e| e.to_string())?;
        save_added(data, &list)?;
        Ok(list)
    }

    /// Starts reading the sources into the store on a thread of its own, on the loaded model:
    /// its progress and end arrive as `dashboard:refresh` events. Its workers' requests are
    /// background work on the seats the engine's callers share, one fewer than the engine fits,
    /// so a chat sent meanwhile starts at once. Refused while one runs, with no model loaded, or
    /// while one loads.
    pub fn dashboard_refresh(&self) -> Result<(), String> {
        let reader = {
            let st = self.inner.ready()?;
            let m = st.model.as_ref().ok_or_else(|| st.no_model().to_owned())?;
            let data = &self.inner.data;
            let config = config::load(data).map_err(|e| e.to_string())?;
            let family = family_for(&m.arch, config.tool_format.as_deref());
            let params = Box::new(GenParams {
                class: Class::Background,
                ..OnWorkers::params(family, larch_agent::namespace(data))
            });
            let name = (Path::new(&m.path).file_name())
                .map_or_else(String::new, |f| f.to_string_lossy().into_owned());
            Reader::Model {
                larch: m.larch.clone(),
                workers: Workers {
                    max_workers: config.max_workers,
                    prefix_cache: m.prefix_cache,
                },
                params,
                model: name.strip_suffix(".gguf").unwrap_or(&name).to_owned(),
            }
        };
        self.start_refresh(reader)
    }

    /// `dashboard_refresh` with `extract` in place of the model's workers: a test's way to script
    /// the replies. It needs no model.
    #[doc(hidden)]
    pub fn dashboard_refresh_with(
        &self,
        extract: impl Extract + Send + 'static,
    ) -> Result<(), String> {
        self.start_refresh(Reader::Scripted(Box::new(extract)))
    }

    /// Stops the running refresh; `dashboard:refresh` `failed` (cancelled) follows. What it
    /// stored stays.
    pub fn dashboard_cancel(&self) -> Result<(), String> {
        let slot = lock(&self.inner.dashboard.0);
        match slot.as_ref().and_then(Weak::upgrade) {
            Some(job) => {
                job.stop.store(true, Ordering::Relaxed);
                Ok(())
            }
            None => Err("The dashboard is not refreshing.".into()),
        }
    }

    /// The summary of the month `month` is in, as of today, from what the store holds.
    pub fn dashboard_summary(&self, month: NaiveDate) -> Result<Summary, String> {
        let store = Store::open(&self.inner.data).map_err(|e| e.to_string())?;
        Ok(store.summary(month, Local::now().date_naive()))
    }

    /// The line each of `ids` stands on, in their order: what a figure on the page rests on. An id
    /// the store no longer holds (a refresh since the page was drawn) is an error.
    pub fn dashboard_entry_sources(&self, ids: &[EntryId]) -> Result<Vec<Source>, String> {
        let store = Store::open(&self.inner.data).map_err(|e| e.to_string())?;
        let by_id: HashMap<&EntryId, &Source> =
            store.entries().iter().map(|e| (&e.id, &e.source)).collect();
        (ids.iter())
            .map(|id| {
                by_id.get(id).map(|&s| s.clone()).ok_or_else(|| {
                    format!(
                        "The dashboard changed since this figure was shown (no entry {}): show \
                         the month again.",
                        id.as_str()
                    )
                })
            })
            .collect()
    }

    /// Starts the refresh job with `reader`, unless one runs.
    fn start_refresh(&self, reader: Reader) -> Result<(), String> {
        let mut slot = lock(&self.inner.dashboard.0);
        if running(&slot) {
            return Err(RUNNING.into());
        }
        let sources = read_added(&self.inner.data)?;
        let job = Arc::new(Job::default());
        *slot = Some(Arc::downgrade(&job));
        let inner = self.inner.clone();
        let spawned = thread::Builder::new()
            .name("larch-dashboard".into())
            .spawn(move || inner.refresh_job(job, reader, &sources));
        if let Err(e) = spawned {
            *slot = None;
            return Err(format!("The dashboard refresh could not start: {e}"));
        }
        Ok(())
    }
}

impl Inner {
    /// The refresh thread: reads `sources` with `reader`, lets go of the engine, writes the timing
    /// record, says how it ended, and only then lets go of `job`.
    fn refresh_job(&self, job: Arc<Job>, reader: Reader, sources: &[DashboardSource]) {
        let start = Utc::now();
        let mut run = Run::default();
        run.progress.sources_total = sources.len();
        let ended = self.refresh(&job.stop, &reader, sources, &mut run);
        let (model, at_once) = reader.described();
        drop(reader);
        let p = &run.progress;
        let record = RunRecord {
            start: start.to_rfc3339(),
            end: Utc::now().to_rfc3339(),
            outcome: match &ended {
                Ok(()) => "done",
                Err(Ended::Cancelled) => "cancelled",
                Err(Ended::Failed(_)) => "failed",
            },
            sources: p.sources_done,
            documents: run.documents,
            unchanged: p.documents_unchanged,
            chunks: run.chunks,
            retries: run.retries,
            entries: p.kept,
            dropped: p.dropped,
            model,
            at_once,
        };
        let saved = save_run(&self.data, &record);
        let progress = run.progress;
        let event = match ended {
            Ok(()) => {
                let mut problems = run.problems;
                if let Err(e) = saved {
                    problems.push(DashboardProblem {
                        source: String::new(),
                        reason: format!("The refresh's timing record was not kept: {e}"),
                    });
                }
                DashboardRefresh::Done { progress, problems }
            }
            Err(ended) => {
                let (mut message, cancelled) = match ended {
                    Ended::Cancelled => (
                        "Stopped. What the refresh stored before it stopped stays.".to_owned(),
                        true,
                    ),
                    Ended::Failed(e) => (format!("The refresh stopped: {e}"), false),
                };
                if let Err(e) = saved {
                    message.push_str(&format!(" Its timing record was not kept: {e}"));
                }
                DashboardRefresh::Failed {
                    message,
                    cancelled,
                    progress,
                }
            }
        };
        (self.emit)(Event::Dashboard(event));
        drop(job);
    }

    /// Reads every source in turn into the store, after dropping the records of sources no longer
    /// added; a progress event after each batch and each source.
    fn refresh(
        &self,
        stop: &AtomicBool,
        reader: &Reader,
        sources: &[DashboardSource],
        run: &mut Run,
    ) -> Result<(), Ended> {
        let failed = |e: store::StoreError| Ended::Failed(e.to_string());
        let mut store = Store::open(&self.data).map_err(failed)?;
        let seen = kept(&store, sources, None);
        (store.refresh(&seen, Utc::now(), |_| Vec::new())).map_err(failed)?;
        for (i, source) in sources.iter().enumerate() {
            if stop.load(Ordering::Relaxed) {
                return Err(Ended::Cancelled);
            }
            let mut pass = Pass {
                inner: self,
                store: &mut store,
                sources,
                source,
                reader,
                stop,
                run,
                now: HashSet::new(),
                batch: Vec::new(),
                repeated: 0,
            };
            match source.kind {
                DashboardSourceKind::Folder => pass.folder()?,
                DashboardSourceKind::Mail => pass.mail()?,
            }
            run.progress.sources_done = i + 1;
            self.dashboard_progress(run);
        }
        Ok(())
    }

    /// Sends the refresh's progress so far.
    fn dashboard_progress(&self, run: &Run) {
        (self.emit)(Event::Dashboard(DashboardRefresh::Progress(
            run.progress.clone(),
        )));
    }
}

/// One source's pass of a refresh.
struct Pass<'a> {
    inner: &'a Inner,
    store: &'a mut Store,
    /// Every source of the refresh.
    sources: &'a [DashboardSource],
    /// This pass's.
    source: &'a DashboardSource,
    reader: &'a Reader,
    stop: &'a AtomicBool,
    run: &'a mut Run,
    /// The documents the source holds now.
    now: HashSet<Origin>,
    /// New or changed documents not read yet, each with its text's SHA-256.
    batch: Vec<(Doc, String)>,
    /// Documents found twice (a mailbox's messages with one `Message-ID`): only the first is read.
    repeated: usize,
}

impl Pass<'_> {
    /// Reads the folder's documents as ask-docs gathers them. A folder that cannot be listed
    /// keeps what was stored of it.
    fn folder(&mut self) -> Result<(), Ended> {
        let root = PathBuf::from(&self.source.path);
        let ctx = ctx(self.inner, &root);
        let g = match ask_docs::gather_in(&ctx, Some(&self.source.path), self.stop) {
            Ok(g) => g,
            Err(e) => {
                self.problem(format!("The folder could not be read: {e}"));
                return Ok(());
            }
        };
        if self.stop.load(Ordering::Relaxed) {
            return Err(Ended::Cancelled);
        }
        let mut whole = true;
        if g.stopped {
            whole = false;
            self.problem(
                "The folder holds more files than are looked at: those past them were not read."
                    .into(),
            );
        }
        if !g.unlisted.is_empty() {
            whole = false;
            let n = g.unlisted.len();
            self.problem(format!(
                "{n} of its subfolders could not be listed: what was stored of them stays."
            ));
        }
        let (texts, unread) = extract::documents(g);
        for mut d in texts {
            d.origin = under(&root, d.origin);
            self.see(Doc::Text(d))?;
        }
        for u in unread {
            self.see(Doc::Unread(under(&root, u.origin), u.reason))?;
        }
        self.finish(whole)
    }

    /// Reads the mail file's messages one by one. Its broken messages are stored together as one
    /// failed document, the file itself; a file that cannot be opened keeps what was stored of
    /// it, and so does one whose reading ended before its last message.
    fn mail(&mut self) -> Result<(), Ended> {
        let file = PathBuf::from(&self.source.path);
        let messages = match mail::messages(&file, None) {
            Ok(m) => m,
            Err(e) => {
                self.problem(format!("The mail file could not be read: {e}"));
                return Ok(());
            }
        };
        let (mut errors, mut broken, mut whole) = (Vec::new(), 0, true);
        for message in messages {
            if self.stop.load(Ordering::Relaxed) {
                return Err(Ended::Cancelled);
            }
            match message {
                Ok(m) => self.see(Doc::Text(Document::new(m.origin, m.text)))?,
                Err(e) => {
                    // These end the reading: the messages after them were not seen.
                    if matches!(
                        e,
                        MailError::Io(_)
                            | MailError::FileTooLarge { .. }
                            | MailError::TooManyMessages { .. }
                    ) {
                        whole = false;
                        self.problem(format!("The mail file was not read to its end: {e}"));
                    }
                    broken += 1;
                    if errors.len() < ERRORS_SHOWN {
                        errors.push(e.to_string());
                    }
                }
            }
        }
        if broken > 0 {
            let more = broken - errors.len();
            let mut reason = errors.join("; ");
            if more > 0 {
                reason.push_str(&format!("; and {more} more"));
            }
            self.see(Doc::Unread(Origin::File { path: file }, reason))?;
        }
        self.finish(whole)
    }

    /// Notes that this source was not gone through whole, and why.
    fn problem(&mut self, reason: String) {
        self.run.problems.push(DashboardProblem {
            source: self.source.id.clone(),
            reason,
        });
    }

    /// Takes one of the source's documents: unchanged since it was stored, it is counted; else it
    /// joins the batch, which is read once full.
    fn see(&mut self, doc: Doc) -> Result<(), Ended> {
        if !self.now.insert(doc.origin().clone()) {
            self.repeated += 1;
            return Ok(());
        }
        let sha256 = doc.sha256();
        let seen = [Seen {
            origin: doc.origin().clone(),
            sha256: Some(sha256.clone()),
        }];
        if self.store.stale(&seen).is_empty() {
            self.run.progress.documents_unchanged += 1;
            return Ok(());
        }
        self.batch.push((doc, sha256));
        match self.batch.len() >= BATCH {
            true => self.flush(),
            false => Ok(()),
        }
    }

    /// Reads the batch and stores what it gave as one write, every other record kept. Nothing is
    /// stored of a batch a stop ended.
    fn flush(&mut self) -> Result<(), Ended> {
        if self.batch.is_empty() {
            return Ok(());
        }
        if self.stop.load(Ordering::Relaxed) {
            return Err(Ended::Cancelled);
        }
        let batch = std::mem::take(&mut self.batch);
        let mut results: HashMap<Origin, Result<Read, String>> = HashMap::new();
        let mut texts = Vec::new();
        let mut seen = Vec::with_capacity(batch.len());
        for (doc, sha256) in batch {
            seen.push(Seen {
                origin: doc.origin().clone(),
                sha256: Some(sha256),
            });
            match doc {
                Doc::Text(d) => {
                    results.insert(d.origin.clone(), Ok(Read::default()));
                    texts.push(d);
                }
                Doc::Unread(origin, reason) => {
                    results.insert(origin, Err(reason));
                }
            }
        }
        if !texts.is_empty() {
            let extracted = self.reader.read(&texts, self.stop, self.run);
            for e in extracted.entries {
                if let Some(Ok(read)) = results.get_mut(&e.source.origin) {
                    read.entries.push(e);
                }
            }
            for d in extracted.coverage.dropped {
                if let Some(Ok(read)) = results.get_mut(&d.origin) {
                    read.dropped.push(d);
                }
            }
            // A document with a chunk not read is stored as failed, with why, and read again at
            // the next refresh: none of it passes for the whole.
            let mut unread: HashMap<Origin, Vec<String>> = HashMap::new();
            for u in extracted.coverage.failed {
                unread.entry(u.origin).or_default().push(u.reason);
            }
            for (origin, reasons) in unread {
                results.insert(origin, Err(reasons.join("; ")));
            }
        }
        if self.stop.load(Ordering::Relaxed) {
            return Err(Ended::Cancelled);
        }
        let in_batch: HashSet<&Origin> = seen.iter().map(|s| &s.origin).collect();
        let others: Vec<Seen> = (kept(self.store, self.sources, None).into_iter())
            .filter(|s| !in_batch.contains(&s.origin))
            .collect();
        seen.extend(others);
        let progress = &mut self.run.progress;
        for read in results.values().flatten() {
            progress.kept += read.entries.len();
            progress.dropped += read.dropped.len();
        }
        let done = (self.store.refresh(&seen, Utc::now(), |stale| {
            (stale.iter())
                .map(|(origin, _)| {
                    (results.remove(origin))
                        .unwrap_or_else(|| Err("it was not in the batch read".into()))
                })
                .collect()
        }))
        .map_err(|e| Ended::Failed(e.to_string()))?;
        progress.documents_read += done.read;
        progress.documents_failed += done.failed;
        self.inner.dashboard_progress(self.run);
        Ok(())
    }

    /// Reads what is left of the batch, then, when the source was gone through `whole`, drops the
    /// records of its documents no longer there.
    fn finish(&mut self, whole: bool) -> Result<(), Ended> {
        self.flush()?;
        if self.repeated > 0 {
            let n = self.repeated;
            self.problem(format!(
                "{n} documents were found twice (messages with one Message-ID): only the first of \
                 each was read."
            ));
        }
        if !whole {
            return Ok(());
        }
        let seen = kept(self.store, self.sources, Some((self.source, &self.now)));
        (self.store.refresh(&seen, Utc::now(), |_| Vec::new()))
            .map(drop)
            .map_err(|e| Ended::Failed(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stop_stops_the_job_and_waits_for_it_to_let_go() {
        let slot = Slot::default();
        assert!(slot.stop(Duration::from_millis(30)), "none runs");
        let job = Arc::new(Job::default());
        *lock(&slot.0) = Some(Arc::downgrade(&job));
        assert!(
            !slot.stop(Duration::from_millis(30)),
            "it still holds its job"
        );
        assert!(job.stop.load(Ordering::Relaxed));
        drop(job);
        assert!(slot.stop(Duration::from_millis(30)));
    }

    #[test]
    fn a_folder_owns_its_files_but_not_mail_and_a_mail_file_its_messages() {
        let source = |kind, path: &str| DashboardSource {
            id: String::new(),
            kind,
            path: path.into(),
        };
        let folder = source(DashboardSourceKind::Folder, "/d/bills");
        let mail = source(DashboardSourceKind::Mail, "/d/bills/inbox.mbox");
        let file = |p: &str| Origin::File { path: p.into() };
        assert!(owns(&folder, &file("/d/bills/2026/fiber.txt")));
        assert!(!owns(&folder, &file("/d/billsextra/fiber.txt")));
        assert!(!owns(&folder, &file("/d/bills/inbox.mbox")));
        assert!(owns(&mail, &file("/d/bills/inbox.mbox")));
        let message = Origin::Mail {
            file: "/d/bills/inbox.mbox".into(),
            message_id: "<a@example.invalid>".into(),
        };
        assert!(owns(&mail, &message) && !owns(&folder, &message));
        let item = Origin::Connection {
            server_id: "s".into(),
            item_id: "i".into(),
        };
        assert!(!owns(&folder, &item) && !owns(&mail, &item));
    }
}
