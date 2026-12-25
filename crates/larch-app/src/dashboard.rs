//! The money dashboard's core: the folders, mail files and connected apps it reads, the
//! background refresh that reads them into larch-agent's ledger store (`<data>/dashboard`), and
//! what the page asks of it.
//!
//! The sources the user added are kept in `<data>/dashboard/added.json`, beside the store's
//! `entries.jsonl` and `sources.json`, whose `sources.json` records each document read, not the
//! folders. A refresh lists each source's documents, skips those whose text's SHA-256 is unchanged
//! since it was stored, and reads the rest with larch-agent's extractor on the loaded model, as
//! background work on the seats every model caller shares, so a chat still gets one. It stores
//! what it read a batch at a time, so a cancel or a crash loses at most the batch under way.
//! Each refresh leaves one timing record in `<data>/dashboard/runs.jsonl`.
//!
//! A connected app is an MCP server the user turned on, connected and trusted in tasks. A refresh
//! calls its list tool, then its read tool once per item, both tools the server labels read-only,
//! each call one line in the audit log as a chat's read is; the item's text is read here, as a
//! file's is.
//!
//! What the documents say is untrusted data: the extractor's workers get no tools, and Rust keeps
//! a number only where it finds it on the line the model cited (`ledger::extract`).

use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    fs,
    io::{self, Write},
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, PoisonError, RwLock, TryLockError, Weak,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use chrono::{Days, Local, NaiveDate, Utc};
use larch::{GenParams, Larch, api::Class};
use larch_agent::{
    audit::{Audit, AuditEvent},
    config,
    ledger::{
        EntryId, Extract, Origin, Source, Summary,
        extract::{self, Document, Extracted, OnWorkers},
        mail::{self, MailError},
        store::{self, Read, Refreshed, Seen, Store, StoreError},
    },
    mcp::client::tool_name,
    parse::family_for,
    skills::ask_docs::{self, MAX_FILE_BYTES, MAX_FILES, MAX_PDFS},
    tool::{self, Permission, Tool, ToolCtx, ToolError, plain},
    workers::Workers,
};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    App, Event, Inner,
    contract::{
        DashboardConnection, DashboardProblem, DashboardProgress, DashboardRefresh,
        DashboardSource, DashboardSourceKind,
    },
    lock,
    mcp::write_private,
};

/// The sources the user added, in the store's folder: a JSON list of [`DashboardSource`].
pub const ADDED: &str = "added.json";

/// The refreshes' timing records in the store's folder, one JSON object a line ([`RunRecord`]).
pub const RUNS: &str = "runs.jsonl";

/// Where each folder's next refresh starts reading, in the store's folder: a JSON object of source
/// ids, each the first file (relative to the folder) its last refresh left past `MAX_FILES`.
pub const RESUME: &str = "resume.json";

/// Documents read and stored together: their chunks go to the workers in one call, and a cancel
/// loses at most one batch's reading.
// ponytail: a batch waits for its slowest document; make it smaller if a cancel takes too long,
// larger if the workers' groups run short of prompts on a fast GPU
const BATCH: usize = 16;

/// Message errors of one mail file named in its stored reason; the rest are counted.
const ERRORS_SHOWN: usize = 5;

/// The answer to a second `dashboard_refresh` while one runs.
const RUNNING: &str = "The dashboard is already refreshing.";

/// The items a connected app's list call is asked for, and the most a refresh reads of one
/// connection: a list that gives more has the rest left for a later refresh.
// ponytail: 50 is Notion's largest search page; raise it with paging once a list holds more of a
// window's receipts than one page does
pub const CONNECTION_ITEMS: usize = 50;

/// The longest item id kept: an id is the server's own, stored in the item's origin.
const ITEM_ID_BYTES: usize = 256;

/// A connected app the dashboard reads: its MCP Registry entry, its two read tools as the server
/// names them, and what the list call asks for.
struct Plan {
    /// Its registry name (`McpServer::source`), as the tools page's preset installs it.
    registry: &'static str,
    /// The tool that lists items.
    list: &'static str,
    /// The list call's arguments.
    list_args: fn() -> Value,
    /// Where in them each refresh puts the window's first day (`DashboardConnection::since`).
    since: Option<&'static str>,
    /// The window's length in days.
    since_days: u32,
    /// The tool that reads one item.
    read: &'static str,
    /// Its argument that names the item.
    read_arg: &'static str,
    /// Words one of which a listed item's title must hold to be read (`DashboardConnection::titled`).
    titled: &'static [&'static str],
}

/// The apps whose items the dashboard reads: the tools page's presets that list and read items.
/// Notion's server does not label `notion-search` read-only, so the dashboard lists the user's
/// private pages (`notion-list-pages`, which it does) and reads those titled as money documents.
// shortcut: top-level private pages only, not their subpages or a teamspace's; follow a
// listed page's subpages once a receipts page with child pages is the common case
const PLANS: &[Plan] = &[Plan {
    registry: "com.notion/mcp",
    list: "notion-list-pages",
    list_args: || json!({"source": "private", "limit": CONNECTION_ITEMS}),
    since: None,
    since_days: 0,
    read: "notion-fetch",
    read_arg: "id",
    titled: &[
        "receipt",
        "receipts",
        "invoice",
        "invoices",
        "bill",
        "bills",
        "statement",
        "statements",
        "subscription",
        "subscriptions",
    ],
}];

/// A connected app's MCP server as a dashboard source sees it ([`ConnectedServers`]).
pub struct ConnectedServer {
    /// The name its card shows.
    pub name: String,
    /// The registry name it was installed from (`McpServer::source`).
    pub registry: String,
    /// Its install (`McpServer::install`).
    pub install: String,
    /// The user turned it on.
    pub enabled: bool,
    /// It is connected now.
    pub connected: bool,
    /// The user trusts its read-only labels in tasks.
    pub trusted: bool,
    /// Its tools, named `<server id>__<tool>`.
    pub tools: Vec<Arc<dyn Tool>>,
}

/// The servers by id: the app's MCP servers (`mcp::Hub::dashboard_servers`), or a test's
/// scripted ones. An error says no server has the id.
pub type ConnectedServers = Arc<dyn Fn(&str) -> Result<ConnectedServer, String> + Send + Sync>;

/// `server`'s tool `name`, if a dashboard source may call it unattended: the server is on,
/// connected and trusted, and labels the tool read-only.
fn read_tool(id: &str, server: &ConnectedServer, name: &str) -> Result<Arc<dyn Tool>, String> {
    let who = &server.name;
    if !server.enabled {
        return Err(format!("{who} is turned off: turn it on first."));
    }
    if !server.connected {
        return Err(format!("{who} is not connected: connect it first."));
    }
    if !server.trusted {
        return Err(format!(
            "{who} is not trusted in tasks, so the dashboard does not call its tools unattended: \
             trust it on its card first."
        ));
    }
    let full = tool_name(id, name);
    let tool = (server.tools.iter())
        .find(|t| t.spec().name == full)
        .ok_or_else(|| format!("{who} has no tool {name}."))?;
    if tool.spec().permission != Permission::Read {
        return Err(format!(
            "{who} does not label its tool {name} read-only, so the dashboard does not call it."
        ));
    }
    Ok(tool.clone())
}

/// A list call's items, in its order, and whether it says more follow.
type Listed = (Vec<(String, Option<String>)>, bool);

/// The items a list call's result names, in its order, each its id and its title, none when the
/// item gives no title: the `id` of each object in its `results`, or in the list it is, else its
/// `url`, which Notion's fetch takes in place of an id (`notion-list-pages` gives no id). And
/// whether the result says more items follow, as a page of Notion's API or of an MCP list does:
/// a `has_more` that is true, or a next cursor.
fn items(result: &str) -> Result<Listed, String> {
    let v: Value = serde_json::from_str(result)
        .map_err(|_| "its result is not the JSON list of items it should be".to_string())?;
    let list = (v.get("results").unwrap_or(&v).as_array())
        .ok_or_else(|| "its result holds no list of items".to_string())?;
    let cursor = [
        "next_cursor",
        "nextCursor",
        "next_page_token",
        "nextPageToken",
    ]
    .iter()
    .any(|k| v.get(k).is_some_and(|c| !c.is_null() && *c != json!("")));
    let more = cursor || [v.get("has_more"), v.get("hasMore")].contains(&Some(&json!(true)));
    let listed = (list.iter())
        .map(|item| {
            let id = (item["id"].as_str().or(item["url"].as_str()))
                .filter(|id| !id.is_empty() && id.len() <= ITEM_ID_BYTES)
                .ok_or_else(|| "an item in its result has no id this reads".to_string())?;
            Ok((id.to_owned(), item["title"].as_str().map(str::to_owned)))
        })
        .collect::<Result<_, String>>()?;
    Ok((listed, more))
}

/// Whether `title` holds one of `words` as a whole word, case aside; any title does when there
/// are none.
fn titled(title: &str, words: &[String]) -> bool {
    words.is_empty()
        || (title.split(|c: char| !c.is_alphanumeric()))
            .any(|w| words.iter().any(|t| w.eq_ignore_ascii_case(t)))
}

/// An item's text as the read call gave it: the `text` of a JSON object that has one, as
/// Notion's fetch answers (its page's lines, in Markdown, Markdown's escapes undone and its line
/// breaks made lines), else the result itself.
fn item_text(result: String) -> String {
    match serde_json::from_str::<Value>(&result) {
        Ok(Value::Object(mut o)) => match o.remove("text") {
            Some(Value::String(text)) => unescaped(&text),
            _ => result,
        },
        _ => result,
    }
}

/// `markdown` with each backslash escape (a backslash before ASCII punctuation) undone and each
/// `<br>` tag a line break: Notion writes a page's "$2,450.00" as "\$2,450.00", which is no sum,
/// and a quote the user would not recognise, and lines pasted into one block as one line joined by
/// `<br />`, which the line check drops as a line of many sums.
fn unescaped(markdown: &str) -> String {
    let mut out = String::with_capacity(markdown.len());
    let mut rest = markdown;
    while let Some(c) = rest.chars().next() {
        if let Some(tag) = ["<br>", "<br/>", "<br />"]
            .iter()
            .find(|t| rest.starts_with(**t))
        {
            out.push('\n');
            rest = &rest[tag.len()..];
            continue;
        }
        rest = &rest[c.len_utf8()..];
        match rest.chars().next() {
            Some(next) if c == '\\' && next.is_ascii_punctuation() => {
                out.push(next);
                rest = &rest[1..];
            }
            _ => out.push(c),
        }
    }
    out
}

/// A tool that keeps its whole result, which `tool::run` cuts at the tool's result cap, and
/// gives up its call once its job stops (`Tool::call_or_stop`).
struct Whole {
    tool: Arc<dyn Tool>,
    result: Mutex<Option<String>>,
    job: Arc<Job>,
}

impl Tool for Whole {
    fn spec(&self) -> tool::ToolSpec {
        self.tool.spec()
    }

    fn call(&self, args: &Value, ctx: &ToolCtx) -> Result<String, ToolError> {
        let text = self.tool.call_or_stop(args, ctx, &self.job.stop)?;
        *lock(&self.result) = Some(text.clone());
        Ok(text)
    }
}

/// The dashboard's refresh job, which at most one runs of, the lock the sources' list is edited
/// under, and the connected apps' calls under way.
#[derive(Default)]
pub(crate) struct Slot {
    /// The job, running while its thread still holds its [`Job`].
    job: Mutex<Option<Weak<Job>>>,
    /// A token for each connected app, by server id, that a call's thread holds while the call
    /// runs: one call to an app at a time, whichever refresh made it (`Pass::call`).
    calls: Mutex<HashMap<String, Arc<()>>>,
    /// Held to write the store's two files and to read them: a page read between the two renames
    /// would find entries that disagree with their records, and hide them.
    files: RwLock<()>,
}

/// One refresh, which its thread holds until it ends.
#[derive(Default)]
struct Job {
    /// Set by `dashboard_cancel` or a model change: the job ends at its next look, and the
    /// workers' requests and a connected app's call are cancelled at once.
    stop: AtomicBool,
    /// The engine, for a refresh on the model: held only while a batch is extracted
    /// (`Reader::read`), so reading a source (a folder, a mail file, a connected app's call) never
    /// holds it, and taken away by a stop (`Slot::stop`) or at the job's end.
    engine: RwLock<Option<Larch>>,
}

impl Slot {
    /// The store as the last whole write left it.
    fn read(&self, data: &Path) -> Result<Store, String> {
        let _files = self.files.read().unwrap_or_else(PoisonError::into_inner);
        Store::open(data).map_err(|e| e.to_string())
    }

    /// `store.refresh` as of now, with no page reading the store meanwhile.
    fn write(
        &self,
        store: &mut Store,
        seen: &[Seen],
        read: impl FnOnce(&[(Origin, String)]) -> Vec<Result<Read, String>>,
    ) -> Result<Refreshed, StoreError> {
        let _files = self.files.write().unwrap_or_else(PoisonError::into_inner);
        store.refresh(seen, Utc::now(), read)
    }

    /// Stops the running refresh, if one runs, and waits up to `limit` for it to let go of its
    /// engine, which a batch under extraction holds until its workers' cancelled requests end;
    /// false when it still holds it. The job may still be reading a source, which ends it at its
    /// next look at `stop`; it never takes the engine again.
    pub(crate) fn stop(&self, limit: Duration) -> bool {
        let Some(job) = lock(&self.job).as_ref().and_then(Weak::upgrade) else {
            return true;
        };
        job.stop.store(true, Ordering::Relaxed);
        let end = Instant::now() + limit;
        loop {
            match job.engine.try_write() {
                Ok(mut engine) => {
                    *engine = None;
                    return true;
                }
                Err(TryLockError::Poisoned(e)) => {
                    *e.into_inner() = None;
                    return true;
                }
                Err(TryLockError::WouldBlock) if Instant::now() >= end => return false,
                Err(TryLockError::WouldBlock) => thread::sleep(Duration::from_millis(10)),
            }
        }
    }
}

/// Whether the job in `slot` still runs.
fn running(slot: &Option<Weak<Job>>) -> bool {
    slot.as_ref().is_some_and(|job| job.strong_count() > 0)
}

/// What reads the documents: the loaded model's workers, or a test's scripted extractor.
enum Reader {
    /// The extractor's workers (`OnWorkers`) on the engine its job holds (`Job::engine`).
    Model {
        /// How many run at once.
        workers: Workers,
        /// The workers' request: background, held to the extractor's grammar. Boxed, as it is
        /// most of the reader's size.
        params: Box<GenParams>,
        /// The model's file name without `.gguf`: its alias in bench/models.toml where the file
        /// is kept under it.
        model: String,
        /// The workers' requests that run at once (`Workers::group`), for the timing record.
        at_once: usize,
    },
    /// A test's extractor, which needs no model.
    Scripted(Box<dyn Extract + Send>),
}

impl Reader {
    /// The entries `docs` show, counting the prompts in `run`; none when a stop took the engine
    /// away (`Slot::stop`). The engine is held while the workers run, and no longer.
    fn read(
        &self,
        docs: &[Document],
        stop: &AtomicBool,
        run: &mut Run,
        engine: &RwLock<Option<Larch>>,
    ) -> Option<Extracted> {
        let held = engine.read().unwrap_or_else(PoisonError::into_inner);
        let on;
        let inner: &dyn Extract = match self {
            Reader::Model {
                workers, params, ..
            } => {
                on = OnWorkers {
                    larch: held.as_ref()?,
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
        Some(extracted)
    }

    /// The model's alias and the workers' requests that ran at once, for the timing record; none
    /// for a scripted extractor.
    fn described(&self) -> (Option<String>, Option<usize>) {
        match self {
            Reader::Model { model, at_once, .. } => (Some(model.clone()), Some(*at_once)),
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
/// stays as it is. A path v0.1.5 kept in Windows' canonical form (`\\?\C:\…`) reads as the plain one
/// a source is added by now, with that one's id.
fn read_added(data: &Path) -> Result<Vec<DashboardSource>, String> {
    let file = dir(data).join(ADDED);
    let mut list: Vec<DashboardSource> = match fs::read(&file) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|e| format!("{} does not read: {e}", file.display()))?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(format!("cannot read {}: {e}", file.display())),
    };
    for s in &mut list {
        let path = plain(PathBuf::from(&s.path));
        if path != Path::new(&s.path) {
            s.path = path.to_string_lossy().into_owned();
            s.id = source_id(s.kind, &s.path);
        }
    }
    Ok(list)
}

/// Where the text of the source `id`'s PDFs is cached: beside the store and not with the texts
/// chats read, so it goes when the source is removed.
fn texts(data: &Path, id: &str) -> PathBuf {
    dir(data).join("text").join(id)
}

/// Saves `list` as the sources the user added.
fn save_added(data: &Path, list: &[DashboardSource]) -> Result<(), String> {
    let dir = dir(data);
    private_dir(&dir)?;
    let json = serde_json::to_vec_pretty(list).map_err(|e| e.to_string())?;
    write_private(&dir.join(ADDED), &json)
}

/// Where each folder's next refresh starts (`RESUME`); none when the file is missing or does not
/// read, which only starts each folder at its first file.
fn read_resume(data: &Path) -> HashMap<String, PathBuf> {
    (fs::read(dir(data).join(RESUME)).ok())
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

/// Saves where each folder's next refresh starts.
fn save_resume(data: &Path, resume: &HashMap<String, PathBuf>) -> Result<(), String> {
    let dir = dir(data);
    private_dir(&dir)?;
    let json = serde_json::to_vec_pretty(resume).map_err(|e| e.to_string())?;
    write_private(&dir.join(RESUME), &json)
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

/// A source's id: the first 16 hex digits of the SHA-256 of its kind and path (a folder's or mail
/// file's real path, a connected app's server id).
fn source_id(kind: DashboardSourceKind, path: &str) -> String {
    let kind = match kind {
        DashboardSourceKind::Folder => "folder",
        DashboardSourceKind::Mail => "mail",
        DashboardSourceKind::Connection => "connection",
    };
    let key = format!("{kind}:{path}");
    larch::bench::hex(&larch::bench::sha256(key.as_bytes()))[..16].to_owned()
}

/// Whether `origin` is one of `source`'s documents: a file under a folder that is no mail file,
/// a mail file's message or the file itself (where its broken messages are stored), or a
/// connected app's item.
fn owns(source: &DashboardSource, origin: &Origin) -> bool {
    let root = Path::new(&source.path);
    match (source.kind, origin) {
        (DashboardSourceKind::Folder, Origin::File { path }) => {
            path.starts_with(root) && !mail::is_mail(path)
        }
        (DashboardSourceKind::Mail, Origin::File { path }) => path == root,
        (DashboardSourceKind::Mail, Origin::Mail { file, .. }) => file == root,
        (DashboardSourceKind::Connection, Origin::Connection { server_id, .. }) => {
            *server_id == source.path
        }
        _ => false,
    }
}

/// The store's records a refresh keeps as they are: those of a source in `sources`. `whole` holds,
/// for each source this refresh went through whole, by its id, the documents it found there: that
/// source no longer keeps the others. One folder may lie in another, so a record stays while any
/// source keeps it.
fn kept(
    store: &Store,
    sources: &[DashboardSource],
    whole: &HashMap<String, HashSet<Origin>>,
) -> Vec<Seen> {
    (store.sources().iter())
        .map(|r| &r.origin)
        .filter(|&o| {
            (sources.iter())
                .any(|s| owns(s, o) && whole.get(&s.id).is_none_or(|found| found.contains(o)))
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
        let _list = lock(&self.inner.dashboard.job);
        read_added(&self.inner.data)
    }

    /// Adds the folder at `path`, by its real path, after listing it as `attach` does: a folder
    /// that cannot be listed is not added. Its `.pdf`, `.md` and `.txt` files are read at the
    /// next refresh. The sources, the new one last; a folder added before is not added twice.
    pub fn dashboard_add_folder(&self, path: &str) -> Result<Vec<DashboardSource>, String> {
        let real = plain(fs::canonicalize(path).map_err(|e| format!("cannot add {path}: {e}"))?);
        if !real.is_dir() {
            return Err(format!("{path} is not a folder"));
        }
        let at = real.to_string_lossy().into_owned();
        ask_docs::count(&ctx(&self.inner, &real), &at)
            .map_err(|e| format!("cannot add {path}: {e}"))?;
        self.add_source(
            DashboardSourceKind::Folder,
            real.to_string_lossy().into(),
            None,
        )
    }

    /// Adds the mail file at `path` (a saved message, `.eml`, or a mailbox, `.mbox`), by its real
    /// path, after opening it: a file that is no mail file or cannot be read is not added. Its
    /// messages are read at the next refresh. The sources, as `dashboard_add_folder`.
    pub fn dashboard_add_mail(&self, path: &str) -> Result<Vec<DashboardSource>, String> {
        let real = plain(fs::canonicalize(path).map_err(|e| format!("cannot add {path}: {e}"))?);
        mail::messages(&real, None).map_err(|e| format!("cannot add {path}: {e}"))?;
        self.add_source(
            DashboardSourceKind::Mail,
            real.to_string_lossy().into(),
            None,
        )
    }

    /// Adds the connected app the MCP server `server_id` is, after checking it as a refresh will:
    /// it is on, connected and trusted in tasks, the dashboard knows which of its tools list and
    /// read items, and the server labels both read-only. Its items are read at the next refresh,
    /// each through those two tools alone. The sources, as `dashboard_add_folder`; an app added
    /// again takes its server's current install.
    pub fn dashboard_add_connection(
        &self,
        server_id: &str,
    ) -> Result<Vec<DashboardSource>, String> {
        self.add_connection(server_id, &self.inner.mcp.dashboard_servers())
    }

    /// `dashboard_add_connection` with `servers` in place of the app's MCP servers: a test's way
    /// to script them.
    #[doc(hidden)]
    pub fn dashboard_add_connection_with(
        &self,
        server_id: &str,
        servers: ConnectedServers,
    ) -> Result<Vec<DashboardSource>, String> {
        self.add_connection(server_id, &servers)
    }

    fn add_connection(
        &self,
        server_id: &str,
        servers: &ConnectedServers,
    ) -> Result<Vec<DashboardSource>, String> {
        let server = servers(server_id)?;
        let plan = (PLANS.iter().find(|p| p.registry == server.registry)).ok_or_else(|| {
            format!(
                "The dashboard does not know which of {}'s tools list and read its items.",
                server.name
            )
        })?;
        read_tool(server_id, &server, plan.list)?;
        read_tool(server_id, &server, plan.read)?;
        let connection = DashboardConnection {
            install: server.install,
            list: plan.list.into(),
            list_args: (plan.list_args)(),
            since: plan.since.map(Into::into),
            since_days: plan.since_days,
            read: plan.read.into(),
            read_arg: plan.read_arg.into(),
            titled: plan.titled.iter().map(|w| (*w).to_owned()).collect(),
        };
        self.add_source(
            DashboardSourceKind::Connection,
            server_id.into(),
            Some(connection),
        )
    }

    /// Adds `path` as a source of `kind` unless it is one already; one that is takes
    /// `connection`.
    fn add_source(
        &self,
        kind: DashboardSourceKind,
        path: String,
        connection: Option<DashboardConnection>,
    ) -> Result<Vec<DashboardSource>, String> {
        let _list = lock(&self.inner.dashboard.job);
        let data = &self.inner.data;
        let mut list = read_added(data)?;
        let source = DashboardSource {
            id: source_id(kind, &path),
            kind,
            path,
            connection,
        };
        match list.iter_mut().find(|s| s.id == source.id) {
            Some(s) if *s == source => return Ok(list),
            Some(s) => *s = source,
            None => list.push(source),
        }
        save_added(data, &list)?;
        Ok(list)
    }

    /// Takes the source `id` off the dashboard, and its entries and its PDFs' cached texts off the
    /// disk at once; its own files stay. Refused while a refresh runs, which reads the sources it started with. The
    /// sources left.
    pub fn dashboard_remove_source(&self, id: &str) -> Result<Vec<DashboardSource>, String> {
        let slot = lock(&self.inner.dashboard.job);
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
        // The entries go first: after a crash between the writes, the source stays listed
        // and its documents are read again at the next refresh, rather than its entries showing.
        let mut store = Store::open(data).map_err(|e| e.to_string())?;
        let seen = kept(&store, &list, &HashMap::new());
        (self
            .inner
            .dashboard
            .write(&mut store, &seen, |_| Vec::new()))
        .map_err(|e| e.to_string())?;
        let texts = texts(data, id);
        if let Err(e) = fs::remove_dir_all(&texts)
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(format!("cannot delete {}: {e}", texts.display()));
        }
        let mut resume = read_resume(data);
        if resume.remove(id).is_some() {
            save_resume(data, &resume)?;
        }
        save_added(data, &list)?;
        Ok(list)
    }

    /// Starts reading the sources into the store on a thread of its own, on the loaded model:
    /// its progress and end arrive as `dashboard:refresh` events. Its workers' requests are
    /// background work on the seats the engine's callers share, one fewer than the engine has, so
    /// a chat sent meanwhile starts at once; on an engine with one seat, a chat goes ahead of the
    /// refresh's next step instead. Refused while one runs, with no model loaded, or while one
    /// loads.
    pub fn dashboard_refresh(&self) -> Result<(), String> {
        // The engine is taken and the job put in its slot under the app's lock, in the order an
        // unload takes them (the app's, then the slot's): an unload comes first and this finds
        // no model, or comes after and finds the job to stop (`Slot::stop`).
        let st = self.inner.ready()?;
        let (reader, engine) = {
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
            let workers = Workers {
                max_workers: config.max_workers,
                prefix_cache: m.prefix_cache,
            };
            let reader = Reader::Model {
                at_once: workers.group(&m.larch, params.class),
                workers,
                params,
                model: name.strip_suffix(".gguf").unwrap_or(&name).to_owned(),
            };
            (reader, m.larch.clone())
        };
        let servers = self.inner.mcp.dashboard_servers();
        let started = self.start_refresh(reader, servers, Some(engine));
        drop(st);
        started
    }

    /// `dashboard_refresh` with `extract` in place of the model's workers: a test's way to script
    /// the replies. It needs no model.
    #[doc(hidden)]
    pub fn dashboard_refresh_with(
        &self,
        extract: impl Extract + Send + 'static,
    ) -> Result<(), String> {
        let servers = self.inner.mcp.dashboard_servers();
        self.start_refresh(Reader::Scripted(Box::new(extract)), servers, None)
    }

    /// `dashboard_refresh_with` with `servers` in place of the app's MCP servers.
    #[doc(hidden)]
    pub fn dashboard_refresh_with_servers(
        &self,
        extract: impl Extract + Send + 'static,
        servers: ConnectedServers,
    ) -> Result<(), String> {
        self.start_refresh(Reader::Scripted(Box::new(extract)), servers, None)
    }

    /// Stops the running refresh; `dashboard:refresh` `failed` (cancelled) follows. What it
    /// stored stays.
    pub fn dashboard_cancel(&self) -> Result<(), String> {
        let slot = lock(&self.inner.dashboard.job);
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
        let mut one = self.dashboard_summaries(&[month])?;
        Ok(one.remove(0))
    }

    /// `dashboard_summary` of each of `months`, from one read of the store: the months the page
    /// shows come from one pair of files, read and grouped once.
    pub fn dashboard_summaries(&self, months: &[NaiveDate]) -> Result<Vec<Summary>, String> {
        let store = self.inner.dashboard.read(&self.inner.data)?;
        let today = Local::now().date_naive();
        Ok(store.summaries(months, today))
    }

    /// The line each of `ids` stands on, in their order: what a figure on the page rests on. An id
    /// the store no longer holds (a refresh since the page was drawn) is an error.
    pub fn dashboard_entry_sources(&self, ids: &[EntryId]) -> Result<Vec<Source>, String> {
        let store = self.inner.dashboard.read(&self.inner.data)?;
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

    /// Starts the refresh job with `reader` on `engine`, and `servers` for connected apps, unless
    /// one runs.
    fn start_refresh(
        &self,
        reader: Reader,
        servers: ConnectedServers,
        engine: Option<Larch>,
    ) -> Result<(), String> {
        let mut slot = lock(&self.inner.dashboard.job);
        if running(&slot) {
            return Err(RUNNING.into());
        }
        let sources = read_added(&self.inner.data)?;
        let job = Arc::new(Job {
            engine: RwLock::new(engine),
            ..Job::default()
        });
        *slot = Some(Arc::downgrade(&job));
        let inner = self.inner.clone();
        let spawned = thread::Builder::new()
            .name("larch-dashboard".into())
            .spawn(move || inner.refresh_job(job, reader, &servers, &sources));
        if let Err(e) = spawned {
            *slot = None;
            return Err(format!("The dashboard refresh could not start: {e}"));
        }
        Ok(())
    }
}

impl Inner {
    /// The refresh thread: reads `sources` with `reader`, lets go of the engine, writes the timing
    /// record, says how it ended and empties the slot, and only then lets go of `job`, which a
    /// connected app's call a stop left running may hold a while longer.
    fn refresh_job(
        &self,
        job: Arc<Job>,
        reader: Reader,
        servers: &ConnectedServers,
        sources: &[DashboardSource],
    ) {
        let start = Utc::now();
        let mut run = Run::default();
        run.progress.sources_total = sources.len();
        // A panic (a bug) ends the refresh as a failure does: the page would wait for its end.
        let ended = catch_unwind(AssertUnwindSafe(|| {
            self.refresh(&job, &reader, servers, sources, &mut run)
        }))
        .unwrap_or_else(|_| Err(Ended::Failed("Larch hit an internal error.".into())));
        *job.engine.write().unwrap_or_else(PoisonError::into_inner) = None;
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
        // Said under the slot's lock, which is emptied with it: a refresh asked for once the end
        // is heard is not refused as running, and none starts before the end is said.
        let mut slot = lock(&self.dashboard.job);
        (self.emit)(Event::Dashboard(event));
        *slot = None;
        drop(slot);
        drop(job);
    }

    /// Reads every source in turn into the store, after dropping the records of sources no longer
    /// added; a progress event after each batch and each source.
    fn refresh(
        &self,
        job: &Arc<Job>,
        reader: &Reader,
        servers: &ConnectedServers,
        sources: &[DashboardSource],
        run: &mut Run,
    ) -> Result<(), Ended> {
        let stop = &job.stop;
        let failed = |e: store::StoreError| Ended::Failed(e.to_string());
        let audit = Audit::new(&self.data);
        let mut store = Store::open(&self.data).map_err(failed)?;
        store.read_by(reader.described().0);
        let mut whole = HashMap::new();
        let seen = kept(&store, sources, &whole);
        (self.dashboard.write(&mut store, &seen, |_| Vec::new())).map_err(failed)?;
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
                servers,
                audit: &audit,
                job,
                stop,
                run,
                whole: &mut whole,
                now: HashSet::new(),
                batch: Vec::new(),
                repeated: 0,
            };
            match source.kind {
                DashboardSourceKind::Folder => pass.folder()?,
                DashboardSourceKind::Mail => pass.mail()?,
                DashboardSourceKind::Connection => pass.connection()?,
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
    /// Where a connected app's tools are found.
    servers: &'a ConnectedServers,
    /// The audit log a connected app's calls are written to.
    audit: &'a Audit,
    job: &'a Arc<Job>,
    /// The job's stop.
    stop: &'a AtomicBool,
    run: &'a mut Run,
    /// The documents found in each source this refresh went through whole, by its id (`kept`).
    whole: &'a mut HashMap<String, HashSet<Origin>>,
    /// The documents the source holds now.
    now: HashSet<Origin>,
    /// New or changed documents not read yet, each with its text's SHA-256.
    batch: Vec<(Doc, String)>,
    /// Documents found twice (a mailbox's messages with one `Message-ID`): only the first is read.
    repeated: usize,
}

impl Pass<'_> {
    /// Reads the folder's documents as ask-docs gathers them, from the file its last refresh left
    /// past `MAX_FILES` round to the one before, so a folder of more files is read whole over
    /// several refreshes. A folder that cannot be listed keeps what was stored of it.
    fn folder(&mut self) -> Result<(), Ended> {
        let root = PathBuf::from(&self.source.path);
        let mut ctx = ctx(self.inner, &root);
        // The walk leaves out the agent's own notes by the context's data folder, so a folder
        // that holds them keeps it, and its texts stay with the chats'.
        let data = fs::canonicalize(&self.inner.data);
        let holds = |real: PathBuf| data.as_ref().is_ok_and(|d| d.starts_with(real));
        if !fs::canonicalize(&root).is_ok_and(holds) {
            ctx.data_dir = texts(&self.inner.data, &self.source.id);
        }
        let mut resume = read_resume(&self.inner.data);
        let start = resume.get(&self.source.id).cloned();
        let g = ask_docs::gather_from(&ctx, &self.source.path, self.stop, start.as_deref());
        let g = match g {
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
        // A file listed but not read this time (past the files or PDFs one pass reads, or a read
        // error) is there: it keeps what was read of it, and the next refresh tries it.
        let passed: Vec<Origin> = (g.passed.iter())
            .map(|rel| under(&root, Origin::File { path: rel.clone() }))
            .collect();
        let next = g.next.clone();
        let (texts, unread) = extract::documents(g);
        for mut d in texts {
            d.origin = under(&root, d.origin);
            self.see(Doc::Text(d))?;
        }
        for u in unread {
            let origin = under(&root, u.origin);
            // The store's files are JSON, which cannot name a path that is not Unicode.
            if let Origin::File { path } = &origin
                && path.to_str().is_none()
            {
                self.problem(format!("{} was not read: {}", path.display(), u.reason));
                continue;
            }
            self.see(Doc::Unread(origin, u.reason))?;
        }
        if !passed.is_empty() {
            self.problem(format!(
                "{} files were not read this time (past the {MAX_FILES} files or {MAX_PDFS} new \
                 PDFs one pass reads, or a read error): what was read of them before stays, and \
                 the next refresh starts with them.",
                passed.len()
            ));
        }
        self.now.extend(passed);
        self.finish(whole)?;
        // Moved on only once the pass is stored: a stopped one starts where it started.
        let id = self.source.id.clone();
        let moved = match next {
            Some(next) => resume.insert(id, next.clone()) != Some(next),
            None => resume.remove(&id).is_some(),
        };
        if moved && let Err(e) = save_resume(&self.inner.data, &resume) {
            self.problem(format!("Where its next refresh starts was not kept: {e}"));
        }
        Ok(())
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
        let (mut attached, mut cut) = (0, false);
        for message in messages {
            if self.stop.load(Ordering::Relaxed) {
                return Err(Ended::Cancelled);
            }
            cut = matches!(message, Err(MailError::Truncated { .. }));
            match message {
                Ok(m) => {
                    attached += m.attachments;
                    self.see(Doc::Text(Document::new(m.origin, m.text)))?;
                }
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
        // The last message is not whole, as while the file is still being copied: the messages
        // that followed it may come back.
        if cut {
            whole = false;
            self.problem(
                "The mail file ends inside a message: what was stored of the messages it no longer \
                 gives stays."
                    .into(),
            );
        }
        if attached > 0 {
            self.problem(format!(
                "Attachments and forwarded messages are not read ({attached} here): an amount that \
                 only one of them shows is not counted."
            ));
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

    /// Reads the connected app's items: its list call, then its read call for each item it lists,
    /// up to `CONNECTION_ITEMS`. A read that fails stores its item as failed, with why; a server
    /// that cannot be called or a list that fails keeps what was stored of it. An item a whole
    /// list no longer gives loses its entries; one a dated list's window moved past, or a list
    /// cut at `CONNECTION_ITEMS` left out, keeps them, as it may still be there.
    fn connection(&mut self) -> Result<(), Ended> {
        let id = self.source.path.clone();
        let Some(c) = self.source.connection.clone() else {
            self.problem("It holds no calls to make: add the app again.".into());
            return Ok(());
        };
        let tools = (self.servers)(&id).and_then(|server| {
            if server.install != c.install {
                return Err(format!(
                    "{} was installed again since it was added: add it again.",
                    server.name
                ));
            }
            // A connection saved with no words takes its app's, never every item it lists.
            let words = match &c.titled[..] {
                [] => (PLANS.iter().find(|p| p.registry == server.registry))
                    .map(|p| p.titled.iter().map(|w| (*w).to_owned()).collect())
                    .unwrap_or_default(),
                words => words.to_vec(),
            };
            Ok((
                read_tool(&id, &server, &c.list)?,
                read_tool(&id, &server, &c.read)?,
                words,
            ))
        });
        let (list, read, words) = match tools {
            Ok(tools) => tools,
            Err(e) => {
                self.problem(e);
                return Ok(());
            }
        };
        let mut args = c.list_args.clone();
        if let Some(at) = &c.since {
            let today = Local::now().date_naive();
            let first = today - Days::new(c.since_days.into());
            match args.pointer_mut(at) {
                Some(v) => *v = json!(first.format("%Y-%m-%d").to_string()),
                None => {
                    self.problem(format!("Its list call has no {at} to put the date in."));
                    return Ok(());
                }
            }
        }
        let listed = self.call(&list, &args);
        // A list a stop cut short is no list, and no problem of the source's.
        if self.stop.load(Ordering::Relaxed) {
            return Err(Ended::Cancelled);
        }
        let (listed, more) = match listed.and_then(|r| items(&r)) {
            Ok(listed) => listed,
            Err(e) => {
                self.problem(format!("Its list call ({}) failed: {e}", c.list));
                return Ok(());
            }
        };
        let untitled = listed.iter().filter(|(_, title)| title.is_none()).count();
        if more {
            self.problem(
                "Its list says more items follow than one call gives: what was stored of those \
                 stays."
                    .into(),
            );
        }
        if untitled > 0 && !words.is_empty() {
            self.problem(format!(
                "{untitled} items it listed have no title, so whether they are money documents is \
                 not known: they were not read, and what was stored of them stays."
            ));
        }
        // A list with no window that came back short of the most it asks for, with nothing to
        // follow and every item titled, holds every item: one it no longer gives (deleted, or
        // renamed past `titled`) is gone, and so are its entries. Otherwise an item it does not
        // give may still be there, and keeps them.
        let whole = c.since.is_none() && listed.len() < CONNECTION_ITEMS && !more && untitled == 0;
        // An item listed twice is read once, and one whose title names no money document, or
        // that has no title to tell, not at all.
        let mut once = HashSet::new();
        let listed: Vec<_> = (listed.into_iter())
            .filter(|(item, title)| {
                let money = (title.as_deref()).map_or(words.is_empty(), |t| titled(t, &words));
                money && once.insert(item.clone())
            })
            .collect();
        if listed.len() > CONNECTION_ITEMS {
            self.problem(format!(
                "Its list gave {} items: the first {CONNECTION_ITEMS} were read.",
                listed.len()
            ));
        }
        for (item, _) in listed.into_iter().take(CONNECTION_ITEMS) {
            if self.stop.load(Ordering::Relaxed) {
                return Err(Ended::Cancelled);
            }
            let args = json!({ c.read_arg.as_str(): item });
            let origin = Origin::Connection {
                server_id: id.clone(),
                item_id: item,
            };
            let read_now = self.call(&read, &args);
            if self.stop.load(Ordering::Relaxed) {
                return Err(Ended::Cancelled);
            }
            let doc = match read_now {
                Ok(r) if r.len() as u64 > MAX_FILE_BYTES => Doc::Unread(
                    origin,
                    format!(
                        "it is {} bytes, more than the {MAX_FILE_BYTES} read of one item",
                        r.len()
                    ),
                ),
                Ok(r) => Doc::Text(Document::new(origin, item_text(r))),
                Err(e) => Doc::Unread(origin, format!("its read call ({}) failed: {e}", c.read)),
            };
            self.see(doc)?;
        }
        self.finish(whole)
    }

    /// Calls `tool` with `args` as a chat's read is called (`tool::run`: one line in the audit
    /// log), and returns its whole result, which `run` would cut at the tool's result cap.
    /// The call runs on a thread of its own, so a stop never waits on a server that has not
    /// answered (an MCP call may take two minutes): the job goes on at once, the call is given up
    /// where it can be (`Tool::call_or_stop`), and its thread ends with it, its result dropped.
    /// One call to an app runs at a time, so a refresh started after a stop waits, or stops, for
    /// the call the stopped one left, rather than queue another behind it. The caller checks
    /// `stop` after each call.
    fn call(&self, tool: &Arc<dyn Tool>, args: &Value) -> Result<String, String> {
        let stopped = || Err("the refresh was stopped".to_string());
        let token = loop {
            {
                let mut calls = lock(&self.inner.dashboard.calls);
                let token = calls.entry(self.source.path.clone()).or_default();
                // Held by the map alone: no call to the app runs.
                if Arc::strong_count(token) == 1 {
                    break token.clone();
                }
            }
            if self.stop.load(Ordering::Relaxed) {
                return stopped();
            }
            thread::sleep(Duration::from_millis(50));
        };
        let whole = Whole {
            tool: tool.clone(),
            result: Mutex::new(None),
            job: self.job.clone(),
        };
        let ctx = ToolCtx {
            allowed: Vec::new(),
            data_dir: self.inner.data.clone(),
            source: "dashboard".into(),
        };
        let event = AuditEvent {
            skill: Some("dashboard".into()),
            ..AuditEvent::default()
        };
        let (args, audit) = (args.clone(), self.audit.clone());
        let (tx, rx) = mpsc::channel();
        let spawned = thread::Builder::new()
            .name("larch-dashboard-call".into())
            .spawn(move || {
                let _running = token;
                let ran = tool::run(&whole, &args, &ctx, &audit, event);
                let result = ran.map(|_| lock(&whole.result).take().unwrap_or_default());
                // The job may have stopped waiting: nothing then reads it.
                let _ = tx.send(result.map_err(|e| e.to_string()));
            });
        spawned.map_err(|e| format!("the call could not start: {e}"))?;
        loop {
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(result) => return result,
                Err(mpsc::RecvTimeoutError::Timeout) if self.stop.load(Ordering::Relaxed) => {
                    return stopped();
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("the call ended without a result".into());
                }
            }
        }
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
            let read = self
                .reader
                .read(&texts, self.stop, self.run, &self.job.engine);
            let extracted = read.ok_or(Ended::Cancelled)?;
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
        let others: Vec<Seen> = (kept(self.store, self.sources, self.whole).into_iter())
            .filter(|s| !in_batch.contains(&s.origin))
            .collect();
        seen.extend(others);
        let progress = &mut self.run.progress;
        for read in results.values().flatten() {
            progress.kept += read.entries.len();
            progress.dropped += read.dropped.len();
        }
        let done = (self.inner.dashboard.write(self.store, &seen, |stale| {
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
        let found = std::mem::take(&mut self.now);
        self.whole.insert(self.source.id.clone(), found);
        let seen = kept(self.store, self.sources, self.whole);
        (self
            .inner
            .dashboard
            .write(self.store, &seen, |_| Vec::new()))
        .map(drop)
        .map_err(|e| Ended::Failed(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use larch_agent::ledger::{Category, Entry, Kind, Money};

    use super::*;

    #[test]
    fn a_notion_items_markdown_escapes_are_undone() {
        let fetched = json!({
            "title": "Bill",
            "text": "Amount due: \\$2,450.00\nC:\\\\Users\\\\a, 2 \\* 3, \\n stays, \\q stays",
        })
        .to_string();
        assert_eq!(
            item_text(fetched),
            "Amount due: $2,450.00\nC:\\Users\\a, 2 * 3, \\n stays, \\q stays"
        );
        // Lines pasted into one block come joined by `<br />`; an escaped tag is text.
        let fetched = json!({"text": "a · \\$1.00<br />b · \\$2.00<br>c<br/>\\<br />"}).to_string();
        assert_eq!(item_text(fetched), "a · $1.00\nb · $2.00\nc\n<br />");
        // A result that is no object with a text is kept as it is, backslashes and all.
        assert_eq!(item_text("Total: \\$5.00".into()), "Total: \\$5.00");
    }

    #[test]
    fn a_stop_waits_for_the_engine_a_batch_holds_and_not_for_a_read() {
        let slot = Slot::default();
        assert!(slot.stop(Duration::from_millis(30)), "none runs");
        let job = Arc::new(Job::default());
        *lock(&slot.job) = Some(Arc::downgrade(&job));
        // A batch under extraction holds the engine (`Reader::read`): the stop waits for it.
        let extracting = job.engine.read().unwrap();
        assert!(
            !slot.stop(Duration::from_millis(30)),
            "a batch still holds the engine"
        );
        assert!(job.stop.load(Ordering::Relaxed));
        drop(extracting);
        // A job reading a source that does not answer (a mail file, an app's call) holds no
        // engine: it runs on until its next look at the stop, and the stop is done at once.
        let started = Instant::now();
        assert!(slot.stop(Duration::from_secs(5)));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(job.engine.read().unwrap().is_none());
        assert_eq!(Arc::strong_count(&job), 1, "the job still runs");
    }

    #[test]
    fn a_list_says_whether_more_follow_and_which_items_have_no_title() {
        let (listed, more) = items(r#"{"results": [{"url": "a", "title": "Receipt"}]}"#).unwrap();
        assert_eq!(listed, [("a".to_owned(), Some("Receipt".to_owned()))]);
        assert!(!more);
        for more_follow in [
            r#"{"results": [], "has_more": true}"#,
            r#"{"results": [], "next_cursor": "c2"}"#,
            r#"{"results": [], "nextCursor": "c2"}"#,
        ] {
            assert!(items(more_follow).unwrap().1, "{more_follow}");
        }
        for done in [
            r#"{"results": [], "has_more": false, "next_cursor": null}"#,
            r#"{"results": [], "nextCursor": ""}"#,
            r#"[]"#,
        ] {
            assert!(!items(done).unwrap().1, "{done}");
        }
        let (listed, _) = items(r#"[{"id": "b"}, {"id": "c", "title": 7}]"#).unwrap();
        assert_eq!(listed, [("b".to_owned(), None), ("c".to_owned(), None)]);
    }

    #[test]
    fn a_folder_owns_its_files_but_not_mail_and_a_mail_file_its_messages() {
        let source = |kind, path: &str| DashboardSource {
            id: String::new(),
            kind,
            path: path.into(),
            connection: None,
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
        let app = source(DashboardSourceKind::Connection, "s");
        assert!(owns(&app, &item) && !owns(&app, &message));
        let other = source(DashboardSourceKind::Connection, "t");
        assert!(!owns(&other, &item));
    }

    #[test]
    fn a_path_kept_in_windows_canonical_form_reads_as_the_plain_one() {
        let data =
            std::env::temp_dir().join(format!("larch-dashboard-added-{}", std::process::id()));
        let kept = DashboardSource {
            id: "1234".into(),
            kind: DashboardSourceKind::Folder,
            path: r"\\?\C:\Users\a\Bills".into(),
            connection: None,
        };
        save_added(&data, &[kept]).unwrap();
        let read = read_added(&data);
        fs::remove_dir_all(&data).unwrap();
        let read = read.unwrap();
        assert_eq!(read[0].path, r"C:\Users\a\Bills");
        // Adding the folder again finds it.
        assert_eq!(read[0].id, source_id(read[0].kind, &read[0].path));
    }

    #[test]
    fn a_page_read_during_a_refresh_sees_one_whole_store() {
        let data =
            std::env::temp_dir().join(format!("larch-dashboard-whole-{}", std::process::id()));
        let slot = Slot::default();
        let done = AtomicBool::new(false);
        let torn = thread::scope(|threads| {
            threads.spawn(|| {
                let mut store = Store::open(&data).unwrap();
                for version in 0..200_u32 {
                    let sha256 = larch::bench::hex(&larch::bench::sha256(&version.to_le_bytes()));
                    let origin = Origin::File {
                        path: "/d/bill.txt".into(),
                    };
                    let source = Source {
                        origin: origin.clone(),
                        sha256: sha256.clone(),
                        line: 1,
                        page: None,
                        quote: "Shop $1.00".into(),
                    };
                    let entry = Entry {
                        id: EntryId::of(&source, Kind::Charge),
                        kind: Kind::Charge,
                        payee: "Shop".into(),
                        amount: Money::parse("$1.00").unwrap(),
                        date: NaiveDate::from_ymd_opt(2026, 11, 1).unwrap(),
                        due: None,
                        category: Category::Other,
                        source,
                    };
                    let seen = [Seen {
                        origin,
                        sha256: Some(sha256),
                    }];
                    let read = Read {
                        entries: vec![entry],
                        dropped: Vec::new(),
                    };
                    (slot.write(&mut store, &seen, |_| vec![Ok(read)])).unwrap();
                }
                done.store(true, Ordering::Relaxed);
            });
            let mut torn = 0;
            while !done.load(Ordering::Relaxed) {
                torn += slot.read(&data).unwrap().torn().len();
            }
            torn
        });
        fs::remove_dir_all(&data).unwrap();
        assert_eq!(torn, 0);
    }
}
