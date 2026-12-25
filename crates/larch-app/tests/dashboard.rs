//! The dashboard's core with a scripted extractor (no model): its sources, a refresh's events
//! and store, an unchanged folder read once, a cancel, the refusal without a model, and a
//! connected app read through a scripted in-process tool pair. Payees, accounts, people, pages
//! and files are invented.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    thread,
    time::{Duration, Instant},
};

use chrono::NaiveDate;
use larch_agent::{
    ledger::{Category, Money, Origin, Summary, store},
    mcp::client::tool_name,
    tool::{Permission, Tool, ToolCtx, ToolError, ToolSpec, plain},
};
use larch_app::{
    App, CONNECTION_ITEMS, ConnectedServer, ConnectedServers, Event,
    contract::{DashboardProgress, DashboardRefresh, DashboardSourceKind},
};
use larch_kernels::CPU;
use serde_json::{Value, json};

const DEADLINE: Duration = Duration::from_secs(30);
static NEXT: AtomicU64 = AtomicU64::new(0);

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "larch-dashboard-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// An app over `dir/data` with no model, and its events.
fn app(dir: &Path) -> (App, Receiver<Event>) {
    let (tx, rx) = channel();
    let app = App::new(dir.join("data"), CPU, move |e| {
        let _ = tx.send(e);
    })
    .unwrap();
    app.set_model_dirs(Vec::new());
    (app, rx)
}

/// A folder of two bills, `dir/bills`.
fn bills(dir: &Path) -> PathBuf {
    let bills = dir.join("bills");
    fs::create_dir_all(&bills).unwrap();
    fs::write(
        bills.join("fiber.txt"),
        "Nimbrel Fiber invoice\nAccount 0000-1111-INVENTED\n2026-11-04 Monthly service $64.99\n",
    )
    .unwrap();
    fs::write(
        bills.join("receipt.md"),
        "# Quillnest Books\n\n2026-11-02 Paperback $18.40\n",
    )
    .unwrap();
    bills
}

/// One saved message, `dir/receipt.eml`.
fn message(dir: &Path) -> PathBuf {
    let eml = dir.join("receipt.eml");
    fs::write(
        &eml,
        "From: Streamhollow Receipts <receipts@streamhollow.invalid>\r\n\
         To: Robin Example <robin@example.invalid>\r\n\
         Date: Tue, 03 Nov 2026 09:15:00 +0000\r\n\
         Subject: Your Streamhollow receipt\r\n\
         Message-ID: <r-2026-11@streamhollow.invalid>\r\n\
         Content-Type: text/plain; charset=utf-8\r\n\
         \r\n\
         Streamhollow Premium 2026-11-03 $12.99\r\n\
         Thank you.\r\n",
    )
    .unwrap();
    eml
}

/// What the script reports for a line that holds the key: its entry, the line's number added.
/// The second entry for the fiber line names a sum the line does not show, which Rust drops.
const SCRIPT: &[(&str, &str)] = &[
    (
        "Monthly service $64.99",
        r#"{"kind":"charge","payee":"Nimbrel Fiber","amount":"$64.99","date":"2026-11-04","due":null,"category":"utilities"}"#,
    ),
    (
        "Monthly service $64.99",
        r#"{"kind":"billDue","payee":"Nimbrel Fiber","amount":"$46.99","date":"2026-11-04","due":null,"category":"utilities"}"#,
    ),
    (
        "Paperback $18.40",
        r#"{"kind":"charge","payee":"Quillnest Books","amount":"$18.40","date":"2026-11-02","due":null,"category":"other"}"#,
    ),
    (
        "Tinderwick Hardware $7.25",
        r#"{"kind":"charge","payee":"Tinderwick Hardware","amount":"$7.25","date":"2026-11-05","due":null,"category":"other"}"#,
    ),
    (
        "Streamhollow Premium",
        r#"{"kind":"charge","payee":"Streamhollow","amount":"$12.99","date":"2026-11-03","due":null,"category":"subscriptions"}"#,
    ),
];

/// The script's reply to one excerpt: an entry for each line that holds a key of `SCRIPT`.
fn reply(prompt: &str) -> String {
    let mut list = Vec::new();
    for line in prompt.lines() {
        let Some((n, text)) = line.split_once(": ") else {
            continue;
        };
        let Ok(n) = n.parse::<u64>() else {
            continue;
        };
        for (key, entry) in SCRIPT {
            if text.contains(key) {
                let mut entry: Value = serde_json::from_str(entry).unwrap();
                entry["line"] = json!(n);
                list.push(entry);
            }
        }
    }
    Value::Array(list).to_string()
}

/// A scripted extractor that counts the prompts it is sent.
fn script(
    prompts: Arc<AtomicUsize>,
) -> impl Fn(&str, &[String]) -> Vec<Result<String, String>> + Send + 'static {
    move |_system: &str, sent: &[String]| {
        prompts.fetch_add(sent.len(), Ordering::Relaxed);
        sent.iter().map(|p| Ok(reply(p))).collect()
    }
}

/// Every `dashboard:refresh` event up to and including its end.
fn refresh_events(rx: &Receiver<Event>) -> Vec<DashboardRefresh> {
    let mut events = Vec::new();
    let end = Instant::now() + DEADLINE;
    loop {
        let e = (rx.recv_timeout(end.saturating_duration_since(Instant::now())))
            .expect("the refresh ends");
        if let Event::Dashboard(d) = e {
            let last = !matches!(d, DashboardRefresh::Progress(_));
            events.push(d);
            if last {
                return events;
            }
        }
    }
}

/// The counts of a refresh that ended done, after checking each progress event came before it
/// and none went back.
fn done(events: &[DashboardRefresh]) -> DashboardProgress {
    let (last, progress) = events.split_last().unwrap();
    let mut sources_done = 0;
    for p in progress {
        let DashboardRefresh::Progress(p) = p else {
            panic!("{p:?} before the end");
        };
        assert!(p.sources_done >= sources_done, "{events:?}");
        sources_done = p.sources_done;
    }
    match last {
        DashboardRefresh::Done { progress, problems } => {
            assert!(problems.is_empty(), "{problems:?}");
            progress.clone()
        }
        other => panic!("not done: {other:?}"),
    }
}

/// November 2026's summary.
fn november(app: &App) -> Summary {
    app.dashboard_summary(NaiveDate::from_ymd_opt(2026, 11, 1).unwrap())
        .unwrap()
}

/// The amounts spent in `category`.
fn spent(s: &Summary, category: Category) -> Vec<Money> {
    s.spent
        .get(&category)
        .map_or(Vec::new(), |t| t.amounts.clone())
}

fn usd(text: &str) -> Money {
    Money::parse(text).unwrap()
}

/// The lines of `<data>/dashboard/runs.jsonl`.
fn runs(dir: &Path) -> Vec<Value> {
    let text = fs::read_to_string(dir.join("data/dashboard/runs.jsonl")).unwrap();
    text.lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn sources_are_added_once_kept_and_removed() {
    let dir = Temp::new();
    let folder = bills(&dir.0);
    let eml = message(&dir.0);
    let (app, _rx) = app(&dir.0);
    assert!(app.dashboard_sources().unwrap().is_empty());

    let list = app.dashboard_add_folder(folder.to_str().unwrap()).unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].kind, DashboardSourceKind::Folder);
    assert_eq!(
        Path::new(&list[0].path),
        plain(folder.canonicalize().unwrap())
    );
    // The same folder by another spelling is the same source.
    let again = format!("{}/../bills", folder.display());
    assert_eq!(app.dashboard_add_folder(&again).unwrap(), list);

    let list = app.dashboard_add_mail(eml.to_str().unwrap()).unwrap();
    assert_eq!(list.len(), 2);
    assert_eq!(list[1].kind, DashboardSourceKind::Mail);
    assert_ne!(list[0].id, list[1].id);

    // Not a folder, not mail, not there: nothing is added.
    let fiber = folder.join("fiber.txt");
    let err = app
        .dashboard_add_folder(fiber.to_str().unwrap())
        .unwrap_err();
    assert!(err.contains("not a folder"), "{err}");
    let err = app.dashboard_add_mail(fiber.to_str().unwrap()).unwrap_err();
    assert!(err.contains("not an .eml or .mbox"), "{err}");
    let gone = dir.0.join("gone");
    assert!(app.dashboard_add_folder(gone.to_str().unwrap()).is_err());
    assert_eq!(app.dashboard_sources().unwrap(), list);

    // Kept across a restart.
    drop(app);
    let (app, _rx) = self::app(&dir.0);
    assert_eq!(app.dashboard_sources().unwrap(), list);

    let left = app.dashboard_remove_source(&list[0].id).unwrap();
    assert_eq!(left, list[1..]);
    assert!(app.dashboard_remove_source(&list[0].id).is_err());
    assert_eq!(app.dashboard_sources().unwrap(), left);
}

#[test]
fn a_refresh_stores_each_sources_entries_and_says_how_far_it_got() {
    let dir = Temp::new();
    let folder = bills(&dir.0);
    let eml = message(&dir.0);
    let (app, rx) = app(&dir.0);
    app.dashboard_add_folder(folder.to_str().unwrap()).unwrap();
    let list = app.dashboard_add_mail(eml.to_str().unwrap()).unwrap();

    let prompts = Arc::new(AtomicUsize::new(0));
    app.dashboard_refresh_with(script(prompts.clone())).unwrap();
    let events = refresh_events(&rx);
    assert!(events.len() > 2, "progress before the end: {events:?}");
    let end = done(&events);
    assert_eq!(
        end,
        DashboardProgress {
            sources_done: 2,
            sources_total: 2,
            documents_read: 3,
            documents_failed: 0,
            documents_unchanged: 0,
            kept: 3,
            dropped: 1,
        }
    );
    // The last progress is the end's.
    assert_eq!(events[events.len() - 2], DashboardRefresh::Progress(end));
    assert_eq!(prompts.load(Ordering::Relaxed), 3);

    let s = november(&app);
    assert_eq!(spent(&s, Category::Utilities), [usd("$64.99")]);
    assert_eq!(spent(&s, Category::Other), [usd("$18.40")]);
    assert_eq!(spent(&s, Category::Subscriptions), [usd("$12.99")]);
    assert_eq!((s.coverage.read, s.coverage.kept), (3, 3));
    assert!(s.coverage.failed.is_empty(), "{:?}", s.coverage.failed);
    assert_eq!(s.coverage.dropped.len(), 1, "{:?}", s.coverage.dropped);

    // A figure's sources: the line as the file holds it.
    let ids = &s.spent[&Category::Utilities].entries;
    let sources = app.dashboard_entry_sources(ids).unwrap();
    assert_eq!(sources.len(), 1);
    assert_eq!(sources[0].quote, "2026-11-04 Monthly service $64.99");
    assert_eq!(sources[0].line, 3);

    let r = runs(&dir.0);
    assert_eq!(r.len(), 1);
    assert_eq!(r[0]["outcome"], "done");
    assert_eq!(
        (&r[0]["sources"], &r[0]["documents"], &r[0]["chunks"]),
        (&json!(2), &json!(3), &json!(3))
    );
    assert_eq!((&r[0]["entries"], &r[0]["dropped"]), (&json!(3), &json!(1)));
    assert!(r[0]["model"].is_null() && r[0]["atOnce"].is_null());
    assert!(r[0]["start"].as_str().unwrap() <= r[0]["end"].as_str().unwrap());

    // A source taken off takes its entries with it at once.
    app.dashboard_remove_source(&list[1].id).unwrap();
    let s = november(&app);
    assert!(spent(&s, Category::Subscriptions).is_empty());
    assert_eq!(spent(&s, Category::Utilities), [usd("$64.99")]);
    let gone = app.dashboard_entry_sources(&[]).unwrap();
    assert!(gone.is_empty());
}

#[test]
fn an_unchanged_folder_sends_the_model_nothing_the_second_time() {
    let dir = Temp::new();
    let folder = bills(&dir.0);
    let (app, rx) = app(&dir.0);
    app.dashboard_add_folder(folder.to_str().unwrap()).unwrap();
    let prompts = Arc::new(AtomicUsize::new(0));
    app.dashboard_refresh_with(script(prompts.clone())).unwrap();
    assert_eq!(done(&refresh_events(&rx)).documents_read, 2);
    let first = prompts.load(Ordering::Relaxed);
    assert_eq!(first, 2);
    let stored = fs::read(dir.0.join("data/dashboard").join(store::SOURCES)).unwrap();

    app.dashboard_refresh_with(script(prompts.clone())).unwrap();
    let end = done(&refresh_events(&rx));
    assert_eq!((end.documents_read, end.documents_unchanged), (0, 2));
    assert_eq!(prompts.load(Ordering::Relaxed), first, "no model work");
    // Nothing changed, so nothing was written.
    let now = fs::read(dir.0.join("data/dashboard").join(store::SOURCES)).unwrap();
    assert_eq!(now, stored);
    assert_eq!(runs(&dir.0)[1]["chunks"], 0);

    // One file changed and one gone: the changed one alone is read, the gone one's entry goes.
    fs::write(
        folder.join("fiber.txt"),
        "Nimbrel Fiber invoice\n2026-11-04 Monthly service $64.99\n",
    )
    .unwrap();
    fs::remove_file(folder.join("receipt.md")).unwrap();
    app.dashboard_refresh_with(script(prompts.clone())).unwrap();
    let end = done(&refresh_events(&rx));
    assert_eq!((end.documents_read, end.documents_unchanged), (1, 0));
    assert_eq!(prompts.load(Ordering::Relaxed), first + 1);
    let s = november(&app);
    assert_eq!(spent(&s, Category::Utilities), [usd("$64.99")]);
    assert!(spent(&s, Category::Other).is_empty());
    assert_eq!(s.coverage.read, 1);
}

#[test]
fn a_cancel_keeps_the_sources_already_stored() {
    let dir = Temp::new();
    let first = bills(&dir.0);
    let second = dir.0.join("later");
    fs::create_dir(&second).unwrap();
    fs::write(
        second.join("hold.txt"),
        "Hold here\n2026-11-05 Tinderwick Hardware $7.25\n",
    )
    .unwrap();
    let (app, rx) = app(&dir.0);
    app.dashboard_add_folder(first.to_str().unwrap()).unwrap();
    app.dashboard_add_folder(second.to_str().unwrap()).unwrap();

    // The second folder's reading waits for the test, which cancels meanwhile.
    let (started, wait): (Sender<()>, Receiver<()>) = channel();
    let (release, held): (Sender<()>, Receiver<()>) = channel();
    let scripted = script_free();
    let blocking = move |system: &str, prompts: &[String]| {
        if prompts.iter().any(|p| p.contains("Hold here")) {
            started.send(()).unwrap();
            held.recv().unwrap();
        }
        scripted(system, prompts)
    };
    app.dashboard_refresh_with(blocking).unwrap();
    wait.recv_timeout(DEADLINE).unwrap();
    // One at a time.
    let again = app.dashboard_refresh_with(script_free()).unwrap_err();
    assert_eq!(again, "The dashboard is already refreshing.");
    let err = app.dashboard_remove_source("anything").unwrap_err();
    assert!(err.contains("refreshing"), "{err}");
    app.dashboard_cancel().unwrap();
    release.send(()).unwrap();

    let events = refresh_events(&rx);
    match events.last().unwrap() {
        DashboardRefresh::Failed {
            cancelled: true,
            progress,
            ..
        } => assert_eq!((progress.sources_done, progress.documents_read), (1, 2)),
        other => panic!("not cancelled: {other:?}"),
    }
    assert!(app.dashboard_cancel().is_err(), "nothing runs now");
    let s = november(&app);
    assert_eq!(spent(&s, Category::Utilities), [usd("$64.99")]);
    // The second folder's line is no entry yet.
    assert_eq!(spent(&s, Category::Other), [usd("$18.40")]);
    assert_eq!(s.coverage.read, 2);
    assert_eq!(runs(&dir.0)[0]["outcome"], "cancelled");

    // The next refresh reads the second folder alone.
    let prompts = Arc::new(AtomicUsize::new(0));
    app.dashboard_refresh_with(script(prompts.clone())).unwrap();
    let end = done(&refresh_events(&rx));
    assert_eq!((end.documents_read, end.documents_unchanged), (1, 2));
    assert_eq!(prompts.load(Ordering::Relaxed), 1);
    let s = november(&app);
    assert_eq!(s.coverage.read, 3);
    assert_eq!(spent(&s, Category::Other), [usd("$25.65")]);
}

/// A scripted extractor whose prompts nobody counts.
fn script_free() -> impl Fn(&str, &[String]) -> Vec<Result<String, String>> + Send + 'static {
    script(Arc::default())
}

#[test]
fn a_refresh_without_a_model_is_refused() {
    let dir = Temp::new();
    let folder = bills(&dir.0);
    let (app, rx) = app(&dir.0);
    app.dashboard_add_folder(folder.to_str().unwrap()).unwrap();
    assert_eq!(app.dashboard_refresh().unwrap_err(), "Load a model first.");
    assert!(rx.try_iter().all(|e| !matches!(e, Event::Dashboard(_))));
    assert!(!dir.0.join("data/dashboard/runs.jsonl").exists());
    assert!(app.dashboard_cancel().is_err());
}

#[test]
fn the_refresh_event_is_named_and_shaped_as_the_contract_says() {
    let progress = DashboardProgress {
        sources_done: 1,
        sources_total: 2,
        documents_read: 3,
        documents_failed: 0,
        documents_unchanged: 4,
        kept: 5,
        dropped: 6,
    };
    let e = Event::Dashboard(DashboardRefresh::Progress(progress.clone()));
    assert_eq!(e.name(), "dashboard:refresh");
    let counts = r#""sourcesDone":1,"sourcesTotal":2,"documentsRead":3,"documentsFailed":0,"documentsUnchanged":4,"kept":5,"dropped":6"#;
    assert_eq!(
        e.payload().to_string(),
        format!(r#"{{"state":"progress",{counts}}}"#)
    );
    let e = Event::Dashboard(DashboardRefresh::Done {
        progress: progress.clone(),
        problems: Vec::new(),
    });
    assert_eq!(
        e.payload().to_string(),
        format!(r#"{{"state":"done",{counts},"problems":[]}}"#)
    );
    let e = Event::Dashboard(DashboardRefresh::Failed {
        message: "m".into(),
        cancelled: true,
        progress,
    });
    assert_eq!(
        e.payload().to_string(),
        format!(r#"{{"state":"failed","message":"m","cancelled":true,{counts}}}"#)
    );
}

/// The scripted app's server id.
const SERVER: &str = "ledgers";

/// A scripted connected app: Notion's registry entry, as the tools page's preset installs it,
/// whose list and read tools answer from `pages` in process.
struct Scripted {
    trusted: bool,
    /// The server labels its read tool read-only.
    read_only: bool,
    install: String,
    /// Each page's id and text, in the list's order.
    pages: Vec<(String, String)>,
    /// A page whose read fails.
    failing: Option<String>,
    /// The list call fails.
    list_fails: bool,
    /// How long the list call waits before it fails, as a server that does not answer.
    list_wait: Option<Duration>,
    /// The list leaves this page out.
    hidden: Option<String>,
    /// The list gives this page no title.
    untitled: Option<String>,
    /// The list says more items follow (a next cursor).
    more: bool,
    /// Each call made: the tool's name and its arguments.
    calls: Vec<(String, Value)>,
    /// Calls running now, and the most that ever ran at once.
    active: usize,
    most_active: usize,
}

impl Scripted {
    fn new(pages: &[(&str, &str)]) -> Arc<Mutex<Scripted>> {
        Arc::new(Mutex::new(Scripted {
            trusted: true,
            read_only: true,
            install: "install-1".into(),
            pages: (pages.iter())
                .map(|(id, text)| (id.to_string(), text.to_string()))
                .collect(),
            failing: None,
            list_fails: false,
            list_wait: None,
            hidden: None,
            untitled: None,
            more: false,
            calls: Vec::new(),
            active: 0,
            most_active: 0,
        }))
    }
}

/// One of the scripted app's tools.
struct ScriptedTool {
    name: &'static str,
    permission: Permission,
    app: Arc<Mutex<Scripted>>,
}

impl Tool for ScriptedTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: tool_name(SERVER, self.name),
            description: String::new(),
            schema: json!({"type": "object", "properties": {}}),
            permission: self.permission,
            untrusted_results: true,
            // An MCP tool's: `tool::run` cuts a result past 8 KiB.
            max_result_tokens: 2048,
            max_args_tokens: 512,
        }
    }

    fn call(&self, args: &Value, _: &ToolCtx) -> Result<String, ToolError> {
        let mut app = self.app.lock().unwrap();
        app.calls.push((self.name.into(), args.clone()));
        if self.name == "notion-list-pages" {
            if let Some(wait) = app.list_wait {
                // As a server that has not answered: the lock is let go while it waits.
                app.active += 1;
                app.most_active = app.most_active.max(app.active);
                drop(app);
                thread::sleep(wait);
                self.app.lock().unwrap().active -= 1;
                return Err(ToolError::Outside("no answer".into()));
            }
            if app.list_fails {
                return Err(ToolError::Outside("the workspace is unavailable".into()));
            }
            // As Notion lists pages: a url and a title, no id. The diary names no money
            // document, so it is never read.
            let mut results: Vec<Value> = (app.pages.iter())
                .filter(|(id, _)| app.hidden.as_ref() != Some(id))
                .map(|(id, _)| match app.untitled.as_ref() == Some(id) {
                    true => json!({"type": "page", "url": id}),
                    false => json!({"type": "page", "url": id, "title": format!("Receipt {id}")}),
                })
                .collect();
            results.push(json!({"type": "page", "url": "diary", "title": "Daily schedule"}));
            let mut list = json!({ "results": results });
            if app.more {
                list["next_cursor"] = json!("page-2");
            }
            return Ok(list.to_string());
        }
        let id = args["id"].as_str().unwrap_or_default();
        if app.failing.as_deref() == Some(id) {
            return Err(ToolError::Outside("the page is locked".into()));
        }
        let (_, text) = (app.pages.iter().find(|(p, _)| p == id))
            .ok_or_else(|| ToolError::Outside("no such page".into()))?;
        Ok(json!({"title": format!("Page {id}"), "text": text}).to_string())
    }
}

/// The app's servers: the scripted one alone, as it stands at each call.
fn servers(app: &Arc<Mutex<Scripted>>) -> ConnectedServers {
    let app = app.clone();
    Arc::new(move |id: &str| {
        if id != SERVER {
            return Err(format!("No MCP server has the id {id}."));
        }
        let s = app.lock().unwrap();
        let read = match s.read_only {
            true => Permission::Read,
            false => Permission::WriteExternal,
        };
        let tool = |name, permission| {
            Arc::new(ScriptedTool {
                name,
                permission,
                app: app.clone(),
            }) as Arc<dyn Tool>
        };
        Ok(ConnectedServer {
            name: "Ledgers".into(),
            registry: "com.notion/mcp".into(),
            install: s.install.clone(),
            enabled: true,
            connected: true,
            trusted: s.trusted,
            tools: vec![
                tool("notion-list-pages", Permission::Read),
                tool("notion-fetch", read),
            ],
        })
    })
}

/// Two pages: a fiber bill, and a receipt whose line is past the first 8 KiB.
fn pages() -> Vec<(String, String)> {
    let filler = "A note with no sum in it.\n".repeat(400);
    vec![
        (
            "p1".into(),
            "Nimbrel Fiber invoice\n2026-11-04 Monthly service $64.99\n".into(),
        ),
        (
            "p2".into(),
            format!("# Quillnest Books\n{filler}2026-11-02 Paperback $18.40\n"),
        ),
    ]
}

/// The scripted app with `pages()`, added to the dashboard.
fn connected(app: &App) -> Arc<Mutex<Scripted>> {
    let scripted = Scripted::new(&[]);
    scripted.lock().unwrap().pages = pages();
    let list = app
        .dashboard_add_connection_with(SERVER, servers(&scripted))
        .unwrap();
    assert_eq!(list.len(), 1);
    scripted
}

/// The `dashboard` lines of the audit log.
fn audited(dir: &Path) -> Vec<Value> {
    let mut lines = Vec::new();
    for f in fs::read_dir(dir.join("data/agent/log")).unwrap() {
        let text = fs::read_to_string(f.unwrap().path()).unwrap();
        lines.extend(
            (text.lines())
                .map(|l| serde_json::from_str::<Value>(l).unwrap())
                .filter(|v| v["skill"] == "dashboard"),
        );
    }
    lines
}

/// The end of a refresh, with its problems.
fn ended(rx: &Receiver<Event>) -> (DashboardProgress, Vec<(String, String)>) {
    match refresh_events(rx).pop().unwrap() {
        DashboardRefresh::Done { progress, problems } => (
            progress,
            problems.into_iter().map(|p| (p.source, p.reason)).collect(),
        ),
        other => panic!("not done: {other:?}"),
    }
}

#[test]
fn a_connected_apps_items_are_listed_read_and_stored_with_each_call_audited() {
    let dir = Temp::new();
    let (app, rx) = app(&dir.0);
    let scripted = connected(&app);
    let list = app.dashboard_sources().unwrap();
    assert_eq!(list[0].kind, DashboardSourceKind::Connection);
    assert_eq!(list[0].path, SERVER);
    let c = list[0].connection.as_ref().unwrap();
    assert_eq!(
        (&*c.list, &*c.read, &*c.read_arg),
        ("notion-list-pages", "notion-fetch", "id")
    );
    assert!(c.titled.iter().any(|w| w == "receipt"), "{:?}", c.titled);
    assert_eq!(c.install, "install-1");
    // Adding it again adds nothing.
    assert_eq!(
        app.dashboard_add_connection_with(SERVER, servers(&scripted))
            .unwrap(),
        list
    );
    assert!(
        scripted.lock().unwrap().calls.is_empty(),
        "adding calls nothing"
    );

    let prompts = Arc::new(AtomicUsize::new(0));
    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    let end = done(&refresh_events(&rx));
    assert_eq!((end.documents_read, end.kept, end.dropped), (2, 2, 1));

    let s = november(&app);
    assert_eq!(spent(&s, Category::Utilities), [usd("$64.99")]);
    // Past the 8 KiB a chat's read of the tool would keep: the item is read whole.
    assert_eq!(spent(&s, Category::Other), [usd("$18.40")]);
    let ids = &s.spent[&Category::Utilities].entries;
    let source = &app.dashboard_entry_sources(ids).unwrap()[0];
    assert_eq!(source.quote, "2026-11-04 Monthly service $64.99");
    assert_eq!(
        source.origin,
        Origin::Connection {
            server_id: SERVER.into(),
            item_id: "p1".into()
        }
    );

    // The list call asks for the user's private pages; only those titled as money documents
    // are read (not the diary), each read naming its item alone.
    let calls = scripted.lock().unwrap().calls.clone();
    let names: Vec<&str> = calls.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["notion-list-pages", "notion-fetch", "notion-fetch"]);
    assert_eq!(
        calls[0].1,
        json!({"source": "private", "limit": CONNECTION_ITEMS})
    );
    assert_eq!(
        (&calls[1].1, &calls[2].1),
        (&json!({"id": "p1"}), &json!({"id": "p2"}))
    );

    // One audit line a call, as a chat's read has.
    let lines = audited(&dir.0);
    assert_eq!(lines.len(), 3, "{lines:?}");
    for (line, name) in lines.iter().zip(&names) {
        assert_eq!(line["kind"], "call");
        assert_eq!(line["tool"], tool_name(SERVER, name));
        assert!(
            line["args_hash"].is_string() && line["result_bytes"].is_u64(),
            "{line}"
        );
    }
    assert!(lines[2]["result_bytes"].as_u64().unwrap() > 8192);

    // Taken off, its entries go with it.
    app.dashboard_remove_source(&list[0].id).unwrap();
    assert_eq!(november(&app).coverage.read, 0);
}

#[test]
fn a_second_refresh_of_an_unchanged_app_reads_nothing_new() {
    let dir = Temp::new();
    let (app, rx) = app(&dir.0);
    let scripted = connected(&app);
    let prompts = Arc::new(AtomicUsize::new(0));
    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    assert_eq!(done(&refresh_events(&rx)).documents_read, 2);
    let first = prompts.load(Ordering::Relaxed);
    let stored = fs::read(dir.0.join("data/dashboard").join(store::SOURCES)).unwrap();

    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    let end = done(&refresh_events(&rx));
    assert_eq!((end.documents_read, end.documents_unchanged), (0, 2));
    assert_eq!(prompts.load(Ordering::Relaxed), first, "no model work");
    let now = fs::read(dir.0.join("data/dashboard").join(store::SOURCES)).unwrap();
    assert_eq!(now, stored);

    // A page that changed is read again, alone; one the whole list no longer gives (deleted, or
    // renamed past the money words) loses its entries.
    {
        let mut s = scripted.lock().unwrap();
        s.pages.truncate(1);
        s.pages[0].1 = "Nimbrel Fiber invoice, again\n2026-11-04 Monthly service $64.99\n".into();
    }
    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    let end = done(&refresh_events(&rx));
    assert_eq!((end.documents_read, end.documents_unchanged), (1, 0));
    assert_eq!(prompts.load(Ordering::Relaxed), first + 1);
    let s = november(&app);
    assert_eq!(spent(&s, Category::Utilities), [usd("$64.99")]);
    assert!(spent(&s, Category::Other).is_empty());

    // A list as long as it asks for may have been cut: a page it leaves out keeps its entries.
    // With the diary, the list gives 51 items, then 50 without the book receipt.
    {
        let mut s = scripted.lock().unwrap();
        s.pages.push(pages().remove(1));
        let fillers = (0..CONNECTION_ITEMS - 2).map(|i| (format!("f{i}"), "No sum.\n".into()));
        s.pages.extend(fillers);
    }
    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    done(&refresh_events(&rx));
    assert_eq!(spent(&november(&app), Category::Other), [usd("$18.40")]);
    scripted.lock().unwrap().pages.remove(1);
    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    done(&refresh_events(&rx));
    assert_eq!(spent(&november(&app), Category::Other), [usd("$18.40")]);
}

#[test]
fn a_connection_saved_without_title_words_reads_only_money_pages() {
    let dir = Temp::new();
    let (app, rx) = app(&dir.0);
    let scripted = connected(&app);
    // As an `added.json` written before connections kept their words.
    let added = dir.0.join("data/dashboard/added.json");
    let mut list: Value = serde_json::from_slice(&fs::read(&added).unwrap()).unwrap();
    list[0]["connection"]
        .as_object_mut()
        .unwrap()
        .remove("titled");
    fs::write(&added, list.to_string()).unwrap();
    let c = app.dashboard_sources().unwrap()[0]
        .connection
        .clone()
        .unwrap();
    assert!(c.titled.is_empty());

    app.dashboard_refresh_with_servers(script_free(), servers(&scripted))
        .unwrap();
    assert_eq!(done(&refresh_events(&rx)).documents_read, 2);
    let calls = scripted.lock().unwrap().calls.clone();
    let read: Vec<&Value> = (calls.iter())
        .filter(|(name, _)| name == "notion-fetch")
        .map(|(_, args)| args)
        .collect();
    assert_eq!(
        read,
        [&json!({"id": "p1"}), &json!({"id": "p2"})],
        "not the diary"
    );
}

#[test]
fn an_untrusted_server_is_neither_added_nor_called() {
    let dir = Temp::new();
    let (app, rx) = app(&dir.0);
    let scripted = Scripted::new(&[("p1", "2026-11-04 Monthly service $64.99\n")]);
    scripted.lock().unwrap().trusted = false;
    let err = app
        .dashboard_add_connection_with(SERVER, servers(&scripted))
        .unwrap_err();
    assert!(err.contains("not trusted"), "{err}");
    assert!(app.dashboard_sources().unwrap().is_empty());
    let err = app
        .dashboard_add_connection_with("elsewhere", servers(&scripted))
        .unwrap_err();
    assert!(err.contains("No MCP server"), "{err}");

    // Trusted when added, untrusted since: the refresh calls nothing and says why.
    scripted.lock().unwrap().trusted = true;
    let list = app
        .dashboard_add_connection_with(SERVER, servers(&scripted))
        .unwrap();
    scripted.lock().unwrap().trusted = false;
    let prompts = Arc::new(AtomicUsize::new(0));
    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    let (end, problems) = ended(&rx);
    assert_eq!((end.sources_done, end.documents_read), (1, 0));
    assert_eq!(problems.len(), 1);
    assert_eq!(problems[0].0, list[0].id);
    assert!(problems[0].1.contains("not trusted"), "{problems:?}");
    assert!(scripted.lock().unwrap().calls.is_empty());
    assert_eq!(prompts.load(Ordering::Relaxed), 0);

    // Installed again under its id: another server, not called until it is added again.
    {
        let mut s = scripted.lock().unwrap();
        s.trusted = true;
        s.install = "install-2".into();
    }
    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    let (_, problems) = ended(&rx);
    assert!(problems[0].1.contains("installed again"), "{problems:?}");
    assert!(scripted.lock().unwrap().calls.is_empty());
}

#[test]
fn a_tool_not_labelled_read_only_is_never_called() {
    let dir = Temp::new();
    let (app, _rx) = app(&dir.0);
    let scripted = Scripted::new(&[("p1", "2026-11-04 Monthly service $64.99\n")]);
    scripted.lock().unwrap().read_only = false;
    let err = app
        .dashboard_add_connection_with(SERVER, servers(&scripted))
        .unwrap_err();
    assert!(
        err.contains("does not label its tool notion-fetch read-only"),
        "{err}"
    );
    assert!(app.dashboard_sources().unwrap().is_empty());
    assert!(scripted.lock().unwrap().calls.is_empty());
}

#[test]
fn a_list_past_the_cap_has_only_the_cap_read() {
    let dir = Temp::new();
    let (app, rx) = app(&dir.0);
    let n = CONNECTION_ITEMS + 3;
    let ids: Vec<String> = (0..n).map(|i| format!("p{i}")).collect();
    let texts: Vec<String> = (0..n)
        .map(|i| format!("Page {i}\nNothing owed.\n"))
        .collect();
    let pages: Vec<(&str, &str)> = ids
        .iter()
        .map(String::as_str)
        .zip(texts.iter().map(String::as_str))
        .collect();
    let scripted = Scripted::new(&pages);
    let list = app
        .dashboard_add_connection_with(SERVER, servers(&scripted))
        .unwrap();
    app.dashboard_refresh_with_servers(script_free(), servers(&scripted))
        .unwrap();
    let (end, problems) = ended(&rx);
    assert_eq!(end.documents_read, CONNECTION_ITEMS);
    assert_eq!(
        problems,
        [(
            list[0].id.clone(),
            format!("Its list gave {n} items: the first {CONNECTION_ITEMS} were read.")
        )]
    );
    let calls = scripted.lock().unwrap().calls.clone();
    assert_eq!(calls.len(), 1 + CONNECTION_ITEMS);
    assert_eq!(
        calls.last().unwrap().1,
        json!({"id": format!("p{}", CONNECTION_ITEMS - 1)})
    );
}

#[test]
fn a_failing_call_fails_its_item_or_source_and_never_the_others() {
    let dir = Temp::new();
    let folder = bills(&dir.0);
    let (app, rx) = app(&dir.0);
    let scripted = connected(&app);
    app.dashboard_add_folder(folder.to_str().unwrap()).unwrap();
    scripted.lock().unwrap().failing = Some("p1".into());

    // A read that fails stores its item as failed, with why; the others are read.
    let prompts = Arc::new(AtomicUsize::new(0));
    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    let end = done(&refresh_events(&rx));
    assert_eq!(
        (end.sources_done, end.documents_read, end.documents_failed),
        (2, 3, 1)
    );
    let s = november(&app);
    let [failed] = &s.coverage.failed[..] else {
        panic!("{:?}", s.coverage.failed)
    };
    assert_eq!(
        failed.origin,
        Origin::Connection {
            server_id: SERVER.into(),
            item_id: "p1".into()
        }
    );
    assert!(
        failed.reason.contains("the page is locked"),
        "{}",
        failed.reason
    );
    // The folder's two files and the app's receipt: two receipts of one shop, one day and one
    // sum are two payments, as nothing shows they are one.
    assert_eq!(s.coverage.read, 3);
    assert_eq!(spent(&s, Category::Utilities), [usd("$64.99")]);
    assert_eq!(spent(&s, Category::Other), [usd("$36.80")]);

    // A list that fails keeps what was stored of the app, and the folder is still gone through.
    {
        let mut s = scripted.lock().unwrap();
        s.failing = None;
        s.list_fails = true;
    }
    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    let (end, problems) = ended(&rx);
    assert_eq!((end.sources_done, end.documents_unchanged), (2, 2));
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].1.contains("the workspace is unavailable"),
        "{problems:?}"
    );
    assert_eq!(november(&app).coverage.read, 3);

    // The failed item is read at the next refresh that reaches it.
    scripted.lock().unwrap().list_fails = false;
    app.dashboard_refresh_with_servers(script(prompts.clone()), servers(&scripted))
        .unwrap();
    let end = done(&refresh_events(&rx));
    assert_eq!((end.documents_read, end.documents_failed), (1, 0));
    let s = november(&app);
    assert!(s.coverage.failed.is_empty());
    assert_eq!(s.coverage.read, 4);
    assert_eq!(spent(&s, Category::Utilities), [usd("$129.98")]);
}

#[test]
fn a_read_that_fails_after_a_good_one_keeps_what_it_gave() {
    let dir = Temp::new();
    let (app, rx) = app(&dir.0);
    let scripted = connected(&app);
    app.dashboard_refresh_with_servers(script_free(), servers(&scripted))
        .unwrap();
    done(&refresh_events(&rx));
    // The page times out: the month stays as it was, and the page is listed with why.
    scripted.lock().unwrap().failing = Some("p1".into());
    app.dashboard_refresh_with_servers(script_free(), servers(&scripted))
        .unwrap();
    assert_eq!(done(&refresh_events(&rx)).documents_failed, 1);
    let s = november(&app);
    assert_eq!(spent(&s, Category::Utilities), [usd("$64.99")]);
    let [failed] = &s.coverage.failed[..] else {
        panic!("{:?}", s.coverage.failed)
    };
    assert!(
        failed.reason.contains("the page is locked") && failed.reason.contains("stays"),
        "{}",
        failed.reason
    );
    // Read again once it answers, its text unchanged.
    scripted.lock().unwrap().failing = None;
    app.dashboard_refresh_with_servers(script_free(), servers(&scripted))
        .unwrap();
    assert_eq!(done(&refresh_events(&rx)).documents_read, 1);
    let s = november(&app);
    assert!(s.coverage.failed.is_empty());
    assert_eq!(spent(&s, Category::Utilities), [usd("$64.99")]);
}

#[test]
fn a_stop_does_not_wait_for_a_call_that_hangs() {
    let dir = Temp::new();
    let (app, rx) = app(&dir.0);
    let scripted = connected(&app);
    scripted.lock().unwrap().list_wait = Some(Duration::from_secs(20));
    app.dashboard_refresh_with_servers(script_free(), servers(&scripted))
        .unwrap();
    thread::sleep(Duration::from_millis(200));
    let asked = Instant::now();
    app.dashboard_cancel().unwrap();
    let end = refresh_events(&rx).pop().unwrap();
    assert!(
        asked.elapsed() < Duration::from_secs(2),
        "{:?}",
        asked.elapsed()
    );
    // Cancelled, not a list that failed.
    assert!(
        matches!(
            &end,
            DashboardRefresh::Failed {
                cancelled: true,
                ..
            }
        ),
        "{end:?}"
    );
}

#[test]
fn a_refresh_after_a_stop_never_sends_a_call_beside_the_one_left_running() {
    let dir = Temp::new();
    let (app, rx) = app(&dir.0);
    let scripted = connected(&app);
    scripted.lock().unwrap().list_wait = Some(Duration::from_secs(2));
    let lists = |s: &Arc<Mutex<Scripted>>| {
        let s = s.lock().unwrap();
        (s.calls.iter())
            .filter(|(name, _)| name == "notion-list-pages")
            .count()
    };
    // Two stops and starts while the first list call hangs: the second refresh waits for that
    // call, and stops, without sending one of its own.
    for _ in 0..2 {
        app.dashboard_refresh_with_servers(script_free(), servers(&scripted))
            .unwrap();
        thread::sleep(Duration::from_millis(200));
        app.dashboard_cancel().unwrap();
        let end = refresh_events(&rx).pop().unwrap();
        assert!(
            matches!(
                &end,
                DashboardRefresh::Failed {
                    cancelled: true,
                    ..
                }
            ),
            "{end:?}"
        );
    }
    assert_eq!(lists(&scripted), 1);
    // Once the hung call ends, the next refresh's call goes, one at a time throughout.
    scripted.lock().unwrap().list_wait = None;
    let started = Instant::now();
    while scripted.lock().unwrap().active > 0 {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the call hangs"
        );
        thread::sleep(Duration::from_millis(20));
    }
    app.dashboard_refresh_with_servers(script_free(), servers(&scripted))
        .unwrap();
    done(&refresh_events(&rx));
    assert_eq!(lists(&scripted), 2);
    assert_eq!(scripted.lock().unwrap().most_active, 1);
}

#[test]
fn a_list_that_may_leave_items_out_removes_none_of_theirs() {
    let dir = Temp::new();
    let (app, rx) = app(&dir.0);
    let scripted = connected(&app);
    app.dashboard_refresh_with_servers(script_free(), servers(&scripted))
        .unwrap();
    done(&refresh_events(&rx));
    let both = november(&app).spent;
    let refresh = |rx: &Receiver<Event>| {
        app.dashboard_refresh_with_servers(script_free(), servers(&scripted))
            .unwrap();
        ended(rx).1
    };
    // The list gives p1 alone and says more follow: p2 may be on its next page.
    {
        let mut s = scripted.lock().unwrap();
        s.hidden = Some("p2".into());
        s.more = true;
    }
    let problems = refresh(&rx);
    assert!(
        problems
            .iter()
            .any(|(_, why)| why.contains("more items follow")),
        "{problems:?}"
    );
    assert_eq!(november(&app).spent, both);
    // p2 listed with no title: whether it is a money page is not known, so it is neither read
    // nor dropped.
    {
        let mut s = scripted.lock().unwrap();
        (s.hidden, s.more, s.untitled) = (None, false, Some("p2".into()));
    }
    let problems = refresh(&rx);
    assert!(
        problems.iter().any(|(_, why)| why.contains("no title")),
        "{problems:?}"
    );
    assert_eq!(november(&app).spent, both);
    // A whole list without p2: it is gone, and so are its entries.
    {
        let mut s = scripted.lock().unwrap();
        (s.hidden, s.untitled) = (Some("p2".into()), None);
    }
    let problems = refresh(&rx);
    assert!(problems.is_empty(), "{problems:?}");
    let s = november(&app);
    assert_ne!(s.spent, both);
    assert_eq!(spent(&s, Category::Utilities), [usd("$64.99")]);
}

#[test]
fn a_folder_past_the_files_one_pass_reads_is_read_whole_over_refreshes() {
    let dir = Temp::new();
    let folder = dir.0.join("many");
    fs::create_dir_all(&folder).unwrap();
    for i in 0..larch_agent::skills::ask_docs::MAX_FILES {
        fs::write(folder.join(format!("f{i:03}.txt")), "No sum.\n").unwrap();
    }
    // The last file by name, past the files one pass reads.
    let last = "Nimbrel Fiber invoice\n2026-11-04 Monthly service $64.99\n";
    fs::write(folder.join("z.txt"), last).unwrap();
    let (app, rx) = app(&dir.0);
    app.dashboard_add_folder(folder.to_str().unwrap()).unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    let (_, problems) = ended(&rx);
    assert!(problems[0].1.contains("starts with them"), "{problems:?}");
    assert_eq!(spent(&november(&app), Category::Utilities), []);
    // The next refresh starts with it, and goes round to the files before.
    app.dashboard_refresh_with(script_free()).unwrap();
    let (progress, _) = ended(&rx);
    assert_eq!(progress.documents_read, 1, "{progress:?}");
    assert_eq!(spent(&november(&app), Category::Utilities), [usd("$64.99")]);
}

#[test]
fn a_folder_past_the_files_one_pass_reads_keeps_what_it_read_of_the_rest() {
    let dir = Temp::new();
    let folder = dir.0.join("many");
    fs::create_dir_all(&folder).unwrap();
    for i in 0..larch_agent::skills::ask_docs::MAX_FILES {
        fs::write(folder.join(format!("f{i:03}.txt")), "No sum.\n").unwrap();
    }
    // The last file by name.
    let last = "Nimbrel Fiber invoice\n2026-11-04 Monthly service $64.99\n";
    fs::write(folder.join("z.txt"), last).unwrap();
    let (app, rx) = app(&dir.0);
    app.dashboard_add_folder(folder.to_str().unwrap()).unwrap();
    fs::remove_file(folder.join("f000.txt")).unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    done(&refresh_events(&rx));
    assert_eq!(spent(&november(&app), Category::Utilities), [usd("$64.99")]);
    // One more file, first by name: z.txt is past the files one pass reads, and keeps its line.
    fs::write(folder.join("a.txt"), "No sum.\n").unwrap();
    fs::write(folder.join("f000.txt"), "No sum.\n").unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    let (_, problems) = ended(&rx);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].1.contains("not read this time"), "{problems:?}");
    assert_eq!(spent(&november(&app), Category::Utilities), [usd("$64.99")]);
}

/// What the script made of November's fiber bills.
fn utilities(app: &App) -> Vec<Money> {
    spent(&november(app), Category::Utilities)
}

#[test]
fn a_hidden_folder_inside_another_source_keeps_its_entries() {
    let dir = Temp::new();
    let outer = dir.0.join("money");
    let inner = outer.join(".private");
    fs::create_dir_all(&inner).unwrap();
    let bill = inner.join("fiber.txt");
    fs::write(&bill, "Nimbrel Fiber\n2026-11-04 Monthly service $64.99\n").unwrap();
    let (app, rx) = app(&dir.0);
    // The outer folder is read last, and its walk passes over the hidden one.
    app.dashboard_add_folder(inner.to_str().unwrap()).unwrap();
    app.dashboard_add_folder(outer.to_str().unwrap()).unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    ended(&rx);
    assert_eq!(utilities(&app), [usd("$64.99")]);

    // A file neither finds any more is gone, whichever is read last.
    fs::remove_file(&bill).unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    ended(&rx);
    assert_eq!(november(&app).coverage.read, 0);
}

/// Linux: macOS and Windows take no such name.
#[cfg(target_os = "linux")]
#[test]
fn a_file_name_that_is_not_unicode_is_a_problem_and_not_the_end() {
    use std::os::unix::ffi::OsStrExt;
    let dir = Temp::new();
    let folder = bills(&dir.0);
    let odd = std::ffi::OsStr::from_bytes(b"relev\xe9.txt");
    // Too large to read, which the store keeps by the file's name.
    fs::write(folder.join(odd), vec![b'a'; (1 << 20) + 1]).unwrap();
    let (app, rx) = app(&dir.0);
    app.dashboard_add_folder(folder.to_str().unwrap()).unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    let (_, problems) = ended(&rx);
    assert_eq!(utilities(&app), [usd("$64.99")]);
    assert!(problems[0].1.contains("relev"), "{problems:?}");
}

#[test]
fn a_mailbox_cut_short_keeps_what_its_messages_gave() {
    let dir = Temp::new();
    let mbox = dir.0.join("inbox.mbox");
    let message = |n: u32| {
        format!(
            "From a@example.invalid Tue Nov 03 09:15:00 2026\nFrom: a@example.invalid\n\
             Message-ID: <m{n}@example.invalid>\nSubject: Bill {n}\n\n\
             Nimbrel Fiber\n2026-11-04 Monthly service $64.99\nThank you.\n\n"
        )
    };
    let whole = message(1) + &message(2) + &message(3);
    fs::write(&mbox, &whole).unwrap();
    let (app, rx) = app(&dir.0);
    app.dashboard_add_mail(mbox.to_str().unwrap()).unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    ended(&rx);
    assert_eq!(november(&app).coverage.kept, 3);

    // Inside the second message's last line, as while the file is copied.
    fs::write(&mbox, &whole[..message(1).len() + message(2).len() - 6]).unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    let (_, problems) = ended(&rx);
    assert_eq!(november(&app).coverage.kept, 3);
    assert!(
        problems[0].1.contains("ends inside a message"),
        "{problems:?}"
    );

    // A whole mailbox without the third message: its entry goes.
    fs::write(&mbox, message(1) + &message(2)).unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    ended(&rx);
    assert_eq!(november(&app).coverage.kept, 2);
}

#[test]
fn an_attachment_that_was_not_read_is_said() {
    let dir = Temp::new();
    let eml = dir.0.join("invoice.eml");
    fs::write(
        &eml,
        "From: a@example.invalid\r\nMessage-ID: <i@example.invalid>\r\n\
         Content-Type: multipart/mixed; boundary=b\r\n\r\n\
         --b\r\nContent-Type: text/plain\r\n\r\nYour invoice is attached.\r\n\
         --b\r\nContent-Type: application/pdf; name=invoice.pdf\r\n\
         Content-Disposition: attachment\r\n\r\n%PDF\r\n--b--\r\n",
    )
    .unwrap();
    let (app, rx) = app(&dir.0);
    app.dashboard_add_mail(eml.to_str().unwrap()).unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    let (_, problems) = ended(&rx);
    assert!(problems[0].1.contains("(1 here)"), "{problems:?}");
}

#[test]
fn removing_a_folder_leaves_none_of_its_statements_text_on_disk() {
    /// The files under `dir` that hold `text`.
    fn holding(dir: &Path, text: &str) -> Vec<PathBuf> {
        let mut found = Vec::new();
        for path in fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
            if path.is_dir() {
                found.extend(holding(&path, text));
            } else if String::from_utf8_lossy(&fs::read(&path).unwrap()).contains(text) {
                found.push(path);
            }
        }
        found
    }
    let dir = Temp::new();
    let docs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/agent/dashboard/docs");
    let (kept, gone) = (dir.0.join("kept"), dir.0.join("gone"));
    for (folder, pdf) in [
        (&kept, "bank-lanterhill-checking-2026-10.pdf"),
        (&gone, "bank-lanterhill-checking-2026-11.pdf"),
    ] {
        fs::create_dir(folder).unwrap();
        fs::copy(docs.join(pdf), folder.join("bank.pdf")).unwrap();
    }
    let (app, rx) = app(&dir.0);
    app.dashboard_add_folder(kept.to_str().unwrap()).unwrap();
    let list = app.dashboard_add_folder(gone.to_str().unwrap()).unwrap();
    app.dashboard_refresh_with(script_free()).unwrap();
    ended(&rx);
    let data = dir.0.join("data");
    assert_eq!(holding(&data, "LANTERHILL").len(), 2, "both are cached");
    app.dashboard_remove_source(&list[1].id).unwrap();
    assert_eq!(holding(&data, "LANTERHILL").len(), 1, "the other's stays");
}

#[test]
fn a_refresh_that_panics_says_it_ended() {
    let dir = Temp::new();
    let folder = bills(&dir.0);
    let (app, rx) = app(&dir.0);
    app.dashboard_add_folder(folder.to_str().unwrap()).unwrap();
    app.dashboard_refresh_with(|_: &str, _: &[String]| panic!("a bug"))
        .unwrap();
    let Some(DashboardRefresh::Failed { cancelled, .. }) = refresh_events(&rx).pop() else {
        panic!("no end");
    };
    assert!(!cancelled);
    app.dashboard_refresh_with(script_free()).unwrap();
    ended(&rx);
    assert_eq!(utilities(&app), [usd("$64.99")]);
}
