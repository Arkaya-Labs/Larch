//! The dashboard's core with a scripted extractor (no model): its sources, a refresh's events
//! and store, an unchanged folder read once, a cancel, and the refusal without a model. Payees,
//! accounts, people and files are invented.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    time::{Duration, Instant},
};

use chrono::NaiveDate;
use larch_agent::ledger::{Category, Money, Summary, store};
use larch_app::{
    App, Event,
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
    assert_eq!(Path::new(&list[0].path), folder.canonicalize().unwrap());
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
