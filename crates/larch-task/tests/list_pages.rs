use larch_task::{
    graph::{Graph, Node, NodeKind},
    host::{self, Action, LIST_PREVIEW, MAX_FRAME},
    ipc::Client,
    runtime::ActorHandle,
    store::{SqliteStore, database_path},
    types::{
        Decision, Effect, EffectStatus, PlanningPolicy, RunState, RunStatus, SCHEMA_VERSION,
        WorkflowDefinition,
    },
};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

fn run(id: &str) -> RunState {
    let definition = WorkflowDefinition {
        version: SCHEMA_VERSION,
        goal: "compare the prices of two shops".into(),
        initial_graph: None,
        planning_policy: PlanningPolicy::Initial,
        grants: vec![],
        budgets: BTreeMap::new(),
        acceptance: vec![],
    };
    RunState::new(id.into(), definition).unwrap()
}
/// A data folder whose store holds `runs` as the reducer writes them.
fn saved(tag: &str, runs: &[RunState]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("larch-list-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    host::runtime_dir(&dir).unwrap();
    let mut store = SqliteStore::open(database_path(&dir)).unwrap();
    let db = rusqlite::Connection::open(database_path(&dir)).unwrap();
    for saved in runs {
        store.create(&run(&saved.id)).unwrap();
        let state = serde_json::to_string(saved).unwrap();
        db.execute(
            "UPDATE runs SET state=?1 WHERE id=?2",
            (state, saved.id.as_str()),
        )
        .unwrap();
    }
    dir
}
/// What `ask` gets from the real service on `dir`, which then ends well.
fn served<T>(dir: &Path, ask: impl FnOnce(&Client) -> T) -> T {
    let target = dir.to_owned();
    let server = std::thread::spawn(move || host::serve(&target));
    let deadline = Instant::now() + Duration::from_secs(10);
    let client = loop {
        match Client::connect(dir) {
            Ok(client) => break client,
            Err(error) if Instant::now() > deadline => panic!("service never listened: {error}"),
            Err(_) => std::thread::sleep(Duration::from_millis(20)),
        }
    };
    let answer = ask(&client);
    client.shutdown().unwrap();
    server.join().unwrap().unwrap();
    let _ = std::fs::remove_dir_all(dir);
    answer
}
fn page(actor: &ActorHandle, offset: usize, after: Option<&str>) -> Vec<RunState> {
    let after = after.map(Into::into);
    let (reply, _) = host::handle(actor, Action::ListPage { offset, after }, false, false);
    assert!(serde_json::to_vec(&reply).unwrap().len() <= MAX_FRAME);
    serde_json::from_value(reply.result.unwrap()).unwrap()
}

/// Eight steps of eight page reads each, 16,000 bytes a page: more than a frame of receipts.
#[test]
fn a_run_that_read_many_pages_hides_neither_itself_nor_the_others() {
    let mut research = run("research");
    let line = "\"Prices rose again,\" the paper said on Tuesday, according to three people.\n";
    let text: String = line.chars().cycle().take(16_000).collect();
    let read = serde_json::json!({"url": "https://example.com", "text": text}).to_string();
    let receipt = serde_json::json!({"result": {"Ok": read}, "untrusted": true}).to_string();
    for n in 0..64 {
        research.effects.insert(
            format!("activity:attempt-{}:{}", n / 8, n % 8),
            Effect {
                attempt_id: format!("attempt-{}", n / 8),
                operation_digest: "d".repeat(64),
                status: EffectStatus::Completed {
                    receipt: receipt.clone(),
                },
            },
        );
    }
    research.status = RunStatus::Succeeded;
    let answer = "The second shop is cheaper. ".repeat(200);
    research
        .node_results
        .insert("compare".into(), answer.clone());
    research.result = Some(answer.clone());
    assert!(serde_json::to_vec(&research).unwrap().len() > MAX_FRAME);
    let dir = saved("reads", &[run("a-note"), research, run("z-note")]);
    let (listed, one) = served(&dir, |client| (client.list(), client.get("research")));
    let listed = listed.unwrap();
    let ids: Vec<&str> = listed.iter().map(|run| run.id.as_str()).collect();
    assert_eq!(ids, ["a-note", "research", "z-note"]);
    // The list has the answer the card shows, and `Get` the steps' results whole.
    assert_eq!(listed[1].result.as_ref(), Some(&answer));
    assert_eq!(listed[1].effects.len(), 64);
    let one = one.unwrap().unwrap();
    assert_eq!(one.node_results["compare"], answer);
    assert_eq!(one.effects.len(), 64);
}

/// Whatever part of a run is long, its page fits a frame and shows the text the user must approve
/// whole; one with no room at all comes without its digest, so it cannot be approved unseen.
#[test]
fn a_run_long_in_any_part_lists_and_its_approval_is_never_cut() {
    let long = "x".repeat(2 * MAX_FRAME);
    let decision = |scope: &str| Decision {
        node_id: "send".into(),
        action_digest: "sha256:abc".into(),
        scope: scope.into(),
        expires_at: 1,
        grant_generation: 0,
        approved: None,
    };
    let mut result = run("a-result");
    result.result = Some(long.clone());
    let mut goal = run("b-goal");
    goal.definition.goal = long.clone();
    let mut graph = run("c-graph");
    graph.graph = Some(Graph {
        nodes: (0..20_000)
            .map(|n| Node {
                when: None,
                optional: vec![],
                id: format!("step-{n}"),
                depends_on: vec![],
                kind: NodeKind::Activity,
                inputs: Default::default(),
                outputs: Default::default(),
            })
            .collect(),
    });
    let mut asks = run("d-asks");
    let scope = "send \"the prices\" to the first shop\n".repeat(20_000);
    asks.result = Some(long.clone());
    asks.partials = [("step".into(), vec![long.clone()])].into();
    asks.decisions = [
        ("answered".into(), decision(&long)),
        ("open".into(), decision(&scope)),
    ]
    .into();
    asks.waiting_decision = Some("open".into());
    let mut huge = run("e-huge");
    huge.decisions = [("open".into(), decision(&long))].into();
    huge.waiting_decision = Some("open".into());
    let dir = saved("parts", &[result, goal, graph, asks, huge, run("z-note")]);
    let actor = ActorHandle::start(database_path(&dir), 4).unwrap();
    let mut listed: Vec<RunState> = Vec::new();
    loop {
        let next = page(
            &actor,
            listed.len(),
            listed.last().map(|run| run.id.as_str()),
        );
        if next.is_empty() {
            break;
        }
        listed.extend(next);
    }
    let ids: Vec<&str> = listed.iter().map(|run| run.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "a-result", "b-goal", "c-graph", "d-asks", "e-huge", "z-note"
        ]
    );
    let cut = listed[0].result.as_ref().unwrap();
    assert!(cut.starts_with("xxx") && cut.ends_with("(cut here: too long to list)"));
    assert_eq!(listed[3].decisions["open"], decision(&scope));
    let unseen = &listed[4].decisions["open"];
    assert!(unseen.scope.contains("too long to show"));
    assert!(unseen.action_digest.is_empty());
    actor.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

/// The client learns that an answer does not fit, whatever it asked, and the service goes on.
#[test]
fn an_answer_past_a_frame_is_an_error_that_says_so() {
    let mut long = run("long");
    long.result = Some("x".repeat(2 * MAX_FRAME));
    let dir = saved("frame", &[long, run("note")]);
    let (one, other) = served(&dir, |client| (client.get("long"), client.get("note")));
    let error = one.unwrap_err();
    assert!(error.contains("too long to send"), "{error}");
    assert!(other.unwrap().is_some());
}

/// A run deleted between two pages moves the rest up by one: asked by the last run's id, the next
/// page still starts right after it. A client that sends an offset only is still answered.
#[test]
fn a_run_deleted_between_two_pages_hides_no_other() {
    let runs: Vec<RunState> = (0..6)
        .map(|n| {
            let mut run = run(&format!("run-{n}"));
            run.status = RunStatus::Succeeded;
            // Two of them fill a page.
            run.result = Some("x".repeat(host::LIST_BUDGET / 2 - 2000));
            run
        })
        .collect();
    let dir = saved("deleted", &runs);
    let actor = ActorHandle::start(database_path(&dir), 4).unwrap();
    let ids = |runs: Vec<RunState>| runs.into_iter().map(|run| run.id).collect::<Vec<_>>();
    assert_eq!(ids(page(&actor, 0, None)), ["run-0", "run-1"]);
    assert_eq!(ids(page(&actor, 2, None)), ["run-2", "run-3"]);
    actor.delete_run("run-0".into()).unwrap();
    assert_eq!(ids(page(&actor, 2, Some("run-1"))), ["run-2", "run-3"]);
    let old = serde_json::from_str(r#"{"type":"list_page","offset":1}"#).unwrap();
    let reply = host::handle(&actor, old, false, false).0.result.unwrap();
    assert_eq!(
        ids(serde_json::from_value(reply).unwrap()),
        ["run-2", "run-3"]
    );
    actor.shutdown().unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

/// Forty runs of three 20 KB step results: about 2.4 MB whole, past a frame in one `List`;
/// `ListPage` answers each page inside a frame, every run once, results cut to a preview.
#[test]
fn a_long_history_lists_in_pages_inside_a_frame() {
    let dir = std::env::temp_dir().join(format!("larch-list-pages-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tasks.sqlite");
    let mut store = SqliteStore::open(&path).unwrap();
    let mut runs = Vec::new();
    for i in 0..40 {
        let def = WorkflowDefinition {
            version: SCHEMA_VERSION,
            goal: "goal".into(),
            initial_graph: None,
            planning_policy: PlanningPolicy::Initial,
            grants: vec![],
            budgets: BTreeMap::new(),
            acceptance: vec![],
        };
        let run = RunState::new(format!("run-{i:02}"), def).unwrap();
        store.create(&run).unwrap();
        runs.push(run);
    }
    drop(store);
    // The results finished steps leave, written as the reducer stores them.
    let db = rusqlite::Connection::open(&path).unwrap();
    for mut run in runs {
        for step in ["a", "b", "c"] {
            run.node_results.insert(step.into(), "é".repeat(10_000));
        }
        let state = serde_json::to_string(&run).unwrap();
        db.execute("UPDATE runs SET state = ?1 WHERE id = ?2", (state, &run.id))
            .unwrap();
    }
    drop(db);
    let actor = ActorHandle::start(&path, 4).unwrap();
    let whole = host::handle(&actor, Action::List, false, false)
        .0
        .result
        .unwrap();
    assert!(serde_json::to_vec(&whole).unwrap().len() > MAX_FRAME);
    let mut seen = Vec::new();
    loop {
        let (reply, _) = host::handle(
            &actor,
            Action::ListPage {
                offset: seen.len(),
                after: None,
            },
            false,
            false,
        );
        let bytes = serde_json::to_vec(&reply).unwrap();
        assert!(bytes.len() < MAX_FRAME, "{} bytes", bytes.len());
        let page: Vec<RunState> = serde_json::from_value(reply.result.unwrap()).unwrap();
        if page.is_empty() {
            break;
        }
        seen.extend(page);
    }
    assert_eq!(seen.len(), 40);
    assert_eq!(seen[39].id, "run-39");
    assert_eq!(seen[0].node_results["a"].chars().count(), LIST_PREVIEW);
}
