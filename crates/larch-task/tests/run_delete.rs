//! Deleting a settled run: what goes with it, and what still refuses it.
use larch_task::{
    execution::{ActivityDescriptor, BudgetedChildSpawnRequest, ChildSpawnRequest, ExecutionPlan},
    graph::{Graph, Node, NodeKind},
    store::SqliteStore,
    types::{
        Attempt, Command, CommandEnvelope, PlanningPolicy, RunState, SCHEMA_VERSION,
        WorkflowDefinition,
    },
};

fn run(id: &str) -> RunState {
    let node = Node {
        when: None,
        optional: vec![],
        id: "step".into(),
        depends_on: vec![],
        kind: NodeKind::Activity,
        inputs: Default::default(),
        outputs: Default::default(),
    };
    RunState::new(
        id.into(),
        WorkflowDefinition {
            version: SCHEMA_VERSION,
            goal: "compare the prices of two shops".into(),
            initial_graph: Some(Graph { nodes: vec![node] }),
            planning_policy: PlanningPolicy::Disabled,
            grants: vec![],
            budgets: [("model_tokens".to_string(), 50)].into(),
            acceptance: vec![],
        },
    )
    .unwrap()
}
fn start(id: &str) -> CommandEnvelope {
    let attempt = Attempt {
        iteration: None,
        id: id.into(),
        node_id: "step".into(),
        epoch: 1,
    };
    command(id, 0, Command::StartAttempt { attempt })
}
fn command(id: &str, expected_revision: u64, command: Command) -> CommandEnvelope {
    CommandEnvelope {
        id: id.into(),
        expected_revision,
        command,
    }
}

/// A run whose step asked a helper, both on one budget and the helper's step cut off with its
/// usage unknown: once both are settled, deleting the run leaves no row of either.
#[test]
fn deleting_a_settled_run_takes_its_settled_helpers_and_every_row_of_them() {
    let file = std::env::temp_dir().join(format!("larch-run-delete-{}.sqlite", std::process::id()));
    let _ = std::fs::remove_file(&file);
    let mut s = SqliteStore::open(&file).unwrap();
    let db = rusqlite::Connection::open(&file).unwrap();
    s.create_idempotent("create", &run("other")).unwrap();
    s.create_idempotent("create", &run("parent")).unwrap();
    // As a schedule deleted since left it: the start it was claimed by.
    db.execute(
        "INSERT INTO task_outbox(id,kind,payload,delivered) VALUES('start:parent','start','parent',1)",
        [],
    )
    .unwrap();
    s.dispatch_budgeted("parent", &start("ask"), 10, 1).unwrap();
    s.spawn_child_and_wait_budgeted(&BudgetedChildSpawnRequest {
        spawn: ChildSpawnRequest {
            parent_id: "parent".into(),
            expected_revision: 1,
            command_id: "spawn".into(),
            parent_attempt_id: "ask".into(),
            parent_epoch: 1,
            expected_graph_revision: 0,
            child: run("helper"),
            plan: ExecutionPlan {
                graph_revision: 0,
                activities: [(
                    "step".to_string(),
                    ActivityDescriptor {
                        kind: "script".into(),
                        payload: serde_json::Value::Null,
                    },
                )]
                .into(),
            },
        },
        used: 4,
        usage_receipt: "measured".into(),
    })
    .unwrap();
    s.message_child("parent", "helper", "hint", "look at the second shop")
        .unwrap();
    s.dispatch_budgeted("helper", &start("look"), 10, 1)
        .unwrap();
    // The helper reads something; then the parent is stopped, and the helper with it.
    let effect = Command::RecordIntent {
        effect_id: "read".into(),
        attempt_id: "look".into(),
        epoch: 1,
        operation_digest: "sha256:abc".into(),
    };
    s.execute("helper", &command("read", 1, effect)).unwrap();
    s.execute("parent", &command("stop", 2, Command::Cancel))
        .unwrap();
    let refused = s.delete_run("parent").unwrap_err();
    assert!(refused.contains("helper"), "{refused}");
    let revision = s.get("helper").unwrap().unwrap().revision;
    let settle = Command::ReconcileEffect {
        effect_id: "read".into(),
        receipt: None,
    };
    s.execute("helper", &command("settle", revision, settle))
        .unwrap();
    // The helper goes with its run only, and says so.
    let refused = s.delete_run("helper").unwrap_err();
    assert!(refused.contains("helper of another run"), "{refused}");
    s.delete_run("parent").unwrap();
    let left: Vec<String> = s.list().unwrap().into_iter().map(|r| r.id).collect();
    assert_eq!(left, ["other"]);
    let tables: Vec<String> = db
        .prepare("SELECT name FROM sqlite_schema WHERE type='table'")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    for table in tables {
        let expected = match table.as_str() {
            "runs" | "commands" | "storage_policy" => 1,
            _ => 0,
        };
        let rows: i64 = db
            .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
            .unwrap();
        assert_eq!(rows, expected, "{table}");
    }
    drop((s, db));
    let _ = std::fs::remove_file(file);
}
