use chrono::{TimeZone, Utc};
use larch_task::{
    schedule::{Policy, Schedule, occurrence_run_id},
    store::SqliteStore,
    types::{
        Attempt, Command, CommandEnvelope, PlanningPolicy, RunStatus, SCHEMA_VERSION,
        WorkflowDefinition,
    },
};
use std::collections::BTreeMap;

/// A schedule is deleted only at the revision shown and once every run it started is settled;
/// it then starts nothing again, and the runs it started stay until they are deleted too.
#[test]
fn a_deleted_schedule_starts_nothing_and_leaves_its_settled_runs() {
    let file = std::env::temp_dir().join(format!(
        "larch-delete-{}-{}.sqlite",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let now = Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
    let definition = WorkflowDefinition {
        version: SCHEMA_VERSION,
        goal: "schedule".into(),
        initial_graph: None,
        planning_policy: PlanningPolicy::Initial,
        grants: vec![],
        budgets: BTreeMap::new(),
        acceptance: vec![],
    };
    let mut s = SqliteStore::open(&file).unwrap();
    let every_minute = Schedule::Interval {
        anchor: now,
        seconds: 60,
    };
    s.create_schedule("s", &every_minute, Policy::default(), &definition, now)
        .unwrap();
    s.enable_schedule("s", 0, true, now).unwrap();
    assert_eq!(s.pump_due(now, 10).unwrap().len(), 1);
    let run = occurrence_run_id("s", now);
    assert!(s.get(&run).unwrap().is_some());
    // Its run has not settled.
    let shown = s.schedule_revision("s").unwrap().unwrap();
    assert_eq!(
        s.delete_schedule("s", shown),
        Err("a run of this schedule is still unfinished".into())
    );
    assert!(s.delete_run(&run).is_err());
    let revision = s.get(&run).unwrap().unwrap().revision;
    s.execute(
        &run,
        &CommandEnvelope {
            id: "cancel".into(),
            expected_revision: revision,
            command: Command::Cancel,
        },
    )
    .unwrap();
    assert_eq!(s.get(&run).unwrap().unwrap().status, RunStatus::Cancelled);
    // The schedule still holds its settled run, and a revision not shown is refused.
    assert!(s.delete_run(&run).is_err());
    assert_eq!(
        s.delete_schedule("s", shown - 1),
        Err("unknown schedule or stale revision".into())
    );
    s.delete_schedule("s", shown).unwrap();
    assert!(s.list_schedules().unwrap().is_empty());
    assert!(s.missed_occurrences("s", 10).unwrap().is_empty());
    let later = now + chrono::Duration::minutes(5);
    assert!(s.pump_due(later, 10).unwrap().is_empty());
    assert!(s.delete_schedule("s", shown).is_err());
    // Its run stays, and goes on its own once deleted.
    assert!(s.get(&run).unwrap().is_some());
    s.delete_run(&run).unwrap();
    assert!(s.get(&run).unwrap().is_none());
    drop(s);
    let _ = std::fs::remove_file(file);
}

/// A run a failed step parked does not keep its schedule: it stays as a run of its own, which the
/// user can still retry, stop and delete.
#[test]
fn a_schedule_with_a_parked_run_can_be_deleted_and_the_run_still_retried() {
    let file =
        std::env::temp_dir().join(format!("larch-delete-parked-{}.sqlite", std::process::id()));
    let _ = std::fs::remove_file(&file);
    let now = Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
    let definition = WorkflowDefinition {
        version: SCHEMA_VERSION,
        goal: "schedule".into(),
        initial_graph: None,
        planning_policy: PlanningPolicy::Initial,
        grants: vec![],
        budgets: BTreeMap::new(),
        acceptance: vec![],
    };
    let mut s = SqliteStore::open(&file).unwrap();
    let policy = Policy {
        overlap: larch_task::schedule::Overlap::Queue { max_queued: 1 },
        ..Policy::default()
    };
    s.create_schedule("s", &Schedule::Once { at: now }, policy, &definition, now)
        .unwrap();
    s.enable_schedule("s", 0, true, now).unwrap();
    assert_eq!(s.pump_due(now, 10).unwrap().len(), 1);
    let run = occurrence_run_id("s", now);
    let step = |s: &mut SqliteStore, revision, command| {
        let id = format!("c{revision}");
        s.execute(
            &run,
            &CommandEnvelope {
                id,
                expected_revision: revision,
                command,
            },
        )
        .map(|reply| reply.status)
    };
    let attempt = |epoch| Attempt {
        iteration: None,
        id: format!("a{epoch}"),
        node_id: "__planning__".into(),
        epoch,
    };
    // Planning fails before the start is claimed, so its outbox row is still open.
    step(
        &mut s,
        0,
        Command::StartAttempt {
            attempt: attempt(1),
        },
    )
    .unwrap();
    let failure = Command::FailAttempt {
        attempt_id: "a1".into(),
        epoch: 1,
        reason: "no network".into(),
    };
    assert_eq!(step(&mut s, 1, failure), Ok(RunStatus::Waiting));
    let shown = s.schedule_revision("s").unwrap().unwrap();
    s.delete_schedule("s", shown).unwrap();
    assert_eq!(step(&mut s, 2, Command::Resume), Ok(RunStatus::Ready));
    let again = CommandEnvelope {
        id: "again".into(),
        expected_revision: 3,
        command: Command::StartAttempt {
            attempt: attempt(2),
        },
    };
    s.claim_scheduled_start_once(&format!("start:{run}"), &again)
        .unwrap();
    assert_eq!(step(&mut s, 4, Command::Cancel), Ok(RunStatus::Cancelled));
    s.delete_run(&run).unwrap();
    assert!(s.list().unwrap().is_empty());
    assert!(s.pending_outbox(10).unwrap().is_empty());
    drop(s);
    let _ = std::fs::remove_file(file);
}
