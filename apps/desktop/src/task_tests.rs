//! The service-card projection; the model's own tests live in tasks_model_tests.rs.
use crate::tasks::project;
use crate::tasks_model::Category;

fn card(section: &str, status: &str) -> larch_app::task::TaskCard {
    serde_json::from_value(serde_json::json!({
        "version": 1, "runId": "run", "revision": 3, "section": section, "status": status,
        "definition": {"version": 1, "goal": "Find evidence", "planning_policy": "adaptive"},
    }))
    .unwrap()
}

/// A step cut off by a restart has no failure in the core, and its run waits on nothing: Retry is
/// what moves it.
#[test]
fn an_interrupted_step_is_offered_retry() {
    let mut c = card("needsYou", "waiting");
    assert!(!project(c.clone()).can_retry());
    c.interrupted = true;
    assert!(project(c).can_retry());
}

/// Saying no completes the step with the service's record of it. The step was not done, and the
/// record is not something to read.
#[test]
fn a_rejected_action_reads_as_said_no_to() {
    use crate::tasks_model::StepState;
    let record = r#"{"decision":"rejected","request_id":"send:1"}"#;
    let mut c = card("history", "succeeded");
    c.started_steps = vec!["draft".into(), "send".into()];
    c.completed_steps = c.started_steps.clone();
    c.step_results = [
        ("draft".into(), r#"{"decision":"rejected"}"#.into()),
        ("send".into(), record.into()),
    ]
    .into();
    c.result = Some(record.into());
    let run = project(c);
    assert_eq!(run.step_state("send"), StepState::Skipped);
    let said = "You said no, so this was not done.";
    assert_eq!(run.results["send"], said);
    assert_eq!(run.result.as_deref(), Some(said));
    // Only the service's own record counts; a step may answer in JSON.
    assert_eq!(run.step_state("draft"), StepState::Done);
    assert_eq!(run.results["draft"], r#"{"decision":"rejected"}"#);
}

#[test]
fn a_card_keeps_the_service_section_and_maps_status_and_planning_by_name() {
    // The section is the service's, even where the model would have put the status elsewhere.
    let record = project(card("needsYou", "paused"));
    assert_eq!(
        (
            record.category,
            record.status.as_str(),
            record.planning.as_str()
        ),
        (Category::NeedsYou, "paused", "adaptive")
    );
    for (status, key) in [
        ("ready", "ready"),
        ("running", "running"),
        ("waiting", "waiting"),
        ("succeeded", "succeeded"),
        ("failed", "failed"),
        ("cancelled", "cancelled"),
    ] {
        assert_eq!(project(card("running", status)).status, key);
    }
    assert_eq!(
        project(card("history", "failed")).category,
        Category::History
    );
}
