//! Schedules saved with older time zone data: an update brings newer data, which may move a zone's
//! clock change, and the schedules go on with nothing for the user to do.
use chrono::{DateTime, Duration, NaiveDate, NaiveTime, TimeZone, Utc};
use larch_task::{
    schedule::{EVERY_DAY, Policy, Schedule, occurrence_run_id},
    store::SqliteStore,
    types::{Command, CommandEnvelope, PlanningPolicy, SCHEMA_VERSION, WorkflowDefinition},
};

/// 7:00 in Paris in January.
fn day(n: i64) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 1, 1, 6, 0, 0).unwrap() + Duration::days(n)
}
fn definition() -> WorkflowDefinition {
    WorkflowDefinition {
        version: SCHEMA_VERSION,
        goal: "daily".into(),
        initial_graph: None,
        planning_policy: PlanningPolicy::Initial,
        grants: vec![],
        budgets: Default::default(),
        acceptance: vec![],
    }
}
/// A daily 7:00 in Paris whose first run is done, as a build with other time zone data left it: the
/// rule names that data, and the next occurrence is `moved` from where the installed data has it.
fn saved(tag: &str, moved: Duration) -> (SqliteStore, std::path::PathBuf) {
    let file = std::env::temp_dir().join(format!("larch-zone-{tag}-{}.sqlite", std::process::id()));
    let _ = std::fs::remove_file(&file);
    let mut s = SqliteStore::open(&file).unwrap();
    let rule = Schedule::Calendar {
        start: NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
        time: NaiveTime::from_hms_opt(7, 0, 0).unwrap(),
        timezone: chrono_tz::Europe::Paris,
        rule_revision: "2024a".into(),
        days: EVERY_DAY,
    };
    s.create_schedule("daily", &rule, Policy::default(), &definition(), day(0))
        .unwrap();
    s.enable_schedule("daily", 0, true, day(0)).unwrap();
    assert_eq!(started(&mut s, day(0)), [day(0)]);
    let changed = rusqlite::Connection::open(&file)
        .unwrap()
        .execute(
            "UPDATE schedules SET next_due=?1",
            [(day(1) + moved).to_rfc3339()],
        )
        .unwrap();
    assert_eq!(changed, 1);
    (s, file)
}
/// The occurrences a tick at `now` starts; each run ends at once.
fn started(s: &mut SqliteStore, now: DateTime<Utc>) -> Vec<DateTime<Utc>> {
    let mut out = Vec::new();
    for result in s.pump_due(now, 1024).unwrap() {
        for occurrence in result.outcome.unwrap() {
            let command = CommandEnvelope {
                id: "end".into(),
                expected_revision: 0,
                command: Command::Cancel,
            };
            s.execute(
                &occurrence_run_id("daily", occurrence.scheduled_at),
                &command,
            )
            .unwrap();
            out.push(occurrence.scheduled_at);
        }
    }
    out
}

#[test]
fn a_schedule_saved_with_other_time_zone_data_runs_every_day_once_and_on_time() {
    for (tag, moved) in [("same", 0), ("later", 1), ("earlier", -1)] {
        let (mut s, file) = saved(tag, Duration::hours(moved));
        let (mut ran, mut now) = (Vec::new(), day(0));
        while now < day(4) {
            now += Duration::minutes(10);
            for at in started(&mut s, now) {
                assert_eq!(at, now, "{tag}: on time");
                ran.push(at);
            }
        }
        assert_eq!(ran, [day(1), day(2), day(3), day(4)], "{tag}");
        assert!(s.missed_occurrences("daily", 10).unwrap().is_empty());
        // Turned off and on again, and edited with the version it was saved with.
        let record = s.list_schedules().unwrap().remove(0);
        let off = s
            .enable_schedule("daily", record.revision, false, now)
            .unwrap();
        s.enable_schedule("daily", off, true, now).unwrap();
        assert!(record.schedule.next_at_or_after(now).is_ok());
        assert_eq!(started(&mut s, day(5)), [day(5)], "{tag}");
        drop(s);
        let _ = std::fs::remove_file(file);
    }
}

/// Larch was closed when the time came by the older data, and opens after it.
#[test]
fn the_occurrence_the_older_data_put_elsewhere_still_runs_when_larch_opens_late() {
    for (tag, moved) in [("late-later", 1), ("late-earlier", -1)] {
        let (mut s, file) = saved(tag, Duration::hours(moved));
        let opened = day(1) + Duration::hours(3);
        assert_eq!(started(&mut s, opened), [day(1)], "{tag}");
        assert!(started(&mut s, opened + Duration::hours(1)).is_empty());
        assert_eq!(started(&mut s, day(2)), [day(2)], "{tag}");
        drop(s);
        let _ = std::fs::remove_file(file);
    }
}

/// Off at 7:00 and turned on at 7:30, with the older data's 8:00 stored: the day's run is over.
#[test]
fn turning_a_schedule_on_does_not_run_the_occurrence_newer_data_put_before() {
    let (mut s, file) = saved("on", Duration::hours(1));
    let revision = s.schedule_revision("daily").unwrap().unwrap();
    let off = s.enable_schedule("daily", revision, false, day(0)).unwrap();
    let on = day(1) + Duration::minutes(30);
    s.enable_schedule("daily", off, true, on).unwrap();
    assert!(started(&mut s, on).is_empty());
    assert_eq!(started(&mut s, day(2)), [day(2)]);
    drop(s);
    let _ = std::fs::remove_file(file);
}

/// The clock ran back into a missed span the older data dated: the newer data has none of its
/// occurrences before the new time, and the schedule still goes on.
#[test]
fn a_missed_span_dated_by_older_data_does_not_stop_a_clock_correction() {
    let (mut s, file) = saved("span", Duration::zero());
    rusqlite::Connection::open(&file)
        .unwrap()
        .execute(
            "INSERT INTO missed_occurrences VALUES('daily',?1,?2,3,'overlap')",
            [day(1) - Duration::hours(1), day(3) - Duration::hours(1)]
                .map(|at| at.to_rfc3339_opts(chrono::SecondsFormat::Nanos, true)),
        )
        .unwrap();
    rusqlite::Connection::open(&file)
        .unwrap()
        .execute(
            "UPDATE schedules SET next_due=?1,pumped_at=?1",
            [day(4).to_rfc3339()],
        )
        .unwrap();
    assert!(started(&mut s, day(1) - Duration::hours(2)).is_empty());
    assert!(s.missed_occurrences("daily", 10).unwrap().is_empty());
    assert_eq!(started(&mut s, day(1)), [day(1)]);
    drop(s);
    let _ = std::fs::remove_file(file);
}
