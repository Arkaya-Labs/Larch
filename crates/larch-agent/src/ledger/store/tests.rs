//! The store on disk: refreshes that read only what changed, readers whose results do not fit,
//! corrupt lines, files only the user may read, and writes cut short by a crash. Sources, payees
//! and texts are invented.

use std::cell::RefCell;

use chrono::TimeZone;
use tempfile::TempDir;

use super::*;
use crate::ledger::{Category, Coverage, Kind, Money, Source};

/// The SHA-256 of `text`, as a reader of it finds it.
fn sha(text: &str) -> String {
    larch::bench::hex(&larch::bench::sha256(text.as_bytes()))
}

fn file(name: &str) -> Origin {
    Origin::File {
        path: format!("statements/{name}.txt").into(),
    }
}

fn seen(name: &str, text: &str) -> Seen {
    Seen {
        origin: file(name),
        sha256: Some(sha(text)),
    }
}

fn at(hour: u32) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 12, 8, hour, 0, 0).unwrap()
}

/// The charge on `line` of the source `origin` with text `sha256`.
fn charge(origin: &Origin, sha256: &str, line: u32, minor: i64) -> Entry {
    let source = Source {
        origin: origin.clone(),
        sha256: sha256.into(),
        line,
        page: None,
        quote: format!("10/0{line} CORNER GROCER ${minor}"),
    };
    // A payee of each source's own, so no two sources share a charge (`summarize`).
    let payee = match origin {
        Origin::File { path } => format!("Grocer of {}", path.display()),
        other => format!("Grocer of {other:?}"),
    };
    Entry {
        id: EntryId::of(&source, Kind::Charge),
        kind: Kind::Charge,
        payee,
        amount: Money {
            minor,
            currency: "USD".parse().unwrap(),
        },
        date: NaiveDate::from_ymd_opt(2026, 10, line).unwrap(),
        due: None,
        category: Category::Food,
        source,
    }
}

/// What the synthetic reader finds in a source: two charges, whose amounts follow its text.
fn read_one(origin: &Origin, sha256: &str) -> Read {
    let minor = i64::from(sha256.as_bytes()[0]);
    Read {
        entries: vec![
            charge(origin, sha256, 1, minor),
            charge(origin, sha256, 2, minor + 1),
        ],
        dropped: vec![Dropped {
            origin: origin.clone(),
            line: Some(3),
            reason: "the amount is not on the cited line".into(),
        }],
    }
}

/// A reader that reads every source it is given, and the sources it was given.
fn reader(
    asked: &RefCell<Vec<Origin>>,
) -> impl FnOnce(&[(Origin, String)]) -> Vec<Result<Read, String>> {
    move |stale: &[(Origin, String)]| {
        asked
            .borrow_mut()
            .extend(stale.iter().map(|(o, _)| o.clone()));
        (stale.iter())
            .map(|(o, sha256)| Ok(read_one(o, sha256)))
            .collect()
    }
}

/// A store in a new folder with the sources a, b and c read at 9:00.
fn three() -> (TempDir, Store) {
    let data = tempfile::tempdir().unwrap();
    let mut store = Store::open(data.path()).unwrap();
    let asked = RefCell::default();
    let seen = [seen("a", "A1"), seen("b", "B1"), seen("c", "C1")];
    let done = store.refresh(&seen, at(9), reader(&asked)).unwrap();
    assert_eq!(done.read, 3);
    (data, store)
}

/// What a reader gives for the one source it is given.
type Reply = Box<dyn Fn(&Origin, &str) -> Vec<Result<Read, String>>>;

fn reply(f: impl Fn(&Origin, &str) -> Vec<Result<Read, String>> + 'static) -> Reply {
    Box::new(f)
}

fn files(data: &TempDir) -> (Vec<u8>, Vec<u8>) {
    let dir = data.path().join(DIR);
    (
        fs::read(dir.join(ENTRIES)).unwrap(),
        fs::read(dir.join(SOURCES)).unwrap(),
    )
}

fn origins(store: &Store) -> Vec<Origin> {
    store.sources().iter().map(|r| r.origin.clone()).collect()
}

#[test]
fn an_empty_store_reads_and_writes_nothing() {
    let data = tempfile::tempdir().unwrap();
    let mut store = Store::open(data.path()).unwrap();
    assert!(store.entries().is_empty() && store.sources().is_empty() && store.torn().is_empty());
    let done = store
        .refresh(&[], at(9), |_| panic!("nothing to read"))
        .unwrap();
    assert_eq!(done, Refreshed::default());
    assert!(!data.path().join(DIR).exists());
    let day = NaiveDate::from_ymd_opt(2026, 10, 1).unwrap();
    let summary = store.summary(day, day);
    assert!(summary.spent.is_empty() && summary.income.amounts.is_empty());
    assert_eq!(summary.coverage, Coverage::default());
}

#[test]
fn a_refresh_is_kept_for_the_user_alone_and_reads_back() {
    let (data, store) = three();
    let again = Store::open(data.path()).unwrap();
    assert_eq!(again.entries(), store.entries());
    assert_eq!(again.sources(), store.sources());
    assert_eq!(again.entries().len(), 6);
    let (_, sources) = files(&data);
    // A record a line, after the list's opening bracket.
    let text = String::from_utf8(sources).unwrap();
    assert_eq!(text.lines().count(), 5, "{text}");
    assert!(
        text.lines().nth(2).unwrap().contains("statements/b.txt"),
        "{text}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let dir = data.path().join(DIR);
        assert_eq!(mode(&dir), 0o700);
        assert_eq!(mode(&dir.join(ENTRIES)), 0o600);
        assert_eq!(mode(&dir.join(SOURCES)), 0o600);
    }
}

#[test]
fn a_refresh_reads_what_changed_and_keeps_the_rest() {
    struct Case {
        name: &'static str,
        seen: Vec<Seen>,
        /// What the reader fails on, and why.
        fails: Option<&'static str>,
        asked: Vec<&'static str>,
        done: Refreshed,
        after: Vec<&'static str>,
    }
    let unreachable = |name| Seen {
        origin: file(name),
        sha256: None,
    };
    let cases = [
        Case {
            name: "nothing changed",
            seen: vec![seen("a", "A1"), seen("b", "B1"), seen("c", "C1")],
            fails: None,
            asked: vec![],
            done: Refreshed {
                skipped: 3,
                ..Refreshed::default()
            },
            after: vec!["a", "b", "c"],
        },
        Case {
            name: "one of three changed",
            seen: vec![seen("a", "A1"), seen("b", "B2"), seen("c", "C1")],
            fails: None,
            asked: vec!["b"],
            done: Refreshed {
                read: 1,
                skipped: 2,
                ..Refreshed::default()
            },
            after: vec!["a", "b", "c"],
        },
        Case {
            name: "one is gone",
            seen: vec![seen("a", "A1"), seen("c", "C1")],
            fails: None,
            asked: vec![],
            done: Refreshed {
                skipped: 2,
                removed: 1,
                ..Refreshed::default()
            },
            after: vec!["a", "c"],
        },
        Case {
            name: "one is new",
            seen: vec![
                seen("a", "A1"),
                seen("d", "D1"),
                seen("b", "B1"),
                seen("c", "C1"),
            ],
            fails: None,
            asked: vec!["d"],
            done: Refreshed {
                read: 1,
                skipped: 3,
                ..Refreshed::default()
            },
            after: vec!["a", "b", "c", "d"],
        },
        Case {
            name: "one cannot be had now: kept as last read",
            seen: vec![seen("a", "A1"), unreachable("b"), seen("c", "C1")],
            fails: None,
            asked: vec![],
            done: Refreshed {
                skipped: 3,
                ..Refreshed::default()
            },
            after: vec!["a", "b", "c"],
        },
        Case {
            name: "one changed and its read failed: it keeps its last good read",
            seen: vec![seen("a", "A1"), seen("b", "B2"), seen("c", "C1")],
            fails: Some("the reader stopped"),
            asked: vec!["b"],
            done: Refreshed {
                failed: 1,
                skipped: 2,
                ..Refreshed::default()
            },
            after: vec!["a", "b", "c"],
        },
        Case {
            name: "one is new and its read failed",
            seen: vec![
                seen("a", "A1"),
                seen("d", "D1"),
                seen("b", "B1"),
                seen("c", "C1"),
            ],
            fails: Some("the reader stopped"),
            asked: vec!["d"],
            done: Refreshed {
                failed: 1,
                skipped: 3,
                ..Refreshed::default()
            },
            after: vec!["a", "b", "c", "d"],
        },
    ];
    for case in cases {
        let (data, mut store) = three();
        let before = store.entries().to_vec();
        let asked = RefCell::new(Vec::new());
        let read = |stale: &[(Origin, String)]| -> Vec<Result<Read, String>> {
            asked
                .borrow_mut()
                .extend(stale.iter().map(|(o, _)| o.clone()));
            (stale.iter())
                .map(|(o, sha256)| match case.fails {
                    Some(why) => Err(why.to_owned()),
                    None => Ok(read_one(o, sha256)),
                })
                .collect()
        };
        let done = store.refresh(&case.seen, at(10), read).unwrap();
        let name = case.name;
        assert_eq!(done, case.done, "{name}");
        let want: Vec<Origin> = case.asked.iter().map(|n| file(n)).collect();
        assert_eq!(*asked.borrow(), want, "{name}");
        let after: Vec<Origin> = case.after.iter().map(|n| file(n)).collect();
        assert_eq!(origins(&store), after, "{name}");

        // What was not read is as it was, read time and entries; what was read is replaced,
        // unless its read failed after a good one, which stays with why.
        for record in store.sources() {
            let read = want.contains(&record.origin) && record.failed.is_none();
            assert_eq!(record.read_at, if read { at(10) } else { at(9) }, "{name}");
            let own: Vec<&Entry> = (store.entries().iter())
                .filter(|e| e.source.origin == record.origin)
                .collect();
            assert_eq!(own.len(), record.entries, "{name}");
            let old: Vec<&Entry> = (before.iter())
                .filter(|e| e.source.origin == record.origin)
                .collect();
            match (read, &record.error, &record.failed) {
                (true, Some(why), None) => {
                    assert_eq!(Some(why.as_str()), case.fails, "{name}");
                    assert!(own.is_empty(), "{name}");
                }
                (true, None, None) => {
                    assert!(own.iter().all(|e| e.source.sha256 == record.sha256))
                }
                (false, None, Some(why)) => {
                    assert_eq!(Some(why.as_str()), case.fails, "{name}");
                    assert!(!own.is_empty(), "{name}");
                    assert_eq!(own, old, "{name}");
                }
                (false, None, None) => assert_eq!(own, old, "{name}"),
                other => panic!("{name}: {other:?}"),
            }
        }
        // The files say the same.
        let reopened = Store::open(data.path()).unwrap();
        assert_eq!(reopened.entries(), store.entries(), "{name}");
        assert_eq!(reopened.sources(), store.sources(), "{name}");

        // A failed read is tried again, its text unchanged, and a good one clears why.
        if case.fails.is_some() {
            let asked = RefCell::default();
            let done = store.refresh(&case.seen, at(11), reader(&asked)).unwrap();
            assert_eq!(*asked.borrow(), want, "{name}");
            assert_eq!(done.read, 1, "{name}");
            let clear = |r: &SourceRecord| r.error.is_none() && r.failed.is_none();
            assert!(store.sources().iter().all(clear), "{name}");
        }
    }
}

#[test]
fn nothing_is_written_for_a_reader_that_does_not_fit() {
    let other = file("z");
    let cases: Vec<(&str, Reply)> = vec![
        ("no result", reply(|_, _| vec![])),
        (
            "two results for one source",
            reply(|o, s| vec![Ok(read_one(o, s)), Ok(read_one(o, s))]),
        ),
        (
            "an entry of another source",
            reply(|_, s| vec![Ok(read_one(&file("z"), s))]),
        ),
        (
            "an entry of another text",
            reply(|o, _| vec![Ok(read_one(o, &sha("B0")))]),
        ),
        (
            "an entry whose id is not its own",
            reply(|o, s| {
                let mut r = read_one(o, s);
                r.entries[0].id = r.entries[1].id.clone();
                vec![Ok(r)]
            }),
        ),
        (
            "two entries with one id",
            reply(|o, s| {
                let mut r = read_one(o, s);
                r.entries[1] = r.entries[0].clone();
                vec![Ok(r)]
            }),
        ),
        (
            "a dropped line of another source",
            reply(move |o, s| {
                let mut r = read_one(o, s);
                r.dropped[0].origin = other.clone();
                vec![Ok(r)]
            }),
        ),
    ];
    for (name, give) in cases {
        let give: Reply = give;
        let (data, mut store) = three();
        let before = (
            files(&data),
            store.entries().to_vec(),
            store.sources().to_vec(),
        );
        let seen = [seen("a", "A1"), seen("b", "B2"), seen("c", "C1")];
        let err = store
            .refresh(&seen, at(10), |stale| give(&stale[0].0, &stale[0].1))
            .unwrap_err();
        assert!(
            matches!(err, StoreError::Replies { .. } | StoreError::Invalid { .. }),
            "{name}: {err}"
        );
        let after = (
            files(&data),
            store.entries().to_vec(),
            store.sources().to_vec(),
        );
        assert!(before == after, "{name}");
    }
    let (_data, mut store) = three();
    let twice = [seen("a", "A1"), seen("a", "A2")];
    let err = store
        .refresh(&twice, at(10), |_| panic!("not read"))
        .unwrap_err();
    assert!(matches!(err, StoreError::Invalid { .. }), "{err}");
}

#[test]
fn a_store_an_earlier_build_wrote_opens_with_the_ids_of_now() {
    let (data, store) = three();
    let now: Vec<EntryId> = store.entries().iter().map(|e| e.id.clone()).collect();
    // The ids builds gave before an entry's origin was part of its id.
    let old: Vec<String> = (store.entries().iter())
        .map(|e| {
            let old = Entry {
                id: preview_id(&e.source, e.kind),
                ..e.clone()
            };
            serde_json::to_string(&old).unwrap()
        })
        .collect();
    let file = data.path().join(DIR).join(ENTRIES);
    fs::write(&file, old.join("\n") + "\n").unwrap();
    assert!(!fs::read_to_string(&file).unwrap().contains(now[0].as_str()));
    let mut store = Store::open(data.path()).unwrap();
    let read: Vec<EntryId> = store.entries().iter().map(|e| e.id.clone()).collect();
    assert_eq!(read, now);
    // The next write keeps them.
    let asked = RefCell::default();
    let seen = [seen("a", "A2"), seen("b", "B1"), seen("c", "C1")];
    store.refresh(&seen, at(10), reader(&asked)).unwrap();
    let written = fs::read_to_string(&file).unwrap();
    for id in &now[2..] {
        assert!(written.contains(id.as_str()), "{written}");
    }
    assert_eq!(Store::open(data.path()).unwrap().entries(), store.entries());
}

#[test]
fn a_corrupt_line_is_reported_at_its_number_and_left_alone() {
    let (data, store) = three();
    let (entries, sources) = files(&data);
    let lines: Vec<String> = String::from_utf8(entries)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    let mut wrong_id: Entry = serde_json::from_str(&lines[2]).unwrap();
    wrong_id.kind = Kind::Income;
    let records = store.sources().to_vec();
    let with = |i: usize, line: &str| {
        let mut l = lines.clone();
        l[i] = line.into();
        l.join("\n") + "\n"
    };
    // (the file, what it holds, the line reported)
    let cases = [
        (ENTRIES, with(1, "{\"id\": \"cut off"), 2),
        (ENTRIES, with(3, ""), 4),
        (
            ENTRIES,
            with(2, &serde_json::to_string(&wrong_id).unwrap()),
            3,
        ),
        (ENTRIES, with(0, "\u{0}"), 1),
        (SOURCES, "[\n{\"origin\": 3}\n]\n".into(), 2),
        (
            SOURCES,
            sources_text(&[records[0].clone(), records[1].clone(), records[0].clone()]).unwrap(),
            4,
        ),
    ];
    let dir = data.path().join(DIR);
    for (name, text, line) in cases {
        let (good_entries, good_sources) = (lines.join("\n") + "\n", sources.clone());
        fs::write(dir.join(ENTRIES), &good_entries).unwrap();
        fs::write(dir.join(SOURCES), &good_sources).unwrap();
        fs::write(dir.join(name), &text).unwrap();
        match Store::open(data.path()) {
            Err(StoreError::Corrupt { file, line: at, .. }) => {
                assert_eq!(file, dir.join(name), "{text}");
                assert_eq!(at, line, "{text}");
            }
            other => panic!("{text}: {other:?}"),
        }
        assert_eq!(fs::read_to_string(dir.join(name)).unwrap(), text);
    }
}

#[test]
fn a_write_cut_short_before_its_rename_leaves_the_old_file() {
    let (data, store) = three();
    let (entries, sources) = files(&data);
    let path = data.path().join(DIR).join(ENTRIES);
    // The process dies once the new text is staged: its temporary file stays behind.
    let staged = stage(&path, b"the new text, never put in place\n").unwrap();
    let left = staged.tmp.into_temp_path().keep().unwrap();
    // Or it unwinds: its temporary file goes.
    drop(stage(&path, b"another new text\n").unwrap());

    assert_eq!(files(&data), (entries, sources));
    assert!(left.exists());
    let again = Store::open(data.path()).unwrap();
    assert_eq!(again.entries(), store.entries());
    assert!(again.torn().is_empty());
    let names: Vec<_> = (fs::read_dir(data.path().join(DIR)).unwrap())
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names.len(), 3, "{names:?}");
}

#[test]
fn a_crash_between_the_renames_is_noticed_and_mended() {
    let changed = [seen("a", "A1"), seen("b", "B2"), seen("c", "C1")];
    let dir_of = |data: &TempDir| data.path().join(DIR);
    // The state a refresh that reads b's new text would write.
    let next = |store: &Store| {
        let b = file("b");
        let mut entries: Vec<Entry> = (store.entries().iter())
            .filter(|e| e.source.origin != b)
            .cloned()
            .collect();
        let new = read_one(&b, &sha("B2"));
        entries.extend(new.entries.iter().cloned());
        let mut sources = store.sources().to_vec();
        sources[1].sha256 = sha("B2");
        sources[1].read_at = at(10);
        (
            entries_text(&entries).unwrap(),
            sources_text(&sources).unwrap(),
        )
    };
    for entries_first in [true, false] {
        let (data, store) = three();
        let (entries, sources) = next(&store);
        let dir = dir_of(&data);
        // Only one of the two renames happened.
        match entries_first {
            true => stage(&dir.join(ENTRIES), entries.as_bytes()),
            false => stage(&dir.join(SOURCES), sources.as_bytes()),
        }
        .unwrap()
        .commit()
        .unwrap();

        let mut torn = Store::open(data.path()).unwrap();
        assert_eq!(torn.torn(), [file("b")], "{entries_first}");
        // b's entries are hidden, a's and c's are as they were.
        let kept: Vec<&Entry> = (store.entries().iter())
            .filter(|e| e.source.origin != file("b"))
            .collect();
        assert_eq!(torn.entries().iter().collect::<Vec<_>>(), kept);
        let day = NaiveDate::from_ymd_opt(2026, 10, 1).unwrap();
        let coverage = torn.summary(day, day).coverage;
        assert_eq!(coverage.read, 2);
        assert_eq!(
            coverage.failed,
            vec![Unread {
                origin: file("b"),
                reason: TORN.into()
            }]
        );

        // The next refresh reads b again, and only b, whatever its record says.
        let asked = RefCell::default();
        let done = torn.refresh(&changed, at(11), reader(&asked)).unwrap();
        assert_eq!(*asked.borrow(), vec![file("b")]);
        assert_eq!((done.read, done.skipped), (1, 2));
        let mended = Store::open(data.path()).unwrap();
        assert!(mended.torn().is_empty());
        assert_eq!(mended.entries().len(), 6);
        assert_eq!(mended.entries(), torn.entries());
    }
}

#[test]
fn the_summary_adds_what_the_sources_say() {
    let (_data, mut store) = three();
    let seen = [seen("a", "A1"), seen("b", "B2"), seen("c", "C1")];
    store
        .refresh(&seen, at(10), |_| {
            vec![Err("the server did not answer".into())]
        })
        .unwrap();
    let day = NaiveDate::from_ymd_opt(2026, 10, 1).unwrap();
    let s = store.summary(day, day);
    // b's new text could not be read: it is listed with why, and its last good read stays.
    assert_eq!(s.coverage.read, 2);
    assert_eq!(s.coverage.kept, 6);
    assert_eq!(
        s.coverage.failed,
        vec![Unread {
            origin: file("b"),
            reason: "the server did not answer; what it gave before stays".into()
        }]
    );
    let dropped: Vec<&Origin> = s.coverage.dropped.iter().map(|d| &d.origin).collect();
    assert_eq!(dropped, vec![&file("a"), &file("c")]);
    // Each source's two charges.
    let food = &s.spent[&Category::Food];
    let sum: i64 = store.entries().iter().map(|e| e.amount.minor).sum();
    assert_eq!(food.amounts.len(), 1);
    assert_eq!(food.amounts[0].minor, sum);
    assert_eq!(food.entries.len(), 6);
}

/// A source one model found nothing in is read again once another model reads, and by no one
/// else: not the same model, and not a refresh that names no reader.
#[test]
fn a_source_found_empty_is_read_again_by_another_reader() {
    let data = tempfile::tempdir().unwrap();
    let mut store = Store::open(data.path()).unwrap();
    let nothing = |stale: &[(Origin, String)]| vec![Ok(Read::default()); stale.len()];
    let seen = [seen("a", "A1")];
    store.read_by(Some("weak".into()));
    assert_eq!(store.refresh(&seen, at(9), nothing).unwrap().read, 1);
    assert!(store.stale(&seen).is_empty(), "the same reader");
    // The record keeps its reader across a reopen.
    let mut store = Store::open(data.path()).unwrap();
    assert!(store.stale(&seen).is_empty(), "no reader named");
    store.read_by(Some("strong".into()));
    assert_eq!(store.stale(&seen).len(), 1);
    let asked = RefCell::default();
    assert_eq!(
        store.refresh(&seen, at(10), reader(&asked)).unwrap().read,
        1
    );
    assert_eq!(store.entries().len(), 2);
    // What gave entries stands, whoever reads next.
    store.read_by(Some("weak".into()));
    assert!(store.stale(&seen).is_empty());
}

/// An empty record from before records named their reader is read once more by a named reader,
/// then skipped by that reader as any other.
#[test]
fn an_empty_record_with_no_reader_is_read_once_more() {
    let data = tempfile::tempdir().unwrap();
    let mut store = Store::open(data.path()).unwrap();
    let nothing = |stale: &[(Origin, String)]| vec![Ok(Read::default()); stale.len()];
    let seen = [seen("a", "A1")];
    assert_eq!(store.refresh(&seen, at(9), nothing).unwrap().read, 1);
    assert_eq!(store.sources()[0].reader, None);
    assert!(store.stale(&seen).is_empty(), "no reader named");
    store.read_by(Some("m".into()));
    assert_eq!(store.stale(&seen).len(), 1);
    assert_eq!(store.refresh(&seen, at(10), nothing).unwrap().read, 1);
    assert_eq!(store.sources()[0].reader.as_deref(), Some("m"));
    assert!(store.stale(&seen).is_empty(), "read by it now");
}

/// The checks that read a source may have let through what those of now would not: it is read
/// again, once, though its text is the same. A store from before records named their checks opens,
/// and keeps what it shows until then.
#[test]
fn a_source_read_under_older_checks_is_read_again() {
    let (data, store) = three();
    let seen = [seen("a", "A1"), seen("b", "B1"), seen("c", "C1")];
    assert!(store.stale(&seen).is_empty());
    let path = data.path().join(DIR).join(SOURCES);
    let records = fs::read_to_string(&path).unwrap();
    let named = format!(",\"checks\":{CHECKS}");
    assert_eq!(records.matches(&named).count(), 3, "{records}");
    fs::write(&path, records.replacen(&named, "", 2)).unwrap();

    let mut old = Store::open(data.path()).unwrap();
    assert_eq!(old.entries(), store.entries());
    let checks: Vec<u32> = old.sources().iter().map(|r| r.checks).collect();
    assert_eq!(checks, [0, 0, CHECKS]);
    let asked = RefCell::default();
    let failing = |stale: &[(Origin, String)]| vec![Err("no reply".to_owned()); stale.len()];
    // A read that fails leaves what was there, and does not pass for one under the new checks.
    assert_eq!(old.refresh(&seen, at(10), failing).unwrap().failed, 2);
    assert_eq!(old.entries().len(), 6);
    assert_eq!(old.refresh(&seen, at(11), reader(&asked)).unwrap().read, 2);
    assert_eq!(*asked.borrow(), [file("a"), file("b")]);
    assert!(old.stale(&seen).is_empty());
}

/// `n` messages of one mailbox, each a source.
fn mailbox(n: usize) -> Vec<Seen> {
    (0..n)
        .map(|i| Seen {
            origin: Origin::Mail {
                file: "/home/reader/All mail.mbox".into(),
                message_id: format!("<{i:040}@mail.example.invalid>"),
            },
            sha256: Some(format!("{i:064x}")),
        })
        .collect()
}

/// What reading `stale` gives: one charge a message.
fn one_each(stale: &[(Origin, String)]) -> Vec<Result<Read, String>> {
    let charge = |(origin, sha256): &(Origin, String)| Read {
        entries: vec![charge(origin, sha256, 1, 450)],
        dropped: Vec::new(),
    };
    stale.iter().map(|s| Ok(charge(s))).collect()
}

/// What storing `n` messages, 16 a refresh as the app does, writes: for each refresh, the bytes
/// each file grew by, or all of it when it was put in place of another.
fn written(n: usize) -> u64 {
    let data = tempfile::tempdir().unwrap();
    let mut store = Store::open(data.path()).unwrap();
    let seen = mailbox(n);
    let mut sizes = HashMap::new();
    let mut written = 0;
    for end in (16..=n).step_by(16) {
        store.refresh(&seen[..end], at(9), one_each).unwrap();
        for name in [ENTRIES, SOURCES, PENDING] {
            let now = fs::metadata(data.path().join(DIR).join(name)).map_or(0, |m| m.len());
            let before = sizes.insert(name, now).unwrap_or(0);
            written += match name {
                PENDING => now.saturating_sub(before),
                _ if now != before => now,
                _ => 0,
            };
        }
    }
    drop(store);
    // Closed, the store is its two files, and holds every message.
    assert!(!data.path().join(DIR).join(PENDING).exists());
    let again = Store::open(data.path()).unwrap();
    assert_eq!((again.sources().len(), again.entries().len()), (n, n));
    written
}

#[test]
fn a_mailbox_is_not_written_again_for_each_batch() {
    let (small, large) = (written(800), written(3_200));
    assert!(
        large < small * 6,
        "{small} bytes for 800 messages, {large} for four times as many"
    );
}

#[test]
fn what_is_pending_survives_a_crash_anywhere() {
    let data = tempfile::tempdir().unwrap();
    let dir = data.path().join(DIR);
    let mut store = Store::open(data.path()).unwrap();
    let mut seen = mailbox(1_000);
    store.refresh(&seen, at(9), one_each).unwrap();
    assert!(size(&dir) > WHOLE_BYTES);
    let base = [ENTRIES, SOURCES].map(|name| fs::read(dir.join(name)).unwrap());
    // Three refreshes: a message gone and one new, one changed, one that fails.
    let first = seen.remove(0);
    seen.push(Seen {
        origin: file("new"),
        sha256: Some(sha("N1")),
    });
    store.refresh(&seen, at(10), one_each).unwrap();
    seen[3].sha256 = Some(sha("changed"));
    store.refresh(&seen, at(11), one_each).unwrap();
    let before = (store.entries().to_vec(), store.sources().to_vec());
    let good = fs::read(dir.join(PENDING)).unwrap();
    seen[4].sha256 = Some(sha("changed too"));
    let fails = |stale: &[(Origin, String)]| vec![Err("no reply".to_owned()); stale.len()];
    store.refresh(&seen, at(12), fails).unwrap();
    let after = (store.entries().to_vec(), store.sources().to_vec());
    let pending = fs::read(dir.join(PENDING)).unwrap();
    assert!(after.1.iter().all(|r| r.origin != first.origin));
    assert_ne!(before, after);
    // The two files are as they were: the refreshes only added lines.
    let now = [ENTRIES, SOURCES].map(|name| fs::read(dir.join(name)).unwrap());
    assert_eq!(now, base);

    let crashed = |entries: &[u8], sources: &[u8], pending: &[u8]| {
        let data = tempfile::tempdir().unwrap();
        let dir = data.path().join(DIR);
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join(ENTRIES), entries).unwrap();
        fs::write(dir.join(SOURCES), sources).unwrap();
        fs::write(dir.join(PENDING), pending).unwrap();
        data
    };
    let shows = |data: &TempDir, want: &(Vec<Entry>, Vec<SourceRecord>), when: &str| {
        let store = Store::open(data.path()).unwrap();
        assert!(store.torn().is_empty(), "{when}");
        assert!(store.entries() == want.0, "{when}");
        assert!(store.sources() == want.1, "{when}");
    };
    // The process dies with the last line written, or part of it.
    shows(
        &crashed(&base[0], &base[1], &pending),
        &after,
        "all written",
    );
    for cut in [
        good.len(),
        good.len() + 1,
        good.len() + 90,
        pending.len() - 1,
    ] {
        let when = format!("{cut} of {} bytes", pending.len());
        let data = crashed(&base[0], &base[1], &pending[..cut]);
        shows(&data, &before, &when);
        // The next line goes over what is left of it.
        let mut store = Store::open(data.path()).unwrap();
        store.refresh(&seen, at(12), fails).unwrap();
        assert!(
            fs::read(data.path().join(DIR).join(PENDING)).unwrap() == pending,
            "{when}"
        );
    }
    // While the lines are written into the two files: after either rename, or before they go.
    store.refresh(&seen, at(13), one_each).unwrap();
    let settled = (store.entries().to_vec(), store.sources().to_vec());
    store.settle().unwrap();
    let whole = [ENTRIES, SOURCES].map(|name| fs::read(dir.join(name)).unwrap());
    assert!(!dir.join(PENDING).exists());
    let last = {
        let change = Change {
            removed: Vec::new(),
            read: vec![Changed {
                record: settled.1[4].clone(),
                entries: (settled.0.iter())
                    .filter(|e| e.source.origin == settled.1[4].origin)
                    .cloned()
                    .collect(),
            }],
        };
        let data = tempfile::tempdir().unwrap();
        append(data.path(), 0, &change).unwrap();
        fs::read(data.path().join(PENDING)).unwrap()
    };
    let lines = [pending.clone(), last].concat();
    for (entries, sources, when) in [
        (&whole[0], &base[1], "the entries renamed"),
        (&base[0], &whole[1], "the sources renamed"),
        (&whole[0], &whole[1], "both renamed"),
    ] {
        shows(&crashed(entries, sources, &lines), &settled, when);
    }

    // A line before the last that does not read is no crash's: it is reported, not dropped.
    let mut bad = pending.clone();
    bad[100] ^= 1;
    let data = crashed(&base[0], &base[1], &bad);
    let error = Store::open(data.path()).unwrap_err();
    assert!(
        matches!(error, StoreError::Corrupt { line: 1, .. }),
        "{error}"
    );
}

/// A busy disk may hold up the second of a write's two renames for longer than a page tries, and a
/// crash may come between them. What the refresh read is there from the first on.
#[test]
fn a_small_store_between_its_two_renames_reads_as_after_the_refresh() {
    let (data, mut store) = three();
    let sources = data.path().join(DIR).join(SOURCES);
    let old = fs::read(&sources).unwrap();
    // A folder in the file's place stops the second rename.
    fs::remove_file(&sources).unwrap();
    fs::create_dir(&sources).unwrap();
    let changed = [seen("a", "A1"), seen("b", "B2"), seen("c", "C1")];
    let asked = RefCell::default();
    (store.refresh(&changed, at(10), reader(&asked))).unwrap_err();
    fs::remove_dir(&sources).unwrap();
    fs::write(&sources, old).unwrap();

    let mut page = Store::read(data.path()).unwrap();
    assert_eq!(page.torn(), []);
    assert_eq!(page.sources()[1].sha256, sha("B2"));
    let b: Vec<Entry> = (page.entries().iter())
        .filter(|e| e.source.origin == file("b"))
        .cloned()
        .collect();
    assert_eq!(b, read_one(&file("b"), &sha("B2")).entries);
    // The next refresh ends the write and reads nothing again.
    page.refresh(&changed, at(11), |_| unreachable!()).unwrap();
    assert!(!data.path().join(DIR).join(PENDING).exists());
    let after = Store::open(data.path()).unwrap();
    assert_eq!(after.entries(), page.entries());
    assert_eq!(after.sources(), page.sources());
}

/// A page opened while a refresh stores reads the store as it was or as it is, never as torn.
#[test]
fn a_page_read_during_a_refresh_sees_no_torn_store() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let data = tempfile::tempdir().unwrap();
    let stop = AtomicBool::new(false);
    let (opens, torn) = thread::scope(|s| {
        let page = s.spawn(|| {
            let (mut opens, mut torn) = (0, 0);
            while !stop.load(Ordering::Relaxed) {
                let store = Store::open(data.path()).unwrap();
                opens += 1;
                torn += usize::from(!store.torn().is_empty());
            }
            (opens, torn)
        });
        let mut store = Store::open(data.path()).unwrap();
        let seen = mailbox(150);
        for end in 1..=seen.len() {
            store.refresh(&seen[..end], at(9), one_each).unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        page.join().unwrap()
    });
    assert_eq!(torn, 0, "of {opens} opens");
}

#[test]
fn a_file_another_program_holds_is_tried_again() {
    let tries = std::cell::Cell::new(0);
    let busy = |e: &io::Error| e.kind() == io::ErrorKind::ResourceBusy;
    let after = |n: u32, kind: io::ErrorKind| {
        let tries = &tries;
        tries.set(0);
        move || {
            tries.set(tries.get() + 1);
            if tries.get() > n {
                Ok(())
            } else {
                Err(io::Error::from(kind))
            }
        }
    };
    patiently(busy, after(3, io::ErrorKind::ResourceBusy)).unwrap();
    assert_eq!(tries.get(), 4);
    // Any other error is no passing one.
    let error = patiently(busy, after(3, io::ErrorKind::NotFound)).unwrap_err();
    assert_eq!((error.kind(), tries.get()), (io::ErrorKind::NotFound, 1));
}
