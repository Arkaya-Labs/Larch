use std::path::Path;

use serde_json::{Value, json};

use super::*;

/// An invented set: a bill, a mail receipt and a statement, with its key and October's summary
/// by the ledger's rules.
fn set_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let docs = dir.path().join(DOCS);
    fs::create_dir(&docs).unwrap();
    let write = |name: &str, text: &str| fs::write(docs.join(name), text).unwrap();
    write(
        "bill.md",
        "# Nimbus Fiber\nBill issued 10/20/2026\nAmount due: $60.00 by 11/10/2026\n",
    );
    write(
        "receipt.eml",
        "From: Quill <billing@quill.example>\r\nTo: Reader <reader@home.invalid>\r\n\
         Date: Sat, 03 Oct 2026 09:00:00 +0000\r\nSubject: Your receipt\r\n\
         Message-ID: <r1@quill.example>\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n\
         Quill monthly plan\r\nAmount charged: $4.99\r\n",
    );
    write(
        "statement.txt",
        "Lanterhill Checking, October 2026, account ending 0000\n\
         Date | Description | Debit | Balance\n\
         10/01/2026 | Juniper Rentals - rent | $1,500.00 | $3,200.00\n\
         10/05/2026 | Fernmarket groceries | $84.20 | $3,115.80\n\
         Closing balance $3,115.80\n",
    );
    let answers = [
        json!({"id": "a001", "file": "docs/bill.md", "line": 3, "page": null, "kind": "billDue",
            "payee": "Nimbus Fiber", "amount": 6000, "currency": "USD", "date": "2026-10-20",
            "due": "2026-11-10", "category": "utilities", "text": "$60.00",
            "quote": "Amount due: $60.00 by 11/10/2026", "same_as": null, "message_id": null}),
        json!({"id": "a002", "file": "docs/receipt.eml", "line": 9, "page": null,
            "kind": "subscription", "payee": "Quill", "amount": 499, "currency": "USD",
            "date": "2026-10-03", "due": null, "category": "subscriptions", "text": "$4.99",
            "quote": "Amount charged: $4.99", "same_as": null,
            "message_id": "<r1@quill.example>"}),
        json!({"id": "a003", "file": "docs/statement.txt", "line": 3, "page": null,
            "kind": "charge", "payee": "Juniper Rentals", "amount": 150000, "currency": "USD",
            "date": "2026-10-01", "due": null, "category": "housing", "text": "$1,500.00",
            "quote": "10/01/2026 | Juniper Rentals - rent | $1,500.00 | $3,200.00",
            "same_as": null, "message_id": null}),
        json!({"id": "a004", "file": "docs/statement.txt", "line": 4, "page": null,
            "kind": "charge", "payee": "Fernmarket", "amount": 8420, "currency": "USD",
            "date": "2026-10-05", "due": null, "category": "food", "text": "$84.20",
            "quote": "10/05/2026 | Fernmarket groceries | $84.20 | $3,115.80",
            "same_as": null, "message_id": null}),
    ];
    let lines: Vec<String> = answers.iter().map(Value::to_string).collect();
    fs::write(dir.path().join(ANSWERS), lines.join("\n") + "\n").unwrap();
    let usd = |minor: i64| json!({"minor": minor, "currency": "USD"});
    let total = |minor: i64, id: &str| json!({"amounts": [usd(minor)], "entries": [id]});
    let summary = json!({
        "month": "2026-10-01",
        "asOf": "2026-11-01",
        "spent": {
            "housing": total(150000, "a003"),
            "food": total(8420, "a004"),
            "subscriptions": total(499, "a002"),
        },
        "income": {"amounts": [], "entries": []},
        "subscriptions": [{"payee": "Quill", "amount": usd(499), "cadence": null,
            "lastSeen": "2026-10-03", "entries": ["a002"]}],
        "bills": [{"payee": "Nimbus Fiber", "amount": usd(6000), "due": "2026-11-10",
            "entries": ["a001"]}],
        "priceChanges": [],
        "renewals": [],
        "coverage": {"read": 3, "failed": [], "kept": 4, "dropped": []},
    });
    fs::write(dir.path().join(SUMMARY), summary.to_string()).unwrap();
    dir
}

/// How a scripted extractor departs from the key: an answer it leaves out, an answer whose
/// amount it writes otherwise, and an entry no answer is, on the first line that holds its text.
#[derive(Clone, Default)]
struct Departs {
    skip: Option<&'static str>,
    amount: Option<(&'static str, &'static str)>,
    extra: Option<(&'static str, Value)>,
}

/// An extractor that reads the key: for each line of a prompt whose text is an answer's quote,
/// in the document the prompt's header names, the answer as a worker writes it, except as
/// `departs` says.
fn scripted(
    answers: Vec<Answer>,
    departs: Departs,
) -> impl Fn(&str, &[String]) -> Vec<Result<String, String>> {
    move |_, prompts| {
        let reply = |prompt: &String| {
            let mut lines = prompt.lines();
            let header = lines.next().unwrap_or_default();
            let shown = header.strip_prefix("# ").unwrap_or_default();
            let mut items = Vec::new();
            let mut extra = departs.extra.clone();
            for line in lines {
                let Some((n, text)) = line.split_once(": ") else {
                    continue;
                };
                let Ok(n) = n.parse::<u32>() else { continue };
                for a in &answers {
                    let file = a.file.strip_prefix("docs/").unwrap();
                    let here = shown == file || shown.starts_with(&format!("{file} > "));
                    if !here || squash(&a.quote) != squash(text) || departs.skip == Some(&a.id) {
                        continue;
                    }
                    let amount = match departs.amount {
                        Some((id, written)) if id == a.id => written.to_owned(),
                        _ => a.text.clone(),
                    };
                    items.push(json!({"line": n, "kind": a.kind, "payee": a.payee,
                        "amount": amount, "date": a.date, "due": a.due, "category": a.category}));
                }
                if let Some((_, mut item)) = extra.take_if(|(on, _)| text.contains(*on)) {
                    item["line"] = json!(n);
                    items.push(item);
                }
            }
            Ok(Value::Array(items).to_string())
        };
        prompts.iter().map(reply).collect()
    }
}

/// The run of `departs` over `set`.
fn scored(set: &Set, departs: Departs) -> (Run, Score) {
    let data = tempfile::tempdir().unwrap();
    let script = scripted(set.answers.clone(), departs);
    measure(set, data.path(), &script).unwrap()
}

#[test]
fn the_scorer_counts_what_a_scripted_extractor_got_right() {
    let dir = set_dir();
    let set = load(dir.path()).unwrap();
    struct Case {
        name: &'static str,
        departs: Departs,
        found: usize,
        right: usize,
        kept: usize,
        wrong: Vec<(&'static str, i64, i64)>,
        missed: Vec<(&'static str, Option<&'static str>)>,
        extra: usize,
        dropped_on_answers: usize,
        unmatched: Vec<&'static str>,
    }
    let closing = json!({"kind": "charge", "payee": "Lanterhill", "amount": "$3,115.80",
        "date": "2026-10-31", "due": null, "category": "other"});
    let cases = [
        Case {
            name: "perfect",
            departs: Departs::default(),
            found: 4,
            right: 4,
            kept: 4,
            wrong: vec![],
            missed: vec![],
            extra: 0,
            dropped_on_answers: 0,
            unmatched: vec![],
        },
        Case {
            name: "one missing",
            departs: Departs {
                skip: Some("a004"),
                ..Departs::default()
            },
            found: 3,
            right: 3,
            kept: 3,
            wrong: vec![],
            missed: vec![("a004", None)],
            extra: 0,
            dropped_on_answers: 0,
            unmatched: vec!["spent: food", "coverage"],
        },
        Case {
            name: "one wrong amount: the balance beside the rent, which the line writes",
            departs: Departs {
                amount: Some(("a003", "$3,200.00")),
                ..Departs::default()
            },
            found: 4,
            right: 3,
            kept: 4,
            wrong: vec![("a003", 150000, 320000)],
            missed: vec![],
            extra: 0,
            dropped_on_answers: 0,
            unmatched: vec!["spent: housing"],
        },
        Case {
            name: "one amount the line does not write, which a check drops",
            departs: Departs {
                amount: Some(("a004", "$84.00")),
                ..Departs::default()
            },
            found: 3,
            right: 3,
            kept: 3,
            wrong: vec![],
            missed: vec![("a004", Some("line 4 does not show $84.00"))],
            extra: 0,
            dropped_on_answers: 1,
            unmatched: vec!["spent: food", "coverage"],
        },
        Case {
            name: "one entry no answer is: the closing balance",
            departs: Departs {
                extra: Some(("Closing balance", closing)),
                ..Departs::default()
            },
            found: 4,
            right: 4,
            kept: 5,
            wrong: vec![],
            missed: vec![],
            extra: 1,
            dropped_on_answers: 0,
            unmatched: vec!["spent: other", "coverage"],
        },
    ];
    for c in cases {
        let (run, s) = scored(&set, c.departs);
        let name = c.name;
        assert_eq!(
            (run.documents, run.chunks, run.retried),
            (3, 3, 0),
            "{name}"
        );
        assert!(run.unread.is_empty(), "{name}: {:?}", run.unread);
        assert_eq!(
            (s.expected, s.kept, s.found, s.right),
            (4, c.kept, c.found, c.right),
            "{name}"
        );
        assert_eq!(s.recall, c.found as f64 / 4.0, "{name}");
        assert_eq!(s.precision, Some(c.right as f64 / c.kept as f64), "{name}");
        let wrong: Vec<_> = (s.wrong.iter())
            .map(|w| (w.answer.as_str(), w.expected.minor, w.got.minor))
            .collect();
        assert_eq!(wrong, c.wrong, "{name}");
        assert_eq!(s.wrong_amounts, c.wrong.len(), "{name}");
        assert_eq!(s.agree.amount, c.found - c.wrong.len(), "{name}");
        let missed: Vec<_> = (s.missed.iter())
            .map(|m| (m.answer.as_str(), m.dropped.as_deref()))
            .collect();
        assert_eq!(missed, c.missed, "{name}");
        assert_eq!(s.extra.len(), c.extra, "{name}: {:?}", s.extra);
        assert_eq!(
            s.dropped, c.dropped_on_answers,
            "{name}: {:?}",
            s.dropped_lines
        );
        assert_eq!(s.dropped_on_answers, c.dropped_on_answers, "{name}");
        let unmatched: Vec<_> = (s.summary.iter())
            .filter(|f| !f.matches)
            .map(|f| f.figure.as_str())
            .collect();
        assert_eq!(unmatched, c.unmatched, "{name}: {:#?}", s.summary);
        assert_eq!(s.figures_matching, s.figures - c.unmatched.len(), "{name}");
    }
}

#[test]
fn a_wrong_figure_names_the_fields_that_differ() {
    let dir = set_dir();
    let set = load(dir.path()).unwrap();
    let departs = Departs {
        amount: Some(("a003", "$3,200.00")),
        ..Departs::default()
    };
    let (_, s) = scored(&set, departs);
    let housing = s
        .summary
        .iter()
        .find(|f| f.figure == "spent: housing")
        .unwrap();
    assert_eq!(housing.differs, ["amounts"]);
    assert_eq!(housing.got.as_ref().unwrap()["entries"], json!(["a003"]));
    assert_eq!(housing.got.as_ref().unwrap()["amounts"][0]["minor"], 320000);
}

#[test]
fn the_set_hash_follows_what_is_scored_and_nothing_else() {
    let dir = set_dir();
    let first = load(dir.path()).unwrap();
    assert_eq!(
        first.files,
        ["docs/bill.md", "docs/receipt.eml", "docs/statement.txt"]
    );
    assert_eq!(
        first.name,
        dir.path().file_name().unwrap().to_str().unwrap()
    );
    fs::write(dir.path().join("README.md"), "notes\n").unwrap();
    assert_eq!(load(dir.path()).unwrap().sha256, first.sha256);
    fs::write(dir.path().join("docs/bill.md"), "changed\n").unwrap();
    assert_ne!(load(dir.path()).unwrap().sha256, first.sha256);
}

/// A change that breaks a set's key: to its answers, and to its summary.
type Spoil = fn(&mut [Value], &mut Value);

#[test]
fn a_set_whose_key_does_not_hold_together_is_refused() {
    let cases: [(&str, Spoil, &str); 4] = [
        (
            "an id twice",
            |a, _| a[1]["id"] = json!("a001"),
            "an id twice",
        ),
        (
            "no such document",
            |a, _| a[0]["file"] = json!("docs/gone.pdf"),
            "no document docs/gone.pdf",
        ),
        (
            "same_as no answer",
            |a, _| a[0]["same_as"] = json!("a099"),
            "same_as a099 is no answer",
        ),
        (
            "summary names no answer",
            |_, s| s["bills"][0]["entries"] = json!(["a099"]),
            "names a099",
        ),
    ];
    for (name, spoil, says) in cases {
        let dir = set_dir();
        let text = fs::read_to_string(dir.path().join(ANSWERS)).unwrap();
        let mut answers: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let mut summary: Value =
            serde_json::from_slice(&fs::read(dir.path().join(SUMMARY)).unwrap()).unwrap();
        spoil(&mut answers, &mut summary);
        let lines: Vec<String> = answers.iter().map(Value::to_string).collect();
        fs::write(dir.path().join(ANSWERS), lines.join("\n")).unwrap();
        fs::write(dir.path().join(SUMMARY), summary.to_string()).unwrap();
        let error = load(dir.path()).unwrap_err().to_string();
        assert!(error.contains(says), "{name}: {error}");
    }
}

/// The checkout's set, read back through the extractor by the script of its own key: every
/// document is read, every answer passes the checks and is found right, and nothing else is
/// kept. Its summary's totals, bills, price changes and coverage are the key's, a statement line
/// and the receipt or payslip `same_as` it counted once; its subscriptions and renewals are
/// reported, not asserted, as the ledger finds them by rules of its own (`summary`'s module), not
/// the key's (bench/agent/dashboard/README.md).
#[test]
fn the_checkout_set_read_back_by_its_key_is_found_whole() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/agent/dashboard");
    let set = load(&dir).unwrap();
    let (run, s) = scored(&set, Departs::default());
    assert!(run.unread.is_empty(), "{:?}", run.unread);
    assert_eq!(run.documents, set.files.len());
    assert_eq!(run.retried, 0);
    assert_eq!(s.dropped_lines, [], "dropped");
    assert_eq!(s.missed, [], "missed");
    assert_eq!(s.extra, [], "extra");
    assert_eq!(
        (s.found, s.right, s.kept),
        (s.expected, s.expected, s.expected)
    );
    assert_eq!(s.wrong_amounts, 0);
    let by_its_rules =
        |f: &&Figure| f.figure.starts_with("subscriptions: ") || f.figure.starts_with("renewals: ");
    let wrong: Vec<_> = (s.summary.iter())
        .filter(|f| !f.matches && !by_its_rules(f))
        .collect();
    assert_eq!(wrong, Vec::<&Figure>::new());
    let own: Vec<_> = (s.summary.iter())
        .filter(|f| !f.matches)
        .map(|f| &f.figure)
        .collect();
    eprintln!(
        "{} of {} figures match; by the ledger's own rules: {own:?}",
        s.figures_matching, s.figures
    );
}
