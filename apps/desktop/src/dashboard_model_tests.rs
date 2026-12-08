//! The Dashboard's presentation model, from summaries built by hand. Every payee, file and line
//! here is invented.
use std::collections::BTreeMap;
use std::path::PathBuf;

use chrono::NaiveDate;
use larch_app::contract::{
    LedgerBill, LedgerCadence, LedgerCategory, LedgerCoverage, LedgerDropped, LedgerEntry,
    LedgerEntryId, LedgerKind, LedgerMoney, LedgerOrigin, LedgerPriceChange, LedgerSource,
    LedgerSubscription, LedgerSummary, LedgerTotal, LedgerUnread,
};

use super::{Figure, Load, Model, PAYEE_CHARS, Screen, SourceRow, View, coverage_line, plain};

fn date(y: i32, m: u32, d: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, d).unwrap()
}

fn cash(text: &str) -> LedgerMoney {
    LedgerMoney::parse(text).unwrap()
}

fn file(name: &str) -> LedgerOrigin {
    LedgerOrigin::File {
        path: PathBuf::from(format!("Statements/{name}")),
    }
}

fn entry(
    kind: LedgerKind,
    payee: &str,
    amount: &str,
    on: NaiveDate,
    origin: LedgerOrigin,
    (page, line): (Option<u32>, u32),
    quote: &str,
) -> LedgerEntry {
    let source = LedgerSource {
        origin,
        sha256: "ab".repeat(32),
        line,
        page,
        quote: quote.into(),
    };
    LedgerEntry {
        id: LedgerEntryId::of(&source, kind),
        kind,
        payee: payee.into(),
        amount: cash(amount),
        date: on,
        due: None,
        category: LedgerCategory::Other,
        source,
    }
}

/// November 2026, made on its last day, with nothing in it.
fn november() -> LedgerSummary {
    LedgerSummary {
        month: date(2026, 11, 1),
        as_of: date(2026, 11, 30),
        spent: BTreeMap::new(),
        income: LedgerTotal::default(),
        subscriptions: vec![],
        bills: vec![],
        price_changes: vec![],
        renewals: vec![],
        coverage: LedgerCoverage::default(),
    }
}

fn total(amounts: &[&str], entries: &[&LedgerEntry]) -> LedgerTotal {
    LedgerTotal {
        amounts: amounts.iter().map(|a| cash(a)).collect(),
        entries: entries.iter().map(|e| e.id.clone()).collect(),
    }
}

fn subscription(payee: &str, amount: &str, cadence: Option<LedgerCadence>) -> LedgerSubscription {
    LedgerSubscription {
        payee: payee.into(),
        amount: cash(amount),
        cadence,
        last_seen: date(2026, 11, 8),
        entries: vec![],
    }
}

#[test]
fn tiles_come_from_the_summary() {
    let line = (Some(1), 12);
    let rent = entry(
        LedgerKind::Charge,
        "Cedar Grove Apartments",
        "$1,850.00",
        date(2026, 11, 1),
        file("checking.pdf"),
        line,
        "11/01 CEDAR GROVE $1,850.00",
    );
    let food = entry(
        LedgerKind::Charge,
        "Maple Street Market",
        "$86.42",
        date(2026, 11, 3),
        file("checking.pdf"),
        (Some(1), 14),
        "11/03 MAPLE ST $86.42",
    );
    let more = entry(
        LedgerKind::Charge,
        "Maple Street Market",
        "$112.07",
        date(2026, 11, 17),
        file("checking.pdf"),
        (Some(2), 4),
        "11/17 MAPLE ST $112.07",
    );
    let mut s = november();
    s.spent
        .insert(LedgerCategory::Housing, total(&["$1,850.00"], &[&rent]));
    s.spent
        .insert(LedgerCategory::Food, total(&["$198.49"], &[&food, &more]));
    s.income = total(&["$3,420.00"], &[]);
    s.subscriptions = vec![
        subscription(
            "Quillfeather Streaming",
            "$15.99",
            Some(LedgerCadence::Monthly),
        ),
        subscription(
            "Bramblecloud Storage",
            "$2.99",
            Some(LedgerCadence::Monthly),
        ),
        subscription(
            "Fernhollow Yearly Pass",
            "$60.00",
            Some(LedgerCadence::Yearly),
        ),
    ];
    s.bills = vec![LedgerBill {
        payee: "Harborlight Utilities".into(),
        amount: cash("$101.44"),
        due: date(2026, 12, 9),
        entries: vec![],
    }];
    let view = View::new(s, vec![rent, food, more]);
    assert_eq!(view.as_of, "As of Nov 30, 2026");
    let tiles: Vec<_> = (view.tiles.iter())
        .map(|t| (t.figure, t.label.as_str(), t.value.clone(), t.notes.clone()))
        .collect();
    assert_eq!(
        tiles,
        [
            (
                Figure::Spent,
                "Spent in November",
                vec!["$2,048.49".into()],
                vec!["In 2 categories".into()]
            ),
            (Figure::Income, "Income", vec!["$3,420.00".into()], vec![]),
            // The yearly pass is $5.00 of each month.
            (
                Figure::Subscriptions,
                "Subscriptions",
                vec!["3".into()],
                vec!["$23.98 a month".into()]
            ),
            (
                Figure::Bills,
                "Bills due in 30 days",
                vec!["1".into()],
                vec!["$101.44 in all".into()]
            ),
        ]
    );
    assert_eq!(view.bills[0].detail, "Due Dec 9, in 9 days");
    assert_eq!(view.subscriptions[2].tag, "Yearly");
    // The longest bar is the whole track; the other is drawn to its scale, its sum in words.
    let bars = &view.categories[0].bars;
    assert_eq!(
        (bars[0].label, bars[0].amount.as_str(), bars[0].share),
        ("Housing", "$1,850.00", 1.)
    );
    assert_eq!(
        (bars[1].label, bars[1].amount.as_str()),
        ("Food", "$198.49")
    );
    assert!((bars[1].share - 198.49 / 1850.).abs() < 1e-6);
}

#[test]
fn two_currencies_are_two_totals_and_two_scales() {
    let mut s = november();
    s.spent
        .insert(LedgerCategory::Food, total(&["€12.00", "$40.00"], &[]));
    s.spent
        .insert(LedgerCategory::Subscriptions, total(&["€9.99"], &[]));
    s.subscriptions = vec![
        subscription(
            "Ottilie Language Lessons",
            "€9.99",
            Some(LedgerCadence::Monthly),
        ),
        subscription(
            "Bramblecloud Storage",
            "$5.00",
            Some(LedgerCadence::Monthly),
        ),
        // Fifty-two weeks of $5.00 are not a whole number of cents a month.
        subscription(
            "Brightkettle Coffee Club",
            "$5.00",
            Some(LedgerCadence::Weekly),
        ),
        subscription("Glimmerpost Letters", "$4.00", None),
    ];
    let view = View::new(s, vec![]);
    // Never converted or added across: one line per currency, in code order.
    assert_eq!(view.tiles[0].value, ["€21.99", "$40.00"]);
    assert_eq!(view.tiles[0].notes, ["In 2 categories"]);
    assert!(!view.is_empty());
    assert_eq!(
        view.tiles[2].notes,
        [
            "€9.99 a month",
            "about $26.67 a month",
            "1 not counted: how often it charges is not known yet",
        ]
    );
    assert_eq!(view.tiles[2].value, ["4"]);
    let scales: Vec<(&str, Vec<(&str, &str)>)> = (view.categories.iter())
        .map(|b| {
            (
                b.currency,
                b.bars
                    .iter()
                    .map(|x| (x.label, x.amount.as_str()))
                    .collect(),
            )
        })
        .collect();
    assert_eq!(
        scales,
        [
            ("EUR", vec![("Food", "€12.00"), ("Subscriptions", "€9.99")]),
            ("USD", vec![("Food", "$40.00")]),
        ]
    );
    assert_eq!(view.categories[1].bars[0].share, 1.);
}

#[test]
fn no_bills_say_nothing_is_due_and_by_when() {
    let view = View::new(november(), vec![]);
    let bills = &view.tiles[3];
    assert_eq!(bills.value, ["None"]);
    assert_eq!(bills.notes, ["Nothing due by Dec 30"]);
    assert!(view.bills.is_empty());
    assert_eq!(view.tiles[0].value, ["Nothing spent"]);
    assert_eq!(view.tiles[1].value, ["None recorded"]);
    assert!(view.is_empty());
}

#[test]
fn a_long_payee_is_cut_in_its_row_and_whole_in_the_panel() {
    let long = "The Very Long Name Community Credit Union Membership Dues Department";
    let mut s = november();
    s.subscriptions = vec![subscription(long, "$60.00", Some(LedgerCadence::Yearly))];
    let view = View::new(s, vec![]);
    let row = &view.subscriptions[0];
    assert_eq!(row.payee.chars().count(), PAYEE_CHARS);
    assert_eq!(row.payee, "The Very Long Name Community Credit Uni…");
    // The amount is its own field, so no payee pushes it off the row.
    assert_eq!(row.amount, "$60.00");
    let panel = view.panel(Figure::Subscription(0)).unwrap();
    assert_eq!(panel.title, long);
}

#[test]
fn untrusted_text_is_one_line_in_its_own_order() {
    // A right-to-left override would draw "$1.99" as "99.1$"; a line break would split a row.
    assert_eq!(
        plain("Quill\u{202E}feather\n\t Streaming\u{0007}"),
        "Quillfeather Streaming"
    );
    assert_eq!(plain("  \u{2066}\u{2069} "), "");
}

#[test]
fn coverage_says_none_one_and_many() {
    assert_eq!(
        coverage_line(&LedgerCoverage::default()),
        "No documents read"
    );
    let unread = |n: usize| {
        (0..n)
            .map(|i| LedgerUnread {
                origin: file(&format!("scan-{i}.jpg")),
                reason: "No text could be read from the image.".into(),
            })
            .collect()
    };
    let dropped = |n: usize| {
        (0..n)
            .map(|i| LedgerDropped {
                origin: file("checking.pdf"),
                line: Some(i as u32 + 1),
                reason: "The amount was not on the cited line.".into(),
            })
            .collect()
    };
    let one = LedgerCoverage {
        read: 1,
        failed: unread(1),
        kept: 0,
        dropped: dropped(1),
    };
    assert_eq!(
        coverage_line(&one),
        "1 document read, 1 could not be read, 1 number dropped"
    );
    let many = LedgerCoverage {
        read: 41,
        failed: unread(2),
        kept: 120,
        dropped: dropped(3),
    };
    assert_eq!(
        coverage_line(&many),
        "41 documents read, 2 could not be read, 3 numbers dropped"
    );
    let mut s = november();
    s.coverage = many;
    let view = View::new(s, vec![]);
    assert_eq!(view.unread[1].source, "scan-1.jpg");
    assert_eq!(view.dropped[2].source, "checking.pdf, line 3");
    assert_eq!(
        view.dropped[2].reason,
        "The amount was not on the cited line."
    );
}

#[test]
fn the_panel_lists_both_lines_behind_a_price_change() {
    let october = entry(
        LedgerKind::Subscription,
        "Quillfeather Streaming",
        "$15.99",
        date(2026, 10, 8),
        file("checking-2026-10.pdf"),
        (Some(2), 14),
        "10/08  QUILLFEATHER STREAMING   $15.99",
    );
    let mail = LedgerOrigin::Mail {
        file: PathBuf::from("Mail/inbox.mbox"),
        message_id: "<q11@example.invalid>".into(),
    };
    let november_charge = entry(
        LedgerKind::Subscription,
        "Quillfeather Streaming",
        "$17.99",
        date(2026, 11, 8),
        mail,
        (None, 3),
        "Your plan is now $17.99 a month.",
    );
    let mut s = november();
    s.price_changes = vec![LedgerPriceChange {
        payee: "Quillfeather Streaming".into(),
        was: cash("$15.99"),
        now: cash("$17.99"),
        entries: vec![october.id.clone(), november_charge.id.clone()],
    }];
    let view = View::new(s.clone(), vec![october.clone(), november_charge.clone()]);
    assert_eq!(view.price_changes[0].detail, "Was $15.99, up $2.00");
    let panel = view.panel(Figure::PriceChange(0)).unwrap();
    assert_eq!(panel.title, "Quillfeather Streaming");
    assert_eq!(panel.value, ["$17.99"]);
    assert_eq!(panel.notes, ["Was $15.99, up $2.00"]);
    assert_eq!(
        panel.rows,
        [
            SourceRow {
                file: "checking-2026-10.pdf".into(),
                place: "Page 2, line 14".into(),
                quote: "10/08 QUILLFEATHER STREAMING $15.99".into(),
                entry: "$15.99 · Oct 8 · Quillfeather Streaming".into(),
            },
            SourceRow {
                file: "inbox.mbox".into(),
                place: "Message <q11@example.invalid>, line 3".into(),
                quote: "Your plan is now $17.99 a month.".into(),
                entry: "$17.99 · Nov 8 · Quillfeather Streaming".into(),
            },
        ]
    );
    assert_eq!(panel.missing, 0);
    // An entry whose source was not loaded is counted, not dropped from the panel unsaid.
    let view = View::new(s, vec![november_charge]);
    let panel = view.panel(Figure::PriceChange(0)).unwrap();
    assert_eq!((panel.rows.len(), panel.missing), (1, 1));
}

#[test]
fn months_step_through_explicit_states() {
    let mut model = Model::default();
    assert!(matches!(model.screen(), Screen::Empty(None)));
    assert_eq!(model.title(), "Dashboard");
    let mut full = november();
    full.bills = vec![LedgerBill {
        payee: "Harborlight Utilities".into(),
        amount: cash("$101.44"),
        due: date(2026, 12, 9),
        entries: vec![],
    }];
    let mut october = november();
    october.month = date(2026, 10, 1);
    model.set(
        date(2026, 11, 20),
        Load::Ready(Box::new(View::new(full, vec![]))),
    );
    model.set(
        date(2026, 10, 1),
        Load::Ready(Box::new(View::new(october, vec![]))),
    );
    model.set(date(2026, 9, 1), Load::Failed("permission denied".into()));
    model.set(date(2026, 12, 1), Load::Loading);
    // Added months do not move the page off the first one it showed.
    assert_eq!(model.month(), Some(date(2026, 11, 1)));
    model.show_latest();
    assert!(matches!(model.screen(), Screen::Loading));
    assert_eq!(
        (model.title().as_str(), model.later()),
        ("December 2026", None)
    );
    assert!(!model.step(true));
    assert!(model.step(false));
    assert!(matches!(model.screen(), Screen::Ready(_)));
    model.pick(Figure::Bills);
    assert_eq!(model.panel().unwrap().title, "Bills due in 30 days");
    // Picked again, the panel closes; a figure the month lacks opens none.
    model.pick(Figure::Bills);
    assert_eq!(model.panel(), None);
    model.pick(Figure::Bill(7));
    assert_eq!(model.panel(), None);
    model.pick(Figure::Bill(0));
    assert!(model.step(false));
    assert_eq!(model.picked(), None);
    assert!(matches!(model.screen(), Screen::Empty(Some(_))));
    assert!(model.step(false));
    assert!(matches!(
        model.screen(),
        Screen::Failed("permission denied")
    ));
    assert_eq!(model.earlier(), None);
    assert!(!model.step(false));
}
