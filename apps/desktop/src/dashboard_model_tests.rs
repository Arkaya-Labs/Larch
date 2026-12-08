//! The Dashboard's presentation model on synthetic months: invented payees, files and lines.
use std::collections::BTreeMap;
use std::path::PathBuf;

use chrono::NaiveDate;
use larch_app::contract::{
    LedgerBill, LedgerCadence, LedgerCategory, LedgerCoverage, LedgerDropped, LedgerEntry,
    LedgerEntryId, LedgerKind, LedgerMoney, LedgerOrigin, LedgerPriceChange, LedgerSource,
    LedgerSubscription, LedgerSummary, LedgerTotal, LedgerUnread,
};

use super::{
    Figure, Model, Month, PAYEE_MAX, Panel, SourceRow, State, Stop, TileKind, View, clean,
    coverage_line,
};

fn d(y: i32, m: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, day).unwrap()
}

fn money(text: &str) -> LedgerMoney {
    LedgerMoney::parse(text).unwrap()
}

/// An entry of `kind` on `line` (and `page`) of `file`, whose line is `quote`.
#[allow(clippy::too_many_arguments)]
fn entry(
    file: &str,
    page: Option<u32>,
    line: u32,
    kind: LedgerKind,
    payee: &str,
    amount: &str,
    date: NaiveDate,
    category: LedgerCategory,
    quote: &str,
) -> LedgerEntry {
    let source = LedgerSource {
        origin: LedgerOrigin::File {
            path: PathBuf::from(format!("/home/sam/Statements/{file}")),
        },
        sha256: format!("{:064x}", file.len() * 1000 + line as usize),
        line,
        page,
        quote: quote.into(),
    };
    LedgerEntry {
        id: LedgerEntryId::of(&source, kind),
        kind,
        payee: payee.into(),
        amount: money(amount),
        date,
        due: None,
        category,
        source,
    }
}

/// The total of `entries`, as the ledger adds it up: one sum per currency, in code order.
fn total(entries: &[&LedgerEntry]) -> LedgerTotal {
    let mut by: BTreeMap<&str, LedgerMoney> = BTreeMap::new();
    for e in entries {
        by.entry(e.amount.currency.code())
            .and_modify(|m| m.minor += e.amount.minor)
            .or_insert(e.amount);
    }
    LedgerTotal {
        amounts: by.into_values().collect(),
        entries: entries.iter().map(|e| e.id.clone()).collect(),
    }
}

fn empty_month() -> LedgerSummary {
    LedgerSummary {
        month: d(2026, 11, 1),
        as_of: d(2026, 11, 28),
        spent: BTreeMap::new(),
        income: LedgerTotal::default(),
        subscriptions: vec![],
        bills: vec![],
        price_changes: vec![],
        renewals: vec![],
        coverage: LedgerCoverage::default(),
    }
}

/// A November of rent, groceries, pay, two subscriptions (one seen twice) and a power bill.
fn november() -> (LedgerSummary, Vec<LedgerEntry>) {
    use LedgerCategory as C;
    use LedgerKind as K;
    let rent = entry(
        "checking-2026-11.pdf",
        Some(1),
        12,
        K::Charge,
        "Maple Court Rentals",
        "$1,650.00",
        d(2026, 11, 1),
        C::Housing,
        "11/01 MAPLE COURT RENTALS  -1,650.00",
    );
    let food = entry(
        "card-2026-11.pdf",
        Some(2),
        14,
        K::Charge,
        "Greenleaf Market",
        "$212.40",
        d(2026, 11, 9),
        C::Food,
        "11/09 GREENLEAF MARKET #12  212.40",
    );
    let pay = entry(
        "checking-2026-11.pdf",
        Some(1),
        20,
        K::Income,
        "Harbor Tools Inc",
        "$3,100.00",
        d(2026, 11, 15),
        C::Income,
        "11/15 PAYROLL HARBOR TOOLS  3,100.00",
    );
    let tune_oct = entry(
        "card-2026-10.pdf",
        Some(2),
        31,
        K::Subscription,
        "Tunefield",
        "$10.99",
        d(2026, 10, 14),
        C::Subscriptions,
        "10/14 TUNEFIELD MUSIC  10.99",
    );
    let tune_nov = entry(
        "card-2026-11.pdf",
        Some(2),
        33,
        K::Subscription,
        "Tunefield",
        "$12.99",
        d(2026, 11, 14),
        C::Subscriptions,
        "11/14 TUNEFIELD MUSIC  12.99",
    );
    let cloud = entry(
        "card-2026-11.pdf",
        Some(3),
        4,
        K::Subscription,
        "Nimbus Drive",
        "$120.00",
        d(2026, 11, 3),
        C::Subscriptions,
        "11/03 NIMBUS DRIVE ANNUAL  120.00",
    );
    let mut power = entry(
        "riverside-power-nov.pdf",
        None,
        8,
        K::BillDue,
        "Riverside Power",
        "$84.20",
        d(2026, 11, 20),
        C::Utilities,
        "Amount due by Dec 2: $84.20",
    );
    power.due = Some(d(2026, 12, 2));
    let summary = LedgerSummary {
        spent: BTreeMap::from([
            (C::Housing, total(&[&rent])),
            (C::Food, total(&[&food])),
            (C::Subscriptions, total(&[&tune_nov, &cloud])),
        ]),
        income: total(&[&pay]),
        subscriptions: vec![
            LedgerSubscription {
                payee: "Tunefield".into(),
                amount: money("$12.99"),
                cadence: Some(LedgerCadence::Monthly),
                last_seen: d(2026, 11, 14),
                entries: vec![tune_oct.id.clone(), tune_nov.id.clone()],
            },
            LedgerSubscription {
                payee: "Nimbus Drive".into(),
                amount: money("$120.00"),
                cadence: Some(LedgerCadence::Yearly),
                last_seen: d(2026, 11, 3),
                entries: vec![cloud.id.clone()],
            },
        ],
        bills: vec![LedgerBill {
            payee: "Riverside Power".into(),
            amount: money("$84.20"),
            due: d(2026, 12, 2),
            entries: vec![power.id.clone()],
        }],
        price_changes: vec![LedgerPriceChange {
            payee: "Tunefield".into(),
            was: money("$10.99"),
            now: money("$12.99"),
            entries: vec![tune_oct.id.clone(), tune_nov.id.clone()],
        }],
        coverage: LedgerCoverage {
            read: 41,
            kept: 6,
            ..LedgerCoverage::default()
        },
        ..empty_month()
    };
    let entries = vec![rent, food, pay, tune_oct, tune_nov, cloud, power];
    (summary, entries)
}

fn tile(view: &View, kind: TileKind) -> &super::Tile {
    view.tiles
        .iter()
        .find(|t| t.figure == Figure::Tile(kind))
        .unwrap()
}

#[test]
fn the_tiles_say_a_month_in_words() {
    let (summary, entries) = november();
    let view = View::of(&summary, &entries);
    assert_eq!(super::title(view.month), "November 2026");
    assert_eq!(view.as_of, "Made Nov 28, 2026");
    let spent = tile(&view, TileKind::Spent);
    assert_eq!(spent.label, "Spent in November");
    // Rent, groceries and both subscriptions charged in November.
    assert_eq!(spent.values, ["$1,995.39"]);
    assert_eq!(spent.note.as_deref(), Some("3 categories"));
    assert_eq!(tile(&view, TileKind::Income).values, ["$3,100.00"]);
    // $12.99 a month and $120.00 a year, which is $10.00 a month.
    let subs = tile(&view, TileKind::Subscriptions);
    assert_eq!(subs.label, "Subscriptions a month");
    assert_eq!(subs.values, ["$22.99"]);
    assert_eq!(subs.note.as_deref(), Some("2 subscriptions"));
    let bills = tile(&view, TileKind::Bills);
    assert_eq!(bills.label, "Bills due in 30 days");
    assert_eq!(bills.values, ["$84.20"]);
    assert_eq!(
        bills.note.as_deref(),
        Some("1 bill · next Riverside Power, Dec 2")
    );
    assert!(!view.is_empty() && !view.mixed);
}

#[test]
fn the_rows_say_each_amount_and_date_in_words() {
    let (summary, entries) = november();
    let view = View::of(&summary, &entries);
    let bill = &view.bills[0];
    assert_eq!(
        (
            bill.payee.as_str(),
            bill.amount.as_str(),
            bill.detail.as_str()
        ),
        ("Riverside Power", "$84.20", "Due Dec 2 · in 4 days")
    );
    let change = &view.price_changes[0];
    assert_eq!(
        (change.amount.as_str(), change.detail.as_str()),
        ("$12.99", "Was $10.99 · up $2.00")
    );
    // By payee.
    let subs: Vec<_> = view
        .subscriptions
        .iter()
        .map(|r| (r.payee.as_str(), r.amount.as_str(), r.detail.as_str()))
        .collect();
    assert_eq!(
        subs,
        [
            ("Nimbus Drive", "$120.00 a year", "Last charged Nov 3"),
            ("Tunefield", "$12.99 a month", "Last charged Nov 14"),
        ]
    );
    // Largest first, each bar against the largest in its currency.
    let cats: Vec<_> = view
        .categories
        .iter()
        .map(|c| (c.name, c.bars[0].amount.as_str()))
        .collect();
    assert_eq!(
        cats,
        [
            ("Housing", "$1,650.00"),
            ("Food", "$212.40"),
            ("Subscriptions", "$132.99")
        ]
    );
    assert_eq!(view.categories[0].bars[0].share, 1.);
    assert!((view.categories[1].bars[0].share - 212.40 / 1650.).abs() < 1e-6);
}

#[test]
fn two_currencies_are_two_totals_never_added_together() {
    use LedgerCategory as C;
    let (mut summary, mut entries) = november();
    let cafe = entry(
        "card-eu-2026-11.pdf",
        Some(1),
        5,
        LedgerKind::Charge,
        "Café Lindenhof",
        "€48.50",
        d(2026, 11, 21),
        C::Food,
        "21.11 CAFE LINDENHOF 48,50",
    );
    let groceries = entries[1].clone();
    summary.spent.insert(C::Food, total(&[&groceries, &cafe]));
    entries.push(cafe);
    let view = View::of(&summary, &entries);
    assert_eq!(tile(&view, TileKind::Spent).values, ["€48.50", "$1,995.39"]);
    assert!(view.mixed);
    let food = view
        .categories
        .iter()
        .find(|c| c.figure == Figure::Category(C::Food))
        .unwrap();
    let bars: Vec<_> = food
        .bars
        .iter()
        .map(|b| (b.currency, b.amount.as_str(), b.share))
        .collect();
    // The only euro category is the largest in euros.
    assert_eq!(bars[0], ("EUR", "€48.50", 1.));
    assert_eq!(bars[1].1, "$212.40");
}

#[test]
fn zero_bills_say_none_is_due_and_until_when() {
    let (mut summary, entries) = november();
    summary.bills.clear();
    let view = View::of(&summary, &entries);
    let bills = tile(&view, TileKind::Bills);
    assert_eq!(bills.values, ["None due"]);
    assert_eq!(bills.note.as_deref(), Some("Nothing due by Dec 28"));
    assert!(view.bills.is_empty());
    assert!(!view.figures().iter().any(|f| matches!(f, Figure::Bill(_))));
    // Its panel says nothing is behind it, not that nothing was left out.
    let panel = view.panel(Figure::Tile(TileKind::Bills)).unwrap();
    assert!(panel.rows.is_empty());
    assert_eq!(panel.none, "No lines are behind this figure.");
}

#[test]
fn a_long_payee_is_cut_on_its_row_and_whole_in_its_panel() {
    let (mut summary, entries) = november();
    let long = "The Extremely Long Named Northern Riverside Municipal Power And Light Cooperative";
    // A new line and a direction override from the document go; the name stays.
    summary.bills[0].payee =
        "The Extremely Long Named\n Northern\u{202E} Riverside Municipal Power And Light Cooperative"
            .into();
    let view = View::of(&summary, &entries);
    let row = &view.bills[0];
    assert_eq!(row.full, long);
    assert_eq!(row.payee.chars().count(), PAYEE_MAX);
    assert!(row.payee.ends_with('…'));
    assert!(long.starts_with(row.payee.trim_end_matches('…')));
    assert_eq!(view.panel(row.figure).unwrap().title, long);
    // The tile names the next bill cut too.
    let note = tile(&view, TileKind::Bills).note.clone().unwrap();
    assert!(note.contains(&row.payee), "{note}");
}

#[test]
fn a_cut_never_splits_what_the_eye_reads_as_one_character() {
    // "é" written as e and a combining accent is one character on screen.
    let name = "e\u{301}".repeat(PAYEE_MAX + 5);
    let cut = super::cut(&name, PAYEE_MAX);
    assert_eq!(cut, format!("{}…", "e\u{301}".repeat(PAYEE_MAX - 1)));
    assert_eq!(super::cut("Tunefield", PAYEE_MAX), "Tunefield");
    assert_eq!(clean("  Two\tspaces\r\n here  "), "Two spaces here");
    // A quoted line keeps its columns; a direction override in it goes.
    assert_eq!(
        super::line("11/14 \u{202E}TUNEFIELD    12.99\t"),
        "11/14 TUNEFIELD    12.99 "
    );
}

#[test]
fn coverage_is_worded_for_none_one_and_many() {
    assert_eq!(coverage_line(0, 0, 0), "No documents read");
    assert_eq!(
        coverage_line(0, 2, 0),
        "No documents read, 2 could not be read"
    );
    assert_eq!(
        coverage_line(1, 1, 1),
        "1 document read, 1 could not be read, 1 number dropped"
    );
    assert_eq!(
        coverage_line(41, 2, 3),
        "41 documents read, 2 could not be read, 3 numbers dropped"
    );
    assert_eq!(coverage_line(41, 0, 0), "41 documents read");
}

#[test]
fn a_figure_of_two_entries_lists_both_sources_in_its_panel() {
    let (summary, entries) = november();
    let view = View::of(&summary, &entries);
    let tune = view
        .subscriptions
        .iter()
        .find(|r| r.full == "Tunefield")
        .unwrap();
    let Panel {
        title, value, rows, ..
    } = view.panel(tune.figure).unwrap();
    assert_eq!(title, "Tunefield");
    assert_eq!(value, ["$12.99 a month", "Last charged Nov 14"]);
    assert_eq!(
        rows,
        [
            SourceRow {
                what: "Tunefield · $10.99 · Oct 14".into(),
                file: "card-2026-10.pdf".into(),
                place: "page 2, line 31".into(),
                quote: Some("10/14 TUNEFIELD MUSIC  10.99".into()),
                why: None,
            },
            SourceRow {
                what: "Tunefield · $12.99 · Nov 14".into(),
                file: "card-2026-11.pdf".into(),
                place: "page 2, line 33".into(),
                quote: Some("11/14 TUNEFIELD MUSIC  12.99".into()),
                why: None,
            },
        ]
    );
    // A file with no pages gives its line alone.
    let bill = view.panel(view.bills[0].figure).unwrap();
    assert_eq!(bill.rows[0].place, "line 8");
}

#[test]
fn an_entry_missing_from_the_month_is_said_not_skipped() {
    let (summary, mut entries) = november();
    entries.retain(|e| e.payee != "Riverside Power");
    let view = View::of(&summary, &entries);
    let rows = view.panel(view.bills[0].figure).unwrap().rows;
    assert_eq!(rows.len(), 1);
    assert!(rows[0].what.starts_with("Entry "));
    assert_eq!(
        rows[0].why.as_deref(),
        Some("Its line is not among this month's entries.")
    );
}

#[test]
fn the_coverage_panel_lists_what_was_left_out_and_why() {
    let (mut summary, entries) = november();
    summary.coverage.failed = vec![LedgerUnread {
        origin: LedgerOrigin::File {
            path: "/home/sam/Statements/scan-0007.pdf".into(),
        },
        reason: "The scan has no text.".into(),
    }];
    summary.coverage.dropped = vec![LedgerDropped {
        origin: LedgerOrigin::Mail {
            file: "/home/sam/Mail/bills.mbox".into(),
            message_id: "<k2@example.invalid>".into(),
        },
        line: Some(40),
        reason: "$1,850 may be thousands or decimals.".into(),
    }];
    let view = View::of(&summary, &entries);
    assert_eq!(
        view.coverage,
        "41 documents read, 1 could not be read, 1 number dropped"
    );
    let panel = view.panel(Figure::Coverage).unwrap();
    assert_eq!(panel.none, "Nothing was left out.");
    let rows: Vec<_> = panel
        .rows
        .iter()
        .map(|r| {
            (
                r.what.as_str(),
                r.file.as_str(),
                r.place.as_str(),
                r.why.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        rows,
        [
            (
                "Could not be read",
                "scan-0007.pdf",
                "",
                Some("The scan has no text.")
            ),
            (
                "Number dropped",
                "bills.mbox",
                "message <k2@example.invalid>, line 40",
                Some("$1,850 may be thousands or decimals.")
            ),
        ]
    );
}

#[test]
fn subscriptions_add_up_by_the_month_and_say_what_they_leave_out() {
    let (mut summary, entries) = november();
    let weekly = LedgerSubscription {
        payee: "Daily Crumb Bakery".into(),
        amount: money("$5.00"),
        cadence: Some(LedgerCadence::Weekly),
        last_seen: d(2026, 11, 27),
        entries: vec![],
    };
    let unknown = LedgerSubscription {
        payee: "Puzzlebox".into(),
        amount: money("$3.99"),
        cadence: None,
        ..weekly.clone()
    };
    summary.subscriptions.extend([weekly, unknown]);
    let view = View::of(&summary, &entries);
    let subs = tile(&view, TileKind::Subscriptions);
    // $5.00 a week is $21.67 a month (52 weeks in 12 months), beside $22.99.
    assert_eq!(subs.values, ["$44.66"]);
    assert_eq!(
        subs.note.as_deref(),
        Some("4 subscriptions · 1 not counted, cadence not known yet")
    );
    let puzzle = view
        .subscriptions
        .iter()
        .find(|r| r.full == "Puzzlebox")
        .unwrap();
    assert_eq!(puzzle.amount, "$3.99");
    assert_eq!(
        puzzle.detail,
        "Last charged Nov 27 · how often is not known yet"
    );
}

#[test]
fn a_sum_past_what_a_number_holds_says_so_and_the_last_dates_do_not_panic() {
    let (mut summary, entries) = november();
    // A weekly sum this large is more than an i64 holds once made monthly, even on its own.
    summary.subscriptions.clear();
    summary.subscriptions.push(LedgerSubscription {
        payee: "Boundless Weekly".into(),
        amount: LedgerMoney {
            minor: i64::MAX / 2,
            currency: money("$1.00").currency,
        },
        cadence: Some(LedgerCadence::Weekly),
        last_seen: d(2026, 11, 27),
        entries: vec![],
    });
    let view = View::of(&summary, &entries);
    assert_eq!(
        tile(&view, TileKind::Subscriptions).values,
        ["Too large to add up"]
    );

    // Thirty days past the last date a calendar holds is no date at all.
    let mut summary = empty_month();
    summary.as_of = NaiveDate::MAX;
    let view = View::of(&summary, &[]);
    assert_eq!(
        tile(&view, TileKind::Bills).note.as_deref(),
        Some("Nothing due")
    );
}

#[test]
fn loading_empty_and_failed_months_are_states_of_their_own() {
    let mut model = Model::default();
    assert!(matches!(model.state(), State::Empty(None)));
    assert_eq!(model.title(), None);
    model.set(d(2026, 11, 1), Month::Loading);
    assert!(matches!(model.state(), State::Loading));
    assert_eq!(model.title().as_deref(), Some("November 2026"));
    model.set(
        d(2026, 11, 1),
        Month::Failed("The ledger file is locked.".into()),
    );
    assert!(matches!(
        model.state(),
        State::Failed("The ledger file is locked.")
    ));
    let mut quiet = empty_month();
    quiet.coverage.read = 3;
    model.ready(&quiet, &[]);
    let State::Empty(Some(view)) = model.state() else {
        panic!("a month with nothing in it is empty")
    };
    assert_eq!(view.coverage, "3 documents read");
    let (summary, entries) = november();
    model.ready(&summary, &entries);
    assert!(matches!(model.state(), State::Ready(_)));
}

#[test]
fn the_keyboard_reaches_every_figure_and_the_month_switcher() {
    let (summary, entries) = november();
    let mut model = Model::default();
    model.ready(&summary, &entries);
    let mut october = empty_month();
    october.month = d(2026, 10, 1);
    model.set(
        d(2026, 10, 1),
        Month::Ready(Box::new(View::of(&october, &[]))),
    );
    assert_eq!(model.title().as_deref(), Some("November 2026"));
    assert_eq!(model.earlier(), Some(d(2026, 10, 1)));
    assert_eq!(model.later(), None);
    let stops = model.stops();
    // Earlier, 4 tiles, a price change, a bill, 2 subscriptions, 3 categories, coverage.
    assert_eq!(stops.len(), 13);
    assert_eq!(stops[0], Stop::Earlier);
    assert_eq!(stops[1], Stop::Figure(Figure::Tile(TileKind::Spent)));
    assert_eq!(stops[12], Stop::Figure(Figure::Coverage));
    // Every figure the page draws is a stop.
    let view = model.view().unwrap();
    for f in view.figures() {
        assert!(stops.contains(&Stop::Figure(f)), "{f:?}");
        assert!(view.panel(f).is_some(), "{f:?}");
    }
    // Tab goes round; Enter opens; the open panel follows Tab; Esc closes it.
    model.prev();
    assert_eq!(model.cursor(), Some(Stop::Figure(Figure::Coverage)));
    model.next();
    model.next();
    assert_eq!(
        model.cursor(),
        Some(Stop::Figure(Figure::Tile(TileKind::Spent)))
    );
    assert_eq!(model.activate(), None);
    assert_eq!(model.open(), Some(Figure::Tile(TileKind::Spent)));
    model.next();
    assert_eq!(model.open(), Some(Figure::Tile(TileKind::Income)));
    model.close();
    assert_eq!(model.open(), None);
    // Enter on Earlier switches the month; the panel closes.
    model.select(Figure::Bill(0));
    while model.cursor() != Some(Stop::Earlier) {
        model.next();
    }
    assert_eq!(model.activate(), Some(d(2026, 10, 1)));
    assert_eq!(model.title().as_deref(), Some("October 2026"));
    assert_eq!(model.open(), None);
    // October has no earlier month, so the stop goes; Tab starts again at Later.
    assert_eq!(model.cursor(), None);
    model.next();
    assert_eq!(model.cursor(), Some(Stop::Later));
}

#[test]
fn a_month_that_changes_while_shown_closes_its_panel() {
    let (summary, entries) = november();
    let mut model = Model::default();
    model.ready(&summary, &entries);
    model.select(Figure::Bill(0));
    model.set(d(2026, 11, 1), Month::Loading);
    assert_eq!((model.open(), model.cursor()), (None, None));
    assert!(model.panel().is_none());
}
