//! The Dashboard's presentation model on synthetic months: invented payees, files and lines.
use std::collections::BTreeMap;
use std::path::PathBuf;

use chrono::NaiveDate;
use larch_app::contract::{
    DashboardProblem, DashboardProgress, DashboardRefresh, DashboardSource, DashboardSourceKind,
    LedgerBill, LedgerCadence, LedgerCategory, LedgerCoverage, LedgerDropped, LedgerEntry,
    LedgerEntryId, LedgerKind, LedgerMoney, LedgerOrigin, LedgerPriceChange, LedgerSource,
    LedgerSubscription, LedgerSummary, LedgerTotal, LedgerUnread,
};

use super::{
    FIRST_RUN, Figure, HomeLine, Model, Month, PAYEE_MAX, Panel, Problem, SourceRow, State, Status,
    Stop, TileKind, View, clean, counts, coverage_line,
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
    let panel = view.panel(Figure::Tile(TileKind::Bills), None).unwrap();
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
    assert_eq!(view.panel(row.figure, None).unwrap().title, long);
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
    assert_eq!(coverage_line(0, 0, 0, 0), "No documents read");
    assert_eq!(
        coverage_line(0, 2, 0, 0),
        "No documents read, 2 could not be read"
    );
    assert_eq!(
        coverage_line(1, 1, 1, 1),
        "1 document read, 1 could not be read, 1 number dropped, 1 payment may be counted twice"
    );
    assert_eq!(
        coverage_line(41, 2, 3, 2),
        "41 documents read, 2 could not be read, 3 numbers dropped, 2 payments may be counted \
         twice"
    );
    assert_eq!(coverage_line(41, 0, 0, 0), "41 documents read");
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
    } = view.panel(tune.figure, None).unwrap();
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
                open: Some("/home/sam/Statements/card-2026-10.pdf".into()),
            },
            SourceRow {
                what: "Tunefield · $12.99 · Nov 14".into(),
                file: "card-2026-11.pdf".into(),
                place: "page 2, line 33".into(),
                quote: Some("11/14 TUNEFIELD MUSIC  12.99".into()),
                why: None,
                open: Some("/home/sam/Statements/card-2026-11.pdf".into()),
            },
        ]
    );
    // A file with no pages gives its line alone.
    let bill = view.panel(view.bills[0].figure, None).unwrap();
    assert_eq!(bill.rows[0].place, "line 8");
}

#[test]
fn an_entry_missing_from_the_month_is_said_not_skipped() {
    let (summary, mut entries) = november();
    entries.retain(|e| e.payee != "Riverside Power");
    let view = View::of(&summary, &entries);
    let rows = view.panel(view.bills[0].figure, None).unwrap().rows;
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
    let panel = view.panel(Figure::Coverage, None).unwrap();
    assert_eq!(panel.none, "Nothing was left out.");
    // A file can be opened; a message in a mail file is not one the system opens on its own.
    let open: Vec<_> = panel.rows.iter().map(|r| r.open.as_deref()).collect();
    assert_eq!(
        open,
        [
            Some(std::path::Path::new("/home/sam/Statements/scan-0007.pdf")),
            None
        ]
    );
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
fn a_payment_that_may_be_counted_twice_is_listed_with_the_other() {
    let (mut summary, entries) = november();
    let line = entry(
        "card-2026-11.pdf",
        Some(1),
        14,
        LedgerKind::Charge,
        "Corner Grocer",
        "$12.50",
        d(2026, 11, 14),
        LedgerCategory::Food,
        "11/14 CORNER GROCER 12.50",
    );
    let receipt = entry(
        "receipt-corner-grocer.txt",
        None,
        9,
        LedgerKind::Charge,
        "Corner Grocer",
        "$12.50",
        d(2026, 11, 15),
        LedgerCategory::Food,
        "TOTAL $12.50",
    );
    summary.coverage.maybe_same = vec![[line, receipt]];
    let view = View::of(&summary, &entries);
    assert_eq!(
        view.coverage,
        "41 documents read, 1 payment may be counted twice"
    );
    let panel = view.panel(Figure::Coverage, None).unwrap();
    let rows: Vec<_> = (panel.rows.iter())
        .map(|r| {
            (
                r.what.as_str(),
                r.file.as_str(),
                r.place.as_str(),
                r.quote.as_deref(),
                r.why.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        rows,
        [
            (
                "Corner Grocer · $12.50 · Nov 14",
                "card-2026-11.pdf",
                "page 1, line 14",
                Some("11/14 CORNER GROCER 12.50"),
                Some(
                    "Maybe the same payment as the one in receipt-corner-grocer.txt on Nov 15: \
                     both are counted"
                )
            ),
            (
                "Corner Grocer · $12.50 · Nov 15",
                "receipt-corner-grocer.txt",
                "line 9",
                Some("TOTAL $12.50"),
                Some(
                    "Maybe the same payment as the one in card-2026-11.pdf on Nov 14: both are \
                     counted"
                )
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
        assert!(view.panel(f, None).is_some(), "{f:?}");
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

fn progress(done: usize, total: usize, read: usize) -> DashboardProgress {
    DashboardProgress {
        sources_done: done,
        sources_total: total,
        documents_read: read,
        ..Default::default()
    }
}

/// A statements folder and a mail export, as the core lists them.
fn two_sources() -> Vec<DashboardSource> {
    vec![
        DashboardSource {
            id: "a1b2c3d4e5f60718".into(),
            kind: DashboardSourceKind::Folder,
            path: "/home/sam/Statements".into(),
            connection: None,
        },
        DashboardSource {
            id: "0f1e2d3c4b5a6978".into(),
            kind: DashboardSourceKind::Mail,
            path: "/home/sam/Mail/bills.mbox".into(),
            connection: None,
        },
    ]
}

#[test]
fn a_refresh_says_how_far_it_is_in_sources_and_documents() {
    let mut model = Model::default();
    assert_eq!(model.status(), None);
    assert!(model.starting());
    let st = model.status().unwrap();
    assert_eq!(
        (st.head.as_str(), st.running),
        ("Starting the refresh…", true)
    );
    // Its first event can come before the core says it started; that does not undo it.
    let mut p = progress(2, 5, 12);
    (p.documents_unchanged, p.documents_failed, p.kept, p.dropped) = (3, 1, 40, 2);
    assert!(!model.on_refresh(DashboardRefresh::Progress(p.clone())));
    model.started();
    let st = model.status().unwrap();
    assert_eq!(st.head, "Refreshing · 2 of 5 sources done");
    assert_eq!(
        st.detail,
        "12 documents read, 3 unchanged, 1 could not be read, 40 numbers kept, 2 dropped"
    );
    assert!(st.running && !st.trouble);
    // One at a time.
    assert!(!model.starting());
    // One source, one document, nothing else yet.
    model.on_refresh(DashboardRefresh::Progress(progress(0, 1, 1)));
    let st = model.status().unwrap();
    assert_eq!(st.head, "Refreshing · 0 of 1 source done");
    assert_eq!(st.detail, "1 document read");
    assert_eq!(counts(&progress(0, 0, 0)), "0 documents read");
    // Cancel: it stays stopping while the job ends its document, then says it stopped.
    model.stopping();
    model.on_refresh(DashboardRefresh::Progress(progress(1, 1, 4)));
    assert_eq!(
        model.status().unwrap().head,
        "Stopping · 1 of 1 source done"
    );
    assert!(model.on_refresh(DashboardRefresh::Failed {
        message: "Stopped. What the refresh stored before it stopped stays.".into(),
        cancelled: true,
        progress: progress(1, 1, 4),
    }));
    let st = model.status().unwrap();
    assert_eq!(st.head, "Refresh stopped · 1 of 1 source done");
    assert_eq!(
        st.detail,
        "4 documents read. Stopped. What the refresh stored before it stopped stays."
    );
    assert!(!st.running && !st.trouble);
    // A failure is trouble, in the core's words; another refresh can start.
    model.on_refresh(DashboardRefresh::Failed {
        message: "The refresh stopped: the disk is full.".into(),
        cancelled: false,
        progress: progress(0, 2, 0),
    });
    let st = model.status().unwrap();
    assert_eq!(st.head, "The refresh did not finish · 0 of 2 sources done");
    assert!(st.trouble);
    assert!(model.starting());
}

#[test]
fn with_no_model_the_refresh_says_the_cores_words_and_links_to_models() {
    let mut model = Model::default();
    model.set_sources(two_sources());
    assert!(model.starting());
    model.refused("Load a model first.".into(), true);
    assert_eq!(
        model.status(),
        Some(Status {
            head: "Load a model first.".into(),
            detail: String::new(),
            problems: vec![],
            running: false,
            to_models: true,
            trouble: true,
        })
    );
    // Refused for another reason, Models is no help.
    assert!(model.starting());
    model.refused("The dashboard is already refreshing.".into(), false);
    let st = model.status().unwrap();
    assert_eq!(st.head, "The dashboard is already refreshing.");
    assert!(!st.to_models && !st.running);
}

#[test]
fn a_source_the_refresh_could_not_read_is_named_with_its_reason() {
    let mut model = Model::default();
    model.set_sources(two_sources());
    let ended = model.on_refresh(DashboardRefresh::Done {
        progress: progress(2, 2, 9),
        problems: vec![
            DashboardProblem {
                source: "0f1e2d3c4b5a6978".into(),
                // Untrusted words are drawn on one line.
                reason: "The mail file could not be opened:\npermission denied.".into(),
            },
            DashboardProblem {
                source: "ffffffffffffffff".into(),
                reason: "The folder is gone.".into(),
            },
            DashboardProblem {
                source: String::new(),
                reason: "The refresh's timing record was not kept: disk full".into(),
            },
        ],
    });
    assert!(ended, "the months are read again after a refresh");
    let st = model.status().unwrap();
    assert_eq!(
        st.head,
        "Refreshed · 2 of 2 sources could not be read whole"
    );
    assert_eq!(st.detail, "9 documents read");
    assert!(st.trouble && !st.running);
    assert_eq!(
        st.problems,
        [
            Problem {
                source: "/home/sam/Mail/bills.mbox".into(),
                reason: "The mail file could not be opened: permission denied.".into(),
            },
            Problem {
                source: "A source since removed".into(),
                reason: "The folder is gone.".into(),
            },
            Problem {
                source: "This refresh".into(),
                reason: "The refresh's timing record was not kept: disk full".into(),
            },
        ]
    );
    // A refresh that read everything is no trouble.
    model.on_refresh(DashboardRefresh::Done {
        progress: progress(2, 2, 9),
        problems: vec![],
    });
    let st = model.status().unwrap();
    assert_eq!(st.head, "Refreshed · 2 sources gone through");
    assert!(!st.trouble && st.problems.is_empty());
}

#[test]
fn before_any_source_the_page_says_what_it_does_and_where_it_stays() {
    // Under --demo the sources are never listed: no first run.
    let mut model = Model::default();
    assert!(matches!(model.state(), State::Empty(None)));
    assert!(!model.has_sources());
    // Listed, and none: the first run, also once this month is read and has nothing.
    model.set_sources(vec![]);
    assert!(matches!(model.state(), State::FirstRun));
    model.read(&[empty_month()]);
    assert!(matches!(model.state(), State::FirstRun));
    assert!(FIRST_RUN.contains("everything stays on this computer"));
    assert_eq!(FIRST_RUN.matches(". ").count(), 0, "one sentence");
    // A source added, not read yet: the month says to refresh.
    model.set_sources(two_sources());
    let State::Empty(view) = model.state() else {
        panic!("a month with nothing read is empty")
    };
    let (head, body) = model.empty_words(view);
    assert_eq!(head, "Nothing read for November 2026 yet.");
    assert!(body.starts_with("Refresh reads the sources below"));
    // Read, and nothing found for the month.
    let mut quiet = empty_month();
    quiet.coverage.read = 2;
    model.read(&[quiet]);
    let State::Empty(view) = model.state() else {
        panic!("a month with nothing found is empty")
    };
    assert_eq!(
        model.empty_words(view).0,
        "Nothing found for November 2026 yet."
    );
    // Every source removed, but the ledger still holds a month: it is shown, not the first run.
    model.set_sources(vec![]);
    model.read(&[november().0]);
    assert!(matches!(model.state(), State::Ready(_)));
    assert_eq!(model.sources(), []);
}

#[test]
fn the_months_read_from_the_core_keep_those_with_something_in_them() {
    let mut model = Model::default();
    let (november, _) = november();
    // The store counts the same documents read in every month.
    let empty = |month: u32| {
        let mut m = empty_month();
        m.month = d(2026, month, 1);
        m.coverage.read = november.coverage.read;
        m
    };
    let mut september = empty(9);
    september.spent = november.spent.clone();
    let read = [empty(12), november.clone(), empty(10), september];
    model.read(&read);
    // December is the newest, kept though empty; October has nothing dated in it, so is left out.
    assert_eq!(model.title().as_deref(), Some("November 2026"));
    assert_eq!(model.later(), Some(d(2026, 12, 1)));
    assert_eq!(model.earlier(), Some(d(2026, 9, 1)));
    // The month shown stays shown when the months are read again.
    model.show(d(2026, 9, 1));
    model.read(&read);
    assert_eq!(model.title().as_deref(), Some("September 2026"));
    // Its panel closes: the figures may have moved. The keyboard stays on its stop.
    model.show(d(2026, 11, 1));
    model.select(Figure::Bill(0));
    model.read(&read);
    assert_eq!(model.open(), None);
    assert_eq!(model.cursor(), Some(Stop::Figure(Figure::Bill(0))));
    // Only October read, it is the newest, so it is kept and shown though empty, with no stop yet.
    model.read(&read[2..3]);
    assert_eq!(model.title().as_deref(), Some("October 2026"));
    assert_eq!(model.cursor(), None);
}

/// The year of months to Dec 8, 2026 as the core gives them, from a real store that has read
/// `entries`' documents.
fn stored(name: &str, entries: &[LedgerEntry]) -> Vec<LedgerSummary> {
    let dir = std::env::temp_dir().join(format!("larch-dash-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // A source has one text, so one hash; the tests' entries have one a line.
    let mut entries = entries.to_vec();
    for i in 0..entries.len() {
        let origin = &entries[i].source.origin;
        let first = entries.iter().position(|e| e.source.origin == *origin);
        entries[i].source.sha256 = format!("{:064x}", first.unwrap());
    }
    let store = larch_agent::ledger::store::with_entries(&dir, &entries).unwrap();
    let months: Vec<NaiveDate> = (0..super::MONTHS)
        .filter_map(|k| d(2026, 12, 1).checked_sub_months(chrono::Months::new(k)))
        .collect();
    let summaries = store.summaries(&months, d(2026, 12, 8));
    std::fs::remove_dir_all(&dir).unwrap();
    summaries
}

/// Two of November's payments, read on Dec 8: every other month has nothing dated in it, which the
/// page must not call "Nothing spent", as nothing says that it was read.
#[test]
fn a_month_with_nothing_dated_in_it_is_not_said_to_have_nothing_spent() {
    let (_, entries) = november();
    let rent_and_food = &entries[..2];
    let summaries = stored("empty", rent_and_food);
    assert!(summaries.iter().all(|s| s.coverage.read == 2));
    // As the page reads them: this month is loading, then the core answers.
    let mut model = Model::default();
    model.set_sources(two_sources());
    model.set(d(2026, 12, 1), Month::Loading);
    model.read(&summaries);
    // It opens on the newest month with figures, and offers this month and no other empty one.
    assert_eq!(model.title().as_deref(), Some("November 2026"));
    assert_eq!(model.later(), Some(d(2026, 12, 1)));
    assert_eq!(model.earlier(), None);
    let h = model.headline(d(2026, 12, 8)).unwrap();
    assert_eq!(h.eyebrow, "This month");
    assert_eq!(said(&h)[0], ("Spent", "Nothing found yet"));
    model.show(d(2026, 12, 1));
    let State::Empty(view) = model.state() else {
        panic!("nothing is dated in December")
    };
    assert_eq!(
        model.empty_words(view).0,
        "Nothing found for December 2026 yet."
    );

    // A bill due soon and the subscriptions show in every month, and make none of them read.
    let summaries = stored("bill", &entries);
    model = Model::default();
    model.set_sources(two_sources());
    model.set(d(2026, 12, 1), Month::Loading);
    model.read(&summaries);
    assert_eq!(model.title().as_deref(), Some("November 2026"));
    assert_eq!(model.earlier(), Some(d(2026, 10, 1)));
    model.show(d(2026, 10, 1));
    assert_eq!(model.earlier(), None);
    model.show(d(2026, 12, 1));
    let State::Ready(view) = model.state() else {
        panic!("December shows the subscriptions")
    };
    assert_eq!(view.tiles[0].values, ["Nothing found yet"]);
    assert_eq!(view.tiles[1].values, ["Nothing found yet"]);
}

/// An empty month the page opened on by itself gives way when a refresh finds figures; one the
/// user chose, or one with figures, stays.
#[test]
fn an_empty_month_nobody_chose_gives_way_after_a_refresh() {
    let (_, entries) = november();
    let (before, after) = (stored("before", &[]), stored("after", &entries));
    let mut model = Model::default();
    model.set(d(2026, 12, 1), Month::Loading);
    model.read(&before);
    assert_eq!(model.title().as_deref(), Some("December 2026"));
    model.read(&after);
    assert_eq!(model.title().as_deref(), Some("November 2026"));
    model.show(d(2026, 12, 1));
    model.read(&after);
    assert_eq!(model.title().as_deref(), Some("December 2026"));
    // A read that failed is no choice, though the page shows why on this month.
    model.set(d(2026, 12, 1), Month::Failed("locked".into()));
    model.show(d(2026, 12, 1));
    model.read(&after);
    assert_eq!(model.title().as_deref(), Some("November 2026"));
}

#[test]
fn a_month_read_from_the_core_asks_it_for_the_lines_behind_a_figure() {
    let (summary, entries) = november();
    let mut model = Model::default();
    model.read(std::slice::from_ref(&summary));
    let month = d(2026, 11, 1);
    // The coverage panel needs no lines.
    model.select(Figure::Coverage);
    assert_eq!(model.wanted(), None);
    model.select(Figure::Bill(0));
    let (m, f, ids) = model.wanted().expect("the bill's lines are asked for");
    assert_eq!((m, f), (month, Figure::Bill(0)));
    let bill: Vec<_> = (entries.iter()).filter(|e| ids.contains(&e.id)).collect();
    assert_eq!(bill.len(), 1);
    model.asked(month, Figure::Bill(0));
    assert_eq!(model.wanted(), None, "asked once");
    let panel = model.panel().unwrap();
    assert!(panel.rows.is_empty());
    assert_eq!(panel.none, "Reading the lines behind this figure…");
    // An answer for another figure is dropped.
    model.answered(month, Figure::Bill(1), Ok(vec![]));
    assert_eq!(
        model.panel().unwrap().none,
        "Reading the lines behind this figure…"
    );
    model.answered(month, Figure::Bill(0), Ok(vec![bill[0].source.clone()]));
    assert_eq!(
        model.panel().unwrap().rows,
        [SourceRow {
            what: "riverside-power-nov.pdf".into(),
            file: String::new(),
            place: "line 8".into(),
            quote: Some(bill[0].source.quote.clone()),
            why: None,
            open: Some("/home/sam/Statements/riverside-power-nov.pdf".into()),
        }]
    );
    // Another figure asks again; the core's refusal is said.
    model.select(Figure::Tile(TileKind::Spent));
    let (m, f, _) = model.wanted().unwrap();
    model.asked(m, f);
    model.answered(
        m,
        f,
        Err("The dashboard changed since this figure was shown.".into()),
    );
    let panel = model.panel().unwrap();
    assert!(panel.rows.is_empty());
    assert_eq!(
        panel.none,
        "Its lines could not be read: The dashboard changed since this figure was shown."
    );
}

/// Home's card on Dec 8, 2026, over `months`, with `sources` added.
fn headline(months: &[LedgerSummary], sources: Vec<DashboardSource>) -> Option<super::Headline> {
    let mut model = Model::default();
    model.set_sources(sources);
    model.read(months);
    model.headline(d(2026, 12, 8))
}

/// The card's lines as (label, words).
fn said(h: &super::Headline) -> Vec<(&str, &str)> {
    h.lines.iter().map(|l| (l.label, l.text.as_str())).collect()
}

#[test]
fn homes_month_card_is_hidden_without_a_source_or_a_month() {
    let (november, _) = november();
    let months = std::slice::from_ref(&november);
    // The model under --demo, and the live one before the core lists the sources.
    assert_eq!(Model::default().headline(d(2026, 12, 8)), None);
    // No source added: hidden, whatever the ledger still holds.
    assert_eq!(headline(months, vec![]), None);
    // A source, and no month made yet.
    let mut model = Model::default();
    model.set_sources(two_sources());
    assert_eq!(model.headline(d(2026, 12, 8)), None);
    model.set(d(2026, 12, 1), Month::Loading);
    assert_eq!(model.headline(d(2026, 12, 8)), None);
    // A month after today is not this month's headline.
    let mut later = november.clone();
    later.month = d(2027, 1, 1);
    assert_eq!(headline(&[later], two_sources()), None);
}

#[test]
fn homes_month_card_says_spend_bills_and_price_changes_for_none_one_and_many() {
    // One bill, one price change; November is the newest month made on Dec 8, so it is named.
    let (mut nov, _) = november();
    let h = headline(std::slice::from_ref(&nov), two_sources()).unwrap();
    assert_eq!(h.eyebrow, "November 2026");
    assert_eq!(h.failed, None);
    assert_eq!(
        said(&h),
        [
            ("Spent", "$1,995.39"),
            ("Bills", "1 bill due in 30 days · $84.20"),
            ("Price changes", "1 price change"),
        ]
    );
    // Each line links to its section: the tile, the first bill, the first price change.
    let to: Vec<_> = h.lines.iter().map(|l| l.to).collect();
    assert_eq!(
        to,
        [
            Some(Stop::Figure(Figure::Tile(TileKind::Spent))),
            Some(Stop::Figure(Figure::Bill(0))),
            Some(Stop::Figure(Figure::PriceChange(0))),
        ]
    );
    // Many.
    let mut bill = nov.bills[0].clone();
    bill.payee = "Brightline Fiber".into();
    bill.amount = money("$65.00");
    nov.bills.push(bill.clone());
    bill.payee = "Northern Valley Water".into();
    bill.amount = money("$58.12");
    nov.bills.push(bill);
    let mut change = nov.price_changes[0].clone();
    change.payee = "Streamly".into();
    nov.price_changes.push(change);
    let h = headline(std::slice::from_ref(&nov), two_sources()).unwrap();
    assert_eq!(
        &said(&h)[1..],
        [
            ("Bills", "3 bills due in 30 days · $207.32"),
            ("Price changes", "2 price changes"),
        ]
    );
    // None: this month, read and empty, is "This month"; the bills line still links to its tile.
    let mut december = empty_month();
    december.month = d(2026, 12, 1);
    december.as_of = d(2026, 12, 8);
    december.coverage.read = 4;
    let h = headline(&[december], two_sources()).unwrap();
    assert_eq!(h.eyebrow, "This month");
    assert_eq!(
        h.lines,
        [
            HomeLine {
                label: "Spent",
                text: "Nothing found yet".into(),
                to: Some(Stop::Figure(Figure::Tile(TileKind::Spent))),
            },
            HomeLine {
                label: "Bills",
                text: "No bills due in 30 days".into(),
                to: Some(Stop::Figure(Figure::Tile(TileKind::Bills))),
            },
            HomeLine {
                label: "Price changes",
                text: "No price changes".into(),
                to: None,
            },
        ]
    );
}

#[test]
fn homes_month_card_says_why_a_month_failed_and_links_land_on_their_stop() {
    let mut model = Model::default();
    model.set_sources(two_sources());
    model.set(
        d(2026, 12, 1),
        Month::Failed("the ledger file is locked.".into()),
    );
    let h = model.headline(d(2026, 12, 8)).unwrap();
    assert_eq!(h.eyebrow, "This month");
    assert_eq!(h.failed.as_deref(), Some("the ledger file is locked."));
    assert!(h.lines.is_empty());
    // A link shows its month with the keyboard on its stop; a stop the month lacks is none.
    let (november, entries) = november();
    model.ready(&november, &entries);
    model.go_to(d(2026, 11, 1), Some(Stop::Figure(Figure::Bill(0))));
    assert_eq!(model.title().as_deref(), Some("November 2026"));
    assert_eq!(model.cursor(), Some(Stop::Figure(Figure::Bill(0))));
    model.go_to(d(2026, 11, 1), Some(Stop::Figure(Figure::Bill(7))));
    assert_eq!(model.cursor(), None);
    // A month the page does not know changes nothing.
    model.go_to(d(2025, 1, 1), None);
    assert_eq!(model.title().as_deref(), Some("November 2026"));
}

#[test]
fn a_connected_trusted_app_not_added_yet_can_be_added() {
    let server = |id: &str, status: &str, enabled: bool, trusted: bool| {
        larch_app::contract::McpServerStatus {
            id: id.into(),
            name: format!("App {id}"),
            source: "com.example/notes".into(),
            transport: larch_agent::mcp::client::Transport::Http {
                url: "https://notes.example/mcp".into(),
                headers: BTreeMap::new(),
            },
            enabled,
            trusted,
            status: status.into(),
            tools: Vec::new(),
            error: None,
            signed_in: true,
            can_sign_in: true,
            signing: false,
        }
    };
    let servers = [
        server("a", "connected", true, true),
        server("b", "connected", true, false),
        server("c", "connected", true, true),
        server("d", "needs-sign-in", true, true),
        server("e", "connected", false, true),
    ];
    let mut m = Model::default();
    m.set_sources(vec![DashboardSource {
        id: "s1".into(),
        kind: DashboardSourceKind::Connection,
        path: "c".into(),
        connection: None,
    }]);
    let got: Vec<(String, Option<String>)> = (m.apps(&servers).into_iter())
        .map(|a| (a.label, a.add))
        .collect();
    assert_eq!(
        got,
        [
            ("App a · connected".to_owned(), Some("a".to_owned())),
            (
                "App b · connected · trust it in tasks to read it here".to_owned(),
                None
            ),
            ("App c · connected · added".to_owned(), None),
            ("App d · needs sign-in".to_owned(), None),
        ]
    );
}

#[test]
fn a_months_read_asked_before_another_cannot_put_its_figures_back() {
    let (november, _) = november();
    let mut model = Model::default();
    model.set_sources(two_sources());
    // A read starts; a source is removed and the months are read again before the first answers.
    let before = model.reading();
    let after = model.reading();
    assert!(model.read_as_of(after, &[empty_month()]));
    assert!(!model.read_as_of(before, &[november]));
    assert!(model.view().is_some_and(View::is_empty));
    assert!(model.latest(after) && !model.latest(before));
}
