//! Each summary rule, table by table, with its edges: month ends, the leap day, a skipped
//! month, two currencies, one charge in two sources, sums past an `i64`. Payees and files are
//! invented.

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;
use crate::ledger::{Origin, Source};

/// Lines of the synthetic sources, so no two entries share an id.
static LINE: AtomicU32 = AtomicU32::new(1);

fn day(year: i32, month: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(year, month, day).unwrap()
}

fn money(minor: i64, code: &str) -> Money {
    Money {
        minor,
        currency: code.parse().unwrap(),
    }
}

fn usd(minor: i64) -> Money {
    money(minor, "USD")
}

fn eur(minor: i64) -> Money {
    money(minor, "EUR")
}

/// An entry of `kind` on a new line of the synthetic file `file`, in the kind's usual category.
fn entry(file: &str, kind: Kind, payee: &str, amount: Money, date: NaiveDate) -> Entry {
    let source = Source {
        origin: Origin::File { path: file.into() },
        sha256: larch::bench::hex(&larch::bench::sha256(file.as_bytes())),
        line: LINE.fetch_add(1, Ordering::Relaxed),
        page: None,
        quote: format!("{date} {payee} {amount}"),
    };
    let category = match kind {
        Kind::Charge => Category::Other,
        Kind::Subscription => Category::Subscriptions,
        Kind::Income => Category::Income,
        Kind::BillDue => Category::Utilities,
        Kind::Renewal => Category::Insurance,
    };
    Entry {
        id: EntryId::of(&source, kind),
        kind,
        payee: payee.into(),
        amount,
        date,
        due: None,
        category,
        source,
    }
}

/// A charge in the statement.
fn charge(payee: &str, amount: Money, date: NaiveDate) -> Entry {
    entry("statements/card.txt", Kind::Charge, payee, amount, date)
}

fn in_category(mut e: Entry, category: Category) -> Entry {
    e.category = category;
    e
}

fn due_on(mut e: Entry, due: NaiveDate) -> Entry {
    e.due = Some(due);
    e
}

fn ids(entries: &[&Entry]) -> Vec<EntryId> {
    entries.iter().map(|e| e.id.clone()).collect()
}

#[test]
fn payees_compare_by_letters_and_digits() {
    let cases = [
        ("Larkspur Lane Rentals", "larkspur lane rentals"),
        ("LARKSPUR  LANE RENTALS.", "larkspur lane rentals"),
        ("  Tidepool-Streaming*Plan 2 ", "tidepool streaming plan 2"),
        ("Larkspur Lane Rentals, LLC", "larkspur lane rentals llc"),
        ("Café Ümlaut", "café ümlaut"),
        ("", ""),
    ];
    for (payee, key) in cases {
        assert_eq!(payee_key(payee), key, "{payee}");
    }
}

#[test]
fn cadence_is_the_shortest_gap() {
    let d = |m, n| day(2026, m, n);
    let cases = [
        (vec![], None),
        (vec![d(10, 1)], None),
        (vec![d(10, 1), d(10, 8)], Some(Cadence::Weekly)),
        (vec![d(1, 31), d(2, 28)], Some(Cadence::Monthly)),
        (vec![d(8, 5), d(10, 5)], None),
        (vec![d(1, 15), d(4, 15)], Some(Cadence::Quarterly)),
        (vec![day(2025, 11, 1), d(10, 31)], Some(Cadence::Yearly)),
        (vec![d(1, 1), d(1, 20)], None),
        // The shortest gap decides: a weekly plan that missed a week is still weekly.
        (vec![d(10, 1), d(10, 15), d(10, 22)], Some(Cadence::Weekly)),
    ];
    for (dates, want) in cases {
        assert_eq!(cadence(&dates), want, "{dates:?}");
    }
}

#[test]
fn spent_and_income_keep_to_the_month() {
    struct Case {
        name: &'static str,
        entries: Vec<Entry>,
        month: NaiveDate,
        /// Each category's sums, and how many entries are behind them.
        spent: Vec<(Category, Vec<Money>, usize)>,
        income: Vec<Money>,
    }
    let food = |amount, date| in_category(charge("Corner Grocer", amount, date), Category::Food);
    let cases = [
        Case {
            name: "the month's first and last days, not the days around them",
            entries: vec![
                food(usd(100), day(2026, 9, 30)),
                food(usd(200), day(2026, 10, 1)),
                food(usd(400), day(2026, 10, 31)),
                food(usd(800), day(2026, 11, 1)),
            ],
            month: day(2026, 10, 1),
            spent: vec![(Category::Food, vec![usd(600)], 2)],
            income: vec![],
        },
        Case {
            name: "the leap day is February's",
            entries: vec![
                food(usd(100), day(2028, 2, 28)),
                food(usd(200), day(2028, 2, 29)),
                food(usd(400), day(2028, 3, 1)),
            ],
            month: day(2028, 2, 10),
            spent: vec![(Category::Food, vec![usd(300)], 2)],
            income: vec![],
        },
        Case {
            name: "two currencies are two sums",
            entries: vec![
                in_category(
                    charge("Larkspur Lane Rentals", usd(185_000), day(2026, 10, 1)),
                    Category::Housing,
                ),
                in_category(
                    charge("Quayside Lettings", eur(90_000), day(2026, 10, 2)),
                    Category::Housing,
                ),
                food(usd(4_250), day(2026, 10, 3)),
            ],
            month: day(2026, 10, 1),
            spent: vec![
                (Category::Housing, vec![eur(90_000), usd(185_000)], 2),
                (Category::Food, vec![usd(4_250)], 1),
            ],
            income: vec![],
        },
        Case {
            name: "a refund lowers its category",
            entries: vec![
                food(usd(5_000), day(2026, 10, 3)),
                food(usd(-2_000), day(2026, 10, 9)),
            ],
            month: day(2026, 10, 1),
            spent: vec![(Category::Food, vec![usd(3_000)], 2)],
            income: vec![],
        },
        Case {
            name: "income is its own figure, in each currency",
            entries: vec![
                entry(
                    "pay/october.txt",
                    Kind::Income,
                    "Quillfeather Studio",
                    usd(412_000),
                    day(2026, 10, 15),
                ),
                entry(
                    "pay/october.txt",
                    Kind::Income,
                    "Harbourlight Press",
                    eur(10_000),
                    day(2026, 10, 20),
                ),
                entry(
                    "pay/september.txt",
                    Kind::Income,
                    "Quillfeather Studio",
                    usd(412_000),
                    day(2026, 9, 15),
                ),
            ],
            month: day(2026, 10, 1),
            spent: vec![],
            income: vec![eur(10_000), usd(412_000)],
        },
        Case {
            name: "a subscription is spending; a bill due and a renewal are not",
            entries: vec![
                entry(
                    "mail/receipts.txt",
                    Kind::Subscription,
                    "Tidepool Streaming",
                    usd(1_299),
                    day(2026, 10, 5),
                ),
                entry(
                    "bills/power.txt",
                    Kind::BillDue,
                    "Brightwave Power",
                    usd(8_412),
                    day(2026, 10, 20),
                ),
                entry(
                    "mail/renewals.txt",
                    Kind::Renewal,
                    "Northfield Mutual",
                    usd(48_000),
                    day(2026, 10, 28),
                ),
            ],
            month: day(2026, 10, 1),
            spent: vec![(Category::Subscriptions, vec![usd(1_299)], 1)],
            income: vec![],
        },
        Case {
            name: "no entries",
            entries: vec![],
            month: day(2026, 10, 1),
            spent: vec![],
            income: vec![],
        },
    ];
    for case in cases {
        let s = summarize(&case.entries, case.month, day(2026, 10, 31));
        assert_eq!(s.month, first_of(case.month), "{}", case.name);
        let spent: Vec<(Category, Vec<Money>, usize)> = (s.spent.iter())
            .map(|(c, t)| (*c, t.amounts.clone(), t.entries.len()))
            .collect();
        let mut want = case.spent;
        want.sort_by_key(|(c, _, _)| *c);
        assert_eq!(spent, want, "{}", case.name);
        assert_eq!(s.income.amounts, case.income, "{}", case.name);
        assert_eq!(s.coverage.kept, case.entries.len(), "{}", case.name);
        assert!(s.coverage.dropped.is_empty(), "{}", case.name);
    }
}

#[test]
fn copies_of_one_text_count_once() {
    let on = |n| day(2026, 10, n);
    let line = entry(
        "statements/card.txt",
        Kind::Charge,
        "Corner Grocer",
        usd(450),
        on(7),
    );
    let pay = entry(
        "statements/card.txt",
        Kind::Income,
        "Payroll",
        usd(100),
        on(20),
    );
    // The same statement saved again elsewhere: each line under its own id.
    let copy = |e: &Entry| {
        let source = Source {
            origin: Origin::File {
                path: "backup/card.txt".into(),
            },
            ..e.source.clone()
        };
        Entry {
            id: EntryId::of(&source, e.kind),
            source,
            ..e.clone()
        }
    };
    let receipt = entry(
        "mail/receipts.txt",
        Kind::Charge,
        "Corner Grocer",
        usd(450),
        on(7),
    );
    let entries = vec![line.clone(), copy(&line), pay.clone(), copy(&pay), receipt];
    let s = summarize(&entries, on(1), on(31));
    // Both copies and the receipt are one charge, and the figure shows all three.
    let spent = s.spent.values().next().unwrap();
    assert_eq!(spent.amounts, [usd(450)]);
    assert_eq!(spent.entries.len(), 3);
    assert_eq!(s.income.amounts, [usd(100)]);
}

#[test]
fn one_charge_in_two_sources_counts_once() {
    let on = |n| day(2026, 10, n);
    let statement =
        |kind, payee: &str, amount, n| entry("statements/card.txt", kind, payee, amount, on(n));
    let receipt =
        |kind, payee: &str, amount, n| entry("mail/receipts.txt", kind, payee, amount, on(n));
    let other = |kind, payee: &str, amount, n| entry("mail/other.txt", kind, payee, amount, on(n));
    let c = Kind::Charge;
    let cases = [
        (
            "statement and receipt of one day, payee in other case",
            vec![
                statement(c, "LARKSPUR LANE RENTALS", usd(185_000), 1),
                receipt(c, "Larkspur Lane Rentals", usd(185_000), 1),
            ],
            usd(185_000),
        ),
        (
            "two days apart are two charges, maybe one (`maybe_seen_twice`)",
            vec![
                statement(c, "Larkspur Lane Rentals", usd(185_000), 1),
                receipt(c, "Larkspur Lane Rentals", usd(185_000), 3),
            ],
            usd(370_000),
        ),
        (
            "three days apart are two charges",
            vec![
                statement(c, "Larkspur Lane Rentals", usd(185_000), 1),
                receipt(c, "Larkspur Lane Rentals", usd(185_000), 4),
            ],
            usd(370_000),
        ),
        (
            "two equal charges in one statement are two",
            vec![
                statement(c, "Corner Grocer", usd(450), 7),
                statement(c, "Corner Grocer", usd(450), 7),
            ],
            usd(900),
        ),
        (
            "another amount is another charge",
            vec![
                statement(c, "Corner Grocer", usd(450), 7),
                receipt(c, "Corner Grocer", usd(451), 7),
            ],
            usd(901),
        ),
        (
            "a receipt that names the payee with Inc. after it is the same charge",
            vec![
                statement(c, "Tinderwick Hardware", usd(9_091), 14),
                receipt(c, "TINDERWICK HARDWARE, INC.", usd(9_091), 14),
            ],
            usd(9_091),
        ),
        (
            "a name that only starts the same is another payee",
            vec![
                statement(c, "Corner Grocer", usd(450), 7),
                receipt(c, "Corner Grocery", usd(450), 7),
            ],
            usd(900),
        ),
        (
            "another payee is another charge",
            vec![
                statement(c, "Corner Grocer", usd(450), 7),
                receipt(c, "Corner Bakery", usd(450), 7),
            ],
            usd(900),
        ),
        (
            "a charge and a subscription receipt are one",
            vec![
                statement(c, "Tidepool Streaming", usd(1_299), 5),
                receipt(Kind::Subscription, "Tidepool Streaming", usd(1_299), 5),
            ],
            usd(1_299),
        ),
        (
            "a charge and an income are not",
            vec![
                statement(c, "Corner Grocer", usd(450), 7),
                receipt(Kind::Income, "Corner Grocer", usd(450), 7),
            ],
            usd(450),
        ),
        (
            "a receipt joins its statement line of the day, not the next day's other receipt",
            vec![
                statement(c, "Corner Grocer", usd(450), 7),
                receipt(c, "Corner Grocer", usd(450), 7),
                other(c, "Corner Grocer", usd(450), 8),
            ],
            usd(900),
        ),
        (
            "two receipts of a day and one statement line of it are three: which is which is not \
             known",
            vec![
                statement(c, "Corner Grocer", usd(450), 7),
                receipt(c, "Corner Grocer", usd(450), 7),
                other(c, "Corner Grocer", usd(450), 7),
            ],
            usd(1_350),
        ),
        (
            "two receipts of one shop on one day for one sum are two",
            vec![
                receipt(c, "Corner Grocer", usd(450), 7),
                other(c, "Corner Grocer", usd(450), 7),
            ],
            usd(900),
        ),
    ];
    for (name, mut entries, spent) in cases {
        // The statement gives its pay too, so it is a text of several lines, as a statement is.
        entries.push(statement(Kind::Income, "Payroll", usd(100), 20));
        let s = summarize(&entries, on(1), on(31));
        let total = s.spent.values().next().unwrap();
        assert_eq!(total.amounts, vec![spent], "{name}");
        // Counted once or not, every entry's source stays on the figure.
        let spending: Vec<&Entry> = (entries.iter())
            .filter(|e| class(e.kind) == Class::Spending)
            .collect();
        let mut on_figure = total.entries.clone();
        on_figure.sort();
        let mut want = ids(&spending);
        want.sort();
        assert_eq!(on_figure, want, "{name}");
    }
}

#[test]
fn maybe_seen_twice() {
    let on = |n| day(2026, 10, n);
    let statement =
        |payee: &str, amount, d| entry("statements/card.txt", Kind::Charge, payee, amount, d);
    let receipt = |file: &str, amount, d| entry(file, Kind::Charge, "Corner Grocer", amount, d);
    // The statement's other line makes it a text of several lines.
    let other = statement("Tollgate Parking", usd(190), on(2));
    let ids = |pairs: &[[Entry; 2]]| {
        (pairs.iter())
            .map(|[a, b]| [a.id.clone(), b.id.clone()])
            .collect::<Vec<_>>()
    };

    // A $12.50 receipt the day after the statement's $12.50 line at that shop: two purchases or
    // one, so both count, and the month lists them.
    let line = statement("Corner Grocer", usd(1_250), on(14));
    let next_day = receipt("mail/receipt.txt", usd(1_250), on(15));
    let entries = [line.clone(), other.clone(), next_day.clone()];
    let s = summarize(&entries, on(1), on(31));
    assert_eq!(s.spent[&Category::Other].amounts, [usd(2_690)]);
    assert_eq!(
        ids(&s.coverage.maybe_same),
        [[line.id.clone(), next_day.id.clone()]]
    );

    // On one day, one to one, they are one, and nothing is listed.
    let same_day = receipt("mail/receipt.txt", usd(1_250), on(14));
    let s = summarize(&[line.clone(), other.clone(), same_day], on(1), on(31));
    assert_eq!(s.spent[&Category::Other].amounts, [usd(1_440)]);
    assert!(s.coverage.maybe_same.is_empty());

    // Two receipts of that day: three charges, and each receipt listed with the line.
    let (a, b) = (
        receipt("mail/a.txt", usd(1_250), on(14)),
        receipt("mail/b.txt", usd(1_250), on(14)),
    );
    let s = summarize(
        &[line.clone(), other.clone(), a.clone(), b.clone()],
        on(1),
        on(31),
    );
    assert_eq!(s.spent[&Category::Other].amounts, [usd(3_940)]);
    let sorted = |mut pairs: Vec<[EntryId; 2]>| {
        pairs.iter_mut().for_each(|p| p.sort());
        pairs.sort();
        pairs
    };
    assert_eq!(
        sorted(ids(&s.coverage.maybe_same)),
        sorted(vec![
            [line.id.clone(), a.id.clone()],
            [line.id.clone(), b.id.clone()]
        ])
    );

    // A pair across a month's end is listed in both months, and in no other.
    let (end, start) = (
        statement("Corner Grocer", usd(1_250), on(31)),
        receipt("mail/receipt.txt", usd(1_250), day(2026, 11, 1)),
    );
    let entries = [end.clone(), other, start.clone()];
    let pair = [end.id.clone(), start.id.clone()];
    for month in [on(1), day(2026, 11, 1)] {
        let s = summarize(&entries, month, month);
        assert_eq!(
            ids(&s.coverage.maybe_same),
            std::slice::from_ref(&pair),
            "{month}"
        );
    }
    assert!(
        summarize(&entries, day(2026, 12, 1), on(1))
            .coverage
            .maybe_same
            .is_empty()
    );
}

/// What October 2026 shows spent, and the pairs of files it lists as maybe one payment.
fn october(entries: &[Entry]) -> (Vec<Money>, Vec<[String; 2]>) {
    let s = summarize(entries, day(2026, 10, 1), day(2026, 10, 31));
    let spent = s.spent.values().flat_map(|t| t.amounts.clone()).collect();
    let file = |e: &Entry| match &e.source.origin {
        Origin::File { path } => path.display().to_string(),
        other => format!("{other:?}"),
    };
    let mut maybe: Vec<[String; 2]> = (s.coverage.maybe_same.iter())
        .map(|[a, b]| {
            let mut files = [file(a), file(b)];
            files.sort();
            files
        })
        .collect();
    maybe.sort();
    (spent, maybe)
}

#[test]
fn statements_that_cover_the_same_days_count_them_once() {
    let line = |file: &str, payee: &str, minor, d| {
        entry(file, Kind::Charge, payee, usd(minor), day(2026, 10, d))
    };
    // A month's statement and a 90-day export of one account, which holds that month too and
    // names one shop with its branch; two coffees of one day are two in each.
    let month = |file: &str, grocer: &str| {
        [
            line(file, "Larkspur Lane Rentals", 185_000, 1),
            line(file, "Cafe Aurora", 450, 7),
            line(file, "Cafe Aurora", 450, 7),
            line(file, grocer, 6_210, 9),
        ]
    };
    let mut entries = month("october.txt", "Corner Grocer").to_vec();
    entries.extend(month("last-90-days.txt", "CORNER GROCER 0042"));
    entries.push(entry(
        "last-90-days.txt",
        Kind::Charge,
        "Cafe Aurora",
        usd(450),
        day(2026, 8, 7),
    ));
    assert_eq!(october(&entries), (vec![usd(192_110)], vec![]));
    // A third export of the same days, and a receipt of one of its lines: still one month, and
    // every source of a figure stays on it.
    entries.extend(month("last-30-days.txt", "Corner Grocer"));
    entries.push(line("receipt.txt", "Corner Grocer", 6_210, 9));
    assert_eq!(october(&entries), (vec![usd(192_110)], vec![]));
    let s = summarize(&entries, day(2026, 10, 1), day(2026, 10, 31));
    assert_eq!(s.spent[&Category::Other].entries.len(), 13);
}

#[test]
fn statements_of_two_accounts_are_not_one() {
    let line = |file: &str, payee: &str, minor, d| {
        entry(file, Kind::Charge, payee, usd(minor), day(2026, 10, d))
    };
    // Two cards of one household pay the same fare on two days: both count, and are listed.
    let mut entries = Vec::new();
    for (card, shop) in [("a.txt", "Corner Grocer"), ("b.txt", "Quillnest Books")] {
        entries.extend([
            line(card, "City Metro", 275, 5),
            line(card, "City Metro", 275, 6),
            line(card, shop, 1_000, 5),
            line(card, shop, 1_100, 6),
        ]);
    }
    let pair = ["a.txt".to_owned(), "b.txt".to_owned()];
    let listed = vec![pair.clone(), pair.clone()];
    assert_eq!(october(&entries), (vec![usd(5_300)], listed));
    // Two cards that hold nothing but the fare are no more one account.
    let fares: Vec<Entry> = (entries.iter())
        .filter(|e| e.payee == "City Metro")
        .cloned()
        .collect();
    let listed = vec![pair.clone(), pair.clone()];
    assert_eq!(october(&fares), (vec![usd(1_100)], listed));
    // One line alike is no overlap, however short the two are.
    let entries = [
        line("a.txt", "City Metro", 275, 5),
        line("a.txt", "Corner Grocer", 1_000, 1),
        line("b.txt", "City Metro", 275, 5),
        line("b.txt", "Quillnest Books", 1_100, 9),
    ];
    assert_eq!(october(&entries), (vec![usd(2_650)], vec![pair]));
}

/// Entries of October 2026 in the bank's and the card's statements: each a file, kind, payee,
/// sum and day.
fn lines_of(lines: &[(&str, Kind, &str, i64, u32)]) -> Vec<Entry> {
    (lines.iter())
        .map(|&(file, kind, payee, minor, d)| {
            entry(file, kind, payee, usd(minor), day(2026, 10, d))
        })
        .collect()
}

#[test]
fn money_moved_between_accounts_is_not_spent() {
    let (c, bank, card, savings) = (Kind::Charge, "bank.txt", "card.txt", "savings.txt");
    let mut entries = lines_of(&[
        (card, c, "Corner Grocer", 6_017, 5),
        (card, c, "Quillnest Books", 4_000, 6),
        (bank, c, "Larkspur Lane Rentals", 185_000, 1),
        // The card's payment leaves the bank, and arrives on the card two days later.
        (bank, c, "Orchardine Card", 10_017, 25),
        (card, c, "Payment thank you", -10_017, 27),
        // A round sum, which both lines call a transfer.
        (bank, c, "Savings 5530", 40_000, 26),
        (savings, Kind::Income, "Checking 2208", 40_000, 26),
        (savings, Kind::Income, "Interest", 312, 30),
    ]);
    entries[5].source.quote = "10/26 TRANSFER TO SAVINGS 5530 $400.00".into();
    entries[6].source.quote = "10/26 TRANSFER FROM CHECKING 2208 $400.00".into();
    let s = summarize(&entries, day(2026, 10, 1), day(2026, 10, 31));
    assert_eq!(s.spent[&Category::Other].amounts, [usd(195_017)]);
    assert_eq!(s.income.amounts, [usd(312)]);
    assert!(s.coverage.maybe_same.is_empty());
    // Each of the four lines is listed, the transfer's first, with where the other is.
    let listed: Vec<Option<u32>> = s.coverage.dropped.iter().map(|d| d.line).collect();
    assert_eq!(
        listed,
        [5, 6, 3, 4].map(|i: usize| Some(entries[i].source.line))
    );
    let why = format!(
        "not counted as spent: the same $100.17 arrives in card.txt line {} on 2026-10-27, so it \
         moved between your accounts",
        entries[4].source.line
    );
    assert_eq!(s.coverage.dropped[2].reason, why);
}

#[test]
fn a_refund_still_lowers_spending() {
    let (c, bank, card) = (Kind::Charge, "bank.txt", "card.txt");
    let none: Vec<[String; 2]> = vec![];
    let both = vec![[bank.to_owned(), card.to_owned()]];
    let cases = [
        (
            "$20 spent in one account and an unrelated $20 refunded in another: both count",
            lines_of(&[
                (bank, c, "Corner Grocer", 2_000, 9),
                (bank, c, "City Metro", 275, 28),
                (card, c, "Quillnest Books", 5_100, 3),
                (card, c, "Larkspire Outfitters", -2_000, 11),
            ]),
            usd(5_375),
            both,
        ),
        (
            "a refund of what its own statement shows bought, whatever another shows",
            lines_of(&[
                (bank, c, "Corner Grocer", 13_142, 9),
                (bank, c, "City Metro", 275, 28),
                (card, c, "Larkspire Outfitters", 13_142, 8),
                (card, c, "Larkspire Outfitters", -13_142, 11),
            ]),
            usd(13_417),
            none.clone(),
        ),
        (
            "a purchase and its refund in two months' statements of one card",
            lines_of(&[
                ("september.txt", c, "Corner Grocer", 1_000, 1),
                ("september.txt", c, "Larkspire Outfitters", 13_142, 3),
                (card, c, "Larkspire Outfitters", -13_142, 5),
                (card, c, "Corner Grocer", 1_100, 6),
            ]),
            usd(2_100),
            none.clone(),
        ),
        (
            "a refund that comes with no purchase in sight",
            lines_of(&[
                (card, c, "Corner Grocer", 9_900, 2),
                (card, c, "Larkspire Outfitters", -4_217, 5),
            ]),
            usd(5_683),
            none,
        ),
    ];
    for (name, entries, spent, maybe) in cases {
        assert_eq!(october(&entries), (vec![spent], maybe), "{name}");
    }
}

#[test]
fn a_confirmation_and_a_receipt_of_one_day_are_listed() {
    let one = |file: &str, d| {
        let (payee, date) = ("Quillnest Books", day(2026, 10, d));
        entry(file, Kind::Charge, payee, usd(6_420), date)
    };
    let pair = ["order.eml".to_owned(), "receipt.pdf".to_owned()];
    let entries = [one("order.eml", 7), one("receipt.pdf", 7)];
    assert_eq!(october(&entries), (vec![usd(12_840)], vec![pair]));
    let entries = [one("order.eml", 7), one("receipt.pdf", 8)];
    assert_eq!(october(&entries), (vec![usd(12_840)], vec![]));
}

#[test]
fn a_file_saved_twice_counts_once_whatever_kind_each_read_gave() {
    let line = entry(
        "a/october.txt",
        Kind::Charge,
        "Streamly",
        usd(1_549),
        day(2026, 10, 5),
    );
    let source = Source {
        origin: Origin::File {
            path: "b/october.txt".into(),
        },
        ..line.source.clone()
    };
    let copy = Entry {
        id: EntryId::of(&source, Kind::Subscription),
        kind: Kind::Subscription,
        source,
        ..line.clone()
    };
    assert_eq!(october(&[line, copy]), (vec![usd(1_549)], vec![]));
}

#[test]
fn subscriptions_and_their_price_changes() {
    struct Case {
        name: &'static str,
        entries: Vec<Entry>,
        month: NaiveDate,
        /// Payee, amount, cadence and last day of each subscription.
        rows: Vec<(&'static str, Money, Option<Cadence>, NaiveDate)>,
        /// Was and now of each price change.
        changes: Vec<(Money, Money)>,
    }
    let plan = |amount, date| charge("Tidepool Streaming", amount, date);
    let named = |amount, date| {
        entry(
            "mail/receipts.txt",
            Kind::Subscription,
            "Fernleaf Cloud",
            amount,
            date,
        )
    };
    let oct = day(2026, 10, 1);
    let cases = [
        Case {
            name: "a charge in each of the last three months",
            entries: vec![
                plan(usd(999), day(2026, 8, 5)),
                plan(usd(999), day(2026, 9, 5)),
                plan(usd(999), day(2026, 10, 5)),
            ],
            month: oct,
            rows: vec![(
                "Tidepool Streaming",
                usd(999),
                Some(Cadence::Monthly),
                day(2026, 10, 5),
            )],
            changes: vec![],
        },
        Case {
            name: "rent every month is a bill, not a subscription",
            entries: [8, 9, 10]
                .map(|m| Entry {
                    category: Category::Housing,
                    ..charge("Larkspur Lane Rentals", usd(185_000), day(2026, m, 1))
                })
                .to_vec(),
            month: oct,
            rows: vec![],
            changes: vec![],
        },
        Case {
            name: "a subscription that skipped a month",
            entries: vec![
                plan(usd(999), day(2026, 8, 5)),
                plan(usd(999), day(2026, 10, 5)),
            ],
            month: oct,
            rows: vec![(
                "Tidepool Streaming",
                usd(999),
                Some(Cadence::Monthly),
                day(2026, 10, 5),
            )],
            changes: vec![],
        },
        Case {
            name: "one month is not enough",
            entries: vec![plan(usd(999), day(2026, 10, 5))],
            month: oct,
            rows: vec![],
            changes: vec![],
        },
        Case {
            name: "months before the last three do not count",
            entries: vec![
                plan(usd(999), day(2026, 6, 5)),
                plan(usd(999), day(2026, 7, 5)),
                plan(usd(999), day(2026, 10, 5)),
            ],
            month: oct,
            rows: vec![],
            changes: vec![],
        },
        Case {
            name: "charges after the month do not count",
            entries: vec![
                plan(usd(999), day(2026, 10, 5)),
                plan(usd(999), day(2026, 11, 5)),
            ],
            month: oct,
            rows: vec![],
            changes: vec![],
        },
        Case {
            name: "amounts more than 5% apart are not one plan",
            entries: vec![
                plan(usd(1_000), day(2026, 9, 5)),
                plan(usd(1_060), day(2026, 10, 5)),
            ],
            month: oct,
            rows: vec![],
            changes: vec![],
        },
        Case {
            name: "within 5% is one plan, and its price changed",
            entries: vec![
                plan(usd(1_000), day(2026, 9, 5)),
                plan(usd(1_050), day(2026, 10, 5)),
            ],
            month: oct,
            rows: vec![(
                "Tidepool Streaming",
                usd(1_050),
                Some(Cadence::Monthly),
                day(2026, 10, 5),
            )],
            changes: vec![(usd(1_000), usd(1_050))],
        },
        Case {
            name: "a raise after two equal months",
            entries: vec![
                plan(usd(999), day(2026, 8, 5)),
                plan(usd(999), day(2026, 9, 5)),
                plan(usd(1_299), day(2026, 10, 5)),
            ],
            month: oct,
            rows: vec![(
                "Tidepool Streaming",
                usd(1_299),
                Some(Cadence::Monthly),
                day(2026, 10, 5),
            )],
            changes: vec![(usd(999), usd(1_299))],
        },
        Case {
            name: "several charges a month are shopping, not a plan",
            entries: vec![
                charge("Corner Grocer", usd(8_520), day(2026, 9, 3)),
                charge("Corner Grocer", usd(8_610), day(2026, 9, 17)),
                charge("Corner Grocer", usd(8_550), day(2026, 10, 2)),
                charge("Corner Grocer", usd(8_590), day(2026, 10, 16)),
            ],
            month: oct,
            rows: vec![],
            changes: vec![],
        },
        Case {
            name: "two currencies are not one plan",
            entries: vec![
                plan(usd(999), day(2026, 9, 5)),
                plan(eur(999), day(2026, 10, 5)),
            ],
            month: oct,
            rows: vec![],
            changes: vec![],
        },
        Case {
            name: "a refund is not a charge of the plan",
            entries: vec![
                plan(usd(999), day(2026, 9, 5)),
                plan(usd(999), day(2026, 10, 5)),
                plan(usd(-999), day(2026, 10, 6)),
            ],
            month: oct,
            rows: vec![(
                "Tidepool Streaming",
                usd(999),
                Some(Cadence::Monthly),
                day(2026, 10, 5),
            )],
            changes: vec![],
        },
        Case {
            name: "an entry of kind Subscription, once: no cadence yet",
            entries: vec![named(usd(4_800), day(2026, 3, 9))],
            month: oct,
            rows: vec![("Fernleaf Cloud", usd(4_800), None, day(2026, 3, 9))],
            changes: vec![],
        },
        Case {
            name: "of kind Subscription, weekly",
            entries: vec![
                named(usd(300), day(2026, 10, 1)),
                named(usd(300), day(2026, 10, 8)),
                named(usd(300), day(2026, 10, 15)),
            ],
            month: oct,
            rows: vec![(
                "Fernleaf Cloud",
                usd(300),
                Some(Cadence::Weekly),
                day(2026, 10, 15),
            )],
            changes: vec![],
        },
        Case {
            name: "of kind Subscription, yearly, both charges in the twelve months",
            entries: vec![
                named(usd(4_800), day(2025, 11, 1)),
                named(usd(5_400), day(2026, 10, 31)),
            ],
            month: oct,
            rows: vec![(
                "Fernleaf Cloud",
                usd(5_400),
                Some(Cadence::Yearly),
                day(2026, 10, 31),
            )],
            changes: vec![(usd(4_800), usd(5_400))],
        },
        Case {
            name: "of kind Subscription, more than twelve months ago",
            entries: vec![named(usd(4_800), day(2025, 10, 31))],
            month: oct,
            rows: vec![],
            changes: vec![],
        },
        Case {
            name: "the leap day, in the last three months of March",
            entries: vec![
                plan(usd(999), day(2028, 1, 29)),
                plan(usd(999), day(2028, 2, 29)),
            ],
            month: day(2028, 3, 1),
            rows: vec![(
                "Tidepool Streaming",
                usd(999),
                Some(Cadence::Monthly),
                day(2028, 2, 29),
            )],
            changes: vec![],
        },
    ];
    for case in cases {
        let s = summarize(&case.entries, case.month, case.month);
        let rows: Vec<_> = (s.subscriptions.iter())
            .map(|r| (r.payee.as_str(), r.amount, r.cadence, r.last_seen))
            .collect();
        assert_eq!(rows, case.rows, "{}", case.name);
        let changes: Vec<_> = s.price_changes.iter().map(|c| (c.was, c.now)).collect();
        assert_eq!(changes, case.changes, "{}", case.name);
        // A row carries every positive charge of its payee in the twelve months.
        for row in &s.subscriptions {
            let since = months_before(first_of(case.month), SUBSCRIPTION_MONTHS - 1);
            let mut want: Vec<&Entry> = (case.entries.iter())
                .filter(|e| e.payee == row.payee && e.amount.minor > 0)
                .filter(|e| e.date >= since && e.date <= row.last_seen)
                .collect();
            want.sort_by_key(|e| e.date);
            assert_eq!(row.entries, ids(&want), "{}", case.name);
        }
        for change in &s.price_changes {
            assert_eq!(change.entries.len(), 2, "{}", case.name);
        }
    }
}

/// A subscription's amount, cadence and last day.
type Row = (Money, Option<Cadence>, NaiveDate);

/// The subscriptions, and each price change, of October 2026 from charges at one payee, each a
/// named plan's (`true`) or not.
fn rows_of(
    charges: &[(bool, i64, NaiveDate)],
    month: NaiveDate,
) -> (Vec<Row>, Vec<(Money, Money)>) {
    let entries: Vec<Entry> = (charges.iter())
        .map(|&(named, minor, date)| {
            let kind = if named {
                Kind::Subscription
            } else {
                Kind::Charge
            };
            entry("statements/card.txt", kind, "Rivermart", usd(minor), date)
        })
        .collect();
    let s = summarize(&entries, month, month);
    let rows = (s.subscriptions.iter()).map(|r| (r.amount, r.cadence, r.last_seen));
    let changes = s.price_changes.iter().map(|c| (c.was, c.now));
    (rows.collect(), changes.collect())
}

#[test]
fn what_else_a_payee_sells_is_no_part_of_its_plan() {
    let on = |m, d| day(2026, m, d);
    let monthly = Some(Cadence::Monthly);
    let cases = [
        (
            "a plan, then shopping in its first month",
            vec![
                (true, 1_499, on(10, 3)),
                (false, 3_120, on(10, 9)),
                (false, 8_312, on(10, 16)),
            ],
            vec![(usd(1_499), None, on(10, 3))],
            vec![],
        ),
        (
            "a storage plan, and a laptop from the same payee",
            vec![
                (true, 299, on(9, 3)),
                (true, 299, on(10, 3)),
                (false, 129_900, on(10, 20)),
            ],
            vec![(usd(299), monthly, on(10, 3))],
            vec![],
        ),
        (
            "a plan that went on under another kind of entry",
            vec![
                (true, 299, on(9, 3)),
                (false, 299, on(10, 3)),
                (false, 129_900, on(10, 20)),
            ],
            vec![(usd(299), monthly, on(10, 3))],
            vec![],
        ),
        (
            "a plan no entry names, and one more thing bought in its last month",
            vec![
                (false, 3_000, on(8, 5)),
                (false, 3_000, on(9, 5)),
                (false, 3_000, on(10, 5)),
                (false, 800, on(10, 21)),
            ],
            vec![(usd(3_000), monthly, on(10, 5))],
            vec![],
        ),
        (
            "the named plan's own raise",
            vec![(true, 999, on(9, 5)), (true, 1_299, on(10, 5))],
            vec![(usd(1_299), monthly, on(10, 5))],
            vec![(usd(999), usd(1_299))],
        ),
    ];
    for (name, charges, rows, changes) in cases {
        assert_eq!(rows_of(&charges, on(10, 1)), (rows, changes), "{name}");
    }
}

#[test]
fn a_plan_is_listed_until_it_misses_a_charge() {
    let streamed = [(12, 2025), (1, 2026), (2, 2026)].map(|(m, y)| (true, 1_549, day(y, m, 5)));
    let row = (usd(1_549), Some(Cadence::Monthly), day(2026, 2, 5));
    // March's charge may not be on a statement yet; April says there was none.
    for (month, rows) in [(2, vec![row]), (3, vec![row]), (4, vec![]), (11, vec![])] {
        let got = rows_of(&streamed, day(2026, month, 1));
        assert_eq!(got.0, rows, "2026-{month}");
    }
}

#[test]
fn a_yearly_plan_is_yearly_whatever_day_it_charges() {
    let charges = [
        (true, 9_600, day(2025, 11, 5)),
        (true, 12_000, day(2026, 11, 5)),
    ];
    let row = |minor, y| (usd(minor), Some(Cadence::Yearly), day(y, 11, 5));
    let raise = vec![(usd(9_600), usd(12_000))];
    // From the second charge to the month it is due again, and not after.
    for month in [day(2026, 11, 1), day(2027, 6, 1), day(2027, 11, 1)] {
        assert_eq!(
            rows_of(&charges, month),
            (vec![row(12_000, 2026)], raise.clone()),
            "{month}"
        );
    }
    assert_eq!(rows_of(&charges, day(2027, 12, 1)), (vec![], vec![]));
    // One charge says nothing of how often it comes.
    let once = (usd(9_600), None, day(2025, 11, 5));
    assert_eq!(rows_of(&charges, day(2026, 10, 1)), (vec![once], vec![]));
}

#[test]
fn bills_and_renewals_by_their_due_dates() {
    let bill = |payee: &str, due| {
        due_on(
            entry(
                "bills/due.txt",
                Kind::BillDue,
                payee,
                usd(8_412),
                day(2026, 9, 1),
            ),
            due,
        )
    };
    let renewal = |payee: &str, due| {
        due_on(
            entry(
                "mail/renewals.txt",
                Kind::Renewal,
                payee,
                usd(48_000),
                day(2026, 9, 1),
            ),
            due,
        )
    };
    // (today, a bill's due date, listed?)
    let cases = [
        (day(2026, 10, 15), day(2026, 10, 15), true),
        (day(2026, 10, 15), day(2026, 11, 14), true),
        (day(2026, 10, 15), day(2026, 11, 15), false),
        (day(2026, 10, 15), day(2026, 10, 14), false),
        // 2028 has a February 29th: thirty days from February 28th is March 29th.
        (day(2028, 2, 28), day(2028, 3, 29), true),
        (day(2028, 2, 28), day(2028, 3, 30), false),
        (day(2027, 2, 28), day(2027, 3, 30), true),
        (day(2026, 12, 20), day(2027, 1, 19), true),
    ];
    for (today, due, listed) in cases {
        let entries = [bill("Brightwave Power", due)];
        let s = summarize(&entries, today, today);
        assert_eq!(s.bills.len(), usize::from(listed), "{today} {due}");
    }
    // (today, a renewal's date, listed?)
    let cases = [
        (day(2026, 10, 15), day(2026, 12, 14), true),
        (day(2026, 10, 15), day(2026, 12, 15), false),
        (day(2026, 10, 15), day(2026, 10, 15), true),
        (day(2026, 10, 15), day(2026, 10, 1), false),
    ];
    for (today, renews, listed) in cases {
        let entries = [renewal("Northfield Mutual", renews)];
        let s = summarize(&entries, today, today);
        assert_eq!(s.renewals.len(), usize::from(listed), "{today} {renews}");
    }

    // Soonest first; one bill in two sources once, with both; no due date, not listed.
    let today = day(2026, 10, 15);
    let water = bill("Rivermead Water", day(2026, 11, 2));
    let power = bill("Brightwave Power", day(2026, 10, 20));
    let mut power_mail = entry(
        "mail/bills.txt",
        Kind::BillDue,
        "BRIGHTWAVE POWER",
        usd(8_412),
        day(2026, 9, 2),
    );
    // The bill's mail on the bill's day: one bill.
    power_mail.date = day(2026, 9, 1);
    power_mail.due = Some(day(2026, 10, 20));
    let undated = entry(
        "bills/due.txt",
        Kind::BillDue,
        "Harbor Gas",
        usd(3_100),
        day(2026, 9, 1),
    );
    let entries = vec![
        water.clone(),
        power.clone(),
        power_mail.clone(),
        undated,
        renewal("Northfield Mutual", day(2026, 12, 1)),
        renewal("Oakridge Auto Cover", day(2026, 11, 1)),
    ];
    let s = summarize(&entries, today, today);
    let bills: Vec<_> = (s.bills.iter())
        .map(|b| (b.payee.as_str(), b.due, b.entries.clone()))
        .collect();
    assert_eq!(
        bills,
        vec![
            (
                "Brightwave Power",
                day(2026, 10, 20),
                ids(&[&power, &power_mail])
            ),
            ("Rivermead Water", day(2026, 11, 2), ids(&[&water])),
        ]
    );
    let renewals: Vec<_> = (s.renewals.iter())
        .map(|r| (r.payee.as_str(), r.renews))
        .collect();
    assert_eq!(
        renewals,
        vec![
            ("Oakridge Auto Cover", day(2026, 11, 1)),
            ("Northfield Mutual", day(2026, 12, 1)),
        ]
    );
}

#[test]
fn a_sum_past_an_i64_is_dropped_not_wrapped() {
    let big = in_category(
        charge("Gilded Vault Holdings", usd(i64::MAX), day(2026, 10, 1)),
        Category::Housing,
    );
    let more = in_category(
        charge("Gilded Vault Annex", usd(1), day(2026, 10, 2)),
        Category::Housing,
    );
    let euros = in_category(
        charge("Gilded Vault Europe", eur(1), day(2026, 10, 3)),
        Category::Housing,
    );
    let entries = [big.clone(), more.clone(), euros.clone()];
    let s = summarize(&entries, day(2026, 10, 1), day(2026, 10, 31));
    let housing = &s.spent[&Category::Housing];
    assert_eq!(housing.amounts, vec![eur(1), usd(i64::MAX)]);
    assert_eq!(housing.entries, ids(&[&big, &euros]));
    assert_eq!(
        s.coverage.dropped,
        vec![Dropped {
            origin: more.source.origin.clone(),
            line: Some(more.source.line),
            reason: TOO_LARGE.into(),
        }]
    );
}

#[test]
fn a_bill_and_its_reminders_are_one_and_a_paid_one_is_none() {
    let today = day(2026, 11, 18);
    let bill = |file: &str, minor, issued, due| {
        due_on(
            entry(file, Kind::BillDue, "Brightwave Power", usd(minor), issued),
            due,
        )
    };
    let (issued, due) = (day(2026, 11, 2), day(2026, 11, 24));
    let paid = |minor, date| charge("BRIGHTWAVE POWER AUTOPAY", usd(minor), date);
    let one = |minor| {
        vec![
            bill("bill.pdf", minor, issued, due),
            bill("your bill is ready.eml", minor, issued, due),
            bill("reminder.eml", minor, day(2026, 11, 17), due),
        ]
    };
    let with = |mut entries: Vec<Entry>, more: Vec<Entry>| {
        entries.extend(more);
        entries
    };
    let october = bill("october.pdf", 8_420, day(2026, 10, 2), day(2026, 10, 24));
    let cases = [
        ("a bill, its mail and a reminder", one(8_420), 1),
        (
            "paid since",
            with(one(8_420), vec![paid(8_420, day(2026, 11, 16))]),
            0,
        ),
        (
            "another sum paid",
            with(one(8_420), vec![paid(8_410, day(2026, 11, 16))]),
            1,
        ),
        // October's payment is October's bill's, also when that one came late.
        (
            "last month's paid",
            with(one(8_420), vec![paid(8_420, day(2026, 10, 24))]),
            1,
        ),
        (
            "last month's paid late",
            with(one(8_420), vec![october, paid(8_420, day(2026, 11, 3))]),
            1,
        ),
        ("nothing to pay", one(0), 0),
        (
            "two bills of one text",
            vec![
                bill("bills.txt", 4_110, issued, due),
                bill("bills.txt", 4_110, issued, due),
            ],
            2,
        ),
    ];
    for (name, entries, bills) in cases {
        let s = summarize(&entries, today, today);
        assert_eq!(s.bills.len(), bills, "{name}: {:?}", s.bills);
    }
    let entries = one(8_420);
    let s = summarize(&entries, today, today);
    assert_eq!(s.bills[0].entries.len(), 3);

    let plan = |file: &str| Entry {
        kind: Kind::Renewal,
        ..bill(file, 48_000, issued, day(2026, 12, 1))
    };
    let s = summarize(&[plan("notice.txt"), plan("notice.eml")], today, today);
    assert_eq!(s.renewals.len(), 1);
}
