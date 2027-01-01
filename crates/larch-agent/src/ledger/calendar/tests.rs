//! What a document's dates say of a day that leaves its year out, or that may read either way
//! round. Shops and accounts are invented.

use super::*;

fn ymd(y: i32, m: u32, d: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, d).unwrap()
}

/// The calendar of `text`, whose sums are in `currency`.
fn calendar(text: &str, currency: &str) -> Calendar {
    let lines: Vec<&str> = text.lines().collect();
    Calendar::of(&lines, currency.parse().ok())
}

#[test]
fn a_day_without_a_year_takes_the_documents() {
    let cases = [
        // A period across New Year has two years: each row is on its own side of it.
        ("Period 12/15/2024 to 01/14/2025", (12, 20), Some(2024)),
        ("Period 12/15/2024 to 01/14/2025", (1, 3), Some(2025)),
        // The period, not the day the statement was printed or the account was opened.
        (
            "Opened 10/09/2019\nPeriod 09/01/2024 - 09/30/2024\nPrinted 10/02/2025",
            (9, 12),
            Some(2024),
        ),
        // A statement's date alone: its rows come before it.
        ("Statement date: Jan 14, 2025", (12, 20), Some(2024)),
        ("Statement date: Jan 14, 2025", (1, 3), Some(2025)),
        ("Statement date: Jan 14, 2025", (2, 1), None),
        (
            "From 2024-09-01/2024-09-30.\nPrinted 2025-10-02.",
            (9, 12),
            Some(2024),
        ),
        (
            "From 09/01/24-09/30/24.\nPrinted 10/02/25.",
            (9, 12),
            Some(2024),
        ),
        // A month in words, and a period whose year is written once.
        ("Statement, October 2026", (10, 31), Some(2026)),
        ("January - December 2024", (3, 3), Some(2024)),
        ("December 15 - January 14, 2025", (12, 20), Some(2024)),
        // Two years that hold it as well as each other, and none at all.
        ("Bill of Oct 2, 2024\nBill of Oct 2, 2025", (10, 1), None),
        ("Statement 4471", (10, 1), None),
        ("Nov 18 4471", (11, 17), None),
    ];
    for (text, (month, day), year) in cases {
        let got = calendar(text, "USD").year(month, day, 1999);
        assert_eq!(got, year, "{month}/{day} in {text:?}");
    }
    // Of the two years it gives, the worker's; not one it does not give.
    let text = "Statement date: October 31, 2026\nRates effective January 1, 2025";
    let year = |said| calendar(text, "USD").year(10, 5, said);
    assert_eq!([2024, 2025, 2026].map(year), [Some(2024), None, Some(2026)]);
}

#[test]
fn one_order_is_read_through_a_document() {
    let may = |text: &str, currency: &str| {
        let c = calendar(text, currency);
        let n = 1 + text.lines().position(|l| l.contains("05/10")).unwrap() as u64;
        c.on(n)[0].iter().map(|r| r.0).collect::<Vec<i64>>()
    };
    let cases = [
        // A date that is a day only one way round settles the others.
        ("05/10/2026 CAFE\n17/10/2026 CAFE", "USD", vec![10]),
        ("05/10 CAFE\n05/17 CAFE", "EUR", vec![5]),
        (
            "05/10/2026 CAFE\nValid thru 08/27\n14/10/2026 X",
            "USD",
            vec![10],
        ),
        ("05/10/2026 CAFE\nam 07.10.2026 gedruckt", "", vec![10]),
        // A month in words does, and else the currency's country.
        ("October 2026\n05/10 CAFE", "USD", vec![10]),
        ("05/10/2026 CAFE", "USD", vec![5]),
        ("05/10/2026 CAFE", "GBP", vec![10]),
        // Nothing does: it stays two days.
        ("05/10/2026 CAFE", "CAD", vec![5, 10]),
        ("05/10/2026 CAFE", "", vec![5, 10]),
    ];
    for (text, currency, months) in cases {
        assert_eq!(may(text, currency), months, "{text:?} in {currency:?}");
    }
}

#[test]
fn a_fraction_or_a_sum_is_no_date() {
    for line in [
        "24/7 Fitness monthly membership $25.00",
        "Open 24/7",
        "Beef, 1/2 lb $5.00",
        "ACME 12.05 EUR and 1.850.000 EUR",
        "Order 10/05/4471",
    ] {
        assert!(calendar(line, "USD").on(1).is_empty(), "{line}");
    }
    // At the start of a row it is the day.
    assert_eq!(calendar("1/2 CAFE $5.00", "USD").on(1), [[(1, 2, None)]]);
}

#[test]
fn the_head_is_the_first_dated_lines_without_a_sum() {
    let text = "Harrowgate Bank\n10/01/2026 opening balance $5.00\n\
                Period 10/01/2026 to 10/31/2026\n10/05 CAFE $4.50\nPrinted Nov 2, 2026\n\
                Call us by 12/31/2026";
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(Calendar::head(&lines, 2), [2, 4]);
    let long = format!("{} 10/01/2026", "word ".repeat(HEAD_BYTES / 5));
    assert!(Calendar::head(&[&long], 2).is_empty());
}

#[test]
fn a_due_date_without_a_year_is_the_next_or_just_past() {
    let cases = [
        (ymd(2024, 12, 20), (1, 9), true, Some(2025)),
        (ymd(2024, 11, 20), (12, 9), true, Some(2024)),
        // A reminder names the day the bill was due; a plan does not renew in the past.
        (ymd(2025, 1, 5), (12, 20), true, Some(2024)),
        (ymd(2025, 1, 5), (12, 20), false, Some(2025)),
        (ymd(2025, 1, 5), (1, 5), true, Some(2025)),
    ];
    for (date, (month, day), bill, year) in cases {
        assert_eq!(
            due_year(date, month, day, bill),
            year,
            "{date} {month}/{day}"
        );
    }
}
