//! What a line shows of a sum, and what stands beside it. Shops are invented.

use super::*;

/// Whether `line`, of a document in US dollars, writes the sum `written`.
fn shows(line: &str, written: &str) -> bool {
    let usd: Currency = "USD".parse().unwrap();
    let amount = Money::parse(written)
        .or_else(|_| Money::parse(&format!("{written} USD")))
        .unwrap();
    writes(line, written, amount, Some(usd)).is_some()
}

#[test]
fn a_price_whose_cents_stand_apart_is_not_its_dollars() {
    for (line, written) in [
        ("Plan $49 99 a month", "$49"),
        ("Plan $1,049 99", "$1,049"),
        ("Plan 49 99 €", "99 €"),
    ] {
        assert!(!shows(line, written), "{line}: {written}");
    }
    for (line, written) in [
        ("Paid $49 10/05/2026", "$49"),
        ("Paid $49 on day 99", "$49"),
        ("Paid $49.50 12 items", "$49.50"),
        ("Check 1042 $82.15", "$82.15"),
        ("10/05 82.15", "82.15"),
        ("2026-10-05 12 €", "12 €"),
    ] {
        assert!(shows(line, written), "{line}: {written}");
    }
}
