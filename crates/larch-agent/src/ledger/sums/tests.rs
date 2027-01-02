//! What a line shows of a sum, and what stands beside it. Shops are invented.

use super::*;

fn currency(code: &str) -> Currency {
    code.parse().unwrap()
}

/// Which way `line`, of a document whose sums are in `code`, says that the sum `written` went, if
/// it writes that sum.
fn reads(line: &str, written: &str, code: &str) -> Option<Way> {
    let amount = Money::parse(written)
        .or_else(|_| Money::parse(&format!("{written} {code}")))
        .unwrap();
    let usd = Some(currency("USD"));
    writes(line, written, amount, Some(currency(code)), usd)
}

/// Whether `line`, of a document in US dollars, writes the sum `written`.
fn shows(line: &str, written: &str) -> bool {
    reads(line, written, "USD").is_some()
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

/// A number beside a currency is a sum in that one and no other, whichever of the marks the worker
/// left out; one between two sums is the nearer one's, and when it is as near to both, neither
/// passes for a bare sum.
#[test]
fn a_foreign_sum_is_not_in_the_documents_currency() {
    for (line, written) in [
        ("10/05 HOTEL BANGKOK THB 1,500.00", "1,500.00"),
        ("10/05 HOTEL BANGKOK THB 1,500.00", "$1,500.00"),
        ("10/05,HOTEL BANGKOK,\"1,500.00\",THB", "1,500.00"),
        ("10/05 HOTEL DELHI \u{20b9}9,850.00", "$9,850.00"),
        ("10/05 HOTEL DELHI Rs. 9,850.00", "$9,850.00"),
        ("10/05 HOTEL TORONTO C$145.00", "$145.00"),
        ("10/05 HOTEL TORONTO $145.00 CAD", "$145.00"),
        ("10/05 HOTEL TORONTO CAD $145.00", "$145.00"),
        ("Total (CAD): $145.00", "$145.00"),
        ("10/05 HOTEL BANGKOK (1,500.00) THB", "1,500.00"),
        ("10/05 HOTEL TORONTO $145.00 CAD $105.00", "$145.00"),
        ("10/05 HOTEL PRAHA 2850.00 Kč", "$2850.00"),
        ("10/05 HOTEL BANGKOK 1,500.00 THB 46.12", "1,500.00"),
        ("10/05 HOTEL BANGKOK 1,500.00 THB 46.12", "46.12"),
        ("10/05 HOTEL OSAKA ¥5,000.00", "5,000.00"),
    ] {
        assert!(!shows(line, written), "{line}: {written}");
    }
    for (line, written) in [
        ("10/05 HOTEL BANGKOK 1,500.00 THB $46.12", "$46.12"),
        ("10/05 HOTEL BANGKOK 1,500.00 THB   46.12", "46.12"),
        ("10/05 HOTEL BANGKOK 1,500.00 THB\t46.12", "46.12"),
        ("10/05 HOTEL BANGKOK $46.12 THB 1,500.00", "$46.12"),
        ("10/05 HOTEL BANGKOK 46.12   THB 1,500.00", "46.12"),
        ("10/05,HOTEL BANGKOK,46.12,USD", "46.12"),
        ("10/05 HOTEL AUSTIN US$145.00", "$145.00"),
        ("10/05 TOTAL$145.00", "$145.00"),
        ("10/05 ACME 82.15 $1,417.85", "82.15"),
        ("10/05 ACME USD12", "$12"),
        ("10/05 ACME $12.00 USD", "$12.00"),
    ] {
        assert!(shows(line, written), "{line}: {written}");
    }
    // Written the country's own way, it is in the currency the document names.
    for (line, written, code) in [
        ("10/05 POTRAVINY 285,00 Kč", "285,00", "CZK"),
        ("10/05 MATBUTIK 85,00 kr", "85,00 SEK", "SEK"),
        ("10/05 HOTEL TORONTO C$145.00", "145.00", "CAD"),
        ("10/05 HOTEL TORONTO $145.00 CAD", "CAD 145.00", "USD"),
        ("Total (CAD): $145.00", "CAD 145.00", "USD"),
        ("10/05 BAZAAR Rs. 9,850.00", "9,850.00", "INR"),
    ] {
        assert!(reads(line, written, code).is_some(), "{line}: {written}");
    }
    assert!(reads("10/05 MATBUTIK 85,00 kr", "85,00", "EUR").is_none());
}

#[test]
fn the_end_of_a_sum_is_not_the_sum() {
    for (line, end, whole, code) in [
        (
            "05/10/2026 HOTEL LYON 1 850,00 €",
            "850,00 €",
            "1 850,00 €",
            "EUR",
        ),
        (
            "05/10/2026 HOTEL LYON 1\u{a0}850,00 €",
            "850,00 €",
            "1850,00 €",
            "EUR",
        ),
        (
            "05/10 HOTEL LYON 2 341 850,00",
            "850,00",
            "2 341 850,00",
            "EUR",
        ),
        (
            "05/10 HOTEL BERN CHF 1'850.00",
            "CHF 850.00",
            "CHF 1'850.00",
            "CHF",
        ),
        (
            "05/10 HOTEL AUSTIN $1\u{202f}850.00",
            "$850.00",
            "$1850.00",
            "USD",
        ),
        ("05/10 VIREMENT -1 850,00", "850,00", "1 850,00", "EUR"),
    ] {
        assert_eq!(reads(line, end, code), None, "{line}: {end}");
        assert!(reads(line, whole, code).is_some(), "{line}: {whole}");
    }
    // A date, a time or a plain number before a sum is no part of it.
    for (line, written, code) in [
        ("05/10 850,00 €", "850,00 €", "EUR"),
        ("05/10/26 850,00 €", "850,00 €", "EUR"),
        ("Oct 5 850,00 €", "850,00 €", "EUR"),
        ("10:30 850,00 €", "850,00 €", "EUR"),
        ("Room 1204 850,00 €", "850,00 €", "EUR"),
        ("10/05 Unit 12 850.00", "850.00", "USD"),
    ] {
        assert!(reads(line, written, code).is_some(), "{line}: {written}");
    }
}

#[test]
fn a_sum_says_which_way_it_went() {
    use Way::*;
    for (line, written, way) in [
        ("10/12 ACME $42.00", "$42.00", Plain),
        ("10/12 ACME -$42.00", "$42.00", Minus),
        ("10/12 ACME $-42.00", "$42.00", Minus),
        ("10/12 ACME USD -42.00", "$42.00", Minus),
        ("10/12 ACME \u{2212}$42.00", "$42.00", Minus),
        ("10/12 ACME \u{2013}42.00", "$42.00", Minus),
        ("10/12 ACME $42.00-", "$42.00", Minus),
        ("10/12 ACME 42.00- 1,417.85", "$42.00", Minus),
        ("10/12 ACME 42.00 USD-", "$42.00", Minus),
        ("10/12 ACME ($42.00)", "$42.00", Minus),
        ("10/12 ACME (42.00) USD", "$42.00", Minus),
        ("(42.00)", "$42.00", Minus),
        ("10/12;ACME;-42.00;1417.85", "$42.00", Minus),
        ("10/12 ACME +$42.00", "$42.00", Plus),
        ("10/12 ACME $42.00 CR", "$42.00", Credit),
        ("10/12 ACME 42.00CR", "$42.00", Credit),
        ("10/12 ACME 42.00 USD Cr", "$42.00", Credit),
        // No minus: a dash between words and a sum, a hyphen, a range, a sentence's aside.
        ("10/12 Streamly Plus - $42.00", "$42.00", Plain),
        ("10/12 Streamly Plus - 42.00", "$42.00", Plain),
        ("10/12 REF-42.00", "$42.00", Plain),
        ("10/12 $42.00-$50.00", "$42.00", Plain),
        ("Streamly Plus renews on 10/12 ($42.00)", "$42.00", Plain),
        ("10/12 SAN JOSE CR 42.00", "$42.00", Plain),
    ] {
        assert_eq!(reads(line, written, "USD"), Some(way), "{line}");
    }
}

#[test]
fn a_documents_rows_say_what_its_minus_means() {
    use Minus::*;
    let (rent, power, pay) = (
        "10/01/2026 LARKSPUR LANE RENTALS -$1,850.00",
        "10/05/2026 NORTHWIND POWER -$82.15",
        "10/15/2026 PAYROLL ALDER WORKS $3,200.00",
    );
    let (books, plan, back) = (
        "10/03/2026 QUILLNEST BOOKS $18.40",
        "10/05/2026 STREAMLY PLUS $15.49",
        "10/12/2026 ACME STORE $42.00-",
    );
    let cases: [(&[&str], Minus); 18] = [
        (&["Opening balance $5,000.00", rent, power, pay], Spent),
        // One payment and the pay are enough, and so are two payments alone; one alone is not.
        (&[rent, pay], Spent),
        (&[rent, power], Spent),
        (&[rent], Unclear),
        (&["10/05/2026 ATM WITHDRAWAL -$60.00", books, plan], Spent),
        (
            &[power, "10/15/2026 JONES LLC +$900.00", books, plan],
            Spent,
        ),
        // Customers' payments with no word for it, beside one of the user's own.
        (&["Harrowgate Bank", books, plan, rent], Unclear),
        // A statement of a card, by its header, by the payment to it, or by its many purchases.
        (&["Orchardine card", books, plan, back], Back),
        (
            &[books, plan, "10/09/2026 PAYMENT THANK YOU -$1,240.00"],
            Back,
        ),
        (&[books, plan, books, plan, books, back], Back),
        (&["Orchardine card", books, back], Unclear),
        (&["Orchardine card", back, back, back], Unclear),
        (
            &["Card payments", power, rent, power, rent, power, books],
            Spent,
        ),
        // An account's statement speaks of cards too, and pays one.
        (
            &["Checking. Lost card? Call us.", rent, power, back, books],
            Spent,
        ),
        (&[rent, power, pay, "10/20/2026 FEE REVERSAL -$5.00"], Spent),
        (
            &[rent, pay, books, "10/20/2026 FEE REVERSAL -$5.00"],
            Unclear,
        ),
        // Rows whose dates stand on lines of their own.
        (
            &["10/01/2026", "LARKSPUR -1,850.00", "NORTHWIND -82.15"],
            Spent,
        ),
        (&[books, plan], Unclear),
    ];
    for (rows, meant) in cases {
        let calendar = Calendar::of(rows, Some(currency("USD")));
        assert_eq!(minus(rows, &calendar), meant, "{rows:#?}");
    }
}

#[test]
fn a_dollar_sign_is_the_dollar_the_document_says() {
    let stands = |text: &str| dollar(text).map(Currency::code);
    for (text, code) in [
        ("Maple bank, all sums in CAD\n10/05 NORTHWIND $82.15", "CAD"),
        ("Currency: AUD\n10/05 NORTHWIND $82.15", "AUD"),
        ("Amounts are in New Zealand dollars.", "NZD"),
        ("Date | Shop | Amount (SGD)", "SGD"),
        ("Your Canadian dollar account", "CAD"),
        ("Amounts in U.S. dollars", "USD"),
        ("Relevé, soldes en CAD", "CAD"),
        ("Date | Foreign amount | Amount (CAD)", "CAD"),
        ("Invoice\nTotal (CAD): $145.00\nPaid $145.00", "CAD"),
        ("Order total: $145.00 CAD", "CAD"),
        ("Amounts in USD\n10/05 HOTEL TORONTO $145.00 CAD", "USD"),
        ("Total: $12.00 USD", "USD"),
        // It says nothing of the document's own sums.
        ("Synthetic Bank\n10/05 NORTHWIND $82.15", "USD"),
        ("10/05 HOTEL TORONTO in CAD 145.00 $105.00", "USD"),
        ("Foreign transactions in CAD cost 3% more", "USD"),
        ("Purchases made in CAD cost 3% more", "USD"),
        ("Original amount (CAD) | Amount", "USD"),
        // One purchase abroad does not say it of the others.
        ("10/05 HOTEL TORONTO $145.00 CAD\n10/06 ACME $20.00", "USD"),
    ] {
        assert_eq!(stands(text), Some(code), "{text}");
    }
    // It says two: then a `$` alone may be either.
    assert_eq!(stands("Amounts in CAD\nAmounts in USD"), None);
}
