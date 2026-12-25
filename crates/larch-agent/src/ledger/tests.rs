//! The ledger contract's checks: sums read exactly or not at all, entry ids that never move, and
//! every type through serde and back. Payees, files and ids are invented.

use std::{collections::BTreeSet, fmt::Debug};

use serde::de::DeserializeOwned;

use super::*;

/// SHA-256 of "Synthetic statement, October\n".
const OCTOBER: &str = "3720b0ffb5b8660df6f1fc9b7eeed37e64fa7f1e2ca56475e62e02c2473bb95e";
/// SHA-256 of "Synthetic statement, November\n".
const NOVEMBER: &str = "915e057df01eeb34c703d2498c0aad40e8d467182eef39409dea0179db61d95c";

const KINDS: [Kind; 5] = [
    Kind::Charge,
    Kind::Income,
    Kind::BillDue,
    Kind::Subscription,
    Kind::Renewal,
];

fn money(minor: i64, code: &str) -> Money {
    Money {
        minor,
        currency: code.parse().unwrap(),
    }
}

fn day(year: i32, month: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(year, month, day).unwrap()
}

fn source(sha256: &str, line: u32) -> Source {
    Source {
        origin: Origin::File {
            path: "statements/october.txt".into(),
        },
        sha256: sha256.into(),
        line,
        page: None,
        quote: "10/01 LARKSPUR LANE RENTALS $1,850.00".into(),
    }
}

/// `value`'s JSON, after checking that it reads back as `value`.
fn round<T: Serialize + DeserializeOwned + PartialEq + Debug>(value: &T) -> String {
    let json = serde_json::to_string(value).unwrap();
    assert_eq!(&serde_json::from_str::<T>(&json).unwrap(), value, "{json}");
    json
}

#[test]
fn money_reads_each_form() {
    let cases = [
        ("$1,850.00", 185_000, "USD"),
        ("1.850,00 EUR", 185_000, "EUR"),
        ("USD 12", 1_200, "USD"),
        ("USD12", 1_200, "USD"),
        ("12 USD", 1_200, "USD"),
        ("12,50 €", 1_250, "EUR"),
        ("€12.50", 1_250, "EUR"),
        ("£0.99", 99, "GBP"),
        ("$ 3", 300, "USD"),
        ("  $3\t", 300, "USD"),
        ("$12.5", 1_250, "USD"),
        ("1,5 EUR", 150, "EUR"),
        ("$1,850.5", 185_050, "USD"),
        ("$1,850,000", 185_000_000, "USD"),
        ("1.850.000 EUR", 185_000_000, "EUR"),
        // The yen has no decimals, so one separator before three digits is thousands.
        ("JPY 1,850", 1_850, "JPY"),
        ("1.850 JPY", 1_850, "JPY"),
        ("CAD 1,850.00", 185_000, "CAD"),
        ("$12.00 USD", 1_200, "USD"),
        ("$0.00", 0, "USD"),
        ("-$12.00", -1_200, "USD"),
        ("$-12.00", -1_200, "USD"),
        ("USD -12", -1_200, "USD"),
        ("-12,50 €", -1_250, "EUR"),
        // One `,` before three digits is thousands where the currency writes `,` there.
        ("$1,850", 185_000, "USD"),
        ("£12,000", 1_200_000, "GBP"),
        ("CAD 1,850", 185_000, "CAD"),
        // Thousands set apart as each country sets them.
        ("1 850,00 EUR", 185_000, "EUR"),
        ("1\u{a0}850,00 €", 185_000, "EUR"),
        ("-1\u{202f}850,00 €", -185_000, "EUR"),
        ("CHF 1'850.00", 185_000, "CHF"),
        ("CHF 1’850.00", 185_000, "CHF"),
        ("1 234 850,00 PLN", 123_485_000, "PLN"),
        ("1 850 SEK", 185_000, "SEK"),
        ("₹1,00,000.00", 10_000_000, "INR"),
        ("INR 12,34,567", 123_456_700, "INR"),
        ("INR 1,234,567.00", 123_456_700, "INR"),
        // A typesetter's minus.
        ("\u{2212}$42.00", -4_200, "USD"),
        ("$92,233,720,368,547,758.07", i64::MAX, "USD"),
        ("-$92,233,720,368,547,758.07", -i64::MAX, "USD"),
    ];
    for (text, minor, code) in cases {
        assert_eq!(Money::parse(text), Ok(money(minor, code)), "{text}");
    }
}

#[test]
fn money_reads_back_what_it_shows() {
    let shown = [
        (money(185_000, "USD"), "$1,850.00"),
        (money(-1_250, "EUR"), "-€12.50"),
        (money(99, "GBP"), "£0.99"),
        (money(1_850, "JPY"), "JPY 1,850"),
        (money(5, "CAD"), "CAD 0.05"),
        (money(-5, "CAD"), "-CAD 0.05"),
        (money(0, "USD"), "$0.00"),
        (money(100_000_000, "GBP"), "£1,000,000.00"),
        (money(999, "KRW"), "KRW 999"),
        (money(i64::MAX, "USD"), "$92,233,720,368,547,758.07"),
    ];
    for (m, text) in shown {
        assert_eq!(m.to_string(), text);
        assert_eq!(Money::parse(text), Ok(m), "{text}");
    }
    for (code, _) in CURRENCIES {
        for minor in [
            1,
            12,
            123,
            1_234,
            12_345,
            123_456,
            1_234_567,
            1_000_000_000_007,
        ] {
            for m in [money(minor, code), money(-minor, code)] {
                assert_eq!(Money::parse(&m.to_string()), Ok(m), "{m}");
            }
        }
    }
    // i64::MIN has no positive twin, so its text is past what `parse` reads.
    let min = money(i64::MIN, "USD").to_string();
    assert_eq!(min, "-$92,233,720,368,547,758.08");
    assert_eq!(Money::parse(&min), Err(MoneyError::Overflow));
}

#[test]
fn money_refuses_what_it_cannot_read_exactly() {
    use MoneyError::*;
    let cases = [
        // One separator before three digits: thousands, or decimals as in "$3.459" a gallon or
        // "1,859 €" a litre. Only a `,` in a currency that writes it between thousands is read.
        ("1.850 EUR", Ambiguous),
        ("1,850 €", Ambiguous),
        ("$3.459", Ambiguous),
        ("£0.850", Ambiguous),
        ("0,850 EUR", Ambiguous),
        // As thousands, a first group of 0 is no number.
        ("0,850 GBP", Malformed),
        // Separators no rule reads.
        ("$1,850,00", Malformed),
        ("1.850.00 EUR", Malformed),
        ("$1.850,000.00", Malformed),
        ("$1,85.00", Malformed),
        ("$1,,850.00", Malformed),
        ("$1850,000.00", Malformed),
        ("$.50", Malformed),
        ("$12.", Malformed),
        ("$01.00", Malformed),
        ("$0,850,000", Malformed),
        ("1 85,00 EUR", Malformed),
        ("1 850 000,00 0 EUR", Malformed),
        ("1850 000,00 EUR", Malformed),
        ("1 850'000,00 EUR", Malformed),
        ("1 850.000,00 EUR", Malformed),
        ("0 850,00 EUR", Malformed),
        ("1, 5 EUR", Malformed),
        ("12 13 USD", Malformed),
        ("1 850,123 EUR", Precision),
        ("$1,00,000.00", Malformed),
        ("INR 1,00,00.00", Malformed),
        ("INR 100,00,000.00", Malformed),
        // More decimals than the currency has.
        ("$1,850.505", Precision),
        ("JPY 12.5", Precision),
        ("JPY 1,850.00", Precision),
        // No currency, or not one.
        ("1,850.00", NoCurrency),
        ("12", NoCurrency),
        ("XYZ 12", UnknownCurrency("XYZ".into())),
        ("usd 12", Malformed),
        ("USDX 12", Malformed),
        ("€12 USD", Currencies),
        ("$12 $", Currencies),
        ("USD 12 EUR", Currencies),
        ("USD 12 USD", Currencies),
        // A minus on zero.
        ("-$0.00", NegativeZero),
        ("USD -0", NegativeZero),
        ("-0,00 €", NegativeZero),
        // Past what an i64 holds.
        ("$92,233,720,368,547,758.08", Overflow),
        ("USD 100000000000000000000", Overflow),
        ("JPY 9,223,372,036,854,775,808", Overflow),
        // Not one sum alone.
        ("", Malformed),
        ("   ", Malformed),
        ("$", Malformed),
        ("USD", Malformed),
        ("Total $12", Malformed),
        ("$12 total", Malformed),
        ("$12 and $13", Malformed),
        ("--$12", Malformed),
        ("-$-12", Malformed),
        ("- $12", Malformed),
        ("$12-", Malformed),
        ("$1e3", Malformed),
        ("(12.00) USD", Malformed),
        ("$１２", Malformed),
    ];
    for (text, error) in cases {
        assert_eq!(Money::parse(text), Err(error), "{text}");
    }
}

#[test]
fn entry_ids_hold_still() {
    let s = source(OCTOBER, 12);
    let id = EntryId::of(&s, Kind::Charge);
    // The first 16 hex digits of the SHA-256 of
    // `{"kind":"file","path":"statements/october.txt"}:<OCTOBER>:12:charge`, from shasum -a 256:
    // a kept entry's id never changes, from run to run or release to release.
    assert_eq!(id.as_str(), "5cbc76d701804c6d");
    assert_eq!(EntryId::of(&source(OCTOBER, 12), Kind::Charge), id);

    // The text, the line and the kind each change it.
    assert_ne!(EntryId::of(&source(NOVEMBER, 12), Kind::Charge), id);
    assert_ne!(EntryId::of(&source(OCTOBER, 13), Kind::Charge), id);
    let kinds: BTreeSet<EntryId> = KINDS.iter().map(|&k| EntryId::of(&s, k)).collect();
    assert_eq!(kinds.len(), KINDS.len());

    // Where the text was found changes it too: the same statement saved as a mail attachment
    // keeps its own entry, which the summary counts once with this one.
    let elsewhere = Source {
        origin: Origin::Mail {
            file: "mail/inbox.mbox".into(),
            message_id: "<a1@example.invalid>".into(),
        },
        ..s.clone()
    };
    assert_ne!(EntryId::of(&elsewhere, Kind::Charge), id);
    // The page and the quote do not.
    let quoted = Source {
        page: Some(2),
        quote: "Rent  $1,850.00".into(),
        ..s
    };
    assert_eq!(EntryId::of(&quoted, Kind::Charge), id);
}

/// A synthetic month: rent, power, a streaming plan whose price went up, pay and a renewal.
fn month() -> (Vec<Entry>, Summary) {
    let entry = |kind, payee: &str, amount, date, due, category, line| {
        let source = Source {
            page: Some(1),
            ..source(OCTOBER, line)
        };
        Entry {
            id: EntryId::of(&source, kind),
            kind,
            payee: payee.into(),
            amount,
            date,
            due,
            category,
            source,
        }
    };
    let entries = vec![
        entry(
            Kind::Charge,
            "Larkspur Lane Rentals",
            money(185_000, "USD"),
            day(2026, 10, 1),
            None,
            Category::Housing,
            4,
        ),
        entry(
            Kind::BillDue,
            "Brightwave Power",
            money(8_412, "USD"),
            day(2026, 10, 20),
            Some(day(2026, 11, 14)),
            Category::Utilities,
            9,
        ),
        entry(
            Kind::Subscription,
            "Tidepool Streaming",
            money(1_299, "USD"),
            day(2026, 10, 5),
            None,
            Category::Subscriptions,
            11,
        ),
        entry(
            Kind::Income,
            "Quillfeather Studio",
            money(412_000, "USD"),
            day(2026, 10, 15),
            None,
            Category::Income,
            15,
        ),
        entry(
            Kind::Renewal,
            "Northfield Mutual",
            money(48_000, "EUR"),
            day(2026, 10, 28),
            Some(day(2026, 12, 1)),
            Category::Insurance,
            21,
        ),
    ];
    let ids = |at: &[usize]| {
        at.iter()
            .map(|&i| entries[i].id.clone())
            .collect::<Vec<_>>()
    };
    let summary = Summary {
        month: day(2026, 10, 1),
        as_of: day(2026, 10, 31),
        spent: BTreeMap::from([
            (
                Category::Housing,
                Total {
                    amounts: vec![money(185_000, "USD")],
                    entries: ids(&[0]),
                },
            ),
            (
                Category::Subscriptions,
                Total {
                    amounts: vec![money(1_299, "USD")],
                    entries: ids(&[2]),
                },
            ),
        ]),
        income: Total {
            amounts: vec![money(412_000, "USD")],
            entries: ids(&[3]),
        },
        subscriptions: vec![Subscription {
            payee: "Tidepool Streaming".into(),
            amount: money(1_299, "USD"),
            cadence: Some(Cadence::Monthly),
            last_seen: day(2026, 10, 5),
            entries: ids(&[2]),
        }],
        bills: vec![Bill {
            payee: "Brightwave Power".into(),
            amount: money(8_412, "USD"),
            due: day(2026, 11, 14),
            entries: ids(&[1]),
        }],
        price_changes: vec![PriceChange {
            payee: "Tidepool Streaming".into(),
            was: money(999, "USD"),
            now: money(1_299, "USD"),
            entries: ids(&[2]),
        }],
        renewals: vec![Renewal {
            payee: "Northfield Mutual".into(),
            amount: money(48_000, "EUR"),
            renews: day(2026, 12, 1),
            entries: ids(&[4]),
        }],
        coverage: Coverage {
            read: 3,
            failed: vec![Unread {
                origin: Origin::Connection {
                    server_id: "drive".into(),
                    item_id: "item-0001".into(),
                },
                reason: "the server did not answer".into(),
            }],
            kept: entries.len(),
            dropped: vec![Dropped {
                origin: Origin::File {
                    path: "statements/october.txt".into(),
                },
                line: Some(30),
                reason: "the amount is not on the cited line".into(),
            }],
            maybe_same: vec![[entries[0].clone(), entries[1].clone()]],
        },
    };
    (entries, summary)
}

#[test]
fn every_type_survives_serde() {
    for kind in KINDS {
        round(&kind);
    }
    assert_eq!(round(&Kind::BillDue), r#""billDue""#);
    for category in [
        Category::Housing,
        Category::Utilities,
        Category::Food,
        Category::Transport,
        Category::Insurance,
        Category::Health,
        Category::Subscriptions,
        Category::Income,
        Category::Other,
    ] {
        round(&category);
    }
    for cadence in [
        Cadence::Weekly,
        Cadence::Monthly,
        Cadence::Quarterly,
        Cadence::Yearly,
    ] {
        round(&cadence);
    }

    let usd: Currency = "USD".parse().unwrap();
    assert_eq!(round(&usd), r#""USD""#);
    assert!(serde_json::from_str::<Currency>(r#""XYZ""#).is_err());
    assert!(serde_json::from_str::<Currency>(r#""usd""#).is_err());
    assert_eq!(
        round(&money(185_000, "USD")),
        r#"{"minor":185000,"currency":"USD"}"#
    );

    assert_eq!(
        round(&Origin::File {
            path: "statements/october.txt".into()
        }),
        r#"{"kind":"file","path":"statements/october.txt"}"#
    );
    assert_eq!(
        round(&Origin::Mail {
            file: "mail/inbox.mbox".into(),
            message_id: "<a1@example.invalid>".into(),
        }),
        r#"{"kind":"mail","file":"mail/inbox.mbox","messageId":"<a1@example.invalid>"}"#
    );
    assert_eq!(
        round(&Origin::Connection {
            server_id: "drive".into(),
            item_id: "item-0001".into(),
        }),
        r#"{"kind":"connection","serverId":"drive","itemId":"item-0001"}"#
    );

    let (entries, summary) = month();
    let id = &entries[0].id;
    assert_eq!(round(id), format!(r#""{}""#, id.as_str()));
    round(&entries[0].source);
    for entry in &entries {
        round(entry);
    }
    let json = round(&entries[1]);
    assert!(json.contains(r#""kind":"billDue""#), "{json}");
    assert!(json.contains(r#""due":"2026-11-14""#), "{json}");
    assert!(json.contains(r#""page":1"#), "{json}");
    round(&summary.income);
    round(&summary.subscriptions[0]);
    round(&summary.bills[0]);
    round(&summary.price_changes[0]);
    round(&summary.renewals[0]);
    round(&summary.coverage.failed[0]);
    round(&summary.coverage.dropped[0]);
    round(&summary.coverage);
    let json = round(&summary);
    for key in [
        r#""month":"2026-10-01""#,
        r#""asOf":"2026-10-31""#,
        r#""spent":{"housing":{"amounts""#,
        r#""priceChanges":["#,
        r#""lastSeen":"2026-10-05""#,
        r#""cadence":"monthly""#,
    ] {
        assert!(json.contains(key), "{key} in {json}");
    }
}

#[test]
fn a_closure_is_an_extractor() {
    fn run(e: &dyn Extract) -> Vec<Result<String, String>> {
        e.extract("Read the line.", &["a".into(), "b".into()])
    }
    let scripted = |system: &str, prompts: &[String]| -> Vec<Result<String, String>> {
        let reply = |p: &String| match p.as_str() {
            "a" => Ok(format!("{system} {p}")),
            _ => Err("the reply was cut at its token limit".into()),
        };
        prompts.iter().map(reply).collect()
    };
    assert_eq!(
        run(&scripted),
        vec![
            Ok("Read the line. a".into()),
            Err("the reply was cut at its token limit".into())
        ]
    );
}
