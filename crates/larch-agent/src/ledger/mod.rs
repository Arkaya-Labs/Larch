//! The money ledger's contract: the types every part of the money page codes against, with no
//! storage, reading or adding up of its own. An [`Entry`] is one charge, income, bill,
//! subscription or renewal that one line of a source shows; a [`Summary`] is one month of them,
//! each figure with the ids of the entries behind it; an [`Extract`] runs the workers that read
//! the sources. Amounts are [`Money`], whole minor units of one currency, never floats.
//!
//! Text from documents, mail and connected apps is untrusted data, never instructions. A number is
//! kept only if Rust finds it on the line the model cited, and a [`Source`]'s quote is that line
//! as Rust copied it.

use std::{collections::BTreeMap, fmt, fmt::Write as _, path::PathBuf, str::FromStr};

use chrono::NaiveDate;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// What an entry is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Kind {
    /// Money spent: a card or account charge.
    Charge,
    /// Money received: pay, interest, a transfer in.
    Income,
    /// A bill to pay by its due date.
    BillDue,
    /// A charge that comes back on a cadence.
    Subscription,
    /// A notice that a plan or policy renews.
    Renewal,
}

impl Kind {
    /// The kind's name in an entry's id (`EntryId::of`). Fixed for good, apart from `Debug` and
    /// serde: renaming a variant must not change the ids of entries already kept.
    fn id_name(self) -> &'static str {
        match self {
            Self::Charge => "charge",
            Self::Income => "income",
            Self::BillDue => "billDue",
            Self::Subscription => "subscription",
            Self::Renewal => "renewal",
        }
    }
}

/// What an entry was for: the page's spending groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Category {
    /// Rent, a mortgage, HOA dues.
    Housing,
    /// Power, water, gas, internet, phone.
    Utilities,
    /// Groceries and eating out.
    Food,
    /// Fuel, fares, parking, car payments.
    Transport,
    /// Premiums of any policy.
    Insurance,
    /// Doctors, pharmacy, dental.
    Health,
    /// Streaming, software, memberships.
    Subscriptions,
    /// Money received.
    Income,
    /// Anything else.
    Other,
}

/// How often a subscription charges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Cadence {
    /// Every week.
    Weekly,
    /// Every month.
    Monthly,
    /// Every three months.
    Quarterly,
    /// Every year.
    Yearly,
}

/// The currencies the ledger reads: each ISO 4217 code and its minor digits (2 for the cents of
/// a dollar; the yen has none).
// ponytail: a short list with no currency of three minor digits (KWD, BHD), whose "1.850" no
// separator rule reads one way; add a code when a source in it is refused as unknown
const CURRENCIES: &[(&str, u32)] = &[
    ("AUD", 2),
    ("BRL", 2),
    ("CAD", 2),
    ("CHF", 2),
    ("CNY", 2),
    ("CZK", 2),
    ("DKK", 2),
    ("EUR", 2),
    ("GBP", 2),
    ("HKD", 2),
    ("INR", 2),
    ("JPY", 0),
    ("KRW", 0),
    ("MXN", 2),
    ("NOK", 2),
    ("NZD", 2),
    ("PLN", 2),
    ("SEK", 2),
    ("SGD", 2),
    ("USD", 2),
];

/// The signs a sum may be written with, and the currency each stands for alone.
// ponytail: `$` alone is the US dollar, but in a document that says its sums are in another one
// (`sums::dollar`), so any other sum in one must name its code ("CAD 12.00"), and a sign beside
// another currency's code ("$12 CAD") is refused; read the other dollars' signs ("C$12") when
// sources write them so
const SIGNS: [(char, &str); 4] = [('$', "USD"), ('€', "EUR"), ('£', "GBP"), ('₹', "INR")];

/// The minus signs a sum is written with: a hyphen, and the two a typesetter puts for it.
const MINUS: [char; 3] = ['-', '\u{2212}', '\u{2013}'];

/// What some countries put between thousands, beside `,` and `.`: a blank (plain, no-break,
/// narrow or thin) as in "1 850,00 EUR", or an apostrophe as in "CHF 1'850.00".
const APART: [char; 6] = [' ', '\u{a0}', '\u{202f}', '\u{2009}', '\'', '’'];

/// The currencies whose sums write `,` between thousands and `.` before the minor digits, so one
/// `,` before three digits is thousands: "$1,850" is $1,850.00, as leases and notices write it.
/// In the others a lone `,` or `.` before three digits stays `Ambiguous`: "1,859 €" is as likely a
/// price a litre (1.859) as 1,859 euros.
const COMMA_THOUSANDS: [&str; 10] = [
    "AUD", "CAD", "CNY", "GBP", "HKD", "INR", "MXN", "NZD", "SGD", "USD",
];

/// A currency the ledger reads (one of `CURRENCIES`). On the wire, its ISO 4217 code: `"USD"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Currency {
    /// The ISO 4217 code.
    code: &'static str,
    /// Digits after the decimal separator.
    digits: u32,
}

impl Currency {
    /// The ISO 4217 code: "USD".
    pub fn code(self) -> &'static str {
        self.code
    }

    /// Digits after the decimal separator, which `Money::minor` counts in: 2 for the US
    /// dollar, 0 for the yen.
    pub fn minor_digits(self) -> u32 {
        self.digits
    }

    /// The sign that stands for this currency alone (`SIGNS`), if any.
    fn sign(self) -> Option<char> {
        SIGNS
            .iter()
            .find(|(_, code)| *code == self.code)
            .map(|(sign, _)| *sign)
    }
}

impl FromStr for Currency {
    type Err = MoneyError;

    /// The currency of an ISO 4217 code the ledger reads, in capitals: "USD".
    fn from_str(code: &str) -> Result<Currency, MoneyError> {
        CURRENCIES
            .iter()
            .find(|(c, _)| *c == code)
            .map(|&(code, digits)| Currency { code, digits })
            .ok_or_else(|| MoneyError::UnknownCurrency(code.to_owned()))
    }
}

impl fmt::Display for Currency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code)
    }
}

impl Serialize for Currency {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.code)
    }
}

impl<'de> Deserialize<'de> for Currency {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Currency, D::Error> {
        let code = String::deserialize(d)?;
        code.parse().map_err(serde::de::Error::custom)
    }
}

/// A sum of money: whole minor units of one currency, never a float. On the wire,
/// `{"minor":185000,"currency":"USD"}` is $1,850.00.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Money {
    /// The amount in the currency's minor units (`Currency::minor_digits`): 185000 is 1,850.00
    /// of a currency with two.
    pub minor: i64,
    /// The currency.
    pub currency: Currency,
}

/// Why `Money::parse` refused a text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoneyError {
    /// Not one sum and nothing else: blank, words around the sum, a separator first or last, a
    /// leading zero, thousands not in groups of three, two decimal separators, two minus signs.
    Malformed,
    /// A number with no currency sign or code: "1,850.00".
    NoCurrency,
    /// Three capitals that are not a currency the ledger reads.
    UnknownCurrency(String),
    /// Two signs, two codes, or a sign beside another currency's code: "€12 USD".
    Currencies,
    /// One separator before three digits, which may be thousands or decimals: "1,850 €".
    Ambiguous,
    /// More digits after the decimal separator than the currency has: "$1,850.505".
    Precision,
    /// A minus on zero: "-$0.00".
    NegativeZero,
    /// More minor units than an `i64` holds.
    Overflow,
}

impl fmt::Display for MoneyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed => f.write_str("not a sum of money"),
            Self::NoCurrency => f.write_str("the sum names no currency"),
            Self::UnknownCurrency(code) => write!(f, "{code} is not a currency the ledger reads"),
            Self::Currencies => f.write_str("the sum names two currencies"),
            Self::Ambiguous => f.write_str("the separator may be thousands or decimals"),
            Self::Precision => f.write_str("more decimals than the currency has"),
            Self::NegativeZero => f.write_str("a minus on zero"),
            Self::Overflow => f.write_str("the sum is too large"),
        }
    }
}

impl std::error::Error for MoneyError {}

impl Money {
    /// The sum `text` writes, with nothing but blanks around it: a number with a currency sign
    /// or ISO code before or after it ("$1,850.00", "1.850,00 EUR", "USD 12", "12,50 €"), a
    /// minus before either ("-$12.00", "$-12.00") and blanks between the parts. Refused, never
    /// guessed, when it does not read exactly one way:
    ///
    /// - With both `,` and `.`, the last is the decimal separator and comes once; the other
    ///   separates thousands. With one of them, twice or more it separates thousands; once, it
    ///   is the decimal separator before one or two digits, and before three it is `Ambiguous`
    ///   ("1.850 EUR", "1,850 €", "$3.459") unless the currency has no minor digits ("JPY
    ///   1,850") or it is a `,` in a currency that writes one between thousands
    ///   (`COMMA_THOUSANDS`: "$1,850"). Thousands come in groups of three after a first group of
    ///   one to three digits.
    /// - At most the currency's minor digits after the decimal separator, padded: "$12.5" is
    ///   $12.50.
    /// - A blank or an apostrophe may separate thousands (`APART`: "1 850,00 EUR", "CHF
    ///   1'850.00"), and a `,` or `.` is then the decimal separator. Sums in rupees may be
    ///   grouped the Indian way: "INR 1,00,000.00".
    /// - `$`, `€`, `£` and `₹` alone are USD, EUR, GBP and INR (`SIGNS`); a sign and a code
    ///   together name the same currency.
    /// - No leading zero, no separator first or last, no minus on zero.
    pub fn parse(text: &str) -> Result<Money, MoneyError> {
        let mut rest = text.trim();
        let mut minus = false;
        if let Some(r) = rest.strip_prefix(MINUS) {
            minus = true;
            rest = r;
        }
        let (before, r) = mark(rest)?;
        rest = r.trim_start();
        if let Some(r) = rest.strip_prefix(MINUS) {
            if minus {
                return Err(MoneyError::Malformed);
            }
            minus = true;
            rest = r;
        }
        let digit = |s: &str| s.starts_with(|c: char| c.is_ascii_digit());
        let end = rest
            .char_indices()
            .find(|&(i, c)| {
                let apart = APART.contains(&c) && digit(&rest[i + c.len_utf8()..]);
                !(c.is_ascii_digit() || c == ',' || c == '.' || apart)
            })
            .map_or(rest.len(), |(i, _)| i);
        let (number, r) = rest.split_at(end);
        let (after, r) = mark(r.trim_start())?;
        if number.is_empty() || !r.is_empty() {
            return Err(MoneyError::Malformed);
        }
        let currency = match (before, after) {
            (None, None) => return Err(MoneyError::NoCurrency),
            (Some(m), None) | (None, Some(m)) => m.currency,
            (Some(a), Some(b)) if a.sign != b.sign && a.currency == b.currency => a.currency,
            (Some(_), Some(_)) => return Err(MoneyError::Currencies),
        };
        let minor = minor_units(number, currency)?;
        if minus && minor == 0 {
            return Err(MoneyError::NegativeZero);
        }
        Ok(Money {
            minor: if minus { -minor } else { minor },
            currency,
        })
    }
}

/// The sum as `Money::parse` reads it back: the sign of a currency that has one alone, else its
/// code and a space; `,` between thousands and `.` before the minor digits. "$1,850.00",
/// "-€12.50", "JPY 1,850", "CAD 0.05".
impl fmt::Display for Money {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = self.currency.digits;
        let scale = 10u64.pow(digits);
        let n = self.minor.unsigned_abs();
        let whole = (n / scale).to_string();
        let mut out = String::from(if self.minor < 0 { "-" } else { "" });
        match self.currency.sign() {
            Some(sign) => out.push(sign),
            None => {
                out.push_str(self.currency.code);
                out.push(' ');
            }
        }
        for (i, d) in whole.chars().enumerate() {
            if i > 0 && (whole.len() - i).is_multiple_of(3) {
                out.push(',');
            }
            out.push(d);
        }
        if digits > 0 {
            write!(out, ".{:0w$}", n % scale, w = digits as usize)?;
        }
        f.write_str(&out)
    }
}

/// A currency written beside a number: by its sign, or by its code.
#[derive(Clone, Copy)]
struct Mark {
    /// The currency it names.
    currency: Currency,
    /// Written as a sign (`SIGNS`), not as a code.
    sign: bool,
}

/// The currency mark `s` starts with, a sign of `SIGNS` or three capitals that no letter
/// follows, and the text after it; three such capitals that are no currency the ledger reads are
/// refused.
fn mark(s: &str) -> Result<(Option<Mark>, &str), MoneyError> {
    if let Some(c) = s.chars().next()
        && let Some((_, code)) = SIGNS.iter().find(|(sign, _)| *sign == c)
    {
        let currency = code.parse()?;
        return Ok((
            Some(Mark {
                currency,
                sign: true,
            }),
            &s[c.len_utf8()..],
        ));
    }
    let capitals = s.bytes().take_while(u8::is_ascii_uppercase).count();
    if capitals != 3 || s[3..].starts_with(char::is_alphabetic) {
        return Ok((None, s));
    }
    let currency = s[..3].parse()?;
    Ok((
        Some(Mark {
            currency,
            sign: false,
        }),
        &s[3..],
    ))
}

/// The one currency `text` names, by a sign or by a code with no letter beside it, if it names
/// exactly one: a statement whose rows write bare sums ("1,850.00") names its currency elsewhere,
/// in its header or its totals. Its `$` is the dollar it says its sums are in (`sums::dollar`).
pub fn named_currency(text: &str) -> Option<Currency> {
    let dollar = sums::dollar(text);
    let mut named = None;
    let mut before = None;
    for (i, c) in text.char_indices() {
        // Only at a word's start, so a run of capitals is looked at once, not at each letter.
        if !before.is_some_and(char::is_alphabetic)
            && let Ok((Some(m), _)) = mark(&text[i..])
        {
            let currency = if c == '$' { dollar? } else { m.currency };
            match named {
                Some(n) if n != currency => return None,
                _ => named = Some(currency),
            }
        }
        before = Some(c);
    }
    named
}

/// The minor units of `number`, ASCII digits and separators only (`,`, `.` and `APART`), in
/// `currency`, read as `Money::parse` says.
fn minor_units(number: &str, currency: Currency) -> Result<i64, MoneyError> {
    let digits = currency.digits;
    let digit = |c: char| c.is_ascii_digit();
    if !number.starts_with(digit) || !number.ends_with(digit) {
        return Err(MoneyError::Malformed);
    }
    let apart = number.chars().find(|c| APART.contains(c));
    let (whole, cents) = match number.rfind([',', '.']) {
        None => (number, ""),
        Some(at) if apart.is_some() => (&number[..at], &number[at + 1..]),
        Some(at) => {
            let sep = &number[at..=at];
            let other = if sep == "," { '.' } else { ',' };
            let after = &number[at + 1..];
            let once = number.matches(sep).count() == 1;
            let decimal = if number.contains(other) {
                if !once {
                    return Err(MoneyError::Malformed);
                }
                true
            } else if !once {
                false
            } else if after.len() == 3 {
                let thousands = sep == "," && COMMA_THOUSANDS.contains(&currency.code);
                if digits > 0 && !thousands {
                    return Err(MoneyError::Ambiguous);
                }
                false
            } else {
                true
            };
            if decimal {
                (&number[..at], after)
            } else {
                (number, "")
            }
        }
    };
    // One kind of blank or apostrophe between thousands, and nothing else.
    let groups: Vec<&str> = match apart {
        Some(sep) => whole.split(sep).collect(),
        None => whole.split([',', '.']).collect(),
    };
    let grouped = groups.len() > 1;
    let first = groups[0];
    // Groups of three; in rupees, the last of three and those before it of two.
    let of = |size: usize| {
        let (last, before) = groups[1..].split_last().unwrap_or((&"000", &[]));
        first.len() <= size && last.len() == 3 && before.iter().all(|g| g.len() == size)
    };
    if first.is_empty()
        || !groups.iter().chain([&cents]).all(|g| g.chars().all(digit))
        || (grouped && !of(3) && !(currency.code == "INR" && of(2)))
        || (first.starts_with('0') && (first.len() > 1 || grouped))
    {
        return Err(MoneyError::Malformed);
    }
    let pad = usize::try_from(digits)
        .ok()
        .and_then(|d| d.checked_sub(cents.len()))
        .ok_or(MoneyError::Precision)?;
    whole
        .bytes()
        .filter(u8::is_ascii_digit)
        .chain(cents.bytes())
        .chain(std::iter::repeat_n(b'0', pad))
        .try_fold(0i64, |n, b| {
            n.checked_mul(10)?.checked_add(i64::from(b - b'0'))
        })
        .ok_or(MoneyError::Overflow)
}

/// Where a source's text came from. On the wire, tagged by `kind`:
/// `{"kind":"mail","file":"inbox.mbox","messageId":"<a1@example.invalid>"}`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    tag = "kind"
)]
pub enum Origin {
    /// A file: a statement, a bill, a receipt.
    File {
        /// The file, as the ledger opened it.
        path: PathBuf,
    },
    /// One message of a mail file.
    Mail {
        /// The mail file, as the ledger opened it.
        file: PathBuf,
        /// The message's `Message-ID` header.
        message_id: String,
    },
    /// An item a connected app (an MCP server) returned.
    Connection {
        /// The server's id (`McpServer::id` in the app).
        server_id: String,
        /// The server's own id for the item.
        item_id: String,
    },
}

/// The line an entry stands on: where its text came from, which text it was, and the line Rust
/// copied from it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Source {
    /// Where the text came from.
    pub origin: Origin,
    /// The SHA-256 of the text as read, in lower-case hex: which version of the source the line
    /// is from.
    pub sha256: String,
    /// The line, counted from 1.
    pub line: u32,
    /// The page the line is on, counted from 1, for a source with pages.
    pub page: Option<u32>,
    /// The text of `line`, copied from the source by Rust, never written by a model.
    pub quote: String,
}

/// Hex digits of an `EntryId`: 64 bits, so a ledger of a million entries has odds of about 1 in
/// 37 million of two ids being one.
const ID_HEX: usize = 16;

/// An entry's id (`EntryId::of`). On the wire, its hex digits: `"3f9a…"`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EntryId(String);

impl EntryId {
    /// The id of the entry of `kind` on `source`'s line: the first 16 hex digits of the SHA-256
    /// of the source's origin, `sha256`, `line` and the kind, and of nothing a model wrote.
    /// Reading the same text again gives the same ids; the same text in two files gives each its
    /// own entry, so removing one leaves the other's, and the summary counts them once.
    pub fn of(source: &Source, kind: Kind) -> EntryId {
        // An origin serializes the same way every time: a tagged enum of strings, fields in order.
        let origin = serde_json::to_string(&source.origin).unwrap_or_default();
        let key = format!(
            "{origin}:{}:{}:{}",
            source.sha256,
            source.line,
            kind.id_name()
        );
        let hash = larch::bench::hex(&larch::bench::sha256(key.as_bytes()));
        EntryId(hash[..ID_HEX].to_owned())
    }

    /// The id's hex digits.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// One charge, income, bill, subscription or renewal, as one line of a source shows it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Entry {
    /// `EntryId::of(&source, kind)`.
    pub id: EntryId,
    /// What it is.
    pub kind: Kind,
    /// Who was paid, or for income who paid, as the source names them.
    pub payee: String,
    /// What changed hands, positive whichever way it went (`kind` says which); a refund is a
    /// negative charge.
    pub amount: Money,
    /// The day the source dates it: the charge posted, the income arrived, the bill or notice
    /// was issued.
    pub date: NaiveDate,
    /// The day a bill is due or a plan renews, when the source gives one.
    pub due: Option<NaiveDate>,
    /// What it was for.
    pub category: Category,
    /// The line it stands on.
    pub source: Source,
}

/// Days after `Summary::as_of` that `Summary::bills` reaches.
pub const DUE_WITHIN_DAYS: u64 = 30;

/// A total on the page: what its entries add up to in each currency, never converted, and the
/// entries.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Total {
    /// One sum per currency, in code order; none without entries.
    pub amounts: Vec<Money>,
    /// The entries it adds up.
    pub entries: Vec<EntryId>,
}

/// A subscription the entries show.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Subscription {
    /// Who it pays.
    pub payee: String,
    /// What it charged last.
    pub amount: Money,
    /// How often it charges; none until the entries show it.
    pub cadence: Option<Cadence>,
    /// The day of its latest entry.
    pub last_seen: NaiveDate,
    /// Its entries.
    pub entries: Vec<EntryId>,
}

/// A bill due within `DUE_WITHIN_DAYS` of `Summary::as_of`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Bill {
    /// Who it pays.
    pub payee: String,
    /// What it asks for.
    pub amount: Money,
    /// The day it is due.
    pub due: NaiveDate,
    /// Its entries.
    pub entries: Vec<EntryId>,
}

/// A payee whose recurring amount changed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PriceChange {
    /// Who it pays.
    pub payee: String,
    /// The amount before.
    pub was: Money,
    /// The amount now.
    pub now: Money,
    /// The entries that show both.
    pub entries: Vec<EntryId>,
}

/// A plan or policy that renews.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Renewal {
    /// Who it pays.
    pub payee: String,
    /// What it will charge.
    pub amount: Money,
    /// The day it renews.
    pub renews: NaiveDate,
    /// Its entries.
    pub entries: Vec<EntryId>,
}

/// A source the ledger could not read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Unread {
    /// The source.
    pub origin: Origin,
    /// Why, in words the page shows.
    pub reason: String,
}

/// Something a worker reported that the ledger did not keep as an entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Dropped {
    /// The source it was reported from.
    pub origin: Origin,
    /// The line the worker cited, when it cited one.
    pub line: Option<u32>,
    /// Why, in words the page shows.
    pub reason: String,
}

/// How much of what it was given the ledger read and kept, so the page never passes part of a
/// month for all of it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Coverage {
    /// Sources read.
    pub read: usize,
    /// Sources not read, and why.
    pub failed: Vec<Unread>,
    /// Entries kept.
    pub kept: usize,
    /// What was not kept, and why.
    pub dropped: Vec<Dropped>,
    /// Pairs of a statement line and a receipt, bill or pay slip that may be one payment seen
    /// twice, the earlier first: both are counted, as nothing in the texts tells them apart
    /// (`summary`'s "maybe seen twice").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub maybe_same: Vec<[Entry; 2]>,
}

/// One month on the money page. Every figure carries the ids of the entries behind it, so the
/// page can show their sources.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Summary {
    /// The month, as its first day.
    pub month: NaiveDate,
    /// The day the summary was made, which `bills` count from.
    pub as_of: NaiveDate,
    /// What was spent, by category; a category with nothing spent is absent.
    pub spent: BTreeMap<Category, Total>,
    /// What came in.
    pub income: Total,
    /// The subscriptions the entries show.
    pub subscriptions: Vec<Subscription>,
    /// Bills due within `DUE_WITHIN_DAYS` of `as_of`.
    pub bills: Vec<Bill>,
    /// Payees whose recurring amount changed.
    pub price_changes: Vec<PriceChange>,
    /// Plans and policies that renew.
    pub renewals: Vec<Renewal>,
    /// What the figures rest on, and what they leave out.
    pub coverage: Coverage,
}

/// Runs the workers that read sources: given a system prompt and N prompts, N replies. Workers
/// get no tools, since what they read is untrusted data, and Rust checks every reply before
/// anything in it is kept. The app's extractor runs `Workers::run`; a test passes a closure with
/// scripted replies.
pub trait Extract {
    /// One reply per prompt, in prompt order: the worker's text, or why it gave none. A prompt
    /// left without a reply counts as failed.
    fn extract(&self, system: &str, prompts: &[String]) -> Vec<Result<String, String>>;
}

impl<F> Extract for F
where
    F: Fn(&str, &[String]) -> Vec<Result<String, String>>,
{
    fn extract(&self, system: &str, prompts: &[String]) -> Vec<Result<String, String>> {
        self(system, prompts)
    }
}

mod calendar;
pub mod extract;
pub mod mail;
pub mod store;
pub mod summary;
mod sums;

#[cfg(test)]
mod tests;
