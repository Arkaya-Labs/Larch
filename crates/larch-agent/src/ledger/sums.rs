//! Sums of money as a line of a document writes them: whether a line shows the sum a worker
//! copied from it, and what stands beside a number that makes it another sum, or none.

use std::cmp::Ordering;

use super::{
    APART, COMMA_THOUSANDS, CURRENCIES, Currency, MINUS, Money, SIGNS,
    calendar::{Calendar, is_date, starts_dated},
};
use crate::memory::dates::month_of;

/// Currencies the ledger does not read, as a line writes them beside a sum: ISO 4217 codes and
/// the abbreviations of the countries' own. A number beside one is no sum of the document's one
/// currency.
// ponytail: those most often met on a card statement abroad; add one when a statement's sum in it
// is kept in another currency
const OTHERS: [&str; 36] = [
    "AED", "ARS", "BGN", "BHD", "CLP", "COP", "EGP", "HUF", "IDR", "ILS", "ISK", "KES", "KWD",
    "MAD", "MYR", "NGN", "PEN", "PHP", "PKR", "QAR", "RON", "RSD", "RUB", "SAR", "THB", "TRY",
    "TWD", "UAH", "VND", "ZAR", "Ft", "lei", "TL", "RM", "Rp", "S/",
];

/// The signs and abbreviations of currencies the ledger reads that `Money::parse` does not, and
/// the codes each may stand for: beside a number they say it may be a sum in one of them, and is
/// none in any other.
const LOCAL: [(&str, &[&str]); 9] = [
    ("Kč", &["CZK"]),
    ("kr", &["DKK", "NOK", "SEK"]),
    ("zł", &["PLN"]),
    ("Rs", &["INR"]),
    ("Fr", &["CHF"]),
    ("¥", &["CNY", "JPY"]),
    ("￥", &["CNY", "JPY"]),
    ("₩", &["KRW"]),
    ("￦", &["KRW"]),
];

/// The letters before a `$` that say whose dollar it is.
const DOLLARS: [(&str, &str); 11] = [
    ("US", "USD"),
    ("C", "CAD"),
    ("CA", "CAD"),
    ("A", "AUD"),
    ("AU", "AUD"),
    ("NZ", "NZD"),
    ("HK", "HKD"),
    ("S", "SGD"),
    ("SG", "SGD"),
    ("MX", "MXN"),
    ("R", "BRL"),
];

/// Whether `c` is a currency sign (Unicode's class Sc, as far as statements use it).
pub(super) fn is_sign(c: char) -> bool {
    matches!(c, '$' | '¢'..='¥' | '฿' | '៛' | '\u{20a0}'..='\u{20cf}' | '﷼' | '＄' | '￡' | '￥' | '￦')
}

/// Whether `word` is a currency's code or abbreviation, one the ledger reads or not.
fn is_code(word: &str) -> bool {
    OTHERS.contains(&word)
        || LOCAL.iter().any(|(local, _)| *local == word)
        || CURRENCIES.iter().any(|(code, _)| *code == word)
}

/// Whether a currency's sign or code ends `before` or starts `after`, blanks aside.
pub(super) fn currency_beside(before: &str, after: &str) -> bool {
    let (before, after) = (before.trim_end(), after.trim_start());
    let letter = |c: char| !c.is_alphabetic();
    before.ends_with(is_sign)
        || after.starts_with(is_sign)
        || before.rsplit(letter).next().is_some_and(is_code)
        || after.split(letter).next().is_some_and(is_code)
}

/// Whether the number at `start..end` of `line` may be one half of a price whose cents stand
/// apart, as a page sets small raised cents with no point ("$49 99"): a whole number one blank
/// before two digits, or two digits one blank after a whole number.
fn beside_a_number(line: &str, start: usize, end: usize) -> bool {
    let number = |c: char| c.is_ascii_digit() || c == ',' || c == '.';
    let whole = |run: &str| {
        !run.is_empty() && !(run.rfind([',', '.'])).is_some_and(|at| run.len() - at != 4)
    };
    // "10/05", "10:30" and "5-6" after a blank are no cents.
    let joined = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || "/:-".contains(c));
    let run = &line[start..end];
    let after = line[end..].strip_prefix(' ').map(|rest| {
        let digits = rest.len() - rest.trim_start_matches(number).len();
        rest.split_at(digits)
    });
    let before = line[..start].strip_suffix(' ').map(|rest| {
        let digits = rest.trim_end_matches(number).len();
        let (rest, number) = rest.split_at(digits);
        (rest, number)
    });
    let two = |run: &str| run.len() == 2 && run.bytes().all(|b| b.is_ascii_digit());
    let cents_after = after.is_some_and(|(cents, rest)| two(cents) && !joined(rest.chars().next()));
    let whole_before =
        before.is_some_and(|(rest, number)| whole(number) && !joined(rest.chars().next_back()));
    whole(run) && cents_after || two(run) && whole_before
}

/// The dollar that `text`'s `$` stands for: the one it says its sums are in ("all sums in CAD",
/// "Currency: AUD", "amounts are in Canadian dollars", "Total (CAD): $145.00"), or the US dollar
/// when it says nothing. None when it says so of two, or of none and writes the code of another at
/// some sum with a `$` ("HOTEL TORONTO $145.00 CAD"), as its other `$` may be either. What it says
/// of foreign or converted amounts is not about its own.
pub(super) fn dollar(text: &str) -> Option<Currency> {
    /// The dollars that `$` alone may stand for, and what their countries' are called.
    const NAMES: [(&str, &str); 8] = [
        ("USD", "us"),
        ("USD", "american"),
        ("CAD", "canadian"),
        ("AUD", "australian"),
        ("NZD", "zealand"),
        ("HKD", "kong"),
        ("SGD", "singapore"),
        ("MXN", "mexican"),
    ];
    /// Words whose own currency the next word is.
    const LABELS: [&str; 10] = [
        "currency", "amount", "amounts", "total", "totals", "subtotal", "due", "paid", "price",
        "balance",
    ];
    /// Words of a line that says what the document's sums are in.
    const SUMS: [&str; 10] = [
        "amounts", "sums", "balances", "totals", "prices", "values", "figures", "montants",
        "soldes", "account",
    ];
    const FOREIGN: [&str; 8] = [
        "foreign",
        "original",
        "transaction",
        "transactions",
        "local",
        "exchange",
        "rate",
        "converted",
    ];
    let mut said: Vec<&str> = Vec::new();
    let mut beside_sums: Vec<&str> = Vec::new();
    let words = |text: &str| -> Vec<String> {
        (text.split(|c: char| !c.is_alphanumeric() && c != '.'))
            .map(|w| w.replace('.', ""))
            .filter(|w| !w.is_empty())
            .collect()
    };
    let is = |word: Option<&String>, any: &[&str]| {
        word.is_some_and(|w| any.contains(&w.to_lowercase().as_str()))
    };
    // Whether the words up to a sum or a code end with a label of the document's own sums.
    let labelled = |before: &[String]| {
        let (label, rest) = before
            .split_last()
            .map_or((None, before), |(l, r)| (Some(l), r));
        is(label, &LABELS) && !is(rest.last(), &FOREIGN)
    };
    let names_one = |line: &&str| {
        NAMES.iter().any(|(code, _)| line.contains(code)) || line.to_lowercase().contains("dollar")
    };
    for line in text.lines().filter(names_one) {
        if way(line).is_some() {
            for (start, end) in runs(line, false) {
                let names = beside(line, start, end).names;
                let own = |name: Name| names.contains(&(Own::This, name));
                let code = (NAMES.iter().map(|(code, _)| *code)).find(|c| own(Name::Code(c)));
                if let Some(code) = code.filter(|_| own(Name::Sign("", '$'))) {
                    let mut before = words(&line[..start]);
                    before.pop_if(|w| w == code);
                    match labelled(&before) {
                        true => said.push(code),
                        false => beside_sums.push(code),
                    }
                }
            }
            continue;
        }
        let words = words(line);
        let foreign = words.iter().any(|w| is(Some(w), &FOREIGN));
        let of_sums = !foreign && words.iter().any(|w| is(Some(w), &SUMS));
        for (i, word) in words.iter().enumerate() {
            let dollars = is(words.get(i + 1), &["dollar", "dollars"]);
            let named = (NAMES.iter())
                .find(|(code, name)| word == code || dollars && is(Some(word), &[*name]));
            let Some((code, _)) = named else {
                continue;
            };
            // "in New Zealand dollars", "in Hong Kong dollars".
            let two = i > 0 && is(words.get(i - 1), &["new", "hong"]);
            let before = &words[..i - usize::from(two)];
            let account = is(words.get(i + 1 + usize::from(dollars)), &["account"]);
            if labelled(before) || of_sums && (account || is(before.last(), &["in", "en"])) {
                said.push(code);
            }
        }
    }
    let codes = if said.is_empty() { &beside_sums } else { &said };
    let code = codes.first().copied().unwrap_or("USD");
    let settled = codes.iter().all(|c| *c == code) && (!said.is_empty() || code == "USD");
    settled.then(|| code.parse().ok()).flatten()
}

/// Which way a line says a sum went, by what is written at the sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Way {
    /// Nothing says it.
    Plain,
    /// A minus right before or after it, or, in a statement's row, parentheses around it.
    Minus,
    /// A plus right before it.
    Plus,
    /// "CR" after it: a credit.
    Credit,
}

/// What one document means by a minus on a sum (`minus`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Minus {
    /// Money that left, as a bank account's statement writes its payments.
    Spent,
    /// Money back, as a card's statement writes its refunds and credits.
    Back,
    /// Its rows do not say.
    Unclear,
}

/// Words of a row whose sum came in or back: pay, and what a card's statement says of a payment to
/// it ("PAYMENT RECEIVED, THANK YOU").
const CAME_IN: [&str; 14] = [
    "payroll",
    "salary",
    "wages",
    "dividend",
    "dividends",
    "deposit",
    "deposits",
    "refund",
    "refunded",
    "reversal",
    "reversed",
    "chargeback",
    "received",
    "thank",
];
/// Words of a row whose sum left the account.
const LEFT: [&str; 4] = ["withdrawal", "withdrawals", "atm", "debit"];
/// What the header of a bank account's statement says, lower-cased, whatever it says of cards.
const ACCOUNT: [&str; 6] = [
    "checking",
    "chequing",
    "current account",
    "savings",
    "deposits",
    "withdrawals",
];

/// What the document of `lines` means by a minus, from its rows: the lines with a date and a sum,
/// or every line with a sum when none has both. A row whose words say which way its sum went is
/// evidence of what its sign means, and so is a plus. Without any, the sign of most rows is the
/// one of money spent. In a card's statement, whose rows are purchases, that is none when there
/// are more without, and a minus only when five in six rows have it. Elsewhere it is a minus when
/// more than two in three have it, and none when five in six are without, as a freelancer's
/// account may hold more customers' payments than bills.
pub(super) fn minus(lines: &[&str], calendar: &Calendar) -> Minus {
    let says = |line: &str, words: &[&str]| {
        (line.split(|c: char| !c.is_alphanumeric()))
            .any(|w| words.iter().any(|s| w.eq_ignore_ascii_case(s)))
    };
    let mut rows: Vec<(&str, Way, bool)> = Vec::new();
    let (mut card, mut account) = (false, false);
    for (&line, n) in lines.iter().zip(1..) {
        match way(line) {
            // What an account holds went neither way.
            Some(_) if says(line, &["balance"]) => {}
            Some(way) => rows.push((line, way, !calendar.on(n).is_empty())),
            None => {
                card |= says(line, &["card"]);
                let line = line.to_lowercase();
                account |= ACCOUNT.iter().any(|a| line.contains(a));
            }
        }
    }
    let card = card && !account;
    if rows.iter().any(|r| r.2) {
        rows.retain(|r| r.2);
    }
    let came_in = |line: &str| {
        says(line, &CAME_IN)
            || says(line, &["interest"]) && !says(line, &["charge", "charged", "charges"])
            || says(line, &["transfer", "xfer"]) && says(line, &["from"])
    };
    let count = |is: &dyn Fn(&str, Way) -> bool| rows.iter().filter(|r| is(r.0, r.1)).count();
    let plus = count(&|_, w| w == Way::Plus);
    let back = count(&|l, w| w == Way::Minus && came_in(l));
    let out = count(&|l, w| w == Way::Minus && !came_in(l));
    let left = count(&|l, w| w == Way::Minus && !came_in(l) && says(l, &LEFT));
    let plain = count(&|l, w| w == Way::Plain && !came_in(l));
    // A card's statement calls the interest it charges by the word an account's does.
    let plain_in = if card {
        0
    } else {
        count(&|l, w| w == Way::Plain && came_in(l))
    };
    let evidence = left + plus + plain_in;
    // A list of a card's payments may write each with a minus.
    let most = out > 2 * plain
        && if card {
            out >= 5.max(5 * plain)
        } else {
            out > 1
        };
    let few = out > 0 && (card && out < plain || 5 * out <= plain);
    match evidence.cmp(&back) {
        Ordering::Greater if out > 0 && (left + plus > 0 || out > plain) => Minus::Spent,
        Ordering::Equal if most => Minus::Spent,
        Ordering::Equal if back == 0 && few => Minus::Back,
        Ordering::Less if card || out + back <= plain => Minus::Back,
        _ => Minus::Unclear,
    }
}

/// The way of the first sum on `line` (`Way`): of the first number that stands beside a currency,
/// or has two decimals and is no date or rate.
fn way(line: &str) -> Option<Way> {
    runs(line, true).into_iter().find_map(|(start, end)| {
        let beside = beside(line, start, end);
        let named = beside.names.iter().any(|(own, _)| *own == Own::This);
        let cents = has_cents(&line[start..end]) && !line[end..].starts_with('%');
        (named || cents).then_some(beside.way)
    })
}

/// Whether the number `run` has two decimals, and is no date.
fn has_cents(run: &str) -> bool {
    (run.rfind([',', '.'])).is_some_and(|at| at > 0 && run.len() - at == 3) && !is_date(run)
}

/// The numbers on `line`, each as its start and end: digits with `,` and `.` between them, and
/// with a blank or an apostrophe between groups of three ("1 850,00"), so that the end of a sum is
/// never taken for a sum. A plain blank sets groups apart only when the number has a `,` before
/// its decimals or when `spaced`: "Unit 12 850.00" is two numbers in dollars.
fn runs(line: &str, spaced: bool) -> Vec<(usize, usize)> {
    let digit = |c: char| c.is_ascii_digit();
    let run = |from: usize| {
        let rest = &line[from..];
        let end = (rest.find(|c| !is_number(c))).unwrap_or(rest.len());
        from + rest[..end].trim_end_matches([',', '.']).len()
    };
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(start) = line[at..].find(digit).map(|s| at + s) {
        let mut end = run(start);
        // The day or the year of a date, or the minutes of a time, starts no longer number.
        let before = &line[..start];
        let joined =
            (before.strip_suffix(['/', '-', '.', ':'])).is_some_and(|b| b.ends_with(digit));
        let word = before.trim_end().trim_end_matches('.').rsplit(' ').next();
        let after_month = word.is_some_and(|w| month_of(&w.to_lowercase()).is_some());
        let mut apart = None;
        let first = &line[start..end];
        let mut open = first.len() <= 3 && first.chars().all(digit) && !joined && !after_month;
        while open
            && let Some(sep) = line[end..].chars().next().filter(|c| APART.contains(c))
            && apart.is_none_or(|a| a == sep)
        {
            let next = end + sep.len_utf8();
            if !line[next..].starts_with(digit) {
                break;
            }
            let to = run(next);
            let group = &line[next..to];
            let whole = group.find([',', '.']).unwrap_or(group.len());
            if whole != 3 {
                break;
            }
            (end, apart) = (to, Some(sep));
            open = whole == group.len();
        }
        if apart == Some(' ') && !spaced && !line[start..end].contains(',') {
            end = run(start);
        }
        out.push((start, end));
        at = end.max(start + 1);
    }
    out
}

/// Whose a currency beside a number is: that number's, or another's across from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Own {
    /// The number's.
    This,
    /// As likely the other number's: "1,500.00 THB 46.12".
    Either,
    /// The other number's, which is nearer to it.
    Other,
}

/// A currency as a line writes it beside a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Name<'a> {
    /// A sign, and the letters right before it ("C$").
    Sign(&'a str, char),
    /// A code or an abbreviation.
    Code(&'a str),
}

impl Name<'_> {
    /// Whether it may stand for `currency` in a document whose `$` is `dollar`.
    fn is(self, currency: Currency, dollar: Option<Currency>) -> bool {
        let local = |name: &str| {
            (LOCAL.iter()).any(|(n, codes)| *n == name && codes.contains(&currency.code()))
        };
        match self {
            Name::Sign("", '$' | '＄') => dollar == Some(currency),
            Name::Sign(letters, '$') => DOLLARS.contains(&(letters, currency.code())),
            Name::Sign(_, c) => {
                SIGNS.contains(&(c, currency.code())) || local(c.encode_utf8(&mut [0; 4]))
            }
            Name::Code(code) => code == currency.code() || local(code),
        }
    }
}

/// What stands on one side of a number, or on both.
struct Beside<'a> {
    /// The currencies, and whose each is.
    names: Vec<(Own, Name<'a>)>,
    /// Which way it says the sum went.
    way: Way,
    /// Whether a letter or digit right at the number makes it no sum of its own: "Ref4471.00".
    inside: bool,
    /// Whether a parenthesis is right at the sum.
    parenthesis: bool,
    /// The text on past them.
    rest: &'a str,
}

/// Whether `c` is part of a number.
fn is_number(c: char) -> bool {
    c.is_ascii_digit() || c == ',' || c == '.'
}

/// Whether `c` may stand between a sum and its currency: a blank, what parts the cells of a table,
/// or what parts a label from its sum ("Total (CAD): $145.00").
fn between(c: char) -> bool {
    c.is_whitespace() || matches!(c, '"' | ',' | ';' | '|' | '(' | ')' | ':')
}

/// Whether `c` is a letter or a digit.
fn is_word(c: Option<char>) -> bool {
    c.is_some_and(char::is_alphanumeric)
}

/// Whose a currency is that stands `here` from a number and `there` from what is across from it:
/// `across` is none when that is no sum, else whether that sum has a sign of its own.
fn own(here: &str, there: &str, across: Option<bool>) -> Own {
    // A tab is as wide as a column's gap.
    let wide = |gap: &str| -> usize { gap.chars().map(|c| if c == '\t' { 4 } else { 1 }).sum() };
    match (across, wide(here).cmp(&wide(there))) {
        (None, _) | (_, Ordering::Less) | (Some(true), Ordering::Equal) => Own::This,
        (Some(false), Ordering::Equal) => Own::Either,
        (_, Ordering::Greater) => Own::Other,
    }
}

/// The minus or plus that `text`, which goes up to a sum, ends with, and the text before it. A dash
/// after a word or a number is a hyphen or a range, and one a blank before the sum parts it from
/// the words before.
fn sign_before(text: &str) -> Option<(Way, &str)> {
    let last = text.chars().next_back()?;
    let way = match last {
        '+' => Way::Plus,
        c if MINUS.contains(&c) => Way::Minus,
        _ => return None,
    };
    let rest = &text[..text.len() - last.len_utf8()];
    let ends = name_before(rest).is_some() || !is_word(rest.chars().next_back());
    ends.then_some((way, rest))
}

/// The text after the minus that ends a sum, `text` being what follows it: "42.00-", and not
/// "42.00-50.00".
fn minus_after(text: &str) -> Option<&str> {
    let rest = text.strip_prefix(MINUS)?;
    (rest.chars().next().is_none_or(|c| between(c) || c == ')')).then_some(rest)
}

/// What `text`, which goes up to a number, says beside it: up to two currencies, a sign and a
/// code, and a minus, a plus or a parenthesis.
fn before(text: &str) -> Beside<'_> {
    let (way, rest) = sign_before(text).unwrap_or((Way::Plain, text));
    let mut side = Beside {
        names: Vec::new(),
        way,
        inside: is_word(rest.chars().next_back()),
        parenthesis: false,
        rest,
    };
    side.open('(');
    for _ in 0..2 {
        let near = side.rest.trim_end_matches(between);
        // "Rs. 1,500.00".
        let Some((name, on)) = name_before(near.strip_suffix('.').unwrap_or(near)) else {
            break;
        };
        let here = &side.rest[near.len()..];
        side.inside &= !here.is_empty();
        let far = on.trim_end_matches(between);
        let left = far.trim_end_matches(is_number);
        let sum = has_cents(&far[left.len()..]);
        let own = own(here, &on[far.len()..], sum.then(|| left.ends_with(is_sign)));
        side.names.push((own, name));
        if own != Own::This {
            break;
        }
        side.rest = on;
        side.open('(');
    }
    if side.way == Way::Plain {
        (side.way, side.rest) = sign_before(side.rest).unwrap_or((Way::Plain, side.rest));
    }
    side
}

/// What `text`, which starts after a number, says beside it: a minus or a parenthesis, up to two
/// currencies, and whether it is a credit.
fn after(text: &str) -> Beside<'_> {
    let minus = minus_after(text);
    let rest = minus.unwrap_or(text);
    let mut side = Beside {
        names: Vec::new(),
        way: minus.map_or(Way::Plain, |_| Way::Minus),
        inside: is_word(rest.chars().next()),
        parenthesis: false,
        rest,
    };
    side.open(')');
    for _ in 0..2 {
        let near = side.rest.trim_start_matches(between);
        let Some((name, on)) = name_after(near) else {
            break;
        };
        let here = &side.rest[..side.rest.len() - near.len()];
        side.inside &= !here.is_empty();
        let far = on.trim_start_matches(between);
        let sum = far.trim_start_matches(|c: char| MINUS.contains(&c) || c == '+');
        let sign = name_after(sum).filter(|(name, _)| matches!(name, Name::Sign(..)));
        let sum = sign.map_or(sum, |(_, sum)| sum.trim_start_matches(between));
        let run = &sum[..sum.len() - sum.trim_start_matches(is_number).len()];
        let sum = has_cents(run.trim_end_matches([',', '.']));
        let there = &on[..on.len() - far.len()];
        let own = own(here, there, sum.then_some(sign.is_some()));
        side.names.push((own, name));
        if own != Own::This {
            break;
        }
        side.rest = on;
        side.open(')');
    }
    if let Some(rest) = minus_after(side.rest) {
        (side.way, side.rest) = (Way::Minus, rest);
    }
    let code = (side.rest.trim_start().split(|c: char| !c.is_alphanumeric())).next();
    if code.is_some_and(|w| w.eq_ignore_ascii_case("cr")) {
        (side.way, side.inside) = (Way::Credit, false);
    }
    side
}

impl Beside<'_> {
    /// Takes `parenthesis` when it is next.
    fn open(&mut self, parenthesis: char) {
        let next = match parenthesis {
            '(' => self.rest.strip_suffix(parenthesis),
            _ => self.rest.strip_prefix(parenthesis),
        };
        if let Some(rest) = next {
            (self.parenthesis, self.rest) = (true, rest);
        }
    }
}

/// What stands beside the number at `start..end` of `line`, on both sides.
fn beside(line: &str, start: usize, end: usize) -> Beside<'_> {
    let (mut left, right) = (before(&line[..start]), after(&line[end..]));
    // In a statement's row, or alone on their line as a table's cell is, parentheses are an
    // accountant's minus; in a sentence they are not.
    let alone = || left.rest.trim().is_empty() && right.rest.trim().is_empty();
    let accounts = left.parenthesis && right.parenthesis && (starts_dated(line) || alone());
    left.way = match (left.way, right.way) {
        (_, Way::Credit) => Way::Credit,
        (Way::Plain, Way::Plain) if accounts => Way::Minus,
        (Way::Plain, way) => way,
        (way, _) => way,
    };
    left.names.extend(right.names);
    left.inside |= right.inside;
    left
}

/// The currency `text` ends with, and the text before it.
fn name_before(text: &str) -> Option<(Name<'_>, &str)> {
    let last = text.chars().next_back()?;
    if is_sign(last) {
        let rest = &text[..text.len() - last.len_utf8()];
        let letters = letters_before(rest);
        return Some((
            Name::Sign(letters, last),
            &rest[..rest.len() - letters.len()],
        ));
    }
    let start = (text.char_indices().rev())
        .find(|(_, c)| !c.is_alphabetic())
        .map_or(0, |(i, c)| i + c.len_utf8());
    is_code(&text[start..]).then(|| (Name::Code(&text[start..]), &text[..start]))
}

/// The currency `text` starts with, and the text after it.
fn name_after(text: &str) -> Option<(Name<'_>, &str)> {
    let end = (text.find(|c: char| !c.is_alphabetic())).unwrap_or(text.len());
    let (letters, rest) = text.split_at(end);
    match rest.chars().next().filter(|c| is_sign(*c)) {
        Some(c) if letters_before(letters) == letters => {
            Some((Name::Sign(letters, c), &rest[c.len_utf8()..]))
        }
        _ => is_code(letters).then_some((Name::Code(letters), rest)),
    }
}

/// The capitals at the end of `text` that may say whose dollar the `$` after them is: one to
/// three with no letter before them. "TOTAL$12" names none.
fn letters_before(text: &str) -> &str {
    let start = text.trim_end_matches(char::is_alphabetic).len();
    let letters = &text[start..];
    match letters.len() <= 3 && letters.bytes().all(|b| b.is_ascii_uppercase()) {
        true => letters,
        false => "",
    }
}

/// Which way `line` says `amount` went (`Way`), which the worker wrote as `written`, if the line
/// writes that sum: some number on it (`runs`) reads as a sum of `amount`'s size in its currency
/// and has `written`'s digits in their order, so "$1850.00" is on "$1,850.00" and "$12.5" is not
/// on "$12.50". A currency beside the number must be `amount`'s, a `$` being the document's
/// `dollar`; a number beside none must have the currency's decimals, and `amount`'s must be
/// `bare`, the one currency the document names, as a statement's rows write "1,850.00": an
/// account or reference number is never taken for a sum. None when the line does not write it,
/// and when the number may be part of a longer one (`beside_a_number`).
pub(super) fn writes(
    line: &str,
    written: &str,
    amount: Money,
    bare: Option<Currency>,
    dollar: Option<Currency>,
) -> Option<Way> {
    let digits = |s: &str| s.chars().filter(char::is_ascii_digit).collect::<String>();
    let want = digits(written);
    let currency = amount.currency;
    let spaced = !COMMA_THOUSANDS.contains(&currency.code());
    let sum = |start: usize, end: usize| {
        let run = &line[start..end];
        let beside = beside(line, start, end);
        // A `$` beside a dollar's code is that dollar: "$145.00 CAD".
        let coded = beside
            .names
            .contains(&(Own::This, Name::Code(currency.code())))
            && DOLLARS.iter().any(|(_, code)| *code == currency.code());
        let dollar = if coded { Some(currency) } else { dollar };
        let whose = |own: Own| {
            let mut names = (beside.names.iter()).filter(|n| n.0 == own).peekable();
            (names.peek().is_some()).then(|| names.all(|(_, name)| name.is(currency, dollar)))
        };
        let cents = currency.minor_digits() as usize;
        let decimals = || (run.rfind([',', '.'])).is_some_and(|at| run.len() - at - 1 == cents);
        let named = (whose(Own::This).or_else(|| whose(Own::Either)))
            .unwrap_or_else(|| bare == Some(currency) && cents > 0 && decimals());
        let same = |m: Money| m.minor == amount.minor.abs();
        (named && !beside.inside && Money::parse(&format!("{run} {currency}")).is_ok_and(same))
            .then_some(beside.way)
    };
    (runs(line, spaced).into_iter())
        .filter(|&(start, end)| {
            digits(&line[start..end]) == want && !beside_a_number(line, start, end)
        })
        .find_map(|(start, end)| sum(start, end))
}

#[cfg(test)]
mod tests;
