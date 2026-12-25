//! Sums of money as a line of a document writes them: whether a line shows the sum a worker
//! copied from it, and what stands beside a number that makes it another sum, or none.

use std::iter;

use super::{CURRENCIES, Currency, Money};

/// Currencies the ledger does not read, as a line writes them beside a sum: ISO 4217 codes and
/// the abbreviations of the countries' own. A number beside one is no sum of the document's one
/// currency.
// ponytail: those most often met on a card statement abroad; add one when a statement's sum in it
// is kept in another currency
const OTHERS: [&str; 41] = [
    "AED", "ARS", "BGN", "BHD", "CLP", "COP", "EGP", "HUF", "IDR", "ILS", "ISK", "KES", "KWD",
    "MAD", "MYR", "NGN", "PEN", "PHP", "PKR", "QAR", "RON", "RSD", "RUB", "SAR", "THB", "TRY",
    "TWD", "UAH", "VND", "ZAR", "Kč", "kr", "zł", "Rs", "Fr", "Ft", "lei", "TL", "RM", "Rp", "S/",
];

/// Whether `c` is a currency sign (Unicode's class Sc, as far as statements use it).
pub(super) fn is_sign(c: char) -> bool {
    matches!(c, '$' | '¢'..='¥' | '฿' | '៛' | '\u{20a0}'..='\u{20cf}' | '﷼' | '＄' | '￡' | '￥' | '￦')
}

/// Whether `word` is a currency's code or abbreviation, one the ledger reads or not.
fn is_code(word: &str) -> bool {
    OTHERS.contains(&word) || CURRENCIES.iter().any(|(code, _)| *code == word)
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

/// Characters around a number in which `writes` looks for its currency, a minus and blanks.
const AROUND: usize = 16;

/// Whether `line` writes `amount`, and with a minus, which the worker wrote as `written`: some
/// run of digits and
/// separators on the line, with a currency mark and blanks around it (no letter or digit just
/// outside), reads with `Money::parse` as a sum in `amount`'s currency and of its size, and has
/// `written`'s digits in their order, so "$1850.00" is on "$1,850.00" and "$12.5" is not on
/// "$12.50". A minus on either side is the kind's business, not the digits'. When `bare`, the
/// one currency the document names, is `amount`'s, a run with no mark is read in it if it writes
/// the currency's minor digits, as a statement's rows do ("1,850.00"), so an account or reference
/// number is never taken for a sum. None when it does not, and when the number may be part of a
/// longer one (`beside_a_number`).
pub(super) fn writes(
    line: &str,
    written: &str,
    amount: Money,
    bare: Option<Currency>,
) -> Option<bool> {
    let digits = |s: &str| s.chars().filter(char::is_ascii_digit).collect::<String>();
    let want = digits(written);
    let number = |c: char| c.is_ascii_digit() || c == ',' || c == '.';
    // A character boundary at a letter or digit cuts a word or a number: no span starts or ends
    // there.
    let word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    let mut at = 0;
    while let Some(start) = line[at..]
        .find(|c: char| c.is_ascii_digit())
        .map(|s| at + s)
    {
        let end = (line[start..].find(|c: char| !number(c))).map_or(line.len(), |e| start + e);
        let end = start + line[start..end].trim_end_matches([',', '.']).len();
        at = end.max(start + 1);
        if digits(&line[start..end]) != want || beside_a_number(line, start, end) {
            continue;
        }
        let befores: Vec<usize> = iter::once(start)
            .chain(line[..start].char_indices().rev().map(|(i, _)| i))
            .take(AROUND + 1)
            .filter(|&s| !word(line[..s].chars().next_back()))
            .collect();
        let afters: Vec<usize> = iter::once(end)
            .chain(line[end..].char_indices().skip(1).map(|(i, _)| end + i))
            .chain(iter::once(line.len()))
            .take(AROUND + 1)
            .filter(|&e| !word(line[e..].chars().next()))
            .collect();
        let same = |m: Money| {
            m.currency == amount.currency && m.minor.unsigned_abs() == amount.minor.unsigned_abs()
        };
        // Whether the line writes it, and with a minus: a refund's.
        let found = (befores.iter())
            .flat_map(|&s| afters.iter().map(move |&e| (s, e)))
            .filter_map(|(s, e)| Money::parse(&line[s..e]).ok().filter(|m| same(*m)))
            .map(|m| m.minor < 0)
            .max();
        let run = &line[start..end];
        let cents = amount.currency.minor_digits() as usize;
        let alone = !word(line[..start].chars().next_back()) && !word(line[end..].chars().next());
        let unmarked = bare == Some(amount.currency)
            && alone
            && cents > 0
            && run
                .rfind([',', '.'])
                .is_some_and(|at| run.len() - at - 1 == cents)
            && Money::parse(&format!("{run} {}", amount.currency)).is_ok_and(same);
        if found.is_some() {
            return found;
        }
        if unmarked {
            return Some(line[..start].trim_end().ends_with('-'));
        }
    }
    None
}

#[cfg(test)]
mod tests;
