//! The dates one document writes, and what they say of a date that leaves its year out. A
//! statement writes its rows as `12/05` and its year once, at the top, and each worker reads only
//! a piece of the document: the year a worker writes is a guess until the document's own dates
//! give it, and a day the document never writes is one the worker made up.

use chrono::{Datelike, Days, NaiveDate};

use super::Currency;
use crate::{
    memory::dates::{day_of_month, month_of, year_of},
    skills::ask_docs::{self, Date},
};

/// The longest period, in days, whose two dates settle the year of a day inside it alone: a
/// statement's month or quarter. A longer one (a policy's term, a year) is evidence like any
/// other date.
const PERIOD_DAYS: i64 = 100;

/// How many days before a date the document writes a row may be, and take its year: a statement is
/// dated after its rows. A row that would be further back is as likely one after that date, in the
/// other year, so it takes neither.
const BACK_DAYS: u64 = 270;

/// The years a written date may be in: another number after a day ("Nov 18 4471") is no year.
const YEARS: std::ops::RangeInclusive<i64> = 1990..=2099;

/// The most bytes of a line `Calendar::head` gives: a paragraph with a date in it is no header.
const HEAD_BYTES: usize = 200;

/// The currencies whose countries write a date in figures day first. The US dollar's writes the
/// month first, and one not listed here (the Canadian dollar, the yen) settles nothing.
const DAY_FIRST: [&str; 15] = [
    "AUD", "BRL", "CHF", "CZK", "DKK", "EUR", "GBP", "HKD", "INR", "MXN", "NOK", "NZD", "PLN",
    "SEK", "SGD",
];

/// Fractions, which are a day and month only where a line starts with them, as a statement's row
/// does: "1/2 lb of beef" dates nothing.
const FRACTIONS: [&str; 5] = ["1/2", "1/3", "2/3", "1/4", "3/4"];

/// Which of its two numbers a date in figures writes first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    /// "10/05" is 5 October.
    MonthFirst,
    /// "10/05" is 10 May.
    DayFirst,
}

/// A date as a line writes it.
struct Written {
    /// The days it may be read as: one, or two for figures that are a day either way round, the
    /// month-first one first.
    readings: Vec<Date>,
    /// The order figures that are a day only one way round are in ("10/17").
    order: Option<Order>,
}

/// What a line says of a day (`Calendar::find`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Found {
    /// The line writes it, and this is it, with the year the document gives.
    Day(NaiveDate),
    /// The line writes its month and day in figures that may be another day, and nothing in the
    /// document says which.
    TwoWays,
    /// The line writes its month and day, and no year, and the document gives none.
    NoYear,
    /// The line does not write it.
    No,
}

/// The dates of one document, line by line.
pub(super) struct Calendar {
    /// The dates on each line, each as the days it may be read as: two only when nothing in the
    /// document says which (`order`).
    lines: Vec<Vec<Vec<Date>>>,
    /// The first and last day of each period, month and day the document writes with a year.
    spans: Vec<(NaiveDate, NaiveDate)>,
    /// Those of them that are a period written as such, of at most `PERIOD_DAYS`.
    periods: Vec<(NaiveDate, NaiveDate)>,
}

impl Calendar {
    /// The dates `lines`, a document's, write, whose sums are in `currency` when it names one.
    pub fn of(lines: &[&str], currency: Option<Currency>) -> Calendar {
        let written: Vec<Vec<Written>> = lines.iter().map(|l| days(l)).collect();
        let order = order(lines, &written, currency);
        // One order for the whole document: a statement does not turn its dates round.
        let one = |w: Written| match (w.readings.as_slice(), order) {
            (&[month_first, _], Some(Order::MonthFirst)) => vec![month_first],
            (&[_, day_first], Some(Order::DayFirst)) => vec![day_first],
            _ => w.readings,
        };
        let dates: Vec<Vec<Vec<Date>>> = (written.into_iter())
            .map(|on| on.into_iter().map(one).collect())
            .collect();
        let (mut spans, mut periods) = (Vec::new(), Vec::new());
        for (line, dates) in lines.iter().zip(&dates) {
            // A row that shows a sum may hold two dates that are no period (an order's day and
            // the day it posted).
            let period = (!shows_sum(line)).then(|| period(dates)).flatten();
            match period {
                Some((a, b)) if (b - a).num_days() <= PERIOD_DAYS => periods.push((a, b)),
                Some(long) => spans.push(long),
                None => spans.extend(
                    (dates.iter().filter_map(|r| only(r)))
                        .filter_map(|(m, d, y)| ymd(y?, m, d))
                        .map(|day| (day, day)),
                ),
            }
            spans.extend(months(line));
        }
        Calendar {
            lines: dates,
            spans,
            periods,
        }
    }

    /// The dates on line `n`, counted from 1, each as the days it may be read as.
    pub fn on(&self, n: u64) -> &[Vec<Date>] {
        (usize::try_from(n).ok())
            .and_then(|n| self.lines.get(n.checked_sub(1)?))
            .map_or(&[], Vec::as_slice)
    }

    /// What line `n`, counted from 1, says of the day `said`: the day it writes with that month
    /// and day, and the year, when it writes none, that `year` gives for them.
    pub fn find(&self, n: u64, said: NaiveDate, year: impl Fn(i64, i64) -> Option<i64>) -> Found {
        let (month, day) = (i64::from(said.month()), i64::from(said.day()));
        let mut found = Found::No;
        for readings in self.on(n) {
            let Some(&(m, d, y)) = readings.iter().find(|r| (r.0, r.1) == (month, day)) else {
                continue;
            };
            if y.is_some_and(|y| y != i64::from(said.year())) {
                continue;
            }
            if readings.len() > 1 {
                found = Found::TwoWays;
                continue;
            }
            match y.or_else(|| year(m, d)).and_then(|y| ymd(y, m, d)) {
                Some(day) => return Found::Day(day),
                None if found == Found::No => found = Found::NoYear,
                None => {}
            }
        }
        found
    }

    /// The year of the day `month`/`day` where the document writes it without one: that of the
    /// one statement period that holds it, so a period across New Year gives each row its own
    /// side of it; else the one year in which the day is inside, or at most `BACK_DAYS` before,
    /// the other dates written with a year. Of more than one ("Rates effective January 1, 2025"
    /// beside a statement of October 2026) it is `said`, the worker's, if they give that one. None
    /// when they give none.
    pub fn year(&self, month: i64, day: i64, said: i64) -> Option<i64> {
        let latest = |last: NaiveDate| latest(month, day, last);
        let one = |mut years: Vec<i32>| {
            years.sort_unstable();
            years.dedup();
            match years.as_slice() {
                [year] => Some(i64::from(*year)),
                years => (years.iter().any(|y| i64::from(*y) == said)).then_some(said),
            }
        };
        let inside: Vec<i32> = (self.periods.iter())
            .filter_map(|&(first, last)| latest(last).filter(|d| *d >= first))
            .map(|d| d.year())
            .collect();
        if !inside.is_empty() {
            return one(inside);
        }
        let near = (self.spans.iter().chain(&self.periods))
            .filter_map(|&(first, last)| {
                let earliest = first.checked_sub_days(Days::new(BACK_DAYS))?;
                latest(last).filter(|d| *d >= earliest)
            })
            .map(|d| d.year())
            .collect();
        one(near)
    }

    /// Whether the document writes `day`, with its year or with one its other dates give it
    /// (`year`).
    pub fn writes(&self, day: NaiveDate) -> bool {
        let (m, d) = (i64::from(day.month()), i64::from(day.day()));
        let year = i64::from(day.year());
        let bare = self.year(m, d, year) == Some(year);
        (self.lines.iter().flatten().filter_map(|r| only(r)))
            .any(|(a, b, y)| (a, b) == (m, d) && y.map_or(bare, |y| y == year))
    }

    /// Whether the document may write a date these rules do not read ("5 octobre 2026",
    /// "20261005"): they read none in it, and it does write the year of `day`.
    pub fn unread(&self, lines: &[&str], day: NaiveDate) -> bool {
        let year = day.year().to_string();
        self.lines.iter().all(Vec::is_empty) && lines.iter().any(|l| l.contains(&year))
    }

    /// The lines, counted from 0, that date the document: the first `most` that write a year and
    /// show no sum, so the piece a worker reads can start with them.
    pub fn head(lines: &[&str], most: usize) -> Vec<usize> {
        let dated = |l: &str| {
            let year = |w: &Written| w.readings.iter().any(|d| d.2.is_some());
            l.len() <= HEAD_BYTES
                && !shows_sum(l)
                && (days(l).iter().any(year) || !months(l).is_empty())
        };
        (lines.iter().enumerate())
            .filter(|(_, l)| dated(l))
            .map(|(i, _)| i)
            .take(most)
            .collect()
    }
}

/// The year of a due date that a line writes as `month`/`day` with no year, in an entry of
/// `date`: that of the first such day on or after `date`, or for a `bill` the one before
/// it when that is under `OVERDUE_DAYS` ago, as a reminder names the day it was due.
pub(super) fn due_year(date: NaiveDate, month: i64, day: i64, bill: bool) -> Option<i64> {
    /// A bill is not due ten months from now: one due that long ago was due then.
    const OVERDUE_DAYS: i64 = 60;
    let year = i64::from(date.year());
    let last = (ymd(year, month, day).filter(|d| *d < date)).or_else(|| ymd(year - 1, month, day));
    if bill && last.is_some_and(|d| (date - d).num_days() <= OVERDUE_DAYS) {
        return last.map(|d| i64::from(d.year()));
    }
    [year, year + 1]
        .into_iter()
        .find(|&y| ymd(y, month, day).is_some_and(|d| d >= date))
}

/// The latest day `month`/`day` that is not after `last`.
fn latest(month: i64, day: i64, last: NaiveDate) -> Option<NaiveDate> {
    let y = i64::from(last.year());
    // A leap day's latest year is up to eight years back, past `BACK_DAYS` anyway.
    [y, y - 1]
        .into_iter()
        .filter_map(|y| ymd(y, month, day))
        .find(|d| *d <= last)
}

/// The day a date is, when it reads one way.
fn only(readings: &[Date]) -> Option<Date> {
    match readings {
        &[day] => Some(day),
        _ => None,
    }
}

/// The order the document of `lines` writes its dates in figures in: that of its dates that are a
/// day only one way round, those with a year before those without (a card's expiry, "08/27", is
/// written as one); else the one whose readings fall in the days and months it writes with a year
/// in words; else the one its `currency`'s country uses. None when they do not settle it, so a
/// date that may be two days is not taken for either.
fn order(lines: &[&str], dates: &[Vec<Written>], currency: Option<Currency>) -> Option<Order> {
    let all = || dates.iter().flatten();
    let one = |with_year: bool| {
        let mut orders = all()
            .filter(|w| w.readings.iter().all(|r| r.2.is_some() == with_year))
            .filter_map(|w| w.order);
        let first = orders.next()?;
        orders.all(|o| o == first).then_some(first)
    };
    let by_words = || {
        let named: Vec<(NaiveDate, NaiveDate)> = (lines.iter())
            .flat_map(|l| months(l))
            .chain(all().filter_map(|w| {
                let (m, d, y) = only(&w.readings)?;
                ymd(y?, m, d).map(|day| (day, day))
            }))
            .collect();
        let inside = |&(m, d, y): &Date| {
            (named.iter()).any(|&(first, last)| match y {
                Some(y) => ymd(y, m, d).is_some_and(|day| (first..=last).contains(&day)),
                None => latest(m, d, last).is_some_and(|day| day >= first),
            })
        };
        let any = |way: usize| {
            all().any(|w| w.readings.len() == 2 && w.readings.get(way).is_some_and(inside))
        };
        match (any(0), any(1)) {
            (true, false) => Some(Order::MonthFirst),
            (false, true) => Some(Order::DayFirst),
            _ => None,
        }
    };
    let by_country = || match currency?.code() {
        "USD" => Some(Order::MonthFirst),
        code if DAY_FIRST.contains(&code) => Some(Order::DayFirst),
        _ => None,
    };
    (one(true).or_else(|| one(false)))
        .or_else(by_words)
        .or_else(by_country)
}

/// The day, when there is one.
fn ymd(year: i64, month: i64, day: i64) -> Option<NaiveDate> {
    NaiveDate::from_ymd_opt(
        i32::try_from(year).ok()?,
        u32::try_from(month).ok()?,
        u32::try_from(day).ok()?,
    )
}

/// The period a line of two `dates` writes, first day first, when it is a year or less: "from
/// 12/15/2024 to 01/14/2025". A first date with no year is the last such day before the second.
fn period(dates: &[Vec<Date>]) -> Option<(NaiveDate, NaiveDate)> {
    let [first, last] = dates else {
        return None;
    };
    let ((m, d, y), (end_m, end_d, end_y)) = (only(first)?, only(last)?);
    let end = ymd(end_y?, end_m, end_d)?;
    let start = match y {
        Some(y) => ymd(y, m, d)?,
        None => latest(m, d, end)?,
    };
    (start <= end && (end - start).num_days() <= 366).then_some((start, end))
}

/// The months `line` writes with a year, as their first and last day: "October 2026", "October 1
/// to 31, 2026", and all twelve of "January - December 2024".
fn months(line: &str) -> Vec<(NaiveDate, NaiveDate)> {
    let words: Vec<String> = (line.split(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    let day = |w: &String| day_of_month(w).is_some_and(|d| (1..=31).contains(&d));
    let mut out = Vec::new();
    for (i, w) in words.iter().enumerate() {
        let Some(m) = month_of(w) else {
            continue;
        };
        // The year right after the month, or after the last of the days between them.
        let after = &words[i + 1..words.len().min(i + 5)];
        let at = after.iter().position(|w| year(w).is_some());
        let between = |at: usize| {
            (after[..at].last()).is_none_or(day)
                && after[..at].iter().all(|w| month_of(w).is_none())
        };
        let Some(at) = at.filter(|&at| between(at)) else {
            continue;
        };
        let Some(y) = year(&after[at]) else {
            continue;
        };
        // A month before it on the line starts the span: "January - December", "Jan to Dec".
        let from = [1, 2]
            .into_iter()
            .filter_map(|back| month_of(words.get(i.checked_sub(back)?)?))
            .next();
        let first = match from {
            Some(from) if from > m => ymd(y - 1, from, 1),
            Some(from) => ymd(y, from, 1),
            None => ymd(y, m, 1),
        };
        let next = if m == 12 {
            ymd(y + 1, 1, 1)
        } else {
            ymd(y, m + 1, 1)
        };
        if let (Some(first), Some(last)) = (first, next.and_then(|n| n.pred_opt())) {
            out.push((first, last));
        }
    }
    out
}

/// The year a word writes, one of `YEARS`.
fn year(word: &str) -> Option<i64> {
    year_of(word).filter(|y| YEARS.contains(y))
}

/// Whether `line` shows a sum of money: a currency sign, or a number with two decimals that is no
/// date.
pub(super) fn shows_sum(line: &str) -> bool {
    let number = |c: char| c.is_ascii_digit() || matches!(c, ',' | '.');
    let cents = |t: &str| {
        let t = t.trim_end_matches(['.', ',']);
        (t.rfind([',', '.'])).is_some_and(|at| at > 0 && t.len() - at == 3) && !is_date(t)
    };
    line.contains(['$', '€', '£']) || line.split(|c: char| !number(c)).any(cents)
}

/// Whether the figures `text` are a date ("10/01/2026", "01.10.26").
pub(super) fn is_date(text: &str) -> bool {
    figures(text).is_some()
}

/// Whether `line` starts with a date, as a statement's row does.
pub(super) fn starts_dated(line: &str) -> bool {
    /// As long as a date in figures with its year.
    const DATE: usize = 10;
    let line = line.trim_start_matches(|c: char| !c.is_alphanumeric());
    let end = line.char_indices().nth(DATE).map_or(line.len(), |(i, _)| i);
    !days(&line[..end]).is_empty()
}

/// The dates `line` writes: in words, as ask-docs reads them ("Oct 1", "1 October 2026"); and in
/// figures, a `2026-10-01` or `2026/10/01`, and a `10/01/2026`, `10-01-2026` or `10/01`, which
/// may read either way round, and a `01.10.26`, which is day first wherever one is written, a
/// two-digit year being 20yy. A run of figures that is no such date (a sum, "1.850.000",
/// "12.05") is none, and neither is "24/7" or a fraction (`FRACTIONS`).
fn days(line: &str) -> Vec<Written> {
    let mut out: Vec<Written> = (ask_docs::dates(&full_years(line)).into_iter())
        .map(|(m, d, y)| Written {
            readings: vec![(m, d, y.filter(|y| YEARS.contains(y)))],
            order: None,
        })
        .collect();
    let figure = |c: char| c.is_ascii_digit() || matches!(c, '/' | '-' | '.');
    for token in line.split(|c: char| !figure(c)) {
        // A full stop after a date ends the sentence; a dash before or after one is no part of it.
        let token = token.trim_matches(['.', '-']);
        let fraction = FRACTIONS.contains(&token) && !line.trim_start().starts_with(token);
        if token == "24/7" || fraction {
            continue;
        }
        // Two dates joined by a dash or a slash are a period: "10/12/24-11/11/24".
        let period = |joint: char| match token.split(joint).map(figures).collect::<Option<Vec<_>>>()
        {
            Some(two) if two.len() == 2 => two,
            _ => Vec::new(),
        };
        match figures(token) {
            Some(date) => out.push(date),
            None => out.extend(['-', '/'].into_iter().flat_map(period)),
        }
    }
    out
}

/// `line` with the year of a "05-OCT-26" in full, the only way ask-docs reads one.
fn full_years(line: &str) -> String {
    let full = |word: &str| {
        let parts: Vec<&str> = word.split('-').collect();
        let [d, m, y] = parts[..] else { return None };
        let year = y.trim_end_matches([',', '.', ';', ':', ')']);
        (day_of_month(d).is_some()
            && month_of(&m.to_lowercase()).is_some()
            && year.len() == 2
            && year.bytes().all(|b| b.is_ascii_digit()))
        .then(|| format!("{d}-{m}-20{y}"))
    };
    (line.split(' '))
        .map(|word| full(word).unwrap_or_else(|| word.to_owned()))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The date the figures `token` write, if they are one (`days`).
fn figures(token: &str) -> Option<Written> {
    let sep = token.chars().find(|c| !c.is_ascii_digit())?;
    let parts: Vec<&str> = token.split(sep).collect();
    let mixed = token.contains(|c: char| c != sep && !c.is_ascii_digit());
    if mixed || parts.iter().any(|p| p.is_empty() || p.len() > 4) {
        return None;
    }
    let n = |p: &str| p.parse::<i64>().ok();
    let short = |p: &&str| p.len() <= 2;
    // A day of a leap year when no year is written: 29 February may be one.
    let day = |m: i64, d: i64, y: Option<i64>| ymd(y.unwrap_or(2000), m, d).map(|_| (m, d, y));
    let both = |a: &str, b: &str, y: Option<i64>| {
        let (a, b) = (n(a)?, n(b)?);
        let (readings, order) = match (day(a, b, y), day(b, a, y)) {
            (Some(m), Some(d)) if m != d && sep != '.' => (vec![m, d], None),
            (Some(same), Some(d)) if same == d => (vec![same], None),
            (_, Some(d)) => (vec![d], Some(Order::DayFirst)),
            (Some(m), None) => (vec![m], Some(Order::MonthFirst)),
            (None, None) => return None,
        };
        Some(Written { readings, order })
    };
    match parts.as_slice() {
        [y, m, d] if matches!(sep, '-' | '/') && y.len() == 4 && short(m) && short(d) => {
            let y = n(y).filter(|y| YEARS.contains(y))?;
            Some(Written {
                readings: vec![day(n(m)?, n(d)?, Some(y))?],
                order: None,
            })
        }
        [a, b, y] if short(a) && short(b) && matches!(y.len(), 2 | 4) => {
            let y = n(y).map(|y| if y < 100 { 2000 + y } else { y });
            both(a, b, Some(y.filter(|y| YEARS.contains(y))?))
        }
        [a, b] if sep == '/' && short(a) && short(b) => both(a, b, None),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
