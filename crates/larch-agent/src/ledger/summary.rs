//! A month of the money page from the ledger's entries: `summarize`, arithmetic only, with no
//! model, no file and no clock (the caller says what day it is). The rules, as the page and the
//! docs describe them:
//!
//! - **One text read twice.** Entries of the same line of the same text (two copies of one
//!   file) are one, counted once, whatever kind each copy was read as.
//! - **One account's days in two statements.** Lines of two texts that each gave several entries
//!   (a month's statement, and an export of the last 90 days) are one, counted once, when they are
//!   of one class (spending: a charge or a subscription; income; a bill due; a renewal), name the
//!   same payee (`same_payee`: by `payee_key`, letters and digits, case aside, one name being the
//!   other or the other with words after it, as a bank line's "Tallowbrook Analytics" and the pay
//!   slip's "TALLOWBROOK ANALYTICS INC.") and have the same amount and date, and the two texts are
//!   of one account (`Lines::one_account`): most lines of the days both cover agree so. Two such
//!   lines of one text are two payments.
//! - **One charge seen twice.** Two entries are one, counted once, when one comes from a statement
//!   and the other from a text that gave one entry (a receipt, a bill, a pay slip), they are
//!   alike in the same way, and each is the other's only such match (lines counted once count as
//!   one). Two receipts of one shop on one day for one sum are two payments. A group is dated,
//!   categorized and named by its first entry (the statement's line, for one seen twice), and
//!   every figure it is in carries the ids of all its entries.
//! - **Maybe seen twice.** What matches but for that is counted apart, and the month of either
//!   lists the pair (`Coverage::maybe_same`), as nothing in the texts tells one payment seen twice
//!   from two: lines of two statements not known to be of one account; a statement line and a
//!   single-sum text at most `SAME_WITHIN_DAYS` days apart, or that match more than one other, when
//!   neither was counted as one with another; and two single-sum texts of one day that no
//!   statement line matches (an order's confirmation and its receipt).
//! - **Money moved** between two of the user's accounts is neither spent nor received: a sum
//!   that leaves in one statement and arrives in another within `MOVED_WITHIN_DAYS` days (`moves`),
//!   as the payment of a card does. The month of either lists both lines, with why
//!   (`Coverage::dropped`); where chance may explain it as well, both count and the pair is listed
//!   as maybe seen twice.
//! - **Spent** is the month's spending groups (dated from its first day to its last) by
//!   category, and **income** its income groups. A refund, a negative charge, lowers its sum.
//! - **Currencies** are never added together: a figure has one sum per currency. A group that
//!   would take a sum past what an `i64` holds is left out of the figure and listed in
//!   `Coverage::dropped`.
//! - **Subscriptions.** A payee's spending groups with a positive amount are a subscription when
//!   in at least `RECURRING_IN` of the last `RECURRING_MONTHS` months (the month and the ones
//!   before it) the payee has exactly one group, and two of those, in the same currency, are
//!   within `TOLERANCE_PERCENT` of the larger, and the latest is no regular bill
//!   (`BILL_CATEGORIES`: rent, utilities and insurance, which `bills` lists); its cadence is then
//!   monthly. They are one too when any of their entries is of kind `Subscription`; its cadence
//!   is then that of the shortest gap between two of the plan's groups (`cadence`), or none. The
//!   plan's groups are those within the tolerance of one that made it a subscription, and with
//!   no entry of that kind a month's only one: what else the payee sold is no part of it. A row
//!   has the latest of them's payee, amount and date, and the ids of those in the
//!   `SUBSCRIPTION_MONTHS` months that end with the month's end; a yearly plan's charge before
//!   its latest may be up to `YEARLY_MONTHS` back. A plan is listed until a month passes in which
//!   it was due and did not charge (`still_on`).
//! - **Price changes.** A subscription whose latest group's amount differs at all from the
//!   plan's one before it in the same currency: was, now, and the ids of both groups.
//! - **Bills** due from `today` to `DUE_WITHIN_DAYS` days after it, both days included, soonest
//!   first: bill groups at the earliest due date their entries give. Groups of several texts that
//!   ask for one sum of one payee on one day are one bill (`asked`). A bill without a due date,
//!   overdue, or paid since it was issued (`unpaid`) is not listed.
//! - **Renewals** from `today` to `RENEWALS_WITHIN_DAYS` days after it, the same way, paid or not.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap, HashSet},
    path::Path,
};

use chrono::{Datelike, Days, Months, NaiveDate};

use super::{
    Bill, Cadence, Category, Coverage, Currency, DUE_WITHIN_DAYS, Dropped, Entry, EntryId, Kind,
    Money, Origin, PriceChange, Renewal, Subscription, Summary, Total,
};

/// Days apart a statement line and a receipt that match may be dated and be listed as maybe one
/// charge: a statement may post a day or two after the receipt.
pub const SAME_WITHIN_DAYS: u64 = 2;

/// Different sums that lines two statements share must have, at the least, for the two to be of
/// one account.
const ACCOUNT_SUMS: usize = 2;

/// Days apart a sum may leave one account and arrive in another: a weekend and the two working
/// days a bank takes.
const MOVED_WITHIN_DAYS: u64 = 4;

/// Days after today that `Summary::renewals` reaches.
pub const RENEWALS_WITHIN_DAYS: u64 = 60;

/// Months, ending with the summarized one, that the charge rule for subscriptions looks at.
pub const RECURRING_MONTHS: u32 = 3;

/// Of `RECURRING_MONTHS`, the months with one like charge that make a subscription.
pub const RECURRING_IN: usize = 2;

/// How far, in percent of the larger, two charges of a subscription may be apart: a tax or a
/// rounding, not a different purchase.
pub const TOLERANCE_PERCENT: i128 = 5;

/// Months, ending with the summarized one, whose charges a subscription row covers.
pub const SUBSCRIPTION_MONTHS: u32 = 12;

/// Months, ending with the summarized one, that a yearly plan's charge before its latest is
/// looked for in: two charges a year apart are never both in `SUBSCRIPTION_MONTHS`, and the
/// latest is in them for a year.
const YEARLY_MONTHS: u32 = 2 * SUBSCRIPTION_MONTHS + 1;

/// Why a group was left out of a figure whose sum it would take past an `i64`.
pub const TOO_LARGE: &str = "left out of a total, which it would take past what the ledger counts";

/// What an entry's money does, for counting a charge seen twice once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Class {
    /// A charge or a subscription: money spent.
    Spending,
    /// Money received.
    Income,
    /// A bill to pay.
    Bill,
    /// A plan or policy renewing.
    Renewal,
}

/// The class of an entry of `kind`.
fn class(kind: Kind) -> Class {
    match kind {
        Kind::Charge | Kind::Subscription => Class::Spending,
        Kind::Income => Class::Income,
        Kind::BillDue => Class::Bill,
        Kind::Renewal => Class::Renewal,
    }
}

/// Entries counted as one: one charge as each source that shows it, the first the earliest.
#[derive(Debug)]
struct Group<'a> {
    /// The entries: those of the statement lines that show it, copies of one line by date, and
    /// after them those of the one text matched with it (`groups`).
    members: Vec<&'a Entry>,
    /// The first entry's `payee_key`.
    key: String,
}

impl<'a> Group<'a> {
    /// The first entry, which dates, categorizes and names the group.
    fn first(&self) -> &'a Entry {
        self.members[0]
    }

    /// The SHA-256 of the text of each entry.
    fn texts(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.members.iter().map(|e| e.source.sha256.as_str())
    }

    /// The group's date: its first entry's.
    fn date(&self) -> NaiveDate {
        self.first().date
    }

    /// The group's amount, the same in every entry.
    fn amount(&self) -> Money {
        self.first().amount
    }

    /// The ids of its entries.
    fn ids(&self) -> impl Iterator<Item = EntryId> + '_ {
        self.members.iter().map(|e| e.id.clone())
    }

    /// The earliest due date its entries give.
    fn due(&self) -> Option<NaiveDate> {
        self.members.iter().filter_map(|e| e.due).min()
    }
}

/// Spending in these categories that comes back every month is a bill, not a subscription.
const BILL_CATEGORIES: [Category; 3] =
    [Category::Housing, Category::Utilities, Category::Insurance];

/// Whether two `payee_key`s name one payee in one payment: the same, or one is the other with
/// words after it ("tallowbrook analytics" and "tallowbrook analytics inc"). Only the "seen
/// twice" rule uses it, where the amount, the days and the sources already have to agree.
fn same_payee(a: &str, b: &str) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    long == short
        || long
            .strip_prefix(short)
            .is_some_and(|rest| rest.starts_with(' '))
}

/// `payee` as payees compare: its runs of letters and digits, lower-cased, one space between
/// them. "LARKSPUR LANE RENTALS" and "Larkspur Lane Rentals." are one payee; "Larkspur Lane
/// Rentals, LLC" is another.
pub fn payee_key(payee: &str) -> String {
    let words = payee.split(|c: char| !c.is_alphanumeric());
    let lowered: Vec<String> = words
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    lowered.join(" ")
}

/// Entries by date, those of a day in the order of their ids.
fn by_date(a: &&Entry, b: &&Entry) -> Ordering {
    (a.date, &a.id).cmp(&(b.date, &b.id))
}

/// Two entries that may be one payment, the earlier first.
fn pair<'a>(a: &'a Entry, b: &'a Entry) -> [&'a Entry; 2] {
    match by_date(&a, &b).is_le() {
        true => [a, b],
        false => [b, a],
    }
}

/// The lines the entries stand on, by date.
struct Lines<'a> {
    /// Each line's entries: one for each copy of its text, by date.
    copies: Vec<Vec<&'a Entry>>,
    /// Each line's `payee_key`.
    keys: Vec<String>,
    /// The lines of each text, by its SHA-256: a statement gives several, a receipt one.
    texts: HashMap<&'a str, Vec<usize>>,
}

impl<'a> Lines<'a> {
    fn of(entries: &'a [Entry]) -> Lines<'a> {
        // Copies of one line of one text, each by date, whatever kind each was read as.
        let mut copies: HashMap<(&str, u32), Vec<&Entry>> = HashMap::new();
        for e in entries {
            let line = (e.source.sha256.as_str(), e.source.line);
            copies.entry(line).or_default().push(e);
        }
        let mut copies: Vec<Vec<&Entry>> = (copies.into_values())
            .map(|mut c| {
                c.sort_by(by_date);
                c
            })
            .collect();
        copies.sort_by(|a, b| by_date(&a[0], &b[0]));
        let mut texts: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, c) in copies.iter().enumerate() {
            (texts.entry(c[0].source.sha256.as_str()).or_default()).push(i);
        }
        Lines {
            keys: copies.iter().map(|c| payee_key(&c[0].payee)).collect(),
            copies,
            texts,
        }
    }

    /// Line `i`'s first entry.
    fn first(&self, i: usize) -> &'a Entry {
        self.copies[i][0]
    }

    /// The text line `i` is of.
    fn text(&self, i: usize) -> &'a str {
        self.first(i).source.sha256.as_str()
    }

    /// Whether line `i` is of a text of several, a statement.
    fn several(&self, i: usize) -> bool {
        self.texts[self.text(i)].len() > 1
    }

    /// What lines that show one payment have in common, but for the payee and the day.
    fn paid(&self, i: usize) -> (Class, Money) {
        let e = self.first(i);
        (class(e.kind), e.amount)
    }

    /// The lines of two statements that show one payee, sum and day, in pairs, by the two texts:
    /// each line in at most one pair of two texts, so two like purchases of a day stay two.
    fn shared(&self) -> BTreeMap<(&'a str, &'a str), Vec<(usize, usize)>> {
        let mut alike: HashMap<_, BTreeMap<&str, Vec<usize>>> = HashMap::new();
        for i in (0..self.copies.len()).filter(|&i| self.several(i)) {
            let of_text = alike.entry((self.first(i).date, self.paid(i))).or_default();
            of_text.entry(self.text(i)).or_default().push(i);
        }
        let mut shared: BTreeMap<(&str, &str), Vec<(usize, usize)>> = BTreeMap::new();
        for of_text in alike.into_values() {
            let texts: Vec<(&str, Vec<usize>)> = of_text.into_iter().collect();
            for (n, (a, in_a)) in texts.iter().enumerate() {
                for (b, in_b) in &texts[n + 1..] {
                    let mut left = in_b.clone();
                    for &i in in_a {
                        let like = |&j: &usize| same_payee(&self.keys[i], &self.keys[j]);
                        if let Some(at) = left.iter().position(like) {
                            let pair = (i, left.remove(at));
                            shared.entry((*a, *b)).or_default().push(pair);
                        }
                    }
                }
            }
        }
        shared.values_mut().for_each(|pairs| pairs.sort_unstable());
        shared
    }

    /// The first and last day the text of `sha256` gave entries on: its lines are by date, as all
    /// lines are.
    fn days(&self, sha256: &str) -> (NaiveDate, NaiveDate) {
        let lines = &self.texts[sha256];
        let day = |i: usize| self.first(i).date;
        (day(lines[0]), day(lines[lines.len() - 1]))
    }

    /// Whether the lines that two statements share, `pairs`, say that both are of one account:
    /// they are of at least `ACCOUNT_SUMS` sums, and two thirds of those either has in the days
    /// both cover. Two cards that pay one fare on the same days are two.
    fn one_account(&self, a: &str, b: &str, pairs: &[(usize, usize)]) -> bool {
        let ((a0, a1), (b0, b1)) = (self.days(a), self.days(b));
        let both = a0.max(b0)..=a1.min(b1);
        let inside = |text: &str| {
            (self.texts[text].iter())
                .filter(|&&i| both.contains(&self.first(i).date))
                .count()
        };
        let sums: HashSet<Money> = pairs.iter().map(|&(i, _)| self.paid(i).1).collect();
        sums.len() >= ACCOUNT_SUMS && pairs.len() * 3 >= inside(a).max(inside(b)) * 2
    }

    /// The lines as the statements of one account show them together (`Joined`).
    fn joined(&self) -> Joined<'a> {
        let mut sets: Vec<Vec<usize>> = (0..self.copies.len()).map(|i| vec![i]).collect();
        // The set each line is in.
        let mut of: Vec<usize> = (0..self.copies.len()).collect();
        let (mut unsure, mut accounts) = (Vec::new(), HashSet::new());
        for ((a, b), pairs) in self.shared() {
            if !self.one_account(a, b, &pairs) {
                unsure.extend(pairs);
                continue;
            }
            accounts.extend([(a, b), (b, a)]);
            for (i, j) in pairs {
                let (to, from) = (of[i].min(of[j]), of[i].max(of[j]));
                // A payment has one line in each text, through whatever third statement.
                let twice = (sets[from].iter())
                    .any(|&k| sets[to].iter().any(|&m| self.text(k) == self.text(m)));
                if to != from && !twice {
                    let joined = std::mem::take(&mut sets[from]);
                    joined.iter().for_each(|&k| of[k] = to);
                    sets[to].extend(joined);
                }
            }
        }
        unsure.retain(|&(i, j)| of[i] != of[j]);
        sets.retain(|s| !s.is_empty());
        Joined {
            sets,
            unsure,
            accounts,
        }
    }
}

/// The lines of all texts, those that statements of one account share put together.
struct Joined<'a> {
    /// The lines in sets, each of one payment, by their first lines.
    sets: Vec<Vec<usize>>,
    /// The pairs of lines of two statements that may be one payment.
    unsure: Vec<(usize, usize)>,
    /// The pairs of statements of one account, each both ways round.
    accounts: HashSet<(&'a str, &'a str)>,
}

/// What `entries` come to: see the module's first five rules.
struct Counted<'a> {
    /// The groups counted, by date.
    groups: Vec<Group<'a>>,
    /// The pairs maybe seen twice, the earlier first.
    maybe: Vec<[&'a Entry; 2]>,
    /// The sums moved between two of the user's accounts, which are not counted: where each
    /// left, and where it arrived.
    moved: Vec<[Group<'a>; 2]>,
}

/// Counts `entries`: see the module's first five rules.
fn count(entries: &[Entry]) -> Counted<'_> {
    let lines = Lines::of(entries);
    let Joined {
        sets,
        unsure,
        accounts,
    } = lines.joined();
    let mut maybe: Vec<[&Entry; 2]> = (unsure.into_iter())
        .map(|(i, j)| pair(lines.first(i), lines.first(j)))
        .collect();
    let first = |s: usize| lines.first(sets[s][0]);
    let mut statement: HashMap<(Class, Money), Vec<usize>> = HashMap::new();
    let mut alone: HashMap<(Class, Money), Vec<usize>> = HashMap::new();
    for (s, set) in sets.iter().enumerate() {
        let by_paid = match lines.several(set[0]) {
            true => &mut statement,
            false => &mut alone,
        };
        by_paid.entry(lines.paid(set[0])).or_default().push(s);
    }
    let same = |s: usize, t: usize| {
        (sets[s].iter())
            .any(|&i| (sets[t].iter()).any(|&j| same_payee(&lines.keys[i], &lines.keys[j])))
    };
    // Each single-sum line and the statement lines it matches within the days, and how many
    // same-day matches each has.
    let mut near: Vec<(usize, usize)> = Vec::new();
    let mut same_day: HashMap<usize, usize> = HashMap::new();
    for (paid, singles) in &alone {
        for &i in singles {
            for &j in statement.get(paid).into_iter().flatten() {
                let days = (first(i).date - first(j).date).num_days().unsigned_abs();
                if days <= SAME_WITHIN_DAYS && same(i, j) {
                    near.push((i, j));
                    if days == 0 {
                        *same_day.entry(i).or_default() += 1;
                        *same_day.entry(j).or_default() += 1;
                    }
                }
            }
        }
    }
    near.sort_unstable();
    let only = |k: usize| same_day.get(&k) == Some(&1);
    let mut partner: HashMap<usize, usize> = HashMap::new();
    for &(i, j) in &near {
        if first(i).date == first(j).date && only(i) && only(j) {
            partner.insert(i, j);
            partner.insert(j, i);
        }
    }
    maybe.extend(
        (near.iter())
            .filter(|(i, j)| !partner.contains_key(i) && !partner.contains_key(j))
            .map(|&(i, j)| pair(first(i), first(j))),
    );
    // Two texts of one sum each, of one day, that no statement shows: an order's confirmation
    // and its receipt, or two purchases.
    let shown: HashSet<usize> = near.iter().map(|&(i, _)| i).collect();
    for ((class, _), singles) in &alone {
        if !matches!(class, Class::Spending | Class::Income) {
            continue;
        }
        let left: Vec<usize> = (singles.iter().copied())
            .filter(|i| !shown.contains(i))
            .collect();
        for (n, &i) in left.iter().enumerate() {
            let next =
                (left[n + 1..].iter()).find(|&&j| first(i).date == first(j).date && same(i, j));
            maybe.extend(next.map(|&j| pair(first(i), first(j))));
        }
    }
    let mut joined = vec![false; sets.len()];
    let mut groups = Vec::new();
    for s in 0..sets.len() {
        if joined[s] {
            continue;
        }
        let mut shown = sets[s].clone();
        if let Some(&t) = partner.get(&s) {
            joined[t] = true;
            // The statement's lines first, of their one day: they name what the account shows.
            let (a, b) = if lines.several(sets[s][0]) {
                (s, t)
            } else {
                (t, s)
            };
            shown = sets[a].iter().chain(&sets[b]).copied().collect();
        }
        let members: Vec<&Entry> = shown
            .iter()
            .flat_map(|&i| lines.copies[i].clone())
            .collect();
        groups.push(Group {
            key: payee_key(&members[0].payee),
            members,
        });
    }

    let mut moved = Vec::new();
    for (out, back, sure) in moves(&groups, &lines, &accounts) {
        match sure {
            true => moved.push((out, back)),
            false => maybe.push(pair(groups[out].first(), groups[back].first())),
        }
    }
    maybe.sort_by(|a, b| by_date(&a[0], &b[0]).then(by_date(&a[1], &b[1])));
    let mut groups: Vec<Option<Group>> = groups.into_iter().map(Some).collect();
    let moved = (moved.into_iter())
        .filter_map(|(out, back)| Some([groups[out].take()?, groups[back].take()?]))
        .collect();
    Counted {
        groups: groups.into_iter().flatten().collect(),
        maybe,
        moved,
    }
}

/// The pairs of `groups` that may be one sum moved between two of the user's accounts, the one
/// where it leaves first, and whether they surely are. It is spent in one account's statement
/// and arrives in another's at most `MOVED_WITHIN_DAYS` days apart, as income or as a negative
/// charge, and the days of the two statements overlap: a purchase and its refund a month later
/// are in two statements of one account. A payee that charged as much in the same statement gave
/// a refund, not a move.
///
/// Surely one when each is the other's only match, the payees differ and the sum itself is
/// unlikely to come twice by chance, or both lines call it a transfer. Otherwise $20 spent and
/// $20 refunded elsewhere may be two things.
fn moves<'a>(
    groups: &[Group<'a>],
    lines: &Lines<'a>,
    accounts: &HashSet<(&'a str, &'a str)>,
) -> Vec<(usize, usize, bool)> {
    let spending = |g: &Group| class(g.first().kind) == Class::Spending;
    let mut leaves: HashMap<Money, Vec<usize>> = HashMap::new();
    for (i, g) in groups.iter().enumerate() {
        if spending(g) && g.amount().minor > 0 {
            leaves.entry(g.amount()).or_default().push(i);
        }
    }
    let two_accounts = |a: &Group<'a>, b: &Group<'a>| {
        let (a, b) = (statements(a, lines), statements(b, lines));
        let mut overlap = false;
        for (a, b) in a.iter().flat_map(|a| b.iter().map(move |b| (*a, *b))) {
            if a == b || accounts.contains(&(a, b)) {
                return false;
            }
            let ((a0, a1), (b0, b1)) = (lines.days(a), lines.days(b));
            overlap |= a0 <= b1 && b0 <= a1;
        }
        overlap
    };
    // Whether the payee of `back`, a negative charge, charged as much in one of its statements.
    let refund = |back: &Group<'a>| {
        let of = statements(back, lines);
        let least = back.amount().minor.unsigned_abs();
        (of.iter().flat_map(|t| &lines.texts[t])).any(|&i| {
            let e = lines.first(i);
            e.amount.currency == back.amount().currency
                && e.amount.minor > 0
                && e.amount.minor.unsigned_abs() >= least
                && class(e.kind) == Class::Spending
                && same_payee(&lines.keys[i], &back.key)
        })
    };
    let mut pairs = Vec::new();
    for (i, back) in groups.iter().enumerate() {
        let money = back.amount();
        let arrives = class(back.first().kind) == Class::Income && money.minor > 0;
        if !arrives && !(spending(back) && money.minor < 0) {
            continue;
        }
        let sum = Money {
            minor: money.minor.saturating_abs(),
            ..money
        };
        let near = |&&out: &&usize| {
            let days = (groups[out].date() - back.date()).num_days().unsigned_abs();
            days <= MOVED_WITHIN_DAYS && two_accounts(&groups[out], back)
        };
        let outs: Vec<usize> = (leaves.get(&sum).into_iter().flatten())
            .filter(near)
            .copied()
            .collect();
        if !outs.is_empty() && (arrives || !refund(back)) {
            pairs.extend(outs.into_iter().map(|out| (out, i)));
        }
    }
    let mut times: HashMap<usize, usize> = HashMap::new();
    for &(out, back) in &pairs {
        *times.entry(out).or_default() += 1;
        *times.entry(back).or_default() += 1;
    }
    (pairs.into_iter())
        .map(|(out, back)| {
            let (a, b) = (&groups[out], &groups[back]);
            let transfer = |g: &Group| {
                let line = g.first().source.quote.to_lowercase();
                TRANSFER.iter().any(|w| line.contains(w))
            };
            let sure = times[&out] == 1
                && times[&back] == 1
                && !same_payee(&a.key, &b.key)
                && (telling(a.amount()) || transfer(a) && transfer(b));
            (out, back, sure)
        })
        .collect()
}

/// The texts of `group` that are statements, by their SHA-256.
fn statements<'a>(group: &Group<'a>, lines: &Lines<'a>) -> Vec<&'a str> {
    (group.texts())
        .filter(|t| lines.texts[t].len() > 1)
        .collect()
}

/// What a line calls money moved between two accounts, lower-cased.
const TRANSFER: [&str; 2] = ["transfer", "xfer"];

/// Whether a sum is unlikely to be paid in one place and refunded in another by chance: not in
/// whole units, and large or without a price's usual last digit ("$1,240.17", "$36.42", but not
/// "$20.00" or "$9.99").
fn telling(sum: Money) -> bool {
    sum.minor % 100 != 0 && (sum.minor >= 10_000 || !matches!(sum.minor % 10, 0 | 5 | 9))
}

/// Why the two groups of a move (`Counted::moved`) are not counted, each with the line that shows
/// the other.
fn not_counted([out, back]: &[Group; 2]) -> [Dropped; 2] {
    let place = |g: &Group| {
        let source = &g.first().source;
        let file = |path: &Path| {
            let name = path.file_name().unwrap_or(path.as_os_str());
            name.to_string_lossy().into_owned()
        };
        let name = match &source.origin {
            Origin::File { path } => file(path),
            Origin::Mail { file: path, .. } => file(path),
            Origin::Connection { item_id, .. } => item_id.clone(),
        };
        format!("{name} line {} on {}", source.line, g.date())
    };
    let one = |g: &Group, reason: String| Dropped {
        origin: g.first().source.origin.clone(),
        line: Some(g.first().source.line),
        reason,
    };
    let sum = out.amount();
    [
        one(
            out,
            format!(
                "not counted as spent: the same {sum} arrives in {}, so it moved between your \
                 accounts",
                place(back)
            ),
        ),
        one(
            back,
            format!(
                "not counted as received: the same {sum} leaves in {}, so it moved between your \
                 accounts",
                place(out)
            ),
        ),
    ]
}

/// A figure as it adds up: a sum per currency, and the ids behind it.
#[derive(Default)]
struct Sums {
    /// The sum in each currency so far.
    sums: BTreeMap<Currency, i64>,
    /// The ids of the groups added.
    entries: Vec<EntryId>,
}

impl Sums {
    /// Adds `g`, or lists it in `dropped` when its currency's sum would pass an `i64`.
    fn add(&mut self, g: &Group, dropped: &mut Vec<Dropped>) {
        let amount = g.amount();
        let sum = self.sums.entry(amount.currency).or_insert(0);
        match sum.checked_add(amount.minor) {
            Some(n) => {
                *sum = n;
                self.entries.extend(g.ids());
            }
            None => dropped.push(Dropped {
                origin: g.first().source.origin.clone(),
                line: Some(g.first().source.line),
                reason: TOO_LARGE.into(),
            }),
        }
    }

    /// The figure: its sums in currency order.
    fn total(self) -> Total {
        Total {
            amounts: (self.sums.into_iter())
                .map(|(currency, minor)| Money { minor, currency })
                .collect(),
            entries: self.entries,
        }
    }
}

/// The first day of `day`'s month.
fn first_of(day: NaiveDate) -> NaiveDate {
    day.with_day(1).unwrap_or(day)
}

/// The first day of the month `n` months before `first`'s, or the earliest day there is.
fn months_before(first: NaiveDate, n: u32) -> NaiveDate {
    (first.checked_sub_months(Months::new(n))).unwrap_or(NaiveDate::MIN)
}

/// Whether two positive amounts are within `TOLERANCE_PERCENT` of the larger.
fn near(a: i64, b: i64) -> bool {
    let (lo, hi) = (i128::from(a.min(b)), i128::from(a.max(b)));
    (hi - lo) * 100 <= hi * TOLERANCE_PERCENT
}

/// The cadence of the shortest gap between consecutive `dates`, in days: 6 to 8 weekly, 27 to 32
/// monthly, 88 to 93 quarterly, 360 to 370 yearly; none for another gap, or for one date.
pub fn cadence(dates: &[NaiveDate]) -> Option<Cadence> {
    let gap = (dates.windows(2))
        .map(|w| (w[1] - w[0]).num_days())
        .filter(|&d| d > 0)
        .min()?;
    match gap {
        6..=8 => Some(Cadence::Weekly),
        27..=32 => Some(Cadence::Monthly),
        88..=93 => Some(Cadence::Quarterly),
        360..=370 => Some(Cadence::Yearly),
        _ => None,
    }
}

/// The first day a plan of `cadence` may have charged last to be listed in the month from `first`
/// on: a plan leaves the list once a month passes in which it was due and did not charge. One
/// whose cadence is not known may be yearly, so it stays as long as one.
fn still_on(cadence: Option<Cadence>, first: NaiveDate) -> NaiveDate {
    let months = match cadence {
        Some(Cadence::Weekly | Cadence::Monthly) => 1,
        Some(Cadence::Quarterly) => 4,
        Some(Cadence::Yearly) => SUBSCRIPTION_MONTHS,
        None => SUBSCRIPTION_MONTHS - 1,
    };
    months_before(first, months)
}

/// The payee's subscription row and its price change, if its groups (by date, positive, in the
/// last `YEARLY_MONTHS`) make one: see the module's rules. `first` is the summarized month's
/// first day.
fn recurring(gs: &[&Group], first: NaiveDate) -> Option<(Subscription, Option<PriceChange>)> {
    // The groups of each of the last months, by how many months before `first` they are.
    let mut by_month: BTreeMap<u32, Vec<&Group>> = BTreeMap::new();
    for &g in gs {
        let back =
            (first.year() - g.date().year()) * 12 + first.month() as i32 - g.date().month() as i32;
        if let Ok(back) = u32::try_from(back)
            && back < RECURRING_MONTHS
        {
            by_month.entry(back).or_default().push(g);
        }
    }
    let singles: Vec<&Group> = (by_month.values())
        .filter(|gs| gs.len() == 1)
        .map(|gs| gs[0])
        .collect();
    let like = |a: &Group, b: &Group| {
        let (a, b) = (a.amount(), b.amount());
        a.currency == b.currency && near(a.minor, b.minor)
    };
    let same = |a: &Group, b: &Group| a.first().id == b.first().id;
    let alike: Vec<&Group> = (singles.iter().copied())
        .filter(|a| singles.iter().any(|b| !same(a, b) && like(a, b)))
        .collect();
    // The latest month is the first of `by_month`.
    let bill = (singles.first()).is_some_and(|g| BILL_CATEGORIES.contains(&g.first().category));
    let charged = !bill && singles.len() >= RECURRING_IN && !alike.is_empty();
    let named: Vec<&Group> = (gs.iter().copied())
        .filter(|g| g.members.iter().any(|e| e.kind == Kind::Subscription))
        .collect();
    // The plan's own charges: a payee that sells a plan may sell other things, and one of those
    // is neither its price nor its cadence. A month's one charge at a payee with no named plan is
    // the plan's at a new price.
    let plan: Vec<&Group> = (gs.iter().copied())
        .filter(|g| {
            named.iter().any(|n| like(g, n))
                || charged
                    && (alike.iter().any(|a| like(g, a))
                        || named.is_empty() && singles.iter().any(|a| same(g, a)))
        })
        .collect();
    let latest = plan.last()?;
    let since = months_before(first, SUBSCRIPTION_MONTHS - 1);
    let recent: Vec<NaiveDate> = (plan.iter().map(|g| g.date()))
        .filter(|d| *d >= since)
        .collect();
    let all: Vec<NaiveDate> = plan.iter().map(|g| g.date()).collect();
    let cadence = match charged {
        true => Some(Cadence::Monthly),
        // A yearly plan's charge before its latest is older than the months a row covers.
        false => cadence(&recent).or(cadence(&all).filter(|c| *c == Cadence::Yearly)),
    };
    if latest.date() < still_on(cadence, first) {
        return None;
    }
    let covers = |g: &&&Group| g.date() >= since || cadence == Some(Cadence::Yearly);
    let now = latest.amount();
    let before = (plan[..plan.len() - 1].iter().rev())
        .filter(covers)
        .find(|g| g.amount().currency == now.currency);
    let change = before.filter(|b| b.amount() != now).map(|b| PriceChange {
        payee: latest.first().payee.clone(),
        was: b.amount(),
        now,
        entries: b.ids().chain(latest.ids()).collect(),
    });
    let row = Subscription {
        payee: latest.first().payee.clone(),
        amount: now,
        cadence,
        last_seen: latest.date(),
        entries: plan.iter().filter(covers).flat_map(|g| g.ids()).collect(),
    };
    Some((row, change))
}

/// A bill or a renewal: the groups that ask for one sum of one payee on one day, each from texts
/// of its own (a bill, the mail that says it is ready, a reminder).
struct Asked<'a> {
    /// The day it is due.
    due: NaiveDate,
    /// The groups, the earliest first.
    groups: Vec<&'a Group<'a>>,
}

impl<'a> Asked<'a> {
    /// Who asks for it, and what it asks for.
    fn first(&self) -> &'a Group<'a> {
        self.groups[0]
    }

    /// The ids of its entries.
    fn ids(&self) -> Vec<EntryId> {
        self.groups.iter().flat_map(|g| g.ids()).collect()
    }
}

/// What the groups of class `wanted` ask for, soonest due first.
fn asked<'a>(groups: &'a [Group<'a>], wanted: Class) -> Vec<Asked<'a>> {
    let mut all: Vec<Asked> = Vec::new();
    // By sum and day, so a payee is compared with the few that ask for the same.
    let mut at: HashMap<(NaiveDate, Money), Vec<usize>> = HashMap::new();
    for g in groups.iter().filter(|g| class(g.first().kind) == wanted) {
        let Some(due) = g.due() else {
            continue;
        };
        let alike = at.entry((due, g.amount())).or_default();
        // Two lines of one text are two bills.
        let same = |a: &Asked| {
            same_payee(&a.first().key, &g.key)
                && !(a.groups.iter().flat_map(|h| h.texts())).any(|t| g.texts().any(|u| t == u))
        };
        match alike.iter().find(|&&i| same(&all[i])) {
            Some(&i) => all[i].groups.push(g),
            None => {
                alike.push(all.len());
                all.push(Asked {
                    due,
                    groups: vec![g],
                });
            }
        }
    }
    all.sort_by(|a, b| {
        let key = |x: &Asked| (x.due, x.first().key.clone(), x.first().first().id.clone());
        key(a).cmp(&key(b))
    });
    all
}

/// Takes the bills that are paid out of `bills`: those of nothing to pay, and for each payment up
/// to `today`, a group of spending or a sum moved to another account, the bill it pays, which is
/// the one due nearest to it of those it names the payee and the sum of and that were issued by
/// then. A payment pays one bill, so the next month's bill of the same sum stays.
fn unpaid<'a>(bills: Vec<Asked<'a>>, counted: &Counted, today: NaiveDate) -> Vec<Asked<'a>> {
    let mut by_sum: HashMap<Money, Vec<usize>> = HashMap::new();
    for (i, bill) in bills.iter().enumerate() {
        (by_sum.entry(bill.first().amount()).or_default()).push(i);
    }
    let mut paid: Vec<bool> = (bills.iter())
        .map(|b| b.first().amount().minor <= 0)
        .collect();
    let payments = (counted
        .groups
        .iter()
        .chain(counted.moved.iter().map(|[out, _]| out)))
    .filter(|g| class(g.first().kind) == Class::Spending && g.date() <= today);
    for payment in payments {
        let pays = (by_sum.get(&payment.amount()).into_iter().flatten())
            .filter(|&&i| {
                let bill = &bills[i];
                !paid[i]
                    && bill.first().date() <= payment.date()
                    && (bill.groups.iter()).any(|g| same_payee(&g.key, &payment.key))
            })
            .min_by_key(|&&i| (bills[i].due - payment.date()).num_days().unsigned_abs());
        if let Some(&i) = pays {
            paid[i] = true;
        }
    }
    (bills.into_iter().zip(paid))
        .filter(|(_, paid)| !paid)
        .map(|(bill, _)| bill)
        .collect()
}

/// The summary of the month `month` is in, as of `today`, from `entries`: see the module's rules.
/// `Coverage::kept` is the number of entries and `Coverage::dropped` the groups left out of a
/// total; the sources read and failed are the store's to add (`Store::summary`).
pub fn summarize(entries: &[Entry], month: NaiveDate, today: NaiveDate) -> Summary {
    summarize_months(entries, &[month], today).remove(0)
}

/// `summarize` of each of `months`, the entries grouped once.
pub fn summarize_months(entries: &[Entry], months: &[NaiveDate], today: NaiveDate) -> Vec<Summary> {
    let counted = count(entries);
    (months.iter())
        .map(|&month| month_of(&counted, entries.len(), month, today))
        .collect()
}

/// `summarize` of `month` from the entries as `counted`, `kept` of them in all.
fn month_of(counted: &Counted, kept: usize, month: NaiveDate, today: NaiveDate) -> Summary {
    let Counted {
        groups,
        maybe,
        moved,
    } = counted;
    let first = first_of(month);
    let next = (first.checked_add_months(Months::new(1))).unwrap_or(NaiveDate::MAX);
    let in_month = |g: &Group| (first..next).contains(&g.date());
    let mut dropped: Vec<Dropped> = (moved.iter())
        .filter(|both| both.iter().any(in_month))
        .flat_map(not_counted)
        .collect();

    let mut spent: BTreeMap<Category, Sums> = BTreeMap::new();
    let mut income = Sums::default();
    for g in groups.iter().filter(|g| in_month(g)) {
        match class(g.first().kind) {
            Class::Spending => (spent.entry(g.first().category).or_default()).add(g, &mut dropped),
            Class::Income => income.add(g, &mut dropped),
            Class::Bill | Class::Renewal => {}
        }
    }

    let since = months_before(first, YEARLY_MONTHS - 1);
    let mut payees: BTreeMap<&str, Vec<&Group>> = BTreeMap::new();
    for g in groups {
        if class(g.first().kind) == Class::Spending
            && g.amount().minor > 0
            && (since..next).contains(&g.date())
        {
            payees.entry(&g.key).or_default().push(g);
        }
    }
    let (mut subscriptions, mut price_changes) = (Vec::new(), Vec::new());
    for gs in payees.values() {
        if let Some((row, change)) = recurring(gs, first) {
            subscriptions.push(row);
            price_changes.extend(change);
        }
    }

    let within = |days: u64| {
        let until = (today.checked_add_days(Days::new(days))).unwrap_or(NaiveDate::MAX);
        move |a: &Asked| (today..=until).contains(&a.due)
    };
    let bills = (unpaid(asked(groups, Class::Bill), counted, today).into_iter())
        .filter(within(DUE_WITHIN_DAYS))
        .map(|bill| Bill {
            payee: bill.first().first().payee.clone(),
            amount: bill.first().amount(),
            due: bill.due,
            entries: bill.ids(),
        })
        .collect();
    let renewals = (asked(groups, Class::Renewal).into_iter())
        .filter(within(RENEWALS_WITHIN_DAYS))
        .map(|plan| Renewal {
            payee: plan.first().first().payee.clone(),
            amount: plan.first().amount(),
            renews: plan.due,
            entries: plan.ids(),
        })
        .collect();

    Summary {
        month: first,
        as_of: today,
        spent: (spent.into_iter())
            .map(|(category, sums)| (category, sums.total()))
            .collect(),
        income: income.total(),
        subscriptions,
        bills,
        price_changes,
        renewals,
        coverage: Coverage {
            kept,
            dropped,
            maybe_same: (maybe.iter())
                .filter(|pair| pair.iter().any(|e| (first..next).contains(&e.date)))
                .map(|[a, b]| [(*a).clone(), (*b).clone()])
                .collect(),
            ..Coverage::default()
        },
    }
}

#[cfg(test)]
mod tests;
