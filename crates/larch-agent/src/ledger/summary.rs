//! A month of the money page from the ledger's entries: `summarize`, arithmetic only, with no
//! model, no file and no clock (the caller says what day it is). The rules, as the page and the
//! docs describe them:
//!
//! - **One text read twice.** Entries of the same line of the same text (two copies of one
//!   file) are one, counted once.
//! - **One charge seen twice.** Two entries are one, counted once, when one comes from a text
//!   that gave several entries (a statement) and the other from a text that gave one (a receipt,
//!   a bill, a pay slip), are of one class (spending: a charge or a subscription; income; a bill
//!   due; a renewal), name the same payee (`same_payee`: by `payee_key`, letters and digits, case
//!   aside, one name being the other or the other with words after it, as a bank line's
//!   "Tallowbrook Analytics" and the pay slip's "TALLOWBROOK ANALYTICS INC."), have the same
//!   amount, and are dated at most `SAME_WITHIN_DAYS` days apart. Two receipts of one shop on
//!   one day for one sum are two payments, and so are two lines of statements. Taken by date, an
//!   entry joins the earliest group whose first entry it matches. A group is dated, categorized
//!   and named by its first entry, and every figure it is in carries the ids of all its entries.
//! - **Spent** is the month's spending groups (dated from its first day to its last) by
//!   category, and **income** its income groups. A refund, a negative charge, lowers its sum.
//! - **Currencies** are never added together: a figure has one sum per currency. A group that
//!   would take a sum past what an `i64` holds is left out of the figure and listed in
//!   `Coverage::dropped`.
//! - **Subscriptions.** A payee's spending groups with a positive amount, dated in the
//!   `SUBSCRIPTION_MONTHS` months that end with the month's end, are a subscription when in at
//!   least `RECURRING_IN` of the last `RECURRING_MONTHS` months (the month and the ones before
//!   it) the payee has exactly one group, and two of those, in the same currency, are within
//!   `TOLERANCE_PERCENT` of the larger, and its latest is no regular bill (`BILL_CATEGORIES`:
//!   rent, utilities and insurance, which `bills` lists); its cadence is then monthly. They are
//!   one too when any of
//!   their entries is of kind `Subscription`; its cadence is then that of the shortest gap
//!   between two of the groups (`cadence`), or none. A row has the latest group's payee, amount
//!   and date, and the ids of all the payee's groups in those months.
//! - **Price changes.** A subscription whose latest group's amount differs at all from the one
//!   before it in the same currency: was, now, and the ids of both groups.
//! - **Bills** due from `today` to `DUE_WITHIN_DAYS` days after it, both days included, soonest
//!   first: bill groups at the earliest due date their entries give. A bill without a due date,
//!   or overdue, is not listed.
//! - **Renewals** from `today` to `RENEWALS_WITHIN_DAYS` days after it, the same way.

use std::collections::{BTreeMap, HashMap, HashSet};

use chrono::{Datelike, Days, Months, NaiveDate};

use super::{
    Bill, Cadence, Category, Coverage, Currency, DUE_WITHIN_DAYS, Dropped, Entry, EntryId, Kind,
    Money, PriceChange, Renewal, Subscription, Summary, Total,
};

/// Days apart two entries of one charge may be dated: a statement posts a day or two after the
/// receipt.
pub const SAME_WITHIN_DAYS: u64 = 2;

/// Days after today that `Summary::renewals` reaches.
pub const RENEWALS_WITHIN_DAYS: u64 = 60;

/// Months, ending with the summarized one, that the charge rule for subscriptions looks at.
pub const RECURRING_MONTHS: u32 = 3;

/// Of `RECURRING_MONTHS`, the months with one like charge that make a subscription.
pub const RECURRING_IN: usize = 2;

/// How far, in percent of the larger, two charges of a subscription may be apart: a tax or a
/// rounding, not a different purchase.
pub const TOLERANCE_PERCENT: i128 = 5;

/// Months, ending with the summarized one, whose charges a subscription row covers: a yearly
/// plan stays listed until a year passes without its charge.
pub const SUBSCRIPTION_MONTHS: u32 = 12;

/// Why a group was left out of a figure whose sum it would take past an `i64`.
pub const TOO_LARGE: &str = "left out of a total, which it would take past what the ledger counts";

/// What an entry's money does, for counting a charge seen twice once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// The entries, by date: copies of one line, or the entries of two texts (`groups`).
    members: Vec<&'a Entry>,
    /// The first entry's `payee_key`.
    key: String,
}

impl Group<'_> {
    /// The first entry, which dates, categorizes and names the group.
    fn first(&self) -> &Entry {
        self.members[0]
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

/// The groups of `entries`, by date: see the module's first two rules.
fn groups(entries: &[Entry]) -> Vec<Group<'_>> {
    // The lines each text gave entries on, copies of it once: a statement gives several, a
    // receipt one.
    let mut per_text: HashMap<&str, HashSet<u32>> = HashMap::new();
    for e in entries {
        (per_text.entry(e.source.sha256.as_str()).or_default()).insert(e.source.line);
    }
    let several = |e: &Entry| {
        per_text
            .get(e.source.sha256.as_str())
            .is_some_and(|l| l.len() > 1)
    };
    let copy = |a: &Entry, b: &Entry| {
        a.source.sha256 == b.source.sha256 && a.source.line == b.source.line && a.kind == b.kind
    };
    let mut order: Vec<(usize, &Entry)> = entries.iter().enumerate().collect();
    order.sort_by(|(i, a), (j, b)| (a.date, &a.id, i).cmp(&(b.date, &b.id, j)));
    let mut groups: Vec<Group> = Vec::new();
    for (_, e) in order {
        let key = payee_key(&e.payee);
        let from = (e.date)
            .checked_sub_days(Days::new(SAME_WITHIN_DAYS))
            .unwrap_or(NaiveDate::MIN);
        // Groups start in date order, so those whose first entry is close enough are the last.
        let start = groups.partition_point(|g| g.date() < from);
        let same = groups[start..].iter_mut().find(|g| {
            let texts: HashSet<&str> = g.members.iter().map(|m| m.source.sha256.as_str()).collect();
            g.members.iter().any(|m| copy(m, e))
                || (texts.len() == 1
                    && !texts.contains(e.source.sha256.as_str())
                    && several(g.first()) != several(e)
                    && class(g.first().kind) == class(e.kind)
                    && same_payee(&g.key, &key)
                    && g.amount() == e.amount)
        });
        match same {
            Some(g) => g.members.push(e),
            None => groups.push(Group {
                members: vec![e],
                key,
            }),
        }
    }
    groups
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

/// The payee's subscription row and its price change, if its groups (by date, positive, in the
/// subscription months) make one: see the module's rules. `first` is the summarized month's
/// first day.
fn recurring(gs: &[&Group], first: NaiveDate) -> Option<(Subscription, Option<PriceChange>)> {
    let latest = gs.last()?;
    // The groups of each of the last months, by how many months before `first` they are.
    let mut by_month: BTreeMap<u32, Vec<&Group>> = BTreeMap::new();
    for g in gs {
        let back =
            (first.year() - g.date().year()) * 12 + first.month() as i32 - g.date().month() as i32;
        if let Ok(back) = u32::try_from(back)
            && back < RECURRING_MONTHS
        {
            by_month.entry(back).or_default().push(g);
        }
    }
    let singles: Vec<Money> = (by_month.values())
        .filter(|gs| gs.len() == 1)
        .map(|gs| gs[0].amount())
        .collect();
    let bill = BILL_CATEGORIES.contains(&latest.first().category);
    let charged = !bill
        && singles.len() >= RECURRING_IN
        && singles.iter().enumerate().any(|(i, a)| {
            singles[i + 1..]
                .iter()
                .any(|b| a.currency == b.currency && near(a.minor, b.minor))
        });
    let named = gs
        .iter()
        .any(|g| g.members.iter().any(|e| e.kind == Kind::Subscription));
    if !charged && !named {
        return None;
    }
    let cadence = match charged {
        true => Some(Cadence::Monthly),
        false => cadence(&gs.iter().map(|g| g.date()).collect::<Vec<_>>()),
    };
    let now = latest.amount();
    let before = gs[..gs.len() - 1]
        .iter()
        .rev()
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
        entries: gs.iter().flat_map(|g| g.ids()).collect(),
    };
    Some((row, change))
}

/// The groups of class `wanted` due from `today` to `days` after it, soonest first, each with
/// its due date.
fn due<'a>(
    groups: &'a [Group<'a>],
    wanted: Class,
    today: NaiveDate,
    days: u64,
) -> Vec<(NaiveDate, &'a Group<'a>)> {
    let until = (today.checked_add_days(Days::new(days))).unwrap_or(NaiveDate::MAX);
    let mut listed: Vec<(NaiveDate, &Group)> = (groups.iter())
        .filter(|g| class(g.first().kind) == wanted)
        .filter_map(|g| Some((g.due()?, g)))
        .filter(|(due, _)| (today..=until).contains(due))
        .collect();
    listed.sort_by(|(a, g), (b, h)| (a, &g.key, &g.first().id).cmp(&(b, &h.key, &h.first().id)));
    listed
}

/// The summary of the month `month` is in, as of `today`, from `entries`: see the module's rules.
/// `Coverage::kept` is the number of entries and `Coverage::dropped` the groups left out of a
/// total; the sources read and failed are the store's to add (`Store::summary`).
pub fn summarize(entries: &[Entry], month: NaiveDate, today: NaiveDate) -> Summary {
    let first = first_of(month);
    let next = (first.checked_add_months(Months::new(1))).unwrap_or(NaiveDate::MAX);
    let in_month = |g: &Group| (first..next).contains(&g.date());
    let groups = groups(entries);
    let mut dropped = Vec::new();

    let mut spent: BTreeMap<Category, Sums> = BTreeMap::new();
    let mut income = Sums::default();
    for g in groups.iter().filter(|g| in_month(g)) {
        match class(g.first().kind) {
            Class::Spending => (spent.entry(g.first().category).or_default()).add(g, &mut dropped),
            Class::Income => income.add(g, &mut dropped),
            Class::Bill | Class::Renewal => {}
        }
    }

    let since = months_before(first, SUBSCRIPTION_MONTHS - 1);
    let mut payees: BTreeMap<&str, Vec<&Group>> = BTreeMap::new();
    for g in &groups {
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

    let bills = due(&groups, Class::Bill, today, DUE_WITHIN_DAYS)
        .into_iter()
        .map(|(due, g)| Bill {
            payee: g.first().payee.clone(),
            amount: g.amount(),
            due,
            entries: g.ids().collect(),
        })
        .collect();
    let renewals = due(&groups, Class::Renewal, today, RENEWALS_WITHIN_DAYS)
        .into_iter()
        .map(|(renews, g)| Renewal {
            payee: g.first().payee.clone(),
            amount: g.amount(),
            renews,
            entries: g.ids().collect(),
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
            kept: entries.len(),
            dropped,
            ..Coverage::default()
        },
    }
}

#[cfg(test)]
mod tests;
