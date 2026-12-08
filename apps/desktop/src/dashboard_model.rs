//! Presentation state for the Dashboard page: from one month's ledger `Summary` and the entries
//! its figures cite, what the page shows, with money and dates written out here. The ledger is
//! authoritative: this only adds up the summary's own figures, per currency and never converted,
//! and every figure keeps the ids of the entries behind it so the side panel can list their lines.
//!
//! Payees, quotes and reasons come from documents, mail and connected apps: untrusted text, shown
//! as data on one line (`plain`), never acted on.

use std::collections::BTreeMap;

use chrono::{Datelike, Days, NaiveDate};
use larch_agent::ledger::DUE_WITHIN_DAYS;
use larch_app::contract::{
    LedgerCadence, LedgerCategory, LedgerCoverage, LedgerCurrency, LedgerEntry, LedgerEntryId,
    LedgerMoney, LedgerOrigin, LedgerSummary, LedgerTotal,
};

/// The characters of a payee a row shows before it is cut; the side panel shows the whole name.
pub const PAYEE_CHARS: usize = 40;

/// A figure on the page, which the side panel lists the sources of. An index is into the month's
/// `Summary` list of that kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Figure {
    /// The month's spending, every category added up.
    Spent,
    /// What came in.
    Income,
    /// The subscriptions, counted.
    Subscriptions,
    /// The bills due within `DUE_WITHIN_DAYS`, counted.
    Bills,
    /// One category's spending.
    Category(LedgerCategory),
    /// `Summary::subscriptions[i]`.
    Subscription(usize),
    /// `Summary::bills[i]`.
    Bill(usize),
    /// `Summary::price_changes[i]`.
    PriceChange(usize),
    /// `Summary::renewals[i]`.
    Renewal(usize),
}

/// A headline tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tile {
    pub figure: Figure,
    pub label: String,
    /// The value in words or figures, one line per currency: never left to a colour.
    pub value: Vec<String>,
    /// Smaller lines under the value.
    pub notes: Vec<String>,
}

/// A row of a list: a bill, a price change, a renewal or a subscription.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub figure: Figure,
    /// What the row is: "Bill due", "Price change", "Renews", or a subscription's cadence.
    pub tag: String,
    /// Who it pays, on one line and cut at `PAYEE_CHARS`.
    pub payee: String,
    pub amount: String,
    /// When, or what changed.
    pub detail: String,
}

/// One category's bar in a currency.
#[derive(Clone, Debug, PartialEq)]
pub struct Bar {
    pub figure: Figure,
    pub label: &'static str,
    /// The amount, written beside the bar.
    pub amount: String,
    /// The bar's length as a share of the longest in its currency, from 0 to 1.
    pub share: f32,
}

/// The categories' bars in one currency, longest first: amounts in two currencies are never
/// drawn on one scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Breakdown {
    /// The currency's ISO code.
    pub currency: &'static str,
    pub bars: Vec<Bar>,
}

/// A source the ledger could not read, or a number it did not keep, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Note {
    /// The file, and the line when the worker cited one.
    pub source: String,
    pub reason: String,
}

/// One line behind a figure, as the side panel lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRow {
    /// The file's name, or the connected app's id.
    pub file: String,
    /// Where in it: "Page 2, line 14", "Message <id>, line 3".
    pub place: String,
    /// The line as Rust copied it from the source.
    pub quote: String,
    /// The entry the line shows: "$15.99 · Nov 28 · Quillfeather Streaming".
    pub entry: String,
}

/// The side panel: a figure, its value and the lines it rests on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Panel {
    /// The figure's name, or the whole payee.
    pub title: String,
    /// The figure, one line per currency.
    pub value: Vec<String>,
    /// What else its tile or row says: a monthly total, a due date, what a price was.
    pub notes: Vec<String>,
    pub rows: Vec<SourceRow>,
    /// Entries the figure names that are not among those loaded, said rather than left out.
    pub missing: usize,
}

/// One month as the page shows it.
#[derive(Clone, Debug)]
pub struct View {
    /// "As of Nov 30, 2026".
    pub as_of: String,
    pub tiles: Vec<Tile>,
    pub price_changes: Vec<Row>,
    /// Soonest due first.
    pub bills: Vec<Row>,
    /// Soonest first.
    pub renewals: Vec<Row>,
    pub subscriptions: Vec<Row>,
    pub categories: Vec<Breakdown>,
    /// "41 documents read, 2 could not be read, 3 numbers dropped".
    pub coverage: String,
    pub unread: Vec<Note>,
    pub dropped: Vec<Note>,
    summary: LedgerSummary,
    entries: BTreeMap<LedgerEntryId, LedgerEntry>,
}

impl View {
    /// The page for `summary`, whose figures' sources are looked up in `entries`.
    pub fn new(summary: LedgerSummary, entries: Vec<LedgerEntry>) -> View {
        let year = summary.as_of.year();
        let row = |figure, tag: String, payee: &str, amount: String, detail: String| Row {
            figure,
            tag,
            payee: cut(&plain(payee), PAYEE_CHARS),
            amount,
            detail,
        };
        let price_changes = (summary.price_changes.iter().enumerate())
            .map(|(i, p)| {
                row(
                    Figure::PriceChange(i),
                    "Price change".into(),
                    &p.payee,
                    money(&p.now),
                    change(&p.was, &p.now),
                )
            })
            .collect();
        let mut bills: Vec<_> = summary.bills.iter().enumerate().collect();
        bills.sort_by_key(|(i, b)| (b.due, *i));
        let bills = (bills.into_iter())
            .map(|(i, b)| {
                let when = format!("Due {}, {}", day(b.due, year), until(b.due, summary.as_of));
                row(
                    Figure::Bill(i),
                    "Bill due".into(),
                    &b.payee,
                    money(&b.amount),
                    when,
                )
            })
            .collect();
        let mut renewals: Vec<_> = summary.renewals.iter().enumerate().collect();
        renewals.sort_by_key(|(i, r)| (r.renews, *i));
        let renewals = (renewals.into_iter())
            .map(|(i, r)| {
                let when = format!(
                    "Renews {}, {}",
                    day(r.renews, year),
                    until(r.renews, summary.as_of)
                );
                row(
                    Figure::Renewal(i),
                    "Renews".into(),
                    &r.payee,
                    money(&r.amount),
                    when,
                )
            })
            .collect();
        let subscriptions = (summary.subscriptions.iter().enumerate())
            .map(|(i, s)| {
                row(
                    Figure::Subscription(i),
                    cadence(s.cadence).into(),
                    &s.payee,
                    money(&s.amount),
                    format!("Last charged {}", day(s.last_seen, year)),
                )
            })
            .collect();
        let unread = (summary.coverage.failed.iter())
            .map(|u| Note {
                source: origin_label(&u.origin),
                reason: plain(&u.reason),
            })
            .collect();
        let dropped = (summary.coverage.dropped.iter())
            .map(|d| Note {
                source: match d.line {
                    Some(line) => format!("{}, line {line}", origin_label(&d.origin)),
                    None => origin_label(&d.origin),
                },
                reason: plain(&d.reason),
            })
            .collect();
        View {
            as_of: format!("As of {}", summary.as_of.format("%b %-d, %Y")),
            tiles: tiles(&summary),
            price_changes,
            bills,
            renewals,
            subscriptions,
            categories: categories(&summary),
            coverage: coverage_line(&summary.coverage),
            unread,
            dropped,
            entries: entries.into_iter().map(|e| (e.id.clone(), e)).collect(),
            summary,
        }
    }

    /// The month has no figure to show: nothing spent, received, due, renewing or charging again.
    pub fn is_empty(&self) -> bool {
        let s = &self.summary;
        let none = |t: &LedgerTotal| t.amounts.is_empty() && t.entries.is_empty();
        s.spent.values().all(none)
            && none(&s.income)
            && s.subscriptions.is_empty()
            && s.bills.is_empty()
            && s.price_changes.is_empty()
            && s.renewals.is_empty()
    }

    /// The side panel for `figure`; none when the month has no such figure.
    pub fn panel(&self, figure: Figure) -> Option<Panel> {
        let s = &self.summary;
        let (title, value, notes, ids): (String, Vec<String>, Vec<String>, Vec<&LedgerEntryId>) =
            match figure {
                Figure::Spent | Figure::Income | Figure::Subscriptions | Figure::Bills => {
                    let t = self.tiles.iter().find(|t| t.figure == figure)?;
                    let ids = match figure {
                        Figure::Spent => s.spent.values().flat_map(|t| &t.entries).collect(),
                        Figure::Income => s.income.entries.iter().collect(),
                        Figure::Subscriptions => {
                            s.subscriptions.iter().flat_map(|x| &x.entries).collect()
                        }
                        _ => s.bills.iter().flat_map(|x| &x.entries).collect(),
                    };
                    (t.label.clone(), t.value.clone(), t.notes.clone(), ids)
                }
                Figure::Category(c) => {
                    let total = s.spent.get(&c)?;
                    let value = total.amounts.iter().map(money).collect();
                    let ids = total.entries.iter().collect();
                    (category_name(c).into(), value, vec![], ids)
                }
                Figure::Subscription(_)
                | Figure::Bill(_)
                | Figure::PriceChange(_)
                | Figure::Renewal(_) => {
                    let (payee, ids) = match figure {
                        Figure::Subscription(i) => {
                            s.subscriptions.get(i).map(|x| (&x.payee, &x.entries))
                        }
                        Figure::Bill(i) => s.bills.get(i).map(|x| (&x.payee, &x.entries)),
                        Figure::PriceChange(i) => {
                            s.price_changes.get(i).map(|x| (&x.payee, &x.entries))
                        }
                        Figure::Renewal(i) => s.renewals.get(i).map(|x| (&x.payee, &x.entries)),
                        _ => None,
                    }?;
                    // The row already says the sum and when; the panel adds the whole payee.
                    let row = (self.price_changes.iter())
                        .chain(&self.bills)
                        .chain(&self.renewals)
                        .chain(&self.subscriptions)
                        .find(|r| r.figure == figure)?;
                    let notes = match figure {
                        Figure::Subscription(_) => vec![row.tag.clone(), row.detail.clone()],
                        _ => vec![row.detail.clone()],
                    };
                    (
                        plain(payee),
                        vec![row.amount.clone()],
                        notes,
                        ids.iter().collect(),
                    )
                }
            };
        let mut seen = std::collections::BTreeSet::new();
        let ids: Vec<&LedgerEntryId> = ids.into_iter().filter(|id| seen.insert(*id)).collect();
        let rows: Vec<SourceRow> = (ids.iter())
            .filter_map(|id| self.entries.get(*id))
            .map(|e| source_row(e, s.as_of.year()))
            .collect();
        Some(Panel {
            title,
            value,
            notes,
            missing: ids.len() - rows.len(),
            rows,
        })
    }
}

/// Where one month's summary stands.
#[derive(Clone, Debug)]
pub enum Load {
    /// Asked for and not answered yet.
    Loading,
    /// The month could not be shown, in words the page says.
    Failed(String),
    /// The month's page.
    Ready(Box<View>),
}

/// What the page body shows for the month on screen.
#[derive(Debug)]
pub enum Screen<'a> {
    Loading,
    Failed(&'a str),
    /// No month at all, or a month with no figures: its sources, when there is a month, still
    /// say what was read and what was not.
    Empty(Option<&'a View>),
    Ready(&'a View),
}

/// The Dashboard's months, the one on screen and the figure whose sources are open.
#[derive(Debug, Default)]
pub struct Model {
    /// Each month by its first day, oldest first.
    months: Vec<(NaiveDate, Load)>,
    /// The month on screen, an index into `months`.
    at: usize,
    picked: Option<Figure>,
}

impl Model {
    /// Sets the month `month` falls in to `load`, adding it if new. The month on screen stays on
    /// screen; if `load` replaces it, its panel closes, as its figures may now be others.
    pub fn set(&mut self, month: NaiveDate, load: Load) {
        let month = first_day(month);
        let shown = self.month();
        match self.months.binary_search_by_key(&month, |m| m.0) {
            Ok(i) => self.months[i].1 = load,
            Err(i) => self.months.insert(i, (month, load)),
        }
        match shown {
            Some(m) if m == month => self.picked = None,
            Some(m) => self.at = self.months.iter().position(|x| x.0 == m).unwrap_or(0),
            None => self.at = 0,
        }
    }

    /// Shows the newest month.
    pub fn show_latest(&mut self) {
        self.at = self.months.len().saturating_sub(1);
        self.picked = None;
    }

    /// The month on screen, as its first day.
    pub fn month(&self) -> Option<NaiveDate> {
        self.months.get(self.at).map(|m| m.0)
    }

    /// The month before the one on screen, if the page has it.
    pub fn earlier(&self) -> Option<NaiveDate> {
        self.at
            .checked_sub(1)
            .and_then(|i| self.months.get(i))
            .map(|m| m.0)
    }

    /// The month after the one on screen, if the page has it.
    pub fn later(&self) -> Option<NaiveDate> {
        self.months.get(self.at + 1).map(|m| m.0)
    }

    /// Moves to the month before (`later` false) or after the one on screen, closing the panel;
    /// false at the end of the months.
    pub fn step(&mut self, later: bool) -> bool {
        let to = if later { self.later() } else { self.earlier() };
        let Some(to) = to else {
            return false;
        };
        self.at = self
            .months
            .iter()
            .position(|m| m.0 == to)
            .unwrap_or(self.at);
        self.picked = None;
        true
    }

    /// The month's name, or the page's own before there is a month.
    pub fn title(&self) -> String {
        self.month().map_or("Dashboard".into(), month_title)
    }

    /// What the body shows.
    pub fn screen(&self) -> Screen<'_> {
        match self.months.get(self.at).map(|m| &m.1) {
            None => Screen::Empty(None),
            Some(Load::Loading) => Screen::Loading,
            Some(Load::Failed(why)) => Screen::Failed(why),
            Some(Load::Ready(view)) if view.is_empty() => Screen::Empty(Some(view)),
            Some(Load::Ready(view)) => Screen::Ready(view),
        }
    }

    /// Opens `figure`'s sources, or closes them if they are open.
    pub fn pick(&mut self, figure: Figure) {
        self.picked = (self.picked != Some(figure)).then_some(figure);
    }

    /// The figure whose sources are open.
    pub fn picked(&self) -> Option<Figure> {
        self.picked
    }

    /// Closes the side panel.
    pub fn close(&mut self) {
        self.picked = None;
    }

    /// The side panel, while a figure of the month on screen is picked.
    pub fn panel(&self) -> Option<Panel> {
        match self.screen() {
            Screen::Ready(view) => view.panel(self.picked?),
            _ => None,
        }
    }
}

/// The headline tiles: spent, income, subscriptions and bills due.
fn tiles(s: &LedgerSummary) -> Vec<Tile> {
    let spent = sums(s.spent.values().flat_map(|t| &t.amounts));
    let categories = s.spent.values().filter(|t| !t.amounts.is_empty()).count();
    let bills = sums(s.bills.iter().map(|b| &b.amount));
    let (monthly, unknown) = monthly(s);
    let by = s
        .as_of
        .checked_add_days(Days::new(DUE_WITHIN_DAYS))
        .map_or(format!("in the next {DUE_WITHIN_DAYS} days"), |d| {
            format!("by {}", day(d, s.as_of.year()))
        });
    let count = |n: usize| if n == 0 { "None".into() } else { n.to_string() };
    vec![
        Tile {
            figure: Figure::Spent,
            label: format!("Spent in {}", s.month.format("%B")),
            value: or(spent, "Nothing spent"),
            notes: match categories {
                0 => vec![],
                1 => vec!["In 1 category".into()],
                n => vec![format!("In {n} categories")],
            },
        },
        Tile {
            figure: Figure::Income,
            label: "Income".into(),
            value: or(
                s.income.amounts.iter().map(money).collect(),
                "None recorded",
            ),
            notes: vec![],
        },
        Tile {
            figure: Figure::Subscriptions,
            label: "Subscriptions".into(),
            value: vec![count(s.subscriptions.len())],
            notes: (monthly.into_iter())
                .chain((unknown > 0).then(|| match unknown {
                    1 => "1 not counted: how often it charges is not known yet".into(),
                    n => format!("{n} not counted: how often they charge is not known yet"),
                }))
                .collect(),
        },
        Tile {
            figure: Figure::Bills,
            label: format!("Bills due in {DUE_WITHIN_DAYS} days"),
            value: vec![count(s.bills.len())],
            notes: match bills.is_empty() {
                true => vec![format!("Nothing due {by}")],
                false => bills.into_iter().map(|b| format!("{b} in all")).collect(),
            },
        },
    ]
}

/// `lines`, or `none` alone when there are none.
fn or(lines: Vec<String>, none: &str) -> Vec<String> {
    match lines.is_empty() {
        true => vec![none.into()],
        false => lines,
    }
}

/// The subscriptions' cost a month in each currency ("$64.98 a month", "about $21.67 a month" when
/// a weekly or quarterly charge does not split into whole cents), and how many have no cadence
/// yet to count them by.
fn monthly(s: &LedgerSummary) -> (Vec<String>, usize) {
    // A year's charges, so each subscription is spread over twelve months with one rounding.
    let mut year: BTreeMap<LedgerCurrency, Option<i128>> = BTreeMap::new();
    let mut unknown = 0;
    for x in &s.subscriptions {
        let times: i128 = match x.cadence {
            Some(LedgerCadence::Weekly) => 52,
            Some(LedgerCadence::Monthly) => 12,
            Some(LedgerCadence::Quarterly) => 4,
            Some(LedgerCadence::Yearly) => 1,
            None => {
                unknown += 1;
                continue;
            }
        };
        let sum = year.entry(x.amount.currency).or_insert(Some(0));
        *sum = sum.and_then(|n| n.checked_add(i128::from(x.amount.minor) * times));
    }
    let lines = (year.into_iter())
        .map(|(currency, sum)| {
            let Some(sum) = sum else {
                return format!("{} too large to add up", currency.code());
            };
            // Half a minor unit rounds away from zero; `/` cuts toward it.
            let half = if sum < 0 { -6 } else { 6 };
            let minor = (sum + half) / 12;
            let about = if sum % 12 == 0 { "" } else { "about " };
            match i64::try_from(minor) {
                Ok(minor) => format!("{about}{} a month", money(&LedgerMoney { minor, currency })),
                Err(_) => format!("{} too large to add up", currency.code()),
            }
        })
        .collect();
    (lines, unknown)
}

/// `amounts` added up per currency, in code order: one line each, never converted.
fn sums<'a>(amounts: impl IntoIterator<Item = &'a LedgerMoney>) -> Vec<String> {
    let mut by: BTreeMap<LedgerCurrency, Option<i64>> = BTreeMap::new();
    for m in amounts {
        let sum = by.entry(m.currency).or_insert(Some(0));
        *sum = sum.and_then(|n| n.checked_add(m.minor));
    }
    (by.into_iter())
        .map(|(currency, sum)| match sum {
            Some(minor) => money(&LedgerMoney { minor, currency }),
            None => format!("{} too large to add up", currency.code()),
        })
        .collect()
}

/// The spending bars, one group per currency in code order, longest bar first.
fn categories(s: &LedgerSummary) -> Vec<Breakdown> {
    let mut by: BTreeMap<LedgerCurrency, Vec<(LedgerCategory, &LedgerMoney)>> = BTreeMap::new();
    for (c, total) in &s.spent {
        for m in &total.amounts {
            by.entry(m.currency).or_default().push((*c, m));
        }
    }
    (by.into_iter())
        .map(|(currency, mut amounts)| {
            amounts.sort_by_key(|(c, m)| (std::cmp::Reverse(m.minor), *c));
            let most = amounts.iter().map(|(_, m)| m.minor).max().unwrap_or(0);
            Breakdown {
                currency: currency.code(),
                bars: (amounts.into_iter())
                    .map(|(c, m)| Bar {
                        figure: Figure::Category(c),
                        label: category_name(c),
                        amount: money(m),
                        // A length to draw, not a sum: a float is fine here.
                        share: if most > 0 {
                            (m.minor.max(0) as f64 / most as f64) as f32
                        } else {
                            0.
                        },
                    })
                    .collect(),
            }
        })
        .collect()
}

/// A sum as the ledger writes it ("$1,850.00", "-€12.50", "JPY 1,850"), which `Money::parse`
/// reads back: never rounded.
pub fn money(m: &LedgerMoney) -> String {
    m.to_string()
}

/// What a price change did: "Was $15.99, up $2.00"; in another currency, only what it was.
fn change(was: &LedgerMoney, now: &LedgerMoney) -> String {
    let by = (was.currency == now.currency)
        .then(|| now.minor.checked_sub(was.minor))
        .flatten();
    match by {
        Some(d) if d > 0 => format!(
            "Was {}, up {}",
            money(was),
            money(&LedgerMoney { minor: d, ..*now })
        ),
        Some(d) if d < 0 => match d.checked_neg() {
            Some(d) => format!(
                "Was {}, down {}",
                money(was),
                money(&LedgerMoney { minor: d, ..*now })
            ),
            None => format!("Was {}", money(was)),
        },
        _ => format!("Was {}", money(was)),
    }
}

/// How often a subscription charges, as its row's tag.
fn cadence(c: Option<LedgerCadence>) -> &'static str {
    match c {
        Some(LedgerCadence::Weekly) => "Weekly",
        Some(LedgerCadence::Monthly) => "Monthly",
        Some(LedgerCadence::Quarterly) => "Every 3 months",
        Some(LedgerCadence::Yearly) => "Yearly",
        None => "How often: not known yet",
    }
}

/// A category's name on the page.
pub fn category_name(c: LedgerCategory) -> &'static str {
    match c {
        LedgerCategory::Housing => "Housing",
        LedgerCategory::Utilities => "Utilities",
        LedgerCategory::Food => "Food",
        LedgerCategory::Transport => "Transport",
        LedgerCategory::Insurance => "Insurance",
        LedgerCategory::Health => "Health",
        LedgerCategory::Subscriptions => "Subscriptions",
        LedgerCategory::Income => "Income",
        LedgerCategory::Other => "Other",
    }
}

/// How much of the month the figures rest on: "41 documents read, 2 could not be read, 3 numbers
/// dropped". A part with nothing in it is left out, but the documents read are always said.
pub fn coverage_line(c: &LedgerCoverage) -> String {
    let mut parts = vec![match c.read {
        0 => "No documents read".to_owned(),
        1 => "1 document read".into(),
        n => format!("{n} documents read"),
    }];
    if !c.failed.is_empty() {
        parts.push(format!("{} could not be read", c.failed.len()));
    }
    match c.dropped.len() {
        0 => {}
        1 => parts.push("1 number dropped".into()),
        n => parts.push(format!("{n} numbers dropped")),
    }
    parts.join(", ")
}

/// A month's name: "November 2026".
pub fn month_title(month: NaiveDate) -> String {
    month.format("%B %Y").to_string()
}

/// A day, with its year only when it is not `year`: "Dec 14", "Jan 3, 2027".
fn day(d: NaiveDate, year: i32) -> String {
    if d.year() == year {
        d.format("%b %-d").to_string()
    } else {
        d.format("%b %-d, %Y").to_string()
    }
}

/// How far `d` is from `from`: "today", "tomorrow", "in 6 days", "2 days ago".
fn until(d: NaiveDate, from: NaiveDate) -> String {
    match (d - from).num_days() {
        0 => "today".into(),
        1 => "tomorrow".into(),
        -1 => "yesterday".into(),
        n if n > 1 => format!("in {n} days"),
        n => format!("{} days ago", n.unsigned_abs()),
    }
}

/// The first day of `d`'s month.
fn first_day(d: NaiveDate) -> NaiveDate {
    d.with_day(1).unwrap_or(d)
}

/// A source's name and the parts of its place before the line, for the side panel.
fn origin_parts(o: &LedgerOrigin) -> (String, Option<String>) {
    let name = |p: &std::path::Path| {
        plain(
            &p.file_name()
                .map_or(p.to_string_lossy(), |n| n.to_string_lossy()),
        )
    };
    match o {
        LedgerOrigin::File { path } => (name(path), None),
        LedgerOrigin::Mail { file, message_id } => {
            (name(file), Some(format!("message {}", plain(message_id))))
        }
        LedgerOrigin::Connection { server_id, item_id } => {
            (plain(server_id), Some(format!("item {}", plain(item_id))))
        }
    }
}

/// A source on one line: "inbox.mbox, message <a1@example.invalid>".
fn origin_label(o: &LedgerOrigin) -> String {
    match origin_parts(o) {
        (name, Some(within)) => format!("{name}, {within}"),
        (name, None) => name,
    }
}

/// The side panel's row for one entry.
fn source_row(e: &LedgerEntry, year: i32) -> SourceRow {
    let (file, within) = origin_parts(&e.source.origin);
    let place: Vec<String> = (within.into_iter())
        .chain(e.source.page.map(|p| format!("page {p}")))
        .chain([format!("line {}", e.source.line)])
        .collect();
    let mut place = place.join(", ");
    if let Some(first) = place.get(..1) {
        place = first.to_uppercase() + &place[1..];
    }
    SourceRow {
        file,
        place,
        quote: plain(&e.source.quote),
        entry: format!(
            "{} · {} · {}",
            money(&e.amount),
            day(e.date, year),
            cut(&plain(&e.payee), PAYEE_CHARS)
        ),
    }
}

/// Untrusted text on one line: each run of blanks or line breaks one space, and control and
/// direction-changing characters dropped, so a quote cannot draw its digits in another order.
pub fn plain(text: &str) -> String {
    let bidi = |c: char| matches!(c, '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}');
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| !c.is_control() && !bidi(*c))
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// `text` cut to `n` characters, the last an ellipsis, if it is longer.
pub fn cut(text: &str, n: usize) -> String {
    if text.chars().count() <= n {
        return text.into();
    }
    let kept: String = text.chars().take(n.saturating_sub(1)).collect();
    format!("{}…", kept.trim_end())
}

#[cfg(test)]
#[path = "dashboard_model_tests.rs"]
mod tests;
