//! Presentation state for the Dashboard: what the page shows of one month of the money ledger
//! (`LedgerSummary`), with every sum and date written out here. The ledger is authoritative and
//! adds the month up; this only groups, words and orders what it gives, and keeps which entries
//! stand behind each figure so the page can show their sources.
//!
//! Payees, quotes, file names and reasons come from documents, mail and connected apps: untrusted
//! text, shown as data and never acted on. Control and direction-override characters are taken out
//! (`clean`, `line`) before the page draws any of it, so a line cannot break the layout or reorder
//! what sits beside it.

use std::collections::{BTreeMap, HashMap, HashSet};

use chrono::{Datelike, NaiveDate};
use larch_agent::ledger::DUE_WITHIN_DAYS;
use larch_app::contract::{
    LedgerCadence, LedgerCategory, LedgerCurrency, LedgerEntry, LedgerEntryId, LedgerMoney,
    LedgerOrigin, LedgerSummary, LedgerTotal,
};
use unicode_segmentation::UnicodeSegmentation;

/// Characters of a payee a row shows before it is cut; the source panel shows the whole name.
pub const PAYEE_MAX: usize = 40;

/// One of the four headline tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TileKind {
    /// What the month's spending adds up to.
    Spent,
    /// What came in.
    Income,
    /// How many subscriptions, and what they cost a month.
    Subscriptions,
    /// The bills due within `DUE_WITHIN_DAYS`.
    Bills,
}

/// A number on the page that can be selected to list the entries behind it. A row's figure is its
/// place in its list of the month's `View`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Figure {
    /// A headline tile.
    Tile(TileKind),
    /// A row of `View::price_changes`.
    PriceChange(usize),
    /// A row of `View::bills`.
    Bill(usize),
    /// A row of `View::subscriptions`.
    Subscription(usize),
    /// A row of `View::renewals`.
    Renewal(usize),
    /// A category's spending.
    Category(LedgerCategory),
    /// The coverage line: its panel lists what was not read and what was dropped.
    Coverage,
}

/// A headline tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tile {
    /// What selecting it opens.
    pub figure: Figure,
    /// "Spent in November".
    pub label: String,
    /// The value, one line per currency ("$1,234.56", "€80.00"), or the words for none.
    pub values: Vec<String>,
    /// A line under the value: "4 subscriptions".
    pub note: Option<String>,
}

/// A row of a list: a subscription, a bill, a price change or a renewal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// What selecting it opens.
    pub figure: Figure,
    /// The payee, cut to `PAYEE_MAX` characters.
    pub payee: String,
    /// The payee whole, for the source panel.
    pub full: String,
    /// The amount: "$84.20", "$15.49 a month".
    pub amount: String,
    /// What else the row says, in words: "Due Dec 12 · in 4 days", "Was $12.99 · up $2.50".
    pub detail: String,
}

/// A bar of the category breakdown: one currency's spending in one category.
#[derive(Clone, Debug, PartialEq)]
pub struct Bar {
    /// The currency's ISO code, said beside a bar when spending is in more than one.
    pub currency: &'static str,
    /// The amount, written beside the bar.
    pub amount: String,
    /// Its length, as a share of the largest category in the same currency: 0 to 1.
    pub share: f32,
}

/// A category's line in the breakdown.
#[derive(Clone, Debug, PartialEq)]
pub struct CategoryRow {
    /// What selecting it opens.
    pub figure: Figure,
    /// The category's name: "Housing".
    pub name: &'static str,
    /// One bar per currency, in code order.
    pub bars: Vec<Bar>,
}

/// A line of the source panel: an entry and the line it stands on, or a source left out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRow {
    /// What the row is: "Riverside Power · $84.20 · Nov 3", or "Could not be read".
    pub what: String,
    /// The file's name, the mail file's, or the connected app's.
    pub file: String,
    /// Where in it: "page 2, line 14"; empty when there is nothing more to say.
    pub place: String,
    /// The line as Rust copied it from the source.
    pub quote: Option<String>,
    /// Why it was left out, for a source not read or a number dropped.
    pub why: Option<String>,
}

/// The source panel of a selected figure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Panel {
    /// What the figure is: "Spent in November", a payee, "Food".
    pub title: String,
    /// The figure's value, as the page writes it.
    pub value: Vec<String>,
    /// Its sources, one per entry, in the ledger's order.
    pub rows: Vec<SourceRow>,
    /// What the panel says when `rows` is empty.
    pub none: &'static str,
}

/// One month as the page shows it, made once from the ledger's `Summary` and its entries.
#[derive(Clone, Debug)]
pub struct View {
    /// The month, as its first day.
    pub month: NaiveDate,
    /// "Made Nov 28, 2026".
    pub as_of: String,
    /// Spent, income, subscriptions, bills, in that order.
    pub tiles: Vec<Tile>,
    /// Payees whose recurring amount changed, by payee.
    pub price_changes: Vec<Row>,
    /// Bills due within `DUE_WITHIN_DAYS`, soonest first.
    pub bills: Vec<Row>,
    /// Subscriptions, by payee.
    pub subscriptions: Vec<Row>,
    /// Plans and policies that renew, soonest first.
    pub renewals: Vec<Row>,
    /// Spending by category, largest first.
    pub categories: Vec<CategoryRow>,
    /// Spending is in more than one currency, so each bar compares within its own.
    pub mixed: bool,
    /// "41 documents read, 2 could not be read, 3 numbers dropped".
    pub coverage: String,
    /// The sources not read and the numbers dropped, with why.
    pub left_out: Vec<SourceRow>,
    /// Each figure's entry ids.
    behind: HashMap<Figure, Vec<LedgerEntryId>>,
    /// The month's entries, by id.
    entries: HashMap<LedgerEntryId, LedgerEntry>,
}

impl View {
    /// The page's view of `summary`, whose figures' entries are among `entries`.
    pub fn of(summary: &LedgerSummary, entries: &[LedgerEntry]) -> View {
        let as_of = summary.as_of;
        let month_name = summary.month.format("%B").to_string();
        let mut behind = HashMap::new();

        let mut price_changes: Vec<_> = summary.price_changes.iter().collect();
        price_changes.sort_by_key(|p| clean(&p.payee).to_lowercase());
        let price_changes = (price_changes.into_iter().enumerate())
            .map(|(i, p)| {
                let figure = Figure::PriceChange(i);
                behind.insert(figure, ids(p.entries.iter()));
                row(figure, &p.payee, p.now.to_string(), change(p.was, p.now))
            })
            .collect();

        let mut bills: Vec<_> = summary.bills.iter().collect();
        bills.sort_by_key(|b| (b.due, clean(&b.payee).to_lowercase()));
        let next_bill = bills.first().map(|b| (clean(&b.payee), b.due));
        let bills: Vec<Row> = (bills.into_iter().enumerate())
            .map(|(i, b)| {
                let figure = Figure::Bill(i);
                behind.insert(figure, ids(b.entries.iter()));
                let detail = format!("Due {} · {}", day(b.due, as_of), until(b.due, as_of));
                row(figure, &b.payee, b.amount.to_string(), detail)
            })
            .collect();

        let mut subscriptions: Vec<_> = summary.subscriptions.iter().collect();
        subscriptions.sort_by_key(|s| clean(&s.payee).to_lowercase());
        let subscriptions: Vec<Row> = (subscriptions.into_iter().enumerate())
            .map(|(i, s)| {
                let figure = Figure::Subscription(i);
                behind.insert(figure, ids(s.entries.iter()));
                let last = format!("Last charged {}", day(s.last_seen, as_of));
                let (amount, detail) = match s.cadence {
                    Some(c) => (format!("{} {}", s.amount, every(c)), last),
                    None => (
                        s.amount.to_string(),
                        format!("{last} · how often is not known yet"),
                    ),
                };
                row(figure, &s.payee, amount, detail)
            })
            .collect();

        let mut renewals: Vec<_> = summary.renewals.iter().collect();
        renewals.sort_by_key(|r| (r.renews, clean(&r.payee).to_lowercase()));
        let renewals = (renewals.into_iter().enumerate())
            .map(|(i, r)| {
                let figure = Figure::Renewal(i);
                behind.insert(figure, ids(r.entries.iter()));
                let detail = format!(
                    "Renews {} · {}",
                    day(r.renews, as_of),
                    until(r.renews, as_of)
                );
                row(figure, &r.payee, r.amount.to_string(), detail)
            })
            .collect();

        // The breakdown: a bar's length compares it with the largest category in its currency.
        let mut largest: BTreeMap<&str, i64> = BTreeMap::new();
        for total in summary.spent.values() {
            for m in &total.amounts {
                let top = largest.entry(m.currency.code()).or_insert(0);
                *top = (*top).max(m.minor);
            }
        }
        let mut categories: Vec<(f32, CategoryRow)> = (summary.spent.iter())
            .map(|(&category, total)| {
                let figure = Figure::Category(category);
                behind.insert(figure, ids(total.entries.iter()));
                let bars: Vec<Bar> = (sorted(&total.amounts).into_iter())
                    .map(|m| Bar {
                        currency: m.currency.code(),
                        amount: m.to_string(),
                        share: share(
                            m.minor,
                            largest.get(m.currency.code()).copied().unwrap_or(0),
                        ),
                    })
                    .collect();
                let top = bars.iter().map(|b| b.share).fold(0., f32::max);
                let name = category_name(category);
                (top, CategoryRow { figure, name, bars })
            })
            .collect();
        // Largest first; equal ones in the ledger's category order, which the map keeps.
        categories.sort_by(|a, b| b.0.total_cmp(&a.0));
        let categories = categories.into_iter().map(|(_, c)| c).collect();

        // The tiles, each over every entry of its lists.
        let spent_ids = ids(summary.spent.values().flat_map(|t| &t.entries));
        let spent = add_up(summary.spent.values().flat_map(|t| &t.amounts).copied());
        let mixed = spent.as_ref().is_ok_and(|s| s.len() > 1);
        behind.insert(Figure::Tile(TileKind::Spent), spent_ids);
        let spent = Tile {
            figure: Figure::Tile(TileKind::Spent),
            label: format!("Spent in {month_name}"),
            values: sums(spent, "Nothing spent"),
            note: (!summary.spent.is_empty())
                .then(|| count(summary.spent.len(), "category", "categories")),
        };

        behind.insert(
            Figure::Tile(TileKind::Income),
            ids(summary.income.entries.iter()),
        );
        let income = Tile {
            figure: Figure::Tile(TileKind::Income),
            label: format!("Income in {month_name}"),
            values: total_values(&summary.income, "Nothing received"),
            note: None,
        };

        behind.insert(
            Figure::Tile(TileKind::Subscriptions),
            ids(summary.subscriptions.iter().flat_map(|s| &s.entries)),
        );
        let unknown = (summary.subscriptions.iter())
            .filter(|s| s.cadence.is_none())
            .count();
        let monthly = (summary.subscriptions.iter())
            .filter_map(|s| Some((s.amount, s.cadence?)))
            .map(|(m, c)| per_month(m, c).ok_or(()))
            .collect::<Result<Vec<_>, ()>>()
            .and_then(|v| add_up(v.into_iter()));
        let n = summary.subscriptions.len();
        let mut note = (n > 0).then(|| count(n, "subscription", "subscriptions"));
        if unknown > 0
            && let Some(note) = &mut note
        {
            note.push_str(&format!(" · {unknown} not counted, cadence not known yet"));
        }
        let subs = Tile {
            figure: Figure::Tile(TileKind::Subscriptions),
            label: "Subscriptions a month".into(),
            values: if n == 0 {
                vec!["None".into()]
            } else {
                sums(monthly, "Not known")
            },
            note,
        };

        behind.insert(
            Figure::Tile(TileKind::Bills),
            ids(summary.bills.iter().flat_map(|b| &b.entries)),
        );
        let due_by = as_of.checked_add_days(chrono::Days::new(DUE_WITHIN_DAYS));
        let bills_tile = Tile {
            figure: Figure::Tile(TileKind::Bills),
            label: format!("Bills due in {DUE_WITHIN_DAYS} days"),
            values: sums(add_up(summary.bills.iter().map(|b| b.amount)), "None due"),
            note: Some(match &next_bill {
                None => match due_by {
                    Some(by) => format!("Nothing due by {}", day(by, as_of)),
                    None => "Nothing due".into(),
                },
                Some((payee, due)) => format!(
                    "{} · next {}, {}",
                    count(summary.bills.len(), "bill", "bills"),
                    cut(payee, PAYEE_MAX),
                    day(*due, as_of)
                ),
            }),
        };

        let coverage = &summary.coverage;
        let left_out = (coverage.failed.iter())
            .map(|u| {
                let (file, place) = origin(&u.origin);
                SourceRow {
                    what: "Could not be read".into(),
                    file,
                    place,
                    quote: None,
                    why: Some(clean(&u.reason)),
                }
            })
            .chain(coverage.dropped.iter().map(|d| {
                let (file, mut place) = origin(&d.origin);
                if let Some(line) = d.line {
                    place = join([place, format!("line {line}")]);
                }
                SourceRow {
                    what: "Number dropped".into(),
                    file,
                    place,
                    quote: None,
                    why: Some(clean(&d.reason)),
                }
            }))
            .collect();

        View {
            month: summary.month,
            as_of: format!("Made {}", summary.as_of.format("%b %-d, %Y")),
            tiles: vec![spent, income, subs, bills_tile],
            price_changes,
            bills,
            subscriptions,
            renewals,
            categories,
            mixed,
            coverage: coverage_line(coverage.read, coverage.failed.len(), coverage.dropped.len()),
            left_out,
            behind,
            entries: entries.iter().map(|e| (e.id.clone(), e.clone())).collect(),
        }
    }

    /// The month shows nothing: no spending, income, subscriptions, bills, price changes or
    /// renewals. Its coverage may still say what was read.
    pub fn is_empty(&self) -> bool {
        self.categories.is_empty()
            && (self.behind.get(&Figure::Tile(TileKind::Income))).is_none_or(Vec::is_empty)
            && self.subscriptions.is_empty()
            && self.bills.is_empty()
            && self.price_changes.is_empty()
            && self.renewals.is_empty()
    }

    /// Every figure, in the page's order: the tiles, the price changes and bills, the
    /// subscriptions, the renewals, the categories and the coverage line. An empty month draws
    /// only its coverage line.
    pub fn figures(&self) -> Vec<Figure> {
        if self.is_empty() {
            return vec![Figure::Coverage];
        }
        let rows = |rows: &[Row]| rows.iter().map(|r| r.figure).collect::<Vec<_>>();
        (self.tiles.iter().map(|t| t.figure))
            .chain(rows(&self.price_changes))
            .chain(rows(&self.bills))
            .chain(rows(&self.subscriptions))
            .chain(rows(&self.renewals))
            .chain(self.categories.iter().map(|c| c.figure))
            .chain([Figure::Coverage])
            .collect()
    }

    /// The source panel of `figure`, if the month has it.
    pub fn panel(&self, figure: Figure) -> Option<Panel> {
        let list = |rows: &[Row], i: usize| {
            rows.get(i)
                .map(|r| (r.full.clone(), vec![r.amount.clone(), r.detail.clone()]))
        };
        let (title, value) = match figure {
            Figure::Tile(kind) => {
                let t = self.tiles.iter().find(|t| t.figure == Figure::Tile(kind))?;
                let mut value = t.values.clone();
                value.extend(t.note.clone());
                (t.label.clone(), value)
            }
            Figure::PriceChange(i) => list(&self.price_changes, i)?,
            Figure::Bill(i) => list(&self.bills, i)?,
            Figure::Subscription(i) => list(&self.subscriptions, i)?,
            Figure::Renewal(i) => list(&self.renewals, i)?,
            Figure::Category(_) => {
                let row = self.categories.iter().find(|r| r.figure == figure)?;
                (
                    row.name.to_owned(),
                    row.bars.iter().map(|b| b.amount.clone()).collect(),
                )
            }
            Figure::Coverage => {
                return Some(Panel {
                    title: "What was read".into(),
                    value: vec![self.coverage.clone()],
                    rows: self.left_out.clone(),
                    none: "Nothing was left out.",
                });
            }
        };
        let rows = (self.behind.get(&figure)?.iter())
            .map(|id| match self.entries.get(id) {
                Some(e) => source_row(e, self.month),
                None => SourceRow {
                    what: format!("Entry {}", id.as_str()),
                    file: String::new(),
                    place: String::new(),
                    quote: None,
                    why: Some("Its line is not among this month's entries.".into()),
                },
            })
            .collect();
        Some(Panel {
            title,
            value,
            rows,
            none: "No lines are behind this figure.",
        })
    }
}

/// What a month is to the page.
#[derive(Clone, Debug)]
pub enum Month {
    /// Asked for; the ledger has not answered.
    Loading,
    /// The ledger could not make it: why, in words the page shows.
    Failed(String),
    /// Made.
    Ready(Box<View>),
}

/// What the page shows.
#[derive(Clone, Copy, Debug)]
pub enum State<'a> {
    /// The month is being made.
    Loading,
    /// The month could not be made: why.
    Failed(&'a str),
    /// Nothing to show: no month at all yet, or a month with no figures (whose view still says
    /// what was read).
    Empty(Option<&'a View>),
    /// A month with figures.
    Ready(&'a View),
}

/// A place the keyboard can stop on, in the page's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The month switcher's earlier month.
    Earlier,
    /// The month switcher's later month.
    Later,
    /// A figure.
    Figure(Figure),
}

/// The Dashboard's state: the months it knows, the one shown, the keyboard's place and the
/// figure whose sources are open.
#[derive(Clone, Debug, Default)]
pub struct Model {
    /// Every month the page can switch to, by its first day.
    months: BTreeMap<NaiveDate, Month>,
    /// The month shown.
    shown: Option<NaiveDate>,
    /// Where the keyboard is.
    cursor: Option<Stop>,
    /// The figure whose source panel is open.
    open: Option<Figure>,
}

impl Model {
    /// Sets what `month` is; the first month set is shown.
    pub fn set(&mut self, month: NaiveDate, state: Month) {
        let month = first_day(month);
        self.months.insert(month, state);
        if self.shown.is_none() {
            self.shown = Some(month);
        }
        if self.shown == Some(month) {
            self.forget_figures();
        }
    }

    /// Sets the month of `summary` from it and its `entries`.
    pub fn ready(&mut self, summary: &LedgerSummary, entries: &[LedgerEntry]) {
        let view = View::of(summary, entries);
        self.set(view.month, Month::Ready(Box::new(view)));
    }

    /// Shows `month`, if the page knows it; the panel closes.
    pub fn show(&mut self, month: NaiveDate) -> bool {
        let month = first_day(month);
        if !self.months.contains_key(&month) {
            return false;
        }
        self.shown = Some(month);
        self.cursor = None;
        self.open = None;
        true
    }

    /// The shown month's name, "November 2026"; none before any month is known.
    pub fn title(&self) -> Option<String> {
        self.shown.map(title)
    }

    /// The month before the one shown that the page can switch to.
    pub fn earlier(&self) -> Option<NaiveDate> {
        let shown = self.shown?;
        self.months.range(..shown).next_back().map(|(m, _)| *m)
    }

    /// The month after the one shown that the page can switch to.
    pub fn later(&self) -> Option<NaiveDate> {
        let shown = self.shown?;
        let after = shown.checked_add_days(chrono::Days::new(1))?;
        self.months.range(after..).next().map(|(m, _)| *m)
    }

    /// What the page shows.
    pub fn state(&self) -> State<'_> {
        match self.shown.and_then(|m| self.months.get(&m)) {
            None => State::Empty(None),
            Some(Month::Loading) => State::Loading,
            Some(Month::Failed(why)) => State::Failed(why),
            Some(Month::Ready(v)) if v.is_empty() => State::Empty(Some(v)),
            Some(Month::Ready(v)) => State::Ready(v),
        }
    }

    /// The shown month's view, when it is made.
    pub fn view(&self) -> Option<&View> {
        match self.months.get(&self.shown?)? {
            Month::Ready(v) => Some(v),
            _ => None,
        }
    }

    /// The keyboard's stops, in the page's order: the switcher's months, then the figures.
    pub fn stops(&self) -> Vec<Stop> {
        let switch = [
            self.earlier().map(|_| Stop::Earlier),
            self.later().map(|_| Stop::Later),
        ];
        let figures = self.view().map(View::figures).unwrap_or_default();
        (switch.into_iter().flatten())
            .chain(figures.into_iter().map(Stop::Figure))
            .collect()
    }

    /// Where the keyboard is.
    pub fn cursor(&self) -> Option<Stop> {
        self.cursor
    }

    /// Moves the keyboard to the next stop, round to the first. An open panel follows it to the
    /// next figure.
    pub fn next(&mut self) {
        self.step(true);
    }

    /// Moves the keyboard to the previous stop, round to the last.
    pub fn prev(&mut self) {
        self.step(false);
    }

    fn step(&mut self, forward: bool) {
        let stops = self.stops();
        let n = stops.len();
        if n == 0 {
            self.cursor = None;
            return;
        }
        let at = self.cursor.and_then(|c| stops.iter().position(|s| *s == c));
        let to = match (at, forward) {
            (None, true) => 0,
            (None, false) => n - 1,
            (Some(i), true) => (i + 1) % n,
            (Some(i), false) => (i + n - 1) % n,
        };
        self.cursor = Some(stops[to]);
        if let (Some(_), Stop::Figure(f)) = (self.open, stops[to]) {
            self.open = Some(f);
        }
    }

    /// Does what the keyboard's stop does (Enter): switches the month, keeping the stop where
    /// the next month has it, or opens the figure's sources. Returns the month switched to.
    pub fn activate(&mut self) -> Option<NaiveDate> {
        let to = match self.cursor? {
            Stop::Figure(f) => {
                self.open = Some(f);
                return None;
            }
            Stop::Earlier => self.earlier()?,
            Stop::Later => self.later()?,
        };
        let stop = self.cursor;
        self.show(to);
        self.cursor = stop.filter(|s| self.stops().contains(s));
        Some(to)
    }

    /// Opens `figure`'s sources, and puts the keyboard on it (a click).
    pub fn select(&mut self, figure: Figure) {
        self.cursor = Some(Stop::Figure(figure));
        self.open = Some(figure);
    }

    /// The figure whose sources are open.
    pub fn open(&self) -> Option<Figure> {
        self.open
    }

    /// Closes the source panel; the keyboard stays where it is.
    pub fn close(&mut self) {
        self.open = None;
    }

    /// The open figure's source panel.
    pub fn panel(&self) -> Option<Panel> {
        self.view()?.panel(self.open?)
    }

    /// A shown month that changed loses its figures: their places in the lists may have moved.
    fn forget_figures(&mut self) {
        if matches!(self.cursor, Some(Stop::Figure(_))) {
            self.cursor = None;
        }
        self.open = None;
    }
}

/// "November 2026".
pub fn title(month: NaiveDate) -> String {
    month.format("%B %Y").to_string()
}

/// The first day of `d`'s month.
fn first_day(d: NaiveDate) -> NaiveDate {
    d.with_day0(0).unwrap_or(d)
}

/// "Dec 12", with the year when it is not `as_of`'s: "Jan 5, 2027".
pub fn day(d: NaiveDate, as_of: NaiveDate) -> String {
    if d.year() == as_of.year() {
        d.format("%b %-d").to_string()
    } else {
        d.format("%b %-d, %Y").to_string()
    }
}

/// How far `d` is from `as_of`, in words: "today", "in 4 days", "2 days ago".
pub fn until(d: NaiveDate, as_of: NaiveDate) -> String {
    match (d - as_of).num_days() {
        0 => "today".into(),
        1 => "tomorrow".into(),
        -1 => "yesterday".into(),
        n if n > 0 => format!("in {n} days"),
        n => format!("{} days ago", -n),
    }
}

/// The coverage line: "41 documents read, 2 could not be read, 3 numbers dropped". A part with
/// nothing to say is left out, unless nothing at all was read.
pub fn coverage_line(read: usize, failed: usize, dropped: usize) -> String {
    let mut parts = vec![match read {
        0 => "No documents read".to_owned(),
        n => count(n, "document", "documents") + " read",
    }];
    if failed > 0 {
        parts.push(format!("{failed} could not be read"));
    }
    if dropped > 0 {
        parts.push(count(dropped, "number", "numbers") + " dropped");
    }
    parts.join(", ")
}

/// "1 bill", "3 bills".
fn count(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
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

/// "a week", "a month", "a quarter", "a year".
fn every(c: LedgerCadence) -> &'static str {
    match c {
        LedgerCadence::Weekly => "a week",
        LedgerCadence::Monthly => "a month",
        LedgerCadence::Quarterly => "a quarter",
        LedgerCadence::Yearly => "a year",
    }
}

/// What a subscription of `m` every `c` costs a month, to the nearest minor unit: a week is 52
/// in 12 months. `None` past an `i64`, which only a weekly sum near the top of one reaches.
fn per_month(m: LedgerMoney, c: LedgerCadence) -> Option<LedgerMoney> {
    let (num, den): (i128, i128) = match c {
        LedgerCadence::Weekly => (52, 12),
        LedgerCadence::Monthly => (1, 1),
        LedgerCadence::Quarterly => (1, 3),
        LedgerCadence::Yearly => (1, 12),
    };
    let x = i128::from(m.minor) * num;
    // Half away from zero.
    let minor = (x + x.signum() * den / 2) / den;
    Some(LedgerMoney {
        minor: i64::try_from(minor).ok()?,
        currency: m.currency,
    })
}

/// The sums of `amounts`, one per currency in code order; `Err` if one passes an `i64`.
fn add_up(amounts: impl Iterator<Item = LedgerMoney>) -> Result<Vec<LedgerMoney>, ()> {
    let mut by: BTreeMap<&'static str, (LedgerCurrency, i64)> = BTreeMap::new();
    for m in amounts {
        let (_, sum) = by.entry(m.currency.code()).or_insert((m.currency, 0));
        *sum = sum.checked_add(m.minor).ok_or(())?;
    }
    Ok(by
        .into_values()
        .map(|(currency, minor)| LedgerMoney { minor, currency })
        .collect())
}

/// `amounts` in currency code order.
fn sorted(amounts: &[LedgerMoney]) -> Vec<LedgerMoney> {
    let mut v = amounts.to_vec();
    v.sort_by_key(|m| m.currency.code());
    v
}

/// A tile's lines for `sums`: one per currency, `none` without any, or the words for a sum too
/// large to add up.
fn sums(sums: Result<Vec<LedgerMoney>, ()>, none: &str) -> Vec<String> {
    match sums {
        Err(()) => vec!["Too large to add up".into()],
        Ok(v) if v.is_empty() => vec![none.into()],
        Ok(v) => v.iter().map(LedgerMoney::to_string).collect(),
    }
}

/// A ledger total's lines, or `none`.
fn total_values(t: &LedgerTotal, none: &str) -> Vec<String> {
    sums(Ok(sorted(&t.amounts)), none)
}

/// `minor` as a share of `largest`: 0 to 1, and 0 for a refund or when nothing is positive.
fn share(minor: i64, largest: i64) -> f32 {
    if minor <= 0 || largest <= 0 {
        return 0.;
    }
    (minor as f64 / largest as f64).clamp(0., 1.) as f32
}

/// A price change in words: "Was $12.99 · up $2.50".
fn change(was: LedgerMoney, now: LedgerMoney) -> String {
    if was.currency != now.currency {
        return format!("Was {was}, in another currency");
    }
    match now.minor.checked_sub(was.minor) {
        Some(0) => format!("Was {was} · no change"),
        Some(d) => format!(
            "Was {was} · {} {}",
            if d > 0 { "up" } else { "down" },
            LedgerMoney {
                minor: d.saturating_abs(),
                currency: now.currency
            }
        ),
        None => format!("Was {was}"),
    }
}

/// A list's row for `payee`.
fn row(figure: Figure, payee: &str, amount: String, detail: String) -> Row {
    let full = clean(payee);
    Row {
        figure,
        payee: cut(&full, PAYEE_MAX),
        full,
        amount,
        detail,
    }
}

/// `ids` once each, in order.
fn ids<'a>(ids: impl Iterator<Item = &'a LedgerEntryId>) -> Vec<LedgerEntryId> {
    let mut seen = HashSet::new();
    ids.filter(|id| seen.insert(*id)).cloned().collect()
}

/// The panel's row of `e`: what it is, and the line it stands on.
fn source_row(e: &LedgerEntry, month: NaiveDate) -> SourceRow {
    let (file, place) = origin(&e.source.origin);
    let at = [
        e.source.page.map(|p| format!("page {p}")),
        Some(format!("line {}", e.source.line)),
    ];
    SourceRow {
        what: format!(
            "{} · {} · {}",
            cut(&clean(&e.payee), PAYEE_MAX),
            e.amount,
            day(e.date, month)
        ),
        file,
        place: join(std::iter::once(place).chain(at.into_iter().flatten())),
        quote: Some(line(&e.source.quote)),
        why: None,
    }
}

/// A source's name and the place in it before its page and line: the file's name, the mail
/// file's and its message, or the connected app and its item.
fn origin(o: &LedgerOrigin) -> (String, String) {
    let name = |p: &std::path::Path| {
        clean(
            &p.file_name()
                .map_or_else(|| p.to_string_lossy(), |n| n.to_string_lossy()),
        )
    };
    match o {
        LedgerOrigin::File { path } => (name(path), String::new()),
        LedgerOrigin::Mail { file, message_id } => {
            (name(file), format!("message {}", clean(message_id)))
        }
        LedgerOrigin::Connection { server_id, item_id } => {
            (clean(server_id), format!("item {}", clean(item_id)))
        }
    }
}

/// The non-empty `parts`, joined by ", ".
fn join(parts: impl IntoIterator<Item = String>) -> String {
    let parts: Vec<String> = parts.into_iter().filter(|p| !p.is_empty()).collect();
    parts.join(", ")
}

/// Untrusted `text` as a name the page can draw on one line: `line`'s, with runs of spaces made
/// one and the ends trimmed.
pub fn clean(text: &str) -> String {
    line(text).split_whitespace().collect::<Vec<_>>().join(" ")
}

/// An untrusted source line as the page draws it, its spacing kept (a statement's columns line up
/// with it): control characters (new lines, tabs) become spaces, and direction marks and
/// overrides, which would reorder what is drawn beside them, go.
pub fn line(text: &str) -> String {
    let bidi = |c: char| matches!(c, '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}');
    (text.chars())
        .filter(|c| !bidi(*c))
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// `text` cut to at most `n` characters as the eye counts them (grapheme clusters), its last an
/// ellipsis when cut.
pub fn cut(text: &str, n: usize) -> String {
    let g: Vec<&str> = text.graphemes(true).collect();
    if g.len() <= n {
        return text.to_owned();
    }
    let kept = g[..n.saturating_sub(1)].concat();
    format!("{}…", kept.trim_end())
}

#[cfg(test)]
#[path = "dashboard_model_tests.rs"]
mod tests;
