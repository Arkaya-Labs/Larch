//! Presentation state for the Dashboard: what the page shows of one month of the money ledger
//! (`LedgerSummary`), with every sum and date written out here. The ledger is authoritative and
//! adds the month up; this only groups, words and orders what it gives, and keeps which entries
//! stand behind each figure so the page can show their sources.
//!
//! It also keeps what the page knows of the live core: the sources added, where a refresh is
//! (`Refresh`, worded by `Model::status`) and the lines behind an open figure as the core gave
//! them. Under `--demo` none of that is set.
//!
//! Payees, quotes, file names and reasons come from documents, mail and connected apps: untrusted
//! text, shown as data and never acted on. Control and direction-override characters are taken out
//! (`clean`, `line`) before the page draws any of it, so a line cannot break the layout or reorder
//! what sits beside it.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;

use chrono::{Datelike, NaiveDate};
use larch_agent::ledger::DUE_WITHIN_DAYS;
use larch_app::contract::{
    DashboardProblem, DashboardProgress, DashboardRefresh, DashboardSource, DashboardSourceKind,
    LedgerCadence, LedgerCategory, LedgerCurrency, LedgerEntry, LedgerEntryId, LedgerMoney,
    LedgerOrigin, LedgerSource, LedgerSummary, LedgerTotal, McpServerStatus,
};
use unicode_segmentation::UnicodeSegmentation;

/// Characters of a payee a row shows before it is cut; the source panel shows the whole name.
pub const PAYEE_MAX: usize = 40;

/// The months the page reads from the ledger: this one and the ones before it, a year in all.
pub const MONTHS: u32 = 12;

/// What the page says where the month has no spending or no income. The ledger does not say which
/// month a document covers, so an empty month may be one nothing was read for: never "Nothing
/// spent".
pub const NONE_FOUND: &str = "Nothing found yet";

/// What the page says before any source is added: what it does, and where it all stays.
pub const FIRST_RUN: &str = "Larch reads your statements, bills and receipts into a month-by-month \
                             view of your spending, with the line every number came from, and \
                             everything stays on this computer.";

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
    /// The file to open, for a line in a file (not in mail or a connected app).
    pub open: Option<PathBuf>,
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
    pub none: String,
}

/// One month as the page shows it, made once from the ledger's `Summary` and its entries.
#[derive(Clone, Debug)]
pub struct View {
    /// The month, as its first day.
    pub month: NaiveDate,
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
    /// The sources not read, the numbers dropped and the payments that may be counted twice,
    /// with why.
    pub left_out: Vec<SourceRow>,
    /// The documents read for the month.
    pub read: usize,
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
            values: sums(spent, NONE_FOUND),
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
            values: total_values(&summary.income, NONE_FOUND),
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
                    open: file_of(&u.origin),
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
                    open: file_of(&d.origin),
                }
            }))
            // Each of a pair that may be one payment, both counted, with where the other is.
            .chain(coverage.maybe_same.iter().flat_map(|[a, b]| {
                [(a, b), (b, a)].map(|(e, other)| SourceRow {
                    why: Some(format!(
                        "Maybe the same payment as the one in {} on {}: both are counted",
                        origin(&other.source.origin).0,
                        day(other.date, summary.month)
                    )),
                    ..source_row(e, summary.month)
                })
            }))
            .collect();

        View {
            month: summary.month,
            tiles: vec![spent, income, subs, bills_tile],
            price_changes,
            bills,
            subscriptions,
            renewals,
            categories,
            mixed,
            coverage: coverage_line(
                coverage.read,
                coverage.failed.len(),
                coverage.dropped.len(),
                coverage.maybe_same.len(),
            ),
            left_out,
            read: coverage.read,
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

    /// Something kept is dated in the month: spending or income. Its bills, renewals and
    /// subscriptions do not say so, as they are counted from today or over a year, nor does its
    /// coverage, which counts every document read.
    fn has_own(&self) -> bool {
        [TileKind::Spent, TileKind::Income]
            .iter()
            .any(|k| self.ids(Figure::Tile(*k)).is_some_and(|v| !v.is_empty()))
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

    /// The entries behind `figure`, in the ledger's order.
    pub fn ids(&self, figure: Figure) -> Option<&[LedgerEntryId]> {
        self.behind.get(&figure).map(Vec::as_slice)
    }

    /// Some entry behind `figure` is not among those the view was given, so its line has to be
    /// asked of the core.
    fn lacks(&self, figure: Figure) -> bool {
        (self.ids(figure).unwrap_or_default().iter()).any(|id| !self.entries.contains_key(id))
    }

    /// The source panel of `figure`, if the month has it. `lines`, the lines the core gave for
    /// it, stand in for the entries the view was not given.
    pub fn panel(&self, figure: Figure, lines: Option<&Lines>) -> Option<Panel> {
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
                    none: "Nothing was left out.".into(),
                });
            }
        };
        let ids = self.behind.get(&figure)?;
        let got = match lines {
            Some(Lines::Got(got)) => got.as_slice(),
            _ => &[],
        };
        // Until the core gives the lines the view lacks, the panel says why it lists none.
        let none = match lines {
            Some(Lines::Asked) if self.lacks(figure) => {
                return Some(Panel {
                    title,
                    value,
                    rows: vec![],
                    none: "Reading the lines behind this figure…".into(),
                });
            }
            Some(Lines::Failed(why)) if self.lacks(figure) => {
                return Some(Panel {
                    title,
                    value,
                    rows: vec![],
                    none: format!("Its lines could not be read: {}", clean(why)),
                });
            }
            _ => "No lines are behind this figure.".into(),
        };
        let rows = (ids.iter().enumerate())
            .map(|(i, id)| match (self.entries.get(id), got.get(i)) {
                (Some(e), _) => source_row(e, self.month),
                (None, Some(s)) => line_row(s),
                (None, None) => SourceRow {
                    what: format!("Entry {}", id.as_str()),
                    file: String::new(),
                    place: String::new(),
                    quote: None,
                    why: Some("Its line is not among this month's entries.".into()),
                    open: None,
                },
            })
            .collect();
        Some(Panel {
            title,
            value,
            rows,
            none,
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

/// The lines behind the open figure, as the core gave them (`dashboard_entry_sources`), for a
/// month read from the core, whose entries the page is not given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lines {
    /// Asked for; the core has not answered.
    Asked,
    /// The core could not give them: why.
    Failed(String),
    /// One per entry behind the figure, in its order.
    Got(Vec<LedgerSource>),
}

/// Where the dashboard's refresh is, as the page last heard.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Refresh {
    /// None asked for since the page opened.
    #[default]
    Idle,
    /// Asked for; the core has not said it started.
    Starting,
    /// Running, this far.
    Running(DashboardProgress),
    /// Asked to stop; it ends after the document it is reading.
    Stopping(DashboardProgress),
    /// The core would not start it: its words, and whether no model is ready to read with.
    Refused {
        /// The core's words: "Load a model first."
        message: String,
        /// No model is ready, so the page links to Models.
        no_model: bool,
    },
    /// It went through every source.
    Done {
        /// The counts at the end.
        progress: DashboardProgress,
        /// The sources it could not go through whole.
        problems: Vec<DashboardProblem>,
    },
    /// It stopped before the end; what it stored stays.
    Failed {
        /// Why, in the core's words.
        message: String,
        /// Stopped on purpose (Cancel, or a model change).
        cancelled: bool,
        /// The counts when it stopped.
        progress: DashboardProgress,
    },
}

/// The refresh line the page draws, worded from `Refresh`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Status {
    /// What is happening or happened: "Refreshing · 2 of 5 sources done".
    pub head: String,
    /// The counts in words, or the core's reason; empty when there is nothing more to say.
    pub detail: String,
    /// The sources not gone through whole, each with why, and any problem of the refresh itself.
    pub problems: Vec<Problem>,
    /// A refresh runs: the page offers Cancel in place of Refresh.
    pub running: bool,
    /// No model is ready: the page links to Models.
    pub to_models: bool,
    /// Something went wrong, which the page says in words and marks.
    pub trouble: bool,
}

/// A source a refresh could not go through whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    /// The source's path as it was added, or the words for one since removed or for the
    /// refresh itself.
    pub source: String,
    /// Why, in the core's words.
    pub reason: String,
}

/// A source on the page's list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Added {
    /// Its id, to remove it by.
    pub id: String,
    /// "Folder", "Mail export" or "Connected app".
    pub kind: &'static str,
    /// Its path, as it was added; a connected app's server id.
    pub path: String,
}

/// Home's "This month" card: the dashboard's headline, each line a link to its section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Headline {
    /// The month the figures are for.
    pub month: NaiveDate,
    /// "This month", or the month's name when the newest month made is an earlier one.
    pub eyebrow: String,
    /// Spent, bills due, price changes; none when the month could not be made.
    pub lines: Vec<HomeLine>,
    /// Why the month could not be made, in the ledger's words.
    pub failed: Option<String>,
}

/// A line of Home's card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomeLine {
    /// "Spent", "Bills", "Price changes".
    pub label: &'static str,
    /// The figure in words: "$2,412.18", "1 bill due in 30 days · $84.20", "No price changes".
    pub text: String,
    /// The Dashboard's stop the link puts the keyboard on, and scrolls to; none when the section
    /// has nothing to stop on.
    pub to: Option<Stop>,
}

/// What the page shows.
#[derive(Clone, Copy, Debug)]
pub enum State<'a> {
    /// No source added and nothing in the ledger: what the page does, and the ways to add one.
    FirstRun,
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
/// figure whose sources are open; and, from the live core, the sources added, the refresh and
/// the open figure's lines.
#[derive(Clone, Debug, Default)]
pub struct Model {
    /// Every month the page can switch to, by its first day.
    months: BTreeMap<NaiveDate, Month>,
    /// The month shown.
    shown: Option<NaiveDate>,
    /// The user switched to it; one shown by itself gives way to a month with figures.
    chosen: bool,
    /// Where the keyboard is.
    cursor: Option<Stop>,
    /// The figure whose source panel is open.
    open: Option<Figure>,
    /// The sources added, once the core has listed them; never under `--demo`.
    sources: Option<Vec<DashboardSource>>,
    /// Where the refresh is.
    refresh: Refresh,
    /// The lines the core gave for a figure of a month.
    lines: Option<(NaiveDate, Figure, Lines)>,
    /// Reads of the months asked of the core (`reading`): the answer to an older one is dropped,
    /// so a read that began before a source was removed cannot put its figures back.
    reads: u64,
    /// The keyboard has just moved, so the page scrolls to its stop once that is laid out.
    pub reveal: Rc<Cell<bool>>,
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

    /// Sets the month of `summary` from it and its `entries`, as the tests make a month; the page
    /// reads the core's months through `read`.
    #[cfg(test)]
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
        self.chosen = true;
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

    /// Sets the shown month and the ones around it from the core's `summaries`, read just now
    /// for this month and those before it. A month with nothing dated in it is left out, unless
    /// it is the newest. The month shown stays shown when it is still there and has figures of its
    /// own or the user switched to it; otherwise the newest with figures (or the newest) is shown,
    /// also while this month was only waited for. The open panel closes, as the figures may have
    /// moved; the keyboard stays where it was if the month shown still has that stop (a link from
    /// Home's card put it there just before the page read the months).
    pub fn read(&mut self, summaries: &[LedgerSummary]) {
        let newest = summaries.iter().map(|s| first_day(s.month)).max();
        let was = self.shown;
        let kept = was.filter(|m| match self.months.get(m) {
            Some(Month::Ready(v)) => self.chosen || v.has_own(),
            _ => false,
        });
        let cursor = self.cursor;
        self.months.clear();
        self.shown = None;
        self.forget_figures();
        for s in summaries {
            let view = View::of(s, &[]);
            if view.has_own() || Some(view.month) == newest {
                self.months.insert(view.month, Month::Ready(Box::new(view)));
            }
        }
        let figures = |m: &&NaiveDate| matches!(&self.months[*m], Month::Ready(v) if v.has_own());
        let kept = kept.filter(|m| self.months.contains_key(m));
        self.chosen &= kept.is_some();
        self.shown = kept
            .or_else(|| self.months.keys().rev().find(figures).copied())
            .or(newest);
        self.cursor = cursor.filter(|c| was == self.shown && self.stops().contains(c));
    }

    /// A read of the months is asked of the core: its number, for `read_as_of`.
    pub fn reading(&mut self) -> u64 {
        self.reads += 1;
        self.reads
    }

    /// Whether `read` is the latest read asked (`reading`).
    pub fn latest(&self, read: u64) -> bool {
        read == self.reads
    }

    /// `read` of `summaries`, the answer to the read numbered `read`, unless a later one was
    /// asked since: whether it was taken.
    pub fn read_as_of(&mut self, read: u64, summaries: &[LedgerSummary]) -> bool {
        let latest = self.latest(read);
        if latest {
            self.read(summaries);
        }
        latest
    }

    /// Sets the sources added, as the core listed them.
    pub fn set_sources(&mut self, sources: Vec<DashboardSource>) {
        self.sources = Some(sources);
    }

    /// The sources added, in the order they were; none before the core lists them.
    pub fn sources(&self) -> Vec<Added> {
        (self.sources.iter().flatten())
            .map(|s| Added {
                id: s.id.clone(),
                kind: match s.kind {
                    DashboardSourceKind::Folder => "Folder",
                    DashboardSourceKind::Mail => "Mail export",
                    DashboardSourceKind::Connection => "Connected app",
                },
                path: line(&s.path),
            })
            .collect()
    }

    /// The sources have been listed, so the page can list and add them.
    pub fn has_sources(&self) -> bool {
        self.sources.is_some()
    }

    /// What the page says for nothing to show (`State::Empty`): a heading and a line.
    pub fn empty_words(&self, view: Option<&View>) -> (String, &'static str) {
        let month = self.title();
        match (view, month) {
            (Some(v), Some(month))
                if v.read == 0 && v.left_out.is_empty() && self.has_sources() =>
            {
                (
                    format!("Nothing read for {month} yet."),
                    "Refresh reads the sources below; each month's spending then shows here, with \
                 the line every number came from.",
                )
            }
            (Some(_), Some(month)) => (
                format!("Nothing found for {month} yet."),
                "No spending or income dated in this month was found in what was read. Add its \
                 statements, bills or receipts below and press Refresh.",
            ),
            _ => (
                "No months to show yet.".into(),
                "Once Larch has read your statements, bills and receipts, each month's spending \
                 shows here, with the line every number came from.",
            ),
        }
    }

    /// Home's card on `today`: the newest month made by then (this month, once the ledger is
    /// read), or why it could not be made. None without a source added, and while nothing is made
    /// yet.
    pub fn headline(&self, today: NaiveDate) -> Option<Headline> {
        if !self.sources.as_ref().is_some_and(|v| !v.is_empty()) {
            return None;
        }
        let this = first_day(today);
        let (&month, state) =
            (self.months.range(..=this).rev()).find(|(_, m)| !matches!(m, Month::Loading))?;
        let eyebrow = if month == this {
            "This month".to_owned()
        } else {
            title(month)
        };
        let view = match state {
            Month::Ready(v) => v,
            Month::Failed(why) => {
                return Some(Headline {
                    month,
                    eyebrow,
                    lines: vec![],
                    failed: Some(clean(why)),
                });
            }
            Month::Loading => return None,
        };
        let tile = |k: TileKind| (view.tiles.iter()).find(|t| t.figure == Figure::Tile(k));
        let spent = tile(TileKind::Spent).map_or_else(String::new, |t| t.values.join(", "));
        let first = |rows: &[Row]| rows.first().map(|r| Stop::Figure(r.figure));
        let due = format!("due in {DUE_WITHIN_DAYS} days");
        let bills = match view.bills.len() {
            0 => format!("No bills {due}"),
            n => format!(
                "{} {due} · {}",
                count(n, "bill", "bills"),
                tile(TileKind::Bills).map_or_else(String::new, |t| t.values.join(", "))
            ),
        };
        let changes = match view.price_changes.len() {
            0 => "No price changes".to_owned(),
            n => count(n, "price change", "price changes"),
        };
        Some(Headline {
            month,
            eyebrow,
            lines: vec![
                HomeLine {
                    label: "Spent",
                    text: spent,
                    to: Some(Stop::Figure(Figure::Tile(TileKind::Spent))),
                },
                HomeLine {
                    label: "Bills",
                    text: bills,
                    to: first(&view.bills).or(Some(Stop::Figure(Figure::Tile(TileKind::Bills)))),
                },
                HomeLine {
                    label: "Price changes",
                    text: changes,
                    to: first(&view.price_changes),
                },
            ],
            failed: None,
        })
    }

    /// Shows `month` with the keyboard on `to`, when the month has that stop: where a link from
    /// Home's card lands.
    pub fn go_to(&mut self, month: NaiveDate, to: Option<Stop>) {
        if self.show(month) {
            self.cursor = to.filter(|t| self.stops().contains(t));
        }
    }

    /// What the page shows.
    pub fn state(&self) -> State<'_> {
        let none_added = self.sources.as_ref().is_some_and(Vec::is_empty);
        match self.shown.and_then(|m| self.months.get(&m)) {
            _ if none_added
                && self
                    .months
                    .values()
                    .all(|m| !matches!(m, Month::Ready(v) if !v.is_empty())) =>
            {
                State::FirstRun
            }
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
        let open = self.open?;
        let lines = (self.lines.as_ref())
            .filter(|(m, f, _)| Some(*m) == self.shown && *f == open)
            .map(|(_, _, l)| l);
        self.view()?.panel(open, lines)
    }

    /// The entries whose lines the core has to give for the open figure, with its month, when
    /// the page was not given them and has not asked yet.
    pub fn wanted(&self) -> Option<(NaiveDate, Figure, Vec<LedgerEntryId>)> {
        let (month, figure) = (self.shown?, self.open?);
        let view = self.view()?;
        let asked = (self.lines.as_ref()).is_some_and(|(m, f, _)| *m == month && *f == figure);
        (!asked && figure != Figure::Coverage && view.lacks(figure))
            .then(|| (month, figure, view.ids(figure).unwrap_or_default().to_vec()))
    }

    /// The lines of `figure` in `month` have been asked of the core.
    pub fn asked(&mut self, month: NaiveDate, figure: Figure) {
        self.lines = Some((month, figure, Lines::Asked));
    }

    /// The core's answer for the lines of `figure` in `month`. One for a figure or month since
    /// left, or after the month was read again, is dropped.
    pub fn answered(
        &mut self,
        month: NaiveDate,
        figure: Figure,
        got: Result<Vec<LedgerSource>, String>,
    ) {
        if (self.lines.as_ref())
            .is_some_and(|(m, f, l)| (*m, *f, l) == (month, figure, &Lines::Asked))
        {
            let lines = match got {
                Ok(v) => Lines::Got(v),
                Err(e) => Lines::Failed(e),
            };
            self.lines = Some((month, figure, lines));
        }
    }

    /// A refresh was asked for. False, changing nothing, while one starts or runs.
    pub fn starting(&mut self) -> bool {
        if self.busy() {
            return false;
        }
        self.refresh = Refresh::Starting;
        true
    }

    /// The core started the refresh. Its first event may have come first, so this changes only
    /// a refresh still starting.
    pub fn started(&mut self) {
        if self.refresh == Refresh::Starting {
            self.refresh = Refresh::Running(DashboardProgress::default());
        }
    }

    /// The core would not start the refresh, saying `message`; `no_model` when no model is
    /// ready, so the page links to Models.
    pub fn refused(&mut self, message: String, no_model: bool) {
        self.refresh = Refresh::Refused { message, no_model };
    }

    /// Cancel was asked for: the refresh ends after the document it is reading.
    pub fn stopping(&mut self) {
        if let Refresh::Running(p) = &self.refresh {
            self.refresh = Refresh::Stopping(p.clone());
        }
    }

    /// A refresh event. Returns whether it ended, so the months are to be read again.
    pub fn on_refresh(&mut self, e: DashboardRefresh) -> bool {
        match e {
            DashboardRefresh::Progress(p) => {
                self.refresh = match self.refresh {
                    Refresh::Stopping(_) => Refresh::Stopping(p),
                    _ => Refresh::Running(p),
                };
                false
            }
            DashboardRefresh::Done { progress, problems } => {
                self.refresh = Refresh::Done { progress, problems };
                true
            }
            DashboardRefresh::Failed {
                message,
                cancelled,
                progress,
            } => {
                self.refresh = Refresh::Failed {
                    message,
                    cancelled,
                    progress,
                };
                true
            }
        }
    }

    /// A refresh starts or runs.
    pub fn busy(&self) -> bool {
        matches!(
            self.refresh,
            Refresh::Starting | Refresh::Running(_) | Refresh::Stopping(_)
        )
    }

    /// The refresh line, in words; none before a refresh is asked for.
    pub fn status(&self) -> Option<Status> {
        let quiet = |head: String, detail: String| Status {
            head,
            detail,
            problems: vec![],
            running: true,
            to_models: false,
            trouble: false,
        };
        Some(match &self.refresh {
            Refresh::Idle => return None,
            Refresh::Starting => quiet("Starting the refresh…".into(), String::new()),
            Refresh::Running(p) => quiet(format!("Refreshing · {}", done(p)), counts(p)),
            Refresh::Stopping(p) => quiet(format!("Stopping · {}", done(p)), counts(p)),
            Refresh::Refused { message, no_model } => Status {
                head: clean(message),
                detail: String::new(),
                problems: vec![],
                running: false,
                to_models: *no_model,
                trouble: true,
            },
            Refresh::Done {
                progress,
                problems: raw,
            } => {
                let problems: Vec<Problem> = (raw.iter())
                    .map(|p| Problem {
                        // No source: a problem of the refresh itself (its record not kept).
                        source: match (self.sources.iter().flatten()).find(|s| s.id == p.source) {
                            _ if p.source.is_empty() => "This refresh".into(),
                            Some(s) => line(&s.path),
                            None => "A source since removed".into(),
                        },
                        reason: clean(&p.reason),
                    })
                    .collect();
                let unread = raw.iter().filter(|p| !p.source.is_empty()).count();
                let head = match unread {
                    0 => format!(
                        "Refreshed · {} gone through",
                        count(progress.sources_total, "source", "sources")
                    ),
                    n => format!(
                        "Refreshed · {} of {} could not be read whole",
                        n,
                        count(progress.sources_total, "source", "sources")
                    ),
                };
                Status {
                    head,
                    detail: counts(progress),
                    trouble: !problems.is_empty(),
                    problems,
                    running: false,
                    to_models: false,
                }
            }
            Refresh::Failed {
                message,
                cancelled,
                progress,
            } => Status {
                head: if *cancelled {
                    format!("Refresh stopped · {}", done(progress))
                } else {
                    format!("The refresh did not finish · {}", done(progress))
                },
                detail: format!("{}. {}", counts(progress), clean(message)),
                problems: vec![],
                running: false,
                to_models: false,
                trouble: !*cancelled,
            },
        })
    }

    /// A shown month that changed loses its figures: their places in the lists may have moved.
    fn forget_figures(&mut self) {
        if matches!(self.cursor, Some(Stop::Figure(_))) {
            self.cursor = None;
        }
        self.open = None;
        self.lines = None;
    }
}

/// "2 of 5 sources done".
fn done(p: &DashboardProgress) -> String {
    format!(
        "{} of {} done",
        p.sources_done,
        count(p.sources_total, "source", "sources")
    )
}

/// A refresh's counts: "12 documents read, 3 unchanged, 1 could not be read, 40 numbers kept,
/// 2 dropped". A count of none is left out, unless nothing at all was read.
pub fn counts(p: &DashboardProgress) -> String {
    let mut parts = vec![count(p.documents_read, "document", "documents") + " read"];
    if p.documents_unchanged > 0 {
        parts.push(format!("{} unchanged", p.documents_unchanged));
    }
    if p.documents_failed > 0 {
        parts.push(format!("{} could not be read", p.documents_failed));
    }
    if p.kept > 0 {
        parts.push(count(p.kept, "number", "numbers") + " kept");
    }
    if p.dropped > 0 {
        parts.push(format!("{} dropped", p.dropped));
    }
    parts.join(", ")
}

/// A connected app as the page lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectedApp {
    /// How it is, in words: "Bank feed · connected".
    pub label: String,
    /// Its server id, when it can be added as a source: connected, trusted in tasks and not
    /// added yet. The core checks the rest (two read-only tools to list and read its items, and
    /// an app the dashboard knows how to read) and says why when it cannot.
    pub add: Option<String>,
}

impl Model {
    /// The connected apps the page lists: those turned on, each with how it is and, for one it
    /// can read, its id to add it by.
    pub fn apps(&self, servers: &[McpServerStatus]) -> Vec<ConnectedApp> {
        let added = |id: &str| {
            (self.sources.iter().flatten())
                .any(|s| s.kind == DashboardSourceKind::Connection && s.path == id)
        };
        (servers.iter())
            .filter(|s| s.enabled)
            .map(|s| {
                let connected = s.status == "connected";
                let how = match s.status.as_str() {
                    _ if connected && !s.trusted => "connected · trust it in tasks to read it here",
                    _ if connected && added(&s.id) => "connected · added",
                    "connected" => "connected",
                    "connecting" => "connecting",
                    "needs-sign-in" => "needs sign-in",
                    "error" => "not working",
                    _ => "off",
                };
                ConnectedApp {
                    label: format!("{} · {how}", clean(&s.name)),
                    add: (connected && s.trusted && !added(&s.id)).then(|| s.id.clone()),
                }
            })
            .collect()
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

/// The coverage line: "41 documents read, 2 could not be read, 3 numbers dropped, 1 payment may
/// be counted twice". A part with nothing to say is left out, unless nothing at all was read.
pub fn coverage_line(read: usize, failed: usize, dropped: usize, maybe_same: usize) -> String {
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
    if maybe_same > 0 {
        parts.push(count(maybe_same, "payment", "payments") + " may be counted twice");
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
        open: file_of(&e.source.origin),
    }
}

/// The panel's row of a line the core gave (`dashboard_entry_sources`) for an entry the page was
/// not given: where the line is, and the line.
fn line_row(s: &LedgerSource) -> SourceRow {
    let (file, place) = origin(&s.origin);
    let at = [
        s.page.map(|p| format!("page {p}")),
        Some(format!("line {}", s.line)),
    ];
    SourceRow {
        what: file,
        file: String::new(),
        place: join(std::iter::once(place).chain(at.into_iter().flatten())),
        quote: Some(line(&s.quote)),
        why: None,
        open: file_of(&s.origin),
    }
}

/// The file `o` is, when it is one the system can open on its own: not a message in a mail file
/// or an item in a connected app.
fn file_of(o: &LedgerOrigin) -> Option<PathBuf> {
    match o {
        LedgerOrigin::File { path } => Some(path.clone()),
        LedgerOrigin::Mail { .. } | LedgerOrigin::Connection { .. } => None,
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
