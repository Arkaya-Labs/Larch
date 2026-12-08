//! The Dashboard page: a month of money from the ledger, drawn from `dashboard_model` and nothing
//! else. Top to bottom: the month and its switcher, the headline tiles, what needs a look, the
//! subscriptions, spending by category and the sources. Each figure is a tab stop that says its
//! value in words and, picked by a click, Enter or Space, opens a side panel of the lines it rests
//! on.

use gpui::{
    Context, Div, FontWeight, InteractiveElement, KeyBinding, ParentElement, Stateful,
    StatefulInteractiveElement, Styled, actions, div, prelude::FluentBuilder,
};

use crate::dashboard_model::{Bar, Breakdown, Figure, Note, Panel, Row, Screen, Tile, View};
use crate::theme::{Theme, fade};
use crate::ui::{Btn, Ecl, bar, button, card, eyebrow, mono_box, serif, shadow, tag, u};

actions!(dashboard, [NextFigure, PrevFigure]);

/// Tab and Shift-Tab step through the page's figures while the page has the keys: bound here
/// alone, so a text field elsewhere keeps its own Tab.
pub fn bindings() -> Vec<KeyBinding> {
    vec![
        KeyBinding::new("tab", NextFigure, Some("Dashboard")),
        KeyBinding::new("shift-tab", PrevFigure, Some("Dashboard")),
    ]
}

/// The page width, in `u`, the side panel needs to sit beside the figures; narrower, it lies over
/// their right side.
const PANES: f32 = 980.;
/// The side panel's width, in `u`.
const PANEL: f32 = 360.;

pub fn page(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Stateful<Div> {
    let screen = s.dash.screen();
    let as_of = match &screen {
        Screen::Ready(v) | Screen::Empty(Some(v)) => Some(v.as_of.clone()),
        _ => None,
    };
    let title = s.dash.title();
    let col = div()
        .w_full()
        .max_w(u(960.))
        .flex()
        .flex_col()
        .gap(u(22.))
        .child(header(s, &title, as_of, th, cx));
    let col = match screen {
        Screen::Loading => col.child(
            div()
                .text_size(u(15.))
                .text_color(th.ink2)
                .child(format!("Reading the sources for {title}…")),
        ),
        Screen::Failed(why) => col.child(
            card(th)
                .border_color(th.lose)
                .child(eyebrow(th, "Could not show this month"))
                .child(div().text_size(u(14.5)).child(why.to_owned())),
        ),
        Screen::Empty(None) => col.child(crate::tasks::empty(
            th,
            "No months yet.",
            "Each month's spending, income, subscriptions and bills show here once statements, \
             bills and receipts are read.",
        )),
        Screen::Empty(Some(view)) => col
            .child(crate::tasks::empty(
                th,
                &format!("Nothing to show for {title}."),
                "No spending, income, subscriptions or bills were found in what was read.",
            ))
            .child(sources(view, th)),
        Screen::Ready(view) => col
            .child(tiles(s, view, th, cx))
            .child(needs(s, view, th, cx))
            .child(subscriptions(s, view, th, cx))
            .child(spending(s, view, th, cx))
            .child(sources(view, th)),
    };
    let beside = s.room >= PANES;
    let panel = s.dash.panel().map(|p| side(&p, th, cx));
    div()
        .id("dashboard")
        .track_focus(&s.dash_focus)
        .key_context("Dashboard")
        .on_action(cx.listener(|_, _: &NextFigure, w, _| w.focus_next()))
        .on_action(cx.listener(|_, _: &PrevFigure, w, _| w.focus_prev()))
        .relative()
        .size_full()
        .flex()
        .overflow_hidden()
        .child(
            div()
                .id("dash-center")
                .flex_1()
                .min_w_0()
                .h_full()
                .overflow_y_scroll()
                .px(u(40.))
                .pt(u(30.))
                .pb(u(40.))
                .flex()
                .flex_col()
                .items_center()
                .child(col),
        )
        .when_some(panel, |d, p| {
            d.child(match beside {
                true => p,
                false => p.absolute().top_0().right_0().shadow(shadow(th)).occlude(),
            })
        })
}

/// The month's name, the day it was made, and the way to the months before and after it.
fn header(s: &Ecl, title: &str, as_of: Option<String>, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let th2 = *th;
    let step = |later: bool, month: chrono::NaiveDate| {
        let (id, word) = if later {
            ("dash-later", "Next")
        } else {
            ("dash-earlier", "Previous")
        };
        let label = format!("{word}: {}", month.format("%B"));
        button(
            th,
            id,
            label,
            Btn::Ghost,
            cx.listener(move |s, _, _, cx| {
                s.dash.step(later);
                cx.notify()
            }),
        )
        .tab_index(0)
        .focus(move |st| st.border_color(th2.accent))
    };
    let earlier = s.dash.earlier().map(|m| step(false, m));
    let later = s.dash.later().map(|m| step(true, m));
    div()
        .flex()
        .flex_wrap()
        .items_end()
        .justify_between()
        .gap(u(16.))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(u(6.))
                .child(serif(title.to_owned(), 34.))
                .when_some(as_of, |d, a| {
                    d.child(div().text_size(u(14.)).text_color(th.ink2).child(a))
                }),
        )
        .child(div().flex().gap(u(8.)).children(earlier).children(later))
}

/// `el` as a figure: a tab stop that opens `f`'s sources on a click, Enter or Space; its border
/// turns green while it has the keys, and it is tinted while its sources are open.
fn figure(
    el: Stateful<Div>,
    f: Figure,
    s: &Ecl,
    th: &Theme,
    cx: &mut Context<Ecl>,
) -> Stateful<Div> {
    let th2 = *th;
    let on = s.dash.picked() == Some(f);
    el.tab_index(0)
        .cursor_pointer()
        .when(on, |d| {
            d.border_color(th2.accent).bg(fade(th2.accent, 0.12))
        })
        .when(!on, |d| d.hover(move |st| st.bg(fade(th2.accent, 0.06))))
        .focus(move |st| st.border_color(th2.accent))
        .on_click(cx.listener(move |s, _, _, cx| {
            s.dash.pick(f);
            cx.notify()
        }))
}

/// A stable element id for a figure, `scope` keeping two places of one figure apart.
fn fid(scope: &str, f: Figure) -> gpui::ElementId {
    gpui::ElementId::Name(format!("dash-{scope}-{f:?}").into())
}

fn tiles(s: &Ecl, view: &View, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    div()
        .flex()
        .flex_wrap()
        .gap(u(14.))
        .children(view.tiles.iter().map(|t| tile(s, t, th, cx)))
}

fn tile(s: &Ecl, t: &Tile, th: &Theme, cx: &mut Context<Ecl>) -> Stateful<Div> {
    let el = card(th)
        .id(fid("tile", t.figure))
        .flex_1()
        .flex_basis(u(190.))
        .min_w(u(170.))
        .gap(u(6.))
        .child(eyebrow(th, t.label.clone()))
        .children(t.value.iter().map(|v| serif(v.clone(), 26.)))
        .children(
            (t.notes.iter()).map(|n| div().text_size(u(13.)).text_color(th.ink2).child(n.clone())),
        );
    figure(el, t.figure, s, th, cx)
}

/// A row of a list, with its stripe: ember for what needs a look, the line colour otherwise.
fn row(s: &Ecl, r: &Row, stripe: gpui::Rgba, th: &Theme, cx: &mut Context<Ecl>) -> Stateful<Div> {
    let el = div()
        .id(fid("row", r.figure))
        .flex()
        .items_center()
        .gap(u(16.))
        .p(u(14.))
        .pl(u(16.))
        .rounded(u(10.))
        .bg(th.sunk)
        .border_l(u(3.))
        .border_color(stripe)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(u(3.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(u(8.))
                        .min_w_0()
                        // On the row's own fill, the tag takes the card's.
                        .child(
                            tag(th, r.tag.clone())
                                .font_family("Figtree")
                                .bg(th.card)
                                .flex_none(),
                        )
                        .child(
                            div()
                                .min_w_0()
                                .truncate()
                                .text_size(u(14.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(r.payee.clone()),
                        ),
                )
                .child(
                    div()
                        .text_size(u(12.5))
                        .text_color(th.ink3)
                        .child(r.detail.clone()),
                ),
        )
        .child(
            div()
                .flex_none()
                .text_size(u(15.))
                .font_weight(FontWeight::SEMIBOLD)
                .child(r.amount.clone()),
        );
    figure(el, r.figure, s, th, cx)
}

/// Price changes, then bills by due date, then renewals: what may need doing.
fn needs(s: &Ecl, view: &View, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let rows: Vec<&Row> = (view.price_changes.iter())
        .chain(&view.bills)
        .chain(&view.renewals)
        .collect();
    let head = match rows.len() {
        0 => "Needs a look".to_owned(),
        n => format!("Needs a look · {n}"),
    };
    card(th)
        .child(eyebrow(th, head))
        .when(rows.is_empty(), |d| {
            d.child(
                div()
                    .text_size(u(14.5))
                    .text_color(th.ink2)
                    .child("Nothing needs a look."),
            )
        })
        .children(rows.into_iter().map(|r| row(s, r, th.ember, th, cx)))
}

fn subscriptions(s: &Ecl, view: &View, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let head = match view.subscriptions.len() {
        0 => "Subscriptions".to_owned(),
        n => format!("Subscriptions · {n}"),
    };
    card(th)
        .child(eyebrow(th, head))
        .when(view.subscriptions.is_empty(), |d| {
            d.child(
                div()
                    .text_size(u(14.5))
                    .text_color(th.ink2)
                    .child("No subscriptions found."),
            )
        })
        .children((view.subscriptions.iter()).map(|r| row(s, r, th.line, th, cx)))
}

/// Spending by category as plain bars, each with its sum written beside it; one scale per
/// currency.
fn spending(s: &Ecl, view: &View, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let several = view.categories.len() > 1;
    card(th)
        .child(eyebrow(th, "Spending by category"))
        .when(view.categories.is_empty(), |d| {
            d.child(
                div()
                    .text_size(u(14.5))
                    .text_color(th.ink2)
                    .child("Nothing spent this month."),
            )
        })
        .children((view.categories.iter()).map(|b| breakdown(s, b, several, th, cx)))
}

fn breakdown(s: &Ecl, b: &Breakdown, several: bool, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(u(2.))
        .when(several, |d| {
            d.child(
                eyebrow(th, format!("In {}", b.currency))
                    .text_color(th.ink3)
                    .pt(u(6.)),
            )
        })
        .children(b.bars.iter().map(|x| bar_row(s, b.currency, x, th, cx)))
}

fn bar_row(s: &Ecl, currency: &str, x: &Bar, th: &Theme, cx: &mut Context<Ecl>) -> Stateful<Div> {
    let el = div()
        .id(fid(currency, x.figure))
        .flex()
        .items_center()
        .gap(u(12.))
        .py(u(6.))
        .px(u(10.))
        .rounded(u(8.))
        .border_l(u(3.))
        .border_color(gpui::transparent_black())
        .child(
            div()
                .w(u(120.))
                .flex_none()
                .text_size(u(14.))
                .child(x.label),
        )
        .child(
            div()
                .flex_1()
                .min_w(u(60.))
                .child(bar(th, &[(x.share, th.accent.into())], 10.)),
        )
        .child(
            div()
                .w(u(120.))
                .flex_none()
                .text_right()
                .text_size(u(14.))
                .font_weight(FontWeight::SEMIBOLD)
                .child(x.amount.clone()),
        );
    figure(el, x.figure, s, th, cx)
}

/// What the month rests on: the coverage line, and each source not read or number not kept.
fn sources(view: &View, th: &Theme) -> Div {
    let list = |head: &str, notes: &[Note]| {
        div()
            .flex()
            .flex_col()
            .gap(u(6.))
            .pt(u(4.))
            .child(eyebrow(th, head.to_owned()).text_color(th.ink3))
            .children(notes.iter().map(|n| {
                div()
                    .flex()
                    .flex_wrap()
                    .gap_x(u(8.))
                    .text_size(u(13.))
                    .child(
                        div()
                            .font_weight(FontWeight::MEDIUM)
                            .child(n.source.clone()),
                    )
                    .child(div().text_color(th.ink2).child(n.reason.clone()))
            }))
    };
    card(th)
        .child(eyebrow(th, "Sources"))
        .child(div().text_size(u(14.5)).child(view.coverage.clone()))
        .when(!view.unread.is_empty(), |d| {
            d.child(list("Could not be read", &view.unread))
        })
        .when(!view.dropped.is_empty(), |d| {
            d.child(list("Numbers not kept", &view.dropped))
        })
}

/// The side panel: the picked figure, its value, and each line it rests on with the file, page
/// and line, and the line as quoted.
fn side(p: &Panel, th: &Theme, cx: &mut Context<Ecl>) -> Stateful<Div> {
    let th2 = *th;
    let count = match p.rows.len() {
        0 => "No lines back this figure.".to_owned(),
        1 => "From 1 line:".into(),
        n => format!("From {n} lines:"),
    };
    let missing = match p.missing {
        0 => None,
        1 => Some("1 more line is not loaded, so it is not listed.".to_owned()),
        n => Some(format!(
            "{n} more lines are not loaded, so they are not listed."
        )),
    };
    div()
        .id("dash-panel")
        .w(u(PANEL))
        .flex_none()
        .h_full()
        .overflow_y_scroll()
        .bg(th.side)
        .border_l_1()
        .border_color(th.line)
        .px(u(28.))
        .py(u(30.))
        .flex()
        .flex_col()
        .gap(u(12.))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(eyebrow(th, "Sources"))
                .child(
                    button(
                        th,
                        "dash-close",
                        "Close",
                        Btn::Ghost,
                        cx.listener(|s, _, _, cx| {
                            s.dash.close();
                            cx.notify()
                        }),
                    )
                    .tab_index(0)
                    .focus(move |st| st.border_color(th2.accent)),
                ),
        )
        .child(serif(p.title.clone(), 22.))
        .children(p.value.iter().map(|v| {
            div()
                .text_size(u(18.))
                .font_weight(FontWeight::SEMIBOLD)
                .child(v.clone())
        }))
        .children((p.notes.iter()).map(|n| {
            div()
                .text_size(u(13.5))
                .text_color(th2.ink2)
                .child(n.clone())
        }))
        .child(
            div()
                .pt(u(6.))
                .text_size(u(13.))
                .text_color(th.ink2)
                .child(count),
        )
        .children(p.rows.iter().map(|r| {
            div()
                .flex()
                .flex_col()
                .gap(u(4.))
                .p(u(12.))
                .rounded(u(10.))
                .bg(th2.card)
                .border_1()
                .border_color(th2.line)
                .child(
                    div()
                        .text_size(u(13.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(r.file.clone()),
                )
                .child(
                    div()
                        .text_size(u(12.5))
                        .text_color(th2.ink3)
                        .child(r.place.clone()),
                )
                .child(
                    mono_box()
                        .p(u(8.))
                        .rounded(u(6.))
                        .bg(th2.sunk)
                        .child(r.quote.clone()),
                )
                .child(
                    div()
                        .text_size(u(12.5))
                        .text_color(th2.ink2)
                        .child(r.entry.clone()),
                )
        }))
        .children(missing.map(|m| div().text_size(u(13.)).text_color(th.ink2).child(m)))
}
