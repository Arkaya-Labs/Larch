//! The Dashboard page: one month of the money ledger, drawn from its presentation model
//! (dashboard_model.rs), which words every figure. It makes no core calls yet; `--demo` seeds the
//! model with sample months.
//!
//! Every figure says its value in text, never by colour alone, and is a keyboard stop: Tab and
//! Shift-Tab move through the month switcher and the figures, Enter or Space opens a figure's
//! sources (or switches the month), and Esc closes the sources through the window's Dismiss.

use gpui::{
    AnyElement, Context, Div, FontWeight, Hsla, InteractiveElement, IntoElement, KeyBinding,
    ParentElement, Stateful, StatefulInteractiveElement, Styled, actions, div,
    prelude::FluentBuilder, px,
};

use crate::dashboard_model::{Figure, Panel, Row, SourceRow, State, Stop, View};
use crate::theme::{Theme, fade};
use crate::ui::{Btn, Ecl, bar, button, card, eyebrow, mono, serif, shadow, tag, u};

actions!(dashboard, [NextStop, PrevStop, Activate]);

/// The page's keys, while it has the focus.
pub fn bindings() -> Vec<KeyBinding> {
    vec![
        KeyBinding::new("tab", NextStop, Some("Dashboard")),
        KeyBinding::new("shift-tab", PrevStop, Some("Dashboard")),
        KeyBinding::new("enter", Activate, Some("Dashboard")),
        KeyBinding::new("space", Activate, Some("Dashboard")),
    ]
}

/// The page width, in `u`, a 600 wide month and the source panel need side by side; a narrower
/// page lays the panel over the month's right side.
const PANEL_ROOM: f32 = 980.;
/// The source panel's width, in `u`.
const PANEL_W: f32 = 360.;

/// The page's sections, the scrolled column's children in order, so the keyboard's stop can be
/// scrolled to (`section`).
mod at {
    pub const HEADER: usize = 0;
    pub const TILES: usize = 1;
    pub const NEEDS: usize = 2;
    pub const SUBSCRIPTIONS: usize = 3;
    pub const RENEWALS: usize = 4;
    pub const CATEGORIES: usize = 5;
    pub const SOURCES: usize = 6;
    /// An empty month's sources, under its message.
    pub const EMPTY_SOURCES: usize = 2;
}

/// The section `stop` is drawn in.
fn section(s: &Ecl, stop: Stop) -> usize {
    let empty = matches!(s.dashboard.state(), State::Empty(_));
    match stop {
        Stop::Earlier | Stop::Later => at::HEADER,
        Stop::Figure(Figure::Coverage) if empty => at::EMPTY_SOURCES,
        Stop::Figure(f) => match f {
            Figure::Tile(_) => at::TILES,
            Figure::PriceChange(_) | Figure::Bill(_) => at::NEEDS,
            Figure::Subscription(_) => at::SUBSCRIPTIONS,
            Figure::Renewal(_) => at::RENEWALS,
            Figure::Category(_) => at::CATEGORIES,
            Figure::Coverage => at::SOURCES,
        },
    }
}

/// Brings the keyboard's stop into view.
fn reveal(s: &Ecl) {
    if let Some(stop) = s.dashboard.cursor() {
        s.dash_scroll.scroll_to_item(section(s, stop));
    }
}

/// The page: the month, and beside or over it the open figure's sources.
pub fn page(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let mut sections: Vec<AnyElement> = vec![header(s, th, cx).into_any_element()];
    match s.dashboard.state() {
        State::Ready(v) => {
            sections.push(tiles(s, v, th, cx).into_any_element());
            sections.push(needs(s, v, th, cx).into_any_element());
            sections.push(
                list(
                    s,
                    th,
                    "Subscriptions",
                    &v.subscriptions,
                    "No subscriptions seen.",
                    cx,
                )
                .into_any_element(),
            );
            sections.push(
                list(s, th, "Renewals", &v.renewals, "Nothing renews.", cx).into_any_element(),
            );
            sections.push(categories(s, v, th, cx).into_any_element());
            sections.push(sources(s, v, th, cx).into_any_element());
        }
        State::Empty(v) => {
            let (head, body) = match (v, s.dashboard.title()) {
                (Some(_), Some(month)) => (
                    format!("Nothing in {month}."),
                    "No spending, income, subscriptions or bills were found in what was read \
                     for this month.",
                ),
                _ => (
                    "No months to show yet.".to_owned(),
                    "Once Larch has read your statements, bills and receipts, each month's \
                     spending shows here, with the line every number came from.",
                ),
            };
            sections.push(message(th, None, &head, body).into_any_element());
            if let Some(v) = v {
                sections.push(sources(s, v, th, cx).into_any_element());
            }
        }
        State::Loading => {
            let month = s.dashboard.title().unwrap_or_default();
            sections.push(
                message(
                    th,
                    None,
                    &format!("Adding up {month}…"),
                    "The figures show here when the ledger has read the month.",
                )
                .into_any_element(),
            );
        }
        State::Failed(why) => {
            let month = s.dashboard.title().unwrap_or_default();
            sections.push(
                message(
                    th,
                    Some(th.lose.into()),
                    &format!("{month} could not be shown."),
                    &format!("The ledger said: {why}"),
                )
                .into_any_element(),
            );
        }
    }
    let column = div()
        .id("dashboard")
        .flex_1()
        .min_w_0()
        .h_full()
        .overflow_y_scroll()
        .track_scroll(&s.dash_scroll)
        .px(u(40.))
        .pt(u(30.))
        .pb(u(48.))
        .flex()
        .flex_col()
        .items_center()
        .gap(u(26.))
        .children(
            sections
                .into_iter()
                .map(|el| div().w_full().max_w(u(980.)).child(el)),
        );
    let beside = s.room >= PANEL_ROOM;
    let panel = s.dashboard.panel().map(|p| panel(&p, th, beside, cx));
    div()
        .key_context("Dashboard")
        .track_focus(&s.dash_focus)
        .on_action(cx.listener(|s, _: &NextStop, _, cx| {
            s.dashboard.next();
            reveal(s);
            cx.notify();
        }))
        .on_action(cx.listener(|s, _: &PrevStop, _, cx| {
            s.dashboard.prev();
            reveal(s);
            cx.notify();
        }))
        .on_action(cx.listener(|s, _: &Activate, _, cx| {
            // The months switched between are in the model already: the page asks the core
            // for nothing yet.
            s.dashboard.activate();
            reveal(s);
            cx.notify();
        }))
        .relative()
        .size_full()
        .flex()
        .overflow_hidden()
        .child(column)
        .children(panel)
}

/// The month's name, when it was made, and the switcher.
fn header(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let m = &s.dashboard;
    let switch = |stop: Stop, to: Option<chrono::NaiveDate>, cx: &mut Context<Ecl>| {
        let (arrow, id) = match stop {
            Stop::Earlier => ("‹", "dash-earlier"),
            _ => ("›", "dash-later"),
        };
        let Some(to) = to else {
            // Nothing that way: the arrow alone, unpressable, so the title does not move.
            return div()
                .px(u(14.))
                .py(u(7.))
                .text_size(u(13.5))
                .text_color(th.ink3)
                .child(arrow)
                .into_any_element();
        };
        let name = crate::dashboard_model::title(to);
        let label = match stop {
            Stop::Earlier => format!("{arrow} {name}"),
            _ => format!("{name} {arrow}"),
        };
        let on = m.cursor() == Some(stop);
        button(
            th,
            id,
            label,
            Btn::Ghost,
            cx.listener(move |s, _, w, cx| {
                w.focus(&s.dash_focus);
                s.dashboard.show(to);
                cx.notify();
            }),
        )
        .relative()
        .when(on, |d| d.child(ring(th, 9.)))
        .into_any_element()
    };
    let made = m.view().map(|v| v.as_of.clone());
    div()
        .flex()
        .flex_wrap()
        .items_end()
        .gap(u(12.))
        .child(
            div()
                .flex_1()
                .min_w(u(240.))
                .flex()
                .flex_col()
                .gap(u(6.))
                .child(eyebrow(th, "Money"))
                .child(serif(m.title().unwrap_or_else(|| "Dashboard".into()), 36.))
                .children(made.map(|t| div().text_size(u(13.)).text_color(th.ink3).child(t))),
        )
        .child(
            div()
                .flex()
                .gap(u(8.))
                .child(switch(Stop::Earlier, m.earlier(), cx))
                .child(switch(Stop::Later, m.later(), cx)),
        )
}

/// The keyboard's ring around the stop it is on, for an element of corner `radius` that is
/// `relative`: a border laid over it, just outside, so nothing under it moves or is filled.
fn ring(th: &Theme, radius: f32) -> Div {
    let out = px(-4.);
    div()
        .absolute()
        .top(out)
        .left(out)
        .right(out)
        .bottom(out)
        .rounded(u(radius + 3.))
        .border_2()
        .border_color(th.accent)
}

/// `el`, of corner `radius`, as figure `f`: a click opens its sources and gives the page the keys;
/// the keyboard's stop is ringed, and the open figure tinted.
fn figure(
    s: &Ecl,
    th: &Theme,
    f: Figure,
    radius: f32,
    el: Div,
    cx: &mut Context<Ecl>,
) -> Stateful<Div> {
    let on = s.dashboard.cursor() == Some(Stop::Figure(f));
    let open = s.dashboard.open() == Some(f);
    let hover = fade(th.accent, 0.06);
    el.id(gpui::ElementId::Name(format!("dash-{f:?}").into()))
        .cursor_pointer()
        .when(open, |d| d.bg(fade(th.accent, 0.1)))
        .when(!open, |d| d.hover(move |st| st.bg(hover)))
        .relative()
        .when(on, |d| d.child(ring(th, radius)))
        .on_click(cx.listener(move |s, _, w, cx| {
            w.focus(&s.dash_focus);
            s.dashboard.select(f);
            cx.notify();
        }))
}

/// The four headline tiles.
fn tiles(s: &Ecl, v: &View, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    div()
        .flex()
        .flex_wrap()
        .gap(u(14.))
        .children(v.tiles.iter().map(|t| {
            let el = card(th)
                .flex_1()
                .flex_basis(u(200.))
                .min_w(u(180.))
                .gap(u(6.))
                .child(eyebrow(th, t.label.clone()))
                .children(t.values.iter().map(|v| serif(v.clone(), 26.)))
                .children(
                    t.note
                        .clone()
                        .map(|n| div().text_size(u(13.)).text_color(th.ink2).child(n)),
                );
            figure(s, th, t.figure, 14., el, cx)
        }))
}

/// A row of a list: who, what else, and the amount at the right. A row of `kind` (Needs a look)
/// is edged in ember as Home's Needs you rows are, and says its kind in words.
fn row(s: &Ecl, th: &Theme, r: &Row, kind: Option<&str>, cx: &mut Context<Ecl>) -> Stateful<Div> {
    let el = div()
        .when(kind.is_some(), |d| {
            d.bg(th.sunk).border_l(u(3.)).border_color(th.ember)
        })
        .flex()
        .items_center()
        .gap(u(16.))
        .px(u(14.))
        .py(u(10.))
        .rounded(u(10.))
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
                        // Words, not a colour: what kind of row this is in a mixed list.
                        .children(kind.map(|k| eyebrow(th, k.to_owned()).flex_none()))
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
                        .text_color(th.ink2)
                        .child(r.detail.clone()),
                ),
        )
        .child(
            div()
                .flex_none()
                .text_size(u(14.5))
                .font_weight(FontWeight::SEMIBOLD)
                .child(r.amount.clone()),
        );
    figure(s, th, r.figure, 10., el, cx)
}

/// A titled card of rows, or the words for none.
fn list(s: &Ecl, th: &Theme, title: &str, rows: &[Row], none: &str, cx: &mut Context<Ecl>) -> Div {
    card(th)
        .gap(u(4.))
        .child(eyebrow(th, format!("{title} · {}", rows.len())).pb(u(6.)))
        .when(rows.is_empty(), |d| d.child(quiet(th, none)))
        .children(rows.iter().map(|r| row(s, th, r, None, cx)))
}

/// Price changes and bills due: what the user may want to act on.
fn needs(s: &Ecl, v: &View, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let n = v.price_changes.len() + v.bills.len();
    card(th)
        .gap(u(8.))
        .child(eyebrow(th, format!("Needs a look · {n}")))
        .when(n == 0, |d| {
            d.child(quiet(th, "No price changes, and no bills due."))
        })
        .children(
            (v.price_changes.iter().map(|r| (r, "Price change")))
                .chain(v.bills.iter().map(|r| (r, "Bill due")))
                .map(|(r, kind)| row(s, th, r, Some(kind), cx)),
        )
}

/// Spending by category: a plain bar per currency, the amount written beside it.
fn categories(s: &Ecl, v: &View, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    card(th)
        .gap(u(4.))
        .child(eyebrow(th, "Spending by category").pb(u(6.)))
        .when(v.mixed, |d| {
            d.child(quiet(
                th,
                "Sums in different currencies are not added together; each bar compares \
                 within its own currency.",
            ))
        })
        .when(v.categories.is_empty(), |d| {
            d.child(quiet(th, "Nothing spent."))
        })
        .children(v.categories.iter().map(|c| {
            let el = div()
                .flex()
                .items_center()
                .gap(u(16.))
                .px(u(14.))
                .py(u(8.))
                .rounded(u(10.))
                .child(
                    div()
                        .w(u(120.))
                        .flex_none()
                        .text_size(u(14.))
                        .font_weight(FontWeight::MEDIUM)
                        .child(c.name),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(u(6.))
                        .children(c.bars.iter().map(|b| {
                            div()
                                .flex()
                                .items_center()
                                .gap(u(12.))
                                // The bar's basis in words: lengths compare within a currency.
                                .when(v.mixed, |d| d.child(tag(th, b.currency)))
                                .child(div().flex_1().min_w_0().child(bar(
                                    th,
                                    &[(b.share, th.accent.into())],
                                    8.,
                                )))
                                .child(
                                    div()
                                        .w(u(120.))
                                        .flex_none()
                                        .flex()
                                        .justify_end()
                                        .text_size(u(14.))
                                        .child(b.amount.clone()),
                                )
                        })),
                );
            figure(s, th, c.figure, 10., el, cx)
        }))
}

/// What the figures rest on: the coverage line, and each source left out and why.
fn sources(s: &Ecl, v: &View, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let line = div()
        .px(u(14.))
        .py(u(10.))
        .rounded(u(10.))
        .text_size(u(14.5))
        .font_weight(FontWeight::SEMIBOLD)
        .child(v.coverage.clone());
    card(th)
        .gap(u(4.))
        .child(eyebrow(th, "Sources").pb(u(6.)))
        .child(figure(s, th, Figure::Coverage, 10., line, cx))
        .children(v.left_out.iter().map(|r| {
            div()
                .px(u(14.))
                .py(u(4.))
                .text_size(u(13.))
                .text_color(th.ink2)
                .child(format!(
                    "{} · {}{}{}",
                    r.what,
                    r.file,
                    if r.place.is_empty() {
                        String::new()
                    } else {
                        format!(", {}", r.place)
                    },
                    r.why
                        .as_ref()
                        .map(|w| format!(" — {w}"))
                        .unwrap_or_default()
                ))
        }))
}

/// A month with nothing to draw: a heading and a line, edged in `edge` for an error.
fn message(th: &Theme, edge: Option<Hsla>, head: &str, body: &str) -> Div {
    card(th)
        .py(u(28.))
        .when_some(edge, |d, c| d.border_l(u(3.)).border_color(c))
        .child(serif(head.to_owned(), 26.))
        .child(
            div()
                .text_size(u(14.5))
                .text_color(th.ink2)
                .child(body.to_owned()),
        )
}

/// A quiet line in a card: what a list says when it has nothing.
fn quiet(th: &Theme, t: &str) -> Div {
    div()
        .px(u(14.))
        .py(u(6.))
        .text_size(u(14.))
        .text_color(th.ink2)
        .child(t.to_owned())
}

/// The open figure's sources: beside the month, or over its right side on a narrow page.
fn panel(p: &Panel, th: &Theme, beside: bool, cx: &mut Context<Ecl>) -> AnyElement {
    let body = div()
        .id("dash-sources")
        .w(u(PANEL_W))
        .flex_none()
        .h_full()
        .overflow_y_scroll()
        .bg(th.side)
        .border_l_1()
        .border_color(th.line)
        .px(u(24.))
        .py(u(26.))
        .flex()
        .flex_col()
        .gap(u(12.))
        .child(
            div()
                .flex()
                .items_center()
                .child(div().flex_1().child(eyebrow(th, "Sources")))
                .child(button(
                    th,
                    "dash-close",
                    "Close",
                    Btn::Ghost,
                    cx.listener(|s, _, w, cx| {
                        w.focus(&s.dash_focus);
                        s.dashboard.close();
                        cx.notify();
                    }),
                )),
        )
        .child(serif(p.title.clone(), 22.))
        .children(
            p.value
                .iter()
                .map(|v| div().text_size(u(14.)).text_color(th.ink2).child(v.clone())),
        )
        .child(div().h(u(1.)).bg(th.line))
        .when(p.rows.is_empty(), |d| {
            d.child(
                div()
                    .text_size(u(13.5))
                    .text_color(th.ink2)
                    .child("Nothing was left out."),
            )
        })
        .children(p.rows.iter().map(|r| source(th, r)));
    if beside {
        body.into_any_element()
    } else {
        div()
            .absolute()
            .top_0()
            .right_0()
            .h_full()
            .shadow(shadow(th))
            .child(body)
            .into_any_element()
    }
}

/// A source line: what the entry is, where its line is, and the line as Rust copied it.
fn source(th: &Theme, r: &SourceRow) -> Div {
    let place = if r.place.is_empty() {
        r.file.clone()
    } else if r.file.is_empty() {
        r.place.clone()
    } else {
        format!("{} · {}", r.file, r.place)
    };
    div()
        .flex()
        .flex_col()
        .gap(u(5.))
        .pb(u(10.))
        .border_b_1()
        .border_color(th.line)
        .child(
            div()
                .text_size(u(13.5))
                .font_weight(FontWeight::SEMIBOLD)
                .child(r.what.clone()),
        )
        .when(!place.is_empty(), |d| {
            d.child(div().text_size(u(12.5)).text_color(th.ink2).child(place))
        })
        .children(r.quote.clone().map(|q| {
            div()
                .px(u(10.))
                .py(u(7.))
                .rounded(u(6.))
                .bg(th.sunk)
                .border_l(u(2.))
                .border_color(th.line)
                .child(mono(q).text_color(th.ink))
        }))
        .children(
            r.why
                .clone()
                .map(|w| div().text_size(u(13.)).text_color(th.ink2).child(w)),
        )
}
