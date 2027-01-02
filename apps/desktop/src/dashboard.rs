//! The Dashboard page: one month of the money ledger, drawn from its presentation model
//! (dashboard_model.rs), which words every figure, the refresh and the empty states. The calls to
//! the core sit at the end of this file (`load`, `refresh`, `add`, …): each runs off the draw
//! path through `Ecl::call`, and its answer goes to the model. Under `--demo` there is no core,
//! and the page has nothing to show.
//!
//! Every figure says its value in text, never by colour alone, and is a keyboard stop: Tab and
//! Shift-Tab move through the month switcher and the figures, Enter or Space opens a figure's
//! sources (or switches the month), and Esc closes the sources through the window's Dismiss.

use std::path::Path;

use chrono::{Datelike, Local, Months, NaiveDate};
use gpui::{
    AnyElement, Bounds, Context, Div, FontWeight, Hsla, InteractiveElement, IntoElement,
    KeyBinding, ParentElement, PathPromptOptions, Pixels, Stateful, StatefulInteractiveElement,
    Styled, actions, canvas, div, point, prelude::FluentBuilder, px,
};
use larch_app::contract::Health;

use crate::dashboard_model::{
    FIRST_RUN, Figure, MONTHS, Month, NONE_FOUND, Panel, Row, SourceRow, State, Status, Stop, View,
};
use crate::theme::{Theme, fade};
use crate::ui::{Btn, Ecl, Page, bar, button, card, eyebrow, mono, serif, shadow, tag, u};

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

/// Brings the keyboard's stop into view as it is next drawn (`ring`).
fn reveal(s: &Ecl) {
    s.dashboard.reveal.set(s.dashboard.cursor().is_some());
}

/// How far to scroll `view` to bring `row` into it, with a little room around it: nothing when it is
/// there already, and to its top when it is taller than the view.
fn into_view(view: Bounds<Pixels>, row: Bounds<Pixels>) -> Pixels {
    let (top, bottom) = (view.top() + px(12.), view.bottom() - px(12.));
    if row.top() < top || row.size.height > bottom - top {
        top - row.top()
    } else {
        (bottom - row.bottom()).min(px(0.))
    }
}

/// The page: the month, and beside or over it the open figure's sources.
pub fn page(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let mut sections: Vec<AnyElement> = vec![header(s, th, cx).into_any_element()];
    let state = s.dashboard.state();
    match state {
        State::FirstRun => sections.push(first_run(s, th, cx).into_any_element()),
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
            let (head, body) = s.dashboard.empty_words(v);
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
    // The sources and connected apps, under the month.
    if s.dashboard.has_sources() && !matches!(state, State::FirstRun) {
        sections.push(added(s, th, cx).into_any_element());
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
        // At most 980 wide by shrinking from a 980 basis, as the chat's column is and for its
        // reason: under `w_full().max_w(..)` a wide window measured each section too short.
        .children(sections.into_iter().map(|el| {
            (div().w_full().flex().justify_center())
                .child(div().flex_basis(u(980.)).min_w_0().child(el))
        }));
    let beside = s.room >= PANEL_ROOM;
    let panel = s.dashboard.panel().map(|p| panel(&p, th, beside, cx));
    div()
        .key_context("Dashboard")
        .track_focus(&s.dash_focus)
        .on_action(cx.listener(|s, _: &NextStop, _, cx| {
            s.dashboard.next();
            reveal(s);
            lines(s, cx);
            cx.notify();
        }))
        .on_action(cx.listener(|s, _: &PrevStop, _, cx| {
            s.dashboard.prev();
            reveal(s);
            lines(s, cx);
            cx.notify();
        }))
        .on_action(cx.listener(|s, _: &Activate, _, cx| {
            // The months switched between are in the model already, read with the page.
            s.dashboard.activate();
            reveal(s);
            lines(s, cx);
            cx.notify();
        }))
        .relative()
        .size_full()
        .flex()
        .overflow_hidden()
        .child(column)
        .children(panel)
}

/// The month's name and the switcher; under them, once the sources are known, the refresh.
fn header(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(u(16.))
        .child(title(s, th, cx))
        .when(s.dashboard.has_sources(), |d| d.child(controls(s, th, cx)))
}

/// The month's name and the switcher. No date: the ledger's figures are added up as the page opens,
/// and the page is not told when the documents behind them were read.
fn title(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Div {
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
        .when(on, |d| d.child(ring(s, th, 9.)))
        .into_any_element()
    };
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
                .child(serif(m.title().unwrap_or_else(|| "Dashboard".into()), 36.)),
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
/// `relative`: a border laid over it, just outside, so nothing under it moves or is filled. Laid out
/// for the first time after the keyboard moved to it, it scrolls the page to itself; its section may
/// be taller than the window, so scrolling to that did not show it.
fn ring(s: &Ecl, th: &Theme, radius: f32) -> Div {
    let out = px(-4.);
    let (reveal, scroll) = (s.dashboard.reveal.clone(), s.dash_scroll.clone());
    let follow = canvas(
        move |at, window, _| {
            let by = into_view(scroll.bounds(), at);
            if reveal.take() && by != px(0.) {
                let was = scroll.offset();
                scroll.set_offset(point(was.x, was.y + by));
                window.request_animation_frame();
            }
        },
        |_, _, _, _| {},
    );
    div()
        .debug_selector(|| "dash-ring".into())
        .absolute()
        .top(out)
        .left(out)
        .right(out)
        .bottom(out)
        .rounded(u(radius + 3.))
        .border_2()
        .border_color(th.accent)
        .child(follow.size_full())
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
        .when(on, |d| d.child(ring(s, th, radius)))
        .on_click(cx.listener(move |s, _, w, cx| {
            w.focus(&s.dash_focus);
            s.dashboard.select(f);
            lines(s, cx);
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
            d.child(quiet(th, &format!("{NONE_FOUND}.")))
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
        .child(quiet(
            th,
            &format!("The Dashboard shows the last {MONTHS} months. Older figures are kept but not shown."),
        ))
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
                    .child(p.none.clone()),
            )
        })
        .children((p.rows.iter().enumerate()).map(|(i, r)| source(th, i, r, cx)));
    if beside {
        body.into_any_element()
    } else {
        div()
            .absolute()
            .top_0()
            .right_0()
            .h_full()
            .shadow(shadow(th))
            // Over the page, so a click on the panel stays on it.
            .occlude()
            .child(body)
            .into_any_element()
    }
}

/// A source line: what the entry is, where its line is, the line as Rust copied it, and for a
/// line in a file, Open file.
fn source(th: &Theme, i: usize, r: &SourceRow, cx: &mut Context<Ecl>) -> Div {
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
        .children(r.open.clone().map(|path| {
            div().flex().child(button(
                th,
                format!("dash-open-{i}"),
                "Open file",
                Btn::Ghost,
                cx.listener(move |s, _, _, cx| open_file(s, &path, cx)),
            ))
        }))
}

/// The page before any source is added: what it does, and the two ways to add one.
fn first_run(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    // Before any source, a connected app that can be read is offered beside the files.
    let ready: Vec<_> = (s.dashboard.apps(&s.mcp.servers).into_iter())
        .filter(|a| a.add.is_some())
        .collect();
    message(th, None, "See where your money goes.", FIRST_RUN)
        .gap(u(10.))
        .child(add_buttons(th, cx))
        .when(!ready.is_empty(), |d| {
            d.child(eyebrow(th, "Or read a connected app").pt(u(6.)))
                .children(ready.into_iter().map(|a| app_row(th, a, cx)))
        })
}

/// A connected app's row: how it is and, for one that can be read, Add.
fn app_row(th: &Theme, a: crate::dashboard_model::ConnectedApp, cx: &mut Context<Ecl>) -> Div {
    div()
        .flex()
        .items_center()
        .gap(u(12.))
        .child(div().flex_1().min_w_0().child(quiet(th, &a.label)))
        .when_some(a.add, |d, id| {
            d.child(div().px(u(14.)).child(button(
                th,
                format!("dash-add-app-{id}"),
                "Add",
                Btn::Ghost,
                cx.listener(move |s, _, _, cx| add_app(s, id.clone(), cx)),
            )))
        })
}

/// Add a folder, and Add a mail export.
fn add_buttons(th: &Theme, cx: &mut Context<Ecl>) -> Div {
    div()
        .flex()
        .flex_wrap()
        .gap(u(8.))
        .child(button(
            th,
            "dash-add-folder",
            "Add a folder",
            Btn::Primary,
            cx.listener(|s, _, _, cx| add(s, false, cx)),
        ))
        .child(button(
            th,
            "dash-add-mail",
            "Add a mail export",
            Btn::Outline,
            cx.listener(|s, _, _, cx| add(s, true, cx)),
        ))
}

/// The refresh: where it is in words, Refresh or Cancel, and a link to Models when no model is
/// ready to read with.
fn controls(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let status = s.dashboard.status();
    let running = status.as_ref().is_some_and(|st| st.running);
    let act = if running {
        button(
            th,
            "dash-cancel",
            "Cancel",
            Btn::Ghost,
            cx.listener(|s, _, _, cx| cancel(s, cx)),
        )
    } else {
        button(
            th,
            "dash-refresh",
            "Refresh",
            Btn::Primary,
            cx.listener(|s, _, _, cx| refresh(s, cx)),
        )
    };
    div()
        .flex()
        .items_start()
        .gap(u(14.))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .children(status.map(|st| status_line(&st, th, cx))),
        )
        .child(act)
}

/// The refresh's line: its heading, its counts or reason, the sources it could not read and why.
fn status_line(st: &Status, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(u(4.))
        .pl(u(12.))
        .border_l(u(3.))
        .border_color(if st.trouble { th.lose } else { th.line })
        .child(
            div()
                .text_size(u(14.))
                .font_weight(FontWeight::SEMIBOLD)
                .child(st.head.clone()),
        )
        .when(!st.detail.is_empty(), |d| {
            d.child(
                div()
                    .text_size(u(13.))
                    .text_color(th.ink2)
                    .child(st.detail.clone()),
            )
        })
        .children(st.problems.iter().map(|p| {
            div()
                .text_size(u(13.))
                .text_color(th.ink2)
                .child(format!("{} — {}", p.source, p.reason))
        }))
        .when(st.to_models, |d| {
            d.child(div().flex().pt(u(4.)).child(button(
                th,
                "dash-models",
                "Go to Models",
                Btn::Outline,
                cx.listener(|s, _, _, cx| s.go(Page::Models, cx)),
            )))
        })
}

/// The sources the dashboard reads, each with Remove, the ways to add one, and the connected
/// apps with a link to Tools.
fn added(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let list = s.dashboard.sources();
    let connected = s.dashboard.apps(&s.mcp.servers);
    card(th)
        .gap(u(6.))
        .child(eyebrow(th, format!("Read from · {}", list.len())).pb(u(6.)))
        .when(list.is_empty(), |d| d.child(quiet(th, "No sources added.")))
        .children(list.into_iter().map(|a| {
            let id = a.id.clone();
            div()
                .flex()
                .items_center()
                .gap(u(12.))
                .px(u(14.))
                .py(u(6.))
                .child(tag(th, a.kind).flex_none())
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_size(u(13.5))
                        .child(a.path),
                )
                .child(button(
                    th,
                    format!("dash-remove-{}", a.id),
                    "Remove",
                    Btn::Ghost,
                    cx.listener(move |s, _, _, cx| remove(s, id.clone(), cx)),
                ))
        }))
        .child(div().px(u(14.)).pt(u(4.)).child(add_buttons(th, cx)))
        .child(eyebrow(th, "Connected apps").pt(u(14.)).pb(u(4.)))
        .when(connected.is_empty(), |d| {
            d.child(quiet(th, "No connected apps are turned on."))
        })
        .children(connected.into_iter().map(|a| app_row(th, a, cx)))
        .child(div().flex().px(u(14.)).pt(u(4.)).child(button(
            th,
            "dash-tools",
            "Open Tools",
            Btn::Ghost,
            cx.listener(|s, _, _, cx| s.go(Page::Mcp, cx)),
        )))
}

/// This month's first day.
fn this_month() -> chrono::NaiveDate {
    let today = Local::now().date_naive();
    today.with_day(1).unwrap_or(today)
}

/// Reads the page from the core when it opens: the sources added, the months and the connected
/// apps. Under `--demo` there is no core, and nothing is read.
pub fn load(s: &mut Ecl, cx: &mut Context<Ecl>) {
    if s.core.is_none() {
        return;
    }
    read(s, cx);
    s.mcp_refresh(cx);
}

/// Reads the sources added and the months from the core: what the page and Home's card show.
/// Under `--demo` there is no core, and nothing is read.
pub fn read(s: &mut Ecl, cx: &mut Context<Ecl>) {
    if s.core.is_none() {
        return;
    }
    if s.dashboard.title().is_none() {
        s.dashboard.set(this_month(), Month::Loading);
    }
    s.call(
        cx,
        |c| c.dashboard_sources(),
        |s, v, _| s.dashboard.set_sources(v),
    );
    read_months(s, cx);
}

/// Home's "This month" card: the month's spending, the bills due and the price changes, each a
/// link to its section of the page. None without a source, or before a month is made.
pub fn home_card(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Option<Div> {
    let h = s.dashboard.headline(Local::now().date_naive())?;
    let month = h.month;
    let link = |i: usize, label: &str, text: String, to: Option<Stop>, cx: &mut Context<Ecl>| {
        div()
            .id(gpui::ElementId::Name(format!("home-month-{i}").into()))
            .flex()
            .flex_col()
            .gap(u(4.))
            .flex_1()
            .min_w(u(180.))
            .px(u(14.))
            .py(u(10.))
            .rounded(u(10.))
            .cursor_pointer()
            .hover(|st| st.bg(fade(th.accent, 0.06)))
            .child(eyebrow(th, label.to_owned()))
            .child(
                div()
                    .text_size(u(15.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(text),
            )
            .on_click(cx.listener(move |s, _, w, cx| {
                s.go(Page::Dashboard, cx);
                if s.page != Page::Dashboard {
                    return;
                }
                s.dashboard.go_to(month, to);
                w.focus(&s.dash_focus);
                reveal(s);
                cx.notify();
            }))
    };
    let mut card = card(th).gap(u(6.)).child(eyebrow(th, h.eyebrow.clone()));
    if let Some(why) = h.failed {
        card = card.child(link(
            0,
            "Dashboard",
            format!("Could not be shown: {why}"),
            None,
            cx,
        ));
    }
    let lines: Vec<_> = (h.lines.into_iter().enumerate())
        .map(|(i, l)| link(i, l.label, l.text, l.to, cx))
        .collect();
    Some(card.when(!lines.is_empty(), |d| {
        d.child(div().flex().flex_wrap().gap(u(8.)).children(lines))
    }))
}

/// Reads this month and the ones before it (`MONTHS`) from the ledger. A month that cannot be
/// read is shown failed, with why.
fn read_months(s: &mut Ecl, cx: &mut Context<Ecl>) {
    let this = this_month();
    let read = s.dashboard.reading();
    s.try_call(
        cx,
        move |c| {
            let months: Vec<NaiveDate> = (0..MONTHS)
                .filter_map(|k| this.checked_sub_months(Months::new(k)))
                .collect();
            c.dashboard_summaries(&months)
        },
        move |s, v, _| {
            s.dashboard.read_as_of(read, &v);
        },
        move |s, e, _| {
            if s.dashboard.latest(read) {
                s.dashboard.set(this, Month::Failed(e));
                s.dashboard.show(this);
            }
        },
    );
}

/// A refresh event: its progress, or its end, after which the months are read again.
pub fn on_refresh(s: &mut Ecl, e: larch_app::contract::DashboardRefresh, cx: &mut Context<Ecl>) {
    if s.dashboard.on_refresh(e) {
        read_months(s, cx);
    }
}

/// Starts the refresh. The core's refusal is shown on the page, with a link to Models when no
/// model is ready.
fn refresh(s: &mut Ecl, cx: &mut Context<Ecl>) {
    if !s.dashboard.starting() {
        return;
    }
    let no_model = s.core.is_some() && s.st.health != Health::Ready;
    s.try_call(
        cx,
        |c| c.dashboard_refresh(),
        |s, (), _| s.dashboard.started(),
        move |s, e, _| s.dashboard.refused(e, no_model),
    );
}

/// Asks the running refresh to stop.
fn cancel(s: &mut Ecl, cx: &mut Context<Ecl>) {
    s.call(
        cx,
        |c| c.dashboard_cancel(),
        |s, (), _| s.dashboard.stopping(),
    );
}

/// Adds a source the picker gives: a folder, or a mail export when `mail`.
fn add(s: &mut Ecl, mail: bool, cx: &mut Context<Ecl>) {
    let o = PathPromptOptions {
        files: mail,
        directories: !mail,
        multiple: false,
        prompt: Some("Add".into()),
    };
    s.pick(
        o,
        move |s, paths, cx| {
            let Some(path) = paths.and_then(|p| p.into_iter().next()) else {
                return;
            };
            let Some(path) = path.to_str().map(str::to_owned) else {
                s.say(format!(
                    "Larch cannot add {}: its name is not valid text.",
                    path.display()
                ));
                return;
            };
            s.call(
                cx,
                move |c| {
                    if mail {
                        c.dashboard_add_mail(&path)
                    } else {
                        c.dashboard_add_folder(&path)
                    }
                },
                |s, v, _| s.dashboard.set_sources(v),
            );
        },
        cx,
    );
}

/// Adds the connected app whose MCP server is `id` as a source; the core says why when it
/// cannot (a tool not labelled read-only, an app it does not know how to read).
fn add_app(s: &mut Ecl, id: String, cx: &mut Context<Ecl>) {
    s.call(
        cx,
        move |c| c.dashboard_add_connection(&id),
        |s, v, _| s.dashboard.set_sources(v),
    );
}

/// Removes the source `id`, and what was read from it with it: the open figure closes, and the
/// page and Home's card read the months again.
fn remove(s: &mut Ecl, id: String, cx: &mut Context<Ecl>) {
    s.call(
        cx,
        move |c| c.dashboard_remove_source(&id),
        |s, v, cx| {
            s.dashboard.set_sources(v);
            s.dashboard.close();
            read_months(s, cx);
        },
    );
}

/// Asks the core for the lines behind the open figure, when the page was not given them.
fn lines(s: &mut Ecl, cx: &mut Context<Ecl>) {
    let Some((month, figure, ids)) = s.dashboard.wanted() else {
        return;
    };
    s.dashboard.asked(month, figure);
    s.try_call(
        cx,
        move |c| c.dashboard_entry_sources(&ids),
        move |s, got, _| s.dashboard.answered(month, figure, Ok(got)),
        move |s, e, _| s.dashboard.answered(month, figure, Err(e)),
    );
}

/// Opens the file a source line is in with the system's app for it.
fn open_file(s: &mut Ecl, path: &Path, cx: &mut Context<Ecl>) {
    if !path.is_file() {
        s.say(format!("{} is no longer there.", path.display()));
    } else {
        cx.open_with_system(path);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use gpui::{Entity, TestAppContext, VisualTestContext, size};
    use larch_app::contract::{
        LedgerCoverage, LedgerDropped, LedgerMoney, LedgerOrigin, LedgerSubscription,
        LedgerSummary, LedgerTotal,
    };

    use super::*;

    /// The Dashboard in a window of `w` by `h`, on a month of 30 subscriptions and three dropped
    /// numbers whose lines are wider than a section.
    fn open(cx: &mut TestAppContext, w: f32, h: f32) -> (Entity<Ecl>, &mut VisualTestContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        let d = |m, day| NaiveDate::from_ymd_opt(2026, m, day).unwrap();
        let origin = LedgerOrigin::File {
            path: "/home/sam/Statements/a.pdf".into(),
        };
        let summary = LedgerSummary {
            month: d(11, 1),
            as_of: d(11, 28),
            spent: BTreeMap::new(),
            income: LedgerTotal::default(),
            subscriptions: (0..30)
                .map(|i| LedgerSubscription {
                    payee: format!("Tuneline {i}"),
                    amount: LedgerMoney::parse("$9.99").unwrap(),
                    cadence: None,
                    last_seen: d(11, 3),
                    entries: vec![],
                })
                .collect(),
            bills: vec![],
            price_changes: vec![],
            renewals: vec![],
            coverage: LedgerCoverage {
                read: 1,
                dropped: vec![
                    LedgerDropped {
                        origin,
                        line: Some(7),
                        reason: "the line does not show this sum in words long enough to wrap "
                            .repeat(3),
                    };
                    3
                ],
                ..LedgerCoverage::default()
            },
        };
        cx.simulate_resize(size(px(w), px(h)));
        app.update_in(cx, |s, _, cx| {
            s.tour = None;
            s.go(Page::Dashboard, cx);
            s.dashboard
                .set(d(11, 1), Month::Ready(Box::new(View::of(&summary, &[]))));
            s.dashboard.show(d(11, 1));
            cx.notify();
        });
        cx.run_until_parked();
        (app, cx)
    }

    /// Draws the frame that follows one that asked for it.
    fn next_frame(app: &Entity<Ecl>, cx: &mut VisualTestContext) {
        app.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
    }

    /// Every section is as tall as its text on a window wider than the page's text: it was measured
    /// at the window's width, where a line that wraps on the page does not, and the next card lay
    /// over its end.
    #[gpui::test]
    fn a_wide_window_leaves_each_section_its_height(cx: &mut TestAppContext) {
        let (app, cx) = open(cx, 1400., 900.);
        let sections = |cx: &mut VisualTestContext| {
            app.read_with(cx, |s, _| {
                (0..7)
                    .map_while(|i| s.dash_scroll.bounds_for_item(i))
                    .map(|b| b.size.height)
                    .collect::<Vec<Pixels>>()
            })
        };
        let narrow = sections(cx);
        assert_eq!(narrow.len(), 7);
        cx.simulate_resize(size(px(1920.), px(900.)));
        next_frame(&app, cx);
        // Half a pixel of rounding aside.
        for (i, (wide, narrow)) in sections(cx).into_iter().zip(narrow).enumerate() {
            assert!((wide - narrow).abs() < px(1.), "{i}: {wide} for {narrow}");
        }
    }

    /// Tab keeps the ringed row in sight through a list taller than the window, and moves the page
    /// no further than that takes.
    #[gpui::test]
    fn tab_through_a_long_list_keeps_the_ring_in_sight(cx: &mut TestAppContext) {
        let (app, cx) = open(cx, 1400., 700.);
        let stops = app.read_with(cx, |s, _| s.dashboard.stops().len());
        assert!(stops > 30);
        let mut last: Option<Bounds<Pixels>> = None;
        for _ in 0..stops {
            app.update_in(cx, |s, _, cx| {
                s.dashboard.next();
                reveal(s);
                cx.notify();
            });
            cx.run_until_parked();
            next_frame(&app, cx);
            let ring = cx.debug_bounds("dash-ring").expect("a ring is drawn");
            let view = app.read_with(cx, |s, _| s.dash_scroll.bounds());
            let stop = app.read_with(cx, |s, _| s.dashboard.cursor());
            assert!(
                ring.top() >= view.top() && ring.bottom() <= view.bottom(),
                "{stop:?}: {ring:?} in {view:?}"
            );
            // Row after row, the ring goes down the page or stays: the page never jumps back.
            if let (Some(last), Some(Stop::Figure(Figure::Subscription(1..)))) = (last, stop) {
                assert!(ring.top() + px(1.) >= last.top(), "{stop:?}");
            }
            last = Some(ring);
        }
    }
}
