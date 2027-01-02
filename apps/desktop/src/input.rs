//! A text field: one line (search, a port, a fact) or a wrapping, growing one (the composer).
//! Adapted from gpui 0.2.2's examples/input.rs (Apache-2.0): IME, selection and the clipboard as
//! there, plus wrapping, several lines, Up/Down, Undo and Enter to send.

use std::ops::Range;
use std::time::{Duration, Instant};

use gpui::{
    App, Bounds, ClipboardItem, Context, CursorStyle, ElementId, ElementInputHandler, Entity,
    EntityInputHandler, EventEmitter, FocusHandle, Focusable, GlobalElementId, LayoutId,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, PaintQuad, Pixels, Point,
    ScrollWheelEvent, SharedString, Style, TextAlign, TextRun, UTF16Selection, Window, WrappedLine,
    actions, div, fill, point, prelude::*, px, relative, size,
};
use unicode_segmentation::UnicodeSegmentation;

use crate::select::{reach, word};
use crate::theme::{Theme, fade};

actions!(
    text_input,
    [
        Backspace,
        Delete,
        Left,
        Right,
        Up,
        Down,
        SelectLeft,
        SelectRight,
        SelectAll,
        Home,
        End,
        Paste,
        Cut,
        Copy,
        Newline,
        Submit,
        WordLeft,
        WordRight,
        DeleteWord,
        TextStart,
        TextEnd,
        SelectUp,
        SelectDown,
        SelectHome,
        SelectEnd,
        SelectWordLeft,
        SelectWordRight,
        SelectTextStart,
        SelectTextEnd,
        DeleteNextWord,
        DeleteToLineStart,
        Undo,
        Redo
    ]
);

/// Enter in a field: the parent sends or saves.
pub struct Submitted;

/// A paste with no text in a multiline field (the composer): the clipboard's image, or None when
/// the window read none (the parent may ask the OS: `images::os_clipboard_png`).
pub struct PastedImage(pub Option<std::sync::Arc<gpui::Image>>);

/// Image files pasted into a multiline field (Windows: files copied in Explorer).
#[cfg_attr(not(windows), allow(dead_code))]
pub struct PastedFiles(pub Vec<std::path::PathBuf>);

/// How long without a key ends a run of typing or deleting that one Undo takes back.
const PAUSE: Duration = Duration::from_secs(1);

/// The most steps Undo keeps, and the most text in them (an edited file has up to 2 MB). The last
/// step stays whatever its size.
const MAX_STEPS: usize = 200;
const MAX_BYTES: usize = 8 << 20;

/// What an edit is to Undo.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Letters typed and text deleted: a run of either is one step.
    Typed,
    Deleted,
    /// Text an input method composes: one step from its first letter to its commit.
    Composed,
    /// A step of its own: a paste, a cut.
    Whole,
    /// Undo's or Redo's own change.
    Restored,
}

/// One step of Undo: `new` took the place of `old` at byte `at`, with this selected before.
struct Step {
    at: usize,
    old: String,
    new: String,
    sel: Range<usize>,
    reversed: bool,
}

/// A field's steps to undo and to redo, the next at the end of each.
#[derive(Default)]
struct History {
    undo: Vec<Step>,
    redo: Vec<Step>,
    /// The last edit and its time, until the cursor moves: the next may be part of its step.
    run: Option<(Kind, Instant)>,
}

impl History {
    /// Drops a last step that changed nothing: a composition given up.
    fn settle(&mut self) {
        self.undo.pop_if(|s| s.old == s.new);
    }
}

/// A text field's state.
pub struct TextInput {
    focus: FocusHandle,
    /// Only this file changes it: Undo's steps are places in it.
    pub text: String,
    placeholder: SharedString,
    multiline: bool,
    max_rows: usize,
    sel: Range<usize>,
    reversed: bool,
    marked: Option<Range<usize>>,
    history: History,
    /// Each paragraph's start offset, shaped line and top, from the last paint.
    lines: Vec<(usize, WrappedLine, Pixels)>,
    bounds: Option<Bounds<Pixels>>,
    line_height: Pixels,
    scroll: Pixels,
    /// How far a one-line field's text is moved left, so the cursor stays in view.
    scroll_x: Pixels,
    selecting: bool,
    /// The byte a double click fell on: a drag from it goes by words.
    pressed: Option<usize>,
    pub theme: Theme,
    /// A key or token: shown as `*`s (one per byte, so offsets stay the text's) and never copied.
    pub secret: bool,
    /// The right-click menu's window point while it is open.
    menu: Option<Point<Pixels>>,
    /// A multiline field that takes its parent's whole height and scrolls inside it (a file being
    /// edited), instead of growing with its text.
    pub fill: bool,
    /// The wheel moved the view off the cursor: it stays there until the cursor moves or the text
    /// changes.
    away: bool,
}

/// What a secret field shows: `*` for each byte of the text.
fn masked(text: &str) -> String {
    text.chars().map(|c| "*".repeat(c.len_utf8())).collect()
}

impl EventEmitter<Submitted> for TextInput {}
impl EventEmitter<PastedImage> for TextInput {}
impl EventEmitter<PastedFiles> for TextInput {}

impl TextInput {
    /// An empty field; `multiline` wraps and grows to `max_rows` rows.
    pub fn new(
        cx: &mut Context<Self>,
        placeholder: &str,
        multiline: bool,
        max_rows: usize,
        theme: Theme,
    ) -> Self {
        TextInput {
            focus: cx.focus_handle(),
            text: String::new(),
            placeholder: placeholder.to_owned().into(),
            multiline,
            max_rows,
            sel: 0..0,
            reversed: false,
            marked: None,
            history: History::default(),
            lines: Vec::new(),
            bounds: None,
            line_height: px(20.),
            scroll: px(0.),
            scroll_x: px(0.),
            selecting: false,
            pressed: None,
            theme,
            secret: false,
            menu: None,
            fill: false,
            away: false,
        }
    }

    /// Replaces the text and puts the cursor at its end. Undo does not go back past it.
    pub fn set_text(&mut self, text: &str, cx: &mut Context<Self>) {
        self.history = History::default();
        self.text = text.to_owned();
        self.sel = self.text.len()..self.text.len();
        self.marked = None;
        self.moved(cx);
    }

    /// Replaces the text and puts the cursor and the view at its start: a file opened to edit.
    /// Undo does not go back past it.
    pub fn set_text_at_start(&mut self, text: &str, cx: &mut Context<Self>) {
        self.history = History::default();
        self.text = text.to_owned();
        self.sel = 0..0;
        self.reversed = false;
        self.marked = None;
        self.scroll = px(0.);
        self.moved(cx);
    }

    /// Changes the placeholder.
    pub fn set_placeholder(&mut self, p: &str) {
        self.placeholder = p.to_owned().into();
    }

    /// Takes the text out, leaving the field empty and with nothing to undo.
    pub fn take(&mut self, cx: &mut Context<Self>) -> String {
        self.history = History::default();
        let t = std::mem::take(&mut self.text);
        self.sel = 0..0;
        self.marked = None;
        self.scroll = px(0.);
        self.scroll_x = px(0.);
        self.moved(cx);
        t
    }

    fn cursor(&self) -> usize {
        if self.reversed {
            self.sel.start
        } else {
            self.sel.end
        }
    }

    /// Whether the text's last change was Undo's or Redo's, and not one the user typed or pasted.
    pub fn restored(&self) -> bool {
        matches!(self.history.run, Some((Kind::Restored, _)))
    }

    /// Puts `new` over the bytes `r`, the cursor after it, as part of the last step of Undo or a
    /// step of its own. A key or token leaves no copy there.
    fn edit(&mut self, r: Range<usize>, new: &str, kind: Kind, cx: &mut Context<Self>) {
        if !self.secret {
            self.note(&r, new, kind, cx.background_executor().now());
        }
        self.text.replace_range(r.clone(), new);
        self.sel = r.start + new.len()..r.start + new.len();
        self.reversed = false;
        self.marked = None;
        self.away = false;
        cx.notify();
    }

    /// Notes for Undo that `new` is about to go over the bytes `r`.
    fn note(&mut self, r: &Range<usize>, new: &str, kind: Kind, now: Instant) {
        let h = &mut self.history;
        let joins = h.run.is_some_and(|(last, at)| {
            let soon = now.duration_since(at) < PAUSE;
            match last {
                // Until its commit; Windows and X11 may empty the marked text just before it.
                Kind::Composed => {
                    let emptied = h.undo.last().is_some_and(|s| s.new.is_empty());
                    self.marked.is_some() || (kind == Kind::Typed && emptied && soon)
                }
                Kind::Typed | Kind::Deleted => kind == last && soon,
                Kind::Whole | Kind::Restored => false,
            }
        });
        let changes = self.text[r.clone()] != *new;
        if joins {
            h.run = h.run.map(|(last, _)| (last, now));
        } else {
            h.run = changes.then_some((kind, now));
        }
        if !changes {
            return;
        }
        h.redo.clear();
        if !joins {
            h.settle();
            h.undo.push(Step {
                at: r.start,
                old: String::new(),
                new: String::new(),
                sel: self.sel.clone(),
                reversed: self.reversed,
            });
        }
        let Some(step) = h.undo.last_mut() else {
            return;
        };
        // The step takes in the text between it and this edit, so the two are one replacement.
        let (from, end) = (step.at.min(r.start), step.at + step.new.len());
        let (before, after) = (&self.text[from..step.at], &self.text[end..end.max(r.end)]);
        for t in [&mut step.old, &mut step.new] {
            t.insert_str(0, before);
            t.push_str(after);
        }
        step.at = from;
        step.new.replace_range(r.start - from..r.end - from, new);
        let size =
            |steps: &[Step]| -> usize { (steps.iter()).map(|s| s.old.len() + s.new.len()).sum() };
        while h.undo.len() > 1 && (h.undo.len() > MAX_STEPS || size(&h.undo) > MAX_BYTES) {
            h.undo.remove(0);
        }
    }

    /// Takes the last step back; false with none left.
    fn back(&mut self, cx: &mut Context<Self>) -> bool {
        self.history.settle();
        let Some(s) = self.history.undo.pop() else {
            return false;
        };
        self.text.replace_range(s.at..s.at + s.new.len(), &s.old);
        (self.sel, self.reversed) = (s.sel.clone(), s.reversed);
        self.history.redo.push(s);
        self.restore(cx);
        true
    }

    /// Makes the last step Undo took back again; false with none.
    fn forward(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(s) = self.history.redo.pop() else {
            return false;
        };
        self.text.replace_range(s.at..s.at + s.old.len(), &s.new);
        let end = s.at + s.new.len();
        (self.sel, self.reversed) = (end..end, false);
        self.history.undo.push(s);
        self.restore(cx);
        true
    }

    /// After a step back or forward: a composition it cut short leaves no marked text.
    fn restore(&mut self, cx: &mut Context<Self>) {
        self.history.run = Some((Kind::Restored, cx.background_executor().now()));
        self.marked = None;
        self.away = false;
        cx.notify();
    }

    fn move_to(&mut self, o: usize, cx: &mut Context<Self>) {
        self.sel = o..o;
        self.reversed = false;
        self.moved(cx);
    }

    /// The cursor moved: the view follows it, and what is typed next is a new step, but for the
    /// rest of a composition.
    fn moved(&mut self, cx: &mut Context<Self>) {
        self.away = false;
        if self.marked.is_none() {
            self.history.run = None;
        }
        cx.notify();
    }

    fn select_to(&mut self, o: usize, cx: &mut Context<Self>) {
        if self.reversed {
            self.sel.start = o
        } else {
            self.sel.end = o
        }
        if self.sel.end < self.sel.start {
            self.reversed = !self.reversed;
            self.sel = self.sel.end..self.sel.start;
        }
        self.moved(cx);
    }

    fn prev(&self, o: usize) -> usize {
        self.text
            .grapheme_indices(true)
            .rev()
            .find_map(|(i, _)| (i < o).then_some(i))
            .unwrap_or(0)
    }

    fn next(&self, o: usize) -> usize {
        self.text
            .grapheme_indices(true)
            .find_map(|(i, _)| (i > o).then_some(i))
            .unwrap_or(self.text.len())
    }

    fn word_prev(&self, o: usize) -> usize {
        word_start(&self.text[..o])
    }

    fn word_next(&self, o: usize) -> usize {
        let rest = &self.text[o..];
        let skip = rest.len() - rest.trim_start().len();
        o + skip
            + rest[skip..]
                .find(char::is_whitespace)
                .unwrap_or(rest.len() - skip)
    }

    /// Where the line the cursor is in starts and ends, a wrapped one as a whole.
    fn line_start(&self) -> usize {
        self.text[..self.cursor()].rfind('\n').map_or(0, |i| i + 1)
    }

    fn line_end(&self) -> usize {
        let c = self.cursor();
        self.text[c..].find('\n').map_or(self.text.len(), |i| c + i)
    }

    fn position(&self, o: usize) -> Option<Point<Pixels>> {
        let (start, line, top) = self.lines.iter().rev().find(|(s, _, _)| *s <= o)?;
        let p = line.position_for_index(o - start, self.line_height)?;
        Some(point(p.x, p.y + *top))
    }

    fn index_at(&self, p: Point<Pixels>) -> usize {
        let Some(b) = self.bounds else { return 0 };
        let local = point(p.x - b.left() + self.scroll_x, p.y - b.top() + self.scroll);
        let Some((start, line, top)) = self
            .lines
            .iter()
            .rev()
            .find(|(_, _, t)| *t <= local.y)
            .or(self.lines.first())
        else {
            return 0;
        };
        // Kept inside the paragraph's rows: past the last, gpui answers with its first byte.
        let last = self.line_height * (line.wrap_boundaries().len() as f32 + 0.5);
        let i = line
            .closest_index_for_position(
                point(local.x, (local.y - *top).clamp(px(0.), last)),
                self.line_height,
            )
            .unwrap_or_else(|e| e);
        // An empty field shapes its placeholder, whose indices are not the text's.
        floor_char(&self.text, start + i.min(line.len()))
    }

    /// The place a row above or below the cursor; past the first row the text's start, past the
    /// last its end.
    fn vertical(&self, down: bool) -> usize {
        let (Some(p), Some(b)) = (self.position(self.cursor()), self.bounds) else {
            return self.cursor();
        };
        let y = p.y
            + if down {
                self.line_height * 1.5
            } else {
                -self.line_height * 0.5
            };
        if y < px(0.) {
            0
        } else if y > height(&self.lines, self.line_height) {
            self.text.len()
        } else {
            self.index_at(point(
                b.left() + p.x - self.scroll_x,
                b.top() + y - self.scroll,
            ))
        }
    }

    fn left(&mut self, _: &Left, _: &mut Window, cx: &mut Context<Self>) {
        let o = if self.sel.is_empty() {
            self.prev(self.cursor())
        } else {
            self.sel.start
        };
        self.move_to(o, cx)
    }
    fn right(&mut self, _: &Right, _: &mut Window, cx: &mut Context<Self>) {
        let o = if self.sel.is_empty() {
            self.next(self.sel.end)
        } else {
            self.sel.end
        };
        self.move_to(o, cx)
    }
    fn word_left(&mut self, _: &WordLeft, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.word_prev(self.cursor()), cx)
    }
    fn word_right(&mut self, _: &WordRight, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.word_next(self.cursor()), cx)
    }
    fn up(&mut self, _: &Up, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.vertical(false), cx)
    }
    fn down(&mut self, _: &Down, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.vertical(true), cx)
    }
    fn select_left(&mut self, _: &SelectLeft, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.prev(self.cursor()), cx)
    }
    fn select_right(&mut self, _: &SelectRight, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.next(self.cursor()), cx)
    }
    fn select_all(&mut self, _: &SelectAll, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(0, cx);
        self.select_to(self.text.len(), cx)
    }
    fn home(&mut self, _: &Home, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.line_start(), cx)
    }
    fn end(&mut self, _: &End, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.line_end(), cx)
    }
    fn text_start(&mut self, _: &TextStart, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(0, cx)
    }
    fn text_end(&mut self, _: &TextEnd, _: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.text.len(), cx)
    }
    fn select_up(&mut self, _: &SelectUp, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.vertical(false), cx)
    }
    fn select_down(&mut self, _: &SelectDown, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.vertical(true), cx)
    }
    fn select_home(&mut self, _: &SelectHome, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.line_start(), cx)
    }
    fn select_end(&mut self, _: &SelectEnd, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.line_end(), cx)
    }
    fn select_word_left(&mut self, _: &SelectWordLeft, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.word_prev(self.cursor()), cx)
    }
    fn select_word_right(&mut self, _: &SelectWordRight, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.word_next(self.cursor()), cx)
    }
    fn select_text_start(&mut self, _: &SelectTextStart, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(0, cx)
    }
    fn select_text_end(&mut self, _: &SelectTextEnd, _: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.text.len(), cx)
    }
    /// Deletes the selection, or with none what lies between the cursor and where `to` puts it.
    fn erase(&mut self, to: fn(&Self, usize) -> usize, cx: &mut Context<Self>) {
        let mut r = self.target(None);
        if r.is_empty() {
            let (c, o) = (self.cursor(), to(self, self.cursor()));
            r = c.min(o)..c.max(o);
        }
        self.edit(r, "", Kind::Deleted, cx)
    }
    fn backspace(&mut self, _: &Backspace, _: &mut Window, cx: &mut Context<Self>) {
        self.erase(Self::prev, cx)
    }
    fn delete(&mut self, _: &Delete, _: &mut Window, cx: &mut Context<Self>) {
        self.erase(Self::next, cx)
    }
    fn delete_word(&mut self, _: &DeleteWord, _: &mut Window, cx: &mut Context<Self>) {
        self.erase(Self::word_prev, cx)
    }
    fn delete_next_word(&mut self, _: &DeleteNextWord, _: &mut Window, cx: &mut Context<Self>) {
        self.erase(Self::word_next, cx)
    }
    /// At a line's start it takes the line break before it, so held it clears line by line.
    fn delete_to_line_start(
        &mut self,
        _: &DeleteToLineStart,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let to = |s: &Self, c| match s.line_start() {
            start if start == c => s.prev(c),
            start => start,
        };
        self.erase(to, cx)
    }
    fn undo(&mut self, _: &Undo, _: &mut Window, cx: &mut Context<Self>) {
        self.back(cx);
    }
    fn redo(&mut self, _: &Redo, _: &mut Window, cx: &mut Context<Self>) {
        self.forward(cx);
    }
    fn newline(&mut self, _: &Newline, w: &mut Window, cx: &mut Context<Self>) {
        if self.multiline {
            self.replace_text_in_range(None, "\n", w, cx)
        }
    }
    fn submit(&mut self, _: &Submit, _: &mut Window, cx: &mut Context<Self>) {
        cx.emit(Submitted)
    }
    fn paste(&mut self, _: &Paste, _: &mut Window, cx: &mut Context<Self>) {
        // Windows: files copied in Explorer reach gpui as one string of paths run together, so an
        // image pasted as its path. Images among them attach, as a drop does; other paths paste
        // one a line.
        #[cfg(windows)]
        if let Some(files) = (arboard::Clipboard::new().ok())
            .and_then(|mut c| c.get().file_list().ok())
            .filter(|f| !f.is_empty())
        {
            let (pictures, rest): (Vec<_>, Vec<_>) =
                (files.into_iter()).partition(|p| self.multiline && crate::images::image_path(p));
            if !pictures.is_empty() {
                cx.emit(PastedFiles(pictures));
            }
            if !rest.is_empty() {
                let sep = if self.multiline { "\n" } else { " " };
                let t: Vec<String> = rest.iter().map(|p| p.display().to_string()).collect();
                self.edit(self.target(None), &t.join(sep), Kind::Whole, cx);
            }
            return;
        }
        let item = cx.read_from_clipboard();
        // WSLg offers an empty string for a Windows image: that is no text to paste.
        if let Some(t) = item
            .as_ref()
            .and_then(|i| i.text())
            .filter(|t| !t.is_empty())
        {
            // Windows text ends lines in \r\n: a kept \r rode along in the message, and in a
            // one-line field it pasted as two spaces.
            let t = t.replace("\r\n", "\n").replace('\r', "\n");
            let t = if self.multiline {
                t
            } else {
                t.replace('\n', " ")
            };
            self.edit(self.target(None), &t, Kind::Whole, cx);
        } else if self.multiline {
            // Text pastes as text; a clipboard with none attaches its image.
            let image = item.and_then(|i| crate::images::pasted_image(i.entries()));
            cx.emit(PastedImage(image));
        }
    }
    fn copy(&mut self, _: &Copy, _: &mut Window, cx: &mut Context<Self>) {
        if !self.sel.is_empty() && !self.secret {
            cx.write_to_clipboard(ClipboardItem::new_string(
                self.text[self.sel.clone()].to_owned(),
            ));
        }
    }
    fn cut(&mut self, _: &Cut, _: &mut Window, cx: &mut Context<Self>) {
        if !self.sel.is_empty() && !self.secret {
            cx.write_to_clipboard(ClipboardItem::new_string(
                self.text[self.sel.clone()].to_owned(),
            ));
            self.edit(self.target(None), "", Kind::Whole, cx)
        }
    }
    fn mouse_down(&mut self, e: &MouseDownEvent, w: &mut Window, cx: &mut Context<Self>) {
        w.focus(&self.focus);
        self.selecting = true;
        let o = self.index_at(e.position);
        self.pressed = (e.click_count == 2 && !e.modifiers.shift).then_some(o);
        if e.modifiers.shift {
            self.select_to(o, cx)
        } else {
            self.move_to(o, cx)
        }
        if self.pressed.is_some() {
            let (start, end) = word(&self.text, o);
            self.sel = start..end;
        }
    }
    /// A right-click: the field takes the keys and its menu opens at the pointer; the selection
    /// stays, so Cut and Copy act on it.
    fn right_down(&mut self, e: &MouseDownEvent, w: &mut Window, cx: &mut Context<Self>) {
        cx.stop_propagation();
        w.focus(&self.focus);
        self.menu = Some(e.position);
        cx.notify()
    }
    /// Esc closes this field's right-click menu; with none open it goes on to the window's
    /// Dismiss (a popover, the chat's menu).
    fn dismiss(&mut self, _: &crate::ui::Dismiss, _: &mut Window, cx: &mut Context<Self>) {
        if self.menu.take().is_some() {
            cx.notify()
        } else {
            cx.propagate()
        }
    }
    /// The open right-click menu: Cut, Copy, Paste, Select All.
    fn menu_el(&self, at: Point<Pixels>, cx: &mut Context<Self>) -> impl IntoElement {
        use crate::context_menu::{card, row};
        let th = &self.theme;
        let some = !self.sel.is_empty() && !self.secret;
        type Act = fn(&mut TextInput, &mut Window, &mut Context<TextInput>);
        let rows: [(&'static str, &str, bool, Act); 4] = [
            ("field-cut", "Cut", some, |s, w, cx| s.cut(&Cut, w, cx)),
            ("field-copy", "Copy", some, |s, w, cx| s.copy(&Copy, w, cx)),
            ("field-paste", "Paste", true, |s, w, cx| {
                s.paste(&Paste, w, cx)
            }),
            (
                "field-all",
                "Select All",
                !self.text.is_empty(),
                |s, w, cx| s.select_all(&SelectAll, w, cx),
            ),
        ];
        let card = card(th)
            .on_mouse_down_out(cx.listener(|s, _, _, cx| {
                s.menu = None;
                cx.notify()
            }))
            .children(rows.into_iter().map(|(id, label, on, act)| {
                row(th, id, label, on).when(on, |d| {
                    d.on_click(cx.listener(move |s, _, w, cx| {
                        cx.stop_propagation();
                        s.menu = None;
                        act(s, w, cx);
                        cx.notify()
                    }))
                })
            }));
        crate::context_menu::at(at, card)
    }
    fn mouse_up(&mut self, _: &MouseUpEvent, _: &mut Window, _: &mut Context<Self>) {
        self.selecting = false;
    }
    /// The wheel over text taller than its box moves the text; at its end, and with nothing to
    /// scroll, it goes on to the page behind.
    fn wheel(&mut self, e: &ScrollWheelEvent, _: &mut Window, cx: &mut Context<Self>) {
        let to = self.scroll - e.delta.pixel_delta(self.line_height).y;
        let to = to.clamp(px(0.), self.most());
        if to != self.scroll {
            (self.scroll, self.away) = (to, true);
            cx.stop_propagation();
            cx.notify();
        }
    }
    /// The furthest the text scrolls: what of it its box does not show, if that is not just the
    /// layout's rounding.
    fn most(&self) -> Pixels {
        let room = self.bounds.map_or(px(0.), |b| b.size.height);
        let over = height(&self.lines, self.line_height) - room;
        if over < px(1.) { px(0.) } else { over }
    }
    fn mouse_move(&mut self, e: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        // A button let go where the window did not see it ended the drag too.
        self.selecting &= e.dragging();
        if !self.selecting {
            return;
        }
        let o = self.index_at(e.position);
        let Some(pressed) = self.pressed else {
            return self.select_to(o, cx);
        };
        // The word as the text is now: it may have changed under the held button.
        let whole = word(&self.text, floor_char(&self.text, pressed));
        let (anchor, head) = reach(whole, by_word(&self.text, o, o < whole.0));
        self.move_to(anchor, cx);
        self.select_to(head, cx);
    }

    fn to16(&self, o: usize) -> usize {
        self.text[..o.min(self.text.len())].encode_utf16().count()
    }
    fn from16(&self, o: usize) -> usize {
        utf8_at(&self.text, o)
    }
    fn range16(&self, r: &Range<usize>) -> Range<usize> {
        self.to16(r.start)..self.to16(r.end)
    }
    fn range8(&self, r: &Range<usize>) -> Range<usize> {
        self.from16(r.start)..self.from16(r.end)
    }

    /// What an edit replaces: the IME's range, else the marked text, else the selection, always
    /// inside the text. A panic here runs inside the OS's text callback, which aborts the app.
    fn target(&self, r: Option<Range<usize>>) -> Range<usize> {
        let r = r
            .as_ref()
            .map(|r| self.range8(r))
            .or(self.marked.clone())
            .unwrap_or(self.sel.clone());
        let end = floor_char(&self.text, r.end);
        floor_char(&self.text, r.start.min(end))..end
    }
}

/// The byte offset in `s` of UTF-16 offset `o`, clamped to `s`.
fn utf8_at(s: &str, o: usize) -> usize {
    let mut n = 0;
    for (i, c) in s.char_indices() {
        if n >= o {
            return i;
        }
        n += c.len_utf16();
    }
    s.len()
}

/// Where the word before the end of `t` starts, skipping trailing whitespace of any width.
fn word_start(t: &str) -> usize {
    t.trim_end()
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_whitespace())
        .map_or(0, |(i, c)| i + c.len_utf8())
}

/// A one-line field's sideways scroll once its cursor is at `x`: unchanged while `x` shows in the
/// `room` after `scroll`, else just enough to show it; none while all the text (to `end`) fits.
fn follow(scroll: Pixels, x: Pixels, end: Pixels, room: Pixels) -> Pixels {
    if end <= room {
        px(0.)
    } else if x < scroll {
        x
    } else if x > scroll + room {
        x - room
    } else {
        scroll
    }
}

/// Where a drag by words that is over byte `o` of `t` ends: at the far side of the word it is
/// inside, going `back` or on, and at `o` between words.
fn by_word(t: &str, o: usize, back: bool) -> usize {
    match word(t, o) {
        (start, end) if back && o < end => start,
        (start, end) if !back && start < o => end,
        _ => o,
    }
}

/// `i` moved back to a char boundary of `s` and clamped to its length.
fn floor_char(s: &str, i: usize) -> usize {
    (0..=i.min(s.len()))
        .rev()
        .find(|&i| s.is_char_boundary(i))
        .unwrap_or(0)
}

impl EntityInputHandler for TextInput {
    fn text_for_range(
        &mut self,
        r: Range<usize>,
        actual: &mut Option<Range<usize>>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<String> {
        let r = self.range8(&r);
        actual.replace(self.range16(&r));
        Some(self.text[r].to_owned())
    }
    fn selected_text_range(
        &mut self,
        _: bool,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.range16(&self.sel),
            reversed: self.reversed,
        })
    }
    fn marked_text_range(&self, _: &mut Window, _: &mut Context<Self>) -> Option<Range<usize>> {
        self.marked.as_ref().map(|r| self.range16(r))
    }
    fn unmark_text(&mut self, _: &mut Window, _: &mut Context<Self>) {
        self.marked = None;
    }
    fn replace_text_in_range(
        &mut self,
        r: Option<Range<usize>>,
        new: &str,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.edit(self.target(r), new, Kind::Typed, cx)
    }
    fn replace_and_mark_text_in_range(
        &mut self,
        r: Option<Range<usize>>,
        new: &str,
        new_sel: Option<Range<usize>>,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let r = self.target(r);
        self.edit(r.clone(), new, Kind::Composed, cx);
        self.marked = (!new.is_empty()).then(|| r.start..r.start + new.len());
        // The IME's selection is relative to the composed text, not the field.
        self.sel = new_sel
            .map(|s| r.start + utf8_at(new, s.start)..r.start + utf8_at(new, s.end))
            .unwrap_or(r.start + new.len()..r.start + new.len());
        cx.notify();
    }
    fn bounds_for_range(
        &mut self,
        r: Range<usize>,
        b: Bounds<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        let r = self.range8(&r);
        let s = self.position(r.start)?;
        let e = self.position(r.end)?;
        Some(Bounds::from_corners(
            point(b.left() + s.x - self.scroll_x, b.top() + s.y - self.scroll),
            point(
                b.left() + e.x - self.scroll_x,
                b.top() + e.y + self.line_height - self.scroll,
            ),
        ))
    }
    fn character_index_for_point(
        &mut self,
        p: Point<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<usize> {
        Some(self.to16(self.index_at(p)))
    }
}

struct Field {
    input: Entity<TextInput>,
}

impl IntoElement for Field {
    type Element = Self;
    fn into_element(self) -> Self {
        self
    }
}

struct Shaped {
    lines: Vec<(usize, WrappedLine, Pixels)>,
    under: Vec<PaintQuad>,
    cursor: Option<PaintQuad>,
}

/// The field's font, size and line height, read where the element's text style is in force: the
/// layout's measure callback runs after the parents' styles are popped, so it must not read them.
#[derive(Clone)]
struct Font {
    font: gpui::Font,
    size: Pixels,
    lh: Pixels,
}

impl Font {
    fn of(window: &Window) -> Self {
        let style = window.text_style();
        Font {
            font: style.font(),
            size: style.font_size.to_pixels(window.rem_size()),
            lh: window.line_height(),
        }
    }
}

fn shape(
    window: &mut Window,
    text: &str,
    placeholder: bool,
    ph: &str,
    width: Option<Pixels>,
    th: Theme,
    f: &Font,
) -> Vec<(usize, WrappedLine, Pixels)> {
    let (size, lh) = (f.size, f.lh);
    let (shown, color) = if placeholder {
        (ph, th.ink3)
    } else {
        (text, th.ink)
    };
    let run = TextRun {
        len: shown.len(),
        font: f.font.clone(),
        color: color.into(),
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    let mut out = Vec::new();
    let mut start = 0;
    let mut top = px(0.);
    for para in shown.split('\n') {
        let r = TextRun {
            len: para.len(),
            ..run.clone()
        };
        let shaped = window
            .text_system()
            .shape_text(para.to_owned().into(), size, &[r], width, None)
            .ok()
            .and_then(|mut v| v.pop());
        if let Some(line) = shaped {
            let rows = line.wrap_boundaries().len() + 1;
            out.push((start, line, top));
            top += lh * rows as f32;
        }
        start += para.len() + 1;
    }
    out
}

fn height(lines: &[(usize, WrappedLine, Pixels)], lh: Pixels) -> Pixels {
    lines.last().map_or(lh, |(_, l, top)| {
        *top + lh * (l.wrap_boundaries().len() + 1) as f32
    })
}

impl Element for Field {
    type RequestLayoutState = ();
    type PrepaintState = Shaped;

    fn id(&self) -> Option<ElementId> {
        None
    }
    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&gpui::InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        let mut style = Style::default();
        style.size.width = relative(1.).into();
        let i = self.input.read(cx);
        let (text, ph, multi, max, th) = (
            if i.secret {
                masked(&i.text)
            } else {
                i.text.clone()
            },
            i.placeholder.to_string(),
            i.multiline,
            i.max_rows,
            i.theme,
        );
        if !multi {
            style.size.height = window.line_height().into();
            return (window.request_layout(style, [], cx), ());
        }
        if i.fill {
            style.size.height = relative(1.).into();
            return (window.request_layout(style, [], cx), ());
        }
        let f = Font::of(window);
        let id = window.request_measured_layout(style, move |known, avail, window, _| {
            let w = known.width.or(match avail.width {
                gpui::AvailableSpace::Definite(x) => Some(x),
                _ => None,
            });
            let lh = f.lh;
            let lines = shape(window, &text, text.is_empty(), &ph, w, th, &f);
            size(
                w.unwrap_or(px(100.)),
                height(&lines, lh).min(lh * max as f32),
            )
        });
        (id, ())
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&gpui::InspectorElementId>,
        b: Bounds<Pixels>,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) -> Shaped {
        let f = Font::of(window);
        let lh = f.lh;
        let (text, ph, multi, th, sel, cursor, focused) = {
            let i = self.input.read(cx);
            (
                if i.secret {
                    masked(&i.text)
                } else {
                    i.text.clone()
                },
                i.placeholder.to_string(),
                i.multiline,
                i.theme,
                i.sel.clone(),
                i.cursor(),
                i.focus.is_focused(window),
            )
        };
        let lines = shape(
            window,
            &text,
            text.is_empty(),
            &ph,
            multi.then_some(b.size.width),
            th,
            &f,
        );
        self.input.update(cx, |i, _| {
            i.lines = lines.clone();
            i.line_height = lh;
            i.bounds = Some(b);
            // Keep the cursor's row in view when the text is taller than the field, unless the
            // wheel scrolled away from it.
            if !i.away
                && let Some(p) = i.position(cursor)
            {
                if p.y < i.scroll {
                    i.scroll = p.y;
                } else if p.y + lh > i.scroll + b.size.height {
                    i.scroll = p.y + lh - b.size.height;
                }
            }
            i.scroll = i.scroll.clamp(px(0.), i.most());
            // A one-line field does not wrap: its text moves left so the cursor stays in view (a
            // long command or path hid the caret and what was typed past the edge).
            if !multi {
                let end = i.position(text.len()).map_or(px(0.), |p| p.x);
                let x = i.position(cursor).map_or(i.scroll_x, |p| p.x);
                i.scroll_x = follow(i.scroll_x, x, end, b.size.width - px(2.));
            }
        });
        let i = self.input.read(cx);
        let mut under = Vec::new();
        let mut caret = None;
        let at = |p: Point<Pixels>| point(b.left() + p.x - i.scroll_x, b.top() + p.y - i.scroll);
        if !text.is_empty() && !sel.is_empty() {
            // One band per row the selection crosses.
            let (s, e) = (i.position(sel.start), i.position(sel.end));
            if let (Some(s), Some(e)) = (s, e) {
                let mut y = s.y;
                while y <= e.y {
                    let x0 = if y == s.y { s.x } else { px(0.) };
                    let x1 = if y == e.y { e.x } else { b.size.width };
                    under.push(fill(
                        Bounds::from_corners(at(point(x0, y)), at(point(x1, y + lh))),
                        fade(th.accent, 0.25),
                    ));
                    y += lh;
                }
            }
        } else if focused {
            let p = if text.is_empty() {
                Some(point(px(0.), px(0.)))
            } else {
                i.position(cursor)
            };
            if let Some(p) = p {
                caret = Some(fill(Bounds::new(at(p), size(px(1.5), lh)), th.accent));
            }
        }
        Shaped {
            lines,
            under,
            cursor: caret,
        }
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&gpui::InspectorElementId>,
        b: Bounds<Pixels>,
        _: &mut (),
        s: &mut Shaped,
        window: &mut Window,
        cx: &mut App,
    ) {
        let focus = self.input.read(cx).focus.clone();
        let (scroll, scroll_x) = (self.input.read(cx).scroll, self.input.read(cx).scroll_x);
        window.handle_input(&focus, ElementInputHandler::new(b, self.input.clone()), cx);
        let lh = window.line_height();
        window.with_content_mask(Some(gpui::ContentMask { bounds: b }), |window| {
            for q in s.under.drain(..) {
                window.paint_quad(q);
            }
            for (_, line, top) in &s.lines {
                // Only the rows in the field are drawn: a long text costs what is in view.
                let y = b.top() + *top - scroll;
                let tall = lh * (line.wrap_boundaries().len() + 1) as f32;
                if y + tall < b.top() || y > b.bottom() {
                    continue;
                }
                line.paint(
                    point(b.left() - scroll_x, y),
                    lh,
                    TextAlign::Left,
                    None,
                    window,
                    cx,
                )
                .ok();
            }
            if let Some(q) = s.cursor.take() {
                window.paint_quad(q);
            }
        });
    }
}

impl Render for TextInput {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .w_full()
            .key_context(if self.multiline { "Composer" } else { "Field" })
            .track_focus(&self.focus)
            .cursor(CursorStyle::IBeam)
            .on_action(cx.listener(Self::backspace))
            .on_action(cx.listener(Self::delete))
            .on_action(cx.listener(Self::delete_word))
            .on_action(cx.listener(Self::left))
            .on_action(cx.listener(Self::right))
            .on_action(cx.listener(Self::word_left))
            .on_action(cx.listener(Self::word_right))
            .on_action(cx.listener(Self::up))
            .on_action(cx.listener(Self::down))
            .on_action(cx.listener(Self::select_left))
            .on_action(cx.listener(Self::select_right))
            .on_action(cx.listener(Self::select_all))
            .on_action(cx.listener(Self::home))
            .on_action(cx.listener(Self::end))
            .on_action(cx.listener(Self::text_start))
            .on_action(cx.listener(Self::text_end))
            .on_action(cx.listener(Self::select_up))
            .on_action(cx.listener(Self::select_down))
            .on_action(cx.listener(Self::select_home))
            .on_action(cx.listener(Self::select_end))
            .on_action(cx.listener(Self::select_word_left))
            .on_action(cx.listener(Self::select_word_right))
            .on_action(cx.listener(Self::select_text_start))
            .on_action(cx.listener(Self::select_text_end))
            .on_action(cx.listener(Self::delete_next_word))
            .on_action(cx.listener(Self::delete_to_line_start))
            .on_action(cx.listener(Self::undo))
            .on_action(cx.listener(Self::redo))
            .on_action(cx.listener(Self::paste))
            .on_action(cx.listener(Self::cut))
            .on_action(cx.listener(Self::copy))
            .on_action(cx.listener(Self::newline))
            .on_action(cx.listener(Self::submit))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::mouse_down))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::mouse_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::mouse_up))
            .on_mouse_move(cx.listener(Self::mouse_move))
            .on_scroll_wheel(cx.listener(Self::wheel))
            .when(self.fill, |d| d.h_full())
            .on_action(cx.listener(Self::dismiss))
            .on_mouse_down(MouseButton::Right, cx.listener(Self::right_down))
            .child(Field { input: cx.entity() })
            .when_some(self.menu, |d, at| d.child(self.menu_el(at, cx)))
    }
}

impl Focusable for TextInput {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

/// The field key bindings; `cmd` is ctrl on Linux and Windows.
pub fn bindings() -> Vec<gpui::KeyBinding> {
    keys(cfg!(target_os = "macos"))
}

fn keys(mac: bool) -> Vec<gpui::KeyBinding> {
    use gpui::KeyBinding as K;
    // The command key and the one that moves by words.
    let (m, w) = if mac {
        ("cmd", "alt")
    } else {
        ("ctrl", "ctrl")
    };
    let mut keys = vec![
        K::new("backspace", Backspace, None),
        // Shift still held from the capital typed before.
        K::new("shift-backspace", Backspace, None),
        K::new(&format!("{w}-backspace"), DeleteWord, None),
        K::new("delete", Delete, None),
        K::new(&format!("{w}-delete"), DeleteNextWord, None),
        K::new("left", Left, None),
        K::new("right", Right, None),
        K::new(&format!("{w}-left"), WordLeft, None),
        K::new(&format!("{w}-right"), WordRight, None),
        K::new("up", Up, Some("Composer")),
        K::new("down", Down, Some("Composer")),
        K::new("shift-left", SelectLeft, None),
        K::new("shift-right", SelectRight, None),
        K::new(&format!("{w}-shift-left"), SelectWordLeft, None),
        K::new(&format!("{w}-shift-right"), SelectWordRight, None),
        K::new("shift-up", SelectUp, Some("Composer")),
        K::new("shift-down", SelectDown, Some("Composer")),
        K::new("shift-home", SelectHome, None),
        K::new("shift-end", SelectEnd, None),
        K::new(&format!("{m}-a"), SelectAll, None),
        K::new(&format!("{m}-v"), Paste, None),
        K::new(&format!("{m}-c"), Copy, None),
        K::new(&format!("{m}-x"), Cut, None),
        K::new(&format!("{m}-z"), Undo, None),
        K::new(&format!("{m}-shift-z"), Redo, None),
        K::new("home", Home, None),
        K::new("end", End, None),
        K::new("enter", Submit, None),
        K::new("shift-enter", Newline, Some("Composer")),
    ];
    keys.extend(if mac {
        vec![
            K::new("cmd-left", Home, None),
            K::new("cmd-right", End, None),
            K::new("cmd-shift-left", SelectHome, None),
            K::new("cmd-shift-right", SelectEnd, None),
            K::new("cmd-up", TextStart, None),
            K::new("cmd-down", TextEnd, None),
            K::new("cmd-shift-up", SelectTextStart, None),
            K::new("cmd-shift-down", SelectTextEnd, None),
            K::new("cmd-backspace", DeleteToLineStart, None),
        ]
    } else {
        vec![
            K::new("ctrl-y", Redo, None),
            K::new("ctrl-home", TextStart, None),
            K::new("ctrl-end", TextEnd, None),
            K::new("ctrl-shift-home", SelectTextStart, None),
            K::new("ctrl-shift-end", SelectTextEnd, None),
        ]
    });
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page that scrolls, with one field in a box on it.
    struct Page {
        field: Entity<TextInput>,
        /// The box's height: the field's own rows when None.
        tall: Option<Pixels>,
        scroll: gpui::ScrollHandle,
    }

    impl Render for Page {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .id("page")
                .size_full()
                .overflow_y_scroll()
                .track_scroll(&self.scroll)
                .text_size(px(10.))
                .line_height(px(20.))
                // The test window's letters are 6 px wide: 20 to a row.
                .child(
                    div()
                        .w(px(124.))
                        .when_some(self.tall, |d, h| d.h(h))
                        .child(self.field.clone()),
                )
                .child(div().h(px(5000.)))
        }
    }

    type Cx<'a> = &'a mut gpui::VisualTestContext;

    /// A window with the keys on one field that holds `text`, its caret at the end; one in a
    /// `tall` box fills it.
    fn shown<'a>(
        cx: &'a mut gpui::TestAppContext,
        multiline: bool,
        tall: Option<f32>,
        text: &str,
    ) -> (Entity<Page>, Entity<TextInput>, Cx<'a>) {
        cx.update(|cx| cx.bind_keys(bindings()));
        let th = Theme::light(crate::prefs::Prefs::default().light);
        let (page, cx) = cx.add_window_view(|w, cx| {
            let field = cx.new(|cx| TextInput::new(cx, "", multiline, 3, th));
            field.update(cx, |i, cx| {
                i.fill = tall.is_some();
                i.set_text(text, cx);
            });
            w.focus(&field.focus_handle(cx));
            Page {
                field,
                tall: tall.map(px),
                scroll: gpui::ScrollHandle::new(),
            }
        });
        let field = page.update(cx, |p, _| p.field.clone());
        (page, field, cx)
    }

    /// Presses `keys`, written with `M` for this system's command key and `W` for its word key.
    fn press(cx: Cx, keys: &str) {
        let (m, w) = if cfg!(target_os = "macos") {
            ("cmd", "alt")
        } else {
            ("ctrl", "ctrl")
        };
        cx.simulate_keystrokes(&keys.replace('M', m).replace('W', w));
    }

    /// The field's text with `|` at its caret and `[` at the other end of a selection.
    fn state(field: &Entity<TextInput>, cx: Cx) -> String {
        field.update(cx, |i, _| {
            let mut t = i.text.clone();
            let (caret, other) = match i.reversed {
                true => (i.sel.start, i.sel.end),
                false => (i.sel.end, i.sel.start),
            };
            t.insert(caret, '|');
            if other != caret {
                t.insert(other + usize::from(other > caret), '[');
            }
            t
        })
    }

    /// The middle of the character at byte `o` of the field's text, in the window.
    fn on(field: &Entity<TextInput>, o: usize, cx: Cx) -> Point<Pixels> {
        field.update(cx, |i, _| {
            let (p, b) = (i.position(o).unwrap(), i.bounds.unwrap());
            point(
                b.left() + p.x + px(3.) - i.scroll_x,
                b.top() + p.y + px(10.) - i.scroll,
            )
        })
    }

    /// Down past the last row goes to the end of the text and Up past the first to its start;
    /// between them a row at a time, wrapped rows too.
    #[gpui::test]
    fn up_and_down_past_the_text_go_to_its_ends(cx: &mut gpui::TestAppContext) {
        let (_page, field, cx) = shown(cx, true, None, "hello world");
        press(cx, "down");
        assert_eq!(state(&field, cx), "hello world|");
        press(cx, "left left down");
        assert_eq!(state(&field, cx), "hello world|");
        press(cx, "left left up");
        assert_eq!(state(&field, cx), "|hello world");

        // Rows of 20: "aaaa … dddd ", "eeee … hhhh ", "iiii".
        let long = "aaaa bbbb cccc dddd eeee ffff gggg hhhh iiii";
        field.update(cx, |i, cx| i.set_text(long, cx));
        cx.run_until_parked();
        press(cx, "left left down");
        assert_eq!(state(&field, cx), format!("{long}|"));
        press(cx, "left left up");
        assert_eq!(state(&field, cx), long.replace("eeee", "ee|ee"));
        press(cx, "down down");
        assert_eq!(state(&field, cx), format!("{long}|"));
    }

    /// A click below the last line lands on that line, not at its start.
    #[gpui::test]
    fn a_click_below_the_text_lands_on_its_last_line(cx: &mut gpui::TestAppContext) {
        let (_page, field, cx) = shown(cx, true, Some(200.), "one\ntwo words");
        let mut at = on(&field, "one\ntwo".len(), cx);
        at.y += px(100.);
        cx.simulate_click(at - point(px(2.), px(0.)), Default::default());
        assert_eq!(state(&field, cx), "one\ntwo| words");
        at.x += px(90.);
        cx.simulate_click(at, Default::default());
        assert_eq!(state(&field, cx), "one\ntwo words|");
    }

    /// The keys people edit with, on each system: Shift selects with every one that moves the
    /// caret, and the word and line keys delete too.
    #[gpui::test]
    fn the_usual_keys_select_and_delete(cx: &mut gpui::TestAppContext) {
        let (_page, field, cx) = shown(cx, true, None, "");
        let text = "one two\nthree four five";
        let all = [
            // Backspace with Shift still held from the capital before it.
            ("shift-backspace", "one two\nthree four fiv|"),
            ("shift-up", "one two|\nthree four five["),
            ("shift-up shift-up", "|one two\nthree four five["),
            ("up shift-down", "one two[\nthree f|our five"),
            ("up shift-down shift-down", "one two[\nthree four five|"),
            ("shift-home", "one two\n|three four five["),
            ("up left shift-end", "one tw[o|\nthree four five"),
            ("shift-home shift-end", "one two\nthree four five|"),
        ];
        let other = [
            ("ctrl-shift-left", "one two\nthree four |five["),
            (
                "ctrl-shift-left ctrl-shift-left",
                "one two\nthree |four five[",
            ),
            ("up home ctrl-shift-right", "[one| two\nthree four five"),
            ("up home ctrl-delete", "| two\nthree four five"),
            ("ctrl-backspace", "one two\nthree four |"),
            ("ctrl-home", "|one two\nthree four five"),
            ("ctrl-home ctrl-end", "one two\nthree four five|"),
            ("ctrl-shift-home", "|one two\nthree four five["),
            ("ctrl-home ctrl-shift-end", "[one two\nthree four five|"),
        ];
        let mac = [
            ("alt-shift-left", "one two\nthree four |five["),
            ("up home alt-shift-right", "[one| two\nthree four five"),
            ("up home alt-delete", "| two\nthree four five"),
            ("cmd-left", "one two\n|three four five"),
            ("cmd-left cmd-right", "one two\nthree four five|"),
            ("cmd-shift-left", "one two\n|three four five["),
            ("cmd-left cmd-shift-right", "one two\n[three four five|"),
            ("cmd-up", "|one two\nthree four five"),
            ("cmd-up cmd-down", "one two\nthree four five|"),
            ("cmd-shift-up", "|one two\nthree four five["),
            ("cmd-up cmd-shift-down", "[one two\nthree four five|"),
            ("cmd-backspace", "one two\n|"),
            // At a line's start it takes the line break.
            ("cmd-backspace cmd-backspace", "one two|"),
        ];
        for (on_mac, own) in [(false, &other[..]), (true, &mac[..])] {
            cx.update(|_, cx| {
                cx.clear_key_bindings();
                cx.bind_keys(keys(on_mac));
            });
            for (keys, want) in all.iter().chain(own) {
                field.update(cx, |i, cx| i.set_text(text, cx));
                cx.run_until_parked();
                cx.simulate_keystrokes(keys);
                assert_eq!(state(&field, cx), *want, "{keys}, on a Mac: {on_mac}");
            }
        }
    }

    /// Undo takes typing back in the steps it was done in: a run of letters or of deletes is one,
    /// and a pause, a caret move, a paste or a cut starts another. Redo brings them back.
    #[gpui::test]
    fn undo_goes_back_a_step_at_a_time(cx: &mut gpui::TestAppContext) {
        let (_page, field, cx) = shown(cx, true, None, "");
        let rest = |cx: Cx| cx.background_executor.advance_clock(PAUSE);
        // Presses `keys` once for each of `wanted`, what the field must hold after it.
        let steps = |keys: &str, wanted: &[&str], cx: Cx| {
            for want in wanted {
                press(cx, keys);
                assert_eq!(state(&field, cx), *want, "after {keys}");
            }
        };
        cx.simulate_input("one two");
        rest(cx);
        cx.simulate_input(" three");
        press(cx, "left");
        cx.simulate_input("-");
        steps("M-z", &["one two thre|e", "one two|", "|", "|"], cx);
        let redone = ["one two|", "one two three|", "one two thre-|e"];
        steps(
            "M-shift-z",
            &[redone[0], redone[1], redone[2], redone[2]],
            cx,
        );

        // Deletes in a row are one step; what is typed next is another, and ends the redo.
        press(cx, "M-z backspace backspace");
        cx.simulate_input("x");
        steps("M-shift-z", &["one two thx|e"], cx);
        steps("M-z", &["one two th|e", "one two thre|e", "one two|"], cx);

        // A paste and a cut stand alone, and what a cut or a key replaced comes back selected.
        field.update(cx, |i, cx| i.set_text("", cx));
        cx.write_to_clipboard(ClipboardItem::new_string("PQ".into()));
        cx.simulate_input("a");
        press(cx, "M-v");
        cx.simulate_input("b");
        press(cx, "shift-left shift-left M-x");
        press(cx, "M-a");
        cx.simulate_input("z");
        steps("M-z", &["[aP|", "aP|Qb[", "aPQ|", "a|", "|"], cx);
    }

    /// Ctrl+Y redoes on Windows and Linux; Cmd+Z and Cmd+Shift+Z are the Mac's keys.
    #[gpui::test]
    fn each_system_has_its_undo_and_redo_keys(cx: &mut gpui::TestAppContext) {
        let (_page, field, cx) = shown(cx, false, None, "");
        for (mac, undo, redo) in [
            (false, "ctrl-z", "ctrl-y"),
            (false, "ctrl-z", "ctrl-shift-z"),
            (true, "cmd-z", "cmd-shift-z"),
        ] {
            cx.update(|_, cx| {
                cx.clear_key_bindings();
                cx.bind_keys(keys(mac));
            });
            field.update(cx, |i, cx| i.set_text("", cx));
            cx.simulate_input("ab");
            cx.simulate_keystrokes(undo);
            assert_eq!(state(&field, cx), "|", "{undo}");
            cx.simulate_keystrokes(redo);
            assert_eq!(state(&field, cx), "ab|", "{redo}");
        }
    }

    /// What an input method does to the field: `mark`ed text while it composes, then what it
    /// commits.
    fn compose(field: &Entity<TextInput>, marks: &[&str], commit: Option<&str>, cx: Cx) {
        field.update_in(cx, |i, w, cx| {
            for m in marks {
                i.replace_and_mark_text_in_range(None, m, None, w, cx);
            }
            if let Some(t) = commit {
                i.replace_text_in_range(None, t, w, cx);
            }
        });
    }

    /// A composition is one step from its first letter to its commit, and Undo in the middle of
    /// one takes all of it away, its marked text too. One given up leaves no step.
    #[gpui::test]
    fn a_composition_is_one_step(cx: &mut gpui::TestAppContext) {
        let (_page, field, cx) = shown(cx, true, None, "");
        let marked = |cx: Cx| field.update(cx, |i, _| i.marked.clone());
        cx.simulate_input("ab");
        compose(&field, &["に", "にほ", "日本"], Some("日本"), cx);
        compose(&field, &["ご", "語"], Some("語"), cx);
        cx.simulate_input("c");
        assert_eq!(state(&field, cx), "ab日本語c|");
        for want in ["ab日本語|", "ab日本|", "ab|"] {
            press(cx, "M-z");
            assert_eq!((state(&field, cx).as_str(), marked(cx)), (want, None));
        }
        press(cx, "M-shift-z");
        assert_eq!(state(&field, cx), "ab日本|");
        press(cx, "M-z");

        compose(&field, &["に", "にほ"], None, cx);
        assert_eq!(marked(cx), Some(2.."abにほ".len()));
        press(cx, "M-z");
        assert_eq!((state(&field, cx).as_str(), marked(cx)), ("ab|", None));

        compose(&field, &["に", ""], None, cx);
        press(cx, "M-z");
        assert_eq!(state(&field, cx), "|");

        // Windows and X11 may empty the marked text just before the commit.
        cx.simulate_input("ab");
        press(cx, "shift-left");
        compose(&field, &["に", ""], Some("日"), cx);
        assert_eq!(state(&field, cx), "a日|");
        press(cx, "M-z");
        assert_eq!(state(&field, cx), "a|b[");
    }

    /// Text the app puts in the field or takes out of it (a message sent, another chat, a file
    /// loaded) ends the history: Undo never brings one text back into another. A key's field
    /// keeps none.
    #[gpui::test]
    fn undo_stays_within_one_text(cx: &mut gpui::TestAppContext) {
        let (_page, field, cx) = shown(cx, true, None, "");
        type Put = fn(&mut TextInput, &mut Context<TextInput>);
        let puts: [(Put, &str); 3] = [
            (|i, cx| drop(i.take(cx)), "|"),
            (|i, cx| i.set_text("other", cx), "other|"),
            (|i, cx| i.set_text_at_start("other", cx), "|other"),
        ];
        for (put, want) in puts {
            cx.simulate_input("mine");
            press(cx, "left");
            cx.simulate_input("x");
            press(cx, "M-z");
            field.update(cx, put);
            press(cx, "M-z M-shift-z");
            assert_eq!(state(&field, cx), want);
        }
        field.update(cx, |i, cx| {
            i.secret = true;
            i.set_text("", cx);
        });
        cx.simulate_input("key");
        press(cx, "M-z");
        assert_eq!(state(&field, cx), "key|");
        field.update(cx, |i, _| assert!(i.history.undo.is_empty()));
    }

    /// Undo keeps so many steps and so much text, but the last step always: a long text deleted
    /// whole comes back.
    #[gpui::test]
    fn the_history_is_bounded(cx: &mut gpui::TestAppContext) {
        let (_page, field, cx) = shown(cx, true, None, "");
        field.update(cx, |i, cx| {
            for n in 0..MAX_STEPS + 50 {
                i.edit(0..0, &n.to_string(), Kind::Whole, cx);
            }
            assert_eq!(i.history.undo.len(), MAX_STEPS);
            let big = "x".repeat(MAX_BYTES / 4);
            for _ in 0..9 {
                i.edit(0..0, &big, Kind::Whole, cx);
            }
            assert_eq!(i.history.undo.len(), 4);
            let all = i.text.len();
            i.edit(0..all, "", Kind::Deleted, cx);
            assert_eq!(i.history.undo.len(), 1);
            // The window need not lay out so much text.
            i.back(cx);
            assert_eq!(i.text.len(), all);
            i.set_text("", cx);
        });
    }

    /// Any edits, typed, deleted, pasted or composed, undo to the text they began on and redo to
    /// the one they made.
    #[gpui::test]
    fn undo_and_redo_go_all_the_way(cx: &mut gpui::TestAppContext) {
        let (_page, field, cx) = shown(cx, true, None, "");
        field.update_in(cx, |i, w, cx| {
            let mut seed = 7u64;
            let mut any = |n: usize| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 33) as usize % n
            };
            for _ in 0..300 {
                i.set_text("né 日本 x", cx);
                for _ in 0..any(40) {
                    let new = ["", "a", "é", "日本", "b\nc"][any(5)];
                    let end = i.to16(i.text.len()) + 1;
                    let (from, to) = (any(end), any(end));
                    let r = (any(3) == 0).then(|| from.min(to)..from.max(to));
                    match any(6) {
                        0 | 1 => i.replace_text_in_range(r, new, w, cx),
                        2 | 3 => i.replace_and_mark_text_in_range(r, new, None, w, cx),
                        4 => i.erase(TextInput::prev, cx),
                        _ => i.move_to(floor_char(&i.text, from), cx),
                    }
                }
                let made = i.text.clone();
                while i.back(cx) {}
                assert_eq!(i.text, "né 日本 x");
                while i.forward(cx) {}
                assert_eq!(i.text, made);
            }
        });
    }

    /// The mouse moves a little before a double click's button is up: the word stays whole, and a
    /// drag from it takes whole words on either side. A move with no button held selects nothing.
    #[gpui::test]
    fn a_drag_from_a_double_click_goes_by_words(cx: &mut gpui::TestAppContext) {
        let (_page, field, cx) = shown(cx, true, None, "say hello there all");
        let none = gpui::Modifiers::default();
        let down = |o: usize, clicks: usize, modifiers: gpui::Modifiers, cx: Cx| {
            let position = on(&field, o, cx);
            cx.simulate_event(MouseDownEvent {
                button: MouseButton::Left,
                position,
                modifiers,
                click_count: clicks,
                first_mouse: false,
            });
        };
        let drag = |o: usize, held: Option<MouseButton>, cx: Cx| {
            let at = on(&field, o, cx);
            cx.simulate_mouse_move(at, held, none);
            state(&field, cx)
        };
        let left = Some(MouseButton::Left);
        down(6, 2, none, cx);
        assert_eq!(state(&field, cx), "say [hello| there all");
        assert_eq!(drag(7, left, cx), "say [hello| there all");
        assert_eq!(drag(12, left, cx), "say [hello there| all");
        assert_eq!(drag(1, left, cx), "|say hello[ there all");
        assert_eq!(drag(6, left, cx), "say [hello| there all");
        // The text changed under the held button: the word there now, never one cut short.
        field.update(cx, |i, cx| i.set_text("né", cx));
        cx.run_until_parked();
        assert_eq!(drag(0, left, cx), "[né|");

        field.update(cx, |i, cx| i.set_text("say hello there all", cx));
        cx.run_until_parked();
        let at = on(&field, 6, cx);
        cx.simulate_mouse_up(at, MouseButton::Left, none);
        assert_eq!(drag(1, None, cx), "say hello there all|");
        // Released where the window did not see it, and held again for something else.
        down(6, 1, none, cx);
        let pressed = state(&field, cx);
        assert_eq!(drag(1, None, cx), pressed);
        assert_eq!(drag(1, left, cx), pressed);
        // Shift extends the selection, on the second of two quick clicks too.
        down(0, 1, none, cx);
        for clicks in [1, 2] {
            let shift = gpui::Modifiers::shift();
            down(12, clicks, shift, cx);
            let taken = field.update(cx, |i, _| i.sel.clone());
            assert!(taken.start < 2 && taken.end > 10, "{taken:?}");
        }
    }

    /// Between words a drag by words ends where the pointer is, and not in the next word.
    #[test]
    fn a_drag_by_words_stops_between_them() {
        let t = "one two  three";
        assert_eq!(by_word(t, 5, false), 7);
        assert_eq!(
            [3, 4, 7, 8, 9].map(|o| by_word(t, o, false)),
            [3, 4, 7, 8, 9]
        );
        assert_eq!(by_word(t, 5, true), 4);
        assert_eq!(
            [3, 4, 7, 8, 9].map(|o| by_word(t, o, true)),
            [3, 4, 7, 8, 9]
        );
    }

    /// The wheel moves the text of a field taller than its box, and at its end, or with nothing to
    /// scroll, the page behind. The view stays there until the caret moves or something is typed.
    #[gpui::test]
    fn the_wheel_scrolls_a_long_field_then_the_page(cx: &mut gpui::TestAppContext) {
        let lines: Vec<String> = (0..10).map(|n| format!("line {n}")).collect();
        let (page, field, cx) = shown(cx, true, None, &lines.join("\n"));
        // Turns the wheel over the field: how far its text and the page are scrolled then.
        let wheel = |y: f32, cx: Cx| {
            let at = field.update(cx, |i, _| i.bounds.unwrap().bottom_left());
            cx.simulate_event(ScrollWheelEvent {
                position: at + point(px(9.), px(-5.)),
                delta: gpui::ScrollDelta::Pixels(point(px(0.), px(y))),
                ..Default::default()
            });
            let page = page.update(cx, |p, _| p.scroll.offset().y);
            (field.update(cx, |i, _| i.scroll), page)
        };
        // Three rows show of ten, the caret's last.
        assert_eq!(wheel(0., cx), (px(140.), px(0.)));
        assert_eq!(wheel(30., cx), (px(110.), px(0.)));
        assert_eq!(wheel(-10., cx), (px(120.), px(0.)));
        cx.simulate_input("x");
        assert_eq!(wheel(0., cx), (px(140.), px(0.)));
        // One letter over another leaves the caret and the length as they were.
        press(cx, "shift-left");
        assert_eq!(wheel(500., cx), (px(0.), px(0.)));
        cx.simulate_input("y");
        assert_eq!(wheel(0., cx), (px(140.), px(0.)));
        // Already at its end: the page moves, and then the field under it again.
        assert_eq!(wheel(-50., cx), (px(140.), px(-50.)));
        assert_eq!(wheel(20., cx), (px(120.), px(-50.)));
        for (keys, seen) in [("M-z", 140.), ("up", 120.), ("up up up", 100.)] {
            wheel(500., cx);
            press(cx, keys);
            assert_eq!(field.update(cx, |i, _| i.scroll), px(seen), "{keys}");
        }
        wheel(500., cx);
        assert_eq!(wheel(500., cx), (px(0.), px(0.)));
        field.update(cx, |i, cx| i.set_text("short", cx));
        cx.run_until_parked();
        assert_eq!(wheel(-30., cx), (px(0.), px(-30.)));
    }

    /// A one-line field follows its cursor sideways, by no more than it must, and not at all while
    /// its text fits.
    #[test]
    fn a_one_line_field_scrolls_to_keep_its_cursor_in_view() {
        let room = px(100.);
        assert_eq!(follow(px(0.), px(80.), px(90.), room), px(0.));
        assert_eq!(follow(px(0.), px(130.), px(200.), room), px(30.));
        assert_eq!(follow(px(30.), px(60.), px(200.), room), px(30.));
        assert_eq!(follow(px(30.), px(10.), px(200.), room), px(10.));
        // The text deleted back to fit: no scroll is left over.
        assert_eq!(follow(px(30.), px(50.), px(50.), room), px(0.));
    }

    /// A double click on a word's first or last letter selects that word alone.
    #[test]
    fn a_double_click_selects_the_word_under_it() {
        let t = "hello world, é ok";
        let word_at = |o| {
            let (start, end) = word(t, o);
            &t[start..end]
        };
        assert_eq!(word_at(6), "world,");
        assert_eq!(word_at(11), "world,");
        assert_eq!(word_at(0), "hello");
        assert_eq!(word_at(t.len()), "ok");
        assert_eq!(word_at("hello world, ".len()), "é");
    }

    #[test]
    fn word_start_steps_over_multibyte_whitespace() {
        let t = "one\u{3000}two\u{a0}";
        assert_eq!(word_start(t), "one\u{3000}".len());
        assert_eq!(&t[word_start(t)..], "two\u{a0}");
        assert_eq!(word_start("solo"), 0);
    }

    #[test]
    fn utf16_offsets_map_into_the_composed_text() {
        // A composition after the prefix "é " selects its own second char.
        let new = "日本";
        let start = "é ".len();
        assert_eq!(start + utf8_at(new, 1), start + "日".len());
        assert_eq!(utf8_at("a😀b", 3), "a😀".len());
        assert_eq!(utf8_at("ab", 9), 2);
    }

    #[test]
    fn floor_char_lands_on_a_boundary() {
        // A placeholder index past an empty or short text stays inside it.
        assert_eq!(floor_char("", 7), 0);
        assert_eq!(floor_char("é", 1), 0);
        assert_eq!(floor_char("ab", 1), 1);
    }
}
