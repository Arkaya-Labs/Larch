//! The window: its state, the core's events, the shell (sidebar, top bar, the assistant chip and
//! its popover, toasts, the GPU-stopped screen), Home, Chats and a chat. The other pages are in
//! pages.rs.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures::StreamExt;
use futures::channel::mpsc::UnboundedReceiver;
use gpui::{
    AnyElement, App, AppContext, BoxShadow, ClipboardItem, Context, Div, Entity, ExternalPaths,
    FocusHandle, Focusable, FontWeight, Hsla, InteractiveElement, IntoElement, KeyBinding,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit, ParentElement,
    PathPromptOptions, Pixels, Point, PromptLevel, Render, Rgba, ScrollHandle, SharedString,
    Stateful, StatefulInteractiveElement, Styled, StyledImage, StyledText, Subscription, TextRun,
    Window, WindowAppearance, actions, div, font, img, point, prelude::FluentBuilder, px,
};
use larch_agent::tool::no_window;
use larch_app::Event;
use larch_app::contract::*;
use serde_json::Value;

use crate::images;
// The shared pieces stay reachable as `crate::ui::*`, as every page imports them.
use crate::input::{PastedFiles, PastedImage, Submitted, TextInput};
pub use crate::kit::*;
use crate::logic::{self, Block, Span, Task};
use crate::math;
use crate::picker;
use crate::prefs::{Mode, Motion, Prefs};
use crate::select::{self, Selection};
use crate::theme::{NOTE, NOTE_EYEBROW, NOTE_INK, Theme, fade};
use crate::tree::{Mood, Tree, tree};

actions!(
    ecl,
    [
        NewChat,
        GoHome,
        GoDashboard,
        GoChats,
        GoTasks,
        GoModels,
        GoTools,
        GoSettings,
        StopReply,
        Dismiss,
        FocusComposer,
        ToggleSidePanel,
        ToggleAdaptive,
        SaveFile,
        Quit
    ]
);

/// The window's key bindings; `cmd` is ctrl off macOS.
pub fn bindings() -> Vec<KeyBinding> {
    let m = if cfg!(target_os = "macos") {
        "cmd"
    } else {
        "ctrl"
    };
    let k = |keys: &str| keys.replace('M', m);
    vec![
        KeyBinding::new(&k("M-n"), NewChat, Some("Ecl")),
        KeyBinding::new(&k("M-1"), GoHome, Some("Ecl")),
        KeyBinding::new(&k("M-2"), GoChats, Some("Ecl")),
        // In the sidebar's order.
        KeyBinding::new(&k("M-3"), GoTasks, Some("Ecl")),
        KeyBinding::new(&k("M-4"), GoModels, Some("Ecl")),
        KeyBinding::new(&k("M-5"), GoTools, Some("Ecl")),
        // Added after the others, so it takes the next number and theirs stay as they were.
        KeyBinding::new(&k("M-6"), GoDashboard, Some("Ecl")),
        KeyBinding::new(&k("M-,"), GoSettings, Some("Ecl")),
        KeyBinding::new(&k("M-."), StopReply, Some("Ecl")),
        KeyBinding::new(&k("M-l"), FocusComposer, Some("Ecl")),
        KeyBinding::new(&k("M-alt-b"), ToggleSidePanel, Some("Ecl")),
        KeyBinding::new(&k("M-alt-a"), ToggleAdaptive, Some("Ecl")),
        KeyBinding::new(&k("M-s"), SaveFile, Some("Ecl")),
        KeyBinding::new("escape", Dismiss, Some("Ecl")),
        // App-wide, so it quits wherever the focus is.
        KeyBinding::new(&k("M-q"), Quit, None),
    ]
}

/// The shortcuts as Settings lists them.
pub const SHORTCUTS: &[(&str, &str)] = &[
    ("M-n", "New chat"),
    ("M-l", "Go to the message box"),
    ("Enter", "Send"),
    ("Shift-Enter", "New line"),
    ("M-.", "Stop the reply"),
    ("M-1 … M-5", "Home, Chats, Tasks, Models, Tools"),
    ("M-6", "Dashboard"),
    ("M-,", "Settings"),
    ("M-Alt-B", "Show or hide a chat's side panel (Advanced)"),
    #[cfg(target_os = "macos")]
    (
        "M-Alt-A",
        "Adaptive mode on or off: Larch uses only the memory your other apps do not need",
    ),
    ("M-s", "Save the file you are editing beside a chat"),
    ("Tab … Enter", "Dashboard: go to a figure, show its sources"),
    ("M-q", "Quit"),
    ("Esc", "Close a popover or a dialog"),
];

/// The sidebar's width, in `u`.
const SIDEBAR: f32 = 248.;
/// The page width, in `u`, a chat needs to show its side panel beside a 560 wide conversation.
const SIDE_PANEL_ROOM: f32 = 860.;

/// Unix milliseconds now.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// A page of the window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Page {
    Home,
    /// A month of the money ledger (dashboard.rs).
    Dashboard,
    Chats,
    Tasks,
    Chat,
    Models,
    Engine,
    /// MCP servers: their tools join every new chat.
    Mcp,
    Connect,
    Settings,
}

/// The Models page's tabs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MTab {
    Library,
    Discover,
}

/// Settings' tabs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum STab {
    General,
    Appearance,
    Assistant,
    Models,
    Privacy,
    Shortcuts,
    Advanced,
    /// What the assistant remembers; shown with Advanced on.
    Memory,
}

/// Where a tool call stands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepState {
    Run,
    Wait,
    Ok,
    Fail,
    No,
    Stop,
}

/// One tool call in a reply.
#[derive(Clone, Debug)]
pub struct Step {
    pub name: String,
    pub args: Value,
    pub now: String,
    pub done: String,
    pub sum: String,
    pub st: StepState,
    pub count: u32,
}

/// The end of a code run, as the core sent it.
#[derive(Clone, Debug)]
pub struct Packet {
    pub title: String,
    pub body: String,
    pub diff: String,
    pub before: Option<Tests>,
    pub after: Option<Tests>,
    pub scope: Vec<ScopeEntry>,
    pub outside: u32,
    pub stop: Option<String>,
    pub checkpoint: Option<String>,
    pub decided: Option<bool>,
}

/// An image in a sent message: this window's copy, or a saved chat's, read by its reference
/// (`App::chat_image`) into `Ecl::pics`.
#[derive(Clone, Debug)]
pub enum Pic {
    Live(Arc<gpui::Image>),
    Saved(String),
}

/// An image added for the next message: its reference with the core (what `agent_send` names),
/// the image its chip shows, the prompt rows it takes on the loaded model, and whether it is on
/// its way in a sent message (its chip hides until the core takes the message, and shows again
/// if the core refuses it).
pub struct Chip {
    pub reference: String,
    pub image: Arc<gpui::Image>,
    pub tokens: Option<u32>,
    pub sending: bool,
    /// Its place among the pictures added: they join in this order, whichever is read first.
    pub number: u64,
}

/// A piece of a chat.
#[derive(Clone, Debug)]
pub enum Item {
    User {
        text: String,
        files: Vec<String>,
        images: Vec<Pic>,
    },
    Steps(Vec<Step>),
    Text {
        text: String,
        cut: bool,
    },
    Notice(String),
    Saved {
        receipt: Receipt,
        line: Option<String>,
        again: bool,
    },
    Packet(Box<Packet>),
    Error(String),
    /// The helpers a large request was split into.
    Crew(crate::crew::Crew),
    /// The model's reasoning for the reply after it, folded until a click opens it.
    // ponytail: shown live only; a saved chat keeps the answer, not its reasoning (`saved_items`).
    Reasoning {
        text: String,
        open: bool,
    },
}

/// Marks the chat's newest packet decided, or undecided with None.
fn set_decided(t: &mut Thread, yes: Option<bool>) {
    if let Some(Item::Packet(p)) = t
        .items
        .iter_mut()
        .rev()
        .find(|i| matches!(i, Item::Packet(_)))
    {
        p.decided = yes;
    }
}

/// What a chat waits on the user for.
#[derive(Clone, Debug)]
pub enum Ask {
    Confirm {
        name: String,
        args: Value,
    },
    Code {
        name: String,
        args: Value,
        path: Option<String>,
        folder: Option<String>,
    },
    Packet,
}

/// The page view a cite opened: the page's text, with the quote on it highlighted.
pub struct DocView {
    /// The page ("report.pdf, p. 3").
    pub title: String,
    pub page: String,
    /// The bytes of `page` to highlight.
    pub hit: Option<std::ops::Range<usize>>,
}

/// A reply's numbers, for the side panel.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub tok_s: f64,
    pub ttft_ms: f64,
    pub reused: f64,
}

/// The chat tree's size at the top of a chat.
const SUN_BIG: f32 = 92.;
/// The pinned banner's height.
const BANNER_H: f32 = 44.;
/// How a failed start's message begins (`Ecl::failed`), so its screen is not a GPU fault's.
const NO_START: &str = "Larch could not start its engine";

/// The app colour fading out over `h` px below a pinned tree, eased in three steps so text slides
/// under it rather than meeting a line.
fn soft_edge(th: &Theme, h: f32) -> Div {
    let step = |a: f32, b: f32, f: f32| {
        div().h(u(h * f)).bg(gpui::linear_gradient(
            180.,
            gpui::linear_color_stop(fade(th.app, a), 0.),
            gpui::linear_color_stop(fade(th.app, b), 1.),
        ))
    };
    div()
        .child(step(1., 0.82, 0.25))
        .child(step(0.82, 0.35, 0.35))
        .child(step(0.35, 0., 0.4))
}

/// How the chat's tree draws: above the messages, or pinned at the top as a one-line banner once
/// they scroll it away.
#[derive(Clone, Copy, PartialEq)]
enum SunForm {
    Big,
    Banner,
}

/// A chat this window has open or has heard from.
pub struct Thread {
    pub title: String,
    pub items: Vec<Item>,
    pub live: bool,
    /// Its message was sent with no model loaded and goes out once one is (`Ecl::with_model`).
    waits: bool,
    pub ask: Option<Ask>,
    pub files: Vec<String>,
    pub repo: Option<PathBuf>,
    pub progress: Option<String>,
    /// The chip of the chat's pinned documents and the last answer's first word.
    pub docs: logic::Docs,
    /// The cites of each answer (by its item), checked against the chat's documents.
    pub cites: HashMap<usize, Vec<logic::CiteLink>>,
    pub stats: Option<Stats>,
    pub task: Option<Task>,
    pub updated: u64,
    pub loaded: bool,
    pub scroll: ScrollHandle,
}

impl Thread {
    /// A chat with nothing in it yet.
    pub fn new(title: &str) -> Thread {
        Thread {
            title: title.to_owned(),
            items: Vec::new(),
            live: false,
            waits: false,
            ask: None,
            files: Vec::new(),
            repo: None,
            progress: None,
            docs: logic::Docs::default(),
            cites: HashMap::new(),
            stats: None,
            task: None,
            updated: now_ms(),
            loaded: false,
            scroll: ScrollHandle::new(),
        }
    }

    /// The newest group of steps, wherever it is: a memory receipt can land between a call and its
    /// result, and a new group there would leave the call waiting for good.
    fn last_steps(&mut self) -> Option<&mut Vec<Step>> {
        self.items.iter_mut().rev().find_map(|i| match i {
            Item::Steps(s) => Some(s),
            _ => None,
        })
    }

    /// The newest step goes from `from` to `to`, if that is where it stands: a call runs, waits
    /// for the user's OK, and runs again after it.
    fn turn_step(&mut self, from: StepState, to: StepState) {
        let last = self.last_steps().and_then(|s| s.last_mut());
        if let Some(s) = last.filter(|s| s.st == from) {
            s.st = to;
        }
    }

    fn steps(&mut self) -> &mut Vec<Step> {
        // A call straight after a step's reasoning is the agent running the calls that reasoning
        // ends with: their markup is no reasoning to read. A trailing call that never ran (words
        // came after it) stays shown.
        // shortcut: a call written after `</think>`, or by a retry that thinks nothing, straight
        // after reasoning that ends on a call it never ran hides that one too; carry the span on
        // `ToolCall` if that misleads.
        if let Some(Item::Reasoning { text, .. }) = self.items.last_mut() {
            *text = logic::reasoning_words(text).to_owned();
            // Reasoning that was only the call shows no row, as `reasoning` keeps an empty one out.
            if text.is_empty() {
                self.items.pop();
            }
        }
        if !matches!(self.items.last(), Some(Item::Steps(_))) {
            self.items.push(Item::Steps(Vec::new()));
        }
        match self.items.last_mut() {
            Some(Item::Steps(s)) => s,
            _ => unreachable!("just pushed"),
        }
    }

    /// What the side panel's "This reply" shows: while a reply is written, the speed now
    /// (`now_tok_s`, the engine's latest sample); once it ends, its own numbers. `stats` keeps
    /// the last reply's numbers until the next one ends, so they showed through every later
    /// reply's whole run and its speed never moved.
    fn reply_stats(&self, now_tok_s: f64) -> Option<Stats> {
        match self.live {
            true => Some(Stats {
                tok_s: now_tok_s,
                ..Default::default()
            }),
            false => self.stats,
        }
    }

    /// Where the live reply starts: the item after the user's last message.
    fn reply(&self) -> usize {
        (self.items.iter())
            .rposition(|i| matches!(i, Item::User { .. }))
            .map_or(0, |at| at + 1)
    }

    /// Marks the step of the call `name` that just returned `summary` done, failed or declined:
    /// the first one open, as calls that run at once (a reply's searches) end in their order.
    fn tool_result(&mut self, name: String, summary: String) {
        // The step may sit before what its call showed since: its helpers, its readers' text.
        let reply = self.reply();
        let found = (self.items[reply..].iter_mut().rev()).find_map(|it| match it {
            Item::Steps(steps) => {
                let i = steps.iter().position(|s| {
                    s.name == name
                        && matches!(s.st, StepState::Run | StepState::Wait | StepState::Stop)
                })?;
                Some((steps, i))
            }
            _ => None,
        });
        let Some((steps, i)) = found else { return };
        let s = &mut steps[i];
        (s.st, s.sum) = if summary == "declined" {
            (StepState::No, "you said not now".into())
        } else if summary.starts_with("failed")
            || summary.starts_with(larch_agent::skills::web_answer::SEARCH_FAILED)
        {
            // web_answer's failed search is its answer, not a tool error: still no "Found".
            (StepState::Fail, summary)
        } else {
            (StepState::Ok, logic::tidy_sum(&name, &summary))
        };
        // The same call with the same result again is one step with a count.
        if i + 1 == steps.len() && i > 0 {
            let (a, b) = steps.split_at_mut(i);
            let p = &mut a[i - 1];
            if p.name == b[0].name && p.st == b[0].st && p.sum == b[0].sum && p.args == b[0].args {
                p.count += 1;
                steps.pop();
            }
        }
    }

    /// Adds the reply's next words to the text it is writing, or starts one.
    fn delta(&mut self, text: String) {
        match self.items.last_mut() {
            Some(Item::Text { text: s, .. }) => s.push_str(&text),
            _ => self.items.push(Item::Text { text, cut: false }),
        }
    }

    /// Adds the next piece of a step's reasoning, which comes before its words, or starts one.
    fn reasoning(&mut self, text: String) {
        match self.items.last_mut() {
            Some(Item::Reasoning { text: s, .. }) => s.push_str(&text),
            // A block's leading blank lines start nothing, so an empty block shows no row.
            _ if text.trim().is_empty() => {}
            _ => self.items.push(Item::Reasoning { text, open: false }),
        }
    }

    /// The reply's helpers as they now stand: the first list starts its crew.
    fn set_helpers(&mut self, helpers: Vec<crate::crew::Helper>) {
        let reply = self.reply();
        let crew = self.items[reply..].iter_mut().rev().find_map(|i| match i {
            Item::Crew(c) => Some(c),
            _ => None,
        });
        match crew {
            // An empty list only starts a turn (`Agent::helpers`): it never ends this reply's.
            _ if helpers.is_empty() => {}
            Some(c) => c.helpers = helpers,
            // Before text already streaming (the agent can send its first words before the
            // helpers that started them), so the next words still join that text.
            None => {
                let at = self.items.len()
                    - usize::from(matches!(self.items.last(), Some(Item::Text { .. })));
                self.items
                    .insert(at, Item::Crew(crate::crew::Crew::new(helpers)));
            }
        }
    }

    /// Ends what still runs once the turn has ended, so nothing spins after it.
    fn stop_open(&mut self) {
        for it in &mut self.items {
            match it {
                Item::Steps(steps) => {
                    let open = steps
                        .iter_mut()
                        .filter(|s| matches!(s.st, StepState::Run | StepState::Wait));
                    open.for_each(|s| s.st = StepState::Stop);
                }
                // A cancelled turn's helpers never say they ended.
                Item::Crew(c) => {
                    let open = c.helpers.iter_mut().filter(|h| crate::crew::open(h));
                    open.for_each(|h| h.st = StepState::Stop);
                }
                _ => {}
            }
        }
    }

    /// The live reply's helpers while any is still waiting or working, whatever the reply shows
    /// after them: the tree leads them until the last one ends.
    pub fn crew(&self) -> Option<&crate::crew::Crew> {
        (self.items[self.reply()..].iter().rev())
            .find_map(|i| match i {
                Item::Crew(c) => Some(c),
                _ => None,
            })
            .filter(|c| self.live && c.helpers.iter().any(crate::crew::open))
    }

    /// What the chat's tree says now.
    pub fn mood(&self) -> Mood {
        if self.ask.is_some() {
            return Mood::Need;
        }
        if !self.live {
            return Mood::Ready;
        }
        if self.waits {
            return Mood::Load;
        }
        if self.crew().is_some() {
            return Mood::Work;
        }
        match self.items.last() {
            Some(Item::Steps(s)) if s.last().is_some_and(|s| s.st == StepState::Run) => Mood::Work,
            Some(Item::Text { .. }) => Mood::Write,
            _ => Mood::Think,
        }
    }

    /// What the chat's crest says: its [`Thread::mood`], or `idle`, the engine's state when it is
    /// loading or has no model, while the chat waits on nothing (it said "Ready" while a model
    /// loaded).
    pub fn crest(&self, idle: Option<Mood>) -> Mood {
        match self.mood() {
            Mood::Ready => idle.unwrap_or(Mood::Ready),
            m => m,
        }
    }

    /// The question the chat waits on, in words.
    pub fn ask_line(&self) -> Option<(String, String)> {
        Some(match self.ask.as_ref()? {
            Ask::Confirm { name, args } | Ask::Code { name, args, .. } => {
                let target = args
                    .get("path")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .or_else(|| {
                        args.get("command")
                            .and_then(Value::as_str)
                            .map(|c| logic::clip(c, 60))
                    });
                let q = match name.as_str() {
                    "write_file" => format!(
                        "Save {}?",
                        target.as_deref().map_or("this file", logic::base_name)
                    ),
                    "edit" => format!(
                        "Edit {}?",
                        target.as_deref().map_or("this file", logic::base_name)
                    ),
                    "bash" => format!("Run {}?", target.unwrap_or_default()),
                    "remember" => "Remember this?".into(),
                    "forget" => "Forget this?".into(),
                    // An MCP server's tool, <server>__<tool>: who runs it.
                    n if crate::mcp::outside_tool(n).is_some() => {
                        let (server, tool) = crate::mcp::outside_tool(n).unwrap_or_default();
                        format!(
                            "Let {} run {}?",
                            server.replace('_', " "),
                            tool.replace('_', " ")
                        )
                    }
                    n => format!("Let it run {}?", n.replace('_', " ")),
                };
                (q, self.title.clone())
            }
            Ask::Packet => ("Keep the change it made?".into(), self.title.clone()),
        })
    }

    /// Whether `ask_line` shows all that Allow would send, so Home or the popover may answer it:
    /// not an outside tool's call (its arguments show on the chat's card only), a command cut to
    /// fit the line, or a change, whose No undoes it.
    pub fn quick_answer(&self) -> bool {
        match self.ask.as_ref() {
            Some(Ask::Confirm { name, args } | Ask::Code { name, args, .. }) => {
                crate::mcp::outside_tool(name).is_none()
                    && (args.get("command").and_then(Value::as_str))
                        .is_none_or(|c| c.chars().count() <= 60 && !c.contains('\n'))
            }
            _ => false,
        }
    }
}

/// A download in flight.
#[derive(Clone, Debug)]
pub struct Dl {
    pub repo: String,
    pub file: String,
    pub got: u64,
    pub total: u64,
    pub bps: f64,
}

/// What a toast's button does.
#[derive(Clone)]
pub enum Act {
    Restore(Gone),
    Undo(Receipt),
    Load(String),
    DownloadAnyway(String, String),
    /// Make the faster version of the model at this path.
    Faster(String),
    /// Switch the model at this path to its faster version.
    UseFaster(String),
    /// Show the file at this path in the system's file manager.
    Reveal(PathBuf),
}

/// A short message at the bottom, with at most one button.
pub struct Toast {
    pub text: String,
    pub act: Option<(String, Act)>,
    pub at: Instant,
}

impl Toast {
    /// How long it stays up: 5 s, 9 with a button, and a second per 15 characters of a long one
    /// (an error read whole, not cut off mid-sentence).
    pub fn lasts(&self) -> Duration {
        let base = if self.act.is_some() { 9 } else { 5 };
        Duration::from_secs(base.max(self.text.chars().count() as u64 / 15))
    }
}

/// The MCP tools page: installed servers, the MCP Registry's search, an open install form, and
/// sign-ins in progress.
#[derive(Default)]
pub struct Mcp {
    pub servers: Vec<McpServerStatus>,
    pub found: Vec<crate::mcp::Card>,
    /// Where the registry goes on for the search that gave `found`, and that search's words.
    pub cursor: Option<String>,
    query: String,
    /// Bumped by each search, as `Hf::searches`: an older one that answers last is dropped.
    searches: u64,
    pub loading: bool,
    pub searched: bool,
    pub err: Option<String>,
    /// The result card whose install form is open, its fields (input name, field) and the trust tick.
    pub open: Option<usize>,
    pub answers: Vec<(String, Entity<TextInput>)>,
    pub trust: bool,
    pub custom_open: bool,
    pub custom_trust: bool,
    /// "Show tools": each server's listed tools, or why they could not be listed.
    pub tested: HashMap<String, Result<Vec<McpToolInfo>, String>>,
    pub busy: HashSet<String>,
    /// A sign-in started: its page and host, and whether the browser was opened.
    pub signing: HashMap<String, (McpSignIn, bool)>,
    /// The server whose "Trust in tasks" waits for the user to confirm what it unlocks.
    pub trusting: Option<String>,
    /// "Connect an app" presets being looked up and installed, by registry name.
    pub connecting: HashSet<&'static str>,
}

impl Mcp {
    /// A new search's number, words and cursor: `typed` from the start, or `more` of the list
    /// shown, by the words that gave it, as the box may have been edited since.
    fn ask(&mut self, more: bool, typed: &str) -> (u64, String, Option<String>) {
        self.searches += 1;
        let (q, cursor) = match more {
            true => (self.query.clone(), self.cursor.clone()),
            false => (typed.to_owned(), None),
        };
        (self.searches, q, cursor)
    }
}

/// Hugging Face search and what is known of each repo.
#[derive(Default)]
pub struct Hf {
    pub sort: usize,
    pub results: Vec<HfModel>,
    pub loading: bool,
    pub searched: bool,
    pub files: HashMap<String, Result<Vec<HfFile>, String>>,
    pub info: HashMap<(String, String), RemoteModel>,
    /// Headers that could not be read, so their rows say why instead of reading forever.
    pub bad: HashMap<(String, String), String>,
    pub open: Option<String>,
    pub fits: bool,
    pub runs: bool,
    pub use_: Option<&'static str>,
    pub size: Option<&'static str>,
    /// Headers to read, oldest first, and how many are being read.
    pub queue: VecDeque<(String, String)>,
    pub reading: usize,
    /// Bumped by each search: an older one that answers last is dropped, not shown under the
    /// newer one's sort.
    pub searches: u64,
    /// Bumped when the Hub or token changes ([`Ecl::hf_forget`]): a file list or header asked
    /// of the previous one that answers after is dropped.
    pub hub: u64,
}

/// The window.
pub struct Ecl {
    pub core: Option<Arc<larch_app::App>>,
    /// Why there is no core; none under `--demo`, which starts none.
    start_err: Option<String>,
    /// The Dashboard's months, sources and refresh, read from the core (dashboard.rs); empty
    /// under `--demo`.
    pub dashboard: crate::dashboard_model::Model,
    /// The Dashboard's focus, for its keys.
    pub dash_focus: FocusHandle,
    /// The Dashboard's scroll, so the keyboard's stop is brought into view.
    pub dash_scroll: ScrollHandle,
    pub tasks: crate::tasks_model::Model,
    pub task_goal: Entity<TextInput>,
    /// The composer's steps, one field each, in order.
    pub task_steps: Vec<Entity<TextInput>>,
    /// The composer's "done when" criteria, one per line.
    pub task_done: Entity<TextInput>,
    pub task_planning: String,
    pub task_request: u64,
    pub task_loading: bool,
    /// An action asked for a refresh while one was running; run another when it lands.
    pub task_dirty: bool,
    /// Runs with a command unsettled, so a second click is ignored.
    pub task_busy: crate::tasks_model::InFlight,
    pub task_poll: u64,
    /// `tasks::watch` runs: started at the first snapshot, so a quiet app hosts no service for it.
    pub task_watch: bool,
    pub task_pending: Option<(crate::tasks_model::Draft, String, String)>,
    /// The new task repeats every day at `task_time`.
    pub task_repeat: bool,
    pub task_time: Entity<TextInput>,
    /// Each schedule's rule, for the week calendar; the model holds no service types.
    pub task_rules:
        BTreeMap<String, (larch_task::schedule::Schedule, larch_task::schedule::Policy)>,
    /// The weekdays a new schedule runs on (`Schedule::Calendar::days`).
    pub task_days: u8,
    /// A field to focus on the next frame: a step Enter just added, made outside a window call.
    pub focus_next: Option<Entity<TextInput>>,
    /// The schedule the composer is editing, as it was when opened.
    pub task_editing: Option<crate::tasks_model::ScheduledRecord>,
    pub data: PathBuf,
    pub prefs: Prefs,
    /// The copy Larch Setup installed, which it updates; None for a build from source or the demo.
    pub install: Option<crate::update::Install>,
    /// Larch Setup's last answer to "is a newer release out?", and when it came.
    pub found: Option<crate::update::Found>,
    pub checked: Option<Instant>,
    /// Why the last check failed, for Settings; a background check never raises a toast.
    pub check_err: Option<String>,
    pub checking: bool,
    /// The sidebar's update card was put off until the next launch.
    pub update_later: bool,
    /// Larch Setup reopened this app after an update that did not install and was undone; said
    /// until dismissed, in place of the offer.
    pub update_failed: bool,
    pub os_dark: bool,
    /// The window has the system's focus.
    active: bool,
    pub os_reduce: bool,
    /// The page column's width in `u` units, as of this frame. gpui has no media queries: a
    /// narrow window (down to its 880 px minimum) drops the chat's side panel and grid columns.
    pub room: f32,
    pub page: Page,
    pub mtab: MTab,
    pub stab: STab,
    pub st: AppState,
    pub models: Vec<ModelEntry>,
    pub chats: Vec<ChatEntry>,
    pub threads: HashMap<String, Thread>,
    pub open: Option<String>,
    /// The next message's images, in the order they were added.
    pub chips: Vec<Chip>,
    /// The images still being read for the next message, by `Chip::number`. Each has a place in
    /// the composer, and the message waits for them. Leaving the chat lets go of them, so one
    /// that ends late joins no other message.
    pub reading: Vec<u64>,
    /// Images added so far, the newest's `Chip::number`.
    images_added: u64,
    /// What the composer held for each place it left (None is Home), back when that place opens.
    drafts: HashMap<Option<String>, Held>,
    /// Half a device pixel, which `mid` moves a glyph down by (see there).
    pub half: Pixels,
    /// Saved chats' images by reference: None once one could not be read; absent while it is.
    pub pics: HashMap<String, Option<Arc<gpui::Image>>>,
    pub attach_later: Vec<String>,
    pub repo_later: Option<PathBuf>,
    pub chip: Option<&'static str>,
    pub composer: Entity<TextInput>,
    pub search: Entity<TextInput>,
    pub fact_in: Entity<TextInput>,
    pub edit_in: Entity<TextInput>,
    pub name_in: Entity<TextInput>,
    /// The apps the user has open for calls, by name with commas between them.
    pub calls_in: Entity<TextInput>,
    pub port_in: Entity<TextInput>,
    pub mcp_in: Entity<TextInput>,
    pub knob_in: Entity<TextInput>,
    /// The MCP tools page: the registry search, "add your own" (name, command or URL), and the
    /// address a sign-in's browser ended on.
    pub mcp: Mcp,
    pub mcpq_in: Entity<TextInput>,
    pub mcp_name_in: Entity<TextInput>,
    pub mcp_target_in: Entity<TextInput>,
    pub mcp_paste_in: Entity<TextInput>,
    pub knobs: Vec<Knob>,
    pub ledger: logic::Ledger,
    pub samples: VecDeque<(u64, f64)>,
    /// Where the pointer is across the throughput chart (0 left, 1 right), and the chart's box as
    /// last painted, which the pointer is measured against.
    pub chart_at: Option<f32>,
    pub chart_box: std::rc::Rc<std::cell::Cell<Option<gpui::Bounds<gpui::Pixels>>>>,
    pub last: Option<EngineSample>,
    pub editing_knob: Option<String>,
    pub facts: Vec<Fact>,
    pub mem_on: bool,
    /// The page view a cite opened, over the chat.
    pub docview: Option<DocView>,
    /// The file open beside the chat (files.rs).
    pub file: crate::files::Panel,
    /// The parts of files picked in the panel that go with the next message.
    pub quotes: Vec<crate::files::Quote>,
    /// The sent quote whose own text shows under its chip: the message's place in the open
    /// chat, and the quote's in the message.
    pub quote_open: Option<(usize, usize)>,
    pub editing: Option<(String, String)>,
    pub hf: Hf,
    pub dls: BTreeMap<String, Dl>,
    /// Faster versions being made, by the original's path: how far (0 to 1) and seconds so far.
    pub fasters: BTreeMap<String, (f64, f64)>,
    /// Models whose card loads the original although a faster version is made: the person chose
    /// it, or the faster version did not run faster here. Until the faster version is chosen again.
    pub originals: BTreeSet<String>,
    pub toast: Option<Toast>,
    pub failed: Option<String>,
    /// A model's speed (`Prefs::tok_s`) changed since prefs were last saved: saved as a reply ends,
    /// not each second while it runs, nor lost at quit as before.
    tok_s_dirty: bool,
    /// The model being loaded and since when, to time it.
    pub loading: Option<(String, Instant)>,
    /// Loads asked of the core that have not ended.
    loads: usize,
    /// Messages sent with no model loaded, each with its chat: they go on as the loads end.
    after_load: Vec<(String, AfterLoad)>,
    /// The launch screen while the last model loads again: its name and the expected load in ms.
    pub boot: Option<(String, f64)>,
    /// The launch has yet to load the last model (once, after the first model list).
    pub autoload: bool,
    pub popover: bool,
    /// The composer's Attach menu (Files or Folder) is open.
    pub attach_menu: bool,
    pub pop_ix: usize,
    pub armed: Option<String>,
    /// The chat whose "..." menu is open, and in which list (`chat_menu`'s `place`): a chat can
    /// show in Recent and on Chats at once, and only the row it opened from owns it.
    pub menu: Option<(&'static str, String)>,
    /// The chat whose name is being edited in its row, in `rename_in`, and in which list.
    pub renaming: Option<(&'static str, String)>,
    pub rename_in: Entity<TextInput>,
    /// Bumped by each rename: a chat list read before it is stale (`take_chats`).
    pub chats_rev: u64,
    pub sun: Tree,
    pub snip: usize,
    /// The local server's last answer to a check ([`Ecl::server_now`] shows it only while the
    /// port field still holds `server_for`, the port it was checked on).
    pub server: Option<Result<(u16, String), String>>,
    pub server_for: String,
    /// Bumped by each check, so an earlier check that answers last is dropped.
    pub server_checks: u64,
    /// Settings › Advanced's own state (advanced.rs).
    pub adv: crate::advanced::Advanced,
    pub focus: FocusHandle,
    /// The welcome or the tour stop on screen (tour.rs).
    pub tour: Option<crate::tour::At>,
    /// The tour card's focus, for its keys.
    pub tour_focus: FocusHandle,
    /// The next frame moves the focus to the welcome's name field or the tour card.
    pub tour_refocus: bool,
    /// The open thread's text and what the mouse selected in it.
    pub sel: Selection,
    /// The chat's right-click menu while open: its window point and the item under it.
    pub ctx: Option<(Point<Pixels>, Option<usize>)>,
    shown: Page,
    _subs: Vec<Subscription>,
}

type Res<T> = Result<T, String>;

/// What a message waiting for a model does once one is loaded, or with why none is.
type AfterLoad = Box<dyn FnOnce(&mut Ecl, Res<()>, &mut Context<Ecl>)>;

/// What Settings and the sidebar say after Larch Setup undid an update that did not install.
pub const FAILED_UPDATE: &str = "The last update did not install and was undone. This version still \
                                 runs, and your chats are kept.";

/// What a restart would stop, as "a reply, 2 task runs and a download"; None when nothing is going.
fn going(
    replies: usize,
    unsent: usize,
    runs: usize,
    downloads: usize,
    copies: usize,
) -> Option<String> {
    let count = |n: usize, one: &str, many: &str| match n {
        0 => None,
        1 => Some(one.to_owned()),
        n => Some(format!("{n} {many}")),
    };
    let mut parts: Vec<String> = [
        count(replies, "a reply", "replies"),
        count(unsent, "a message not sent yet", "messages not sent yet"),
        count(runs, "a task run", "task runs"),
        count(downloads, "a model download", "model downloads"),
        count(
            copies,
            "a faster version being made",
            "faster versions being made",
        ),
    ]
    .into_iter()
    .flatten()
    .collect();
    let last = parts.pop()?;
    Some(match parts.is_empty() {
        true => last,
        false => format!("{} and {last}", parts.join(", ")),
    })
}

impl Ecl {
    /// The window over `core` (None: the demo), reading the core's events from `rx`.
    pub fn new(
        core: Res<Option<Arc<larch_app::App>>>,
        installed: bool,
        update_failed: bool,
        rx: UnboundedReceiver<Event>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let (core, startup_err) = match core {
            Ok(c) => (c, None),
            Err(e) => (None, Some(e)),
        };
        let demo = core.is_none() && startup_err.is_none();
        // First of all at a quit, as the system may end the app during the wait below.
        cx.on_app_quit(|s, cx| {
            s.keep_edit(cx);
            async {}
        })
        .detach();
        // A quit stops the task service, so a step mid-effect settles rather than being cut off.
        // Bounded: past 2 s the quit goes on, and the next start recovers the step. App-scoped,
        // not this view's: a title-bar close drops the view before the quit observers run.
        if let Some(core) = core.clone() {
            App::on_app_quit(cx, move |_| {
                let (done, stopped) = std::sync::mpsc::channel();
                let core = core.clone();
                std::thread::spawn(move || drop(done.send(core.stop_tasks())));
                match stopped.recv_timeout(Duration::from_secs(2)) {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => eprintln!("cannot stop the tasks: {e}"),
                    Err(_) => {
                        eprintln!("the tasks did not stop in 2 s; the next start recovers them")
                    }
                }
                async {}
            })
            .detach();
        }
        let data = larch_fetch::data_dir().unwrap_or_else(|_| std::env::temp_dir().join("larch"));
        let (prefs, prefs_err) = if demo {
            (Prefs::default(), None)
        } else {
            Prefs::load(&data)
        };
        let th = Theme::light(prefs.light);
        let field = |cx: &mut Context<Self>, ph: &str, multi: bool| {
            cx.new(|cx| TextInput::new(cx, ph, multi, if multi { 10 } else { 1 }, th))
        };
        let composer = field(
            cx,
            "Ask anything, attach papers, or point me at a repo…",
            true,
        );
        let search = field(cx, "Search Hugging Face", false);
        let task_goal = field(
            cx,
            "Compare the four MoE papers and tell me which routing holds up",
            false,
        );
        let task_done = field(
            cx,
            "Names the routing that holds up and cites each paper",
            true,
        );
        let task_time = field(cx, "7:45 am", false);
        let fact_in = field(cx, "Something to remember, in one sentence", false);
        let edit_in = field(cx, "", false);
        let rename_in = field(cx, "Chat name", false);
        let name_in = field(cx, "Your name", false);
        let calls_in = field(cx, "FaceTime, zoom.us", false);
        let port_in = field(cx, "8080", false);
        let mcp_in = field(cx, "8090", false);
        let knob_in = field(cx, "", false);
        let adv = crate::advanced::Advanced::new(cx, th);
        let mcpq_in = field(
            cx,
            "Search the MCP Registry, for example time or github",
            false,
        );
        let mcp_name_in = field(cx, "My notes", false);
        let mcp_target_in = field(
            cx,
            "uvx mcp-server-time   or   https://example.com/mcp",
            false,
        );
        let mcp_paste_in = field(cx, "The address the browser ended on", false);
        name_in.update(cx, |i, cx| i.set_text(&prefs.name, cx));
        port_in.update(cx, |i, cx| i.set_text("8080", cx));
        mcp_in.update(cx, |i, cx| i.set_text("8090", cx));
        let subs = vec![
            cx.subscribe_in(&composer, window, |s, _, _: &Submitted, w, cx| {
                s.send(w, cx)
            }),
            cx.subscribe(&composer, |s, _, e: &PastedImage, cx| s.pasted(e, cx)),
            cx.subscribe(&composer, |s, _, e: &PastedFiles, cx| {
                s.add_image_files(e.0.clone(), cx)
            }),
            cx.subscribe(&search, |s, _, _: &Submitted, cx| s.hf_search(cx)),
            cx.subscribe(&mcpq_in, |s, _, _: &Submitted, cx| s.mcp_search(false, cx)),
            cx.subscribe(&fact_in, |s, _, _: &Submitted, cx| s.remember(cx)),
            cx.subscribe(&edit_in, |s, _, _: &Submitted, cx| s.save_edit(cx)),
            cx.subscribe(&rename_in, |s, _, _: &Submitted, cx| s.save_rename(cx)),
            // The same field asks the name in the welcome, where Enter answers it.
            cx.subscribe(&name_in, |s, _, _: &Submitted, cx| {
                if s.tour == Some(crate::tour::At::Welcome) {
                    crate::tour::next(s, cx)
                } else {
                    s.save_name(cx)
                }
            }),
            cx.subscribe(&calls_in, |s, _, _: &Submitted, cx| s.save_call_apps(cx)),
            cx.subscribe(&knob_in, |s, _, _: &Submitted, cx| s.set_knob(cx)),
            cx.subscribe_in(&task_done, window, |_, input, _: &Submitted, w, cx| {
                input.update(cx, |i, cx| {
                    gpui::EntityInputHandler::replace_text_in_range(i, None, "\n", w, cx)
                })
            }),
            cx.observe_window_appearance(window, |s, w, cx| {
                s.os_dark = matches!(
                    w.appearance(),
                    WindowAppearance::Dark | WindowAppearance::VibrantDark
                );
                cx.notify();
            }),
            // Another program may have saved the file open beside the chat meanwhile. Adaptive mode
            // follows the window's focus.
            cx.observe_window_activation(window, |s, w, cx| {
                let active = w.is_window_active();
                s.active = active;
                if let Some(core) = &s.core {
                    core.set_focused(active);
                }
                if active {
                    s.refresh_file(cx);
                }
            }),
        ];
        // The title bar's close asks first about an unsaved edit in the file panel and what is
        // going, and closes only on a yes.
        let me = cx.entity().downgrade();
        window.on_window_should_close(cx, move |w, cx| {
            me.update(cx, |s, cx| {
                let asks = s.asks_to_end(cx);
                if asks {
                    s.ask_to_end("Close", w, cx, |w, _| w.remove_window());
                }
                !asks
            })
            .unwrap_or(true)
        });
        let install = (installed && !demo)
            .then(|| larch_fetch::install_root().ok())
            .flatten()
            .and_then(|root| crate::update::Install::read(&root));
        let mut s = Ecl {
            install,
            found: None,
            checked: None,
            check_err: None,
            checking: false,
            update_later: false,
            update_failed,
            core,
            start_err: startup_err.clone(),
            tasks: crate::tasks_model::Model::default(),
            task_goal,
            task_steps: Vec::new(),
            task_done,
            task_planning: "initial".into(),
            task_request: 0,
            task_loading: false,
            task_dirty: false,
            task_busy: Default::default(),
            task_poll: 0,
            task_watch: false,
            task_pending: None,
            task_repeat: false,
            task_time,
            task_rules: BTreeMap::new(),
            task_days: larch_task::schedule::EVERY_DAY,
            focus_next: None,
            task_editing: None,
            data,
            prefs,
            active: true,
            os_dark: matches!(
                window.appearance(),
                WindowAppearance::Dark | WindowAppearance::VibrantDark
            ),
            os_reduce: logic::os_reduce_motion(),
            room: f32::MAX,
            page: Page::Home,
            mtab: MTab::Library,
            stab: STab::Appearance,
            st: AppState {
                health: Health::Empty,
                model: None,
                device: String::new(),
                data_dir: String::new(),
                gpu_total_bytes: None,
                gpu_free_bytes: None,
                agent_folder: None,
                libraries: Vec::new(),
                hf_cache: None,
                docs_keep_ready: true,
                tasks_web: false,
                code_mode: false,
                vision: false,
                vision_error: None,
                max_context: None,
                max_context_pending: false,
                engine_restarts: 0,
                last_fault: None,
                hf_endpoint: String::new(),
                hf_endpoint_env: false,
                hf_token: None,
                hf_token_hub: None,
                hf_token_env: false,
                search_key: None,
                adaptive: Default::default(),
            },
            models: Vec::new(),
            chats: Vec::new(),
            threads: HashMap::new(),
            open: None,
            chips: Vec::new(),
            reading: Vec::new(),
            images_added: 0,
            drafts: HashMap::new(),
            half: px(0.),
            pics: HashMap::new(),
            attach_later: Vec::new(),
            repo_later: None,
            chip: None,
            composer,
            search,
            fact_in,
            edit_in,
            rename_in,
            menu: None,
            renaming: None,
            chats_rev: 0,
            name_in,
            calls_in,
            port_in,
            mcp_in,
            knob_in,
            mcp: Mcp::default(),
            mcpq_in,
            mcp_name_in,
            mcp_target_in,
            mcp_paste_in,
            knobs: Vec::new(),
            ledger: logic::Ledger::default(),
            samples: VecDeque::new(),
            chart_at: None,
            chart_box: Default::default(),
            last: None,
            editing_knob: None,
            facts: Vec::new(),
            mem_on: true,
            docview: None,
            file: Default::default(),
            quotes: Vec::new(),
            quote_open: None,
            editing: None,
            hf: Hf::default(),
            dls: BTreeMap::new(),
            fasters: BTreeMap::new(),
            originals: BTreeSet::new(),
            toast: None,
            loading: None,
            loads: 0,
            after_load: Vec::new(),
            boot: None,
            autoload: !demo,
            failed: startup_err.map(|e| format!("{NO_START}: {e}")),
            tok_s_dirty: false,
            popover: false,
            attach_menu: false,
            pop_ix: 0,
            armed: None,
            sun: Tree::new(Mood::Rest),
            snip: 0,
            server: None,
            server_for: String::new(),
            server_checks: 0,
            adv,
            focus: cx.focus_handle(),
            tour: None,
            tour_focus: cx.focus_handle(),
            dashboard: Default::default(),
            dash_focus: cx.focus_handle(),
            dash_scroll: ScrollHandle::new(),
            tour_refocus: false,
            sel: Selection::default(),
            ctx: None,
            shown: Page::Home,
            _subs: subs,
        };
        s.tasks.reviewed = s.prefs.reviewed.clone();
        // One toast shows at a time, so a start with several things to say says them in one.
        let mut said: Vec<String> = prefs_err.into_iter().collect();
        if s.core.is_some()
            && let Some(why) = larch_app::unused_gpu()
        {
            said.push(format!("Models run on the CPU, not your GPU: {why}."));
            // Kept for Settings › Advanced, which says it for as long as it holds.
            s.adv.unused_gpu = Some(why);
        }
        // An edit the last quit could not ask about.
        if !demo && let Some(kept) = crate::files::unsaved_edit(&s.data) {
            let at = crate::pages::home_short(&kept.display().to_string());
            said.push(format!(
                "Larch closed before an edit was saved. Your text is in {at} until you move or delete it."
            ));
            s.say_act(said.join(" "), "Show in folder", Act::Reveal(kept));
        } else if !said.is_empty() {
            s.say(said.join(" "));
        }
        // A new install is welcomed once the core runs, so its answer can be saved. `--demo` has
        // no core and saves nothing; Settings › General replays the tour there.
        if s.core.is_some() && s.prefs.welcomed < crate::tour::TOUR {
            crate::tour::welcome(&mut s);
        }
        if demo {
            crate::demo::seed(&mut s);
        } else {
            s.refresh(cx);
            s.load_memory(cx);
            // Home's This month card.
            crate::dashboard::read(&mut s, cx);
            // From the start, not from the Tasks page's first visit: until then the workflow
            // service was never hosted, so schedules did not run and nothing told the user.
            s.task_watch = true;
            crate::tasks::watch(cx);
            s.call(
                cx,
                |c| c.list_downloads(),
                |s, d, _| {
                    for d in d.into_iter().filter(|d| d.state == "running") {
                        s.dls.insert(
                            d.id,
                            Dl {
                                repo: d.repo,
                                file: d.file,
                                got: d.received_bytes,
                                total: d.total_bytes,
                                bps: 0.,
                            },
                        );
                    }
                },
            );
        }
        if s.install.is_some() {
            // A while after launch, so the check never competes with loading the model; then daily.
            cx.spawn(async move |this, cx| {
                cx.background_executor()
                    .timer(Duration::from_secs(30))
                    .await;
                while this
                    .update(cx, |s, cx| {
                        if s.prefs.updates {
                            s.check_updates(cx)
                        }
                    })
                    .is_ok()
                {
                    cx.background_executor().timer(crate::update::EVERY).await;
                }
            })
            .detach();
        }
        cx.spawn(async move |this, cx| {
            let mut rx = rx;
            while let Some(e) = rx.next().await {
                if this.update(cx, |s, cx| s.on_event(e, cx)).is_err() {
                    break;
                }
            }
        })
        .detach();
        window.focus(&s.composer.focus_handle(cx));
        s
    }

    /// The colours in force.
    pub fn theme(&self) -> Theme {
        let dark = match self.prefs.mode {
            Mode::System => self.os_dark,
            Mode::Light => false,
            Mode::Dark => true,
        };
        if dark {
            Theme::dark(self.prefs.dark)
        } else {
            Theme::light(self.prefs.light)
        }
    }

    /// The tree holds still: Animation off, Motion Reduced or Off, or System with the OS asking.
    pub fn still(&self) -> bool {
        !self.prefs.animate
            || match self.prefs.motion {
                Motion::System => self.os_reduce,
                Motion::Full => false,
                Motion::Reduced | Motion::Off => true,
            }
    }

    /// Shows `text` in a toast.
    pub fn say(&mut self, text: impl Into<String>) {
        self.set_toast(Some(Toast {
            text: text.into(),
            act: None,
            at: Instant::now(),
        }));
    }

    /// A toast with a button.
    pub fn say_act(&mut self, text: impl Into<String>, label: &str, act: Act) {
        self.set_toast(Some(Toast {
            text: text.into(),
            act: Some((label.into(), act)),
            at: Instant::now(),
        }));
    }

    /// `t` in place of the toast; a selection in the old one goes with it, or the next would
    /// show it and stay up holding it.
    pub fn set_toast(&mut self, t: Option<Toast>) {
        if self.sel.holds(select::TOAST) {
            self.sel.clear();
        }
        self.toast = t;
    }

    /// Checks the cites of chat `id`'s answers against its documents, each answer once, for the
    /// buttons under it. The documents are read where the agent reads them, off the UI thread.
    fn check_cites(&mut self, id: String, cx: &mut Context<Self>) {
        let Some(t) = self.threads.get(&id) else {
            return;
        };
        let texts: Vec<(usize, String)> = (t.items.iter().enumerate())
            .filter_map(|(i, it)| match it {
                Item::Text { text, .. } if text.contains('[') && !t.cites.contains_key(&i) => {
                    Some((i, text.clone()))
                }
                _ => None,
            })
            .collect();
        if texts.is_empty() {
            return;
        }
        let chat = id.clone();
        self.try_call(
            cx,
            move |c| {
                let docs = c.documents(&chat)?;
                Ok(texts
                    .into_iter()
                    .map(|(i, text)| {
                        let links = logic::cite_links(&text, &docs);
                        (i, text, links)
                    })
                    .collect::<Vec<_>>())
            },
            move |s, got, cx| {
                let Some(t) = s.threads.get_mut(&id) else {
                    return;
                };
                for (i, text, links) in got {
                    // The chat may have been reloaded since: only the answer it was made from.
                    if matches!(t.items.get(i), Some(Item::Text { text: now, .. }) if *now == text)
                    {
                        t.cites.insert(i, links);
                    }
                }
                cx.notify();
            },
            // An answer with no documents to check against shows no buttons, which is not an error.
            |_, _, _| {},
        );
    }

    /// The page view over the chat: the cited page, the quote highlighted.
    fn docview_el(&self, th: &Theme, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        let v = self.docview.as_ref()?;
        let th2 = *th;
        let shut = cx.listener(|s, _, _, cx| {
            s.docview = None;
            cx.notify()
        });
        Some(
            div()
                .id("docview-back")
                .absolute()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .bg(fade(th.ink, 0.35))
                .occlude()
                .on_click(cx.listener(|s, _, _, cx| {
                    s.docview = None;
                    cx.notify()
                }))
                .child(
                    div()
                        .id("docview")
                        .w(u(760.))
                        .max_w_full()
                        .h(u(560.))
                        .max_h_full()
                        .flex()
                        .flex_col()
                        .rounded(u(16.))
                        .bg(th.card)
                        .border_1()
                        .border_color(th.line)
                        .shadow(shadow(th))
                        .occlude()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .px(u(20.))
                                .py(u(14.))
                                .border_b_1()
                                .border_color(th.line)
                                .child(
                                    div()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .child(v.title.clone()),
                                )
                                .child(
                                    div()
                                        .id("docview-x")
                                        .cursor_pointer()
                                        .child(icon("x", 12., th.ink3))
                                        .on_click(shut),
                                ),
                        )
                        .child(
                            div()
                                .id("docview-rows")
                                .flex_1()
                                .min_h_0()
                                .p(u(20.))
                                .overflow_y_scroll()
                                .text_size(u(14.))
                                .line_height(u(22.))
                                .child(StyledText::new(v.page.clone()).with_runs(page_runs(
                                    &th2,
                                    &v.page,
                                    v.hit.clone(),
                                ))),
                        ),
                ),
        )
    }

    /// Asks Larch Setup whether a newer release is out. A failure shows in Settings, not as a
    /// toast, so a computer offline never nags.
    pub fn check_updates(&mut self, cx: &mut Context<Self>) {
        let Some(install) = self.install.clone().filter(|_| !self.checking) else {
            return;
        };
        self.checking = true;
        let task = cx.background_spawn(async move { install.check() });
        cx.spawn(async move |this, cx| {
            let r = task.await;
            this.update(cx, |s, cx| {
                s.checking = false;
                s.checked = Some(Instant::now());
                match r {
                    Ok(f) => {
                        s.found = Some(f);
                        s.check_err = None;
                    }
                    Err(e) => s.check_err = Some(e),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// The newer release to offer, if any: never while pinned.
    pub fn update_offer(&self) -> Option<String> {
        crate::update::offer(self.install.as_ref()?, self.found.as_ref()?)
    }

    /// What ending the app would stop now, in words: replies, messages that wait for a model, task
    /// runs, downloads and faster versions being made. None of them goes on by itself at the next
    /// start.
    fn would_stop(&self) -> Option<String> {
        let live = || self.threads.values().filter(|t| t.live);
        let unsent = live().filter(|t| t.waits).count();
        going(
            live().count() - unsent,
            unsent,
            self.tasks.running(),
            self.dls.len(),
            self.fasters.len(),
        )
    }

    /// Asks `question` before `verb` (Quit, Close or Restart) stops `going`, and runs `then` on a
    /// yes.
    fn ask_going(
        &self,
        question: &str,
        verb: &str,
        going: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
        then: impl FnOnce(&mut Self, &mut Window, &mut Context<Self>) + 'static,
    ) {
        let doing = match verb {
            "Quit" => "Quitting",
            "Close" => "Closing",
            _ => "Restarting",
        };
        let answer = window.prompt(
            PromptLevel::Warning,
            question,
            Some(&format!("{doing} now stops {going}.")),
            &[verb, "Not now"],
            cx,
        );
        cx.spawn_in(window, async move |this, cx| {
            if answer.await == Ok(0) {
                this.update_in(cx, then).ok();
            }
        })
        .detach();
    }

    /// Whether the app has something to ask before it ends: an unsaved edit, or what `would_stop`
    /// says. The demo's replies and downloads are only drawn.
    pub fn asks_to_end(&self, cx: &App) -> bool {
        self.file_held(cx) || (self.core.is_some() && self.would_stop().is_some())
    }

    /// Runs `then`, which ends the app, once the user agrees to what that stops and to drop an
    /// unsaved edit. The edit comes last: a no to either keeps it.
    pub fn ask_to_end(
        &mut self,
        verb: &'static str,
        window: &mut Window,
        cx: &mut Context<Self>,
        then: impl FnOnce(&mut Window, &mut App) + 'static,
    ) {
        let end = move |s: &mut Self, w: &mut Window, cx: &mut Context<Self>| {
            s.ask_unsaved(verb, w, cx, move |_, w, cx| then(w, cx))
        };
        match self.would_stop().filter(|_| self.core.is_some()) {
            Some(g) => self.ask_going(&format!("{verb} Larch?"), verb, &g, window, cx, end),
            None => end(self, window, cx),
        }
    }

    /// Hands over to Larch Setup, which installs once this app has quit and then opens it again.
    /// It asks first while anything is going (`would_stop`).
    pub fn restart_to_update(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.file_unsaved(cx) {
            return;
        }
        let Some(going) = self.would_stop() else {
            return self.update_now(cx);
        };
        let question = "Restart Larch to update?";
        self.ask_going(question, "Restart", &going, window, cx, |s, _, cx| {
            s.update_now(cx)
        });
    }

    fn update_now(&mut self, cx: &mut Context<Self>) {
        let Some(install) = &self.install else {
            return;
        };
        match install.update() {
            Ok(()) => cx.quit(),
            Err(e) => self.say(e),
        }
    }

    /// Why nothing runs, for an action taken without a core.
    fn no_core(&self) -> String {
        match &self.start_err {
            Some(e) => format!("Larch did not start: {e}"),
            None => "This is the demo, so nothing runs. Start Larch without --demo to use your \
                     models."
                .into(),
        }
    }

    /// Runs `f` on the core off the UI thread, then `then` with its result; an error is shown as
    /// it is. Without a core nothing runs and a toast says why.
    pub fn call<T: Send + 'static>(
        &mut self,
        cx: &mut Context<Self>,
        f: impl FnOnce(&larch_app::App) -> Res<T> + Send + 'static,
        then: impl FnOnce(&mut Self, T, &mut Context<Self>) + 'static,
    ) {
        self.try_call(cx, f, then, |s, e, _| s.say(e));
    }

    /// `call`, with `fail` handling the error in place of the toast.
    pub fn try_call<T: Send + 'static>(
        &mut self,
        cx: &mut Context<Self>,
        f: impl FnOnce(&larch_app::App) -> Res<T> + Send + 'static,
        then: impl FnOnce(&mut Self, T, &mut Context<Self>) + 'static,
        fail: impl FnOnce(&mut Self, String, &mut Context<Self>) + 'static,
    ) {
        let Some(core) = self.core.clone() else {
            // Refused as the core would, so whatever the caller set up is put back.
            fail(self, self.no_core(), cx);
            cx.notify();
            return;
        };
        let task = cx.background_spawn(async move { f(&core) });
        cx.spawn(async move |this, cx| {
            let r = task.await;
            this.update(cx, |s, cx| {
                match r {
                    Ok(v) => then(s, v, cx),
                    Err(e) => fail(s, e, cx),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Reads the chat list again.
    pub fn reload_chats(&mut self, cx: &mut Context<Self>) {
        let rev = self.chats_rev;
        self.call(
            cx,
            |c| c.list_chats(),
            move |s, c, cx| s.take_chats(c, rev, cx),
        );
    }

    /// Shows `chats`, read at `rev`, and the open threads' names from it. A list read before a
    /// rename is read again instead: the rename's own read can come before a chat made with this
    /// one (`open_as_chat`).
    pub fn take_chats(&mut self, chats: Vec<ChatEntry>, rev: u64, cx: &mut Context<Self>) {
        if rev != self.chats_rev {
            self.reload_chats(cx);
            return;
        }
        for c in &chats {
            if let Some(t) = self.threads.get_mut(&c.id) {
                t.title = c.title.clone();
            }
        }
        self.chats = chats;
    }

    /// Reads the app state and the model list again.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let rev = self.chats_rev;
        self.try_call(
            cx,
            // The state last: the lists can take seconds, and an older state landing after them
            // would undo what adaptive mode's events said meanwhile.
            |c| {
                let (models, chats) = (c.list_models()?, c.list_chats()?);
                Ok((c.app_state(), models, chats))
            },
            move |s, (st, models, chats), cx| {
                let loaded = st.model.is_some() && st.model != s.st.model;
                if st.health == Health::Failed {
                    s.failed
                        .get_or_insert_with(|| "The GPU stopped responding.".into());
                }
                // The apps for calls follow what is saved, unless they are being typed in.
                if s.calls_in.read(cx).text == s.st.adaptive.call_apps.join(", ") {
                    let calls = st.adaptive.call_apps.join(", ");
                    s.calls_in.update(cx, |i, cx| i.set_text(&calls, cx));
                }
                s.st = st;
                s.models = models;
                // Again after the event: a last sample can come behind it.
                if s.st.health == Health::Empty {
                    s.forget_engine();
                }
                s.take_chats(chats, rev, cx);
                if loaded {
                    // Whatever loaded it, the next launch loads it again.
                    if s.prefs.last_model != s.st.model {
                        s.prefs.last_model = s.st.model.clone();
                        s.save_prefs();
                    }
                    s.load_knobs(cx);
                }
                if std::mem::take(&mut s.autoload) {
                    s.load_last(cx);
                }
            },
            // A message sent before the first list waits for it.
            |s, e, cx| {
                s.say(e.clone());
                s.go_on(Err(e), cx)
            },
        );
    }

    pub fn load_knobs(&mut self, cx: &mut Context<Self>) {
        self.call(cx, |c| c.knobs(), |s, k, _| s.knobs = k);
    }

    /// Reads memory again.
    pub fn load_memory(&mut self, cx: &mut Context<Self>) {
        self.call(
            cx,
            |c| Ok((c.memory_list()?, c.memory_enabled())),
            |s, (f, on), _| {
                s.facts = f;
                s.mem_on = on;
            },
        );
    }

    /// The engine is gone, and its speed, memory, settings and changes with it.
    fn forget_engine(&mut self) {
        self.last = None;
        self.samples.clear();
        self.knobs.clear();
        self.ledger.new_engine();
    }

    fn on_event(&mut self, e: Event, cx: &mut Context<Self>) {
        match e {
            Event::Chat { id, event } => self.on_chat(id, event, cx),
            Event::Sample(sm) => {
                let t = now_ms();
                if self.samples.back().is_none_or(|(at, _)| t >= at + 1000) {
                    self.samples.push_back((t, sm.tok_s));
                }
                while self
                    .samples
                    .front()
                    .is_some_and(|(at, _)| t.saturating_sub(*at) > 600_000)
                {
                    self.samples.pop_front();
                }
                self.last = Some(sm);
            }
            Event::Config(c) => {
                if let Some(k) = self.knobs.iter_mut().find(|k| k.name == c.knob) {
                    k.value = c.new;
                }
                self.ledger.changes.insert(0, c);
            }
            Event::Failed(f) => self.failed = Some(f.message),
            Event::Health(h) => {
                self.st.health = h;
                match h {
                    // The old engine is gone; the next one numbers its changes afresh. Its load is
                    // timed from here, not from the click: the old engine's shutdown is no part
                    // of the next launch's load.
                    Health::Loading => {
                        self.forget_engine();
                        if let Some(l) = &mut self.loading {
                            l.1 = Instant::now();
                        }
                    }
                    Health::Failed => {
                        self.failed
                            .get_or_insert_with(|| "The GPU stopped responding.".into());
                    }
                    Health::Ready => {
                        // The next launch loads this model again, and times its bar by this load
                        // averaged with the ones before: one load from a cold disk, or one from a
                        // warm cache, never halves or doubles the next bar alone.
                        if let Some((path, at)) = self.loading.take() {
                            let ms = at.elapsed().as_millis() as u64;
                            let had = self.prefs.load_ms.get(&path);
                            let ms = had.map_or(ms, |&had| (had + ms) / 2);
                            self.prefs.load_ms.insert(path.clone(), ms);
                            self.prefs.last_model = Some(path);
                            self.save_prefs();
                        }
                        // The bar fills before the launch screen goes, never leaving mid-way.
                        if self.boot.is_some() {
                            cx.spawn(async move |this, cx| {
                                cx.background_executor().timer(BOOT_FULL).await;
                                this.update(cx, |s, cx| {
                                    if s.st.health == Health::Ready {
                                        s.boot = None;
                                        cx.notify();
                                    }
                                })
                                .ok();
                            })
                            .detach();
                        }
                        self.refresh(cx);
                        self.load_knobs(cx);
                    }
                    Health::Empty => {
                        self.loading = None;
                        self.boot = None;
                        self.forget_engine();
                    }
                }
            }
            Event::DownloadProgress(p) => {
                let d = self.dls.entry(p.id).or_insert(Dl {
                    repo: p.repo,
                    file: p.file,
                    got: 0,
                    total: 0,
                    bps: 0.,
                });
                d.got = p.received_bytes;
                d.total = p.total_bytes;
                d.bps = if d.bps > 0. {
                    d.bps * 0.7 + p.bytes_per_sec * 0.3
                } else {
                    p.bytes_per_sec
                };
            }
            Event::DownloadDone(p) => {
                self.dls.remove(&p.id);
                if let Some(Ok(files)) = self.hf.files.get_mut(&p.repo) {
                    files
                        .iter_mut()
                        .filter(|f| f.file == p.file)
                        .for_each(|f| f.downloaded = true);
                }
                let note = p.note.map(|n| format!(" {n}")).unwrap_or_default();
                // With no model loaded, the download has nothing to stand in for: it loads at once,
                // as Home's first-model card promised, also when other models are on this computer.
                let first = loads_download(
                    self.st.health,
                    self.st.model.as_deref(),
                    self.loading.is_some(),
                );
                if first {
                    if !note.is_empty() {
                        self.say(note.trim_start().to_owned());
                    }
                    self.load_model(p.path.clone(), cx);
                } else {
                    self.say_act(
                        format!("{} is downloaded.{note}", logic::base_name(&p.file)),
                        "Use it",
                        Act::Load(p.path.clone()),
                    );
                }
                // Where a faster version runs better on this computer, it is offered right away:
                // in the toast when the download loaded on its own (else the toast's "Use it"
                // stays, and the card offers it).
                let (path, name) = (p.path.clone(), logic::base_name(&p.file).to_owned());
                if first {
                    self.try_call(
                        cx,
                        move |c| Ok(c.faster_for(&path).map(|f| (path, f))),
                        move |s, offer, _| {
                            if let Some((path, _)) =
                                offer.filter(|(_, f)| f.copy.is_none() && !f.building)
                            {
                                s.say_act(
                                    format!(
                                        "{name} is downloaded. It can run faster on this computer."
                                    ),
                                    "Make it faster",
                                    Act::Faster(path),
                                );
                            }
                        },
                        |_, _, _| {},
                    );
                }
                self.refresh(cx);
                self.notify_os(
                    "Download finished",
                    &format!("{} is ready to use.", logic::base_name(&p.file)),
                );
            }
            Event::DownloadFailed(p) => {
                self.dls.remove(&p.id);
                if p.cancelled {
                    self.say("Download cancelled.");
                } else {
                    self.say_act(p.message, "Try again", Act::DownloadAnyway(p.repo, p.file));
                }
            }
            Event::FasterProgress(p) => {
                self.fasters.insert(p.path, (p.fraction, p.seconds));
            }
            Event::FasterDone(p) => {
                self.fasters.remove(&p.path);
                // The listing has not caught up yet: the switch below loads the copy it names.
                if let Some(m) = self.models.iter_mut().find(|m| m.path == p.path) {
                    m.faster = Some(Faster {
                        copy: Some(p.copy.clone()),
                        building: false,
                    });
                }
                let name = self.listed_name(&p.path);
                // Chatting went on on the original meanwhile: it moves to the faster one now. A
                // reply being written refuses the switch, and the toast's "Try again" retries it.
                if self.st.model.as_deref() == Some(p.path.as_str()) {
                    self.use_faster(p.path.clone(), true, cx);
                } else {
                    self.say_act(
                        format!("The faster version of {name} is ready."),
                        "Use it",
                        Act::UseFaster(p.path.clone()),
                    );
                }
                self.notify_os(
                    "Faster version ready",
                    &format!("{name} now runs faster on this computer."),
                );
                self.refresh(cx);
            }
            Event::FasterFailed(p) => {
                self.fasters.remove(&p.path);
                self.say(if p.cancelled {
                    "Stopped making the faster version.".to_owned()
                } else {
                    p.message
                });
                self.refresh(cx);
            }
            Event::Allowed(_) => {}
            // A server connected, failed, signed in or was turned off.
            Event::Mcp(_) => self.mcp_refresh(cx),
            Event::Dashboard(e) => crate::dashboard::on_refresh(self, e, cx),
            Event::Adaptive(a) => self.st.adaptive = a,
        }
        cx.notify();
    }

    fn on_chat(&mut self, id: String, e: ChatEvent, cx: &mut Context<Self>) {
        // A chat's name comes after its answer ended, perhaps while the user scrolls back
        // through it: it changes the header and the list only, never the thread's scroll or
        // order, and a chat this window does not have (deleted just now) gets no thread from it.
        match e {
            // The name is read back from disk, not taken from the event: one prepared before a
            // rename can arrive after it, and the saved name is the user's.
            ChatEvent::Title { .. } => {
                self.reload_chats(cx);
                return;
            }
            // Said on its own, not in the thread, whose next reply may already be streaming.
            ChatEvent::TitleFailed { message } => {
                self.say(message);
                return;
            }
            _ => {}
        }
        let mut ask_now = None;
        // A write in the open chat reads the file beside it again.
        let (mut refresh, opened) = (false, self.open.as_ref() == Some(&id));
        // The chat forgot a fact, which the side panel lists. A save has its own event.
        let mut forgot = false;
        let t = self
            .threads
            .entry(id.clone())
            .or_insert_with(|| Thread::new("Chat"));
        t.updated = now_ms();
        match e {
            ChatEvent::Delta { text } => {
                t.progress = None;
                t.live = true;
                t.delta(text);
            }
            ChatEvent::Done {
                finish,
                prompt_tokens,
                cached_tokens,
                ttft_ms,
                tok_s,
                ..
            } => {
                t.live = false;
                t.progress = None;
                t.stop_open();
                t.docs.ended();
                if finish == "cancelled" {
                    match t.items.last_mut() {
                        Some(Item::Text { cut, .. }) => *cut = true,
                        // Stopped before any answer text (still reasoning, or mid-step): an
                        // empty answer carries the mark, so the turn does not just end.
                        _ => t.items.push(Item::Text {
                            text: String::new(),
                            cut: true,
                        }),
                    }
                }
                // A reply's own rate is the model's speed here. The engine's samples are not:
                // the last one of a reply, as it tails off, read 8 tok/s for a 56 tok/s model.
                if tok_s > 0.
                    && let Some(m) = self.st.model.clone()
                {
                    self.prefs.tok_s.insert(m, tok_s);
                    self.tok_s_dirty = true;
                }
                if tok_s > 0. {
                    t.stats = Some(Stats {
                        tok_s,
                        ttft_ms,
                        reused: if prompt_tokens > 0 {
                            cached_tokens as f64 / prompt_tokens as f64
                        } else {
                            0.
                        },
                    });
                }
                self.sun.set(Mood::Done);
                self.reload_chats(cx);
                if finish != "cancelled" {
                    self.ended_behind(&id, "Larch is done");
                }
                self.check_cites(id, cx);
                if std::mem::take(&mut self.tok_s_dirty) {
                    self.save_prefs();
                }
            }
            // In place of `Done` (a GPU fault, a turn with no answer, a failed code run): its open
            // steps and helpers stop with it, or they showed as running for good.
            ChatEvent::Error { message } => {
                t.live = false;
                t.progress = None;
                t.stop_open();
                t.docs.ended();
                t.items.push(Item::Error(message));
                self.ended_behind(&id, "Larch stopped");
            }
            ChatEvent::ToolCall { name, args } => {
                t.progress = None;
                t.live = true;
                let (now, done) = logic::describe(&name, &args);
                t.steps().push(Step {
                    name,
                    args,
                    now,
                    done,
                    sum: String::new(),
                    st: StepState::Run,
                    count: 1,
                });
            }
            ChatEvent::ToolResult { name, summary } => {
                refresh = name == "write_file";
                forgot = name == "forget";
                t.tool_result(name, summary)
            }
            ChatEvent::Confirm { name, args } => {
                t.turn_step(StepState::Run, StepState::Wait);
                t.ask = Some(Ask::Confirm { name, args });
                ask_now = t.ask_line();
            }
            ChatEvent::CodeAsk {
                name,
                args,
                path,
                folder,
            } => {
                t.ask = Some(Ask::Code {
                    name,
                    args,
                    path,
                    folder,
                });
                ask_now = t.ask_line();
            }
            ChatEvent::Notice { text } => t.items.push(Item::Notice(text)),
            ChatEvent::Thinking { text } => {
                t.progress = None;
                t.live = true;
                t.reasoning(text);
            }
            ChatEvent::MemorySaved { receipt } => {
                t.items.push(Item::Saved {
                    receipt,
                    line: None,
                    again: false,
                });
                self.load_memory(cx);
            }
            ChatEvent::Packet {
                title,
                body,
                diff,
                tests_before,
                tests_after,
                scope,
                outside,
                stop,
                checkpoint,
                ..
            } => {
                t.items.push(Item::Packet(Box::new(Packet {
                    title,
                    body,
                    diff,
                    before: tests_before,
                    after: tests_after,
                    scope,
                    outside,
                    stop,
                    checkpoint,
                    decided: None,
                })));
                t.ask = Some(Ask::Packet);
                ask_now = t.ask_line();
            }
            ChatEvent::Progress { text } => t.progress = Some(text),
            ChatEvent::Documents { state, text } => t.docs.apply(&state, &text),
            // This reply's helpers, as they stand: the tree spawns them on the first word.
            ChatEvent::Helpers { helpers } => t.set_helpers(
                helpers
                    .into_iter()
                    .map(crate::crew::Helper::from_chat)
                    .collect(),
            ),
            // Taken above: they touch no thread.
            ChatEvent::Title { .. } | ChatEvent::TitleFailed { .. } => {}
        }
        if let Some((q, _)) = ask_now {
            self.needs_you(&q);
        }
        if refresh && opened {
            self.refresh_file(cx);
        }
        if forgot {
            self.load_memory(cx);
        }
    }

    /// Chat `id`'s turn ended, well or not, while the person is in another app: a notification, so
    /// they need not come back to look.
    fn ended_behind(&self, id: &str, title: &str) {
        if self.active {
            return;
        }
        let chat = (self.chats.iter().find(|c| c.id == id)).map_or("Chat", |c| c.title.as_str());
        self.notify_os(title, chat);
    }

    /// An ask arrived: the OS notification and the chime, as Settings > Assistant says.
    fn needs_you(&mut self, q: &str) {
        self.notify_os("Larch needs you", q);
        if self.prefs.sound {
            chime();
        }
    }

    /// The OS notification, when Settings > Assistant allows it.
    pub(crate) fn notify_os(&self, title: &str, body: &str) {
        if !self.prefs.notify || self.core.is_none() {
            return;
        }
        notify(title, body);
    }

    /// Opens chat `id`, reading its saved messages the first time.
    pub fn open_chat(&mut self, id: String, cx: &mut Context<Self>) {
        if !self.set_open(Some(id.clone()), cx) {
            return;
        }
        self.page = Page::Chat;
        self.sel.clear();
        self.ctx = None;
        self.popover = false;
        let title = self
            .chats
            .iter()
            .find(|c| c.id == id)
            .map_or("Chat".into(), |c| c.title.clone());
        let t = self
            .threads
            .entry(id.clone())
            .or_insert_with(|| Thread::new(&title));
        if t.loaded || self.core.is_none() {
            return;
        }
        t.loaded = true;
        let cid = id.clone();
        let failed = id.clone();
        self.try_call(
            cx,
            move |c| Ok((c.open_chat(&cid)?, c.attachments(&cid)?)),
            move |s, (msgs, files), cx| {
                let Some(t) = s.threads.get_mut(&id) else {
                    return;
                };
                let live = std::mem::take(&mut t.items);
                t.items = saved_items(&msgs);
                t.items.extend(live);
                t.files = files;
                t.scroll.scroll_to_bottom();
                s.load_pics(&id, cx);
                s.check_cites(id, cx);
            },
            // Read again at the next open, not left empty for the rest of the session.
            move |s, e, _| {
                s.say(e);
                if let Some(t) = s.threads.get_mut(&failed) {
                    t.loaded = false;
                }
            },
        );
    }

    /// Reads the images chat `id`'s saved messages show that this window has not read yet.
    fn load_pics(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(t) = self.threads.get(id) else {
            return;
        };
        let refs: Vec<String> = (t.items.iter())
            .flat_map(|i| match i {
                Item::User { images, .. } => images.as_slice(),
                _ => &[][..],
            })
            .filter_map(|p| match p {
                // One that failed is read again: another chat may still have its file.
                Pic::Saved(r) if !matches!(self.pics.get(r), Some(Some(_))) => Some(r.clone()),
                _ => None,
            })
            .collect();
        if refs.is_empty() {
            return;
        }
        let cid = id.to_owned();
        self.try_call(
            cx,
            move |c| {
                Ok((refs.into_iter())
                    .map(|r| {
                        let image = (c.chat_image(&cid, &r).ok())
                            .and_then(|b| images::sniff(&b).map(|f| (f, b)))
                            .and_then(|(f, b)| images::preview(f, b).ok());
                        (r, image)
                    })
                    .collect::<Vec<_>>())
            },
            |s, read, _| s.pics.extend(read),
            |_, _, _| {},
        );
    }

    /// A paste in the composer that held no text: its image joins the next message. When the
    /// window read none, the OS clipboard is asked (a Windows bitmap, or Windows under WSL).
    fn pasted(&mut self, e: &PastedImage, cx: &mut Context<Self>) {
        if let Some(image) = &e.0 {
            let bytes = image.bytes().to_vec();
            self.add_image(move || Ok(bytes), cx);
        } else {
            let read = cx.background_spawn(async { images::os_clipboard_png() });
            let number = self.read_begins();
            cx.spawn(async move |this, cx| {
                let png = read.await;
                this.update(cx, |s, cx| {
                    if let (true, Some(png)) = (s.read_ends(number), png) {
                        s.add_image(move || Ok(png), cx)
                    }
                    cx.notify();
                })
                .ok();
            })
            .detach();
        }
    }

    /// An image starts to be read for the next message: its number (`Chip::number`).
    fn read_begins(&mut self) -> u64 {
        self.images_added += 1;
        self.reading.push(self.images_added);
        self.images_added
    }

    /// Image `number` was read or could not be. False when the message no longer waits for it:
    /// the user took it off, or left the chat.
    fn read_ends(&mut self, number: u64) -> bool {
        let before = self.reading.len();
        self.reading.retain(|n| *n != number);
        self.reading.len() < before
    }

    /// Files dropped on the composer: images join the message; other files attach with + Attach,
    /// which a toast says.
    pub fn drop_files(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        let (pictures, rest): (Vec<PathBuf>, Vec<PathBuf>) =
            (paths.iter().cloned()).partition(|p| images::image_path(p));
        if !rest.is_empty() {
            self.say(match pictures.is_empty() {
                true => "Only images can be dropped here. Attach other files with + Attach.",
                false => "Only the images were added. Attach the other files with + Attach.",
            });
        }
        self.add_image_files(pictures, cx);
        cx.notify();
    }

    /// Image files dropped on the composer or picked with Attach join the next message.
    pub fn add_image_files(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        for p in paths {
            self.add_image(move || images::read_file(&p), cx);
        }
    }

    /// Adds the image `read` gives to the next message: checked here, converted when its format
    /// is one larch does not decode, then taken by the core (`App::image_add`), which encodes it
    /// while the user types. A refusal is a toast; the chip shows once the core has it, and until
    /// then a place for it, which the message waits for.
    pub fn add_image(
        &mut self,
        read: impl FnOnce() -> Result<Vec<u8>, String> + Send + 'static,
        cx: &mut Context<Self>,
    ) {
        self.add_image_then(read, |_| {}, cx);
    }

    /// `add_image`, running `taken` once the image is a chip of the message it was added to, and
    /// not when it was refused, taken off or left behind.
    pub fn add_image_then(
        &mut self,
        read: impl FnOnce() -> Result<Vec<u8>, String> + Send + 'static,
        taken: impl FnOnce(&mut Self) + 'static,
        cx: &mut Context<Self>,
    ) {
        let waiting = self.chips.iter().filter(|c| !c.sending).count() + self.reading.len();
        let (vision, why) = (self.st.vision, self.st.vision_error.clone());
        if let Some(no) = images::refusal(waiting, 0, vision, why.as_deref()) {
            self.say(no);
            cx.notify();
            return;
        }
        let number = self.read_begins();
        self.try_call(
            cx,
            move |c| {
                let (bytes, format) = images::readable(read()?)?;
                if let Some(no) = images::refusal(0, bytes.len(), true, None) {
                    return Err(no);
                }
                // The core first: it refuses a picture that is too large by its header, before
                // the chip's copy decodes it.
                Ok((c.image_add(&bytes)?, images::preview(format, bytes)))
            },
            move |s, (info, image), _| {
                // Older unsent images this one pushed out of the core's memory for drafts go.
                let before = s.chips.len();
                (s.chips).retain(|c| c.sending || !info.evicted.contains(&c.reference));
                let gone = before - s.chips.len();
                if gone > 0 {
                    s.say(format!(
                        "{gone} earlier image{} dropped to make room; add again to send.",
                        if gone == 1 { " was" } else { "s were" }
                    ));
                }
                if !s.read_ends(number) {
                    return;
                }
                // The same picture again is with the message already.
                if s.chips
                    .iter()
                    .any(|c| c.reference == info.reference && !c.sending)
                {
                    return taken(s);
                }
                let waiting = s.chips.iter().filter(|c| !c.sending).count();
                if let Some(no) = images::refusal(waiting, 0, true, None) {
                    s.say(no);
                    return;
                }
                let image = match image {
                    Ok(i) => i,
                    Err(e) => return s.say(e),
                };
                let after = (s.chips.iter()).position(|c| !c.sending && c.number > number);
                let chip = Chip {
                    reference: info.reference,
                    image,
                    tokens: info.tokens,
                    sending: false,
                    number,
                };
                s.chips.insert(after.unwrap_or(s.chips.len()), chip);
                taken(s);
            },
            move |s, e, _| {
                if s.read_ends(number) {
                    s.say(e)
                }
            },
        );
    }

    /// The core refused the message carrying `refs`, written in `place`: their chips are back
    /// there, to send again, and in no other chat's message box.
    fn images_unsent(&mut self, place: &Option<String>, refs: &[String]) {
        let here = self.open == *place;
        let (mut back, mut rest) = (Vec::new(), Vec::new());
        for mut c in std::mem::take(&mut self.chips) {
            if !c.sending || !refs.contains(&c.reference) {
                rest.push(c);
                continue;
            }
            c.sending = false;
            match here {
                true => rest.push(c),
                false => back.push(c),
            }
        }
        self.chips = rest;
        if !back.is_empty() {
            let held = self.drafts.entry(place.clone()).or_default();
            back.append(&mut held.images);
            held.images = back;
        }
    }

    /// A new, empty chat in the composer.
    pub fn new_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.set_open(None, cx) {
            return;
        }
        self.page = Page::Home;
        self.chips.retain(|c| c.sending);
        self.quotes.clear();
        self.reading.clear();
        self.attach_later.clear();
        self.repo_later = None;
        self.chip = None;
        window.focus(&self.composer.focus_handle(cx));
        cx.notify();
    }

    /// Sends the composer's text: to the open chat, or to a new one.
    pub fn send(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self
            .open
            .as_ref()
            .and_then(|id| self.threads.get(id))
            .is_some_and(|t| t.live)
        {
            return;
        }
        // Sent now, the message would go without a picture the user added to it.
        if !self.reading.is_empty() {
            self.say("Still reading the picture. Send once it shows here.");
            cx.notify();
            return;
        }
        let typed = self.composer.read(cx).text.trim().to_owned();
        // The message's images: their chips hide from now until the core takes or refuses it.
        let (refs, pics): (Vec<String>, Vec<Pic>) = (self.chips.iter())
            .filter(|c| !c.sending)
            .map(|c| (c.reference.clone(), Pic::Live(c.image.clone())))
            .unzip();
        if typed.is_empty() && refs.is_empty() && self.quotes.is_empty() {
            return;
        }
        // Nothing to answer it, and nothing to load unasked: it stays in the message box.
        let first = || relaunch(&self.prefs, &self.models);
        if self.empty() && self.loads == 0 && !self.autoload && first().is_none() {
            self.pick_model(String::new(), cx);
            return;
        }
        let chip = self.chip.take();
        // Everything the send consumes, put back whole if the core refuses it.
        let mut draft = Draft {
            typed: typed.clone(),
            chip,
            attach: std::mem::take(&mut self.attach_later),
            repo: self.repo_later.clone(),
            quotes: std::mem::take(&mut self.quotes),
        };
        let thread = self.open.as_ref().and_then(|id| self.threads.get(id));
        let task = logic::send_task(
            chip,
            &typed,
            (thread.and_then(|t| t.repo.as_ref()))
                .or(self.repo_later.as_ref())
                .is_some(),
            thread.is_some_and(|t| !t.files.is_empty()) || !draft.attach.is_empty(),
        );
        let folder = self
            .open
            .as_ref()
            .and_then(|id| self.threads.get(id))
            .and_then(|t| t.repo.clone())
            .or(self.repo_later.clone())
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let text = match task {
            Some(t) => match logic::prompt(t, &typed, &folder) {
                Ok(p) => p,
                Err(e) => {
                    self.say(e);
                    self.redraft(self.open.clone(), draft, cx);
                    cx.notify();
                    return;
                }
            },
            None => typed.clone(),
        };
        // The parts of files picked in the panel lead the message, sent and shown.
        let lead = crate::files::quotes_text(&draft.quotes);
        let text = format!("{lead}{}", crate::files::own_text(&text));
        self.composer.update(cx, |i, cx| {
            i.take(cx);
        });
        let open = self.open.clone();
        let repo = open
            .as_ref()
            .and_then(|id| self.threads.get(id))
            .and_then(|t| t.repo.clone())
            .or(self.repo_later.clone());
        let intent = logic::send_intent(chip, repo.is_some(), self.st.code_mode);
        let user = Item::User {
            text: format!("{lead}{typed}"),
            files: Vec::new(),
            images: pics,
        };
        let message = Outgoing {
            text,
            attach: draft.attach.clone(),
            repo: repo.clone(),
            intent,
            refs: refs.clone(),
        };
        for c in &mut self.chips {
            if refs.contains(&c.reference) {
                c.sending = true;
            }
        }
        if let Some(id) = open {
            let t = self
                .threads
                .get_mut(&id)
                .expect("an open chat has a thread");
            t.items.push(user);
            t.docs.first_word = None;
            t.live = true;
            t.task = task.or(t.task);
            t.scroll.scroll_to_bottom();
            let failed = id.clone();
            let refused = move |s: &mut Self, attached, e, cx: &mut Context<Self>| {
                // Those are the chat's now: their × there detaches them.
                draft.attach.drain(..attached);
                s.send_failed(&failed, draft, &refs, e, cx)
            };
            self.deliver(id, message, refused, cx);
        } else {
            if self.core.is_none() {
                self.images_unsent(&None, &refs);
                self.say(self.no_core());
                self.redraft(None, draft, cx);
                cx.notify();
                return;
            }
            let title = logic::clip(
                match (typed.is_empty(), draft.quotes.first()) {
                    (false, _) => &draft.typed,
                    (true, Some(q)) if refs.is_empty() => logic::base_name(&q.path),
                    (true, _) => "Image",
                },
                40,
            );
            self.repo_later = None;
            let (retry, unsent) = (draft.clone(), refs.clone());
            self.try_call(
                cx,
                |c| c.new_chat(None),
                move |s, id, cx| {
                    let mut t = s.threads.remove(&id).unwrap_or_else(|| Thread::new(&title));
                    t.title = title;
                    t.loaded = true;
                    t.repo = repo;
                    t.task = task;
                    t.items.insert(0, user);
                    t.live = true;
                    s.threads.insert(id.clone(), t);
                    // From Home, the chat opens under the message box as it is: a picture added
                    // since the send, read or not yet, and new text are for its next message.
                    // Home has no file beside it to hold the page; were one there, the new
                    // chat would run in the list and the user stay with the edit.
                    if s.open.is_none() {
                        s.open = Some(id.clone());
                    }
                    if s.set_open(Some(id.clone()), cx) {
                        s.sel.clear();
                        s.page = Page::Chat;
                    }
                    let failed = id.clone();
                    let refused = move |s: &mut Self, _, e, cx: &mut Context<Self>| {
                        s.first_send_failed(failed, retry, &refs, e, cx)
                    };
                    s.deliver(id, message, refused, cx);
                },
                move |s, e, cx| {
                    s.say(e);
                    s.images_unsent(&None, &unsent);
                    s.redraft(None, draft, cx);
                },
            );
        }
        window.focus(&self.composer.focus_handle(cx));
        cx.notify();
    }

    /// Sends `m` in chat `id` once a model is loaded, its files attached first; `refused` gets how
    /// many of them attached all the same, and why it did not go.
    fn deliver(
        &mut self,
        id: String,
        m: Outgoing,
        refused: impl FnOnce(&mut Self, usize, String, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        let (chat, sent) = (id.clone(), m.refs.clone());
        let go = move |s: &mut Self, ready: Res<()>, cx: &mut Context<Self>| {
            if let Err(e) = ready {
                return refused(s, 0, e, cx);
            }
            let to = id.clone();
            s.call(
                cx,
                move |c| {
                    let (mut files, mut n) = (None, 0);
                    for p in &m.attach {
                        match c.attach(&to, p) {
                            Ok(a) => (files, n) = (Some(a.attached), n + 1),
                            Err(e) => return Ok((files, n, Err(e))),
                        }
                    }
                    let r = c.agent_send(&to, &m.text, m.repo.as_deref(), m.intent, &m.refs);
                    Ok((files, n, r))
                },
                move |s, (files, n, r), cx| {
                    // The chat lists what this send attached, as an attach in it does.
                    if let (Some(t), Some(files)) = (s.threads.get_mut(&id), files) {
                        t.files = files;
                    }
                    match r {
                        Ok(()) => s.sent(&sent, cx),
                        Err(e) => refused(s, n, e, cx),
                    }
                },
            );
        };
        self.with_model(chat, Box::new(go), cx);
    }

    /// The engine is known to hold no model: nothing loads one unless it is asked to.
    fn empty(&self) -> bool {
        self.core.is_some() && self.st.model.is_none() && self.st.health == Health::Empty
    }

    /// Runs `then`, a message to chat `id`, once a model is loaded: now when one is, else as the
    /// load under way ends or the one this starts. A GPU that stopped is the core's to say.
    fn with_model(&mut self, id: String, then: AfterLoad, cx: &mut Context<Self>) {
        if self.core.is_none() {
            return then(self, Err(self.no_core()), cx);
        }
        if self.loads == 0 && !self.empty() {
            return then(self, Ok(()), cx);
        }
        if let Some(t) = self.threads.get_mut(&id) {
            t.waits = true;
        }
        self.after_load.push((id, then));
        match (self.loads, self.autoload) {
            // The first list of models starts the load.
            (0, true) => self.refresh(cx),
            (0, false) => self.load_last(cx),
            _ => {}
        }
    }

    /// The messages waiting for a model go on once no load is under way: out, or with `Err` back
    /// to the message box.
    fn go_on(&mut self, r: Res<()>, cx: &mut Context<Self>) {
        if self.loads == 0 {
            for w in std::mem::take(&mut self.after_load) {
                self.resume(w, r.clone(), cx);
            }
        }
    }

    fn resume(&mut self, (id, then): (String, AfterLoad), r: Res<()>, cx: &mut Context<Self>) {
        if let Some(t) = self.threads.get_mut(&id) {
            t.waits = false;
        }
        then(self, r, cx)
    }

    /// The core took the message carrying `refs`: their chips go (one added meanwhile stays), and
    /// the list shows the chat while it answers, not only once the answer ends.
    fn sent(&mut self, refs: &[String], cx: &mut Context<Self>) {
        (self.chips).retain(|c| !(c.sending && refs.contains(&c.reference)));
        self.reload_chats(cx);
    }

    /// A message the core refused: the chat stops waiting, says why, and the draft and its images
    /// are back in the composer to send again.
    fn send_failed(
        &mut self,
        id: &str,
        draft: Draft,
        refs: &[String],
        e: String,
        cx: &mut Context<Self>,
    ) {
        if let Some(t) = self.threads.get_mut(id) {
            t.live = false;
            t.items.push(Item::Error(e));
        }
        let place = Some(id.to_owned());
        self.images_unsent(&place, refs);
        self.redraft(place, draft, cx);
    }

    /// A new chat's first message was refused, so the chat holds nothing: it is removed rather
    /// than listed for good as an empty "New chat", and the draft goes back in Home's composer
    /// with the reason.
    fn first_send_failed(
        &mut self,
        id: String,
        mut draft: Draft,
        refs: &[String],
        e: String,
        cx: &mut Context<Self>,
    ) {
        self.threads.remove(&id);
        if self.open.as_deref() == Some(id.as_str()) {
            // The message box goes back to Home as it is, unless a draft waits there.
            if !self.drafts.contains_key(&None) && !self.file_held(cx) {
                self.open = None;
                self.close_file(cx);
            }
            self.go(Page::Home, cx);
        }
        self.images_unsent(&None, refs);
        self.say(e);
        // The chat that showed the message is gone: text typed since joins it, not replaces it.
        let since = match (&self.open, self.drafts.get_mut(&None)) {
            (None, _) => self.composer.update(cx, |i, cx| i.take(cx)),
            (Some(_), Some(h)) => std::mem::take(&mut h.draft.typed),
            (Some(_), None) => String::new(),
        };
        if !since.trim().is_empty() {
            draft.typed = format!("{}\n\n{since}", draft.typed)
                .trim_start()
                .to_owned();
        }
        // Home's composer, also when an unsaved edit beside the chat kept its page (`set_open`),
        // which has no composer now.
        self.redraft(None, draft, cx);
        self.delete_chat(id, cx);
    }

    /// Opens `to` (None is Home) under the composer: what was typed for the place it leaves waits
    /// for it, and `to` gets its own draft back, so one chat's half-typed message never follows
    /// into another. Images still sending stay with their send (`images_unsent`).
    ///
    /// Returns false, having changed nothing, when the file beside the chat has an edit that is
    /// not saved (`file_unsaved` says so): the edit keeps its chat until it is saved or
    /// discarded, so the caller must not go on to show another page.
    #[must_use]
    fn set_open(&mut self, to: Option<String>, cx: &mut Context<Self>) -> bool {
        if self.open == to {
            return true;
        }
        if self.file_unsaved(cx) {
            return false;
        }
        let (images, sending) = std::mem::take(&mut self.chips)
            .into_iter()
            .partition(|c| !c.sending);
        self.chips = sending;
        let left = Held {
            draft: Draft {
                typed: self.composer.update(cx, |i, cx| i.take(cx)),
                chip: self.chip.take(),
                attach: std::mem::take(&mut self.attach_later),
                repo: self.repo_later.take(),
                quotes: std::mem::take(&mut self.quotes),
            },
            images,
        };
        let from = std::mem::replace(&mut self.open, to);
        self.quote_open = None;
        // The file beside the chat was that chat's.
        self.close_file(cx);
        if left.draft != Draft::default() || !left.images.is_empty() {
            self.drafts.insert(from, left);
        }
        // An image still being read was for the place just left.
        if !std::mem::take(&mut self.reading).is_empty() {
            self.say("You left while a picture was being read, so it was not added.");
        }
        if let Some(h) = self.drafts.remove(&self.open) {
            self.composer
                .update(cx, |i, cx| i.set_text(&h.draft.typed, cx));
            self.chip = h.draft.chip;
            self.attach_later = h.draft.attach;
            self.repo_later = h.draft.repo;
            self.quotes = h.draft.quotes;
            self.chips.extend(h.images);
        }
        true
    }

    /// Puts a refused send's draft back where it was written (`Draft::back_into`): the composer
    /// when `place` (a chat, or None for Home) is still open, and otherwise that place's waiting
    /// draft, so a message refused after the user moved on does not land in another chat.
    fn redraft(&mut self, place: Option<String>, d: Draft, cx: &mut Context<Self>) {
        if self.open != place {
            let (now, images) = match self.drafts.remove(&place) {
                Some(h) => (h.draft, h.images),
                None => Default::default(),
            };
            let draft = d.back_into(now);
            self.drafts.insert(place, Held { draft, images });
            return;
        }
        let now = Draft {
            typed: self.composer.read(cx).text.clone(),
            chip: self.chip.take(),
            attach: std::mem::take(&mut self.attach_later),
            repo: self.repo_later.take(),
            quotes: std::mem::take(&mut self.quotes),
        };
        let shown = now.typed.clone();
        let back = d.back_into(now);
        if back.typed != shown {
            self.composer
                .update(cx, |i, cx| i.set_text(&back.typed, cx));
        }
        self.chip = back.chip;
        self.attach_later = back.attach;
        self.repo_later = back.repo;
        self.quotes = back.quotes;
    }

    fn stop_reply(&mut self, cx: &mut Context<Self>) {
        if let Some(id) = self
            .open
            .clone()
            .filter(|id| self.threads.get(id).is_some_and(|t| t.live))
        {
            // One waiting for a model comes back to the message box: the core knows nothing of it.
            if let Some(i) = self.after_load.iter().position(|w| w.0 == id) {
                let w = self.after_load.remove(i);
                return self.resume(w, Err("Stopped before it was sent.".into()), cx);
            }
            self.call(cx, move |c| c.cancel(&id), |_, _, _| {});
        }
    }

    /// Answers chat `id`'s ask: `yes` for a Confirm or a Packet, or a code-mode decision.
    pub fn answer(
        &mut self,
        id: String,
        yes: bool,
        decision: Option<Decision>,
        cx: &mut Context<Self>,
    ) {
        let Some(t) = self.threads.get_mut(&id) else {
            return;
        };
        let Some(ask) = t.ask.take() else { return };
        t.live = true;
        if matches!(ask, Ask::Packet) {
            set_decided(t, Some(yes));
        }
        if yes {
            t.turn_step(StepState::Wait, StepState::Run);
        }
        let ask_now = ask.clone();
        let back = id.clone();
        // Refused: the ask comes back unanswered, so the user can answer again.
        let fail = move |s: &mut Self, e: String, _: &mut Context<Self>| {
            if let Some(t) = s.threads.get_mut(&back) {
                t.live = false;
                if matches!(ask, Ask::Packet) {
                    set_decided(t, None);
                }
                if yes {
                    t.turn_step(StepState::Run, StepState::Wait);
                }
                t.ask = Some(ask);
            }
            s.say(e);
        };
        match ask_now {
            Ask::Confirm { .. } => {
                self.try_call(cx, move |c| c.agent_confirm(&id, yes), |_, _, _| {}, fail)
            }
            Ask::Code { .. } => {
                let d = decision.unwrap_or(if yes { Decision::Once } else { Decision::No });
                self.try_call(cx, move |c| c.code_answer(&id, d), |_, _, _| {}, fail)
            }
            Ask::Packet => self.try_call(cx, move |c| c.code_decide(&id, yes), |_, _, _| {}, fail),
        }
        cx.notify();
    }

    fn remember(&mut self, cx: &mut Context<Self>) {
        let text = self.fact_in.read(cx).text.trim().to_owned();
        if text.is_empty() {
            return;
        }
        self.fact_in.update(cx, |i, cx| {
            i.take(cx);
        });
        self.call(
            cx,
            move |c| c.memory_add(&text),
            |s, r, cx| {
                s.say_act(
                    format!("I'll remember: {}", logic::fact_sentence(&r.text)),
                    "Undo",
                    Act::Undo(r),
                );
                s.load_memory(cx);
            },
        );
    }

    fn save_edit(&mut self, cx: &mut Context<Self>) {
        let Some((slug, expected)) = self.editing.take() else {
            return;
        };
        let text = self.edit_in.read(cx).text.trim().to_owned();
        self.call(
            cx,
            move |c| c.memory_update(&slug, &expected, &text),
            |s, changed, cx| {
                if changed {
                    s.say("Saved.");
                }
                s.load_memory(cx);
            },
        );
        cx.notify();
    }

    fn save_name(&mut self, cx: &mut Context<Self>) {
        self.prefs.name = crate::tour::clean_name(&self.name_in.read(cx).text);
        self.save_prefs();
        self.say("Saved.");
        cx.notify();
    }

    /// Saves the apps for calls as typed, and shows them as they were saved.
    fn save_call_apps(&mut self, cx: &mut Context<Self>) {
        let typed = self.calls_in.read(cx).text.clone();
        self.call(
            cx,
            move |c| c.set_call_apps(&typed),
            |s, a, cx| {
                let calls = a.call_apps.join(", ");
                s.calls_in.update(cx, |i, cx| i.set_text(&calls, cx));
                s.st.adaptive = a;
                s.say("Saved.");
            },
        );
    }

    fn set_knob(&mut self, cx: &mut Context<Self>) {
        let Some(name) = self.editing_knob.take() else {
            return;
        };
        let typed = self.knob_in.read(cx).text.trim().to_owned();
        let Ok(v) = typed.parse::<f64>() else {
            self.say(format!("{typed} is not a number."));
            cx.notify();
            return;
        };
        self.call(
            cx,
            move |c| c.knob_set(&name, v),
            |s, r, cx| {
                s.say(match r {
                    KnobResult::Applied { .. } => "Applied.".to_owned(),
                    KnobResult::Pending { reason } => format!("Queued: {reason}"),
                    KnobResult::Rejected { reason } => format!("Not applied: {reason}"),
                });
                s.load_knobs(cx);
            },
        );
    }

    /// Saves the window settings; a failure is shown.
    pub fn save_prefs(&mut self) {
        if self.core.is_none() {
            return;
        }
        if let Err(e) = self.prefs.save(&self.data) {
            self.say(e);
        }
    }

    /// Runs a toast's button.
    pub fn act(&mut self, a: Act, cx: &mut Context<Self>) {
        self.set_toast(None);
        match a {
            Act::Restore(g) => self.call(
                cx,
                move |c| c.memory_restore(&g),
                |s, _, cx| {
                    s.say("It's back.");
                    s.load_memory(cx)
                },
            ),
            Act::Undo(r) => self.call_undo(r, cx),
            Act::Load(p) => self.load_model(p, cx),
            Act::DownloadAnyway(repo, file) => self.download(repo, file, true, cx),
            Act::Faster(p) => self.make_faster(p, cx),
            Act::UseFaster(p) => self.use_faster(p, true, cx),
            Act::Reveal(p) => cx.reveal_path(&p),
        }
    }

    /// Undoes a memory save; the outcome replaces the toast or the chat's receipt line.
    pub fn call_undo(&mut self, r: Receipt, cx: &mut Context<Self>) {
        let Some(core) = self.core.clone() else {
            self.say(self.no_core());
            return;
        };
        let slug = r.slug.clone();
        let task = cx.background_spawn(async move { core.memory_undo(&r) });
        cx.spawn(async move |this, cx| {
            let err = task.await.err();
            this.update(cx, |s, cx| {
                let (line, again) = logic::undo_outcome(err.as_deref());
                let mut shown = false;
                for t in s.threads.values_mut() {
                    for i in &mut t.items {
                        if let Item::Saved {
                            receipt,
                            line: l,
                            again: a,
                        } = i
                            && receipt.slug == slug
                        {
                            *l = Some(line.clone());
                            *a = again;
                            shown = true;
                        }
                    }
                }
                if !shown {
                    s.say(line);
                }
                s.load_memory(cx);
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Loads the model to start with (`relaunch`), at launch or for a message sent with none
    /// loaded: behind the launch screen, unless a message waits, which shows in its chat. With
    /// nothing to load unasked, opens the model picker.
    fn load_last(&mut self, cx: &mut Context<Self>) {
        if self.st.model.is_some() || self.st.health == Health::Loading {
            return self.go_on(Ok(()), cx);
        }
        let last = self.prefs.last_model.clone();
        // Why the last model is not the one that loads, when it is not.
        let gone = |l: &String| match listing(&self.models, l) {
            None => format!("{} is no longer in a library", logic::base_name(l)),
            Some(m) => format!("This version of Larch does not run {}", m.name),
        };
        if let Some((path, name, expect)) = relaunch(&self.prefs, &self.models) {
            let instead = (last.as_ref().filter(|l| **l != path))
                .map(|l| format!("{}, so {name} loads instead.", gone(l)));
            if self.after_load.is_empty() {
                self.boot = Some((name, expect));
            }
            self.load_model(path, cx);
            if let Some(text) = instead {
                self.say(text);
            }
        } else {
            let why = last.map(|l| format!("{}. ", gone(&l))).unwrap_or_default();
            // On a first launch Home already offers a first model to download.
            if why.is_empty() && self.models.is_empty() && self.after_load.is_empty() {
                return;
            }
            self.go_on(Err("Pick a model to start.".into()), cx);
            self.pick_model(why, cx);
        }
    }

    /// Opens Models > Library to pick a model in, said after `why`; Home, which offers a first one
    /// to download, when there is none. The tour keeps the page it is on.
    fn pick_model(&mut self, why: String, cx: &mut Context<Self>) {
        let (page, line) = match self.models.is_empty() {
            true => (Page::Home, "Download a model to start."),
            false => (Page::Models, "Pick a model to start."),
        };
        // Said first: an unsaved edit that keeps the page says so over it.
        self.say(format!("{why}{line}"));
        if !matches!(self.tour, Some(crate::tour::At::Stop(_))) {
            self.mtab = MTab::Library;
            self.go(page, cx);
        }
        cx.notify();
    }

    /// A listed model's name (its faster version's too), else its file's.
    fn listed_name(&self, path: &str) -> String {
        listing(&self.models, path).map_or(logic::base_name(path).to_owned(), |m| m.name.clone())
    }

    /// Starts making the faster version of the model at `path`; its card shows how far it got.
    pub fn make_faster(&mut self, path: String, cx: &mut Context<Self>) {
        // Shown before the call: a build that fails at once (no disk space) sends its end before
        // the call returns, and that end removes it.
        self.fasters.insert(path.clone(), (0., 0.));
        let p = path.clone();
        self.try_call(
            cx,
            move |c| c.build_faster(&p),
            |s, _, cx| s.refresh(cx),
            move |s, e, cx| {
                s.fasters.remove(&path);
                s.say(e);
                s.refresh(cx);
            },
        );
    }

    /// Runs the model at `path` as its faster version (`on`) or as the original. A faster version
    /// that does not load is deleted and the original loaded again; the toast says so.
    pub fn use_faster(&mut self, path: String, on: bool, cx: &mut Context<Self>) {
        let target = match on {
            true => (self.models.iter().find(|m| m.path == path))
                .and_then(|m| m.faster.as_ref()?.copy.clone())
                .unwrap_or_else(|| path.clone()),
            false => path.clone(),
        };
        self.say(match on {
            true => "Switching to the faster version",
            false => "Switching to the original",
        });
        let was = self.st.health;
        self.loading = Some((target, Instant::now()));
        self.st.health = Health::Loading;
        self.loads += 1;
        self.try_call(
            cx,
            {
                let path = path.clone();
                move |c| c.use_faster(&path, on)
            },
            {
                let path = path.clone();
                move |s, _, cx| {
                    match on {
                        true => s.originals.remove(&path),
                        false => s.originals.insert(path),
                    };
                    s.refresh(cx);
                    s.loads -= 1;
                    s.go_on(Ok(()), cx)
                }
            },
            move |s, e, cx| {
                // The original runs again, or nothing changed (a reply being written): either
                // way the person can try the faster version again from here.
                if on {
                    s.originals.insert(path.clone());
                    s.say_act(e, "Try again", Act::UseFaster(path));
                } else {
                    s.say(e);
                }
                s.loading = None;
                s.st.health = was;
                s.refresh(cx);
                // With the original, most likely; if it does not run either, the core says so.
                s.loads -= 1;
                s.go_on(Ok(()), cx)
            },
        );
    }

    /// Loads the model at `path`.
    pub fn load_model(&mut self, path: String, cx: &mut Context<Self>) {
        let name = self
            .models
            .iter()
            .find(|m| m.path == path)
            .map_or(logic::base_name(&path).to_owned(), |m| m.name.clone());
        if self.boot.is_none() {
            self.say(format!("Loading {name}"));
        }
        let was = self.st.health;
        self.loading = Some((path.clone(), Instant::now()));
        self.st.health = Health::Loading;
        self.loads += 1;
        // The ledger starts afresh at `Health::Loading`, once the old engine is gone: a refused
        // load leaves it running, with its changes and their Undo.
        self.try_call(
            cx,
            move |c| c.load_model(&path),
            |s, _, cx| {
                s.refresh(cx);
                s.loads -= 1;
                s.go_on(Ok(()), cx)
            },
            // A refusal (a reply being written) comes before any health event: without this the
            // window says "Loading a model" until the next load, behind the launch screen at launch.
            move |s, e, cx| {
                s.say(e.clone());
                (s.loading, s.boot) = (None, None);
                s.st.health = was;
                s.refresh(cx);
                s.loads -= 1;
                s.go_on(Err(e), cx)
            },
        );
    }

    /// Downloads `file` from `repo`, after reading its header so nothing Larch cannot run is
    /// downloaded; `anyway` skips the fit check.
    pub fn download(&mut self, repo: String, file: String, anyway: bool, cx: &mut Context<Self>) {
        let lib = self
            .prefs
            .download_to
            .clone()
            .filter(|l| self.st.libraries.contains(l));
        self.call(
            cx,
            move |c| {
                let info = c.hf_inspect(&repo, &file)?;
                if !info.supported {
                    return Ok(Err(format!(
                        "{}: {}, so it was not downloaded.",
                        logic::base_name(&file),
                        cannot_run(&info)
                    )));
                }
                let why = logic::too_big(logic::base_name(&file), &info.fit);
                if let Some(why) = why.filter(|_| !anyway) {
                    return Ok(Err(format!("{why}|{repo}|{file}")));
                }
                c.download_model(&repo, &file, lib.as_deref())
                    .map(|_| Ok(()))
            },
            // The row comes from the core's first progress event, sent before the download can
            // end: added here, it would come after a quick failure and stay "Connecting" for good.
            |s, r, _| {
                if let Err(e) = r {
                    match e.split('|').collect::<Vec<_>>()[..] {
                        [msg, repo, file] => s.say_act(
                            msg,
                            "Download anyway",
                            Act::DownloadAnyway(repo.into(), file.into()),
                        ),
                        _ => s.say(e),
                    }
                }
            },
        );
    }

    /// The GPU's memory, measured, when it is known.
    pub fn gpu_bytes(&self) -> Option<u64> {
        self.st
            .gpu_total_bytes
            .or(self.last.as_ref().and_then(|s| s.gpu_total_bytes))
    }

    /// The room a model has: what other programs left free on the GPU (the loader's figure), else
    /// its total. The total let a 7.5 GB model through on a card that had 7.2 GB free.
    pub fn gpu_room(&self) -> Option<u64> {
        self.st.gpu_free_bytes.or_else(|| self.gpu_bytes())
    }

    /// Searches Hugging Face for the search field's text.
    /// The installed MCP servers and their state; closes sign-in panels that ended.
    pub fn mcp_refresh(&mut self, cx: &mut Context<Self>) {
        self.call(
            cx,
            |c| Ok(c.mcp_servers()),
            |s, list, cx| {
                // Kept while the sign-in waits: one that failed left a panel whose paste had nowhere
                // to go, and hid Sign in.
                s.mcp
                    .signing
                    .retain(|id, _| list.iter().any(|x| &x.id == id && x.signing));
                s.mcp.servers = list;
                cx.notify();
            },
        );
    }

    /// Searches the MCP Registry; an empty search starts with the servers that need no sign-in.
    pub fn mcp_search(&mut self, more: bool, cx: &mut Context<Self>) {
        // The list is about to be replaced, or has this page on its way.
        if more && self.mcp.loading {
            return;
        }
        let typed = self.mcpq_in.read(cx).text.trim().to_owned();
        let (search, q, cursor) = self.mcp.ask(more, &typed);
        let query = q.clone();
        self.mcp.loading = true;
        self.mcp.searched = true;
        if self.mcp.servers.is_empty() {
            self.mcp_refresh(cx);
        }
        self.try_call(
            cx,
            move |c| c.mcp_search(&q, cursor.as_deref()),
            move |s, r, cx| {
                s.mcp_found(search, more, query, r);
                cx.notify();
            },
            move |s, e, cx| {
                if s.mcp.searches != search {
                    return;
                }
                s.mcp.loading = false;
                s.mcp.err = Some(e);
                if s.mcp.found.is_empty() {
                    s.mcp.found = crate::mcp::suggested();
                }
                cx.notify();
            },
        );
        cx.notify();
    }

    /// Takes the answer to search number `search` for `query`; none but the latest search's, which
    /// would replace a newer list and close the install form open in it.
    fn mcp_found(&mut self, search: u64, more: bool, query: String, r: McpSearch) {
        if self.mcp.searches != search {
            return;
        }
        self.mcp.loading = false;
        self.mcp.err = None;
        let cards: Vec<crate::mcp::Card> = r.servers.iter().map(crate::mcp::card).collect();
        if more {
            self.mcp.found.extend(cards);
        } else {
            self.mcp.found = if query.is_empty() {
                crate::mcp::suggested().into_iter().chain(cards).collect()
            } else {
                cards
            };
            self.mcp_close();
        }
        self.mcp.cursor = r.next_cursor;
        self.mcp.query = query;
    }

    /// Opens a result's install form: one field per value it asks for, secrets masked.
    pub fn mcp_open(&mut self, i: usize, cx: &mut Context<Self>) {
        let th = self.theme();
        let inputs = (self.mcp.found.get(i).and_then(|c| c.option()))
            .map(|o| o.inputs.clone())
            .unwrap_or_default();
        self.mcp.answers = inputs
            .into_iter()
            .map(|inp| {
                let ph = if inp.description.is_empty() {
                    inp.name.clone()
                } else {
                    inp.description.clone()
                };
                let f = cx.new(|cx| {
                    let mut t = TextInput::new(cx, &ph, false, 1, th);
                    t.secret = inp.secret;
                    t
                });
                f.update(cx, |t, cx| t.set_text(&inp.value, cx));
                (inp.name, f)
            })
            .collect();
        self.mcp.open = Some(i);
        self.mcp.trust = false;
    }

    pub fn mcp_close(&mut self) {
        self.mcp.open = None;
        self.mcp.answers.clear();
        self.mcp.trust = false;
    }

    /// The open form's answers, by input name.
    pub fn mcp_answers(&self, cx: &App) -> BTreeMap<String, String> {
        (self.mcp.answers.iter())
            .map(|(n, f)| (n.clone(), f.read(cx).text.clone()))
            .collect()
    }

    fn mcp_taken(&self) -> Vec<String> {
        self.mcp.servers.iter().map(|s| s.id.clone()).collect()
    }

    /// Installs the open result, once the user ticked "I trust this server".
    pub fn mcp_install(&mut self, cx: &mut Context<Self>) {
        let Some(card) = self.mcp.open.and_then(|i| self.mcp.found.get(i)).cloned() else {
            return;
        };
        let Some(option) = card.option().cloned() else {
            return;
        };
        if !self.mcp.trust {
            return self.say("Tick “I trust this server” to install it.");
        }
        match crate::mcp::plan(&card, &option, &self.mcp_answers(cx), &self.mcp_taken()) {
            Err(e) => self.say(e.join(" ")),
            Ok(server) => {
                let name = server.name.clone();
                self.mcp_close();
                self.mcp_add(
                    server,
                    format!(
                        "{name} is installed and on. Its tools join new chats once it connects."
                    ),
                    cx,
                );
            }
        }
    }

    /// Adds the "add your own" server, once ticked as trusted.
    pub fn mcp_add_custom(&mut self, cx: &mut Context<Self>) {
        if !self.mcp.custom_trust {
            return self.say("Tick “I trust this server” to add it.");
        }
        let (name, target) = (
            self.mcp_name_in.read(cx).text.clone(),
            self.mcp_target_in.read(cx).text.clone(),
        );
        match crate::mcp::custom(&name, &target, &self.mcp_taken()) {
            Err(e) => self.say(e.join(" ")),
            Ok(server) => {
                self.mcp_name_in.update(cx, |i, cx| i.set_text("", cx));
                self.mcp_target_in.update(cx, |i, cx| i.set_text("", cx));
                self.mcp.custom_trust = false;
                let name = server.name.clone();
                self.mcp_add(server, format!("{name} is added and on."), cx);
            }
        }
    }

    /// "Connect an app": looks preset `i` up in the MCP Registry, installs it as its card would
    /// (on, untrusted), then starts its sign-in, whose panel opens on the server's row. When the
    /// registry no longer offers it as a remote that needs only a sign-in, nothing is installed
    /// and a toast says why (`crate::mcp::preset_plan`).
    pub fn mcp_connect(&mut self, i: usize, cx: &mut Context<Self>) {
        let Some(&preset) = crate::mcp::PRESETS.get(i) else {
            return;
        };
        if !self.mcp.connecting.insert(preset.registry) {
            return;
        }
        let taken = self.mcp_taken();
        self.try_call(
            cx,
            move |c| {
                // Its full name finds it: the registry's search matches names.
                let found = c.mcp_search(preset.registry, None)?;
                let server = crate::mcp::preset_plan(&preset, &found.servers, &taken)?;
                let id = server.id.clone();
                c.mcp_add(server)?;
                Ok(id)
            },
            move |s, id, cx| {
                s.mcp.connecting.remove(preset.registry);
                s.mcp_refresh(cx);
                s.mcp_sign_in(id, cx);
            },
            move |s, e, cx| {
                s.mcp.connecting.remove(preset.registry);
                s.say(e);
                s.mcp_refresh(cx);
            },
        );
        cx.notify();
    }

    fn mcp_add(&mut self, server: McpServer, done: String, cx: &mut Context<Self>) {
        self.call(
            cx,
            move |c| c.mcp_add(server),
            move |s, (), cx| {
                s.say(done);
                s.mcp_refresh(cx);
            },
        );
    }

    /// Runs `f` on the core for server `id`, marked busy meanwhile, then refreshes.
    fn mcp_act(
        &mut self,
        id: String,
        cx: &mut Context<Self>,
        f: impl FnOnce(&larch_app::App, &str) -> Res<()> + Send + 'static,
    ) {
        self.mcp.busy.insert(id.clone());
        let (id2, id3) = (id.clone(), id.clone());
        self.try_call(
            cx,
            move |c| f(c, &id2),
            move |s, (), cx| {
                s.mcp.busy.remove(&id);
                s.mcp_refresh(cx);
            },
            // Its own flag only: another server still connecting keeps its "Connecting…".
            move |s, e, cx| {
                s.mcp.busy.remove(&id3);
                s.say(e);
                s.mcp_refresh(cx);
            },
        );
    }

    pub fn mcp_set_enabled(&mut self, id: String, on: bool, cx: &mut Context<Self>) {
        self.mcp_act(id, cx, move |c, id| c.mcp_set_enabled(id, on));
    }

    pub fn mcp_set_trusted(&mut self, id: String, on: bool, cx: &mut Context<Self>) {
        self.mcp_act(id, cx, move |c, id| c.mcp_set_trusted(id, on));
    }

    pub fn mcp_remove(&mut self, id: String, cx: &mut Context<Self>) {
        self.mcp.tested.remove(&id);
        self.mcp.signing.remove(&id);
        // A server installed again under this id asks for trust afresh.
        if self.mcp.trusting.as_ref() == Some(&id) {
            self.mcp.trusting = None;
        }
        self.mcp_act(id, cx, |c, id| c.mcp_remove(id));
    }

    /// "Show tools": connects if needed and lists the tools; pressed again, hides them.
    pub fn mcp_test(&mut self, id: String, cx: &mut Context<Self>) {
        if self.mcp.tested.remove(&id).is_some() {
            return;
        }
        self.mcp.busy.insert(id.clone());
        let (a, b) = (id.clone(), id.clone());
        self.try_call(
            cx,
            move |c| c.mcp_test(&a),
            move |s, tools, cx| {
                s.mcp.busy.remove(&b);
                s.mcp.tested.insert(b, Ok(tools));
                s.mcp_refresh(cx);
            },
            move |s, e, cx| {
                s.mcp.busy.remove(&id);
                s.mcp.tested.insert(id, Err(e));
                s.mcp_refresh(cx);
            },
        );
    }

    /// Starts a sign-in: the card first says which site it opens.
    pub fn mcp_sign_in(&mut self, id: String, cx: &mut Context<Self>) {
        self.mcp.busy.insert(id.clone());
        let (a, b) = (id.clone(), id.clone());
        self.try_call(
            cx,
            move |c| c.mcp_sign_in(&a),
            move |s, r, cx| {
                s.mcp.busy.remove(&b);
                s.mcp.signing.insert(b, (r, false));
                cx.notify();
            },
            move |s, e, cx| {
                s.mcp.busy.remove(&id);
                s.say(e);
                cx.notify();
            },
        );
    }

    /// Opens the sign-in page in the browser (best effort: the link stays on the card).
    pub fn mcp_open_sign(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some((r, opened)) = self.mcp.signing.get_mut(id) else {
            return;
        };
        *opened = true;
        if logic::web_url(&r.url).is_some() {
            cx.open_url(&r.url);
        }
        let host = r.host.clone();
        self.say(format!("Finish signing in at {host} in your browser."));
    }

    /// Finishes a waiting sign-in with the address the browser ended on.
    pub fn mcp_finish_sign(&mut self, id: String, cx: &mut Context<Self>) {
        let url = self.mcp_paste_in.read(cx).text.trim().to_owned();
        self.mcp_paste_in.update(cx, |i, cx| i.set_text("", cx));
        self.call(
            cx,
            move |c| c.mcp_sign_in_finish(&id, &url),
            |s, (), _| s.say("Finishing the sign-in…"),
        );
    }

    pub fn mcp_sign_out(&mut self, id: String, cx: &mut Context<Self>) {
        self.mcp.signing.remove(&id);
        self.mcp_act(id, cx, |c, id| c.mcp_sign_out(id));
    }

    /// Closes a sign-in panel; a sign-in the server already had stays.
    pub fn mcp_cancel_sign_in(&mut self, id: String, cx: &mut Context<Self>) {
        self.mcp.signing.remove(&id);
        self.mcp_act(id, cx, |c, id| c.mcp_cancel_sign_in(id));
    }

    /// Forgets what Discover heard from the Hub, after the Hub or token changed: its results,
    /// file lists and headers, and the answers still on their way. The next visit searches again.
    pub fn hf_forget(&mut self) {
        let hf = &mut self.hf;
        hf.hub += 1;
        hf.searches += 1;
        hf.loading = false;
        hf.searched = false;
        hf.results.clear();
        hf.files.clear();
        hf.info.clear();
        hf.bad.clear();
        hf.queue.clear();
        hf.open = None;
    }

    pub fn hf_search(&mut self, cx: &mut Context<Self>) {
        let q = self.search.read(cx).text.trim().to_owned();
        let sort = ["downloads", "likes", "lastModified"][self.hf.sort];
        self.hf.loading = true;
        self.hf.searches += 1;
        let search = self.hf.searches;
        self.try_call(
            cx,
            move |c| c.hf_search(&q, sort, 24),
            move |s, r, cx| {
                if s.hf.searches != search {
                    return;
                }
                s.hf.loading = false;
                s.hf.searched = true;
                // A listing that failed is asked for again: kept, it hid the repo's files all
                // session.
                s.hf.files.retain(|_, f| f.is_ok());
                let repos: Vec<String> = r
                    .iter()
                    .map(|m| m.repo.clone())
                    .filter(|r| !s.hf.files.contains_key(r))
                    .collect();
                // The last search's headers are no longer on screen.
                s.hf.queue.clear();
                s.hf.results = r;
                for repo in repos {
                    s.hf_files(repo, cx);
                }
            },
            // Offline, "Searching Hugging Face…" stayed up until a later search worked.
            move |s, e, cx| {
                if s.hf.searches != search {
                    return;
                }
                s.hf.loading = false;
                s.say(e);
                cx.notify();
            },
        );
        cx.notify();
    }

    /// Lists `repo`'s files, then reads the header of the one its row offers. The list lands first
    /// (one small request), so a row has its file and size while its header (a few MB) comes.
    pub fn hf_files(&mut self, repo: String, cx: &mut Context<Self>) {
        let Some(core) = self.core.clone() else {
            return;
        };
        let hub = self.hf.hub;
        let task = cx.background_spawn(async move {
            let files = core.hf_files(&repo);
            (repo, files)
        });
        cx.spawn(async move |this, cx| {
            let (repo, files) = task.await;
            this.update(cx, |s, cx| {
                if s.hf.hub != hub {
                    return;
                }
                let file = files
                    .as_ref()
                    .ok()
                    .and_then(|f| pick_file(f, s.gpu_room()))
                    .map(|f| f.file.clone());
                s.hf.files.insert(repo.clone(), files);
                if let Some(file) = file {
                    s.hf.queue.push_back((repo, file));
                    s.read_headers(cx);
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Reads queued headers, a few at a time: each is a few MB, and every call the app makes waits
    /// for a free background thread, so 24 at once stalled the next search and slowed a download.
    /// Rows meanwhile go by what the search and file list say.
    fn read_headers(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.core.clone() else {
            return;
        };
        // ponytail: 4 readers, 1 while a download runs; measure before raising.
        let most = if self.dls.is_empty() { 4 } else { 1 };
        while self.hf.reading < most {
            let Some(key) = self.hf.queue.pop_front() else {
                return;
            };
            let shown = self.hf.results.iter().any(|m| m.repo == key.0);
            if !shown || self.hf.info.contains_key(&key) || self.hf.bad.contains_key(&key) {
                continue;
            }
            self.hf.reading += 1;
            let core = core.clone();
            let hub = self.hf.hub;
            let task = cx.background_spawn(async move {
                let info = core.hf_inspect(&key.0, &key.1);
                (key, info)
            });
            cx.spawn(async move |this, cx| {
                let (key, info) = task.await;
                this.update(cx, |s, cx| {
                    s.hf.reading -= 1;
                    if s.hf.hub == hub {
                        match info {
                            Ok(i) => s.hf.info.insert(key, i).map(drop),
                            Err(e) => s.hf.bad.insert(key, e).map(drop),
                        };
                    }
                    s.read_headers(cx);
                    cx.notify();
                })
                .ok();
            })
            .detach();
        }
    }

    fn mood(&mut self, window: &Window, cx: &App) -> Mood {
        let m = if self.failed.is_some() {
            Mood::Err
        } else if self.st.health == Health::Loading {
            Mood::Load
        } else if self.needs().next().is_some() {
            Mood::Need
        } else if let Some(t) = self
            .open
            .as_ref()
            .and_then(|id| self.threads.get(id))
            .filter(|t| t.live)
        {
            t.mood()
        } else if !self.tasks.needs_you().is_empty() {
            // After a reply being written, whose state would not show while a task waits for days.
            Mood::Need
        } else if self.sun.mood == Mood::Done
            && self.sun.since.elapsed() < Duration::from_millis(1150)
        {
            Mood::Done
        } else if !self.composer.read(cx).text.is_empty()
            && self.composer.focus_handle(cx).is_focused(window)
        {
            Mood::Listen
        } else if self.st.model.is_none() && self.core.is_some() {
            Mood::Rest
        } else {
            Mood::Ready
        };
        self.sun.set(m);
        m
    }

    /// The engine's state when no chat can be answered now: loading a model, or without one.
    fn idle_mood(&self) -> Option<Mood> {
        if self.st.health == Health::Loading {
            Some(Mood::Load)
        } else if self.st.model.is_none() && self.core.is_some() {
            Some(Mood::Rest)
        } else {
            None
        }
    }

    /// Every chat waiting on the user, newest first.
    pub fn needs(&self) -> impl Iterator<Item = (&String, &Thread)> {
        let mut v: Vec<_> = self
            .threads
            .iter()
            .filter(|(_, t)| t.ask.is_some())
            .collect();
        v.sort_by_key(|(_, t)| std::cmp::Reverse(t.updated));
        v.into_iter()
    }

    /// How many things need the user: chats and tasks.
    pub fn need_count(&self) -> usize {
        self.needs().count() + self.tasks.needs_you().len()
    }

    /// Everything waiting on the user, chats first, for Home's card and the popover.
    fn need_list(&self) -> Vec<Need> {
        let chats = self.needs().filter_map(|(id, t)| {
            let (q, from) = t.ask_line()?;
            Some(Need {
                id: id.clone(),
                task: false,
                q,
                from,
                code: matches!(t.ask, Some(Ask::Code { .. })),
                quick: t.quick_answer(),
            })
        });
        let tasks = self.tasks.needs_you().into_iter().map(|r| Need {
            id: r.id.clone(),
            task: true,
            q: logic::clip(&r.goal, 140),
            from: format!("Task · {}", r.headline().to_lowercase()),
            code: false,
            quick: false,
        });
        chats.chain(tasks).collect()
    }

    /// Opens the chat or the task `id`, which waits on the user.
    fn open_need(&mut self, id: String, task: bool, cx: &mut Context<Self>) {
        if !task {
            return self.open_chat(id, cx);
        }
        self.go(Page::Tasks, cx);
        self.tasks.tab = crate::tasks_model::Tab::Now;
        self.tasks.selected = Some(id);
        self.tasks.step = None;
        self.tasks.composing = false;
    }

    /// The assistant's status line: its state and, while it writes, the speed.
    pub fn status_line(&self, m: Mood) -> String {
        match m {
            Mood::Need => format!("Needs you · {}", self.need_count()),
            Mood::Write => match &self.last {
                Some(s) if s.tok_s > 0. => format!("Writing · {:.0} tok/s", s.tok_s),
                _ => "Writing".into(),
            },
            Mood::Err => "Problem".into(),
            Mood::Load => "Loading a model".into(),
            Mood::Rest if self.st.model.is_none() => "No model loaded".into(),
            m => m.label().into(),
        }
    }

    /// Where the model stands, from the engine's health: a switch keeps the old model's name in
    /// `st.model` until the new one is up, so a name alone does not mean ready.
    fn model_state(&self) -> ModelState {
        ModelState::of(
            self.st.health,
            self.failed.is_some(),
            self.st.model.is_some(),
        )
    }

    /// The running model's name.
    pub fn model_name(&self) -> Option<String> {
        Some(self.listed_name(self.st.model.as_ref()?))
    }

    /// Keeps papers for the next message, which attaches them before it goes; `tell`, in an open
    /// chat, says so, as nothing else shows they wait.
    fn attach_next(&mut self, paths: Vec<String>, tell: bool) {
        for p in paths {
            if !self.attach_later.contains(&p) {
                self.attach_later.push(p);
            }
        }
        if tell {
            self.say("Attaches with your next message");
        }
    }

    /// Takes `path` off what is attached: the open chat's own (`saved`) comes off its saved list,
    /// one waiting for the next message just stops waiting.
    fn unattach(&mut self, path: String, saved: bool, cx: &mut Context<Self>) {
        let Some(id) = self.open.clone().filter(|_| saved) else {
            self.attach_later.retain(|p| *p != path);
            return;
        };
        self.call(
            cx,
            move |c| Ok((c.detach(&id, &path)?, id)),
            |s, (files, id), _| {
                if let Some(t) = s.threads.get_mut(&id) {
                    t.files = files;
                }
            },
        );
    }

    /// Runs the system picker (with picker.rs's Linux stand-ins) and hands `then` its paths, or
    /// `None` when no picker could open, which `say`s why first. A cancel calls nothing.
    pub fn pick(
        &mut self,
        o: PathPromptOptions,
        then: impl FnOnce(&mut Ecl, Option<Vec<PathBuf>>, &mut Context<Ecl>) + 'static,
        cx: &mut Context<Self>,
    ) {
        picker::pick(cx, o, then);
    }

    /// Opens the picker for attachments: files, or folders when `folder`.
    fn pick_attach(&mut self, folder: bool, cx: &mut Context<Self>) {
        // One picker cannot take both on Windows (FOS_PICKFOLDERS) or in the Linux portal:
        // allowing folders allows nothing else. So Attach asks which, the same on every OS.
        let o = PathPromptOptions {
            files: !folder,
            directories: folder,
            multiple: true,
            prompt: Some("Attach".into()),
        };
        self.pick(
            o,
            |s, paths, cx| {
                let Some(paths) = paths else { return };
                // Images join the next message; the rest, papers too, attach to the chat.
                let (pictures, other) = logic::attach_split(paths);
                s.add_image_files(pictures, cx);
                let open = s.open.clone();
                let live = (open.as_ref().and_then(|id| s.threads.get(id))).is_some_and(|t| t.live);
                match open {
                    _ if other.is_empty() => {}
                    Some(id) if !logic::attach_waits(live, None) => s.attach_files(id, other, cx),
                    open => s.attach_next(other, open.is_some()),
                }
            },
            cx,
        );
    }

    /// Attaches `paths` to chat `id`. One that cannot be attached is said, and the others show all
    /// the same: whatever the chat's agent may read has a chip to take it off.
    pub fn attach_files(&mut self, id: String, paths: Vec<String>, cx: &mut Context<Self>) {
        self.call(
            cx,
            move |c| {
                let (mut last, mut later, mut failed) = (None, Vec::new(), None);
                for p in paths {
                    match c.attach(&id, &p) {
                        Ok(a) => last = Some(a),
                        Err(e) if logic::attach_waits(false, Some(&e)) => later.push(p),
                        Err(e) => failed = failed.or(Some(e)),
                    }
                }
                Ok((id, last, later, failed))
            },
            |s, (id, last, later, failed), _| {
                if let (Some(t), Some(a)) = (s.threads.get_mut(&id), last) {
                    t.files = a.attached;
                    s.say(a.line);
                }
                if !later.is_empty() {
                    s.attach_next(later, true);
                }
                if let Some(e) = failed {
                    s.say(e);
                }
            },
        );
    }

    /// The Code chip. On, it goes off and lets its folder go. Off, it goes on with the folder the
    /// chat already works in, or with the one the "Work here" picker gives; a cancelled pick
    /// leaves it off, and a picker that cannot open turns it on with no folder (a code answer).
    fn code_chip(&mut self, cx: &mut Context<Self>) {
        let folder = match self.open.as_ref().and_then(|id| self.threads.get_mut(id)) {
            Some(t) => &mut t.repo,
            None => &mut self.repo_later,
        };
        if self.chip == Some("Code") {
            self.chip = None;
            *folder = None;
            return;
        }
        if folder.is_some() {
            self.chip = Some("Code");
            return;
        }
        let o = PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Work here".into()),
        };
        self.pick(
            o,
            |s, p, _| {
                let dir = match p.map(|mut p| p.pop()) {
                    Some(None) => return,
                    Some(dir) => dir,
                    None => None,
                };
                match s.open.as_ref().and_then(|id| s.threads.get_mut(id)) {
                    Some(t) => t.repo = dir,
                    None => s.repo_later = dir,
                }
                s.chip = Some("Code");
            },
            cx,
        );
    }
}

/// One thing waiting on the user: a chat's question, or a task (`task`), by its id.
#[derive(Clone)]
struct Need {
    id: String,
    task: bool,
    q: String,
    /// The chat's title, or what the task waits in.
    from: String,
    code: bool,
    /// Home and the popover may answer it (`Thread::quick_answer`).
    quick: bool,
}

/// A place's waiting draft and its images.
#[derive(Default)]
struct Held {
    draft: Draft,
    images: Vec<Chip>,
}

/// A message on its way to the core (`App::agent_send`), with the files to attach before it.
struct Outgoing {
    text: String,
    attach: Vec<String>,
    repo: Option<PathBuf>,
    intent: Option<Intent>,
    refs: Vec<String>,
}

/// What one send took from the composer.
#[derive(Clone, Debug, Default, PartialEq)]
struct Draft {
    typed: String,
    chip: Option<&'static str>,
    attach: Vec<String>,
    repo: Option<PathBuf>,
    quotes: Vec<crate::files::Quote>,
}

impl Draft {
    /// The composer once refused draft `self` comes back to it as `now`: each part returns unless
    /// something new was put there since, and none does under newly typed text. The parts of
    /// files always return, ahead of any picked since: they are chips one click removes, and a
    /// pick is not something to type again.
    fn back_into(self, now: Draft) -> Draft {
        let quotes = crate::files::merge_quotes(self.quotes, now.quotes);
        // A send the prompt refused never took the text, so the composer still holds it.
        if !now.typed.is_empty() && now.typed.trim() != self.typed {
            return Draft { quotes, ..now };
        }
        Draft {
            typed: self.typed,
            chip: now.chip.or(self.chip),
            attach: if now.attach.is_empty() {
                self.attach
            } else {
                now.attach
            },
            repo: now.repo.or(self.repo),
            quotes,
        }
    }
}

/// Why the engine cannot run a file: the tensor types it cannot load, else its architecture.
pub fn cannot_run(info: &RemoteModel) -> String {
    match (info.unloadable.is_empty(), info.arch.is_empty()) {
        (false, _) => format!(
            "Larch can't load {} tensors yet",
            info.unloadable.join(", ")
        ),
        (true, true) => "Larch can't run this file".to_owned(),
        (true, false) => format!("Larch can't run {} models yet", info.arch),
    }
}

/// How long the launch screen shows its full bar once the model is ready.
const BOOT_FULL: Duration = Duration::from_millis(350);

/// The file quants the row prefers, best-liked first.
const QUANTS: [&str; 10] = [
    "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q4_0", "Q5_K_S", "Q6_K", "Q8_0", "Q3_K_L", "Q3_K_M", "Q3_K_S",
];

/// A file quant, as its name spells it, made of tensor types the engine loads (gguf.rs's
/// GGML_TYPES): Q2_K, Q4_1, Q5_1, BF16 and the TQ and MXFP4 quants are not, nor the IQ quants but
/// IQ4_XS and IQ4_NL files off a Mac (CUDA and the CPU have their kernels, Metal none; an IQ3_S file
/// mixes in IQ3_XXS). Judged by name so the Hub filter and the picker answer before a header
/// arrives; the header then has the last word.
pub fn loads(quant: &str) -> bool {
    let iq: &[&str] = if cfg!(target_os = "macos") {
        &[]
    } else {
        &["IQ4_XS", "IQ4_NL"]
    };
    [
        "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q4_0", "Q5_0", "F16", "F32",
    ]
    .iter()
    .chain(iq)
    .any(|p| quant.starts_with(p))
}

/// The listed model whose file is `path`, or whose faster version is: that version is not listed,
/// and its original's card stands for it.
pub fn listing<'a>(models: &'a [ModelEntry], path: &str) -> Option<&'a ModelEntry> {
    let copy = |m: &ModelEntry| m.faster.as_ref().and_then(|f| f.copy.as_deref()) == Some(path);
    models.iter().find(|m| m.path == path || copy(m))
}

/// A finished download loads at once only while the engine is confirmed empty: no model, none
/// loading, and no Ready whose model the refresh after it has yet to name (a load then would
/// unload the model that just became ready).
pub fn loads_download(health: Health, model: Option<&str>, loading: bool) -> bool {
    health == Health::Empty && model.is_none() && !loading
}

/// The model Larch loads without being asked which (path, name, expected ms): the last one loaded,
/// while it is still in a library and runs. With none, the one model in Larch's own libraries that
/// runs and is not too big: the installer's download, which nothing else would load. One that other
/// programs leave no room for now is tried, and the refusal says to close them. Which of several to
/// load, or one another app keeps, is the user's pick. The expected time is its last load's, else
/// about 1 GB/s from disk plus the engine's start.
pub fn relaunch(prefs: &Prefs, models: &[ModelEntry]) -> Option<(String, String, f64)> {
    let last = (prefs.last_model.as_ref())
        .and_then(|l| Some((l, listing(models, l).filter(|m| m.supported)?)));
    let (path, m) = last.or_else(|| {
        let mut own = models.iter().filter(|m| {
            let big = matches!(m.fit, Fit::TooBig { short, .. } if short != Short::GpuNow);
            m.source == "Larch" && m.supported && !big
        });
        let m = own.next().filter(|_| own.next().is_none())?;
        Some((&m.path, m))
    })?;
    let expect = prefs
        .load_ms
        .get(path)
        .map_or(m.size_bytes as f64 / 1e6 + 3000., |&ms| ms as f64);
    Some((path.clone(), m.name.clone(), expect))
}

/// The file a repo's row offers: the best-liked quant that fits in `have` bytes, single files
/// before split sets, else the smallest. Only a repo with no file the engine `loads` offers another
/// quant: a Q2_K that fits is no use when the engine cannot load it. A helper ([`helper_in`]) comes
/// last.
pub fn pick_file(files: &[HfFile], have: Option<u64>) -> Option<&HfFile> {
    let at = |f: &HfFile| QUANTS.iter().position(|q| q.eq_ignore_ascii_case(&f.quant));
    let draft = helper_in(files);
    let rank = |f: &HfFile| {
        (if draft(f) { 1000 } else { 0 })
            + (if f.parts.len() > 1 { 100 } else { 0 })
            + at(f).unwrap_or(99)
    };
    let mut c: Vec<&HfFile> = files.iter().filter(offered_in(files)).collect();
    c.sort_by_key(|f| (rank(f), f.size_bytes));
    c.iter()
        .find(|f| !draft(f) && have.is_none_or(|h| f.size_bytes + logic::GIB as u64 <= h))
        .or_else(|| c.iter().min_by_key(|f| (draft(f), f.size_bytes)))
        .copied()
}

/// The files a repo's opened list shows: all but its helpers ([`helper_in`]). A 1.1 GB drafter stood
/// there as if it were a small quant of the model, and it answers nothing on its own.
pub fn quants(files: &[HfFile]) -> impl Iterator<Item = &HfFile> {
    let helper = helper_in(files);
    files.iter().filter(move |f| !helper(f))
}

/// Whether a repo of `files` offers a file: one the engine `loads`, or any when it loads none.
fn offered_in(files: &[HfFile]) -> impl Fn(&&HfFile) -> bool + Copy {
    let known = files.iter().any(|f| loads(&f.quant));
    move |f| !known || loads(&f.quant)
}

/// Whether a file of a repo of `files` is a speculative-decoding helper (an MTP layer or a small
/// drafter), never the model the repo is named for. When every offered file says "MTP", the word
/// names the model itself (an `…-MTP-GGUF` repo) and marks no helper, though "draft" and "dflash"
/// still do; when every offered file reads as a helper, none is one.
fn helper_in(files: &[HfFile]) -> impl Fn(&HfFile) -> bool + use<> {
    let offered = offered_in(files);
    // By name: "draft" or "dflash" anywhere, or "mtp" as a whole word of the path (an `MTP/` folder,
    // an `mtp-` file).
    let mtp = move |f: &HfFile| {
        (f.file.to_ascii_lowercase())
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| w == "mtp")
    };
    let all_mtp = files.iter().filter(offered).all(mtp);
    let helper = move |f: &HfFile| {
        let name = f.file.to_ascii_lowercase();
        name.contains("draft") || name.contains("dflash") || (!all_mtp && mtp(f))
    };
    let model = files.iter().filter(offered).any(|f| !helper(f));
    move |f| model && helper(f)
}

/// How a saved result starts when the user declined its call (larch-agent's `run`, in either
/// of its two wordings), in lower case.
const DECLINED: &str = "the user declined this call";

/// A saved chat as the window shows it; tool results fold into steps.
pub fn saved_items(msgs: &[Message]) -> Vec<Item> {
    let mut out: Vec<Item> = Vec::new();
    for m in msgs {
        // The loop's own messages (larch-agent's `context::MARK`), such as a retry's or the call
        // cap's, are neither the user's nor a step: the turn goes on.
        if matches!(m.role, Role::User | Role::Tool) && m.content.starts_with("[agent]") {
            continue;
        }
        match m.role {
            Role::System => {}
            Role::User => {
                let (text, files) = logic::paper_message(&m.content).unwrap_or_else(|| {
                    let typed = logic::task_message(&m.content);
                    (typed.unwrap_or_else(|| m.content.clone()), Vec::new())
                });
                let images = m.images.iter().cloned().map(Pic::Saved).collect();
                out.push(Item::User {
                    text,
                    files,
                    images,
                });
            }
            Role::Tool => {
                let line = logic::saved_step(&m.content);
                // A write keeps its file, so a saved chat offers it as the live one did.
                // Only a result of write_file itself: another tool can return the same words.
                let wrote = (m.tool.as_deref() == Some("write_file"))
                    .then(|| crate::files::saved_write(&m.content))
                    .flatten();
                // With its call kept, the step reads as the live one did: "Read notes.md" and
                // the count beside it. Without, the result's own line is all there is.
                let called = (m.tool.as_deref().zip(m.tool_args.as_ref()))
                    .map(|(name, args)| (name, logic::describe(name, args)));
                // What came of the call, as far as its saved result says: declined and a failed
                // search are told by their words. Success is claimed only where the result
                // shows it (write_file's own line, or more than the one line an error is);
                // a result that settles nothing keeps its own line and no "Wrote" or "Read".
                use larch_agent::skills::web_answer::{FETCH_FAILED, SEARCH_FAILED};
                let declined = m.content.to_lowercase().starts_with(DECLINED);
                let failed = [SEARCH_FAILED, FETCH_FAILED]
                    .iter()
                    .any(|f| m.content.starts_with(f));
                let worked = match m.tool.as_deref() {
                    Some("write_file") => wrote.is_some(),
                    _ => m.content.trim_end().contains('\n'),
                };
                let (st, now, done, sum) = match called {
                    _ if declined => {
                        let said = called.map_or(line.clone(), |(_, (now, _))| now);
                        (StepState::No, said.clone(), said, "you said not now".into())
                    }
                    // Why it failed, not how many lines the reason took.
                    Some((_, (now, _))) if failed => {
                        let why = m.content.lines().next().unwrap_or_default();
                        (StepState::Fail, now.clone(), now, logic::clip(why, 80))
                    }
                    Some((name, (now, done))) if worked => {
                        (StepState::Ok, now, done, logic::tidy_sum(name, &line))
                    }
                    _ => (StepState::Ok, line.clone(), line, String::new()),
                };
                let step = Step {
                    name: if wrote.is_some() {
                        "write_file"
                    } else {
                        "tool"
                    }
                    .into(),
                    args: wrote.map_or(Value::Null, |p| serde_json::json!({ "path": p })),
                    now,
                    done,
                    sum,
                    st,
                    count: 1,
                };
                match out.last_mut() {
                    Some(Item::Steps(s)) => s.push(step),
                    _ => out.push(Item::Steps(vec![step])),
                }
            }
            Role::Assistant => {
                let text = logic::reply_words(&m.content);
                if !text.is_empty() || m.truncated {
                    out.push(Item::Text {
                        text,
                        cut: m.truncated,
                    });
                }
            }
        }
    }
    out
}

fn notify(title: &str, body: &str) {
    // The text goes in the environment or as one argument, never through a shell.
    let r = if cfg!(target_os = "macos") {
        std::process::Command::new("osascript")
            .args(["-e", "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv)\nend run", title, body])
            .spawn()
    } else if cfg!(windows) {
        no_window(&mut std::process::Command::new("powershell"))
            .args(["-NoProfile", "-Command", "$t=[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime]::GetTemplateContent(1);$x=$t.GetElementsByTagName('text');$x.Item(0).AppendChild($t.CreateTextNode($env:ECL_T))|Out-Null;$x.Item(1).AppendChild($t.CreateTextNode($env:ECL_B))|Out-Null;[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('Larch').Show([Windows.UI.Notifications.ToastNotification]::new($t))"])
            .env("ECL_T", title)
            .env("ECL_B", body)
            .spawn()
    } else {
        std::process::Command::new("notify-send")
            .args(["-a", "Larch", title, body])
            .spawn()
    };
    if let Err(e) = r {
        eprintln!("cannot show a notification: {e}");
    }
}

fn chime() {
    let r = if cfg!(target_os = "macos") {
        std::process::Command::new("afplay")
            .arg("/System/Library/Sounds/Glass.aiff")
            .spawn()
    } else if cfg!(windows) {
        no_window(&mut std::process::Command::new("powershell"))
            .args([
                "-NoProfile",
                "-Command",
                "[System.Media.SystemSounds]::Asterisk.Play()",
            ])
            .spawn()
    } else {
        std::process::Command::new("canberra-gtk-play")
            .args(["-i", "message-new-instant"])
            .spawn()
    };
    if let Err(e) = r {
        eprintln!("cannot play the chime: {e}");
    }
}

/// `el` with the mouse selecting the text it registered (`Selection`): a press on text takes the
/// keys from the composer, so Ctrl+C copies the selection. One per place, never nested.
pub fn selects<E: InteractiveElement>(el: E, cx: &mut Context<Ecl>) -> E {
    el.on_mouse_down(
        MouseButton::Left,
        cx.listener(|s, e: &MouseDownEvent, w, cx| {
            if s.sel.down(e.position, e.click_count, e.modifiers.shift) {
                w.focus(&s.focus);
            }
            cx.notify();
        }),
    )
    .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
        if s.sel.dragging && e.pressed_button == Some(MouseButton::Left) {
            s.sel.drag(e.position);
            cx.notify();
        }
    }))
    .on_mouse_up(
        MouseButton::Left,
        cx.listener(|s, _: &MouseUpEvent, _, _| s.sel.dragging = false),
    )
    .on_mouse_up_out(
        MouseButton::Left,
        cx.listener(|s, _: &MouseUpEvent, _, _| s.sel.dragging = false),
    )
}

/// A Ghost `button` on the dark card (`theme::NOTE`): no fill, the card's ink and a faint outline.
pub fn on_note(b: Stateful<Div>) -> Stateful<Div> {
    let ink = gpui::rgb(NOTE_INK);
    b.bg(gpui::transparent_black())
        .text_color(ink)
        .border_color(fade(ink, 0.3))
}

/// Reply Markdown, thread item `item`: paragraphs, nested lists, headings, quotes, rules, tables,
/// links, code with a Copy button and LaTeX math (`math.rs`), all
/// selectable.
pub fn markdown(th: &Theme, sel: &Selection, item: usize, text: &str) -> Div {
    let th = *th;
    let id = format!("m{item}");
    let bg = fade(th.accent, 0.25);
    div().flex().flex_col().gap(u(10.)).children(
        logic::md_blocks(text)
            .into_iter()
            .enumerate()
            .map(move |(i, b)| -> AnyElement {
                match b {
                    Block::Heading(l, t) => {
                        // Drawn bold and plain: its inline marks go ("## 1. **Shop**" showed its
                        // asterisks), as the inline reader takes them, so `__init__` stays. The
                        // block keeps the raw title, which the outline matches.
                        let t: String = logic::spans(&t).into_iter().map(|(s, _)| s).collect();
                        let runs = select::plain(&t, serif_font(), th.ink.into());
                        serif_box(if l <= 2 { 26. } else { 21. })
                            .mt(u(4.))
                            .child(sel.text((item, i, 0), t, runs, bg))
                            .into_any_element()
                    }
                    Block::Para(lines) => div()
                        .text_size(u(15.))
                        .line_height(u(24.))
                        .flex()
                        .flex_col()
                        .children(
                            (lines.iter().enumerate())
                                .map(|(n, l)| line(&th, sel, (item, i, n), l, bg)),
                        )
                        .into_any_element(),
                    Block::List(items) => {
                        // As wide as the longest number: "10." in an 18 px column wrapped its dot
                        // onto a line of its own.
                        let digits = (items.iter())
                            .filter_map(|l| l.mark.as_ref().map(|m| m.len()))
                            .max();
                        let mark = digits.map_or(18., |d| 1.5 + 8.5 * d as f32);
                        div()
                            .flex()
                            .flex_col()
                            .gap(u(4.))
                            .text_size(u(15.))
                            .line_height(u(24.))
                            .children(items.iter().enumerate().map(|(n, li)| {
                                let bullet = ["•", "◦", "▪"][li.depth % 3];
                                let key = (item, i, n);
                                let words = line(&th, sel, key, &li.text, bg).flex_1().min_w_0();
                                let number = li.mark.as_deref().unwrap_or("-");
                                sel.leads(key, format!("\n{}{number} ", "   ".repeat(li.depth)));
                                div()
                                    .flex()
                                    .gap(u(8.))
                                    .pl(u(22. * li.depth as f32))
                                    .child(
                                        div()
                                            .flex_none()
                                            .w(u(if li.mark.is_some() { mark } else { 18. }))
                                            .text_color(th.ink3)
                                            .child(li.mark.clone().unwrap_or(bullet.into())),
                                    )
                                    .child(words)
                            }))
                            .into_any_element()
                    }
                    Block::Quote(lines) => div()
                        .border_l_2()
                        .border_color(th.line)
                        .pl(u(14.))
                        .text_size(u(15.))
                        .line_height(u(24.))
                        .flex()
                        .flex_col()
                        .children(
                            (lines.iter().enumerate())
                                .map(|(n, l)| line(&th, sel, (item, i, n), l, bg)),
                        )
                        .into_any_element(),
                    Block::Rule => div().my(u(6.)).h(px(1.)).bg(th.line).into_any_element(),
                    Block::Table { head, align, rows } => {
                        let cols = head.len().max(rows.iter().map(Vec::len).max().unwrap_or(0));
                        // Each column as wide as its longest cell asks, within reason.
                        let weight: Vec<f32> = (0..cols)
                            .map(|c| {
                                let len = (std::iter::once(&head).chain(&rows))
                                    .filter_map(|r| r.get(c))
                                    .map(|t| t.chars().count())
                                    .max()
                                    .unwrap_or(0);
                                len.clamp(4, 40) as f32
                            })
                            .collect();
                        let row = |r: usize, cells: &[String], top: bool| {
                            div()
                                .flex()
                                .when(r > 0, |d| d.border_t_1().border_color(th.line))
                                .when(top, |d| d.bg(th.sunk).font_weight(FontWeight::SEMIBOLD))
                                .children((0..cols).map(|c| {
                                    let mut cell =
                                        div().flex_basis(px(0.)).min_w_0().px(u(10.)).py(u(6.));
                                    cell.style().flex_grow = Some(weight[c]);
                                    let text = cells.get(c).map_or("", String::as_str);
                                    // A centred or right-aligned cell keeps its math as text:
                                    // gpui places a line's characters from the cell's left
                                    // edge whatever its alignment, so a formula drawn there
                                    // would land on the words, not on the room held for it.
                                    let left = !matches!(
                                        align.get(c),
                                        Some(logic::Align::Right | logic::Align::Center)
                                    );
                                    let (t, mut runs, links, maths) = rich(&th, text, left);
                                    if top {
                                        (runs.iter_mut())
                                            .for_each(|run| run.font.weight = FontWeight::SEMIBOLD);
                                    }
                                    let key = (item, i, r * cols + c);
                                    let el = sel.linked(key, t, runs, bg, links);
                                    let el = with_math(el, sel, key, maths);
                                    sel.leads(key, if c == 0 { "\n" } else { "\t" }.into());
                                    match align.get(c) {
                                        Some(logic::Align::Right) => cell.text_right(),
                                        Some(logic::Align::Center) => cell.text_center(),
                                        _ => cell,
                                    }
                                    .child(el)
                                }))
                        };
                        div()
                            .rounded(u(8.))
                            .border_1()
                            .border_color(th.line)
                            .overflow_hidden()
                            .text_size(u(14.))
                            .line_height(u(21.))
                            .flex()
                            .flex_col()
                            .child(row(0, &head, true))
                            .children(
                                rows.iter()
                                    .enumerate()
                                    .map(|(r, cells)| row(r + 1, cells, false)),
                            )
                            .into_any_element()
                    }
                    Block::Math(tex) => match math::display(&tex, th.ink.into(), 17.) {
                        Some(f) => div()
                            .id(gpui::ElementId::Name(format!("{id}-math-{i}").into()))
                            .overflow_x_scroll()
                            .flex()
                            .child(
                                img(f.image)
                                    .flex_none()
                                    .mx_auto()
                                    .w(u(f.width))
                                    .h(u(f.height)),
                            )
                            .into_any_element(),
                        // Still streaming, or something RaTeX does not know: the source.
                        None => div()
                            .text_size(u(13.))
                            .line_height(u(20.))
                            .text_color(th.ink2)
                            .child({
                                let mono = font("JetBrains Mono");
                                let runs = select::plain(&tex, mono, th.ink2.into());
                                sel.text((item, i, 0), tex, runs, bg)
                            })
                            .into_any_element(),
                    },
                    Block::Code { lang, body } => {
                        let copy = body.clone();
                        div()
                            .rounded(u(10.))
                            .bg(th.code_bg)
                            .text_color(th.code_ink)
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .px(u(14.))
                                    .pt(u(8.))
                                    .text_size(u(11.5))
                                    .text_color(fade(th.code_ink, 0.6))
                                    .child(if lang.is_empty() {
                                        "code".to_owned()
                                    } else {
                                        lang
                                    })
                                    .child(
                                        div()
                                            .id(gpui::ElementId::Name(
                                                format!("{id}-copy-{i}").into(),
                                            ))
                                            .cursor_pointer()
                                            .flex()
                                            .gap(u(4.))
                                            .items_center()
                                            .child(icon("copy", 12., fade(th.code_ink, 0.6)))
                                            .child("Copy")
                                            .on_click(move |_, _, cx| {
                                                cx.write_to_clipboard(ClipboardItem::new_string(
                                                    copy.clone(),
                                                ))
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .px(u(14.))
                                    .py(u(10.))
                                    .text_size(u(12.5))
                                    .line_height(u(19.))
                                    .child({
                                        let t = body.trim_end_matches('\n').to_owned();
                                        let mono = font("JetBrains Mono");
                                        let runs = select::plain(&t, mono, th.code_ink.into());
                                        sel.text((item, i, 0), t, runs, bg)
                                    }),
                            )
                            .into_any_element()
                    }
                }
            }),
    )
}

/// The runs of a cited page's text: the quote's bytes `hit` on the accent, the rest as it is.
fn page_runs(th: &Theme, page: &str, hit: Option<std::ops::Range<usize>>) -> Vec<TextRun> {
    let hit = hit.filter(|h| page.is_char_boundary(h.start) && page.is_char_boundary(h.end));
    let (from, to) = hit.map_or((0, 0), |h| (h.start, h.end));
    [(0, from, false), (from, to, true), (to, page.len(), false)]
        .into_iter()
        .filter(|(a, z, _)| z > a)
        .map(|(a, z, on)| TextRun {
            len: z - a,
            font: font("Figtree"),
            color: th.ink.into(),
            background_color: on.then(|| fade(th.accent, 0.3)),
            underline: None,
            strikethrough: None,
        })
        .collect()
}

/// A line of reply text, selectable, its links opening on a click.
fn line(th: &Theme, sel: &Selection, key: select::Key, src: &str, bg: Hsla) -> Div {
    let (t, runs, links, maths) = rich(th, src, true);
    let el = sel.linked(key, t, runs, bg, links);
    with_math(el, sel, key, maths)
}

/// An inline formula drawn over its place in a line: the bytes of the line's text that hold its
/// room (`HOLD`s, laid out unseen) and what a copy takes for them (its Unicode form).
pub struct InlineMath {
    at: std::ops::Range<usize>,
    formula: math::Formula,
    copied: String,
}

/// The character that holds a drawn formula's room in its line. gpui wraps a line before any
/// character but a word's, and this is one: the room is never split over two rows.
const HOLD: char = '.';
/// A drawn formula's em over its line's text size, KaTeX's own: its letters then match the
/// words' in height.
const MATH_EM: f32 = 1.15;
/// The tallest and widest formula drawn in a line, in ems of the line's text: 2.2 is a little
/// over a row (24 px rows of 15 px text), still clear of the letters in the rows beside it.
/// Past either its Unicode form shows instead.
const MATH_MAX: (f32, f32) = (20., 2.2);

thread_local! {
    /// `HOLD`'s advance in Figtree, in ems: a guess until a line with math is first painted,
    /// which measures it and draws the window again.
    static HOLD_EM: std::cell::Cell<f32> = const { std::cell::Cell::new(0.25) };
}

/// `el`, the line registered at `key`, with `maths` drawn over their places.
fn with_math(el: Div, sel: &Selection, key: select::Key, maths: Vec<InlineMath>) -> Div {
    let Some(layout) = sel.layout(key).filter(|_| !maths.is_empty()) else {
        return el;
    };
    sel.stands_for(
        key,
        (maths.iter().map(|m| (m.at.clone(), m.copied.clone()))).collect(),
    );
    let over = gpui::canvas(
        // The line is an earlier child, so its layout is prepainted by now.
        move |_, window, cx| {
            let line_height = layout.line_height();
            let size = window.text_style().font_size.to_pixels(window.rem_size());
            let figtree = window.text_system().resolve_font(&font("Figtree"));
            if let Ok(hold) = window.text_system().advance(figtree, size, HOLD) {
                let em = hold.width / size;
                if (em - HOLD_EM.get()).abs() > 0.005 {
                    HOLD_EM.set(em);
                    window.refresh();
                }
            }
            let scale = size / px(math::INLINE_EM) * MATH_EM;
            let mut drawn = Vec::new();
            for m in maths {
                let (Some(start), Some(line)) = (
                    layout.position_for_index(m.at.start),
                    layout.line_layout_for_index(m.at.start),
                ) else {
                    continue;
                };
                // Centred in the room held, when what follows is on the same row.
                let room = (layout.position_for_index(m.at.end))
                    .filter(|end| end.y == start.y)
                    .map(|end| end.x - start.x);
                let (w, h) = (px(m.formula.width) * scale, px(m.formula.height) * scale);
                let (asc, desc) = (line.unwrapped_layout.ascent, line.unwrapped_layout.descent);
                let baseline = start.y + (line_height - asc - desc) / 2. + asc;
                let x = start.x + room.map_or(px(0.), |r| ((r - w) / 2.).max(px(0.)));
                let y = baseline - px(m.formula.ascent) * scale;
                let mut el = img(m.formula.image).w(w).h(h).into_any_element();
                el.prepaint_as_root(point(x, y), gpui::size(w, h).into(), window, cx);
                drawn.push(el);
            }
            drawn
        },
        |_, drawn, window, cx| {
            for mut el in drawn {
                el.paint(window, cx);
            }
        },
    )
    .absolute()
    .top_0()
    .left_0()
    .size_full();
    div().relative().child(el).child(over)
}

/// One line of reply text, the runs of its bold, italic, code, struck, link and math spans, its
/// links (byte ranges and addresses) and the formulas drawn over it (`with_math`), whose own
/// text is laid out unseen.
pub fn rich(
    th: &Theme,
    line: &str,
    draw_math: bool,
) -> (String, Vec<TextRun>, Vec<select::Link>, Vec<InlineMath>) {
    let mut text = String::new();
    let mut runs = Vec::new();
    let mut links = Vec::new();
    let mut maths = Vec::new();
    let run = |len: usize, f: gpui::Font, color: Rgba, marks: &[Span]| TextRun {
        len,
        font: f,
        color: color.into(),
        background_color: marks.contains(&Span::Code).then(|| th.sunk.into()),
        underline: (marks.iter().any(|m| matches!(m, Span::Link(_)))).then(|| {
            gpui::UnderlineStyle {
                thickness: px(1.),
                color: Some(fade(th.accent, 0.5)),
                wavy: false,
            }
        }),
        strikethrough: marks
            .contains(&Span::Strike)
            .then(|| gpui::StrikethroughStyle {
                thickness: px(1.),
                color: Some(th.ink2.into()),
            }),
    };
    for (s, k) in logic::spans(line) {
        let start = text.len();
        text.push_str(&s);
        let marks = k.marks();
        let url = marks.iter().find_map(|m| match m {
            Span::Link(url) => Some(url),
            _ => None,
        });
        let linked = |end: usize| url.map(|u| (start..end, u.clone()));
        let ink = if url.is_some() { th.accent } else { th.ink };
        match marks.last() {
            Some(Span::Math(tex)) => {
                // Drawn where Unicode loses the formula's shape and it fits a row: dots hold
                // its room in the line, unseen, and the formula is painted over them.
                let drawn = ((draw_math && math::lossy(tex, &s))
                    .then(|| math::inline(tex, ink.into())))
                .flatten()
                .map(|f| {
                    (
                        f.width / math::INLINE_EM * MATH_EM,
                        f.height / math::INLINE_EM * MATH_EM,
                        f,
                    )
                })
                .filter(|(w, h, _)| *w <= MATH_MAX.0 && *h <= MATH_MAX.1);
                if let Some((w, _, formula)) = drawn {
                    let held = (w / HOLD_EM.get()).ceil().max(1.) as usize;
                    text.truncate(start);
                    text.extend(std::iter::repeat_n(HOLD, held));
                    maths.push(InlineMath {
                        at: start..text.len(),
                        formula,
                        copied: s.clone(),
                    });
                    runs.push(run(
                        held,
                        font("Figtree"),
                        gpui::transparent_black().into(),
                        marks,
                    ));
                    links.extend(linked(text.len()));
                    continue;
                }
                // TeX sets variables in italics and a function's name (`sin`) upright.
                let mut at = 0;
                for (word, italic) in math_words(&s) {
                    let f = if italic {
                        gpui::Font {
                            style: gpui::FontStyle::Italic,
                            ..font("KaTeX_Math")
                        }
                    } else {
                        font("KaTeX_Main")
                    };
                    runs.push(run(word.len(), f, ink, marks));
                    at += word.len();
                }
                debug_assert_eq!(at, s.len());
                links.extend(linked(text.len()));
                continue;
            }
            _ => links.extend(linked(text.len())),
        }
        let code = marks.contains(&Span::Code);
        let mut f = font(if code { "JetBrains Mono" } else { "Figtree" });
        if marks.contains(&Span::Bold) {
            f.weight = FontWeight::SEMIBOLD;
        }
        if marks.contains(&Span::Italic) {
            f.style = gpui::FontStyle::Italic;
        }
        let dim = url.is_none() && (code || marks.contains(&Span::Strike));
        runs.push(run(s.len(), f, if dim { th.ink2 } else { ink }, marks));
    }
    (text, runs, links, maths)
}

/// Inline math cut where italics start or stop: letters are italic, except a function's name
/// (`sin`, `log`) and a word of four letters or more (`\text{…}`).
fn math_words(s: &str) -> Vec<(&str, bool)> {
    const UPRIGHT: &[&str] = &[
        "sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "lg", "exp", "lim", "max", "min",
        "sup", "inf", "det", "dim", "ker", "deg", "gcd", "arg", "Pr", "mod", "sinh", "cosh",
        "tanh", "if", "and", "or", "for",
    ];
    let mut out: Vec<(&str, bool)> = Vec::new();
    let mut start = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if !c.is_alphabetic() {
            continue;
        }
        let mut end = i + c.len_utf8();
        while let Some(&(j, d)) = chars.peek() {
            if !d.is_alphabetic() {
                break;
            }
            end = j + d.len_utf8();
            chars.next();
        }
        let word = &s[i..end];
        // Latin and lowercase Greek letters are variables; capital Greek stands upright.
        let variable = word
            .chars()
            .all(|c| c.is_ascii_alphabetic() || ('α'..='ω').contains(&c));
        if variable && !UPRIGHT.contains(&word) && word.chars().count() < 4 {
            if i > start {
                out.push((&s[start..i], false));
            }
            out.push((word, true));
            start = end;
        }
    }
    if start < s.len() {
        out.push((&s[start..], false));
    }
    out
}

/// The shadow under a raised card, a popover or a dialog, by theme.
pub fn shadow(th: &Theme) -> Vec<BoxShadow> {
    vec![BoxShadow {
        color: if th.dark {
            gpui::black().opacity(0.5)
        } else {
            fade(th.ink, 0.12)
        },
        offset: point(px(0.), px(8.)),
        blur_radius: px(28.),
        spread_radius: px(0.),
    }]
}

/// Where the model stands, for Home's line and the sidebar's model card.
#[derive(Clone, Copy, PartialEq)]
enum ModelState {
    Empty,
    Loading,
    Ready,
    Stopped,
}

impl ModelState {
    /// The state for engine `health`, whether the engine `failed`, and whether a model is named.
    fn of(health: Health, failed: bool, named: bool) -> ModelState {
        match health {
            _ if failed => ModelState::Stopped,
            Health::Failed => ModelState::Stopped,
            Health::Loading => ModelState::Loading,
            Health::Ready if named => ModelState::Ready,
            _ => ModelState::Empty,
        }
    }
}

#[cfg(test)]
#[test]
fn a_model_switch_reads_as_loading_while_the_old_name_stays() {
    assert!(ModelState::of(Health::Loading, false, true) == ModelState::Loading);
    assert!(ModelState::of(Health::Ready, true, true) == ModelState::Stopped);
    assert!(ModelState::of(Health::Ready, false, true) == ModelState::Ready);
}

/// The sidebar's places: page, print icon, name. Engine sits under Models as This computer, the
/// MCP and Connect pages share Tools, and Settings is at the foot.
const NAV: &[(Page, &str, &str)] = &[
    (Page::Home, "home", "Home"),
    (Page::Dashboard, "page", "Dashboard"),
    (Page::Chats, "chat", "Chats"),
    (Page::Tasks, "tasks", "Tasks"),
    (Page::Models, "models", "Models"),
    (Page::Mcp, "tools", "Tools"),
];

impl Page {
    /// The sidebar place this page belongs to.
    fn place(self) -> Page {
        match self {
            Page::Chat => Page::Chats,
            Page::Engine => Page::Models,
            Page::Connect => Page::Mcp,
            p => p,
        }
    }
}

impl Ecl {
    ///
    /// An edit that is not saved in the file beside the chat keeps the chat's page: nothing
    /// changes, and `page` still names the chat.
    pub fn go(&mut self, p: Page, cx: &mut Context<Self>) {
        if p != Page::Chat && self.file_unsaved(cx) {
            return;
        }
        self.page = p;
        // Another page's pieces would take the old keys.
        self.sel.clear();
        self.task_poll = self.task_poll.wrapping_add(1);
        (self.popover, self.attach_menu) = (false, false);
        self.armed = None;
        // Off the chat, the composer starts a new one.
        if p != Page::Chat {
            let left = self.set_open(None, cx);
            debug_assert!(left, "checked above");
        }
        if self.core.is_none() {
            cx.notify();
            return;
        }
        if p == Page::Dashboard {
            crate::dashboard::load(self, cx);
        }
        if p == Page::Home {
            crate::dashboard::read(self, cx);
        }
        if p == Page::Tasks {
            crate::tasks::refresh(self, cx);
            crate::tasks::poll(self.task_poll, cx);
        }
        if p == Page::Settings && self.stab == STab::Memory {
            self.load_memory(cx);
        }
        if p == Page::Settings && self.stab == STab::Advanced {
            self.open_advanced(cx);
        }
        // A page's first search goes online (the MCP Registry, Hugging Face). The tour only looks
        // around, so while it is on the search waits for the user's own visit or search; Tools
        // still lists the servers set up on this computer.
        let touring = self.tour.is_some();
        if p == Page::Mcp {
            if self.mcp.searched || touring {
                self.mcp_refresh(cx);
            } else {
                self.mcp_search(false, cx);
            }
        }
        if p == Page::Models
            && self.mtab == MTab::Discover
            && !self.hf.searched
            && self.core.is_some()
            && !touring
        {
            self.hf_search(cx);
        }
        cx.notify();
    }

    fn sidebar(&self, th: &Theme, cx: &mut Context<Self>) -> Div {
        let lotus = format!(
            "brand/lotus-{:02X}{:02X}{:02X}.svg",
            (th.side.r * 255.) as u8,
            (th.side.g * 255.) as u8,
            (th.side.b * 255.) as u8
        );
        let cur = self.page.place();
        let th2 = *th;
        let recent: Vec<ChatEntry> =
            logic::arrange(&self.chats, &self.prefs.pinned, &self.prefs.archived)
                .0
                .into_iter()
                .take(8)
                .cloned()
                .collect();
        let place = |p: Page,
                     ic: &'static str,
                     label: &'static str,
                     badge: Option<AnyElement>,
                     cx: &mut Context<Self>| {
            let on = p == cur;
            div()
                .id(gpui::ElementId::Name(format!("nav-{label}").into()))
                .flex()
                .items_center()
                .gap(u(11.))
                .px(u(10.))
                .h(u(36.))
                .rounded(u(9.))
                .cursor_pointer()
                .text_color(th2.ink2)
                .when(on, |d| {
                    d.bg(th2.cur)
                        .text_color(th2.ink)
                        .font_weight(FontWeight::SEMIBOLD)
                })
                .when(!on, |d| d.hover(move |s| s.bg(fade(th2.cur, 0.6))))
                .on_click(cx.listener(move |s, _, _, cx| s.go(p, cx)))
                .child(picon(&th2, ic, 20., on))
                .child(div().flex_1().text_size(u(14.)).child(label))
                .children(badge)
                .relative()
                .children(crate::tour::marks(
                    self,
                    crate::tour::Spot::Nav(p),
                    &th2,
                    cx,
                ))
        };
        div()
            .w(u(SIDEBAR))
            .flex_none()
            .h_full()
            .bg(th.side)
            .border_r_1()
            .border_color(th.line)
            .px(u(14.))
            .py(u(18.))
            .flex()
            .flex_col()
            .gap(u(2.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(u(10.))
                    .px(u(4.))
                    .pb(u(16.))
                    // The logo is the idle tree and never moves; the assistant's state shows in the chat.
                    .child(tree(Tree::new(Mood::Ready), 34., 225., true, *th, th.side))
                    .child(serif("Larch", 25.).line_height(u(26.))),
            )
            .child(
                div()
                    .id("new-chat")
                    .flex()
                    .items_center()
                    .gap(u(10.))
                    .px(u(12.))
                    .h(u(38.))
                    .mb(u(14.))
                    .rounded(u(10.))
                    .border_1()
                    .border_color(th.line)
                    .bg(th.card)
                    .cursor_pointer()
                    .hover(move |s| s.bg(th2.sunk))
                    .on_click(cx.listener(|s, _, w, cx| s.new_chat(w, cx)))
                    .relative()
                    .children(crate::tour::marks(self, crate::tour::Spot::NewChat, th, cx))
                    .child(picon(th, "new-chat", 18., false))
                    .child(
                        div()
                            .text_size(u(14.))
                            .font_weight(FontWeight::MEDIUM)
                            .child("New chat"),
                    ),
            )
            .children(NAV.iter().map(|&(p, ic, label)| {
                let badge: Option<AnyElement> = match p {
                    Page::Home if self.need_count() > 0 => Some(
                        div()
                            .min_w(u(18.))
                            .h(u(18.))
                            .px(u(5.))
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded_full()
                            .bg(th.ember)
                            // Dark themes' ember is light: white on it read at 2.5:1.
                            .text_color(if th.dark {
                                th.page
                            } else {
                                gpui::white().into()
                            })
                            .text_size(u(11.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(mid(self.half, self.need_count().to_string()))
                            .into_any_element(),
                    ),
                    // Every running download, as one share of their bytes.
                    Page::Models if !self.dls.is_empty() => {
                        let (got, total) = self
                            .dls
                            .values()
                            .fold((0, 0), |(g, t), d| (g + d.got, t + d.total));
                        Some(
                            div()
                                .flex()
                                .items_center()
                                .gap(u(4.))
                                .text_size(u(11.5))
                                .text_color(th.ink3)
                                .child(icon("down", 12., th.ink3))
                                .child(if total > 0 {
                                    format!("{:.0} %", got as f64 / total as f64 * 100.)
                                } else {
                                    "…".into()
                                })
                                .into_any_element(),
                        )
                    }
                    _ => None,
                };
                place(p, ic, label, badge, cx)
            }))
            .when(!recent.is_empty(), |d| {
                d.child(
                    eyebrow(th, "Recent")
                        .text_color(th.ink3)
                        .px(u(10.))
                        .pt(u(20.))
                        .pb(u(6.)),
                )
            })
            .child(
                div()
                    .id("recent")
                    .flex_1()
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .children(recent.into_iter().map(|c| {
                        let id = c.id.clone();
                        let on =
                            self.open.as_deref() == Some(id.as_str()) && self.page == Page::Chat;
                        let needs = self.threads.get(&id).is_some_and(|t| t.ask.is_some());
                        let live = self.threads.get(&id).is_some_and(|t| t.live);
                        div()
                            .id(gpui::ElementId::Name(format!("recent-{id}").into()))
                            .group("recent-row")
                            .relative()
                            .flex()
                            .items_center()
                            .gap(u(8.))
                            .px(u(10.))
                            .py(u(6.))
                            .rounded(u(8.))
                            .text_size(u(13.5))
                            .text_color(th2.ink2)
                            .cursor_pointer()
                            .when(on, |d| d.bg(th2.cur).text_color(th2.ink))
                            .hover(move |s| s.bg(fade(th2.cur, 0.6)))
                            .on_mouse_down(
                                MouseButton::Right,
                                self.chat_menu_on_right(&c.id, "recent", cx),
                            )
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.open_chat(id.clone(), cx);
                                cx.notify()
                            }))
                            .child(self.chat_name(&th2, &c, "recent", 13.5, cx))
                            .when(needs || live, |d| {
                                d.child(div().size(u(7.)).rounded_full().bg(if needs {
                                    th2.ember
                                } else {
                                    th2.sun
                                }))
                            })
                            .child(self.chat_menu(&th2, &c.id, "recent", cx))
                    })),
            )
            .children(self.update_card(th, cx))
            .child(self.status_card(th, cx))
            .child(place(Page::Settings, "settings", "Settings", None, cx))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(u(8.))
                    .mt(u(10.))
                    .pt(u(12.))
                    .px(u(6.))
                    .border_t_1()
                    .border_color(th.line)
                    .child(img(SharedString::from(lotus)).size(u(18.)))
                    .child(
                        div()
                            .text_size(u(12.5))
                            .text_color(th.ink3)
                            .child("Arkaya Labs"),
                    ),
            )
    }

    /// The sidebar's quiet note that a newer release is ready, above the model card; never a
    /// dialog.
    fn update_card(&self, th: &Theme, cx: &mut Context<Self>) -> Option<Div> {
        if self.update_failed {
            return Some(
                div()
                    .flex()
                    .flex_col()
                    .gap(u(8.))
                    .mt(u(10.))
                    .p(u(12.))
                    .rounded(u(12.))
                    .border_1()
                    .border_color(th.line)
                    .bg(th.card)
                    .child(
                        div()
                            .text_size(u(13.))
                            .font_weight(FontWeight::MEDIUM)
                            .child("The update did not install"),
                    )
                    .child(
                        div()
                            .text_size(u(12.))
                            .text_color(th.ink3)
                            .child(FAILED_UPDATE),
                    )
                    .child(
                        div()
                            .id("update-failed-ok")
                            .text_size(u(12.5))
                            .text_color(th.ink2)
                            .underline()
                            .cursor_pointer()
                            .on_click(cx.listener(|s, _, _, cx| {
                                s.update_failed = false;
                                s.update_later = true;
                                cx.notify();
                            }))
                            .child("Dismiss"),
                    ),
            );
        }
        let version = self.update_offer().filter(|_| !self.update_later)?;
        let notes = crate::update::notes(&version);
        Some(
            div()
                .flex()
                .flex_col()
                .gap(u(8.))
                .mt(u(10.))
                .p(u(12.))
                .rounded(u(12.))
                .border_1()
                .border_color(th.line)
                .bg(th.card)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(u(8.))
                        .text_size(u(13.))
                        .font_weight(FontWeight::MEDIUM)
                        .child(icon("up", 14., th.accent))
                        .child(format!("Larch {version} is ready")),
                )
                .child(
                    div()
                        .text_size(u(12.))
                        .text_color(th.ink3)
                        .child("Larch restarts to install it. Your chats are kept."),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(u(12.))
                        .child(button(
                            th,
                            "update-restart",
                            "Restart to update",
                            Btn::Primary,
                            cx.listener(|s, _, w, cx| s.restart_to_update(w, cx)),
                        ))
                        .child(
                            div()
                                .id("update-notes")
                                .text_size(u(12.5))
                                .text_color(th.ink2)
                                .underline()
                                .cursor_pointer()
                                .on_click(move |_, _, cx| cx.open_url(&notes))
                                .child("What's new"),
                        ),
                ),
        )
    }

    /// The sidebar's model card: what runs, how full the GPU is, and how fast it last wrote.
    /// Opens This computer (Engine) for advanced users, else Models.
    fn status_card(&self, th: &Theme, cx: &mut Context<Self>) -> Stateful<Div> {
        let th2 = *th;
        let to = if self.prefs.advanced {
            Page::Engine
        } else {
            Page::Models
        };
        let card = div()
            .id("status-card")
            .flex()
            .flex_col()
            .gap(u(8.))
            .mt(u(10.))
            .mb(u(6.))
            .p(u(12.))
            .rounded(u(12.))
            .border_1()
            .border_color(th.line)
            .bg(th.card)
            .cursor_pointer()
            .hover(move |s| s.bg(th2.sunk))
            .on_click(cx.listener(move |s, _, _, cx| s.go(to, cx)));
        // While a switch loads, `st.model` still names the old model: the state comes first.
        let state = self.model_state();
        let Some(name) = self.model_name().filter(|_| state == ModelState::Ready) else {
            let (head, note) = match state {
                ModelState::Loading => ("Loading a model", "It is ready in a moment"),
                ModelState::Stopped => ("The model stopped", "Load it again in Models"),
                _ => ("No model loaded", "Pick one in Models"),
            };
            return card
                .child(
                    div()
                        .text_size(u(13.))
                        .font_weight(FontWeight::MEDIUM)
                        .child(head),
                )
                .child(div().text_size(u(12.)).text_color(th.ink3).child(note));
        };
        // The same figures as Home's This computer card: weights in green, chats in gold.
        let total = self.gpu_bytes().filter(|t| *t > 0);
        let last = self.last.as_ref();
        let (weights, chats, used) = logic::memory_split(
            last.map_or(0, |s| s.weights_bytes),
            last.map_or(0, |s| s.kv_total_bytes),
            last.and_then(|s| s.gpu_used_bytes),
        );
        let speed = last
            .filter(|s| s.tok_s > 0.)
            .map(|s| format!("{:.0} tok/s", s.tok_s));
        let mem = total.map(|t| {
            format!(
                "{} of {} used",
                logic::gb(used).trim_end_matches(" GB"),
                logic::gb(t).replace(".0 GB", " GB")
            )
        });
        let line2 = match (speed, mem) {
            (Some(v), Some(m)) => format!("{v} · {m}"),
            (v, m) => v.or(m).unwrap_or_else(|| "Ready".into()),
        };
        let share = |b: u64, t: u64| gpui::relative((b as f32 / t as f32).clamp(0., 1.));
        card.child(
            div()
                .flex()
                .items_center()
                .gap(u(8.))
                .text_size(u(13.))
                .font_weight(FontWeight::MEDIUM)
                .child(div().flex_none().size(u(8.)).rounded_full().bg(th.sun))
                .child(div().min_w_0().truncate().child(name)),
        )
        .when_some(total, |d, t| {
            d.child(
                div()
                    .h(u(5.))
                    .flex()
                    .rounded_full()
                    .overflow_hidden()
                    .bg(th.sunk)
                    .child(div().h_full().w(share(weights, t)).bg(th.accent))
                    .child(div().h_full().w(share(chats, t)).bg(th.sun)),
            )
        })
        .child(
            div()
                .text_size(u(12.))
                .text_color(th.ink3)
                .truncate()
                .child(line2),
        )
    }

    fn topbar(
        &self,
        th: &Theme,
        title: AnyElement,
        extra: Vec<AnyElement>,
        m: Mood,
        cx: &mut Context<Self>,
    ) -> Div {
        let th2 = *th;
        // A chat shows the assistant large at its top, so the chip would only repeat it.
        let chip = self.page != Page::Chat && (self.prefs.advanced || self.page != Page::Home);
        // A chat's or a task's title truncates; a page's name keeps its width and the model and
        // GPU pills give way ("Home" broke a letter a line beside them).
        let shrinks = matches!(self.page, Page::Chat | Page::Tasks);
        let narrow = self.room < 760.;
        div()
            .h(u(56.))
            .flex_none()
            .flex()
            .items_center()
            .gap(u(10.))
            .px(u(28.))
            .border_b_1()
            .border_color(th.line)
            .child(div().flex_1().when(shrinks, |d| d.min_w_0()).child(title))
            .children(extra)
            .when(chip, |d| {
                d.child(
                    div()
                        .id("assistant-chip")
                        .flex()
                        .items_center()
                        .gap(u(8.))
                        .flex_none()
                        .pl(u(8.))
                        .pr(u(if narrow { 8. } else { 14. }))
                        .py(u(4.))
                        .rounded_full()
                        .border_1()
                        .border_color(th.line)
                        .bg(th.card)
                        .cursor_pointer()
                        .hover(move |s| s.bg(th2.sunk))
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.popover = !s.popover;
                            s.pop_ix = 0;
                            cx.notify()
                        }))
                        .when(self.prefs.sun || narrow, |d| {
                            d.child(tree(self.sun, 26., 180., self.still(), *th, th.card))
                        })
                        // A narrow page keeps the tree alone, so the tabs beside it keep their room.
                        // The words keep a word space apart, not the tree's 8.
                        .when(!narrow, |d| {
                            d.child(
                                div()
                                    .flex()
                                    .gap(u(4.))
                                    .text_size(u(13.))
                                    .child(
                                        div().font_weight(FontWeight::SEMIBOLD).child("Assistant"),
                                    )
                                    .child(
                                        div()
                                            .text_color(th.ink2)
                                            .child(format!("· {}", self.status_line(m))),
                                    ),
                            )
                        }),
                )
            })
    }

    fn popover(&self, th: &Theme, cx: &mut Context<Self>) -> Div {
        let needs = self.need_list();
        let total = needs.len();
        let ix = self.pop_ix.min(total.saturating_sub(1));
        let ink = gpui::rgb(NOTE_INK);
        let pop = |t: String| self.sel.label(select::POP, t);
        let mut body = div().flex().flex_col().gap(u(8.));
        if total == 0 {
            body = body
                .child(eyebrow(th, "Assistant").text_color(gpui::rgb(NOTE_EYEBROW)))
                .child(
                    div()
                        .text_size(u(15.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(pop(self.status_line(self.sun.mood))),
                )
                .child(
                    div()
                        .text_size(u(13.))
                        .text_color(fade(ink, 0.7))
                        .child(pop("Nothing needs you right now.".into())),
                )
                .when(self.st.adaptive.on, |d| {
                    let line = format!("Adaptive mode: {}", self.st.adaptive.line());
                    d.child(
                        div()
                            .text_size(u(13.))
                            .text_color(fade(ink, 0.7))
                            .child(pop(line)),
                    )
                });
        } else {
            let Need {
                id,
                task,
                q,
                from,
                quick,
                ..
            } = needs[ix].clone();
            let (yes_id, no_id, open_id) = (id.clone(), id.clone(), id.clone());
            body = body
                .child(
                    eyebrow(th, format!("Needs you · {} of {total}", ix + 1))
                        .text_color(gpui::rgb(NOTE_EYEBROW)),
                )
                .child(
                    div()
                        .text_size(u(16.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(pop(q)),
                )
                .child(
                    div()
                        .text_size(u(13.))
                        .text_color(fade(ink, 0.7))
                        .child(pop(from)),
                )
                .child(
                    div()
                        .flex()
                        .gap(u(8.))
                        .pt(u(4.))
                        // An outside call's arguments, a long command or a change show on the
                        // chat's card only: Allow here sent what the user never saw, and Not now
                        // on a change undid it.
                        .when(quick, |d| {
                            d.child(button(
                                th,
                                "pop-yes",
                                "Allow",
                                Btn::Light,
                                cx.listener(move |s, _, _, cx| {
                                    s.answer(yes_id.clone(), true, None, cx)
                                }),
                            ))
                        })
                        .child(on_note(button(
                            th,
                            "pop-open",
                            if task { "Open task" } else { "Open chat" },
                            Btn::Ghost,
                            cx.listener(move |s, _, _, cx| s.open_need(open_id.clone(), task, cx)),
                        )))
                        .when(quick, |d| {
                            d.child(on_note(button(
                                th,
                                "pop-no",
                                "Not now",
                                Btn::Ghost,
                                cx.listener(move |s, _, _, cx| {
                                    s.answer(no_id.clone(), false, None, cx)
                                }),
                            )))
                        })
                        // In the same row: on a row of its own it read as a stray button.
                        .when(total > 1, |d| {
                            d.child(div().flex_1()).child(
                                button(
                                    th,
                                    "pop-next",
                                    "Next",
                                    Btn::Ghost,
                                    cx.listener(move |s, _, _, cx| {
                                        s.pop_ix = (s.pop_ix + 1) % total;
                                        cx.notify()
                                    }),
                                )
                                .bg(gpui::transparent_black())
                                .text_color(fade(ink, 0.7))
                                .border_color(gpui::transparent_black()),
                            )
                        }),
                );
        }
        let el = div()
            .absolute()
            .top(u(62.))
            .right(u(24.))
            .w(u(400.))
            .p(u(20.))
            .rounded(u(16.))
            .bg(gpui::rgb(NOTE))
            .text_color(ink)
            .shadow(shadow(th))
            .occlude()
            .child(body);
        selects(el, cx)
    }

    fn toast_el(&self, th: &Theme, cx: &mut Context<Self>) -> Option<Div> {
        // Its text selected, it waits for the copy.
        let t = (self.toast.as_ref())
            .filter(|t| t.at.elapsed() < t.lasts() || self.sel.holds(select::TOAST))?;
        let act = t.act.clone();
        Some(
            div()
                .absolute()
                .bottom(u(24.))
                .left(u(0.))
                .right(u(0.))
                .flex()
                .justify_center()
                .child(selects(
                    div()
                        .flex()
                        .items_center()
                        .gap(u(14.))
                        .max_w(u(640.))
                        .px(u(18.))
                        .py(u(10.))
                        .rounded(u(12.))
                        .bg(gpui::rgb(NOTE))
                        .text_color(gpui::rgb(NOTE_INK))
                        .text_size(u(13.5))
                        .shadow(shadow(th))
                        .occlude()
                        // min_w 0: a long path has no space to wrap at, and would stretch the toast.
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .child(self.sel.label(select::TOAST, t.text.clone())),
                        )
                        .children(act.map(|(label, a)| {
                            div()
                                .id("toast-act")
                                .cursor_pointer()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(gpui::rgb(0xb5dcc6))
                                .child(label)
                                .on_click(cx.listener(move |s, _, _, cx| {
                                    s.act(a.clone(), cx);
                                    cx.notify()
                                }))
                        }))
                        .child(
                            div()
                                .id("toast-x")
                                .cursor_pointer()
                                .child(icon("x", 12., gpui::rgb(0xbdb5a6)))
                                .on_click(cx.listener(|s, _, _, cx| {
                                    s.set_toast(None);
                                    cx.notify()
                                })),
                        ),
                    cx,
                )),
        )
    }

    /// The launch screen: the assistant working in the middle and a bar timed by the last load,
    /// held short of full until the engine says Ready.
    fn boot_el(&self, th: &Theme, window: &mut Window, cx: &mut Context<Self>) -> Option<Div> {
        let (name, expect) = self.boot.clone()?;
        let since = self
            .loading
            .as_ref()
            .map_or(Duration::ZERO, |l| l.1.elapsed());
        let frac = if self.st.health == Health::Ready {
            1.
        } else {
            (since.as_millis() as f64 / expect.max(1.)).min(0.95) as f32
        };
        // The bar moves between the tree's frames too, when the tree holds still.
        window.request_animation_frame();
        Some(
            div()
                .absolute()
                .size_full()
                .bg(th.page)
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(u(18.))
                .occlude()
                .child(tree(self.sun, 150., 225., self.still(), *th, th.page))
                .child(serif(format!("Loading {name}"), 30.))
                .child(
                    div()
                        .w(u(360.))
                        .child(bar(th, &[(frac, th.sun.into())], 6.)),
                )
                .child(
                    div()
                        .text_size(u(13.))
                        .text_color(th.ink3)
                        .child(format!("{:.0} %", frac * 100.)),
                )
                .child(button(
                    th,
                    "boot-skip",
                    "Use Larch meanwhile",
                    Btn::Ghost,
                    cx.listener(|s, _, _, cx| {
                        s.boot = None;
                        cx.notify()
                    }),
                )),
        )
    }

    fn failed_el(&self, th: &Theme, msg: &str, cx: &mut Context<Self>) -> Div {
        // A start that failed is no GPU fault: a missing library or a bad data folder read as
        // "The GPU stopped", and a restart alone would not fix it.
        let (title, hint) = match msg.starts_with(NO_START) {
            true => (
                "Larch could not start",
                "Restart once what the message names is fixed. Your chats are saved.",
            ),
            false => (
                "The GPU stopped",
                "Only a fresh start can use it again. Your chats are saved.",
            ),
        };
        let alert = |t: &str| self.sel.label(select::ALERT, t.to_owned());
        let el = div()
            .absolute()
            .size_full()
            .bg(fade(th.page, 0.85))
            .flex()
            .items_center()
            .justify_center()
            .occlude()
            .child(
                card(th)
                    .w(u(460.))
                    .p(u(28.))
                    .gap(u(14.))
                    .shadow(shadow(th))
                    .child(tree(self.sun, 64., 225., true, *th, th.card))
                    .child(serif_box(30.).child(alert(title)))
                    .child(
                        div()
                            .text_size(u(14.))
                            .text_color(th.ink2)
                            .child(alert(msg)),
                    )
                    .child(
                        div()
                            .text_size(u(13.))
                            .text_color(th.ink3)
                            .child(alert(hint)),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(u(8.))
                            .child(button(
                                th,
                                "restart",
                                "Restart Larch",
                                Btn::Primary,
                                |_, _, cx| cx.restart(),
                            ))
                            .child(button(
                                th,
                                "dismiss-failed",
                                "Not now",
                                Btn::Ghost,
                                cx.listener(|s, _, _, cx| {
                                    s.failed = None;
                                    cx.notify()
                                }),
                            )),
                    ),
            );
        selects(el, cx)
    }

    /// The composer's Attach button and its menu (Files or Folder), which opens upward: in a chat
    /// the composer sits at the window's foot, where a menu below would be pushed over the button.
    fn attach_el(&self, th: &Theme, cx: &mut Context<Self>) -> Div {
        use crate::context_menu::{card, row};
        let open = self.attach_menu;
        let pick = |id, label, folder| {
            row(th, id, label, true).on_click(cx.listener(move |s, _, _, cx| {
                cx.stop_propagation();
                s.attach_menu = false;
                cx.notify();
                s.pick_attach(folder, cx)
            }))
        };
        div()
            .relative()
            .flex_none()
            // The button only opens the menu, on mouse down with this frame's `open`: the card's
            // mouse-down-out closes it first and redraws, so a click toggle would reopen it.
            .child(
                pill(th, "c-attach", "+ Attach", open, |_, _, _| {}).on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |s, _, _, cx| {
                        if !open {
                            s.attach_menu = true;
                            cx.notify()
                        }
                    }),
                ),
            )
            .when(open, |d| {
                let menu = card(th)
                    .on_mouse_down_out(cx.listener(|s, _, _, cx| {
                        s.attach_menu = false;
                        cx.notify()
                    }))
                    .child(pick("attach-files", "Files…", false))
                    .child(pick("attach-folder", "Folder…", true));
                d.child(
                    div().absolute().bottom_full().left_0().mb(u(6.)).child(
                        gpui::deferred(
                            gpui::anchored()
                                .anchor(gpui::Corner::BottomLeft)
                                .snap_to_window_with_margin(px(8.))
                                .child(menu),
                        )
                        .with_priority(1),
                    ),
                )
            })
    }

    /// The composer: the field, its chips and the send or stop button.
    pub fn composer_el(&self, th: &Theme, cx: &mut Context<Self>) -> Stateful<Div> {
        let live = self
            .open
            .as_ref()
            .and_then(|id| self.threads.get(id))
            .is_some_and(|t| t.live);
        let repo = self
            .open
            .as_ref()
            .and_then(|id| self.threads.get(id))
            .and_then(|t| t.repo.clone())
            .or(self.repo_later.clone());
        let chips: &[&'static str] = if self.prefs.advanced {
            &["Research", "Code"]
        } else {
            &["Research", "Write"]
        };
        // Each attached file or folder, with the × that takes it off: the chat's own (`true`),
        // then those waiting for the next message.
        let attached: Vec<(String, bool)> =
            (self.open.as_ref().and_then(|id| self.threads.get(id)))
                .map_or(&[][..], |t| &t.files[..])
                .iter()
                .map(|f| (f.clone(), true))
                .chain(self.attach_later.iter().map(|f| (f.clone(), false)))
                .collect();
        // The documents' state as the agent last reported it, whatever brought the documents
        // (attached files, a folder, a link in a message).
        let docs_chip = (self.open.as_ref().and_then(|id| self.threads.get(id)))
            .and_then(|t| t.docs.chip.clone().map(|c| (c, t.docs.slower)));
        let placeholder = if self.open.is_some() {
            "Reply…"
        } else if self.prefs.advanced {
            "Ask anything, attach papers, or point me at a repo…"
        } else {
            "What would you like help with?"
        };
        self.composer
            .update(cx, |i, _| i.set_placeholder(placeholder));
        let focus = self.composer.focus_handle(cx);
        let (th2, accent) = (*th, th.accent);
        // The next message's images; one in a message on its way is in the thread already.
        let waiting: Vec<&Chip> = self.chips.iter().filter(|c| !c.sending).collect();
        div()
            .id("composer")
            .relative()
            .children(crate::tour::marks(
                self,
                crate::tour::Spot::Composer,
                th,
                cx,
            ))
            .flex()
            .flex_col()
            .gap(u(12.))
            .p(u(16.))
            .pb(u(12.))
            .rounded(u(16.))
            .bg(th.card)
            .border_1()
            .border_color(th.line)
            .border_b_2()
            .cursor_text()
            .on_click(move |_, w, _| w.focus(&focus))
            // Image files dropped here join the message; other files attach with + Attach.
            .drag_over::<ExternalPaths>(move |st, _, _, _| st.border_color(accent))
            .on_drop(cx.listener(|s, paths: &ExternalPaths, _, cx| s.drop_files(paths.paths(), cx)))
            .children(self.quote_chips(th, cx))
            .when(!waiting.is_empty() || !self.reading.is_empty(), |d| {
                d.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(u(8.))
                        .children(waiting.iter().map(|c| {
                            let gone = c.reference.clone();
                            div()
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap(u(2.))
                                .child(
                                    div()
                                        .relative()
                                        .size(u(64.))
                                        .rounded(u(10.))
                                        .overflow_hidden()
                                        .border_1()
                                        .border_color(th2.line)
                                        .bg(th2.sunk)
                                        .child(
                                            img(c.image.clone())
                                                .size_full()
                                                .object_fit(ObjectFit::Cover),
                                        )
                                        .child(img_off(&th2, format!("img-rm-{gone}")).on_click(
                                            cx.listener(move |s, _, _, cx| {
                                                (s.chips)
                                                    .retain(|c| c.sending || c.reference != gone);
                                                cx.notify()
                                            }),
                                        )),
                                )
                                .children(c.tokens.map(|n| {
                                    div()
                                        .text_size(u(11.))
                                        .text_color(th2.ink3)
                                        .child(format!("{n} tokens"))
                                }))
                        }))
                        // One still being read holds its place; its × is the way on when a slow
                        // drive never answers.
                        .children(self.reading.iter().map(|n| {
                            let n = *n;
                            div()
                                .relative()
                                .size(u(64.))
                                .flex()
                                .items_center()
                                .justify_center()
                                .rounded(u(10.))
                                .border_1()
                                .border_color(th2.line)
                                .bg(th2.sunk)
                                .text_size(u(11.))
                                .text_color(th2.ink2)
                                .child("Reading…")
                                .child(img_off(&th2, format!("img-wait-{n}")).on_click(
                                    cx.listener(move |s, _, _, cx| {
                                        s.read_ends(n);
                                        cx.notify()
                                    }),
                                ))
                        })),
                )
            })
            // What is attached, each with its ×, over the text it goes with.
            .when(!attached.is_empty(), |d| {
                d.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(u(8.))
                        .children(attached.into_iter().map(|(f, saved)| {
                            let name = logic::base_name(&f).to_owned();
                            div()
                                .id(SharedString::from(format!("att-{f}")))
                                .flex()
                                .items_center()
                                .gap(u(6.))
                                .pl(u(12.))
                                .pr(u(6.))
                                .h(u(34.))
                                .rounded_full()
                                .bg(th2.sunk)
                                .text_size(u(13.))
                                .text_color(th2.ink2)
                                .child(div().max_w(u(220.)).truncate().child(name))
                                .child(
                                    div()
                                        .id(SharedString::from(format!("att-rm-{f}")))
                                        .size(u(22.))
                                        .rounded_full()
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .group("att-rm")
                                        .cursor_pointer()
                                        .hover(move |d| d.bg(fade(th2.ink3, 0.18)))
                                        .child(
                                            icon("x", 12., th2.ink3)
                                                .group_hover("att-rm", move |d| {
                                                    d.text_color(th2.ink)
                                                }),
                                        )
                                        .on_click(cx.listener(move |s, _, _, cx| {
                                            s.unattach(f.clone(), saved, cx);
                                            cx.notify()
                                        })),
                                )
                        })),
                )
            })
            .child(
                div()
                    .text_size(u(15.))
                    .line_height(u(22.))
                    .text_color(th.ink)
                    .child(self.composer.clone()),
            )
            // The chips wrap in their own box, so the send button keeps its place at the right.
            .child(
                div()
                    .flex()
                    .items_end()
                    .gap(u(8.))
                    .child(
                        div()
                            .flex()
                            .flex_1()
                            .flex_wrap()
                            .items_center()
                            .gap(u(8.))
                            .child(self.attach_el(th, cx))
                            .when_some(docs_chip, |d, (c, slower)| {
                                d.child(tag(th, c)).when_some(slower, |d, l| {
                                    d.child(div().text_size(u(12.5)).text_color(th.ink3).child(l))
                                })
                            })
                            .children(chips.iter().map(|c| {
                                let c = *c;
                                // Code names the folder it works in.
                                let label = match (c, &repo) {
                                    ("Code", Some(r)) => format!(
                                        "Code · {}",
                                        logic::base_name(&r.display().to_string())
                                    ),
                                    _ => c.to_owned(),
                                };
                                pill(
                                    th,
                                    format!("c-{c}"),
                                    label,
                                    self.chip == Some(c),
                                    cx.listener(move |s, _, _, cx| {
                                        if c == "Code" {
                                            s.code_chip(cx)
                                        } else {
                                            s.chip = if s.chip == Some(c) { None } else { Some(c) };
                                        }
                                        cx.notify()
                                    }),
                                )
                            })),
                    )
                    .child(
                        div()
                            .id("send")
                            .flex_none()
                            .size(u(40.))
                            .rounded_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .bg(if live { th.ink } else { th.accent })
                            .hover(|s| s.opacity(0.9))
                            .on_click(cx.listener(move |s, _, w, cx| {
                                if live {
                                    s.stop_reply(cx)
                                } else {
                                    s.send(w, cx)
                                }
                            }))
                            .child(icon(
                                if live { "stop" } else { "up" },
                                16.,
                                if live { th.app } else { th.on_accent },
                            )),
                    ),
            )
    }

    fn home(&self, th: &Theme, cx: &mut Context<Self>) -> Div {
        let hour = chrono::Timelike::hour(&chrono::Local::now());
        // Behind the welcome, the name is still being asked.
        let name = match self.tour {
            Some(crate::tour::At::Welcome) => "",
            _ => self.prefs.name.trim(),
        };
        let greet = if name.is_empty() {
            format!("{}.", logic::greeting(hour))
        } else {
            format!("{}, {name}.", logic::greeting(hour))
        };
        // After the first listing (it spends `autoload`; the demo brings its own models), an
        // empty list means nothing is on this computer to load yet.
        let first = (self.core.is_some() && !self.autoload && self.models.is_empty())
            .then(|| crate::pages::first_model(self, th, cx));
        let needs = self.needs_card(th, cx);
        // The dashboard's headline, apart from Needs you: its count means approvals alone.
        let month = crate::dashboard::home_card(self, th, cx);
        let cont = self.continue_card(th, cx);
        let still = self.still();
        let sub = match (self.model_state(), self.model_name()) {
            (ModelState::Loading, _) => "Loading a model…".into(),
            (ModelState::Stopped, _) => "The model stopped. Load it again from Models.".into(),
            (ModelState::Ready, Some(m)) if self.st.device.is_empty() => format!("{m} is ready."),
            (ModelState::Ready, Some(m)) => format!("{m} is ready on your {}.", self.st.device),
            _ if first.is_some() => "Download a model to start. It runs on this computer.".into(),
            _ => "Pick a model in Models to start.".into(),
        };
        // One column, read top to bottom: who is here, the box to ask in, what waits on you,
        // then what to pick up again.
        div()
            .flex()
            .flex_col()
            .px(u(40.))
            .pt(u(52.))
            .debug_selector(|| "home".into())
            // At most 900 wide by shrinking from a 900 basis, as the chat's column is and for its
            // reason: under `w_full().max_w(..)` a wide window measured the page too short, and its
            // end could not be scrolled to.
            .child(
                div().w_full().flex().justify_center().child(
                    div()
                        .debug_selector(|| "home-column".into())
                        .flex_basis(u(900.))
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(u(26.))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(u(22.))
                                .when(self.prefs.sun, |d| {
                                    d.child(tree(self.sun, 84., 225., still, *th, th.app))
                                })
                                .child(
                                    div()
                                        .min_w_0()
                                        .flex()
                                        .flex_col()
                                        .gap(u(6.))
                                        .child(serif(greet, 46.))
                                        .child(
                                            div().text_size(u(15.)).text_color(th.ink2).child(sub),
                                        ),
                                ),
                        )
                        .child(self.composer_el(th, cx))
                        .children(first)
                        .children(needs)
                        .children(month)
                        .child(
                            div()
                                .flex()
                                .gap(u(16.))
                                .children(cont.map(|c| c.flex_1().min_w_0()))
                                .when(self.prefs.advanced, |d| {
                                    d.child(self.computer_card(th).flex_1().min_w_0())
                                }),
                        ),
                ),
            )
    }

    fn needs_card(&self, th: &Theme, cx: &mut Context<Self>) -> Option<Div> {
        let th2 = *th;
        let items = self.need_list();
        // Shown when empty too, so Home always says whether anything waits on the user.
        if items.is_empty() {
            return Some(
                card(th).child(eyebrow(th, "Needs you")).child(
                    div()
                        .text_size(u(14.5))
                        .text_color(th.ink2)
                        .child("Nothing needs you."),
                ),
            );
        }
        let row = |d: Div| {
            d.flex()
                .flex_wrap()
                .items_center()
                .gap_x(u(16.))
                .gap_y(u(8.))
                .p(u(14.))
                .pl(u(16.))
                .rounded(u(10.))
                .bg(th2.sunk)
                .border_l(u(3.))
                .border_color(th2.ember)
        };
        Some(
            card(th)
                .child(eyebrow(
                    th,
                    // The count, too, when the card leaves some out.
                    if self.prefs.advanced || items.len() > 3 {
                        format!("Needs you · {}", items.len())
                    } else {
                        "Needs you".into()
                    },
                ))
                .children(items.into_iter().take(3).map(|need| {
                    let Need {
                        id,
                        task,
                        q,
                        from,
                        code,
                        quick,
                    } = need;
                    let (a, b, c, o) = (id.clone(), id.clone(), id.clone(), id.clone());
                    row(div())
                        .child(
                            div()
                                .flex_1()
                                .min_w(u(240.))
                                .flex()
                                .flex_col()
                                .gap(u(3.))
                                .child(
                                    div()
                                        .text_size(u(14.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .child(q),
                                )
                                .child(div().text_size(u(12.5)).text_color(th2.ink3).child(from)),
                        )
                        // What only the chat's card shows is answered there.
                        .when(!quick, |d| {
                            d.child(div().flex().child(button(
                                &th2,
                                format!("n-open-{id}"),
                                if task { "Open task" } else { "Open chat" },
                                Btn::Primary,
                                cx.listener(move |s, _, _, cx| s.open_need(o.clone(), task, cx)),
                            )))
                        })
                        .when(quick, |d| {
                            d.child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap(u(8.))
                                    .child(button(
                                        &th2,
                                        format!("n-yes-{id}"),
                                        if code { "Allow once" } else { "Allow" },
                                        Btn::Primary,
                                        cx.listener(move |s, _, _, cx| {
                                            s.answer(a.clone(), true, None, cx)
                                        }),
                                    ))
                                    .when(code, |d| {
                                        d.child(button(
                                            &th2,
                                            format!("n-folder-{id}"),
                                            "Always in this folder",
                                            Btn::Outline,
                                            cx.listener(move |s, _, _, cx| {
                                                s.answer(
                                                    c.clone(),
                                                    true,
                                                    Some(Decision::Folder),
                                                    cx,
                                                )
                                            }),
                                        ))
                                    })
                                    .child(button(
                                        &th2,
                                        format!("n-no-{id}"),
                                        "No",
                                        Btn::Ghost,
                                        cx.listener(move |s, _, _, cx| {
                                            s.answer(b.clone(), false, None, cx)
                                        }),
                                    )),
                            )
                        })
                })),
        )
    }

    /// The chat to continue: the newest one not archived.
    fn last_chat(&self) -> Option<&ChatEntry> {
        (self.chats.iter()).find(|c| !self.prefs.archived.contains(&c.id))
    }

    fn continue_card(&self, th: &Theme, cx: &mut Context<Self>) -> Option<Div> {
        let c = self.last_chat()?;
        let id = c.id.clone();
        let last = self.threads.get(&c.id).and_then(|t| {
            t.items.iter().rev().find_map(|i| match i {
                Item::Text { text, .. } => logic::md_blocks(text).into_iter().find_map(|b| {
                    if let Block::Para(l) = b {
                        Some(
                            logic::spans(&l.join(" "))
                                .into_iter()
                                .map(|(s, _)| s)
                                .collect::<String>(),
                        )
                    } else {
                        None
                    }
                }),
                _ => None,
            })
        });
        Some(
            card(th)
                .child(eyebrow(th, "Continue"))
                .child(serif(c.title.clone(), 25.))
                .children(last.filter(|_| self.prefs.advanced).map(|l| {
                    lines(3., 21.)
                        .text_size(u(14.))
                        .text_color(th.ink2)
                        .child(format!("“…{}”", logic::clip(&l, 140)))
                }))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(u(12.))
                        .child(button(
                            th,
                            "continue",
                            "Open chat",
                            Btn::Primary,
                            cx.listener(move |s, _, _, cx| s.open_chat(id.clone(), cx)),
                        ))
                        .child(
                            div()
                                .text_size(u(13.))
                                .text_color(th.ink3)
                                .child(logic::ago(c.updated_at, now_ms())),
                        ),
                ),
        )
    }

    /// This computer's health and GPU memory.
    pub fn computer_card(&self, th: &Theme) -> Div {
        let (title, color) = match (self.failed.is_some(), self.st.health) {
            (true, _) | (_, Health::Failed) => ("Stopped", th.lose),
            (_, Health::Loading) => ("Loading a model", th.ink),
            (_, Health::Ready) => ("Healthy", th.ink),
            (_, Health::Empty) => ("No model loaded", th.ink2),
        };
        let total = self.gpu_bytes();
        let s = self.last.as_ref();
        let (weights, chats, used) = logic::memory_split(
            s.map_or(0, |s| s.weights_bytes),
            s.map_or(0, |s| s.kv_total_bytes),
            s.and_then(|s| s.gpu_used_bytes),
        );
        card(th)
            .child(eyebrow(th, "This computer"))
            .child(serif(title, 27.).text_color(color))
            .child(
                div()
                    .text_size(u(13.5))
                    .text_color(th.ink2)
                    .child(match total {
                        Some(t) => format!(
                            "GPU memory · {} of {}",
                            logic::gb(used).trim_end_matches(" GB"),
                            logic::gb(t)
                        ),
                        None if self.st.device.is_empty() => "Running on the CPU".into(),
                        None => self.st.device.clone(),
                    }),
            )
            .when_some(total, |d, t| {
                let f = |b: u64| b as f32 / t as f32;
                d.child(bar(
                    th,
                    &[(f(weights), th.accent.into()), (f(chats), th.sun.into())],
                    8.,
                ))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(u(14.))
                        .text_size(u(12.5))
                        .text_color(th.ink2)
                        .child(legend(
                            th.accent,
                            format!("Weights {:.1}", weights as f64 / logic::GIB),
                        ))
                        // No "Chats 0.0" for a model that leaves the chats no share of the
                        // measure (`logic::memory_split`).
                        .when(chats > 0, |d| {
                            d.child(legend(
                                th.sun,
                                format!("Chats {:.1}", chats as f64 / logic::GIB),
                            ))
                        })
                        .child(legend(
                            th.sunk,
                            format!("Free {:.1}", t.saturating_sub(used) as f64 / logic::GIB),
                        )),
                )
            })
    }

    fn chats_page(&self, th: &Theme, cx: &mut Context<Self>) -> Div {
        let th2 = *th;
        let (shown, archived) =
            logic::arrange(&self.chats, &self.prefs.pinned, &self.prefs.archived);
        let row = |c: &ChatEntry, cx: &mut Context<Self>| {
            let id = c.id.clone();
            div()
                .id(gpui::ElementId::Name(format!("chat-{}", c.id).into()))
                .flex()
                .items_center()
                .gap(u(14.))
                .px(u(16.))
                .py(u(12.))
                .rounded(u(10.))
                .cursor_pointer()
                .hover(move |s| s.bg(th2.sunk))
                .on_mouse_down(
                    MouseButton::Right,
                    self.chat_menu_on_right(&c.id, "chats", cx),
                )
                .on_click(cx.listener(move |s, _, _, cx| s.open_chat(id.clone(), cx)))
                .child(icon("chat", 16., th2.ink3))
                .child(self.chat_name(&th2, c, "chats", 14.5, cx))
                .child(div().text_size(u(12.5)).text_color(th2.ink3).child(format!(
                    "{} · {}",
                    if c.turns == 1 {
                        "1 turn".into()
                    } else {
                        format!("{} turns", c.turns)
                    },
                    logic::ago(c.updated_at, now_ms())
                )))
                .child(self.chat_menu(&th2, &c.id, "chats", cx))
        };
        let mut list = card(th).mx(u(40.)).mt(u(32.)).p(u(8.)).gap(u(0.));
        if self.chats.is_empty() {
            list = list.p(u(24.)).child(
                div()
                    .text_color(th.ink2)
                    .child("No chats yet. Ask something on Home to start one."),
            );
        }
        for c in shown {
            list = list.child(row(c, cx));
        }
        if !archived.is_empty() {
            list = list.child(eyebrow(th, "Archived").px(u(16.)).pt(u(18.)).pb(u(4.)));
            for c in archived {
                list = list.child(row(c, cx).opacity(0.75));
            }
        }
        list
    }

    /// A chat's name in its row: a pin before a pinned one's, and the field while it is renamed.
    fn chat_name(
        &self,
        th: &Theme,
        c: &ChatEntry,
        place: &'static str,
        size: f32,
        cx: &mut Context<Self>,
    ) -> Div {
        let pinned = self.prefs.pinned.contains(&c.id);
        div()
            .flex_1()
            .min_w_0()
            .flex()
            .items_center()
            .gap(u(6.))
            .when(pinned, |d| d.child(icon("pin", 12., th.ink3)))
            .child(if self.renaming == Some((place, c.id.clone())) {
                div()
                    .id("rename")
                    .flex_1()
                    .min_w_0()
                    .px(u(8.))
                    .py(u(2.))
                    .rounded(u(6.))
                    .border_1()
                    .border_color(th.accent)
                    .bg(th.card)
                    .text_size(u(size))
                    // A click in the field stays there; one anywhere else keeps the new name.
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .on_mouse_down_out(cx.listener(|s, _, _, cx| s.save_rename(cx)))
                    .child(self.rename_in.clone())
                    .into_any_element()
            } else {
                div()
                    .flex_1()
                    .min_w_0()
                    .cut()
                    .text_size(u(size))
                    .child(c.title.clone())
                    .into_any_element()
            })
    }

    /// The "..." on a chat's row and, once pressed, its menu: pin, rename, archive, delete.
    /// `place`: the list the row is in; in "recent" the "..." shows only on the row's hover.
    fn chat_menu(&self, th: &Theme, id: &str, place: &'static str, cx: &mut Context<Self>) -> Div {
        let th2 = *th;
        let group = (place == "recent").then_some("recent-row");
        let open = self.menu == Some((place, id.to_owned()));
        let pinned = self.prefs.pinned.iter().any(|p| p == id);
        let archived = self.prefs.archived.iter().any(|p| p == id);
        let armed = self.armed.as_deref() == Some(id);
        let item = |key: &str, ic: &'static str, label: &str, danger: bool, f: Box<MenuAct>| {
            let c = if danger { th2.lose } else { th2.ink };
            div()
                .id(gpui::ElementId::Name(format!("{key}-{id}").into()))
                .flex()
                .items_center()
                .gap(u(10.))
                .px(u(10.))
                .py(u(7.))
                .rounded(u(7.))
                .text_size(u(13.5))
                .text_color(c)
                .cursor_pointer()
                .hover(move |s| s.bg(th2.sunk))
                .child(icon(ic, 15., c))
                .child(label.to_owned())
                .on_click(cx.listener(move |s, e, w, cx| {
                    cx.stop_propagation();
                    f(s, e, w, cx);
                    cx.notify()
                }))
        };
        let (a, b, c, d) = (id.to_owned(), id.to_owned(), id.to_owned(), id.to_owned());
        let menu = div()
            .id(gpui::ElementId::Name(format!("menu-{id}").into()))
            .occlude()
            .w(u(200.))
            .mt(u(4.))
            .p(u(5.))
            .flex()
            .flex_col()
            .rounded(u(10.))
            .bg(th.card)
            .border_1()
            .border_color(th.line)
            .shadow_lg()
            .on_mouse_down_out(cx.listener(|s, _, _, cx| {
                s.menu = None;
                s.armed = None;
                cx.notify()
            }))
            .child(item(
                "pin",
                "pin",
                if pinned { "Unpin" } else { "Pin" },
                false,
                Box::new(move |s, _, _, _| {
                    s.menu = None;
                    s.toggle_pin(&a)
                }),
            ))
            .child(item(
                "rename",
                "rename",
                "Rename",
                false,
                Box::new(move |s, _, w, cx| {
                    s.menu = None;
                    s.start_rename(place, b.clone(), w, cx)
                }),
            ))
            .child(item(
                "archive",
                "archive",
                if archived { "Unarchive" } else { "Archive" },
                false,
                Box::new(move |s, _, _, _| {
                    s.menu = None;
                    s.toggle_archive(&c)
                }),
            ))
            .child(item(
                "delete",
                "trash",
                if armed {
                    "Click again to delete"
                } else {
                    "Delete"
                },
                true,
                Box::new(move |s, e, _, cx| s.delete_clicked(&d, e, cx)),
            ));
        let idc = id.to_owned();
        div()
            .relative()
            .flex_none()
            // On hover only, it lies over the name's end instead of taking its room.
            .when(group.is_some(), |d| d.absolute().right(u(4.)))
            .child(
                div()
                    .id(gpui::ElementId::Name(format!("more-{id}").into()))
                    .when(group.is_some(), |d| d.bg(th.cur))
                    .size(u(26.))
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(u(7.))
                    .cursor_pointer()
                    .when_some(group.filter(|_| !open), |d, g| {
                        d.opacity(0.).group_hover(g, |s| s.opacity(1.))
                    })
                    .when(open, |d| d.bg(th.sunk))
                    .hover(move |s| s.bg(th2.sunk))
                    .child(icon("more", 16., th.ink2))
                    // Opens on mouse down, as "+ Attach" does: the menu's mouse-down-out closes it.
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |s, _, _, cx| {
                            if !open {
                                s.armed = None;
                                s.menu = Some((place, idc.clone()));
                                cx.notify()
                            }
                        }),
                    )
                    // The row's own click opens the chat.
                    .on_click(|_, _, cx| cx.stop_propagation()),
            )
            .when(open, |d| {
                d.child(
                    div().absolute().top_full().right_0().child(
                        gpui::deferred(
                            gpui::anchored()
                                .anchor(gpui::Corner::TopRight)
                                .snap_to_window_with_margin(px(8.))
                                .child(menu),
                        )
                        .with_priority(1),
                    ),
                )
            })
    }

    /// Right-clicking a chat's row in `place` opens the row's "..." menu, as the "..." does. A row
    /// whose name is being edited keeps the text field's own right-click menu.
    fn chat_menu_on_right(
        &self,
        id: &str,
        place: &'static str,
        cx: &mut Context<Self>,
    ) -> impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static {
        let id = id.to_owned();
        cx.listener(move |s, _: &MouseDownEvent, _, cx| {
            if s.renaming
                .as_ref()
                .is_some_and(|(p, r)| *p == place && *r == id)
            {
                return;
            }
            cx.stop_propagation();
            s.armed = None;
            s.menu = Some((place, id.clone()));
            cx.notify()
        })
    }

    /// The chat's right-click menu at `at`: Copy the selection, and Copy message for the message
    /// at `item` (a question or a reply).
    fn ctx_menu(
        &self,
        th: &Theme,
        at: Point<Pixels>,
        item: Option<usize>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        use crate::context_menu::{card, row};
        let picked = self.sel.copied();
        let message = item
            .and_then(|i| self.threads.get(self.open.as_ref()?)?.items.get(i))
            .and_then(|it| match it {
                Item::User { text, .. }
                | Item::Text { text, .. }
                | Item::Reasoning { text, .. } => Some(text.clone()),
                _ => None,
            });
        // Each row copies its text; a row with none is greyed.
        let copy = |id, label, text: Option<String>| {
            row(th, id, label, text.is_some()).when_some(text, |d, t| {
                d.on_click(cx.listener(move |s, _, _, cx| {
                    cx.stop_propagation();
                    cx.write_to_clipboard(ClipboardItem::new_string(t.clone()));
                    s.ctx = None;
                    cx.notify()
                }))
            })
        };
        let rows = [
            Some(copy("chat-copy", "Copy", picked)),
            (message.is_some()).then(|| copy("chat-copy-message", "Copy message", message)),
        ];
        let card = card(th)
            .on_mouse_down_out(cx.listener(|s, _, _, cx| {
                s.ctx = None;
                cx.notify()
            }))
            .children(rows.into_iter().flatten());
        crate::context_menu::at(at, card)
    }

    /// Pins chat `id` to the top of the lists (out of the archive), or unpins it.
    fn toggle_pin(&mut self, id: &str) {
        toggle(&mut self.prefs.pinned, id);
        self.prefs.archived.retain(|a| a != id);
        self.save_prefs();
    }

    /// Archives chat `id`, kept but out of Recent, or brings it back.
    fn toggle_archive(&mut self, id: &str) {
        toggle(&mut self.prefs.archived, id);
        self.prefs.pinned.retain(|a| a != id);
        self.save_prefs();
    }

    fn start_rename(
        &mut self,
        place: &'static str,
        id: String,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let title = self
            .chats
            .iter()
            .find(|c| c.id == id)
            .map_or(String::new(), |c| c.title.clone());
        self.rename_in.update(cx, |i, cx| i.set_text(&title, cx));
        w.focus(&self.rename_in.focus_handle(cx));
        self.renaming = Some((place, id));
    }

    /// The name in `rename_in` becomes the chat's; an empty or unchanged one changes nothing.
    fn save_rename(&mut self, cx: &mut Context<Self>) {
        let Some((_, id)) = self.renaming.take() else {
            return;
        };
        let title = self.rename_in.read(cx).text.trim().to_owned();
        cx.notify();
        if title.is_empty() || self.chats.iter().any(|c| c.id == id && c.title == title) {
            return;
        }
        self.call(
            cx,
            move |c| c.rename_chat(&id, &title),
            |s, (), cx| {
                s.chats_rev += 1;
                s.reload_chats(cx);
            },
        );
    }

    /// A click on Delete in chat `id`'s menu: the second one deletes it.
    fn delete_clicked(&mut self, id: &str, e: &gpui::ClickEvent, cx: &mut Context<Self>) {
        if !crate::pages::confirmed(self, id, e) {
            return;
        }
        self.menu = None;
        // Its file's unsaved edit would be left with no chat.
        if self.open.as_deref() == Some(id) && self.file_unsaved(cx) {
            return;
        }
        self.delete_chat(id.to_owned(), cx)
    }

    fn delete_chat(&mut self, id: String, cx: &mut Context<Self>) {
        self.call(
            cx,
            move |c| c.delete_chat(&id).map(|()| id),
            |s, id, cx| {
                s.threads.remove(&id);
                s.after_load.retain(|w| w.0 != id);
                s.chats.retain(|c| c.id != id);
                // An unsaved edit beside the chat keeps its page, which shows the file alone
                // (`chat_page`) until the edit is saved or discarded.
                if s.open.as_deref() == Some(id.as_str()) && s.set_open(None, cx) {
                    // The chat page has nothing to show without it: an empty page, no composer.
                    if s.page == Page::Chat {
                        s.go(Page::Home, cx);
                    }
                }
                s.drafts.remove(&Some(id.clone()));
                let before = s.prefs.pinned.len() + s.prefs.archived.len();
                s.prefs.pinned.retain(|p| *p != id);
                s.prefs.archived.retain(|p| *p != id);
                if s.prefs.pinned.len() + s.prefs.archived.len() != before {
                    s.save_prefs();
                }
            },
        );
    }

    fn chat_page(&self, th: &Theme, cx: &mut Context<Self>) -> Div {
        let Some(id) = self.open.clone() else {
            return div();
        };
        let Some(t) = self.threads.get(&id) else {
            // A chat deleted under an unsaved edit: its file stays until the edit ends.
            return (div().relative().size_full().flex().justify_end())
                .children(self.file_panel(th, cx));
        };
        // Decided each frame, before layout, so the view keeps up with any growth (text, steps, a
        // rewrap), not only the events that bring text; a reader who scrolled back keeps their place.
        if logic::at_end(
            f32::from(t.scroll.offset().y),
            f32::from(t.scroll.max_offset().height),
        ) {
            t.scroll.scroll_to_bottom();
        }
        let bg = fade(th.accent, 0.25);
        let th2 = *th;
        let mut col = div()
            .flex()
            .flex_col()
            .gap(u(18.))
            .px(u(40.))
            .pt(u(12.))
            .pb(u(20.))
            // At most 1000 wide by shrinking from a 1000 basis in the row below, not by
            // `w_full().max_w(..)`: taffy measures such a child's height at the unclamped width,
            // so on a chat wider than 1000 the text wrapped to fewer lines than it drew, the
            // scroll range came out short and a long chat's end stayed under the composer.
            .flex_basis(u(1000.))
            .min_w_0();
        // The tree opens the chat and scrolls with it: pinned at full size, it cut off the messages
        // under it. Once it scrolls out of sight, a banner stays at the top (`chat_sun`).
        // Kept small, the banner stays pinned from the start and the chat begins below it.
        let small = self.prefs.sun_small;
        if self.prefs.sun && small {
            col = col.pt(u(BANNER_H));
        } else if self.prefs.sun {
            col = col.child(self.chat_sun(th, t, SunForm::Big));
        }
        // ponytail: where the big tree ends as a constant (padding + 92 px); measure it if that layout changes.
        let away = self.prefs.sun && (small || t.scroll.offset().y < px(-110.));
        let crest = away
            && !small
            && logic::crest_pinned(
                t.live,
                f32::from(t.scroll.offset().y),
                f32::from(t.scroll.max_offset().height),
            );
        let n = t.items.len();
        // The reply whose sources the side panel lists: only it leaves its list out of the chat.
        let panel = (self.shows_side_panel())
            .then(|| t.items.iter().rposition(|i| matches!(i, Item::Text { .. })))
            .flatten();
        for (i, it) in t.items.iter().enumerate() {
            let last = i + 1 == n;
            // A reply's helpers read as its steps; the tree above shows them working.
            let as_steps;
            let it = match it {
                Item::Crew(c) => {
                    as_steps = Item::Steps(crate::crew::steps(c));
                    &as_steps
                }
                it => it,
            };
            col = col.child(match it {
                Item::User {
                    text,
                    files,
                    images,
                } => {
                    // The parts of files the message leads with show as chips, not as its text.
                    // A chip shows what the message carried, which the file may no longer hold.
                    let (quotes, typed) = crate::files::split_quotes(text);
                    let text = &typed.to_owned();
                    let open = (self.quote_open)
                        .and_then(|(at, n)| (at == i).then_some(n))
                        .filter(|n| *n < quotes.len());
                    let sent = open.map(|n| crate::files::quoted(&th2, i, &quotes[n], cx));
                    div()
                        .flex()
                        .flex_col()
                        .items_end()
                        .debug_selector(|| "sent".into())
                        .gap(u(8.))
                        .when(!quotes.is_empty(), |d| {
                            d.child(
                                div()
                                    .w_full()
                                    .flex()
                                    .flex_wrap()
                                    .justify_end()
                                    .gap(u(8.))
                                    .children(quotes.into_iter().enumerate().map(|(n, q)| {
                                        tag(&th2, q.label())
                                            .id(gpui::ElementId::Name(
                                                format!("quoted-{i}-{n}").into(),
                                            ))
                                            .cursor_pointer()
                                            .hover(move |s| s.border_color(th2.accent))
                                            .on_click(cx.listener(move |s, _, _, cx| {
                                                let this = Some((i, n));
                                                s.quote_open =
                                                    this.filter(|_| s.quote_open != this);
                                                cx.notify();
                                            }))
                                            .max_w_full()
                                            .truncate()
                                            .font_family("Figtree")
                                            .text_size(u(13.))
                                            .px(u(12.))
                                            .py(u(5.))
                                            .border_1()
                                            .border_color(if open == Some(n) {
                                                th2.accent
                                            } else {
                                                th2.line
                                            })
                                            .bg(th2.card)
                                    })),
                            )
                        })
                        .children(sent)
                        .when(!text.is_empty(), |d| {
                            d.child(
                                div()
                                    .max_w(u(620.))
                                    .px(u(18.))
                                    .py(u(11.))
                                    .rounded(u(14.))
                                    .bg(th2.sunk)
                                    .text_size(u(15.))
                                    .line_height(u(22.))
                                    .child(self.sel.text(
                                        (i, 0, 0),
                                        text.clone(),
                                        select::plain(text, font("Figtree"), th2.ink.into()),
                                        bg,
                                    )),
                            )
                        })
                        .when(!images.is_empty(), |d| {
                            d.child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .justify_end()
                                    .gap(u(6.))
                                    .children(images.iter().map(|p| self.pic_el(&th2, p))),
                            )
                        })
                        .when(!files.is_empty(), |d| {
                            d.child(
                                div()
                                    .w_full()
                                    .flex()
                                    .flex_wrap()
                                    .justify_end()
                                    .gap(u(8.))
                                    .children(files.iter().enumerate().map(|(n, f)| {
                                        let to = f.clone();
                                        tag(&th2, logic::base_name(f).to_owned())
                                            .id(gpui::ElementId::Name(
                                                format!("sent-{i}-{n}").into(),
                                            ))
                                            .cursor_pointer()
                                            .hover(move |s| s.border_color(th2.accent))
                                            .on_click(cx.listener(move |s, _, _, cx| {
                                                s.open_file(to.clone(), cx)
                                            }))
                                            .max_w_full()
                                            .truncate()
                                            .font_family("Figtree")
                                            .text_size(u(13.))
                                            .px(u(12.))
                                            .py(u(5.))
                                            .border_1()
                                            .border_color(th2.line)
                                            .bg(th2.card)
                                    })),
                            )
                        })
                }
                Item::Steps(steps) => {
                    let head = i == 0
                        || !matches!(
                            t.items[i - 1],
                            Item::Steps(_) | Item::Text { .. } | Item::Reasoning { .. }
                        )
                        || matches!(t.items[i - 1], Item::User { .. });
                    div()
                        .flex()
                        .flex_col()
                        .gap(u(8.))
                        .when(head, |d| d.child(self.who(th, t, last)))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(u(5.))
                                .ml(u(4.))
                                .pl(u(16.))
                                .border_l_2()
                                .border_color(th.line)
                                .children(
                                    (steps.iter().enumerate())
                                        .map(|(n, s)| step_row(&th2, &self.sel, (i, n), s)),
                                )
                                .when(last && t.progress.is_some(), |d| {
                                    d.child(div().text_size(u(13.5)).text_color(th2.ink3).child(
                                        self.sel.styled(
                                            (i, steps.len(), 0),
                                            t.progress.clone().unwrap_or_default(),
                                        ),
                                    ))
                                }),
                        )
                        // What these steps wrote, to open beside the chat.
                        .children(
                            (crate::files::written_in(steps).into_iter().enumerate())
                                .map(|(n, p)| self.file_card(th, format!("wrote-{i}-{n}"), p, cx)),
                        )
                }
                Item::Text { text, cut } => {
                    let head = i == 0 || matches!(t.items[i - 1], Item::User { .. });
                    let copy = logic::without_checks(text).into_owned();
                    // The answer stays as written; each cite it makes is a button below it.
                    let cited = t.cites.get(&i).cloned().unwrap_or_default();
                    div()
                        .flex()
                        .flex_col()
                        .gap(u(10.))
                        .when(head, |d| d.child(self.who(th, t, last)))
                        .child(if panel == Some(i) {
                            markdown(th, &self.sel, i, &logic::without_sources(text))
                        } else {
                            markdown(th, &self.sel, i, &logic::without_checks(text))
                        })
                        .when(!cited.is_empty(), |d| {
                            d.child(div().flex().flex_wrap().gap(u(8.)).children(
                                cited.into_iter().enumerate().map(|(n, c)| {
                                    let (th2, missing, checked) = (*th, c.missing, c.checked);
                                    pill(
                                        th,
                                        format!("cite-{i}-{n}"),
                                        c.label.clone(),
                                        false,
                                        cx.listener(move |s, _, _, cx| {
                                            s.docview = Some(DocView {
                                                title: c.title.clone(),
                                                page: c.page.clone(),
                                                hit: c.hit.clone(),
                                            });
                                            cx.notify();
                                        }),
                                    )
                                    .when(missing, |d| {
                                        d.text_color(th2.lose).border_color(th2.lose)
                                    })
                                    .when(checked, |d| d.border_color(th2.keep))
                                }),
                            ))
                        })
                        .child(
                            div()
                                .flex()
                                .gap(u(12.))
                                .text_size(u(12.5))
                                .text_color(th.ink3)
                                .when(*cut, |d| d.child("Stopped"))
                                .when_some(
                                    t.docs.first_word.clone().filter(|_| last && !t.live),
                                    |d, w| d.child(w),
                                )
                                .when(!(last && t.live), |d| {
                                    d.child(
                                        div()
                                            .id(gpui::ElementId::Name(format!("copy-{i}").into()))
                                            .flex()
                                            .items_center()
                                            .gap(u(4.))
                                            .cursor_pointer()
                                            .child(icon("copy", 12., th2.ink3))
                                            .child("Copy")
                                            .on_click(move |_, _, cx| {
                                                cx.write_to_clipboard(ClipboardItem::new_string(
                                                    copy.clone(),
                                                ))
                                            }),
                                    )
                                }),
                        )
                }
                // The app speaking, not the agent: a gold rule and tint, no bubble.
                Item::Notice(n) => div()
                    .text_size(u(13.))
                    .text_color(th.ink2)
                    .px(u(12.))
                    .py(u(7.))
                    .border_l_2()
                    .border_color(th.gold)
                    .bg(fade(th.gold, 0.10))
                    .child(self.sel.styled((i, 0, 0), n.clone()))
                    // How far what it speaks of is: a long chat's summary shows no step.
                    .when(last && t.progress.is_some(), |d| {
                        d.child(
                            div().text_color(th2.ink3).child(
                                self.sel
                                    .styled((i, 1, 0), t.progress.clone().unwrap_or_default()),
                            ),
                        )
                    }),
                Item::Error(e) => div()
                    .text_size(u(13.5))
                    .text_color(th.lose)
                    .px(u(14.))
                    .py(u(8.))
                    .rounded(u(9.))
                    .border_1()
                    .border_color(fade(th.lose, 0.4))
                    .child(self.sel.styled((i, 0, 0), e.clone())),
                Item::Saved {
                    receipt,
                    line,
                    again,
                } => {
                    let r = receipt.clone();
                    div()
                        .flex()
                        .items_center()
                        .gap(u(10.))
                        .text_size(u(13.))
                        .text_color(th.ink2)
                        .child(icon("memory", 14., th.ink3))
                        // min_w 0: a long fact ran past the window instead of wrapping.
                        .child(
                            self.sel
                                .styled(
                                    (i, 0, 0),
                                    format!(
                                        "{} “{}”",
                                        if receipt.old.is_some() {
                                            "Updated in memory:"
                                        } else {
                                            "Saved to memory:"
                                        },
                                        logic::fact_sentence(&receipt.text)
                                    ),
                                )
                                .flex_1()
                                .min_w_0(),
                        )
                        .when_some(line.clone(), |d, l| {
                            d.child(self.sel.styled((i, 0, 1), l).min_w_0().text_color(th2.ink3))
                        })
                        .when(line.is_none() || *again, |d| {
                            d.child(
                                div()
                                    .id(gpui::ElementId::Name(format!("undo-{i}").into()))
                                    .cursor_pointer()
                                    .text_color(th2.accent)
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child("Undo")
                                    .on_click(
                                        cx.listener(move |s, _, _, cx| s.call_undo(r.clone(), cx)),
                                    ),
                            )
                        })
                }
                Item::Packet(p) => self.packet_el(th, &id, i, p, cx),
                // Apart from the answer, in muted type: open while the model thinks, so the wait
                // shows its work, then one line until a click opens it.
                Item::Reasoning { text, open } => {
                    let head = i == 0 || matches!(t.items[i - 1], Item::User { .. });
                    let thinking = last && t.live;
                    let (open, tid) = (*open || thinking, id.clone());
                    div()
                        .flex()
                        .flex_col()
                        .gap(u(8.))
                        .when(head, |d| d.child(self.who(th, t, last)))
                        .child(
                            div()
                                .id(gpui::ElementId::Name(format!("reason-{i}").into()))
                                .flex()
                                .items_center()
                                .gap(u(6.))
                                .text_size(u(13.))
                                .text_color(th.ink3)
                                .cursor_pointer()
                                .child(icon(if open { "up" } else { "down" }, 12., th.ink3))
                                .child(if thinking { "Thinking…" } else { "Reasoning" })
                                .on_click(cx.listener(move |s, _, _, cx| {
                                    if let Some(Item::Reasoning { open, .. }) =
                                        (s.threads.get_mut(&tid)).and_then(|t| t.items.get_mut(i))
                                    {
                                        *open = !*open;
                                    }
                                    cx.notify();
                                })),
                        )
                        .when(open, |d| {
                            d.child(
                                div()
                                    .ml(u(4.))
                                    .pl(u(16.))
                                    .border_l_2()
                                    .border_color(th.line)
                                    .text_size(u(13.))
                                    .line_height(u(20.))
                                    .text_color(th.ink3)
                                    .child(self.sel.styled((i, 0, 0), text.trim().to_owned())),
                            )
                        })
                }
                Item::Crew(_) => unreachable!("read as steps above"),
            });
        }
        let ask = t
            .ask
            .clone()
            .filter(|a| !matches!(a, Ask::Packet))
            .map(|a| self.ask_card(th, &id, t, &a, cx));
        div()
            .relative()
            .flex()
            .size_full()
            .min_h_0()
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .min_h_0()
                    .child(selects(
                        div()
                            .id("thread")
                            .flex_1()
                            .min_h_0()
                            .overflow_y_scroll()
                            .track_scroll(&t.scroll)
                            // A scroll repaints the list, not this view: `away` needs a render.
                            .on_scroll_wheel(cx.listener(|_, _, _, cx| cx.notify()))
                            // The selection stays: the menu copies it, or the message under it.
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                                    s.ctx = Some((e.position, s.sel.item_at(e.position)));
                                    cx.notify();
                                }),
                            )
                            .flex()
                            .justify_center()
                            .items_start()
                            .child(col),
                        cx,
                    ))
                    // Once the tree scrolls away, a banner holds its place.
                    .when(away && !crest, |d| {
                        d.child(
                            div()
                                .absolute()
                                .top_0()
                                .left_0()
                                .right_0()
                                .child(self.chat_sun(th, t, SunForm::Banner))
                                .child(soft_edge(th, 28.))
                                .child(self.sun_size_toggle(th, BANNER_H, cx)),
                        )
                    })
                    // Solid behind the crest however tall its helpers make it, then a short fade
                    // into the text.
                    .when(crest, |d| {
                        d.child(
                            div()
                                .absolute()
                                .top_0()
                                .left_0()
                                .right_0()
                                .child(
                                    div()
                                        .flex()
                                        .justify_center()
                                        .bg(th.app)
                                        .child(self.chat_sun(th, t, SunForm::Big)),
                                )
                                .child(soft_edge(th, 64.))
                                .child(self.sun_size_toggle(th, 44., cx)),
                        )
                    })
                    // Over the tree's banner or crest, level with its chevron.
                    .children(self.side_panel_toggle(
                        th,
                        if away && !crest { BANNER_H } else { 44. },
                        cx,
                    ))
                    // Capped at 1000 like the thread's column, and for the same reason: an ask
                    // or a tall composer under `max_w` was measured at the unclamped width.
                    .child(
                        div().flex().justify_center().px(u(40.)).pb(u(20.)).child(
                            div()
                                .flex_basis(u(1000.))
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(u(14.))
                                .children(ask.map(|a| a.w_full()))
                                .child(div().w_full().child(self.composer_el(th, cx))),
                        ),
                    ),
            )
            // Beside a narrow window's conversation the panel left it a third of the page.
            .when(self.shows_side_panel(), |d| {
                d.child(self.side_panel(th, t, cx))
            })
            // A file opened from the chat takes the panel's place, or lies over a narrow chat.
            .children(self.file_panel(th, cx))
    }

    /// Whether a chat shows the Advanced side panel: Advanced is on, the panel is not hidden
    /// (`prefs.side_panel`) and the window has room for it.
    fn shows_side_panel(&self) -> bool {
        self.prefs.advanced
            && self.prefs.side_panel
            && self.room >= SIDE_PANEL_ROOM
            && self.file.want.is_none()
    }

    /// Turns adaptive mode on or off (M-Alt-A and Settings), and says what that does.
    pub(crate) fn toggle_adaptive(&mut self, cx: &mut Context<Self>) {
        if !cfg!(target_os = "macos") {
            return;
        }
        let on = !self.st.adaptive.on;
        self.call(
            cx,
            move |c| c.set_adaptive(on),
            move |s, a, cx| {
                s.st.adaptive = a;
                // Whether a model fits depends on it.
                s.refresh(cx);
                if s.hf.searched {
                    s.hf_forget();
                    s.hf_search(cx);
                }
                s.say(if on {
                    "Adaptive mode is on. Larch uses only the memory your other apps do not need. Turn it off for full speed at any time."
                } else {
                    "Adaptive mode is off. Larch keeps its memory while you use other apps."
                });
            },
        );
    }

    /// Shows or hides the Advanced side panel, as its button, Settings and M-Alt-B do.
    fn toggle_side_panel(&mut self, cx: &mut Context<Self>) {
        if !self.prefs.advanced {
            return;
        }
        self.prefs.side_panel = !self.prefs.side_panel;
        self.save_prefs();
        cx.notify()
    }

    /// The chat's corner button that shows or hides the side panel, left of the tree's chevron
    /// and at its height (`top`); only with Advanced on and room for the panel.
    fn side_panel_toggle(
        &self,
        th: &Theme,
        top: f32,
        cx: &mut Context<Self>,
    ) -> Option<Stateful<Div>> {
        if !self.prefs.advanced || self.room < SIDE_PANEL_ROOM || self.file.want.is_some() {
            return None;
        }
        let th2 = *th;
        let on = self.prefs.side_panel;
        Some(
            div()
                .id("side-panel-toggle")
                .absolute()
                .top(u(top / 2. - 13.))
                .right(u(48.))
                .size(u(26.))
                .flex()
                .items_center()
                .justify_center()
                .rounded(u(13.))
                .cursor_pointer()
                .when(on, |d| d.bg(th.sunk))
                .hover(move |s| s.bg(th2.sunk))
                .child(icon("panel", 15., if on { th.ink } else { th.ink2 }))
                .on_click(cx.listener(|s, _, _, cx| {
                    cx.stop_propagation();
                    s.toggle_side_panel(cx)
                })),
        )
    }

    /// The pinned tree's corner chevron: up keeps it a small banner, down shows it full size at the
    /// chat's top and while a run streams. It sits `top` px down, centred on the banner's line or
    /// the crest's first row.
    fn sun_size_toggle(&self, th: &Theme, top: f32, cx: &mut Context<Self>) -> Stateful<Div> {
        let small = self.prefs.sun_small;
        let th2 = *th;
        div()
            .id("sun-size")
            .absolute()
            .top(u(top / 2. - 13.))
            .right(u(16.))
            .size(u(26.))
            .flex()
            .items_center()
            .justify_center()
            .rounded(u(13.))
            .cursor_pointer()
            .hover(move |s| s.bg(th2.sunk))
            .child(icon(if small { "down" } else { "shrink" }, 14., th.ink2))
            .on_click(cx.listener(|s, _, _, cx| {
                cx.stop_propagation();
                s.prefs.sun_small = !s.prefs.sun_small;
                s.save_prefs();
                cx.notify()
            }))
    }

    /// The assistant, large and centred above the chat, so its state reads at a glance: the tree,
    /// what it is doing and, while a tool runs, which one, in the `form` the scroll calls for.
    fn chat_sun(&self, th: &Theme, t: &Thread, form: SunForm) -> Div {
        let small = form != SunForm::Big;
        let m = t.crest(self.idle_mood());
        // The shared tree already animates this state; another state gets its own.
        let s = if self.sun.mood == m {
            self.sun
        } else {
            Tree::new(m)
        };
        let mut status = match m {
            Mood::Need => "Needs your answer".to_owned(),
            Mood::Write | Mood::Load | Mood::Rest => self.status_line(m),
            m => m.label().to_owned(),
        };
        let mut doing = t
            .items
            .last()
            .and_then(|i| match i {
                Item::Steps(s) => s.last().filter(|s| s.st == StepState::Run),
                _ => None,
            })
            .map(|s| s.now.clone())
            .filter(|n| t.live && !n.is_empty());
        let still = self.still() || !(t.live || t.ask.is_some());
        // While helpers run, the tree spawns and leads them, and says what it waits on.
        let crew = t.crew();
        if let Some(c) = crew {
            (status, doing) = crate::crew::status(c, still);
        }
        let size = match form {
            SunForm::Big => SUN_BIG,
            SunForm::Banner => 30.,
        };
        // The banner keeps one line: the helpers show in the crest, its status names them.
        let mark = match crew.filter(|_| form != SunForm::Banner) {
            Some(c) => crate::crew::crest(th, s, c, size, still),
            None => tree(s, size, 225., still, *th, th.app).into_any_element(),
        };
        let status = div()
            .flex_none()
            .text_size(u(if small { 14. } else { 15. }))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(if m == Mood::Need { th.eyebrow } else { th.ink })
            .child(status);
        let doing = doing.map(|d| {
            div()
                .min_w_0()
                .max_w(u(520.))
                .truncate()
                .text_size(u(if small { 12.5 } else { 13. }))
                .text_color(th.ink3)
                .child(d)
        });
        if form == SunForm::Banner {
            // A banner across the chat's top: one line, edge to edge, solid so text never shows
            // through it; its soft edge below fades into the text.
            return div()
                .flex()
                .items_center()
                .justify_center()
                .gap(u(10.))
                .w_full()
                .h(u(BANNER_H))
                .px(u(20.))
                .bg(th.app)
                .child(mark)
                .child(status)
                .children(doing);
        }
        div()
            .flex_none()
            .flex()
            .flex_col()
            .items_center()
            .gap(u(6.))
            .pt(u(8.))
            .pb(u(6.))
            .child(mark)
            .child(status)
            .children(doing)
    }

    /// A sent image in the thread, at most 220 by 160; a saved chat's shows once it is read.
    fn pic_el(&self, th: &Theme, p: &Pic) -> AnyElement {
        let image = match p {
            Pic::Live(i) => Some(Some(i.clone())),
            Pic::Saved(r) => self.pics.get(r).cloned(),
        };
        match image {
            Some(Some(i)) => img(i)
                .max_w(u(220.))
                .max_h(u(160.))
                .rounded(u(8.))
                .object_fit(ObjectFit::Contain)
                .into_any_element(),
            Some(None) => div()
                .text_size(u(12.))
                .text_color(th.ink3)
                .child("image unavailable")
                .into_any_element(),
            None => div()
                .w(u(220.))
                .h(u(120.))
                .rounded(u(8.))
                .bg(th.sunk)
                .into_any_element(),
        }
    }

    fn who(&self, th: &Theme, t: &Thread, last: bool) -> Div {
        let live = last && t.live;
        let what = match t.task {
            Some(Task::Research) => " · research",
            Some(Task::Web) => " · web",
            Some(Task::Docs) => " · documents",
            None => "",
        };
        div()
            .flex()
            .items_center()
            .gap(u(8.))
            .text_size(u(13.5))
            .text_color(th.ink3)
            .when(self.prefs.sun, |d| {
                d.child(tree(
                    if live {
                        self.sun
                    } else {
                        Tree::new(Mood::Ready)
                    },
                    22.,
                    180.,
                    // The tree above the chat moves; this one marks who wrote.
                    true,
                    *th,
                    th.app,
                ))
            })
            .child(format!("Assistant{what}"))
            .when(live, |d| {
                d.child(
                    div()
                        .text_color(th.ink2)
                        .child(format!("· {}", t.mood().label())),
                )
            })
    }

    fn ask_card(&self, th: &Theme, id: &str, t: &Thread, a: &Ask, cx: &mut Context<Self>) -> Div {
        let (q, _) = t.ask_line().unwrap_or_default();
        let (name, args, path, folder) = match a {
            Ask::Confirm { name, args } => (name.clone(), args.clone(), None, None),
            Ask::Code {
                name,
                args,
                path,
                folder,
            } => (name.clone(), args.clone(), path.clone(), folder.clone()),
            Ask::Packet => unreachable!("packets show their own card"),
        };
        // An MCP tool: every argument it is sent, whole, before the path or command a built-in
        // shows, so Allow never sends what the card left out.
        let lines = crate::mcp::call_lines(&name, &args);
        let outside = !lines.is_empty();
        let target = path
            .or_else(|| {
                args.get("path")
                    .or(args.get("command"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .filter(|_| !outside)
            .unwrap_or_default();
        let body = args
            .get("text")
            .or(args.get("content"))
            .or(args.get("new_text"))
            .and_then(Value::as_str)
            .map(|t| t.lines().count())
            .filter(|_| !outside);
        let code = matches!(a, Ask::Code { .. });
        let (yes, no, always) = (id.to_owned(), id.to_owned(), id.to_owned());
        let th2 = *th;
        let ask = |t: String| self.sel.label(select::ASK, t);
        let el = card(th)
            .p(u(24.))
            .shadow(shadow(th))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(u(10.))
                    .when(self.prefs.sun, |d| {
                        d.child(tree(self.sun, 30., 180., self.still(), *th, th.card))
                    })
                    .child(eyebrow(th, "Needs you")),
            )
            .child(serif_box(27.).child(ask(q)))
            .child(
                div()
                    .rounded(u(10.))
                    .bg(th.code_bg)
                    .text_color(th.code_ink)
                    .px(u(16.))
                    .py(u(12.))
                    .font_family("JetBrains Mono")
                    .text_size(u(12.5))
                    .line_height(u(19.))
                    .child(
                        div()
                            .flex()
                            .gap(u(16.))
                            .child(ask(name.clone()))
                            .child(ask(target.clone()).min_w_0()),
                    )
                    .when_some(body, |d, n| {
                        d.child(
                            div()
                                .pl(u(16. + 8. * name.len() as f32))
                                .child(ask(format!("+ {n} lines"))),
                        )
                    })
                    .when(outside, |d| {
                        d.child(
                            div()
                                .id(gpui::ElementId::Name(format!("ask-args-{id}").into()))
                                .max_h(u(240.))
                                .overflow_y_scroll()
                                .mt(u(6.))
                                .children(lines.into_iter().map(ask)),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .gap(u(8.))
                    .child(button(
                        th,
                        "ask-yes",
                        if name == "write_file" {
                            "Save"
                        } else {
                            "Allow"
                        },
                        Btn::Primary,
                        cx.listener(move |s, _, _, cx| s.answer(yes.clone(), true, None, cx)),
                    ))
                    .when(code, |d| {
                        d.child(button(
                            &th2,
                            "ask-always",
                            folder.as_ref().map_or("Always for this file".into(), |f| {
                                format!("Always in {f}")
                            }),
                            Btn::Outline,
                            cx.listener(move |s, _, _, cx| {
                                let dec = if matches!(
                                    s.threads.get(&always).and_then(|t| t.ask.as_ref()),
                                    Some(Ask::Code {
                                        folder: Some(_),
                                        ..
                                    })
                                ) {
                                    Decision::Folder
                                } else {
                                    Decision::File
                                };
                                s.answer(always.clone(), true, Some(dec), cx)
                            }),
                        ))
                    })
                    .child(button(
                        th,
                        "ask-no",
                        "No",
                        Btn::Ghost,
                        cx.listener(move |s, _, _, cx| s.answer(no.clone(), false, None, cx)),
                    )),
            );
        selects(el, cx)
    }

    /// The thread's item `i`: a code task's change, its words selectable.
    fn packet_el(&self, th: &Theme, id: &str, i: usize, p: &Packet, cx: &mut Context<Self>) -> Div {
        let sel = &self.sel;
        let th2 = *th;
        let tests = |t: &Option<Tests>| {
            t.as_ref().map_or("no tests".into(), |t| {
                if t.failed == 0 {
                    format!("{} passed", t.passed)
                } else {
                    format!("{} failed, {} passed", t.failed, t.passed)
                }
            })
        };
        let (yes, no) = (id.to_owned(), id.to_owned());
        let in_place = p.checkpoint.is_some();
        card(th)
            .child(eyebrow(th, "Change ready"))
            .child(serif_box(25.).child(sel.styled((i, 0, 0), p.title.clone())))
            .when(!p.body.is_empty(), |d| {
                d.child(
                    div()
                        .text_size(u(14.))
                        .text_color(th2.ink2)
                        .child(sel.styled((i, 1, 0), p.body.clone())),
                )
            })
            .child(
                div()
                    .flex()
                    .gap(u(18.))
                    .text_size(u(13.))
                    .text_color(th.ink2)
                    .flex_wrap()
                    .child(sel.styled((i, 2, 0), format!("Tests before: {}", tests(&p.before))))
                    .child(sel.styled((i, 2, 1), format!("after: {}", tests(&p.after))))
                    .child(sel.styled(
                        (i, 2, 2),
                        format!(
                            "{} file{}{}",
                            p.scope.len(),
                            if p.scope.len() == 1 { "" } else { "s" },
                            if p.outside > 0 {
                                format!(", {} outside what you allowed", p.outside)
                            } else {
                                String::new()
                            }
                        ),
                    )),
            )
            .when_some(
                p.stop
                    .clone()
                    .filter(|s| !s.starts_with("the model said it is done")),
                |d, s| {
                    d.child(
                        div()
                            .text_size(u(13.))
                            .text_color(th2.ink3)
                            .child(sel.styled((i, 3, 0), logic::stop_line(&s))),
                    )
                },
            )
            .child(
                div()
                    .id(gpui::ElementId::Name(format!("diff-{id}").into()))
                    .max_h(u(320.))
                    .overflow_y_scroll()
                    .rounded(u(10.))
                    .bg(th.code_bg)
                    .px(u(14.))
                    .py(u(10.))
                    .font_family("JetBrains Mono")
                    .text_size(u(12.))
                    .line_height(u(18.))
                    .children(
                        (logic::diff_lines(&p.diff, 400).into_iter().enumerate()).map(
                            move |(n, (k, l))| {
                                use logic::DiffKind::*;
                                let c: Hsla = match k {
                                    File => th2.sun.into(),
                                    Hunk => fade(th2.code_ink, 0.5),
                                    Add => gpui::rgb(0x8fd19e).into(),
                                    Del => gpui::rgb(0xf29ab8).into(),
                                    Same => fade(th2.code_ink, 0.85),
                                };
                                div()
                                    .text_color(c)
                                    .when(k == File, |d| {
                                        d.pt(u(6.)).font_weight(FontWeight::SEMIBOLD)
                                    })
                                    .child(sel.styled(
                                        (i, 4, n),
                                        if l.is_empty() { " ".into() } else { l },
                                    ))
                            },
                        ),
                    ),
            )
            .child(match p.decided {
                Some(true) => div()
                    .text_size(u(13.5))
                    .text_color(th.keep)
                    .child(if in_place { "Kept." } else { "Merged." }),
                Some(false) => div()
                    .text_size(u(13.5))
                    .text_color(th.ink3)
                    .child(if in_place { "Undone." } else { "Discarded." }),
                None => div()
                    .flex()
                    .gap(u(8.))
                    .child(button(
                        th,
                        format!("keep-{id}"),
                        if in_place { "Keep it" } else { "Merge it" },
                        Btn::Primary,
                        cx.listener(move |s, _, _, cx| s.answer(yes.clone(), true, None, cx)),
                    ))
                    .child(button(
                        th,
                        format!("drop-{id}"),
                        if in_place { "Undo it" } else { "Discard" },
                        Btn::Ghost,
                        cx.listener(move |s, _, _, cx| s.answer(no.clone(), false, None, cx)),
                    )),
            })
    }

    /// Scrolls the open chat so heading block `b` of item `i` sits just under the banner.
    fn jump(&mut self, (i, b): (usize, usize), w: &Window) {
        let Some(t) = self.open.as_ref().and_then(|id| self.threads.get(id)) else {
            return;
        };
        let Some(top) = self.sel.top((i, b, 0)) else {
            return;
        };
        let gap = u(if self.prefs.sun { BANNER_H + 16. } else { 12. }).to_pixels(w.rem_size());
        let o = t.scroll.offset();
        let mut y = o.y - (top - t.scroll.bounds().top()) + gap;
        // A jump is reading back: one that lands at a live chat's end would follow the run again
        // and pin the full tree over the heading, so it stops a pixel short and keeps the banner.
        let max = t.scroll.max_offset().height;
        if self.prefs.sun
            && !self.prefs.sun_small
            && logic::crest_pinned(t.live, f32::from(y), f32::from(max))
        {
            y = px(2.) - max;
        }
        t.scroll.set_offset(point(o.x, y));
    }

    fn side_panel(&self, th: &Theme, t: &Thread, cx: &mut Context<Self>) -> Stateful<Div> {
        let last = t.items.iter().rposition(|i| matches!(i, Item::Text { .. }));
        let text = match last.map(|i| &t.items[i]) {
            Some(Item::Text { text, .. }) => text.as_str(),
            _ => "",
        };
        let a = logic::parse_answer(text);
        // Beside this panel the chat shows the reply without its sources list, so its blocks are
        // counted the same way.
        let heads = logic::heading_blocks(&logic::without_sources(text), &a.sections);
        let stats = t.reply_stats(self.last.as_ref().map_or(0., |s| s.tok_s));
        let (mem, older) = logic::panel_facts(&self.facts);
        let th2 = *th;
        // Sources and sections stay links: a drag across one would open it on release.
        let sel = &self.sel;
        let side = |t: String| sel.label(select::SIDE, t);
        let head = |t: &str| eyebrow_box(&th2).child(side(t.to_uppercase()));
        // A file opens beside the chat, in this panel's place.
        let wrote: Vec<_> = (crate::files::chat_files(&t.items, &[]).into_iter()).collect();
        let file_row = |path: String| {
            div()
                .id(gpui::ElementId::Name(format!("file-{path}").into()))
                .py(u(7.))
                .border_b_1()
                .border_color(th2.line)
                .text_size(u(13.))
                .truncate()
                .cursor_pointer()
                .hover(move |s| s.text_color(th2.accent))
                .child(crate::files::middle(logic::base_name(&path), 34))
                .on_click(cx.listener(move |s, _, _, cx| s.open_file(path.clone(), cx)))
        };
        let panel = div()
            .id("side")
            .w(u(300.))
            .flex_none()
            .h_full()
            .overflow_y_scroll()
            .bg(th.side)
            .border_l_1()
            .border_color(th.line)
            .p(u(20.))
            .flex()
            .flex_col()
            .gap(u(12.))
            .when_some(stats, |d, s| {
                let stat = |v: String, l: &str| {
                    div()
                        .flex_1()
                        .flex()
                        .flex_col()
                        .pt(u(8.))
                        .border_t_1()
                        .border_color(th2.line)
                        .child(serif_box(30.).child(side(v)))
                        .child(
                            div()
                                .text_size(u(12.))
                                .text_color(th2.ink3)
                                .child(side(l.to_owned())),
                        )
                };
                d.child(head("This reply")).child(
                    div()
                        .flex()
                        .gap(u(12.))
                        .child(stat(format!("{:.0}", s.tok_s), "tok/s"))
                        .when(s.ttft_ms > 0., |d| {
                            d.child(stat(format!("{:.0}", s.ttft_ms), "ms first token"))
                        })
                        .when(s.ttft_ms > 0., |d| {
                            d.child(stat(format!("{:.0} %", s.reused * 100.), "reused"))
                        }),
                )
            })
            .when(!a.sources.is_empty() || !t.files.is_empty(), |d| {
                d.child(head("Sources").mt(u(10.)))
                    .children(a.sources.iter().map(|s| {
                        let url = s.url.clone();
                        div()
                            .id(gpui::ElementId::Name(format!("src-{}", s.n).into()))
                            .flex()
                            .gap(u(8.))
                            .py(u(7.))
                            .border_b_1()
                            .border_color(th2.line)
                            .text_size(u(13.))
                            .cursor_pointer()
                            .on_click(move |_, _, cx| cx.open_url(&url))
                            .child(
                                div()
                                    .text_color(th2.accent)
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(s.n.to_string()),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .child(s.title.clone())
                                    .when(!s.quote.is_empty(), |d| {
                                        d.child(
                                            lines(2., 19.).text_color(th2.ink3).child(format!(
                                                "“{}”",
                                                logic::plain_links(&s.quote)
                                            )),
                                        )
                                    }),
                            )
                    }))
                    .children(t.files.iter().map(|f| file_row(f.clone())))
            })
            .when(!wrote.is_empty(), |d| {
                d.child(head("Larch wrote").mt(u(10.)))
                    .children(wrote.into_iter().map(|f| file_row(f.path)))
            })
            .when(!a.papers.is_empty(), |d| {
                d.child(head("Papers read").mt(u(10.)))
                    .children(a.papers.iter().map(|p| {
                        div()
                            .flex()
                            .gap(u(8.))
                            .text_size(u(13.))
                            .child(
                                div()
                                    .text_color(th2.accent)
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(side(p.n.to_string())),
                            )
                            .child(
                                div()
                                    .min_w_0()
                                    .truncate()
                                    .child(side(logic::base_name(&p.file).to_owned())),
                            )
                            .when(p.cut, |d| {
                                d.child(side("· key parts".into()).text_color(th2.ink3))
                            })
                            .when(
                                a.sections
                                    .get(p.section)
                                    .is_some_and(|s| s.text.contains("Not read:")),
                                |d| d.child(side("· parts not read".into()).text_color(th2.lose)),
                            )
                    }))
            })
            .when(a.sections.len() > 1, |d| {
                d.child(head("In this answer").mt(u(10.))).children(
                    a.sections.iter().zip(heads).enumerate().map(|(n, (s, b))| {
                        div()
                            .id(gpui::ElementId::Name(format!("sec-{n}").into()))
                            .pl(u(10. * s.level.saturating_sub(1) as f32))
                            .text_size(u(13.))
                            .text_color(th2.ink2)
                            .when_some(last.zip(b), |d, key| {
                                d.cursor_pointer()
                                    .hover(move |s| s.text_color(th2.ink))
                                    .on_click(cx.listener(move |s, _, w, cx| {
                                        s.jump(key, w);
                                        cx.notify()
                                    }))
                            })
                            .child(s.title.clone())
                    }),
                )
            })
            .when(!a.warnings.is_empty(), |d| {
                d.child(head("Could not verify").mt(u(10.)))
                    .children(a.warnings.iter().map(|w| {
                        div()
                            .text_size(u(12.5))
                            .text_color(th2.ink2)
                            .child(side(w.clone()))
                    }))
            })
            .when(!mem.is_empty(), |d| {
                d.child(head("Memory").mt(u(10.)))
                    .children(mem.into_iter().map(|f| {
                        div()
                            .text_size(u(13.))
                            .text_color(th2.ink3)
                            // A saved fact is at most 240 bytes (`memory::remember`); one written
                            // by hand into its file may be longer.
                            .child(side(format!(
                                "“{}”",
                                logic::clip(logic::fact_sentence(&f.text), 240)
                            )))
                    }))
                    .when(older > 0, |d| {
                        d.child(
                            div()
                                .text_size(u(12.))
                                .text_color(th2.ink3)
                                .child(side(format!("{older} older in Settings, Memory"))),
                        )
                    })
            });
        selects(panel, cx)
    }
}

fn legend(c: Rgba, t: String) -> Div {
    div()
        .flex()
        .items_center()
        .gap(u(5.))
        .child(div().size(u(8.)).rounded(u(2.)).bg(c))
        .child(t)
}

/// Step `n` of the thread's item `i`, its words selectable.
fn step_row(th: &Theme, sel: &Selection, (i, n): (usize, usize), s: &Step) -> Div {
    let c: Hsla = match s.st {
        StepState::Run => th.sun.into(),
        StepState::Wait => th.accent.into(),
        StepState::Ok => th.keep.into(),
        StepState::Fail => th.lose.into(),
        StepState::No | StepState::Stop => th.ink3.into(),
    };
    // Drawn, not ●, ✓ and ✕: Figtree has none of them, and fallback fonts set them off centre.
    let mark = match s.st {
        StepState::Run | StepState::Wait => {
            div().size(u(7.)).rounded_full().bg(c).into_any_element()
        }
        StepState::Ok => icon("check", 12., c).into_any_element(),
        StepState::Fail => icon("x", 12., c).into_any_element(),
        StepState::No | StepState::Stop => div().child("–").into_any_element(),
    };
    // A declined call did nothing either: "Writing notes.md", not "Wrote notes.md".
    let unfinished = [
        StepState::Run,
        StepState::Wait,
        StepState::Fail,
        StepState::No,
    ];
    let text = if unfinished.contains(&s.st) {
        &s.now
    } else {
        &s.done
    };
    div()
        .flex()
        .items_center()
        .gap(u(8.))
        .text_size(u(14.))
        .text_color(th.ink2)
        .child(
            div()
                .flex_none()
                .w(u(12.))
                .flex()
                .justify_center()
                .text_color(c)
                .text_size(u(12.))
                .child(mark),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_wrap()
                .gap_x(u(8.))
                .child(sel.styled((i, n, 0), text.clone()).min_w_0())
                .when(s.count > 1, |d| {
                    d.child(
                        sel.styled((i, n, 1), format!("×{}", s.count))
                            .text_color(th.ink3),
                    )
                })
                // min_w 0: a failure's JSON has no space to wrap at, and ran past the window.
                .when(!s.sum.is_empty(), |d| {
                    d.child(
                        (sel.styled((i, n, 2), format!("· {}", s.sum)))
                            .min_w_0()
                            .text_color(th.ink3),
                    )
                })
                .when(s.st == StepState::Wait, |d| {
                    d.child(
                        sel.styled((i, n, 3), "· waiting for your OK")
                            .text_color(th.accent),
                    )
                }),
        )
}

impl Focusable for Ecl {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for Ecl {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let th = self.theme();
        if let Some(i) = self.focus_next.take() {
            window.focus(&i.focus_handle(cx));
        }
        // Every place registers its text again as it renders.
        self.sel.restart(fade(th.accent, 0.25));
        // Every field follows the theme, not only the composer.
        for i in [
            &self.composer,
            &self.task_goal,
            &self.task_done,
            &self.task_time,
            &self.search,
            &self.fact_in,
            &self.edit_in,
            &self.rename_in,
            &self.name_in,
            &self.calls_in,
            &self.port_in,
            &self.mcp_in,
            &self.knob_in,
            &self.mcpq_in,
            &self.mcp_name_in,
            &self.mcp_target_in,
            &self.mcp_paste_in,
            &self.adv.ctx_in,
            &self.adv.token_in,
            &self.adv.hub_in,
        ] {
            i.update(cx, |i, _| i.theme = th);
        }
        for (_, i) in &self.mcp.answers {
            i.update(cx, |i, _| i.theme = th);
        }
        for i in &self.task_steps {
            i.update(cx, |i, _| i.theme = th);
        }
        if let Some(i) = &self.file.editor {
            i.update(cx, |i, _| i.theme = crate::files::editor_theme(&th));
        }
        self.half = px(if cfg!(any(target_os = "windows", target_os = "linux")) {
            0.5 / window.scale_factor()
        } else {
            0.
        });
        window.set_rem_size(px(
            self.prefs.text_size as f32 * if self.prefs.compact { 0.94 } else { 1. }
        ));
        // `u` is a 14th of the rem; the sidebar is `SIDEBAR` of them.
        self.room =
            f32::from(window.viewport_size().width) * 14. / f32::from(window.rem_size()) - SIDEBAR;
        if self.shown != self.page {
            self.shown = self.page;
            // A page without the composer takes the focus back, so the shortcuts keep working.
            match self.page {
                Page::Home | Page::Chat => window.focus(&self.composer.focus_handle(cx)),
                // Its own focus, under which its keys (Tab, Enter) live.
                Page::Dashboard => window.focus(&self.dash_focus),
                _ => window.focus(&self.focus),
            }
        }
        // After the page's own focus: the welcome's field or the tour card takes the keys.
        if std::mem::take(&mut self.tour_refocus) {
            match self.tour {
                Some(crate::tour::At::Welcome) => window.focus(&self.name_in.focus_handle(cx)),
                Some(crate::tour::At::Stop(_)) => window.focus(&self.tour_focus),
                None => {}
            }
        }
        let m = self.mood(window, cx);
        if self
            .toast
            .as_ref()
            .is_some_and(|t| t.at.elapsed() < t.lasts())
        {
            // Toasts fade on their own: a frame a second is enough to take one down.
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(Duration::from_secs(1)).await;
                this.update(cx, |_, cx| cx.notify()).ok();
            })
            .detach();
        }
        let title: AnyElement = match self.page {
            Page::Chat => div()
                .text_size(u(15.))
                .font_weight(FontWeight::SEMIBOLD)
                .truncate()
                .child(
                    self.open
                        .as_ref()
                        .and_then(|id| self.threads.get(id))
                        .map_or("Chat".into(), |t| t.title.clone()),
                )
                .into_any_element(),
            Page::Models | Page::Engine => {
                crate::pages::models_tabs(self, &th, cx).into_any_element()
            }
            Page::Mcp | Page::Connect => crate::pages::tools_tabs(self, &th, cx).into_any_element(),
            Page::Tasks => crate::tasks::title(self, &th),
            Page::Settings => head(&th, "settings", "Settings").into_any_element(),
            p => NAV
                .iter()
                .find(|n| n.0 == p)
                .map_or(div(), |n| head(&th, n.1, n.2))
                .into_any_element(),
        };
        let mut extra: Vec<AnyElement> = Vec::new();
        // The sidebar's card says the same, so a narrow page drops these before they cut.
        if self.page == Page::Home && self.prefs.advanced && self.room >= 760. {
            if let Some(name) = self.model_name() {
                let quant = self
                    .models
                    .iter()
                    .find(|x| Some(&x.path) == self.st.model.as_ref())
                    .map(|x| x.quant.clone())
                    .unwrap_or_default();
                extra.push(
                    div()
                        .min_w_0()
                        .flex()
                        .items_center()
                        .gap(u(8.))
                        .px(u(14.))
                        .py(u(6.))
                        .rounded_full()
                        .border_1()
                        .border_color(th.line)
                        .bg(th.card)
                        .text_size(u(13.))
                        .child(div().flex_none().size(u(10.)).rounded_full().bg(th.sun))
                        .child(
                            div()
                                .min_w_0()
                                .truncate()
                                .child(format!("{name} · {quant}")),
                        )
                        .into_any_element(),
                );
            }
            if let Some(t) = self.gpu_bytes() {
                extra.push(
                    div()
                        .min_w_0()
                        .truncate()
                        .px(u(14.))
                        .py(u(6.))
                        .rounded_full()
                        .border_1()
                        .border_color(th.line)
                        .bg(th.card)
                        .text_size(u(13.))
                        .child(format!(
                            "{} · {}",
                            if self.st.device.is_empty() {
                                "GPU".into()
                            } else {
                                self.st.device.clone()
                            },
                            logic::gb(t).replace(".0 GB", " GB")
                        ))
                        .into_any_element(),
                );
            }
        }
        if self.page == Page::Chat
            && let Some(t) = self
                .open
                .as_ref()
                .and_then(|id| self.threads.get(id))
                .and_then(|t| t.task)
        {
            extra.push(
                tag(&th, format!("{t:?}"))
                    .font_family("Figtree")
                    .text_size(u(13.))
                    .px(u(14.))
                    .py(u(6.))
                    .bg(th.card)
                    .border_1()
                    .border_color(th.line)
                    .into_any_element(),
            );
        }
        if self.page == Page::Tasks {
            extra.extend(crate::tasks::chips(self, &th, cx));
        }
        let body: AnyElement = match self.page {
            Page::Home => div()
                .id("home")
                .size_full()
                .overflow_y_scroll()
                .pb(u(40.))
                .child(self.home(&th, cx))
                .into_any_element(),
            Page::Chats => div()
                .id("chats")
                .size_full()
                .overflow_y_scroll()
                .pb(u(40.))
                .child(self.chats_page(&th, cx))
                .into_any_element(),
            Page::Dashboard => crate::dashboard::page(self, &th, cx).into_any_element(),
            Page::Chat => self.chat_page(&th, cx).into_any_element(),
            Page::Tasks => crate::tasks::page(self, &th, cx).into_any_element(),
            Page::Models => crate::pages::models(self, &th, cx).into_any_element(),
            Page::Engine => crate::pages::engine(self, &th, cx).into_any_element(),
            Page::Mcp => crate::pages::mcp(self, &th, cx).into_any_element(),
            Page::Connect => crate::pages::connect(self, &th, cx).into_any_element(),
            Page::Settings => crate::pages::settings(self, &th, cx).into_any_element(),
        };
        let failed = self.failed.clone();
        div()
            .key_context("Ecl")
            .track_focus(&self.focus)
            .on_action(cx.listener(|s, _: &NewChat, w, cx| s.new_chat(w, cx)))
            .on_action(cx.listener(|s, _: &SaveFile, _, cx| s.save_file(false, cx)))
            // A quit with something to ask about asks first; any other goes on to the app's own
            // handler.
            .on_action(cx.listener(|s, _: &Quit, w, cx| {
                if s.asks_to_end(cx) {
                    s.ask_to_end("Quit", w, cx, |_, cx| cx.quit())
                } else {
                    cx.propagate()
                }
            }))
            .on_action(cx.listener(|s, _: &GoHome, _, cx| s.go(Page::Home, cx)))
            .on_action(cx.listener(|s, _: &GoDashboard, _, cx| s.go(Page::Dashboard, cx)))
            .on_action(cx.listener(|s, _: &GoChats, _, cx| s.go(Page::Chats, cx)))
            .on_action(cx.listener(|s, _: &GoTasks, _, cx| s.go(Page::Tasks, cx)))
            .on_action(cx.listener(|s, _: &GoModels, _, cx| s.go(Page::Models, cx)))
            .on_action(cx.listener(|s, _: &GoTools, _, cx| s.go(Page::Mcp, cx)))
            // A field's own Copy runs while it has the keys; this one, the chat's selection.
            .on_action(cx.listener(|s, _: &crate::input::Copy, _, cx| {
                if let Some(t) = s.file_copied().or_else(|| s.sel.copied()) {
                    cx.write_to_clipboard(ClipboardItem::new_string(t))
                }
            }))
            .on_action(cx.listener(|s, _: &GoSettings, _, cx| s.go(Page::Settings, cx)))
            .on_action(cx.listener(|s, _: &StopReply, _, cx| s.stop_reply(cx)))
            .on_action(cx.listener(|s, _: &ToggleSidePanel, _, cx| s.toggle_side_panel(cx)))
            .on_action(cx.listener(|s, _: &ToggleAdaptive, _, cx| s.toggle_adaptive(cx)))
            .on_action(
                cx.listener(|s, _: &FocusComposer, w, cx| w.focus(&s.composer.focus_handle(cx))),
            )
            .on_action(cx.listener(|s, _: &Dismiss, _, cx| {
                if s.tour.is_some() {
                    crate::tour::end(s, false, cx);
                }
                (s.popover, s.attach_menu) = (false, false);
                s.docview = None;
                s.dashboard.close();
                s.armed = None;
                s.editing = None;
                s.editing_knob = None;
                (s.menu, s.renaming, s.ctx) = (None, None, None);
                cx.notify()
            }))
            .relative()
            .size_full()
            .flex()
            .bg(th.app)
            .text_color(th.ink)
            .font_family("Figtree")
            .text_size(u(14.))
            .child(self.sidebar(&th, cx))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .flex()
                    .flex_col()
                    .child(self.topbar(&th, title, extra, m, cx))
                    // A flex column, not a block: taffy 0.9 lays a block's children out for real
                    // even when it only measures the block. A late measure here at content width
                    // outlived the real pass (served from cache), so the composer, ask cards and
                    // chat text kept that measure's width: the composer narrow and at the left.
                    .child(div().flex_1().min_h_0().flex().flex_col().child(body)),
            )
            .when(self.popover, |d| d.child(self.popover(&th, cx)))
            .children(self.docview_el(&th, cx))
            .when_some(self.ctx, |d, (at, item)| {
                d.child(self.ctx_menu(&th, at, item, cx))
            })
            .children(self.boot_el(&th, window, cx))
            .children(crate::tour::welcome_el(self, &th, cx))
            .children(self.toast_el(&th, cx))
            .when_some(failed, |d, f| d.child(self.failed_el(&th, &f, cx)))
    }
}

/// The × in the corner of an image in the composer, which takes it off the message.
fn img_off(th: &Theme, id: String) -> Stateful<Div> {
    div()
        .id(SharedString::from(id))
        .absolute()
        .top(u(3.))
        .right(u(3.))
        .size(u(20.))
        .rounded_full()
        .flex()
        .items_center()
        .justify_center()
        .bg(fade(th.ink, 0.65))
        .cursor_pointer()
        .child(icon("x", 12., th.app))
}

/// Adds `id` to `v`, or takes it out if there.
fn toggle(v: &mut Vec<String>, id: &str) {
    match v.iter().position(|x| x == id) {
        Some(i) => {
            v.remove(i);
        }
        None => v.push(id.to_owned()),
    }
}

/// What a chat menu item does.
type MenuAct = dyn Fn(&mut Ecl, &gpui::ClickEvent, &mut Window, &mut Context<Ecl>);

#[cfg(test)]
mod tests {
    use super::*;

    /// A chat's next reply shows the speed it is written at, not the last reply's numbers, and its
    /// own numbers once it ends.
    #[test]
    fn a_reply_being_written_shows_the_speed_now() {
        let mut t = Thread::new("Chat");
        assert!(t.reply_stats(12.).is_none());
        t.stats = Some(Stats {
            tok_s: 40.,
            ttft_ms: 900.,
            reused: 0.5,
        });
        t.live = true;
        let now = t
            .reply_stats(12.)
            .expect("a reply being written shows its speed");
        assert_eq!((now.tok_s, now.ttft_ms), (12., 0.));
        t.live = false;
        let ended = t
            .reply_stats(12.)
            .expect("an ended reply shows its numbers");
        assert_eq!((ended.tok_s, ended.ttft_ms), (40., 900.));
    }

    /// The tree leads the reply's helpers while any still runs, even once text follows them.
    #[test]
    fn the_sun_leads_helpers_until_the_last_one_ends() {
        let helper = |st| crate::crew::Helper {
            task: "a.pdf".into(),
            now: String::new(),
            st,
            frac: None,
        };
        let mut t = Thread::new("Chat");
        t.live = true;
        t.items = vec![
            Item::User {
                text: "go".into(),
                files: vec![],
                images: vec![],
            },
            Item::Crew(crate::crew::Crew::new(vec![
                helper(StepState::Ok),
                helper(StepState::No),
            ])),
            Item::Text {
                text: "So far".into(),
                cut: false,
            },
        ];
        assert!(t.crew().is_some());
        assert_eq!(t.mood(), Mood::Work);
        if let Item::Crew(c) = &mut t.items[1] {
            c.helpers[1].st = StepState::Ok;
        }
        assert!(t.crew().is_none());
        assert_eq!(t.mood(), Mood::Write);
    }

    /// An idle chat's crest says what the engine does while it loads or has no model; a chat at
    /// work says its own state.
    #[test]
    fn an_idle_chats_crest_says_the_engine_loads() {
        let mut t = Thread::new("Chat");
        assert_eq!(t.crest(None), Mood::Ready);
        assert_eq!(t.crest(Some(Mood::Load)), Mood::Load);
        assert_eq!(t.crest(Some(Mood::Rest)), Mood::Rest);
        t.live = true;
        assert_eq!(t.crest(Some(Mood::Load)), Mood::Think);
    }

    /// Home and the popover answer only what their line shows whole: a file write or a short
    /// command, not an outside call's arguments, a command cut to fit, or a change to keep.
    #[test]
    fn only_an_ask_its_line_shows_whole_is_answered_off_its_card() {
        let ask = |a: Ask| {
            let mut t = Thread::new("Chat");
            t.ask = Some(a);
            t.quick_answer()
        };
        let confirm = |name: &str, args: Value| Ask::Confirm {
            name: name.into(),
            args,
        };
        assert!(ask(confirm(
            "write_file",
            serde_json::json!({"path": "a.md"})
        )));
        assert!(ask(confirm(
            "bash",
            serde_json::json!({"command": "ls -la"})
        )));
        assert!(!ask(confirm(
            "bash",
            serde_json::json!({"command": "x".repeat(61)})
        )));
        assert!(!ask(confirm(
            "bash",
            serde_json::json!({"command": "a\nb"})
        )));
        assert!(!ask(confirm(
            "mail__send",
            serde_json::json!({"to": "someone@example.com"})
        )));
        assert!(!ask(Ask::Packet));
    }

    fn asked() -> Item {
        Item::User {
            text: "go".into(),
            files: vec![],
            images: vec![],
        }
    }

    fn crew_of(st: &[StepState]) -> Item {
        let helper = |&st| crate::crew::Helper {
            task: "a.pdf".into(),
            now: String::new(),
            st,
            frac: None,
        };
        Item::Crew(crate::crew::Crew::new(st.iter().map(helper).collect()))
    }

    fn states(it: &Item) -> Vec<StepState> {
        match it {
            Item::Crew(c) => c.helpers.iter().map(|h| h.st).collect(),
            Item::Steps(s) => s.iter().map(|s| s.st).collect(),
            _ => vec![],
        }
    }

    /// A call's result finds its step behind the helpers the call started: done, never left
    /// running for the turn's end to mark stopped.
    #[test]
    fn a_tool_result_finds_its_step_behind_the_replys_helpers() {
        let mut t = Thread::new("Chat");
        t.live = true;
        let step = Step {
            name: "read_papers".into(),
            args: serde_json::json!({"papers": ["a.pdf"]}),
            now: "Reading a.pdf".into(),
            done: "Read a.pdf".into(),
            sum: String::new(),
            st: StepState::Run,
            count: 1,
        };
        t.items = vec![asked(), Item::Steps(vec![step]), crew_of(&[StepState::Ok])];
        t.tool_result("read_papers".into(), "1 paper".into());
        assert_eq!(states(&t.items[1]), [StepState::Ok]);
    }

    /// A reply's searches run at once: their calls come together, then their results in the same
    /// order. Each result lands on its own search.
    #[test]
    fn searches_of_one_reply_get_their_own_results() {
        let step = |q: &str| Step {
            name: "web_answer".into(),
            args: serde_json::json!({ "question": q }),
            now: format!("Searching {q}"),
            done: format!("Searched {q}"),
            sum: String::new(),
            st: StepState::Run,
            count: 1,
        };
        let mut t = Thread::new("Chat");
        t.live = true;
        t.items = vec![
            asked(),
            Item::Steps(vec![step("a"), step("b"), step("c")]),
            crew_of(&[StepState::Ok]),
        ];
        for q in ["a", "b", "c"] {
            t.tool_result("web_answer".into(), format!("failed: {q}"));
        }
        let Item::Steps(steps) = &t.items[1] else {
            panic!("the searches are one group");
        };
        let shown: Vec<_> = (steps.iter())
            .map(|s| (s.args["question"].as_str().unwrap_or_default(), &*s.sum))
            .collect();
        assert_eq!(
            shown,
            [("a", "failed: a"), ("b", "failed: b"), ("c", "failed: c")]
        );
    }

    /// Allowed, a step runs and no longer says it waits for the user's OK; when the core refuses
    /// the answer, it waits again.
    #[gpui::test]
    fn an_allowed_step_runs(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = no_model(cx, "allowed", vec![]);
        let steps = |s: &Ecl| states(&s.threads["c"].items[1]);
        app.update_in(cx, |s, _, cx| {
            (s.prefs.notify, s.prefs.sound) = (false, false);
            let mut t = Thread::new("Chat");
            t.items = vec![asked()];
            s.threads.insert("c".into(), t);
            let args = serde_json::json!({"path": "/tmp/notes.md"});
            let name = || "write_file".to_owned();
            let call = ChatEvent::ToolCall {
                name: name(),
                args: args.clone(),
            };
            s.on_chat("c".into(), call, cx);
            s.on_chat("c".into(), ChatEvent::Confirm { name: name(), args }, cx);
            assert_eq!(steps(s), [StepState::Wait]);
            s.answer("c".into(), true, None, cx);
            assert_eq!(steps(s), [StepState::Run]);
            assert_eq!(s.threads["c"].mood(), Mood::Work);
        });
        // With no model loaded the core takes no answer.
        cx.run_until_parked();
        app.update_in(cx, |s, _, _| {
            assert!(s.threads["c"].ask.is_some());
            assert_eq!(steps(s), [StepState::Wait]);
        });
        std::fs::remove_dir_all(dir).ok();
    }

    /// A turn that ends (or is cancelled) stops its helpers still waiting or working; one that
    /// failed or finished keeps its state.
    #[test]
    fn a_turns_end_stops_its_open_helpers() {
        use StepState::*;
        let mut t = Thread::new("Chat");
        t.live = true;
        t.items = vec![asked(), crew_of(&[Fail, Run, No, Ok])];
        t.stop_open();
        assert_eq!(states(&t.items[1]), [Fail, Stop, Stop, Ok]);
    }

    /// An empty list keeps the reply's helpers: only a new turn's start says none.
    #[test]
    fn an_empty_helper_list_keeps_the_replys_crew() {
        let mut t = Thread::new("Chat");
        t.live = true;
        t.items = vec![asked(), crew_of(&[StepState::Run])];
        t.set_helpers(Vec::new());
        assert_eq!(states(&t.items[1]), [StepState::Run]);
    }

    /// Helpers first heard while the reply's text streams go before it: the text stays one block.
    #[test]
    fn a_first_helper_list_keeps_the_streaming_text_whole() {
        let mut t = Thread::new("Chat");
        t.live = true;
        let helpers = |st| match crew_of(&[st]) {
            Item::Crew(c) => c.helpers,
            _ => unreachable!("crew_of makes a crew"),
        };
        t.items = vec![asked()];
        t.delta("So *far".into());
        t.set_helpers(helpers(StepState::Run));
        t.delta(" so* good".into());
        t.set_helpers(helpers(StepState::Ok));
        assert!(
            matches!(&t.items[..], [Item::User { .. }, Item::Crew(_), Item::Text { text, .. }]
            if text == "So *far so* good")
        );
        assert_eq!(states(&t.items[1]), [StepState::Ok]);
    }

    /// A step's reasoning streams into one block above the answer it leads to, which stays one
    /// block too.
    #[test]
    fn reasoning_sits_above_its_answer() {
        let mut t = Thread::new("Chat");
        t.items = vec![asked()];
        t.reasoning("\n".into());
        t.reasoning("Wait, re-read".into());
        t.reasoning(" the table.".into());
        t.delta("PA26 and".into());
        t.delta(" PA27.".into());
        assert!(matches!(&t.items[..], [
            Item::User { .. },
            Item::Reasoning { text: r, open: false },
            Item::Text { text, .. },
        ] if r == "Wait, re-read the table." && text == "PA26 and PA27."));
    }

    /// A call a step's reasoning ends with is hidden only once it runs as the step after it: one
    /// the model never ran (it answered in words) stays shown.
    #[test]
    fn reasoning_hides_a_call_it_ends_with_only_when_it_ran() {
        let call = "<tool_call>\n<function=web_answer>\n<parameter=question>\nUS economy now\n</parameter>\n</function>\n</tool_call>";
        let reasoning = |t: &Thread| match &t.items[1] {
            Item::Reasoning { text, .. } => text.clone(),
            other => panic!("{other:?}"),
        };
        let mut t = Thread::new("Chat");
        t.items = vec![asked()];
        t.reasoning(format!("I should look.\n{call}"));
        t.delta("It is growing.".into());
        assert!(reasoning(&t).ends_with(call));
        let mut t = Thread::new("Chat");
        t.items = vec![asked()];
        t.reasoning(format!("I should look.\n{call}\n"));
        t.steps();
        assert_eq!(reasoning(&t), "I should look.");
        // Reasoning that was only the call leaves no empty row.
        let mut t = Thread::new("Chat");
        t.items = vec![asked()];
        t.reasoning(call.into());
        t.steps();
        assert!(matches!(&t.items[..], [_, Item::Steps(_)]));
    }

    /// A restart to update asks only while something is going, and names what it would stop.
    #[test]
    fn a_restart_to_update_names_what_it_would_stop() {
        let going = |r, u, t, d, c| going(r, u, t, d, c).unwrap_or_default();
        assert_eq!(going(0, 0, 0, 0, 0), "");
        assert_eq!(going(1, 0, 0, 0, 0), "a reply");
        assert_eq!(going(0, 0, 3, 0, 0), "3 task runs");
        assert_eq!(going(2, 0, 1, 0, 0), "2 replies and a task run");
        assert_eq!(going(0, 0, 0, 1, 0), "a model download");
        assert_eq!(going(0, 1, 0, 0, 0), "a message not sent yet");
        assert_eq!(
            going(1, 0, 0, 2, 1),
            "a reply, 2 model downloads and a faster version being made"
        );
    }

    /// A restart asks for a running download too: it does not go on by itself afterwards.
    #[gpui::test]
    fn a_restart_asks_while_a_model_downloads(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        app.update_in(cx, |s, w, cx| {
            s.dls.clear();
            let d = Dl {
                repo: "acme/m".into(),
                file: "m.gguf".into(),
                got: 1,
                total: 2,
                bps: 0.,
            };
            s.dls.insert("1".into(), d);
            s.restart_to_update(w, cx);
        });
        let (_, stops) = cx.pending_prompt().expect("it asks");
        assert!(stops.contains("a model download"), "{stops}");
    }

    /// With no model loaded, This computer shows no speed, memory use or settings of the last one,
    /// also when a sample comes after the engine's end.
    #[gpui::test]
    fn an_unloaded_models_numbers_go(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = no_model(cx, "numbers", vec![]);
        app.update_in(cx, |s, _, cx| {
            let sample = s.last.clone().expect("the demo has a sample");
            assert!(!s.samples.is_empty() && !s.knobs.is_empty());
            s.on_event(Event::Health(Health::Empty), cx);
            assert!(s.last.is_none() && s.samples.is_empty() && s.knobs.is_empty());
            assert!(s.ledger.changes.is_empty());
            s.on_event(Event::Sample(sample), cx);
            s.refresh(cx);
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, _| {
            assert!(s.last.is_none() && s.samples.is_empty())
        });
        std::fs::remove_dir_all(dir).ok();
    }

    /// Only the demo says it is the demo: after a failed start an action says why Larch did not
    /// start.
    #[gpui::test]
    fn a_failed_start_is_not_the_demo(cx: &mut gpui::TestAppContext) {
        for (core, says) in [
            (Ok(None), "This is the demo"),
            (Err("no disk".into()), "Larch did not start: no disk"),
        ] {
            let (_events, rx) = futures::channel::mpsc::unbounded();
            let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(core, false, false, rx, w, cx));
            app.update_in(cx, |s, w, cx| {
                s.toast = None;
                s.load_model("a.gguf".into(), cx);
                assert!(said(s).starts_with(says), "{}", said(s));
                s.new_chat(w, cx);
                s.toast = None;
                write(s, "hello", w, cx);
                assert!(said(s).starts_with(says), "{}", said(s));
                assert_eq!(typed(s, cx), "hello");
            });
        }
    }

    /// A double-click on Delete in a chat's menu asks; only a click after it deletes the chat.
    #[gpui::test]
    fn a_double_click_deletes_no_chat(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        let click = |n: usize| {
            gpui::ClickEvent::Mouse(gpui::MouseClickEvent {
                down: Default::default(),
                up: MouseUpEvent {
                    click_count: n,
                    ..Default::default()
                },
            })
        };
        app.update_in(cx, |s, _, cx| {
            s.menu = Some(("chats", "moe".into()));
            s.delete_clicked("moe", &click(1), cx);
            s.delete_clicked("moe", &click(2), cx);
            assert!(s.menu.is_some() && s.armed.as_deref() == Some("moe"));
            s.delete_clicked("moe", &click(1), cx);
            assert!(s.menu.is_none() && s.armed.is_none());
        });
    }

    /// On a window wider than their text, Home and a sent quote are as tall as that text drawn at
    /// its own width: measured at the window's, they came out lines short, and what came last could
    /// not be scrolled to or lay under the next message.
    #[gpui::test]
    fn a_wide_window_measures_text_at_its_own_width(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        let long = "Compare what each paper says ".repeat(12);
        app.update_in(cx, |s, w, cx| {
            s.new_chat(w, cx);
            let mut run = s.tasks.current().expect("the demo has runs").clone();
            (run.goal, run.status) = (long.clone(), "waiting".into());
            run.category = crate::tasks_model::Category::NeedsYou;
            s.tasks.replace(vec![run]);
        });
        let at = |w: f32, cx: &mut gpui::VisualTestContext, name: &'static str| {
            cx.simulate_resize(gpui::size(px(w), px(900.)));
            app.update(cx, |_, cx| cx.notify());
            cx.run_until_parked();
            cx.debug_bounds(name).expect("it is drawn")
        };
        for w in [1400., 2600.] {
            let (page, column) = (at(w, cx, "home"), at(w, cx, "home-column"));
            assert!(
                column.bottom() <= page.bottom() + px(1.),
                "{column:?} {page:?}"
            );
        }
        app.update_in(cx, |s, _, cx| {
            let quote = crate::files::Quote {
                path: "/w/a.py".into(),
                lines: Some((1, 1)),
                text: long,
            };
            let mut t = Thread::new("Chat");
            t.items = vec![Item::User {
                text: crate::files::quotes_text(&[quote]),
                files: vec![],
                images: vec![],
            }];
            s.threads.insert("q".into(), t);
            s.open_chat("q".into(), cx);
            s.quote_open = Some((0, 0));
        });
        let (sent, quoted) = (at(1900., cx, "sent"), at(1900., cx, "quoted"));
        assert!(
            quoted.bottom() <= sent.bottom() + px(1.),
            "{quoted:?} {sent:?}"
        );
    }

    /// Home offers to continue the newest chat that is not put away in the archive.
    #[gpui::test]
    fn home_continues_no_archived_chat(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        app.update_in(cx, |s, _, _| {
            let ids: Vec<String> = s.chats.iter().map(|c| c.id.clone()).collect();
            s.prefs.archived.clear();
            assert_eq!(s.last_chat().map(|c| &c.id), ids.first());
            s.prefs.archived = vec![ids[0].clone()];
            assert_eq!(s.last_chat().map(|c| &c.id), Some(&ids[1]));
            s.prefs.archived = ids;
            assert!(s.last_chat().is_none());
        });
    }

    /// Quit and the title bar's close say what they would stop, a download with nothing else going
    /// too, and ask of an unsaved edit after that. The demo has nothing to stop.
    #[gpui::test]
    fn a_quit_names_what_it_would_stop(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = no_model(cx, "quit", vec![]);
        app.update_in(cx, |s, w, cx| {
            s.threads.clear();
            s.tasks.replace(vec![]);
            s.dls.clear();
            assert!(!s.asks_to_end(cx));
            s.fasters.insert("a.gguf".into(), (0.5, 60.));
            assert!(s.asks_to_end(cx));
            s.ask_to_end("Quit", w, cx, |_, _| panic!("not before a yes"));
        });
        let asked = (
            "Quit Larch?",
            "Quitting now stops a faster version being made.",
        );
        let (title, stops) = cx.pending_prompt().expect("it asks");
        assert_eq!((&*title, &*stops), asked);
        cx.simulate_prompt_answer("Not now");
        cx.run_until_parked();
        assert!(cx.cx.update(crate::files::quit_asks));
        assert!(cx.has_pending_prompt());
        cx.simulate_prompt_answer("Not now");
        app.update_in(cx, |s, _, cx| {
            s.core = None;
            assert!(!s.asks_to_end(cx));
        });
        std::fs::remove_dir_all(dir).ok();
    }

    /// An MCP tool's confirm names its server and tool; a built-in's keeps its own question.
    #[test]
    fn an_mcp_tool_confirm_names_its_server() {
        let mut t = Thread::new("Plan Friday");
        t.ask = Some(Ask::Confirm {
            name: "google_calendar__create_event".into(),
            args: serde_json::json!({"title": "Lunch with Sam"}),
        });
        assert_eq!(
            t.ask_line().unwrap().0,
            "Let google calendar run create event?"
        );
        t.ask = Some(Ask::Confirm {
            name: "write_file".into(),
            args: serde_json::json!({"path": "/tmp/notes.md"}),
        });
        assert_eq!(t.ask_line().unwrap().0, "Save notes.md?");
    }

    fn file(q: &str, gb: f64, parts: usize) -> HfFile {
        HfFile {
            file: format!("m-{q}.gguf"),
            parts: vec!["x".into(); parts],
            size_bytes: (gb * logic::GIB) as u64,
            quant: q.into(),
            downloaded: false,
            mmproj: None,
        }
    }

    /// A download loads by itself only into an empty engine: not over a model that is loading, or
    /// one whose Ready arrived before the refresh that names it.
    #[test]
    fn a_download_loads_only_into_an_empty_engine() {
        assert!(loads_download(Health::Empty, None, false));
        assert!(!loads_download(Health::Empty, None, true));
        assert!(!loads_download(Health::Loading, None, false));
        // Ready for A, then Done for B before the refresh fills in A's path.
        assert!(!loads_download(Health::Ready, None, false));
        assert!(!loads_download(Health::Ready, Some("a.gguf"), false));
        assert!(!loads_download(Health::Failed, None, false));
    }

    fn entry(path: &str, source: &str) -> ModelEntry {
        ModelEntry {
            name: path.into(),
            arch: "llama".into(),
            path: path.into(),
            quant: "Q4_K_M".into(),
            size_bytes: 5_000_000_000,
            supported: true,
            fit: Fit::Unknown,
            source: source.into(),
            library: String::new(),
            vision: false,
            faster: None,
        }
    }

    /// The settings of someone who used the model at `path` last.
    fn last(path: &str) -> Prefs {
        let mut p = Prefs::default();
        p.last_model = Some(path.into());
        p
    }

    const TOO_BIG: Fit = Fit::TooBig {
        need_bytes: 2,
        have_bytes: 1,
        short: Short::Gpu,
    };

    /// A launch loads the last model again only while it is listed and runs, timed by its last
    /// load; a model too big now still loads, as it did last time.
    #[test]
    fn a_launch_reloads_the_last_model_that_still_runs() {
        let mut b = entry("b.gguf", "");
        b.supported = false;
        let models = [entry("a.gguf", ""), b];
        let mut p = last("a.gguf");
        assert_eq!(
            relaunch(&p, &models),
            Some(("a.gguf".into(), "a.gguf".into(), 8000.))
        );
        p.load_ms.insert("a.gguf".into(), 4200);
        assert_eq!(relaunch(&p, &models).unwrap().2, 4200.);
        assert_eq!(relaunch(&last("b.gguf"), &models), None);
        assert_eq!(relaunch(&last("gone.gguf"), &models), None);
        let mut a = entry("a.gguf", "");
        a.fit = TOO_BIG;
        assert!(relaunch(&last("a.gguf"), &[a]).is_some());
        // A faster version, which is not listed, loads again through its original's entry.
        let mut a = entry("a.gguf", "");
        a.faster = Some(Faster {
            copy: Some("a.faster.gguf".into()),
            building: false,
        });
        assert_eq!(
            listing(std::slice::from_ref(&a), "a.faster.gguf").map(|m| &m.path),
            Some(&a.path)
        );
        assert_eq!(
            relaunch(&last("a.faster.gguf"), &[a]),
            Some(("a.faster.gguf".into(), "a.gguf".into(), 8000.))
        );
    }

    /// With no last model to load, or one that is gone, Larch starts with the one model of its own
    /// that runs and fits. Two of them, one too big for this computer, or another app's: the user
    /// picks.
    #[test]
    fn a_first_launch_picks_among_larchs_own_models() {
        let picked = |p: &Prefs, models: &[ModelEntry]| relaunch(p, models).map(|m| m.0);
        let new = Prefs::default();
        let own = |path: &str| entry(path, "Larch");
        let mut models = vec![own("m/a"), own("m/b"), entry("o/z", "Ollama")];
        assert_eq!(picked(&new, &models), None);
        // One that does not run, or is too big, leaves the other.
        models[0].supported = false;
        assert_eq!(picked(&new, &models).as_deref(), Some("m/b"));
        models[0].supported = true;
        models[0].fit = TOO_BIG;
        assert_eq!(picked(&new, &models).as_deref(), Some("m/b"));
        // The last model used comes first, another app's too, and gives way once it is gone.
        assert_eq!(picked(&last("o/z"), &models).as_deref(), Some("o/z"));
        assert_eq!(picked(&last("m/x"), &models).as_deref(), Some("m/b"));
        assert_eq!(picked(&new, &models[2..]), None);
        let big = |short| {
            let (need_bytes, have_bytes) = (2, 1);
            let fit = Fit::TooBig {
                need_bytes,
                have_bytes,
                short,
            };
            picked(&new, &[ModelEntry { fit, ..own("m/a") }])
        };
        assert_eq!((big(Short::Gpu), big(Short::Memory)), (None, None));
        // One that fits once another program closes is tried: the refusal says so.
        assert_eq!(big(Short::GpuNow).as_deref(), Some("m/a"));
    }

    /// The window over a real core with no model loaded and `models` listed.
    fn no_model<'a>(
        cx: &'a mut gpui::TestAppContext,
        name: &str,
        models: Vec<ModelEntry>,
    ) -> (Entity<Ecl>, PathBuf, &'a mut gpui::VisualTestContext) {
        let dir = std::env::temp_dir().join(format!("larch-{name}-{}", std::process::id()));
        let device = larch_app::default_device().unwrap();
        let core = larch_app::App::new(dir.clone(), device, |_| {}).unwrap();
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        app.update_in(cx, |s, w, cx| {
            s.new_chat(w, cx);
            s.st = core.app_state();
            (s.core, s.data) = (Some(Arc::new(core)), dir.clone());
            (s.chats, s.toast) = (Vec::new(), None);
            s.models = models;
        });
        (app, dir, cx)
    }

    fn write(s: &mut Ecl, text: &str, w: &mut Window, cx: &mut Context<Ecl>) {
        s.composer.update(cx, |i, cx| i.set_text(text, cx));
        s.send(w, cx);
    }

    fn typed(s: &Ecl, cx: &App) -> String {
        s.composer.read(cx).text.clone()
    }

    fn said(s: &Ecl) -> &str {
        s.toast.as_ref().map_or("", |t| &t.text)
    }

    /// A message sent with no model loaded waits in its chat for the load it starts, and goes to
    /// the core once a model is there. Stopped meanwhile, it is back in the message box.
    #[gpui::test]
    fn a_message_sent_with_no_model_waits_for_one(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = no_model(cx, "waits", vec![]);
        // A load is under way, as after a click in Models.
        app.update_in(cx, |s, w, cx| {
            s.loads = 1;
            write(s, "hello", w, cx);
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, cx| {
            let t = &s.threads[s.open.as_ref().expect("its chat is open")];
            assert!(t.live && t.mood() == Mood::Load);
            assert!(matches!(&t.items[..], [Item::User { text, .. }] if text == "hello"));
            assert_eq!(typed(s, cx), "");
            s.stop_reply(cx);
            assert_eq!(typed(s, cx), "hello");
            assert_eq!(said(s), "Stopped before it was sent.");
        });
        cx.run_until_parked();
        app.update_in(cx, |s, w, cx| write(s, "hello again", w, cx));
        cx.run_until_parked();
        app.update_in(cx, |s, _, cx| {
            assert_eq!((typed(s, cx).as_str(), s.after_load.len()), ("", 1));
            s.loads = 0;
            s.go_on(Ok(()), cx);
        });
        cx.run_until_parked();
        // It reached the core, which has no model in this test.
        app.update_in(cx, |s, _, cx| {
            assert_eq!(said(s), "Load a model first.");
            assert_eq!(typed(s, cx), "hello again");
        });
        std::fs::remove_dir_all(dir).ok();
    }

    /// A message with a picture that waited for a model and did not go: the picture is back in the
    /// chat it was written in with the text, not in the chat that is open now, and New Chat does
    /// not drop it.
    #[gpui::test]
    fn a_refused_picture_goes_back_to_its_own_chat(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = no_model(cx, "picture-back", vec![]);
        let chip = |reference: &str, number| Chip {
            reference: reference.into(),
            image: Arc::new(gpui::Image::from_bytes(gpui::ImageFormat::Png, vec![1])),
            tokens: None,
            sending: false,
            number,
        };
        let shown = |s: &Ecl| {
            let shown = s.chips.iter().filter(|c| !c.sending);
            shown.map(|c| c.reference.clone()).collect::<Vec<_>>()
        };
        app.update_in(cx, |s, w, cx| {
            s.threads.clear();
            s.tasks.replace(vec![]);
            s.dls.clear();
            s.open_chat("a".into(), cx);
            // A load is under way.
            s.loads = 1;
            s.chips = vec![chip("cat", 1)];
            write(s, "what is this?", w, cx);
            assert_eq!((shown(s).len(), s.after_load.len()), (0, 1));
            assert_eq!(s.would_stop().as_deref(), Some("a message not sent yet"));
            // Another picture for the next message, then New Chat, then another chat.
            s.chips.push(chip("dog", 2));
            s.new_chat(w, cx);
            s.open_chat("b".into(), cx);
            s.chips.push(chip("bird", 3));
            s.loads = 0;
            s.go_on(Err("Cannot load it.".into()), cx);
            assert_eq!(shown(s), ["bird"]);
            s.open_chat("a".into(), cx);
            assert_eq!(shown(s), ["cat", "dog"]);
            assert_eq!(typed(s, cx), "what is this?");
            s.open_chat("b".into(), cx);
            assert_eq!(shown(s), ["bird"]);
        });
        std::fs::remove_dir_all(dir).ok();
    }

    /// The load a message starts can fail: the text is back in the message box and the reason is
    /// said. With no model of Larch's own, the message stays there and the user picks one.
    #[gpui::test]
    fn a_message_whose_model_does_not_load_comes_back(cx: &mut gpui::TestAppContext) {
        let broken = std::env::temp_dir().join("larch-no-such-model.gguf");
        let broken = broken.display().to_string();
        let (app, dir, cx) = no_model(cx, "comes-back", vec![entry(&broken, "Larch")]);
        app.update_in(cx, |s, w, cx| {
            write(s, "hello", w, cx);
            assert_eq!(typed(s, cx), "");
        });
        cx.run_until_parked();
        app.update_in(cx, |s, w, cx| {
            assert_eq!(typed(s, cx), "hello");
            assert!(said(s).starts_with("Cannot load"), "{}", said(s));
            assert!(s.boot.is_none() && s.after_load.is_empty() && s.loads == 0);
            s.st.health = Health::Empty;
            s.models = vec![entry("z.gguf", "Ollama")];
            s.send(w, cx);
            assert_eq!(typed(s, cx), "hello");
            assert_eq!(said(s), "Pick a model to start.");
            assert!(s.page == Page::Models && s.mtab == MTab::Library);
        });
        std::fs::remove_dir_all(dir).ok();
    }

    /// A task that waits on the user counts as a chat's question does, and its row opens it.
    #[gpui::test]
    fn a_waiting_task_needs_you_on_home(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        app.update_in(cx, |s, w, cx| {
            s.new_chat(w, cx);
            s.threads.clear();
            let mut run = s.tasks.current().expect("the demo has runs").clone();
            (run.id, run.goal) = ("desktop-7-a".into(), "Sort the invoices".into());
            (run.status, run.category) = ("waiting".into(), crate::tasks_model::Category::NeedsYou);
            let mut done = run.clone();
            (done.id, done.category) = ("b".into(), crate::tasks_model::Category::History);
            s.tasks.replace(vec![done, run]);
            assert_eq!(s.need_count(), 1);
            assert_eq!(s.mood(w, cx), Mood::Need);
            let needs = s.need_list();
            assert_eq!(needs[0].q, "Sort the invoices");
            assert!(needs[0].task && !needs[0].quick);
            s.open_need(needs[0].id.clone(), true, cx);
            assert!(s.page == Page::Tasks);
            assert_eq!(s.tasks.current().map(|r| &*r.id), Some("desktop-7-a"));
        });
    }

    /// A send that attaches two files, the second of which fails, leaves the first attached: it
    /// shows as the chat's own, so its × detaches it, and only the second still waits.
    #[gpui::test]
    fn a_failed_send_shows_what_it_attached(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = no_model(cx, "attach-later", vec![]);
        let (a, b) = (dir.join("a.txt"), dir.join("gone.txt"));
        std::fs::write(&a, "text").unwrap();
        let name = |p: &PathBuf| p.display().to_string();
        let id = app.update_in(cx, |s, w, cx| {
            let id = s.core.as_ref().unwrap().new_chat(None).unwrap();
            s.open_chat(id.clone(), cx);
            // The core, not the wait for a model, takes this send.
            s.st.health = Health::Ready;
            s.attach_later = vec![name(&a), name(&b)];
            write(s, "compare them", w, cx);
            id
        });
        cx.run_until_parked();
        let files = |s: &Ecl| -> Vec<String> {
            let base = |f: &String| logic::base_name(f).to_owned();
            s.threads[&id].files.iter().map(base).collect()
        };
        app.update_in(cx, |s, _, cx| {
            assert_eq!(files(s), ["a.txt"]);
            assert_eq!(s.attach_later, [name(&b)]);
            assert_eq!(typed(s, cx), "compare them");
            s.unattach(s.threads[&id].files[0].clone(), true, cx);
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, _| assert!(files(s).is_empty()));
        std::fs::remove_dir_all(dir).ok();
    }

    /// What is added to the message box while a first message is on its way stays in it: a picture
    /// still being read too, as the chat opens, and as a refused message goes back to Home.
    #[gpui::test]
    fn what_is_added_after_a_first_send_stays_in_the_box(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = no_model(cx, "after-send", vec![]);
        app.update_in(cx, |s, w, cx| {
            (s.loads, s.st.vision) = (1, true);
            write(s, "hello", w, cx);
            let mut png = std::io::Cursor::new(Vec::new());
            image::DynamicImage::from(image::GrayImage::new(8, 8))
                .write_to(&mut png, image::ImageFormat::Png)
                .unwrap();
            s.add_image(move || Ok(png.into_inner()), cx);
            s.composer.update(cx, |i, cx| i.set_text("and this?", cx));
            assert_eq!((s.reading.len(), s.open.is_none()), (1, true));
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, cx| {
            assert!(s.open.is_some() && s.reading.is_empty());
            assert_eq!((s.chips.len(), &*typed(s, cx)), (1, "and this?"));
            s.loads = 0;
            s.go_on(Err("No room.".into()), cx);
            assert!(s.open.is_none() && s.page == Page::Home);
            assert_eq!((s.chips.len(), said(s)), (1, "No room."));
            assert_eq!(typed(s, cx), "hello\n\nand this?");
        });
        cx.run_until_parked();
        std::fs::remove_dir_all(dir).ok();
    }

    /// At launch a last model that is gone gives way to one of Larch's own, which is said.
    #[gpui::test]
    fn a_launch_says_which_model_it_loads_instead(cx: &mut gpui::TestAppContext) {
        let (app, dir, cx) = no_model(cx, "instead", vec![entry("a.gguf", "Larch")]);
        app.update_in(cx, |s, _, cx| {
            s.prefs.last_model = Some("/m/gone.gguf".into());
            s.load_last(cx);
            assert_eq!(
                said(s),
                "gone.gguf is no longer in a library, so a.gguf loads instead."
            );
            assert!(s.boot.as_ref().is_some_and(|b| b.0 == "a.gguf"));
        });
        cx.run_until_parked();
        // It does not load. No health event comes in this test, as when the core refuses a load
        // before it starts one: the launch screen goes all the same.
        app.update_in(cx, |s, _, _| assert!(s.boot.is_none()));
        std::fs::remove_dir_all(dir).ok();
    }

    /// The row offers the best-liked quant that fits, single files first, else the smallest; never a
    /// quant the engine cannot load while the repo has one it can.
    #[test]
    fn a_row_offers_the_quant_that_fits() {
        let f = [
            file("Q8_0", 8., 1),
            file("Q4_K_M", 4.5, 1),
            file("Q4_K_M", 4.4, 2),
            file("Q2_K", 3., 1),
        ];
        assert_eq!(
            pick_file(&f, Some((16. * logic::GIB) as u64))
                .unwrap()
                .size_bytes,
            f[1].size_bytes
        );
        // The Q2_K fits but cannot load: the smallest quant that loads is offered (and shows Too big).
        assert_eq!(
            pick_file(&f, Some((3.5 * logic::GIB) as u64))
                .unwrap()
                .size_bytes,
            f[2].size_bytes
        );
        // A repo with only quants the engine cannot load still names one, which its header refuses.
        assert_eq!(pick_file(&f[3..], None).unwrap().quant, "Q2_K");
        // A loadable quant outside QUANTS (a UD K_XL) still beats a Q2_K that fits.
        let x = [file("Q4_K_XL", 4.6, 1), file("Q2_K", 3., 1)];
        let have = Some((3.5 * logic::GIB) as u64);
        assert_eq!(pick_file(&x, have).unwrap().quant, "Q4_K_XL");
        assert!(
            !["Q2_K", "IQ3_S", "IQ3_XXS", "BF16", "Q4_1", "MXFP4"]
                .iter()
                .any(|q| loads(q))
        );
        assert_eq!(loads("IQ4_XS"), !cfg!(target_os = "macos"));
        assert_eq!(
            pick_file(&f, Some((9.5 * logic::GIB) as u64))
                .unwrap()
                .quant,
            "Q4_K_M"
        );
    }

    /// A 27B repo's 1.6 GB `-draft-Q4_0` MTP file fits a 16 GB card where the model does not; the
    /// row still offers the model.
    #[test]
    fn a_row_never_offers_a_draft_file() {
        let mut d = file("Q4_0", 1.6, 1);
        d.file = "Qwen3.8-27B-draft-Q4_0.gguf".into();
        let f = [d, file("Q4_K_M", 16.5, 1)];
        let have = Some((16. * logic::GIB) as u64);
        assert_eq!(pick_file(&f, have).unwrap().quant, "Q4_K_M");
        assert_eq!(pick_file(&f[..1], have).unwrap().quant, "Q4_0");
        // A repo's `MTP/` folder of helpers, named without "draft": single files of a liked quant
        // beside a model that comes only as a split set.
        let helper = |path: &str, quant: &str| HfFile {
            file: path.into(),
            ..file(quant, 0.3, 1)
        };
        let f = [
            helper("MTP/dflash-model-Q4_K_M.gguf", "Q4_K_M"),
            helper("MTP/mtp-model-Q4_K.gguf", "Q4_K"),
            file("Q4_K_M", 9., 2),
        ];
        assert_eq!(pick_file(&f, have).unwrap().size_bytes, f[2].size_bytes);
        // Nor does its opened list, which keeps every quant of the model.
        assert_eq!(quants(&f).collect::<Vec<_>>(), [&f[2]]);
        // "mtp" inside another word is not a helper.
        let named = [
            helper("smtp-model-Q4_K_M.gguf", "Q4_K_M"),
            file("Q8_0", 9., 2),
        ];
        assert_eq!(pick_file(&named, have).unwrap().quant, "Q4_K_M");
        // A repo whose model files all carry "MTP" (or "DFlash") in their names: none is demoted,
        // so the liked quant that fits wins, as it would without the word.
        let have = Some((48. * logic::GIB) as u64);
        let named = |q: &str, gb: f64| HfFile {
            file: format!("Ornith-35B-A3B-MTP-{q}.gguf"),
            ..file(q, gb, 1)
        };
        let all = [
            named("Q3_K_M", 16.),
            named("Q4_K_M", 21.),
            named("Q5_K_M", 25.),
        ];
        let plain = all.clone().map(|f| HfFile {
            file: f.file.replace("-MTP", ""),
            ..f
        });
        assert_eq!(
            pick_file(&all, have).unwrap().quant,
            pick_file(&plain, have).unwrap().quant
        );
        assert_eq!(pick_file(&all, have).unwrap().quant, "Q4_K_M");
        assert_eq!(quants(&all).count(), 3);
        // Such a repo's dflash helper is still a helper.
        let f = [named("Q4_K_M", 21.), {
            let mut d = named("Q4_K_M", 1.1);
            d.file = "Ornith-35B-A3B-MTP-dflash-Q4_K_M.gguf".into();
            d
        }];
        assert_eq!(pick_file(&f, have).unwrap().size_bytes, f[0].size_bytes);
    }

    /// A send refused with no model loaded gives back its mode, attachment and folder, so the
    /// retry is the same request; newer text or a newer attachment stays.
    #[test]
    fn a_refused_send_gives_its_whole_draft_back() {
        let sent = Draft {
            typed: "Summarize this paper".into(),
            chip: Some("Research"),
            attach: vec!["/notes".into()],
            repo: Some("/repo".into()),
            quotes: vec![crate::files::Quote {
                path: "/notes/a.py".into(),
                lines: Some((1, 2)),
                text: "x".into(),
            }],
        };
        assert_eq!(sent.clone().back_into(Draft::default()), sent);
        let refused_by_prompt = Draft {
            typed: " Summarize this paper\n".into(),
            ..Draft::default()
        };
        assert_eq!(sent.clone().back_into(refused_by_prompt), sent);
        let newer = Draft {
            typed: "something else".into(),
            ..Draft::default()
        };
        // Newly typed text keeps the composer, but the parts of files still come back.
        let kept = Draft {
            quotes: sent.quotes.clone(),
            ..newer.clone()
        };
        assert_eq!(sent.clone().back_into(newer), kept);
        // A part picked while the send was pending joins those given back, each once.
        let picked = crate::files::Quote {
            path: "/notes/b.py".into(),
            lines: None,
            text: "y".into(),
        };
        for typed in ["", "something else"] {
            let since = Draft {
                typed: typed.into(),
                quotes: vec![picked.clone(), sent.quotes[0].clone()],
                ..Draft::default()
            };
            assert_eq!(
                sent.clone().back_into(since).quotes,
                [sent.quotes[0].clone(), picked.clone()]
            );
        }
        let attached = Draft {
            attach: vec!["/b.pdf".into()],
            ..Draft::default()
        };
        assert_eq!(sent.clone().back_into(attached).attach, ["/b.pdf"]);
    }

    /// A message refused after the user moved to another chat goes back to the chat it was
    /// written in, text and parts of files, and waits there; the chat now open keeps its own.
    #[gpui::test]
    fn a_refused_send_returns_to_the_chat_it_was_written_in(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        let quote = |n: usize| crate::files::Quote {
            path: format!("/w/{n}.py"),
            lines: Some((n, n)),
            text: "x".into(),
        };
        app.update_in(cx, |s, _, cx| {
            s.open_chat("moe".into(), cx);
            let sent = Draft {
                typed: "for moe".into(),
                quotes: vec![quote(1)],
                ..Draft::default()
            };
            // While the send is pending the user picks another part there, then moves on.
            s.quotes = vec![quote(2)];
            s.open_chat("report".into(), cx);
            s.composer.update(cx, |i, cx| i.set_text("for report", cx));
            s.quotes = vec![quote(3)];
            s.send_failed("moe", sent, &[], "refused".into(), cx);
            assert_eq!(s.composer.read(cx).text, "for report");
            assert_eq!(s.quotes, [quote(3)]);
            s.open_chat("moe".into(), cx);
            assert_eq!(s.composer.read(cx).text, "for moe");
            assert_eq!(s.quotes, [quote(1), quote(2)]);
            s.open_chat("report".into(), cx);
            assert_eq!(s.composer.read(cx).text, "for report");
            assert_eq!(s.quotes, [quote(3)]);
        });
    }

    /// An MCP search that answers after a newer one changes nothing: not the list, nor the install
    /// form open in it. "Show more" goes on with the search that gave the list, whatever the box
    /// says by then.
    #[gpui::test]
    fn an_mcp_search_that_answers_late_is_dropped(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        let page = |name: &str| McpSearch {
            servers: vec![serde_json::json!({"server": {"name": name}})],
            next_cursor: Some(format!("after {name}")),
        };
        app.update_in(cx, |s, _, cx| {
            let (git, q, _) = s.mcp.ask(false, "git");
            let (notion, q2, cursor) = s.mcp.ask(false, "notion");
            assert_eq!((q2.as_str(), cursor), ("notion", None));
            s.mcp_found(notion, false, q2, page("com.acme/notion"));
            s.mcp_open(0, cx);
            s.mcp_found(git, false, q, page("com.acme/git"));
            assert_eq!(s.mcp.found[0].id, "com.acme/notion");
            assert_eq!(s.mcp.open, Some(0));
            // The box edited, more of the list shown is still more of "notion".
            let (more, q, cursor) = s.mcp.ask(true, "mail");
            assert_eq!(q, "notion");
            assert_eq!(cursor.as_deref(), Some("after com.acme/notion"));
            s.mcp_found(more, true, q, page("com.acme/notion-2"));
            assert_eq!(s.mcp.found.len(), 2);
            assert_eq!(s.mcp.open, Some(0));
        });
    }

    /// Saved tool results fold into one run of steps; a paper request shows as its question.
    #[test]
    fn saved_chats_read_as_the_live_ones() {
        let m = |role, c: &str| Message {
            role,
            content: c.into(),
            truncated: false,
            images: Vec::new(),
            tool: None,
            tool_args: None,
        };
        // As the paper chips of an older version asked.
        let req = r#"Use read_papers with files ["/a.pdf"] and focus "Compare". Keep each paper separate and show any reading limits or errors."#;
        let items = saved_items(&[
            m(Role::System, "s"),
            m(Role::User, req),
            m(Role::Tool, "read 1\nmore"),
            m(Role::Tool, "read 2"),
            m(Role::Assistant, "<tool_call>\n{\"name\": \"x\"}"),
            m(Role::User, "[agent] Answer now."),
            m(Role::Assistant, "Done."),
        ]);
        assert!(
            matches!(&items[0], Item::User { text, files, .. } if text == "Compare" && files.len() == 1)
        );
        assert!(matches!(&items[1], Item::Steps(s) if s.len() == 2 && s[0].done == "2 lines"));
        // A reply of call markup alone and the loop's own message do not show.
        assert!(matches!(&items[2], Item::Text { text, .. } if text == "Done."));
        assert_eq!(items.len(), 3);
    }

    /// A saved chat offers a file only from write_file's own result: the same words from another
    /// tool, or from a result whose tool is not known, are a plain step.
    #[test]
    fn only_write_files_own_result_offers_its_file() {
        let result = |tool: Option<&str>| Message {
            role: Role::Tool,
            content: "wrote 12 bytes to /home/me/notes.md".into(),
            truncated: false,
            images: Vec::new(),
            tool: tool.map(str::to_owned),
            tool_args: None,
        };
        let items = saved_items(&[
            result(Some("write_file")),
            result(Some("bash")),
            result(None),
        ]);
        let Item::Steps(steps) = &items[0] else {
            panic!("not steps")
        };
        assert_eq!(crate::files::written_in(steps), ["/home/me/notes.md"]);
        let names: Vec<&str> = steps.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["write_file", "tool", "tool"]);
    }

    /// A saved step whose call was kept reads as the live one did.
    #[test]
    fn a_saved_step_with_its_call_reads_as_the_live_one() {
        let result = |tool: &str, args: Value, content: &str| Message {
            role: Role::Tool,
            content: content.into(),
            truncated: false,
            images: Vec::new(),
            tool: Some(tool.into()),
            tool_args: Some(args),
        };
        let path = serde_json::json!({ "path": "notes.md" });
        let items = saved_items(&[
            result("read_file", path.clone(), "a\nb\nc\n"),
            result("write_file", path, "wrote 181 bytes to /home/me/notes.md"),
        ]);
        let Item::Steps(steps) = &items[0] else {
            panic!("not steps")
        };
        let lines: Vec<(&str, &str)> = (steps.iter())
            .map(|s| (s.done.as_str(), s.sum.as_str()))
            .collect();
        assert_eq!(
            lines,
            [
                ("Read notes.md", "3 lines"),
                ("Wrote notes.md", "181 bytes")
            ]
        );
        assert_eq!(crate::files::written_in(steps), ["/home/me/notes.md"]);
        // A declined write, a failed search and a one-line result that may be an error claim
        // no success: no "Wrote", no "Found", no "Read".
        let asked = serde_json::json!({ "question": "rust" });
        let path = serde_json::json!({ "path": "notes.md" });
        let items = saved_items(&[
            result("write_file", path.clone(), "the user declined this call"),
            result("web_answer", asked, "The web search failed: offline"),
            result("read_file", path, "notes.md: no such file"),
        ]);
        let Item::Steps(steps) = &items[0] else {
            panic!("not steps")
        };
        let shown: Vec<(StepState, &str, &str)> = (steps.iter())
            .map(|s| (s.st, s.done.as_str(), s.sum.as_str()))
            .collect();
        assert_eq!(
            shown,
            [
                (StepState::No, "Writing notes.md", "you said not now"),
                (
                    StepState::Fail,
                    "Finding an answer with sources",
                    "The web search failed: offline"
                ),
                (StepState::Ok, "notes.md: no such file", ""),
            ]
        );
        assert!(crate::files::written_in(steps).is_empty());
    }

    /// A formula Unicode cannot say is drawn over dots that hold its room, but not in a cell
    /// that is not left-aligned (`draw_math` off): there it stays as text, so nothing is painted
    /// where gpui's left-edge positions would put it, over the cell's words.
    #[test]
    fn inline_math_is_drawn_only_where_its_place_is_known() {
        let th = Theme::dark(crate::prefs::Prefs::default().dark);
        let cell = r"Total $\frac{a}{b}$";
        let (text, runs, _, maths) = rich(&th, cell, true);
        assert_eq!(maths.len(), 1);
        assert!(
            text.starts_with("Total .") && !text.contains("a/b"),
            "{text}"
        );
        assert_eq!(runs.iter().map(|r| r.len).sum::<usize>(), text.len());
        let (text, runs, _, maths) = rich(&th, cell, false);
        assert!(maths.is_empty());
        assert_eq!(text, "Total a/b");
        assert!(runs.iter().all(|r| r.color != gpui::transparent_black()));
        // Math Unicode says exactly is text either way.
        assert!(rich(&th, "$x^2$", true).3.is_empty());
    }

    /// A mark inside another keeps both: a bold link opens and is bold, and so do its code and
    /// maths.
    #[test]
    fn a_link_inside_other_marks_opens_and_keeps_their_look() {
        let th = Theme::dark(crate::prefs::Prefs::default().dark);
        let (text, runs, links, _) = rich(&th, "**See [the `Docs`](https://x.org)**", true);
        assert_eq!(text, "See the Docs");
        let url = "https://x.org/".to_owned();
        assert_eq!(links, [(4..8, url.clone()), (8..12, url.clone())]);
        assert!(runs.iter().all(|r| r.font.weight == FontWeight::SEMIBOLD));
        assert_eq!(runs[2].font.family.as_ref(), "JetBrains Mono");
        assert!(runs[2].underline.is_some() && runs[2].background_color.is_some());
        assert_eq!(runs[2].color, th.accent.into());
        // A drawn formula in a link opens it too.
        let (text, _, links, maths) = rich(&th, r"[so $\frac{a}{b}$](https://x.org)", true);
        assert_eq!(maths.len(), 1);
        assert_eq!(links, [(0..3, url.clone()), (3..text.len(), url)]);
    }

    /// A saved message's images come back by reference, in order, for `chat_image` to read; a
    /// message of images alone has no words.
    #[test]
    fn saved_images_come_back_by_reference() {
        let (a, b) = ("a".repeat(64), "b".repeat(64));
        let items = saved_items(&[Message {
            role: Role::User,
            content: String::new(),
            truncated: false,
            images: vec![a.clone(), b.clone()],
            tool: None,
            tool_args: None,
        }]);
        let Item::User { text, images, .. } = &items[0] else {
            panic!("not a user message")
        };
        let refs: Vec<&str> = (images.iter())
            .map(|p| match p {
                Pic::Saved(r) => r.as_str(),
                Pic::Live(_) => panic!("a saved image is read by reference"),
            })
            .collect();
        assert_eq!((text.as_str(), refs), ("", vec![a.as_str(), b.as_str()]));
    }
}
