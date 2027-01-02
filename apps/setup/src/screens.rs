//! The installer's screens. Each one is a larch-setup command: a `--dry-run` fills the review,
//! then the command itself, whose download, unpack and apply lines drive the progress screen.
//! A fresh install walks This computer, First model, Review and Install; an installed copy opens
//! on its own page (update, add or remove parts, repair, uninstall).

use std::collections::BTreeMap;
use std::path::PathBuf;

use futures::StreamExt;
use gpui::{
    AnyElement, App, ClickEvent, Context, Div, FontWeight, InteractiveElement, IntoElement,
    ParentElement, PromptLevel, Render, Rgba, SharedString, StatefulInteractiveElement, Styled,
    Window, WindowAppearance, div, prelude::FluentBuilder,
};
use larch_setup::UpdateCheck;
use larch_setup::detect::Gpu;
use larch_setup::manifest::CatalogModel;
use larch_setup::txn::Receipt;
use serde::Deserialize;
use serde_json::Value;

use crate::engine::{self, Failure, Msg};
use crate::kit::{Btn, bar, button, card, eyebrow, icon, mono, print, serif, u};
use crate::theme::{Dark, Light, Theme, fade};

/// The fonts' license. The SIL Open Font License must go with each copy of the fonts, and on
/// Windows and Linux this window is downloaded as a single file, so it carries the text itself.
const FONT_LICENSE: &str = include_str!("../../desktop/assets/fonts/OFL.txt");

/// The plan larch-setup prints for a `--dry-run`: what it would download and install, and where.
#[derive(Clone, Debug, Deserialize)]
pub struct Plan {
    version: String,
    flavour: String,
    gpu: Option<Gpu>,
    /// Why setup chose this build.
    #[serde(default)]
    why: String,
    /// The memory models get on the graphics it runs on, in bytes; 0 on the processor.
    #[serde(default)]
    gpu_memory: u64,
    #[serde(default)]
    components: BTreeMap<String, Sizes>,
    /// The components in the order they download in.
    #[serde(default)]
    order: Vec<String>,
    download: u64,
    required: u64,
    free: u64,
    root: PathBuf,
    data: PathBuf,
    data_size: u64,
    #[serde(default)]
    models: Vec<CatalogModel>,
    /// The file of the model to offer first; None when none of them suits these graphics.
    #[serde(default)]
    first_model: Option<String>,
    /// The PDF table readers, when the release offers them for this computer.
    #[serde(default)]
    tables: Option<Tables>,
    /// PaddleOCR-VL, the scan reader, where setup offers it (Apple silicon), in the same sizes.
    #[serde(default)]
    scans: Option<Tables>,
}

/// The release's PDF table readers, in bytes: their download, what they take once installed, and
/// the free space their install needs at most; and whether they are in place.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Tables {
    download: u64,
    unpacked: u64,
    required: u64,
    installed: bool,
}

/// What the review screen sums for `plan`, a first model of `extra` bytes and the optional readers
/// `readers` (the table readers, the scan reader): the download, the free space needed while
/// installing, and the installed size.
fn totals(plan: &Plan, extra: u64, readers: &[Option<Tables>]) -> (u64, u64, u64) {
    let sum = |f: fn(&Tables) -> u64| readers.iter().flatten().map(f).sum::<u64>();
    let download = plan.download + extra + sum(|t| t.download);
    // The readers install after the rest, and their download and unpacked archive go once they
    // are in place, so what their install needs at most counts on top.
    let need = plan.required + extra + sum(|t| t.required);
    // Archives are compressed; while installing, the download and what it unpacks to both sit on
    // disk.
    let installed =
        plan.components.values().map(|s| s.unpack).sum::<u64>() + extra + sum(|t| t.unpacked);
    (download, need, installed)
}

/// A step that failed after Larch itself installed or was removed, with its cause.
#[derive(Clone, Debug)]
enum Missed {
    /// The first model's download.
    Model(String),
    /// The PDF table readers' download.
    Tables(String),
    /// The scan reader's download.
    Scans(String),
    /// Data that removing Larch could not delete: the cause names the files.
    Left(String),
}

impl Missed {
    fn cause(&self) -> &str {
        match self {
            Missed::Model(c) | Missed::Tables(c) | Missed::Scans(c) | Missed::Left(c) => c,
        }
    }
}

/// One component's compressed download and unpacked size, in bytes.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Sizes {
    download: u64,
    unpack: u64,
}

/// The parts a person picks; setup always comes with them.
const PARTS: [(&str, &str, &str); 2] = [
    (
        "app",
        "Larch app",
        "The desktop app: chats, documents, tasks and models.",
    ),
    (
        "cli",
        "Command line",
        "larch and larch-agent, for the terminal and scripts.",
    ),
];

/// A component as the progress list names it.
fn part_name(c: &str) -> String {
    match c {
        "app" => "the app".into(),
        "cli" => "the command line".into(),
        "setup" => "setup and updates".into(),
        "cuda" => "the NVIDIA libraries".into(),
        c if c.starts_with("rocm") => "the AMD libraries".into(),
        c => c.into(),
    }
}

fn cap(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map(|f| f.to_uppercase().chain(c).collect())
        .unwrap_or_default()
}

/// A byte count as people read it: GB with one decimal, else whole MB (at least 1).
fn size(b: u64) -> String {
    if b >= 1_000_000_000 {
        format!("{:.1} GB", b as f64 / 1e9)
    } else {
        // Anything at all reads as 1 MB, so a small part never looks free.
        let mb = (b as f64 / 1e6).round() as u64;
        format!("{} MB", if b > 0 { mb.max(1) } else { 0 })
    }
}

/// The steps of a fresh install, shown down the side.
const STEPS: [&str; 4] = ["This computer", "First model", "Review", "Install"];

/// One row of the progress list, weighed by its bytes.
#[derive(Clone, Debug)]
struct Task {
    id: String,
    label: String,
    total: f64,
    done: f64,
}

/// A command in progress.
#[derive(Debug, Default)]
struct Run {
    tasks: Vec<Task>,
    /// The row in progress; `tasks.len()` when all are done.
    at: usize,
    /// The GPU check failed: setup put everything back, and the processor build is offered.
    gpu_failed: bool,
    /// What setup said about a change that went through, for the last screen.
    warnings: Vec<String>,
}

impl Run {
    /// The rows of `args`, in the order setup works through them: a download for each component of
    /// `plan`, the transaction, then the first model.
    fn new(args: &[String], plan: Option<&Plan>, model: Option<&CatalogModel>) -> Run {
        let mut names: Vec<&String> = Vec::new();
        if let Some(p) = plan {
            names.extend(p.order.iter().filter(|c| p.components.contains_key(*c)));
            names.extend(p.components.keys().filter(|c| !p.order.contains(c)));
        }
        let mut tasks: Vec<Task> = (names.into_iter())
            .map(|c| Task {
                id: c.clone(),
                label: format!("Download {}", part_name(c)),
                total: plan.map_or(0, |p| p.components[c].download) as f64,
                done: 0.,
            })
            .collect();
        tasks.push(Task {
            id: "apply".into(),
            label: if args[0] == "uninstall" {
                "Remove Larch"
            } else {
                "Install and check"
            }
            .into(),
            // The transaction is weighed as a small share of the download.
            total: (plan.map_or(0, |p| p.download) as f64 * 0.08).max(1.),
            done: 0.,
        });
        if let Some(m) = model {
            tasks.push(Task {
                id: "model".into(),
                label: format!("Download {}", m.display),
                total: m.size as f64,
                done: 0.,
            });
        }
        Run {
            tasks,
            ..Default::default()
        }
    }

    /// Marks `id` as `done` of `total` (0 keeps its total), and every row before it finished.
    fn step(&mut self, id: &str, done: f64, total: f64) {
        let Some(k) = self.tasks.iter().position(|t| t.id == id) else {
            return;
        };
        for t in &mut self.tasks[..k] {
            t.done = t.total;
        }
        let t = &mut self.tasks[k];
        t.done = done;
        if total > 0. {
            t.total = total;
        }
        self.at = if t.done >= t.total { k + 1 } else { k };
    }

    /// The whole run's share done, 0 to 1.
    fn share(&self) -> f32 {
        let all: f64 = self.tasks.iter().map(|t| t.total).sum();
        let got: f64 = self.tasks.iter().map(|t| t.done.min(t.total)).sum();
        if all > 0. { (got / all) as f32 } else { 0. }
    }
}

/// What a retry runs again.
#[derive(Clone, Debug)]
enum Retry {
    Boot,
    Apply(Vec<String>, Box<Plan>, Option<Box<CatalogModel>>),
    /// The processor build, after the GPU check failed: its plan, then the review.
    Cpu(Vec<String>),
    Uninstall,
    Straight(&'static str),
    Choose,
}

/// The screen on show.
#[derive(Clone, Debug)]
enum Screen {
    Loading,
    Choose,
    Model,
    Review {
        args: Vec<String>,
        plan: Box<Plan>,
    },
    Progress {
        title: &'static str,
    },
    Done {
        uninstall: bool,
        fresh: bool,
        cli_tip: bool,
        missed: Vec<Missed>,
    },
    Failed {
        failure: Failure,
        gpu: bool,
        retry: Option<Retry>,
    },
    Manage,
    Uninstall {
        plan: Box<Plan>,
    },
}

/// The installer window's state.
pub struct Setup {
    screen: Screen,
    /// The installed copy, if any.
    receipt: Option<Receipt>,
    /// A fresh install's plan with every part, for the first screens.
    plan: Option<Plan>,
    /// The update check on the installed page: None while it runs, Some(None) when it failed.
    check: Option<Option<UpdateCheck>>,
    app: bool,
    cli: bool,
    /// The first model's file; None is Skip.
    model: Option<String>,
    model_picked: bool,
    /// A fresh install also downloads the PDF table readers.
    tables: bool,
    /// A fresh install also downloads the scan reader.
    scans: bool,
    purge: bool,
    run: Run,
    /// A dry run is in flight: the button that started it says Checking.
    checking: bool,
    uninstalling: bool,
    /// Setup is settling a change that was stopped, before anything else.
    recovering: bool,
    /// The graphics failed setup's check, so a fresh install is of the processor build.
    processor: bool,
    dark: bool,
    /// The licenses page is open over the current screen.
    licenses: bool,
}

/// A screen's scrolling content, and the buttons pinned under it.
type Page = (Div, Option<Div>);

/// What one of the manage screen's rows does when clicked.
type Action = Box<dyn Fn(&mut Setup, &mut Context<Setup>)>;

impl Setup {
    /// The window, reading this computer and any installed copy as it opens.
    pub fn new(uninstalling: bool, window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.observe_window_appearance(window, |s, w, cx| {
            s.dark = dark(w.appearance());
            cx.notify();
        })
        .detach();
        // Closing stops setup mid-change, so ask first; one question at a time.
        let asking = std::rc::Rc::new(std::cell::Cell::new(false));
        window.on_window_should_close(cx, move |window, cx| {
            if !engine::busy() || asking.replace(true) {
                return !engine::busy();
            }
            let answer = window.prompt(
                PromptLevel::Warning,
                "Larch Setup is still working.",
                Some(
                    "Closing stops it now. The next time setup runs, it finishes or undoes what was \
                     started.",
                ),
                &["Stop and close", "Keep going"],
                cx,
            );
            let asking = asking.clone();
            cx.spawn(async move |cx| {
                let stop = answer.await == Ok(0);
                asking.set(false);
                if stop {
                    // Quitting stops the command (main.rs), as closing the window does.
                    let _ = cx.update(|cx| cx.quit());
                }
            })
            .detach();
            false
        });
        let mut s = Setup {
            screen: Screen::Loading,
            receipt: None,
            plan: None,
            check: None,
            app: true,
            cli: true,
            model: None,
            model_picked: false,
            tables: false,
            scans: false,
            purge: false,
            run: Run::default(),
            checking: false,
            uninstalling,
            recovering: false,
            processor: false,
            dark: dark(window.appearance()),
            licenses: false,
        };
        s.boot(cx);
        s
    }

    fn theme(&self) -> Theme {
        if self.dark {
            Theme::dark(Dark::Night)
        } else {
            Theme::light(Light::Paper)
        }
    }

    /// Runs `larch-setup <args>` off the UI thread: its progress lines reach `on_event`, its
    /// result reaches `then`.
    fn call(
        &mut self,
        args: Vec<String>,
        cx: &mut Context<Self>,
        then: impl FnOnce(&mut Self, Result<Value, Failure>, &mut Context<Self>) + 'static,
    ) {
        let (tx, mut rx) = futures::channel::mpsc::unbounded();
        std::thread::spawn(move || engine::run(args, |m| tx.unbounded_send(m).is_ok()));
        let mut then = Some(then);
        cx.spawn(async move |this, cx| {
            while let Some(m) = rx.next().await {
                let done = matches!(m, Msg::Done(_));
                let alive = this.update(cx, |s, cx| {
                    match m {
                        Msg::Event(e) => s.on_event(&e),
                        Msg::Done(r) => {
                            s.checking = false;
                            if let Some(f) = then.take() {
                                f(s, r, cx);
                            }
                        }
                    }
                    cx.notify();
                });
                if done || alive.is_err() {
                    break;
                }
            }
        })
        .detach();
    }

    /// `call`, with the result read as `T`.
    fn call_as<T: serde::de::DeserializeOwned + 'static>(
        &mut self,
        args: &[&str],
        cx: &mut Context<Self>,
        then: impl FnOnce(&mut Self, Result<T, Failure>, &mut Context<Self>) + 'static,
    ) {
        let args = args.iter().map(|a| a.to_string()).collect();
        self.call(args, cx, move |s, r, cx| {
            let r = r.and_then(|v| {
                serde_json::from_value(v)
                    .map_err(|e| Failure::new(format!("setup's answer did not read: {e}")))
            });
            then(s, r, cx)
        });
    }

    fn on_event(&mut self, e: &Value) {
        let num = |k: &str| e[k].as_f64().unwrap_or(0.);
        let component = e["component"].as_str().unwrap_or_default();
        match e["event"].as_str() {
            Some("download") => self.run.step(component, num("done"), num("total")),
            Some("unpack") => self.run.step(component, f64::INFINITY, 0.),
            Some("apply") => self.run.step("apply", 0., 0.),
            Some("gpu_failed") => self.run.gpu_failed = true,
            Some("warning") => {
                let message = e["message"].as_str().unwrap_or_default();
                self.run.warnings.push(message.to_owned());
            }
            _ => {}
        }
    }

    fn failed(&mut self, failure: Failure, retry: Option<Retry>) {
        self.screen = Screen::Failed {
            failure,
            gpu: false,
            retry,
        };
    }

    // ---------- the flows ----------

    /// Reads what is installed, once a change an earlier run was stopped in is finished or undone:
    /// until then the installed copy is neither the one from before nor the one from after it.
    fn boot(&mut self, cx: &mut Context<Self>) {
        self.screen = Screen::Loading;
        self.recovering = larch_setup::cli::unfinished();
        let command = if self.recovering { "recover" } else { "status" };
        self.call_as::<Option<Receipt>>(&[command], cx, |s, r, cx| {
            s.recovering &= r.is_err();
            match r {
                Ok(Some(receipt)) => {
                    s.receipt = Some(receipt);
                    if s.uninstalling {
                        s.uninstalling = false;
                        s.uninstall(cx);
                    } else {
                        s.manage(cx);
                    }
                }
                // The end of an uninstall that was stopped: from the system's Uninstall entry, or in
                // the installed window, whose own program went with the rest and starts nothing more.
                Ok(None) if s.uninstalling || !engine::present() => {
                    s.uninstalling = false;
                    s.finish(vec!["uninstall".into()], false, Vec::new(), cx);
                }
                Ok(None) => s.first_plan(cx),
                Err(e) => s.failed(e, Some(Retry::Boot)),
            }
        });
    }

    /// The plan of a fresh install with every part, then the first screens; the processor build's
    /// goes on to its own models, because the parts are picked by then.
    fn first_plan(&mut self, cx: &mut Context<Self>) {
        self.screen = Screen::Loading;
        let mut args = install_args(true, true, self.processor);
        args.push("--dry-run".into());
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        self.call_as::<Plan>(&args, cx, |s, r, cx| match r {
            Ok(plan) => {
                s.plan = Some(plan);
                s.screen = Screen::Choose;
                if s.processor {
                    // The model was picked for the graphics.
                    s.model = None;
                    s.model_picked = false;
                    s.chose(cx);
                }
            }
            Err(e) => s.failed(e, Some(Retry::Boot)),
        });
    }

    /// The installed copy's page, and a fresh update check behind it.
    fn manage(&mut self, cx: &mut Context<Self>) {
        self.screen = Screen::Manage;
        self.check = None;
        if self.receipt.as_ref().is_some_and(|r| r.pinned.is_some()) {
            // Setup refuses to update a pinned copy, so none is offered.
            return;
        }
        self.call_as::<UpdateCheck>(&["update", "--check"], cx, |s, r, _| {
            s.check = Some(r.ok());
        });
    }

    /// Continue on This computer (or Add or remove parts).
    fn chose(&mut self, cx: &mut Context<Self>) {
        let Some(receipt) = &self.receipt else {
            if self.plan.as_ref().is_some_and(|p| !p.models.is_empty()) {
                self.screen = Screen::Model;
            } else {
                self.review(cx);
            }
            return;
        };
        let have = |k: &str| receipt.components.contains_key(k);
        let want = |k: &str| if k == "app" { self.app } else { self.cli };
        let add: Vec<&str> = ["app", "cli"]
            .into_iter()
            .filter(|k| want(k) && !have(k))
            .collect();
        let remove: Vec<&str> = ["app", "cli"]
            .into_iter()
            .filter(|k| !want(k) && have(k))
            .collect();
        let mut args = vec!["modify".to_owned()];
        if !add.is_empty() {
            args.push("--add".into());
            args.extend(add.iter().map(|k| k.to_string()));
        }
        if !remove.is_empty() {
            args.push("--remove".into());
            args.extend(remove.iter().map(|k| k.to_string()));
        }
        self.dry_run(args, Retry::Choose, cx);
    }

    /// The review for a fresh install of the picked parts.
    fn review(&mut self, cx: &mut Context<Self>) {
        let args = install_args(self.app, self.cli, self.processor);
        self.dry_run(args, Retry::Choose, cx);
    }

    /// `args --dry-run`, then the review of exactly that plan.
    fn dry_run(&mut self, args: Vec<String>, retry: Retry, cx: &mut Context<Self>) {
        self.checking = true;
        let mut dry = args.clone();
        dry.push("--dry-run".into());
        self.call(dry, cx, move |s, r, _| {
            match r.and_then(|v| {
                serde_json::from_value::<Plan>(v)
                    .map_err(|e| Failure::new(format!("setup's plan did not read: {e}")))
            }) {
                Ok(plan) => {
                    s.screen = Screen::Review {
                        args,
                        plan: Box::new(plan),
                    }
                }
                Err(e) => s.failed(e, Some(retry)),
            }
        });
    }

    /// The fresh install's first model, if one was picked.
    fn first_model(&self) -> Option<CatalogModel> {
        let file = self.model.as_ref()?;
        (self.plan.as_ref()?.models.iter())
            .find(|m| &m.file == file)
            .cloned()
    }

    /// Runs a change: one task per download, then the transaction, then the model.
    fn apply(
        &mut self,
        args: Vec<String>,
        plan: Option<&Plan>,
        model: Option<CatalogModel>,
        cx: &mut Context<Self>,
    ) {
        let fresh = self.receipt.is_none();
        let uninstall = args[0] == "uninstall";
        self.run = Run::new(&args, plan, model.as_ref());
        // The table readers download last, after the model, as optional() fetches them.
        let tables = self.readers(plan);
        if let Some(t) = tables {
            self.run.tasks.push(Task {
                id: "tables".into(),
                label: "Download the PDF table readers".into(),
                total: t.download as f64,
                done: 0.,
            });
        }
        let scans = self.scan_reader(plan);
        if let Some(t) = scans {
            self.run.tasks.push(Task {
                id: "scans".into(),
                label: "Download the scan reader".into(),
                total: t.download as f64,
                done: 0.,
            });
        }
        let title = match args[0].as_str() {
            "install" => "Installing Larch",
            "uninstall" => "Removing Larch",
            "update" => "Updating Larch",
            "repair" => "Repairing Larch",
            _ => "Changing Larch",
        };
        self.screen = Screen::Progress { title };
        let plan = plan.cloned();
        let again = args.clone();
        self.call(args.clone(), cx, move |s, r, cx| {
            if let Err(e) = r {
                if e.removed {
                    s.finish(args, fresh, vec![Missed::Left(e.message)], cx);
                } else if s.run.gpu_failed {
                    let cpu = s.cpu_install(&again);
                    s.screen = Screen::Failed {
                        failure: e,
                        gpu: true,
                        retry: Some(Retry::Cpu(cpu)),
                    };
                } else {
                    let retry = plan.map(|p| Retry::Apply(again, Box::new(p), model.map(Box::new)));
                    s.failed(e, retry);
                }
                return;
            }
            s.run.step("apply", 1., 1.);
            let model = model.filter(|_| !uninstall);
            let readers = (tables.is_some(), scans.is_some());
            s.optional(model, readers, args, fresh, Vec::new(), cx);
        });
    }

    /// The table readers a fresh install of `plan` downloads: offered, not in place, and picked.
    fn readers(&self, plan: Option<&Plan>) -> Option<Tables> {
        (plan?.tables).filter(|t| self.receipt.is_none() && self.tables && !t.installed)
    }

    /// The scan reader a fresh install of `plan` downloads, likewise.
    fn scan_reader(&self, plan: Option<&Plan>) -> Option<Tables> {
        (plan?.scans).filter(|t| self.receipt.is_none() && self.scans && !t.installed)
    }

    /// After the components commit, the first model and then the table readers, each on its own:
    /// one that fails is a note on the last screen, and the next still runs.
    fn optional(
        &mut self,
        model: Option<CatalogModel>,
        (tables, scans): (bool, bool),
        args: Vec<String>,
        fresh: bool,
        mut missed: Vec<Missed>,
        cx: &mut Context<Self>,
    ) {
        if let Some(m) = model {
            let total = m.size as f64;
            self.call(
                vec!["model".into(), "get".into(), m.file],
                cx,
                move |s, r, cx| {
                    match r {
                        Ok(_) => s.run.step("model", total, total),
                        Err(e) => missed.push(Missed::Model(download_cause(&e.message))),
                    }
                    s.optional(None, (tables, scans), args, fresh, missed, cx);
                },
            );
        } else if tables {
            self.call(vec!["tables".into(), "get".into()], cx, move |s, r, cx| {
                match r {
                    Ok(_) => s.run.step("tables", f64::INFINITY, 0.),
                    Err(e) => missed.push(Missed::Tables(download_cause(&e.message))),
                }
                s.optional(None, (false, scans), args, fresh, missed, cx);
            });
        } else if scans {
            self.call(vec!["scans".into(), "get".into()], cx, move |s, r, cx| {
                match r {
                    Ok(_) => s.run.step("scans", f64::INFINITY, 0.),
                    Err(e) => missed.push(Missed::Scans(download_cause(&e.message))),
                }
                s.optional(None, (false, false), args, fresh, missed, cx);
            });
        } else {
            self.finish(args, fresh, missed, cx);
        }
    }

    /// The processor build as a new install of the parts `args` was installing, as larch-setup's
    /// own retry runs it: only `install` takes `--flavour`.
    fn cpu_install(&self, args: &[String]) -> Vec<String> {
        // The change was rolled back, so the receipt is still the copy from before it.
        let installed = self.receipt.as_ref().filter(|_| args[0] != "modify");
        let has = |k: &str| match installed {
            Some(r) => r.components.contains_key(k),
            None => (k == "app" && self.app) || (k == "cli" && self.cli),
        };
        let mut cpu = vec!["install".to_owned()];
        cpu.extend(
            ["app", "cli"]
                .into_iter()
                .filter(|k| has(k))
                .map(|k| format!("--{k}")),
        );
        if let Some(r) = &self.receipt {
            cpu.extend(["--channel".into(), r.channel.clone()]);
        }
        cpu.extend(["--flavour".into(), "cpu".into()]);
        cpu
    }

    /// Reads the receipt as it now stands, then says how it went.
    fn finish(
        &mut self,
        args: Vec<String>,
        fresh: bool,
        missed: Vec<Missed>,
        cx: &mut Context<Self>,
    ) {
        let uninstall = args[0] == "uninstall";
        let cli_tip = fresh || args.iter().any(|a| a == "cli");
        if uninstall {
            self.receipt = None;
            self.screen = Screen::Done {
                uninstall,
                fresh,
                cli_tip: false,
                missed,
            };
            return;
        }
        self.call_as::<Option<Receipt>>(&["status"], cx, move |s, r, _| {
            if let Ok(r) = r {
                s.receipt = r;
            }
            let cli = s
                .receipt
                .as_ref()
                .is_some_and(|r| r.components.contains_key("cli"));
            s.screen = Screen::Done {
                uninstall,
                fresh,
                cli_tip: cli_tip && cli,
                missed,
            };
        });
    }

    fn uninstall(&mut self, cx: &mut Context<Self>) {
        self.screen = Screen::Loading;
        self.call_as::<Plan>(&["uninstall", "--dry-run"], cx, |s, r, _| match r {
            Ok(plan) => {
                s.purge = false;
                s.screen = Screen::Uninstall {
                    plan: Box::new(plan),
                };
            }
            Err(e) => s.failed(e, Some(Retry::Uninstall)),
        });
    }

    /// Update and repair go straight to progress: their dry run only sizes the downloads.
    fn straight(&mut self, cmd: &'static str, cx: &mut Context<Self>) {
        self.screen = Screen::Loading;
        self.call_as::<Plan>(&[cmd, "--dry-run"], cx, move |s, r, cx| match r {
            Ok(plan) => s.apply(vec![cmd.into()], Some(&plan), None, cx),
            Err(e) => s.failed(e, Some(Retry::Straight(cmd))),
        });
    }

    fn retry(&mut self, r: Retry, cx: &mut Context<Self>) {
        match r {
            Retry::Boot => self.boot(cx),
            Retry::Apply(args, plan, model) => self.apply(args, Some(&plan), model.map(|m| *m), cx),
            Retry::Cpu(_) if self.receipt.is_none() => {
                self.processor = true;
                self.first_plan(cx)
            }
            Retry::Cpu(args) => self.dry_run(args, Retry::Choose, cx),
            Retry::Uninstall => self.uninstall(cx),
            Retry::Straight(cmd) => self.straight(cmd, cx),
            Retry::Choose => self.screen = Screen::Choose,
        }
    }

    fn open_app(&mut self, cx: &mut Context<Self>) {
        match larch_setup::cli::open_app() {
            Ok(()) => cx.quit(),
            Err(e) => self.failed(Failure::new(e), None),
        }
    }
}

fn dark(a: WindowAppearance) -> bool {
    matches!(a, WindowAppearance::Dark | WindowAppearance::VibrantDark)
}

/// A click handler on the window's state.
fn on(
    cx: &mut Context<Setup>,
    f: impl Fn(&mut Setup, &mut Context<Setup>) + 'static,
) -> impl Fn(&ClickEvent, &mut Window, &mut App) + 'static {
    cx.listener(move |s, _, _, cx| {
        f(s, cx);
        cx.notify();
    })
}

// ---------- drawing ----------

impl Render for Setup {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let th = self.theme();
        let step = self.step();
        let (body, foot) = match self.screen.clone() {
            _ if self.licenses => self.licenses_page(&th, cx),
            Screen::Loading => self.loading(&th),
            Screen::Choose => self.choose(&th, cx),
            Screen::Model => self.model_screen(&th, cx),
            Screen::Review { args, plan } => self.review_screen(&th, args, *plan, cx),
            Screen::Progress { title } => self.progress(&th, title),
            Screen::Done {
                uninstall,
                fresh,
                cli_tip,
                missed,
            } => self.done(&th, uninstall, fresh, cli_tip, missed, cx),
            Screen::Failed {
                failure,
                gpu,
                retry,
            } => self.failed_screen(&th, failure, gpu, retry, cx),
            Screen::Manage => self.manage_screen(&th, cx),
            Screen::Uninstall { plan } => self.uninstall_screen(&th, *plan, cx),
        };
        div()
            .size_full()
            .flex()
            .bg(th.app)
            .text_color(th.ink)
            .font_family("Figtree")
            .text_size(u(14.))
            .child(side(
                &th,
                step,
                div()
                    .id("licenses")
                    .underline()
                    .cursor_pointer()
                    .on_click(on(cx, |s, _| s.licenses = true))
                    .child("Licenses"),
            ))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .id("pane")
                            .flex_1()
                            .min_h_0()
                            .overflow_y_scroll()
                            .px(u(40.))
                            .pt(u(36.))
                            .pb(u(20.))
                            .child(body),
                    )
                    .children(foot.map(|f| {
                        f.px(u(40.))
                            .pt(u(14.))
                            .pb(u(22.))
                            .border_t_1()
                            .border_color(th.line)
                    })),
            )
    }
}

impl Setup {
    /// Which of the fresh install's steps is on show, if any.
    fn step(&self) -> Option<usize> {
        if self.receipt.is_some() && !matches!(self.screen, Screen::Done { fresh: true, .. }) {
            return None;
        }
        match &self.screen {
            Screen::Choose => Some(0),
            Screen::Model => Some(1),
            Screen::Review { .. } => Some(2),
            Screen::Progress { .. } => Some(3),
            Screen::Done { fresh: true, .. } => Some(4),
            _ => None,
        }
    }

    /// The licenses of what this window is built from, over whatever screen is on show.
    fn licenses_page(&self, th: &Theme, cx: &mut Context<Self>) -> Page {
        let body = screen(
            th,
            "Licenses",
            "Larch is under the Apache License 2.0. This window includes the fonts below, \
             under their own license.",
        )
        .child(mono(FONT_LICENSE).text_color(th.ink2).line_height(u(18.)));
        let back = button(
            th,
            "licenses-back",
            "Back",
            Btn::Ghost,
            on(cx, |s, _| s.licenses = false),
        );
        (body, Some(footer(th, "", vec![back])))
    }

    fn loading(&self, th: &Theme) -> Page {
        let (title, text) = if self.recovering {
            (
                "Finishing an earlier change",
                "Setup was stopped before it was done. It is finishing or undoing that change first.",
            )
        } else {
            (
                "Reading this computer",
                "Setup is checking your graphics, memory and any copy of Larch already here.",
            )
        };
        let body = screen(th, title, text);
        (body, None)
    }

    fn choose(&self, th: &Theme, cx: &mut Context<Self>) -> Page {
        let modify = self.receipt.is_some();
        let have = |k: &str| {
            self.receipt
                .as_ref()
                .is_some_and(|r| r.components.contains_key(k))
        };
        let plan = self.plan.as_ref();
        let size_of = |k: &str| {
            if have(k) {
                "Installed".to_owned()
            } else {
                (plan.and_then(|p| p.components.get(k)))
                    .map(|s| size(s.download))
                    .unwrap_or_default()
            }
        };
        let same = modify && self.app == have("app") && self.cli == have("cli");
        let ready = (self.app || self.cli) && !same && !self.checking;
        let mut parts = div().flex().flex_col().gap(u(10.));
        for (k, title, line) in PARTS {
            let on_now = if k == "app" { self.app } else { self.cli };
            parts = parts.child(option(
                th,
                format!("part-{k}"),
                false,
                on_now,
                title,
                line,
                size_of(k),
                on(cx, move |s, _| {
                    if k == "app" {
                        s.app = !s.app
                    } else {
                        s.cli = !s.cli
                    }
                }),
            ));
        }
        let mut d = screen(
            th,
            if modify {
                "Add or remove parts"
            } else {
                "Install Larch"
            },
            if modify {
                "Keep the parts you use. Your models and chats stay either way."
            } else {
                "Chat, write and code with models that run on this computer. Nothing you type \
                 leaves it."
            },
        );
        if let Some(p) = plan.filter(|_| !modify) {
            d = d.child(eyebrow(th, "This computer")).child(machine(
                th,
                &p.flavour,
                p.gpu.as_ref(),
                &p.why,
            ));
        }
        if let Some(tables) = plan
            .and_then(|p| p.tables)
            .filter(|t| !modify && !t.installed)
        {
            parts = parts.child(option(
                th,
                "part-tables".into(),
                false,
                self.tables,
                "PDF table readers",
                "Docling, which reads the tables in PDFs cell by cell, with Indra OCR, a second \
                 reader Larch does not use yet. Optional: Larch reads tables less well without \
                 them.",
                size(tables.download),
                on(cx, |s, _| s.tables = !s.tables),
            ));
        }
        if let Some(scans) = plan
            .and_then(|p| p.scans)
            .filter(|t| !modify && !t.installed)
        {
            parts = parts.child(option(
                th,
                "part-scans".into(),
                false,
                self.scans,
                "Scan reader",
                "PaddleOCR-VL, which reads scanned pages and tables kept as pictures for \
                 /meta-analysis. Optional: without it Larch reads them with this Mac's own OCR. \
                 Setup downloads it from PyPI, Hugging Face and GitHub.",
                size(scans.download),
                on(cx, |s, _| s.scans = !s.scans),
            ));
        }
        d = d.child(eyebrow(th, "What to install")).child(parts);
        if let Some(p) = plan.filter(|_| !modify) {
            d = d.child(
                card(th)
                    .flex_row()
                    .items_center()
                    .gap(u(16.))
                    .py(u(14.))
                    .child(div().flex_none().text_color(th.ink2).child("Install in"))
                    // min_w_0 lets a long path wrap inside the card instead of running past it.
                    .child(
                        mono(p.root.display().to_string())
                            .flex_1()
                            .min_w_0()
                            .text_size(u(13.)),
                    ),
            );
        }
        let foot = if modify {
            ""
        } else {
            "For you only. No administrator rights needed."
        };
        let mut actions = Vec::new();
        if modify {
            actions.push(button(
                th,
                "back",
                "Back",
                Btn::Ghost,
                on(cx, |s, cx| s.manage(cx)),
            ));
        }
        actions.push(go(
            th,
            "go",
            if self.checking {
                "Checking…"
            } else {
                "Continue"
            },
            ready,
            on(cx, move |s, cx| {
                if ready {
                    s.chose(cx)
                }
            }),
        ));
        (d, Some(footer(th, foot, actions)))
    }

    fn model_screen(&self, th: &Theme, cx: &mut Context<Self>) -> Page {
        let models = self
            .plan
            .as_ref()
            .map(|p| p.models.clone())
            .unwrap_or_default();
        let picked = if self.model_picked {
            self.model.clone()
        } else {
            // Setup's pick: the largest these graphics hold, as the app's own card leads with.
            self.plan.as_ref().and_then(|p| p.first_model.clone())
        };
        let graphics = self.plan.as_ref().map_or(0, |p| p.gpu_memory);
        let mut list = div().flex().flex_col().gap(u(10.));
        for (i, m) in models.iter().enumerate() {
            let file = m.file.clone();
            list = list.child(option(
                th,
                format!("model-{i}"),
                true,
                picked.as_ref() == Some(&m.file),
                &m.display,
                &model_line(m, graphics),
                size(m.size),
                on(cx, move |s, _| {
                    s.model = Some(file.clone());
                    s.model_picked = true;
                }),
            ));
        }
        list = list.child(option(
            th,
            "model-skip".into(),
            true,
            picked.is_none(),
            // Other apps' downloads need no step here: the app's model list reads them in place
            // (larch_fetch::other_model_dirs), so this only says so.
            "Skip, or use models I already have",
            "Larch finds models from Ollama, LM Studio, the Hugging Face cache and other apps on \
             its own and lists them in Models. You can also download one there later.",
            String::new(),
            on(cx, |s, _| {
                s.model = None;
                s.model_picked = true;
            }),
        ));
        let license = (models.iter().find(|m| Some(&m.file) == picked.as_ref()))
            .map(|m| {
                format!(
                    "Downloading it accepts its license: {}",
                    m.license_url.trim_start_matches("https://")
                )
            })
            .unwrap_or_default();
        let body = screen(
            th,
            "Pick a first model",
            "Models that fit this computer. You can add others later in the app.",
        )
        .child(list)
        .child(small(th, license));
        let foot = footer(
            th,
            "",
            vec![
                button(
                    th,
                    "back",
                    "Back",
                    Btn::Ghost,
                    on(cx, |s, _| s.screen = Screen::Choose),
                ),
                go(
                    th,
                    "go",
                    if self.checking {
                        "Checking…"
                    } else {
                        "Continue"
                    },
                    !self.checking,
                    on(cx, move |s, cx| {
                        if !s.checking {
                            s.model = picked.clone();
                            s.model_picked = true;
                            s.review(cx)
                        }
                    }),
                ),
            ],
        );
        (body, Some(foot))
    }

    fn review_screen(
        &self,
        th: &Theme,
        args: Vec<String>,
        plan: Plan,
        cx: &mut Context<Self>,
    ) -> Page {
        let fresh = self.receipt.is_none();
        let model = if fresh { self.first_model() } else { None };
        let mut rows: Vec<(String, String)> = (plan.components.iter())
            .map(|(c, s)| (cap(&part_name(c)), size(s.download)))
            .collect();
        if let Some(m) = &model {
            rows.push((m.display.clone(), size(m.size)));
        }
        let tables = self.readers(Some(&plan));
        if let Some(t) = tables {
            rows.push(("PDF table readers".into(), size(t.download)));
        }
        let scans = self.scan_reader(Some(&plan));
        if let Some(t) = scans {
            rows.push(("Scan reader".into(), size(t.download)));
        }
        if let Some(at) = args.iter().position(|a| a == "--remove") {
            for k in &args[at + 1..] {
                rows.push((cap(&part_name(k)), "Remove".into()));
            }
        }
        let extra = model.as_ref().map_or(0, |m| m.size);
        let (download, need, installed) = totals(&plan, extra, &[tables, scans]);
        let room = need <= plan.free;
        let mut sum = card(th).gap(u(0.)).py(u(8.));
        for (i, (t, s)) in rows.iter().enumerate() {
            sum = sum.child(line(th, i > 0, t, s.clone(), false));
        }
        if download > 0 {
            sum = sum.child(line(th, true, "Download", size(download), true));
        }
        if installed > 0 {
            sum = sum.child(line(th, true, "Installed size", size(installed), false));
        }
        sum = sum.child(line(
            th,
            true,
            "Space needed while installing",
            format!("{} of {} free", size(need), size(plan.free)),
            false,
        ));
        let build = match plan.flavour.as_str() {
            "cpu" => ", the processor build",
            "cuda" => ", the NVIDIA build",
            "metal" => ", the Apple silicon build",
            "hip" => ", the AMD build",
            _ => "",
        };
        let label = if fresh { "Install" } else { "Apply" };
        let apply_args = args.clone();
        let p = plan.clone();
        let body = screen(
            th,
            if fresh {
                "Ready to install"
            } else {
                "Ready to change"
            },
            &format!("Larch {}{build}.", plan.version),
        )
        .child(sum)
        .when(!room, |d| {
            d.child(small(
                th,
                "There is not enough free space here. Free some up, then try again.",
            ))
        })
        .child(small(
            th,
            "Every download is checked against the Larch release key before anything is installed.",
        ));
        let foot = footer(
            th,
            "",
            vec![
                button(
                    th,
                    "back",
                    "Back",
                    Btn::Ghost,
                    on(cx, move |s, cx| {
                        if s.receipt.is_some() {
                            s.screen = Screen::Choose
                        } else if s.plan.as_ref().is_some_and(|p| !p.models.is_empty()) {
                            s.screen = Screen::Model
                        } else {
                            s.screen = Screen::Choose
                        }
                        cx.notify()
                    }),
                ),
                go(
                    th,
                    "go",
                    label,
                    room,
                    on(cx, move |s, cx| {
                        if room {
                            let model = if s.receipt.is_none() {
                                s.first_model()
                            } else {
                                None
                            };
                            s.apply(apply_args.clone(), Some(&p), model, cx)
                        }
                    }),
                ),
            ],
        );
        (body, Some(foot))
    }

    fn progress(&self, th: &Theme, title: &str) -> Page {
        let r = &self.run;
        let share = r.share();
        let now = r.tasks.get(r.at);
        let bytes: Vec<&Task> = r.tasks.iter().filter(|t| t.id != "apply").collect();
        let got: f64 = bytes.iter().map(|t| t.done.min(t.total)).sum();
        let all: f64 = bytes.iter().map(|t| t.total).sum();
        let status = match now {
            None => "Done".to_owned(),
            Some(t) if t.id == "apply" => format!("{}…", t.label),
            Some(_) => format!("{} of {}", size(got as u64), size(all as u64)),
        };
        let mut list = card(th).gap(u(0.)).py(u(6.));
        for (i, t) in r.tasks.iter().enumerate() {
            let state = (i < r.at, i == r.at);
            let right = if state.1 && t.id != "apply" && t.done > 0. {
                format!("{}%", ((t.done.min(t.total) / t.total) * 100.).floor())
            } else if t.id != "apply" {
                size(t.total as u64)
            } else {
                String::new()
            };
            list = list.child(
                div()
                    .flex()
                    .items_center()
                    .gap(u(12.))
                    .py(u(11.))
                    .when(i > 0, |d| d.border_t_1().border_color(th.line))
                    .child(tick(th, state.0, state.1))
                    .child(
                        div()
                            .flex_1()
                            .when(state.1, |d| d.font_weight(FontWeight::SEMIBOLD))
                            .text_color(if state.0 || state.1 { th.ink } else { th.ink2 })
                            .child(t.label.clone()),
                    )
                    .child(div().text_color(th.ink2).child(right)),
            );
        }
        let body = screen(
            th,
            title,
            "Keep this window open until it finishes. If you close it, setup finishes or undoes the \
             change the next time it runs.",
        )
        .child(bar(th, &[(share, th.sun.into())], 6.))
        .child(
            div()
                .flex()
                .justify_between()
                .text_color(th.ink2)
                .child(status)
                .child(format!("{}%", (share * 100.).floor())),
        )
        .child(list);
        (body, None)
    }

    fn done(
        &self,
        th: &Theme,
        uninstall: bool,
        fresh: bool,
        cli_tip: bool,
        missed: Vec<Missed>,
        cx: &mut Context<Self>,
    ) -> Page {
        if uninstall {
            let text = removed_text(self.purge, !missed.is_empty());
            let mut d = screen(th, "Larch was removed", text);
            if !missed.is_empty() {
                d = d.child(notes(
                    th,
                    th.lose,
                    missed.iter().map(|m| m.cause().into()).collect(),
                ));
            }
            if !self.run.warnings.is_empty() {
                d = d.child(notes(th, th.sun, self.run.warnings.clone()));
            }
            return (d, Some(footer(th, "", vec![close(th, Btn::Primary, cx)])));
        }
        let app = self
            .receipt
            .as_ref()
            .is_some_and(|r| r.components.contains_key("app"));
        let place = if cfg!(windows) {
            "the Start menu"
        } else if cfg!(target_os = "macos") {
            "Applications"
        } else {
            "your app menu"
        };
        let mut text = String::new();
        if app {
            text += &format!("Find Larch in {place} any time.");
        }
        // The only notes a finished install carries are failed optional downloads: said in the
        // title and a marked box, not a grey line under "ready" that reads as success. So are
        // setup's warnings, such as a graphics check that did not finish.
        let warnings = self.run.warnings.clone();
        let model = missed.iter().any(|m| matches!(m, Missed::Model(_)));
        // The table readers and the scan reader say the same in the title: readers.
        let tables = (missed.iter()).any(|m| matches!(m, Missed::Tables(_) | Missed::Scans(_)));
        let title = match (model, tables, warnings.is_empty(), fresh) {
            (true, true, ..) => {
                "Larch is installed, but the model and the PDF readers didn't download"
            }
            (true, false, ..) => "Larch is installed, but the model didn't download",
            (false, true, ..) => "Larch is installed, but the PDF readers didn't download",
            (false, false, false, _) => "Larch is installed, with a warning",
            (false, false, true, true) => "Larch is ready",
            (false, false, true, false) => "All done",
        };
        let mut d = screen(th, title, &text);
        if cli_tip {
            d = d.child(
                div()
                    .flex()
                    .items_center()
                    .gap(u(8.))
                    .text_color(th.ink2)
                    .child("In a new terminal, try")
                    .child(mono("larch chat").text_size(u(13.)).text_color(th.ink)),
            );
        }
        if !warnings.is_empty() {
            d = d.child(notes(th, th.sun, warnings));
        }
        // Each failed step's cause; the box lists them, then what still works and what to do.
        if !missed.is_empty() {
            let mut items: Vec<String> = (missed.iter())
                .map(|m| {
                    let lead = match m {
                        _ if missed.len() == 1 => "What went wrong: ",
                        Missed::Model(_) => "For the model: ",
                        Missed::Tables(_) => "For the table readers: ",
                        Missed::Scans(_) => "For the scan reader: ",
                        Missed::Left(_) => "What went wrong: ",
                    };
                    format!("{lead}{}.", m.cause())
                })
                .collect();
            items.push("Larch itself is installed and works.".into());
            items.extend(missed.iter().filter_map(|m| match m {
                Missed::Model(_) => Some(
                    "To get a model, open Larch, go to Models, then Discover, and download one there."
                        .into(),
                ),
                // Larch reads tables without them, less well (docs/documents.md#tables).
                Missed::Tables(_) => Some(
                    "To get the PDF table readers, run larch-setup tables get in a new terminal. \
                     Until then Larch reads tables itself."
                        .into(),
                ),
                // Without it scanned pages are read by the Mac's own OCR (folio::paddle).
                Missed::Scans(_) => Some(
                    "To get the scan reader, run larch-setup scans get in a new terminal. Until \
                     then Larch reads scanned pages with this Mac's OCR."
                        .into(),
                ),
                Missed::Left(_) => None,
            }));
            d = d.child(notes(th, th.lose, items));
        }
        let mut actions = vec![close(th, if app { Btn::Ghost } else { Btn::Primary }, cx)];
        if app {
            actions.push(button(
                th,
                "open",
                "Open Larch",
                Btn::Primary,
                on(cx, |s, cx| s.open_app(cx)),
            ));
        }
        (d, Some(footer(th, "", actions)))
    }

    fn failed_screen(
        &self,
        th: &Theme,
        failure: Failure,
        gpu: bool,
        retry: Option<Retry>,
        cx: &mut Context<Self>,
    ) -> Page {
        let (title, text) = if gpu {
            (
                "Your graphics card didn't pass the check",
                "Setup put everything back as it was. Larch can run on the processor instead: \
                 slower, but it works.",
            )
        } else if failure.setup {
            (
                "Setup is already at work",
                "Another Larch Setup, or an update, is changing this copy of Larch. Wait until it \
                 is done, then try again.",
            )
        } else if failure.busy {
            (
                "Close Larch first",
                "Larch is open or running in a terminal, so setup can't change it yet. Close it, \
                 then try again.",
            )
        } else if self.recovering {
            (
                "Setup couldn't settle an earlier change",
                "It was stopped before it was done, and Larch may not work until it is finished or \
                 undone. Try again. If a file is in use, restarting the computer helps.",
            )
        } else {
            (
                "Setup couldn't finish",
                "Nothing is left half done, so trying again is safe.",
            )
        };
        let mut d = screen(th, title, text);
        if !failure.setup {
            // larch-setup's own message, without its internal state suffix.
            let message = failure.message.split("; state:").next().unwrap_or_default();
            d = d.child(
                div()
                    .px(u(14.))
                    .py(u(10.))
                    .rounded(u(9.))
                    .bg(th.sunk)
                    .text_color(th.ink2)
                    .child(message.to_owned()),
            );
        }
        let mut actions = vec![close(th, Btn::Ghost, cx)];
        if let Some(r) = retry {
            let label = if gpu {
                "Install the processor build"
            } else {
                "Try again"
            };
            actions.push(button(
                th,
                "retry",
                label,
                Btn::Primary,
                on(cx, move |s, cx| s.retry(r.clone(), cx)),
            ));
        }
        (d, Some(footer(th, "", actions)))
    }

    fn manage_screen(&self, th: &Theme, cx: &mut Context<Self>) -> Page {
        let Some(r) = &self.receipt else {
            return self.loading(th);
        };
        let c = &r.components;
        let version = (c.get("app").or(c.get("cli")).or(c.get("setup")))
            .map(|c| c.version.clone())
            .unwrap_or_default();
        let runs = match (r.detect.flavour.as_str(), &r.detect.gpu) {
            ("cpu", _) => "running on the processor".to_owned(),
            (_, Some(g)) => format!("using {g}"),
            _ => "using this computer's graphics".to_owned(),
        };
        let has: Vec<&str> = (PARTS.iter())
            .filter(|(k, ..)| c.contains_key(*k))
            .map(|(k, ..)| {
                if *k == "app" {
                    "the app"
                } else {
                    "the command line"
                }
            })
            .collect();
        let mut d = screen(
            th,
            "Larch is installed",
            &format!("Version {version}, {runs}."),
        );
        if let Some(Some(u_)) = &self.check
            && let Some(v) = &u_.version
        {
            d = d.child(
                card(th)
                    .flex_row()
                    .items_center()
                    .gap(u(12.))
                    .border_color(th.accent)
                    .child(icon("down", 18., th.accent))
                    .child(div().flex_1().child(format!(
                        "Larch {v} is ready to install, {}.",
                        size(u_.download_size)
                    )))
                    .child(button(
                        th,
                        "update",
                        "Update",
                        Btn::Primary,
                        on(cx, |s, cx| s.straight("update", cx)),
                    )),
            );
        }
        let app = c.contains_key("app");
        let mut acts = card(th).gap(u(0.)).py(u(4.));
        let mut row =
            |id: &'static str, ic: &str, t: &str, line_: String, f: Action, first: bool| {
                div()
                    .id(id)
                    .flex()
                    .items_center()
                    .gap(u(14.))
                    .py(u(12.))
                    .cursor_pointer()
                    .when(!first, |d| d.border_t_1().border_color(th.line))
                    .hover(|s| s.bg(fade(th.accent, 0.05)))
                    .on_click(on(cx, move |s, cx| f(s, cx)))
                    .child(icon(ic, 18., th.ink2))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(div().font_weight(FontWeight::SEMIBOLD).child(t.to_owned()))
                            .child(div().text_size(u(13.)).text_color(th.ink2).child(line_)),
                    )
            };
        if app {
            acts = acts.child(row(
                "act-open",
                "larch",
                "Open Larch",
                "Start the app.".into(),
                Box::new(|s, cx| s.open_app(cx)),
                true,
            ));
        }
        acts = acts
            .child(row(
                "act-modify",
                "plus",
                "Add or remove parts",
                format!(
                    "Installed: {}.",
                    if has.is_empty() {
                        "setup only".to_owned()
                    } else {
                        has.join(" and ")
                    }
                ),
                Box::new(|s, _| {
                    let c = s
                        .receipt
                        .as_ref()
                        .map(|r| r.components.clone())
                        .unwrap_or_default();
                    s.app = c.contains_key("app");
                    s.cli = c.contains_key("cli");
                    s.screen = Screen::Choose;
                }),
                !app,
            ))
            .child(row(
                "act-repair",
                "settings",
                "Repair",
                "Put back anything missing or damaged.".into(),
                Box::new(|s, cx| s.straight("repair", cx)),
                false,
            ))
            .child(row(
                "act-uninstall",
                "trash",
                "Uninstall",
                "Remove Larch from this computer.".into(),
                Box::new(|s, cx| s.uninstall(cx)),
                false,
            ));
        let line_ = match (&r.pinned, &self.check) {
            (Some(v), _) => format!(
                "Updates are off: this copy is pinned to version {v}. To get updates again, run \
                 larch-setup unpin."
            ),
            (_, None) => "Checking for updates…".into(),
            (_, Some(None)) => "Couldn't check for updates.".into(),
            (_, Some(Some(u_))) if u_.version.is_none() => "You have the latest version.".into(),
            (_, Some(Some(_))) => String::new(),
        };
        let why = Some(&r.detect)
            .filter(|d| d.flavour == "cpu")
            .and_then(|d| processor_reason(&d.why));
        (
            d.child(acts)
                .child(small(th, line_))
                .children(why.map(|w| small(th, w))),
            None,
        )
    }

    fn uninstall_screen(&self, th: &Theme, plan: Plan, cx: &mut Context<Self>) -> Page {
        let what = if plan.data_size > 0 {
            format!(
                "{} of models and everything else Larch keeps in",
                size(plan.data_size)
            )
        } else {
            "Everything Larch keeps in".to_owned()
        };
        let purge = self.purge;
        let body = screen(
            th,
            "Uninstall Larch?",
            "This removes the app, the command line and setup from this computer.",
        )
        .child(
            card(th)
                .id("purge")
                .flex_row()
                .items_center()
                .gap(u(14.))
                .cursor_pointer()
                .on_click(on(cx, |s, _| s.purge = !s.purge))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .child("Also delete my models, chats and memory"),
                        )
                        .child(
                            div()
                                .text_size(u(13.))
                                .text_color(th.ink2)
                                // The window passes --yes, which keeps the Dashboard's files and
                                // any other that setup does not recognize.
                                .child(format!(
                                    "{what} {}, except the Dashboard's files and your own. To \
                                     delete those too, uninstall with larch-setup uninstall \
                                     --purge on the command line: it names each one and asks \
                                     first.",
                                    plan.data.display()
                                )),
                        ),
                )
                .child(switch(th, purge)),
        );
        let foot = footer(
            th,
            "",
            vec![
                button(
                    th,
                    "cancel",
                    "Cancel",
                    Btn::Ghost,
                    on(cx, |s, cx| s.manage(cx)),
                ),
                button(
                    th,
                    "go",
                    "Uninstall",
                    Btn::Danger,
                    on(cx, move |s, cx| {
                        let mut args = vec!["uninstall".to_owned()];
                        if s.purge {
                            args.push("--purge".into());
                        }
                        s.apply(args, Some(&plan), None, cx)
                    }),
                ),
            ],
        );
        (body, Some(foot))
    }
}

// ---------- pieces ----------

/// The side: the Larch mark and name, the fresh install's steps, and the license line with the
/// link to the licenses page.
fn side(th: &Theme, step: Option<usize>, licenses: impl IntoElement) -> Div {
    let mut steps = div().flex().flex_col().gap(u(6.));
    if let Some(at) = step {
        for (i, s) in STEPS.iter().enumerate() {
            let done = i < at;
            let now = i == at;
            steps = steps.child(
                div()
                    .flex()
                    .items_center()
                    .gap(u(12.))
                    .px(u(12.))
                    .py(u(9.))
                    .rounded(u(10.))
                    .when(now, |d| d.bg(th.cur))
                    .child(if done {
                        div()
                            .size(u(22.))
                            .rounded_full()
                            .bg(th.accent)
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(icon("check", 13., th.on_accent))
                    } else {
                        div()
                            .size(u(22.))
                            .rounded_full()
                            .border_1()
                            .border_color(if now { th.ink } else { th.line })
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(u(12.))
                            .text_color(if now { th.ink } else { th.ink3 })
                            .child((i + 1).to_string())
                    })
                    .child(
                        div()
                            .when(now, |d| d.font_weight(FontWeight::SEMIBOLD))
                            .text_color(if now || done { th.ink } else { th.ink2 })
                            .child(*s),
                    ),
            );
        }
    }
    div()
        .w(u(230.))
        .flex_none()
        .h_full()
        .flex()
        .flex_col()
        .gap(u(30.))
        .px(u(22.))
        .pt(u(34.))
        .pb(u(24.))
        .bg(th.side)
        .border_r_1()
        .border_color(th.line)
        .child(
            div()
                .flex()
                .items_center()
                .gap(u(10.))
                // The app's own logo: the still tree, cut in the sidebar's colour.
                .child(crate::tree::tree(
                    crate::tree::Tree::new(crate::tree::Mood::Ready),
                    34.,
                    225.,
                    true,
                    *th,
                    th.side,
                ))
                .child(serif("Larch", 28.)),
        )
        .child(steps)
        .child(div().flex_1())
        .child(
            div()
                .flex()
                .flex_col()
                .gap(u(8.))
                .text_size(u(12.5))
                .text_color(th.ink3)
                .child("Free and open source under the Apache License 2.0.")
                .child(licenses),
        )
}

/// A screen's title and line, with its content below.
fn screen(th: &Theme, title: &str, text: &str) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(u(16.))
        .child(serif(title.to_owned(), 32.))
        .when(!text.is_empty(), |d| {
            d.child(
                div()
                    .text_size(u(15.))
                    .text_color(th.ink2)
                    .line_height(u(22.))
                    .child(text.to_owned()),
            )
        })
}

/// A box in `color` with one line for each of `items`.
fn notes(th: &Theme, color: Rgba, items: Vec<String>) -> Div {
    card(th)
        .border_color(color)
        .bg(fade(color, 0.08))
        .text_color(th.ink)
        .children(items.into_iter().map(|text| {
            div()
                .flex()
                .gap(u(8.))
                .child("•")
                // min_w_0 lets the line wrap inside the box instead of running past it.
                .child(div().flex_1().min_w_0().child(text))
        }))
}

/// A fresh install of the picked parts, as larch-setup takes it.
fn install_args(app: bool, cli: bool, processor: bool) -> Vec<String> {
    let picked = [
        (true, "install"),
        (app, "--app"),
        (cli, "--cli"),
        (processor, "--flavour"),
        (processor, "cpu"),
    ];
    (picked.iter().filter(|(on, _)| *on))
        .map(|(_, arg)| (*arg).to_owned())
        .collect()
}

/// What an uninstall did with the data: `left` when some of it could not be deleted.
fn removed_text(purge: bool, left: bool) -> &'static str {
    match (purge, left) {
        (true, true) => "Your data was deleted too, except for the files named here.",
        // The window passes --yes, which keeps the Dashboard's files (docs/dashboard.md); a model
        // Larch only listed, in another app's folder, stays too and has a line of its own.
        (true, false) => {
            "Your chats, memory and the models in Larch's folder were deleted too. The Dashboard's \
             files, if any, are still in its dashboard folder."
        }
        (false, _) => "Your models, chats and memory are still on this computer, for next time.",
    }
}

/// A quiet line under the content.
fn small(th: &Theme, text: impl Into<SharedString>) -> Div {
    div()
        .text_size(u(13.))
        .text_color(th.ink2)
        .child(text.into())
}

/// The note and buttons at a screen's foot.
fn footer(th: &Theme, note: &str, actions: Vec<gpui::Stateful<Div>>) -> Div {
    div()
        .flex()
        .items_center()
        .gap(u(10.))
        .child(
            div()
                .flex_1()
                .text_size(u(13.))
                .text_color(th.ink2)
                .child(note.to_owned()),
        )
        .children(actions)
}

/// The primary button, dimmed while it cannot be pressed.
fn go(
    th: &Theme,
    id: &'static str,
    label: &str,
    ready: bool,
    f: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> gpui::Stateful<Div> {
    button(th, id, label.to_owned(), Btn::Primary, f).when(!ready, |b| b.opacity(0.45))
}

fn close(th: &Theme, kind: Btn, cx: &mut Context<Setup>) -> gpui::Stateful<Div> {
    button(
        th,
        "close",
        "Close",
        kind,
        cx.listener(|_, _, _, cx| cx.quit()),
    )
}

/// What Larch will run on: the graphics card, Apple silicon, or the processor.
fn machine(th: &Theme, flavour: &str, gpu: Option<&Gpu>, why: &str) -> Div {
    let (ic, name, detail, build) = match (flavour, gpu) {
        ("cpu", _) => {
            let (name, detail) = match processor_reason(why) {
                Some(reason) => ("Larch will run on the processor".to_owned(), reason),
                // The user's own choice, after the graphics failed setup's check.
                None if why.starts_with("explicit ") => (
                    "Larch will run on the processor".to_owned(),
                    "It works, just slower than on a graphics card.".to_owned(),
                ),
                None => (
                    "No supported graphics card".to_owned(),
                    "Larch will run on the processor. It works, just slower.".to_owned(),
                ),
            };
            ("gpu-chip", name, detail, "Processor build")
        }
        ("metal", g) => (
            "gpu-chip",
            g.map_or("This Mac".to_owned(), |g| g.name.clone()),
            "Larch will use this Mac's graphics.".to_owned(),
            "Metal build",
        ),
        (f, g) => {
            let mut detail = Vec::new();
            if let Some(g) = g.filter(|g| g.memory > 0) {
                detail.push(format!(
                    "{} GB",
                    (g.memory as f64 / (1u64 << 30) as f64).round()
                ));
            }
            if let Some(d) = g.and_then(|g| g.driver.as_ref()) {
                detail.push(format!("driver {d}"));
            }
            (
                "gpu-card",
                g.map_or("Your graphics card".to_owned(), |g| g.name.clone()),
                detail.join(" · "),
                if f == "cuda" {
                    "CUDA build"
                } else {
                    "GPU build"
                },
            )
        }
    };
    card(th)
        .flex_row()
        .items_center()
        .gap(u(14.))
        .child(
            div()
                .size(u(44.))
                .flex_none()
                .rounded(u(10.))
                .bg(th.sunk)
                .flex()
                .items_center()
                .justify_center()
                .child(print(ic, 24., th.sun, th.ink)),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .child(div().font_weight(FontWeight::SEMIBOLD).child(name))
                .child(div().text_size(u(13.)).text_color(th.ink2).child(detail)),
        )
        .child(
            div()
                .flex_none()
                .px(u(12.))
                .py(u(4.))
                .rounded_full()
                .border_1()
                .border_color(th.keep)
                .text_color(th.keep)
                .text_size(u(13.))
                .child(build),
        )
}

/// What keeps Larch off a graphics card this computer has, such as an old driver, from setup's
/// reason for the processor build. None when there is no card, or the user asked for the processor.
fn processor_reason(why: &str) -> Option<String> {
    let reason = why.strip_suffix("; CPU mode is slow")?;
    (reason != "no supported GPU found").then(|| format!("{}.", cap(reason)))
}

/// The line under a model: what it takes, or that it will be slow here.
fn model_line(m: &CatalogModel, gpu_memory: u64) -> String {
    match m.gpu_gb {
        Some(gb) if gb > gpu_memory as f64 / 1e9 => {
            format!("Made for {gb} GB of graphics memory, so it will be slow on this computer")
        }
        _ => format!("For computers with {} GB of memory or more", m.min_mem_gb),
    }
}

/// A choice row: a check box (or a radio when `radio`), a title and line, and a size.
#[allow(clippy::too_many_arguments)]
fn option(
    th: &Theme,
    id: String,
    radio: bool,
    on_: bool,
    title: &str,
    line_: &str,
    right: String,
    f: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> AnyElement {
    let mark = if radio {
        div()
            .size(u(20.))
            .flex_none()
            .rounded_full()
            .border_2()
            .border_color(if on_ { th.accent } else { th.line })
            .flex()
            .items_center()
            .justify_center()
            .when(on_, |d| {
                d.child(div().size(u(10.)).rounded_full().bg(th.accent))
            })
    } else {
        div()
            .size(u(20.))
            .flex_none()
            .rounded(u(5.))
            .border_2()
            .border_color(if on_ { th.accent } else { th.line })
            .when(on_, |d| d.bg(th.accent))
            .flex()
            .items_center()
            .justify_center()
            .when(on_, |d| d.child(icon("check", 12., th.on_accent)))
    };
    div()
        .id(SharedString::from(id))
        .flex()
        .items_center()
        .gap(u(14.))
        .px(u(18.))
        .py(u(13.))
        .rounded(u(14.))
        .border_2()
        .border_color(if on_ { th.accent } else { th.line })
        .bg(th.card)
        .cursor_pointer()
        .on_click(f)
        .child(mark)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .child(
                    div()
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(title.to_owned()),
                )
                .child(
                    div()
                        .text_size(u(13.))
                        .text_color(th.ink2)
                        .child(line_.to_owned()),
                ),
        )
        .child(div().flex_none().text_color(th.ink2).child(right))
        .into_any_element()
}

/// A summary row: label and value, ruled off from the row above.
fn line(th: &Theme, ruled: bool, label: &str, value: String, strong: bool) -> Div {
    div()
        .flex()
        .justify_between()
        .gap(u(16.))
        .py(u(10.))
        .when(ruled, |d| d.border_t_1().border_color(th.line))
        .when(strong, |d| d.font_weight(FontWeight::SEMIBOLD))
        .child(
            div()
                .text_color(if strong { th.ink } else { th.ink2 })
                .child(label.to_owned()),
        )
        .child(value)
}

/// A progress row's mark: a filled tick when done, a gold ring while running, a faint ring after.
fn tick(th: &Theme, done: bool, now: bool) -> Div {
    let d = div()
        .size(u(22.))
        .flex_none()
        .rounded_full()
        .flex()
        .items_center()
        .justify_center();
    if done {
        d.bg(th.accent).child(icon("check", 13., th.on_accent))
    } else {
        d.border_2()
            .border_color(if now { th.sun } else { th.line })
    }
}

/// An on/off switch.
fn switch(th: &Theme, on_: bool) -> Div {
    div()
        .w(u(38.))
        .h(u(22.))
        .flex_none()
        .rounded_full()
        .p(u(3.))
        .flex()
        .when(on_, |d| d.justify_end())
        .bg(if on_ { th.lose } else { th.line })
        .child(div().size(u(16.)).rounded_full().bg(th.card))
}

/// The cause of a failed model download in words a person can read: the transport's last
/// reason, without the signed download URL (often over a kilobyte) or larch-setup's
/// "state:/next:" recovery advice, which is about the install transaction and not the model.
fn download_cause(message: &str) -> String {
    let head = message.split("; state:").next().unwrap_or(message);
    let parts: Vec<&str> = head
        .split(": ")
        .map(str::trim)
        .filter(|p| !p.is_empty() && !p.contains("://"))
        .collect();
    let cause = parts
        .iter()
        .rev()
        .find(|p| !p.eq_ignore_ascii_case("network error") && !p.starts_with("Error encountered"))
        .or(parts.last())
        .copied()
        .unwrap_or("unknown error");
    let cause = cause.trim_end_matches('.');
    if cause.chars().count() > 160 {
        format!("{}…", cause.chars().take(160).collect::<String>())
    } else {
        cause.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(ids: &[(&str, f64)]) -> Run {
        Run {
            tasks: ids
                .iter()
                .map(|(id, total)| Task {
                    id: id.to_string(),
                    label: id.to_string(),
                    total: *total,
                    done: 0.,
                })
                .collect(),
            ..Default::default()
        }
    }

    /// A failed download's note names the cause, not the signed URL or the setup recovery advice.
    #[test]
    fn a_failed_download_names_its_cause_without_the_url() {
        let url = format!(
            "https://us.aws.cdn.hf.co/xet-bridge-us/69a1?X-Xet-Cas-Uid=public&Policy={}",
            "x".repeat(1400)
        );
        let message = format!(
            "model download: download request failed: {url}: Network Error: Network Error: Error \
             encountered in the status line: Connection reset by peer (os error 54); state: inspect \
             status; any in-flight journal is retained for recovery; next: run larch-setup repair, \
             or retry the command"
        );
        let cause = download_cause(&message);
        assert_eq!(cause, "Connection reset by peer (os error 54)");
        assert!(!download_cause(&message).contains("repair"));
        assert_eq!(
            download_cause("not enough disk space"),
            "not enough disk space"
        );
        assert!(download_cause(&"y".repeat(500)).chars().count() <= 161);
    }

    /// A later row's progress finishes every row before it, and a finished row moves on.
    /// The window carries the license of every font built into it, as the OFL asks.
    #[test]
    fn the_licenses_page_holds_the_license_of_every_built_in_font() {
        assert!(FONT_LICENSE.contains("SIL Open Font License, Version 1.1"));
        for font in crate::FILES.iter().filter_map(|f| f.strip_prefix("fonts/")) {
            let family = font
                .split('-')
                .next()
                .unwrap()
                .replace("JetBrainsMono", "JetBrains Mono");
            assert!(
                FONT_LICENSE.contains(&format!("The {family} Project Authors")),
                "{font}"
            );
        }
    }

    #[test]
    fn progress_moves_down_the_rows_by_bytes() {
        let mut r = run(&[("app", 100.), ("cli", 300.), ("apply", 32.)]);
        r.step("app", 50., 100.);
        assert_eq!((r.at, r.share()), (0, 50. / 432.));
        r.step("cli", f64::INFINITY, 0.);
        assert_eq!(r.at, 2);
        assert_eq!(r.tasks[0].done, 100.);
        r.step("apply", 1., 1.);
        assert_eq!(r.at, 3);
        // An event for a component the plan did not list changes nothing.
        r.step("cuda", 5., 10.);
        assert_eq!(r.at, 3);
    }

    fn plan(more: serde_json::Value) -> Plan {
        let mut v = serde_json::json!({
            "version": "0.1.0", "flavour": "cuda", "gpu": null, "download": 6, "required": 7,
            "free": 9, "root": "/r", "data": "/d", "data_size": 0,
            "components": {"app": {"download": 1, "unpack": 2}, "cuda": {"download": 5, "unpack": 9}},
        });
        for (k, field) in more.as_object().unwrap() {
            v[k] = field.clone();
        }
        serde_json::from_value(v).unwrap()
    }

    /// The rows follow setup's own download order: in another one, a later row's first progress
    /// would mark the rows above it done, and the bar would jump ahead and back.
    #[test]
    fn the_progress_rows_are_in_the_order_setup_downloads() {
        let ids = |r: &Run| r.tasks.iter().map(|t| t.id.clone()).collect::<Vec<_>>();
        let args = ["install".to_owned()];
        let p = plan(serde_json::json!({"order": ["cuda", "app"]}));
        let mut r = Run::new(&args, Some(&p), None);
        assert_eq!(ids(&r), ["cuda", "app", "apply"]);
        let mut last = 0.;
        for (id, done) in [("cuda", 1.), ("cuda", 5.), ("app", 1.), ("apply", 0.)] {
            r.step(id, done, 0.);
            assert!(r.share() >= last, "{id} went back");
            last = r.share();
        }
        // A part the order leaves out still has its row.
        let p = plan(serde_json::json!({"order": ["cuda"]}));
        assert_eq!(
            ids(&Run::new(&args, Some(&p), None)),
            ["cuda", "app", "apply"]
        );
        assert_eq!(ids(&Run::new(&["uninstall".into()], None, None)), ["apply"]);
    }

    /// A card with an old driver, or without access to it, is something the user can fix.
    #[test]
    fn the_processor_build_says_what_keeps_the_graphics_card_out() {
        assert_eq!(
            processor_reason("GPU: driver 572.83 is too old; update it; CPU mode is slow").unwrap(),
            "GPU: driver 572.83 is too old; update it."
        );
        assert_eq!(
            processor_reason("add yourself to the render group; CPU mode is slow").unwrap(),
            "Add yourself to the render group."
        );
        for none in [
            "no supported GPU found; CPU mode is slow",
            "explicit CPU mode is slow",
            "",
        ] {
            assert_eq!(processor_reason(none), None);
        }
    }

    /// A model for more graphics memory than this computer has says so under its name.
    #[test]
    fn a_model_too_large_for_the_graphics_says_so() {
        let model = |gpu_gb: serde_json::Value| -> CatalogModel {
            serde_json::from_value(
                serde_json::json!({"display": "M", "repo": "o/r", "file": "m",
                "revision": "a", "sha256": "b", "size": 4, "min_mem_gb": 8, "gpu_gb": gpu_gb,
                "license_url": "l"}),
            )
            .unwrap()
        };
        let four = 4 << 30;
        assert!(model_line(&model(18.into()), four).contains("18 GB of graphics memory"));
        for fits in [0.into(), 4.into(), Value::Null] {
            assert!(model_line(&model(fits), four).contains("8 GB of memory or more"));
        }
    }

    /// Once the graphics failed setup's check, going back and on again keeps the processor build.
    #[test]
    fn a_fresh_install_keeps_the_processor_build_it_fell_back_to() {
        let args = install_args(true, false, true);
        assert_eq!(args, ["install", "--app", "--flavour", "cpu"]);
        assert_eq!(
            install_args(true, true, false),
            ["install", "--app", "--cli"]
        );
    }

    /// Nothing that stayed is called deleted.
    #[test]
    fn the_last_screen_of_an_uninstall_says_what_stayed() {
        assert!(removed_text(false, false).contains("still on this computer"));
        assert!(removed_text(true, false).contains("models in Larch's folder"));
        assert!(removed_text(true, true).contains("except for the files named here"));
    }

    #[test]
    fn sizes_read_as_people_say_them() {
        assert_eq!(size(17_117_951_808), "17.1 GB");
        assert_eq!(size(96_400_000), "96 MB");
        assert_eq!(size(10), "1 MB");
        assert_eq!(size(0), "0 MB");
    }

    /// The plan a `--dry-run` prints reads, models and all.
    #[test]
    fn a_dry_run_plan_reads() {
        let plan: Plan = serde_json::from_value(serde_json::json!({
            "version": "0.1.0", "flavour": "cuda", "why": "",
            "gpu": {"vendor": "nvidia", "name": "GPU", "memory": 17179869184u64, "driver": "581.57",
                    "cc": "12.0", "gfx": null, "pnp": null, "verified": true},
            "components": {"app": {"download": 1, "unpack": 2}},
            "download": 1, "required": 3, "free": 9, "root": "/r", "data": "/d", "data_size": 0,
            "order": ["app"], "gpu_memory": 17179869184u64, "first_model": "m.gguf",
            "models": [{"display": "M", "repo": "o/r", "file": "m.gguf", "revision": "a",
                        "sha256": "b", "size": 4, "min_mem_gb": 8, "license_url": "https://l"}]
        }))
        .unwrap();
        assert_eq!(plan.first_model.as_deref(), Some("m.gguf"));
        assert_eq!(plan.models[0].display, "M");
        assert_eq!(plan.components["app"].unpack, 2);
        // A release without the table readers says null; one with them, their sizes.
        assert!(plan.tables.is_none());
        assert_eq!(totals(&plan, 4, &[None]), (5, 7, 6));
        let plan: Plan = serde_json::from_value(serde_json::json!({
            "version": "0.1.0", "flavour": "metal", "gpu": null, "download": 1, "required": 3,
            "free": 9, "root": "/r", "data": "/d", "data_size": 0,
            "components": {"app": {"download": 1, "unpack": 2}},
            "tables": {"download": 5, "unpacked": 12, "required": 20, "installed": false}
        }))
        .unwrap();
        let tables = plan.tables.unwrap();
        assert_eq!(
            (
                tables.download,
                tables.unpacked,
                tables.required,
                tables.installed
            ),
            (5, 12, 20, false)
        );
        // The readers count in every sum: the window must not call 9 bytes free enough for them.
        assert_eq!(totals(&plan, 4, &[Some(tables)]), (10, 27, 18));
        // The scan reader, where setup offers it, counts on top of the table readers.
        let plan: Plan = serde_json::from_value(serde_json::json!({
            "version": "0.1.0", "flavour": "metal", "gpu": null, "download": 1, "required": 3,
            "free": 9, "root": "/r", "data": "/d", "data_size": 0,
            "components": {"app": {"download": 1, "unpack": 2}},
            "scans": {"download": 7, "unpacked": 30, "required": 40, "installed": false}
        }))
        .unwrap();
        assert!(plan.tables.is_none());
        let scans = plan.scans.unwrap();
        assert_eq!(totals(&plan, 4, &[Some(tables), Some(scans)]), (17, 67, 48));
    }
}
