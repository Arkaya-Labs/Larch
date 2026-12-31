//! Settings › Advanced: the context window, the device and engine, the local API server, the
//! Hugging Face token and Hub, what Larch takes on disk, and what a bug report needs. Every
//! figure is read from the core (larch-app); nothing here is estimated.

use std::path::Path;

use gpui::{
    App, AppContext, ClipboardItem, Context, Div, Entity, Hsla, ParentElement, Styled, div,
    prelude::FluentBuilder,
};
use larch_app::SEARCH_PROVIDERS;
use larch_app::contract::*;

use crate::input::TextInput;
use crate::logic;
use crate::pages::{click, field, home_short, set, version_line};
use crate::tasks::thousands;
use crate::theme::{Theme, fade};
use crate::ui::*;

/// The fixed windows offered beside Auto and Custom.
const PRESETS: [u32; 3] = [8192, 16384, 32768];
/// The segmented control's labels: Auto, the presets, Custom.
const WINDOWS: [&str; 5] = ["Auto", "8K", "16K", "32K", "Custom"];
/// The search services a key can be saved for, in `larch_app::SEARCH_PROVIDERS`' order.
const SEARCH_NAMES: [&str; 4] = ["Brave", "Serper", "Tavily", "Exa"];
/// The disk bar's width.
const BAR_W: f32 = 560.;

/// The tab's own state, kept on `Ecl` (`adv`).
pub struct Advanced {
    /// The custom context window being typed.
    pub ctx_in: Entity<TextInput>,
    /// Custom is picked, so its field shows even before a custom window is saved.
    pub ctx_custom: bool,
    /// The Hugging Face token being typed; shown masked and never copied out.
    pub token_in: Entity<TextInput>,
    /// A saved token is being replaced, so the field shows again.
    pub token_edit: bool,
    /// The Hub address being typed.
    pub hub_in: Entity<TextInput>,
    /// The web search key being typed; shown masked and never copied out.
    pub key_in: Entity<TextInput>,
    /// Which of `SEARCH_PROVIDERS` the typed key is for.
    pub key_for: usize,
    /// What the data folder and libraries take, read when the tab opens; `None` until then.
    pub disk: Option<DiskUse>,
    /// The diagnostics preview is open.
    pub diag_open: bool,
    /// "Reset…" was pressed and waits for its confirmation.
    pub reset_ask: bool,
    /// Why this machine's GPU goes unused, read once at start (`larch_app::unused_gpu`).
    pub unused_gpu: Option<String>,
    /// Bumped as each save on the tab starts: a state read when the tab opened that answers after
    /// it is older than the save's and dropped.
    pub saves: u64,
    /// Bumped by each disk scan asked for, so only the latest one's figures are shown.
    pub disks: u64,
}

impl Advanced {
    pub fn new(cx: &mut Context<Ecl>, th: Theme) -> Advanced {
        let one = |cx: &mut Context<Ecl>, ph: &str, secret: bool| {
            cx.new(|cx| {
                let mut t = TextInput::new(cx, ph, false, 1, th);
                t.secret = secret;
                t
            })
        };
        Advanced {
            ctx_in: one(cx, "24576", false),
            ctx_custom: false,
            token_in: one(cx, "hf_…", true),
            token_edit: false,
            hub_in: one(cx, "https://huggingface.co", false),
            key_in: one(cx, "Paste the key", true),
            key_for: 0,
            disk: None,
            diag_open: false,
            reset_ask: false,
            unused_gpu: None,
            saves: 0,
            disks: 0,
        }
    }
}

/// Which of `WINDOWS` the saved window `saved` is: Auto for none, a preset's own, else Custom.
fn window_choice(saved: Option<u32>, custom: bool) -> usize {
    match saved {
        _ if custom => 4,
        None => 0,
        Some(n) => PRESETS.iter().position(|&p| p == n).map_or(4, |i| i + 1),
    }
}

/// A typed window: digits, with `k` for thousands of 1,024 ("24k"), and separators ignored.
fn parse_window(text: &str) -> Result<u32, String> {
    let t: String = text
        .chars()
        .filter(|c| !matches!(c, ',' | '_' | ' '))
        .collect();
    let (digits, scale) = match t.strip_suffix(['k', 'K']) {
        Some(d) => (d, 1024),
        None => (t.as_str(), 1),
    };
    (digits.parse::<u32>().ok())
        .and_then(|n| n.checked_mul(scale))
        .filter(|&n| n > 0)
        .ok_or_else(|| "Type the window in tokens, as 24576 or 24k.".to_owned())
}

/// Bytes as "1.4 GB" or "212 MB".
fn size(b: u64) -> String {
    const MIB: f64 = 1024. * 1024.;
    if b as f64 >= 1024. * MIB {
        logic::gb(b)
    } else if b >= 1024 * 1024 {
        format!("{:.0} MB", b as f64 / MIB)
    } else if b > 0 {
        format!("{} KB", b.div_ceil(1024))
    } else {
        "0 B".into()
    }
}

/// The text Copy diagnostics puts on the clipboard: versions, the device and the engine's state,
/// for a bug report. It names no file, folder, chat, person, Hub address or token, so it can be
/// pasted anywhere.
pub fn diagnostics(
    version: &str,
    st: &AppState,
    model: Option<(&str, &str)>,
    unused_gpu: Option<&str>,
    window_now: Option<u32>,
    server: Option<&Result<(u16, String), String>>,
    disk: Option<&DiskUse>,
) -> String {
    let mut out = vec![
        version.to_owned(),
        format!("OS: {} {}", std::env::consts::OS, std::env::consts::ARCH),
    ];
    let device = if st.device.is_empty() {
        "CPU"
    } else {
        &st.device
    };
    let memory = st.gpu_total_bytes.map_or(String::new(), |b| {
        format!(
            " · {} total, {} free at start",
            logic::gb(b),
            st.gpu_free_bytes.map_or("?".into(), logic::gb)
        )
    });
    out.push(format!("Device: {device}{memory}"));
    if let Some(why) = unused_gpu {
        out.push(format!("GPU unused: {why}"));
    }
    out.push(match model {
        Some((arch, quant)) => format!("Model: {arch} {quant}"),
        None if st.model.is_some() => "Model: loaded".into(),
        None => "Model: none".into(),
    });
    out.push(format!(
        "Engine: {:?} · restarts {} · last fault {}",
        st.health,
        st.engine_restarts,
        st.last_fault.as_deref().unwrap_or("none")
    ));
    out.push(format!(
        "Context window: {}{}{}",
        st.max_context
            .map_or("Auto".into(), |n| thousands(n.into())),
        if st.max_context_pending {
            " (from the next start)"
        } else {
            ""
        },
        window_now.map_or(String::new(), |n| format!(
            " · in use {}",
            thousands(n.into())
        ))
    ));
    out.push(format!(
        "Vision: {}",
        match (&st.vision_error, st.vision) {
            (Some(_), _) => "projector failed to load",
            (None, true) => "on",
            (None, false) => "off",
        }
    ));
    out.push(format!(
        "Local server: {}",
        match server {
            None => "not checked".into(),
            Some(Ok((code, _))) => format!("HTTP {code}"),
            Some(Err(_)) => "not reachable".into(),
        }
    ));
    out.push(format!(
        "Hugging Face: {} Hub · token {}",
        if st.hf_endpoint_env {
            "environment"
        } else if st.hf_endpoint == "https://huggingface.co" {
            "default"
        } else {
            "custom"
        },
        if st.hf_token_env {
            "from environment"
        } else if st.hf_token.is_some() {
            "saved"
        } else {
            "none"
        }
    ));
    out.push(format!(
        "Tasks may use the web: {} · Documents kept ready: {}",
        st.tasks_web, st.docs_keep_ready
    ));
    if let Some(d) = disk {
        out.push(format!(
            "Disk: models {}, faster copies {}, kept documents {}, web pages {}, logs {}, chats {}, other {}",
            size(d.models),
            size(d.faster),
            size(d.doc_cache),
            size(d.web),
            size(d.logs),
            size(d.chats),
            size(d.other)
        ));
    }
    out.join("\n")
}

impl Ecl {
    /// Opening the tab: reads the app state and disk use again, and puts the saved values in the
    /// fields.
    pub fn open_advanced(&mut self, cx: &mut Context<Self>) {
        self.adv.reset_ask = false;
        self.adv.token_edit = false;
        self.adv.ctx_custom = false;
        let hub = self.st.hf_endpoint.clone();
        self.adv.hub_in.update(cx, |t, cx| t.set_text(&hub, cx));
        if let Some(n) = self.st.max_context.filter(|n| !PRESETS.contains(n)) {
            self.adv
                .ctx_in
                .update(cx, |t, cx| t.set_text(&n.to_string(), cx));
        }
        // `--demo` has no core to read, and opening a tab is no command to refuse.
        if self.core.is_none() {
            return;
        }
        // The state first, on its own: the disk scan can take a while, and a save made meanwhile
        // must not be undone by an older state landing after it.
        let saves = self.adv.saves;
        self.call(
            cx,
            |c| Ok(c.app_state()),
            move |s, st, cx| {
                if s.adv.saves != saves {
                    return;
                }
                // The Hub field follows what is in use, unless it is being typed in.
                if s.adv.hub_in.read(cx).text == s.st.hf_endpoint {
                    let hub = st.hf_endpoint.clone();
                    s.adv.hub_in.update(cx, |t, cx| t.set_text(&hub, cx));
                }
                s.st = st;
            },
        );
        self.adv.disks += 1;
        let disks = self.adv.disks;
        self.call(
            cx,
            |c| Ok(c.disk_use()),
            move |s, disk, _| {
                if s.adv.disks == disks {
                    s.adv.disk = Some(disk);
                }
            },
        );
    }

    /// Resets the window settings and saves them; if the save fails, the settings saved before
    /// stay, on screen too, and the toast says why.
    fn reset_look(&mut self) {
        let was = self.prefs.clone();
        self.prefs.reset_look();
        if self.core.is_some()
            && let Err(e) = self.prefs.save(&self.data)
        {
            self.prefs = was;
            self.say(format!("Window settings were not reset: {e}"));
            return;
        }
        self.say("Window settings reset.");
    }

    /// Checks the local API server on the Connect page's port; its answer shows on both pages.
    pub fn check_server(&mut self, cx: &mut Context<Self>) {
        let p = self.port_in.read(cx).text.clone();
        self.server_checks += 1;
        let check = self.server_checks;
        match logic::port(&p) {
            Err(e) => {
                self.server = Some(Err(e));
                self.server_for = p;
            }
            Ok(port) => {
                let task = cx.background_spawn(async move {
                    larch_app::connections::local_server_status(port, None)
                });
                cx.spawn(async move |this, cx| {
                    let r = task.await;
                    this.update(cx, |s, cx| {
                        if s.server_checks != check {
                            return;
                        }
                        s.server = Some(r.map(|r| (r.status, r.body.to_string())));
                        s.server_for = p;
                        cx.notify()
                    })
                    .ok();
                })
                .detach();
            }
        }
    }

    /// The last check's answer, while the port field still holds the port it checked; a port
    /// typed since is not checked yet.
    pub fn server_now(&self, cx: &App) -> Option<&Result<(u16, String), String>> {
        self.server
            .as_ref()
            .filter(|_| self.port_in.read(cx).text == self.server_for)
    }

    /// Saves the context window and shows the app state that says when it applies.
    fn save_window(&mut self, n: Option<u32>, cx: &mut Context<Self>) {
        self.adv.saves += 1;
        self.call(
            cx,
            move |c| {
                c.set_max_context(n)?;
                Ok(c.app_state())
            },
            move |s, st, _| {
                s.adv.ctx_custom = n.is_some_and(|n| !PRESETS.contains(&n));
                s.st = st;
                s.say(if s.st.max_context_pending {
                    "Saved. The new window applies the next time Larch starts."
                } else {
                    "Saved."
                });
            },
        );
    }

    fn save_token(&mut self, cx: &mut Context<Self>) {
        let token = self.adv.token_in.read(cx).text.trim().to_owned();
        if token.is_empty() {
            self.say("Paste a token first.");
            return;
        }
        self.adv.saves += 1;
        self.call(
            cx,
            move |c| {
                c.set_hf_token(Some(&token))?;
                Ok(c.app_state())
            },
            |s, st, cx| {
                s.adv.token_in.update(cx, |t, cx| t.set_text("", cx));
                s.adv.token_edit = false;
                s.st = st;
                s.hf_forget();
                s.say("Token saved.");
            },
        );
    }

    /// Saves the typed web search key for the picked provider, or with `remove` takes the saved
    /// provider's key away.
    fn save_search_key(&mut self, remove: Option<String>, cx: &mut Context<Self>) {
        let key = self.adv.key_in.read(cx).text.trim().to_owned();
        if remove.is_none() && key.is_empty() {
            self.say("Paste a key first.");
            return;
        }
        let removed = remove.is_some();
        let provider = remove.unwrap_or_else(|| SEARCH_PROVIDERS[self.adv.key_for].to_owned());
        self.adv.saves += 1;
        self.call(
            cx,
            move |c| {
                c.set_search_key(&provider, (!removed).then_some(key.as_str()))?;
                Ok(c.app_state())
            },
            move |s, st, cx| {
                s.adv.key_in.update(cx, |t, cx| t.set_text("", cx));
                s.st = st;
                s.say(if removed {
                    "Search key removed."
                } else {
                    "Search key saved. Web search uses it from the next search."
                });
            },
        );
    }

    fn remove_token(&mut self, cx: &mut Context<Self>) {
        self.adv.saves += 1;
        self.call(
            cx,
            |c| {
                c.set_hf_token(None)?;
                Ok(c.app_state())
            },
            |s, st, _| {
                s.st = st;
                s.hf_forget();
                s.say("Token removed.");
            },
        );
    }

    fn save_hub(&mut self, url: Option<String>, cx: &mut Context<Self>) {
        self.adv.saves += 1;
        self.call(
            cx,
            move |c| {
                c.save_hf_endpoint(url.as_deref())?;
                Ok(c.app_state())
            },
            |s, st, cx| {
                let hub = st.hf_endpoint.clone();
                s.adv.hub_in.update(cx, |t, cx| t.set_text(&hub, cx));
                // HF_TOKEN goes to whichever Hub is in use; a saved token only to its own.
                let sends = st.hf_token_env && st.hf_endpoint != "https://huggingface.co";
                let elsewhere = !st.hf_token_env
                    && (st.hf_token_hub.as_ref()).is_some_and(|h| *h != st.hf_endpoint);
                s.st = st;
                s.hf_forget();
                s.say(if sends {
                    "Hub saved. Search and downloads use it now, and send it HF_TOKEN only over https or to this computer."
                } else if elsewhere {
                    "Hub saved. Search and downloads use it now, without your saved token, which is for another Hub."
                } else {
                    "Hub saved. Search and downloads use it now."
                });
            },
        );
    }

    fn clear_documents(&mut self, cx: &mut Context<Self>) {
        // Its figures are newer than a scan the tab started before it.
        self.adv.disks += 1;
        let disks = self.adv.disks;
        self.call(
            cx,
            |c| {
                // Measured around the clear, not when the tab opened: a chat may have kept or
                // dropped documents since.
                let before = c.disk_use().doc_cache;
                let n = c.clear_kept_documents()?;
                let disk = c.disk_use();
                Ok((n, before.saturating_sub(disk.doc_cache), disk))
            },
            move |s, (n, freed, disk), _| {
                if s.adv.disks == disks {
                    s.adv.disk = Some(disk);
                }
                s.say(match n {
                    0 => "No kept documents to clear.".to_owned(),
                    _ => format!(
                        "Cleared {} · {} freed. Chats read them again when asked.",
                        if n == 1 {
                            "1 kept document".to_owned()
                        } else {
                            format!("{n} kept documents")
                        },
                        size(freed)
                    ),
                });
            },
        );
    }

    /// Opens `rel` under the data folder in the system's file manager, or says it is not there.
    fn open_data(&mut self, rel: &str, missing: &str, cx: &mut Context<Self>) {
        let path = Path::new(&self.st.data_dir).join(rel);
        if self.st.data_dir.is_empty() || !path.is_dir() {
            self.say(missing);
            return;
        }
        cx.open_with_system(&path);
    }

    fn copy_diagnostics(&mut self, cx: &mut Context<Self>) {
        let text = self.diagnostics_text(cx);
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.say("Diagnostics copied.");
    }

    fn diagnostics_text(&self, cx: &App) -> String {
        let model = (self.st.model.as_ref())
            .and_then(|p| self.models.iter().find(|m| &m.path == p))
            .map(|m| (m.arch.as_str(), m.quant.as_str()));
        diagnostics(
            &version_line(self),
            &self.st,
            model,
            self.adv.unused_gpu.as_deref(),
            window_now(self),
            self.server_now(cx),
            self.adv.disk.as_ref(),
        )
    }
}

/// The window the loaded engine runs with (its `max_context` knob), when a model is loaded.
fn window_now(s: &Ecl) -> Option<u32> {
    s.st.model.as_ref()?;
    let k = s.knobs.iter().find(|k| k.name == "max_context")?;
    (k.value >= 1.).then_some(k.value as u32)
}

/// A section's eyebrow, with room above it.
fn section(th: &Theme, title: &'static str) -> Div {
    div()
        .pt(u(30.))
        .pb(u(6.))
        .border_b_1()
        .border_color(th.line)
        .child(eyebrow(th, title))
}

/// A row's sentence of help, under its control.
fn help(th: &Theme, text: impl Into<gpui::SharedString>) -> Div {
    div()
        .text_size(u(13.))
        .text_color(th.ink3)
        .child(text.into())
}

/// A column: the control, then its help. No wider than its row, so help text wraps and a
/// fixed-width control (the disk bar) stays on the page in a narrow window.
fn stack() -> Div {
    (div().flex_1().min_w_0().max_w_full())
        .flex()
        .flex_col()
        .gap(u(8.))
}

/// A wrapping row of controls, no wider than its row.
fn line() -> Div {
    (div().max_w_full().flex().flex_wrap())
        .items_center()
        .gap(u(10.))
}

/// A status dot.
fn dot(c: impl Into<Hsla>) -> Div {
    div().size(u(9.)).flex_none().rounded_full().bg(c.into())
}

/// The tab's body.
pub fn page(s: &Ecl, th: &Theme, cx: &mut Context<Ecl>) -> Div {
    let th2 = *th;
    let st = &s.st;
    let a = &s.adv;

    // Model and memory.
    let choice = window_choice(st.max_context, a.ctx_custom);
    let window_help = match (choice, window_now(s)) {
        (0, now) => {
            let most = match st.adaptive.on {
                true => "usually 32,768 tokens at most in adaptive mode",
                false => "up to the model's own",
            };
            let now = now.map_or(String::new(), |n| {
                format!(" Now {} tokens for the loaded model.", thousands(n.into()))
            });
            format!("As much as memory holds, {most}.{now}")
        }
        (_, Some(actual)) if !st.max_context_pending && st.max_context.is_some() => format!(
            "Requested {} tokens; currently using {}. The model and available memory may limit the window. Choose Auto to reset.",
            thousands(st.max_context.unwrap_or(actual).into()),
            thousands(actual.into())
        ),
        _ => "Requests this window on the next start. The model and available memory may limit it; Larch tries smaller windows if it cannot fit. Choose Auto to reset."
            .to_owned(),
    };
    let window = stack()
        .child(
            line()
                .child(seg(
                    th,
                    "ctx",
                    &WINDOWS,
                    choice,
                    set(cx, |s, i, cx| match i {
                        0 => s.save_window(None, cx),
                        1..=3 => s.save_window(Some(PRESETS[i - 1]), cx),
                        _ => s.adv.ctx_custom = true,
                    }),
                ))
                .when(choice == 4, |d| {
                    d.child(
                        div()
                            .w(u(130.))
                            .child(field(th, a.ctx_in.clone()).font_family("JetBrains Mono")),
                    )
                    .child(button(
                        th,
                        "ctx-save",
                        "Save",
                        Btn::Outline,
                        click(cx, |s, cx| {
                            let text = s.adv.ctx_in.read(cx).text.clone();
                            match parse_window(&text) {
                                Ok(n) => s.save_window(Some(n), cx),
                                Err(e) => s.say(e),
                            }
                        }),
                    ))
                })
                .when(st.max_context_pending, |d| {
                    d.child(tag(th, "Applies after restart"))
                }),
        )
        .child(help(th, window_help));

    let device_name = if st.device.is_empty() {
        "CPU".to_owned()
    } else {
        st.device.clone()
    };
    let memory = s.gpu_bytes().map(|total| {
        let free = st.gpu_free_bytes.map_or(String::new(), |f| {
            format!(" · {} was free when Larch started", logic::gb(f))
        });
        format!("{} total{free}", logic::gb(total))
    });
    let device = stack()
        .child(div().text_size(u(14.)).child(device_name))
        .children(memory.map(|m| help(th, m)))
        .children(a.unused_gpu.as_ref().map(|why| {
            div().text_size(u(13.5)).text_color(th.lose).child(format!(
                "Replies run on the CPU, not your GPU: {why}. Fix that and restart Larch to use it."
            ))
        }));

    let (engine_color, engine_text) = match st.health {
        Health::Empty => (th.ink3, "No model loaded".to_owned()),
        Health::Loading => (th.eyebrow, "Loading a model".to_owned()),
        Health::Failed => (
            th.lose,
            "Stopped: the GPU stopped responding. Restart Larch.".to_owned(),
        ),
        Health::Ready => (
            th.keep,
            format!(
                "Ready · {} · {}",
                match st.engine_restarts {
                    1 => "1 restart".to_owned(),
                    n => format!("{n} restarts"),
                },
                st.last_fault
                    .as_ref()
                    .map_or("no faults".to_owned(), |f| format!("last fault {f}"))
            ),
        ),
    };
    let engine = line()
        .child(
            div()
                .flex()
                .items_center()
                .gap(u(8.))
                .text_size(u(14.))
                .child(dot(engine_color))
                .child(engine_text),
        )
        .child(button(
            th,
            "adv-engine",
            "Open Engine page",
            Btn::Ghost,
            click(cx, |s, cx| s.go(Page::Engine, cx)),
        ));

    // Local API server.
    let port = s.port_in.read(cx).text.clone();
    let address = logic::port(&port)
        .ok()
        .map(|p| format!("http://127.0.0.1:{p}"));
    let (server_color, server_text) = match s.server_now(cx) {
        None => (th.ink3, "Not checked yet.".to_owned()),
        Some(Ok((200, _))) => (
            th.keep,
            format!(
                "Running at {}",
                address.clone().unwrap_or_else(|| "this computer".into())
            ),
        ),
        Some(Ok((code, _))) => (th.lose, logic::http_message(*code)),
        Some(Err(e)) => (th.ink3, e.clone()),
    };
    let server = stack()
        .child(
            line()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(u(8.))
                        .text_size(u(14.))
                        .child(dot(server_color))
                        .child(server_text),
                )
                .child(button(
                    th,
                    "adv-check",
                    "Check now",
                    Btn::Ghost,
                    click(cx, Ecl::check_server),
                ))
                .children(address.map(|addr| {
                    button(
                        &th2,
                        "adv-copy-url",
                        "Copy address",
                        Btn::Ghost,
                        click(cx, move |s, cx| {
                            cx.write_to_clipboard(ClipboardItem::new_string(addr.clone()));
                            s.say("Address copied.");
                        }),
                    )
                })),
        )
        .child(help(
            th,
            format!(
                "Start it with larch serve --port {}. OpenAI endpoints (/v1/chat/completions, /v1/responses), Anthropic's /v1/messages and /health.",
                if port.is_empty() { "8080" } else { port.as_str() }
            ),
        ));
    let clients = stack()
        .child(line().child(button(
            th,
            "adv-connect",
            "Open Connect apps",
            Btn::Ghost,
            click(cx, |s, cx| s.go(Page::Connect, cx)),
        )))
        .child(help(
            th,
            "Ready-to-copy setup for curl, Python, the OpenAI and Anthropic SDKs, Claude Code and MCP.",
        ));

    // Downloads.
    let token = if st.hf_token_env {
        stack().child(
            div()
                .text_size(u(14.))
                .child("Using HF_TOKEN from the environment, which wins over a token saved here."),
        )
    } else {
        let saved = st.hf_token.clone().filter(|_| !a.token_edit);
        // A saved token is sent only to the Hub it was saved for, which may not be the one below.
        let for_hub = match st.hf_token_hub.as_ref().filter(|_| saved.is_some()) {
            Some(hub) if *hub == st.hf_endpoint => format!(
                "Saved for {hub}, the Hub below, and sent to that Hub alone, only over https or to this computer. Kept in the data folder, readable by you alone."
            ),
            Some(hub) => format!(
                "Saved for {hub}, and sent to that Hub alone, only over https or to this computer: not to the Hub below. Replace it to save a token for the Hub below."
            ),
            None => "For gated models whose license you accepted on huggingface.co, or your mirror's own token. Saved for the Hub below and sent to that Hub alone, only over https or to this computer. Kept in the data folder, readable by you alone.".into(),
        };
        stack()
            .child(match saved {
                Some(hint) => line()
                    .child(div().text_size(u(14.)).child("Saved"))
                    .child(mono(hint).text_size(u(13.)).text_color(th.ink2))
                    .child(button(
                        th,
                        "token-replace",
                        "Replace",
                        Btn::Ghost,
                        click(cx, |s, _| s.adv.token_edit = true),
                    ))
                    .child(button(
                        th,
                        "token-remove",
                        "Remove",
                        Btn::Ghost,
                        click(cx, Ecl::remove_token),
                    )),
                None => line()
                    .child(
                        div()
                            .w(u(340.))
                            .child(field(th, a.token_in.clone()).font_family("JetBrains Mono")),
                    )
                    .child(button(
                        th,
                        "token-save",
                        "Save",
                        Btn::Outline,
                        click(cx, Ecl::save_token),
                    ))
                    .when(a.token_edit, |d| {
                        d.child(button(
                            th,
                            "token-cancel",
                            "Cancel",
                            Btn::Ghost,
                            click(cx, |s, cx| {
                                s.adv.token_edit = false;
                                s.adv.token_in.update(cx, |t, cx| t.set_text("", cx));
                            }),
                        ))
                    }),
            })
            .child(help(th, for_hub))
    };
    let hub = if st.hf_endpoint_env {
        stack()
            .child(mono(st.hf_endpoint.clone()).text_size(u(13.)))
            .child(help(
                th,
                "Set by LARCH_HF_ENDPOINT, which wins over Settings.",
            ))
    } else {
        let custom = st.hf_endpoint != "https://huggingface.co";
        stack()
            .child(
                line()
                    .child(
                        div()
                            .w(u(340.))
                            .child(field(th, a.hub_in.clone()).font_family("JetBrains Mono")),
                    )
                    .child(button(
                        th,
                        "hub-save",
                        "Save",
                        Btn::Outline,
                        click(cx, |s, cx| {
                            let url = s.adv.hub_in.read(cx).text.trim().to_owned();
                            s.save_hub((!url.is_empty()).then_some(url), cx)
                        }),
                    ))
                    .when(custom, |d| {
                        d.child(button(
                            th,
                            "hub-reset",
                            "Use huggingface.co",
                            Btn::Ghost,
                            click(cx, |s, cx| s.save_hub(None, cx)),
                        ))
                    }),
            )
            .child(help(
                th,
                "For a company mirror or proxy. Model search and downloads go there instead.",
            ))
    };

    // Web search.
    let search = stack()
        .child(match st.search_key.clone() {
            Some(provider) => line()
                .child(div().text_size(u(14.)).child(format!(
                    "Saved for {}",
                    SEARCH_NAMES[SEARCH_PROVIDERS.iter().position(|p| *p == provider).unwrap_or(0)]
                )))
                .child(button(
                    th,
                    "search-key-remove",
                    "Remove",
                    Btn::Ghost,
                    click(cx, move |s, cx| s.save_search_key(Some(provider.clone()), cx)),
                )),
            None => line()
                .child(seg(
                    th,
                    "search-key-for",
                    &SEARCH_NAMES,
                    a.key_for,
                    set(cx, |s, i, _| s.adv.key_for = i),
                ))
                .child(
                    div()
                        .w(u(300.))
                        .child(field(th, a.key_in.clone()).font_family("JetBrains Mono")),
                )
                .child(button(
                    th,
                    "search-key-save",
                    "Save",
                    Btn::Outline,
                    click(cx, |s, cx| s.save_search_key(None, cx)),
                )),
        })
        .child(help(
            th,
            "Optional. Without a key, web search and Research ask free search engines, which often refuse automated requests. A key from one of these services makes search reliable. It is sent to that service alone and kept in the data folder, readable by you alone.",
        ));

    // Storage.
    let disk = match &a.disk {
        None => stack().child(help(th, "Measuring…")),
        Some(d) => {
            let parts: [(&str, &str, u64, Hsla, bool); 7] = [
                (
                    "Models",
                    "in Larch's libraries",
                    d.models,
                    th.accent.into(),
                    false,
                ),
                (
                    "Faster copies",
                    "made for this GPU",
                    d.faster,
                    // Lighter than Models' green, so the two tell apart by more than hue.
                    fade(th.accent, 0.4),
                    false,
                ),
                (
                    "Kept documents",
                    "read again when a chat needs them",
                    d.doc_cache,
                    th.eyebrow.into(),
                    true,
                ),
                (
                    "Web pages",
                    "kept so cited sources can be checked",
                    d.web,
                    th.gold.into(),
                    false,
                ),
                ("Logs and traces", "", d.logs, th.lose.into(), false),
                ("Chats and memory", "", d.chats, th.ember.into(), false),
                ("Other", "", d.other, th.ink3.into(), false),
            ];
            let total: u64 = parts.iter().map(|p| p.2).sum();
            let fills: Vec<(f32, Hsla)> = (parts.iter())
                .filter(|p| p.2 > 0)
                .map(|p| (p.2 as f32 / total as f32, p.3))
                .collect();
            stack()
                .gap(u(10.))
                .child(bar(th, &fills, 10.).w(u(BAR_W)).max_w_full())
                .child(help(
                    th,
                    format!("{} in the data folder and Larch's libraries", size(total)),
                ))
                .child(
                    div().max_w(u(BAR_W)).flex().flex_col().children(
                        parts
                            .into_iter()
                            .enumerate()
                            .map(|(i, (name, note, b, c, clears))| {
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(u(10.))
                                    .py(u(6.))
                                    .border_t_1()
                                    .border_color(th2.line)
                                    .child(div().size(u(10.)).flex_none().rounded(u(3.)).bg(c))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .text_size(u(13.5))
                                            .child(name)
                                            .when(!note.is_empty(), |d| {
                                                d.child(
                                                    div()
                                                        .text_size(u(12.))
                                                        .text_color(th2.ink3)
                                                        .child(note),
                                                )
                                            }),
                                    )
                                    .child(
                                        mono(size(b))
                                            .text_size(u(12.5))
                                            .text_color(th2.ink2)
                                            .w(u(80.))
                                            .flex()
                                            .justify_end(),
                                    )
                                    .child(div().w(u(70.)).flex().justify_end().when(
                                        clears && b > 0,
                                        |d| {
                                            d.child(button(
                                                &th2,
                                                format!("disk-clear-{i}"),
                                                "Clear",
                                                Btn::Ghost,
                                                click(cx, Ecl::clear_documents),
                                            ))
                                        },
                                    ))
                            }),
                    ),
                )
        }
    };
    let data_dir = st.data_dir.clone();
    let folder = line()
        .child(
            mono(home_short(&st.data_dir))
                .text_size(u(13.))
                .text_color(th.ink2),
        )
        .child(button(
            th,
            "adv-open-data",
            "Open folder",
            Btn::Ghost,
            click(cx, |s, cx| {
                s.open_data("", "The data folder is not there.", cx)
            }),
        ))
        .child(button(
            th,
            "adv-copy-data",
            "Copy path",
            Btn::Ghost,
            click(cx, move |s, cx| {
                cx.write_to_clipboard(ClipboardItem::new_string(data_dir.clone()));
                s.say("Path copied.");
            }),
        ));

    // Troubleshooting.
    let logs = line()
        .child(button(
            th,
            "log-agent",
            "Assistant log",
            Btn::Ghost,
            click(cx, |s, cx| {
                s.open_data("agent/log", "The assistant has written no log yet.", cx)
            }),
        ))
        .child(button(
            th,
            "log-trace",
            "Traces",
            Btn::Ghost,
            click(cx, |s, cx| s.open_data("agent/trace", "No traces yet.", cx)),
        ))
        .child(button(
            th,
            "log-mcp",
            "Connector logs",
            Btn::Ghost,
            click(cx, |s, cx| {
                s.open_data("mcp-logs", "No connector has written a log yet.", cx)
            }),
        ));
    let diag = stack()
        .child(
            line()
                .child(button(
                    th,
                    "diag-copy",
                    "Copy diagnostics",
                    Btn::Outline,
                    click(cx, Ecl::copy_diagnostics),
                ))
                .child(button(
                    th,
                    "diag-show",
                    if a.diag_open { "Hide preview" } else { "Preview" },
                    Btn::Ghost,
                    click(cx, |s, _| s.adv.diag_open = !s.adv.diag_open),
                )),
        )
        .child(help(
            th,
            "For a bug report: versions, the device and the engine's state. No chats, names, paths or tokens.",
        ))
        .when(a.diag_open, |d| {
            d.child(
                mono(s.diagnostics_text(cx))
                    .max_w(u(760.))
                    .p(u(14.))
                    .rounded(u(10.))
                    .bg(th.sunk)
                    .text_size(u(12.))
                    .text_color(th.ink2),
            )
        });
    let reset = if a.reset_ask {
        line()
            .max_w(u(760.))
            .p(u(12.))
            .rounded(u(10.))
            .border_1()
            .border_color(th.lose)
            .child(
                div()
                    .flex_1()
                    .min_w(u(260.))
                    .text_size(u(14.))
                    .child("Reset the look, the tree and notifications to their defaults? Chats, memory, models and pinned chats stay."),
            )
            .child(button(
                th,
                "reset-yes",
                "Reset",
                Btn::Danger,
                click(cx, |s, _| {
                    s.adv.reset_ask = false;
                    s.reset_look();
                }),
            ))
            .child(button(
                th,
                "reset-no",
                "Cancel",
                Btn::Ghost,
                click(cx, |s, _| s.adv.reset_ask = false),
            ))
    } else {
        // The help under the button, not beside it: a row whose text wrapped beside a control
        // kept one line's height, and the second line ran over the row's rule.
        stack()
            .child(line().child(button(
                th,
                "reset-ask",
                "Reset…",
                Btn::Ghost,
                click(cx, |s, _| s.adv.reset_ask = true),
            )))
            .child(help(
                th,
                "Theme, spacing, text size, motion, the tree and notifications. Chats, memory and models are kept.",
            ))
    };

    div()
        .flex()
        .flex_col()
        .child(section(th, "Model and memory").pt(u(8.)))
        .child(setrow(th, "Context window", window))
        .child(setrow(th, "Device", device))
        .child(setrow(th, "Engine", engine))
        .child(section(th, "Local API server"))
        .child(setrow(th, "Status", server))
        .child(setrow(th, "Connect a client", clients))
        .child(section(th, "Downloads"))
        .child(setrow(th, "Hugging Face token", token))
        .child(setrow(th, "Hugging Face address", hub))
        .child(section(th, "Web search"))
        .child(setrow(th, "Search key", search))
        .child(section(th, "Storage"))
        .child(setrow(th, "Disk use", disk))
        .child(setrow(th, "Data folder", folder))
        .child(section(th, "Troubleshooting"))
        .child(setrow(th, "Logs", stack().child(logs)))
        .child(setrow(th, "Diagnostics", diag))
        .child(setrow(th, "Reset window settings", reset))
        // Code mode is only ever on in a build made with it (larch-app's `code-mode` feature).
        .when(st.code_mode, |d| {
            d.child(setrow(
                th,
                "Code mode",
                help(
                    th,
                    "On: changes run and test in a sandbox before you keep them.",
                ),
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_window_picks_its_segment() {
        assert_eq!(window_choice(None, false), 0);
        assert_eq!(window_choice(Some(8192), false), 1);
        assert_eq!(window_choice(Some(32768), false), 3);
        assert_eq!(window_choice(Some(24576), false), 4);
        assert_eq!(
            window_choice(None, true),
            4,
            "Custom picked shows its field"
        );
    }

    #[test]
    fn a_typed_window_reads_digits_and_k() {
        assert_eq!(parse_window("24576"), Ok(24576));
        assert_eq!(parse_window("24,576"), Ok(24576));
        assert_eq!(parse_window("24k"), Ok(24576));
        assert!(parse_window("").is_err());
        assert!(parse_window("0").is_err());
        assert!(parse_window("lots").is_err());
        assert!(
            parse_window("99999999k").is_err(),
            "overflow is refused, not wrapped"
        );
    }

    #[test]
    fn counts_and_sizes_read_as_people_write_them() {
        assert_eq!(thousands(32768), "32,768");
        assert_eq!(thousands(512), "512");
        assert_eq!(thousands(1_048_576), "1,048,576");
        assert_eq!(size(0), "0 B");
        assert_eq!(size(10), "1 KB");
        assert_eq!(size(212 * 1024 * 1024), "212 MB");
        assert_eq!(size(3 << 30), "3.0 GB");
    }

    /// The text for a bug report names no path, model file, Hub address or token, whatever the
    /// state holds.
    #[test]
    fn diagnostics_name_no_path_hub_or_token() {
        let st = AppState {
            health: Health::Ready,
            model: Some("/Users/someone/models/private-name.gguf".into()),
            device: "Apple M5 Pro".into(),
            data_dir: "/Users/someone/Library/Application Support/larch".into(),
            gpu_total_bytes: Some(18 << 30),
            gpu_free_bytes: Some(15 << 30),
            agent_folder: Some("/Users/someone".into()),
            libraries: vec!["/Users/someone/models".into()],
            hf_cache: Some("/Users/someone/.cache/huggingface".into()),
            docs_keep_ready: true,
            tasks_web: true,
            code_mode: false,
            vision: false,
            vision_error: None,
            max_context: Some(16384),
            max_context_pending: true,
            engine_restarts: 1,
            last_fault: Some("Timeout".into()),
            hf_endpoint: "https://mirror.internal.example".into(),
            hf_endpoint_env: false,
            hf_token: Some("hf_…WXYZ".into()),
            hf_token_hub: Some("https://mirror.internal.example".into()),
            hf_token_env: false,
            search_key: Some("brave".into()),
            adaptive: Default::default(),
        };
        let text = diagnostics(
            "Larch 0.1.2",
            &st,
            Some(("qwen3", "Q4_K_M")),
            None,
            Some(32768),
            Some(&Err("Nothing answers on port 8080.".into())),
            Some(&DiskUse::default()),
        );
        for secret in ["someone", "private-name", "mirror.internal", "WXYZ", "8080"] {
            assert!(!text.contains(secret), "{secret} in:\n{text}");
        }
        assert!(text.contains("Context window: 16,384 (from the next start) · in use 32,768"));
        assert!(text.contains("restarts 1 · last fault Timeout"));
        assert!(text.contains("Hugging Face: custom Hub · token saved"));
    }
}
