//! Larch's desktop app: a native GPUI window over larch-app. Each command is one call into
//! larch-app off the UI thread; its events come back on a channel and redraw the window.
//! `--demo` opens the design's sample data with no engine; `--self-test` checks the core starts.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod advanced;
mod context_menu;
mod crew;
mod dashboard;
mod dashboard_model;
mod demo;
mod files;
mod images;
mod input;
mod kit;
mod logic;
mod math;
mod mcp;
mod pages;
mod picker;
mod prefs;
mod select;
#[cfg(test)]
mod task_tests;
mod tasks;
mod tasks_model;
mod theme;
mod tour;
mod tree;
mod ui;
mod update;

use std::borrow::Cow;
use std::fs::{File, TryLockError};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui::{
    App, AppContext, Application, AssetSource, Bounds, Context, InteractiveElement, IntoElement,
    Menu, MenuItem, ParentElement, Pixels, Render, SharedString, Size, StatefulInteractiveElement,
    Styled, TitlebarOptions, Window, WindowAppearance, WindowBounds, WindowOptions, div, px, size,
};

use crate::kit::{Btn, button, u};
use crate::theme::Theme;

/// The fonts, brand marks and icons, built into the binary: the release ships one file.
struct Assets;

macro_rules! assets {
    ($($path:literal),* $(,)?) => {
        fn asset(path: &str) -> Option<&'static [u8]> {
            match path {
                $($path => Some(include_bytes!(concat!("../assets/", $path))),)*
                _ => None,
            }
        }
        const FILES: &[&str] = &[$($path),*];
    };
}

assets!(
    "fonts/Figtree-Regular.ttf",
    "fonts/Figtree-SemiBold.ttf",
    "fonts/JetBrainsMono-Regular.ttf",
    "fonts/Fraunces-Medium.ttf",
    "brand/arkaya-mark-small.svg",
    "icons/archive.svg",
    "icons/attach.svg",
    "icons/chat-block.svg",
    "icons/chat.svg",
    "icons/check.svg",
    "icons/clock-block.svg",
    "icons/clock.svg",
    "icons/connect.svg",
    "icons/copy.svg",
    "icons/down.svg",
    "icons/engine.svg",
    "icons/folder.svg",
    "icons/home-block.svg",
    "icons/home.svg",
    "icons/larch-block.svg",
    "icons/larch.svg",
    "icons/memory.svg",
    "icons/models-block.svg",
    "icons/models.svg",
    "icons/more.svg",
    "icons/new-chat-block.svg",
    "icons/new-chat.svg",
    "icons/page-block.svg",
    "icons/page.svg",
    "icons/panel.svg",
    "icons/pin.svg",
    "icons/plus.svg",
    "icons/rename.svg",
    "icons/search.svg",
    "icons/settings-block.svg",
    "icons/settings.svg",
    "icons/shrink.svg",
    "icons/stop.svg",
    "icons/tasks-block.svg",
    "icons/tasks.svg",
    "icons/tools-block.svg",
    "icons/tools.svg",
    "icons/trash.svg",
    "icons/up.svg",
    "icons/x.svg",
);

impl AssetSource for Assets {
    fn load(&self, path: &str) -> gpui::Result<Option<Cow<'static, [u8]>>> {
        // The lotus at the sidebar's foot is knocked out in the sidebar colour: `brand/lotus-RRGGBB.svg`.
        if let Some(hex) = path
            .strip_prefix("brand/lotus-")
            .and_then(|p| p.strip_suffix(".svg"))
        {
            let svg =
                std::str::from_utf8(asset("brand/arkaya-mark-small.svg").unwrap_or_default())?;
            return Ok(Some(Cow::Owned(
                svg.replace("#FAFAF7", &format!("#{hex}")).into_bytes(),
            )));
        }
        Ok(asset(path).map(Cow::Borrowed))
    }

    fn list(&self, path: &str) -> gpui::Result<Vec<SharedString>> {
        Ok(FILES
            .iter()
            .filter(|p| p.starts_with(path))
            .map(|p| (*p).into())
            .collect())
    }
}

fn core(emit: impl Fn(larch_app::Event) + Send + Sync + 'static) -> Result<larch_app::App, String> {
    let data = larch_app::handoff::data_dir().map_err(|e| e.to_string())?;
    larch_app::App::new(data, larch_app::default_device()?, emit)
}

fn self_test() -> Result<(), String> {
    let app = core(|_| {})?;
    let device = app.app_state().device;
    println!(
        "larch-desktop self-test ok {} device={}",
        env!("CARGO_PKG_VERSION"),
        if device.is_empty() { "cpu" } else { &device }
    );
    Ok(())
}

/// Whether this is Linux under WSL, whose window system is WSLg.
#[cfg(target_os = "linux")]
fn wsl() -> bool {
    std::env::var_os("WSL_DISTRO_NAME").is_some()
        || std::path::Path::new("/proc/sys/fs/binfmt_misc/WSLInterop").exists()
}

/// Under WSL the window goes through WSLg's X server: gpui's Wayland client panics on WSLg's
/// compositor (UnsupportedVersion). That X server's root has no cursor, and gpui never sets the
/// plain arrow on its windows (it takes the arrow as already showing), so the pointer would be
/// invisible over the window wherever no other cursor is asked for: the root gets the arrow, as
/// `xsetroot -cursor_name left_ptr` does on a bare X server. Must run before any thread starts.
#[cfg(target_os = "linux")]
fn wsl_display() {
    if !wsl() || std::env::var_os("DISPLAY").is_none() {
        return;
    }
    // SAFETY: called first in main, before any thread is started.
    unsafe { std::env::remove_var("WAYLAND_DISPLAY") };
    if let Err(e) = root_arrow() {
        eprintln!("cannot give the X root a cursor: {e}");
    }
}

#[cfg(target_os = "linux")]
fn root_arrow() -> Result<(), Box<dyn std::error::Error>> {
    use x11rb::connection::Connection;
    use x11rb::protocol::xproto::{ChangeWindowAttributesAux, ConnectionExt as _};
    let (conn, screen) = x11rb::connect(None)?;
    let db = x11rb::resource_manager::new_from_default(&conn)?;
    let cursor = x11rb::cursor::Handle::new(&conn, screen, &db)?
        .reply()?
        .load_cursor(&conn, "left_ptr")?;
    let root = conn.setup().roots[screen].root;
    (conn.change_window_attributes(root, &ChangeWindowAttributesAux::new().cursor(cursor))?)
        .check()?;
    Ok(())
}

/// How long a start waits for a Larch still closing, or for setup, before it says what it waits
/// for.
const WAIT: Duration = Duration::from_secs(5);

/// Setup's install lock (None: setup did not install this copy) and the lock on the data folder
/// (None: it is on a file system that cannot lock). Held while the app is open.
type Locks = (Option<File>, Option<File>);

/// Takes both locks, or says why Larch does not open. It holds neither then: setup waits for the
/// one, and the Larch that setup opens after an update for the other.
fn locks(data: Option<&Path>) -> Result<Locks, String> {
    let install = match in_time(WAIT, larch_fetch::hold_install_lock) {
        Some(Ok(lock)) => lock,
        Some(Err(e)) => return Err(format!("Larch could not start. Its install lock: {e}")),
        None => {
            return Err("Larch Setup is still working. Open Larch again when it is done.".into());
        }
    };
    let data = match data {
        Some(d) => only_one(d, WAIT)?,
        None => None,
    };
    Ok((install, data))
}

/// What `f` gives, if that is within `time`: `hold_install_lock` waits for as long as setup runs,
/// with nothing on screen. A lock that comes later is let go at once.
fn in_time<T: Send + 'static>(time: Duration, f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || drop(tx.send(f())));
    rx.recv_timeout(time).ok()
}

/// The lock that lets one Larch at a time use `data`: each writes its settings and servers whole
/// from what it holds in memory, so a second would undo what the first saved. In `logs`, which
/// setup's purge deletes.
fn only_one(data: &Path, wait: Duration) -> Result<Option<File>, String> {
    let dir = data.join("logs");
    let file = std::fs::create_dir_all(&dir).and_then(|()| {
        (File::options().create(true).truncate(false).write(true)).open(dir.join("desktop.lock"))
    });
    // A data folder that cannot be written is for the core to report, in the window.
    let Ok(file) = file else { return Ok(None) };
    let until = Instant::now() + wait;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(Some(file)),
            Err(TryLockError::WouldBlock) if Instant::now() < until => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(TryLockError::WouldBlock) => return Err("Larch is already open.".into()),
            Err(TryLockError::Error(e)) => {
                eprintln!("cannot lock the data folder: {e}");
                return Ok(None);
            }
        }
    }
}

/// Leaves the install folder, where the Start menu starts the app. Windows cannot rename a folder
/// a process works in, and an update renames this one: a start during it would undo it.
fn leave_install() {
    if cfg!(windows)
        && let Err(e) = std::env::set_current_dir(std::env::temp_dir())
    {
        eprintln!("cannot leave the install folder: {e}");
    }
}

/// The size past which the log starts over.
const LOG_MAX: u64 = 256 << 10;

/// Adds `what` to the log at `path`, on a line of its own. A release build on Windows has no
/// console, so without it a crash or a failed start leaves no trace. A log that cannot be written
/// is let go: its one use is while something worse is being reported.
fn log(path: &Path, what: &str) {
    let full = std::fs::metadata(path).is_ok_and(|m| m.len() > LOG_MAX);
    let what: String = (what.replace(['\r', '\n'], " ").chars().take(4000)).collect();
    let line = format!(
        "{} larch-desktop {} {what}\n",
        chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
        env!("CARGO_PKG_VERSION")
    );
    drop(
        std::fs::create_dir_all(path.parent().unwrap_or(path))
            .and_then(|()| {
                (File::options().create(true))
                    .write(true)
                    .append(!full)
                    .truncate(full)
                    .open(path)
            })
            .and_then(|mut f| f.write_all(line.as_bytes())),
    );
}

/// Logs each crash's message and place to `path` too.
fn log_crashes(path: PathBuf) {
    let usual = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |crash| {
        log(&path, &crash.to_string());
        usual(crash);
    }));
}

/// The small window that says why Larch did not open.
struct Notice(SharedString);

impl Render for Notice {
    fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let th = match window.appearance() {
            WindowAppearance::Dark | WindowAppearance::VibrantDark => {
                Theme::dark(Default::default())
            }
            _ => Theme::light(Default::default()),
        };
        window.set_rem_size(px(14.));
        div()
            .size_full()
            .flex()
            .flex_col()
            .gap(u(16.))
            .p(u(24.))
            .bg(th.page)
            .text_color(th.ink)
            .font_family("Figtree")
            .text_size(u(15.))
            .child(
                div()
                    .id("why")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(self.0.clone()),
            )
            .child(div().flex().justify_end().child(button(
                &th,
                "close",
                "Close",
                Btn::Primary,
                |_, _, cx| cx.quit(),
            )))
    }
}

fn open_notice(why: String, cx: &mut App) -> gpui::Result<()> {
    let bounds = Bounds::centered(None, size(px(460.), px(190.)), cx);
    cx.open_window(window(bounds), |_, cx| cx.new(|_| Notice(why.into())))?;
    Ok(())
}

/// Shows `why` in a window of its own until it is closed.
fn notice(why: String) {
    Application::new()
        .with_assets(Assets)
        .run(move |cx: &mut App| {
            fonts(cx);
            if let Err(e) = open_notice(why, cx) {
                eprintln!("cannot open the window: {e}");
                cx.quit();
            }
            cx.on_window_closed(|cx| cx.quit()).detach();
            cx.activate(true);
        });
}

/// A window of Larch's at `bounds`.
fn window(bounds: Bounds<Pixels>) -> WindowOptions {
    WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        titlebar: Some(TitlebarOptions {
            title: Some("Larch".into()),
            ..Default::default()
        }),
        app_id: Some("com.arkaya-labs.larch".into()),
        ..Default::default()
    }
}

/// The size the app opens at: 1280 by 820, or what `display` has room for. gpui centres a window
/// without looking at the display's size, so a taller one had its title bar off the top. The room
/// kept above and below is for the title bar and a taskbar.
fn first_size(display: Option<Size<Pixels>>) -> Size<Pixels> {
    let full = size(px(1280.), px(820.));
    match display {
        Some(d) => (full.min(&size(d.width - px(40.), d.height - px(120.))))
            // A display that gives no size still gets a window.
            .max(&size(px(480.), px(360.))),
        None => full,
    }
}

fn fonts(cx: &mut App) {
    for f in FILES.iter().filter(|f| f.starts_with("fonts/")) {
        if let Err(e) = cx
            .text_system()
            .add_fonts(vec![Cow::Borrowed(asset(f).unwrap_or_default())])
        {
            eprintln!("cannot load {f}: {e}");
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["--self-test"] {
        if let Err(error) = self_test() {
            eprintln!("{}", error.replace(['\r', '\n'], " "));
            std::process::exit(1);
        }
        return;
    }
    #[cfg(target_os = "linux")]
    wsl_display();
    let demo = args.iter().any(|a| a == "--demo");
    // Larch Setup reopens the app with `--setup-error <transaction>` after it undid an update.
    let update_failed = args.iter().any(|a| a == "--setup-error");
    let data = larch_app::handoff::data_dir().ok();
    let log_file = (data.as_ref()).map(|d| d.join("logs").join("desktop.log"));
    if let Some(path) = &log_file {
        log_crashes(path.clone());
    }
    leave_install();
    let held = if demo {
        Ok((None, None))
    } else {
        locks(data.as_deref())
    };
    let _locks = match held {
        Ok(locks) => locks,
        Err(why) => {
            eprintln!("{why}");
            if let Some(path) = &log_file {
                log(path, &why);
            }
            notice(why);
            std::process::exit(1);
        }
    };
    // Only a copy setup installed (it holds the install lock) is offered setup's updates.
    let installed = _locks.0.is_some();
    let (tx, rx) = futures::channel::mpsc::unbounded();
    let started = if demo {
        Ok(None)
    } else {
        // The window may be closing; an event nobody receives is not an error.
        core(move |e| drop(tx.unbounded_send(e))).map(|c| Some(Arc::new(c)))
    };
    Application::new()
        .with_assets(Assets)
        .run(move |cx: &mut App| {
            fonts(cx);
            // KaTeX's faces for inline math (`ui::rich`): letters in Math italic, the rest Main.
            for f in ["KaTeX_Main-Regular.ttf", "KaTeX_Math-Italic.ttf"] {
                let bytes = ratex_katex_fonts::ttf_bytes(f).unwrap_or_default();
                if let Err(e) = cx.text_system().add_fonts(vec![bytes]) {
                    eprintln!("cannot load {f}: {e}");
                }
            }
            cx.bind_keys(input::bindings());
            cx.bind_keys(ui::bindings());
            cx.bind_keys(tour::bindings());
            cx.bind_keys(dashboard::bindings());
            // Cmd-Q and the app menu's Quit: a quit runs the quit observers (ui.rs stops the
            // tasks), then the process exits and the engine's GPU memory goes with it. A window in
            // front has asked already what there is to ask (ui.rs); a minimised one asks here.
            cx.on_action(|_: &ui::Quit, cx| {
                // After this event: a window in the middle of one cannot be asked.
                cx.defer(|cx| {
                    if !files::quit_asks(cx) {
                        cx.quit()
                    }
                });
            });
            cx.set_menus(vec![Menu {
                name: "Larch".into(),
                items: vec![MenuItem::action("Quit Larch", ui::Quit)],
            }]);
            let first = first_size(cx.primary_display().map(|d| d.bounds().size));
            let opened = cx.open_window(
                WindowOptions {
                    window_min_size: Some(size(px(880.), px(560.)).min(&first)),
                    ..window(Bounds::centered(None, first, cx))
                },
                move |window, cx| {
                    cx.new(|cx| ui::Ecl::new(started, installed, update_failed, rx, window, cx))
                },
            );
            if let Err(e) = opened {
                let why = format!("Larch could not open its window: {e}");
                eprintln!("{why}");
                if let Some(path) = &log_file {
                    log(path, &why);
                }
                if open_notice(why, cx).is_err() {
                    cx.quit();
                }
            }
            cx.on_window_closed(|cx| cx.quit()).detach();
            cx.activate(true);
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("larch-start-{name}-{}", std::process::id()));
        drop(std::fs::remove_dir_all(&d));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// The window, centred, leaves room for its title bar above it and a taskbar below it on the
    /// displays laptops have, and is as designed on a larger one.
    #[test]
    fn the_first_window_fits_the_display_with_its_title_bar() {
        let on = |w: f32, h: f32| first_size(Some(size(px(w), px(h))));
        for (w, h) in [(1366., 768.), (1280., 720.), (1280., 800.), (1024., 600.)] {
            let s = on(w, h);
            assert!((h - f32::from(s.height)) / 2. >= 48., "{h}: {s:?}");
            assert!(f32::from(s.width) <= w, "{w}: {s:?}");
        }
        assert_eq!(on(1920., 1080.), size(px(1280.), px(820.)));
        assert_eq!(first_size(None), size(px(1280.), px(820.)));
        assert!(first_size(Some(Size::default())).height > px(0.));
    }

    /// A second Larch on the same data folder waits for one that is closing, then says that Larch
    /// is open; once that one is gone it opens.
    #[test]
    fn a_second_larch_on_the_same_data_does_not_open() {
        let d = scratch("one");
        let first = only_one(&d, Duration::ZERO).unwrap();
        assert!(first.is_some());
        assert_eq!(
            only_one(&d, Duration::from_millis(50)).unwrap_err(),
            "Larch is already open."
        );
        let closing = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            drop(first);
        });
        assert!(only_one(&d, Duration::from_secs(10)).unwrap().is_some());
        closing.join().unwrap();
        // Where the folder cannot be made, the core says so in the window.
        std::fs::write(d.join("file"), "").unwrap();
        assert!(only_one(&d.join("file"), WAIT).unwrap().is_none());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A start during an update gives up on setup's lock in time to say so, and does not keep it
    /// from setup by taking it later.
    #[test]
    fn a_wait_for_setups_lock_ends_and_lets_the_lock_go() {
        let d = scratch("setup");
        let open = || File::create(d.join(".lock")).unwrap();
        let (setup, waits) = (open(), open());
        setup.lock().unwrap();
        let (done, waited) = std::sync::mpsc::channel();
        let got = in_time(Duration::from_millis(50), move || {
            waits.lock_shared().unwrap();
            done.send(()).unwrap();
            waits
        });
        assert!(got.is_none());
        setup.unlock().unwrap();
        waited.recv().unwrap();
        // The late lock is dropped as its thread ends, just after it was taken.
        let free = (0..100).any(|_| {
            std::thread::sleep(Duration::from_millis(20));
            open().try_lock().is_ok()
        });
        assert!(free);
        assert_eq!(in_time(WAIT, || 7), Some(7));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A crash leaves its message and place in the log, which starts over when it is full.
    #[test]
    fn a_crash_is_logged_with_its_place() {
        let d = scratch("log");
        let path = d.join("logs").join("desktop.log");
        log_crashes(path.clone());
        let crash = std::thread::spawn(|| panic!("the test's\nown crash")).join();
        drop(std::panic::take_hook());
        assert!(crash.is_err());
        let text = std::fs::read_to_string(&path).unwrap();
        let line = (text.lines()).find(|l| l.contains("the test's own crash"));
        assert!(line.is_some_and(|l| l.contains("main.rs:")), "{text}");
        std::fs::write(&path, vec![b'x'; LOG_MAX as usize + 1]).unwrap();
        log(&path, &"y".repeat(100_000));
        let len = std::fs::metadata(&path).unwrap().len();
        assert!((1000..5000).contains(&len), "{len}");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
