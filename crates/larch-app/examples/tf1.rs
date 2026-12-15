//! TF1, a measuring program (not for merge): times chat replies through the app's own code, as the
//! desktop app runs them, and prints the engine samples its side panel shows while each reply runs.
//!
//! `cargo run --release -p larch-app --example tf1 -- <model.gguf>` with the Larch app quit (one
//! model on the GPU). It uses its own data folder under the temp directory, never the app's, and
//! prints numbers only, never a reply's text:
//!
//! - `tf1_load,<ms>`
//! - `tf1_sample,<turn>,<ms since send>,<tok/s>,<running>,<waiting>,<kv used MB>,<gpu used MB>`
//!   (every 250 ms, as the app's telemetry thread sends them)
//! - `tf1_event,<turn>,<ms since send>,<kind>` for the first thinking and text deltas and each title,
//!   notice, tool call or progress event
//! - `tf1_turn,<turn>,<first output ms>,<first text ms>,<done ms>,<engine ttft ms>,<prompt tokens>,
//!   <cached tokens>,<completion tokens>,<tok/s>,<finish>`
//! - `tf1_mem,<after>,<resident MB>,<free level %>` after the load and each turn: this process's
//!   resident set (`ps`) and macOS's `kern.memorystatus_level` (-1 where either is missing)

use std::{
    collections::HashMap,
    sync::mpsc,
    time::{Duration, Instant},
};

use larch_app::{App, Event, contract::ChatEvent};

/// The turns: (label, chat, message, seconds idle before it is sent), none of them a question for
/// the web. Chat `a` is the first after the load; `b` is a new chat once `a`'s title and memory
/// capture have had their time, as a fresh chat in a running app; `c` is a new chat sent the
/// moment `b`'s follow-up ends.
const TURNS: [(&str, &str, &str, u64); 5] = [
    ("a1", "a", "Hi! In two sentences, what is recursion?", 0),
    (
        "b1",
        "b",
        "Give me three tips for keeping a tidy desk, one line each.",
        20,
    ),
    ("b2", "b", "Which of those three is the easiest?", 5),
    (
        "c1",
        "c",
        "Write a four-line poem about autumn leaves for a birthday card.",
        0,
    ),
    (
        "b3",
        "b",
        "Thanks. Turn the first tip into a one-sentence reminder.",
        20,
    ),
];

fn ms(since: Instant) -> u128 {
    since.elapsed().as_millis()
}

/// A command's output as a number, -1 if it fails.
fn number(program: &str, args: &[&str]) -> i64 {
    std::process::Command::new(program)
        .args(args)
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(-1)
}

fn mem(after: &str) {
    let pid = std::process::id().to_string();
    let rss_kb = number("/bin/ps", &["-o", "rss=", "-p", &pid]);
    let level = number("/usr/sbin/sysctl", &["-n", "kern.memorystatus_level"]);
    let rss_mb = if rss_kb < 0 { -1 } else { rss_kb / 1024 };
    println!("tf1_mem,{after},{rss_mb},{level}");
}

fn main() {
    let model = std::env::args().nth(1).expect("usage: tf1 <model.gguf>");
    let dir = std::env::temp_dir().join(format!("larch-tf1-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("models")).expect("temp data folder");
    let (tx, rx) = mpsc::channel();
    let device = larch_app::default_device().expect("a device");
    let app = App::new(dir.clone(), device, move |e| {
        let _ = tx.send(e);
    })
    .expect("the app core");
    app.set_model_dirs(Vec::new());
    let t = Instant::now();
    app.load_model(&model).expect("the model loads");
    println!("tf1_load,{}", ms(t));
    mem("load");
    let mut chats: HashMap<&str, String> = HashMap::new();
    let mut label = "idle";
    let mut sent = Instant::now();
    // Prints what arrives until `until` (idle) or the turn's end; returns the turn's line, if one.
    let pump = |label: &str, sent: Instant, id: Option<&str>, until: Option<Instant>| {
        let (mut first, mut text) = (None, None);
        loop {
            let left = match until {
                Some(end) => end.saturating_duration_since(Instant::now()),
                None => Duration::from_secs(900),
            };
            if until.is_some() && left.is_zero() {
                return None;
            }
            let e = match rx.recv_timeout(left) {
                Ok(e) => e,
                Err(mpsc::RecvTimeoutError::Timeout) if until.is_some() => return None,
                Err(e) => {
                    println!("tf1_turn,{label},timeout,{e}");
                    return None;
                }
            };
            match e {
                Event::Sample(s) => println!(
                    "tf1_sample,{label},{},{:.1},{},{},{},{}",
                    ms(sent),
                    s.tok_s,
                    s.running,
                    s.waiting,
                    s.kv_used_bytes >> 20,
                    s.gpu_used_bytes.map_or(-1, |b| (b >> 20) as i64)
                ),
                Event::Chat { id: chat, event } => {
                    let mine = id.is_some_and(|id| id == chat);
                    let kind = match &event {
                        ChatEvent::Thinking { .. } => {
                            if mine && first.is_none() {
                                first = Some(ms(sent));
                                println!("tf1_event,{label},{},first_thinking", ms(sent));
                            }
                            continue;
                        }
                        ChatEvent::Delta { .. } => {
                            if mine && text.is_none() {
                                text = Some(ms(sent));
                                if first.is_none() {
                                    first = text;
                                }
                                println!("tf1_event,{label},{},first_text", ms(sent));
                            }
                            continue;
                        }
                        ChatEvent::Done {
                            finish,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            ttft_ms,
                            tok_s,
                            ..
                        } if mine => {
                            println!(
                                "tf1_turn,{label},{},{},{},{:.0},{prompt_tokens},{cached_tokens},{completion_tokens},{tok_s:.1},{finish}",
                                first.map_or(-1, |t| t as i64),
                                text.map_or(-1, |t| t as i64),
                                ms(sent),
                                ttft_ms,
                            );
                            return Some(());
                        }
                        ChatEvent::Error { .. } if mine => {
                            println!("tf1_turn,{label},error");
                            return Some(());
                        }
                        ChatEvent::Confirm { .. } if mine => {
                            println!("tf1_turn,{label},confirm");
                            return Some(());
                        }
                        ChatEvent::Title { .. } => "title",
                        ChatEvent::TitleFailed { .. } => "title_failed",
                        ChatEvent::MemorySaved { .. } => "memory_saved",
                        ChatEvent::Notice { .. } => "notice",
                        ChatEvent::ToolCall { name, .. } => {
                            println!("tf1_event,{label},{},tool_call:{name}", ms(sent));
                            continue;
                        }
                        ChatEvent::Progress { .. } => "progress",
                        ChatEvent::Documents { .. } => "documents",
                        ChatEvent::Helpers { .. } => "helpers",
                        _ => "other",
                    };
                    let whose = match mine {
                        true => "",
                        false => "(other chat)",
                    };
                    println!("tf1_event,{label},{},{kind}{whose}", ms(sent));
                }
                _ => {}
            }
        }
    };
    for (turn, chat, message, idle) in TURNS {
        if idle > 0 {
            pump(
                label,
                sent,
                None,
                Some(Instant::now() + Duration::from_secs(idle)),
            );
        }
        let id = chats
            .entry(chat)
            .or_insert_with(|| app.new_chat(None).expect("a new chat"))
            .clone();
        label = turn;
        sent = Instant::now();
        app.agent_send(&id, message, None, None, &[])
            .expect("the message is sent");
        pump(label, sent, Some(&id), None);
        mem(turn);
    }
    // The last turn's title and memory capture, then the folder goes.
    pump(
        label,
        sent,
        None,
        Some(Instant::now() + Duration::from_secs(10)),
    );
    drop(app);
    let _ = std::fs::remove_dir_all(&dir);
}
