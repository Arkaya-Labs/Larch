//! What the screens show, without the screens: the connection snippets, task prompts, research
//! parsing and paper checks of the old web UI's iris-core.js, the step lines of its app.js, a light
//! Markdown reader, and the number formats. Nothing here touches the window, so all of it is tested.

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::LazyLock;

use larch_agent::folio::{
    Doc,
    cite::{self, CiteResult},
    map,
};
use larch_app::contract::{DocState, Fact, Fit, Intent, Short};
use regex::Regex;
use serde_json::Value;

/// The knob changes of the engine now running. A loaded model is a new engine whose revisions
/// start again, so its ledger starts empty and an Undo the old engine answers is dropped.
#[derive(Default)]
pub struct Ledger {
    /// Newest first.
    pub changes: Vec<larch_app::contract::ConfigChange>,
    reverted: Vec<u64>,
    /// Counts engines, so a callback can tell whether its engine is still the one running.
    pub engine: u64,
}

impl Ledger {
    /// Forgets the old engine's changes.
    pub fn new_engine(&mut self) {
        self.changes.clear();
        self.reverted.clear();
        self.engine += 1;
    }

    /// Records that `rev` of `engine` was undone; false once that engine is gone.
    pub fn undone(&mut self, engine: u64, rev: u64) -> bool {
        let live = engine == self.engine;
        if live {
            self.reverted.push(rev);
        }
        live
    }

    /// The newest change to `knob`, and its revision while Undo can still put it back.
    pub fn last(&self, knob: &str) -> (Option<&larch_app::contract::ConfigChange>, Option<u64>) {
        let last = self.changes.iter().find(|c| c.knob == knob);
        let undo = last
            .filter(|c| {
                !["inverse", "reload"].contains(&&*c.cause) && !self.reverted.contains(&c.rev)
            })
            .map(|c| c.rev);
        (last, undo)
    }
}

/// Bytes in a GiB, which the app calls GB as the OS does.
pub const GIB: f64 = 1024. * 1024. * 1024.;

/// What the 35B card says of its faster version before it is made: where it helps and what it
/// costs, in plain words. No speed figure: the gain was measured on one card, not this one.
pub const FASTER_NOTE: &str = "Faster on GPUs that can't hold the whole model. The experts it rarely uses are kept in less detail, so quality is slightly lower. Takes a few minutes and 17 GB of disk in Larch's data folder.";

/// The faster version's progress line at `frac` (0 to 1) after `secs` seconds: "42 % · 3 min left".
pub fn making_left(frac: f64, secs: f64) -> String {
    let pct = format!("{:.0} %", frac * 100.);
    if frac < 0.02 || secs <= 0. {
        return pct;
    }
    let left = secs * (1. - frac) / frac;
    match left {
        ..90. => format!("{pct} · {left:.0} s left"),
        ..7200. => format!("{pct} · {:.0} min left", left / 60.),
        _ => format!("{pct} · {:.0} h left", left / 3600.),
    }
}

/// The memory cards' (weights, chats, used): the file's `weights` bytes and the estimated `chats`
/// (KV) bytes, held to the device's measured `used` when there is one. Where both fit in it they
/// stand; past it the weights keep what they can of the measure and the chats the rest. A model
/// larger than the GPU (Qwen 4 35B's 29.7 GB file on a 24 GB Mac) streams experts from the SSD,
/// and its file size read "30.7 of 17.8 GB"; the chats' figure prices f16 K and V on every layer,
/// more than a hybrid's or an 8-bit pool's, so it never takes the weights' share.
pub fn memory_split(weights: u64, chats: u64, used: Option<u64>) -> (u64, u64, u64) {
    match used {
        None => (weights, chats, weights + chats),
        Some(u) if weights.saturating_add(chats) <= u => (weights, chats, u),
        Some(u) => {
            let weights = weights.min(u);
            (weights, u - weights, u)
        }
    }
}

/// `b` bytes as "13.1 GB".
pub fn gb(b: u64) -> String {
    format!("{:.1} GB", b as f64 / GIB)
}

/// A count as "2.1M", "640k" or "12".
pub fn fmt_k(n: u64) -> String {
    if n >= 999_500 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1000 {
        format!("{}k", (n as f64 / 1e3).round())
    } else {
        n.to_string()
    }
}

/// A fit's verdict and the line beside it. "Fits" says where the rest of a model too big for the
/// GPU goes, since those run slower; nothing here is said of a model not checked.
pub fn fit_words(fit: &Fit) -> (&'static str, String) {
    match fit {
        Fit::Fits {
            max_seqs,
            cpu_layers,
            ssd_bytes,
            ..
        } => {
            let s = if *max_seqs == 1 { "" } else { "s" };
            let rest = match (ssd_bytes, cpu_layers) {
                (0, 0) => String::new(),
                (0, _) => " · part runs on the CPU".into(),
                (b, _) => format!(" · {} read from the SSD", gb(*b)),
            };
            ("Fits", format!("room for {max_seqs} chat{s} at once{rest}"))
        }
        Fit::TooBig {
            need_bytes,
            have_bytes,
            short,
        } => {
            let (need, have) = (gb(*need_bytes), gb(*have_bytes));
            match short {
                Short::Gpu => ("Too big", format!("needs {need}, the GPU has {have}")),
                Short::GpuNow => ("No room now", format!("needs {need}, {have} is free")),
                Short::Memory => (
                    "Too big",
                    format!("needs {need} of memory, this computer has {have}"),
                ),
            }
        }
        Fit::Unknown => ("Not checked", String::new()),
    }
}

/// Why a download may be for nothing: `name` does not fit here, as its header says.
pub fn too_big(name: &str, fit: &Fit) -> Option<String> {
    let Fit::TooBig {
        need_bytes,
        have_bytes,
        short,
    } = fit
    else {
        return None;
    };
    let (need, have) = (gb(*need_bytes), gb(*have_bytes));
    Some(match short {
        Short::Gpu => format!("{name} needs {need} of GPU memory; this GPU has {have}."),
        Short::GpuNow => format!(
            "{name} needs {need} of GPU memory; {have} is free. Close what else uses the GPU."
        ),
        Short::Memory => format!("{name} needs {need} of memory; this computer has {have}."),
    })
}

/// A knob's value: whole numbers plain, others to two places.
pub fn fmt_v(v: f64) -> String {
    if v.fract() == 0. {
        format!("{v:.0}")
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// How long ago `then_ms` was, at `now_ms` (Unix milliseconds).
pub fn ago(then_ms: u64, now_ms: u64) -> String {
    let s = now_ms.saturating_sub(then_ms) / 1000;
    match s {
        0..5 => "just now".into(),
        5..60 => format!("{s} s ago"),
        60..3600 => format!("{} min ago", s / 60),
        3600..86400 => format!("{} h ago", s / 3600),
        86400..172800 => "yesterday".into(),
        _ => format!("{} days ago", s / 86400),
    }
}

/// The greeting for the local hour `h`.
pub fn greeting(h: u32) -> &'static str {
    match h {
        5..12 => "Good morning",
        12..17 => "Good afternoon",
        _ => "Good evening",
    }
}

/// The last part of a path, either separator.
pub fn base_name(p: &str) -> &str {
    p.rsplit(['/', '\\']).find(|s| !s.is_empty()).unwrap_or(p)
}

/// A quote from a page as read: Markdown links keep their words and lose the address (a source's
/// quote showed "[name](https://…" raw).
pub fn plain_links(s: &str) -> std::borrow::Cow<'_, str> {
    static LINK: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"!?\[([^\]]*)\]\([^)\s]*\)?").expect("a valid regex")
    });
    LINK.replace_all(s, "$1")
}

/// `s` on one line, cut to `n` characters with an ellipsis.
pub fn clip(s: &str, n: usize) -> String {
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.chars().count() > n {
        s.chars().take(n - 1).collect::<String>() + "…"
    } else {
        s
    }
}

/// A scrolled view at offset `y` (gpui's: 0 at the top, `-max` at the bottom) shows its end, to a
/// pixel of rounding. Only such a chat follows a reply as it streams; one scrolled back stays put.
pub fn at_end(y: f32, max: f32) -> bool {
    y <= 1. - max
}

/// A chat scrolled past its tree pins it full size, helpers and all, only while a run streams into
/// it at its end (`y`, `max` as [`at_end`] takes them); otherwise it pins the one-line banner. Keyed
/// to where the chat is, never to when the wheel last moved: a tree that grew back whenever a scroll
/// paused dropped down over the text and folded up again on every step.
pub fn crest_pinned(live: bool, y: f32, max: f32) -> bool {
    live && at_end(y, max)
}

/// The parameter count a model's name gives, in billions ("Qwen3-30B-A3B" is 30).
pub fn params(name: &str) -> Option<f64> {
    let b = name.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_digit()
            && (i == 0 || !b[i - 1].is_ascii_alphanumeric() && b[i - 1] != b'.')
        {
            let s = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            let mut j = i;
            while j < b.len() && b[j] == b' ' {
                j += 1;
            }
            if j < b.len()
                && b[j].eq_ignore_ascii_case(&b'b')
                && !b.get(j + 1).is_some_and(|c| c.is_ascii_alphabetic())
            {
                return name[s..i].parse().ok();
            }
        } else {
            i += 1;
        }
    }
    None
}

/// An http(s) URL without credentials, as the browser would write it; anything else is None.
pub fn web_url(value: &str) -> Option<String> {
    let u = url::Url::parse(value).ok()?;
    (matches!(u.scheme(), "http" | "https") && u.username().is_empty() && u.password().is_none())
        .then(|| u.to_string())
}

/// `value` as one single-quoted POSIX shell word.
pub fn shell(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\"'\"'"))
}

fn ps_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

/// A TCP port typed by the user.
pub fn port(value: &str) -> Result<u16, String> {
    let bad = || "Use a port from 1 to 65535.".to_owned();
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad());
    }
    match value.parse::<u32>() {
        Ok(p @ 1..=65535) => Ok(p as u16),
        _ => Err(bad()),
    }
}

/// What Connect apps fills in.
pub struct SnippetOptions<'a> {
    pub port: &'a str,
    pub mcp_port: &'a str,
    pub model: &'a str,
    pub id: &'a str,
    pub folder: &'a str,
    pub context: Option<u32>,
    pub powershell: bool,
}

impl Default for SnippetOptions<'_> {
    fn default() -> Self {
        SnippetOptions {
            port: "8080",
            mcp_port: "8090",
            model: "",
            id: "",
            folder: "",
            context: None,
            powershell: cfg!(windows),
        }
    }
}

/// Copyable commands for other apps to use this computer's model.
#[derive(Debug)]
pub struct Snippets {
    pub base: String,
    pub start: String,
    pub curl: String,
    pub powershell: String,
    pub python: String,
    pub anthropic: String,
    pub claude: String,
    pub mcp: String,
    pub mcp_http: String,
    pub health: String,
}

fn js(s: &str) -> String {
    serde_json::to_string(s).expect("a string serializes")
}

/// The snippets for `o`; refused for a bad port or one port for both servers.
pub fn snippets(o: &SnippetOptions) -> Result<Snippets, String> {
    let quote = |v: &str| if o.powershell { ps_quote(v) } else { shell(v) };
    let p = port(o.port)?;
    let mcp_port = port(o.mcp_port)?;
    if p == mcp_port {
        return Err("Use different ports for the model API and the assistant's MCP server.".into());
    }
    let base = format!("http://127.0.0.1:{p}");
    let model = if o.model.is_empty() {
        "/absolute/path/to/model.gguf"
    } else {
        o.model
    };
    let id = if o.id.is_empty() { "larch" } else { o.id };
    let folder = if o.folder.is_empty() {
        "/absolute/path/to/documents"
    } else {
        o.folder
    };
    let body = serde_json::json!({"model": id, "messages": [{"role": "user", "content": "Hello."}], "max_tokens": 128})
        .to_string();
    // The separate API server may have clamped or reduced the requested context. Launch
    // probes /v1/models instead of copying the desktop model's possibly different window.
    let claude = format!("larch launch claude --port {p}");
    // Small in-app presets are not suitable for coding clients' system prompts. Keep the
    // server's automatic sizing unless the user deliberately requested a longer window.
    let context = o
        .context
        .filter(|&n| n > 32_768)
        .map_or_else(String::new, |n| {
            format!(" --set max_context={n} --fit-context")
        });
    Ok(Snippets {
        start: format!("larch serve -m {} --host 127.0.0.1 --port {p} --name {}{context}", quote(model), quote(id)),
        curl: format!(
            "curl {} \\\n  -H 'Content-Type: application/json' \\\n  -d {}",
            shell(&format!("{base}/v1/chat/completions")),
            shell(&body)
        ),
        powershell: format!(
            "$body = @'\n{body}\n'@\nInvoke-RestMethod -Uri {} -Method Post -ContentType 'application/json' -Body $body",
            quote(&format!("{base}/v1/chat/completions"))
        ),
        python: format!(
            "from openai import OpenAI\n\nclient = OpenAI(\n    base_url={},\n    api_key=\"local\",\n)\nreply = client.chat.completions.create(\n    model={},\n    messages=[{{\"role\": \"user\", \"content\": \"Hello.\"}}],\n    max_tokens=128,\n)\nprint(reply.choices[0].message.content)",
            js(&format!("{base}/v1")),
            js(id)
        ),
        anthropic: format!(
            "from anthropic import Anthropic\n\nclient = Anthropic(\n    base_url={},\n    api_key=\"local\",\n)\nreply = client.messages.create(\n    model={},\n    max_tokens=128,\n    messages=[{{\"role\": \"user\", \"content\": \"Hello.\"}}],\n)\nprint(reply.content[0].text)",
            js(&base),
            js(id)
        ),
        claude,
        mcp: serde_json::to_string_pretty(&serde_json::json!({"mcpServers": {"larch": {"command": "larch-agent", "args": ["mcp", "-m", model, "--allow", folder]}}}))
            .expect("json serializes"),
        mcp_http: format!("larch-agent mcp -m {} --allow {} --http {mcp_port}", quote(model), quote(folder)),
        health: format!("curl {}", shell(&format!("{base}/health"))),
        base,
    })
}

/// A task the composer turns into an agent prompt.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Task {
    Research,
    Web,
    Docs,
}

/// The agent prompt for `task`; refused when its inputs are missing.
pub fn prompt(task: Task, question: &str, folder: &str) -> Result<String, String> {
    let q = question.trim();
    if q.is_empty() {
        return Err("Add a question to get started.".into());
    }
    Ok(match task {
        Task::Docs => {
            let f = folder.trim();
            if f.is_empty() {
                return Err("Choose a folder the assistant is allowed to read.".into());
            }
            format!(
                "Use ask_docs with folder {} and question {}. Cite the exact file and line; flag conflicting facts.",
                js(f),
                js(q)
            )
        }
        Task::Research | Task::Web => format!(
            "Use {} with question {}. Keep source quotes, citations, uncertainties, and the reason research stopped.",
            if task == Task::Research {
                "research"
            } else {
                "web_answer"
            },
            js(q)
        ),
    })
}

/// A numbered source a research answer cites.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    pub n: u32,
    pub title: String,
    pub url: String,
    pub quote: String,
}

/// A heading and the text under it.
#[derive(Clone, Debug, Default)]
pub struct Section {
    pub title: String,
    pub text: String,
    pub level: usize,
}

/// A paper a read_papers answer reports on: its section index, and whether only key parts were read.
#[derive(Clone, Debug)]
pub struct Paper {
    pub n: u32,
    pub file: String,
    pub cut: bool,
    pub section: usize,
}

/// What a research, paper or document answer holds. A quote parsed from assistant text is never
/// called verified.
#[derive(Clone, Debug, Default)]
pub struct Answer {
    pub sources: Vec<Source>,
    pub sections: Vec<Section>,
    pub warnings: Vec<String>,
    pub papers: Vec<Paper>,
    pub docs: Vec<(String, u32)>,
    pub stopped: String,
}

macro_rules! re {
    ($name:ident, $re:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($re).expect("a valid regex"));
    };
}
re!(FENCE, r"^\s*(?:`{3,}[^`]*$|~~~)");
re!(SOURCES, r"(?i)^(?:#{1,4}\s+)?Sources\s*:?\s*$");
re!(UNVERIFIED, r"(?i)^(?:#{1,4}\s+)?Could not verify\s*:?\s*$");
re!(
    SOURCE,
    r#"^\[(\d+)\]\s+(.*?)(https?://\S+?)(?:,?\s+["“]([\s\S]*)["”])?\s*$"#
);
re!(HEADING, r"^(#{1,6})\s+(.+?)(?:\s+#+)?\s*$");
re!(PAPER, r"^\[(\d+)\]\s+(.+?)( \(key parts read\))?$");
re!(
    WARN,
    r"(?i)could not verify|conflict:|conflicting facts|check these numbers|not read:|cut at the length limit|named no page"
);
// A note of the citation checks (web_answer.rs, ask_docs.rs): about the sources, not the answer, so
// the side panel lists it and the chat does not.
re!(
    CHECK,
    r"^_(?:\d+ citations? named no (?:page|fact) and (?:was|were) dropped|.+ (?:is|are) not (?:in|on) the pages? it cites(?: \[[\d, ]+\])?|A quote could not be found on page \[[\d, ]+\])\._$"
);
re!(STOPPED, r"_Stopped:\s*([\s\S]*?)\._");
re!(DOC, r"(?:^|[\s`(\[])([^\s`<>()\[\]]+\.(?:md|txt)):(\d+)\b");

/// Parses a research, paper or document answer's Markdown.
pub fn parse_answer(text: &str) -> Answer {
    let mut a = Answer::default();
    let mut ambiguous = std::collections::BTreeSet::new();
    let (mut in_sources, mut in_warnings, mut fenced) = (false, false, false);
    let mut current: Option<usize> = None;
    for line in text.split('\n') {
        if FENCE.is_match(line) {
            fenced = !fenced;
            if let Some(c) = current {
                a.sections[c].text += &format!("{line}\n");
            }
            continue;
        }
        if !fenced && SOURCES.is_match(line) {
            (in_sources, in_warnings, current) = (true, false, None);
            continue;
        }
        if !fenced && UNVERIFIED.is_match(line) {
            (in_warnings, in_sources, current) = (true, false, None);
            continue;
        }
        if !fenced
            && in_sources
            && let Some(m) = SOURCE.captures(line)
        {
            let n: u32 = m[1].parse().unwrap_or(0);
            let quote = m.get(4).map_or("", |q| q.as_str()).to_owned();
            if let Some(url) = web_url(m[3].trim_end_matches(',')) {
                match a.sources.iter().find(|s| s.n == n) {
                    Some(p) if p.url != url || p.quote != quote => {
                        ambiguous.insert(n);
                    }
                    Some(_) => {}
                    None => {
                        let t = m[2].trim_end().trim_end_matches(',').trim();
                        let title = if t.is_empty() {
                            url::Url::parse(&url)
                                .ok()
                                .and_then(|u| u.host_str().map(str::to_owned))
                                .unwrap_or_default()
                        } else {
                            t.to_owned()
                        };
                        a.sources.push(Source {
                            n,
                            title,
                            url,
                            quote,
                        });
                    }
                }
            }
            continue;
        }
        if !fenced && let Some(h) = HEADING.captures(line) {
            (in_sources, in_warnings) = (false, false);
            a.sections.push(Section {
                title: h[2].to_owned(),
                text: String::new(),
                level: h[1].len(),
            });
            current = Some(a.sections.len() - 1);
            if let Some(p) = PAPER.captures(&h[2]) {
                a.papers.push(Paper {
                    n: p[1].parse().unwrap_or(0),
                    file: p[2].to_owned(),
                    cut: p.get(3).is_some(),
                    section: a.sections.len() - 1,
                });
            }
            continue;
        }
        let warns = || in_warnings || WARN.is_match(line) || CHECK.is_match(line.trim());
        if !fenced && !line.trim().is_empty() && warns() {
            let w = line
                .trim_start_matches(['-', '*', '_', ' ', '\t'])
                .trim_end_matches(['_', '*']);
            a.warnings.push(w.to_owned());
        }
        if let Some(c) = current {
            a.sections[c].text += &format!("{line}\n");
        }
    }
    a.stopped = STOPPED
        .captures(text)
        .map(|m| m[1].to_owned())
        .unwrap_or_default();
    a.docs = DOC
        .captures_iter(text)
        .map(|m| (m[1].to_owned(), m[2].parse().unwrap_or(0)))
        .collect();
    for n in &ambiguous {
        a.warnings.push(format!(
            "Source [{n}] was reused for different passages. Inspect the full report."
        ));
    }
    a.sources.retain(|s| !ambiguous.contains(&s.n));
    a
}

/// The reply without the citation checks' notes ([`CHECK`]), as the chat shows and copies it: a web
/// answer ended in nine lines like "2.2 is not in the pages it cites." that read as part of it. The
/// side panel lists them (`parse_answer`), from the whole reply.
pub fn without_checks(text: &str) -> Cow<'_, str> {
    // A note is a paragraph after the answer: a reply without one is not read line by line on
    // every frame.
    if !text.contains("\n_") {
        return Cow::Borrowed(text);
    }
    let lines: Vec<&str> = text.split('\n').collect();
    let mut keep = vec![true; lines.len()];
    let mut fenced = false;
    for (i, line) in lines.iter().enumerate() {
        fenced ^= FENCE.is_match(line);
        if fenced || !CHECK.is_match(line.trim()) {
            continue;
        }
        keep[i] = false;
        // With a blank line beside it, so no gap is left where it was.
        if lines.get(i + 1).is_some_and(|l| l.trim().is_empty()) {
            keep[i + 1] = false;
        } else if i > 0 && lines[i - 1].trim().is_empty() {
            keep[i - 1] = false;
        }
    }
    if keep.iter().all(|k| *k) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(kept(&lines, &keep))
}

/// The `lines` to `keep`, with no blank ones after the last.
fn kept(lines: &[&str], keep: &[bool]) -> String {
    let kept: Vec<&str> = (lines.iter().zip(keep))
        .filter_map(|(l, k)| k.then_some(*l))
        .collect();
    kept.join("\n").trim_end().to_owned()
}

/// The reply as the chat shows it beside the side panel: [`without_checks`], and without a
/// "Sources" list the panel shows instead. Only a list whose every line is a source the panel takes
/// from the whole reply (a web address, no number reused anywhere in it) is left out; anything else
/// in it, or after it, such as a "could not verify" note, stays. Copy still takes the list.
pub fn without_sources(text: &str) -> String {
    let panel = parse_answer(text).sources;
    let text = without_checks(text);
    let lines: Vec<&str> = text.split('\n').collect();
    let mut keep = vec![true; lines.len()];
    let mut fenced = false;
    let mut i = 0;
    while i < lines.len() {
        if FENCE.is_match(lines[i]) {
            fenced = !fenced;
        }
        if fenced || !SOURCES.is_match(lines[i]) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < lines.len() && (lines[j].trim().is_empty() || SOURCE.is_match(lines[j])) {
            j += 1;
        }
        let listed = lines[i + 1..j]
            .iter()
            .filter(|l| !l.trim().is_empty())
            .count();
        let block = parse_answer(&lines[i..j].join("\n")).sources;
        if listed > 0 && block.len() == listed && block.iter().all(|s| panel.contains(s)) {
            keep[i..j].iter_mut().for_each(|k| *k = false);
        }
        i = j;
    }
    kept(&lines, &keep)
}

/// The chats as the lists show them: pinned ones first, in pin order, then the rest as given
/// (newest first); archived ones apart.
pub fn arrange<'a>(
    chats: &'a [larch_app::contract::ChatEntry],
    pinned: &[String],
    archived: &[String],
) -> (
    Vec<&'a larch_app::contract::ChatEntry>,
    Vec<&'a larch_app::contract::ChatEntry>,
) {
    let kept = |c: &&larch_app::contract::ChatEntry| !archived.contains(&c.id);
    let mut shown: Vec<_> = pinned
        .iter()
        .filter_map(|p| chats.iter().find(|c| &c.id == p))
        .filter(kept)
        .collect();
    shown.extend(
        chats
            .iter()
            .filter(|c| !pinned.contains(&c.id))
            .filter(kept),
    );
    (shown, chats.iter().filter(|c| !kept(c)).collect())
}

/// For each of `sections` (in order), the index of its heading among `md_blocks(text)`.
pub fn heading_blocks(text: &str, sections: &[Section]) -> Vec<Option<usize>> {
    let blocks = md_blocks(text);
    let mut from = 0;
    sections
        .iter()
        .map(|s| {
            let b = (from..blocks.len())
                .find(|&b| matches!(&blocks[b], Block::Heading(_, t) if *t == s.title))?;
            from = b + 1;
            Some(b)
        })
        .collect()
}

re!(
    PAPER_MSG,
    r#"^Use read_papers with files (\[[^\n]*\]) and focus ("(?:[^"\\]|\\.)*")\."#
);

/// A saved paper request as the user typed it: the question and the files. Only chats saved by an
/// older version hold one: its paper chips sent each as this read_papers prompt.
pub fn paper_message(text: &str) -> Option<(String, Vec<String>)> {
    let m = PAPER_MSG.captures(text)?;
    let files: Vec<String> = serde_json::from_str(&m[1]).ok()?;
    let question: String = serde_json::from_str(&m[2]).ok()?;
    (1..=8).contains(&files.len()).then_some((question, files))
}

re!(
    TASK_MSG,
    r#"^Use (?:(?:research|web_answer) with|ask_docs with folder "(?:[^"\\]|\\.)*" and) question ("(?:[^"\\]|\\.)*")\. (?:Keep source quotes|Cite the exact file)"#
);

/// A saved Web, Research or documents request as the user typed it: `prompt` wraps the question
/// in words for the model, which the live chat never shows.
pub fn task_message(text: &str) -> Option<String> {
    serde_json::from_str(&TASK_MSG.captures(text)?[1]).ok()
}

/// What "+ Attach" does with the picked `paths`: the images, which join the next message, and the
/// paths of every other file or folder, a PDF, Markdown or text file too, which are attached to
/// the chat: Folio reads its documents, ask_docs and the file tools the rest. A paper kept aside
/// for a read_papers prompt instead never reached Folio, and with nothing attached the agent
/// answered that it could not read the user's files.
pub fn attach_split(paths: Vec<PathBuf>) -> (Vec<PathBuf>, Vec<String>) {
    let (pictures, rest): (Vec<PathBuf>, Vec<PathBuf>) = paths
        .into_iter()
        .partition(|p| crate::images::image_path(p));
    (
        pictures,
        rest.iter().map(|p| p.display().to_string()).collect(),
    )
}

/// Whether papers "+ Attach" picked in an open chat wait for its next message (`attach_later`,
/// which the send attaches first): the chat is answering (`live`), or the app refused the attach
/// because a reply is being written (`refused`, its error). Dropped, they were lost (#591 review).
pub fn attach_waits(live: bool, refused: Option<&str>) -> bool {
    live || refused == Some(larch_app::BUSY)
}

/// A cite of a pinned-document answer, ready for the page view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CiteLink {
    /// What its button says: "p. 3", "B, p. 12", then what the check of its quote came to (C8):
    /// ": quote checked" on the page it cites, ": quote on p. 5" on another, ": quote not found"
    /// in no document. A cite without a quote has no mark: nothing was checked.
    pub label: String,
    /// The quote is on the page the cite names.
    pub checked: bool,
    /// The quote is in none of the documents; the view shows the page the cite names, unmarked.
    pub missing: bool,
    /// The page view's title: "report.pdf, p. 3", the page the quote is on.
    pub title: String,
    /// That page's text.
    pub page: String,
    /// The bytes of `page` the quote is, which the view highlights.
    pub hit: Option<std::ops::Range<usize>>,
}

/// The cites of `answer` to `docs`, as folio checks them (the answer is not changed), each once:
/// a cite whose quote is elsewhere opens the page where it is, and one with no quote its page.
pub fn cite_links(answer: &str, docs: &[Doc]) -> Vec<CiteLink> {
    let mut out: Vec<CiteLink> = Vec::new();
    for v in cite::check(answer, docs, &map::labels(docs)).results {
        let (Ok(result), Some(at)) = (&v.result, v.at) else {
            continue;
        };
        let Some(doc) = docs.iter().find(|d| d.index == at.doc) else {
            continue;
        };
        let (n, missing) = (doc.page_of(at.start), *result == CiteResult::NotFound);
        let page = &doc.pages[n];
        let place = v.place.trim_start_matches("on ").trim_start_matches("in ");
        let mut label = match docs.len() {
            1 => place.to_owned(),
            _ => format!(
                "{}, {place}",
                v.doc.map_or(doc.letter(), |d| docs[d].letter())
            ),
        };
        let checked = *result == CiteResult::Matched;
        label.push_str(&match result {
            CiteResult::Matched => ": quote checked".to_owned(),
            CiteResult::NotFound => ": quote not found".to_owned(),
            CiteResult::FoundElsewhere(_) => format!(": quote on p. {}", n + 1),
        });
        let link = CiteLink {
            label,
            checked,
            missing,
            title: format!("{}, p. {}", base_name(&doc.name), n + 1),
            page: doc
                .text
                .get(page.start..page.end)
                .unwrap_or_default()
                .to_owned(),
            hit: (!missing).then(|| {
                let from = |i: usize| i.clamp(page.start, page.end) - page.start;
                from(at.start)..from(at.end)
            }),
        };
        if !out.contains(&link) {
            out.push(link);
        }
    }
    // A cite with no quote ("Revenue fell 8% [p. 3]", as every cite of an answer read by parts)
    // opens its page, unmarked; a page a quote's button already names gets no second one.
    for r in cite::cited(answer, docs, &map::labels(docs)) {
        let Some(doc) = docs.iter().find(|d| d.index == r.doc) else {
            continue;
        };
        let n = doc.page_of(r.start);
        let page = &doc.pages[n];
        let label = match docs.len() {
            1 => format!("p. {}", n + 1),
            _ => format!("{}, p. {}", doc.letter(), n + 1),
        };
        let title = format!("{}, p. {}", base_name(&doc.name), n + 1);
        let named = |l: &CiteLink| l.title == title || l.label.split(':').next() == Some(&label);
        if !out.iter().any(named) {
            out.push(CiteLink {
                label,
                checked: false,
                missing: false,
                title,
                page: (doc.text.get(page.start..page.end))
                    .unwrap_or_default()
                    .to_owned(),
                hit: None,
            });
        }
    }
    out
}

/// What the chip of a chat's documents says to add when other chats slow down for them.
pub const SLOWER: &str = "Other chats will be slower while this document is ready.";

/// What a chat's pinned documents show: the chip's words, and the last follow-up's first word.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Docs {
    /// "Document · Reading p. 40 of 120", "Document · Ready"; `None` until the agent reports.
    pub chip: Option<String>,
    /// `SLOWER`, while part of the model is in host memory for the documents.
    pub slower: Option<&'static str>,
    /// The last answer's speed in the agent's words ("First word in 1.2 s").
    pub first_word: Option<String>,
    /// The chip says a reload or a read is under way, which only a later report ends.
    pub busy: bool,
}

impl Docs {
    /// Takes the agent's next report. The chip says "Document" so it never reads as a pinned chat.
    pub fn apply(&mut self, state: &DocState, text: &str) {
        match state {
            DocState::Answered { .. } => self.first_word = Some(text.to_owned()),
            // The agent's words for it say "Ready; other chats may be slower": the line is ours.
            DocState::FitsSlower { .. } => {
                self.chip = Some("Document · Ready".into());
                self.slower = Some(SLOWER);
            }
            // The pin went: nothing is ready, and other chats are no longer slower (#591 review).
            DocState::Released => {
                self.chip = None;
                self.slower = None;
            }
            _ => {
                self.chip = Some(format!("Document · {text}"));
                self.slower = None;
            }
        }
        if !matches!(state, DocState::Answered { .. }) {
            self.busy = matches!(state, DocState::MakingRoom { .. })
                || matches!(state, DocState::Reading { done, total, .. } if done < total);
        }
    }

    /// The turn ended (an answer, an error or a Stop): a reload or read it left under way was
    /// refused or stopped, so the chip stops saying it is still going; the notice says why.
    pub fn ended(&mut self) {
        if std::mem::take(&mut self.busy) {
            self.chip = None;
            self.slower = None;
        }
    }
}

re!(
    RESEARCH,
    r"(?i)^\s*(?:(?:please|can you|could you)\s+)*(?:use research|do (?:some |deep )?research|(?:deep )?research|investigate)\b"
);
re!(
    WEB,
    r"(?i)^\s*(?:(?:please|can you|could you)\s+)*(?:use web_answer|search the web|look up)\b"
);

/// What a typed message asks for: research, a web answer, or a plain chat.
pub fn research_mode(text: &str) -> Option<Task> {
    if RESEARCH.is_match(text) {
        Some(Task::Research)
    } else if WEB.is_match(text) {
        Some(Task::Web)
    } else {
        None
    }
}

/// The task a send runs: the Research chip as chosen (on a project folder it reads its docs), and
/// with no chip what the words ask for, unless the chat has files attached or this
/// send attaches some (`files`): "Investigate the methods in this paper" is a question on the
/// documents, not one for research or the web (#591 review).
pub fn send_task(chip: Option<&str>, typed: &str, repo: bool, files: bool) -> Option<Task> {
    match chip {
        Some("Research") if repo => Some(Task::Docs),
        Some("Research") => Some(Task::Research),
        Some(_) => None,
        // Images with no words are a plain chat turn: the model reads them.
        None if typed.is_empty() || files => None,
        None => research_mode(typed),
    }
}

/// The intent a send carries. The Code chip on a folder is a change only where code mode is on
/// (`AppState::code_mode`): off, the core answers a change with no tool, so the turn goes as any
/// other, with its file tools in the folder.
pub fn send_intent(chip: Option<&str>, repo: bool, code_mode: bool) -> Option<Intent> {
    match chip {
        Some("Code") if repo && code_mode => Some(Intent::Change),
        Some("Code") if repo => None,
        Some("Code") => Some(Intent::Code),
        Some("Write") => Some(Intent::Chat),
        _ => None,
    }
}

/// What to tell the user about a local server's HTTP status.
pub fn http_message(code: u16) -> String {
    match code {
        401 => "The API key is missing or incorrect.".into(),
        429 => "The engine is busy. Wait a moment, then retry.".into(),
        503 => "The model is loading or the GPU is unavailable. Check the server and retry.".into(),
        _ => format!("The server returned HTTP {code}."),
    }
}

/// A saved fact's sentence, without the user's words a capture keeps after it.
pub fn fact_sentence(text: &str) -> &str {
    text.split("\nSaid: ").next().unwrap_or(text)
}

/// The facts the side panel lists, the newest first, and how many older ones it leaves to Settings >
/// Memory. `facts` come oldest first, a changed fact last (`memory::list`); the panel took the first
/// three, so a fact saved in the open chat never showed there.
pub fn panel_facts(facts: &[Fact]) -> (Vec<&Fact>, usize) {
    // ponytail: the panel draws every row on every frame; list them all once it draws only the
    // rows in view
    const PANEL_FACTS: usize = 50;
    let shown: Vec<&Fact> = facts.iter().rev().take(PANEL_FACTS).collect();
    let more = facts.len() - shown.len();
    (shown, more)
}

/// Where a fact came from, as the Memory page says it: a capture's `chat <id> turn <n>` by the
/// chat's `title` while it is kept ("a deleted chat" once it is not), anything else as written.
pub fn fact_source(source: &str, title: impl Fn(&str) -> Option<String>) -> String {
    let chat = source
        .strip_prefix("chat ")
        .and_then(|r| r.rsplit_once(" turn "))
        .filter(|(_, n)| n.parse::<u32>().is_ok());
    match chat {
        Some((id, _)) => title(id).unwrap_or_else(|| "a deleted chat".into()),
        None if source.is_empty() => "you".into(),
        None => source.into(),
    }
}

/// A run's access as the Tasks page says it: an MCP server's grant (`mcp.<id>.<install>`) by the
/// server's `name` (its id once it is gone), the web's grants as "the web", any other as written.
/// The install's random token said nothing to the user ("mcp.notion.9XPnMFyRsBOCmgViX1B7Lw").
/// A run without the web says "no web": one saved with "Let tasks use the web" off made up the
/// listings it was asked to find, and nothing on the page said why. A run saved with it that the
/// switch, now off (`web_on`), takes it from says so: its next step gets neither web tool.
pub fn access(scope: &[String], name: impl Fn(&str) -> Option<String>, web_on: bool) -> String {
    let mut out: Vec<String> = Vec::new();
    for grant in scope {
        let said = match grant.strip_prefix("mcp.").and_then(|r| r.rsplit_once('.')) {
            Some((id, _)) => name(id).unwrap_or_else(|| id.to_owned()),
            None if grant.starts_with("network.") && web_on => "the web".into(),
            None if grant.starts_with("network.") => "the web (switched off)".into(),
            None => grant.clone(),
        };
        if !out.contains(&said) {
            out.push(said);
        }
    }
    if !scope.iter().any(|g| g.starts_with("network.")) {
        out.push("no web".into());
    }
    out.join(", ")
}

/// Columns of at least `min` wide, `gap` apart, that fit `width`: one at least, `max` at most.
pub fn columns(width: f32, min: f32, gap: f32, max: u16) -> u16 {
    (((width + gap) / (min + gap)).floor().max(1.) as u16).min(max)
}

/// What an Undo line says after the backend answered, and whether Undo may be tried again: a fact
/// changed since cannot be undone; any other failure (a locked file) can be.
pub fn undo_outcome(err: Option<&str>) -> (String, bool) {
    match err {
        None => ("Undone".into(), false),
        Some(e) if e.contains("changed since") => {
            ("Not undone: it changed since it was saved".into(), false)
        }
        Some(e) => (format!("Not undone: {e}"), true),
    }
}

/// A tool call as the user reads it: what it is doing now, and the step it leaves behind.
pub fn describe(name: &str, a: &Value) -> (String, String) {
    let s = |k: &str| a.get(k).and_then(Value::as_str).unwrap_or("");
    let f = base_name(s("path"));
    // A step a done call leaves keeps a relative path ("src/lib.rs"), whose folders say which
    // file; a full one names the user's home and folders, and shows as the file's name alone.
    let path = match std::path::Path::new(s("path")).is_absolute() {
        true => f,
        false => s("path"),
    };
    let q = ["query", "question", "q", "search"]
        .iter()
        .map(|k| s(k))
        .find(|v| !v.is_empty())
        .unwrap_or("");
    let br = if s("branch").is_empty() {
        "the branch"
    } else {
        s("branch")
    };
    let or = |v: &str, d: &str| {
        if v.is_empty() {
            d.to_owned()
        } else {
            v.to_owned()
        }
    };
    let range = match (
        a.get("start_line").and_then(Value::as_u64),
        a.get("end_line").and_then(Value::as_u64),
    ) {
        (Some(s), Some(e)) => format!(", lines {s}–{e}"),
        (Some(s), None) => format!(", lines {s} on"),
        _ => String::new(),
    };
    let r = |now: String, done: String| (now, done);
    match name {
        "research" => r(
            "Researching your question".into(),
            "Researched your question".into(),
        ),
        "meta_analysis" => r(
            "Extracting the data for your meta-analysis".into(),
            "Extracted the data for your meta-analysis".into(),
        ),
        "web_answer" => r(
            "Finding an answer with sources".into(),
            "Found an answer with sources".into(),
        ),
        "ask_docs" => r(
            "Reading your documents".into(),
            "Read your documents".into(),
        ),
        "read_papers" => r(
            match a
                .get("papers")
                .and_then(Value::as_array)
                .map_or(0, Vec::len)
            {
                1 => "Reading 1 paper".into(),
                n => format!("Reading {n} papers"),
            },
            "Read your papers".into(),
        ),
        "list_dir" => r(
            format!("Looking in {}", or(f, "a folder")),
            format!("Looked in {}", or(path, "a folder")),
        ),
        "read_file" | "view" | "show_file" => r(
            format!("Reading {}", or(f, "a file")),
            format!("Read {}{range}", or(path, "a file")),
        ),
        "search_files" => r(
            format!("Searching files for “{}”", clip(q, 40)),
            format!("Searched files for “{}”", clip(q, 48)),
        ),
        "find_files" => r(
            format!("Looking for {}", clip(s("pattern"), 40)),
            format!("Looked for {}", clip(s("pattern"), 48)),
        ),
        "write_file" => r(
            format!("Writing {}", or(f, "a file")),
            format!("Wrote {}", or(path, "a file")),
        ),
        "changed_files" => r(
            format!("Checking what changed on {br}"),
            format!("Listed what changed on {br}"),
        ),
        "diff_file" => r(
            format!("Reading the changes to {}", or(f, "a file")),
            format!("Read the changes to {}", or(path, "a file")),
        ),
        "log" => r(
            format!("Reading the history of {br}"),
            format!("Read the history of {br}"),
        ),
        "recall" => r(
            "Checking what I remember".into(),
            format!("Looked in my memory for “{}”", clip(q, 40)),
        ),
        "remember" => r(
            "Remembering this".into(),
            format!("Remembered “{}”", clip(s("text"), 48)),
        ),
        "forget" => r(
            format!("Forgetting {}", or(s("slug"), "a note")),
            format!("Forgot {}", or(s("slug"), "a note")),
        ),
        "search" => r(
            format!("Searching the code for “{}”", clip(s("pattern"), 40)),
            format!(
                "Searched {} for “{}”",
                or(path, "the code"),
                clip(s("pattern"), 48)
            ),
        ),
        "edit" => r(
            format!("Editing {}", or(f, "a file")),
            format!("Edited {}", or(path, "a file")),
        ),
        "run_tests" => r("Running the tests".into(), "Ran the tests".into()),
        "bash" => r(
            format!("Running {}", clip(s("command"), 40)),
            format!("Ran {}", clip(s("command"), 64)),
        ),
        // An MCP server's tool (`<server>__<tool>`), before the web words its tool name may hold.
        _ if crate::mcp::outside_tool(name).is_some() => {
            let (server, tool) = crate::mcp::outside_tool(name).unwrap_or_default();
            let (server, tool) = (server.replace('_', " "), tool.replace('_', " "));
            r(
                format!("Asking {server}: {tool}"),
                format!("Asked {server}: {tool}"),
            )
        }
        _ if ["search", "web", "url", "browse", "fetch", "http", "page"]
            .iter()
            .any(|w| name.contains(w)) =>
        {
            let u = or(s("url"), s("href"));
            if u.is_empty() {
                r(
                    "Searching the web".into(),
                    format!("Searched the web for “{}”", clip(q, 48)),
                )
            } else {
                let host = u
                    .split("://")
                    .nth(1)
                    .unwrap_or(&u)
                    .split(['/', '?', '#'])
                    .next()
                    .unwrap_or("");
                r(
                    format!("Opening {}", host.trim_start_matches("www.")),
                    format!("Opened {}", clip(&u, 64)),
                )
            }
        }
        _ => {
            let w = name.replace('_', " ");
            r(format!("Running {w}"), format!("Ran {w}"))
        }
    }
}

re!(LINES, r" \((\d+) lines\)$");
re!(TESTS, r"(\d+) passed, (\d+) failed");
re!(AT_LINE, r" at line (\d+)");

re!(
    CALL_TAIL,
    r"(?:^|\n)[ \t]*(?:(?:<tool_call>|<function-call>|<\|python_tag\|>|\[TOOL_CALLS\])\s*(?:(?:[\[{]|<function=)[\s\S]*)?|<function=[^>\n]+>[\s\S]*)$"
);

/// A step's reasoning without the calls it ends with, read as the agent reads them
/// (`larch_agent::parse::terminal_calls`): what it shows once those calls ran as tool steps
/// (`Thread::steps`), as their markup is then no reasoning to read. A call the reasoning goes on
/// past was only considered, and stays.
pub fn reasoning_words(text: &str) -> &str {
    use larch_agent::parse::{Family, terminal_calls};
    let end = terminal_calls(Family::Qwen3, text).map_or(text.len(), |(at, _)| at);
    text[..end].trim()
}

/// A saved reply as words: a reply a retry followed keeps its call's markup, an opener the parser
/// reads (larch's `toolcall::Family::wrappers`) at a line's start, then a call's JSON, Qwen 3.5's
/// XML body (`<function=NAME>`) or nothing, or that XML body bare, as the parser also reads it;
/// one named in prose or a code block stays.
pub fn reply_words(text: &str) -> String {
    let Some(call) = CALL_TAIL.find(text) else {
        return text.trim_end().to_owned();
    };
    // An opener inside a code block that is still open is an example: the fences are
    // `md_blocks`'s, so a `~~~` block counts, and a block is closed only by its own fence.
    let mut open: Option<(u8, usize)> = None;
    for line in text[..call.start()].lines() {
        open = match open {
            Some((ch, n)) => {
                let l = line.trim();
                (l.len() < n || !l.bytes().all(|b| b == ch)).then_some((ch, n))
            }
            None => fence(line).map(|(ch, n, _)| (ch, n)),
        };
    }
    match open {
        None => text[..call.start()].trim_end().to_owned(),
        Some(_) => text.trim_end().to_owned(),
    }
}

/// A saved tool result's step line: a count, as the live card's summary (larch-agent's
/// `run::summary`), since a file's first line, such as a markdown list item, says nothing of the
/// call.
pub fn saved_step(content: &str) -> String {
    let lines: Vec<&str> = content
        .strip_suffix('\n')
        .unwrap_or(content)
        .split('\n')
        .collect();
    match lines.len() {
        1 => lines[0].chars().take(80).collect(),
        n => format!("{n} lines"),
    }
}

/// Why a code run stopped, for its packet card.
pub fn stop_line(why: &str) -> String {
    if why.contains("nothing new") && why.ends_with("ended with the model's answer") {
        return "Stopped early: it ran out of room to hold the files it needed, so it could not \
                finish this"
            .into();
    }
    format!("Stopped: {why}")
}

/// A tool result's line as the user wants it: what came of the call, not the tool's words.
pub fn tidy_sum(name: &str, sum: &str) -> String {
    let lines = LINES.captures(sum).map(|m| m[1].to_owned());
    match name {
        "list_dir" => match sum.strip_suffix(" lines").or(sum.strip_suffix(" line")) {
            Some(k) if k.bytes().all(|b| b.is_ascii_digit()) => {
                format!("{k} {}", if k == "1" { "item" } else { "items" })
            }
            _ => sum.into(),
        },
        "write_file" if sum.starts_with("wrote ") && sum.contains(" bytes to ") => {
            format!("{} bytes", &sum[6..sum.find(" bytes").unwrap_or(6)])
        }
        // The fact's file name: the step's line already quotes the fact.
        "remember" => String::new(),
        "search" if sum.starts_with("no line matches ") => "no matches".into(),
        "search" => lines.map_or("1 match".into(), |n| format!("{n} matches")),
        "view" => lines.map_or("1 line".into(), |n| format!("{n} lines")),
        "edit" => AT_LINE
            .captures(sum)
            .map_or(String::new(), |m| format!("line {}", &m[1])),
        "run_tests" if TESTS.is_match(sum) => {
            let m = TESTS.captures(sum).expect("matched");
            if &m[2] != "0" {
                format!("{} failed, {} passed", &m[2], &m[1])
            } else {
                format!("all {} passed", &m[1])
            }
        }
        "bash" => LINES.replace(sum, "").into_owned(),
        _ => sum.into(),
    }
}

/// A block of a reply.
#[derive(Clone, Debug, PartialEq)]
pub enum Block {
    Para(Vec<String>),
    List(Vec<Li>),
    Heading(usize, String),
    Code {
        lang: String,
        body: String,
    },
    /// A `>` quote's lines.
    Quote(Vec<String>),
    /// A `---` line.
    Rule,
    /// A pipe table: its header cells, each column's alignment, its rows.
    Table {
        head: Vec<String>,
        align: Vec<Align>,
        rows: Vec<Vec<String>>,
    },
    /// A display formula's LaTeX (`$$…$$`, `\[…\]`, a ```` ```math ```` fence), so far.
    Math(String),
}

/// A list item.
#[derive(Clone, Debug, PartialEq)]
pub struct Li {
    /// 0 for the outer list, 1 for a list inside one of its items, …
    pub depth: usize,
    /// The number written, `3.`; None for a bullet.
    pub mark: Option<String>,
    pub text: String,
}

/// How a table column's cells sit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

re!(LI, r"^(\s*)([-*+]|\d{1,9}[.)])\s+");
re!(MD_FENCE, r"^\s*(`{3,}|~{3,})\s*([\w+#.-]*)");
re!(
    RULE,
    r"^ {0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$"
);
re!(TABLE_SEP, r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$");
re!(QUOTE, r"^\s{0,3}> ?");

/// The code fence `line` opens: its character, its length and its language. Backticks with
/// another after them on the line hold code in a sentence and open none, as CommonMark has it.
fn fence(line: &str) -> Option<(u8, usize, String)> {
    let f = MD_FENCE.captures(line)?;
    let ch = f[1].as_bytes()[0];
    let rest = &line[f.get(1)?.end()..];
    (ch == b'~' || !rest.contains('`')).then(|| (ch, f[1].len(), f[2].to_owned()))
}

/// Whether `t`, between two `$$`, stands between price levels (`$$–$$`, `($$) and ($$)`) and is
/// no formula.
fn between_prices(t: &str) -> bool {
    t.starts_with(')')
        || t.ends_with('(')
        || !t.contains(|c: char| c.is_alphanumeric() || c == '\\')
}

/// Whether `t`, between two `$$` on lines of their own, is text between price levels and no
/// formula: it has words and none of a formula's signs.
fn between_levels(t: &str) -> bool {
    !t.contains(['\\', '^', '_', '=', '{', '+', '<', '>'])
        && !t.chars().all(char::is_alphanumeric)
        && (t.split_whitespace()).any(|w| w.chars().filter(|c| c.is_alphabetic()).count() > 2)
}

/// A line that opens a display formula: the formula, and whether it closed on the line. Three
/// dollars or more are a price level, and so are the `$$` beside them.
fn math_open(t: &str) -> Option<(String, bool)> {
    let t = t.trim();
    let (open, close) = if t.starts_with("$$") && !t.contains("$$$") {
        ("$$", "$$")
    } else if t.starts_with(r"\[") {
        (r"\[", r"\]")
    } else {
        return None;
    };
    let rest = &t[open.len()..];
    match rest.find(close) {
        // `$$x$$ and more` is a line of text with math in it.
        Some(i) if !rest[i + close.len()..].trim().is_empty() => None,
        Some(i) if open == "$$" && between_prices(rest[..i].trim()) => None,
        Some(i) => Some((rest[..i].to_owned(), true)),
        None => Some((rest.to_owned(), false)),
    }
}

/// The display formula opening at `lines[i]`: its source, the text after its close on the
/// closing line, and the line after it. None when it never closes: while a reply streams the
/// formula shows as its source until the close arrives (drawing each partial formula would keep
/// an image per token), and in a finished reply a stray `$$` stays text rather than turning the
/// rest of the reply into one formula. `unclosed` is set once no `\]` is left below: a reply
/// stuck on `\[` is then not read to its end again for each one (a `$$` closes the last).
fn math_block(lines: &[&str], i: usize, unclosed: &mut bool) -> Option<(String, String, usize)> {
    let (first, closed) = math_open(lines[i])?;
    if closed {
        return Some((first.trim().to_owned(), String::new(), i + 1));
    }
    let close = if lines[i].trim().starts_with("$$") {
        "$$"
    } else {
        r"\]"
    };
    if close == r"\]" && *unclosed {
        return None;
    }
    // A legend's `$$ = moderate` opens nothing: a formula begun on the `$$` line has no blank
    // line, but for one that holds TeX.
    let legend = close == "$$" && !first.trim().is_empty() && !first.contains('\\');
    let mut body = vec![first];
    for (j, l) in lines.iter().enumerate().skip(i + 1) {
        if legend && l.trim().is_empty() || close == "$$" && l.contains("$$$") {
            return None;
        }
        if let Some(k) = l.find(close) {
            body.push(l[..k].to_owned());
            let tex = body.join("\n").trim().to_owned();
            if close == "$$" && (between_prices(&tex) || between_levels(&tex)) {
                return None;
            }
            let after = l[k + close.len()..].trim().to_owned();
            return Some((tex, after, j + 1));
        }
        body.push((*l).to_owned());
    }
    *unclosed |= close == r"\]";
    None
}

fn block_start(t: &str) -> bool {
    fence(t).is_some()
        || HEADING.is_match(t)
        || RULE.is_match(t)
        || QUOTE.is_match(t)
        || math_open(t).is_some()
}

/// Whether a table's header and the rule under it start at `lines[i]`.
fn table_at(lines: &[&str], i: usize) -> bool {
    lines[i].contains('|')
        && (lines.get(i + 1)).is_some_and(|n| TABLE_SEP.is_match(n) && n.contains(['|', ':']))
}

/// Where the text before the `<br>` that ends `cell` stops.
fn before_br(cell: &str) -> Option<usize> {
    let ends = |tag: &str| {
        let at = cell.len().checked_sub(tag.len())?;
        (cell.as_bytes()[at..].eq_ignore_ascii_case(tag.as_bytes())).then_some(at)
    };
    let at = ends("<br>")
        .or_else(|| ends("<br/>"))
        .or_else(|| ends("<br />"))?;
    Some(cell[..at].trim_end_matches(' ').len())
}

/// A table row's cells: split on `|` outside code, its outer pipes dropped, each `<br>` outside
/// code a new line (Markdown has no other way to break a cell's line).
fn cells(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = if t.ends_with('|') && !t.ends_with(r"\|") {
        &t[..t.len() - 1]
    } else {
        t
    };
    let mut out = vec![String::new()];
    let (mut code, mut esc) = (false, false);
    for (i, c) in t.char_indices() {
        let cell = out.last_mut().expect("one cell at least");
        match c {
            '|' if !code && !esc => out.push(String::new()),
            '|' if esc => {
                cell.pop();
                cell.push('|');
            }
            '`' => {
                // Code opens only where it closes: "Ctrl+`" is a key.
                code = !code && t[i + 1..].contains('`');
                cell.push(c);
            }
            '>' if !code => {
                cell.push(c);
                if let Some(before) = before_br(cell) {
                    cell.truncate(before);
                    cell.push('\n');
                }
            }
            ' ' if cell.ends_with('\n') => {}
            _ => cell.push(c),
        }
        esc = c == '\\';
    }
    out.into_iter().map(|c| c.trim().to_owned()).collect()
}

/// Paragraphs, lists, headings, code fences, quotes, rules, tables and display math. A block
/// still streaming (a fence or formula with no end yet) runs to the end of the text.
pub fn md_blocks(text: &str) -> Vec<Block> {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut out = Vec::new();
    let mut i = 0;
    let mut unclosed = false;
    while i < lines.len() {
        let t = lines[i];
        if t.trim().is_empty() {
            i += 1;
            continue;
        }
        if let Some((ch, n, lang)) = fence(t) {
            let mut j = i + 1;
            // The indent of the list step it stands under is not the code's; code that does not
            // have it, under a fence that does, stays as written.
            let indent = &t[..t.len() - t.trim_start().len()];
            let code = lines[j..].iter().find(|l| !l.trim().is_empty());
            let indent = match code {
                Some(l) if l.starts_with(indent) => indent,
                _ => "",
            };
            let mut body = Vec::new();
            while j < lines.len() {
                let l = lines[j].trim();
                if l.len() >= n && l.bytes().all(|b| b == ch) {
                    break;
                }
                let same = (lines[j].chars().zip(indent.chars())).take_while(|(a, b)| a == b);
                body.push(&lines[j][same.map(|(c, _)| c.len_utf8()).sum()..]);
                j += 1;
            }
            let body = body.join("\n");
            // A ```math fence still open shows as code until it closes (`math_block`).
            out.push(if lang == "math" && j < lines.len() {
                Block::Math(body)
            } else {
                Block::Code { lang, body }
            });
            i = j + 1;
            continue;
        }
        if let Some((tex, after, next)) = math_block(&lines, i, &mut unclosed) {
            out.push(Block::Math(tex));
            if !after.is_empty() {
                out.push(Block::Para(vec![after]));
            }
            i = next;
            continue;
        }
        if let Some(h) = HEADING.captures(t) {
            out.push(Block::Heading(h[1].len(), h[2].to_owned()));
            i += 1;
            continue;
        }
        if RULE.is_match(t) {
            out.push(Block::Rule);
            i += 1;
            continue;
        }
        if QUOTE.is_match(t) {
            let mut quote = Vec::new();
            while i < lines.len() && QUOTE.is_match(lines[i]) {
                let l = QUOTE.replace(lines[i], "");
                if !l.trim().is_empty() {
                    quote.push(l.into_owned());
                }
                i += 1;
            }
            out.push(Block::Quote(quote));
            continue;
        }
        if table_at(&lines, i) {
            let head = cells(t);
            let align = cells(lines[i + 1])
                .iter()
                .map(|c| match (c.starts_with(':'), c.ends_with(':')) {
                    (true, true) => Align::Center,
                    (false, true) => Align::Right,
                    _ => Align::Left,
                })
                .collect();
            let mut rows = Vec::new();
            let mut j = i + 2;
            while j < lines.len() && lines[j].contains('|') && !lines[j].trim().is_empty() {
                rows.push(cells(lines[j]));
                j += 1;
            }
            out.push(Block::Table { head, align, rows });
            i = j;
            continue;
        }
        if LI.is_match(t) {
            let mut items: Vec<Li> = Vec::new();
            // The indents of the lists open around this line, outermost first.
            let mut indents: Vec<usize> = Vec::new();
            // The last number at each depth: a list counts up from the number it starts at, as
            // CommonMark does, so `1. 1. 1.` reads 1, 2, 3 and a list split by code goes on at 3.
            let mut numbers: Vec<Option<u64>> = Vec::new();
            let mut k = i;
            while k < lines.len() {
                let ln = lines[k];
                if ln.trim().is_empty() {
                    // A blank line between items keeps the list; one before anything else ends it.
                    if lines.get(k + 1).is_some_and(|n| LI.is_match(n)) {
                        k += 1;
                        continue;
                    }
                    break;
                }
                if k > i && (block_start(ln.trim_start()) || table_at(&lines, k)) {
                    break;
                }
                if let Some(m) = LI.captures(ln) {
                    let indent = m[1].chars().map(|c| if c == '\t' { 4 } else { 1 }).sum();
                    while indents.last().is_some_and(|&top| indent < top) {
                        indents.pop();
                    }
                    if indents.last().is_none_or(|&top| indent > top) {
                        indents.push(indent);
                    }
                    let depth = indents.len() - 1;
                    numbers.resize(depth + 1, None);
                    let written = m[2].trim_end_matches(['.', ')']).parse::<u64>().ok();
                    numbers[depth] = written.map(|w| numbers[depth].map_or(w, |n| n + 1));
                    items.push(Li {
                        depth,
                        mark: numbers[depth].map(|n| format!("{n}.")),
                        text: ln[m.get(0).expect("whole").end()..].to_owned(),
                    });
                } else if ln.starts_with([' ', '\t']) && !items.is_empty() {
                    let last = items.len() - 1;
                    items[last].text = format!("{} {}", items[last].text, ln.trim());
                } else {
                    break;
                }
                k += 1;
            }
            out.push(Block::List(items));
            i = k.max(i + 1);
            continue;
        }
        let mut para: Vec<String> = Vec::new();
        let mut k = i;
        while k < lines.len() {
            let ln = lines[k];
            if ln.trim().is_empty() || k > i && (block_start(ln) || LI.is_match(ln)) {
                break;
            }
            // A table starts under the line before it, not under the paragraph.
            if k > i && table_at(&lines, k) {
                break;
            }
            para.push(ln.to_owned());
            k += 1;
        }
        out.push(Block::Para(para));
        i = k.max(i + 1);
    }
    out
}

/// How a span of a line is drawn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Span {
    Plain,
    Bold,
    Italic,
    Code,
    Strike,
    /// A link's words, and where it goes.
    Link(String),
    /// Inline math, as Unicode (`math::unicode`), and its TeX source.
    Math(String),
    /// Marks inside one another, the outermost first: `**[a](url)**` is bold and a link.
    Nested(Vec<Span>),
}

impl Span {
    /// The marks on the span's text, one unless they nest.
    pub fn marks(&self) -> &[Span] {
        match self {
            Span::Nested(marks) => marks,
            mark => std::slice::from_ref(mark),
        }
    }
}

/// How deep marks nest; deeper ones show as written, so no reply can overflow the stack.
const MARK_DEPTH: usize = 4;

// Emphasis has no space just inside its marks (CommonMark): `5 * 3 * 2`, `*.log and *.tmp` and
// `x ** 2` keep their stars. It may hold the other kind, code and spaced stars: `*a **b***`,
// `**5 * 3**`. One slip is common enough to read as meant: `**Total: ** 5`.
re!(
    INLINE,
    concat!(
        r"(`{2,}[^\n]+?`{2,}|`[^`\n]+`)",
        r"|(^|[\s(])(\*(?:\*\*[^*]+\*\*|[^*\s])(?:(?:`[^`\n]+`|\*\*|\s\*\s|[^*])*[^*\s](?:\*\*)?)?\*|_[^_\s](?:[^_]*[^_\s])?_)([\s).,;:!?]|$)",
        r"|\*\*([^*\s][^*\n]*:[ \t]+|\*?[^*\s](?:(?:`[^`\n]+`|\s\*\*\s|\*?[^*])*\*?[^*\s])?\*?)\*\*",
        r#"|\[([^\]\n]+)\]\(((?:[^()\s]|\([^()\s]*\))+)(?:\s+(?:"[^"\n]*"|'[^'\n]*'))?\)|~~([^~\n]+)~~"#,
        r"|\$\$([^$\n]+)\$\$|\\\((.+?)\\\)|\\\$|\$([^\s$](?:[^$\n]*[^\s$\\])?)\$|\$[ \t]+([^\s$](?:[^$\n]*[^\s$\\])?)[ \t]+\$"
    )
);

/// A line split into spans: inline code, bold, italics, struck text, links and inline math.
pub fn spans(s: &str) -> Vec<(String, Span)> {
    spans_at(s, 0)
}

/// Whether `t`, between stars, stands between two globs or arguments and is no emphasis:
/// `a/**/b and c/**/d`, `COUNT(*) not SUM(*)`, `f(**x) or g(**y)`. A bold folder's name, `/etc/`,
/// has slashes at its ends too, and no space.
fn between_stars(t: &str) -> bool {
    let t = t.trim_matches('*');
    let globs = t.starts_with('/') && t.ends_with('/') && t.contains(char::is_whitespace);
    t.starts_with(')') || t.ends_with('(') || globs
}

/// How many backticks `s` opens with, and where the next run of just as many starts on its line:
/// the code between them may hold runs of another length (CommonMark).
fn code_end(s: &str) -> (usize, Option<usize>) {
    let run = |s: &str| s.bytes().take_while(|b| *b == b'`').count();
    let n = run(s);
    let s = s.split('\n').next().unwrap_or_default();
    let mut at = n;
    while let Some(i) = s[at..].find('`') {
        at += i;
        match run(&s[at..]) {
            m if m == n => return (n, Some(at)),
            m => at += m,
        }
    }
    (n, None)
}

/// `spans` of `s`, which stands inside `depth` marks.
fn spans_at(s: &str, depth: usize) -> Vec<(String, Span)> {
    let mut out: Vec<(String, Span)> = Vec::new();
    let mut push = |t: &str, k: Span| {
        if t.is_empty() {
            return;
        }
        match out.last_mut() {
            Some((p, pk)) if *pk == k => p.push_str(t),
            _ => out.push((t.to_owned(), k)),
        }
    };
    // What stands inside `mark`, each part with its own marks too.
    let inside = |s: &str, mark: Span| -> Vec<(String, Span)> {
        if depth == MARK_DEPTH {
            return vec![(s.to_owned(), mark)];
        }
        (spans_at(s, depth + 1).into_iter())
            .map(|(t, k)| match (&mark, k) {
                (Span::Plain, k) => (t, k),
                (_, Span::Plain) => (t, mark.clone()),
                (_, k) => (t, Span::Nested([mark.marks(), k.marks()].concat())),
            })
            .collect()
    };
    let mut at = 0;
    while let Some(m) = INLINE.captures_at(s, at) {
        let whole = m.get(0).expect("whole match");
        push(&s[at..whole.start()], Span::Plain);
        let g = |i: usize| m.get(i).map_or("", |g| g.as_str());
        let (mut parts, mut end) = (Vec::new(), whole.end());
        if m.get(1).is_some() {
            let from = whole.start();
            let (n, close) = code_end(&s[from..]);
            if let Some(close) = close {
                // Two backticks or more hold code with a backtick in it, a space at each end.
                let code = &s[from + n..from + close];
                let bare = code.strip_prefix(' ').and_then(|c| c.strip_suffix(' '));
                let bare = bare.filter(|c| !c.trim().is_empty());
                push(bare.unwrap_or(code), Span::Code);
                end = from + close + n;
            } else {
                end = from + n;
                push(&s[from..end], Span::Plain);
            }
        } else if let Some(t) = m.get(3).or(m.get(5)).filter(|t| between_stars(t.as_str())) {
            // Read on after its opening stars.
            let t = t.as_str();
            end = m.get(3).or(m.get(5)).expect("matched").start();
            end += t.len() - t.trim_start_matches('*').len();
            push(&s[whole.start()..end], Span::Plain);
        } else if m.get(3).is_some() {
            push(g(2), Span::Plain);
            parts = inside(&g(3)[1..g(3).len() - 1], Span::Italic);
            // The space after it may stand before the next one: `*a* *b*`.
            end = m.get(4).expect("matched").start();
        } else if m.get(5).is_some() {
            parts = inside(g(5), Span::Bold);
        } else if m.get(6).is_some() {
            // Only a web page opens on a click: a model (or a page it read) can write any address,
            // and `file:`, `ms-settings:` or a program's path would open or run it.
            parts = inside(g(6), web_url(g(7)).map_or(Span::Plain, Span::Link));
        } else if m.get(8).is_some() {
            parts = inside(g(8), Span::Strike);
        } else if let Some(tex) = m.get(9).or(m.get(10)).or(m.get(11)).or(m.get(12)) {
            // `$20/$30` is two prices: a `$…$` right before a digit is not math. Models also pad
            // math with spaces (`$ x^2 + 5 $`, `$ n $`); padded, it is math when it is one token
            // that is not a number, or holds a TeX or operator sign, and no number follows it, so
            // `$ 5 for that and $ 10` stays prices. Long math stays as written.
            let padded = m.get(12).is_some();
            let after = &s[whole.end()..];
            let after = if padded { after.trim_start() } else { after };
            let price =
                (m.get(11).is_some() || padded) && after.starts_with(|c: char| c.is_ascii_digit());
            let t = tex.as_str();
            let token = !t.contains(char::is_whitespace)
                && !t
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.' || c == ',');
            let words = !token && !t.contains(['\\', '^', '_', '=', '{', '+', '<', '>']);
            // Price levels are not math either: `$$–$$$`, `($$) and ($$)`, `$$ and $$`. A dollar
            // more on either side makes a longer run, which delimits nothing.
            let (opens, closes) = (
                s[at..whole.start()].ends_with('$'),
                s[whole.end()..].starts_with('$'),
            );
            let level = if m.get(9).is_some() {
                let spaced = t.starts_with(char::is_whitespace) || t.ends_with(char::is_whitespace);
                let word = |w: &str| w.chars().filter(|c| c.is_alphabetic()).count() > 2;
                opens || closes || between_prices(t) || spaced && words && t.split(' ').any(word)
            } else if m.get(11).is_some() {
                opens || t.starts_with(')') || t.ends_with('(') || closes && between_prices(t)
            } else {
                padded && (opens || closes)
            };
            if price || padded && words || level || tex.len() > 300 {
                push(whole.as_str(), Span::Plain);
            } else {
                let tex = tex.as_str();
                push(&crate::math::unicode(tex), Span::Math(tex.to_owned()));
            }
        } else {
            // `\$`: a dollar sign.
            push("$", Span::Plain);
        }
        parts.into_iter().for_each(|(t, k)| push(&t, k));
        at = end;
    }
    push(&s[at..], Span::Plain);
    out
}

/// A unified diff's lines, each with its kind: a file header, an added or removed line, a hunk
/// header or context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffKind {
    File,
    Hunk,
    Add,
    Del,
    Same,
}

/// The lines of `diff` worth showing, at most `max`.
pub fn diff_lines(diff: &str, max: usize) -> Vec<(DiffKind, String)> {
    let mut out = Vec::new();
    for l in diff.lines() {
        if out.len() >= max {
            break;
        }
        let k = if l.starts_with("diff --git ") {
            out.push((
                DiffKind::File,
                l.rsplit(" b/").next().unwrap_or(l).to_owned(),
            ));
            continue;
        } else if l.starts_with("+++") || l.starts_with("---") || l.starts_with("index ") {
            continue;
        } else if l.starts_with("@@") {
            DiffKind::Hunk
        } else if l.starts_with('+') {
            DiffKind::Add
        } else if l.starts_with('-') {
            DiffKind::Del
        } else {
            DiffKind::Same
        };
        out.push((k, l.to_owned()));
    }
    out
}

/// The OS asks for less motion: GNOME's animations off, macOS's Reduce motion, or Windows's
/// "Animate controls and elements" off.
pub fn os_reduce_motion() -> bool {
    let out = |cmd: &str, args: &[&str]| {
        larch_agent::tool::no_window(&mut std::process::Command::new(cmd))
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
    };
    if cfg!(target_os = "macos") {
        out(
            "defaults",
            &["read", "com.apple.universalaccess", "reduceMotion"],
        )
        .is_some_and(|v| v == "1")
    } else if cfg!(windows) {
        out(
            "reg",
            &[
                "query",
                r"HKCU\Control Panel\Desktop\WindowMetrics",
                "/v",
                "MinAnimate",
            ],
        )
        .is_some_and(|v| v.trim_end().ends_with('0'))
    } else {
        out(
            "gsettings",
            &["get", "org.gnome.desktop.interface", "enable-animations"],
        )
        .is_some_and(|v| v == "false")
    }
}

/// `s` with its first letter a capital, as a service's lower-case error reads in a sentence.
pub fn capital(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
}

/// A shortcut as Settings shows it: `M-n` with `m` "Ctrl" is Ctrl+N.
pub fn keys(k: &str, m: &str) -> String {
    let k = k.replace("M-", &format!("{m}-"));
    k.split('-').map(capital).collect::<Vec<_>>().join("+")
}

#[cfg(test)]
mod tests {
    use larch_app::contract::{Fit, Short};

    /// The card says where a model that is more than the GPU goes, and what one that does not fit
    /// is short of.
    #[test]
    fn a_fit_says_what_is_short() {
        const GB: u64 = 1 << 30;
        let fits = |max_seqs, cpu_layers, ssd_bytes| Fit::Fits {
            need_bytes: 9 * GB,
            kv_bytes: GB,
            kv_tokens: 8192,
            max_seqs,
            cpu_layers,
            ssd_bytes,
        };
        let words = |f: &Fit| {
            let (a, b) = super::fit_words(f);
            format!("{a}: {b}")
        };
        assert_eq!(words(&fits(1, 0, 0)), "Fits: room for 1 chat at once");
        assert_eq!(
            words(&fits(3, 4, 0)),
            "Fits: room for 3 chats at once · part runs on the CPU"
        );
        assert_eq!(
            words(&fits(5, 0, 3 * GB)),
            "Fits: room for 5 chats at once · 3.0 GB read from the SSD"
        );
        assert_eq!(super::too_big("a.gguf", &fits(1, 0, 0)), None);
        assert_eq!(super::too_big("a.gguf", &Fit::Unknown), None);
        for (short, card, warning) in [
            (
                Short::Gpu,
                "Too big: needs 20.0 GB, the GPU has 12.0 GB",
                "a.gguf needs 20.0 GB of GPU memory; this GPU has 12.0 GB.",
            ),
            (
                Short::GpuNow,
                "No room now: needs 20.0 GB, 12.0 GB is free",
                "a.gguf needs 20.0 GB of GPU memory; 12.0 GB is free. Close what else uses the GPU.",
            ),
            (
                Short::Memory,
                "Too big: needs 20.0 GB of memory, this computer has 12.0 GB",
                "a.gguf needs 20.0 GB of memory; this computer has 12.0 GB.",
            ),
        ] {
            let f = Fit::TooBig {
                need_bytes: 20 * GB,
                have_bytes: 12 * GB,
                short,
            };
            assert_eq!(words(&f), card);
            assert_eq!(super::too_big("a.gguf", &f).as_deref(), Some(warning));
        }
    }

    #[test]
    fn making_left_reads_as_the_download_rows_do() {
        assert_eq!(super::making_left(0., 0.), "0 %");
        assert_eq!(super::making_left(0.01, 5.), "1 %");
        assert_eq!(super::making_left(0.5, 30.), "50 % · 30 s left");
        assert_eq!(super::making_left(0.25, 120.), "25 % · 6 min left");
        assert_eq!(super::making_left(0.1, 2000.), "10 % · 5 h left");
        assert!(!super::FASTER_NOTE.to_lowercase().contains("repack"));
        assert!(
            !super::FASTER_NOTE.contains('%'),
            "no speed figure measured on another card"
        );
    }

    #[test]
    fn a_quoted_link_keeps_its_words() {
        let p = |s: &str| super::plain_links(s).into_owned();
        assert_eq!(
            p("by [VTECaddict](https://www.e90post.com/m.php?u=1) said"),
            "by VTECaddict said"
        );
        // A quote cut inside the address still loses it.
        assert_eq!(p("[skow](https://www.e90post.com/forums/mem"), "skow");
        assert_eq!(p("a [1] and [b] stay"), "a [1] and [b] stay");
    }

    /// A heading's bold marks are not drawn, but its block keeps the raw title, which the
    /// outline's jump links match.
    #[test]
    fn a_bold_heading_keeps_its_outline_link() {
        let text = "## 1. **Shop**\nOpen daily.\n";
        let section = Section {
            title: "1. **Shop**".into(),
            text: String::new(),
            level: 2,
        };
        assert_eq!(heading_blocks(text, &[section]), vec![Some(0)]);
        let shown: String = spans("1. **Shop**").into_iter().map(|(s, _)| s).collect();
        assert_eq!(shown, "1. Shop");
        let kept: String = spans("__init__ and snake_case")
            .into_iter()
            .map(|(s, _)| s)
            .collect();
        assert_eq!(kept, "__init__ and snake_case");
    }

    /// The memory cards hold the file's weights and the estimated chats to what the device
    /// measures: past it the weights keep their share and the chats the rest, never the reverse.
    #[test]
    fn the_memory_split_fits_the_measure() {
        const G: u64 = 1 << 30;
        assert_eq!(memory_split(10 * G, 2 * G, None), (10 * G, 2 * G, 12 * G));
        assert_eq!(
            memory_split(10 * G, 2 * G, Some(14 * G)),
            (10 * G, 2 * G, 14 * G)
        );
        // A model streaming experts from the SSD: the file is larger than what is held.
        assert_eq!(memory_split(30 * G, G, Some(18 * G)), (18 * G, 0, 18 * G));
        // A hybrid whose KV the estimate prices on every layer: the weights stay whole.
        assert_eq!(
            memory_split(10 * G, 9 * G, Some(14 * G)),
            (10 * G, 4 * G, 14 * G)
        );
    }

    #[test]
    fn a_facts_chat_is_named_by_its_title() {
        let title = |id: &str| (id == "17950-29476").then(|| "Create Notion Calendar".to_owned());
        let f = |s: &str| super::fact_source(s, title);
        assert_eq!(f("chat 17950-29476 turn 1"), "Create Notion Calendar");
        assert_eq!(f("chat 17946-19596 turn 12"), "a deleted chat");
        assert_eq!(f(""), "you");
        assert_eq!(f("chat about turnips"), "chat about turnips");
        assert_eq!(f("chat x turn two"), "chat x turn two");
    }

    #[test]
    fn a_runs_access_names_its_servers_and_the_web() {
        let name = |id: &str| (id == "notion").then(|| "Notion".to_owned());
        let scope = |g: &[&str]| g.iter().map(|g| g.to_string()).collect::<Vec<_>>();
        let a = |g: &[&str]| super::access(&scope(g), name, true);
        assert_eq!(a(&["mcp.notion.9XPnMFyRsBOCmgViX1B7Lw"]), "Notion, no web");
        let web = ["network.web_search", "network.fetch_page", "mcp.gone.abc"];
        assert_eq!(a(&web), "the web, gone");
        assert_eq!(a(&["repo"]), "repo, no web");
        // A task saved with "Let tasks use the web" off: its steps cannot look anything up.
        assert_eq!(a(&[]), "no web");
        // Saved with it on, then switched off: its next step gets neither web tool.
        let off = super::access(&scope(&web), name, false);
        assert_eq!(off, "the web (switched off), gone");
    }

    #[test]
    fn a_narrow_page_drops_grid_columns() {
        assert_eq!(super::columns(1700., 260., 16., 3), 3);
        // The window at its smallest: 880 less the sidebar and the page's margins.
        assert_eq!(super::columns(552., 260., 16., 3), 2);
        assert_eq!(super::columns(500., 260., 16., 3), 1);
        assert_eq!(super::columns(0., 260., 16., 3), 1);
    }

    #[test]
    fn an_mcp_tool_step_names_its_server_not_the_web() {
        let (now, done) = super::describe("github__search_issues", &serde_json::json!({"q": "x"}));
        assert_eq!(now, "Asking github: search issues");
        assert_eq!(done, "Asked github: search issues");
    }

    use super::*;

    /// Pinned chats lead in pin order, archived ones leave the list (pinned or not), and a pin
    /// for a deleted chat is skipped.
    #[test]
    fn pinned_lead_and_archived_go_apart() {
        let c = |id: &str| larch_app::contract::ChatEntry {
            id: id.into(),
            title: id.into(),
            updated_at: 0,
            turns: 1,
        };
        let chats = [c("a"), c("b"), c("c"), c("d")];
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let (shown, arch) = arrange(&chats, &s(&["c", "gone", "d"]), &s(&["d", "b"]));
        let ids = |v: Vec<&larch_app::contract::ChatEntry>| {
            v.into_iter().map(|c| c.id.clone()).collect::<Vec<_>>()
        };
        assert_eq!(ids(shown), ["c", "a"]);
        assert_eq!(ids(arch), ["b", "d"]);
    }

    /// Each outline entry finds its own heading, a repeated title included, and skips the
    /// Sources heading that is no section.
    #[test]
    fn outline_headings_map_to_blocks() {
        let text = "# A\n\npara\n\n## B\n\n```\n# not\n```\n\n## B\n\n## Sources\n";
        let a = parse_answer(text);
        assert_eq!(
            heading_blocks(text, &a.sections),
            [Some(0), Some(2), Some(4)]
        );
    }

    #[test]
    fn a_chat_follows_its_reply_only_from_the_end() {
        assert!(at_end(0., 0.), "a thread shorter than the view");
        assert!(at_end(-500., 500.));
        assert!(at_end(-499.5, 500.), "rounding");
        assert!(!at_end(-400., 500.), "scrolled back");
        assert!(!at_end(0., 500.), "at the top");
    }

    /// Reading back through a chat, paused or not, keeps the banner; only a run followed at the
    /// end shows the full tree.
    #[test]
    fn the_pinned_tree_stays_a_banner_while_reading_back() {
        assert!(
            !crest_pinned(true, -400., 500.),
            "scrolled back during a run"
        );
        assert!(
            !crest_pinned(false, -500., 500.),
            "at the end, nothing running"
        );
        assert!(crest_pinned(true, -500., 500.), "following a run");
    }

    fn opts<'a>(port: &'a str, mcp_port: &'a str) -> SnippetOptions<'a> {
        SnippetOptions {
            port,
            mcp_port,
            powershell: false,
            ..Default::default()
        }
    }

    #[test]
    fn a_new_engine_drops_the_old_ledger_and_its_late_undo() {
        let change = |rev, cause: &str| larch_app::contract::ConfigChange {
            engine: 1,
            rev,
            knob: "max_batch_seqs".into(),
            old: 16.,
            new: 20.,
            cause: cause.into(),
            at: 0,
        };
        let mut l = Ledger::default();
        l.changes.insert(0, change(3, "human"));
        assert_eq!(l.last("max_batch_seqs").1, Some(3));
        let old = l.engine;
        assert!(l.undone(old, 3));
        assert_eq!(l.last("max_batch_seqs").1, None);
        l.new_engine();
        assert!(l.last("max_batch_seqs").0.is_none());
        // The new engine numbers from the start again: its rev 3 is undoable, and an answer
        // from the old engine does not mark it.
        l.changes.insert(0, change(3, "gait"));
        assert!(!l.undone(old, 3));
        assert_eq!(l.last("max_batch_seqs").1, Some(3));
        l.changes.insert(0, change(4, "inverse"));
        assert_eq!(l.last("max_batch_seqs").1, None);
    }

    #[test]
    fn client_examples_use_the_right_base_paths_names_and_separate_mcp_ports() {
        let s = snippets(&SnippetOptions {
            port: "8123",
            mcp_port: "8124",
            model: "/my models/local.gguf",
            folder: "/documents",
            id: "local",
            context: Some(262_144),
            powershell: false,
        })
        .unwrap();
        assert_eq!(s.base, "http://127.0.0.1:8123");
        assert!(s.python.contains("base_url=\"http://127.0.0.1:8123/v1\""));
        assert!(s.anthropic.contains("base_url=\"http://127.0.0.1:8123\""));
        assert_eq!(s.claude, "larch launch claude --port 8123");
        assert!(
            s.start
                .contains("--name 'local' --set max_context=262144 --fit-context")
        );
        assert!(!s.start.contains("--seats"));
        assert!(s.mcp_http.ends_with("--http 8124"));
        let mcp: Value = serde_json::from_str(&s.mcp).unwrap();
        assert_eq!(
            mcp["mcpServers"]["larch"]["args"],
            serde_json::json!([
                "mcp",
                "-m",
                "/my models/local.gguf",
                "--allow",
                "/documents"
            ])
        );
        assert!(!s.mcp.contains("--write"));
    }

    #[test]
    fn connect_leaves_small_app_presets_to_the_server_auto_plan() {
        for context in [None, Some(8_192), Some(16_384), Some(32_768)] {
            let s = snippets(&SnippetOptions {
                context,
                ..Default::default()
            })
            .unwrap();
            assert!(!s.start.contains("max_context"), "{context:?}");
            assert!(!s.start.contains("--seats"), "{context:?}");
            assert!(!s.start.contains("--fit-context"), "{context:?}");
        }
    }

    #[test]
    fn bad_ports_and_transport_collisions_cannot_produce_copyable_commands() {
        for p in ["0", "-1", "65536", "8080\n--host", "80.5", "abc", ""] {
            assert!(snippets(&opts(p, "8090")).is_err(), "{p:?}");
        }
        assert!(
            snippets(&opts("8090", "8090"))
                .unwrap_err()
                .contains("different ports")
        );
        assert_eq!(port("65535"), Ok(65535));
        assert_eq!(port("1"), Ok(1));
    }

    #[cfg(unix)]
    #[test]
    fn shell_snippets_keep_path_text_as_one_literal_argument() {
        let model = "/path with space/it's-$(printf EXECUTED)-`printf EXECUTED`.gguf";
        let s = snippets(&SnippetOptions {
            model,
            powershell: false,
            ..Default::default()
        })
        .unwrap();
        let out = std::process::Command::new("/bin/sh")
            .args([
                "-c",
                &format!("larch() {{ printf '%s\\n' \"$@\"; }}\n{}", s.start),
            ])
            .output()
            .unwrap();
        assert!(out.status.success());
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_eq!(stdout.split('\n').nth(2), Some(model));
        assert!(!stdout.contains("its-EXECUTED"));
        assert!(!s.curl.contains("\n+"));
        assert!(
            std::process::Command::new("/bin/sh")
                .args(["-n", "-c", &s.curl])
                .status()
                .unwrap()
                .success()
        );
    }

    #[test]
    fn task_prompts_preserve_the_folder_and_reject_empty_input() {
        assert!(
            prompt(Task::Research, " ", "")
                .unwrap_err()
                .contains("question")
        );
        assert!(
            prompt(Task::Docs, "What changed?", "")
                .unwrap_err()
                .contains("folder")
        );
        let p = prompt(Task::Docs, "Methods \"and\" limits", "/research/my papers").unwrap();
        assert!(p.contains(&js("/research/my papers")));
        assert!(p.contains(&js("Methods \"and\" limits")));
    }

    #[test]
    fn research_markdown_yields_source_quotes_sections_stop_reason_and_uncertainty() {
        let a = parse_answer(
            "# Question\n\n## Findings\n\nA claim [1, 2].\n\n## Sources\n\n[1] Paper, https://example.org/paper?a=1&b=2, \"Exact quote.\"\n[2] https://example.net/page, \"Another quote.\"\n\n## Could not verify\n\n- \"Missing claim\": no saved copy.\n\n_Stopped: the page budget was spent._",
        );
        assert_eq!(a.sources.len(), 2);
        assert_eq!(a.sources[0].quote, "Exact quote.");
        assert_eq!(a.sources[0].url, "https://example.org/paper?a=1&b=2");
        assert_eq!(a.sections[1].title, "Findings");
        assert!(a.warnings[0].contains("no saved copy"));
        assert_eq!(a.stopped, "the page budget was spent");
    }

    #[test]
    fn the_chat_leaves_out_a_sources_list_the_side_panel_shows() {
        let web = "It has 325 hp [1].\n\nSources:\n[1] Cayman, https://example.org/c\n[2] Guide, https://example.net/g\n\n_Could not verify \"x\": gone._";
        assert_eq!(
            without_sources(web),
            "It has 325 hp [1].\n\n_Could not verify \"x\": gone._"
        );
        // The note that a citation named no page is the panel's alone (a demo, 24 Nov).
        let dropped = "It has 325 hp [1].\n\nSources:\n[1] Cayman, https://example.org/c\n\n_1 citation named no page and was dropped._\n\n_Could not verify \"x\": gone._";
        assert_eq!(
            without_sources(dropped),
            "It has 325 hp [1].\n\n_Could not verify \"x\": gone._"
        );
        let last = "A [1].\n\nSources:\n[1] One, https://example.org/a\n\n_2 citations named no page and were dropped._";
        assert_eq!(without_sources(last), "A [1].");
        assert!(
            (parse_answer(dropped).warnings.iter())
                .any(|w| w == "1 citation named no page and was dropped.")
        );
        let report = "# Q\n\nA claim [1].\n\n## Sources\n\n[1] Paper, https://example.org/p, \"Quote.\"\n\n## Could not verify\n\n- \"y\": no copy.";
        assert_eq!(
            without_sources(report),
            "# Q\n\nA claim [1].\n\n## Could not verify\n\n- \"y\": no copy."
        );
        // Kept: a source the panel would not show, a reused number, a fenced example, prose.
        for t in [
            "A.\n\nSources:\n[1] Bad, https://u:p@example.org",
            "A.\n\nSources:\n[1] One, https://example.org/a\n[1] Two, https://example.org/b",
            "```\nSources:\n[1] One, https://example.org/a\n```",
            "Sources:\nthe two pages agree.",
            "No list here.",
            // [1] names a different page in each list, so the panel shows neither.
            "A [1].\n\nSources:\n[1] First, https://example.org/a\n\n## More\nB [1].\n\nSources:\n[1] Second, https://example.org/b",
        ] {
            assert_eq!(without_sources(t), t);
        }
    }

    /// Every note the citation checks write leaves the chat's reply and is listed by the panel;
    /// what the user must know about the answer itself stays.
    #[test]
    fn the_citation_checks_notes_are_the_panels_alone() {
        let answer = "The city spent 2.2 million [1].";
        for note in [
            "2.2 is not in the pages it cites.",
            "2.2, 3.1 and 6000 are not in the pages it cites.",
            "215 is not in the page it cites [1].",
            "\"lisbon\" is not on the page it cites [1, 2].",
            "A quote could not be found on page [1].",
            "2 citations named no page and were dropped.",
            "1 citation named no fact and was dropped.",
        ] {
            let text = format!("{answer}\n\n_{note}_");
            assert_eq!(without_checks(&text), answer);
            assert_eq!(parse_answer(&text).warnings, [note]);
        }
        // A chat saved before the numbers shared one line, with another note after them.
        let cut = "_The answer stops at the limit of 1024 tokens._";
        let old = format!(
            "{answer}\n\nSources:\n[1] City, https://example.org/c\n\n_2.2 is not in the pages it cites._\n\n_6000 is not in the pages it cites._\n\n{cut}"
        );
        assert_eq!(
            without_checks(&old),
            format!("{answer}\n\nSources:\n[1] City, https://example.org/c\n\n{cut}")
        );
        assert_eq!(without_sources(&old), format!("{answer}\n\n{cut}"));
        for t in [
            "```\n\n_2.2 is not in the pages it cites._\n```",
            "It says\n_2.2 is not in the pages it cites._ in the report.",
            cut,
        ] {
            assert_eq!(without_checks(t), t);
        }
    }

    /// A fact saved just now leads the panel's list, however many are kept.
    #[test]
    fn the_side_panel_lists_the_newest_facts_first() {
        let facts: Vec<Fact> = (0..60)
            .map(|n| Fact {
                slug: format!("fact-{n}"),
                text: format!("Fact {n}."),
                source: String::new(),
                updated_at: 0,
            })
            .collect();
        let slugs = |f: &[&Fact]| f.iter().map(|f| f.slug.clone()).collect::<Vec<_>>();
        let (shown, more) = panel_facts(&facts[..4]);
        assert_eq!(slugs(&shown), ["fact-3", "fact-2", "fact-1", "fact-0"]);
        assert_eq!(more, 0);
        let (shown, more) = panel_facts(&facts);
        assert_eq!(
            (shown[0].slug.as_str(), shown.len(), more),
            ("fact-59", 50, 10)
        );
    }

    #[test]
    fn code_fences_and_unsafe_urls_do_not_become_evidence() {
        let t = "~~~md\n## Sources\n[1] Example, https://example.org, \"Not evidence.\"\n~~~\n\nSources:\n[1] Credentials, https://user:password@example.org, \"No.\"\n[2] Real, https://example.org, \"Quoted.\"";
        assert_eq!(parse_answer(t).sources.len(), 1);
        for u in [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,test",
            "https://u:p@example.org",
        ] {
            assert_eq!(web_url(u), None);
        }
        assert_eq!(
            web_url("https://example.org/a").as_deref(),
            Some("https://example.org/a")
        );
    }

    #[test]
    fn paper_renderers_retain_individual_errors_partial_reads_and_unchecked_numbers() {
        let a = parse_answer(
            "## [1] first.pdf (key parts read)\nSummary.\nCheck these numbers, not found in the paper's text: 42\n\n## [2] second.pdf\nNot read: unreadable PDF\n",
        );
        assert_eq!(a.papers.len(), 2);
        assert!(a.papers[0].cut);
        assert_eq!(a.papers[0].file, "first.pdf");
        assert!(a.sections[a.papers[1].section].text.contains("Not read:"));
        assert_eq!(a.warnings.len(), 2);
    }

    #[test]
    fn document_citations_and_conflicts_survive_presentation_parsing() {
        let a = parse_answer(
            "See (notes.md:12) and /project/draft.txt:8.\n_Conflict: \"A\" [notes.md:12] against \"B\" [draft.txt:8]._",
        );
        assert!(a.docs.contains(&("notes.md".into(), 12)));
        assert!(a.docs.contains(&("/project/draft.txt".into(), 8)));
        assert_eq!(a.warnings.len(), 1);
    }

    #[test]
    fn overload_auth_and_loading_errors_have_specific_recovery_language() {
        assert!(http_message(401).contains("key"));
        assert!(http_message(429).contains("retry"));
        assert!(http_message(503).contains("loading"));
        assert!(http_message(400).contains("400"));
    }

    /// "+ Attach" attaches a PDF, Markdown or text file to the chat like any other file, for
    /// Folio to read; only images go to the message.
    /// Papers picked while the chat answers, or that the app refused for it, wait for the next
    /// message; another refusal is the user's to read (#591 review).
    #[test]
    fn papers_picked_while_the_chat_answers_wait_for_its_next_message() {
        assert!(!attach_waits(false, None));
        assert!(attach_waits(true, None));
        assert!(attach_waits(false, Some(larch_app::BUSY)));
        assert!(!attach_waits(
            false,
            Some("cannot attach /d/a.pdf: not found")
        ));
    }

    #[test]
    fn attached_papers_go_to_the_chat_and_images_to_the_message() {
        let picked = [
            "/d/paper.PDF",
            "/d/notes.md",
            "/d/a.txt",
            r"C:\Users\Local User\Documents\one.pdf",
            "/d/repo",
            "/d/shot.png",
        ];
        let (pictures, attached) = attach_split(picked.iter().map(PathBuf::from).collect());
        assert_eq!(pictures, [PathBuf::from("/d/shot.png")]);
        assert_eq!(attached, picked[..5]);
    }

    /// A paper request an older version saved shows as the question it asked, Windows paths and
    /// quotes kept.
    #[test]
    fn a_saved_paper_request_shows_as_its_question() {
        let paths: Vec<String> = vec![
            r"C:\Users\Local User\Documents\one.pdf".into(),
            r"C:\Users\Local User\Documents\two.pdf".into(),
        ];
        let req = format!(
            "Use read_papers with files {} and focus {}. Keep each paper separate and show any reading limits or errors.",
            serde_json::to_string(&paths).unwrap(),
            js("Compare \"methods\" and limitations")
        );
        assert_eq!(
            paper_message(&req),
            Some(("Compare \"methods\" and limitations".into(), paths))
        );
        assert_eq!(paper_message("ordinary chat"), None);
        assert_eq!(
            paper_message(r#"Use read_papers with files ["a.pdf"] and focus "bad\uQQQQ"."#),
            None
        );
    }

    #[test]
    fn research_requests_are_recognized_without_changing_ordinary_chat() {
        assert_eq!(
            research_mode("Can you research the history of this method?"),
            Some(Task::Research)
        );
        assert_eq!(
            research_mode("Please do deep research on this topic"),
            Some(Task::Research)
        );
        assert_eq!(
            research_mode("Look up the latest release notes"),
            Some(Task::Web)
        );
        assert_eq!(research_mode("What does the word research mean?"), None);
    }

    /// The Code chip on a folder is a change only with code mode on; off, it is an ordinary turn.
    #[test]
    fn the_code_chip_is_a_change_only_with_code_mode_on() {
        assert_eq!(send_intent(Some("Code"), true, true), Some(Intent::Change));
        assert_eq!(send_intent(Some("Code"), true, false), None);
        assert_eq!(send_intent(Some("Code"), false, false), Some(Intent::Code));
        assert_eq!(send_intent(Some("Write"), true, true), Some(Intent::Chat));
        assert_eq!(send_intent(None, true, true), None);
    }

    /// With files attached, a message's words never send it to research or the web; the chips
    /// still do (#591 review).
    #[test]
    fn a_chat_with_files_attached_is_not_routed_to_research_or_the_web() {
        let route = |chip, typed, files| send_task(chip, typed, false, files);
        let paper = "Investigate the methods in this paper";
        assert_eq!(route(None, paper, false), Some(Task::Research));
        assert_eq!(route(None, paper, true), None);
        assert_eq!(route(None, "Look up the lease's end date", true), None);
        assert_eq!(route(Some("Research"), paper, true), Some(Task::Research));
        assert_eq!(
            send_task(Some("Research"), paper, true, true),
            Some(Task::Docs)
        );
        assert_eq!(route(Some("Write"), paper, false), None);
        assert_eq!(route(None, "", false), None);
    }

    #[test]
    fn windows_connection_examples_use_powershell_quoting_and_environment_variables() {
        let model = r"C:\Users\Local User\Models\author's model.gguf";
        let s = snippets(&SnippetOptions {
            model,
            powershell: true,
            ..Default::default()
        })
        .unwrap();
        assert!(s.start.contains("author''s model.gguf"));
        assert!(s.powershell.contains("Invoke-RestMethod"));
        assert!(
            s.powershell
                .contains("'http://127.0.0.1:8080/v1/chat/completions'")
        );
        assert_eq!(s.claude, "larch launch claude --port 8080");
        assert!(!s.start.contains("--seats"));
        assert!(!s.start.contains("max_context"));
        assert!(s.mcp_http.contains("author''s model.gguf"));
    }

    #[test]
    fn reused_citation_numbers_cannot_silently_link_to_a_different_source() {
        let a = parse_answer(
            "## Sources\n[1] One, https://example.org/a, \"A\"\n[1] Two, https://example.org/b, \"B\"\n[2] Three, https://example.org/c, \"C\"",
        );
        assert_eq!(a.sources.len(), 1);
        assert_eq!(a.sources[0].n, 2);
        assert!(a.warnings[0].contains("reused"));
    }

    #[test]
    fn a_receipt_line_shows_the_fact_without_its_said_and_says_why_an_undo_failed() {
        assert_eq!(
            fact_sentence("The user likes tea.\nSaid: \"I like tea a lot.\""),
            "The user likes tea."
        );
        assert_eq!(fact_sentence("The user likes tea."), "The user likes tea.");
        assert_eq!(undo_outcome(None), ("Undone".into(), false));
        assert_eq!(
            undo_outcome(Some(
                "the fact [tea] has changed since it was saved, so it was not undone"
            )),
            ("Not undone: it changed since it was saved".into(), false)
        );
        assert_eq!(
            undo_outcome(Some("memory: Resource temporarily unavailable")),
            (
                "Not undone: memory: Resource temporarily unavailable".into(),
                true
            )
        );
    }

    #[test]
    fn reasoning_hides_only_the_calls_it_ends_with() {
        let call = "<tool_call>\n<function=web_answer>\n<parameter=question>\nUS economy now\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            reasoning_words(&format!("I should look.\n{call}\n")),
            "I should look."
        );
        assert_eq!(reasoning_words(call), "");
        // A considered call the reasoning goes on past stays, as does one cut off mid-way.
        let on = format!("Maybe:\n{call}\nNo, I know this.");
        assert_eq!(reasoning_words(&on), on);
        let cut = "Look:\n<tool_call>\n<function=web_answer>";
        assert_eq!(reasoning_words(cut), cut);
    }

    #[test]
    fn a_saved_reply_drops_a_trailing_call_but_keeps_one_named_in_prose() {
        assert_eq!(
            reply_words("Let me look.\n<tool_call>\n{\"name\": \"read_file\"}"),
            "Let me look."
        );
        assert_eq!(reply_words("<tool_call>"), "");
        // Qwen 3.5's XML body, inside the marker or bare as Qwen3-Coder writes it at times.
        let xml = "<function=web_answer>\n<parameter=question>\n2015 Cayman S price\n</parameter>\n</function>";
        assert_eq!(
            reply_words(&format!("Sure.\n<tool_call>\n{xml}\n</tool_call>")),
            "Sure."
        );
        assert_eq!(reply_words(&format!("<tool_call>\n{xml}")), "");
        assert_eq!(reply_words(&format!("Sure.\n{xml}")), "Sure.");
        let prose = "Wrap a call in <tool_call> tags.";
        assert_eq!(reply_words(prose), prose);
        let example = "Here is the syntax:\n```xml\n<tool_call>\n{\"name\": \"read_file\"}\n</tool_call>\n```\nThis is only an example.";
        assert_eq!(reply_words(example), example);
        // A bare XML body in a `~~~` block, or in a four-backtick block that holds a three-backtick
        // line, is an example too; a call after the block closes is dropped.
        let tilde =
            "Example:\n~~~xml\n<function=demo>\n<parameter=x>1</parameter>\n</function>\n~~~\nEnd.";
        assert_eq!(reply_words(tilde), tilde);
        let four = "Example:\n````md\n```\n<function=demo>\n</function>\n```\n````\nEnd.";
        assert_eq!(reply_words(four), four);
        assert_eq!(
            reply_words(&format!("Example:\n~~~\nx\n~~~\nNow.\n{xml}")),
            "Example:\n~~~\nx\n~~~\nNow."
        );
        assert_eq!(saved_step("one\n"), "one");
        assert_eq!(saved_step("- item\n- two\n"), "2 lines");
        assert!(
            stop_line("the context filled twice with nothing new in between; ended with the model's answer")
                .contains("ran out of room")
        );
        assert_eq!(
            stop_line("the user stopped the run"),
            "Stopped: the user stopped the run"
        );
    }

    #[test]
    fn steps_and_results_read_as_what_they_did() {
        let a = serde_json::json!({"path": "/home/me/src/calc.py", "start_line": 3, "end_line": 9});
        // A full path names the user's folders: the step shows the file's name alone, and a
        // relative one as it is.
        assert_eq!(
            describe("read_file", &a),
            ("Reading calc.py".into(), "Read calc.py, lines 3–9".into())
        );
        let relative = serde_json::json!({"path": "src/calc.py"});
        assert_eq!(describe("edit", &relative).1, "Edited src/calc.py");
        assert_eq!(
            describe(
                "fetch_url",
                &serde_json::json!({"url": "https://www.example.org/a"})
            )
            .0,
            "Opening example.org"
        );
        let papers = serde_json::json!({"papers": ["2401.04088", "a.pdf", "b.pdf"]});
        assert_eq!(describe("read_papers", &papers).0, "Reading 3 papers");
        assert_eq!(describe("my_tool", &Value::Null).1, "Ran my tool");
        // A file tool whose name says search is not the web.
        assert_eq!(
            describe("search_files", &serde_json::json!({"query": "fn main"})).1,
            "Searched files for “fn main”"
        );
        assert_eq!(
            describe("find_files", &serde_json::json!({"pattern": "*.rs"})).0,
            "Looking for *.rs"
        );
        assert_eq!(tidy_sum("list_dir", "1 lines"), "1 item");
        assert_eq!(tidy_sum("remember", "user-s-dog-is-named-biscuit"), "");
        assert_eq!(tidy_sum("write_file", "wrote 120 bytes to /a"), "120 bytes");
        assert_eq!(
            tidy_sum("run_tests", "4 passed, 1 failed"),
            "1 failed, 4 passed"
        );
        assert_eq!(tidy_sum("run_tests", "4 passed, 0 failed"), "all 4 passed");
        assert_eq!(tidy_sum("search", "src/a.rs:1: x (12 lines)"), "12 matches");
        assert_eq!(tidy_sum("bash", "ok (3 lines)"), "ok");
    }

    #[test]
    fn markdown_blocks_and_spans() {
        let b = md_blocks(
            "# Title\n\nOne\ntwo\n\n- a\n- b\n  more\n\n```rust\nfn x() {}\n```\n1. first",
        );
        assert_eq!(b[0], Block::Heading(1, "Title".into()));
        assert_eq!(b[1], Block::Para(vec!["One".into(), "two".into()]));
        let li = |depth, mark: Option<&str>, text: &str| Li {
            depth,
            mark: mark.map(Into::into),
            text: text.into(),
        };
        assert_eq!(
            b[2],
            Block::List(vec![li(0, None, "a"), li(0, None, "b more")])
        );
        assert_eq!(
            b[3],
            Block::Code {
                lang: "rust".into(),
                body: "fn x() {}".into()
            }
        );
        assert_eq!(b[4], Block::List(vec![li(0, Some("1."), "first")]));
        assert_eq!(
            md_blocks("text\n##### Five\n###### Six ##\n## Learn C#"),
            [
                Block::Para(vec!["text".into()]),
                Block::Heading(5, "Five".into()),
                Block::Heading(6, "Six".into()),
                Block::Heading(2, "Learn C#".into()),
            ]
        );
        let split = md_blocks("3. three\n4. four");
        assert_eq!(
            split[0],
            Block::List(vec![li(0, Some("3."), "three"), li(0, Some("4."), "four")])
        );
        assert_eq!(
            spans("a **b** `c` _d_ [e](http://x) ~~f~~"),
            vec![
                ("a ".into(), Span::Plain),
                ("b".into(), Span::Bold),
                (" ".into(), Span::Plain),
                ("c".into(), Span::Code),
                (" ".into(), Span::Plain),
                ("d".into(), Span::Italic),
                (" ".into(), Span::Plain),
                ("e".into(), Span::Link("http://x/".into())),
                (" ".into(), Span::Plain),
                ("f".into(), Span::Strike),
            ]
        );
    }

    /// A mark with a space just inside it is a sign, not emphasis, as CommonMark has it: sums,
    /// globs and SQL keep their stars.
    #[test]
    fn spaced_asterisks_are_not_emphasis() {
        for s in [
            "Area = 5 * 3 * 2 = 30",
            "2 * 3 = 6 and 4 * 5 = 20",
            "x ** 2 + y ** 2",
            "Delete *.log and *.tmp files",
            "SELECT * FROM a; then SELECT * FROM b",
            "a _ b _ c",
            "still **being written",
            "still *being written",
            "**kwargs and **",
            "include src/**/*.ts and exclude src/**/*.test.ts",
            "a/**/b and c/**/d",
            "COUNT(*) not SUM(*)",
            "f(**kwargs) or g(**opts)",
        ] {
            assert_eq!(spans(s), [(s.into(), Span::Plain)]);
        }
        let one = |s: &str| spans(s).into_iter().find(|(_, k)| *k != Span::Plain);
        for (s, want, kind) in [
            ("**bold**", "bold", Span::Bold),
            ("**b**", "b", Span::Bold),
            ("so *it* is", "it", Span::Italic),
            ("_it_", "it", Span::Italic),
            ("(_k_)", "k", Span::Italic),
            ("*i j*", "i j", Span::Italic),
            ("**a * b**", "a * b", Span::Bold),
            ("**5*3 = 15**", "5*3 = 15", Span::Bold),
            ("**x ** 2**", "x ** 2", Span::Bold),
            ("*a * b*", "a * b", Span::Italic),
            ("**Total: ** 5", "Total: ", Span::Bold),
            ("COUNT(*) is **not** SUM", "not", Span::Bold),
            ("**/usr/bin**", "/usr/bin", Span::Bold),
            ("the **/etc/** folder", "/etc/", Span::Bold),
            ("**/api/v1/** is the root", "/api/v1/", Span::Bold),
        ] {
            assert_eq!(one(s), Some((want.into(), kind)), "{s}");
        }
    }

    /// Lists nest by indent and count up from the number they start at, as CommonMark does:
    /// `1. 1. 1.` reads 1, 2, 3, and a list split by a code block goes on at 3, not 1 again.
    #[test]
    fn lists_nest_and_count_from_their_start() {
        let b = md_blocks("1. one\n   - sub\n     - subsub\n   - sub2\n1. two\n\n1. three");
        let shape: Vec<(usize, Option<String>, String)> = match &b[..] {
            [Block::List(items)] => (items.iter())
                .map(|l| (l.depth, l.mark.clone(), l.text.clone()))
                .collect(),
            other => panic!("{other:?}"),
        };
        assert_eq!(
            shape,
            [
                (0, Some("1.".into()), "one".into()),
                (1, None, "sub".into()),
                (2, None, "subsub".into()),
                (1, None, "sub2".into()),
                (0, Some("2.".into()), "two".into()),
                (0, Some("3.".into()), "three".into()),
            ]
        );
    }

    #[test]
    fn tables_quotes_rules_and_display_math() {
        let b = md_blocks(
            "Intro\n| Name | Size |\n|:-----|-----:|\n| `a|b` | 2 |\n| c | 3 |\n\n> quoted\n> more\n\n---\n$$\n\\frac{a}{b}\n$$\n\\[ x^2 \\]\n```math\ny\n```\nAfter",
        );
        assert_eq!(b[0], Block::Para(vec!["Intro".into()]));
        assert_eq!(
            b[1],
            Block::Table {
                head: vec!["Name".into(), "Size".into()],
                align: vec![Align::Left, Align::Right],
                rows: vec![
                    vec!["`a|b`".into(), "2".into()],
                    vec!["c".into(), "3".into()]
                ],
            }
        );
        assert_eq!(b[2], Block::Quote(vec!["quoted".into(), "more".into()]));
        assert_eq!(b[3], Block::Rule);
        assert_eq!(b[4], Block::Math("\\frac{a}{b}".into()));
        assert_eq!(b[5], Block::Math("x^2".into()));
        assert_eq!(b[6], Block::Math("y".into()));
        assert_eq!(b[7], Block::Para(vec!["After".into()]));
        // Still streaming, or a stray `$$`: the source as text, not the rest of the reply as a
        // formula.
        assert_eq!(
            md_blocks("Then\n$$\n\\sum_{i=1}"),
            [
                Block::Para(vec!["Then".into()]),
                Block::Para(vec!["$$".into(), "\\sum_{i=1}".into()])
            ]
        );
        let stray = md_blocks("Before\n$$ is the shell PID.\n\n## Heading\n- item");
        assert_eq!(stray[2], Block::Heading(2, "Heading".into()));
        assert!(matches!(stray[3], Block::List(_)));
        assert!(matches!(&md_blocks("```math\nx^2")[0], Block::Code { .. }));
        // Text after the close on the same line is kept.
        assert_eq!(
            md_blocks("$$\nx^2\n$$ where x is real\nNext"),
            [
                Block::Math("x^2".into()),
                Block::Para(vec!["where x is real".into()]),
                Block::Para(vec!["Next".into()])
            ]
        );
    }

    /// A reply stuck on `\[` is parsed once per frame: 40,000 formulas that never close each
    /// looked through all the lines after them, minutes of work. The bound is far above the second
    /// or so one pass takes, and far below that.
    #[test]
    fn formulas_that_never_close_are_looked_for_once() {
        let start = std::time::Instant::now();
        for open in [r"\[ x", "- a\n\\[ x", "$$ x\n"] {
            assert!(md_blocks(&format!("{open}\n").repeat(40_000)).len() >= 40_000);
        }
        assert!(start.elapsed().as_secs() < 60, "{:?}", start.elapsed());
        // One that closes after others that do too is still a formula.
        let b = md_blocks("\\[\na\n\\]\n$$\nb\n$$\n\\[ c\n\n$$ d $$\n\\[ e \\]\n\\[ f");
        let math = |s: &str| Block::Math(s.into());
        assert_eq!(
            b,
            [
                math("a"),
                math("b"),
                math("c\n\n$$ d $$\n\\[ e"),
                Block::Para(vec!["\\[ f".into()])
            ]
        );
    }

    /// A table right under a list step is a table, and the list goes on after it.
    #[test]
    fn a_table_under_a_list_step_is_a_table() {
        let b = md_blocks("1. Compare:\n   | a | b |\n   |---|---|\n   | 1 | 2 |\n2. Pick one");
        let [
            Block::List(first),
            Block::Table { head, rows, .. },
            Block::List(next),
        ] = &b[..]
        else {
            panic!("{b:?}")
        };
        assert_eq!(first[0].text, "Compare:");
        assert_eq!((head.len(), rows.len()), (2, 1));
        assert_eq!(next[0].mark.as_deref(), Some("2."));
        // A lone backtick in a row is a key, not the start of code.
        assert_eq!(cells("| Ctrl+` | Toggle |"), ["Ctrl+`", "Toggle"]);
        assert_eq!(cells("| `a|b` | ` | c |"), ["`a|b`", "`", "c"]);
        // `<br>` breaks a cell's line, bold text's too; in code it is the tag's name.
        assert_eq!(
            cells("| x <br> y<BR/>z<br /> | `<br>` | a<b> |"),
            ["x\ny\nz", "`<br>`", "a<b>"]
        );
        assert_eq!(spans("**a\nb**"), [("a\nb".into(), Span::Bold)]);
    }

    /// Only web addresses open on a click; brackets in an address stay in it.
    #[test]
    fn only_web_links_are_links() {
        let link = |s: &str| -> Vec<Span> {
            (spans(s).into_iter())
                .map(|(_, k)| k)
                .filter(|k| matches!(k, Span::Link(_)))
                .collect()
        };
        for bad in [
            "file:///C:/Windows/System32/calc.exe",
            "ms-settings:privacy",
            "smb://host/share",
            r"C:\Windows\System32\calc.exe",
            "https://user:pw@example.com/",
        ] {
            assert!(
                link(&format!("[Read the source]({bad})")).is_empty(),
                "{bad}"
            );
            assert_eq!(
                spans(&format!("[Read]({bad})")),
                [("Read".into(), Span::Plain)]
            );
        }
        assert_eq!(
            spans("[Rust](https://en.wikipedia.org/wiki/Rust_(programming_language)) is"),
            [
                (
                    "Rust".into(),
                    Span::Link("https://en.wikipedia.org/wiki/Rust_(programming_language)".into())
                ),
                (" is".into(), Span::Plain)
            ]
        );
    }

    /// A saved task request reads as the question typed, whatever it holds; other text is left.
    #[test]
    fn a_saved_task_request_is_its_question() {
        let q = "What changed in \"v2\"? Compare a\\b.";
        for task in [Task::Web, Task::Research, Task::Docs] {
            let sent = prompt(task, q, "/home/me/my \"notes\"").unwrap();
            assert_eq!(task_message(&sent).as_deref(), Some(q), "{sent}");
        }
        assert_eq!(task_message("Use web_answer with question, please"), None);
        assert_eq!(task_message("What is 2+2?"), None);
    }

    /// `$…$` is math, but prices are not: `$5 and $10`, `$20/$30`.
    #[test]
    fn inline_math_and_dollars() {
        let math = |s: &str| -> Vec<String> {
            (spans(s).into_iter())
                .filter(|(_, k)| matches!(k, Span::Math(_)))
                .map(|(t, _)| t)
                .collect()
        };
        assert_eq!(math("so $x^2$ grows, \\(\\alpha\\) too"), ["x²", "α"]);
        assert_eq!(math("then $$a_1$$ ends"), ["a₁"]);
        // Math padded with spaces, as Qwen 4 writes it.
        assert_eq!(
            math("of $ x^2 + 5 $ is: $ \\frac{d}{dx}(5) = 0 $ (a constant), so $ 2x + 3x^2 $."),
            [
                crate::math::unicode("x^2 + 5"),
                crate::math::unicode("\\frac{d}{dx}(5) = 0"),
                crate::math::unicode("2x + 3x^2"),
            ]
        );
        assert!(math("I paid $ 5 for that and $ 10 for this").is_empty());
        assert_eq!(math("let $ n $ be even, $ 2x $ too"), ["n", "2x"]);
        assert!(math("I paid $ 5 + tax, about $ 6").is_empty());
        assert!(math("a $ 5 < $ 10 deal").is_empty());
        assert!(math("costs $ 5 $ total").is_empty());
        assert!(math("it costs $5 and $10 later").is_empty());
        assert!(math("from $20/$30 a month").is_empty());
        assert!(math("pay \\$5 and \\$6").is_empty());
        assert_eq!(spans("pay \\$5 now"), [("pay $5 now".into(), Span::Plain)]);
        assert_eq!(math("`$x$` in code"), Vec::<String>::new());
        // The character after a closing `$` is not used up.
        assert_eq!(
            spans("$x$**b**"),
            [
                ("x".into(), Span::Math("x".into())),
                ("b".into(), Span::Bold)
            ]
        );
        // Long inline math stays as written.
        let long = format!("${}$", "x+".repeat(200) + "x");
        assert_eq!(spans(&long), [(long.clone(), Span::Plain)]);
    }

    /// Marks inside one another each count, whichever is outside.
    #[test]
    fn marks_nest() {
        use Span::*;
        let link = |u: &str| Link(u.into());
        let both = |a: Span, b: Span| Nested(vec![a, b]);
        let x = "https://x.org/";
        for (s, want) in [
            (
                "**[Docs](https://x.org)**",
                vec![("Docs", both(Bold, link(x)))],
            ),
            ("[**b**](https://x.org)", vec![("b", both(link(x), Bold))]),
            ("**`foo`**", vec![("foo", both(Bold, Code))]),
            ("***x***", vec![("x", both(Italic, Bold))]),
            ("**$x^2$**", vec![("x²", both(Bold, Math("x^2".into())))]),
            ("~~*a*~~", vec![("a", both(Strike, Italic))]),
            (
                "**a *b* c**",
                vec![("a ", Bold), ("b", both(Bold, Italic)), (" c", Bold)],
            ),
            ("*a **b***", vec![("a ", Italic), ("b", both(Italic, Bold))]),
            ("***a* b**", vec![("a", both(Bold, Italic)), (" b", Bold)]),
            // The space between two italic words serves both.
            (
                "*a* *b* _c_",
                vec![
                    ("a", Italic),
                    (" ", Plain),
                    ("b", Italic),
                    (" ", Plain),
                    ("c", Italic),
                ],
            ),
            ("[a](https://x.org \"title\")", vec![("a", link(x))]),
            ("[**a**](file:///x)", vec![("a", Bold)]),
            (
                "*[**`c`**](https://x.org)*",
                vec![("c", Nested(vec![Italic, link(x), Bold, Code]))],
            ),
        ] {
            let want: Vec<(String, Span)> =
                want.into_iter().map(|(t, k)| (t.to_owned(), k)).collect();
            assert_eq!(spans(s), want, "{s}");
        }
    }

    /// Marks that open thousands of times stay within a small stack (Windows' main thread has
    /// 1 MB).
    #[test]
    fn nested_marks_need_little_stack() {
        for s in [
            "**a *b ".repeat(5000),
            format!("{}x{}", "*".repeat(5000), "*".repeat(5000)),
            format!("{}x{}", "_*".repeat(5000), "*_".repeat(5000)),
            format!(
                "{}x{}",
                "~~**[_".repeat(5000),
                "_](https://x.org)**~~".repeat(5000)
            ),
        ] {
            let read = std::thread::Builder::new()
                .stack_size(256 << 10)
                .spawn(move || spans(&s).len())
                .expect("a thread")
                .join();
            assert!(read.expect("no overflow") > 0);
        }
    }

    /// Code between triple backticks on one line is a code span: it opens no block, so it and the
    /// text after it stay, here, in a saved reply and in the outline.
    #[test]
    fn triple_backticks_closed_on_their_line_open_no_block() {
        let text = "```{\"a\": 1}``` is the body.\n\nSecond.\n\n## Heading";
        assert_eq!(
            md_blocks(text),
            [
                Block::Para(vec!["```{\"a\": 1}``` is the body.".into()]),
                Block::Para(vec!["Second.".into()]),
                Block::Heading(2, "Heading".into())
            ]
        );
        assert_eq!(parse_answer(text).sections.len(), 1);
        assert_eq!(
            spans("```npm install``` installs it, ``a`b`` too"),
            [
                ("npm install".into(), Span::Code),
                (" installs it, ".into(), Span::Plain),
                ("a`b".into(), Span::Code),
                (" too".into(), Span::Plain)
            ]
        );
        // Runs of another length neither close it nor vanish.
        assert_eq!(
            spans("Use ````` here, or `` ``` `` there"),
            [
                ("Use ````` here, or ".into(), Span::Plain),
                ("```".into(), Span::Code),
                (" there".into(), Span::Plain)
            ]
        );
        assert_eq!(
            reply_words("```ls``` lists it.\n<tool_call>\n{\"name\": \"bash\"}"),
            "```ls``` lists it."
        );
        // The fence a reply is still writing, and one whose words hold no backtick, open a block.
        for open in ["```py", "~~~ `x`\ny", "````md\n```\nx"] {
            assert!(
                matches!(&md_blocks(open)[..], [Block::Code { .. }]),
                "{open}"
            );
        }
    }

    /// Code under a list step loses the step's indent, so a copy runs; its own indent stays.
    #[test]
    fn code_in_a_list_step_loses_the_steps_indent() {
        let b = md_blocks(
            "- a\n\n  ```py\n  def f():\n      return 1\n\n short\n  ```\n```\n  kept\n```",
        );
        let code = |b: &Block| match b {
            Block::Code { body, .. } => body.clone(),
            other => panic!("{other:?}"),
        };
        assert_eq!(code(&b[1]), "def f():\n    return 1\n\nshort");
        assert_eq!(code(&b[2]), "  kept");
        assert_eq!(code(&md_blocks("\t```\n\tx\n\t\ty")[0]), "x\n\ty");
        // Only the fence is indented: the code's own indent is all it has.
        let b = md_blocks("1. Run:\n    ```py\n\ndef f(x):\n    return x\n    ```");
        assert_eq!(code(&b[1]), "\ndef f(x):\n    return x");
        assert_eq!(code(&md_blocks("\u{3000}```\n\u{3001}x")[0]), "\u{3001}x");
    }

    /// Price levels are text, in a line and as a legend's lines; a formula beside them still
    /// shows.
    #[test]
    fn price_levels_are_not_maths() {
        for s in [
            "Price: $$–$$$ per person",
            "Price: $–$$ per person",
            "Luigi's ($$) and Mario's ($$)",
            "Luigi's ($) and Mario's ($$)",
            "Luigi's $$ and Mario's $$",
            "$$, Mario's $$",
            "Cheap $$ and pricey $$$",
            "$ = cheap, $$ = moderate, $$$ = expensive",
            "$$–$$$$ and $$$",
        ] {
            assert_eq!(spans(s), [(s.into(), Span::Plain)]);
        }
        let math = |s: &str| -> Vec<String> {
            (spans(s).into_iter())
                .filter(|(_, k)| matches!(k, Span::Math(_)))
                .map(|(t, _)| t)
                .collect()
        };
        assert_eq!(math("so $$x$$, $$ a - b $$"), ["x", "a − b"]);
        assert_eq!(math(r"is $$ \frac{a}{b} $$ here"), ["a/b"]);
        assert_eq!(math("at $$–$$$, with $x$ and $x$$y$"), ["x", "x", "y"]);
        assert_eq!(math("the $+$ sign"), [crate::math::unicode("+")]);
        let legend = "$$ = moderate\n$$$ = expensive\n\nTry Luigi's ($$).";
        let para = |l: &[&str]| Block::Para(l.iter().map(|l| (*l).into()).collect());
        assert_eq!(
            md_blocks(legend),
            [
                para(&["$$ = moderate", "$$$ = expensive"]),
                para(&["Try Luigi's ($$)."])
            ]
        );
        assert_eq!(
            md_blocks("$$ = moderate\n\nTry Luigi's $$ place"),
            [para(&["$$ = moderate"]), para(&["Try Luigi's $$ place"])]
        );
        assert_eq!(md_blocks("$$–$$"), [para(&["$$–$$"])]);
        for formula in [
            "a = 1 \\\\\nb = 2",
            "\\begin{aligned}\nx &= 1 \\\\\n\ny &= 2\n\\end{aligned}",
            "a - b\n- c",
            "area",
        ] {
            assert_eq!(
                md_blocks(&format!("$$ {formula}\n$$")),
                [Block::Math(formula.into())]
            );
        }
        for places in [
            "- Luigi's\n  $$ · Italian\n- Mario's\n  $$ · Italian",
            "**Luigi's**\n$$\n\n**Mario's**\n$$",
        ] {
            let blocks = md_blocks(places);
            assert!(
                !blocks.iter().any(|b| matches!(b, Block::Math(_))),
                "{blocks:?}"
            );
        }
    }

    #[test]
    fn numbers_read_as_the_design_writes_them() {
        assert_eq!(gb(14_066_017_894), "13.1 GB");
        assert_eq!(fmt_k(2_100_000), "2.1M");
        assert_eq!(fmt_k(640_400), "640k");
        assert_eq!(
            (fmt_k(999_499), fmt_k(999_500)),
            ("999k".into(), "1.0M".into())
        );
        assert_eq!(fmt_v(0.85), "0.85");
        assert_eq!(fmt_v(1024.), "1024");
        assert_eq!(ago(0, 7_300_000), "2 h ago");
        assert_eq!(params("Qwen3-30B-A3B-Instruct"), Some(30.));
        assert_eq!(params("Llama-3.2-3B"), Some(3.));
        assert_eq!(params("bert-base"), None);
        assert_eq!(base_name(r"C:\m\a.gguf"), "a.gguf");
        assert_eq!(greeting(19), "Good evening");
    }

    /// The documents of the cite tests: one page of text each, in the order given.
    fn docs(texts: &[&[&str]]) -> Vec<larch_agent::folio::Doc> {
        use larch_agent::folio::{Rep, source};
        (texts.iter().enumerate())
            .map(|(i, pages)| {
                let text = pages.join("\u{c}");
                source::doc(i, &format!("/d/{i}.pdf"), "", Rep::Pdf, text)
            })
            .collect()
    }

    /// The chip follows the agent's reports: each state's words, the slower line only while the
    /// documents make room, and a follow-up's speed leaves the chip as it was.
    #[test]
    fn the_chip_follows_the_agents_reports() {
        use larch_agent::folio::Documents as D;
        use larch_app::contract::ChatEvent;
        let mut docs = super::Docs::default();
        let mut chip = |d: D| {
            let ChatEvent::Documents { state, text } = ChatEvent::from(d) else {
                unreachable!()
            };
            docs.apply(&state, &text);
            (
                docs.chip.clone().unwrap_or_default(),
                docs.slower,
                docs.first_word.clone(),
            )
        };
        let mut said = |d: D| {
            let (c, s, _) = chip(d);
            (c, s.is_some())
        };
        assert_eq!(
            said(D::MakingRoom { secs: 12 }),
            (
                "Document · Making room for the document (about 12 s)".into(),
                false
            )
        );
        assert_eq!(
            said(D::reading(1, 3, 120)),
            ("Document · Reading p. 40 of 120".into(), false)
        );
        assert_eq!(
            said(D::reading(1, 3, 0)),
            ("Document · Reading 33%".into(), false)
        );
        assert_eq!(
            said(D::reading(3, 3, 120)),
            ("Document · Ready".into(), false)
        );
        assert_eq!(said(D::ready(2)), ("Document · Ready".into(), true));
        assert_eq!(
            said(D::FitsUpTo { pages: 80 }),
            (
                "Document · Fits up to 80 pages on this computer".into(),
                false
            )
        );
        let answered = D::Answered {
            ttft_ms: 1200.,
            cached_tokens: 9,
        };
        let (c, _, first) = chip(answered);
        assert_eq!(
            (c.as_str(), first.as_deref()),
            (
                "Document · Fits up to 80 pages on this computer",
                Some("First word in 1.2 s")
            )
        );
        // A turn that ends keeps a finished chip and drops one still reading (#590 F13).
        chip(D::ready(0));
        docs.ended();
        assert_eq!(docs.chip.as_deref(), Some("Document · Ready"));
        let ChatEvent::Documents { state, text } = ChatEvent::from(D::reading(1, 3, 120)) else {
            unreachable!()
        };
        docs.apply(&state, &text);
        docs.ended();
        assert_eq!((docs.chip.as_deref(), docs.slower), (None, None));
        // The app let the pin go: the chip and the slower line go with it, the speed stays.
        let ChatEvent::Documents { state, text } = ChatEvent::from(D::ready(2)) else {
            unreachable!()
        };
        docs.apply(&state, &text);
        assert_eq!(docs.slower, Some(SLOWER));
        docs.apply(&DocState::Released, "Released");
        assert_eq!(
            (docs.chip.as_deref(), docs.slower, docs.busy),
            (None, None, false)
        );
        assert_eq!(docs.first_word.as_deref(), Some("First word in 1.2 s"));
    }

    /// `"quote" [p. 3]` and `"quote" [B, p. 12]` map to their page and the quote's bytes in it.
    #[test]
    fn a_cite_opens_its_page_with_the_quote_marked() {
        let one = docs(&[&[
            "Intro.",
            "Costs.",
            "Net income fell sharply in the quarter.",
        ]]);
        let got = cite_links(
            r#"It "fell sharply in the quarter" [p. 3]. Again "fell sharply in the quarter" [p. 3]."#,
            &one,
        );
        assert_eq!(got.len(), 1, "each cite once");
        let c = &got[0];
        assert_eq!(
            (c.label.as_str(), c.title.as_str(), c.missing, c.checked),
            ("p. 3: quote checked", "0.pdf, p. 3", false, true)
        );
        assert_eq!(
            &c.page[c.hit.clone().unwrap()],
            "fell sharply in the quarter"
        );

        let two = docs(&[&["A one."], &["B one.", "B two has the longer rate text."]]);
        let got = cite_links(r#""the longer rate text" [B, p. 2]"#, &two);
        let c = &got[0];
        assert_eq!(
            (c.label.as_str(), c.title.as_str()),
            ("B, p. 2: quote checked", "1.pdf, p. 2")
        );
        assert_eq!(&c.page[c.hit.clone().unwrap()], "the longer rate text");
    }

    /// A cite with no quote opens its page with nothing marked, once; the page a quote's cite
    /// names gets no second button.
    #[test]
    fn a_cite_without_a_quote_opens_its_page() {
        let two = docs(&[&["A one."], &["B one.", "B two has the rate."]]);
        let got = cite_links(
            "The rate is up [B, p. 2]. It is [B, p. 2] and [A, p. 1].",
            &two,
        );
        let shown: Vec<_> = (got.iter())
            .map(|c| (c.label.as_str(), c.title.as_str(), c.hit.is_none()))
            .collect();
        assert_eq!(
            shown,
            [
                ("B, p. 2", "1.pdf, p. 2", true),
                ("A, p. 1", "0.pdf, p. 1", true)
            ]
        );
        assert_eq!(got[0].page.trim(), "B two has the rate.");
        let d = docs(&[&["First page.", "Second page has words in it."]]);
        assert_eq!(cite_links(r#""page has words in it" [p. 1]"#, &d).len(), 1);
    }

    /// A quote that is not on its page opens where it is, or is marked when it is nowhere.
    #[test]
    fn a_cite_that_misses_is_marked_or_opens_where_the_quote_is() {
        let d = docs(&[&["First page.", "Second page has words in it."]]);
        let c = &cite_links(r#""page has words in it" [p. 1]"#, &d)[0];
        assert_eq!(
            (c.label.as_str(), c.title.as_str(), c.missing, c.checked),
            ("p. 1: quote on p. 2", "0.pdf, p. 2", false, false)
        );
        assert_eq!(&c.page[c.hit.clone().unwrap()], "page has words in it");
        let c = &cite_links(r#""no such thing" [p. 1]"#, &d)[0];
        assert_eq!(
            (
                c.label.as_str(),
                c.title.as_str(),
                c.missing,
                c.hit.is_none()
            ),
            ("p. 1: quote not found", "0.pdf, p. 1", true, true)
        );
        assert!(!c.checked);
    }

    #[test]
    fn a_shortcut_shows_its_letter_in_capitals() {
        assert_eq!(keys("M-n", "Ctrl"), "Ctrl+N");
        assert_eq!(keys("Shift-Enter", "Ctrl"), "Shift+Enter");
        assert_eq!(keys("M-,", "⌘"), "⌘+,");
    }
}
