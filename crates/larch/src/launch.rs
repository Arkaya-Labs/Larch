//! `larch launch`: one command runs a coding agent on a local model. It uses the `larch serve`
//! already listening on the port, or starts one that lives as long as the agent, then runs the
//! agent with the settings that point it there. Agents launched on one port share its server, which
//! batches them in one engine, but a server launch started stops with that launch: a `larch serve`
//! of its own outlives them all. The user's own configuration files are never edited: each agent
//! gets its settings through its environment or its command line.

use std::{
    env,
    ffi::OsString,
    fs::{self, File},
    io::{self, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{self, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use serde_json::{Value, json};

use crate::supervise::{ADDR_VAR, Event, tee_stderr};

/// A local server answers at once; a port with nothing on it refuses at once.
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// How long a server that took the connection may load its model before it answers: `larch serve`
/// binds its port first, and a large file on a slow disk takes minutes.
const LOAD_TIMEOUT: Duration = Duration::from_secs(900);
/// Windows' `CREATE_NEW_PROCESS_GROUP` process creation flag.
#[cfg(windows)]
const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

/// `larch launch` options.
#[derive(Args)]
pub struct Options {
    /// The agent: `claude` (Claude Code), `codex` (Codex CLI) or `opencode`.
    #[arg(value_parser = ["claude", "codex", "opencode"])]
    pub agent: String,
    /// The model to serve when no `larch serve` runs on the port, as `larch serve -m` takes it (a
    /// path, a file in Larch's models folder, an Ollama model such as `qwen3.5:9b`, or a file name
    /// another app downloaded). With a server running, it must be the model that server serves.
    #[arg(short = 'm', long)]
    pub model: Option<PathBuf>,
    /// The port of the `larch serve` to use or start, on 127.0.0.1.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// Seats for a new server. Long explicit contexts default to one; otherwise use serve's defaults.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub seats: Option<u32>,
    /// Requested context for a new server; above 32,768, retry smaller windows on memory refusal.
    #[arg(long, value_parser = clap::value_parser!(u32).range(512..=1048576))]
    pub context: Option<u32>,
    /// For a new server on a Mac: `larch serve --adaptive`, so your other apps stay fast while the agent works.
    #[arg(long)]
    pub adaptive: bool,
    /// Arguments passed to the agent, after `--`.
    #[arg(last = true)]
    pub args: Vec<OsString>,
}

/// Runs the agent to its end and returns its exit code. A server this command started stops with
/// it, however this process ends: the server is tied to it as `larch supervise` ties its child.
pub fn run(opts: Options, err: &mut impl Write) -> Result<i32> {
    // Before the load, which can take minutes.
    let (own, mut args) = match opts.agent.as_str() {
        "claude" => own_settings(&opts.args)?,
        "codex" => (None, overrides_first(&opts.args)),
        _ => (None, opts.args.clone()),
    };
    let key = env::var("LARCH_API_KEY").ok().filter(|k| !k.is_empty());
    let mut started = None;
    let running = served(opts.port, key.as_deref(), PROBE_TIMEOUT, err)?;
    if running.is_some() && (opts.seats.is_some() || opts.context.is_some() || opts.adaptive) {
        bail!(
            "a server is already running on port {}: stop it or use another port to change seats, context or adaptive mode",
            opts.port
        );
    }
    let (name, context) = match (running, &opts.model) {
        (Some(served), None) => served,
        (Some((name, context)), Some(model)) => {
            let path = crate::find_model(model)?;
            let wanted = crate::serve::served_name(model, &path, None);
            // The same file by another name (a path here, an Ollama model there) is the same model.
            let real = |p: &Path| fs::canonicalize(p).ok();
            let theirs = crate::find_model(Path::new(&name))
                .ok()
                .and_then(|p| real(&p));
            if name != wanted && (theirs.is_none() || theirs != real(&path)) {
                bail!(
                    "larch serve on port {} serves {name}, not {wanted}: stop it, leave out -m, \
                     or pass another --port",
                    opts.port
                );
            }
            (name, context)
        }
        (None, None) => bail!(
            "no larch serve on port {}: pass -m with the model to serve (a path, or a name such \
             as qwen3.5:9b)",
            opts.port
        ),
        (None, Some(model)) => {
            // Before the load, which can take minutes.
            ensure!(on_path(&opts.agent), "{}", not_on_path(&opts.agent));
            started = Some(start(model, &opts, err)?);
            served(opts.port, key.as_deref(), PROBE_TIMEOUT, err)?
                .context("larch serve started but its /v1/models lists no model")?
        }
    };
    let base = format!("http://127.0.0.1:{}", opts.port);
    writeln!(err, "larch: {} on {name} at {base}", opts.agent)?;
    if started.is_some() {
        writeln!(
            err,
            "larch: this server stops when this {} exits; for one that agents share, run larch \
             serve on its own",
            opts.agent
        )?;
    }
    let mut agent = agent_command(&opts.agent, &base, &name, context, key.as_deref());
    // Deleted when the agent has ended.
    let _settings = match opts.agent.as_str() {
        "claude" => {
            let (own, at) = own.unzip();
            let settings = ClaudeSettings::write(&agent, own)?;
            let ours = ["--settings".into(), settings.path.clone().into()];
            args.splice(at.map_or(0..0, |at| at..at), ours);
            Some(settings)
        }
        _ => None,
    };
    agent.args(args);
    let spawned = agent.spawn();
    // npm installs Windows command shims rather than native executables. Try the explicit .cmd
    // name only if the native program was not found, and retain std's batch-file argument escaping.
    #[cfg(windows)]
    let spawned = match spawned {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let mut cmd = Command::new(format!("{}.cmd", opts.agent));
            cmd.args(agent.get_args());
            for (key, value) in agent.get_envs() {
                match value {
                    Some(value) => cmd.env(key, value),
                    None => cmd.env_remove(key),
                };
            }
            cmd.spawn()
        }
        result => result,
    };
    let mut agent = match spawned {
        Ok(agent) => agent,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            bail!(not_on_path(&opts.agent))
        }
        Err(e) => return Err(e).with_context(|| format!("running {}", opts.agent)),
    };
    // The agent's Ctrl-C stops its turn, not this process: it reaches the whole foreground process
    // group, and this process ending would stop the server under the agent. Set after the spawn,
    // which the agent would inherit.
    if let Err(e) = larch_sys::ignore_interrupts() {
        writeln!(
            err,
            "larch: Ctrl-C in {} may stop launch too: {e}",
            opts.agent
        )?;
    }
    let status = agent.wait()?;
    if let Some(started) = started {
        started.stop(err)?;
    }
    // A signal ending the agent is the shell's 128 + its number; one code is enough here.
    Ok(status.code().unwrap_or(1))
}

/// The model `larch serve` on 127.0.0.1:`port` lists and its context (0 when unlisted), None when
/// nothing listens there. Something else on the port is an error, never a server to use. A server
/// that says nothing for `patience` may still be loading its model, which `err` tells the user
/// while this waits for it.
fn served(
    port: u16,
    key: Option<&str>,
    patience: Duration,
    err: &mut impl Write,
) -> Result<Option<(String, u32)>> {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let Ok(mut conn) = TcpStream::connect_timeout(&addr, PROBE_TIMEOUT) else {
        return Ok(None);
    };
    conn.set_read_timeout(Some(patience))?;
    let auth = key.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
    // One write: serve reads the whole head before it answers.
    let request = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Connection: close\r\n\r\n"
    );
    conn.write_all(request.as_bytes())?;
    let quiet = matches!(conn.peek(&mut [0]), Err(e) if timed_out(&e));
    if quiet {
        writeln!(
            err,
            "larch: port {port} takes connections but does not answer yet: waiting for a larch \
             serve that may still be loading its model (Ctrl-C stops waiting)"
        )?;
        conn.set_read_timeout(Some(LOAD_TIMEOUT))?;
    }
    let mut reply = String::new();
    // Capped: whatever else listens there may never stop talking. A reset after the reply (a peer
    // that closes at once) still leaves the reply to judge; only an empty one is a failed read.
    let read = (&mut conn).take(1 << 20).read_to_string(&mut reply);
    if reply.is_empty() {
        match read {
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("nothing on port {port} answered: stop what runs there or pass --port")
                });
            }
            Ok(_) if quiet => bail!("the server on port {port} stopped before it answered"),
            Ok(_) => {}
        }
    }
    let id = reply.split_once("\r\n\r\n").and_then(|(head, body)| {
        let json: Value = serde_json::from_str(body).ok()?;
        let model = &json["data"][0];
        let context = model["context_length"]
            .as_u64()
            .and_then(|c| u32::try_from(c).ok());
        let context = context.unwrap_or(0);
        let id = model["id"].as_str().map(|id| (id.to_owned(), context));
        // Other servers list their models the same way, on this port by default too.
        let larch = model["owned_by"] == "larch" && head.starts_with("HTTP/1.1 200");
        id.filter(|_| larch)
    });
    match id {
        Some(id) => Ok(Some(id)),
        None if reply.starts_with("HTTP/1.1 401") => {
            bail!("larch serve on port {port} refused the key: set LARCH_API_KEY to its key")
        }
        None => bail!("port {port} is in use by something other than larch serve: pass --port"),
    }
}

/// A read that ran into its timeout, as Unix and as Windows name it.
fn timed_out(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    )
}

fn server_command(exe: &Path, model: &Path, opts: &Options) -> Command {
    let mut cmd = Command::new(exe);
    cmd.arg("serve")
        .arg("-m")
        .arg(model)
        .args(["--port", &opts.port.to_string()]);
    if opts.adaptive {
        cmd.arg("--adaptive");
    }
    if let Some(seats) = opts.seats {
        cmd.args(["--seats", &seats.to_string()]);
    }
    if let Some(context) = opts.context {
        cmd.arg("--set")
            .arg(format!("max_context={context}"))
            .arg("--fit-context");
    }
    cmd
}

/// The server [`start`] started.
struct Started {
    /// The server exits once this listener is gone.
    guard: TcpListener,
    server: process::Child,
    log: PathBuf,
}

impl Started {
    /// Stops the server and reaps it. One that had already exited took its answers from the agent
    /// in the middle of its session, so `err` says so.
    fn stop(mut self, err: &mut impl Write) -> Result<()> {
        if let Some(status) = self.server.try_wait()? {
            writeln!(
                err,
                "larch: larch serve stopped during the session ({status}); its log is {}",
                self.log.display()
            )?;
        }
        drop(self.guard);
        self.server.wait()?;
        Ok(())
    }
}

/// Starts `larch serve -m model` on `port` and waits until it is ready, with its stderr on ours
/// until then and in a log file after, where it does not draw over the agent's screen.
fn start(model: &Path, opts: &Options, err: &mut impl Write) -> Result<Started> {
    let port = opts.port;
    let guard = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    writeln!(
        err,
        "larch: starting larch serve -m {} --port {port}",
        model.display()
    )?;
    let logs = larch_fetch::data_dir()
        .unwrap_or_else(|_| env::temp_dir())
        .join("logs");
    fs::create_dir_all(&logs)?;
    let log_path = logs.join(format!("serve-{port}.log"));
    let log = File::create(&log_path).with_context(|| log_path.display().to_string())?;
    let mut serve = server_command(&env::current_exe()?, model, opts);
    serve
        .env(ADDR_VAR, guard.local_addr()?.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    // A process group of its own, so the terminal's Ctrl-C for the agent does not reach it. It
    // reads no terminal (stdin is null, stderr a pipe), so it is never stopped as a background job.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut serve, 0);
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut serve, CREATE_NEW_PROCESS_GROUP);
    let mut server = serve.spawn().context("starting larch serve")?;
    let stderr = server.stderr.take().context("larch serve's stderr")?;
    let (tx, ready) = mpsc::channel();
    let begun = Instant::now();
    thread::Builder::new()
        .name("larch-serve-stderr".into())
        .spawn(move || tee_stderr(stderr, begun, &tx, Some(log)))?;
    // The sender goes with the thread, at the server's last stderr byte: it exited unready.
    if !matches!(ready.recv(), Ok(Event::Ready(_))) {
        let status = server.wait()?;
        bail!(
            "larch serve exited before it was ready ({status}); agent not started. See the server error above"
        );
    }
    writeln!(err, "larch: the server's log is {}", log_path.display())?;
    Ok(Started {
        guard,
        server,
        log: log_path,
    })
}

/// The command that runs `agent` against the server at `base` serving `name` with a `context`-token
/// context (0: unknown). Each agent is told the context, since it cannot ask: one that assumes its
/// own (Claude Code 1M for a name it does not know, OpenCode 200k) never compacts in time. What the
/// user set up for another provider is turned off, so no prompt meant for this machine goes there.
fn agent_command(agent: &str, base: &str, name: &str, context: u32, key: Option<&str>) -> Command {
    let mut cmd = Command::new(agent);
    // Every agent sends http:// through the user's HTTP_PROXY otherwise, this machine's too.
    let direct = no_proxy(["NO_PROXY", "no_proxy"].map(|k| env::var(k).ok()));
    cmd.env("NO_PROXY", &direct).env("no_proxy", &direct);
    match agent {
        // Claude Code as an LLM gateway client, as the top of serve.rs explains:
        // code.claude.com/docs/en/llm-gateway.
        "claude" => {
            cmd.env("ANTHROPIC_BASE_URL", base)
                .env("ANTHROPIC_AUTH_TOKEN", key.unwrap_or("larch"))
                .env("ANTHROPIC_MODEL", name)
                .env("ANTHROPIC_DEFAULT_OPUS_MODEL", name)
                .env("ANTHROPIC_DEFAULT_SONNET_MODEL", name)
                .env("ANTHROPIC_DEFAULT_HAIKU_MODEL", name)
                .env("ANTHROPIC_DEFAULT_FABLE_MODEL", name)
                // Its own default model is one with a 1M window, which beats the size set below.
                .env("CLAUDE_CODE_DISABLE_1M_CONTEXT", "1")
                .env("CLAUDE_CODE_ATTRIBUTION_HEADER", "0")
                // Sent beside the token above, and not this server's.
                .env_remove("ANTHROPIC_API_KEY");
            for provider in CLAUDE_PROVIDERS {
                cmd.env_remove(provider);
            }
            // code.claude.com/docs/en/model-config: the window for a model ID it does not know.
            if context > 0 {
                cmd.env("CLAUDE_CODE_MAX_CONTEXT_TOKENS", context.to_string());
                // The user's own cap wins.
                let cap = match env::var(CLAUDE_OUTPUT).map(|v| v.parse()) {
                    Ok(Ok(cap)) => cap,
                    Ok(_) => 32_000,
                    Err(_) => {
                        cmd.env(CLAUDE_OUTPUT, claude_output_cap(context).to_string());
                        claude_output_cap(context)
                    }
                };
                let at = claude_compacts_at(context, cap);
                if at < CLAUDE_PROMPT {
                    eprintln!(
                        "larch: Claude Code compacts at {at} tokens of this {context}-token context, under the up to {CLAUDE_PROMPT} its own prompt and tools take, so it may compact every turn; a larger context avoids that (start the server with --context N, a smaller model or more free memory)"
                    );
                }
            }
        }
        // A model provider through Codex's `-c` overrides (codex-rs/utils/cli/src/config_override.rs:
        // dotted keys, TOML values). Codex speaks only the Responses API (`wire_api`'s one value,
        // codex-rs/model-provider-info).
        "codex" => {
            let set = |k: &str, v: &str| ["-c".to_owned(), format!("{k}={}", json!(v))];
            cmd.args(set("model_provider", "larch"))
                .args(set("model_providers.larch.name", "Larch"))
                .args(set("model_providers.larch.base_url", &format!("{base}/v1")))
                .args(set("model_providers.larch.wire_api", "responses"))
                .args(set("model", name));
            if key.is_some() {
                cmd.args(set("model_providers.larch.env_key", "LARCH_API_KEY"));
            }
            // Codex's manual model metadata (developers.openai.com/codex/config-sample), compacting
            // at four fifths, so the summary has room in the rest.
            if context > 0 {
                cmd.args(["-c".into(), format!("model_context_window={context}")]);
                let compact = context / 5 * 4;
                cmd.args([
                    "-c".into(),
                    format!("model_auto_compact_token_limit={compact}"),
                ]);
            }
        }
        // An OpenAI-compatible provider as OpenCode's provider docs configure llama-server
        // (opencode.ai/docs/providers), inline through OPENCODE_CONFIG_CONTENT (opencode.ai/docs/config).
        _ => {
            let mut options = json!({ "baseURL": format!("{base}/v1") });
            // opencode.ai/docs/models: compaction keeps `output` free of `context`; a quarter
            // leaves an answer its room.
            let mut model = json!({ "name": name });
            if context > 0 {
                model["limit"] = json!({ "context": context, "output": context / 4 });
            }
            if let Some(key) = key {
                options["apiKey"] = json!(key);
            }
            // The user's own small_model (titles) and per-agent models would send the session, or
            // parts of it, to their provider; with this one enabled alone, an agent set to another
            // fails instead.
            let larch = format!("larch/{name}");
            let config = json!({
                "provider": { "larch": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Larch",
                    "options": options,
                    "models": { name: model },
                }},
                "model": larch,
                "small_model": larch,
                "agent": { "build": { "model": larch }, "plan": { "model": larch } },
                "enabled_providers": ["larch"],
                "disabled_providers": [],
            });
            cmd.env("OPENCODE_CONFIG_CONTENT", config.to_string());
        }
    }
    cmd
}

/// The user's `NO_PROXY` (either spelling of the variable) with this machine added.
fn no_proxy(user: [Option<String>; 2]) -> String {
    let mut hosts: Vec<String> = user.into_iter().flatten().collect();
    hosts.dedup();
    hosts.retain(|h| !h.is_empty());
    hosts.push("127.0.0.1,localhost".into());
    hosts.join(",")
}

/// The variables that send Claude Code to a cloud provider instead of `ANTHROPIC_BASE_URL`
/// (code.claude.com/docs/en/env-vars; read from version 2.1.358).
const CLAUDE_PROVIDERS: [&str; 6] = [
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_MANTLE",
    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
    "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
];

/// A settings file for Claude Code's `--settings`, deleted with this. The `env` block of the user's
/// own ~/.claude/settings.json, where gateways have people put their address and key, beats the
/// process environment; the command line's beats both. A file rather than the JSON itself: other
/// users of this machine can read a command line, and the server's key is in it.
struct ClaudeSettings {
    path: PathBuf,
    /// Locked while the agent runs, shared so that it can read the file: one that nobody holds was
    /// left by a launch that was killed, or whose terminal was closed.
    held: File,
}

impl ClaudeSettings {
    fn write(cmd: &Command, own: Option<Settings>) -> Result<Self> {
        let dir = larch_fetch::data_dir()
            .unwrap_or_else(|_| env::temp_dir())
            .join("launch");
        fs::create_dir_all(&dir)?;
        remove_left(&dir);
        let path = dir.join(format!("claude-{}.json", process::id()));
        // An empty one stays there, and may have had this process id.
        let _ = fs::remove_file(&path);
        let mut options = File::options();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let file = (options.open(&path)).with_context(|| path.display().to_string())?;
        let mut settings = Self { path, held: file };
        (settings.held).write_all(claude_settings(cmd, own).to_string().as_bytes())?;
        // Once it is written: on Windows a shared lock stops its own holder's writes too. A disk
        // without locks only keeps what a killed launch leaves.
        let _ = settings.held.lock_shared();
        Ok(settings)
    }
}

impl Drop for ClaudeSettings {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Deletes the settings files in `dir` that no launch holds: the server's key and the user's own
/// settings are in them. One of the last minute may be another launch's, not locked yet.
fn remove_left(dir: &Path) {
    let old = |m: fs::Metadata| {
        let age = m.modified().ok().and_then(|t| t.elapsed().ok());
        age.is_some_and(|age| age > Duration::from_secs(60))
    };
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let ours =
            (name.to_str()).is_some_and(|n| n.starts_with("claude-") && n.ends_with(".json"));
        if ours
            && let Ok(file) = File::open(entry.path())
            && file.metadata().is_ok_and(old)
            && file.try_lock().is_ok()
        {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// The settings that repeat what `cmd`'s environment says about the server and its model, with the
/// user's `own` (`own_settings`) on top. A variable `cmd` removes is set empty, which turns it off.
/// The answer cap and `NO_PROXY` stay out: the user's own win.
fn claude_settings(cmd: &Command, own: Option<Settings>) -> Value {
    let mut env: serde_json::Map<_, _> = (cmd.get_envs())
        .filter(|(k, _)| *k != CLAUDE_OUTPUT && !k.eq_ignore_ascii_case("NO_PROXY"))
        .map(|(k, v)| {
            let value = v.unwrap_or_default().to_string_lossy();
            (k.to_string_lossy().into_owned(), json!(value))
        })
        .collect();
    let mut own = own.unwrap_or_default();
    if let Some(Value::Object(theirs)) = own.remove("env") {
        env.extend(theirs);
    }
    let mut settings = json!({ "env": env, "apiKeyHelper": "" });
    settings.as_object_mut().expect("an object").extend(own);
    settings
}

/// A Claude Code settings file, or `--settings`, as read.
type Settings = serde_json::Map<String, Value>;

/// The user's own settings with where their `--settings` stood among the other arguments, and those.
type OwnSettings = (Option<(Settings, usize)>, Vec<OsString>);

/// Takes the user's own `--settings` out of their Claude Code arguments. It may end the list of
/// another option before the prompt (`--allowedTools Read --settings mine.json "say hi"`), so
/// larch's goes where it stood. Claude Code takes a file or the JSON itself, and only the last
/// `--settings` it is given: theirs after larch's dropped the server's address, whatever it set, and
/// prompts went to the gateway of `~/.claude/settings.json`.
fn own_settings(args: &[OsString]) -> Result<OwnSettings> {
    let (mut own, mut rest) = (None, Vec::new());
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let text = arg.to_string_lossy();
        if text == "--" {
            rest.push(arg.clone());
            break;
        }
        if text == "--settings" {
            let value = args.next().context("--settings needs a file or JSON")?;
            own = Some((value.to_string_lossy().into_owned(), rest.len()));
        } else if let Some(value) = text.strip_prefix("--settings=") {
            own = Some((value.to_owned(), rest.len()));
        } else {
            rest.push(arg.clone());
        }
    }
    rest.extend(args.cloned());
    let own = own.map(|(own, at)| {
        let what = || format!("reading Claude Code's --settings {own}");
        let json = match own.trim_start().starts_with('{') {
            true => own.clone().into_bytes(),
            false => fs::read(&own).with_context(what)?,
        };
        // Windows editors write a byte order mark, which Claude Code reads past.
        let json = json.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&json);
        Ok::<_, anyhow::Error>((serde_json::from_slice(json).with_context(what)?, at))
    });
    Ok((own.transpose()?, rest))
}

/// Claude Code's cap on one answer (code.claude.com/docs/en/env-vars).
const CLAUDE_OUTPUT: &str = "CLAUDE_CODE_MAX_OUTPUT_TOKENS";

/// Claude Code's answer cap for a `context`-token window. It compacts at
/// [`claude_compacts_at`], and its cap for a model it does not know is 32,000, so a window under
/// 80,000 compacts before its conversation has room. A quarter of the window gives the rest back,
/// as OpenCode's `output` does, and 8,192 still leaves a reasoning turn its room.
fn claude_output_cap(context: u32) -> u32 {
    (context / 4).clamp(8_192, 32_000)
}

/// The tokens at which Claude Code compacts a `context`-token window with answer cap `cap`: the
/// window less min(cap, 20,000) less 13,000. Read from Claude Code 2.1.337's own code on 6 Dec
/// 2026 (its auto-compact threshold); its docs do not give the formula.
fn claude_compacts_at(context: u32, cap: u32) -> u32 {
    context
        .saturating_sub(cap.min(20_000))
        .saturating_sub(13_000)
}

/// The most tokens Claude Code's system prompt and tools take before a conversation starts.
const CLAUDE_PROMPT: u32 = 20_000;

/// The user's Codex arguments with their `-c key=value` overrides first. Codex up to 0.155 (0.165 is
/// fixed) drops every `-c` before a subcommand once one follows it, so `codex exec -c ...` lost
/// larch's provider and sent the prompt to OpenAI. A key is dotted, with any character in a part
/// in quotes (`projects."/home/me/app".trust_level`) and spaces round it. What follows `sandbox`
/// or `debug` is another program's command line (`bash -c "FOO=1 make"`) and stays.
fn overrides_first(args: &[OsString]) -> Vec<OsString> {
    let is_override = |v: &str| {
        let Some((key, _)) = v.split_once('=') else {
            return false;
        };
        let mut quote = None;
        let plain = |c: char| match quote {
            Some(q) => {
                quote = Some(q).filter(|&q| q != c);
                true
            }
            None if "\"'".contains(c) => {
                quote = Some(c);
                true
            }
            None => c.is_ascii_alphanumeric() || "_-.".contains(c),
        };
        !key.trim().is_empty() && key.trim().chars().all(plain)
    };
    let (mut first, mut rest) = (Vec::new(), Vec::new());
    let mut args = args.iter().peekable();
    // A word that no option stands before, whose value it may be, is the subcommand or its own.
    let (mut option, mut word) = (false, false);
    while let Some(arg) = args.next() {
        let text = arg.to_string_lossy();
        if text == "--" || !word && matches!(&*text, "sandbox" | "debug") {
            rest.push(arg.clone());
            break;
        }
        word |= !option && !text.starts_with('-');
        option = text.starts_with('-');
        let next = args
            .peek()
            .is_some_and(|v| is_override(&v.to_string_lossy()));
        if (text == "-c" || text == "--config") && next {
            first.push(arg.clone());
            first.extend(args.next().cloned());
            option = false;
        } else if (text.strip_prefix("--config="))
            .or_else(|| {
                text.strip_prefix("-c")
                    .map(|v| v.strip_prefix('=').unwrap_or(v))
            })
            .is_some_and(is_override)
        {
            first.push(arg.clone());
        } else {
            rest.push(arg.clone());
        }
    }
    first.extend(rest);
    first.extend(args.cloned());
    first
}

/// Whether a folder on PATH holds `agent`, by the names the spawn tries.
fn on_path(agent: &str) -> bool {
    let names = match cfg!(windows) {
        true => vec![format!("{agent}.exe"), format!("{agent}.cmd")],
        false => vec![agent.to_owned()],
    };
    let path = env::var_os("PATH").unwrap_or_default();
    env::split_paths(&path).any(|dir| names.iter().any(|name| dir.join(name).is_file()))
}

fn not_on_path(agent: &str) -> String {
    format!("{agent} is not on PATH; {}", install_hint(agent))
}

/// How to install `agent`, from its own install instructions.
fn install_hint(agent: &str) -> &'static str {
    match agent {
        "claude" => "install Claude Code: https://code.claude.com/docs/en/setup",
        "codex" => "install Codex CLI: npm install -g @openai/codex",
        _ => "install OpenCode: https://opencode.ai/docs",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_of(cmd: &Command, key: &str) -> Option<String> {
        let mut envs = cmd.get_envs();
        // NO_PROXY and no_proxy are one variable on Windows, listed under its first spelling.
        let named = |k: &std::ffi::OsStr| k == key || cfg!(windows) && k.eq_ignore_ascii_case(key);
        let value = envs.find(|(k, _)| named(k))?.1?;
        Some(value.to_string_lossy().into_owned())
    }

    #[test]
    fn server_commands_leave_default_seats_to_serve_and_pass_explicit_overrides() {
        let command = |seats, context, adaptive| {
            let opts = Options {
                agent: "claude".into(),
                model: None,
                port: 8080,
                seats,
                context,
                adaptive,
                args: Vec::new(),
            };
            server_command(Path::new("larch"), Path::new("model.gguf"), &opts)
        };
        for context in [None, Some(8_192), Some(32_768), Some(262_144)] {
            let cmd = command(None, context, false);
            assert!(!cmd.get_args().any(|a| a == "--seats" || a == "--adaptive"));
        }
        assert!((command(None, None, true).get_args()).any(|a| a == "--adaptive"));
        let cmd = command(Some(1), Some(262_144), false);
        let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy()).collect();
        assert_eq!(
            args,
            [
                "serve",
                "-m",
                "model.gguf",
                "--port",
                "8080",
                "--seats",
                "1",
                "--set",
                "max_context=262144",
                "--fit-context"
            ]
        );
    }

    #[test]
    fn claude_points_every_model_at_the_server() {
        let cmd = agent_command("claude", "http://127.0.0.1:9", "qwen3.5:9b", 0, None);
        assert_eq!(cmd.get_program(), "claude");
        assert_eq!(
            env_of(&cmd, "ANTHROPIC_BASE_URL").unwrap(),
            "http://127.0.0.1:9"
        );
        assert_eq!(env_of(&cmd, "ANTHROPIC_AUTH_TOKEN").unwrap(), "larch");
        for tier in ["OPUS", "SONNET", "HAIKU", "FABLE"] {
            let var = format!("ANTHROPIC_DEFAULT_{tier}_MODEL");
            assert_eq!(env_of(&cmd, &var).unwrap(), "qwen3.5:9b");
        }
        // Its default model is a 1M one, whatever CLAUDE_CODE_MAX_CONTEXT_TOKENS says.
        assert_eq!(env_of(&cmd, "ANTHROPIC_MODEL").unwrap(), "qwen3.5:9b");
        assert_eq!(env_of(&cmd, "CLAUDE_CODE_DISABLE_1M_CONTEXT").unwrap(), "1");
        assert_eq!(env_of(&cmd, "CLAUDE_CODE_ATTRIBUTION_HEADER").unwrap(), "0");
        assert_eq!(env_of(&cmd, "CLAUDE_CODE_MAX_CONTEXT_TOKENS"), None);
        let keyed = agent_command("claude", "http://127.0.0.1:9", "m", 32_768, Some("k"));
        assert_eq!(env_of(&keyed, "ANTHROPIC_AUTH_TOKEN").unwrap(), "k");
        let window = env_of(&keyed, "CLAUDE_CODE_MAX_CONTEXT_TOKENS");
        assert_eq!(window.as_deref(), Some("32768"));
        assert_eq!(env_of(&cmd, CLAUDE_OUTPUT), None);
        let cap = env::var_os(CLAUDE_OUTPUT)
            .is_none()
            .then(|| "8192".to_owned());
        assert_eq!(env_of(&keyed, CLAUDE_OUTPUT), cap);
        // 61,440 on the 24 GB M5: it compacts at 33,080 tokens, not 28,440; past 128k, its own.
        assert_eq!(claude_output_cap(61_440), 15_360);
        assert_eq!(claude_output_cap(1_048_576), 32_000);
        // 32,768 (a 16 GB card's serve window) compacts under Claude Code's own prompt: warned.
        assert_eq!(
            claude_compacts_at(32_768, claude_output_cap(32_768)),
            11_576
        );
        assert_eq!(
            claude_compacts_at(61_440, claude_output_cap(61_440)),
            33_080
        );
    }

    /// The user's own key, gateway or cloud provider, in the shell or in their settings file, never
    /// takes the session: the process environment drops them and the settings file sets them empty.
    #[test]
    fn claude_keeps_the_users_other_provider_out() {
        let cmd = agent_command("claude", "http://127.0.0.1:9", "m", 32_768, Some("k"));
        let file = ClaudeSettings::write(&cmd, None).unwrap();
        let path = file.path.clone();
        let settings: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        for off in [&["ANTHROPIC_API_KEY"][..], &CLAUDE_PROVIDERS].concat() {
            let removed = cmd.get_envs().any(|(k, v)| k == off && v.is_none());
            assert!(removed, "{off}");
            assert_eq!(settings["env"][off], "", "{off}");
        }
        assert_eq!(settings["apiKeyHelper"], "");
        let env = &settings["env"];
        assert_eq!(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9");
        assert_eq!(env["ANTHROPIC_AUTH_TOKEN"], "k");
        assert_eq!(env["ANTHROPIC_MODEL"], "m");
        assert_eq!(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "32768");
        // The user's own settings decide these.
        assert_eq!(env[CLAUDE_OUTPUT], Value::Null);
        assert_eq!(env["NO_PROXY"], Value::Null);
        // The key in it is the user's alone, and goes with the launch.
        #[cfg(unix)]
        {
            let mode = std::os::unix::fs::PermissionsExt::mode(
                &fs::metadata(&path).unwrap().permissions(),
            );
            assert_eq!(mode & 0o777, 0o600);
        }
        drop(file);
        assert!(!path.exists());
    }

    /// Claude Code reads only the last `--settings`, so the user's own and larch's go in one file:
    /// what theirs does not set, such as the server's address, stays larch's.
    #[test]
    fn claude_keeps_the_users_own_settings_argument() {
        let dir = env::temp_dir().join(format!("larch-own-settings-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("mine.json");
        let mine = json!({"permissions": {"deny": ["Bash"]},
            "env": {"ANTHROPIC_MODEL": "theirs", "FOO": "1"}});
        let inline = mine.to_string();
        fs::write(&file, &inline).unwrap();
        let file = file.to_str().unwrap();
        let mine = mine.as_object().unwrap().clone();
        let split = |args: &[&str]| {
            let args: Vec<OsString> = args.iter().map(OsString::from).collect();
            own_settings(&args).map(|(own, rest)| {
                let rest: Vec<_> = (rest.iter())
                    .map(|a| a.to_string_lossy().into_owned())
                    .collect();
                (own, rest)
            })
        };
        let rest = ["-p".to_owned(), "hi".to_owned()];
        let marked = dir.join("marked.json");
        fs::write(&marked, format!("\u{feff}{inline}")).unwrap();
        // With where it stood, which larch's takes: `hi` is no value of an option before it.
        for (args, place) in [
            (&["--settings", file, "-p", "hi"][..], 0),
            (&["-p", "hi", "--settings", &inline], 2),
            (&["-p", &format!("--settings={file}"), "hi"], 1),
            (&["-p", "--settings", marked.to_str().unwrap(), "hi"], 1),
            // As in Claude Code, the last one counts.
            (
                &[
                    "--settings",
                    "{\"env\": {}}",
                    "-p",
                    "hi",
                    "--settings",
                    file,
                ],
                2,
            ),
        ] {
            let (own, left) = split(args).unwrap();
            assert_eq!(
                (own, &left[..]),
                (Some((mine.clone(), place)), &rest[..]),
                "{args:?}"
            );
        }
        // None, and one that is the prompt's text.
        for args in [&["-p", "hi"][..], &["-p", "--", "--settings", file]] {
            let args_owned: Vec<String> = args.iter().map(|a| a.to_string()).collect();
            assert_eq!(split(args).unwrap(), (None, args_owned));
        }
        // What cannot be read is said, never passed on to take the session elsewhere.
        for args in [
            &["--settings", "nowhere.json"][..],
            &["--settings", "{\"env\""],
            &["--settings", "[]"],
            &["--settings"],
        ] {
            let e = split(args).unwrap_err();
            assert!(format!("{e:#}").contains("--settings"), "{e:#}");
        }

        let cmd = agent_command("claude", "http://127.0.0.1:9", "m", 32_768, Some("k"));
        let settings = claude_settings(&cmd, Some(mine));
        assert_eq!(settings["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9");
        assert_eq!(settings["apiKeyHelper"], "");
        // What they pass themselves wins.
        assert_eq!(settings["env"]["ANTHROPIC_MODEL"], "theirs");
        assert_eq!(settings["env"]["FOO"], "1");
        assert_eq!(settings["permissions"]["deny"], json!(["Bash"]));
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The settings file holds the server's key, so one that a killed launch left goes at the next
    /// start, and one in use stays.
    #[test]
    fn a_killed_launchs_settings_are_deleted() {
        let dir = env::temp_dir().join(format!("larch-left-settings-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, minutes: u64| {
            let path = dir.join(name);
            let mut file = File::create(&path).unwrap();
            file.write_all(b"{}").unwrap();
            let at = std::time::SystemTime::now() - Duration::from_secs(60 * minutes);
            file.set_modified(at).unwrap();
            path
        };
        let (left, held) = (file("claude-1.json", 5), file("claude-2.json", 5));
        let (new, other) = (file("claude-3.json", 0), file("notes.json", 5));
        let lock = File::open(&held).unwrap();
        lock.lock_shared().unwrap();
        remove_left(&dir);
        assert!(!left.exists());
        assert!(held.exists() && new.exists() && other.exists());
        drop(lock);
        // A program that another test starts right now shares the lock until it runs.
        for _ in 0..100 {
            remove_left(&dir);
            if !held.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(!held.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn agents_reach_this_machine_without_the_users_proxy() {
        for agent in ["claude", "codex", "opencode"] {
            let cmd = agent_command(agent, "http://127.0.0.1:9", "m", 0, None);
            for var in ["NO_PROXY", "no_proxy"] {
                let hosts = env_of(&cmd, var).unwrap();
                assert!(hosts.ends_with("127.0.0.1,localhost"), "{agent} {hosts}");
            }
        }
        let some = |s: &str| Some(s.to_owned());
        assert_eq!(no_proxy([None, None]), "127.0.0.1,localhost");
        assert_eq!(
            no_proxy([some("a.b"), some("a.b")]),
            "a.b,127.0.0.1,localhost"
        );
        assert_eq!(no_proxy([some(""), some("a.b")]), "a.b,127.0.0.1,localhost");
    }

    /// Codex 0.155 keeps only the `-c` after a subcommand when there is one, so the user's join
    /// larch's before it; what is not a `key=value` override, and all after `--`, stays in place.
    #[test]
    fn codex_overrides_go_before_its_subcommand() {
        let moved = |args: &[&str]| {
            let args: Vec<OsString> = args.iter().map(OsString::from).collect();
            (overrides_first(&args)
                .iter()
                .map(|a| a.to_string_lossy().into_owned()))
            .collect::<Vec<_>>()
        };
        assert_eq!(
            moved(&["exec", "-c", "a.b=1", "--json", "--config", "c=2", "say hi"]),
            ["-c", "a.b=1", "--config", "c=2", "exec", "--json", "say hi"]
        );
        assert_eq!(
            moved(&["exec", "--config=a=1", "-cb=2", "-c=d=3", "hi"]),
            ["--config=a=1", "-cb=2", "-c=d=3", "exec", "hi"]
        );
        // Spaces round the `=`, a path in the key, and a prompt that is a subcommand's name.
        for (name, set) in [
            ("exec", "model_reasoning_effort = \"high\""),
            (
                "exec",
                "projects.\"/home/me/my app\".trust_level=\"trusted\"",
            ),
            ("sandbox", "a=1"),
        ] {
            assert_eq!(moved(&["exec", name, "-c", set]), ["-c", set, "exec", name]);
        }
        let as_is = [
            &["exec", "hi"][..],
            &["exec", "--", "-c", "a=1"],
            &["sandbox", "bash", "-c", "ls -l"],
            &["sandbox", "bash", "-c", "FOO=1 make"],
            &["-m", "gpt", "debug", "landlock", "bash", "-c", "FOO=1 make"],
            &["exec", "-c"],
        ];
        for args in as_is {
            assert_eq!(moved(args), args);
        }
    }

    #[test]
    fn codex_gets_a_provider_on_its_command_line() {
        let args = |key| {
            let cmd = agent_command("codex", "http://127.0.0.1:9", "m", 0, key);
            (cmd.get_args().map(|a| a.to_string_lossy().into_owned())).collect::<Vec<_>>()
        };
        assert_eq!(
            args(None),
            [
                "-c",
                r#"model_provider="larch""#,
                "-c",
                r#"model_providers.larch.name="Larch""#,
                "-c",
                r#"model_providers.larch.base_url="http://127.0.0.1:9/v1""#,
                "-c",
                r#"model_providers.larch.wire_api="responses""#,
                "-c",
                r#"model="m""#,
            ]
        );
        assert_eq!(
            args(Some("k")).last().unwrap(),
            r#"model_providers.larch.env_key="LARCH_API_KEY""#
        );
        let cmd = agent_command("codex", "http://127.0.0.1:9", "m", 32_768, None);
        let args: Vec<_> = (cmd.get_args().map(|a| a.to_string_lossy().into_owned())).collect();
        assert_eq!(
            args[args.len() - 4..],
            [
                "-c",
                "model_context_window=32768",
                "-c",
                "model_auto_compact_token_limit=26212"
            ]
        );
    }

    #[test]
    fn opencode_gets_an_inline_provider() {
        let cmd = agent_command("opencode", "http://127.0.0.1:9", "m", 65_536, Some("k"));
        let config: Value =
            serde_json::from_str(&env_of(&cmd, "OPENCODE_CONFIG_CONTENT").unwrap()).unwrap();
        assert_eq!(config["model"], "larch/m");
        // The user's own models for titles and for one agent, and their provider lists, would send
        // the session elsewhere or refuse it.
        assert_eq!(config["small_model"], "larch/m");
        assert_eq!(config["agent"]["build"]["model"], "larch/m");
        assert_eq!(config["agent"]["plan"]["model"], "larch/m");
        assert_eq!(config["enabled_providers"], json!(["larch"]));
        assert_eq!(config["disabled_providers"], json!([]));
        let larch = &config["provider"]["larch"];
        assert_eq!(larch["npm"], "@ai-sdk/openai-compatible");
        assert_eq!(larch["options"]["baseURL"], "http://127.0.0.1:9/v1");
        assert_eq!(larch["options"]["apiKey"], "k");
        assert_eq!(larch["models"]["m"]["name"], "m");
        assert_eq!(
            larch["models"]["m"]["limit"],
            json!({"context": 65_536, "output": 16_384})
        );
    }

    /// Reads a request up to the end of its head, as serve does before it answers.
    fn read_head(conn: &mut TcpStream) {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") && conn.read(&mut byte).is_ok_and(|n| n == 1) {
            head.push(byte[0]);
        }
    }

    /// A one-shot server on a free port that answers every request with `reply`.
    fn answering(reply: &'static str) -> u16 {
        answering_after(Duration::ZERO, reply)
    }

    /// [`answering`], silent for `load` first.
    fn answering_after(load: Duration, reply: &'static str) -> u16 {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            read_head(&mut conn);
            thread::sleep(load);
            conn.write_all(reply.as_bytes()).unwrap();
        });
        port
    }

    /// What `larch serve` answers GET /v1/models with.
    const LARCH: &str = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n\
                         {\"object\":\"list\",\"data\":[{\"id\":\"m12\",\"object\":\"model\",\
                         \"owned_by\":\"larch\",\"context_length\":65536}]}";

    #[test]
    fn a_running_server_is_found_and_anything_else_refused() {
        let served = |port| served(port, None, PROBE_TIMEOUT, &mut io::sink());
        assert_eq!(
            served(answering(LARCH)).unwrap(),
            Some(("m12".into(), 65_536))
        );
        let other = "HTTP/1.1 404 Not Found\r\n\r\nnope";
        let e = served(answering(other)).unwrap_err().to_string();
        assert!(e.contains("something other than larch serve"), "{e}");
        // Another server's list of models, on the port llama-server takes by default as well.
        let other = "HTTP/1.1 200 OK\r\n\r\n{\"object\":\"list\",\"data\":[{\"id\":\"m12\",\
                     \"object\":\"model\",\"owned_by\":\"someone\"}]}";
        let e = served(answering(other)).unwrap_err().to_string();
        assert!(e.contains("something other than larch serve"), "{e}");
        let locked = "HTTP/1.1 401 Unauthorized\r\n\r\n{}";
        let e = served(answering(locked)).unwrap_err().to_string();
        assert!(e.contains("LARCH_API_KEY"), "{e}");
        // A port nothing listens on: bound, then let go.
        let free = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = free.local_addr().unwrap().port();
        drop(free);
        assert_eq!(served(port).unwrap(), None);
    }
    /// `larch serve` takes connections while it loads its model; a launch waits for it and says so.
    #[test]
    fn a_server_still_loading_is_waited_for() {
        let mut said = Vec::new();
        let port = answering_after(Duration::from_millis(400), LARCH);
        let found = served(port, None, Duration::from_millis(50), &mut said);
        assert_eq!(found.unwrap(), Some(("m12".into(), 65_536)));
        let said = String::from_utf8(said).unwrap();
        assert!(said.contains("still be loading its model"), "{said}");
        // One that gives up while it loads.
        let port = answering_after(Duration::from_millis(400), "");
        let e = served(port, None, Duration::from_millis(50), &mut io::sink());
        let e = e.unwrap_err().to_string();
        assert!(e.contains("stopped before it answered"), "{e}");
    }

    /// A server that dies under the agent is named once the agent ends; one still running is only
    /// stopped.
    #[cfg(unix)]
    #[test]
    fn a_server_that_died_in_the_session_is_reported() {
        let stop = |script: &str| {
            let mut server = Command::new("sh").args(["-c", script]).spawn().unwrap();
            if script.starts_with("exit") {
                server.wait().unwrap();
            }
            let started = Started {
                guard: TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap(),
                server,
                log: "serve.log".into(),
            };
            let mut said = Vec::new();
            started.stop(&mut said).unwrap();
            String::from_utf8(said).unwrap()
        };
        let said = stop("exit 3");
        assert!(
            said.contains("exit status: 3") && said.contains("serve.log"),
            "{said}"
        );
        assert_eq!(stop("sleep 0.3"), "");
    }
}
