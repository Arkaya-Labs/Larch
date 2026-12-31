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
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use clap::Args;
use serde_json::{Value, json};

use crate::supervise::{ADDR_VAR, Event, tee_stderr};

/// A local server answers at once; a port with nothing on it refuses at once.
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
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
    let key = env::var("LARCH_API_KEY").ok().filter(|k| !k.is_empty());
    let mut started = None;
    let running = served(opts.port, key.as_deref())?;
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
            started = Some(start(model, &opts, err)?);
            served(opts.port, key.as_deref())?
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
    agent.args(&opts.args);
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
            bail!(
                "{} is not on PATH; {}",
                opts.agent,
                install_hint(&opts.agent)
            )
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
    if let Some((guard, mut server)) = started {
        // The server exits once its guard connection closes; reap it.
        drop(guard);
        server.wait()?;
    }
    // A signal ending the agent is the shell's 128 + its number; one code is enough here.
    Ok(status.code().unwrap_or(1))
}

/// The model `larch serve` on 127.0.0.1:`port` lists and its context (0 when unlisted), None when
/// nothing listens there. Something else on the port is an error, never a server to use.
fn served(port: u16, key: Option<&str>) -> Result<Option<(String, u32)>> {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let Ok(mut conn) = TcpStream::connect_timeout(&addr, PROBE_TIMEOUT) else {
        return Ok(None);
    };
    conn.set_read_timeout(Some(PROBE_TIMEOUT))?;
    let auth = key.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
    // One write: serve reads the whole head before it answers.
    let request = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Connection: close\r\n\r\n"
    );
    conn.write_all(request.as_bytes())?;
    let mut reply = String::new();
    // Capped: whatever else listens there may never stop talking. A reset after the reply (a peer
    // that closes at once) still leaves the reply to judge; only an empty one is a failed read.
    let read = (&mut conn).take(1 << 20).read_to_string(&mut reply);
    if let Err(e) = read
        && reply.is_empty()
    {
        return Err(e).with_context(|| format!("reading the reply on port {port}"));
    }
    let id = reply.split_once("\r\n\r\n").and_then(|(head, body)| {
        let json: Value = serde_json::from_str(body).ok()?;
        let model = &json["data"][0];
        let context = model["context_length"]
            .as_u64()
            .and_then(|c| u32::try_from(c).ok());
        let context = context.unwrap_or(0);
        let id = model["id"].as_str().map(|id| (id.to_owned(), context));
        id.filter(|_| head.starts_with("HTTP/1.1 200"))
    });
    match id {
        Some(id) => Ok(Some(id)),
        None if reply.starts_with("HTTP/1.1 401") => {
            bail!("larch serve on port {port} refused the key: set LARCH_API_KEY to its key")
        }
        None => bail!("port {port} is in use by something other than larch serve: pass --port"),
    }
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

/// Starts `larch serve -m model` on `port` and waits until it is ready, with its stderr on ours
/// until then and in a log file after, where it does not draw over the agent's screen. The
/// returned listener is its guard: the server exits once the listener is gone.
fn start(
    model: &Path,
    opts: &Options,
    err: &mut impl Write,
) -> Result<(TcpListener, std::process::Child)> {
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
    Ok((guard, server))
}

/// The command that runs `agent` against the server at `base` serving `name` with a `context`-token
/// context (0: unknown). Each agent is told the context, since it cannot ask: one that assumes its
/// own (Claude Code 1M for a name it does not know, OpenCode 200k) never compacts in time.
fn agent_command(agent: &str, base: &str, name: &str, context: u32, key: Option<&str>) -> Command {
    let mut cmd = Command::new(agent);
    match agent {
        // Claude Code as an LLM gateway client, as the top of serve.rs explains:
        // code.claude.com/docs/en/llm-gateway.
        "claude" => {
            cmd.env("ANTHROPIC_BASE_URL", base)
                .env("ANTHROPIC_AUTH_TOKEN", key.unwrap_or("larch"))
                .env("ANTHROPIC_DEFAULT_OPUS_MODEL", name)
                .env("ANTHROPIC_DEFAULT_SONNET_MODEL", name)
                .env("ANTHROPIC_DEFAULT_HAIKU_MODEL", name)
                .env("CLAUDE_CODE_ATTRIBUTION_HEADER", "0");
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
                        "larch: Claude Code compacts at {at} tokens of this {context}-token context, under the up to {CLAUDE_PROMPT} its own prompt and tools take, so it may compact every turn; a larger context (a smaller model, or more free memory) avoids that"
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
            let config = json!({
                "provider": { "larch": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Larch",
                    "options": options,
                    "models": { name: model },
                }},
                "model": format!("larch/{name}"),
            });
            cmd.env("OPENCODE_CONFIG_CONTENT", config.to_string());
        }
    }
    cmd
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
        let value = envs.find(|(k, _)| *k == key)?.1?;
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
        for tier in ["OPUS", "SONNET", "HAIKU"] {
            let var = format!("ANTHROPIC_DEFAULT_{tier}_MODEL");
            assert_eq!(env_of(&cmd, &var).unwrap(), "qwen3.5:9b");
        }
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
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            read_head(&mut conn);
            conn.write_all(reply.as_bytes()).unwrap();
        });
        port
    }

    #[test]
    fn a_running_server_is_found_and_anything_else_refused() {
        let larch = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n\
                     {\"object\":\"list\",\"data\":[{\"id\":\"m12\",\"object\":\"model\",\
                     \"context_length\":65536}]}";
        assert_eq!(
            served(answering(larch), None).unwrap(),
            Some(("m12".into(), 65_536))
        );
        let other = "HTTP/1.1 404 Not Found\r\n\r\nnope";
        let e = served(answering(other), None).unwrap_err().to_string();
        assert!(e.contains("something other than larch serve"), "{e}");
        let locked = "HTTP/1.1 401 Unauthorized\r\n\r\n{}";
        let e = served(answering(locked), None).unwrap_err().to_string();
        assert!(e.contains("LARCH_API_KEY"), "{e}");
        // A port nothing listens on: bound, then let go.
        let free = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = free.local_addr().unwrap().port();
        drop(free);
        assert_eq!(served(port, None).unwrap(), None);
    }
}
