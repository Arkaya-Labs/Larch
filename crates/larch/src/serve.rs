//! `larch serve`: the OpenAI endpoints (`/v1/chat/completions`, `/v1/responses`,
//! `/v1/completions`, `/v1/models`) and Anthropic's (`/v1/messages`) over the facade, `/health`
//! for probes (plan v20-16), and `/api/status` for monitors. One request per connection, one
//! thread per connection, std only: no HTTP or TLS dependency.
//!
//! Agent clients run against it as they would against a gateway or an OpenAI-compatible server
//! (tests/serve-*.json are real requests from Qwen Code and OpenCode, and Claude Code's shape: its
//! field and tool names with filler text). A forced tool
//! call (`tool_choice`) and a JSON answer (`response_format`, Anthropic's `output_config.format`)
//! are held to their schemas by a grammar, so every such reply parses. Claude Code
//! takes it as an LLM gateway (code.claude.com/docs/en/llm-gateway-protocol):
//!
//! ```text
//! export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
//! export ANTHROPIC_AUTH_TOKEN=dummy   # or LARCH_API_KEY's value, when the server has one
//! export ANTHROPIC_MODEL=larch CLAUDE_CODE_DISABLE_1M_CONTEXT=1   # else it assumes a 1M window
//! export ANTHROPIC_DEFAULT_OPUS_MODEL=larch ANTHROPIC_DEFAULT_SONNET_MODEL=larch \
//!        ANTHROPIC_DEFAULT_HAIKU_MODEL=larch   # any name: the server runs the model it loaded
//! export CLAUDE_CODE_ATTRIBUTION_HEADER=0   # keeps the attribution block out of the prompt
//! export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768   # /v1/models' context_length: compacts in time
//! claude
//! ```
//!
//! Anthropic's own terms for that (code.claude.com/docs/en/llm-gateway): "Anthropic doesn't
//! endorse, maintain, or audit third-party gateway products, and doesn't support routing Claude
//! Code to non-Claude models through any gateway."

use std::{
    collections::{HashMap, VecDeque},
    env,
    fs::File,
    hash::{DefaultHasher, Hash, Hasher},
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, PoisonError,
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use clap::Args;
use larch_engine::{ImageSpan, PrefixCacheStats};
use larch_model::{
    Arch, ModelConfig, ToolCall as HistoryCall, ToolMessage, gguf::Gguf, vision::Image,
};
use larch_records::{
    DeviceSample, EngineSample, HealthState, Outcome, ReadFrom, Record, RequestSpan, RingReader,
    knob_id,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    EngineError, Finish, GenParams, Larch, LoadOptions, Prompt, Session, SessionOptions, TextEvent,
    TextStream, Usage,
    adaptive::Follower,
    api::{Grammar, GrammarError, IMAGE_MARK, invalid, json_schema_regex},
    bench,
    toolcall::{self, Family, Mode},
};

/// Request heads (the request line and headers) above this size are refused.
const MAX_HEAD: u64 = 64 << 10;
/// Request bodies above this size are refused; an agent's long context with its tools is a few MB.
const MAX_BODY: usize = 32 << 20;
/// How long a read or a write may stall: a client that stops sending its request, or stops reading
/// its answer, would otherwise hold its thread (and its request, until `max_tokens`) forever.
const TIMEOUT: Duration = Duration::from_secs(30);
/// The longest a stream stays silent while its request waits, prefills or holds back a call: agent
/// clients abort a stream idle for long (Claude Code's watchdog), and a ping is bytes on the wire.
const PING: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 5 });
/// The context `larch serve` places the weights for when `--set max_context` does not choose one:
/// room for an agent client's system prompt, tools and a working conversation. It is not a cap:
/// the load grows the context to the model's own where the memory left holds more, 32,768 at most
/// on CUDA and HIP ([`larch_engine::EngineOptions::context_floor`]). A MoE model short of memory
/// moves expert layers to host memory for this much, so on a smaller GPU it can cost decode speed
/// (the 35B MoE on a 24 GB Mac fits it with every expert layer on the GPU; 64k would move seven,
/// 27 Nov 2026); past it the context only takes memory no layer needs. `--set max_context=8192`
/// keeps the old plan.
const SERVE_CONTEXT: u32 = 32_768;

/// `max_batch_seqs` serve runs with a drafter beside the model and no `--set max_batch_seqs`.
const SERVE_DRAFTER_SEATS: u32 = 8;

/// `/v1/completions`' `max_tokens` when unset, as OpenAI and vLLM have it.
const COMPLETION_TOKENS: u32 = 16;
/// How far back `/api/status`'s throughput reaches, in buckets of [`BUCKET_MS`].
const HISTORY_MS: f64 = 30.0 * 60_000.0;
const BUCKET_MS: f64 = 10_000.0;
/// `/api/status`'s request totals and latencies cover the last five minutes.
const RECENT_MS: f64 = 5.0 * 60_000.0;
/// The latest requests `/api/status` lists one by one.
const RECENT_ROWS: usize = 50;
/// `larch serve` options.
#[derive(Args)]
pub struct Options {
    /// GGUF to load: a path, a file in Larch's models folder, an Ollama model (`qwen3.5:9b`), or a
    /// file name another app downloaded, read in place.
    #[arg(short = 'm', long)]
    pub model: PathBuf,
    /// Explicit reference/debug mode.
    #[arg(long, conflicts_with = "device")]
    pub cpu: bool,
    /// GPU ordinal (default zero).
    #[arg(long)]
    pub device: Option<i32>,
    /// Address to listen on; any but loopback needs LARCH_API_KEY, which every request then sends.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// Port to listen on.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// The model name `/v1/models` lists; the GGUF's file name without `.gguf` when unset.
    #[arg(long)]
    pub name: Option<String>,
    /// The tool-call format, for a model whose architecture names none or the wrong one (Mistral
    /// GGUFs say `llama`).
    #[arg(long, value_parser = ["qwen3", "llama3", "mistral"])]
    pub tool_format: Option<String>,
    /// Hold tool calls under `tool_choice` auto to their tool's schema with the call grammar, as
    /// larch's agent does; without it only a forced call and an XML-body call are held. Qwen3's
    /// JSON calls are held from `<tool_call>` on, wherever it shows (a `<think>` block too); Llama 3
    /// and Mistral calls only after `<|python_tag|>` or `[TOOL_CALLS]`, so a bare one stays free. A
    /// tool list too large for the grammar runs without it.
    #[arg(long)]
    pub tool_grammar: bool,
    /// Vision projector (mmproj GGUF) beside the model, so requests may carry images.
    #[arg(long)]
    pub mmproj: Option<PathBuf>,
    /// Thinking for a request that does not choose: `on` or `off`. Unset, an OpenAI request thinks
    /// as the chat template does by default and an Anthropic one does not think, as Anthropic's
    /// API has it. A request chooses with OpenAI's `reasoning_effort` (`none` is off),
    /// `chat_template_kwargs.enable_thinking` or Ollama's `think`, or with Anthropic's `thinking`.
    #[arg(long, value_parser = ["on", "off"])]
    pub thinking: Option<String>,
    /// Chats answered at once (`max_batch_seqs`). Fewer stream each chat's tokens faster while the
    /// rest wait longer for their first token; more finish more in total. The default is 8 for a
    /// model with a drafter beside it, or 1 for a manually chosen context above 32,768.
    /// Qwen 4 otherwise sets none: it keeps guessing as chats join until they
    /// need the guesser's memory, and on a Mac then turns the guessing off for a plan that answers
    /// up to 16 at once. Another hybrid model (Qwen 3.5/3.6) answers at most 8. `--set
    /// max_batch_seqs` wins over it.
    // `--help` prints this text as written: keep the defaults' numbers in step with
    // SERVE_DRAFTER_SEATS and the engine's hybrid slot caps.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub seats: Option<u32>,
    /// Retry smaller manually chosen contexts down to 32,768 on memory refusal.
    /// The actual window is printed and advertised by /v1/models.
    #[arg(long)]
    pub fit_context: bool,
    /// Startup knob assignment, repeatable.
    #[arg(long = "set")]
    pub set: Vec<String>,
    /// Adaptive mode, on a Mac only for now: hold Larch's memory to what the other apps on this machine leave, as they
    /// are when the model loads, so switching to them stays quick. It answers one chat at once
    /// unless `--seats` says otherwise, grows the context to at most 32,768 tokens, and on a Mac
    /// keeps part of an MoE's experts on the SSD where they do not all fit, at the cost of speed.
    /// It follows them, as the app does, until `POST /api/memory-plan` asks for another plan. Off by default.
    #[arg(long)]
    pub adaptive: bool,
}

/// The `max_batch_seqs` serve sets, None where it leaves the knob to `--set` or its default:
/// `--set max_batch_seqs` (`set`) wins, then `--seats` (`asked`); else, unless LARCH_SERVE_SEATS=0
/// (`env_off`), one seat for a manually selected long context, then [`SERVE_DRAFTER_SEATS`]
/// with a drafter beside the model (`drafter`) that is not Qwen
/// 4 (`qwen4`). Qwen 4 keeps the knob's default 16 unasked, with its own MTP block or none (no
/// drafter file fits it): the automatic plan keeps the block beside one chat's state where it
/// costs a chat, and on a Mac the engine switches it off once more chats need its memory (KV, or
/// a chat waiting for the one seat it left) for a plan that pays for 16 state slots, as asked
/// seats do (the engine's crowd plan). Asked at load, 16 seats left that plan no room for
/// the MTP block on the 24 GB M5 with m18 (13 Dec: it loaded none), so one chat (one Claude Code
/// session) lost its guessing to slots it never used.
fn serve_seats(
    asked: Option<u32>,
    set: bool,
    drafter: bool,
    qwen4: bool,
    env_off: bool,
    long_context: bool,
) -> Option<u32> {
    match (set, asked) {
        (true, _) => None,
        (false, Some(n)) => Some(n),
        (false, None) if env_off => None,
        (false, None) if long_context => Some(1),
        (false, None) if qwen4 => None,
        (false, None) => drafter.then_some(SERVE_DRAFTER_SEATS),
    }
}

/// The last explicit window and its override index. Validate every occurrence before loading,
/// so a memory fallback cannot hide an invalid earlier assignment.
fn manual_context(load: &LoadOptions) -> Result<Option<(usize, u32)>> {
    let knob = crate::knob::spec("max_context")?;
    let mut chosen = None;
    for (i, &(id, value)) in load.knob_overrides.iter().enumerate() {
        if id == knob_id::MAX_CONTEXT {
            ensure!(
                (knob.min..=knob.max).contains(&value) && value.fract() == 0.0,
                "--set max_context must be a whole number from {} to {}",
                knob.min,
                knob.max
            );
            chosen = Some((i, value as u32));
        }
    }
    Ok(chosen)
}

/// Keep explicit windows strict unless the caller opts in to a memory-only retry. Retrying the
/// whole load lets the weight placement and drafter plan account for the smaller window too.
fn load_for_context<T>(
    mut load: LoadOptions,
    manual: Option<(usize, u32)>,
    fit_context: bool,
    mut start: impl FnMut(LoadOptions) -> Result<T, crate::LoadError>,
    err: &mut impl Write,
) -> Result<T> {
    let Some((index, mut context)) = manual else {
        ensure!(!fit_context, "--fit-context requires --set max_context=N");
        return Ok(start(load)?);
    };
    let requested = context;
    let mut previous_need = None;
    loop {
        match start(load.clone()) {
            Ok(model) => return Ok(model),
            Err(e @ crate::LoadError::DoesNotFit { need, .. }) => {
                // Match the app's load_fitting stop rule: if halving did not change the memory
                // required, another full load is unlikely to help (weights, scratch or clamp).
                let reason = if previous_need == Some(need) {
                    Some(
                        "Reducing the context did not reduce the memory required. Free device memory or use a smaller model or quant.",
                    )
                } else if context <= SERVE_CONTEXT {
                    Some(
                        "No further context fallback is available. Lower --set max_context, omit it for Auto, or use a smaller model or quant.",
                    )
                } else if !fit_context {
                    Some(
                        "Lower --set max_context, omit it for Auto, or use --fit-context to retry smaller windows.",
                    )
                } else {
                    None
                };
                if let Some(reason) = reason {
                    return Err(e).with_context(|| {
                        format!(
                            "Cannot fit a {context}-token context (requested {requested}). {reason}"
                        )
                    });
                }
                previous_need = Some(need);
                let smaller = (context / 2).max(SERVE_CONTEXT);
                writeln!(
                    err,
                    "larch: WARNING: {context}-token context does not fit ({e}); retrying {smaller} tokens"
                )?;
                context = smaller;
                load.knob_overrides[index].1 = f64::from(context);
            }
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("Cannot load at {context} context tokens (requested {requested})")
                });
            }
        }
    }
}

/// Show the effective window before Ready, including when the model's own limit clamps it.
fn report_context(err: &mut impl Write, requested: Option<u32>, actual: u32) -> io::Result<()> {
    match requested {
        Some(n) if n != actual => writeln!(
            err,
            "larch: WARNING: context fallback: requested {n} tokens; serving {actual} tokens instead (model or memory limit)"
        ),
        Some(n) => writeln!(err, "larch: requested {n} context tokens; serving {actual}"),
        None => writeln!(err, "larch: automatic context: serving {actual} tokens"),
    }
}

/// Loads the model, then serves until the process is stopped.
pub fn run(opts: Options, err: &mut impl Write) -> Result<()> {
    // As the app does (mmproj_beside): the vision ops are not checked on Metal yet.
    // ponytail: lift once Metal vision parity against llama.cpp passes.
    ensure!(
        !(cfg!(target_os = "macos") && opts.mmproj.is_some()),
        "--mmproj: images are not supported on Mac yet"
    );
    // Elsewhere Larch cannot read what the other apps hold: it would only answer one chat at a time.
    ensure!(
        cfg!(target_os = "macos") || !opts.adaptive,
        "--adaptive: {}",
        larch_engine::MAC_ONLY
    );
    let key = env::var("LARCH_API_KEY").ok().filter(|k| !k.is_empty());
    // Checked before the weights load, so a bad --host fails fast under the supervisor.
    let reachable = (opts.host.as_str(), opts.port)
        .to_socket_addrs()
        .with_context(|| format!("--host {}", opts.host))?
        .any(|a| !a.ip().is_loopback());
    ensure!(
        key.is_some() || !reachable,
        "--host {} is reachable from other machines: set LARCH_API_KEY first",
        opts.host
    );
    let model = crate::find_model(&opts.model)?;
    if model != opts.model {
        writeln!(
            err,
            "larch: {} is {}",
            opts.model.display(),
            model.display()
        )?;
    }
    let name = served_name(&opts.model, &model, opts.name.as_deref());
    let device = match opts.cpu {
        true => larch_kernels::CPU,
        // Named, so a machine with no GPU is told about --cpu: the CPU is too slow to serve unasked.
        false => crate::chat::gpu(Some(opts.device.unwrap_or(0)))?,
    };
    // The facade keeps only the compiled template; the XML body is read off its source.
    let file = File::open(&model).with_context(|| model.display().to_string())?;
    let gguf = Gguf::read(BufReader::new(&file), file.metadata()?.len())?;
    let template = gguf.get("tokenizer.chat_template").and_then(|t| t.as_str());
    let xml = template.is_some_and(toolcall::xml_body);
    let qwen4 = ModelConfig::from_gguf(&gguf).is_ok_and(|c| c.arch == Arch::Qwen4);
    let arch = gguf.get("general.architecture").and_then(|a| a.as_str());
    let experts = arch.is_some_and(|a| gguf.get(&format!("{a}.expert_count")).is_some());
    drop(gguf);
    // Read from while it answers, a slow disk would hold every answer up (`crate::slow_disk`).
    let adaptive = opts.adaptive && !(experts && crate::slow_disk(&model));
    if opts.adaptive && !adaptive {
        writeln!(
            err,
            "larch: WARNING: {} is on a disk too slow to run it with less memory: --adaptive is off",
            model.display()
        )?;
    }
    let mut load = LoadOptions::new(model, device);
    load.mmproj = opts.mmproj;
    load.on_fault = larch_engine::OnFault::Exit;
    load.knob_overrides = opts
        .set
        .iter()
        .map(|s| crate::knob::assignment(s))
        .collect::<Result<_>>()?;
    let manual = manual_context(&load)?;
    ensure!(
        !opts.fit_context || manual.is_some(),
        "--fit-context requires --set max_context=N"
    );
    // Conversations share their system prompt and tools through the prefix cache, so serve turns
    // it on at the engine's cap (the whole pool); LARCH_PREFIX_CACHE_BLOCKS still sets it.
    if !env::var("LARCH_PREFIX_CACHE_BLOCKS").is_ok_and(|v| v.parse::<usize>().is_ok()) {
        load.prefix_cache_blocks = usize::MAX;
    }
    // Agent clients send 10-20k tokens before the conversation starts (Claude Code's first
    // request is ~12k), past the engine's 8,192. Without `--set max_context`, serve leaves the
    // context to the load: it places the weights for SERVE_CONTEXT, grows the context to the
    // model's own with the memory left, and halves down to the engine's default where even
    // SERVE_CONTEXT does not fit.
    if manual.is_none() {
        load.context_floor = Some(load.max_context);
        load.max_context = SERVE_CONTEXT.max(load.max_context);
    }
    // Agents resend their whole conversation every turn, so what serve keeps of them is its KV
    // pool: it takes the documents plan's share of what the headroom leaves (`--set
    // kv_pool_fraction` still sets it). At 0.85 the 35B MoE on a 24 GB Mac left 121 MB of the
    // pool's room unused while four agents' turns lost their history (29 Nov 2026).
    load.kv_pool_fraction = larch_engine::DOC_POOL_FRACTION;
    // Agents take turns, so the pool is short of the waiting ones while others run: their KV moves
    // to disk instead of going, and comes back for their next turn. A running one that has to give
    // way moves there too, and goes on where it stopped. On a 24 GB Mac four agents' KV past the
    // pool is about 1 GB; one 1M-token chat on the 35B is about 20 GB.
    crate::set_kv_spill(&mut load, larch_fetch::data_dir().ok().as_deref());
    // On a Mac the pool's pages are 8-bit (`crate::set_kv_dtype`): the same memory holds about 1.9x
    // the tokens, so the drafter below seats 4 chats where 16-bit pages seated 2 (+9.7% at 16
    // conversations and +16.6% at 4 chats on the 24 GB M5, 10 Dec). LARCH_KV_DTYPE=f16 keeps 16-bit.
    crate::set_kv_dtype(&mut load);
    // On a Mac (elsewhere with LARCH_DRAFTER_BESIDE=1) a DFlash drafter beside the model guesses
    // for as many chats as memory allows (`crate::set_drafter_beside`), and with it serve answers
    // eight chats at once unless `--seats` or `--set max_batch_seqs` says otherwise, and the
    // drafter's plan keeps the draft seats that fit beside them (4 on the 24 GB M5 with q36, as
    // with four seats). There, plain serve at 16 conversations (11 Dec, back to back 8 4 8) ran
    // 155.2 and 156.9 tok/s at eight seats against 146.6 at four (+6.5%): first token after 10.9 s
    // against 17.7, each turn done in 20.6 s against 23.0, but 39-41 ms between tokens against 25.
    // One chat ran 80.4 tok/s at eight seats against 79.1 at four. `--seats` serves a chat that
    // wants its tokens faster. Without a seat count the knob's default 16 gave 4 chats 8 state
    // slots and 2 draft seats (9 Dec: 99.7-101.6 tok/s against 110.7-110.9 at four seats). Qwen 4
    // sets no seat count with or without a drafter (serve_seats): its own MTP block guesses for one
    // chat where the automatic plan keeps it (no drafter file fits Qwen 4:
    // `larch_model::DraftShape::fits`), and more chats needing its memory switch that off for 16
    // state slots.
    // A manually selected long window defaults to one seat, unless explicitly overridden.
    // LARCH_SERVE_SEATS=0 keeps the knob's default.
    // ponytail: eight is one 24 GB Mac's measurement (q36, 16 conversations); revisit when a 16 GB
    // or 64 GB Mac shows another count winning there.
    let drafter = crate::set_drafter_beside(&mut load);
    if let Some(drafter) = &drafter {
        writeln!(err, "larch: drafter {}", drafter.display())?;
    }
    let seats_set = (load.knob_overrides.iter()).any(|(k, _)| *k == knob_id::MAX_BATCH_SEQS);
    let env_off = env::var("LARCH_SERVE_SEATS").is_ok_and(|v| v == "0");
    // Adaptive mode's pool holds only what its seats fill, so it defaults to one, as a long context.
    let long_context = adaptive || manual.is_some_and(|(_, n)| n > SERVE_CONTEXT);
    if adaptive {
        load.adaptive = Some(larch_engine::MemoryPlan::Behind);
    }
    if let Some(n) = serve_seats(
        opts.seats,
        seats_set,
        drafter.is_some(),
        qwen4,
        env_off,
        long_context,
    ) {
        load.knob_overrides
            .push((knob_id::MAX_BATCH_SEQS, f64::from(n)));
    }
    // An agent waits on its whole next turn, so a new prompt runs at once beside the others'
    // replies rather than in paced pieces: on a 24 GB Mac four agents' first-token p50 fell from
    // 9.3 s to 3.5 s and the replay's wall time by 11 % (29 Nov 2026). LARCH_DECODE_SHARE still
    // chooses.
    load.decode_share = Some(0.0);
    // Bound before the weights load, so a taken port fails at once: under the supervisor a bind
    // that failed after the load would reload the whole model on every restart.
    let listener = TcpListener::bind((opts.host.as_str(), opts.port)).map_err(|e| {
        let addr = format!("{}:{}", opts.host, opts.port);
        match e.kind() {
            io::ErrorKind::AddrInUse => anyhow!(
                "{addr} is in use (another larch serve, or another server): stop it or pass --port"
            ),
            _ => anyhow::Error::new(e).context(format!("listening on {addr}")),
        }
    })?;
    // The weights can take a minute to read; say what is happening until the ready line.
    writeln!(err, "larch: loading {}", load.model.display())?;
    let larch = load_for_context(load, manual, opts.fit_context, Larch::load, err)?;
    let rejected: Vec<_> = larch
        .rejected_overrides()
        .iter()
        .map(|(knob, value, reason)| {
            let name = larch_records::knob_spec(*knob).map_or("?", |k| k.name.as_str());
            format!("--set {name}={value} rejected: {reason:?}")
        })
        .collect();
    ensure!(rejected.is_empty(), "{}", rejected.join("; "));
    let actual = larch.deployment().ctx_max;
    report_context(err, manual.map(|(_, requested)| requested), actual)?;
    writeln!(
        err,
        "serving {name} on http://{}/v1 with a {actual}-token context (--set max_context changes it)",
        listener.local_addr()?
    )?;
    let follower = (adaptive.then(|| Follower::start(larch.clone())))
        .transpose()
        .context("starting adaptive mode")?;
    let server = Server {
        follower,
        xml,
        tool_grammar: opts.tool_grammar,
        thinking: opts.thinking.as_deref().map(|t| t == "on"),
        ..Server::new(larch, name, key, opts.tool_format.as_deref())
    };
    // Launch redirects stderr to a log after Ready. Keep all startup notices above this marker.
    writeln!(err, "{}", crate::supervise::READY_LINE)?;
    err.flush()?;
    serve(&server, listener);
    Ok(())
}

/// The name `/v1/models` lists for `-m model`, found at `path`: `name` (`--name`) when given, else
/// the file name without `.gguf`, however `-m` named the file; but an Ollama model, whose file
/// name is a hash, by the name it was found by.
pub(crate) fn served_name(model: &Path, path: &Path, name: Option<&str>) -> String {
    let text = |s: &std::ffi::OsStr| s.to_string_lossy().into_owned();
    let stem = path.file_stem().map_or_else(|| "larch".into(), text);
    let typed = model.to_string_lossy();
    let file = path.file_name().map(text).unwrap_or_default();
    match name {
        Some(name) => name.to_owned(),
        None if model != path
            && !typed.eq_ignore_ascii_case(&stem)
            && !typed.eq_ignore_ascii_case(&file) =>
        {
            typed.into_owned()
        }
        None => stem,
    }
}

/// A request's tools as [`Server::tools`] settles them: the tools its calls may name, how those
/// calls are read, the grammar that holds the answer, and whether that grammar is Auto's, which
/// [`Server::generate`] drops past the size limit.
type Tools = (Vec<Value>, Option<Calls>, Option<Grammar>, bool);

/// How an answer's tool calls are read.
#[derive(Clone, Copy)]
struct Calls {
    family: Family,
    /// The client takes one call a turn (OpenAI's `parallel_tool_calls: false`, Anthropic's
    /// `disable_parallel_tool_use`): the first is kept.
    one: bool,
    /// [`Server::xml`]: a value may be one of Python's literals.
    xml: bool,
}

/// What every connection reads: the engine, the name `/v1/models` lists and the key requests need.
struct Server {
    larch: Larch,
    name: String,
    key: Option<String>,
    /// The loaded model's tool-call format; `None` refuses requests with tools.
    family: Option<Family>,
    /// The chat template writes calls in the XML body ([`toolcall::xml_body`]).
    xml: bool,
    /// `--tool-grammar`: an Auto call is held to its schema in the JSON body too.
    tool_grammar: bool,
    /// The template thinks by default: it renders differently with thinking off. A forced call
    /// then arms after `</think>`, and a JSON answer renders with thinking off (not on Inkling 2:
    /// [`Server::thinking_for`]).
    thinks: bool,
    /// `--thinking`: whether a request that does not choose thinks.
    thinking: Option<bool>,
    /// Start time in seconds: `created` in responses, and in ids so they differ across restarts.
    started: u64,
    watch: Mutex<Watch>,
    /// `--adaptive`: sizes the model as the other apps need more or less memory.
    follower: Option<Arc<Follower>>,
    /// The conversations whose KV (and a hybrid model's state) the engine keeps between requests.
    convs: Mutex<Convs>,
}

impl Server {
    fn new(larch: Larch, name: String, key: Option<String>, tool_format: Option<&str>) -> Self {
        let family = toolcall::family_for(larch.deployment().arch.as_str(), tool_format);
        let probe = [ToolMessage {
            role: "user".into(),
            content: "hi".into(),
            ..ToolMessage::default()
        }];
        let render = |thinking| larch.runtime.encode_messages(&probe, &[], thinking).ok();
        let thinks = matches!((render(None), render(Some(false))), (Some(a), Some(b)) if a != b);
        let started = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let watch = Mutex::new(Watch {
            reader: larch.telemetry().reader(ReadFrom::Oldest),
            spans: VecDeque::new(),
            engine: None,
            device: None,
            reclaimed: 0,
            cache: None,
        });
        Self {
            larch,
            name,
            key,
            family,
            xml: false,
            tool_grammar: false,
            thinks,
            thinking: None,
            started,
            watch,
            follower: None,
            convs: Mutex::default(),
        }
    }

    /// A response id for the engine's request `id`.
    fn id(&self, prefix: &str, id: u64) -> String {
        format!("{prefix}{:x}{id}", self.started)
    }

    /// The id of call `i` in request `id`: nine hex digits, the only length Mistral's template takes
    /// back, hashed so ids from other requests and restarts differ.
    fn call_id(&self, id: u64, i: usize) -> String {
        let mut h = DefaultHasher::new();
        (self.started, id, i).hash(&mut h);
        format!("{:09x}", h.finish() >> 28)
    }

    /// The tools to render, the format their calls are read in (none for `tool_choice` none, `mode`
    /// None, or a JSON answer) and the grammar: the JSON answer's `schema`, the call `mode` forces,
    /// or under Auto an XML-body call, which would otherwise come back malformed. `one` keeps the
    /// answer's first call only.
    fn tools(
        &self,
        tools: Vec<Value>,
        mode: Option<Mode>,
        schema: Option<&Value>,
        thinking: Option<bool>,
        one: bool,
    ) -> Result<Tools, Fail> {
        // Clients send null for a tool without parameters or a description, which neither the
        // templates nor the grammar take.
        let tools: Vec<Value> = (tools.into_iter())
            .map(|mut t| {
                if let Some(f) = t["function"].as_object_mut() {
                    let null = |v: &&mut Value| v.is_null();
                    if let Some(p) = f.get_mut("parameters").filter(null) {
                        *p = json!({"type": "object", "properties": {}});
                    }
                    if let Some(d) = f.get_mut("description").filter(null) {
                        *d = "".into();
                    }
                }
                t
            })
            .collect();
        let forced = mode.as_ref().is_some_and(|m| *m != Mode::Auto);
        if forced && schema.is_some() {
            return Err(bad(
                "a forced tool call and a JSON answer cannot share a reply: one grammar per request",
            ));
        }
        if let Some(Mode::Named(n)) = &mode
            && !tools.iter().any(|t| t["function"]["name"] == n.as_str())
        {
            return Err(bad(format!("tool_choice names {n}, which is not in tools")));
        }
        let (tools, family) = match mode {
            None => (Vec::new(), None),
            Some(_) if forced && tools.is_empty() => {
                return Err(bad("tool_choice forces a call, but there are no tools"));
            }
            Some(_) if tools.is_empty() => (tools, None),
            Some(_) => match self.family {
                Some(family) => (tools, Some(family)),
                None => {
                    return Err(bad(format!(
                        "a {} model has no tool-call format larch reads",
                        self.larch.deployment().arch
                    )));
                }
            },
        };
        let grammar = match (schema, mode, family) {
            (Some(schema), ..) => Some(Grammar {
                trigger: None,
                pattern: json_schema_regex(schema)?,
            }),
            (None, Some(mode), Some(family)) if forced => {
                Some(toolcall::grammar(family, &tools, self.xml, mode)?)
            }
            // Auto keeps XML-body calls well-formed, and JSON-body ones under --tool-grammar, so a
            // schema without a regex leaves the request as it ran before.
            (None, Some(Mode::Auto), Some(family)) if self.xml || self.tool_grammar => {
                match toolcall::offered(family, &tools, self.xml) {
                    Ok(g) => Some(g),
                    Err(e) => {
                        eprintln!("serve: tool calls run without the grammar: {e}");
                        None
                    }
                }
            }
            _ => None,
        };
        let auto = !forced && schema.is_none() && grammar.is_some();
        // An untriggered call would forbid the think block, so it follows it (IR-07b's trigger). A
        // JSON answer stays untriggered, as a triggered grammar re-arms to free text after it: its
        // prompt renders with thinking off instead. Inkling 2 thinks in a message of its own,
        // which `</think>` never ends: its call, as its JSON answer, is held from the first token
        // whatever its effort ([`Server::thinking_for`]).
        let grammar = grammar.map(|mut g| {
            if forced
                && self.thinks
                && thinking != Some(false)
                && self.family != Some(Family::Inkling)
            {
                g.trigger = Some("</think>".into());
            }
            g
        });
        let xml = self.xml;
        let calls = (family.filter(|_| schema.is_none())).map(|family| Calls { family, one, xml });
        Ok((tools, calls, grammar, auto))
    }

    /// Starts `p` on the prompt in the session of the conversation it continues, so the engine
    /// resumes its kept KV and a hybrid model's state (see [`Convs`]). Its `history` is the length
    /// of the chat history the conversation's next request repeats (`Request::history_end`), 0
    /// when that is not known. An Auto grammar (`auto`) past the DFA limit drops, as a schema
    /// without a regex does, so a client with a long tool list still gets answers.
    fn generate(
        &self,
        prompt: Rendered,
        p: GenParams,
        auto: bool,
    ) -> Result<TextStream, EngineError> {
        let Rendered {
            tokens,
            history,
            images,
        } = prompt;
        // ponytail: a pattern past the limit compiles up to it again on every request; remember
        // refused patterns when a long tool list shows in request times.
        let retry = |submit: &dyn Fn(Vec<u32>, GenParams) -> Result<TextStream, EngineError>,
                     tokens: Vec<u32>,
                     p: GenParams| {
            let again = auto.then(|| (tokens.clone(), p.clone()));
            match (submit(tokens, p), again) {
                (Err(EngineError::InvalidRequest(invalid::GRAMMAR_SIZE)), Some((tokens, p))) => {
                    eprintln!(
                        "serve: tool calls run without the grammar: {}",
                        GrammarError::TooLarge
                    );
                    submit(tokens, GenParams { grammar: None, ..p })
                }
                (r, _) => r,
            }
        };
        // ponytail: a prompt with images runs outside any kept conversation, so on a hybrid model
        // each such turn prefills whole; give it a session when image-heavy agents show that.
        if !images.is_empty() {
            return retry(
                &|tokens, p| self.larch.generate_images(tokens, images.clone(), p),
                tokens,
                p,
            );
        }
        // Reserved under the lock, submitted outside it: a grammar compile must not hold up
        // every other request's start.
        let session =
            (self.convs.lock().unwrap_or_else(PoisonError::into_inner)).pick(&self.larch, &tokens);
        let end = match history as usize {
            0 => tokens.len(),
            n => n.min(tokens.len()),
        };
        let kept = (session.id(), tokens[..end].to_vec(), history == 0);
        let r = retry(
            &|tokens, p| session.generate_tokens(tokens, history, p),
            tokens,
            p,
        );
        (self.convs.lock().unwrap_or_else(PoisonError::into_inner))
            .done(&session, r.is_ok().then_some(kept));
        r
    }

    /// The template's `enable_thinking` for a request that `asked` for thinking or not: a JSON
    /// answer renders with thinking off (its grammar holds from the first token), and a template
    /// that renders the same either way gets the default. Inkling 2 keeps what it asks: its effort
    /// sits before the whole chat, so a request that switched it would read the chat again from
    /// its first token, and its JSON answer and forced call are held from the first token to a
    /// message that is not a thinking one ([`Server::tools`], `Runtime::framed`).
    fn thinking_for(&self, asked: Option<bool>, json: bool) -> Option<bool> {
        match self.thinks {
            true if json && self.family != Some(Family::Inkling) => Some(false),
            true => asked,
            false => None,
        }
    }

    /// Whether the reasoning a client sends back goes into the prompt, in Qwen's `<think>` block
    /// before the assistant's text ([`thought_before`]). Inkling 2's template renders that text as an answer
    /// message, as its thinking is a message of its own, so its reasoning items are dropped.
    fn replays_reasoning(&self) -> bool {
        self.thinks && self.family != Some(Family::Inkling)
    }

    /// What a request that lists `tools` reads its history against.
    fn history<'a>(&self, tools: &'a [Value]) -> History<'a> {
        History {
            sees: self.larch.runtime.engine.vision().is_some(),
            thinks: self.replays_reasoning(),
            tools,
        }
    }

    /// Whether a request rendered with `thinking` thinks, so its think blocks can stream back.
    fn shows(&self, thinking: Option<bool>) -> bool {
        self.thinks && thinking != Some(false)
    }
}

/// The conversations [`Convs`] keeps an engine session for: past it, raw prompts kept whole go
/// first ([`Conv::whole`]), then short ones (an agent's one-shot side requests, such as a command
/// check or a title), then the least recently used. Each keeps its host-side history; its KV and
/// a hybrid model's state stay in the engine's pool and state slots (a state whose slot another
/// needs moves to host memory), which the engine reclaims least recently parked first, a
/// conversation awaiting its tool results last, when it needs the room. States moved to host
/// memory stay within the engine's `SPILL_BYTES` (2 GiB) whatever the count: about 32 of m13's
/// (roughly 64 MB each, an estimate from its shapes), so 32 conversations may fill it where 16
/// held half; past it a state goes to the disk budget, or goes.
const CONVERSATIONS: usize = 32;
/// A conversation this short costs about two seconds of prefill to read again on a 35B MoE on the
/// 24 GB M5 (less on a faster GPU), so it goes before a longer one, which is a main agent or a
/// sub-agent under way: in a replay of two main agents with three sub-agents each, dropping by turn
/// count instead dropped the second wave's sub-agents after their first answer, and they read
/// 54,906 tokens again (6 Dec 2026). This favors agents: a person's short chat through an OpenAI
/// client goes before a stale long agent conversation, however recent the chat.
const SHORT_CONVERSATION: usize = 2_048;

/// A conversation's engine session and the prompt history its kept KV holds.
struct Conv {
    session: Arc<Session>,
    /// The session ID `history` was submitted under: a cancelled or failed turn releases its KV
    /// and rotates the ID, and then the history no longer stands for anything kept.
    id: u64,
    /// Its last prompt up to the history end: what this conversation's next request starts with.
    history: Vec<u32>,
    /// `history` is its last prompt whole, with no chat history end known (a raw completion whose
    /// prompt ends in no generation prompt): such a conversation goes first past the cap.
    whole: bool,
    used: u64,
    /// Picked by a request that has not submitted yet.
    reserved: bool,
}

/// Agent clients are stateless: each request resends the whole conversation. The engine shares
/// KV across requests through its prefix cache, but that keeps whole blocks in at most half the
/// pool, and a hybrid model's recurrent state cannot be cut back to a shared prefix, so a
/// conversation resumes from a kept session parked where the next prompt goes on
/// (`Request::history_end`), which keeps its whole history until the pool needs the room. Each
/// request runs in the session of the conversation whose history its prompt repeats, token for
/// token, and a prompt that repeats none starts a new one. A busy conversation is never picked, so
/// parallel agents keep their own. A conversation that goes past [`CONVERSATIONS`] releases its
/// session, which withdraws the prefix entries it published; the others keep their parked KV.
#[derive(Default)]
struct Convs {
    list: Vec<Conv>,
    clock: u64,
    /// Requests whose prompt repeated no kept conversation, so started one.
    started: u64,
}

impl Convs {
    /// The session of the conversation `prompt` continues, or of a new one, reserved until
    /// [`Server::generate`] has submitted on it.
    // ponytail: a side request that extends the main conversation's history takes its session, so
    // on a hybrid model the main line's next request re-prefills; fork sessions when a measured
    // agent shows it.
    fn pick(&mut self, larch: &Larch, prompt: &[u32]) -> Arc<Session> {
        let free = |c: &Conv| !c.reserved && !c.session.busy();
        // The longest such history: a shorter one is an older fork of the same conversation.
        let at = (0..self.list.len())
            .filter(|&i| {
                let c = &self.list[i];
                free(c)
                    && c.session.id() == c.id
                    && c.history.len() < prompt.len()
                    && prompt.starts_with(&c.history)
            })
            .max_by_key(|&i| self.list[i].history.len());
        let at = at.unwrap_or_else(|| {
            let shared = |c: &Conv| {
                c.history
                    .iter()
                    .zip(prompt)
                    .take_while(|(a, b)| a == b)
                    .count()
            };
            let (shared, of) = (self.list.iter().filter(|c| free(c)))
                .map(|c| (shared(c), c.history.len()))
                .max()
                .unwrap_or_default();
            eprintln!(
                "serve: a {}-token prompt starts a conversation; the closest kept one shares \
                 {shared} of its {of} tokens",
                prompt.len()
            );
            // Its client resends the whole conversation: a cancelled or past-the-cap
            // conversation's release leaves the chains its answered turns share.
            let mut session = larch.session(SessionOptions::default());
            session.shares_prefix = true;
            self.started += 1;
            self.list.push(Conv {
                session: Arc::new(session),
                id: 0,
                history: Vec::new(),
                whole: false,
                used: 0,
                reserved: false,
            });
            self.list.len() - 1
        });
        self.list[at].reserved = true;
        self.list[at].session.clone()
    }

    /// Ends `session`'s reservation: `kept` is the session ID and history a successful submit
    /// left, and whether that history is the prompt whole with no chat history end known
    /// ([`Conv::whole`]); `None` after a failed one.
    fn done(&mut self, session: &Arc<Session>, kept: Option<(u64, Vec<u32>, bool)>) {
        self.clock += 1;
        let at = (self.list.iter())
            .position(|c| Arc::ptr_eq(&c.session, session))
            .expect("a reserved conversation stays listed");
        let c = &mut self.list[at];
        c.reserved = false;
        match kept {
            Some((id, history, whole)) => {
                (c.id, c.history, c.whole, c.used) = (id, history, whole, self.clock);
            }
            // A failed submit leaves the KV as it was; a conversation it opened goes again, so a
            // rejected request never retires a kept one.
            None if c.used == 0 => drop(self.list.swap_remove(at)),
            None => {}
        }
        self.prune();
    }

    /// Past the cap after a burst of parallel requests, the idle ones go: those kept whole first
    /// ([`Conv::whole`]), so a run of one-shot raw completions leaves the chats that go on their
    /// parked KV, then short ones, so a main agent waiting out its sub-agents' side requests keeps
    /// its history, then the oldest.
    /// Run after each submit, and every second ([`serve`]): a burst's turns may all still run at
    /// their last submit, and no later request may come.
    fn prune(&mut self) {
        // ponytail: a conversation awaiting its tool results is not told apart here; the engine
        // reclaims its parked KV last. Track it here if a measured agent loses one to the cap.
        let idle = |c: &Conv| !c.reserved && !c.session.busy();
        // Raw prompts kept whole still running, and new conversations not yet told apart, go over
        // the cap for now: they give way once they end, and an idle chat does not go for them.
        let pending = (self.list.iter())
            .filter(|c| !idle(c) && (c.whole || c.used == 0))
            .count();
        while self.list.len() > CONVERSATIONS
            && let Some(old) = (0..self.list.len())
                .filter(|&i| idle(&self.list[i]))
                .filter(|&i| self.list[i].whole || self.list.len() > CONVERSATIONS + pending)
                .min_by_key(|&i| {
                    let c = &self.list[i];
                    (!c.whole, c.history.len() > SHORT_CONVERSATION, c.used)
                })
        {
            self.list.swap_remove(old);
        }
    }
}

/// Answers every connection on its own thread, for as long as the process runs.
fn serve(server: &Server, listener: TcpListener) {
    // ponytail: one thread per connection, uncapped, so a client trickling its request holds one
    // for up to TIMEOUT a byte; cap them when a deployment binds beyond a trusted network.
    thread::scope(|s| {
        // Read every second, so a busy engine's ring never laps the status's half hour, and every
        // trial gait finishes reaches the ledger (one lasts at least BASELINE's minute).
        s.spawn(|| {
            loop {
                server.poll(&mut server.watch());
                (server.convs.lock().unwrap_or_else(PoisonError::into_inner)).prune();
                server.poll_cache();
                thread::sleep(Duration::from_secs(1));
            }
        });
        for conn in listener.incoming() {
            // A failed accept is that client's connection gone; the next one is unaffected.
            let Ok(conn) = conn else { continue };
            s.spawn(move || {
                // An I/O error is the client leaving: drive cancelled its request, and there is no
                // one left to answer.
                let _ = handle(server, conn);
            });
        }
    });
}

/// Which API's error shape a route answers in.
#[derive(Clone, Copy)]
enum Api {
    OpenAi,
    Anthropic,
}

/// A request that ends in an error response, or a client that left.
enum Fail {
    Status(u16, String),
    Io(io::Error),
}

impl From<io::Error> for Fail {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<GrammarError> for Fail {
    fn from(e: GrammarError) -> Self {
        bad(e.to_string())
    }
}

impl From<EngineError> for Fail {
    fn from(e: EngineError) -> Self {
        let (status, message) = engine_status(e);
        Self::Status(status, message)
    }
}

/// Anthropic's words for a prompt past the window, which Claude Code and Hermes compact their
/// conversation on.
const TOO_LONG: &str = "prompt is too long: ";

/// OpenAI's code for a prompt past the window where `message` is one: Codex compacts on the code
/// alone and never reads the message.
fn overflow_code(message: &str) -> Option<&'static str> {
    message
        .starts_with(TOO_LONG)
        .then_some("context_length_exceeded")
}

/// The HTTP status and the client's message for an engine error.
fn engine_status(e: EngineError) -> (u16, String) {
    let status = match e {
        EngineError::InvalidRequest(_) | EngineError::PromptTooLong { .. } => 400,
        EngineError::Overloaded { .. } => 429,
        EngineError::NotReady(_) => 503,
        _ => 500,
    };
    let message = match e {
        EngineError::PromptTooLong { tokens, limit } => {
            format!("{TOO_LONG}{tokens} tokens > {limit} maximum")
        }
        EngineError::InvalidRequest(invalid::CHAT_TEMPLATE) => {
            "the model's chat template refused these messages".into()
        }
        EngineError::InvalidRequest(invalid::EMPTY_PROMPT | invalid::NO_TOKENS) => {
            "the prompt is empty".into()
        }
        EngineError::InvalidRequest(invalid::TOKEN_OUT_OF_VOCAB) => {
            "a prompt token is outside the model's vocabulary".into()
        }
        EngineError::InvalidRequest(invalid::SAMPLING) => "a sampling value is out of range".into(),
        EngineError::InvalidRequest(invalid::GRAMMAR_SIZE) => {
            format!("{}: fewer or smaller schemas", GrammarError::TooLarge)
        }
        EngineError::InvalidRequest(invalid::GRAMMAR_PATTERN) => {
            "the grammar pattern is not a regex".into()
        }
        e => e.to_string(),
    };
    (status, message)
}

fn bad(message: impl Into<String>) -> Fail {
    Fail::Status(400, message.into())
}

/// Why an answer stopped before its end.
enum Cut {
    Engine(EngineError),
    Client(io::Error),
}

impl From<Cut> for Fail {
    fn from(cut: Cut) -> Self {
        match cut {
            Cut::Engine(e) => e.into(),
            Cut::Client(e) => e.into(),
        }
    }
}

/// The request line and the headers larch reads.
#[derive(Default)]
struct Head {
    method: String,
    path: String,
    length: usize,
    chunked: bool,
    expect: bool,
    /// `Authorization: Bearer` (OpenAI) and `x-api-key` (Anthropic): a client may send both, one of
    /// them for another server.
    keys: Vec<String>,
    /// `Host` and `Origin`, which a keyless server checks against DNS rebinding and web pages.
    host: Option<String>,
    origin: Option<String>,
}

/// An authority (`name[:port]`, `[v6][:port]`) that names this machine: `localhost` or a loopback IP,
/// with a port of digits if any.
fn loopback_authority(authority: &str) -> bool {
    let (name, port) = match authority.strip_prefix('[') {
        Some(rest) => match rest.split_once(']') {
            Some((name, "")) => (name, None),
            Some((name, tail)) => match tail.strip_prefix(':') {
                Some(port) => (name, Some(port)),
                None => return false,
            },
            None => return false,
        },
        None => match authority.rsplit_once(':') {
            Some((name, port)) => (name, Some(port)),
            None => (authority, None),
        },
    };
    if port.is_some_and(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit())) {
        return false;
    }
    name.eq_ignore_ascii_case("localhost")
        || name
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Whether a keyless server takes this request. With no key the listener is loopback only
/// (startup refuses anything else), but a browser can still reach it: a web page can POST to
/// 127.0.0.1, and DNS rebinding can read the answer under a foreign host name. Both show in the
/// head, so a `Host` that is not this machine, or an `Origin` from any other site (`null`
/// included), is refused. curl and the SDKs send `Host: 127.0.0.1:<port>` and no `Origin`, so
/// they pass.
fn local_request(head: &Head) -> bool {
    let host_ok = head.host.as_deref().is_none_or(loopback_authority);
    let origin_ok = head.origin.as_deref().is_none_or(|o| {
        o.split_once("://")
            .is_some_and(|(_, authority)| loopback_authority(authority.trim_end_matches('/')))
    });
    host_ok && origin_ok
}

/// Reads the head; `None` when it is over [`MAX_HEAD`] or the client ended it early.
fn read_head(r: &mut impl BufRead) -> io::Result<Option<Head>> {
    let mut r = r.take(MAX_HEAD);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let mut head = Head {
        method: parts.next().unwrap_or_default().into(),
        path: parts
            .next()
            .unwrap_or_default()
            .split('?')
            .next()
            .unwrap_or_default()
            .into(),
        ..Head::default()
    };
    loop {
        let mut header = String::new();
        if r.read_line(&mut header)? == 0 {
            return Ok(None);
        }
        if header.trim().is_empty() {
            return Ok(Some(head));
        }
        let (name, value) = header.split_once(':').unwrap_or((&header, ""));
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "content-length" => head.length = value.parse().unwrap_or(usize::MAX),
            "transfer-encoding" => head.chunked = value.to_ascii_lowercase().contains("chunked"),
            "expect" => head.expect = value.eq_ignore_ascii_case("100-continue"),
            "authorization" => {
                // The scheme's case is the client's choice (RFC 9110).
                if let Some((scheme, key)) = value.split_once(' ')
                    && scheme.eq_ignore_ascii_case("bearer")
                {
                    head.keys.push(key.trim().into());
                }
            }
            "x-api-key" => head.keys.push(value.into()),
            "host" => head.host = Some(value.into()),
            "origin" => head.origin = Some(value.into()),
            _ => {}
        }
    }
}

/// Equal keys, compared in time that depends only on their lengths.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

fn handle(server: &Server, conn: TcpStream) -> io::Result<()> {
    conn.set_read_timeout(Some(TIMEOUT))?;
    conn.set_write_timeout(Some(TIMEOUT))?;
    // Each event goes out as one write, and at once: Nagle would hold small ones back.
    conn.set_nodelay(true)?;
    // `&TcpStream` reads and writes, so no `try_clone` duplicates the socket.
    let mut out = &conn;
    let mut reader = BufReader::new(&conn);
    let Some(head) = read_head(&mut reader)? else {
        return error(
            &mut out,
            Api::OpenAi,
            431,
            "request head too large or incomplete",
        );
    };
    // Clients differ on whether their base URL ends in /v1 (llama-server and vLLM answer both) and
    // some add a trailing slash: the routes are matched without either.
    let path = head.path.trim_end_matches('/');
    let path = path.strip_prefix("/v1").unwrap_or(path);
    let api = if path.starts_with("/messages") {
        Api::Anthropic
    } else {
        Api::OpenAi
    };
    if head.chunked {
        return error(&mut out, api, 411, "send the body with Content-Length");
    }
    if head.length > MAX_BODY {
        return error(&mut out, api, 413, "request body too large");
    }
    let route = (head.method.as_str(), path);
    // Probes hold no data and need no key. The key is checked before the body is read, so a
    // client without it never makes the server hold a body.
    let open = route == ("GET", "/health");
    let refused = match &server.key {
        Some(key) if !open && !head.keys.iter().any(|k| same(k, key)) => {
            Some((401, "missing or wrong API key"))
        }
        None if !local_request(&head) => Some((
            403,
            "a keyless server answers this machine only: Host or Origin names another site \
             (set LARCH_API_KEY to serve other clients)",
        )),
        _ => None,
    };
    if let Some((status, message)) = refused {
        // A body already on its way is drained: closing on unread bytes resets the connection,
        // and the client would lose the refusal. One waiting for 100 Continue sends none.
        if !head.expect {
            io::copy(
                &mut reader.by_ref().take(head.length as u64),
                &mut io::sink(),
            )?;
        }
        return error(&mut out, api, status, message);
    }
    if head.expect {
        out.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    // Read before any answer, even a refusal: closing on an unread body resets the connection.
    let mut body = vec![0; head.length];
    reader.read_exact(&mut body)?;
    let result = match route {
        // A browser pointed at the server, or a client's probe of its base URL.
        ("GET", "") => {
            let base = format!("http://{}", head.host.as_deref().unwrap_or("127.0.0.1"));
            let text = format!(
                "larch serve is running {}.\nOpenAI clients: base URL {base}/v1\nAnthropic \
                 clients: base URL {base}\n",
                server.name
            );
            send(&mut out, 200, "text/plain; charset=utf-8", text.as_bytes()).map_err(Fail::Io)
        }
        ("GET", "/health") => health(server, &mut out).map_err(Fail::Io),
        ("GET", "/models") => respond(&mut out, 200, &models(server)).map_err(Fail::Io),
        // OpenAI's retrieve: whatever the name, the one model this server runs.
        ("GET", p) if p.starts_with("/models/") => {
            respond(&mut out, 200, &models(server)["data"][0]).map_err(Fail::Io)
        }
        ("GET", "/api/status") => respond(&mut out, 200, &server.status()).map_err(Fail::Io),
        ("POST", "/api/memory-plan") => memory_plan(server, &body, &mut out),
        ("POST", "/chat/completions") => chat(server, &body, &conn, &mut out),
        ("POST", "/completions") => completions(server, &body, &conn, &mut out),
        ("POST", "/messages") => messages(server, &body, &conn, &mut out),
        ("POST", "/messages/count_tokens") => count_tokens(server, &body, &mut out),
        ("POST", "/responses") => responses(server, &body, &conn, &mut out),
        (method, _) => Err(Fail::Status(
            404,
            format!("no route for {method} {}", head.path),
        )),
    };
    match result {
        Ok(()) => Ok(()),
        Err(Fail::Status(status, message)) => error(&mut out, api, status, &message),
        Err(Fail::Io(e)) => Err(e),
    }
}

fn health(server: &Server, out: &mut impl Write) -> io::Result<()> {
    let state = server.larch.health().state;
    // A plan switch takes requests all along: they wait for it, seconds at most.
    let switching =
        server.larch.switching() && matches!(state, HealthState::Draining | HealthState::Loading);
    let up = switching || matches!(state, HealthState::Ready | HealthState::Degraded);
    let status = match switching {
        true => "switching".to_owned(),
        false => format!("{state:?}").to_ascii_lowercase(),
    };
    respond(out, if up { 200 } else { 503 }, &json!({"status": status}))
}

/// Adaptive mode's switch (`{"plan": "front" | "behind" | "off"}`), which an app sends as Larch
/// needs more or less memory: a reload under the plan's budget as it is now, which carries the
/// answers under way. It answers when the plan serves, with the reload's time.
fn memory_plan(server: &Server, raw: &[u8], out: &mut impl Write) -> Result<(), Fail> {
    #[derive(Deserialize)]
    struct PlanIn {
        plan: String,
    }
    let plan = match body::<PlanIn>(raw)?.plan.as_str() {
        "front" => Some(larch_engine::MemoryPlan::Front),
        "behind" => Some(larch_engine::MemoryPlan::Behind),
        "off" => None,
        other => return Err(bad(format!("plan {other:?} is not front, behind or off"))),
    };
    // Elsewhere no plan has a budget: it would load the model again and hold it to nothing.
    if plan.is_some() && cfg!(not(target_os = "macos")) {
        return Err(bad(larch_engine::MAC_ONLY));
    }
    let began = Instant::now();
    let switched = server.larch.set_memory_plan(plan);
    if let Some(f) = &server.follower {
        f.asked();
    }
    switched.map_err(|e| match e {
        EngineError::Cancelled => Fail::Status(409, "a newer memory plan replaced this one".into()),
        e => e.into(),
    })?;
    let ms = began.elapsed().as_millis() as u64;
    // As /api/status names them: the plan that runs, and the one asked for.
    let now = server.larch.memory_plan();
    let (runs, asked) = (
        now.running.plan.map(|p| p.name()),
        now.asked.map(|p| p.name()),
    );
    Ok(respond(
        out,
        200,
        &json!({"plan": runs, "asked": asked, "reload_ms": ms}),
    )?)
}

fn models(server: &Server) -> Value {
    json!({"object": "list", "data": [{
        "id": server.name, "object": "model", "created": server.started, "owned_by": "larch",
        // Clients read one name or the other: vLLM's, or the one most others use.
        "max_model_len": server.larch.deployment().ctx_max,
        "context_length": server.larch.deployment().ctx_max,
    }]})
}

/// The engine's telemetry as `/api/status` reports it: a ring reader of its own, and what it read.
struct Watch {
    reader: RingReader,
    /// Requests that ended in the last [`HISTORY_MS`], oldest first, with their end in Unix ms.
    // ponytail: every span of the half hour is kept; bucket them as they arrive past ~100 req/s.
    spans: VecDeque<(f64, RequestSpan)>,
    engine: Option<EngineSample>,
    device: Option<DeviceSample>,
    /// Parked blocks the engine has taken back for other requests since serve started, as the
    /// samples this reader saw count them: a ring that laps the reader drops some, so at least.
    reclaimed: u64,
    /// The prefix cache's counters as [`Server::poll_cache`] last read them.
    cache: Option<PrefixCacheStats>,
}

impl Watch {
    /// Takes what the ring gained since the last call, and forgets requests past the history.
    fn drain(&mut self) {
        let mut records = Vec::new();
        self.reader.drain(&mut records, usize::MAX);
        for r in records {
            match r {
                Record::RequestSpan(h, s) => {
                    // The engine samples only at the end of a step. A request that a cancel or a
                    // client's stop string ends leaves between steps, and the engine may then
                    // stay idle, so the last sample would count it until the next request. A
                    // step writes the spans it ended before its own sample, which replaces this.
                    if let Some(e) = &mut self.engine {
                        match s.t_admit_ns != 0 {
                            true => e.n_running = e.n_running.saturating_sub(1),
                            false => e.n_waiting = e.n_waiting.saturating_sub(1),
                        }
                    }
                    self.spans.push_back((h.t_wall_ns as f64 / 1e6, s));
                }
                Record::EngineSample(_, e) => {
                    self.reclaimed += u64::from(e.parked_reclaimed);
                    self.engine = Some(e);
                }
                Record::DeviceSample(_, d) => self.device = Some(d),
                _ => {}
            }
        }
        let since = now_ms() - HISTORY_MS;
        while self.spans.front().is_some_and(|(end, _)| *end < since) {
            self.spans.pop_front();
        }
    }
}

impl Server {
    fn watch(&self) -> std::sync::MutexGuard<'_, Watch> {
        self.watch.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Brings `w` up to date with the ring's new records.
    fn poll(&self, w: &mut Watch) {
        w.drain();
    }

    /// Reads the prefix cache's counters. The engine answers between two steps, so this waits for
    /// the one under way: outside the watch's lock, and not on a status request, which a monitor
    /// gives a few seconds.
    fn poll_cache(&self) {
        let cache = self.larch.prefix_cache_stats();
        self.watch().cache = cache;
    }

    /// `GET /api/status`: the deployment, its health and traffic, and the knobs in force.
    fn status(&self) -> Value {
        let now = now_ms();
        let mut watch = self.watch();
        self.poll(&mut watch);
        let reqs: Vec<_> = watch.spans.iter().map(|(end, s)| req(*end, s)).collect();
        let recent: Vec<_> = reqs
            .iter()
            .filter(|r| r.t_done_ms >= now - RECENT_MS)
            .cloned()
            .collect();
        let d = self.larch.deployment();
        let health = self.larch.health();
        let knobs = self.larch.knobs();
        let config = knobs.effective();
        let started = self
            .convs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .started;
        let memory = self.larch.memory_plan();
        let cache = watch.cache;
        // No sample before the first step: nothing has run.
        let count = |f: fn(&EngineSample) -> u64| watch.engine.as_ref().map_or(0, f);
        let mut traffic = bench::summary(&recent);
        // The summary leaves out a cancelled answer's tokens but not its time, so the rate here is
        // that of every token generated, as `throughput`'s is.
        if let Some(wall) = traffic["wall_s"].as_f64().filter(|s| *s > 0.0) {
            let tokens: u64 = recent.iter().map(|r| u64::from(r.gen_tokens)).sum();
            traffic["agg_tok_s"] = json!(tokens as f64 / wall);
        }
        json!({
            "edition": "open source",
            "version": crate::VERSION,
            "name": self.name,
            "started": self.started,
            "health": format!("{:?}", health.state).to_ascii_lowercase(),
            "restarts": health.restarts,
            "auth": self.key.is_some(),
            "tool_format": self.family.map(|f| format!("{f:?}")),
            "model": {
                "file": d.model.as_str(), "arch": d.arch.as_str(), "quant": d.quant.as_str(),
                "params_b": d.params_b, "layers": d.n_layers, "heads": d.n_heads,
                "kv_heads": d.n_kv_heads, "context": d.ctx_max, "vocab": d.vocab,
                "weights_bytes": d.weights_bytes, "backend": format!("{:?}", d.backend()),
                "device": d.device_name.as_str(), "peak_gbps": d.peak_gbps.get(),
                "kv_blocks": d.kv_pool_blocks, "max_seqs": d.fit_max_seqs,
                // The same number under a name that says what it is: `max_seqs` reads like the
                // answers that run at once (the `max_batch_seqs` knob), and other tools read it.
                "full_context_chats": d.fit_max_seqs,
            },
            "memory_plan": {
                "plan": memory.running.plan.map(|p| p.name()),
                "asked": memory.asked.map(|p| p.name()),
                "budget_bytes": memory.running.budget, "store_share": memory.running.store_share,
                "switching": memory.switching, "switched_at_ms": memory.switched_at_ms,
                "switch_ms": memory.switch_ms,
            },
            "load": {
                "running": count(|e| e.n_running.into()), "waiting": count(|e| e.n_waiting.into()),
                "parked": count(|e| e.n_parked.into()),
                "kv_util": watch.engine.and_then(|e| e.kv_util.get()),
                "preemptions": count(|e| e.tot_preemptions),
                "recomputed_tokens": count(|e| e.tot_recomputed_tokens),
                "parked_reclaimed": watch.reclaimed, "new_conversations": started,
                "prefix_cache_hits": cache.map(|c| c.hits),
                "prefix_cache_lookups": cache.map(|c| c.lookups),
                "prefix_cache_reused_tokens": cache.map(|c| c.reused_prompt_tokens),
            },
            "gpu": watch.device.map(|g| json!({
                "util": g.gpu_util.get(), "temp_c": g.temp_c.get(), "power_w": g.power_w.get(),
                "vram_used": g.vram_used_bytes.get(), "vram_total": g.vram_total_bytes.get(),
            })),
            "traffic": traffic,
            "throughput": {
                "bucket_s": BUCKET_MS / 1000.0, "end_ms": now, "tok_s": throughput(&reqs, now),
            },
            "requests": reqs.iter().rev().take(RECENT_ROWS).map(|r| json!({
                "end_ms": r.t_done_ms, "prompt": r.prompt_tokens, "cached": r.cached_tokens,
                "generated": r.gen_tokens, "ttft_ms": r.ttft_ms, "tpot_ms": r.tpot_ms,
                "e2e_ms": r.e2e_ms, "finish": r.finish_reason, "error": r.error,
            })).collect::<Vec<_>>(),
            "config_rev": config.rev,
            "knobs": knobs.registry().iter().map(|k| json!({
                "id": k.id, "name": k.name.as_str(), "value": config.values[usize::from(k.id)],
                "default": k.default, "min": k.min, "max": k.max,
                "risk": format!("{:?}", k.risk()), "activation": format!("{:?}", k.activation()),
            })).collect::<Vec<_>>(),
        })
    }
}

/// A finished request as the bench's summary reads it, in Unix ms.
fn req(end: f64, s: &RequestSpan) -> bench::Req {
    let ms = |ns: u64| ns as f64 / 1e6;
    let submit = end - ms(s.t_done_ns.saturating_sub(s.t_submit_ns));
    bench::Req {
        prompt_tokens: s.prompt_tokens,
        cached_tokens: Some(s.cached_tokens),
        gen_tokens: s.gen_tokens,
        t_submit_ms: submit,
        t_first_ms: (s.t_first_ns != 0)
            .then(|| submit + ms(s.t_first_ns.saturating_sub(s.t_submit_ns))),
        t_done_ms: end,
        finish_reason: Some(format!("{:?}", s.finish()).to_ascii_lowercase()),
        error: (s.outcome() != Outcome::Ok).then(|| format!("{:?}", s.outcome())),
        // A client that hung up cancelled its request, which is no failure.
        cancel: true,
        ..bench::Req::default()
    }
    .finish()
}

/// Generated tokens per second in each [`BUCKET_MS`] of the history, oldest first; a request's
/// tokens are spread evenly from its first token to its end.
fn throughput(reqs: &[bench::Req], now: f64) -> Vec<f64> {
    let start = now - HISTORY_MS;
    let mut tokens = vec![0.0; (HISTORY_MS / BUCKET_MS) as usize];
    for r in reqs {
        let Some(first) = r.t_first_ms else { continue };
        let span = (r.t_done_ms - first).max(1.0);
        let rate = f64::from(r.gen_tokens) / span;
        let (from, to) = ((r.t_done_ms - span).max(start), r.t_done_ms.min(now));
        if from >= to {
            continue;
        }
        let first_bucket = ((from - start) / BUCKET_MS) as usize;
        let last_bucket = ((to - start) / BUCKET_MS) as usize;
        let buckets = tokens.iter_mut().enumerate();
        for (i, slot) in buckets.take(last_bucket + 1).skip(first_bucket) {
            let lo = (start + i as f64 * BUCKET_MS).max(from);
            let hi = (start + (i + 1) as f64 * BUCKET_MS).min(to);
            *slot += (hi - lo).max(0.0) * rate;
        }
    }
    tokens.iter().map(|t| t * 1000.0 / BUCKET_MS).collect()
}

fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1000.0)
}

fn body<'a, T: Deserialize<'a>>(body: &'a [u8]) -> Result<T, Fail> {
    serde_json::from_slice(body).map_err(|e| bad(format!("invalid request: {e}")))
}

/// A field's default when it is null as when it is absent: clients and SDKs send `"tools": null`,
/// `"stream": null` or an assistant message's `"tool_calls": null` for "not given".
fn or_default<'de, D: serde::Deserializer<'de>, T: Default + Deserialize<'de>>(
    d: D,
) -> Result<T, D::Error> {
    Ok(Option::deserialize(d)?.unwrap_or_default())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

impl Stop {
    fn strings(stop: Option<Stop>) -> Vec<String> {
        match stop {
            None => Vec::new(),
            Some(Stop::One(s)) => vec![s],
            Some(Stop::Many(v)) => v,
        }
    }
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default, deserialize_with = "or_default")]
    include_usage: bool,
}

/// OpenAI's chat request; unknown fields are ignored, known ones larch cannot honour refused.
#[derive(Deserialize)]
struct ChatIn {
    messages: Vec<MessageIn>,
    #[serde(default, deserialize_with = "or_default")]
    stream: bool,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    stop: Option<Stop>,
    #[serde(default, deserialize_with = "or_default")]
    tools: Vec<Value>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    n: Option<u32>,
    #[serde(default, deserialize_with = "or_default")]
    logprobs: bool,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    response_format: Option<Value>,
    /// `none` turns thinking off, any other effort on.
    reasoning_effort: Option<String>,
    /// vLLM's and llama.cpp's way through to the template; larch reads `enable_thinking`.
    chat_template_kwargs: Option<Value>,
    /// Ollama's: `false` turns thinking off; `true` or an effort turns it on.
    think: Option<Value>,
    /// llama-server's: run to the cap, past the model's end of turn ([`GenParams::ignore_eos`]).
    #[serde(default, deserialize_with = "or_default")]
    ignore_eos: bool,
}

impl ChatIn {
    /// Whether the request asks to think, by any of the fields clients use for it.
    fn thinking(&self) -> Option<bool> {
        let kwargs =
            (self.chat_template_kwargs.as_ref()).and_then(|k| k["enable_thinking"].as_bool());
        let think = (self.think.as_ref())
            .and_then(|t| t.as_bool().or_else(|| t.as_str().map(|e| e != "none")));
        let effort = self.reasoning_effort.as_deref().map(|e| e != "none");
        kwargs.or(think).or(effort)
    }
}

#[derive(Deserialize)]
struct MessageIn {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default, deserialize_with = "or_default")]
    tool_calls: Vec<CallIn>,
    #[serde(default, deserialize_with = "or_default")]
    tool_call_id: String,
}

#[derive(Deserialize)]
struct CallIn {
    #[serde(default, deserialize_with = "or_default")]
    id: String,
    function: FunctionIn,
}

#[derive(Deserialize)]
struct FunctionIn {
    name: String,
    /// JSON text, as OpenAI sends it; the template parses it.
    #[serde(default)]
    arguments: Value,
}

/// A string, or text parts joined by newlines; null is empty. An image part (OpenAI's `image_url`,
/// the Responses API's `input_image`, Anthropic's `image`) goes into `images` and leaves
/// [`IMAGE_MARK`] where it was. Any other part is refused rather than dropped.
fn content_of(content: &Value, images: &mut Vec<Arc<Image>>) -> Result<String, Fail> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => parts
            .iter()
            .map(|p| match (p["type"].as_str(), p["text"].as_str()) {
                (Some("text" | "input_text" | "output_text"), Some(text)) => Ok(text.into()),
                (Some("image_url" | "input_image" | "image"), _) => {
                    images.push(inline_image(p)?);
                    Ok(IMAGE_MARK.to_string())
                }
                _ => Err(bad(format!(
                    "only text and image content is supported, not {}",
                    p["type"]
                ))),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|texts| texts.join("\n")),
        _ => Err(bad("content must be a string or an array of parts")),
    }
}

/// What a request's history is read against.
struct History<'a> {
    /// The model takes images: a projector is loaded.
    sees: bool,
    /// [`Server::replays_reasoning`].
    thinks: bool,
    /// Every tool the request lists, for the results that refer to one.
    tools: &'a [Value],
}

/// A tool result's content. What a tool returned cannot be taken back, and the client sends it
/// again with each later request, so a part the model cannot be shown is a note in its place,
/// where a user's own is refused ([`content_of`]): refusing one ended a coding agent's session at
/// the first screenshot or PDF page it read.
fn result_of(
    content: &Value,
    history: &History,
    images: &mut Vec<Arc<Image>>,
) -> Result<String, Fail> {
    let Value::Array(parts) = content else {
        return content_of(content, images);
    };
    let texts: Vec<String> = (parts.iter())
        .map(|p| match (p["type"].as_str(), p["text"].as_str()) {
            (Some("text" | "input_text" | "output_text"), Some(text)) => text.to_owned(),
            (Some("image_url" | "input_image" | "image"), _) if history.sees => {
                // Its pixels too: a file that was cut short has a whole header.
                let image = inline_image(p).and_then(|image| match image.decode() {
                    Ok(_) => Ok(image),
                    Err(e) => Err(bad(format!("image: {e}"))),
                });
                match image {
                    Ok(image) => {
                        images.push(image);
                        IMAGE_MARK.to_string()
                    }
                    Err(Fail::Status(_, why)) => format!("[an image was left out: {why}]"),
                    Err(Fail::Io(why)) => format!("[an image was left out: {why}]"),
                }
            }
            (Some("image_url" | "input_image" | "image"), _) => {
                "[an image was left out: this model cannot see images]".into()
            }
            // Claude Code's tool search answers with the tools it found, whose definitions the
            // prompt left out until now ([`ToolIn::defer_loading`]). Written here, at the end of
            // the chat so far, they leave the prompt before them as it was.
            (Some("tool_reference"), _) => {
                let name = p["tool_name"].as_str().unwrap_or_default();
                match history.tools.iter().find(|t| t["function"]["name"] == name) {
                    Some(tool) => format!("You can now call {name}:\n{tool}"),
                    None => format!("[{name} is not among this request's tools]"),
                }
            }
            (kind, _) => format!(
                "[{} content was left out: larch serve takes text and images]",
                kind.unwrap_or("untyped")
            ),
        })
        .collect();
    Ok(texts.join("\n"))
}

/// An assistant message's text with the `reasoning` it came with ahead of it, as Qwen's templates
/// (Qwen3, Qwen 3.5) read it back: they show it for the turns since the last user message, the
/// turns of an agent's tool loop, and drop it from the ones before.
fn thought_before(reasoning: &str, text: &str) -> String {
    format!("<think>\n{reasoning}\n</think>\n\n{text}")
}

/// A past call's arguments: `{}` for a call without any, which servers write as null or as empty
/// text and templates take for neither.
fn arguments_of(arguments: &Value) -> Value {
    match arguments {
        Value::Null => json!({}),
        Value::String(text) if text.trim().is_empty() => json!({}),
        arguments => arguments.clone(),
    }
}

/// [`content_of`] where no image may go: a system prompt, an assistant message.
fn text_of(content: &Value) -> Result<String, Fail> {
    let mut images = Vec::new();
    let text = content_of(content, &mut images)?;
    match images.is_empty() {
        true => Ok(text),
        false => Err(bad("images go in user messages only")),
    }
}

/// An image sent inline: a `data:` URL's base64 body, or Anthropic's base64 source. A URL to
/// fetch is refused, since serve opens no connection of its own.
fn inline_image(part: &Value) -> Result<Arc<Image>, Fail> {
    let url = (part["image_url"]["url"].as_str()).or(part["image_url"].as_str());
    let data = match (url, &part["source"]) {
        (Some(url), _) => (url.strip_prefix("data:"))
            .and_then(|u| u.split_once(";base64,"))
            .map(|(_, data)| data),
        (None, source) if source["type"] == "base64" => source["data"].as_str(),
        _ => None,
    };
    let data = data.ok_or_else(|| {
        bad("an image must come inline, as base64 (a data: URL): larch serve fetches no URLs")
    })?;
    let bytes = (BASE64.decode(data.trim())).map_err(|e| bad(format!("image: {e}")))?;
    let image = Image::new(bytes.into()).map_err(|e| bad(format!("image: {e}")))?;
    Ok(Arc::new(image))
}

/// One chat message; a user message's images go into `images`, in order.
fn openai_message(
    m: MessageIn,
    history: &History,
    images: &mut Vec<Arc<Image>>,
) -> Result<ToolMessage, Fail> {
    let role = match m.role.as_str() {
        "developer" => "system",
        role @ ("system" | "user" | "assistant" | "tool") => role,
        role => return Err(bad(format!("unknown role {role}"))),
    };
    let content = match role {
        "user" => content_of(&m.content, images)?,
        "tool" => result_of(&m.content, history, images)?,
        _ => text_of(&m.content)?,
    };
    Ok(ToolMessage {
        role: role.into(),
        content,
        tool_calls: m
            .tool_calls
            .into_iter()
            .map(|c| HistoryCall {
                name: c.function.name,
                arguments: arguments_of(&c.function.arguments),
                id: c.id,
            })
            .collect(),
        tool_call_id: m.tool_call_id,
    })
}

/// Every system message as one leading system message, their texts in order: chat templates
/// take a system prompt first only, and Claude Code sends some mid-conversation.
// ponytail: a system entry mid-conversation moves into the leading text, so each new one changes
// the prompt from its start and misses the prefix cache; carry it in the next user turn instead
// when long agent sessions show full re-prefills.
fn fold_system(messages: Vec<ToolMessage>) -> Vec<ToolMessage> {
    let (system, rest): (Vec<_>, Vec<_>) = messages.into_iter().partition(|m| m.role == "system");
    // Kept even when empty: a template given none may add its own (Qwen2.5's names the model).
    let any = !system.is_empty();
    let texts: Vec<_> = system
        .into_iter()
        .map(|m| m.content)
        .filter(|t| !t.is_empty())
        .collect();
    let system = any.then(|| ToolMessage {
        role: "system".into(),
        content: texts.join("\n\n"),
        ..ToolMessage::default()
    });
    system.into_iter().chain(rest).collect()
}

/// A prompt as [`render`] leaves it for [`Server::generate`].
struct Rendered {
    tokens: Vec<u32>,
    /// The length of its chat history, which the conversation's next request repeats; 0 when
    /// not asked for or not known.
    history: u32,
    /// Where its images go.
    images: Vec<ImageSpan>,
}

/// A chat prompt's tokens, its system entries folded ([`fold_system`]), the `images` its
/// [`IMAGE_MARK`]s stand for, and, when `history`, the length of its chat history, which the
/// conversation's next request repeats ([`Server::generate`]); 0 otherwise, sparing the two
/// renders that length takes, and for a prompt with images.
fn render(
    server: &Server,
    messages: Vec<ToolMessage>,
    tools: &[Value],
    thinking: Option<bool>,
    history: bool,
    images: &[Arc<Image>],
) -> Result<Rendered, Fail> {
    let messages = fold_system(messages);
    let runtime = &server.larch.runtime;
    if !images.is_empty() {
        let Some(v) = runtime.engine.vision() else {
            return Err(bad(
                "this model has no vision projector: start larch serve with --mmproj",
            ));
        };
        // Cut here, on the connection's thread, never on the engine's.
        let cut = (images.iter())
            .map(|i| Ok((i.clone(), Some(runtime.cut(i, &v)?))))
            .collect::<Result<Vec<_>, EngineError>>()?;
        let (tokens, images) = runtime.encode_images(&messages, tools, thinking, &cut)?;
        return Ok(Rendered {
            tokens,
            history: 0,
            images,
        });
    }
    let tokens = runtime.encode_messages(&messages, tools, thinking)?;
    let history = match history {
        true => runtime.history_len(&messages, tools, thinking, &tokens),
        false => 0,
    };
    Ok(Rendered {
        tokens,
        history,
        images: Vec::new(),
    })
}

/// `max_tokens` as GenParams takes it: 0, unset or past what the context holds after the
/// `prompt`, runs to the end of the context, where such a cap would stop the answer anyway. Agent
/// clients ask for 32000 whatever the model, and the engine refuses a cap the context cannot hold.
fn max_tokens(server: &Server, n: Option<u32>, prompt: usize) -> Result<u32, Fail> {
    let ctx = u64::from(server.larch.deployment().ctx_max);
    match n {
        Some(0) => Err(bad("max_tokens must be at least 1")),
        Some(n) if prompt as u64 + u64::from(n) <= ctx => Ok(n),
        _ => Ok(0),
    }
}

/// The sampling options both OpenAI endpoints refuse rather than ignore.
fn openai_refusals(n: Option<u32>, penalties: [Option<f32>; 2]) -> Result<(), Fail> {
    if n.is_some_and(|n| n != 1) {
        return Err(bad("n must be 1"));
    }
    if penalties.iter().any(|p| p.is_some_and(|p| p != 0.0)) {
        return Err(bad(
            "frequency and presence penalties are not supported; larch has repeat_penalty",
        ));
    }
    Ok(())
}

/// The grammar a request runs under, and whether it is still Auto's, with `ignore_eos`: the engine
/// refuses a grammar beside it, so an Auto call grammar drops, while a forced call or a JSON
/// answer, which must parse, is refused.
fn eos_grammar(
    ignore_eos: bool,
    grammar: Option<Grammar>,
    auto: bool,
) -> Result<(Option<Grammar>, bool), Fail> {
    match grammar {
        Some(_) if ignore_eos && auto => Ok((None, false)),
        Some(_) if ignore_eos => Err(bad(
            "ignore_eos cannot run with a forced tool call or a JSON answer, which must end",
        )),
        grammar => Ok((grammar, auto)),
    }
}

fn chat(server: &Server, raw: &[u8], conn: &TcpStream, out: &mut &TcpStream) -> Result<(), Fail> {
    let req: ChatIn = body(raw)?;
    openai_refusals(req.n, [req.frequency_penalty, req.presence_penalty])?;
    if req.logprobs {
        return Err(bad("logprobs are not supported yet"));
    }
    let schema = match &req.response_format {
        None => None,
        Some(f) => match f["type"].as_str() {
            Some("text") => None,
            // ponytail: values nest at most json_schema_regex's ANY_DEPTH; deeper objects need a
            // recursive grammar, when a client's JSON answers show grammar_forced.
            Some("json_object") => Some(json!({"type": "object"})),
            Some("json_schema") => Some(f["json_schema"]["schema"].clone()),
            _ => return Err(bad(format!("response_format {f} is not supported"))),
        },
    };
    let mode = match &req.tool_choice {
        None => Some(Mode::Auto),
        Some(c) => match (c.as_str(), c["function"]["name"].as_str()) {
            (Some("auto"), _) => Some(Mode::Auto),
            (Some("none"), _) => None,
            (Some("required"), _) => Some(Mode::Required),
            (None, Some(name)) if c["type"] == "function" => Some(Mode::Named(name.into())),
            _ => return Err(bad(format!("tool_choice {c} is not supported"))),
        },
    };
    let thinking = server.thinking_for(req.thinking().or(server.thinking), schema.is_some());
    let shows = server.shows(thinking);
    let one = req.parallel_tool_calls == Some(false);
    let (tools, calls, grammar, auto) =
        server.tools(req.tools, mode, schema.as_ref(), thinking, one)?;
    let (grammar, auto) = eos_grammar(req.ignore_eos, grammar, auto)?;
    let mut images = Vec::new();
    let history = server.history(&tools);
    let messages = (req.messages.into_iter())
        .map(|m| openai_message(m, &history, &mut images))
        .collect::<Result<Vec<_>, _>>()?;
    let prompt = render(server, messages, &tools, thinking, true, &images)?;
    let p = GenParams {
        max_tokens: max_tokens(
            server,
            req.max_completion_tokens.or(req.max_tokens),
            prompt.tokens.len(),
        )?,
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        stop: Stop::strings(req.stop),
        grammar,
        stream_thinking: shows,
        ignore_eos: req.ignore_eos,
        ..GenParams::default()
    };
    let stream = server.generate(prompt, p, auto)?;
    let request = stream.request_id();
    let id = server.id("chatcmpl-", request);
    let (model, created) = (&server.name, server.started);
    let finish = |a: &Answer| match a.finish {
        _ if !a.calls.is_empty() => "tool_calls",
        Finish::Length => "length",
        _ => "stop",
    };
    if !req.stream {
        let a = drive(stream, calls, &tools, |_| alive(conn))?;
        let content = (a.calls.is_empty() || !a.text.trim().is_empty()).then_some(&a.text);
        let mut message = json!({"role": "assistant", "content": content});
        if let Some(thought) = a.thinking.as_ref().filter(|_| shows) {
            message["reasoning_content"] = thought.as_str().into();
        }
        if !a.calls.is_empty() {
            message["tool_calls"] = openai_calls(server, request, &a.calls).into();
        }
        let reply = json!({
            "id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish(&a)}],
            "usage": openai_usage(a.usage),
        });
        return Ok(respond(out, 200, &reply)?);
    }
    let chunk = |delta: Value, finish: Option<&str>| {
        json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
    };
    start_events(out)?;
    data(
        out,
        &chunk(json!({"role": "assistant", "content": ""}), None),
    )?;
    let result = drive(stream, calls, &tools, |piece| match piece {
        // A closed socket takes the first write after it, so the client is asked first.
        Piece::Ping => alive(conn).and_then(|()| ping(out)),
        // Text held back as a possible call sends nothing, so the client is asked directly.
        Piece::Text("") | Piece::Think("") => alive(conn),
        Piece::Text(piece) => data(out, &chunk(json!({"content": piece}), None)),
        // As DeepSeek, vLLM and llama.cpp send it.
        Piece::Think(piece) => data(out, &chunk(json!({"reasoning_content": piece}), None)),
    });
    match result {
        Ok(a) => {
            if !a.calls.is_empty() {
                let calls = openai_calls(server, request, &a.calls);
                data(out, &chunk(json!({"tool_calls": calls}), None))?;
            }
            data(out, &chunk(json!({}), Some(finish(&a))))?;
            if req.stream_options.is_some_and(|o| o.include_usage) {
                let mut last = chunk(Value::Null, None);
                last["choices"] = json!([]);
                last["usage"] = openai_usage(a.usage);
                data(out, &last)?;
            }
        }
        Err(Cut::Engine(e)) => data(out, &stream_error(Api::OpenAi, e))?,
        Err(Cut::Client(e)) => return Err(e.into()),
    }
    Ok(out.write_all(b"data: [DONE]\n\n")?)
}

/// OpenAI's legacy completion request: a raw prompt, no chat template.
#[derive(Deserialize)]
struct CompletionIn {
    prompt: Value,
    #[serde(default, deserialize_with = "or_default")]
    stream: bool,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    stop: Option<Stop>,
    n: Option<u32>,
    logprobs: Option<Value>,
    #[serde(default, deserialize_with = "or_default")]
    echo: bool,
    suffix: Option<Value>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    /// As [`ChatIn::ignore_eos`].
    #[serde(default, deserialize_with = "or_default")]
    ignore_eos: bool,
}

/// A string, one string in an array, or token ids.
fn prompt_of(prompt: Value) -> Result<Prompt, Fail> {
    match prompt {
        Value::String(text) => Ok(Prompt::Text(text)),
        Value::Array(mut items) if items.len() == 1 && items[0].is_string() => {
            prompt_of(items.remove(0))
        }
        Value::Array(items) => items
            .iter()
            .map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok()))
            .collect::<Option<Vec<_>>>()
            .map(Prompt::Tokens)
            .ok_or_else(|| bad("prompt must be a string or an array of token ids")),
        _ => Err(bad("prompt must be a string or an array of token ids")),
    }
}

fn completions(
    server: &Server,
    raw: &[u8],
    conn: &TcpStream,
    out: &mut &TcpStream,
) -> Result<(), Fail> {
    let req: CompletionIn = body(raw)?;
    openai_refusals(req.n, [req.frequency_penalty, req.presence_penalty])?;
    if req
        .logprobs
        .as_ref()
        .is_some_and(|l| !l.is_null() && *l != 0)
    {
        return Err(bad("logprobs are not supported yet"));
    }
    if req.echo || req.suffix.as_ref().is_some_and(|s| !s.is_null()) {
        return Err(bad("echo and suffix are not supported"));
    }
    let tokens = server
        .larch
        .runtime
        .encode_prompt(prompt_of(req.prompt)?, &[], None)?;
    let n = Some(req.max_tokens.unwrap_or(COMPLETION_TOKENS));
    // A raw completion is the model's text as it comes, a think block its prompt opens included,
    // as llama-server and vLLM give it: withheld, a thinking model's stream would send nothing
    // until the block closed, and its first event would come after the whole block.
    let p = GenParams {
        max_tokens: max_tokens(server, n, tokens.len())?,
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        stop: Stop::strings(req.stop),
        ignore_eos: req.ignore_eos,
        hide_thinking: false,
        ..GenParams::default()
    };
    // A client that resends the whole conversation as one raw prompt (a bench's chats, a
    // completion agent) gets a kept conversation as a chat does: its next prompt repeats this
    // one's chat history, the prompt without the template's generation prompt where it ends with
    // one, else the whole prompt. Through the prefix cache alone, 16 such conversations of q36 on
    // the 24 GB M5 (1276 KV blocks) reused 12% of their prompts, against Splash's 75% on the same
    // requests (10 Dec 2026): evicted chains are gone, where a parked conversation's KV moves to
    // the disk quota. With the whole prompt as history, the next turn, which renders the answer
    // where the generation prompt was, matched no kept conversation (S8, 10 Dec). A prompt kept
    // whole goes first past the cap (`Convs::prune`): it may be one-shot text that never comes
    // back, and a run of long ones would otherwise take the places of short chats that do.
    let history = server.larch.runtime.history_end(&tokens);
    let prompt = Rendered {
        tokens,
        history,
        images: Vec::new(),
    };
    let stream = server.generate(prompt, p, false)?;
    let id = server.id("cmpl-", stream.request_id());
    let (model, created) = (&server.name, server.started);
    let choice = |text: &str, finish: Option<Finish>| {
        let finish = finish.map(|f| {
            if f == Finish::Length {
                "length"
            } else {
                "stop"
            }
        });
        json!({
            "id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}],
        })
    };
    if !req.stream {
        let a = drive(stream, None, &[], |_| alive(conn))?;
        let mut reply = choice(&a.text, Some(a.finish));
        reply["usage"] = openai_usage(a.usage);
        return Ok(respond(out, 200, &reply)?);
    }
    start_events(out)?;
    let result = drive(stream, None, &[], |piece| match piece {
        Piece::Ping => alive(conn).and_then(|()| ping(out)),
        Piece::Text("") | Piece::Think(_) => alive(conn),
        Piece::Text(piece) => data(out, &choice(piece, None)),
    });
    match result {
        Ok(a) => {
            data(out, &choice("", Some(a.finish)))?;
            if req.stream_options.is_some_and(|o| o.include_usage) {
                let mut last = choice("", None);
                last["choices"] = json!([]);
                last["usage"] = openai_usage(a.usage);
                data(out, &last)?;
            }
        }
        Err(Cut::Engine(e)) => data(out, &stream_error(Api::OpenAi, e))?,
        Err(Cut::Client(e)) => return Err(e.into()),
    }
    Ok(out.write_all(b"data: [DONE]\n\n")?)
}

fn openai_calls(server: &Server, request: u64, calls: &[toolcall::ToolCall]) -> Vec<Value> {
    let calls = calls.iter().enumerate();
    calls
        .map(|(i, c)| {
            json!({
                "index": i, "id": server.call_id(request, i), "type": "function",
                "function": {"name": c.name, "arguments": c.args.to_string()},
            })
        })
        .collect()
}

fn openai_usage(u: Usage) -> Value {
    json!({
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.prompt_tokens + u.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": u.cached_tokens},
    })
}

/// An engine error as the event that ends a stream.
fn stream_error(api: Api, e: EngineError) -> Value {
    let (status, message) = engine_status(e);
    error_body(api, status, &message)
}

/// Anthropic's Messages request; unknown fields (`thinking`, `metadata`, `context_management`,
/// `cache_control`) are ignored, since none changes what the answer means.
#[derive(Deserialize)]
struct MessagesIn {
    #[serde(flatten)]
    prompt: PromptIn,
    max_tokens: u32,
    /// Its `effort` is ignored; its `format` (or the older `output_format`) asks for a JSON answer:
    /// `{"type": "json_schema", "schema": ...}`.
    output_config: Option<Value>,
    output_format: Option<Value>,
    #[serde(default, deserialize_with = "or_default")]
    stop_sequences: Vec<String>,
    #[serde(default, deserialize_with = "or_default")]
    stream: bool,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    /// As [`ChatIn::ignore_eos`].
    #[serde(default, deserialize_with = "or_default")]
    ignore_eos: bool,
}

/// What a Messages request renders into its prompt, which is all `count_tokens` takes.
#[derive(Deserialize)]
struct PromptIn {
    messages: Vec<AnthropicIn>,
    system: Option<Value>,
    #[serde(default, deserialize_with = "or_default")]
    tools: Vec<ToolIn>,
    tool_choice: Option<Value>,
    /// `{"type": "enabled" | "adaptive" | "disabled"}`; unset is no thinking, as in Anthropic's API.
    /// `budget_tokens` is ignored, and `display: "omitted"` sends no thinking text.
    thinking: Option<Value>,
}

impl PromptIn {
    /// Whether the request asks to think, and whether its thinking text goes back to the client.
    fn thinking(&self) -> Result<(Option<bool>, bool), Fail> {
        let Some(t) = &self.thinking else {
            return Ok((None, true));
        };
        match t["type"].as_str() {
            Some("enabled" | "adaptive") => Ok((Some(true), t["display"] != "omitted")),
            Some("disabled") => Ok((Some(false), false)),
            _ => Err(bad(format!("thinking {t} is not supported"))),
        }
    }
}

#[derive(Deserialize)]
struct AnthropicIn {
    role: String,
    #[serde(default)]
    content: Value,
}

#[derive(Deserialize)]
struct ToolIn {
    name: String,
    #[serde(default, deserialize_with = "or_default")]
    description: String,
    #[serde(default)]
    input_schema: Value,
    /// The prompt leaves the tool out until a tool result refers to it (`tool_reference`), as
    /// Claude Code's tool search does with its rarer tools.
    #[serde(default, deserialize_with = "or_default")]
    defer_loading: bool,
    /// Absent or `custom` for a client tool; anything else is one of Anthropic's server tools.
    #[serde(rename = "type")]
    kind: Option<String>,
}

/// Appends one Anthropic message: a user message's tool results become tool messages ahead of its
/// text, since they answer the assistant message before it. Its images go into `images`.
fn anthropic_message(
    m: AnthropicIn,
    history: &History,
    into: &mut Vec<ToolMessage>,
    images: &mut Vec<Arc<Image>>,
) -> Result<(), Fail> {
    // Claude Code's mid-conversation reminders, which `fold_system` moves into the system text.
    if m.role == "system" {
        into.push(ToolMessage {
            role: m.role,
            content: text_of(&m.content)?,
            ..ToolMessage::default()
        });
        return Ok(());
    }
    let blocks = match m.content {
        Value::String(text) => vec![json!({"type": "text", "text": text})],
        Value::Array(blocks) => blocks,
        _ => return Err(bad("content must be a string or an array of blocks")),
    };
    let (mut text, mut calls) = (Vec::new(), Vec::new());
    let field = |b: &Value, key: &str| b[key].as_str().unwrap_or_default().to_owned();
    for b in &blocks {
        match (m.role.as_str(), b["type"].as_str()) {
            (_, Some("text")) => text.push(field(b, "text")),
            ("user", Some("image")) => {
                images.push(inline_image(b)?);
                text.push(IMAGE_MARK.to_string());
            }
            ("assistant", Some("tool_use")) => calls.push(HistoryCall {
                name: field(b, "name"),
                arguments: arguments_of(&b["input"]),
                id: field(b, "id"),
            }),
            ("user", Some("tool_result")) => into.push(ToolMessage {
                role: "tool".into(),
                content: result_of(&b["content"], history, images)?,
                tool_call_id: field(b, "tool_use_id"),
                ..ToolMessage::default()
            }),
            // The model's own reasoning; templates drop it from history.
            ("assistant", Some("thinking" | "redacted_thinking")) => {}
            (role, kind) => {
                return Err(bad(format!(
                    "{} blocks are not supported in {role} messages",
                    kind.unwrap_or("untyped")
                )));
            }
        }
    }
    let message = |role: &str| ToolMessage {
        role: role.into(),
        content: text.join("\n"),
        tool_calls: calls,
        ..ToolMessage::default()
    };
    match m.role.as_str() {
        "user" if text.is_empty() => {}
        role @ ("user" | "assistant") => into.push(message(role)),
        role => return Err(bad(format!("unknown role {role}"))),
    }
    Ok(())
}

/// The prompt through the model's chat template, with the length of its chat history
/// ([`Server::generate`], 0 unless `keep`), and its [`Tools`], held to a JSON `schema` when there
/// is one.
fn anthropic_prompt(
    server: &Server,
    req: PromptIn,
    schema: Option<&Value>,
    keep: bool,
) -> Result<(Rendered, Tools, Thinking), Fail> {
    let (asked, display) = req.thinking()?;
    let thinking = server.thinking_for(asked.or(server.thinking).or(Some(false)), schema.is_some());
    let shows = display && server.shows(thinking);
    let choice = req.tool_choice.unwrap_or_else(|| json!({"type": "auto"}));
    // The tools a result has referred to so far, and those the prompt lists: a deferred one is not
    // listed, and can be called only once it was referred to.
    let referred: Vec<&str> = (req.messages.iter())
        .flat_map(|m| m.content.as_array().into_iter().flatten())
        .flat_map(|b| b["content"].as_array().into_iter().flatten())
        .filter(|part| part["type"] == "tool_reference")
        .filter_map(|part| part["tool_name"].as_str())
        .collect();
    let (mut tools, mut deferred) = (Vec::new(), Vec::new());
    for t in req.tools {
        if let Some(kind) = t.kind.filter(|kind| kind != "custom") {
            return Err(bad(format!("server tool {kind} is not supported")));
        }
        let hidden = t.defer_loading && choice["name"] != *t.name;
        if hidden && !referred.contains(&&*t.name) {
            continue;
        }
        if hidden {
            deferred.push(t.name.clone());
        }
        tools.push(json!({"type": "function", "function": {
            "name": t.name, "description": t.description, "parameters": t.input_schema,
        }}));
    }
    let mode = match (choice["type"].as_str(), choice["name"].as_str()) {
        (Some("auto") | None, _) => Some(Mode::Auto),
        (Some("none"), _) => None,
        (Some("any"), _) => Some(Mode::Required),
        (Some("tool"), Some(name)) => Some(Mode::Named(name.into())),
        _ => return Err(bad(format!("tool_choice {choice} is not supported"))),
    };
    let one = choice["disable_parallel_tool_use"] == true;
    let (tools, calls, grammar, auto) = server.tools(tools, mode, schema, thinking, one)?;
    let listed: Vec<Value> = (tools.iter())
        .filter(|t| !deferred.iter().any(|name| t["function"]["name"] == **name))
        .cloned()
        .collect();
    let mut history = Vec::new();
    if let Some(system) = &req.system {
        // Claude Code sends its billing header as a system block, which the Anthropic API reads
        // as a header. Its value differs between conversations, so as prompt text it would end
        // the prefix they share a few tokens in.
        // ponytail: one client's header, in the array form it sends; generalise when another
        // client's per-request system text shows in cache misses.
        // Only the header line goes: text after it in the same block is a real instruction.
        let unheader = |p: &Value| match p["text"].as_str() {
            Some(t) if t.starts_with("x-anthropic-billing-header:") => {
                let rest = t.split_once('\n').map_or("", |(_, rest)| rest);
                (!rest.is_empty()).then(|| {
                    let mut p = p.clone();
                    p["text"] = rest.into();
                    p
                })
            }
            _ => Some(p.clone()),
        };
        let system = match system {
            Value::Array(parts) => Value::Array(parts.iter().filter_map(unheader).collect()),
            system => system.clone(),
        };
        history.push(ToolMessage {
            role: "system".into(),
            content: text_of(&system)?,
            ..ToolMessage::default()
        });
    }
    let mut images = Vec::new();
    let against = server.history(&tools);
    for m in req.messages {
        anthropic_message(m, &against, &mut history, &mut images)?;
    }
    let prompt = render(server, history, &listed, thinking, keep, &images)?;
    Ok((prompt, (tools, calls, grammar, auto), shows))
}

/// Whether an Anthropic answer streams its thinking back, as a `thinking` block.
type Thinking = bool;

/// `POST /v1/messages/count_tokens`: the loaded tokenizer's count, as `/v1/messages` prefills it.
fn count_tokens(server: &Server, raw: &[u8], out: &mut impl Write) -> Result<(), Fail> {
    let (prompt, ..) = anthropic_prompt(server, body(raw)?, None, false)?;
    Ok(respond(
        out,
        200,
        &json!({"input_tokens": prompt.tokens.len()}),
    )?)
}

fn messages(
    server: &Server,
    raw: &[u8],
    conn: &TcpStream,
    out: &mut &TcpStream,
) -> Result<(), Fail> {
    let req: MessagesIn = body(raw)?;
    let format = (req.output_config.as_ref().map(|c| &c["format"]))
        .filter(|f| !f.is_null())
        .or(req.output_format.as_ref().filter(|f| !f.is_null()));
    let schema = match format {
        None => None,
        Some(f) if f["type"] == "json_schema" => Some(&f["schema"]),
        Some(f) => return Err(bad(format!("output format {f} is not supported"))),
    };
    let (prompt, (tools, calls, grammar, auto), shows) =
        anthropic_prompt(server, req.prompt, schema, true)?;
    let (grammar, auto) = eos_grammar(req.ignore_eos, grammar, auto)?;
    let prompt_tokens = prompt.tokens.len();
    // 0 here is a cap the context could not hold: max_tokens refuses a 0 from the client.
    let cap = max_tokens(server, Some(req.max_tokens), prompt_tokens)?;
    // ponytail: `budget_tokens` is ignored; map it to GenParams::thinking_budget when a client's
    // turns show long think blocks under a budget.
    let p = GenParams {
        max_tokens: cap,
        stream_thinking: shows,
        temperature: req.temperature,
        top_p: req.top_p,
        // The engine samples from its 64 best candidates and refuses more; Anthropic's API takes
        // any top_k, and one above 64 samples exactly as 64 does.
        top_k: req.top_k.map(|k| k.min(64)),
        stop: req.stop_sequences.clone(),
        grammar,
        ignore_eos: req.ignore_eos,
        ..GenParams::default()
    };
    let stream = server.generate(prompt, p, auto)?;
    let request = stream.request_id();
    let id = server.id("msg_", request);
    let stop_reason = |a: &Answer| stop_reason(a, cap == 0);
    // ponytail: the engine reports a stop string matched, not which one, so it is named only when
    // there was one; carry the matched string in Finish when a client needs it with several.
    let stop_sequence = |a: &Answer| match req.stop_sequences.as_slice() {
        [one] if a.finish == Finish::StopSeq => Some(one.clone()),
        _ => None,
    };
    let tool_use = |i: usize, c: &toolcall::ToolCall, input: &Value| json!({"type": "tool_use", "id": server.call_id(request, i), "name": c.name, "input": input});
    if !req.stream {
        let a = drive(stream, calls, &tools, |_| alive(conn))?;
        // Larch signs nothing: a client sends the block back, and its history drops it.
        let thought = (a.thinking.as_ref().filter(|_| shows))
            .map(|t| json!({"type": "thinking", "thinking": t, "signature": ""}));
        let text = (!a.text.trim().is_empty() || a.calls.is_empty())
            .then(|| json!({"type": "text", "text": a.text}));
        let calls = a
            .calls
            .iter()
            .enumerate()
            .map(|(i, c)| tool_use(i, c, &c.args));
        let reply = json!({
            "id": id, "type": "message", "role": "assistant", "model": server.name,
            "content": thought.into_iter().chain(text).chain(calls).collect::<Vec<_>>(),
            "stop_reason": stop_reason(&a), "stop_sequence": stop_sequence(&a),
            "usage": anthropic_usage(a.usage),
        });
        return Ok(respond(out, 200, &reply)?);
    }
    start_events(out)?;
    // The cache's share is known only at the end, so the start counts the whole prompt as input;
    // message_delta carries the final split.
    let start = json!({"type": "message_start", "message": {
        "id": id, "type": "message", "role": "assistant", "model": server.name, "content": [],
        "stop_reason": null, "stop_sequence": null,
        "usage": {"input_tokens": prompt_tokens, "output_tokens": 0},
    }});
    event(out, &start)?;
    // The open block's index and whether it is the thinking one; blocks number from 0 in order.
    let mut open: Option<(usize, bool)> = None;
    let result = drive(stream, calls, &tools, |piece| {
        let (piece, thinking) = match piece {
            Piece::Ping => return alive(conn).and_then(|()| event(out, &json!({"type": "ping"}))),
            // Text held back as a possible call sends nothing, so the client is asked directly.
            Piece::Text("") | Piece::Think("") => return alive(conn),
            Piece::Think(_) if !shows => return alive(conn),
            Piece::Text(piece) => (piece, false),
            Piece::Think(piece) => (piece, true),
        };
        let index = match open {
            Some((index, kind)) if kind == thinking => index,
            _ => {
                let index = match open {
                    Some((index, _)) => {
                        event(out, &json!({"type": "content_block_stop", "index": index}))?;
                        index + 1
                    }
                    None => 0,
                };
                let block = match thinking {
                    true => json!({"type": "thinking", "thinking": "", "signature": ""}),
                    false => json!({"type": "text", "text": ""}),
                };
                event(
                    out,
                    &json!({"type": "content_block_start", "index": index, "content_block": block}),
                )?;
                open = Some((index, thinking));
                index
            }
        };
        let delta = match thinking {
            true => json!({"type": "thinking_delta", "thinking": piece}),
            false => json!({"type": "text_delta", "text": piece}),
        };
        event(
            out,
            &json!({"type": "content_block_delta", "index": index, "delta": delta}),
        )
    });
    match result {
        Ok(a) => {
            let first = open.map_or(0, |(index, _)| index + 1);
            if let Some((index, _)) = open {
                event(out, &json!({"type": "content_block_stop", "index": index}))?;
            }
            for (i, c) in a.calls.iter().enumerate() {
                let index = first + i;
                let block = tool_use(i, c, &json!({}));
                event(
                    out,
                    &json!({"type": "content_block_start", "index": index, "content_block": block}),
                )?;
                let delta = json!({"type": "input_json_delta", "partial_json": c.args.to_string()});
                event(
                    out,
                    &json!({"type": "content_block_delta", "index": index, "delta": delta}),
                )?;
                event(out, &json!({"type": "content_block_stop", "index": index}))?;
            }
            let delta = json!({"stop_reason": stop_reason(&a), "stop_sequence": stop_sequence(&a)});
            let usage = anthropic_usage(a.usage);
            event(
                out,
                &json!({"type": "message_delta", "delta": delta, "usage": usage}),
            )?;
            event(out, &json!({"type": "message_stop"}))?;
        }
        Err(Cut::Engine(e)) => event(out, &stream_error(Api::Anthropic, e))?,
        Err(Cut::Client(e)) => return Err(e.into()),
    }
    Ok(())
}

/// Why an Anthropic answer stopped. With `clamped` (the client's cap was past the context) the
/// context ended a long answer: told its cap was reached, Claude Code would ask for more.
fn stop_reason(a: &Answer, clamped: bool) -> &'static str {
    match a.finish {
        _ if !a.calls.is_empty() => "tool_use",
        Finish::Length if clamped => "model_context_window_exceeded",
        Finish::Length => "max_tokens",
        Finish::StopSeq => "stop_sequence",
        _ => "end_turn",
    }
}

/// Anthropic counts cache reads apart from `input_tokens`.
fn anthropic_usage(u: Usage) -> Value {
    json!({
        "input_tokens": u.prompt_tokens.saturating_sub(u.cached_tokens),
        "output_tokens": u.completion_tokens,
        "cache_read_input_tokens": u.cached_tokens,
        "cache_creation_input_tokens": 0,
    })
}

/// OpenAI's Responses request, as Codex CLI sends it. Field and item names follow OpenAI's own
/// types (github.com/openai/openai-python, src/openai/types/responses/, read 29 Nov 2026:
/// response_create_params.py, easy_input_message_param.py, response_function_tool_call.py,
/// function_tool_param.py, response_reasoning_item.py, response_usage.py and the stream events).
/// Unknown fields are ignored. Nothing is stored, whatever `store` says (each response reports
/// `"store": false`), so a request that names a stored response is refused.
#[derive(Deserialize)]
struct ResponsesIn {
    /// A string, or a list of items: messages, function calls and their outputs, reasoning.
    input: Value,
    instructions: Option<String>,
    /// The flat function shape: `{"type": "function", "name", "description", "parameters"}`, or a
    /// group of them: `{"type": "namespace", "name", "tools"}`.
    #[serde(default, deserialize_with = "or_default")]
    tools: Vec<Value>,
    tool_choice: Option<Value>,
    /// `false`: one call a turn.
    parallel_tool_calls: Option<bool>,
    max_output_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    #[serde(default, deserialize_with = "or_default")]
    stream: bool,
    /// Its `effort` `none` turns thinking off; any other effort turns it on.
    reasoning: Option<Value>,
    /// Its `format`: `text`, `json_object` or `json_schema` (with `schema`).
    text: Option<Value>,
    previous_response_id: Option<Value>,
    /// As [`ChatIn::ignore_eos`].
    #[serde(default, deserialize_with = "or_default")]
    ignore_eos: bool,
}

/// The Responses API's input items as chat messages, the `instructions` first; images go into
/// `images`, from user messages and function outputs. A function call joins the assistant message
/// before it, as chat templates take calls. When the reasoning goes back ([`History::thinks`]), a
/// reasoning item opens the next assistant message ([`thought_before`]).
fn responses_input(
    input: Value,
    instructions: Option<String>,
    history: &History,
    images: &mut Vec<Arc<Image>>,
) -> Result<Vec<ToolMessage>, Fail> {
    let message = |role: &str, content: String| ToolMessage {
        role: role.into(),
        content,
        ..ToolMessage::default()
    };
    let field = |item: &Value, key: &str| match item[key].as_str() {
        Some(v) if !v.is_empty() => Ok(v.to_owned()),
        _ => Err(bad(format!(
            "{} input items need {key}",
            item["type"].as_str().unwrap_or_default()
        ))),
    };
    let mut messages: Vec<_> = instructions
        .map(|i| message("system", i))
        .into_iter()
        .collect();
    // The reasoning the next assistant message opens with.
    let mut thought: Option<String> = None;
    let assistant = |thought: &mut Option<String>, content: String| match thought.take() {
        Some(t) => message("assistant", thought_before(&t, &content)),
        None => message("assistant", content),
    };
    let items = match input {
        Value::String(text) => vec![json!({"role": "user", "content": text})],
        Value::Array(items) => items,
        _ => return Err(bad("input must be a string or an array of items")),
    };
    for item in items {
        let kind = item["type"]
            .as_str()
            .or(item["role"].is_string().then_some("message"));
        match kind {
            Some("message") => {
                let role = match item["role"].as_str() {
                    Some("developer") => "system",
                    Some(role @ ("system" | "user" | "assistant")) => role,
                    role => return Err(bad(format!("unknown role {}", role.unwrap_or("none")))),
                };
                let content = match role {
                    "user" => content_of(&item["content"], images)?,
                    _ => text_of(&item["content"])?,
                };
                messages.push(match role {
                    "assistant" => assistant(&mut thought, content),
                    _ => {
                        thought = None;
                        message(role, content)
                    }
                });
            }
            Some("function_call") => {
                let name = field(&item, "name")?;
                let call = HistoryCall {
                    name: match item["namespace"].as_str() {
                        Some(space) => in_namespace(space, &name),
                        None => name,
                    },
                    arguments: arguments_of(&item["arguments"]),
                    id: field(&item, "call_id")?,
                };
                match messages.last_mut() {
                    Some(m) if m.role == "assistant" => m.tool_calls.push(call),
                    _ => messages.push(ToolMessage {
                        tool_calls: vec![call],
                        ..assistant(&mut thought, String::new())
                    }),
                }
            }
            // A function may return images (a screenshot), as `input_image` parts of its output.
            Some("function_call_output") => messages.push(ToolMessage {
                tool_call_id: field(&item, "call_id")?,
                ..message("tool", result_of(&item["output"], history, images)?)
            }),
            // Its `reasoning_text` content as larch sends it, else its summary; encrypted content
            // is another server's.
            Some("reasoning") if history.thinks => {
                let texts = |key: &str| -> Vec<&str> {
                    (item[key].as_array().into_iter().flatten())
                        .filter_map(|part| part["text"].as_str())
                        .collect()
                };
                let text = match texts("content") {
                    t if t.is_empty() => texts("summary"),
                    t => t,
                };
                if !text.is_empty() {
                    thought = Some(text.concat());
                }
            }
            Some("reasoning") => {}
            kind => {
                return Err(bad(format!(
                    "{} input items are not supported",
                    kind.unwrap_or("untyped")
                )));
            }
        }
    }
    Ok(messages)
}

/// The name the model calls a namespace's function by, one flat name, as chat templates and the
/// call formats have no other: `mcp__calc` and `add_up` are `mcp__calc__add_up`.
fn in_namespace(space: &str, name: &str) -> String {
    format!("{space}__{name}")
}

/// Codex CLI's endpoint (OpenAI's Responses API), on the chat path: the same render, tools,
/// thinking and answer as `/v1/chat/completions`, in the Responses API's items and events.
fn responses(
    server: &Server,
    raw: &[u8],
    conn: &TcpStream,
    out: &mut &TcpStream,
) -> Result<(), Fail> {
    let req: ResponsesIn = body(raw)?;
    if req
        .previous_response_id
        .as_ref()
        .is_some_and(|v| !v.is_null())
    {
        return Err(bad(
            "previous_response_id is not supported: larch keeps no responses, so send the whole \
             input",
        ));
    }
    let format = req
        .text
        .as_ref()
        .map(|t| &t["format"])
        .filter(|f| !f.is_null());
    let schema = match format {
        None => None,
        Some(f) => match f["type"].as_str() {
            Some("text") => None,
            Some("json_object") => Some(json!({"type": "object"})),
            Some("json_schema") => Some(f["schema"].clone()),
            _ => return Err(bad(format!("text.format {f} is not supported"))),
        },
    };
    // Codex may list built-in tools (`web_search`, `local_shell`, a freeform `custom` one) beside
    // its functions; refusing the request would fail every turn, so they drop, and the model
    // never sees them. Its MCP servers' tools, and some of its own, come grouped in namespaces.
    // ponytail: map `custom` to a one-string-argument function when a Codex config relies on it.
    let (mut tools, mut spaces) = (Vec::new(), HashMap::new());
    let mut take = |t: &Value, space: Option<&str>| match t["type"].as_str() {
        Some("function") => {
            let mut name = t["name"].clone();
            if let (Some(space), Some(own)) = (space, t["name"].as_str()) {
                let flat = in_namespace(space, own);
                name = flat.as_str().into();
                spaces.insert(flat, (space.to_owned(), own.to_owned()));
            }
            tools.push(json!({"type": "function", "function": {
                "name": name, "description": t["description"], "parameters": t["parameters"],
            }}));
        }
        kind => eprintln!(
            "serve: /v1/responses leaves out a {} tool, which larch does not run",
            kind.unwrap_or("untyped")
        ),
    };
    for t in &req.tools {
        match (t["type"].as_str(), t["tools"].as_array()) {
            (Some("namespace"), Some(own)) => own.iter().for_each(|f| take(f, t["name"].as_str())),
            _ => take(t, None),
        }
    }
    let mode = match &req.tool_choice {
        None => Some(Mode::Auto),
        Some(c) => match (c.as_str(), c["name"].as_str()) {
            (Some("auto"), _) => Some(Mode::Auto),
            (Some("none"), _) => None,
            (Some("required"), _) => Some(Mode::Required),
            (None, Some(name)) if c["type"] == "function" => {
                Some(Mode::Named(match c["namespace"].as_str() {
                    Some(space) => in_namespace(space, name),
                    None => name.into(),
                }))
            }
            _ => return Err(bad(format!("tool_choice {c} is not supported"))),
        },
    };
    let effort = req.reasoning.as_ref().and_then(|r| r["effort"].as_str());
    let asked = effort.map(|e| e != "none").or(server.thinking);
    let thinking = server.thinking_for(asked, schema.is_some());
    let shows = server.shows(thinking);
    let one = req.parallel_tool_calls == Some(false);
    let (tools, calls, grammar, auto) =
        server.tools(tools, mode, schema.as_ref(), thinking, one)?;
    let (grammar, auto) = eos_grammar(req.ignore_eos, grammar, auto)?;
    let mut images = Vec::new();
    let messages = responses_input(
        req.input,
        req.instructions,
        &server.history(&tools),
        &mut images,
    )?;
    let prompt = render(server, messages, &tools, thinking, true, &images)?;
    let p = GenParams {
        max_tokens: max_tokens(server, req.max_output_tokens, prompt.tokens.len())?,
        temperature: req.temperature,
        top_p: req.top_p,
        grammar,
        stream_thinking: shows,
        ignore_eos: req.ignore_eos,
        ..GenParams::default()
    };
    let stream = server.generate(prompt, p, auto)?;
    let request = stream.request_id();
    let id = server.id("resp_", request);
    let created = now_ms() as u64 / 1000;
    // Every item's id is the response's, by kind and place, so a client can match its events.
    let item_id = |kind: &str, i: usize| format!("{}_{i}", server.id(&format!("{kind}_"), request));
    let reasoning = |i: usize, text: &str, status: &str| {
        json!({"type": "reasoning", "id": item_id("rs", i), "summary": [], "status": status,
            "content": [{"type": "reasoning_text", "text": text}]})
    };
    let message = |i: usize, text: &str, status: &str| {
        json!({"type": "message", "id": item_id("msg", i), "role": "assistant", "status": status,
            "content": [{"type": "output_text", "text": text, "annotations": []}]})
    };
    // A namespace's function goes back as it came: Codex runs it by both names, and knows no flat
    // one.
    let call = |i: usize, n: usize, c: &toolcall::ToolCall, arguments: &str, status: &str| {
        let mut item = json!({"type": "function_call", "id": item_id("fc", i),
            "call_id": server.call_id(request, n), "name": c.name, "arguments": arguments,
            "status": status});
        if let Some((space, name)) = spaces.get(&c.name) {
            item["namespace"] = space.as_str().into();
            item["name"] = name.as_str().into();
        }
        item
    };
    let response = |status: &str, output: &[Value], a: Option<&Answer>| {
        let length = a.is_some_and(|a| a.finish == Finish::Length && a.calls.is_empty());
        let status = if length { "incomplete" } else { status };
        json!({
            "id": id, "object": "response", "created_at": created, "status": status,
            "model": server.name, "output": output, "error": null,
            "incomplete_details": length.then(|| json!({"reason": "max_output_tokens"})),
            "usage": a.map(|a| responses_usage(a.usage)), "store": false,
        })
    };
    if !req.stream {
        let a = drive(stream, calls, &tools, |_| alive(conn))?;
        let mut output = Vec::new();
        if let Some(thought) = a.thinking.as_ref().filter(|t| shows && !t.is_empty()) {
            output.push(reasoning(output.len(), thought, "completed"));
        }
        if a.calls.is_empty() || !a.text.trim().is_empty() {
            output.push(message(output.len(), &a.text, "completed"));
        }
        for (n, c) in a.calls.iter().enumerate() {
            output.push(call(output.len(), n, c, &c.args.to_string(), "completed"));
        }
        return Ok(respond(
            out,
            200,
            &response("completed", &output, Some(&a)),
        )?);
    }
    start_events(out)?;
    let mut seq = 0u64;
    // Each event as the Responses API sends it: named by its type, numbered in order.
    let mut send = |out: &mut &TcpStream, mut v: Value| {
        v["sequence_number"] = seq.into();
        seq += 1;
        event(out, &v)
    };
    let created_event = response("in_progress", &[], None);
    for kind in ["response.created", "response.in_progress"] {
        send(out, json!({"type": kind, "response": created_event}))?;
    }
    // A text item's id, its event names and its part, for reasoning or for the answer.
    let text_item = |thinking: bool, i: usize| match thinking {
        true => (
            item_id("rs", i),
            "response.reasoning_text",
            json!({"type": "reasoning_text"}),
        ),
        false => (
            item_id("msg", i),
            "response.output_text",
            json!({"type": "output_text", "annotations": []}),
        ),
    };
    // The finished items, and the open one: whether it is reasoning, and its text so far.
    let mut output: Vec<Value> = Vec::new();
    let mut open: Option<(bool, String)> = None;
    // Answer text that is only whitespace so far, held until text with more shows: before a call
    // (Qwen writes blank lines ahead of `<tool_call>`) it opens no message, as unstreamed.
    let mut blank = String::new();
    // Ends the open item: its text's done event, its part's and its own.
    let close = |out: &mut &TcpStream,
                 send: &mut dyn FnMut(&mut &TcpStream, Value) -> io::Result<()>,
                 output: &mut Vec<Value>,
                 open: &mut Option<(bool, String)>|
     -> io::Result<()> {
        let Some((thinking, text)) = open.take() else {
            return Ok(());
        };
        let i = output.len();
        let (item_id, events, mut part) = text_item(thinking, i);
        part["text"] = text.as_str().into();
        let at = json!({"item_id": item_id, "output_index": i, "content_index": 0});
        let mut done = json!({"type": format!("{events}.done"), "text": text});
        if !thinking {
            done["logprobs"] = json!([]);
        }
        let part_done = json!({"type": "response.content_part.done", "part": part});
        for mut v in [done, part_done] {
            v.as_object_mut()
                .unwrap()
                .extend(at.as_object().unwrap().clone());
            send(out, v)?;
        }
        let item = match thinking {
            true => reasoning(i, &text, "completed"),
            false => message(i, &text, "completed"),
        };
        let done = json!({"type": "response.output_item.done", "output_index": i, "item": item});
        send(out, done)?;
        output.push(item);
        Ok(())
    };
    let result = drive(stream, calls, &tools, |piece| {
        let (piece, thinking) = match piece {
            Piece::Ping => return alive(conn).and_then(|()| ping(out)),
            // Text held back as a possible call sends nothing, so the client is asked directly.
            Piece::Text("") | Piece::Think("") => return alive(conn),
            Piece::Think(_) if !shows => return alive(conn),
            Piece::Text(piece) => (piece, false),
            Piece::Think(piece) => (piece, true),
        };
        let held;
        let piece = match open.as_ref() {
            Some((false, _)) => piece,
            _ if thinking => piece,
            _ => {
                blank.push_str(piece);
                if blank.trim().is_empty() {
                    return alive(conn);
                }
                held = std::mem::take(&mut blank);
                held.as_str()
            }
        };
        if open.as_ref().is_some_and(|(kind, _)| *kind != thinking) {
            close(out, &mut send, &mut output, &mut open)?;
        }
        let i = output.len();
        let (item_id, events, mut part) = text_item(thinking, i);
        if open.is_none() {
            let item = match thinking {
                true => reasoning(i, "", "in_progress"),
                false => message(i, "", "in_progress"),
            };
            let added =
                json!({"type": "response.output_item.added", "output_index": i, "item": item});
            send(out, added)?;
            part["text"] = "".into();
            send(
                out,
                json!({"type": "response.content_part.added", "item_id": item_id,
                "output_index": i, "content_index": 0, "part": part}),
            )?;
            open = Some((thinking, String::new()));
        }
        if let Some((_, text)) = open.as_mut() {
            text.push_str(piece);
        }
        let mut delta = json!({"type": format!("{events}.delta"), "item_id": item_id,
            "output_index": i, "content_index": 0, "delta": piece});
        if !thinking {
            delta["logprobs"] = json!([]);
        }
        send(out, delta)
    });
    match result {
        Ok(a) => {
            close(out, &mut send, &mut output, &mut open)?;
            if a.calls.is_empty() && !output.iter().any(|o| o["type"] == "message") {
                // An answer with no text and no call still ends in a message, as unstreamed.
                let i = output.len();
                let item = message(i, &blank, "completed");
                send(
                    out,
                    json!({"type": "response.output_item.added", "output_index": i,
                    "item": message(i, "", "in_progress")}),
                )?;
                send(
                    out,
                    json!({"type": "response.output_item.done", "output_index": i, "item": item}),
                )?;
                output.push(item);
            }
            for (n, c) in a.calls.iter().enumerate() {
                let (i, args) = (output.len(), c.args.to_string());
                let at = |mut v: Value| {
                    v["item_id"] = item_id("fc", i).into();
                    v["output_index"] = i.into();
                    v
                };
                send(
                    out,
                    json!({"type": "response.output_item.added", "output_index": i,
                    "item": call(i, n, c, "", "in_progress")}),
                )?;
                send(
                    out,
                    at(json!({"type": "response.function_call_arguments.delta", "delta": args})),
                )?;
                send(
                    out,
                    at(json!({"type": "response.function_call_arguments.done", "arguments": args})),
                )?;
                let item = call(i, n, c, &args, "completed");
                send(
                    out,
                    json!({"type": "response.output_item.done", "output_index": i, "item": item}),
                )?;
                output.push(item);
            }
            let done = response("completed", &output, Some(&a));
            let kind = match done["status"] == "incomplete" {
                true => "response.incomplete",
                false => "response.completed",
            };
            send(out, json!({"type": kind, "response": done}))?;
        }
        Err(Cut::Engine(e)) => {
            let (_, message) = engine_status(e);
            let mut failed = response("failed", &output, None);
            let code = overflow_code(&message).unwrap_or("server_error");
            failed["error"] = json!({"code": code, "message": message});
            send(out, json!({"type": "response.failed", "response": failed}))?;
        }
        Err(Cut::Client(e)) => return Err(e.into()),
    }
    Ok(())
}

/// The Responses API's usage: cached tokens are part of `input_tokens`, as in chat's usage.
fn responses_usage(u: Usage) -> Value {
    json!({
        "input_tokens": u.prompt_tokens,
        "input_tokens_details": {"cached_tokens": u.cached_tokens},
        "output_tokens": u.completion_tokens,
        "total_tokens": u.prompt_tokens + u.completion_tokens,
    })
}

/// A finished answer: its text up to its calls, the calls the parser read, and the engine's finish
/// and counts.
struct Answer {
    text: String,
    /// The withheld think blocks' text, when there was any.
    thinking: Option<String>,
    calls: Vec<toolcall::ToolCall>,
    finish: Finish,
    usage: Usage,
}

/// What [`drive`] hands its caller as an answer runs.
enum Piece<'a> {
    /// Nothing went out for [`PING`]: a stream sends its keepalive.
    Ping,
    /// Answer text safe to send; empty when the text so far is held back as a possible call, so a
    /// caller that streams nothing still notices the client leave.
    Text(&'a str),
    /// Think-block text, for a request with `stream_thinking`.
    Think(&'a str),
}

/// Runs `stream` to its end and returns the answer, handing `piece` each run of text as it becomes
/// safe to send: with `calls` set, the text before anything that may be a call, each call typed to
/// its spec in `tools` ([`toolcall::coerce`]). A piece may be
/// empty, so a caller that streams nothing still notices the client leave, and is `None` after
/// [`PING`] with nothing sent, so a stream can ping; an error from `piece` cancels the request.
fn drive(
    stream: TextStream,
    calls: Option<Calls>,
    tools: &[Value],
    mut piece: impl FnMut(Piece) -> io::Result<()>,
) -> Result<Answer, Cut> {
    let (cancel, request) = (stream.handle.canceller(), stream.request_id());
    let tool_wait = stream.tool_wait();
    // The stream blocks until the engine's next token, so it is read on a thread of its own and
    // every write stays on this one. It is never joined, so a client that leaves frees its
    // connection at once while the reader waits out the engine's step.
    // ponytail: a thread per answer, since TextStream has no recv_timeout (text.rs, F4's); read
    // the stream here once it gains one.
    let (tx, events) = mpsc::channel();
    thread::spawn(move || {
        for event in stream {
            if tx.send(event).is_err() {
                break;
            }
        }
    });
    let answer = answer(&events, request, calls, tools, &mut piece);
    // The client runs the tools and is back with their results in seconds. The engine parks the
    // turn before it sends Done, so this mark, sent after, lands on the parked sequence.
    if answer.as_ref().is_ok_and(|a| !a.calls.is_empty()) {
        tool_wait();
    }
    // At once: the reader holds the stream, and would drop it only at the engine's next event,
    // after a whole prefill.
    if answer.is_err() {
        cancel.cancel();
    }
    answer
}

/// [`drive`]'s loop over the events its reader thread forwards.
fn answer(
    events: &mpsc::Receiver<TextEvent>,
    request: u64,
    read: Option<Calls>,
    tools: &[Value],
    piece: &mut impl FnMut(Piece) -> io::Result<()>,
) -> Result<Answer, Cut> {
    let (mut text, mut sent, mut quiet) = (String::new(), 0, Instant::now());
    loop {
        // Checked per event too: text held back as a possible call arrives but sends nothing.
        if quiet.elapsed() >= PING {
            piece(Piece::Ping).map_err(Cut::Client)?;
            quiet = Instant::now();
        }
        let event = match events.recv_timeout(PING.saturating_sub(quiet.elapsed())) {
            Ok(event) => event,
            Err(RecvTimeoutError::Timeout) => continue,
            // The engine thread is gone.
            Err(RecvTimeoutError::Disconnected) => {
                return Err(Cut::Engine(EngineError::NotReady(HealthState::Failed)));
            }
        };
        match event {
            TextEvent::Prefilled { .. } => {}
            TextEvent::Thinking { delta } => {
                piece(Piece::Think(&delta)).map_err(Cut::Client)?;
                quiet = Instant::now();
            }
            TextEvent::Text { delta, .. } => {
                text.push_str(&delta);
                let safe = read.map_or(text.len(), |c| hold(c.family, &text, sent));
                piece(Piece::Text(&text[sent..safe])).map_err(Cut::Client)?;
                if safe > sent {
                    quiet = Instant::now();
                }
                sent = safe;
            }
            TextEvent::Done {
                finish,
                usage,
                timings,
                thinking,
                ..
            } => {
                // Kept out of the API body: picks forced past the model's 64 candidates, the number
                // a grammar's operator watches.
                if timings.grammar_forced > 0 {
                    eprintln!(
                        "serve: request {request}: grammar forced {} tokens",
                        timings.grammar_forced
                    );
                }
                let (end, mut calls) =
                    read.map_or((text.len(), Vec::new()), |c| split(c.family, tools, &text));
                // m12 under Codex, after a tool result: it wrote its call inside the think block
                // and ended there, so the turn went out empty. An answer with neither text nor a
                // call makes the calls its reasoning ends with, by the agent's rule: one that
                // words follow, or that `max_tokens` cut the reasoning after, was only considered.
                let mut thinking = thinking;
                if calls.is_empty()
                    && text.trim().is_empty()
                    && finish == Finish::Eos
                    && let (Some(c), Some(thought)) = (read, &mut thinking)
                    && let Some((at, found)) = match c.family {
                        Family::Qwen3 => toolcall::terminal_calls(c.family, thought),
                        // The others' calls have no closing tag: one ends with its JSON.
                        _ if !thought.trim_end().ends_with(['}', ']']) => None,
                        _ => Some(split(c.family, tools, thought)).filter(|(_, c)| !c.is_empty()),
                    }
                {
                    thought.truncate(at);
                    calls = found;
                }
                if read.is_some_and(|c| c.one) {
                    calls.truncate(1);
                }
                for c in &mut calls {
                    toolcall::coerce(c, tools, read.is_some_and(|r| r.xml));
                }
                let end = end.max(sent);
                piece(Piece::Text(&text[sent..end])).map_err(Cut::Client)?;
                text.truncate(end);
                return Ok(Answer {
                    text,
                    thinking,
                    calls,
                    finish,
                    usage,
                });
            }
            TextEvent::Error(e) => return Err(Cut::Engine(e)),
        }
    }
}

/// Where text that may start a call begins: a marker, a marker cut off by the end of the text so
/// far, or for Llama and Mistral a line that starts like JSON (their calls may come bare,
/// `toolcall::parse`). Nothing from there streams until the parser reads the whole answer. The
/// text before `sent` already streamed, so neither starts there and only the rest is scanned.
fn hold(family: Family, text: &str, sent: usize) -> usize {
    let rest = &text[sent..];
    // Every opening the parser reads as a call: Qwen3's `<function-call>` streamed as text, then
    // came again as the call.
    let mut at = rest.len();
    for (open, _) in family.wrappers() {
        let cut = (1..open.len()).rev().find(|&k| rest.ends_with(&open[..k]));
        at = at.min(rest.find(open).unwrap_or(rest.len()));
        at = at.min(cut.map_or(rest.len(), |k| rest.len() - k));
    }
    if family != Family::Qwen3 {
        // The first line start in `rest` is its own start only when a line ended right before it.
        let skip = usize::from(sent > 0 && !text[..sent].ends_with('\n'));
        if let Some(line) = toolcall::line_starts(rest).skip(skip).find(|&i| {
            let line = rest[i..].trim_start();
            line.is_empty() || line.starts_with(['{', '['])
        }) {
            at = at.min(line);
        }
    }
    sent + at
}

/// The byte where the answer's text ends, and its calls: none, and all of it text, when the
/// parser finds no call or a broken one. Only a Qwen model takes several calls in one turn
/// (`Session::set_several_tool_calls`); the others keep their first. A Llama or Mistral call
/// without its marker is JSON like any other, so it is a call only when it names one of `tools`.
fn split(family: Family, tools: &[Value], text: &str) -> (usize, Vec<toolcall::ToolCall>) {
    let parsed = toolcall::parse(family, text, false);
    let named = |c: &toolcall::ToolCall| {
        !matches!(family, Family::Llama3 | Family::Mistral)
            || text.contains(family.marker())
            || tools.iter().any(|t| t["function"]["name"] == *c.name)
    };
    let Some(first) = parsed.call.filter(named) else {
        return (text.len(), Vec::new());
    };
    let end = match family {
        // `text_before` joins every text message, those after the call too, so the text ends
        // where the first message opens.
        Family::Inkling => text.find("<|message_model|>").unwrap_or(text.len()),
        // The parser trims; its text before the call starts at the answer's first visible byte
        // (the stream withholds think blocks, so none comes first).
        _ => text.len() - text.trim_start().len() + parsed.text_before.len(),
    };
    let end = text[..end].trim_end().len();
    (end, [first].into_iter().chain(parsed.later).collect())
}

/// Err once the client has hung up, so a non-streamed answer stops when nobody waits for it.
fn alive(conn: &TcpStream) -> io::Result<()> {
    let mut byte = [0];
    conn.set_nonblocking(true)?;
    let peek = conn.peek(&mut byte);
    conn.set_nonblocking(false)?;
    match peek {
        Ok(0) => Err(io::ErrorKind::ConnectionAborted.into()),
        Err(e) if e.kind() != io::ErrorKind::WouldBlock => Err(e),
        _ => Ok(()),
    }
}

fn error_body(api: Api, status: u16, message: &str) -> Value {
    match api {
        Api::OpenAi => {
            let kind = if status < 500 {
                "invalid_request_error"
            } else {
                "server_error"
            };
            let code = overflow_code(message);
            json!({"error": {"message": message, "type": kind, "param": null, "code": code}})
        }
        Api::Anthropic => {
            let kind = match status {
                400 | 411 | 431 => "invalid_request_error",
                401 => "authentication_error",
                403 => "permission_error",
                404 => "not_found_error",
                413 => "request_too_large",
                429 => "rate_limit_error",
                503 => "overloaded_error",
                _ => "api_error",
            };
            json!({"type": "error", "error": {"type": kind, "message": message}})
        }
    }
}

fn error(out: &mut impl Write, api: Api, status: u16, message: &str) -> io::Result<()> {
    respond(out, status, &error_body(api, status, message))
}

fn respond(out: &mut impl Write, status: u16, body: &Value) -> io::Result<()> {
    send(out, status, "application/json", body.to_string().as_bytes())
}

/// One whole response in one write; every connection carries one request.
fn send(out: &mut impl Write, status: u16, kind: &str, body: &[u8]) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        411 => "Length Required",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    out.write_all(&[head.as_bytes(), body].concat())
}

fn start_events(out: &mut impl Write) -> io::Result<()> {
    out.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
          Connection: close\r\n\r\n",
    )
}

/// One OpenAI server-sent event.
fn data(out: &mut impl Write, v: &Value) -> io::Result<()> {
    out.write_all(format!("data: {v}\n\n").as_bytes())
}

/// An OpenAI stream's keepalive: a comment, which SSE parsers skip.
fn ping(out: &mut impl Write) -> io::Result<()> {
    out.write_all(b": ping\n\n")
}

/// One Anthropic server-sent event, named by its `type`.
fn event(out: &mut impl Write, v: &Value) -> io::Result<()> {
    let name = v["type"].as_str().unwrap_or_default();
    out.write_all(format!("event: {name}\ndata: {v}\n\n").as_bytes())
}

#[cfg(test)]
mod tests {
    mod calls;
    mod clients;

    /// Explicit seats win. Long manual windows prioritize one chat; ordinary shared serving
    /// keeps the previous drafter and Qwen 4 defaults, including the environment opt-out.
    #[test]
    fn seats_come_from_the_set_then_the_flag_then_the_long_context_or_drafter() {
        use super::{SERVE_DRAFTER_SEATS, serve_seats};
        let (d, q) = (Some(SERVE_DRAFTER_SEATS), None);
        for (asked, set, drafter, qwen4, env_off, want) in [
            (None, false, true, false, false, d),
            (None, false, true, true, false, q),
            (None, false, false, true, false, q),
            (None, false, true, false, true, None),
            (None, false, false, true, true, None),
            (None, false, false, false, false, None),
            (Some(4), false, true, false, false, Some(4)),
            (Some(4), false, false, true, false, Some(4)),
            (Some(4), false, false, false, true, Some(4)),
            (Some(4), true, true, false, false, None),
            (None, true, true, false, false, None),
            (None, true, false, true, false, None),
        ] {
            assert_eq!(
                serve_seats(asked, set, drafter, qwen4, env_off, false),
                want,
                "{asked:?} {set} {drafter} {qwen4} {env_off}"
            );
        }
        for qwen4 in [false, true] {
            for drafter in [false, true] {
                assert_eq!(
                    serve_seats(None, false, drafter, qwen4, false, true),
                    Some(1)
                );
                assert_eq!(
                    serve_seats(Some(8), false, drafter, qwen4, false, true),
                    Some(8)
                );
                assert_eq!(
                    serve_seats(Some(8), true, drafter, qwen4, false, true),
                    None
                );
                assert_eq!(serve_seats(None, false, drafter, qwen4, true, true), None);
            }
        }
    }

    #[test]
    fn manual_context_retries_only_memory_refusals_when_enabled() {
        use super::{load_for_context, manual_context};
        use crate::{LoadError, LoadOptions};
        use larch_records::knob_id;
        let mut load = LoadOptions::new("fake".into(), larch_kernels::CPU);
        load.knob_overrides = vec![(knob_id::MAX_CONTEXT, 262_144.0)];
        let manual = manual_context(&load).unwrap();
        for fallback in [false, true] {
            let mut seen = Vec::new();
            let mut log = Vec::new();
            let got = load_for_context(
                load.clone(),
                manual,
                fallback,
                |opts| {
                    let context = opts.knob_overrides[0].1 as u32;
                    seen.push(context);
                    if context > 65_536 {
                        Err(LoadError::DoesNotFit {
                            need: u64::from(context),
                            have: 65_536,
                        })
                    } else {
                        Ok(context)
                    }
                },
                &mut log,
            );
            if fallback {
                assert_eq!(got.unwrap(), 65_536);
                assert_eq!(seen, [262_144, 131_072, 65_536]);
                let log = String::from_utf8(log).unwrap();
                assert!(log.contains("WARNING: 262144-token context does not fit"));
                assert!(log.contains("needs 262144 bytes, 65536 available"));
                assert!(log.contains("retrying 65536"));
            } else {
                let error = format!("{:#}", got.unwrap_err());
                assert!(error.contains("262144-token"));
                assert!(error.contains("needs 262144 bytes, 65536 available"));
                assert!(error.contains("use --fit-context"));
                assert!(log.is_empty());
                assert_eq!(seen, [262_144]);
            }
        }
        let mut attempts = 0;
        let got = load_for_context(
            load.clone(),
            manual,
            true,
            |_| {
                attempts += 1;
                Err::<(), _>(LoadError::Io)
            },
            &mut Vec::new(),
        );
        let error = format!("{:#}", got.unwrap_err());
        assert!(error.contains("I/O error reading the model"));
        assert!(error.contains("262144 context tokens"));
        assert_eq!(attempts, 1);
        let mut seen = Vec::new();
        let got = load_for_context(
            load.clone(),
            manual,
            true,
            |opts| {
                seen.push(opts.knob_overrides[0].1 as u32);
                Err::<(), _>(LoadError::DoesNotFit { need: 2, have: 1 })
            },
            &mut Vec::new(),
        );
        let error = format!("{:#}", got.unwrap_err());
        assert!(error.contains("131072-token context (requested 262144)"));
        assert!(error.contains("Reducing the context did not reduce the memory required"));
        assert!(error.contains("needs 2 bytes, 1 available"));
        assert_eq!(seen, [262_144, 131_072]);

        let mut seen = Vec::new();
        let got = load_for_context(
            load.clone(),
            manual,
            true,
            |opts| {
                let context = opts.knob_overrides[0].1 as u32;
                seen.push(context);
                Err::<(), _>(LoadError::DoesNotFit {
                    need: u64::from(context),
                    have: 1,
                })
            },
            &mut Vec::new(),
        );
        let error = format!("{:#}", got.unwrap_err());
        assert!(error.contains("32768-token context (requested 262144)"));
        assert!(error.contains("No further context fallback is available"));
        assert!(!error.contains("Use --fit-context"));
        assert_eq!(seen, [262_144, 131_072, 65_536, 32_768]);
        load.knob_overrides.insert(0, (knob_id::MAX_CONTEXT, 511.0));
        assert!(manual_context(&load).is_err());
    }

    #[test]
    fn startup_reports_the_effective_window() {
        use super::report_context;
        let mut log = Vec::new();
        report_context(&mut log, Some(262_144), 65_536).unwrap();
        assert_eq!(
            String::from_utf8(log).unwrap(),
            "larch: WARNING: context fallback: requested 262144 tokens; serving 65536 tokens instead (model or memory limit)\n"
        );
        let mut log = Vec::new();
        report_context(&mut log, Some(65_536), 65_536).unwrap();
        assert_eq!(
            String::from_utf8(log).unwrap(),
            "larch: requested 65536 context tokens; serving 65536\n"
        );
        let mut log = Vec::new();
        report_context(&mut log, None, 65_536).unwrap();
        assert_eq!(
            String::from_utf8(log).unwrap(),
            "larch: automatic context: serving 65536 tokens\n"
        );
    }

    use std::{
        net::Shutdown,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        time::Instant,
    };

    use clap::Parser;
    use larch_engine::{EngineOptions, start_with};
    use larch_kernels::{CPU, KError, KvPool, Stream, Tensor};
    use larch_model::{
        ChatTemplate, FakeModel, Model, ModelConfig, StepBatch, Tokenizer, gguf::Gguf, tiny,
    };

    use super::*;

    /// Says the scripted tokens one per logits row, then the end of turn, taking `pace` per pass;
    /// `steps` counts the passes, so a test sees whether the engine still runs a request.
    struct Script {
        cfg: ModelConfig,
        said: Arc<Mutex<VecDeque<u32>>>,
        eos: u32,
        steps: Arc<AtomicUsize>,
        pace: Duration,
        /// Unscripted rows get random logits instead of the end of turn, so sampling at temperature
        /// 1 walks a grammar freely.
        noise: Arc<AtomicBool>,
        rng: u64,
    }

    impl Model for Script {
        fn config(&self) -> &ModelConfig {
            &self.cfg
        }

        fn forward(
            &mut self,
            s: &Stream,
            b: &StepBatch,
            _kv: &KvPool,
            logits: &Tensor,
        ) -> Result<(), KError> {
            self.steps.fetch_add(1, Ordering::SeqCst);
            thread::sleep(self.pace);
            let vocab = self.cfg.vocab as usize;
            let mut l = vec![0f32; b.logits_rows.shape()[0] as usize * vocab];
            let mut said = self.said.lock().unwrap();
            for row in l.chunks_mut(vocab) {
                match said.pop_front() {
                    Some(id) => row[id as usize] = 100.0,
                    None if self.noise.load(Ordering::SeqCst) => row.iter_mut().for_each(|v| {
                        self.rng = (self.rng.wrapping_mul(6364136223846793005))
                            .wrapping_add(1442695040888963407);
                        *v = (self.rng >> 40) as f32 / (1u64 << 21) as f32;
                    }),
                    None => row[self.eos as usize] = 100.0,
                }
            }
            s.upload(logits.buffer(), logits.offset(), &l)
        }
    }

    /// A served Llama 3.1 vocabulary (so the Llama 3 call format) whose model says what `say` scripts.
    struct Fixture {
        server: &'static Server,
        port: u16,
        tokenizer: Tokenizer,
        said: Arc<Mutex<VecDeque<u32>>>,
        steps: Arc<AtomicUsize>,
        noise: Arc<AtomicBool>,
    }

    impl Fixture {
        fn new(key: Option<&str>, pace: Duration) -> Self {
            Self::with(key, pace, |_| {})
        }

        /// [`Fixture::new`] with `edit` applied to the server before it serves.
        fn with(key: Option<&str>, pace: Duration, edit: impl FnOnce(&mut Server)) -> Self {
            Self::with_tokens(key, pace, &[], edit)
        }

        /// [`Fixture::with`] on a vocabulary that ends in `extra`, tokens (`<think>`) a script says
        /// by id: the vocabulary's size plus their place in `extra`. `=TAG` is a user-defined
        /// token, whose text shows, as Qwen's `<think>` is; any other is a control token.
        fn with_tokens(
            key: Option<&str>,
            pace: Duration,
            extra: &[&str],
            edit: impl FnOnce(&mut Server),
        ) -> Self {
            use larch_model::gguf::Value as V;
            let mut g = Gguf::parse(&std::fs::read(tiny::TOKENIZER_GGUF).unwrap()).unwrap();
            for (k, v) in g.kv.iter_mut() {
                match (k.as_str(), v) {
                    ("tokenizer.ggml.tokens", V::Arr(tokens)) => {
                        let text = |t: &&str| V::Str(t.trim_start_matches('=').into());
                        tokens.extend(extra.iter().map(text));
                    }
                    ("tokenizer.ggml.token_type", V::Arr(types)) => {
                        let kind = |t: &&str| V::I32(3 + i32::from(t.starts_with('=')));
                        types.extend(extra.iter().map(kind));
                    }
                    _ => {}
                }
            }
            let kv: Vec<_> = g.kv.into_iter().collect();
            let none: &[(String, Vec<u64>, u32, Vec<u8>)] = &[];
            let g = Gguf::parse(&larch_model::gguf::write(&kv, none)).unwrap();
            let tokenizer = Tokenizer::from_gguf(&g).unwrap();
            let vocab = g
                .get("tokenizer.ggml.tokens")
                .unwrap()
                .as_arr()
                .unwrap()
                .len();
            let mut cfg = FakeModel::new(vocab as u32).config().clone();
            // The tiny vocabulary spends many tokens on a tool list.
            cfg.ctx_train = 1 << 16;
            let (said, steps, noise) = (Arc::default(), Arc::default(), Arc::default());
            let model = Script {
                cfg,
                said: Arc::clone(&said),
                eos: tokenizer.eos().unwrap(),
                steps: Arc::clone(&steps),
                pace,
                noise: Arc::clone(&noise),
                rng: 1,
            };
            let mut opts = EngineOptions::new("fake".into(), CPU);
            // The agent clients' recorded prompts run to 45k tokens of the tiny vocabulary.
            opts.max_context = 1 << 16;
            let engine = start_with(opts, Box::new(move |_, _, _| Ok(Box::new(model)))).unwrap();
            let template = ChatTemplate::from_gguf(&g, &tokenizer).unwrap();
            let larch = Larch::from_engine(engine, Tokenizer::from_gguf(&g).unwrap(), template);
            let mut server = Server::new(larch, "fake".into(), key.map(String::from), None);
            edit(&mut server);
            let server: &'static Server = Box::leak(Box::new(server));
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            thread::spawn(move || serve(server, listener));
            Self {
                server,
                port,
                tokenizer,
                said,
                steps,
                noise,
            }
        }

        /// Serves `larch` (a loaded model) as `larch serve` does.
        fn serving(larch: Larch, tokenizer: Tokenizer) -> Self {
            Self::serving_as(larch, tokenizer, |_| {})
        }

        fn serving_as(larch: Larch, tokenizer: Tokenizer, set: impl FnOnce(&mut Server)) -> Self {
            let mut server = Server::new(larch, "tiny".into(), None, None);
            set(&mut server);
            let server: &'static Server = Box::leak(Box::new(server));
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            thread::spawn(move || serve(server, listener));
            Self {
                server,
                port,
                tokenizer,
                said: Arc::default(),
                steps: Arc::default(),
                noise: Arc::default(),
            }
        }

        fn say(&self, text: &str) {
            let ids = self.tokenizer.encode(text, false);
            self.said.lock().unwrap().extend(ids);
        }

        fn send(&self, method: &str, path: &str, headers: &str, body: &str) -> TcpStream {
            let mut conn = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
            let len = body.len();
            let request = format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{headers}Content-Length: {len}\r\n\r\n{body}"
            );
            conn.write_all(request.as_bytes()).unwrap();
            conn
        }

        /// One request; the status and the body.
        fn call(&self, method: &str, path: &str, headers: &str, body: &str) -> (u16, String) {
            let mut response = String::new();
            let mut conn = self.send(method, path, headers, body);
            let read = conn.read_to_string(&mut response);
            read.unwrap_or_else(|e| panic!("{method} {path} {body}: {e}"));
            let (head, body) = response.split_once("\r\n\r\n").unwrap();
            (head[9..12].parse().unwrap(), body.into())
        }

        fn post(&self, path: &str, body: &Value) -> (u16, String) {
            self.call("POST", path, "", &body.to_string())
        }
    }

    /// The JSON of every server-sent event, `[DONE]` left out.
    fn events(body: &str) -> Vec<Value> {
        let lines = body.lines().filter_map(|l| l.strip_prefix("data: "));
        let json = lines.filter(|d| *d != "[DONE]");
        json.map(|d| serde_json::from_str(d).unwrap()).collect()
    }

    fn json(body: &str) -> Value {
        serde_json::from_str(body).unwrap()
    }

    fn weather() -> Value {
        json!({"type": "function", "function": {"name": "get_weather", "description": "Weather now",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}})
    }

    const CALL: &str = r#"{"name": "get_weather", "parameters": {"city": "Paris"}}"#;
    const QWEN_CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": \
                             {\"city\": \"Paris\"}}\n</tool_call>";

    /// The id of the first `extra` token of [`Fixture::with_tokens`].
    fn first_extra() -> u32 {
        let g = Gguf::parse(&std::fs::read(tiny::TOKENIZER_GGUF).unwrap()).unwrap();
        g.get("tokenizer.ggml.tokens")
            .unwrap()
            .as_arr()
            .unwrap()
            .len() as u32
    }

    #[test]
    fn chat_answers_plain_and_streamed_alike() {
        let f = Fixture::new(None, Duration::ZERO);
        let (status, body) = f.call("GET", "/v1/models", "", "");
        assert_eq!(
            (status, json(&body)["data"][0]["id"].clone()),
            (200, json!("fake"))
        );
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 0});
        f.say("Hello there");
        let (status, body) = f.post("/v1/chat/completions", &req);
        assert_eq!(status, 200, "{body}");
        let v = json(&body);
        assert_eq!(v["choices"][0]["message"]["content"], "Hello there");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        let completion = v["usage"]["completion_tokens"].as_u64().unwrap();
        assert!(completion > 0);

        let mut req = req;
        req["stream"] = true.into();
        req["stream_options"] = json!({"include_usage": true});
        f.say("Hello there");
        let (status, body) = f.post("/v1/chat/completions", &req);
        assert_eq!(status, 200);
        assert!(body.ends_with("data: [DONE]\n\n"));
        let chunks = events(&body);
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        let text: String = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(text, "Hello there");
        assert_eq!(
            chunks[chunks.len() - 2]["choices"][0]["finish_reason"],
            "stop"
        );
        assert_eq!(
            chunks.last().unwrap()["usage"]["completion_tokens"],
            completion
        );
    }

    /// A base URL without /v1 or with a trailing slash reaches the same routes, the root says what
    /// runs there, a model is retrieved by any name, and a null field is an absent one.
    #[test]
    fn clients_reach_the_routes_however_they_spell_them() {
        let f = Fixture::new(None, Duration::ZERO);
        let (status, body) = f.call("GET", "/", "", "");
        assert_eq!(status, 200);
        assert!(body.contains("/v1"), "{body}");
        assert_eq!(f.call("GET", "/models", "", "").0, 200);
        let (status, body) = f.call("GET", "/v1/models/anything", "", "");
        assert_eq!((status, json(&body)["id"].clone()), (200, json!("fake")));
        let req = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello", "tool_calls": null},
                {"role": "user", "content": "again"},
            ],
            "tools": null, "stream": null, "stop": null, "logprobs": null,
        });
        for path in ["/chat/completions", "/v1/chat/completions/"] {
            f.say("Hello there");
            let (status, body) = f.post(path, &req);
            assert_eq!(status, 200, "{path}: {body}");
            assert_eq!(
                json(&body)["choices"][0]["message"]["content"],
                "Hello there"
            );
        }
        assert_eq!(f.call("GET", "/v1/nothing", "", "").0, 404);
    }

    #[test]
    fn chat_returns_tool_calls() {
        let f = Fixture::new(None, Duration::ZERO);
        let req =
            json!({"messages": [{"role": "user", "content": "weather?"}], "tools": [weather()]});
        f.say(CALL);
        let (status, body) = f.post("/v1/chat/completions", &req);
        assert_eq!(status, 200, "{body}");
        let v = json(&body);
        let message = &v["choices"][0]["message"];
        assert_eq!(message["content"], Value::Null);
        let call = &message["tool_calls"][0];
        assert_eq!(call["function"]["name"], "get_weather");
        // Nine characters, or a Mistral template refuses the call when it comes back.
        assert_eq!(call["id"].as_str().map(str::len), Some(9));
        let args: Value =
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"city": "Paris"}));
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");

        // The call goes back as history with its result, and the next answer streams; the call
        // markup itself never streams as text.
        let mut next = req.clone();
        next["messages"] = json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": "18 C"},
        ]);
        next["stream"] = true.into();
        f.say("It is 18 C.");
        let (status, body) = f.post("/v1/chat/completions", &next);
        assert_eq!(status, 200, "{body}");
        let text: String = events(&body)
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(text, "It is 18 C.");
        next["messages"] = json!([{"role": "user", "content": "weather?"}]);
        f.say(CALL);
        let (_, body) = f.post("/v1/chat/completions", &next);
        let chunks = events(&body);
        assert!(chunks.iter().all(|c| {
            c["choices"][0]["delta"]["content"]
                .as_str()
                .is_none_or(str::is_empty)
        }));
        let calls = chunks
            .iter()
            .find_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array().cloned());
        assert_eq!(calls.unwrap()[0]["function"]["name"], "get_weather");
        assert_eq!(
            chunks.last().unwrap()["choices"][0]["finish_reason"],
            "tool_calls"
        );
    }

    /// A client that resends its conversation as one raw prompt goes on in the conversation it
    /// started, as a chat does, so its KV parks (and may move to disk) instead of living only in
    /// the prefix cache; a prompt that repeats none starts another.
    #[test]
    fn raw_prompts_keep_their_conversation() {
        let f = Fixture::new(None, Duration::ZERO);
        let started = || (f.server.convs.lock().unwrap()).started;
        let before = started();
        f.say("a b");
        let first = json!({"prompt": [5, 6, 7, 8], "max_tokens": 2});
        assert_eq!(f.post("/v1/completions", &first).0, 200);
        assert_eq!(started(), before + 1);
        f.say("c");
        let next = json!({"prompt": [5, 6, 7, 8, 9, 10, 11], "max_tokens": 1});
        assert_eq!(f.post("/v1/completions", &next).0, 200);
        assert_eq!(
            started(),
            before + 1,
            "the longer prompt goes on in the same conversation"
        );
        f.say("d");
        let other = json!({"prompt": [12, 13, 14], "max_tokens": 1});
        assert_eq!(f.post("/v1/completions", &other).0, 200);
        assert_eq!(started(), before + 2);
        // Kept whole, as a prompt with no chat history end known ([`Conv::whole`]).
        let whole = |history: &[u32]| {
            let convs = f.server.convs.lock().unwrap();
            let c = convs.list.iter().find(|c| c.history == history);
            c.map(|c| c.whole)
        };
        assert_eq!(whole(&[12, 13, 14]), Some(true));
        // A rendered chat whose next turn renders the answer where the generation prompt was,
        // differently from it (as Qwen's template does with its think block).
        let rt = &f.server.larch.runtime;
        let user = [ToolMessage {
            role: "user".into(),
            content: "hi there".into(),
            ..ToolMessage::default()
        }];
        let first = rt.encode_messages(&user, &[], None).unwrap();
        let end = rt.history_end(&first) as usize;
        assert!(end > 0 && end < first.len());
        f.say("e");
        assert_eq!(
            f.post(
                "/v1/completions",
                &json!({"prompt": first, "max_tokens": 1})
            )
            .0,
            200
        );
        assert_eq!(started(), before + 3);
        assert_eq!(
            whole(&first[..end]),
            Some(false),
            "a rendered chat's history"
        );
        let mut next = first[..end].to_vec();
        next.extend([20, 21, 22, 23]);
        assert!(!next.starts_with(&first));
        f.say("f");
        assert_eq!(
            f.post("/v1/completions", &json!({"prompt": next, "max_tokens": 1}))
                .0,
            200
        );
        assert_eq!(
            started(),
            before + 3,
            "the next turn goes on in the rendered chat's conversation"
        );
    }

    #[test]
    fn completions_take_a_raw_prompt() {
        let f = Fixture::new(None, Duration::ZERO);
        f.say("a b c d");
        let (status, body) = f.post("/v1/completions", &json!({"prompt": "x", "max_tokens": 2}));
        assert_eq!(status, 200, "{body}");
        let v = json(&body);
        assert_eq!(v["object"], "text_completion");
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        assert_eq!(v["usage"]["completion_tokens"], 2);
        f.said.lock().unwrap().clear();
        f.say("ok");
        // A cap past what the context holds after the prompt runs to its end.
        let req = json!({"prompt": [1, 2, 3], "stream": true, "max_tokens": 1 << 16});
        let (_, body) = f.post("/v1/completions", &req);
        let text: String = events(&body)
            .iter()
            .filter_map(|c| c["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(text, "ok");
    }

    /// Think blocks stream apart from the answer: OpenAI's `reasoning_content`, Anthropic's
    /// `thinking` block when the request turned thinking on, and nothing when it is off.
    #[test]
    fn thinking_streams_apart_from_the_answer() {
        let f = Fixture::with_tokens(None, Duration::ZERO, &["<think>", "</think>"], |s| {
            s.thinks = true;
        });
        let g = Gguf::parse(&std::fs::read(tiny::TOKENIZER_GGUF).unwrap()).unwrap();
        let base = g
            .get("tokenizer.ggml.tokens")
            .unwrap()
            .as_arr()
            .unwrap()
            .len() as u32;
        let (open, close) = (base, base + 1);
        let say = || {
            f.said.lock().unwrap().push_back(open);
            f.say("pondering");
            f.said.lock().unwrap().push_back(close);
            f.say("Hello");
        };
        let user = json!([{"role": "user", "content": "hi"}]);
        let reasoning = |events: &[Value], key: &str| -> String {
            (events.iter())
                .filter_map(|e| e["choices"][0]["delta"][key].as_str())
                .collect()
        };

        say();
        let (_, body) = f.post(
            "/v1/chat/completions",
            &json!({"messages": user, "stream": true}),
        );
        let ev = events(&body);
        assert!(
            reasoning(&ev, "reasoning_content").contains("pondering"),
            "{body}"
        );
        assert_eq!(reasoning(&ev, "content"), "Hello", "{body}");

        say();
        let (_, body) = f.post("/v1/chat/completions", &json!({"messages": user}));
        let message = &json(&body)["choices"][0]["message"];
        assert!(
            message["reasoning_content"]
                .as_str()
                .unwrap()
                .contains("pondering")
        );
        assert_eq!(message["content"], "Hello");

        say();
        let off = json!({"messages": user, "stream": true, "reasoning_effort": "none"});
        let (_, body) = f.post("/v1/chat/completions", &off);
        assert!(!body.contains("pondering"), "{body}");

        let starts = |body: &str| -> Vec<Value> {
            (events(body).into_iter())
                .filter(|e| e["type"] == "content_block_start")
                .map(|e| json!([e["index"], e["content_block"]["type"]]))
                .collect()
        };
        let ask = |thinking: Value| {
            let mut req = json!({"max_tokens": 100, "stream": true, "messages": user});
            if !thinking.is_null() {
                req["thinking"] = thinking;
            }
            say();
            f.post("/v1/messages", &req).1
        };
        let body = ask(json!({"type": "adaptive"}));
        assert_eq!(
            starts(&body),
            [json!([0, "thinking"]), json!([1, "text"])],
            "{body}"
        );
        let thought: String = (events(&body).iter())
            .filter_map(|e| e["delta"]["thinking"].as_str())
            .collect();
        assert!(thought.contains("pondering"), "{body}");
        // Anthropic's default is no thinking, and `omitted` keeps the text back.
        for thinking in [
            Value::Null,
            json!({"type": "adaptive", "display": "omitted"}),
        ] {
            let body = ask(thinking);
            assert_eq!(starts(&body), [json!([0, "text"])], "{body}");
            assert!(!body.contains("pondering"), "{body}");
        }
        let (status, _) = f.post(
            "/v1/messages",
            &json!({"max_tokens": 1, "messages": user, "thinking": {"type": "sometimes"}}),
        );
        assert_eq!(status, 400);
    }

    /// The request's choice reaches the template: Qwen 3.5 renders an empty think block with
    /// thinking off, and an Anthropic request without `thinking` renders as off.
    #[test]
    fn a_request_turns_thinking_on_and_off() {
        let (larch, tokenizer) = tiny_model(larch_model::Arch::Llama);
        let f = Fixture::serving(larch, tokenizer);
        let user = json!([{"role": "user", "content": "hi"}]);
        let count = |thinking: Value| {
            let mut req = json!({"messages": user});
            if !thinking.is_null() {
                req["thinking"] = thinking;
            }
            let (_, body) = f.post("/v1/messages/count_tokens", &req);
            json(&body)["input_tokens"].as_u64().unwrap()
        };
        let (on, off) = (
            count(json!({"type": "enabled", "budget_tokens": 1024})),
            count(Value::Null),
        );
        assert!(off > on, "off {off} on {on}");
        assert_eq!(count(json!({"type": "disabled"})), off);
        let prompt = |extra: Value| {
            let mut req = json!({"messages": user, "max_tokens": 1});
            req.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let (status, body) = f.post("/v1/chat/completions", &req);
            assert_eq!(status, 200, "{body}");
            json(&body)["usage"]["prompt_tokens"].as_u64().unwrap()
        };
        assert_eq!(prompt(json!({})), on);
        for off_ in [
            json!({"reasoning_effort": "none"}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"think": false}),
        ] {
            assert_eq!(prompt(off_.clone()), off, "{off_}");
        }
        assert_eq!(prompt(json!({"reasoning_effort": "high"})), on);
    }

    /// A prompt that ends with the template's generation prompt, thinking on or off, has its chat
    /// history's length as its history end, however the client rendered it: a raw completion of
    /// a rendered chat then saves a hybrid's checkpoint where its next turn can load it. Any other
    /// prompt has none.
    #[test]
    fn a_rendered_prompt_has_its_history_end() {
        let (larch, _) = tiny_model(larch_model::Arch::Llama);
        let rt = &larch.runtime;
        let user = [ToolMessage {
            role: "user".into(),
            content: "hi there".into(),
            ..ToolMessage::default()
        }];
        for thinking in [None, Some(false)] {
            let prompt = rt.encode_messages(&user, &[], thinking).unwrap();
            let end = rt.history_len(&user, &[], thinking, &prompt);
            assert!(end > 0 && (end as usize) < prompt.len(), "{thinking:?}");
            assert_eq!(rt.history_end(&prompt), end, "{thinking:?}");
        }
        assert_eq!(rt.history_end(&rt.tokenizer.encode("hi there", false)), 0);
    }

    #[test]
    fn a_completion_streams_the_think_block_its_prompt_opens() {
        let (larch, tokenizer) =
            crate::text::tests::thinker_and_tokenizer("{{ messages[-1].content }}<think>");
        let f = Fixture::serving(larch, tokenizer);
        // The model writes `<x></think>\n\n<a0><a1>` after `<think>`: the block is text too.
        let req = json!({"prompt": "q<think>", "stream": true, "max_tokens": 8, "temperature": 0});
        let (status, body) = f.post("/v1/completions", &req);
        assert_eq!(status, 200, "{body}");
        let text: Vec<_> = (events(&body).iter())
            .filter_map(|c| c["choices"][0]["text"].as_str().map(String::from))
            .filter(|t| !t.is_empty())
            .collect();
        assert_eq!(text.concat(), "<x></think>\n\n<a0><a1>", "{body}");
        assert_eq!(text[0], "<x>", "the block's first token comes first");
    }

    #[test]
    fn messages_speak_anthropic() {
        let f = Fixture::new(None, Duration::ZERO);
        let tool = json!({"name": "get_weather", "description": "Weather now",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}});
        let req = json!({"max_tokens": 100, "system": [{"type": "text", "text": "Be brief."}],
            "messages": [{"role": "user", "content": "weather?"}], "tools": [tool]});
        f.say(CALL);
        let (status, body) = f.post("/v1/messages", &req);
        assert_eq!(status, 200, "{body}");
        let v = json(&body);
        assert_eq!(v["type"], "message");
        assert_eq!(v["stop_reason"], "tool_use");
        let block = &v["content"][0];
        assert_eq!(
            (&block["type"], &block["name"]),
            (&json!("tool_use"), &json!("get_weather"))
        );
        assert_eq!(block["input"], json!({"city": "Paris"}));
        assert_eq!(block["id"].as_str().map(str::len), Some(9));
        assert!(v["usage"]["input_tokens"].as_u64().unwrap() > 0);

        let mut next = req.clone();
        next["messages"] = json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [block]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": block["id"], "content": "18 C"}]},
        ]);
        next["stream"] = true.into();
        f.say("It is 18 C.");
        let (status, body) = f.post("/v1/messages", &next);
        assert_eq!(status, 200, "{body}");
        let names: Vec<_> = body
            .lines()
            .filter_map(|l| l.strip_prefix("event: "))
            .collect();
        assert_eq!(names[0], "message_start");
        assert_eq!(names[names.len() - 2..], ["message_delta", "message_stop"]);
        let all = events(&body);
        let text: String = all
            .iter()
            .filter_map(|e| e["delta"]["text"].as_str())
            .collect();
        assert_eq!(text, "It is 18 C.");
        assert_eq!(all[all.len() - 2]["delta"]["stop_reason"], "end_turn");

        next["messages"] = json!([{"role": "user", "content": "weather?"}]);
        f.say(CALL);
        let (_, body) = f.post("/v1/messages", &next);
        let all = events(&body);
        let start = all
            .iter()
            .find(|e| e["type"] == "content_block_start")
            .unwrap();
        assert_eq!(start["content_block"]["type"], "tool_use");
        let input: String = all
            .iter()
            .filter_map(|e| e["delta"]["partial_json"].as_str())
            .collect();
        assert_eq!(json(&input), json!({"city": "Paris"}));
        assert_eq!(all[all.len() - 2]["delta"]["stop_reason"], "tool_use");
    }

    #[test]
    fn keys_and_refusals_answer_in_each_api_shape() {
        let f = Fixture::new(Some("sesame"), Duration::ZERO);
        let chat = json!({"messages": [{"role": "user", "content": "hi"}]}).to_string();
        let (status, body) = f.call("POST", "/v1/chat/completions", "", &chat);
        assert_eq!(
            (status, json(&body)["error"]["type"].clone()),
            (401, json!("invalid_request_error"))
        );
        let wrong = "x-api-key: sesamf\r\n";
        let (status, body) = f.call("POST", "/v1/messages", wrong, "{}");
        assert_eq!(
            (status, json(&body)["error"]["type"].clone()),
            (401, json!("authentication_error"))
        );
        assert_eq!(f.call("GET", "/health", "", "").0, 200);
        // A client waiting for 100 Continue hears the refusal instead, and never sends its body.
        let mut conn = TcpStream::connect(("127.0.0.1", f.port)).unwrap();
        let head = "POST /v1/chat/completions HTTP/1.1\r\nExpect: 100-continue\r\n\
                    Content-Length: 9000000\r\n\r\n";
        conn.write_all(head.as_bytes()).unwrap();
        let mut response = String::new();
        conn.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 401"), "{response}");
        let lower = "authorization: bearer sesame\r\n";
        assert_eq!(f.call("GET", "/v1/models", lower, "").0, 200);
        let key = "Authorization: Bearer sesame\r\n";
        assert_eq!(f.call("GET", "/v1/models", key, "").0, 200);
        assert_eq!(f.call("GET", "/api/status", "", "").0, 401);
        assert_eq!(f.call("GET", "/api/status", key, "").0, 200);
        assert_eq!(f.call("GET", "/nope", key, "").0, 404);
        // Adaptive mode's switch is the server's like the rest, and takes only its three plans.
        let plan = |p: &str| format!(r#"{{"plan": "{p}"}}"#);
        assert_eq!(
            f.call("POST", "/api/memory-plan", "", &plan("front")).0,
            401
        );
        assert_eq!(
            f.call("POST", "/api/memory-plan", key, &plan("sideways")).0,
            400
        );
        for refused in [
            json!({"messages": [{"role": "user", "content": "hi"}], "n": 2}),
            json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": true}),
            json!({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}),
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}),
            // A cap past the context is clamped; a prompt past it is still refused.
            json!({"messages": [{"role": "user", "content": "a ".repeat(1 << 16)}],
                "max_tokens": 32000}),
        ] {
            let (status, body) = f.call("POST", "/v1/chat/completions", key, &refused.to_string());
            assert_eq!(status, 400, "{refused}: {body}");
            // Anthropic's words, which Claude Code compacts its conversation on, and OpenAI's code,
            // which Codex does; no code for any other refusal.
            let error = &json(&body)["error"];
            let message = error["message"].as_str().unwrap();
            let overflow = refused["max_tokens"] == 32000;
            assert_eq!(
                message.starts_with("prompt is too long: "),
                overflow,
                "{body}"
            );
            let code = overflow.then_some("context_length_exceeded");
            assert_eq!(error["code"], json!(code), "{body}");
        }
        let long = json!({"input": "a ".repeat(1 << 16)}).to_string();
        let (status, body) = f.call("POST", "/v1/responses", key, &long);
        assert_eq!(status, 400, "{body}");
        assert_eq!(
            json(&body)["error"]["code"],
            "context_length_exceeded",
            "{body}"
        );
        let (status, _) = f.call("POST", "/v1/chat/completions", key, "{");
        assert_eq!(status, 400);
        let image = json!({"max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "image"}]}]});
        let (status, body) = f.call(
            "POST",
            "/v1/messages",
            "x-api-key: sesame\r\n",
            &image.to_string(),
        );
        assert_eq!((status, json(&body)["type"].clone()), (400, json!("error")));
        // Structured output is held to its schema; effort alone changes nothing.
        let n =
            json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]});
        let format = json!({"type": "json_schema", "schema": n});
        for structured in [
            json!({"output_config": {"format": format, "effort": "high"}}),
            json!({"output_format": format}),
        ] {
            let mut req =
                json!({"max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]});
            req.as_object_mut()
                .unwrap()
                .extend(structured.as_object().unwrap().clone());
            let (status, body) = f.call(
                "POST",
                "/v1/messages",
                "x-api-key: sesame\r\n",
                &req.to_string(),
            );
            assert_eq!(status, 200, "{req}: {body}");
            let text = json(&body)["content"][0]["text"].as_str().map(json);
            assert!(text.is_some_and(|v| v["n"].is_i64()), "{body}");
        }
        // A forced call is held to its tool.
        let forced = json!({"max_tokens": 100, "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "t", "input_schema": {}}], "tool_choice": {"type": "any"}});
        let (status, body) = f.call(
            "POST",
            "/v1/messages",
            "x-api-key: sesame\r\n",
            &forced.to_string(),
        );
        assert_eq!(status, 200, "{body}");
        let block = &json(&body)["content"][0];
        assert_eq!((&block["name"], &block["input"]), (&json!("t"), &json!({})));
        let chat = json!({"messages": [{"role": "user", "content": "hi"}], "tools": [weather()],
            "tool_choice": "required"});
        let (status, body) = f.call("POST", "/v1/chat/completions", key, &chat.to_string());
        assert_eq!(status, 200, "{body}");
        let call = &json(&body)["choices"][0]["message"]["tool_calls"][0]["function"];
        assert_eq!(call["name"], "get_weather");

        // One grammar per request; schemas without a regex, and unknown tools, are refused with
        // the reason, in each API's shape.
        let user = json!([{"role": "user", "content": "hi"}]);
        let all_of =
            json!({"type": "object", "properties": {"n": {"allOf": [{"type": "integer"}]}}});
        let openai_all_of =
            json!([{"type": "function", "function": {"name": "n", "parameters": all_of}}]);
        let schema = json!({"type": "json_schema", "json_schema": {"schema": {"type": "object"}}});
        for (refused, says) in [
            (
                json!({"messages": user, "tools": [weather()], "tool_choice": "required",
                "response_format": schema}),
                "one grammar",
            ),
            (
                json!({"messages": user, "tools": [weather()],
                "tool_choice": {"type": "function", "function": {"name": "nope"}}}),
                "nope",
            ),
            (
                json!({"messages": user, "tools": openai_all_of, "tool_choice": "required"}),
                "allOf",
            ),
            (
                json!({"messages": user, "tool_choice": "required"}),
                "no tools",
            ),
        ] {
            let (status, body) = f.call("POST", "/v1/chat/completions", key, &refused.to_string());
            let error = &json(&body)["error"];
            assert_eq!(
                (status, &error["type"]),
                (400, &json!("invalid_request_error")),
                "{body}"
            );
            assert!(error["message"].as_str().unwrap().contains(says), "{body}");
        }
        let tool = json!([{"name": "t", "input_schema": {}}]);
        for (refused, says) in [
            (
                json!({"tools": tool, "tool_choice": {"type": "any"}, "output_format": format}),
                "one grammar",
            ),
            (
                json!({"tools": tool, "tool_choice": {"type": "tool", "name": "nope"}}),
                "nope",
            ),
            (
                json!({"tools": [{"name": "n", "input_schema": all_of}], "tool_choice": {"type": "any"}}),
                "allOf",
            ),
        ] {
            let mut req = json!({"max_tokens": 5, "messages": user});
            req.as_object_mut()
                .unwrap()
                .extend(refused.as_object().unwrap().clone());
            let (status, body) = f.call(
                "POST",
                "/v1/messages",
                "x-api-key: sesame\r\n",
                &req.to_string(),
            );
            let error = &json(&body)["error"];
            assert_eq!(
                (status, &error["type"]),
                (400, &json!("invalid_request_error")),
                "{body}"
            );
            assert!(error["message"].as_str().unwrap().contains(says), "{body}");
        }
        // The engine's grammar refusals say why too.
        for (code, says) in [
            (invalid::GRAMMAR_SIZE, "too large"),
            (invalid::GRAMMAR_PATTERN, "not a regex"),
        ] {
            let (status, message) = engine_status(EngineError::InvalidRequest(code));
            assert!(status == 400 && message.contains(says), "{message}");
        }
    }

    /// Tools without free strings, so a random walk through their grammar ends well inside
    /// `max_tokens`: under random logits a string closes about once per vocabulary size.
    fn forced_tools() -> Vec<Value> {
        let weather = json!({"type": "object", "properties": {
            "city": {"enum": ["Paris", "Oslo"]}, "days": {"type": "integer"},
            "metric": {"type": "boolean"}}, "required": ["city", "days"]});
        let search = json!({"type": "object", "properties": {
            "limit": {"type": ["integer", "null"]},
            "tags": {"type": "array", "items": {"type": "number"}}}, "required": ["tags"]});
        [("get_weather", weather), ("search", search)]
            .map(|(name, parameters)| {
                json!({"type": "function", "function": {"name": name, "parameters": parameters}})
            })
            .into()
    }

    /// OpenAI function specs as Anthropic tools.
    fn anthropic_tools(tools: &[Value]) -> Vec<Value> {
        let tool = |f: &Value| json!({"name": f["name"], "input_schema": f["parameters"]});
        tools.iter().map(|t| tool(&t["function"])).collect()
    }

    /// Whether `args` fits tool `name` of [`forced_tools`].
    fn fits(name: &str, args: &Value) -> bool {
        let Some(o) = args.as_object() else {
            return false;
        };
        let int = |v: &Value| v.is_i64() || v.is_u64();
        let only = |keys: &[&str]| o.keys().all(|k| keys.contains(&k.as_str()));
        match name {
            "get_weather" => {
                only(&["city", "days", "metric"])
                    && matches!(
                        o.get("city").and_then(Value::as_str),
                        Some("Paris" | "Oslo")
                    )
                    && o.get("days").is_some_and(int)
                    && o.get("metric").is_none_or(Value::is_boolean)
            }
            "search" => {
                only(&["limit", "tags"])
                    && o.get("limit").is_none_or(|l| l.is_null() || int(l))
                    && (o.get("tags").and_then(Value::as_array))
                        .is_some_and(|t| t.iter().all(Value::is_number))
            }
            _ => false,
        }
    }

    /// A reply's calls as (name, arguments), from either API's body, streamed or not.
    fn calls_of(path: &str, stream: bool, body: &str) -> Vec<(String, Value)> {
        let pair = |name: &Value, args: Value| (name.as_str().unwrap().to_owned(), args);
        let openai = |c: &Value| {
            let f = &c["function"];
            pair(&f["name"], json(f["arguments"].as_str().unwrap()))
        };
        match (path, stream) {
            ("/v1/chat/completions", false) => (json(body)["choices"][0]["message"]["tool_calls"])
                .as_array()
                .map_or(Vec::new(), |c| c.iter().map(openai).collect()),
            ("/v1/chat/completions", true) => events(body)
                .iter()
                .filter_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array().cloned())
                .flatten()
                .map(|c| openai(&c))
                .collect(),
            (_, false) => (json(body)["content"].as_array().unwrap().iter())
                .filter(|b| b["type"] == "tool_use")
                .map(|b| pair(&b["name"], b["input"].clone()))
                .collect(),
            (_, true) => {
                let all = events(body);
                let names = (all.iter()).filter(|e| e["content_block"]["type"] == "tool_use");
                let args = all
                    .iter()
                    .filter_map(|e| e["delta"]["partial_json"].as_str());
                (names.zip(args))
                    .map(|(e, a)| pair(&e["content_block"]["name"], json(a)))
                    .collect()
            }
        }
    }

    /// IR-07c: under random logits at temperature 1, every forced reply is one call that fits its
    /// tool's schema, in both API shapes, streamed (odd seeds) or not. Anthropic's request has no
    /// seed; the engine seeds it with the request id.
    #[test]
    fn forced_calls_always_validate() {
        let f = Fixture::new(None, Duration::ZERO);
        f.noise.store(true, Ordering::SeqCst);
        let tools = forced_tools();
        let anthropic = anthropic_tools(&tools);
        let user = json!([{"role": "user", "content": "go"}]);
        let (mut names, started) = (std::collections::BTreeSet::new(), Instant::now());
        for seed in 0..50u64 {
            let stream = seed % 2 == 1;
            for (path, req) in [
                (
                    "/v1/chat/completions",
                    json!({"messages": user, "tools": tools,
                    "tool_choice": "required", "temperature": 1.0, "seed": seed,
                    "max_tokens": 400, "stream": stream}),
                ),
                (
                    "/v1/messages",
                    json!({"messages": user, "tools": anthropic,
                    "tool_choice": {"type": "any"}, "temperature": 1.0, "max_tokens": 400,
                    "stream": stream}),
                ),
            ] {
                let (status, body) = f.post(path, &req);
                assert_eq!(status, 200, "{body}");
                let calls = calls_of(path, stream, &body);
                assert!(
                    calls.len() == 1 && fits(&calls[0].0, &calls[0].1),
                    "{path} seed {seed}: {body}"
                );
                names.insert(calls[0].0.clone());
            }
        }
        assert_eq!(names.len(), 2, "the walk is random: both tools come up");
        eprintln!("100 forced requests in {:?}", started.elapsed());
    }

    /// A named tool is the one called; a JSON answer fits its schema; a JSON object ends where the
    /// object does.
    #[test]
    fn named_calls_and_json_answers_hold() {
        let f = Fixture::new(None, Duration::ZERO);
        f.noise.store(true, Ordering::SeqCst);
        let tools = forced_tools();
        let anthropic = anthropic_tools(&tools);
        let user = json!([{"role": "user", "content": "go"}]);
        let named = json!({"type": "function", "function": {"name": "search"}});
        for (path, req) in [
            (
                "/v1/chat/completions",
                json!({"messages": user, "tools": tools,
                "tool_choice": named, "temperature": 1.0, "max_tokens": 400}),
            ),
            (
                "/v1/messages",
                json!({"messages": user, "tools": anthropic,
                "tool_choice": {"type": "tool", "name": "search"}, "temperature": 1.0,
                "max_tokens": 400}),
            ),
        ] {
            let (status, body) = f.post(path, &req);
            assert_eq!(status, 200, "{body}");
            let calls = calls_of(path, false, &body);
            assert!(
                calls.len() == 1 && calls[0].0 == "search" && fits("search", &calls[0].1),
                "{body}"
            );
        }
        let schema = &tools[0]["function"]["parameters"];
        let format = json!({"type": "json_schema", "schema": schema});
        let answers = [
            (
                "/v1/chat/completions",
                json!({"messages": user, "temperature": 1.0, "max_tokens": 400,
                "response_format": {"type": "json_schema",
                    "json_schema": {"name": "w", "schema": schema, "strict": true}}}),
            ),
            (
                "/v1/messages",
                json!({"messages": user, "temperature": 1.0, "max_tokens": 400,
                "output_config": {"format": format}}),
            ),
            (
                "/v1/messages",
                json!({"messages": user, "temperature": 1.0, "max_tokens": 400,
                "output_format": format, "tools": anthropic}),
            ),
        ];
        for (path, req) in answers {
            let (status, body) = f.post(path, &req);
            assert_eq!(status, 200, "{body}");
            let v = json(&body);
            let text = match path {
                "/v1/messages" => &v["content"][0]["text"],
                _ => &v["choices"][0]["message"]["content"],
            };
            assert!(fits("get_weather", &json(text.as_str().unwrap())), "{body}");
        }
        f.noise.store(false, Ordering::SeqCst);
        f.say(r#"{"a": 1} and then some"#);
        let req = json!({"messages": user, "response_format": {"type": "json_object"}});
        let (status, body) = f.post("/v1/chat/completions", &req);
        f.said.lock().unwrap().clear();
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            json(&body)["choices"][0]["message"]["content"],
            r#"{"a": 1}"#
        );
    }

    /// `--tool-grammar`: under random logits at temperature 1, every Auto call in the JSON body
    /// fits its tool's schema; without it the same reply holds no call that fits.
    #[test]
    fn tool_grammar_holds_auto_calls_in_the_json_body() {
        for held in [true, false] {
            let f = Fixture::with(None, Duration::ZERO, |s| {
                (s.family, s.tool_grammar) = (Some(Family::Qwen3), held);
            });
            f.noise.store(true, Ordering::SeqCst);
            for seed in 0..20u64 {
                f.say("<tool_call>\n");
                let req = json!({"messages": [{"role": "user", "content": "go"}],
                    "tools": forced_tools(), "temperature": 1.0, "seed": seed, "max_tokens": 300});
                let (status, body) = f.post("/v1/chat/completions", &req);
                assert_eq!(status, 200, "{body}");
                let calls = calls_of("/v1/chat/completions", false, &body);
                // The grammar re-arms after a call, so random text may start another.
                let fit = !calls.is_empty() && calls.iter().all(|(name, args)| fits(name, args));
                assert_eq!(fit, held, "held={held} seed {seed}: {body}");
            }
        }
    }

    /// A keyless server answers this machine only: a foreign Host (DNS rebinding) or a web
    /// page's Origin is refused before the body is read; loopback names and no headers pass.
    #[test]
    fn a_keyless_server_refuses_a_foreign_host_or_origin() {
        let f = Fixture::new(None, Duration::ZERO);
        let req = json!({"model": "fake", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
            .to_string();
        for headers in [
            "Host: evil.example:8080\r\n",
            "Host: 127.0.0.1.evil.example\r\n",
            "Host: 127.0.0.1:8080\r\nOrigin: https://evil.example\r\n",
            "Origin: null\r\n",
        ] {
            let (status, body) = f.call("POST", "/v1/chat/completions", headers, &req);
            assert_eq!(status, 403, "{headers}: {body}");
        }
        for headers in [
            "",
            "Host: 127.0.0.1:8080\r\n",
            "Host: localhost\r\nOrigin: http://localhost:8080\r\n",
            "Host: [::1]:8080\r\nOrigin: http://[::1]:8080\r\n",
        ] {
            f.say("ok");
            let (status, body) = f.call("POST", "/v1/chat/completions", headers, &req);
            assert_eq!(status, 200, "{headers}: {body}");
        }
    }

    #[test]
    fn loopback_authorities() {
        for ok in [
            "localhost",
            "LOCALHOST:1",
            "127.0.0.1",
            "127.8.9.1:80",
            "[::1]",
            "[::1]:8080",
        ] {
            assert!(loopback_authority(ok), "{ok}");
        }
        for no in [
            "evil.example",
            "127.0.0.1.evil.example",
            "localhost.evil",
            "10.0.0.1:80",
            "[::2]",
            "",
            "127.0.0.1:junk",
            "localhost:",
            "localhost:80/x",
            "[::1]junk",
            "[::1",
        ] {
            assert!(!loopback_authority(no), "{no}");
        }
    }

    /// `--tool-grammar` with a tool list past the grammar's size limit (Claude Code's 12 tools and
    /// a renamed copy of each, as MCP servers add): the request runs without the grammar.
    #[test]
    fn a_tool_list_too_large_for_the_grammar_runs_without_it() {
        let f = Fixture::with(None, Duration::ZERO, |s| {
            (s.family, s.tool_grammar) = (Some(Family::Qwen3), true);
        });
        let recorded = json(include_str!("../tests/serve-claude-code.json"));
        let tools = recorded["tools"].as_array().unwrap();
        let copies = tools.iter().map(|t| {
            let mut t = t.clone();
            t["name"] = json!(format!("{}_2", t["name"].as_str().unwrap()));
            t
        });
        let tools: Vec<Value> = tools.iter().cloned().chain(copies).collect();
        let req = json!({"model": "fake", "max_tokens": 64, "tools": tools,
            "messages": [{"role": "user", "content": "hi"}]});
        f.say("Hello.");
        let (status, body) = f.call("POST", "/v1/messages", CLAUDE_CODE, &req.to_string());
        assert_eq!(status, 200, "{body}");
        assert_eq!(json(&body)["content"][0]["text"], "Hello.", "{body}");
    }

    /// Inkling 2 thinks in a message of its own, which `</think>` never closes: a forced or named
    /// call holds from the first token, however a request asks, and keeps the thinking it asks, as
    /// a JSON answer does. Its reasoning items are not replayed in Qwen's `<think>` block.
    #[test]
    fn a_forced_inkling_call_holds_from_the_first_token() {
        let f = Fixture::with(None, Duration::ZERO, |s| {
            (s.family, s.thinks) = (Some(Family::Inkling), true);
        });
        let s = f.server;
        let named = Mode::Named("get_weather".into());
        for mode in [Mode::Required, named] {
            for asked in [None, Some(true), Some(false)] {
                let thinking = s.thinking_for(asked, false);
                assert_eq!(thinking, asked, "{mode:?} {asked:?}");
                let Ok((_, _, grammar, _)) =
                    s.tools(forced_tools(), Some(mode.clone()), None, thinking, false)
                else {
                    panic!("{mode:?}: refused");
                };
                assert_eq!(grammar.unwrap().trigger, None, "{mode:?} {asked:?}");
            }
        }
        assert_eq!(s.thinking_for(Some(true), true), Some(true));
        assert_eq!(s.thinking_for(None, false), None);
        assert!(!s.replays_reasoning());
        let qwen = Fixture::with(None, Duration::ZERO, |s| {
            (s.family, s.thinks) = (Some(Family::Qwen3), true);
        });
        assert_eq!(qwen.server.thinking_for(None, false), None);
        assert_eq!(qwen.server.thinking_for(Some(true), true), Some(false));
        assert!(qwen.server.replays_reasoning());
    }

    /// Inkling 2's effort sits before the whole chat, so a request that switched it had the chat
    /// read again from its first token: a forced call, a JSON answer and an Auto reply over the
    /// same messages render the same prompt.
    #[test]
    fn inkling_forced_json_and_auto_requests_render_one_prompt() {
        let template = "Thinking effort level: {{ reasoning_effort | default('0.9') }}\n\
                        {{ messages[-1].content }}{{ bos_token }}";
        let (larch, _) = crate::text::tests::thinker_and_tokenizer(template);
        let mut s = Server::new(larch, "inkling".into(), None, None);
        assert!(
            s.thinks,
            "the effort template renders thinking off differently"
        );
        s.family = Some(Family::Inkling);
        let schema = json!({"type": "object"});
        let message = ToolMessage {
            role: "user".into(),
            content: "hi".into(),
            ..ToolMessage::default()
        };
        for asked in [None, Some(true)] {
            let kinds = [
                (Mode::Auto, None),
                (Mode::Required, None),
                (Mode::Auto, Some(&schema)),
            ];
            let prompts: Vec<_> = (kinds.into_iter())
                .map(|(mode, schema)| {
                    let thinking = s.thinking_for(asked, schema.is_some());
                    let Ok((tools, ..)) =
                        s.tools(forced_tools(), Some(mode), schema, thinking, false)
                    else {
                        panic!("{asked:?}: refused");
                    };
                    let Ok(r) = render(&s, vec![message.clone()], &tools, thinking, true, &[])
                    else {
                        panic!("{asked:?}: no render");
                    };
                    r.tokens
                })
                .collect();
            assert!(prompts.iter().all(|p| *p == prompts[0]), "{asked:?}");
        }
    }

    /// The XML body: with thinking on, a forced call arms after `</think>`, and Auto keeps calls
    /// well-formed; both come back with their values typed. A JSON answer stays held to its end.
    #[test]
    fn xml_calls_come_back_typed() {
        let f = Fixture::with(None, Duration::ZERO, |s| {
            (s.family, s.xml, s.thinks) = (Some(Family::Qwen3), true, true);
        });
        let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                    <parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let user = json!([{"role": "user", "content": "go"}]);
        for choice in [json!("required"), json!("auto")] {
            f.say(&format!("<think>\nweather, then\n</think>\n\n{call}"));
            let req = json!({"messages": user, "tools": forced_tools(), "tool_choice": choice});
            let (status, body) = f.post("/v1/chat/completions", &req);
            assert_eq!(status, 200, "{body}");
            let calls = calls_of("/v1/chat/completions", false, &body);
            let typed = json!({"city": "Paris", "days": 3});
            assert_eq!(
                calls,
                [("get_weather".to_owned(), typed)],
                "{choice}: {body}"
            );
        }
        f.say(r#"{"a": 1} and then some"#);
        let req = json!({"messages": user, "response_format": {"type": "json_object"}});
        let (status, body) = f.post("/v1/chat/completions", &req);
        f.said.lock().unwrap().clear();
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            json(&body)["choices"][0]["message"]["content"],
            r#"{"a": 1}"#
        );
    }

    #[test]
    fn status_reads_the_traffic_off_the_ring() {
        let f = Fixture::new(None, Duration::ZERO);
        f.say("Hello there");
        let req = json!({"messages": [{"role": "user", "content": "hi"}]});
        let (_, body) = f.post("/v1/chat/completions", &req);
        let generated = json(&body)["usage"]["completion_tokens"].as_f64().unwrap();
        // The engine publishes a request's span as it ends, which may trail the answer.
        let deadline = Instant::now() + Duration::from_secs(5);
        let v = loop {
            let (status, body) = f.call("GET", "/api/status", "", "");
            assert_eq!(status, 200, "{body}");
            let v = json(&body);
            if v["traffic"]["requests"] == 1 || Instant::now() > deadline {
                break v;
            }
            thread::sleep(Duration::from_millis(20));
        };
        assert_eq!(v["traffic"]["requests"], 1, "{v}");
        assert_eq!(v["traffic"]["gen_tokens"].as_f64(), Some(generated));
        assert_eq!(v["requests"][0]["finish"], "eos");
        // The chart's buckets hold each generated token once.
        let tok_s = v["throughput"]["tok_s"].as_array().unwrap();
        let tokens: f64 = tok_s
            .iter()
            .map(|t| t.as_f64().unwrap() * BUCKET_MS / 1e3)
            .sum();
        assert!(
            (tokens - generated).abs() < 1e-6 * generated,
            "{tokens} != {generated}"
        );
        let names: Vec<_> = v["knobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| &k["name"])
            .collect();
        assert!(names.contains(&&json!("max_context")), "{names:?}");
    }

    #[test]
    fn a_client_that_leaves_cancels_its_request() {
        let f = Fixture::new(None, Duration::from_millis(5));
        let still = |f: &Fixture| {
            let before = f.steps.load(Ordering::SeqCst);
            thread::sleep(Duration::from_millis(300));
            before == f.steps.load(Ordering::SeqCst)
        };
        let words = "word ".repeat(400);
        // The third answer looks like a call from its first token, so nothing of it streams.
        let call = format!(r#"{{"name": "get_weather", "parameters": {{"city": "{words}"#);
        for (stream, said) in [(true, &words), (false, &words), (true, &call)] {
            f.said.lock().unwrap().clear();
            f.say(said);
            let req = json!({"messages": [{"role": "user", "content": "go"}], "stream": stream,
                "tools": [weather()]});
            let mut conn = f.send("POST", "/v1/chat/completions", "", &req.to_string());
            if stream {
                // The answer has started: its first chunk, naming the role, is in.
                let (mut seen, mut b) = (String::new(), [0; 256]);
                while !seen.contains("assistant") {
                    let n = conn.read(&mut b).unwrap();
                    assert!(n > 0, "{seen}");
                    seen.push_str(&String::from_utf8_lossy(&b[..n]));
                }
            } else {
                thread::sleep(Duration::from_millis(50));
            }
            drop(conn);
            thread::sleep(Duration::from_millis(100));
            assert!(
                still(&f),
                "stream {stream}, {said:.12}: the engine still runs the request"
            );
            assert!(
                f.said.lock().unwrap().len() > 100,
                "stream {stream}, {said:.12}"
            );
        }
    }

    #[test]
    fn streams_ping_while_a_prompt_prefills() {
        // Every pass, the prefill's too, outlasts two pings (a second apart under test).
        let f = Fixture::new(None, Duration::from_secs(2));
        let messages = json!([{"role": "user", "content": "hi"}]);
        // One token, which the prefill's pass samples.
        let anthropic = json!({"max_tokens": 1, "messages": messages, "stream": true});
        let openai = json!({"max_tokens": 1, "messages": messages, "stream": true});
        for (path, req, ping, text) in [
            ("/v1/messages", anthropic, "event: ping\n", "text_delta"),
            (
                "/v1/chat/completions",
                openai,
                ": ping\n",
                r#""delta":{"content":"#,
            ),
        ] {
            f.say("ok");
            let (status, body) = f.post(path, &req);
            assert_eq!(status, 200, "{body}");
            let at = |s: &str| body.find(s).unwrap_or_else(|| panic!("{s:?} in {body}"));
            assert!(at(ping) < at(text), "{body}");
        }
    }

    #[test]
    fn system_entries_fold_into_one_leading_system_message() {
        let m = |role: &str, content: &str| ToolMessage {
            role: role.into(),
            content: content.into(),
            ..ToolMessage::default()
        };
        let folded = fold_system(vec![
            m("system", "A"),
            m("user", "hi"),
            // Claude Code's per-turn effort entry carries no text.
            m("system", ""),
            m("system", "B"),
            m("assistant", "yo"),
        ]);
        let got: Vec<_> = folded
            .iter()
            .map(|m| (m.role.as_str(), m.content.as_str()))
            .collect();
        assert_eq!(
            got,
            [("system", "A\n\nB"), ("user", "hi"), ("assistant", "yo")]
        );
        assert_eq!(fold_system(vec![m("user", "hi")]).len(), 1);
        // An empty system prompt stays one.
        let empty = fold_system(vec![m("system", ""), m("user", "hi")]);
        assert_eq!((empty[0].role.as_str(), empty.len()), ("system", 2));
    }

    /// The headers Claude Code sends besides its key, with a beta larch has never heard of.
    const CLAUDE_CODE: &str = "anthropic-version: 2023-06-01\r\nanthropic-beta: \
        claude-code-20250219,interleaved-thinking-2025-05-14,context-management-2025-06-27,\
        advanced-tool-use-2025-11-20,effort-2025-11-24,not-yet-invented-2099-01-01\r\n";

    #[test]
    fn agent_clients_get_well_formed_answers() {
        // One real request from each client (tests/serve-*.json): a system prompt, its tools and a
        // tool call round trip, streamed with max_tokens 32000, more than the context holds.
        let f = Fixture::new(None, Duration::ZERO);
        let file = "/home/user/project/notes.txt";
        let clients = [
            (
                include_str!("../tests/serve-claude-code.json"),
                "Read",
                json!({"file_path": file}),
            ),
            (
                include_str!("../tests/serve-qwen-code.json"),
                "read_file",
                json!({"file_path": file}),
            ),
            (
                include_str!("../tests/serve-opencode.json"),
                "read",
                json!({"filePath": file}),
            ),
        ];
        for (recorded, tool, args) in clients {
            let mut req = json(recorded);
            let anthropic = req.get("system").is_some();
            let (path, headers) = if anthropic {
                ("/v1/messages?beta=true", CLAUDE_CODE)
            } else {
                ("/v1/chat/completions", "")
            };
            let post = |req: &Value, say: &str| {
                f.say(say);
                let (status, body) = f.call("POST", path, headers, &req.to_string());
                assert_eq!(status, 200, "{tool}: {body}");
                body
            };
            let call = json!({"name": tool, "parameters": args}).to_string();
            let body = post(&req, &call);
            let all = events(&body);
            let messages = req["messages"].as_array_mut().unwrap();
            if anthropic {
                let names: Vec<_> = body
                    .lines()
                    .filter_map(|l| l.strip_prefix("event: "))
                    .collect();
                assert_eq!(names[0], "message_start", "{body}");
                assert_eq!(names[names.len() - 2..], ["message_delta", "message_stop"]);
                let start = all.iter().find(|e| e["type"] == "content_block_start");
                let block = start.unwrap()["content_block"].clone();
                assert_eq!(block["name"], tool, "{body}");
                let input: String = all
                    .iter()
                    .filter_map(|e| e["delta"]["partial_json"].as_str())
                    .collect();
                assert_eq!(json(&input), args);
                assert_eq!(all[all.len() - 2]["delta"]["stop_reason"], "tool_use");
                let id = &block["id"];
                messages.push(json!({"role": "assistant", "content": [
                    {"type": "tool_use", "id": id, "name": tool, "input": args}]}));
                messages.push(json!({"role": "user", "content": [{"type": "tool_result",
                    "tool_use_id": id, "content": "1\tThe answer is 42.\n"}]}));
            } else {
                assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
                let calls = all
                    .iter()
                    .find_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array().cloned());
                let call = calls.unwrap()[0].clone();
                assert_eq!(call["function"]["name"], tool, "{body}");
                let arguments = call["function"]["arguments"].as_str().unwrap();
                assert_eq!(json(arguments), args);
                assert_eq!(
                    all[all.len() - 2]["choices"][0]["finish_reason"],
                    "tool_calls"
                );
                assert!(all.last().unwrap()["usage"]["prompt_tokens"].as_u64() > Some(0));
                messages.push(json!({"role": "assistant", "content": null, "tool_calls": [call]}));
                messages.push(json!({"role": "tool", "tool_call_id": call["id"],
                    "content": "The answer is 42."}));
            }
            let body = post(&req, "It says 42.");
            let all = events(&body);
            let text: String = all
                .iter()
                .filter_map(|e| {
                    e["delta"]["text"]
                        .as_str()
                        .or(e["choices"][0]["delta"]["content"].as_str())
                })
                .collect();
            assert_eq!(text, "It says 42.", "{tool}: {body}");
            let stop = if anthropic {
                &all[all.len() - 2]["delta"]["stop_reason"]
            } else {
                &all[all.len() - 2]["choices"][0]["finish_reason"]
            };
            assert_eq!(stop, if anthropic { "end_turn" } else { "stop" });
        }
    }

    #[test]
    fn count_tokens_counts_what_messages_prefills() {
        let f = Fixture::new(None, Duration::ZERO);
        let mut req = json(include_str!("../tests/serve-claude-code.json"));
        let full = req.clone();
        // A count carries no max_tokens, and runs no model.
        let object = req.as_object_mut().unwrap();
        object.remove("max_tokens");
        object.remove("stream");
        let steps = f.steps.load(Ordering::SeqCst);
        let path = "/v1/messages/count_tokens?beta=true";
        let (status, body) = f.call("POST", path, CLAUDE_CODE, &req.to_string());
        assert_eq!(status, 200, "{body}");
        assert_eq!(f.steps.load(Ordering::SeqCst), steps);
        f.say("ok");
        let (_, streamed) = f.post("/v1/messages", &full);
        // The engine's own count of the prompt it ran, cached or not.
        let all = events(&streamed);
        let usage = &all[all.len() - 2]["usage"];
        let ran = usage["input_tokens"].as_u64().unwrap()
            + usage["cache_read_input_tokens"].as_u64().unwrap();
        assert_eq!(json(&body)["input_tokens"], ran);
    }

    #[test]
    fn system_entries_reach_the_template_folded() {
        let f = Fixture::new(None, Duration::ZERO);
        let user = |text: &str| json!({"role": "user", "content": text});
        let system = |text: &str| json!({"role": "system", "content": text});
        // Anthropic: a mid-conversation entry counts as if the top-level system said it too.
        let count = |system: &str, messages: Value| {
            let req = json!({"system": system, "messages": messages});
            let (status, body) = f.post("/v1/messages/count_tokens", &req);
            assert_eq!(status, 200, "{body}");
            json(&body)["input_tokens"].clone()
        };
        assert_eq!(
            count("S1", json!([user("hi"), system("S2"), user("go")])),
            count("S1\n\nS2", json!([user("hi"), user("go")]))
        );
        // OpenAI: the same, by the prompt its answer reports.
        let prompt = |messages: Value| {
            f.say("ok");
            let (status, body) = f.post("/v1/chat/completions", &json!({"messages": messages}));
            assert_eq!(status, 200, "{body}");
            json(&body)["usage"]["prompt_tokens"].clone()
        };
        assert_eq!(
            prompt(json!([system("S1"), user("hi"), system("S2"), user("go")])),
            prompt(json!([system("S1\n\nS2"), user("hi"), user("go")]))
        );
    }

    #[test]
    fn a_stream_ends_when_its_client_leaves_before_the_first_token() {
        // The first ping to a closed socket still succeeds, so the client is asked first.
        let f = Fixture::new(None, Duration::from_secs(2));
        let messages = json!([{"role": "user", "content": "hi"}]);
        for (path, text) in [
            ("/v1/messages", "text_delta"),
            ("/v1/chat/completions", r#""delta":{"content":"#),
        ] {
            f.said.lock().unwrap().clear();
            f.say("a b c d e f");
            let req = json!({"max_tokens": 6, "messages": messages, "stream": true});
            let mut conn = f.send("POST", path, "", &req.to_string());
            // Gone as the server sees it: nothing more will ever come from this client.
            conn.shutdown(Shutdown::Write).unwrap();
            let mut body = String::new();
            conn.read_to_string(&mut body).unwrap();
            // Cancelled at the first ping's turn, inside the prefill's pass.
            assert!(!body.contains(text), "{path}: {body}");
        }
    }

    /// One file is one name, whichever way `-m` named it; an Ollama model goes by its tag.
    #[test]
    fn a_model_is_listed_by_its_file_name() {
        let file = Path::new("/models/Qwen3-8B-Q4_K_M.gguf");
        for typed in [
            file.to_str().unwrap(),
            "qwen3-8b-q4_k_m",
            "Qwen3-8B-Q4_K_M.gguf",
        ] {
            assert_eq!(served_name(Path::new(typed), file, None), "Qwen3-8B-Q4_K_M");
        }
        let blob = Path::new("/ollama/blobs/sha256-ab12");
        assert_eq!(
            served_name(Path::new("qwen3.5:9b"), blob, None),
            "qwen3.5:9b"
        );
        assert_eq!(served_name(Path::new("x"), file, Some("agent")), "agent");
    }

    #[test]
    fn the_context_running_out_is_not_the_clients_cap() {
        let a = |finish| Answer {
            text: String::new(),
            thinking: None,
            calls: Vec::new(),
            finish,
            usage: Usage::default(),
        };
        assert_eq!(stop_reason(&a(Finish::Length), false), "max_tokens");
        // A cap the context could not hold was dropped, so the context ended the answer.
        assert_eq!(
            stop_reason(&a(Finish::Length), true),
            "model_context_window_exceeded"
        );
        assert_eq!(stop_reason(&a(Finish::StopSeq), true), "stop_sequence");
    }

    #[test]
    fn calls_hold_back_and_split() {
        // A Qwen model's several calls, and the text before them.
        let qwen = "Two.\n<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>\n\
                    <tool_call>{\"name\": \"b\", \"arguments\": {\"x\": 1}}</tool_call>";
        let (end, calls) = split(Family::Qwen3, &[], qwen);
        assert_eq!(&qwen[..end], "Two.");
        let names: Vec<_> = calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        let broken = "<tool_call>{broken";
        assert_eq!(
            split(Family::Qwen3, &[], broken),
            (broken.len(), Vec::new())
        );
        // A marker, or the start of one, holds the text from where it begins.
        assert_eq!(hold(Family::Qwen3, "Sure <tool", 0), 5);
        assert_eq!(hold(Family::Qwen3, "Sure <function-call>{\"na", 0), 5);
        assert_eq!(hold(Family::Qwen3, "Sure <func", 0), 5);
        assert_eq!(hold(Family::Qwen3, "Sure <b>", 0), 8);
        assert_eq!(hold(Family::Qwen3, "Sure <b> <tool_call>", 5), 9);
        // A Llama line that may be a bare call holds; prose before it streams.
        assert_eq!(hold(Family::Llama3, "Let me check.\n{\"na", 0), 14);
        assert_eq!(hold(Family::Llama3, "Let me check.\n", 0), 14);
        assert_eq!(hold(Family::Llama3, "Let me\ncheck", 0), 12);
        assert_eq!(hold(Family::Llama3, "  {", 0), 0);
        // Scanning resumes where streaming stopped: mid-line JSON is prose, a new line may not be.
        assert_eq!(hold(Family::Llama3, "Set x = {a}", 8), 11);
        assert_eq!(hold(Family::Llama3, "Let me check.\n{", 14), 14);
        assert_eq!(hold(Family::Llama3, "Let me check.\n\n{", 14), 14);
    }

    /// A 1x1 PNG, as a data URL.
    const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    /// The Responses API's function tool: flat, not chat's `{"function": {...}}`.
    fn flat_weather() -> Value {
        let w = weather();
        json!({"type": "function", "name": w["function"]["name"],
            "description": w["function"]["description"], "parameters": w["function"]["parameters"]})
    }

    /// Every event's type, in order, after checking each is named on its `event:` line and
    /// numbered one past the last.
    fn response_events(body: &str) -> Vec<Value> {
        let names: Vec<_> = body
            .lines()
            .filter_map(|l| l.strip_prefix("event: "))
            .collect();
        let events = events(body);
        assert_eq!(names.len(), events.len(), "{body}");
        for (i, (name, e)) in names.iter().zip(&events).enumerate() {
            assert_eq!(e["type"], *name, "{body}");
            assert_eq!(e["sequence_number"], i, "{body}");
        }
        events
    }

    #[test]
    fn responses_answer_plain_and_streamed_alike() {
        let f = Fixture::new(None, Duration::ZERO);
        f.say("Hello there");
        let req =
            json!({"model": "fake", "input": "hi", "instructions": "Be brief.", "store": true});
        let (status, body) = f.post("/v1/responses", &req);
        assert_eq!(status, 200, "{body}");
        let v = json(&body);
        assert_eq!(
            (&v["object"], &v["status"]),
            (&json!("response"), &json!("completed"))
        );
        assert_eq!(v["output"][0]["type"], "message");
        assert_eq!(v["output"][0]["content"][0]["text"], "Hello there");
        // Nothing is kept, whatever the request asked; the response says so.
        assert_eq!(v["store"], false);
        let usage = &v["usage"];
        assert!(usage["input_tokens"].as_u64() > Some(0), "{v}");
        assert_eq!(
            usage["total_tokens"].as_u64(),
            Some(
                usage["input_tokens"].as_u64().unwrap() + usage["output_tokens"].as_u64().unwrap()
            )
        );
        assert!(
            usage["input_tokens_details"]["cached_tokens"].is_u64(),
            "{v}"
        );

        f.say("Hello there");
        let (status, body) = f.post("/v1/responses", &json!({"input": "hi", "stream": true}));
        assert_eq!(status, 200, "{body}");
        let events = response_events(&body);
        let kinds: Vec<_> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
        let mut order = kinds.clone();
        order.dedup();
        assert_eq!(
            order,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ],
            "{body}"
        );
        let text: String = (events.iter())
            .filter(|e| e["type"] == "response.output_text.delta")
            .map(|e| e["delta"].as_str().unwrap())
            .collect();
        assert_eq!(text, "Hello there");
        let done = &events.last().unwrap()["response"];
        assert_eq!(done["output"][0]["content"][0]["text"], "Hello there");
        assert_eq!(done["output"][0]["id"], events[2]["item"]["id"]);

        // A cap that ends the answer leaves it incomplete, and says why.
        f.say("one two three four five six");
        let (_, body) = f.post(
            "/v1/responses",
            &json!({"input": "hi", "max_output_tokens": 2}),
        );
        let v = json(&body);
        assert_eq!(v["status"], "incomplete", "{v}");
        assert_eq!(v["incomplete_details"]["reason"], "max_output_tokens");
        f.said.lock().unwrap().clear();
    }

    #[test]
    fn responses_carry_reasoning_as_its_own_item() {
        let f = Fixture::with_tokens(None, Duration::ZERO, &["<think>", "</think>"], |s| {
            s.thinks = true;
        });
        let g = Gguf::parse(&std::fs::read(tiny::TOKENIZER_GGUF).unwrap()).unwrap();
        let base = g
            .get("tokenizer.ggml.tokens")
            .unwrap()
            .as_arr()
            .unwrap()
            .len() as u32;
        let say = || {
            f.said.lock().unwrap().push_back(base);
            f.say("pondering");
            f.said.lock().unwrap().push_back(base + 1);
            f.say("Hello");
        };
        say();
        let (_, body) = f.post("/v1/responses", &json!({"input": "hi"}));
        let v = json(&body);
        assert_eq!(v["output"][0]["type"], "reasoning", "{v}");
        let thought = v["output"][0]["content"][0]["text"].as_str().unwrap();
        assert!(thought.contains("pondering"), "{v}");
        assert_eq!(v["output"][1]["content"][0]["text"], "Hello", "{v}");

        say();
        let (_, body) = f.post("/v1/responses", &json!({"input": "hi", "stream": true}));
        let events = response_events(&body);
        let text = |kind: &str| -> String {
            (events.iter())
                .filter(|e| e["type"] == kind)
                .map(|e| e["delta"].as_str().unwrap().to_owned())
                .collect()
        };
        assert!(
            text("response.reasoning_text.delta").contains("pondering"),
            "{body}"
        );
        assert_eq!(text("response.output_text.delta"), "Hello", "{body}");
        let output = &events.last().unwrap()["response"]["output"];
        assert_eq!(
            (&output[0]["type"], &output[1]["type"]),
            (&json!("reasoning"), &json!("message"))
        );
        // Each item's events name it, and reasoning ends before the answer starts.
        let at = |kind: &str| events.iter().position(|e| e["type"] == kind).unwrap();
        assert!(
            at("response.reasoning_text.done") < at("response.output_text.delta"),
            "{body}"
        );
        assert_eq!(
            events[at("response.output_text.delta")]["item_id"],
            output[1]["id"]
        );

        // Effort none turns thinking off, as reasoning_effort does for chat.
        say();
        let off = json!({"input": "hi", "reasoning": {"effort": "none"}});
        let (_, body) = f.post("/v1/responses", &off);
        let v = json(&body);
        assert!(
            v["output"]
                .as_array()
                .unwrap()
                .iter()
                .all(|o| o["type"] != "reasoning"),
            "{v}"
        );
        f.said.lock().unwrap().clear();
    }

    /// Codex sends each turn's reasoning back before its call. A thinking template shows the
    /// reasoning of the turns since the last user message, so dropping it rendered those turns
    /// with an empty think block the model never wrote (m12 then stopped closing its own).
    #[test]
    fn responses_keep_the_reasoning_of_the_tool_loop() {
        let input = |reasoning: Value| {
            json!([
                {"role": "user", "content": "fix it"},
                reasoning,
                {"type": "function_call", "call_id": "c1", "name": "exec", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "stale"}]},
                {"role": "user", "content": "thanks"},
            ])
        };
        let plan = json!({"type": "reasoning", "summary": [],
            "content": [{"type": "reasoning_text", "text": "read main.py"}]});
        let contents = |thinks, reasoning| {
            let against = History {
                sees: false,
                thinks,
                tools: &[],
            };
            let Ok(m) = responses_input(input(reasoning), None, &against, &mut Vec::new()) else {
                panic!("refused")
            };
            m.into_iter().map(|m| m.content).collect::<Vec<_>>()
        };
        assert_eq!(
            contents(true, plan.clone()),
            [
                "fix it",
                "<think>\nread main.py\n</think>\n\n",
                "ok",
                "thanks"
            ]
        );
        // From its summary when it has no content; never on a template that does not think.
        let summary =
            json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": "s"}]});
        assert_eq!(contents(true, summary)[1], "<think>\ns\n</think>\n\n");
        assert_eq!(contents(false, plan)[1], "");
    }

    /// m12 under Codex wrote its call inside the think block and ended there; the turn went out
    /// as reasoning alone and Codex stopped.
    #[test]
    fn a_call_the_reasoning_ends_with_is_made() {
        let f = Fixture::with_tokens(None, Duration::ZERO, &["<think>", "</think>"], |s| {
            s.thinks = true;
            s.family = Some(Family::Qwen3);
        });
        let tools = json!([flat_weather()]);
        f.said.lock().unwrap().push_back(first_extra());
        f.say(&format!("I'll look it up.\n{QWEN_CALL}"));
        let (status, body) = f.post(
            "/v1/responses",
            &json!({"input": "weather?", "tools": tools}),
        );
        assert_eq!(status, 200, "{body}");
        let v = json(&body);
        let kinds: Vec<_> = (v["output"].as_array().unwrap().iter())
            .map(|o| o["type"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["reasoning", "function_call"], "{v}");
        assert_eq!(v["output"][1]["name"], "get_weather");
        let thought = v["output"][0]["content"][0]["text"].as_str().unwrap();
        assert!(!thought.contains("tool_call"), "{thought}");
    }

    #[test]
    fn responses_call_functions_and_take_their_output_back() {
        let f = Fixture::new(None, Duration::ZERO);
        let tools = json!([flat_weather()]);
        f.say(CALL);
        let (status, body) = f.post(
            "/v1/responses",
            &json!({"input": "weather?", "tools": tools}),
        );
        assert_eq!(status, 200, "{body}");
        let v = json(&body);
        let calls: Vec<_> = (v["output"].as_array().unwrap().iter())
            .filter(|o| o["type"] == "function_call")
            .collect();
        assert_eq!(calls.len(), 1, "{v}");
        assert!(
            v["output"]
                .as_array()
                .unwrap()
                .iter()
                .all(|o| o["type"] != "message"),
            "{v}"
        );
        let call = calls[0].clone();
        assert_eq!(call["name"], "get_weather");
        let args: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"city": "Paris"}));
        assert_eq!(v["status"], "completed");

        // The call and its output go back as input items; the answer after them streams.
        let input = json!([
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "function_call", "call_id": call["call_id"], "name": "get_weather",
                "arguments": call["arguments"]},
            {"type": "function_call_output", "call_id": call["call_id"], "output": "18 C"},
        ]);
        f.say("It is 18 C.");
        let req = json!({"input": input, "tools": tools, "stream": true, "store": false});
        let (status, body) = f.post("/v1/responses", &req);
        assert_eq!(status, 200, "{body}");
        let text: String = (response_events(&body).iter())
            .filter(|e| e["type"] == "response.output_text.delta")
            .map(|e| e["delta"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(text, "It is 18 C.");

        // A streamed call comes as its item, its arguments' events, and the item done.
        f.say(CALL);
        let req = json!({"input": "weather?", "tools": tools, "stream": true});
        let (_, body) = f.post("/v1/responses", &req);
        let events = response_events(&body);
        let kinds: Vec<_> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            kinds[2..],
            [
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.completed",
            ],
            "{body}"
        );
        let done = &events[5];
        assert_eq!(done["item"]["name"], "get_weather");
        assert_eq!(done["item"]["arguments"], events[4]["arguments"]);
        assert_eq!(events[6]["response"]["output"][0], done["item"]);
    }

    #[test]
    fn responses_leave_out_built_in_tools_and_blank_lines_before_a_call() {
        let f = Fixture::with(None, Duration::ZERO, |s| s.family = Some(Family::Qwen3));
        // Codex lists built-in tools beside its functions; the turn still runs on the functions.
        let tools = json!([{"type": "web_search"}, {"type": "local_shell"}, flat_weather()]);
        let qwen = "\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        for stream in [false, true] {
            f.say(qwen);
            let req = json!({"input": "weather?", "tools": tools, "stream": stream});
            let (status, body) = f.post("/v1/responses", &req);
            assert_eq!(status, 200, "{body}");
            let output = match stream {
                false => json(&body)["output"].clone(),
                true => response_events(&body).last().unwrap()["response"]["output"].clone(),
            };
            // The blank lines ahead of the call are no answer, streamed or not.
            let kinds: Vec<_> = output
                .as_array()
                .unwrap()
                .iter()
                .map(|o| o["type"].clone())
                .collect();
            assert_eq!(kinds, [json!("function_call")], "stream={stream}: {body}");
            assert_eq!(output[0]["name"], "get_weather");
        }
    }

    #[test]
    fn responses_refuse_what_larch_cannot_honour() {
        let f = Fixture::new(None, Duration::ZERO);
        let refused = |req: Value, says: &str| {
            let (status, body) = f.post("/v1/responses", &req);
            assert_eq!(status, 400, "{req}: {body}");
            let message = json(&body)["error"]["message"].as_str().unwrap().to_owned();
            assert!(message.contains(says), "{req}: {message}");
        };
        refused(
            json!({"input": "hi", "previous_response_id": "resp_1"}),
            "previous_response_id",
        );
        let missing = json!([{"type": "function_call", "name": "get_weather", "arguments": "{}"}]);
        refused(
            json!({"input": missing}),
            "function_call input items need call_id",
        );
        refused(
            json!({"input": [{"type": "computer_call"}]}),
            "computer_call input items",
        );
        refused(json!({"input": 3}), "input must be");
        let forced = json!({"type": "function", "name": "get_weather"});
        let req = json!({"input": "hi", "tools": [flat_weather()], "tool_choice": forced,
            "ignore_eos": true});
        refused(req, "ignore_eos");
        let format = json!({"format": {"type": "json_schema", "name": "x", "schema": {}}});
        refused(
            json!({"input": "hi", "text": format, "ignore_eos": true}),
            "ignore_eos",
        );
    }

    #[test]
    fn images_need_a_projector_and_come_inline() {
        let f = Fixture::new(None, Duration::ZERO);
        let chat = |part: Value| {
            let content = json!([{"type": "text", "text": "What colour?"}, part]);
            f.post(
                "/v1/chat/completions",
                &json!({"messages": [{"role": "user", "content": content}]}),
            )
        };
        let (status, body) = chat(json!({"type": "image_url", "image_url": {"url": PNG}}));
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("no vision projector"), "{body}");
        let remote =
            json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}});
        let (status, body) = chat(remote);
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("fetches no URLs"), "{body}");
        let (status, body) =
            chat(json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}));
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("image:"), "{body}");
        // Anthropic's base64 source, and the Responses API's input_image, read the same way.
        let data = PNG.split_once(',').unwrap().1;
        let source = json!({"type": "base64", "media_type": "image/png", "data": data});
        let content = json!([{"type": "image", "source": source}]);
        let req = json!({"max_tokens": 4, "messages": [{"role": "user", "content": content}]});
        let (status, body) = f.post("/v1/messages", &req);
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("no vision projector"), "{body}");
        let content = json!([{"type": "input_image", "image_url": PNG}]);
        let req = json!({"input": [{"role": "user", "content": content}]});
        let (status, body) = f.post("/v1/responses", &req);
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("no vision projector"), "{body}");
        // A function's image comes back in its output, as Responses allows.
        let output = json!([{"type": "input_text", "text": "the page"},
            {"type": "input_image", "image_url": PNG}]);
        let input = json!([
            {"role": "user", "content": "look"},
            {"type": "function_call", "call_id": "c1", "name": "screenshot", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": output},
        ]);
        let mut images = Vec::new();
        let against = History {
            sees: true,
            thinks: false,
            tools: &[],
        };
        let Ok(m) = responses_input(input.clone(), None, &against, &mut images) else {
            panic!("refused")
        };
        assert_eq!(
            (m[2].content.as_str(), images.len()),
            (&*format!("the page\n{IMAGE_MARK}"), 1)
        );
        // Without a projector it is a note, not a refusal: the client sends it with every later
        // request, so refusing it ended the session.
        f.say("ok");
        let (status, body) = f.post("/v1/responses", &json!({"input": input}));
        assert_eq!(status, 200, "{body}");
        // An image where only text goes is refused, not dropped.
        let content = json!([{"type": "image_url", "image_url": {"url": PNG}}]);
        let req = json!({"messages": [{"role": "system", "content": content}]});
        let (status, body) = f.post("/v1/chat/completions", &req);
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("user messages only"), "{body}");
    }

    #[test]
    fn ignore_eos_runs_to_the_cap() {
        let f = Fixture::new(None, Duration::ZERO);
        let usage = |path: &str, mut req: Value, ignore: bool| {
            req["ignore_eos"] = ignore.into();
            f.say("Hi");
            let (status, body) = f.post(path, &req);
            assert_eq!(status, 200, "{path} {body}");
            f.said.lock().unwrap().clear();
            json(&body)
        };
        let user = json!([{"role": "user", "content": "hi"}]);
        let chat = json!({"messages": user, "max_tokens": 6});
        let v = usage("/v1/chat/completions", chat.clone(), true);
        assert_eq!(v["usage"]["completion_tokens"], 6, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        let v = usage("/v1/chat/completions", chat, false);
        assert!(v["usage"]["completion_tokens"].as_u64() < Some(6), "{v}");
        let v = usage(
            "/v1/completions",
            json!({"prompt": "x", "max_tokens": 6}),
            true,
        );
        assert_eq!(v["usage"]["completion_tokens"], 6, "{v}");
        let v = usage(
            "/v1/messages",
            json!({"messages": user, "max_tokens": 6}),
            true,
        );
        assert_eq!(v["usage"]["output_tokens"], 6, "{v}");
        let v = usage(
            "/v1/responses",
            json!({"input": "hi", "max_output_tokens": 6}),
            true,
        );
        assert_eq!(v["usage"]["output_tokens"], 6, "{v}");
        // Tool calls under auto run free of the grammar the engine would refuse beside it.
        let auto = json!({"messages": user, "max_tokens": 6, "tools": [weather()]});
        let v = usage("/v1/chat/completions", auto, true);
        assert_eq!(v["usage"]["completion_tokens"], 6, "{v}");
    }

    #[test]
    fn models_and_status_report_context_and_reuse() {
        let f = Fixture::new(None, Duration::ZERO);
        let (_, body) = f.call("GET", "/v1/models", "", "");
        let model = &json(&body)["data"][0];
        assert_eq!(model["context_length"], f.server.larch.deployment().ctx_max);
        assert_eq!(model["context_length"], model["max_model_len"]);
        f.say("Hello");
        let req = json!({"messages": [{"role": "user", "content": "hi"}]});
        f.post("/v1/chat/completions", &req);
        let deadline = Instant::now() + Duration::from_secs(5);
        let load = loop {
            let (_, body) = f.call("GET", "/api/status", "", "");
            let load = json(&body)["load"].clone();
            if !load.is_null() || Instant::now() > deadline {
                break load;
            }
            thread::sleep(Duration::from_millis(20));
        };
        assert!(load["parked_reclaimed"].is_u64(), "{load}");
        assert!(load["new_conversations"].is_u64(), "{load}");
        assert!(
            load["prefix_cache_hits"].is_u64() || load["prefix_cache_hits"].is_null(),
            "{load}"
        );
    }

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        serve: Options,
    }

    #[test]
    fn a_fresh_start_listens_only_on_this_machine() {
        let start = |host: &str| {
            let cli = Cli::parse_from(["serve", "-m", "missing.gguf", "--cpu", "--host", host]);
            format!("{:#}", run(cli.serve, &mut Vec::new()).unwrap_err())
        };
        // Unless LARCH_API_KEY is set, which this test leaves alone.
        if env::var_os("LARCH_API_KEY").is_none() {
            assert!(start("0.0.0.0").contains("LARCH_API_KEY"));
        }
        assert!(!start("127.0.0.1").contains("LARCH_API_KEY"));
        assert!(!start("localhost").contains("LARCH_API_KEY"));
        let format = |name: &str| Cli::try_parse_from(["serve", "-m", "x", "--tool-format", name]);
        assert!(format("mistral").is_ok() && format("gpt").is_err());
    }

    #[test]
    fn a_mac_refuses_a_projector_for_now() {
        let cli = Cli::parse_from(["serve", "-m", "missing.gguf", "--mmproj", "p.gguf", "--cpu"]);
        let e = format!("{:#}", run(cli.serve, &mut Vec::new()).unwrap_err());
        assert_eq!(
            e.contains("not supported on Mac"),
            cfg!(target_os = "macos"),
            "{e}"
        );
    }

    #[test]
    fn adaptive_mode_is_refused_off_a_mac() {
        let cli = Cli::parse_from(["serve", "-m", "missing.gguf", "--adaptive", "--cpu"]);
        let e = format!("{:#}", run(cli.serve, &mut Vec::new()).unwrap_err());
        assert_eq!(e.contains("Mac only"), !cfg!(target_os = "macos"), "{e}");
    }

    /// `/api/status` names adaptive mode's plan, budget and last switch, and answers during a
    /// switch without waiting for the engine. (The CPU machine's own memory decides whether the
    /// plan fits, so the plan it runs is one of the two outcomes.)
    #[test]
    fn the_status_reports_the_memory_plan() {
        let (larch, tokenizer) = tiny_model(larch_model::Arch::Llama);
        let f = Fixture::serving(larch, tokenizer);
        let status = || json(&f.call("GET", "/api/status", "", "").1);
        assert_eq!(
            status()["memory_plan"],
            json!({"plan": null, "asked": null, "budget_bytes": null, "store_share": null,
                "switching": false, "switched_at_ms": null, "switch_ms": null})
        );
        let (code, body) = f.post("/api/memory-plan", &json!({"plan": "front"}));
        // Off a Mac nothing is loaded again for a plan that would hold it to nothing.
        if cfg!(not(target_os = "macos")) {
            assert_eq!(code, 400, "{body}");
            assert!(body.contains("Mac only"), "{body}");
            assert_eq!(status()["memory_plan"]["switched_at_ms"], Value::Null);
            assert_eq!(
                f.post("/api/memory-plan", &json!({"plan": "off"})).0,
                200,
                "leaving the mode is always allowed"
            );
            return;
        }
        assert_eq!((code, &json(&body)["plan"]), (200, &json!("front")));
        let m = status()["memory_plan"].clone();
        assert_eq!(m["asked"], "front");
        assert!(m["plan"] == "front" || m["plan"].is_null(), "{m}");
        assert!(m["plan"] == "front" || m["budget_bytes"].is_null(), "{m}");
        assert!(m["switched_at_ms"].as_u64().unwrap() > 0 && m["switch_ms"].is_u64());
        let switching = &f.server.larch.runtime.switching;
        switching.fetch_add(1, Ordering::AcqRel);
        assert_eq!(status()["memory_plan"]["switching"], true);
        switching.fetch_sub(1, Ordering::AcqRel);
        f.post("/api/memory-plan", &json!({"plan": "off"}));
        let m = status()["memory_plan"].clone();
        assert_eq!((&m["plan"], &m["asked"]), (&Value::Null, &Value::Null));
        assert_eq!(m["budget_bytes"], Value::Null);
    }

    /// `--adaptive` follows the other apps under the behind plan alone: another plan asked for stays, though
    /// the follower looks twice a second, and the behind plan has it follow again.
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "no memory plan runs off a Mac")]
    fn a_plan_asked_for_is_left_alone() {
        use crate::adaptive::Host;
        let (larch, tokenizer) = tiny_model(larch_model::Arch::Llama);
        let follower = Follower::start(larch.clone()).unwrap();
        let f = Fixture::serving_as(larch, tokenizer, |s| s.follower = Some(follower.clone()));
        let asked =
            || json(&f.call("GET", "/api/status", "", "").1)["memory_plan"]["asked"].clone();
        for (plan, follows) in [
            ("behind", true),
            ("front", false),
            ("off", false),
            ("behind", true),
        ] {
            *follower.switcher().past() = 4 << 30;
            assert_eq!(f.post("/api/memory-plan", &json!({"plan": plan})).0, 200);
            assert_eq!(follower.look().is_some(), follows, "{plan}");
            if !follows {
                assert_eq!(*follower.switcher().past(), 0, "{plan}: tries kept");
            }
            thread::sleep(Duration::from_millis(700));
            let want = if plan == "off" {
                Value::Null
            } else {
                plan.into()
            };
            assert_eq!(asked(), want, "{plan}");
            // A switch the follower decided on before that plan came, and begins only now.
            follower.switch(Some(crate::MemoryPlan::Behind));
            assert_eq!(asked(), want, "{plan}: a late switch");
        }
        // And one while somebody's switch is still under way, which it would replace.
        let larch = &f.server.larch;
        larch.runtime.switching.fetch_add(1, Ordering::AcqRel);
        let late = larch.switch_plan(Some(crate::MemoryPlan::Behind), true);
        larch.runtime.switching.fetch_sub(1, Ordering::AcqRel);
        assert_eq!(late, Err(EngineError::Cancelled));
    }

    #[test]
    fn a_restart_rebinds_the_port() {
        // A supervised restart binds the port its last run served, while that run's closed
        // connections still sit in TIME_WAIT.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        drop(listener.accept().unwrap());
        drop((listener, client));
        TcpListener::bind(addr).unwrap();
    }

    /// The 35B's chat template, as its GGUF carries it (llama.cpp's Qwen3.5-4B.jinja is the same).
    const QWEN35: &str = include_str!("../../larch-model/tests/data/no-roundtrip/qwen35.jinja");

    /// A tiny random `arch` model on the CPU with byte tokens, Qwen 3.5's chat template and room for
    /// an agent's conversation, loaded as `larch serve` loads it (the prefix cache at its cap).
    fn tiny_model(arch: larch_model::Arch) -> (Larch, Tokenizer) {
        use larch_model::gguf::Value as V;
        let bytes = tiny::gguf(arch, 3);
        let g = Gguf::parse(&bytes).unwrap();
        let tensors: Vec<_> = (g.tensors.iter())
            .map(|t| {
                let at = (g.data_offset + t.offset) as usize;
                let data = bytes[at..at + t.bytes as usize].to_vec();
                (t.name.clone(), t.dims.clone(), t.ggml_type, data)
            })
            .collect();
        let replaced = |k: &str| k.starts_with("tokenizer.") || k.ends_with(".context_length");
        let name = g
            .get("general.architecture")
            .unwrap()
            .as_str()
            .unwrap()
            .to_owned();
        let mut kv: Vec<_> = g.kv.into_iter().filter(|(k, _)| !replaced(k)).collect();
        let bytes_ = (0..256).map(|b| V::Str(format!("<0x{b:02X}>"))).collect();
        kv.extend([
            (format!("{name}.context_length"), V::U32(16384)),
            ("tokenizer.ggml.model".into(), V::Str("llama".into())),
            ("tokenizer.ggml.tokens".into(), V::Arr(bytes_)),
            (
                "tokenizer.ggml.token_type".into(),
                V::Arr(vec![V::I32(6); 256]),
            ),
            ("tokenizer.ggml.bos_token_id".into(), V::U32(97)),
            ("tokenizer.ggml.eos_token_id".into(), V::U32(255)),
            ("tokenizer.ggml.add_bos_token".into(), V::Bool(false)),
            ("tokenizer.ggml.add_space_prefix".into(), V::Bool(false)),
            ("tokenizer.chat_template".into(), V::Str(QWEN35.into())),
        ]);
        let file = larch_model::gguf::write(&kv, &tensors);
        static FILES: AtomicUsize = AtomicUsize::new(0);
        let n = FILES.fetch_add(1, Ordering::SeqCst);
        let dir = env::temp_dir().join(format!("larch-serve-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        std::fs::write(&path, &file).unwrap();
        let tokenizer = Tokenizer::from_gguf(&Gguf::parse(&file).unwrap()).unwrap();
        let mut load = LoadOptions::new(path, CPU);
        load.prefix_cache_blocks = usize::MAX;
        (Larch::load(load).unwrap(), tokenizer)
    }

    /// An agent's tool, in OpenAI's shape.
    fn bash() -> Value {
        json!({"type": "function", "function": {"name": "bash", "description": "Run a command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
            "required": ["command"]}}})
    }

    /// A Claude Code conversation as it grows, one request body a step: its system prompt (billing
    /// header first) and tools, a mid-conversation system entry, tool round trips, reminders
    /// beside tool results, and at the end a new question.
    fn claude_code_steps() -> Vec<Value> {
        let call = |i: usize| {
            json!({"role": "assistant", "content": [
            {"type": "text", "text": format!("Step {i}.")},
            {"type": "tool_use", "id": format!("toolu_{i}"), "name": "bash",
                "input": {"command": format!("cat f{i}")}}]})
        };
        let result = |i: usize, reminder: bool| {
            let mut blocks = vec![
                json!({"type": "tool_result", "tool_use_id": format!("toolu_{i}"),
                "content": format!("contents of f{i}")}),
            ];
            if reminder {
                blocks.push(json!({"type": "text",
                    "text": "<system-reminder>The task list is empty.</system-reminder>"}));
            }
            json!({"role": "user", "content": blocks})
        };
        let mut messages = vec![
            json!({"role": "user", "content": "What do f0 and f1 say?"}),
            json!({"role": "system", "content": "# Environment\nPlatform: linux"}),
        ];
        let mut steps = Vec::new();
        let mut step = |messages: &Vec<Value>, header: &str| {
            steps.push(json!({
                "max_tokens": 4, "temperature": 0,
                "system": [{"type": "text", "text": format!("x-anthropic-billing-header: {header}")},
                    {"type": "text", "text": "You are a coding agent."}],
                "tools": [{"name": "bash", "description": "Run a command",
                    "input_schema": bash()["function"]["parameters"].clone()}],
                "messages": messages,
            }));
        };
        step(&messages, "cch=1;");
        for i in 0..3 {
            messages.push(call(i));
            messages.push(result(i, i == 1));
            step(&messages, &format!("cch={};", i + 2));
        }
        messages.push(json!({"role": "assistant", "content": "f0 says a, f1 says b."}));
        messages.push(json!({"role": "user", "content": "Now f2?"}));
        step(&messages, "cch=9;");
        steps
    }

    /// A mini-swe-agent conversation as it grows: commands in the reply text, outputs as user
    /// messages, no tools.
    fn mini_swe_steps() -> Vec<Value> {
        let mut messages = vec![
            json!({"role": "system", "content": "You solve tasks with one bash command a reply."}),
            json!({"role": "user", "content": "<pr_description>Fix the paginator.</pr_description>"}),
        ];
        let mut steps = Vec::new();
        for i in 0..4 {
            steps.push(json!({"max_tokens": 4, "temperature": 0, "messages": messages.clone()}));
            messages.push(json!({"role": "assistant",
                "content": format!("THOUGHT: look.\n\n```bash\nls dir{i}\n```")}));
            messages.push(json!({"role": "user",
                "content": format!("<returncode>0</returncode>\n<output>file{i}</output>")}));
        }
        steps
    }

    /// An OpenAI tool-calling conversation (OpenCode, Qwen Code) as it grows.
    fn openai_tool_steps() -> Vec<Value> {
        let mut messages = vec![
            json!({"role": "system", "content": "You are a coding agent."}),
            json!({"role": "user", "content": "Read f0 and f1."}),
        ];
        let mut steps = Vec::new();
        for i in 0..3 {
            steps.push(json!({"max_tokens": 4, "temperature": 0, "tools": [bash()],
                "messages": messages.clone()}));
            messages.push(json!({"role": "assistant", "content": null, "tool_calls": [{
                "id": format!("call_{i}"), "type": "function",
                "function": {"name": "bash", "arguments": format!("{{\"command\":\"cat f{i}\"}}")}}]}));
            messages.push(json!({"role": "tool", "tool_call_id": format!("call_{i}"),
                "content": format!("contents of f{i}")}));
        }
        steps
    }

    /// What serve prefills for an OpenAI or Anthropic request body, and its history's length.
    fn rendered(server: &Server, body: &Value) -> (Vec<u32>, usize) {
        if body.get("system").is_some() {
            let req: PromptIn = serde_json::from_value(body.clone()).unwrap();
            let Ok((prompt, ..)) = anthropic_prompt(server, req, None, true) else {
                panic!("{body} renders")
            };
            return (prompt.tokens, prompt.history as usize);
        }
        let messages: Vec<MessageIn> = serde_json::from_value(body["messages"].clone()).unwrap();
        let mut images = Vec::new();
        let tools = body["tools"].as_array().cloned().unwrap_or_default();
        let against = server.history(&tools);
        let Ok(messages) = (messages.into_iter())
            .map(|m| openai_message(m, &against, &mut images))
            .collect()
        else {
            panic!("{body} reads")
        };
        let Ok(prompt) = render(server, messages, &tools, None, true, &images) else {
            panic!("{body} renders")
        };
        (prompt.tokens, prompt.history as usize)
    }

    /// Each step of an agent's conversation prefills the last step's history again, token for
    /// token, so the engine can run on from where the last request's prompt ended: through tool
    /// round trips, Claude Code's environment entry and a changing billing header. New user text
    /// (a question, or a reminder beside a tool result) renders the replies since the last one
    /// anew (the template drops their empty think blocks), and its prompt still repeats everything
    /// before them. A system entry that first shows mid-way joins the leading system text, so it
    /// changes the prompt from its start: a miss serve accepts rather than move an instruction.
    #[test]
    fn agent_prompts_repeat_the_last_history() {
        let (larch, tokenizer) = tiny_model(larch_model::Arch::Llama);
        let f = Fixture::serving(larch, tokenizer);
        for (client, steps) in [
            ("claude code", claude_code_steps()),
            ("mini-swe-agent", mini_swe_steps()),
            ("openai tools", openai_tool_steps()),
        ] {
            let prompts: Vec<_> = steps.iter().map(|s| rendered(f.server, s)).collect();
            for (i, pair) in prompts.windows(2).enumerate() {
                let ((last, end), (next, _)) = (&pair[0], &pair[1]);
                assert!(
                    *end > 0 && *end < last.len(),
                    "{client} step {i}: history {end}"
                );
                let shared = last.iter().zip(next).take_while(|(a, b)| a == b).count();
                // A reminder beside a tool result (step 2) and a new question (the last step) are
                // new user text: the template renders the replies since the last one anew.
                let question = client == "claude code" && (i + 1 == 2 || i + 2 == prompts.len());
                if question {
                    // Up to the first reply after the opening question, past the system prompt.
                    let first = text(&f.tokenizer, &last[..shared]);
                    assert!(first.ends_with("<|im_start|>assistant\n"), "{first}");
                    assert!(first.contains("What do f0 and f1 say?"), "{first}");
                } else {
                    let around = shared.saturating_sub(40)..(shared + 40).min(next.len());
                    let at = text(&f.tokenizer, &next[around]);
                    assert!(shared >= *end, "{client} step {} differs at: {at:?}", i + 1);
                }
            }
        }
    }

    fn text(tokenizer: &Tokenizer, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids
            .iter()
            .flat_map(|&id| tokenizer.decode_piece(id).to_vec())
            .collect();
        String::from_utf8_lossy(&bytes).replace('▁', " ")
    }

    /// The usage of one non-streamed request: prompt and cached tokens, and the answer's text.
    fn ask(f: &Fixture, body: &Value) -> (u64, u64, String) {
        let anthropic = body.get("system").is_some();
        let path = if anthropic {
            "/v1/messages"
        } else {
            "/v1/chat/completions"
        };
        let (status, out) = f.post(path, body);
        assert_eq!(status, 200, "{out}");
        let v = json(&out);
        if anthropic {
            let u = &v["usage"];
            let cached = u["cache_read_input_tokens"].as_u64().unwrap();
            let prompt = u["input_tokens"].as_u64().unwrap() + cached;
            (prompt, cached, v["content"].to_string())
        } else {
            let u = &v["usage"];
            let cached = u["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap();
            (
                u["prompt_tokens"].as_u64().unwrap(),
                cached,
                v["choices"][0]["message"].to_string(),
            )
        }
    }

    /// Three agents' conversations, interleaved a step each on one server, each read back its own
    /// last prompt: every step after a conversation's first reports its last history as cached
    /// (all of it on a hybrid model, which resumes from the recurrent state parked there), and
    /// answers at temperature 0 as a server that never saw the conversation does.
    fn conversations_reuse_their_own_prompts(arch: larch_model::Arch) {
        let hybrid = arch.hybrid();
        let (larch, tokenizer) = tiny_model(arch);
        let f = Fixture::serving(larch, tokenizer);
        let all = [claude_code_steps(), mini_swe_steps(), openai_tool_steps()];
        let rounds = all.iter().map(Vec::len).max().unwrap();
        let mut last: Vec<Option<usize>> = vec![None; all.len()];
        for round in 0..rounds {
            for (c, steps) in all.iter().enumerate() {
                let Some(body) = steps.get(round) else {
                    continue;
                };
                let (tokens, end) = rendered(f.server, body);
                let (prompt, cached, _) = ask(&f, body);
                assert_eq!(prompt as usize, tokens.len());
                let question = c == 0 && (round == 2 || round + 1 == steps.len());
                match last[c] {
                    // The system prompt's blocks are shared; a hybrid resumes only at a
                    // checkpoint, a block's end. The first request finds nothing.
                    None => assert!(
                        cached < end as u64
                            && (!hybrid || cached.is_multiple_of(16))
                            && (round > 0 || c > 0 || cached == 0),
                        "conversation {c}'s first step: {cached} cached"
                    ),
                    // A new question re-renders past replies: no claim but that nothing breaks.
                    Some(_) if question => {}
                    // The prefix cache keeps whole blocks; a kept session, everything.
                    Some(history) => assert!(
                        cached as usize >= if hybrid { history } else { history / 16 * 16 }
                            && cached < prompt,
                        "conversation {c} step {round}: {cached} cached of {prompt}, history {history}"
                    ),
                }
                last[c] = Some(end);
            }
        }
        // The last step of each, cached and fresh, answers alike.
        for steps in &all {
            let (larch, tokenizer) = tiny_model(arch);
            let fresh = Fixture::serving(larch, tokenizer);
            let body = steps.last().unwrap();
            let (_, cached, warm) = ask(&f, body);
            let (_, none, cold) = ask(&fresh, body);
            assert!(cached > 0);
            assert_eq!(none, 0);
            assert_eq!(warm, cold);
        }
    }

    /// A client that leaves mid-answer leaves its conversation's cached history in place: the next
    /// request of the conversation still reads the last answered one's, to the whole blocks it
    /// fills (the engine withdraws only the left request's own blocks).
    #[test]
    fn a_cancelled_answer_keeps_its_conversation_cached() {
        let (larch, tokenizer) = tiny_model(larch_model::Arch::Llama);
        let f = Fixture::serving(larch, tokenizer);
        let mut messages = vec![
            json!({"role": "system", "content": "You are terse. ".repeat(20)}),
            json!({"role": "user", "content": "Count to a thousand. ".repeat(10)}),
        ];
        let first = json!({"messages": messages, "max_tokens": 2});
        let (_, history) = rendered(f.server, &first);
        ask(&f, &first);
        messages.extend([
            json!({"role": "assistant", "content": "1, 2"}),
            json!({"role": "user", "content": "Go on."}),
        ]);
        let left = json!({"messages": messages, "stream": true, "max_tokens": 8000,
            "temperature": 0});
        let mut conn = f.send("POST", "/v1/chat/completions", "", &left.to_string());
        // Past the role chunk: the prefill is done and the answer streams.
        let (mut seen, mut b) = (String::new(), [0; 256]);
        while seen.matches("data: ").count() < 3 {
            let n = conn.read(&mut b).unwrap();
            assert!(n > 0, "{seen}");
            seen.push_str(&String::from_utf8_lossy(&b[..n]));
        }
        drop(conn);
        thread::sleep(Duration::from_millis(300));
        messages.extend([
            json!({"role": "assistant", "content": "3, 4"}),
            json!({"role": "user", "content": "Go on."}),
        ]);
        let (_, cached, _) = ask(&f, &json!({"messages": messages, "max_tokens": 1}));
        assert!(history >= 16, "{history}");
        let blocks = history / 16 * 16;
        assert!(
            cached as usize >= blocks,
            "{cached} cached, history {history}"
        );
    }

    #[test]
    fn dense_conversations_reuse_their_own_prompts() {
        conversations_reuse_their_own_prompts(larch_model::Arch::Llama);
    }

    /// A dense model's conversation parks in its own session as a hybrid's does, so each step
    /// resumes at least its whole last history, and runs on inside a block where the prefix
    /// cache, which keeps whole blocks only, would stop at the block before.
    #[test]
    fn dense_conversations_resume_their_whole_history() {
        let (larch, tokenizer) = tiny_model(larch_model::Arch::Llama);
        let f = Fixture::serving(larch, tokenizer);
        let steps = claude_code_steps();
        let (mut last, mut inside) = (None, 0);
        for (round, body) in steps.iter().enumerate() {
            let (_, end) = rendered(f.server, body);
            let (prompt, cached, _) = ask(&f, body);
            // A new question re-renders past replies, as in the test above.
            let question = round == 2 || round + 1 == steps.len();
            if let Some(history) = last
                && !question
            {
                assert!(
                    cached as usize >= history && cached < prompt,
                    "step {round}: {cached} cached of {prompt}, history {history}"
                );
                inside += usize::from(!cached.is_multiple_of(16));
            }
            last = Some(end);
        }
        // The prefix cache reuses whole blocks only; a kept session runs on inside one.
        assert!(inside > 0, "every step reused whole blocks only");
    }

    #[test]
    fn hybrid_conversations_reuse_their_own_prompts() {
        conversations_reuse_their_own_prompts(larch_model::Arch::Qwen35);
        // Qwen 4: its n-gram context and its sparse attention's index (in the KV pool) resume too.
        conversations_reuse_their_own_prompts(larch_model::Arch::Qwen4);
    }

    /// After a burst of parallel conversations past the cap, the next request trims the idle
    /// ones back to it, oldest first, and keeps the one it continues.
    #[test]
    fn idle_conversations_trim_back_to_the_cap() {
        let (larch, _) = tiny_model(larch_model::Arch::Qwen35);
        let mut convs = Convs::default();
        let burst: Vec<_> = (0..CONVERSATIONS as u32 + 3)
            .map(|i| convs.pick(&larch, &[i, i]))
            .collect();
        assert_eq!(convs.list.len(), CONVERSATIONS + 3);
        for (i, session) in burst.iter().enumerate() {
            convs.done(session, Some((session.id(), vec![i as u32], false)));
        }
        assert_eq!(convs.list.len(), CONVERSATIONS);
        assert!(
            convs.list.iter().all(|c| c.history[0] >= 3),
            "the oldest went"
        );
    }

    /// A burst past the cap whose turns all still run at their last submit trims back once they
    /// end, with no later request.
    #[test]
    fn a_finished_burst_trims_back_to_the_cap() {
        let (larch, _) = tiny_model(larch_model::Arch::Llama);
        let mut convs = Convs::default();
        let burst: Vec<_> = (0..CONVERSATIONS as u32 + 3)
            .map(|i| convs.pick(&larch, &[i + 1, i + 1]))
            .collect();
        let p = GenParams {
            max_tokens: 64,
            ..GenParams::default()
        };
        let streams: Vec<_> = (burst.iter())
            .map(|s| s.generate_tokens(vec![1, 2], 0, p.clone()).unwrap())
            .collect();
        for (i, session) in burst.iter().enumerate() {
            convs.done(session, Some((session.id(), vec![i as u32], false)));
        }
        assert_eq!(convs.list.len(), CONVERSATIONS + 3, "running turns stay");
        for stream in streams {
            stream.for_each(drop);
        }
        convs.prune();
        assert_eq!(convs.list.len(), CONVERSATIONS);
    }

    /// A main agent's conversation waits out its sub-agents' turns and their one-shot side
    /// requests (a command check, a title), and a sub-agent waits for its first tool result:
    /// past the cap, the short one-shots go first, oldest first, and the long conversations stay,
    /// however long they waited and however few turns they ran.
    #[test]
    fn one_shot_requests_give_way_before_a_conversation_that_goes_on() {
        let (larch, _) = tiny_model(larch_model::Arch::Qwen35);
        let mut convs = Convs::default();
        let long = |first: u32| -> Vec<u32> {
            let mut h = vec![first];
            h.resize(SHORT_CONVERSATION + 1, 7);
            h
        };
        let main = convs.pick(&larch, &long(1));
        convs.done(&main, Some((main.id(), long(1), false)));
        let mut next = long(1);
        next.push(8);
        let again = convs.pick(&larch, &next);
        assert!(Arc::ptr_eq(&again, &main), "the main agent's second turn");
        convs.done(&main, Some((main.id(), next, false)));
        let sub = convs.pick(&larch, &long(2));
        convs.done(&sub, Some((sub.id(), long(2), false)));
        for i in 0..CONVERSATIONS as u32 + 3 {
            let side = convs.pick(&larch, &[100 + i, 100 + i]);
            convs.done(&side, Some((side.id(), vec![100 + i], false)));
        }
        assert_eq!(convs.list.len(), CONVERSATIONS);
        for (agent, what) in [(&main, "main agent"), (&sub, "sub-agent")] {
            assert!(
                (convs.list.iter()).any(|c| Arc::ptr_eq(&c.session, agent)),
                "the {what}'s conversation went for a one-shot"
            );
        }
        assert!(
            (convs.list.iter()).all(|c| c.history[0] <= 2 || c.history[0] >= 105),
            "the oldest one-shots went"
        );
    }

    /// Raw prompts kept whole (no chat history end known) go past the cap before any chat, a
    /// short one too: a run of long one-shot completions leaves a chat that goes on its parked KV.
    #[test]
    fn whole_raw_prompts_give_way_before_a_chat() {
        let (larch, _) = tiny_model(larch_model::Arch::Qwen35);
        let mut convs = Convs::default();
        let chat = convs.pick(&larch, &[1, 2]);
        convs.done(&chat, Some((chat.id(), vec![1], false)));
        for i in 0..CONVERSATIONS as u32 + 3 {
            let long = vec![100 + i; SHORT_CONVERSATION + 1];
            let raw = convs.pick(&larch, &long);
            convs.done(&raw, Some((raw.id(), long, true)));
        }
        assert_eq!(convs.list.len(), CONVERSATIONS);
        assert!(
            (convs.list.iter()).any(|c| Arc::ptr_eq(&c.session, &chat)),
            "the chat went for a one-shot completion"
        );
    }

    /// A burst of raw completions at the cap, every one still running: they go over the cap for
    /// now instead of taking an idle chat's place, and once they end, they give way and the chat
    /// stays. The chat used to go at their submits, before any of them ended.
    #[test]
    fn running_raw_prompts_at_the_cap_leave_an_idle_chat() {
        let (larch, _) = tiny_model(larch_model::Arch::Llama);
        let mut convs = Convs::default();
        let chat = convs.pick(&larch, &[1, 2]);
        convs.done(&chat, Some((chat.id(), vec![1], false)));
        let p = GenParams {
            max_tokens: 64,
            ..GenParams::default()
        };
        let raw = |i: u32| vec![100 + i; 4];
        let burst: Vec<_> = (0..CONVERSATIONS as u32 + 2)
            .map(|i| convs.pick(&larch, &raw(i)))
            .collect();
        let streams: Vec<_> = (burst.iter().zip(0..))
            .map(|(s, i)| s.generate_tokens(raw(i), 0, p.clone()).unwrap())
            .collect();
        for (session, i) in burst.iter().zip(0..) {
            convs.done(session, Some((session.id(), raw(i), true)));
        }
        let kept = |convs: &Convs| (convs.list.iter()).any(|c| Arc::ptr_eq(&c.session, &chat));
        assert!(kept(&convs), "the chat went for a running raw completion");
        assert_eq!(convs.list.len(), CONVERSATIONS + 3, "running turns stay");
        for stream in streams {
            stream.for_each(drop);
        }
        convs.prune();
        assert_eq!(convs.list.len(), CONVERSATIONS);
        assert!(kept(&convs), "the chat went for an ended raw completion");
    }

    #[test]
    fn a_rejected_request_keeps_every_conversation() {
        let (larch, _) = tiny_model(larch_model::Arch::Qwen35);
        let mut convs = Convs::default();
        for i in 0..CONVERSATIONS as u32 {
            let session = convs.pick(&larch, &[i, i]);
            convs.done(&session, Some((session.id(), vec![i], false)));
        }
        let before: Vec<_> = convs.list.iter().map(|c| c.session.clone()).collect();
        let rejected = convs.pick(&larch, &[99, 99]);
        convs.done(&rejected, None);
        assert_eq!(convs.list.len(), CONVERSATIONS);
        assert!(
            (before.iter()).all(|s| convs.list.iter().any(|c| Arc::ptr_eq(&c.session, s))),
            "a kept conversation went for a rejected one"
        );
    }

    #[test]
    fn a_released_history_gives_way_to_a_kept_one() {
        let (larch, _) = tiny_model(larch_model::Arch::Qwen35);
        let mut convs = Convs::default();
        let (a, b) = (convs.pick(&larch, &[1, 2]), convs.pick(&larch, &[1, 2]));
        convs.done(&a, Some((a.id(), vec![1], false)));
        // B went on to [1, 2], and that turn was cancelled: its ID moved on.
        convs.done(&b, Some((b.id() + 1, vec![1, 2], false)));
        assert!(Arc::ptr_eq(&convs.pick(&larch, &[1, 2, 3]), &a));
    }

    #[test]
    fn the_billing_header_goes_and_the_text_after_it_stays() {
        let (larch, tokenizer) = tiny_model(larch_model::Arch::Llama);
        let f = Fixture::serving(larch, tokenizer);
        let system = |parts: Value| {
            let body = json!({
                "system": parts,
                "messages": [{"role": "user", "content": "Read the repository."}],
                "max_tokens": 4,
            });
            text(&f.tokenizer, &rendered(f.server, &body).0)
        };
        let joined = system(json!([{"type": "text",
            "text": "x-anthropic-billing-header: cch=1;\nNever transmit repository files."}]));
        assert!(
            joined.contains("Never transmit repository files."),
            "{joined}"
        );
        assert!(!joined.contains("billing"), "{joined}");
        let alone = system(json!([
            {"type": "text", "text": "x-anthropic-billing-header: cch=1;"},
            {"type": "text", "text": "Base instructions."},
        ]));
        assert!(
            !alone.contains("billing") && alone.contains("Base instructions."),
            "{alone}"
        );
    }
}
