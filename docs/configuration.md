# Configuration

This page lists where Larch keeps its data, the agent's settings file, the environment variables
Larch reads, and the engine's knobs.

## Where data is kept

| OS | Data directory |
|---|---|
| Windows | `%LOCALAPPDATA%\larch` |
| macOS | `~/Library/Application Support/larch` |
| Linux | `$XDG_DATA_HOME/larch`, or `~/.local/share/larch` when `XDG_DATA_HOME` isn't set |

Inside it:

| Folder | Contents |
|---|---|
| `chat/` | Transcripts of every chat, from the app, `larch chat` and `larch-agent chat`, one `.jsonl` file per conversation |
| `models/` | Models downloaded by the installer |
| `agent/config.toml` | The agent's settings |
| `agent/memory/` | What the agent remembers about you |
| `agent/log/` | The agent's audit log, one `.jsonl` file per day |
| `agent/web/`, `agent/search/` | Copies of the web pages the agent read, and a log of every web search |
| `mcp.json`, `mcp-auth.json`, `mcp-logs/` | The MCP servers you added in the app, their sign-ins and their logs |
| `spill/` | Chats' working memory, moved out of GPU memory while the app or a server runs |
| `desktop.json` | The app's look, your name and window settings. One that could not be read is kept as `desktop.json.bad` |
| `unsaved/` | Edits to files beside a chat that a shutdown cut off |
| `doc-cache/` | Documents Larch has read, kept for after a restart. **Settings > Advanced > Disk use** clears it |
| `settings.json` | The app's model libraries, "Let tasks use the web", the context window and Hugging Face address saved in **Settings > Advanced**, and a choice other than the default for adaptive mode (`"adaptive"`, on by default on a Mac) with its apps for calls (`"adaptive_call_apps"`) |
| `hf-token.json` | The Hugging Face token saved in **Settings > Advanced** and the Hub it was saved for, readable by you alone (on Linux and macOS). It is sent to that Hub alone, while it is the one in use |
| `dashboard/` | The Dashboard's sources, the entries it kept from them and its refreshes. See [Dashboard](dashboard.md#where-it-is-kept) |

Chats, memory and logs can hold anything you or the model wrote. Treat them as private and redact
them before you share them in a bug report.

## Agent settings

The agent reads `agent/config.toml` in the data directory. A missing file means every default. The
desktop app writes the same file when you change a setting. An unknown key is an error that names the
line and lists the valid keys. Write one `key = value` on each line, with a list on one line: the agent refuses tables and
lists that run over several lines.

```toml
# Folders the tools may read and write, after any --allow. ~ is your home folder.
allowed = ["~/Documents", "~/Projects"]

# Keep documents read on disk, so a restart doesn't read them again.
docs_keep_ready = true

# Read each of your messages in the background and save lasting facts to memory.
memory_capture = true

# Offer the git tools (changed_files, diff_file, show_file, log).
git_tools = false

# Search provider keys. Each key moves its provider ahead of the free one.
brave_key = ""
```

| Key | Default | Effect |
|---|---|---|
| `allowed` | none | Folders the file tools may use |
| `mcp_allow` | none | Folders MCP clients of `larch-agent mcp` may read when it gets no `--allow` |
| `docs_keep_ready` | `true` | Keep read documents on disk across restarts |
| `docs_cache_bytes` | 8 GiB | Most bytes the document cache may use |
| `memory_capture` | `true` | Save facts from your messages in the background |
| `recall_hits` | `5` | Lines a memory lookup returns, 1 to 10 |
| `git_tools` | `false` | Offer the git tools |
| `web_pages` | `5` | Pages a web answer reads, 1 to 10 |
| `thinking_budget` | `100` | Tokens the model may think before answering, up to 4096. `0` turns thinking off |
| `answer_max_tokens` | `0` | Longest answer after thinking. `0` is no limit |
| `tool_format` | from the model | `qwen3`, `llama3` or `mistral` |
| `memory_links` | `true` | Memory recall links lines that name the same person, so a question about a role or a name finds the other lines about them. `false` turns it off |
| `brave_key`, `serper_key`, `tavily_key`, `exa_key` | none | Web search provider keys |

The remaining keys (`router`, `router_margin`, `tool_grammar`, `probe_low`, `probe_high`,
`outside_pick`, `code_experts`, `code_verify`, `docs_workers`, `docs_route`,
`max_workers`, `paper_tokens`, `doc_followups`, `followup_tokens`, `memory_keys`, `web_reader`) tune
experiments and benchmarks. Leave them at their defaults. `docs_window` and `research_keep` are
accepted but no longer do anything.

## Environment variables

| Variable | Used by | Effect |
|---|---|---|
| `LARCH_API_KEY` | `larch serve`, `larch launch` | Shared key every request must send. Required for a non-loopback `--host` |
| `HF_TOKEN` | App, model downloads | Hugging Face token, for gated models. Sent only to the Hub, never across a redirect, and not to a Hub on plain http that isn't this computer. Used instead of a token saved in **Settings > Advanced** |
| `LARCH_HF_ENDPOINT` | App, model downloads | A Hugging Face mirror to use instead of `https://huggingface.co`. Used instead of an address saved in **Settings > Advanced**. A Hub on plain http that isn't this computer is sent no token |
| `LARCH_SETUP_CHANNEL` | `larch-setup` | Release channel: `stable` (default) or `candidate` |
| `LARCH_PREFIX_CACHE_BLOCKS` | App, `larch serve`, `larch-agent` | Blocks of 16 tokens kept for the prefix cache. Default 1024, or the whole pool in `larch serve`. `0` turns it off |
| `LARCH_FIT_DIAGNOSTICS` | Engine | Set to `1` to print how the model was fitted into GPU memory |
| `LARCH_KV_SPILL_BYTES` | App, `larch serve`, larch-agent's chat commands | Most bytes the engine writes to disk (the data folder's `spill` folder): chats' KV cache and states moved there when GPU memory is short, and on a Mac the prompt checkpoints of a model with recurrent layers, which take up to half of it (at most 8 GiB). Default: a quarter of that disk's free space past 10 GiB, at most 32 GiB. `0`, or a value that is not a number, turns it off |
| `LARCH_KV_DTYPE` | Engine | KV cache pages: `f16`, or `q8_0` (8 bits a value, about 1.9x the tokens in the same memory). Default `f16`, except the app and `larch serve` on a Mac, which use `q8_0`. Backends and models without `q8_0` pages (CUDA, HIP, Qwen 4, Inkling 2) use `f16` |
| `LARCH_HOST_EXPERTS_IN_FILE` | Engine, HIP | The experts that do not fit the GPU run from the mapped model file, so the system can drop their pages when memory is short. Set to `0` to copy them into memory instead. While such a model is loaded, do not overwrite or shorten its file in place: the process would end |
| `LARCH_PREFILL_STREAM_ROWS` | Engine, CUDA and HIP | Prompt chunks of at least this many tokens run the experts that do not fit the GPU on the GPU, copied there a layer at a time. Default 64, measured on an NVIDIA card. Where the experts stay in the model file (HIP), only chunks long enough to make up for the copy do: about 200 tokens while memory holds the file, more where it is read from disk. `0` leaves them on the CPU. Not used on integrated graphics |
| `LARCH_DRAFTER` | `larch serve`, `larch chat` | Draft model GGUF for speculative decoding, or `mtp` for the model's own MTP block. In `larch chat`, `--drafter` wins over it |
| `LARCH_GUESS_CHATS` | Engine | With a drafter, how many chats it guesses for at once. Unset, the load chooses |
| `LARCH_SERVE_SEATS` | `larch serve`, `larch launch` | `0` keeps the `max_batch_seqs` default (16) where serve would choose 1 or 8 seats |
| `LARCH_DRAFTER_BESIDE` | App, `larch serve` | A drafter beside the model guesses for it: a GGUF in the model's folder whose file name holds `draft` or `dflash` and whose header is a DFlash drafter of the model's width, vocabulary and layer count (the shape alone, so another model's drafter of that shape fits too; of several, the one sharing the longest name prefix with the model), else, on a Mac, a Qwen 4 model's own MTP block. Default: on a Mac, off elsewhere (measured on a Mac only); `1` turns it on, `0` off. With a DFlash drafter found, `larch serve` answers 8 chats at once unless `--seats` says otherwise. `scripts/dflash_convert.py` writes a drafter at Q8_0 unless given `--quant q4_k`, which makes it about half the size: with q36 on a 24 GB Mac, serve plans no draft seat for the Q8_0 file |
| `XDG_DATA_HOME` | Linux | Moves the data directory |

Build-time variables (`LARCH_BACKEND`, `LARCH_CUDA_ARCH` and others) are in
[Building from source](build.md#build-configuration).

## Knobs

Knobs are engine settings. Most of them change while the engine runs, between two steps, without
interrupting a chat. `larch knob list` prints all of them. These are the ones worth knowing:

| Knob | Default | Range | Takes effect | Effect |
|---|---|---|---|---|
| `max_batch_seqs` | `16` | 1 to 64 | Live | Most requests computed together in one step |
| `prefill_chunk_tokens` | `512` | 64 to 8192, in steps of 64 | Live | How much of a long prompt is read per step, so one long prompt doesn't stall other chats |
| `schedule_policy` | `decode_first` | `decode_first`, `balanced`, `prefill_first` | Live | Whether running chats or new prompts go first |
| `max_waiting` | `256` | 0 to 4096 | Live | Requests that may queue before new ones are refused. `0` refuses every request |
| `temperature_default` | `0.7` | 0 to 2 | Next request | Temperature when a request doesn't set one |
| `top_p_default` | `0.95` | 0 to 1 | Next request | |
| `top_k_default` | `40` | 0 to 64 | Next request | |
| `repeat_penalty_default` | `1` | 1 to 2 | Next request | `1` is off |
| `max_context` | `8192` | 512 to 1048576 | Model reload | Tokens of context per chat. The app, `larch serve` and larch-agent's chat commands grow it to what the memory holds when it is not set (in [adaptive mode](app.md#memory-beside-your-other-apps) to 32,768 at most, or 65,536 with an image projector). On a Mac whose GPU cannot hold a mixture of experts' experts, such as Qwen 4 35B on 16 GB, it is 32,768 at most, also when set higher |
| `kv_pool_fraction` | `0.85`, or `0.95` in `larch serve` | 0.3 to 0.95 | Model reload | Share of free GPU memory used for chats' state |
| `device` | `0` | 0 to 63 | Restart | Which GPU to use |

On a model whose experts do not all fit on the GPU, Larch plans for 4 chats at once by default and keeps the
experts that do not fit in system memory. `max_batch_seqs=8` plans for 8 instead: faster in total once about 8
chats run together, a little slower with 1 to 4, and a longer wait between tokens for the slowest chats. Set it at
startup, or live: a live change reloads the model once no request is running.

Set them at startup with `--set`, or live inside `larch chat`:

```sh
larch chat -m model.gguf --set max_context=32768 --set max_batch_seqs=8
```

```text
> /knob set prefill_chunk_tokens 1024
> /knob revert 3
```

See [CLI](cli.md#chat) for the other in-chat commands.
