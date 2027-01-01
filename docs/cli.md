# CLI reference

This page lists the `larch` commands and their options. Every command also prints its options with
`--help`. For the agent's commands, run `larch-agent --help`; for the installer, see
[Install](install.md#update-roll-back-remove).

Examples use `<dir>` for the folder that holds your GGUF files and the aliases from
[Models](models.md#the-tested-models). Binaries built from source are in `./target/release/`; installed
ones are on your `PATH` as `larch`.

## Chat

```
./target/release/larch chat -m <dir>/m1.gguf --max-tokens 512
```

Wait for `larch: ready`, then type a message at the `>` prompt. After each answer, larch prints the speed
of that turn. The numbers below are an example and change with the model and the machine:

```
larch: ready
transcript 1791831519825476000-28246; /status, /knob, /ab, /reset, /quit
> What is the capital of France?
The capital of France is Paris.
213.47 tok/s · TTFT 44.13 ms · 42 prompt + 8 generated · 0 cached · 49 parked
```

TTFT is the time to the first token. `cached` is the number of prompt tokens that larch did not compute
again. The conversation kept their attention state (the KV cache) from the previous turn.

| Option | Effect |
|---|---|
| `--max-tokens <n>` | Maximum tokens for each answer. If unset, runs until the model ends or the context fills |
| `--system <text>` | System message for a new conversation |
| `--temperature <t>` | Sampling temperature. If you do not set it, the current knob value applies |
| `--stop <text>` | Stop string. You can repeat it |
| `--set <knob>=<value>` | Knob value at startup. You can repeat it |
| `--device <n>` | GPU ordinal. The default is 0 |
| `--no-keep-kv` | Don't keep the conversation's state between turns. Each turn computes the whole prompt again |
| `--mmproj <file>` | Vision projector GGUF for the model, so images in a resumed chat are seen again |
| `--drafter <file>` | Draft model GGUF for speculative decoding, or `mtp` to use the model's own MTP block. The load keeps it at the most guessing chats (up to eight) whose memory costs no chat, else at one, and loads without it where one would not fit on the GPU; `LARCH_GUESS_CHATS` sets the count by hand |
| `--drafter-auto <file>` | A draft model that is used only if its memory costs no chat. `--drafter` wins over it |
| `--cpu` | Run on the processor, slowly. With no usable GPU, `larch chat` does this by itself; `larch serve` needs the option, and says so when it stops |
| `--resume <id>` | Continue the transcript with this ID |
| `--data-dir <dir>` | Base directory for transcripts |
| `--fail-overflow` | Reject a prompt that is too long. The default drops the oldest exchanges |

A knob is a runtime parameter of the engine, for example `max_batch_seqs`. `larch knob list` prints all
knobs with their defaults and ranges.

These commands work inside a conversation:

- `/status` prints the health of the engine and the number of parked tokens.
- `/knob list`, `/knob get <name>`, `/knob set <name> <value>` and `/knob revert <revision>` read and change knobs.
- `/ab <knob>=<value> [period_steps]` alternates between two values of a knob. `/ab stop <trial>` stops it.
- `/reset` starts the conversation again and releases its KV cache.
- `/quit` exits.

Ctrl-C exits at once: an answer it interrupts, and its question, are not saved.

Larch writes the transcript after every turn to `chat/<id>.jsonl` in the data directory. The data directory
is `~/Library/Application Support/larch` on macOS, `%LOCALAPPDATA%\larch` on Windows and
`$XDG_DATA_HOME/larch` on Linux, or `~/.local/share/larch` when `XDG_DATA_HOME` is not set.

Do not start two larch GPU processes on one device at the same time. Each engine sizes its buffers from the
free memory that the device reports when it loads, so two engines that load together can both count the
same free memory and exhaust it.

## Serve

```sh
larch serve -m <dir>/m4.gguf
```

| Option | Effect |
|---|---|
| `--host <addr>` | Address to listen on. The default is `127.0.0.1`. Any other address needs `LARCH_API_KEY` |
| `--port <n>` | Port. The default is `8080` |
| `--name <name>` | The model name `/v1/models` shows. The default is the file name without `.gguf` |
| `--tool-format <f>` | `qwen3`, `llama3` or `mistral`, for a model whose GGUF names the wrong one (Mistral GGUFs say `llama`) |
| `--tool-grammar` | Constrain tool calls to their schema, as the agent does |
| `--seats <n>` | Chats answered at once. Fewer stream each chat faster while the others wait longer to start; more finish more in total. The default is one with `--adaptive` and for manually selected contexts above 32,768; otherwise the `max_batch_seqs` knob's, 16, or 8 with a DFlash drafter found beside the model (`LARCH_DRAFTER_BESIDE`); on one 24 GB M5 Mac with a 35B model, a drafter and 16 chats, `--seats 4` streamed each chat about 1.6 times faster than `--seats 8` for about 6% less in total; `--set max_batch_seqs` wins over `--seats`; a Qwen 3.5/3.6 model answers at most 8 at once |
| `--adaptive` | On a Mac: use only the memory your other apps leave ([adaptive mode](app.md#memory-beside-your-other-apps)). One chat at once unless `--seats` says otherwise. Use it on a Mac with 16 GB for a mixture of experts larger than the GPU's memory, such as Qwen 4 35B: without it the model can take more memory than the Mac has |
| `--set <knob>=<value>` | Knob value at startup. You can repeat it |
| `--mmproj <file>` | Vision projector GGUF for the model, so requests may carry images. Refused on a Mac for now |
| `--thinking <on or off>` | Whether a thinking model thinks when the request doesn't say. Unset, OpenAI requests follow the chat template and Anthropic requests don't think |
| `--fit-context` | With `--set max_context=N`, retry memory refusals at smaller contexts down to 32,768; the server reports its actual window |
| `--device <n>`, `--cpu` | As for `chat` |

Endpoints, request fields and authentication are in [HTTP API](api.md).

`-m` takes a path or a name, such as an Ollama model like `qwen3.5:9b`: see
[Models you already have](models.md#where-to-get-models).

## Launch

One command runs a coding agent on a local model:

```sh
larch launch claude -m qwen3.5:9b
```

On an NVIDIA or AMD card the automatic context stops at 32,768 tokens, which is too small for Claude Code. Ask for more with
`--context`, and Larch tries smaller windows if that one doesn't fit:

```sh
larch launch claude -m qwen3.5:9b --context 65536
```

On a computer without a supported GPU, start the server yourself with `larch serve --cpu -m <model>` and leave `-m` out here:
`larch launch` can't pass `--cpu`.

`larch launch` uses the `larch serve` already listening on the port. If none is running, it starts one with
`-m` and stops it when the agent exits. It then runs the agent with the settings that point it at the
server. It never edits the agent's own configuration files. Ctrl-C reaches the agent, which stops its
turn, and leaves the server running. The server's log goes to `logs/serve-<port>.log` in Larch's data
folder, so it does not draw over the agent's screen.

Run it again in another terminal and the second agent uses the same server, with requests queued
or batched according to its seats. A server that is still loading its model is waited for. A server that `larch launch` started still stops when the agent
it started for exits. For a server that agents come and go on, run `larch serve -m <model>` in a
terminal of its own and launch agents without `-m`. Newly started servers use serve's usual seat
policy: an explicit context above 32,768 defaults to one seat unless overridden. Use `--seats 4`
or `--seats 8` when you need concurrent helpers; `LARCH_SERVE_SEATS=0` preserves the knob's default.
The KV pool is shared, not a full context allocation per seat. A long-context single-agent launch can use
`larch launch claude -m model.gguf --context 262144`. It retries smaller windows on memory refusal
and tells the agent the window that actually loaded.

| Agent | What it gets |
|---|---|
| `claude` (Claude Code) | `ANTHROPIC_BASE_URL` and `ANTHROPIC_AUTH_TOKEN`; `ANTHROPIC_MODEL` and the four `ANTHROPIC_DEFAULT_*_MODEL` variables, set to the served model; `CLAUDE_CODE_DISABLE_1M_CONTEXT`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS` set to the server's context, and `CLAUDE_CODE_MAX_OUTPUT_TOKENS` set to a quarter of it, from 8,192 to 32,000, unless you set it. The same settings also go in a temporary `--settings` file, which wins over `~/.claude/settings.json`; a `--settings` of your own is read into that file, and what it sets wins |
| `codex` (Codex CLI) | A `larch` model provider through `-c` overrides, on `/v1/responses` (`wire_api = "responses"`), with `model_context_window` set to the server's context and `model_auto_compact_token_limit` to four fifths of it |
| `opencode` | A `larch` provider through `OPENCODE_CONFIG_CONTENT`, with the model's `limit` set to the server's context and a quarter of it for output, and the `build` and `plan` agents and the session titles set to that model |

The model's requests stay on this computer. For the launched agent only, `larch launch` turns off
`ANTHROPIC_API_KEY`, your own gateway and the Bedrock, Vertex and Foundry switches of Claude Code, and
every provider but `larch` in OpenCode, and it adds `127.0.0.1,localhost` to `NO_PROXY`. Settings you
pass yourself after `--` still win, and so do your organization's managed settings.

Each agent is told the server's context so that it compacts its conversation before the server
refuses it; on its own, Claude Code assumes 1M tokens for a model name it does not know and
OpenCode 200,000. Claude Code compacts at its window less its answer cap (at most 20,000) less
13,000 (read from Claude Code 2.1.337's own code), so the smaller cap leaves the conversation more
of a small window. Below about 44,000 tokens of context it still compacts before its own prompt and
tools fit, and `larch launch claude` says so. A prompt past the
context gets Anthropic's `prompt is too long` message on every API, and the code
`context_length_exceeded` on the OpenAI APIs, which Codex compacts on.

| Option | Effect |
|---|---|
| `-m <model>` | The model to serve when no server is running, as `serve -m` takes it. With a server running, it must be the model that server serves |
| `--port <n>` | The port of the server to use or start. The default is `8080` |
| `--seats <n>` | Seats for a new server; defaults to serve's seat policy |
| `--context <n>` | Requested context for a new server; above 32,768, retry smaller windows on memory refusal. Stop the existing server or choose a different port before changing seats, context or adaptive mode |
| `--adaptive` | Start the new server with `larch serve --adaptive` |
| `-- <args>` | Passed to the agent |

`LARCH_API_KEY`, when set, is sent to the server and handed to the agent. Anthropic doesn't endorse
or support routing Claude Code to non-Claude models through a gateway
([its words](https://code.claude.com/docs/en/llm-gateway)), and the agent's quality depends on the
model you choose.

## Benchmark

`larch bench` runs a fixed workload and prints one summary line. With `--json`, it also writes the full
result in the `larch-bench/1` schema.

```
./target/release/larch bench -m <dir>/m1.gguf --workload chat --concurrency 1 --machine mac --json w1.json
```

```
w1-chat.jsonl c=1: 12 requests, 0 failed, 0 cancelled, 157.52 tok/s, TTFT p50 52.4 p99 130.0 ms, TPOT p50 5.70 p99 7.28 ms
```

TPOT is the time for each token after the first.

Larch carries the prompts of each workload, the files in the second column of this repository's `bench/prompts` folder.
`--prompts <file>` runs a file of your own. `--mode batched` needs none.

| `--workload` | Prompt file | Content | Usual `--concurrency` |
|---|---|---|---|
| `chat` | `w1-chat.jsonl` | One conversation of 12 turns | 1 |
| `chats` | `w2-chats.jsonl` | 8 conversations of 8 turns | 4, 8 |
| `agent` | `w3-agent.jsonl` | Agent loops on a system prefix of 4096 tokens | 1, 3 |
| `batch` | `chat.jsonl` | 200 independent prompts | 1, 4, 8, 16 |
| `longprompt` | `w5-longprompt.jsonl` | Prompts of 2048 and 4096 tokens | 1 |

- `--concurrency 1,4,8` runs the values in sequence and writes `<stem>-c<N>.json` for each.
- `--mode serve` is the `batch` workload. `--slice K/N` runs part K of N at `--concurrency 1`, and `scripts/bench-join` merges the parts.
- `--mode batched --pp 512 --tg 128 --npl 1,4,8,16` runs the fixed shape of `llama-batched-bench`.
- `--set <knob>=<value>` sets a knob at startup. `--set <knob>=<value>@<seconds>` changes it during the run.

`bench/README.md` has the workload rules, the result schema and the llama.cpp and Ollama baselines.
`python3 scripts/baseline.py --machine <m> compare <a.json> <b.json>` compares two results of a model that has a
file in `bench/manifest` (today m1, m4, m5 and m13); `<m>` is the `--machine` both runs were recorded with. If the two runs
differ in model, workload, concurrency or context size, the command refuses.

## Other commands

| Command | Purpose |
|---|---|
| `larch info` | Lists the devices, the backend and the driver versions |
| `larch knob list` | Prints the knob registry |
| `larch parity -m <gguf> --ref <dump.jsonl> --bound <kl> --margin <nats>` | Compares the logits of the engine with a llama.cpp dump. Exit code 0 is a pass, 1 is a missed gate and 2 means that it did not run |
| `larch faster -m <gguf> [-o <out>]` | Writes the faster copy of a model an NVIDIA GPU holds only in part (the app's **Faster on this computer**; the copy runs faster only on a CUDA build), beside the model as `<name>.faster.gguf` by default. Only files Larch carries a routing histogram for are accepted; the source is checked, never changed, and an existing file at the output path is never replaced. The output folder's drive must support hard links (not FAT32 or exFAT) |
| `larch repack` | Writes a copy of a mixture-of-experts model with some layers' experts at Q2_K |
| `larch routes-check` | Checks the faster GPU routes on this card and saves which ones passed |
| `larch tokcheck -m <gguf> --ref <tokens.jsonl>` | Compares the tokenizer with a llama.cpp tokenization dump |
| `larch supervise -- <command>` | Runs a command and starts it again each time it fails, with a backoff. An engine fault (exit code 3) restarts it at once. An exit with code 0 ends the supervisor. A marked Larch serve startup refusal (exit 78 on the first run before Ready) stops it with an error. Later failures and unrelated commands retain normal recovery |

Each command prints its options with `--help`.
