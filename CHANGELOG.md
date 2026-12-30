# Changelog

Notable changes to Larch, newest first. Versions follow [Semantic Versioning](https://semver.org/);
before 1.0, a minor version can change interfaces and file formats.

## Unreleased

### Platforms
- Linux on 64-bit x86: CPU and NVIDIA CUDA, and AMD HIP when its release gate passes. Install with
  `install.sh`, the same command as on a Mac.

### App and agent
- **Data for a meta-analysis**: in a chat with a folder of trial papers attached,
  `/meta-analysis <question>` reads each paper two times, with thinking off and on, and writes a
  report with the pooled effect, a CSV and an audit. Every value has its page and a quote, code
  checks it against the paper, and values that fail a check or differ between the two readings are
  flagged.
  See [Ask about your documents](docs/documents.md#data-for-a-meta-analysis).
- PDF symbol fonts (preview, `LARCH_PDF_SYMBOLS=1`): a paper set in the symbol fonts many journals
  used until about 2019 reads "±", "−", "<" and "×" where every reader gave "6", "2", "," and "|",
  or nothing ("CI 22.4, 59.3" for "CI −22.4, 59.3"). Larch gives those fonts the Unicode map their
  files lack, in a copy that every reader reads, and the meta-analysis checks then check those pages.
- Sideways PDF tables (preview, `LARCH_PDF_UPRIGHT=1`): a page whose text runs up the page, as a wide
  table set across a portrait page often does, is turned in the same copy, so the table readers and
  poppler read it across with its headers instead of as loose columns of numbers.
- Docling tables read column names Docling took for data as headers, and give a row label Docling
  put in the middle of a merged block to every row of the block.
- POTATR as the second table reader (preview, `LARCH_PDF_POTATR=1`, installed with
  `scripts/install-table-readers.sh --potatr`): Kensho's MIT page-table model reads each table a
  second time in place of Indra's tiny models, and its cells are compared with Docling's in the
  same place in the table, row label and headers too, so a value Docling put under the wrong row
  or header is flagged for the meta-analysis checks. On 58 open-access crop papers, the two read
  the same on 50 to 61% of the table cells (99% right), against 30 to 31% with Indra, and 38 to 46%
  of Docling's wrong cells were flagged, against 3 to 19%.
- A table value with a character no font maps ("1.23" and a broken glyph for "1.23*") is never one
  the two readers read the same: both took it from the same broken text.
- Memory recall finds people by the roles other lines give them: "when is my sister's birthday?"
  finds "Ines was born on 14 March 1991" when another line says "my sister Ines". "Tell me
  everything about my sister" lists her lines, and "how do I contact whoever repaired the boiler?"
  reaches the plumber's number through the line that names him. `memory_links = false` in
  `agent/config.toml` turns it off.

### App
- **Files beside the chat**: a file Larch wrote shows as a card in the chat, and it or a file you
  attached opens in a panel beside the conversation: code and text with line numbers, Markdown,
  pictures and SVG drawings, and the text read from a PDF. Select and copy work.
  See [The desktop app](docs/app.md#files-beside-the-chat).
- **Edit a file beside the chat**: **Edit** in the file panel turns a small text file into an editor,
  and **Save** (`Ctrl S`) writes it back whole, keeping its line endings. A file that no longer
  holds the text you began from is not overwritten without asking, and unsaved changes are not
  dropped without asking: they keep the panel on the file and the app on its chat.
- **Point at part of a file**: select lines in the file panel, or drag a box on a picture, and add
  it to your next message. It shows as a chip above the message box that one click removes.
- **Dashboard** (preview): a month of your money from the statements, bills, receipts, pay slips
  and mail you add: folders of PDF, text and Markdown files, `.eml` and `.mbox` mail exports, and
  Notion through **Connect an app**. Spending by category, income, subscriptions, bills due in 30
  days, price changes and renewals, and every figure opens the lines it came from. The model reads
  with no tools, and a number is kept only where Larch finds it on the line the model cited. It
  runs on the loaded model while the app is open. See [Dashboard](docs/dashboard.md).
- Home's **This month** card shows the month's spending, bills due and price changes.
- **Tools > Connect an app** installs an app's own MCP server from the MCP registry in one click and
  opens its sign-in, starting with Notion.

### Agent
- Larch's own PDF table reader reads each table on a page apart from the running text, caption and
  notes around it, so its cells land in their rows and columns. On open-access crop and plant
  science papers with poppler installed, 25% to 34% of table cells are now in the right row and
  column, up from 3% to 9%; on a Mac without poppler, 16% to 19%.
- PDF tables are read with [Docling](https://github.com/docling-project/docling) when it is
  installed (`scripts/install-table-readers.sh`), and each cell is checked against a second reader,
  the tiny models of Indra OCR. On the same papers, 63% to 76% of table cells are right, and so are
  98% of the cells that both readers read the same. Larch runs both offline, and reads tables
  itself without them. See [Documents](docs/documents.md#tables).
- `larch-agent dashboard-bench` scores the Dashboard's reader on an invented paperwork set with an
  answer key (`bench/agent/dashboard`).
- Memory recall also searches the Dashboard's entries, each with the line it came from, and links a
  payee to the role a fact gives it, so a chat answers "how much does my employer pay me?" from
  the pay slips read (`bench/agent/ledger-recall`).

### Engine
- On a Mac, when other apps hold more of the GPU than a desktop does (about 1 GB), a load keeps
  that memory free when it plans, so a model no longer loses its GPU with `Insufficient Memory`
  beside another GPU app: beside a Blender render on a 24 GB Mac, m18 and q36 each failed on their
  first request, and now serve. A quiet desktop plans as before.
- A GPU fault's log names the GPU's own reason on a `larch fault detail:` line, such as Metal's
  `Insufficient Memory` or a GPU timeout.

## 0.1.1

Larch for Windows, and fixes for the Mac install.

### Platforms
- Windows 11 on 64-bit x86: CPU, and NVIDIA CUDA on RTX 30, 40 and 50 series cards. Install from
  PowerShell with `install.ps1`.

### Install
- macOS: a disk image, `larch-installer-aarch64-apple-darwin.dmg`, holds Larch Setup, so a Mac
  installs without the terminal. It replaces the zip of Larch Setup and is listed in `SHA256SUMS`.
- macOS: the install command no longer needs `python3`, so a Mac without Apple's command line
  developer tools installs without first downloading them.
- The installer window wraps a long install path inside its box.
- The installer downloads its first model over several connections at once, as the app's Models
  page already did.

### Server
- `larch serve` starts with a 32,768-token context unless `--set max_context` chooses one, so
  Claude Code's first request (about 12,000 tokens) fits. A MoE model short of memory moves expert
  layers to host memory first (slower decode on a small GPU); otherwise the context halves down to
  8,192 in one load. `--set max_context=8192` keeps the old plan.
- Thinking can be turned off per request: OpenAI's `reasoning_effort: "none"`,
  `chat_template_kwargs.enable_thinking` or Ollama's `think`, and Anthropic's `thinking`. An
  Anthropic request without `thinking` no longer thinks, as in Anthropic's API. `--thinking on|off`
  sets the default.
- `POST /v1/responses`: OpenAI's Responses API, so Codex CLI runs against `larch serve`
  (`wire_api = "responses"`). Text, function calls, JSON output, reasoning and streaming;
  `previous_response_id` is refused, since nothing is stored.
- Images: with `--mmproj` (not on Mac yet), user messages may carry base64 images (OpenAI
  `image_url`, Responses `input_image`, Anthropic `image`); without a projector they are refused
  with a `400`.
- An answer that ends inside its think block with a tool call there (Qwen 3.5 after a tool result)
  makes that call instead of coming back empty, and EOS no longer shows in reasoning text.
- `/v1/responses` sends `reasoning` input items back to a thinking model as its earlier turns'
  reasoning, as its chat template renders an agent's tool loop.
- `larch launch codex` runs Codex CLI against `larch serve` through `/v1/responses`.
- `ignore_eos` on every generating endpoint, as in llama-server, for load tests.
- `/v1/models` lists `context_length`; `/api/status` counts reclaimed parked blocks, new
  conversations and prefix-cache hits.
- A thinking model's reasoning streams as it is written: OpenAI `reasoning_content` deltas and
  Anthropic `thinking` blocks, so clients no longer wait in silence through a long think.
- Agents keep their history between turns. Every conversation parks in its own session, a dense
  model's too, and a hybrid model's state moves to host memory (a quarter of what is free after
  the load, at most 2 GiB) when another conversation needs its slot, so its KV stays. A conversation whose last turn ended in tool calls
  is evicted last, and an answered turn's prompt stays in the prefix cache after its conversation
  ends.
- A waiting agent's KV moves to disk (unnamed temporary files, at most 8 GiB) when the pool needs
  its blocks, and comes back for its next turn instead of the whole history being computed again.
- `larch serve`'s KV pool takes 95 % of the room after the headroom, and a MoE whose weights map the
  file on Metal keeps 4 % of the GPU memory as headroom, not 5 %.
- `larch serve` runs a new prompt at once beside other conversations' replies on a Mac, rather than
  in 512-token pieces paced around them: an agent's next turn waits on its first token
  (`LARCH_DECODE_SHARE` still sets the pacing).
- `/v1/completions` returns the think block its prompt opens as text, as llama-server and vLLM do,
  so a thinking model's stream starts at its first token rather than after the whole block.

### Engine
- Mixture-of-experts models that keep some expert layers in system RAM beside an NVIDIA GPU run
  faster with several chats, and `larch faster` writes a smaller copy of such a model that fits on
  the GPU.

## 0.1.0 (25 Nov 2026)

The first public release, for Apple silicon Macs (Metal and CPU). Windows and Linux builds are
coming soon; until then their install commands say so and stop.

### Engine
- Runs GGUF models of the `llama`, `qwen2`, `qwen3`, `qwen3moe`, `qwen35` and `qwen35moe`
  architectures on CUDA (RTX 30, 40, 50), Metal (Apple silicon) and the CPU. HIP (AMD) as a preview.
- Serves many conversations from one GPU, keeping each conversation's state between turns.
- Keeps some of a mixture-of-experts model's expert layers in system RAM when it doesn't fit.
- `larch serve`: OpenAI- and Anthropic-compatible HTTP API on localhost.
- Runtime knobs that change between engine steps without interrupting a chat.
- One fault path: a GPU fault or hang fails active requests cleanly and exits with code 3;
  `larch supervise` kills and restarts in under 2 s.

### App and agent (preview)
- Desktop app with chats, documents, tasks, models and tools. A first launch asks what to call you
  and offers a short tour of the app, which Settings › General replays.
- Folio: answers from attached documents with checked page quotes, kept ready across restarts.
- Agent tools for files, memory, web research, git, code in a sandbox and MCP servers.
- Discover recommends models by the GPU's memory, up to a 35B A3B model (Q3_K_M) at 18 GB or more.

### Install
- Installers for Windows, macOS and Linux that check every download against a signed manifest, with
  update, rollback and uninstall.
