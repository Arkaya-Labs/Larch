# Changelog

Notable changes to Larch, newest first. Versions follow [Semantic Versioning](https://semver.org/);
before 1.0, a minor version can change interfaces and file formats.

## Unreleased

Fixes for 0.1.5, and:

### Meta-analysis and PDF reading
- **Data for a meta-analysis**: in a chat with a folder of trial papers attached,
  `/meta-analysis <question>` reads each paper two times, with thinking off and on, and writes a
  report with the pooled effect, a CSV and an audit. Every value has its page and a quote, code
  checks it against the paper, and values that fail a check or differ between the two readings are
  flagged. Each outcome is pooled on its own, rows with a sure problem are left out of the pool, and
  a control shared by several rows has its count split among them. The report and the chat's
  answer say that the result is a draft to check; the docs give the measured miss and error rates.
  See [Ask about your documents](docs/documents.md#data-for-a-meta-analysis).
- PDF symbol fonts (on by default; `LARCH_PDF_SYMBOLS=0` turns it off): a paper set in the symbol fonts many journals
  used until about 2019 reads "±", "−", "<" and "×" where every reader gave "6", "2", "," and "|",
  or nothing ("CI 22.4, 59.3" for "CI −22.4, 59.3"). Larch gives those fonts the Unicode map their
  files lack, in a copy that every reader reads, and the meta-analysis checks then check those pages.
- Sideways PDF tables (on by default; `LARCH_PDF_UPRIGHT=0` turns it off): a page whose text runs up the page, as a wide
  table set across a portrait page often does, is turned in the same copy, so the table readers and
  poppler read it across with its headers instead of as loose columns of numbers.
- Docling tables read column names Docling took for data as headers, and give a row label Docling
  put in the middle of a merged block to every row of the block.
- Larch's own PDF table reader reads each table on a page apart from the running text, caption and
  notes around it, so its cells land in their rows and columns. On open-access crop and plant
  science papers with poppler installed, 25% to 34% of table cells are now in the right row and
  column, up from 3% to 9%; on a Mac without poppler, 16% to 19%.
- PDF tables are read with [Docling](https://github.com/docling-project/docling) when it is
  installed (`scripts/install-table-readers.sh`), and each cell is checked against a second reader,
  the tiny models of Indra OCR. On the same papers, 63% to 76% of table cells are right, and so are
  98% of the cells that both readers read the same. Larch runs both offline, and reads tables
  itself without them. See [Documents](docs/documents.md#tables).
- `larch serve`: `/v1/chat/completions` takes `thinking_budget`, the name Alibaba Cloud Model Studio's and
  SGLang's Qwen APIs use: a request that thinks closes its think block after that many tokens and
  then answers, as the app's own turns do. Before, a long think could use the whole `max_tokens`
  and leave no answer.

### App
- **Models** and **Discover** say whether a model fits this computer, before it is downloaded and
  after, from the engine's own plan of the load: how many chats it has room for, whether part of it
  runs on the CPU or is read from the SSD, or what it is short of. Every downloaded model used to
  say "Not checked". One the engine cannot plan for still does.
- Replies keep the stars of `5 * 3 * 2` and `SELECT *`, prices such as "($$)" stay text, and copied lists and
  tables keep their numbers and rows.
- A message sent while a model loads waits for it. Quitting names what it would stop, and asks first.
- A download never replaces another model that has the same file name.
- A message that could not be sent goes back to its own chat, with its pictures.
- Text fields have undo and redo, and the usual keys to move and select.
- A second copy of the app says that Larch is already open, and ends.

### Agent
- Answers from documents and web pages check their quotes, numbers and page numbers before they
  show, and are written once more when a check fails. When that fails too, a line under an answer from
  documents says what Larch could not find in them.
- A question about documents too long to read whole is answered from the whole pages that match it
  best, read in one go. Several readers used to pull facts out of short parts first, and often missed
  an answer that was there. The line under an answer that said two files give different values is gone.
- Stop ends a turn at once while a linked page still loads. It waited up to 10 seconds for a site that did not answer.
- A web answer that is not in the first part of its pages is looked for in the rest of them before Larch says
  that the pages do not answer. A note says when those pages never write a name the question gives.
- The note that a number is not in the pages an answer cites shows only when no part of those pages has it.
- It reads Word files (`.docx`), attached or in a folder.
- Where `pdftotext` is not installed, some PDFs read with spaces inside words and numbers, "1 14%" for "114%". They read
  right now; one that Larch read before does once its file changes.
- Two attached files of the same name show with their folders, so an answer says which one it used.
- "I start a new job on 5 January", told in December, is remembered for next January, not the one that is long past.
- A scanned PDF too long to read whole is answered from the text read from its pages. It used to be
  "no text". A chat in the terminal reads scans too.
- Asking not to search holds: "you don't have to look it up" no longer searches.
- The Dashboard reads its sources once more after this update, as its rules for dates, signs and
  currencies changed. Entries stay until they are read again.
- The Dashboard counts money that came in when its reader gave it a due date that no line shows. It used to leave it out.
- Edits keep a file's Windows line ends and byte order mark.
- A file or a first answer of more than about 800 words is written whole. A long file failed with "tool call has a
  malformed tag", and a long answer stopped with "say continue".

### Server
- Claude Code: a picture or PDF in a tool's result no longer fails the request, and its tool search works.
- Codex: the tools of MCP servers reach the model, and your own `-c` settings after `exec` no longer send an older
  Codex to OpenAI in place of Larch.
- `larch launch claude` keeps its session on this machine: it sets aside another gateway, cloud provider or
  key in Claude Code's settings for that session, also when you pass a `--settings` of your own. `larch launch opencode`
  offers only Larch's model. `larch launch` connects only to `larch serve`.
- A tool call's arguments can come in any order, and a file that holds call markup is written whole.
- `larch bench` carries its prompts, so it runs from an installed copy.

### Engine
- A model file that needs something larch does not run is refused when it loads, with the reason, and
  not at the first message. Split models load for Inkling 2 and repack.
- Mac: a model loads right after another Larch closed. It was sometimes refused as too big, or ran slowly until
  the next restart, as the closed one's memory still counted.
- The same `seed` gives a different text than in 0.1.5: it no longer depends on what a drafter guessed, so a seed
  repeats its text beside a drafter too.
- Split models read their saved documents once more.

### Install
- Setup finishes an uninstall that was stopped, with the deletion of your data if you asked for it, deletes what a
  stopped install left, and reopens the app when an update cannot start.
- `larch-setup repair` keeps the version you rolled back to and pinned.
- The first model it offers fits the graphics card's memory.

## 0.1.5 (20 Dec 2026)

### Install
- Windows: updating from inside the app no longer fails because the app's own folder is in use. An update that starts from 0.1.4 or older
  can still fail this way, since it runs the older setup: close the app and run the install command again.

## 0.1.4 (20 Dec 2026)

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
- **Settings › Advanced** shows the engine, the local server, downloads and disk use, and sets the context window, a Hugging Face
  token and a web search key.
- Discover and the installer recommend Qwen 4 35B in place of Qwen 3.5 35B, and a Discover row has a menu for the quantization.
  A row no longer offers a repository's small drafter file as the model.
- Model downloads carry on after a network drop, keep a Mac awake, and say how much space to free on a full disk. A downloaded model loads when none is loaded.
- A model is paired only with an image projector that fits it, and a refused image says why.
- A task step on a small model no longer returns its own JSON instructions as the result.

### Agent
- A tool call the model makes inside its reasoning now runs, instead of showing as text.
- Inkling 2: thinking can be turned off or limited.
- Document answers no longer show the notes that marked a quote or number Larch could not find on its page.

### Server
- `larch serve --seats <n>` sets how many chats are answered at once. The default is 16 (at most 8 on Qwen 3.5 and 3.6), 8 with a drafter beside
  the model, or one with `--set max_context` above 32,768.
- `--fit-context` lets `larch serve` start with a smaller context than `--set max_context` asked for, instead of stopping.
- A refused start exits with code 78, and `larch supervise` no longer restarts it in a loop.

### Install
- On a Mac with Apple silicon, setup offers the PDF table readers, Docling and the tiny models of
  Indra OCR (which Larch does not use yet), as an optional download (about 1 GB, 2.5 GB on disk):
  a box in the installer, a question in `larch-setup`, or `larch-setup tables get`. They come from
  the signed release with their own Python, so a Mac with only the app needs nothing else, and
  setup checks the free space before it downloads and each file against the release. Readers it
  did not install stay, under another name. The release builds them from hash-pinned packages and
  models, stops on a license it does not allow, and attaches the source of the LGPL and GPL
  libraries some of those packages bundle.

### Engine
- Faster answers on Apple silicon with several chats at once. See [Performance](docs/performance.md).
- On a Mac, when other apps hold more of the GPU than a desktop does (about 1 GB), a load keeps
  that memory free when it plans, so a model no longer loses its GPU with `Insufficient Memory`
  beside another GPU app: beside a Blender render on a 24 GB Mac, m18 and q36 each failed on their
  first request, and now serve. A quiet desktop plans as before.
- A GPU fault's log names the GPU's own reason on a `larch fault detail:` line, such as Metal's
  `Insufficient Memory` or a GPU timeout.

### Install
- Uninstall works from the installed `larch-setup` on macOS and Linux, and asks one question.

## 0.1.3 (10 Dec 2026)

- Windows: the install no longer fails at its `PATH` step when another app's window doesn't respond.
- GGUF files with `IQ4_NL`, `IQ4_XS` and `IQ3_S` weights load on NVIDIA GPUs and the CPU.

## 0.1.2 (9 Dec 2026)

### Platforms
- Linux on 64-bit x86: CPU and NVIDIA CUDA, and AMD HIP when its release gate passes. Install with
  `install.sh`, the same command as on a Mac.
- Windows: the install command works in the PowerShell 5.1 that Windows comes with, and leaves the terminal open.

### Models
- Qwen 4 35B: text, images (not on a Mac), long contexts through its sparse attention, and guessing.
- Inkling 2 Mini on a Mac, with images.
- On a Mac, a mixture-of-experts model too large for memory can read its experts from the SSD. On by default for Qwen 4.

### App and agent
- **Dashboard** (preview): a month of your money from the statements, bills, receipts, pay slips
  and mail you add: folders of PDF, text and Markdown files, `.eml` and `.mbox` mail exports, and
  Notion through **Connect an app**. Spending by category, income, subscriptions, bills due in 30
  days, price changes and renewals, and every figure opens the lines it came from. The model reads
  with no tools, and a number is kept only where Larch finds it on the line the model cited. It
  runs on the loaded model while the app is open. See [Dashboard](docs/dashboard.md).
- Home's **This month** card shows the month's spending, bills due and price changes.
- **Connect an app** installs an app's own MCP server from the MCP registry in one click and
  opens its sign-in, starting with Notion.
- Replies show tables, quotes, nested lists, links and LaTeX math.
- Memory recall finds people by the roles other lines give them: "when is my sister's birthday?"
  finds "Ines was born on 14 March 1991" when another line says "my sister Ines". "Tell me
  everything about my sister" lists her lines, and "how do I contact whoever repaired the boiler?"
  reaches the plumber's number through the line that names him. `memory_links = false` in
  `agent/config.toml` turns it off.
- Memory recall also searches the Dashboard's entries, each with the line it came from, and links a
  payee to the role a fact gives it, so a chat answers "how much does my employer pay me?" from
  the pay slips read (`bench/agent/ledger-recall`).
- Research searches again when a round finds no fact.
- `larch-agent dashboard-bench` scores the Dashboard's reader on an invented paperwork set with an
  answer key (`bench/agent/dashboard`).

### Server
- `larch serve` sizes the context from the memory that is free, and `larch launch` tells Claude Code, Codex and OpenCode the size.
  On NVIDIA and AMD GPUs it still stops at 32,768 tokens unless `--set max_context` asks for more.
- A chat that has to give up its memory is copied to disk and comes back, instead of being computed again.

## 0.1.1 (1 Dec 2026)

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
  `larch supervise` kills and restarts in under 2 s with a 5 GB model in the file cache.

### App and agent (preview)
- Desktop app with chats, documents, tasks, models and tools. A first launch asks what to call you
  and offers a short tour of the app, which Settings › General replays.
- Folio: answers from attached documents with checked page quotes, kept ready across restarts.
- Agent tools for files, memory, web research, git, code in a sandbox and MCP servers.
- Discover recommends models by the GPU's memory, up to a 35B A3B model (Q3_K_M) at 18 GB or more.

### Install
- Installers for Windows, macOS and Linux that check every download against a signed manifest, with
  update, rollback and uninstall.
