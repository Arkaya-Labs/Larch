//! Commands the UI calls and events the core sends, serialized as JSON (camelCase). The UI's
//! `apps/desktop/src/demo.rs` fills the same shapes for `--demo`.
//!
//! Commands: `app_state() -> AppState`, `list_models() -> Vec<ModelEntry>`, `load_model(path)`,
//! `delete_model(path)` (only from a Larch library; unloads it if loaded),
//! `add_library(path) -> Vec<String>`, `remove_library(path) -> Vec<String>` (the files stay),
//! `list_chats() -> Vec<ChatEntry>`, `new_chat(system: Option<String>) -> String` (the chat id),
//! `open_chat(id) -> Vec<Message>`, `delete_chat(id)`, `rename_chat(id, title)`, `send(chat_id, text, params: SendParams)`,
//! `cancel(chat_id)`, `knobs() -> Vec<Knob>`, `knob_set(name, value) -> KnobResult`,
//! `knob_revert(engine, rev) -> KnobResult` (`engine` from the change's `ConfigChange`), `restart_app()` (the shell relaunches the app; the GPU-stopped
//! screen calls it), `agent_send(chat_id, text, repo: Option<String>, intent: Option<Intent>, images:
//! Option<Vec<String>>)` (a
//! turn with larch-agent's tools, ending in `Done` or `Confirm`; `intent` is what the text asks
//! for when the UI knows it, else the model reads it; a change starts code mode with k 1 instead,
//! on the chat's project folder `repo` or the checkout the text names), `agent_confirm(chat_id,
//! yes)` (answers a `Confirm`), `code_start(chat_id, request, repo, test_cmd: Option<String>, k,
//! isolated: Option<bool>)` (larch-agent's code mode on the folder `repo`: in place, any folder,
//! after a checkpoint branch, each write not allowed yet a `CodeAsk`; isolated or with k above 1,
//! k attempts in worktrees of a repository's top; its calls, results and notices as an agent turn's, ending in `Packet`),
//! `code_answer(chat_id, decision: Decision)` (answers a `CodeAsk`; the run goes on),
//! `code_decide(chat_id, yes)` (answers the `Packet`: merges it into the checkout or discards it,
//! or, made in place, keeps it or undoes it; then `Notice` and `Done`; all three only where
//! `AppState.code_mode` is true), `code_allowed(repo) -> Allowed`, `code_allow(repo, allowed:
//! Allowed)` (what code mode may change in the folder without asking), `attachments(chat_id) -> Vec<String>`,
//! `attach(chat_id, path) -> Attached` (a folder or file this chat's agent may read; its next
//! turn reopens it with them; a chat starts with none), `detach(chat_id, path) -> Vec<String>`,
//! `image_add(<raw body: the image's bytes>) -> ImageInfo` (an image for the next message, checked
//! now; `agent_send` names it by `reference`), `chat_image(chat_id, reference) -> <raw bytes>` (a
//! chat image, for its thumbnail),
//! `memory_list() -> Vec<Fact>`,
//! `memory_add(text) -> Receipt` (with `old` when it updated a fact like it), `memory_update(slug,
//! expected, text) -> bool` (the sentence only, a capture's `Said:` kept; refused when the fact
//! is no longer `expected`; false when nothing changed), `memory_forget(slug) -> Gone`,
//! `memory_restore(gone)` (a Forget's Undo), `memory_undo(receipt)` (refused when the fact changed since),
//! `memory_enabled() -> bool`, `memory_set_enabled(on)`, `hf_search(query, sort, limit) -> Vec<HfModel>`,
//! `hf_files(repo) -> Vec<HfFile>`,
//! `hf_inspect(repo, file) -> RemoteModel`, `download_model(repo, file, library: Option<String>) -> String`
//! (into that library, None: the shared Hugging Face cache, else the default library; the download id),
//! `cancel_download(id)`, `list_downloads() -> Vec<Download>`,
//! `mcp_search(query, cursor: Option<String>) -> McpSearch` (the official MCP Registry),
//! `mcp_servers() -> Vec<McpServerStatus>` (secrets masked), `mcp_add(server: McpServer)`,
//! `mcp_remove(id)`, `mcp_set_enabled(id, enabled)`, `mcp_set_trusted(id, trusted)` (workflow steps
//! may call its read tools), `mcp_test(id) -> Vec<McpToolInfo>` (connects
//! if it is not), `mcp_sign_in(id) -> McpSignIn` (a remote server behind OAuth: the page to open;
//! the rest ends in `mcp:status`), `mcp_sign_in_finish(id, url)` (the address the browser ended on,
//! when its return could not reach this computer), `mcp_sign_out(id)`,
//! `dashboard_sources() -> Vec<DashboardSource>`, `dashboard_add_folder(path) ->
//! Vec<DashboardSource>`, `dashboard_add_mail(path) -> Vec<DashboardSource>` (an `.eml` or `.mbox`
//! file), `dashboard_remove_source(id) -> Vec<DashboardSource>` (its entries go at once; refused
//! while a refresh runs), `dashboard_refresh()` (one background job on the loaded model, ending in
//! `dashboard:refresh` `done` or `failed`), `dashboard_cancel()`, `dashboard_summary(month) ->
//! Summary` (larch-agent's ledger), `dashboard_entry_sources(ids) -> Vec<Source>`. Every command
//! returns `Result<_, String>`; the error is shown to the user as it is.
//!
//! Events: `chat:<id>` carries [`ChatEvent`], `engine:sample` [`EngineSample`] (about 4 a second),
//! `engine:config` [`ConfigChange`], `engine:failed` [`Failed`], `engine:health` [`Health`] (on every
//! change), `download:progress` [`DownloadProgress`], `download:done` [`DownloadDone`],
//! `download:failed` [`DownloadFailed`], `code:allowed` [`FolderAllowed`] (on every save of a folder's allowances), `mcp:status`
//! [`McpChanged`] (a server connected, failed or was turned off), `dashboard:refresh`
//! [`DashboardRefresh`] (a refresh's progress, then its end).

use serde::{Deserialize, Serialize};

/// What a message asks for: `"change"`, `"code"`, `"web"` or `"chat"` (`agent_send`).
pub use larch_agent::router::Intent;

/// A folder's allowances, `{"silent":false,"files":["calc.py"],"folders":["tests"]}`, and the
/// answer to a `CodeAsk`: `"once"`, `"file"`, `"folder"`, `"all"` (silent from now on), `"no"`
/// or `"stop"`.
pub use larch_agent::code::allow::{Allowed, Decision};

/// A save the user can undo: `{"slug","text","old","was":{"kind","source"},"created"}`.
pub use larch_agent::memory::{Gone, Receipt};

/// The money page (larch-agent's `ledger`): a month's `LedgerSummary`, each figure with the
/// `LedgerEntryId`s of the entries behind it, each `LedgerEntry` with the `LedgerSource` line it
/// stands on, and sums as `LedgerMoney`. Every name is the ledger's own with `Ledger` in front,
/// as `Entry`, `Source` or `Subscription` alone would say nothing beside the window's other types.
pub use larch_agent::ledger::{
    Bill as LedgerBill, Cadence as LedgerCadence, Category as LedgerCategory,
    Coverage as LedgerCoverage, Currency as LedgerCurrency, Dropped as LedgerDropped,
    Entry as LedgerEntry, EntryId as LedgerEntryId, Kind as LedgerKind, Money as LedgerMoney,
    Origin as LedgerOrigin, PriceChange as LedgerPriceChange, Renewal as LedgerRenewal,
    Source as LedgerSource, Subscription as LedgerSubscription, Summary as LedgerSummary,
    Total as LedgerTotal, Unread as LedgerUnread,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Health {
    /// No model loaded yet.
    Empty,
    Loading,
    Ready,
    /// A GPU fault (architecture 9.11): every command fails until the app restarts.
    Failed,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppState {
    pub health: Health,
    /// Path of the loaded GGUF.
    pub model: Option<String>,
    pub device: String,
    pub data_dir: String,
    /// The GPU's memory, read once when the app first asks, before a model takes any. `None` on the
    /// CPU reference or when the device cannot be read (never estimated).
    pub gpu_total_bytes: Option<u64>,
    /// What other programs left free then: the room a model has on this machine.
    pub gpu_free_bytes: Option<u64>,
    /// Where the agent's file tools start (the home folder): a relative path in a tool call is in it.
    pub agent_folder: Option<String>,
    /// Larch's model libraries: `<data>/models` first, then the folders the user added.
    pub libraries: Vec<String>,
    /// The shared Hugging Face cache, where `download_model` with no library downloads to; None
    /// when there is no home folder to find it in, and downloads go to the first library.
    #[serde(default)]
    pub hf_cache: Option<String>,
    /// "Keep documents ready after restart" (config.toml `docs_keep_ready`, on by default).
    pub docs_keep_ready: bool,
    /// "Let tasks use the web" (on by default): task steps may call web_search and fetch_page.
    pub tasks_web: bool,
    /// Code mode is on (`code_start`): settings.json says `"code_mode": true` (default off) and
    /// this OS has the sandbox the tests run in.
    pub code_mode: bool,
    /// The loaded model reads images: a vision projector (`mmproj*.gguf`) beside it loaded too.
    pub vision: bool,
    /// The message to show when the loaded model or its projector prevents image uploads.
    #[serde(default)]
    pub vision_error: Option<String>,
    /// The context window settings.json asks every load for (`set_max_context`); `None` grows
    /// it to what memory holds.
    #[serde(default)]
    pub max_context: Option<u32>,
    /// `max_context` changed since the app started: it applies from the next start.
    #[serde(default)]
    pub max_context_pending: bool,
    /// Times the loaded engine restarted after a fault; 0 with no model.
    #[serde(default)]
    pub engine_restarts: u32,
    /// The loaded engine's last fault (`Panic`, `DeviceLost`, …), `None` while it has had none.
    #[serde(default)]
    pub last_fault: Option<String>,
    /// The Hugging Face Hub the model search and downloads use.
    #[serde(default)]
    pub hf_endpoint: String,
    /// `LARCH_HF_ENDPOINT` set the Hub, so the saved one is not used.
    #[serde(default)]
    pub hf_endpoint_env: bool,
    /// The end of the saved Hugging Face token, to tell it apart (`hf_…abcd`); never the token.
    #[serde(default)]
    pub hf_token: Option<String>,
    /// The Hub the saved token was saved for: it is sent to that Hub alone, while it is in use.
    #[serde(default)]
    pub hf_token_hub: Option<String>,
    /// `HF_TOKEN` is set, and is sent instead of a saved token.
    #[serde(default)]
    pub hf_token_env: bool,
    /// The web search provider a key is saved for (`SEARCH_PROVIDERS`, the first with one in
    /// config.toml); never the key.
    #[serde(default)]
    pub search_key: Option<String>,
    /// Adaptive mode: whether it is on, and the plan the engine runs.
    #[serde(default)]
    pub adaptive: AdaptiveState,
}

/// Adaptive mode as the UI shows it (`adaptive:state`, and in [`AppState`]): on by default on a Mac's GPU;
/// on, Larch sizes itself to the memory the other apps do not need.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdaptiveState {
    /// It is on: the user's choice (settings.json `"adaptive"`), else the default.
    pub on: bool,
    /// The plan the loaded engine runs: `"front"`, `"behind"`, or None (off, or no model).
    pub plan: Option<String>,
    /// The plan the load or the last switch asked for: `plan` differs where the model did not fit
    /// it, and it then runs without giving memory back.
    #[serde(default)]
    pub asked: Option<String>,
    /// The bytes the plan lets the engine hold.
    #[serde(default)]
    pub budget_bytes: Option<u64>,
    /// The share of a mixture-of-experts model's experts kept in memory, the rest on the disk.
    #[serde(default)]
    pub store_share: Option<f64>,
    /// The engine holds more than the other apps leave, for the model's smallest load needs it.
    #[serde(default)]
    pub least: bool,
    /// How long the last switch took, in ms.
    #[serde(default)]
    pub switch_ms: Option<u64>,
    /// A switch is reloading the engine; messages sent now wait for it.
    pub switching: bool,
    /// What keeps Larch from taking more memory: `"battery"`, `"call"` or None. `"disk"`: the model runs
    /// without the mode, for its disk is too slow to read parts of it from as it answers.
    #[serde(default)]
    pub limit: Option<String>,
    /// The apps the user listed for calls (settings.json `"adaptive_call_apps"`): while one is open,
    /// Larch takes no more memory.
    #[serde(default)]
    pub call_apps: Vec<String>,
}

impl AdaptiveState {
    /// What adaptive mode is doing and why, in a line for the user.
    pub fn line(&self) -> &'static str {
        match (self.on, self.asked.as_deref(), self.plan.as_deref()) {
            (false, ..) => "Off. Larch keeps its memory while you use other apps.",
            _ if self.switching => "Changing size. A reply under way pauses for a few seconds.",
            _ if self.limit.as_deref() == Some("disk") => {
                "On, but not for this model: its disk is too slow to run it with less memory."
            }
            (_, None, _) => "On. It starts when a model loads.",
            _ if self.least => "This model is too big to leave memory to your other apps.",
            (_, Some(_), Some("behind")) if self.store_share.is_some_and(|s| s < 0.7) => match self
                .limit
            {
                Some(_) => "On. Slower now: Larch takes no more memory on battery or in a call.",
                None => "On. Slower now, because your other apps need the memory.",
            },
            (_, Some(_), Some("behind")) => {
                "On. Larch uses the memory your other apps do not need."
            }
            _ => "This model is too big to leave memory to your other apps.",
        }
    }
}

/// What the data folder and the model libraries take on disk, in bytes, by kind.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskUse {
    /// Every file in Larch's model libraries (the Hugging Face cache, shared with other apps, is
    /// not counted).
    pub models: u64,
    /// The faster copies made for this GPU (`<data>/faster`).
    pub faster: u64,
    /// Documents kept ready after a restart (`<data>/doc-cache`), which a chat reads again.
    pub doc_cache: u64,
    /// Web pages the assistant fetched (`<data>/agent/web`), kept so a cited source can be checked.
    pub web: u64,
    /// The assistant's log and traces, and the connectors' logs.
    pub logs: u64,
    /// Chats and memory.
    pub chats: u64,
    /// The rest of the data folder.
    pub other: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelEntry {
    pub path: String,
    pub name: String,
    pub arch: String,
    pub quant: String,
    pub size_bytes: u64,
    /// The architecture is one larch runs (architecture 8).
    pub supported: bool,
    pub fit: Fit,
    /// The app whose folder holds it: `Larch` for its libraries, else `LM Studio`, `Ollama`,
    /// `Hugging Face`, `llama.cpp`, `Jan` or `GPT4All`. Those files are read in place.
    pub source: String,
    /// The folder it was found under: a Larch library, or the other app's model folder.
    pub library: String,
    /// A vision projector (`mmproj*.gguf`) is beside it, so it loads with it and reads images;
    /// false once that projector failed to load with it.
    #[serde(default)]
    pub vision: bool,
    /// "Faster on this computer": offered for this model here, and its copy once made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub faster: Option<Faster>,
}

/// A model's faster copy on this computer (`build_faster`, `use_faster`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Faster {
    /// The copy's path once it is made.
    pub copy: Option<String>,
    /// It is being made now.
    pub building: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    tag = "kind"
)]
pub enum Fit {
    /// The engine's plan of the load, for the context the app loads with.
    Fits {
        /// The least GPU memory it takes: one chat's.
        need_bytes: u64,
        kv_bytes: u64,
        /// The tokens `kv_bytes` hold, every chat's together.
        kv_tokens: u64,
        /// Whole chats of that context at once.
        max_seqs: u32,
        /// Layers whose experts the CPU runs.
        cpu_layers: u32,
        /// Bytes of experts read from the SSD as they are used.
        ssd_bytes: u64,
    },
    TooBig {
        need_bytes: u64,
        have_bytes: u64,
        short: Short,
    },
    /// Not checked: unsupported, a model or device the engine cannot plan for, or one it could not
    /// read.
    #[default]
    Unknown,
}

/// What a model that does not fit is short of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Short {
    /// The GPU's memory.
    Gpu,
    /// GPU memory that other programs hold now: it would fit without them.
    GpuNow,
    /// The computer's own memory, which holds the experts the CPU runs.
    Memory,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatEntry {
    pub id: String,
    /// The model's name for the chat (`ChatEvent::Title`), or else its first user message,
    /// shortened.
    pub title: String,
    /// Unix milliseconds.
    pub updated_at: u64,
    pub turns: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Role {
    System,
    User,
    Assistant,
    /// A tool's result; the UI does not show these.
    Tool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// The reply was stopped before it finished.
    pub truncated: bool,
    /// A user message's images, by reference (`chat_image` reads one); none is omitted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    /// A tool message's tool: the name of the call it answers, as the chat recorded it. None for
    /// any other message, and for a result whose call the chat did not keep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    /// That call's arguments, with `tool`: a saved chat's step then reads as the live one did
    /// ("Read notes.md"), not as its result alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_args: Option<serde_json::Value>,
}

/// An image `image_add` took for the next message: its reference (the sha256 of its bytes, what
/// `agent_send` names it by), its size after EXIF rotation, and the prompt rows it takes on the
/// loaded model (None when the model reads no images).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageInfo {
    pub reference: String,
    pub width: u32,
    pub height: u32,
    pub tokens: Option<u32>,
    /// Earlier unsent images this one pushed out of the bytes kept for messages not sent yet: their
    /// chips go, and a send naming them is refused.
    #[serde(default)]
    pub evicted: Vec<String>,
}

/// Unset fields follow the engine's knob defaults.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SendParams {
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    tag = "kind"
)]
pub enum ChatEvent {
    Delta {
        text: String,
    },
    /// The turn ended and was saved. `cancelled`: stopped, its text so far kept as truncated; its
    /// stats may be zero.
    Done {
        /// `eos`, `length`, `stopSeq` or `cancelled`.
        finish: String,
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32,
        ttft_ms: f64,
        tok_s: f64,
        /// Oldest exchanges dropped to fit the context limit.
        dropped_exchanges: u32,
    },
    /// The turn did not happen, or stopped on a fault; the user message is removed, but for one that
    /// waited for a summary of the chat.
    Error {
        message: String,
    },
    /// An agent turn called a tool.
    ToolCall {
        name: String,
        args: serde_json::Value,
    },
    /// What the call returned, in one line.
    ToolResult {
        name: String,
        summary: String,
    },
    /// The agent turn stopped at a write; `agent_confirm` answers it and the turn goes on.
    Confirm {
        name: String,
        args: serde_json::Value,
    },
    /// A code run made in place waits on a write its folder does not allow yet: `code_answer`
    /// answers it, and the run goes on. `path` is the file, relative to the folder, and `folder`
    /// the one a `"folder"` answer allows; both None for a command, which may write any file.
    CodeAsk {
        name: String,
        args: serde_json::Value,
        path: Option<String>,
        folder: Option<String>,
    },
    /// Something the user should know: no tools for this model, a failure, a compaction.
    Notice {
        text: String,
    },
    /// The chat's name in the chat list, which the model gives after the chat's first finished
    /// answer (after its `Done`). `{"kind":"title","title":"Two-Player Connect-4 Game"}`
    Title {
        title: String,
    },
    /// Why the chat could not be named, after its answer's `Done` and outside any reply; the
    /// next finished answer tries again. `{"kind":"titleFailed","message":"…"}`
    TitleFailed {
        message: String,
    },
    /// The chat saved a fact without asking: a `remember` the user asked for, or a background
    /// capture after a turn (which can come after `Done`). `memory_undo(receipt)` undoes it.
    /// `{"kind":"memorySaved","receipt":{"slug":"…","text":"…","old":null,"was":null,"created":"…"}}`
    MemorySaved {
        receipt: Receipt,
    },
    /// A code run's end: the attempt the tests picked, which `code_decide` merges or discards.
    /// `{"kind":"packet","title":"Fix add","body":"add adds now","diff":"diff --git …",
    /// "testsBefore":{"passed":0,"failed":1,"failing":["test_add"]},"testsAfter":{"passed":1,
    /// "failed":0,"failing":[]},"scope":[{"path":"calc.py","inside":true}],"outside":0,
    /// "stop":"the model said it is done and the tests agree","steps":4,"parsed":4}`
    Packet {
        /// The commit's subject: the request's first line.
        title: String,
        /// The model's words when it said it was done.
        body: String,
        /// The change against the checkout's HEAD when the run began.
        diff: String,
        /// The tests on the checkout's HEAD; null when the folder has none.
        tests_before: Option<Tests>,
        /// The tests on the change; null when the folder has none.
        tests_after: Option<Tests>,
        /// Every changed path, in git's order.
        scope: Vec<ScopeEntry>,
        /// The changed paths outside the allowed ones.
        outside: u32,
        /// Why the attempt stopped: done with the tests agreeing, or the budget that ran out.
        stop: Option<String>,
        /// The model's replies, over every attempt.
        steps: u32,
        /// The replies that parsed.
        parsed: u32,
        /// Made in place: the branch that keeps the folder as it was, and `code_decide` keeps or
        /// undoes the change; None for a worktree's packet, which it merges or discards.
        checkpoint: Option<String>,
    },
    /// A piece of the model's reasoning for a step of the reply, as it comes, before that step's
    /// words and apart from them. `{"kind":"thinking","text":"…"}`
    Thinking {
        text: String,
    },
    /// What a running tool is doing ("Reading 3 of 4 pages"): one line, which the next one or
    /// the answer replaces.
    Progress {
        text: String,
    },
    /// The chat's pinned documents as they stand (the chip), or a follow-up's speed; the next one
    /// replaces it. `text` is the chip's words ("Reading p. 40 of 120").
    /// `{"kind":"documents","state":{"kind":"ready"},"text":"Ready"}`
    Documents {
        state: DocState,
        text: String,
    },
    /// The helpers a running tool started (a research report's section writers, the papers it
    /// reads), each as it stands now; the next one replaces it.
    /// `{"kind":"helpers","helpers":[{"task":"Writing Methods","state":"working"}]}`
    Helpers {
        helpers: Vec<ChatHelper>,
    },
}

/// `larch_agent::folio::Documents` on the wire, which has no serde of its own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    tag = "kind"
)]
pub enum DocState {
    /// The engine reloads to make room for the documents, about `secs` seconds (0: not known yet).
    MakingRoom { secs: u32 },
    /// The engine has read `done` of `total` tokens of the documents' `pages` (0 without pages).
    Reading { done: u32, total: u32, pages: u32 },
    /// Read, and kept: a question costs only its own tokens.
    Ready,
    /// Read and kept, with `hostLayers` layers of the model in host memory to make room: other
    /// chats are slower while it is.
    FitsSlower { host_layers: u32 },
    /// Too big to read whole: the pages that would fit on this computer.
    FitsUpTo { pages: u32 },
    /// A question was answered: its time to first token and the prompt tokens not read again.
    Answered { ttft_ms: f64, cached_tokens: u32 },
    /// The app let the pin go (the chat sat idle, or another chat needed the room): nothing is
    /// ready, and the next question loads the documents again. The app's own state, which the
    /// agent never reports.
    Released,
    /// The documents just attached are being read, before any question (`App::attach`): `text`
    /// says which pages ("Reading scanned pages: 3 of 12"). The app's own state.
    Preparing,
    /// They were read: the first question opens them from the caches. The app's own state.
    Prepared,
}

impl From<larch_agent::folio::Documents> for ChatEvent {
    fn from(d: larch_agent::folio::Documents) -> ChatEvent {
        use larch_agent::folio::Documents as D;
        let state = match d {
            D::Reading { done, total, pages } => DocState::Reading { done, total, pages },
            D::MakingRoom { secs } => DocState::MakingRoom { secs },
            D::Ready => DocState::Ready,
            D::FitsSlower { host_layers } => DocState::FitsSlower { host_layers },
            D::FitsUpTo { pages } => DocState::FitsUpTo { pages },
            D::Answered {
                ttft_ms,
                cached_tokens,
            } => DocState::Answered {
                ttft_ms,
                cached_tokens,
            },
        };
        ChatEvent::Documents {
            state,
            text: d.to_string(),
        }
    }
}

/// One helper of a running tool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatHelper {
    /// What it works on, in a few words.
    pub task: String,
    /// `queued` (waiting for a seat), `working`, `done` or `failed`.
    pub state: String,
}

/// A folder's allowances as just saved, by `code_allow` or by a `CodeAsk` answered for a file, a
/// folder or everything: `{"folder":"/home/me/toy","allowed":{"silent":true,"files":[],
/// "folders":[]}}`. `folder` is the real path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FolderAllowed {
    pub folder: String,
    pub allowed: Allowed,
}

/// One run of a code task's tests.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tests {
    /// Tests that passed.
    pub passed: u32,
    /// Tests that failed.
    pub failed: u32,
    /// The failing tests' names, when the output names them.
    pub failing: Vec<String>,
}

/// A path a code run changed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScopeEntry {
    /// Relative to the checkout.
    pub path: String,
    /// Inside the paths the change may touch.
    pub inside: bool,
}

/// What `attach` returns: the chat's attachments now, and the grey line that says it took
/// ("Attached ~/papers-ml (12 files)").
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Attached {
    pub attached: Vec<String>,
    pub line: String,
}

/// A remembered fact, from larch-agent's memory (`<data>/agent/memory`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Fact {
    pub slug: String,
    pub text: String,
    /// Where it came from: a chat and turn, or the desktop app.
    pub source: String,
    /// Unix milliseconds of the fact file's last write.
    pub updated_at: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineSample {
    pub tok_s: f64,
    /// Sequences running now ("voices").
    pub running: u32,
    pub waiting: u32,
    /// Mean queue wait over the last sample window.
    pub queue_wait_ms: f64,
    pub weights_bytes: u64,
    pub kv_used_bytes: u64,
    pub kv_total_bytes: u64,
    /// Measured device memory; `None` where it is not measured (never estimated).
    pub gpu_used_bytes: Option<u64>,
    pub gpu_total_bytes: Option<u64>,
    /// Set while the driver holds the GPU's power limit below the highest seen since load (a thin
    /// laptop's firmware budget), so decode runs slower; `None` otherwise and where not measured.
    pub power_cap: Option<PowerCap>,
}

/// A power limit below the GPU's full one: the SM clock, and so decode speed, drops with it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PowerCap {
    /// The enforced limit now, watts.
    pub limit_w: f32,
    /// The highest enforced limit seen since load, watts.
    pub full_w: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Knob {
    /// The registry id, which gait's records name a knob by.
    pub id: u16,
    pub name: String,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub default: f64,
    /// `live`, `requestScoped`, `modelReload` or `processRestart`.
    pub activation: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    tag = "kind"
)]
pub enum KnobResult {
    Applied {
        rev: u64,
    },
    Rejected {
        reason: String,
    },
    /// Queued, not yet confirmed; its `engine:config` event follows when it lands.
    Pending {
        reason: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConfigChange {
    /// Which load of a model made it: revisions number afresh on each engine.
    pub engine: u64,
    pub rev: u64,
    pub knob: String,
    pub old: f64,
    pub new: f64,
    /// `human`, `gait`, `guardrail`, `inverse` …, as the ring records it.
    pub cause: String,
    /// Unix milliseconds.
    pub at: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Failed {
    pub message: String,
}

/// A Hugging Face model repo with GGUF files, as `hf_search` finds it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfModel {
    /// `owner/name`.
    pub repo: String,
    pub downloads: u64,
    /// The Hub's tags: architecture hints, licence, languages. Hints only: the header decides.
    pub tags: Vec<String>,
    /// What the Hub read from the repo's main GGUF, so filters work before a header is read here:
    /// its architecture ("" when the Hub has none), parameters and training context.
    #[serde(default)]
    pub arch: String,
    #[serde(default)]
    pub params: Option<u64>,
    #[serde(default)]
    pub context_length: Option<u64>,
    /// larch runs `arch`; the header read decides for the file.
    #[serde(default)]
    pub arch_runs: bool,
}

/// One downloadable GGUF in a Hugging Face repo. Split GGUFs (`name-00001-of-00003.gguf`) are one entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HfFile {
    /// Path in the repo of the file (the first part for a split set).
    pub file: String,
    /// Every part, in order; one element for a single file.
    pub parts: Vec<String>,
    /// Exact total bytes from the Hub (sum of parts, and of the projector when there is one).
    pub size_bytes: u64,
    /// Quant type parsed from the file name (e.g. "Q4_K_M", "Q8_0", "F16", "IQ4_XS", "BF16"), or "" if none.
    pub quant: String,
    /// Already in <data>/models (all parts present with the exact size, and the projector).
    pub downloaded: bool,
    /// The repo's vision projector for this model (its path in the repo), downloaded with it and
    /// counted in `size_bytes`; None for a text-only repo.
    #[serde(default)]
    pub mmproj: Option<String>,
}

/// What a remote GGUF holds, read from its header with HTTP range requests (no full download).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoteModel {
    pub arch: String,
    /// larch runs this architecture (ModelConfig::from_gguf succeeds).
    pub supported: bool,
    /// The type holding the most tensor bytes, as list_models reports it.
    pub quant: String,
    /// Sum of tensor bytes (what the weights take on the device).
    pub weights_bytes: u64,
    /// Parameter count (sum of tensor element counts).
    pub params: u64,
    /// KV cache bytes per token of context at f16 (2 * n_layer * n_head_kv * head_dim * 2), when the header has the fields.
    pub kv_bytes_per_token: Option<u64>,
    /// The model's trained context (`<arch>.context_length`).
    pub context_length: Option<u64>,
    /// Bytes of the routed experts (`*_exps` tensors), which the engine keeps in host memory
    /// when the model does not fit whole; 0 for a model whose experts it cannot (Inkling 2).
    #[serde(default)]
    pub expert_bytes: u64,
    /// The tensor types the engine cannot load, by GGML name ("BF16", "IQ3_S"); empty when it
    /// loads them all.
    #[serde(default)]
    pub unloadable: Vec<String>,
    /// Whether it fits here, as `ModelEntry::fit` says once it is downloaded.
    #[serde(default)]
    pub fit: Fit,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Download {
    pub id: String,
    pub repo: String,
    pub file: String,
    pub received_bytes: u64,
    pub total_bytes: u64,
    /// `running`, `done`, `failed` or `cancelled`.
    pub state: String,
}

/// `download:progress`, about 4 a second per running download.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub id: String,
    pub repo: String,
    pub file: String,
    pub received_bytes: u64,
    pub total_bytes: u64,
    pub bytes_per_sec: f64,
}

/// `download:done`: the model is in the Hugging Face cache or a library; list_models shows it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadDone {
    pub id: String,
    pub repo: String,
    pub file: String,
    pub path: String,
    /// Why a download meant for the shared Hugging Face cache went to Larch's own library.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// `faster:progress`, about 4 a second while a faster copy is made.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FasterProgress {
    /// The original model's path.
    pub path: String,
    /// How far it got, 0 to 1.
    pub fraction: f64,
    /// Seconds since it started.
    pub seconds: f64,
}

/// `faster:done`: the copy is made and passed its check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FasterDone {
    pub path: String,
    pub copy: String,
}

/// `faster:failed`: nothing was kept; `cancelled` true when cancel_faster stopped it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FasterFailed {
    pub path: String,
    pub message: String,
    pub cancelled: bool,
}

/// `download:failed`: `cancelled` true when cancel_download stopped it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadFailed {
    pub id: String,
    pub repo: String,
    pub file: String,
    pub message: String,
    pub cancelled: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line says what the engine runs, and that a model too big for the plan asked for gives
    /// no memory back.
    #[test]
    fn the_adaptive_line_says_what_runs() {
        let line = |on, asked: Option<&str>, plan: Option<&str>, switching| {
            let (asked, plan) = (asked.map(Into::into), plan.map(Into::into));
            AdaptiveState {
                on,
                asked,
                plan,
                switching,
                ..Default::default()
            }
            .line()
        };
        let (front, behind) = (Some("front"), Some("behind"));
        assert!(line(false, None, None, false).starts_with("Off"));
        assert!(line(true, None, None, false).contains("when a model loads"));
        assert!(line(true, front, front, true).starts_with("Changing size"));
        assert!(line(true, behind, behind, false).contains("your other apps do not need"));
        for plan in [front, None] {
            assert!(line(true, behind, plan, false).contains("too big"));
        }
        let disk = AdaptiveState {
            on: true,
            limit: Some("disk".into()),
            ..Default::default()
        };
        assert!(disk.line().contains("disk is too slow"));
        let least = AdaptiveState {
            on: true,
            asked: behind.map(Into::into),
            plan: behind.map(Into::into),
            least: true,
            ..Default::default()
        };
        assert!(least.line().contains("too big"));
        for (share, slower) in [(0.5, true), (0.8, false)] {
            let state = AdaptiveState {
                on: true,
                asked: behind.map(Into::into),
                plan: behind.map(Into::into),
                store_share: Some(share),
                ..Default::default()
            };
            assert_eq!(state.line().contains("Slower now"), slower);
            let limited = AdaptiveState {
                limit: Some("battery".into()),
                ..state
            };
            assert_eq!(limited.line().contains("on battery"), slower);
        }
    }

    /// The JSON the UI's mock.js mirrors.
    #[test]
    fn wire_shapes() {
        let e = ChatEvent::Delta { text: "hi".into() };
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"kind":"delta","text":"hi"}"#
        );
        let e = ChatEvent::Progress {
            text: "Reading 1 of 4 pages".into(),
        };
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"kind":"progress","text":"Reading 1 of 4 pages"}"#
        );
        use larch_agent::folio::Documents as D;
        let e = ChatEvent::from(D::reading(1, 3, 120));
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"kind":"documents","state":{"kind":"reading","done":1,"total":3,"pages":120},"text":"Reading p. 40 of 120"}"#
        );
        assert_eq!(
            serde_json::to_string(&ChatEvent::from(D::ready(2))).unwrap(),
            r#"{"kind":"documents","state":{"kind":"fitsSlower","hostLayers":2},"text":"Ready; other chats may be slower"}"#
        );
        let e = ChatEvent::from(D::Answered {
            ttft_ms: 1200.,
            cached_tokens: 9,
        });
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"kind":"documents","state":{"kind":"answered","ttftMs":1200.0,"cachedTokens":9},"text":"First word in 1.2 s"}"#
        );
        let e = ChatEvent::Documents {
            state: DocState::Released,
            text: "Released".into(),
        };
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"kind":"documents","state":{"kind":"released"},"text":"Released"}"#
        );
        let e = ChatEvent::Thinking {
            text: "Pin 19 is LFXOUT.".into(),
        };
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"kind":"thinking","text":"Pin 19 is LFXOUT."}"#
        );
        let e = ChatEvent::Helpers {
            helpers: vec![ChatHelper {
                task: "Writing Methods".into(),
                state: "working".into(),
            }],
        };
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"kind":"helpers","helpers":[{"task":"Writing Methods","state":"working"}]}"#
        );
        let e = ChatEvent::Title {
            title: "Two-Player Connect-4 Game".into(),
        };
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"kind":"title","title":"Two-Player Connect-4 Game"}"#
        );
        let e = ChatEvent::TitleFailed {
            message: "could not name this chat".into(),
        };
        assert_eq!(
            serde_json::to_string(&e).unwrap(),
            r#"{"kind":"titleFailed","message":"could not name this chat"}"#
        );
        let f = Fit::TooBig {
            need_bytes: 2,
            have_bytes: 1,
            short: Short::GpuNow,
        };
        assert_eq!(
            serde_json::to_string(&f).unwrap(),
            r#"{"kind":"tooBig","needBytes":2,"haveBytes":1,"short":"gpuNow"}"#
        );
        assert_eq!(serde_json::to_string(&Health::Ready).unwrap(), r#""ready""#);
        let tests = |failing: Vec<String>| Tests {
            passed: 1 - failing.len() as u32,
            failed: failing.len() as u32,
            failing,
        };
        let p = ChatEvent::Packet {
            title: "Fix add".into(),
            body: "add adds now".into(),
            diff: "diff --git …".into(),
            tests_before: Some(tests(vec!["test_add".into()])),
            tests_after: Some(tests(vec![])),
            scope: vec![ScopeEntry {
                path: "calc.py".into(),
                inside: true,
            }],
            outside: 0,
            stop: Some("the model said it is done and the tests agree".into()),
            steps: 4,
            parsed: 4,
            checkpoint: Some("larch/checkpoint-fix-add-1".into()),
        };
        assert_eq!(
            serde_json::to_string(&p).unwrap(),
            r#"{"kind":"packet","title":"Fix add","body":"add adds now","diff":"diff --git …","testsBefore":{"passed":0,"failed":1,"failing":["test_add"]},"testsAfter":{"passed":1,"failed":0,"failing":[]},"scope":[{"path":"calc.py","inside":true}],"outside":0,"stop":"the model said it is done and the tests agree","steps":4,"parsed":4,"checkpoint":"larch/checkpoint-fix-add-1"}"#
        );
        let ask = ChatEvent::CodeAsk {
            name: "edit".into(),
            args: serde_json::json!({"path": "C:/p/src/a.py"}),
            path: Some("src/a.py".into()),
            folder: Some("src".into()),
        };
        assert_eq!(
            serde_json::to_string(&ask).unwrap(),
            r#"{"kind":"codeAsk","name":"edit","args":{"path":"C:/p/src/a.py"},"path":"src/a.py","folder":"src"}"#
        );
        let answer: Decision = serde_json::from_str(r#""all""#).unwrap();
        assert_eq!(answer, Decision::All);
        let f = DownloadFailed {
            id: "1".into(),
            repo: "org/model".into(),
            file: "model.gguf".into(),
            message: "no".into(),
            cancelled: true,
        };
        assert_eq!(
            serde_json::to_string(&f).unwrap(),
            r#"{"id":"1","repo":"org/model","file":"model.gguf","message":"no","cancelled":true}"#
        );
        let p = DownloadProgress {
            id: "1".into(),
            repo: "r".into(),
            file: "f".into(),
            received_bytes: 1,
            total_bytes: 2,
            bytes_per_sec: 0.5,
        };
        assert_eq!(
            serde_json::to_string(&p).unwrap(),
            r#"{"id":"1","repo":"r","file":"f","receivedBytes":1,"totalBytes":2,"bytesPerSec":0.5}"#
        );
    }
}

/// How an MCP server is reached, and the name a chat gives its tools (`<server>__<tool>`): the UI
/// builds servers and previews names with these.
pub use larch_agent::mcp::client::{Transport as McpTransport, tool_name as mcp_tool_name};

/// An installed MCP server, as `<data>/mcp.json` keeps it (`mcp_add`). Its tools join every new
/// chat while it is `enabled`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServer {
    /// Short and unique: letters, digits and `-`; the tools' names start with it.
    pub id: String,
    pub name: String,
    /// The registry name it was installed from, or `custom`.
    pub source: String,
    pub transport: larch_agent::mcp::client::Transport,
    pub enabled: bool,
    /// The user trusts its read-only labels: unattended workflow steps may call its read tools.
    /// Off until the user turns it on, since a server labels its own tools.
    #[serde(default)]
    pub trusted: bool,
    /// This install's own identity, never reused: a workflow's grant names it with the id, so a
    /// server installed later under a removed one's id never inherits that one's grants. Set by
    /// `mcp_add`; whatever the caller passes is replaced.
    #[serde(default)]
    pub install: String,
}

/// One tool of a server, as `mcp_test` and `mcp_servers` list it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpToolInfo {
    /// The server's own name for it (the chat sees `<server id>__<name>`).
    pub name: String,
    pub description: String,
    /// It says it only reads; any other tool asks before it runs.
    pub read_only: bool,
    /// Why no chat takes it (`larch_agent::left_out`): chats open without it.
    #[serde(default)]
    pub left_out: Option<String>,
}

/// A server and its connection, with every env and header value masked.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServerStatus {
    pub id: String,
    pub name: String,
    pub source: String,
    pub transport: larch_agent::mcp::client::Transport,
    pub enabled: bool,
    /// Workflow steps may call its read tools (`McpServer::trusted`).
    pub trusted: bool,
    /// `"off"`, `"connecting"`, `"connected"`, `"needs-sign-in"` or `"error"`.
    pub status: String,
    pub tools: Vec<McpToolInfo>,
    pub error: Option<String>,
    /// A remote server signed in to with OAuth (`mcp_sign_in`).
    pub signed_in: bool,
    /// A remote server without the user's own Authorization header: it can sign in.
    pub can_sign_in: bool,
    /// A sign-in waits for the browser's return or a pasted address (`mcp_sign_in`); once it
    /// fails or ends, the card's sign-in panel closes and Sign in shows again.
    #[serde(default)]
    pub signing: bool,
}

/// A sign-in to start in the browser: the page, and its host (shown before it opens).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpSignIn {
    pub url: String,
    pub host: String,
}

/// A page of the MCP Registry's `/v0/servers`: each entry as the registry sends it
/// (`{server, _meta}`), latest versions only.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpSearch {
    pub servers: Vec<serde_json::Value>,
    pub next_cursor: Option<String>,
}

/// `mcp:status`: which server changed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpChanged {
    pub id: String,
}

/// A folder, mail file or connected app the dashboard reads (`dashboard_sources`):
/// `{"id":"3f9a…","kind":"folder","path":"/home/a/Statements"}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DashboardSource {
    /// The first 16 hex digits of the SHA-256 of its kind and path: the same path added again is
    /// the same source.
    pub id: String,
    /// What it is.
    pub kind: DashboardSourceKind,
    /// A folder's or mail file's real path, as it was added; a connected app's MCP server id.
    pub path: String,
    /// A connected app's calls; none for a folder or mail file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connection: Option<DashboardConnection>,
}

/// What a dashboard source is: `"folder"` (its `.pdf`, `.md` and `.txt` files, as ask-docs reads
/// a folder), `"mail"` (an `.eml` or `.mbox` file) or `"connection"` (a connected app's items,
/// read through its MCP server's read tools).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DashboardSourceKind {
    /// A folder.
    Folder,
    /// A mail file.
    Mail,
    /// A connected app.
    Connection,
}

/// The read calls a connected-app source makes at each refresh: the list call, then the read call
/// once per item it lists. Both are tools the server labels read-only.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DashboardConnection {
    /// The server's install (`McpServer::install`): a server installed again under the same id is
    /// another, and is not called until it is added again.
    pub install: String,
    /// The tool that lists items, as the server names it.
    pub list: String,
    /// Its arguments, all that is sent with it.
    pub list_args: serde_json::Value,
    /// Where in `list_args` (a JSON pointer) each refresh puts the date `since_days` before today,
    /// so the list covers that window as of the refresh; none for a list with no date.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since: Option<String>,
    /// The window's length in days.
    #[serde(default)]
    pub since_days: u32,
    /// The tool that reads one item, as the server names it.
    pub read: String,
    /// Its one argument, which names the item: the item's id, as the list gave it.
    pub read_arg: String,
    /// Words one of which an item's title must hold to be read ("receipt", "bill"), whole words,
    /// case aside. None takes the words the dashboard keeps for the app, so a connection saved
    /// without them never reads every item listed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub titled: Vec<String>,
}

/// How far a dashboard refresh got, counted from its start.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DashboardProgress {
    /// Sources gone through, of `sources_total`.
    pub sources_done: usize,
    /// Sources the refresh goes through: those added when it started.
    pub sources_total: usize,
    /// Documents read and stored, new or changed since they were last read.
    pub documents_read: usize,
    /// Documents that could not be read (a scan, a chunk the model gave no list for), stored
    /// with why; the next refresh reads them again.
    pub documents_failed: usize,
    /// Documents unchanged since they were last read, which no model read again.
    pub documents_unchanged: usize,
    /// Entries kept from the documents read.
    pub kept: usize,
    /// Entries the model reported and Rust did not keep.
    pub dropped: usize,
}

/// A source a refresh could not go through whole: what was stored of it before stays.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DashboardProblem {
    /// The source's id (`DashboardSource::id`).
    pub source: String,
    /// Why, in words the page shows.
    pub reason: String,
}

/// `dashboard:refresh`, tagged by `state`: `{"state":"progress","sourcesDone":1,…}` after each
/// batch of documents and each source, then one `done` or `failed`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    tag = "state"
)]
pub enum DashboardRefresh {
    /// How far it got.
    Progress(DashboardProgress),
    /// It went through every source; `dashboard_summary` shows what it stored.
    Done {
        /// The counts at the end.
        #[serde(flatten)]
        progress: DashboardProgress,
        /// Sources it could not go through whole.
        problems: Vec<DashboardProblem>,
    },
    /// It stopped: what it stored before stays. `cancelled` when `dashboard_cancel` or a model
    /// change stopped it.
    Failed {
        /// Why, in words the page shows.
        message: String,
        /// Stopped on purpose.
        cancelled: bool,
        /// The counts when it stopped.
        #[serde(flatten)]
        progress: DashboardProgress,
    },
}
