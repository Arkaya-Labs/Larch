//! GGUF models over larch-kernels (architecture 8): the [`Model`] trait the engine drives, the
//! [`Transformer`] that implements it on any backend, [`FakeModel`] for engine tests, [`tiny`], a
//! generated test model, [`learn`], the native router-delta trainer, [`oracle`], the comparison with
//! llama.cpp (architecture 15), and [`vision`], image input.

pub mod card;
pub mod chat;
mod config;
mod dflash;
mod experts;
mod fake;
pub mod gguf;
mod inkling;
pub mod inkling_vision;
pub mod learn;
pub mod odds;
pub mod oracle;
mod planes;
pub mod projector;
pub mod q2k;
pub mod qwen_vision;
pub mod tiny;
mod tokcheck;
mod tokenizer;
mod transformer;
pub mod vision;

pub use chat::{ChatTemplate, Message, ToolCall, ToolMessage};
pub use config::{Arch, ModelConfig, MoeCfg, RopeCfg};
pub use dflash::{Ask, DflashDrafter, DraftCache, DraftContext, DraftShape, DraftTree, Proposal};
pub use experts::Histogram;
pub use fake::FakeModel;
pub use inkling::{Inkling, InklingBytes, InklingCfg};
pub use tokcheck::{TokcheckError, tokcheck};
pub use tokenizer::{Detokenizer, INKLING_TAGS, Tokenizer};
pub use transformer::{
    ExpertPlan, MMVQ_MAX_ROWS, MTP_GUESSES, MtpCache, MtpDrafter, PREFILL_STREAM_ROWS, PageStats,
    Placement, QsaPages, RouteCase, StoreStats, Transformer, checks_fold, unaligned_weight_uploads,
};

use larch_kernels::{Backend, Buffer, DType, KError, KvPool, Stream, Tensor};

/// Whether a check step on `backend` computes every row bit-identically to a one-row decode
/// ([`StepBatch::check`]), so a guessing load's output is its output without guesses. Off on Metal,
/// where those row-independent kernels made every step of a guessing load about 24% slower (M5,
/// 27 Nov 2026): a check there takes the decode kernels of its row count, so guessed text can differ
/// from unguessed text where the model's top two tokens nearly tie, as text already differs with
/// how many chats share a step. `LARCH_EXACT_CHECKS=1` keeps the exact kernels on Metal, `0` drops
/// them anywhere.
// ponytail: CUDA keeps exact checks unmeasured (its check steps were exact but slower than plain); time
// it there and drop them the same way if they cost.
pub fn exact_checks(backend: Backend) -> bool {
    larch_kernels::routes()
        .exact_checks
        .unwrap_or(backend != Backend::Metal)
}

/// Whether a check step's rows on `backend` attend at decode's split count
/// ([`StepBatch::attn_splits`]), so a guessing load must hold that count while checks can run:
/// with [`exact_checks`], or with `LARCH_CHECK_SPAN=0`, a measuring switch that keeps decode's
/// splits without them. Otherwise a check's rows attend as spans at splits 0, where a backend may
/// read a span's K and V once for all its rows (Metal's vv_attn_span).
pub fn checks_take_decode_splits(backend: Backend) -> bool {
    exact_checks(backend) || !check_spans_shared()
}

/// `LARCH_CHECK_SPAN` unset or not `0`: checks without [`exact_checks`] attend as spans.
fn check_spans_shared() -> bool {
    static SHARED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SHARED.get_or_init(|| !std::env::var("LARCH_CHECK_SPAN").is_ok_and(|v| v == "0"))
}

/// One step's inputs, built by the executor; every tensor is i32 on the model's device. Rows are the
/// decode rows (one per decoding sequence) followed by the prefill rows (each prefilling sequence's
/// chunk, in sequence order).
pub struct StepBatch<'a> {
    /// `[rows]`
    pub token_ids: Tensor<'a>,
    /// `[rows]` absolute positions; or on a model with rope sections (Qwen 3.5's M-RoPE), `[rows, 4]`
    /// each row's (t, h, w, e): an image row's grid place, a text row's (p, p, p, 0), which ropes as
    /// `[rows]`'s p bit for bit.
    pub positions: Tensor<'a>,
    /// `[rows]` KV slot of each row (block id × block_tokens + offset); -1 skips the write (padding).
    pub slot_ids: Tensor<'a>,
    /// Decode rows, first in every tensor above.
    pub decode_rows: u32,
    /// Prefill rows, after the decode rows.
    pub prefill_rows: u32,
    /// `[decode seqs + prefill seqs, max_blocks]`, in row order.
    pub block_table: Tensor<'a>,
    /// `[decode_rows]` positions each decode row attends to, its own included; 0 = padding.
    pub seq_lens: Tensor<'a>,
    /// `[prefill seqs]` position of each chunk's first row.
    pub prefill_q_start: Tensor<'a>,
    /// `[prefill seqs]` rows in each chunk.
    pub prefill_q_len: Tensor<'a>,
    /// `[n]` rows whose logits are wanted (the last row of each sequence that samples).
    pub logits_rows: Tensor<'a>,
    /// `larch_attn_decode`'s split-K count; 0 lets the backend pick.
    pub attn_splits: u32,
    /// The prefill chunks are check chunks (a decoding sequence's last token plus guesses), each row
    /// attending as a one-row decode at the same `attn_splits`. Where [`exact_checks`] holds, the model
    /// computes every row bit-identically to a one-row decode; elsewhere its projections take the
    /// decode kernels of the step's row count.
    pub check: bool,
    /// `[prefill_rows]` i32, a draft tree's check: each prefill row attends, past its chunk's start,
    /// to the chunk rows whose bit is set in its entry (its branch: its ancestors and itself), its
    /// position its depth past the start, as `larch_attn`'s mask; None: causal chunks. A chunk of a
    /// tree is at most 32 rows, and a recurrent model takes one only as a tree check
    /// ([`Model::begin_tree_check`]).
    pub tree_mask: Option<Tensor<'a>>,
    /// A check step ([`StepBatch::check`]) that also feeds prompts: its last `prompt_chunks` prefill
    /// chunks, its last `prompt_rows` rows, are prompt chunks after its check chunks. They attend and
    /// recur as a prompt step's chunks do, while every other op runs once over all the step's rows, so
    /// a prompt's chunk and the running chats' checks share one read of the weights. Only a model with
    /// [`Model::mixed_checks`] takes one (else `Unsupported`); 0 and 0 for every other step.
    pub prompt_chunks: u32,
    pub prompt_rows: u32,
}

/// The recurrent layers' view of one step (Qwen 3.5's Gated DeltaNet), whose state lives in slots
/// of the model, one per sequence, not in the KV pool. It covers every row of the [`StepBatch`] in
/// row order, padding rows included: `q_lens[s]` rows per sequence, sequence `s` in slot
/// `slots[s]`, its state before the first of those rows and after the last. The slots of one step
/// are distinct and below [`Model::state_slots`]; device values, as `StepBatch`'s.
pub struct StateBatch<'a> {
    /// `[seqs]` i32.
    pub slots: Tensor<'a>,
    /// `[seqs]` i32, summing to the batch's rows.
    pub q_lens: Tensor<'a>,
}

/// Activations a forward pass copies out beside the logits. A graph capture freezes `rows` and
/// `out`, so inside one both must sit in buffers every replay reuses (a drafter's taps; the
/// engine's activations requests stay eager).
pub struct Taps<'a> {
    /// Layers (0-based) whose output residual stream is copied, in `out`'s block order.
    pub layers: &'a [u16],
    /// Also copy the final hidden state: the output norm's f16 result widened to f32 (f16-rounded,
    /// as the head reads it); Qwen 4's streams before its head mix, `hc * d_model` wide.
    pub final_state: bool,
    /// `[n]` i32 batch rows to copy, such as each tapped sequence's last row. Each must be below the
    /// batch's rows: device values, which no GPU op checks (as `StepBatch::logits_rows`).
    pub rows: Tensor<'a>,
    /// f32 `[blocks * n, hc * d_model]`, blocks = `layers.len()` (+ 1 for the final state): block `k`
    /// (rows `k * n .. (k + 1) * n`) holds `layers[k]` at `rows`, the final state the last block.
    pub out: Tensor<'a>,
}

impl<'a> Taps<'a> {
    /// `out`'s blocks, once the layers, dtypes and shapes are checked against `c`. The row values are
    /// not checked (see `rows`).
    pub(crate) fn blocks(&self, c: &ModelConfig) -> Result<Vec<Tensor<'a>>, KError> {
        let n = match self.rows.shape() {
            &[n] if n > 0 && self.rows.dtype() == DType::I32 => n,
            _ => return Err(KError::InvalidArg),
        };
        let blocks = self.layers.len() + usize::from(self.final_state);
        let shape = i64::try_from(blocks).ok().and_then(|b| b.checked_mul(n));
        let fits = self.layers.iter().all(|&l| u32::from(l) < c.n_layers)
            && blocks > 0
            && self.out.dtype() == DType::F32
            && shape.is_some_and(|r| self.out.shape() == [r, i64::from(c.hc * c.d_model)]);
        if !fits {
            return Err(KError::InvalidArg);
        }
        (0..blocks as i64)
            .map(|k| self.out.rows(k * n, n))
            .collect()
    }
}

/// Per-layer f32 deltas added to MoE router logits before softmax/top-k (doc I4). Matches
/// larch-router-candidate/1: `layers` (unique MoE layer indices), `experts`, one vector per layer.
/// With `rank != 0` (doc I5) the vectors are expert adapters instead, as in `learn::RouterCandidate`:
/// layer `i` holds, for each expert of `ids[i]`, B `[d_model, rank]` then A `[rank, expert ffn]`, and
/// the expert's down projection becomes `W_down + B A`; the router is untouched.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RouterDeltas {
    /// MoE layer indices, unique.
    pub layers: Vec<u16>,
    /// Experts per layer, the model's.
    pub experts: u32,
    /// `[experts]` per entry of `layers`, in its order.
    pub deltas: Vec<Vec<f32>>,
    /// 0 for router deltas; the adapters' rank otherwise.
    pub rank: u32,
    /// The adapted experts per layer, ascending, parallel to `layers`; empty for router deltas.
    pub ids: Vec<Vec<u32>>,
}

/// Rows of a step whose input is an embedding, not a token's: an image's rows, which the token
/// table's row is replaced by after the lookup. Each run copies `table` (f32 `[n, d_model]`) into
/// the batch rows `row..row + n`, gathering through `ids` (i32 `[n]`, the identity `0..n`).
pub struct EmbedRun<'a> {
    pub row: u32,
    pub table: Tensor<'a>,
    pub ids: Tensor<'a>,
}

/// [`HostRows::context`]'s value for an image's row.
pub const IMAGE_CONTEXT: i32 = -2;

/// What a step's rows need from the host beyond the batch's tensors ([`Model::host_rows`]), in row
/// order, padding rows included.
pub struct HostRows<'a> {
    /// Per row, its own token then the [`Model::context_tokens`] before it in its sequence, nearest
    /// first: -1 where the sequence has none, [`IMAGE_CONTEXT`] for an image's row ([`context_rows`]).
    pub context: &'a [i32],
    /// Per row at KV index p, the four M-RoPE positions of KV index p + 1 - [`Model::pool_block`]
    /// (zeros where that is negative): the first position of the block the row ends, where it ends one.
    pub pooled: &'a [[i32; 4]],
    /// The step's block table as uploaded ([`StepBatch::block_table`], `[seqs, table_width]` in row
    /// order), its decode rows' lengths ([`StepBatch::seq_lens`]) and its prompt sequences' first
    /// positions and rows ([`StepBatch::prefill_q_start`], [`StepBatch::prefill_q_len`]): for a
    /// model whose pages may be on the SSD ([`Model::page_spec`]), where an entry from the pool's
    /// `n_blocks` on names a page in its page file. Empty where a caller has none.
    pub block_table: &'a [i32],
    pub table_width: usize,
    pub decode_lens: &'a [i32],
    pub prefill_q_start: &'a [i32],
    pub prefill_q_len: &'a [i32],
}

/// How a model's history pages may leave the pool for a page file on the SSD ([`Model::page_spec`]),
/// as a scheduler of pool blocks needs it. A page that leaves gets a "ghost" block id, from the
/// pool's `n_blocks` on: the page file's page `id - n_blocks`, which keeps the block's place in its
/// sequence's block table, and its references, as a pool block's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageSpec {
    /// Pages at a sequence's start, and its newest pages, that always stay in the pool: every row's
    /// picks keep coming back to the first, and the next rows write and attend the newest whole.
    pub first_pages: u32,
    pub last_pages: u32,
    /// Cells a pool block holds (one page of one of its layers), the store's cache cells at least
    /// (the decode rows' picks read back), and the ghosts one cell's pooled keys hold per index group.
    pub cells_per_block: u32,
    pub cache_cells: u32,
    pub plane_groups: u32,
    pub ghosts_per_cell: u32,
    /// Bytes the page store keeps outside the pool while it runs ([`PageSpec::outside`]): its
    /// staging, read and write buffers and pick lists; more for each pool block or ghost id (its
    /// tables); and more for each plane block (the pooled keys a page-out holds until it read
    /// every block that leaves for the plane).
    pub outside_bytes: u64,
    pub outside_page_bytes: u64,
    pub outside_plane_bytes: u64,
}

impl PageSpec {
    /// Bytes the page store keeps outside the pool at most, beside a pool of `pool` blocks with
    /// ghost ids up to `span`: what a memory plan reserves beside the pool where pages may leave.
    pub fn outside(&self, pool: u32, span: u32) -> u64 {
        let pages = u64::from(pool) + u64::from(span);
        let plane = u64::from(self.blocks(span).1);
        (self.outside_bytes)
            .saturating_add(pages.saturating_mul(self.outside_page_bytes))
            .saturating_add(plane.saturating_mul(self.outside_plane_bytes))
    }

    /// Pool blocks the page store keeps while ghost ids from the first up to `span` may live: its
    /// cache (`.0`), which holds at least every ghost page of one layer (a prompt's rows read a
    /// layer's whole history), and the pooled keys of those ghosts (`.1`).
    pub fn blocks(&self, span: u32) -> (u32, u32) {
        let cells = self.cells_per_block.max(1);
        let cache = self.cache_cells.max(span).div_ceil(cells);
        let plane =
            (span.div_ceil(self.ghosts_per_cell.max(1)) * self.plane_groups).div_ceil(cells);
        (cache, plane)
    }
}

/// The scheduler's page store before a step ([`Model::sync_pages`]): ghost ids from the pool's
/// `n_blocks` up to `n_blocks + ghosts`; the pool blocks whose pages leave for ghost ids `outs`
/// (pool block, ghost id), which the model copies before anything in the step writes a block; and
/// the pool blocks the scheduler keeps for the store, its `cache` and its `plane`, in order, each
/// only appended to while a ghost lives, and empty once none does.
#[derive(Clone, Copy, Debug, Default)]
pub struct PageStep<'a> {
    pub ghosts: u32,
    pub outs: &'a [(u32, u32)],
    pub cache: &'a [u32],
    pub plane: &'a [u32],
}

/// [`HostRows::context`] for positions `rows` of the sequence `seq` (images already
/// [`IMAGE_CONTEXT`]): each position's token, then the `n` before it nearest first, -1 before the start.
pub fn context_rows(seq: &[i32], rows: std::ops::Range<usize>, n: usize) -> Vec<i32> {
    rows.flat_map(|p| (0..=n).map(move |j| p.checked_sub(j).map_or(-1, |q| seq[q])))
        .collect()
}

/// The recurrent state a [`Model::grow_state`] left: the slots it holds, and whether they sit in
/// the buffers they did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grown {
    /// In the buffers it had: whatever recorded their addresses (a captured graph) still reads it.
    Kept(u32),
    /// In new buffers, every slot's state kept: a graph captured on the old ones is stale. A grow
    /// that found no memory once the old buffers had gone back puts the state back so, with the
    /// slots it had.
    Moved(u32),
}

impl Grown {
    /// The slots the state holds.
    pub fn slots(self) -> u32 {
        match self {
            Grown::Kept(n) | Grown::Moved(n) => n,
        }
    }
}

/// What the engine drives: a config and one forward pass per step.
pub trait Model: Send {
    fn config(&self) -> &ModelConfig;

    /// One forward pass over a mixed batch: writes K/V of every row into `kv` and f32 logits
    /// `[logits_rows, vocab]` into `logits`.
    fn forward(
        &mut self,
        s: &Stream,
        batch: &StepBatch,
        kv: &KvPool,
        logits: &Tensor,
    ) -> Result<(), KError>;

    /// [`Model::forward`] that also writes the activations `taps` names into `taps.out`; `None` is
    /// exactly `forward`. A model without taps refuses `Some` with `Unsupported`.
    // ponytail: taps ride beside `forward` because 24 test models outside this crate implement it,
    // 22 of them in other lanes; fold them into `forward` when those lanes change their test models.
    fn forward_taps(
        &mut self,
        s: &Stream,
        batch: &StepBatch,
        kv: &KvPool,
        logits: &Tensor,
        taps: Option<&Taps>,
    ) -> Result<(), KError> {
        match taps {
            None => self.forward(s, batch, kv, logits),
            Some(_) => Err(KError::Unsupported),
        }
    }

    /// [`Model::forward_state`] (with `state` when the model has recurrent layers) whose `embeds`
    /// rows take their input from the runs' tables. A model without embedding input refuses with
    /// `Unsupported` before any work.
    #[allow(clippy::too_many_arguments)]
    fn forward_embeds(
        &mut self,
        _s: &Stream,
        _batch: &StepBatch,
        _state: Option<&StateBatch>,
        _kv: &KvPool,
        _logits: &Tensor,
        _taps: Option<&Taps>,
        _embeds: &[EmbedRun],
    ) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// Sequence slots of recurrent state the model holds; 0 for a model without recurrent layers,
    /// whose state is all in the KV pool.
    fn state_slots(&self) -> u32 {
        0
    }

    /// Zeroes `slot`: the state of a sequence before its position 0.
    fn reset_state(&mut self, _s: &Stream, _slot: u32) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// Whether [`Model::snapshot_row`] takes snapshots inside a step.
    fn row_snapshots(&self) -> bool {
        false
    }

    /// Before the next forward pass: the sequence on recurrent-state `slot` also leaves its state
    /// as of row `row` of its chunk (0-based) in `into`, a slot outside that step, as a
    /// [`Model::copy_state`] before a step starting after that row would. Not in a step with a
    /// check, nor a captured one (that forward fails with `InvalidArg`). A model without
    /// [`Model::row_snapshots`] refuses with `Unsupported`.
    fn snapshot_row(&mut self, _slot: u32, _row: u32, _into: u32) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// Copies slot `from` into slot `to`: `to` then runs on from where `from` stands.
    fn copy_state(&mut self, _s: &Stream, _from: u32, _to: u32) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// Bytes of one state slot as [`Model::save_state`] writes them; 0 without recurrent state.
    fn state_size(&self) -> usize {
        0
    }

    /// Writes `slot`'s state into `out` ([`Model::state_size`] bytes, else `InvalidArg`), for a
    /// reload to write back with [`Model::load_state`].
    fn save_state(&self, _s: &Stream, _slot: u32, _out: &mut [u8]) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// [`Model::save_state`] without its wait: queues copies of `slot`'s state into bytes
    /// `0..state_size` of `into`, link memory ([`Buffer::alloc_link`]), in stream order, and
    /// returns. The bytes are there once the work queued so far is done, for the caller to read on
    /// the link's host side; work queued after the copies may change the slot meanwhile.
    /// `Unsupported` where the model or the backend copies no state on the device (the caller
    /// saves it with [`Model::save_state`]); `InvalidArg` as [`Model::save_state`]'s, or for
    /// `into` short of [`Model::state_size`] bytes.
    fn queue_state(&self, _s: &Stream, _slot: u32, _into: &Buffer) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// Writes [`Model::save_state`]'s bytes into `slot`.
    fn load_state(&mut self, _s: &Stream, _slot: u32, _bytes: &[u8]) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// Whether its weights are the device's wrap of the model file, clean pages the OS can drop
    /// and read again, rather than a copy (an upload); false for a model that copied them.
    fn file_mapped(&self) -> bool {
        false
    }

    /// Whether the load rewrote its routed experts into planes (`planes::wanted`, when the loader
    /// took it): an upload of the file's own bytes, which keeps a mapped load's memory margin.
    fn expert_planes(&self) -> bool {
        false
    }

    /// The device bytes the host-expert streaming pool wants and the prefill rows it starts at
    /// ([`Placement::stream_rows`]); (0, 0) for a model with none to allocate.
    fn stream_pool_want(&self) -> (u64, u32) {
        (0, 0)
    }

    /// Whether it records its routes into the histogram its next load plans from: its steps then
    /// run eagerly, since a step replayed from a graph records nothing.
    fn records_routes(&self) -> bool {
        false
    }

    /// Allocates the streaming pool [`Model::stream_pool_want`] names; `Ok(false)` with none to
    /// allocate. On `Err(KError::Oom)` there is no pool and the steps it would serve stay on the
    /// CPU path; any other error is the device's.
    fn alloc_stream_pool(&mut self, _s: &Stream) -> Result<bool, KError> {
        Ok(false)
    }

    /// Between steps: grows the recurrent state to the most slots up to `want` whose buffers fit
    /// `room` bytes beside the current ones, keeping every slot's state; what it left ([`Grown`]).
    /// A grow that finds no memory leaves the slots it had. `Unsupported` where the model cannot
    /// grow, state unchanged; any other error leaves no state to step on (it could not be put
    /// back, or the device failed).
    fn grow_state(&mut self, _s: &Stream, _want: u32, _room: u64) -> Result<Grown, KError> {
        Err(KError::Unsupported)
    }

    /// Before any step of a load that will guess: `spares` slots of the spare state
    /// [`Model::begin_check`] takes, which costs device memory, so a load that never checks does
    /// without. Zeroes the state.
    fn alloc_checks(&mut self, _s: &Stream, _spares: u32) -> Result<(), larch_records::LoadError> {
        Ok(())
    }

    /// The spare state slots [`Model::begin_check`] could take now: a check of more than one row
    /// takes one at most (none while its sequence lives in a spare). None where the model keeps no count (no recurrent state, or a wrapper that does
    /// not say): a check it cannot hold is then refused (`Unsupported`).
    fn check_spares_free(&self) -> Option<u32> {
        None
    }

    /// Before a check step of `rows` rows on recurrent-state `slot`: the next forward on it may be rewound.
    fn begin_check(&mut self, _s: &Stream, _slot: u32, _rows: u32) -> Result<(), KError> {
        Err(KError::Unsupported)
    }
    /// After that check step: keep the state as it stood after the first `kept` rows (1..=rows).
    fn end_check(&mut self, _s: &Stream, _slot: u32, _kept: u32) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// Whether [`Model::begin_tree_check`] takes draft trees, not chains alone.
    fn tree_checks(&self) -> bool {
        false
    }

    /// Whether a check step may also feed prompt chunks after its checks
    /// ([`StepBatch::prompt_chunks`]); false for a model that refuses them.
    fn mixed_checks(&self) -> bool {
        false
    }

    /// [`Model::begin_check`] of a draft tree of `parents.len()` rows: row t follows row
    /// `parents[t]` (-1 for row 0, else an earlier row) in place of row t - 1. A model without
    /// [`Model::tree_checks`] takes a chain (parents t - 1) as `begin_check`, else `Unsupported`.
    fn begin_tree_check(&mut self, s: &Stream, slot: u32, parents: &[i32]) -> Result<(), KError> {
        let chain = parents.iter().enumerate().all(|(t, &p)| p == t as i32 - 1);
        let rows = u32::try_from(parents.len()).map_err(|_| KError::InvalidArg)?;
        match chain {
            true => self.begin_check(s, slot, rows),
            false => Err(KError::Unsupported),
        }
    }

    /// After that check step: keep the state as it stood after the rows `path`, a branch of the
    /// tree from row 0, in order. A chain's branch is its first rows, as [`Model::end_check`] keeps.
    fn end_tree_check(&mut self, s: &Stream, slot: u32, path: &[u32]) -> Result<(), KError> {
        let chain = path.iter().enumerate().all(|(i, &t)| t as usize == i);
        let kept = u32::try_from(path.len()).map_err(|_| KError::InvalidArg)?;
        match chain {
            true => self.end_check(s, slot, kept),
            false => Err(KError::InvalidArg),
        }
    }

    /// After a step's last [`Model::end_check`] or [`Model::end_tree_check`]: runs any state work
    /// they queued (a hybrid's batched replays, `LARCH_GDN_BATCH_REPLAY=1`), so none waits for a
    /// step that is captured, which cannot run it. Every call that reads or writes state settles
    /// first anyway; nothing for a model that queues none. A hybrid's late folds
    /// (unless `LARCH_LATE_FOLD=0`, on backends without captures) stay queued for its next step.
    fn settle_checks(&mut self, _s: &Stream) -> Result<(), KError> {
        Ok(())
    }

    /// Before a graph replay of a guessing load, with the step's slots and rows per sequence: routes
    /// them as [`Model::forward_state`] would for an eager step (each sequence's physical slot, a
    /// begun check's row snapshots, a moved slot's return home) and writes that where the capture
    /// reads it. `Unsupported` for a model without recurrent state.
    fn route_table(&mut self, _s: &Stream, _slots: &[i32], _lens: &[i32]) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// [`Model::forward_taps`] with each row's recurrent state slot, which a model with recurrent
    /// layers needs (its `forward` refuses them `InvalidArg`); others ignore `state`.
    fn forward_state(
        &mut self,
        s: &Stream,
        batch: &StepBatch,
        _state: &StateBatch,
        kv: &KvPool,
        logits: &Tensor,
        taps: Option<&Taps>,
    ) -> Result<(), KError> {
        self.forward_taps(s, batch, kv, logits, taps)
    }

    /// The host step a [`larch_kernels::Graph::capture_pieces`] capture of a forward pass cut at
    /// `tag`, run between the replayed pieces around it, for the step's first `live` rows: the
    /// padding rows after them keep stale outputs, which nothing reads. `Unsupported` for a model
    /// that never cuts.
    fn run_host(&self, _s: &Stream, _tag: u64, _live: u32) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// After a step's results reach the host (its sync): a failure the device found in the step,
    /// past which they must not be used, such as the SSD expert store's device check missing an
    /// answer. `Ok` for a model that has none.
    fn step_status(&self) -> Result<(), KError> {
        Ok(())
    }

    /// Lets go of the weights before the model itself goes, after the last forward pass and what that left to
    /// compute: only the sequences' state is read from then on. Nothing for a model that does not know how.
    fn free_weights(&mut self, _s: &Stream) -> Result<(), KError> {
        Ok(())
    }

    /// The host step before each forward pass, eager or a replay's first piece: the token
    /// embedding of the step's `ids` (every row, in row order, as `StepBatch::token_ids`) into the
    /// pass's input, for a model that gathers it in host memory, which a capture leaves out. The
    /// next eager pass of as many rows takes those rows instead of reading its ids back from the
    /// device, so a caller that calls it once calls it before every pass. Nothing for any other
    /// model.
    fn embed_tokens(&self, _s: &Stream, _ids: &[i32]) -> Result<(), KError> {
        Ok(())
    }

    /// The host step before each forward pass of a model with state slots, beside
    /// [`Model::embed_tokens`] and called as it is: each sequence's state slot and rows (as
    /// [`StateBatch`] holds them), each row's position and KV slot (as [`StepBatch`]'s, -1 a padding
    /// row's) and the block table's width, for a model that keeps attention history in its slots
    /// (Inkling 2's window ring). Nothing for any other model.
    fn state_rows(
        &self,
        _s: &Stream,
        _slots: &[i32],
        _lens: &[i32],
        _positions: &[i32],
        _kv_slots: &[i32],
        _width: usize,
    ) -> Result<(), KError> {
        Ok(())
    }

    /// Tokens before a row that its input reads ([`HostRows::context`]): Qwen 4's n-gram table's
    /// n - 1; 0 for a model that reads none.
    fn context_tokens(&self) -> usize {
        0
    }

    /// Positions a block of the model's sparse attention pools ([`HostRows::pooled`]); 0 without one.
    fn pool_block(&self) -> usize {
        0
    }

    /// The host step before each forward pass (eager or replayed) of a model with
    /// [`Model::context_tokens`] or [`Model::pool_block`] > 0, beside [`Model::embed_tokens`]: such a
    /// model refuses an eager pass not primed so (`InvalidArg`).
    fn host_rows(&self, _s: &Stream, _rows: &HostRows) -> Result<(), KError> {
        Ok(())
    }

    /// How the model's history pages may leave a pool of `block_tokens`-position blocks for a page
    /// file on the SSD (Qwen 4's sparse attention, `LARCH_QSA_PAGES`, on where the device runs it);
    /// `None` where every page stays in the pool.
    fn page_spec(&self, _block_tokens: u32) -> Option<PageSpec> {
        None
    }

    /// Brings the model's page store to `step` before a step's KV moves and writes: copies `outs`
    /// to the page file, and takes the pool blocks the store may use. False, with nothing in the
    /// pool changed, where the page file refused the pages that leave (a full or failing disk): the
    /// store stopped, and the pages it held are gone, so the sequence that held them must end. A
    /// model without [`Model::page_spec`] refuses any page (`Unsupported`).
    fn sync_pages(&mut self, _s: &Stream, _pool: &KvPool, step: &PageStep) -> Result<bool, KError> {
        match step.outs.is_empty() && step.cache.is_empty() && step.plane.is_empty() {
            true => Ok(true),
            false => Err(KError::Unsupported),
        }
    }

    /// Adds `d` to the router logits of every later forward; `None` restores the base model exactly.
    /// A model without routers, or one that cannot take deltas, answers `Unsupported`.
    fn set_router_deltas(&mut self, _s: &Stream, _d: Option<&RouterDeltas>) -> Result<(), KError> {
        Err(KError::Unsupported)
    }

    /// The resident [`Transformer`], for learning between steps; `None` for any other model.
    fn transformer(&self) -> Option<&Transformer> {
        None
    }

    /// The token embedding and the output head, `[vocab, d_model]` each, which a [`DflashDrafter`]
    /// shares; `None` for a model that does not lend them.
    fn embed_and_head(&self) -> Option<(Tensor<'_>, Tensor<'_>)> {
        None
    }
}
