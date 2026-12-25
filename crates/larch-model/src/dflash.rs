//! The DFlash block drafter (arXiv 2602.06036; z-lab's `dflash/model_mlx.py`): a few Qwen3-style
//! layers that guess a block of tokens at once. The target's residuals after
//! [`DflashDrafter::target_layers`], concatenated per position, go through `fc` and `hidden_norm`
//! into context K/V of every draft layer, cached per sequence in a [`DraftCache`]. A block is the
//! anchor (the last sampled token, not yet run by the target) and mask tokens after it, attending to
//! the context and bidirectionally to each other; the mask rows' greedy tokens are the guesses. A
//! block's rows attend as one `larch_attn` span (a mask of every block row; a sliding layer's
//! window), which a backend may run reading the context's K and V once for all of them. A sliding
//! layer's row is causal: its own position's window and the block rows up to itself. Where a backend
//! refuses that call (windows or masks), each block row attends as a decode row (`attn_decode`, which
//! every backend has) over the context and the whole block, a sliding row over its window from the
//! page that holds its first position. The embedding and head are the target's
//! ([`crate::Model::embed_and_head`]). GGUFs come from `scripts/dflash_convert.py`.
//!
//! DFlash2 (Inco's `DFlash2DraftModel`; its math ported from Splash, Apache-2.0: what and how in
//! kernels/src/metal/splash/VENDORED, the licence beside it) adds three parts. Each layer's
//! attention and FFN inputs go through a dynamic conv over the block's rows (`ops::draft_conv`): a
//! channel of a row and of the row before it, each by a base tap plus a weight that the row's norm
//! projects per group of channels, and again on the half's output beside the residual. Its mask rows may
//! read a trained mask embedding. Its guesses come from a selector (`select`): the head's top
//! candidates per position, each scored by its logit plus a low-rank edge from the previous guess.
//! Its block rows see each other in every layer, and a cache whose layers all slide is a ring of
//! the window, not the whole context.

use std::cell::Cell;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use larch_kernels::{Buffer, DType, Device, KError, KvPool, SampleParams, Stream, Tensor, ops};
use larch_records::LoadError;

use crate::gguf::{self, Gguf, Value, code};
use crate::odds::{Acceptance, RowOdds, logit};
use crate::transformer::{METAL_MATRIX_ROWS, backend, fit_err, flat, metal_matrix_rows};
use crate::vision::f16_value;

/// Rows per op: mmvq's limit, and the longest block.
const ROWS: i64 = 16;
/// Positions per page of a [`DraftCache`].
const PAGE: u32 = 16;
/// Upload chunk of the weights.
const CHUNK: usize = 64 << 20;

/// A weight's place in [`DflashDrafter::weights`].
#[derive(Clone, Copy)]
struct W {
    off: u64,
    dtype: DType,
    shape: [i64; 2],
    ndim: usize,
}

#[derive(Clone)]
struct Layer {
    attn_norm: W,
    wq: W,
    wk: W,
    wv: W,
    wo: W,
    q_norm: W,
    k_norm: W,
    ffn_norm: W,
    gate: W,
    up: W,
    down: W,
    /// Causal over [`DraftShape`]'s window, else the whole context and block.
    sliding: bool,
    /// LARCH_DRAFT_FUSE's views over weights a load lays out back to back
    /// ([`DflashDrafter::fuse_layout`]): q, k and v as one `[qd + 2 kvd, d]` projection, k and v as
    /// one `[2 kvd, d]` (the context's), gate and up as one `[2 ffn, d]`, as Splash fuses its draft's
    /// QKV, context K/V and gate/up projections. None in the file's own layout.
    qkv: Option<W>,
    kv: Option<W>,
    gate_up: Option<W>,
}

/// The K and V pages of one or more draft caches ([`DflashDrafter::caches`]), cache i's `pages`
/// from page `i * pages`, so one larch_attn call can read every cache's block (a pool a call), as
/// Splash's draft attention takes every lane in one dispatch; and room for such a call's tables.
struct DraftStore {
    k: Buffer,
    v: Buffer,
    /// The pages' dtype ([`DraftShape::kv_dtype`]).
    dtype: DType,
    /// All its caches' pages.
    pages: u32,
    /// i32 `[caches, cache pages]`: a pass's span tables, one row an ask (its cache's pages).
    spans: Buffer,
    /// i32 `[caches, window pages]`: a pass's sliding layers' span tables, one row an ask.
    windows: Buffer,
}

/// A pass's caches' stores, each locked once: caches of one store share its lock, and a pass
/// holds it while it builds and runs its calls. The lock only lets the caches share the store's
/// buffers and still move to the engine's thread (a [`Buffer`] is Send, not Sync); one thread
/// drafts, so nothing waits on it.
type Held<'a> = Vec<(&'a Arc<Mutex<DraftStore>>, MutexGuard<'a, DraftStore>)>;

/// [`Held`] for `caches`, whose stores no other [`Held`] of this thread holds.
fn hold<'a>(caches: impl IntoIterator<Item = &'a DraftCache>) -> Held<'a> {
    let mut held: Held<'a> = Vec::new();
    for c in caches {
        if !held.iter().any(|(st, _)| Arc::ptr_eq(st, &c.store)) {
            // A pass that panicked left at most K/V rows past its caches' lengths, which the
            // next observe overwrites.
            held.push((
                &c.store,
                c.store.lock().unwrap_or_else(PoisonError::into_inner),
            ));
        }
    }
    held
}

/// One sequence's draft context: K and V of every observed position in every draft layer.
pub struct DraftCache {
    store: Arc<Mutex<DraftStore>>,
    /// Its first page in the store.
    base: u32,
    /// i32 `[ROWS, pages]`: page i is the store's page `base + i`, in one row per block row
    /// (attn_decode's table).
    table: Buffer,
    pages: u32,
    len: u32,
    /// Its pages are a ring over the positions (every layer sliding): position p in slot p % slots.
    ring: bool,
    /// A ring's positions before its length that a block's rows may read: the window from a page
    /// boundary, and a block's rows more.
    need: u32,
    /// The rows of a block ([`DflashDrafter::block`]), whose K and V a propose writes past `len`.
    block: u32,
    /// A ring's f32 `[ctx_slots, d]` ring of each position's context row (fc's output), position p
    /// in row p % ctx_slots: a cut back past what the K and V ring holds, a chat's next turn past the
    /// last turn's answer, rebuilds the window's K and V from them instead of forgetting every
    /// position. With `ring16`, f16 `[ctx_slots, d]`: each row as the K and V projections read it
    /// (fc's output through `hidden_norm`).
    ctx: Option<Buffer>,
    ctx_slots: u32,
    /// `ctx` holds the normed f16 rows ([`DflashDrafter::set_ring_f16`]).
    ring16: bool,
    /// The first position whose K and V a ring still holds, with every one after it up to `len`
    /// (`rebuild`'s once they are rebuilt): later rows took the slots of those before it, and a cut
    /// back returns none.
    kv_from: u32,
    /// The same of its context rows in `ctx`; never past `kv_from`.
    ctx_from: u32,
    /// The positions whose K and V the next observe rebuilds from `ctx`.
    rebuild: Option<Range<u32>>,
}

impl DraftCache {
    /// Positions observed so far: the next observed position, and the anchor's.
    pub fn len(&self) -> u32 {
        self.len
    }

    /// No position observed yet.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether [`Self::truncate`] to `len` keeps every position before `len`. False only for a ring
    /// that no longer holds the context rows the window before `len` needs: that cut forgets every
    /// position.
    pub fn keeps(&self, len: u32) -> bool {
        len >= self.len || self.ctx_from <= len.saturating_sub(self.need)
    }

    /// Forgets every position from `len` on (rejected rows, or a sequence cut back); a ring cut
    /// back past what it still holds ([`Self::keeps`]) forgets every position.
    pub fn truncate(&mut self, len: u32) {
        if len >= self.len {
            return;
        }
        let pending = self.rebuild.take();
        if !self.keeps(len) {
            (self.len, self.kv_from, self.ctx_from) = (0, 0, 0);
            return;
        }
        // Of the positions the window before `len` needs, those whose slots later rows took lost
        // their K and V, and an earlier cut's are not rebuilt yet.
        let end = pending.map_or(self.kv_from, |r| r.end).min(len);
        self.kv_from = self.kv_from.min(len.saturating_sub(self.need));
        self.rebuild = (self.kv_from < end).then_some(self.kv_from..end);
        self.len = len;
    }

    /// Counts `n` more observed positions, whose rows took the slots of a ring's oldest ones.
    fn grow(&mut self, n: u32) {
        self.len += n;
        if self.ring {
            // A propose's block takes the slots after them too.
            let kv = (self.len + self.block).saturating_sub(self.pages * PAGE);
            self.kv_from = self.kv_from.max(kv);
            self.ctx_from = (self.ctx_from).max(self.len.saturating_sub(self.ctx_slots));
        }
    }

    /// The host bytes [`Self::save`] takes from it: its context ring's, 0 without a ring.
    pub fn context_bytes(&self) -> u64 {
        self.ctx.as_ref().map_or(0, Buffer::bytes)
    }

    /// Its positions and its context rows off the device, for [`Self::restore`] into this or
    /// another cache of the same drafter while its seat serves another chat: None without a ring
    /// (whose K and V no context rows rebuild) or with no position observed.
    pub fn save(&self, s: &Stream) -> Result<Option<DraftContext>, KError> {
        let Some(ctx) = self.ctx.as_ref().filter(|_| self.len > 0) else {
            return Ok(None);
        };
        let mut rows = vec![0f32; (ctx.bytes() / 4) as usize];
        s.download(ctx, 0, &mut rows)?;
        Ok(Some(DraftContext {
            len: self.len,
            from: self.ctx_from,
            rows: Rows::Host(rows),
        }))
    }

    /// [`Self::save`] on the device: its context rows copied into `into` (a ring's bytes, from a
    /// free [`DraftContext::into_ring`] or a new allocation) in stream order, with no wait for the
    /// device, so [`Self::restore`] takes them back by reference. `into` back unused where
    /// [`Self::save`] would give None or its bytes are not the ring's. The cache keeps its own
    /// rows: a chat continuing its tokens still reads them.
    pub fn save_into(
        &self,
        s: &Stream,
        into: Buffer,
    ) -> Result<Result<DraftContext, Buffer>, KError> {
        let ctx = match self.ctx.as_ref() {
            Some(c) if self.len > 0 && c.bytes() == into.bytes() => c,
            _ => return Ok(Err(into)),
        };
        s.copy(ctx, 0, &into, 0, ctx.bytes())?;
        Ok(Ok(DraftContext {
            len: self.len,
            from: self.ctx_from,
            rows: Rows::Device(into),
        }))
    }

    /// Takes over `saved`'s positions: its context rows into this cache's ring, and the K and V of
    /// every position the K and V ring holds rebuilt from them by the next observe
    /// ([`DflashDrafter::observe_caches`]), so a cut back after it (a next turn's) keeps or loses
    /// what it would have in the cache `saved` came from. A device save ([`Self::save_into`])
    /// becomes this cache's ring, with no copy, and its old ring comes back for the next
    /// [`Self::save_into`]. `InvalidArg` without a ring of the same size.
    pub fn restore(&mut self, s: &Stream, saved: DraftContext) -> Result<Option<Buffer>, KError> {
        let ctx = self.ctx.as_mut().ok_or(KError::InvalidArg)?;
        if ctx.bytes() != saved.bytes() {
            return Err(KError::InvalidArg);
        }
        let freed = match saved.rows {
            Rows::Host(rows) => {
                s.upload(ctx, 0, &rows)?;
                None
            }
            Rows::Device(rows) => Some(std::mem::replace(ctx, rows)),
        };
        (self.len, self.kv_from, self.ctx_from) = (0, saved.from, saved.from);
        self.grow(saved.len);
        self.rebuild = (self.kv_from < self.len).then_some(self.kv_from..self.len);
        Ok(freed)
    }
}

/// A ring [`DraftCache`]'s context while no seat holds it ([`DraftCache::save`],
/// [`DraftCache::save_into`]): the positions it had observed and its context ring's bytes (4 a
/// model dimension a context slot, or 2 for a ring of normed f16 rows), on the host or the device.
pub struct DraftContext {
    len: u32,
    /// The first position whose context row it holds.
    from: u32,
    rows: Rows,
}

/// Where a [`DraftContext`]'s rows are.
enum Rows {
    Host(Vec<f32>),
    Device(Buffer),
}

impl DraftContext {
    /// The positions it holds.
    pub fn len(&self) -> u32 {
        self.len
    }

    /// No position: never true of a saved context.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Its bytes, on the host or the device.
    pub fn bytes(&self) -> u64 {
        match &self.rows {
            Rows::Host(rows) => 4 * rows.len() as u64,
            Rows::Device(b) => b.bytes(),
        }
    }

    /// Its device buffer, for another [`DraftCache::save_into`], once no seat will take it back:
    /// None for a host save.
    pub fn into_ring(self) -> Option<Buffer> {
        match self.rows {
            Rows::Host(_) => None,
            Rows::Device(b) => Some(b),
        }
    }
}

/// Positions a ring's context rows keep past its K and V ring: how far back a chat's next turn may
/// cut it (the last turn's answer) and keep guessing with its context. 8 KiB a position at d 2048
/// (4 KiB in a ring of normed f16 rows: [`DflashDrafter::set_ring_f16`]).
// ponytail: a longer answer drops the context as before; raise it if long answers' next turns
// show in a bench.
const CTX_EXTRA: u32 = 1024;

/// Activations for [`ROWS`] rows; `aux` holds a call's i32 inputs (gather ids or tokens, positions,
/// each row's attended length in a full and in a sliding layer, its slot, its span mask, and each
/// ask's span starts and length: [`DflashDrafter::aux`]).
struct Scratch {
    x: Buffer,
    h: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    t: Buffer,
    gate: Buffer,
    up: Buffer,
    act: Buffer,
    /// f32 `[ROWS, taps * d]`, then its f16 norm in `cat16`.
    cat: Buffer,
    cat16: Buffer,
    /// f32 `[ROWS, d]`: fc's output.
    ctx: Buffer,
    logits: Buffer,
    /// sample_prep's top-64 values, ids and LSE.
    top: Buffer,
    aux: Buffer,
    /// f32 ones `[taps * d]`.
    ones: Buffer,
    /// i32 `[ROWS, window_pages]`: a sliding layer's block table, each row from its window's page.
    window_table: Buffer,
    /// DFlash2: f32 `[ROWS, 4 * d / group]`, a conv's dynamic weights, and f32 `[ROWS, rank]`, the
    /// selector's projection.
    dynw: Buffer,
    sel: Buffer,
    /// i32 `0..ROWS`: a chunk's rows into the context ring.
    iota: Buffer,
}

/// A drafter GGUF's layout and weights' places, checked against its header: what a load's plan
/// counts before it loads ([`DraftShape::read`]).
#[derive(Clone)]
pub struct DraftShape {
    d: i64,
    heads: i64,
    kv_heads: i64,
    head_dim: i64,
    vocab: i64,
    eps: f32,
    rope_base: f32,
    block: u32,
    mask_token: i32,
    target_layers: Vec<u16>,
    /// The sliding layers' window (one for all of them), 0 without.
    window: u32,
    fc: W,
    hidden_norm: W,
    out_norm: W,
    layers: Vec<Layer>,
    ffn: i64,
    /// Where the weights start in the file, and the bytes the device holds (DFlash2's codebooks
    /// past them stay on the host).
    data_offset: u64,
    data: u64,
    v2: Option<V2Shape>,
    /// Its caches' K and V pages: f16, or q8_0 ([`DraftShape::set_kv_dtype`]).
    kv: DType,
}

/// What a DFlash2 draft adds to a DFlash one.
#[derive(Clone)]
struct V2Shape {
    /// Each layer's attention and FFN conv: its base taps (f32 `[4 * d]`: stage, tap, channel)
    /// and dynamic projection (`[4 * d / group, d]`).
    convs: Vec<[(W, W); 2]>,
    group: i64,
    /// `[rank, d]`: the final norm's rows to the selector's rank.
    selector: W,
    rank: i64,
    /// Candidates a position ranks, at most sample_prep's 64.
    top_k: usize,
    /// Q8_0 `[vocab, rank]` codebooks (file offset, bytes), host only.
    pred: (u64, u64),
    succ: (u64, u64),
    /// f32 `[d]`: the trained mask row, else the target's row of the mask token.
    mask: Option<W>,
}

/// DFlash2's host-side weights: the selector's codebooks.
struct V2Host {
    pred: Vec<u8>,
    succ: Vec<u8>,
}

impl DraftShape {
    /// Reads the header of the drafter GGUF at `path`.
    pub fn read(path: &Path) -> Result<DraftShape, LoadError> {
        Ok(open(path)?.1)
    }

    /// Rows of a full block: the anchor and `block - 1` guesses.
    pub fn block(&self) -> u32 {
        self.block
    }

    /// Whether it drafts for a target of config `c`: the same width and vocabulary, and target
    /// layers it has whose residuals the target's pass lends ([`crate::Model::forward_taps`]):
    /// Qwen 4 taps only its final streams, its MTP block's input, and Inkling 2 none.
    pub fn fits(&self, c: &crate::ModelConfig) -> bool {
        self.d == i64::from(c.d_model)
            && self.vocab == i64::from(c.vocab)
            && (self.target_layers.iter()).all(|&l| u32::from(l) < c.n_layers)
            && !matches!(c.arch, crate::Arch::Qwen4 | crate::Arch::Inkling2Loop)
    }

    /// The target layers whose residuals it observes.
    pub fn target_layers(&self) -> &[u16] {
        &self.target_layers
    }

    /// [`DraftCache`] bytes per position: K and V of every layer, in its pages' dtype
    /// ([`Self::kv_dtype`]).
    pub fn cache_bytes_per_position(&self) -> u64 {
        let row = (self.kv_heads * self.head_dim) as u64;
        2 * self.layers.len() as u64 * self.kv.bytes(row)
    }

    /// Its caches' K and V pages' dtype: f16 unless [`Self::set_kv_dtype`] made it q8_0.
    pub fn kv_dtype(&self) -> DType {
        self.kv
    }

    /// Its caches' K and V pages from now on, as a load's plan prices them and
    /// [`DflashDrafter::set_kv_dtype`] makes them: q8_0 where `kv` is q8_0 and a head is whole
    /// q8_0 blocks, else f16. The draft attends over its pages as the target's attention does over
    /// q8_0 ones (each 32 values of a row one f16 scale), and its kernels write them as the
    /// target's `kv_write` does, so only the guesses can change, never what the checks keep.
    pub fn set_kv_dtype(&mut self, kv: DType) {
        let whole = DType::Q8_0.checked_bytes(self.head_dim as u64).is_some();
        self.kv = match kv {
            DType::Q8_0 if whole => DType::Q8_0,
            _ => DType::F16,
        };
    }

    /// A ring [`DraftCache`]'s context rows beside its K and V ([`CTX_EXTRA`]): rows of the
    /// window, its blocks and the cut a next turn may make, f32 or with [`ring_f16`] f16, as a
    /// load's caches hold them; 0 without a ring.
    pub fn context_bytes(&self) -> u64 {
        self.context_bytes_for(ring_f16())
    }

    /// [`Self::context_bytes`] of a ring of f16 rows (`f16`) or of f32 ones.
    pub fn context_bytes_for(&self, f16: bool) -> u64 {
        let width = if f16 { 2 } else { 4 };
        match self.ring() {
            true => width * self.d as u64 * u64::from(self.ctx_slots()),
            false => 0,
        }
    }

    fn ctx_slots(&self) -> u32 {
        window_pages(self.window) * PAGE + 2 * PAGE + CTX_EXTRA
    }

    /// Positions a [`DraftCache`] for `max_positions` holds: a ring of the window when every
    /// layer slides, else all of them and a block, in whole pages.
    pub fn cache_positions(&self, max_positions: u32) -> u32 {
        self.cache_pages(max_positions).saturating_mul(PAGE)
    }

    fn ring(&self) -> bool {
        self.layers.iter().all(|l| l.sliding)
    }

    fn cache_pages(&self, max_positions: u32) -> u32 {
        match self.ring() {
            // Every row's window, and its block rows past it, without wrapping onto itself.
            true => window_pages(self.window) + 2,
            false => max_positions
                .saturating_add(self.block)
                .div_ceil(PAGE)
                .max(1),
        }
    }

    /// Device bytes of [`DflashDrafter::load`]: the weights and one set of activations.
    pub fn load_bytes(&self) -> u64 {
        self.load_bytes_for(1)
    }

    /// Device bytes of [`DflashDrafter::load_for`] `blocks`: the weights and activations for
    /// that many blocks' rows.
    pub fn load_bytes_for(&self, blocks: u32) -> u64 {
        self.data
            + Scratch::sizes(self, rows_for(self.block, blocks))
                .iter()
                .sum::<u64>()
    }
}

/// The GGUF at `path`, to read its weights from, and its shape.
fn open(path: &Path) -> Result<(BufReader<File>, DraftShape), LoadError> {
    let file = File::open(path).map_err(|_| LoadError::Io)?;
    let len = file.metadata().map_err(|_| LoadError::Io)?.len();
    let mut f = BufReader::new(file);
    let g = Gguf::read(&mut f, len)?;
    if g.get("general.architecture").and_then(Value::as_str) != Some("dflash") {
        return Err(LoadError::UnsupportedArch);
    }
    let bad = || LoadError::BadGguf(code::KEY, 0);
    let int = |k: &str| {
        g.get(&format!("dflash.{k}"))
            .and_then(Value::as_u64)
            .filter(|&v| v > 0 && v < 1 << 31)
            .map(|v| v as i64)
            .ok_or_else(bad)
    };
    let float = |k: &str| {
        g.get(&format!("dflash.{k}"))
            .and_then(Value::as_f32)
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(bad)
    };
    let (d, n_layers, ffn) = (
        int("embedding_length")?,
        int("block_count")?,
        int("feed_forward_length")?,
    );
    let (heads, kv_heads, head_dim) = (
        int("attention.head_count")?,
        int("attention.head_count_kv")?,
        int("attention.key_length")?,
    );
    let (vocab, block) = (int("vocab_size")?, int("block_size")?);
    let mask_token = g
        .get("dflash.mask_token_id")
        .and_then(Value::as_u64)
        .filter(|&m| m < vocab as u64)
        .ok_or_else(bad)? as i32;
    let target_layers = g
        .get("dflash.target_layers")
        .and_then(Value::as_arr)
        .and_then(|a| {
            a.iter()
                .map(|v| v.as_u64().and_then(|v| u16::try_from(v).ok()))
                .collect::<Option<Vec<u16>>>()
        })
        .filter(|t| !t.is_empty())
        .ok_or_else(bad)?;
    if !(2..=ROWS).contains(&block) || heads % kv_heads != 0 || head_dim % 2 != 0 {
        return Err(bad());
    }
    let windows = match g.get("dflash.attention.sliding_window") {
        // Absent is "no windows", not a table sized by `block_count` before any tensor is checked.
        None => Vec::new(),
        Some(v) => v
            .as_arr()
            .and_then(|a| {
                a.iter()
                    .map(|v| v.as_u64().filter(|&v| v <= MAX_WINDOW).map(|v| v as u32))
                    .collect::<Option<Vec<u32>>>()
            })
            .filter(|w| w.len() == n_layers as usize)
            .ok_or_else(bad)?,
    };
    // ponytail: one window for every sliding layer (z-lab's configs); a table per window if a
    // drafter mixes them.
    let window = windows.iter().copied().max().unwrap_or(0);
    if windows.iter().any(|&w| w != 0 && w != window) {
        return Err(bad());
    }

    let find = |name: &str, shape: &[i64]| -> Result<W, LoadError> {
        let t = g
            .tensor(name)
            .ok_or(LoadError::BadGguf(code::MISSING_TENSOR, 0))?;
        if t.shape() != shape {
            return Err(LoadError::BadGguf(code::TENSOR, g.data_offset + t.offset));
        }
        let dtype = gguf::dtype(t.ggml_type)?;
        // Vectors f32, matrices quantized (mmvq's weights).
        if (shape.len() == 1) != (dtype == DType::F32) || dtype == DType::F16 {
            return Err(LoadError::UnsupportedQuant(t.ggml_type));
        }
        let mut s = [0; 2];
        s[..shape.len()].copy_from_slice(shape);
        Ok(W {
            off: t.offset,
            dtype,
            shape: s,
            ndim: shape.len(),
        })
    };
    let (qd, kvd, taps) = (
        heads * head_dim,
        kv_heads * head_dim,
        target_layers.len() as i64,
    );
    let layers = (0..n_layers)
        .map(|i| {
            let n = |s: &str| format!("blk.{i}.{s}");
            Ok(Layer {
                attn_norm: find(&n("attn_norm.weight"), &[d])?,
                wq: find(&n("attn_q.weight"), &[qd, d])?,
                wk: find(&n("attn_k.weight"), &[kvd, d])?,
                wv: find(&n("attn_v.weight"), &[kvd, d])?,
                wo: find(&n("attn_output.weight"), &[d, qd])?,
                q_norm: find(&n("attn_q_norm.weight"), &[head_dim])?,
                k_norm: find(&n("attn_k_norm.weight"), &[head_dim])?,
                ffn_norm: find(&n("ffn_norm.weight"), &[d])?,
                gate: find(&n("ffn_gate.weight"), &[ffn, d])?,
                up: find(&n("ffn_up.weight"), &[ffn, d])?,
                down: find(&n("ffn_down.weight"), &[d, ffn])?,
                sliding: windows.get(i as usize).is_some_and(|&w| w > 0),
                qkv: None,
                kv: None,
                gate_up: None,
            })
        })
        .collect::<Result<Vec<_>, LoadError>>()?;
    let v2 = match g.tensor("selector.weight") {
        None => None,
        Some(_) => Some(open_v2(&g, find, d, vocab, n_layers)?),
    };
    // The device holds everything before the host-only codebooks, which the converter writes last.
    let data = match &v2 {
        None => len.saturating_sub(g.data_offset),
        Some(v) => {
            let end = v.pred.0.min(v.succ.0);
            let host = ["selector.pred", "selector.succ"];
            if (g.tensors.iter())
                .any(|t| !host.contains(&t.name.as_str()) && t.offset + t.bytes > end)
            {
                return Err(bad());
            }
            end
        }
    };
    let sh = DraftShape {
        d,
        heads,
        kv_heads,
        head_dim,
        vocab,
        eps: float("attention.layer_norm_rms_epsilon")?,
        rope_base: float("rope.freq_base")?,
        block: draft_rows(block as u32, v2.is_some()),
        mask_token,
        fc: find("fc.weight", &[d, taps * d])?,
        hidden_norm: find("hidden_norm.weight", &[d])?,
        out_norm: find("output_norm.weight", &[d])?,
        target_layers,
        window,
        layers,
        ffn,
        data_offset: g.data_offset,
        data,
        v2,
        kv: DType::F16,
    };
    Ok((f, sh))
}

/// DFlash2's tensors and keys: `blk.N.{attn,ffn}_conv.{base,weight}`, `selector.weight`, the
/// `selector.{pred,succ}` codebooks, an optional `mask_embedding`, `dflash.conv_group_size` and
/// `dflash.selector_top_k`.
fn open_v2(
    g: &Gguf,
    find: impl Fn(&str, &[i64]) -> Result<W, LoadError>,
    d: i64,
    vocab: i64,
    n_layers: i64,
) -> Result<V2Shape, LoadError> {
    let bad = || LoadError::BadGguf(code::KEY, 0);
    let key = |k: &str| g.get(&format!("dflash.{k}")).and_then(Value::as_u64);
    let group = key("conv_group_size")
        .filter(|&v| v > 0 && (d as u64).is_multiple_of(v))
        .ok_or_else(bad)? as i64;
    let top_k = key("selector_top_k")
        .filter(|&v| (1..=64).contains(&v) && v <= vocab as u64)
        .ok_or_else(bad)? as usize;
    let selector = g.tensor("selector.weight").ok_or_else(bad)?;
    let rank = selector
        .shape()
        .first()
        .copied()
        // Not zero: `select` chunks the selector by its rank.
        .filter(|&r| r > 0 && r % 32 == 0)
        .ok_or_else(bad)?;
    let selector = find("selector.weight", &[rank, d])?;
    let dyn_rows = 4 * d / group;
    let convs = (0..n_layers)
        .map(|i| {
            let conv = |c: &str| {
                let n = |s: &str| format!("blk.{i}.{c}_conv.{s}");
                Ok((
                    find(&n("base"), &[4 * d])?,
                    find(&n("weight"), &[dyn_rows, d])?,
                ))
            };
            Ok([conv("attn")?, conv("ffn")?])
        })
        .collect::<Result<Vec<_>, LoadError>>()?;
    // The host decodes Q8_0 rows: blocks of 32 values, an f16 scale and 32 i8.
    let codebook = |name: &str| {
        let t = g
            .tensor(name)
            .ok_or(LoadError::BadGguf(code::MISSING_TENSOR, 0))?;
        if t.shape() != [vocab, rank] || gguf::dtype(t.ggml_type)? != DType::Q8_0 {
            return Err(LoadError::BadGguf(code::TENSOR, g.data_offset + t.offset));
        }
        Ok((t.offset, t.bytes))
    };
    let mask = match g.tensor("mask_embedding") {
        None => None,
        Some(_) => Some(find("mask_embedding", &[d])?),
    };
    Ok(V2Shape {
        convs,
        group,
        selector,
        rank,
        top_k,
        pred: codebook("selector.pred")?,
        succ: codebook("selector.succ")?,
        mask,
    })
}

/// The longest window `open` accepts: the window table is sized by it (4 MiB at the limit), not by
/// the GGUF's 32-bit range (8 GiB).
const MAX_WINDOW: u64 = 1 << 20;

/// Pages of a sliding layer's table row: its window, from a page boundary, and a block's rows
/// past its own (DFlash2's rows see the whole block).
fn window_pages(window: u32) -> u32 {
    (window + PAGE - 1).div_ceil(PAGE) + 1
}

/// Where LARCH_DRAFT_FUSE starts a run of weights on the device: the matrix tile's 16-byte loads.
const FUSE_ALIGN: u64 = 32;

/// Each weight's (file place relative to the data, device place, bytes) in a fused layout.
type Moves = Vec<(u64, u64, u64)>;

/// Moves `w` to `*at` (first aligned to [`FUSE_ALIGN`] where `align`), recording its (file place,
/// device place, bytes) in `moves`; None past u64.
fn place(w: &mut W, align: bool, at: &mut u64, moves: &mut Moves) -> Option<()> {
    let n =
        (w.shape[..w.ndim].iter()).try_fold(1u64, |n, &d| n.checked_mul(u64::try_from(d).ok()?))?;
    let bytes = w.dtype.checked_bytes(n)?;
    if align {
        *at = at.checked_next_multiple_of(FUSE_ALIGN)?;
    }
    moves.push((w.off, *at, bytes));
    w.off = *at;
    *at = at.checked_add(bytes)?;
    Some(())
}

/// LARCH_DRAFT_FUSE: `sh` with its weights laid out again on the device so that each layer's q, k
/// and v projections lie back to back (one `[qd + 2 kvd, d]` projection, and k and v one `[2 kvd,
/// d]`), and its gate and up (one `[2 ffn, d]`), as Splash's draft keeps a fused QKV, its context's
/// K/V rows of it, and a gate/up pair; with the moves of each weight (file place relative to the
/// data, device place, bytes). None where a layout would not fit the bytes the plan counted
/// (`data`): the file's own layout runs. Every weight the device holds moves once, so the device
/// bytes are the file's at most.
fn fuse_layout(sh: &DraftShape) -> Option<(DraftShape, Moves)> {
    let mut sh = sh.clone();
    let (d, ffn, qd, kvd) = (
        sh.d,
        sh.ffn,
        sh.heads * sh.head_dim,
        sh.kv_heads * sh.head_dim,
    );
    let (mut at, mut moves) = (0u64, Vec::new());
    for l in &mut sh.layers {
        let qkv = l.wq.dtype == l.wk.dtype && l.wk.dtype == l.wv.dtype;
        place(&mut l.wq, true, &mut at, &mut moves)?;
        place(&mut l.wk, !qkv, &mut at, &mut moves)?;
        place(&mut l.wv, !qkv, &mut at, &mut moves)?;
        let gate_up = l.gate.dtype == l.up.dtype;
        place(&mut l.gate, true, &mut at, &mut moves)?;
        place(&mut l.up, !gate_up, &mut at, &mut moves)?;
        let fused = |w: &W, rows: i64| W {
            off: w.off,
            dtype: w.dtype,
            shape: [rows, d],
            ndim: 2,
        };
        l.qkv = qkv.then(|| fused(&l.wq, qd + 2 * kvd));
        l.kv = qkv.then(|| fused(&l.wk, 2 * kvd));
        l.gate_up = gate_up.then(|| fused(&l.gate, 2 * ffn));
        for w in [
            &mut l.attn_norm,
            &mut l.wo,
            &mut l.q_norm,
            &mut l.k_norm,
            &mut l.ffn_norm,
            &mut l.down,
        ] {
            place(w, true, &mut at, &mut moves)?;
        }
    }
    for w in [&mut sh.fc, &mut sh.hidden_norm, &mut sh.out_norm] {
        place(w, true, &mut at, &mut moves)?;
    }
    if let Some(v) = &mut sh.v2 {
        for [(b0, p0), (b1, p1)] in &mut v.convs {
            for w in [b0, p0, b1, p1] {
                place(w, true, &mut at, &mut moves)?;
            }
        }
        place(&mut v.selector, true, &mut at, &mut moves)?;
        if let Some(m) = &mut v.mask {
            place(m, true, &mut at, &mut moves)?;
        }
    }
    // Every move reads inside the device's part of the file.
    let inside =
        |&(from, _, bytes): &(u64, u64, u64)| from.checked_add(bytes).is_some_and(|e| e <= sh.data);
    (at <= sh.data && moves.iter().all(inside)).then_some((sh, moves))
}

/// `sh` (a [`fuse_layout`]'s) with the projections the dense planes kernels take as planes
/// (LARCH_DRAFT_PLANES), and their spans by device place for the upload to repack: each layer's
/// q, k, v, output, gate, up and down, `fc`, and DFlash2's dynamic-conv projections and selector,
/// where a matrix of a format with planes, its rows whole 64-row tiles and its inputs whole
/// 256s (as [`crate::planes::converts_dense`] takes the target's). A fused group (q, k and v, and
/// gate and up) converts all or none, as its views read one dtype. Every projection the passes
/// read goes through `mm` or `mmvq`, both of which take planes. None past u64.
fn to_planes(sh: &DraftShape) -> Option<(DraftShape, Vec<crate::planes::Span>)> {
    use crate::planes::{Span, TILE_ROWS, planes};
    let takes = |w: &W| {
        w.ndim == 2
            && planes(w.dtype).is_some()
            && w.shape[0] > 0
            && (w.shape[0] as u64).is_multiple_of(TILE_ROWS)
            && (w.shape[1] as u64).is_multiple_of(256)
    };
    let convert = |w: &mut W, spans: &mut Vec<Span>| -> Option<()> {
        let (rows, k) = (
            u64::try_from(w.shape[0]).ok()?,
            u64::try_from(w.shape[1]).ok()?,
        );
        let tile = w.dtype.checked_bytes(k)?.checked_mul(TILE_ROWS)?;
        let bytes = tile.checked_mul(rows / TILE_ROWS)?;
        spans.push(Span {
            off: w.off,
            bytes,
            tile,
            native: w.dtype,
            k,
        });
        w.dtype = planes(w.dtype)?;
        Some(())
    };
    let (mut sh, mut spans) = (sh.clone(), Vec::new());
    for l in &mut sh.layers {
        if l.qkv.is_none() || [l.wq, l.wk, l.wv].iter().all(takes) {
            for w in [&mut l.wq, &mut l.wk, &mut l.wv] {
                if takes(w) {
                    convert(w, &mut spans)?;
                }
            }
        }
        if l.gate_up.is_none() || [l.gate, l.up].iter().all(takes) {
            for w in [&mut l.gate, &mut l.up] {
                if takes(w) {
                    convert(w, &mut spans)?;
                }
            }
        }
        for w in [&mut l.wo, &mut l.down] {
            if takes(w) {
                convert(w, &mut spans)?;
            }
        }
        let (q, k, g) = (l.wq.dtype, l.wk.dtype, l.gate.dtype);
        for (view, dtype) in [(&mut l.qkv, q), (&mut l.kv, k), (&mut l.gate_up, g)] {
            if let Some(v) = view {
                v.dtype = dtype;
            }
        }
    }
    if takes(&sh.fc) {
        convert(&mut sh.fc, &mut spans)?;
    }
    if let Some(v) = &mut sh.v2 {
        for [(_, a), (_, f)] in &mut v.convs {
            for w in [a, f] {
                if takes(w) {
                    convert(w, &mut spans)?;
                }
            }
        }
        if takes(&v.selector) {
            convert(&mut v.selector, &mut spans)?;
        }
    }
    Some((sh, spans))
}

impl Scratch {
    /// Each buffer's bytes, in field order.
    fn sizes(sh: &DraftShape, rows: i64) -> [u64; 21] {
        let (d, ffn, taps) = (sh.d, sh.ffn, sh.target_layers.len() as i64);
        let (qd, kvd) = (sh.heads * sh.head_dim, sh.kv_heads * sh.head_dim);
        let buf = |t: DType, cols: i64| t.bytes((rows * cols) as u64);
        let (f16, f32) = (DType::F16, DType::F32);
        let rank = sh.v2.as_ref().map_or(0, |v| v.rank);
        [
            buf(f32, d),
            buf(f16, d),
            // q, or LARCH_DRAFT_FUSE's q, k and v (and the context's k and v) side by side.
            buf(f16, qd + 2 * kvd),
            buf(f16, kvd),
            buf(f16, kvd),
            buf(f16, qd),
            buf(f16, d),
            // gate, or LARCH_DRAFT_FUSE's gate and up side by side.
            buf(f16, 2 * ffn),
            buf(f16, ffn),
            buf(f16, ffn),
            buf(f32, taps * d),
            buf(f16, taps * d),
            buf(f32, d),
            buf(f32, sh.vocab),
            // sample_prep's values, ids and LSE, then LARCH_DRAFT_ONE_SYNC's selector rows.
            buf(f32, 129 + rank),
            buf(DType::I32, taps + 8),
            f32.bytes((taps * d) as u64),
            buf(DType::I32, i64::from(window_pages(sh.window))),
            sh.v2.as_ref().map_or(0, |v| buf(f32, 4 * d / v.group)),
            sh.v2.as_ref().map_or(0, |v| buf(f32, v.rank)),
            DType::I32.bytes(rows as u64),
        ]
    }
}

/// A loaded DFlash drafter: its weights and one set of activations; the sequences' context is in
/// their [`DraftCache`]s.
pub struct DflashDrafter {
    weights: Buffer,
    sh: DraftShape,
    sc: Scratch,
    v2: Option<V2Host>,
    /// Rows its activations hold for the blocks it was loaded for ([`rows_for`]).
    cap: i64,
    /// The backend refused a block's `larch_attn` span (a window or a mask): its rows attend as
    /// decode rows from then on.
    rows_attend: AtomicBool,
    /// The backend refused `fused_attn_in` (LARCH_DRAFT_ATTN_IN): the five ops run from then on.
    attn_in_refused: AtomicBool,
    /// The backend refused `draft_conv_blocks`: each ask's conv stages take their own calls.
    conv_blocks_refused: AtomicBool,
    /// The caches it makes keep normed f16 context rows ([`Self::set_ring_f16`]).
    ring16: bool,
    /// Observe and a ring's rebuild take passes of its activations' rows ([`Self::set_observe_wide`]).
    wide: bool,
}

/// Rows of `blocks` blocks' activations, one block at least: [`ROWS`] a block, or under
/// [`scratch_block`] the drafter's own `block` rows a block, at least [`ROWS`].
fn rows_for(block: u32, blocks: u32) -> i64 {
    held_rows(block, blocks, scratch_block())
}

/// [`rows_for`], with [`scratch_block`] as `own`.
fn held_rows(block: u32, blocks: u32, own: bool) -> i64 {
    let blocks = i64::from(blocks.max(1));
    match own {
        true => (i64::from(block) * blocks).max(ROWS),
        false => ROWS * blocks,
    }
}

/// A proposal's guesses and the drafter's chance of each.
pub type Proposal = (Vec<u32>, Vec<f32>);

/// One sequence's part of a [`DflashDrafter::propose_many`]: its cache, its anchor (the token at
/// position `cache.len()`) and the tokens before it, and the guesses it wants.
#[derive(Clone, Copy)]
pub struct Ask<'a> {
    pub cache: &'a DraftCache,
    pub anchor: u32,
    pub before: &'a [u32],
    pub n: u32,
}

impl DflashDrafter {
    /// Loads a drafter GGUF onto `dev`, with activations for one block. Refused where `dev` cannot
    /// run a first pass of it, so a caller that can do without a drafter still can.
    pub fn load(path: &Path, dev: &Device, s: &Stream) -> Result<DflashDrafter, LoadError> {
        Self::load_for(path, dev, s, 1)
    }

    /// [`DflashDrafter::load`] with activations for `blocks` blocks of [`ROWS`] rows, so one
    /// [`DflashDrafter::propose_many`] drafts for at least that many sequences (more when the
    /// drafter's block is shorter than [`ROWS`]); under [`scratch_block`], blocks of the drafter's
    /// own rows (at least [`ROWS`] in all), so one pass drafts for that many.
    pub fn load_for(
        path: &Path,
        dev: &Device,
        s: &Stream,
        blocks: u32,
    ) -> Result<DflashDrafter, LoadError> {
        let (mut f, mut sh) = open(path)?;
        let cap = rows_for(sh.block, blocks);
        let data = sh.data;

        // ponytail: uploaded, not wrapped as the target is on Metal; wrap it if the drafter's
        // load time or its second copy in host memory shows.
        let alloc = |b: u64| Buffer::alloc(dev, b.max(1)).map_err(|e| fit_err(dev, b, e));
        let weights = alloc(data)?;
        let fused = match draft_fuse() {
            true => fuse_layout(&sh),
            false => None,
        };
        match fused {
            // Each weight from its place in the file to its place in the fused layout, a planes
            // projection's (LARCH_DRAFT_PLANES) rewritten on the way.
            Some((laid, mut moves)) => {
                sh = laid;
                let mut spans = Vec::new();
                let props = dev.props().map_err(backend)?;
                // Metal on Apple GPU family 10 only, as the target's planes: no other backend has the kernels.
                if draft_planes()
                    && props.backend == larch_kernels::Backend::Metal
                    && props.arch_code >= crate::planes::APPLE10
                    && !crate::exact_checks(props.backend)
                    && crate::planes::dense_runs(dev, s).map_err(backend)?
                    && let Some((planes, at)) = to_planes(&sh)
                {
                    (sh, spans) = (planes, at);
                }
                moves.sort_unstable_by_key(|m| m.0);
                let most = moves.iter().map(|m| m.2).max().unwrap_or(0);
                let mut staging = vec![0u8; most as usize];
                for (from, to, bytes) in moves {
                    let c = &mut staging[..bytes as usize];
                    f.seek(SeekFrom::Start(sh.data_offset + from))
                        .and_then(|_| f.read_exact(c))
                        .map_err(|_| LoadError::Io)?;
                    if let Some(p) = spans.iter().find(|p| p.off == to) {
                        if p.bytes != bytes {
                            return Err(LoadError::BadGguf(code::TENSOR, sh.data_offset + from));
                        }
                        crate::planes::repack_threads(p, c).map_err(backend)?;
                    }
                    s.upload(&weights, to, c).map_err(backend)?;
                }
            }
            None => {
                f.seek(SeekFrom::Start(sh.data_offset))
                    .map_err(|_| LoadError::Io)?;
                let mut staging = vec![0u8; CHUNK.min(data as usize)];
                for at in (0..data).step_by(CHUNK) {
                    let c = &mut staging[..CHUNK.min((data - at) as usize)];
                    f.read_exact(c).map_err(|_| LoadError::Io)?;
                    s.upload(&weights, at, c).map_err(backend)?;
                }
            }
        }

        let [
            x,
            h,
            q,
            k,
            v,
            attn,
            t,
            gate,
            up,
            act,
            cat,
            cat16,
            ctx,
            logits,
            top,
            aux,
            ones,
            window_table,
            dynw,
            sel,
            iota,
        ] = Scratch::sizes(&sh, cap).map(alloc);
        let sc = Scratch {
            x: x?,
            h: h?,
            q: q?,
            k: k?,
            v: v?,
            attn: attn?,
            t: t?,
            gate: gate?,
            up: up?,
            act: act?,
            cat: cat?,
            cat16: cat16?,
            ctx: ctx?,
            logits: logits?,
            top: top?,
            aux: aux?,
            ones: ones?,
            window_table: window_table?,
            dynw: dynw?,
            sel: sel?,
            iota: iota?,
        };
        let n = sh.target_layers.len() * sh.d as usize;
        s.upload(&sc.ones, 0, &vec![1f32; n]).map_err(backend)?;
        let iota: Vec<i32> = (0..cap as i32).collect();
        s.upload(&sc.iota, 0, &iota).map_err(backend)?;
        let v2 = match &sh.v2 {
            None => None,
            Some(v) => {
                let mut read = |(off, bytes): (u64, u64)| -> Result<Vec<u8>, LoadError> {
                    let mut b = vec![0u8; bytes as usize];
                    f.seek(SeekFrom::Start(sh.data_offset + off))
                        .and_then(|_| f.read_exact(&mut b))
                        .map_err(|_| LoadError::Io)?;
                    Ok(b)
                };
                Some(V2Host {
                    pred: read(v.pred)?,
                    succ: read(v.succ)?,
                })
            }
        };
        let mut drafter = DflashDrafter {
            weights,
            sh,
            sc,
            v2,
            cap,
            rows_attend: AtomicBool::new(false),
            attn_in_refused: AtomicBool::new(false),
            conv_blocks_refused: AtomicBool::new(false),
            ring16: ring_f16(),
            wide: observe_wide(),
        };
        drafter.first_pass(dev, s).map_err(backend)?;
        Ok(drafter)
    }

    /// Observes a row of ones and proposes a block after it, so that a drafter this device cannot
    /// run (a weight format its kernels lack, weights whose sums are not numbers) is refused at its
    /// load: at a request's first guess the same error is the engine's. The target's embedding and
    /// head are not here yet: a Q8_0 tile of rows, every value 2^-7, stands in for both. The tile
    /// and a cache of a page's window go when it returns.
    fn first_pass(&mut self, dev: &Device, s: &Stream) -> Result<(), KError> {
        let whole = self.sh.clone();
        self.sh.vocab = whole.vocab.min(VOCAB_TILE);
        self.sh.mask_token = 0;
        self.sh.window = whole.window.min(PAGE);
        let (vocab, d) = (self.sh.vocab, self.sh.d);
        let ran = (|| {
            let block = [&[0u8, 0x20][..], &[1; 32]].concat();
            let rows = block.repeat((vocab * d / 32) as usize);
            let tile = Buffer::alloc(dev, rows.len() as u64)?;
            s.upload(&tile, 0, &rows)?;
            let tile = Tensor::new(&tile, 0, DType::Q8_0, &[vocab, d])?;
            let taps = [self.sh.target_layers.len() as i64, d];
            let taps = Tensor::new(&self.sc.ones, 0, DType::F32, &taps)?;
            let mut c = self.cache(dev, s, 1)?;
            self.observe(s, &mut c, &taps, 0..1)?;
            self.propose(s, &c, &tile, &tile, 0, &[], self.sh.block - 1)
        })();
        self.sh = whole;
        // The CPU reference refuses a NaN logit, a GPU's guesses have it as their chance.
        match ran?.1.iter().all(|p| p.is_finite()) {
            true => Ok(()),
            false => Err(KError::InvalidArg),
        }
    }

    /// Whether the ring caches it makes from now on ([`Self::caches`]) keep each position's
    /// context row as the K and V projections read it, f16 through `hidden_norm`, rather than fc's
    /// f32 output: half the bytes a seat and a parked session's context, and a rebuild that projects
    /// those rows again with no norm, the K and V the live pass wrote. A load takes [`ring_f16`];
    /// caches made before keep their own rows.
    pub fn set_ring_f16(&mut self, on: bool) {
        self.ring16 = on;
    }

    /// Whether [`Self::observe_caches`] and a ring's rebuild ([`DraftCache::restore`],
    /// [`DraftCache::truncate`]) run in passes of its activations' rows, up to the matrix tile's 128
    /// ([`Self::pass_rows`]), rather than [`ROWS`], each projection of a pass in one quant_gemm call
    /// where the draft pass's would take it. The same rows reach the same caches: on the CPU bit for
    /// bit, on Metal through the tile's sums rather than mmvq's. A load takes [`observe_wide`].
    pub fn set_observe_wide(&mut self, on: bool) {
        self.wide = on;
    }

    /// The rows an observe or rebuild pass into `c` takes: [`ROWS`], or under
    /// [`Self::set_observe_wide`] the activations' rows up to [`METAL_MATRIX_ROWS`]. At most `c`'s
    /// slots: kv_write takes each slot once a call, and a short window's ring has fewer than a
    /// wide pass's rows.
    fn pass_rows(&self, c: &DraftCache) -> i64 {
        let rows = match self.wide {
            true => self.cap.min(METAL_MATRIX_ROWS),
            false => ROWS,
        };
        rows.min(i64::from(c.pages * PAGE))
    }

    /// A context projection (fc, or a layer's K and V) of `x`'s rows into `out`: one mmvq call up
    /// to [`ROWS`] rows; past them (a [`Self::set_observe_wide`] pass) one quant_gemm call where the
    /// draft pass's would take it ([`draft_matrix`], [`metal_matrix_rows`]), else mmvq runs of ROWS.
    fn ctx_mm(&self, s: &Stream, w: &Tensor, x: &Tensor, out: &Tensor) -> Result<(), KError> {
        let n = x.shape()[0];
        if n <= ROWS {
            return ops::mmvq(s, w, x, None, out);
        }
        let props = s.device().props()?;
        if draft_matrix() && metal_matrix_rows(props.backend, props.arch_code, n) {
            match ops::quant_gemm(s, w, x, None, out) {
                Err(KError::Unsupported) => {}
                r => return r,
            }
        }
        for at in (0..n).step_by(ROWS as usize) {
            let m = ROWS.min(n - at);
            ops::mmvq(s, w, &x.rows(at, m)?, None, &out.rows(at, m)?)?;
        }
        Ok(())
    }

    /// The K and V pages of the caches it makes from now on ([`DraftShape::set_kv_dtype`]):
    /// q8_0 takes 136 bytes a head row of 128 in place of f16's 256. Caches made before keep
    /// their own pages.
    pub fn set_kv_dtype(&mut self, kv: DType) {
        self.sh.set_kv_dtype(kv);
    }

    /// The target layers whose output residuals [`DflashDrafter::observe`] takes, in its order: the
    /// engine's [`crate::Taps::layers`].
    pub fn target_layers(&self) -> &[u16] {
        &self.sh.target_layers
    }

    /// Whether it drafts for a target of config `c`: the same width and vocabulary, and target
    /// layers it has.
    pub fn fits(&self, c: &crate::ModelConfig) -> bool {
        self.sh.fits(c)
    }

    /// Rows of a full block: the anchor and `block - 1` guesses.
    pub fn block(&self) -> u32 {
        self.sh.block
    }

    /// Whether it grows draft trees ([`DflashDrafter::propose_tree`]): a DFlash2 drafter, whose
    /// tree may hold more rows than its block (its depth is the block's).
    pub fn grows_trees(&self) -> bool {
        self.sh.v2.is_some() && self.v2.is_some()
    }

    /// What its header says.
    pub fn shape(&self) -> &DraftShape {
        &self.sh
    }

    /// An empty cache for up to `max_positions` observed positions.
    pub fn cache(
        &self,
        dev: &Device,
        s: &Stream,
        max_positions: u32,
    ) -> Result<DraftCache, KError> {
        let mut one = self.caches(dev, s, max_positions, 1)?;
        one.pop().ok_or(KError::InvalidArg)
    }

    /// `n` empty caches for up to `max_positions` observed positions each, their pages in one store,
    /// so a pass that drafts several of them attends over all their blocks in one call a layer (as
    /// the same bytes in `n` caches of their own; `InvalidArg` for none).
    pub fn caches(
        &self,
        dev: &Device,
        s: &Stream,
        max_positions: u32,
        n: u32,
    ) -> Result<Vec<DraftCache>, KError> {
        max_positions
            .checked_add(self.sh.block)
            .ok_or(KError::InvalidArg)?;
        if n == 0 {
            return Err(KError::InvalidArg);
        }
        let (pages, ring) = (self.sh.cache_pages(max_positions), self.sh.ring());
        let all = pages.checked_mul(n).ok_or(KError::InvalidArg)?;
        let bytes = self.sh.cache_bytes_per_position() / 2 * u64::from(all) * u64::from(PAGE);
        let cols = window_pages(self.sh.window).min(pages);
        let store = Arc::new(Mutex::new(DraftStore {
            k: Buffer::alloc(dev, bytes)?,
            v: Buffer::alloc(dev, bytes)?,
            dtype: self.sh.kv,
            pages: all,
            spans: Buffer::alloc(dev, 4 * u64::from(n) * u64::from(pages))?,
            windows: Buffer::alloc(dev, 4 * u64::from(n) * u64::from(cols.max(1)))?,
        }));
        let ctx_slots = if ring { self.sh.ctx_slots() } else { 0 };
        (0..n)
            .map(|i| {
                let base = i * pages;
                let ctx = match ring {
                    true => Some(Buffer::alloc(dev, self.sh.context_bytes_for(self.ring16))?),
                    false => None,
                };
                let table = Buffer::alloc(dev, 4 * ROWS as u64 * u64::from(pages))?;
                let ids: Vec<i32> = (0..ROWS)
                    .flat_map(|_| (base..base + pages).map(|p| p as i32))
                    .collect();
                s.upload(&table, 0, &ids)?;
                Ok(DraftCache {
                    store: store.clone(),
                    base,
                    table,
                    pages,
                    len: 0,
                    ring,
                    need: self.sh.window + self.sh.block + PAGE,
                    block: self.sh.block,
                    ctx,
                    ctx_slots,
                    ring16: self.ring16,
                    kv_from: 0,
                    ctx_from: 0,
                    rebuild: None,
                })
            })
            .collect()
    }

    fn t(&self, w: W) -> Result<Tensor<'_>, KError> {
        Tensor::new(&self.weights, w.off, w.dtype, &w.shape[..w.ndim])
    }

    /// `c`'s K/V pool: its store, which `held` holds (`InvalidArg` if not).
    fn pool<'a>(&self, held: &'a Held<'_>, c: &DraftCache) -> Result<KvPool<'a>, KError> {
        let (_, st) = (held.iter())
            .find(|(st, _)| Arc::ptr_eq(st, &c.store))
            .ok_or(KError::InvalidArg)?;
        Ok(KvPool {
            k: &st.k,
            v: &st.v,
            n_blocks: st.pages,
            block_tokens: PAGE,
            n_layers: self.sh.layers.len() as u32,
            n_kv_heads: self.sh.kv_heads as u32,
            head_dim: self.sh.head_dim as u32,
            dtype: st.dtype,
        })
    }

    fn rope(&self) -> ops::RopeParams<'static> {
        ops::RopeParams {
            n_dims: self.sh.head_dim as u32,
            neox: true,
            n_ctx_orig: 0,
            freq_base: self.sh.rope_base,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            freq_factors: None,
        }
    }

    /// The first page a sliding layer's row reads once it has seen `seen` positions: the page
    /// that holds its window's first position.
    // ponytail: up to PAGE - 1 positions more than z-lab's window, as attn_decode reads whole
    // pages; a windowed attn_decode (CUDA's larch_attn refuses windows) if a long context's hit
    // rate shows it.
    fn window_page(&self, seen: u32) -> u32 {
        match self.sh.window {
            0 => 0,
            w => seen.saturating_sub(w) / PAGE,
        }
    }

    /// Uploads a call's i32 inputs: `ids` at 0, then for each part (a cache, its first position
    /// `at` and its rows), part after part, its rows' positions from `at`; then each row's attended
    /// length (the context and the whole block); then a sliding layer's (its own position's window
    /// from [`Self::window_page`] and the block rows up to itself, or DFlash2's whole block); then
    /// each row's slot in its cache; then each row's span mask (every row of its block). Then for
    /// each part its span's start in a full layer (`at`) and in a sliding layer (`at` past
    /// [`Self::span_page`]), and its rows. Returns (positions, lengths, sliding lengths, slots,
    /// masks), each of every part's rows, and (starts, sliding starts, rows), each of every part.
    fn aux(
        &self,
        s: &Stream,
        ids: &[i32],
        parts: &[(&DraftCache, u32, i64)],
    ) -> Result<[Tensor<'_>; 8], KError> {
        let taps = self.sh.target_layers.len() as i64;
        let mut v = ids.to_vec();
        v.resize((self.cap * taps) as usize, 0);
        let ends = || parts.iter().map(|&(_, at, rows)| (at, at + rows as u32));
        for (at, end) in ends() {
            v.extend((at..end).map(|p| p as i32));
        }
        for (at, end) in ends() {
            v.extend(std::iter::repeat_n(end as i32, (end - at) as usize));
        }
        let bidir = self.sh.v2.is_some();
        for (at, end) in ends() {
            let seen = (at + 1..=end).map(|n| (if bidir { end } else { n }, n));
            v.extend(seen.map(|(len, n)| (len - self.window_page(n) * PAGE) as i32));
        }
        for &(c, at, rows) in parts {
            let slots = c.pages * PAGE;
            let p = at..at + rows as u32;
            let base = c.base * PAGE;
            v.extend(p.map(|p| (base + if c.ring { p % slots } else { p }) as i32));
        }
        for &(_, _, rows) in parts {
            // A block's rows (at most ROWS) as bits; a wide observe's longer runs read no mask.
            let all = ((1u64 << rows.min(32) as u32) - 1) as i32;
            v.extend(std::iter::repeat_n(all, rows as usize));
        }
        v.extend(parts.iter().map(|&(_, at, _)| at as i32));
        v.extend(
            parts
                .iter()
                .map(|&(_, at, _)| (at - self.span_page(at) * PAGE) as i32),
        );
        v.extend(parts.iter().map(|&(_, _, rows)| rows as i32));
        s.upload(&self.sc.aux, 0, &v)?;
        let rows: i64 = parts.iter().map(|p| p.2).sum();
        let n = parts.len() as i64;
        let i32 = |off: i64, n: i64| Tensor::new(&self.sc.aux, 4 * off as u64, DType::I32, &[n]);
        let p = self.cap * taps;
        let q = p + 5 * rows;
        Ok([
            i32(p, rows)?,
            i32(p + rows, rows)?,
            i32(p + 2 * rows, rows)?,
            i32(p + 3 * rows, rows)?,
            i32(p + 4 * rows, rows)?,
            i32(q, n)?,
            i32(q + n, n)?,
            i32(q + 2 * n, n)?,
        ])
    }

    /// The first page a block's span reads in a sliding layer from position `at`: its first row's
    /// window page, the earliest of its rows' ([`Self::window_table`] of one row).
    fn span_page(&self, at: u32) -> u32 {
        self.window_page(at + 1)
    }

    /// Row `r` (from 1) of a sliding layer's block table for a block from `c.len()`: the store's
    /// pages from its [`Self::window_page`], as many as the window or the cache holds.
    fn window_ids(&self, c: &DraftCache, r: u32) -> Vec<i32> {
        let cols = window_pages(self.sh.window).min(c.pages);
        let first = self.window_page(c.len + r);
        (first..first + cols)
            .map(|p| match c.ring {
                true => (c.base + p % c.pages) as i32,
                false => (c.base + p.min(c.pages - 1)) as i32,
            })
            .collect()
    }

    /// A sliding layer's block table for a block of `rows` rows from `c.len()`: row r from its
    /// [`Self::window_page`], as wide as the window or the cache; in the scratch from row `at`.
    fn window_table(
        &self,
        s: &Stream,
        c: &DraftCache,
        rows: i64,
        at: i64,
    ) -> Result<Tensor<'_>, KError> {
        let cols = window_pages(self.sh.window).min(c.pages);
        let table: Vec<i32> = (1..=rows as u32)
            .flat_map(|r| self.window_ids(c, r))
            .collect();
        let off = 4 * (at * i64::from(window_pages(self.sh.window))) as u64;
        s.upload(&self.sc.window_table, off, &table)?;
        Tensor::new(
            &self.sc.window_table,
            off,
            DType::I32,
            &[rows, i64::from(cols)],
        )
    }

    /// Appends rows `rows` of `taps` to `c`: f32 `[taps * n, d]` laid out as [`crate::Taps::out`]
    /// writes the [`DflashDrafter::target_layers`] (block k = layer k's `n` rows), for the positions
    /// from `c.len()` on, each a token the target ran and the sequence keeps. One step's taps of
    /// several sequences feed each one's cache by its own rows.
    pub fn observe(
        &self,
        s: &Stream,
        c: &mut DraftCache,
        taps: &Tensor,
        rows: Range<u32>,
    ) -> Result<(), KError> {
        if rows.start > rows.end {
            return Err(KError::InvalidArg);
        }
        self.observe_rows(s, c, taps, &rows.collect::<Vec<_>>())
    }

    /// [`DflashDrafter::observe`] of the tap rows `rows`, in order: a draft tree's kept branch,
    /// whose rows need not be consecutive.
    pub fn observe_rows(
        &self,
        s: &Stream,
        c: &mut DraftCache,
        taps: &Tensor,
        rows: &[u32],
    ) -> Result<(), KError> {
        self.observe_caches(s, std::slice::from_mut(c), taps, &[(0, rows)])
    }

    /// [`DflashDrafter::observe_rows`] of several caches from one step's taps: each `(i, rows)` of
    /// `parts` feeds `caches[i]` (at most once) its tap rows `rows`, in order. Their rows run together,
    /// up to `ROWS` a pass ([`Self::pass_rows`]), so fc and each layer's K/V projection read their weights once for every
    /// cache's rows of a pass, not once a cache (Splash projects all its lanes' context rows at once).
    /// `InvalidArg`, before anything runs, for a cache named twice or past `caches`, a row past the
    /// taps or a cache that cannot hold its rows.
    pub fn observe_caches(
        &self,
        s: &Stream,
        caches: &mut [DraftCache],
        taps: &Tensor,
        parts: &[(usize, &[u32])],
    ) -> Result<(), KError> {
        let k = self.sh.target_layers.len() as i64;
        let n = taps.shape()[0] / k;
        if taps.dtype() != DType::F32 || taps.shape() != [n * k, self.sh.d] {
            return Err(KError::InvalidArg);
        }
        let mut named = vec![false; caches.len()];
        for &(i, rows) in parts {
            let c = caches.get(i).ok_or(KError::InvalidArg)?;
            let take = u32::try_from(rows.len()).map_err(|_| KError::InvalidArg)?;
            let fits = rows.iter().all(|&r| i64::from(r) < n)
                && (c.ring || c.len + take + self.sh.block <= c.pages * PAGE);
            if std::mem::replace(&mut named[i], true) || !fits {
                return Err(KError::InvalidArg);
            }
        }
        match draft_observe_together() {
            true => self.observe_parts(s, caches, taps, parts),
            false => (parts.iter()).try_for_each(|&p| self.observe_parts(s, caches, taps, &[p])),
        }
    }

    /// [`DflashDrafter::observe_caches`] of `parts`, which it checked.
    fn observe_parts(
        &self,
        s: &Stream,
        caches: &mut [DraftCache],
        taps: &Tensor,
        parts: &[(usize, &[u32])],
    ) -> Result<(), KError> {
        let k = self.sh.target_layers.len() as i64;
        let (d, eps) = (self.sh.d, self.sh.eps);
        let n = taps.shape()[0] / k;
        for &(i, _) in parts {
            self.rebuild(s, &mut caches[i])?;
        }
        let (sc, rope) = (&self.sc, self.rope());
        // Every part's rows in order, as (part, its row's index among the part's rows).
        let all: Vec<(usize, u32)> = (parts.iter().enumerate())
            .flat_map(|(p, &(_, rows))| (0..rows.len() as u32).map(move |r| (p, r)))
            .collect();
        // Passes of ROWS re-read fc, k and v (~130 MB on an 8B drafter) every 16 rows of a prefill
        // chunk; wide ones ([`Self::set_observe_wide`]) every 128 (the activations' rows at 8 seats).
        let most = parts.iter().map(|&(i, _)| self.pass_rows(&caches[i])).min();
        for pass in all.chunks(most.unwrap_or(ROWS) as usize) {
            let m = pass.len() as i64;
            // The pass's runs of one part's rows: (part, the run's first row among the part's, rows).
            let mut runs: Vec<(usize, u32, i64)> = Vec::new();
            for &(p, r) in pass {
                match runs.last_mut() {
                    Some(run) if run.0 == p => run.2 += 1,
                    _ => runs.push((p, r, 1)),
                }
            }
            // Row r, block j of the gather: tap j of the pass's row r, so `cat` is [m, taps * d].
            let ids: Vec<i32> = (pass.iter())
                .flat_map(|&(p, r)| {
                    let row = i64::from(parts[p].1[r as usize]);
                    (0..k).map(move |j| (j * n + row) as i32)
                })
                .collect();
            let cs = &*caches;
            let at: Vec<(&DraftCache, u32, i64)> = (runs.iter())
                .map(|&(p, r, len)| {
                    let c = &cs[parts[p].0];
                    (c, c.len + r, len)
                })
                .collect();
            let [pos, _, _, slots, ..] = self.aux(s, &ids, &at)?;
            let gather = Tensor::new(&sc.aux, 0, DType::I32, &[m * k])?;
            let cat = Tensor::new(&sc.cat, 0, DType::F32, &[m * k, d])?;
            ops::embed(s, taps, &gather, &cat)?;
            // mmvq reads f16 and no op narrows f32 but a norm: `hidden_norm` after fc is blind to
            // the row's scale, so normalising each concatenated row first changes only its eps.
            let cat16 = Tensor::new(&sc.cat16, 0, DType::F16, &[m, k * d])?;
            let ones = Tensor::new(&sc.ones, 0, DType::F32, &[k * d])?;
            ops::rmsnorm(s, &cat.reshape(&[m, k * d])?, &ones, eps, &cat16)?;
            let ctx = Tensor::new(&sc.ctx, 0, DType::F32, &[m, d])?;
            self.ctx_mm(s, &self.t(self.sh.fc)?, &cat16, &ctx)?;
            let hc = self.normed(s, &ctx)?;
            let held = hold(at.iter().map(|&(c, ..)| c));
            let mut writes = Vec::with_capacity(at.len());
            let mut row = 0;
            for &(c, from, len) in &at {
                self.keep_ctx(s, c, from, &ctx.rows(row, len)?)?;
                writes.push((self.pool(&held, c)?, row, len));
                row += len;
            }
            self.context_kv(s, &writes, &rope, &hc, &pos, &slots)?;
        }
        for &(i, rows) in parts {
            caches[i].grow(rows.len() as u32);
        }
        Ok(())
    }

    /// The context rows `ctx` (f32 `[m, d]`, fc's output) as the K and V projections read them:
    /// f16 through `hidden_norm`, in the activations' `h`.
    fn normed(&self, s: &Stream, ctx: &Tensor) -> Result<Tensor<'_>, KError> {
        let hc = Tensor::new(&self.sc.h, 0, DType::F16, &[ctx.shape()[0], self.sh.d])?;
        ops::rmsnorm(s, ctx, &self.t(self.sh.hidden_norm)?, self.sh.eps, &hc)?;
        Ok(hc)
    }

    /// Every draft layer's K and V of the normed context rows `hc` (f16 `[m, d]`:
    /// [`Self::normed`]) at positions `pos`, into its caches' `slots`: each `(pool, at, rows)` of
    /// `writes` takes `rows` rows from row `at`.
    fn context_kv(
        &self,
        s: &Stream,
        writes: &[(KvPool, i64, i64)],
        rope: &ops::RopeParams,
        hc: &Tensor,
        pos: &Tensor,
        slots: &Tensor,
    ) -> Result<(), KError> {
        let (sc, hd, eps) = (&self.sc, self.sh.head_dim, self.sh.eps);
        let m = hc.shape()[0];
        let nkv = self.sh.kv_heads;
        let kk = Tensor::new(&sc.k, 0, DType::F16, &[m, nkv, hd])?;
        let vv = Tensor::new(&sc.v, 0, DType::F16, &[m, nkv, hd])?;
        // LARCH_DRAFT_FUSE's k and v: views of one projection's rows, side by side (Splash's
        // context K/V rows of its fused QKV).
        let kv = Tensor::new(&sc.q, 0, DType::F16, &[m, 2 * nkv * hd])?;
        let (fk, fv) = (
            kv.cols(0, nkv * hd)?.heads(nkv)?,
            kv.cols(nkv * hd, nkv * hd)?.heads(nkv)?,
        );
        for (i, l) in self.sh.layers.iter().enumerate() {
            let (kk, vv) = match l.kv {
                Some(wkv) => {
                    self.ctx_mm(s, &self.t(wkv)?, hc, &kv)?;
                    (&fk, &fv)
                }
                None => {
                    self.ctx_mm(s, &self.t(l.wk)?, hc, &flat(&kk)?)?;
                    self.ctx_mm(s, &self.t(l.wv)?, hc, &flat(&vv)?)?;
                    (&kk, &vv)
                }
            };
            ops::qk_norm(s, kk, &self.t(l.k_norm)?, eps)?;
            ops::rope(s, kk, pos, rope)?;
            for (pool, at, rows) in writes {
                let (k, v) = (kk.rows(*at, *rows)?, vv.rows(*at, *rows)?);
                ops::kv_write(s, &k, &v, &slots.rows(*at, *rows)?, pool, i as u32)?;
            }
        }
        Ok(())
    }

    /// A ring cache's context rows `ctx` (f32 `[m, d]`) of positions from `at`, into its context
    /// ring, in at most two runs where it wraps: as they are, or in a ring of normed rows
    /// (`ring16`) through `hidden_norm` as [`Self::normed`] gives them, row by row the same sums.
    fn keep_ctx(&self, s: &Stream, c: &DraftCache, at: u32, ctx: &Tensor) -> Result<(), KError> {
        let Some(ring) = &c.ctx else {
            return Ok(());
        };
        let (d, m) = (self.sh.d, ctx.shape()[0] as u32);
        let mut done = 0;
        while done < m {
            let slot = (at + done) % c.ctx_slots;
            let run = (m - done).min(c.ctx_slots - slot);
            let from = ctx.rows(i64::from(done), i64::from(run))?;
            if c.ring16 {
                let out = Tensor::new(
                    ring,
                    2 * d as u64 * u64::from(slot),
                    DType::F16,
                    &[i64::from(run), d],
                )?;
                ops::rmsnorm(s, &from, &self.t(self.sh.hidden_norm)?, self.sh.eps, &out)?;
            } else {
                let ids = Tensor::new(&self.sc.iota, 0, DType::I32, &[i64::from(run)])?;
                let out = Tensor::new(
                    ring,
                    4 * d as u64 * u64::from(slot),
                    DType::F32,
                    &[i64::from(run), d],
                )?;
                ops::embed(s, &from, &ids, &out)?;
            }
            done += run;
        }
        Ok(())
    }

    /// The K and V of the positions a cut back past the ring's own reach left to rebuild
    /// ([`DraftCache::truncate`]), from its context rows.
    fn rebuild(&self, s: &Stream, c: &mut DraftCache) -> Result<(), KError> {
        let Some(lost) = c.rebuild.take() else {
            return Ok(());
        };
        let Some(ring) = &c.ctx else {
            return Ok(());
        };
        let (d, held) = (self.sh.d, hold([&*c]));
        let (pool, rope, pass) = (self.pool(&held, c)?, self.rope(), self.pass_rows(c));
        if c.ring16 {
            // The ring's rows are the projections' input as the live pass normed them: each run of
            // them that does not wrap is projected where it lies.
            let mut p = lost.start;
            while p < lost.end {
                let slot = p % c.ctx_slots;
                let m = (lost.end - p).min(pass as u32).min(c.ctx_slots - slot);
                let ids: Vec<i32> = (slot..slot + m).map(|r| r as i32).collect();
                let [pos, _, _, slots, ..] = self.aux(s, &ids, &[(c, p, i64::from(m))])?;
                let hc = Tensor::new(
                    ring,
                    2 * d as u64 * u64::from(slot),
                    DType::F16,
                    &[i64::from(m), d],
                )?;
                self.context_kv(s, &[(pool, 0, i64::from(m))], &rope, &hc, &pos, &slots)?;
                p += m;
            }
            return Ok(());
        }
        let table = Tensor::new(ring, 0, DType::F32, &[i64::from(c.ctx_slots), d])?;
        for p in lost.clone().step_by(pass as usize) {
            let m = i64::from((lost.end - p).min(pass as u32));
            let ids: Vec<i32> = (0..m as u32)
                .map(|r| ((p + r) % c.ctx_slots) as i32)
                .collect();
            let [pos, _, _, slots, ..] = self.aux(s, &ids, &[(c, p, m)])?;
            let gather = Tensor::new(&self.sc.aux, 0, DType::I32, &[m])?;
            let ctx = Tensor::new(&self.sc.ctx, 0, DType::F32, &[m, d])?;
            ops::embed(s, &table, &gather, &ctx)?;
            let hc = self.normed(s, &ctx)?;
            self.context_kv(s, &[(pool, 0, m)], &rope, &hc, &pos, &slots)?;
        }
        Ok(())
    }

    /// Up to `n` greedy guesses for the tokens after `anchor`, the token at position `c.len()`, and
    /// the draft's softmax chance of each: one block of `n + 1` rows (`n < block`), embedded and
    /// projected with the target's `embed` and `head` ([`crate::Model::embed_and_head`]). `before`,
    /// the sequence's tokens before `anchor` (only its last 63 are read), picks the head's rows
    /// ([`draft_vocab`]). Leaves `c`'s positions as they were.
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &self,
        s: &Stream,
        c: &DraftCache,
        embed: &Tensor,
        head: &Tensor,
        anchor: u32,
        before: &[u32],
        n: u32,
    ) -> Result<Proposal, KError> {
        let ask = Ask {
            cache: c,
            anchor,
            before,
            n,
        };
        let mut out = self.propose_many(s, embed, head, &[ask])?;
        Ok(out.pop().expect("one ask, one answer"))
    }

    /// [`DflashDrafter::propose`] for several sequences, in as few passes as the rows
    /// [`DflashDrafter::load_for`] made room for allow (one, for as many blocks as it was loaded
    /// for): each ask's block after the one before, every layer's weights and the head read once
    /// a pass for all of them. Each block attends to its own cache and its convs see its own rows
    /// only, so an ask's guesses are the ones it gets alone wherever the kernels compute each row
    /// on its own (the CPU's), with one exception: under [`draft_narrow`] (on by default) the head
    /// scores every ask over the widest vocabulary tier any of them needs ([`batch_vocabs`]), as
    /// Splash scores a step's lanes, so an ask beside one that needs a wider tier gets the guesses
    /// it gets alone over that tier, which may differ in a token past its own tier or in their
    /// confidence. Refused as `propose` refuses an ask.
    pub fn propose_many(
        &self,
        s: &Stream,
        embed: &Tensor,
        head: &Tensor,
        asks: &[Ask],
    ) -> Result<Vec<Proposal>, KError> {
        let scores = self.scores(s, embed, head, asks)?;
        Ok((asks.iter().zip(&scores))
            .map(|(a, b)| self.pick(a.anchor, b))
            .collect())
    }

    /// A DFlash2 draft tree of up to `most` rows (the anchor's and `most - 1` guesses) after
    /// `anchor`, from the block [`DflashDrafter::propose`] runs, scored at every position:
    /// Splash's best-first tree ([`tree`]), numbered in preorder with each row's likeliest child
    /// first, so its likeliest path is rows 0, 1, 2, .. as far as it goes. Each guess (rows 1..)
    /// comes with its parent row (0 = the anchor's) and its odds by `model` (its chance never above
    /// its parent's). `Unsupported` for a drafter without DFlash2's selector.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree(
        &self,
        s: &Stream,
        c: &DraftCache,
        embed: &Tensor,
        head: &Tensor,
        anchor: u32,
        before: &[u32],
        most: usize,
        model: &Acceptance,
    ) -> Result<DraftTree, KError> {
        let (Some(v), Some(host)) = (self.sh.v2.as_ref(), self.v2.as_ref()) else {
            return Err(KError::Unsupported);
        };
        let ask = Ask {
            cache: c,
            anchor,
            before,
            n: self.sh.block - 1,
        };
        let b = self.scores(s, embed, head, &[ask])?;
        let b = &b[0];
        let shape = (v.rank as usize, v.top_k);
        let most = most.min(TREE_ROWS);
        let rows = tree(shape, host, anchor, &b.ids, &b.vals, &b.sel, most, model);
        Ok(preorder(&rows))
    }

    /// Each ask's guess, from its scores: DFlash's top candidate a position, DFlash2's
    /// selector chain ([`select`]), with the draft's softmax chance of each.
    fn pick(&self, anchor: u32, b: &BlockScores) -> Proposal {
        let picked: Vec<(u32, f32)> = match self.sh.v2.as_ref().zip(self.v2.as_ref()) {
            None => (0..b.lse.len())
                .map(|r| (b.ids[r * 64] as u32, b.vals[r * 64]))
                .collect(),
            Some((v, host)) => {
                let shape = (v.rank as usize, v.top_k);
                select(shape, host, anchor, &b.ids, &b.vals, &b.sel)
            }
        };
        // The selector may take a candidate below the top one: its chance is its own logit's.
        (picked.into_iter())
            .zip(&b.lse)
            .map(|((id, val), l)| (id, (val - l).exp()))
            .unzip()
    }

    /// Each ask's [`BlockScores`], in as few passes as the load's rows allow.
    fn scores(
        &self,
        s: &Stream,
        embed: &Tensor,
        head: &Tensor,
        asks: &[Ask],
    ) -> Result<Vec<BlockScores>, KError> {
        let mut out = Vec::with_capacity(asks.len());
        let mut rest = asks;
        while !rest.is_empty() {
            // The asks whose rows fit, one at least: a block is at most ROWS rows.
            let mut rows = 0;
            let fit = (rest.iter())
                .take_while(|a| {
                    rows += self.rows_of(a);
                    rows <= self.cap
                })
                .count();
            let (now, later) = rest.split_at(fit.max(1));
            out.extend(self.pass(s, embed, head, now)?);
            rest = later;
        }
        Ok(out)
    }

    /// An ask's rows in a pass: DFlash2 runs its whole block (its rows see each other and its
    /// convs the row before), or under [`asked_rows`] its anchor and the guesses asked as DFlash
    /// runs ([`ask_rows`]).
    fn rows_of(&self, a: &Ask) -> i64 {
        ask_rows(self.sh.block, a.n, self.sh.v2.is_some(), asked_rows())
    }

    /// One pass of [`DflashDrafter::scores`]: refused past the rows it has room for. Its blocks'
    /// rows attend as spans until the backend refuses one; that pass then runs again, and every
    /// later one, with each row as a decode row (a pass keeps no state but the block's own K and
    /// V, which the rerun writes again).
    fn pass(
        &self,
        s: &Stream,
        embed: &Tensor,
        head: &Tensor,
        asks: &[Ask],
    ) -> Result<Vec<BlockScores>, KError> {
        if span_attend() && !self.rows_attend.load(Ordering::Relaxed) {
            let refused = Cell::new(false);
            match self.pass_with(s, embed, head, asks, Some(&refused)) {
                Err(KError::Unsupported) if refused.get() => {
                    self.rows_attend.store(true, Ordering::Relaxed)
                }
                r => return r,
            }
        }
        self.pass_with(s, embed, head, asks, None)
    }

    /// [`Self::pass`] with each block's rows attending as one span (`span`, set when the backend
    /// refuses it) or as decode rows (None).
    fn pass_with(
        &self,
        s: &Stream,
        embed: &Tensor,
        head: &Tensor,
        asks: &[Ask],
        span: Option<&Cell<bool>>,
    ) -> Result<Vec<BlockScores>, KError> {
        let (d, hd, eps) = (self.sh.d, self.sh.head_dim, self.sh.eps);
        let (nh, nkv) = (self.sh.heads, self.sh.kv_heads);
        let v2 = self.sh.v2.as_ref().zip(self.v2.as_ref());
        let rows_of = |a: &Ask| self.rows_of(a);
        let vd = [self.sh.vocab, d];
        let rows: i64 = asks.iter().map(rows_of).sum();
        let fits = !asks.is_empty()
            && rows <= self.cap
            && embed.shape() == vd
            && head.shape() == vd
            && asks.iter().all(|a| {
                let c = a.cache;
                (1..self.sh.block).contains(&a.n)
                    && i64::from(a.anchor) < self.sh.vocab
                    && (c.ring || i64::from(c.len) + rows_of(a) <= i64::from(c.pages * PAGE))
            });
        if !fits {
            return Err(KError::InvalidArg);
        }
        // Each ask's first row in the block of all of them.
        let starts: Vec<i64> = (asks.iter())
            .scan(0, |at, a| {
                let start = *at;
                *at += rows_of(a);
                Some(start)
            })
            .collect();
        let (sc, rope) = (&self.sc, self.rope());
        // A trained mask row is row 0 of its own table.
        let mask = v2.and_then(|(v, _)| v.mask);
        let mut ids = Vec::new();
        for a in asks {
            ids.push(a.anchor as i32);
            ids.resize(
                ids.len() + rows_of(a) as usize - 1,
                mask.map_or(self.sh.mask_token, |_| 0),
            );
        }
        let parts: Vec<_> = asks
            .iter()
            .map(|a| (a.cache, a.cache.len, rows_of(a)))
            .collect();
        let [
            pos,
            lens,
            window_lens,
            slots,
            masks,
            span_at,
            span_window_at,
            span_rows,
        ] = self.aux(s, &ids, &parts)?;
        let tokens = Tensor::new(&sc.aux, 0, DType::I32, &[rows])?;
        // An ask's block as one larch_attn span: its cache's table from page 0 and from its first
        // row's window page (one row each), the span's start in each, its rows and its mask.
        struct Span<'p> {
            table: Tensor<'p>,
            window_table: Option<Tensor<'p>>,
            at: Tensor<'p>,
            window_at: Tensor<'p>,
            rows: Tensor<'p>,
            mask: Tensor<'p>,
        }
        // Each ask's cache, its block's tables and its rows of the per-row inputs, or its span.
        struct Part<'p> {
            pool: KvPool<'p>,
            table: Tensor<'p>,
            window_table: Option<Tensor<'p>>,
            lens: Tensor<'p>,
            window_lens: Tensor<'p>,
            slots: Tensor<'p>,
            span: Option<Span<'p>>,
            start: i64,
            rows: i64,
        }
        let held = hold(asks.iter().map(|a| a.cache));
        // One call writes every ask's block K and V, so no cache twice (their slots would meet).
        let first = asks[0].cache;
        let mut bases: Vec<u32> = asks.iter().map(|a| a.cache.base).collect();
        bases.sort_unstable();
        bases.dedup();
        let together = span.is_some()
            && asks.len() > 1
            && bases.len() == asks.len()
            && draft_attend_together()
            && held.len() == 1;
        // Asks that attend together read the store's grouped window table only: an ask's own
        // span table would be uploaded and never read (LARCH_DRAFT_WINDOW_ONCE=0 uploads it).
        let own_windows = !together || !draft_window_once();
        let mut each = Vec::with_capacity(asks.len());
        for (k, (a, &start)) in asks.iter().zip(&starts).enumerate() {
            let (c, n, k) = (a.cache, rows_of(a), k as i64);
            let window = |rows| match self.sh.window {
                0 => Ok(None),
                _ => self.window_table(s, c, rows, start).map(Some),
            };
            let span_part = match span {
                None => None,
                Some(_) => Some(Span {
                    table: Tensor::new(&c.table, 0, DType::I32, &[1, i64::from(c.pages)])?,
                    window_table: match own_windows {
                        true => window(1)?,
                        false => None,
                    },
                    at: span_at.rows(k, 1)?,
                    window_at: span_window_at.rows(k, 1)?,
                    rows: span_rows.rows(k, 1)?,
                    mask: masks.rows(start, n)?,
                }),
            };
            each.push(Part {
                pool: self.pool(&held, c)?,
                table: Tensor::new(&c.table, 0, DType::I32, &[n, i64::from(c.pages)])?,
                window_table: match span {
                    None => window(n)?,
                    Some(_) => None,
                },
                lens: lens.rows(start, n)?,
                window_lens: window_lens.rows(start, n)?,
                slots: slots.rows(start, n)?,
                span: span_part,
                start,
                rows: n,
            });
        }
        // Where every ask's cache is in one store ([`DflashDrafter::caches`]), their blocks attend
        // in one larch_attn call a layer for each run of asks of up to SPAN_ROWS rows, as Splash's
        // draft attention takes every lane in one dispatch, and their norms, rope and K/V writes in
        // one call; else (caches of their own, LARCH_DRAFT_ATTEND_TOGETHER=0) a call an ask.
        struct Group<'p> {
            at: i64,
            rows: i64,
            table: Tensor<'p>,
            window_table: Option<Tensor<'p>>,
            span_at: Tensor<'p>,
            window_at: Tensor<'p>,
            span_rows: Tensor<'p>,
            mask: Tensor<'p>,
        }
        let mut groups = Vec::new();
        if together {
            let (store, pages, n) = (&*held[0].1, first.pages, asks.len() as i64);
            let ids: Vec<i32> = (asks.iter())
                .flat_map(|a| (a.cache.base..a.cache.base + pages).map(|p| p as i32))
                .collect();
            s.upload(&store.spans, 0, &ids)?;
            let table = Tensor::new(&store.spans, 0, DType::I32, &[n, i64::from(pages)])?;
            let windows = match self.sh.window {
                0 => None,
                w => {
                    let cols = window_pages(w).min(pages);
                    let ids: Vec<i32> = asks
                        .iter()
                        .flat_map(|a| self.window_ids(a.cache, 1))
                        .collect();
                    s.upload(&store.windows, 0, &ids)?;
                    Some(Tensor::new(
                        &store.windows,
                        0,
                        DType::I32,
                        &[n, i64::from(cols)],
                    )?)
                }
            };
            let mut k0 = 0;
            while k0 < asks.len() {
                let (mut k1, mut m) = (k0, 0);
                while k1 < asks.len() && (k1 == k0 || m + rows_of(&asks[k1]) <= SPAN_ROWS) {
                    m += rows_of(&asks[k1]);
                    k1 += 1;
                }
                let (at, (k, len)) = (starts[k0], (k0 as i64, (k1 - k0) as i64));
                groups.push(Group {
                    at,
                    rows: m,
                    table: table.rows(k, len)?,
                    window_table: match &windows {
                        Some(w) => Some(w.rows(k, len)?),
                        None => None,
                    },
                    span_at: span_at.rows(k, len)?,
                    window_at: span_window_at.rows(k, len)?,
                    span_rows: span_rows.rows(k, len)?,
                    mask: masks.rows(at, m)?,
                });
                k0 = k1;
            }
        }
        let shared = self.pool(&held, first)?;
        let bidir = self.sh.v2.is_some();
        let x = Tensor::new(&sc.x, 0, DType::F32, &[rows, d])?;
        let h = Tensor::new(&sc.h, 0, DType::F16, &[rows, d])?;
        let t = Tensor::new(&sc.t, 0, DType::F16, &[rows, d])?;
        let (qd, kvd) = (nh * hd, nkv * hd);
        // LARCH_DRAFT_FUSE's q, k and v: views of one projection's rows, side by side.
        let qkv = Tensor::new(&sc.q, 0, DType::F16, &[rows, qd + 2 * kvd])?;
        let fq = qkv.cols(0, qd)?.heads(nh)?;
        let fk = qkv.cols(qd, kvd)?.heads(nkv)?;
        let fv = qkv.cols(qd + kvd, kvd)?.heads(nkv)?;
        let q = Tensor::new(&sc.q, 0, DType::F16, &[rows, nh, hd])?;
        let k = Tensor::new(&sc.k, 0, DType::F16, &[rows, nkv, hd])?;
        let v = Tensor::new(&sc.v, 0, DType::F16, &[rows, nkv, hd])?;
        let attn = Tensor::new(&sc.attn, 0, DType::F16, &[rows, nh, hd])?;
        let ffn = self.sh.layers[0].gate.shape[0];
        let g = Tensor::new(&sc.gate, 0, DType::F16, &[rows, ffn])?;
        let u = Tensor::new(&sc.up, 0, DType::F16, &[rows, ffn])?;
        // LARCH_DRAFT_FUSE's gate and up: views of one projection's rows, side by side.
        let gu = Tensor::new(&sc.gate, 0, DType::F16, &[rows, 2 * ffn])?;
        let (fg, fu) = (gu.cols(0, ffn)?, gu.cols(ffn, ffn)?);
        let act = Tensor::new(&sc.act, 0, DType::F16, &[rows, ffn])?;
        let scale = 1.0 / (hd as f32).sqrt();
        let w = |w: W| self.t(w);
        // LARCH_DRAFT_TILE=1: the block's projections on the check's GEMV (Metal's staged tile reads
        // each weight once for all rows), not decode's. Each reads its weights once for the rows it
        // takes (16, the check's 32), so more asks' rows run in runs of that many.
        let props = s.device().props()?;
        let mm = |w: &Tensor, x: &Tensor, out: &Tensor| -> Result<(), KError> {
            let (n, most) = (x.shape()[0], if draft_tile() { 2 * ROWS } else { ROWS });
            // Past ROWS rows, all of them in one quant_gemm call (Metal's matrix tile, on
            // which Splash's draft runs its 8 rows a lane), so each weight and the head are read once a pass, not
            // once every ROWS rows: three seats' 21 to 24 rows read them twice (G6c's 8-chat profile: 4.15 ms of
            // Q4_K layers and 4.13 ms of Q6_K head a pass). A refusal (no tile for the format or the GPU) runs
            // the runs of ROWS below, as do one-call passes of ROWS or fewer.
            if draft_matrix() && metal_matrix_rows(props.backend, props.arch_code, n) {
                match ops::quant_gemm(s, w, x, None, out) {
                    Err(KError::Unsupported) => {}
                    r => return r,
                }
            }
            for at in (0..n).step_by(most as usize) {
                let (x, out) = (
                    x.rows(at, most.min(n - at))?,
                    out.rows(at, most.min(n - at))?,
                );
                // mmvq_verify reads GGUF rows only: a planes head (LARCH_METAL_DENSE_PLANES) takes mmvq.
                match draft_tile() && !crate::planes::is_planes(w.dtype()) {
                    true => ops::mmvq_verify(s, w, &x, None, &out)?,
                    false => ops::mmvq(s, w, &x, None, &out)?,
                }
            }
            Ok(())
        };
        // Layer i's attention and FFN of `h` into `t`.
        let attend = |i: usize, l: &Layer| -> Result<(), KError> {
            let (q, k, v) = match l.qkv {
                Some(wqkv) => {
                    mm(&w(wqkv)?, &h, &qkv)?;
                    (&fq, &fk, &fv)
                }
                None => {
                    mm(&w(l.wq)?, &h, &flat(&q)?)?;
                    mm(&w(l.wk)?, &h, &flat(&k)?)?;
                    mm(&w(l.wv)?, &h, &flat(&v)?)?;
                    (&q, &k, &v)
                }
            };
            let (qn, kn) = (w(l.q_norm)?, w(l.k_norm)?);
            // Each ask's norms, rope and K/V write in one call (Splash's draft_attention_qkv)
            // until the backend refuses it.
            let mut fused = draft_attn_in() && !self.attn_in_refused.load(Ordering::Relaxed);
            if let (Some(refused), false) = (span, groups.is_empty()) {
                if fused {
                    let call = ops::fused_attn_in(
                        s,
                        q,
                        [k, v],
                        Some([&qn, &kn]),
                        eps,
                        &pos,
                        &rope,
                        &slots,
                        (&shared, i as u32),
                        q,
                        None,
                    );
                    match call {
                        Err(KError::Unsupported) => {
                            self.attn_in_refused.store(true, Ordering::Relaxed);
                            fused = false;
                        }
                        r => r?,
                    }
                }
                if !fused {
                    ops::qk_norm(s, q, &qn, eps)?;
                    ops::qk_norm(s, k, &kn, eps)?;
                    ops::rope(s, q, &pos, &rope)?;
                    ops::rope(s, k, &pos, &rope)?;
                    ops::kv_write(s, k, v, &slots, &shared, i as u32)?;
                }
                for g in &groups {
                    let (q, out) = (q.rows(g.at, g.rows)?, attn.rows(g.at, g.rows)?);
                    let (table, start, window) = match (&g.window_table, l.sliding) {
                        (Some(wt), true) => (wt, &g.window_at, self.sh.window),
                        _ => (&g.table, &g.span_at, 0),
                    };
                    let mask = (bidir || !l.sliding).then_some(&g.mask);
                    let call = ops::attn(
                        s,
                        &q,
                        &shared,
                        i as u32,
                        table,
                        start,
                        &g.span_rows,
                        mask,
                        window,
                        0,
                        scale,
                        &out,
                    );
                    if matches!(call, Err(KError::Unsupported)) {
                        refused.set(true);
                    }
                    call?;
                }
                return mm(&w(l.wo)?, &flat(&attn)?, &t);
            }
            if fused {
                for (j, p) in each.iter().enumerate() {
                    let (at, n) = (p.start, p.rows);
                    let qr = q.rows(at, n)?;
                    let call = ops::fused_attn_in(
                        s,
                        &qr,
                        [&k.rows(at, n)?, &v.rows(at, n)?],
                        Some([&qn, &kn]),
                        eps,
                        &pos.rows(at, n)?,
                        &rope,
                        &p.slots,
                        (&p.pool, i as u32),
                        &qr,
                        None,
                    );
                    match call {
                        // Refused at the first ask, before any q is normed in place: the five ops
                        // take every ask.
                        Err(KError::Unsupported) if j == 0 => {
                            self.attn_in_refused.store(true, Ordering::Relaxed);
                            fused = false;
                            break;
                        }
                        r => r?,
                    }
                }
            }
            if !fused {
                ops::qk_norm(s, q, &qn, eps)?;
                ops::qk_norm(s, k, &kn, eps)?;
                ops::rope(s, q, &pos, &rope)?;
                ops::rope(s, k, &pos, &rope)?;
            }
            for p in &each {
                let (at, n) = (p.start, p.rows);
                if !fused {
                    // The block's K and V sit past the context, where the next observe
                    // overwrites them.
                    let (k, v) = (k.rows(at, n)?, v.rows(at, n)?);
                    ops::kv_write(s, &k, &v, &p.slots, &p.pool, i as u32)?;
                }
                let (q, out) = (q.rows(at, n)?, attn.rows(at, n)?);
                if let (Some(sp), Some(refused)) = (&p.span, span) {
                    // A sliding layer from its first row's window page, each row keeping its own
                    // window; a DFlash sliding row is causal, every other row sees the whole block.
                    let (table, start, window) = match (&sp.window_table, l.sliding) {
                        (Some(wt), true) => (wt, &sp.window_at, self.sh.window),
                        _ => (&sp.table, &sp.at, 0),
                    };
                    let mask = (bidir || !l.sliding).then_some(&sp.mask);
                    let call = ops::attn(
                        s, &q, &p.pool, i as u32, table, start, &sp.rows, mask, window, 0, scale,
                        &out,
                    );
                    if matches!(call, Err(KError::Unsupported)) {
                        refused.set(true);
                    }
                    call?;
                    continue;
                }
                let (rows_table, rows_lens) = match (&p.window_table, l.sliding) {
                    (Some(wt), true) => (wt, &p.window_lens),
                    _ => (&p.table, &p.lens),
                };
                ops::attn_decode(
                    s, &q, &p.pool, i as u32, rows_table, rows_lens, 0, scale, &out,
                )?;
            }
            mm(&w(l.wo)?, &flat(&attn)?, &t)
        };
        let feed = |l: &Layer| -> Result<(), KError> {
            match l.gate_up {
                Some(wgu) => {
                    mm(&w(wgu)?, &h, &gu)?;
                    ops::silu_mul(s, &fg, &fu, &act)?;
                }
                None => {
                    mm(&w(l.gate)?, &h, &g)?;
                    mm(&w(l.up)?, &h, &u)?;
                    ops::silu_mul(s, &g, &u, &act)?;
                }
            }
            mm(&w(l.down)?, &act, &t)
        };

        match mask {
            None => ops::embed(s, embed, &tokens, &x)?,
            Some(m) => {
                let m = w(m)?.reshape(&[1, d])?;
                for p in &each {
                    let (at, n) = (p.start, p.rows);
                    ops::embed(s, embed, &tokens.rows(at, 1)?, &x.rows(at, 1)?)?;
                    ops::embed(s, &m, &tokens.rows(at + 1, n - 1)?, &x.rows(at + 1, n - 1)?)?;
                }
            }
        }
        match v2 {
            None => {
                for (i, l) in self.sh.layers.iter().enumerate() {
                    ops::rmsnorm(s, &x, &w(l.attn_norm)?, eps, &h)?;
                    attend(i, l)?;
                    ops::add(s, &x, &t, &x)?;
                    ops::rmsnorm(s, &x, &w(l.ffn_norm)?, eps, &h)?;
                    feed(l)?;
                    ops::add(s, &x, &t, &x)?;
                }
            }
            Some((v, _)) => {
                let dynw = Tensor::new(&sc.dynw, 0, DType::F32, &[rows, 4, d / v.group])?;
                // A conv stage over each ask's block on its own: its first row sees no row before.
                // Where every ask runs as many rows ([`Self::rows_of`]: the trained block, or under
                // [`asked_rows`] asks of as many guesses), one call takes them all in blocks of that
                // many rows, until the backend refuses it (LARCH_DRAFT_CONV_TOGETHER=0: a call an ask).
                let block = each[0].rows;
                let conv = |base: &Tensor, stage, out: &Tensor| -> Result<(), KError> {
                    let whole = each.iter().all(|p| p.rows == block);
                    if each.len() > 1
                        && whole
                        && draft_conv_together()
                        && !self.conv_blocks_refused.load(Ordering::Relaxed)
                    {
                        let block = u32::try_from(block).map_err(|_| KError::InvalidArg)?;
                        match ops::draft_conv_blocks(s, &t, &dynw, base, stage, block, out) {
                            Err(KError::Unsupported) => {
                                self.conv_blocks_refused.store(true, Ordering::Relaxed)
                            }
                            r => return r,
                        }
                    }
                    for p in &each {
                        let (at, n) = (p.start, p.rows);
                        let (x, dynw, out) = (t.rows(at, n)?, dynw.rows(at, n)?, out.rows(at, n)?);
                        ops::draft_conv(s, &x, &dynw, base, stage, &out)?;
                    }
                    Ok(())
                };
                // One half of a layer: its norm (into `t`) and dynamic weights, the conv's first stage
                // into `h`, `mid` into `t`, and the second stage of `t` added into the residual.
                let half = |norm: W, (base, proj): (W, W), mid: &dyn Fn() -> Result<(), KError>| {
                    let base = w(base)?.reshape(&[4, d])?;
                    ops::rmsnorm(s, &x, &w(norm)?, eps, &t)?;
                    mm(&w(proj)?, &t, &flat(&dynw)?)?;
                    conv(&base, 0, &h)?;
                    mid()?;
                    conv(&base, 1, &x)
                };
                for (i, l) in self.sh.layers.iter().enumerate() {
                    let [a, f] = v.convs[i];
                    half(l.attn_norm, a, &|| attend(i, l))?;
                    half(l.ffn_norm, f, &|| feed(l))?;
                }
            }
        }
        // The mask rows only, ask after ask: the anchor's row predicts nothing new. The head's
        // first `nv` rows only ([`draft_vocab`]), one run of asks of the same `nv` at a time: under
        // [`draft_narrow`] every ask takes the widest `nv` of them, so all asks are one run.
        let ns: Vec<i64> = asks.iter().map(|a| i64::from(a.n)).collect();
        let n: i64 = ns.iter().sum();
        let mut at = 0;
        let mut guess_at = Vec::with_capacity(asks.len());
        for (p, &m) in each.iter().zip(&ns) {
            let hn = h.rows(at, m)?;
            ops::rmsnorm(s, &x.rows(p.start + 1, m)?, &w(self.sh.out_norm)?, eps, &hn)?;
            guess_at.push(at);
            at += m;
        }
        let nvs = batch_vocabs(
            asks.iter()
                .map(|a| draft_vocab(self.sh.vocab, a.anchor, a.before)),
            draft_narrow(),
        );
        let p = SampleParams {
            temperature: 0.0,
            top_k: v2.map_or(1, |(v, _)| v.top_k as u32),
            repeat_penalty: 1.0,
            penalty_window: 0,
        };
        let vals = Tensor::new(&sc.top, 0, DType::F32, &[n, 64])?;
        let top = Tensor::new(&sc.top, 4 * 64 * n as u64, DType::I32, &[n, 64])?;
        let lse = Tensor::new(&sc.top, 8 * 64 * n as u64, DType::F32, &[n])?;
        let mut i = 0;
        while i < asks.len() {
            let nv = nvs[i];
            let j = i + nvs[i..].iter().take_while(|&&x| x == nv).count();
            let (from, m) = (guess_at[i], ns[i..j].iter().sum::<i64>());
            let logits = Tensor::new(&sc.logits, 0, DType::F32, &[m, nv])?;
            mm(&head.rows(0, nv)?, &h.rows(from, m)?, &logits)?;
            let (vals, top, lse) = (vals.rows(from, m)?, top.rows(from, m)?, lse.rows(from, m)?);
            ops::sample_prep(s, &logits, &vec![p; m as usize], None, &vals, &top, &lse)?;
            i = j;
        }
        // LARCH_DRAFT_ONE_SYNC: the selector's rows right after sample_prep's in `top`.
        let one_sync = draft_one_sync();
        let rank = v2.map_or(0, |(v, _)| v.rank);
        if let Some((v, _)) = v2 {
            let sel = match one_sync {
                true => Tensor::new(&sc.top, 4 * 129 * n as u64, DType::F32, &[n, v.rank])?,
                false => Tensor::new(&sc.sel, 0, DType::F32, &[n, v.rank])?,
            };
            mm(&w(v.selector)?, &h.rows(0, n)?, &sel)?;
        }
        // sample_prep's values, ids and LSE lie back to back (and the selector's rows after them
        // under LARCH_DRAFT_ONE_SYNC): one download, one sync.
        let g = n as usize;
        let after = if one_sync { g * rank as usize } else { 0 };
        let mut raw = vec![0i32; 129 * g + after];
        s.download(&sc.top, 0, &mut raw)?;
        let f32s =
            |b: &[i32]| -> Vec<f32> { b.iter().map(|&b| f32::from_bits(b as u32)).collect() };
        let (vals, ids, lse) = (
            f32s(&raw[..64 * g]),
            &raw[64 * g..128 * g],
            f32s(&raw[128 * g..129 * g]),
        );
        let sel = match v2 {
            Some(_) if one_sync => f32s(&raw[129 * g..]),
            Some((v, _)) => {
                let mut sel = vec![0f32; (n * v.rank) as usize];
                s.download(&sc.sel, 0, &mut sel)?;
                sel
            }
            None => Vec::new(),
        };
        let rank = rank as usize;
        let out = (guess_at.iter().zip(&ns))
            .map(|(&from, &m)| {
                let (from, m) = (from as usize, m as usize);
                BlockScores {
                    vals: vals[64 * from..][..64 * m].to_vec(),
                    ids: ids[64 * from..][..64 * m].to_vec(),
                    lse: lse[from..from + m].to_vec(),
                    sel: sel[from * rank..][..m * rank].to_vec(),
                }
            })
            .collect();
        Ok(out)
    }

    /// The f32 logits of the last [`DflashDrafter::propose`]'s guesses, `[n, vocab]`, where it ran
    /// on the whole vocabulary (tests).
    pub fn last_logits(&self, s: &Stream, n: u32) -> Result<Vec<f32>, KError> {
        let mut v = vec![0f32; (i64::from(n) * self.sh.vocab) as usize];
        s.download(&self.sc.logits, 0, &mut v)?;
        Ok(v)
    }
}

/// Qwen 3.5 and 3.6's 248,320-token vocabulary, the ids below [`QWEN35_DRAFT_VOCAB`] a draft head
/// scores while the text stays inside them, and the specials from [`QWEN35_SPECIALS`] on: Splash's
/// measured subset for these targets (its `kQwenDraftVocabulary`), 40% fewer head rows a round.
const QWEN35_VOCAB: i64 = 248_320;
const QWEN35_DRAFT_VOCAB: i64 = 148_288;
const QWEN35_SPECIALS: i64 = 248_000;
/// The narrower tier a round tries first: every Latin-script and code token of the subset lies
/// below it, and 95,724 to 148,274 are CJK alone, so English, code and tool calls never leave it.
/// Splash 1.8.0's `kQwenNarrowDraftVocabulary`, 35% fewer head rows than [`QWEN35_DRAFT_VOCAB`].
const QWEN35_NARROW_VOCAB: i64 = 95_744;
/// The MTP block's tier inside the narrow one ([`mtp_vocab`]): the vocabulary's first 32,768 ids.
const QWEN35_SHORT_VOCAB: i64 = 32_768;

/// How many of the head's first rows a round scores (the rest of the vocabulary is never guessed,
/// and a guess its check would keep past them misses), here and in the MTP block's guesses
/// ([`crate::MtpDrafter::propose`]): LARCH_DRAFT_VOCAB=N gives the first N always, rounded up to
/// whole tiles ([`whole_tiles`]) on every head, native ones too, so 1,000 scores 1,024 rows (a
/// measuring knob: one width for the projection and the guesses keeps them alike on every head).
/// Otherwise, for the vocabulary of Qwen 3.5, 3.6 and 4 (Splash's Qwen 4 keeps the same subsets), the narrowest tier, [`QWEN35_NARROW_VOCAB`] (unless
/// [`draft_narrow`] is off) then [`QWEN35_DRAFT_VOCAB`], that `anchor` and the last 63 tokens
/// `before` it each lie below or among the specials, as Splash keeps its subsets (Splash: French
/// text, a tenth of whose tokens lie past the wider one, kept 0.2% fewer tokens a round through this
/// window than over the whole vocabulary), else the whole vocabulary.
// ponytail: one prefix view, so unlike Splash's subset head the specials are not scored and a turn's
// end or `</think>` is never guessed; score their 320 rows too if a bench shows it costs kept tokens.
pub(crate) fn draft_vocab(vocab: i64, anchor: u32, before: &[u32]) -> i64 {
    if let Some(n) = fixed_vocab() {
        return whole_tiles(n, vocab);
    }
    if vocab != QWEN35_VOCAB {
        return vocab;
    }
    let window = &before[before.len().saturating_sub(63)..];
    let tiers: &[i64] = match draft_narrow() {
        true => &[QWEN35_NARROW_VOCAB, QWEN35_DRAFT_VOCAB],
        false => &[QWEN35_DRAFT_VOCAB],
    };
    let holds = |tier: i64, t: u32| !(tier..QWEN35_SPECIALS).contains(&i64::from(t));
    let fits = |tier: i64| holds(tier, anchor) && window.iter().all(|&t| holds(tier, t));
    tiers
        .iter()
        .copied()
        .find(|&tier| fits(tier))
        .unwrap_or(vocab)
}

/// LARCH_DRAFT_VOCAB=N: every draft scores the head's first N rows ([`draft_vocab`]), N rounded up
/// to whole tiles of [`VOCAB_TILE`] rows ([`whole_tiles`]).
fn fixed_vocab() -> Option<i64> {
    static N: std::sync::OnceLock<Option<i64>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("LARCH_DRAFT_VOCAB").ok()?.parse().ok())
}

/// The rows of a head's tile: a head in planes form ([`crate::Transformer`]'s dense planes) reads
/// whole tiles of them, and the Metal backend refuses a prefix of rows that ends inside one. Every
/// tier is whole tiles.
const VOCAB_TILE: i64 = 64;

/// LARCH_DRAFT_VOCAB's `n` rows of a `vocab`-row head: at least a tile, up to whole tiles (so a
/// head in planes form scores them and a few rows past them, never a part tile), at most the head.
fn whole_tiles(n: i64, vocab: i64) -> i64 {
    let rows = n.clamp(VOCAB_TILE, vocab.max(VOCAB_TILE)).unsigned_abs();
    (rows.div_ceil(VOCAB_TILE as u64) as i64 * VOCAB_TILE).min(vocab)
}

/// The head rows each ask of a round scores: its own tier (`own`, [`draft_vocab`]'s), or the widest
/// any of them needs for all where `narrow` ([`draft_narrow`]), so the head's rows are read once.
fn batch_vocabs(own: impl Iterator<Item = i64>, narrow: bool) -> Vec<i64> {
    let mut nvs: Vec<i64> = own.collect();
    if let (true, Some(&widest)) = (narrow, nvs.iter().max()) {
        nvs.fill(widest);
    }
    nvs
}

/// How many of the head's first rows the MTP block's guesses score ([`crate::MtpDrafter::propose`]):
/// [`draft_vocab`]'s, but [`QWEN35_SHORT_VOCAB`] where that is the narrow tier and [`mtp_short`] is
/// on.
pub(crate) fn mtp_vocab(vocab: i64, anchor: u32, before: &[u32]) -> i64 {
    short_tier(draft_vocab(vocab, anchor, before), mtp_short())
}

/// `nv`, or [`QWEN35_SHORT_VOCAB`] where `nv` is the narrow tier and `on`.
fn short_tier(nv: i64, on: bool) -> i64 {
    match on && nv == QWEN35_NARROW_VOCAB {
        true => QWEN35_SHORT_VOCAB,
        false => nv,
    }
}

/// LARCH_MTP_SHORT_VOCAB=0 turns off [`mtp_vocab`]'s short tier, so the MTP block's guesses score
/// [`draft_vocab`]'s rows. On by default on a Mac ([`MAC`]): on the 24 GB M5 (m18, 1 chat with the
/// block's guesses, 13 Dec, MP1 PART 1) the first 32,768 rows ran 1.77% more tokens a second than
/// the narrow tier (+3.12% and +0.47% in its halves), the block's pass 2.3 to 2.6 ms against 3.5 to
/// 4.0. Off where LARCH_DRAFT_VOCAB fixes the rows, and with LARCH_DRAFT_NARROW=0, which never gives
/// the narrow tier; elsewhere off until a run there measures it.
// ponytail: the narrow tier's window test, not one of its own; give the short tier a window if
// text past 32,768 ids (rarer words, identifiers) shows fewer kept guesses than the narrow tier's.
fn mtp_short() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        fixed_vocab().is_none() && std::env::var("LARCH_MTP_SHORT_VOCAB").map_or(MAC, |v| v != "0")
    })
}

/// LARCH_DRAFT_SCRATCH_BLOCK=1: a load's activations hold the drafter's own block's rows for each
/// block it was loaded for (at least [`ROWS`] in all, the rows observe and a ring's rebuild take a
/// pass), not [`ROWS`] a block. A pass still holds every ask of the load's blocks, so the drafts
/// are the same; on q36's DFlash2 (blocks of 8) a seat's activations take 9.6 MB in place of 19.1,
/// most of it f32 logits rows (248,320 values each) that no ask filled. On by default on a Mac
/// ([`MAC`]; LARCH_DRAFT_SCRATCH_BLOCK=0 turns it off): at 16 conversations on 8 seats (24 GB M5,
/// q36, 11 Dec, SE2) it ran 149.34 tok/s against 148.20. Elsewhere off until a run there measures
/// it.
fn scratch_block() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_SCRATCH_BLOCK").map_or(MAC, |v| v != "0"))
}

/// Whether the drafter's switches measured on the 24 GB M5 default on: on a Mac, where each ran at
/// 16 conversations (q36, 11 Dec: [`scratch_block`], [`asked_rows`], [`ring_f16`],
/// [`observe_wide`]). Each takes =0 to turn it off, and =1 to turn it on elsewhere.
// ponytail: a Mac build is a Metal build; key these to the backend if a Mac ever runs another one.
const MAC: bool = cfg!(target_os = "macos");

/// The rows an ask of `n` guesses runs in a pass ([`DflashDrafter::rows_of`]): a DFlash2 ask
/// (`v2`) its whole `block` unless `asked` ([`asked_rows`]), any other its anchor and `n` guesses.
fn ask_rows(block: u32, n: u32, v2: bool, asked: bool) -> i64 {
    match v2 && !asked {
        true => i64::from(block),
        false => i64::from(n) + 1,
    }
}

/// LARCH_DRAFT_ASKED_ROWS=1: a DFlash2 pass runs each ask's anchor and the guesses it asks for
/// ([`Ask::n`]), not its whole block, so asks of fewer guesses run fewer rows through every layer
/// (with LARCH_DRAFTER_GUESSES=4, 5 rows an ask of q36's 8-row blocks). The block's rows see each
/// other, so a short ask's guesses can differ from the whole block's (on the tests' random tiny
/// drafter, all three of a 3-guess round's do); its check keeps or drops them, and the output never
/// changes. On by default on a Mac ([`MAC`]; LARCH_DRAFT_ASKED_ROWS=0 runs the trained block, as
/// Splash's draft always does): at 16 conversations on 8 seats with 4 guesses (24 GB M5, q36,
/// 11 Dec, AS1) it ran 161.45 tok/s against 155.78 (adjusted), ahead in both halves, its drafter
/// 12.1 ms a check step against 13.3 to 14.0. Elsewhere the trained block stays until a run there
/// weighs it.
fn asked_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_ASKED_ROWS").map_or(MAC, |v| v != "0"))
}

/// LARCH_DRAFT_NARROW=0 turns off Splash 1.8.0's draft vocabulary design: the narrower tier
/// [`QWEN35_NARROW_VOCAB`] in [`draft_vocab`], and one head pass a round at the widest tier any of
/// its asks needs (Splash's `DFlashDraft::step` picks one vocabulary for a step's lanes), so the
/// head's rows are read once rather than once for each run of asks of the same tier.
fn draft_narrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_NARROW").map_or(true, |v| v != "0"))
}

/// LARCH_DRAFT_RING_F16=1: a ring cache keeps each position's context row as its K and V
/// projections read it (f16, fc's output through `hidden_norm`) instead of fc's f32 output
/// ([`DflashDrafter::set_ring_f16`]). The rebuilt K and V are the ones the live pass wrote, and a
/// ring takes half the bytes: on q36's drafter (d 2048, 3,136 context slots) 12.8 MB a seat in place
/// of 25.7, and as much less for each parked session's context. On by default on a Mac ([`MAC`];
/// LARCH_DRAFT_RING_F16=0 keeps f32 rows): with it and 8-bit draft KV, 8 seats at 16
/// conversations kept 1,418 KV blocks on the 24 GB M5 and ran 154.36 tok/s against 6 seats without
/// either (146.64; q36, 11 Dec, DM1). Elsewhere off until a run there measures it.
pub fn ring_f16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_RING_F16").map_or(MAC, |v| v != "0"))
}

/// LARCH_DRAFT_ROWS=n (2 up to the trained block): a DFlash2 draft runs the first n rows of its
/// trained block a pass, the anchor and n - 1 guesses, as Splash does (8 of a block of 16:
/// SPLASH_DRAFT_QUERY_ROWS; its loader: "the block it was trained to fill ... of which a cycle drafts
/// the first"). Its weights have no part of the block's length, but its block rows see each other,
/// so the guesses differ from the whole block's: a measuring switch until a run shows what it costs
/// in kept guesses. Unset, or a draft without DFlash2's parts: the trained block.
fn draft_rows(trained: u32, v2: bool) -> u32 {
    static N: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let n = N.get_or_init(|| std::env::var("LARCH_DRAFT_ROWS").ok()?.parse().ok());
    cut_rows(trained, v2, *n)
}

/// [`draft_rows`] for the rows `asked`.
fn cut_rows(trained: u32, v2: bool, asked: Option<u32>) -> u32 {
    match (asked, v2) {
        (Some(n), true) => n.clamp(2, trained),
        _ => trained,
    }
}

/// LARCH_DRAFT_SPAN=0: a block's rows attend as decode rows (`attn_decode`), as on a backend that
/// refuses spans, not as one `larch_attn` span. A measuring switch: the span's shared K and V reads
/// changed the kept guesses on the M5 (8 Dec: 2.27 a round against 2.63), so a run can tell the
/// draft's part from the check rows' (`LARCH_CHECK_SPAN`).
fn span_attend() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARCH_DRAFT_SPAN").is_ok_and(|v| v == "0"))
}

/// LARCH_DRAFT_FUSE=0: the drafter's weights keep the file's layout, and its q, k and v, its
/// context's k and v, and its gate and up run as projections of their own; by default a load lays
/// each group back to back ([`fuse_layout`]) and each runs as one projection, Splash's fused QKV
/// and gate/up (one weight read a group, one dispatch where three or two ran).
fn draft_fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARCH_DRAFT_FUSE").is_ok_and(|v| v == "0"))
}

/// LARCH_DRAFT_PLANES=0: the drafter's projections stay the file's GGUF blocks. By default, under
/// the fused layout ([`draft_fuse`]) on a device whose dense planes kernels run
/// ([`crate::planes::dense_runs`]: Metal unless LARCH_METAL_DENSE_PLANES=0) and without exact
/// checks, they load as planes ([`to_planes`]), as Splash keeps its draft's projections
/// (DraftCheckpoint.hpp: af4g64 planes), so a pass reads them on the planes tiles the target's
/// dense projections take.
fn draft_planes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARCH_DRAFT_PLANES").is_ok_and(|v| v == "0"))
}

/// LARCH_DRAFT_ATTN_IN=0: a block's q and k norms, rope and K/V write run as five ops a layer
/// (qk_norm twice, rope twice, kv_write); by default `fused_attn_in` takes them in one call a
/// layer and ask, Splash's `draft_attention_qkv`, and a backend that refuses it keeps the five.
fn draft_attn_in() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARCH_DRAFT_ATTN_IN").is_ok_and(|v| v == "0"))
}

/// LARCH_DRAFT_ONE_SYNC=0: a DFlash2 pass downloads its candidates and its selector rows apart
/// (two waits on the stream); by default the selector rows land after the candidates in one
/// buffer and one download takes both.
fn draft_one_sync() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARCH_DRAFT_ONE_SYNC").is_ok_and(|v| v == "0"))
}

fn draft_tile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_TILE").is_ok_and(|v| v == "1"))
}

/// The most rows a pass's one larch_attn call takes without a window: Metal's span kernel takes up to 64
/// (args.h ATTN_SPAN_MAX_ROWS) and runs larger calls a row at a time.
const SPAN_ROWS: i64 = 64;

/// LARCH_DRAFT_ATTEND_TOGETHER=0: a pass's asks attend in a larch_attn call each, as before, for A/B timing; by
/// default asks whose caches share a store attend in one call per run of up to [`SPAN_ROWS`] rows.
fn draft_attend_together() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_ATTEND_TOGETHER").map_or(true, |v| v != "0"))
}

/// LARCH_DRAFT_CONV_TOGETHER=0: a DFlash2 pass runs each conv stage in a `draft_conv` call an ask, as before, for
/// A/B timing; by default one `draft_conv_blocks` call takes every ask's block (4 calls a layer instead of 4 an ask).
fn draft_conv_together() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_CONV_TOGETHER").map_or(true, |v| v != "0"))
}

/// LARCH_DRAFT_WINDOW_ONCE=0: a pass whose asks attend together also uploads each ask's own sliding-window
/// span table, which only an ask attending alone reads, as before, for A/B timing; by default it uploads the
/// store's grouped table only.
fn draft_window_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_WINDOW_ONCE").map_or(true, |v| v != "0"))
}

/// LARCH_DRAFT_OBSERVE_TOGETHER=0: [`DflashDrafter::observe_caches`] runs each cache's rows in passes of their
/// own (each projection reads its weights once a cache), for A/B timing; by default every cache's rows share passes.
fn draft_observe_together() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_OBSERVE_TOGETHER").map_or(true, |v| v != "0"))
}

/// LARCH_DRAFT_OBSERVE_WIDE=1: observe and a ring's rebuild run in passes of the activations' rows
/// (128 at 8 seats, 64 under [`scratch_block`]), not [`ROWS`] ([`DflashDrafter::set_observe_wide`]).
/// A swap-in rebuilds up to 2,112 positions' K and V on q36's drafter (106-109 a 16-conversation run
/// at 8 seats, DM1), 132 passes of 16 rows that each read every layer's K and V weights and queue
/// about 25 small ops; a prompt step's ~210 observed rows take 14 more. On by default on a Mac
/// ([`MAC`]; LARCH_DRAFT_OBSERVE_WIDE=0 runs passes of [`ROWS`]): alone it was a wash at 16
/// conversations on 8 seats (24 GB M5, q36, 11 Dec, OW1: +1.1% and -1.9% by half), and every
/// faster setting measured after it kept it. Elsewhere off until a run there weighs it.
fn observe_wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_OBSERVE_WIDE").map_or(MAC, |v| v != "0"))
}

/// A pass's projections and head of more than [`ROWS`] rows in one quant_gemm call each where the target's would
/// take it ([`metal_matrix_rows`]: Metal's matrix tile); LARCH_DRAFT_MATRIX=0 keeps runs of ROWS. On the 24 GB M5
/// at 8 chats it took the draft pass from 13.2-13.5 to 10.6 ms at 3 seats x 8 rows, with as many guesses kept (G8,
/// 9 Dec).
fn draft_matrix() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_MATRIX").map_or(true, |v| v != "0"))
}

/// Row `id` of a Q8_0 `[vocab, rank]` codebook.
fn q8_row(book: &[u8], rank: usize, id: usize) -> impl Iterator<Item = f32> + '_ {
    let blocks = rank / 32;
    book[id * blocks * 34..][..blocks * 34]
        .chunks_exact(34)
        .flat_map(|b| {
            let scale = f16_value(u16::from_le_bytes([b[0], b[1]]));
            b[2..].iter().map(move |&q| scale * f32::from(q as i8))
        })
}

/// DFlash2's selector (Splash's draft_select_edges and draft_select_dflash, greedy): position p
/// takes the candidate of the largest logit plus edge, the edge from the previous guess (the anchor
/// first) being `sum_j pred[prev, j] sel[p, j] succ[cand, j]`. `ids` and `vals` are sample_prep's
/// top-64 rows, of which the first `top_k` are the candidates; ties go to the better-ranked one.
/// Each guess comes with its logit.
fn select(
    (rank, top_k): (usize, usize),
    host: &V2Host,
    anchor: u32,
    ids: &[i32],
    vals: &[f32],
    sel: &[f32],
) -> Vec<(u32, f32)> {
    let mut prev = anchor as usize;
    let mut out = Vec::new();
    for (p, s) in sel.chunks(rank).enumerate() {
        let ctx: Vec<f32> = q8_row(&host.pred, rank, prev)
            .zip(s)
            .map(|(a, b)| a * b)
            .collect();
        let mut best = (f32::NEG_INFINITY, None);
        for (&id, &val) in ids[p * 64..][..top_k].iter().zip(&vals[p * 64..]) {
            if id < 0 {
                break;
            }
            let edge: f32 = q8_row(&host.succ, rank, id as usize)
                .zip(&ctx)
                .map(|(a, b)| a * b)
                .sum();
            if val + edge > best.0 {
                best = (val + edge, Some((id as usize, val)));
            }
        }
        let Some((id, val)) = best.1 else { break };
        out.push((id as u32, val));
        prev = id;
    }
    out
}

/// An ask's scores ([`DflashDrafter::scores`]): per proposal position, sample_prep's top-64
/// values and ids and the LSE, and DFlash2's selector rows (`[positions, rank]`, empty without).
struct BlockScores {
    vals: Vec<f32>,
    ids: Vec<i32>,
    lse: Vec<f32>,
    sel: Vec<f32>,
}

/// A draft tree's guesses in preorder: their tokens, parent rows (0 = the anchor's, guess i is
/// row i + 1) and odds of being kept.
pub type DraftTree = (Vec<u32>, Vec<i32>, Vec<RowOdds>);

/// `rows` of [`tree`] (row 0 the anchor) renumbered in preorder, each row's children in the order
/// the tree drew them: each guess (rows 1..) with its new parent row and its chance.
fn preorder(rows: &[(u32, u16, RowOdds)]) -> DraftTree {
    let mut kids = vec![Vec::new(); rows.len()];
    for (r, &(_, p, _)) in rows.iter().enumerate().skip(1) {
        kids[p as usize].push(r);
    }
    let (mut tokens, mut parents, mut chances) = (Vec::new(), Vec::new(), Vec::new());
    // (old row, its new parent), last first.
    let mut stack: Vec<(usize, i32)> = kids[0].iter().rev().map(|&r| (r, 0)).collect();
    while let Some((r, parent)) = stack.pop() {
        tokens.push(rows[r].0);
        parents.push(parent);
        chances.push(rows[r].2);
        let at = parents.len() as i32;
        stack.extend(kids[r].iter().rev().map(|&k| (k, at)));
    }
    (tokens, parents, chances)
}

/// A tree step: (score, parent row, position, candidate, its odds).
type Entry = (f32, u16, usize, usize, RowOdds);

/// The rows a verify block holds, a tree's most (Splash's SPLASH_TARGET_VERIFY_ROWS).
const TREE_ROWS: usize = 16;
/// The children a tree row draws at most (SPLASH_TREE_CHILDREN).
const TREE_CHILDREN: usize = 4;

/// The best-first tree of up to `most` rows Splash's draft_select_tree grows from DFlash2's
/// candidates at temperature 0 with no lookup chain, as (token, parent row, odds the target keeps
/// it): row 0 the anchor (its parent itself, chance 1), each later row's parent before it, the
/// chances in the order the rows grew never rising. At proposal position p each candidate's
/// chance after a predecessor candidate is the softmax over the position's `top_k` of its logit
/// plus the selector's edge from that predecessor ([`select`]); a row draws its predecessor's
/// [`TREE_CHILDREN`] likeliest, each estimated by the acceptance `model`, capped by what the
/// children before it left of 1 and by the one before it, times its parent's estimate; the tree
/// takes the open step of the largest estimate next, the earliest pushed among equal ones. Its
/// likeliest path is [`select`]'s chain.
// ponytail: no stop-token rule (a greedy Splash lane takes no stop-token row) and no lookup
// chain rows; add them where a bench shows trees lose rows to either.
#[allow(clippy::too_many_arguments)]
fn tree(
    (rank, c): (usize, usize),
    host: &V2Host,
    anchor: u32,
    ids: &[i32],
    vals: &[f32],
    sel: &[f32],
    most: usize,
    model: &Acceptance,
) -> Vec<(u32, u16, RowOdds)> {
    let positions = sel.len() / rank;
    let cand = |p: usize, i: usize| ids[p * 64 + i];
    // prob[p][pred][i] and the pred's likeliest children, over the candidates that exist.
    let mut prob = vec![vec![vec![0f32; c]; c]; positions];
    let mut likeliest = vec![vec![[usize::MAX; TREE_CHILDREN]; c]; positions];
    let succ: Vec<Vec<Vec<f32>>> = (0..positions)
        .map(|p| {
            (0..c)
                .map(|i| match cand(p, i) {
                    id if id >= 0 => q8_row(&host.succ, rank, id as usize).collect(),
                    _ => Vec::new(),
                })
                .collect()
        })
        .collect();
    for p in 0..positions {
        let s = &sel[p * rank..][..rank];
        for pred in 0..if p == 0 { 1 } else { c } {
            let prev = match p {
                0 => anchor as i32,
                _ => cand(p - 1, pred),
            };
            if prev < 0 {
                continue;
            }
            let ctx: Vec<f32> = q8_row(&host.pred, rank, prev as usize)
                .zip(s)
                .map(|(a, b)| a * b)
                .collect();
            let score: Vec<f32> = (0..c)
                .map(|i| match succ[p][i].is_empty() {
                    true => f32::NEG_INFINITY,
                    false => {
                        vals[p * 64 + i]
                            + succ[p][i].iter().zip(&ctx).map(|(a, b)| a * b).sum::<f32>()
                    }
                })
                .collect();
            let best = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let w: Vec<f32> = score.iter().map(|&x| (x - best).exp()).collect();
            let mass: f32 = w.iter().sum();
            prob[p][pred] = w.iter().map(|x| x / mass).collect();
            let mut taken = vec![false; c];
            for slot in &mut likeliest[p][pred] {
                let pick =
                    (0..c)
                        .filter(|&i| !taken[i])
                        .fold(None, |b: Option<usize>, i| match b {
                            Some(b) if score[b] >= score[i] => Some(b),
                            _ => Some(i),
                        });
                if let Some(i) = pick {
                    taken[i] = true;
                    *slot = i;
                }
            }
        }
    }
    // A taken entry's score is -inf.
    let mut entries: Vec<Entry> = Vec::new();
    let expand = |entries: &mut Vec<Entry>, row: u16, p: usize, pred: usize, score: f32| {
        let (mut left, mut bound) = (1.0f32, score);
        for &drawn in &likeliest[p][pred] {
            if drawn == usize::MAX || prob[p][pred][drawn] <= 0.0 {
                return;
            }
            let q = prob[p][pred][drawn];
            let (own, cap) = (model.own(q, p).min(left), left);
            left -= own;
            bound = bound.min(score * own);
            let odds = RowOdds {
                chance: bound,
                feature: logit(q),
                cap,
            };
            entries.push((bound, row, p, drawn, odds));
        }
    };
    let anchor_odds = RowOdds {
        chance: 1.0,
        feature: f32::INFINITY,
        cap: 1.0,
    };
    let mut rows = vec![(anchor, 0u16, anchor_odds)];
    if positions > 0 {
        expand(&mut entries, 0, 0, 0, 1.0);
    }
    while rows.len() < most {
        let Some((at, &(score, parent, p, i, odds))) = entries
            .iter()
            .enumerate()
            .filter(|e| e.1.0 > f32::NEG_INFINITY)
            .fold(None, |b: Option<(usize, &Entry)>, e| match b {
                Some(b) if b.1.0 >= e.1.0 => Some(b),
                _ => Some(e),
            })
        else {
            break;
        };
        entries[at].0 = f32::NEG_INFINITY;
        let row = rows.len() as u16;
        rows.push((cand(p, i) as u32, parent, odds));
        if p + 1 < positions {
            expand(&mut entries, row, p + 1, i, score);
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    /// LARCH_DRAFT_FUSE's layout of both fixtures: every layer's q, k and v, and gate and up, back
    /// to back where the fused views say, every weight moved once and inside the file's device
    /// bytes, no two overlapping.
    #[test]
    fn a_fused_layout_keeps_every_weight() {
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
        for name in ["dflash-tiny.gguf", "dflash2-tiny.gguf"] {
            let sh = super::DraftShape::read(&std::path::Path::new(data).join(name)).unwrap();
            let (laid, mut moves) = super::fuse_layout(&sh).expect(name);
            for l in &laid.layers {
                let end = |w: &super::W| w.off + w.dtype.bytes((w.shape[0] * w.shape[1]) as u64);
                let (qkv, kv, gu) = (l.qkv.unwrap(), l.kv.unwrap(), l.gate_up.unwrap());
                assert_eq!((qkv.off, end(&l.wq)), (l.wq.off, l.wk.off), "{name}");
                assert_eq!(
                    (kv.off, end(&l.wk), end(&qkv)),
                    (l.wk.off, l.wv.off, end(&l.wv))
                );
                assert_eq!(
                    (gu.off, end(&l.gate), end(&gu)),
                    (l.gate.off, l.up.off, end(&l.up))
                );
            }
            let mut from: Vec<_> = moves.iter().map(|m| m.0).collect();
            from.sort_unstable();
            from.dedup();
            assert_eq!(from.len(), moves.len(), "{name}: a weight moved twice");
            moves.sort_unstable_by_key(|m| m.1);
            assert!(
                moves.windows(2).all(|m| m[0].1 + m[0].2 <= m[1].1),
                "{name}"
            );
            assert!(moves.iter().all(|m| m.1 + m.2 <= sh.data), "{name}");
        }
    }

    /// LARCH_DRAFT_PLANES converts the projections the dense planes kernels take and nothing else
    /// (the fixture's 64- and 128-input rows take none), a fused group all or none: each span at
    /// its weight's device place and of its bytes, the fused views' dtypes their members'.
    #[test]
    fn planes_convert_whole_tiles_a_fused_group_whole() {
        use larch_kernels::DType;
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
        let sh = super::DraftShape::read(&std::path::Path::new(data).join("dflash2-tiny.gguf"));
        let (mut sh, _) = super::fuse_layout(&sh.unwrap()).unwrap();
        assert!(super::to_planes(&sh).unwrap().1.is_empty());
        let l = &mut sh.layers[0];
        let ws = [
            &mut l.wq,
            &mut l.wk,
            &mut l.wv,
            &mut l.wo,
            &mut l.gate,
            &mut l.up,
            &mut l.down,
        ];
        // up's 96 rows are not whole tiles, so neither gate nor up converts.
        for (w, rows) in ws.into_iter().zip([128, 64, 64, 64, 128, 96, 64]) {
            w.shape = [rows, 256];
        }
        let (planes, spans) = super::to_planes(&sh).unwrap();
        let (l, pl, q8) = (&planes.layers[0], DType::PlQ8_0, DType::Q8_0);
        let dtypes = [l.wq, l.wk, l.wv, l.wo, l.down].map(|w| w.dtype);
        assert_eq!(dtypes, [pl; 5]);
        assert_eq!([l.gate.dtype, l.up.dtype], [q8; 2]);
        let views = [l.qkv, l.kv, l.gate_up].map(|v| v.map(|w| w.dtype));
        assert_eq!(views, [Some(pl), Some(pl), Some(q8)]);
        assert!((planes.layers[1..].iter()).all(|l| l.wq.dtype == q8 && l.down.dtype == q8));
        let row = q8.bytes(256);
        let want = [
            (l.wq, 128),
            (l.wk, 64),
            (l.wv, 64),
            (l.wo, 64),
            (l.down, 64),
        ];
        let want: Vec<_> = want.iter().map(|&(w, rows)| (w.off, rows * row)).collect();
        let got: Vec<_> = spans.iter().map(|s| (s.off, s.bytes)).collect();
        assert_eq!(got, want);
        assert!((spans.iter()).all(|s| s.native == q8 && s.k == 256 && s.tile == 64 * row));
    }

    /// LARCH_DRAFT_ROWS cuts a DFlash2 block to its first rows, never past the trained block or
    /// under the anchor and one guess; a DFlash (v1) block keeps its rows.
    #[test]
    fn draft_rows_cut_only_a_dflash2_block() {
        assert_eq!(cut_rows(16, true, Some(8)), 8);
        assert_eq!(cut_rows(16, true, Some(40)), 16);
        assert_eq!(cut_rows(16, true, Some(1)), 2);
        assert_eq!(cut_rows(16, true, None), 16);
        assert_eq!(cut_rows(16, false, Some(8)), 16);
    }

    /// LARCH_DRAFT_SCRATCH_BLOCK holds a block's own rows for each block, never fewer than ROWS
    /// (observe's and a ring rebuild's pass); unset, ROWS a block as before.
    #[test]
    fn scratch_rows_follow_the_block_under_the_switch() {
        assert_eq!(held_rows(8, 6, false), 6 * ROWS);
        assert_eq!(held_rows(8, 6, true), 48);
        assert_eq!(held_rows(8, 1, true), ROWS);
        assert_eq!(held_rows(8, 0, true), ROWS);
        assert_eq!(held_rows(16, 3, true), 3 * ROWS);
        assert_eq!(held_rows(4, 3, true), ROWS);
    }

    /// A DFlash2 ask runs its whole block, or under LARCH_DRAFT_ASKED_ROWS its anchor and the
    /// guesses asked, which a whole block's ask of block - 1 guesses equals; a DFlash ask runs its
    /// anchor and guesses either way.
    #[test]
    fn a_dflash2_ask_runs_its_guesses_rows_under_the_switch() {
        assert_eq!(ask_rows(8, 4, true, false), 8);
        assert_eq!(ask_rows(8, 4, true, true), 5);
        assert_eq!(ask_rows(8, 7, true, true), 8);
        assert_eq!(ask_rows(8, 1, true, true), 2);
        assert_eq!(ask_rows(16, 3, false, false), 4);
        assert_eq!(ask_rows(16, 3, false, true), 4);
    }

    use super::*;

    /// A wide pass takes no more rows than a short window's ring has slots: 64 for a window of 1.
    #[test]
    fn a_wide_pass_names_each_slot_once() {
        let dev = Device::open(larch_kernels::CPU).unwrap();
        let s = Stream::new(&dev).unwrap();
        let path = std::env::temp_dir().join(format!("larch-pass-{}.gguf", std::process::id()));
        for (window, want) in [(1, 64), (100, METAL_MATRIX_ROWS)] {
            let windows = Value::Arr(vec![Value::U32(window); 2]);
            let gguf = crate::tiny::dflash_gguf_with(7, "attention.sliding_window", windows);
            std::fs::write(&path, gguf).unwrap();
            let mut d = DflashDrafter::load_for(&path, &dev, &s, 8).unwrap();
            let c = d.cache(&dev, &s, 1024).unwrap();
            d.set_observe_wide(true);
            assert_eq!(d.pass_rows(&c), want, "window {window}");
            d.set_observe_wide(false);
            assert_eq!(d.pass_rows(&c), ROWS, "window {window}");
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// The narrower tier holds while the anchor and the 63 tokens before it lie below it or among
    /// the specials; one token between, in that window, gives the wider tier back, and one past the
    /// wider tier the whole vocabulary.
    #[test]
    fn the_draft_vocabulary_follows_the_window() {
        if std::env::var_os("LARCH_DRAFT_VOCAB").is_some()
            || std::env::var_os("LARCH_DRAFT_NARROW").is_some()
        {
            return;
        }
        let (v, sub, narrow) = (QWEN35_VOCAB, QWEN35_DRAFT_VOCAB, QWEN35_NARROW_VOCAB);
        let (past, cjk, special) = (sub as u32, narrow as u32, QWEN35_SPECIALS as u32 + 46);
        let mut text = vec![past; 1];
        text.extend([7u32; 63]);
        assert_eq!(draft_vocab(v, 9, &text), narrow, "past the window");
        assert_eq!(draft_vocab(v, 9, &text[..0]), narrow, "nothing before");
        assert_eq!(
            draft_vocab(v, cjk - 1, &text),
            narrow,
            "the narrower tier's last"
        );
        assert_eq!(
            draft_vocab(v, cjk, &text),
            sub,
            "the anchor in the wider tier"
        );
        assert_eq!(draft_vocab(v, past, &text), v, "the anchor");
        text[1] = cjk;
        assert_eq!(
            draft_vocab(v, 9, &text),
            sub,
            "the window's first in the wider tier"
        );
        text[1] = past;
        assert_eq!(draft_vocab(v, 9, &text), v, "the window's first");
        text[1] = special;
        assert_eq!(draft_vocab(v, special, &text), narrow, "specials");
        assert_eq!(draft_vocab(1000, 9, &text[1..]), 1000, "another vocabulary");
    }

    /// LARCH_DRAFT_VOCAB's rows: whole tiles of 64 at least a tile, at most the head, so a head in
    /// planes form is never asked for a part tile (Metal refuses one: 1,000 rows failed the draft).
    /// Every tier is whole tiles already.
    #[test]
    fn a_fixed_draft_vocabulary_is_whole_tiles() {
        let v = QWEN35_VOCAB;
        assert_eq!(whole_tiles(1000, v), 1024);
        assert_eq!(whole_tiles(1024, v), 1024);
        assert_eq!(whole_tiles(1, v), 64);
        assert_eq!(whole_tiles(-5, v), 64);
        assert_eq!(whole_tiles(v - 1, v), v);
        assert_eq!(whole_tiles(v + 9, v), v);
        assert_eq!(
            whole_tiles(1000, 1000),
            1000,
            "a head shorter than the tiles"
        );
        for tier in [
            QWEN35_VOCAB,
            QWEN35_DRAFT_VOCAB,
            QWEN35_NARROW_VOCAB,
            QWEN35_SHORT_VOCAB,
        ] {
            assert_eq!(tier % VOCAB_TILE, 0, "{tier}");
        }
    }

    /// Under the narrow design a round scores every ask over the widest tier any of them needs, so
    /// an ask beside a wider one is scored as it would be alone over that tier; off, each its own.
    #[test]
    fn a_round_scores_every_ask_over_the_widest_tier_it_needs() {
        let (sub, narrow) = (QWEN35_DRAFT_VOCAB, QWEN35_NARROW_VOCAB);
        let own = [narrow, sub, narrow];
        assert_eq!(batch_vocabs(own.into_iter(), true), [sub; 3]);
        assert_eq!(batch_vocabs(own.into_iter(), false), own);
        assert_eq!(batch_vocabs([narrow; 2].into_iter(), true), [narrow; 2]);
        assert!(batch_vocabs(std::iter::empty(), true).is_empty());
    }

    /// The MTP block's guesses score the short tier where a draft would score the narrow one and
    /// the switch is on, and every other tier as a draft would.
    #[test]
    fn the_mtp_block_scores_the_short_tier_inside_the_narrow_one() {
        let (v, sub, narrow) = (QWEN35_VOCAB, QWEN35_DRAFT_VOCAB, QWEN35_NARROW_VOCAB);
        assert_eq!(short_tier(narrow, true), QWEN35_SHORT_VOCAB, "narrow, on");
        assert_eq!(short_tier(narrow, false), narrow, "narrow, off");
        for nv in [sub, v, 1000, QWEN35_SHORT_VOCAB] {
            assert_eq!(short_tier(nv, true), nv, "{nv}");
        }
    }

    /// A Q8_0 `[vocab, rank]` codebook of scale 1 and `code(row, j)` codes.
    fn book(vocab: usize, rank: usize, code: impl Fn(usize, usize) -> i8) -> Vec<u8> {
        let mut b = Vec::new();
        for r in 0..vocab {
            for blk in 0..rank / 32 {
                b.extend(0x3c00u16.to_le_bytes());
                b.extend((0..32).map(|j| code(r, blk * 32 + j) as u8));
            }
        }
        b
    }

    /// Preorder keeps each row's parent and token, puts a row's subtree right after it and its
    /// children in drawn order: best-first rows 0 (anchor), 1 <- 0, 2 <- 0, 3 <- 1, 4 <- 2, 5 <- 1
    /// become 1 <- 0, 3 <- 1, 5 <- 1, then 2 <- 0, 4 <- 2.
    #[test]
    fn a_tree_in_preorder() {
        let rows = [(9, 0), (11, 0), (12, 0), (13, 1), (14, 2), (15, 1)].map(|(t, p)| {
            let odds = RowOdds {
                chance: t as f32,
                ..RowOdds::default()
            };
            (t, p, odds)
        });
        let (tokens, parents, chances) = preorder(&rows);
        assert_eq!(tokens, [11, 13, 15, 12, 14]);
        assert_eq!(parents, [0, 1, 1, 0, 4]);
        let chances: Vec<f32> = chances.iter().map(|o| o.chance).collect();
        assert_eq!(chances, [11.0, 13.0, 15.0, 12.0, 14.0]);
    }

    /// The tree holds the anchor first, each row after its parent, at most `most` rows, and with
    /// room for every row, the chain [`select`] walks as the path of each row's likeliest child.
    #[test]
    fn the_tree_holds_the_selector_chain() {
        let (vocab, rank, top_k, positions) = (40usize, 32usize, 4usize, 7usize);
        let hash = |a: usize, b: usize| ((a * 2654435761 + b * 40503 + 17) % 255) as i32 - 127;
        let host = V2Host {
            pred: book(vocab, rank, |r, j| (hash(r, j) / 8) as i8),
            succ: book(vocab, rank, |r, j| (hash(j, r + 3) / 8) as i8),
        };
        let mut ids = vec![-1i32; positions * 64];
        let mut vals = vec![0f32; positions * 64];
        for p in 0..positions {
            for i in 0..top_k {
                ids[p * 64 + i] = ((p * 7 + i * 5 + 1) % vocab) as i32;
                vals[p * 64 + i] = 2.0 - i as f32 * 0.5;
            }
        }
        let sel: Vec<f32> = (0..positions * rank)
            .map(|i| (hash(i, 9) as f32) / 4000.0)
            .collect();
        let chain = select((rank, top_k), &host, 3, &ids, &vals, &sel);
        assert_eq!(chain.len(), positions);
        let prior = &Acceptance::PRIOR;
        let small = tree((rank, top_k), &host, 3, &ids, &vals, &sel, TREE_ROWS, prior);
        assert!(small.len() <= TREE_ROWS && small.len() > positions);
        assert_eq!((small[0].0, small[0].1, small[0].2.chance), (3, 0, 1.0));
        for (i, &(_, parent, odds)) in small.iter().enumerate().skip(1) {
            let chance = odds.chance;
            assert!(usize::from(parent) < i, "row {i} after its parent");
            assert!(
                chance > 0.0 && chance <= small[parent as usize].2.chance,
                "row {i}'s chance"
            );
            assert!(
                chance <= small[i - 1].2.chance,
                "row {i} grew after a likelier row"
            );
            assert!(
                odds.feature.is_finite() && odds.cap > 0.0 && odds.cap <= 1.0,
                "row {i}"
            );
        }
        let all = tree((rank, top_k), &host, 3, &ids, &vals, &sel, 10_000, prior);
        let (mut at, mut path) = (0u16, Vec::new());
        while let Some(child) = (1..all.len()).find(|&r| all[r].1 == at) {
            path.push(all[child].0);
            at = child as u16;
        }
        assert_eq!(path, chain.iter().map(|c| c.0).collect::<Vec<_>>());
    }
}
