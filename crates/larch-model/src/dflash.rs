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

use larch_kernels::{Buffer, DType, Device, KError, KvPool, SampleParams, Stream, Tensor, ops};
use larch_records::LoadError;

use crate::gguf::{self, Gguf, Value, code};
use crate::odds::{Acceptance, RowOdds, logit};
use crate::transformer::{backend, fit_err, flat};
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
}

/// One sequence's draft context: K and V of every observed position in every draft layer.
pub struct DraftCache {
    k: Buffer,
    v: Buffer,
    /// i32 `[ROWS, pages]`: page i is block i, in one row per block row (attn_decode's table).
    table: Buffer,
    pages: u32,
    len: u32,
    /// Its pages are a ring over the positions (every layer sliding): position p in slot p % slots.
    ring: bool,
    /// The furthest [`DraftCache::truncate`] cuts back and keeps its window (a ring's).
    max_cut: u32,
    /// A ring's f32 `[ctx_slots, d]` ring of each position's context row (fc's output), position p
    /// in row p % ctx_slots: a cut back past `max_cut`, a chat's next turn past the last turn's
    /// answer, rebuilds the window's K and V from them instead of forgetting every position.
    ctx: Option<Buffer>,
    ctx_slots: u32,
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

    /// Forgets every position from `len` on (rejected rows, or a sequence cut back); a ring cut
    /// back past what it still holds forgets every position.
    pub fn truncate(&mut self, len: u32) {
        let cut = self.len.saturating_sub(len);
        // The rows the window before `len` needs, still in the context ring.
        let kept = self.max_cut + self.ctx_slots.saturating_sub(self.pages * PAGE);
        self.len = match (cut > self.max_cut, cut > kept) {
            (false, _) => self.len.min(len),
            (true, false) => {
                // The window before `len` needs its last `need` positions; of them, only those
                // whose slots the cut positions took (before old len - slots) lost their K and V.
                let slots = self.pages * PAGE;
                let need = slots - self.max_cut;
                let lost = len.saturating_sub(need)..self.len.saturating_sub(slots).min(len);
                let lost = match self.rebuild.take() {
                    Some(r) => r.start.min(lost.start)..r.end.max(lost.end).min(len),
                    None => lost,
                };
                self.rebuild = (!lost.is_empty()).then_some(lost);
                len
            }
            (true, true) => {
                self.rebuild = None;
                0
            }
        };
    }
}

/// Positions a ring's context rows keep past its K and V ring: how far back a chat's next turn may
/// cut it (the last turn's answer) and keep guessing with its context. 8 KiB a position at d 2048.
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
}

/// What a DFlash2 draft adds to a DFlash one.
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

    /// The target layers whose residuals it observes.
    pub fn target_layers(&self) -> &[u16] {
        &self.target_layers
    }

    /// [`DraftCache`] bytes per position: K and V of every layer, f16.
    pub fn cache_bytes_per_position(&self) -> u64 {
        4 * self.layers.len() as u64 * (self.kv_heads * self.head_dim) as u64
    }

    /// A ring [`DraftCache`]'s context rows beside its K and V ([`CTX_EXTRA`]): f32 rows of the
    /// window, its blocks and the cut a next turn may make; 0 without a ring.
    pub fn context_bytes(&self) -> u64 {
        match self.ring() {
            true => 4 * self.d as u64 * u64::from(self.ctx_slots()),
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
        self.data + Scratch::sizes(self, rows_for(blocks)).iter().sum::<u64>()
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
            let host = [v.pred.0, v.succ.0];
            if (g.tensors.iter()).any(|t| !host.contains(&t.offset) && t.offset + t.bytes > end) {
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

impl Scratch {
    /// Each buffer's bytes, in field order.
    fn sizes(sh: &DraftShape, rows: i64) -> [u64; 21] {
        let (d, ffn, taps) = (sh.d, sh.ffn, sh.target_layers.len() as i64);
        let (qd, kvd) = (sh.heads * sh.head_dim, sh.kv_heads * sh.head_dim);
        let buf = |t: DType, cols: i64| t.bytes((rows * cols) as u64);
        let (f16, f32) = (DType::F16, DType::F32);
        [
            buf(f32, d),
            buf(f16, d),
            buf(f16, qd),
            buf(f16, kvd),
            buf(f16, kvd),
            buf(f16, qd),
            buf(f16, d),
            buf(f16, ffn),
            buf(f16, ffn),
            buf(f16, ffn),
            buf(f32, taps * d),
            buf(f16, taps * d),
            buf(f32, d),
            buf(f32, sh.vocab),
            buf(f32, 129),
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
    /// Rows its activations hold: [`ROWS`] a block it was loaded for.
    cap: i64,
    /// The backend refused a block's `larch_attn` span (a window or a mask): its rows attend as
    /// decode rows from then on.
    rows_attend: AtomicBool,
}

/// Rows of `blocks` blocks' activations, one block at least.
fn rows_for(blocks: u32) -> i64 {
    ROWS * i64::from(blocks.max(1))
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
    /// Loads a drafter GGUF onto `dev`, with activations for one block.
    pub fn load(path: &Path, dev: &Device, s: &Stream) -> Result<DflashDrafter, LoadError> {
        Self::load_for(path, dev, s, 1)
    }

    /// [`DflashDrafter::load`] with activations for `blocks` blocks of [`ROWS`] rows, so one
    /// [`DflashDrafter::propose_many`] drafts for at least that many sequences (more when the
    /// drafter's block is shorter than [`ROWS`]).
    pub fn load_for(
        path: &Path,
        dev: &Device,
        s: &Stream,
        blocks: u32,
    ) -> Result<DflashDrafter, LoadError> {
        let (mut f, sh) = open(path)?;
        let cap = rows_for(blocks);
        let data = sh.data;

        // ponytail: uploaded, not wrapped as the target is on Metal; wrap it if the drafter's
        // load time or its second copy in host memory shows.
        let alloc = |b: u64| Buffer::alloc(dev, b.max(1)).map_err(|e| fit_err(dev, b, e));
        let weights = alloc(data)?;
        f.seek(SeekFrom::Start(sh.data_offset))
            .map_err(|_| LoadError::Io)?;
        let mut staging = vec![0u8; CHUNK.min(data as usize)];
        for at in (0..data).step_by(CHUNK) {
            let c = &mut staging[..CHUNK.min((data - at) as usize)];
            f.read_exact(c).map_err(|_| LoadError::Io)?;
            s.upload(&weights, at, c).map_err(backend)?;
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
        Ok(DflashDrafter {
            weights,
            sh,
            sc,
            v2,
            cap,
            rows_attend: AtomicBool::new(false),
        })
    }

    /// The target layers whose output residuals [`DflashDrafter::observe`] takes, in its order: the
    /// engine's [`crate::Taps::layers`].
    pub fn target_layers(&self) -> &[u16] {
        &self.sh.target_layers
    }

    /// Whether it drafts for a target of config `c`: the same width and vocabulary, and target
    /// layers it has.
    pub fn fits(&self, c: &crate::ModelConfig) -> bool {
        self.sh.d == i64::from(c.d_model)
            && self.sh.vocab == i64::from(c.vocab)
            && self
                .sh
                .target_layers
                .iter()
                .all(|&l| u32::from(l) < c.n_layers)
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
        max_positions
            .checked_add(self.sh.block)
            .ok_or(KError::InvalidArg)?;
        let (pages, ring) = (self.sh.cache_pages(max_positions), self.sh.ring());
        let bytes = self.sh.cache_bytes_per_position() / 2 * u64::from(pages * PAGE);
        let ctx_slots = if ring { self.sh.ctx_slots() } else { 0 };
        let ctx = match ring {
            true => Some(Buffer::alloc(dev, self.sh.context_bytes())?),
            false => None,
        };
        let table = Buffer::alloc(dev, 4 * ROWS as u64 * u64::from(pages))?;
        let ids: Vec<i32> = (0..ROWS).flat_map(|_| 0..pages as i32).collect();
        s.upload(&table, 0, &ids)?;
        Ok(DraftCache {
            k: Buffer::alloc(dev, bytes)?,
            v: Buffer::alloc(dev, bytes)?,
            table,
            pages,
            len: 0,
            ring,
            // What a ring keeps past its window and the block a propose writes after it.
            max_cut: match ring {
                true => (pages * PAGE).saturating_sub(self.sh.window + 2 * self.sh.block + PAGE),
                false => u32::MAX,
            },
            ctx,
            ctx_slots,
            rebuild: None,
        })
    }

    fn t(&self, w: W) -> Result<Tensor<'_>, KError> {
        Tensor::new(&self.weights, w.off, w.dtype, &w.shape[..w.ndim])
    }

    fn pool<'a>(&self, c: &'a DraftCache) -> KvPool<'a> {
        KvPool {
            k: &c.k,
            v: &c.v,
            n_blocks: c.pages,
            block_tokens: PAGE,
            n_layers: self.sh.layers.len() as u32,
            n_kv_heads: self.sh.kv_heads as u32,
            head_dim: self.sh.head_dim as u32,
            dtype: DType::F16,
        }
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
            v.extend(p.map(|p| if c.ring { p % slots } else { p } as i32));
        }
        for &(_, _, rows) in parts {
            let all = ((1u64 << rows as u32) - 1) as i32;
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
            .flat_map(|r| {
                let first = self.window_page(c.len + r);
                (first..first + cols).map(|p| match c.ring {
                    true => (p % c.pages) as i32,
                    false => p.min(c.pages - 1) as i32,
                })
            })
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
        let k = self.sh.target_layers.len() as i64;
        let (d, eps) = (self.sh.d, self.sh.eps);
        let n = taps.shape()[0] / k;
        let take = rows.len() as u32;
        let fits = taps.dtype() == DType::F32
            && taps.shape() == [n * k, d]
            && rows.iter().all(|&r| i64::from(r) < n)
            && (c.ring || c.len + take + self.sh.block <= c.pages * PAGE);
        if !fits {
            return Err(KError::InvalidArg);
        }
        self.rebuild(s, c)?;
        let (sc, pool, rope) = (&self.sc, self.pool(c), self.rope());
        // ponytail: 16-row mmvq slices re-read fc, k and v (~130 MB on an 8B drafter) per slice of a
        // prefill chunk; dequant + gemm when a long prompt's prefill profile shows it.
        for a in (0..i64::from(take)).step_by(ROWS as usize) {
            let m = (i64::from(take) - a).min(ROWS);
            // Row r, block j of the gather: tap j of row rows[a + r], so `cat` is [m, taps * d].
            let ids: Vec<i32> = (0..m)
                .flat_map(|r| {
                    (0..k).map(move |j| (j * n + i64::from(rows[(a + r) as usize])) as i32)
                })
                .collect();
            let [pos, _, _, slots, ..] = self.aux(s, &ids, &[(c, c.len + a as u32, m)])?;
            let gather = Tensor::new(&sc.aux, 0, DType::I32, &[m * k])?;
            let cat = Tensor::new(&sc.cat, 0, DType::F32, &[m * k, d])?;
            ops::embed(s, taps, &gather, &cat)?;
            // mmvq reads f16 and no op narrows f32 but a norm: `hidden_norm` after fc is blind to
            // the row's scale, so normalising each concatenated row first changes only its eps.
            let cat16 = Tensor::new(&sc.cat16, 0, DType::F16, &[m, k * d])?;
            let ones = Tensor::new(&sc.ones, 0, DType::F32, &[k * d])?;
            ops::rmsnorm(s, &cat.reshape(&[m, k * d])?, &ones, eps, &cat16)?;
            let ctx = Tensor::new(&sc.ctx, 0, DType::F32, &[m, d])?;
            ops::mmvq(s, &self.t(self.sh.fc)?, &cat16, None, &ctx)?;
            self.keep_ctx(s, c, c.len + a as u32, &ctx)?;
            self.context_kv(s, &pool, &rope, &ctx, &pos, &slots)?;
        }
        c.len += take;
        Ok(())
    }

    /// Every draft layer's K and V of the context rows `ctx` (f32 `[m, d]`, fc's output) at
    /// positions `pos`, into the cache's `slots`.
    fn context_kv(
        &self,
        s: &Stream,
        pool: &KvPool,
        rope: &ops::RopeParams,
        ctx: &Tensor,
        pos: &Tensor,
        slots: &Tensor,
    ) -> Result<(), KError> {
        let (sc, d, hd, eps) = (&self.sc, self.sh.d, self.sh.head_dim, self.sh.eps);
        let m = ctx.shape()[0];
        let hc = Tensor::new(&sc.h, 0, DType::F16, &[m, d])?;
        ops::rmsnorm(s, ctx, &self.t(self.sh.hidden_norm)?, eps, &hc)?;
        let kk = Tensor::new(&sc.k, 0, DType::F16, &[m, self.sh.kv_heads, hd])?;
        let vv = Tensor::new(&sc.v, 0, DType::F16, &[m, self.sh.kv_heads, hd])?;
        for (i, l) in self.sh.layers.iter().enumerate() {
            ops::mmvq(s, &self.t(l.wk)?, &hc, None, &flat(&kk)?)?;
            ops::mmvq(s, &self.t(l.wv)?, &hc, None, &flat(&vv)?)?;
            ops::qk_norm(s, &kk, &self.t(l.k_norm)?, eps)?;
            ops::rope(s, &kk, pos, rope)?;
            ops::kv_write(s, &kk, &vv, slots, pool, i as u32)?;
        }
        Ok(())
    }

    /// A ring cache's context rows `ctx` (f32 `[m, d]`) of positions from `at`, into its context
    /// ring, in at most two runs where it wraps.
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
            let ids = Tensor::new(&self.sc.iota, 0, DType::I32, &[i64::from(run)])?;
            let out = Tensor::new(
                ring,
                4 * d as u64 * u64::from(slot),
                DType::F32,
                &[i64::from(run), d],
            )?;
            ops::embed(s, &from, &ids, &out)?;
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
        let d = self.sh.d;
        let (pool, rope) = (self.pool(c), self.rope());
        let table = Tensor::new(ring, 0, DType::F32, &[i64::from(c.ctx_slots), d])?;
        for p in lost.clone().step_by(ROWS as usize) {
            let m = i64::from((lost.end - p).min(ROWS as u32));
            let ids: Vec<i32> = (0..m as u32)
                .map(|r| ((p + r) % c.ctx_slots) as i32)
                .collect();
            let [pos, _, _, slots, ..] = self.aux(s, &ids, &[(c, p, m)])?;
            let gather = Tensor::new(&self.sc.aux, 0, DType::I32, &[m])?;
            let ctx = Tensor::new(&self.sc.ctx, 0, DType::F32, &[m, d])?;
            ops::embed(s, &table, &gather, &ctx)?;
            self.context_kv(s, &pool, &rope, &ctx, &pos, &slots)?;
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
    /// on its own (the CPU's). Refused as `propose` refuses an ask.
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
    /// convs the row before), DFlash the anchor and the guesses asked.
    fn rows_of(&self, a: &Ask) -> i64 {
        match self.sh.v2 {
            Some(_) => i64::from(self.sh.block),
            None => i64::from(a.n) + 1,
        }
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
                    window_table: window(1)?,
                    at: span_at.rows(k, 1)?,
                    window_at: span_window_at.rows(k, 1)?,
                    rows: span_rows.rows(k, 1)?,
                    mask: masks.rows(start, n)?,
                }),
            };
            each.push(Part {
                pool: self.pool(c),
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
        let bidir = self.sh.v2.is_some();
        let x = Tensor::new(&sc.x, 0, DType::F32, &[rows, d])?;
        let h = Tensor::new(&sc.h, 0, DType::F16, &[rows, d])?;
        let t = Tensor::new(&sc.t, 0, DType::F16, &[rows, d])?;
        let q = Tensor::new(&sc.q, 0, DType::F16, &[rows, nh, hd])?;
        let k = Tensor::new(&sc.k, 0, DType::F16, &[rows, nkv, hd])?;
        let v = Tensor::new(&sc.v, 0, DType::F16, &[rows, nkv, hd])?;
        let attn = Tensor::new(&sc.attn, 0, DType::F16, &[rows, nh, hd])?;
        let ffn = self.sh.layers[0].gate.shape[0];
        let g = Tensor::new(&sc.gate, 0, DType::F16, &[rows, ffn])?;
        let u = Tensor::new(&sc.up, 0, DType::F16, &[rows, ffn])?;
        let act = Tensor::new(&sc.act, 0, DType::F16, &[rows, ffn])?;
        let scale = 1.0 / (hd as f32).sqrt();
        let w = |w: W| self.t(w);
        // LARCH_DRAFT_TILE=1: the block's projections on the check's GEMV (Metal's staged tile reads
        // each weight once for all rows), not decode's. Each reads its weights once for the rows it
        // takes (16, the check's 32), so more asks' rows run in runs of that many.
        let mm = |w: &Tensor, x: &Tensor, out: &Tensor| -> Result<(), KError> {
            let (n, most) = (x.shape()[0], if draft_tile() { 2 * ROWS } else { ROWS });
            for at in (0..n).step_by(most as usize) {
                let (x, out) = (
                    x.rows(at, most.min(n - at))?,
                    out.rows(at, most.min(n - at))?,
                );
                match draft_tile() {
                    true => ops::mmvq_verify(s, w, &x, None, &out)?,
                    false => ops::mmvq(s, w, &x, None, &out)?,
                }
            }
            Ok(())
        };
        // Layer i's attention and FFN of `h` into `t`.
        let attend = |i: usize, l: &Layer| -> Result<(), KError> {
            mm(&w(l.wq)?, &h, &flat(&q)?)?;
            mm(&w(l.wk)?, &h, &flat(&k)?)?;
            mm(&w(l.wv)?, &h, &flat(&v)?)?;
            ops::qk_norm(s, &q, &w(l.q_norm)?, eps)?;
            ops::qk_norm(s, &k, &w(l.k_norm)?, eps)?;
            ops::rope(s, &q, &pos, &rope)?;
            ops::rope(s, &k, &pos, &rope)?;
            for p in &each {
                let (at, n) = (p.start, p.rows);
                // The block's K and V sit past the context, where the next observe overwrites them.
                let (k, v) = (k.rows(at, n)?, v.rows(at, n)?);
                ops::kv_write(s, &k, &v, &p.slots, &p.pool, i as u32)?;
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
            mm(&w(l.gate)?, &h, &g)?;
            mm(&w(l.up)?, &h, &u)?;
            ops::silu_mul(s, &g, &u, &act)?;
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
                let conv = |base: &Tensor, stage, out: &Tensor| -> Result<(), KError> {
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
        // first `nv` rows only ([`draft_vocab`]), one run of asks of the same `nv` at a time.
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
        let nvs: Vec<i64> = (asks.iter())
            .map(|a| draft_vocab(self.sh.vocab, a.anchor, a.before))
            .collect();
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
        if let Some((v, _)) = v2 {
            let sel = Tensor::new(&sc.sel, 0, DType::F32, &[n, v.rank])?;
            mm(&w(v.selector)?, &h.rows(0, n)?, &sel)?;
        }
        // sample_prep's values, ids and LSE lie back to back: one download, one sync.
        let g = n as usize;
        let mut raw = vec![0i32; 129 * g];
        s.download(&sc.top, 0, &mut raw)?;
        let f32s =
            |b: &[i32]| -> Vec<f32> { b.iter().map(|&b| f32::from_bits(b as u32)).collect() };
        let (vals, ids, lse) = (
            f32s(&raw[..64 * g]),
            &raw[64 * g..128 * g],
            f32s(&raw[128 * g..]),
        );
        let sel = match v2 {
            Some((v, _)) => {
                let mut sel = vec![0f32; (n * v.rank) as usize];
                s.download(&sc.sel, 0, &mut sel)?;
                sel
            }
            None => Vec::new(),
        };
        let rank = v2.map_or(0, |(v, _)| v.rank as usize);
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

/// How many of the head's first rows a round scores (the rest of the vocabulary is never guessed,
/// and a guess its check would keep past them misses): LARCH_DRAFT_VOCAB=N gives the first N always.
/// Otherwise, for a Qwen 3.5 or 3.6 vocabulary, the first [`QWEN35_DRAFT_VOCAB`] while `anchor` and
/// the last 63 tokens `before` it each lie below it or among the specials, as Splash keeps its subset
/// (Splash: French text, a tenth of whose tokens lie past it, kept 0.2% fewer tokens a round through
/// this window than over the whole vocabulary), else the whole vocabulary.
// ponytail: one prefix view, so unlike Splash's subset head the specials are not scored and a turn's
// end or `</think>` is never guessed; score their 320 rows too if a bench shows it costs kept tokens.
fn draft_vocab(vocab: i64, anchor: u32, before: &[u32]) -> i64 {
    static N: std::sync::OnceLock<Option<i64>> = std::sync::OnceLock::new();
    let n = N.get_or_init(|| std::env::var("LARCH_DRAFT_VOCAB").ok()?.parse().ok());
    if let Some(n) = *n {
        return n.clamp(64, vocab);
    }
    let inside = |&t: &u32| !(QWEN35_DRAFT_VOCAB..QWEN35_SPECIALS).contains(&i64::from(t));
    let window = &before[before.len().saturating_sub(63)..];
    match vocab == QWEN35_VOCAB && inside(&anchor) && window.iter().all(inside) {
        true => QWEN35_DRAFT_VOCAB,
        false => vocab,
    }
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

fn draft_tile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_TILE").is_ok_and(|v| v == "1"))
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

    use super::*;

    /// The subset holds while the anchor and the 63 tokens before it lie below it or among the
    /// specials; one token between, in that window, gives the whole vocabulary back.
    #[test]
    fn the_draft_vocabulary_follows_the_window() {
        if std::env::var_os("LARCH_DRAFT_VOCAB").is_some() {
            return;
        }
        let (v, sub) = (QWEN35_VOCAB, QWEN35_DRAFT_VOCAB);
        let (past, special) = (sub as u32, QWEN35_SPECIALS as u32 + 46);
        let mut text = vec![past; 1];
        text.extend([7u32; 63]);
        assert_eq!(draft_vocab(v, 9, &text), sub, "past the window");
        assert_eq!(draft_vocab(v, 9, &text[..0]), sub, "nothing before");
        assert_eq!(draft_vocab(v, past, &text), v, "the anchor");
        text[1] = past;
        assert_eq!(draft_vocab(v, 9, &text), v, "the window's first");
        text[1] = special;
        assert_eq!(draft_vocab(v, special, &text), sub, "specials");
        assert_eq!(draft_vocab(1000, 9, &text[1..]), 1000, "another vocabulary");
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
