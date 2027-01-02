//! Qwen 4 (`qwen4exp`), as llama.cpp builds it (`src/models/qwen4exp.cpp`, b13004), on Qwen 3.5's
//! layers ([`qwen35`]):
//! - Hyper-connections: the residual is `hc` streams, f32 `[rows, hc d]`. Before each mixer, each
//!   feed-forward block and the head, `larch_hc_norm` norms every stream (its weights scaled by 1 / hc
//!   at load, which folds llama.cpp's 1 / hc on the down projection and the streams' mean), a down
//!   projection to `rank` (+ `hc` inject rows), silu, an up projection to `hc d` gates, and
//!   `larch_hc_mix` sums the gated streams into the block's input. After the block, `larch_hc_post`
//!   adds 2 sigmoid(inject) times its output to each stream. The head's mix stands in for the output
//!   norm.
//! - The n-gram table (PLE) at one Gated DeltaNet layer, before its mix: each row's last tokens hash
//!   on the host to rows of a table that stays in the file map ([`PleTable`]); their key and value
//!   projections gate the value onto every stream (`larch_ple_gate`), and a causal conv of 4 taps
//!   dilated by 3, run as `larch_gdn_conv` with 10 taps and the gaps zero on a state of its own
//!   ([`qwen35::States`]), adds its silu.
//! - Gated DeltaNet's output gate is sigmoid(z), not silu(z).
//! - Sparse attention (QSA): each attention layer's indexer keeps a raw key a position and, at the
//!   last position of each block of `block`, the block's pooled key (mean, norm, rope to its first
//!   position) in one head of an extra layer of the KV pool ([`Qsa`]), so the engine's moves, saves
//!   and shares of KV carry it; `larch_qsa_attn` attends to the top blocks by indexer score and the
//!   tail, every position while there are no more blocks than the top.
//! - Of the fused entries, the MoE block's run, in their hyper-connected forms (`fused_moe_in`
//!   without its norm, `fused_moe_down` written for the post); the others add into a residual of
//!   one stream or norm it, so they are off.
//! - Under `LARCH_HC_FUSE=1` ([`Qwen4::fuse`]), the mixes take Splash's fused steps
//!   (runtime/model/Qwen4ExpTarget.cpp, kernels/shared/hyper_connection.metal), each the ops' bytes:
//!   a block's posts wait for the next mix, whose `larch_hc_post_norm` adds them before it norms (a
//!   layer's shared and routed experts' outputs both, in the unfused order), and the down projection
//!   applies silu as it stores (`larch_mmvq_silu`), the up projection reading those columns in place.
//!   A decode layer's mix launches go from 13 to 8. A layer's feed-forward posts still run on their
//!   own before the n-gram table's layer, which reads the streams, and after the last layer, whose
//!   streams the head gathers and the taps read ([`Transformer::defers`]).

use super::qsa_pages::Routed;
use super::store::Reader;
use super::*;
use crate::gguf::Value;
use std::fs::File;
use std::sync::Arc;

/// A hyper-connection mix's weights: its norm, f32 `[hc, d]` with 1 / hc folded in, at byte `norm` of
/// [`Qwen4::buf`]; `down` `[rank (+ hc), hc d]`, whose last `hc` rows are the inject where `inject`;
/// `up` `[hc d, rank]`.
#[derive(Clone, Copy)]
pub(super) struct Mix {
    pub norm: u64,
    pub down: W,
    pub up: W,
    pub inject: bool,
}

/// A block's output the streams have not taken yet (Splash's deferred combine): `y`, then `y2`, each times
/// 2 sigmoid(`inject`), which the next mix's `larch_hc_post_norm` adds before it norms.
struct Post<'a> {
    y: Tensor<'a>,
    y2: Option<Tensor<'a>>,
    inject: Tensor<'a>,
}

/// The n-gram table's host side: the table in its part `file` from byte `at`, `row` bytes a row of
/// `dtype`, never on the device; each step's rows read into `bytes` ([`read_table_rows`]) and go to
/// `rows` on the device, `heads` rows a batch row.
struct PleTable {
    file: File,
    /// Positional readers that stay up between steps, for a step's few missing rows.
    readers: RefCell<Reader>,
    at: u64,
    row: u64,
    dtype: DType,
    n: u64,
    bytes: RefCell<Vec<u8>>,
    rows: Buffer,
    /// Rows read before, kept by [`RowCache`] so a repeated n-gram skips the disk.
    cache: RefCell<RowCache>,
}

/// A direct-mapped cache of n-gram table rows: slot `id % slots` holds row `id` (its tag) and its
/// bytes. Agent prompts repeat tool syntax and shared text, so the same n-grams come back across
/// steps and chats; a hit costs a copy, a miss a positional read of about 80 us on a 24 GB M5.
/// The rows are the file's own bytes, so a hit gives the step what a read would.
// ponytail: direct-mapped, no LRU; revisit if a trace shows hot rows evicting each other.
struct RowCache {
    row: usize,
    tags: Vec<u64>,
    data: Vec<u8>,
}

/// The row cache's bytes (rows and tags), as LARCH_PLE_CACHE_MB sets it (0 turns it off).
const PLE_CACHE_MB: usize = 32;

impl RowCache {
    fn new(row: usize) -> RowCache {
        let mb = std::env::var("LARCH_PLE_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(PLE_CACHE_MB);
        let slots = (mb << 20) / (row + 8).max(1);
        RowCache {
            row,
            tags: vec![u64::MAX; slots],
            data: vec![0; slots * row],
        }
    }

    fn slot(&self, id: u64) -> Option<usize> {
        (!self.tags.is_empty()).then(|| (id % self.tags.len() as u64) as usize)
    }

    /// Row `id`'s bytes, if held.
    fn get(&self, id: u64) -> Option<&[u8]> {
        let j = self.slot(id)?;
        (self.tags[j] == id).then(|| &self.data[j * self.row..(j + 1) * self.row])
    }

    fn put(&mut self, id: u64, bytes: &[u8]) {
        if let Some(j) = self.slot(id) {
            self.tags[j] = id;
            self.data[j * self.row..(j + 1) * self.row].copy_from_slice(bytes);
        }
    }
}

/// Gathers each of `ids`' `row`-byte rows into `out` (in order): from `cache` where it holds the
/// row, else read once per distinct id with `read` (ids, out) and kept in the cache.
fn gather_rows(
    cache: &mut RowCache,
    row: usize,
    ids: &[u64],
    out: &mut [u8],
    read: impl FnOnce(&[u64], &mut [u8]) -> Result<(), KError>,
) -> Result<(), KError> {
    let mut miss: Vec<u64> = (ids.iter().copied())
        .filter(|&id| cache.get(id).is_none())
        .collect();
    miss.sort_unstable();
    miss.dedup();
    let mut got = vec![0u8; miss.len() * row];
    if !miss.is_empty() {
        read(&miss, &mut got)?;
    }
    for (&id, dst) in ids.iter().zip(out.chunks_exact_mut(row)) {
        match miss.binary_search(&id) {
            Ok(k) => dst.copy_from_slice(&got[k * row..(k + 1) * row]),
            Err(_) => dst.copy_from_slice(cache.get(id).expect("held, else a miss")),
        }
    }
    for (k, &id) in miss.iter().enumerate() {
        cache.put(id, &got[k * row..(k + 1) * row]);
    }
    Ok(())
}

/// The most missing rows a step reads on the table's persistent readers ([`PleTable::readers`]),
/// one read per row in flight: a decode or check step's few, which spent more starting threads than
/// reading. More, a prompt chunk's, go to [`gguf::read_rows`], whose threads each read a run of rows
/// without a queue hop per row.
const PLE_POOL_ROWS: usize = 256;

/// Rows `ids` of the table at byte `at` of `file`, `row` bytes each, into `out` in order: up to
/// [`PLE_POOL_ROWS`] on `readers` (reading `file`'s bytes), more on [`gguf::read_rows`]. A read
/// that fails or lies past the file's end fails the call (`InvalidArg`), as a short read would not.
fn read_table_rows(
    file: &File,
    readers: &mut Reader,
    at: u64,
    row: u64,
    ids: &[u64],
    out: &mut [u8],
) -> Result<(), KError> {
    let len = usize::try_from(row).map_err(|_| KError::InvalidArg)?;
    if len == 0 || out.len() != ids.len() * len {
        return Err(KError::InvalidArg);
    }
    if ids.len() > PLE_POOL_ROWS {
        return gguf::read_rows(file, at, row, ids, out).map_err(|_| KError::InvalidArg);
    }
    let pieces = (ids.iter())
        .map(|&id| id.checked_mul(row).and_then(|o| o.checked_add(at)))
        .map(|from| from.map(|from| (from, row)))
        .collect::<Option<Vec<_>>>()
        .ok_or(KError::InvalidArg)?;
    readers.read(&pieces, |i, b| {
        let dst = (out.get_mut(i * len..(i + 1) * len))
            .filter(|d| d.len() == b.len())
            .ok_or(KError::InvalidArg)?;
        dst.copy_from_slice(b);
        Ok(())
    })
}

/// The n-gram table's layer: its projections, norms (f32 `[hc, d]`), the hash and the table.
pub(super) struct Ple {
    pub layer: usize,
    key: W,
    value: W,
    norm_key: W,
    norm_query: W,
    norm_conv: W,
    /// f32 `[hc d, kernel]` at this byte of [`Qwen4::buf`]: the conv's taps dilated, the gaps zero.
    pub(super) conv: u64,
    /// The dilated conv's taps: (conv_kernel - 1) * ngram + 1.
    pub kernel: u32,
    /// Per head: (first row, rows) of the table.
    heads: Vec<(u64, u64)>,
    per_gram: usize,
    /// One per n-gram position, the row's own token first.
    mult: Vec<u64>,
    eos: i64,
    image: i64,
    /// A head's row width: the gathered rows of a batch row are `[heads * dim]`.
    dim: i64,
    table: PleTable,
    /// f16 `[max_rows, heads * dim]`: the step's gathered rows, dequantized.
    emb: Buffer,
}

/// An attention layer's indexer: q `[heads idim, d]` and k `[idim, d]` projections, their f32 norms
/// `[idim]`, and where its index lives: head `head` of KV pool layer `layer`.
#[derive(Clone, Copy)]
pub(super) struct Qsa {
    wq: W,
    wk: W,
    q_norm: W,
    k_norm: W,
    layer: u32,
    head: u32,
}

/// The sparse attention's settings and scratch: per attention layer (by its KV layer) its indexer.
pub(super) struct Sparse {
    pub layers: Vec<Option<Qsa>>,
    /// The MTP block's indexer: head 0 of layer 1 of its pool ([`crate::MtpCache`]), whose layer 0
    /// holds its K and V.
    pub mtp: Option<Qsa>,
    /// While the MTP block runs: [`Sparse::mtp`] attends, its rows' pooled positions from this byte
    /// of `pos`.
    pub draft: Cell<Option<u64>>,
    /// Positions a pooled block; the blocks a row keeps once it has more.
    pub block: u32,
    pub top: u32,
    heads: i64,
    idim: i64,
    /// Index heads a KV pool row holds: n_kv_heads head_dim / idim.
    per_row: u32,
    /// f16 `[rows, heads idim]`: the index query.
    iq: Buffer,
    /// f16 `[rows, idim]`: the raw key, then the pooled one.
    key: Buffer,
    /// i32 `[rows, 4]`: each row's pooled key's rope positions ([`crate::HostRows::pooled`]); with
    /// the MTP block, [`crate::MTP_GUESSES`] rows at least.
    pub(super) pos: Buffer,
    /// The history pages on the SSD, under `LARCH_QSA_PAGES`.
    pub(super) pages: Option<super::qsa_pages::Pages>,
}

/// Qwen 4's weights beyond Qwen 3.5's, and their scratch.
pub(super) struct Qwen4 {
    pub hc: i64,
    pub rank: i64,
    /// Per trunk layer, then the MTP block where it loaded, the mixer's and the feed-forward block's mix.
    pub mixes: Vec<[Mix; 2]>,
    pub head: Mix,
    /// The MTP block's own head mix, where it loaded.
    pub mtp_head: Option<Mix>,
    pub ple: Option<Ple>,
    pub qsa: Option<Sparse>,
    /// The rows [`Model::host_rows`] staged for the next pass.
    pub primed: Cell<Option<i64>>,
    /// `LARCH_HC_FUSE` at load ([`larch_kernels::Routes::hc_fuse`]): the mixes take the fused steps.
    pub fuse: bool,
    /// The f32 norms and conv kernel.
    pub(super) buf: Buffer,
    /// f32 `[rows, hc d]`: the streams.
    pub(super) xw: Buffer,
    /// f16 `[rows, hc d]` (sized f32: the head's gathered rows pass through it): the normed streams.
    pub(super) xn: Buffer,
    /// f16 `[rows, hc d]`: the gates; under [`Qwen4::fuse`], from a feed-forward block's end to the next
    /// layer's first mix, the shared expert's output `[rows, d]` waiting for its post.
    pub(super) gate: Buffer,
    /// f16 `[rows, rank + hc]`: the down projection, then its silu `[rows, rank]` in `lo` (in place under
    /// [`Qwen4::fuse`] where the fused step runs).
    lo_inj: Buffer,
    lo: Buffer,
    /// i32 `0..max_rows`.
    iota: Buffer,
}

/// Rows `r0..r0 + n` of matrix `w`.
pub(super) fn rows_of(w: W, r0: i64, n: i64) -> W {
    W {
        off: w.off + w.dtype.bytes((r0 * w.shape[1]) as u64),
        shape: [n, w.shape[1]],
        ..w
    }
}

/// The GGUF's u32 key `k` of `qwen4exp`, at least 1.
fn need_u32(g: &Gguf, k: &str) -> Result<u32, LoadError> {
    g.get(&format!("qwen4exp.{k}"))
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or(LoadError::BadGguf(code::KEY, 0))
}

/// The GGUF's integer array `k` of `qwen4exp`, `n` entries at least (llama.cpp's
/// `qwen4exp_require_arr_len`), the first `n` of them.
fn arr_u64(g: &Gguf, k: &str, n: usize) -> Result<Vec<u64>, LoadError> {
    let bad = LoadError::BadGguf(code::KEY, 0);
    let a = g
        .get(&format!("qwen4exp.{k}"))
        .and_then(Value::as_arr)
        .ok_or(bad)?;
    if a.len() < n {
        return Err(bad);
    }
    a[..n].iter().map(|v| v.as_u64().ok_or(bad)).collect()
}

/// The loader's views of the file: a quant matrix or f32 vector by name and shape, a float matrix as
/// an f16 side copy, and a tensor's bytes read from the file.
pub(super) struct Finds<'a> {
    pub need: By<'a, W>,
    pub side: By<'a, W>,
    pub read: By<'a, Vec<u8>>,
}

/// A loader's view of a tensor by name and shape.
pub(super) type By<'a, T> = &'a dyn Fn(&str, &[i64]) -> Result<T, LoadError>;

impl Qwen4 {
    /// A load on a device that lacks Qwen 4's own calls (a GPU backend may answer them UNSUPPORTED)
    /// is refused here with UnsupportedArch, not at its first step: `larch_hc_norm`, and with sparse
    /// attention `larch_qsa_attn`, each a one-row call on zeros in buffers of their own. A device
    /// that cannot dequantize the n-gram table's type (an IQ4_NL table on a backend without i-quants)
    /// is refused with UnsupportedQuant.
    pub(super) fn refuse_unsupported(&self, dev: &Device, s: &Stream) -> Result<(), LoadError> {
        if let Some(t) = self.ple.as_ref().map(|p| (&p.table, p.dim)) {
            let ((table, dim), bad) = (t, LoadError::BadGguf(code::TENSOR, 0));
            let row = table
                .dtype
                .checked_bytes(dim as u64)
                .ok_or(bad)?
                .next_multiple_of(16);
            let ran = (|| {
                let b = Buffer::alloc(dev, row + 2 * dim as u64)?;
                s.upload(&b, 0, &vec![0u8; (row + 2 * dim as u64) as usize])?;
                let out = Tensor::new(&b, row, DType::F16, &[1, dim])?;
                ops::dequant(s, &Tensor::new(&b, 0, table.dtype, &[1, dim])?, &out)?;
                s.sync()
            })();
            match ran {
                Err(KError::Unsupported) => {
                    let ty = gguf::ggml_type(table.dtype).unwrap_or(0);
                    return Err(LoadError::UnsupportedQuant(ty));
                }
                r => r.map_err(backend)?,
            }
        }
        let ran = (|| {
            // x f32 [1, 32] at 0, w f32 [1, 32] at 128, out f16 [1, 32] at 256; q, iq and out f16
            // [1, 1, 32] at 512, 576 and 640; the block table i32 [1, 1] at 768, lens i32 [1] at 832.
            let b = Buffer::alloc(dev, 1024)?;
            s.upload(&b, 0, &[0u8; 1024])?;
            let f32_row = |at| Tensor::new(&b, at, DType::F32, &[1, 32]);
            ops::hc_norm(
                s,
                &f32_row(0)?,
                &f32_row(128)?,
                1e-6,
                &Tensor::new(&b, 256, DType::F16, &[1, 32])?,
            )?;
            if self.qsa.is_some() {
                // One block of 16 positions, one head of 32; a zero length is a padding row.
                let (k, v) = (Buffer::alloc(dev, 1024)?, Buffer::alloc(dev, 1024)?);
                s.upload(&k, 0, &[0u8; 1024])?;
                s.upload(&v, 0, &[0u8; 1024])?;
                let pool = KvPool {
                    k: &k,
                    v: &v,
                    n_blocks: 1,
                    block_tokens: 16,
                    n_layers: 1,
                    n_kv_heads: 1,
                    head_dim: 32,
                    dtype: DType::F16,
                };
                let head = |at| Tensor::new(&b, at, DType::F16, &[1, 1, 32]);
                let (table, lens) = (
                    Tensor::new(&b, 768, DType::I32, &[1, 1])?,
                    Tensor::new(&b, 832, DType::I32, &[1])?,
                );
                ops::qsa_attn(
                    s,
                    &head(512)?,
                    &head(576)?,
                    &pool,
                    &pool,
                    0,
                    0,
                    0,
                    &table,
                    None,
                    &lens,
                    4,
                    1,
                    1.0,
                    &head(640)?,
                )?;
            }
            s.sync()
        })();
        match ran {
            Err(KError::Unsupported) => Err(LoadError::UnsupportedArch),
            r => r.map_err(backend),
        }
    }

    /// A `qwen4exp` GGUF's hyper-connections and n-gram table for `layers` trunk layers, `rows` rows a
    /// step; None for any other arch. `BadGguf` for a missing key or tensor, as llama.cpp refuses them.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        g: &Gguf,
        c: &ModelConfig,
        file: &gguf::ModelFile,
        nextn: bool,
        h: &qwen35::Hybrid,
        f: Finds,
        rows: i64,
        dev: &Device,
        s: &Stream,
    ) -> Result<Option<Qwen4>, LoadError> {
        if c.arch != Arch::Qwen4 {
            return Ok(None);
        }
        let (hc, rank) = (
            i64::from(c.hc),
            i64::from(need_u32(g, "hyper_connection.low_rank")?),
        );
        let d = i64::from(c.d_model);
        let wide = hc * d;
        let alloc =
            |bytes: u64| Buffer::alloc(dev, bytes.max(1)).map_err(|e| fit_err(dev, bytes, e));
        // The norms with 1 / hc folded in, in mix order, then the conv kernel.
        let mut host: Vec<f32> = Vec::new();
        let mut norm = |name: &str| -> Result<u64, LoadError> {
            let raw = (f.read)(name, &[wide])?;
            // `read` checks the shape only, and these bytes are taken as f32.
            if let Some(t) = g.tensor(name).filter(|t| t.ggml_type != 0) {
                return Err(LoadError::UnsupportedQuant(t.ggml_type));
            }
            let at = DType::F32.bytes(host.len() as u64);
            let k = 1.0 / hc as f32;
            host.extend(
                raw.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * k),
            );
            Ok(at)
        };
        let n = c.n_layers;
        let mut mixes = Vec::with_capacity(n as usize + 1);
        for i in 0..n + u32::from(nextn) {
            let n = |s: &str| format!("blk.{i}.hc_{s}");
            let mut mix = |m: &str| -> Result<Mix, LoadError> {
                Ok(Mix {
                    norm: norm(&n(&format!("{m}_norm.weight")))?,
                    // ponytail: only the merged down + inject the converter writes; read hc_*_down and
                    // hc_*_inject apart when a GGUF ships them so.
                    down: (f.need)(&n(&format!("{m}_down_inject.weight")), &[rank + hc, wide])?,
                    up: (f.need)(&n(&format!("{m}_up.weight")), &[wide, rank])?,
                    inject: true,
                })
            };
            mixes.push([mix("attn")?, mix("ffn")?]);
        }
        let head = Mix {
            norm: norm("output_hc_norm.weight")?,
            down: side_or_need(&f, "output_hc_down.weight", &[rank, wide])?,
            up: side_or_need(&f, "output_hc_up.weight", &[wide, rank])?,
            inject: false,
        };
        let t = |s: &str| format!("blk.{n}.nextn.hc_head_{s}.weight");
        let mtp_head = match nextn {
            true => Some(Mix {
                norm: norm(&t("norm"))?,
                down: side_or_need(&f, &t("down"), &[rank, wide])?,
                up: side_or_need(&f, &t("up"), &[wide, rank])?,
                inject: false,
            }),
            false => None,
        };
        let ple = Ple::load(g, c, file, h, &f, &mut host, rows, dev)?;
        let qsa = Sparse::load(g, c, h, &f, rows, nextn, dev)?;
        let buf = alloc(DType::F32.bytes(host.len() as u64))?;
        s.upload(&buf, 0, &host).map_err(backend)?;
        let f16 = |cols: i64| alloc(DType::F16.bytes((rows * cols) as u64));
        let iota = alloc(DType::I32.bytes(rows as u64))?;
        s.upload(&iota, 0, &(0..rows as i32).collect::<Vec<_>>())
            .map_err(backend)?;
        Ok(Some(Qwen4 {
            hc,
            rank,
            mixes,
            head,
            mtp_head,
            ple,
            qsa,
            primed: Cell::new(None),
            fuse: larch_kernels::routes().hc_fuse,
            buf,
            xw: alloc(DType::F32.bytes((rows * wide) as u64))?,
            xn: alloc(DType::F32.bytes((rows * wide) as u64))?,
            gate: f16(wide)?,
            lo_inj: f16(rank + hc)?,
            lo: f16(rank)?,
            iota,
        }))
    }

    /// [`Model::context_tokens`]: the n-gram table's n - 1, 0 without one.
    pub fn context_tokens(&self) -> usize {
        self.ple.as_ref().map_or(0, |p| p.mult.len() - 1)
    }

    /// The quantized matrices `linear` runs beside the layers' ([`Layer::linears`]).
    pub fn linears(&self) -> Vec<W> {
        let mixes = (self.mixes.iter().flatten())
            .chain([&self.head])
            .chain(&self.mtp_head);
        let mut w: Vec<W> = mixes.flat_map(|m| [m.down, m.up]).collect();
        w.extend(self.ple.iter().flat_map(|p| [p.key, p.value]));
        w
    }

    /// The elements of the widest matrix [`Qwen4::linears`] holds, over d (rounded up): what its
    /// dequant copy takes beside the engine's `[max(qd, d), d]`; 0 for any other arch.
    pub fn widest(g: &Gguf, c: &ModelConfig) -> Result<u64, LoadError> {
        if c.arch != Arch::Qwen4 {
            return Ok(0);
        }
        let (hc, rank) = (
            u64::from(need_u32(g, "hyper_connection.count")?),
            u64::from(need_u32(g, "hyper_connection.low_rank")?),
        );
        let (d, wide) = (u64::from(c.d_model), hc * u64::from(c.d_model));
        let mut most = (rank + hc) * wide;
        if g.get("qwen4exp.ple.layers").is_some() {
            let ngram = u64::from(need_u32(g, "ple.ngram_size")?);
            let heads = (ngram - 1) * u64::from(need_u32(g, "ple.heads_per_ngram")?);
            most = most
                .max(wide * heads * u64::from(need_u32(g, "embedding_length_per_layer_input")?));
        }
        Ok(most.div_ceil(d))
    }

    /// The device bytes a load of `g` for `rows` rows takes beyond the layers' weights, as
    /// [`Qwen4::load`] allocates them, and `slots` sequences' n-gram conv state; 0 for any other arch.
    pub fn bytes(g: &Gguf, c: &ModelConfig, rows: u32, slots: u32) -> Result<u64, LoadError> {
        if c.arch != Arch::Qwen4 {
            return Ok(0);
        }
        let (hc, rank) = (
            u64::from(need_u32(g, "hyper_connection.count")?),
            u64::from(need_u32(g, "hyper_connection.low_rank")?),
        );
        let (r, wide) = (u64::from(rows), hc * u64::from(c.d_model));
        // The prescaled norms; the streams and their norms (f32), the gate, lo + inject and lo (f16), the iota.
        let mut f32s = wide * (2 * u64::from(c.n_layers) + 1);
        let mut bytes = r * (8 * wide + 2 * wide + 2 * (2 * rank + hc) + 4);
        if g.get("qwen4exp.ple.layers").is_some() {
            let ngram = u64::from(need_u32(g, "ple.ngram_size")?);
            let heads = (ngram - 1) * u64::from(need_u32(g, "ple.heads_per_ngram")?);
            let dim = u64::from(need_u32(g, "embedding_length_per_layer_input")?);
            let kernel = (u64::from(need_u32(g, "ple.conv_kernel")?) - 1) * ngram + 1;
            let t = g
                .tensor("per_layer_token_embd.weight")
                .ok_or(LoadError::BadGguf(code::MISSING_TENSOR, 0))?;
            let row = gguf::dtype(t.ggml_type)?.bytes(dim);
            f32s += wide * kernel;
            // The gathered rows, their f16 rows and each slot's conv history.
            bytes += r * heads * (row + 2 * dim) + u64::from(slots) * 2 * (kernel - 1) * wide;
        }
        Ok(bytes + 4 * f32s)
    }

    /// What [`Model::alloc_checks`] adds for `spares` spares beside the layers' own: their n-gram
    /// conv history and the record of a step's conv inputs (`rows` f16 rows); 0 without the
    /// n-gram table.
    pub fn check_bytes(
        g: &Gguf,
        c: &ModelConfig,
        spares: u32,
        rows: u64,
    ) -> Result<u64, LoadError> {
        let slot = Self::bytes(g, c, 0, 1)? - Self::bytes(g, c, 0, 0)?;
        if slot == 0 {
            return Ok(0);
        }
        let wide = u64::from(need_u32(g, "hyper_connection.count")?) * u64::from(c.d_model);
        Ok(slot * u64::from(spares) + 2 * rows * wide)
    }
}

/// A float matrix as an f16 side copy, else a quantized one.
fn side_or_need(f: &Finds, name: &str, shape: &[i64]) -> Result<W, LoadError> {
    match (f.side)(name, shape) {
        Err(LoadError::UnsupportedQuant(_)) => (f.need)(name, shape),
        r => r,
    }
}

/// The extra KV pool layers a `qwen4exp` GGUF's sparse attention keeps its index in: one a
/// [`Sparse::per_row`] sparse layers; 0 for any other arch or a file without the indexer.
pub(super) fn index_layers(g: &Gguf, c: &ModelConfig) -> Result<u32, LoadError> {
    Ok(sparse_shape(g, c)?.map_or(0, |sh| sh.layers.div_ceil(sh.per_row)))
}

/// A `qwen4exp` GGUF's sparse attention, as [`Sparse`] holds it, and its count of sparse layers.
struct Shape {
    layers: u32,
    per_row: u32,
    block: u32,
    top: u32,
    heads: i64,
    idim: i64,
}

/// A `qwen4exp` GGUF's sparse attention; None without the indexer. A block that differs between
/// layers, a block of one token or one that does not divide top_k (llama.cpp refuses both), or an
/// index head that does not tile a KV row is refused.
fn sparse_shape(g: &Gguf, c: &ModelConfig) -> Result<Option<Shape>, LoadError> {
    if c.arch != Arch::Qwen4 {
        return Ok(None);
    }
    let Some(ratios) = g.get("qwen4exp.attention.compress_ratios") else {
        return Ok(None);
    };
    let bad = LoadError::BadGguf(code::KEY, 0);
    let ratios: Vec<u64> = (ratios.as_arr().ok_or(bad)?.iter())
        .take(c.n_layers as usize)
        .map(|v| v.as_u64().ok_or(bad))
        .collect::<Result<_, _>>()?;
    let mut blocks = ratios.iter().copied().filter(|&r| r > 0);
    let Some(block) = blocks.next() else {
        return Ok(None);
    };
    let (heads, idim, top_k) = (
        need_u32(g, "attention.indexer.head_count")?,
        need_u32(g, "attention.indexer.key_length")?,
        need_u32(g, "attention.indexer.top_k")?,
    );
    // The pooled keys turn by the trunk's rope at four positions each (`Transformer::sparse_attn`).
    if c.rope.sections.is_none() || c.rope.n_dims > idim {
        return Err(bad);
    }
    let row = c.n_kv_heads * c.head_dim;
    let top = top_k / block.max(1) as u32;
    if blocks.any(|b| b != block)
        || block == 1
        || !u64::from(top_k).is_multiple_of(block)
        || block > 64
        || 16 % block != 0
        || idim == 0
        || !row.is_multiple_of(idim)
        || heads == 0
        || top == 0
    {
        return Err(LoadError::UnsupportedArch);
    }
    Ok(Some(Shape {
        layers: ratios.iter().filter(|&&r| r > 0).count() as u32,
        per_row: row / idim,
        block: block as u32,
        top,
        heads: i64::from(heads),
        idim: i64::from(idim),
    }))
}

/// How a `qwen4exp` GGUF's history pages may leave a pool of `block_tokens`-position blocks
/// ([`crate::Model::page_spec`] once it loads), read from the file and `LARCH_QSA_PAGES`: None for
/// another arch, a file with a dense attention layer, or the pages turned off.
pub(super) fn page_spec_of(
    g: &Gguf,
    c: &ModelConfig,
    block_tokens: u32,
) -> Result<Option<crate::PageSpec>, LoadError> {
    let Some(sh) = sparse_shape(g, c)? else {
        return Ok(None);
    };
    let recurrent = qwen35::Hybrid::from_gguf(g, c)?.map_or(0, |h| h.gdn_layers());
    let attn = c.n_layers - recurrent;
    // As `Sparse::load` numbers them: every attention layer sparse, the index layers after them.
    let layers: Vec<Option<(u32, u32)>> = (0..attn)
        .map(|r| (sh.layers == attn).then_some((attn + r / sh.per_row, r % sh.per_row)))
        .collect();
    let env = super::qsa_pages::QsaPages::read(|k| std::env::var(k).ok());
    let kv_layers = attn + sh.layers.div_ceil(sh.per_row);
    let pages = super::qsa_pages::Pages::new(env, &layers, sh.block, sh.top, sh.per_row, kv_layers);
    let row = DType::F16.bytes(u64::from(c.n_kv_heads) * u64::from(c.head_dim));
    Ok(pages.and_then(|p| p.spec(block_tokens, row)))
}

/// The history pages of a model whose attention layers' indexers are `layers` (`env` from
/// [`super::qsa_pages::QsaPages::read`]): its pool holds the attention layers, then the index layers.
fn pages(
    env: Option<super::qsa_pages::QsaPages>,
    layers: &[Option<Qsa>],
    block: u32,
    top: u32,
    per_row: u32,
) -> Option<super::qsa_pages::Pages> {
    let sparse: Vec<Option<(u32, u32)>> = (layers.iter())
        .map(|l| l.as_ref().map(|q| (q.layer, q.head)))
        .collect();
    let n = sparse.iter().flatten().count() as u32;
    let kv_layers = layers.len() as u32 + n.div_ceil(per_row.max(1));
    super::qsa_pages::Pages::new(env, &sparse, block, top, per_row, kv_layers)
}

impl Sparse {
    /// The history pages from now on, as `env` sets them (`None` turns them off).
    pub(super) fn set_pages(&mut self, env: Option<super::qsa_pages::QsaPages>) {
        self.pages = pages(env, &self.layers, self.block, self.top, self.per_row);
    }

    fn load(
        g: &Gguf,
        c: &ModelConfig,
        h: &qwen35::Hybrid,
        f: &Finds,
        rows: i64,
        nextn: bool,
        dev: &Device,
    ) -> Result<Option<Sparse>, LoadError> {
        let Some(Shape {
            layers: n,
            per_row,
            block,
            top,
            heads,
            idim,
        }) = sparse_shape(g, c)?
        else {
            return Ok(None);
        };
        let d = i64::from(c.d_model);
        let attn = (0..c.n_layers as usize).filter(|&i| !h.recurrent[i]);
        let attn_layers = attn.clone().count() as u32;
        let ratio = |i: usize| {
            (g.get("qwen4exp.attention.compress_ratios"))
                .and_then(Value::as_arr)
                .and_then(|a| a.get(i))
                .and_then(Value::as_u64)
                .unwrap_or(0)
        };
        let qsa = |i: usize, layer: u32, head: u32| -> Result<Qsa, LoadError> {
            let t = |s: &str| format!("blk.{i}.indexer.{s}.weight");
            Ok(Qsa {
                wq: side_or_need(f, &t("q_proj"), &[heads * idim, d])?,
                wk: side_or_need(f, &t("k_proj"), &[idim, d])?,
                q_norm: (f.need)(&t("q_norm"), &[idim])?,
                k_norm: (f.need)(&t("k_norm"), &[idim])?,
                layer,
                head,
            })
        };
        let mut layers = Vec::new();
        let mut rank = 0u32;
        for i in attn {
            if ratio(i) == 0 {
                layers.push(None);
                continue;
            }
            layers.push(Some(qsa(i, attn_layers + rank / per_row, rank % per_row)?));
            rank += 1;
        }
        debug_assert_eq!(rank, n);
        // llama.cpp's MTP block is sparse where its ratio is, with its own index cache.
        let mtp_layer = c.n_layers as usize;
        let mtp = (nextn && ratio(mtp_layer) > 0)
            .then(|| qsa(mtp_layer, 1, 0))
            .transpose()?;
        let pos_rows = match nextn {
            true => rows.max(i64::from(crate::MTP_GUESSES)),
            false => rows,
        };
        let alloc = |b: u64| Buffer::alloc(dev, b.max(1)).map_err(|e| fit_err(dev, b, e));
        let env = super::qsa_pages::QsaPages::read(|k| std::env::var(k).ok());
        let pages = pages(env, &layers, block, top, per_row);
        Ok(Some(Sparse {
            pages,
            layers,
            mtp,
            draft: Cell::new(None),
            block,
            top,
            heads,
            idim,
            per_row,
            iq: alloc(DType::F16.bytes((rows * heads * idim) as u64))?,
            key: alloc(DType::F16.bytes((rows * idim) as u64))?,
            pos: alloc(DType::I32.bytes(4 * pos_rows as u64))?,
        }))
    }
}

impl Ple {
    #[allow(clippy::too_many_arguments)]
    fn load(
        g: &Gguf,
        c: &ModelConfig,
        file: &gguf::ModelFile,
        h: &qwen35::Hybrid,
        f: &Finds,
        host: &mut Vec<f32>,
        rows: i64,
        dev: &Device,
    ) -> Result<Option<Ple>, LoadError> {
        let bad = LoadError::BadGguf(code::KEY, 0);
        let Some(layers) = g.get("qwen4exp.ple.layers") else {
            return Ok(None);
        };
        let layers = layers.as_arr().ok_or(bad)?;
        // llama.cpp keeps one set of hash constants, so one layer.
        let [layer] = layers else {
            return Err(LoadError::UnsupportedArch);
        };
        let layer = layer
            .as_u64()
            .filter(|&l| l < u64::from(c.n_layers))
            .ok_or(bad)? as usize;
        // The conv's history is a recurrent layer's state in llama.cpp.
        if !h.recurrent[layer] {
            return Err(bad);
        }
        let ngram = need_u32(g, "ple.ngram_size")? as usize;
        let per_gram = need_u32(g, "ple.heads_per_ngram")? as usize;
        let taps = need_u32(g, "ple.conv_kernel")?;
        let dim = i64::from(need_u32(g, "embedding_length_per_layer_input")?);
        let eos = i64::from(need_u32(g, "ple.eos_token_id")?);
        let image = g
            .get("qwen4exp.ple.image_token_id")
            .and_then(Value::as_u64)
            .filter(|&t| t > 0)
            .map_or(eos, |t| t as i64);
        // llama.cpp's LLAMA_MAX_PLE_NGRAM and LLAMA_MAX_PLE_HEADS.
        let n_heads = (ngram - 1) * per_gram;
        if !(2..=8).contains(&ngram) || n_heads == 0 || n_heads > 64 || taps > 64 {
            return Err(bad);
        }
        let mult = arr_u64(g, "ple.layer_multipliers", ngram)?;
        let (offs, sizes) = (
            arr_u64(g, "ple.head_offsets", n_heads)?,
            arr_u64(g, "ple.head_vocab_sizes", n_heads)?,
        );
        let heads: Vec<(u64, u64)> = offs.into_iter().zip(sizes).collect();
        // llama.cpp gathers with an i32 row index.
        if heads
            .iter()
            .any(|&(o, n)| n == 0 || o + n > i32::MAX as u64)
        {
            return Err(bad);
        }
        let (d, hc) = (i64::from(c.d_model), h_count(g)?);
        let (wide, width) = (hc * d, n_heads as i64 * dim);
        let n = |s: &str| format!("blk.{layer}.ple_{s}.weight");
        // An FP8 table's scale: not a table Larch reads.
        if g.tensor("per_layer_token_embd.scale").is_some() {
            return Err(LoadError::UnsupportedArch);
        }
        let t = g
            .tensor("per_layer_token_embd.weight")
            .ok_or(LoadError::BadGguf(code::MISSING_TENSOR, 0))?;
        let dims = t.shape();
        let need_rows = heads.iter().map(|&(o, n)| o + n).max().unwrap_or(0);
        let dtype = gguf::dtype(t.ggml_type)?;
        if dims.len() != 2
            || dims[1] != dim
            || (dims[0] as u64) < need_rows
            || dim % dtype.block() as i64 != 0
        {
            return Err(LoadError::BadGguf(code::TENSOR, g.data_offset + t.offset));
        }
        let row = dtype.bytes(dim as u64);
        // The conv weight `[hc d, taps]` as llama.cpp's ggml_im2col reads it with dilation `ngram`:
        // tap k reads (taps - 1 - k) * ngram rows back, so it is tap k * ngram of the dense kernel.
        let kernel = (taps - 1) * ngram as u32 + 1;
        let raw = (f.read)(&n("conv1d"), &[wide, i64::from(taps)])?;
        let conv_t = g
            .tensor(&n("conv1d"))
            .ok_or(LoadError::BadGguf(code::MISSING_TENSOR, 0))?;
        let tap = |i: usize| -> f32 {
            match conv_t.ggml_type {
                0 => f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().expect("4 bytes")),
                gguf::BF16 => f32::from_le_bytes([0, 0, raw[2 * i], raw[2 * i + 1]]),
                _ => f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
            }
        };
        if !matches!(conv_t.ggml_type, 0 | 1 | gguf::BF16) {
            return Err(LoadError::UnsupportedQuant(conv_t.ggml_type));
        }
        let conv = DType::F32.bytes(host.len() as u64);
        let start = host.len();
        host.resize(start + (wide * i64::from(kernel)) as usize, 0.0);
        for ch in 0..wide as usize {
            for k in 0..taps as usize {
                host[start + ch * kernel as usize + k * ngram] = tap(ch * taps as usize + k);
            }
        }
        let norm = |s: &str| -> Result<W, LoadError> {
            let w = (f.need)(&n(s), &[wide])?;
            Ok(W {
                shape: [hc, d],
                ndim: 2,
                ..w
            })
        };
        // The table's own part of a split model: a tensor lies in one part.
        let (part, at) = (file.part(g.data_offset + t.offset)).ok_or(LoadError::Io)?;
        let part = part.try_clone().map_err(|_| LoadError::Io)?;
        let pooled = part.try_clone().map_err(|_| LoadError::Io)?;
        let read = move |at, buf: &mut [u8]| gguf::read_exact_at(&pooled, at, buf);
        let readers = Reader::new(gguf::ROW_READERS, "larch-ple", Arc::new(read))
            .map_err(|_| LoadError::Io)?;
        let staged = row * (rows as u64) * n_heads as u64;
        let dalloc = |b: u64| Buffer::alloc(dev, b.max(1)).map_err(|e| fit_err(dev, b, e));
        Ok(Some(Ple {
            layer,
            key: side_or_need(f, &n("key"), &[wide, width])?,
            value: side_or_need(f, &n("value"), &[d, width])?,
            norm_key: norm("norm_key")?,
            norm_query: norm("norm_query")?,
            norm_conv: norm("norm_conv")?,
            conv,
            kernel,
            heads,
            per_gram,
            mult,
            eos,
            image,
            dim,
            table: PleTable {
                file: part,
                readers: RefCell::new(readers),
                at,
                row,
                dtype,
                n: dims[0] as u64,
                bytes: RefCell::new(vec![0; staged as usize]),
                rows: dalloc(staged)?,
                cache: RefCell::new(RowCache::new(row as usize)),
            },
            emb: dalloc(DType::F16.bytes((rows * width) as u64))?,
        }))
    }

    /// The table rows of each batch row's n-grams, `heads` a row: `ctx` holds per row its own token
    /// then the ones before it, nearest first, `ngram` values a row (-1 none, [`crate::IMAGE_CONTEXT`]
    /// an image's row). llama.cpp's `llm_graph_input_qwen4exp_ple::set_input`: an EOS before a row, or
    /// no token, cuts its context there, which then reads as EOS; the row's own EOS does not.
    fn rows(&self, ctx: &[i32]) -> Vec<u64> {
        let n = self.mult.len();
        let tok = |t: i32| -> Option<i64> {
            match t {
                crate::IMAGE_CONTEXT => Some(self.image),
                t if t < 0 => None,
                t => Some(i64::from(t)),
            }
        };
        let mut out = Vec::with_capacity(ctx.len() / n * self.heads.len());
        let mut c = vec![0i64; n];
        for row in ctx.chunks_exact(n) {
            c[0] = tok(row[0]).unwrap_or(self.eos);
            let mut cut = false;
            for s in 1..n {
                let t = tok(row[s]).filter(|_| !cut);
                cut = cut || t.is_none_or(|t| t == self.eos);
                c[s] = if cut { self.eos } else { t.expect("not cut") };
            }
            for g in 2..=n {
                let mut mixed = (c[0] as u64).wrapping_mul(self.mult[0]);
                for (j, &m) in self.mult.iter().enumerate().take(g).skip(1) {
                    mixed ^= (c[j] as u64).wrapping_mul(m);
                }
                let base = (g - 2) * self.per_gram;
                out.extend(
                    self.heads[base..base + self.per_gram]
                        .iter()
                        .map(|&(off, size)| mixed % size + off),
                );
            }
        }
        out
    }
}

/// The hyper-connection count of a `qwen4exp` GGUF.
fn h_count(g: &Gguf) -> Result<i64, LoadError> {
    Ok(i64::from(need_u32(g, "hyper_connection.count")?))
}

/// f16 bits → f32.
pub(super) fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = (
        u32::from(h >> 15) << 31,
        u32::from((h >> 10) & 0x1f),
        u32::from(h & 0x3ff),
    );
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            // A subnormal: shift its mantissa up to an implicit 1.
            let lz = man.leading_zeros() - 21;
            sign | ((113 - lz) << 23) | ((man << lz) & 0x3ff) << 13
        }
        0x1f => sign | 0x7f80_0000 | (man << 13),
        e => sign | ((e + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

impl Transformer {
    fn q4(&self) -> Result<&Qwen4, KError> {
        self.q4.as_ref().ok_or(KError::InvalidArg)
    }

    /// [`Model::host_rows`]: each row's n-gram table rows, gathered from the map and staged on the
    /// device for the pass's dequant, and its pooled key's rope positions.
    pub(super) fn host_rows_q4(&self, s: &Stream, h: &crate::HostRows) -> Result<(), KError> {
        let q = self.q4()?;
        let rows = h.pooled.len() as i64;
        if rows > self.max_rows {
            return Err(KError::InvalidArg);
        }
        if let Some(p) = &q.ple {
            if h.context.len() != rows as usize * p.mult.len() {
                return Err(KError::InvalidArg);
            }
            let t = &p.table;
            let ids = p.rows(h.context);
            if ids.iter().any(|&id| id >= t.n) {
                return Err(KError::InvalidArg);
            }
            let mut bytes = t.bytes.borrow_mut();
            let bytes = &mut bytes[..ids.len() * t.row as usize];
            if !bytes.is_empty() {
                // A file read that fails (a drive gone, a file cut short) fails the step, as a map's
                // fault would have failed the process.
                let mut cache = t.cache.borrow_mut();
                let mut readers = t.readers.borrow_mut();
                gather_rows(&mut cache, t.row as usize, &ids, bytes, |ids, out| {
                    read_table_rows(&t.file, &mut readers, t.at, t.row, ids, out)
                })?;
                s.upload(&t.rows, 0, bytes)?;
            }
        }
        if let Some(sp) = &q.qsa {
            s.upload(&sp.pos, 0, h.pooled.as_flattened())?;
            if let Some(p) = &sp.pages {
                p.prepare(h)?;
            }
        }
        q.primed.set(Some(rows));
        Ok(())
    }

    /// Layer `layer`'s attention where it is sparse ([`Qsa`]): its indexer's raw key from `h` into
    /// the index, each block it ends pooled, roped and stored, then `larch_qsa_attn` of every row of
    /// `q` (normed and roped as `multi` says) into `attn`; false, with nothing run, on any other layer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sparse_attn(
        &self,
        s: &Stream,
        b: &StepBatch,
        kv: &KvPool,
        layer: u32,
        h: &Tensor,
        q: &Tensor,
        rope: &ops::RopeParams,
        multi: Option<[u32; 4]>,
        attn: &Tensor,
        scale: f32,
    ) -> Result<bool, KError> {
        let Some(sp) = self.q4.as_ref().and_then(|q| q.qsa.as_ref()) else {
            return Ok(false);
        };
        let qa = match sp.draft.get() {
            Some(_) => sp.mtp.as_ref(),
            None => sp.layers.get(layer as usize).and_then(Option::as_ref),
        };
        let Some(qa) = qa else {
            return Ok(false);
        };
        let (rows, eps) = (q.shape()[0], self.cfg.rms_eps);
        let index = KvPool {
            n_kv_heads: sp.per_row,
            head_dim: sp.idim as u32,
            ..*kv
        };
        let key = Tensor::new(&sp.key, 0, DType::F16, &[rows, 1, sp.idim])?;
        self.linear(s, qa.wk, None, h, &flat(&key)?)?;
        let (il, head, block) = (qa.layer, qa.head, sp.block);
        ops::qsa_write(s, &index, il, head, block, Some(&key), None, &b.slot_ids)?;
        ops::qsa_pool(
            s,
            &index,
            il,
            head,
            block,
            &b.slot_ids,
            &self.t(qa.k_norm)?,
            eps,
            &key,
        )?;
        let pos = Tensor::new(&sp.pos, sp.draft.get().unwrap_or(0), DType::I32, &[rows, 4])?;
        let sections = self.cfg.rope.sections.ok_or(KError::InvalidArg)?;
        ops::rope_multi(s, &key, &pos, rope, sections, ops::RopeMode::Imrope)?;
        ops::qsa_write(s, &index, il, head, block, None, Some(&key), &b.slot_ids)?;
        let iq = Tensor::new(&sp.iq, 0, DType::F16, &[rows, sp.heads, sp.idim])?;
        self.linear(s, qa.wq, None, h, &flat(&iq)?)?;
        ops::qk_norm(s, &iq, &self.t(qa.q_norm)?, eps)?;
        match multi {
            Some(sec) => ops::rope_multi(s, &iq, &b.positions, rope, sec, ops::RopeMode::Imrope)?,
            None => ops::rope(s, &iq, &b.positions, rope)?,
        }
        let (nd, np) = (i64::from(b.decode_rows), i64::from(b.prefill_rows));
        let run = |r0: i64, n: i64, table: &Tensor, start: Option<&Tensor>, lens: &Tensor| {
            ops::qsa_attn(
                s,
                &q.rows(r0, n)?,
                &iq.rows(r0, n)?,
                kv,
                &index,
                layer,
                il,
                head,
                table,
                start,
                lens,
                block,
                sp.top,
                scale,
                &attn.rows(r0, n)?,
            )
        };
        let decode = |r0: i64, n: i64| match n {
            0 => Ok(()),
            _ => run(
                r0,
                n,
                &b.block_table.rows(r0, n)?,
                None,
                &b.seq_lens.rows(r0, n)?,
            ),
        };
        // Prompt sequences k0 .. k0 + n, from row r0 of the prompt rows.
        let prompt = |k0: i64, n: i64, r0: i64, rows: i64| match n {
            0 => Ok(()),
            _ => {
                let table = b.block_table.rows(nd + k0, n)?;
                let (start, lens) = (b.prefill_q_start.rows(k0, n)?, b.prefill_q_len.rows(k0, n)?);
                run(nd + r0, rows, &table, Some(&start), &lens)
            }
        };
        let nps = b.prefill_q_len.shape()[0];
        // The step's sequence with pages on the SSD reads them through the store; every other one
        // attends fused, around its rows.
        let routed = sp.pages.as_ref().and_then(|p| p.routed().map(|r| (p, r)));
        let Some((p, routed)) = routed else {
            decode(0, nd)?;
            prompt(0, nps, 0, np)?;
            return Ok(true);
        };
        // The MTP block's own pool holds no page of the SSD's: the engine drafts for no sequence
        // while pages are off the pool.
        if sp.draft.get().is_some() || !p.attend(s, b, kv, layer, q, &iq, scale, attn)? {
            return Err(KError::InvalidArg);
        }
        match routed {
            Routed::Decode { row } => {
                let row = i64::from(row);
                decode(0, row)?;
                decode(row + 1, nd - row - 1)?;
                prompt(0, nps, 0, np)?;
            }
            Routed::Prefill { seq, row, len } => {
                let (k, row, len) = (i64::from(seq), i64::from(row), i64::from(len));
                decode(0, nd)?;
                prompt(0, k, 0, row)?;
                prompt(k + 1, nps - k - 1, row + len, np - row - len)?;
            }
        }
        Ok(true)
    }

    /// Mix `m` of the streams `x` (f32 `[n, hc d]`) into `out` (f16 `[n, d]`), through the scratch at
    /// `xn` and `gate` (f16 `[n, hc d]`), after adding `post` to the streams where given; its inject
    /// (f16 `[n, hc]`, a view of the scratch) where it has one.
    #[allow(clippy::too_many_arguments)]
    fn hc_mix<'a>(
        &'a self,
        s: &Stream,
        m: &Mix,
        x: &Tensor,
        xn: &Tensor,
        gate: &Tensor,
        out: &Tensor,
        post: Option<&Post>,
    ) -> Result<Option<Tensor<'a>>, KError> {
        let q = self.q4()?;
        let (n, d) = (x.shape()[0], i64::from(self.cfg.d_model));
        let eps = self.cfg.rms_eps;
        let norm = Tensor::new(&q.buf, m.norm, DType::F32, &[q.hc, d])?;
        match post {
            None => ops::hc_norm(s, x, &norm, eps, xn)?,
            Some(p) => {
                let (y, y2, inj) = (&p.y, p.y2.as_ref(), &p.inject);
                match self.fused_call(false, || {
                    ops::hc_post_norm(s, x, y, y2, inj, &norm, eps, xn)
                }) {
                    Err(KError::Unsupported) => {
                        for y in std::iter::once(y).chain(y2) {
                            ops::hc_post(s, x, y, inj)?;
                        }
                        ops::hc_norm(s, x, &norm, eps, xn)?;
                    }
                    r => r?,
                }
            }
        }
        let lo_inj = Tensor::new(&q.lo_inj, 0, DType::F16, &[n, m.down.shape[0]])?;
        // The fused step stands in for `linear`'s mmvq only where both projections take it, so the up
        // projection reads its columns in place on mmvq too (larch.h's mmvq takes row strides). Not on
        // planes (LARCH_METAL_DENSE_PLANES), whose tiles read 16-byte aligned rows and have no silu.
        let native = |w: W| !crate::planes::is_planes(w.dtype);
        let fused = q.fuse
            && native(m.down)
            && native(m.up)
            && self.takes_mmvq(m.down, n)
            && self.takes_mmvq(m.up, n);
        let silu_in_down = fused && {
            let (w, rank) = (self.t(m.down)?, q.rank as u32);
            match self.fused_call(true, || ops::mmvq_silu(s, &w, xn, rank, &lo_inj)) {
                Err(KError::Unsupported) => false,
                r => r.map(|()| true)?,
            }
        };
        let lo = match silu_in_down {
            true => lo_inj.cols(0, q.rank)?,
            false => {
                self.linear(s, m.down, None, xn, &lo_inj)?;
                let lo = Tensor::new(&q.lo, 0, DType::F16, &[n, q.rank])?;
                ops::silu(s, &lo_inj.cols(0, q.rank)?, &lo)?;
                lo
            }
        };
        self.linear(s, m.up, None, &lo, gate)?;
        ops::hc_mix(s, xn, gate, out)?;
        m.inject.then(|| lo_inj.cols(q.rank, q.hc)).transpose()
    }

    /// Whether layer `i`'s feed-forward block leaves its posts to the next layer's first mix (Splash's
    /// deferred combine): under [`Qwen4::fuse`], for a trunk layer that is not the last (the head gathers
    /// the streams' rows and the taps read them) and whose next layer is not the n-gram table's (which
    /// reads the streams before its mix). The MTP block is past the last trunk layer.
    fn defers(&self, q: &Qwen4, i: usize) -> bool {
        q.fuse && i + 1 < self.layers.len() && q.ple.as_ref().is_none_or(|p| p.layer != i + 1)
    }

    /// The posts layer `i - 1` left to layer `i`'s first mix ([`Transformer::defers`]) for `rows` rows:
    /// its shared expert's output (in the scratch gate) where it has one, then its block's (in t), by
    /// its feed-forward mix's inject.
    fn deferred_post<'a>(
        &'a self,
        q: &'a Qwen4,
        i: usize,
        rows: i64,
    ) -> Result<Option<Post<'a>>, KError> {
        let Some(prev) = i.checked_sub(1).filter(|&p| self.defers(q, p)) else {
            return Ok(None);
        };
        let d = i64::from(self.cfg.d_model);
        let t = Tensor::new(&self.sc.t, 0, DType::F16, &[rows, d])?;
        let inject = Tensor::new(&q.lo_inj, 0, DType::F16, &[rows, q.rank + q.hc])?;
        let inject = inject.cols(q.rank, q.hc)?;
        Ok(Some(match self.layers[prev].ffn {
            Ffn::Moe {
                shared: Some(_), ..
            } => Post {
                y: Tensor::new(&q.gate, 0, DType::F16, &[rows, d])?,
                y2: Some(t),
                inject,
            },
            _ => Post {
                y: t,
                y2: None,
                inject,
            },
        }))
    }

    /// Sets [`Qwen4::fuse`] in place of `LARCH_HC_FUSE`'s, for A/B runs in one process; nothing on
    /// another model.
    pub fn set_hc_fuse(&mut self, on: bool) {
        if let Some(q) = self.q4.as_mut() {
            q.fuse = on;
        }
    }

    /// The streams of the step's `rows` rows, the scratch's normed streams and gates.
    fn hc_scratch(&self, rows: i64) -> Result<[Tensor<'_>; 3], KError> {
        let q = self.q4()?;
        let wide = q.hc * i64::from(self.cfg.d_model);
        Ok([
            Tensor::new(&q.xw, 0, DType::F32, &[rows, wide])?,
            Tensor::new(&q.xn, 0, DType::F16, &[rows, wide])?,
            Tensor::new(&q.gate, 0, DType::F16, &[rows, wide])?,
        ])
    }

    /// Every stream of the step's rows starts as the embedding in the scratch's `x` (f32 `[rows, d]`).
    pub(super) fn hc_widen(&self, s: &Stream, x: &Tensor) -> Result<(), KError> {
        let q = self.q4()?;
        let (rows, d) = (x.shape()[0], i64::from(self.cfg.d_model));
        let [xw, ..] = self.hc_scratch(rows)?;
        let ids = Tensor::new(&q.iota, 0, DType::I32, &[rows])?;
        for st in 0..q.hc {
            ops::embed(s, x, &ids, &xw.cols(st * d, d)?)?;
        }
        Ok(())
    }

    /// Layer `l` (the `i`-th) of the step's streams, in place: [`Transformer::layer`] with each block
    /// between a mix and a post, and the n-gram table at its layer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_layer(
        &self,
        s: &Stream,
        i: usize,
        l: &Layer,
        b: &StepBatch,
        state: Option<&StateBatch>,
        kv: &KvPool,
        io: &AttnIo,
    ) -> Result<(), KError> {
        let q = self.q4()?;
        let (sc, rows) = (&self.sc, io.q.shape()[0]);
        let d = i64::from(self.cfg.d_model);
        // The one-stream residual the blocks' fused adds and adapters would take: never written here
        // (no fused entry adds to it and adapters are refused), but the host-expert path checks it.
        let x = Tensor::new(&sc.x, 0, DType::F32, &[rows, d])?;
        let h = Tensor::new(&sc.h, 0, DType::F16, &[rows, d])?;
        let t = Tensor::new(&sc.t, 0, DType::F16, &[rows, d])?;
        let [xw, xn, gate] = self.hc_scratch(rows)?;
        if let Some(p) = q.ple.as_ref().filter(|p| p.layer == i) {
            self.ple(s, p, &xw, &xn, &gate, &h, state)?;
        }
        let [attn, ffn] = &q.mixes[i];
        let pending = self.deferred_post(q, i, rows)?;
        let inject = self.hc_mix(s, attn, &xw, &xn, &gate, &h, pending.as_ref())?;
        let inject = inject.ok_or(KError::InvalidArg)?;
        let added = match &l.mixer {
            Mixer::Attn(a) => self.attention(s, b, kv, a, io, &h, &t, &x)?,
            Mixer::Gdn(g) => self.gdn(s, g, &h, state, &t, None, &x)?,
        };
        if added {
            return Err(KError::InvalidArg);
        }
        // Under fuse the block's post waits for the feed-forward mix, which nothing before it reads.
        let post = Post {
            y: t,
            y2: None,
            inject,
        };
        if !q.fuse {
            ops::hc_post(s, &xw, &t, &inject)?;
        }
        let host_h = match (&l.ffn, &sc.route, self.moe) {
            (Ffn::Moe { host: true, .. }, Some(route), Some(m)) => {
                let used = i64::from(m.used);
                let at = DType::F32.bytes((rows * (i64::from(m.experts) + 2 * used)) as u64);
                Some(Tensor::new(route, at, DType::F16, &[rows, d])?)
            }
            _ => None,
        };
        let h = host_h.as_ref().unwrap_or(&h);
        let inject = self.hc_mix(s, ffn, &xw, &xn, &gate, h, q.fuse.then_some(&post))?;
        let inject = inject.ok_or(KError::InvalidArg)?;
        let defers = self.defers(q, i);
        match l.ffn {
            Ffn::Dense { gate, up, down } => {
                self.dense_ffn(s, gate, up, down, h, &t, None)?;
            }
            Ffn::Moe { .. } => self.hc_moe(s, i, l.ffn, h, &t, &x, [&xw, &inject], defers)?,
        }
        match defers {
            true => Ok(()),
            false => ops::hc_post(s, &xw, &t, &inject),
        }
    }

    /// Layer `i`'s MoE block `ffn` of `h`: the shared expert's output posted to the streams by `post`
    /// = (streams, inject) on its own, then the routed experts' output left in `t` for the caller's
    /// post. llama.cpp adds the two before the post; the post is linear in them, so each takes its
    /// own. Where they run, the fused entries: `fused_moe_in` without its norm (the mix made `h`),
    /// then `fused_moe_gate_up` and `fused_moe_down` written into `t`. Each gives its ops' bytes, so
    /// a check, which runs the ops, still matches decode. Where the layer `defers` its posts, the
    /// shared expert's output waits unposted in the scratch gate instead
    /// ([`Transformer::deferred_post`]).
    #[allow(clippy::too_many_arguments)]
    fn hc_moe(
        &self,
        s: &Stream,
        i: usize,
        ffn: Ffn,
        h: &Tensor,
        t: &Tensor,
        x: &Tensor,
        [xw, inject]: [&Tensor; 2],
        defers: bool,
    ) -> Result<(), KError> {
        let Ffn::Moe {
            router,
            gate,
            up,
            down,
            host,
            shared,
            cold,
            ..
        } = ffn
        else {
            return Err(KError::InvalidArg);
        };
        let rows = h.shape()[0];
        let waiting = Tensor::new(&self.q4()?.gate, 0, DType::F16, &[rows, h.shape()[1]])?;
        let made = match self.moe_in_fusable(i, shared.as_ref(), rows) {
            true => Some(self.fused_moe_in(s, i, None, h, router, host, shared, false)?),
            false => None,
        };
        let route = match made {
            Some((ids, weights, sh)) => {
                // The shared expert's down, as `shared_ffn` ends: through the scratch gate, since its
                // activation waits in t.
                if let Some((w, act, sg)) = &sh {
                    let y = match defers {
                        true => waiting,
                        false => Tensor::new(&self.sc.gate, 0, DType::F16, &[rows, h.shape()[1]])?,
                    };
                    self.linear(s, *w, None, act, &y)?;
                    ops::sigmoid_mul(s, &y, sg, &y)?;
                    if !defers {
                        ops::hc_post(s, xw, &y, inject)?;
                    }
                }
                Some((ids, weights))
            }
            None => {
                if let Some(sh) = shared {
                    match defers {
                        true => self.shared_ffn(s, &sh, h, &waiting)?,
                        false => {
                            self.shared_ffn(s, &sh, h, t)?;
                            ops::hc_post(s, xw, t, inject)?;
                        }
                    }
                }
                None
            }
        };
        if cold.is_some() || !self.moe_fusable(i, host, shared.as_ref(), rows) {
            let experts = [gate, up, down];
            return self.moe_ffn(s, i, router, experts, cold, host, h, t, x, route);
        }
        let (ids, weights) = match route {
            Some(r) => r,
            None => self.route(s, i, router, false, h)?,
        };
        let ids = self.store_ids(s, i, h, &ids)?;
        let act = self.fused_act(s, [gate, up], h, &ids)?;
        let down = self.t(down)?;
        match self.fused_call(false, || {
            ops::fused_moe_down(s, &down, &act, &ids, &weights, None, t)
        }) {
            Err(KError::Unsupported) => {
                mmvq_id(s, 0, &Experts::one(down), &act, &ids, Some(&weights), t)
            }
            r => r,
        }
    }

    /// The head's mix of the logits rows `ids` (i32 `[n]`) of the step's `rows` streams into `out` (f16
    /// `[n, d]`): the rows gathered into the scratch's `xn` (f32 there), normed into `gate`, whose gates
    /// then take `xn`'s bytes.
    pub(super) fn hc_head(
        &self,
        s: &Stream,
        rows: i64,
        ids: &Tensor,
        out: &Tensor,
    ) -> Result<(), KError> {
        self.hc_head_by(s, &self.q4()?.head, rows, ids, out)
    }

    /// [`Transformer::hc_head`] through the head mix `head` (the trunk's or the MTP block's).
    pub(super) fn hc_head_by(
        &self,
        s: &Stream,
        head: &Mix,
        rows: i64,
        ids: &Tensor,
        out: &Tensor,
    ) -> Result<(), KError> {
        let q = self.q4()?;
        let n = ids.shape()[0];
        let wide = q.hc * i64::from(self.cfg.d_model);
        let [xw, ..] = self.hc_scratch(rows)?;
        let xs = Tensor::new(&q.xn, 0, DType::F32, &[n, wide])?;
        ops::embed(s, &xw, ids, &xs)?;
        let xn = Tensor::new(&q.gate, 0, DType::F16, &[n, wide])?;
        let gate = Tensor::new(&q.xn, 0, DType::F16, &[n, wide])?;
        self.hc_mix(s, head, &xs, &xn, &gate, out, None)?;
        Ok(())
    }

    /// The n-gram table's block onto the streams `xw` before layer `p.layer`'s mix: the key and value
    /// projections of the gathered rows, `larch_ple_gate`, then the dilated conv's silu added on.
    #[allow(clippy::too_many_arguments)]
    fn ple(
        &self,
        s: &Stream,
        p: &Ple,
        xw: &Tensor,
        xn: &Tensor,
        gate: &Tensor,
        h: &Tensor,
        state: Option<&StateBatch>,
    ) -> Result<(), KError> {
        let q = self.q4()?;
        let rows = xw.shape()[0];
        let width = p.heads.len() as i64 * p.dim;
        let t = &p.table;
        let quant = Tensor::new(&t.rows, 0, t.dtype, &[rows * p.heads.len() as i64, p.dim])?;
        let emb = Tensor::new(&p.emb, 0, DType::F16, &[rows * p.heads.len() as i64, p.dim])?;
        ops::dequant(s, &quant, &emb)?;
        let emb = emb.reshape(&[rows, width])?;
        self.linear(s, p.key, None, &emb, xn)?;
        self.linear(s, p.value, None, &emb, h)?;
        let w = |w: W| self.t(w);
        let (wk, wq, wc) = (w(p.norm_key)?, w(p.norm_query)?, w(p.norm_conv)?);
        // A guessing load's conv inputs land in its record, for a check's rewind to replay.
        let rec = self.ple_step_record(rows)?;
        let gate = rec.as_ref().unwrap_or(gate);
        ops::ple_gate(s, xw, xn, h, &wk, &wq, &wc, self.cfg.rms_eps, gate)?;
        let wide = xw.shape()[1];
        let kernel = Tensor::new(&q.buf, p.conv, DType::F32, &[wide, i64::from(p.kernel)])?;
        self.ple_conv(s, p, &kernel, gate, xn, state)?;
        ops::add(s, xw, xn, xw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows come back in order from the cache or one read per distinct missing id, and a second
    /// gather of the same ids reads only what the cache lost.
    #[test]
    fn gathered_rows_read_each_missing_row_once() {
        let row = 3;
        let file = |id: u64| [id as u8, (id * 7) as u8, 9];
        let mut cache = RowCache {
            row,
            tags: vec![u64::MAX; 4],
            data: vec![0; 12],
        };
        let ids = [5, 2, 5, 9, 2];
        let want: Vec<u8> = ids.iter().flat_map(|&i| file(i)).collect();
        let mut reads = Vec::new();
        let mut out = vec![0; ids.len() * row];
        for _ in 0..2 {
            out.fill(0);
            gather_rows(&mut cache, row, &ids, &mut out, |ids, out| {
                reads.push(ids.to_vec());
                for (&i, d) in ids.iter().zip(out.chunks_exact_mut(row)) {
                    d.copy_from_slice(&file(i));
                }
                Ok(())
            })
            .unwrap();
            assert_eq!(out, want);
        }
        // 5 and 9 share slot 1 of 4: 9 wins it, so the second gather reads 5 alone.
        assert_eq!(reads, vec![vec![2, 5, 9], vec![5]]);
        // No slots: every distinct id read, every time.
        let mut off = RowCache {
            row,
            tags: vec![],
            data: vec![],
        };
        out.fill(0);
        gather_rows(&mut off, row, &ids, &mut out, |ids, o| {
            assert_eq!(ids, [2, 5, 9]);
            o.copy_from_slice(&[2, 14, 9, 5, 35, 9, 9, 63, 9]);
            Ok(())
        })
        .unwrap();
        assert_eq!(out, want);
    }

    /// The table's rows come back in order on its persistent readers and, past
    /// [`PLE_POOL_ROWS`], on [`gguf::read_rows`]' threads; a row past the file's end fails the
    /// read on either path, and the readers answer the next one.
    #[test]
    fn table_rows_read_in_order_on_both_paths() {
        let (at, row, n) = (100u64, 72u64, 4096u64);
        let file: Vec<u8> = (0..at + row * n).map(|i| (i * 7 + i / 251) as u8).collect();
        let path = std::env::temp_dir().join(format!("larch-ple-rows-{}", std::process::id()));
        std::fs::write(&path, &file).unwrap();
        let f = File::open(&path).unwrap();
        let g = f.try_clone().unwrap();
        let read = move |at, buf: &mut [u8]| gguf::read_exact_at(&g, at, buf);
        let mut readers = Reader::new(4, "larch-ple-test", Arc::new(read)).unwrap();
        let want = |id: u64| &file[(at + id * row) as usize..(at + (id + 1) * row) as usize];
        for count in [1, 16, PLE_POOL_ROWS, PLE_POOL_ROWS + 1, 3000] {
            let ids: Vec<u64> = (0..count as u64).map(|i| (i * 2654435761) % n).collect();
            let mut out = vec![0u8; count * row as usize];
            read_table_rows(&f, &mut readers, at, row, &ids, &mut out).unwrap();
            for (&id, got) in ids.iter().zip(out.chunks_exact(row as usize)) {
                assert_eq!(got, want(id), "{count} rows, id {id}");
            }
        }
        for count in [20, PLE_POOL_ROWS + 1] {
            let mut ids = vec![0u64; count];
            ids[17] = n;
            let mut out = vec![0u8; count * row as usize];
            let got = read_table_rows(&f, &mut readers, at, row, &ids, &mut out);
            assert!(got.is_err(), "past the end, {count} rows");
        }
        let mut out = vec![0u8; row as usize];
        read_table_rows(&f, &mut readers, at, row, &[3], &mut out).unwrap();
        assert_eq!(out, want(3));
        let mut short = vec![0u8; 2];
        assert!(read_table_rows(&f, &mut readers, at, row, &[3], &mut short).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
