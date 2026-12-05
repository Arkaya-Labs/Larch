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
//! - The fused entries are off: each adds into a residual of one stream.

use super::*;
use crate::gguf::Value;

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

/// The n-gram table's host side: the table in the file map from byte `at`, `row` bytes a row of
/// `dtype`; each step's rows go through the CPU device's `stage` (the backend's memcpy reads the map,
/// never Rust) and `bytes` into `rows` on the device, `heads` rows a batch row.
struct PleTable {
    map: Mmap,
    at: u64,
    row: u64,
    dtype: DType,
    n: u64,
    cpu: Stream,
    stage: Buffer,
    bytes: RefCell<Vec<u8>>,
    rows: Buffer,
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
    conv: u64,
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
    /// The rows [`Model::embed_context`] gathered for the next pass.
    pub primed: Cell<Option<i64>>,
}

/// Qwen 4's weights beyond Qwen 3.5's, and their scratch.
pub(super) struct Qwen4 {
    pub hc: i64,
    pub rank: i64,
    /// Per trunk layer, the mixer's and the feed-forward block's mix.
    pub mixes: Vec<[Mix; 2]>,
    pub head: Mix,
    pub ple: Option<Ple>,
    /// The f32 norms and conv kernel.
    buf: Buffer,
    /// f32 `[rows, hc d]`: the streams.
    xw: Buffer,
    /// f16 `[rows, hc d]` (sized f32: the head's gathered rows pass through it): the normed streams.
    xn: Buffer,
    /// f16 `[rows, hc d]`: the gates.
    gate: Buffer,
    /// f16 `[rows, rank + hc]`: the down projection, then its silu `[rows, rank]` in `lo`.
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
    /// A `qwen4exp` GGUF's hyper-connections and n-gram table for `layers` trunk layers, `rows` rows a
    /// step; None for any other arch. `BadGguf` for a missing key or tensor, as llama.cpp refuses them.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        g: &Gguf,
        c: &ModelConfig,
        path: &Path,
        h: &qwen35::Hybrid,
        f: Finds,
        rows: i64,
        dev: &Device,
        s: &Stream,
    ) -> Result<Option<Qwen4>, LoadError> {
        if c.arch != Arch::Qwen4 {
            return Ok(None);
        }
        let bad = LoadError::BadGguf(code::KEY, 0);
        let (hc, rank) = (
            i64::from(need_u32(g, "hyper_connection.count")?),
            i64::from(need_u32(g, "hyper_connection.low_rank")?),
        );
        // transformers, vLLM and SGLang refuse a count of 1: there is nothing to mix.
        if !(2..=64).contains(&hc) {
            return Err(bad);
        }
        let d = i64::from(c.d_model);
        let wide = hc * d;
        let alloc =
            |bytes: u64| Buffer::alloc(dev, bytes.max(1)).map_err(|e| fit_err(dev, bytes, e));
        // The norms with 1 / hc folded in, in mix order, then the conv kernel.
        let mut host: Vec<f32> = Vec::new();
        let mut norm = |name: &str| -> Result<u64, LoadError> {
            let raw = (f.read)(name, &[wide])?;
            let at = DType::F32.bytes(host.len() as u64);
            let k = 1.0 / hc as f32;
            host.extend(
                raw.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * k),
            );
            Ok(at)
        };
        let mut mixes = Vec::with_capacity(c.n_layers as usize);
        for i in 0..c.n_layers {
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
        let ple = Ple::load(g, c, path, h, &f, &mut host, rows, dev)?;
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
            ple,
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
        let mixes = self.mixes.iter().flatten().chain([&self.head]);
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
}

/// A float matrix as an f16 side copy, else a quantized one.
fn side_or_need(f: &Finds, name: &str, shape: &[i64]) -> Result<W, LoadError> {
    match (f.side)(name, shape) {
        Err(LoadError::UnsupportedQuant(_)) => (f.need)(name, shape),
        r => r,
    }
}

impl Ple {
    #[allow(clippy::too_many_arguments)]
    fn load(
        g: &Gguf,
        c: &ModelConfig,
        path: &Path,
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
                _ => f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
            }
        };
        if !matches!(conv_t.ggml_type, 0 | 1) {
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
        let file = File::open(path).map_err(|_| LoadError::Io)?;
        let map = Mmap::map(&file).map_err(|_| LoadError::Io)?;
        let cpu = Device::open(CPU_COMPUTE).map_err(backend)?;
        let staged = row * (rows as u64) * n_heads as u64;
        let calloc = |b: u64| Buffer::alloc(&cpu, b.max(1)).map_err(|e| fit_err(&cpu, b, e));
        let dalloc = |b: u64| Buffer::alloc(dev, b.max(1)).map_err(|e| fit_err(dev, b, e));
        Ok(Some(Ple {
            layer,
            key: (f.need)(&n("key"), &[wide, width])?,
            value: (f.need)(&n("value"), &[d, width])?,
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
                map,
                at: g.data_offset + t.offset,
                row,
                dtype,
                n: dims[0] as u64,
                cpu: Stream::new(&cpu).map_err(backend)?,
                stage: calloc(staged)?,
                bytes: RefCell::new(vec![0; staged as usize]),
                rows: dalloc(staged)?,
            },
            emb: dalloc(DType::F16.bytes((rows * width) as u64))?,
            primed: Cell::new(None),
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
fn f16_to_f32(h: u16) -> f32 {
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

    /// The host step of a pass of a model with an n-gram table ([`Model::embed_context`]): each row's
    /// table rows, gathered from the map and staged on the device for the pass's dequant.
    pub(super) fn ple_gather(&self, s: &Stream, ctx: &[i32]) -> Result<(), KError> {
        let Some(p) = self.q4.as_ref().and_then(|q| q.ple.as_ref()) else {
            return Ok(());
        };
        let n = p.mult.len();
        let rows = (ctx.len() / n) as i64;
        if !ctx.len().is_multiple_of(n) || rows > self.max_rows {
            return Err(KError::InvalidArg);
        }
        let t = &p.table;
        let ids = p.rows(ctx);
        for (i, &id) in ids.iter().enumerate() {
            if id >= t.n {
                return Err(KError::InvalidArg);
            }
            let from = t.at + id * t.row;
            t.cpu
                .upload_map(&t.stage, i as u64 * t.row, &t.map, from..from + t.row)?;
        }
        let mut bytes = t.bytes.borrow_mut();
        let bytes = &mut bytes[..ids.len() * t.row as usize];
        if !bytes.is_empty() {
            t.cpu.download(&t.stage, 0, bytes)?;
            s.upload(&t.rows, 0, bytes)?;
        }
        p.primed.set(Some(rows));
        Ok(())
    }

    /// Mix `m` of the streams `x` (f32 `[n, hc d]`) into `out` (f16 `[n, d]`), through the scratch at
    /// `xn` and `gate` (f16 `[n, hc d]`); its inject (f16 `[n, hc]`, a view of the scratch) where it has
    /// one.
    fn hc_mix<'a>(
        &'a self,
        s: &Stream,
        m: &Mix,
        x: &Tensor,
        xn: &Tensor,
        gate: &Tensor,
        out: &Tensor,
    ) -> Result<Option<Tensor<'a>>, KError> {
        let q = self.q4()?;
        let (n, d) = (x.shape()[0], i64::from(self.cfg.d_model));
        let norm = Tensor::new(&q.buf, m.norm, DType::F32, &[q.hc, d])?;
        ops::hc_norm(s, x, &norm, self.cfg.rms_eps, xn)?;
        let lo_inj = Tensor::new(&q.lo_inj, 0, DType::F16, &[n, m.down.shape[0]])?;
        self.linear(s, m.down, None, xn, &lo_inj)?;
        let lo = Tensor::new(&q.lo, 0, DType::F16, &[n, q.rank])?;
        ops::silu(s, &lo_inj.cols(0, q.rank)?, &lo)?;
        self.linear(s, m.up, None, &lo, gate)?;
        ops::hc_mix(s, xn, gate, out)?;
        m.inject.then(|| lo_inj.cols(q.rank, q.hc)).transpose()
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
        // (`fusing` is off and adapters are refused), but the host-expert path checks it.
        let x = Tensor::new(&sc.x, 0, DType::F32, &[rows, d])?;
        let h = Tensor::new(&sc.h, 0, DType::F16, &[rows, d])?;
        let t = Tensor::new(&sc.t, 0, DType::F16, &[rows, d])?;
        let [xw, xn, gate] = self.hc_scratch(rows)?;
        if let Some(p) = q.ple.as_ref().filter(|p| p.layer == i) {
            self.ple(s, p, &xw, &xn, &gate, &h, state)?;
        }
        let [attn, ffn] = &q.mixes[i];
        let inject = self.hc_mix(s, attn, &xw, &xn, &gate, &h)?;
        let inject = inject.ok_or(KError::InvalidArg)?;
        let added = match &l.mixer {
            Mixer::Attn(a) => self.attention(s, b, kv, a, io, &h, &t, &x)?,
            Mixer::Gdn(g) => self.gdn(s, g, &h, state, &t, None, &x)?,
        };
        if added {
            return Err(KError::InvalidArg);
        }
        ops::hc_post(s, &xw, &t, &inject)?;
        let host_h = match (&l.ffn, &sc.route, self.moe) {
            (Ffn::Moe { host: true, .. }, Some(route), Some(m)) => {
                let used = i64::from(m.used);
                let at = DType::F32.bytes((rows * (i64::from(m.experts) + 2 * used)) as u64);
                Some(Tensor::new(route, at, DType::F16, &[rows, d])?)
            }
            _ => None,
        };
        let h = host_h.as_ref().unwrap_or(&h);
        let inject = self.hc_mix(s, ffn, &xw, &xn, &gate, h)?;
        let inject = inject.ok_or(KError::InvalidArg)?;
        match l.ffn {
            Ffn::Dense { gate, up, down } => {
                self.dense_ffn(s, gate, up, down, h, &t, None)?;
            }
            Ffn::Moe {
                router,
                gate,
                up,
                down,
                host,
                shared,
                cold,
                ..
            } => {
                // llama.cpp adds the shared and routed outputs before the post; the post is linear in
                // them, so each takes its own.
                if let Some(sh) = shared {
                    self.shared_ffn(s, &sh, h, &t)?;
                    ops::hc_post(s, &xw, &t, &inject)?;
                }
                self.moe_ffn(s, i, router, [gate, up, down], cold, host, h, &t, &x, None)?;
            }
        }
        ops::hc_post(s, &xw, &t, &inject)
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
        let q = self.q4()?;
        let n = ids.shape()[0];
        let wide = q.hc * i64::from(self.cfg.d_model);
        let [xw, ..] = self.hc_scratch(rows)?;
        let xs = Tensor::new(&q.xn, 0, DType::F32, &[n, wide])?;
        ops::embed(s, &xw, ids, &xs)?;
        let xn = Tensor::new(&q.gate, 0, DType::F16, &[n, wide])?;
        let gate = Tensor::new(&q.xn, 0, DType::F16, &[n, wide])?;
        self.hc_mix(s, &q.head, &xs, &xn, &gate, out)?;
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
        ops::ple_gate(s, xw, xn, h, &wk, &wq, &wc, self.cfg.rms_eps, gate)?;
        let wide = xw.shape()[1];
        let kernel = Tensor::new(&q.buf, p.conv, DType::F32, &[wide, i64::from(p.kernel)])?;
        self.ple_conv(s, p, &kernel, gate, xn, state)?;
        ops::add(s, xw, xn, xw)
    }
}
