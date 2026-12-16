//! Routed-expert tensors rewritten at load into Splash's weight planes (kernels/src/metal/planes_abi.h) for
//! Metal's planes expert kernels ([`wanted`]: on by default for qwen35moe on Apple GPU family 10), and with them the
//! dense projections for its dense planes kernels ([`dense_wanted`]: on with them unless LARCH_METAL_DENSE_PLANES=0).
//! The planes of a
//! 64-row tile hold the tile's GGUF bytes rearranged, so a tensor keeps its size and offset and a load
//! rewrites it tile by tile on its way to the device (as nq3's load-time repack did, c382523).

use larch_kernels::{Backend, Buffer, DType, Device, DeviceProps, KError, Stream, Tensor, ops};

use crate::config::Arch;

/// Rows a plane tile holds (planes_abi.h `PL_TILE_ROWS`).
pub const TILE_ROWS: u64 = 64;

/// The grouping's most experts (backend.mm `MOE_ROUTE_MAX`).
const MAX_EXPERTS: u64 = 512;

/// Apple GPU family 10's `MTLGPUFamily` value (an M5's), from which Metal's planes passes may load.
pub(crate) const APPLE10: u32 = 1010;

/// Whether a load of `arch` on a device of `props` rewrites its routed experts into planes:
/// `LARCH_METAL_EXPERT_PLANES=1` always, any other value never; unset, a qwen35moe load on Apple GPU
/// family 10 or later, the case measured (8 Dec, M5 24 GB, the hybrid MoE target with the 16/32/64-row
/// tiles and vv_gdn_few, no drafter): 8 chats 107.4 -> 112.4 tok/s against the 8-row tiles and
/// 102.5 against native (P1); load ~31 s against ~5 s for the CPU repack. The load stays native where
/// [`runs`] fails (before macOS 26.4) or the load is not whole-resident.
// ponytail: other archs (Qwen 4, Inkling) stay opt-in until an A/B on each shows the same.
pub fn wanted(props: &DeviceProps, arch: Arch) -> bool {
    match std::env::var("LARCH_METAL_EXPERT_PLANES") {
        Ok(v) => v == "1",
        Err(_) => {
            props.backend == Backend::Metal && props.arch_code >= APPLE10 && arch == Arch::Qwen35Moe
        }
    }
}

/// Says once a process, on stderr, why a load with the switch on keeps its experts native.
pub fn native(why: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| eprintln!("larch_expert_planes_native,{why}"));
}

/// The planes dtype of a native format [`converts`] takes.
pub fn planes(native: DType) -> Option<DType> {
    match native {
        DType::Q3K => Some(DType::PlQ3K),
        DType::Q4K => Some(DType::PlQ4K),
        DType::Q5K => Some(DType::PlQ5K),
        DType::Q6K => Some(DType::PlQ6K),
        DType::Q8_0 => Some(DType::PlQ8_0),
        _ => None,
    }
}

/// Whether `s`'s device runs expert kernels on planes: one zero expert of 64 rows of Q8_0 planes
/// through `mmvq_id` at one row. Metal answers UNSUPPORTED up front where its planes passes did not
/// load (before macOS 26.4, or without Apple GPU family 10 and the tensor API), as does any backend
/// without them; then the load keeps its experts native.
pub fn runs(dev: &Device, s: &Stream) -> Result<bool, KError> {
    // w [64, 256] at 0, x [1, 256] at 17,408, ids [1, 1] at 17,920, out [1, 1, 64] at 17,936.
    let b = Buffer::alloc(dev, 18_064)?;
    s.upload(&b, 0, &[0u8; 18_064])?;
    let pl = planes(DType::Q8_0).ok_or(KError::InvalidArg)?;
    let w = Tensor::new(&b, 0, pl, &[TILE_ROWS as i64, 256])?;
    let x = Tensor::new(&b, 17_408, DType::F16, &[1, 256])?;
    let ids = Tensor::new(&b, 17_920, DType::I32, &[1, 1])?;
    let out = Tensor::new(&b, 17_936, DType::F16, &[1, 1, TILE_ROWS as i64])?;
    match ops::mmvq_id(s, &w, &x, &ids, None, None, &out).and_then(|()| s.sync()) {
        Ok(()) => Ok(true),
        Err(KError::Unsupported) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Whether a load of `arch` on a device of `props` also rewrites its dense projections into planes for Metal's
/// dense planes kernels (backend.mm `LARCH_METAL_DENSE_PLANES`, which builds them under the same switch): a
/// qwen35moe load that [`wanted`] rewrites the experts of, the layout Splash reads its dense weights in, unless
/// `LARCH_METAL_DENSE_PLANES=0`. Measured (9 Dec, M5 24 GB, q36, back to back): 4 chats 114.4 against 111.6 tok/s,
/// 1 chat even. The load keeps them native where [`dense_runs`] fails, and where it keeps the experts native.
/// A Qwen 4 load takes them on Apple GPU family 10 unless `LARCH_METAL_DENSE_PLANES=0`, with or without
/// expert planes (its 24 GB load keeps experts in the SSD store): its m18 prompt profile (QP1, M5, 13 Dec,
/// 8,192 tokens) had dense projections at ~33% of GPU time on the native kernels, and planes ran pp8192 +3.1%
/// and 8 chats +2.9% (ahead in both halves), 1-row decode and 1 chat within 1.1% (QP2, back to back).
// ponytail: other archs stay native until their weights' readers are checked for planes (row views, host reads).
pub fn dense_wanted(props: &DeviceProps, arch: Arch) -> bool {
    let env = std::env::var("LARCH_METAL_DENSE_PLANES");
    match arch {
        Arch::Qwen35Moe => wanted(props, arch) && !env.is_ok_and(|v| v == "0"),
        Arch::Qwen4 => {
            !env.is_ok_and(|v| v == "0")
                && props.backend == Backend::Metal
                && props.arch_code >= APPLE10
        }
        _ => false,
    }
}

/// Says once a process, on stderr, why a load that [`dense_wanted`] keeps its dense weights native.
pub fn dense_native(why: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| eprintln!("larch_dense_planes_native,{why}"));
}

/// Whether `t` is one of the planes dtypes, which only the planes kernels read (never `mmvq_verify`).
pub fn is_planes(t: DType) -> bool {
    matches!(
        t,
        DType::PlQ3K | DType::PlQ4K | DType::PlQ5K | DType::PlQ6K | DType::PlQ8_0
    )
}

/// Whether `s`'s device runs dense projections on planes: one zero 64-row Q8_0 planes matrix through `mmvq`
/// at one row. Metal loads its dense planes kernels all or none and answers UNSUPPORTED up front without
/// them (LARCH_METAL_DENSE_PLANES=0 in the backend, before macOS 26.4, or without Apple GPU family 10
/// and the tensor API), as does any backend without them; then the load keeps its dense weights native.
pub fn dense_runs(dev: &Device, s: &Stream) -> Result<bool, KError> {
    // w [64, 256] at 0, x [1, 256] at 17,408, out [1, 64] at 17,920.
    let b = Buffer::alloc(dev, 18_048)?;
    s.upload(&b, 0, &[0u8; 18_048])?;
    let pl = planes(DType::Q8_0).ok_or(KError::InvalidArg)?;
    let w = Tensor::new(&b, 0, pl, &[TILE_ROWS as i64, 256])?;
    let x = Tensor::new(&b, 17_408, DType::F16, &[1, 256])?;
    let out = Tensor::new(&b, 17_920, DType::F16, &[1, TILE_ROWS as i64])?;
    match ops::mmvq(s, &w, &x, None, &out).and_then(|()| s.sync()) {
        Ok(()) => Ok(true),
        Err(KError::Unsupported) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Whether this tensor is a dense projection [`dense_wanted`] rewrites: a matrix of Q3_K, Q4_K, Q5_K, Q6_K or
/// Q8_0 with GGML dims `[k, n]` that the dense planes kernels take (`k` whole units of 256 inputs, `n` whole
/// tiles of 64 rows), but not the token table (`embed` reads GGUF rows; a tied head is the same table), Qwen 4's
/// n-gram table, or a fused tensor the loader splits into row views (qwen35's `attn_qkv_gate` and
/// `ssm_beta_alpha`: a view's rows need not start on a tile, beta's and alpha's are 32 each). `views`: the load
/// checks each row view of a planes matrix starts and ends on a tile (Qwen 4's, whose `attn_qkv_gate` splits at
/// 8,192 and 4,096 rows), so `attn_qkv_gate` converts too.
pub fn converts_dense(name: &str, dtype: DType, dims: &[u64], views: bool) -> bool {
    let &[k, n] = dims else {
        return false;
    };
    let table = ["token_embd.weight", "per_layer_token_embd.weight"].contains(&name);
    let split = name.ends_with(".ssm_beta_alpha.weight")
        || (!views && name.ends_with(".attn_qkv_gate.weight"));
    planes(dtype).is_some()
        && dense_format(dtype)
        && !table
        && !split
        && k.is_multiple_of(256)
        && n > 0
        && n.is_multiple_of(TILE_ROWS)
}

/// Whether row views of a planes matrix that start at `starts` (each ending where the next starts, or
/// at the matrix's end, whole tiles by [`converts_dense`]) fall on its tiles, as the loader takes them.
pub fn views_on_tiles(starts: &[u64]) -> bool {
    starts.iter().all(|s| s.is_multiple_of(TILE_ROWS))
}

/// The alignment an upload keeps every tensor's file offset to, modulo: the GGUF default
/// (`general.alignment`), past Metal's 16 bytes for the planes kernels' uint4 loads and the
/// 4-byte f32 weights `Tensor::new` asks for.
pub const GONE_ALIGN: u64 = 32;

/// The bytes an upload leaves out of the device buffer for a gone run of `bytes`: whole
/// [`GONE_ALIGN`] units, the rest kept as padding, so the tensors after it keep their file
/// offsets modulo [`GONE_ALIGN`]. Leaving out the run's own bytes moved them by any amount: a
/// Q8_0 table of three 34-byte blocks put a 32-byte aligned f32 weight after it at 2 modulo 4.
pub fn left_out(bytes: u64) -> u64 {
    bytes / GONE_ALIGN * GONE_ALIGN
}

/// The bytes an upload leaves out before data-section offset `off`, for the gone runs `gone`
/// (sorted `(offset, bytes)`): a tensor at `off` sits at `off - gone_before(gone, off)`.
pub fn gone_before(gone: &[(u64, u64)], off: u64) -> u64 {
    (gone.iter().take_while(|r| r.0 < off))
        .map(|r| left_out(r.1))
        .sum()
}

/// Keeps the spans an upload without the data-section bytes `gone` (sorted `(offset, bytes)` runs)
/// places where Metal's planes kernels read them: 16-byte aligned, for their uint4 loads (backend.mm
/// `pl_dense_takes` and `moe_planes` refuse a planes weight off it at its first step). The upload
/// keeps offsets modulo [`GONE_ALIGN`] ([`left_out`]), so only a tensor the file itself places
/// off 16 bytes, or one that gone bytes run into, loads native instead.
pub fn keep_placed(spans: &mut Vec<Span>, gone: &[(u64, u64)]) {
    spans.retain(|p| {
        let end = p.off.saturating_add(p.bytes.max(1));
        let crossed = gone.iter().any(|&(o, b)| p.off < o + b && o < end);
        !crossed && (p.off - gone_before(gone, p.off)).is_multiple_of(16)
    });
}

/// Whether LARCH_METAL_DENSE_PLANES_FORMATS (a comma list of q3_k, q4_k, q5_k, q6_k, q8_0; unset: all) lets
/// [`converts_dense`] rewrite a dense matrix of `dtype`. On m18's 1-row decode (13 Dec, M5) the planes column tile
/// read Q6_K matrices much faster than the native kernel and Q8_0 about even, so a load may keep Q8_0 native.
fn dense_format(dtype: DType) -> bool {
    static FORMATS: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let name = match dtype {
        DType::Q3K => "q3_k",
        DType::Q4K => "q4_k",
        DType::Q5K => "q5_k",
        DType::Q6K => "q6_k",
        DType::Q8_0 => "q8_0",
        _ => return false,
    };
    let formats = FORMATS.get_or_init(|| std::env::var("LARCH_METAL_DENSE_PLANES_FORMATS").ok());
    formats
        .as_deref()
        .is_none_or(|f| f.split(',').any(|x| x.trim().eq_ignore_ascii_case(name)))
}

/// Whether this tensor is one the switch rewrites: a routed expert tensor
/// (`blk.N.ffn_{gate,up,down}_exps.weight`, an MTP block's too) of Q3_K, Q4_K, Q5_K, Q6_K or Q8_0
/// with GGML dims `[k, n, experts]` that the planes kernels take at every row count: `k` whole
/// gathers of 256 inputs, `n` whole tiles of 64 rows, at most 512 experts.
pub fn converts(name: &str, dtype: DType, dims: &[u64]) -> bool {
    let &[k, n, experts] = dims else {
        return false;
    };
    let routed =
        (name.strip_prefix("blk.").and_then(|r| r.split_once('.'))).is_some_and(|(layer, rest)| {
            layer.parse::<u32>().is_ok()
                && ["gate", "up", "down"]
                    .iter()
                    .any(|p| rest == format!("ffn_{p}_exps.weight"))
        });
    routed && takes(dtype, k, n) && (1..=MAX_EXPERTS).contains(&experts)
}

/// Whether the planes expert kernels take one expert's `[k, n]` matrix of `dtype` (GGML dims) at
/// every row count: a planes format, `k` whole gathers of 256 inputs and `n` whole tiles of 64 rows.
/// The rule [`converts`] applies to resident experts and the SSD store's plan to its slots.
pub fn takes(dtype: DType, k: u64, n: u64) -> bool {
    planes(dtype).is_some() && k.is_multiple_of(256) && n > 0 && n.is_multiple_of(TILE_ROWS)
}

/// A tensor the upload rewrites: its data-section bytes `[off, off + bytes)`, whole tiles of `tile`
/// bytes (64 rows), `k` elements a row of `native`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub off: u64,
    pub bytes: u64,
    pub tile: u64,
    pub native: DType,
    pub k: u64,
}

/// The [`Span`] of a tensor [`converts`] takes whose bytes are its dims' (else `None`: it loads as it is).
pub fn span(name: &str, dtype: DType, dims: &[u64], off: u64, bytes: u64) -> Option<Span> {
    converts(name, dtype, dims).then(|| whole(dtype, dims, off, bytes))?
}

/// [`span`] for a dense projection [`converts_dense`] takes.
pub fn dense_span(
    name: &str,
    dtype: DType,
    dims: &[u64],
    off: u64,
    bytes: u64,
    views: bool,
) -> Option<Span> {
    converts_dense(name, dtype, dims, views).then(|| whole(dtype, dims, off, bytes))?
}

/// The [`Span`] of a matrix (or stacked matrices) of GGML dims `dims` whose bytes are its dims'.
fn whole(dtype: DType, dims: &[u64], off: u64, bytes: u64) -> Option<Span> {
    let row = dtype.checked_bytes(dims[0])?;
    let tile = row.checked_mul(TILE_ROWS)?;
    let rows = (dims[1..].iter()).try_fold(1u64, |n, &d| n.checked_mul(d))?;
    (row.checked_mul(rows)? == bytes).then_some(Span {
        off,
        bytes,
        tile,
        native: dtype,
        k: dims[0],
    })
}

/// Rewrites `buf`, whole tiles of `span` from one of its tiles, into planes in place.
pub fn repack(span: &Span, buf: &mut [u8]) -> Result<(), KError> {
    let rows = buf.len() as u64 / span.tile * TILE_ROWS;
    larch_kernels::planes_repack_in_place(span.native, buf, rows, span.k)
}

/// [`repack`] of `buf`'s whole tiles split across up to the machine's cores, each thread its own tiles,
/// so the bytes are [`repack`]'s. The load runs it on every piece of a span (64 MB at most): on one thread
/// the q36 planes load took ~31 s against ~5 s mapped (8 Dec, M5 24 GB). A part whose thread the OS
/// cannot start (`Builder::spawn_scoped`'s error, where `Scope::spawn` panics) is repacked on this
/// thread after the others finish.
pub fn repack_threads(span: &Span, buf: &mut [u8]) -> Result<(), KError> {
    let tiles = buf.len() as u64 / span.tile;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()) as u64;
    if threads <= 1 || tiles <= 1 {
        return repack(span, buf);
    }
    let per = (tiles.div_ceil(threads.min(tiles)) * span.tile) as usize;
    let mut left = Vec::new();
    std::thread::scope(|sc| {
        let mut parts = Vec::new();
        for (i, part) in buf.chunks_mut(per).enumerate() {
            match std::thread::Builder::new().spawn_scoped(sc, move || repack(span, part)) {
                Ok(h) => parts.push(h),
                Err(_) => left.push(i),
            }
        }
        (parts.into_iter()).try_for_each(|h| h.join().unwrap_or(Err(KError::Launch)))
    })?;
    (buf.chunks_mut(per).enumerate())
        .filter(|(i, _)| left.contains(i))
        .try_for_each(|(_, part)| repack(span, part))
}

/// The next piece of an upload of data-section bytes `[from, end)` at `at`, read `chunk` bytes at a
/// time: whole tiles of the span `at` is in (at least one, at most what fits in `chunk`, never past
/// the span), or plain bytes up to the next span. `Err(span offset)` where a span is not whole inside
/// `[from, end)` or `at` is not on one of its tiles, so a piece would not be whole tiles.
pub fn piece(
    spans: &[Span],
    from: u64,
    at: u64,
    end: u64,
    chunk: u64,
) -> Result<(u64, Option<&Span>), u64> {
    match spans.iter().find(|t| t.off <= at && at < t.off + t.bytes) {
        Some(t) => {
            if t.off < from || t.off + t.bytes > end || !(at - t.off).is_multiple_of(t.tile) {
                return Err(t.off);
            }
            let tiles = (chunk / t.tile).max(1);
            Ok(((tiles * t.tile).min(t.off + t.bytes - at), Some(t)))
        }
        None => {
            let next = (spans.iter().map(|t| t.off))
                .filter(|&o| o > at)
                .min()
                .unwrap_or(u64::MAX);
            Ok((chunk.min(end - at).min(next - at), None))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_routed_experts_of_the_five_formats() {
        // The hybrid MoE target's: gate/up [256, 512, 2048], down [256, 2048, 512] (dims row first).
        assert!(converts(
            "blk.0.ffn_gate_exps.weight",
            DType::Q3K,
            &[2048, 512, 256]
        ));
        assert!(converts(
            "blk.39.ffn_up_exps.weight",
            DType::Q4K,
            &[2048, 512, 256]
        ));
        assert!(converts(
            "blk.7.ffn_down_exps.weight",
            DType::Q5K,
            &[512, 2048, 256]
        ));
        assert!(converts(
            "blk.1.ffn_down_exps.weight",
            DType::Q6K,
            &[512, 2048, 256]
        ));
        // An MTP block's experts, past the trunk's layers.
        assert!(converts(
            "blk.40.ffn_gate_exps.weight",
            DType::Q8_0,
            &[2048, 512, 256]
        ));
    }

    #[test]
    fn keeps_every_other_tensor_native() {
        let gate = "blk.0.ffn_gate_exps.weight";
        let ok = [2048, 512, 256];
        for name in [
            "blk.0.ffn_gate_shexp.weight",
            "blk.0.ffn_gate_cold_exps.weight",
            "blk.0.ffn_gate.weight",
            "blk.x.ffn_gate_exps.weight",
            "token_embd.weight",
            "blk.0.ffn_gate_exps.weight.extra",
        ] {
            assert!(!converts(name, DType::Q4K, &ok), "{name}");
        }
        for t in [DType::Q2K, DType::Q4_0, DType::Q5_0, DType::F16, DType::F32] {
            assert!(!converts(gate, t, &ok), "{t:?}");
        }
        assert!(!converts(gate, DType::Q8_0, &[2080, 512, 256])); // k not whole 256-input gathers
        assert!(!converts(gate, DType::Q4K, &[2048, 96, 256])); // an expert not whole 64-row tiles
        assert!(!converts(gate, DType::Q4K, &[2048, 512, 513])); // past the grouping's 512 experts
        assert!(!converts(gate, DType::Q4K, &[2048, 512])); // not stacked experts
    }

    /// The SSD store's plan takes an expert's slots as planes by the same rule as the resident
    /// experts: a Q8_0 expert whose `k` is whole Q8_0 blocks but not whole 256-input gathers stays
    /// native in both, as the planes kernels refuse it.
    #[test]
    fn the_store_and_the_resident_experts_take_the_same_shapes() {
        assert!(takes(DType::Q8_0, 2048, 512));
        assert!(takes(DType::Q3K, 2048, 512));
        assert!(!takes(DType::Q8_0, 2080, 512)); // k not whole 256-input gathers
        assert!(!takes(DType::Q4K, 2048, 96)); // n not whole 64-row tiles
        assert!(!takes(DType::Q4K, 2048, 0));
        assert!(!takes(DType::F16, 2048, 512)); // no planes format
    }

    /// A fused matrix converts only where its row views fall on tiles: Qwen 4's 8,192 + 4,096 rows
    /// do, 128 rows split 96 + 32 do not (the loader refuses such views of a planes matrix).
    #[test]
    fn a_fused_matrix_converts_where_its_views_fall_on_tiles() {
        assert!(views_on_tiles(&[8192]));
        assert!(views_on_tiles(&[0, 64, 128]));
        assert!(!views_on_tiles(&[96]));
        assert!(!views_on_tiles(&[64, 100]));
    }

    /// The upload leaves gone bytes out in whole 32-byte units, so a planes weight after a Q8_0
    /// table of three 34-byte blocks (and 10 more bytes) keeps its file alignment and stays planes;
    /// one the file places off 16 bytes, or one that gone bytes run into (a crafted file; the load
    /// then refuses it), loads native.
    #[test]
    fn a_planes_weight_keeps_its_alignment_after_the_gone_bytes() {
        let span = |off| Span {
            off,
            bytes: 64,
            tile: 64,
            native: DType::Q8_0,
            k: 256,
        };
        let gone = [(0, 34 * 3), (512, 10)];
        assert_eq!(gone_before(&gone, 256), 96);
        assert_eq!(gone_before(&gone, 1024), 96);
        let mut spans = vec![span(256), span(1024), span(2048), span(2056)];
        keep_placed(&mut spans, &gone);
        assert_eq!(spans, [span(256), span(1024), span(2048)]);
        let mut inside = vec![span(32)];
        keep_placed(&mut inside, &[(0, 16), (16, 64)]);
        assert_eq!(inside, []);
    }

    /// Every offset after gone runs of any length keeps its value modulo 32: a 32-byte aligned
    /// f32 weight after the 102-byte table stays 4-byte aligned in the upload.
    #[test]
    fn gone_runs_keep_offsets_modulo_32() {
        for bytes in [1u64, 16, 31, 32, 33, 102, 1000] {
            let gone = [(64, bytes)];
            let next = (64 + bytes).div_ceil(32) * 32;
            let at = next - gone_before(&gone, next);
            assert_eq!(at % 32, 0, "{bytes} bytes gone");
            assert!(at >= 64 && at <= next);
        }
    }

    #[test]
    fn converts_dense_projections_but_not_tables_or_split_tensors() {
        // The hybrid MoE target's attention, Gated DeltaNet, shared expert and head projections (dims row first).
        for (name, t, dims) in [
            ("blk.3.attn_q.weight", DType::Q5K, [2048, 8192]),
            ("blk.0.attn_qkv.weight", DType::Q3K, [2048, 8192]),
            ("blk.0.ssm_out.weight", DType::Q6K, [4096, 2048]),
            ("blk.9.ffn_down_shexp.weight", DType::Q8_0, [512, 2048]),
            ("output.weight", DType::Q4K, [2048, 248_320]),
        ] {
            assert!(converts_dense(name, t, &dims, false), "{name}");
        }
        let q = [2048, 4096];
        for name in [
            "token_embd.weight",
            "per_layer_token_embd.weight",
            "blk.0.attn_qkv_gate.weight",
            "blk.0.ssm_beta_alpha.weight",
        ] {
            assert!(!converts_dense(name, DType::Q8_0, &q, false), "{name}");
        }
        // With views checked at load (Qwen 4), the fused GDN projection converts; beta and alpha (32 rows) never.
        assert!(converts_dense(
            "blk.0.attn_qkv_gate.weight",
            DType::Q6K,
            &[2048, 12_288],
            true
        ));
        assert!(!converts_dense(
            "blk.0.ssm_beta_alpha.weight",
            DType::Q8_0,
            &q,
            true
        ));
        for t in [DType::Q2K, DType::Q4_0, DType::F16, DType::F32] {
            assert!(
                !converts_dense("blk.0.attn_q.weight", t, &q, false),
                "{t:?}"
            );
        }
        let q4 = DType::Q4K;
        assert!(!converts_dense(
            "blk.0.ssm_beta.weight",
            q4,
            &[2048, 32],
            false
        )); // rows not whole tiles
        assert!(!converts_dense(
            "blk.0.attn_q.weight",
            DType::Q8_0,
            &[2080, 4096],
            false
        )); // k not whole units
        assert!(!converts_dense(
            "blk.0.ffn_gate_exps.weight",
            q4,
            &[2048, 512, 256],
            false
        )); // stacked experts
        assert!(!converts("blk.0.attn_q.weight", q4, &q)); // and the expert switch keeps it native
    }

    #[test]
    fn a_dense_span_is_its_matrix_whole() {
        // Q8_0, k 256: 17,408 bytes a tile; 3 tiles.
        let t = dense_span(
            "blk.1.attn_output.weight",
            DType::Q8_0,
            &[256, 192],
            64,
            3 * 17408,
            false,
        );
        let t = t.unwrap();
        assert_eq!(
            (t.off, t.tile, t.k, t.native),
            (64, 17408, 256, DType::Q8_0)
        );
        let short = dense_span(
            "blk.1.attn_output.weight",
            DType::Q8_0,
            &[256, 192],
            64,
            17408,
            false,
        );
        assert_eq!(short, None);
        let experts = dense_span(
            "blk.2.ffn_up_exps.weight",
            DType::Q8_0,
            &[256, 64, 3],
            0,
            3 * 17408,
            false,
        );
        assert_eq!(experts, None);
    }

    #[test]
    fn a_span_is_only_a_tensor_whose_bytes_are_its_dims() {
        // Q8_0, k 256: 272 bytes a row, 17,408 a tile; 3 experts of 64 rows.
        let dims = [256, 64, 3];
        let t = span(
            "blk.2.ffn_up_exps.weight",
            DType::Q8_0,
            &dims,
            4096,
            3 * 17408,
        )
        .unwrap();
        assert_eq!((t.tile, t.k, t.native), (17408, 256, DType::Q8_0));
        assert_eq!(
            span("blk.2.ffn_up_exps.weight", DType::Q8_0, &dims, 4096, 17408),
            None
        );
        assert_eq!(
            span("output.weight", DType::Q8_0, &dims, 4096, 3 * 17408),
            None
        );
    }

    #[test]
    fn pieces_are_whole_tiles_of_a_span_and_plain_bytes_stop_at_it() {
        let t = span(
            "blk.0.ffn_down_exps.weight",
            DType::Q8_0,
            &[256, 64, 3],
            1000,
            3 * 17408,
        )
        .unwrap();
        let spans = [t];
        let chunk = 2 * 17408 + 5;
        let end = 100_000;
        // Plain bytes up to the span, then two tiles, the last tile, plain bytes to the end.
        assert_eq!(piece(&spans, 0, 0, end, chunk), Ok((1000, None)));
        assert_eq!(
            piece(&spans, 0, 1000, end, chunk),
            Ok((2 * 17408, Some(&t)))
        );
        assert_eq!(
            piece(&spans, 0, 1000 + 2 * 17408, end, chunk),
            Ok((17408, Some(&t)))
        );
        let past = 1000 + 3 * 17408;
        assert_eq!(piece(&spans, 0, past, end, chunk), Ok((chunk, None)));
        assert_eq!(piece(&spans, 0, end - 10, end, chunk), Ok((10, None)));
        // A chunk under a tile still moves a whole tile.
        assert_eq!(piece(&spans, 0, 1000, end, 100), Ok((17408, Some(&t))));
        // Plain bytes with no span ahead.
        assert_eq!(piece(&[], 0, 0, 50, chunk), Ok((50, None)));
    }

    #[test]
    fn an_upload_in_pieces_rewrites_each_span_as_a_whole_repack_does() {
        // 100 plain bytes, a Q4_K tensor of 3 tiles (k 512: 288 bytes a row, 18,432 a tile), 50 plain bytes.
        let t = span(
            "blk.3.ffn_gate_exps.weight",
            DType::Q4K,
            &[512, 64, 3],
            100,
            3 * 18432,
        )
        .unwrap();
        let end = 100 + t.bytes + 50;
        let mut seed = 9u64;
        let file: Vec<u8> = (0..end)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 56) as u8
            })
            .collect();
        let mut want = file.clone();
        let tensor = &file[100..(100 + t.bytes) as usize];
        larch_kernels::planes_repack(
            DType::Q4K,
            tensor,
            &mut want[100..(100 + t.bytes) as usize],
            192,
            512,
        )
        .unwrap();
        assert_ne!(want, file);
        let (spans, mut got, mut at) = ([t], Vec::new(), 0);
        while at < end {
            let (n, s) = piece(&spans, 0, at, end, 2 * 18432 + 7).unwrap();
            let mut c = file[at as usize..(at + n) as usize].to_vec();
            if let Some(s) = s {
                repack(s, &mut c).unwrap();
            }
            got.extend(c);
            at += n;
        }
        assert_eq!(got, want);
        // The threaded repack of the whole span is the same bytes.
        let mut threaded = file[100..(100 + t.bytes) as usize].to_vec();
        repack_threads(&t, &mut threaded).unwrap();
        assert_eq!(threaded, want[100..(100 + t.bytes) as usize]);
    }

    #[test]
    fn a_piece_that_would_cut_a_tile_is_refused() {
        let t = span(
            "blk.0.ffn_down_exps.weight",
            DType::Q8_0,
            &[256, 64, 3],
            1000,
            3 * 17408,
        )
        .unwrap();
        let spans = [t];
        // The upload starts inside the span, ends inside it, or reaches it off a tile.
        assert_eq!(piece(&spans, 2000, 2000, 100_000, 1 << 20), Err(1000));
        assert_eq!(piece(&spans, 0, 1000, 20_000, 1 << 20), Err(1000));
        assert_eq!(piece(&spans, 0, 1001, 100_000, 1 << 20), Err(1000));
    }
}
