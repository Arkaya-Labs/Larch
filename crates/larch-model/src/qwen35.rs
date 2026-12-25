//! Qwen 3.5 (`qwen35`, `qwen35moe`), as llama.cpp builds it (`src/models/qwen35moe.cpp`), on the
//! [`Transformer`]'s loader and linear routes:
//! - Gated DeltaNet layers (three in four by default) in place of attention: one projection to the
//!   conv channels (q, k, v), one to the output gate z and two to the per-head decay input alpha and
//!   write strength beta; `larch_gdn_conv`, `larch_gdn`; then an RMS norm per head times silu(z)
//!   and the out projection. The state lives in [`States`], one slot per sequence, not in the KV pool.
//! - Full attention whose Q projection holds a [q, gate] pair per head: two small gemms with 0/1
//!   matrices split them exactly, and `sigmoid(gate)` scales the attention output before `wo`.
//! - qwen35moe's shared expert: a dense FFN beside the routed experts, scaled by the sigmoid of a
//!   one-column gate.

use super::*;
use crate::gguf::Value;
use crate::{Grown, StateBatch};
use larch_kernels::{GdnState, Link};

/// A loader lookup: a tensor by name and shape.
type Find<'a> = &'a dyn Fn(&str, &[i64]) -> Result<W, LoadError>;
/// Rows `[r0, r0 + n)` of a matrix by name and shape: a quant row view or a float side copy.
type Split<'a> = &'a dyn Fn(&str, &[i64], i64, i64) -> Result<W, LoadError>;

/// The Gated DeltaNet ops' slots, row counts and snapshot table, as a step or a replay routes them,
/// and on a folding step ([`States::fold`]) each row's parent and each sequence's kept row, which
/// take the tree ops.
type Route<'a> = (
    &'a Tensor<'a>,
    &'a Tensor<'a>,
    Option<&'a Tensor<'a>>,
    Option<(&'a Tensor<'a>, &'a Tensor<'a>)>,
);

/// A routed step's tensors of [`Route`] but its row counts, which the batch holds, and a late-folding
/// step's pending lengths and rows ([`States::pending`]).
type StepRoute<'a> = Result<
    Option<(
        Tensor<'a>,
        Option<Tensor<'a>>,
        Option<(Tensor<'a>, Tensor<'a>)>,
        Option<(Tensor<'a>, Tensor<'a>)>,
    )>,
    KError,
>;

/// A late-folding step's pending rows for one Gated DeltaNet layer ([`States::late`]): each sequence's
/// count (`lens`, i32 `[seqs]`) and rows (`rows`, i32, into the tensors below, sequence by sequence) of the
/// branches the last step's checks kept, that layer's record of them (`x` the conv input, `alpha` and
/// `beta`, `[P, ..]` from the record's half this step does not write), and scratch for their conv
/// outputs (`out`, f16 `[P, channels]`), which the delta rule then reads.
struct Pending<'a> {
    lens: &'a Tensor<'a>,
    rows: &'a Tensor<'a>,
    x: Tensor<'a>,
    alpha: Tensor<'a>,
    beta: Tensor<'a>,
    out: Tensor<'a>,
}

/// Where the recurrent layers are, their geometry and the shared expert's width.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Hybrid {
    /// Per layer: Gated DeltaNet (true) or full attention.
    pub recurrent: Vec<bool>,
    pub kernel: u32,
    pub k_heads: u32,
    pub v_heads: u32,
    pub head_dim: u32,
    /// qwen35moe's shared expert width; 0 in the dense model.
    pub shared_ffn: u32,
}

impl Hybrid {
    /// The hybrid layout of a qwen35 or qwen35moe GGUF, None for any other arch. `BadGguf(KEY, 0)`
    /// for a missing key; `UnsupportedArch` for k and v heads of different widths, which
    /// `larch_gdn` does not take.
    pub fn from_gguf(g: &Gguf, c: &ModelConfig) -> Result<Option<Hybrid>, LoadError> {
        let name = match c.arch {
            Arch::Qwen35 => "qwen35",
            Arch::Qwen35Moe => "qwen35moe",
            Arch::Qwen4 => "qwen4exp",
            _ => return Ok(None),
        };
        let bad = LoadError::BadGguf(code::KEY, 0);
        let get = |k: &str| g.get(&format!("{name}.{k}"));
        let u = |k: &str| {
            get(k)
                .map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or(bad))
                .transpose()
        };
        let need = |k: &str| u(k)?.filter(|&v| v > 0).ok_or(bad);
        let (kernel, state) = (need("ssm.conv_kernel")?, need("ssm.state_size")?);
        let (inner, k_heads) = (need("ssm.inner_size")?, need("ssm.group_count")?);
        let v_heads = need("ssm.time_step_rank")?;
        // llama.cpp: k heads are state_size wide, v heads inner_size / time_step_rank.
        if kernel < 2 || !v_heads.is_multiple_of(k_heads) {
            return Err(bad);
        }
        if v_heads.checked_mul(state) != Some(inner) {
            return Err(LoadError::UnsupportedArch);
        }
        // The plan sizes a slot's state from these keys before any tensor is checked
        // (`Transformer::hybrid_bytes`), so a crafted header fails here, not in that product.
        let channels = (2 * u128::from(k_heads) + u128::from(v_heads)) * u128::from(state);
        let slot =
            4 * u128::from(inner) * u128::from(state) + 2 * u128::from(kernel - 1) * channels;
        if u64::try_from(slot).is_err() {
            return Err(bad);
        }
        let n = c.n_layers as usize;
        let recurrent = match get("attention.recurrent_layers").and_then(Value::as_arr) {
            Some(a) => {
                let flags: Option<Vec<bool>> = a
                    .iter()
                    .map(|v| match v {
                        Value::Bool(b) => Some(*b),
                        v => v.as_u64().map(|x| x != 0),
                    })
                    .collect();
                // The array may also cover the multi-token-prediction blocks past the trunk.
                let mut flags = flags.filter(|f| f.len() >= n).ok_or(bad)?;
                flags.truncate(n);
                flags
            }
            None => {
                let every = u("full_attention_interval")?.unwrap_or(4).max(1);
                (0..c.n_layers).map(|i| (i + 1) % every != 0).collect()
            }
        };
        let shared_ffn = match c.arch {
            Arch::Qwen35Moe | Arch::Qwen4 => u("expert_shared_feed_forward_length")?
                .filter(|&v| v > 0)
                .unwrap_or(c.ffn),
            _ => 0,
        };
        Ok(Some(Hybrid {
            recurrent,
            kernel,
            k_heads,
            v_heads,
            head_dim: state,
            shared_ffn,
        }))
    }

    /// Conv channels: q, k (k_heads each) and v (v_heads), head_dim wide.
    pub fn channels(&self) -> i64 {
        (2 * i64::from(self.k_heads) + i64::from(self.v_heads)) * i64::from(self.head_dim)
    }

    /// Width of v, z and the layer's output before `ssm_out`.
    pub fn v_dim(&self) -> i64 {
        i64::from(self.v_heads) * i64::from(self.head_dim)
    }

    /// Gated DeltaNet layers.
    pub fn gdn_layers(&self) -> u32 {
        self.recurrent.iter().filter(|&&r| r).count() as u32
    }

    /// A load on a device without the Gated DeltaNet ops (HIP so far) is refused here with
    /// `UnsupportedArch`, not at its first step, whose error ends the engine: one row of zeros through
    /// `larch_gdn_conv` and `larch_gdn`, at the layers' own widths, in buffers freed after.
    pub(super) fn refuse_unsupported(
        &self,
        eps: f32,
        dev: &Device,
        s: &Stream,
    ) -> Result<(), LoadError> {
        if self.gdn_layers() == 0 {
            return Ok(());
        }
        let (ch, v) = (self.channels(), i64::from(self.v_heads));
        let zeros = |bytes: u64| {
            let b = Buffer::alloc(dev, bytes)?;
            s.upload(&b, 0, &vec![0u8; bytes as usize])?;
            Ok::<_, KError>(b)
        };
        let ran = (|| {
            let (conv, ssm) = self.slot_bytes();
            let (conv, ssm) = (zeros(conv)?, zeros(ssm)?);
            let state = GdnState {
                conv: &conv,
                ssm: &ssm,
                n_slots: 1,
                n_layers: 1,
                kernel: self.kernel,
                k_heads: self.k_heads,
                v_heads: self.v_heads,
                head_dim: self.head_dim,
            };
            let kernel = i64::from(self.kernel);
            let (x, w, row) = (
                zeros(DType::F16.bytes(ch as u64))?,
                zeros(DType::F32.bytes((ch * kernel) as u64))?,
                zeros(DType::F32.bytes(v as u64))?,
            );
            let (qkv, out) = (zeros(x.bytes())?, zeros(x.bytes())?);
            let (slot, len) = (zeros(4)?, zeros(4)?);
            s.upload(&len, 0, &1i32.to_le_bytes())?;
            let (x, w) = (
                Tensor::new(&x, 0, DType::F16, &[1, ch])?,
                Tensor::new(&w, 0, DType::F32, &[ch, kernel])?,
            );
            let qkv = Tensor::new(&qkv, 0, DType::F16, &[1, ch])?;
            let out = Tensor::new(&out, 0, DType::F16, &[1, self.v_dim()])?;
            let (rows, vector) = (
                Tensor::new(&row, 0, DType::F32, &[1, v])?,
                Tensor::new(&row, 0, DType::F32, &[v])?,
            );
            let slot = Tensor::new(&slot, 0, DType::I32, &[1])?;
            let len = Tensor::new(&len, 0, DType::I32, &[1])?;
            ops::gdn_conv(s, &x, &w, &state, 0, &slot, &len, None, &qkv)?;
            ops::gdn(
                s, &qkv, &rows, &rows, &vector, &vector, eps, &state, 0, &slot, &len, None, &out,
            )?;
            s.sync()
        })();
        match ran {
            Err(KError::Unsupported) => Err(LoadError::UnsupportedArch),
            r => r.map_err(backend),
        }
    }

    /// Bytes of one slot of one layer: conv (f16) and ssm (f32).
    fn slot_bytes(&self) -> (u64, u64) {
        let hd = u64::from(self.head_dim);
        (
            DType::F16.bytes(u64::from(self.kernel - 1) * self.channels() as u64),
            DType::F32.bytes(u64::from(self.v_heads) * hd * hd),
        )
    }
}

/// One Gated DeltaNet layer's weights. `alpha` and `beta` are quantized, or f16 side copies when the
/// GGUF keeps them in float.
#[derive(Clone, Copy)]
pub(super) struct Gdn {
    pub qkv: W,
    pub z: W,
    pub alpha: W,
    pub beta: W,
    /// f32 `[channels, kernel]`.
    pub conv: W,
    pub dt: W,
    pub a: W,
    pub norm: W,
    pub out: W,
    /// This layer among the Gated DeltaNet layers: its part of [`States`].
    pub layer: u32,
}

/// qwen35moe's shared expert: dense gate, up and down, and its f16 side gate `[1, d]`.
#[derive(Clone, Copy)]
pub(super) struct Shared {
    pub gate_inp: W,
    pub gate: W,
    pub up: W,
    pub down: W,
}

impl Gdn {
    /// The weights of layer `i`, the `layer`-th recurrent one. `need` takes quant matrices and f32
    /// vectors, `f32` an f32 matrix, `proj` a matrix in either form (see [`Gdn`]), `split` rows of
    /// one: Qwen 4's converter merges qkv with z and beta with alpha, as llama.cpp loads either.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        g: &Gguf,
        h: &Hybrid,
        d: i64,
        i: u32,
        layer: u32,
        need: Find,
        f32: Find,
        proj: Find,
        split: Split,
    ) -> Result<Gdn, LoadError> {
        let n = |s: &str| format!("blk.{i}.{s}");
        let (ch, vd, vh) = (h.channels(), h.v_dim(), i64::from(h.v_heads));
        let (qkvz, ba) = (n("attn_qkv_gate.weight"), n("ssm_beta_alpha.weight"));
        let (qkv, z) = match g.tensor(&qkvz) {
            Some(_) => (
                split(&qkvz, &[ch + vd, d], 0, ch)?,
                split(&qkvz, &[ch + vd, d], ch, vd)?,
            ),
            None => (
                need(&n("attn_qkv.weight"), &[ch, d])?,
                need(&n("attn_gate.weight"), &[vd, d])?,
            ),
        };
        let (beta, alpha) = match g.tensor(&ba) {
            Some(_) => (
                split(&ba, &[2 * vh, d], 0, vh)?,
                split(&ba, &[2 * vh, d], vh, vh)?,
            ),
            None => (
                proj(&n("ssm_beta.weight"), &[vh, d])?,
                proj(&n("ssm_alpha.weight"), &[vh, d])?,
            ),
        };
        Ok(Gdn {
            qkv,
            z,
            alpha,
            beta,
            conv: f32(&n("ssm_conv1d.weight"), &[ch, i64::from(h.kernel)])?,
            dt: need(&n("ssm_dt.bias"), &[vh])?,
            a: need(&n("ssm_a"), &[vh])?,
            norm: need(&n("ssm_norm.weight"), &[i64::from(h.head_dim)])?,
            out: need(&n("ssm_out.weight"), &[d, vd])?,
            layer,
        })
    }
}

/// The hybrid layers' activations for up to `rows` rows, f16 unless noted.
pub(super) struct Scratch {
    /// The conv input, `[rows, channels]`, then the conv output in `conv`.
    qkv: Buffer,
    conv: Buffer,
    /// `[rows, v_dim]`: z, the delta rule's output, and the gated norm of it.
    z: Buffer,
    o: Buffer,
    gated: Buffer,
    /// f32 alpha `[rows, v_heads]`, then beta.
    ab: Buffer,
    /// The attention Q projection `[rows, heads, 2 head_dim]`, and its gates `[rows, heads * head_dim]`.
    qfull: Buffer,
    gate: Buffer,
    /// The 0/1 matrices `[head_dim, 2 head_dim]` that pick q (the first) and the gate (the second)
    /// out of a head's pair.
    sel: Buffer,
    /// The shared expert's gate, `[rows, 1]`.
    sg: Buffer,
}

impl Scratch {
    /// Each buffer's bytes for `rows` rows, in field order.
    fn sizes(h: &Hybrid, c: &ModelConfig, rows: i64) -> [u64; 10] {
        let (hd, qd) = (i64::from(c.head_dim), i64::from(c.n_heads * c.head_dim));
        let f16 = |cols: i64| DType::F16.bytes((rows * cols) as u64);
        [
            f16(h.channels()),
            f16(h.channels()),
            f16(h.v_dim()),
            f16(h.v_dim()),
            f16(h.v_dim()),
            DType::F32.bytes((rows * 2 * i64::from(h.v_heads)) as u64),
            f16(2 * qd),
            f16(qd),
            DType::F16.bytes((2 * hd * 2 * hd) as u64),
            f16(1),
        ]
    }

    pub fn alloc(
        h: &Hybrid,
        c: &ModelConfig,
        rows: i64,
        s: &Stream,
        alloc: &dyn Fn(u64) -> Result<Buffer, LoadError>,
    ) -> Result<Scratch, LoadError> {
        let hd = c.head_dim as usize;
        let mut sel = vec![0u16; 2 * hd * 2 * hd];
        for i in 0..hd {
            sel[i * 2 * hd + i] = 0x3c00; // 1.0: q's element i
            sel[(hd + i) * 2 * hd + hd + i] = 0x3c00; // the gate's
        }
        let [qkv, conv, z, o, gated, ab, qfull, gate, sel_buf, sg] =
            Scratch::sizes(h, c, rows).map(alloc);
        let sc = Scratch {
            qkv: qkv?,
            conv: conv?,
            z: z?,
            o: o?,
            gated: gated?,
            ab: ab?,
            qfull: qfull?,
            gate: gate?,
            sel: sel_buf?,
            sg: sg?,
        };
        s.upload(&sc.sel, 0, &sel).map_err(backend)?;
        Ok(sc)
    }
}

/// Every sequence's recurrent state: [`Hybrid::gdn_layers`] layers of `phys` slots, the first
/// `slots` the sequences' own, the rest spares. Sequence slot `l` lives in physical slot `map[l]`:
/// its own, or after a rewind to its check's first row the spare that holds that row, until a
/// step that is not its check moves it home (that step's last row snapshots there), or a copy onto
/// itself does for a step it sits out. A folding load ([`States::fold`]) has no spares: its checks
/// write no state and every slot stays home.
pub(super) struct States {
    conv: Buffer,
    ssm: Buffer,
    /// The host's side of `conv` and `ssm` where they are link memory ([`state_buffers`]): a
    /// slot's state is copied out after one sync, not one download (a sync on Metal) a layer.
    links: Option<[Link; 2]>,
    /// Qwen 4's n-gram conv state, [`Transformer::ple_slot_bytes`] a slot.
    ple: Option<Buffer>,
    /// One slot's state in link memory, laid out as [`Transformer::state_bytes`] gives it, made at
    /// the first [`Transformer::read_state`] that copies on the device ([`state_device_copy`]):
    /// the slot's layers are copied into it in stream order and read after one wait, not one
    /// download (a wait on Metal) a layer.
    stage: std::cell::RefCell<Option<(Buffer, Link)>>,
    slots: u32,
    phys: u32,
    map: Vec<u32>,
    /// Spares holding nothing.
    free: Vec<u32>,
    /// The begun checks, one a sequence slot at most: several sequences check in one step.
    checks: Vec<Check>,
    /// A guessing load's record of its check steps' layer inputs; None without spares.
    replay: Option<Replay>,
    /// A routed step's i32 physical slots (`[seqs]` at 0) and snapshot slots (`[rows]` at
    /// `max_rows`), and a folding step's row parents (`[rows]` at `2 * max_rows`) and kept rows
    /// (`[seqs]` at `3 * max_rows`), which the Gated DeltaNet layers read in place of the batch's. A
    /// guessing load's capture always reads them, and [`Model::route_table`] writes them before
    /// every replay. A late-folding step's pending rows ([`States::pending`]) follow: each
    /// sequence's count (`[seqs]` at `4 * max_rows`) and their rows (at `5 * max_rows`).
    route: Buffer,
    /// This step's routing ([`Transformer::route_state`]): Some(snapshots taken) when routed.
    step: Option<bool>,
    /// Checks fold (the backend has `larch_gdn_conv_tree` and `larch_gdn_tree`, and no Qwen 4
    /// n-gram conv): a check's rows write no state, and [`Transformer::check_end`] runs its
    /// recorded rows again keeping its kept branch's last. So it takes no spare, and a draft tree
    /// keeps any branch. Else checks snapshot into spares, as chains only.
    fold: bool,
    /// This routed step folds: the route holds each row's parent and each sequence's kept row,
    /// and the layers take the tree ops.
    folding: bool,
    /// The replays [`Transformer::check_end`] queued (`LARCH_GDN_BATCH_REPLAY`), which
    /// [`Transformer::settle`] runs together before anything reads or writes a slot's state or
    /// the record. A cell, so a read of a slot's state behind `&self` settles them too.
    queued: std::cell::RefCell<Vec<Rerun>>,
    /// The folds a folding [`Transformer::check_end_path`] queued (`LARCH_GDN_BATCH_REPLAY`, or
    /// late), which [`Transformer::settle`] runs with them ([`Transformer::fold_batches`]).
    folds: std::cell::RefCell<Vec<Fold>>,
    /// The next step's row snapshots ([`Transformer::snapshot_row`]): (live slot, row of its
    /// chunk, slot), each leaving the state as of that row in that slot too.
    row_snaps: Vec<(u32, u32, u32)>,
    /// Folds run late, as Splash's do ([`Transformer::set_late_folds`]; folding only): a check's
    /// kept branch stays queued past the step, and the next step's Gated DeltaNet layers run it
    /// first for each of its sequences that the step checks again, in the same tree ops
    /// (`larch_gdn_conv_tree_fold`, `larch_gdn_tree_fold`), so its state is read and written once.
    /// Other folds run in a pass before the step, as they do otherwise. The record then holds two
    /// halves of `REPLAY_ROWS` rows, which steps write in turn (`half`), so the rows a fold reads
    /// outlive the next step's own.
    late: bool,
    /// The record's half this step writes (0 or 1; always 0 unless late).
    half: u32,
    /// A late-folding step's pending rows in all ([`Transformer::fold_route`]); None for any other.
    pending: Option<i64>,
    /// The folds [`Transformer::late_route`] gave the step as its pending rows, until its first
    /// Gated DeltaNet layer runs them: a step that fails before then leaves them here, and the next
    /// settle or routed step puts them back first in `folds` ([`States::untake`]), so no kept row
    /// is lost.
    taken: std::cell::RefCell<Vec<Fold>>,
    /// Check steps may feed prompt chunks after their checks ([`Model::mixed_checks`]): a folding load's.
    mixed: bool,
    /// A routed check step's prompt chunks ([`StepBatch::prompt_chunks`]): its sequences and rows before
    /// them, the checks' part, which the layers record and route as a check step's; the chunks after
    /// it take a prompt step's ops. None for any other step.
    split: Option<(usize, i64)>,
}

/// A folding check's kept branch, to run again from the record ([`Transformer::fold_rows`]): its
/// recorded rows from row `from` of the step, as `parents` (one a row, up to the branch's last) links
/// them, on physical slot `at`, keeping the state after row `keep`.
#[derive(Clone, Debug, PartialEq)]
struct Fold {
    at: u32,
    from: u32,
    parents: Vec<i32>,
    keep: u32,
}

/// The rows of `f`'s kept branch in order, from its first row to `keep`, as `parents` links them.
/// `InvalidArg` for a row past `parents` or a parent at or after its row.
fn kept_branch(f: &Fold) -> Result<Vec<i32>, KError> {
    let mut rows = Vec::new();
    let mut t = i32::try_from(f.keep).map_err(|_| KError::InvalidArg)?;
    while t >= 0 {
        let p = *f.parents.get(t as usize).ok_or(KError::InvalidArg)?;
        if p >= t {
            return Err(KError::InvalidArg);
        }
        rows.push(t);
        t = p;
    }
    rows.reverse();
    Ok(rows)
}

/// A begun check: `rows` rows of sequence slot `slot`, from row `row0` of its step. Its first row
/// snapshots into the spare `snap` or, while the sequence lives in a spare, into its own slot
/// (None); `ran` once its step was routed. A draft tree's rows follow `parents` (row t's at t, -1
/// for row 0); a chain's are empty.
struct Check {
    slot: u32,
    rows: u32,
    snap: Option<u32>,
    row0: u32,
    ran: bool,
    parents: Vec<i32>,
}

impl Check {
    /// Row t's parent in the check: its tree's, else t - 1.
    fn parent(&self, t: u32) -> i32 {
        self.parents
            .get(t as usize)
            .copied()
            .unwrap_or(t as i32 - 1)
    }
}

/// A check's kept rows past its first, to run again from the record ([`Transformer::check_end`]):
/// rows `from..from + n` on physical slot `at`, the last row's state snapshotted into `into`.
/// `into` is Some exactly when `at` is the spare the check snapshotted its first row into, which
/// `check_end` frees: no state after the rerun is read from it. Else the sequence lives on in `at`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rerun {
    at: u32,
    into: Option<u32>,
    from: u32,
    n: u32,
}

/// One rerun of record rows `from..from + snaps.len()` ([`Transformer::replay_rows`]): sequences of
/// `lens` rows on physical `slots`, each row's snapshot slot in `snaps` (-1 for none).
#[derive(Debug, PartialEq)]
struct Batch {
    from: u32,
    slots: Vec<i32>,
    lens: Vec<i32>,
    snaps: Vec<i32>,
}

/// `reruns` (one step's, each on its own slots) in few [`Batch`]es: in row order, a rerun joins the
/// batch before it when that batch's last rerun snapshots its kept row elsewhere (`into`), whose
/// sequence then runs on over the rows between them (the other checks' rows and other sequences')
/// into its freed spare alone, as long as that sequence stays within a check's rows
/// ([`Transformer::CHECK_ROWS`]: adjacent checks, the engine's check step), so it costs no more than
/// its check did. One that lives on where it runs ends its batch. Each batch names every slot once,
/// as the Gated DeltaNet ops ask.
// ponytail: a rerun that lives on where it runs (its check ran in a spare and kept rows) ends its
// batch, as the gap after it would cost a spare's whole state each layer; route it into its freed
// spare instead if a Mac profile shows such split batches.
fn batches(mut reruns: Vec<Rerun>) -> Vec<Batch> {
    reruns.sort_unstable_by_key(|r| r.from);
    let mut out: Vec<Batch> = Vec::new();
    let mut open = false;
    for r in reruns {
        let joins = out.last_mut().filter(|b| {
            let end = u64::from(b.from) + b.snaps.len() as u64;
            let last = b.lens.last().map_or(0, |&l| l as u64);
            let run_on = (u64::from(r.from) + last).checked_sub(end);
            open && run_on.is_some_and(|n| n >= last && n <= u64::from(Transformer::CHECK_ROWS))
        });
        let b = match joins {
            Some(b) => {
                let gap = r.from - b.from - b.snaps.len() as u32;
                *b.lens.last_mut().expect("a joined batch has a sequence") += gap as i32;
                b.snaps.extend(std::iter::repeat_n(-1, gap as usize));
                b
            }
            None => {
                out.push(Batch {
                    from: r.from,
                    slots: Vec::new(),
                    lens: Vec::new(),
                    snaps: Vec::new(),
                });
                out.last_mut().expect("just pushed")
            }
        };
        b.slots.push(r.at as i32);
        b.lens.push(r.n as i32);
        b.snaps
            .extend(std::iter::repeat_n(-1, r.n.saturating_sub(1) as usize));
        b.snaps.push(r.into.map_or(-1, |p| p as i32));
        open = r.into.is_some();
    }
    out
}

/// The most rows of a step [`Replay`] records: a check step's checks and one row for every other
/// sequence ([`Transformer::check_begin`] refuses a check past it). 96: [`Transformer::CHECK_SLOTS`]
/// checks of [`Transformer::CHECK_ROWS`] rows and 32 other sequences; each row costs the record a
/// row of conv input and alpha and beta a GDN layer (~16 KB on the 35B hybrid MoE, ~0.5 MB over its
/// 30 GDN layers).
const REPLAY_ROWS: i64 = 96;

/// A guessing load's record of each Gated DeltaNet layer's inputs in its last step of up to
/// `REPLAY_ROWS` rows (the conv input `[rows, channels]` f16, then alpha and beta `[rows, v_heads]`
/// f32), which the layers write in place of the scratch, so recording costs no op; then four i32
/// tables of the record's rows, indexed by them: each replay's physical slots and row counts (at its
/// first row), its snapshot table or, folding, its rows' parents, and its kept row (at its first
/// row). [`Transformer::check_end`] replays a check's kept rows from it. A late-folding load
/// ([`States::late`]) records its steps into two halves of `REPLAY_ROWS` rows in turn, so a step's
/// layers read the rows the last step kept (its folds) from the half the step does not write.
struct Replay {
    buf: Buffer,
    /// Its rows: `REPLAY_ROWS`, or twice that for a late-folding load.
    rows: i64,
}

impl Replay {
    fn layer_bytes(h: &Hybrid, rows: i64) -> u64 {
        let (ch, vh) = (h.channels(), i64::from(h.v_heads));
        let b = DType::F16.bytes((rows * ch) as u64) + 2 * DType::F32.bytes((rows * vh) as u64);
        b.next_multiple_of(256)
    }

    /// Where the i32 tables start, past every layer's inputs.
    fn args_at(h: &Hybrid, rows: i64) -> u64 {
        Self::layer_bytes(h, rows) * u64::from(h.gdn_layers())
    }

    /// The device bytes of a load's record of `rows` rows.
    fn bytes(h: &Hybrid, rows: i64) -> u64 {
        Self::args_at(h, rows) + DType::I32.bytes(4 * rows as u64)
    }

    /// Where Qwen 4's n-gram conv inputs (`[rows, hc d]` f16) start, past the tables.
    fn ple_at(h: &Hybrid, rows: i64) -> u64 {
        Self::bytes(h, rows).next_multiple_of(256)
    }

    /// Layer `layer`'s conv input, alpha and beta at rows `from..from + n` of the record.
    fn rows(&self, h: &Hybrid, layer: u32, from: i64, n: i64) -> Result<[Tensor<'_>; 3], KError> {
        let (ch, vh) = (h.channels(), i64::from(h.v_heads));
        let base = u64::from(layer) * Self::layer_bytes(h, self.rows);
        let alpha = base + DType::F16.bytes((self.rows * ch) as u64);
        let beta = alpha + DType::F32.bytes((self.rows * vh) as u64);
        let row = |at: u64| at + DType::F32.bytes((from * vh) as u64);
        let qkv = base + DType::F16.bytes((from * ch) as u64);
        Ok([
            Tensor::new(&self.buf, qkv, DType::F16, &[n, ch])?,
            Tensor::new(&self.buf, row(alpha), DType::F32, &[n, vh])?,
            Tensor::new(&self.buf, row(beta), DType::F32, &[n, vh])?,
        ])
    }

    /// Byte `i` of the i32 tables.
    fn arg(&self, h: &Hybrid, i: i64) -> u64 {
        Self::args_at(h, self.rows) + DType::I32.bytes(i as u64)
    }
}

/// Rows `from..from + n` of each of `ts`.
fn row_views<'t, const N: usize>(
    ts: [&Tensor<'t>; N],
    from: i64,
    n: i64,
) -> Result<[Tensor<'t>; N], KError> {
    let mut out = [None; N];
    for (o, t) in out.iter_mut().zip(ts) {
        *o = Some(t.rows(from, n)?);
    }
    Ok(out.map(|t| t.expect("every view set")))
}

/// The state buffers of `st` as the Gated DeltaNet ops of `h` take them.
fn gdn_state<'a>(h: &Hybrid, st: &'a States) -> GdnState<'a> {
    GdnState {
        conv: &st.conv,
        ssm: &st.ssm,
        n_slots: st.phys,
        n_layers: h.gdn_layers(),
        kernel: h.kernel,
        k_heads: h.k_heads,
        v_heads: h.v_heads,
        head_dim: h.head_dim,
    }
}

/// `conv` and `ssm` bytes of state buffers: link memory with `LARCH_STATE_LINK=1` where the
/// backend has it (Metal, the CPU devices), which [`Transformer::read_state`] and
/// [`Transformer::copy_slot`] read in place after one sync; device memory otherwise.
fn state_buffers(
    dev: &Device,
    conv: u64,
    ssm: u64,
) -> Result<([Buffer; 2], Option<[Link; 2]>), KError> {
    if state_link() {
        match Buffer::alloc_link(dev, conv.max(1)) {
            Ok((c, cl)) => {
                let (s, sl) = Buffer::alloc_link(dev, ssm.max(1))?;
                return Ok(([c, s], Some([cl, sl])));
            }
            Err(KError::Unsupported) => {}
            Err(e) => return Err(e),
        }
    }
    Ok((
        [
            Buffer::alloc(dev, conv.max(1))?,
            Buffer::alloc(dev, ssm.max(1))?,
        ],
        None,
    ))
}

/// `LARCH_STATE_LINK=1`: the recurrent state lives in link memory ([`state_buffers`]), so a state
/// save (a prompt's checkpoint, a parked turn's spill) waits on the device once, not once a layer
/// (61 waits a slot on the 35B).
// ponytail: off until a Mac A/B shows the prompt steps' saves faster with the check steps' GDN time
// unchanged; then on where the backend has link memory.
fn state_link() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_STATE_LINK").is_ok_and(|v| v == "1"))
}

/// LARCH_STATE_DEVICE_COPY=0: a state slot's copy into another ([`Transformer::copy_slot`]) goes
/// through the host, a download and an upload a layer, and a read of one
/// ([`Transformer::read_state`]) downloads each layer, as before. By default the copy runs on the
/// device (`larch_buffer_copy`) with no wait, and the read copies every layer into one link buffer
/// on the device and waits once. A backend without the copy falls back to the old way.
fn state_device_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_STATE_DEVICE_COPY").map_or(true, |v| v != "0"))
}

/// LARCH_REPLAY_STATE_ONLY=0: a check's replay on Metal runs `fused_gdn` whole, its gated norm written to a
/// scratch nobody reads, as before, for A/B timing; by default it runs the entry's conv and delta rule only, one
/// dispatch fewer a Gated DeltaNet layer a replay (30 on the 35B), the same state bytes.
fn replay_state_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_REPLAY_STATE_ONLY").map_or(true, |v| v != "0"))
}

impl States {
    /// Puts [`States::taken`] back first in `folds`: the step they were taken for failed before its
    /// layers ran them.
    fn untake(&self) {
        let taken = self.taken.take();
        if !taken.is_empty() {
            let mut folds = self.folds.borrow_mut();
            let later = std::mem::replace(&mut *folds, taken);
            folds.extend(later);
        }
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    /// The spares no check, snapshot or rewound sequence holds: a check of a sequence in its own
    /// slot takes one.
    pub fn spares_free(&self) -> u32 {
        self.free.len() as u32
    }

    /// Checks fold ([`States::fold`]): they take no spare, and may be draft trees.
    pub fn folds(&self) -> bool {
        self.fold
    }

    /// Drops any check on `slot` and moves the slot home, freeing its spares: before the slot is
    /// overwritten.
    fn release(&mut self, slot: u32) {
        if let Some(i) = self.checks.iter().position(|c| c.slot == slot) {
            self.free.extend(self.checks.swap_remove(i).snap);
        }
        let p = std::mem::replace(&mut self.map[slot as usize], slot);
        if p != slot {
            self.free.push(p);
        }
    }
}

impl Transformer {
    /// The most spare state slots beside the sequences' own ([`Model::begin_check`]): a check of a
    /// sequence in its own slot snapshots its first row into one, and the sequence lives there
    /// after a rewind until a step moves it home. Only a load that will guess has them
    /// ([`Model::alloc_checks`]).
    /// Eight, so every chat of an 8-chat load may check in one step (the engine's most draft seats);
    /// the load allocates one for each of its guessing chats only.
    pub const CHECK_SLOTS: u32 = 8;

    /// The most rows a check may have (its last token and 7 guesses): a rewind replays its kept
    /// rows past the first from the step's record.
    pub const CHECK_ROWS: u32 = 8;

    /// The most rows a folding check may have ([`Model::tree_checks`]): the engine's most (its last
    /// token and 15 guesses). Its rows write no state and take no spare; its end reruns the kept
    /// branch from the step's record, which holds every check's rows of a step.
    pub const FOLD_ROWS: u32 = 16;

    /// The device bytes [`Model::alloc_checks`] adds to a load of `g` for `spares` spares (at most
    /// [`Transformer::CHECK_SLOTS`]) and its check steps' record; 0 for any other arch or no spare.
    /// Where the load's checks `fold` ([`crate::checks_fold`]) it takes no spare, only the record
    /// (8 spares are ~563 MB on the 35B hybrid MoE; on Qwen 4 (m18) a spare is ~64.5 MB).
    pub fn check_bytes(
        g: &Gguf,
        c: &ModelConfig,
        spares: u32,
        fold: bool,
    ) -> Result<u64, LoadError> {
        let Some(h) = Hybrid::from_gguf(g, c)? else {
            return Ok(0);
        };
        let spares = spares.min(Transformer::CHECK_SLOTS);
        if spares == 0 {
            return Ok(0);
        }
        if fold {
            // The record alone, as `alloc_slots` makes it: two halves where folds run late (unless
            // `LARCH_LATE_FOLD=0`; where the backend has the fold ops: counted either way), and
            // Qwen 4's n-gram conv inputs past the layers'.
            let rows = if super::late_folds() {
                2 * REPLAY_ROWS
            } else {
                REPLAY_ROWS
            };
            return Ok(match qwen4::Qwen4::check_bytes(g, c, 0, rows as u64)? {
                0 => Replay::bytes(&h, rows),
                inputs => Replay::ple_at(&h, rows).saturating_add(inputs),
            });
        }
        let (conv, ssm) = h.slot_bytes();
        // Qwen 4's n-gram conv: its spares' history, and its inputs in the record past the layers'.
        let ple = qwen4::Qwen4::check_bytes(g, c, spares, REPLAY_ROWS as u64)?;
        let record = match ple {
            0 => Replay::bytes(&h, REPLAY_ROWS),
            _ => Replay::ple_at(&h, REPLAY_ROWS),
        };
        Ok((conv + ssm)
            .saturating_mul(u64::from(h.gdn_layers()))
            .saturating_mul(u64::from(spares))
            .saturating_add(record)
            .saturating_add(ple))
    }

    /// The device bytes a load of `g` for `rows` rows takes for its hybrid layers, beyond the
    /// weights and what every model of `c`'s shape takes (the engine counts one f16 copy of a
    /// `[max(qd, d), d]` matrix for the dequant path): their scratch, `slots` sequences' state
    /// with its routing ([`Transformer::alloc_state`]), the f16 side copies of
    /// float alpha and beta and of the shared-expert gates, and the larger dequant copy that the
    /// gated Q or the conv input needs. 0 for any other arch.
    pub fn hybrid_bytes(
        g: &Gguf,
        c: &ModelConfig,
        rows: u32,
        slots: u32,
    ) -> Result<u64, LoadError> {
        let Some(h) = Hybrid::from_gguf(g, c)? else {
            return Ok(0);
        };
        let (conv, ssm) = h.slot_bytes();
        let state = (conv + ssm)
            .saturating_mul(u64::from(h.gdn_layers()))
            .saturating_mul(u64::from(slots));
        let route = DType::I32.bytes(6 * u64::from(rows));
        let scratch: u64 = Scratch::sizes(&h, c, i64::from(rows)).iter().sum();
        // As the loader's `proj` and `side` take them.
        // Float (and Qwen 4's bf16) matrices, which the loader copies to f16.
        let float = |t: &&gguf::TensorInfo| {
            t.ggml_type == gguf::BF16
                || gguf::dtype(t.ggml_type).is_ok_and(|t| matches!(t, DType::F32 | DType::F16))
        };
        let q4 = c.arch == Arch::Qwen4;
        let globals = ["output_hc_down.weight", "output_hc_up.weight"].map(|n| g.tensor(n));
        let mut side = 0u64;
        for t in globals.into_iter().flatten().filter(|_| q4).filter(float) {
            side = side.saturating_add(2 * t.dims.iter().product::<u64>());
        }
        for i in 0..c.n_layers {
            let t = |s: &str| g.tensor(&format!("blk.{i}.{s}"));
            let gdn = h.recurrent[i as usize].then(|| {
                [
                    t("ssm_alpha.weight"),
                    t("ssm_beta.weight"),
                    t("ssm_beta_alpha.weight"),
                ]
            });
            let idx = (q4 && !h.recurrent[i as usize])
                .then(|| [t("indexer.q_proj.weight"), t("indexer.k_proj.weight")]);
            let gdn = gdn.into_iter().flatten().chain(idx.into_iter().flatten());
            let shared = t("ffn_gate_inp_shexp.weight").filter(|_| h.shared_ffn > 0);
            for t in gdn.flatten().chain(shared).filter(float) {
                let n = t.dims.iter().fold(1u64, |a, &d| a.saturating_mul(d));
                side = side.saturating_add(n.saturating_mul(2));
            }
        }
        let (d, qd) = (
            u64::from(c.d_model),
            u64::from(c.n_heads) * u64::from(c.head_dim),
        );
        let widest = (2 * qd)
            .max(h.channels() as u64)
            .max(qwen4::Qwen4::widest(g, c)?);
        let dq = 2 * d * widest.saturating_sub(qd.max(d));
        let q4 = qwen4::Qwen4::bytes(g, c, rows, slots)?;
        Ok(state.saturating_add(scratch + side + dq + route + q4))
    }

    fn hybrid(&self) -> Result<(&Hybrid, &Scratch), KError> {
        match (&self.hybrid, &self.hy) {
            (Some(h), Some(sc)) => Ok((h, sc)),
            _ => Err(KError::InvalidArg),
        }
    }

    /// State for `slots` sequences, zeroed, with no check spares ([`Model::alloc_checks`]); replaces
    /// any earlier state. `DoesNotFit` past the device.
    pub fn alloc_state(&mut self, s: &Stream, slots: u32) -> Result<(), LoadError> {
        self.alloc_slots(s, slots, 0, 0)
    }

    /// [`Model::alloc_checks`]: the state again, zeroed, with its checks' record and `spares`
    /// spares, at most [`Transformer::CHECK_SLOTS`] (none for 0 spares). Where checks fold
    /// ([`States::fold`]: the backend has the tree ops and [`Transformer::set_check_fold`] left
    /// folding on) it takes no spare, as [`Transformer::check_bytes`] prices it.
    pub(super) fn alloc_check_slots(&mut self, s: &Stream, spares: u32) -> Result<(), LoadError> {
        let Some(slots) = self.states.as_ref().map(States::slots) else {
            return Ok(());
        };
        let spares = spares.min(Transformer::CHECK_SLOTS);
        let fold = spares > 0 && self.fold_checks && self.probe_fold(s).is_ok();
        let late = fold && self.late_folds && self.probe_late(s).is_ok();
        let record = match (spares > 0, late) {
            (false, _) => 0,
            (true, false) => REPLAY_ROWS,
            (true, true) => 2 * REPLAY_ROWS,
        };
        self.alloc_slots(s, slots, if fold { 0 } else { spares }, record)?;
        if let Some(st) = &mut self.states {
            // ponytail: Qwen 4's checks fold in steps of their own, as no test runs its n-gram conv in
            // a check step with prompt chunks. Give it a case in
            // a_mixed_step_matches_its_checks_then_its_prompt where LARCH_GUESS_IN_PROMPT must run on it.
            (st.fold, st.late, st.mixed) = (fold, late, fold && st.ple.is_none());
        }
        Ok(())
    }

    /// Whether [`Model::alloc_checks`] folds a hybrid's checks where it can (on unless
    /// `LARCH_CHECK_FOLD=0`); off, they snapshot into spares as on a backend without the tree ops.
    /// From the next `alloc_checks`.
    pub fn set_check_fold(&mut self, on: bool) {
        self.fold_checks = on;
    }

    /// Whether a check's [`Model::end_check`] queues its replay (unfolded) or fold (folding), for one
    /// pass over all the step's at the next [`Transformer::settle`] (`LARCH_GDN_BATCH_REPLAY=1`), else
    /// runs it at once. From the next `end_check`; work already queued still runs at the next settle.
    pub fn set_batch_replays(&mut self, on: bool) {
        self.batch_replays = on;
    }

    /// Whether [`Model::alloc_checks`] runs a folding load's folds late, in the next step's Gated
    /// DeltaNet layers where it checks the same sequence ([`States::late`]; unless `LARCH_LATE_FOLD=0`), where
    /// the backend has the fold ops. From the next `alloc_checks`.
    pub fn set_late_folds(&mut self, on: bool) {
        self.late_folds = on;
    }

    /// [`Model::mixed_checks`]: a folding load's check steps may feed prompt chunks after their
    /// checks; the engine plans them only with `LARCH_GUESS_IN_PROMPT=1`.
    pub(super) fn mixed_check_steps(&self) -> bool {
        self.states.as_ref().is_some_and(|st| st.mixed)
    }

    /// The tree ops on no rows, which write nothing: `Unsupported` from a backend without them.
    fn probe_fold(&self, s: &Stream) -> Result<(), KError> {
        let gdn = self.layers.iter().find_map(|l| match &l.mixer {
            Mixer::Gdn(g) => Some(g),
            Mixer::Attn(_) => None,
        });
        let (Some(st), Some(l)) = (&self.states, gdn) else {
            return Err(KError::Unsupported);
        };
        let (hy, sc) = self.hybrid()?;
        let (ch, vh) = (hy.channels(), i64::from(hy.v_heads));
        let none = Tensor::new(&st.route, 0, DType::I32, &[0])?;
        let x = Tensor::new(&sc.qkv, 0, DType::F16, &[0, ch])?;
        let conv = Tensor::new(&sc.conv, 0, DType::F16, &[0, ch])?;
        let ab = Tensor::new(&sc.ab, 0, DType::F32, &[0, vh])?;
        let o = Tensor::new(&sc.o, 0, DType::F16, &[0, hy.v_dim()])?;
        let (gs, eps) = (gdn_state(hy, st), self.cfg.rms_eps);
        let (dt, a, cw) = (self.t(l.dt)?, self.t(l.a)?, self.t(l.conv)?);
        let layer = l.layer;
        ops::gdn_conv_tree(s, &x, &cw, &gs, layer, &none, &none, &none, None, &conv)?;
        ops::gdn_tree(
            s, &conv, &ab, &ab, &dt, &a, eps, &gs, layer, &none, &none, &none, None, &o,
        )
    }

    /// The fold ops on no rows, which write nothing: `Unsupported` from a backend without them.
    fn probe_late(&self, s: &Stream) -> Result<(), KError> {
        let gdn = self.layers.iter().find_map(|l| match &l.mixer {
            Mixer::Gdn(g) => Some(g),
            Mixer::Attn(_) => None,
        });
        let (Some(st), Some(l)) = (&self.states, gdn) else {
            return Err(KError::Unsupported);
        };
        let (hy, sc) = self.hybrid()?;
        let (ch, vh) = (hy.channels(), i64::from(hy.v_heads));
        let none = Tensor::new(&st.route, 0, DType::I32, &[0])?;
        let x = Tensor::new(&sc.qkv, 0, DType::F16, &[0, ch])?;
        let conv = Tensor::new(&sc.conv, 0, DType::F16, &[0, ch])?;
        let ab = Tensor::new(&sc.ab, 0, DType::F32, &[0, vh])?;
        let o = Tensor::new(&sc.o, 0, DType::F16, &[0, hy.v_dim()])?;
        let (gs, eps) = (gdn_state(hy, st), self.cfg.rms_eps);
        let (dt, a, cw) = (self.t(l.dt)?, self.t(l.a)?, self.t(l.conv)?);
        let (layer, n) = (l.layer, &none);
        ops::gdn_conv_tree_fold(
            s, &x, &cw, &gs, layer, n, n, n, None, &x, n, n, &conv, &conv,
        )?;
        ops::gdn_tree_fold(
            s, &conv, &ab, &ab, &dt, &a, eps, &gs, layer, n, n, n, None, &conv, &ab, &ab, n, n, &o,
        )
    }

    /// The state for `slots` sequences and `spares` spares, zeroed, with a record of `record` rows
    /// (none for 0).
    fn alloc_slots(
        &mut self,
        s: &Stream,
        slots: u32,
        spares: u32,
        record: i64,
    ) -> Result<(), LoadError> {
        let Some(h) = &self.hybrid else {
            return Err(LoadError::UnsupportedArch);
        };
        self.states = None;
        let (conv, ssm) = h.slot_bytes();
        let phys = slots.saturating_add(spares);
        let n = u64::from(h.gdn_layers()) * u64::from(phys);
        let dev = s.device();
        let alloc = |b: u64| Buffer::alloc(dev, b.max(1)).map_err(|e| fit_err(dev, b, e));
        // Qwen 4's record holds its n-gram conv inputs past the layers'.
        let record_bytes = match self.ple_wide() {
            Some(wide) => Replay::ple_at(h, record) + DType::F16.bytes((record * wide) as u64),
            None => Replay::bytes(h, record),
        };
        let replay = match record {
            0 => None,
            rows => Some(Replay {
                buf: alloc(record_bytes)?,
                rows,
            }),
        };
        let ple = match self.ple_slot_bytes() {
            0 => None,
            c => Some(alloc(c * u64::from(phys))?),
        };
        let ([conv_buf, ssm_buf], links) =
            state_buffers(dev, conv * n, ssm * n).map_err(|e| fit_err(dev, (conv + ssm) * n, e))?;
        let st = States {
            conv: conv_buf,
            ssm: ssm_buf,
            links,
            ple,
            stage: Default::default(),
            slots,
            phys,
            map: (0..slots).collect(),
            free: (slots..phys).collect(),
            checks: Vec::new(),
            replay,
            route: alloc(DType::I32.bytes(6 * self.max_rows as u64))?,
            step: None,
            fold: false,
            folding: false,
            queued: Default::default(),
            folds: Default::default(),
            row_snaps: Vec::new(),
            late: false,
            half: 0,
            pending: None,
            taken: Default::default(),
            mixed: false,
            split: None,
        };
        self.states = Some(st);
        for slot in 0..slots {
            self.zero_slot(s, slot).map_err(backend)?;
        }
        Ok(())
    }

    /// [`Model::grow_state`]: the most sequence slots up to `want` whose new buffers fit `room`; the
    /// slots it now holds, every slot's state, snapshot and spare kept. Where `room` holds the whole
    /// new state, it is made beside the old, which stays until the new is filled. Else, unless
    /// [`Transformer::set_grow_via_host`] turned it off, the old state waits whole on the host
    /// while its buffers go back first, so `room` pays only for the slots the grow adds: on the
    /// 24 GB M5 the KV pool left Qwen 4 (m18) about a slot's room short of a 6th beside its 5, so
    /// a grow to 8 never came and 8 chats decoded 5 a step (13 Dec). `InvalidArg` while a check is
    /// begun. A grow through the host that finds no memory for the new state puts the old one back
    /// in new buffers ([`Grown::Moved`]); one that cannot even do that has lost every slot's state,
    /// holds none and fails.
    pub(super) fn grow_slots(&mut self, s: &Stream, want: u32, room: u64) -> Result<Grown, KError> {
        self.settle(s)?;
        let pc = self.ple_slot_bytes();
        let via = self.grow_via_host;
        let (Some(h), Some(st)) = (&self.hybrid, &mut self.states) else {
            return Err(KError::InvalidArg);
        };
        if !st.checks.is_empty() {
            return Err(KError::InvalidArg);
        }
        let (conv, ssm) = h.slot_bytes();
        let layers = u64::from(h.gdn_layers());
        let spares = st.phys - st.slots;
        let fit = room / ((conv + ssm) * layers + pc).max(1);
        let beside = u64::from(want).min(fit.saturating_sub(u64::from(spares)));
        let moved = match via {
            true => u64::from(want).min(u64::from(st.slots) + fit),
            false => beside,
        };
        let slots = beside.max(moved) as u32;
        if slots <= st.slots {
            return Ok(Grown::Kept(st.slots));
        }
        let (old, grow) = (st.slots, slots - st.slots);
        let (was, phys) = (st.phys, st.phys + grow);
        let dev = s.device();
        // Each part's buffer, its bytes a slot and its blocks of slots: conv and ssm one a layer,
        // Qwen 4's n-gram conv one.
        let shape = [(conv, layers), (ssm, layers), (pc, 1)];
        // Through the host: the old parts whole, then 1-byte stand-ins take their buffers' places,
        // made first so no part goes back while another stays.
        let held = match u64::from(slots) > beside {
            true => {
                let mut held: [Vec<u8>; 3] = Default::default();
                for (keep, b) in
                    held.iter_mut()
                        .zip([Some(&st.conv), Some(&st.ssm), st.ple.as_ref()])
                {
                    if let Some(b) = b {
                        *keep = vec![0u8; b.bytes() as usize];
                        s.download(b, 0, keep)?;
                    }
                }
                let stand = (|| {
                    let one = || Buffer::alloc(dev, 1);
                    Ok::<_, KError>([one()?, one()?, one()?])
                })();
                let [c, m, p] = match stand {
                    Ok(stand) => stand,
                    Err(KError::Oom) => return Ok(Grown::Kept(old)),
                    Err(e) => return Err(e),
                };
                st.links = None;
                (st.conv, st.ssm) = (c, m);
                if st.ple.is_some() {
                    st.ple = Some(p);
                }
                Some(held)
            }
            false => None,
        };
        // The new state with the old one's slots in place: the sequences' own where they were, the
        // spares moved up past the new slots.
        let made = (|| {
            let (new, new_links) = state_buffers(
                dev,
                conv * layers * u64::from(phys),
                ssm * layers * u64::from(phys),
            )?;
            let new_ple = match &st.ple {
                Some(_) => Some(Buffer::alloc(dev, (pc * u64::from(phys)).max(1))?),
                None => None,
            };
            let mut host = match &held {
                Some(_) => Vec::new(),
                None => vec![0u8; (conv.max(ssm).max(pc) * u64::from(was)) as usize],
            };
            let from = [Some(&st.conv), Some(&st.ssm), st.ple.as_ref()];
            let to = [Some(&new[0]), Some(&new[1]), new_ple.as_ref()];
            for (i, ((from, to), (n, layers))) in from.into_iter().zip(to).zip(shape).enumerate() {
                let (Some(from), Some(to)) = (from, to) else {
                    continue;
                };
                let size = (n * u64::from(was)) as usize;
                for layer in 0..layers {
                    let at = layer as usize * size;
                    let src = match &held {
                        Some(held) => &held[i][at..at + size],
                        None => {
                            s.download(from, at as u64, &mut host[..size])?;
                            &host[..size]
                        }
                    };
                    let (own, spare) = src.split_at((n * u64::from(old)) as usize);
                    let base = layer * u64::from(phys);
                    s.upload(to, base * n, own)?;
                    if !spare.is_empty() {
                        s.upload(to, (base + u64::from(slots)) * n, spare)?;
                    }
                }
            }
            Ok::<_, KError>((new, new_links, new_ple))
        })();
        let ([conv_buf, ssm_buf], new_links, new_ple) = match (made, held) {
            (Ok(made), _) => made,
            (Err(KError::Oom), None) => return Ok(Grown::Kept(old)),
            (Err(e), None) => return Err(e),
            // The old state goes back as it was; if even that finds no memory, the slots' state
            // is gone and the model holds none, so no step reads the stand-ins.
            (Err(e), Some(held)) => {
                let back = (|| {
                    let (bufs, links) =
                        state_buffers(dev, held[0].len() as u64, held[1].len() as u64)?;
                    let ple = match &st.ple {
                        Some(_) => Some(Buffer::alloc(dev, (held[2].len() as u64).max(1))?),
                        None => None,
                    };
                    for (b, bytes) in [Some(&bufs[0]), Some(&bufs[1]), ple.as_ref()]
                        .into_iter()
                        .zip(&held)
                    {
                        if let Some(b) = b {
                            s.upload(b, 0, bytes)?;
                        }
                    }
                    Ok::<_, KError>((bufs, links, ple))
                })();
                match back {
                    Ok(([c, m], links, ple)) => {
                        (st.conv, st.ssm, st.links, st.ple) = (c, m, links, ple);
                        return match e {
                            KError::Oom => Ok(Grown::Moved(old)),
                            e => Err(e),
                        };
                    }
                    Err(lost) => {
                        self.states = None;
                        return Err(lost);
                    }
                }
            }
        };
        st.ple = new_ple;
        st.links = new_links;
        let moved = |p: u32| if p < old { p } else { p + grow };
        (st.conv, st.ssm, st.slots, st.phys) = (conv_buf, ssm_buf, slots, phys);
        st.map = (st.map.iter().map(|&p| moved(p)))
            .chain(old..slots)
            .collect();
        st.free = st.free.iter().map(|&p| moved(p)).collect();
        for slot in old..slots {
            self.zero_slot(s, slot)?;
        }
        Ok(Grown::Moved(slots))
    }

    /// Whether [`Model::grow_state`] may move the old state through the host when the new one does
    /// not fit beside it (on unless `LARCH_GROW_VIA_HOST=0`, which grows only beside, as before).
    pub fn set_grow_via_host(&mut self, on: bool) {
        self.grow_via_host = on;
    }

    /// Zeroes `slot` in every layer: the state before position 0.
    pub(super) fn zero_slot(&mut self, s: &Stream, slot: u32) -> Result<(), KError> {
        self.settle(s)?;
        let pc = self.ple_slot_bytes();
        let (Some(h), Some(st)) = (&self.hybrid, &mut self.states) else {
            return Err(KError::InvalidArg);
        };
        if slot >= st.slots {
            return Err(KError::InvalidArg);
        }
        st.release(slot);
        let (conv, ssm) = h.slot_bytes();
        let zeros = vec![0u8; conv.max(ssm).max(pc) as usize];
        for layer in 0..u64::from(h.gdn_layers()) {
            let at = layer * u64::from(st.phys) + u64::from(slot);
            s.upload(&st.conv, at * conv, &zeros[..conv as usize])?;
            s.upload(&st.ssm, at * ssm, &zeros[..ssm as usize])?;
        }
        if let Some(c) = &st.ple {
            s.upload(c, u64::from(slot) * pc, &zeros[..pc as usize])?;
        }
        Ok(())
    }

    /// Copies `from` into `to` in every layer, after the queued work: `to` then runs on from where
    /// `from` stands. The state an engine keeps for a sequence's next turn; onto itself, it moves
    /// a slot that lives in a spare home and frees the spare. On the device in stream order, no
    /// wait ([`state_device_copy`]); else through the host. A slot onto itself that already lives
    /// home moves nothing and runs no queued work: the engine sends every slot that sits a step
    /// out home before the step, and settling there ran a late-folding load's folds before every
    /// such step instead of in its next check step ([`Transformer::late_route`]).
    pub fn copy_slot(&mut self, s: &Stream, from: u32, to: u32) -> Result<(), KError> {
        let home = |st: &States| from < st.slots && st.map[from as usize] == from;
        if from == to && self.states.as_ref().is_some_and(home) {
            return Ok(());
        }
        self.settle(s)?;
        let pc = self.ple_slot_bytes();
        let (Some(h), Some(st)) = (&self.hybrid, &mut self.states) else {
            return Err(KError::InvalidArg);
        };
        if from >= st.slots || to >= st.slots {
            return Err(KError::InvalidArg);
        }
        let src = st.map[from as usize];
        if src == to {
            return Ok(());
        }
        st.release(to);
        let (conv, ssm) = h.slot_bytes();
        if state_device_copy() {
            let mut copies = Vec::with_capacity(2 * h.gdn_layers() as usize + 1);
            for layer in 0..u64::from(h.gdn_layers()) {
                let at = |slot: u32| layer * u64::from(st.phys) + u64::from(slot);
                copies.push((&st.conv, at(src) * conv, at(to) * conv, conv));
                copies.push((&st.ssm, at(src) * ssm, at(to) * ssm, ssm));
            }
            if let Some(c) = &st.ple {
                copies.push((c, u64::from(src) * pc, u64::from(to) * pc, pc));
            }
            match copies
                .iter()
                .try_for_each(|&(b, from, to, n)| s.copy(b, from, b, to, n))
            {
                // The backend has no copy: nothing was copied yet, so the host way below does all.
                Err(KError::Unsupported) => {}
                r => return r,
            }
        }
        let mut host = vec![0u8; conv.max(ssm).max(pc) as usize];
        // Link memory: `src` as the queued work leaves it, read in place; the uploads below write
        // only `to`.
        if st.links.is_some() {
            s.sync()?;
        }
        for layer in 0..u64::from(h.gdn_layers()) {
            let at = |slot: u32| layer * u64::from(st.phys) + u64::from(slot);
            for (i, (buf, n)) in [(&st.conv, conv), (&st.ssm, ssm)].into_iter().enumerate() {
                let host = &mut host[..n as usize];
                match &st.links {
                    Some(links) => links[i].read(at(src) * n, host)?,
                    None => s.download(buf, at(src) * n, host)?,
                }
                s.upload(buf, at(to) * n, host)?;
            }
        }
        if let Some(c) = &st.ple {
            let host = &mut host[..pc as usize];
            s.download(c, u64::from(src) * pc, host)?;
            s.upload(c, u64::from(to) * pc, host)?;
        }
        Ok(())
    }

    /// The bytes of `slot`'s state, after the queued work: each Gated DeltaNet layer's conv state
    /// then its recurrent state. For comparing two runs' states exactly.
    pub fn state_bytes(&self, s: &Stream, slot: u32) -> Result<Vec<u8>, KError> {
        let mut out = vec![0u8; self.state_size()];
        self.read_state(s, slot, &mut out)?;
        Ok(out)
    }

    /// One state slot's bytes ([`Self::state_bytes`]); 0 without recurrent layers.
    pub fn state_size(&self) -> usize {
        self.hybrid.as_ref().map_or(0, |h| {
            let (conv, ssm) = h.slot_bytes();
            ((conv + ssm) * u64::from(h.gdn_layers()) + self.ple_slot_bytes()) as usize
        })
    }

    /// [`Self::state_bytes`] into `out`, which must be [`Self::state_size`] bytes, else `InvalidArg`.
    pub fn read_state(&self, s: &Stream, slot: u32, out: &mut [u8]) -> Result<(), KError> {
        self.settle(s)?;
        let (Some(h), Some(st)) = (&self.hybrid, &self.states) else {
            return Err(KError::InvalidArg);
        };
        let p = u64::from(*st.map.get(slot as usize).ok_or(KError::InvalidArg)?);
        let (conv, ssm) = h.slot_bytes();
        if out.len() != self.state_size() {
            return Err(KError::InvalidArg);
        }
        let pc = self.ple_slot_bytes() as usize;
        if st.links.is_none() && state_device_copy() && self.read_staged(s, p, out)? {
            return Ok(());
        }
        let (out, tail) = out.split_at_mut(out.len() - pc);
        if let Some(c) = &st.ple {
            s.download(c, p * pc as u64, tail)?;
        }
        // Link memory: one wait for the queued work, then every layer read in place.
        if st.links.is_some() {
            s.sync()?;
        }
        for (layer, o) in out.chunks_exact_mut((conv + ssm) as usize).enumerate() {
            let at = layer as u64 * u64::from(st.phys) + p;
            let (c, r) = o.split_at_mut(conv as usize);
            match &st.links {
                Some([cl, sl]) => {
                    cl.read(at * conv, c)?;
                    sl.read(at * ssm, r)?;
                }
                None => {
                    s.download(&st.conv, at * conv, c)?;
                    s.download(&st.ssm, at * ssm, r)?;
                }
            }
        }
        Ok(())
    }

    /// [`Self::read_state`] of physical slot `p` through [`States::stage`]: every layer copied
    /// into it on the device, then one wait. False, reading nothing, where the backend has no copy
    /// or no link memory; the caller reads it the old way.
    fn read_staged(&self, s: &Stream, p: u64, out: &mut [u8]) -> Result<bool, KError> {
        let Some(st) = &self.states else {
            return Err(KError::InvalidArg);
        };
        let mut stage = st.stage.borrow_mut();
        if stage.is_none() {
            match Buffer::alloc_link(s.device(), out.len() as u64) {
                Ok(made) => *stage = Some(made),
                Err(KError::Unsupported) => return Ok(false),
                Err(e) => return Err(e),
            }
        }
        let (buf, link) = stage.as_ref().expect("made above");
        match self.copy_out(s, p, buf, out.len() as u64) {
            Err(KError::Unsupported) => return Ok(false),
            r => r?,
        }
        s.sync()?;
        link.read(0, out)?;
        Ok(true)
    }

    /// Physical slot `p`'s state copied into `buf` from byte 0 on the device, in stream order, as
    /// [`Self::read_state`] lays it out: each GDN layer's conv then ssm bytes, then the
    /// per-layer-embedding state, `n` bytes in all ([`Self::state_size`]).
    fn copy_out(&self, s: &Stream, p: u64, buf: &Buffer, n: u64) -> Result<(), KError> {
        let (Some(h), Some(st)) = (&self.hybrid, &self.states) else {
            return Err(KError::InvalidArg);
        };
        let (conv, ssm) = h.slot_bytes();
        let pc = self.ple_slot_bytes();
        let mut copies = Vec::with_capacity(2 * h.gdn_layers() as usize + 1);
        for layer in 0..u64::from(h.gdn_layers()) {
            let at = layer * u64::from(st.phys) + p;
            let o = layer * (conv + ssm);
            copies.push((&st.conv, at * conv, o, conv));
            copies.push((&st.ssm, at * ssm, o + conv, ssm));
        }
        if let Some(c) = &st.ple {
            copies.push((c, p * pc, n - pc, pc));
        }
        (copies.iter()).try_for_each(|&(b, from, to, n)| s.copy(b, from, buf, to, n))
    }

    /// [`Model::queue_state`]: [`Self::read_state`]'s device copies of `slot` into `into`, without
    /// its wait or its read. `Unsupported` where the read copies nothing on the device
    /// (LARCH_STATE_DEVICE_COPY=0, states in link memory with LARCH_STATE_LINK=1, a backend
    /// without the copy); `InvalidArg` for no recurrent state, a slot out of range or `into` short
    /// of [`Self::state_size`] bytes.
    pub fn queue_state(&self, s: &Stream, slot: u32, into: &Buffer) -> Result<(), KError> {
        self.settle(s)?;
        let (Some(_), Some(st)) = (&self.hybrid, &self.states) else {
            return Err(KError::InvalidArg);
        };
        let p = u64::from(*st.map.get(slot as usize).ok_or(KError::InvalidArg)?);
        let n = self.state_size() as u64;
        if into.bytes() < n {
            return Err(KError::InvalidArg);
        }
        if st.links.is_some() || !state_device_copy() {
            return Err(KError::Unsupported);
        }
        self.copy_out(s, p, into, n)
    }

    /// Writes [`Self::state_bytes`]' bytes into `slot`, after the queued work: a reload carries a
    /// parked sequence's state across. `InvalidArg` for a slot out of range or bytes of another size.
    pub fn set_state_bytes(&mut self, s: &Stream, slot: u32, bytes: &[u8]) -> Result<(), KError> {
        self.settle(s)?;
        let pc = self.ple_slot_bytes();
        let (Some(h), Some(st)) = (&self.hybrid, &mut self.states) else {
            return Err(KError::InvalidArg);
        };
        let (conv, ssm) = h.slot_bytes();
        let layer_bytes = (conv + ssm) as usize;
        if slot >= st.slots || bytes.len() != layer_bytes * h.gdn_layers() as usize + pc as usize {
            return Err(KError::InvalidArg);
        }
        st.release(slot);
        let (bytes, tail) = bytes.split_at(bytes.len() - pc as usize);
        if let Some(c) = &st.ple {
            s.upload(c, u64::from(slot) * pc, tail)?;
        }
        for (layer, b) in bytes.chunks_exact(layer_bytes).enumerate() {
            let at = layer as u64 * u64::from(st.phys) + u64::from(slot);
            let (c, r) = b.split_at(conv as usize);
            s.upload(&st.conv, at * conv, c)?;
            s.upload(&st.ssm, at * ssm, r)?;
        }
        Ok(())
    }

    /// [`Model::begin_check`]: a check of more than one row snapshots its first row, into a spare it
    /// takes while its sequence lives in its own slot, else into that slot, beside the other
    /// sequences' checks of the step. `Unsupported` past [`Transformer::CHECK_ROWS`] rows
    /// ([`Transformer::FOLD_ROWS`] on a folding load), without
    /// a free spare or a record ([`Model::alloc_checks`]), or past the rows a step records (the
    /// checks' and one for every other sequence slot); `InvalidArg` for a slot out of range, no
    /// rows or a check on the slot not ended.
    pub(super) fn check_begin(&mut self, slot: u32, rows: u32) -> Result<(), KError> {
        self.tree_check_begin(slot, rows, Vec::new())
    }

    /// [`Model::begin_tree_check`]: [`Transformer::check_begin`] of a draft tree of
    /// `parents.len()` rows (none: a chain of `rows`), which only a folding load checks
    /// ([`States::fold`]; else `Unsupported`). `InvalidArg` unless row 0's parent is -1 and every
    /// other row's an earlier row.
    pub(super) fn tree_check_begin(
        &mut self,
        slot: u32,
        rows: u32,
        parents: Vec<i32>,
    ) -> Result<(), KError> {
        let tree = parents.iter().enumerate().all(|(t, &p)| match t {
            0 => p == -1,
            t => (0..t as i32).contains(&p),
        });
        if !tree || !(parents.is_empty() || parents.len() == rows as usize) {
            return Err(KError::InvalidArg);
        }
        let Some(st) = &mut self.states else {
            return Err(KError::Unsupported);
        };
        if slot >= st.slots || rows == 0 || st.checks.iter().any(|c| c.slot == slot) {
            return Err(KError::InvalidArg);
        }
        let chain = parents.iter().enumerate().all(|(t, &p)| p == t as i32 - 1);
        if !st.fold && !chain {
            return Err(KError::Unsupported);
        }
        let checked: u32 = rows + st.checks.iter().map(|c| c.rows).sum::<u32>();
        let beside = st.slots - 1 - st.checks.len() as u32;
        let recorded = st.replay.is_some() && i64::from(checked + beside) <= REPLAY_ROWS;
        let most = match st.fold {
            true => Transformer::FOLD_ROWS,
            false => Transformer::CHECK_ROWS,
        };
        if rows > most || (rows > 1 && !recorded) {
            return Err(KError::Unsupported);
        }
        let snap = match rows > 1 && !st.fold && st.map[slot as usize] == slot {
            true => Some(st.free.pop().ok_or(KError::Unsupported)?),
            false => None,
        };
        st.checks.push(Check {
            slot,
            rows,
            snap,
            row0: 0,
            ran: false,
            parents: if chain { Vec::new() } else { parents },
        });
        Ok(())
    }

    /// [`Model::end_check`]: the state after the check's first `kept` rows. A sequence that checked
    /// in its own slot and kept one row lives in the spare that holds it (no op); one that kept
    /// more replays its kept rows past the first there and snapshots the last into its own slot,
    /// where it lives on. One that checked in a spare has its first row in its own slot, where it
    /// replays and lives again, unless it kept every row (then it stays). The other spares free.
    /// With [`Transformer::set_batch_replays`] the replay queues for [`Transformer::settle`], which
    /// runs the step's together; the map and spares move here either way.
    /// `InvalidArg` for `kept` out of range or no check on `slot`, and for a check whose step did
    /// not run, which it drops.
    pub(super) fn check_end(&mut self, s: &Stream, slot: u32, kept: u32) -> Result<(), KError> {
        let Some(st) = &mut self.states else {
            return Err(KError::Unsupported);
        };
        if st.fold {
            return self.check_end_path(s, slot, &(0..kept).collect::<Vec<_>>());
        }
        let ends = |c: &Check| c.slot == slot && (1..=c.rows).contains(&kept);
        let Some(i) = st.checks.iter().position(ends) else {
            return Err(KError::InvalidArg);
        };
        let c = st.checks.swap_remove(i);
        if !c.ran {
            st.free.extend(c.snap);
            return Err(KError::InvalidArg);
        }
        // Where the kept rows past the first replay, and the slot the last one snapshots into.
        let replay = match c.snap {
            _ if kept == c.rows => {
                st.free.extend(c.snap);
                None
            }
            Some(spare) if kept == 1 => {
                st.map[slot as usize] = spare;
                None
            }
            Some(spare) => {
                st.free.push(spare);
                Some((spare, Some(slot)))
            }
            None => {
                let away = std::mem::replace(&mut st.map[slot as usize], slot);
                if away != slot {
                    st.free.push(away);
                }
                (kept > 1).then_some((slot, None))
            }
        };
        let Some((at, into)) = replay else {
            return Ok(());
        };
        let (from, n) = (c.row0 + 1, kept - 1);
        let r = Rerun { at, into, from, n };
        // Batched, the step's other checks' replays join this one at the next settle.
        if self.batch_replays {
            st.queued.get_mut().push(r);
            return Ok(());
        }
        self.replay_rows(s, vec![r])
    }

    /// Runs the replays [`Transformer::check_end`] queued (`LARCH_GDN_BATCH_REPLAY`) in the fewest
    /// passes ([`Transformer::replay_rows`]): before anything reads or writes a slot's state or the
    /// record (the next step's routing, a graph's route table, a check's begin, a slot's copy,
    /// reset, read, write or growth), and after the engine's last `end_check` of a step
    /// ([`Model::settle_checks`]). `InvalidArg` under a capture with replays queued, which would
    /// run them again at every launch of the graph.
    pub(super) fn settle(&self, s: &Stream) -> Result<(), KError> {
        let Some(st) = &self.states else {
            return Ok(());
        };
        st.untake();
        if st.queued.borrow().is_empty() && st.folds.borrow().is_empty() {
            return Ok(());
        }
        if s.capturing() {
            return Err(KError::InvalidArg);
        }
        let (queued, folds) = (st.queued.take(), st.folds.take());
        self.replay_rows(s, queued)?;
        self.fold_batches(s, folds)
    }

    /// [`Transformer::settle`] between a step's checks and the next step's routing (a check's begin,
    /// [`Model::settle_checks`]), which touch no slot's state: a late-folding load's folds stay
    /// queued for [`Transformer::route_rows`], which runs them in or before the next step.
    pub(super) fn settle_step(&self, s: &Stream) -> Result<(), KError> {
        match &self.states {
            Some(st) if st.late && st.queued.borrow().is_empty() => Ok(()),
            _ => self.settle(s),
        }
    }

    /// [`Model::end_tree_check`]: the state after the check's rows `path`, a branch of its tree
    /// from row 0 ([`Transformer::check_end`] keeps the chain of its first `path.len()` rows).
    /// Folding, the check wrote no state: its recorded rows up to the branch's last run again
    /// with the tree ops, keeping that row's state, unless it had one row, which its step kept.
    /// `InvalidArg` for a path that is not a branch of the check (the check stays begun), no check
    /// on `slot`, or a check whose step did not run, which it drops.
    pub(super) fn check_end_path(
        &mut self,
        s: &Stream,
        slot: u32,
        path: &[u32],
    ) -> Result<(), KError> {
        let Some(st) = &mut self.states else {
            return Err(KError::Unsupported);
        };
        let Some(i) = st.checks.iter().position(|c| c.slot == slot) else {
            return Err(KError::InvalidArg);
        };
        let c = &st.checks[i];
        let branch = path.first() == Some(&0)
            && path.iter().all(|&t| t < c.rows)
            && path.windows(2).all(|w| c.parent(w[1]) == w[0] as i32);
        if !branch {
            return Err(KError::InvalidArg);
        }
        if !st.fold {
            // Unfolded checks are chains, whose branches are their first rows.
            return self.check_end(s, slot, path.len() as u32);
        }
        let c = st.checks.swap_remove(i);
        if !c.ran {
            return Err(KError::InvalidArg);
        }
        let last = *path.last().unwrap_or(&0);
        if c.rows == 1 {
            return Ok(());
        }
        let parents: Vec<i32> = (0..=last).map(|t| c.parent(t)).collect();
        // Batched or late, the step's other checks' folds join this one at the next settle, or the
        // next step runs it.
        if self.batch_replays || st.late {
            let fold = Fold {
                at: slot,
                from: c.row0,
                parents,
                keep: last,
            };
            st.folds.get_mut().push(fold);
            return Ok(());
        }
        self.fold_rows(s, slot, c.row0, &parents, last)
    }

    /// Runs `folds` (a step's, queued by [`Transformer::check_end_path`]) from the record through every
    /// Gated DeltaNet layer's tree ops in few passes, each fold's sequence keeping its branch's last row,
    /// as [`Transformer::fold_rows`] does one at a time. A pass names each of its folds' slots once on its
    /// rows, in row order; the rows between one fold and the next (other sequences' rows, a check's rows
    /// past its kept branch) run on as the earlier fold's sequence, a chain after its kept row, so they
    /// change no state, while that sequence stays within a check's rows ([`Transformer::CHECK_ROWS`], a
    /// chunk of Metal's few-row GDN kernel); past it the next fold starts a pass. Outputs are dropped.
    /// `InvalidArg` for a fold of no rows, past the record or over another's rows.
    fn fold_batches(&self, s: &Stream, mut folds: Vec<Fold>) -> Result<(), KError> {
        if folds.is_empty() {
            return Ok(());
        }
        let (hy, _) = self.hybrid()?;
        let st = self.states.as_ref().ok_or(KError::InvalidArg)?;
        let rec = st.replay.as_ref().ok_or(KError::InvalidArg)?;
        folds.sort_unstable_by_key(|f| f.from);
        let end = |f: &Fold| i64::from(f.from) + f.parents.len() as i64;
        let apart = folds.windows(2).all(|w| end(&w[0]) <= i64::from(w[1].from));
        if !apart
            || folds
                .iter()
                .any(|f| f.parents.is_empty() || end(f) > rec.rows)
        {
            return Err(KError::InvalidArg);
        }
        let i32s = |i: i64, len: i64| Tensor::new(&rec.buf, rec.arg(hy, i), DType::I32, &[len]);
        let mut next = folds.iter().peekable();
        while let Some(first) = next.next() {
            let from = i64::from(first.from);
            let (mut slots, mut lens, mut keeps, mut parents) = (vec![], vec![], vec![], vec![]);
            let mut f = first;
            loop {
                slots.push(f.at as i32);
                keeps.push(f.keep as i32);
                parents.extend_from_slice(&f.parents);
                let len = f.parents.len() as i64;
                let gap = next.peek().map(|g| i64::from(g.from) - end(f));
                match gap.filter(|&g| len + g <= i64::from(Transformer::CHECK_ROWS)) {
                    Some(g) => {
                        parents.extend((len..len + g).map(|t| t as i32 - 1));
                        lens.push((len + g) as i32);
                        f = next.next().expect("peeked");
                    }
                    None => {
                        lens.push(len as i32);
                        break;
                    }
                }
            }
            let (n, seqs) = (parents.len() as i64, slots.len() as i64);
            s.upload(&rec.buf, rec.arg(hy, from), &slots)?;
            s.upload(&rec.buf, rec.arg(hy, rec.rows + from), &lens)?;
            s.upload(&rec.buf, rec.arg(hy, 2 * rec.rows + from), &parents)?;
            s.upload(&rec.buf, rec.arg(hy, 3 * rec.rows + from), &keeps)?;
            let tree = (
                &i32s(2 * rec.rows + from, n)?,
                &i32s(3 * rec.rows + from, seqs)?,
            );
            let (slots, lens) = (&i32s(from, seqs)?, &i32s(rec.rows + from, seqs)?);
            self.rerun(s, from, n, (slots, lens, None, Some(tree)))?;
        }
        Ok(())
    }

    /// Runs the last step's recorded rows `from..from + parents.len()` (a check's tree, as
    /// `parents` links them) through every Gated DeltaNet layer's tree ops on physical slot `at`,
    /// keeping the state after row `keep`'s branch; their outputs are dropped.
    fn fold_rows(
        &self,
        s: &Stream,
        at: u32,
        from: u32,
        parents: &[i32],
        keep: u32,
    ) -> Result<(), KError> {
        let (hy, _) = self.hybrid()?;
        let st = self.states.as_ref().ok_or(KError::InvalidArg)?;
        let rec = st.replay.as_ref().ok_or(KError::InvalidArg)?;
        let (from, n) = (i64::from(from), parents.len() as i64);
        if n == 0 || from + n > rec.rows {
            return Err(KError::InvalidArg);
        }
        let i32s = |i: i64, len: i64| Tensor::new(&rec.buf, rec.arg(hy, i), DType::I32, &[len]);
        s.upload(&rec.buf, rec.arg(hy, from), &[at as i32])?;
        s.upload(&rec.buf, rec.arg(hy, rec.rows + from), &[n as i32])?;
        s.upload(&rec.buf, rec.arg(hy, 2 * rec.rows + from), parents)?;
        s.upload(&rec.buf, rec.arg(hy, 3 * rec.rows + from), &[keep as i32])?;
        let tree = (
            &i32s(2 * rec.rows + from, n)?,
            &i32s(3 * rec.rows + from, 1)?,
        );
        let (slots, lens) = (&i32s(from, 1)?, &i32s(rec.rows + from, 1)?);
        self.rerun(s, from, n, (slots, lens, None, Some(tree)))
    }

    /// Runs `reruns` (a step's checks' kept rows past their first, each onto its first row's state)
    /// from the record through every Gated DeltaNet layer's conv and delta rule, in [`batches`]: one
    /// conv and one delta rule a layer for a batch of any number of checks. Their outputs are
    /// dropped. `InvalidArg` for a rerun of no rows, past the record or over another's rows.
    fn replay_rows(&self, s: &Stream, mut reruns: Vec<Rerun>) -> Result<(), KError> {
        let (hy, _) = self.hybrid()?;
        let st = self.states.as_ref().ok_or(KError::InvalidArg)?;
        let rec = st.replay.as_ref().ok_or(KError::InvalidArg)?;
        reruns.sort_unstable_by_key(|r| r.from);
        let end = |r: &Rerun| i64::from(r.from) + i64::from(r.n);
        let apart = reruns
            .windows(2)
            .all(|w| end(&w[0]) <= i64::from(w[1].from));
        if !apart || reruns.iter().any(|r| r.n == 0 || end(r) > rec.rows) {
            return Err(KError::InvalidArg);
        }
        let i32s = |i: i64, len: i64| Tensor::new(&rec.buf, rec.arg(hy, i), DType::I32, &[len]);
        // Each batch's tables at its first row: batches hold rows apart, so their tables are apart.
        for b in batches(reruns) {
            let (from, seqs) = (i64::from(b.from), b.slots.len() as i64);
            let n = b.snaps.len() as i64;
            s.upload(&rec.buf, rec.arg(hy, from), &b.slots)?;
            s.upload(&rec.buf, rec.arg(hy, rec.rows + from), &b.lens)?;
            let snaps = match b.snaps.iter().any(|&p| p >= 0) {
                true => {
                    s.upload(&rec.buf, rec.arg(hy, 2 * rec.rows + from), &b.snaps)?;
                    Some(i32s(2 * rec.rows + from, n)?)
                }
                false => None,
            };
            let (slots, lens) = (&i32s(from, seqs)?, &i32s(rec.rows + from, seqs)?);
            self.rerun(s, from, n, (slots, lens, snaps.as_ref(), None))?;
        }
        Ok(())
    }

    /// The last step's recorded rows `from..from + n` through every Gated DeltaNet layer's conv
    /// and delta rule (and Qwen 4's n-gram conv), routed as `route` says; outputs dropped.
    fn rerun(&self, s: &Stream, from: i64, n: i64, route: Route) -> Result<(), KError> {
        let (hy, sc) = self.hybrid()?;
        let st = self.states.as_ref().ok_or(KError::InvalidArg)?;
        let rec = st.replay.as_ref().ok_or(KError::InvalidArg)?;
        let (ch, vd, vh) = (hy.channels(), hy.v_dim(), i64::from(hy.v_heads));
        let conv = Tensor::new(&sc.conv, 0, DType::F16, &[n, ch])?;
        let z = Tensor::new(&sc.z, 0, DType::F16, &[n, vd])?;
        let o = Tensor::new(&sc.o, 0, DType::F16, &[n, vh, i64::from(hy.head_dim)])?;
        let gated = Tensor::new(&sc.gated, 0, DType::F16, &[n, vd])?;
        let gs = gdn_state(hy, st);
        for layer in &self.layers {
            if let Mixer::Gdn(l) = &layer.mixer {
                let [qkv, alpha, beta] = rec.rows(hy, l.layer, from, n)?;
                let ins = [&qkv, &alpha, &beta];
                self.gdn_core(s, l, &gs, ins, &z, route, None, &conv, &o, &gated, true)?;
            }
        }
        self.ple_replay(s, from, n, route)
    }

    /// Whether [`Transformer::snapshot_row`] can take a row snapshot inside a step: any recurrent
    /// state, Qwen 4's too, whose n-gram conv takes the layers' snapshot table
    /// ([`Transformer::ple_conv`]).
    pub(super) fn row_snapshots(&self) -> bool {
        self.states.is_some()
    }

    /// Before the next step: live `slot`'s sequence also leaves its state as of row `row` of its
    /// chunk in `into`, a slot of its own outside that step (the snapshot table every Gated
    /// DeltaNet op takes, as a check's first row or a moved slot's return home does). The step
    /// refuses it (`InvalidArg`) where `slot` does not run, its chunk is shorter, `into` runs or
    /// lives in a spare, a check is begun, or another snapshot takes that row (the table holds one
    /// slot a row) or `into`.
    pub(super) fn snapshot_row(&mut self, slot: u32, row: u32, into: u32) -> Result<(), KError> {
        if !self.row_snapshots() {
            return Err(KError::Unsupported);
        }
        let st = self.states.as_mut().expect("states");
        if slot == into || slot >= st.slots || into >= st.slots {
            return Err(KError::InvalidArg);
        }
        st.row_snaps.push((slot, row, into));
        Ok(())
    }

    /// Routes a step's Gated DeltaNet layers while a check is begun or a slot lives in a spare:
    /// reads the step's slots and lengths back (one sync), then [`Transformer::route_rows`].
    /// Nothing otherwise. Under a capture of a guessing load nothing runs here (a capture cannot
    /// download): the layers read the table, which [`Model::route_table`] writes before each replay.
    /// A check step's last `prompts` sequences are prompt chunks ([`StepBatch::prompt_chunks`]).
    pub(super) fn route_state(
        &mut self,
        s: &Stream,
        b: &StateBatch,
        prompts: u32,
    ) -> Result<(), KError> {
        // A step that failed before its layers ran its folds left them taken.
        if let Some(st) = &self.states {
            st.untake();
        }
        // Before the step's first op, which may write the record the queued replays read; a
        // late-folding step writes the record's other half, and routes its folds below.
        let late = self.states.as_ref().is_some_and(|st| st.late);
        if !late || s.capturing() {
            self.settle(s)?;
        }
        let Some(st) = &mut self.states else {
            return Ok(());
        };
        (st.step, st.folding, st.pending, st.split) = (None, false, None, None);
        if late {
            st.half ^= 1;
        }
        if s.capturing() {
            // A capture's table is written before each replay, from no request's rows.
            if !std::mem::take(&mut st.row_snaps).is_empty() || prompts > 0 {
                return Err(KError::InvalidArg);
            }
            // A folding check's capture takes the tree ops, which read the tables
            // Model::route_table writes before each replay.
            if st.fold {
                let folding = st.checks.iter().any(|c| c.rows > 1);
                (st.step, st.folding) = (folding.then_some(false), folding);
            } else if st.phys > st.slots {
                st.step = Some(true);
            }
            return Ok(());
        }
        let moved = st.map.iter().enumerate().any(|(l, &p)| p as usize != l);
        if st.checks.is_empty() && !moved && st.row_snaps.is_empty() && prompts == 0 {
            // Nothing to route: the folds run before the step.
            return self.settle(s);
        }
        let n = b.slots.shape()[0];
        if b.slots.shape() != [n] || b.q_lens.shape() != [n] {
            return Err(KError::InvalidArg);
        }
        let (mut slots, mut lens) = (vec![0i32; n as usize], vec![0i32; n as usize]);
        s.download(b.slots.buffer(), b.slots.offset(), &mut slots)?;
        s.download(b.q_lens.buffer(), b.q_lens.offset(), &mut lens)?;
        self.route_rows(s, slots, &lens, false, prompts as usize)
    }

    /// Writes each sequence's physical slot, each check's first-row snapshot and, for a moved slot
    /// in a step that is not its check, a snapshot of its last row into its own slot, where it
    /// lives again after the step (unless a row snapshot takes that row). `force` writes the snapshot slots even when none is taken: a replay
    /// reads them whatever the step is, and a step before it may have left some. Folding
    /// ([`States::fold`]), a step with a check of more than one row writes each row's parent and
    /// each sequence's kept row instead (none for such a check, the last for the others), as
    /// `force` does for any step. A check step's last `prompts` sequences are prompt chunks
    /// ([`StepBatch::prompt_chunks`], a load with [`States::mixed`]): no check among them, and only the
    /// rows before them (the checks' part) need the record.
    pub(super) fn route_rows(
        &mut self,
        s: &Stream,
        mut slots: Vec<i32>,
        lens: &[i32],
        force: bool,
        prompts: usize,
    ) -> Result<(), KError> {
        // Before a graph's launch ([`Model::route_table`]), as before an eager step; a late-folding
        // load's eager step routes its folds below, once the step is known to route.
        let late = !force && self.states.as_ref().is_some_and(|st| st.late);
        if !late {
            self.settle(s)?;
        }
        let cap = self.max_rows;
        let Some(st) = &mut self.states else {
            return Err(KError::Unsupported);
        };
        if slots.len() != lens.len() || slots.len() as i64 > cap {
            return Err(KError::InvalidArg);
        }
        let rows: i64 = lens.iter().map(|&l| i64::from(l)).sum();
        // The checks' part: every sequence before the prompt chunks.
        let seqs = slots.len().checked_sub(prompts).ok_or(KError::InvalidArg)?;
        let checked: i64 = lens[..seqs].iter().map(|&l| i64::from(l)).sum();
        let ours = |c: &Check| {
            let at = slots.iter().position(|&s| s == c.slot as i32);
            !c.ran && at.is_some_and(|i| i < seqs && lens[i] == c.rows as i32)
        };
        let mixed = prompts == 0 || (st.mixed && !force && seqs > 0 && !st.checks.is_empty());
        let valid = slots.iter().all(|&s| s >= 0 && (s as u32) < st.slots)
            && lens.iter().all(|&l| l >= 0)
            && rows <= cap
            && mixed
            && st.checks.iter().all(ours)
            && (checked <= REPLAY_ROWS || st.checks.iter().all(|c| c.rows == 1));
        if !valid {
            return Err(KError::InvalidArg);
        }
        // Row snapshots name a sequence of this step, a row of its chunk and a slot that lives
        // home, outside the step's own slots; in a step that checks, only a prompt chunk's. The
        // table holds one slot a row, so no two name one row, nor one slot.
        let row_snaps = std::mem::take(&mut st.row_snaps);
        let snap_ok = |(k, &(slot, row, into)): (usize, &(u32, u32, u32))| {
            let at = slots.iter().position(|&s| s == slot as i32);
            let twice = |r: &(u32, u32, u32)| (r.0, r.1) == (slot, row) || r.2 == into;
            at.is_some_and(|i| (row as i64) < i64::from(lens[i]))
                && into < st.slots
                && st.map[into as usize] == into
                && !slots.contains(&(into as i32))
                && (st.checks.is_empty() || at.is_some_and(|i| i >= seqs))
                && !row_snaps[..k].iter().any(twice)
        };
        if !row_snaps.iter().enumerate().all(snap_ok) {
            return Err(KError::InvalidArg);
        }
        // A late-folding check step runs the folds of the sequences it checks again itself; a step
        // with row snapshots and no check takes none (late_route) and routes unfolded. Only its
        // checks' part takes them: a prompt chunk's part reads no pending row, so the fold of a
        // sequence whose next turn is a chunk here (its last check kept rows) runs before the step,
        // as it would before a step of its own.
        let pending = match late {
            true => self.late_route(s, &slots[..seqs], rows)?,
            false => Vec::new(),
        };
        let Some(st) = &mut self.states else {
            return Err(KError::Unsupported);
        };
        // Taken until the step's first Gated DeltaNet layer runs them (States::taken); none
        // unless the step folds.
        *st.taken.get_mut() = pending.clone();
        st.split = (prompts > 0).then_some((seqs, checked));
        if st.fold && (row_snaps.is_empty() || !st.checks.is_empty()) {
            let route = (slots.as_slice(), lens, cap, force);
            return Self::fold_route(s, st, route, &row_snaps, pending);
        }
        let mut snaps = vec![-1i32; rows as usize];
        let (mut first, mut snapped) = (0, false);
        for (slot, &len) in slots.iter_mut().zip(lens) {
            let (l, len) = (*slot as u32, len as usize);
            let p = st.map[l as usize];
            let mut last = false;
            for &(_, row, into) in row_snaps.iter().filter(|r| r.0 == l) {
                snaps[first + row as usize] = into as i32;
                snapped = true;
                last |= row as usize + 1 == len;
            }
            match st.checks.iter_mut().find(|c| c.slot == l) {
                Some(c) => {
                    if c.rows > 1 {
                        snaps[first] = c.snap.unwrap_or(l) as i32;
                        snapped = true;
                    }
                    c.row0 = first as u32;
                    c.ran = true;
                }
                // A row takes one snapshot: where a row snapshot takes the last, the sequence
                // lives on in the spare it ran in (which holds the same state) until a later step
                // of it, or a copy onto itself (`copy_slot`) as it sits a step out, takes it home.
                _ if p != l && len > 0 && !last => {
                    snaps[first + len - 1] = l as i32;
                    snapped = true;
                    st.map[l as usize] = l;
                    st.free.push(p);
                }
                _ => {}
            }
            *slot = p as i32;
            first += len;
        }
        s.upload(&st.route, 0, &slots)?;
        if force || snapped {
            s.upload(&st.route, DType::I32.bytes(cap as u64), &snaps)?;
        }
        st.step = Some(snapped);
        Ok(())
    }

    /// A late-folding load's queued folds before a routed step of `rows` rows whose checks' part
    /// holds `slots` (a prompt chunk's sequence is not among them): those of the sequences it
    /// checks again, which its Gated DeltaNet layers run first ([`Transformer::fold_route`]); the
    /// others run now, before the step writes the record. A step that cannot take any (none of its
    /// checks has more than one row, it has more rows than a record's half, or it is captured) runs
    /// them all now.
    fn late_route(&self, s: &Stream, slots: &[i32], rows: i64) -> Result<Vec<Fold>, KError> {
        let st = self.states.as_ref().ok_or(KError::Unsupported)?;
        self.replay_rows(s, st.queued.take())?;
        let takes = st.fold
            && !s.capturing()
            && rows <= REPLAY_ROWS
            && st.checks.iter().any(|c| c.rows > 1);
        // The last step's half of the record, which this step reads its folds' rows from.
        let other = i64::from(1 - st.half) * REPLAY_ROWS;
        let end = other + REPLAY_ROWS.min(self.max_rows);
        let mut seen = Vec::new();
        let (taken, rest): (Vec<Fold>, Vec<Fold>) = st.folds.take().into_iter().partition(|f| {
            let from = i64::from(f.from);
            let take = takes
                && from >= other
                && from + f.parents.len() as i64 <= end
                && slots.contains(&(f.at as i32))
                && !seen.contains(&f.at);
            if take {
                seen.push(f.at);
            }
            take
        });
        self.fold_batches(s, rest)?;
        Ok(taken)
    }

    /// [`Transformer::route_rows`] of a folding load, whose slots all live home: a step with a
    /// check of more than one row folds, its route holding each row's parent and each sequence's
    /// kept row. Others route as they are. A late-folding step's `pending` folds (one a sequence at
    /// most, [`Transformer::late_route`]) add each sequence's count of pending rows and their rows in
    /// the record's other half, its kept branch in order ([`States::pending`]). A check step's prompt
    /// chunks take its `row_snaps` (route_rows checked they are theirs) into the snapshot table.
    fn fold_route(
        s: &Stream,
        st: &mut States,
        (slots, lens, cap, force): (&[i32], &[i32], i64, bool),
        row_snaps: &[(u32, u32, u32)],
        mut pending: Vec<Fold>,
    ) -> Result<(), KError> {
        let folding = st.checks.iter().any(|c| c.rows > 1);
        // The record's half this step writes and the one its pending rows are in (both 0 unless late).
        let base = i64::from(st.half) * REPLAY_ROWS;
        let other = if st.late { REPLAY_ROWS - base } else { 0 };
        let (mut parents, mut keeps) = (Vec::new(), Vec::with_capacity(slots.len()));
        let (mut plens, mut prows) = (Vec::with_capacity(slots.len()), Vec::new());
        for (&slot, &len) in slots.iter().zip(lens) {
            let check = st.checks.iter_mut().find(|c| c.slot == slot as u32);
            let kept = match check {
                Some(c) => {
                    c.row0 = u32::try_from(base + parents.len() as i64)
                        .map_err(|_| KError::InvalidArg)?;
                    c.ran = true;
                    parents.extend((0..c.rows).map(|t| c.parent(t)));
                    if c.rows > 1 { -1 } else { len - 1 }
                }
                None => {
                    parents.extend((0..len).map(|t| t - 1));
                    len - 1
                }
            };
            keeps.push(kept);
            let n = match pending.iter().position(|f| f.at == slot as u32) {
                Some(i) => {
                    let f = pending.swap_remove(i);
                    let first = i64::from(f.from) - other;
                    let rows = kept_branch(&f)?;
                    prows.extend(rows.iter().map(|&t| (first + i64::from(t)) as i32));
                    rows.len() as i32
                }
                None => 0,
            };
            plens.push(n);
        }
        // Every pending fold is a sequence's of this step (late_route).
        if !pending.is_empty() || (!prows.is_empty() && !folding) {
            return Err(KError::InvalidArg);
        }
        let at = |i: u64| DType::I32.bytes(i * cap as u64);
        s.upload(&st.route, 0, slots)?;
        if folding || force {
            s.upload(&st.route, at(2), &parents)?;
            s.upload(&st.route, at(3), &keeps)?;
        }
        let pend = (!prows.is_empty()).then_some(prows.len() as i64);
        if pend.is_some() {
            s.upload(&st.route, at(4), &plens)?;
            s.upload(&st.route, at(5), &prows)?;
        }
        let snapped = !row_snaps.is_empty();
        if snapped {
            let mut snaps = vec![-1i32; parents.len()];
            let mut first = 0usize;
            for (&slot, &len) in slots.iter().zip(lens) {
                for &(_, row, into) in row_snaps.iter().filter(|r| r.0 as i32 == slot) {
                    snaps[first + row as usize] = into as i32;
                }
                first += len as usize;
            }
            s.upload(&st.route, at(1), &snaps)?;
        }
        (st.step, st.folding, st.pending) = (Some(snapped), folding, pend);
        Ok(())
    }

    /// A Gated DeltaNet layer of `h` into `out`: every row of the batch, sequences and slots as
    /// `state` maps them. `norm`: the residual and norm weight `h` is still to come from, through
    /// `fused_gdn_in` with the in-projections. True where `fused_proj_add` added the output onto
    /// `resid` instead.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn(
        &self,
        s: &Stream,
        l: &Gdn,
        h: &Tensor,
        state: Option<&StateBatch>,
        out: &Tensor,
        norm: Option<(&Tensor, W)>,
        resid: &Tensor,
    ) -> Result<bool, KError> {
        let (hy, sc) = self.hybrid()?;
        let (st, b) = match (&self.states, state) {
            (Some(st), Some(b)) => (st, b),
            _ => return Err(KError::InvalidArg),
        };
        let rows = h.shape()[0];
        let (ch, vd, vh) = (hy.channels(), hy.v_dim(), i64::from(hy.v_heads));
        let hd = i64::from(hy.head_dim);
        let eps = self.cfg.rms_eps;
        let conv = Tensor::new(&sc.conv, 0, DType::F16, &[rows, ch])?;
        let z = Tensor::new(&sc.z, 0, DType::F16, &[rows, vd])?;
        let o = Tensor::new(&sc.o, 0, DType::F16, &[rows, vh, hd])?;
        let gated = Tensor::new(&sc.gated, 0, DType::F16, &[rows, vd])?;
        // A guessing load's layer inputs land in its record, for a check's rewind to replay: in the
        // half this step writes (late folds, [`States::late`]).
        let base = i64::from(st.half) * REPLAY_ROWS;
        let [qkv, alpha, beta] = match &st.replay {
            Some(rec) if rows <= REPLAY_ROWS => rec.rows(hy, l.layer, base, rows)?,
            _ => {
                let alpha = Tensor::new(&sc.ab, 0, DType::F32, &[rows, vh])?;
                let beta_at = alpha.row_bytes() * rows as u64;
                [
                    Tensor::new(&sc.qkv, 0, DType::F16, &[rows, ch])?,
                    alpha,
                    Tensor::new(&sc.ab, beta_at, DType::F32, &[rows, vh])?,
                ]
            }
        };
        let projs = [(l.qkv, &qkv), (l.z, &z), (l.alpha, &alpha), (l.beta, &beta)];
        let fused = match norm {
            Some((x, nw)) => {
                let nw = self.t(nw)?;
                let ws = [
                    self.t(l.qkv)?,
                    self.t(l.z)?,
                    self.t(l.alpha)?,
                    self.t(l.beta)?,
                ];
                let outs = projs.map(|p| p.1);
                let r = self.fused_call(true, || {
                    ops::fused_gdn_in(s, x, &nw, eps, h, ws.each_ref(), outs)
                });
                if matches!(r, Err(KError::Unsupported)) {
                    ops::rmsnorm(s, x, &nw, eps, h)?;
                    false
                } else {
                    r.map(|()| true)?
                }
            }
            None => false,
        };
        if !fused {
            for (w, o) in projs {
                self.linear(s, w, None, h, o)?;
            }
        }
        // A check step with prompt chunks past the record's rows records its checks' part alone, from
        // the scratch its projections wrote: the check rows lead, so their record rows are their step
        // rows and a check's `row0` holds.
        // A part of more rows than the record has only checks of one row, which replay nothing.
        let record = st
            .split
            .filter(|&(_, c)| rows > REPLAY_ROWS && c <= REPLAY_ROWS);
        if let (Some(rec), Some((_, checked))) = (&st.replay, record) {
            let to = rec.rows(hy, l.layer, base, checked)?;
            for (from, to) in [&qkv, &alpha, &beta].into_iter().zip(&to) {
                let bytes = from.row_bytes() * checked as u64;
                s.copy(
                    from.buffer(),
                    from.offset(),
                    to.buffer(),
                    to.offset(),
                    bytes,
                )?;
            }
        }
        let gs = gdn_state(hy, st);
        let lens = &b.q_lens;
        let routed = self.state_route(st, b, rows)?;
        let route = match &routed {
            Some((sl, sn, tree, _)) => (sl, lens, sn.as_ref(), tree.as_ref().map(|(p, k)| (p, k))),
            None => (&b.slots, lens, None, None),
        };
        // A late-folding step's pending rows: the last step's, in the record's other half; their conv
        // outputs in the scratch's conv input, which a step on the record leaves unused.
        let pending = match (&routed, &st.replay) {
            (Some((.., Some((lens, prows)))), Some(rec)) if rows <= REPLAY_ROWS => {
                let p = REPLAY_ROWS.min(self.max_rows);
                let [x, alpha, beta] = rec.rows(hy, l.layer, REPLAY_ROWS - base, p)?;
                let out = Tensor::new(&sc.qkv, 0, DType::F16, &[p, ch])?;
                let rows = prows;
                Some(Pending {
                    lens,
                    rows,
                    x,
                    alpha,
                    beta,
                    out,
                })
            }
            (Some((.., Some(_))), _) => return Err(KError::InvalidArg),
            _ => None,
        };
        let ins = [&qkv, &alpha, &beta];
        let pend = pending.as_ref();
        if pend.is_some() {
            // This layer's fold ops run them from here: a failure past this point is the pass's.
            st.taken.borrow_mut().clear();
        }
        // A folding check step's prompt chunks ([`States::split`]) run after its checks' tree ops, through a
        // prompt step's ops on their rows, with their row snapshots.
        let split = st.split.filter(|&(_, c)| c < rows && route.3.is_some());
        let normed = match split {
            None => self.gdn_core(s, l, &gs, ins, &z, route, pend, &conv, &o, &gated, false)?,
            Some((seqs, checked)) => {
                let (n, ps) = (rows - checked, route.0.shape()[0] - seqs as i64);
                let all = [&qkv, &alpha, &beta, &z, &conv, &o, &gated];
                let [cq, ca, cb, cz, cc, co, cg] = row_views(all, 0, checked)?;
                let (cs, cl) = (route.0.rows(0, seqs as i64)?, route.1.rows(0, seqs as i64)?);
                let (parents, keeps) = route.3.ok_or(KError::InvalidArg)?;
                let tree = (&parents.rows(0, checked)?, &keeps.rows(0, seqs as i64)?);
                let pend = match pend {
                    Some(p) => Some(Pending {
                        lens: &p.lens.rows(0, seqs as i64)?,
                        ..*p
                    }),
                    None => None,
                };
                let check = (&cs, &cl, None, Some(tree));
                let ins = [&cq, &ca, &cb];
                let normed = self.gdn_core(
                    s,
                    l,
                    &gs,
                    ins,
                    &cz,
                    check,
                    pend.as_ref(),
                    &cc,
                    &co,
                    &cg,
                    false,
                )?;
                if normed {
                    // The tree ops never fuse the gated norm.
                    return Err(KError::InvalidArg);
                }
                let [pq, pa, pb, pz, pc, po, pg] = row_views(all, checked, n)?;
                let (sl, ln) = (
                    route.0.rows(seqs as i64, ps)?,
                    route.1.rows(seqs as i64, ps)?,
                );
                let snaps = route.2.map(|t| t.rows(checked, n)).transpose()?;
                let prompt = (&sl, &ln, snaps.as_ref(), None);
                let ins = [&pq, &pa, &pb];
                if self.gdn_core(s, l, &gs, ins, &pz, prompt, None, &pc, &po, &pg, false)? {
                    // The prompt chunks' gated norm is done: the checks' rows take theirs alone.
                    self.gated_norm(s, l, &co, &cz, &cg)?;
                    return self.gdn_out(s, l, &gated, out, resid);
                }
                false
            }
        };
        if normed {
            return self.gdn_out(s, l, &gated, out, resid);
        }
        self.gated_norm(s, l, &o, &z, &gated)?;
        self.gdn_out(s, l, &gated, out, resid)
    }

    /// llama.cpp's build_norm_gated of the delta rule's output `o` into `gated`: RMS norm per v head, times
    /// silu(z); Qwen 4's sigmoid(z).
    fn gated_norm(
        &self,
        s: &Stream,
        l: &Gdn,
        o: &Tensor,
        z: &Tensor,
        gated: &Tensor,
    ) -> Result<(), KError> {
        ops::qk_norm(s, o, &self.t(l.norm)?, self.cfg.rms_eps)?;
        match self.cfg.arch {
            Arch::Qwen4 => ops::sigmoid_mul(s, &flat(o)?, z, gated),
            _ => ops::silu_mul(s, z, &flat(o)?, gated),
        }
    }

    /// The step's routed physical slots and snapshot table, and a folding step's parents and kept
    /// rows ([`Transformer::route_state`]), which the recurrent layers read in place of the batch's
    /// slots; None for a step that is not routed.
    fn state_route<'a>(&self, st: &'a States, b: &StateBatch, rows: i64) -> StepRoute<'a> {
        let seqs = b.q_lens.shape()[0];
        let at = |i: u64| DType::I32.bytes(i * self.max_rows as u64);
        let i32s = |i: u64, n: i64| Tensor::new(&st.route, at(i), DType::I32, &[n]);
        let Some(snapped) = st.step else {
            return Ok(None);
        };
        let snaps = snapped.then(|| i32s(1, rows)).transpose()?;
        let tree = match st.folding {
            true => Some((i32s(2, rows)?, i32s(3, seqs)?)),
            false => None,
        };
        let pending = match st.pending {
            Some(n) => Some((i32s(4, seqs)?, i32s(5, n)?)),
            None => None,
        };
        Ok(Some((i32s(0, seqs)?, snaps, tree, pending)))
    }

    /// Qwen 4's n-gram conv state a slot in bytes, f16 `[kernel - 1, hc d]`; 0 for any other model.
    pub(super) fn ple_slot_bytes(&self) -> u64 {
        let (Some(wide), Some(p)) = (
            self.ple_wide(),
            self.q4.as_ref().and_then(|q| q.ple.as_ref()),
        ) else {
            return 0;
        };
        DType::F16.bytes(u64::from(p.kernel - 1) * wide as u64)
    }

    /// The channels of Qwen 4's n-gram conv (hc d); None without one.
    fn ple_wide(&self) -> Option<i64> {
        let q = self.q4.as_ref().filter(|q| q.ple.is_some())?;
        Some(q.hc * i64::from(self.cfg.d_model))
    }

    /// Rows `from..from + n` of a guessing load's record of the n-gram conv's inputs, which a step of
    /// up to `REPLAY_ROWS` rows writes in place of the scratch (from the half it writes,
    /// [`Transformer::ple_step_record`]); None without a record.
    pub(super) fn ple_record(&self, from: i64, n: i64) -> Result<Option<Tensor<'_>>, KError> {
        let (Some(wide), Some(st)) = (self.ple_wide(), self.states.as_ref()) else {
            return Ok(None);
        };
        let (Some(rec), Some(hy)) = (&st.replay, &self.hybrid) else {
            return Ok(None);
        };
        if from + n > rec.rows {
            return Ok(None);
        }
        let at = Replay::ple_at(hy, rec.rows) + DType::F16.bytes((from * wide) as u64);
        Tensor::new(&rec.buf, at, DType::F16, &[n, wide]).map(Some)
    }

    /// The record rows a step of `rows` rows writes its n-gram conv inputs to: the half the step
    /// writes (late folds, [`States::late`]), as the layers' inputs ([`Transformer::gdn`]); None
    /// without a record or past its half.
    pub(super) fn ple_step_record(&self, rows: i64) -> Result<Option<Tensor<'_>>, KError> {
        let Some(st) = self.states.as_ref() else {
            return Ok(None);
        };
        if rows > REPLAY_ROWS {
            return Ok(None);
        }
        self.ple_record(i64::from(st.half) * REPLAY_ROWS, rows)
    }

    /// Qwen 4's n-gram conv of `x` (f16 `[rows, hc d]`) by `w` (f32 `[hc d, kernel]`) into `out`, with
    /// its silu, every row as `state` maps it: `larch_gdn_conv` on a state of one layer whose channels
    /// are 2 (hc d / 4) + hc d / 2 heads of width 1. The step never touches the delta-rule state, so the
    /// layers' own stands in for it (hc d / 2 f32 a slot, far below one layer's heads x head_dim^2).
    pub(super) fn ple_conv(
        &self,
        s: &Stream,
        p: &qwen4::Ple,
        w: &Tensor,
        x: &Tensor,
        out: &Tensor,
        state: Option<&StateBatch>,
    ) -> Result<(), KError> {
        let (st, b) = match (&self.states, state) {
            (Some(st), Some(b)) => (st, b),
            _ => return Err(KError::InvalidArg),
        };
        let conv = st.ple.as_ref().ok_or(KError::InvalidArg)?;
        let wide = u32::try_from(x.shape()[1]).map_err(|_| KError::InvalidArg)?;
        let gs = GdnState {
            conv,
            ssm: &st.ssm,
            n_slots: st.phys,
            n_layers: 1,
            kernel: p.kernel,
            k_heads: wide / 4,
            v_heads: wide / 2,
            head_dim: 1,
        };
        let rows = x.shape()[0];
        let routed = self.state_route(st, b, rows)?;
        let (slots, snaps) = match &routed {
            // A folding step: the tree conv, as the layers' (gdn_core), and with a late-folding
            // step's pending rows (the last step's, in the record's other half) their fold first.
            Some((_, Some(_), Some(_), _)) => return Err(KError::InvalidArg),
            Some((sl, None, Some((parents, keeps)), pending)) => {
                let keeps = Some(keeps);
                let Some((plens, prows)) = pending else {
                    return ops::gdn_conv_tree(s, x, w, &gs, 0, sl, &b.q_lens, parents, keeps, out);
                };
                if st.replay.is_none() || rows > REPLAY_ROWS {
                    return Err(KError::InvalidArg);
                }
                let q = self.q4.as_ref().ok_or(KError::InvalidArg)?;
                let n = REPLAY_ROWS.min(self.max_rows);
                let other = REPLAY_ROWS - i64::from(st.half) * REPLAY_ROWS;
                let px = self.ple_record(other, n)?.ok_or(KError::InvalidArg)?;
                // Their conv outputs are dropped: the streams' gate scratch, which a step on the
                // record leaves unused until its next mix (its gate is the record's rows).
                let po = Tensor::new(&q.gate, 0, DType::F16, &[n, x.shape()[1]])?;
                return ops::gdn_conv_tree_fold(
                    s, x, w, &gs, 0, sl, &b.q_lens, parents, keeps, &px, plens, prows, &po, out,
                );
            }
            Some((sl, sn, None, _)) => (sl, sn.as_ref()),
            None => (&b.slots, None),
        };
        ops::gdn_conv(s, x, w, &gs, 0, slots, &b.q_lens, snaps, out)
    }

    /// [`Transformer::ple_conv`] of a check's kept rows `from..from + n` from the record, routed as
    /// [`Transformer::replay_rows`] routes the layers; the output is dropped.
    fn ple_replay(&self, s: &Stream, from: i64, n: i64, route: Route) -> Result<(), KError> {
        let (Some(q), Some(st)) = (self.q4.as_ref(), self.states.as_ref()) else {
            return Ok(());
        };
        let (Some(p), Some(conv)) = (&q.ple, &st.ple) else {
            return Ok(());
        };
        let x = self.ple_record(from, n)?.ok_or(KError::InvalidArg)?;
        let wide = x.shape()[1];
        let out = Tensor::new(&q.xn, 0, DType::F16, &[n, wide])?;
        let w = Tensor::new(&q.buf, p.conv, DType::F32, &[wide, i64::from(p.kernel)])?;
        let w32 = u32::try_from(wide).map_err(|_| KError::InvalidArg)?;
        let gs = GdnState {
            conv,
            ssm: &st.ssm,
            n_slots: st.phys,
            n_layers: 1,
            kernel: p.kernel,
            k_heads: w32 / 4,
            v_heads: w32 / 2,
            head_dim: 1,
        };
        if let Some((parents, keeps)) = route.3 {
            // A fold ([`Transformer::fold_rows`], fold_batches): the kept branch's tree conv.
            return ops::gdn_conv_tree(
                s,
                &x,
                &w,
                &gs,
                0,
                route.0,
                route.1,
                parents,
                Some(keeps),
                &out,
            );
        }
        ops::gdn_conv(s, &x, &w, &gs, 0, route.0, route.1, route.2, &out)
    }

    /// Layer `l`'s conv and delta rule over `[qkv, alpha, beta]`, its state as `gs` holds it and
    /// `route` routes it: the conv output into `conv`, then through `fused_gdn` with the gated
    /// norm by `z` the layer's gated output into `gated` (true), else the delta rule's into `o`.
    /// A folding route takes the tree ops (no fused entry has them), and with `pending` rows (a
    /// late-folding step's) their fold entries, which run them first. A step and a check's replay
    /// take the same ops, so their states agree. A replay (`state_only`, its outputs dropped) on
    /// Metal skips `fused_gdn`'s gated norm: Metal's entry is `gdn_conv` and `gdn` then that norm's
    /// own dispatch, so the two ops alone write the state's bytes ([`replay_state_only`]).
    #[allow(clippy::too_many_arguments)]
    fn gdn_core(
        &self,
        s: &Stream,
        l: &Gdn,
        gs: &GdnState,
        [qkv, alpha, beta]: [&Tensor; 3],
        z: &Tensor,
        (slots, lens, snaps, tree): Route,
        pending: Option<&Pending>,
        conv: &Tensor,
        o: &Tensor,
        gated: &Tensor,
        state_only: bool,
    ) -> Result<bool, KError> {
        let eps = self.cfg.rms_eps;
        let w = |w: W| self.t(w);
        let (dt, a, cw) = (w(l.dt)?, w(l.a)?, w(l.conv)?);
        if let Some((parents, keeps)) = tree {
            let (layer, o, keeps) = (l.layer, &flat(o)?, Some(keeps));
            if snaps.is_some() {
                return Err(KError::InvalidArg);
            }
            if let Some(p) = pending {
                // The last step's kept branches first, each from its slot's state, in the same ops.
                let (pl, pr) = (p.lens, p.rows);
                ops::gdn_conv_tree_fold(
                    s, qkv, &cw, gs, layer, slots, lens, parents, keeps, &p.x, pl, pr, &p.out, conv,
                )?;
                ops::gdn_tree_fold(
                    s, conv, alpha, beta, &dt, &a, eps, gs, layer, slots, lens, parents, keeps,
                    &p.out, &p.alpha, &p.beta, pl, pr, o,
                )?;
                return Ok(false);
            }
            ops::gdn_conv_tree(s, qkv, &cw, gs, layer, slots, lens, parents, keeps, conv)?;
            ops::gdn_tree(
                s, conv, alpha, beta, &dt, &a, eps, gs, layer, slots, lens, parents, keeps, o,
            )?;
            return Ok(false);
        }
        if pending.is_some() {
            // Pending rows come only with a folding step's tree ops (fold_route).
            return Err(KError::InvalidArg);
        }
        let skip_norm =
            state_only && replay_state_only() && s.device().props()?.backend == Backend::Metal;
        if !skip_norm && self.fusing(self.fused_on.gdn) {
            let (state, nw) = ((gs, l.layer), w(l.norm)?);
            let r = self.fused_call(false, || {
                let ab = [alpha, beta, &dt, &a];
                ops::fused_gdn(
                    s,
                    qkv,
                    &cw,
                    ab,
                    eps,
                    state,
                    slots,
                    lens,
                    snaps,
                    [&nw, z],
                    conv,
                    gated,
                )
            });
            match r {
                Err(KError::Unsupported) => {}
                r => return r.map(|()| true),
            }
        }
        ops::gdn_conv(s, qkv, &cw, gs, l.layer, slots, lens, snaps, conv)?;
        let (layer, o) = (l.layer, &flat(o)?);
        ops::gdn(
            s, conv, alpha, beta, &dt, &a, eps, gs, layer, slots, lens, snaps, o,
        )?;
        Ok(false)
    }

    /// A Gated DeltaNet layer's out projection of `gated` into `out`, or onto `resid` through `fused_proj_add`:
    /// then true.
    fn gdn_out(
        &self,
        s: &Stream,
        l: &Gdn,
        gated: &Tensor,
        out: &Tensor,
        resid: &Tensor,
    ) -> Result<bool, KError> {
        if self.proj_add(s, l.out, gated, None, resid)? {
            return Ok(true);
        }
        self.linear(s, l.out, None, gated, out)?;
        Ok(false)
    }

    /// The Q projection's `[rows, heads, 2 head_dim]` pairs of a gated layer whose q is `q`.
    pub(super) fn gated_pairs(&self, q: &Tensor) -> Result<Tensor<'_>, KError> {
        let (_, sc) = self.hybrid()?;
        let [rows, heads, hd] = *q.shape() else {
            return Err(KError::InvalidArg);
        };
        Tensor::new(&sc.qfull, 0, DType::F16, &[rows, heads, 2 * hd])
    }

    /// Q `[rows, heads, head_dim]` of a gated attention layer from its projection's pairs, with its gate kept for
    /// [`Transformer::attn_gate`]: the projection holds `[q, gate]` per head, and a gemm with a 0/1 matrix copies
    /// each half out exactly (one product of 1 per output, the rest of 0).
    pub(super) fn gated_split(&self, s: &Stream, q: &Tensor) -> Result<(), KError> {
        let (_, sc) = self.hybrid()?;
        let [rows, heads, hd] = *q.shape() else {
            return Err(KError::InvalidArg);
        };
        let pairs = self.gated_pairs(q)?.reshape(&[rows * heads, 2 * hd])?;
        let sel = |i: u64| {
            Tensor::new(
                &sc.sel,
                i * DType::F16.bytes((2 * hd * hd) as u64),
                DType::F16,
                &[hd, 2 * hd],
            )
        };
        let gate = Tensor::new(&sc.gate, 0, DType::F16, &[rows * heads, hd])?;
        ops::gemm(
            s,
            &pairs,
            &sel(0)?,
            None,
            &q.reshape(&[rows * heads, hd])?,
            1.0,
            0.0,
        )?;
        ops::gemm(s, &pairs, &sel(1)?, None, &gate, 1.0, 0.0)
    }

    /// The attention output `attn` `[rows, heads, head_dim]` times sigmoid of the gate
    /// [`Transformer::gated_split`] kept, in place.
    pub(super) fn attn_gate(&self, s: &Stream, attn: &Tensor) -> Result<(), KError> {
        let a = flat(attn)?;
        ops::sigmoid_mul(s, &a, &self.attn_gate_of(attn)?, &a)
    }

    /// The gate [`Transformer::gated_split`] kept for `attn`, as `[rows, heads * head_dim]`.
    pub(super) fn attn_gate_of(&self, attn: &Tensor) -> Result<Tensor<'_>, KError> {
        let (_, sc) = self.hybrid()?;
        Tensor::new(&sc.gate, 0, DType::F16, flat(attn)?.shape())
    }

    /// Whether Gated DeltaNet layer `l`'s norm and in-projections at `rows` rows take `fused_gdn_in`: outside check
    /// steps, its quantized projections on mmvq (an f16 alpha or beta takes gemm, which the entry replaces).
    pub(super) fn gdn_in_fusable(&self, l: &Gdn, rows: i64) -> bool {
        self.fusing(self.fused_on.gdn_in)
            && !self.check.get()
            && [l.qkv, l.z, l.alpha, l.beta]
                .iter()
                .all(|&w| w.side || self.takes_mmvq(w, rows))
    }

    /// [`Transformer::shared_ffn`] up to its down projection: the shared expert's gate and up of `h` and their
    /// silu_mul into t (`[rows, shared ffn]`), and its gate input (`[rows, 1]`), for `fused_moe_down`, with the
    /// down weight it takes.
    pub(super) fn shared_in(
        &self,
        s: &Stream,
        sh: &Shared,
        h: &Tensor,
    ) -> Result<(W, Tensor<'_>, Tensor<'_>), KError> {
        let (act, sg) = self.shared_act_in(s, sh, h)?;
        self.linear(s, sh.gate_inp, None, h, &sg)?;
        Ok((sh.down, act, sg))
    }

    /// [`Transformer::shared_in`] without the gate input: the shared expert's gate and up of `h` and their silu_mul
    /// into t, which also returns where its gate goes.
    pub(super) fn shared_act_in(
        &self,
        s: &Stream,
        sh: &Shared,
        h: &Tensor,
    ) -> Result<(Tensor<'_>, Tensor<'_>), KError> {
        let shape = [h.shape()[0], sh.gate.shape[0]];
        let g = Tensor::new(&self.sc.gate, 0, DType::F16, &shape)?;
        let u = Tensor::new(&self.sc.up, 0, DType::F16, &shape)?;
        let (act, sg) = self.shared_outs(sh, h.shape()[0])?;
        self.linear(s, sh.gate, None, h, &g)?;
        self.linear(s, sh.up, None, h, &u)?;
        ops::silu_mul(s, &g, &u, &act)?;
        Ok((act, sg))
    }

    /// Where [`Transformer::shared_in`] leaves the shared expert's activation (t) and gate for `rows` rows.
    pub(super) fn shared_outs(
        &self,
        sh: &Shared,
        rows: i64,
    ) -> Result<(Tensor<'_>, Tensor<'_>), KError> {
        let (_, hs) = self.hybrid()?;
        Ok((
            Tensor::new(&self.sc.t, 0, DType::F16, &[rows, sh.gate.shape[0]])?,
            Tensor::new(&hs.sg, 0, DType::F16, &[rows, 1])?,
        ))
    }

    /// The shared expert of `h` into `out`: its dense FFN times sigmoid of its one-column gate.
    pub(super) fn shared_ffn(
        &self,
        s: &Stream,
        sh: &Shared,
        h: &Tensor,
        out: &Tensor,
    ) -> Result<(), KError> {
        let (_, sc) = self.hybrid()?;
        self.dense_ffn(s, sh.gate, sh.up, sh.down, h, out, None)?;
        let g = Tensor::new(&sc.sg, 0, DType::F16, &[h.shape()[0], 1])?;
        self.linear(s, sh.gate_inp, None, h, &g)?;
        ops::sigmoid_mul(s, out, &g, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Arch, tiny};
    use larch_kernels::CPU;

    const SLOTS: u32 = 4;
    const ROWS: u32 = 16;

    /// A hybrid of [`SLOTS`] slots whose checks snapshot into spares, as on a backend without the
    /// tree ops.
    fn fixture(name: &str) -> (Device, Stream, Transformer) {
        fixture_folding(name, false)
    }

    /// [`fixture`] whose checks fold where `fold`.
    fn fixture_folding(name: &str, fold: bool) -> (Device, Stream, Transformer) {
        let path = std::env::temp_dir().join(format!("larch-{name}-{}.gguf", std::process::id()));
        std::fs::write(&path, tiny::gguf(Arch::Qwen35, 1)).unwrap();
        let dev = Device::open(CPU).unwrap();
        let s = Stream::new(&dev).unwrap();
        let mut model = Transformer::load(&path, &dev, &s, ROWS).unwrap();
        std::fs::remove_file(path).unwrap();
        model.alloc_state(&s, SLOTS).unwrap();
        model.set_check_fold(fold);
        model
            .alloc_check_slots(&s, Transformer::CHECK_SLOTS)
            .unwrap();
        assert_eq!(model.states.as_ref().unwrap().fold, fold);
        (dev, s, model)
    }

    /// The route's i32 table `i` (of `max_rows` each), `n` entries.
    fn table(m: &Transformer, s: &Stream, i: u64, n: usize) -> Vec<i32> {
        let mut out = vec![0i32; n];
        let at = DType::I32.bytes(i * ROWS as u64);
        s.download(&m.states.as_ref().unwrap().route, at, &mut out)
            .unwrap();
        out
    }

    /// A folding load takes no spare and checks every slot at once, trees included; one that does
    /// not fold refuses a tree. Either refuses a tree whose parents are not earlier rows.
    #[test]
    fn a_folding_load_checks_trees_without_spares() {
        let (_dev, _s, mut m) = fixture_folding("fold-spares", true);
        let st = m.states.as_ref().unwrap();
        assert_eq!((st.phys, st.free.len()), (SLOTS, 0));
        assert!(m.tree_checks());
        assert_eq!(m.check_spares_free(), None);
        for slot in 0..SLOTS {
            m.tree_check_begin(slot, 4, vec![-1, 0, 0, 1]).unwrap();
        }
        let (_dev, _s, mut chains) = fixture("fold-off");
        assert!(!chains.tree_checks());
        assert_eq!(
            chains.tree_check_begin(0, 4, vec![-1, 0, 0, 1]),
            Err(KError::Unsupported)
        );
        chains.tree_check_begin(0, 3, vec![-1, 0, 1]).unwrap();
        for bad in [vec![0, 0], vec![-1, 1], vec![-1, -1], vec![-1, 0, 2]] {
            let rows = bad.len() as u32;
            let (_dev, _s, mut m) = fixture_folding("fold-bad", true);
            assert_eq!(m.tree_check_begin(1, rows, bad), Err(KError::InvalidArg));
            assert!(m.states.as_ref().unwrap().checks.is_empty());
        }
    }

    /// A folding step writes each row's parent and each sequence's kept row: none for a check of
    /// more than one row, the last for the rest. A step without such a check, forced (a replay),
    /// writes chains that keep their last rows; eager, it does not fold.
    #[test]
    fn a_folding_step_routes_its_tree() {
        let (_dev, s, mut m) = fixture_folding("fold-route", true);
        m.tree_check_begin(0, 4, vec![-1, 0, 0, 1]).unwrap();
        m.check_begin(2, 1).unwrap();
        m.route_rows(&s, vec![1, 0, 2], &[1, 4, 1], false, 0)
            .unwrap();
        let st = m.states.as_ref().unwrap();
        assert_eq!((st.step, st.folding), (Some(false), true));
        assert_eq!(table(&m, &s, 0, 3), [1, 0, 2]);
        assert_eq!(table(&m, &s, 2, 6), [-1, -1, 0, 0, 1, -1]);
        assert_eq!(table(&m, &s, 3, 3), [0, -1, 0]);
        let c = &st.checks;
        assert_eq!(
            (c[0].row0, c[0].ran, c[1].row0, c[1].ran),
            (1, true, 5, true)
        );
        m.check_end_path(&s, 2, &[0]).unwrap();
        // Not branches of the tree: the check stays begun.
        for path in [&[][..], &[1], &[0, 3], &[0, 1, 2], &[0, 4]] {
            assert_eq!(m.check_end_path(&s, 0, path), Err(KError::InvalidArg));
        }
        m.check_end_path(&s, 0, &[0, 1, 3]).unwrap();
        assert!(m.states.as_ref().unwrap().checks.is_empty());
        m.route_rows(&s, vec![0, 1], &[2, 1], true, 0).unwrap();
        assert!(!m.states.as_ref().unwrap().folding);
        assert_eq!(table(&m, &s, 2, 3), [-1, 0, -1]);
        assert_eq!(table(&m, &s, 3, 2), [1, 0]);
    }

    /// A row snapshot writes its slot into the snapshot table at its sequence's row, on a folding
    /// load too (whose plain steps route nothing else), once; one that names a slot of the step,
    /// a row past its chunk, a sequence not in it, another's row or slot, or comes beside a begun
    /// check is refused.
    #[test]
    fn a_row_snapshot_routes_its_row() {
        for fold in [false, true] {
            let (_dev, s, mut m) = fixture_folding(if fold { "rs-fold" } else { "rs" }, fold);
            assert!(m.row_snapshots());
            m.snapshot_row(1, 2, 3).unwrap();
            m.route_rows(&s, vec![0, 1], &[1, 5], false, 0).unwrap();
            let st = m.states.as_ref().unwrap();
            assert_eq!((st.step, st.folding), (Some(true), false), "{fold}");
            assert!(st.row_snaps.is_empty());
            assert_eq!(table(&m, &s, 1, 6), [-1, -1, -1, 3, -1, -1], "{fold}");
            for (slot, row, into) in [(1, 5, 3), (2, 0, 3), (1, 0, 0)] {
                m.snapshot_row(slot, row, into).unwrap();
                let r = m.route_rows(&s, vec![0, 1], &[1, 5], false, 0);
                assert_eq!(r, Err(KError::InvalidArg), "{fold} {slot} {row} {into}");
            }
            for (row, into) in [(2, 2), (1, 3)] {
                m.snapshot_row(1, 2, 3).unwrap();
                m.snapshot_row(1, row, into).unwrap();
                let r = m.route_rows(&s, vec![0, 1], &[1, 5], false, 0);
                assert_eq!(
                    r,
                    Err(KError::InvalidArg),
                    "{fold}: one row or one slot, twice"
                );
            }
            assert_eq!(m.snapshot_row(1, 0, 1), Err(KError::InvalidArg));
            m.check_begin(0, 1).unwrap();
            m.snapshot_row(1, 0, 3).unwrap();
            let r = m.route_rows(&s, vec![0, 1], &[1, 5], false, 0);
            assert_eq!(r, Err(KError::InvalidArg), "beside a check");
        }
    }

    /// What a routing left: the map, the spares free, a begun check's `ran`, the step's routing
    /// and the two tables, read back from the device.
    type Routed = (
        Vec<u32>,
        Vec<u32>,
        Option<bool>,
        Option<bool>,
        Vec<i32>,
        Vec<i32>,
    );

    fn route(m: &mut Transformer, s: &Stream, slots: &[i32], lens: &[i32], force: bool) -> Routed {
        m.route_rows(s, slots.to_vec(), lens, force, 0).unwrap();
        let st = m.states.as_ref().unwrap();
        let (mut table, mut snaps) = (
            vec![0i32; slots.len()],
            vec![0i32; lens.iter().sum::<i32>() as usize],
        );
        s.download(&st.route, 0, &mut table).unwrap();
        let at = DType::I32.bytes(ROWS as u64);
        s.download(&st.route, at, &mut snaps).unwrap();
        let ran = st.checks.first().map(|c| c.ran);
        (st.map.clone(), st.free.clone(), ran, st.step, table, snaps)
    }

    /// A check of `slot` run and rewound to its first of `rows` rows: the slot then lives in the
    /// spare that holds it.
    fn rewind(m: &mut Transformer, s: &Stream, slot: u32, rows: u32) {
        m.check_begin(slot, rows).unwrap();
        m.route_rows(s, vec![slot as i32], &[rows as i32], true, 0)
            .unwrap();
        m.check_end(s, slot, 1).unwrap();
    }

    /// A replay's routing is the eager step's: the same map, spares, `ran` and tables whether the
    /// slots stay home, a check runs, a slot moves home or a padding row moves a free slot home.
    /// Forced, the snapshot table is written (-1 where none) even when nothing snapshots.
    #[test]
    fn forced_and_eager_routing_agree() {
        // (slots, lens, the setup): identity, a check beside a decode row, a moved live slot, and
        // a padding row (slot 2, unheld) over a moved free slot.
        type Setup = fn(&mut Transformer, &Stream);
        let check: Setup = |m, _| m.check_begin(0, 3).unwrap();
        let moved: Setup = |m, s| rewind(m, s, 0, 3);
        let free: Setup = |m, s| rewind(m, s, 2, 3);
        let scenarios: [(&[i32], &[i32], Setup); 4] = [
            (&[1, 0], &[1, 1], |_, _| ()),
            (&[1, 0], &[1, 3], check),
            (&[0, 1], &[1, 1], moved),
            (&[0, 1, 2], &[1, 1, 1], free),
        ];
        for (i, (slots, lens, setup)) in scenarios.into_iter().enumerate() {
            let run = |force| {
                let (_dev, s, mut m) = fixture(&format!("route-{i}-{force}"));
                setup(&mut m, &s);
                route(&mut m, &s, slots, lens, force)
            };
            let (eager, forced) = (run(false), run(true));
            assert_eq!(forced.0, eager.0, "map {i}");
            assert_eq!(forced.1, eager.1, "free {i}");
            assert_eq!(forced.2, eager.2, "ran {i}");
            assert_eq!(forced.3, eager.3, "step {i}");
            assert_eq!(forced.4, eager.4, "table {i}");
            if eager.3 == Some(true) {
                assert_eq!(forced.5, eager.5, "snaps {i}");
            } else {
                assert!(forced.5.iter().all(|&s| s == -1), "{i}: {:?}", forced.5);
            }
        }
        // The tables spelled out once: a check's one snapshot, of its first row; its slot rewound
        // to that row and moved home; then a check that keeps two rows replays them home.
        let (_dev, s, mut m) = fixture("route-moved");
        m.check_begin(0, 3).unwrap();
        let (map, free, ran, step, table, snaps) = route(&mut m, &s, &[1, 0], &[1, 3], true);
        assert_eq!(table, [1, 0]);
        assert_eq!(
            [snaps[0], snaps[2], snaps[3]],
            [-1; 3],
            "the first row's alone"
        );
        let spare = snaps[1] as u32;
        assert!(spare >= SLOTS && !free.contains(&spare));
        assert_eq!(
            (map, ran, step),
            ((0..SLOTS).collect(), Some(true), Some(true))
        );
        m.check_end(&s, 0, 1).unwrap();
        let (map, free, _, _, table, snaps) = route(&mut m, &s, &[0, 1], &[1, 1], true);
        assert_eq!(
            table,
            [spare as i32, 1],
            "the moved slot runs where it lives"
        );
        assert_eq!(snaps, [0, -1], "and snapshots home");
        assert_eq!(map, (0..SLOTS).collect::<Vec<_>>());
        assert!(free.contains(&spare));
        m.check_begin(0, 3).unwrap();
        route(&mut m, &s, &[0], &[3], true);
        m.check_end(&s, 0, 2).unwrap();
        let st = m.states.as_ref().unwrap();
        assert_eq!(st.map, (0..SLOTS).collect::<Vec<_>>(), "replayed home");
        assert_eq!(st.free.len() as u32, Transformer::CHECK_SLOTS);
    }

    /// A check past [`Transformer::CHECK_ROWS`] rows, or one beside checks that took every spare,
    /// is refused and takes nothing; a sequence in a spare checks without one.
    #[test]
    fn a_check_takes_one_spare_at_most() {
        let (_dev, s, mut m) = fixture("check-spares");
        let rows = Transformer::CHECK_ROWS;
        assert_eq!(m.check_begin(0, rows + 1), Err(KError::Unsupported));
        rewind(&mut m, &s, 0, 3);
        let spares = Transformer::CHECK_SLOTS - 1;
        assert_eq!(m.states.as_ref().unwrap().spares_free(), spares);
        for slot in 1..=spares.min(SLOTS - 1) {
            m.check_begin(slot, rows).unwrap();
        }
        m.check_begin(0, rows).unwrap();
        let st = m.states.as_ref().unwrap();
        assert_eq!(st.spares_free(), spares - spares.min(SLOTS - 1));
    }

    /// A step that snapshots leaves its table behind; the next forced routing clears it, so a
    /// replay that takes no snapshot writes none.
    #[test]
    fn a_forced_routing_clears_earlier_snapshots() {
        let (_dev, s, mut m) = fixture("route-clear");
        m.check_begin(0, 3).unwrap();
        let (.., snaps) = route(&mut m, &s, &[0], &[3], true);
        assert!(snaps[0] >= SLOTS as i32);
        m.check_end(&s, 0, 3).unwrap();
        let (.., snaps) = route(&mut m, &s, &[0], &[3], true);
        assert_eq!(snaps, [-1, -1, -1]);
    }

    /// A step's replays batch in row order: one after a rerun whose kept row snapshots into its
    /// home slot joins it, that rerun's sequence running on over the rows between them into its
    /// freed spare; one after a rerun that lives on where it runs starts a new batch.
    #[test]
    fn replays_batch_behind_a_freed_spare() {
        let r = |at, into, from, n| Rerun { at, into, from, n };
        // Kept rows of checks at rows 4, 12 and 20; the second ran in a spare and replays home.
        let got = batches(vec![
            r(1, None, 13, 1),
            r(5, Some(0), 5, 2),
            r(6, Some(2), 21, 2),
        ]);
        let first = Batch {
            from: 5,
            slots: vec![5, 1],
            lens: vec![8, 1],
            snaps: vec![-1, 0, -1, -1, -1, -1, -1, -1, -1],
        };
        let second = Batch {
            from: 21,
            slots: vec![6],
            lens: vec![2],
            snaps: vec![-1, 2],
        };
        assert_eq!(got, [first, second]);
        // A sequence runs on over a check's rows at most: past them, the next rerun starts a batch.
        let apart = batches(vec![r(5, Some(0), 5, 2), r(6, Some(2), 14, 2)]);
        assert_eq!(apart.iter().map(|b| b.from).collect::<Vec<_>>(), [5, 14]);
        let joined = batches(vec![r(5, Some(0), 5, 2), r(6, Some(2), 13, 2)]);
        assert_eq!((joined.len(), &joined[0].lens[..]), (1, &[8, 2][..]));
        // Batched, two checks' end queues their replays, which the next routing runs.
        let (_dev, s, mut m) = fixture("batched");
        m.set_batch_replays(true);
        m.check_begin(0, 3).unwrap();
        m.check_begin(1, 4).unwrap();
        route(&mut m, &s, &[0, 1], &[3, 4], true);
        m.check_end(&s, 0, 2).unwrap();
        m.check_end(&s, 1, 3).unwrap();
        let queued = |m: &Transformer| m.states.as_ref().unwrap().queued.borrow().len();
        assert_eq!(queued(&m), 2);
        route(&mut m, &s, &[0, 1], &[1, 1], true);
        assert_eq!(queued(&m), 0);
    }

    /// Batched, a folding load's check ends queue their folds, which the next routing runs.
    #[test]
    fn folds_queue_until_the_next_routing() {
        let (_dev, s, mut m) = fixture_folding("batched-folds", true);
        m.set_batch_replays(true);
        m.check_begin(0, 3).unwrap();
        m.check_begin(1, 4).unwrap();
        route(&mut m, &s, &[0, 1], &[3, 4], true);
        m.check_end(&s, 0, 2).unwrap();
        m.check_end(&s, 1, 3).unwrap();
        let folds = |m: &Transformer| m.states.as_ref().unwrap().folds.borrow().len();
        assert_eq!(folds(&m), 2);
        route(&mut m, &s, &[0, 1], &[1, 1], true);
        assert_eq!(folds(&m), 0);
    }

    /// Late, a folding load's check ends queue their folds past the step's end; the next routed
    /// check step takes those of the sequences it holds as pending rows (each sequence's count, then
    /// its kept branch's rows in the record's other half, in order) and runs the rest before it. A step
    /// without a check of more than one row takes none.
    #[test]
    fn late_folds_route_as_pending_rows() {
        let (_dev, s, mut m) = fixture_folding("late-folds", true);
        m.set_late_folds(true);
        m.alloc_check_slots(&s, Transformer::CHECK_SLOTS).unwrap();
        let st = m.states.as_ref().unwrap();
        assert!(st.late);
        assert_eq!(st.replay.as_ref().unwrap().rows, 2 * REPLAY_ROWS);
        let folds = |m: &Transformer| m.states.as_ref().unwrap().folds.borrow().len();
        let pending = |m: &Transformer| m.states.as_ref().unwrap().pending;
        // A step's checks, in half 0; then the next step writes half 1.
        let ends = |m: &mut Transformer, half: u32| {
            m.check_begin(0, 3).unwrap();
            m.tree_check_begin(1, 4, vec![-1, 0, 0, 2]).unwrap();
            m.states.as_mut().unwrap().half = half;
            route(m, &s, &[0, 1], &[3, 4], false);
            m.check_end(&s, 0, 2).unwrap();
            m.check_end_path(&s, 1, &[0, 2, 3]).unwrap();
            m.settle_step(&s).unwrap();
            assert_eq!(folds(m), 2, "late folds stay queued past the step");
            m.states.as_mut().unwrap().half = 1 - half;
        };
        ends(&mut m, 0);
        m.check_begin(0, 2).unwrap();
        route(&mut m, &s, &[2, 0, 1], &[1, 2, 1], false);
        assert_eq!((folds(&m), pending(&m)), (0, Some(5)));
        assert_eq!(table(&m, &s, 4, 3), [0, 2, 3]);
        assert_eq!(table(&m, &s, 5, 5), [0, 1, 3, 5, 6]);
        let st = m.states.as_ref().unwrap();
        assert_eq!(st.checks[0].row0 as i64, REPLAY_ROWS + 1);
        m.check_end(&s, 0, 2).unwrap();
        m.settle(&s).unwrap();
        assert_eq!(folds(&m), 0);
        // Now from half 1: slot 1 sits the next step out, so its fold runs before the step.
        ends(&mut m, 1);
        m.check_begin(0, 2).unwrap();
        route(&mut m, &s, &[0, 2], &[2, 1], false);
        assert_eq!((folds(&m), pending(&m)), (0, Some(2)));
        assert_eq!(table(&m, &s, 4, 2), [2, 0]);
        assert_eq!(
            table(&m, &s, 5, 2),
            [0, 1],
            "rows from the other half's first"
        );
        m.check_end(&s, 0, 1).unwrap();
        m.settle(&s).unwrap();
        // A step of one-row checks and decodes takes none.
        ends(&mut m, 0);
        m.check_begin(0, 1).unwrap();
        route(&mut m, &s, &[0, 1], &[1, 1], false);
        assert_eq!((folds(&m), pending(&m)), (0, None));
        m.check_end(&s, 0, 1).unwrap();
        // A graph's route table settles them all first, as without late folds.
        ends(&mut m, 1);
        m.check_begin(0, 2).unwrap();
        route(&mut m, &s, &[0, 1], &[2, 1], true);
        assert_eq!((folds(&m), pending(&m)), (0, None));
        m.check_end(&s, 0, 1).unwrap();
        m.settle(&s).unwrap();
        // A step with a row snapshot has no check: it runs them all before itself and routes
        // unfolded, its snapshot in the table.
        ends(&mut m, 0);
        m.snapshot_row(1, 1, 3).unwrap();
        let (.., step, _, snaps) = route(&mut m, &s, &[0, 1], &[1, 2], false);
        assert_eq!((folds(&m), step, snaps), (0, Some(true), vec![-1, -1, 3]));
        assert!(m.states.as_ref().unwrap().taken.borrow().is_empty());
    }

    /// Before each step the engine sends every slot that sits it out home (`copy_state` onto
    /// itself). A folding load's slots all live home, so that moves nothing and leaves a late
    /// load's folds queued for the next check step; a copy into another slot still runs them first.
    #[test]
    fn a_home_slot_onto_itself_keeps_late_folds_queued() {
        let (_dev, s, mut m) = fixture_folding("late-home", true);
        m.set_late_folds(true);
        m.alloc_check_slots(&s, Transformer::CHECK_SLOTS).unwrap();
        let folds = |m: &Transformer| m.states.as_ref().unwrap().folds.borrow().len();
        // A check step of slots 0 and 1 in half 0, while slot 2 sits it out.
        let step = |m: &mut Transformer, half: u32| {
            m.states.as_mut().unwrap().half = half;
            m.check_begin(0, 3).unwrap();
            route(m, &s, &[0, 1], &[3, 1], false);
            m.check_end(&s, 0, 2).unwrap();
            m.settle_step(&s).unwrap();
            assert_eq!(folds(m), 1);
        };
        step(&mut m, 0);
        m.copy_slot(&s, 2, 2).unwrap();
        assert_eq!(
            folds(&m),
            1,
            "a slot that lives home moves nothing and runs no fold"
        );
        // The next check step of slot 0 takes the fold as its pending rows.
        m.states.as_mut().unwrap().half = 1;
        m.check_begin(0, 2).unwrap();
        route(&mut m, &s, &[0, 1], &[2, 1], false);
        assert_eq!(
            (folds(&m), m.states.as_ref().unwrap().pending),
            (0, Some(2))
        );
        m.check_end(&s, 0, 1).unwrap();
        m.settle(&s).unwrap();
        assert_eq!(folds(&m), 0);
        // A copy into another slot reads the state its fold writes: the fold runs first.
        step(&mut m, 0);
        m.copy_slot(&s, 0, 2).unwrap();
        assert_eq!(folds(&m), 0);
    }

    /// What the eager step refuses, a replay refuses before anything moves.
    #[test]
    fn route_rows_refuses_what_route_state_does() {
        let (m_dev, s, mut m) = fixture("route-bad");
        let bad = KError::InvalidArg;
        assert_eq!(m.route_rows(&s, vec![0], &[1, 1], true, 0), Err(bad));
        assert_eq!(
            m.route_rows(&s, vec![SLOTS as i32], &[1], true, 0),
            Err(bad)
        );
        assert_eq!(m.route_rows(&s, vec![0], &[-1], true, 0), Err(bad));
        m.check_begin(0, 3).unwrap();
        assert_eq!(
            m.route_rows(&s, vec![0], &[2], true, 0),
            Err(bad),
            "not the check's rows"
        );
        let st = m.states.as_ref().unwrap();
        assert!(!st.checks[0].ran);
        let path = std::env::temp_dir().join(format!("larch-route-d-{}.gguf", std::process::id()));
        std::fs::write(&path, tiny::gguf(Arch::Qwen3, 1)).unwrap();
        let mut dense = Transformer::load(&path, &m_dev, &s, ROWS).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(dense.route_table(&s, &[0], &[1]), Err(KError::Unsupported));
    }
}
