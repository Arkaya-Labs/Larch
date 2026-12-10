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
use crate::StateBatch;
use crate::gguf::Value;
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

/// A routed step's tensors of [`Route`] but its row counts, which the batch holds.
type StepRoute<'a> = Result<
    Option<(
        Tensor<'a>,
        Option<Tensor<'a>>,
        Option<(Tensor<'a>, Tensor<'a>)>,
    )>,
    KError,
>;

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
    /// every replay.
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
    /// The folds a folding [`Transformer::check_end_path`] queued (`LARCH_GDN_BATCH_REPLAY`), which
    /// [`Transformer::settle`] runs with them ([`Transformer::fold_batches`]).
    folds: std::cell::RefCell<Vec<Fold>>,
    /// The next step's row snapshots ([`Transformer::snapshot_row`]): (live slot, row of its
    /// chunk, slot), each leaving the state as of that row in that slot too.
    row_snaps: Vec<(u32, u32, u32)>,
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
/// tables of `REPLAY_ROWS`, indexed by the record's rows: each replay's physical slots and row counts
/// (at its first row), its snapshot table or, folding, its rows' parents, and its kept row (at its
/// first row). [`Transformer::check_end`] replays a check's kept rows from it.
struct Replay {
    buf: Buffer,
}

impl Replay {
    fn layer_bytes(h: &Hybrid) -> u64 {
        let (ch, vh) = (h.channels(), i64::from(h.v_heads));
        let b = DType::F16.bytes((REPLAY_ROWS * ch) as u64)
            + 2 * DType::F32.bytes((REPLAY_ROWS * vh) as u64);
        b.next_multiple_of(256)
    }

    /// Where the i32 tables start, past every layer's inputs.
    fn args_at(h: &Hybrid) -> u64 {
        Self::layer_bytes(h) * u64::from(h.gdn_layers())
    }

    /// The device bytes of a load's record.
    fn bytes(h: &Hybrid) -> u64 {
        Self::args_at(h) + DType::I32.bytes(4 * REPLAY_ROWS as u64)
    }

    /// Where Qwen 4's n-gram conv inputs (`[REPLAY_ROWS, hc d]` f16) start, past the tables.
    fn ple_at(h: &Hybrid) -> u64 {
        Self::bytes(h).next_multiple_of(256)
    }

    /// Layer `layer`'s conv input, alpha and beta at rows `from..from + n` of the record.
    fn rows(&self, h: &Hybrid, layer: u32, from: i64, n: i64) -> Result<[Tensor<'_>; 3], KError> {
        let (ch, vh) = (h.channels(), i64::from(h.v_heads));
        let base = u64::from(layer) * Self::layer_bytes(h);
        let alpha = base + DType::F16.bytes((REPLAY_ROWS * ch) as u64);
        let beta = alpha + DType::F32.bytes((REPLAY_ROWS * vh) as u64);
        let row = |at: u64| at + DType::F32.bytes((from * vh) as u64);
        let qkv = base + DType::F16.bytes((from * ch) as u64);
        Ok([
            Tensor::new(&self.buf, qkv, DType::F16, &[n, ch])?,
            Tensor::new(&self.buf, row(alpha), DType::F32, &[n, vh])?,
            Tensor::new(&self.buf, row(beta), DType::F32, &[n, vh])?,
        ])
    }

    /// Byte `i` of the i32 tables.
    fn arg(h: &Hybrid, i: i64) -> u64 {
        Self::args_at(h) + DType::I32.bytes(i as u64)
    }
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

/// LARCH_REPLAY_STATE_ONLY=0: a check's replay on Metal runs `fused_gdn` whole, its gated norm written to a
/// scratch nobody reads, as before, for A/B timing; by default it runs the entry's conv and delta rule only, one
/// dispatch fewer a Gated DeltaNet layer a replay (30 on the 35B), the same state bytes.
fn replay_state_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_REPLAY_STATE_ONLY").map_or(true, |v| v != "0"))
}

impl States {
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
    /// Where the load's checks `fold` ([`crate::checks_fold`]) a model without Qwen 4's n-gram conv
    /// takes no spare, only the record (8 spares are ~563 MB on the 35B hybrid MoE).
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
        let (conv, ssm) = h.slot_bytes();
        // Qwen 4's n-gram conv: its spares' history, and its inputs in the record past the layers'.
        let ple = qwen4::Qwen4::check_bytes(g, c, spares, REPLAY_ROWS as u64)?;
        let record = match ple {
            0 if fold => return Ok(Replay::bytes(&h)),
            0 => Replay::bytes(&h),
            _ => Replay::ple_at(&h),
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
        let route = DType::I32.bytes(4 * u64::from(rows));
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
        self.alloc_slots(s, slots, 0, false)
    }

    /// [`Model::alloc_checks`]: the state again, zeroed, with its checks' record and `spares`
    /// spares, at most [`Transformer::CHECK_SLOTS`] (none for 0 spares). Where checks fold
    /// ([`States::fold`]: the backend has the tree ops, the model has no Qwen 4 n-gram conv and
    /// [`Transformer::set_check_fold`] left folding on) it takes no spare.
    pub(super) fn alloc_check_slots(&mut self, s: &Stream, spares: u32) -> Result<(), LoadError> {
        let Some(slots) = self.states.as_ref().map(States::slots) else {
            return Ok(());
        };
        let spares = spares.min(Transformer::CHECK_SLOTS);
        let fold = spares > 0
            && self.fold_checks
            && self.ple_wide().is_none()
            && self.probe_fold(s).is_ok();
        self.alloc_slots(s, slots, if fold { 0 } else { spares }, spares > 0)?;
        if let Some(st) = &mut self.states {
            st.fold = fold;
        }
        Ok(())
    }

    /// Whether [`Model::alloc_checks`] folds a hybrid's checks where it can (`LARCH_CHECK_FOLD`; unset, on
    /// except on Metal); off, they snapshot into spares as on a backend without the tree ops.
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

    fn alloc_slots(
        &mut self,
        s: &Stream,
        slots: u32,
        spares: u32,
        record: bool,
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
            Some(wide) => Replay::ple_at(h) + DType::F16.bytes((REPLAY_ROWS * wide) as u64),
            None => Replay::bytes(h),
        };
        let replay = match record {
            false => None,
            true => Some(Replay {
                buf: alloc(record_bytes)?,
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
            slots,
            phys,
            map: (0..slots).collect(),
            free: (slots..phys).collect(),
            checks: Vec::new(),
            replay,
            route: alloc(DType::I32.bytes(4 * self.max_rows as u64))?,
            step: None,
            fold: false,
            folding: false,
            queued: Default::default(),
            folds: Default::default(),
            row_snaps: Vec::new(),
        };
        self.states = Some(st);
        for slot in 0..slots {
            self.zero_slot(s, slot).map_err(backend)?;
        }
        Ok(())
    }

    /// [`Model::grow_state`]: the most sequence slots up to `want` whose new buffers fit `room`
    /// beside the old ones, every slot's state, snapshot and spare kept; the slots it now holds.
    /// `InvalidArg` while a check is begun.
    // ponytail: old and new buffers coexist (no data lost on an OOM), so a grow needs room for the
    // whole new state; download, free and upload when a 5th chat waits beside room for one slot.
    pub(super) fn grow_slots(&mut self, s: &Stream, want: u32, room: u64) -> Result<u32, KError> {
        self.settle(s)?;
        let pc = self.ple_slot_bytes();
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
        let slots = u64::from(want).min(fit.saturating_sub(u64::from(spares))) as u32;
        if slots <= st.slots {
            return Ok(st.slots);
        }
        let (old, grow) = (st.slots, slots - st.slots);
        let phys = st.phys + grow;
        let dev = s.device();
        let (new, new_links) = state_buffers(
            dev,
            conv * layers * u64::from(phys),
            ssm * layers * u64::from(phys),
        )?;
        let new_ple = match &st.ple {
            Some(_) => Some(Buffer::alloc(dev, (pc * u64::from(phys)).max(1))?),
            None => None,
        };
        // Spares move up past the new slots; the sequences' own stay where they are.
        let mut host = vec![0u8; (conv.max(ssm).max(pc) * u64::from(st.phys)) as usize];
        let mut parts = vec![
            (&st.conv, &new[0], conv, layers),
            (&st.ssm, &new[1], ssm, layers),
        ];
        if let (Some(c), Some(nc)) = (&st.ple, &new_ple) {
            parts.push((c, nc, pc, 1));
        }
        for (from, to, n, layers) in parts {
            for layer in 0..layers {
                let host = &mut host[..(n * u64::from(st.phys)) as usize];
                s.download(from, layer * u64::from(st.phys) * n, host)?;
                let (own, spare) = host.split_at((n * u64::from(old)) as usize);
                let base = layer * u64::from(phys);
                s.upload(to, base * n, own)?;
                if !spare.is_empty() {
                    s.upload(to, (base + u64::from(slots)) * n, spare)?;
                }
            }
        }
        let [conv_buf, ssm_buf] = new;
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
        Ok(slots)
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
    /// a slot that lives in a spare home and frees the spare.
    // ponytail: through the host (the ABI has no device copy); 64 MB a slot on the 35B. Add a copy
    // op when a profile shows it beside the prefill it saves.
    pub fn copy_slot(&mut self, s: &Stream, from: u32, to: u32) -> Result<(), KError> {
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
        // Batched, the step's other checks' folds join this one at the next settle.
        if self.batch_replays {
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
                .any(|f| f.parents.is_empty() || end(f) > REPLAY_ROWS)
        {
            return Err(KError::InvalidArg);
        }
        let i32s = |i: i64, len: i64| Tensor::new(&rec.buf, Replay::arg(hy, i), DType::I32, &[len]);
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
            s.upload(&rec.buf, Replay::arg(hy, from), &slots)?;
            s.upload(&rec.buf, Replay::arg(hy, REPLAY_ROWS + from), &lens)?;
            s.upload(&rec.buf, Replay::arg(hy, 2 * REPLAY_ROWS + from), &parents)?;
            s.upload(&rec.buf, Replay::arg(hy, 3 * REPLAY_ROWS + from), &keeps)?;
            let tree = (
                &i32s(2 * REPLAY_ROWS + from, n)?,
                &i32s(3 * REPLAY_ROWS + from, seqs)?,
            );
            let (slots, lens) = (&i32s(from, seqs)?, &i32s(REPLAY_ROWS + from, seqs)?);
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
        if n == 0 || from + n > REPLAY_ROWS {
            return Err(KError::InvalidArg);
        }
        let i32s = |i: i64, len: i64| Tensor::new(&rec.buf, Replay::arg(hy, i), DType::I32, &[len]);
        s.upload(&rec.buf, Replay::arg(hy, from), &[at as i32])?;
        s.upload(&rec.buf, Replay::arg(hy, REPLAY_ROWS + from), &[n as i32])?;
        s.upload(&rec.buf, Replay::arg(hy, 2 * REPLAY_ROWS + from), parents)?;
        s.upload(
            &rec.buf,
            Replay::arg(hy, 3 * REPLAY_ROWS + from),
            &[keep as i32],
        )?;
        let tree = (
            &i32s(2 * REPLAY_ROWS + from, n)?,
            &i32s(3 * REPLAY_ROWS + from, 1)?,
        );
        let (slots, lens) = (&i32s(from, 1)?, &i32s(REPLAY_ROWS + from, 1)?);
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
        if !apart || reruns.iter().any(|r| r.n == 0 || end(r) > REPLAY_ROWS) {
            return Err(KError::InvalidArg);
        }
        let i32s = |i: i64, len: i64| Tensor::new(&rec.buf, Replay::arg(hy, i), DType::I32, &[len]);
        // Each batch's tables at its first row: batches hold rows apart, so their tables are apart.
        for b in batches(reruns) {
            let (from, seqs) = (i64::from(b.from), b.slots.len() as i64);
            let n = b.snaps.len() as i64;
            s.upload(&rec.buf, Replay::arg(hy, from), &b.slots)?;
            s.upload(&rec.buf, Replay::arg(hy, REPLAY_ROWS + from), &b.lens)?;
            let snaps = match b.snaps.iter().any(|&p| p >= 0) {
                true => {
                    s.upload(&rec.buf, Replay::arg(hy, 2 * REPLAY_ROWS + from), &b.snaps)?;
                    Some(i32s(2 * REPLAY_ROWS + from, n)?)
                }
                false => None,
            };
            let (slots, lens) = (&i32s(from, seqs)?, &i32s(REPLAY_ROWS + from, seqs)?);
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
                self.gdn_core(s, l, &gs, ins, &z, route, &conv, &o, &gated, true)?;
            }
        }
        self.ple_replay(s, from, n, route)
    }

    /// Whether [`Transformer::snapshot_row`] can take a row snapshot inside a step: recurrent state
    /// without Qwen 4's n-gram conv, whose state no snapshot table covers.
    pub(super) fn row_snapshots(&self) -> bool {
        self.states.as_ref().is_some_and(|st| st.ple.is_none())
    }

    /// Before the next step: live `slot`'s sequence also leaves its state as of row `row` of its
    /// chunk in `into`, a slot of its own outside that step (the snapshot table every Gated
    /// DeltaNet op takes, as a check's first row or a moved slot's return home does). The step
    /// refuses it (`InvalidArg`) where `slot` does not run, its chunk is shorter, `into` runs or
    /// lives in a spare, or a check is begun.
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
    pub(super) fn route_state(&mut self, s: &Stream, b: &StateBatch) -> Result<(), KError> {
        // Before the step's first op, which may write the record the queued replays read.
        self.settle(s)?;
        let Some(st) = &mut self.states else {
            return Ok(());
        };
        (st.step, st.folding) = (None, false);
        if s.capturing() {
            // A capture's table is written before each replay, from no request's rows.
            if !std::mem::take(&mut st.row_snaps).is_empty() {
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
        if st.checks.is_empty() && !moved && st.row_snaps.is_empty() {
            return Ok(());
        }
        let n = b.slots.shape()[0];
        if b.slots.shape() != [n] || b.q_lens.shape() != [n] {
            return Err(KError::InvalidArg);
        }
        let (mut slots, mut lens) = (vec![0i32; n as usize], vec![0i32; n as usize]);
        s.download(b.slots.buffer(), b.slots.offset(), &mut slots)?;
        s.download(b.q_lens.buffer(), b.q_lens.offset(), &mut lens)?;
        self.route_rows(s, slots, &lens, false)
    }

    /// Writes each sequence's physical slot, each check's first-row snapshot and, for a moved slot
    /// in a step that is not its check, a snapshot of its last row into its own slot, where it
    /// lives again after the step. `force` writes the snapshot slots even when none is taken: a replay
    /// reads them whatever the step is, and a step before it may have left some. Folding
    /// ([`States::fold`]), a step with a check of more than one row writes each row's parent and
    /// each sequence's kept row instead (none for such a check, the last for the others), as
    /// `force` does for any step.
    pub(super) fn route_rows(
        &mut self,
        s: &Stream,
        mut slots: Vec<i32>,
        lens: &[i32],
        force: bool,
    ) -> Result<(), KError> {
        // Before a graph's launch ([`Model::route_table`]), as before an eager step.
        self.settle(s)?;
        let cap = self.max_rows;
        let Some(st) = &mut self.states else {
            return Err(KError::Unsupported);
        };
        if slots.len() != lens.len() || slots.len() as i64 > cap {
            return Err(KError::InvalidArg);
        }
        let rows: i64 = lens.iter().map(|&l| i64::from(l)).sum();
        let ours = |c: &Check| {
            let at = slots.iter().position(|&s| s == c.slot as i32);
            !c.ran && at.is_some_and(|i| lens[i] == c.rows as i32)
        };
        let valid = slots.iter().all(|&s| s >= 0 && (s as u32) < st.slots)
            && lens.iter().all(|&l| l >= 0)
            && rows <= cap
            && st.checks.iter().all(ours)
            && (rows <= REPLAY_ROWS || st.checks.iter().all(|c| c.rows == 1));
        if !valid {
            return Err(KError::InvalidArg);
        }
        // Row snapshots name a sequence of this step, a row of its chunk and a slot that lives
        // home, outside the step's own slots; none in a step that checks.
        let row_snaps = std::mem::take(&mut st.row_snaps);
        let snap_ok = |&(slot, row, into): &(u32, u32, u32)| {
            let at = slots.iter().position(|&s| s == slot as i32);
            at.is_some_and(|i| (row as i64) < i64::from(lens[i]))
                && into < st.slots
                && st.map[into as usize] == into
                && !slots.contains(&(into as i32))
                && st.checks.is_empty()
        };
        if !row_snaps.iter().all(snap_ok) {
            return Err(KError::InvalidArg);
        }
        if st.fold && row_snaps.is_empty() {
            return Self::fold_route(s, st, &slots, lens, cap, force);
        }
        let mut snaps = vec![-1i32; rows as usize];
        let (mut first, mut snapped) = (0, false);
        for (slot, &len) in slots.iter_mut().zip(lens) {
            let (l, len) = (*slot as u32, len as usize);
            let p = st.map[l as usize];
            for &(_, row, into) in row_snaps.iter().filter(|r| r.0 == l) {
                snaps[first + row as usize] = into as i32;
                snapped = true;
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
                _ if p != l && len > 0 => {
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

    /// [`Transformer::route_rows`] of a folding load, whose slots all live home: a step with a
    /// check of more than one row folds, its route holding each row's parent and each sequence's
    /// kept row. Others route as they are.
    fn fold_route(
        s: &Stream,
        st: &mut States,
        slots: &[i32],
        lens: &[i32],
        cap: i64,
        force: bool,
    ) -> Result<(), KError> {
        let folding = st.checks.iter().any(|c| c.rows > 1);
        let (mut parents, mut keeps) = (Vec::new(), Vec::with_capacity(slots.len()));
        for (&slot, &len) in slots.iter().zip(lens) {
            let check = st.checks.iter_mut().find(|c| c.slot == slot as u32);
            let kept = match check {
                Some(c) => {
                    c.row0 = parents.len() as u32;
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
        }
        let at = |i: u64| DType::I32.bytes(i * cap as u64);
        s.upload(&st.route, 0, slots)?;
        if folding || force {
            s.upload(&st.route, at(2), &parents)?;
            s.upload(&st.route, at(3), &keeps)?;
        }
        (st.step, st.folding) = (Some(false), folding);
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
        // A guessing load's layer inputs land in its record, for a check's rewind to replay.
        let [qkv, alpha, beta] = match &st.replay {
            Some(rec) if rows <= REPLAY_ROWS => rec.rows(hy, l.layer, 0, rows)?,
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
        let gs = gdn_state(hy, st);
        let lens = &b.q_lens;
        let routed = self.state_route(st, b, rows)?;
        let route = match &routed {
            Some((sl, sn, tree)) => (sl, lens, sn.as_ref(), tree.as_ref().map(|(p, k)| (p, k))),
            None => (&b.slots, lens, None, None),
        };
        let ins = [&qkv, &alpha, &beta];
        if self.gdn_core(s, l, &gs, ins, &z, route, &conv, &o, &gated, false)? {
            return self.gdn_out(s, l, &gated, out, resid);
        }
        // llama.cpp's build_norm_gated: RMS norm per v head, times silu(z); Qwen 4's sigmoid(z).
        ops::qk_norm(s, &o, &self.t(l.norm)?, eps)?;
        match self.cfg.arch {
            Arch::Qwen4 => ops::sigmoid_mul(s, &flat(&o)?, &z, &gated)?,
            _ => ops::silu_mul(s, &z, &flat(&o)?, &gated)?,
        }
        self.gdn_out(s, l, &gated, out, resid)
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
        Ok(Some((i32s(0, seqs)?, snaps, tree)))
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
    /// up to `REPLAY_ROWS` rows writes in place of the scratch; None without a record.
    pub(super) fn ple_record(&self, from: i64, n: i64) -> Result<Option<Tensor<'_>>, KError> {
        let (Some(wide), Some(st)) = (self.ple_wide(), self.states.as_ref()) else {
            return Ok(None);
        };
        let (Some(rec), Some(hy)) = (&st.replay, &self.hybrid) else {
            return Ok(None);
        };
        if from + n > REPLAY_ROWS {
            return Ok(None);
        }
        let at = Replay::ple_at(hy) + DType::F16.bytes((from * wide) as u64);
        Tensor::new(&rec.buf, at, DType::F16, &[n, wide]).map(Some)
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
        let routed = self.state_route(st, b, x.shape()[0])?;
        let (slots, snaps) = match &routed {
            Some((_, _, Some(_))) => return Err(KError::Unsupported),
            Some((sl, sn, None)) => (sl, sn.as_ref()),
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
        if route.3.is_some() {
            // Qwen 4's checks never fold (Transformer::alloc_check_slots).
            return Err(KError::Unsupported);
        }
        ops::gdn_conv(s, &x, &w, &gs, 0, route.0, route.1, route.2, &out)
    }

    /// Layer `l`'s conv and delta rule over `[qkv, alpha, beta]`, its state as `gs` holds it and
    /// `route` routes it: the conv output into `conv`, then through `fused_gdn` with the gated
    /// norm by `z` the layer's gated output into `gated` (true), else the delta rule's into `o`.
    /// A folding route takes the tree ops (no fused entry has them). A step and a check's replay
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
            ops::gdn_conv_tree(s, qkv, &cw, gs, layer, slots, lens, parents, keeps, conv)?;
            ops::gdn_tree(
                s, conv, alpha, beta, &dt, &a, eps, gs, layer, slots, lens, parents, keeps, o,
            )?;
            return Ok(false);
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
        let shape = [h.shape()[0], sh.gate.shape[0]];
        let g = Tensor::new(&self.sc.gate, 0, DType::F16, &shape)?;
        let u = Tensor::new(&self.sc.up, 0, DType::F16, &shape)?;
        let (act, sg) = self.shared_outs(sh, h.shape()[0])?;
        self.linear(s, sh.gate, None, h, &g)?;
        self.linear(s, sh.up, None, h, &u)?;
        ops::silu_mul(s, &g, &u, &act)?;
        self.linear(s, sh.gate_inp, None, h, &sg)?;
        Ok((sh.down, act, sg))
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
        m.route_rows(&s, vec![1, 0, 2], &[1, 4, 1], false).unwrap();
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
        m.route_rows(&s, vec![0, 1], &[2, 1], true).unwrap();
        assert!(!m.states.as_ref().unwrap().folding);
        assert_eq!(table(&m, &s, 2, 3), [-1, 0, -1]);
        assert_eq!(table(&m, &s, 3, 2), [1, 0]);
    }

    /// A row snapshot writes its slot into the snapshot table at its sequence's row, on a folding
    /// load too (whose plain steps route nothing else), once; one that names a slot of the step,
    /// a row past its chunk, a sequence not in it, or comes beside a begun check is refused.
    #[test]
    fn a_row_snapshot_routes_its_row() {
        for fold in [false, true] {
            let (_dev, s, mut m) = fixture_folding(if fold { "rs-fold" } else { "rs" }, fold);
            assert!(m.row_snapshots());
            m.snapshot_row(1, 2, 3).unwrap();
            m.route_rows(&s, vec![0, 1], &[1, 5], false).unwrap();
            let st = m.states.as_ref().unwrap();
            assert_eq!((st.step, st.folding), (Some(true), false), "{fold}");
            assert!(st.row_snaps.is_empty());
            assert_eq!(table(&m, &s, 1, 6), [-1, -1, -1, 3, -1, -1], "{fold}");
            for (slot, row, into) in [(1, 5, 3), (2, 0, 3), (1, 0, 0)] {
                m.snapshot_row(slot, row, into).unwrap();
                let r = m.route_rows(&s, vec![0, 1], &[1, 5], false);
                assert_eq!(r, Err(KError::InvalidArg), "{fold} {slot} {row} {into}");
            }
            assert_eq!(m.snapshot_row(1, 0, 1), Err(KError::InvalidArg));
            m.check_begin(0, 1).unwrap();
            m.snapshot_row(1, 0, 3).unwrap();
            let r = m.route_rows(&s, vec![0, 1], &[1, 5], false);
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
        m.route_rows(s, slots.to_vec(), lens, force).unwrap();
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
        m.route_rows(s, vec![slot as i32], &[rows as i32], true)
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

    /// What the eager step refuses, a replay refuses before anything moves.
    #[test]
    fn route_rows_refuses_what_route_state_does() {
        let (m_dev, s, mut m) = fixture("route-bad");
        let bad = KError::InvalidArg;
        assert_eq!(m.route_rows(&s, vec![0], &[1, 1], true), Err(bad));
        assert_eq!(m.route_rows(&s, vec![SLOTS as i32], &[1], true), Err(bad));
        assert_eq!(m.route_rows(&s, vec![0], &[-1], true), Err(bad));
        m.check_begin(0, 3).unwrap();
        assert_eq!(
            m.route_rows(&s, vec![0], &[2], true),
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
