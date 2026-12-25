//! The SSD expert store ([`crate::ExpertPlan::store`]): an MoE layer keeps some of its routed
//! experts in memory, in slots of one store buffer, and reads the others from the model file when
//! a step picks them.
//!
//! A step whose picks fit the layer's slots stops after its router: a graph cut, as a host layer's
//! does, or eagerly in place. That host step reads the picks, reads each missing expert from the
//! file into the slot of the expert with the fewest recent picks that the step does not use
//! (fading LFU), and writes each pick's slot into the store's own ids, which the experts read in
//! place of the route's. The experts run on the usual kernels over a view that starts at the
//! layer's slots and has the whole layer's shape (`experts * N` rows), so a kernel takes the path
//! it takes on the whole tensor and each pick reads the same bytes: the output is that of an
//! all-in-memory load that keeps its experts in the same form, bit for bit, as far as the kernel's
//! output for a pick depends only on that pick's expert and not on which other experts the step
//! picked. The slots hold native blocks or planes ([`Layout::plan`]), chosen apart from the
//! all-in-memory load's form ([`planes::wanted`]); where the two differ (Qwen 4 on Metal: planes
//! here, native there) other kernels run and the bits may differ. A step whose picks may outnumber
//! the slots (a prompt) runs eagerly: the experts in memory stay in their slots, the missing ones
//! go to a temporary area at the end of the store buffer, and the experts run through
//! `mmvq_id_mixed`, which gives `mmvq_id`'s bytes where the device has it. A prompt never takes
//! decode's experts out of their slots.
//!
//! With the device check on ([`Transformer::set_store_check`]), a step on the slots does not stop:
//! the device maps its picks through the layer's slot table itself (`ops::moe_store_route`) and
//! asks a host thread only when an expert is missing. That thread places and reads the missing
//! experts as the host step does, into staging memory the device copies into the slots, and counts
//! each call's picks once the device ends it.

use std::cell::Cell;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use larch_kernels::ops::store_link;
use larch_kernels::{Buffer, DType, Device, KError, Link, Stream, Tensor, ops};
use larch_records::LoadError;

use super::{Experts, Ffn, Transformer, W, backend, host_tag, route_of, routed};
use crate::gguf::{self, Gguf, ModelFile, code};
use crate::{Histogram, MoeCfg, planes};

/// Where the store's expert views start ([`W::off`]): past any file offset, so
/// [`Transformer::t`] finds the store buffer by the offset alone.
pub(super) const STORE_BASE: u64 = 1 << 60;

/// Store steps between two writes of the routing profile ([`Transformer::record_store_routes`])
/// and, under LARCH_FIT_DIAGNOSTICS=1, two stats lines: about 400 tokens of a 40-layer model.
/// `larch serve` stops without dropping the model, so the drop alone would never write them.
const PROFILE_STEPS: u64 = 16_384;

/// Picks of one layer between two halvings of its experts' counts (fading LFU).
// ponytail: picked, not tuned (128 one-chat steps at top 8); tune it on the 29 Nov trace's simulator.
const FADE_PICKS: u32 = 1024;

/// Reader threads.
// ponytail: the 29 Nov SSD probe peaked at 4+ reads in flight; 8 covers two experts' gate, up and down
// at once. Size it from the Mac's per-layer wait.
const READERS: usize = 8;

/// A step through the temporary area is a long chunk when its rows route at least this many times
/// as many picks as a layer has experts: routed evenly, that many picks leave about e^-3 (5%) of
/// the experts unpicked, so the next store layer's step picks nearly every expert it keeps in the
/// file too, and the step reads them all ahead ([`Transformer::store_mixed`]). Splash's
/// `kLongChunkRoutes`.
const LONG_CHUNK_ROUTES: i64 = 3;

/// Whether a long chunk's `picks` routes likely pick an expert that has `prior` of its layer's
/// `total` picks in the routing profile: one pick or more expected (`picks * prior / total >= 1`,
/// about 63% to be picked), so the chunk reads it ahead. The experts a layer keeps in the file are
/// its coldest: on Qwen 4 (m18) at 8 chats and 16 conversations the step picked 2.7-2.8% of those
/// read ahead for chunks past [`LONG_CHUNK_ROUTES`] (about 1 GB a second of reads, 13 Dec).
/// Without a profile (`total` 0) every one is likely.
fn chunk_likely(picks: u64, prior: u64, total: u64) -> bool {
    total == 0 || u128::from(picks) * u128::from(prior) >= u128::from(total)
}

/// How long a device-checked route waits for each answer before it gives up
/// ([`store_link::TIMEOUT`]), which fails the step and every one after it
/// ([`Transformer::store_status`]); [`Transformer::set_store_wait`] sets another. The device has no
/// clock, so the check turns it into polls at the rate it measures on the device when it starts
/// ([`spin_for`]). An answer reads at most `used` experts (about 11 MB at q36's sizes), which the
/// M5's SSD reads in milliseconds; a second leaves room for stalls under memory pressure, while a
/// longer wait holds the GPU longer in one command, which macOS ends once it runs too long (as
/// under heavy swap in 0.1.1).
// ponytail: picked, not measured; set it from the Mac's longest answer (`ask_max_ns`) under swap.
pub(super) const STORE_WAIT: Duration = Duration::from_secs(1);

/// The polls the check times to measure the device's poll rate ([`spin_for`]): about 14 ms, three
/// times, at the M5's fastest system-scope load (220 ns, Splash's figure), well past a call's own
/// cost.
const CALIBRATE: u32 = 1 << 16;

/// How long the answering thread spins on calls in flight that make no progress before it polls
/// once a millisecond, so a call the device never runs (a lost device) does not hold a core.
pub(super) const SPIN_FOR: Duration = Duration::from_secs(1);

/// One projection (gate, up or down) of a store layer: where its slots start in the store buffer,
/// one expert's bytes and their dtype and matrix shape (`[N, k]`), and expert 0's offset in the
/// file. `dtype` is the slots' (planes under [`Layout::plan`]'s `to_planes`), `native` the file's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Region {
    at: u64,
    slice: u64,
    dtype: DType,
    native: DType,
    nk: [i64; 2],
    file: u64,
}

impl Region {
    /// The `[slots * N, k]` matrix of `slots` slices from byte `at` of the store buffer.
    fn w(&self, at: u64, slots: u64) -> W {
        W {
            off: STORE_BASE + at,
            dtype: self.dtype,
            shape: [slots as i64 * self.nk[0], self.nk[1]],
            ndim: 2,
            side: false,
        }
    }
}

/// Where the store puts each store layer's slots and the temporary area, from the tensor table
/// alone: the load names its layers' expert matrices before the store buffer exists.
pub(super) struct Layout {
    /// Per layer, its gate, up and down, and the experts it keeps in memory, in slot order.
    layers: Vec<Option<([Region; 3], Vec<u32>)>>,
    /// Each projection's temporary area, and its slots: the most experts any layer leaves in the
    /// file.
    temp: [u64; 3],
    temp_slots: u64,
    /// The store buffer's bytes: every layer's slots, the temporary area, and room for the last
    /// layer's whole-layer view.
    bytes: u64,
}

/// One projection's experts in the file as the store's reads repack them into planes: the file
/// bytes [start, end), one expert's bytes, and the tile layout [`planes::repack`] takes.
#[derive(Clone, Copy, Debug)]
struct Repack {
    start: u64,
    end: u64,
    slice: u64,
    span: planes::Span,
}

/// Repacks a read of `at` into `buf` if it is one of `packs`' experts: every store read is one
/// whole expert slice ([`file_pieces`]), so a read that only meets a projection's bytes is an
/// error, never a half-converted slot.
fn repack_read(packs: &[Repack], at: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let Some(p) = packs.iter().find(|p| (p.start..p.end).contains(&at)) else {
        return Ok(());
    };
    if !(at - p.start).is_multiple_of(p.slice) || buf.len() as u64 != p.slice {
        return Err(std::io::Error::other(
            "expert store read off an expert slice",
        ));
    }
    planes::repack(&p.span, buf).map_err(|e| std::io::Error::other(format!("planes repack: {e:?}")))
}

impl Layout {
    /// The layout of `resident` (per layer, the experts kept in memory, each once and in range; a
    /// store layer lists fewer than all) over `g`'s expert tensors, checked as the load checks
    /// them: gate and up `[experts, ffn, d]`, down `[experts, d, ffn]`, quantized. A store layer
    /// keeps at least `used` experts, so a one-row step fits its slots. With `to_planes`
    /// (LARCH_STORE_PLANES, Metal only) its slots hold the experts as planes ([`planes::planes`]),
    /// which the store's reads repack ([`Store::fill`]), if the planes kernels take every store
    /// projection ([`planes::takes`]); else they stay native, said once on stderr.
    pub(super) fn plan(
        g: &Gguf,
        resident: &[Option<Vec<u32>>],
        m: MoeCfg,
        d: i64,
        to_planes: bool,
    ) -> Result<Layout, LoadError> {
        let (e, ef) = (i64::from(m.experts), i64::from(m.ffn));
        let mut at = 0u64;
        let mut layers = Vec::with_capacity(resident.len());
        let (mut temp_slots, mut biggest) = (0u64, [0u64; 3]);
        for (i, r) in resident.iter().enumerate() {
            let Some(r) = r else {
                layers.push(None);
                continue;
            };
            if r.len() < m.used as usize {
                return Err(backend(KError::InvalidArg));
            }
            let mut regions = [None; 3];
            let shapes = [[e, ef, d], [e, ef, d], [e, d, ef]];
            for (p, name) in ["gate", "up", "down"].into_iter().enumerate() {
                let t = g
                    .tensor(&format!("blk.{i}.ffn_{name}_exps.weight"))
                    .ok_or(LoadError::BadGguf(code::MISSING_TENSOR, 0))?;
                let file = g.data_offset + t.offset;
                if t.shape() != shapes[p] || t.bytes % e as u64 != 0 {
                    return Err(LoadError::BadGguf(code::TENSOR, file));
                }
                let dtype = gguf::dtype(t.ggml_type)?;
                if dtype.block() == 1 {
                    return Err(LoadError::UnsupportedQuant(t.ggml_type));
                }
                let slice = t.bytes / e as u64;
                biggest[p] = biggest[p].max(slice);
                regions[p] = Some(Region {
                    at,
                    slice,
                    dtype,
                    native: dtype,
                    nk: [shapes[p][1], shapes[p][2]],
                    file,
                });
                at += (slice * r.len() as u64).next_multiple_of(256);
            }
            temp_slots = temp_slots.max(e as u64 - r.len() as u64);
            layers.push(Some((
                regions.map(|r| r.expect("gate, up and down")),
                r.clone(),
            )));
        }
        if to_planes {
            // nk is [n, k], both from the checked shapes, so positive.
            let all = (layers.iter().flatten()).all(|(rs, _)| {
                rs.iter()
                    .all(|r| planes::takes(r.native, r.nk[1] as u64, r.nk[0] as u64))
            });
            match all {
                true => {
                    for (rs, _) in layers.iter_mut().flatten() {
                        for r in rs.iter_mut() {
                            r.dtype = planes::planes(r.native).expect("checked above");
                        }
                    }
                }
                false => planes::native("store_format"),
            }
        }
        let mut temp = [0u64; 3];
        for (p, t) in temp.iter_mut().enumerate() {
            *t = at;
            at += (biggest[p] * temp_slots).next_multiple_of(256);
        }
        // A layer's view runs `experts` slices from its first slot.
        let views = (layers.iter().flatten())
            .flat_map(|(rs, _)| rs.iter().map(|r| r.at + e as u64 * r.slice))
            .max()
            .unwrap_or(0);
        Ok(Layout {
            layers,
            temp,
            temp_slots,
            bytes: at.max(views),
        })
    }

    /// Layer `i`'s gate, up and down as the experts read them: each the whole layer's shape from
    /// its first slot. `None` outside the store.
    pub(super) fn views(&self, i: usize, experts: u32) -> Option<[W; 3]> {
        let (rs, _) = self.layers.get(i)?.as_ref()?;
        Some(rs.map(|r| r.w(r.at, u64::from(experts))))
    }

    /// The repacks of every store projection whose slots hold planes (none for a native store).
    fn repacks(&self, experts: u32) -> Vec<Repack> {
        let e = u64::from(experts);
        (self.layers.iter().flatten())
            .flat_map(|(rs, _)| rs.iter())
            .filter(|r| r.dtype != r.native)
            .map(|r| Repack {
                start: r.file,
                end: r.file + e * r.slice,
                slice: r.slice,
                span: planes::Span {
                    off: r.file,
                    bytes: e * r.slice,
                    tile: r.slice / r.nk[0] as u64 * planes::TILE_ROWS,
                    native: r.native,
                    k: r.nk[1] as u64,
                },
            })
            .collect()
    }

    /// The file bytes (start, end) of every store layer's expert tensors.
    pub(super) fn spans(&self, experts: u32) -> Vec<(u64, u64)> {
        let e = u64::from(experts);
        (self.layers.iter().flatten())
            .flat_map(|(rs, _)| rs.map(|r| (r.file, r.file + e * r.slice)))
            .collect()
    }
}

/// A store layer: which expert each slot holds, and the fading pick counts.
struct StoreLayer {
    regions: [Region; 3],
    /// Expert to slot, -1 for one in the file.
    slot_of: Vec<i32>,
    /// Slot to expert.
    held: Vec<u32>,
    /// Fading picks, per expert.
    score: Vec<u32>,
    /// Per expert, its picks in the routing profile the load started from (empty without one):
    /// breaks ties between equal fading counts, so a cold slot goes to the expert the profile
    /// picks least rather than to the lowest slot.
    prior: Vec<u64>,
    picks: u32,
    /// Per expert, read ahead and not picked since.
    fresh: Vec<bool>,
}

impl StoreLayer {
    fn new(regions: [Region; 3], resident: &[u32], experts: usize) -> StoreLayer {
        let mut slot_of = vec![-1; experts];
        for (j, &x) in resident.iter().enumerate() {
            slot_of[x as usize] = j as i32;
        }
        StoreLayer {
            regions,
            slot_of,
            held: resident.to_vec(),
            score: vec![0; experts],
            prior: Vec::new(),
            picks: 0,
            fresh: vec![false; experts],
        }
    }

    fn slots(&self) -> usize {
        self.held.len()
    }

    /// Makes room in the slots for the experts `picks` (each in range) names: one in memory keeps
    /// its slot, and each missing one, in ascending order and the first `most` of them, takes the
    /// slot of the expert with the fewest fading picks (then the fewest profile picks, then the
    /// lowest slot) among those the picks leave out. The (expert, slot) pairs to read; `None`, with
    /// nothing changed, when the picks' experts outnumber the slots.
    fn place(&mut self, picks: &[i32], most: usize) -> Option<Vec<(u32, u32)>> {
        let want = self.wanted(picks);
        if want.iter().filter(|&&w| w).count() > self.slots() {
            return None;
        }
        let mut free: Vec<u32> = (0..self.slots() as u32)
            .filter(|&j| !want[self.held[j as usize] as usize])
            .collect();
        free.sort_by_key(|&j| {
            let x = self.held[j as usize] as usize;
            (self.score[x], self.prior.get(x).copied().unwrap_or(0), j)
        });
        let mut free = free.into_iter();
        let mut reads = Vec::new();
        let missing: Vec<usize> = (0..want.len())
            .filter(|&x| want[x] && self.slot_of[x] < 0)
            .collect();
        for x in missing.into_iter().take(most) {
            let j = free.next().expect("the picks fit the slots");
            let old = std::mem::replace(&mut self.held[j as usize], x as u32);
            self.slot_of[old as usize] = -1;
            self.slot_of[x] = j as i32;
            reads.push((x as u32, j));
        }
        Some(reads)
    }

    /// Counts `picks` (each in range), halving every count each [`FADE_PICKS`] picks.
    fn count(&mut self, picks: &[i32]) {
        for &p in picks {
            self.score[p as usize] = self.score[p as usize].saturating_add(1);
        }
        self.picks = self.picks.saturating_add(picks.len() as u32);
        if self.picks >= FADE_PICKS {
            self.score.iter_mut().for_each(|s| *s /= 2);
            self.picks = 0;
        }
    }

    /// A step through the temporary area: each expert's `mmvq_id_mixed` table entry (its slot, else
    /// -1 - its place in the temporary area; -1 for one the picks leave out), and the (expert,
    /// place) pairs to read there, in ascending order. The slots stay as they are.
    fn table(&self, picks: &[i32]) -> (Vec<i32>, Vec<(u32, u32)>) {
        let want = self.wanted(picks);
        let mut reads = Vec::new();
        let table = (0..want.len())
            .map(|x| match (self.slot_of[x], want[x]) {
                (j, _) if j >= 0 => j,
                (_, false) => -1,
                (_, true) => {
                    reads.push((x as u32, reads.len() as u32));
                    -(reads.len() as i32)
                }
            })
            .collect();
        (table, reads)
    }

    /// Per expert, whether `picks` (each in range) names it.
    fn wanted(&self, picks: &[i32]) -> Vec<bool> {
        let mut want = vec![false; self.slot_of.len()];
        for &p in picks {
            want[p as usize] = true;
        }
        want
    }
}

/// What the expert store did so far ([`Transformer::store_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    /// Store layers' steps on their slots.
    pub steps: u64,
    /// Store layers' steps through the temporary area.
    pub temp_steps: u64,
    /// Picks on the slots whose expert was in memory.
    pub hits: u64,
    /// Picks on the slots whose expert the step read first.
    pub misses: u64,
    /// Experts read into a slot.
    pub reads: u64,
    /// Experts read into the temporary area.
    pub temp_reads: u64,
    /// Experts read ahead into a slot, and those of them the layer's next step picked.
    pub ahead_reads: u64,
    pub ahead_used: u64,
    /// A long chunk's experts whose read ahead for the next store layer's temporary area started
    /// ([`LONG_CHUNK_ROUTES`]), and those of them that layer's step picked.
    pub chunk_ahead: u64,
    pub chunk_ahead_used: u64,
    /// Bytes read from the file: reads that a reader took, not those dropped before it did.
    pub bytes: u64,
    /// Bytes of read-ahead dropped before any reader took them (a long chunk's, once its layer's
    /// step picked other experts or its chunk stopped before that layer): started, never read.
    pub ahead_unread_bytes: u64,
    /// The wall time of the steps' waits on reads and of their uploads, in nanoseconds.
    pub read_ns: u64,
    /// The wall time of the whole host steps, in nanoseconds: the route's download (which waits
    /// for the device to reach the router), the placement and [`read_ns`](Self::read_ns).
    pub step_ns: u64,
    /// Under the device check: the device's asks for missing experts, and the wall time of their
    /// answers (placement and [`read_ns`](Self::read_ns)), in nanoseconds.
    pub asks: u64,
    pub ask_ns: u64,
    /// The longest answer, in nanoseconds: the margin to the device's wait ([`STORE_WAIT`]).
    pub ask_max_ns: u64,
}

impl StoreStats {
    /// Read-ahead of `bytes` dropped before any reader took it: never read from the file.
    fn unread(&mut self, bytes: u64) {
        self.bytes = self.bytes.saturating_sub(bytes);
        self.ahead_unread_bytes += bytes;
    }
}

/// The store: its buffer, the ids its slot steps run on, the table of a step through the temporary
/// area, and its layers' state.
pub(super) struct Store {
    /// Every store layer's slots, then the temporary area.
    buf: Buffer,
    /// A slot step's picks as slots (i32 `[rows, used]`, up to the load's most rows).
    ids: Buffer,
    /// A temporary-area step's expert table (i32 `[experts]`).
    table: Buffer,
    /// Read-ahead ([`Transformer::set_store_ahead`]).
    ahead: bool,
    /// A long chunk's read-ahead ([`Transformer::set_store_chunk_ahead`]).
    chunk_ahead: bool,
    /// Set while a host step moves experts, until their reads have landed, so it stays once one of
    /// them failed ([`Store::status`]).
    failed: Cell<Option<KError>>,
    /// The device check ([`Transformer::set_store_check`]), whose answering thread shares the state.
    check: Option<Check>,
    /// How long its route waits for an answer ([`STORE_WAIT`]).
    wait: Duration,
    experts: u32,
    /// Per layer, its slots; `None` outside the store. Here too, so a step need not wait for the
    /// state while the answering thread reads.
    slots: Vec<Option<usize>>,
    state: Arc<Mutex<State>>,
}

struct State {
    layers: Vec<Option<StoreLayer>>,
    temp: [u64; 3],
    temp_slots: u64,
    reader: Reader,
    /// Per layer, its read-ahead in flight and where each piece lands.
    pending: Vec<Option<(Batch, Vec<u64>)>>,
    /// A long chunk's read-ahead in flight, of the next store layer's experts in the file.
    chunk_ahead: Option<ChunkAhead>,
    stats: StoreStats,
    /// The routing profile it keeps beside the model, if any: the counts the load started from
    /// plus every pick since, and whether picks came since the last write.
    profile: Option<(PathBuf, Histogram)>,
    dirty: bool,
    /// Steps since the last write, and whether LARCH_FIT_DIAGNOSTICS=1 prints the stats then.
    since: u64,
    diag: bool,
    /// The thread that writes the profile and prints the stats ([`State::flush`]).
    writer: Writer,
}

impl Store {
    /// The store of `layout` for steps of up to `rows` rows of `m`'s routes, its buffers from `alloc`
    /// on `s`'s device, each layer's kept experts read from the model at `path`, which the store
    /// keeps open for reads of its own. `loaded` is the load's open file: another at `path` by now
    /// fails the load, and one written to later fails the reads.
    pub(super) fn fill(
        layout: Layout,
        path: &Path,
        loaded: &ModelFile,
        m: MoeCfg,
        rows: u64,
        s: &Stream,
        alloc: impl Fn(u64) -> Result<Buffer, LoadError>,
    ) -> Result<Store, LoadError> {
        // Its own open file, so the uncached reads leave the load's reads (and its map) as they are.
        let (file, _) = ModelFile::open(path)?;
        if !file.same_as(loaded) {
            return Err(LoadError::Io);
        }
        if let Err(e) = file.skip_page_cache() {
            eprintln!("larch: the expert store's reads go through the page cache ({e})");
        }
        // A planes store repacks each expert as its read lands, on the reader thread, so every
        // write into the slots, the temporary area and a check's staging holds planes.
        let packs = layout.repacks(m.experts);
        let told = Once::new();
        let read = move |at, buf: &mut [u8]| {
            let r = file.read_exact_at_shared(at, buf);
            let r = r.and_then(|()| repack_read(&packs, at, buf));
            // The step that fails on it says only that a read failed.
            if let Err(e) = &r {
                told.call_once(|| eprintln!("larch_expert_store_read,{e}"));
            }
            r
        };
        let mut reader =
            Reader::new(READERS, "larch-store", Arc::new(read)).map_err(|_| LoadError::Io)?;
        let layers: Vec<Option<StoreLayer>> = (layout.layers.into_iter())
            .map(|l| l.map(|(rs, r)| StoreLayer::new(rs, &r, m.experts as usize)))
            .collect();
        let buf = alloc(layout.bytes)?;
        let ids = alloc(DType::I32.bytes(rows * u64::from(m.used)))?;
        let table = alloc(DType::I32.bytes(u64::from(m.experts)))?;
        for l in layers.iter().flatten() {
            let kept: Vec<(u32, u32)> = (l.held.iter().enumerate())
                .map(|(j, &x)| (x, j as u32))
                .collect();
            let (pieces, to) = file_pieces(&l.regions, &kept, |_, r, j| r.at + j * r.slice);
            reader
                .read(&pieces, |i, b| s.upload(&buf, to[i], b))
                .map_err(|e| match e {
                    KError::InvalidArg => LoadError::Io,
                    e => backend(e),
                })?;
        }
        reader.drop_spare();
        Ok(Store {
            buf,
            ids,
            table,
            ahead: false,
            // LARCH_STORE_CHUNK_AHEAD=0 turns a long chunk's read-ahead off, for A/B runs.
            chunk_ahead: std::env::var("LARCH_STORE_CHUNK_AHEAD").as_deref() != Ok("0"),
            failed: Cell::new(None),
            check: None,
            wait: STORE_WAIT,
            experts: m.experts,
            slots: layers
                .iter()
                .map(|l| l.as_ref().map(StoreLayer::slots))
                .collect(),
            state: Arc::new(Mutex::new(State {
                pending: (0..layers.len()).map(|_| None).collect(),
                chunk_ahead: None,
                layers,
                temp: layout.temp,
                temp_slots: layout.temp_slots,
                reader,
                stats: StoreStats::default(),
                profile: None,
                dirty: false,
                since: 0,
                diag: std::env::var("LARCH_FIT_DIAGNOSTICS").is_ok_and(|v| v == "1"),
                writer: Writer::default(),
            })),
        })
    }

    /// The state, which the answering thread shares (a panic there leaves it as it was).
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The store buffer, which [`STORE_BASE`] offsets index.
    pub(super) fn buf(&self) -> &Buffer {
        &self.buf
    }

    /// Its experts' dtypes, each once.
    pub(super) fn dtypes(&self) -> Vec<DType> {
        let mut t: Vec<DType> = Vec::new();
        let st = self.state();
        for r in st.layers.iter().flatten().flat_map(|l| &l.regions) {
            if !t.contains(&r.dtype) {
                t.push(r.dtype);
            }
        }
        t
    }

    /// Layer `i`'s slots; `None` outside the store.
    fn slots(&self, i: usize) -> Option<usize> {
        self.slots.get(i).copied().flatten()
    }
}

/// The device check ([`Transformer::set_store_check`]): each store layer's link in link memory, the
/// staging the answering thread reads experts into, and the thread.
struct Check {
    /// Each store layer's link (header, picks and copies), then each one's slot table.
    link: Buffer,
    staging: Buffer,
    shared: Arc<Shared>,
    /// Per layer, its link's and its table's byte offsets in `link`; `None` outside the store.
    at: Vec<Option<(u64, u64)>>,
    max_picks: u32,
    max_copies: u32,
    /// Polls per ask: [`Store::wait`] at the device's measured rate ([`spin_for`]).
    spin: u32,
    /// Off once the device refused the route: the host steps run from then on.
    on: Cell<bool>,
    /// A failure printed already.
    told: Cell<bool>,
    answerer: Option<JoinHandle<()>>,
}

/// What the route's caller and the answering thread share (also Qwen 4's history pages, one per route).
pub(super) struct Shared {
    /// The host's side of [`Check::link`].
    pub(super) link: Link,
    /// Per layer, the value of its last call (0 before the first): the call is in flight until the
    /// layer's `routed` word reads it. And the last call the answering thread counted.
    pub(super) last: Vec<AtomicU32>,
    pub(super) counted: Vec<AtomicU32>,
    /// Set at each call, so a parked answering thread wakes.
    pub(super) wake: (Mutex<bool>, Condvar),
    pub(super) stop: AtomicBool,
}

impl Shared {
    /// Wakes the answering thread, if parked.
    pub(super) fn wake(&self) {
        *self.wake.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.wake.1.notify_one();
    }

    /// Parks until a call or the stop.
    pub(super) fn park(&self) {
        let (lock, woken) = &self.wake;
        let mut w = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while !*w && !self.stop.load(Ordering::Acquire) {
            w = woken.wait(w).unwrap_or_else(PoisonError::into_inner);
        }
        *w = false;
    }
}

impl Drop for Check {
    /// Stops the answering thread. A call still in flight then gets no answer, and its step fails.
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.wake();
        if let Some(t) = self.answerer.take() {
            // A thread that panicked has nothing left to answer.
            let _ = t.join();
        }
    }
}

impl Check {
    /// The first failure any store layer's link holds, printed once. A failure stays (the host
    /// never clears it), so every step after one fails: a slot whose copy the device never ran
    /// may hold another expert's bytes than its table says.
    // ponytail: reload to recover; restage the failed answer's slots if failures show in use.
    fn status(&self) -> Result<(), KError> {
        for (i, at) in self.at.iter().enumerate() {
            let Some((off, _)) = at else {
                continue;
            };
            let st = (self.shared.link).load(off / 4 + store_link::STATUS, Ordering::Acquire);
            if st == 0 {
                continue;
            }
            if !self.told.replace(true) {
                eprintln!("larch_expert_store_failed,{i},{st}");
            }
            return Err(match st {
                store_link::TIMEOUT => KError::Timeout,
                store_link::HOST_FAILED => KError::InvalidArg,
                _ => KError::Launch,
            });
        }
        Ok(())
    }

    /// Waits (a second at most) until the answering thread has counted every call the device
    /// ended, so the stats and the profile hold them.
    fn settle(&self) {
        let sh = &self.shared;
        let done = |i: usize, w: u64| {
            let last = sh.last[i].load(Ordering::Acquire);
            let routed = sh.link.load(w / 4 + store_link::ROUTED, Ordering::Acquire);
            sh.counted[i].load(Ordering::Acquire) == last || routed != last
        };
        let begun = Instant::now();
        let all = || (self.at.iter().enumerate()).all(|(i, a)| a.is_none_or(|(w, _)| done(i, w)));
        while !all() && begun.elapsed() < SPIN_FOR {
            std::thread::yield_now();
        }
    }
}

/// The value of the call after one of value `last` (0 for none): the next multiple of 256, never 0,
/// so never the last one's.
pub(super) fn next_value(last: u32) -> u32 {
    match last.wrapping_add(256) {
        0 => 256,
        v => v,
    }
}

/// Whether call value `v` ([`next_value`]) comes after `from` and not after `to`: a call issued
/// since `from` was counted, where `to` is the latest issued.
fn in_flight(from: u32, to: u32, v: u32) -> bool {
    let after = |a: u32, b: u32| (b.wrapping_sub(a) as i32) > 0;
    v != 0 && after(from, v) && !after(to, v)
}

/// The answering thread: answers each store layer's asks while it has a call in flight, and counts
/// each call's picks once the device ends it.
struct Answerer {
    state: Arc<Mutex<State>>,
    shared: Arc<Shared>,
    staging: Link,
    /// Per layer, its link's and its table's first words; `None` outside the store.
    at: Vec<Option<(u64, u64)>>,
    /// The copies' first word, from a link's first.
    copies_at: u64,
    max_picks: u32,
    experts: u32,
    /// Experts one answer stages at most.
    most: usize,
    /// Per layer, the picks of its call in flight that missed.
    missed: Vec<u64>,
}

impl Answerer {
    fn run(mut self) {
        let mut moved = Instant::now();
        while !self.shared.stop.load(Ordering::Acquire) {
            let (mut busy, mut progress) = (false, false);
            for i in 0..self.at.len() {
                let Some((w, _)) = self.at[i] else {
                    continue;
                };
                let last = self.shared.last[i].load(Ordering::Acquire);
                let counted = self.shared.counted[i].load(Ordering::Relaxed);
                if last == counted {
                    continue;
                }
                busy = true;
                // The device runs a layer's calls in order, so an ask or an end past the last
                // counted call is the call in flight's, though later ones may be queued.
                let link = &self.shared.link;
                let ask = link.load(w + store_link::ASK, Ordering::Acquire);
                if ask != link.load(w + store_link::ANSWER, Ordering::Relaxed) {
                    self.answer(i, ask, in_flight(counted, last, ask & !0xff));
                    progress = true;
                }
                let routed = (self.shared.link).load(w + store_link::ROUTED, Ordering::Acquire);
                if in_flight(counted, last, routed) {
                    self.count(i, routed);
                    progress = true;
                }
            }
            match (busy, progress) {
                (false, _) => {
                    self.shared.park();
                    moved = Instant::now();
                }
                (true, true) => moved = Instant::now(),
                (true, false) if moved.elapsed() < SPIN_FOR => std::thread::yield_now(),
                (true, false) => std::thread::sleep(Duration::from_millis(1)),
            }
        }
    }

    /// Layer `i`'s picks of the call in flight, as the device wrote them.
    fn picks(&self, w: u64) -> Result<Vec<i32>, KError> {
        let link = &self.shared.link;
        let n = link.load(w + store_link::PICKS, Ordering::Relaxed);
        if n > self.max_picks {
            return Err(KError::InvalidArg);
        }
        Ok((0..u64::from(n))
            .map(|j| link.load(w + store_link::PICK0 + j, Ordering::Relaxed) as i32)
            .collect())
    }

    /// Answers layer `i`'s ask `ask` of a call in flight (`live`): stages the experts its picks miss
    /// and hands over their copies, or on a failure sets `HOST_FAILED`. An ask of no call in flight,
    /// or one after a failure, gets an answer with no copies.
    fn answer(&mut self, i: usize, ask: u32, live: bool) {
        let Some((w, _)) = self.at[i] else {
            return;
        };
        let failed = self
            .shared
            .link
            .load(w + store_link::STATUS, Ordering::Acquire)
            != 0;
        let copies = match !live || failed {
            true => Ok(0),
            false => self.stage(i),
        };
        let link = &self.shared.link;
        let n = copies.unwrap_or_else(|e| {
            eprintln!("larch_expert_store_answer,{i},{e}");
            if link.load(w + store_link::STATUS, Ordering::Relaxed) == 0 {
                link.store(
                    w + store_link::STATUS,
                    store_link::HOST_FAILED,
                    Ordering::Relaxed,
                );
            }
            0
        });
        link.store(w + store_link::COPIES, n, Ordering::Relaxed);
        link.store(w + store_link::ANSWER, ask, Ordering::Release);
    }

    /// Places up to [`Answerer::most`] of the experts layer `i`'s call misses, reads them into the
    /// staging, and writes their copies and the layer's new table entries: the copies to run.
    fn stage(&mut self, i: usize) -> Result<u32, KError> {
        let begun = Instant::now();
        let (w, table) = self.at[i].ok_or(KError::InvalidArg)?;
        let v = self.picks(w)?;
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let State {
            layers,
            reader,
            stats,
            ..
        } = &mut *guard;
        let l = (layers.get_mut(i))
            .and_then(Option::as_mut)
            .ok_or(KError::InvalidArg)?;
        let p = picks(&v, self.experts)?;
        let before = l.held.clone();
        let reads = l.place(p, self.most).ok_or(KError::InvalidArg)?;
        // An ask though every pick has a slot: the device's table and the host's disagree.
        if reads.is_empty() {
            return Err(KError::InvalidArg);
        }
        let mut now = vec![false; self.experts as usize];
        for &(x, _) in &reads {
            now[x as usize] = true;
        }
        self.missed[i] += p.iter().filter(|&&x| now[x as usize]).count() as u64;
        let (pieces, to) = file_pieces(&l.regions, &reads, |_, r, j| r.at + j * r.slice);
        let (mut from, mut end) = (Vec::with_capacity(pieces.len()), 0u64);
        for &(_, bytes) in &pieces {
            from.push(end);
            end += bytes.next_multiple_of(16);
        }
        if end > self.staging.bytes() {
            return Err(KError::InvalidArg);
        }
        let t = Instant::now();
        let staging = &mut self.staging;
        reader.read(&pieces, |k, b| staging.write(from[k], b))?;
        stats.read_ns += t.elapsed().as_nanos() as u64;
        let link = &self.shared.link;
        let copies = w + self.copies_at;
        for (c, ((_, bytes), (&src, &dst))) in pieces.iter().zip(from.iter().zip(&to)).enumerate() {
            for (h, x) in [src, dst, *bytes].into_iter().enumerate() {
                let at = copies + 6 * c as u64 + 2 * h as u64;
                link.store(at, x as u32, Ordering::Relaxed);
                link.store(at + 1, (x >> 32) as u32, Ordering::Relaxed);
            }
        }
        for &(_, j) in &reads {
            let old = u64::from(before[j as usize]);
            link.store(table + old, -1i32 as u32, Ordering::Relaxed);
        }
        for &(x, j) in &reads {
            link.store(table + u64::from(x), j, Ordering::Relaxed);
        }
        stats.asks += 1;
        stats.reads += reads.len() as u64;
        stats.bytes += pieces.iter().map(|p| p.1).sum::<u64>();
        let took = begun.elapsed().as_nanos() as u64;
        stats.ask_ns += took;
        stats.ask_max_ns = stats.ask_max_ns.max(took);
        Ok(pieces.len() as u32)
    }

    /// Counts layer `i`'s calls up to `last`, the latest the device ended: the picks the link holds
    /// (the latest call's whose picks it still holds) into the fading counts and the profile, and
    /// the hits and misses.
    fn count(&mut self, i: usize, last: u32) {
        let missed = std::mem::take(&mut self.missed[i]);
        if let Some(v) = self.at[i].and_then(|(w, _)| self.picks(w).ok()) {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let l = st.layers.get_mut(i).and_then(Option::as_mut);
            if let (Some(l), Ok(p)) = (l, picks(&v, self.experts)) {
                l.count(p);
            }
            st.stats.steps += 1;
            st.stats.hits += (v.len() as u64).saturating_sub(missed);
            st.stats.misses += missed;
            st.note(i, self.experts, &v);
        }
        // After the state holds it, so a settle that sees it sees the counts too.
        self.shared.counted[i].store(last, Ordering::Release);
    }
}

impl Store {
    /// The first failure of the store's reads, on a host step or in the device check. It stays, so
    /// every step after one fails: a slot whose read never landed holds another expert's bytes than
    /// its layer's tables say.
    fn status(&self) -> Result<(), KError> {
        match (&self.check, self.failed.get()) {
            (_, Some(e)) => Err(e),
            (Some(c), None) => c.status(),
            (None, None) => Ok(()),
        }
    }

    /// The device check is on.
    fn checking(&self) -> bool {
        self.check.as_ref().is_some_and(|c| c.on.get())
    }

    /// Store layer `layer`'s picks `ids` (i32 `[rows, used]`) as slots into `out`, on the device
    /// through the device check: `Ok(false)`, with nothing run, where the check is off, inside a
    /// capture, or where the picks outnumber a link's; the device refusing the route turns the check
    /// off. A failure any store layer's link holds fails the step.
    fn route(&self, s: &Stream, layer: usize, ids: &Tensor, out: &Tensor) -> Result<bool, KError> {
        let Some(c) = self.check.as_ref().filter(|c| c.on.get()) else {
            return Ok(false);
        };
        let (rows, k) = (ids.shape()[0], ids.shape()[1]);
        if s.capturing() || rows * k > i64::from(c.max_picks) {
            return Ok(false);
        }
        let Some(Some((off, table))) = c.at.get(layer).copied() else {
            return Err(KError::InvalidArg);
        };
        self.status()?;
        let last = &c.shared.last[layer];
        let prev = last.load(Ordering::Relaxed);
        let value = next_value(prev);
        last.store(value, Ordering::Release);
        c.shared.wake();
        let r = ops::StoreRoute {
            link: &c.link,
            off,
            max_picks: c.max_picks,
            max_copies: c.max_copies,
            staging: &c.staging,
            slots: &self.buf,
            value,
            spin: c.spin,
        };
        let table = Tensor::new(&c.link, table, DType::I32, &[i64::from(self.experts)])?;
        match ops::moe_store_route(s, &r, ids, rows as u32, &table, out) {
            Ok(()) => Ok(true),
            Err(e) => {
                // No call: none in flight.
                last.store(prev, Ordering::Release);
                if e != KError::Unsupported {
                    return Err(e);
                }
                c.on.set(false);
                let why = larch_kernels::last_error();
                eprintln!(
                    "larch: the expert store steps on the host: no device check here ({why})"
                );
                Ok(false)
            }
        }
    }

    /// The device check over the store's layers, on `dev` for steps whose picks fill at most
    /// `used` per row: its link memory, each layer's table as its slots hold now, and the answering
    /// thread. `Unsupported` where `dev` has no link memory or a slot's bytes are not whole 16-byte
    /// units, which the device's copies need.
    fn start_check(&self, dev: &Device, used: u32) -> Result<Check, KError> {
        let spin = spin_for(dev, &self.buf, self.wait)?;
        let st = self.state();
        if st.diag {
            eprintln!("larch_expert_store_wait,{},{spin}", self.wait.as_millis());
        }
        let regions = || st.layers.iter().flatten().flat_map(|l| l.regions.iter());
        if regions().any(|r| r.slice % 16 != 0 || r.at % 16 != 0) {
            return Err(KError::Unsupported);
        }
        let max_picks = (st.layers.iter().flatten().map(StoreLayer::slots).max()).unwrap_or(0);
        let max_picks = u32::try_from(max_picks).map_err(|_| KError::InvalidArg)?;
        let most = used.max(1) as usize;
        let max_copies = 3 * most as u32;
        // Staging for `most` experts of the largest slices.
        let mut biggest = [0u64; 3];
        for l in st.layers.iter().flatten() {
            for (b, r) in biggest.iter_mut().zip(&l.regions) {
                *b = (*b).max(r.slice.next_multiple_of(16));
            }
        }
        let staging_bytes = most as u64 * biggest.iter().sum::<u64>();
        let per = store_link::bytes(max_picks, max_copies).next_multiple_of(256);
        let table_bytes = (4 * u64::from(self.experts)).next_multiple_of(256);
        let mut at = vec![None; st.layers.len()];
        let n = st.layers.iter().flatten().count() as u64;
        for (k, (i, _)) in (st.layers.iter().enumerate())
            .filter(|(_, l)| l.is_some())
            .enumerate()
        {
            at[i] = Some((k as u64 * per, n * per + k as u64 * table_bytes));
        }
        let (link, host) = Buffer::alloc_link(dev, n * (per + table_bytes))?;
        let (staging, staged) = Buffer::alloc_link(dev, staging_bytes.max(16))?;
        for (l, a) in st.layers.iter().zip(&at) {
            if let (Some(l), Some((_, table))) = (l, a) {
                for (x, &j) in l.slot_of.iter().enumerate() {
                    host.store(table / 4 + x as u64, j as u32, Ordering::Relaxed);
                }
            }
        }
        let shared = Arc::new(Shared {
            link: host,
            last: (0..st.layers.len()).map(|_| AtomicU32::new(0)).collect(),
            counted: (0..st.layers.len()).map(|_| AtomicU32::new(0)).collect(),
            wake: (Mutex::new(false), Condvar::new()),
            stop: AtomicBool::new(false),
        });
        let words = at.iter().map(|a| a.map(|(l, t)| (l / 4, t / 4))).collect();
        let answerer = Answerer {
            state: Arc::clone(&self.state),
            shared: Arc::clone(&shared),
            staging: staged,
            at: words,
            copies_at: store_link::copies_at(max_picks) / 4,
            max_picks,
            experts: self.experts,
            most,
            missed: vec![0; st.layers.len()],
        };
        let thread = std::thread::Builder::new()
            .name("larch-store-answer".into())
            .spawn(move || answerer.run())
            .map_err(|_| KError::Oom)?;
        Ok(Check {
            link,
            staging,
            shared,
            at,
            max_picks,
            max_copies,
            spin,
            on: Cell::new(true),
            told: Cell::new(false),
            answerer: Some(thread),
        })
    }
}

/// The polls of its answer a route on `dev` makes in `wait`, at least 1: the rate of one call on a
/// link of its own whose ask nobody answers, timed three times over [`CALIBRATE`] polls ([`polls_in`])
/// after a first call that readies the route (a Metal device compiles it then). `slots` only stands in for the slots the
/// call never writes. Fails as the route does where `dev` has none.
pub(super) fn spin_for(dev: &Device, slots: &Buffer, wait: Duration) -> Result<u32, KError> {
    if wait.is_zero() {
        return Ok(1);
    }
    let s = Stream::new(dev)?;
    // The header and its one pick at 0, the table (one expert, not in memory) at 256.
    let (link, host) = Buffer::alloc_link(dev, 512)?;
    let (staging, _) = Buffer::alloc_link(dev, 16)?;
    host.store(64, -1i32 as u32, Ordering::Relaxed);
    let ids = Buffer::alloc(dev, 16)?;
    let out = Buffer::alloc(dev, 16)?;
    s.upload(&ids, 0, &[0i32])?;
    let ids = Tensor::new(&ids, 0, DType::I32, &[1, 1])?;
    let out = Tensor::new(&out, 0, DType::I32, &[1, 1])?;
    let table = Tensor::new(&link, 256, DType::I32, &[1])?;
    let call = |value: u32, spin: u32| -> Result<Duration, KError> {
        // Each call times out: clear the status it left, or the next would not ask.
        host.store(store_link::STATUS, 0, Ordering::Release);
        let r = ops::StoreRoute {
            link: &link,
            off: 0,
            max_picks: 1,
            max_copies: 0,
            staging: &staging,
            slots,
            value,
            spin,
        };
        let begun = Instant::now();
        ops::moe_store_route(&s, &r, &ids, 1, &table, &out)?;
        s.sync()?;
        Ok(begun.elapsed())
    };
    call(256, 1)?;
    let took = [
        call(512, CALIBRATE)?,
        call(768, CALIBRATE)?,
        call(1024, CALIBRATE)?,
    ];
    Ok(polls_in(wait, took))
}

/// The polls a device makes in `wait`, by the shortest of the times it `took` over [`CALIBRATE`] of
/// them: other work on the device (another app's, as the model loads) only makes a call longer, and
/// polls counted by a long one would end the wait early once that work is done.
fn polls_in(wait: Duration, took: [Duration; 3]) -> u32 {
    let shortest = took.into_iter().min().unwrap_or(wait);
    let polls = wait.as_secs_f64() * f64::from(CALIBRATE) / shortest.as_secs_f64().max(1e-9);
    polls.clamp(1.0, f64::from(u32::MAX)) as u32
}

/// The file pieces (offset, bytes) of the (expert, place) pairs `experts`, each one's gate, up and
/// down, and where `to` (projection, region, place) puts each in the store buffer.
fn file_pieces(
    regions: &[Region; 3],
    experts: &[(u32, u32)],
    to: impl Fn(usize, &Region, u64) -> u64,
) -> (Vec<(u64, u64)>, Vec<u64>) {
    let mut pieces = Vec::with_capacity(experts.len() * 3);
    let mut at = Vec::with_capacity(experts.len() * 3);
    for &(x, j) in experts {
        for (p, r) in regions.iter().enumerate() {
            pieces.push((r.file + u64::from(x) * r.slice, r.slice));
            at.push(to(p, r, u64::from(j)));
        }
    }
    (pieces, at)
}

/// `ids` as picks, each checked in `0..experts`: the store indexes its tables by them.
fn picks(ids: &[i32], experts: u32) -> Result<&[i32], KError> {
    match ids.iter().all(|&x| (0..experts as i32).contains(&x)) {
        true => Ok(ids),
        false => Err(KError::InvalidArg),
    }
}

impl Transformer {
    /// Whether a step of `rows` rows at layer `layer` runs on the layer's slots: its picks never
    /// outnumber them, so it may run fused and inside a graph. True outside the store.
    pub(super) fn store_fits(&self, layer: usize, rows: i64) -> bool {
        let k = self.moe.map_or(0, |m| i64::from(m.used));
        let slots = self.store.as_ref().and_then(|st| st.slots(layer));
        slots.is_none_or(|slots| rows * k <= slots as i64)
    }

    /// Turns the store's read-ahead on or off ([`Transformer::store_ahead`]); no-op without a store.
    /// A graph captured before keeps the choice it was captured with: set it before any capture.
    pub fn set_store_ahead(&mut self, on: bool) {
        if let Some(st) = &mut self.store {
            st.ahead = on;
        }
    }

    /// Turns a long chunk's read-ahead on or off ([`Transformer::store_mixed`]; on unless
    /// LARCH_STORE_CHUNK_AHEAD=0); no-op without a store.
    pub fn set_store_chunk_ahead(&mut self, on: bool) {
        if let Some(st) = &mut self.store {
            st.chunk_ahead = on;
        }
    }

    /// How long the store's device check waits for each answer before it fails the step
    /// ([`STORE_WAIT`] unless set); no-op without a store. Takes effect at the next
    /// [`Transformer::set_store_check`].
    pub fn set_store_wait(&mut self, wait: Duration) {
        if let Some(st) = &mut self.store {
            st.wait = wait;
        }
    }

    /// Turns the store's device check on or off, on `dev` (the device the store's buffers are on):
    /// a step on a layer's slots then routes its picks on the device, which asks a host thread only
    /// for an expert not in memory and otherwise runs on, in place of the host step that stops the
    /// device at every store layer. Read-ahead is off while it is on. `Unsupported` where `dev` has
    /// no link memory (CUDA, HIP) or a slot's bytes are not whole 16-byte units; a Metal device
    /// whose compiler refuses the route turns it off at the first step. No-op without a store; the
    /// store's failure where it has one, which no new check clears. A graph captured before keeps the choice it was captured with: set it before any capture.
    pub fn set_store_check(&mut self, dev: &Device, on: bool) -> Result<(), KError> {
        let (Some(st), Some(m)) = (&mut self.store, self.moe) else {
            return Ok(());
        };
        st.status()?;
        st.check = None;
        if on {
            st.check = Some(st.start_check(dev, m.used)?);
        }
        Ok(())
    }

    /// After a step's results reach the host: a failure of the store ([`Store::status`]) in it or
    /// before it, which its results must not be used past ([`crate::Model::step_status`]).
    pub(super) fn store_status(&self) -> Result<(), KError> {
        self.store.as_ref().map_or(Ok(()), Store::status)
    }

    /// The store layer whose experts a step of `rows` rows on store layer `layer`'s slots reads
    /// ahead: the next store layer, where read-ahead is on and the step fits its slots too.
    ///
    /// Read-ahead runs that layer's router on this layer's MoE input, before the cut, into the
    /// route scratch; this layer's host step reads the guessed picks with its own, and starts
    /// reading the guessed experts the next layer is missing into its slots (over its coldest
    /// ones), behind every read a step needs now. The next layer's host step lands them before its
    /// own picks. A wrong guess costs a read and a slot, never a bit of output.
    fn store_ahead(&self, layer: usize, rows: i64) -> Option<usize> {
        let st = self
            .store
            .as_ref()
            .filter(|st| st.ahead && !st.checking())?;
        let n = st.slots.len();
        let next = (layer + 1..n).find(|&i| st.slots(i).is_some())?;
        self.store_fits(next, rows).then_some(next)
    }

    /// Where read-ahead's guess of a `rows`-row step goes in the route scratch: the logits over the
    /// route's (which the route has read by then), then the guessed ids and their weights past the
    /// route's weights, where only a host layer puts its `h`.
    fn guess_tensors(&self, rows: i64) -> Result<[Tensor<'_>; 3], KError> {
        let (Some(m), Some(route)) = (self.moe, &self.sc.route) else {
            return Err(KError::InvalidArg);
        };
        let (e, k) = (i64::from(m.experts), i64::from(m.used));
        let logits = Tensor::new(route, 0, DType::F32, &[rows, e])?;
        let (ids, weights) = route_of(
            route,
            DType::F32.bytes((rows * (e + 2 * k)) as u64),
            rows,
            k,
        )?;
        Ok([logits, ids, weights])
    }

    /// The ids layer `layer`'s experts run on, for a step on its slots ([`Transformer::store_fits`])
    /// of the MoE input `h`: the route's `ids` outside the store, else the store's, which the host
    /// step ([`Transformer::store_step`]) fills from them: eagerly now, or in a capture, after the
    /// cut whose tag names it. With read-ahead, the next store layer's router runs on `h` first.
    pub(super) fn store_ids<'a>(
        &'a self,
        s: &Stream,
        layer: usize,
        h: &Tensor,
        ids: &Tensor<'a>,
    ) -> Result<Tensor<'a>, KError> {
        let Some(st) = self.store.as_ref().filter(|st| st.slots(layer).is_some()) else {
            return Ok(*ids);
        };
        let rows = ids.shape()[0];
        if let Some(next) = self.store_ahead(layer, rows) {
            let Ffn::Moe { router, .. } = self.layers[next].ffn else {
                return Err(KError::InvalidArg);
            };
            let [logits, guess, weights] = self.guess_tensors(rows)?;
            self.gemm(s, h, &self.t(router)?, None, &logits)?;
            ops::moe_route(s, &logits, 0.0, &guess, &weights)?;
        }
        let slots = Tensor::new(&st.ids, 0, DType::I32, ids.shape())?;
        match s.capturing() {
            true => s.cut(host_tag(layer, rows, self.check.get()))?,
            false if st.route(s, layer, ids, &slots)? => {}
            false => self.store_step(s, layer, ids, rows)?,
        }
        Ok(slots)
    }

    /// A store layer's host step in a replay ([`crate::Model::run_host`]): [`Transformer::store_step`]
    /// on the route the graph left in the route scratch. `Ok(false)` for any other layer.
    pub(super) fn store_replay(
        &self,
        s: &Stream,
        layer: usize,
        rows: i64,
        live: i64,
    ) -> Result<bool, KError> {
        let in_store = (self.store.as_ref()).is_some_and(|st| st.slots(layer).is_some());
        let (Some(m), Some(route), true) = (self.moe, &self.sc.route, in_store) else {
            return Ok(false);
        };
        let (e, k) = (i64::from(m.experts), i64::from(m.used));
        let (ids, _) = route_of(route, DType::F32.bytes((rows * e) as u64), rows, k)?;
        self.store_step(s, layer, &ids, live)?;
        Ok(true)
    }

    /// The picks of `ids` (i32 `[rows, used]`) and, where `guess`, read-ahead's guessed ones: one
    /// download (one device round trip) where `ids` is the route scratch's, whose weights lie
    /// between the two.
    fn store_picks(&self, s: &Stream, ids: &Tensor, guess: bool) -> Result<[Vec<i32>; 2], KError> {
        let (rows, k) = (ids.shape()[0], ids.shape()[1]);
        let rk = (rows * k) as usize;
        if !guess {
            let mut v = vec![0i32; rk];
            s.download(ids.buffer(), ids.offset(), &mut v)?;
            return Ok([v, Vec::new()]);
        }
        let [_, g, _] = self.guess_tensors(rows)?;
        let joined = std::ptr::eq(ids.buffer(), g.buffer())
            && ids.offset() + DType::I32.bytes(2 * rk as u64) == g.offset();
        if joined {
            let mut v = vec![0i32; 3 * rk];
            s.download(ids.buffer(), ids.offset(), &mut v)?;
            let g = v[2 * rk..].to_vec();
            v.truncate(rk);
            return Ok([v, g]);
        }
        // A recording's ids, in the route log.
        let (mut v, mut gv) = (vec![0i32; rk], vec![0i32; rk]);
        s.download(ids.buffer(), ids.offset(), &mut v)?;
        s.download(g.buffer(), g.offset(), &mut gv)?;
        Ok([v, gv])
    }

    /// A store layer's host step on `ids` (i32 `[rows, used]`, the route): reads the picks of its
    /// first `live` rows, lands the layer's read-ahead, makes room for the picks in the slots,
    /// reads the missing experts from the file, starts the next store layer's read-ahead, and
    /// writes each pick's slot into the store's ids (a later row's: slot 0, whose output nothing
    /// reads).
    fn store_step(&self, s: &Stream, layer: usize, ids: &Tensor, live: i64) -> Result<(), KError> {
        let (Some(st), Some(m)) = (&self.store, self.moe) else {
            return Err(KError::InvalidArg);
        };
        let (rows, k) = (ids.shape()[0], ids.shape()[1]);
        if !(1..=rows).contains(&live) || k != i64::from(m.used) || ids.dtype() != DType::I32 {
            return Err(KError::InvalidArg);
        }
        // It moves experts between slots and the device check's tables would not follow, so a
        // later route would read a slot that holds another expert. The route takes every step on
        // the slots while the check is on (one table size, at most a link's picks, no captures).
        if st.checking() {
            return Err(KError::InvalidArg);
        }
        st.status()?;
        let next = self.store_ahead(layer, rows);
        let begun = Instant::now();
        let [mut v, g] = self.store_picks(s, ids, next.is_some())?;
        let n = (live * k) as usize;
        let mut state = st.state();
        let t = Instant::now();
        st.failed.set(Some(KError::InvalidArg));
        state.drop_chunk_ahead()?;
        state.land(s, &st.buf, layer)?;
        state.note(layer, m.experts, &v[..n]);
        let State {
            layers,
            reader,
            stats,
            pending,
            ..
        } = &mut *state;
        let l = (layers.get_mut(layer))
            .and_then(Option::as_mut)
            .ok_or(KError::InvalidArg)?;
        let p = picks(&v[..n], m.experts)?;
        let missed = p.iter().filter(|&&x| l.slot_of[x as usize] < 0).count();
        let used = l.wanted(p);
        stats.ahead_used += (l.fresh.iter().zip(&used))
            .filter(|(f, u)| **f && **u)
            .count() as u64;
        l.fresh.fill(false);
        let reads = l.place(p, usize::MAX).ok_or(KError::InvalidArg)?;
        l.count(p);
        let (pieces, to) = file_pieces(&l.regions, &reads, |_, r, j| r.at + j * r.slice);
        let needed = reader.start(&pieces, false);
        stats.steps += 1;
        stats.hits += (n - missed) as u64;
        stats.misses += missed as u64;
        stats.reads += reads.len() as u64;
        stats.bytes += pieces.iter().map(|p| p.1).sum::<u64>();
        for (i, x) in v.iter_mut().enumerate() {
            *x = match i < n {
                true => l.slot_of[*x as usize],
                false => 0,
            };
        }
        // The next layer's guess, behind this layer's reads. A read-ahead still in flight there
        // (from a step that stopped before it) lands first, so no slot takes two experts' reads.
        if let Some(next) = next {
            let gp = picks(&g[..n], m.experts)?;
            if let Some((b, to)) = pending[next].take() {
                reader.finish(b, |i, b| s.upload(&st.buf, to[i], b))?;
            }
            let l = (layers.get_mut(next))
                .and_then(Option::as_mut)
                .ok_or(KError::InvalidArg)?;
            let reads = l.place(gp, usize::MAX).ok_or(KError::InvalidArg)?;
            for &(x, _) in &reads {
                l.fresh[x as usize] = true;
            }
            let (pieces, to) = file_pieces(&l.regions, &reads, |_, r, j| r.at + j * r.slice);
            stats.ahead_reads += reads.len() as u64;
            stats.bytes += pieces.iter().map(|p| p.1).sum::<u64>();
            pending[next] = Some((reader.start(&pieces, true), to));
        }
        reader.finish(needed, |i, b| s.upload(&st.buf, to[i], b))?;
        st.failed.set(None);
        stats.read_ns += t.elapsed().as_nanos() as u64;
        stats.step_ns += begun.elapsed().as_nanos() as u64;
        s.upload(&st.ids, 0, &v)
    }

    /// A store layer's experts on `h` by the route `ids` and `weights` into `out`, for a step whose
    /// picks may outnumber the slots ([`Transformer::store_fits`]), eagerly: the experts in memory
    /// from their slots (the layer's read-ahead landed first), the missing ones read into the
    /// temporary area, through `mmvq_id_mixed`. The slots and their counts stay as they were.
    /// `Unsupported` inside a capture, which reads no file.
    #[allow(clippy::too_many_arguments)] // routed's
    pub(super) fn store_mixed(
        &self,
        s: &Stream,
        layer: usize,
        m: MoeCfg,
        h: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        out: &Tensor,
    ) -> Result<(), KError> {
        let st = self.store.as_ref().ok_or(KError::InvalidArg)?;
        if s.capturing() {
            return Err(KError::Unsupported);
        }
        if ids.shape()[1] != i64::from(m.used) || ids.dtype() != DType::I32 {
            return Err(KError::InvalidArg);
        }
        st.status()?;
        let begun = Instant::now();
        let [v, _] = self.store_picks(s, ids, false)?;
        let mut state = st.state();
        let t = Instant::now();
        st.failed.set(Some(KError::InvalidArg));
        state.land(s, &st.buf, layer)?;
        state.note(layer, m.experts, &v);
        let (table, reads) = (state.layers.get(layer))
            .and_then(Option::as_ref)
            .ok_or(KError::InvalidArg)?
            .table(picks(&v, m.experts)?);
        if reads.len() as u64 > state.temp_slots {
            return Err(KError::InvalidArg);
        }
        // The previous store layer's read-ahead lands the experts it read for this one; the step
        // reads the rest now.
        let rest = state.land_chunk(s, &st.buf, layer, &reads)?;
        let State {
            layers,
            temp,
            reader,
            stats,
            ..
        } = &mut *state;
        let l = (layers.get(layer))
            .and_then(Option::as_ref)
            .ok_or(KError::InvalidArg)?;
        let (regions, temp, slots) = (l.regions, *temp, l.slots() as u64);
        let (pieces, to) = file_pieces(&regions, &rest, |p, r, j| temp[p] + j * r.slice);
        reader.read(&pieces, |i, b| s.upload(&st.buf, to[i], b))?;
        st.failed.set(None);
        stats.bytes += pieces.iter().map(|p| p.1).sum::<u64>();
        // A long chunk reads every expert the next store layer keeps in the file ahead, behind
        // this layer's reads, while the device runs this layer's experts and the next layer up to
        // its route.
        let picks = ids.shape()[0] * i64::from(m.used);
        let long = picks >= LONG_CHUNK_ROUTES * i64::from(m.experts);
        let next = (layer + 1..st.slots.len()).find(|&i| st.slots(i).is_some());
        if st.chunk_ahead
            && long
            && let Some(next) = next
        {
            state.start_chunk(next, picks as u64)?;
        }
        let stats = &mut state.stats;
        stats.read_ns += t.elapsed().as_nanos() as u64;
        stats.step_ns += begun.elapsed().as_nanos() as u64;
        stats.temp_steps += 1;
        stats.temp_reads += reads.len() as u64;
        s.upload(&st.table, 0, &table)?;
        let table = Tensor::new(&st.table, 0, DType::I32, &[i64::from(m.experts)])?;
        let cold = (reads.len() as u64).max(1);
        let mixed = |p: usize| -> Result<Experts, KError> {
            let r = &regions[p];
            Ok(Experts {
                hot: self.t(r.w(r.at, slots))?,
                cold: Some((self.t(r.w(temp[p], cold))?, table)),
                i8: self.quant_i8,
            })
        };
        let experts = [mixed(0)?, mixed(1)?, mixed(2)?];
        let sc = [&self.sc.gate, &self.sc.up, &self.sc.act];
        routed(s, self.check_rows(), experts, sc, m, h, ids, weights, out)
    }

    /// What the SSD expert store did so far; `None` without one.
    pub fn store_stats(&self) -> Option<StoreStats> {
        let st = self.store.as_ref()?;
        if let Some(c) = &st.check {
            c.settle();
        }
        Some(st.state().stats)
    }

    /// The store buffer's bytes; 0 without one.
    pub fn store_bytes(&self) -> u64 {
        self.store.as_ref().map_or(0, |st| st.buf.bytes())
    }

    /// Keeps the store's routing profile at `path` (the model's [`Histogram::path`]): `h`, the
    /// counts the load started from, plus every pick of the store's steps, written every
    /// [`PROFILE_STEPS`] steps and when the store drops, so the next load keeps the experts this
    /// one picked most. A load that never steps writes nothing. `h`'s counts also break ties
    /// between experts of equal fading counts when a miss takes a slot ([`StoreLayer::place`]).
    /// No-op without a store; `InvalidArg` for a histogram of another shape.
    pub fn record_store_routes(&mut self, path: PathBuf, h: Histogram) -> Result<(), KError> {
        let (Some(st), Some(m)) = (&mut self.store, self.moe) else {
            return Ok(());
        };
        let n = self.cfg.n_layers as usize * m.experts as usize;
        if (h.layers, h.experts, h.counts.len()) != (self.cfg.n_layers, m.experts, n) {
            return Err(KError::InvalidArg);
        }
        let mut state = st.state();
        // LARCH_STORE_PRIOR=0 keeps the old tie-break (lowest slot), for A/B runs.
        if std::env::var("LARCH_STORE_PRIOR").as_deref() != Ok("0") {
            let e = m.experts as usize;
            for (i, l) in state.layers.iter_mut().enumerate() {
                if let Some(l) = l {
                    l.prior = h.counts[i * e..(i + 1) * e].to_vec();
                }
            }
        }
        state.profile = Some((path, h));
        Ok(())
    }
}

impl Drop for Store {
    /// Stops the answering thread, then writes the routing profile and, under
    /// LARCH_FIT_DIAGNOSTICS=1, the stats a last time, and waits for the writer.
    fn drop(&mut self) {
        if let Some(c) = self.check.take() {
            c.settle();
        }
        let writer = {
            let mut st = self.state();
            st.flush();
            std::mem::take(&mut st.writer)
        };
        drop(writer);
    }
}

impl State {
    /// A step of layer `layer` on route `picks`: counts them into the profile, and every
    /// [`PROFILE_STEPS`] steps writes it and the stats ([`State::flush`]).
    fn note(&mut self, layer: usize, experts: u32, picks: &[i32]) {
        if let Some((_, h)) = &mut self.profile {
            let at = layer * experts as usize;
            for &x in picks {
                if let Some(c) = usize::try_from(x)
                    .ok()
                    .and_then(|x| h.counts.get_mut(at + x))
                {
                    *c = c.saturating_add(1);
                }
            }
            self.dirty = true;
        }
        self.since += 1;
        if self.since >= PROFILE_STEPS {
            self.flush();
        }
    }

    /// Hands the writer a copy of the profile, if picks came since the last write, and under
    /// LARCH_FIT_DIAGNOSTICS=1 of the stats: the copy is all it does under the state's lock, on the
    /// thread that steps or answers the device ([`Writer`]).
    fn flush(&mut self) {
        self.since = 0;
        let profile = match (&self.profile, self.dirty) {
            (Some((path, h)), true) => Some((path.clone(), h.clone())),
            _ => None,
        };
        self.dirty = false;
        let stats = self.diag.then_some(self.stats);
        if profile.is_some() || stats.is_some() {
            self.writer.send(Flush { profile, stats });
        }
    }
}

/// What one [`State::flush`] hands the writer.
struct Flush {
    profile: Option<(PathBuf, Histogram)>,
    stats: Option<StoreStats>,
}

/// The thread that writes the routing profile (a whole file, synced: on macOS a full flush to the
/// SSD) and prints the stats, so a slow disk never holds the store's lock, a step or an answer the
/// device waits on. It takes the newest of the flushes waiting for it, and the store's drop waits
/// for its last one, so the file ends with the last counts. Started at the first flush.
#[derive(Default)]
struct Writer {
    to: Option<Sender<Flush>>,
    thread: Option<JoinHandle<()>>,
}

impl Writer {
    fn send(&mut self, f: Flush) {
        if self.to.is_none() {
            let (to, from) = channel();
            match std::thread::Builder::new()
                .name("larch-store-profile".into())
                .spawn(move || write_flushes(&from))
            {
                Ok(t) => (self.to, self.thread) = (Some(to), Some(t)),
                Err(e) => {
                    // Without the thread the store goes on and writes nothing: the profile only
                    // places the next load's experts.
                    eprintln!("larch_expert_store_profile,{e}");
                    return;
                }
            }
        }
        if let Some(to) = &self.to {
            // A writer that stopped (it panicked) leaves the profile as it last wrote it.
            let _ = to.send(f);
        }
    }
}

impl Drop for Writer {
    /// Waits for the flushes sent so far.
    fn drop(&mut self) {
        self.to = None;
        if let Some(t) = self.thread.take() {
            // A writer that panicked has nothing left to write.
            let _ = t.join();
        }
    }
}

/// The writer's loop: each flush (the newest of those waiting) written and printed, until the
/// store drops. A failed write warns and the store goes on: the profile only places the next
/// load's experts.
fn write_flushes(from: &Receiver<Flush>) {
    while let Ok(mut f) = from.recv() {
        for next in from.try_iter() {
            f.profile = next.profile.or(f.profile);
            f.stats = next.stats.or(f.stats);
        }
        if let Some((path, h)) = &f.profile
            && let Err(e) = h.write(path)
        {
            eprintln!("larch_expert_store_profile,{e}");
        }
        if let Some(s) = f.stats {
            eprintln!(
                "larch_expert_store_stats,steps={},temp_steps={},hits={},misses={},reads={},temp_reads={},\
                 ahead_reads={},ahead_used={},chunk_ahead={},chunk_ahead_used={},bytes={},\
                 ahead_unread_bytes={},read_ms={},step_ms={},asks={},ask_ms={},ask_max_ms={}",
                s.steps,
                s.temp_steps,
                s.hits,
                s.misses,
                s.reads,
                s.temp_reads,
                s.ahead_reads,
                s.ahead_used,
                s.chunk_ahead,
                s.chunk_ahead_used,
                s.bytes,
                s.ahead_unread_bytes,
                s.read_ns / 1_000_000,
                s.step_ns / 1_000_000,
                s.asks,
                s.ask_ns / 1_000_000,
                s.ask_max_ns / 1_000_000
            );
        }
    }
}

impl State {
    /// Lands layer `layer`'s read-ahead in flight, if any, into its slots of `buf`: the reads it
    /// started now needed, ahead of any other read-ahead.
    fn land(&mut self, s: &Stream, buf: &Buffer, layer: usize) -> Result<(), KError> {
        match self.pending.get_mut(layer).and_then(Option::take) {
            Some((b, to)) => self.reader.finish(b, |i, b| s.upload(buf, to[i], b)),
            None => Ok(()),
        }
    }

    /// Starts reading the experts store layer `layer` keeps in the file that a long chunk's `picks`
    /// routes likely pick there ([`chunk_likely`]), for its step there ([`State::land_chunk`]),
    /// behind every read a step needs now. One still in flight is dropped first.
    fn start_chunk(&mut self, layer: usize, picks: u64) -> Result<(), KError> {
        self.drop_chunk_ahead()?;
        let l = (self.layers.get(layer))
            .and_then(Option::as_ref)
            .ok_or(KError::InvalidArg)?;
        let total = l.prior.iter().fold(0u64, |a, &n| a.saturating_add(n));
        let prior = |x: u32| l.prior.get(x as usize).copied().unwrap_or(0);
        let experts: Vec<u32> = (0..l.slot_of.len() as u32)
            .filter(|&x| l.slot_of[x as usize] < 0 && chunk_likely(picks, prior(x), total))
            .collect();
        if experts.is_empty() {
            return Ok(());
        }
        let at: Vec<(u32, u32)> = experts.iter().map(|&x| (x, 0)).collect();
        let (pieces, _) = file_pieces(&l.regions, &at, |_, _, _| 0);
        self.stats.chunk_ahead += experts.len() as u64;
        self.stats.bytes += pieces.iter().map(|p| p.1).sum::<u64>();
        let batch = self.reader.start(&pieces, true);
        self.chunk_ahead = Some(ChunkAhead {
            layer,
            experts,
            batch,
        });
        Ok(())
    }

    /// Lands a long chunk's read-ahead in flight, if any, into the temporary area of `buf`, by
    /// `reads`, the (expert, place) pairs of store layer `layer`'s step there: each expert of
    /// `reads` it read for `layer`, at its place. One for another layer (its chunk stopped before
    /// that layer) lands nothing. Its reads no reader took yet of experts it does not land are
    /// dropped. The pairs of `reads` still to read.
    fn land_chunk(
        &mut self,
        s: &Stream,
        buf: &Buffer,
        layer: usize,
        reads: &[(u32, u32)],
    ) -> Result<Vec<(u32, u32)>, KError> {
        let l = (self.layers.get(layer))
            .and_then(Option::as_ref)
            .ok_or(KError::InvalidArg)?;
        let (regions, mut place) = (l.regions, vec![None; l.slot_of.len()]);
        let Some(a) = self.chunk_ahead.take() else {
            return Ok(reads.to_vec());
        };
        if a.layer == layer {
            reads.iter().for_each(|&(x, j)| place[x as usize] = Some(j));
        }
        // Each expert's gate, up and down in turn, as `file_pieces` lists them.
        let to = |i: usize| (a.experts[i / 3] as usize, i % 3);
        let mut landed = vec![false; place.len()];
        let temp = self.temp;
        let keep = |i: usize| place[to(i).0].is_some();
        let unread = self.reader.finish_some(a.batch, keep, |i, b| {
            let (x, p) = to(i);
            let j = place[x].ok_or(KError::InvalidArg)?;
            landed[x] = true;
            s.upload(buf, temp[p] + u64::from(j) * regions[p].slice, b)
        })?;
        self.stats.unread(unread);
        let rest: Vec<(u32, u32)> = (reads.iter().copied())
            .filter(|&(x, _)| !landed[x as usize])
            .collect();
        self.stats.chunk_ahead_used += (reads.len() - rest.len()) as u64;
        Ok(rest)
    }

    /// Drops a long chunk's read-ahead in flight that no step lands (its chunk stopped before the
    /// layer it reads for): its reads no reader took yet, and the rest once they are back, so its
    /// buffers come back to the reader.
    fn drop_chunk_ahead(&mut self) -> Result<(), KError> {
        if let Some(a) = self.chunk_ahead.take() {
            let unread = (self.reader).finish_some(a.batch, |_| false, |_, _| Ok(()))?;
            self.stats.unread(unread);
        }
        Ok(())
    }
}

/// A batch of reads the reader started: its id and pieces.
#[derive(Clone, Copy, Debug)]
struct Batch {
    id: u64,
    pieces: usize,
}

/// A long chunk's read-ahead ([`LONG_CHUNK_ROUTES`]): the store layer it reads for, the experts
/// that layer keeps in the file (each one's gate, up and down, as [`file_pieces`] lists them), and
/// their reads in flight.
struct ChunkAhead {
    layer: usize,
    experts: Vec<u32>,
    batch: Batch,
}

/// Reads of a file on its threads ([`READERS`] for the model file), each into a buffer that comes back
/// to be reused: a step's needed reads first, read-ahead after them.
pub(super) struct Reader {
    queue: Arc<(Mutex<Queue>, Condvar)>,
    done: Receiver<Done>,
    /// Pieces of other batches that came in while one was finishing.
    early: Vec<Done>,
    spare: Vec<Vec<u8>>,
    batches: u64,
    workers: Vec<JoinHandle<()>>,
}

#[derive(Default)]
struct Queue {
    needed: VecDeque<Job>,
    ahead: VecDeque<Job>,
    closed: bool,
}

struct Job {
    batch: u64,
    i: usize,
    at: u64,
    buf: Vec<u8>,
}

struct Done {
    batch: u64,
    i: usize,
    buf: Vec<u8>,
    ok: bool,
}

/// A reader thread's next job: a needed one first; `None` once the reader closes the queue.
fn next_job(queue: &(Mutex<Queue>, Condvar)) -> Option<Job> {
    let (lock, ready) = queue;
    let mut q = lock.lock().ok()?;
    loop {
        if let Some(j) = q.needed.pop_front().or_else(|| q.ahead.pop_front()) {
            return Some(j);
        }
        if q.closed {
            return None;
        }
        q = ready.wait(q).ok()?;
    }
}

/// A positional read of a [`Reader`]'s file: fills the buffer from the byte offset.
pub(super) type ReadAt = dyn Fn(u64, &mut [u8]) -> std::io::Result<()> + Send + Sync;

impl Reader {
    /// `threads` reader threads, named `name`-n, each filling its jobs through `read`.
    pub(super) fn new(threads: usize, name: &str, read: Arc<ReadAt>) -> std::io::Result<Reader> {
        let queue = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let (tx, done) = channel();
        let mut reader = Reader {
            queue,
            done,
            early: Vec::new(),
            spare: Vec::new(),
            batches: 0,
            workers: Vec::with_capacity(threads),
        };
        for n in 0..threads {
            let (read, queue, tx) = (Arc::clone(&read), Arc::clone(&reader.queue), tx.clone());
            // A thread that cannot start drops `reader`, which stops and joins the ones that did.
            let worker = std::thread::Builder::new()
                .name(format!("{name}-{n}"))
                .spawn(move || {
                    while let Some(mut j) = next_job(&queue) {
                        let ok = read(j.at, &mut j.buf).is_ok();
                        let (batch, i, buf) = (j.batch, j.i, j.buf);
                        if tx.send(Done { batch, i, buf, ok }).is_err() {
                            return;
                        }
                    }
                })?;
            reader.workers.push(worker);
        }
        Ok(reader)
    }

    /// Starts reading every (file offset, bytes) piece of `pieces`, as a step's needed reads, or
    /// with `ahead` behind every needed read.
    fn start(&mut self, pieces: &[(u64, u64)], ahead: bool) -> Batch {
        self.batches += 1;
        let id = self.batches;
        let (lock, ready) = &*self.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        for (i, &(at, bytes)) in pieces.iter().enumerate() {
            let mut buf = self.spare.pop().unwrap_or_default();
            buf.resize(bytes as usize, 0);
            let job = Job {
                batch: id,
                i,
                at,
                buf,
            };
            match ahead {
                true => q.ahead.push_back(job),
                false => q.needed.push_back(job),
            }
        }
        ready.notify_all();
        Batch {
            id,
            pieces: pieces.len(),
        }
    }

    /// Waits for every read of `b`, now needed (its queued ones go first), handing each piece to
    /// `land` with its index as it arrives. Every read of `b` is done before this returns: a
    /// failed one is `InvalidArg` (the file truncated or rewritten under the load), and the first
    /// error, a read's or `land`'s, ends the landing but not the reads.
    fn finish(
        &mut self,
        b: Batch,
        land: impl FnMut(usize, &[u8]) -> Result<(), KError>,
    ) -> Result<(), KError> {
        self.finish_some(b, |_| true, land).map(|_| ())
    }

    /// [`Reader::finish`] of the pieces of `b` that `keep` names by index: its read-ahead of the
    /// others that no reader took yet is dropped, and those a reader took are waited out (a failed
    /// one still fails it) but not landed. The bytes it dropped unread.
    fn finish_some(
        &mut self,
        b: Batch,
        keep: impl Fn(usize) -> bool,
        mut land: impl FnMut(usize, &[u8]) -> Result<(), KError>,
    ) -> Result<u64, KError> {
        let (mut got, mut unread) = (0, 0u64);
        {
            let mut q = (self.queue.0.lock()).unwrap_or_else(PoisonError::into_inner);
            let (mine, rest): (VecDeque<Job>, VecDeque<Job>) =
                q.ahead.drain(..).partition(|j| j.batch == b.id);
            q.ahead = rest;
            for j in mine.into_iter().rev() {
                match keep(j.i) {
                    true => q.needed.push_front(j),
                    false => {
                        (got, unread) = (got + 1, unread + j.buf.len() as u64);
                        self.spare.push(j.buf);
                    }
                }
            }
        }
        let mut first = Ok(());
        let mut take = |d: Done, spare: &mut Vec<Vec<u8>>| {
            if first.is_ok() {
                first = match (d.ok, keep(d.i)) {
                    (false, _) => Err(KError::InvalidArg),
                    (true, true) => land(d.i, &d.buf),
                    (true, false) => Ok(()),
                };
            }
            spare.push(d.buf);
        };
        let early = std::mem::take(&mut self.early);
        for d in early {
            match d.batch == b.id {
                true => (got, ()) = (got + 1, take(d, &mut self.spare)),
                false => self.early.push(d),
            }
        }
        while got < b.pieces {
            let d = self.done.recv().map_err(|_| KError::InvalidArg)?;
            match d.batch == b.id {
                true => (got, ()) = (got + 1, take(d, &mut self.spare)),
                false => self.early.push(d),
            }
        }
        first.map(|()| unread)
    }

    /// Drops the buffers kept for reuse. The load's fill reads a layer's slots in one batch and
    /// keeps every one of its buffers (hundreds of MiB of host memory on a 24 GB Mac); the steps
    /// after it read a few experts at a time and keep only the buffers they use.
    fn drop_spare(&mut self) {
        self.spare = Vec::new();
    }

    /// [`Reader::start`] then [`Reader::finish`]: `pieces` read now.
    pub(super) fn read(
        &mut self,
        pieces: &[(u64, u64)],
        land: impl FnMut(usize, &[u8]) -> Result<(), KError>,
    ) -> Result<(), KError> {
        let b = self.start(pieces, false);
        self.finish(b, land)
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        let (lock, ready) = &*self.queue;
        lock.lock().unwrap_or_else(PoisonError::into_inner).closed = true;
        ready.notify_all();
        for w in self.workers.drain(..) {
            // A reader thread that panicked has nothing left to hand back.
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::ExpertPlan;
    use crate::{Arch, Model, tiny};
    use larch_kernels::{CPU, Device};

    fn layer(resident: &[u32], experts: usize) -> StoreLayer {
        let r = Region {
            at: 0,
            slice: 34,
            dtype: DType::Q8_0,
            native: DType::Q8_0,
            nk: [1, 32],
            file: 0,
        };
        StoreLayer::new([r; 3], resident, experts)
    }

    /// A planes store's read of a whole expert lands as `planes::repack` writes it, a read outside
    /// every repack lands as read, and a read that only meets an expert is refused.
    #[test]
    fn reads_repack_whole_experts() {
        let tile = 64 * 34u64;
        let span = planes::Span {
            off: 1000,
            bytes: 2 * tile,
            tile,
            native: DType::Q8_0,
            k: 32,
        };
        let packs = [Repack {
            start: 1000,
            end: 1000 + 2 * tile,
            slice: tile,
            span,
        }];
        let native: Vec<u8> = (0..tile).map(|i| (i * 7 % 251) as u8).collect();
        let mut want = native.clone();
        planes::repack(&span, &mut want).unwrap();
        assert_ne!(want, native);
        let mut got = native.clone();
        repack_read(&packs, 1000 + tile, &mut got).unwrap();
        assert_eq!(got, want);
        let mut other = native.clone();
        repack_read(&packs, 1000 + 2 * tile, &mut other).unwrap();
        assert_eq!(other, native);
        assert!(repack_read(&packs, 1001, &mut native.clone()).is_err());
        assert!(repack_read(&packs, 1000, &mut native[..34].to_vec()).is_err());
    }

    /// A prompt step may queue a layer's calls before the device runs the first, so an ask of any
    /// call after the last counted one is in flight, through the values' wrap.
    #[test]
    fn every_queued_call_is_in_flight() {
        let calls = |from: u32, n: usize| {
            std::iter::successors(Some(from), |&v| Some(next_value(v)))
                .skip(1)
                .take(n)
                .collect::<Vec<_>>()
        };
        for from in [0, 256, u32::MAX - 255 - 512] {
            let c = calls(from, 4);
            let last = c[3];
            assert!(c.iter().all(|&v| in_flight(from, last, v)), "{from}: {c:?}");
            assert!(!in_flight(from, last, from) && !in_flight(from, last, next_value(last)));
            assert!(!in_flight(from, last, 0) && !in_flight(last, last, last));
            // One counted: the first is no longer in flight, the rest are.
            assert!(!in_flight(c[0], last, c[0]) && in_flight(c[0], last, c[1]));
        }
    }

    /// The writer writes the newest profile it was handed, and its drop waits for it.
    #[test]
    fn the_writer_keeps_the_last_profile() {
        let dir = std::env::temp_dir().join(format!("larch-store-writer-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.experts");
        let mut w = Writer::default();
        for n in 1..=3u64 {
            let mut h = Histogram::uniform(7, 2, 4);
            h.counts.fill(n);
            w.send(Flush {
                profile: Some((path.clone(), h)),
                stats: None,
            });
        }
        // A flush with no new picks keeps the last profile.
        w.send(Flush {
            profile: None,
            stats: None,
        });
        drop(w);
        let got = Histogram::read(&path, 7, 2, 4).expect("a profile");
        assert!(got.counts.iter().all(|&c| c == 3), "{:?}", got.counts);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The device check's wait becomes polls at the device's rate: none for no wait, and more for
    /// a longer one.
    #[test]
    fn the_wait_becomes_polls() {
        let dev = Device::open(CPU).unwrap();
        let slots = Buffer::alloc(&dev, 16).unwrap();
        assert_eq!(spin_for(&dev, &slots, Duration::ZERO), Ok(1));
        let short = spin_for(&dev, &slots, Duration::from_millis(1)).unwrap();
        let long = spin_for(&dev, &slots, Duration::from_secs(10)).unwrap();
        assert!(long > short && short >= 1, "{short} {long}");
    }

    /// Calls that waited behind another app's work do not shorten the wait: the shortest one gives
    /// the device's rate.
    #[test]
    fn a_busy_device_does_not_shorten_the_wait() {
        let ms = Duration::from_millis;
        let quiet = polls_in(STORE_WAIT, [ms(20); 3]);
        assert_eq!(quiet, 50 * CALIBRATE);
        assert_eq!(polls_in(STORE_WAIT, [ms(900), ms(20), ms(350)]), quiet);
        let slow = Duration::from_secs(90);
        assert_eq!(polls_in(ms(1), [slow; 3]), 1, "at least one poll");
    }

    /// A pick in memory keeps its slot, a missing one takes the coldest slot the step leaves, and
    /// picks past the slots change nothing.
    #[test]
    fn a_miss_takes_the_coldest_slot_the_step_leaves() {
        let mut l = layer(&[0, 1, 2], 6);
        l.count(&[0, 0, 0, 1, 2, 2]);
        // 1 is the coldest, but this step picks it: 2 goes.
        assert_eq!(l.place(&[1, 4, 1], usize::MAX), Some(vec![(4, 2)]));
        assert_eq!(l.slot_of, vec![0, 1, -1, -1, 2, -1]);
        assert_eq!(l.held, vec![0, 1, 4]);
        assert_eq!(
            l.place(&[3, 5, 0, 1], usize::MAX),
            None,
            "4 experts, 3 slots"
        );
        assert_eq!(l.held, vec![0, 1, 4]);
        // 1 has 1 pick and 4 none: 4 goes.
        assert_eq!(l.place(&[5], usize::MAX), Some(vec![(5, 2)]));
        // Ties go to the lowest slot: 0 (3 picks) stays; 1 and 5 have 1 and 1.
        l.count(&[5]);
        assert_eq!(l.place(&[2, 3], usize::MAX), Some(vec![(2, 1), (3, 2)]));
        assert_eq!(l.held, vec![0, 2, 3]);
    }

    /// Between equal fading counts, the profile's least-picked expert loses its slot first; the
    /// fading count still comes first, and a layer without a profile keeps the lowest-slot rule.
    #[test]
    fn the_profile_breaks_ties_between_equal_counts() {
        let mut l = layer(&[0, 1, 2], 6);
        l.prior = vec![50, 10, 90, 0, 0, 0];
        // All three counts are 0: 1 has the fewest profile picks, though slot 0 is lowest.
        assert_eq!(l.place(&[3], usize::MAX), Some(vec![(3, 1)]));
        // A fading count beats the profile: 2 (profile 90, no picks) goes before 0 (1 pick).
        l.count(&[0, 3]);
        assert_eq!(l.place(&[4], usize::MAX), Some(vec![(4, 2)]));
        let mut plain = layer(&[0, 1, 2], 6);
        assert_eq!(plain.place(&[3], usize::MAX), Some(vec![(3, 0)]));
    }

    /// A placement of at most `most` experts takes the first missing ones, and the next placement
    /// of the same picks takes the rest without evicting them: a device-checked call's rounds.
    #[test]
    fn a_short_placement_leaves_the_rest_for_the_next_round() {
        let mut l = layer(&[0, 1, 2], 6);
        l.count(&[0, 0]);
        assert_eq!(l.place(&[4, 3, 0], 1), Some(vec![(3, 1)]));
        assert_eq!(l.place(&[4, 3, 0], 1), Some(vec![(4, 2)]));
        assert_eq!(l.place(&[4, 3, 0], 1), Some(vec![]));
        assert_eq!(l.held, vec![0, 3, 4]);
    }

    /// Counts halve each FADE_PICKS picks, so an old favourite cools.
    #[test]
    fn counts_fade() {
        let mut l = layer(&[0, 1], 4);
        l.count(&vec![0; FADE_PICKS as usize - 1]);
        assert_eq!(l.score[0], FADE_PICKS - 1);
        l.count(&[1]);
        assert_eq!(
            (l.score[0], l.score[1], l.picks),
            ((FADE_PICKS - 1) / 2, 0, 0)
        );
    }

    /// A step through the temporary area reads only the picked experts left in the file, in
    /// ascending order, and leaves the slots as they were.
    #[test]
    fn the_table_sends_missing_picks_to_the_temporary_area() {
        let l = layer(&[3, 0], 5);
        let (table, reads) = l.table(&[4, 0, 2, 4]);
        assert_eq!(table, vec![1, -1, -1, 0, -2]);
        assert_eq!(reads, vec![(2, 0), (4, 1)]);
        assert_eq!(l.held, vec![3, 0]);
    }

    /// Picks out of range are refused before any table reads them.
    #[test]
    fn picks_stay_in_range() {
        assert!(picks(&[0, 3], 4).is_ok());
        assert_eq!(picks(&[0, 4], 4), Err(KError::InvalidArg));
        assert_eq!(picks(&[-1], 4), Err(KError::InvalidArg));
    }

    /// A replay's host step, run by its cut's tag: it reads the picks of the live rows the graph left
    /// in the route scratch, reads the missing expert from the file into the coldest slot the step
    /// leaves, and writes each live pick's slot into the store's ids, a padding row's slot 0.
    #[test]
    fn a_replayed_host_step_reads_a_missing_expert_into_a_slot() {
        let path = std::env::temp_dir().join(format!("larch-store-{}.gguf", std::process::id()));
        std::fs::write(&path, tiny::gguf(Arch::Qwen3Moe, 3)).unwrap();
        let dev = Device::open(CPU).unwrap();
        let s = Stream::new(&dev).unwrap();
        let plan = ExpertPlan {
            resident: vec![vec![0, 1, 2], vec![3, 2, 1]],
            dynamic: false,
            store: true,
        };
        let m = Transformer::load_cached(&path, &dev, &s, 8, &plan).unwrap();
        let file = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let st = m.store.as_ref().unwrap();
        // Layer 0's slots hold 0, 1 and 2, as read at the load.
        let slot_bytes = |p: usize, j: u64| {
            let state = st.state();
            let r = state.layers[0].as_ref().unwrap().regions[p];
            let mut got = vec![0u8; r.slice as usize];
            s.download(&st.buf, r.at + j * r.slice, &mut got).unwrap();
            let x = state.layers[0].as_ref().unwrap().held[j as usize];
            let at = (r.file + u64::from(x) * r.slice) as usize;
            (got, file[at..at + r.slice as usize].to_vec())
        };
        for (p, j) in (0..3).flat_map(|p| (0..3).map(move |j| (p, j))) {
            let (got, want) = slot_bytes(p, j);
            assert!(got == want, "projection {p}, slot {j} at the load");
        }
        // Two rows, one live: row 0 picks 3 (missing) and 1; the padding row 0 and 2.
        let (rows, e) = (2i64, i64::from(tiny::EXPERTS));
        let at = DType::F32.bytes((rows * e) as u64);
        s.upload(m.sc.route.as_ref().unwrap(), at, &[3i32, 1, 0, 2])
            .unwrap();
        Model::run_host(&m, &s, host_tag(0, rows, false), 1).unwrap();
        let mut ids = [9i32; 4];
        s.download(&st.ids, 0, &mut ids).unwrap();
        // 0 and 2 have no picks: 3 takes slot 0, the lower.
        assert_eq!(ids, [0, 1, 0, 0]);
        assert_eq!(st.state().layers[0].as_ref().unwrap().held, [3, 1, 2]);
        for p in 0..3 {
            let (got, want) = slot_bytes(p, 0);
            assert!(got == want, "projection {p}: expert 3's bytes in slot 0");
        }
        let stats = m.store_stats().unwrap();
        assert_eq!(
            (stats.steps, stats.hits, stats.misses, stats.reads),
            (1, 1, 1, 1)
        );
    }

    /// Read-ahead waits behind needed reads, and a batch finished out of order still lands every
    /// piece: a batch finished first keeps the other's pieces that come in meanwhile.
    #[test]
    fn batches_land_whole_in_any_order() {
        let path = std::env::temp_dir().join(format!("larch-reader-{}.gguf", std::process::id()));
        let bytes = tiny::gguf(Arch::Qwen3Moe, 5);
        std::fs::write(&path, &bytes).unwrap();
        let (file, _) = ModelFile::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let read = move |at, buf: &mut [u8]| file.read_exact_at_shared(at, buf);
        let mut r = Reader::new(READERS, "larch-store", Arc::new(read)).unwrap();
        let pieces =
            |from: u64| -> Vec<(u64, u64)> { (0..40).map(|i| (from + i * 97, 64)).collect() };
        let (a, b) = (pieces(0), pieces(5000));
        let ahead = r.start(&a, true);
        let needed = r.start(&b, false);
        for (batch, want) in [(needed, &b), (ahead, &a)] {
            let mut got = vec![None; want.len()];
            r.finish(batch, |i, d| {
                got[i] = Some(d.to_vec());
                Ok(())
            })
            .unwrap();
            for (i, &(at, n)) in want.iter().enumerate() {
                let at = at as usize;
                assert_eq!(
                    got[i].as_deref(),
                    Some(&bytes[at..at + n as usize]),
                    "piece {i}"
                );
            }
        }
        assert!(r.early.is_empty());
        // Past the file's end: InvalidArg, after every read is back.
        let past = [(bytes.len() as u64 - 8, 64), (0, 8)];
        assert_eq!(r.read(&past, |_, _| Ok(())), Err(KError::InvalidArg));
        assert!(r.early.is_empty());
        // Every buffer came back for reuse; dropped, the next read makes its own.
        assert_eq!(r.spare.len(), a.len() + b.len());
        r.drop_spare();
        assert!(r.spare.is_empty());
        // Two readers may hand the pieces back in either order.
        let mut got = vec![Vec::new(); 2];
        r.read(&a[..2], |i, d| {
            got[i] = d.to_vec();
            Ok(())
        })
        .unwrap();
        assert_eq!(got.concat(), [&bytes[0..64], &bytes[97..161]].concat());
        assert_eq!(r.spare.len(), 2);
    }

    /// A partial finish drops the queued read-ahead of the pieces it does not keep, waits out the
    /// ones a reader took, and lands only the kept ones: with every reader held on its first
    /// piece, the queued odd pieces are never read, and it says so by their bytes (so the store's
    /// `bytes` counts only reads that ran).
    #[test]
    fn a_partial_finish_drops_the_queued_reads_it_does_not_keep() {
        let bytes: Arc<Vec<u8>> = Arc::new((0..4096u32).map(|i| (i * 7 % 251) as u8).collect());
        // Whether the readers may go on, and the reads begun so far.
        let gate = Arc::new((Mutex::new((false, 0usize)), Condvar::new()));
        let (b2, g2) = (Arc::clone(&bytes), Arc::clone(&gate));
        let read = move |at: u64, buf: &mut [u8]| {
            let (lock, cv) = &*g2;
            let mut g = lock.lock().unwrap();
            g.1 += 1;
            cv.notify_all();
            while !g.0 {
                g = cv.wait(g).unwrap();
            }
            let at = at as usize;
            buf.copy_from_slice(&b2[at..at + buf.len()]);
            Ok(())
        };
        let mut r = Reader::new(READERS, "larch-store", Arc::new(read)).unwrap();
        let n = READERS + 12;
        let pieces: Vec<(u64, u64)> = (0..n as u64).map(|i| (i * 64, 64)).collect();
        let b = r.start(&pieces, true);
        let (lock, cv) = &*gate;
        let mut g = lock.lock().unwrap();
        while g.1 < READERS {
            g = cv.wait(g).unwrap();
        }
        drop(g);
        // The readers go on once the finish has its pieces in hand: none of them takes another
        // before then.
        let keep = |i: usize| {
            lock.lock().unwrap().0 = true;
            cv.notify_all();
            i.is_multiple_of(2)
        };
        let mut got = vec![None; n];
        let unread = r
            .finish_some(b, keep, |i, d| {
                got[i] = Some(d.to_vec());
                Ok(())
            })
            .unwrap();
        assert_eq!(unread, 6 * 64, "the queued odd pieces' bytes");
        for (i, &(at, len)) in pieces.iter().enumerate() {
            let at = at as usize;
            let want = i
                .is_multiple_of(2)
                .then(|| bytes[at..at + len as usize].to_vec());
            assert_eq!(got[i], want, "piece {i}");
        }
        // The readers' first pieces, then the queued even ones.
        assert_eq!(lock.lock().unwrap().1, READERS + 6);
        assert!(r.early.is_empty());
        assert_eq!(r.spare.len(), n);
    }

    /// A long chunk's read-ahead lands the experts the next layer's step picked from the file at
    /// their places in the temporary area, and leaves the step only the rest to read. One for
    /// another layer (a chunk that stopped before it) lands nothing, and a slot step drops one
    /// still in flight.
    #[test]
    fn a_chunk_read_ahead_lands_the_picked_experts() {
        let path = std::env::temp_dir().join(format!("larch-chunk-{}.gguf", std::process::id()));
        std::fs::write(&path, tiny::gguf(Arch::Qwen3Moe, 3)).unwrap();
        let dev = Device::open(CPU).unwrap();
        let s = Stream::new(&dev).unwrap();
        let plan = ExpertPlan {
            resident: vec![vec![0, 1], vec![3, 2]],
            dynamic: false,
            store: true,
        };
        let m = Transformer::load_cached(&path, &dev, &s, 8, &plan).unwrap();
        let file = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let st = m.store.as_ref().unwrap();
        // Expert `x`'s bytes of layer `layer` at place `j` of the temporary area, and in the file.
        let placed = |state: &State, layer: usize, x: u64, j: u64| {
            let l = state.layers[layer].as_ref().unwrap();
            (0..3).all(|p| {
                let r = l.regions[p];
                let mut got = vec![0u8; r.slice as usize];
                s.download(&st.buf, state.temp[p] + j * r.slice, &mut got)
                    .unwrap();
                let at = (r.file + x * r.slice) as usize;
                got == file[at..at + r.slice as usize]
            })
        };
        let mut state = st.state();
        // Layer 1 keeps 3 and 2 in memory: the read-ahead reads 0 and 1. Its step picks 1 (read
        // ahead) and 3 (in memory), and 0 is left unpicked.
        state.start_chunk(1, 4).unwrap();
        let (_, reads) = state.layers[1].as_ref().unwrap().table(&[1, 3, 3, 1]);
        assert_eq!(reads, vec![(1, 0)]);
        assert_eq!(state.land_chunk(&s, &st.buf, 1, &reads).unwrap(), vec![]);
        assert!(placed(&state, 1, 1, 0), "layer 1's expert 1 at place 0");
        assert_eq!(
            (state.stats.chunk_ahead, state.stats.chunk_ahead_used),
            (2, 1)
        );
        // One for layer 1, landed at layer 0 (which keeps 0 and 1): nothing lands, both of layer
        // 0's picks in the file are left to read, and place 0 keeps what it held.
        state.start_chunk(1, 4).unwrap();
        let (_, reads) = state.layers[0].as_ref().unwrap().table(&[2, 3]);
        assert_eq!(reads, vec![(2, 0), (3, 1)]);
        assert_eq!(state.land_chunk(&s, &st.buf, 0, &reads).unwrap(), reads);
        assert!(placed(&state, 1, 1, 0), "place 0 as it was");
        assert!(state.chunk_ahead.is_none());
        assert_eq!(state.stats.chunk_ahead_used, 1);
        // A slot step drops one in flight.
        state.start_chunk(1, 4).unwrap();
        drop(state);
        let (rows, e) = (1i64, i64::from(tiny::EXPERTS));
        let at = DType::F32.bytes((rows * e) as u64);
        s.upload(m.sc.route.as_ref().unwrap(), at, &[0i32, 1])
            .unwrap();
        Model::run_host(&m, &s, host_tag(0, rows, false), 1).unwrap();
        let state = st.state();
        assert!(state.chunk_ahead.is_none());
        assert!(state.reader.early.is_empty());
        assert_eq!(state.stats.chunk_ahead, 6);
    }

    /// A long chunk reads ahead only the file's experts its picks likely pick by the routing
    /// profile, all of them without one, and starts nothing where none is likely.
    #[test]
    fn a_chunk_reads_ahead_the_experts_its_picks_likely_pick() {
        assert!(super::chunk_likely(4, 0, 0), "no profile: every expert");
        assert!(super::chunk_likely(100, 1, 100) && !super::chunk_likely(99, 1, 100));
        assert!(super::chunk_likely(u64::MAX, u64::MAX, u64::MAX));
        let path = std::env::temp_dir().join(format!("larch-likely-{}.gguf", std::process::id()));
        std::fs::write(&path, tiny::gguf(Arch::Qwen3Moe, 3)).unwrap();
        let dev = Device::open(CPU).unwrap();
        let s = Stream::new(&dev).unwrap();
        let plan = ExpertPlan {
            resident: vec![vec![0, 1], vec![3, 2]],
            dynamic: false,
            store: true,
        };
        let m = Transformer::load_cached(&path, &dev, &s, 8, &plan).unwrap();
        std::fs::remove_file(&path).unwrap();
        let st = m.store.as_ref().unwrap();
        let mut state = st.state();
        // Layer 1 keeps 0 and 1 in the file; the profile gives 0 1 of 100 picks and 1 99.
        state.layers[1].as_mut().unwrap().prior = vec![1, 99, 0, 0];
        let ahead = |state: &mut State, picks| {
            state.start_chunk(1, picks).unwrap();
            let experts = state.chunk_ahead.as_ref().map(|a| a.experts.clone());
            state.drop_chunk_ahead().unwrap();
            experts
        };
        assert_eq!(ahead(&mut state, 4), Some(vec![1]));
        assert_eq!(ahead(&mut state, 100), Some(vec![0, 1]));
        assert_eq!(state.stats.chunk_ahead, 3);
        state.layers[1].as_mut().unwrap().prior = vec![0, 0, 50, 50];
        assert_eq!(ahead(&mut state, 1 << 20), None, "neither in the profile");
        assert_eq!(state.stats.chunk_ahead, 3);
    }

    /// With read-ahead, a replayed host step reads the next store layer's guessed picks with its
    /// own (one download), starts reading the guessed expert that layer is missing into its coldest
    /// slot, and that layer's host step lands it before its picks, which then hit.
    #[test]
    fn a_replayed_step_reads_the_next_layer_ahead() {
        let path = std::env::temp_dir().join(format!("larch-ahead-{}.gguf", std::process::id()));
        std::fs::write(&path, tiny::gguf(Arch::Qwen3Moe, 3)).unwrap();
        let dev = Device::open(CPU).unwrap();
        let s = Stream::new(&dev).unwrap();
        let plan = ExpertPlan {
            resident: vec![vec![0, 1, 2], vec![3, 2, 1]],
            dynamic: false,
            store: true,
        };
        let mut m = Transformer::load_cached(&path, &dev, &s, 8, &plan).unwrap();
        m.set_store_ahead(true);
        let file = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let (e, k) = (u64::from(tiny::EXPERTS), u64::from(tiny::EXPERTS_USED));
        let route = m.sc.route.as_ref().unwrap();
        // One row: layer 0 picks 0 and 1 (both in memory); the guess for layer 1, 0 and 2.
        s.upload(route, DType::F32.bytes(e), &[0i32, 1]).unwrap();
        s.upload(route, DType::F32.bytes(e + 2 * k), &[0i32, 2])
            .unwrap();
        Model::run_host(&m, &s, host_tag(0, 1, false), 1).unwrap();
        let st = m.store.as_ref().unwrap();
        let stats = m.store_stats().unwrap();
        assert_eq!((stats.misses, stats.ahead_reads), (0, 1));
        assert_eq!(st.state().layers[1].as_ref().unwrap().held, [0, 2, 1]);
        assert!(st.state().pending[1].is_some());
        // Layer 1 picks the guess: its read-ahead lands, and both hit.
        s.upload(route, DType::F32.bytes(e), &[2i32, 0]).unwrap();
        Model::run_host(&m, &s, host_tag(1, 1, false), 1).unwrap();
        let stats = m.store_stats().unwrap();
        assert_eq!((stats.hits, stats.misses, stats.ahead_used), (4, 0, 1));
        let mut ids = [9i32; 2];
        s.download(&st.ids, 0, &mut ids).unwrap();
        assert_eq!(ids, [1, 0]);
        let state = st.state();
        assert!(state.pending[1].is_none());
        for r in state.layers[1].as_ref().unwrap().regions {
            let mut got = vec![0u8; r.slice as usize];
            s.download(&st.buf, r.at, &mut got).unwrap();
            let at = r.file as usize;
            assert!(got == file[at..at + r.slice as usize], "expert 0 in slot 0");
        }
    }
}
