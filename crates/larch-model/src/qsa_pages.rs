//! Qwen 4's history pages on the SSD (`LARCH_QSA_PAGES`), the fetch step of the 6 Dec design: a decode
//! step's sparse attention reads the picked blocks of pages off the GPU from a page file. Per sparse
//! layer, `larch_qsa_select` writes the picks; two store routes (`larch_moe_store_route`, one into the
//! pool's K and one into its V, since a route copies into one buffer) map each pick through the layer's
//! table (block -> pool slot, < 0 for a page off the GPU) and stop the GPU for the host only while a pick
//! has no slot; the answering thread reads the missing pages into a hot cache of pool blocks carved off
//! the top of the pool ([`crate::Model::page_cache_blocks`]); `larch_qsa_attn_located` attends to the
//! slots. Those are the bytes `larch_qsa_attn` reads, from other places, so the output is the same.
//!
//! In this step the pages off the GPU stay in the pool too: every page but the first [`FIRST_TOKENS`]
//! tokens' and the newest `LARCH_QSA_PAGES_KEEP` is forced off, so the fetch step runs as it will once
//! they leave, and its speed and output can be checked against the fused path. Freeing their blocks
//! (the index plane out of the pool, the fit) is the next step.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use larch_kernels::ops::{self, StoreRoute, store_link};
use larch_kernels::{Buffer, DType, KError, KvPool, Link, Stream, Tensor};

use super::store::{Reader, SPIN, SPIN_FOR, Shared, next_value};

/// The first tokens of a sequence, whose pages always stay in the pool (the design keeps the first
/// 2,048 tokens, which every row's picks keep coming back to), where `LARCH_QSA_PAGES` sets no other.
const FIRST_TOKENS: u32 = 2048;

/// Pages one call stages at most; each of the staging's K and V halves holds this many pages.
const STAGED_PAGES: u32 = 1024;

/// Reader threads of the page file: the 6 Dec SSD probe read 32 KiB pages at 5.3 GB/s with 32 in flight.
const READERS: usize = 32;

/// Rows a routed call takes at most (its picks and its located slots).
const ROWS: u32 = 2;

/// Pool blocks one download of a layer's K or V covers at most when pages go to the page file. A
/// sequence's blocks need not be consecutive in the pool, and each download waits for the GPU
/// (about 0.19 ms on the M5): the 7 Dec Mac runs spent 6.7 s downloading 28k tokens' pages one
/// page, layer and half at a time. A window downloads every block between its pages too, so it
/// holds 64 (1 MiB a layer and half on m18, its pages 20 MiB).
const WINDOW_BLOCKS: u32 = 64;

/// Qwen 4's history pages on the SSD ([`crate::Transformer::set_qsa_pages`], or `LARCH_QSA_PAGES` at
/// load).
#[derive(Clone, Debug, PartialEq)]
pub struct QsaPages {
    /// Pool blocks of the hot cache, shared by every sparse layer: each layer has its own slot `c` of
    /// each, so a block holds one page of every layer.
    pub cache: u32,
    /// The newest pages a sequence keeps in the pool; `None` keeps every page (the split path with no
    /// read, its own control).
    pub keep: Option<u32>,
    /// The first tokens a sequence keeps in the pool: whole pages, rounded down.
    pub first_tokens: u32,
    /// The page file's folder.
    pub dir: PathBuf,
}

impl QsaPages {
    /// `LARCH_QSA_PAGES=<cache blocks>`, `LARCH_QSA_PAGES_KEEP=<newest pages>|all` (128 when unset),
    /// `LARCH_QSA_PAGES_DIR=<folder>` (the temp folder when unset); `None` when off or unparsable.
    pub(super) fn read(var: impl Fn(&str) -> Option<String>) -> Option<QsaPages> {
        let cache = var("LARCH_QSA_PAGES")?
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|&n| n > 0)?;
        let keep = match var("LARCH_QSA_PAGES_KEEP").as_deref().map(str::trim) {
            None => Some(128),
            Some("all") => None,
            Some(n) => Some(n.parse::<u32>().ok()?),
        };
        let dir = var("LARCH_QSA_PAGES_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        Some(QsaPages {
            cache,
            keep,
            first_tokens: FIRST_TOKENS,
            dir,
        })
    }
}

/// The page store of a model's sparse layers: off until the engine hands it its cache
/// ([`Pages::start`]).
pub(super) struct Pages {
    env: QsaPages,
    block: u32,
    top: u32,
    /// Per KV layer, its rank among the sparse layers.
    rank: Vec<Option<usize>>,
    on: Option<On>,
}

/// A started page store.
struct On {
    /// Each route's header, picks and copies, then each route's table.
    link: Buffer,
    staging: Buffer,
    /// i32 `[ROWS, top]`: the picks, the K route's slots, the V route's (the same).
    picks: Buffer,
    located: Buffer,
    spare: Buffer,
    shared: Arc<Shared>,
    state: Arc<Mutex<State>>,
    /// Per route (rank r's K route is 2 r, its V route 2 r + 1), its header's and its table's byte
    /// offsets in `link`.
    at: Vec<(u64, u64)>,
    max_picks: u32,
    max_copies: u32,
    /// Table entries: the pool's positions over the QSA block.
    entries: u32,
    /// This step routes its decode row.
    routed: std::cell::Cell<bool>,
    /// Off for good once the device refused the route.
    refused: std::cell::Cell<bool>,
    answerer: Option<JoinHandle<()>>,
}

/// What the stepping thread and the answering thread share behind a lock.
struct State {
    file: File,
    path: PathBuf,
    /// Bytes of one page of one layer in K (and in V).
    half: u64,
    /// The pool's bytes per layer in K (and V), and per position.
    layer_bytes: u64,
    row: u64,
    block_tokens: u32,
    cache: Range<u32>,
    layers: Vec<Cache>,
    seq: Option<SeqPages>,
    reader: Reader,
    stats: PageStats,
}

/// One sparse layer's slots of the hot cache.
struct Cache {
    kv_layer: u32,
    /// Per slot, the page it holds, and the step it was last picked.
    held: Vec<Option<u32>>,
    used: Vec<u64>,
    slot_of: HashMap<u32, u32>,
    /// Pages the K route staged that the V route still has to copy: (page, slot, V staging byte).
    pending: Vec<(u32, u32, u64)>,
    /// Pages the K route's call in flight placed, whose slots it evicted (page, victim page).
    evicted: Vec<(u32, Option<u32>)>,
}

/// The sequence the store routes: its pool block per page, its pages in the file, the end of its
/// pages off the GPU, the table entries set, and its length at the last routed step.
struct SeqPages {
    blocks: Vec<i32>,
    written: u32,
    off: u32,
    entries: u32,
    len: u32,
}

/// The fetch step's counts since the store started, printed as `larch_qsa_pages_stats` every
/// [`STATS_STEPS`] routed steps and when the store stops (`larch serve` may stop without dropping the
/// model).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageStats {
    /// Routed steps, the K routes' picks, the pages they missed and read, and every route's asks.
    pub steps: u64,
    pub picks: u64,
    pub misses: u64,
    pub asks: u64,
    pub pages_read: u64,
    pub bytes_read: u64,
    pub read_ns: u64,
    pub ask_ns: u64,
    /// Pages written to the page file, every sparse layer's K and V.
    pub pages_written: u64,
    pub write_ns: u64,
    /// The engine thread's time in the host step before each routed pass, writes included.
    pub prepare_ns: u64,
}

/// Routed steps between two stats lines.
const STATS_STEPS: u64 = 256;

impl PageStats {
    fn print(&self) {
        let ms = |ns: u64| ns as f64 / 1e6;
        eprintln!(
            "larch_qsa_pages_stats,steps={},picks={},misses={},asks={},pages_read={},mb_read={:.1},read_ms={:.1},ask_ms={:.1},pages_written={},write_ms={:.1},prepare_ms={:.1}",
            self.steps,
            self.picks,
            self.misses,
            self.asks,
            self.pages_read,
            self.bytes_read as f64 / 1e6,
            ms(self.read_ns),
            ms(self.ask_ns),
            self.pages_written,
            ms(self.write_ns),
            ms(self.prepare_ns),
        );
    }
}

impl Pages {
    /// The store of a model whose sparse layers sit at `layers` (by KV layer), or `None` where
    /// `LARCH_QSA_PAGES` is off.
    pub fn new(env: Option<QsaPages>, layers: &[bool], block: u32, top: u32) -> Option<Pages> {
        let env = env?;
        let mut n = 0;
        let mut rank = Vec::with_capacity(layers.len());
        for &sparse in layers {
            rank.push(sparse.then_some(n));
            n += usize::from(sparse);
        }
        (n > 0 && block > 0 && top > 0).then_some(Pages {
            env,
            block,
            top,
            rank,
            on: None,
        })
    }

    /// Pool blocks the store asks for.
    pub fn cache_blocks(&self) -> u32 {
        self.env.cache
    }

    /// Starts the store on pool blocks `cache` of a pool of `cache.end` blocks of `block_tokens`
    /// positions, `row` bytes each (f16 K or V of every head): its link, staging and answering thread.
    pub fn start(
        &mut self,
        s: &Stream,
        cache: Range<u32>,
        block_tokens: u32,
        row: u64,
    ) -> Result<(), KError> {
        let ranks = self.rank.iter().flatten().count();
        let cache_n = cache.end.checked_sub(cache.start).filter(|&n| n > 0);
        if cache_n.is_none() || !block_tokens.is_multiple_of(self.block) || row == 0 {
            return Err(KError::InvalidArg);
        }
        self.on = None;
        let dev = s.device();
        let max_picks = ROWS * self.top;
        let max_copies = STAGED_PAGES;
        let entries = cache.end * (block_tokens / self.block);
        let head = store_link::bytes(max_picks, max_copies).next_multiple_of(8);
        let table = u64::from(entries) * 4;
        let routes = 2 * ranks as u64;
        let mut at = Vec::new();
        for r in 0..routes {
            at.push((r * head, routes * head + r * table));
        }
        let (link, host) = Buffer::alloc_link(dev, routes * (head + table))?;
        // Every table entry starts off the GPU (-1): the first routed step sets them.
        for r in 0..routes {
            for e in 0..u64::from(entries) {
                host.store(at[r as usize].1 / 4 + e, -1i32 as u32, Ordering::Relaxed);
            }
        }
        let half = u64::from(block_tokens) * row;
        let (staging, staged) = Buffer::alloc_link(dev, 2 * u64::from(STAGED_PAGES) * half)?;
        let pick_bytes = DType::I32.bytes(u64::from(max_picks));
        let path = self
            .env
            .dir
            .join(format!("larch-qsa-pages-{}.bin", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .map_err(|_| KError::InvalidArg)?;
        #[cfg(target_os = "macos")]
        if let Err(e) = larch_sys::no_page_cache(&file) {
            eprintln!("larch: the history pages go through the page cache ({e})");
        }
        let reads = file.try_clone().map_err(|_| KError::InvalidArg)?;
        let read = move |at: u64, buf: &mut [u8]| crate::gguf::read_exact_at(&reads, at, buf);
        let reader =
            Reader::new(READERS, "larch-pages", Arc::new(read)).map_err(|_| KError::InvalidArg)?;
        let n = cache_n.unwrap_or(0) as usize;
        let layers = (self.rank.iter().enumerate())
            .filter(|(_, r)| r.is_some())
            .map(|(l, _)| Cache {
                kv_layer: l as u32,
                held: vec![None; n],
                used: vec![0; n],
                slot_of: HashMap::new(),
                pending: Vec::new(),
                evicted: Vec::new(),
            })
            .collect();
        let state = Arc::new(Mutex::new(State {
            file,
            path,
            half,
            layer_bytes: u64::from(cache.end) * u64::from(block_tokens) * row,
            row,
            block_tokens,
            cache: cache.clone(),
            layers,
            seq: None,
            reader,
            stats: PageStats::default(),
        }));
        let shared = Arc::new(Shared {
            link: host,
            last: (0..routes).map(|_| AtomicU32::new(0)).collect(),
            counted: (0..routes).map(|_| AtomicU32::new(0)).collect(),
            wake: (Mutex::new(false), Condvar::new()),
            stop: AtomicBool::new(false),
        });
        let answerer = Answerer {
            state: Arc::clone(&state),
            shared: Arc::clone(&shared),
            staging: staged,
            at: at.iter().map(|&(h, t)| (h / 4, t / 4)).collect(),
            copies_at: store_link::copies_at(max_picks) / 4,
            max_picks,
            block: self.block,
            entries,
            step: 0,
        };
        let answerer = std::thread::Builder::new()
            .name("larch-pages".into())
            .spawn(move || answerer.run())
            .map_err(|_| KError::InvalidArg)?;
        self.on = Some(On {
            link,
            staging,
            picks: Buffer::alloc(dev, pick_bytes)?,
            located: Buffer::alloc(dev, pick_bytes)?,
            spare: Buffer::alloc(dev, pick_bytes)?,
            shared,
            state,
            at,
            max_picks,
            max_copies,
            entries,
            routed: std::cell::Cell::new(false),
            refused: std::cell::Cell::new(false),
            answerer: Some(answerer),
        });
        Ok(())
    }

    /// The host step before a forward pass: whether it routes (one decode row, no prefill, past
    /// `top` complete blocks), and if so the sequence's pages that left the GPU since the last step
    /// written to the page file and the tables brought up to date. A route's failure fails this and
    /// every later step.
    pub fn prepare(&self, s: &Stream, h: &crate::HostRows) -> Result<(), KError> {
        let Some(on) = &self.on else {
            return Ok(());
        };
        on.routed.set(false);
        on.status()?;
        let (rows, nd) = (h.pooled.len(), h.decode_lens.len());
        let Some(pool) = h.pool.filter(|_| rows == 1 && nd == 1 && !on.refused.get()) else {
            return Ok(());
        };
        let len = u32::try_from(h.decode_lens[0]).unwrap_or(0);
        if len <= (self.top + 1) * self.block || pool.dtype != DType::F16 {
            return Ok(());
        }
        let begun = Instant::now();
        let mut st = on.state.lock().unwrap_or_else(PoisonError::into_inner);
        let bt = st.block_tokens;
        let n_pages = len.div_ceil(bt);
        let width = h.table_width;
        if width < n_pages as usize || h.block_table.len() < width {
            return Err(KError::InvalidArg);
        }
        let table = &h.block_table[..n_pages as usize];
        let nb = len / self.block;
        if nb > on.entries || table.iter().any(|&b| b < 0 || b as u32 >= st.cache.start) {
            return Err(KError::InvalidArg);
        }
        // Anything but the next decode step of the same sequence starts over: another sequence, or
        // this one after a prefill, which may have rewritten pages the file holds (a cut, a recompute).
        // ponytail: a new turn rewrites the whole file and empties the cache; the engine-driven
        // residency of the next step keeps them across turns.
        let same = st.seq.as_ref().is_some_and(|q| {
            let n = q.blocks.len().min(table.len());
            q.blocks[..n] == table[..n] && q.len + 1 == len
        });
        if !same {
            // The totals so far, so a run's lines tell one sequence's counts from the next (the
            // bench's warm-up routes a step of its own before the timed request).
            if st.seq.is_some() {
                st.stats.print();
            }
            on.reset(&mut st);
        }
        let first = self.env.first_tokens / bt;
        let off_end = match self.env.keep {
            None => first,
            Some(k) => n_pages.saturating_sub(k).max(first),
        };
        let q = st.seq.get_or_insert_with(|| SeqPages {
            blocks: Vec::new(),
            written: first,
            off: first,
            entries: 0,
            len,
        });
        q.blocks = table.to_vec();
        q.len = len;
        let (from, to, entries) = (q.written, off_end, q.entries);
        if to > from {
            st.write_through(s, pool, from..to)?;
        }
        let per = bt / self.block;
        let set = |b: u32, v: i32| {
            for &(_, t) in &on.at {
                on.shared
                    .link
                    .store(t / 4 + u64::from(b), v as u32, Ordering::Relaxed);
            }
        };
        // The pages that left: off the GPU, and in no slot yet.
        let q = st.seq.as_mut().ok_or(KError::InvalidArg)?;
        for p in q.off.max(first)..to {
            for j in 0..per {
                set(p * per + j, -1);
            }
        }
        q.off = q.off.max(to);
        for b in entries..nb {
            let p = b / per;
            let v = match p >= first && p < q.off {
                true => -1,
                false => (q.blocks[p as usize] as u32 * bt + (b % per) * self.block) as i32,
            };
            set(b, v);
        }
        q.entries = nb;
        st.stats.prepare_ns += begun.elapsed().as_nanos() as u64;
        st.stats.steps += 1;
        if st.stats.steps.is_multiple_of(STATS_STEPS) {
            st.stats.print();
        }
        on.routed.set(true);
        Ok(())
    }

    /// The fetch step's counts, once the answering thread has counted every call the device ended (a
    /// second at most); `None` while the store is off.
    pub fn stats(&self) -> Option<PageStats> {
        let on = self.on.as_ref()?;
        let sh = &on.shared;
        let begun = Instant::now();
        let done = |r: usize| {
            let last = sh.last[r].load(Ordering::Acquire);
            let routed = sh
                .link
                .load(on.at[r].0 / 4 + store_link::ROUTED, Ordering::Acquire);
            sh.counted[r].load(Ordering::Acquire) == last || routed != last
        };
        while !(0..on.at.len()).all(done) && begun.elapsed() < SPIN_FOR {
            std::thread::yield_now();
        }
        Some(
            on.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .stats,
        )
    }

    /// Layer `layer`'s sparse attention of the decode row through the pages, when this step routes:
    /// select, the K and V routes, located attention into `attn`. False, with nothing run, otherwise
    /// (and from the first refusal of the route on, for good).
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        s: &Stream,
        b: &crate::StepBatch,
        kv: &KvPool,
        index: &KvPool,
        layer: u32,
        il: u32,
        head: u32,
        q: &Tensor,
        iq: &Tensor,
        scale: f32,
        attn: &Tensor,
    ) -> Result<bool, KError> {
        let (Some(on), Some(Some(rank))) = (&self.on, self.rank.get(layer as usize)) else {
            return Ok(false);
        };
        if !on.routed.get() || b.decode_rows != 1 || on.refused.get() {
            return Ok(false);
        }
        let shape = [1, i64::from(self.top)];
        let picks = Tensor::new(&on.picks, 0, DType::I32, &shape)?;
        let located = Tensor::new(&on.located, 0, DType::I32, &shape)?;
        let spare = Tensor::new(&on.spare, 0, DType::I32, &shape)?;
        let (table, lens) = (b.block_table.rows(0, 1)?, &b.seq_lens);
        // The plane select reads: block n's pooled key, which the index keeps in its V at the block's
        // last position, as row n of a view of the index's V with `block` positions a row. Its heads
        // are the positions' heads in turn, so the last position's are from (block - 1) per_row on.
        // (Its V, which select never reads, is the index's K: a pool's two buffers differ.)
        let plane = KvPool {
            k: index.v,
            v: index.k,
            block_tokens: kv.block_tokens / self.block,
            n_kv_heads: index.n_kv_heads * self.block,
            ..*index
        };
        let plane_head = (self.block - 1) * index.n_kv_heads + head;
        ops::qsa_select(
            s,
            &iq.rows(0, 1)?,
            &plane,
            il,
            plane_head,
            &table,
            None,
            lens,
            self.block,
            self.top,
            &picks,
        )?;
        for (half, out, slots) in [(0, &located, kv.k), (1, &spare, kv.v)] {
            let r = 2 * rank + half;
            let (off, tab) = on.at[r];
            let sh = &on.shared;
            let value = next_value(sh.last[r].load(Ordering::Relaxed));
            sh.last[r].store(value, Ordering::Release);
            sh.wake();
            let entries = Tensor::new(&on.link, tab, DType::I32, &[i64::from(on.entries)])?;
            let route = StoreRoute {
                link: &on.link,
                off,
                max_picks: on.max_picks,
                max_copies: on.max_copies,
                staging: &on.staging,
                slots,
                value,
                spin: SPIN,
            };
            match ops::moe_store_route(s, &route, &picks, 1, &entries, out) {
                // Nothing ran: the backend has no route, so this layer and every later one fuse.
                Err(KError::Unsupported) if half == 0 => {
                    sh.last[r].store(sh.counted[r].load(Ordering::Acquire), Ordering::Release);
                    eprintln!(
                        "larch: the device has no store route; history pages stay in the pool"
                    );
                    on.refused.set(true);
                    return Ok(false);
                }
                r => r?,
            }
        }
        ops::qsa_attn_located(
            s,
            &q.rows(0, 1)?,
            kv,
            layer,
            &located,
            &table,
            None,
            lens,
            self.block,
            self.top,
            scale,
            &attn.rows(0, 1)?,
        )?;
        Ok(true)
    }
}

impl On {
    /// The first failure any route's link holds. It stays: a slot whose copy never ran may hold
    /// another page than its table says.
    fn status(&self) -> Result<(), KError> {
        for &(h, _) in &self.at {
            match self
                .shared
                .link
                .load(h / 4 + store_link::STATUS, Ordering::Acquire)
            {
                0 => {}
                store_link::TIMEOUT => return Err(KError::Timeout),
                store_link::HOST_FAILED => return Err(KError::InvalidArg),
                _ => return Err(KError::Launch),
            }
        }
        Ok(())
    }

    /// Forgets the sequence: every table entry off the GPU and every slot empty.
    fn reset(&self, st: &mut State) {
        let entries = st.seq.take().map_or(0, |q| q.entries);
        for &(_, t) in &self.at {
            for e in 0..u64::from(entries) {
                self.shared
                    .link
                    .store(t / 4 + e, -1i32 as u32, Ordering::Relaxed);
            }
        }
        for c in &mut st.layers {
            c.held.fill(None);
            c.used.fill(0);
            c.slot_of.clear();
            c.pending.clear();
            c.evicted.clear();
        }
    }
}

impl Drop for On {
    /// Stops the answering thread (a call still in flight gets no answer, and its step fails) and
    /// removes the page file.
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.wake();
        if let Some(t) = self.answerer.take() {
            // A thread that panicked has nothing left to answer.
            let _ = t.join();
        }
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.stats.print();
        let _ = std::fs::remove_file(&st.path);
    }
}

impl State {
    /// The pool bytes of `block`'s positions at KV layer `layer`, in K (and V).
    fn pool_at(&self, layer: u32, block: u32) -> u64 {
        u64::from(layer) * self.layer_bytes
            + u64::from(block) * u64::from(self.block_tokens) * self.row
    }

    /// The page file's bytes of page `page` of sparse layer `rank`: its K, then its V.
    fn file_at(&self, page: u32, rank: usize) -> u64 {
        (u64::from(page) * self.layers.len() as u64 + rank as u64) * 2 * self.half
    }

    /// Writes pages `pages` of the sequence, every sparse layer's K and V, from the pool to the page
    /// file. By pool block, in windows of up to [`WINDOW_BLOCKS`]: one download per layer and half
    /// covers a window's blocks, and each run of consecutive pages in it is one write of the file
    /// range those pages fill (page-major: a page's layers and halves in turn).
    fn write_through(
        &mut self,
        s: &Stream,
        pool: &KvPool,
        pages: Range<u32>,
    ) -> Result<(), KError> {
        let begun = Instant::now();
        let q = self.seq.as_ref().ok_or(KError::InvalidArg)?;
        // (pool block, page), by pool block.
        let mut at: Vec<(u32, u32)> = pages
            .clone()
            .map(|p| (q.blocks[p as usize] as u32, p))
            .collect();
        at.sort_unstable();
        let (half, ranks) = (self.half as usize, self.layers.len());
        let page_bytes = 2 * half * ranks;
        let (mut part, mut out) = (Vec::new(), Vec::new());
        let mut i = 0;
        while i < at.len() {
            let first = at[i].0;
            let mut j = i + 1;
            while j < at.len() && at[j].0 < first + WINDOW_BLOCKS {
                j += 1;
            }
            let window = &at[i..j];
            let span = (window[window.len() - 1].0 - first + 1) as usize;
            part.resize(span * half, 0u8);
            out.resize(window.len() * page_bytes, 0u8);
            for rank in 0..ranks {
                let layer = self.layers[rank].kv_layer;
                for (h, buf) in [pool.k, pool.v].into_iter().enumerate() {
                    s.download(buf, self.pool_at(layer, first), &mut part)?;
                    for (k, &(b, _)) in window.iter().enumerate() {
                        let (src, dst) = (
                            (b - first) as usize * half,
                            k * page_bytes + (2 * rank + h) * half,
                        );
                        out[dst..dst + half].copy_from_slice(&part[src..src + half]);
                    }
                }
            }
            let mut k = 0;
            while k < window.len() {
                let mut e = k + 1;
                while e < window.len() && window[e].1 == window[e - 1].1 + 1 {
                    e += 1;
                }
                let bytes = &out[k * page_bytes..e * page_bytes];
                (crate::gguf::write_all_at(&self.file, self.file_at(window[k].1, 0), bytes))
                    .map_err(|_| KError::InvalidArg)?;
                k = e;
            }
            i = j;
        }
        let q = self.seq.as_mut().ok_or(KError::InvalidArg)?;
        q.written = pages.end;
        self.stats.pages_written += u64::from(pages.end - pages.start);
        self.stats.write_ns += begun.elapsed().as_nanos() as u64;
        Ok(())
    }
}

/// The answering thread: answers each route's asks while its call is in flight, and counts each
/// K route's picks once the device ends the call.
struct Answerer {
    state: Arc<Mutex<State>>,
    shared: Arc<Shared>,
    staging: Link,
    /// Per route, its header's and its table's first words.
    at: Vec<(u64, u64)>,
    copies_at: u64,
    max_picks: u32,
    block: u32,
    entries: u32,
    /// K calls counted: the clock of the slots' last use.
    step: u64,
}

impl Answerer {
    fn run(mut self) {
        let mut moved = Instant::now();
        while !self.shared.stop.load(Ordering::Acquire) {
            let (mut busy, mut progress) = (false, false);
            for r in 0..self.at.len() {
                let w = self.at[r].0;
                let last = self.shared.last[r].load(Ordering::Acquire);
                if last == self.shared.counted[r].load(Ordering::Relaxed) {
                    continue;
                }
                busy = true;
                let shared = Arc::clone(&self.shared);
                let link = &shared.link;
                let ask = link.load(w + store_link::ASK, Ordering::Acquire);
                if ask != link.load(w + store_link::ANSWER, Ordering::Relaxed) {
                    self.answer(r, ask, last);
                    progress = true;
                }
                if link.load(w + store_link::ROUTED, Ordering::Acquire) == last {
                    self.count(r, last);
                    progress = true;
                }
            }
            match (busy, progress) {
                (false, _) => {
                    self.shared.park();
                    moved = Instant::now();
                }
                (true, true) => moved = Instant::now(),
                (true, false) if moved.elapsed() < SPIN_FOR => std::hint::spin_loop(),
                (true, false) => std::thread::sleep(Duration::from_millis(1)),
            }
        }
    }

    /// Route `r`'s picks of the call in flight, as the device wrote them.
    fn picks(&self, w: u64) -> Result<Vec<u32>, KError> {
        let link = &self.shared.link;
        let n = link.load(w + store_link::PICKS, Ordering::Relaxed);
        if n > self.max_picks {
            return Err(KError::InvalidArg);
        }
        let v: Vec<u32> = (0..u64::from(n))
            .map(|j| link.load(w + store_link::PICK0 + j, Ordering::Relaxed))
            .collect();
        match v.iter().all(|&b| b < self.entries) {
            true => Ok(v),
            false => Err(KError::InvalidArg),
        }
    }

    /// Answers route `r`'s ask `ask` (its call `last` in flight), or on a failure sets
    /// `HOST_FAILED`. An ask of an older call, or one after a failure, gets no copies.
    fn answer(&mut self, r: usize, ask: u32, last: u32) {
        let w = self.at[r].0;
        let shared = Arc::clone(&self.shared);
        let link = &shared.link;
        let failed = link.load(w + store_link::STATUS, Ordering::Acquire) != 0;
        let begun = Instant::now();
        let copies = match (ask & !0xff) != last || failed {
            true => Ok(0),
            false if r.is_multiple_of(2) => self.stage_k(r),
            false => self.stage_v(r),
        };
        let n = copies.unwrap_or_else(|e| {
            eprintln!("larch_qsa_pages_answer,{r},{e}");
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
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.stats.asks += 1;
        st.stats.ask_ns += begun.elapsed().as_nanos() as u64;
    }

    /// Writes copy `c` of route word `w`'s link.
    fn copy(&self, w: u64, c: usize, src: u64, dst: u64, bytes: u64) {
        let link = &self.shared.link;
        for (h, x) in [src, dst, bytes].into_iter().enumerate() {
            let at = w + self.copies_at + 6 * c as u64 + 2 * h as u64;
            link.store(at, x as u32, Ordering::Relaxed);
            link.store(at + 1, (x >> 32) as u32, Ordering::Relaxed);
        }
    }

    /// The K route of rank `r / 2` asked: places the pages its picks miss in the layer's least
    /// recently picked slots outside the call's pages, reads them (K and V) into the staging, and
    /// hands over the K copies and the K table's new entries; the V route copies the V halves next.
    fn stage_k(&mut self, r: usize) -> Result<u32, KError> {
        let (w, table) = self.at[r];
        let picks = self.picks(w)?;
        let (rank, block) = (r / 2, self.block);
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let st = &mut *guard;
        let (bt, half) = (st.block_tokens, st.half);
        let per = bt / block;
        let link = &self.shared.link;
        let pages: Vec<u32> = picks.iter().map(|&b| b / per).collect();
        let wanted: HashSet<u32> = pages.iter().copied().collect();
        let c = &mut st.layers[rank];
        let mut missing = Vec::new();
        for (&b, &p) in picks.iter().zip(&pages) {
            let entry = link.load(table + u64::from(b), Ordering::Relaxed) as i32;
            if entry < 0 && !c.slot_of.contains_key(&p) && !missing.contains(&p) {
                missing.push(p);
            }
        }
        let room = (STAGED_PAGES as usize).saturating_sub(c.pending.len());
        missing.truncate(room);
        // An ask though every pick has a slot: the device's table and the host's disagree.
        if missing.is_empty() {
            return Err(KError::InvalidArg);
        }
        let mut order: Vec<u32> = (0..c.held.len() as u32)
            .filter(|&s| c.held[s as usize].is_none_or(|p| !wanted.contains(&p)))
            .collect();
        order.sort_by_key(|&s| (c.held[s as usize].is_some(), c.used[s as usize]));
        if order.len() < missing.len() {
            return Err(KError::InvalidArg);
        }
        let first = c.pending.len() as u64;
        let mut pieces = Vec::with_capacity(missing.len());
        let mut placed = Vec::with_capacity(missing.len());
        for (k, (&p, &slot)) in missing.iter().zip(&order).enumerate() {
            let victim = c.held[slot as usize];
            if let Some(v) = victim {
                c.slot_of.remove(&v);
            }
            c.held[slot as usize] = Some(p);
            c.used[slot as usize] = self.step;
            c.slot_of.insert(p, slot);
            c.evicted.push((p, victim));
            placed.push((p, slot, (first + k as u64) * half));
            pieces.push((0u64, 2 * half));
        }
        let kv_layer = c.kv_layer;
        for (k, &(p, _, _)) in placed.iter().enumerate() {
            pieces[k].0 = st.file_at(p, rank);
        }
        let v_base = u64::from(STAGED_PAGES) * half;
        let t = Instant::now();
        let staging = &mut self.staging;
        let landed = st.reader.read(&pieces, |k, bytes| {
            let (_, _, at) = placed[k];
            staging.write(at, &bytes[..half as usize])?;
            staging.write(v_base + at, &bytes[half as usize..])
        });
        st.stats.read_ns += t.elapsed().as_nanos() as u64;
        landed?;
        for (k, &(_, slot, at)) in placed.iter().enumerate() {
            let dst = st.pool_at(kv_layer, st.cache.start + slot);
            self.copy(w, k, at, dst, half);
        }
        // The victims' entries leave this table, the new pages' come in; the V table follows when
        // the V route copies.
        let c = &mut st.layers[rank];
        let start = c.evicted.len() - placed.len();
        for &(p, victim) in &c.evicted[start..] {
            let slot = c.slot_of[&p];
            for j in 0..per {
                if let Some(v) = victim {
                    link.store(
                        table + u64::from(v * per + j),
                        -1i32 as u32,
                        Ordering::Relaxed,
                    );
                }
                let at = (st.cache.start + slot) * bt + j * block;
                link.store(table + u64::from(p * per + j), at, Ordering::Relaxed);
            }
        }
        for &(p, slot, at) in &placed {
            c.pending.push((p, slot, v_base + at));
        }
        st.stats.misses += placed.len() as u64;
        st.stats.pages_read += placed.len() as u64;
        st.stats.bytes_read += 2 * half * placed.len() as u64;
        Ok(placed.len() as u32)
    }

    /// The V route of rank `r / 2` asked: copies the V halves its K route staged, and brings the V
    /// table to the K table's.
    fn stage_v(&mut self, r: usize) -> Result<u32, KError> {
        let (w, table) = self.at[r];
        let rank = r / 2;
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let st = &mut *guard;
        let (bt, half, per) = (st.block_tokens, st.half, st.block_tokens / self.block);
        let link = &self.shared.link;
        let kv_layer = st.layers[rank].kv_layer;
        let pending = std::mem::take(&mut st.layers[rank].pending);
        let evicted = std::mem::take(&mut st.layers[rank].evicted);
        if pending.is_empty() || pending.len() > STAGED_PAGES as usize {
            return Err(KError::InvalidArg);
        }
        for (k, &(_, slot, src)) in pending.iter().enumerate() {
            let dst = st.pool_at(kv_layer, st.cache.start + slot);
            self.copy(w, k, src, dst, half);
        }
        for v in evicted.iter().filter_map(|&(_, victim)| victim) {
            for j in 0..per {
                link.store(
                    table + u64::from(v * per + j),
                    -1i32 as u32,
                    Ordering::Relaxed,
                );
            }
        }
        for &(p, slot, _) in &pending {
            for j in 0..per {
                let at = (st.cache.start + slot) * bt + j * self.block;
                link.store(table + u64::from(p * per + j), at, Ordering::Relaxed);
            }
        }
        Ok(pending.len() as u32)
    }

    /// Counts route `r`'s call `last`, which the device ended: a K route's picks mark their slots
    /// used and count as picks.
    fn count(&mut self, r: usize, last: u32) {
        if r.is_multiple_of(2)
            && let Ok(picks) = self.picks(self.at[r].0)
        {
            self.step += 1;
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let per = st.block_tokens / self.block;
            let c = &mut st.layers[r / 2];
            for &b in &picks {
                if let Some(&slot) = c.slot_of.get(&(b / per)) {
                    c.used[slot as usize] = self.step;
                }
            }
            st.stats.picks += picks.len() as u64;
        }
        self.shared.counted[r].store(last, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_its_settings() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string())
        };
        assert_eq!(QsaPages::read(env(&[])), None);
        assert_eq!(QsaPages::read(env(&[("LARCH_QSA_PAGES", "0")])), None);
        let on = QsaPages::read(env(&[
            ("LARCH_QSA_PAGES", "64"),
            ("LARCH_QSA_PAGES_DIR", "/x"),
        ]));
        assert_eq!(
            on,
            Some(QsaPages {
                cache: 64,
                keep: Some(128),
                first_tokens: FIRST_TOKENS,
                dir: "/x".into()
            })
        );
        let all = QsaPages::read(env(&[
            ("LARCH_QSA_PAGES", "8"),
            ("LARCH_QSA_PAGES_KEEP", "all"),
        ]));
        assert_eq!(all.map(|e| e.keep), Some(None));
        let bad = QsaPages::read(env(&[
            ("LARCH_QSA_PAGES", "8"),
            ("LARCH_QSA_PAGES_KEEP", "x"),
        ]));
        assert_eq!(bad, None);
    }

    #[test]
    fn ranks_count_the_sparse_layers() {
        let env = QsaPages {
            cache: 4,
            keep: None,
            first_tokens: 16,
            dir: "/".into(),
        };
        let p = Pages::new(Some(env), &[false, true, true], 4, 2);
        assert_eq!(p.map(|p| p.rank), Some(vec![None, Some(0), Some(1)]));
    }
}
