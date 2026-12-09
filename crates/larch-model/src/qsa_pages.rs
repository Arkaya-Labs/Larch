//! Qwen 4's history pages on the SSD, on wherever the device runs the fetch step (`LARCH_QSA_PAGES=0`
//! turns them off): when the pool is full, the scheduler moves the oldest pages of a long sequence's
//! history to a page file ([`crate::PageStep`]), and each step reads back only the pages its sparse
//! attention picks. A sequence that fits in the pool runs the fused path as before: nothing is kept
//! aside, and no step runs more.
//!
//! A page that leaves gets a ghost block id (from the pool's `n_blocks` on, the page file's page
//! `id - n_blocks`), which keeps its place in the sequence's block table. The step that routes the
//! sequence (one at a time) runs, per sparse layer and group of its rows: `larch_qsa_select` over
//! the pooled keys (read in place in the index's V for a pool page, from the store's plane rows for a
//! ghost), two store routes (`larch_moe_store_route`, one into the pool's K and one into its V) that
//! map each pick through the layer's table and stop the GPU for the host only while a pick has no
//! place, and `larch_qsa_attn_located`. The host's answering thread reads the missing pages into
//! cache cells (one page of one layer, anywhere in the pool blocks the scheduler keeps for the
//! store), so the located attention reads the same bytes `larch_qsa_attn` would, from other places:
//! the output is the same, bit for bit. A prompt's rows pick nearly every block, so their first
//! route of a layer reads the layer's whole history on the SSD, as Splash streams a layer's pages
//! into staging for a prefill; the cache holds every ghost page of one layer for that.
//!
//! Everything addresses the pool flat: a view of one layer whose blocks are the pool's (layer,
//! block) cells, `layer * n_blocks + block`, so a cell of any layer of a kept block holds a page of
//! any sparse layer.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use larch_kernels::ops::{self, StoreRoute, store_link};
use larch_kernels::{Backend, Buffer, DType, KError, KvPool, Link, Stream, Tensor};

use super::store::{Reader, SPIN_FOR, STORE_WAIT, Shared, next_value, spin_for};
use crate::{PageSpec, PageStep};

/// The first tokens of a sequence, whose pages always stay in the pool: every row's picks keep
/// coming back to them (Splash keeps the first 2,048 too), and a row there reads its history whole.
const FIRST_TOKENS: u32 = 2048;

/// The newest pages of a sequence that always stay in the pool (Splash keeps 64): the pages its
/// next rows write, and the blocks past each row's last whole block that it attends through the
/// block table.
const LAST_PAGES: u32 = 64;

/// Pages one answer stages at most; each of the staging's K and V halves holds this many pages.
const STAGED_PAGES: u32 = 512;

/// Reader threads of the page file: the 6 Dec SSD probe read 32 KiB pages at 5.3 GB/s with 32 in flight.
const READERS: usize = 32;

/// Rows a routed call takes at most: a decode row, or a group of a prompt's rows.
const GROUP_ROWS: u32 = 32;

/// Groups of a prompt's rows one step routes at most (16,384 rows).
const MAX_GROUPS: u32 = 512;

/// Pool blocks one download of a layer's K or V covers at most when pages go to the page file. A
/// sequence's blocks need not be consecutive in the pool, and each download waits for the GPU
/// (about 0.19 ms on the M5): the 7 Dec Mac runs spent 6.7 s downloading 28k tokens' pages one
/// page, layer and half at a time. A window downloads every block between its pages too, so it
/// holds 64 (1 MiB a layer and half on m18).
const WINDOW_BLOCKS: u32 = 64;

/// Host bytes the store's tables keep a page at most: its entry in the routed sequence's table
/// mirror (4, 8 with the vector's spare room) and its ghost's in the page map (8 and a control
/// byte, 21 in a map at most 7/16 full).
const HOST_PAGE_BYTES: u64 = 29;

/// Host bytes the store's tables keep a cache cell at most: its entry in the cell map (12 and a
/// control byte, 30 in a map at most 7/16 full), its held (12) and picked (1) marks, and its
/// block's place in the cache's list (4).
const HOST_CELL_BYTES: u64 = 47;

/// Bytes a device may round one of the store's buffers up by: a page of Apple GPU memory.
const BUFFER_ROUNDING: u64 = 16 << 10;

/// A page-out's run of consecutive plane rows: its first row's byte and its range of the keys.
type Run = (u64, std::ops::Range<usize>);

/// Bytes a [`Run`] takes.
const RUN_BYTES: u64 = std::mem::size_of::<Run>() as u64;

/// Host bytes an answer's own lists take a pick of its call at most: the pages it wants (a set of
/// 4 and a control byte, 12 at 7/16 full), those missing (4), placed (16) and their reads (16),
/// with room for the vectors' spare capacity.
const ASK_PICK_BYTES: u64 = 64;

/// Page files of this process so far: each store's own name, as tests run models side by side.
static FILES: AtomicU64 = AtomicU64::new(0);

/// Qwen 4's history pages on the SSD ([`crate::Transformer::set_qsa_pages`], or `LARCH_QSA_PAGES`
/// at load).
#[derive(Clone, Debug, PartialEq)]
pub struct QsaPages {
    /// Cache cells (a page of one sparse layer each) the store keeps at least while pages are off
    /// the GPU; `None` for two rows' picks of every sparse layer.
    pub cache_cells: Option<u32>,
    /// The page file's folder.
    pub dir: PathBuf,
}

impl QsaPages {
    /// On unless `LARCH_QSA_PAGES` is `0` or `off`; `LARCH_QSA_PAGES=<cells>` sets the cache's least
    /// cells, `LARCH_QSA_PAGES_DIR=<folder>` the page file's folder (the temp folder when unset). A
    /// value it cannot read turns the pages off, and says so.
    pub(super) fn read(var: impl Fn(&str) -> Option<String>) -> Option<QsaPages> {
        let cache_cells = match var("LARCH_QSA_PAGES").as_deref().map(str::trim) {
            None | Some("" | "on") => None,
            Some("0" | "off") => return None,
            Some(n) => match n.parse::<u32>() {
                Ok(n) => Some(n),
                Err(_) => {
                    eprintln!(
                        "larch: LARCH_QSA_PAGES={n} is not a number of cache cells; history pages stay in memory"
                    );
                    return None;
                }
            },
        };
        let dir = var("LARCH_QSA_PAGES_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        // A load plans a window past the pool only where the pages have somewhere to go.
        let probe = page_file(&dir).and_then(|(f, named)| {
            let wrote = std::io::Write::write_all(&mut &f, &[0]);
            if let Some(p) = named {
                let _ = std::fs::remove_file(p);
            }
            wrote
        });
        if let Err(e) = probe {
            eprintln!(
                "larch: history pages stay in memory: no page file in {} ({e})",
                dir.display()
            );
            return None;
        }
        Some(QsaPages { cache_cells, dir })
    }
}

/// A new page file in `dir`, readable and writable by this user only, and unnamed where the system
/// lets an open file lose its name (so a killed process leaves none behind); else its name, which
/// the store removes when it stops.
fn page_file(dir: &std::path::Path) -> std::io::Result<(File, Option<PathBuf>)> {
    let mut last = None;
    for _ in 0..8 {
        let n = FILES.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("larch-qsa-pages-{}-{n}.bin", std::process::id()));
        let mut open = std::fs::OpenOptions::new();
        open.read(true).write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut open, 0o600);
        match open.open(&path) {
            Ok(file) => {
                let named = std::fs::remove_file(&path).is_err().then_some(path);
                return Ok((file, named));
            }
            // A name a process before this one (with this id) left behind.
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last = Some(e),
            Err(e) => return Err(e),
        }
    }
    Err(last.unwrap_or_else(|| std::io::ErrorKind::AlreadyExists.into()))
}

/// One sparse layer: its KV layer, and where the index keeps its pooled keys (KV layer, head).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sparse {
    kv_layer: u32,
    index_layer: u32,
    head: u32,
}

/// The sequence a step routes through the pages, which [`Pages::prepare`] finds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Routed {
    /// Decode row `row`.
    Decode { row: u32 },
    /// The step's prompt sequence `seq`: its `len` rows, from row `row` of the prompt rows.
    Prefill { seq: u32, row: u32, len: u32 },
}

/// The page store of a model's sparse layers: started at the first page that leaves the pool, and
/// stopped (its page file removed) once the scheduler keeps no page off it.
pub(super) struct Pages {
    env: QsaPages,
    block: u32,
    top: u32,
    /// Index heads a pool row holds (the sparse layers an index layer serves).
    per_row: u32,
    /// The model's KV layers (attention, then index), for [`Pages::spec`].
    kv_layers: u32,
    /// Per attention layer, its rank among the sparse layers.
    rank: Vec<Option<usize>>,
    sparse: Vec<Sparse>,
    on: Option<On>,
    routed: Cell<Option<Routed>>,
}

/// A started page store.
struct On {
    /// Each route's header, picks and copies, then each route's table, the plane tables, the tail
    /// tables and the prompt groups' spans ([`Words`]).
    link: Buffer,
    staging: Buffer,
    /// i32 `[GROUP_ROWS, top]`: the picks, the K route's places, the V route's (the same).
    picks: Buffer,
    located: Buffer,
    spare: Buffer,
    shared: Arc<Shared>,
    state: Arc<Mutex<State>>,
    words: Words,
    max_picks: u32,
    max_copies: u32,
    /// The polls of its answer each route call makes before it gives up: [`STORE_WAIT`] at the
    /// device's rate ([`spin_for`]), as the expert store's.
    spin: u32,
    /// The pool's blocks (ghost ids start there) and the ghost ids.
    nb: u32,
    ghosts: u32,
    answerer: Option<JoinHandle<()>>,
}

/// Where the link keeps each part, in 4-byte words.
#[derive(Clone, Debug)]
struct Words {
    /// Per route (rank r's K route is 2 r, its V route 2 r + 1): its header and its table, an
    /// entry a QSA block of the routed sequence (its flat position, < 0 for a page in no cell).
    at: Vec<(u64, u64)>,
    /// Per index group, its plane table: an entry a QSA block (the flat V row of its pooled key).
    plane: Vec<u64>,
    /// Per rank, its tail table: an entry a page (its flat block, for the positions past a row's
    /// last whole block; 0 for a ghost, which no row reads so).
    tail: Vec<u64>,
    /// Per prompt group: its first position and its rows.
    args: u64,
    copies_at: u64,
    /// QSA blocks and pages a sequence may have: the tables' widths.
    entries: u32,
    pages: u32,
}

/// What the stepping thread and the answering thread share behind a lock.
struct State {
    file: File,
    /// The page file's name where it kept one ([`page_file`]).
    path: Option<PathBuf>,
    /// Bytes of one page of one layer in K (and in V), and of one position.
    half: u64,
    row: u64,
    bt: u32,
    nb: u32,
    /// Cells a pool block holds: the pool's layers.
    layers: u32,
    block: u32,
    /// QSA blocks a page holds.
    per: u32,
    groups: u32,
    sparse: Vec<Sparse>,
    words: Words,
    /// The pool blocks of the cache and of the plane, as the scheduler last gave them.
    cache: Vec<u32>,
    plane: Vec<u32>,
    /// Per cell: the (rank, ghost page) it holds and whether a call picked it since the clock's
    /// hand last passed.
    held: Vec<Option<(u32, u32)>>,
    picked: Vec<bool>,
    hand: usize,
    cell_of: HashMap<(u32, u32), u32>,
    /// Per rank, the pages its K route placed whose V half its V route still copies.
    pending: Vec<Vec<Pending>>,
    /// V halves in the staging's V half, from its start.
    staged_v: u32,
    /// The routed sequence's block table as the tables hold it, and each of its ghosts' page.
    mirror: Vec<i32>,
    page_of: HashMap<u32, u32>,
    reader: Reader,
    stats: PageStats,
}

/// A page the K route placed: its ghost page, its cell, and where its V half is.
#[derive(Clone, Copy, Debug)]
struct Pending {
    x: u32,
    cell: u32,
    src: Src,
}

#[derive(Clone, Copy, Debug)]
enum Src {
    /// At this byte of the staging.
    Staged(u64),
    /// At this byte of the page file, still to read.
    File(u64),
}

/// The fetch step's counts since the store started, printed as `larch_qsa_pages_stats` every
/// [`STATS_STEPS`] routed steps and when the store stops.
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
    /// Pages written to the page file (each every sparse layer's K and V), and the time the
    /// engine thread spent copying them there.
    pub pages_written: u64,
    pub write_ns: u64,
    /// The engine thread's time in the host step before each routed pass.
    pub prepare_ns: u64,
    /// Bytes outside the pool: the store's device buffers (its link, staging and pick lists), and
    /// the most a page-out's buffers held.
    pub device_bytes: u64,
    pub write_bytes: u64,
}

/// Routed steps between two stats lines.
const STATS_STEPS: u64 = 256;

impl PageStats {
    fn print(&self) {
        let ms = |ns: u64| ns as f64 / 1e6;
        eprintln!(
            "larch_qsa_pages_stats,steps={},picks={},misses={},asks={},pages_read={},mb_read={:.1},read_ms={:.1},ask_ms={:.1},pages_written={},write_ms={:.1},prepare_ms={:.1},device_mb={:.1},write_mb={:.1}",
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
            self.device_bytes as f64 / 1e6,
            self.write_bytes as f64 / 1e6,
        );
    }
}

/// The value at link word `w`.
fn word(link: &Link, w: u64) -> u32 {
    link.load(w, Ordering::Relaxed)
}

fn set(link: &Link, w: u64, v: i32) {
    link.store(w, v as u32, Ordering::Relaxed);
}

impl Pages {
    /// The store of a model whose attention layers sit at `layers` (per attention layer, its index
    /// layer and head where it is sparse) in a pool of `kv_layers` layers, or `None` where
    /// `LARCH_QSA_PAGES` is off or a layer attends densely (it would read every page).
    pub fn new(
        env: Option<QsaPages>,
        layers: &[Option<(u32, u32)>],
        block: u32,
        top: u32,
        per_row: u32,
        kv_layers: u32,
    ) -> Option<Pages> {
        let env = env?;
        if layers.is_empty() || layers.iter().any(Option::is_none) || block == 0 || top == 0 {
            return None;
        }
        let sparse: Vec<Sparse> = (layers.iter().enumerate())
            .map(|(l, s)| {
                let (index_layer, head) = s.expect("every layer sparse");
                Sparse {
                    kv_layer: l as u32,
                    index_layer,
                    head,
                }
            })
            .collect();
        Some(Pages {
            env,
            block,
            top,
            per_row: per_row.max(1),
            kv_layers,
            rank: (0..layers.len()).map(Some).collect(),
            sparse,
            on: None,
            routed: Cell::new(None),
        })
    }

    /// The index groups: the index layers the sparse layers' pooled keys fill.
    fn groups(&self) -> u32 {
        (self.sparse.len() as u32).div_ceil(self.per_row)
    }

    /// How pages leave a pool of `block_tokens`-position blocks of `row` bytes a position in each
    /// layer's K or V ([`crate::Model::page_spec`]).
    pub fn spec(&self, block_tokens: u32, row: u64) -> Option<PageSpec> {
        if block_tokens == 0 || !block_tokens.is_multiple_of(self.block) {
            return None;
        }
        // Rows before (top + 1) blocks read their history whole and would pick past the end, so
        // the pages kept first cover those too.
        let first = FIRST_TOKENS.max((self.top + 1) * self.block);
        let ranks = self.sparse.len() as u32;
        // What `start` allocates and `write_out` and the answers hold, as they size it.
        let (r, groups) = (u64::from(ranks), u64::from(self.groups()));
        let per = u64::from(block_tokens / self.block);
        let half = u64::from(block_tokens) * row;
        let staged = 2 * u64::from(STAGED_PAGES) * half;
        let keys = groups * (per * row + RUN_BYTES);
        let window = u64::from(WINDOW_BLOCKS) * (half + 2 * r * half + keys);
        let max_picks = GROUP_ROWS * self.top;
        let head = store_link::bytes(max_picks, STAGED_PAGES).next_multiple_of(8) / 4;
        let link = 4 * (2 * r * head + 2 * u64::from(MAX_GROUPS));
        let picks = 3 * DType::I32.bytes(u64::from(max_picks));
        // An answer's lists, each rank's pending copies (a staging's worth at most), and the cache
        // cells' host places past one a page: up to the cache's floor and a block's rounding.
        let cache_cells = (self.env.cache_cells).unwrap_or(2 * self.top * ranks);
        let host = u64::from(max_picks) * ASK_PICK_BYTES
            + r * u64::from(STAGED_PAGES) * std::mem::size_of::<Pending>() as u64
            + u64::from(cache_cells + self.kv_layers) * HOST_CELL_BYTES;
        Some(PageSpec {
            first_pages: first.div_ceil(block_tokens),
            last_pages: LAST_PAGES,
            cells_per_block: self.kv_layers,
            cache_cells,
            plane_groups: self.groups(),
            ghosts_per_cell: self.block,
            // The staging (device) and the reader's buffers for as many pages (host), a page-out's
            // window, the link's fixed words, the three pick lists, the device's rounding of its
            // five buffers and the host's lists.
            outside_bytes: 2 * staged + window + link + picks + 5 * BUFFER_ROUNDING + host,
            // The link's tables (each route's, each index group's plane, each rank's tail), the
            // host's, a cache cell's place for each ghost the cache holds past its floor, and a
            // page-out's entry (12).
            outside_page_bytes: 4 * ((2 * r + groups) * per + r)
                + HOST_PAGE_BYTES
                + HOST_CELL_BYTES
                + 12,
            // A page-out's keys of a plane block it reads first, and the plane's list and set
            // (4 and 4 and a control byte, 12 at 7/16 full).
            outside_plane_bytes: keys + 16,
        })
    }

    /// The sequence this step routes, once [`Pages::prepare`] found one.
    pub fn routed(&self) -> Option<Routed> {
        self.routed.get()
    }

    /// Brings the store to the scheduler's `step` ([`crate::Model::sync_pages`]): starts it at the
    /// first page that leaves, takes its kept blocks, copies the pages that leave now to the page
    /// file (their pooled keys to the plane), and stops it once no page is off the pool. False where
    /// the page file refused the pages that leave: the store stopped, and every page it held is
    /// gone.
    pub fn sync(&mut self, s: &Stream, pool: &KvPool, step: &PageStep) -> Result<bool, KError> {
        if step.outs.is_empty() && step.cache.is_empty() && step.plane.is_empty() {
            // Dropping the store stops its thread and removes its page file.
            self.on = None;
            return Ok(true);
        }
        let row = DType::F16.bytes(u64::from(pool.n_kv_heads) * u64::from(pool.head_dim));
        let index_head = row / u64::from(self.per_row);
        if pool.dtype != DType::F16
            || pool.block_tokens == 0
            || !pool.block_tokens.is_multiple_of(self.block)
            || !row.is_multiple_of(u64::from(self.per_row))
            || index_head == 0
            || (self.sparse.iter()).any(|sp| sp.kv_layer.max(sp.index_layer) >= pool.n_layers)
            || step.ghosts == 0
        {
            return Err(KError::InvalidArg);
        }
        if self
            .on
            .as_ref()
            .is_some_and(|on| on.nb != pool.n_blocks || on.ghosts != step.ghosts)
        {
            return Err(KError::InvalidArg);
        }
        if self.on.is_none() {
            self.on = Some(self.start(s, pool, step.ghosts, row)?);
        }
        let on = self.on.as_ref().ok_or(KError::InvalidArg)?;
        on.status()?;
        let begun = Instant::now();
        let mut st = on.state.lock().unwrap_or_else(PoisonError::into_inner);
        let link = &on.shared.link;
        // An appended cache keeps its cells; any other change starts the cache over, and the
        // routed tables with it.
        if !step.cache.starts_with(&st.cache) {
            st.held.clear();
            st.picked.clear();
            st.cell_of.clear();
            st.mirror.clear();
            st.page_of.clear();
            st.pending.iter_mut().for_each(Vec::clear);
            st.staged_v = 0;
            st.hand = 0;
        }
        if !step.plane.starts_with(&st.plane) {
            // The plane holds the pooled keys of the ghosts that live: it only grows while they do.
            return Err(KError::InvalidArg);
        }
        if (step.cache.iter().chain(step.plane)).any(|&b| b >= on.nb) {
            return Err(KError::InvalidArg);
        }
        st.cache = step.cache.to_vec();
        st.plane = step.plane.to_vec();
        let cells = st.cache.len() * st.layers as usize;
        st.held.resize(cells, None);
        st.picked.resize(cells, false);
        if step.outs.is_empty() {
            return Ok(true);
        }
        for &(b, g) in step.outs {
            let x = g.checked_sub(on.nb).filter(|&x| x < on.ghosts);
            if b >= on.nb || x.is_none_or(|x| st.plane_row(x, st.groups - 1, 0).is_none()) {
                return Err(KError::InvalidArg);
            }
        }
        // A ghost id that leaves again names new bytes: no cell may hold its old ones.
        for &(_, g) in step.outs {
            st.forget(link, g - on.nb);
        }
        let written = st.write_out(s, pool, step.outs)?;
        st.stats.write_ns += begun.elapsed().as_nanos() as u64;
        if !written {
            drop(st);
            eprintln!("larch: the history page file refused a write; its chat's pages are gone");
            self.on = None;
        }
        Ok(written)
    }

    /// Starts the store over a pool of `pool.n_blocks` blocks of `row`-byte positions, with ghost
    /// ids `ghosts`: its link, staging, page file and answering thread.
    fn start(&self, s: &Stream, pool: &KvPool, ghosts: u32, row: u64) -> Result<On, KError> {
        // Only a device that runs the route and the split attention can read a page back.
        let dev = s.device();
        if !matches!(dev.props()?.backend, Backend::Cpu | Backend::Metal) {
            return Err(KError::Unsupported);
        }
        let (nb, bt, ranks) = (pool.n_blocks, pool.block_tokens, self.sparse.len());
        let per = bt / self.block;
        let pages = nb.checked_add(ghosts).ok_or(KError::InvalidArg)?;
        let entries = pages.checked_mul(per).ok_or(KError::InvalidArg)?;
        // Flat positions and rows must fit an i32 table entry.
        let flat = u64::from(pool.n_layers) * u64::from(nb) * u64::from(bt);
        if flat > i32::MAX as u64 {
            return Err(KError::InvalidArg);
        }
        let max_picks = GROUP_ROWS * self.top;
        let max_copies = STAGED_PAGES;
        let head = store_link::bytes(max_picks, max_copies).next_multiple_of(8) / 4;
        let routes = 2 * ranks as u64;
        let (e, p) = (u64::from(entries), u64::from(pages));
        let tables = routes * head;
        let plane0 = tables + routes * e;
        let tail0 = plane0 + u64::from(self.groups()) * e;
        let args = tail0 + ranks as u64 * p;
        let words = Words {
            at: (0..routes).map(|r| (r * head, tables + r * e)).collect(),
            plane: (0..u64::from(self.groups()))
                .map(|g| plane0 + g * e)
                .collect(),
            tail: (0..ranks as u64).map(|r| tail0 + r * p).collect(),
            args,
            copies_at: store_link::copies_at(max_picks) / 4,
            entries,
            pages,
        };
        let (link, host) = Buffer::alloc_link(dev, 4 * (args + 2 * u64::from(MAX_GROUPS)))?;
        let half = u64::from(bt) * row;
        let (staging, staged) = Buffer::alloc_link(dev, 2 * u64::from(STAGED_PAGES) * half)?;
        let spin = spin_for(dev, &staging, STORE_WAIT)?;
        let pick_bytes = DType::I32.bytes(u64::from(max_picks));
        let (picks, located, spare) = (
            Buffer::alloc(dev, pick_bytes)?,
            Buffer::alloc(dev, pick_bytes)?,
            Buffer::alloc(dev, pick_bytes)?,
        );
        let (file, path) = page_file(&self.env.dir).map_err(|_| KError::InvalidArg)?;
        // Removes a named file if anything below fails; the store's drop does once it runs.
        struct Named(Option<PathBuf>);
        impl Drop for Named {
            fn drop(&mut self) {
                if let Some(p) = self.0.take() {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
        let mut named = Named(path);
        #[cfg(target_os = "macos")]
        if let Err(e) = larch_sys::no_page_cache(&file) {
            eprintln!("larch: the history pages go through the page cache ({e})");
        }
        let reads = file.try_clone().map_err(|_| KError::InvalidArg)?;
        let read = move |at: u64, buf: &mut [u8]| crate::gguf::read_exact_at(&reads, at, buf);
        let reader =
            Reader::new(READERS, "larch-pages", Arc::new(read)).map_err(|_| KError::InvalidArg)?;
        let state = Arc::new(Mutex::new(State {
            file,
            path: named.0.take(),
            half,
            row,
            bt,
            nb,
            layers: pool.n_layers,
            block: self.block,
            per,
            groups: self.groups(),
            sparse: self.sparse.clone(),
            words: words.clone(),
            cache: Vec::new(),
            plane: Vec::new(),
            held: Vec::new(),
            picked: Vec::new(),
            hand: 0,
            cell_of: HashMap::new(),
            pending: vec![Vec::new(); ranks],
            staged_v: 0,
            mirror: Vec::new(),
            page_of: HashMap::new(),
            reader,
            stats: PageStats {
                device_bytes: [&link, &staging, &picks, &located, &spare]
                    .iter()
                    .map(|b| b.bytes())
                    .sum(),
                ..PageStats::default()
            },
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
            heads: words.at.iter().map(|a| a.0).collect(),
            staging: staged,
            max_picks,
            clock: 0,
        };
        let thread = std::thread::Builder::new()
            .name("larch-pages".into())
            .spawn(move || answerer.run());
        let Ok(answerer) = thread else {
            // The state's reader threads stop with it; its file goes once nothing holds it.
            let st = state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(p) = &st.path {
                let _ = std::fs::remove_file(p);
            }
            return Err(KError::InvalidArg);
        };
        Ok(On {
            link,
            staging,
            picks,
            located,
            spare,
            shared,
            state,
            words,
            max_picks,
            max_copies,
            spin,
            nb,
            ghosts,
            answerer: Some(answerer),
        })
    }

    /// The host step before a forward pass: finds the step's one sequence with pages off the pool
    /// (none: the step runs fused), and brings the link's tables to its block table and the step's
    /// prompt groups. A route's failure fails this and every later step.
    pub fn prepare(&self, h: &crate::HostRows) -> Result<(), KError> {
        self.routed.set(None);
        let Some(on) = &self.on else {
            return Ok(());
        };
        on.status()?;
        let begun = Instant::now();
        let (nb, ghosts, width) = (on.nb, on.ghosts, h.table_width);
        let (n_dec, n_pre) = (h.decode_lens.len(), h.prefill_q_len.len());
        if h.prefill_q_start.len() != n_pre || h.block_table.len() < (n_dec + n_pre) * width {
            return Err(KError::InvalidArg);
        }
        let mut st = on.state.lock().unwrap_or_else(PoisonError::into_inner);
        let bt = st.bt;
        let mut found = None;
        for i in 0..n_dec + n_pre {
            let end = match i.checked_sub(n_dec) {
                None => i64::from(h.decode_lens[i]),
                Some(k) => i64::from(h.prefill_q_start[k]) + i64::from(h.prefill_q_len[k]),
            };
            let n_pages = u32::try_from(end)
                .map_err(|_| KError::InvalidArg)?
                .div_ceil(bt);
            let row = (h.block_table[i * width..(i + 1) * width])
                .get(..n_pages as usize)
                .ok_or(KError::InvalidArg)?;
            if row
                .iter()
                .any(|&e| e < 0 || e as u64 >= u64::from(nb) + u64::from(ghosts))
            {
                return Err(KError::InvalidArg);
            }
            if row.iter().any(|&e| e as u32 >= nb) {
                // One sequence holds pages off the pool at a time ([`crate::PageStep`]).
                if found.is_some() {
                    return Err(KError::InvalidArg);
                }
                found = Some((i, row));
            }
        }
        let Some((i, row)) = found else {
            return Ok(());
        };
        let (routed, first) = match i.checked_sub(n_dec) {
            None => (Routed::Decode { row: i as u32 }, h.decode_lens[i] - 1),
            Some(k) => {
                let before: i64 = h.prefill_q_len[..k].iter().map(|&n| i64::from(n)).sum();
                let len = h.prefill_q_len[k];
                if len <= 0 || len as u32 > MAX_GROUPS * GROUP_ROWS {
                    return Err(KError::InvalidArg);
                }
                let start = h.prefill_q_start[k];
                for g in 0..(len as u32).div_ceil(GROUP_ROWS) {
                    let at = on.words.args + 2 * u64::from(g);
                    let n = (len as u32 - g * GROUP_ROWS).min(GROUP_ROWS);
                    set(&on.shared.link, at, start + (g * GROUP_ROWS) as i32);
                    set(&on.shared.link, at + 1, n as i32);
                }
                let routed = Routed::Prefill {
                    seq: k as u32,
                    row: u32::try_from(before).map_err(|_| KError::InvalidArg)?,
                    len: len as u32,
                };
                (routed, start)
            }
        };
        // Every routed row picks among more than top whole blocks, so no pick is a padding -1.
        if first < 0 || (first as u32 + 1) / self.block <= self.top {
            return Err(KError::InvalidArg);
        }
        st.route(&on.shared.link, row)?;
        st.stats.prepare_ns += begun.elapsed().as_nanos() as u64;
        st.stats.steps += 1;
        if st.stats.steps.is_multiple_of(STATS_STEPS) {
            st.stats.print();
        }
        self.routed.set(Some(routed));
        Ok(())
    }

    /// After a step's results reach the host: a failure of a fetch in it or before it (a page the
    /// answering thread could not read, an ask it never answered), past which they must not be used
    /// ([`crate::Model::step_status`]). It stays until the store stops.
    pub fn status(&self) -> Result<(), KError> {
        self.on.as_ref().map_or(Ok(()), On::status)
    }

    /// Empties the page file, so every later read of a page comes back short: a test's stand-in
    /// for an SSD that fails a read. Debug builds only.
    #[cfg(debug_assertions)]
    pub fn empty_file(&self) -> std::io::Result<()> {
        let Some(on) = &self.on else {
            return Ok(());
        };
        let st = on.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.file.set_len(0)
    }

    /// The fetch step's counts, once the answering thread has counted every call the device ended (a
    /// second at most); `None` while the store is stopped.
    pub fn stats(&self) -> Option<PageStats> {
        let on = self.on.as_ref()?;
        let sh = &on.shared;
        let begun = Instant::now();
        let done = |r: usize| {
            let last = sh.last[r].load(Ordering::Acquire);
            let routed = sh
                .link
                .load(on.words.at[r].0 + store_link::ROUTED, Ordering::Acquire);
            sh.counted[r].load(Ordering::Acquire) == last || routed != last
        };
        while !(0..on.words.at.len()).all(done) && begun.elapsed() < SPIN_FOR {
            std::thread::yield_now();
        }
        Some(
            on.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .stats,
        )
    }

    /// Layer `layer`'s sparse attention of the routed sequence's rows ([`Pages::routed`]), into their
    /// rows of `attn`: per group of rows, select, the K and V routes, located attention. False, with
    /// nothing run, where the step routes nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        s: &Stream,
        b: &crate::StepBatch,
        kv: &KvPool,
        layer: u32,
        q: &Tensor,
        iq: &Tensor,
        scale: f32,
        attn: &Tensor,
    ) -> Result<bool, KError> {
        let Some(routed) = self.routed.get() else {
            return Ok(false);
        };
        let on = self.on.as_ref().ok_or(KError::InvalidArg)?;
        let rank = (self.rank.get(layer as usize).copied().flatten()).ok_or(KError::InvalidArg)?;
        let sp = self.sparse[rank];
        let w = &on.words;
        // The pool flat: one layer whose blocks are its (layer, block) cells. And its V as the
        // plane select reads: one row a position, the index's heads, so a pool page's pooled key
        // is read where the index keeps it and a ghost's in its plane row.
        let flat = KvPool {
            n_blocks: kv.n_layers * kv.n_blocks,
            n_layers: 1,
            ..*kv
        };
        let row = kv.n_kv_heads * kv.head_dim;
        let plane = KvPool {
            k: kv.v,
            v: kv.k,
            n_blocks: kv.n_layers * kv.n_blocks * kv.block_tokens,
            block_tokens: 1,
            n_layers: 1,
            n_kv_heads: self.per_row,
            head_dim: row / self.per_row,
            dtype: kv.dtype,
        };
        let group = sp.index_layer - self.sparse[0].index_layer;
        let link = |at: u64, n: u32| Tensor::new(&on.link, 4 * at, DType::I32, &[1, i64::from(n)]);
        let plane_table = link(w.plane[group as usize], w.entries)?;
        // As wide as the step's block table: the device splits a row's positions by the table it
        // is given where a call has 64 rows or fewer, so the located rows split as the step's own
        // in-memory attention does, bit for bit (a decode row; a prompt row of a chunk of 64 rows
        // or fewer). A longer chunk's rows attend in one split in memory, or on Metal's flash
        // kernel, and in groups of GROUP_ROWS here: the same positions, summed in another order.
        let width = (b.block_table.shape().last().copied())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n <= w.pages)
            .ok_or(KError::InvalidArg)?;
        let tail = link(w.tail[rank], width)?;
        let nd = i64::from(b.decode_rows);
        // Per group: its first row of the step, its rows, and its span (prompt rows) or None.
        let groups: Vec<(i64, i64, Option<u64>)> = match routed {
            Routed::Decode { row } => vec![(i64::from(row), 1, None)],
            Routed::Prefill { row, len, .. } => (0..len.div_ceil(GROUP_ROWS))
                .map(|g| {
                    let n = (len - g * GROUP_ROWS).min(GROUP_ROWS);
                    let r = nd + i64::from(row + g * GROUP_ROWS);
                    (r, i64::from(n), Some(w.args + 2 * u64::from(g)))
                })
                .collect(),
        };
        let top = i64::from(self.top);
        for (r, n, span) in groups {
            let picks = Tensor::new(&on.picks, 0, DType::I32, &[n, top])?;
            let located = Tensor::new(&on.located, 0, DType::I32, &[n, top])?;
            let spare = Tensor::new(&on.spare, 0, DType::I32, &[n, top])?;
            let one = |at: u64| Tensor::new(&on.link, 4 * at, DType::I32, &[1]);
            let (start, lens) = match span {
                Some(at) => (Some(one(at)?), one(at + 1)?),
                None => (None, b.seq_lens.rows(r, 1)?),
            };
            ops::qsa_select(
                s,
                &iq.rows(r, n)?,
                &plane,
                0,
                sp.head,
                &plane_table,
                start.as_ref(),
                &lens,
                self.block,
                self.top,
                &picks,
            )?;
            for (half, out, slots) in [(0, &located, kv.k), (1, &spare, kv.v)] {
                let route = 2 * rank + half;
                let (header, table) = w.at[route];
                let sh = &on.shared;
                // A prompt step queues a call a group, all before the device runs the first.
                let before = sh.last[route].load(Ordering::Relaxed);
                let value = next_value(before);
                sh.last[route].store(value, Ordering::Release);
                sh.wake();
                let entries =
                    Tensor::new(&on.link, 4 * table, DType::I32, &[i64::from(w.entries)])?;
                let call = StoreRoute {
                    link: &on.link,
                    off: 4 * header,
                    max_picks: on.max_picks,
                    max_copies: on.max_copies,
                    staging: &on.staging,
                    slots,
                    value,
                    spin: on.spin,
                };
                if let Err(e) = ops::moe_store_route(s, &call, &picks, n as u32, &entries, out) {
                    // Nothing ran: the call is the answering thread's no more (those before it are).
                    sh.last[route].store(before, Ordering::Release);
                    return Err(e);
                }
            }
            ops::qsa_attn_located(
                s,
                &q.rows(r, n)?,
                &flat,
                0,
                &located,
                &tail,
                start.as_ref(),
                &lens,
                self.block,
                self.top,
                scale,
                &attn.rows(r, n)?,
            )?;
        }
        Ok(true)
    }
}

impl On {
    /// The first failure any route's link holds. It stays: a cell whose copy never ran may hold
    /// another page than its table says.
    fn status(&self) -> Result<(), KError> {
        for &(h, _) in &self.words.at {
            match (self.shared.link).load(h + store_link::STATUS, Ordering::Acquire) {
                0 => {}
                store_link::TIMEOUT => return Err(KError::Timeout),
                store_link::HOST_FAILED => return Err(KError::InvalidArg),
                _ => return Err(KError::Launch),
            }
        }
        Ok(())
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
        if let Some(p) = &st.path {
            let _ = std::fs::remove_file(p);
        }
    }
}

impl State {
    /// The pool bytes of `block`'s positions at layer `layer`, in K (and V).
    fn pool_at(&self, layer: u32, block: u32) -> u64 {
        (u64::from(layer) * u64::from(self.nb) + u64::from(block)) * self.half
    }

    /// The flat block of cache cell `c`.
    fn cell_block(&self, c: u32) -> u32 {
        let block = self.cache[(c / self.layers) as usize];
        (c % self.layers) * self.nb + block
    }

    /// The flat V row of ghost page `x`'s pooled key of its QSA block `j` in index group `g`: the
    /// plane holds, per index group, `block` ghosts' keys a cell; None past the plane's blocks.
    fn plane_row(&self, x: u32, g: u32, j: u32) -> Option<u64> {
        let pc = (x / self.block) * self.groups + g;
        let block = *self.plane.get((pc / self.layers) as usize)?;
        let flat = (pc % self.layers) * self.nb + block;
        Some(u64::from(flat) * u64::from(self.bt) + u64::from((x % self.block) * self.per + j))
    }

    /// The page file's bytes of ghost page `x` of sparse layer `rank`: its K, then its V.
    fn file_at(&self, x: u32, rank: usize) -> u64 {
        (u64::from(x) * self.sparse.len() as u64 + rank as u64) * 2 * self.half
    }

    /// Sets route `rank`'s K and V table entries of page `p` to its cell `cell`'s places, or -1.
    fn set_routes(&self, link: &Link, rank: usize, p: u32, cell: Option<u32>) {
        for j in 0..self.per {
            let v = cell.map_or(-1, |c| {
                (self.cell_block(c) * self.bt + j * self.block) as i32
            });
            let q = u64::from(p * self.per + j);
            set(link, self.words.at[2 * rank].1 + q, v);
            set(link, self.words.at[2 * rank + 1].1 + q, v);
        }
    }

    /// Ghost page `x` leaves every cell: its old bytes are gone.
    fn forget(&mut self, link: &Link, x: u32) {
        for rank in 0..self.sparse.len() {
            if let Some(c) = self.cell_of.remove(&(rank as u32, x)) {
                self.held[c as usize] = None;
                if let Some(&p) = self.page_of.get(&x) {
                    self.set_routes(link, rank, p, None);
                }
            }
        }
    }

    /// Brings the tables to the routed sequence's block table `row` (an entry a page): the pages
    /// that changed since the tables last held it.
    fn route(&mut self, link: &Link, row: &[i32]) -> Result<(), KError> {
        let (n, nb) = (row.len(), self.nb as i32);
        if n > self.words.pages as usize {
            return Err(KError::InvalidArg);
        }
        for p in n..self.mirror.len() {
            let old = self.mirror[p];
            if old >= nb && self.page_of.get(&((old - nb) as u32)) == Some(&(p as u32)) {
                self.page_of.remove(&((old - nb) as u32));
            }
        }
        self.mirror.truncate(n);
        for (p, &e) in row.iter().enumerate() {
            if self.mirror.get(p) == Some(&e) {
                continue;
            }
            self.write_page(link, p as u32, e)?;
        }
        Ok(())
    }

    /// Writes page `p` = block table entry `e` into every table.
    fn write_page(&mut self, link: &Link, p: u32, e: i32) -> Result<(), KError> {
        let nb = self.nb;
        if let Some(&old) = self.mirror.get(p as usize)
            && old as u32 >= nb
            && self.page_of.get(&(old as u32 - nb)) == Some(&p)
        {
            self.page_of.remove(&(old as u32 - nb));
        }
        let ghost = (e as u32).checked_sub(nb);
        if let Some(x) = ghost {
            self.page_of.insert(x, p);
        }
        for (rank, sp) in self.sparse.iter().enumerate() {
            let tail = self.words.tail[rank] + u64::from(p);
            match ghost {
                None => {
                    let flat = sp.kv_layer * nb + e as u32;
                    for j in 0..self.per {
                        let v = (flat * self.bt + j * self.block) as i32;
                        let q = u64::from(p * self.per + j);
                        set(link, self.words.at[2 * rank].1 + q, v);
                        set(link, self.words.at[2 * rank + 1].1 + q, v);
                    }
                    set(link, tail, flat as i32);
                }
                Some(x) => {
                    let cell = self.cell_of.get(&(rank as u32, x)).copied();
                    self.set_routes(link, rank, p, cell);
                    set(link, tail, 0);
                }
            }
        }
        let first = self.sparse[0].index_layer;
        for g in 0..self.groups {
            for j in 0..self.per {
                let v = match ghost {
                    None => {
                        let flat = (first + g) * nb + e as u32;
                        u64::from(flat) * u64::from(self.bt) + u64::from((j + 1) * self.block - 1)
                    }
                    Some(x) => self.plane_row(x, g, j).ok_or(KError::InvalidArg)?,
                };
                set(
                    link,
                    self.words.plane[g as usize] + u64::from(p * self.per + j),
                    v as i32,
                );
            }
        }
        if self.mirror.len() <= p as usize {
            self.mirror.resize(p as usize + 1, -1);
        }
        self.mirror[p as usize] = e;
        Ok(())
    }

    /// Copies pool blocks `outs` to their ghost pages: every sparse layer's K and V to the page file
    /// (page-major: a page's layers and halves in turn), and each index group's pooled keys to the
    /// ghost's plane rows. By pool block, in windows of up to [`WINDOW_BLOCKS`]: one download per
    /// layer and half covers a window's blocks, and each run of consecutive ghost pages in it is one
    /// write of the file range those pages fill. A block that leaves may be one the plane takes
    /// now, so those go first, and the keys go up once no block still to read is one they land in:
    /// the plane's blocks' own keys after the last of them, any other window's after it (the
    /// bytes [`PageSpec::outside`] counts).
    ///
    /// False where the page file refuses a write (a full or failing disk): pages before it may sit
    /// in the file and their keys in the plane, which only the store reads, and nothing else in
    /// the pool changed.
    fn write_out(
        &mut self,
        s: &Stream,
        pool: &KvPool,
        outs: &[(u32, u32)],
    ) -> Result<bool, KError> {
        let plane: HashSet<u32> = self.plane.iter().copied().collect();
        let mut at: Vec<(bool, u32, u32)> = (outs.iter())
            .map(|&(b, g)| (!plane.contains(&b), b, g - self.nb))
            .collect();
        at.sort_unstable();
        let first_others = at.iter().take_while(|a| !a.0).count();
        let (half, ranks) = (self.half as usize, self.sparse.len());
        let page_bytes = 2 * half * ranks;
        let (row, per, block) = (self.row as usize, self.per as usize, self.block as usize);
        let first_index = self.sparse[0].index_layer;
        let most = (WINDOW_BLOCKS as usize).min(at.len());
        let (groups, held) = (self.groups as usize, first_others.max(most));
        // Sized once: no buffer grows past what the plan counts.
        let mut part = Vec::with_capacity(WINDOW_BLOCKS as usize * half);
        let mut out = Vec::with_capacity(most * page_bytes);
        let mut keys = Vec::with_capacity(held * groups * per * row);
        // Runs of consecutive plane rows: (first row's byte, its range of `keys`).
        let mut runs: Vec<Run> = Vec::with_capacity(held * groups);
        let mut i = 0;
        while i < at.len() {
            let (kind, first) = (at[i].0, at[i].1);
            let mut j = i + 1;
            while j < at.len() && at[j].0 == kind && at[j].1 < first + WINDOW_BLOCKS {
                j += 1;
            }
            let window = &at[i..j];
            let span = (window[window.len() - 1].1 - first + 1) as usize;
            part.resize(span * half, 0u8);
            out.resize(window.len() * page_bytes, 0u8);
            for rank in 0..ranks {
                let layer = self.sparse[rank].kv_layer;
                for (h, buf) in [pool.k, pool.v].into_iter().enumerate() {
                    s.download(buf, self.pool_at(layer, first), &mut part)?;
                    for (k, &(_, b, _)) in window.iter().enumerate() {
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
                while e < window.len() && window[e].2 == window[e - 1].2 + 1 {
                    e += 1;
                }
                let bytes = &out[k * page_bytes..e * page_bytes];
                if crate::gguf::write_all_at(&self.file, self.file_at(window[k].2, 0), bytes)
                    .is_err()
                {
                    return Ok(false);
                }
                k = e;
            }
            // Each block's pooled keys sit in its index V at the last position of each QSA block.
            for g in 0..self.groups {
                s.download(pool.v, self.pool_at(first_index + g, first), &mut part)?;
                for &(_, b, x) in window {
                    let dst = self.plane_row(x, g, 0).ok_or(KError::InvalidArg)? * self.row;
                    let from = keys.len();
                    for q in 0..per {
                        let src = (b - first) as usize * half + ((q + 1) * block - 1) * row;
                        keys.extend_from_slice(&part[src..src + row]);
                    }
                    match runs.last_mut() {
                        Some((d, r)) if *d + r.len() as u64 == dst => r.end = keys.len(),
                        _ => runs.push((dst, from..keys.len())),
                    }
                }
            }
            i = j;
            if i >= first_others {
                for (dst, r) in runs.drain(..) {
                    s.upload(pool.v, dst, &keys[r])?;
                }
                keys.clear();
            }
        }
        self.stats.pages_written += outs.len() as u64;
        let bytes = part.capacity()
            + out.capacity()
            + keys.capacity()
            + runs.capacity() * RUN_BYTES as usize;
        self.stats.write_bytes = self.stats.write_bytes.max(bytes as u64);
        Ok(true)
    }

    /// The ghost page of each pick (a QSA block of the routed sequence) where it is one, in pick
    /// order, each once.
    fn ghosts_of(&self, picks: &[u32]) -> Result<Vec<u32>, KError> {
        let nb = self.nb as i32;
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for &b in picks {
            let e = *self
                .mirror
                .get((b / self.per) as usize)
                .ok_or(KError::InvalidArg)?;
            if e >= nb && seen.insert(e) {
                out.push((e - nb) as u32);
            }
        }
        Ok(out)
    }

    /// A cell for a page this call needs: the clock's next cell that holds nothing this call picks
    /// and that no call picked since the hand last passed it. None after two turns: every cell
    /// holds a page the call picks.
    fn victim(&mut self, rank: u32, wanted: &HashSet<u32>) -> Option<u32> {
        let n = self.held.len();
        for _ in 0..2 * n {
            let c = self.hand;
            self.hand = (self.hand + 1) % n;
            match self.held[c] {
                Some((r, x)) if r == rank && wanted.contains(&x) => {}
                Some(_) if self.picked[c] => self.picked[c] = false,
                _ => return Some(c as u32),
            }
        }
        None
    }
}

/// The answering thread: answers each route's asks while its call is in flight, and counts each
/// K route's picks once the device ends the call.
struct Answerer {
    state: Arc<Mutex<State>>,
    shared: Arc<Shared>,
    /// Each route's header word.
    heads: Vec<u64>,
    staging: Link,
    max_picks: u32,
    /// K calls counted.
    clock: u64,
}

impl Answerer {
    fn run(mut self) {
        let mut moved = Instant::now();
        let routes = self.shared.last.len();
        while !self.shared.stop.load(Ordering::Acquire) {
            let (mut busy, mut progress) = (false, false);
            for r in 0..routes {
                let last = self.shared.last[r].load(Ordering::Acquire);
                let counted = self.shared.counted[r].load(Ordering::Relaxed);
                if last == counted {
                    continue;
                }
                busy = true;
                let w = self.header(r);
                let shared = Arc::clone(&self.shared);
                let link = &shared.link;
                // The device runs a route's calls in order, so an ask or an end past the last
                // counted call is the call in flight's, though later ones may be queued.
                let ask = link.load(w + store_link::ASK, Ordering::Acquire);
                if ask != link.load(w + store_link::ANSWER, Ordering::Relaxed) {
                    let live = in_flight(counted, last, ask & !0xff);
                    self.answer(r, ask, live);
                    progress = true;
                }
                let routed = link.load(w + store_link::ROUTED, Ordering::Acquire);
                if in_flight(counted, last, routed) {
                    self.count(r, routed);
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

    /// Route `r`'s header word.
    fn header(&self, r: usize) -> u64 {
        self.heads[r]
    }

    /// Route `r`'s picks of the call in flight, as the device wrote them.
    fn picks(&self, st: &State, w: u64) -> Result<Vec<u32>, KError> {
        let link = &self.shared.link;
        let n = word(link, w + store_link::PICKS);
        if n > self.max_picks {
            return Err(KError::InvalidArg);
        }
        let v: Vec<u32> = (0..u64::from(n))
            .map(|j| word(link, w + store_link::PICK0 + j))
            .collect();
        match v.iter().all(|&b| b < st.words.entries) {
            true => Ok(v),
            false => Err(KError::InvalidArg),
        }
    }

    /// Answers route `r`'s ask `ask` of a call in flight (`live`), or on a failure sets
    /// `HOST_FAILED`. An ask of no call in flight, or one after a failure, gets no copies.
    fn answer(&mut self, r: usize, ask: u32, live: bool) {
        let w = self.header(r);
        let shared = Arc::clone(&self.shared);
        let link = &shared.link;
        let failed = link.load(w + store_link::STATUS, Ordering::Acquire) != 0;
        let begun = Instant::now();
        let copies = match !live || failed {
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

    /// Writes copy `c` of the route whose header is word `w`.
    fn copy(&self, st: &State, w: u64, c: usize, src: u64, dst: u64, bytes: u64) {
        let link = &self.shared.link;
        for (h, x) in [src, dst, bytes].into_iter().enumerate() {
            let at = w + st.words.copies_at + 6 * c as u64 + 2 * h as u64;
            link.store(at, x as u32, Ordering::Relaxed);
            link.store(at + 1, (x >> 32) as u32, Ordering::Relaxed);
        }
    }

    /// The K route of rank `r / 2` asked: places up to [`STAGED_PAGES`] of the ghost pages its picks
    /// miss in cells by the clock, reads them (K and V, or K alone once the staging's V half is
    /// full) into the staging, and hands over the K copies and the K table's new entries; the V
    /// route copies or reads the V halves next. The call asks again while pages are missing.
    fn stage_k(&mut self, r: usize) -> Result<u32, KError> {
        let rank = r / 2;
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let st = &mut *guard;
        let (w, table) = st.words.at[r];
        let picks = self.picks(st, w)?;
        let ghosts = st.ghosts_of(&picks)?;
        let wanted: HashSet<u32> = ghosts.iter().copied().collect();
        let link = &self.shared.link;
        let mut missing: Vec<u32> = (ghosts.into_iter())
            .filter(|&x| !st.cell_of.contains_key(&(rank as u32, x)))
            .collect();
        // An ask though every pick has a cell: the device's table and the host's disagree.
        if missing.is_empty() {
            return Err(KError::InvalidArg);
        }
        missing.truncate(STAGED_PAGES as usize);
        let half = st.half;
        let v_base = u64::from(STAGED_PAGES) * half;
        let mut placed = Vec::with_capacity(missing.len());
        for &x in &missing {
            let c = st.victim(rank as u32, &wanted).ok_or(KError::InvalidArg)?;
            if let Some((r2, x2)) = st.held[c as usize].take() {
                st.cell_of.remove(&(r2, x2));
                if let Some(&p2) = st.page_of.get(&x2) {
                    st.set_routes(link, r2 as usize, p2, None);
                }
            }
            st.held[c as usize] = Some((rank as u32, x));
            st.picked[c as usize] = true;
            st.cell_of.insert((rank as u32, x), c);
            let v = match st.staged_v < STAGED_PAGES {
                true => {
                    st.staged_v += 1;
                    Some(v_base + u64::from(st.staged_v - 1) * half)
                }
                false => None,
            };
            placed.push((x, c, v));
        }
        let pieces: Vec<(u64, u64)> = (placed.iter())
            .map(|&(x, _, v)| {
                (
                    st.file_at(x, rank),
                    if v.is_some() { 2 * half } else { half },
                )
            })
            .collect();
        let t = Instant::now();
        let staging = &mut self.staging;
        let landed = st.reader.read(&pieces, |k, bytes| {
            let (_, _, v) = placed[k];
            staging.write(k as u64 * half, &bytes[..half as usize])?;
            match v {
                Some(at) => staging.write(at, &bytes[half as usize..]),
                None => Ok(()),
            }
        });
        st.stats.read_ns += t.elapsed().as_nanos() as u64;
        landed?;
        for (k, &(x, c, v)) in placed.iter().enumerate() {
            let dst = u64::from(st.cell_block(c)) * half;
            self.copy(st, w, k, k as u64 * half, dst, half);
            let p = *st.page_of.get(&x).ok_or(KError::InvalidArg)?;
            for j in 0..st.per {
                let at = (st.cell_block(c) * st.bt + j * st.block) as i32;
                set(link, table + u64::from(p * st.per + j), at);
            }
            let src = match v {
                Some(at) => Src::Staged(at),
                None => Src::File(st.file_at(x, rank) + half),
            };
            st.pending[rank].push(Pending { x, cell: c, src });
        }
        let n = placed.len() as u64;
        st.stats.misses += n;
        st.stats.pages_read += n;
        st.stats.bytes_read += pieces.iter().map(|p| p.1).sum::<u64>();
        Ok(placed.len() as u32)
    }

    /// The V route of rank `r / 2` asked: copies the V halves its K route staged, or, once none is
    /// staged, reads up to [`STAGED_PAGES`] of the rest into the staging and copies those, and
    /// brings the V table to the K table's for them.
    fn stage_v(&mut self, r: usize) -> Result<u32, KError> {
        let rank = r / 2;
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let st = &mut *guard;
        let (w, table) = st.words.at[r];
        let half = st.half;
        let v_base = u64::from(STAGED_PAGES) * half;
        let pending = std::mem::take(&mut st.pending[rank]);
        if pending.is_empty() {
            return Err(KError::InvalidArg);
        }
        let (staged, mut rest): (Vec<Pending>, Vec<Pending>) =
            (pending.into_iter()).partition(|p| matches!(p.src, Src::Staged(_)));
        let now: Vec<(Pending, u64)> = if !staged.is_empty() {
            st.staged_v = 0;
            (staged.into_iter())
                .map(|p| match p.src {
                    Src::Staged(at) => (p, at),
                    Src::File(_) => unreachable!("partitioned"),
                })
                .collect()
        } else {
            let take: Vec<Pending> = rest
                .drain(..rest.len().min(STAGED_PAGES as usize))
                .collect();
            let pieces: Vec<(u64, u64)> = (take.iter())
                .map(|p| match p.src {
                    Src::File(at) => (at, half),
                    Src::Staged(_) => unreachable!("partitioned"),
                })
                .collect();
            let t = Instant::now();
            let staging = &mut self.staging;
            let landed = st.reader.read(&pieces, |k, bytes| {
                staging.write(v_base + k as u64 * half, bytes)
            });
            st.stats.read_ns += t.elapsed().as_nanos() as u64;
            landed?;
            st.stats.bytes_read += half * take.len() as u64;
            (take.into_iter().enumerate())
                .map(|(k, p)| (p, v_base + k as u64 * half))
                .collect()
        };
        st.pending[rank] = rest;
        let link = &self.shared.link;
        let mut n = 0;
        for &(p, src) in &now {
            // A cell another page took since the K route placed this one keeps that page's bytes.
            if st.held[p.cell as usize] != Some((rank as u32, p.x)) {
                continue;
            }
            let dst = u64::from(st.cell_block(p.cell)) * half;
            self.copy(st, w, n, src, dst, half);
            n += 1;
            let page = *st.page_of.get(&p.x).ok_or(KError::InvalidArg)?;
            for j in 0..st.per {
                let at = (st.cell_block(p.cell) * st.bt + j * st.block) as i32;
                set(link, table + u64::from(page * st.per + j), at);
            }
        }
        Ok(n as u32)
    }

    /// Counts route `r`'s calls up to `last`, the latest the device ended: a K route's picks (of the
    /// latest call whose picks the link still holds) mark their cells
    /// picked and count as picks.
    fn count(&mut self, r: usize, last: u32) {
        if r.is_multiple_of(2) {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let st = &mut *guard;
            if let Ok(picks) = self.picks(st, st.words.at[r].0) {
                self.clock += 1;
                let mut prev = u32::MAX;
                for &b in &picks {
                    let p = b / st.per;
                    if p == prev {
                        continue;
                    }
                    prev = p;
                    let x = match st.mirror.get(p as usize) {
                        Some(&e) if e as u32 >= st.nb => e as u32 - st.nb,
                        _ => continue,
                    };
                    if let Some(&c) = st.cell_of.get(&((r / 2) as u32, x)) {
                        st.picked[c as usize] = true;
                    }
                }
                st.stats.picks += picks.len() as u64;
            }
        }
        self.shared.counted[r].store(last, Ordering::Release);
    }
}

/// Whether call value `v` ([`next_value`]) comes after `from` and not after `to`: a call issued
/// since `from` was counted, where `to` is the latest issued.
fn in_flight(from: u32, to: u32, v: u32) -> bool {
    let after = |a: u32, b: u32| (b.wrapping_sub(a) as i32) > 0;
    v != 0 && after(from, v) && !after(to, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt step queues a route's calls for every group before the device runs the first, so
    /// an ask of any call after the last counted one is in flight, through the values' wrap.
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

    #[test]
    fn the_switch_reads_its_settings() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string())
        };
        let on = QsaPages::read(env(&[]));
        assert_eq!(on.map(|p| p.cache_cells), Some(None), "on by default");
        assert_eq!(QsaPages::read(env(&[("LARCH_QSA_PAGES", "0")])), None);
        assert_eq!(QsaPages::read(env(&[("LARCH_QSA_PAGES", "off")])), None);
        assert_eq!(QsaPages::read(env(&[("LARCH_QSA_PAGES", "x")])), None);
        // A folder that takes a page file; one that does not keeps the pages in memory.
        let dir = std::env::temp_dir();
        let dir_var = dir.to_str().unwrap().to_string();
        let set = QsaPages::read(|k: &str| match k {
            "LARCH_QSA_PAGES" => Some("64".into()),
            "LARCH_QSA_PAGES_DIR" => Some(dir_var.clone()),
            _ => None,
        });
        assert_eq!(
            set,
            Some(QsaPages {
                cache_cells: Some(64),
                dir
            })
        );
        let missing = env(&[("LARCH_QSA_PAGES_DIR", "/larch-no-such-folder")]);
        assert_eq!(QsaPages::read(missing), None);
    }

    /// A page-out copies each page to the page file and its pooled keys to the plane, though the
    /// plane's block is one that leaves after a window whose keys land in it; and the memory plan
    /// counts every byte the store holds outside the pool.
    #[test]
    fn a_page_out_keeps_every_byte_and_the_plan_counts_its_buffers() {
        use larch_kernels::{CPU, Device};
        let dev = Device::open(CPU).unwrap();
        let s = Stream::new(&dev).unwrap();
        let env = QsaPages {
            cache_cells: None,
            dir: std::env::temp_dir(),
        };
        let mut p = Pages::new(Some(env), &[Some((2, 0)), Some((2, 1))], 4, 2, 2, 3).unwrap();
        // 3 layers of 100 blocks of 16 positions, 8 bytes a position; many ghosts, so the
        // tables outweigh the staging.
        let (nb, ghosts, row) = (100u32, 50_000u32, 8u64);
        let half = 16 * row;
        let bytes = 3 * u64::from(nb) * half;
        let fill = |seed: u64| -> Vec<u8> { (0..bytes).map(|i| (i * seed % 251) as u8).collect() };
        let (k0, v0) = (fill(7), fill(13));
        let (k, v) = (
            Buffer::alloc(&dev, bytes).unwrap(),
            Buffer::alloc(&dev, bytes).unwrap(),
        );
        s.upload(&k, 0, &k0).unwrap();
        s.upload(&v, 0, &v0).unwrap();
        let pool = KvPool {
            k: &k,
            v: &v,
            n_blocks: nb,
            block_tokens: 16,
            n_layers: 3,
            n_kv_heads: 1,
            head_dim: 4,
            dtype: DType::F16,
        };
        // Two windows; the plane's block leaves in the second, after the first's keys.
        let outs: Vec<(u32, u32)> = (0..6)
            .chain(70..76)
            .zip(0..12)
            .map(|(b, x)| (b, nb + x))
            .collect();
        let step = PageStep {
            ghosts,
            outs: &outs,
            cache: &[90],
            plane: &[72],
        };
        assert!(p.sync(&s, &pool, &step).unwrap());
        let mut plane = vec![0u8; bytes as usize];
        s.download(&v, 0, &mut plane).unwrap();
        let on = p.on.as_ref().unwrap();
        let st = on.state.lock().unwrap();
        let at = |layer: u64, b: u32| ((layer * u64::from(nb) + u64::from(b)) * half) as usize;
        for &(b, g) in &outs {
            let x = g - nb;
            for rank in 0..2 {
                let mut page = vec![0u8; 2 * half as usize];
                crate::gguf::read_exact_at(&st.file, st.file_at(x, rank), &mut page).unwrap();
                let (kb, vb) = page.split_at(half as usize);
                let from = at(rank as u64, b);
                assert_eq!(
                    kb,
                    &k0[from..from + half as usize],
                    "page {x} rank {rank} K"
                );
                assert_eq!(
                    vb,
                    &v0[from..from + half as usize],
                    "page {x} rank {rank} V"
                );
            }
            for j in 0..4 {
                let to = (st.plane_row(x, 0, j).unwrap() * row) as usize;
                let from = at(2, b) + ((j as usize + 1) * 4 - 1) * row as usize;
                assert_eq!(plane[to..to + 8], v0[from..from + 8], "page {x} key {j}");
            }
        }
        // The device buffers as `start` sizes them: the staging, the link and the pick lists.
        let (r, groups, per, pages) = (2u64, 1u64, 4u64, u64::from(nb + ghosts));
        let max_picks = GROUP_ROWS * 2;
        let head = store_link::bytes(max_picks, STAGED_PAGES).next_multiple_of(8) / 4;
        let words =
            2 * r * head + (2 * r + groups) * pages * per + r * pages + 2 * u64::from(MAX_GROUPS);
        let staged = 2 * u64::from(STAGED_PAGES) * half;
        let device = staged + 4 * words + 3 * 4 * u64::from(max_picks);
        assert_eq!(st.stats.device_bytes, device);
        // A page-out's buffers: a window of K and V, and the keys of the plane's blocks it holds.
        let keys = groups * (per * row + RUN_BYTES);
        let window = u64::from(WINDOW_BLOCKS) * (half + 2 * r * half + keys);
        assert!(st.stats.write_bytes > 0 && st.stats.write_bytes <= window);
        // The plan: those, the reader's buffers (a staging's worth of pages), the device's
        // rounding and the host's lists.
        let spec = p.spec(16, row).unwrap();
        let host = u64::from(max_picks) * ASK_PICK_BYTES
            + r * u64::from(STAGED_PAGES) * std::mem::size_of::<Pending>() as u64
            + u64::from(spec.cache_cells + 3) * HOST_CELL_BYTES
            + pages * (HOST_PAGE_BYTES + HOST_CELL_BYTES + 12)
            + u64::from(spec.blocks(ghosts).1) * 16;
        let plane_keys = u64::from(spec.blocks(ghosts).1) * keys;
        assert_eq!(
            spec.outside(nb, ghosts),
            device + staged + window + plane_keys + 5 * BUFFER_ROUNDING + host
        );
    }

    #[test]
    fn a_dense_layer_keeps_every_page() {
        let env = || {
            Some(QsaPages {
                cache_cells: None,
                dir: "/".into(),
            })
        };
        let p = Pages::new(env(), &[Some((2, 0)), Some((2, 1))], 4, 2, 2, 3).unwrap();
        assert_eq!(p.rank, vec![Some(0), Some(1)]);
        assert_eq!(p.groups(), 1);
        assert!(Pages::new(env(), &[None, Some((2, 0))], 4, 2, 2, 3).is_none());
        let spec = p.spec(16, 64).unwrap();
        // (2 + 1) blocks of 4 under 2,048 tokens: the first 128 pages; 2 rows x 2 picks x 2 layers.
        assert_eq!((spec.first_pages, spec.last_pages), (128, 64));
        assert_eq!((spec.cells_per_block, spec.cache_cells), (3, 8));
        assert_eq!((spec.plane_groups, spec.ghosts_per_cell), (1, 4));
        // 8 cells in 3 blocks; 10 ghosts take 3 plane cells, in 1 block.
        assert_eq!(spec.blocks(0), (3, 0));
        assert_eq!(spec.blocks(10), (4, 1));
        assert!(p.spec(6, 64).is_none());
        // m18's 10 sparse layers, 4 a row of 3 index layers, top 512 of 4-position blocks, 1 KiB
        // rows: the figures the engine's fit test plans with.
        let layers: Vec<_> = (0..10).map(|r| Some((10 + r / 4, r % 4))).collect();
        let m18 = Pages::new(env(), &layers, 4, 512, 4, 13)
            .unwrap()
            .spec(16, 1024)
            .unwrap();
        assert_eq!(
            (
                m18.outside_bytes,
                m18.outside_page_bytes,
                m18.outside_plane_bytes
            ),
            (59_858_659, 496, 12_376)
        );
    }
}
