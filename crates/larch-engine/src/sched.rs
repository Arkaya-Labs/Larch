//! Scheduler and KV bookkeeping (architecture 9.3, 9.4, D14): continuous batching, chunked prefill,
//! preemption by recompute, 16-token blocks and parked sessions. Pure host code: the engine thread
//! runs each [`StepPlan`] on the device and hands the sampled tokens to [`Scheduler::complete`].

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use larch_model::PageSpec;
use larch_model::vision::IMAGE_TOKEN;
use larch_records::{
    EngineError, Finish, Outcome, ReclaimEvent, ReclaimReason, RequestClass, RequestSpan, ReuseMiss,
};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{RngCore, SeedableRng};

use crate::board::{Board, Proposal, path_tokens};
use crate::grammar::Live;
use crate::guess::{
    Budget, Costs, Drafter, Drafts, EXPLORE, Hits, PROBE_TOP, Row, chained, cut_tree, expected,
    tree_labels, tree_order,
};
use crate::lifecycle::Completion;
use crate::prefix::{Checkpoint, PrefixCache};
use crate::suffix::SuffixDrafter;
use crate::{Class, EngineEvent, MAX_GUESSES, Request, SampledToken, SamplingParams};
use larch_model::odds::{Odds, RowOdds};

/// Tokens a KV pool block holds: the engine gives each sequence whole blocks.
pub const BLOCK_TOKENS: usize = 16;

/// The most rows a step of decoding sequences reaches with their checks (each sequence's last
/// token plus its guesses): up to 16 rows a Metal step runs the matmuls through the same mmvq
/// kernels as a one-row decode, so a check keeps decode's numerics. Under fast checks
/// ([`Scheduler::fast_checks`]) as many a sequence that may check.
const CHECK_ROWS: usize = 16;

/// The tokens a step sampled, by request, in [`Scheduler::logits`] order.
pub(crate) type Sampled = Vec<(u64, SampledToken)>;

/// One logits row of a step.
pub(crate) struct Logit {
    pub(crate) id: u64,
    /// Its row in the step's batch.
    pub(crate) row: usize,
    /// The position it computes.
    pub(crate) pos: usize,
    /// Reported on the request's observation channel.
    pub(crate) observe: bool,
    /// Samples the request's next token.
    pub(crate) sample: bool,
}

/// Released session ids remembered so a late completion cannot park under them (10.1.1).
const RELEASED_RING: usize = 4096;

/// An observed request's prefill chunk at most. Its boundaries then do not move with the logits
/// budget, which free memory sizes from step to step; the numerics depend on them (a 450-token
/// passage on the target MoE scored 0.497 to 0.504 nats/token at chunks of 64, 128 and 512), so
/// without the cap scoring one version twice could disagree by up to 2 %.
pub(crate) const OBSERVE_CHUNK: usize = 128;

/// Activations requests running at once: a step taps at most this many, so the tap rows and
/// their output fit the scratch reserved for them at load (`Dims::tap_seats`).
pub(crate) const TAP_SEATS: usize = 4;

/// Background rows a step decodes beside a foreground row. A dense model reads every weight once a
/// step whatever the batch, so the whole batch runs.
// ponytail: a constant, since the knob registry is the frozen larch-records contract; becomes a
// knob set from the model class when the first MoE arch loads (an MoE in RAM wants 0). A budget
// below the whole batch fills with the oldest background rows (no rotation), and a foreground
// start or chunk takes a seat or KV from background rows only as any row does (a free seat, an
// empty plan); add both when a bench shows a chat waiting on a full set of workers.
pub(crate) const BACKGROUND_ROWS: usize = usize::MAX;

/// The KV block free list. Freeing a free block panics: a double free is a scheduler bug.
///
/// Ids from the pool's [`Blocks::total`] on are ghosts ([`Scheduler::enable_pages`]): pages a
/// sequence moved to the model's page file on the SSD (page `id - total`), which keep their place
/// in its block table and their references as pool blocks do. They hold no pool memory: the free
/// list, [`Blocks::used`] and the tokens used count the pool alone.
pub(crate) struct Blocks {
    free: Vec<u32>,
    is_free: Vec<bool>,
    pub(crate) refs: Vec<u32>,
    computed: Vec<u8>,
    tokens_used: usize,
    pool: u32,
    /// Free ghost ids, the lowest taken first so the page file stays short.
    ghosts: BTreeSet<u32>,
}

impl Blocks {
    fn new(n: u32) -> Blocks {
        Blocks::with_ghosts(n, 0)
    }

    /// `n` pool blocks and `ghosts` ghost ids after them.
    fn with_ghosts(n: u32, ghosts: u32) -> Blocks {
        let all = n as usize + ghosts as usize;
        Blocks {
            free: (0..n).rev().collect(),
            is_free: vec![true; all],
            refs: vec![0; all],
            computed: vec![0; all],
            tokens_used: 0,
            pool: n,
            ghosts: (n..n + ghosts).collect(),
        }
    }

    pub(crate) fn total(&self) -> usize {
        self.pool as usize
    }

    /// Whether `b` is a ghost: a page on the SSD.
    pub(crate) fn is_ghost(&self, b: u32) -> bool {
        b >= self.pool
    }

    /// The ghost ids, handed out or free.
    pub(crate) fn ghosts_total(&self) -> usize {
        self.is_free.len() - self.total()
    }

    /// The ghost ids handed out.
    pub(crate) fn ghosts_live(&self) -> usize {
        self.is_free.len() - self.total() - self.ghosts.len()
    }

    /// Of `blocks`, those in the pool.
    pub(crate) fn in_pool(&self, blocks: &[u32]) -> usize {
        blocks.iter().filter(|&&b| b < self.pool).count()
    }

    fn alloc_ghost(&mut self) -> Option<u32> {
        let g = self.ghosts.pop_first()?;
        self.is_free[g as usize] = false;
        self.refs[g as usize] = 1;
        Some(g)
    }

    pub(crate) fn used(&self) -> usize {
        self.total() - self.free.len()
    }

    fn alloc(&mut self) -> Option<u32> {
        let b = self.free.pop()?;
        self.is_free[b as usize] = false;
        self.refs[b as usize] = 1;
        Some(b)
    }

    fn set_computed(&mut self, block: u32, n: usize) {
        let ghost = self.is_ghost(block);
        let old = &mut self.computed[block as usize];
        if !ghost {
            self.tokens_used = self.tokens_used - usize::from(*old) + n;
        }
        *old = n as u8;
    }

    fn completed(&mut self, seq: &Seq, start: usize, end: usize) {
        for i in start / BLOCK_TOKENS..blocks_for(end) {
            self.set_computed(seq.blocks[i], (end - i * BLOCK_TOKENS).min(BLOCK_TOKENS));
        }
    }

    pub(crate) fn retain(&mut self, b: u32) {
        assert!(self.refs[b as usize] > 0, "pin free block");
        self.refs[b as usize] = self.refs[b as usize]
            .checked_add(1)
            .expect("block references");
    }

    pub(crate) fn release(&mut self, b: u32) {
        assert!(!self.is_free[b as usize], "KV block {b} freed twice");
        self.refs[b as usize] -= 1;
        if self.refs[b as usize] != 0 {
            return;
        }
        self.set_computed(b, 0);
        self.is_free[b as usize] = true;
        match self.is_ghost(b) {
            true => _ = self.ghosts.insert(b),
            false => self.free.push(b),
        }
    }
}

/// A token history and its KV: `tokens[..n_kv]` have KV entries in `blocks`.
#[derive(Default)]
pub(crate) struct Seq {
    pub(crate) tokens: Vec<u32>,
    pub(crate) n_kv: usize,
    pub(crate) blocks: Vec<u32>,
    /// Engine clock when it parked, for least-recently-used reclaim.
    last_used: u64,
    generation: u64,
    namespace: Namespace,
    note: Note,
    /// A parked sequence's recurrent state slot, holding the state after `tokens[..n_kv]`.
    pub(crate) state: Option<u32>,
    /// That state in host memory instead, once [`Scheduler::take_slot`] took its slot; empty
    /// while the step that took it has yet to copy it ([`StepPlan::spills`]). Shared: a turn that
    /// resumes at its checkpoint holds the one the prefix cache may hold too, with no copy, and
    /// the engine's LARCH_STATE_WARM=1 lends it to a thread a while ([`Scheduler::warm_states`]).
    pub(crate) host: Option<Arc<Vec<u8>>>,
    /// That state on disk instead, once host memory had no room for it ([`Scheduler::spill_room`]);
    /// its next turn reads it back ([`Scheduler::unspill_state`]).
    pub(crate) disk: Option<StateFile>,
    /// Its last turn ended in tool calls ([`Scheduler::awaits_tools`]): it is back in seconds.
    awaits_tools: bool,
    /// Its KV moved out of the pool instead of going ([`Scheduler::spill_kv`]): `blocks` is
    /// empty meanwhile, and its next turn loads it back before it starts.
    pub(crate) kv: Option<KvSpill>,
    /// A hybrid's own checkpoint ([`Req::cut_save`]): the recurrent state after its first this
    /// many tokens, a block boundary by its history end, in host memory. Its state parks at its
    /// turn's end, past the reply the next prompt carries re-rendered; that turn resumes here
    /// ([`Scheduler::resume_at_cut`]) instead of reading its history again. The prefix cache keeps
    /// the same checkpoint only on a block it indexes, which it cannot for every agent's history.
    pub(crate) cut: Option<(usize, Held)>,
}

/// A host-side recurrent state: in host memory, or in a file once host memory had no room.
#[derive(Debug)]
pub(crate) enum Held {
    Ram(Arc<Vec<u8>>),
    Disk(StateFile),
}

/// A recurrent state in an unnamed file ([`to_file`]), written and read back on threads of its own
/// ([`state_files_async`]), so a 64 MB state's write or read does not hold up the engine thread's
/// step plan: the scheduler reads ahead the states of the requests that start soon
/// ([`Scheduler::prefetch_states`]) and waits only for a read not yet done.
#[derive(Debug)]
pub(crate) enum StateFile {
    /// Written.
    Done(std::fs::File),
    /// Being written, or read ahead: the file once written, with its bytes once read.
    Busy(Job<(std::fs::File, Option<Vec<u8>>)>),
    /// Being read ahead (after its write, where that was still going).
    Reading(Job<(std::fs::File, Option<Vec<u8>>)>),
    /// Its read ahead found no thread to run on; reading it back fails.
    Lost,
}

impl StateFile {
    /// `bytes` in a new unnamed file in `dir`: written on a thread of its own where
    /// [`state_files_async`], else now (None where it cannot be written). A write that fails on
    /// its thread fails the read back ([`Self::take`]), which drops the state, as a file that
    /// cannot be read does. Dropped before its thread ends, the thread joins `orphans`.
    fn write(dir: Option<&std::path::Path>, bytes: Vec<u8>, orphans: &Orphans) -> Option<Self> {
        if !state_files_async() {
            return to_file(dir, &bytes).map(Self::Done);
        }
        let dir = dir.map(std::path::Path::to_path_buf);
        let len = bytes.len();
        let job = std::thread::Builder::new()
            .name("larch-state-write".into())
            .spawn(move || {
                use std::io::Write;
                let mut file = unnamed_file(dir.as_deref())?;
                file.write_all(&bytes)?;
                Ok((file, None))
            })
            .ok()?;
        Some(Self::Busy(Job::new(job, len, orphans)))
    }

    /// Reads the bytes back on a thread of its own, after the write where that is still going, for
    /// [`Self::take`]. Unchanged once a read is under way, or where [`state_files_async`] is off.
    /// Where no thread starts, the state is lost: its read back fails, as an unreadable file's.
    /// Dropped before its thread ends, the thread joins `orphans`.
    fn prefetch(self, orphans: &Orphans) -> Self {
        if !state_files_async() || self.prefetched() {
            return self;
        }
        let len = match &self {
            Self::Done(file) => file.metadata().map_or(0, |m| m.len() as usize),
            Self::Busy(job) | Self::Reading(job) => job.bytes,
            Self::Lost => 0,
        };
        let read = move || {
            let (mut file, bytes) = match self {
                Self::Done(file) => (file, None),
                Self::Busy(job) | Self::Reading(job) => job.join()?,
                Self::Lost => return Err(std::io::Error::other("a state file was lost")),
            };
            let bytes = match bytes {
                Some(b) => b,
                None => from_file(&mut file)?,
            };
            Ok((file, Some(bytes)))
        };
        match std::thread::Builder::new()
            .name("larch-state-read".into())
            .spawn(read)
        {
            Ok(job) => Self::Reading(Job::new(job, len, orphans)),
            Err(_) => Self::Lost,
        }
    }

    /// Being written, or read ahead already: [`Self::take`] waits for no more than what is left.
    /// A read ahead of a write still going ([`Self::prefetch`]) joins it.
    fn prefetched(&self) -> bool {
        matches!(self, Self::Reading(_) | Self::Lost)
    }

    /// The bytes written: the read ahead's, else read now.
    fn take(self) -> std::io::Result<Vec<u8>> {
        let (mut file, bytes) = match self {
            Self::Done(file) => (file, None),
            Self::Busy(job) | Self::Reading(job) => job.join()?,
            Self::Lost => return Err(std::io::Error::other("a state file was lost")),
        };
        match bytes {
            Some(bytes) => Ok(bytes),
            None => from_file(&mut file),
        }
    }
}

/// LARCH_STATE_FILES_ASYNC=0: a parked state's or checkpoint's file is written and read back on the
/// engine thread while it plans a step, as before. By default threads of their own write it and
/// read it ahead ([`StateFile`]).
fn state_files_async() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_STATE_FILES_ASYNC").map_or(true, |v| v != "0"))
}

/// LARCH_FILES_NO_CACHE=1 (macOS): the engine's own files ([`unnamed_file`]: parked states and
/// KV out of host memory or the pool, checkpoint files, pin exports) skip the page cache
/// ([`larch_sys::no_page_cache`]), as the SSD expert store's reads do. Cached, their pages compete
/// with the parked states in host memory, which macOS compresses instead: at 16 conversations on
/// the M5 (q36, 11 Dec, SE2 and DG1) a load of a parked state from host memory first waited
/// 55.6 ms on page faults (p90 256 ms) for a 4.4 ms copy, with 2.9 to 3.9 million compressions a
/// run. Reads of these files then always come from the SSD. On by default (LARCH_FILES_NO_CACHE=0
/// keeps them cached): with LARCH_STATE_WARM it ran 158.77 tok/s against 153.77 (adjusted) at 16
/// conversations on 8 seats, ahead in both halves (M5, q36, RW1, 11 Dec). Elsewhere it changes
/// nothing.
#[cfg(target_os = "macos")]
fn files_no_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_FILES_NO_CACHE").map_or(true, |v| v != "0"))
}

/// A new unnamed file in `dir`, or in the temp folder when None ([`crate::EngineOptions::kv_spill_dir`]),
/// outside the page cache with LARCH_FILES_NO_CACHE=1 on macOS (`files_no_cache`). A file the flag
/// cannot be set on is used as it is.
pub(crate) fn unnamed_file(dir: Option<&std::path::Path>) -> std::io::Result<std::fs::File> {
    let file = match dir {
        Some(dir) => tempfile::tempfile_in(dir),
        None => tempfile::tempfile(),
    }?;
    #[cfg(target_os = "macos")]
    if files_no_cache()
        && let Err(e) = larch_sys::no_page_cache(&file)
    {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("larch: the engine's files go through the page cache ({e})");
        }
    }
    Ok(file)
}

/// `bytes` in a new unnamed file in `dir` ([`unnamed_file`]); None where it cannot be written.
fn to_file(dir: Option<&std::path::Path>, bytes: &[u8]) -> Option<std::fs::File> {
    use std::io::Write;
    let mut file = unnamed_file(dir).ok()?;
    file.write_all(bytes).ok()?;
    Some(file)
}

/// What [`to_file`] wrote, into a buffer of the file's length (not grown as it reads).
fn from_file(file: &mut std::fs::File) -> std::io::Result<Vec<u8>> {
    use std::io::{Read, Seek};
    let len = file.metadata().map_or(0, |m| m.len() as usize);
    let mut bytes = Vec::with_capacity(len);
    file.rewind()?;
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// A parked sequence's KV out of the pool: its `blocks` blocks of every layer, as the engine's
/// `layer_download` lays them out, in `file` once the step that freed them copied them there (None
/// until then).
#[derive(Debug)]
pub(crate) struct KvSpill {
    /// This spill's own id ([`Scheduler::kv_out`]): its copy, file and write are this spill's
    /// alone, whatever replaces its sequence before the engine copies it.
    pub(crate) id: u64,
    pub(crate) blocks: usize,
    pub(crate) file: Option<std::fs::File>,
    /// The thread still writing `file` ([`Scheduler::kv_spilled_writing`]): its load back waits
    /// for it, and one that failed goes as an unreadable file does.
    pub(crate) writing: Option<Writing>,
}

/// Threads with a file on disk whose owner went while they still ran (a parked sequence's KV
/// spill, a parked state's or checkpoint's write or read ahead), each a check of whether it ended
/// and its file's bytes: the thread's own handle keeps the file on disk until it ends, so
/// [`Scheduler::disk_held`] counts them until then, and a released session's bytes are not given
/// out twice.
type Orphans = Arc<Mutex<Vec<(Box<dyn Fn() -> bool + Send>, usize)>>>;

/// A thread holding a file of `bytes` bytes on disk; dropped before it ends (its owner went), it
/// joins [`Scheduler::orphans`].
pub(crate) struct Job<T: Send + 'static> {
    handle: Option<std::thread::JoinHandle<std::io::Result<T>>>,
    bytes: usize,
    orphans: Orphans,
}

/// A thread writing a parked sequence's KV to its file ([`KvSpill::writing`]).
pub(crate) type Writing = Job<()>;

impl<T: Send + 'static> Job<T> {
    fn new(
        handle: std::thread::JoinHandle<std::io::Result<T>>,
        bytes: usize,
        orphans: &Orphans,
    ) -> Self {
        let orphans = orphans.clone();
        Self {
            handle: Some(handle),
            bytes,
            orphans,
        }
    }

    /// Waits for the thread to end: its result, an error where it panicked.
    fn join(mut self) -> std::io::Result<T> {
        let job = self.handle.take().expect("a thread not yet joined");
        job.join()
            .unwrap_or_else(|_| Err(std::io::Error::other("a file's thread panicked")))
    }
}

impl<T: Send + 'static> std::fmt::Debug for Job<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Job")
            .field("handle", &self.handle)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl<T: Send + 'static> Drop for Job<T> {
    fn drop(&mut self) {
        if let Some(job) = self.handle.take().filter(|j| !j.is_finished()) {
            let mut orphans = self.orphans.lock().unwrap_or_else(|e| e.into_inner());
            orphans.push((Box::new(move || job.is_finished()), self.bytes));
        }
    }
}

/// A spilled sequence's KV the engine loads back before the step ([`Scheduler::kv_in`]): `file`'s
/// blocks from `skip` of `total` into `blocks`; the first `skip` came from the prefix cache.
#[derive(Debug)]
pub(crate) struct KvLoad {
    pub(crate) session: u64,
    pub(crate) blocks: Vec<u32>,
    pub(crate) skip: usize,
    pub(crate) total: usize,
    pub(crate) file: std::fs::File,
}

/// Pools' worth of block-table references parked sequences may hold between them
/// ([`PARK_REFS_PER_BLOCK`]); `LARCH_PARK_UNIQUE=0` gives 1, the old bound, which counted a block
/// shared by many parked sequences once for each and so spilled or dropped them while their
/// physical KV fit (10 Dec 2026 audit; measuring only).
// ponytail: drop the switch once the 8/16-conversation A/B settles it.
fn park_refs_per_block() -> usize {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match *ON.get_or_init(|| std::env::var("LARCH_PARK_UNIQUE").map_or(true, |v| v != "0")) {
        true => PARK_REFS_PER_BLOCK,
        false => 1,
    }
}

/// The parked block-table references allowed per pool block. A reference costs a block id and its
/// 16 tokens of history on the host (68 bytes), so 8 per block of a 1,276-block pool is about
/// 0.7 MB, while each pool block holds 320 KB of KV on q36.
const PARK_REFS_PER_BLOCK: usize = 8;

/// `LARCH_PREFIX_DIAGNOSTICS=1`: log each parked sequence that goes whole, each state spill the
/// host budget weighs, and each request's span (`larch_request_span`).
fn diagnostics() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_PREFIX_DIAGNOSTICS").is_ok_and(|v| v == "1"))
}

impl Seq {
    /// Whether it holds a recurrent state: in its slot, in host memory or on disk.
    fn stateful(&self) -> bool {
        self.state.is_some() || self.host.is_some() || self.disk.is_some()
    }

    /// A carried pin's history: `tokens` with KV, no blocks yet.
    pub(crate) fn of_pin(tokens: Vec<u32>) -> Self {
        Self {
            n_kv: tokens.len(),
            tokens,
            ..Self::default()
        }
    }
}

/// A started request a same-model reload carries mid-answer ([`Scheduler::suspend`]).
pub(crate) struct Suspended {
    req: Req,
    /// It ran in the last step's plan, not waiting preempted.
    running: bool,
}

impl Suspended {
    /// Its homes in the old pool: its KV's blocks, its state's slot and its snapshot's.
    pub(crate) fn homes(&self) -> (&[u32], Option<u32>, Option<u32>) {
        (&self.req.seq.blocks, self.req.state_slot, self.req.snap)
    }

    /// The positions with KV.
    pub(crate) fn n_kv(&self) -> usize {
        self.req.seq.n_kv
    }

    pub(crate) fn id(&self) -> u64 {
        self.req.id
    }

    /// Whether a copy of its KV and states is all it needs ([`Req::suspendable`]).
    pub(crate) fn carries(&self) -> bool {
        self.req.suspendable()
    }
}

/// Who may share KV: the cache namespace and the adaptation version the KV was computed under.
/// Router deltas change every later layer's K/V, so KV of one version never serves another.
pub(crate) type Namespace = (u64, u64);

/// A pinned chain a reload carries ([`Scheduler::carry_pinned`]).
pub(crate) struct PinnedChain {
    pub(crate) id: u64,
    pub(crate) namespace: u64,
    /// The pin's tokens through its last carried block.
    pub(crate) tokens: Vec<u32>,
    /// Its blocks in the old pool.
    pub(crate) blocks: Vec<u32>,
    /// The recurrent state after `tokens`, on a hybrid.
    pub(crate) checkpoint: Option<Checkpoint>,
}

/// A session's turn record for S03 and S04: on its sequence, then in `Scheduler::gone` once the
/// parked sequence went.
#[derive(Default)]
struct Note {
    /// Turns the session has started.
    turn: u32,
    /// Why its parked KV shrank or went since its last turn ended; None while intact.
    miss: Option<ReuseMiss>,
    /// The last reclaim that took its blocks since then, 0 if none.
    reclaim: u64,
    /// Fed tokens past `Seq::tokens` that lost their KV, so a prompt still matches its history.
    tail: Vec<u32>,
}

/// What a session turn's first start matched (S03, S04); [`NO_REUSE`] outside a session.
#[derive(Clone, Copy, Debug)]
struct Reuse {
    turn: u32,
    lcp: usize,
    parked: usize,
    available: usize,
    prior: bool,
    miss: ReuseMiss,
    reclaim: u64,
}

const NO_REUSE: Reuse = Reuse {
    turn: 0,
    lcp: 0,
    parked: 0,
    available: 0,
    prior: false,
    miss: ReuseMiss::None,
    reclaim: 0,
};

/// The most host memory the spilled states of parked sequences hold ([`Scheduler::spill_bytes`]),
/// as the prefix checkpoints' budget: about 40 states of a 9B hybrid.
pub(crate) const SPILL_BYTES: usize = 2 << 30;

/// Tokens between the state checkpoints a hybrid's pin read keeps (one at a time), which a partial
/// export stops at: a quit at page 90 of 120 resumes from the last.
pub(crate) const PIN_MARK: usize = 8192;
/// The tokens [`Scheduler::longest`] keeps past a parked chat's own: the turn in which the agent sums
/// up a chat that fills its context asks in under 100 and answers in 512 at most.
const CHAT_ROOM: u32 = 1024;

/// The next multiple of `mark` past `from`, 0 when `mark` is 0 (marks off).
fn next_mark(mark: usize, from: usize) -> usize {
    from.checked_div(mark).map_or(0, |q| (q + 1) * mark)
}

/// What a waiting request's start would reuse ([`Scheduler::matched`]).
struct Match {
    /// From the shared cache's `chain`, else from its session's parked sequence.
    global: bool,
    /// The tokens it starts after.
    reuse: usize,
    /// What the parked sequence alone would give.
    session_reuse: usize,
    /// The cached blocks, up to the last checkpoint for a hybrid.
    chain: Vec<u32>,
    /// The tokens of the whole cached chain, checkpointed or not (S03's `available`).
    indexed: usize,
}

/// What [`Scheduler::start`] would commit for a queued request: the reuse it found and its chunk.
struct Fit {
    global: bool,
    reuse: usize,
    retained: Vec<u32>,
    len: usize,
    /// `Req::save_at` and `Req::save_by` from this start.
    save_at: usize,
    save_by: usize,
    /// `Req::cut_save` from this start.
    cut_save: bool,
    /// A hybrid's pin read: it cuts and saves at every this many tokens, else 0.
    marks: usize,
    /// The tokens of the prompt's cached chain, checkpointed or not (S03's `available`).
    indexed: usize,
}

impl Seq {
    fn pending(&self) -> usize {
        self.tokens.len() - self.n_kv
    }

    /// KV slot of position `p`.
    pub(crate) fn slot(&self, p: usize) -> i32 {
        (self.blocks[p / BLOCK_TOKENS] as usize * BLOCK_TOKENS + p % BLOCK_TOKENS) as i32
    }
}

/// LARCH_GUESS_OFF=1: a guessing load that checks no guesses, with the fit, attention splits and
/// kernels of one that does: the side without guesses of a greedy identity run.
fn guess_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("LARCH_GUESS_OFF").is_ok_and(|v| v == "1"))
}

/// LARCH_GUESS_FORCE=k: a measuring run, in which each decode row that may guess checks k guesses
/// (at most its room and tokens left, and what the drafters propose) whatever its hit rate and the
/// measured costs, so a run at fixed chats fills one column of the step-cost table
/// (`larch_verify_time` lines). Unset or 0: the costs pick.
/// LARCH_STEP_ROWS_CAP=<n>: a step's decode and checked rows together stay within `n`. With
/// the SSD expert store at its default share (205 of 256 slots a layer on m18), a step of up to
/// 25 rows runs on the slots, and one more row sends every store layer through the temporary
/// area with a wait for the device's routes (store.rs `store_fits`): an A/B switch for whether
/// 25 rows beat the wider check. Unset: no cap.
// ponytail: a switch until a Mac A/B at 4 and 8 chats says whether the store's limit should
// price checks by default (memory review rank 5, 13 Dec).
fn step_rows_cap() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("LARCH_STEP_ROWS_CAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX)
    })
}

fn forced_guesses() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("LARCH_GUESS_FORCE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// LARCH_GUESS_DRAFT_ALWAYS=1 (measuring only): each decoding sequence that may guess drafts at
/// least one guess a step, its backoff aside, and the guess pool's second buy, on the draft's own
/// chances, sizes its check, none where they do not pay ([`Scheduler::pool`]). It asks whether the
/// first buy, on a sequence's acceptance before any draft, leaves steps plain that the draft's
/// chances would check: at 1 chat on m18 (24 GB M5, 13 Dec, PH2) 16% of decode steps ran plain
/// with the MTP block and 34% with a drafter file, at about 28 ms for one token.
// ponytail: a switch until a Mac A/B at 1 chat weighs it; LARCH_GUESS_POOL=0's checks keep their
// own pick and only lose the backoff.
fn draft_always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_GUESS_DRAFT_ALWAYS").is_ok_and(|v| v == "1"))
}

/// One guess for each sequence `want` (the pool's first buy) left at none, in order, while the
/// buy's `rows` and checking `seqs` hold one more ([`draft_always`]).
fn at_least_one(want: &mut [usize], rows: usize, seqs: usize) {
    let mut rows = rows.saturating_sub(want.iter().sum());
    let mut seqs = seqs.saturating_sub(want.iter().filter(|&&k| k > 0).count());
    for k in want.iter_mut().filter(|k| **k == 0) {
        if rows == 0 || seqs == 0 {
            break;
        }
        (*k, rows, seqs) = (1, rows - 1, seqs - 1);
    }
}

/// LARCH_GUESS_TAPER=<n>: a check's most guesses falls from the load's (LARCH_DRAFTER_GUESSES)
/// to `n` as more chats decode ([`taper`]). Unset or 0: every step keeps the load's. At 16
/// conversations on the 24 GB M5 3 guesses beat 4 and 7 (SE2, GU1, 11 Dec) at 8 decoding chats,
/// while at 1 chat the 7-guess load ran 8.5% faster than the 3-guess one (PERF, 11 Dec): a cap
/// that follows the chats may keep both.
// ponytail: off until a Mac A/B at 1, 4 and 16 chats.
fn guess_taper() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("LARCH_GUESS_TAPER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// The chats decoding at which [`taper`] keeps the load's cap, and from which it gives `many`.
const TAPER_FEW: usize = 2;
const TAPER_MANY: usize = 6;

/// The most guesses a check tries while `decoding` chats decode: `full` (the load's) at
/// [`TAPER_FEW`] chats or fewer, `many` at [`TAPER_MANY`] or more, the straight line between them
/// rounded to the nearest; `full` where `many` is 0 or not below it.
pub(crate) fn taper(full: usize, many: usize, decoding: usize) -> usize {
    if many == 0 || many >= full || decoding <= TAPER_FEW {
        return full;
    }
    if decoding >= TAPER_MANY {
        return many;
    }
    let (span, past) = (TAPER_MANY - TAPER_FEW, decoding - TAPER_FEW);
    // full - (full - many) * past / span, rounded half up.
    full - ((full - many) * past * 2 + span) / (span * 2)
}

/// LARCH_CUT_ROOM_PARKED=1 ([`Scheduler::cut_room`]): off by default until a Mac A/B at 16
/// conversations shows it keeps every checkpoint (evaluated prompt tokens) and gains. Known: two
/// turns starting side by side on 3 slots can lose one history-end snapshot
/// (`a_cut_save_row_snapshot_takes_a_parked_slot`).
fn cut_room_parked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_CUT_ROOM_PARKED").is_ok_and(|v| v == "1"))
}

/// LARCH_GUESS_WHILE_WAITING=1 ([`Scheduler::guess_while_waiting`]): a queued request whose start
/// found no blocks keeps the running chats from checking again only once a request has left the
/// running set or the queue ([`Scheduler::stalled_head`]). Without it, one that waits for blocks
/// makes every step a plain decode step until it starts. At 16 conversations on 8 seats (24 GB M5,
/// q8_0 KV, 11 Dec) 22,335 decode rows went unguessed for a prompt: 304 check steps against 7,385
/// plain ones. On by default on a Mac ([`crate::MAC`]; LARCH_GUESS_WHILE_WAITING=0 turns it off):
/// alone a wash at 6 seats (DM1), it is in every faster setting measured at 7 and 8 seats since.
/// Elsewhere off until a run there measures it.
fn guess_while_waiting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_GUESS_WHILE_WAITING").map_or(crate::MAC, |v| v != "0"))
}

/// LARCH_GUESS_IN_PROMPT=1 ([`Scheduler::guess_in_prompt`]): while a prompt has rows to feed, the
/// running chats still check their guesses, in the prompt's step ([`StepPlan::prompts`]), on a
/// model that takes such steps ([`larch_model::Model::mixed_checks`]). Without it every step that
/// feeds a prompt decodes its chats plainly: at 16 conversations (M5, q36, 11 Dec, DM1's best
/// arm) 243 prompt steps of about 292 ms each checked no guess. On by default on a Mac
/// ([`crate::MAC`]; LARCH_GUESS_IN_PROMPT=0 turns it off): at 16 conversations on 8 seats (24 GB
/// M5, q36, 11 Dec) it ran 2.1% faster with 4 guesses a check (YR1) and 0.3% with 3 (FV1: 162.30
/// tok/s against 161.87), and a mixed step moved a prompt's rows 0.68 to 1.22 times as far as a
/// plain step shared with another prompt does (the model's `a_mixed_step_on_a_device` holds it to
/// 1.5 times). Elsewhere off until a run there measures it.
pub(crate) fn guess_in_prompt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_GUESS_IN_PROMPT").map_or(crate::MAC, |v| v != "0"))
}

/// The state slots a hybrid load holds past its seats for cut saves' row snapshots: one with
/// [`cut_room_parked`], else none. With a slot for each seat and every seat taken, a start takes
/// the one parked state's slot that just freed and [`Scheduler::cut_room`] finds none left (16
/// conversations on 4 seats, M5, 10 Dec: 3 row cuts tried in 129 turns, none ran). The load prices
/// it beside the seats' state (`row_terms`, the ledger's `scratch_slots`) and never seats a chat in
/// it (`Loaded::seat_slots`), so it costs the KV pool its bytes (64.4 MB on q36), or a seat where
/// memory is short; a live grow (`Engine::grow_seats`) counts it as held.
pub(crate) fn cut_scratch_slots() -> u32 {
    u32::from(cut_room_parked())
}

/// Whether a model that can ([`larch_model::Model::row_snapshots`]) takes a turn's history-end
/// snapshot inside its prompt's step ([`Scheduler::row_snapshots`]): on unless
/// LARCH_SNAPSHOT_IN_STEP=0, which cuts the chunk at the history end as before. At 16
/// conversations on the 24 GB M5 (S8, 10 Dec) 128 turns ran 257 prompt steps, the second of each
/// only the generation prompt's few rows, a step in which no other chat guesses.
pub(crate) fn snapshot_in_step() -> bool {
    !std::env::var("LARCH_SNAPSHOT_IN_STEP").is_ok_and(|v| v == "0")
}

/// The guess pool, on by default on a Mac ([`crate::MAC`]; LARCH_GUESS_POOL=0 turns it off, =1 on
/// elsewhere): a step plans every decode row's guesses as one pool ([`Scheduler::pool`]): which
/// sequences draft at all, a draft model's passes priced with the rows they make possible, then the
/// drafted guesses best chance first across sequences (Splash's VerifyBudget). Every multi-chat
/// drafter measurement since 9 Dec ran with it (24 GB M5, q36, 4/8/16 chats). Off, each row's
/// check is sized in seat order ([`Scheduler::guess`]), the draft's time inside the check steps'
/// measured cost, and draft trees may run.
pub(crate) fn guess_pool() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_GUESS_POOL").map_or(crate::MAC, |v| v != "0"))
}

/// A decode row's check as [`Scheduler::pool`] planned it.
#[derive(Debug)]
struct Pooled {
    /// Its guesses, or none for `why`.
    k: usize,
    why: Unguessed,
    /// None may be checked: counted as `why`, no guess tried.
    barred: bool,
    /// Its sequence's acceptance, its draft and the draft's confidences.
    a: f64,
    draft: Vec<u32>,
    conf: Vec<f32>,
}

impl Pooled {
    fn barred(why: Unguessed) -> Pooled {
        Pooled {
            k: 0,
            why,
            barred: true,
            a: 0.0,
            draft: Vec::new(),
            conf: Vec::new(),
        }
    }
}

/// LARCH_DRAFT_HYBRID=n: a sequence the load's drafter serves takes the suffix drafts first when
/// they guess at least n tokens (or all a check wants), a long confident match such as copied text
/// or JSON, and skips the draft model's forward; unset or 0, the load's drafter goes first.
fn hybrid() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LARCH_DRAFT_HYBRID")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// The guesses the suffix drafter must have to go before the load's drafter for a chat whose draft
/// context began late ([`Drafter::began_late`]): a match of three tokens (`suffix::PER_MATCH`). m18
/// wrote a file back at 113 tok/s after a change of size without its MTP block, and at 47 with the
/// block begun again and first (24 GB M5, 22 Dec 2026).
const COPIES: usize = 6;

/// LARCH_DRAFT_CONF=0: a drafter's checks (a DFlash drafter's or the MTP block's) are sized by the
/// sequence's acceptance alone, not by the draft's confidence in each guess.
fn by_confidence() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARCH_DRAFT_CONF").is_ok_and(|v| v == "0"))
}

/// LARCH_DRAFT_TREE=1: a sequence whose drafter grows draft trees (the load's DFlash2 drafter)
/// checks a tree of guesses (Splash's verify tree), not a chain: the check keeps the branch the
/// target's picks follow. A sampled sequence then draws every token by keyed noise
/// ([`crate::sample::keyed`]), so its picks are the same whatever was guessed. Not with the guess
/// pool (LARCH_GUESS_POOL=1), whose drafts are chains. A hybrid model checks trees only where its
/// checks fold (not under LARCH_CHECK_FOLD=0).
// ponytail: opt-in until a Mac bench of tree against chain checks; then the default.
fn tree_checks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_TREE").is_ok_and(|v| v == "1" || v == "chain"))
}

/// LARCH_GUESS_BOARD=1: the proposal board ([`crate::board`], council item 8). Where the load's
/// draft model serves a sequence, its host (suffix) draft runs each step too, priced by the board's
/// calibrated tables; the check takes the host draft alone, without the draft model's pass, where
/// its expected tokens reach what the draft model's recent checks kept, else the draft model's,
/// with the host draft hung onto its tree or in its place where it expects more. Every step's host
/// draft is labelled from what the step committed. Not with the guess pool (LARCH_GUESS_POOL=1).
// ponytail: opt-in until a Mac A/B of board against automatic guessing and lookup alone on the
// agent workload, with every tenth's calibration gap under 0.02.
fn guess_board() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_GUESS_BOARD").is_ok_and(|v| v == "1"))
}

/// LARCH_DRAFT_TREE=chain (a diagnostic): the tree's rows are checked through the tree ops as one
/// chain (each row's parent the row before), so tree checks can be told apart from branching.
fn tree_as_chain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_DRAFT_TREE").is_ok_and(|v| v == "chain"))
}

/// The most guesses a check's tree keeps: its deepest row's depth.
fn tree_depth(parents: &[i32]) -> usize {
    let mut depth = vec![0usize; parents.len() + 1];
    for (i, &p) in parents.iter().enumerate() {
        depth[i + 1] = depth[p as usize] + 1;
    }
    depth.into_iter().max().unwrap_or(0)
}

fn blocks_for(tokens: usize) -> usize {
    tokens.div_ceil(BLOCK_TOKENS)
}

/// Keeps the first `n` tokens' KV: frees the blocks past them (9.3 step 2, reclaim).
fn truncate(blocks: &mut Blocks, s: &mut Seq, n: usize) {
    let n = private_reuse(blocks, s, n);
    for b in s.blocks.drain(blocks_for(n)..) {
        blocks.release(b);
    }
    s.n_kv = s.n_kv.min(n);
    if s.cut.as_ref().is_some_and(|c| c.0 > s.n_kv) {
        s.cut = None;
    }
    if !s.n_kv.is_multiple_of(BLOCK_TOKENS) {
        let block = s.blocks[s.n_kv / BLOCK_TOKENS];
        assert_eq!(
            blocks.refs[block as usize], 1,
            "truncated tail must be private"
        );
        blocks.set_computed(block, s.n_kv % BLOCK_TOKENS);
    }
}

/// A shared full block may be read, but a truncation into it must recompute a private tail; so
/// must one into a page on the SSD, which no step writes.
fn private_reuse(blocks: &Blocks, s: &Seq, n: usize) -> usize {
    if !n.is_multiple_of(BLOCK_TOKENS)
        && s.blocks
            .get(n / BLOCK_TOKENS)
            .is_some_and(|&b| blocks.refs[b as usize] > 1 || blocks.is_ghost(b))
    {
        n / BLOCK_TOKENS * BLOCK_TOKENS
    } else {
        n
    }
}

/// Tokens from position `from` to the first of `stops` past it; all when none is.
fn to_stop(stops: impl IntoIterator<Item = usize>, from: usize) -> usize {
    (stops.into_iter().filter(|&at| at > from))
        .map(|at| at - from)
        .min()
        .unwrap_or(usize::MAX)
}

fn free(blocks: &mut Blocks, s: &mut Seq) {
    truncate(blocks, s, 0);
}

/// One admitted request.
pub(crate) struct Req {
    pub(crate) id: u64,
    session: u64,
    keep_kv: bool,
    prefix_cache: bool,
    /// [`crate::Request::shares_prefix`].
    shares_prefix: bool,
    namespace: u64,
    /// The adaptation version it first started under, which it keeps to its end (preemptions
    /// included); None until then.
    pub(crate) version: Option<u64>,
    pub(crate) seq: Seq,
    /// `Request::images`: the prompt rows fed an image's embedding rows, in prompt order.
    pub(crate) images: Vec<crate::ImageSpan>,
    /// Its recurrent state slot while it runs, on a model with recurrent layers.
    pub(crate) state_slot: Option<u32>,
    /// `Request::history_end`, 0 when it parks the state at its turn's end.
    history_end: usize,
    /// The slot holding its state at `history_end` (its snapshot), once a step started there.
    snap: Option<u32>,
    /// The block boundary where a hybrid's steps end to save its state as a checkpoint, 0 for
    /// none: where the chain it found outran the checkpoints it found, which a later prompt sharing
    /// that prefix then loads.
    save_at: usize,
    /// The last block boundary a prompt's own repeat can look up to (`PrefixCache::lookup` stops
    /// before its last token), and not past its `save_end`, 0 for none. A request that parks nothing (a stateless repeat's
    /// only reuse) cuts a chunk there to save; one that parks its state, which its next turn
    /// reuses, saves only where a chunk already ends on a block boundary within its last chunk
    /// before it, so its steps are the ones it runs without checkpoints.
    // ponytail: a kept session's one-chunk prompt keeps no prompt-end checkpoint (a pinned
    // document's read does: `fit`); cut for it too if the agent bench shows other sessions
    // prefilling its history again.
    save_by: usize,
    /// A request that parks nothing: its prompt's chat history end (`Request::history_end`), 0 for
    /// none. Its `save_by` stands by it, not by the generation prompt after it: the conversation's
    /// next prompt repeats the history and puts the answer where the generation prompt was, so a
    /// checkpoint past the history end is one it can never load.
    save_end: usize,
    /// A kept hybrid turn that started short of a free state slot for its snapshot at
    /// `history_end`: it takes no snapshot (which would take another session's parked state and
    /// KV) and cuts a chunk at `save_by` instead, the last block boundary before its history end,
    /// keeping the state there as a checkpoint in host memory, as Splash keeps a turn's state at
    /// the last whole page before its generation prompt. Its next turn loads it and reads at most
    /// a block's tokens of history again; the turn itself runs one chunk cut, as with a snapshot.
    // ponytail: decided at the turn's start from the free slots then; decide at the snapshot if a
    // bench shows turns that started short of slots finding one free by their history end.
    cut_save: bool,
    /// `Request::progress`: report each prefill chunk.
    progress: bool,
    /// A background request whose prompt is a pin's: a pinned document's read, which the pacing
    /// holds back for a chat ([`Scheduler::pace_decode`]).
    reads_pin: bool,
    /// A hybrid's pin read: the tokens between its checkpoints ([`PIN_MARK`]), else 0.
    pin_mark: usize,
    /// The block of its last mark, whose checkpoint the next one replaces.
    mark: Option<u32>,
    prompt_len: usize,
    max_tokens: u32,
    /// `max_tokens` as the caller asked it, which a window that grows back gives again
    /// ([`Scheduler::hold_to_window`]).
    asked_tokens: u32,
    generated: u32,
    pub(crate) stop_tokens: Vec<u32>,
    pub(crate) ignore_eos: bool,
    pub(crate) logprobs: u8,
    pub(crate) score_ids: Vec<u32>,
    /// `Request.activations`: non-empty makes this a prefill-only request.
    pub(crate) activations: Vec<u16>,
    /// `Request.activation_rows`.
    pub(crate) tap_rows: Vec<u32>,
    /// The model refused this request's taps: it ends with `invalid::NO_TAPS`.
    pub(crate) untapped: bool,
    /// Its rows, set at the step boundary after its last chunk ran; its Done carries them.
    pub(crate) rows: Vec<Vec<f32>>,
    pub(crate) sampling: SamplingParams,
    pub(crate) class: Class,
    pub(crate) rng: ChaCha8Rng,
    /// The key of its keyed sampling noise ([`crate::sample::keyed`]), which a sampled
    /// [`Self::keyed`] request draws by: its seed's (else its id's), on a stream apart from `rng`'s
    /// draws.
    pub(crate) noise_key: u64,
    /// Draws its sampled tokens by keyed noise, not `rng`: set when it is queued, for a request
    /// with a seed (`rng`'s draws depend on what was guessed, which step times and other requests
    /// decide, so the seed would not repeat its text) and for every one while checks may be trees
    /// ([`Scheduler::trees`]), and kept, so a later fallback to chain checks changes how its guesses
    /// are checked but never how it samples. Trees check only such requests.
    pub(crate) keyed: bool,
    pub(crate) grammar: Option<Live>,
    cancel: Arc<AtomicBool>,
    pub(crate) completion: Arc<Mutex<Completion>>,
    /// Prompt tokens reused from the parked sequence, set when it first runs, and again on the
    /// start after a restore that could not be read ([`Scheduler::kv_load_failed`]).
    cached: usize,
    /// Its next start credits its reuse again: its first start's restore could not be read.
    recredit: bool,
    /// Teacher forcing: fed in place of the sampled tokens, in order.
    pub(crate) forced: Vec<u32>,
    /// Teacher forcing: every computed position's top-64 goes here.
    pub(crate) observe: bool,
    /// Each observed position also carries the next fed token's exact logprob (`token_loss`).
    pub(crate) score_next: bool,
    /// Positions below it were reported (a preempted request recomputes them unreported).
    pub(crate) next_obs: usize,
    /// Guessed tokens at the end of `seq.tokens` that this step checks; 0 between steps.
    pub(crate) guesses: usize,
    /// The draft's chance of each of its `guesses`; empty when its drafter gives none.
    conf: Vec<f32>,
    /// A draft tree's check: each guess's parent row (0 = the last token's row, guess i is row
    /// i + 1); empty for a chain.
    pub(crate) tree: Vec<i32>,
    /// The odds of each of a tree's guesses its drafter estimated; else empty.
    tree_odds: Vec<RowOdds>,
    /// The tree check's kept rows, row 0 first, as the step's sampling walked them.
    pub(crate) path: Vec<u32>,
    /// This step's host draft on the proposal board ([`Scheduler::board`]), labelled by what the
    /// step commits; no source between steps.
    host: Proposal,
    /// This step's check is the host draft alone: its rounds are the board's, not the draft
    /// model's acceptance ([`Req::hits`]).
    host_check: bool,
    hits: Hits,
    /// The A/B arm at its first token (9.9).
    arm: Option<u8>,
    preemptions: u16,
    /// Its KV positions below this were computed once before a preemption discarded them (S05).
    redo: usize,
    reuse: Reuse,
    /// Nanoseconds on the engine clock.
    t_submit: u64,
    t_admit: u64,
    t_first: u64,
    t_last: u64,
    max_gap: u64,
}

impl Req {
    /// Tokens from position `from` to its snapshot or its next checkpoint, which a chunk does not
    /// cross; all when none is ahead.
    /// Where `in_step` ([`Scheduler::row_snapshots`]), the history end, and a kept turn's own cut
    /// save ([`Req::cut_save`]) where `cut_in_step` (a state slot is free to hold it), take a row
    /// snapshot inside the chunk instead of ending it.
    fn to_snapshot(&self, from: usize, in_step: bool, cut_in_step: bool) -> usize {
        // A kept turn's own cut save is a row of the chunk too, where a slot is free for it.
        let cut_by = if in_step && cut_in_step && self.parks_as() != 0 {
            0
        } else {
            self.cut_by()
        };
        to_stop(
            [
                self.save_at,
                cut_by,
                if in_step { 0 } else { self.history_end },
                next_mark(self.pin_mark, from),
            ],
            from,
        )
    }

    /// `save_by` where a chunk is cut for it: a request that parks nothing, or one short of a
    /// snapshot slot (`cut_save`); else 0.
    fn cut_by(&self) -> usize {
        if self.parks_as() == 0 || self.cut_save {
            self.save_by
        } else {
            0
        }
    }

    /// The prompt tokens whose KV it may publish: all, except on a hybrid that snapshots inside a
    /// block, that block and on: its park cuts back into it, which a shared block refuses (its KV
    /// would end before its state).
    fn publishable(&self) -> usize {
        match self.history_end % BLOCK_TOKENS {
            0 => self.prompt_len,
            _ => self.history_end / BLOCK_TOKENS * BLOCK_TOKENS,
        }
    }

    /// The session its sequence parks under at its end, 0 if none.
    pub(crate) fn parks_as(&self) -> u64 {
        if self.keep_kv { self.session } else { 0 }
    }

    /// Whether a reload can carry it mid-answer with copies of its KV and states: it observes no
    /// positions, taps no rows, reads no pin and waits on no image row past its KV (the reload
    /// drops the prepared images).
    fn suspendable(&self) -> bool {
        !self.observe
            && self.activations.is_empty()
            && !self.reads_pin
            && self.pin_mark == 0
            && (self.images.iter()).all(|i| (i.at + i.rows) as usize <= self.seq.n_kv)
    }

    /// Whether it may guess: it samples its own tokens (no scores, teacher forcing or taps, and no
    /// grammar but a triggered one, which guesses in its free text only: [`Scheduler::barred`]),
    /// more than one.
    pub(crate) fn may_draft(&self) -> bool {
        self.grammar.as_ref().is_none_or(Live::triggered)
            && self.score_ids.is_empty()
            && self.forced.is_empty()
            && !self.observe
            && self.activations.is_empty()
            && self.max_tokens > 1
    }

    /// Drops this step's guesses from its tokens.
    fn unguess(&mut self) {
        let n = self.seq.tokens.len() - self.guesses;
        self.seq.tokens.truncate(n);
        self.guesses = 0;
        self.tree.clear();
        self.tree_odds.clear();
    }

    /// Tokens from position `from` through the end of the first image tile at or after it: while
    /// other requests run, a chunk stops there, so one step encodes at most one of this request's
    /// tiles and the other rows of the step wait for one tile (about 175 ms on a 3050), never a
    /// whole image. All when no image row is ahead.
    fn to_tile_end(&self, from: usize) -> usize {
        for sp in &self.images {
            let (at, end) = (sp.at as usize, (sp.at + sp.rows) as usize);
            if end <= from {
                continue;
            }
            let tile = sp.tile_rows.max(1) as usize;
            let first = from.max(at);
            let tile_end = (at + ((first - at) / tile + 1) * tile).min(end);
            return tile_end - from;
        }
        usize::MAX
    }

    /// Tokens from position `from` to the first image row at or after it (0 inside an image); all
    /// when no image row is ahead.
    fn to_image(&self, from: usize) -> usize {
        (self.images.iter())
            .find(|sp| (sp.at + sp.rows) as usize > from)
            .map_or(usize::MAX, |sp| (sp.at as usize).saturating_sub(from))
    }

    /// `len`, or less, so a chunk from `from` does not end inside an image tile it reaches: it ends
    /// where that tile starts. A tile the chunk starts inside, or one longer than the chunk, splits.
    fn tile_aligned(&self, from: usize, len: usize) -> usize {
        let end = from.saturating_add(len);
        for sp in &self.images {
            let (at, stop) = (sp.at as usize, (sp.at + sp.rows) as usize);
            if end <= at {
                break;
            }
            if end >= stop {
                continue;
            }
            let tile = sp.tile_rows.max(1) as usize;
            let start = at + (end - at) / tile * tile;
            return if start > from { start - from } else { len };
        }
        len
    }

    /// Whether positions `from..from + len` hold an image row.
    fn reads_image(&self, from: usize, len: usize) -> bool {
        (self.images.iter())
            .any(|sp| (sp.at as usize) < from + len && from < (sp.at + sp.rows) as usize)
    }

    /// The ids this request's sampled row gathers exact logits for: its score ids, or a narrow
    /// grammar state's allowed tokens.
    pub(crate) fn gathered(&self) -> &[u32] {
        self.grammar
            .as_ref()
            .map_or(&self.score_ids, |g| g.gather())
    }

    pub(crate) fn new(
        id: u64,
        r: Request,
        events: Sender<EngineEvent>,
        cancel: Arc<AtomicBool>,
        t_submit: u64,
    ) -> Req {
        let span = RequestSpan {
            req_id: id,
            t_submit_ns: t_submit,
            prompt_tokens: r.prompt.len() as u32,
            session_id: r.session,
            ..bytemuck::Zeroable::zeroed()
        };
        let grammar = r.grammar.map(|g| Live::new(g, &r.stop_tokens));
        Req {
            id,
            session: r.session,
            keep_kv: r.keep_kv,
            prefix_cache: r.prefix_cache,
            shares_prefix: r.shares_prefix,
            namespace: r.cache_namespace,
            version: None,
            prompt_len: r.prompt.len(),
            seq: Seq {
                tokens: r.prompt,
                ..Default::default()
            },
            images: r.images,
            state_slot: None,
            history_end: r.history_end as usize,
            snap: None,
            save_at: 0,
            save_by: 0,
            save_end: 0,
            cut_save: false,
            progress: r.progress,
            reads_pin: false,
            pin_mark: 0,
            mark: None,
            max_tokens: r.max_tokens,
            asked_tokens: r.max_tokens,
            generated: 0,
            stop_tokens: r.stop_tokens,
            ignore_eos: r.ignore_eos,
            logprobs: r.logprobs,
            score_ids: r.score_ids,
            activations: r.activations,
            tap_rows: r.activation_rows,
            untapped: false,
            rows: Vec::new(),
            sampling: r.sampling,
            class: r.class,
            rng: ChaCha8Rng::seed_from_u64(r.sampling.seed.unwrap_or(id)),
            noise_key: {
                let mut k = ChaCha8Rng::seed_from_u64(r.sampling.seed.unwrap_or(id));
                k.set_stream(1);
                k.next_u64()
            },
            keyed: false,
            grammar,
            cancel,
            completion: Arc::new(Mutex::new(Completion::new(events, span))),
            cached: 0,
            forced: Vec::new(),
            observe: false,
            score_next: false,
            next_obs: 0,
            guesses: 0,
            conf: Vec::new(),
            tree: Vec::new(),
            tree_odds: Vec::new(),
            path: Vec::new(),
            host: Proposal::default(),
            host_check: false,
            hits: Hits::default(),
            arm: None,
            preemptions: 0,
            redo: 0,
            recredit: false,
            reuse: NO_REUSE,
            t_submit,
            t_admit: 0,
            t_first: 0,
            t_last: 0,
            max_gap: 0,
        }
    }
    fn span(&self, end: Result<Finish, EngineError>, now: u64) -> RequestSpan {
        RequestSpan {
            req_id: self.id,
            t_submit_ns: self.t_submit,
            t_admit_ns: self.t_admit,
            t_first_ns: self.t_first,
            t_done_ns: now,
            prompt_tokens: self.prompt_len as u32,
            gen_tokens: self.generated,
            cached_tokens: self.cached as u32,
            session_id: self.session,
            preemptions: self.preemptions,
            outcome: match end {
                Ok(_) => Outcome::Ok,
                Err(EngineError::Cancelled) => Outcome::Cancelled,
                Err(EngineError::DeviceLost) => Outcome::DeviceLost,
                Err(_) => Outcome::Error,
            }
            .raw(),
            finish: end.map_or(Finish::None, |f| f).raw(),
            error: end.err().map_or(0, |e| e.code()),
            class: match self.class {
                Class::Foreground => RequestClass::Foreground,
                Class::Background => RequestClass::Background,
            }
            .raw(),
            turn_id: self.reuse.turn,
            reuse_miss: self.reuse.miss.raw(),
            max_gap_ns: self.max_gap,
            lcp_tokens: self.reuse.lcp as u32,
            parked_kv_at_match: self.reuse.parked as u32,
            reuse_available_tokens: self.reuse.available as u32,
            prior_kv_applies: u8::from(self.reuse.prior),
            reclaim_id: self.reuse.reclaim,
            ..bytemuck::Zeroable::zeroed()
        }
    }

    fn snapshot(&self, arm: u8, running: bool) {
        self.completion
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot(
                self.span(Ok(Finish::None), 0),
                self.arm.unwrap_or(arm),
                running,
            );
    }

    /// The most likely candidates each token reports: none for a score request, whose `top` holds
    /// its scores instead.
    pub(crate) fn top_n(&self) -> u8 {
        if self.score_ids.is_empty() {
            self.logprobs
        } else {
            0
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Policy {
    DecodeFirst,
    Balanced,
    PrefillFirst,
}

/// The live limits, from `EffectiveConfig`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    pub(crate) max_batch_seqs: usize,
    pub(crate) prefill_chunk_tokens: usize,
    pub(crate) policy: Policy,
    pub(crate) kv_preempt_watermark: f64,
    /// Logits rows a step may have: the observation buffers, or what they can still grow to.
    pub(crate) logit_rows: usize,
}

/// Why the queue did not move on a step ([`StepPlan::denied`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Denied {
    /// The first waiting request's start would pass the KV watermark or find too few free and
    /// reclaimable blocks, or a running prompt's next chunk found too few.
    Kv,
    /// Every seat is taken: `max_batch_seqs`, or a hybrid's state slots below it.
    Seats,
    /// Anything else: the prefill budget, a busy tap seat, an image waiting for its tile, a hold.
    Other,
}

/// What one step runs. Rows are the decode sequences (one token each) then the prefill chunks.
#[derive(Debug, Default)]
pub(crate) struct StepPlan {
    pub(crate) decode: Vec<u64>,
    /// (request, first position, tokens).
    pub(crate) prefill: Vec<(u64, usize, usize)>,
    pub(crate) n_preempted: u32,
    /// Of `n_preempted`, those preempted for blocks, not by a cut of `max_batch_seqs`.
    pub(crate) preempted_for_blocks: u32,
    /// Why requests that never started still wait after this plan, None when none waits. The
    /// starts stop at the first that waits, so its reason stands for the queue.
    pub(crate) denied: Option<Denied>,
    pub(crate) n_reclaimed: u32,
    /// `EngineSample.cap_blocked_ready`.
    pub(crate) cap_blocked: u32,
    /// (from, to) state slots the engine copies before the step: rows that start at their
    /// snapshot, into the slot the sequence parks with.
    pub(crate) copies: Vec<(u32, u32)>,
    /// (request, live state slot, row of its chunk, slot) row snapshots the model takes inside the
    /// step ([`larch_model::Model::snapshot_row`]): a chunk that runs through its history end
    /// leaves the state there in the slot the sequence parks with ([`Scheduler::row_snapshots`]).
    pub(crate) row_snaps: Vec<(u64, u32, u32, u32)>,
    /// (request, slot, tokens) of `row_snaps` that are a kept turn's own cut save
    /// ([`Req::cut_save`]): after the step the slot's state goes to [`Scheduler::cut_saves`].
    pub(crate) row_cuts: Vec<(u64, u32, usize)>,
    /// Guessed rows the step checks, beyond one row a checked sequence; prefill chunks get the
    /// rest of the token budget and the logits rows.
    pub(crate) guessed: usize,
    /// With guesses ([`Self::guessed`]), the prompt chunks the step feeds after its checks, the last
    /// entries of `prefill` ([`Scheduler::guess_in_prompt`]); 0 for any other step.
    pub(crate) prompts: usize,
    /// (slot, checkpoint) the engine loads before the step, before the copies: rows that start
    /// where a checkpoint holds their state, or a parked state in host memory.
    pub(crate) loads: Vec<(u32, Checkpoint)>,
    /// (slot, session) whose state the engine copies to host memory before anything else in the
    /// step ([`Scheduler::spilled`]): a parked sequence's slot a start or a snapshot took.
    pub(crate) spills: Vec<(u32, u64)>,
    /// The most `guessed` may reach.
    pub(crate) guess_room: usize,
    /// Why [`Self::guess_room`] is 0, when it is.
    unroomed: Unguessed,
    /// While guesses may be checked: the sequences decoding, the expected tokens the guesses
    /// planned so far emit beyond one a sequence, and whether the step explores ([`Costs::pick`]).
    decoding: usize,
    gain: f64,
    explore: bool,
    /// The sequence whose turn it is to retry a guess if the pick leaves it plain.
    probe: Option<u64>,
    /// Time the drafter took, which runs before the step and outside its GPU time.
    pub(crate) draft_ns: u64,
    /// The load's draft model's passes ([`Scheduler::propose`]): one for each sequence it drafted
    /// for, or for a chained drafter one for each guess it was asked ([`Drafter::pass_per_guess`]).
    pub(crate) drafts: usize,
}

impl StepPlan {
    /// Decode sequences, prompt sequences and prompt tokens, as samples count them: a check's
    /// sequence decodes and feeds no prompt.
    pub(crate) fn counts(&self) -> (u32, u32, u32) {
        let (nd, np) = (self.decode.len() as u32, self.prefill.len() as u32);
        if self.guessed > 0 {
            let fed = &self.prefill[self.prefill.len() - self.prompts..];
            let tokens = fed.iter().map(|p| p.2 as u32).sum();
            return (nd + np - fed.len() as u32, fed.len() as u32, tokens);
        }
        (nd, np, self.prefill.iter().map(|p| p.2 as u32).sum())
    }

    /// The step's check chunks: with guesses, `prefill` before its prompt chunks; else none.
    pub(crate) fn checks(&self) -> &[(u64, usize, usize)] {
        match self.guessed > 0 {
            true => &self.prefill[..self.prefill.len() - self.prompts],
            false => &[],
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.decode.is_empty() && self.prefill.is_empty()
    }

    fn has(&self, id: u64) -> bool {
        self.decode.contains(&id) || self.prefill.iter().any(|p| p.0 == id)
    }

    /// Takes request `id`'s row back out of the step; the budget it used stays spent. A check
    /// takes its `guesses` out of [`Self::guessed`], and a prompt chunk fed after the checks takes
    /// its place out of [`Self::prompts`], so each row left keeps its kind: the engine's batch reads
    /// the checks, then the last `prompts` entries of `prefill` as prompt chunks.
    fn unplan(&mut self, id: u64, guesses: usize) {
        self.decode.retain(|&d| d != id);
        if let Some(at) = self.prefill.iter().position(|p| p.0 == id) {
            if guesses > 0 {
                self.guessed = self.guessed.saturating_sub(guesses);
                if self.guessed == 0 {
                    // No check is left beside the prompt chunks: a plain prompt step.
                    self.prompts = 0;
                }
            } else if at >= self.prefill.len() - self.prompts {
                self.prompts -= 1;
            }
            self.prefill.remove(at);
        }
        self.row_snaps.retain(|r| r.0 != id);
        self.row_cuts.retain(|r| r.0 != id);
    }
}

/// The `EngineSample.tot_*` counters, each counted when it happens.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Totals {
    pub(crate) preemptions: u64,
    /// Requests that ended with Done.
    pub(crate) finished: u64,
    /// Prompt tokens of requests that started running.
    pub(crate) prompt_tokens: u64,
    /// Tokens sampled.
    pub(crate) gen_tokens: u64,
    /// Submit to first run, summed over `queued`.
    pub(crate) queue_ns: u64,
    /// Requests that started running.
    pub(crate) queued: u64,
    /// KV positions computed again after a preemption.
    pub(crate) recomputed_tokens: u64,
    /// Check steps' rounds (one a checked sequence), the guesses they tried and those kept.
    pub(crate) guess_rounds: u64,
    pub(crate) guesses_tried: u64,
    pub(crate) guesses_kept: u64,
    /// Check rounds of a draft tree, and those whose kept rows left its likeliest path.
    pub(crate) tree_rounds: u64,
    pub(crate) off_path: u64,
    /// Check rounds of a host draft alone, without the draft model's pass ([`guess_board`]).
    pub(crate) host_rounds: u64,
    /// The guesses picked for each sequence that could check, by count (0: it decoded plainly).
    pub(crate) guess_k: [u64; MAX_GUESSES as usize + 1],
    /// Decode rows that checked no guess, by why ([`Unguessed`] as the index).
    pub(crate) unguessed: [u64; Unguessed::ALL.len()],
    /// LARCH_VERIFY_TIME: drafted chains the price rule then checked none of, and of those whose
    /// next tokens came in ([`Scheduler::price_audit`]), how many by the count of the chain's
    /// first tokens the sequence then made (0 to [`MAX_GUESSES`]): what a check of the whole
    /// chain would have kept.
    pub(crate) price_drafted: u64,
    pub(crate) price_kept: [u64; MAX_GUESSES as usize + 1],
}

/// Why a decode row checked no guess, the first reason that held ([`Scheduler::guess`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Unguessed {
    /// The step reads a prompt, or one waits to start or has rows left ([`Scheduler::guess_room`]).
    Prompt,
    /// The load checks no guesses: no guesses set, LARCH_GUESS_OFF=1, a refused check, or a
    /// teacher-forced run observing.
    #[default]
    Off,
    /// The step's guessed rows, checking sequences or check spares are used up.
    Room,
    /// One token left to make, or the row is a prompt's last token or a recomputed one.
    Edge,
    /// A grammar picks its tokens.
    Grammar,
    /// Scores, teacher forcing, taps or one token asked: its rows are its own.
    Own,
    /// Its hit rate keeps it off for now.
    Backoff,
    /// The measured step costs bought no guess.
    Price,
    /// The drafters proposed none (no draft seat, no match).
    Drafted,
    /// The guesses' blocks would leave too few free.
    Blocks,
}

impl Unguessed {
    pub(crate) const ALL: [Unguessed; 10] = [
        Unguessed::Prompt,
        Unguessed::Off,
        Unguessed::Room,
        Unguessed::Edge,
        Unguessed::Grammar,
        Unguessed::Own,
        Unguessed::Backoff,
        Unguessed::Price,
        Unguessed::Drafted,
        Unguessed::Blocks,
    ];

    /// Its name in the `larch_guesses` line.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Unguessed::Prompt => "prompt",
            Unguessed::Off => "off",
            Unguessed::Room => "room",
            Unguessed::Edge => "edge",
            Unguessed::Grammar => "grammar",
            Unguessed::Own => "own",
            Unguessed::Backoff => "backoff",
            Unguessed::Price => "price",
            Unguessed::Drafted => "drafted",
            Unguessed::Blocks => "blocks",
        }
    }
}

/// How a model's history pages leave the pool for its page file ([`Scheduler::enable_pages`]).
/// One sequence at a time holds pages on the SSD (ghosts): the running one that holds them, else,
/// when a row is short of blocks, the running sequence with the most pages that may go. Its oldest
/// pages go first, never its first ones or its newest. While any ghost lives, the model's page
/// store keeps pool blocks of its own (cache cells for the pages it reads back, and the ghosts'
/// pooled keys), which only grow meanwhile and go back to the pool once no ghost lives.
pub(crate) struct Paging {
    spec: PageSpec,
    /// (pool block, ghost) this plan moved to the SSD, for the engine to copy before anything in
    /// the step writes a block.
    pub(crate) outs: Vec<(u32, u32)>,
    /// The store's pool blocks: its cache cells', and its ghosts' pooled keys'.
    pub(crate) cache: Vec<u32>,
    pub(crate) plane: Vec<u32>,
    /// Ghost pages from the first to this one may hold pooled keys: what `plane` covers.
    span: u32,
    /// The store's blocks went back since the engine last told the model: the model drops its
    /// store before it takes `cache` and `plane`.
    pub(crate) restart: bool,
    /// The engine owes the model a [`larch_model::Model::sync_pages`].
    pub(crate) dirty: bool,
}

pub(crate) struct Scheduler {
    pub(crate) blocks: Blocks,
    /// Pages on the SSD; None keeps every page in the pool.
    pub(crate) pages: Option<Paging>,
    /// A running prompt whose next chunk found no block with nothing else in the plan to give way
    /// ([`Self::chunks`]), for [`Self::schedule_with`] to end where pages on the SSD cannot help.
    stalled: Option<u64>,
    pub(crate) prefix: PrefixCache,
    /// (slot, block): states the last step ended on at a checkpoint of a block that holds none,
    /// for the engine to save ([`PrefixCache::reserve`], [`PrefixCache::keep`]) before the next.
    pub(crate) saves: Vec<(u32, u32)>,
    /// (slot, request, tokens): states a [`Req::cut_save`] turn's step ended on at its own
    /// checkpoint, for the engine to copy to host memory ([`Self::keep_cut`]) before the next.
    pub(crate) cut_saves: Vec<(u32, u64, usize)>,
    /// (request, session): the requests that ended and parked in the last [`Self::complete`], so
    /// a cut save of theirs ([`Self::cut_saves`]) goes with the turn it parked ([`Self::keep_cut`]).
    parked_now: Vec<(u64, u64)>,
    /// State slots a step's row snapshots of cut saves held ([`StepPlan::row_cuts`]), free again
    /// once [`Self::cut_saves`] are copied out ([`Self::release_scratch`]).
    scratch_slots: Vec<u32>,
    /// This plan's chunks that run through their turn's own cut save ([`Self::claim_cut`]): each
    /// holds a state slot for its row snapshot ([`Self::snapshots`]), which later starts in the
    /// plan leave it ([`Self::cut_room`]).
    cut_claims: usize,
    /// [`Self::cut_room`] counts parked states' slots and this plan's claims
    /// (LARCH_CUT_ROOM_PARKED=1, [`cut_room_parked`]); else only free slots, as before.
    pub(crate) cut_room_parked: bool,
    /// [`Self::prompts`] leaves out a queued request whose start found no blocks until a request
    /// leaves ([`Self::stalled_head`]) (LARCH_GUESS_WHILE_WAITING=1, [`guess_while_waiting`]);
    /// else it counts every queued request on a free seat, as before.
    pub(crate) guess_while_waiting: bool,
    /// The running chats check beside a prompt's chunk ([`guess_in_prompt`] and a model that takes
    /// such steps): the engine sets it before each schedule. Else a prompt keeps every step plain.
    pub(crate) guess_in_prompt: bool,
    /// The queued request whose start last found no blocks ([`Self::starts`]: its KV could not
    /// come back into the pool, or its first chunk did not fit), and [`Self::left`] then.
    start_stall: Option<(u64, u64)>,
    /// Requests that left the running set or the queue (finished, parked, preempted, cancelled):
    /// what frees the blocks a stalled start waits for.
    left: u64,
    /// (new mark block, the mark block before it): the old checkpoint goes once the new one is
    /// saved, so a partial export never finds neither.
    pub(crate) retire: Vec<(u32, u32)>,
    /// Tokens between a pin read's checkpoints ([`PIN_MARK`]; tests set fewer).
    pub(crate) pin_mark: usize,
    /// Pins that went cold to make room, for the engine to log and publish ([`Self::take_cold`]).
    gave_way: Vec<u64>,
    generation: u64,
    cache_lookups: u64,
    cache_hits: u64,
    reused_prompt_tokens: u64,
    computed_prompt_tokens: u64,
    reqs: HashMap<u64, Req>,
    waiting: VecDeque<u64>,
    /// Oldest first; preemption takes from the back.
    running: Vec<u64>,
    parked: HashMap<u64, Seq>,
    released: HashSet<u64>,
    released_order: VecDeque<u64>,
    /// Sessions whose parked sequence went, for their next turn: at most `RELEASED_RING` of them,
    /// oldest dropped first, holding at most one pool's worth of tail tokens.
    gone: HashMap<u64, Note>,
    gone_order: VecDeque<u64>,
    gone_tokens: usize,
    /// Reclaims for the engine to write to the ring, each with its id (from 1).
    pub(crate) reclaims: Vec<ReclaimEvent>,
    last_reclaim: u64,
    pub(crate) tot: Totals,
    /// Spans of the requests that ended, each with its A/B arm, for the engine to write to the ring.
    pub(crate) ended: Vec<(RequestSpan, u8)>,
    /// The A/B arm in force; the engine sets it.
    pub(crate) arm: u8,
    /// Admitted activations requests. At 0, every step runs exactly the code it ran before
    /// activations existed: no tap lookups here or in the executor.
    tapping: usize,
    /// Admitted background requests. At 0, `decode` and `prefill` run one pass in queue order,
    /// exactly as before classes existed.
    background: usize,
    /// [`BACKGROUND_ROWS`]; a test sets it lower.
    background_rows: usize,
    /// The model's recurrent state slots ([`Self::set_state_slots`]); 0 without recurrent layers.
    state_slots: u32,
    /// Bytes of one recurrent state ([`larch_model::Model::state_size`]): a parked sequence whose
    /// slot is taken moves its state to host memory, within [`Self::spill_bytes`]. 0: it goes
    /// whole.
    pub(crate) state_size: usize,
    /// Host memory spilled states may hold, set at load from what is free ([`SPILL_BYTES`] at
    /// most).
    pub(crate) spill_bytes: usize,
    /// Host memory is the other apps' (the behind plan): it keeps one cut ([`Self::keep_cut`]) and shares
    /// none with the prefix cache, whose budget is the disk's.
    pub(crate) lean: bool,
    /// Bytes of one KV block across every layer, K and V: a parked sequence that reclaim takes
    /// moves its KV out of the pool instead ([`Self::spill_kv`]), within [`Self::kv_spill_bytes`].
    /// 0: it goes as before.
    pub(crate) kv_block_bytes: usize,
    /// The most bytes of parked KV out of the pool at once ([`crate::EngineOptions::kv_spill_bytes`]).
    pub(crate) kv_spill_bytes: usize,
    /// Where they go ([`crate::EngineOptions::kv_spill_dir`]).
    pub(crate) kv_spill_dir: Option<std::path::PathBuf>,
    /// Copies to disk still being written for sequences that went ([`Writing`]), which
    /// [`Self::disk_held`] counts until their threads end.
    orphans: Orphans,
    /// Pools' worth of block-table references parked sequences may hold ([`park_refs_per_block`]).
    pub(crate) park_refs: usize,
    /// (spill, blocks) whose KV the engine copies out before anything else in the step, then
    /// reports with [`Self::kv_spilled`]: the spill's id ([`KvSpill::id`]), not its session's, as a
    /// later turn of the session may replace the sequence and spill again before the copy. The
    /// blocks are already free here. The engine takes them with [`Self::take_kv_out`].
    pub(crate) kv_out: Vec<(u64, Vec<u32>)>,
    /// The last [`KvSpill::id`] given out.
    spills: u64,
    /// Spilled KV the engine loads back after [`Self::kv_out`]'s copies, before the step.
    pub(crate) kv_in: Vec<KvLoad>,
    /// The slots no running request holds.
    free_slots: Vec<u32>,
    /// Proposes each decoding sequence's guesses.
    pub(crate) drafter: Box<dyn Drafter + Send>,
    draft: Vec<u32>,
    /// The draft's chance of each of `draft`; empty when its drafter gives none.
    draft_conf: Vec<f32>,
    /// The tree drafted as `draft`: each guess's parent row; empty for a chain.
    draft_tree: Vec<i32>,
    /// The drafter's odds the target keeps each of the tree's guesses; empty when it gives none.
    draft_odds: Vec<RowOdds>,
    /// The acceptance models the tree drafter estimates its rows' odds by, refit from the labels of
    /// the trees checked: greedy requests', then sampled ones' (a sampled row is kept less often).
    pub(crate) odds: [Odds; 2],
    /// Whether checks may be draft trees ([`tree_checks`]): false once the backend refused one.
    /// A request queued while it is true samples by keyed noise to its end ([`Req::keyed`]).
    pub(crate) trees: bool,
    /// Whether the proposal board runs ([`guess_board`]).
    pub(crate) board: bool,
    /// The board's host tables: greedy requests', then sampled ones'.
    pub(crate) boards: [Board; 2],
    /// The board's chance of each of [`Self::draft`] where the check is the host draft alone.
    host_chances: Vec<f32>,
    /// LARCH_VERIFY_TIME: each sequence's drafted chains the price rule checked none of, by the
    /// token count they follow, until its tokens show what a check would have kept
    /// ([`Totals::price_kept`]).
    price_audit: HashMap<u64, Vec<(usize, Vec<u32>)>>,
    /// Whether [`Self::price_audit`] keeps chains (LARCH_VERIFY_TIME=1).
    pub(crate) audit_price: bool,
    /// The fewest guesses a tree takes where its sequence may take them (tests: a tiny random
    /// drafter's low acceptance keeps its checks to one guess, which branch nowhere).
    #[cfg(test)]
    pub(crate) tree_min: usize,
    /// The most guesses a sequence's check step tries; 0 turns guessing off.
    pub(crate) guess_max: usize,
    /// The most guesses a check tries once [`TAPER_MANY`] chats decode ([`taper`]); 0 keeps
    /// [`Self::guess_max`] at every count. LARCH_GUESS_TAPER initializes it.
    pub(crate) guess_taper: usize,
    /// The most sequences a step checks (the load's guessing chats, [`crate::EngineOptions::guess_chats`]),
    /// however many decode: the rest decode a row each, and the measured cost sizes each check.
    pub(crate) guess_chats: usize,
    /// Check rows need not match a plain decode's bits (Metal without exact checks,
    /// `larch_model::exact_checks`): a step reaches [`CHECK_ROWS`] rows a sequence that may
    /// check, as Splash verifies up to 16 rows a lane (SPLASH_TARGET_VERIFY_ROWS), and the
    /// measured step cost ([`Costs`]) picks how many it takes; else [`CHECK_ROWS`] in all.
    pub(crate) fast_checks: bool,
    /// Every sequence's check rounds of this load (but a host draft's alone, [`guess_board`]), whose
    /// acceptance a new request starts from.
    accept: Hits,
    /// Whether the model takes checks (`Model::begin_check`): None until it first answers. A
    /// model that refuses its first one never guesses again; one that took a check before may
    /// refuse one for want of room (its spare state slots) and guesses on.
    pub(crate) checkable: Option<bool>,
    /// A recurrent model's spare state slots free before this step's checks
    /// ([`larch_model::Model::check_spares_free`], which the engine sets before each schedule):
    /// a check snapshots its first row into one at most, so a step checks as many sequences. None:
    /// no count, and the model refuses a check it cannot hold.
    pub(crate) check_spares: Option<usize>,
    /// Step time by decode and guessed rows, which sizes each check.
    pub(crate) costs: Costs,
    /// LARCH_GUESS_POOL=1 ([`guess_pool`]): each step's checks are planned as one pool.
    pub(crate) pool_guesses: bool,
    /// The model snapshots a row inside a step ([`larch_model::Model::row_snapshots`]) and
    /// LARCH_SNAPSHOT_IN_STEP is not 0 ([`snapshot_in_step`]): a turn's prompt runs through its
    /// history end in one chunk, the state there taken by a row snapshot, rather than a chunk cut
    /// there and a copy before the next step's generation-prompt rows. Set at load.
    pub(crate) row_snapshots: bool,
    /// The checks [`Self::pool`] planned for this step's decode rows.
    pooled: HashMap<u64, Pooled>,
    /// Steps planned that could check, which set the exploring ones.
    may_check: u64,
    /// Each state slot's fed tokens, as the engine's copies and resets leave them (tests' `step`).
    #[cfg(test)]
    shadow: HashMap<u32, Vec<u32>>,
    /// The most sequences one planned step checked.
    #[cfg(test)]
    pub(crate) most_checks: usize,
    /// The planned steps that checked beside prompt chunks ([`StepPlan::prompts`]).
    #[cfg(test)]
    pub(crate) mixed_steps: usize,
    /// When the last step that ran a prompt chunk beside decode rows was planned, and the share
    /// of its time those rows then run alone.
    chunk_at: Option<(u64, f64)>,
    /// No prompt chunk joins running decode rows before this time ([`Self::schedule`]).
    prefill_due: u64,
    /// Set by [`Self::pace_decode`]; 0 runs every chunk at once.
    decode_share: f64,
    /// [`Self::decode_share`] for a pin read's chunks beside a chat's decode rows; 0 runs them
    /// at once.
    pin_share: f64,
    /// The most tokens a pin read's chunk takes in the step being planned: 0 holds it back, as
    /// pacing does for a chat's sake; not paced is `usize::MAX`.
    pin_piece: usize,
    /// The adaptation version new requests start under.
    pub(crate) version: u64,
    /// A version swap waits: no request that has not started yet starts.
    pub(crate) hold: bool,
    /// This step's plan holds a capped chunk that reads image rows: another capped chunk stops
    /// before its own (one tile a step, however many requests carry images).
    step_tile: bool,
    /// The projector encodes a unit some layers a step (a Qwen image): beside other requests, a
    /// chunk stops before an image whose unit is not in [`Self::units_ready`] until the engine has
    /// encoded it ([`Self::wanted_unit`]).
    pub(crate) slice_images: bool,
    /// (image digest, unit) the engine's unit cache holds, as it stood before this step's plan.
    pub(crate) units_ready: HashSet<([u8; 32], u32)>,
}

/// Decode-only time after each prompt chunk that ran beside decode rows, as a share of that
/// chunk's step. An MoE on Metal reads a prompt in one 2048-token chunk (2.2 s on the 35B on an
/// M5), during which the chats already replying got no token (1 Nov Mac run). ponytail: fixed
/// share, Mac-measured. Agent replays disagree (29 Nov, M5, the 35B MoE, 4 agents: share 0 cut
/// first-token p50 from 9.3 s to 3.5 s and wall time from 270 s to 240 s, decode 83 to 87 ms a
/// token), so `larch serve` runs at 0; make it adaptive (the newest chat's wait against the
/// decoders') if the app's chats need the same.
const DECODE_SHARE: f64 = 0.25;

/// The largest prompt chunk beside decode rows while pacing is on: 512 tokens is 0.63 s on the
/// 35B, against 2.2 s for 2048 (the 4 pieces cost 15 % more than one).
const BUSY_CHUNK: usize = 512;

/// A chunk step shorter than this (a few decode steps) costs the decode rows too little to pace.
const PACE_MIN_NS: u64 = 20_000_000;

/// The longest chunk step pacing counts (a 2048-token chunk of the 35B on an M5 is 2.2 s).
const PACE_MAX_NS: u64 = 5_000_000_000;

impl Scheduler {
    /// Paces prompt chunks beside decode rows by [`DECODE_SHARE`] on Metal, where it was measured
    /// (CUDA's lane decides its own), and a pin read's chunks beside a chat's decode rows on every
    /// backend (a pinned document's read: nobody waits on it, a chat does; no other background
    /// request is paced); `chat`, where set, replaces the chats' share on every backend, and
    /// `LARCH_DECODE_SHARE` overrides both.
    pub(crate) fn pace_decode(&mut self, metal: bool, chat: Option<f64>) {
        let set = std::env::var("LARCH_DECODE_SHARE")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v: &f64| v.is_finite() && *v >= 0.0);
        let chat = chat.filter(|v| v.is_finite() && *v >= 0.0);
        self.decode_share = set
            .or(chat)
            .unwrap_or(if metal { DECODE_SHARE } else { 0.0 });
        self.pin_share = set.unwrap_or(DECODE_SHARE);
    }

    pub(crate) fn new(n_blocks: u32) -> Scheduler {
        Scheduler {
            step_tile: false,
            slice_images: false,
            units_ready: HashSet::new(),
            blocks: Blocks::new(n_blocks),
            pages: None,
            stalled: None,
            prefix: PrefixCache::default(),
            saves: Vec::new(),
            cut_saves: Vec::new(),
            parked_now: Vec::new(),
            scratch_slots: Vec::new(),
            cut_claims: 0,
            cut_room_parked: cut_room_parked(),
            guess_while_waiting: guess_while_waiting(),
            guess_in_prompt: false,
            start_stall: None,
            left: 0,
            retire: Vec::new(),
            pin_mark: PIN_MARK,
            gave_way: Vec::new(),
            generation: 0,
            cache_lookups: 0,
            cache_hits: 0,
            reused_prompt_tokens: 0,
            computed_prompt_tokens: 0,
            reqs: HashMap::new(),
            waiting: VecDeque::new(),
            running: Vec::new(),
            parked: HashMap::new(),
            released: HashSet::new(),
            released_order: VecDeque::new(),
            gone: HashMap::new(),
            gone_order: VecDeque::new(),
            gone_tokens: 0,
            reclaims: Vec::new(),
            last_reclaim: 0,
            tot: Totals::default(),
            ended: Vec::new(),
            arm: 0,
            tapping: 0,
            background: 0,
            background_rows: BACKGROUND_ROWS,
            chunk_at: None,
            prefill_due: 0,
            decode_share: 0.0,
            pin_share: 0.0,
            pin_piece: usize::MAX,
            state_slots: 0,
            state_size: 0,
            spill_bytes: SPILL_BYTES,
            lean: false,
            kv_block_bytes: 0,
            kv_spill_bytes: 0,
            kv_spill_dir: None,
            orphans: Orphans::default(),
            park_refs: park_refs_per_block(),
            kv_out: Vec::new(),
            spills: 0,
            kv_in: Vec::new(),
            free_slots: Vec::new(),
            drafter: Box::<SuffixDrafter>::default(),
            draft: Vec::new(),
            draft_conf: Vec::new(),
            draft_tree: Vec::new(),
            draft_odds: Vec::new(),
            odds: Default::default(),
            trees: tree_checks() && !guess_pool(),
            board: guess_board() && !guess_pool(),
            boards: Default::default(),
            host_chances: Vec::new(),
            price_audit: HashMap::new(),
            audit_price: crate::engine::verify_time_on(),
            #[cfg(test)]
            tree_min: 0,
            guess_max: 0,
            guess_taper: guess_taper(),
            guess_chats: CHECK_ROWS,
            fast_checks: false,
            accept: Hits::default(),
            checkable: None,
            check_spares: None,
            costs: Costs::sloped(crate::guess::cost_slope()),
            pool_guesses: guess_pool(),
            row_snapshots: false,
            pooled: HashMap::new(),
            may_check: 0,
            #[cfg(test)]
            shadow: HashMap::new(),
            #[cfg(test)]
            most_checks: 0,
            #[cfg(test)]
            mixed_steps: 0,
            version: 0,
            hold: false,
        }
    }

    /// A model with `n` recurrent state slots (0: none) serves at most `n` sequences at once, each
    /// in a slot of its own from its first chunk until it stops running. Its state cannot be cut
    /// back to a shorter prefix as KV can: a parked sequence keeps a slot with the state at its
    /// end (its snapshot, see `Request::history_end`), and the session's next turn reuses all of
    /// it or none. Slots left over hold the parked states and the snapshots; a start or a snapshot
    /// short of one takes the least recently parked. Across sessions a start reads the prefix
    /// cache up to the last block with a checkpoint (the state there, in host memory), which it
    /// loads; checkpoints are saved where `Req::save_at` cuts its steps.
    pub(crate) fn set_state_slots(&mut self, n: u32) {
        assert!(self.is_idle(), "state slots change with drained requests");
        self.state_slots = n;
        self.free_slots = (0..n).rev().collect();
        self.checkable = None;
        // A load sets its slots after the scheduler is built: the measurements start over, the
        // pricing it was built with (LARCH_COST_SLOPE) stays.
        self.costs = Costs::sloped(self.costs.slope);
        self.accept = Hits::default();
    }

    /// The model grew its state to `n` slots live: the new ones are free, the held ones unchanged.
    pub(crate) fn grow_state_slots(&mut self, n: u32) {
        self.free_slots.extend((self.state_slots..n).rev());
        self.state_slots = self.state_slots.max(n);
    }

    /// The state slots no request holds, running or parked: a padded graph step's scratch.
    pub(crate) fn free_state_slots(&self) -> &[u32] {
        &self.free_slots
    }

    /// Replaces a drained pool, dropping parked KV but retaining counters and sticky releases.
    /// Each dropped session gets a Reload reclaim, in session order.
    pub(crate) fn reset_pool(&mut self, n_blocks: u32) {
        assert!(self.is_idle(), "pool reset requires drained requests");
        self.invalidate_prefix_cache();
        self.kv_out.clear();
        self.kv_in.clear();
        let mut parked: Vec<_> = self.parked.drain().collect();
        parked.sort_unstable_by_key(|&(session, _)| session);
        for (session, mut p) in parked {
            self.free_slots.extend(p.state);
            let id = self.reclaim_event(session, p.blocks.len(), p.n_kv, 0, ReclaimReason::Reload);
            p.tokens.append(&mut p.note.tail);
            self.forget(session, p.note.turn, ReuseMiss::Reloaded, id, p.tokens);
        }
        self.blocks = Blocks::new(n_blocks);
        // Every pool comes with its model, whose page store goes with it.
        self.pages = None;
    }

    /// Lets history pages leave a pool of drained requests (just reset) for the model's page file,
    /// as `spec` says, with a ghost id for each of `ghosts` pages: a whole context's.
    pub(crate) fn enable_pages(&mut self, spec: PageSpec, ghosts: u32) {
        assert!(
            self.is_idle() && self.parked.is_empty() && self.prefix.len() == 0,
            "pages start with a drained pool"
        );
        let n = self.blocks.total() as u32;
        self.blocks = Blocks::with_ghosts(n, ghosts);
        self.pages = Some(Paging {
            spec,
            outs: Vec::new(),
            cache: Vec::new(),
            plane: Vec::new(),
            span: 0,
            restart: false,
            dirty: false,
        });
    }

    /// Whether any page is on the SSD: steps then run eager, and nothing guesses.
    pub(crate) fn pages_live(&self) -> bool {
        self.blocks.ghosts_live() > 0
    }

    /// [`Self::settle_pages`] while no plan runs, before the engine waits idle: whether the engine
    /// owes the model a [`larch_model::Model::sync_pages`] now (the store's blocks went back).
    pub(crate) fn settle_idle_pages(&mut self) -> bool {
        self.settle_pages();
        self.pages.as_ref().is_some_and(|p| p.dirty)
    }

    /// The page file refused this plan's pages (the model's store stopped, [`Paging::outs`]): the
    /// running sequence that holds pages on the SSD lost them. Its request leaves `plan` and ends
    /// with [`crate::invalid::PAGE_FILE`], its blocks and pages free; every other row runs, and the
    /// next plan gives the store's blocks back.
    pub(crate) fn pages_lost(&mut self, plan: &mut StepPlan, now: u64) {
        let ghost = |seq: &Seq| seq.blocks.iter().any(|&b| self.blocks.is_ghost(b));
        let holder = (self.reqs.values()).find(|r| ghost(&r.seq)).map(|r| r.id);
        if let Some(id) = holder {
            self.unplan(plan, id);
            let lost = EngineError::Internal(crate::invalid::PAGE_FILE);
            self.finish(id, Err(lost), now);
        }
    }

    /// Gives the page store's blocks back to the pool once no ghost lives, before a plan.
    fn settle_pages(&mut self) {
        let live = self.pages_live();
        let Some(p) = self.pages.as_mut() else {
            return;
        };
        if live || (p.cache.is_empty() && p.plane.is_empty()) {
            return;
        }
        for b in p.cache.drain(..).chain(p.plane.drain(..)) {
            self.blocks.release(b);
        }
        p.span = 0;
        (p.restart, p.dirty) = (true, true);
    }

    /// The pages of request `r`'s sequence of `blocks` and `n_kv` positions that may go to the SSD
    /// now, oldest first: past its first pages and before its newest computed ones, in the pool and
    /// its own. The block a hybrid's history end is inside stays: its park cuts back into it, which
    /// a page on the SSD refuses (its KV would end before its state). A block a restore this plan
    /// queued fills ([`Self::kv_in`]) stays until the next plan: the engine copies the pages that
    /// leave before the restores write their blocks, so its bytes are not there yet.
    fn pageable<'a>(
        &'a self,
        r: &Req,
        blocks: &'a [u32],
        n_kv: usize,
    ) -> impl Iterator<Item = usize> + 'a {
        let cut =
            (!r.history_end.is_multiple_of(BLOCK_TOKENS)).then_some(r.history_end / BLOCK_TOKENS);
        let spec = self.pages.as_ref().map(|p| p.spec);
        let (first, end) = spec.map_or((0, 0), |p| {
            let end = (n_kv / BLOCK_TOKENS).saturating_sub(p.last_pages as usize);
            (p.first_pages as usize, end.min(blocks.len()))
        });
        let loading: HashSet<u32> = (self.kv_in.iter())
            .flat_map(|l| l.blocks.iter().copied())
            .collect();
        (first..end).filter(move |&i| {
            let b = blocks[i];
            // Its own, or the cache's beside it where the cache may let go ([`Self::page_out`]).
            let own = match self.blocks.refs[b as usize] {
                1 => true,
                2 => self.prefix.detachable(b),
                _ => false,
            };
            !self.blocks.is_ghost(b) && own && Some(i) != cut && !loading.contains(&b)
        })
    }

    /// The store's blocks short of what ghosts up to `span` need.
    fn store_short(&self, span: u32) -> usize {
        let p = self.pages.as_ref().expect("paging");
        let (cache, plane) = p.spec.blocks(span);
        (cache as usize).saturating_sub(p.cache.len())
            + (plane as usize).saturating_sub(p.plane.len())
    }

    /// Blocks paging out the pages of `r`'s sequence of `blocks` would free at most, its store's
    /// growth taken: what [`Self::page_out`] gives at least, where `r` holds the pages.
    fn page_room(&self, r: &Req, blocks: &[u32], n_kv: usize) -> usize {
        let Some(p) = &self.pages else {
            return 0;
        };
        let n = self
            .pageable(r, blocks, n_kv)
            .count()
            .min(self.blocks.ghosts.len());
        // The ghosts it takes may lie past every live one: the most store they may ask.
        let span = (p.span as usize + n).min(self.blocks.is_free.len() - self.blocks.total());
        n.saturating_sub(self.store_short(span as u32))
    }

    /// The running sequence whose pages may go to the SSD: the one holding ghosts, else the one
    /// with the most pages that may go; None while a parked sequence holds ghosts.
    fn page_holder(&self) -> Option<u64> {
        self.pages.as_ref()?;
        let ghost = |seq: &Seq| seq.blocks.iter().any(|&b| self.blocks.is_ghost(b));
        let live = self.pages_live();
        if live {
            return (self.reqs.values()).find(|r| ghost(&r.seq)).map(|r| r.id);
        }
        (self.reqs.values())
            .map(|r| (self.pageable(r, &r.seq.blocks, r.seq.n_kv).count(), r.id))
            .filter(|&(n, _)| n > 0)
            .max()
            .map(|(_, id)| id)
    }

    /// What paging out gives a start of request `r` that keeps `retained` (from the cache when
    /// `global`) for `reuse` positions, as [`Self::grow`] then takes it: from the running sequence
    /// holding pages on the SSD, or from its own parked one that does; with no page there, from
    /// whichever of them and the running sequences has the most to give.
    fn start_page_room(&self, r: &Req, global: bool, retained: &[u32], reuse: usize) -> usize {
        if self.pages.is_none() {
            return 0;
        }
        let ghost = |b: &[u32]| b.iter().any(|&x| self.blocks.is_ghost(x));
        let mine = match global {
            true => 0,
            false => self.page_room(r, retained, reuse),
        };
        let running = (self.reqs.values()).filter(|q| q.id != r.id);
        if !self.pages_live() {
            let most = running
                .map(|q| self.page_room(q, &q.seq.blocks, q.seq.n_kv))
                .max();
            return most.unwrap_or(0).max(mine);
        }
        if let Some(q) = running.clone().find(|q| ghost(&q.seq.blocks)) {
            return self.page_room(q, &q.seq.blocks, q.seq.n_kv);
        }
        match self.parked.get(&r.session) {
            Some(p) if !global && ghost(&p.blocks) => mine,
            _ => 0,
        }
    }

    /// Drops the parked sequence that holds pages on the SSD, where no running one holds them, and
    /// gives the page store's blocks back: false where there is none.
    fn drop_parked_pages(&mut self, reclaimed: &mut u32) -> bool {
        let ghost = |seq: &Seq| seq.blocks.iter().any(|&b| self.blocks.is_ghost(b));
        if self.reqs.values().any(|r| ghost(&r.seq)) {
            return false;
        }
        let Some(session) = (self.parked.iter())
            .find(|(_, p)| ghost(p))
            .map(|(&s, _)| s)
        else {
            return false;
        };
        let slot = self.drop_parked(session, reclaimed);
        self.free_slots.extend(slot);
        self.settle_pages();
        true
    }

    /// Moves the holder's ([`Self::page_holder`]) oldest pages to the SSD until `free` pool blocks
    /// are free beside what its page store takes; false, with nothing moved, where its pages
    /// would run out first ([`Self::page_room`]).
    fn page_out(&mut self, free: usize) -> bool {
        let Some(id) = self.page_holder() else {
            return false;
        };
        let r = &self.reqs[&id];
        let seq = &r.seq;
        if self.blocks.free.len() + self.page_room(r, &seq.blocks, seq.n_kv) < free {
            return false;
        }
        let mut at = self
            .pageable(r, &seq.blocks, seq.n_kv)
            .collect::<Vec<_>>()
            .into_iter();
        let pool = self.blocks.total() as u32;
        loop {
            let span = self.pages.as_ref().expect("paging").span;
            let short = self.store_short(span);
            if self.blocks.free.len() >= free + short {
                let p = self.pages.as_mut().expect("paging");
                let (cache, plane) = p.spec.blocks(span);
                while p.cache.len() < cache as usize {
                    p.cache.push(self.blocks.alloc().expect("counted"));
                }
                while p.plane.len() < plane as usize {
                    p.plane.push(self.blocks.alloc().expect("counted"));
                }
                p.dirty |= short > 0;
                return true;
            }
            let i = at.next().expect("counted by page_room");
            // The cache lets go of a page that leaves, and of the blocks after it on its chains:
            // it shares pool blocks only.
            let b = self.reqs[&id].seq.blocks[i];
            if self.blocks.refs[b as usize] > 1 {
                self.prefix.let_go(&mut self.blocks, b);
            }
            let g = self.blocks.alloc_ghost().expect("counted by page_room");
            let seq = &mut self.reqs.get_mut(&id).expect("holder").seq;
            let b = std::mem::replace(&mut seq.blocks[i], g);
            let n = self.blocks.computed[b as usize];
            self.blocks.set_computed(g, usize::from(n));
            self.blocks.release(b);
            let p = self.pages.as_mut().expect("paging");
            p.span = p.span.max(g - pool + 1);
            p.outs.push((b, g));
            p.dirty = true;
        }
    }

    /// Takes the parked sequences a same-model reload may carry across ([`Self::carry_in`]), most
    /// recently used first: those a next turn could still reuse (the current generation) and
    /// computed with no router deltas, which the reload drops. The rest stay for
    /// [`Self::reset_pool`] to drop.
    pub(crate) fn carry_out(&mut self) -> Vec<(u64, Seq)> {
        assert!(self.is_idle(), "a carry requires drained requests");
        // A state whose copy to host memory never ran (a step that failed after planning it) has
        // nothing to carry.
        let sessions: Vec<u64> = (self.parked.iter())
            .filter(|(_, p)| p.namespace.1 == 0 && p.generation == self.generation)
            .filter(|(_, p)| !p.host.as_ref().is_some_and(|h| h.is_empty()))
            // KV in a file goes with its chat and holds no block. Pages out of the pool, and KV whose copy to its
            // file never ran, stay for reset_pool to drop: the carry copies blocks.
            .filter(|(_, p)| match &p.kv {
                Some(kv) => kv.file.is_some(),
                None => self.blocks.in_pool(&p.blocks) == p.blocks.len(),
            })
            .map(|(&session, _)| session)
            .collect();
        let mut out: Vec<_> = (sessions.into_iter())
            .map(|session| (session, self.parked.remove(&session).expect("parked")))
            .collect();
        out.sort_unstable_by_key(|(session, p)| (std::cmp::Reverse(p.last_used), *session));
        out
    }

    /// Parks a carried sequence (`p`, with its old homes) on new blocks and a new state slot, which
    /// the engine fills from its copy; false, dropping it as [`Self::drop_carried`], when the pool or
    /// the slots lack room.
    pub(crate) fn carry_in(&mut self, session: u64, mut p: Seq) -> bool {
        let state = p.state.and_then(|_| self.free_slots.pop());
        if p.state.is_some() != state.is_some() || self.blocks.free.len() < p.blocks.len() {
            self.free_slots.extend(state);
            self.drop_carried(session, p);
            return false;
        }
        for b in &mut p.blocks {
            *b = self.blocks.alloc().expect("counted free");
        }
        if p.kv.is_none() {
            self.blocks.completed(&p, 0, p.n_kv);
        }
        (p.state, p.generation) = (state, self.generation);
        self.parked.insert(session, p);
        true
    }

    /// Ends pin `id`: its chain is evictable, and the cache comes down to its size at once.
    pub(crate) fn unpin(&mut self, id: u64) {
        self.prefix.unpin(id);
        self.prefix.trim(&mut self.blocks);
    }

    /// The chain of `tokens` in `namespace` that a carry or an export may take: its whole blocks
    /// under the base version, on a hybrid only up to its last checkpoint (KV past it cannot be
    /// read without the state), and for a read still under way only to a [`PIN_MARK`]; with the
    /// checkpoint of its last block on a hybrid. Empty when nothing qualifies.
    pub(crate) fn pin_chain(
        &mut self,
        namespace: u64,
        tokens: &[u32],
    ) -> (Vec<u32>, Option<Checkpoint>) {
        // Adapter version 0 only: router deltas, which make another version, are off; revisit when
        // a chat can run them beside a pinned document.
        let mut blocks = self.prefix.chain((namespace, 0), tokens);
        if blocks.len() < tokens.len() / BLOCK_TOKENS {
            let step = self.pin_mark / BLOCK_TOKENS;
            blocks.truncate(blocks.len() / step * step);
        }
        if self.state_slots > 0 {
            blocks.truncate(self.prefix.checkpointed(&blocks));
        }
        let checkpoint = (blocks.last().copied())
            .and_then(|b| self.prefix.checkpoint(b))
            .filter(|_| self.state_slots > 0);
        (blocks, checkpoint)
    }

    /// The pinned chains a same-model reload may carry ([`Self::pin_chain`]), taken before the
    /// checkpoints go.
    pub(crate) fn carry_pinned(&mut self) -> Vec<PinnedChain> {
        let pins: Vec<_> = (self.prefix.pins())
            .map(|(id, namespace, tokens)| (id, namespace, tokens.to_vec()))
            .collect();
        let mut out = Vec::new();
        for (id, namespace, mut tokens) in pins {
            let (blocks, checkpoint) = self.pin_chain(namespace, &tokens);
            if blocks.is_empty() {
                continue;
            }
            tokens.truncate(blocks.len() * BLOCK_TOKENS);
            out.push(PinnedChain {
                id,
                namespace,
                tokens,
                blocks,
                checkpoint,
            });
        }
        out
    }

    /// Takes `n` pool blocks for a chain to be filled and published ([`Self::publish_pin`]),
    /// reclaiming unpinned cache and parked blocks if short, or none when even that leaves fewer.
    pub(crate) fn alloc_pin(&mut self, n: usize) -> Option<Vec<u32>> {
        // Short of free blocks, the unpinned cache and parked tails go as a request's would.
        if self.blocks.free.len() < n && !self.reclaim(n, 0, &mut 0, true) {
            return None;
        }
        let blocks: Vec<u32> = (0..n)
            .map(|_| self.blocks.alloc().expect("counted free"))
            .collect();
        for &b in &blocks {
            self.blocks.set_computed(b, BLOCK_TOKENS);
        }
        Some(blocks)
    }

    /// Frees blocks [`Self::alloc_pin`] took that were never published.
    pub(crate) fn free_pin(&mut self, blocks: &[u32]) {
        for &b in blocks {
            self.blocks.release(b);
        }
    }

    /// Publishes `blocks` as the chain of `tokens` (whole blocks), pinned by its registered pin
    /// `id` (which is also the chains' producer, no request's id), and takes the cache's references
    /// (this one is released); returns the blocks that took it, all of them or fewer where the
    /// cache had no room (the chain's start is kept). On a hybrid a chain without its checkpoint is
    /// KV no one can read, which still counts against the pool: it is withdrawn, and none returned.
    pub(crate) fn publish_pin(
        &mut self,
        id: u64,
        namespace: u64,
        tokens: &[u32],
        mut blocks: Vec<u32>,
        checkpoint: Option<Checkpoint>,
    ) -> Vec<u32> {
        let n = blocks.len();
        let ns = (namespace, 0);
        self.prefix
            .publish(&mut self.blocks, ns, 0, id, tokens, &mut blocks);
        // The cache holds the blocks it took; this reference was only for the publish.
        for &b in &blocks {
            self.blocks.release(b);
        }
        blocks.truncate(self.prefix.chain(ns, tokens).len());
        if let (Some(state), Some(&last)) = (checkpoint, blocks.last())
            && blocks.len() == n
        {
            self.prefix.place_checkpoint(last, state);
        }
        if self.state_slots > 0
            && !blocks
                .last()
                .is_some_and(|&b| self.prefix.has_checkpoint(b))
        {
            self.uncarry_pin(id);
            blocks.clear();
        }
        blocks
    }

    /// Publishes a carried pinned chain (`tokens`, whole blocks) on new blocks, pinned again by its
    /// registered pin `id`; returns the blocks that took it, which the engine fills from its copy:
    /// all of them, or fewer where the pool or the cache had no room (the chain's start is kept;
    /// none for a hybrid's without its checkpoint, [`Self::publish_pin`]).
    pub(crate) fn carry_in_pin(
        &mut self,
        id: u64,
        namespace: u64,
        tokens: &[u32],
        checkpoint: Option<Checkpoint>,
    ) -> Vec<u32> {
        match self.alloc_pin(tokens.len() / BLOCK_TOKENS) {
            Some(blocks) => self.publish_pin(id, namespace, tokens, blocks, checkpoint),
            None => Vec::new(),
        }
    }

    /// Withdraws what pin `id`'s publish made, whose copy would not load or has no state.
    pub(crate) fn uncarry_pin(&mut self, id: u64) {
        self.prefix.cancel(id, &mut self.blocks);
    }

    /// The new homes [`Self::carry_in`] gave `session`'s parked sequence: its blocks and state slot.
    pub(crate) fn carried(&self, session: u64) -> (&[u32], Option<u32>) {
        let p = &self.parked[&session];
        (&p.blocks, p.state)
    }

    /// Drops a carried sequence as a reload's reclaim, as [`Self::reset_pool`] drops one.
    pub(crate) fn drop_carried(&mut self, session: u64, mut p: Seq) {
        let id = self.reclaim_event(session, p.blocks.len(), p.n_kv, 0, ReclaimReason::Reload);
        p.tokens.append(&mut p.note.tail);
        self.forget(session, p.note.turn, ReuseMiss::Reloaded, id, p.tokens);
    }

    /// Drops a sequence [`Self::carry_in`] parked whose copy would not load, freeing its new homes.
    pub(crate) fn uncarry(&mut self, session: u64) {
        let p = self.parked.remove(&session).expect("carried");
        for &b in &p.blocks {
            self.blocks.release(b);
        }
        self.free_slots.extend(p.state);
        self.drop_carried(session, p);
    }

    /// Records a reclaim for the ring and returns its id.
    fn reclaim_event(
        &mut self,
        session: u64,
        blocks: usize,
        tokens: usize,
        work: usize,
        reason: ReclaimReason,
    ) -> u64 {
        self.last_reclaim += 1;
        self.reclaims.push(ReclaimEvent {
            reclaim_id: self.last_reclaim,
            session_id: session,
            blocks: blocks as u32,
            tokens: tokens as u32,
            admitted_work_tokens: work as u32,
            reason: reason.raw(),
            ..bytemuck::Zeroable::zeroed()
        });
        self.last_reclaim
    }

    /// Notes for `session`'s next turn that its parked KV went, and why; `history` is what that
    /// turn's prompt is matched against.
    fn forget(
        &mut self,
        session: u64,
        turn: u32,
        miss: ReuseMiss,
        reclaim: u64,
        history: Vec<u32>,
    ) {
        self.unforget(session);
        self.gone_tokens += history.len();
        self.gone.insert(
            session,
            Note {
                turn,
                miss: Some(miss),
                reclaim,
                tail: history,
            },
        );
        self.gone_order.push_back(session);
        let pool = self.blocks.total() * BLOCK_TOKENS;
        while self.gone.len() > RELEASED_RING || self.gone_tokens > pool {
            let old = self.gone_order.pop_front().expect("gone order");
            self.gone_tokens -= self.gone.remove(&old).expect("gone").tail.len();
        }
    }

    fn unforget(&mut self, session: u64) {
        if let Some(note) = self.gone.remove(&session) {
            self.gone_tokens -= note.tail.len();
            self.gone_order.retain(|&s| s != session);
        }
    }

    /// The highest turn `session` has started, from its notes and its live turns: two turns of one
    /// session may run at once, and each holds only its own.
    fn last_turn(&self, session: u64) -> u32 {
        let live = self.reqs.values().filter(|r| r.session == session);
        live.map(|r| r.reuse.turn)
            .chain(self.parked.get(&session).map(|p| p.note.turn))
            .chain(self.gone.get(&session).map(|n| n.turn))
            .max()
            .unwrap_or(0)
    }

    /// Ends every reuse of KV and states computed before: a parked session's too.
    pub(crate) fn new_generation(&mut self) {
        self.prefix.clear(&mut self.blocks);
        self.generation = self.generation.checked_add(1).expect("KV generation");
    }

    /// Explicit startup retention budget, bounded physically and on the CPU.
    pub(crate) fn configure_prefix_cache(&mut self, capacity: usize) {
        self.prefix
            .configure(&mut self.blocks, capacity, self.kv_spill_bytes);
    }

    pub(crate) fn invalidate_prefix_cache(&mut self) {
        self.prefix.clear(&mut self.blocks);
        // Performance-only settings retain legacy private session reuse when automatic sharing
        // is disabled. Pool/model replacement still drops every parked sequence in reset_pool.
        if self.prefix.capacity() > 0 {
            self.generation = self.generation.checked_add(1).expect("KV generation");
        }
    }

    /// Whether request `id`'s chunk ends where an image tile does: when any other request runs or
    /// waits to start (it would share the step), and always for a background request (a note's
    /// image must not hold a chat that starts mid-step). Alone, a request reads its image in whole
    /// chunks: fewer, larger steps.
    fn tile_capped(&self, id: u64) -> bool {
        self.reqs
            .get(&id)
            .is_some_and(|r| r.class == crate::Class::Background)
            || self.running.iter().any(|&x| x != id)
            || self.waiting.iter().any(|&x| x != id)
    }

    /// Request `id`'s chunk from `from`, at most `len`, under the image rules. Capped
    /// ([`Self::tile_capped`]), it ends at a tile's end, and once another capped chunk of the step
    /// reads image rows it stops before its own: the step waits for one tile, however many requests
    /// carry images (a background note's and a chat's). Alone, a chunk that would end inside a tile
    /// ends where the tile starts, so each tile is encoded within one step.
    fn image_chunk(&self, id: u64, from: usize, len: usize) -> usize {
        let r = &self.reqs[&id];
        if r.images.is_empty() {
            return len;
        }
        // Beside other requests, an image the projector encodes in slices waits, its first row
        // and on, until its unit is encoded: the step pays for a slice, not the whole image.
        if self.slice_images && self.tile_capped(id) {
            let reached = (r.images.iter())
                .find(|sp| (sp.at + sp.rows) as usize > from && (sp.at as usize) < from + len);
            if let Some(sp) = reached {
                let at = sp.at as usize;
                let unit = (from.max(at) - at) / sp.tile_rows.max(1) as usize;
                if !self
                    .units_ready
                    .contains(&(*sp.image.digest(), unit as u32))
                {
                    return len.min(at.saturating_sub(from));
                }
            }
        }
        if !self.tile_capped(id) {
            r.tile_aligned(from, len)
        } else if self.step_tile {
            len.min(r.to_image(from))
        } else {
            len.min(r.to_tile_end(from))
        }
    }

    /// The first image unit a request beside others has yet to read that the unit cache lacks,
    /// running requests first, then waiting ones: (request, span, unit). The engine encodes it some
    /// layers a step when the projector slices ([`Self::slice_images`]), ahead of the chunk that
    /// will read it; a request alone reads its image in one step, encoding it whole.
    pub(crate) fn wanted_unit(&self) -> Option<(u64, usize, u32)> {
        self.running.iter().chain(&self.waiting).find_map(|&id| {
            if !self.tile_capped(id) {
                return None;
            }
            let r = self.reqs.get(&id)?;
            // A waiting request reads on from what its start reuses, which may end inside an image.
            let at = match r.images.is_empty() || self.running.contains(&id) {
                true => r.seq.n_kv,
                false => self.matched(id).reuse,
            };
            let k = (r.images.iter()).position(|sp| (sp.at + sp.rows) as usize > at)?;
            let sp = &r.images[k];
            let unit = (at.saturating_sub(sp.at as usize) / sp.tile_rows.max(1) as usize) as u32;
            (!self.units_ready.contains(&(*sp.image.digest(), unit))).then_some((id, k, unit))
        })
    }

    /// Records that request `id`'s chunk `from..from + len` joined the plan (see `step_tile`).
    fn planned_chunk(&mut self, id: u64, from: usize, len: usize) {
        if self.tile_capped(id) && self.reqs[&id].reads_image(from, len) {
            self.step_tile = true;
        }
    }

    fn eligible(&self, r: &Req) -> bool {
        self.prefix.capacity() > 0
            && r.prefix_cache
            && r.tap_rows.is_empty()
            && !r.observe
            && (r.session == 0 || (r.keep_kv && !self.released.contains(&r.session)))
    }

    pub(crate) fn prefix_cache_stats(&self) -> crate::PrefixCacheStats {
        crate::PrefixCacheStats {
            capacity_blocks: self.prefix.capacity(),
            total_blocks: self.blocks.total(),
            indexed_blocks: self.prefix.len(),
            pinned_blocks: self.prefix.pinned(),
            unique_blocks_used: self.blocks.used(),
            unique_tokens_used: self.used_tokens(),
            // Include the minimum hash-table allocation/headers even for tiny budgets.
            index_metadata_bytes: self.prefix.capacity().max(4) * 512,
            evictions: self.prefix.evictions,
            lookups: self.cache_lookups,
            hits: self.cache_hits,
            reused_prompt_tokens: self.reused_prompt_tokens,
            computed_prompt_tokens: self.computed_prompt_tokens,
        }
    }

    pub(crate) fn n_waiting(&self) -> usize {
        self.waiting.len()
    }

    /// The waiting requests that never started: preempted ones count as started.
    pub(crate) fn unstarted(&self) -> usize {
        (self.waiting.iter())
            .filter(|id| self.reqs[id].t_admit == 0)
            .count()
    }

    pub(crate) fn n_running(&self) -> usize {
        self.running.len()
    }

    pub(crate) fn n_parked(&self) -> usize {
        self.parked.len()
    }

    /// The KV blocks the running and waiting requests need for their tokens so far (prompt and
    /// generated), each counted whole: what the chats in flight take of the pool, which falls
    /// short of it where this passes the pool's blocks.
    pub(crate) fn demand_blocks(&self) -> usize {
        (self.running.iter().chain(&self.waiting))
            .map(|id| blocks_for(self.reqs[id].prompt_len + self.reqs[id].generated as usize))
            .sum()
    }

    /// [`Self::demand_blocks`] with each reply whole: every running and waiting request's prompt
    /// and its `max_tokens` of answer, the most of the pool the chats in flight can come to take
    /// beside [`Self::parked_blocks`]. A waiting turn of a parked session takes that session's
    /// blocks in the pool back when it starts (cut back to what its prompt repeats, the rest
    /// freed), so it counts only the blocks past them: parked_blocks counts those once.
    pub(crate) fn whole_demand_blocks(&self) -> usize {
        let own = |r: &Req| match r.session {
            0 => 0,
            s => (self.parked.get(&s)).map_or(0, |p| self.blocks.in_pool(&p.blocks)),
        };
        let whole = |r: &Req| blocks_for(r.prompt_len.saturating_add(r.max_tokens as usize));
        let running = self.running.iter().map(|id| whole(&self.reqs[id]));
        let waiting = (self.waiting.iter())
            .map(|id| &self.reqs[id])
            .map(|r| whole(r).saturating_sub(own(r)));
        running.chain(waiting).fold(0, usize::saturating_add)
    }

    /// The foreground requests running or waiting: the chats a person waits on now, without
    /// background work (a title, a document's read).
    pub(crate) fn chats_in_flight(&self) -> usize {
        (self.running.iter().chain(&self.waiting))
            .filter(|id| self.reqs[id].class == Class::Foreground)
            .count()
    }

    /// The pool blocks parked sessions hold, each once where the prefix cache may share them: a
    /// page on the SSD holds none.
    pub(crate) fn parked_blocks(&self) -> usize {
        if self.prefix.capacity() == 0 {
            self.parked
                .values()
                .map(|s| self.blocks.in_pool(&s.blocks))
                .sum()
        } else {
            self.parked
                .values()
                .flat_map(|s| s.blocks.iter().copied())
                .filter(|&b| !self.blocks.is_ghost(b))
                .collect::<HashSet<_>>()
                .len()
        }
    }

    /// Unique physical token occupancy: shared references never multiply utilization.
    pub(crate) fn used_tokens(&self) -> usize {
        self.blocks.tokens_used
    }

    /// `n_kv` of the session's parked sequence, 0 if none (D14).
    pub(crate) fn parked_tokens(&self, session: u64) -> usize {
        self.parked.get(&session).map_or(0, |s| s.n_kv)
    }

    pub(crate) fn req(&self, id: u64) -> Option<&Req> {
        self.reqs.get(&id)
    }

    pub(crate) fn req_mut(&mut self, id: u64) -> Option<&mut Req> {
        self.reqs.get_mut(&id)
    }

    pub(crate) fn is_idle(&self) -> bool {
        self.reqs.is_empty()
    }

    /// An observed request still has prompt rows to feed, which may need more logits rows.
    pub(crate) fn observing(&self) -> bool {
        self.reqs.values().any(|r| r.observe && r.seq.pending() > 1)
    }

    /// An activations request is admitted: the executor looks for taps only then.
    pub(crate) fn tapping(&self) -> bool {
        self.tapping > 0
    }

    /// A started request still runs (or waits, preempted) under the version it started with.
    pub(crate) fn started(&self) -> bool {
        self.reqs.values().any(|r| r.version.is_some())
    }

    /// Where `r`'s KV belongs: its own version once started, else the one it would start under.
    fn ns(&self, r: &Req) -> Namespace {
        (r.namespace, r.version.unwrap_or(self.version))
    }

    /// Takes the queued requests that have not started, oldest first, for a switch that resets
    /// the pool under them; [`Self::admit`] queues each again. The started stay: the demand
    /// switch waits for them, the drafter switch carries them ([`Self::suspend`]).
    pub(crate) fn take_unstarted(&mut self) -> Vec<Req> {
        let mut out = Vec::with_capacity(self.waiting.len());
        let (waiting, reqs) = (std::mem::take(&mut self.waiting), &self.reqs);
        let (started, unstarted) = (waiting.into_iter()).partition(|id| reqs[id].version.is_some());
        self.waiting = started;
        for id in unstarted {
            let Some(mut r) = self.reqs.remove(&id) else {
                continue;
            };
            self.tapping -= usize::from(!r.activations.is_empty());
            self.background -= usize::from(r.class == Class::Background);
            self.free_slots.extend(r.snap.take());
            out.push(r);
        }
        out
    }

    /// Holds every request to `window`, the loaded context, as `submit` held it to the one it was
    /// told: a reload the engine makes by itself may leave a smaller one under them. One whose
    /// tokens no longer fit ends with PromptTooLong, or with Length where it has answered; the
    /// others answer to the window and no further. True where any ended.
    pub(crate) fn hold_to_window(&mut self, window: usize, now: u64) -> bool {
        let mut over = Vec::new();
        for r in self.reqs.values_mut() {
            let tokens = match r.observe {
                true => r.prompt_len + r.forced.len(),
                false => r.seq.tokens.len() + usize::from(r.max_tokens > r.generated),
            };
            if tokens > window {
                over.push((r.id, tokens as u32, !r.observe && r.generated > 0));
            } else if !r.observe {
                r.max_tokens = r.asked_tokens.min((window - r.prompt_len) as u32);
            }
        }
        for &(id, tokens, answered) in &over {
            let limit = window as u32;
            let end = match answered {
                true => Ok(Finish::Length),
                false => Err(EngineError::PromptTooLong { tokens, limit }),
            };
            self.finish(id, end, now);
        }
        !over.is_empty()
    }

    /// Gives request `id` a pin read's marks, which keep it from going across a reload (tests).
    #[cfg(test)]
    pub(crate) fn set_pin_mark(&mut self, id: u64, mark: usize) {
        self.reqs.get_mut(&id).expect("request").pin_mark = mark;
    }

    /// Whether a same-model reload can carry every started request mid-answer
    /// ([`Self::suspend`]).
    pub(crate) fn can_suspend(&self) -> bool {
        self.reqs
            .values()
            .all(|r| r.version.is_none() || r.suspendable())
    }

    /// Whether every started request survives a same-model reload, computed again where it cannot be
    /// carried: one that observes positions or taps rows has given its caller some of them already.
    pub(crate) fn can_recompute(&self) -> bool {
        (self.reqs.values())
            .all(|r| r.version.is_none() || (!r.observe && r.activations.is_empty()))
    }

    /// The window the longest request needs to go on for up to `room` more tokens, or the longest
    /// parked chat for a short turn ([`CHAT_ROOM`]): in a shorter one its oldest messages would go
    /// before anything summed them up. 0 with none.
    pub(crate) fn longest(&self, room: u32) -> u32 {
        let need = |r: &Req| {
            let left = r.max_tokens.saturating_sub(r.generated);
            r.seq.tokens.len().max(r.prompt_len) as u32 + left.min(room)
        };
        let chats = (self.parked.values()).map(|s| s.tokens.len() as u32 + CHAT_ROOM);
        (self.reqs.values().map(need).chain(chats))
            .max()
            .unwrap_or(0)
    }

    /// Takes every started request out of the plan for a same-model reload to carry with copies
    /// of its KV and states: a person's before the background's, which the new plan may have no room
    /// for, and of each the running in their order, then the preempted in theirs, each without
    /// this step's guesses. Each still names its homes in the old pool, which the copies read
    /// before the teardown; [`Self::resume`] puts it back. The unstarted stay queued.
    pub(crate) fn suspend(&mut self) -> Vec<Suspended> {
        let reqs = &self.reqs;
        let preempted = (self.waiting.iter()).filter(|id| reqs[id].version.is_some());
        let mut ids: Vec<_> = (self.running.iter().map(|&id| (id, true)))
            .chain(preempted.map(|&id| (id, false)))
            .collect();
        ids.sort_by_key(|(id, _)| reqs[id].class == Class::Background);
        self.running.clear();
        self.start_stall = None;
        self.waiting.retain(|id| reqs[id].version.is_none());
        let mut out = Vec::with_capacity(ids.len());
        for (id, running) in ids {
            let mut req = self.reqs.remove(&id).expect("request");
            req.unguess();
            self.background -= usize::from(req.class == Class::Background);
            out.push(Suspended { req, running });
        }
        out
    }

    /// Puts a suspended request back on the new pool and returns its new homes, its KV's blocks
    /// and its state's and snapshot's slots, which the engine fills from its copies: running as it
    /// ran. One `lost` (not copied), with nothing computed, or short of room goes to the queue to
    /// recompute its tokens instead, as a preemption does (None).
    /// `later` more states resume after this one: they have their slots before its snapshot, without which it
    /// parks its state at its turn's end, as after [`Self::steal_snapshot`].
    pub(crate) fn resume(
        &mut self,
        s: Suspended,
        lost: bool,
        later: usize,
    ) -> Option<(Vec<u32>, Option<u32>, Option<u32>)> {
        let Suspended { mut req, running } = s;
        let id = req.id;
        let (state, snapped) = (req.state_slot.take().is_some(), req.snap.take().is_some());
        let snap = snapped && self.free_slots.len() > usize::from(state) + later;
        // A pin read's mark is a block of the old pool.
        req.mark = None;
        let slots = usize::from(state) + usize::from(snap);
        let room = self.blocks.free.len() >= req.seq.blocks.len() && self.free_slots.len() >= slots;
        req.seq.generation = self.generation;
        self.background += usize::from(req.class == Class::Background);
        if lost || req.seq.n_kv == 0 || !room {
            // The old pool's homes went with it: none to free.
            req.redo = req.redo.max(req.seq.n_kv);
            (req.seq.blocks, req.seq.n_kv) = (Vec::new(), 0);
            if running {
                req.preemptions += 1;
                req.snapshot(self.arm, false);
                self.tot.preemptions += 1;
            }
            self.waiting.push_back(id);
            self.reqs.insert(id, req);
            return None;
        }
        if snapped && !snap {
            req.history_end = 0;
        }
        for b in &mut req.seq.blocks {
            *b = self.blocks.alloc().expect("counted free");
        }
        self.blocks.completed(&req.seq, 0, req.seq.n_kv);
        req.state_slot = state.then(|| self.free_slots.pop().expect("counted free"));
        req.snap = snap.then(|| self.free_slots.pop().expect("counted free"));
        let homes = (req.seq.blocks.clone(), req.state_slot, req.snap);
        match running {
            true => self.running.push(id),
            false => self.waiting.push_back(id),
        }
        self.reqs.insert(id, req);
        Some(homes)
    }

    /// A resumed request whose copy would not load: back to the queue to recompute, its new homes
    /// freed.
    pub(crate) fn unresume(&mut self, id: u64) {
        self.preempt(id, &mut StepPlan::default(), false);
    }

    /// Queues a request. It holds no KV until it first runs (see [`Self::start`]).
    pub(crate) fn admit(&mut self, mut r: Req) {
        if self.state_slots == 0 || r.session == 0 || !r.keep_kv || r.history_end > r.prompt_len {
            // One that parks nothing still saves its prompt's checkpoint by its history end. One
            // queued again ([`Self::take_unstarted`]) has it moved already.
            if r.parks_as() == 0 && (1..=r.prompt_len).contains(&r.history_end) {
                r.save_end = r.history_end;
            }
            r.history_end = 0;
        }
        self.tapping += usize::from(!r.activations.is_empty());
        self.background += usize::from(r.class == Class::Background);
        r.reads_pin =
            r.class == Class::Background && self.prefix.is_pin(r.namespace, &r.seq.tokens);
        r.completion.lock().unwrap_or_else(|e| e.into_inner()).arm = self.arm;
        r.hits = Hits::from_prior(self.accept.acceptance());
        r.keyed = self.trees || r.sampling.seed.is_some();
        self.waiting.push_back(r.id);
        self.reqs.insert(r.id, r);
    }

    /// Makes the oldest pin cold, as a request that is not a pin's read needs its blocks: a pin
    /// is a cache, so it gives way instead of failing or holding up the request. False with none left.
    fn unpin_oldest(&mut self) -> bool {
        let Some(id) = self.prefix.pins().next().map(|p| p.0) else {
            return false;
        };
        self.unpin(id);
        self.gave_way.push(id);
        true
    }

    /// The pins that went cold since the last call.
    pub(crate) fn take_cold(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.gave_way)
    }

    /// Requests with no first token yet follow an arm transition; the others retain their arm.
    pub(crate) fn set_arm(&mut self, arm: u8) {
        if self.arm != arm {
            self.arm = arm;
            for r in self.reqs.values().filter(|r| r.arm.is_none()) {
                r.completion.lock().unwrap_or_else(|e| e.into_inner()).arm = arm;
            }
        }
    }

    /// Frees the session's parked sequence; later parks under it free instead (sticky, 10.1.1).
    pub(crate) fn release_session(&mut self, session: u64) {
        // Keep releases sticky for accepted requests even after the bounded ID ring wraps.
        // This state is bounded by admission, and survives preemption/resume with the request.
        for r in self.reqs.values_mut().filter(|r| r.session == session) {
            r.keep_kv = false;
            r.prefix_cache = false;
            // It parks nothing now, so its snapshot would only evict another session's state.
            r.history_end = 0;
            self.free_slots.extend(r.snap.take());
        }
        if self.released.insert(session) {
            self.released_order.push_back(session);
            if self.released_order.len() > RELEASED_RING
                && let Some(old) = self.released_order.pop_front()
            {
                self.released.remove(&old);
            }
        }
        self.prefix.release_session(session, &mut self.blocks);
        if let Some(mut p) = self.parked.remove(&session) {
            free(&mut self.blocks, &mut p);
            self.free_slots.extend(p.state);
            self.forget(
                session,
                p.note.turn,
                ReuseMiss::Reset,
                p.note.reclaim,
                Vec::new(),
            );
        } else if let Some(&Note { turn, reclaim, .. }) = self.gone.get(&session) {
            self.forget(session, turn, ReuseMiss::Reset, reclaim, Vec::new());
        }
    }

    /// Marks `session`'s parked sequence as one whose last turn ended in tool calls: eviction takes
    /// it after every other parked sequence. A later park clears it.
    pub(crate) fn awaits_tools(&mut self, session: u64) {
        if let Some(p) = self.parked.get_mut(&session) {
            p.awaits_tools = true;
        }
    }

    /// The engine copied (`Some`) or could not copy (`None`) the state of `session`'s parked
    /// sequence that [`StepPlan::spills`] listed.
    pub(crate) fn spilled(&mut self, session: u64, state: Option<Vec<u8>>) {
        // Only the copy the step planned: a park since then holds its own state.
        let Some(p) = (self.parked.get_mut(&session))
            .filter(|p| p.host.as_ref().is_some_and(|h| h.is_empty()))
        else {
            return;
        };
        match state {
            Some(state) => p.host = Some(Arc::new(state)),
            None => {
                let slot = self.drop_parked(session, &mut 0);
                self.free_slots.extend(slot);
            }
        }
        // Several starts in one step went past the room ([`Self::spill_room`]): the oldest copies go on to disk.
        let landed = |p: &Seq| p.host.as_ref().is_some_and(|h| !h.is_empty());
        while self.lean
            && (self.parked.values().filter(|&p| landed(p)).count() * self.state_size)
                > self.spill_bytes
            && self
                .next_evicted(landed)
                .is_some_and(|s| self.state_to_disk(s))
        {}
    }

    /// The parked session eviction takes first of those `which` admits. One whose last turn ended
    /// in tool calls is back in seconds (KVFlow, arXiv 2507.07400; Continuum, arXiv 2511.02230),
    /// so the others go first, each set least recently parked first.
    fn next_evicted(&self, which: impl Fn(&Seq) -> bool) -> Option<u64> {
        (self.parked.iter())
            .filter(|(_, p)| which(p))
            .min_by_key(|&(&session, p)| (p.awaits_tools, p.last_used, session))
            .map(|(&session, _)| session)
    }

    /// Drops `session`'s parked sequence whole, a Demand reclaim of its blocks (counted in
    /// `reclaimed`), and returns its state slot, which the caller takes or frees.
    fn drop_parked(&mut self, session: u64, reclaimed: &mut u32) -> Option<u32> {
        let mut p = self.parked.remove(&session).expect("parked");
        if diagnostics() {
            let (kv, state, host) = (p.kv.is_some(), p.state.is_some(), p.host.is_some());
            let (blocks, n_kv) = (p.blocks.len(), p.n_kv);
            eprintln!("larch_kv_drop,{session},{blocks},{n_kv},{kv},{state},{host}");
        }
        *reclaimed += p.blocks.len() as u32;
        let id = self.reclaim_event(session, p.blocks.len(), p.n_kv, 0, ReclaimReason::Demand);
        free(&mut self.blocks, &mut p);
        p.tokens.append(&mut p.note.tail);
        self.forget(session, p.note.turn, ReuseMiss::Reclaimed, id, p.tokens);
        p.state
    }

    /// Whether one more spilled state fits [`Self::spill_bytes`], once the spilled sequences that leave
    /// it no room went whole, in eviction order. A copy still pending counts at its full size, and no
    /// file can take it yet: behind other apps ([`Self::lean`]), where only one fits, a second start in
    /// the same step goes past the room, or it would cost a parked conversation its history. They go on
    /// to disk as they land ([`Self::spilled`]).
    fn spill_room(&mut self, reclaimed: &mut u32) -> bool {
        if diagnostics() {
            let held: usize = (self.parked.values().filter_map(|p| p.host.as_ref()))
                .map(|h| h.len().max(self.state_size))
                .sum();
            eprintln!(
                "larch_state_spill,{held},{},{}",
                self.state_size, self.spill_bytes
            );
        }
        let held = |s: &Self| -> usize {
            let hosts = s.parked.values().filter_map(|p| p.host.as_ref());
            hosts.map(|h| h.len().max(s.state_size)).sum::<usize>()
        };
        while held(self) + self.state_size > self.spill_bytes {
            let Some(session) =
                self.next_evicted(|p| p.host.as_ref().is_some_and(|h| !h.is_empty()))
            else {
                return self.lean;
            };
            if !self.state_to_disk(session) {
                self.drop_parked(session, reclaimed);
            }
        }
        true
    }

    /// [`Self::kv_spill_bytes`] less the checkpoints' files' share of it
    /// ([`crate::prefix::PrefixCache::disk_share`]): the most bytes of parked KV and states on disk,
    /// so the files of both stay within the quota together.
    pub(crate) fn disk_quota(&self) -> usize {
        self.kv_spill_bytes.saturating_sub(self.prefix.disk_share())
    }

    /// Parked KV and states on disk now, in bytes, against [`Self::disk_quota`].
    fn disk_held(&self) -> usize {
        let cuts = (self.parked.values().map(|p| &p.cut))
            .chain(self.reqs.values().map(|r| &r.seq.cut))
            .filter(|c| matches!(c, Some((_, Held::Disk(_)))))
            .count();
        let states = self.parked.values().filter(|p| p.disk.is_some()).count() + cuts;
        // A queued restore's file stays open (on disk) until the engine reads it back, after this
        // turn's spills are written.
        let loading: usize = self.kv_in.iter().map(|l| l.total).sum();
        (self.kv_spilled_blocks().saturating_add(loading))
            .saturating_mul(self.kv_block_bytes)
            .saturating_add(states.saturating_mul(self.state_size))
            .saturating_add(self.orphan_bytes())
    }

    /// The bytes of copies to disk still being written for sequences that went
    /// ([`Self::orphans`]); the ended ones are let go.
    fn orphan_bytes(&self) -> usize {
        let mut orphans = self.orphans.lock().unwrap_or_else(|e| e.into_inner());
        orphans.retain(|(ended, _)| !ended());
        orphans.iter().map(|o| o.1).sum()
    }

    /// Moves `session`'s parked state from host memory to a file, so host memory makes room
    /// without its history going: 64 MB at SSD speed against reading 20k tokens again. False,
    /// changing nothing, where [`Self::kv_spill_bytes`] has no room or the file cannot be written.
    fn state_to_disk(&mut self, session: u64) -> bool {
        if self.disk_held().saturating_add(self.state_size) > self.disk_quota() {
            return false;
        }
        let p = self.parked.get_mut(&session).expect("parked");
        let file = match state_files_async() {
            true => StateFile::write(
                self.kv_spill_dir.as_deref(),
                Arc::unwrap_or_clone(p.host.take().expect("a state")),
                &self.orphans,
            ),
            false => to_file(
                self.kv_spill_dir.as_deref(),
                p.host.as_ref().expect("a state"),
            )
            .map(StateFile::Done),
        };
        let Some(file) = file else {
            return false;
        };
        p.host = None;
        p.disk = Some(file);
        if diagnostics() {
            eprintln!("larch_state_disk,out,{session}");
        }
        true
    }

    /// Reads the parked state of request `id`'s session back from disk into host memory, before
    /// its start counts on it. A file that cannot be read drops the parked sequence whole, so the
    /// turn reads its history again rather than resume from a state it does not have.
    fn unspill_state(&mut self, id: u64, reclaimed: &mut u32) {
        let session = self.reqs[&id].session;
        let Some(p) = self.parked.get_mut(&session) else {
            return;
        };
        let Some(file) = p.disk.take() else {
            return;
        };
        if diagnostics() {
            eprintln!("larch_state_disk,read,{session},{}", file.prefetched());
        }
        match file.take() {
            Ok(state) => p.host = Some(Arc::new(state)),
            Err(_) => {
                eprintln!(
                    "larch: a parked state could not be read back from disk; its history is read again"
                );
                let slot = self.drop_parked(session, reclaimed);
                self.free_slots.extend(slot);
            }
        }
        if diagnostics() {
            eprintln!("larch_state_disk,in,{session}");
        }
    }

    /// Reads ahead, on threads of their own ([`StateFile::prefetch`]), the parked states on disk of
    /// the first `n` waiting requests' sessions, and the checkpoint a request's prompt resumes at
    /// ([`Self::resume_at_cut`]), so their starts wait for no file.
    fn prefetch_states(&mut self, n: usize) {
        if !state_files_async() {
            return;
        }
        for id in self.waiting.iter().take(n) {
            let r = &self.reqs[id];
            let Some(p) = self.parked.get_mut(&r.session) else {
                continue;
            };
            let lcp = (p.tokens.iter().zip(&r.seq.tokens))
                .take_while(|(a, b)| a == b)
                .count();
            // A turn that resumes at its checkpoint reads that, not its parked end state.
            let at_cut = lcp < p.n_kv && p.cut.is_some();
            if !at_cut {
                p.disk = p.disk.take().map(|f| f.prefetch(&self.orphans));
            }
            if at_cut && matches!(p.cut, Some((_, Held::Disk(_)))) {
                let Some((at, Held::Disk(file))) = p.cut.take() else {
                    unreachable!("matched above")
                };
                p.cut = Some((at, Held::Disk(file.prefetch(&self.orphans))));
            }
        }
    }

    /// The parked states in host memory that the first `n` waiting requests' starts load, shared
    /// ([`Seq::host`], or the checkpoint a turn resumes at, [`Self::resume_at_cut`], as
    /// [`Self::prefetch_states`] picks them), at most `most`: for a thread to read their pages
    /// back in while they wait (the engine's LARCH_STATE_WARM=1).
    pub(crate) fn warm_states(&self, n: usize, most: usize) -> Vec<Arc<Vec<u8>>> {
        let mut states = Vec::new();
        for id in self.waiting.iter().take(n) {
            let Some(r) = self.reqs.get(id) else {
                continue;
            };
            let Some(p) = self.parked.get(&r.session) else {
                continue;
            };
            let lcp = (p.tokens.iter().zip(&r.seq.tokens))
                .take_while(|(a, b)| a == b)
                .count();
            let state = match (lcp < p.n_kv, &p.cut) {
                (true, Some((_, Held::Ram(cut)))) => Some(cut),
                (true, _) => None,
                (false, _) => p.host.as_ref().filter(|h| !h.is_empty()),
            };
            states.extend(state.cloned());
            if states.len() >= most {
                break;
            }
        }
        states
    }

    /// Parked KV out of the pool now, in blocks.
    fn kv_spilled_blocks(&self) -> usize {
        (self.parked.values())
            .filter_map(|p| p.kv.as_ref())
            .map(|k| k.blocks)
            .sum()
    }

    /// Moves `session`'s parked KV out of the pool, whole, instead of dropping it: its blocks go
    /// free now ([`Self::kv_out`] names them for the engine to copy before the step writes them)
    /// and its tokens, state and turn record stay, so its next turn loads the KV back
    /// ([`Self::unspill_kv`]) instead of computing its history again. Blocks it shares (a system
    /// prompt) are copied too, as the sequence's own. False, changing nothing, where spilling is
    /// off, the sequence holds no KV, or [`Self::kv_spill_bytes`] has no room left for it.
    fn spill_kv(&mut self, session: u64) -> bool {
        let p = &self.parked[&session];
        let n = p.blocks.len();
        if self.kv_block_bytes == 0
            || n == 0
            // The spill copies pool blocks: pages on the SSD stay where they are, with the sequence.
            || self.blocks.in_pool(&p.blocks) != n
            || p.n_kv == 0
            || p.kv.is_some()
            // Loaded back this step: its blocks hold their KV only once the step's loads ran.
            || self.kv_in.iter().any(|l| l.session == session)
            || self.disk_held().saturating_add(n.saturating_mul(self.kv_block_bytes))
                > self.disk_quota()
        {
            return false;
        }
        self.spills += 1;
        let id = self.spills;
        let p = self.parked.get_mut(&session).expect("parked");
        let blocks = std::mem::take(&mut p.blocks);
        p.kv = Some(KvSpill {
            id,
            blocks: n,
            file: None,
            writing: None,
        });
        for &b in &blocks {
            self.blocks.release(b);
        }
        self.kv_out.push((id, blocks));
        true
    }

    /// The session whose parked sequence still waits for spill `spill`'s copy: None once that
    /// sequence went or was replaced (a later turn of the session parked over it).
    pub(crate) fn spill_session(&self, spill: u64) -> Option<u64> {
        (self.parked.iter())
            .find(|(_, p)| (p.kv.as_ref()).is_some_and(|k| k.id == spill && k.file.is_none()))
            .map(|(&session, _)| session)
    }

    /// [`Self::kv_out`]'s spills whose sequences still wait for their copies, for the engine to
    /// copy; those whose sequences went or were replaced since are left out, so no copy of a
    /// retired sequence's blocks is made, written or counted against the disk quota.
    pub(crate) fn take_kv_out(&mut self) -> Vec<(u64, Vec<u32>)> {
        let mut out = std::mem::take(&mut self.kv_out);
        out.retain(|&(spill, _)| self.spill_session(spill).is_some());
        out
    }

    /// The engine copied (`Some`) or could not copy (`None`) spill `spill`'s KV, which
    /// [`Self::kv_out`] listed; one it could not goes as a reclaim would take it. Nothing changes
    /// where that spill's sequence went or was replaced: the file goes with it.
    pub(crate) fn kv_spilled(&mut self, spill: u64, file: Option<std::fs::File>) {
        let Some(session) = self.spill_session(spill) else {
            return;
        };
        let p = self.parked.get_mut(&session).expect("parked");
        match file {
            Some(file) => p.kv.as_mut().expect("spilled").file = Some(file),
            None => {
                let slot = self.drop_parked(session, &mut 0);
                self.free_slots.extend(slot);
            }
        }
    }

    /// Moves request `id`'s parked hybrid sequence back to its own checkpoint ([`Seq::cut`]) where
    /// its prompt leaves it before its end but past that checkpoint: the KV past it goes (or, out
    /// of the pool, is not loaded back) and the checkpoint becomes its state in host memory, which
    /// the start loads, as a state [`Self::take_slot`] moved there. Its turn then reuses its
    /// history to the checkpoint, at most a block short of its history end.
    fn resume_at_cut(&mut self, id: u64) {
        let r = &self.reqs[&id];
        let (session, ns, prompt) = (r.session, self.ns(r), &r.seq.tokens);
        let Some(p) = self.parked.get(&session) else {
            return;
        };
        let lcp = (p.tokens.iter().zip(prompt))
            .take_while(|(a, b)| a == b)
            .count();
        let Some(at) = (p.cut.as_ref()).map(|c| c.0).filter(|&at| {
            (p.state.is_some()
                || p.host.as_ref().is_some_and(|h| !h.is_empty())
                || p.disk.is_some())
                && p.generation == self.generation
                && p.namespace == ns
                && lcp < p.n_kv
                && at <= lcp
                && at < prompt.len()
        }) else {
            return;
        };
        if diagnostics() {
            eprintln!("larch_resume_at_cut,{session},{lcp},{},{at}", p.n_kv);
        }
        let p = self.parked.get_mut(&session).expect("parked");
        let state = match p.cut.take().expect("cut").1 {
            Held::Ram(state) => state,
            Held::Disk(file) => match file.take() {
                Ok(state) => Arc::new(state),
                // Its parked state at the end still stands; only this way back is lost.
                Err(_) => {
                    eprintln!("larch: a checkpoint could not be read back from disk");
                    return;
                }
            },
        };
        if p.kv.is_some() {
            p.n_kv = at;
        } else {
            truncate(&mut self.blocks, p, at);
        }
        p.tokens.truncate(at);
        p.host = Some(state);
        p.disk = None;
        self.free_slots.extend(p.state.take());
    }

    /// Request `id`'s own checkpoint at `n` tokens ([`Self::cut_saves`]), copied from its state
    /// slot: kept on its sequence, one per state slot whatever [`Self::spill_bytes`] says (as much
    /// host memory as the slots' own states: 0.585 GB on the M5's q36 load; one
    /// where it is [`Self::lean`]), more while it has
    /// room beside the parked states in host memory, the rest on disk within
    /// [`Self::kv_spill_bytes`]; and offered to the prefix cache where `n` ends a block it indexes.
    /// At 8 agents there, the spill budget alone (a quarter of the memory free at load) kept 63 of
    /// 82, and 15 of the 19 left out read their history again.
    pub(crate) fn keep_cut(&mut self, id: u64, n: usize, state: Vec<u8>) {
        // A request that ended in the step that took the save (its last prompt chunk sampled a
        // stop, or the one token asked) parked its turn there: the cut goes with that turn. A
        // copy queued a step before (LARCH_STATE_ASYNC_SAVE=1) finds its request gone, or
        // holding no KV that far (a preempt): it goes.
        let (session, in_park) = match self.reqs.get(&id) {
            Some(r) => (r.session, false),
            None => match self.parked_now.iter().find(|p| p.0 == id) {
                Some(&(_, session)) if self.parked.contains_key(&session) => (session, true),
                _ => return,
            },
        };
        let seq = match in_park {
            true => &self.parked[&session],
            false => &self.reqs[&id].seq,
        };
        let Some(&block) = seq.blocks.get(n / BLOCK_TOKENS - 1) else {
            return;
        };
        let hosts: usize = (self.parked.values().filter_map(|p| p.host.as_ref()))
            .map(|h| h.len().max(self.state_size))
            .sum();
        // Every other cut held, parked or running; its own earlier one goes for this.
        let others = (self.parked.iter())
            .filter(|&(&s, _)| !in_park || s != session)
            .map(|(_, p)| &p.cut)
            .chain(
                self.reqs
                    .values()
                    .filter(|o| o.id != id)
                    .map(|o| &o.seq.cut),
            )
            .filter_map(|c| match c {
                Some((_, Held::Ram(c))) => Some(c.len()),
                _ => None,
            });
        let (cuts, bytes) = others.fold((0, 0), |(n, b), len| (n + 1, b + len));
        let most = if self.lean { 1 } else { self.state_slots } as usize;
        let room = cuts < most || hosts + bytes + state.len() <= self.spill_bytes;
        let state = Arc::new(state);
        // Lean, the prefix cache's copy only for a prompt that waits and begins with the same tokens:
        // of four agents started together the first saved its state for itself alone, and the others
        // read their 6,144 common tokens again (m18, 22 Dec 2026: 31 s in place of 17).
        let same = &seq.tokens[..n.min(seq.tokens.len())];
        let begins = |id: &u64| (self.reqs.get(id)).is_some_and(|r| r.seq.tokens.starts_with(same));
        let shared = !self.lean || self.waiting.iter().any(begins);
        if shared && self.prefix.wants_checkpoint(block) {
            let bytes = state.len();
            match self.prefix.disk_share() {
                0 => self.prefix.keep_shared(block, state.clone()),
                // The checkpoints' budget is the disk's: in host memory, which no fit counts, chats that
                // differed left 4 to 6 GB of them in three minutes (m13, 22 Dec 2026).
                _ if self.prefix.fits(bytes) => {
                    self.prefix.make_room(bytes);
                    if let Some(file) = to_file(self.kv_spill_dir.as_deref(), &state) {
                        self.prefix.keep_file(block, file, bytes);
                    }
                }
                _ => {}
            }
        }
        if diagnostics() {
            eprintln!("larch_cut_kept,{session},{n},{room}");
        }
        // Past host memory's room it goes to disk, within the KV's disk budget, rather than leave
        // the agent to read its history again.
        let held = match room {
            true => Some(Held::Ram(state)),
            false if self.disk_held().saturating_add(state.len()) <= self.disk_quota() => {
                let dir = self.kv_spill_dir.as_deref();
                StateFile::write(dir, Arc::unwrap_or_clone(state), &self.orphans).map(Held::Disk)
            }
            false => None,
        };
        if let Some(held) = held {
            let seq = match in_park {
                true => self.parked.get_mut(&session).expect("parked"),
                false => &mut self.reqs.get_mut(&id).expect("request").seq,
            };
            seq.cut = Some((n, held));
        }
    }

    /// [`Self::kv_spilled`] for a copy a thread of the engine's still writes into `file`
    /// (`writing`): the load back joins it first ([`Self::unspill_kv`]).
    pub(crate) fn kv_spilled_writing(
        &mut self,
        spill: u64,
        file: std::fs::File,
        writing: std::thread::JoinHandle<std::io::Result<()>>,
    ) {
        let session = self.spill_session(spill);
        self.kv_spilled(spill, Some(file));
        let ours = |s: &Self| {
            (session.and_then(|session| s.parked.get(&session)))
                .and_then(|p| p.kv.as_ref())
                .filter(|k| k.id == spill)
                .map(|k| k.blocks)
        };
        let bytes = ours(self).map_or(0, |b| b.saturating_mul(self.kv_block_bytes));
        let writing = Writing::new(writing, bytes, &self.orphans);
        // Where the sequence went (the copy failed it), the write it leaves is an orphan.
        if ours(self).is_some()
            && let Some(k) =
                (session.and_then(|s| self.parked.get_mut(&s))).and_then(|p| p.kv.as_mut())
        {
            k.writing = Some(writing);
        }
    }

    /// Loads request `id`'s parked KV back into the pool before it starts, where it went out
    /// ([`Self::spill_kv`]): the blocks the prefix cache still holds for its tokens are shared
    /// again, fresh blocks take the rest and [`Self::kv_in`] names them for the engine to fill;
    /// one [`Self::resume_at_cut`] cut comes back only that far. One its prompt no longer follows
    /// (a hybrid's state stands at its end, so all of it) goes as a reclaim; so does one the pool
    /// cannot hold while nothing runs. False while it must wait: its copy out runs this step, or the pool is short while other requests run.
    fn unspill_kv(&mut self, id: u64, reclaimed: &mut u32) -> bool {
        let r = &self.reqs[&id];
        let (session, ns) = (r.session, self.ns(r));
        let Some(p) = self.parked.get(&session) else {
            return true;
        };
        let Some(spill) = &p.kv else {
            return true;
        };
        if spill.file.is_none() {
            return false;
        }
        // A write still going on the engine's thread: the file is whole once it ends.
        let written = match (self.parked.get_mut(&session))
            .and_then(|p| p.kv.as_mut())
            .and_then(|k| k.writing.take())
        {
            Some(job) => job.join(),
            None => Ok(()),
        };
        let p = &self.parked[&session];
        let spill = p.kv.as_ref().expect("spilled");
        let file = spill.file.as_ref().expect("copied out");
        // A file short of its blocks (truncated, unreadable) is not loaded back: the conversation
        // goes whole and its turn reads its history again, as a reclaim would leave it. The read
        // before the step then never meets a short file, which would fail every chat's step.
        let bytes = spill.blocks.saturating_mul(self.kv_block_bytes) as u64;
        if written.is_err() || file.metadata().map(|m| m.len()).ok() != Some(bytes) {
            eprintln!(
                "larch: a parked conversation's KV file is short or unreadable; its history is read again"
            );
            let slot = self.drop_parked(session, reclaimed);
            self.free_slots.extend(slot);
            return true;
        }
        let lcp = (p.tokens.iter().zip(&r.seq.tokens))
            .take_while(|(a, b)| a == b)
            .count();
        let recurrent = p.stateful();
        let useful = p.generation == self.generation
            && p.namespace == ns
            && if recurrent {
                lcp >= p.n_kv && p.n_kv < r.seq.tokens.len()
            } else {
                lcp >= BLOCK_TOKENS
            };
        if !useful {
            if diagnostics() {
                let (same_gen, same_ns) = (p.generation == self.generation, p.namespace == ns);
                let (n_kv, prompt) = (p.n_kv, r.seq.tokens.len());
                let cut = p.cut.as_ref().map_or(0, |c| c.0);
                eprintln!(
                    "larch_kv_unspill_useless,{session},{lcp},{n_kv},{prompt},{same_gen},{same_ns},{cut}"
                );
            }
            let slot = self.drop_parked(session, reclaimed);
            self.free_slots.extend(slot);
            return true;
        }
        let total = spill.blocks;
        // A cut at its checkpoint loads only that far.
        let keep = blocks_for(p.n_kv).min(total);
        let mut chain = if self.prefix.capacity() > 0 {
            self.prefix.lookup(p.namespace, &p.tokens)
        } else {
            Vec::new()
        };
        chain.truncate(keep);
        // Held before reclaiming, so the cache's eviction cannot take them meanwhile.
        for &b in &chain {
            self.blocks.retain(b);
        }
        let need = keep - chain.len();
        if self.blocks.free.len() < need && !self.reclaim_with(need, 0, reclaimed, false, true) {
            for &b in &chain {
                self.blocks.release(b);
            }
            if !self.running.is_empty() {
                return false;
            }
            if diagnostics() {
                eprintln!(
                    "larch_kv_unspill_short,{session},{need},{}",
                    self.blocks.free.len()
                );
            }
            let slot = self.drop_parked(session, reclaimed);
            self.free_slots.extend(slot);
            return true;
        }
        self.prefix.touch(&chain);
        let mut fresh: Vec<u32> = (0..need)
            .map(|_| self.blocks.alloc().expect("reclaimed"))
            .collect();
        // The free list hands blocks back last freed first, so in falling order; rising, they
        // form runs the load copies whole instead of one copy a block a layer.
        fresh.sort_unstable();
        let p = self.parked.get_mut(&session).expect("parked");
        let file = p.kv.take().and_then(|k| k.file).expect("copied out");
        p.blocks = chain;
        let skip = p.blocks.len();
        p.blocks.extend(&fresh);
        let p = &self.parked[&session];
        self.blocks.completed(p, skip * BLOCK_TOKENS, p.n_kv);
        self.kv_in.push(KvLoad {
            session,
            blocks: fresh,
            skip,
            total,
            file,
        });
        true
    }

    /// Blocks reclaimable without touching active readers or a proposed acquisition. Counting
    /// physical IDs (not references) makes feasibility checks transactional under sharing.
    fn reclaimable(&self, excluded: &HashSet<u32>) -> usize {
        self.reclaimable_with(excluded, false)
    }

    /// [`Self::reclaimable`], counting the pinned chains too when `pins`: what the pool could give
    /// once every pin went cold. Without `pins` a parked sequence's blocks on a pinned chain stay
    /// out: letting the sequence go frees none of them.
    fn reclaimable_with(&self, excluded: &HashSet<u32>, pins: bool) -> usize {
        let mut live: HashSet<_> = self
            .reqs
            .values()
            .flat_map(|r| r.seq.blocks.iter().copied())
            .collect();
        live.extend(excluded);
        self.prefix.protect_ancestors(&mut live);
        self.parked
            .values()
            .flat_map(|s| s.blocks.iter().copied())
            .chain(self.prefix.unpinned())
            .chain(self.prefix.blocks().filter(|_| pins))
            .filter(|&b| pins || !self.prefix.is_pinned(b))
            .filter(|&b| !self.blocks.is_ghost(b))
            .filter(|b| !live.contains(b) && !excluded.contains(b))
            .collect::<HashSet<_>>()
            .len()
    }

    /// Idle global entries and parked tails are reclaimed before any live request is preempted.
    /// Short of that, pins go cold oldest first, unless `pin_read` (a pin's own read, which pins
    /// do not give way to). Failed feasibility leaves both forms of retention unchanged. Each
    /// parked tail taken is a Demand reclaim for `work` tokens; its lost tokens move to the
    /// sequence's note.
    fn reclaim(&mut self, need: usize, work: usize, reclaimed: &mut u32, pin_read: bool) -> bool {
        self.reclaim_with(need, work, reclaimed, pin_read, false)
    }

    /// [`Self::reclaim`]; with `spill`, a parked sequence it takes moves its KV out of the pool
    /// where [`Self::spill_kv`] can, instead of going. Only a step's own reclaims spill: the engine
    /// copies the freed blocks before anything in that step writes them.
    fn reclaim_with(
        &mut self,
        need: usize,
        work: usize,
        reclaimed: &mut u32,
        pin_read: bool,
        spill: bool,
    ) -> bool {
        let excluded = HashSet::new();
        // A pin goes cold only when that makes the room: blocks live requests hold are waited
        // for (or preempted) as without pins.
        let short =
            |s: &Self, pins| s.blocks.free.len() + s.reclaimable_with(&excluded, pins) < need;
        if pin_read && short(self, false) || short(self, true) {
            return false;
        }
        while short(self, false) {
            if !self.unpin_oldest() {
                return false;
            }
        }
        while self.blocks.free.len() < need {
            if self.prefix.evict(&mut self.blocks, &excluded) {
                continue;
            }
            let Some(session) = self.next_evicted(|p| !p.blocks.is_empty()) else {
                return false;
            };
            if spill && self.spill_kv(session) {
                continue;
            }
            let p = self.parked.get_mut(&session).expect("parked");
            // A recurrent state stands at the sequence's end: such a sequence goes whole.
            let take = match p.stateful() {
                true => p.blocks.len(),
                false => (need - self.blocks.free.len()).min(p.blocks.len()),
            };
            let n_kv = p.n_kv;
            truncate(&mut self.blocks, p, (p.blocks.len() - take) * BLOCK_TOKENS);
            let mut lost = p.tokens.split_off(p.n_kv);
            lost.append(&mut p.note.tail);
            p.note.tail = lost;
            let lost = n_kv - p.n_kv;
            *reclaimed += take as u32;
            let id = self.reclaim_event(session, take, lost, work, ReclaimReason::Demand);
            let p = self.parked.get_mut(&session).expect("parked");
            (p.note.miss, p.note.reclaim) = (Some(ReuseMiss::Reclaimed), id);
            if p.blocks.is_empty() {
                let p = self.parked.remove(&session).expect("parked");
                self.free_slots.extend(p.state);
                self.forget(session, p.note.turn, ReuseMiss::Reclaimed, id, p.note.tail);
            }
        }
        true
    }

    /// Gives request `id` blocks for its first `tokens` positions, reclaiming parked blocks if short.
    fn grow(&mut self, id: u64, tokens: usize, reclaimed: &mut u32) -> bool {
        let seq = &self.reqs[&id].seq;
        let (need, work) = (
            blocks_for(tokens).saturating_sub(seq.blocks.len()),
            tokens.saturating_sub(seq.n_kv),
        );
        let pin_read = self.reqs[&id].reads_pin;
        if need > self.blocks.free.len()
            && !self.reclaim_with(need, work, reclaimed, pin_read, true)
        {
            // What reclaim cannot give, the sequence holding pages on the SSD moves there.
            if self.pages.is_none() {
                return false;
            }
            let rest = need.saturating_sub(self.reclaimable(&HashSet::new()));
            let paged = self.page_out(rest) || {
                // One sequence holds pages there at a time: a parked one that does goes whole, as
                // a reclaim takes a parked sequence, and a running one moves its own.
                self.drop_parked_pages(reclaimed)
                    && self.page_out(need.saturating_sub(self.reclaimable(&HashSet::new())))
            };
            if !paged
                || need > self.blocks.free.len()
                    && !self.reclaim_with(need, work, reclaimed, pin_read, true)
            {
                return false;
            }
        }
        for _ in 0..need {
            let b = self.blocks.alloc().expect("reclaimed");
            self.reqs.get_mut(&id).expect("request").seq.blocks.push(b);
        }
        true
    }

    /// [`StepPlan::unplan`] of request `id`'s row with its guesses, read before a preemption or an
    /// end resets them.
    fn unplan(&self, plan: &mut StepPlan, id: u64) {
        plan.unplan(id, self.reqs.get(&id).map_or(0, |r| r.guesses));
    }

    /// The engine could not read back `load` ([`Self::unspill_kv`]), its blocks partly loaded: the
    /// turn running on them, as a prefill chunk or a one-token decode row, leaves `plan` and waits
    /// to read its history again; a parked sequence still holding them (the start waited) goes
    /// whole. The step runs every other row.
    pub(crate) fn kv_load_failed(&mut self, load: &KvLoad, plan: &mut StepPlan) {
        // Whichever sequence holds the loaded blocks: the turn that queued the load or, where that
        // start waited, another turn of the session that took the parked sequence in its place.
        let session = load.session;
        let holds = |seq: &Seq| load.blocks.first().is_some_and(|b| seq.blocks.contains(b));
        let holder = (self.running.iter().copied()).find(|id| holds(&self.reqs[id].seq));
        if let Some(id) = holder {
            // A prefill chunk or a one-token remainder in the decode rows: either leaves the plan.
            self.unplan(plan, id);
            self.preempt(id, plan, false);
            // Its usage credits what its next start reuses, not the restore it never had.
            let r = self.reqs.get_mut(&id).expect("request");
            self.reused_prompt_tokens -= r.cached as u64;
            (r.cached, r.recredit) = (0, true);
        } else if self.parked.get(&session).is_some_and(holds) {
            let slot = self.drop_parked(session, &mut plan.n_reclaimed);
            self.free_slots.extend(slot);
        }
    }

    /// The checkpoint `state` the plan loads into `slot` could not be read back from its file:
    /// every entry drops it, and the request starting there leaves the plan to start again from
    /// what the cache still holds (an earlier checkpoint, or its whole history), as a parked KV
    /// load that failed does ([`Self::kv_load_failed`]).
    pub(crate) fn checkpoint_load_failed(
        &mut self,
        slot: u32,
        state: &Checkpoint,
        plan: &mut StepPlan,
    ) {
        self.prefix.forget(state);
        let starts = |r: &Req| r.state_slot == Some(slot);
        if let Some(id) = (self.running.iter().copied()).find(|id| starts(&self.reqs[id])) {
            self.unplan(plan, id);
            self.preempt(id, plan, false);
            let r = self.reqs.get_mut(&id).expect("request");
            self.reused_prompt_tokens -= r.cached as u64;
            (r.cached, r.recredit) = (0, true);
        }
    }

    /// Back to the front of the waiting queue: where `copy` and it can be, with its KV copied out
    /// of the pool ([`Self::copy_out`]), to go on from where it stopped; else to recompute its
    /// prompt and generated tokens. `copy` is false where its blocks do not hold its KV (a read
    /// that failed or never ran).
    fn preempt(&mut self, id: u64, plan: &mut StepPlan, copy: bool) {
        let r = self.reqs.get_mut(&id).expect("request");
        r.unguess();
        // Its count of tokens to recompute stands either way: a copy that does not come back
        // (reclaimed, or a failed read) leaves it to recompute them.
        r.redo = r.redo.max(r.seq.n_kv);
        if !(copy && self.copy_out(id)) {
            let r = self.reqs.get_mut(&id).expect("request");
            free(&mut self.blocks, &mut r.seq);
            self.free_slots.extend(r.state_slot.take());
        }
        let r = self.reqs.get_mut(&id).expect("request");
        self.free_slots.extend(r.snap.take());
        r.preemptions += 1;
        r.snapshot(self.arm, false);
        self.running.retain(|&x| x != id);
        self.waiting.push_front(id);
        self.left += 1;
        self.tot.preemptions += 1;
        plan.n_preempted += 1;
    }

    /// Parks request `id`'s sequence mid-answer under its session, its recurrent state with it,
    /// and moves the KV out of the pool ([`Self::spill_kv`]), so the blocks go free now and its
    /// restart loads them back ([`Self::unspill_kv`]) and goes on from where it stopped, where a
    /// preemption would compute every token again. The copy goes after every other parked one, as
    /// a conversation awaiting its tools does: its request is queued. A hybrid holding its
    /// history-end snapshot (its state for the next turn, which its state now cannot give) parks
    /// the snapshot instead, its KV cut back to the history end as its turn's end would, and its
    /// restart computes the tokens past it again and takes the snapshot anew. Only where its
    /// session keeps KV and parks nothing else, a reload could carry it, and the disk budget holds
    /// it; false, changing nothing, otherwise.
    fn copy_out(&mut self, id: u64) -> bool {
        let r = &self.reqs[&id];
        let session = r.session;
        let bytes = r.seq.blocks.len().saturating_mul(self.kv_block_bytes);
        if session == 0
            || !r.keep_kv
            || r.seq.n_kv == 0
            || (r.snap.is_some()
                && private_reuse(&self.blocks, &r.seq, r.history_end) != r.history_end)
            || !r.suspendable()
            || r.seq.generation != self.generation
            || self.parked.contains_key(&session)
            || self.released.contains(&session)
            || self.kv_block_bytes == 0
            || self.disk_held().saturating_add(bytes) > self.disk_quota()
        {
            return false;
        }
        let r = self.reqs.get_mut(&id).expect("request");
        let mut seq = std::mem::take(&mut r.seq);
        r.seq.tokens = seq.tokens.clone();
        // Blocks grown for a step it will not run hold nothing: they go free, not to disk.
        let (keep, state) = match r.snap.take() {
            Some(snap) => {
                self.free_slots.extend(r.state_slot.take());
                (r.history_end, Some(snap))
            }
            None => (seq.n_kv, r.state_slot.take()),
        };
        truncate(&mut self.blocks, &mut seq, keep);
        // The last sampled token was never fed: its restart computes it.
        seq.tokens.truncate(seq.n_kv);
        seq.state = state;
        seq.awaits_tools = true;
        let n_kv = seq.n_kv;
        self.parked.insert(session, seq);
        if self.spill_kv(session) {
            if diagnostics() {
                eprintln!("larch_preempt_copy,{session},{n_kv}");
            }
            return true;
        }
        let mut seq = self.parked.remove(&session).expect("parked");
        let r = self.reqs.get_mut(&id).expect("request");
        r.state_slot = seq.state.take();
        seq.tokens = std::mem::take(&mut r.seq.tokens);
        r.seq = seq;
        false
    }

    /// Plans one step (9.3). Every policy plans every running foreground decode row, and every
    /// background one up to `background_rows` beside a foreground row (see [`Self::decode`]);
    /// `prefill_first` lets the prompts claim the token budget, the seats and the free blocks
    /// first, except that a start leaves the decode rows their next blocks (see [`Self::start`])
    /// and a decode row short of a block takes a newer or a background row's (see [`Self::victim`]).
    #[cfg(test)]
    pub(crate) fn schedule(&mut self, lim: &Limits, now: u64) -> StepPlan {
        self.schedule_with(lim, now, None)
    }

    /// [`Self::schedule`] with `drafter` proposing the guesses first, [`Self::drafter`] for the
    /// sequences it proposes none for.
    pub(crate) fn schedule_with(
        &mut self,
        lim: &Limits,
        now: u64,
        d: Option<&mut (dyn Drafter + '_)>,
    ) -> StepPlan {
        let mut plan = StepPlan::default();
        self.step_tile = false;
        self.cut_claims = 0;
        self.settle_pages();
        let cancelled: Vec<u64> = self
            .reqs
            .values()
            .filter(|r| r.cancel.load(Ordering::Relaxed))
            .map(|r| r.id)
            .collect();
        for id in cancelled {
            self.finish(id, Err(EngineError::Cancelled), now);
        }
        // A live cut of max_batch_seqs takes effect on this step: the newest go back to the queue,
        // background rows first, so a cut never takes a person's seat while a worker holds one.
        while self.running.len() > lim.max_batch_seqs {
            let mut seated = self.running.iter().rev().copied();
            let background = (self.background > 0)
                .then(|| seated.find(|&v| self.reqs[&v].class == Class::Background))
                .flatten();
            let newest = background.unwrap_or(*self.running.last().expect("running"));
            self.preempt(newest, &mut plan, true);
        }
        self.pin_piece = usize::MAX;
        if lim.policy == Policy::PrefillFirst {
            self.prefill(lim, &mut plan, now);
            let used = plan.prefill.iter().map(|p| p.2).sum();
            self.room(&mut plan, lim, used);
            self.decode(&mut plan, d);
        } else {
            // The step after a chunk beside decode rows tells how long that chunk took; the
            // decode rows then run alone for its share before the next chunk.
            if let Some((at, share)) = self.chunk_at.take() {
                // An idle engine between the two plans would stretch the wait: a chunk step is
                // never longer than PACE_MAX_NS.
                let took = now.saturating_sub(at).min(PACE_MAX_NS);
                if took >= PACE_MIN_NS {
                    let wait = took as f64 * share;
                    self.prefill_due = now.saturating_add(wait as u64);
                }
            }
            self.room(&mut plan, lim, 0);
            self.decode(&mut plan, d);
            // A chat that checks decodes too ([`Self::guess_in_prompt`]).
            let decoding = plan.decode.iter().chain(plan.checks().iter().map(|p| &p.0));
            let chat = decoding
                .clone()
                .any(|id| self.reqs[id].class == Class::Foreground);
            if decoding.count() == 0 {
                self.prefill(lim, &mut plan, now);
            } else if self.decode_share > 0.0 {
                if now >= self.prefill_due {
                    // Beside replying chats a prompt goes in pieces they can run between; alone it
                    // keeps the full chunk (2048 for an MoE on Metal), the faster read.
                    let mut busy = *lim;
                    busy.prefill_chunk_tokens = busy.prefill_chunk_tokens.min(BUSY_CHUNK);
                    self.prefill(&busy, &mut plan, now);
                }
            } else {
                // Where only pin reads are paced, every other prompt, a chat's own included, goes
                // as it does unpaced.
                if chat {
                    self.pin_piece = if now >= self.prefill_due {
                        BUSY_CHUNK
                    } else {
                        0
                    };
                }
                self.prefill(lim, &mut plan, now);
            }
            let fed = plan.prefill.iter().filter(|p| self.reqs[&p.0].guesses == 0);
            let fed = fed.count() > 0;
            if (!plan.decode.is_empty() || plan.guessed > 0) && fed {
                let paced = (plan.prefill.iter()).any(|p| self.reqs[&p.0].reads_pin);
                let share = if self.decode_share > 0.0 {
                    self.decode_share
                } else if paced && chat {
                    self.pin_share
                } else {
                    0.0
                };
                if share > 0.0 {
                    self.chunk_at = Some((now, share));
                }
            }
        }
        self.order_checks(&mut plan);
        self.snapshots(&mut plan);
        // With pages on the SSD the pool holds a sequence's first and newest pages, and paging out
        // gives every other one: a prompt running alone that still finds no block for its next chunk
        // holds pages that cannot leave (a pin's), and would wait forever. It ends instead.
        if let Some(id) = self.stalled.take()
            && plan.is_empty()
            && self.pages.is_some()
            && self.running == [id]
            && self.kv_in.is_empty()
            && self.kv_out.is_empty()
        {
            let seq = &self.reqs[&id].seq;
            let (tokens, limit) = (seq.tokens.len() as u32, seq.n_kv as u32);
            self.finish(id, Err(EngineError::PromptTooLong { tokens, limit }), now);
        }
        // A request that never started and waits past this plan: why, where the passes above
        // reported nothing (a guess step feeds no prompt; a paced or spent budget is not memory).
        if plan.denied.is_none() && self.unstarted() > 0 {
            let full = self.running.len() >= lim.max_batch_seqs;
            plan.denied = Some(if full { Denied::Seats } else { Denied::Other });
        }
        if self.unstarted() == 0 {
            plan.denied = None;
        }
        plan
    }

    /// Plans a copy of the state of each row that starts at its snapshot into a slot of its own,
    /// which its sequence parks with; with [`Self::row_snapshots`], a row snapshot of each chunk
    /// that runs through it. A row that finds no slot parks the state at its turn's end.
    fn snapshots(&mut self, plan: &mut StepPlan) {
        // With parked slots counted, the cut saves first: their slots were claimed at planning
        // ([`Self::cut_room`]), and a missed one reads its whole history again.
        if self.cut_room_parked {
            self.row_cut_snaps(plan);
            self.row_end_snaps(plan);
        } else {
            self.row_end_snaps(plan);
            self.row_cut_snaps(plan);
        }
        let starts = plan.decode.iter().map(|&id| (id, self.reqs[&id].seq.n_kv));
        let due: Vec<u64> = starts
            .chain(plan.prefill.iter().map(|&(id, start, _)| (id, start)))
            .filter(|&(id, start)| {
                let r = &self.reqs[&id];
                r.history_end == start && r.history_end > 0 && r.snap.is_none()
            })
            .map(|(id, _)| id)
            .collect();
        for id in due {
            let slot = self.take_slot(plan);
            let r = self.reqs.get_mut(&id).expect("request");
            match slot {
                Some(slot) => {
                    r.snap = Some(slot);
                    plan.copies
                        .push((r.state_slot.expect("a running sequence"), slot));
                }
                None => r.history_end = 0,
            }
        }
    }

    /// [`Self::snapshots`]' history-end row snapshots of the chunks that run through it.
    fn row_end_snaps(&mut self, plan: &mut StepPlan) {
        if self.row_snapshots {
            let through: Vec<(u64, usize)> = (plan.prefill.iter())
                .filter(|&&(id, start, len)| {
                    let r = &self.reqs[&id];
                    r.history_end > start && r.history_end <= start + len && r.snap.is_none()
                })
                .map(|&(id, start, _)| (id, start))
                .collect();
            for (id, start) in through {
                let slot = self.take_slot(plan);
                let r = self.reqs.get_mut(&id).expect("request");
                match slot {
                    Some(slot) => {
                        r.snap = Some(slot);
                        let live = r.state_slot.expect("a running sequence");
                        let row = (r.history_end - start - 1) as u32;
                        plan.row_snaps.push((id, live, row, slot));
                    }
                    None => r.history_end = 0,
                }
            }
        }
    }

    /// [`Self::snapshots`]' row snapshots of the cut saves of the chunks that run through them.
    fn row_cut_snaps(&mut self, plan: &mut StepPlan) {
        if self.row_snapshots {
            // A kept turn's own cut save inside the chunk (its chunk ran past it only where
            // `cut_room` held a slot for it at planning): into a slot held for this step only, a
            // free one, else a parked state's that moves out of its slot (never a dropped one).
            // Without either (a later start took the slot) the checkpoint is missed and its next
            // turn reads that history again.
            let through: Vec<(u64, usize)> = (plan.prefill.iter())
                .filter(|&&(id, start, len)| {
                    let r = &self.reqs[&id];
                    r.cut_save && r.save_by > start && r.save_by < start + len
                })
                .map(|&(id, start, _)| (id, start))
                .collect();
            for (id, start) in through {
                let slot = match self.free_slots.pop() {
                    Some(slot) => Some(slot),
                    None => self.spill_parked_slot(plan),
                };
                let r = &self.reqs[&id];
                if diagnostics() {
                    eprintln!(
                        "larch_cut_row,{},{},{}",
                        r.session,
                        r.save_by,
                        slot.is_some()
                    );
                }
                let Some(slot) = slot else { continue };
                let live = r.state_slot.expect("a running sequence");
                plan.row_snaps
                    .push((id, live, (r.save_by - start - 1) as u32, slot));
                plan.row_cuts.push((id, slot, r.save_by));
                self.scratch_slots.push(slot);
            }
        }
    }

    /// Whether a chunk may run through its turn's own cut save as a row snapshot: a state slot is
    /// free for it, or a parked state's that can move out of its slot ([`Self::spill_parked_slot`]),
    /// beside `own` (its start's own slot) and the slots this plan's chunks already claimed; never
    /// `session`'s own parked state. Without [`Self::cut_room_parked`], free slots only, as before
    /// (one prompt step a turn then never engages where every slot is a running or parked
    /// sequence's, as at 16 conversations on 4 seats).
    fn cut_room(&self, own: usize, session: u64) -> bool {
        if !self.cut_room_parked {
            return self.free_slots.len() > own;
        }
        let parked = match self.state_size > 0 {
            // Not the starting turn's own parked state, which its start takes over.
            true => (self.parked.iter())
                .filter(|&(&s, p)| p.state.is_some() && (s != session || session == 0))
                .count(),
            false => 0,
        };
        self.free_slots.len() + parked > own + self.cut_claims
    }

    /// Counts request `id`'s chunk from `start`, `len` tokens long, as a claim on a slot for its
    /// row cut save where it runs through it ([`Self::cut_room`]).
    /// The history end's row snapshot of a chunk that runs through it takes a slot too, so it
    /// counts the same way: else a cut save counted on the one free slot and the history end's
    /// snapshot, planned after it, found none.
    fn claim_cut(&mut self, id: u64, start: usize, len: usize) {
        let r = &self.reqs[&id];
        if !self.row_snapshots || !self.cut_room_parked {
            return;
        }
        let cut = r.cut_save && r.save_by > start && r.save_by < start + len;
        let end = r.history_end > start && r.history_end <= start + len && r.snap.is_none();
        self.cut_claims += usize::from(cut) + usize::from(end);
    }

    /// A free state slot, else a parked sequence's, in eviction order ([`Self::next_evicted`]).
    /// With [`Self::state_size`] set and room under [`Self::spill_bytes`], its state moves to host memory
    /// before the step ([`StepPlan::spills`]) and its KV stays, so its next turn loads the state
    /// and goes on; else it goes whole (a Demand reclaim, counted in the plan): its KV is no use
    /// without its state.
    fn take_slot(&mut self, plan: &mut StepPlan) -> Option<u32> {
        if let Some(slot) = self.free_slots.pop() {
            return Some(slot);
        }
        if let Some(slot) = self.spill_parked_slot(plan) {
            return Some(slot);
        }
        let session = self.next_evicted(|p| p.state.is_some())?;
        self.drop_parked(session, &mut plan.n_reclaimed)
    }

    /// A parked sequence's state slot, in eviction order, its state moved to host memory before
    /// the step ([`StepPlan::spills`]) where [`Self::state_size`] is set and [`Self::spill_bytes`]
    /// has room; None otherwise.
    fn spill_parked_slot(&mut self, plan: &mut StepPlan) -> Option<u32> {
        let session = self.next_evicted(|p| p.state.is_some())?;
        if self.state_size > 0 && self.spill_room(&mut plan.n_reclaimed) {
            let p = self.parked.get_mut(&session).expect("parked");
            let slot = p.state.take().expect("a slot");
            p.host = Some(Arc::new(Vec::new()));
            plan.spills.push((slot, session));
            return Some(slot);
        }
        None
    }

    /// Frees the slots this step's cut saves held ([`Self::scratch_slots`]), once the engine has
    /// copied [`Self::cut_saves`] out.
    pub(crate) fn release_scratch(&mut self) {
        let held = std::mem::take(&mut self.scratch_slots);
        self.free_slots.extend(held);
    }

    /// The slot of the newest running snapshot, for a start that finds every other slot a running
    /// sequence's: a seat is free, so one is a snapshot's. Its sequence parks the state at its
    /// turn's end instead.
    fn steal_snapshot(&mut self) -> u32 {
        let id = *self
            .running
            .iter()
            .rev()
            .find(|id| self.reqs[id].snap.is_some())
            .expect("max_batch_seqs is at most the state slots");
        let r = self.reqs.get_mut(&id).expect("request");
        if diagnostics() {
            eprintln!(
                "larch_snapshot_stolen,{},{}",
                r.session,
                r.seq.cut.is_some()
            );
        }
        r.history_end = 0;
        r.snap.take().expect("a snapshot")
    }

    /// The waiting requests when every seat is taken and the request that starts next would fit
    /// a free seat's chunk; 0 when KV, not `max_batch_seqs`, holds the queue back.
    // ponytail: probes only the queue's head, the one that starts next; count those behind it
    // that would fit too if S01 needs more than "the cap blocks ready work".
    pub(crate) fn cap_blocked(&self, lim: &Limits) -> u32 {
        if self.running.len() < lim.max_batch_seqs {
            return 0;
        }
        let fg = |id: &&u64| self.reqs[*id].class == Class::Foreground;
        let head = (self.background > 0)
            .then(|| self.waiting.iter().find(fg))
            .flatten()
            .or(self.waiting.front());
        match head {
            Some(&id) if self.fit(id, lim.prefill_chunk_tokens, lim).is_ok() => {
                self.waiting.len() as u32
            }
            _ => 0,
        }
    }

    /// Every running sequence with one token to feed, oldest first, except an activations request,
    /// whose taps run only in an eager prefill row (never a captured decode graph). With a
    /// background request admitted, the foreground rows go first, so a foreground row short of a
    /// block preempts a background one, and beside a foreground row at most `background_rows`
    /// background rows decode; the others keep their KV and wait.
    fn decode(&mut self, plan: &mut StepPlan, mut d: Option<&mut (dyn Drafter + '_)>) {
        if self.background == 0 {
            return self.decode_rows(plan, None, usize::MAX, d);
        }
        self.decode_rows(plan, Some(Class::Foreground), usize::MAX, d.as_deref_mut());
        let beside = plan
            .decode
            .iter()
            .any(|id| self.reqs[id].class == Class::Foreground);
        let room = if beside {
            self.background_rows
        } else {
            usize::MAX
        };
        self.decode_rows(plan, Some(Class::Background), room, d);
    }

    /// The row a row of `class` short of blocks preempts: the newest one of `rows` of its class,
    /// planned this step or not, never one of a higher class. A foreground row takes the newest
    /// background row first, older than it or not. A decode row passes every running row, so its
    /// victim is itself or newer within its class: the oldest row of the highest class always goes
    /// on and every admitted request ends. Skipping planned rows instead let a decode row preempt
    /// itself beside a newer planned chunk under `prefill_first`, whose restart did the same to that
    /// row, forever (#196). A row that started this step is never the victim (see [`Self::start`]).
    fn victim(&self, class: Option<Class>, rows: &[u64]) -> Option<u64> {
        let mut seated = self.running.iter().rev().copied();
        let newest = |rows: &[u64], only: Option<Class>| {
            let mut seated = rows.iter().rev().copied();
            seated.find(|&v| only.is_none_or(|c| self.reqs[&v].class == c))
        };
        match class {
            Some(Class::Foreground) => seated
                .find(|&v| self.reqs[&v].class == Class::Background)
                .or_else(|| newest(rows, None)),
            _ => newest(rows, class),
        }
    }

    /// Plans up to `room` decode rows of `class` (None: any). Short of a block, a row preempts the
    /// one [`Self::victim`] names, which may be itself, and drops its plan for this step; the budget
    /// it used stays spent.
    fn decode_rows(
        &mut self,
        plan: &mut StepPlan,
        class: Option<Class>,
        mut room: usize,
        mut d: Option<&mut (dyn Drafter + '_)>,
    ) {
        if self.pool_guesses && plan.guess_room > 0 {
            self.pool(plan, class, room, d.as_deref_mut());
        }
        let mut i = 0;
        while let Some(&id) = self.running.get(i) {
            let r = &self.reqs[&id];
            if plan.has(id)
                || r.seq.pending() != 1
                || !r.activations.is_empty()
                || class.is_some_and(|c| c != r.class)
                || room == 0
            {
                i += 1;
                continue;
            }
            let n_kv = self.reqs[&id].seq.n_kv;
            // At most `guess_chats` sequences check; a recurrent model's checks also share its
            // free spares, each taking one at most.
            let mut left = plan.guess_room - plan.guessed;
            if plan.prefill.len() >= self.guess_chats {
                left = 0;
            }
            if self.state_slots > 0
                && let Some(free) = self.check_spares
                && plan.prefill.len() >= free
            {
                left = 0;
            }
            let k = match self.pool_guesses {
                true => self.pooled_guess(id, left, plan),
                false => self.guess(id, left, plan, d.as_deref_mut()),
            };
            loop {
                if self.grow(id, n_kv + 1 + k, &mut plan.n_reclaimed) {
                    if k > 0 {
                        // A check: the last token and its guesses, a logit for every row.
                        plan.prefill.push((id, n_kv, k + 1));
                        plan.guessed += k;
                        // A step that checks feeds no prompt: its prefill rows are its checks.
                        #[cfg(test)]
                        {
                            self.most_checks = self.most_checks.max(plan.prefill.len());
                        }
                    } else {
                        plan.decode.push(id);
                    }
                    room -= 1;
                    break;
                }
                let victim = self.victim(class, &self.running).expect("id is running");
                // Each older victim moves this row, and the ones after it, one seat down.
                i -= usize::from(self.running[..i].contains(&victim));
                // ponytail: a dropped chunk's row loses all its KV even where waiting a step would
                // have left the block free; reserve for chunks as `start` does if a bench shows
                // preemption churn under prefill_first.
                self.unplan(plan, victim);
                self.preempt(victim, plan, true);
                plan.preempted_for_blocks += 1;
                if victim == id {
                    break;
                }
            }
            if self.running.get(i) == Some(&id) {
                i += 1;
            }
        }
    }

    /// The guessed rows a step may check: none for a model that refused a check, while a
    /// teacher-forced run observes (its rows take the spare logits rows), or while a prompt has
    /// rows to feed (`used` tokens planned, a chunk to continue, a request that could start:
    /// [`Self::prompts`]) unless [`Self::guess_in_prompt`]: a check step holds only decode rows and
    /// checks, which the model computes as decode rows (`StepBatch::check`), so prompts never wait
    /// on guesses. Else the room left up to [`Self::check_rows`] beside one row a decoding
    /// sequence, within the logits rows past one a seat; [`Self::decode_rows`] checks at most
    /// [`Self::guess_chats`] sequences in it. With [`Self::guess_in_prompt`] the prompt's chunks
    /// follow the checks in the step ([`Self::prefill`] plans them in what the checks leave).
    fn guess_room(&self, lim: &Limits, used: usize, decoding: usize) -> usize {
        // A drafter reads its own pool through the block table, which holds no page on the SSD.
        if (!self.guess_in_prompt && self.prompts(lim, used))
            || self.guess_max == 0
            || self.pages_live()
            || self.checkable == Some(false)
            || self.reqs.values().any(|r| r.observe)
            || guess_off()
        {
            return 0;
        }
        self.check_rows(decoding)
            .saturating_sub(decoding)
            .min(lim.logit_rows.saturating_sub(lim.max_batch_seqs))
            .min(lim.prefill_chunk_tokens.saturating_sub(used))
            .min(step_rows_cap().saturating_sub(decoding))
    }

    /// The most rows a step of `decoding` decoding sequences reaches with their checks:
    /// [`CHECK_ROWS`], or under [`Self::fast_checks`] as many for each that may check (at most
    /// [`Self::guess_chats`]).
    fn check_rows(&self, decoding: usize) -> usize {
        match self.fast_checks {
            true => CHECK_ROWS * decoding.min(self.guess_chats).max(1),
            false => CHECK_ROWS,
        }
    }

    /// A prompt keeps the step from checking: `used` prompt tokens planned, a request that could
    /// start (with [`Self::guess_while_waiting`], not one whose start found no blocks while no
    /// request has left since: [`Self::stalled_head`]), or a chunk to continue.
    fn prompts(&self, lim: &Limits, used: usize) -> bool {
        used > 0
            || (!self.waiting.is_empty()
                && self.running.len() < lim.max_batch_seqs
                && !self.stalled_head())
            || self.running.iter().any(|id| {
                let r = &self.reqs[id];
                r.seq.pending() > 1 || (r.seq.pending() == 1 && !r.activations.is_empty())
            })
    }

    /// With [`Self::guess_while_waiting`], whether the start [`Self::starts`] would try first is
    /// the one that last found no blocks ([`Self::start_stall`]) and no request has left the
    /// running set or the queue since ([`Self::left`]): its blocks come only from a sequence that
    /// leaves, so until one does the running ones may check. A request that leaves (a turn's end
    /// is the usual one) makes it try again, beside a plain decode step as before.
    fn stalled_head(&self) -> bool {
        self.guess_while_waiting
            && self
                .start_stall
                .is_some_and(|(id, left)| left == self.left && self.waiting.contains(&id))
    }

    /// Sets the plan's [`Self::guess_room`] beside `used` prompt tokens, and what sizes its checks.
    fn room(&mut self, plan: &mut StepPlan, lim: &Limits, used: usize) {
        let decoding = |id: &&u64| self.reqs[*id].seq.pending() == 1;
        plan.decoding = self.running.iter().filter(decoding).count();
        plan.guess_room = self.guess_room(lim, used, plan.decoding);
        if plan.guess_room == 0 {
            plan.unroomed = match self.prompts(lim, used) {
                true => Unguessed::Prompt,
                false => Unguessed::Off,
            };
            return;
        }
        plan.explore = self.may_check.is_multiple_of(EXPLORE);
        if plan.explore {
            // Bounded per step, not per chat: a check step costs every row of the batch.
            let turn = (self.may_check / EXPLORE) as usize % plan.decoding.max(1);
            plan.probe = self.running.iter().filter(decoding).nth(turn).copied();
        }
        self.may_check += 1;
    }

    /// Appends the drafter's guesses for decoding request `id` to its tokens, at most `room` and
    /// `guess_max`, and returns how many. None where [`Self::barred`] says so. Within those, the
    /// measured step cost and its acceptance size the check ([`Costs::pick`]), none when nothing
    /// beats a plain decode row, but for one guess now and then where good guesses would pay. `d`
    /// proposes first, [`Self::drafter`] if it proposes none ([`Self::propose`]). A draft that
    /// scores its guesses then trims them by its calibrated confidence in each ([`chained`]) where
    /// acceptance alone would size the check. A greedy sequence may check a draft tree instead
    /// ([`Self::propose_tree`]).
    fn guess(
        &mut self,
        id: u64,
        room: usize,
        plan: &mut StepPlan,
        mut d: Option<&mut (dyn Drafter + '_)>,
    ) -> usize {
        self.settle_price_audit(id);
        let max = match self.barred(id, room, plan) {
            Ok(max) => max,
            Err(why) => {
                self.tot.unguessed[why as usize] += 1;
                return 0;
            }
        };
        let mut why = Unguessed::Price;
        let a = self.reqs[&id].hits.acceptance();
        let (n, g, gain) = (plan.decoding, plan.guessed, plan.gain);
        let pick = |costs: &Costs, a, max, explore| costs.pick(n, g, gain, a, max, explore);
        let forced = forced_guesses().min(max);
        let mut k = match forced {
            0 => pick(&self.costs, a, max, plan.explore),
            f => f,
        };
        // Acceptance only moves by checking, so a sequence left plain could never show it guesses
        // well. One guess, by turns, on an exploring step, only where what it can show would flip
        // the pick; the rows round up to their bucket's, so a check is not credited with rows the
        // bucket's cost holds.
        let rows = plan.decoding.next_power_of_two();
        let probe = k == 0
            && plan.probe == Some(id)
            && (self.costs).pick(rows, plan.guessed, plan.gain, PROBE_TOP, max, false) > 0;
        self.host_chances.clear();
        let host = self.board && d.is_some() && forced == 0 && self.host_draft(id, max);
        // The host draft alone, without the draft model's pass, where it expects what the draft
        // model's checks keep.
        // ponytail: tokens alone, not tokens per ns with the draft pass's time (which only favours
        // the host draft); price the pass here as the guess pool does once a Mac run shows skips
        // left on the table.
        if host && !probe {
            let (kh, e) = self.host_pick(id, plan);
            if kh > 0 && e >= expected(a, k) {
                return self.host_take(id, kh, a, plan);
            }
        }
        if k > 0 || probe {
            let want = k.max(1);
            if !probe && let Some(got) = self.propose_tree(id, max, plan, d.as_deref_mut()) {
                let got = match host {
                    true => self.graft_host(id, got, max),
                    false => got,
                };
                let k = self.size_tree(got, want, forced, plan);
                return self.take(id, k, why, a, plan);
            }
            let got = self.propose(id, want, max, plan, d);
            if got == 0 {
                why = Unguessed::Drafted;
            }
            let (f, c) = (self.reqs[&id].hits.calibration(), &self.draft_conf);
            let e = |k| chained(c, f, k);
            k = match (probe || forced > 0, self.draft_conf.is_empty()) {
                (true, _) => got.min(want),
                (false, true) => pick(&self.costs, a, got.min(want), plan.explore),
                (false, false) => (self.costs).pick_by(
                    plan.decoding,
                    plan.guessed,
                    plan.gain,
                    e,
                    got,
                    plan.explore,
                ),
            };
            if k == 0 && got > 0 && !probe && self.audit_price {
                let r = &self.reqs[&id];
                let chain = self.draft[..got].to_vec();
                let at = r.seq.tokens.len();
                self.tot.price_drafted += 1;
                self.price_audit.entry(id).or_default().push((at, chain));
            }
            // The host draft in the draft model's place where it expects more.
            if host && !probe {
                let draft = match self.draft_conf.is_empty() {
                    true => expected(a, k),
                    false => e(k),
                };
                let r = self.reqs.get_mut(&id).expect("request");
                r.host.against_chain(&self.draft[..got]);
                let (kh, e) = self.host_pick(id, plan);
                if kh > 0 && e > draft {
                    return self.host_take(id, kh, a, plan);
                }
            }
        }
        self.take(id, k, why, a, plan)
    }

    /// Counts request `id`'s priced-out chains ([`Self::price_audit`]) whose kept count its tokens
    /// now settle: the first token that differs, or the whole chain made. Under a check or after
    /// its request left, a chain waits or goes uncounted.
    fn settle_price_audit(&mut self, id: u64) {
        let Some(list) = self.price_audit.get_mut(&id) else {
            return;
        };
        let Some(r) = self.reqs.get(&id) else {
            self.price_audit.remove(&id);
            return;
        };
        let made = &r.seq.tokens[..r.seq.tokens.len() - r.guesses];
        list.retain(|(at, chain)| {
            let seen = made.get(*at..).unwrap_or(&[]);
            let same = chain.iter().zip(seen).take_while(|(a, b)| a == b).count();
            let settled = same < seen.len().min(chain.len()) || seen.len() >= chain.len();
            if settled {
                self.tot.price_kept[same.min(MAX_GUESSES as usize)] += 1;
            }
            !settled
        });
        if list.is_empty() {
            self.price_audit.remove(&id);
        }
    }

    /// Drafts decoding request `id`'s host draft onto the board ([`Req::host`]), up to `max` text
    /// guesses, against no draft model proposal yet; true where it drafted any. None for a seeded
    /// sampled request whose drafter reads other requests' outputs (as [`Self::propose`]).
    fn host_draft(&mut self, id: u64, max: usize) -> bool {
        let (drafter, r) = (&mut self.drafter, self.reqs.get_mut(&id).expect("request"));
        r.host.source = None;
        let replayable = r.sampling.seed.is_some() && r.sampling.temperature > 0.0;
        if replayable && drafter.uses_history() {
            return false;
        }
        let ns = r.seq.namespace;
        drafter.propose_host(id, ns, &r.seq.tokens, max, &mut r.host);
        let h = &mut r.host;
        let text = h
            .tokens
            .iter()
            .take_while(|&&t| t & IMAGE_TOKEN == 0)
            .count();
        h.tokens.truncate(text.min(max));
        h.shares.truncate(h.tokens.len());
        h.alone();
        if h.tokens.is_empty() {
            h.source = None;
        }
        h.source.is_some()
    }

    /// Request `id`'s host draft's chances on its board ([`Board::chances`]).
    fn host_odds(&self, id: u64) -> Vec<f32> {
        let r = &self.reqs[&id];
        self.boards[usize::from(r.sampling.temperature > 0.0)].chances(&r.host)
    }

    /// How many of request `id`'s host draft a check takes by the measured step cost, and the
    /// tokens that check emits on average.
    fn host_pick(&self, id: u64, plan: &StepPlan) -> (usize, f64) {
        let c = self.host_odds(id);
        let e = |k| path_tokens(&c, k);
        let (n, g, gain) = (plan.decoding, plan.guessed, plan.gain);
        let k = (self.costs).pick_by(n, g, gain, e, c.len(), plan.explore);
        (k, e(k))
    }

    /// Checks the first `k` of request `id`'s host draft alone ([`Self::take`]).
    fn host_take(&mut self, id: u64, k: usize, a: f64, plan: &mut StepPlan) -> usize {
        let c = self.host_odds(id);
        let r = &self.reqs[&id];
        self.draft.clear();
        self.draft.extend_from_slice(&r.host.tokens);
        self.draft_conf.clear();
        self.draft_tree.clear();
        self.draft_odds.clear();
        self.host_chances = c;
        self.take(id, k, Unguessed::Price, a, plan)
    }

    /// Walks request `id`'s host draft down [`Self::draft`]'s tree of `got` text rows and hangs
    /// what it adds onto it ([`Proposal::graft`]), up to `max` rows; returns the tree's text rows.
    /// A tree without odds takes nothing: its check is sized by its first rows.
    fn graft_host(&mut self, id: u64, got: usize, max: usize) -> usize {
        let r = self.reqs.get_mut(&id).expect("request");
        let reached = r
            .host
            .against_tree(&self.draft[..got], &self.draft_tree[..got]);
        if self.draft_odds.len() != got || got != self.draft.len() {
            return got;
        }
        let c = self.host_odds(id);
        let (draft, tree, odds) = (&mut self.draft, &mut self.draft_tree, &mut self.draft_odds);
        let host = &self.reqs[&id].host;
        got + host.graft(&c, &reached, draft, tree, odds, max)
    }

    /// The most guesses decoding request `id` may check within `room`, or why it checks none:
    /// past `max_tokens` (a round emits one token more than it guesses), on a prompt's or a
    /// recomputed token (the counters and the prefix publish read a decode row), for a request
    /// whose rows are its own (grammar, scores, teacher forcing) or whose triggered grammar picks
    /// its next token (from the trigger to the pattern's end: the pattern's gathered logits are
    /// one row's), or while its hit rate keeps it off (a step it sits out counts toward its
    /// backoff).
    fn barred(&mut self, id: u64, room: usize, plan: &StepPlan) -> Result<usize, Unguessed> {
        let r = self.reqs.get_mut(&id).expect("request");
        let left = r.max_tokens.saturating_sub(r.generated + 1) as usize;
        let cap = taper(self.guess_max, self.guess_taper, plan.decoding);
        let max = cap.min(room).min(left);
        if room == 0 {
            Err(match plan.guess_room {
                0 => plan.unroomed,
                _ => Unguessed::Room,
            })
        } else if max == 0 || r.seq.n_kv < r.prompt_len.max(r.redo) {
            Err(Unguessed::Edge)
        } else if !r.may_draft() {
            Err(match r.grammar.is_some() {
                true => Unguessed::Grammar,
                false => Unguessed::Own,
            })
        } else if r.grammar.as_ref().is_some_and(Live::constrained) {
            Err(Unguessed::Grammar)
        } else if !r.hits.may_guess() && forced_guesses() == 0 && !draft_always() {
            Err(Unguessed::Backoff)
        } else {
            Ok(max)
        }
    }

    /// Drafts a tree of up to `max` guesses for decoding request `id` into [`Self::draft`], each
    /// guess's parent row in [`Self::draft_tree`] and its odds in [`Self::draft_odds`] where the
    /// drafter estimates them, and returns how many lead it as text (each parent comes before its
    /// row, so they are a tree). None, drafting nothing, where checks are chains: trees are off,
    /// the request has a repeat penalty (a tree row's penalty window would hold its siblings'
    /// tokens), or no drafter grows a tree for it. A sampled request draws by keyed noise there
    /// ([`crate::sample::keyed`]), so its check walks the tree as a greedy one's. The plan counts
    /// the time, and a pass of `d`.
    fn propose_tree(
        &mut self,
        id: u64,
        max: usize,
        plan: &mut StepPlan,
        d: Option<&mut (dyn Drafter + '_)>,
    ) -> Option<usize> {
        let r = &self.reqs[&id];
        // As `propose`: a seeded sampled request takes no guesses from other requests' outputs.
        let replayable = r.sampling.seed.is_some() && r.sampling.temperature > 0.0;
        let history = d.is_none() && replayable && self.drafter.uses_history();
        let sampled = r.sampling.temperature > 0.0;
        if !self.trees || (sampled && !r.keyed) || r.sampling.repeat_penalty != 1.0 || history {
            return None;
        }
        let (draft, tree, odds) = (&mut self.draft, &mut self.draft_tree, &mut self.draft_odds);
        draft.clear();
        tree.clear();
        odds.clear();
        self.draft_conf.clear();
        let sampled = usize::from(sampled);
        let (ns, tokens) = (r.seq.namespace, &r.seq.tokens);
        let model = &self.odds[sampled].model;
        let started = std::time::Instant::now();
        plan.drafts += usize::from(d.is_some());
        let treed = match d {
            Some(d) => d.propose_tree(id, ns, tokens, max, draft, tree, model, odds),
            None => (self.drafter).propose_tree(id, ns, tokens, max, draft, tree, model, odds),
        };
        plan.draft_ns += started.elapsed().as_nanos() as u64;
        // A row's parent is 0 (the last token's row) or a guess before it.
        let valid = (tree.len() == draft.len())
            && (odds.is_empty() || odds.len() == draft.len())
            && (tree.iter().enumerate()).all(|(i, &p)| (0..=i as i32).contains(&p));
        if !treed || draft.is_empty() || !valid {
            draft.clear();
            tree.clear();
            odds.clear();
            return None;
        }
        // A drafter copies what followed a match, an image's rows included; a guess is text.
        let text = (draft.iter()).take_while(|&&t| t & IMAGE_TOKEN == 0);
        Some(text.count())
    }

    /// Cuts [`Self::draft`]'s tree of `got` text rows to the rows its check takes, and returns
    /// how many: by its odds where the drafter estimated them, its likeliest rows by the most
    /// tokens a check emits per measured ns ([`tree_order`], [`Costs::pick_by`]); else its first
    /// `want` (each parent comes before its row, so a prefix is a tree). A forced run
    /// (LARCH_GUESS_FORCE) takes its `forced` likeliest.
    fn size_tree(&mut self, got: usize, want: usize, forced: usize, plan: &StepPlan) -> usize {
        // Tests size a tiny random drafter's trees past what its acceptance pays for.
        #[cfg(test)]
        let want = want.max(self.tree_min);
        if self.draft_odds.is_empty() {
            let n = got.min(if forced > 0 { forced } else { want });
            self.draft.truncate(n);
            self.draft_tree.truncate(n);
            return n;
        }
        let order = tree_order(&self.draft_tree[..got], &self.draft_odds[..got]);
        let n = match forced {
            0 => {
                let sums: Vec<f64> = std::iter::once(1.0)
                    .chain(order.iter().scan(1.0, |e, &(_, c)| {
                        *e += f64::from(c);
                        Some(*e)
                    }))
                    .collect();
                let (n, g, gain) = (plan.decoding, plan.guessed, plan.gain);
                (self.costs).pick_by(n, g, gain, |k| sums[k], got, plan.explore)
            }
            f => f.min(got),
        };
        #[cfg(test)]
        let n = n.max(self.tree_min.min(got));
        let (draft, tree) = (&mut self.draft, &mut self.draft_tree);
        cut_tree(draft, tree, &mut self.draft_odds, &order[..n])
    }

    /// Drafts up to `want` guesses for decoding request `id` into [`Self::draft`] (a scoring
    /// drafter `max` unless chained, with its confidences in [`Self::draft_conf`]) and returns how many lead it
    /// as text. `d` proposes first, [`Self::drafter`] if it proposes none (DFlash proposes for
    /// every seated sequence, or fails the step). The plan counts the time, and a pass of `d`.
    fn propose(
        &mut self,
        id: u64,
        want: usize,
        max: usize,
        plan: &mut StepPlan,
        d: Option<&mut (dyn Drafter + '_)>,
    ) -> usize {
        self.draft.clear();
        self.draft_conf.clear();
        self.draft_tree.clear();
        self.draft_odds.clear();
        let r = &self.reqs[&id];
        let ns = r.seq.namespace;
        let mut started = std::time::Instant::now();
        // A seeded sampled request replays by seed. Its draws do not depend on its guesses
        // ([`Req::keyed`]), but a check's rows may round otherwise than a plain step's, so it takes
        // none from other requests' outputs.
        // ponytail: it loses its own-text drafts too; split the drafter's own and global
        // lookups if seeded sampling with guesses shows up in a bench.
        let replayable = r.sampling.seed.is_some() && r.sampling.temperature > 0.0;
        let suffix_ok = !(replayable && self.drafter.uses_history());
        if let Some(d) = d {
            let (h, ask) = match d.began_late(id) {
                true => (COPIES, want.max(COPIES)),
                false => (hybrid(), want),
            };
            if h > 0 && suffix_ok {
                (self.drafter).propose(id, ns, &r.seq.tokens, ask, &mut self.draft);
                if self.draft.len() < h.min(ask) {
                    self.draft.clear();
                }
                self.draft.truncate(want);
                // Its first look at a chat indexes the whole context: not a pass of the drafter's.
                started = std::time::Instant::now();
            }
            // A chained drafter runs a pass for each guess asked.
            let passes = if d.pass_per_guess() { want } else { 1 };
            plan.drafts += passes * usize::from(self.draft.is_empty());
            // A scoring drafter is asked for all `max`, a chained one for `want` (its passes): its
            // confidences trim them after.
            let ask = if d.pass_per_guess() { want } else { max };
            let scored = self.draft.is_empty()
                && by_confidence()
                && d.propose_scored(
                    id,
                    ns,
                    &r.seq.tokens,
                    ask,
                    &mut self.draft,
                    &mut self.draft_conf,
                );
            if self.draft.is_empty() && !scored {
                d.propose(id, ns, &r.seq.tokens, want, &mut self.draft);
            }
        }
        if self.draft.is_empty() && suffix_ok {
            (self.drafter).propose(id, ns, &r.seq.tokens, want, &mut self.draft);
        }
        plan.draft_ns += started.elapsed().as_nanos() as u64;
        // A drafter copies what followed a match, an image's rows included; a guess is text,
        // and the check step would read an image row past every span.
        let text = (self.draft.iter()).take_while(|&&t| t & IMAGE_TOKEN == 0);
        text.count()
    }

    /// Appends the first `k` of [`Self::draft`] to decoding request `id`'s tokens as its check
    /// (none, for `why`, at 0), and returns k: 0 when the guesses' blocks would leave fewer free
    /// blocks than the running sequences may need and [`Self::room_for_guesses`] cannot make
    /// that room. Guesses that fit the blocks the sequence holds need no room.
    fn take(&mut self, id: u64, k: usize, why: Unguessed, a: f64, plan: &mut StepPlan) -> usize {
        let r = &self.reqs[&id];
        let (mut k, mut why) = (k, why);
        let need = blocks_for(r.seq.n_kv + 1 + k).saturating_sub(r.seq.blocks.len());
        let want = need + self.running.len();
        if k > 0 && need > 0 && want > self.blocks.free.len() && !self.room_for_guesses(want) {
            (k, why) = (0, Unguessed::Blocks);
        }
        let r = self.reqs.get_mut(&id).expect("request");
        self.tot.guess_k[k] += 1;
        if k == 0 {
            self.tot.unguessed[why as usize] += 1;
            return 0;
        }
        r.seq.tokens.extend_from_slice(&self.draft[..k]);
        r.guesses = k;
        r.host_check = !self.host_chances.is_empty();
        r.conf.clear();
        r.conf.extend(self.draft_conf.iter().take(k));
        // A tree's tokens a check emits on average, where its drafter estimated them.
        let mut tree_gain = None;
        r.tree.clear();
        r.tree_odds.clear();
        if !self.draft_tree.is_empty() {
            r.tree.extend_from_slice(&self.draft_tree[..k]);
            if self.draft_odds.len() >= k {
                r.tree_odds.extend_from_slice(&self.draft_odds[..k]);
                let order = tree_order(&r.tree, &r.tree_odds);
                tree_gain = Some(1.0 + order.iter().map(|o| f64::from(o.1)).sum::<f64>());
            }
            if tree_as_chain() {
                (r.tree.iter_mut().zip(0..)).for_each(|(p, i)| *p = i);
            }
        }
        plan.gain += match (tree_gain, r.conf.is_empty()) {
            _ if r.host_check => path_tokens(&self.host_chances, k),
            (Some(e), _) => e,
            (None, true) => expected(a, k),
            (None, false) => chained(&r.conf, r.hits.calibration(), k),
        } - 1.0;
        k
    }

    /// Frees blocks until `want` are free for a check's guesses, from what nobody running reads:
    /// the prefix cache's idle entries first, then parked conversations' KV moved to disk
    /// ([`Self::spill_kv`]), never a live row's, a pin's or a parked conversation dropped. False,
    /// with whatever it freed kept free, when those cannot make the room.
    ///
    /// Decode rows and starts reclaim exactly what they need, so with more conversations than
    /// seats the pool stays full of parked KV and the free list near empty: before this, a check
    /// found no room on most steps (S8, 10 Dec 2026, q36, 16 conversations at 4 seats on the 24 GB
    /// M5: 13,123 refused rows, 4,252 plain decode steps against 1,321 checks, 4,004 of them after
    /// a draft pass whose guesses then went unchecked). Spilled KV loads back on its next turn,
    /// as a start's reclaim leaves it.
    ///
    /// Conversations whose next turn waits go last, the turn furthest back in the queue first: in
    /// a closed loop each conversation queues its next turn as its answer ends, so eviction order
    /// alone ([`Self::next_evicted`]) moved to disk the KV of the turn that started next, which
    /// then waited for the write and read the file back.
    fn room_for_guesses(&mut self, want: usize) -> bool {
        let excluded = HashSet::new();
        // Each session's place in the queue, its first waiting turn's.
        let mut queued: HashMap<u64, usize> = HashMap::new();
        for (at, id) in self.waiting.iter().enumerate() {
            let session = self.reqs[id].session;
            if session != 0 {
                queued.entry(session).or_insert(at);
            }
        }
        while self.blocks.free.len() < want {
            if self.prefix.evict(&mut self.blocks, &excluded) {
                continue;
            }
            let next = (self.parked.iter())
                .filter(|(_, p)| !p.blocks.is_empty())
                .min_by_key(|&(&session, p)| {
                    let waits = queued.get(&session).map(|&at| std::cmp::Reverse(at));
                    (waits, p.awaits_tools, p.last_used, session)
                })
                .map(|(&session, _)| session);
            match next {
                Some(session) if self.spill_kv(session) => {}
                _ => return false,
            }
        }
        true
    }

    /// Plans the guesses of every decode row [`Self::decode_rows`] plans next, of `class` (None:
    /// any) and at most `room`, as one pool ([`Costs::buy`]), for [`Self::pooled_guess`] to take
    /// (LARCH_GUESS_POOL=1). First, from each sequence's acceptance, which sequences draft at all:
    /// a draft model's pass is priced with the rows it makes possible, so none drafts where its
    /// rows would not pay for it. Then one pool of the drafted guesses, at their calibrated
    /// confidences where the draft scores them, the drafts' time spent. A forced run
    /// (LARCH_GUESS_FORCE) and the exploring step's probe take their guesses as [`Self::guess`]
    /// does.
    fn pool(
        &mut self,
        plan: &mut StepPlan,
        class: Option<Class>,
        room: usize,
        mut d: Option<&mut (dyn Drafter + '_)>,
    ) {
        self.pooled.clear();
        let ids: Vec<u64> = (self.running.iter().copied())
            .filter(|id| {
                let r = &self.reqs[id];
                !plan.has(*id)
                    && r.seq.pending() == 1
                    && r.activations.is_empty()
                    && class.is_none_or(|c| c == r.class)
            })
            .take(room)
            .collect();
        // As `decode_rows` limits each row: the rows and checking sequences left, a recurrent
        // model's checks within its free spares.
        let rows = plan.guess_room - plan.guessed;
        let mut seqs = self.guess_chats.saturating_sub(plan.prefill.len());
        if self.state_slots > 0
            && let Some(free) = self.check_spares
        {
            seqs = seqs.min(free.saturating_sub(plan.prefill.len()));
        }
        let mut cands = Vec::new();
        for id in ids {
            match self.barred(id, if seqs == 0 { 0 } else { rows }, plan) {
                Ok(max) => cands.push((id, max, self.reqs[&id].hits.acceptance())),
                Err(why) => {
                    self.pooled.insert(id, Pooled::barred(why));
                }
            }
        }
        if cands.is_empty() {
            return;
        }
        // Before the drafts: the guesses each sequence asks for, none where it should not draft.
        let drafts = match d.as_deref() {
            None => Drafts::Spent,
            Some(d) if d.pass_per_guess() => Drafts::Guess,
            Some(_) => Drafts::Sequence,
        };
        let forced = forced_guesses();
        let mut want: Vec<usize> = if forced > 0 {
            let (mut rows, mut seqs) = (rows, seqs);
            (cands.iter())
                .map(|&(_, max, _)| {
                    let k = forced.min(max).min(rows) * usize::from(seqs > 0);
                    rows -= k;
                    seqs -= usize::from(k > 0);
                    k
                })
                .collect()
        } else {
            let mut guesses = Vec::new();
            for (seq, &(_, max, a)) in cands.iter().enumerate() {
                let path = (1..=max).scan(1.0, |p, depth| {
                    *p *= a;
                    Some(Row { seq, depth, p: *p })
                });
                guesses.extend(path);
            }
            let budget = Budget { rows, seqs, drafts };
            let (n, g) = (plan.decoding, plan.guessed);
            (self.costs).buy(
                n,
                g,
                plan.gain,
                &mut guesses,
                cands.len(),
                budget,
                plan.explore,
            )
        };
        if forced == 0 && draft_always() {
            at_least_one(&mut want, rows, seqs);
        }
        // The probe, as in `guess`, where the pool left its sequence plain and room for it, and
        // a sure guesser's rows would pay, its draft included.
        let top = plan.decoding.next_power_of_two();
        let probe = (cands.iter())
            .position(|c| plan.probe == Some(c.0))
            .filter(|&i| forced == 0 && want[i] == 0)
            .filter(|_| {
                let (planned, checking) =
                    (want.iter().sum::<usize>(), want.iter().filter(|&&k| k > 0));
                planned < rows && checking.count() < seqs
            })
            .filter(|&i| {
                let sure = (1..=cands[i].1).map(|depth| Row {
                    seq: 0,
                    depth,
                    p: PROBE_TOP.powi(depth as i32),
                });
                let budget = Budget {
                    rows,
                    seqs: 1,
                    drafts,
                };
                let (g, gain) = (plan.guessed, plan.gain);
                let k = (self.costs).buy(
                    top,
                    g,
                    gain,
                    &mut sure.collect::<Vec<_>>(),
                    1,
                    budget,
                    false,
                );
                k[0] > 0
            });
        // The draft model's asks in one pass ([`Drafter::draft_ahead`]), each as `propose` asks it
        // below: a scoring drafter for all `max`. A hybrid's lookups go first one by one, and so do
        // those of a chat whose context began late.
        let drafting = |i: &usize| want[*i] > 0 || probe == Some(*i);
        if let Some(d) = d.as_deref_mut()
            && hybrid() == 0
        {
            let started = std::time::Instant::now();
            let asks: Vec<_> = (0..cands.len())
                .filter(|i| drafting(i) && !d.began_late(cands[*i].0))
                .map(|i| {
                    let (id, max, _) = cands[i];
                    let n = if by_confidence() { max } else { want[i].max(1) };
                    (id, &self.reqs[&id].seq.tokens[..], n)
                })
                .collect();
            d.draft_ahead(&asks);
            plan.draft_ns += started.elapsed().as_nanos() as u64;
        }
        let mut drafts = Vec::with_capacity(cands.len());
        for (i, &(id, max, _)) in cands.iter().enumerate() {
            if !drafting(&i) {
                drafts.push(None);
                continue;
            }
            let got = self.propose(id, want[i].max(1), max, plan, d.as_deref_mut());
            let conf = &self.draft_conf[..got.min(self.draft_conf.len())];
            drafts.push(Some((self.draft[..got].to_vec(), conf.to_vec())));
        }
        // After them: the forced counts and the probe's one guess stand, and one pool of the
        // rest buys rows on the step's cost alone.
        let mut k: Vec<usize> = (drafts.iter().zip(&want))
            .map(|(dr, &w)| dr.as_ref().map_or(0, |(g, _)| g.len().min(w)))
            .collect();
        if forced == 0 {
            let (mut guessed, mut gain, mut seqs) = (plan.guessed, plan.gain, seqs);
            if let Some(i) = probe {
                k[i] = drafts[i].as_ref().map_or(0, |(g, _)| g.len().min(1));
                guessed += k[i];
                gain += expected(cands[i].2, k[i]) - 1.0;
                seqs -= usize::from(k[i] > 0);
            }
            let mut guesses = Vec::new();
            for (seq, dr) in drafts.iter().enumerate() {
                let Some((g, conf)) = dr.as_ref().filter(|_| probe != Some(seq)) else {
                    continue;
                };
                let (a, f) = (cands[seq].2, self.reqs[&cands[seq].0].hits.calibration());
                // A scored draft's every guess; an unscored one's up to what it asked for.
                let n = match conf.is_empty() {
                    true => g.len().min(want[seq]),
                    false => g.len(),
                };
                let path = (0..n).scan(1.0, |p, i| {
                    *p *= match conf.get(i) {
                        Some(&c) => (f64::from(c).clamp(0.0, 1.0) * f).min(1.0),
                        None => a,
                    };
                    Some(Row {
                        seq,
                        depth: i + 1,
                        p: *p,
                    })
                });
                guesses.extend(path);
            }
            let budget = Budget {
                rows: rows - (guessed - plan.guessed),
                seqs,
                drafts: Drafts::Spent,
            };
            let n = plan.decoding;
            let bought = (self.costs).buy(
                n,
                guessed,
                gain,
                &mut guesses,
                k.len(),
                budget,
                plan.explore,
            );
            for (i, b) in bought.into_iter().enumerate() {
                if probe != Some(i) {
                    k[i] = b;
                }
            }
        }
        for (i, dr) in drafts.into_iter().enumerate() {
            let (id, _, a) = cands[i];
            let (draft, conf) = dr.unwrap_or_default();
            let why = match draft.is_empty() && (want[i] > 0 || probe == Some(i)) {
                true => Unguessed::Drafted,
                false => Unguessed::Price,
            };
            let p = Pooled {
                k: k[i],
                why,
                a,
                draft,
                conf,
                barred: false,
            };
            self.pooled.insert(id, p);
        }
    }

    /// [`Self::guess`] for a pooled step: the check [`Self::pool`] planned for decoding request
    /// `id`, within `room`.
    fn pooled_guess(&mut self, id: u64, room: usize, plan: &mut StepPlan) -> usize {
        let Some(p) = self.pooled.remove(&id) else {
            let why = match plan.guess_room {
                0 => plan.unroomed,
                _ => Unguessed::Room,
            };
            self.tot.unguessed[why as usize] += 1;
            return 0;
        };
        if p.barred {
            self.tot.unguessed[p.why as usize] += 1;
            return 0;
        }
        (self.draft, self.draft_conf) = (p.draft, p.conf);
        self.draft_tree.clear();
        self.draft_odds.clear();
        self.take(id, p.k.min(room), p.why, p.a, plan)
    }

    /// Lets checks be draft trees where LARCH_DRAFT_TREE asks for them, the guess pool is off and
    /// the loaded model `takes` them. Sampled requests then draw by keyed noise.
    pub(crate) fn allow_trees(&mut self, takes: bool) {
        self.trees = tree_checks() && !self.pool_guesses && takes;
    }

    /// A model refused request `id`'s check: it runs as the decode row it would have been, and the
    /// round kept nothing, so a sequence that keeps finding no room backs off like one that misses.
    pub(crate) fn uncheck(&mut self, plan: &mut StepPlan, id: u64) {
        let r = self.reqs.get_mut(&id).expect("request");
        plan.guessed -= r.guesses;
        if plan.guessed == 0 {
            // No check is left beside the prompt chunks: a plain prompt step.
            plan.prompts = 0;
        }
        r.hits.refused(r.guesses as u32, 0);
        r.unguess();
        for b in r.seq.blocks.drain(blocks_for(r.seq.n_kv + 1)..) {
            self.blocks.release(b);
        }
        plan.prefill.retain(|p| p.0 != id);
        // In seat order, where `decode_rows` would have put it.
        let seat = |x: &u64| self.running.iter().position(|r| r == x);
        let at = plan
            .decode
            .iter()
            .take_while(|d| seat(d) < seat(&id))
            .count();
        plan.decode.insert(at, id);
        self.checkable.get_or_insert(false);
    }

    /// With guesses, puts the step's check chunks before its prompt chunks (prefill first plans the
    /// prompts first), each group in its order, and counts the prompt chunks ([`StepPlan::prompts`]):
    /// the model routes a check step's prompt chunks after its checks ([`Self::guess_in_prompt`]).
    fn order_checks(&mut self, plan: &mut StepPlan) {
        plan.prompts = 0;
        if plan.guessed == 0 {
            return;
        }
        plan.prefill.sort_by_key(|p| self.reqs[&p.0].guesses == 0);
        plan.prompts = (plan.prefill.iter())
            .filter(|p| self.reqs[&p.0].guesses == 0)
            .count();
        #[cfg(test)]
        {
            self.mixed_steps += usize::from(plan.prompts > 0);
        }
    }

    /// Continues chunked prompts, then starts waiting requests, oldest first, within the token budget.
    /// A chunk short of blocks waits, and nothing behind it jumps the queue; if nothing else would
    /// run, running sequences newer than it are preempted so the oldest prompt goes on. With a
    /// background request admitted, the foreground chunks and starts go first, then the background
    /// ones; a foreground start that waits holds back the background starts, not their chunks.
    fn prefill(&mut self, lim: &Limits, plan: &mut StepPlan, now: u64) {
        // A check step feeds no prompt (see `guess_room`, which plans none while one waits), unless
        // [`Self::guess_in_prompt`]: its chunks then take what the checks leave of the budget.
        if plan.guessed > 0 && !self.guess_in_prompt {
            return;
        }
        // Checks beside the chunks ([`Self::guess_in_prompt`]) take their rows past one a chat from
        // it, so the step's rows stay within what a step of plain decode rows and chunks reaches.
        let mut budget = lim.prefill_chunk_tokens;
        if lim.policy == Policy::Balanced {
            let checked: usize = plan.checks().iter().map(|p| p.2).sum();
            budget = budget.saturating_sub(plan.decode.len() + checked);
        } else {
            budget = budget.saturating_sub(plan.guessed);
        }
        // Every seat has at most one logits row unless observed; an observed chunk of `len` has up
        // to `len`, so its extra rows come out of what `logit_rows` holds beyond one a seat, as a
        // check's guessed rows do.
        let mut extra = lim
            .logit_rows
            .saturating_sub(lim.max_batch_seqs + plan.guessed);
        if self.background == 0 {
            if self.chunks(plan, None, (&mut budget, &mut extra)) {
                self.starts(lim, plan, now, None, (&mut budget, &mut extra));
            }
            return;
        }
        let (fg, bg) = (Some(Class::Foreground), Some(Class::Background));
        if !self.chunks(plan, fg, (&mut budget, &mut extra)) {
            return;
        }
        let started = self.starts(lim, plan, now, fg, (&mut budget, &mut extra));
        if self.chunks(plan, bg, (&mut budget, &mut extra)) && started {
            self.starts(lim, plan, now, bg, (&mut budget, &mut extra));
        }
    }

    /// The most tokens of a chunk `id` takes this step: a pin read's is cut or held while pacing
    /// ([`Self::pin_piece`]); every other request's is not.
    fn piece(&self, id: u64) -> usize {
        if self.reqs[&id].reads_pin {
            self.pin_piece
        } else {
            usize::MAX
        }
    }

    /// Continues the chunked prompts of `class` (None: any) within the token budget and the extra
    /// logits rows; false when one waits for blocks.
    fn chunks(
        &mut self,
        plan: &mut StepPlan,
        class: Option<Class>,
        (budget, extra): (&mut usize, &mut usize),
    ) -> bool {
        let mut i = 0;
        while let Some(&id) = self.running.get(i) {
            if *budget == 0 {
                return true;
            }
            i += 1;
            let (n_kv, pending) = (self.reqs[&id].seq.n_kv, self.reqs[&id].seq.pending());
            // An activations request prefills its one-token remainder too (see `decode`). A
            // check is planned already.
            if pending == 0
                || self.reqs[&id].guesses > 0
                || (pending == 1 && (self.tapping == 0 || self.reqs[&id].activations.is_empty()))
                || class.is_some_and(|c| c != self.reqs[&id].class)
                || self.piece(id) == 0
            {
                continue;
            }
            let observe = self.reqs[&id].observe;
            let len = pending
                .min(*budget)
                .min(self.piece(id))
                .min(if observe {
                    (*extra + 1).min(OBSERVE_CHUNK)
                } else {
                    usize::MAX
                })
                .min(self.reqs[&id].to_snapshot(n_kv, self.row_snapshots, self.cut_room(0, 0)));
            // Another request shares (or is about to join) the step: it waits for one tile, not
            // an image. Zero: this one's image waits for the next step.
            let len = self.image_chunk(id, n_kv, len);
            if len == 0 {
                continue;
            }
            let mut fits = self.grow(id, n_kv + len, &mut plan.n_reclaimed);
            while !fits && plan.is_empty() {
                let at = self.running.iter().position(|&x| x == id).expect("running");
                let Some(victim) = self.victim(class, &self.running[at + 1..]) else {
                    break;
                };
                // An older victim moves this row, and the ones after it, one seat down.
                i -= usize::from(self.running[..at].contains(&victim));
                self.preempt(victim, plan, true);
                plan.preempted_for_blocks += 1;
                fits = self.grow(id, n_kv + len, &mut plan.n_reclaimed);
            }
            if !fits {
                if plan.is_empty() {
                    self.stalled = Some(id);
                }
                plan.denied.get_or_insert(Denied::Kv);
                return false;
            }
            plan.prefill.push((id, n_kv, len));
            self.claim_cut(id, n_kv, len);
            self.planned_chunk(id, n_kv, len);
            *budget -= len;
            if observe {
                *extra -= len - 1;
            }
        }
        true
    }

    /// Starts waiting requests of `class` (None: any), in queue order, on free seats of the running
    /// set (4.5: max_batch_seqs bounds it); false when the first of them waits.
    fn starts(
        &mut self,
        lim: &Limits,
        plan: &mut StepPlan,
        now: u64,
        class: Option<Class>,
        (budget, extra): (&mut usize, &mut usize),
    ) -> bool {
        self.prefetch_states(lim.max_batch_seqs);
        while *budget > 0 && self.running.len() < lim.max_batch_seqs {
            let reqs = &self.reqs;
            let Some(at) = self.waiting.iter().position(|id| {
                class.is_none_or(|c| c == reqs[id].class)
                    && !(self.hold && reqs[id].version.is_none())
                    && self.piece(*id) > 0
            }) else {
                return true;
            };
            let id = self.waiting[at];
            // A parked state this step copies to host memory loads on the next one.
            let session = self.reqs[&id].session;
            if (self.parked.get(&session))
                .is_some_and(|p| p.host.as_ref().is_some_and(|h| h.is_empty()))
            {
                return false;
            }
            // KV and a state moved out of the pool come back first, so the start below reuses them.
            // A resume at its checkpoint drops the parked end state, so that state's file is not
            // read first.
            self.resume_at_cut(id);
            self.unspill_state(id, &mut plan.n_reclaimed);
            if !self.unspill_kv(id, &mut plan.n_reclaimed) {
                self.start_stall = Some((id, self.left));
                return false;
            }
            // An activations request waits for a tap seat, and nothing behind it jumps the queue.
            if self.tapping > TAP_SEATS && !self.reqs[&id].activations.is_empty() {
                let seated = self.running.iter();
                if seated
                    .filter(|r| !self.reqs[r].activations.is_empty())
                    .count()
                    >= TAP_SEATS
                {
                    plan.denied.get_or_insert(Denied::Other);
                    return false;
                }
            }
            let observe = self.reqs[&id].observe;
            let most = (*budget)
                .min(if observe {
                    (*extra + 1).min(OBSERVE_CHUNK)
                } else {
                    usize::MAX
                })
                .min(self.piece(id));
            let (start, len) = match self.start(id, most, lim, &mut plan.n_reclaimed) {
                Ok(fit) => fit,
                Err(denied) => {
                    if denied == Denied::Kv {
                        self.start_stall = Some((id, self.left));
                    }
                    plan.denied.get_or_insert(denied);
                    return false;
                }
            };
            self.start_stall = None;
            if observe {
                *extra -= len - 1;
            }
            self.claim_cut(id, start, len);
            self.waiting.remove(at);
            self.running.push(id);
            if self.state_slots > 0 {
                // The parked state it took over, in its slot or in host memory; a start at 0
                // resets it.
                let seq = &mut self.reqs.get_mut(&id).expect("request").seq;
                let held = seq.state.take();
                let host = seq.host.take().filter(|_| start > 0);
                let slot = (held.or_else(|| self.take_slot(plan)))
                    .unwrap_or_else(|| self.steal_snapshot());
                let r = self.reqs.get_mut(&id).expect("request");
                r.state_slot = Some(slot);
                if let Some(state) = host {
                    plan.loads.push((slot, Checkpoint::Ram(state)));
                } else if held.is_none() && start > 0 {
                    // A start past 0 with no parked state starts at a checkpoint.
                    let block = r.seq.blocks[start / BLOCK_TOKENS - 1];
                    let state = self.prefix.checkpoint(block).expect("fit found it");
                    plan.loads.push((slot, state));
                }
            }
            let r = self.reqs.get_mut(&id).expect("request");
            if r.t_admit == 0 {
                r.t_admit = now.max(1);
                self.tot.queue_ns += r.t_admit.saturating_sub(r.t_submit);
                self.tot.queued += 1;
                self.tot.prompt_tokens += r.prompt_len as u64;
            }
            r.snapshot(self.arm, true);
            // A parked session's one-token remainder (a resumed prefix, one token left to feed) joins
            // the decode batch instead of a one-token prefill (#64). A fresh one-token prompt still
            // prefills, and so does every remainder while a background budget below the whole batch
            // applies, so that `decode` alone counts the rows beside a foreground row.
            if start > 0
                && r.seq.pending() == 1
                && r.activations.is_empty()
                && (self.background == 0 || self.background_rows == BACKGROUND_ROWS)
            {
                plan.decode.push(id);
            } else {
                plan.prefill.push((id, start, len));
                self.planned_chunk(id, start, len);
            }
            *budget -= len;
        }
        true
    }

    /// Gives a queued request blocks for its first chunk, or leaves everything as it was: the head of
    /// the queue, or with a background request admitted the first of its class (see `starts`).
    ///
    /// The request takes over its session's parked sequence and keeps the longest common token prefix,
    /// bounded by the KV that exists and leaving one token to compute (9.3 step 2). The match is
    /// computed first and committed only once the chunk fits, so a request that waits leaves the
    /// parked sequence whole and reclaimable. A new start may not push the live (unparked) blocks over
    /// `kv_preempt_watermark`, which keeps headroom for the running sequences to grow; with nothing
    /// running it starts anyway. Under `prefill_first` it also leaves the blocks this step's decode
    /// rows still need.
    fn start(
        &mut self,
        id: u64,
        budget: usize,
        lim: &Limits,
        reclaimed: &mut u32,
    ) -> Result<(usize, usize), Denied> {
        let Fit {
            global,
            reuse,
            retained,
            len,
            save_at,
            save_by,
            cut_save,
            marks,
            indexed,
        } = loop {
            match self.fit(id, budget, lim) {
                Ok(fit) => break fit,
                // Short of blocks that pins hold: a pin gives way before the request waits for them.
                Err(Some(true)) if !self.reqs[&id].reads_pin && self.unpin_oldest() => {}
                Err(Some(_)) => return Err(Denied::Kv),
                Err(None) => return Err(Denied::Other),
            }
        };
        let r = &self.reqs[&id];
        let first = r.t_admit == 0;
        let turn = (first && r.session != 0).then(|| self.reuse(r, global, reuse, indexed));
        // Commit only after both capacity checks succeed. Pin lookup blocks before reclaiming.
        let r = self.reqs.get_mut(&id).expect("request");
        if global {
            for &block in &retained {
                self.blocks.retain(block);
            }
            self.prefix.touch(&retained);
            r.seq.blocks = retained;
            r.seq.n_kv = reuse;
            if let Some(mut p) = self.parked.remove(&r.session) {
                free(&mut self.blocks, &mut p);
                self.free_slots.extend(p.state);
            }
        } else if let Some(mut p) = self.parked.remove(&r.session) {
            truncate(&mut self.blocks, &mut p, reuse);
            p.tokens = std::mem::take(&mut r.seq.tokens);
            r.seq = p;
        }
        r.seq.generation = self.generation;
        r.version = Some(r.version.unwrap_or(self.version));
        r.seq.namespace = (r.namespace, r.version.unwrap_or(self.version));
        if let Some(turn) = turn {
            r.reuse = turn;
        }
        r.seq.note = Note {
            turn: r.reuse.turn,
            ..Note::default()
        };
        if r.t_admit == 0 || std::mem::take(&mut r.recredit) {
            r.cached = reuse;
            self.reused_prompt_tokens += reuse as u64;
        }
        if r.t_admit == 0 {
            if self.prefix.capacity() > 0
                && r.prefix_cache
                && !r.observe
                && (r.session == 0 || r.keep_kv)
            {
                self.cache_lookups += 1;
            }
            if global {
                self.cache_hits += 1;
            }
        }
        r.save_at = save_at;
        r.save_by = save_by;
        r.cut_save = cut_save;
        if cut_save {
            // It parks the state at its turn's end: no snapshot, no chunk cut at the history end.
            r.history_end = 0;
        }
        r.pin_mark = marks;
        let session = r.session;
        if turn.is_some() {
            self.unforget(session);
        }
        assert!(
            self.grow(id, reuse + len, reclaimed),
            "checked before acquisition"
        );
        Ok((reuse, len))
    }

    /// Where waiting request `id` would start, and what it reuses to: its session's parked sequence,
    /// or the shared cache's blocks when those reach further. Changes nothing.
    fn matched(&self, id: u64) -> Match {
        let r = &self.reqs[&id];
        let prompt = &r.seq.tokens;
        let parked = self.parked.get(&r.session);
        let session_reuse = parked.map_or(0, |p| {
            // KV out of the pool counts once it is back ([`Self::unspill_kv`]).
            if p.generation != self.generation || p.namespace != self.ns(r) || p.kv.is_some() {
                return 0;
            }
            let lcp = p
                .tokens
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count();
            private_reuse(&self.blocks, p, lcp.min(p.n_kv).min(prompt.len() - 1))
        });
        // Initial same-session observation deliberately observes only the residual positions;
        // global adoption is disabled for observation, which must never skip required positions.
        let session_reuse = if r.observe && r.t_admit != 0 {
            session_reuse.min(r.next_obs)
        } else {
            session_reuse
        };
        // A recurrent state stands at the parked sequence's end: all of it or none.
        let session_reuse = match parked {
            Some(p) if p.stateful() && session_reuse < p.n_kv => 0,
            _ => session_reuse,
        };
        let mut chain = if self.eligible(r) {
            self.prefix.lookup(self.ns(r), prompt)
        } else {
            Vec::new()
        };
        let indexed = chain.len() * BLOCK_TOKENS;
        // A recurrent state stands where a checkpoint holds it, and a whole parked one goes first.
        if self.state_slots > 0 {
            chain.truncate(match session_reuse {
                0 => self.prefix.checkpointed(&chain),
                _ => 0,
            });
        }
        let global = chain.len() * BLOCK_TOKENS > session_reuse;
        let reuse = if global {
            chain.len() * BLOCK_TOKENS
        } else {
            session_reuse
        };
        Match {
            global,
            reuse,
            session_reuse,
            chain,
            indexed,
        }
    }

    /// The match [`Self::start`] would commit for request `id`, and the chunk of at most `budget`
    /// tokens it would get, or `Err` when that chunk does not fit (see `start`): None when an
    /// image waits for its tile, else short of blocks, true when pins going cold would make the
    /// room. Changes nothing.
    fn fit(&self, id: u64, budget: usize, lim: &Limits) -> Result<Fit, Option<bool>> {
        let r = &self.reqs[&id];
        let prompt = &r.seq.tokens;
        let parked = self.parked.get(&r.session);
        let Match {
            global,
            reuse,
            session_reuse,
            chain,
            indexed,
        } = self.matched(id);
        let retained: Vec<_> = if global {
            chain
        } else {
            self.parked
                .get(&r.session)
                .map_or(Vec::new(), |p| p.blocks[..blocks_for(reuse)].to_vec())
        };
        // A hybrid saves where the chain it found outran its checkpoints, and by where its own
        // repeat can look up to.
        let publishable = r.publishable();
        // A pinned document's read saves at its last whole block, even one that ends the prompt: a
        // question after it repeats the whole chain, which `lookup` bounds by its own last token.
        let pin = self.prefix.is_pin(r.namespace, prompt);
        // A conversation's turn that parks nothing saves by its history end (`Req::save_end`).
        let last = match (pin, r.save_end) {
            (true, _) => prompt.len(),
            (false, 0) => prompt.len() - 1,
            (false, end) => end.min(prompt.len() - 1),
        };
        // On a block boundary it saves one block earlier too: its own repeat looks up only that far,
        // and would find no checkpoint and read the document again.
        let before_end = match pin && prompt.len().is_multiple_of(BLOCK_TOKENS) {
            true => prompt.len() - BLOCK_TOKENS,
            false => 0,
        };
        let marks = if pin && self.state_slots > 0 && self.eligible(r) {
            self.pin_mark
        } else {
            0
        };
        let [save_at, save_by] = match self.state_slots > 0 && self.eligible(r) {
            true => [
                indexed.max(before_end),
                publishable.min(last) / BLOCK_TOKENS * BLOCK_TOKENS,
            ]
            .map(|at| {
                if at > reuse && at <= publishable {
                    at
                } else {
                    0
                }
            }),
            false => [0; 2],
        };
        // A kept turn whose snapshot may find no free slot, once its own start has taken one, saves
        // a checkpoint by its history end. The other running turns' snapshots still to come and
        // the starts queued behind it take free slots first, or a start takes a snapshot's
        // (`steal_snapshot`): at 8 agents on the M5's q36 load, one slot each, a turn that started
        // with two free found none by its history end, or lost its snapshot, 23 of 53 times.
        let pending = (self.running.iter())
            .filter(|&&o| o != id && self.reqs[&o].history_end > 0 && self.reqs[&o].snap.is_none())
            .count()
            + self.waiting.len().saturating_sub(1);
        // Its own checkpoint stands by its history end, not past it: past it lies the reply the next
        // prompt carries re-rendered, where the next turn's history may differ and miss it.
        let by_end = save_by.min(r.history_end / BLOCK_TOKENS * BLOCK_TOKENS);
        let cut_save = r.parks_as() != 0
            && r.history_end > 0
            && by_end > reuse
            && self.free_slots.len() < 2 + pending;
        let save_by = if cut_save { by_end } else { save_by };
        // With row snapshots a cut save is a row of the chunk too ([`Self::snapshots`]).
        // Only where a slot is free to hold it: else (one seat, every slot a session's) the chunk
        // still ends there, so the checkpoint is never missed.
        // Its start takes a free slot of its own unless it goes on in its parked state's.
        let own = match parked {
            Some(p) if !global && session_reuse > 0 && p.state.is_some() => 0,
            _ => 1,
        };
        let row_cut = self.row_snapshots && self.cut_room(own, r.session);
        let cut_by = if r.parks_as() == 0 || (cut_save && !row_cut) {
            save_by
        } else {
            0
        };
        // Alone, a request reads its images in whole chunks (fewer, larger steps); beside running
        // requests, a chunk ends where a tile does, so they wait for one tile (`image_chunk`).
        let len = (prompt.len() - reuse).min(budget).min(to_stop(
            [
                save_at,
                cut_by,
                // With row snapshots the history end is a row of the chunk, not its end.
                if cut_save || self.row_snapshots {
                    0
                } else {
                    r.history_end
                },
                next_mark(marks, reuse),
            ],
            reuse,
        ));
        let len = self.image_chunk(id, reuse, len);
        if len == 0 {
            return Err(None);
        }
        let need = blocks_for(reuse + len).saturating_sub(retained.len());
        // Pool blocks: a page on the SSD holds no pool memory.
        let pooled = |b: &u32| !self.blocks.is_ghost(*b);
        let live: HashSet<_> = self
            .reqs
            .values()
            .flat_map(|r| r.seq.blocks.iter().copied())
            .filter(pooled)
            .collect();
        let reserved: HashSet<_> = retained.iter().copied().collect();
        let newly_live = (retained.iter())
            .filter(|b| pooled(b) && !live.contains(b))
            .count()
            + need;
        let high = (lim.kv_preempt_watermark * self.blocks.total() as f64) as usize;
        let room = self.blocks.free.len()
            + self.reclaimable(&reserved)
            + self.start_page_room(r, global, &retained, reuse);
        // Under prefill_first the decode rows grow after the starts: a start leaves each of them its
        // next block, so `decode` never takes back a start (#196). The scan runs only past a
        // conservative bound (every running row needing a block), so it also runs on some steps
        // where every row fits; `scheduler_pressure_workload` measures it.
        // A foreground start leaves blocks to foreground rows only: background rows yield to it.
        let decoding = if lim.policy == Policy::PrefillFirst && need + self.running.len() > room {
            let fg = self.background > 0 && r.class == Class::Foreground;
            let rows = self.running.iter().map(|q| &self.reqs[q]);
            rows.filter(|q| !fg || q.class == Class::Foreground)
                .filter(|q| q.seq.pending() == 1 && blocks_for(q.seq.n_kv + 1) > q.seq.blocks.len())
                .count()
        } else {
            0
        };
        if need > room {
            // True when pins going cold would make the room ([`Self::start`]).
            let with_pins = self.blocks.free.len() + self.reclaimable_with(&reserved, true);
            return Err(Some(need <= with_pins));
        }
        if need + decoding > room || (!self.running.is_empty() && live.len() + newly_live > high) {
            return Err(Some(false));
        }
        Ok(Fit {
            global,
            reuse,
            retained,
            len,
            save_at,
            save_by,
            cut_save,
            marks,
            indexed,
        })
    }

    /// What session turn `r` matches before its first start commits `cached` tokens of reuse,
    /// from the shared cache when `global`: S03's counts, with `cached <= available <= lcp`, and
    /// `available <= parked` when the parked KV bounds it.
    fn reuse(&self, r: &Req, global: bool, cached: usize, indexed: usize) -> Reuse {
        let prompt = &r.seq.tokens;
        let p = self.parked.get(&r.session);
        let note = p.map(|p| &p.note).or_else(|| self.gone.get(&r.session));
        let fed = p.map_or(&[][..], |p| &p.tokens);
        let tail = note.map_or(&[][..], |n| &n.tail);
        let lcp = fed
            .iter()
            .chain(tail)
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let parked = p.map_or(0, |p| p.n_kv);
        let valid = p.is_some_and(|p| p.generation == self.generation && p.namespace == self.ns(r));
        let available = match (global, valid) {
            // A hybrid's chain past its last checkpoint was there, but not reusable.
            (true, _) => indexed.max(cached),
            (false, true) => lcp.min(parked).min(prompt.len() - 1),
            (false, false) => 0,
        };
        let miss = match (p, note) {
            (None, None) => ReuseMiss::FirstTurn,
            // The lost KV would have reused nothing (submit refuses an empty prompt).
            (None, Some(n)) if lcp == 0 && !n.tail.is_empty() => ReuseMiss::PrefixDiverged,
            (None, Some(n)) => n.miss.unwrap_or(ReuseMiss::Reset),
            (Some(p), _) if p.generation != self.generation => ReuseMiss::Reloaded,
            // A new cache namespace is the caller's choice, like a reset; so is a new version.
            (Some(p), _) if p.namespace != self.ns(r) => ReuseMiss::Reset,
            // Only a reclaim leaves history past the parked KV.
            (Some(p), _) if lcp > parked => p.note.miss.unwrap_or(ReuseMiss::Reclaimed),
            _ if lcp < (fed.len() + tail.len()).min(prompt.len()) => ReuseMiss::PrefixDiverged,
            _ if cached < available => ReuseMiss::MatchFailure,
            _ => ReuseMiss::None,
        };
        Reuse {
            turn: self.last_turn(r.session) + 1,
            lcp: if global { lcp.max(cached) } else { lcp },
            parked,
            available,
            prior: !global && p.is_some(),
            miss,
            reclaim: note.map_or(0, |n| n.reclaim),
        }
    }

    /// The step's logits rows, in batch order: every decode row, the last row of each prefill chunk
    /// that reaches the end of its tokens (unless an activations request's, which samples nothing),
    /// and every unreported row of an observed request.
    pub(crate) fn logits(&self, plan: &StepPlan, out: &mut Vec<Logit>) {
        let observed = |r: &Req, pos: usize| r.observe && pos >= r.next_obs;
        out.clear();
        out.extend(plan.decode.iter().enumerate().map(|(row, &id)| {
            let pos = self.reqs[&id].seq.n_kv;
            let observe = observed(&self.reqs[&id], pos);
            Logit {
                id,
                row,
                pos,
                observe,
                sample: true,
            }
        }));
        let mut row = plan.decode.len();
        for &(id, start, len) in &plan.prefill {
            let r = &self.reqs[&id];
            let last = start + len - 1;
            let ends = last + 1 == r.seq.tokens.len();
            // Only an observed request or a check has rows before `last`; a check samples them all.
            let first = if r.observe {
                start.max(r.next_obs).min(last)
            } else if r.guesses > 0 {
                start
            } else {
                last
            };
            for pos in first..=last {
                let sample = ends && (pos == last || r.guesses > 0) && r.activations.is_empty();
                let observe = observed(r, pos);
                if observe || sample {
                    out.push(Logit {
                        id,
                        row: row + pos - start,
                        pos,
                        observe,
                        sample,
                    });
                }
            }
            row += len;
        }
    }

    /// Records what the step fed and appends the sampled tokens (one per sampling [`Self::logits`] row,
    /// except that a check emits only its kept guesses and the token after them), streaming each and
    /// ending requests on a stop token or `max_tokens`. A check keeps the KV of its rows up to its
    /// last kept guess; the rejected rows' KV is past `n_kv`, as if never written.
    pub(crate) fn complete(
        &mut self,
        plan: &StepPlan,
        sampled: impl IntoIterator<Item = (u64, SampledToken)>,
        now: u64,
    ) {
        let sampled: Vec<_> = sampled.into_iter().collect();
        self.parked_now.clear();
        // Cut saves taken by a row snapshot, for the engine to copy out with the others.
        for &(id, slot, n) in &plan.row_cuts {
            self.cut_saves.push((slot, id, n));
        }
        // The board's free labels: every host draft of the step, checked or not, by what the step
        // committed of its request.
        let ids = plan.decode.iter().chain(plan.prefill.iter().map(|p| &p.0));
        for id in ids {
            let Some(r) = self.reqs.get_mut(id) else {
                continue;
            };
            if r.host.source.is_some() {
                let committed: Vec<u32> = (sampled.iter())
                    .filter(|s| s.0 == *id)
                    .map(|s| s.1.id)
                    .collect();
                let b = usize::from(r.sampling.temperature > 0.0);
                self.boards[b].label(&r.host, &committed);
                r.host.source = None;
            }
        }
        let mut checked = Vec::new();
        for &(id, start, _) in &plan.prefill {
            let r = self.reqs.get_mut(&id).expect("request");
            if r.guesses == 0 {
                continue;
            }
            checked.push(id);
            let emitted = sampled.iter().filter(|s| s.0 == id).map(|s| s.1.id);
            let fed = emitted.clone().count();
            // A tree keeps the rows its walk took; it could have kept as many as it is deep.
            let (tried, kept) = match r.tree.is_empty() {
                true => {
                    let kept = (emitted.zip(&r.seq.tokens[start + 1..]))
                        .take_while(|(t, g)| t == *g)
                        .count();
                    (r.guesses, kept)
                }
                false => {
                    if r.tree_odds.len() == r.guesses {
                        let guesses = &r.seq.tokens[start + 1..][..r.guesses];
                        let picked: Vec<u32> = emitted.collect();
                        let odds = &r.tree_odds;
                        let labels = tree_labels(guesses, &r.tree, odds, &r.path, &picked);
                        let sampled = usize::from(r.sampling.temperature > 0.0);
                        self.odds[sampled].observe(labels);
                    }
                    self.tot.tree_rounds += 1;
                    let off = r.path.iter().enumerate().any(|(i, &t)| t as usize != i);
                    self.tot.off_path += u64::from(off);
                    (tree_depth(&r.tree), r.path.len().saturating_sub(1))
                }
            };
            r.path.clear();
            // A host draft's rounds are the board's labels, not the draft model's acceptance.
            let host = std::mem::take(&mut r.host_check);
            self.tot.host_rounds += u64::from(host);
            if !host {
                r.hits.round(tried as u32, kept as u32);
                r.hits.scored(&r.conf[..r.conf.len().min(kept + 1)]);
                self.accept.round(tried as u32, kept as u32);
            }
            self.tot.guess_rounds += 1;
            self.tot.guesses_tried += tried as u64;
            self.tot.guesses_kept += kept as u64;
            r.unguess();
            // Rows 0..fed hold the last token and the kept guesses (the last emitted token is
            // never fed, as after a decode row).
            r.seq.n_kv = start + fed;
            self.blocks.completed(&r.seq, start, r.seq.n_kv);
            for b in r.seq.blocks.drain(blocks_for(r.seq.n_kv)..) {
                self.blocks.release(b);
            }
        }
        for &id in &plan.decode {
            let r = &self.reqs[&id];
            self.computed_prompt_tokens += u64::from(r.seq.n_kv < r.prompt_len);
            self.tot.recomputed_tokens += u64::from(r.seq.n_kv < r.redo);
            self.blocks.completed(&r.seq, r.seq.n_kv, r.seq.n_kv + 1);
            self.reqs.get_mut(&id).expect("request").seq.n_kv += 1;
        }
        for &(id, start, len) in plan.prefill.iter().filter(|p| !checked.contains(&p.0)) {
            self.computed_prompt_tokens += ((start + len).min(self.reqs[&id].prompt_len)
                - start.min(self.reqs[&id].prompt_len))
                as u64;
            self.tot.recomputed_tokens +=
                (start + len).min(self.reqs[&id].redo).saturating_sub(start) as u64;
            self.blocks
                .completed(&self.reqs[&id].seq, start, start + len);
            let r = self.reqs.get_mut(&id).expect("request");
            r.seq.n_kv = start + len;
            // One per chunk, cumulative; a recomputed chunk after a preemption reports nothing.
            let done = (start + len).min(r.prompt_len);
            if r.progress && !r.observe && done > r.redo {
                let total = r.prompt_len as u32;
                let event = EngineEvent::Prefilled {
                    done: done as u32,
                    total,
                };
                r.completion
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .token(event);
            }
        }
        for id in plan
            .decode
            .iter()
            .copied()
            .chain(plan.prefill.iter().map(|p| p.0))
        {
            let r = &self.reqs[&id];
            if r.seq.n_kv <= r.prompt_len
                && self.eligible(r)
                && r.seq.generation == self.generation
                && !r.cancel.load(Ordering::Relaxed)
            {
                let r = self.reqs.get_mut(&id).expect("request");
                // The cache shares pool blocks only: none from a page on the SSD on.
                let pooled = (r.seq.blocks.iter()).position(|&b| self.blocks.is_ghost(b));
                let n = (r.seq.n_kv.min(r.publishable()))
                    .min(pooled.map_or(usize::MAX, |i| i * BLOCK_TOKENS));
                self.prefix.publish(
                    &mut self.blocks,
                    r.seq.namespace,
                    r.session,
                    r.id,
                    &r.seq.tokens[..n],
                    &mut r.seq.blocks,
                );
                let n = r.seq.n_kv;
                // The chunk that just ended here; a decode row's is one token.
                let len = (plan.prefill.iter().find(|p| p.0 == id)).map_or(1, |p| p.2);
                let by = n.is_multiple_of(BLOCK_TOKENS) && n <= r.save_by && r.save_by - n < len;
                if let Some(slot) = r.state_slot
                    && n > 0
                    && by
                    && r.cut_save
                {
                    // Its own, whether or not the cache indexes the block.
                    self.cut_saves.push((slot, id, n));
                } else if let Some(slot) = r.state_slot
                    && n > 0
                    && (n == r.save_at || by)
                {
                    let block = r.seq.blocks[n / BLOCK_TOKENS - 1];
                    // Identical prompts in one step publish onto one block: one save.
                    if self.prefix.wants_checkpoint(block)
                        && !self.saves.iter().any(|&(_, b)| b == block)
                    {
                        self.saves.push((slot, block));
                    }
                }
                // A pin read's mark: its checkpoint stands where the last one did.
                if let Some(slot) = r.state_slot
                    && r.pin_mark > 0
                    && n.is_multiple_of(r.pin_mark)
                    && n < r.prompt_len
                {
                    let block = r.seq.blocks[n / BLOCK_TOKENS - 1];
                    if self.prefix.wants_checkpoint(block)
                        && !self.saves.iter().any(|&(_, b)| b == block)
                    {
                        self.saves.push((slot, block));
                    }
                    if let Some(old) = r.mark.replace(block) {
                        self.retire.push((block, old));
                    }
                }
            }
        }
        // An activations request ends once its prompt is fed; the engine has set its rows, its
        // first output, which its span times as a first token (no Ok span lacks one).
        let tapped = if self.tapping > 0 {
            &plan.prefill[..]
        } else {
            &[]
        };
        for &(id, ..) in tapped {
            let r = self.reqs.get_mut(&id).expect("request");
            if !r.activations.is_empty() && r.seq.pending() == 0 {
                let end = if r.untapped {
                    Err(EngineError::InvalidRequest(crate::invalid::NO_TAPS))
                } else {
                    r.t_first = now.max(1);
                    r.arm = Some(self.arm);
                    Ok(Finish::Length)
                };
                self.finish(id, end, now);
            }
        }
        for (id, t) in sampled {
            let r = self.reqs.get_mut(&id).expect("request");
            let fed = r.forced.get(r.generated as usize).copied().unwrap_or(t.id);
            r.seq.tokens.push(fed);
            r.generated += 1;
            self.tot.gen_tokens += 1;
            if r.t_first == 0 {
                r.t_first = now.max(1);
                r.arm = Some(self.arm);
            } else {
                r.max_gap = r.max_gap.max(now.saturating_sub(r.t_last));
            }
            r.t_last = now;
            let finish = if !r.ignore_eos && r.stop_tokens.contains(&t.id) {
                Some(Finish::Eos)
            } else if r.generated >= r.max_tokens {
                Some(Finish::Length)
            } else {
                None
            };
            {
                let mut completion = r.completion.lock().unwrap_or_else(|e| e.into_inner());
                completion.snapshot(r.span(Ok(Finish::None), 0), r.arm.unwrap_or(self.arm), true);
                if !r.observe {
                    completion.token(EngineEvent::Token {
                        id: t.id,
                        logprob: t.logprob,
                        top: t.top,
                    });
                }
            }
            if let Some(f) = finish {
                self.finish(id, Ok(f), now);
            }
        }
    }

    /// Stops only the matching active request; a late acknowledgement cannot touch newer KV.
    pub(crate) fn finish_stop(&mut self, id: u64, now: u64) {
        if let Some(r) = self.reqs.get(&id) {
            // A stop before any sampled token is a cancellation: there is no first token to time.
            let end = if r.cancel.load(Ordering::Relaxed) || r.generated == 0 {
                Err(EngineError::Cancelled)
            } else {
                Ok(Finish::StopSeq)
            };
            self.finish(id, end, now);
        }
    }

    /// Ends a request: Done parks its sequence when it keeps KV under a live session and was not
    /// cancelled; otherwise (and on Error) the sequence is freed.
    pub(crate) fn finish(&mut self, id: u64, end: Result<Finish, EngineError>, now: u64) {
        let mut r = self.reqs.remove(&id).expect("request");
        // One completion boundary for both global withdrawal and session parking.
        let cancelled = r.cancel.load(Ordering::Relaxed);
        if self.guess_max > 0 && r.may_draft() {
            // Retained only where the prefix cache would (it needs prefix_cache_blocks); otherwise the drafter just frees
            // the request's own automaton.
            // ponytail: a released session's earlier outputs stay until evicted (64k tokens): the
            // drafter keeps no session id per output, and forgetting needs a tag and a rebuild of
            // the namespace automaton; add both if release must withdraw drafts, not only KV.
            let keep = end.is_ok() && !cancelled && self.eligible(&r);
            let output = &r.seq.tokens[r.prompt_len.min(r.seq.tokens.len())..];
            let output = if keep { output } else { &[] };
            self.drafter.ended(id, r.seq.namespace, output);
        }
        self.running.retain(|&x| x != id);
        self.waiting.retain(|&x| x != id);
        self.left += 1;
        if end.is_err() || cancelled {
            self.prefix.cancel(id, &mut self.blocks);
        } else if (r.session == 0 || r.shares_prefix)
            && self.eligible(&r)
            && r.seq.generation == self.generation
        {
            // Only the blocks this request holds, so it adopts no chain it did not read.
            let prompt = &r.seq.tokens[..r.prompt_len.min(r.seq.tokens.len())];
            self.prefix.adopt(r.seq.namespace, prompt, &r.seq.blocks);
        }
        // n_kv 0 (preempted for recompute): parking that would free the session's parked sequence.
        let park = end.is_ok()
            && r.seq.n_kv > 0
            && r.keep_kv
            && r.session != 0
            && !cancelled
            && !self.released.contains(&r.session);
        if park {
            // A recurrent state parks with its sequence: the snapshot, the sequence cut back to it,
            // else the state at the turn's end. A state ahead of its KV would read the tokens between
            // them twice next turn, with no error: no snapshot parks where the cut falls short.
            let whole = private_reuse(&self.blocks, &r.seq, r.history_end) == r.history_end;
            if let Some(slot) = r.snap.take_if(|_| whole) {
                truncate(&mut self.blocks, &mut r.seq, r.history_end);
                r.seq.state = Some(slot);
            } else {
                r.seq.state = r.state_slot.take();
            }
            r.seq.tokens.truncate(r.seq.n_kv); // the last sampled token was never fed
            r.seq.last_used = now;
            r.seq.awaits_tools = false;
            // A later turn of the session may have started (and parked) while this one ran.
            r.seq.note.turn = r.seq.note.turn.max(self.last_turn(r.session));
            if let Some(mut old) = self.parked.remove(&r.session) {
                free(&mut self.blocks, &mut old);
                self.free_slots.extend(old.state);
            }
            if self.prefix.capacity() > 0 {
                // Sharing removes the old implicit bound on parked CPU token histories. Bound
                // their block-table references separately from unique physical KV occupancy,
                // which the pool itself bounds and demand reclaim manages: at most
                // [`park_refs_per_block`] pools' worth of references (68 bytes of host metadata
                // each), so a prefix shared by many parked conversations no longer spills or
                // drops whole conversations while their physical KV fits.
                let mut held: usize = (self.parked.values())
                    .map(|p| self.blocks.in_pool(&p.blocks))
                    .sum();
                let mine = self.blocks.in_pool(&r.seq.blocks);
                let limit = self.blocks.total().saturating_mul(self.park_refs);
                while held + mine > limit {
                    let session = (self.next_evicted(|p| !p.blocks.is_empty()))
                        .expect("one sequence fits the pool");
                    // Its KV out of the pool holds no reference: kept, not dropped.
                    let n = self.blocks.in_pool(&self.parked[&session].blocks);
                    if self.spill_kv(session) {
                        held -= n;
                        continue;
                    }
                    let mut old = self.parked.remove(&session).expect("parked");
                    held -= self.blocks.in_pool(&old.blocks);
                    free(&mut self.blocks, &mut old);
                    self.free_slots.extend(old.state);
                    old.tokens.append(&mut old.note.tail);
                    self.forget(
                        session,
                        old.note.turn,
                        ReuseMiss::OverflowDrop,
                        old.note.reclaim,
                        old.tokens,
                    );
                }
            }
            self.parked.insert(r.session, std::mem::take(&mut r.seq));
            // An earlier turn of the session parked in this step lost its sequence to this one:
            // its cut, copied out after the step, must not land on this turn's history.
            self.parked_now.retain(|p| p.1 != r.session);
            self.parked_now.push((id, r.session));
        } else {
            free(&mut self.blocks, &mut r.seq);
            // A turn that never started took nothing over: its session's record stays as it was.
            if r.session != 0 && r.t_admit != 0 {
                let miss = match end {
                    _ if cancelled => ReuseMiss::Cancelled,
                    Err(EngineError::Cancelled) => ReuseMiss::Cancelled,
                    Err(_) => ReuseMiss::EngineError,
                    Ok(_) => ReuseMiss::Reset,
                };
                let turn = r.reuse.turn.max(self.last_turn(r.session));
                self.forget(r.session, turn, miss, 0, Vec::new());
            }
        }
        self.free_slots.extend(r.state_slot.take());
        self.free_slots.extend(r.snap.take());
        self.end(r, end, now);
    }

    /// Sends the terminal event (an activations request's rows in its Done) and records the span;
    /// touches no KV.
    fn end(&mut self, mut r: Req, end: Result<Finish, EngineError>, now: u64) {
        let span = r.span(end, now);
        if diagnostics() {
            // Queue wait is admit - submit, prefill first - admit, decode done - first.
            eprintln!(
                "larch_request_span,{},{},{},{},{},{},{},{},{},{}",
                span.session_id,
                span.turn_id,
                span.t_submit_ns,
                span.t_admit_ns,
                span.t_first_ns,
                span.t_done_ns,
                span.prompt_tokens,
                span.cached_tokens,
                span.gen_tokens,
                span.preemptions
            );
        }
        self.tot.finished += u64::from(end.is_ok());
        self.background -= usize::from(r.class == Class::Background);
        let mut completion = r.completion.lock().unwrap_or_else(|e| e.into_inner());
        if !r.activations.is_empty() {
            self.tapping -= 1;
            completion.activations = std::mem::take(&mut r.rows);
        }
        completion.grammar_forced = r.grammar.as_ref().map_or(0, |g| g.forced);
        completion.adapter_version = r.version.unwrap_or(self.version);
        let fresh = completion.finish(span, r.arm.unwrap_or(self.arm), end);
        drop(completion);
        if fresh {
            self.ended.push((span, r.arm.unwrap_or(self.arm)));
        }
    }

    /// Ends every request without touching the KV accounting, which may be what just faulted (9.11):
    /// running ones with `running`, queued ones with `queued`. One with no token yet carries `arm`.
    pub(crate) fn fail_all(
        &mut self,
        running: EngineError,
        queued: EngineError,
        arm: u8,
        now: u64,
    ) {
        for (id, mut r) in std::mem::take(&mut self.reqs) {
            r.arm = r.arm.or(Some(arm));
            let e = if self.running.contains(&id) {
                running
            } else {
                queued
            };
            self.end(r, Err(e), now);
        }
        self.running.clear();
        self.waiting.clear();
        self.start_stall = None;
        let parked: HashSet<u32> = self.parked.values().filter_map(|p| p.state).collect();
        self.free_slots = (0..self.state_slots)
            .rev()
            .filter(|s| !parked.contains(s))
            .collect();
    }
}

#[cfg(test)]
mod tests {
    //! The 9.3 invariants and the six D14 ones, after every operation of random admits, steps,
    //! cancels and releases, plus scenario tests (reclaim_keeps_prefix at full scale).

    use std::sync::mpsc::{Receiver, channel};

    use proptest::prelude::*;

    use super::*;
    use crate::Usage;

    const STOP: u32 = 7;

    /// LARCH_GUESS_DRAFT_ALWAYS: each sequence the pool's first buy left plain asks one guess, in
    /// order, while the buy's rows and checking sequences hold one more; one the buy sized keeps it.
    #[test]
    fn draft_always_asks_one_guess_within_the_budget() {
        let mut want = [0, 3, 0, 0];
        at_least_one(&mut want, 6, 3);
        assert_eq!(want, [1, 3, 1, 0], "3 rows and 2 sequences left");
        let mut want = [0, 0];
        at_least_one(&mut want, 1, 4);
        assert_eq!(want, [1, 0], "one row left");
        let mut want = [2, 0];
        at_least_one(&mut want, 2, 2);
        assert_eq!(want, [2, 0], "no row left");
    }

    impl Scheduler {
        /// Checks the 9.3 invariants: every block is owned once, and parked sequences are consistent.
        fn check(&self) {
            let owned = self
                .reqs
                .values()
                .map(|r| &r.seq)
                .chain(self.parked.values());
            let mut counts = vec![0u32; self.blocks.refs.len()];
            for seq in owned {
                // A spilled sequence's KV is out of the pool whole ([`Scheduler::spill_kv`]).
                let resident = seq.kv.as_ref().map_or(seq.blocks.len(), |k| k.blocks);
                assert!(seq.n_kv <= seq.tokens.len() && seq.n_kv <= resident * BLOCK_TOKENS);
                let mut seen = HashSet::new();
                for (i, &block) in seq.blocks.iter().enumerate() {
                    assert!(
                        seen.insert(block),
                        "same physical block twice in one sequence"
                    );
                    assert!(!self.blocks.is_free[block as usize], "owned block free");
                    counts[block as usize] += 1;
                    if self.blocks.refs[block as usize] > 1 {
                        assert!(
                            seq.n_kv >= (i + 1) * BLOCK_TOKENS,
                            "shared block has a mutable tail"
                        );
                    }
                }
            }
            for block in self.prefix.blocks() {
                assert!(
                    !self.blocks.is_ghost(block),
                    "a page on the SSD in the cache"
                );
                counts[block as usize] += 1;
            }
            if let Some(p) = &self.pages {
                for &b in p.cache.iter().chain(&p.plane) {
                    assert!(!self.blocks.is_ghost(b), "the page store holds a ghost");
                    counts[b as usize] += 1;
                }
                // While a ghost lives, the store holds what the ghosts up to its span need.
                if self.pages_live() {
                    assert_eq!(self.store_short(p.span), 0, "the page store short");
                    let pool = self.blocks.total() as u32;
                    let top = (pool..pool + self.blocks.ghosts_total() as u32)
                        .rfind(|&g| !self.blocks.is_free[g as usize]);
                    assert!(
                        top.is_some_and(|g| g - pool < p.span),
                        "a ghost past the span"
                    );
                }
                // One sequence holds ghosts, past its first pages.
                let holders = (self.reqs.values().map(|r| &r.seq))
                    .chain(self.parked.values())
                    .filter(|q| q.blocks.iter().any(|&b| self.blocks.is_ghost(b)));
                let mut n = 0;
                for q in holders {
                    n += 1;
                    let first = q.blocks.iter().position(|&b| self.blocks.is_ghost(b));
                    assert!(
                        first >= Some(p.spec.first_pages as usize),
                        "a first page on the SSD"
                    );
                }
                assert!(n <= 1, "pages on the SSD in {n} sequences");
            }
            assert_eq!(
                counts, self.blocks.refs,
                "all references must have exactly one owner"
            );
            assert_eq!(
                counts[..self.blocks.total()]
                    .iter()
                    .filter(|&&n| n > 0)
                    .count(),
                self.blocks.used()
            );
            assert!(self.prefix.len() - self.prefix.pinned() <= self.prefix.capacity());
            let tapping = self.reqs.values().filter(|r| !r.activations.is_empty());
            assert_eq!(tapping.count(), self.tapping, "live activations requests");
            let background = self.reqs.values().filter(|r| r.class == Class::Background);
            assert_eq!(
                background.count(),
                self.background,
                "live background requests"
            );
            let seated = self.running.iter();
            let seated = seated.filter(|id| !self.reqs[id].activations.is_empty());
            assert!(seated.count() <= TAP_SEATS, "activations past their seats");
            assert!(
                (self.parked.values())
                    .map(|p| self.blocks.in_pool(&p.blocks))
                    .sum::<usize>()
                    <= self.blocks.total() * self.park_refs,
                "parked host metadata must remain bounded"
            );
            assert!(self.used_tokens() <= self.blocks.used() * BLOCK_TOKENS);
            let mut physical_tokens = vec![0usize; self.blocks.total()];
            for seq in self
                .reqs
                .values()
                .map(|r| &r.seq)
                .chain(self.parked.values())
            {
                for (i, &block) in seq.blocks.iter().enumerate() {
                    if self.blocks.is_ghost(block) {
                        continue;
                    }
                    physical_tokens[block as usize] = physical_tokens[block as usize]
                        .max(seq.n_kv.saturating_sub(i * BLOCK_TOKENS).min(BLOCK_TOKENS));
                }
            }
            for block in self.prefix.blocks() {
                physical_tokens[block as usize] = BLOCK_TOKENS;
            }
            assert_eq!(physical_tokens.iter().sum::<usize>(), self.used_tokens());
            for s in self.parked.values() {
                assert_eq!(
                    s.tokens.len(),
                    s.n_kv,
                    "a parked sequence holds exactly its fed tokens"
                );
                assert!(s.kv.is_some() || blocks_for(s.n_kv) <= s.blocks.len());
                assert!(
                    s.kv.is_none() || s.blocks.is_empty(),
                    "spilled KV is out whole"
                );
            }
            assert!(
                self.parked.keys().all(|s| !self.released.contains(s)),
                "parked under a released id"
            );
            assert!(
                self.waiting
                    .iter()
                    .all(|id| self.reqs[id].seq.blocks.is_empty()),
                "a waiting request holds KV"
            );
            // Each running request holds a state slot of its own, and only while it runs; a slot is
            // free, a running request's, its snapshot's, a parked sequence's or a step's cut save's
            // until the engine copies it out (`release_scratch`), never two of them.
            let mut slots: Vec<u32> = self.free_slots.clone();
            slots.extend(&self.scratch_slots);
            for r in self.reqs.values() {
                let running = self.running.contains(&r.id);
                assert_eq!(r.state_slot.is_some(), running && self.state_slots > 0);
                assert!(
                    r.snap.is_none() || running,
                    "a snapshot off the running set"
                );
                assert!(r.seq.state.is_none(), "a request holds a parked state");
                assert!(r.seq.host.is_none(), "a request holds a parked state");
                assert!(r.seq.disk.is_none(), "a request holds a parked state");
                slots.extend(r.state_slot);
                slots.extend(r.snap);
            }
            for p in self.parked.values() {
                // In its slot or in host memory, never both.
                let homes = usize::from(p.state.is_some())
                    + usize::from(p.host.is_some())
                    + usize::from(p.disk.is_some());
                assert_eq!(homes, usize::from(self.state_slots > 0), "a parked state");
                slots.extend(p.state);
            }
            slots.sort_unstable();
            assert_eq!(
                slots,
                (0..self.state_slots).collect::<Vec<_>>(),
                "state slots"
            );
        }
    }

    fn req(
        id: u64,
        prompt: Vec<u32>,
        max_tokens: u32,
        session: u64,
    ) -> (Req, Receiver<EngineEvent>, Arc<AtomicBool>) {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let r = Request {
            stop_tokens: vec![STOP],
            session,
            keep_kv: session != 0,
            ..Request::new(prompt, max_tokens)
        };
        (Req::new(id, r, tx, cancel.clone(), 1), rx, cancel)
    }

    #[test]
    fn an_image_chunk_ends_where_its_tile_does() {
        // `to_tile_end` reads the span's place and sizes; the image only has to exist.
        let png = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../larch-model/tests/data/vision/palette.png"
        ))
        .unwrap();
        let image = std::sync::Arc::new(larch_model::vision::Image::new(png.into()).unwrap());
        let (mut r, _rx, _cancel) = req(1, vec![1; 40], 1, 0);
        r.images = vec![crate::ImageSpan {
            at: 10,
            rows: 20,
            tile_rows: 8,
            image,
            pixels: None,
        }];
        // The text before the image and its first tile; from inside a tile, to that tile's end; the
        // last tile is short; past the image, no limit.
        assert_eq!(r.to_tile_end(0), 18);
        assert_eq!(r.to_tile_end(20), 6);
        assert_eq!(r.to_tile_end(27), 3);
        assert_eq!(r.to_tile_end(30), usize::MAX);
        // To the image's first row; inside it, nothing; past it, no limit.
        assert_eq!(
            (r.to_image(0), r.to_image(12), r.to_image(30)),
            (10, 0, usize::MAX)
        );
        // Alone: a chunk ending inside a tile ends where the tile starts, unless it started there.
        assert_eq!(r.tile_aligned(0, 21), 18);
        assert_eq!(r.tile_aligned(0, 18), 18);
        assert_eq!(r.tile_aligned(0, 12), 10);
        assert_eq!(r.tile_aligned(19, 4), 4);
        assert_eq!(r.tile_aligned(0, 35), 35);
        assert!(r.reads_image(5, 6) && !r.reads_image(0, 10) && !r.reads_image(30, 10));
    }

    fn image_req(id: u64) -> (Req, Receiver<EngineEvent>, Arc<AtomicBool>) {
        let png = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../larch-model/tests/data/vision/palette.png"
        ))
        .unwrap();
        let image = Arc::new(larch_model::vision::Image::new(png.into()).unwrap());
        let (mut r, rx, cancel) = req(id, vec![1; 40], 1, 0);
        r.images = vec![crate::ImageSpan {
            at: 10,
            rows: 20,
            tile_rows: 8,
            image,
            pixels: None,
        }];
        (r, rx, cancel)
    }

    /// Two requests with images in one step: one encodes a tile, the other feeds only its text, so
    /// the step (and every row beside it) waits for one tile, not two. Alone, a chunk is not capped.
    #[test]
    fn one_image_tile_a_step_however_many_requests_carry_images() {
        let mut s = Scheduler::new(64);
        let limits = lim(Policy::DecodeFirst, 8, 512, 0.95);
        let mut held = Vec::new();
        for id in [1, 2] {
            let (r, rx, cancel) = image_req(id);
            held.push((rx, cancel));
            s.admit(r);
        }
        let mut t = 0;
        let plan = step(&mut s, &limits, &[90], &mut t);
        assert_eq!(plan.prefill, [(1, 0, 18), (2, 0, 10)]);
        let plan = step(&mut s, &limits, &[90], &mut t);
        assert_eq!(
            plan.prefill,
            [(1, 18, 8)],
            "the second waits while the first reads a tile"
        );
        let mut alone = Scheduler::new(64);
        let (r, rx, cancel) = image_req(3);
        held.push((rx, cancel));
        alone.admit(r);
        let plan = step(&mut alone, &limits, &[90], &mut t);
        assert_eq!(plan.prefill, [(3, 0, 40)]);
    }

    /// A question about two images another chat already read starts inside the second (the shared
    /// blocks end before its last rows). It asks the encoder for the image it will read, not the
    /// first: else, with another chat waiting too, neither ever started.
    #[test]
    fn a_start_past_an_image_asks_for_the_one_it_reads() {
        let mut s = Scheduler::new(64);
        s.configure_prefix_cache(16);
        let limits = lim(Policy::DecodeFirst, 8, 512, 0.95);
        let second = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../larch-model/tests/data/vision/rgba.png"
        ))
        .unwrap();
        let second = Arc::new(larch_model::vision::Image::new(second.into()).unwrap());
        // One unit each, at 2..12 and 14..50; the question after them differs.
        let ask = |id: u64| {
            let (mut r, rx, cancel) = image_req(id);
            let span = |at, rows, image: &Arc<larch_model::vision::Image>| crate::ImageSpan {
                at,
                rows,
                tile_rows: rows,
                image: image.clone(),
                pixels: None,
            };
            r.images = vec![span(2, 10, &r.images[0].image), span(14, 36, &second)];
            r.seq.tokens = (100..150).chain([id as u32; 10]).collect();
            r.prompt_len = 60;
            (r, (rx, cancel))
        };
        let (r, _first) = ask(1);
        let mut t = 0;
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        // Two more questions, once other images took the encoder's cache.
        s.slice_images = true;
        let (r, _a) = ask(2);
        s.admit(r);
        let (r, _b) = ask(3);
        s.admit(r);
        let mut encoded = 0;
        while !s.is_idle() {
            let plan = s.schedule(&limits, t);
            if !plan.is_empty() {
                let mut rows = Vec::new();
                s.logits(&plan, &mut rows);
                let token = || SampledToken {
                    id: 90,
                    logprob: 0.0,
                    top: Vec::new(),
                };
                let sampled: Vec<_> = (rows.iter().filter(|l| l.sample))
                    .map(|l| (l.id, token()))
                    .collect();
                s.complete(&plan, sampled, t);
            }
            // As the engine does each step: the unit wanted is encoded, then held.
            let Some((id, k, unit)) = s.wanted_unit() else {
                assert!(!plan.is_empty(), "both wait for an image nobody encodes");
                continue;
            };
            let image = *s.reqs[&id].images[k].image.digest();
            assert_eq!(image, *second.digest(), "only the image it reads");
            assert!(s.units_ready.insert((image, unit)));
            encoded += 1;
        }
        assert_eq!(encoded, 1);
    }

    fn lim(policy: Policy, max_batch_seqs: usize, chunk: usize, watermark: f64) -> Limits {
        Limits {
            max_batch_seqs,
            prefill_chunk_tokens: chunk,
            policy,
            kv_preempt_watermark: watermark,
            logit_rows: 64,
        }
    }

    /// The whole demand counts each request's prompt with its whole reply, running and waiting
    /// alike, where the demand so far counts what each holds now; a reply of `u32::MAX` tokens
    /// saturates instead of wrapping.
    #[test]
    fn whole_demand_counts_each_reply_to_max_tokens() {
        let mut s = Scheduler::new(64);
        let limits = lim(Policy::DecodeFirst, 1, 512, 0.95);
        let (mut held, mut t) = (Vec::new(), 0);
        // 40 prompt tokens with 24 to answer: 3 blocks now, 4 whole; one runs, one waits.
        for id in [1, 2] {
            let (r, rx, cancel) = req(id, (1..=40).collect(), 24, 0);
            held.push((rx, cancel));
            s.admit(r);
        }
        step(&mut s, &limits, &[90], &mut t);
        assert_eq!((s.n_running(), s.n_waiting()), (1, 1));
        assert_eq!((s.demand_blocks(), s.whole_demand_blocks()), (6, 8));
        let (r, rx, cancel) = req(3, (1..=40).collect(), u32::MAX, 0);
        held.push((rx, cancel));
        s.admit(r);
        assert!(
            s.whole_demand_blocks() > 64,
            "a reply without a bound never fits"
        );
    }

    /// A waiting turn of a parked session counts only the blocks past the ones its session holds
    /// in the pool, which the parked blocks already count: the chats in flight take the pool once.
    #[test]
    fn whole_demand_leaves_a_waiting_turn_its_parked_blocks() {
        let mut s = Scheduler::new(64);
        let limits = lim(Policy::DecodeFirst, 1, 512, 0.95);
        let mut t = 0;
        // Session 7's first turn parks 200 tokens and its answer's one: 13 blocks.
        let (r, _rx7, _) = req(1, vec![5; 200], 1, 7);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(s.parked_blocks(), 13);
        // Another chat takes the one seat (40 + 24 tokens: 4 blocks whole); session 7's next turn
        // (240 + 24: 17 blocks whole) waits, 13 of them its parked ones.
        let (r, _rx2, _) = req(2, (1..=40).collect(), 24, 0);
        s.admit(r);
        step(&mut s, &limits, &[90], &mut t);
        let (r, _rx3, _) = req(3, vec![5; 240], 24, 7);
        s.admit(r);
        assert_eq!((s.n_running(), s.n_waiting()), (1, 1));
        assert_eq!(s.whole_demand_blocks(), 4 + (17 - 13));
        assert_eq!(s.parked_blocks(), 13);
    }

    #[test]
    fn automatic_stateless_and_cross_session_prefix_hits() {
        let mut s = Scheduler::new(128);
        let limits = lim(Policy::DecodeFirst, 8, 512, 0.95);
        let mut clock = 0;
        // Explicit global-cache retention: unrelated request IDs, including session zero.
        s.configure_prefix_cache(24);
        for (id, session) in [(1, 0), (2, 42), (3, 0)] {
            let (r, events, _) = req(id, (0..65).collect(), 1, session);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut clock);
            let cached = events
                .try_iter()
                .find_map(|e| match e {
                    EngineEvent::Done { usage, .. } => Some(usage.cached_tokens),
                    _ => None,
                })
                .unwrap();
            assert_eq!(cached, if id == 1 { 0 } else { 64 });
        }
    }

    /// A hybrid saves its state where its prompt's chain ends, and where the chain it found
    /// outran the checkpoints it found; a later prompt sharing either loads it and computes only
    /// the rest. A divergence inside a block reads back to the last checkpoint before it.
    #[test]
    fn hybrid_checkpoints_save_at_chain_ends_and_load() {
        let mut s = Scheduler::new(128);
        s.set_state_slots(4);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        let system: Vec<u32> = (0..40).collect();
        let ask = |s: &mut Scheduler, t: &mut u64, id, tail: &[u32]| {
            let (r, rx, _) = req(id, [&system[..], tail].concat(), 1, 0);
            s.admit(r);
            let mut loads = 0;
            while !s.is_idle() {
                loads += step(s, &limits, &[90], t).loads.len();
            }
            (cached(&rx), loads)
        };
        // 65 tokens: one checkpoint, at 64.
        assert_eq!(ask(&mut s, &mut t, 1, &[50; 25]), (0, 0));
        assert_eq!(
            ask(&mut s, &mut t, 2, &[50; 25]),
            (64, 1),
            "the same prompt"
        );
        // Its chain covers 32 tokens of the next, past every checkpoint: it saves there.
        assert_eq!(ask(&mut s, &mut t, 3, &[60; 25]), (0, 0));
        assert_eq!(
            ask(&mut s, &mut t, 4, &[70; 25]),
            (32, 1),
            "a shared system prompt"
        );
        // Diverging at 33, inside the third block: back to the checkpoint at 32.
        assert_eq!(ask(&mut s, &mut t, 5, &[]), (32, 1));
        // Without the prefix cache's consent, nothing is saved or loaded.
        s.configure_prefix_cache(0);
        assert_eq!(ask(&mut s, &mut t, 6, &[50; 25]), (0, 0));
    }

    /// A hybrid's document longer than half the pool keeps its whole chain and its checkpoint in
    /// the prefix cache, as serve leaves the cache's size to the engine: a second question about
    /// it reads only its own words. Capped at half the pool, the chain stopped short of the
    /// checkpoint, and a second question on a 59k-token document read all of it again (m13 on the
    /// 24 GB M5, 102 s against 2.7 s at 24k, 6 Dec).
    #[test]
    fn a_second_question_reuses_a_document_longer_than_half_the_pool() {
        // Chunks of 64: a kept turn saves only where a chunk ends within its last one.
        let limits = lim(Policy::DecodeFirst, 4, 64, 0.95);
        let doc: Vec<u32> = (0..256).collect(); // 16 of the pool's 24 blocks
        for session in [0, 7] {
            let mut s = Scheduler::new(24);
            s.set_state_slots(4);
            s.configure_prefix_cache(usize::MAX);
            let mut t = 0;
            let mut ask = |s: &mut Scheduler, id: u64, q: u32| {
                // A kept conversation per question, as serve gives a sibling request its own.
                let session = if session == 0 { 0 } else { session + id };
                let (r, rx, _) = req(id, [&doc[..], &[q; 5]].concat(), 1, session);
                s.admit(r);
                run_all(s, &limits, &[90], &mut t);
                cached(&rx)
            };
            assert_eq!(ask(&mut s, 1, 50), 0, "session {session}");
            assert_eq!(
                ask(&mut s, 2, 60),
                256,
                "session {session}: the second question"
            );
            s.check();
        }
    }

    /// A prompt's prompt-end checkpoint stands where its own repeat can look up to: a 64-token
    /// prompt's repeat loads the state at 48. A request that parks nothing cuts its chunk there;
    /// a kept session's prompt runs in the chunks it runs without checkpoints.
    #[test]
    fn prompt_end_checkpoints_are_reachable_and_cut_only_stateless_prompts() {
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        let first_chunk = |session: u64, n: u32| {
            let mut s = Scheduler::new(128);
            s.set_state_slots(4);
            s.configure_prefix_cache(24);
            let (r, _, _) = req(1, (0..n).collect(), 1, session);
            s.admit(r);
            step(&mut s, &limits, &[90], &mut 0).prefill[0].2
        };
        assert_eq!(first_chunk(0, 65), 64, "stateless: cut at its prompt end");
        assert_eq!(
            first_chunk(7, 65),
            65,
            "kept: one chunk, as without checkpoints"
        );
        let mut s = Scheduler::new(128);
        s.set_state_slots(4);
        s.configure_prefix_cache(24);
        let mut ask = |s: &mut Scheduler, id| {
            let (r, rx, _) = req(id, (0..64).collect(), 1, 0);
            s.admit(r);
            let mut loads = 0;
            while !s.is_idle() {
                loads += step(s, &limits, &[90], &mut t).loads.len();
            }
            (cached(&rx), loads)
        };
        assert_eq!(ask(&mut s, 1), (0, 0));
        assert_eq!(ask(&mut s, 2), (48, 1), "the first repeat");
    }

    /// A turn of a conversation that parks nothing (larch serve's raw completions) saves its
    /// checkpoint by its history end, not inside its generation prompt: the next turn puts the
    /// answer where the generation prompt was, so a checkpoint past the history end never loads
    /// (q36, 1 chat, 8 Dec: a turn's checkpoint at its prompt's last block left the next turn 320
    /// tokens more to read than Splash).
    #[test]
    fn a_stateless_turn_checkpoints_by_its_history_end() {
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let history: Vec<u32> = (0..62).collect();
        let turn = |s: &mut Scheduler, t: &mut u64, id, tail: &[u32], end: usize| {
            let (tx, rx) = channel();
            let r = Request {
                stop_tokens: vec![STOP],
                history_end: end as u32,
                ..Request::new([&history[..], tail].concat(), 1)
            };
            s.admit(Req::new(id, r, tx, Arc::new(AtomicBool::new(false)), 1));
            run_all(s, &limits, &[90], t);
            cached(&rx)
        };
        // Without a history end the 65-token prompt saves at 64, past where the next differs.
        for (end, reused) in [(0, 0), (62, 48)] {
            let mut s = Scheduler::new(128);
            s.set_state_slots(4);
            s.configure_prefix_cache(24);
            let mut t = 0;
            // The generation prompt: the next turn repeats its first token, not the others.
            assert_eq!(turn(&mut s, &mut t, 1, &[500, 501, 502], end), 0);
            // The answer where 501 was, then the next question.
            let next = [500, 700, 701, 702, 703, 600, 601, 602];
            assert_eq!(
                turn(&mut s, &mut t, 2, &next, 0),
                reused,
                "history end {end}"
            );
            s.check();
        }
    }

    /// A seat or drafter switch queues the requests that wait again: one keeps the history end that
    /// its checkpoint goes by.
    #[test]
    fn a_request_queued_again_keeps_its_history_end() {
        let mut s = Scheduler::new(128);
        s.set_state_slots(4);
        let (tx, _rx) = channel();
        let r = Request {
            history_end: 62,
            ..Request::new((0..65).collect(), 1)
        };
        s.admit(Req::new(1, r, tx, Arc::new(AtomicBool::new(false)), 1));
        assert_eq!(s.reqs[&1].save_end, 62);
        for r in s.take_unstarted() {
            s.admit(r);
        }
        assert_eq!(s.reqs[&1].save_end, 62);
    }

    /// A kept hybrid turn short of a free slot for its snapshot cuts its chunk at the last block
    /// before its history end, not at the history end, and checkpoints the state there, taking
    /// no other session's slot; its next turn, whose history carries another answer, loads that
    /// checkpoint. With a slot free it snapshots at the history end itself, where its chunk ends.
    #[test]
    fn a_kept_hybrid_turn_short_of_slots_checkpoints_by_its_history_end() {
        let limits = lim(Policy::DecodeFirst, 1, 512, 0.95);
        for (slots, first, cached_next) in [(1, 32, 32), (2, 40, 40)] {
            let mut s = Scheduler::new(128);
            s.set_state_slots(slots);
            s.configure_prefix_cache(24);
            let mut t = 0;
            let history: Vec<u32> = (0..40).collect();
            let turn = |s: &mut Scheduler, t: &mut u64, id, tail: &[u32]| {
                let (tx, rx) = channel();
                let r = Request {
                    stop_tokens: vec![STOP],
                    session: 7,
                    keep_kv: true,
                    history_end: (history.len() + tail.len()) as u32,
                    ..Request::new([&history[..], tail, &[90, 91, 92]].concat(), 4)
                };
                s.admit(Req::new(id, r, tx, Arc::new(AtomicBool::new(false)), 1));
                let chunk = step(s, &limits, &[90], t).prefill[0].2;
                run_all(s, &limits, &[90], t);
                (chunk, cached(&rx))
            };
            assert_eq!(turn(&mut s, &mut t, 1, &[]), (first, 0), "{slots} slots");
            // The scripted answer and a new question: the parked reply is not its history.
            assert_eq!(
                turn(&mut s, &mut t, 2, &[80; 5]).1,
                cached_next,
                "{slots} slots"
            );
            s.check();
        }
    }

    /// A history ending on a block boundary with a block or more of reply after it: the
    /// checkpoint stands at the history end, which the next turn shares, not on the reply's last
    /// whole block, which it re-renders.
    #[test]
    fn a_cut_checkpoint_stays_by_the_history_end() {
        let limits = lim(Policy::DecodeFirst, 1, 512, 0.95);
        let mut s = Scheduler::new(128);
        s.set_state_slots(1);
        s.configure_prefix_cache(24);
        let mut t = 0;
        let history: Vec<u32> = (0..32).collect();
        let turn = |s: &mut Scheduler, t: &mut u64, id, tail: &[u32]| {
            let (tx, rx) = channel();
            let r = Request {
                stop_tokens: vec![STOP],
                session: 7,
                keep_kv: true,
                history_end: history.len() as u32,
                ..Request::new([&history[..], tail].concat(), 4)
            };
            s.admit(Req::new(id, r, tx, Arc::new(AtomicBool::new(false)), 1));
            run_all(s, &limits, &[90], t);
            cached(&rx)
        };
        assert_eq!(turn(&mut s, &mut t, 1, &[60; 17]), 0);
        // The reply comes back re-rendered: only the history is shared.
        assert_eq!(turn(&mut s, &mut t, 2, &[70; 17]), 32);
        s.check();
    }

    /// A kept turn whose cut save is a row of its last prompt chunk, and that ends at the first
    /// token that chunk samples (a one-token reply, or a stop at once): the checkpoint, copied
    /// out after the step that ended the turn, goes with the turn it parked, and the session's
    /// next turn resumes there. Two state slots, one seat and another session's turn waiting:
    /// the turn saves its own checkpoint, as a row of its chunk (LARCH_CUT_ROOM_PARKED=1 plans
    /// the cut's slot before the history end's, which then finds none). A lean engine
    /// ([`Scheduler::lean`]) keeps it with the turn alone: the prefix cache's copy in host memory counts
    /// against the disk's budget, and 44 chats left 2.4 GB of them there (22 Dec 2026).
    #[test]
    fn a_turn_that_ends_in_its_last_prompt_step_keeps_its_cut() {
        for (lean, files) in [(false, false), (true, false), (false, true)] {
            crate::prefix::FAKE_CHECKPOINT_FILES.set(Some(files));
            cut_goes_with_its_turn(lean, files);
        }
        crate::prefix::FAKE_CHECKPOINT_FILES.set(None);
    }

    fn cut_goes_with_its_turn(lean: bool, files: bool) {
        let limits = lim(Policy::DecodeFirst, 1, 512, 0.95);
        let mut s = Scheduler::new(128);
        s.set_state_slots(2);
        s.kv_spill_bytes = if files { 1 << 20 } else { 0 };
        s.configure_prefix_cache(24);
        s.row_snapshots = true;
        s.cut_room_parked = true;
        s.lean = lean;
        let mut t = 0;
        let history = |base: u32| -> Vec<u32> { (base..base + 40).collect() };
        let turn = |session: u64, id, tail: &[u32], max_tokens| {
            let (tx, rx) = channel();
            let r = Request {
                stop_tokens: vec![STOP],
                session,
                keep_kv: true,
                history_end: 40,
                ..Request::new(
                    [&history(100 * session as u32)[..], tail].concat(),
                    max_tokens,
                )
            };
            (Req::new(id, r, tx, Arc::new(AtomicBool::new(false)), 1), rx)
        };
        let (a, _ra) = turn(1, 1, &[60; 3], 1);
        let (b, _rb) = turn(2, 2, &[61; 3], 4);
        s.admit(a);
        s.admit(b);
        let plan = step(&mut s, &limits, &[90], &mut t);
        assert!(
            plan.row_cuts.iter().any(|c| c.0 == 1),
            "the cut is a row of the chunk: {:?} {:?}",
            plan.row_cuts,
            plan.prefill
        );
        assert!(
            !s.reqs.contains_key(&1),
            "the turn ended at its first token"
        );
        let cut = s.parked.get(&1).and_then(|p| p.cut.as_ref()).map(|c| c.0);
        assert_eq!(cut, Some(32), "the cut goes with the parked turn");
        let shared = s.prefix.checkpoint(s.parked[&1].blocks[1]);
        assert_eq!(shared.is_some(), !lean, "a second copy");
        let on_disk = matches!(shared, Some(crate::prefix::Checkpoint::File(..)));
        assert_eq!(on_disk, files, "where its budget is");
        run_all(&mut s, &limits, &[90], &mut t);
        // Its next turn, whose prompt carries another reply, reads from the checkpoint on.
        let (a, ra) = turn(1, 3, &[70; 3], 1);
        s.admit(a);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(cached(&ra), 32);
        s.check();
    }

    /// Lean, a turn's own checkpoint goes to the prefix cache where a prompt that waits begins with
    /// the same tokens: that one loads it. Another prompt leaves it with the turn alone.
    #[test]
    fn a_waiting_prompt_shares_the_checkpoint_of_the_one_before() {
        for (common, reused) in [(40, 32), (20, 0)] {
            let limits = lim(Policy::DecodeFirst, 1, 32, 0.95);
            let mut s = Scheduler::new(128);
            s.set_state_slots(2);
            s.configure_prefix_cache(24);
            s.lean = true;
            let turn = |id: u64| {
                let (tx, rx) = channel();
                let own = (0..43).map(|i| if i < common { i } else { 100 * id as u32 + i });
                let r = Request {
                    session: id,
                    keep_kv: true,
                    history_end: 40,
                    ..Request::new(own.collect(), 2)
                };
                (Req::new(id, r, tx, Arc::new(AtomicBool::new(false)), 1), rx)
            };
            let (a, _ra) = turn(1);
            let (b, rb) = turn(2);
            s.admit(a);
            s.admit(b);
            run_all(&mut s, &limits, &[90], &mut 0);
            assert_eq!(cached(&rb), reused, "{common} tokens in common");
            s.check();
        }
    }

    /// Two overlapping turns of one session with different prompts, both ending in one step: the
    /// first saves its cut as a row of its last chunk, and the second, planned after it, parks
    /// last and keeps the session. The first turn's cut, copied out after the step, used to land
    /// on the second turn's sequence (and in the prefix cache under its block), so the session's
    /// next turn resumed from another prompt's state. Now it goes with no turn.
    #[test]
    fn overlapping_turns_of_a_session_keep_only_their_own_cut() {
        let limits = lim(Policy::DecodeFirst, 2, 512, 0.95);
        let mut s = Scheduler::new(128);
        s.set_state_slots(3);
        s.configure_prefix_cache(24);
        s.row_snapshots = true;
        s.cut_room_parked = true;
        let mut t = 0;
        let turn_of = |session, id, prompt: Vec<u32>, history_end: u32| {
            let (tx, rx) = channel();
            let r = Request {
                stop_tokens: vec![STOP],
                session,
                keep_kv: true,
                history_end,
                ..Request::new(prompt, 1)
            };
            (Req::new(id, r, tx, Arc::new(AtomicBool::new(false)), 1), rx)
        };
        let turn = |id, prompt, history_end| turn_of(1, id, prompt, history_end);
        let ours: Vec<u32> = (100..140).chain([60; 3]).collect();
        let theirs: Vec<u32> = (300..343).collect();
        let (a, _ra) = turn(1, ours, 40);
        let (b, _rb) = turn(2, theirs.clone(), 0);
        // Another session's turn queued behind them: the first turn's snapshot may find no
        // slot by its history end, so it saves a cut there.
        let (w, _rw) = turn_of(9, 4, (500..543).collect(), 40);
        s.admit(a);
        s.admit(b);
        s.admit(w);
        let plan = step(&mut s, &limits, &[90], &mut t);
        assert!(
            plan.row_cuts.iter().any(|c| c.0 == 1),
            "the first turn's cut is a row of its chunk: {:?} {:?}",
            plan.row_cuts,
            plan.prefill
        );
        assert!(
            !s.reqs.contains_key(&1) && !s.reqs.contains_key(&2),
            "both ended"
        );
        let p = &s.parked[&1];
        assert_eq!(p.tokens[..40], theirs[..40], "the second turn parked last");
        // The second turn saved no cut of its own, so the session holds none.
        if let Some((n, held)) = &p.cut {
            let Held::Ram(state) = held else {
                panic!("a cut in host memory")
            };
            let fed: Vec<u32> = (state.chunks_exact(4))
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            panic!("a cut at {n} holding {fed:?} on {:?}", &p.tokens[..*n]);
        }
        // The session's next turn carries the parked turn's prompt and more: the shadow checks
        // any state it loads against its tokens.
        run_all(&mut s, &limits, &[90], &mut t);
        let (c, _rc) = turn(3, [&theirs[..], &[70; 20][..]].concat(), 63);
        s.admit(c);
        run_all(&mut s, &limits, &[90], &mut t);
        s.check();
    }

    /// Identical prompts prefilled in one step publish onto one block and save it once: the
    /// second save would evict another checkpoint for nothing.
    #[test]
    fn identical_prompts_in_one_step_save_once() {
        let mut s = Scheduler::new(128);
        s.set_state_slots(4);
        s.configure_prefix_cache(24);
        // Room for two checkpoints of 64 tokens (4 bytes a token in the shadow).
        s.prefix.state_budget = 2 * 64 * 4;
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        let prompt = |x: u32| -> Vec<u32> { (0..64).map(|i| i * 3 + x).chain([1]).collect() };
        for (id, x) in [(1, 0), (2, 1)] {
            let (r, _, _) = req(id, prompt(x), 1, 0);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
        }
        for id in [3, 4] {
            let (r, _, _) = req(id, prompt(2), 1, 0);
            s.admit(r);
        }
        let plan = step(&mut s, &limits, &[90], &mut t);
        assert_eq!(plan.prefill.len(), 2, "one step");
        run_all(&mut s, &limits, &[90], &mut t);
        let held = |s: &Scheduler, x| {
            let chain = s.prefix.lookup((0, 0), &prompt(x));
            s.prefix.checkpointed(&chain) == chain.len()
        };
        assert!(!held(&s, 0), "the least recently used went");
        assert!(held(&s, 1) && held(&s, 2));
    }

    /// Checkpoints stay under their byte budget, the least recently saved or loaded going first;
    /// one larger than the budget, or that the host cannot allocate, is not saved and takes
    /// nothing from the others. A checkpoint goes with its KV entry.
    #[test]
    fn checkpoints_hold_their_budget_least_recently_used_first() {
        let mut s = Scheduler::new(64);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        let (r, _, _) = req(1, (0..65).collect(), 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let chain = s.prefix.lookup((0, 0), &(0..65).collect::<Vec<_>>());
        assert_eq!(chain.len(), 4);
        s.prefix.state_budget = 30;
        let save = |s: &mut Scheduler, block: u32, n: usize| {
            let state = s.prefix.reserve(n);
            let saved = state.is_some();
            if let Some(state) = state {
                s.prefix.keep(block, state);
            }
            saved
        };
        assert!(save(&mut s, chain[0], 10));
        assert!(save(&mut s, chain[1], 10));
        assert!(save(&mut s, chain[2], 10));
        assert!(!s.prefix.wants_checkpoint(chain[2]));
        // Loading the first makes the second the least recently used.
        assert!(s.prefix.checkpoint(chain[0]).is_some());
        assert!(save(&mut s, chain[3], 10));
        let held: Vec<bool> = chain
            .iter()
            .map(|&b| !s.prefix.wants_checkpoint(b))
            .collect();
        assert_eq!(held, [true, false, true, true]);
        assert_eq!(s.prefix.checkpointed(&chain), 4);
        assert_eq!(s.prefix.checkpointed(&chain[..2]), 1);
        // Too large for the budget, or for the host: nothing saved, nothing evicted.
        assert!(!save(&mut s, chain[1], 31));
        s.prefix.state_budget = usize::MAX;
        assert!(!save(&mut s, chain[1], isize::MAX as usize + 1));
        let held: Vec<bool> = chain
            .iter()
            .map(|&b| !s.prefix.wants_checkpoint(b))
            .collect();
        assert_eq!(held, [true, false, true, true]);
        // Under budget pressure too: a failed allocation evicts nothing.
        s.prefix.state_budget = isize::MAX as usize + 10;
        assert!(!save(&mut s, chain[1], isize::MAX as usize + 1));
        let held: Vec<bool> = chain
            .iter()
            .map(|&b| !s.prefix.wants_checkpoint(b))
            .collect();
        assert_eq!(held, [true, false, true, true]);
        // A second save of one block keeps the first.
        let first = s.prefix.checkpoint(chain[3]).unwrap();
        s.prefix.keep(chain[3], vec![1; 10]);
        assert!(first.same(&s.prefix.checkpoint(chain[3]).unwrap()));
        // The leaf's eviction takes its checkpoint; an invalidation takes them all.
        assert!(s.prefix.evict(&mut s.blocks, &HashSet::new()));
        assert!(s.prefix.checkpoint(chain[3]).is_none());
        s.prefix.state_budget = 30;
        assert!(
            save(&mut s, chain[1], 10),
            "the evicted entry's bytes came back"
        );
        assert!(!s.prefix.wants_checkpoint(chain[0]) && !s.prefix.wants_checkpoint(chain[2]));
        s.invalidate_prefix_cache();
        assert_eq!(s.prefix.len(), 0);
        s.prefix.state_budget = 10;
        s.configure_prefix_cache(24);
        assert!(s.prefix.reserve(10).is_some(), "no bytes held");
    }

    #[test]
    fn automatic_exact_and_divergent_block_boundaries() {
        for n in [15, 16, 17, 31, 32, 33, 65] {
            let mut s = Scheduler::new(128);
            s.configure_prefix_cache(24);
            let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
            let mut t = 0;
            let prompt: Vec<_> = (0..n).collect();
            let (r, _, _) = req(1, prompt.clone(), 1, 0);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
            let (r, rx, _) = req(2, prompt.clone(), 1, 0);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
            assert_eq!(cached(&rx) as usize, (n as usize - 1) / 16 * 16);
            let mut divergent = prompt;
            divergent[(n as usize - 1).min(19)] = 100;
            let (r, rx, _) = req(3, divergent, 1, 0);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
            assert_eq!(cached(&rx), if n > 19 { 16 } else { (n - 1) / 16 * 16 });
        }
    }

    #[test]
    fn automatic_concurrent_readers_keep_private_suffixes() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 8, 512, 0.95);
        let mut t = 0;
        let (r, _, _) = req(1, (0..65).collect(), 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let shared = s.prefix.lookup((0, 0), &(0..65).collect::<Vec<_>>());
        let mut cancelled = None;
        for id in 2..=5 {
            let (r, _, c) = req(id, (0..65).collect(), 20, id);
            if id == 3 {
                cancelled = Some(c);
            }
            s.admit(r);
        }
        step(&mut s, &limits, &[90], &mut t);
        for id in 2..=5 {
            assert_eq!(&s.reqs[&id].seq.blocks[..4], &shared);
        }
        assert_eq!(s.blocks.used(), 8); // four common blocks plus four private tails
        assert_eq!(s.used_tokens(), 68); // shared 64 plus one position per private tail
        cancelled.unwrap().store(true, Ordering::Relaxed);
        s.release_session(2);
        run_all(&mut s, &limits, &[90], &mut t);
        s.check();
        assert_eq!(s.parked_tokens(2), 0);
        assert_eq!(s.parked_tokens(3), 0);
        assert!(s.parked_tokens(4) > 0);
    }

    #[test]
    fn automatic_shared_truncation_recomputes_tail_but_private_tail_reuses() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        let (r, _, _) = req(1, (0..69).collect(), 1, 9);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let original = s.parked[&9].blocks[2];
        let mut p: Vec<_> = (0..40).collect();
        p.push(100);
        let (r, rx, _) = req(2, p, 1, 9);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(cached(&rx), 32); // cuts into shared block, never writes it
        assert_ne!(s.parked[&9].blocks[2], original);
        let mut p: Vec<_> = (0..40).collect();
        p.extend([100, 101]);
        let (r, rx, _) = req(3, p, 1, 9);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(cached(&rx), 41); // previous private tail retained
    }

    #[test]
    fn automatic_policy_namespace_release_and_reset() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        for (id, session, enabled, keep, namespace, want) in [
            (1, 9, true, true, 0, 0),
            (2, 0, false, false, 0, 0),
            (3, 10, true, false, 0, 0),
            (4, 0, true, false, 1, 0),
            (5, 0, true, false, 0, 64),
        ] {
            let (mut r, rx, _) = req(id, (0..65).collect(), 1, session);
            r.prefix_cache = enabled;
            r.keep_kv = keep;
            r.namespace = namespace;
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
            assert_eq!(cached(&rx), want);
        }
        // Request 5, stateless, read session 9's chain, so the release leaves it.
        s.release_session(9);
        assert_eq!(
            s.prefix.lookup((0, 0), &(0..65).collect::<Vec<_>>()).len(),
            4
        );
        assert_eq!(
            s.prefix.lookup((1, 0), &(0..65).collect::<Vec<_>>()).len(),
            4
        );
        s.reset_pool(128);
        s.check();
        assert_eq!(s.prefix.len(), 0);
        assert_eq!(s.blocks.used(), 0);
    }

    /// A session whose turns share their chains as stateless requests do (larch serve's
    /// conversations) leaves them in the cache past its release; a private session's go with it.
    #[test]
    fn a_sharing_sessions_chain_stays_past_its_release() {
        for (shares, kept) in [(true, 4), (false, 0)] {
            let mut s = Scheduler::new(128);
            s.configure_prefix_cache(24);
            let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
            let mut t = 0;
            let (mut r, rx, _) = req(1, (0..65).collect(), 1, 9);
            r.shares_prefix = shares;
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
            assert_eq!(cached(&rx), 0);
            s.release_session(9);
            let chain = s.prefix.lookup((0, 0), &(0..65).collect::<Vec<_>>());
            assert_eq!(chain.len(), kept, "shares {shares}");
            s.check();
        }
    }

    #[test]
    fn automatic_stateless_hit_keeps_a_sessions_chain_past_its_release() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        // Chat A's rebuilt prompt after a compaction: six blocks only its session published.
        let (r, _, _) = req(1, (0..97).collect(), 1, 9);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        // Chat B's stateless anchor reads the first four.
        let anchor: Vec<_> = (0..65).collect();
        let (r, rx, _) = req(2, anchor.clone(), 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(cached(&rx), 64);
        s.release_session(9);
        // The release withdraws the two blocks no stateless request read, not the anchored four.
        assert_eq!(
            s.prefix.lookup((0, 0), &(0..97).collect::<Vec<_>>()).len(),
            4
        );
        // B's first turn still reuses the anchored prefix.
        let mut turn = anchor;
        turn.extend([200, 201]);
        let (r, rx, _) = req(3, turn, 1, 11);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(cached(&rx), 64);
        s.check();
    }

    #[test]
    fn automatic_producer_cancel_after_a_stateless_adoption_still_withdraws() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        let prompt: Vec<u32> = (0..65).collect();
        // A session's producer publishes the prefix and keeps generating.
        let (r, _, cancel) = req(1, prompt.clone(), 20, 9);
        s.admit(r);
        step(&mut s, &limits, &[90], &mut t);
        assert_eq!(s.prefix.len(), 4);
        // A stateless reader completes on it, which adopts the chain.
        let (r, rx, _) = req(2, prompt.clone(), 1, 0);
        s.admit(r);
        while s.reqs.contains_key(&2) {
            step(&mut s, &limits, &[90], &mut t);
        }
        assert_eq!(cached(&rx), 64);
        assert!(s.reqs.contains_key(&1), "the producer still generates");
        // Another reader holds the chain when the producer is cancelled.
        let (r, _, _) = req(3, prompt, 20, 11);
        s.admit(r);
        step(&mut s, &limits, &[90], &mut t);
        assert_eq!(s.reqs[&3].cached, 64);
        let reader = s.reqs[&3].seq.blocks.clone();
        cancel.store(true, Ordering::Relaxed);
        let _plan = s.schedule(&limits, t + 1);
        assert!(!s.reqs.contains_key(&1));
        // The adoption moved the chain off session 9, not off its producer.
        assert_eq!(
            s.prefix.len(),
            0,
            "cancelled producer contributions must be withdrawn"
        );
        assert_eq!(&s.reqs[&3].seq.blocks[..reader.len()], &reader);
        s.check();
    }

    /// An activations request is a stateless reader that completes (Done, Length) once its prompt
    /// is fed, so it adopts the chain it read, as any other.
    #[test]
    fn automatic_an_activations_request_adopts_the_chain_it_read() {
        let whole = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(16);
        s.configure_prefix_cache(8);
        let mut t = 0;
        // Session 9 publishes one block.
        let (r, _rx, _c) = req(1, (1..=16).collect(), 1, 9);
        s.admit(r);
        run_all(&mut s, &whole, &[20], &mut t);
        let (tx, rx) = channel();
        let r = Request {
            activations: vec![0],
            ..Request::new((1..=17).collect(), 0)
        };
        s.admit(Req::new(2, r, tx, Arc::new(AtomicBool::new(false)), 1));
        t += 1;
        let plan = s.schedule(&whole, t);
        assert_eq!(plan.prefill, vec![(2, 16, 1)], "it reads the cached block");
        s.complete(&plan, Vec::new(), t);
        assert!(matches!(
            rx.try_iter().last(),
            Some(EngineEvent::Done { .. })
        ));
        s.release_session(9);
        assert_eq!(
            s.prefix.lookup((0, 0), &(1..=17).collect::<Vec<_>>()).len(),
            1
        );
        s.check();
    }

    #[test]
    fn automatic_adoption_grows_no_collection() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        let prompt: Vec<u32> = (0..65).collect();
        let (r, _, _) = req(1, prompt.clone(), 1, 9);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let held = s.parked[&9].blocks.clone();
        let adopted = |s: &Scheduler| s.prefix.sources().filter(|&source| source == 0).count();
        let before = (s.prefix.heap(), s.prefix.len());
        // Another namespace's or history's blocks are never adopted.
        s.prefix.adopt((1, 0), &prompt, &held);
        let mut other = prompt.clone();
        other[0] = 100;
        s.prefix.adopt((0, 0), &other, &held);
        assert_eq!(adopted(&s), 0);
        // Nor the block that holds the prompt's final token, as lookup never reuses it.
        s.prefix.adopt((0, 0), &prompt[..64], &held);
        assert_eq!(adopted(&s), 3);
        for _ in 0..1000 {
            s.prefix.adopt((0, 0), &prompt, &held);
        }
        assert_eq!(adopted(&s), 4);
        // No table grew: adoption only rewrites entries in place.
        assert_eq!((s.prefix.heap(), s.prefix.len()), before);
        s.check();
    }

    #[test]
    fn automatic_reclaims_before_preemption_and_bounds_metadata() {
        let mut s = Scheduler::new(16);
        s.configure_prefix_cache(usize::MAX);
        // The whole pool, evicted on demand: a full cache still leaves a pool-sized prompt room.
        assert_eq!(s.prefix.capacity(), 16);
        let limits = lim(Policy::DecodeFirst, 4, 128, 0.99);
        let mut t = 0;
        for id in 1..=8 {
            let (r, _, _) = req(id, vec![id as u32; 65], 1, 0);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
            assert!(s.prefix.len() <= 16);
        }
        assert!(s.prefix.evictions > 0);
        let (r, _, _) = req(9, vec![99; 239], 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(s.tot.preemptions, 0);
        s.check();
    }

    #[test]
    fn automatic_not_published_until_completion_and_errors_do_not_publish() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let (r, _, _) = req(1, (0..65).collect(), 1, 0);
        s.admit(r);
        let _planned = s.schedule(&limits, 1);
        assert_eq!(s.prefix.len(), 0);
        s.finish(1, Err(EngineError::Internal(1)), 2);
        assert_eq!(s.prefix.len(), 0);
        s.check();
    }

    #[test]
    fn observed_chunks_do_not_move_with_the_logits_budget() {
        // token_loss scores one text the same way whatever free memory sizes the logits budget at:
        // its chunk boundaries are fixed, so scoring one version twice gives one answer.
        let chunks = |rows: usize| {
            let mut s = Scheduler::new(256);
            let limits = Limits {
                logit_rows: rows,
                ..lim(Policy::DecodeFirst, 4, 512, 0.95)
            };
            let (mut r, _, _) = req(1, (0..300).collect(), 1, 0);
            r.observe = true;
            s.admit(r);
            let (mut t, mut seen) = (0, Vec::new());
            while !s.is_idle() {
                seen.extend(step(&mut s, &limits, &[90], &mut t).prefill);
            }
            seen
        };
        for rows in [OBSERVE_CHUNK + 4, 300, 4096] {
            assert_eq!(
                chunks(rows),
                [(1, 0, 128), (1, 128, 128), (1, 256, 44)],
                "{rows} rows"
            );
        }
    }

    #[test]
    fn automatic_observation_never_adopts_global_prefix() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        // Room to observe the whole 65-token prompt in one step: the 64-row logits budget would split it.
        let limits = Limits {
            logit_rows: 128,
            ..lim(Policy::DecodeFirst, 4, 512, 0.95)
        };
        let mut t = 0;
        let (r, _, _) = req(1, (0..65).collect(), 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let (mut r, _, _) = req(2, (0..65).collect(), 1, 0);
        r.observe = true;
        s.admit(r);
        let plan = s.schedule(&limits, 10);
        assert_eq!(plan.prefill, [(2, 0, 65)]);
        let mut rows = Vec::new();
        s.logits(&plan, &mut rows);
        assert_eq!(rows.iter().filter(|l| l.observe).count(), 65);
        s.finish(2, Err(EngineError::Cancelled), 11);
        s.check();
    }

    #[test]
    fn automatic_cancellation_withdraws_published_chunks_without_revoking_readers() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 32, 0.95);
        let mut t = 0;
        let (r, _, cancel) = req(1, (0..65).collect(), 2, 0);
        s.admit(r);
        step(&mut s, &limits, &[90], &mut t);
        let limits = lim(Policy::DecodeFirst, 4, 64, 0.95);
        let (r, _, _) = req(2, (0..65).collect(), 3, 0);
        s.admit(r);
        step(&mut s, &limits, &[90], &mut t);
        assert!(s.reqs[&2].cached > 0);
        let reader_blocks = s.reqs[&2].seq.blocks.clone();
        cancel.store(true, Ordering::Relaxed);
        let _plan = s.schedule(&limits, t + 1);
        assert_eq!(
            s.prefix.len(),
            0,
            "cancelled producer contributions must be withdrawn"
        );
        assert_eq!(
            &s.reqs[&2].seq.blocks[..reader_blocks.len()],
            &reader_blocks
        );
        s.check();
    }

    #[test]
    fn automatic_invalidation_keeps_readers_but_prevents_late_publication() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 32, 0.95);
        let mut t = 0;
        let (r, _, _) = req(1, (0..65).collect(), 2, 9);
        s.admit(r);
        step(&mut s, &limits, &[90], &mut t);
        assert_eq!(s.prefix.len(), 2);
        let owned = s.reqs[&1].seq.blocks.clone();
        s.invalidate_prefix_cache();
        assert_eq!(s.reqs[&1].seq.blocks, owned);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(s.prefix.len(), 0, "old generation must not republish");
        // A reload's carry leaves the invalidated park for the pool reset to drop.
        let carried = s.carry_out();
        assert!(carried.is_empty());
        s.reset_pool(128);
        for (session, p) in carried {
            s.carry_in(session, p);
        }
        let (r, rx, _) = req(2, (0..65).collect(), 1, 9);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(
            cached(&rx),
            0,
            "parked KV from incompatible generation cannot match"
        );
        s.check();
    }

    #[test]
    fn automatic_disabled_cache_preserves_legacy_session_reuse_on_performance_change() {
        let mut s = Scheduler::new(128);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        let (r, _, _) = req(1, (0..37).collect(), 1, 9);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        s.invalidate_prefix_cache(); // performance-only setting transition with caching disabled
        let (r, rx, _) = req(2, (0..38).collect(), 1, 9);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(cached(&rx), 37);
    }

    #[test]
    fn automatic_parked_blocks_count_unique_physical_ids() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 8, 512, 0.95);
        let mut t = 0;
        for id in 1..=4 {
            let (r, _, _) = req(id, (0..65).collect(), 1, id);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
        }
        assert_eq!(
            s.parked_blocks(),
            8,
            "four shared blocks plus four private tails"
        );
        assert_eq!(s.blocks.used(), 8);
        s.check();
    }

    #[test]
    fn automatic_release_stays_sticky_for_live_request_after_ring_wrap() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 4, 32, 0.95);
        let mut t = 0;
        let (r, _, _) = req(1, (0..65).collect(), 1, 9);
        s.admit(r);
        step(&mut s, &limits, &[90], &mut t);
        s.release_session(9);
        for session in 100..100 + RELEASED_RING as u64 {
            s.release_session(session);
        }
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(s.parked_tokens(9), 0);
        assert_eq!(
            s.prefix.len(),
            0,
            "live released request cannot resurrect global KV"
        );
    }

    #[test]
    fn automatic_cold_duplicate_prefixes_do_not_preempt_a_request_that_fits() {
        let mut s = Scheduler::new(32);
        s.configure_prefix_cache(8);
        let limits = lim(Policy::DecodeFirst, 2, 512, 0.95);
        let mut t = 0;
        let mut p1 = vec![1; 16];
        p1.extend([2; 17]);
        let mut p2 = vec![1; 16];
        p2.extend([3; 17]);
        let (r, _, _) = req(1, p1, 1, 0);
        s.admit(r);
        let (r, _, _) = req(2, p2, 479, 0);
        s.admit(r);
        // Both start cold in the same GPU step. The second must fit its full 512-token context
        // without retaining an unused duplicate canonical parent alongside its own root block.
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(
            s.tot.preemptions, 0,
            "idle canonical copies must not force recomputation"
        );
        assert_eq!(s.computed_prompt_tokens, 66);
        s.check();
    }

    #[test]
    fn automatic_shared_parking_keeps_host_metadata_bounded() {
        let mut s = Scheduler::new(32);
        s.configure_prefix_cache(8);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        let bound = s.blocks.total() * s.park_refs;
        for id in 1..=80 {
            let (r, _, _) = req(id, (0..64).collect(), 1, id);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
            let refs: usize = s.parked.values().map(|p| p.blocks.len()).sum();
            assert!(
                refs <= bound,
                "parked host metadata exceeds its reference budget: {refs}"
            );
            if id == 40 {
                // 160 references to the same 4 physical blocks: all of them stay parked, where
                // counting each reference against the pool kept only 8.
                assert_eq!(
                    s.n_parked(),
                    40,
                    "a shared prefix forced parked sequences out"
                );
            }
            s.check();
        }
        assert_eq!(
            s.parked_blocks(),
            4,
            "physical occupancy still counts shared blocks once"
        );
        assert_eq!(s.n_parked(), bound / 4);
        assert_eq!(s.parked_tokens(1), 0);
        assert_eq!(s.parked_tokens(80), 64);
    }

    #[test]
    fn automatic_failed_start_acquires_nothing() {
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let limits = lim(Policy::DecodeFirst, 8, 512, 0.95);
        let mut t = 0;
        let (r, _, _) = req(1, (0..65).collect(), 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let (r, _, _) = req(2, vec![90], 100, 0);
        s.admit(r);
        step(&mut s, &limits, &[90], &mut t);
        let (r, _, _) = req(3, (0..65).collect(), 1, 0);
        s.admit(r);
        let before = s.blocks.refs.clone();
        let mut reclaimed = 0;
        let tight = lim(Policy::DecodeFirst, 8, 512, 0.01);
        assert_eq!(s.start(3, 512, &tight, &mut reclaimed), Err(Denied::Kv));
        assert_eq!(s.blocks.refs, before);
        assert_eq!(reclaimed, 0);
        assert_eq!(s.reqs[&3].cached, 0);
        s.check();
    }

    proptest! {
        #[test]
        fn automatic_random_lifetimes(blocks in 4u32..32, lim in limits(), budget in background_rows(), hybrid in any::<bool>(), extra_slots in 0u32..3, spill in 0u8..4, states in 0usize..4096, ops in prop::collection::vec(op(), 1..100)) {
            let mut s = Scheduler::new(blocks); s.configure_prefix_cache(8); s.background_rows = budget;
            // Checkpoints of 4 bytes a token: none, a few or many.
            s.prefix.state_budget = states;
            // A hybrid model: the engine caps max_batch_seqs at its state slots, and may have more.
            if hybrid { s.set_state_slots(lim.max_batch_seqs as u32 + extra_slots); }
            // Parked KV to disk (serve's), parked states to host memory (a hybrid's), both or neither.
            if spill & 1 != 0 { s.kv_block_bytes = 64; s.kv_spill_bytes = 64 * 64; }
            if spill & 2 != 0 && hybrid { s.state_size = 64; s.spill_bytes = 64 * 3; }
            let mut t = 0; let mut next = 1;
            let mut handles = Vec::new();
            for op in ops {
                match op {
                    Op::Admit { observe, background, session, keep, new, max_tokens } => {
                        let mut prompt = vec![1; 17 + keep % 16];
                        prompt.extend(new.into_iter().take(16));
                        if prompt.len() + max_tokens as usize > blocks as usize * 16 { continue }
                        let snapshot = prompt.len() * (keep % 5) / 4;
                        let (mut r, rx, cancel) = req(next, prompt, max_tokens, session);
                        r.observe = observe;
                        r.class = class(background);
                        r.history_end = snapshot;
                        s.admit(r); handles.push((rx, cancel)); next += 1;
                    }
                    Op::Step { tokens } => { step(&mut s, &lim, &tokens, &mut t); }
                    Op::Cancel(i) => { if !handles.is_empty() { handles[i % handles.len()].1.store(true, Ordering::Relaxed); } }
                    Op::Release(session) => { s.release_session(session); }
                    Op::FinishStop(i) => { if !handles.is_empty() { s.finish_stop((i % handles.len()) as u64 + 1, t); } }
                }
                s.check();
            }
            for _ in 0..10_000 { if s.is_idle() { break } step(&mut s, &lim, &[2], &mut t); }
            prop_assert!(s.is_idle());
            for (rx, _) in handles {
                let events: Vec<_> = rx.try_iter().collect();
                prop_assert_eq!(events.iter().filter(|e| matches!(e, EngineEvent::Done { .. } | EngineEvent::Error(_))).count(), 1);
                prop_assert!(matches!(events.last(), Some(EngineEvent::Done { .. } | EngineEvent::Error(_))), "one terminal event last");
            }
        }
    }

    #[test]
    fn unchanged_waiting_completion_does_not_block_a_step() {
        use std::sync::mpsc::sync_channel;
        use std::time::Duration;
        let mut s = Scheduler::new(16);
        let limits = lim(Policy::DecodeFirst, 1, 512, 0.95);
        let (active, _events, _) = req(1, vec![1], 3, 0);
        s.admit(active);
        let plan = s.schedule(&limits, 2);
        s.complete(
            &plan,
            vec![(
                1,
                SampledToken {
                    id: 2,
                    logprob: 0.0,
                    top: Vec::new(),
                },
            )],
            3,
        );
        let (waiting, _waiting_events, _) = req(2, vec![3], 1, 0);
        let completion = waiting.completion.clone();
        s.admit(waiting);
        let held = completion.lock().unwrap();
        let (done_tx, done) = sync_channel(1);
        let worker = std::thread::spawn(move || {
            let plan = s.schedule(&limits, 4);
            s.complete(
                &plan,
                vec![(
                    1,
                    SampledToken {
                        id: 3,
                        logprob: 0.0,
                        top: Vec::new(),
                    },
                )],
                5,
            );
            done_tx.send(()).unwrap();
        });
        let progressed = done.recv_timeout(Duration::from_millis(100));
        drop(held);
        worker.join().unwrap();
        assert_eq!(
            progressed,
            Ok(()),
            "unchanged waiting metadata blocked a step"
        );
    }

    #[derive(Clone, Debug)]
    enum Op {
        /// Prompt as a prefix of a session's last history plus new tokens, or fresh.
        Admit {
            observe: bool,
            background: bool,
            session: u64,
            keep: usize,
            new: Vec<u32>,
            max_tokens: u32,
        },
        Step {
            tokens: Vec<u32>,
        },
        Cancel(usize),
        /// A caller's StopSeq acknowledgement, possibly for a request that already ended.
        FinishStop(usize),
        Release(u64),
    }

    fn op() -> impl Strategy<Value = Op> {
        prop_oneof![
            1 => (any::<bool>(), any::<bool>(), 0u64..4, 0usize..80, prop::collection::vec(0u32..12, 1..60), 1u32..12)
                .prop_map(|(observe, background, session, keep, new, max_tokens)| Op::Admit { observe, background, session, keep, new, max_tokens }),
            4 => prop::collection::vec(0u32..12, 64).prop_map(|tokens| Op::Step { tokens }),
            1 => any::<usize>().prop_map(Op::Cancel),
            1 => any::<usize>().prop_map(Op::FinishStop),
            1 => (1u64..4).prop_map(Op::Release),
        ]
    }

    fn class(background: bool) -> Class {
        if background {
            Class::Background
        } else {
            Class::Foreground
        }
    }

    /// The background budget: none, one row, or today's whole batch.
    fn background_rows() -> impl Strategy<Value = usize> {
        prop_oneof![Just(0), Just(1), Just(BACKGROUND_ROWS)]
    }

    fn limits() -> impl Strategy<Value = Limits> {
        (1usize..6, 1usize..48, 0u8..3, 0.80f64..0.99, 0usize..8).prop_map(
            |(seqs, chunk, p, w, spare)| {
                let policy =
                    [Policy::DecodeFirst, Policy::Balanced, Policy::PrefillFirst][p as usize];
                // An observation budget from one row a seat (the least the engine has) up.
                Limits {
                    logit_rows: seqs + spare,
                    ..lim(policy, seqs, chunk, w)
                }
            },
        )
    }

    thread_local! {
        /// Sessions whose next KV load fails partway, as [`step`] replays the engine.
        static FAILED_LOADS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
        /// The page file refusing the next plan's pages that leave (`Model::sync_pages` false).
        static REFUSED_PAGES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// Sessions whose next KV write to disk fails, as [`step`] replays the engine.
        static FAILED_WRITES: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
        /// The next plan's checkpoint files that fail to read back (`Checkpoint::read`).
        static UNREADABLE_CHECKPOINTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// One step, with `tokens` as what the model samples; checks every per-step invariant.
    fn step(s: &mut Scheduler, lim: &Limits, tokens: &[u32], t: &mut u64) -> StepPlan {
        *t += 1;
        let idle = s.is_idle();
        let parked_before = s.parked_blocks();
        let ready: Vec<(u64, u16)> = s
            .running
            .iter()
            .map(|id| &s.reqs[id])
            .filter(|r| r.seq.pending() == 1)
            .map(|r| (r.id, r.preemptions))
            .collect();
        let queued: Vec<(u64, u16)> = s
            .waiting
            .iter()
            .map(|id| (*id, s.reqs[id].preemptions))
            .collect();
        let mut plan = s.schedule(lim, *t);
        for (id, preemptions) in queued {
            assert!(
                s.reqs.get(&id).is_none_or(|r| r.preemptions == preemptions),
                "request {id} started and was taken back in one step"
            );
        }
        // The page file refusing this plan's pages, after the spills and before the loads, as the
        // engine's `move_kv` runs them.
        let refused = REFUSED_PAGES.get() && s.pages.as_ref().is_some_and(|p| !p.outs.is_empty());
        if refused {
            REFUSED_PAGES.set(false);
            s.pages.as_mut().unwrap().outs.clear();
            s.pages_lost(&mut plan, *t);
        }
        // The engine's read of a KV file failing partway (`kv_from_file`) for these sessions.
        let failing = FAILED_LOADS.with_borrow(|f| f.clone());
        for session in failing {
            if let Some(at) = s.kv_in.iter().position(|l| l.session == session) {
                let load = s.kv_in.remove(at);
                s.kv_load_failed(&load, &mut plan);
                FAILED_LOADS.with_borrow_mut(|f| f.retain(|&x| x != session));
            }
        }
        s.check();
        assert!(
            s.n_running() <= lim.max_batch_seqs,
            "running set over max_batch_seqs"
        );
        assert!(
            plan.decode.len() + plan.prefill.len() <= lim.max_batch_seqs,
            "too many sequences"
        );
        let budget = if lim.policy == Policy::Balanced {
            lim.prefill_chunk_tokens.saturating_sub(plan.decode.len())
        } else {
            lim.prefill_chunk_tokens
        };
        assert!(
            plan.prefill.iter().map(|p| p.2).sum::<usize>() <= budget,
            "over the token budget"
        );
        // A step that only moves parked KV out of the pool, or back into it, plans no rows; the
        // next starts on it.
        assert!(
            !plan.is_empty() || s.is_idle() || !s.kv_out.is_empty() || !s.kv_in.is_empty(),
            "work left but nothing planned"
        );
        if idle {
            assert_eq!(s.parked_blocks(), parked_before, "reclaim with no demand");
        }
        if plan.n_reclaimed > 0 {
            assert!(!plan.is_empty(), "parked blocks taken for nothing");
        }
        // Beside a foreground row, background rows decode only up to their budget.
        let rows = |c: Class| {
            plan.decode
                .iter()
                .filter(|id| s.reqs[id].class == c)
                .count()
        };
        let paused = rows(Class::Foreground) > 0 && rows(Class::Background) >= s.background_rows;
        assert!(
            rows(Class::Foreground) == 0 || rows(Class::Background) <= s.background_rows,
            "background rows past their budget beside a foreground row"
        );
        // Under every policy, a running sequence ready to decode decodes, unless cancelled or preempted
        // (it may restart at the head of the queue in the same step), or a background row the
        // budget paused.
        for (id, preemptions) in ready {
            assert!(
                s.reqs.get(&id).is_none_or(|r| plan.decode.contains(&id)
                    || r.preemptions > preemptions
                    || (r.class == Class::Background && paused)),
                "running sequence {id} starved"
            );
        }
        // The pages moved to the SSD: pool blocks to ghosts, copied before the step, so before the
        // step's restores write their blocks: none is a block a restore fills.
        let total = s.blocks.total() as u32;
        let loading: HashSet<u32> = (s.kv_in.iter())
            .flat_map(|l| l.blocks.iter().copied())
            .collect();
        if let Some(p) = s.pages.as_mut() {
            for &(b, g) in &p.outs {
                assert!(b < total && g >= total, "a page out from {b} to {g}");
                assert!(
                    !loading.contains(&b),
                    "a page out of {b} before its restore"
                );
            }
            p.outs.clear();
            (p.dirty, p.restart) = (false, false);
        }
        // KV out of the pool before anything else; this model tracks no KV bytes.
        for (spill, blocks) in s.take_kv_out() {
            assert!(!blocks.is_empty(), "an empty spill");
            let session = s.spill_session(spill).expect("a live spill");
            if FAILED_WRITES.with_borrow(|f| f.contains(&session)) {
                FAILED_WRITES.with_borrow_mut(|f| f.retain(|&x| x != session));
                s.kv_spilled(spill, None);
                continue;
            }
            let file = tempfile::tempfile().unwrap();
            file.set_len((blocks.len() * s.kv_block_bytes) as u64)
                .unwrap();
            s.kv_spilled(spill, Some(file));
        }
        for load in &s.kv_in {
            assert!(
                load.blocks.is_sorted(),
                "a restore's blocks rise: {:?}",
                load.blocks
            );
        }
        s.kv_in.clear();
        // Each row's state slot holds exactly the tokens before its first position, after the
        // spills, loads and copies (which run before the step, in that order) and the resets at
        // position 0. A checkpoint's bytes are the tokens its state was fed.
        for &(slot, session) in &plan.spills {
            let fed = s.shadow.get(&slot).map_or(&[][..], Vec::as_slice);
            let bytes = fed.iter().flat_map(|t| t.to_le_bytes()).collect();
            s.spilled(session, Some(bytes));
        }
        // The engine's read of a checkpoint's file failing, after the spills, as its loads run.
        let unread: Vec<_> = (plan.loads.iter())
            .filter(|(_, c)| UNREADABLE_CHECKPOINTS.get() && matches!(c, Checkpoint::File(..)))
            .cloned()
            .collect();
        for (slot, state) in &unread {
            UNREADABLE_CHECKPOINTS.set(false);
            s.checkpoint_load_failed(*slot, state, &mut plan);
        }
        plan.loads
            .retain(|(slot, _)| !unread.iter().any(|u| u.0 == *slot));
        for (slot, state) in &plan.loads {
            let state = state.to_vec().unwrap();
            let fed = state
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
            s.shadow.insert(*slot, fed.collect());
        }
        for &(from, to) in &plan.copies {
            let state = s.shadow.get(&from).cloned().unwrap_or_default();
            s.shadow.insert(to, state);
        }
        let decode = plan.decode.iter().map(|&id| (id, s.reqs[&id].seq.n_kv, 1));
        let fed: Vec<_> = decode.chain(plan.prefill.iter().copied()).collect();
        for (id, start, len) in fed {
            let r = &s.reqs[&id];
            // A row stops at its history end (with row snapshots, a row of the chunk takes it),
            // and one that starts there takes its snapshot or dropped it for want of a slot: else
            // the next turn recomputes the whole chat.
            let end = r.history_end;
            assert!(
                s.row_snapshots || !(start < end && end < start + len),
                "request {id} crosses its history end"
            );
            assert!(
                start != end || end == 0 || r.snap.is_some(),
                "request {id} took no snapshot"
            );
            if let Some(slot) = r.state_slot {
                let state = s.shadow.entry(slot).or_default();
                if start == 0 {
                    state.clear();
                }
                assert_eq!(state[..], r.seq.tokens[..start], "request {id}'s state");
                state.extend(&r.seq.tokens[start..start + len]);
            }
        }
        // A row snapshot leaves the state after that row of its sequence's chunk in its slot.
        for &(id, live, row, into) in &plan.row_snaps {
            let start = plan.prefill.iter().find(|p| p.0 == id).expect("a chunk").1;
            let state = s.shadow[&live][..start + row as usize + 1].to_vec();
            s.shadow.insert(into, state);
        }
        let mut rows = Vec::new();
        s.logits(&plan, &mut rows);
        assert!(
            rows.len() <= lim.logit_rows,
            "logits rows past the observation budget"
        );
        for l in rows.iter().filter(|l| l.observe) {
            s.reqs.get_mut(&l.id).expect("planned").next_obs = l.pos + 1; // as the engine reports it
        }
        let sampled: Sampled = rows
            .into_iter()
            .filter(|l| l.sample)
            .enumerate()
            .map(|(i, l)| {
                let id = l.id;
                let t = SampledToken {
                    id: tokens[i % tokens.len()],
                    logprob: 0.0,
                    top: Vec::new(),
                };
                (id, t)
            })
            .collect();
        s.complete(&plan, sampled, *t);
        s.check();
        for (slot, id, n) in std::mem::take(&mut s.cut_saves) {
            let fed: Vec<u8> = s.shadow[&slot]
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect();
            s.keep_cut(id, n, fed);
        }
        s.release_scratch();
        for (slot, block) in std::mem::take(&mut s.saves) {
            let fed: Vec<u8> = s.shadow[&slot]
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect();
            // As the engine saves them: to files where it may write to disk and they go to files.
            if s.kv_spill_bytes > 0 && crate::prefix::checkpoint_files() {
                if s.prefix.wants_checkpoint(block) && s.prefix.fits(fed.len()) {
                    let mut file = tempfile::tempfile().unwrap();
                    std::io::Write::write_all(&mut file, &fed).unwrap();
                    s.prefix.keep_file(block, file, fed.len());
                }
            } else if let Some(mut state) = s.prefix.reserve(fed.len()) {
                state.copy_from_slice(&fed);
                s.prefix.keep(block, state);
            }
        }
        for (new, old) in std::mem::take(&mut s.retire) {
            s.prefix.retire_checkpoint(new, old);
        }
        for p in s.parked.values() {
            if let Some(slot) = p.state {
                let state = s.shadow.get(&slot).map_or(&[][..], Vec::as_slice);
                assert_eq!(state, &p.tokens[..p.n_kv], "a parked state");
            }
            if let Some(host) = &p.host {
                let fed = host.chunks_exact(4);
                let fed: Vec<u32> = fed
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                assert_eq!(fed, p.tokens[..p.n_kv], "a parked state in host memory");
            }
        }
        plan
    }

    fn run_all(s: &mut Scheduler, lim: &Limits, tokens: &[u32], t: &mut u64) {
        while !s.is_idle() {
            step(s, lim, tokens, t);
        }
    }

    /// Host-side scheduler cost and outcome of a seeded workload under `prefill_first` (#196):
    /// 48 requests arriving over time, mixed prompt and decode lengths, a third background and a
    /// quarter observed. Pools: 10 blocks and 4 seats (pressure), 5 blocks and 2 seats with
    /// one-token observed chunks (the #196 shape), and 1024 blocks (everything fits).
    /// Run in release: `cargo test --release -p larch-engine --lib -- --ignored --nocapture
    /// sched::tests::scheduler_pressure_workload`.
    #[test]
    #[ignore]
    fn scheduler_pressure_workload() {
        const CAP: u64 = 20_000;
        const REPS: u32 = 200;
        println!("pool|seats|seed|finished|steps|tok/step|p50|p99|preempt|recomputed|ns/step");
        for (pool, seats, chunk, logit_rows) in
            [(10u32, 4, 32, 6), (5, 2, 512, 2), (1024, 4, 32, 6)]
        {
            let lim = Limits {
                logit_rows,
                ..lim(Policy::PrefillFirst, seats, chunk, 0.95)
            };
            let most = (pool as usize * BLOCK_TOKENS - 10).min(150);
            for seed in 1u64..=5 {
                let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                let mut rnd = |n: u64| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x % n
                };
                let mut arrive = 0;
                let work: Vec<_> = (1..=48u64)
                    .map(|id| {
                        arrive += rnd(6);
                        let prompt = 8 + rnd(65.min(most as u64 / 2)) as usize;
                        let max = (1 + rnd(48) as u32).min((most - prompt) as u32);
                        let bg = rnd(3) == 0;
                        (id, arrive, prompt, max, bg, rnd(4) == 0)
                    })
                    .collect();
                let (mut ns, mut all_steps) = (0u128, 0u128);
                let mut out = String::new();
                for rep in 0..REPS {
                    let mut s = Scheduler::new(pool);
                    let (mut t, mut next, mut steps) = (0u64, 0, 0u64);
                    let mut live: Vec<(u64, Receiver<EngineEvent>)> = Vec::new();
                    let mut latency = Vec::new();
                    let mut rows = Vec::new();
                    while t < CAP && (next < work.len() || !s.is_idle()) {
                        while next < work.len() && work[next].1 <= t {
                            let (id, at, prompt, max, bg, observe) = work[next];
                            let (mut r, rx, _) = req(id, vec![(id % 5 + 1) as u32; prompt], max, 0);
                            r.observe = observe;
                            if bg {
                                r.class = Class::Background;
                            }
                            s.admit(r);
                            live.push((at, rx));
                            next += 1;
                        }
                        t += 1;
                        let clock = std::time::Instant::now();
                        let plan = s.schedule(&lim, t);
                        s.logits(&plan, &mut rows);
                        let sampled: Sampled = rows
                            .iter()
                            .filter(|l| l.sample)
                            .map(|l| {
                                let tok = SampledToken {
                                    id: 3,
                                    logprob: 0.0,
                                    top: Vec::new(),
                                };
                                (l.id, tok)
                            })
                            .collect();
                        for l in rows.iter().filter(|l| l.observe) {
                            s.reqs.get_mut(&l.id).expect("planned").next_obs = l.pos + 1;
                        }
                        s.complete(&plan, sampled, t);
                        ns += clock.elapsed().as_nanos();
                        steps += 1;
                        live.retain(|(at, rx)| {
                            let done = rx.try_iter().any(|e| matches!(e, EngineEvent::Done { .. }));
                            if done {
                                latency.push(t - at);
                            }
                            !done
                        });
                    }
                    if rep == 0 {
                        latency.sort_unstable();
                        let pct = |p: usize| {
                            latency
                                .get((latency.len().saturating_sub(1)) * p / 100)
                                .copied()
                                .unwrap_or(0)
                        };
                        let prompts: u64 = work.iter().map(|w| w.2 as u64).sum();
                        out = format!(
                            "{pool}|{seats}|{seed}|{}/{}|{}{}|{:.2}|{}|{}|{}|{}",
                            latency.len(),
                            work.len(),
                            steps,
                            if t >= CAP { " (cap)" } else { "" },
                            s.tot.gen_tokens as f64 / steps as f64,
                            pct(50),
                            pct(99),
                            s.tot.preemptions,
                            s.computed_prompt_tokens.saturating_sub(prompts),
                        );
                    }
                    all_steps += u128::from(steps);
                }
                println!("{out}|{}", ns / all_steps);
            }
        }
    }

    // 256 cases by default; PROPTEST_CASES sets more.
    proptest! {
        #[test]
        fn invariants(blocks in 4u32..24, lim in limits(), budget in background_rows(), hybrid in any::<bool>(), ops in prop::collection::vec(op(), 1..120)) {
            let mut s = Scheduler::new(blocks);
            s.background_rows = budget;
            // A hybrid model: the engine caps max_batch_seqs at its state slots.
            if hybrid { s.set_state_slots(lim.max_batch_seqs as u32); }
            let pool = blocks as usize * BLOCK_TOKENS;
            let (mut t, mut next) = (0u64, 1u64);
            let mut handles: Vec<(Receiver<EngineEvent>, Arc<AtomicBool>)> = Vec::new();
            let mut history: HashMap<u64, Vec<u32>> = HashMap::new();
            for op in ops {
                match op {
                    Op::Admit { observe, background, session, keep, new, max_tokens } => {
                        let mut prompt: Vec<u32> = history.get(&session).map_or(vec![], |h| h[..keep.min(h.len())].to_vec());
                        prompt.extend(new);
                        if prompt.len() + max_tokens as usize > pool {
                            continue; // admission's PromptTooLong
                        }
                        let (mut r, rx, cancel) = req(next, prompt.clone(), max_tokens, session);
                        r.observe = observe;
                        r.class = class(background);
                        r.history_end = prompt.len() * (keep % 5) / 4;
                        s.admit(r);
                        if session != 0 {
                            history.insert(session, prompt);
                        }
                        handles.push((rx, cancel));
                        next += 1;
                    }
                    Op::Step { tokens } => {
                        // D14: a request matched as it starts reuses ≤ the common prefix, ≤ n_kv and
                        // ≤ prompt.len() − 1 of its session's parked sequence.
                        let parked: HashMap<u64, (Vec<u32>, usize)> =
                            s.parked.iter().map(|(&ss, p)| (ss, (p.tokens.clone(), p.n_kv))).collect();
                        let queued: Vec<u64> = s.reqs.values().filter(|r| r.t_admit == 0).map(|r| r.id).collect();
                        step(&mut s, &lim, &tokens, &mut t);
                        for r in s.reqs.values().filter(|r| queued.contains(&r.id) && r.t_admit != 0) {
                            let prompt = &r.seq.tokens[..r.prompt_len];
                            match parked.get(&r.session) {
                                Some((tokens, n_kv)) => {
                                    let lcp = tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
                                    prop_assert!(r.cached <= lcp && r.cached <= *n_kv && r.cached < prompt.len());
                                    // A recurrent state is reused whole or not at all.
                                    prop_assert!(!hybrid || r.cached == 0 || r.cached == *n_kv);
                                }
                                None => prop_assert_eq!(r.cached, 0),
                            }
                        }
                    }
                    Op::Cancel(i) => {
                        if !handles.is_empty() {
                            handles[i % handles.len()].1.store(true, Ordering::Relaxed);
                        }
                    }
                    Op::FinishStop(i) => {
                        if !handles.is_empty() {
                            s.finish_stop((i % handles.len()) as u64 + 1, t); // ids count from 1
                            s.check();
                        }
                    }
                    Op::Release(session) => {
                        s.release_session(session);
                        prop_assert!(!s.parked.contains_key(&session), "release frees exactly that session");
                        s.check();
                    }
                }
            }
            // Every admitted request ends with exactly one Done or Error, as its last event.
            for _ in 0..10_000 {
                if s.is_idle() {
                    break;
                }
                step(&mut s, &lim, &[1, 2, 3], &mut t);
            }
            prop_assert!(s.is_idle(), "requests never finished");
            for (rx, _) in handles {
                let events: Vec<EngineEvent> = rx.try_iter().collect();
                let ends = events.iter().filter(|e| matches!(e, EngineEvent::Done { .. } | EngineEvent::Error(_))).count();
                prop_assert_eq!(ends, 1);
                let ends_last = matches!(events.last(), Some(EngineEvent::Done { .. } | EngineEvent::Error(_)));
                prop_assert!(ends_last);
            }
            // Parked blocks are all that is left in use.
            prop_assert_eq!(s.blocks.used(), s.parked_blocks());
        }
    }

    /// `usage.cached_tokens` of the request's Done event.
    fn cached(rx: &Receiver<EngineEvent>) -> u32 {
        match rx.try_iter().last() {
            Some(EngineEvent::Done { usage, .. }) => usage.cached_tokens,
            e => panic!("no Done: {e:?}"),
        }
    }

    /// D14: an 8k-token parked conversation under a 256-token request loses 16 trailing blocks, and its
    /// next turn reuses 8192 − 256 tokens.
    #[test]
    fn reclaim_keeps_prefix() {
        let lim = lim(Policy::DecodeFirst, 4, 8192, 0.95);
        let mut s = Scheduler::new(512); // exactly the conversation
        let mut t = 0;
        let conv: Vec<u32> = (0..8192).map(|i| i % 11 + 1).collect();
        let (r, rx, _c) = req(1, conv[..8191].to_vec(), 1, 9);
        s.admit(r);
        run_all(&mut s, &lim, &[conv[8191]], &mut t);
        assert!(matches!(
            rx.try_iter().last(),
            Some(EngineEvent::Done { .. })
        ));
        assert_eq!(s.parked_tokens(9), 8191); // the sampled token was never fed
        assert_eq!(s.blocks.used(), 512);

        let (r2, rx2, _c2) = req(2, vec![3; 255], 1, 0);
        s.admit(r2);
        run_all(&mut s, &lim, &[1], &mut t);
        assert!(matches!(
            rx2.try_iter().last(),
            Some(EngineEvent::Done { .. })
        ));
        let p = &s.parked[&9];
        assert_eq!(p.blocks.len(), 512 - 16, "lost exactly 16 trailing blocks");
        assert_eq!(p.n_kv, 8192 - 256);

        // The next turn shares the whole conversation (and fits the pool beside it).
        let mut next = conv[..8190].to_vec();
        next.push(4);
        let (r3, rx3, _c3) = req(3, next, 1, 9);
        s.admit(r3);
        run_all(&mut s, &lim, &[1], &mut t);
        assert_eq!(cached(&rx3), 8192 - 256);
    }

    /// Pages on the SSD for a pool of 64 blocks: first 4 and newest 4 pages kept, a page store of 8
    /// cells a block, 4 cells at least, one index group, 4 ghosts' pooled keys a cell.
    fn paged(cache: usize) -> Scheduler {
        paged_with(cache, 4)
    }

    /// [`paged`] with a page store of `cells` cells at least.
    fn paged_with(cache: usize, cells: u32) -> Scheduler {
        let mut s = Scheduler::new(64);
        s.configure_prefix_cache(cache);
        let spec = PageSpec {
            first_pages: 4,
            last_pages: 4,
            cells_per_block: 8,
            cache_cells: cells,
            plane_groups: 1,
            ghosts_per_cell: 4,
            outside_bytes: 0,
            outside_page_bytes: 0,
            outside_plane_bytes: 0,
        };
        s.enable_pages(spec, 256);
        s
    }

    /// A hybrid's turn that ends with its oldest pages on the SSD parks its KV and its state at the
    /// same token, the history end, wherever in a block that is: a state ahead of its KV would read
    /// the tokens between them twice.
    #[test]
    fn a_history_end_among_pages_on_the_ssd_parks_with_its_state() {
        let lim = lim(Policy::DecodeFirst, 1, 256, 0.95);
        for end in [592, 590, 577] {
            let mut s = paged(0);
            s.set_state_slots(2);
            let mut t = 0;
            let (mut r, rx, _c) = req(1, (0..600).map(|i| i % 23 + 1).collect(), 1500, 9);
            r.history_end = end;
            s.admit(r);
            let mut paged = false;
            while !s.is_idle() {
                step(&mut s, &lim, &[30], &mut t);
                paged |= s.pages_live();
            }
            assert!(matches!(
                rx.try_iter().last(),
                Some(EngineEvent::Done { .. })
            ));
            let p = &s.parked[&9];
            let state = s.shadow[&p.state.unwrap()].len();
            assert!(paged);
            assert_eq!((p.n_kv, state), (end, end));
        }
    }

    /// A chat past the pool moves its oldest pages to the SSD instead of stopping, its first and
    /// newest pages kept; its next turn reuses all of it, pages on the SSD included; another chat
    /// then takes the pool back from it parked; with the prefix cache on, the cache lets go of the
    /// pages that leave.
    #[test]
    fn a_chat_past_the_pool_moves_its_oldest_pages_to_the_ssd() {
        for cache in [0, 32] {
            let lim = lim(Policy::DecodeFirst, 4, 256, 0.95);
            let mut s = paged(cache);
            let mut t = 0;
            let conv: Vec<u32> = (0..2000).map(|i| i % 13 + 1).collect();
            let (r, rx, _c) = req(1, conv.clone(), 40, 9);
            s.admit(r);
            run_all(&mut s, &lim, &[2], &mut t);
            assert!(matches!(
                rx.try_iter().last(),
                Some(EngineEvent::Done { .. })
            ));
            assert_eq!(s.tot.preemptions, 0, "cache {cache}");
            let p = &s.parked[&9];
            assert!(s.blocks.in_pool(&p.blocks) <= 64 && p.blocks.len() > 120);
            assert!(s.pages_live());
            // Its pages on the SSD hold no pool block.
            assert_eq!(
                s.parked_blocks(),
                s.blocks.in_pool(&p.blocks),
                "cache {cache}"
            );
            let n_kv = p.n_kv;

            let mut next = p.tokens.clone();
            next.extend([3, 4, 5]);
            let (r, rx, _c) = req(2, next, 30, 9);
            s.admit(r);
            run_all(&mut s, &lim, &[2], &mut t);
            assert_eq!(cached(&rx) as usize, n_kv, "cache {cache}");
            assert_eq!(s.tot.preemptions, 0, "cache {cache}");

            let (r, rx, _c) = req(3, vec![6; 500], 20, 5);
            s.admit(r);
            run_all(&mut s, &lim, &[2], &mut t);
            assert!(matches!(
                rx.try_iter().last(),
                Some(EngineEvent::Done { .. })
            ));
            // The next plan gives the page store's blocks back once no ghost lives.
            if !s.pages_live() {
                step(&mut s, &lim, &[2], &mut t);
                let p = s.pages.as_ref().unwrap();
                assert!(p.cache.is_empty() && p.plane.is_empty());
            }
        }
    }

    /// A kept turn whose KV moved to a file comes back past the pool (with no prefix cache, and with
    /// a chat decoding beside it): the start's restored blocks get their bytes only after the step's
    /// page copies (the step harness checks), so its pages leave the step after; both finish.
    #[test]
    fn a_restored_turn_pages_out_only_once_its_restore_ran() {
        for beside in [false, true] {
            let lim = lim(Policy::DecodeFirst, 4, 256, 0.95);
            let mut s = paged(0);
            (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
            let mut t = 0;
            // 56 blocks of history, kept.
            let history: Vec<u32> = (0..896).map(|i| i % 17 + 1).collect();
            let (r, _rx, _c) = req(1, history.clone(), 1, 9);
            s.admit(r);
            run_all(&mut s, &lim, &[2], &mut t);
            // Another chat takes the pool: the kept turn's KV moves to its file.
            let (r, _rx, _c) = req(2, vec![6; 600], 1, 5);
            s.admit(r);
            run_all(&mut s, &lim, &[2], &mut t);
            assert!(s.parked[&9].kv.is_some(), "the history moved out");
            let p = &s.parked[&9];
            let mut next = p.tokens.clone();
            next.extend((0..160).map(|i| i % 7 + 30));
            let rx_beside = beside.then(|| {
                let (r, rx, _c) = req(3, vec![8; 20], 200, 0);
                s.admit(r);
                step(&mut s, &lim, &[2], &mut t);
                rx
            });
            let (r, rx, _c) = req(4, next, 20, 9);
            s.admit(r);
            run_all(&mut s, &lim, &[2], &mut t);
            // It reads its history back from the file, not again.
            let reused = cached(&rx);
            assert!(reused >= 800, "beside {beside}: {reused}");
            if let Some(rx) = rx_beside {
                cached(&rx);
            }
            assert!(s.pages_live(), "beside {beside}: no page left");
        }
    }

    /// One chat's prompt past the pool, where the prefix cache may hold nearly the whole pool and
    /// the page store needs more blocks than the pages the cache does not hold: the blocks the cache
    /// took from its first chunks leave for the SSD with the rest (the cache lets go of them) and it
    /// finishes, whether its session keeps it or not.
    #[test]
    fn a_long_prompt_moves_its_own_cached_pages_to_the_ssd() {
        // The cache holds half the pool at most (32 blocks); a store of 30 cache blocks and one
        // plane block passes the 28 pages it does not hold.
        for (cache, session) in [(24, 0), (32, 0), (32, 9)] {
            let lim = lim(Policy::DecodeFirst, 4, 128, 0.95);
            let mut s = paged_with(cache, 240);
            let mut t = 0;
            let prompt: Vec<u32> = (0..2000).map(|i| i % 19 + 1).collect();
            let (r, rx, _c) = req(1, prompt, 20, session);
            s.admit(r);
            run_all(&mut s, &lim, &[2], &mut t);
            cached(&rx);
            assert_eq!(s.tot.preemptions, 0, "cache {cache}, session {session}");
        }
    }

    /// A pinned document's own read past the pool, where the pin may hold all but a turn's room of
    /// it: its pinned pages cannot leave, and a pin's read makes no pin go cold, so once its next
    /// chunk finds no block it ends with the length it reached rather than wait forever.
    #[test]
    fn a_pin_read_its_pinned_pages_cannot_make_room_for_ends() {
        let lim = lim(Policy::DecodeFirst, 4, 128, 0.95);
        let mut s = paged_with(32, 240);
        s.prefix.turn_blocks = 8;
        let mut t = 0;
        let doc: Vec<u32> = (0..2000).map(|i| i % 29 + 1).collect();
        s.prefix.pin(1, 0, doc.clone());
        let (r, rx, _c) = req(1, doc, 1, 0);
        s.admit(r);
        run_all(&mut s, &lim, &[2], &mut t);
        match rx.try_iter().last() {
            Some(EngineEvent::Error(EngineError::PromptTooLong { tokens, limit })) => {
                assert_eq!(tokens, 2000);
                assert!(limit > 0 && limit < 2000, "{limit}");
            }
            e => panic!("{e:?}"),
        }
        assert!(s.is_idle());
    }

    /// The page file refusing a write (a full disk) ends only the chat whose pages they were, with
    /// its own error; the chat beside it finishes, every page is free, and a later chat past the
    /// pool pages out again (the store starts over).
    #[test]
    fn a_refused_page_write_ends_only_its_own_chat() {
        let lim = lim(Policy::DecodeFirst, 4, 128, 0.95);
        let mut s = paged(0);
        let mut t = 0;
        let (r, rx_short, _c1) = req(1, vec![4; 40], 300, 0);
        s.admit(r);
        step(&mut s, &lim, &[2], &mut t);
        let long: Vec<u32> = (0..1500).map(|i| i % 23 + 1).collect();
        let (r, rx_long, _c2) = req(2, long.clone(), 20, 7);
        s.admit(r);
        REFUSED_PAGES.set(true);
        run_all(&mut s, &lim, &[2], &mut t);
        assert!(!REFUSED_PAGES.get(), "no page left the pool");
        match rx_long.try_iter().last() {
            Some(EngineEvent::Error(EngineError::Internal(c))) => {
                assert_eq!(c, crate::invalid::PAGE_FILE)
            }
            e => panic!("{e:?}"),
        }
        cached(&rx_short);
        assert!(!s.pages_live() && !s.parked.contains_key(&7));
        let (r, rx, _c3) = req(3, long, 20, 8);
        s.admit(r);
        run_all(&mut s, &lim, &[2], &mut t);
        cached(&rx);
        assert!(s.pages_live());
    }

    /// The last page on the SSD going while no plan follows (the request cancelled mid-answer, or
    /// a parked chat's session released) leaves the page store's blocks for the idle settle, which
    /// gives them back and owes the model the sync that stops its store.
    #[test]
    fn the_page_store_goes_once_idle_after_the_last_page() {
        let lim = lim(Policy::DecodeFirst, 4, 128, 0.95);
        for release in [false, true] {
            let mut s = paged(0);
            let mut t = 0;
            let long: Vec<u32> = (0..1500).map(|i| i % 23 + 1).collect();
            let (r, rx, cancel) = req(1, long, 400, 7);
            s.admit(r);
            while !s.pages_live() || release && !s.is_idle() {
                step(&mut s, &lim, &[2], &mut t);
            }
            match release {
                true => {
                    cached(&rx);
                    s.release_session(7);
                }
                false => {
                    cancel.store(true, Ordering::Relaxed);
                    step(&mut s, &lim, &[2], &mut t);
                }
            }
            assert!(s.is_idle() && !s.pages_live(), "release {release}");
            let p = s.pages.as_ref().unwrap();
            assert!(
                !p.cache.is_empty(),
                "release {release}: nothing to give back"
            );
            assert!(s.settle_idle_pages(), "release {release}");
            let p = s.pages.as_ref().unwrap();
            assert!(p.cache.is_empty() && p.plane.is_empty() && p.restart);
            s.check();
        }
    }

    /// Two chats past the pool with the prefix cache off: one holds pages on the SSD at a time and
    /// the other waits or is taken back, and both finish, admitted in either order, together as
    /// prompts or the second beside the first's decode rows. Once both sessions end, no page is on
    /// the SSD, and the next plan gives the page store's blocks back.
    #[test]
    fn two_chats_past_the_pool_both_finish() {
        for (first, mixed) in [(1, false), (2, false), (1, true), (2, true)] {
            let lim = lim(Policy::DecodeFirst, 4, 128, 0.95);
            let mut s = paged(0);
            let mut t = 0;
            let prompt = |c: u32, n: u32| (0..n).map(|i| c * 1000 + i % 23 + 1).collect::<Vec<_>>();
            let chats = [(1, prompt(1, 1500), 1), (2, prompt(2, 1200), 2)];
            let order: Vec<_> = match first {
                1 => chats.iter().collect(),
                _ => chats.iter().rev().collect(),
            };
            let mut rxs = Vec::new();
            for (k, (id, p, session)) in order.into_iter().enumerate() {
                let (r, rx, _c) = req(*id, p.clone(), 40, *session);
                s.admit(r);
                rxs.push(rx);
                if mixed && k == 0 {
                    // The first one's prompt is in, and it decodes.
                    while s.reqs.values().any(|r| r.seq.pending() > 1) {
                        step(&mut s, &lim, &[2], &mut t);
                    }
                    step(&mut s, &lim, &[2], &mut t);
                }
            }
            run_all(&mut s, &lim, &[2], &mut t);
            for rx in &rxs {
                cached(rx);
            }
            s.release_session(1);
            s.release_session(2);
            assert!(!s.pages_live(), "first {first}, mixed {mixed}");
            let (r, rx, _c) = req(3, vec![5; 30], 2, 0);
            s.admit(r);
            run_all(&mut s, &lim, &[2], &mut t);
            cached(&rx);
            let p = s.pages.as_ref().unwrap();
            assert!(p.cache.is_empty() && p.plane.is_empty());
        }
    }

    /// D14 partial_block: n_kv not a multiple of 16 through park, match and reclaim.
    #[test]
    fn partial_block() {
        let lim = lim(Policy::DecodeFirst, 4, 64, 0.99);
        let mut s = Scheduler::new(8);
        let mut t = 0;
        let (r, _rx, _c) = req(1, (1..=37).collect(), 1, 5);
        s.admit(r);
        run_all(&mut s, &lim, &[99], &mut t);
        let p = &s.parked[&5];
        assert_eq!((p.n_kv, p.blocks.len()), (37, 3));
        // Match: 37 common tokens, then a new one; reuse keeps the partial third block.
        let mut prompt: Vec<u32> = (1..=37).collect();
        prompt.push(50);
        let (r2, rx2, _c2) = req(2, prompt, 1, 5);
        s.admit(r2);
        run_all(&mut s, &lim, &[99], &mut t);
        assert_eq!(cached(&rx2), 37);
        assert_eq!(s.parked[&5].n_kv, 38);
        // Reclaim one block: 38 tokens in 3 blocks become 32 in 2.
        let (r3, _rx3, _c3) = req(3, vec![1; 16 * 6 - 1], 1, 0);
        s.admit(r3);
        run_all(&mut s, &lim, &[1], &mut t);
        let p = &s.parked[&5];
        assert_eq!((p.n_kv, p.blocks.len(), p.tokens.len()), (32, 2, 32));
        s.check();
    }

    /// D14: a parked conversation is never touched while nothing else needs the memory, even above
    /// the watermark.
    #[test]
    fn no_demand_no_reclaim() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(64);
        let mut t = 0;
        let (r, _rx, _c) = req(1, (0..1000).map(|i| i % 50 + 8).collect(), 1, 7);
        s.admit(r);
        run_all(&mut s, &lim, &[1], &mut t);
        assert_eq!(s.parked[&7].blocks.len(), 63); // 98 % of the pool
        let plan = step(&mut s, &lim, &[1], &mut t);
        assert_eq!((plan.n_reclaimed, s.parked[&7].blocks.len()), (0, 63));
    }

    /// A reclaim that cannot cover the request takes nothing; the request waits.
    #[test]
    fn failed_reclaim_keeps_parked() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.99);
        let mut s = Scheduler::new(10);
        let mut t = 0;
        let (r, _rx, _c) = req(1, (0..30).map(|i| i % 50 + 8).collect(), 1, 5);
        s.admit(r);
        run_all(&mut s, &lim, &[1], &mut t);
        assert_eq!(s.parked[&5].blocks.len(), 2);
        // A holds 7 blocks; B needs 4, and free (1) plus parked (2) cannot make that.
        let (a, _ra, _ca) = req(2, (0..100).map(|i| i % 50 + 8).collect(), 40, 0);
        s.admit(a);
        step(&mut s, &lim, &[1], &mut t);
        let (b, _rb, _cb) = req(3, (0..50).map(|i| i % 50 + 8).collect(), 1, 0);
        s.admit(b);
        let plan = step(&mut s, &lim, &[1], &mut t);
        assert!(!plan.prefill.iter().any(|p| p.0 == 3), "B cannot start");
        assert_eq!((plan.n_reclaimed, s.parked[&5].blocks.len()), (0, 2));
    }

    /// Each plan says why requests that never started still wait: too few KV blocks, every seat
    /// taken, or anything else (here the prompt budget); nothing once none waits. A running
    /// sequence preempted for blocks counts apart from one a cut of `max_batch_seqs` sends back.
    #[test]
    fn the_plan_says_why_the_queue_waits() {
        let denied = |blocks: u32, lim: Limits, n: u64| {
            let mut s = Scheduler::new(blocks);
            for id in 1..=n {
                let (r, _, _) = req(id, (0..64).collect(), 4, 0);
                s.admit(r);
            }
            let plan = s.schedule(&lim, 1);
            (plan.denied, s.unstarted())
        };
        let roomy = lim(Policy::DecodeFirst, 8, 512, 0.95);
        // 64 tokens take 4 of 8 blocks; a second start would pass the watermark.
        assert_eq!(denied(8, roomy, 3), (Some(Denied::Kv), 2));
        assert_eq!(
            denied(64, lim(Policy::DecodeFirst, 1, 512, 0.95), 3),
            (Some(Denied::Seats), 2)
        );
        assert_eq!(
            denied(64, lim(Policy::DecodeFirst, 8, 64, 0.95), 3),
            (Some(Denied::Other), 2)
        );
        assert_eq!(denied(64, roomy, 3), (None, 0));
        // Two sequences on 9 blocks: the first to grow past its fourth block takes the last one,
        // and the other is preempted for one.
        let mut s = Scheduler::new(9);
        for id in 1..=2 {
            let (r, _, _) = req(id, (0..64).collect(), 40, 0);
            s.admit(r);
        }
        let (full, mut t) = (lim(Policy::DecodeFirst, 8, 512, 1.0), 0);
        let preempted = (0..40)
            .map(|_| step(&mut s, &full, &[1], &mut t))
            .find(|plan| plan.n_preempted > 0)
            .expect("a preemption");
        assert_eq!(preempted.preempted_for_blocks, preempted.n_preempted);
    }

    /// 4.5: max_batch_seqs bounds the running set under every policy, and a live cut preempts the
    /// newest sequences on the next step.
    #[test]
    fn max_batch_seqs_bounds_the_running_set() {
        for policy in [Policy::DecodeFirst, Policy::Balanced, Policy::PrefillFirst] {
            let mut s = Scheduler::new(64);
            let mut t = 0;
            let rxs: Vec<_> = (0..6)
                .map(|i| {
                    let (r, rx, _) = req(10 + i, vec![2, 3, 4], 20, 0);
                    s.admit(r);
                    rx
                })
                .collect();
            for _ in 0..3 {
                step(&mut s, &lim(policy, 4, 512, 0.95), &[1], &mut t);
            }
            assert_eq!(s.n_running(), 4);
            let plan = step(&mut s, &lim(policy, 2, 512, 0.95), &[1], &mut t);
            assert_eq!((plan.n_preempted, s.n_running()), (2, 2));
            assert_eq!(plan.preempted_for_blocks, 0, "a cut is not short of memory");
            assert_eq!(plan.denied, Some(Denied::Seats));
            assert_eq!(s.running, vec![10, 11], "the newest went back to the queue");
            run_all(&mut s, &lim(policy, 2, 512, 0.95), &[1], &mut t);
            for rx in rxs {
                assert!(matches!(
                    rx.try_iter().last(),
                    Some(EngineEvent::Done { .. })
                ));
            }
        }
    }

    /// 9.3 step 4 under `prefill_first`: a running sequence decodes every step while a short request
    /// arrives every step.
    #[test]
    fn prefill_first_never_starves_decode() {
        let lim = lim(Policy::PrefillFirst, 8, 512, 0.95);
        let mut s = Scheduler::new(1024);
        let mut t = 0;
        let (r, _rx, _c) = req(1, vec![2, 3, 4], 1000, 0);
        s.admit(r);
        step(&mut s, &lim, &[1], &mut t);
        let mut keep = Vec::new();
        for i in 0..50 {
            let (r, rx, _) = req(100 + i, vec![2, 3, 4], 1, 0);
            s.admit(r);
            keep.push(rx);
            let plan = step(&mut s, &lim, &[1], &mut t);
            assert!(plan.decode.contains(&1), "no decode at step {i}");
            assert!(plan.prefill.iter().any(|p| p.0 == 100 + i));
        }
    }

    /// A long prompt's chunk beside a running decode row is followed by decode-only steps for half
    /// that chunk's step time, then the next chunk; with no decode row, chunks run back to back.
    #[test]
    fn decode_rows_run_alone_between_prompt_chunks() {
        let lim = lim(Policy::DecodeFirst, 8, 16, 0.95);
        let mut s = Scheduler::new(1024);
        s.decode_share = 0.5;
        let mut t = 0;
        let (r, _rx, _c) = req(1, vec![2, 3, 4], 1000, 0);
        s.admit(r);
        step(&mut s, &lim, &[1], &mut t);
        let (r, _rx2, _c2) = req(2, vec![5; 64], 1, 0);
        s.admit(r);
        let chunk = |p: &StepPlan| p.prefill.iter().any(|c| c.0 == 2);
        let ms = 1_000_000;
        t = 1000 * ms - 1; // step() adds 1
        assert!(
            chunk(&step(&mut s, &lim, &[1], &mut t)),
            "the first chunk joins at once"
        );
        t = 1100 * ms - 1; // that chunk's step took 100 ms: the decode row runs alone for 50 more
        let plan = step(&mut s, &lim, &[1], &mut t);
        assert!(plan.decode.contains(&1) && !chunk(&plan));
        t = 1150 * ms - 2;
        assert!(!chunk(&step(&mut s, &lim, &[1], &mut t)));
        assert!(chunk(&step(&mut s, &lim, &[1], &mut t)), "due at 1150 ms");
        // That chunk's step took 1 ns, under PACE_MIN_NS: the next chunk joins at once.
        assert!(chunk(&step(&mut s, &lim, &[1], &mut t)));
        // An idle minute after a chunk counts as PACE_MAX_NS, not a 30 s wait.
        t += 60_000 * ms;
        assert!(!chunk(&step(&mut s, &lim, &[1], &mut t)));
        t += PACE_MAX_NS / 2;
        assert!(chunk(&step(&mut s, &lim, &[1], &mut t)));
    }

    /// While pacing, a prompt beside a replying chat goes in BUSY_CHUNK pieces; alone, whole.
    #[test]
    fn a_prompt_beside_replies_goes_in_busy_chunks() {
        let lim = lim(Policy::DecodeFirst, 8, 2048, 0.95);
        let mut s = Scheduler::new(4096);
        s.decode_share = 0.25;
        let mut t = 0;
        let (r, _rx, _c) = req(1, vec![5; 1500], 1000, 0);
        s.admit(r);
        let plan = step(&mut s, &lim, &[1], &mut t);
        assert_eq!(plan.prefill, [(1, 0, 1500)], "alone: the whole prompt");
        let (r, _rx2, _c2) = req(2, vec![6; 1500], 1, 0);
        s.admit(r);
        let plan = step(&mut s, &lim, &[1], &mut t);
        assert!(plan.decode.contains(&1));
        assert_eq!(
            plan.prefill,
            [(2, 0, BUSY_CHUNK)],
            "beside a reply: a piece"
        );
    }

    /// A background request, as a pinned document's read is.
    fn background_req(id: u64, prompt: Vec<u32>) -> (Req, Receiver<EngineEvent>) {
        let (tx, rx) = channel();
        let r = Request {
            class: Class::Background,
            ..Request::new(prompt, 1)
        };
        (Req::new(id, r, tx, Arc::new(AtomicBool::new(false)), 1), rx)
    }

    /// A pin read beside a replying chat goes in BUSY_CHUNK pieces on any backend (the decode
    /// share is the Metal lane's alone) and is what the pacing waits for; any other background
    /// prompt, and a foreground one, goes whole and unpaced, as on dev.
    #[test]
    fn only_a_pin_read_beside_a_chat_goes_in_busy_chunks_on_any_backend() {
        let lim = lim(Policy::DecodeFirst, 8, 2048, 0.95);
        for kind in ["pin read", "background", "foreground"] {
            let mut s = Scheduler::new(4096);
            s.pin_share = 0.25;
            let mut t = 0;
            let (r, _rx, _c) = req(1, vec![5; 20], 1000, 0);
            s.admit(r);
            step(&mut s, &lim, &[1], &mut t);
            let prompt = vec![6; 1500];
            if kind == "pin read" {
                s.prefix.pin(1, 0, prompt.clone());
            }
            let (r, _rx2) = match kind {
                "foreground" => {
                    let (r, rx, _) = req(2, prompt, 1, 0);
                    (r, rx)
                }
                _ => background_req(2, prompt),
            };
            s.admit(r);
            let plan = step(&mut s, &lim, &[1], &mut t);
            assert!(plan.decode.contains(&1));
            let len = if kind == "pin read" { BUSY_CHUNK } else { 1500 };
            assert_eq!(plan.prefill, [(2, 0, len)], "{kind}");
            assert_eq!(s.chunk_at.is_some(), kind == "pin read", "{kind}");
        }
    }

    /// One Prefilled per prefill chunk, cumulative and counting the tokens a cache served, for a
    /// request that asked; none for an observed one, nor one that did not ask.
    #[test]
    fn prefill_progress_is_cumulative_and_counts_reused_tokens() {
        let lim = lim(Policy::DecodeFirst, 4, 32, 0.95);
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(24);
        let mut t = 0;
        let progress = |rx: &Receiver<EngineEvent>| -> Vec<(u32, u32)> {
            rx.try_iter()
                .filter_map(|e| match e {
                    EngineEvent::Prefilled { done, total } => Some((done, total)),
                    _ => None,
                })
                .collect()
        };
        let prompt: Vec<u32> = (1..=100).collect();
        let (mut r, rx, _) = req(1, prompt.clone(), 1, 0);
        r.progress = true;
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        assert_eq!(progress(&rx), [(32, 100), (64, 100), (96, 100), (100, 100)]);
        // The repeat reuses 96 tokens and computes the last 4: its one chunk reports all 100.
        let (mut r, rx, _) = req(2, prompt.clone(), 1, 0);
        r.progress = true;
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        assert_eq!(progress(&rx), [(100, 100)]);
        let (mut r, rx, _) = req(3, prompt.clone(), 1, 0);
        (r.observe, r.progress) = (true, true);
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        assert_eq!(progress(&rx), []);
        // A request that did not ask is sent none.
        let (r, rx, _) = req(4, prompt, 1, 0);
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        assert_eq!(progress(&rx), []);
    }

    /// A pinned chain stays past the cache's capacity and demand eviction until it is unpinned,
    /// and a pool short of the answer's room stops pinning more.
    #[test]
    fn a_pinned_chain_outlives_eviction_and_ends_with_its_pin() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(8);
        s.prefix.turn_blocks = 8;
        let mut t = 0;
        let doc: Vec<u32> = (0..320).map(|i| i % 200 + 1).collect();
        s.prefix.pin(1, 0, doc.clone());
        let (r, _rx, _) = req(1, doc.clone(), 1, 0);
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        // Twenty blocks, though the cache holds eight.
        assert_eq!(s.prefix.pinned(), 20);
        assert_eq!(s.prefix.chain((0, 0), &doc).len(), 20);
        // Other prompts fill and churn the eight it may evict; the chain stays.
        for id in 2..8u64 {
            let other: Vec<u32> = (0..80).map(|i| 300 + id as u32 * 100 + i).collect();
            let (r, _rx, _) = req(id, other, 1, 0);
            s.admit(r);
            run_all(&mut s, &lim, &[90], &mut t);
            assert_eq!(s.prefix.pinned(), 20, "request {id}");
            assert_eq!(s.prefix.chain((0, 0), &doc).len(), 20, "request {id}");
            s.check();
        }
        // A question after the document reuses it whole.
        let mut ask = doc.clone();
        ask.extend([7; 5]);
        let (r, rx, _) = req(9, ask, 1, 0);
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        assert_eq!(cached(&rx), 320);
        // The freed chain is evictable at once: the cache is down to its size.
        s.unpin(1);
        assert_eq!((s.prefix.pinned(), s.prefix.len()), (0, 8));
        s.check();
    }

    /// Beside a pin, a request that fits the pool leaves it alone (a small one, a pin's own read, a
    /// question sharing the pinned prefix); one whose own blocks exceed what is left runs anyway,
    /// and the pin goes cold for it.
    #[test]
    fn a_request_past_the_turn_room_beside_a_pin_runs_and_the_pin_goes_cold() {
        let lim = lim(Policy::DecodeFirst, 4, 4096, 0.95);
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(8);
        s.prefix.turn_blocks = 8;
        let mut t = 0;
        let doc: Vec<u32> = (0..320).map(|i| i % 200 + 1).collect();
        s.prefix.pin(1, 0, doc.clone());
        let (r, _rx, _) = req(1, doc.clone(), 1, 0);
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        assert_eq!(s.prefix.pinned(), 20);
        let small: Vec<u32> = (0..100).map(|i| 300 + i).collect();
        let (r, rx, _) = req(3, small, 1, 0);
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        assert_eq!(cached(&rx), 0);
        // The document's own blocks are the pin's, not the question's.
        let mut ask = doc;
        ask.extend((0..1700).map(|i| 300 + i % 500));
        let (r, rx, _) = req(4, ask, 1, 0);
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        assert!(matches!(
            rx.try_iter().last(),
            Some(EngineEvent::Done { .. })
        ));
        assert!(s.take_cold().is_empty());
        // 128 - 20 = 108 blocks are left: 1,728 tokens. One more block takes the pin.
        let big: Vec<u32> = (0..1730).map(|i| 300 + i % 500).collect();
        let (r, rx, _) = req(2, big, 1, 0);
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        assert!(matches!(
            rx.try_iter().last(),
            Some(EngineEvent::Done { .. })
        ));
        assert_eq!((s.take_cold(), s.prefix.pinned()), (vec![1], 0));
        s.check();
    }

    /// The blocks of a pinned document that a parked chat read are not room the chat would give: a
    /// start that counted them found the pool short once it took them.
    #[test]
    fn a_start_beside_a_chat_parked_on_a_pinned_document_takes_the_pin() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(64);
        s.configure_prefix_cache(usize::MAX);
        s.prefix.turn_blocks = 16;
        let mut t = 0;
        let mut run = |s: &mut Scheduler, r| {
            s.admit(r);
            run_all(s, &lim, &[90], &mut t);
        };
        // A 40-block document, and a chat that asked about it and parked.
        let doc: Vec<u32> = (0..640).map(|i| i % 190 + 1).collect();
        s.prefix.pin(1, 0, doc.clone());
        run(&mut s, req(1, doc.clone(), 1, 0).0);
        let (r, rx, _) = req(2, [&doc[..], &[5; 20]].concat(), 1, 7);
        run(&mut s, r);
        assert_eq!((s.prefix.pinned(), cached(&rx)), (40, 640));
        // One chat answers on 20 of the 24 blocks left, and another needs 7.
        s.admit(req(3, (0..310).map(|i| 300 + i % 90).collect(), 60, 0).0);
        step(&mut s, &lim, &[90], &mut 0);
        let (r, rx, _) = req(4, (0..100).map(|i| 500 + i).collect(), 1, 0);
        run(&mut s, r);
        assert!(matches!(
            rx.try_iter().last(),
            Some(EngineEvent::Done { .. })
        ));
        assert_eq!(s.prefix.pinned(), 0, "the pin went cold");
    }

    /// Chats' checkpoints keep the budget full, each evicting only what it needs; a saved document's
    /// import evicts them too, or it would be read from its start each time.
    #[test]
    fn a_hybrid_import_makes_room_for_its_checkpoint() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(256);
        s.set_state_slots(4);
        s.configure_prefix_cache(usize::MAX);
        s.prefix.turn_blocks = 16;
        // A fake state is 4 bytes a token, so two of these chats' 256-byte checkpoints fit.
        s.prefix.state_budget = 700;
        for id in 1..=3u32 {
            s.admit(req(id.into(), (0..65).map(|i| id * 100 + i).collect(), 1, 0).0);
            run_all(&mut s, &lim, &[90], &mut 0);
        }
        let held = |b: &u32| s.prefix.has_checkpoint(*b);
        assert_eq!(s.prefix.blocks().filter(held).count(), 2, "full");
        let doc: Vec<u32> = (0..64).collect();
        s.prefix.pin(10, 0, doc.clone());
        let blocks = s.alloc_pin(4).unwrap();
        let state: Vec<u8> = doc.iter().flat_map(|t| t.to_le_bytes()).collect();
        assert_eq!(
            s.publish_pin(10, 0, &doc, blocks, Some(state.into())).len(),
            4
        );
    }

    /// A chat that read a pinned document in again published it; closing that chat is not the pin's
    /// end.
    #[test]
    fn a_session_release_leaves_a_pinned_chain() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(usize::MAX);
        s.prefix.turn_blocks = 8;
        let doc: Vec<u32> = (0..320).map(|i| i % 200 + 1).collect();
        s.prefix.pin(1, 0, doc.clone());
        let turn = [&doc[..], &[9; 21]].concat();
        s.admit(req(2, turn.clone(), 1, 7).0);
        run_all(&mut s, &lim, &[90], &mut 0);
        assert_eq!((s.prefix.pinned(), s.prefix.len()), (20, 21));
        s.release_session(7);
        assert_eq!(s.prefix.pinned(), 20, "the document");
        assert_eq!(s.prefix.len(), 20, "and nothing of the chat's own");
    }

    /// A pin goes cold only when that makes the room: a request short of blocks that a live
    /// request holds waits for them, as without the pin, and the pin stays.
    #[test]
    fn a_pin_stays_when_live_requests_hold_the_room() {
        let lim = lim(Policy::DecodeFirst, 4, 4096, 0.95);
        let mut s = Scheduler::new(128);
        s.configure_prefix_cache(8);
        s.prefix.turn_blocks = 8;
        let mut t = 0;
        let doc: Vec<u32> = (0..320).map(|i| i % 200 + 1).collect();
        s.prefix.pin(1, 0, doc.clone());
        let (r, _rx, _) = req(1, doc, 1, 0);
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        // 108 blocks are left; the first request takes about 103 of them while it decodes, and
        // the second needs 30: the pin's 20 would not make that room, so it waits.
        let (a, rx_a, _) = req(2, (0..1600).map(|i| 300 + i % 500).collect(), 40, 0);
        let (b, rx_b, _) = req(3, (0..480).map(|i| 900 + i % 300).collect(), 1, 0);
        s.admit(a);
        s.admit(b);
        run_all(&mut s, &lim, &[90], &mut t);
        for rx in [rx_a, rx_b] {
            assert!(matches!(
                rx.try_iter().last(),
                Some(EngineEvent::Done { .. })
            ));
        }
        assert_eq!((s.take_cold(), s.prefix.pinned()), (vec![], 20));
        s.check();
    }

    /// A carried chain the cache takes only part of is kept on a dense model (its start is valid
    /// KV) and withdrawn on a hybrid, whose KV no one can read without the state after it; one
    /// the cache takes whole keeps its checkpoint, and a pool with no free blocks takes none.
    #[test]
    fn a_hybrid_pin_published_short_is_withdrawn() {
        let doc: Vec<u32> = (1..=48).collect();
        for (hybrid, capacity, kept) in [(true, 24, 3), (true, 1, 0), (false, 1, 1), (false, 24, 3)]
        {
            let mut s = Scheduler::new(64);
            if hybrid {
                s.set_state_slots(4);
            }
            s.configure_prefix_cache(capacity);
            // The pool passes no block as pinned, so only `capacity` bounds the cache.
            s.prefix.turn_blocks = 64;
            s.prefix.pin(1, 0, doc.clone());
            let got = s.carry_in_pin(1, 0, &doc, hybrid.then(|| vec![7; 4].into()));
            assert_eq!(got.len(), kept, "hybrid {hybrid}, capacity {capacity}");
            assert_eq!(s.prefix.chain((0, 0), &doc).len(), kept);
            assert_eq!(s.prefix.checkpointed(&got) > 0, hybrid && kept > 0);
            s.check();
        }
        let mut s = Scheduler::new(2);
        s.configure_prefix_cache(1);
        assert!(
            s.carry_in_pin(1, 0, &doc, None).is_empty(),
            "no free blocks"
        );
    }

    /// A hybrid's pin read keeps one state checkpoint at a time, at the last mark its chain has
    /// passed, so a partial export has the whole blocks to that mark and the state after them; the
    /// last one's goes only once the next is saved. A dense model's chain needs no state, and its
    /// partial export stops at the mark too.
    #[test]
    fn a_pin_read_keeps_one_checkpoint_at_its_last_mark() {
        let lim = lim(Policy::DecodeFirst, 4, 128, 0.95);
        let doc: Vec<u32> = (0..700).map(|i| i % 190 + 1).collect();
        for hybrid in [true, false] {
            let mut s = Scheduler::new(256);
            if hybrid {
                s.set_state_slots(4);
            }
            s.configure_prefix_cache(64);
            s.pin_mark = 256;
            s.prefix.turn_blocks = 8;
            s.prefix.pin(1, 0, doc.clone());
            let (r, _rx, _) = req(1, doc.clone(), 1, 0);
            s.admit(r);
            let mut t = 0;
            let mut marks = Vec::new();
            while !s.is_idle() {
                step(&mut s, &lim, &[90], &mut t);
                let (blocks, state) = s.pin_chain(0, &doc);
                if marks.last() != Some(&blocks.len()) && !blocks.is_empty() {
                    marks.push(blocks.len());
                    // Whole blocks to a multiple of the mark, with a state on a hybrid.
                    let done = s.prefix.chain((0, 0), &doc).len() < doc.len() / BLOCK_TOKENS;
                    if done {
                        assert_eq!(blocks.len() % 16, 0, "hybrid: {hybrid}");
                    }
                    assert_eq!(state.is_some(), hybrid, "hybrid: {hybrid}");
                    if hybrid {
                        // Of the marks, only the last holds a checkpoint.
                        let held = s.prefix.chain((0, 0), &doc);
                        let last = held.len() / 16 * 16;
                        let marks_held: Vec<_> = (0..held.len())
                            .filter(|&i| (i + 1) % 16 == 0 && s.prefix.has_checkpoint(held[i]))
                            .collect();
                        assert_eq!(marks_held, [last - 1], "{} blocks", held.len());
                    }
                }
            }
            // The chain is whole at the end, with the checkpoint at its last block on a hybrid.
            let (blocks, state) = s.pin_chain(0, &doc);
            assert_eq!(blocks.len(), 43, "hybrid: {hybrid}");
            assert_eq!(state.is_some(), hybrid);
            assert_eq!(&marks[..2], &[16, 32], "hybrid: {hybrid}: {marks:?}");
        }
    }

    /// A read's old mark checkpoint goes once the next is saved, unless another pin's chain ends on
    /// it; with that pin gone, it goes.
    #[test]
    fn retiring_a_mark_keeps_the_checkpoint_a_pin_ends_on() {
        let mut s = Scheduler::new(64);
        s.set_state_slots(2);
        s.configure_prefix_cache(32);
        s.prefix.turn_blocks = 4;
        let long: Vec<u32> = (0..64).collect();
        let (a_doc, b_doc) = (long[..33].to_vec(), long);
        s.prefix.pin(1, 0, a_doc.clone());
        s.prefix.pin(2, 0, b_doc.clone());
        let blocks = s.alloc_pin(4).unwrap();
        s.publish_pin(2, 0, &b_doc, blocks, Some(vec![2; 4].into()));
        let chain = s.prefix.chain((0, 0), &b_doc);
        assert_eq!(chain.len(), 4);
        // A ends on block 1, B's old mark; the new mark is block 3.
        s.prefix.keep(chain[1], vec![1; 4]);
        s.prefix.retire_checkpoint(chain[3], chain[1]);
        assert!(s.prefix.has_checkpoint(chain[1]), "A still ends on it");
        s.unpin(1);
        s.prefix.retire_checkpoint(chain[3], chain[1]);
        assert!(!s.prefix.has_checkpoint(chain[1]));
        assert!(s.prefix.has_checkpoint(chain[3]));
    }

    /// A pinned chain's checkpoint stays through checkpoint-budget pressure from other chats: a
    /// save that would need its bytes finds no room instead, and the others' go least recently
    /// used first.
    #[test]
    fn a_pinned_checkpoint_survives_budget_pressure() {
        let mut s = Scheduler::new(64);
        s.configure_prefix_cache(24);
        s.prefix.turn_blocks = 4;
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        let doc: Vec<u32> = (0..65).collect();
        s.prefix.pin(1, 0, doc.clone());
        let (r, _, _) = req(1, doc.clone(), 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let pinned = s.prefix.chain((0, 0), &doc);
        let other: Vec<u32> = (100..165).collect();
        let (r, _, _) = req(2, other.clone(), 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let chain = s.prefix.chain((0, 0), &other);
        assert_eq!((pinned.len(), chain.len()), (4, 4));
        s.prefix.keep(pinned[3], vec![1; 10]);
        s.prefix.state_budget = 25;
        let save = |s: &mut Scheduler, block: u32| match s.prefix.reserve(10) {
            Some(state) => {
                s.prefix.keep(block, state);
                true
            }
            None => false,
        };
        // Another chat's checkpoints fill the rest, then each new one replaces its oldest.
        assert!(save(&mut s, chain[0]) && save(&mut s, chain[1]));
        assert!(save(&mut s, chain[2]));
        assert!(!s.prefix.has_checkpoint(chain[0]) && s.prefix.has_checkpoint(chain[2]));
        assert!(save(&mut s, chain[3]));
        assert!(
            s.prefix.has_checkpoint(pinned[3]),
            "the pinned checkpoint stays"
        );
        // A reserve the pinned one leaves no room for evicts nothing on its way to None.
        s.prefix.state_budget = 25;
        let held: Vec<bool> = chain.iter().map(|&b| s.prefix.has_checkpoint(b)).collect();
        assert!(held.contains(&true));
        assert!(s.prefix.reserve(20).is_none());
        let after: Vec<bool> = chain.iter().map(|&b| s.prefix.has_checkpoint(b)).collect();
        assert_eq!(held, after);
        // A budget the pinned one fills leaves the others no room at all, and takes none of it.
        s.prefix.state_budget = 10;
        assert!(!save(&mut s, chain[0]));
        assert!(s.prefix.has_checkpoint(pinned[3]));
        // Unpinned, it is the others' to evict.
        s.unpin(1);
        s.prefix.state_budget = 10;
        s.prefix.checkpoint(chain[3]);
        assert!(save(&mut s, chain[0]));
        assert!(!s.prefix.has_checkpoint(pinned[3]));
    }

    /// While a pin holds the pool, other requests complete, whatever their number: the pin gives
    /// way when their blocks do not fit beside it.
    #[test]
    fn requests_beside_a_pin_complete_and_it_gives_way() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(64);
        s.configure_prefix_cache(32);
        s.prefix.turn_blocks = 16;
        let mut t = 0;
        let doc: Vec<u32> = (0..760).map(|i| i % 190 + 1).collect();
        s.prefix.pin(1, 0, doc.clone());
        let (r, _rx, _) = req(1, doc, 1, 0);
        s.admit(r);
        run_all(&mut s, &lim, &[90], &mut t);
        assert!(s.prefix.pinned() >= 40, "{}", s.prefix.pinned());
        // Eight chats of seven blocks each, for room of sixteen minus the pin's spill: four seats
        // want 28 blocks at once.
        let mut ends = Vec::new();
        for id in 2..10u64 {
            let prompt: Vec<u32> = (0..64).map(|i| 400 + id as u32 * 3 + i).collect();
            let (r, rx, _) = req(id, prompt, 40, 0);
            s.admit(r);
            ends.push(rx);
        }
        run_all(&mut s, &lim, &[90], &mut t);
        for rx in ends {
            let last = rx.try_iter().last();
            assert!(matches!(last, Some(EngineEvent::Done { .. })), "{last:?}");
        }
        assert_eq!((s.take_cold(), s.prefix.pinned()), (vec![1], 0));
        s.check();
    }

    /// A hybrid's pin read saves its state at the document's last whole block, even when the
    /// document ends on one: the question after it loads that state, not an earlier one.
    #[test]
    fn a_hybrid_pin_read_checkpoints_a_document_ending_on_a_block() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let doc: Vec<u32> = (1..=64).collect();
        let mut ask = doc.clone();
        ask.push(99);
        for (pinned, cached_tokens) in [(true, 64), (false, 48)] {
            let mut s = Scheduler::new(128);
            s.set_state_slots(4);
            s.configure_prefix_cache(24);
            let mut t = 0;
            if pinned {
                s.prefix.pin(1, 0, doc.clone());
            }
            let (r, _rx, _) = req(1, doc.clone(), 1, 0);
            s.admit(r);
            run_all(&mut s, &lim, &[90], &mut t);
            let (r, rx, _) = req(2, ask.clone(), 1, 0);
            s.admit(r);
            run_all(&mut s, &lim, &[90], &mut t);
            assert_eq!(cached(&rx), cached_tokens, "pinned: {pinned}");
        }
    }

    /// A hybrid's pin read of a document that ends on a block is read again (a reload, a second
    /// chat on it): the repeat looks up one token short, so the first read saved a state one
    /// block earlier too, and the repeat reuses all but that block.
    #[test]
    fn a_pin_read_ending_on_a_block_reads_again_from_the_block_before() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let doc: Vec<u32> = (1..=64).collect();
        let mut s = Scheduler::new(128);
        s.set_state_slots(4);
        s.configure_prefix_cache(24);
        s.prefix.pin(1, 0, doc.clone());
        let mut t = 0;
        for (id, reused) in [(1, 0), (2, 48), (3, 48)] {
            let (r, rx, _) = req(id, doc.clone(), 1, 0);
            s.admit(r);
            run_all(&mut s, &lim, &[90], &mut t);
            assert_eq!(cached(&rx), reused, "read {id}");
        }
    }

    /// #196: under `prefill_first` a decode row short of a block found the newer row's one-token
    /// observed chunk planned and preempted itself; its restart did the same to the other, forever.
    /// Now the older request is never preempted.
    #[test]
    fn two_observed_requests_never_preempt_each_other_forever() {
        let lim = Limits {
            logit_rows: 2,
            ..lim(Policy::PrefillFirst, 2, 512, 0.8)
        };
        let mut s = Scheduler::new(5);
        s.configure_prefix_cache(8);
        let mut t = 0;
        let (mut r, older, _) = req(1, vec![1; 40], 11, 0);
        r.observe = true;
        s.admit(r);
        for _ in 0..17 {
            step(&mut s, &lim, &[0; 64], &mut t);
        }
        let (mut r, newer, _) = req(2, vec![2; 40], 11, 0);
        r.observe = true;
        s.admit(r);
        for _ in 0..10_000 {
            if s.is_idle() {
                break;
            }
            step(&mut s, &lim, &[3], &mut t);
            let preemptions: Vec<_> = s.reqs.values().map(|r| (r.id, r.preemptions)).collect();
            assert!(
                s.reqs.get(&1).is_none_or(|r| r.preemptions == 0),
                "the older request was preempted: {preemptions:?}"
            );
        }
        assert!(s.is_idle(), "never idle");
        for rx in [older, newer] {
            assert!(matches!(
                rx.try_iter().last(),
                Some(EngineEvent::Done { .. })
            ));
        }
    }

    /// #196 without observation: under `prefill_first` a resumed turn's one-token remainder starts
    /// before the decode rows run, so it waits while it would take the block an older row needs.
    #[test]
    fn a_start_leaves_an_older_decode_row_its_next_block() {
        // A watermark of 1.0 lets the resumed turn take the pool's last free block.
        let lim = lim(Policy::PrefillFirst, 2, 512, 1.0);
        let mut s = Scheduler::new(4);
        let mut t = 0;
        let (r, _, _) = req(1, (0..32).collect(), 1, 9);
        s.admit(r);
        run_all(&mut s, &lim, &[1], &mut t);
        assert_eq!(s.parked[&9].blocks.len(), 2);
        let (r, older, _) = req(2, vec![2; 15], 20, 0);
        s.admit(r);
        step(&mut s, &lim, &[1], &mut t);
        step(&mut s, &lim, &[1], &mut t);
        let (r, newer, _) = req(3, (0..33).collect(), 1, 9);
        s.admit(r);
        // Request 2 needs its second block for position 16; request 3 needs the other two and its
        // session's parked two.
        let plan = step(&mut s, &lim, &[1], &mut t);
        assert_eq!((&plan.decode[..], plan.n_preempted), (&[2][..], 0));
        assert_eq!(s.waiting, [3]);
        run_all(&mut s, &lim, &[1], &mut t);
        for rx in [older, newer] {
            assert!(matches!(
                rx.try_iter().last(),
                Some(EngineEvent::Done { .. })
            ));
        }
    }

    /// 10.1.1 reset_race: a release while the turn runs is sticky; the late completion frees.
    #[test]
    fn release_during_a_turn_is_sticky() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(16);
        let mut t = 0;
        let (r, rx, _c) = req(1, (0..20).map(|i| i % 50 + 8).collect(), 6, 4);
        s.admit(r);
        step(&mut s, &lim, &[1], &mut t);
        s.release_session(4);
        run_all(&mut s, &lim, &[1], &mut t);
        assert!(matches!(
            rx.try_iter().last(),
            Some(EngineEvent::Done { .. })
        ));
        assert!(s.parked.is_empty());
        assert_eq!(s.blocks.used(), 0);
    }

    /// After a reload to a smaller window an answer ends at it, one past it ends now, a prompt that
    /// never fits is refused, and the rest are left as they were.
    #[test]
    fn a_smaller_window_ends_what_it_cannot_hold() {
        let mut s = Scheduler::new(64);
        let mut rx = Vec::new();
        for (id, prompt, max) in [(1, 10, 20), (2, 10, 90), (3, 50, 90), (4, 40, 90)] {
            let (r, events, _) = req(id, vec![1; prompt], max, 0);
            s.admit(r);
            rx.push(events);
        }
        assert_eq!((s.longest(16), s.longest(500)), (66, 140));
        let resting = Seq {
            tokens: vec![1; 300],
            ..Seq::default()
        };
        s.parked.insert(9, resting);
        assert_eq!(s.longest(16), 300 + super::CHAT_ROOM, "a chat at rest");
        s.parked.clear();
        let answering = s.req_mut(4).unwrap();
        answering.generated = 8;
        answering.seq.tokens.extend([2; 8]);
        assert!(s.hold_to_window(48, 0));
        assert_eq!(s.req(1).unwrap().max_tokens, 20);
        assert_eq!(s.req(2).unwrap().max_tokens, 38);
        assert!(s.req(3).is_none() && s.req(4).is_none());
        // The window grows back: each has what it asked for again, and no more.
        assert!(!s.hold_to_window(200, 0));
        assert_eq!(s.req(1).unwrap().max_tokens, 20);
        assert_eq!(s.req(2).unwrap().max_tokens, 90);
        let end = |rx: &std::sync::mpsc::Receiver<EngineEvent>| rx.try_iter().last();
        assert!(matches!(
            end(&rx[2]),
            Some(EngineEvent::Error(EngineError::PromptTooLong {
                tokens: 51,
                limit: 48
            }))
        ));
        let done = end(&rx[3]);
        assert!(matches!(
            done,
            Some(EngineEvent::Done {
                finish: Finish::Length,
                ..
            })
        ));
    }

    /// A request cancelled during its last step is not parked.
    #[test]
    fn cancelled_never_parks() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(16);
        let (r, rx, cancel) = req(1, vec![8, 9, 10], 1, 4);
        s.admit(r);
        let plan = s.schedule(&lim, 1);
        cancel.store(true, Ordering::Relaxed);
        let tok = SampledToken {
            id: 1,
            logprob: 0.0,
            top: Vec::new(),
        };
        s.complete(&plan, vec![(1, tok)], 1);
        assert!(matches!(
            rx.try_iter().last(),
            Some(EngineEvent::Done { .. })
        ));
        assert!(s.parked.is_empty() && s.blocks.used() == 0);
    }

    /// The span request `id` ended with.
    fn ended(s: &Scheduler, id: u64) -> RequestSpan {
        s.ended
            .iter()
            .find(|(sp, _)| sp.req_id == id)
            .expect("span")
            .0
    }

    /// A turn cancelled in the queue started nothing, so the next turn still reports the reload,
    /// as the session's second turn, with the Reload reclaim's id.
    #[test]
    fn a_queued_cancel_leaves_the_session_record() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(16);
        let mut t = 0;
        let (r, _rx, _c) = req(1, (1..=20).collect(), 2, 7);
        s.admit(r);
        run_all(&mut s, &lim, &[30], &mut t);
        s.reset_pool(16);
        let [reload] = s.reclaims[..] else {
            panic!("{:?}", s.reclaims)
        };
        let (r, _rx, cancel) = req(2, (1..=21).collect(), 2, 7);
        s.admit(r);
        cancel.store(true, Ordering::Relaxed);
        let (r, _rx, _c) = req(3, (1..=21).collect(), 2, 7);
        s.admit(r);
        run_all(&mut s, &lim, &[30], &mut t);
        assert_eq!(ended(&s, 2).turn_id, 0, "never started");
        let span = ended(&s, 3);
        assert_eq!(
            (span.turn_id, span.reuse_miss(), span.reclaim_id),
            (2, ReuseMiss::Reloaded, reload.reclaim_id)
        );
    }

    /// The next turn reports why the last one left no KV: a cancel, a release (which keeps the
    /// reload's reclaim id when the KV had already gone), and a prompt that leaves the lost history
    /// at its first token. Two turns of one session at once get two turn ids, and the next turn
    /// the one after both.
    #[test]
    fn each_lost_turn_reports_its_reason() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(16);
        let mut t = 0;
        let prompt: Vec<u32> = (1..=20).collect();
        let turn = |s: &mut Scheduler, t: &mut u64, id: u64, session: u64, prompt: &[u32]| {
            let (r, _rx, _c) = req(id, prompt.to_vec(), 2, session);
            s.admit(r);
            run_all(s, &lim, &[30], t);
            let span = ended(s, id);
            (span.turn_id, span.reuse_miss(), span.reclaim_id)
        };
        assert_eq!(turn(&mut s, &mut t, 1, 5, &prompt).0, 1);
        let (r, _rx, cancel) = req(2, prompt.clone(), 8, 5);
        s.admit(r);
        step(&mut s, &lim, &[30], &mut t);
        cancel.store(true, Ordering::Relaxed);
        run_all(&mut s, &lim, &[30], &mut t);
        let cancelled = (3, ReuseMiss::Cancelled, 0);
        assert_eq!(turn(&mut s, &mut t, 3, 5, &prompt), cancelled);
        s.release_session(5);
        let reset = (4, ReuseMiss::Reset, 0);
        assert_eq!(turn(&mut s, &mut t, 4, 5, &prompt), reset);

        turn(&mut s, &mut t, 5, 6, &prompt);
        s.reset_pool(16);
        let reload = s.reclaims.last().expect("reload").reclaim_id;
        s.release_session(6);
        let reset = (2, ReuseMiss::Reset, reload);
        assert_eq!(turn(&mut s, &mut t, 6, 6, &prompt), reset);

        turn(&mut s, &mut t, 7, 8, &prompt);
        s.reset_pool(16);
        let reload = s.reclaims.last().expect("reload").reclaim_id;
        let diverged = (2, ReuseMiss::PrefixDiverged, reload);
        assert_eq!(turn(&mut s, &mut t, 8, 8, &[99, 98]), diverged);

        for id in [9, 10] {
            let (r, _rx, _c) = req(id, prompt.clone(), 2, 8);
            s.admit(r);
        }
        run_all(&mut s, &lim, &[30], &mut t);
        assert_eq!((ended(&s, 9).turn_id, ended(&s, 10).turn_id), (3, 4));
        assert_eq!(turn(&mut s, &mut t, 11, 8, &prompt).0, 5);
    }

    /// A session whose parked KV went to bound parked metadata reports OverflowDrop.
    #[test]
    fn an_overflow_drop_reaches_the_next_turn() {
        let mut s = Scheduler::new(32);
        s.configure_prefix_cache(8);
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut t = 0;
        // One pool's worth of parked references: the tenth shared park goes past it.
        s.park_refs = 1;
        for id in 1..=10 {
            let (r, _, _) = req(id, (0..64).collect(), 1, id);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
        }
        assert_eq!(s.parked_tokens(1), 0);
        let (r, _, _) = req(11, (0..65).collect(), 1, 1);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let span = ended(&s, 11);
        assert_eq!(
            (span.turn_id, span.reuse_miss()),
            (2, ReuseMiss::OverflowDrop)
        );
    }

    /// Terminal events, spans and reuse agree for every end and keep_kv setting (10.1.1).
    #[test]
    fn terminal_rows() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        for end in [
            Some(Finish::Eos),
            Some(Finish::Length),
            Some(Finish::StopSeq),
            None,
        ] {
            for keep in [true, false] {
                let mut s = Scheduler::new(16);
                let mut t = 0;
                // Turn 1 parks [1, 2, 3, 20]; 21 was sampled last, so it was never fed.
                let (r, _rx1, _c1) = req(1, vec![1, 2, 3], 2, 5);
                s.admit(r);
                step(&mut s, &lim, &[20], &mut t);
                step(&mut s, &lim, &[21], &mut t);
                assert_eq!(s.parked[&5].tokens, [1, 2, 3, 20], "{end:?} keep={keep}");
                // Turn 2 re-sends the history plus 30, reuses 4 tokens and samples 40, 41, then 42
                // (STOP for Eos).
                let max_tokens = if end == Some(Finish::Length) { 3 } else { 100 };
                let (mut r, rx, cancel) = req(2, vec![1, 2, 3, 20, 21, 30], max_tokens, 5);
                r.keep_kv = keep;
                s.admit(r);
                let last = if end == Some(Finish::Eos) { STOP } else { 42 };
                for tok in [40, 41, last] {
                    step(&mut s, &lim, &[tok], &mut t);
                }
                match end {
                    // The caller matched a stop string on 42: acknowledged before 42 is fed.
                    Some(Finish::StopSeq) => s.finish_stop(2, t),
                    None => {
                        cancel.store(true, Ordering::Relaxed);
                        step(&mut s, &lim, &[1], &mut t);
                    }
                    Some(_) => {}
                }
                s.check();
                let usage = Usage {
                    prompt_tokens: 6,
                    completion_tokens: 3,
                    cached_tokens: 4,
                };
                match (end, rx.try_iter().last()) {
                    (
                        Some(f),
                        Some(EngineEvent::Done {
                            finish, usage: u, ..
                        }),
                    ) => {
                        assert_eq!((finish, u), (f, usage), "{end:?} keep={keep}");
                    }
                    (None, Some(EngineEvent::Error(EngineError::Cancelled))) => {}
                    (_, e) => panic!("{end:?} keep={keep}: {e:?}"),
                }
                let (span, _) = *s
                    .ended
                    .last()
                    .unwrap_or_else(|| panic!("{end:?} keep={keep}: turn 2 did not end"));
                let outcome = end.map_or(Outcome::Cancelled, |_| Outcome::Ok);
                assert_eq!(
                    (span.req_id, span.outcome(), span.finish()),
                    (2, outcome, end.unwrap_or(Finish::None)),
                    "{end:?} keep={keep}"
                );
                assert_eq!(
                    (span.gen_tokens, span.cached_tokens),
                    (3, 4),
                    "{end:?} keep={keep}"
                );
                // Done under keep_kv parks the 8 fed tokens; every other end leaves the pool empty.
                let parked = keep && end.is_some();
                let fed = [1, 2, 3, 20, 21, 30, 40, 41];
                assert_eq!(
                    s.parked.get(&5).map(|p| &p.tokens[..]),
                    parked.then_some(&fed[..]),
                    "{end:?} keep={keep}"
                );
                assert_eq!(s.blocks.used(), s.parked_blocks(), "{end:?} keep={keep}");
                // Turn 3 renders the history: turn 2's delivered text, but only what came before a
                // stop string (here [41, 42]), so StopSeq's reuse ends one token early.
                let mut next = fed[..7].to_vec();
                if end != Some(Finish::StopSeq) {
                    next.extend([41, last]);
                }
                next.push(50);
                let (r, rx3, _c3) = req(3, next, 1, 5);
                s.admit(r);
                run_all(&mut s, &lim, &[60], &mut t);
                let want = match (parked, end) {
                    (false, _) => 0,
                    (true, Some(Finish::StopSeq)) => 7,
                    (true, _) => 8,
                };
                assert_eq!(cached(&rx3), want, "{end:?} keep={keep}");
            }
        }
    }

    /// Stop, cancel and release end a request once and never resurrect released KV (10.1.1).
    #[test]
    fn stop_release_and_cancel_in_every_order() {
        // Reset cancels then releases; Session drop can precede its stream cancelling.
        // Done means stop beat cancel.
        #[derive(Clone, Copy, Debug)]
        enum Race {
            Release,
            Cancel,
            Stop,
        }
        use Race::*;
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let cases: [(&[Race], bool); 8] = [
            (&[Release, Cancel, Stop], false),
            (&[Release, Stop, Cancel], true),
            (&[Stop, Release, Cancel], true),
            (&[Stop, Release], true),
            (&[Release, Stop], true),
            (&[Stop, Cancel, Release], true),
            (&[Cancel, Stop, Release], false),
            (&[Cancel, Release, Stop], false),
        ];
        for (order, done) in cases {
            let mut s = Scheduler::new(16);
            let mut t = 0;
            let (r, rx, cancel) = req(1, vec![1, 2, 3], 100, 5);
            s.admit(r);
            step(&mut s, &lim, &[20], &mut t);
            step(&mut s, &lim, &[21], &mut t);
            for op in order {
                match op {
                    Release => s.release_session(5),
                    Cancel => cancel.store(true, Ordering::Relaxed),
                    Stop => s.finish_stop(1, t),
                }
                s.check();
            }
            assert!(s.is_idle(), "{order:?}");
            let events: Vec<EngineEvent> = rx.try_iter().collect();
            let ends = events
                .iter()
                .filter(|e| matches!(e, EngineEvent::Done { .. } | EngineEvent::Error(_)))
                .count();
            assert_eq!(ends, 1, "{order:?}");
            let stopped = match events.last() {
                Some(EngineEvent::Done {
                    finish: Finish::StopSeq,
                    ..
                }) => true,
                Some(EngineEvent::Error(EngineError::Cancelled)) => false,
                e => panic!("{order:?}: {e:?}"),
            };
            assert_eq!(stopped, done, "{order:?}");
            assert!(s.parked.is_empty() && s.blocks.used() == 0, "{order:?}");
        }
    }

    /// A late stop preserves parked KV and cannot end the session's next request.
    #[test]
    fn a_late_stop_touches_only_its_request() {
        let lim = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let mut s = Scheduler::new(16);
        let mut t = 0;
        let (r, rx1, _c1) = req(1, vec![1, 2, 3], 2, 5);
        s.admit(r);
        run_all(&mut s, &lim, &[20], &mut t);
        s.finish_stop(1, t);
        s.check();
        assert_eq!(s.parked[&5].tokens, [1, 2, 3, 20]);
        let ends: Vec<EngineEvent> = rx1.try_iter().collect();
        assert!(matches!(
            ends.last(),
            Some(EngineEvent::Done {
                finish: Finish::Length,
                ..
            })
        ));
        // Turn 2 takes the parked prefix; turn 1's acknowledgement arriving now leaves it running.
        let (r, rx2, _c2) = req(2, vec![1, 2, 3, 20, 20, 30], 100, 5);
        s.admit(r);
        step(&mut s, &lim, &[40], &mut t);
        let n_kv = s.req(2).expect("running").seq.n_kv;
        s.finish_stop(1, t);
        s.check();
        assert_eq!(s.req(2).map(|r| r.seq.n_kv), Some(n_kv));
        assert!(rx1.try_iter().next().is_none(), "no second terminal");
        s.finish_stop(2, t);
        s.check();
        assert!(matches!(
            rx2.try_iter().last(),
            Some(EngineEvent::Done {
                finish: Finish::StopSeq,
                usage: Usage {
                    cached_tokens: 4,
                    ..
                },
                ..
            })
        ));
    }

    /// A forced run preempted after reporting positions 0 and 1 restarts onto the prefix another
    /// request of its session parked meanwhile, and still reports every position once, in order.
    #[test]
    fn a_restarted_forced_run_reports_every_position() {
        let mut s = Scheduler::new(64);
        let r: Vec<u32> = (0..40).map(|i| i % 11).collect();
        let (b, _b_rx, _) = req(1, r[..30].to_vec(), 3, 7);
        let (mut a, _a_rx, _) = req(2, r.clone(), 1, 7);
        let (positions, _) = channel();
        (a.keep_kv, a.observe) = (false, true);
        a.completion.lock().unwrap().positions = Some(positions);
        s.admit(b);
        s.admit(a);
        let mut reported = Vec::new();
        // B prefills 30 tokens in steps 1-4 (8 a step) and A starts in step 4's last 2; one seat
        // from step 5 preempts A (the newest) until B ends in step 6 and parks its sequence, whose
        // first 30 tokens are A's: a restart without the fix would resume A at position 30.
        for t in 1..=40 {
            let seats = if t >= 5 { 1 } else { 2 };
            let plan = s.schedule(&lim(Policy::DecodeFirst, seats, 8, 0.99), t);
            if s.is_idle() && plan.is_empty() {
                break;
            }
            let mut sampled = Vec::new();
            let mut rows = Vec::new();
            s.logits(&plan, &mut rows);
            for l in rows {
                let rq = s.reqs.get_mut(&l.id).expect("planned");
                if l.observe {
                    reported.push(l.pos);
                    rq.next_obs = l.pos + 1; // as the engine reports it
                }
                if l.sample {
                    let tok = SampledToken {
                        id: 11, // in no prompt, so A shares exactly r[..30] with B's sequence
                        logprob: 0.0,
                        top: Vec::new(),
                    };
                    sampled.push((l.id, tok));
                }
            }
            s.complete(&plan, sampled, t);
            s.check();
        }
        assert!(s.tot.preemptions > 0 && s.is_idle());
        assert_eq!(reported, (0..40).collect::<Vec<_>>());
    }

    /// An activations request never takes a decode row, even with one token left (its last chunk's
    /// remainder, or the one after a cached prefix), has no logits row, and ends Done (Length) once
    /// its prompt is fed, its span timed.
    #[test]
    fn activations_run_as_prefill_rows_and_finish_after_the_last() {
        let whole = lim(Policy::DecodeFirst, 4, 512, 0.95);
        let lim = lim(Policy::DecodeFirst, 4, 4, 0.95);
        let mut s = Scheduler::new(16);
        let mut t = 0;
        let tapped = |id, prompt: Vec<u32>| {
            let (tx, rx) = channel();
            let r = Request {
                activations: vec![0],
                ..Request::new(prompt, 0)
            };
            (Req::new(id, r, tx, Arc::new(AtomicBool::new(false)), 1), rx)
        };
        let go = |s: &mut Scheduler, t: &mut u64| {
            *t += 1;
            let plan = s.schedule(&lim, *t);
            let mut rows = Vec::new();
            s.logits(&plan, &mut rows);
            assert!(rows.is_empty(), "a logits row");
            s.complete(&plan, Vec::new(), *t);
            s.check();
            (plan.decode, plan.prefill)
        };
        let ended = |rx: &Receiver<EngineEvent>| match rx.try_iter().last() {
            Some(EngineEvent::Done { finish, usage, .. }) => (finish, usage.completion_tokens),
            e => panic!("{e:?}"),
        };
        // Five tokens in chunks of four: the remainder of one prefills.
        let (r, rx) = tapped(1, vec![1, 2, 3, 4, 5]);
        s.admit(r);
        assert_eq!(go(&mut s, &mut t), (vec![], vec![(1, 0, 4)]));
        assert_eq!(go(&mut s, &mut t), (vec![], vec![(1, 4, 1)]));
        assert_eq!(ended(&rx), (Finish::Length, 0));
        assert!(s.is_idle());
        // A cached block of 16; the request reuses it and prefills its one new token.
        s.configure_prefix_cache(8);
        let (r, _rx, _c) = req(2, (1..=16).collect(), 1, 0);
        s.admit(r);
        run_all(&mut s, &whole, &[20], &mut t);
        let (r, rx) = tapped(3, (1..=17).collect());
        s.admit(r);
        assert_eq!(go(&mut s, &mut t), (vec![], vec![(3, 16, 1)]));
        assert_eq!(ended(&rx), (Finish::Length, 0));
        assert!(s.is_idle() && s.parked.is_empty());
        let ok = |sp: &RequestSpan| sp.outcome == Outcome::Ok.raw() && sp.t_first_ns > 0;
        assert!(s.ended.iter().all(|(sp, _)| ok(sp)), "{:?}", s.ended);
    }

    /// At most `TAP_SEATS` activations requests run at once, so a step taps at most that many (the
    /// scratch reserved at load); the next waits at the head of the queue, and the request behind
    /// it waits too. The live count returns to 0 once they end.
    #[test]
    fn activations_wait_for_a_tap_seat() {
        let lim = lim(Policy::DecodeFirst, 8, 64, 0.95);
        let mut s = Scheduler::new(64);
        let seats = TAP_SEATS as u64;
        let mut ends = Vec::new();
        for id in 1..=seats + 1 {
            let (tx, rx) = channel();
            let r = Request {
                activations: vec![0],
                ..Request::new(vec![1, 2, 3], 0)
            };
            s.admit(Req::new(id, r, tx, Arc::new(AtomicBool::new(false)), 1));
            ends.push(rx);
        }
        let (r, _rx, _c) = req(9, vec![4, 5], 4, 0);
        s.admit(r);
        let ids = |plan: &StepPlan| plan.prefill.iter().map(|p| p.0).collect::<Vec<_>>();
        let plan = s.schedule(&lim, 1);
        assert_eq!(ids(&plan), (1..=seats).collect::<Vec<_>>());
        assert_eq!(
            plan.denied,
            Some(Denied::Other),
            "a busy tap seat is not memory"
        );
        s.complete(&plan, Vec::new(), 1);
        s.check();
        let plan = s.schedule(&lim, 2);
        assert_eq!(ids(&plan), [seats + 1, 9]);
        s.complete(&plan, Vec::new(), 2);
        s.check();
        for rx in &ends {
            assert!(matches!(
                rx.try_iter().last(),
                Some(EngineEvent::Done { .. })
            ));
        }
        assert!(!s.tapping());
    }

    #[test]
    fn a_foreground_prompt_behind_seven_background_prefills_runs_next_step() {
        // Seven 1,600-token workers would hold the 512-token budget for 22 steps in queue order.
        let mut s = Scheduler::new(1024);
        let limits = lim(Policy::DecodeFirst, 8, 512, 0.95);
        let mut t = 0;
        for id in 1..=7 {
            let (mut r, _, _) = req(id, vec![1; 1600], 4, 0);
            r.class = Class::Background;
            s.admit(r);
        }
        step(&mut s, &limits, &[2], &mut t);
        let (r, _, _) = req(8, vec![3; 20], 4, 0);
        s.admit(r);
        let plan = step(&mut s, &limits, &[2], &mut t);
        assert_eq!(plan.prefill, [(8, 0, 20), (1, 512, 492)]);
        // A second chat turn waits behind the first only, not behind the workers.
        let (r, _, _) = req(9, vec![4; 600], 4, 0);
        s.admit(r);
        let plan = step(&mut s, &limits, &[2], &mut t);
        assert_eq!(plan.decode, [8]);
        assert_eq!(plan.prefill, [(9, 0, 512)]);
    }

    #[test]
    fn with_no_background_budget_a_foreground_row_never_waits_on_background_rows() {
        let mut s = Scheduler::new(256);
        s.background_rows = 0;
        let limits = lim(Policy::DecodeFirst, 8, 512, 0.95);
        let mut t = 0;
        for id in 1..=3 {
            let (mut r, _, _) = req(id, vec![1; 8], 40, 0);
            r.class = Class::Background;
            s.admit(r);
        }
        step(&mut s, &limits, &[2], &mut t);
        // No foreground row decodes: every background row does.
        assert_eq!(step(&mut s, &limits, &[2], &mut t).decode, [1, 2, 3]);
        let (r, chat, _) = req(4, vec![3; 8], 5, 0);
        s.admit(r);
        step(&mut s, &limits, &[2], &mut t); // the chat's prefill
        let mut alone = 0;
        while s.req(4).is_some() {
            assert_eq!(step(&mut s, &limits, &[2], &mut t).decode, [4]);
            alone += 1;
        }
        assert_eq!(alone, 4);
        assert!(matches!(
            chat.try_iter().last(),
            Some(EngineEvent::Done { .. })
        ));
        // The paused rows kept their KV and go on where they stopped.
        assert_eq!(step(&mut s, &limits, &[2], &mut t).decode, [1, 2, 3]);
        assert_eq!(s.reqs[&1].preemptions, 0);
    }

    #[test]
    fn a_resumed_turn_prefills_its_last_token_while_the_background_budget_binds() {
        let mut s = Scheduler::new(256);
        s.background_rows = 0;
        let limits = lim(Policy::DecodeFirst, 8, 512, 0.95);
        let mut t = 0;
        let (r, _, _) = req(1, vec![1; 8], 2, 5);
        s.admit(r);
        run_all(&mut s, &limits, &[2], &mut t);
        for id in 2..=3 {
            let (mut r, _, _) = req(id, vec![1; 8], 40, 0);
            r.class = Class::Background;
            s.admit(r);
        }
        step(&mut s, &limits, &[2], &mut t);
        // The next turn of session 5 has one token past its parked KV; the background rows decode,
        // so it prefills that token rather than join them as a foreground decode row.
        let mut prompt = s.parked[&5].tokens.clone();
        prompt.push(3);
        let (r, _, _) = req(4, prompt, 2, 5);
        s.admit(r);
        let plan = step(&mut s, &limits, &[2], &mut t);
        assert_eq!((plan.decode, plan.prefill), (vec![2, 3], vec![(4, 9, 1)]));
    }

    /// Admits `(id, prompt length, class)` in order, nothing parked.
    fn admit_all(s: &mut Scheduler, reqs: &[(u64, usize, Class)], max_tokens: u32) {
        for &(id, n, class) in reqs {
            let (mut r, _, _) = req(id, vec![1; n], max_tokens, 0);
            r.class = class;
            s.admit(r);
        }
    }

    #[test]
    fn a_background_decode_row_short_of_a_block_never_preempts_a_foreground_row() {
        // B decodes; F, newer, is mid-prompt and unplanned when B needs the pool's last block.
        let mut s = Scheduler::new(4);
        let limits = lim(Policy::DecodeFirst, 8, 32, 1.0);
        let mut t = 0;
        admit_all(&mut s, &[(1, 31, Class::Background)], 40);
        step(&mut s, &limits, &[2], &mut t);
        admit_all(&mut s, &[(2, 100, Class::Foreground)], 1);
        step(&mut s, &limits, &[2], &mut t);
        assert_eq!(s.blocks.free.len(), 0);
        step(&mut s, &limits, &[2], &mut t);
        assert_eq!((s.reqs[&1].preemptions, s.reqs[&2].preemptions), (1, 0));
    }

    #[test]
    fn a_background_chunk_short_of_blocks_never_preempts_a_foreground_row() {
        // B is mid-prompt; F, newer, decodes, and B's chunk runs first under prefill_first.
        let mut s = Scheduler::new(4);
        let limits = lim(Policy::PrefillFirst, 8, 16, 1.0);
        let mut t = 0;
        admit_all(&mut s, &[(1, 64, Class::Background)], 1);
        step(&mut s, &limits, &[2], &mut t);
        admit_all(&mut s, &[(2, 16, Class::Foreground)], 10);
        step(&mut s, &limits, &[2], &mut t);
        step(&mut s, &limits, &[2], &mut t);
        assert_eq!(s.blocks.free.len(), 0);
        let plan = step(&mut s, &limits, &[2], &mut t);
        assert_eq!(plan.decode, [2]);
        assert_eq!(s.reqs[&2].preemptions, 0);
    }

    #[test]
    fn a_foreground_chunk_that_preempts_an_older_row_skips_no_chunk_behind_it() {
        let mut s = Scheduler::new(4);
        let limits = lim(Policy::PrefillFirst, 8, 40, 1.0);
        let (fg, bg) = (Class::Foreground, Class::Background);
        admit_all(&mut s, &[(1, 48, bg), (2, 48, fg), (3, 48, fg)], 1);
        // Seat them by hand with 32, 16 and 8 tokens of KV in 2, 1 and 1 blocks: the pool is full.
        for (id, n) in [(1, 32), (2, 16), (3, 8)] {
            assert!(s.start(id, n, &limits, &mut 0).is_ok());
            s.waiting.retain(|&w| w != id);
            s.running.push(id);
            // As `complete` records the chunk.
            s.reqs.get_mut(&id).unwrap().seq.n_kv = n;
            s.blocks.completed(&s.reqs[&id].seq, 0, n);
        }
        let plan = s.schedule(&limits, 1);
        assert_eq!(plan.prefill, [(2, 16, 32), (3, 8, 8)]);
        assert_eq!(s.reqs[&1].preemptions, 1);
        s.check();
    }

    /// Seats a queued request by hand with `n_kv` tokens of KV in `blocks`, as `start` and
    /// `complete` would leave it.
    fn seat(s: &mut Scheduler, id: u64, blocks: Vec<u32>, n_kv: usize) {
        s.waiting.retain(|&w| w != id);
        s.running.push(id);
        let seq = &mut s.reqs.get_mut(&id).unwrap().seq;
        (seq.blocks, seq.n_kv) = (blocks, n_kv);
        s.blocks.completed(&s.reqs[&id].seq, 0, n_kv);
    }

    #[test]
    fn a_foreground_and_a_background_request_never_preempt_each_other_forever() {
        // Review of #195, finding 1: under prefill_first a background chunk was planned when the
        // foreground decode row needed its block, so the foreground row preempted itself, and its
        // restart preempted the background row, forever.
        let limits = Limits {
            max_batch_seqs: 2,
            prefill_chunk_tokens: 512,
            policy: Policy::PrefillFirst,
            kv_preempt_watermark: 0.8,
            logit_rows: 2,
        };
        let mut s = Scheduler::new(5);
        s.configure_prefix_cache(8);
        let mut t = 0;
        let prompt = |ones, zeros| [vec![1; ones], vec![0; zeros]].concat();
        for id in 1..=2 {
            let (r, _, _) = req(id, prompt(17, 1), 1, 0);
            s.admit(r);
        }
        let (mut r, _, _) = req(3, prompt(32, 7), 11, 0);
        (r.observe, r.class) = (true, Class::Background);
        s.admit(r);
        for _ in 0..3 {
            step(&mut s, &limits, &[0; 64], &mut t);
        }
        let (mut r, _, _) = req(4, prompt(32, 7), 11, 0);
        r.observe = true;
        s.admit(r);
        for _ in 0..10_000 {
            if s.is_idle() {
                break;
            }
            step(&mut s, &limits, &[2], &mut t);
        }
        let preemptions: Vec<_> = s.reqs.values().map(|r| (r.id, r.preemptions)).collect();
        assert!(s.is_idle(), "never idle: preemptions {preemptions:?}");
    }

    #[test]
    fn a_foreground_decode_row_takes_a_background_row_planned_for_prefill() {
        let mut s = Scheduler::new(3);
        let limits = lim(Policy::PrefillFirst, 8, 16, 1.0);
        let mut t = 0;
        admit_all(&mut s, &[(1, 40, Class::Background)], 1);
        step(&mut s, &limits, &[2], &mut t);
        admit_all(&mut s, &[(2, 16, Class::Foreground)], 10);
        for _ in 0..100 {
            if s.is_idle() {
                break;
            }
            step(&mut s, &limits, &[2], &mut t);
            assert!(
                s.req(2).is_none_or(|r| r.preemptions == 0),
                "the chat lost its KV"
            );
        }
        assert!(s.is_idle());
    }

    #[test]
    fn a_live_seat_cut_preempts_the_newest_background_row_first() {
        let mut s = Scheduler::new(64);
        let mut t = 0;
        let three = lim(Policy::DecodeFirst, 3, 512, 0.95);
        for (id, class) in [
            (1, Class::Foreground),
            (2, Class::Background),
            (3, Class::Foreground),
        ] {
            admit_all(&mut s, &[(id, 8, class)], 20);
            step(&mut s, &three, &[2], &mut t);
        }
        assert_eq!(s.running, [1, 2, 3]);
        step(
            &mut s,
            &lim(Policy::DecodeFirst, 2, 512, 0.95),
            &[2],
            &mut t,
        );
        assert_eq!(
            (&s.running, &s.waiting),
            (&vec![1, 3], &VecDeque::from([2]))
        );
    }

    #[test]
    fn a_foreground_decode_row_that_preempts_two_older_rows_skips_no_row_behind_it() {
        // Review of #195, finding 3: B2's only block is shared with F4, so preempting B2 frees
        // nothing; F3 then preempts B1 too, and F4 moved two seats down.
        let mut s = Scheduler::new(4);
        let limits = lim(Policy::DecodeFirst, 8, 16, 1.0);
        let (fg, bg) = (Class::Foreground, Class::Background);
        admit_all(
            &mut s,
            &[(1, 40, bg), (2, 40, bg), (3, 17, fg), (4, 18, fg)],
            10,
        );
        let [a, shared, c, x] = [(); 4].map(|_| s.blocks.alloc().unwrap());
        s.blocks.retain(shared);
        seat(&mut s, 1, vec![a], 16);
        seat(&mut s, 2, vec![shared], 16);
        seat(&mut s, 3, vec![c], 16);
        seat(&mut s, 4, vec![shared, x], 17);
        s.check();
        let plan = s.schedule(&limits, 1);
        assert_eq!(plan.decode, [3, 4]);
        assert_eq!((s.reqs[&1].preemptions, s.reqs[&2].preemptions), (1, 1));
        s.check();
    }

    /// Guesses `max` copies of a token for request 1 alone.
    struct GuessOne;

    impl Drafter for GuessOne {
        fn propose(&mut self, id: u64, _: Namespace, _: &[u32], max: usize, out: &mut Vec<u32>) {
            if id == 1 {
                out.extend(std::iter::repeat_n(9, max));
            }
        }
    }

    fn token(id: u64) -> (u64, SampledToken) {
        let t = SampledToken {
            id: 1,
            logprob: 0.0,
            top: Vec::new(),
        };
        (id, t)
    }

    /// A scheduler of `chunk`-token prompts guessing 4 tokens for request 1, with `prompts`
    /// (request, length) admitted.
    fn guessing(
        chunk: usize,
        prompts: &[(u64, usize)],
    ) -> (Scheduler, Limits, Vec<Receiver<EngineEvent>>) {
        let mut s = Scheduler::new(64);
        (s.guess_max, s.drafter) = (4, Box::new(GuessOne));
        s.costs = Costs::fixed(|_, _| 1.0);
        let rx = (prompts.iter())
            .map(|&(id, n)| {
                let (r, rx, _) = req(id, vec![5; n], 1000, 0);
                s.admit(r);
                rx
            })
            .collect();
        (s, lim(Policy::DecodeFirst, 8, chunk, 0.95), rx)
    }

    /// An output the prefix cache would not keep (opted out, session kept off, released, cancelled,
    /// failed) is not retained for drafting either; one it would keep is.
    #[test]
    fn only_outputs_the_cache_would_keep_enter_the_drafter() {
        let drafts = |s: &mut Scheduler| {
            let mut out = Vec::new();
            s.drafter.propose(99, (0, 0), &[9, 20, 21], 8, &mut out);
            !out.is_empty()
        };
        // (opt-out, session, keep_kv, released, cancelled, fails, cache blocks) -> retained
        let cases = [
            ((true, 0, false, false, false, false, 24), true),
            ((true, 7, true, false, false, false, 24), true),
            ((false, 0, false, false, false, false, 24), false),
            ((true, 7, false, false, false, false, 24), false),
            // A turn admitted after its session was released.
            ((true, 7, true, true, false, false, 24), false),
            ((true, 0, false, false, true, false, 24), false),
            ((true, 0, false, false, false, true, 24), false),
            // No prefix_cache_blocks: no consent to retention.
            ((true, 0, false, false, false, false, 0), false),
        ];
        for ((cache, session, keep, released, cancel, fails, blocks), kept) in cases {
            let mut s = Scheduler::new(64);
            s.guess_max = 4;
            s.configure_prefix_cache(blocks);
            if released {
                s.release_session(session);
            }
            let (mut r, _rx, c) = req(1, vec![1, 2, 3], 100, session);
            (r.prefix_cache, r.keep_kv) = (cache, keep);
            s.admit(r);
            (s.reqs.get_mut(&1).unwrap().seq.tokens).extend([20, 21, 22, 23]);
            c.store(cancel, Ordering::Relaxed);
            let end = if fails {
                Err(EngineError::Cancelled)
            } else {
                Ok(Finish::Length)
            };
            s.finish(1, end, 1);
            assert_eq!(
                drafts(&mut s),
                kept,
                "{cache} {session} {keep} {released} {cancel} {fails} {blocks}"
            );
        }
    }

    /// A seeded sampled request is replayable: its guesses do not come from other requests'
    /// outputs, so the same seed gives the same tokens however much the server ran before.
    #[test]
    fn a_seeded_sampled_request_takes_no_history_drafts() {
        let mut s = Scheduler::new(64);
        s.guess_max = 4;
        s.configure_prefix_cache(24);
        let (r, _rx, _) = req(1, vec![1, 2, 3], 100, 0);
        s.admit(r);
        (s.reqs.get_mut(&1).unwrap().seq.tokens).extend([20, 21, 22, 23]);
        s.finish(1, Ok(Finish::Length), 1);
        for (seed, temperature, drafts) in [
            (None, 1.0, true),
            (Some(5), 0.0, true),
            (Some(5), 1.0, false),
        ] {
            let (mut r, _rx, _) = req(2, vec![9, 20, 21], 100, 0);
            r.sampling = SamplingParams {
                seed,
                temperature,
                ..SamplingParams::GREEDY
            };
            s.admit(r);
            let q = s.reqs.get_mut(&2).unwrap();
            q.seq.n_kv = q.prompt_len;
            // An exploring plan tries a guess wherever no cost is measured yet.
            let mut plan = StepPlan {
                decoding: 1,
                explore: true,
                ..StepPlan::default()
            };
            assert_eq!(
                s.guess(2, 4, &mut plan, None) > 0,
                drafts,
                "{seed:?} {temperature}"
            );
            s.finish(2, Err(EngineError::Cancelled), 2);
        }
    }

    /// A refused check leaves the plan a plain decode step: no guesses counted, so the engine's
    /// retry of a refused check step does not take this step's own refusal for one.
    #[test]
    fn a_refused_check_leaves_no_guesses_in_the_plan() {
        let (mut s, limits, _rx) = guessing(64, &[(1, 3)]);
        let plan = s.schedule(&limits, 1);
        s.complete(&plan, [token(1)], 1);
        let mut plan = s.schedule(&limits, 2);
        assert_eq!(plan.guessed, 4);
        s.uncheck(&mut plan, 1);
        assert_eq!(plan.guessed, 0);
        assert_eq!((plan.decode.as_slice(), plan.prefill.len()), (&[1][..], 0));
    }

    /// A check refused for want of room counts as a round that kept nothing, so a sequence that
    /// keeps finding no room stops asking the drafter, as one whose guesses keep missing does.
    #[test]
    fn refused_checks_back_off() {
        let (mut s, limits, _rx) = guessing(64, &[(1, 3)]);
        s.checkable = Some(true);
        let plan = s.schedule(&limits, 1);
        s.complete(&plan, [token(1)], 1);
        for t in 2..10 {
            let mut plan = s.schedule(&limits, t);
            assert!(!plan.prefill.is_empty(), "round {t} checks");
            s.uncheck(&mut plan, 1);
            s.complete(&plan, [token(1)], t);
        }
        let plan = s.schedule(&limits, 10);
        assert!(
            plan.prefill.is_empty(),
            "32 guesses refused: off for a while"
        );
        assert_eq!(s.checkable, Some(true));
    }

    /// A pool full of a parked conversation's KV still checks guesses: their blocks come from
    /// that KV moved to disk, as a start's would, where before every guess was refused for want
    /// of free blocks. Guesses inside the blocks a sequence holds need none.
    #[test]
    fn guesses_take_their_blocks_from_parked_kv() {
        let mut s = Scheduler::new(16);
        (s.guess_max, s.drafter) = (4, Box::new(GuessOne));
        s.costs = Costs::fixed(|_, _| 1.0);
        s.checkable = Some(true);
        (s.kv_block_bytes, s.kv_spill_bytes) = (64, 64 * 64);
        let limits = lim(Policy::DecodeFirst, 2, 512, 1.0);
        let mut t = 0;
        // A conversation parks 13 of the 16 blocks.
        let (r, _rx2, _) = req(2, vec![5; 200], 1, 7);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(s.parked_blocks(), 13);
        // Request 1 (the one GuessOne drafts for) takes 2 of the 3 left: none free past one
        // a running sequence.
        let (r, _rx1, _) = req(1, vec![5; 31], 64, 0);
        s.admit(r);
        let mut checked = 0;
        for _ in 0..24 {
            t += 1;
            let plan = s.schedule(&limits, t);
            checked += usize::from(plan.guessed > 0);
            // As the engine's `move_kv`: the spilled KV into a file before the step runs.
            for (spill, blocks) in s.take_kv_out() {
                let file = tempfile::tempfile().unwrap();
                file.set_len((blocks.len() * s.kv_block_bytes) as u64)
                    .unwrap();
                s.kv_spilled(spill, Some(file));
            }
            s.complete(&plan, [token(1)], t);
            s.check();
        }
        assert_eq!(s.tot.unguessed[Unguessed::Blocks as usize], 0);
        assert!(checked > 0, "{:?}", s.tot.unguessed);
        assert!(s.parked[&7].kv.is_some(), "the parked KV moved to disk");
    }

    /// The KV a check's guesses move to disk comes first from parked conversations with no turn
    /// waiting, then from those whose next turn waits, the one furthest back in the queue first: a
    /// check does not move to disk the history of the turn that starts next.
    #[test]
    fn guesses_spill_the_kv_whose_turn_waits_longest() {
        // Which of sessions 7 and 8 (7 parked first) a check moved to disk, with `queued` turns
        // waiting in that order behind the running request.
        let spilled = |queued: &[u64]| {
            let mut s = Scheduler::new(29);
            (s.guess_max, s.drafter) = (4, Box::new(GuessOne));
            s.costs = Costs::fixed(|_, _| 1.0);
            s.checkable = Some(true);
            (s.kv_block_bytes, s.kv_spill_bytes) = (64, 64 * 64);
            let limits = lim(Policy::DecodeFirst, 1, 512, 1.0);
            let (mut t, mut held) = (0, Vec::new());
            // Two conversations park 13 blocks each.
            for (id, session) in [(2, 7), (3, 8)] {
                let (r, rx, _) = req(id, vec![20 + session as u32; 200], 1, session);
                held.push(rx);
                s.admit(r);
                run_all(&mut s, &limits, &[90], &mut t);
            }
            assert_eq!(s.parked_blocks(), 26);
            // Request 1 (the one GuessOne drafts for) takes the one seat; the queued turns wait.
            let (r, rx, _) = req(1, vec![9; 31], 64, 0);
            held.push(rx);
            s.admit(r);
            for (id, &session) in (4..).zip(queued) {
                let mut prompt = vec![20 + session as u32; 200];
                prompt.extend([90, 11, 12]);
                let (r, rx, _) = req(id, prompt, 8, session);
                held.push(rx);
                s.admit(r);
            }
            for _ in 0..24 {
                t += 1;
                let plan = s.schedule(&limits, t);
                // As the engine's `move_kv`: the spilled KV into a file before the step runs.
                for (spill, blocks) in s.take_kv_out() {
                    let file = tempfile::tempfile().unwrap();
                    file.set_len((blocks.len() * s.kv_block_bytes) as u64)
                        .unwrap();
                    s.kv_spilled(spill, Some(file));
                }
                s.complete(&plan, [token(1)], t);
                s.check();
                assert_eq!(s.n_waiting(), queued.len(), "the queued turns wait");
            }
            assert_eq!(s.tot.unguessed[Unguessed::Blocks as usize], 0);
            [7, 8].map(|session| s.parked[&session].kv.is_some())
        };
        assert_eq!(spilled(&[]), [true, false], "none waits: the first parked");
        assert_eq!(spilled(&[7]), [false, true], "7's turn waits");
        assert_eq!(spilled(&[7, 8]), [false, true], "8's turn waits behind 7's");
        assert_eq!(spilled(&[8, 7]), [true, false], "7's turn waits behind 8's");
    }

    /// A prompt's one-token remainder is a decode row, never a check: a check keeps no prompt
    /// counters and publishes no prefix. The token after it checks.
    #[test]
    fn a_prompts_last_token_is_not_checked() {
        let (mut s, limits, _rx) = guessing(4, &[(1, 5)]);
        let plan = s.schedule(&limits, 1);
        assert_eq!(plan.prefill, [(1, 0, 4)]);
        s.complete(&plan, [], 1);
        let plan = s.schedule(&limits, 2);
        assert_eq!(plan.decode, [1]);
        assert_eq!(plan.guessed, 0);
        s.complete(&plan, [token(1)], 2);
        assert_eq!(s.computed_prompt_tokens, 5);
        assert!(s.schedule(&limits, 3).guessed > 0);
    }

    /// Decode rows that check no guess count by the first reason that held: a prompt's last token,
    /// a decode row beside a prompt chunk, and a sequence whose rows are its own.
    #[test]
    fn rows_without_guesses_count_why() {
        let why = |s: &Scheduler, w: Unguessed| s.tot.unguessed[w as usize];
        let (mut s, limits, _rx) = guessing(4, &[(1, 5)]);
        let plan = s.schedule(&limits, 1);
        s.complete(&plan, [], 1);
        let plan = s.schedule(&limits, 2);
        assert_eq!((plan.decode.as_slice(), plan.guessed), (&[1][..], 0));
        s.complete(&plan, [token(1)], 2);
        assert_eq!(why(&s, Unguessed::Edge), 1, "{:?}", s.tot.unguessed);
        let plan = s.schedule(&limits, 3);
        assert!(plan.guessed > 0);
        s.complete(&plan, [token(1)], 3);
        // A long prompt arrives: the decode row rides beside its chunk.
        let (r, _rx2, _) = req(2, vec![5; 12], 1000, 0);
        s.admit(r);
        let plan = s.schedule(&limits, 4);
        assert_eq!((plan.decode.as_slice(), plan.guessed), (&[1][..], 0));
        assert_eq!(why(&s, Unguessed::Prompt), 1, "{:?}", s.tot.unguessed);
        // Its rows are its own (it scores tokens): no guess, whatever the room.
        s.reqs.get_mut(&1).unwrap().score_ids.push(5);
        let mut plan = StepPlan {
            decoding: 1,
            guess_room: 4,
            ..StepPlan::default()
        };
        assert_eq!(s.guess(1, 4, &mut plan, None), 0);
        let total: u64 = s.tot.unguessed.iter().sum();
        assert_eq!(
            (why(&s, Unguessed::Own) + why(&s, Unguessed::Edge), total),
            (2, 3)
        );
    }

    /// A queued request whose start finds no blocks keeps the running chat from checking, unless
    /// [`Scheduler::guess_while_waiting`] (LARCH_GUESS_WHILE_WAITING=1): then, after the step that
    /// tried it, the chat checks while it waits. Either way it starts once a request leaves and
    /// frees its blocks, and a request that fits keeps the step from checking as before.
    #[test]
    fn a_request_short_of_blocks_leaves_the_running_chat_its_checks() {
        for on in [false, true] {
            let mut s = Scheduler::new(8);
            (s.guess_max, s.drafter) = (4, Box::new(GuessOne));
            s.costs = Costs::fixed(|_, _| 1.0);
            s.guess_while_waiting = on;
            let limits = lim(Policy::DecodeFirst, 8, 128, 0.95);
            // 100 prompt tokens: 7 of the 8 blocks.
            let (r, _rx1, cancel) = req(1, vec![5; 100], 1000, 0);
            s.admit(r);
            let plan = s.schedule(&limits, 1);
            assert_eq!(plan.prefill, [(1, 0, 100)]);
            s.complete(&plan, [token(1)], 1);
            let plan = s.schedule(&limits, 2);
            s.complete(&plan, [token(1)], 2);
            // 20 tokens need 2 blocks: 1 is free, and the watermark leaves 7.
            let (r, _rx2, _) = req(2, vec![6; 20], 1000, 0);
            s.admit(r);
            // The step that tries it decodes plainly; the next ones check where the switch is on.
            for t in 3..6 {
                let plan = s.schedule(&limits, t);
                // A check runs as its sequence's chunk of guessed rows; request 2 waits either way.
                assert!(
                    plan.prefill.iter().all(|p| p.0 == 1),
                    "{on} {t}: {:?}",
                    plan.prefill
                );
                assert_eq!(s.waiting, [2]);
                assert_eq!(
                    plan.guessed > 0,
                    on && t > 3,
                    "{on} {t}: {:?}",
                    s.tot.unguessed
                );
                s.complete(&plan, [token(1)], t);
            }
            assert_eq!(
                s.tot.unguessed[Unguessed::Prompt as usize],
                if on { 1 } else { 3 }
            );
            // The chat ends: its blocks free, and the waiting request starts.
            cancel.store(true, Ordering::Relaxed);
            let plan = s.schedule(&limits, 6);
            assert_eq!(plan.prefill, [(2, 0, 20)], "{on}");
        }
        // A request that fits keeps the step from checking with the switch on too.
        let (mut s, limits, _rx) = guessing(64, &[(1, 3)]);
        s.guess_while_waiting = true;
        let plan = s.schedule(&limits, 1);
        s.complete(&plan, [token(1)], 1);
        let plan = s.schedule(&limits, 2);
        assert!(plan.guessed > 0);
        s.complete(&plan, [token(1)], 2);
        let (r, _rx2, _) = req(2, vec![6; 20], 1000, 0);
        s.admit(r);
        let plan = s.schedule(&limits, 3);
        assert_eq!(
            (plan.guessed, plan.prefill.as_slice()),
            (0, &[(2, 0, 20)][..])
        );
    }

    /// With [`Scheduler::guess_in_prompt`] a running chat checks beside a later prompt's chunk, its
    /// check first and the chunk after it ([`StepPlan::prompts`]), the chunk taking the check's
    /// guessed rows from its budget, so the step's rows stay within a plain step's (decode first:
    /// one a chat beside a full chunk; balanced: the chunk's budget in all). Prefill first plans
    /// the chunk first, and the check still goes before it. Without the switch the chat decodes
    /// plainly beside the chunk, as before.
    #[test]
    fn checks_go_before_a_prompts_chunk() {
        for (policy, on) in [
            (Policy::DecodeFirst, false),
            (Policy::DecodeFirst, true),
            (Policy::Balanced, true),
            (Policy::PrefillFirst, true),
        ] {
            let what = format!("{policy:?} {on}");
            let (mut s, _, _rx) = guessing(64, &[(1, 3)]);
            let limits = lim(policy, 8, 64, 0.95);
            s.guess_in_prompt = on;
            for t in 1..3 {
                let plan = s.schedule(&limits, t);
                s.complete(&plan, [token(1)], t);
            }
            // Prefill first plans the chunk before the checks: a short prompt leaves them room.
            let n = if policy == Policy::PrefillFirst {
                30
            } else {
                100
            };
            let (r, _rx2, _) = req(2, vec![6; n], 1000, 0);
            s.admit(r);
            let plan = s.schedule(&limits, 3);
            let rows = plan.decode.len() + plan.prefill.iter().map(|p| p.2).sum::<usize>();
            if !on {
                assert_eq!((plan.guessed, plan.prompts), (0, 0), "{what}");
                assert_eq!(plan.decode, [1], "{what}");
                assert_eq!(plan.prefill, [(2, 0, 64)], "{what}");
                continue;
            }
            assert_eq!((plan.guessed, plan.prompts), (4, 1), "{what}");
            assert_eq!(plan.checks(), [(1, 4, 5)], "{what}");
            let chunk = match policy {
                Policy::DecodeFirst => 60,
                Policy::Balanced => 59,
                _ => 30,
            };
            assert_eq!(plan.prefill[1], (2, 0, chunk), "{what}");
            assert!(
                rows <= 64 + usize::from(policy == Policy::DecodeFirst),
                "{what}: {rows}"
            );
            assert_eq!(plan.counts(), (1, 1, chunk as u32), "{what}");
        }
    }

    /// The engine failing to read back a prompt chunk's restore in a step that also checks another
    /// chat's guesses ([`Scheduler::kv_load_failed`]; a checkpoint's runs the same way): the chunk
    /// leaves with its place among the prompt chunks, so the check stays the step's check and no
    /// prompt chunk is left to feed. The counts used to keep the gone chunk, so the engine's batch
    /// read the check as a prompt chunk (or a tail from before the start of `prefill`), which the
    /// model refused and `larch serve` stopped on. The check completes, and the turn waits at the
    /// front of the queue to start again.
    #[test]
    fn a_failed_restore_beside_a_check_keeps_the_check() {
        let (mut s, limits, _rx) = guessing(64, &[(1, 3)]);
        s.guess_in_prompt = true;
        for t in 1..3 {
            let plan = s.schedule(&limits, t);
            s.complete(&plan, [token(1)], t);
        }
        let (r, _rx2, _) = req(2, vec![6; 100], 1000, 0);
        s.admit(r);
        let mut plan = s.schedule(&limits, 3);
        assert_eq!((plan.guessed, plan.prompts), (4, 1));
        assert_eq!(plan.checks(), [(1, 4, 5)]);
        let load = KvLoad {
            session: 0,
            blocks: vec![s.reqs[&2].seq.blocks[0]],
            skip: 0,
            total: 1,
            file: tempfile::tempfile().unwrap(),
        };
        s.kv_load_failed(&load, &mut plan);
        assert_eq!((plan.guessed, plan.prompts), (4, 0));
        assert_eq!(plan.checks(), [(1, 4, 5)]);
        assert_eq!(plan.counts(), (1, 0, 0));
        assert_eq!(s.waiting.front(), Some(&2));
        s.complete(&plan, [token(1)], 3);
        assert_eq!(s.reqs[&1].seq.n_kv, 5, "the check fed its last token");
        let plan = s.schedule(&limits, 4);
        assert!(
            plan.prefill.iter().any(|p| p.0 == 2),
            "the turn starts again"
        );
        s.check();
    }

    /// A check beside a decode row is no prompt chunk, so it arms no pacing wait.
    #[test]
    fn a_check_beside_a_decode_row_does_not_pace() {
        let (mut s, limits, _rx) = guessing(64, &[(1, 3), (2, 3)]);
        s.decode_share = 0.5;
        let plan = s.schedule(&limits, 1);
        s.complete(&plan, [token(1), token(2)], 1);
        let plan = s.schedule(&limits, 2);
        assert_eq!((plan.guessed, plan.decode.as_slice()), (4, &[2][..]));
        assert_eq!(s.chunk_at, None);
    }

    /// With no step cost measured, a step checks only when it explores: the first that may check,
    /// then every [`EXPLORE`]-th, deterministically.
    #[test]
    fn unmeasured_costs_explore_every_nth_step() {
        let (mut s, limits, _rx) = guessing(64, &[(1, 3)]);
        s.costs = Costs::default();
        let plan = s.schedule(&limits, 1);
        s.complete(&plan, [token(1)], 1);
        let checked: Vec<u64> = (0..2 * EXPLORE)
            .filter(|&t| {
                let plan = s.schedule(&limits, t + 2);
                s.complete(&plan, [token(1)], t + 2);
                plan.guessed > 0
            })
            .collect();
        assert_eq!(checked, [0, EXPLORE]);
    }

    /// Proposes `max` guesses for every request.
    struct GuessAll;

    impl Drafter for GuessAll {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], max: usize, out: &mut Vec<u32>) {
            out.extend(std::iter::repeat_n(9, max));
        }
    }

    /// Runs 8 chats of [`GuessAll`] on the table `ns` for `steps` decode steps after their
    /// prompts: the steps that held a check and the requests they checked.
    fn eight_chats(ns: impl Fn(usize, usize) -> f64, steps: u64) -> (Scheduler, u64, Vec<u64>) {
        // Blocks to spare: the guard on free blocks never takes a sequence's turn here.
        let mut s = Scheduler::new(256);
        (s.guess_max, s.drafter) = (4, Box::new(GuessAll));
        // The per-sequence check sizing this test was written for (LARCH_GUESS_POOL=0).
        s.pool_guesses = false;
        s.costs = Costs::fixed(ns);
        let _rx: Vec<_> = (1..=8)
            .map(|id| {
                let (r, rx, _) = req(id, vec![5; 3], 1000, 0);
                s.admit(r);
                rx
            })
            .collect();
        let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
        let (mut checks, mut seen) = (0, Vec::new());
        for t in 0..steps + 1 {
            let plan = s.schedule(&limits, t + 1);
            if plan.guessed > 0 {
                checks += 1;
                seen.extend(plan.prefill.iter().map(|p| p.0));
            }
            let ids = (plan.decode.iter().copied()).chain(plan.prefill.iter().map(|p| p.0));
            let sampled: Vec<_> = ids.map(token).collect();
            s.complete(&plan, sampled, t + 1);
        }
        seen.sort_unstable();
        seen.dedup();
        (s, checks, seen)
    }

    /// At 8 chats the measured pick says no check at a prior acceptance, so a sequence whose
    /// guesses would be good can only show it by checking. The retries are bounded per step, not
    /// per sequence: one guess in one step of every [`EXPLORE`], taking the sequences in turn.
    #[test]
    fn a_sequence_stuck_at_k0_retries() {
        let steps = 9 * EXPLORE;
        let (s, checks, seen) = eight_chats(|d, g| 1.0 + 0.25 * (d + g) as f64, steps);
        assert!(checks <= steps / EXPLORE + 1, "{checks} of {steps} steps");
        assert_eq!(seen, [1, 2, 3, 4, 5, 6, 7, 8]);
        let k = s.tot.guess_k;
        let tried: u64 = k[1..].iter().sum();
        assert!(s.tot.guess_rounds >= 8, "{k:?}");
        assert!(k[0] >= 10 * tried, "plain steps dominate: {k:?}");
    }

    /// One-guess probes can show at most an acceptance of 11/12: where only a perfect guesser
    /// would check, a probe could never flip the pick, so none runs.
    #[test]
    fn no_probe_where_it_could_never_flip_the_pick() {
        let (s, checks, _) = eight_chats(|_, g| if g == 0 { 1.0 } else { 1.45 }, 9 * EXPLORE);
        assert_eq!(checks, 0, "{:?}", s.tot.guess_k);
    }

    /// A step checks at most [`Scheduler::guess_chats`] sequences, however many decode: of three
    /// decoding chats, one checks at a limit of one and two at a limit of two, and the rest decode
    /// a row each.
    #[test]
    fn at_most_the_guessing_chats_check() {
        for chats in [1, 2] {
            let (mut s, limits, _rx) = guessing(64, &[(1, 3), (2, 3), (3, 3)]);
            (s.guess_chats, s.drafter) = (chats, Box::new(GuessRight));
            let plan = s.schedule(&limits, 1);
            s.complete(&plan, [token(1), token(2), token(3)], 1);
            let plan = s.schedule(&limits, 2);
            assert_eq!(plan.decoding, 3, "{chats}");
            assert_eq!(plan.prefill.len(), chats, "{chats}");
            assert_eq!(plan.decode.len(), 3 - chats, "{chats}");
            assert!(plan.guessed > 0, "{chats}");
        }
    }

    /// [`taper`]: the load's cap at two chats or fewer, `many` from six, the rounded line between,
    /// and the load's cap wherever `many` would not lower it.
    #[test]
    fn the_guess_cap_tapers_with_the_chats_decoding() {
        let caps: Vec<usize> = (0..=9).map(|n| taper(7, 3, n)).collect();
        assert_eq!(caps, [7, 7, 7, 6, 5, 4, 3, 3, 3, 3]);
        assert_eq!(
            (1..=9).map(|n| taper(4, 2, n)).collect::<Vec<_>>(),
            [4, 4, 3, 3, 2, 2, 2, 2, 2]
        );
        for n in 0..=9 {
            assert_eq!(taper(7, 0, n), 7, "off");
            assert_eq!(taper(3, 3, n), 3, "not below");
            assert_eq!(taper(3, 5, n), 3, "never above the load's");
        }
    }

    /// With [`Scheduler::guess_taper`] a check tries the load's guesses while few chats decode and
    /// the tapered cap while many do; unset, every check tries the load's.
    #[test]
    fn a_check_tries_the_tapered_cap() {
        for (chats, taper_to, most) in [(1, 3, 7), (2, 3, 7), (4, 3, 5), (6, 3, 3), (6, 0, 7)] {
            let prompts: Vec<(u64, usize)> = (1..=chats).map(|id| (id, 3)).collect();
            let (mut s, limits, _rx) = guessing(256, &prompts);
            (s.guess_max, s.guess_taper, s.drafter) = (7, taper_to, Box::new(GuessRight));
            s.pool_guesses = false;
            s.guess_chats = 8;
            let plan = s.schedule(&limits, 1);
            complete_right(&mut s, &plan, 1);
            let plan = s.schedule(&limits, 2);
            assert_eq!(plan.decoding, chats as usize, "{chats}");
            let tried: Vec<usize> = (plan.prefill.iter())
                .map(|p| s.reqs[&p.0].guesses)
                .collect();
            assert!(!tried.is_empty(), "{chats} {taper_to}: no check");
            assert!(
                tried.iter().all(|&g| g <= most),
                "{chats} {taper_to}: {tried:?}"
            );
            assert!(tried.contains(&most), "{chats} {taper_to}: {tried:?}");
        }
    }

    /// A load sets its state slots after the scheduler is built ([`Scheduler::set_state_slots`]):
    /// the step costs start over and keep the pricing the scheduler was built with
    /// (LARCH_COST_SLOPE).
    #[test]
    fn state_slots_keep_the_cost_pricing() {
        for slope in [false, true] {
            let mut s = Scheduler::new(64);
            s.costs = Costs::sloped(slope);
            s.set_state_slots(4);
            assert_eq!(s.costs.slope, slope);
        }
    }

    /// Proposes `max` guesses of the token [`token`] samples, for every request: a check keeps
    /// them all when each of its rows samples it.
    struct GuessRight;

    impl Drafter for GuessRight {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], max: usize, out: &mut Vec<u32>) {
            out.extend(std::iter::repeat_n(1, max));
        }
    }

    /// Completes `plan` with a sampled token for each row it feeds a request: a check's last
    /// token and guesses, a prompt chunk's one, a decode row's one.
    fn complete_right(s: &mut Scheduler, plan: &StepPlan, t: u64) {
        let checked = |id: u64| s.reqs[&id].guesses + 1;
        let rows: Vec<_> = (plan.decode.iter().map(|&id| (id, 1)))
            .chain(plan.prefill.iter().map(|p| match s.reqs[&p.0].guesses {
                0 => (p.0, 1),
                _ => (p.0, checked(p.0)),
            }))
            .collect();
        let sampled: Vec<_> = (rows.into_iter())
            .flat_map(|(id, n)| std::iter::repeat_n(token(id), n))
            .collect();
        s.complete(plan, sampled, t);
    }

    /// A new request starts at the load's acceptance, not a fixed 1/2: on the fast Metal checks'
    /// one-chat costs (27 Nov, draft included), where a check pays only above about 0.6, a request
    /// after well-kept rounds checks at its first decode step instead of decoding plainly until
    /// a probe.
    #[test]
    fn a_new_request_starts_at_the_loads_acceptance() {
        let ns = |_, g| match g {
            0 => 18.5,
            1 => 29.9,
            2 => 34.2,
            4 => 42.3,
            _ => 58.3,
        };
        let mut s = Scheduler::new(256);
        (s.guess_max, s.drafter) = (4, Box::new(GuessRight));
        s.costs = Costs::fixed(ns);
        let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
        // A fresh load's first request starts at 1/2, which the costs leave plain.
        let (r, _rx1, _) = req(1, vec![5; 3], 40, 0);
        s.admit(r);
        assert_eq!(s.reqs[&1].hits.acceptance(), 0.5);
        assert_eq!(s.costs.pick(1, 0, 0.0, 0.5, 4, false), 0);
        let mut t = 1;
        while s.reqs.contains_key(&1) {
            let plan = s.schedule(&limits, t);
            complete_right(&mut s, &plan, t);
            t += 1;
        }
        assert!(s.tot.guess_rounds > 0 && s.tot.guesses_kept == s.tot.guesses_tried);
        let a = s.accept.acceptance();
        assert!(a > 0.8, "{a}");
        let (r, _rx2, _) = req(2, vec![5; 3], 40, 0);
        s.admit(r);
        assert_eq!(s.reqs[&2].hits.acceptance(), a);
        let plan = s.schedule(&limits, t);
        complete_right(&mut s, &plan, t);
        t += 1;
        // Its first decode step, not an exploring one, checks all four guesses.
        let plan = s.schedule(&limits, t);
        assert!(!plan.explore);
        assert_eq!(plan.guessed, 4);
    }

    /// Proposes `max` guesses for every request, alternating the token [`token`] samples and
    /// another: a check keeps its first guess and misses its second.
    struct GuessHalf;

    impl Drafter for GuessHalf {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], max: usize, out: &mut Vec<u32>) {
            out.extend((0..max).map(|i| if i % 2 == 0 { 1 } else { 9 }));
        }
    }

    /// One chat's pooled checks are its own pick's, step for step, with no draft model to price:
    /// on the fast Metal checks' one-chat costs, a request that checks some steps and not others.
    #[test]
    fn one_chats_pool_plans_its_own_checks() {
        let ns = |_, g| match g {
            0 => 18.5,
            1 => 29.9,
            2 => 34.2,
            4 => 42.3,
            _ => 58.3,
        };
        let run = |pool| {
            let mut s = Scheduler::new(256);
            (s.guess_max, s.drafter, s.pool_guesses) = (4, Box::new(GuessHalf), pool);
            s.costs = Costs::fixed(ns);
            let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
            let (r, _rx, _) = req(1, vec![5; 3], 80, 0);
            s.admit(r);
            let mut steps = Vec::new();
            for t in 1.. {
                if !s.reqs.contains_key(&1) {
                    break;
                }
                let plan = s.schedule(&limits, t);
                steps.push((plan.guessed, plan.decode.len(), plan.prefill.len()));
                complete_right(&mut s, &plan, t);
            }
            (steps, s.tot.guess_k, s.tot.unguessed)
        };
        let (old, pooled) = (run(false), run(true));
        assert_eq!(old, pooled);
        let checks = old.0.iter().filter(|s| s.0 > 0).count();
        assert!(checks > 0 && checks < old.0.len() - 1, "{:?}", old.1);
    }

    /// Where one sequence may check, the pool gives the check to the likelier one, whatever the
    /// seat order; in seat order the first that would check takes it.
    #[test]
    fn the_pool_checks_the_likeliest_sequence() {
        for pool in [false, true] {
            let mut s = Scheduler::new(256);
            (s.guess_max, s.drafter, s.guess_chats) = (4, Box::new(GuessRight), 1);
            s.pool_guesses = pool;
            s.costs = Costs::fixed(|d, g| 1.0 + 0.25 * d as f64 + 0.05 * g as f64);
            let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
            let _rx: Vec<_> = (1..=2)
                .map(|id| {
                    let (r, rx, _) = req(id, vec![5; 3], 100, 0);
                    s.admit(r);
                    rx
                })
                .collect();
            let plan = s.schedule(&limits, 1);
            complete_right(&mut s, &plan, 1);
            s.reqs.get_mut(&1).unwrap().hits = Hits::from_prior(0.3);
            s.reqs.get_mut(&2).unwrap().hits = Hits::from_prior(0.95);
            let plan = s.schedule(&limits, 2);
            let checked: Vec<u64> = plan.prefill.iter().map(|p| p.0).collect();
            assert_eq!(checked, [if pool { 2 } else { 1 }], "{pool}");
        }
    }

    /// Counts its proposals, each `max` guesses of the token [`token`] samples.
    struct Counted(usize);

    impl Drafter for Counted {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], max: usize, out: &mut Vec<u32>) {
            self.0 += 1;
            out.extend(std::iter::repeat_n(1, max));
        }
    }

    /// A pooled step prices a draft model's pass with the rows it makes possible: where it costs
    /// more than the rows gain, nothing drafts (the exploring step's probe neither), and where
    /// it costs little, the sequence drafts and checks.
    #[test]
    fn a_draft_that_cannot_pay_does_not_run() {
        let cuda = Costs::fixed(|d, g| 1.0 + 0.25 * (d + g) as f64);
        for (pass, drafts) in [(100.0, 0), (0.01, 1)] {
            let mut s = Scheduler::new(256);
            (s.guess_max, s.drafter, s.pool_guesses) = (4, Box::new(GuessRight), true);
            s.costs = cuda.clone().with_drafts(|n| pass * n as f64);
            let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
            let (r, _rx, _) = req(1, vec![5; 3], 100, 0);
            s.admit(r);
            let plan = s.schedule(&limits, 1);
            complete_right(&mut s, &plan, 1);
            s.reqs.get_mut(&1).unwrap().hits = Hits::from_prior(0.95);
            let mut d = Counted(0);
            let plan = s.schedule_with(&limits, 2, Some(&mut d));
            assert!(plan.explore);
            let got = (d.0, plan.drafts, plan.guessed);
            assert_eq!(got, (drafts, drafts, 4 * drafts), "{pass}");
            let price = s.tot.unguessed[Unguessed::Price as usize];
            assert_eq!(price, 1 - drafts as u64, "{pass}");
        }
    }

    /// Proposes `max` guesses of the token [`token`] samples, one pass a guess as the MTP block's
    /// chain does, and counts its passes.
    struct Chain(usize);

    impl Drafter for Chain {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], max: usize, out: &mut Vec<u32>) {
            self.0 += max;
            out.extend(std::iter::repeat_n(1, max));
        }

        fn pass_per_guess(&self) -> bool {
            true
        }
    }

    /// A pooled step prices a chained drafter's check at a pass a guess and a block drafter's at a
    /// pass a sequence, and counts the passes its draft time records: where a pass costs more than
    /// a guessed row, the chain checks fewer guesses than the block at the same acceptance, as
    /// many where its guesses are sure.
    #[test]
    fn a_chained_drafters_guesses_each_pay_a_pass() {
        // A plain step 10, each guessed row 1.5 more, each draft pass 2.
        let costs = Costs::fixed(|_, g| 10.0 + 1.5 * g as f64).with_drafts(|n| 2.0 * n as f64);
        for (a, chain, block) in [(0.6, 1, 2), (0.9, 4, 4)] {
            for chained in [true, false] {
                let mut s = Scheduler::new(256);
                (s.guess_max, s.drafter, s.pool_guesses) = (4, Box::new(GuessRight), true);
                s.costs = costs.clone();
                let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
                let (r, _rx, _) = req(1, vec![5; 3], 100, 0);
                s.admit(r);
                let plan = s.schedule(&limits, 1);
                complete_right(&mut s, &plan, 1);
                s.reqs.get_mut(&1).unwrap().hits = Hits::from_prior(a);
                let (mut c, mut b) = (Chain(0), Counted(0));
                let d: &mut dyn Drafter = if chained { &mut c } else { &mut b };
                let plan = s.schedule_with(&limits, 2, Some(d));
                let (k, passes) = match chained {
                    true => (chain, chain),
                    false => (block, 1),
                };
                let ran = if chained { c.0 } else { b.0 };
                assert_eq!((plan.guessed, plan.drafts), (k, passes), "{a} {chained}");
                assert_eq!(ran, if chained { k } else { 1 }, "{a} {chained}");
            }
        }
    }

    /// A [`Chain`] whose contexts began late.
    struct Late(Chain);

    impl Drafter for Late {
        fn propose(&mut self, id: u64, ns: Namespace, t: &[u32], max: usize, out: &mut Vec<u32>) {
            self.0.propose(id, ns, t, max, out);
        }

        fn pass_per_guess(&self) -> bool {
            true
        }

        fn began_late(&self, _: u64) -> bool {
            true
        }
    }

    /// Proposes at most its number of tokens.
    struct Short(usize);

    impl Drafter for Short {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], max: usize, out: &mut Vec<u32>) {
            out.extend(std::iter::repeat_n(1, max.min(self.0)));
        }
    }

    /// For a chat whose draft context began late a long match goes first and saves the drafter's
    /// passes, a short one does not; any other chat's drafter goes first.
    #[test]
    fn a_context_begun_late_leaves_long_copies_to_the_lookup() {
        let costs = Costs::fixed(|_, g| 10.0 + 1.5 * g as f64).with_drafts(|n| 2.0 * n as f64);
        for (late, found, passes) in [(true, 9, 0), (true, COPIES - 1, 4), (false, 9, 4)] {
            let mut s = Scheduler::new(256);
            (s.guess_max, s.drafter, s.pool_guesses) = (4, Box::new(Short(found)), true);
            s.costs = costs.clone();
            let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
            let (r, _rx, _) = req(1, vec![5; 3], 100, 0);
            s.admit(r);
            let plan = s.schedule(&limits, 1);
            complete_right(&mut s, &plan, 1);
            s.reqs.get_mut(&1).unwrap().hits = Hits::from_prior(0.9);
            let (mut l, mut c) = (Late(Chain(0)), Chain(0));
            let d: &mut dyn Drafter = if late { &mut l } else { &mut c };
            let plan = s.schedule_with(&limits, 2, Some(d));
            assert_eq!((plan.guessed, plan.drafts), (4, passes), "{late} {found}");
            assert_eq!(l.0.0 + c.0, passes, "{late} {found}");
        }
    }

    /// Proposes as [`Chain`] does with the chances in its list, and counts the guesses it is asked.
    struct ScoredChain(usize, Vec<f32>);

    impl Drafter for ScoredChain {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], _: usize, _: &mut Vec<u32>) {
            unreachable!("a scoring drafter is asked to score");
        }

        fn propose_scored(
            &mut self,
            _: u64,
            _: Namespace,
            _: &[u32],
            max: usize,
            out: &mut Vec<u32>,
            conf: &mut Vec<f32>,
        ) -> bool {
            self.0 += max;
            out.extend(std::iter::repeat_n(1, max));
            conf.extend(self.1.iter().take(max));
            true
        }

        fn pass_per_guess(&self) -> bool {
            true
        }
    }

    /// A chained drafter that scores its guesses is asked for the guesses the step buys, a pass
    /// each, not for every guess it may check; its chances then trim the check: sure guesses all
    /// checked, an unsure one and those after it dropped.
    #[test]
    fn a_chained_drafters_chances_trim_its_check() {
        let costs = Costs::fixed(|_, g| 10.0 + 1.5 * g as f64).with_drafts(|n| 2.0 * n as f64);
        let (sure, unsure) = ([0.95; 4], [0.95, 0.05, 0.95, 0.95]);
        for (a, conf, asked, checked) in [(0.6, sure, 1, 1), (0.9, sure, 4, 4), (0.9, unsure, 4, 1)]
        {
            let mut s = Scheduler::new(256);
            (s.guess_max, s.drafter, s.pool_guesses) = (4, Box::new(GuessRight), true);
            s.costs = costs.clone();
            let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
            let (r, _rx, _) = req(1, vec![5; 3], 100, 0);
            s.admit(r);
            let plan = s.schedule(&limits, 1);
            complete_right(&mut s, &plan, 1);
            s.reqs.get_mut(&1).unwrap().hits = Hits::from_prior(a);
            let mut d = ScoredChain(0, conf.to_vec());
            let plan = s.schedule_with(&limits, 2, Some(&mut d));
            let got = (d.0, plan.drafts, plan.guessed);
            assert_eq!(got, (asked, asked, checked), "{a} {conf:?}");
        }
    }

    /// Proposes `chain` with no confidence in any of it, so the price rule checks none.
    struct Unsure(Vec<u32>);

    impl Drafter for Unsure {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], _: usize, _: &mut Vec<u32>) {}

        fn propose_scored(
            &mut self,
            _: u64,
            _: Namespace,
            _: &[u32],
            max: usize,
            out: &mut Vec<u32>,
            conf: &mut Vec<f32>,
        ) -> bool {
            out.extend(self.0.iter().take(max));
            conf.extend(std::iter::repeat_n(0.0, out.len()));
            true
        }
    }

    /// A drafted chain the price rule checks none of counts, once the sequence's next tokens
    /// come in, by how many of its first tokens they match: what checking it would have kept.
    #[test]
    fn a_priced_out_chain_counts_what_it_would_have_kept() {
        let mut s = Scheduler::new(256);
        (s.guess_max, s.drafter, s.audit_price) = (4, Box::new(GuessRight), true);
        // The per-sequence check sizing this test was written for (LARCH_GUESS_POOL=0).
        s.pool_guesses = false;
        s.costs = Costs::fixed(|d, g| 1.0 + 0.25 * (d + g) as f64);
        let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
        let (r, _rx, _) = req(1, vec![5; 3], 6, 0);
        s.admit(r);
        let plan = s.schedule(&limits, 1);
        complete_right(&mut s, &plan, 1);
        // Every token made is 1: the chain's first two match, its third does not.
        let mut d = Unsure(vec![1, 1, 2, 1]);
        for t in 2..5 {
            let plan = s.schedule_with(&limits, t, Some(&mut d));
            assert_eq!(plan.guessed, 0);
            complete_right(&mut s, &plan, t);
        }
        assert_eq!(s.tot.price_drafted, 3);
        // The next plan settles what the tokens show: the first chain's third token differs; the
        // later two match all that came after them so far, and wait.
        s.settle_price_audit(1);
        assert_eq!(s.tot.price_kept[2], 1, "{:?}", s.tot.price_kept);
        assert_eq!(s.tot.price_kept.iter().sum::<u64>(), 1);
    }

    /// Drafts ahead: records each pass's asks (id, tokens, max) and answers a scored proposal
    /// asked as its pass asked it, every guess the token [`token`] samples, else proposes none.
    #[derive(Default)]
    struct Ahead {
        passes: Vec<Vec<(u64, usize, usize)>>,
        ready: HashMap<u64, usize>,
        served: usize,
    }

    impl Drafter for Ahead {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], _: usize, _: &mut Vec<u32>) {}

        fn propose_scored(
            &mut self,
            id: u64,
            _: Namespace,
            _: &[u32],
            max: usize,
            out: &mut Vec<u32>,
            conf: &mut Vec<f32>,
        ) -> bool {
            if self.ready.remove(&id) == Some(max) {
                out.extend(std::iter::repeat_n(1, max));
                conf.extend(std::iter::repeat_n(0.95, max));
                self.served += 1;
            }
            true
        }

        fn draft_ahead(&mut self, asks: &[(u64, &[u32], usize)]) {
            let pass = asks.iter().map(|&(id, t, max)| (id, t.len(), max));
            self.passes.push(pass.collect());
            self.ready = asks.iter().map(|&(id, _, max)| (id, max)).collect();
        }
    }

    /// A pooled step asks its draft model for every sequence it drafts in one pass, each ask as
    /// the sequence's own proposal asks it; a step planned one sequence at a time asks none.
    #[test]
    fn the_pool_drafts_its_chats_in_one_pass() {
        for pool in [false, true] {
            let mut s = Scheduler::new(256);
            (s.guess_max, s.drafter, s.guess_chats) = (4, Box::new(GuessRight), 3);
            s.pool_guesses = pool;
            s.costs =
                Costs::fixed(|d, g| 1.0 + 0.25 * (d + g) as f64).with_drafts(|n| 0.01 * n as f64);
            let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
            let _rx: Vec<_> = (1..=3)
                .map(|id| {
                    let (r, rx, _) = req(id, vec![5; 3], 100, 0);
                    s.admit(r);
                    rx
                })
                .collect();
            let plan = s.schedule(&limits, 1);
            complete_right(&mut s, &plan, 1);
            for id in 1..=3 {
                s.reqs.get_mut(&id).unwrap().hits = Hits::from_prior(0.95);
            }
            let mut d = Ahead::default();
            let plan = s.schedule_with(&limits, 2, Some(&mut d));
            if !pool {
                assert!(d.passes.is_empty());
                continue;
            }
            assert_eq!(d.passes.len(), 1);
            let pass = &d.passes[0];
            assert!(!pass.is_empty());
            assert!(
                pass.iter()
                    .all(|&(id, len, max)| (1..=3).contains(&id) && len == 4 && max == 4)
            );
            assert_eq!((d.served, plan.drafts), (pass.len(), pass.len()));
            assert!(plan.guessed > 0, "{:?}", s.tot.unguessed);
        }
    }

    /// A host drafter for the board: `tokens` (up to the max asked), each at `share` of its
    /// context's continuations, from the request's own text over a 4-token match.
    struct Host(Vec<u32>, f32);

    impl Drafter for Host {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], max: usize, out: &mut Vec<u32>) {
            out.extend(self.0.iter().take(max));
        }

        fn propose_host(&mut self, _: u64, _: Namespace, _: &[u32], max: usize, p: &mut Proposal) {
            p.tokens = self.0.iter().copied().take(max).collect();
            p.shares = vec![self.1; p.tokens.len()];
            (p.source, p.matched) = (Some(crate::board::Source::Own), 4);
        }
    }

    /// The board ([`guess_board`]) prices a host draft by its tables, here its shares: one that
    /// expects what the draft model's checks keep is checked alone, with no draft pass, its round
    /// the board's and not the request's acceptance; a weaker one leaves the check to the draft
    /// model. Either way the step labels the host draft by what it committed.
    #[test]
    fn a_strong_host_draft_skips_the_draft_model() {
        for (share, alone) in [(1.0, true), (0.5, false)] {
            let mut s = Scheduler::new(256);
            (s.guess_max, s.drafter, s.board) = (4, Box::new(Host(vec![1; 4], share)), true);
            // The per-sequence check sizing this test was written for (LARCH_GUESS_POOL=0).
            s.pool_guesses = false;
            s.costs = Costs::fixed(|d, g| 1.0 + 0.25 * d as f64 + 0.05 * g as f64);
            let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
            let (r, _rx, _) = req(1, vec![5; 3], 100, 0);
            s.admit(r);
            let plan = s.schedule(&limits, 1);
            complete_right(&mut s, &plan, 1);
            s.reqs.get_mut(&1).unwrap().hits = Hits::from_prior(0.8);
            let mut d = Counted(0);
            let plan = s.schedule_with(&limits, 2, Some(&mut d));
            let r = &s.reqs[&1];
            assert_eq!((d.0 == 0, r.host_check), (alone, alone), "{share}");
            assert_eq!((plan.guessed, r.guesses), (4, 4), "{share}");
            let a = r.hits.acceptance();
            complete_right(&mut s, &plan, 2);
            assert_eq!(s.tot.host_rounds, u64::from(alone), "{share}");
            let moved = s.reqs[&1].hits.acceptance() != a;
            assert_eq!(moved, !alone, "{share}");
            let labels: Vec<_> = s.boards[0].calib[0].iter().map(|t| (t.n, t.kept)).collect();
            let tenth = (share * 10.0).min(9.0) as usize;
            assert_eq!(labels[tenth], (4, 4), "{share}: {labels:?}");
        }
    }

    /// A draft tree with odds: rows 1 and 2 (tokens 1, then 1 under it) and row 3 (token 3) under
    /// the last token.
    struct Tree;

    impl Drafter for Tree {
        fn propose(&mut self, _: u64, _: Namespace, _: &[u32], _: usize, _: &mut Vec<u32>) {}

        fn propose_tree(
            &mut self,
            _: u64,
            _: Namespace,
            _: &[u32],
            _: usize,
            out: &mut Vec<u32>,
            parents: &mut Vec<i32>,
            _: &larch_model::odds::Acceptance,
            odds: &mut Vec<RowOdds>,
        ) -> bool {
            (*out, *parents) = (vec![1, 1, 3], vec![0, 1, 0]);
            *odds = [0.9, 0.8, 0.05]
                .map(|chance| RowOdds {
                    chance,
                    feature: 0.0,
                    cap: 1.0,
                })
                .to_vec();
            true
        }
    }

    /// With trees, a host draft weaker than the draft model's tree hangs what it adds under the
    /// row where it leaves the tree, its rows priced by the board and never labelled for the draft
    /// model's own fit (no draft probability).
    #[test]
    fn a_host_draft_grafts_onto_the_draft_tree() {
        let mut s = Scheduler::new(256);
        (s.guess_max, s.trees, s.board) = (6, true, true);
        // The per-sequence check sizing this test was written for (LARCH_GUESS_POOL=0).
        s.pool_guesses = false;
        s.drafter = Box::new(Host(vec![1, 9, 9, 9], 0.5));
        s.costs = Costs::fixed(|d, g| 1.0 + 0.25 * d as f64 + 0.01 * g as f64);
        let limits = lim(Policy::DecodeFirst, 8, 64, 0.95);
        let (r, _rx, _) = req(1, vec![5; 3], 100, 0);
        s.admit(r);
        let plan = s.schedule(&limits, 1);
        complete_right(&mut s, &plan, 1);
        s.reqs.get_mut(&1).unwrap().hits = Hits::from_prior(0.95);
        let plan = s.schedule_with(&limits, 2, Some(&mut Tree));
        let r = &s.reqs[&1];
        assert!(!r.host_check && plan.guessed == r.guesses, "{:?}", r.tree);
        let guesses = &r.seq.tokens[r.seq.tokens.len() - r.guesses..];
        use crate::board::Agree::*;
        assert_eq!(r.host.agree, [Top, Absent, Unknown, Unknown]);
        // The first 9 hangs under the first 1 (row 1), each next 9 under the one before.
        let nine = guesses.iter().position(|&t| t == 9).expect("a host row");
        let parent = r.tree[nine] as usize;
        assert!(
            parent > 0 && guesses[parent - 1] == 1 && r.tree[parent - 1] == 0,
            "{guesses:?} {:?}",
            r.tree
        );
        assert!(r.tree_odds[nine].feature.is_nan() && r.tree_odds[nine].chance > 0.0);
    }

    /// Samples count a check's sequence as decoding and its rows as no prompt tokens.
    #[test]
    fn a_check_counts_as_decode_in_samples() {
        let (mut s, limits, _rx) = guessing(64, &[(1, 3), (2, 3)]);
        let plan = s.schedule(&limits, 1);
        assert_eq!(plan.counts(), (0, 2, 6));
        s.complete(&plan, [token(1), token(2)], 1);
        assert_eq!(s.schedule(&limits, 2).counts(), (2, 0, 0));
    }

    /// The tokens of conversation `c`: `n` of them, apart from every other conversation's.
    fn conversation(c: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 100 + c * 100_000 + i).collect()
    }

    /// Admits a turn of session `c`: `history` (which its next turn repeats) then a generation
    /// prompt; history ends where the generation prompt starts.
    fn agent_turn(s: &mut Scheduler, id: u64, c: u32, history: &[u32]) -> Receiver<EngineEvent> {
        let mut prompt = history.to_vec();
        prompt.extend([3, 4]);
        let (mut r, rx, _) = req(id, prompt, 1, u64::from(c));
        r.history_end = history.len();
        s.admit(r);
        rx
    }

    /// Four agents' 20k-token conversations on a hybrid with two state slots and one seat: each
    /// turn's snapshot needs a slot that only the least recently parked conversation holds. Its
    /// state moves to host memory and its KV stays, so every second turn reuses its whole history.
    #[test]
    fn four_long_conversations_resume_their_history() {
        let mut s = Scheduler::new(8192);
        s.set_state_slots(2);
        s.state_size = 1;
        let limits = lim(Policy::DecodeFirst, 1, 2048, 0.99);
        let mut t = 0;
        let first: Vec<_> = (1..=4).map(|c| conversation(c, 20_000)).collect();
        let rx: Vec<_> = (1..=4)
            .map(|c| agent_turn(&mut s, c as u64, c, &first[c as usize - 1]))
            .collect();
        run_all(&mut s, &limits, &[90], &mut t);
        assert!(rx.iter().all(|rx| cached(rx) == 0));
        let rx: Vec<_> = (1..=4)
            .map(|c| {
                let mut next = first[c as usize - 1].clone();
                next.extend(conversation(c + 10, 1500));
                agent_turn(&mut s, 10 + c as u64, c, &next)
            })
            .collect();
        run_all(&mut s, &limits, &[90], &mut t);
        let reused: Vec<_> = rx.iter().map(cached).collect();
        assert_eq!(reused, [20_000; 4]);
        s.check();
    }

    /// Four agents taking turns on a dense model whose pool holds one and a half of their
    /// conversations: without spilling, each turn's start drops the parked conversation it needs
    /// next; with parked KV moving out of the pool, every later turn reuses its whole history.
    #[test]
    fn agents_past_the_pool_resume_from_spilled_kv() {
        let limits = lim(Policy::DecodeFirst, 1, 2048, 0.99);
        let system = conversation(0, 2048);
        let history = |c: u32, turns: usize| {
            let mut h = system.clone();
            for t in 0..turns {
                h.extend(conversation(c * 10 + t as u32, 1024));
            }
            h
        };
        let run = |spill: bool, hybrid: bool| {
            // Up to 5120 tokens of conversation each; 384 blocks = 6144 tokens.
            let mut s = Scheduler::new(384);
            s.configure_prefix_cache(256);
            if spill {
                (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
            }
            if hybrid {
                // A slot each, a running turn's snapshot's and one spare: no state moves to host.
                s.set_state_slots(6);
                (s.state_size, s.spill_bytes) = (1, usize::MAX);
            }
            let mut t = 0;
            let mut reused = Vec::new();
            for turn in 1..=3 {
                for c in 1..=4u32 {
                    let id = u64::from(turn as u32 * 10 + c);
                    let rx = agent_turn(&mut s, id, c, &history(c, turn));
                    run_all(&mut s, &limits, &[90], &mut t);
                    if turn > 1 {
                        reused.push(cached(&rx));
                    }
                }
            }
            s.check();
            reused
        };
        for hybrid in [false, true] {
            let kept = run(true, hybrid);
            // Each later turn reuses its previous turn's history (a dense model's whole prompt).
            for (i, &r) in kept.iter().enumerate() {
                let turn = 2 + i / 4;
                assert!(
                    r as usize >= system.len() + 1024 * (turn - 1),
                    "{hybrid} {kept:?}"
                );
            }
            let dropped = run(false, hybrid);
            assert!(
                dropped.iter().sum::<u32>() < kept.iter().sum::<u32>(),
                "{hybrid} {dropped:?} against {kept:?}"
            );
        }
    }

    /// Two chats decoding long answers in a pool that holds one and a half of them: the newer
    /// gives way. With KV moving out of the pool, it parks its KV and state mid-answer, its KV goes
    /// to disk, and it goes on from where it stopped with nothing computed again; without, or where
    /// the write to disk fails, it computes its tokens again. All answer the same, on a dense
    /// model and a hybrid.
    #[test]
    fn a_chat_that_gives_way_copies_its_kv_out() {
        let limits = lim(Policy::DecodeFirst, 2, 2048, 1.0);
        let run = |spill: bool, fail: bool, hybrid: bool| {
            if fail {
                FAILED_WRITES.with_borrow_mut(|f| f.push(2));
            }
            // 140 tokens of KV each at the end; 12 blocks hold 192.
            let mut s = Scheduler::new(12);
            if spill {
                (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
            }
            if hybrid {
                s.set_state_slots(4);
                (s.state_size, s.spill_bytes) = (1, usize::MAX);
            }
            let mut t = 0;
            let rx: Vec<_> = (1..=2u32)
                .map(|c| {
                    let (r, rx, _) = req(u64::from(c), conversation(c, 40), 100, u64::from(c));
                    s.admit(r);
                    rx
                })
                .collect();
            run_all(&mut s, &limits, &[90], &mut t);
            s.check();
            assert!(FAILED_WRITES.with_borrow(Vec::is_empty), "the write ran");
            let answers: Vec<Vec<u32>> = (rx.iter())
                .map(|rx| {
                    (rx.try_iter())
                        .filter_map(|e| match e {
                            EngineEvent::Token { id, .. } => Some(id),
                            _ => None,
                        })
                        .collect()
                })
                .collect();
            (s.tot.preemptions, s.tot.recomputed_tokens, answers)
        };
        for hybrid in [false, true] {
            let (preempted, recomputed, copied) = run(true, false, hybrid);
            assert!(preempted > 0, "{hybrid}: nothing gave way");
            assert_eq!(recomputed, 0, "{hybrid}: computed again");
            let (preempted, recomputed, again) = run(false, false, hybrid);
            assert!(preempted > 0 && recomputed > 0, "{hybrid}");
            assert_eq!(copied, again, "{hybrid}: the answers");
            let (preempted, recomputed, failed) = run(true, true, hybrid);
            assert!(preempted > 0 && recomputed > 0, "{hybrid}: a failed write");
            assert_eq!(copied, failed, "{hybrid}: the answers after a failed write");
            assert!(
                copied.iter().all(|a| a.len() == 100),
                "{hybrid}: {copied:?}"
            );
        }
    }

    /// A hybrid chat holding its history-end snapshot when it gives way parks the snapshot, its
    /// KV cut back to the history end: its restart computes only the tokens past it again, and
    /// its turn's end parks the history for the next turn as it does without giving way.
    #[test]
    fn a_hybrid_chat_that_gives_way_keeps_its_history_end_snapshot() {
        let limits = lim(Policy::DecodeFirst, 2, 2048, 1.0);
        let run = |spill: bool| {
            let mut s = Scheduler::new(12);
            if spill {
                (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
            }
            // Spare slots: neither turn starts short of one for its snapshot.
            s.set_state_slots(6);
            (s.state_size, s.spill_bytes) = (1, usize::MAX);
            let mut t = 0;
            let rx: Vec<_> = (1..=2u32)
                .map(|c| {
                    let (mut r, rx, _) = req(u64::from(c), conversation(c, 40), 100, u64::from(c));
                    r.history_end = 32;
                    s.admit(r);
                    rx
                })
                .collect();
            run_all(&mut s, &limits, &[90], &mut t);
            s.check();
            let answers: Vec<Vec<u32>> = (rx.iter())
                .map(|rx| {
                    (rx.try_iter())
                        .filter_map(|e| match e {
                            EngineEvent::Token { id, .. } => Some(id),
                            _ => None,
                        })
                        .collect()
                })
                .collect();
            let parked: Vec<usize> = (1..=2).map(|c| s.parked[&c].n_kv).collect();
            (s.tot.preemptions, s.tot.recomputed_tokens, answers, parked)
        };
        let (preempted, copied, answers, parked) = run(true);
        let (_, recomputed, again, parked_again) = run(false);
        assert!(preempted > 0, "nothing gave way");
        // Only the tokens past the history end, where a recompute takes them all.
        assert!(
            copied > 0 && copied < recomputed,
            "{copied} of {recomputed}"
        );
        assert_eq!(answers, again);
        assert!(answers.iter().all(|a| a.len() == 100), "{answers:?}");
        assert_eq!((parked, parked_again), (vec![32, 32], vec![32, 32]));
    }

    /// After a reload to fewer state slots every answer under way has a slot for its state before any
    /// has one for its history-end snapshot; with slots enough both keep both.
    #[test]
    fn resumed_states_go_before_snapshots() {
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.95);
        for (slots, kept) in [(2, [false, false]), (3, [true, false]), (4, [true, true])] {
            let mut s = Scheduler::new(64);
            s.set_state_slots(4);
            let (mut t, mut rx) = (0, Vec::new());
            for c in 1..=2u32 {
                let (mut r, events, _) = req(u64::from(c), conversation(c, 40), 60, u64::from(c));
                r.history_end = 32;
                s.admit(r);
                rx.push(events);
                for _ in 0..4 {
                    step(&mut s, &limits, &[90], &mut t);
                }
                assert!(
                    s.reqs[&u64::from(c)].snap.is_some(),
                    "chat {c} holds its snapshot"
                );
            }
            let before = s.tot.preemptions;
            let out = s.suspend();
            // The engine copies each state from its old slot to its new one.
            let old = std::mem::take(&mut s.shadow);
            s.reset_pool(64);
            s.set_state_slots(slots);
            for (i, st) in out.into_iter().enumerate() {
                let (_, was, was_snap) = st.homes();
                let (_, state, snap) = s.resume(st, false, 1 - i).expect("it goes on");
                for (from, to) in [(was, state), (was_snap, snap)] {
                    if let (Some(from), Some(to)) = (from, to) {
                        s.shadow.insert(to, old[&from].clone());
                    }
                }
                assert_eq!(
                    (state.is_some(), snap.is_some()),
                    (true, kept[i]),
                    "{slots} slots"
                );
                let end = s.reqs[&(i as u64 + 1)].history_end;
                assert_eq!(end, if kept[i] { 32 } else { 0 });
            }
            assert_eq!((s.n_running(), s.tot.preemptions), (2, before));
            s.check();
            run_all(&mut s, &limits, &[90], &mut t);
            for (i, kept) in kept.into_iter().enumerate() {
                assert_eq!(s.parked[&(i as u64 + 1)].n_kv == 32, kept, "{slots} slots");
            }
        }
    }

    /// A chat cancelled while its KV is out of the pool, after it gave way, ends as any cancel
    /// does: its copy stays as its conversation's history, which the conversation's next turn
    /// loads back and reuses.
    #[test]
    fn a_chat_cancelled_while_copied_out_leaves_its_history() {
        let limits = lim(Policy::DecodeFirst, 2, 2048, 1.0);
        let mut s = Scheduler::new(12);
        (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
        let mut t = 0;
        let (first, _one, _) = req(1, conversation(1, 40), 100, 1);
        let (second, _two, cancel) = req(2, conversation(2, 40), 100, 2);
        s.admit(first);
        s.admit(second);
        while s.tot.preemptions == 0 {
            step(&mut s, &limits, &[90], &mut t);
        }
        let copied = s.parked[&2].n_kv;
        assert!(copied > 40 && s.parked[&2].kv.is_some(), "{copied}");
        cancel.store(true, Ordering::Relaxed);
        run_all(&mut s, &limits, &[90], &mut t);
        s.check();
        assert!(!s.reqs.contains_key(&2));
        assert_eq!(s.parked[&2].n_kv, copied);
        let mut prompt = conversation(2, 40);
        prompt.extend(conversation(3, 8));
        let (next, rx, _) = req(3, prompt, 4, 2);
        s.admit(next);
        run_all(&mut s, &limits, &[90], &mut t);
        s.check();
        assert_eq!(cached(&rx), 40);
    }

    /// A KV file that fails partway through its read, after the scheduler checked its length:
    /// that turn reads its history again while another chat keeps decoding, and nothing fails.
    #[test]
    fn a_kv_read_failing_partway_reads_its_history_again() {
        let limits = lim(Policy::DecodeFirst, 2, 2048, 0.99);
        let system = conversation(0, 2048);
        let history = |c: u32, turns: usize| {
            let mut h = system.clone();
            for t in 0..turns {
                h.extend(conversation(c * 10 + t as u32, 1024));
            }
            h
        };
        // With room, agent 1's turn starts on the load (a prefill chunk, or a decode row where
        // one token follows its history) and goes back to the queue; short of blocks beside
        // agent 4, its start waits and its parked sequence goes whole.
        for (pool, started, one) in [(512, true, false), (512, true, true), (384, false, false)] {
            let mut s = Scheduler::new(pool);
            s.configure_prefix_cache(256);
            (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
            let mut t = 0;
            for c in 1..=4u32 {
                agent_turn(&mut s, u64::from(10 + c), c, &history(c, 1));
                run_all(&mut s, &limits, &[90], &mut t);
            }
            for c in 1..=4u64 {
                if s.parked.get(&c).is_some_and(|p| p.kv.is_none()) {
                    assert!(s.spill_kv(c));
                    let spill = s.kv_out.last().expect("queued").0;
                    s.kv_spilled(spill, Some(tempfile::tempfile().unwrap()));
                    let file = s.parked[&c].kv.as_ref().unwrap().file.as_ref().unwrap();
                    file.set_len(
                        (s.parked[&c].kv.as_ref().unwrap().blocks * s.kv_block_bytes) as u64,
                    )
                    .unwrap();
                }
            }
            s.kv_out.clear();
            // Agent 4 decodes a long answer while agent 1's load fails.
            let (tx, other) = channel();
            let r = Request {
                stop_tokens: vec![STOP],
                session: 4,
                keep_kv: true,
                ..Request::new(history(4, 2), 64)
            };
            s.admit(Req::new(40, r, tx, Arc::new(AtomicBool::new(false)), 1));
            step(&mut s, &limits, &[90], &mut t);
            FAILED_LOADS.with_borrow_mut(|f| f.push(1));
            let (preempted, credited) = (s.tot.preemptions, s.reused_prompt_tokens);
            let rx = if one {
                let mut prompt = s.parked[&1].tokens.clone();
                prompt.push(7);
                let (r, rx, _) = req(21, prompt, 1, 1);
                s.admit(r);
                rx
            } else {
                agent_turn(&mut s, 21, 1, &history(1, 2))
            };
            run_all(&mut s, &limits, &[90], &mut t);
            assert!(FAILED_LOADS.with_borrow(Vec::is_empty), "the load ran");
            s.check();
            if started {
                // It went back to the queue once and computes the history it had loaded again.
                assert_eq!(s.tot.preemptions, preempted + 1, "pool {pool} one {one}");
                assert!(s.tot.recomputed_tokens > 0, "pool {pool} one {one}");
            }
            // Its usage, and the scheduler's count, credit only what it reused in the end: the
            // shared system prompt from the prefix cache.
            let reused = cached(&rx) as usize;
            assert_eq!(reused, system.len(), "pool {pool} one {one}");
            assert_eq!(
                s.reused_prompt_tokens - credited,
                reused as u64,
                "pool {pool} one {one}"
            );
            assert!(
                other
                    .try_iter()
                    .any(|e| matches!(e, EngineEvent::Done { .. })),
                "pool {pool}"
            );
        }
    }

    /// Where the engine may write to disk, checkpoints go to files; one whose file cannot be read
    /// back leaves the cache, and the request that was to start there starts again without it, its
    /// state as fed (the shadow checks every row's).
    #[test]
    fn an_unreadable_checkpoint_file_starts_again_without_it() {
        crate::prefix::FAKE_CHECKPOINT_FILES.set(Some(true));
        let mut s = Scheduler::new(128);
        s.set_state_slots(2);
        s.configure_prefix_cache(24);
        (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
        let limits = lim(Policy::DecodeFirst, 2, 512, 0.95);
        let mut t = 0;
        let prompt: Vec<u32> = (0..64).chain([1]).collect();
        let (r, _, _) = req(1, prompt.clone(), 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let chain = s.prefix.lookup((0, 0), &prompt);
        let saved = chain
            .iter()
            .filter(|&&b| s.prefix.has_checkpoint(b))
            .count();
        assert!(saved > 0, "a checkpoint");
        for &b in &chain {
            let c = s.prefix.checkpoint(b);
            assert!(
                c.is_none_or(|c| matches!(c, Checkpoint::File(..))),
                "in a file"
            );
        }
        // The same prompt starts at the last one, read back as saved.
        let (r, rx, _) = req(2, prompt.clone(), 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        let reused = cached(&rx);
        assert!(reused > 0, "it started at a checkpoint");
        // Again, but the file fails to read: back to the queue once, and nothing reused there.
        UNREADABLE_CHECKPOINTS.set(true);
        let preempted = s.tot.preemptions;
        let (r, rx, _) = req(3, prompt.clone(), 1, 0);
        s.admit(r);
        run_all(&mut s, &limits, &[90], &mut t);
        assert!(!UNREADABLE_CHECKPOINTS.get(), "the load ran");
        assert_eq!(s.tot.preemptions, preempted + 1);
        assert!(cached(&rx) < reused, "it did not start at the unread one");
        s.check();
        crate::prefix::FAKE_CHECKPOINT_FILES.set(None);
    }

    /// Where checkpoints go to files, they may hold half the disk quota and the parked KV the
    /// other half: a spill that would take the parked KV past its half stays in the pool, so the
    /// two together stay within the quota. The KV used to count against the whole quota, and the
    /// checkpoints' files on top of it.
    #[test]
    fn checkpoint_files_and_parked_kv_share_the_disk_quota() {
        let limits = lim(Policy::DecodeFirst, 2, 2048, 0.99);
        let mut s = Scheduler::new(512);
        // Each agent parks 24 blocks of 1 byte (a 384-token conversation): room for one in half
        // the quota, two in all of it.
        (s.kv_block_bytes, s.kv_spill_bytes) = (1, 60);
        crate::prefix::FAKE_CHECKPOINT_FILES.set(Some(true));
        s.configure_prefix_cache(256);
        assert_eq!((s.prefix.disk_share(), s.disk_quota()), (30, 30));
        let mut t = 0;
        for c in 1..=2u32 {
            agent_turn(&mut s, u64::from(10 + c), c, &conversation(c, 382));
            run_all(&mut s, &limits, &[90], &mut t);
        }
        assert_eq!(s.parked[&1].blocks.len(), 24);
        assert!(s.spill_kv(1));
        assert!(
            !s.spill_kv(2),
            "the parked KV went past its half of the quota"
        );
        s.check();
        crate::prefix::FAKE_CHECKPOINT_FILES.set(None);
    }

    /// A copy to disk still being written when its session is released keeps its file on disk
    /// until the thread ends: its bytes count against the quota until then, so another spill
    /// cannot take them while they are still held. They used to go free with the session.
    #[test]
    fn a_release_during_a_spill_write_keeps_its_bytes_until_the_write_ends() {
        let limits = lim(Policy::DecodeFirst, 2, 2048, 0.99);
        let mut s = Scheduler::new(512);
        (s.kv_block_bytes, s.kv_spill_bytes) = (1, 30);
        let mut t = 0;
        for c in 1..=2u32 {
            agent_turn(&mut s, u64::from(10 + c), c, &conversation(c, 382));
            run_all(&mut s, &limits, &[90], &mut t);
        }
        assert!(s.spill_kv(1));
        let (spill, _) = s.kv_out.pop().expect("a spill to copy");
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let job = std::thread::spawn(move || {
            let _ = wait.recv();
            Ok(())
        });
        s.kv_spilled_writing(spill, tempfile::tempfile().unwrap(), job);
        assert_eq!(s.disk_held(), 24);
        s.release_session(1);
        assert_eq!(s.disk_held(), 24, "the write still holds its file");
        assert!(!s.spill_kv(2), "a spill took the bytes still being written");
        go.send(()).unwrap();
        while s.disk_held() != 0 {
            std::thread::yield_now();
        }
        assert!(s.spill_kv(2));
        s.check();
    }

    /// A spill queued for its copy whose sequence a later turn of the session replaces, and
    /// spills again, before the engine copies: the copy and its file are each spill's own, so the
    /// replacement's next turn loads its own KV, not the older turn's. Both copies used to name
    /// the session, so the first file (the older turn's blocks) landed on the replacement, whose
    /// restore then read the older turn's tail under its own tokens.
    #[test]
    fn a_replaced_spill_keeps_its_copy_off_the_replacement() {
        use std::io::{Read, Seek, Write};
        let limits = lim(Policy::DecodeFirst, 2, 2048, 0.99);
        let mut s = Scheduler::new(512);
        (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
        let mut t = 0;
        // The older turn of session 1, and another turn whose sequence stands in for the session's
        // overlapping later turn (same history, another tail).
        let shared = conversation(1, 256);
        let older = [&shared[..], &conversation(7, 126)[..]].concat();
        let later = [&shared[..], &conversation(8, 126)[..]].concat();
        agent_turn(&mut s, 11, 1, &older);
        run_all(&mut s, &limits, &[90], &mut t);
        agent_turn(&mut s, 12, 2, &later);
        run_all(&mut s, &limits, &[90], &mut t);
        assert!(s.spill_kv(1));
        let first = s.kv_out[0].0;
        // As a finish replaces the session's parked sequence with the later turn's.
        let mut gone = s.parked.remove(&1).expect("parked");
        free(&mut s.blocks, &mut gone);
        let replacement = s.parked.remove(&2).expect("parked");
        let tokens = replacement.tokens.clone();
        s.parked.insert(1, replacement);
        assert!(s.spill_kv(1));
        assert_eq!(s.kv_out.len(), 2, "both copies queued");
        let out = s.take_kv_out();
        assert!(
            out.iter().all(|&(spill, _)| spill != first),
            "the replaced spill is not copied"
        );
        // Each copy's file holds its own turn's bytes.
        let mut wrote = Vec::new();
        for (spill, blocks) in [(first, vec![0u32; 1])].into_iter().chain(out) {
            let mut file = tempfile::tempfile().unwrap();
            let fill = if spill == first { b'A' } else { b'B' };
            let n = if spill == first { 1 } else { blocks.len() };
            file.write_all(&vec![fill; n * s.kv_block_bytes]).unwrap();
            wrote.push(fill);
            s.kv_spilled(spill, Some(file));
        }
        assert_eq!(wrote, [b'A', b'B']);
        let k = s.parked[&1].kv.as_ref().expect("spilled");
        let mut got = Vec::new();
        let mut file = k.file.as_ref().expect("copied").try_clone().unwrap();
        file.rewind().unwrap();
        file.read_to_end(&mut got).unwrap();
        assert!(
            !got.is_empty() && got.iter().all(|&b| b == b'B'),
            "the later turn's own KV"
        );
        // Its next turn loads that file back.
        let mut next = tokens.clone();
        next.extend(conversation(9, 20));
        let _rx = agent_turn(&mut s, 13, 1, &next);
        step(&mut s, &limits, &[90], &mut t);
        run_all(&mut s, &limits, &[90], &mut t);
        s.check();
    }

    /// A parked state's or checkpoint's file still being written or read ahead when its owner
    /// goes (a release, an eviction, a cut replaced) keeps its bytes counted until the thread
    /// ends, as a KV spill's write does: the thread holds the file on disk until then. They used
    /// to go free with the owner.
    #[test]
    fn a_state_file_thread_keeps_its_bytes_until_it_ends() {
        let limits = lim(Policy::DecodeFirst, 2, 2048, 0.99);
        let mut s = Scheduler::new(512);
        let mut t = 0;
        for c in 1..=2u32 {
            agent_turn(&mut s, u64::from(10 + c), c, &conversation(c, 382));
            run_all(&mut s, &limits, &[90], &mut t);
        }
        s.state_size = 7;
        assert_eq!(s.disk_held(), 0);
        let mut go = Vec::new();
        let mut held = |s: &Scheduler| {
            let (send, wait) = std::sync::mpsc::channel::<()>();
            go.push(send);
            let job = std::thread::spawn(move || {
                let _ = wait.recv();
                Err(std::io::Error::other("never read"))
            });
            StateFile::Busy(Job::new(job, 7, &s.orphans))
        };
        let file = held(&s);
        s.parked.get_mut(&1).expect("parked").disk = Some(file);
        let file = held(&s);
        s.parked.get_mut(&2).expect("parked").cut = Some((100, Held::Disk(file)));
        let file = held(&s);
        s.parked.get_mut(&2).expect("parked").disk = Some(file);
        assert_eq!(s.disk_held(), 21);
        s.release_session(1);
        assert_eq!(
            s.disk_held(),
            21,
            "a released state's write still holds its file"
        );
        s.parked.get_mut(&2).expect("parked").cut = Some((200, Held::Ram(Arc::default())));
        assert_eq!(
            s.disk_held(),
            21,
            "a replaced cut's write still holds its file"
        );
        s.drop_parked(2, &mut 0);
        assert_eq!(
            s.disk_held(),
            21,
            "an evicted state's write still holds its file"
        );
        go.into_iter().for_each(|g| g.send(()).unwrap());
        while s.disk_held() != 0 {
            std::thread::yield_now();
        }
    }

    /// A restore queued for the engine still holds its file on disk, so it counts against the
    /// disk budget until the engine reads it back.
    #[test]
    fn a_queued_restore_counts_against_the_disk_budget() {
        let mut s = Scheduler::new(64);
        s.kv_block_bytes = 10;
        assert_eq!(s.disk_held(), 0);
        s.kv_in.push(KvLoad {
            session: 1,
            blocks: vec![3, 4],
            skip: 1,
            total: 3,
            file: tempfile::tempfile().unwrap(),
        });
        assert_eq!(s.disk_held(), 30);
    }

    /// A conversation whose KV file came up short reads its history again; the others resume as
    /// before, and nothing fails.
    #[test]
    fn a_short_kv_file_reads_its_history_again() {
        let limits = lim(Policy::DecodeFirst, 1, 2048, 0.99);
        let system = conversation(0, 2048);
        let history = |c: u32, turns: usize| {
            let mut h = system.clone();
            for t in 0..turns {
                h.extend(conversation(c * 10 + t as u32, 1024));
            }
            h
        };
        let mut s = Scheduler::new(384);
        s.configure_prefix_cache(256);
        (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
        // One pool's worth of parked references, so parking the agents' shared history spills.
        s.park_refs = 1;
        let mut t = 0;
        for c in 1..=4u32 {
            agent_turn(&mut s, u64::from(10 + c), c, &history(c, 1));
            run_all(&mut s, &limits, &[90], &mut t);
        }
        // Agents 1 and 2 are on disk by now; cut agent 1's file short.
        let short = (s.parked.get(&1).and_then(|p| p.kv.as_ref()))
            .and_then(|k| k.file.as_ref())
            .expect("agent 1's KV on disk");
        short.set_len(1).unwrap();
        assert!(s.parked.get(&2).is_some_and(|p| p.kv.is_some()));
        let mut reused = Vec::new();
        for c in 1..=2u32 {
            let rx = agent_turn(&mut s, u64::from(20 + c), c, &history(c, 2));
            run_all(&mut s, &limits, &[90], &mut t);
            reused.push(cached(&rx) as usize);
        }
        s.check();
        assert!(reused[0] < system.len() + 1024, "{reused:?}");
        assert!(reused[1] >= system.len() + 1024, "{reused:?}");
    }

    /// Eight agents at once on a hybrid whose pool holds about two of their histories, as `larch
    /// serve` runs them: every waiting one's KV moves to disk and each next turn loads it back.
    /// With a slot each and no spare (the M5's q36 load), a turn takes no snapshot at its history
    /// end: its state parks at its reply's end, which the next prompt does not repeat, and the
    /// turn resumes at the checkpoint by its history end that went out with its KV, reading at
    /// most a block of its history again.
    #[test]
    fn concurrent_agents_on_a_hybrid_resume_from_spilled_kv() {
        for slots in [16, 8] {
            concurrent_agents_on_a_hybrid(slots);
        }
    }

    /// Eight agents on four state slots: the parked states past the slots outgrow host memory's
    /// budget (one history's state here) and go to disk instead of taking their histories along.
    #[test]
    fn agents_past_the_slots_park_their_states_on_disk() {
        concurrent_agents_on_a_hybrid(4);
    }

    fn concurrent_agents_on_a_hybrid(slots: u32) {
        // The engine serves at most as many sequences at once as it has state slots.
        let limits = lim(Policy::DecodeFirst, slots.min(8) as _, 2048, 0.99);
        let system = conversation(0, 2048);
        let history = |c: u32, turns: usize| {
            let mut h = system.clone();
            for t in 0..turns {
                h.extend(conversation(c * 10 + t as u32, 1024));
            }
            h
        };
        let mut s = Scheduler::new(1280);
        s.configure_prefix_cache(256);
        (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
        s.set_state_slots(slots);
        // The state spill budget holds a few parked states (1 byte each here), and no checkpoint of
        // a 10k-token history (4 bytes a token): each agent still keeps its own, one per slot.
        (s.state_size, s.spill_bytes) = (1, 64);
        let mut t = 0;
        let mut reused = Vec::new();
        for turn in 1..=7 {
            let rx: Vec<_> = (1..=8u32)
                .map(|c| {
                    agent_turn(
                        &mut s,
                        u64::from(turn as u32 * 10 + c),
                        c,
                        &history(c, turn),
                    )
                })
                .collect();
            run_all(&mut s, &limits, &[90], &mut t);
            if turn > 1 {
                reused.extend(rx.iter().map(cached));
            }
        }
        s.check();
        for (i, &r) in reused.iter().enumerate() {
            let turn = 2 + i / 8;
            let history = system.len() + 1024 * (turn - 1);
            assert!(r as usize + BLOCK_TOKENS >= history, "{slots} {reused:?}");
        }
    }

    /// A start that takes the slot of a parked conversation whose own next turn waits behind it:
    /// that turn starts only once the state is in host memory, a step later, and reuses its whole
    /// history.
    #[test]
    fn a_spilled_session_waits_for_its_copy() {
        let mut s = Scheduler::new(256);
        s.set_state_slots(2);
        s.state_size = 1;
        let limits = lim(Policy::DecodeFirst, 2, 512, 0.99);
        let mut t = 0;
        let a = conversation(1, 64);
        // Each parks the state at its end in its slot: both slots hold parked states, the first
        // conversation's the older.
        for (id, prompt) in [(1, a.clone()), (3, conversation(3, 64))] {
            let (r, rx, _) = req(id, prompt, 1, id);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
            assert_eq!(cached(&rx), 0);
        }
        let (r, _b, _) = req(2, conversation(2, 40), 1, 2);
        s.admit(r);
        let mut next = a.clone();
        next.extend(conversation(11, 20));
        let rx = agent_turn(&mut s, 4, 1, &next);
        let plan = step(&mut s, &limits, &[90], &mut t);
        assert_eq!(plan.spills.iter().map(|s| s.1).collect::<Vec<_>>(), [1]);
        assert!(
            !plan.prefill.iter().any(|p| p.0 == 4),
            "it waits for the copy"
        );
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(cached(&rx), 64);
        s.check();
    }

    /// Two starts in one step each move a parked state out, though behind other apps host memory has
    /// room for one: neither parked conversation goes.
    #[test]
    fn two_starts_in_a_step_forget_no_parked_conversation() {
        let mut s = Scheduler::new(256);
        s.set_state_slots(2);
        (s.state_size, s.spill_bytes, s.lean) = (1, 1, true);
        (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
        let limits = lim(Policy::DecodeFirst, 2, 512, 0.99);
        let mut t = 0;
        for id in [1, 3] {
            let (r, _rx, _) = req(id, conversation(id as u32, 64), 1, id);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
        }
        let mut open = Vec::new();
        for id in [2, 4] {
            let (r, rx, _) = req(id, conversation(id as u32, 40), 1, id);
            s.admit(r);
            open.push(rx);
        }
        let plan = step(&mut s, &limits, &[90], &mut t);
        assert_eq!(plan.spills.len(), 2, "both starts in one step");
        assert_eq!(plan.n_reclaimed, 0);
        run_all(&mut s, &limits, &[90], &mut t);
        let on_disk = |s: &Scheduler| s.parked.values().filter(|p| p.disk.is_some()).count();
        assert!(
            on_disk(&s) >= 1,
            "one copy stays in memory, the other went on"
        );
        // Both conversations go on where they were.
        for id in [1, 3] {
            let mut next = conversation(id as u32, 64);
            next.extend(conversation(10 + id as u32, 20));
            let rx = agent_turn(&mut s, 20 + id, id as u32, &next);
            run_all(&mut s, &limits, &[90], &mut t);
            assert_eq!(cached(&rx), 64, "conversation {id}");
        }
        s.check();
    }

    /// A same-model reload takes along a parked chat whose KV went to disk: its next turn loads it back, where it
    /// read its whole history again.
    #[test]
    fn a_reload_carries_kv_on_disk() {
        let limits = lim(Policy::DecodeFirst, 1, 2048, 0.99);
        // One conversation of 160 tokens and half of another: the second's start moves the first's KV out.
        let mut s = Scheduler::new(16);
        (s.kv_block_bytes, s.kv_spill_bytes) = (1, usize::MAX);
        let mut t = 0;
        for c in [1, 2] {
            agent_turn(&mut s, u64::from(c), c, &conversation(c, 160));
            run_all(&mut s, &limits, &[90], &mut t);
        }
        let out = |s: &Scheduler| s.parked[&1].kv.as_ref().is_some_and(|k| k.file.is_some());
        assert!(out(&s), "on disk");
        let parked = s.carry_out();
        s.reset_pool(32);
        assert_eq!(parked.len(), 2);
        for (session, p) in parked {
            assert!(s.carry_in(session, p));
        }
        let mut next = conversation(1, 160);
        next.extend(conversation(11, 20));
        let rx = agent_turn(&mut s, 3, 1, &next);
        run_all(&mut s, &limits, &[90], &mut t);
        assert_eq!(cached(&rx), 160);
        s.check();
    }

    /// The parked states [`Scheduler::warm_states`] names for a thread to read ahead (the
    /// engine's LARCH_STATE_WARM=1) are the ones the next starts load: a waiting turn's own state
    /// in host memory, shared, not a copy; none for a turn whose state is still in its slot, or
    /// for a waiting request with nothing parked.
    #[test]
    fn the_states_read_ahead_are_those_the_starts_load() {
        let mut s = Scheduler::new(256);
        s.set_state_slots(2);
        s.state_size = 1;
        let limits = lim(Policy::DecodeFirst, 2, 512, 0.99);
        let mut t = 0;
        let a = conversation(1, 64);
        for (id, prompt) in [(1, a.clone()), (3, conversation(3, 64))] {
            let (r, _rx, _) = req(id, prompt, 1, id);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
        }
        let (r, _b, _) = req(2, conversation(2, 40), 1, 2);
        s.admit(r);
        assert!(s.warm_states(4, 2).is_empty(), "nothing parked");
        let mut next = a.clone();
        next.extend(conversation(11, 20));
        let rx = agent_turn(&mut s, 4, 1, &next);
        assert!(s.warm_states(4, 2).is_empty(), "a state in its slot");
        let plan = step(&mut s, &limits, &[90], &mut t);
        assert_eq!(plan.spills.iter().map(|s| s.1).collect::<Vec<_>>(), [1]);
        // Its state is in host memory now, and its turn waits.
        let ahead = s.warm_states(4, 2);
        assert_eq!(ahead.len(), 1, "the waiting turn's state");
        let mut loaded = None;
        while !s.is_idle() {
            let plan = step(&mut s, &limits, &[90], &mut t);
            for (_, state) in &plan.loads {
                if let Checkpoint::Ram(state) = state {
                    loaded.get_or_insert(Arc::ptr_eq(state, &ahead[0]));
                }
            }
        }
        assert_eq!(loaded, Some(true), "its start loads the state read ahead");
        assert_eq!(cached(&rx), 64);
        s.check();
    }

    /// Among parked conversations, those whose last turn ended in tool calls are taken last: a
    /// hybrid's slot and a dense model's KV both come from the oldest of the others first.
    #[test]
    fn tool_call_turns_are_evicted_last() {
        let limits = lim(Policy::DecodeFirst, 4, 512, 0.99);
        // A hybrid: three parked states in three slots, the oldest awaiting its tool results.
        let mut s = Scheduler::new(256);
        s.set_state_slots(3);
        let mut t = 0;
        for session in 1..=3 {
            let (r, _rx, _) = req(session, conversation(session as u32, 32), 1, session);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
        }
        s.awaits_tools(1);
        let (r, _rx, _) = req(4, conversation(4, 32), 1, 4);
        s.admit(r);
        step(&mut s, &limits, &[90], &mut t);
        assert_eq!(
            (1..=3).map(|c| s.parked_tokens(c)).collect::<Vec<_>>(),
            [32, 0, 32]
        );
        // A dense model: three parked sequences of two blocks in a pool of eight; a 48-token
        // prompt needs three, so one block comes from the second, not the oldest.
        let mut s = Scheduler::new(8);
        let mut t = 0;
        for session in 1..=3 {
            let (r, _rx, _) = req(session, conversation(session as u32, 32), 1, session);
            s.admit(r);
            run_all(&mut s, &limits, &[90], &mut t);
        }
        s.awaits_tools(1);
        let (r, _rx, _) = req(4, conversation(4, 48), 1, 4);
        s.admit(r);
        step(&mut s, &limits, &[90], &mut t);
        assert_eq!(
            (1..=3).map(|c| s.parked_tokens(c)).collect::<Vec<_>>(),
            [32, 16, 32]
        );
        s.check();
    }

    /// A state file gives back the bytes written, read ahead or not, once or twice read ahead, a
    /// read ahead started while the write still runs included.
    #[test]
    fn a_state_file_reads_back_what_it_wrote() {
        let bytes: Vec<u8> = (0..(3 << 20) + 7)
            .map(|i: u32| (i * 31 % 251) as u8)
            .collect();
        let orphans = Orphans::default();
        let plain = StateFile::write(None, bytes.clone(), &orphans).expect("written");
        assert_eq!(plain.take().unwrap(), bytes);
        let ahead = StateFile::write(None, bytes.clone(), &orphans)
            .expect("written")
            .prefetch(&orphans);
        assert_eq!(ahead.prefetched(), state_files_async());
        assert_eq!(ahead.prefetch(&orphans).take().unwrap(), bytes);
        assert!(
            !StateFile::write(None, bytes.clone(), &orphans)
                .expect("written")
                .prefetched()
        );
        // A read ahead of a file still being written reads it on its own thread.
        if let StateFile::Reading(job) = StateFile::write(None, bytes.clone(), &orphans)
            .expect("written")
            .prefetch(&orphans)
        {
            assert_eq!(job.join().unwrap().1.as_deref(), Some(&bytes[..]));
        }
        let mut done = StateFile::write(None, bytes.clone(), &orphans).expect("written");
        if let StateFile::Busy(job) = done {
            done = StateFile::Done(job.join().unwrap().0);
        }
        assert!(!done.prefetched() || !state_files_async());
        assert_eq!(done.prefetch(&orphans).take().unwrap(), bytes);
        assert!(StateFile::Lost.take().is_err());
    }
}
