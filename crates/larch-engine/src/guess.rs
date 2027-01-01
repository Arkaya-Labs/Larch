//! Speculative decoding's guesses: a [`Drafter`] proposes the tokens that follow a sequence, the
//! engine checks them in one multi-row step (sched.rs, engine.rs), and [`Costs`] sizes each check
//! from the measured step time and the sequence's acceptance ([`Hits`]).

use std::collections::HashMap;

use larch_kernels::{Buffer, DType, Device, DeviceProps, KError, Stream, Tensor};
use larch_model::odds::{Acceptance, Label, POSITIONS, RowOdds};
use larch_model::vision::IMAGE_TOKEN;
use larch_model::{
    Ask, DflashDrafter, DraftCache, DraftContext, MTP_GUESSES, Model, MtpCache, MtpDrafter, Taps,
    Transformer,
};

use crate::MAX_GUESSES;
use crate::guard;
use crate::sched::Namespace;

/// Proposes guessed tokens for a decoding sequence; the check step keeps only those the model
/// itself would have produced, so a drafter changes speed, never output.
pub trait Drafter {
    /// Appends to `out` up to `max` tokens guessed to follow `tokens` (the prompt, then the
    /// generated tokens; the last one is not fed yet) of request `id`, which runs under KV
    /// namespace `ns`. Appending none means no guess this step.
    fn propose(&mut self, id: u64, ns: Namespace, tokens: &[u32], max: usize, out: &mut Vec<u32>);

    /// For a drafter that scores its guesses: proposes as [`Drafter::propose`] does, with its
    /// chance of each guess in `conf`, and returns true. False, proposing nothing, for any other
    /// drafter. The scheduler asks one whose guesses cost the same at any count for all it may
    /// check, and a chained one ([`Drafter::pass_per_guess`]) for the guesses it would buy.
    fn propose_scored(
        &mut self,
        _id: u64,
        _ns: Namespace,
        _tokens: &[u32],
        _max: usize,
        _out: &mut Vec<u32>,
        _conf: &mut Vec<f32>,
    ) -> bool {
        false
    }

    /// For a drafter that grows draft trees: a tree of up to `guesses` guesses after `tokens`
    /// (rows 1.., the last token's row 0), each guess in `out` with its parent row in `parents`
    /// (0 = the last token's row, guess i is row i + 1, each after its parent), and true. A drafter
    /// that estimates them by the acceptance `model` puts each guess's odds in `odds` (its chance
    /// never above its parent's), which the scheduler sizes the check by and labels its rows
    /// with; else it leaves `odds` empty. False, proposing nothing, for any other drafter.
    #[allow(clippy::too_many_arguments)]
    fn propose_tree(
        &mut self,
        _id: u64,
        _ns: Namespace,
        _tokens: &[u32],
        _guesses: usize,
        _out: &mut Vec<u32>,
        _parents: &mut Vec<i32>,
        _model: &Acceptance,
        _odds: &mut Vec<RowOdds>,
    ) -> bool {
        false
    }

    /// For a host drafter the proposal board prices ([`crate::board`]): proposes as
    /// [`Drafter::propose`] does into `p.tokens`, each token's share of its context's continuations
    /// in `p.shares`, and the source and match length it drafted from. Any other drafter leaves `p`
    /// as it is (no source: no proposal).
    fn propose_host(
        &mut self,
        _id: u64,
        _ns: Namespace,
        _tokens: &[u32],
        _max: usize,
        _p: &mut crate::board::Proposal,
    ) {
    }

    /// Drafts ahead for decoding requests `asks` (each id, its tokens and the `max` its
    /// [`Drafter::propose_scored`] will ask), in one pass where the drafter can, so each request's
    /// next `propose_scored` with that `max` takes its draft from it. Nothing for a drafter that
    /// drafts one sequence at a time.
    fn draft_ahead(&mut self, _asks: &[(u64, &[u32], usize)]) {}

    /// Whether its proposals depend on other requests' outputs, which a seeded sampled request
    /// must not take: its guesses decide how its RNG is drawn.
    fn uses_history(&self) -> bool {
        false
    }

    /// Whether each guess it proposes takes a pass of its own, one after another (the MTP block's
    /// chain), so a check's draft costs a pass a guess; false where one pass makes every guess of a
    /// sequence (a DFlash block) or no draft model runs.
    fn pass_per_guess(&self) -> bool {
        false
    }

    /// Whether request `id`'s draft context began past its first token ([`Draft::begin`]): the text
    /// before that it cannot copy, so the scheduler's own drafter goes first where it can.
    fn began_late(&self, _id: u64) -> bool {
        false
    }

    /// Request `id`, which may have proposed under `ns`, ended having generated `output`.
    fn ended(&mut self, _id: u64, _ns: Namespace, _output: &[u32]) {}
}

/// Prompt lookup: finds the latest earlier occurrence of the sequence's last 3 tokens (else 2) and
/// proposes what followed it. The baseline [`crate::suffix::SuffixDrafter`] replaced as the
/// default: the tests measure the suffix drafts against it.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PromptLookup;

/// The n-gram lengths tried, longest first: a 3-token match predicts better, a 2-token one hits more.
#[cfg(test)]
const NGRAMS: [usize; 2] = [3, 2];

#[cfg(test)]
impl Drafter for PromptLookup {
    fn propose(&mut self, _: u64, _: Namespace, tokens: &[u32], max: usize, out: &mut Vec<u32>) {
        // ponytail: a linear scan per decode step (an 8k context is ~8k compares, microseconds);
        // index the n-grams if contexts reach 100k tokens.
        for n in NGRAMS {
            if tokens.len() <= n {
                continue;
            }
            let tail = &tokens[tokens.len() - n..];
            let found = tokens[..tokens.len() - 1]
                .windows(n)
                .rposition(|w| w == tail);
            if let Some(at) = found {
                let from = at + n;
                out.extend_from_slice(&tokens[from..(from + max).min(tokens.len())]);
                return;
            }
        }
    }
}

/// The most sequences one engine drafts for with its drafter: each holds a cache of the full
/// context, live or parked with its session. A sequence past them guesses with the scheduler's
/// drafter. Eight, Splash's most lanes (SPLASH_MAXIMUM_BATCH_WIDTH): every chat of an 8-chat
/// load may guess where the fit has room for its seat ([`crate::EngineOptions::drafter_auto`]).
pub(crate) const DRAFT_SEATS: usize = 8;

/// The draft seats a load allocates and its fit reserves for a startup `max_batch_seqs` and
/// [`crate::EngineOptions::guess_chats`] `chats`: only that many sequences check in a step, so a
/// cache past them would hold context no check reads. A live raise leaves the extra sequences to
/// the scheduler's drafter, so one chat pays for one cache.
// ponytail: a seat goes to the first sequence that starts while one is free (or takes the oldest
// parked one), so of several chats only the first guesses with the drafter when it later decodes
// alone, but where a chat may begin at any position ([`Draft::rejoin`]); hand the seat to the sole
// decoder (its cache refilled from the prompt) elsewhere too if a bench shows that case.
pub(crate) fn draft_seats(max_batch_seqs: u32, chats: u32) -> usize {
    (max_batch_seqs.min(chats) as usize).clamp(1, DRAFT_SEATS)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seat {
    Free,
    /// Request `id`'s cache, parking under `session` (0: none) when it ends; a `background` one's
    /// may go to a chat a person waits on ([`Draft::seat_to_begin`]).
    Live {
        id: u64,
        session: u64,
        background: bool,
    },
    /// A session's last turn, from engine time `at`: its next turn takes it over.
    Parked {
        session: u64,
        at: u64,
    },
}

/// A load's drafter and each seat's cache.
// One a load: boxing the larger variant saves nothing.
#[allow(clippy::large_enum_variant)]
enum Kind {
    /// A DFlash GGUF beside the target, with every batch row's taps (f32 `[target_layers * rows,
    /// d_model]`, [`Taps::out`]'s layout) and their rows (i32 `0..rows`).
    Dflash {
        d: DflashDrafter,
        caches: Vec<DraftCache>,
        taps: Buffer,
        iota: Buffer,
        d_model: i64,
    },
    /// The target's own MTP block, which holds its taps.
    Mtp {
        d: MtpDrafter,
        caches: Vec<MtpCache>,
    },
}

/// The drafter of a loaded model (a [`DflashDrafter`] or the target's [`MtpDrafter`]) and its
/// sequences' context. Every position a sequence commits (its prompt chunks, decode rows and a
/// check's kept rows) goes through [`Draft::observe`] from the step's taps, so a cache holds
/// exactly its sequence's KV positions; a sequence whose step starts past its cache (a prefix it
/// did not compute here) drops it and guesses with the scheduler's drafter until it ends, or
/// begins a new one there ([`Draft::rejoin`]).
pub(crate) struct Draft {
    kind: Kind,
    seats: Vec<Seat>,
    /// The tokens up to the end of each seat's cache, one a position, those before its context
    /// began ([`Self::begin`]) too: a request with no seat whose prompt starts with a free or
    /// parked seat's (a prefix-cache hit of a session-less chat's next turn) takes that seat over
    /// ([`Draft::sync`]).
    held: Vec<Vec<u32>>,
    /// The draft contexts of sessions whose parked seat another chat took, by session: the
    /// session's next turn puts its context back into a seat ([`Draft::sync`]) instead of guessing
    /// without the drafter until it ends. A ring drafter's only ([`DraftCache::save`]).
    saved: HashMap<u64, Saved>,
    /// The host bytes `saved` may hold, its oldest dropped past them ([`draft_swap_bytes`]); 0
    /// keeps none.
    pub(crate) swap_bytes: u64,
    /// `saved` keeps contexts on the device ([`DraftCache::save_into`]): a seat's context leaves by
    /// a device copy and comes back by reference, with no wait for the device on the engine thread
    /// ([`draft_swap_device`]). Else on the host, through a download and an upload.
    pub(crate) device_swap: bool,
    /// Device rings no saved context holds, for the next [`Self::evict`]: a ring a restore put
    /// out of its seat, or a dropped context's, kept while they and `saved` fit `swap_bytes`.
    rings: Vec<Buffer>,
    /// Contexts that left a seat so far, kept or not: `saved`'s order.
    evictions: u64,
    /// A chat without a context begins one at the position it is at ([`Self::begin`]): under
    /// adaptive mode and after it, as a change of size drops every seat.
    pub(crate) rejoin: bool,
}

/// A session's draft context off its seat ([`Draft::saved`]): its cache's positions and context
/// rows, the tokens at those positions, and its place in the order of evictions.
struct Saved {
    ctx: DraftContext,
    held: Vec<u32>,
    at: u64,
}

/// Evictions after which a context no turn took back counts as its session's last ([`Draft::evict`]):
/// four times the most seats, so a session of a load cycling through 32 conversations still finds
/// its own.
const STALE_EVICTIONS: u64 = 4 * DRAFT_SEATS as u64;

/// LARCH_DRAFT_KV_Q8=1: a DFlash drafter's caches keep K and V in q8_0 pages where the target's
/// pool does (`target`, which [`crate::engine::kv_dtype`] probed: a Mac's serve and app by
/// default), else f16 as before. On q36's drafter (6 layers, 8 KV heads of 128) a seat's
/// 2,112-position ring takes 27.6 MB in place of 51.9, so 8 seats free 195 MB for the KV pool,
/// which held 496 blocks beside them at 16 conversations (11 Dec). The draft attends over the
/// pages as the target's attention does over q8_0 ones; only its guesses can change, never what a
/// check keeps. On by default on a Mac ([`crate::MAC`]; LARCH_DRAFT_KV_Q8=0 keeps f16): on the
/// 24 GB M5 (q36, 11 Dec, DM1) its checks kept as many guesses a row (0.5494 against 0.5486 at 6
/// seats) for 1.1 to 1.5 ms more drafter time a check step, and with f16 rings 8 seats at 16
/// conversations kept 1,418 KV blocks and ran 154.36 tok/s against 6 seats without either (146.64).
/// Elsewhere off until a run there measures it.
pub(crate) fn draft_kv(target: DType) -> DType {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on =
        *ON.get_or_init(|| std::env::var("LARCH_DRAFT_KV_Q8").map_or(crate::MAC, |v| v != "0"));
    match target {
        DType::Q8_0 if on => DType::Q8_0,
        _ => DType::F16,
    }
}

/// LARCH_DRAFT_SWAP_DEVICE: saved draft contexts ([`Draft::saved`]) stay on the device where its
/// memory is the host's (unified memory, or the CPU reference), within the same
/// [`draft_swap_bytes`]; `0` keeps them on the host, as before. A discrete GPU keeps them on the
/// host: its memory fit does not count them.
pub(crate) fn draft_swap_device(dev: &Device) -> Result<bool, KError> {
    if std::env::var("LARCH_DRAFT_SWAP_DEVICE").is_ok_and(|v| v == "0") {
        return Ok(false);
    }
    let p = dev.props()?;
    Ok(p.backend == larch_kernels::Backend::Cpu || p.flags & DeviceProps::CAP_UNIFIED != 0)
}

/// LARCH_DRAFT_SWAP_MIB: the MiB of host memory a load's drafter keeps of the draft contexts of
/// sessions whose parked seat another chat took ([`Draft::saved`]); 0 keeps none, so such a
/// session's later turns guess with the scheduler's drafter, as before. Default 384: the twelve
/// parked sessions of 16 conversations on four seats, at 25 MiB a context (a d-2048 drafter's
/// 2,048-position window and its context rows past it, [`larch_model::DraftShape::context_bytes`];
/// 12.5 MiB with LARCH_DRAFT_RING_F16=1, so the same MiB keep twice the sessions).
/// With every session's turn able to take a seat, at 16 conversations each turn after the first
/// guesses with its drafter, not only the 4 sessions that last took a free seat.
// ponytail: host memory, not files; move them to the KV spill files if swap shows on a small Mac.
pub(crate) fn draft_swap_bytes() -> u64 {
    static MIB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let mib = *MIB.get_or_init(|| {
        (std::env::var("LARCH_DRAFT_SWAP_MIB").ok())
            .and_then(|v| v.parse().ok())
            .unwrap_or(384)
    });
    mib << 20
}

/// One request's committed rows of a step, for [`Draft::observe`]: batch rows `rows`, from
/// position `start`, of its tokens `seq` (the MTP block reads them). A draft tree's kept branch
/// skips rows: row `rows[0] + t` holds the token at `start + t`, and the branch's rows go to the
/// positions from `start` on. `background`: nobody waits on it. `untapped`: the step ran without the
/// drafter's taps, or fed what the drafter cannot read, so the request loses its seat.
pub(crate) struct Fed<'a> {
    pub(crate) id: u64,
    pub(crate) session: u64,
    pub(crate) background: bool,
    pub(crate) start: usize,
    pub(crate) rows: Vec<u32>,
    pub(crate) seq: &'a [u32],
    pub(crate) untapped: bool,
}

/// MTP guesses a check tries when no cap is asked: llama.cpp's `--draft-max` default.
const MTP_DEFAULT_GUESSES: u32 = 3;

/// The guesses a check tries with a DFlash drafter of `block` rows, else the MTP block: `asked`
/// up to the drafter's cap, or its default when 0 asks none. Load and fit size checks by it.
pub(crate) fn drafted(asked: u32, block: Option<u32>) -> u32 {
    let (cap, default) = match block {
        Some(b) => (b - 1, b - 1),
        None => (MTP_GUESSES, MTP_DEFAULT_GUESSES),
    };
    if asked > 0 { asked.min(cap) } else { default }
}

/// The blocks of rows a DFlash drafter's activations hold beside `seats` draft seats: one a seat
/// when the guess pool (LARCH_GUESS_POOL=1) drafts every checking seat in one pass, else one.
pub(crate) fn draft_blocks(seats: usize) -> u32 {
    match crate::sched::guess_pool() {
        true => seats.max(1) as u32,
        false => 1,
    }
}

impl Draft {
    /// Whether it is the target model's own MTP block, not a drafter file beside it.
    pub(crate) fn own_block(&self) -> bool {
        matches!(self.kind, Kind::Mtp { .. })
    }

    /// `seats` caches and the taps beside DFlash drafter `d` ([`crate::fit::drafter_bytes`]).
    pub(crate) fn dflash(
        d: DflashDrafter,
        dev: &Device,
        s: &Stream,
        d_model: u32,
        rows: usize,
        max_context: u32,
        seats: usize,
    ) -> Result<Draft, KError> {
        // One store for every seat's cache, so a pass attends over all its asks' blocks at once.
        let caches = match seats {
            0 => Vec::new(),
            n => d.caches(dev, s, max_context, n as u32)?,
        };
        let k = d.target_layers().len();
        let taps = Buffer::alloc(dev, 4 * (k * rows * d_model as usize) as u64)?;
        let iota = Buffer::alloc(dev, 4 * rows as u64)?;
        s.upload(&iota, 0, &(0..rows as i32).collect::<Vec<_>>())?;
        Ok(Draft {
            kind: Kind::Dflash {
                d,
                caches,
                taps,
                iota,
                d_model: i64::from(d_model),
            },
            seats: vec![Seat::Free; seats],
            held: vec![Vec::new(); seats],
            saved: HashMap::new(),
            swap_bytes: draft_swap_bytes(),
            device_swap: draft_swap_device(dev)?,
            rings: Vec::new(),
            evictions: 0,
            rejoin: false,
        })
    }

    /// `seats` caches beside the target's MTP drafter `d` ([`crate::fit::mtp_bytes`]).
    pub(crate) fn mtp(
        d: MtpDrafter,
        t: &Transformer,
        s: &Stream,
        seats: usize,
    ) -> Result<Draft, KError> {
        let caches = (0..seats)
            .map(|_| d.cache(t, s))
            .collect::<Result<_, _>>()?;
        Ok(Draft {
            kind: Kind::Mtp { d, caches },
            seats: vec![Seat::Free; seats],
            held: vec![Vec::new(); seats],
            saved: HashMap::new(),
            swap_bytes: 0,
            device_swap: false,
            rings: Vec::new(),
            evictions: 0,
            rejoin: false,
        })
    }

    /// The most guesses a check tries for an `asked` cap (0: the drafter's own): DFlash's block
    /// less the anchor, the MTP block's chain length.
    pub(crate) fn guesses(&self, asked: u32) -> u32 {
        drafted(asked, self.block())
    }

    /// [`Draft::guesses`] where checks may be draft trees: a tree is as deep as the block but may
    /// be wider, so a tree drafter's cap is `asked` (0: [`MAX_GUESSES`]).
    pub(crate) fn tree_guesses(&self, asked: u32) -> u32 {
        match &self.kind {
            Kind::Dflash { d, .. } if d.grows_trees() => match asked {
                0 => MAX_GUESSES,
                n => n.min(MAX_GUESSES),
            },
            _ => self.guesses(asked),
        }
    }

    /// A DFlash drafter's block rows; None for the MTP block.
    pub(crate) fn block(&self) -> Option<u32> {
        match &self.kind {
            Kind::Dflash { d, .. } => Some(d.block()),
            Kind::Mtp { .. } => None,
        }
    }

    /// The taps of a step of `rows` batch rows: every row at DFlash's target layers, or every
    /// row's final hidden state for the MTP block.
    pub(crate) fn taps(&self, rows: usize) -> Result<Taps<'_>, KError> {
        let (d, taps, iota, d_model) = match &self.kind {
            Kind::Mtp { d, .. } => return d.taps(rows),
            Kind::Dflash {
                d,
                taps,
                iota,
                d_model,
                ..
            } => (d, taps, iota, *d_model),
        };
        let k = d.target_layers().len() as i64;
        let n = rows as i64;
        Ok(Taps {
            layers: d.target_layers(),
            final_state: false,
            rows: Tensor::new(iota, 0, DType::I32, &[n])?,
            out: Tensor::new(taps, 0, DType::F32, &[k * n, d_model])?,
        })
    }

    /// The position seat `i`'s cache ends at: as many as it holds, where its context began at 0.
    fn len(&self, i: usize) -> u32 {
        match &self.kind {
            Kind::Dflash { caches, .. } => caches[i].len(),
            Kind::Mtp { caches, .. } => caches[i].len(),
        }
    }

    /// The position seat `i`'s context began at ([`Self::begin`]).
    fn began(&self, i: usize) -> u32 {
        match &self.kind {
            Kind::Dflash { caches, .. } => caches[i].began(),
            Kind::Mtp { caches, .. } => caches[i].began(),
        }
    }

    fn seat(&self, id: u64) -> Option<usize> {
        (self.seats.iter()).position(|s| matches!(*s, Seat::Live { id: i, .. } if i == id))
    }

    /// Request `f.id`'s seat, its cache cut back to `f.start`, the first position its step feeds; a
    /// new seat at position 0, its session's parked one, a free or parked seat holding the
    /// request's first `start` tokens (`f.seq`, its tokens), or its session's saved context put back
    /// into a free or parked seat ([`Self::swap_in`]), else none, or one that begins there
    /// ([`Self::rejoin`]). A seat parked by another session that it takes keeps that session's
    /// context first ([`Self::evict`]).
    fn sync(&mut self, s: &Stream, f: &Fed<'_>) -> Result<Option<usize>, KError> {
        let (id, session, start, seq) = (f.id, f.session, f.start as u32, f.seq);
        let at = match self.seat(id) {
            Some(i) => i,
            None => {
                let parked = (session != 0)
                    .then(|| {
                        (self.seats.iter()).position(
                            |s| matches!(*s, Seat::Parked { session: p, .. } if p == session),
                        )
                    })
                    .flatten();
                // A parked turn's positions are this session's prompt as far as the KV it reuses.
                // ponytail: not checked token by token; a session whose history was edited just
                // guesses worse (a guess never changes output).
                // A session-less chat's next turn reuses its prompt's KV from the prefix cache, so
                // it starts past 0 with no session: the seat whose tokens it continues takes it.
                let prefix = &seq[..(start as usize).min(seq.len())];
                let same = || {
                    (start > 0)
                        .then(|| {
                            (0..self.seats.len()).find(|&i| {
                                !matches!(self.seats[i], Seat::Live { .. })
                                    && self.began(i) < start
                                    && self.held[i].starts_with(prefix)
                            })
                        })
                        .flatten()
                };
                let taken = parked
                    .or_else(same)
                    .or_else(|| (start == 0).then(|| self.free()).flatten());
                let i = match taken {
                    Some(i) => {
                        if !matches!(self.seats[i], Seat::Parked { session: p, .. } if p == session)
                        {
                            self.evict(s, i)?;
                        }
                        // A saved context of the session is older than the seat it takes.
                        let ring = self.saved.remove(&session).and_then(|v| v.ctx.into_ring());
                        if let Some(ring) = ring {
                            Self::recycle(&mut self.rings, &self.saved, self.swap_bytes, ring);
                        }
                        i
                    }
                    None => match self.swap_in(s, session, prefix, f.background)? {
                        Some(i) => i,
                        None => match self.seat_to_begin(f.background) {
                            Some(i) => {
                                self.evict(s, i)?;
                                self.begin(i, start, seq);
                                i
                            }
                            None => return Ok(None),
                        },
                    },
                };
                self.seats[i] = Seat::Live {
                    id,
                    session,
                    background: f.background,
                };
                i
            }
        };
        // A cut a ring cannot keep empties it, so the check follows the cut.
        match &mut self.kind {
            Kind::Dflash { caches, .. } => caches[at].truncate(start),
            Kind::Mtp { caches, .. } => caches[at].truncate(start),
        }
        let len = self.len(at);
        self.held[at].truncate(len as usize);
        if len < start && !self.begin(at, start, seq) {
            self.seats[at] = Seat::Free;
            return Ok(None);
        }
        Ok(Some(at))
    }

    /// Begins seat `i`'s context at position `start` of the sequence `seq`, where [`Self::rejoin`]
    /// asks it; else false. The drafter then attends to what follows only, but the target's hidden
    /// states it reads have the whole sequence behind them.
    fn begin(&mut self, i: usize, start: u32, seq: &[u32]) -> bool {
        if !self.rejoin {
            return false;
        }
        match &mut self.kind {
            Kind::Dflash { caches, .. } => caches[i].begin(start),
            Kind::Mtp { caches, .. } => caches[i].begin(start),
        }
        self.held[i] = seq[..(start as usize).min(seq.len())].to_vec();
        true
    }

    /// The seat a chat without a context may begin one in ([`Self::rejoin`]): a free one, the one
    /// parked longest or, for a chat a person waits on, a background request's.
    fn seat_to_begin(&self, background: bool) -> Option<usize> {
        let yields = |s: &Seat| {
            matches!(
                *s,
                Seat::Live {
                    background: true,
                    ..
                }
            )
        };
        let theirs = || self.seats.iter().position(yields).filter(|_| !background);
        self.free().or_else(theirs).filter(|_| self.rejoin)
    }

    /// A free seat, else the one parked longest.
    fn free(&self) -> Option<usize> {
        let oldest = (self.seats.iter().enumerate())
            .filter_map(|(i, s)| match *s {
                Seat::Parked { at, .. } => Some((at, i)),
                _ => None,
            })
            .min();
        (self.seats.iter().position(|s| *s == Seat::Free)).or(oldest.map(|o| o.1))
    }

    /// Keeps the context of the session parked in seat `i`, which another chat is taking, in
    /// [`Self::saved`]: its next turn puts it back ([`Self::swap_in`]). Past [`Self::swap_bytes`]
    /// the contexts no turn took back within [`STALE_EVICTIONS`] go first (their sessions ended),
    /// and then this one is not kept: dropping the oldest instead would drop, of chats taking turns
    /// in a cycle longer than the budget holds, each context just before its turn. Nothing for a
    /// free or live seat or a drafter without a ring.
    fn evict(&mut self, s: &Stream, i: usize) -> Result<(), KError> {
        let (Seat::Parked { session, .. }, Kind::Dflash { caches, .. }) =
            (self.seats[i], &self.kind)
        else {
            return Ok(());
        };
        let bytes = caches[i].context_bytes();
        if bytes == 0 {
            return Ok(());
        }
        // Counted whether or not it is kept, so that the contexts of a full budget still age.
        self.evictions += 1;
        let used = |saved: &HashMap<u64, Saved>| saved.values().map(|v| v.ctx.bytes()).sum::<u64>();
        if used(&self.saved) + bytes > self.swap_bytes {
            let now = self.evictions;
            let stale: Vec<u64> = (self.saved.iter())
                .filter(|(_, v)| v.at + STALE_EVICTIONS < now)
                .map(|(k, _)| *k)
                .collect();
            for k in stale {
                if let Some(ring) = self.saved.remove(&k).and_then(|v| v.ctx.into_ring()) {
                    Self::recycle(&mut self.rings, &self.saved, self.swap_bytes, ring);
                }
            }
        }
        if used(&self.saved) + bytes > self.swap_bytes {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let ctx = match self.device_swap {
            true => {
                let ring = match self.rings.pop() {
                    Some(r) => r,
                    None => match crate::engine::allocate(s.device(), bytes) {
                        Ok(r) => r,
                        // Keeping it is optional and the fit does not count it: without the
                        // memory for its ring the context is not kept, as past the budget.
                        Err(KError::Oom) => return Ok(()),
                        Err(e) => return Err(e),
                    },
                };
                match caches[i].save_into(s, ring)? {
                    Ok(ctx) => Some(ctx),
                    Err(ring) => {
                        self.rings.push(ring);
                        None
                    }
                }
            }
            false => caches[i].save(s)?,
        };
        let Some(ctx) = ctx else {
            return Ok(());
        };
        let held = self.held[i].clone();
        let at = self.evictions;
        self.saved.insert(session, Saved { ctx, held, at });
        if crate::engine::verify_time_on() {
            eprintln!("larch_draft_swap,out,{},{bytes}", t0.elapsed().as_micros());
        }
        Ok(())
    }

    /// Session `session`'s saved context ([`Self::evict`]) put back into a free seat, the one parked
    /// longest (whose session's context [`Self::evict`] keeps) or one [`Self::seat_to_begin`], where it holds the turn's
    /// first tokens `prefix`; its K and V rebuild at the seat's next observe
    /// ([`DraftCache::restore`]). None without one, or with every seat live (it stays saved).
    fn swap_in(
        &mut self,
        s: &Stream,
        session: u64,
        prefix: &[u32],
        background: bool,
    ) -> Result<Option<usize>, KError> {
        if session == 0 {
            return Ok(None);
        }
        let Some(saved) = self.saved.remove(&session) else {
            return Ok(None);
        };
        // A history edited before where the turn starts: its context no longer leads to it.
        if !saved.held.starts_with(prefix) {
            if let Some(ring) = saved.ctx.into_ring() {
                Self::recycle(&mut self.rings, &self.saved, self.swap_bytes, ring);
            }
            return Ok(None);
        }
        let seat = self.free().or_else(|| self.seat_to_begin(background));
        let Some(i) = seat else {
            self.saved.insert(session, saved);
            return Ok(None);
        };
        let t0 = std::time::Instant::now();
        self.evict(s, i)?;
        let Kind::Dflash { caches, .. } = &mut self.kind else {
            return Ok(None);
        };
        let bytes = saved.ctx.bytes();
        if let Some(ring) = caches[i].restore(s, saved.ctx)? {
            Self::recycle(&mut self.rings, &self.saved, self.swap_bytes, ring);
        }
        self.held[i] = saved.held;
        if crate::engine::verify_time_on() {
            eprintln!("larch_draft_swap,in,{},{bytes}", t0.elapsed().as_micros());
        }
        Ok(Some(i))
    }

    /// A device ring no saved context holds (a dropped context's, or one a restore put out of its
    /// seat): kept for the next [`Self::evict`] while it, `rings` and `saved` fit `swap_bytes`,
    /// else freed.
    fn recycle(
        rings: &mut Vec<Buffer>,
        saved: &HashMap<u64, Saved>,
        swap_bytes: u64,
        ring: Buffer,
    ) {
        let held = (saved.values().map(|v| v.ctx.bytes()))
            .chain(rings.iter().map(Buffer::bytes))
            .sum::<u64>();
        if held + ring.bytes() <= swap_bytes {
            rings.push(ring);
        }
    }

    /// Feeds each request of `fed` its committed rows of the step whose taps [`Self::taps`]
    /// described for `n` rows (see [`Fed`]). A DFlash drafter takes every seat's rows in one pass
    /// ([`DflashDrafter::observe_caches`]), so its projections read their weights once for all the
    /// step's requests, not once a request.
    pub(crate) fn observe(
        &mut self,
        s: &Stream,
        model: &dyn Model,
        n: usize,
        fed: &[Fed<'_>],
    ) -> Result<(), KError> {
        // Each request's seat, its rows and their tokens, in order; a seat a second time (one
        // request's rows twice in a step) runs the seats before it first.
        let mut seated: Vec<(usize, &[u32], Vec<u32>)> = Vec::with_capacity(fed.len());
        // The chats a person waits on first: one may take a background request's seat, which must
        // not hold that one's rows of this step then.
        let mut fed: Vec<&Fed<'_>> = fed.iter().collect();
        if self.rejoin {
            fed.sort_by_key(|f| f.background);
        }
        for f in fed {
            if f.untapped {
                if let Some(i) = self.seat(f.id) {
                    self.seats[i] = Seat::Free;
                    self.held[i].clear();
                }
                continue;
            }
            if seated.iter().any(|&(i, ..)| Some(i) == self.seat(f.id)) {
                self.feed(s, model, n, &seated)?;
                seated.clear();
            }
            let Some(i) = self.sync(s, f)? else {
                continue;
            };
            let first = f.rows.first().copied().unwrap_or(0);
            let tokens: Vec<u32> = (f.rows.iter())
                .map(|&r| f.seq[f.start + (r - first) as usize])
                .collect();
            self.held[i].extend_from_slice(&tokens);
            seated.push((i, &f.rows, tokens));
        }
        self.feed(s, model, n, &seated)
    }

    /// Runs [`Self::observe`]'s seats: each `(seat, rows, tokens)` into its seat's cache.
    fn feed(
        &mut self,
        s: &Stream,
        model: &dyn Model,
        n: usize,
        seated: &[(usize, &[u32], Vec<u32>)],
    ) -> Result<(), KError> {
        if seated.is_empty() {
            return Ok(());
        }
        match &mut self.kind {
            Kind::Dflash {
                d,
                caches,
                taps,
                d_model,
                ..
            } => {
                let k = d.target_layers().len() as i64;
                let taps = Tensor::new(taps, 0, DType::F32, &[k * n as i64, *d_model])?;
                let parts: Vec<(usize, &[u32])> = seated.iter().map(|(i, r, _)| (*i, *r)).collect();
                d.observe_caches(s, caches, &taps, &parts)
            }
            Kind::Mtp { d, caches } => {
                let t = model.transformer().ok_or(KError::InvalidArg)?;
                for (i, rows, tokens) in seated {
                    // The MTP block checks chains: its rows are consecutive.
                    let first = rows.first().copied().unwrap_or(0);
                    let range = first..first + rows.len() as u32;
                    if !range.clone().eq(rows.iter().copied()) {
                        return Err(KError::InvalidArg);
                    }
                    // The block embeds ids, and an image's rows have none: they go as token 0, as
                    // the step packs them. That only makes the guesses near an image worse.
                    let ids: Vec<u32> = (tokens.iter())
                        .map(|&t| if t & IMAGE_TOKEN != 0 { 0 } else { t })
                        .collect();
                    d.observe(t, s, &mut caches[*i], n, range, &ids)?;
                }
                Ok(())
            }
        }
    }

    /// Releases the seats of requests that ended (`gone`): a session's parks, at engine time `now`,
    /// replacing an older park of it.
    pub(crate) fn finished(&mut self, gone: impl Fn(u64) -> bool, now: u64) {
        for i in 0..self.seats.len() {
            let Seat::Live { id, session, .. } = self.seats[i] else {
                continue;
            };
            if !gone(id) {
                continue;
            }
            // Its park is newer than a context of it saved before this turn took a seat.
            self.saved.remove(&session);
            for s in &mut self.seats {
                if matches!(*s, Seat::Parked { session: p, .. } if p == session && p != 0) {
                    *s = Seat::Free;
                }
            }
            self.seats[i] = match session {
                0 => Seat::Free,
                session => Seat::Parked { session, at: now },
            };
        }
    }

    /// The seats it holds a cache for (tests).
    #[cfg(test)]
    pub(crate) fn seats(&self) -> usize {
        self.seats.len()
    }

    /// Keeps one seat (tests).
    #[cfg(test)]
    pub(crate) fn one_seat(&mut self) {
        self.seats.truncate(1);
    }

    /// Each seated request and the positions its cache holds (tests).
    #[cfg(test)]
    pub(crate) fn live(&self) -> Vec<(u64, u32)> {
        (self.seats.iter().enumerate())
            .filter_map(|(i, s)| match *s {
                Seat::Live { id, .. } => Some((id, self.len(i))),
                _ => None,
            })
            .collect()
    }

    /// Each seated request, its positions, and the logits of two guesses after token 1 (tests).
    #[cfg(test)]
    pub(crate) fn guess_logits(&self, s: &Stream, model: &dyn Model) -> Vec<(u64, u32, Vec<f32>)> {
        let guess = |(id, len): (u64, u32)| {
            let i = self.seat(id).expect("a seated request");
            let logits = match &self.kind {
                Kind::Dflash { d, caches, .. } => {
                    let (embed, head) = model.embed_and_head().expect("a model that embeds");
                    d.propose(s, &caches[i], &embed, &head, 1, &[], 2).unwrap();
                    d.last_logits(s, 2).unwrap()
                }
                Kind::Mtp { d, caches } => {
                    let t = model.transformer().expect("the model with the block");
                    d.propose(t, s, &caches[i], 1, &[], 2).unwrap();
                    d.last_logits(s).unwrap()
                }
            };
            (id, len, logits)
        };
        self.live().into_iter().map(guess).collect()
    }

    /// The sessions whose contexts are saved (tests).
    #[cfg(test)]
    pub(crate) fn kept(&self) -> Vec<u64> {
        self.saved.keys().copied().collect()
    }

    /// The sessions whose contexts are saved off their seats, with their bytes (tests).
    #[cfg(test)]
    pub(crate) fn swapped(&self) -> Vec<(u64, u64)> {
        (self.saved.iter())
            .map(|(k, v)| (*k, v.ctx.bytes()))
            .collect()
    }

    /// The sessions parked (tests).
    #[cfg(test)]
    pub(crate) fn parked(&self) -> Vec<u64> {
        (self.seats.iter())
            .filter_map(|s| match *s {
                Seat::Parked { session, .. } => Some(session),
                _ => None,
            })
            .collect()
    }
}

/// One step's [`Drafter`]: the load's drafter for a request whose cache ends right before its last
/// token, else nothing, and the scheduler's own drafter proposes. The load's drafter reads the
/// whole context, quoted text included (one that began past position 0 only what follows:
/// [`Draft::begin`]), so it is not combined with that drafter on one sequence: picking between two
/// proposals needs a confidence neither gives, and a second check costs a step (Stage 5's adaptive
/// length).
pub(crate) struct DraftStep<'a> {
    pub(crate) draft: &'a Draft,
    pub(crate) s: &'a Stream,
    pub(crate) model: &'a dyn Model,
    /// The first device error, which fails the step after scheduling.
    pub(crate) err: Option<KError>,
    /// [`Drafter::draft_ahead`]'s drafts: each request's guesses asked, its guesses and their
    /// chances.
    pub(crate) ahead: HashMap<u64, (u32, Vec<u32>, Vec<f32>)>,
}

impl DraftStep<'_> {
    /// Request `id`'s seat when its cache ends right before the last of `tokens`, which it drafts
    /// from.
    fn drafting(&self, id: u64, tokens: &[u32]) -> Option<usize> {
        let dr = self.draft;
        let seated = dr
            .seat(id)
            .filter(|&i| dr.len(i) as usize + 1 == tokens.len());
        seated.filter(|_| self.err.is_none())
    }

    /// [`Drafter::propose`], with a DFlash drafter's chance of each guess in `conf`.
    fn guesses(
        &mut self,
        id: u64,
        tokens: &[u32],
        max: usize,
        out: &mut Vec<u32>,
        conf: &mut Vec<f32>,
    ) {
        let dr = self.draft;
        let ahead = self.ahead.remove(&id);
        let Some(i) = self.drafting(id, tokens) else {
            return;
        };
        let anchor = *tokens.last().expect("a decoding sequence has tokens");
        let got = match &dr.kind {
            Kind::Dflash { d, caches, .. } => {
                let n = max.min(d.block() as usize - 1) as u32;
                // Drafted ahead with the same count: a DFlash block's guesses depend on its rows.
                if let Some((_, g, p)) = ahead.filter(|a| a.0 == n) {
                    out.extend(g);
                    conf.extend(p);
                    return;
                }
                let Some((embed, head)) = self.model.embed_and_head() else {
                    return;
                };
                let before = &tokens[..tokens.len() - 1];
                d.propose(self.s, &caches[i], &embed, &head, anchor, before, n)
            }
            Kind::Mtp { d, caches } => {
                let Some(t) = self.model.transformer() else {
                    return;
                };
                let n = max.min(MTP_GUESSES as usize) as u32;
                let before = &tokens[..tokens.len() - 1];
                d.propose(t, self.s, &caches[i], anchor, before, n)
            }
        };
        match got {
            Ok((g, p)) => {
                out.extend(g);
                conf.extend(p);
            }
            Err(e) => self.err = Some(e),
        }
    }
}

impl Drafter for DraftStep<'_> {
    fn propose_tree(
        &mut self,
        id: u64,
        _: Namespace,
        tokens: &[u32],
        guesses: usize,
        out: &mut Vec<u32>,
        parents: &mut Vec<i32>,
        model: &Acceptance,
        odds: &mut Vec<RowOdds>,
    ) -> bool {
        let Some(i) = self.drafting(id, tokens) else {
            return false;
        };
        let Kind::Dflash { d, caches, .. } = &self.draft.kind else {
            return false;
        };
        let Some((embed, head)) = self.model.embed_and_head() else {
            return false;
        };
        let (before, anchor) = tokens.split_at(tokens.len() - 1);
        match d.propose_tree(
            self.s,
            &caches[i],
            &embed,
            &head,
            anchor[0],
            before,
            guesses + 1,
            model,
        ) {
            Ok((g, p, c)) => {
                out.extend(g);
                parents.extend(p);
                odds.extend(c);
                true
            }
            Err(KError::Unsupported) => false,
            Err(e) => {
                self.err = Some(e);
                false
            }
        }
    }

    fn propose(&mut self, id: u64, _: Namespace, tokens: &[u32], max: usize, out: &mut Vec<u32>) {
        self.guesses(id, tokens, max, out, &mut Vec::new());
    }

    fn pass_per_guess(&self) -> bool {
        matches!(self.draft.kind, Kind::Mtp { .. })
    }

    fn began_late(&self, id: u64) -> bool {
        (self.draft.seat(id)).is_some_and(|i| self.draft.began(i) > 0)
    }

    fn propose_scored(
        &mut self,
        id: u64,
        _: Namespace,
        tokens: &[u32],
        max: usize,
        out: &mut Vec<u32>,
        conf: &mut Vec<f32>,
    ) -> bool {
        self.guesses(id, tokens, max, out, conf);
        true
    }

    /// A DFlash drafter's asks of seated requests in one [`DflashDrafter::propose_many`] (as few
    /// passes as its load's rows allow): each block reads the layers' weights and the head once.
    fn draft_ahead(&mut self, asks: &[(u64, &[u32], usize)]) {
        let Kind::Dflash { d, caches, .. } = &self.draft.kind else {
            return;
        };
        let Some((embed, head)) = self.model.embed_and_head() else {
            return;
        };
        let mut ids = Vec::with_capacity(asks.len());
        let mut many = Vec::with_capacity(asks.len());
        for &(id, tokens, max) in asks {
            let Some(i) = self.drafting(id, tokens) else {
                continue;
            };
            let (before, anchor) = (&tokens[..tokens.len() - 1], tokens[tokens.len() - 1]);
            let n = max.min(d.block() as usize - 1) as u32;
            if n == 0 {
                continue;
            }
            ids.push((id, n));
            many.push(Ask {
                cache: &caches[i],
                anchor,
                before,
                n,
            });
        }
        if many.is_empty() {
            return;
        }
        match d.propose_many(self.s, &embed, &head, &many) {
            Ok(got) => {
                let each = ids.into_iter().zip(got);
                self.ahead = each.map(|((id, n), (g, p))| (id, (n, g, p))).collect();
            }
            Err(e) => self.err = Some(e),
        }
    }
}

/// Guesses a sequence's hit rate is judged over.
const WINDOW: u32 = 32;
/// Decode steps a sequence first stops guessing for after a low hit rate; each further low window
/// doubles it up to [`MAX_BACKOFF`], and a good one resets it.
const BACKOFF: u32 = 16;
const MAX_BACKOFF: u32 = 1024;
/// What a sequence's acceptance evidence keeps a round: about its last 10 rounds count. A step
/// without a check leaves it alone; a sequence the pick leaves plain retries by probing.
const ACCEPT_DECAY: f64 = 0.9;
/// The highest acceptance one-guess probes can show from the default prior, every one kept: a
/// probe runs only where this would flip the pick (11/12 at this decay).
pub(crate) const PROBE_TOP: f64 = {
    let kept = 1.0 / (1.0 - ACCEPT_DECAY);
    (kept + 1.0) / (kept + 2.0)
};

/// One sequence's guess record: below 1 kept in 4 judged over a window it stops guessing for a
/// while, so a sequence whose guesses miss runs plain decode steps, as it did before guessing. Its
/// [`Hits::acceptance`] sizes each check by the measured cost ([`Costs::pick`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hits {
    tried: u32,
    kept: u32,
    /// Decode steps left without guessing.
    skip: u32,
    backoff: u32,
    /// Decayed kept guesses, and rounds that stopped at a wrong guess.
    accepted: f64,
    missed: f64,
    /// Decayed draft confidence of the guesses scored rounds judged, those guesses, and the
    /// scored rounds.
    conf: f64,
    judged: f64,
    scored: u32,
    /// The acceptance before any round ([`Hits::acceptance`]).
    prior: f64,
}

impl Default for Hits {
    fn default() -> Hits {
        Hits {
            tried: 0,
            kept: 0,
            skip: 0,
            backoff: BACKOFF,
            accepted: 0.0,
            missed: 0.0,
            conf: 0.0,
            judged: 0.0,
            scored: 0,
            prior: 0.5,
        }
    }
}

impl Hits {
    /// A record whose acceptance starts at `prior`, the load's so far (the scheduler's record of
    /// every sequence's rounds): a fixed 1/2 sits below where a check pays once plain steps are
    /// cheap (the fast Metal checks, 27 Nov), so each new chat decoded plainly until a one-guess
    /// probe, up to [`EXPLORE`] steps in (22 of 38 steps of a copy-back answer whose checks keep
    /// 6 of 7 guesses).
    pub(crate) fn from_prior(prior: f64) -> Hits {
        Hits {
            prior,
            ..Hits::default()
        }
    }

    /// Whether this decode step may guess; counts a skipped step.
    pub(crate) fn may_guess(&mut self) -> bool {
        if self.skip > 0 {
            self.skip -= 1;
            return false;
        }
        true
    }

    /// Records a check round of `tried` guesses that kept `kept`.
    pub(crate) fn round(&mut self, tried: u32, kept: u32) {
        self.accepted = self.accepted * ACCEPT_DECAY + f64::from(kept);
        self.missed = self.missed * ACCEPT_DECAY + f64::from(u8::from(kept < tried));
        // Guesses past the first miss were never judged.
        self.refused(kept + u32::from(kept < tried), kept);
    }

    /// Records `tried` guesses of a round that kept `kept` toward the hit rate only: a check the
    /// model refused for room says nothing about the guesses.
    pub(crate) fn refused(&mut self, tried: u32, kept: u32) {
        self.tried += tried;
        self.kept += kept;
        if self.tried < WINDOW {
            return;
        }
        // ponytail: fixed 1 in 4 still overrides a pick below it at small batches (one chat at
        // a = 0.2 picks k=1 at #281's row cost), worth under 1/3 token a step; gate it on the pick
        // if a bench shows that band.
        if self.kept * 4 < self.tried {
            self.skip = self.backoff;
            self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
        } else {
            self.backoff = BACKOFF;
        }
        (self.tried, self.kept) = (0, 0);
    }

    /// The chance its next guess is kept: each round keeps guesses until its first miss, so
    /// kept / (kept + misses), from a prior worth two guesses at [`Hits::from_prior`]'s rate (one
    /// of each by default, 1/2).
    pub(crate) fn acceptance(&self) -> f64 {
        (self.accepted + 2.0 * self.prior) / (self.accepted + self.missed + 2.0)
    }

    /// Records the draft's chance of each guess a round judged (up to its first miss, as
    /// [`Hits::round`] counts them); none is no round.
    pub(crate) fn scored(&mut self, conf: &[f32]) {
        if conf.is_empty() {
            return;
        }
        let sum: f64 = conf.iter().map(|&p| f64::from(p).clamp(0.0, 1.0)).sum();
        self.conf = self.conf * ACCEPT_DECAY + sum;
        self.judged = self.judged * ACCEPT_DECAY + conf.len() as f64;
        self.scored = self.scored.saturating_add(1);
    }

    /// What scales the draft's confidence to the chance a guess is kept: the acceptance over the
    /// mean confidence of the guesses judged, within [0.5, 1.5], once [`MIN_SAMPLES`] scored rounds
    /// show it; 1 before.
    // ponytail: the acceptance counts the suffix drafts' rounds too (LARCH_DRAFT_HYBRID); keep a
    // scored rounds' own if hybrid with confidences shows in a bench.
    pub(crate) fn calibration(&self) -> f64 {
        if self.scored < MIN_SAMPLES {
            return 1.0;
        }
        (self.acceptance() * self.judged / self.conf).clamp(0.5, 1.5)
    }
}

/// Buckets of a step's decode rows and of its guessed rows: 0, 1, 2, 3-4, 5-8, 9-16, 17 and up.
/// Cost buckets by rows: 0, 1, 2, 3-4, 5-8, 9-16, 17-32 and 33 or more, so a step of several
/// chats' checks (up to 16 rows a chat under fast checks) is priced apart from one of 17 rows.
const BUCKETS: usize = 8;
/// Samples a bucket needs before its cost counts, and scored rounds before a calibration does.
const MIN_SAMPLES: u32 = 4;
/// The weight of a new sample once a bucket has 1 / COST_WEIGHT of them: about its last 8 count.
const COST_WEIGHT: f64 = 0.125;
/// Every this many steps that may check explores ([`Costs::pick`]).
pub(crate) const EXPLORE: u64 = 16;
/// Beside another decoding sequence, the most a step's checks may stretch it, in plain steps of
/// the same sequences ([`Costs::buy`]): every row waits for the step.
// ponytail: a fixed 2x (the council's cap, 7 Dec); fit it if a bench shows the token gaps of
// chats that check nothing beside ones that check much.
const STEP_CAP: f64 = 2.0;

/// A guessed row [`Costs::buy`] may take: guess `depth` (from 1) of sequence `seq`, kept with
/// chance `p` given every guess before it was, times theirs (its path chance), so `p` never
/// grows with depth.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Row {
    pub(crate) seq: usize,
    pub(crate) depth: usize,
    pub(crate) p: f64,
}

/// What a step's guessed rows may take ([`Costs::buy`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget {
    /// Guessed rows.
    pub(crate) rows: usize,
    /// Sequences that check.
    pub(crate) seqs: usize,
    /// What the draft model's passes add to a check's price: before the drafts, with one loaded;
    /// after them their time is spent.
    pub(crate) drafts: Drafts,
}

/// The draft model's passes a check pays for ([`Budget::drafts`], [`Costs::draft_ns`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Drafts {
    /// None: no draft model, or its passes already ran.
    Spent,
    /// A pass for each sequence that checks, whatever its guesses (a DFlash block).
    Sequence,
    /// A pass for each guess ([`Drafter::pass_per_guess`], the MTP block's chain): on 13 Dec (24 GB M5,
    /// m18, 1 chat) the automatic MTP plan priced its sequence's pass at the mean of its recent
    /// chains of up to 7 guesses, so a one-guess check looked dearer than plain decoding and 552
    /// of 1,332 decode steps checked none (37.43 tok/s, where hand-set checks of at most 2 guesses
    /// ran 41.0 and 41.4).
    Guess,
}

fn bucket(n: usize) -> usize {
    match n {
        0 => 0,
        n => (1 + guard::bucket(n as u32)).min(BUCKETS - 1),
    }
}

/// The tokens a check of `k` guesses emits on average when each is kept with chance `a`, the
/// first miss ending it: 1 + a + ... + a^k.
pub(crate) fn expected(a: f64, k: usize) -> f64 {
    (0..=k as i32).map(|i| a.powi(i)).sum()
}

/// A draft tree's guesses (`parents` in preorder as [`Drafter::propose_tree`] gives them) in the
/// order a smaller check keeps them, as (row, chance): likeliest first, each chance capped by its
/// parent's, the earlier row first among equal ones, so each row comes after its parent. A check
/// of the first k emits 1 + their chances' sum tokens on average (Splash's VerifyBudget).
pub(crate) fn tree_order(parents: &[i32], odds: &[RowOdds]) -> Vec<(usize, f32)> {
    let mut capped: Vec<f32> = Vec::with_capacity(odds.len());
    for (&p, c) in parents.iter().zip(odds.iter().map(|o| o.chance)) {
        let up = match usize::try_from(p) {
            Ok(0) => 1.0,
            Ok(p) => capped.get(p - 1).copied().unwrap_or(0.0),
            Err(_) => 0.0,
        };
        // f32::max takes 0 over a NaN.
        capped.push(c.max(0.0).min(up));
    }
    let mut order: Vec<(usize, f32)> = capped.into_iter().enumerate().collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    order
}

/// Cuts a draft tree (`tokens`, `parents` and `odds` in preorder) to the rows of `keep`
/// ([`tree_order`]'s first k), still in preorder, each parent renumbered; a row whose parent is not
/// kept goes too. Returns how many it kept.
pub(crate) fn cut_tree(
    tokens: &mut Vec<u32>,
    parents: &mut Vec<i32>,
    odds: &mut Vec<RowOdds>,
    keep: &[(usize, f32)],
) -> usize {
    let mut kept = vec![false; tokens.len()];
    for &(r, _) in keep {
        kept[r] = true;
    }
    // Each old row's new row number, 0 while not kept.
    let mut new = vec![0i32; tokens.len()];
    let mut n = 0;
    for i in 0..tokens.len() {
        let parent = match usize::try_from(parents[i]) {
            Ok(0) => 0,
            Ok(p) if p <= i && new[p - 1] > 0 => new[p - 1],
            _ => continue,
        };
        if !kept[i] {
            continue;
        }
        (tokens[n], parents[n], odds[n]) = (tokens[i], parent, odds[i]);
        n += 1;
        new[i] = n as i32;
    }
    tokens.truncate(n);
    parents.truncate(n);
    odds.truncate(n);
    n
}

/// The labels of a checked tree ([`Drafter::propose_tree`]'s `guesses`, `parents` and `odds`)
/// whose walk kept `path` (row 0 first) and selected `picked` at its rows: each guess whose parent
/// is on the path, kept where the parent's selection is its token (Splash's treeLabels).
pub(crate) fn tree_labels(
    guesses: &[u32],
    parents: &[i32],
    odds: &[RowOdds],
    path: &[u32],
    picked: &[u32],
) -> Vec<Label> {
    let place = |row: i32| path.iter().position(|&r| i64::from(r) == i64::from(row));
    (guesses.iter().zip(parents).zip(odds))
        .filter_map(|((&t, &p), o)| {
            let at = place(p)?;
            Some(Label {
                position: at.min(POSITIONS - 1),
                feature: o.feature,
                accepted: picked.get(at)? == &t,
                cap: o.cap,
            })
        })
        .collect()
}

/// The tokens a check of the first `k` guesses emits on average when guess i is kept with chance
/// c_i = `scale` times its draft confidence (at most 1), given those before it were: 1 + c_0 +
/// c_0 c_1 + ... (EAGLE-2's draft confidence as acceptance).
pub(crate) fn chained(conf: &[f32], scale: f64, k: usize) -> f64 {
    let c = conf[..k]
        .iter()
        .map(|&p| (f64::from(p).clamp(0.0, 1.0) * scale).min(1.0));
    1.0 + c
        .scan(1.0, |run, c| {
            *run *= c;
            Some(*run)
        })
        .sum::<f64>()
}

/// LARCH_COST_SLOPE: a step's guessed rows are priced along the line through each measured
/// bucket's mean rows and mean time ([`Costs::estimate`]), not at their bucket's mean, so a row
/// added inside a bucket costs what the neighbouring buckets say a row costs, and a row past the
/// last measured bucket what its last segment's slope says. On by default on a Mac
/// (LARCH_COST_SLOPE=0 prices flat buckets): at 16 conversations on 8 seats with 7 guesses (24 GB
/// M5, q36, 11 Dec, NX2) it ran 171.01 tok/s against 166.00 (+3.0%, ahead in both halves), its
/// checks 23.2 to 23.7 rows against 21.6 to 22.0 at the same tokens kept a row (0.63 to 0.65), so
/// about 1,220 check steps a run against 1,256. At 1 chat it ran 79.69 against 79.61 with flat
/// buckets, both at 7 guesses, where a cap of 3 guesses ran 74.10. Elsewhere flat buckets stay
/// until a run there weighs it.
pub(crate) fn cost_slope() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARCH_COST_SLOPE").map_or(crate::MAC, |v| v != "0"))
}

/// Measured step time by (decode rows, guessed rows) bucket, an exponential average over the
/// steps that run anyway: plain decode steps fill 0 guessed rows, check steps the rest. The 0
/// column prices a plain step of this load as it runs, which on a guessing hybrid is eager at the
/// pinned splits: it compares k against k=0 of the same load, never against guessing off.
// ponytail: a bucket no step picks keeps its last measurement and buckets ignore context length,
// so a check bucket measured at 20k KV tokens stays high after a short chat refreshes k=0; age
// the buckets if a bench shows speculation off where it pays (long then short chats, a batch or
// clock change).
#[derive(Clone, Debug, Default)]
pub(crate) struct Costs {
    /// (mean ns, samples).
    t: [[(f64, u32); BUCKETS]; BUCKETS],
    /// The mean guessed rows of each bucket's samples, averaged as [`Costs::t`]'s ns: where on
    /// the rows axis its time was measured ([`Costs::slope`]).
    g: [[f64; BUCKETS]; BUCKETS],
    /// Prices guessed rows along the measured buckets' line ([`cost_slope`]).
    pub(crate) slope: bool,
    /// The draft model's passes before a step, by their count (a pass for each sequence it
    /// drafted for, or for each guess of a chained drafter, [`Drafts`]): (mean ns, samples). Only
    /// [`Costs::buy`] prices them; [`Costs::pick`]'s check buckets hold them.
    d: [(f64, u32); BUCKETS],
    /// The host's part of a step that prices checks (LARCH_PRICE_HOST, the engine's
    /// `price_host`): its planning, preparation and reading of results, outside the device's time
    /// and the draft model's passes (mean ns, samples). [`Costs::get`] adds it to every bucket, so
    /// a step's price is its share of the wall, which the host's part takes whatever the step's
    /// rows.
    host: (f64, u32),
    /// Tests' fixed tables ignore the CPU's real step times.
    #[cfg(test)]
    frozen: bool,
}

impl Costs {
    /// No measurement yet, pricing rows along the line where `slope` ([`cost_slope`]).
    pub(crate) fn sloped(slope: bool) -> Costs {
        Costs {
            slope,
            ..Costs::default()
        }
    }

    /// Records a step of `decode` decode rows (checked sequences included) and `guessed` guessed
    /// rows that took `ns`; 0 is no measurement.
    pub(crate) fn record(&mut self, decode: usize, guessed: usize, ns: u64) {
        #[cfg(test)]
        if self.frozen {
            return;
        }
        if ns == 0 {
            return;
        }
        let (b, c) = (bucket(decode), bucket(guessed));
        let (mean, n) = &mut self.t[b][c];
        *n = n.saturating_add(1);
        // The first samples average evenly, so the first one does not linger.
        let w = (1.0 / f64::from(*n)).max(COST_WEIGHT);
        *mean += (ns as f64 - *mean) * w;
        self.g[b][c] += (guessed as f64 - self.g[b][c]) * w;
    }

    /// Records the draft model's `passes` before a step ([`Costs::d`]), which took `ns`; 0
    /// passes or ns is no measurement.
    pub(crate) fn record_draft(&mut self, passes: usize, ns: u64) {
        #[cfg(test)]
        if self.frozen {
            return;
        }
        if passes == 0 || ns == 0 {
            return;
        }
        let (mean, n) = &mut self.d[bucket(passes)];
        *n = n.saturating_add(1);
        *mean += (ns as f64 - *mean) * (1.0 / f64::from(*n)).max(COST_WEIGHT);
    }

    /// Records the host's part of a step that prices checks, `ns` ([`Costs::host`]).
    pub(crate) fn record_host(&mut self, ns: u64) {
        #[cfg(test)]
        if self.frozen {
            return;
        }
        let (mean, n) = &mut self.host;
        *n = n.saturating_add(1);
        *mean += (ns as f64 - *mean) * (1.0 / f64::from(*n)).max(COST_WEIGHT);
    }

    /// The host's part of a step ([`Costs::host`]) once measured, else 0.
    fn host_ns(&self) -> f64 {
        match self.host.1 >= MIN_SAMPLES {
            true => self.host.0,
            false => 0.0,
        }
    }

    /// The draft model's `passes` ([`Costs::d`]): their bucket's measured ns, else the largest
    /// measured smaller bucket's scaled to `passes` (as without a batched draft), else 0:
    /// unmeasured, so the drafts run and measure it.
    pub(crate) fn draft_ns(&self, passes: usize) -> f64 {
        if passes == 0 {
            return 0.0;
        }
        let b = bucket(passes);
        if self.d[b].1 >= MIN_SAMPLES {
            return self.d[b].0;
        }
        let top = |b: usize| f64::from(1u32 << (b - 1));
        (1..b)
            .rev()
            .find(|&x| self.d[x].1 >= MIN_SAMPLES)
            .map_or(0.0, |x| self.d[x].0 * passes as f64 / top(x))
    }

    /// The guessed rows each of `seqs` sequences checks in a step of `decode` decoding sequences
    /// beside `guessed` rows already planned, whose guesses emit `gain` tokens beyond one a
    /// sequence: one pool for every sequence's `rows`, taken best path chance first (a sequence's
    /// guesses in order, the shallower on a tie), the prefix whose step emits the most expected
    /// tokens per measured ns, the shorter on a tie. Each sequence that checks pays the draft
    /// model's pass, or each guess its own pass, as `budget.drafts` says ([`Costs::draft_ns`]), so
    /// no check is planned whose rows are worth less than its drafts. Within `budget`, and beside another decoding
    /// sequence within [`STEP_CAP`] times a plain step's time: a check slows every row of its
    /// step. None when the step without them is unmeasured. Exploring, the longest prefix whose
    /// bucket is unmeasured, if any, so every bucket gets measured.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn buy(
        &self,
        decode: usize,
        guessed: usize,
        gain: f64,
        rows: &mut [Row],
        seqs: usize,
        budget: Budget,
        explore: bool,
    ) -> Vec<usize> {
        rows.sort_by(|a, b| {
            (b.p.total_cmp(&a.p))
                .then(a.depth.cmp(&b.depth))
                .then(a.seq.cmp(&b.seq))
        });
        // The rows the pool may take, in order: a sequence's guesses one after another (a guess
        // whose parent the budget left out goes too), within the budget.
        let (mut took, mut barred) = (vec![0; seqs], vec![false; seqs]);
        let (mut order, mut checking) = (Vec::new(), 0);
        for r in rows.iter() {
            if order.len() == budget.rows {
                break;
            }
            if barred[r.seq] || took[r.seq] + 1 != r.depth {
                barred[r.seq] = true;
                continue;
            }
            if took[r.seq] == 0 {
                if checking == budget.seqs {
                    barred[r.seq] = true;
                    continue;
                }
                checking += 1;
            }
            took[r.seq] += 1;
            order.push(*r);
        }
        let n = if explore
            && let Some(n) = (1..=order.len())
                .rev()
                .find(|&n| self.get(decode, guessed + n).is_none())
        {
            n
        } else if let Some(ns) = self.get(decode, guessed).and_then(|ns| {
            if self.slope {
                self.estimate(decode, guessed)
            } else {
                Some(ns)
            }
        }) {
            let plain = self.get(decode, 0);
            let mut tokens = decode as f64 + gain;
            let (mut best, mut checking) = ((0, tokens / ns), 0);
            for (i, r) in order.iter().enumerate() {
                tokens += r.p;
                checking += usize::from(r.depth == 1);
                let Some(ns) = self.estimate(decode, guessed + i + 1) else {
                    continue;
                };
                if decode > 1 && plain.is_some_and(|p| ns > STEP_CAP * p) {
                    break;
                }
                let drafts = match budget.drafts {
                    Drafts::Spent => 0.0,
                    Drafts::Sequence => self.draft_ns(checking),
                    Drafts::Guess => self.draft_ns(i + 1),
                };
                let per_ns = tokens / (ns + drafts);
                if per_ns > best.1 {
                    best = (i + 1, per_ns);
                }
            }
            best.0
        } else {
            0
        };
        let mut k = vec![0; seqs];
        for r in &order[..n] {
            k[r.seq] += 1;
        }
        k
    }

    /// A bucket's measured ns with the host's part ([`Costs::host`]); None while unmeasured.
    fn get(&self, decode: usize, guessed: usize) -> Option<f64> {
        let (mean, n) = self.t[bucket(decode)][bucket(guessed)];
        (n >= MIN_SAMPLES).then(|| mean + self.host_ns())
    }

    /// [`Costs::get`], else for an unmeasured bucket between two measured ones of the same decode
    /// bucket, their ns interpolated linearly at `guessed` rows; never past the largest measured.
    // A bucket stands at its top row count (0, 1, 2, 4, 8, 16, 32, 64), as `fixed` prices it: a check
    // at the drafter's cap sits at or near its bucket's top (7 guesses read as 8).
    fn estimate(&self, decode: usize, guessed: usize) -> Option<f64> {
        if self.slope {
            return self.along(decode, guessed);
        }
        if let Some(ns) = self.get(decode, guessed) {
            return Some(ns);
        }
        let row = &self.t[bucket(decode)];
        let top = |b: usize| f64::from((1u32 << b) / 2);
        let g = bucket(guessed);
        let lo = (0..g).rev().find(|&b| row[b].1 >= MIN_SAMPLES)?;
        let hi = (g + 1..BUCKETS).find(|&b| row[b].1 >= MIN_SAMPLES)?;
        let (x0, x1) = (top(lo), top(hi));
        let f = (guessed as f64 - x0) / (x1 - x0);
        Some(row[lo].0 + (row[hi].0 - row[lo].0) * f + self.host_ns())
    }

    /// [`Costs::estimate`] under [`Costs::slope`]: the ns at `guessed` rows on the line through the
    /// measured buckets of `decode`'s row, each at its samples' mean rows ([`Costs::g`]); past
    /// the last, its last segment's slope (never falling), and below the first, the first's ns.
    /// None while no bucket of the row is measured.
    fn along(&self, decode: usize, guessed: usize) -> Option<f64> {
        let b = bucket(decode);
        let pts: Vec<(f64, f64)> = (0..BUCKETS)
            .filter(|&c| self.t[b][c].1 >= MIN_SAMPLES)
            .map(|c| (self.g[b][c], self.t[b][c].0))
            .collect();
        let x = guessed as f64;
        let ns = match pts.as_slice() {
            [] => return None,
            [(_, y)] => *y,
            [(x0, y0), ..] if x <= *x0 => *y0,
            _ => {
                // The segment that holds x, else the last one, extended.
                let i = (1..pts.len())
                    .find(|&i| x <= pts[i].0)
                    .unwrap_or(pts.len() - 1);
                let ((x0, y0), (x1, y1)) = (pts[i - 1], pts[i]);
                let slope = if x1 > x0 { (y1 - y0) / (x1 - x0) } else { 0.0 };
                let slope = if x > x1 { slope.max(0.0) } else { slope };
                y0 + slope * (x - x0)
            }
        };
        Some(ns + self.host_ns())
    }

    /// The guesses, up to `max`, for one sequence of a step of `decode` decoding sequences beside
    /// `guessed` guessed rows already planned, whose guesses emit `gain` tokens beyond one a
    /// sequence: the k whose step emits the most expected tokens per measured ns at acceptance
    /// `a` (an unmeasured k between measured ones priced by interpolation), the smaller on a tie.
    /// 0 when the step's cost without it is unmeasured. Exploring, the largest k whose bucket is
    /// unmeasured, if any, so every bucket gets measured.
    pub(crate) fn pick(
        &self,
        decode: usize,
        guessed: usize,
        gain: f64,
        a: f64,
        max: usize,
        explore: bool,
    ) -> usize {
        self.pick_by(decode, guessed, gain, |k| expected(a, k), max, explore)
    }

    /// [`Costs::pick`] with `e(k)` the tokens a check of k guesses emits on average.
    pub(crate) fn pick_by(
        &self,
        decode: usize,
        guessed: usize,
        gain: f64,
        e: impl Fn(usize) -> f64,
        max: usize,
        explore: bool,
    ) -> usize {
        if explore
            && let Some(k) = (1..=max)
                .rev()
                .find(|&k| self.get(decode, guessed + k).is_none())
        {
            return k;
        }
        if self.get(decode, guessed).is_none() {
            return 0;
        }
        let mut best = (0, 0.0);
        for k in 0..=max {
            let Some(ns) = self.estimate(decode, guessed + k) else {
                continue;
            };
            let per_ns = (decode as f64 + gain + e(k) - 1.0) / ns;
            if per_ns > best.1 {
                best = (k, per_ns);
            }
        }
        best.0
    }

    /// This table with the draft model's n passes at `ns(n)`, at each bucket's largest count
    /// (tests).
    #[cfg(test)]
    pub(crate) fn with_drafts(mut self, ns: impl Fn(usize) -> f64) -> Costs {
        for (b, cell) in self.d.iter_mut().enumerate().skip(1) {
            *cell = (ns(1 << (b - 1)), MIN_SAMPLES);
        }
        self
    }

    /// The (mean ns, samples) of a bucket (tests).
    #[cfg(test)]
    pub(crate) fn sample(&self, decode: usize, guessed: usize) -> (f64, u32) {
        self.t[bucket(decode)][bucket(guessed)]
    }

    /// A frozen table: `ns(decode, guessed)` at each bucket's largest row count (tests).
    #[cfg(test)]
    pub(crate) fn fixed(ns: impl Fn(usize, usize) -> f64) -> Costs {
        let top = |b: usize| if b == 0 { 0 } else { 1 << (b - 1) };
        let mut c = Costs {
            frozen: true,
            ..Costs::default()
        };
        for (d, row) in c.t.iter_mut().enumerate() {
            for (g, cell) in row.iter_mut().enumerate() {
                *cell = (ns(top(d), top(g)), MIN_SAMPLES);
                c.g[d][g] = top(g) as f64;
            }
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn propose(tokens: &[u32], max: usize) -> Vec<u32> {
        let mut out = Vec::new();
        PromptLookup.propose(0, (0, 0), tokens, max, &mut out);
        out
    }

    #[test]
    fn prompt_lookup_copies_what_followed_the_latest_match() {
        // "1 2 3" appears twice; the later occurrence wins.
        assert_eq!(
            propose(&[1, 2, 3, 4, 5, 1, 2, 3, 9, 8, 7, 1, 2, 3], 2),
            [9, 8]
        );
        // No 3-gram match: the 2-gram "5 6" falls back.
        assert_eq!(propose(&[5, 6, 7, 0, 5, 6], 8), [7, 0, 5, 6]);
        // Nothing matches, or too short.
        assert!(propose(&[1, 2, 3, 4], 8).is_empty());
        assert!(propose(&[1, 1], 8).is_empty());
        // A run proposes its own continuation, bounded by `max` and the text.
        assert_eq!(propose(&[7, 7, 7, 7], 8), [7]);
    }

    #[test]
    fn a_low_hit_rate_backs_off_and_retries() {
        let misses = |h: &mut Hits| (0..WINDOW).for_each(|_| h.round(8, 0));
        let mut h = Hits::default();
        h.round(8, 0);
        assert!(h.may_guess());
        (0..3).for_each(|_| h.round(8, 1));
        (0..25).for_each(|_| h.round(8, 0));
        // 3 of 32 judged kept: off for 16 steps, then on again.
        assert!((0..16).all(|_| !h.may_guess()));
        assert!(h.may_guess());
        misses(&mut h);
        assert!((0..32).all(|_| !h.may_guess()));
        assert!(h.may_guess());
        // A good window resets the backoff.
        (0..16).for_each(|_| h.round(8, 1));
        misses(&mut h);
        assert!((0..16).all(|_| !h.may_guess()));
        assert!(h.may_guess());
    }

    /// Guesses past a round's first miss were never judged: keeping 1 of 8 and then missing is
    /// 1 in 2 of those judged, where `pick` may well want those checks.
    #[test]
    fn guesses_past_the_first_miss_do_not_count_toward_backoff() {
        let mut h = Hits::default();
        for _ in 0..100 {
            h.round(8, 1);
        }
        assert!(h.may_guess());
    }

    #[test]
    fn acceptance_counts_guesses_kept_before_the_first_miss() {
        let mut h = Hits::default();
        assert_eq!(h.acceptance(), 0.5);
        // All 8 kept: no miss.
        h.round(8, 8);
        assert_eq!(h.acceptance(), 9.0 / 10.0);
        // 2 kept, then a miss: the guesses past it were never judged.
        h.round(8, 2);
        let (k, m) = (8.0 * ACCEPT_DECAY + 2.0, 1.0);
        assert!((h.acceptance() - (k + 1.0) / (k + m + 2.0)).abs() < 1e-12);
        // A refusal is no evidence.
        let a = h.acceptance();
        h.refused(8, 0);
        assert_eq!(h.acceptance(), a);
    }

    #[test]
    fn buckets_double() {
        let b: Vec<usize> = [0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 128]
            .map(bucket)
            .into();
        assert_eq!(b, [0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7]);
        assert!((expected(0.5, 2) - 1.75).abs() < 1e-12);
        assert_eq!(expected(0.0, 8), 1.0);
    }
    /// A tree's rows by chance capped by their parent's, the earlier first among equal ones; a
    /// cut keeps them in preorder with their parents renumbered, and drops a row cut off its parent.
    #[test]
    fn a_tree_cut_to_its_likeliest_rows() {
        // Rows 1..=5 in preorder: 1 <- 0, 2 <- 1, 3 <- 1, 4 <- 0, 5 <- 4. Row 3 claims more than
        // its parent, row 5 a NaN.
        let parents = [0, 1, 1, 0, 4];
        let odds = [0.6, 0.5, 0.9, 0.3, f32::NAN].map(|chance| RowOdds {
            chance,
            feature: chance,
            cap: 1.0,
        });
        let order = tree_order(&parents, &odds);
        assert_eq!(order, [(0, 0.6), (2, 0.6), (1, 0.5), (3, 0.3), (4, 0.0)]);
        let tokens = vec![11, 12, 13, 14, 15];
        let cut = |k: usize| {
            let (mut t, mut p, mut o) = (tokens.clone(), parents.to_vec(), odds.to_vec());
            let n = cut_tree(&mut t, &mut p, &mut o, &order[..k]);
            assert_eq!((n, t.len(), p.len(), o.len()), (k, k, k, k));
            (t, p, o)
        };
        let rows = |k| {
            let (t, p, _) = cut(k);
            (t, p)
        };
        assert_eq!(rows(0), (vec![], vec![]));
        assert_eq!(rows(2), (vec![11, 13], vec![0, 1]));
        assert_eq!(cut(2).2, [odds[0], odds[2]]);
        assert_eq!(rows(4), (vec![11, 12, 13, 14], vec![0, 1, 1, 0]));
        assert_eq!(rows(5), (tokens.clone(), parents.to_vec()));
        // Row 5 kept without its parent goes.
        let (mut t, mut p, mut o) = (tokens.clone(), parents.to_vec(), odds.to_vec());
        assert_eq!(cut_tree(&mut t, &mut p, &mut o, &[(0, 1.0), (4, 1.0)]), 1);
        assert_eq!((t, p, o.len()), (vec![11], vec![0], 1));
    }

    /// A walk that kept rows 0, 1, 3 of the tree 1 <- 0, 2 <- 0, 3 <- 1, 4 <- 1, 5 <- 3, 6 <- 2,
    /// selecting tokens 11, 13, 99 there: rows under the path are labeled (row 6, under row 2 off
    /// it, is not), each kept where its parent's selection is its token, at its parent's place.
    #[test]
    fn a_walk_labels_the_rows_under_its_path() {
        let guesses = [11, 12, 13, 14, 15, 16];
        let parents = [0, 0, 1, 1, 3, 2];
        let odds: Vec<RowOdds> = (0..6)
            .map(|i| RowOdds {
                chance: 0.5,
                feature: i as f32,
                cap: 1.0 - i as f32 / 10.0,
            })
            .collect();
        let labels = tree_labels(&guesses, &parents, &odds, &[0, 1, 3], &[11, 13, 99]);
        let got: Vec<_> = labels
            .iter()
            .map(|l| (l.feature, l.position, l.accepted))
            .collect();
        assert_eq!(
            got,
            [
                (0.0, 0, true),
                (1.0, 0, false),
                (2.0, 1, true),
                (3.0, 1, false),
                (4.0, 2, false)
            ]
        );
        assert_eq!(labels[2].cap, 0.8);
    }

    /// k maximises the step's expected tokens per ns: none when a check costs more than its rows
    /// can emit, the most when rows are nearly free, between where acceptance sets it.
    #[test]
    fn pick_maximises_tokens_per_ns() {
        // A row costs what a step does: no check pays even at acceptance 1, as on the CPU.
        let rows = Costs::fixed(|d, g| (d + g) as f64);
        assert_eq!(rows.pick(1, 0, 0.0, 1.0, 8, false), 0);
        // Rows nearly free: as many as allowed at a high acceptance, none at 0.
        let free = Costs::fixed(|d, g| 100.0 + (d + g) as f64);
        assert_eq!(free.pick(1, 0, 0.0, 0.9, 8, false), 8);
        assert_eq!(free.pick(1, 0, 0.0, 0.0, 8, false), 0);
        // Rows at a quarter of a step (CUDA's 8-row check ~1.45x a row, #281, at 1/16 a row):
        // high acceptance takes the 8 bucket, low takes few or none.
        let cuda = Costs::fixed(|d, g| 1.0 + 0.25 * (d + g) as f64);
        assert_eq!(cuda.pick(1, 0, 0.0, 0.95, 8, false), 8);
        assert_eq!(cuda.pick(1, 0, 0.0, 0.6, 8, false), 2);
        assert_eq!(cuda.pick(1, 0, 0.0, 0.1, 8, false), 0);
        // At 8 chats a step's rows dwarf what one sequence's guesses add.
        assert_eq!(cuda.pick(8, 0, 0.0, 0.5, 8, false), 0);
        // Unmeasured: no guess, unless exploring, which takes the largest unmeasured bucket.
        let mut c = Costs::default();
        assert_eq!(c.pick(1, 0, 0.0, 1.0, 8, false), 0);
        assert_eq!(c.pick(1, 0, 0.0, 1.0, 8, true), 8);
        for _ in 0..MIN_SAMPLES {
            c.record(1, 8, 10);
            c.record(1, 0, 10);
        }
        assert_eq!(c.pick(1, 0, 0.0, 1.0, 8, true), 4);
        assert_eq!(c.pick(1, 0, 0.0, 1.0, 8, false), 8);
        c.record(1, 0, 0);
        assert_eq!(c.t[1][0], (10.0, MIN_SAMPLES));
    }

    /// E(k) chains each guess's calibrated confidence, and the pick follows where it falls off.
    #[test]
    fn confidence_sizes_the_check() {
        assert!((chained(&[0.5, 0.5], 1.0, 2) - expected(0.5, 2)).abs() < 1e-12);
        assert_eq!(chained(&[0.9], 1.0, 0), 1.0);
        // Scaled chances stay chances: 1 + 1 + 0.75.
        assert!((chained(&[0.8, 0.5, 0.1], 1.5, 2) - 2.75).abs() < 1e-12);
        let cuda = Costs::fixed(|d, g| 1.0 + 0.25 * (d + g) as f64);
        let pick = |c: &[f32]| cuda.pick_by(1, 0, 0.0, |k| chained(c, 1.0, k), c.len(), false);
        assert_eq!(pick(&[0.95; 8]), 8);
        assert_eq!(pick(&[0.9, 0.5, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05]), 2);
        assert_eq!(pick(&[0.05; 8]), 0);
        // An overconfident draft (0.75 where half are kept) is scaled down once rounds show it.
        let mut h = Hits::default();
        for _ in 0..MIN_SAMPLES {
            assert_eq!(h.calibration(), 1.0);
            h.round(8, 1);
            h.scored(&[0.75, 0.75]);
        }
        assert!((h.calibration() - 0.5 / 0.75).abs() < 1e-12);
    }

    /// Each of `accept`'s sequences' first `max` guesses, kept at its acceptance.
    fn chains(accept: &[f64], max: usize) -> Vec<Row> {
        let mut rows = Vec::new();
        for (seq, &a) in accept.iter().enumerate() {
            rows.extend((1..=max).map(|depth| Row {
                seq,
                depth,
                p: a.powi(depth as i32),
            }));
        }
        rows
    }

    const ALL: Budget = Budget {
        rows: 16,
        seqs: 16,
        drafts: Drafts::Spent,
    };

    /// One sequence's pool, no draft to price, is [`Costs::pick`]'s check, exploring or not.
    #[test]
    fn one_sequences_pool_is_its_pick() {
        let tables = [
            Costs::fixed(|d, g| (d + g) as f64),
            Costs::fixed(|d, g| 100.0 + (d + g) as f64),
            Costs::fixed(|d, g| 1.0 + 0.25 * (d + g) as f64),
            Costs::default(),
        ];
        for (t, c) in tables.iter().enumerate() {
            for decode in [1, 4] {
                for a in [0.0, 0.1, 0.5, 0.6, 0.9, 0.95, 1.0] {
                    for explore in [false, true] {
                        let pick = c.pick(decode, 0, 0.0, a, 8, explore);
                        let k = c.buy(decode, 0, 0.0, &mut chains(&[a], 8), 1, ALL, explore);
                        assert_eq!(k, [pick], "table {t} decode {decode} a {a} {explore}");
                    }
                }
            }
        }
    }

    /// The pool takes the likeliest rows first across sequences, whatever their order: two
    /// confident sequences check four guesses each where a guessed row costs 0.4 of a decode row,
    /// and one at 0.1 none; four rows go to the surest sequence, one checking sequence is it.
    #[test]
    fn the_pool_takes_the_likeliest_rows_across_sequences() {
        let c = Costs::fixed(|d, g| 1.0 + 0.25 * d as f64 + 0.1 * g as f64);
        let accept = [0.8, 0.95, 0.1];
        let buy = |budget| c.buy(4, 0, 0.0, &mut chains(&accept, 4), 3, budget, false);
        assert_eq!(buy(ALL), [4, 4, 0]);
        assert_eq!(buy(Budget { rows: 4, ..ALL }), [0, 4, 0]);
        assert_eq!(buy(Budget { seqs: 1, ..ALL }), [0, 4, 0]);
    }

    /// A sequence drafts only where its rows also pay for the draft model's pass: rows that pay
    /// on the step's time alone buy nothing once a pass costs more than they gain. A spent pass,
    /// or an unmeasured one, costs nothing, so the drafts run and measure it.
    #[test]
    fn a_draft_pays_for_itself() {
        let cuda = Costs::fixed(|d, g| 1.0 + 0.25 * (d + g) as f64);
        let drafts = Budget {
            drafts: Drafts::Sequence,
            ..ALL
        };
        let buy = |c: &Costs, budget| c.buy(1, 0, 0.0, &mut chains(&[0.95], 8), 1, budget, false);
        assert_eq!(buy(&cuda, drafts), [8]);
        let dear = cuda.clone().with_drafts(|n| 10.0 * n as f64);
        assert_eq!(buy(&dear, drafts), [0]);
        assert_eq!(buy(&dear, ALL), [8]);
        assert_eq!(buy(&cuda.clone().with_drafts(|n| n as f64), drafts), [8]);
        // A bucket unmeasured: the largest smaller measured one's, a pass a sequence.
        let mut c = Costs::default();
        assert_eq!(c.draft_ns(3), 0.0);
        for _ in 0..MIN_SAMPLES {
            c.record_draft(1, 2);
            c.record_draft(0, 50);
        }
        assert_eq!(
            (c.draft_ns(0), c.draft_ns(1), c.draft_ns(3)),
            (0.0, 2.0, 6.0)
        );
        for _ in 0..MIN_SAMPLES {
            c.record_draft(4, 5);
        }
        assert_eq!((c.draft_ns(4), c.draft_ns(8)), (5.0, 10.0));
    }

    /// 8 chats' measured steps: plain 50, 20 guessed rows 60 and 40 rows 80 (ns).
    fn eight_chats_measured(slope: bool) -> Costs {
        let mut c = Costs {
            slope,
            ..Costs::default()
        };
        for _ in 0..MIN_SAMPLES {
            c.record(8, 0, 50);
            c.record(8, 20, 60);
            c.record(8, 40, 80);
        }
        c
    }

    /// Under [`Costs::slope`] a step's rows are priced on the line through the buckets' mean rows:
    /// between two measured buckets by their segment, past the last by its slope; flat buckets
    /// price every row count in a bucket alike.
    #[test]
    fn sloped_costs_price_rows_inside_a_bucket() {
        let (flat, slope) = (eight_chats_measured(false), eight_chats_measured(true));
        assert_eq!(flat.estimate(8, 24), Some(60.0));
        assert_eq!(flat.estimate(8, 56), Some(80.0));
        assert_eq!(slope.estimate(8, 20), Some(60.0));
        assert_eq!(slope.estimate(8, 24), Some(64.0));
        assert_eq!(slope.estimate(8, 56), Some(96.0));
        assert_eq!(slope.estimate(8, 10), Some(55.0));
        assert_eq!(slope.estimate(8, 0), Some(50.0));
        // Unmeasured decode rows stay unpriced.
        assert_eq!(slope.estimate(2, 4), None);
    }

    /// With flat buckets the pool fills a bucket to its top, as its rows look free there; priced
    /// along the line it stops where a row's chance stops paying for its time.
    #[test]
    fn sloped_costs_buy_fewer_rows_at_eight_chats() {
        let rows = Budget {
            rows: 56,
            seqs: 8,
            drafts: Drafts::Spent,
        };
        let buy = |c: &Costs| -> usize {
            let k = c.buy(8, 0, 0.0, &mut chains(&[0.6; 8], 7), 8, rows, false);
            k.iter().sum()
        };
        let (flat, slope) = (
            buy(&eight_chats_measured(false)),
            buy(&eight_chats_measured(true)),
        );
        // Flat: the 17-32 bucket's top, every row in it at 20 rows' price.
        assert_eq!(flat, 32);
        // Sloped: 20 rows, 16.54 tokens in 60 ns, where 32 give 18.44 in 72.
        assert_eq!(slope, 20);
    }

    /// Beside another decoding sequence, checks stretch a step at most [`STEP_CAP`] times a plain
    /// one; alone, the sequence's own pick stands.
    #[test]
    fn checks_stretch_a_shared_step_at_most_twice() {
        let c = Costs::fixed(|d, g| (10 * d + 3 * g) as f64);
        assert_eq!(c.buy(1, 0, 0.0, &mut chains(&[1.0], 8), 1, ALL, false), [8]);
        assert_eq!(c.buy(2, 0, 0.0, &mut chains(&[1.0], 8), 1, ALL, false), [4]);
        assert_eq!(c.pick(2, 0, 0.0, 1.0, 8, false), 8);
    }

    /// With only plain steps and full checks measured, a short check is priced between them, so
    /// a confident first two guesses check 2 instead of all or none.
    #[test]
    fn unmeasured_checks_interpolate_between_measured_ones() {
        let mut c = Costs {
            frozen: true,
            ..Costs::default()
        };
        c.t[bucket(1)][bucket(0)] = (22.5e6, MIN_SAMPLES);
        c.t[bucket(1)][bucket(7)] = (50e6, MIN_SAMPLES);
        let conf = [0.9, 0.9, 0.1, 0.05, 0.05, 0.05, 0.05];
        let e = |k| chained(&conf, 1.0, k);
        assert_eq!(c.pick_by(1, 0, 0.0, e, 7, false), 2);
        assert!((c.estimate(1, 2).unwrap() - (22.5e6 + 27.5e6 * 2.0 / 8.0)).abs() < 1.0);
        // Measured wins, and nothing is priced past the largest measured bucket.
        c.t[bucket(1)][bucket(2)] = (40e6, MIN_SAMPLES);
        assert_eq!(c.estimate(1, 2), Some(40e6));
        assert_eq!(c.estimate(1, 9), None);
    }

    /// The host's part of a step prices every bucket once measured: a step that also waits 10 ms
    /// on the host makes a guess row's 4 ms a smaller share of the wall, so a check of 4 pays
    /// where only 2 did on the device's time alone.
    #[test]
    fn the_host_part_prices_every_step() {
        let mut c = Costs::fixed(|_, g| 20e6 + 4e6 * g as f64);
        assert_eq!(c.pick(1, 0, 0.0, 0.7, 8, false), 2);
        c.host = (10e6, MIN_SAMPLES);
        assert_eq!(c.pick(1, 0, 0.0, 0.7, 8, false), 4);
        assert_eq!(c.estimate(1, 3), Some(46e6));
        // Recorded as the buckets are; nothing until MIN_SAMPLES steps.
        let mut c = Costs::default();
        for _ in 1..MIN_SAMPLES {
            c.record_host(10_000_000);
        }
        assert_eq!(c.host_ns(), 0.0);
        c.record_host(10_000_000);
        assert_eq!(c.host_ns(), 10e6);
    }
}
