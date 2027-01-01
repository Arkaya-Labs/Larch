//! Model fit (architecture 9.10), once the model is on the device. Everything shares what the device
//! reported free before the load: the model's weights and activation scratch (sized for every row the
//! live `max_batch_seqs` and `prefill_chunk_tokens` ranges allow), measured as the memory the load
//! took; initial serving buffers and the decode graphs' reserve, counted from their sizes;
//! headroom; and the KV pool, which gets `kv_pool_fraction` of what is left and must hold one full
//! `max_context`, else loading refuses with `DoesNotFit`. Forced-run buffers grow on request using
//! current free memory and credit for the old buffers. Weights or scratch that do not fit at all
//! fail before this, in the loader, with the same error.

use larch_kernels::{Backend, DType, DeviceProps, KError};
use larch_model::{Arch, DraftShape, ModelConfig, MoeCfg, MtpDrafter, PageSpec};
use larch_records::LoadError;

use crate::sched::BLOCK_TOKENS;

/// 512 MiB on discrete GPUs; 20 % of the total on unified memory (Apple) and the CPU reference.
const DISCRETE_HEADROOM: u64 = 512 << 20;

/// What a discrete CUDA card keeps free beside the hybrid MoE, in place of [`DISCRETE_HEADROOM`].
// ponytail: measured on the hybrid MoE target, 5070 Ti, W4@1: 117 MB peak over the plan (64 MiB arena and
// ~50 MB of lazy kernels and workspaces), rounded up to 112 MiB (117,440,512). The 67.4 MB
// free-reading swing is the check's (lib.rs FREE_SWING), not this term's: 192 MiB less 80 MiB.
// Raise it on an OOM on any gate, or when another card shows more; re-derive per model.
const HOST_PLAN_HEADROOM: u64 = 112 << 20;

// ponytail: the fit's estimate of one capture's device memory (a decode bucket or a mixed slot),
// needed before any capture exists: the largest measured, 4 MiB (`larch_graph_capture`, 5070 Ti
// sm_120, the hybrid MoE's bucket 4 in 9 pieces; bucket 1 took 2 MiB). The engine's quota charges
// each capture what it measures and refuses one over what is left, so an under-guess runs those
// shapes eager, never out of memory. Re-derive when a target card's capture line shows more.
pub(crate) const GRAPH_BYTES: u64 = 4 << 20;
// ponytail: the least quota a plan with every expert on the device grants when it grants one: its
// one-row decode capture, one piece over every layer, read 6,291,456 bytes (`larch_graph_capture`
// at bucket 1, 5070 Ti sm_120, the hybrid MoE's cold 0.3 and 0.4 files in 10 fresh loads), rounded
// up to whole slots; a one-seat load's single slot was short of it, so its one chat ran eager.
// Plans with host layers keep their slots: the standard file's 4 took 4 MiB in 5 pieces, 0.3's 1
// took 6 MiB in 2 within a 4-seat quota. Re-derive when a bucket-1 capture shows more, or a
// one-seat plan with host layers refuses its capture.
const ONE_ROW_GRAPH_BYTES: u64 = 2 * GRAPH_BYTES;
/// Matches the CUDA/HIP stream's lazy, reusable capture scratch arena; charged once per fit.
const GRAPH_ARENA_BYTES: u64 = 64 << 20;

/// The capture arena a CUDA or HIP stream allocates at its first capture.
pub(crate) fn graph_arena_reserve(props: &DeviceProps) -> u64 {
    if matches!(props.backend, Backend::Cuda | Backend::Hip)
        && props.flags & DeviceProps::CAP_GRAPHS != 0
    {
        GRAPH_ARENA_BYTES
    } else {
        0
    }
}

/// Four bounded mixed-shape slots on CUDA with graphs, when mixed graphs are enabled.
pub(crate) fn mixed_reserve(props: &DeviceProps, enabled: bool) -> u64 {
    if enabled && props.backend == Backend::Cuda && props.flags & DeviceProps::CAP_GRAPHS != 0 {
        // Four bounded slots; estimated exec metadata, separate from the shared scratch arena.
        4 * GRAPH_BYTES
    } else {
        0
    }
}

/// Graph memory for every decode bucket up to `max_seqs` rows: CUDA's exact 9 to 32 beside the
/// powers of two the other rows pad to, and on CUDA a guessing load's `checks` check-step slots
/// (0 for a plain load).
// ponytail: a check slot a check spare is a guess until `larch_graph_capture` lines show the check
// keys' real sizes; resize from them. An under-guess runs check shapes eager or evicts them for
// plain buckets, never out of memory.
pub(crate) fn graph_reserve(backend: Backend, max_seqs: u32, checks: u32) -> u64 {
    let buckets = if backend == Backend::Cuda {
        max_seqs.min(8).next_power_of_two().ilog2()
            + 1
            + max_seqs.min(32).saturating_sub(8)
            + max_seqs.next_power_of_two().ilog2().saturating_sub(5)
    } else {
        max_seqs.next_power_of_two().ilog2() + 1
    };
    let checks = if backend == Backend::Cuda { checks } else { 0 };
    u64::from(buckets + checks) * GRAPH_BYTES
}

/// The graph quota granted from `room` for a `desired` reserve, in whole slots: for an expert model
/// with no host layer (`whole`) raised to its one-row capture ([`ONE_ROW_GRAPH_BYTES`]) when the
/// room holds it; 0 stays 0.
pub(crate) fn graph_quota(desired: u64, room: u64, whole: bool) -> u64 {
    let floor = if desired != 0 && whole {
        ONE_ROW_GRAPH_BYTES
    } else {
        0
    };
    desired.max(floor).min(room / GRAPH_BYTES * GRAPH_BYTES)
}

/// What [`fit`] reserves for decode graphs when they all fit, as (slots, arena): the decode and
/// mixed slots for `max_seqs` seats and the capture arena unless the stream holds it; (0, 0) when
/// `graphs` is off at load or the device does not capture.
pub(crate) fn graph_need(
    before: &DeviceProps,
    max_seqs: u32,
    graphs: bool,
    arena_held: bool,
    checks: u32,
) -> (u64, u64) {
    if !graphs || before.flags & DeviceProps::CAP_GRAPHS == 0 {
        return (0, 0);
    }
    let slots = graph_reserve(before.backend, max_seqs, checks)
        + mixed_reserve(before, larch_kernels::routes().mixed_graphs);
    let arena = if arena_held {
        0
    } else {
        graph_arena_reserve(before)
    };
    (slots, arena)
}

/// Where the device's memory goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FitPlan {
    /// Weights and the model's activation scratch, as the load measured them; 0 on the CPU
    /// reference, whose free memory is a fixed figure.
    pub(crate) model_bytes: u64,
    /// Initial serving buffers; forced-run growth is checked separately.
    pub(crate) scratch_bytes: u64,
    /// Estimated reserve for the shared quota of decode and mixed executables, when decode_graphs
    /// is on at load.
    pub(crate) graph_bytes: u64,
    /// The capture arena the first capture allocates; 0 once the stream holds it (a reload).
    pub(crate) graph_arena_bytes: u64,
    /// The admitted streaming pool ([`larch_model::Model::stream_pool_want`]): 0 when it wants none
    /// or does not fit beside one full context and the graphs, and those steps stay on the CPU path.
    pub(crate) stream_pool_bytes: u64,
    /// Device headroom preserved beside the model, engine buffers, graphs and KV pool.
    pub(crate) headroom_bytes: u64,
    pub(crate) kv_block_bytes: u64,
    pub(crate) kv_blocks: u32,
    /// Full `max_context` sequences the pool holds.
    pub(crate) max_seqs_fit: u32,
    /// The graphs are the gate's floor: one seat's capture beside a pool for more seats, whose
    /// larger buckets run eager (`engine::gated_plan`).
    pub(crate) graph_floor: bool,
}

/// Bytes of one 16-token block, K and V, every layer that keeps KV, in `kv` pages: F16, or Q8_0
/// (34 bytes a 32 values; the engine picks it only for a head_dim that is a multiple of 32).
pub(crate) fn kv_block_bytes(c: &ModelConfig, kv: DType) -> u64 {
    let values = BLOCK_TOKENS as u64 * u64::from(c.n_kv_heads) * u64::from(c.head_dim);
    2 * u64::from(c.kv_layers) * kv.bytes(values)
}

/// Bytes the SSD page store keeps outside the KV pool where a load's history pages may leave it
/// (`paging`, [`crate::engine::pages_on`]): as much as a pool of all of `free` beside a whole
/// `max_context` of pages on the SSD would ask ([`PageSpec::outside`]), so the plan reserves it
/// beside the pool as it does the serving scratch.
pub(crate) fn page_store_bytes(
    paging: Option<PageSpec>,
    c: &ModelConfig,
    kv: DType,
    free: u64,
    max_context: u32,
) -> u64 {
    paging.map_or(0, |p| {
        let pool = u32::try_from(free / kv_block_bytes(c, kv).max(1)).unwrap_or(u32::MAX);
        p.outside(pool, max_context.div_ceil(BLOCK_TOKENS as u32))
    })
}

/// What the fit prices a block at on `backend`: its pages ([`kv_block_bytes`]), and on Metal with
/// Q8_0 pages one layer of its K and V in f16 too, since a prefill there decodes the blocks it reads
/// into one f16 layer for the f16 prompt kernel (backend.mm `kv16_scratch`, grown to the pool's
/// blocks) under `LARCH_METAL_ATTN_NAX_Q8=0`; by default that kernel reads the Q8_0 pages in place
/// ([`kv_block_charge_with`]).
fn kv_block_charge(backend: Backend, c: &ModelConfig, kv: DType) -> u64 {
    let in_place = !std::env::var("LARCH_METAL_ATTN_NAX_Q8").is_ok_and(|v| v == "0");
    kv_block_charge_with(backend, c, kv, in_place)
}

/// [`kv_block_charge`] with the switch given: `in_place` (backend.mm's LARCH_METAL_ATTN_NAX_Q8) keeps
/// no decoded f16 layer, so a block costs its pages alone.
fn kv_block_charge_with(backend: Backend, c: &ModelConfig, kv: DType, in_place: bool) -> u64 {
    let values = BLOCK_TOKENS as u64 * u64::from(c.n_kv_heads) * u64::from(c.head_dim);
    let decoded = if backend == Backend::Metal && kv == DType::Q8_0 && !in_place {
        2 * DType::F16.bytes(values)
    } else {
        0
    };
    kv_block_bytes(c, kv) + decoded
}

/// Memory left to the OS and other apps: a fifth of a unified device's, less for any MoE on a
/// unified GPU, whose experts take the same RAM on the CPU as on the GPU: at 15 % a 30B MoE at 3 bits
/// runs all 48 layers on a 24 GB M5 with the KV pool it had with 3 on the CPU (measured 25 Oct 2026).
/// `mapped`: the device's weights are Metal's wrap of the file ([`host_layers_mapped`]). Those pages
/// are clean file pages the OS can drop and read again, so they need no 15 % margin of their own:
/// 4 %. llama.cpp serving four agents on the hybrid MoE target maps it and leaves 791 MiB of the 24 GB
/// M5's 18,185 MiB working set (4.3 %, 29 Nov 2026); at 5 % Larch's pool held 33.5k tokens to its
/// 81.9k (run 11's erratic 5 % margin had host layers, so copied, unpageable weights). Host layers'
/// experts, copied to the CPU, take the same RAM as on the GPU, so a mapped plan with host layers
/// keeps 4 %: a 15 % plan's margin (11 % more, 2.1 GB of the 24 GB M5's 19.06 GB) only moved as many
/// more bytes of experts to the CPU, the same RAM in all, and cost decode a layer per 381 MB on m18.
/// Raise it if a load at 4 % shows memory pressure level 2 where llama.cpp's same load does not.
/// A load the loader rewrote into planes (`Model::expert_planes`) counts as mapped after the load:
/// its copy holds the file's bytes, and Splash keeps max(2 %, 1 GiB) under the working set for the
/// same load (8 Dec, M5 24 GB, q36, 4 chats with the drafter: 1,762 KV blocks against 1,440
/// native). Raise it if a planes load shows memory pressure level 2 where the mapped one does not.
/// On Metal, when other processes hold more of the GPU budget than a desktop does
/// ([`DESKTOP_GPU`]), it is at least what they hold ([`other_gpu_bytes`]).
pub(crate) fn headroom(before: &DeviceProps, c: &ModelConfig, mapped: bool) -> u64 {
    let mut margin = tuned_headroom(before, c, mapped);
    if before.backend == Backend::Metal {
        let others = other_gpu_bytes(before);
        if others > DESKTOP_GPU {
            margin = margin.max(others);
        }
    }
    // What a memory budget (adaptive mode) leaves the OS and the other apps counts towards it, and is
    // more but where the budget is nearly all there is, as the smallest load of a big dense model asks
    // for: that is refused as it is without a budget. The least is the mapped MoE's, for the front plan
    // has no other reserve.
    match before.budget {
        Some(b) => {
            // All that the others hold: on a 16 GB Mac the least (0.46 GB) is under a desktop's use.
            let others = match before.backend {
                Backend::Metal => other_gpu_bytes(before),
                _ => 0,
            };
            (margin.max(others))
                .saturating_sub(before.vram_total.saturating_sub(b))
                .max(before.vram_total / 25)
        }
        None => margin,
    }
}

/// What other processes may hold of the GPU before a Metal plan reserves it: a desktop's own use is
/// already priced by the tuned headroom, so a quiet machine plans as before. On the 24 GB M5 Pro the
/// window server alone read 678 and 790 MB, and 966 MB with one browser tab open, against a tuned
/// MoE headroom of 763 MB, and those loads served; beside Blender's 2.0 to 2.6 GB they faulted
/// (18-19 Dec 2026). Revisit if a fault's `Insufficient Memory` shows up with other apps under it.
const DESKTOP_GPU: u64 = 1 << 30;

/// GPU memory in use by other processes when this one first planned a load on Metal (a Blender
/// render, the window server): the driver's system-wide figure less this process's own allocations
/// then (the app's window shares its Metal device), with none of the model on the GPU yet.
/// Metal's `vram_free` counts only this process's allocations, but a command buffer's memory must
/// fit in one budget the whole machine shares, about the working set Metal reports: on the 24 GB
/// M5 Pro, beside Blender's 2.0 to 2.6 GB, m18 planned 18.9 GB under the 4 % headroom, and its
/// first JSON request ended the device with `Insufficient Memory`; planned to 16.6 GB it served
/// every request (18 Dec 2026). Read once, so every plan in the process prices the same reserve.
// ponytail: a load later in a long-lived process (the app's model switch) keeps the first reading,
// and an app that starts on the GPU after the load is not seen; restart serve, or reopen the app,
// after starting one. Reading per load needs the reading carried with the load's `before`.
pub(crate) fn other_gpu_bytes(before: &DeviceProps) -> u64 {
    if let Some(others) = OTHERS.get() {
        return others;
    }
    #[cfg(all(not(test), target_os = "macos"))]
    return *READ.get_or_init(|| {
        let pause = || std::thread::sleep(std::time::Duration::from_millis(SETTLE_MS));
        settled(|| read_others(before), pause)
    });
    #[cfg(any(test, not(target_os = "macos")))]
    read_others(before)
}

/// Between two readings of [`settled`], in ms.
#[cfg(all(not(test), target_os = "macos"))]
const SETTLE_MS: u64 = 250;
/// Readings in a row that did not fall, after which [`settled`] takes what is held as held: a
/// second, which a load beside another GPU app pays once a process.
#[cfg(any(test, target_os = "macos"))]
const SETTLE_STILL: u32 = 4;
/// The most readings [`settled`] waits for: ten seconds.
#[cfg(any(test, target_os = "macos"))]
const SETTLE_MOST: u32 = 40;

/// What `read` gives once it is a desktop's ([`DESKTOP_GPU`]) or stops falling, with a `pause`
/// before each further reading. The driver counts an ended process's memory until it has taken all
/// of it back, so a load right after another Larch closed would plan around a model that is going, and
/// keep that plan for as long as the process runs. On the 24 GB M5 it still counted m18's 17.9 GB for
/// up to half a second after the process was gone, never flat for longer than 0.2 s: of 18 chats
/// started at once after another, 7 were refused as too big and 2 kept a smaller plan, with experts
/// on the CPU (16 and 26 tok/s against 35). With this wait, 10 of 10 got the whole plan, as fast to
/// load (28 Dec 2026).
#[cfg(any(test, target_os = "macos"))]
fn settled(mut read: impl FnMut() -> u64, mut pause: impl FnMut()) -> u64 {
    let (mut held, mut still) = (read(), 0);
    for _ in 0..SETTLE_MOST {
        if held <= DESKTOP_GPU || still == SETTLE_STILL {
            break;
        }
        pause();
        let now = read();
        still = if now < held { 0 } else { still + 1 };
        held = now;
    }
    held
}

/// The reading [`other_gpu_bytes`] keeps.
#[cfg(all(not(test), target_os = "macos"))]
static READ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

thread_local! {
    /// The reading an estimate brings instead ([`with_others`]).
    static OTHERS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Runs `plan`, an estimate and not a load, with `others` as what other processes hold of the GPU:
/// it neither takes the reading the process's loads keep nor waits for one.
pub(crate) fn with_others<T>(others: u64, plan: impl FnOnce() -> T) -> T {
    let was = OTHERS.replace(Some(others));
    let got = plan();
    OTHERS.set(was);
    got
}

/// What other processes hold of the GPU, as a load now would have it: the reading the process keeps
/// once a load took one, else a fresh one that this does not keep.
pub(crate) fn others_now(before: &DeviceProps) -> u64 {
    #[cfg(all(not(test), target_os = "macos"))]
    if let Some(&read) = READ.get() {
        return read;
    }
    read_others(before)
}

fn read_others(before: &DeviceProps) -> u64 {
    #[cfg(test)]
    return others(tests::GPU_IN_USE.get(), before);
    #[cfg(all(not(test), target_os = "macos"))]
    return larch_sys::apple_gpu::gpu_memory_in_use().map_or(0, |used| others(used, before));
    #[cfg(all(not(test), not(target_os = "macos")))]
    {
        let _ = before;
        0
    }
}

/// Of `used`, the GPU memory every process holds, what is not this process's: Metal's
/// `vram_total - vram_free` is its `currentAllocatedSize`.
#[cfg(any(test, target_os = "macos"))]
fn others(used: u64, before: &DeviceProps) -> u64 {
    used.saturating_sub(before.vram_total.saturating_sub(before.vram_free))
}

fn tuned_headroom(before: &DeviceProps, c: &ModelConfig, mapped: bool) -> u64 {
    let unified = before.backend == Backend::Cpu || before.flags & DeviceProps::CAP_UNIFIED != 0;
    // Inkling 2 is an MoE too, and Metal wraps its file as the transformer's.
    let moe = c.arch == Arch::Qwen3Moe || c.arch.hybrid_moe() || c.arch == Arch::Inkling2Loop;
    if unified && before.backend == Backend::Metal && moe && mapped {
        before.vram_total / 25
    } else if unified && before.backend != Backend::Cpu && moe {
        before.vram_total / 20 * 3
    } else if unified {
        before.vram_total / 5
    } else if before.backend == Backend::Cuda && c.arch.hybrid_moe() {
        HOST_PLAN_HEADROOM
    } else {
        DISCRETE_HEADROOM
    }
}

/// Whether a load onto `before` that moves whole expert layers to the host still maps the file:
/// Metal's wraps go around those layers' experts, which the load copies from the map to the CPU
/// ([`larch_model::Transformer`]'s load), so the device's weights stay the file's pages. Elsewhere
/// host layers mean an upload. A load whose wraps fail uploads instead, and the check after it
/// takes the copied weights' headroom (`settle` in lib.rs).
pub(crate) fn host_layers_mapped(before: &DeviceProps) -> bool {
    before.backend == Backend::Metal
}

/// KV blocks a discrete CUDA hybrid keeps for each seat the plan admits, whole host layers or not.
// ponytail: 75 blocks (1,200 tokens) from the hybrid MoE target, 5070 Ti, W4@4 at 6 layers: peak_kv_blocks_used
// 297 of 1275 for 4 chats, 74.25 a chat, rounded up (4 seats: 300). The 67.4 MB free-reading swing
// (205 blocks of the old 512-block floor) is the check's (lib.rs FREE_SWING). At 5 layers the same
// plan got 203 blocks, the pool filled and W4@4 fell from 96.0 to 84.9 tok/s. Re-derive per model,
// or when a workload with longer chats fills the pool.
const SEAT_PEAK_BLOCKS: u64 = 75;

/// The most KV tokens a hybrid on Metal keeps for each state slot past the plan's floor
/// ([`seat_tokens`]): a slot runs a chat only with room for that chat's history beside it.
/// Unified memory pays a slot's state from the same bytes as the pool, so slots the pool cannot
/// feed only queue agents on the pool instead.
// ponytail: about an agent's history at turn 9 of the replay (20-21.6k tokens, 7.4k of them the
// shared system prompt, counted once). On the M5 24 GB, q36 at 8 slots left 3,149 blocks (394 a
// slot) and 4 agents queued 58 s; this gives 4 slots there and 8 on 32 GB and up. Re-derive when
// an agent workload with longer histories fills the pool at 4 slots.
pub(crate) const METAL_SEAT_TOKENS: u32 = 16_384;

/// The KV blocks a Metal hybrid keeps beside each state slot past its floor: [`METAL_SEAT_TOKENS`],
/// or `window` where that is shorter, as no chat's history outgrows the context it is served at.
/// Whole blocks, as a chat's last block is: at 4,100 tokens, 8 seats need 8 x 257 blocks, not
/// 8 x 4,100 tokens' 2,050. `window` is the most context the deployment can serve: a load whose
/// context can grow past the one it plans (a context left to the load, or a projector's) passes
/// `u32::MAX` and keeps the full price. On the M5 24 GB at max_context 4096 (7 Dec), pricing
/// 16,384 a slot planned q36 with the DFlash drafter onto 2 slots, so a 4-chat bench decoded at
/// most 2 chats a step and the others waited (first token p50 6.9 s against 0.68 s without the
/// drafter, which got 4).
pub(crate) fn seat_blocks(window: u32) -> u32 {
    METAL_SEAT_TOKENS.min(window).div_ceil(BLOCK_TOKENS as u32)
}

/// The context the KV floor prices for `slots` state slots of a model planned down to `floor`:
/// `pool_context` (what the pool keeps of one `max_context` sequence, all of it unless its history
/// may go to the SSD), or on Metal for a hybrid's slots past the floor, [`seat_blocks`] of
/// `window` each.
pub(crate) fn seat_context(
    before: &DeviceProps,
    hybrid: bool,
    pool_context: u32,
    window: u32,
    slots: u32,
    floor: u32,
) -> u32 {
    match before.backend == Backend::Metal && hybrid && slots > floor {
        true => {
            let seat = seat_blocks(window).saturating_mul(BLOCK_TOKENS as u32);
            pool_context.max(slots.saturating_mul(seat))
        }
        false => pool_context,
    }
}

/// The most state slots a Metal hybrid's `pool_blocks` feed ([`seat_blocks`] of `window` each),
/// at least one; `u32::MAX` elsewhere.
pub(crate) fn fed_slots(backend: Backend, pool_blocks: u64, window: u32) -> u32 {
    match backend {
        Backend::Metal => {
            let each = u64::from(seat_blocks(window));
            u32::try_from(pool_blocks / each.max(1))
                .unwrap_or(u32::MAX)
                .max(1)
        }
        _ => u32::MAX,
    }
}

/// The smallest pool of which `kv_pool_fraction` holds one full `max_context` (a discrete CUDA
/// hybrid: at least [`SEAT_PEAK_BLOCKS`] for each of `seats`). The division can round down onto a
/// byte that the pool's own rounding still rejects, so that byte is credited.
fn pool_min(
    before: &DeviceProps,
    c: &ModelConfig,
    max_context: u32,
    kv_pool_fraction: f32,
    seats: u32,
    kv: DType,
) -> u64 {
    let blocks = u64::from(max_context).div_ceil(BLOCK_TOKENS as u64);
    let floor = if before.backend == Backend::Cuda && c.arch.hybrid_moe() {
        SEAT_PEAK_BLOCKS * u64::from(seats)
    } else {
        0
    };
    let full = blocks.max(floor) * kv_block_charge(before.backend, c, kv);
    let mut pool_min = (full as f64 / f64::from(kv_pool_fraction)).ceil() as u64;
    pool_min += u64::from(((pool_min as f64 * f64::from(kv_pool_fraction)) as u64) < full);
    pool_min
}

/// What the fit after a load needs free beside the model: the headroom, `scratch` and the KV
/// floor for `seats` (one full `max_context` at least). A planned host-expert load checks it, so a
/// plan short of the model's real allocations moves one more layer instead of failing that fit.
#[allow(clippy::too_many_arguments)] // the fit's inputs and the KV page dtype that prices a block
pub(crate) fn serving_need(
    before: &DeviceProps,
    c: &ModelConfig,
    max_context: u32,
    kv_pool_fraction: f32,
    scratch: u64,
    mapped: bool,
    seats: u32,
    kv: DType,
) -> u64 {
    headroom(before, c, mapped)
        + scratch
        + pool_min(
            before,
            c,
            max_context.min(c.ctx_train),
            kv_pool_fraction,
            seats,
            kv,
        )
}

/// An estimate of the Transformer's activation scratch for `rows` rows, before it loads: its
/// per-row buffers, and one f16 copy of the widest attention matrix for the dequant path.
pub(crate) fn activation_bytes(c: &ModelConfig, moe: Option<MoeCfg>, rows: u32) -> u64 {
    let (d, ffn) = (u64::from(c.d_model), u64::from(c.ffn));
    let qd = u64::from(c.n_heads) * u64::from(c.head_dim);
    let kvd = u64::from(c.n_kv_heads) * u64::from(c.head_dim);
    let (ffn, route) = moe.map_or((ffn, 0), |m| {
        let (e, k) = (u64::from(m.experts), u64::from(m.used));
        (k * u64::from(m.ffn), 4 * (e + 2 * k + d.div_ceil(2)))
    });
    let row = 4 * d + 2 * d + 4 * qd + 4 * kvd + 4 * d + 6 * ffn + route;
    u64::from(rows) * row + 2 * d * qd.max(d)
}

/// Metal's cap on the weighted down projection's f32 partials, kernels/src/metal/args.h's
/// `MOE_PARTIAL_BYTES`; a test keeps the two equal.
const MOE_PARTIAL_BYTES: u64 = 64 << 20;
/// What Metal's tensor path pads each expert-ordered x row to, args.h's `MOE_MM_K`.
const MOE_MM_K: u64 = 64;
/// MTLGPUFamilyApple10 (the M5), Metal's `arch_code` from which backend.mm can take the tensor path.
const METAL_TENSOR_FAMILY: u32 = 1010;

/// Metal's grouped mmvq_id scratch for `rows`, which the stream allocates in a step, after the load
/// measured free memory; sized as kernels/src/metal/backend.mm sizes it, with the overlap when it
/// grows. 0 on other backends.
pub(crate) fn grouped_scratch(props: &DeviceProps, moe: Option<MoeCfg>, d: u64, rows: u32) -> u64 {
    let (Backend::Metal, Some(m)) = (props.backend, moe) else {
        return 0;
    };
    let (e, k, rows) = (u64::from(m.experts), u64::from(m.used), u64::from(rows));
    let lists = |r: u64| (4 * (e + 1 + r * k)).next_multiple_of(16);
    // The tensor path's x rows in expert order; a GPU without the tensor API has none.
    let tensor = props.arch_code >= METAL_TENSOR_FAMILY;
    let xs = |r: u64, width: u64| u64::from(tensor) * 2 * r * k * width.next_multiple_of(MOE_MM_K);
    // The weighted down projection runs in blocks of rows whose f32 partials fit the cap, but at
    // least one row, which may pass it. Gate and up take every row at once.
    let r = rows.min((MOE_PARTIAL_BYTES / (4 * k * d)).max(1));
    let gate = lists(rows) + xs(rows, d);
    let down = lists(r) + (4 * r * k * d).next_multiple_of(16) + xs(r, u64::from(m.ffn));
    // Gate and up size the scratch first in a step. A larger down allocates a new buffer while
    // their queued work still holds the old one.
    if gate < down { gate + down } else { gate }
}

/// The serving buffers the fit after a load of `rows` rows charges: the engine's step buffers and
/// Metal's grouped expert scratch. The host-expert plan and the check after each load count the same.
pub(crate) fn serving_scratch(
    props: &DeviceProps,
    c: &ModelConfig,
    moe: Option<MoeCfg>,
    rows: u32,
    max_context: u32,
) -> u64 {
    crate::engine::Dims::of(c, rows as usize, max_context).fit_bytes()
        + grouped_scratch(props, moe, u64::from(c.d_model), rows)
}

/// What a load onto `before` may give the weights: free memory less the headroom (the smaller
/// one when the load maps the file), the KV floor for `seats` and `reserve`.
fn weights_room(
    before: &DeviceProps,
    c: &ModelConfig,
    (max_context, kv_pool_fraction, seats): (u32, f32, u32),
    reserve: u64,
    mapped: bool,
    kv: DType,
) -> u64 {
    before
        .vram_free
        .saturating_sub(headroom(before, c, mapped))
        .saturating_sub(pool_min(
            before,
            c,
            max_context,
            kv_pool_fraction,
            seats,
            kv,
        ))
        .saturating_sub(reserve)
}

/// A DFlash drafter's device bytes past its weights (which the load measures with the model's):
/// `seats` caches of `max_context` positions and a block (a ring's: its window), every
/// batch row's taps of `rows` and their row ids. Its check steps' logits rows are within the step
/// buffers' first ones.
pub(crate) fn drafter_bytes(
    d: &DraftShape,
    d_model: u32,
    rows: usize,
    max_context: u32,
    seats: usize,
) -> u64 {
    let positions = u64::from(d.cache_positions(max_context));
    let taps = d.target_layers().len() as u64 * rows as u64 * u64::from(d_model);
    // Each seat's cache also holds its [16, pages] i32 table, 4 bytes a position, and a ring's
    // context rows.
    let seat = (d.cache_bytes_per_position() + 4) * positions + d.context_bytes();
    seats as u64 * seat + 4 * taps + 4 * rows as u64
}

/// The target's MTP drafter's device bytes past the block's weights: `seats` caches of
/// `max_context` positions and its scratch, every batch row's taps of `rows` included.
pub(crate) fn mtp_bytes(c: &ModelConfig, rows: usize, max_context: u32, seats: usize) -> u64 {
    seats as u64 * MtpDrafter::cache_bytes(c, max_context)
        + MtpDrafter::scratch_bytes(c, rows, max_context)
}

/// What guessing takes on the device beside a load of the target, for the placement before it: the
/// check `spares`, a drafter's load and its [`drafter_bytes`], or the target's MTP block (`mtp`,
/// its weights' bytes) and its [`mtp_bytes`]. The block's routed experts leave the device with
/// the first whole host layer, which the plan counts in that layer's bytes.
pub(crate) fn guess_bytes(
    spares: u64,
    drafter: Option<&DraftShape>,
    mtp: Option<u64>,
    c: &ModelConfig,
    rows: u32,
    max_context: u32,
    seats: usize,
) -> u64 {
    let ctx = max_context.min(c.ctx_train);
    spares
        + drafter.map_or(0, |d| {
            let blocks = crate::guess::draft_blocks(seats);
            d.load_bytes_for(blocks) + drafter_bytes(d, c.d_model, rows as usize, ctx, seats)
        })
        + mtp.map_or(0, |w| w + mtp_bytes(c, rows as usize, ctx, seats))
}

/// The (rows, draft seats) a load plans in turn before it moves expert layers: its own `rows` and
/// `seats`, then `small` rows (the 1024-token chunk's, when given and fewer), for a drafter
/// (`drafting`) at fewer draft seats down to one. A host layer turns off the file's map and its 15 %
/// headroom moves 5 to 7 layers: about 5 ms a step, the drafter's speed-up (24 GB M5, 15 Nov), and
/// with no drafter a fifth of decode: Qwen 4 (m18) at 8,192 positions ran 6 host layers at 25.9
/// tok/s after an 8k prompt against llama.cpp's 32.9 on the GPU, where the 2,048-row chunk's
/// buffers (about 190 MB more than 1,024's) were what it lacked (6 Dec). The smaller chunk costs a
/// prefill about a tenth (a 30B MoE's 1,955 tokens: 5.3 s at 2,048, 6.8 s at 512, 25 Oct).
pub(crate) fn draft_fits(
    drafting: bool,
    rows: u32,
    small: Option<u32>,
    seats: u32,
) -> impl Iterator<Item = (u32, u32)> {
    let chunk = small.filter(|&r| r < rows).unwrap_or(rows);
    // Without a drafter, its own seats (none) at the smaller chunk only.
    let least = if drafting { 1 } else { seats };
    let fewer = (least..=seats).rev().map(move |k| (chunk, k));
    std::iter::once((rows, seats)).chain(fewer.filter(move |&t| t != (rows, seats)))
}

/// The (rows, draft seats) attempts of [`draft_fits`], those whose plan runs the most chats that
/// guess first (state slots that have a draft seat: the fewer of `slots` and the seats, `slots` 0
/// where it moves a host layer), then those that keep the most state slots, in their own order on
/// a tie. A chat that waits for a slot costs more than a smaller prompt chunk or fewer draft seats
/// (24 GB M5, 27 Nov: the hybrid MoE target's drafter load took the 2048-row chunk and 1 state
/// slot, and 8 chats ran at 40.4 tok/s against 77.2 on the 8 slots of the load without it); a
/// running chat without a seat costs more than a slot past the seated ones (24 GB M5, 9 Dec, G13:
/// 4 chats on 8 slots and 2 seats ran 99.7-101.6 tok/s, on 4 slots and 4 seats 110.7-110.9).
/// LARCH_FIT_SEATED_FIRST=0 ranks by state slots alone, as before.
pub(crate) fn most_slots_first<E>(
    tries: impl Iterator<Item = (u32, u32)>,
    mut slots: impl FnMut(u32, u32) -> Result<u32, E>,
) -> Result<Vec<(u32, u32)>, E> {
    let seated_first = !std::env::var("LARCH_FIT_SEATED_FIRST").is_ok_and(|v| v == "0");
    let mut ranked = Vec::new();
    for (rows, seats) in tries {
        let n = slots(rows, seats)?;
        let seated = if seated_first { n.min(seats) } else { 0 };
        ranked.push((std::cmp::Reverse((seated, n)), rows, seats));
    }
    // Stable: a tie keeps draft_fits' order.
    ranked.sort_by_key(|r| r.0);
    Ok(ranked
        .into_iter()
        .map(|(_, rows, seats)| (rows, seats))
        .collect())
}

/// What a plan leaves the chats: host expert layers, a hybrid's state slots (0 for another
/// model) and KV blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Chats {
    pub(crate) host_layers: u32,
    pub(crate) state_slots: u32,
    pub(crate) kv_blocks: u32,
}

/// Whether a drafter's plan (`with`) costs no chat against the plan `without` it: no more host
/// layers, no fewer state slots (24 GB M5, 15 Nov: 8 chats ran one after another on its 1 slot,
/// 123.5 to 73.0 tok/s), and the KV blocks without it up to `target`, the blocks every seat's
/// full context takes (24 GB M5, 28 Nov: 8 chats on the 164 blocks four guessing chats left of
/// 1,762 waited 20.8 s for a first token, and ran at 0.64x). A plain pool short of `target`
/// lends the drafter no block.
pub(crate) fn costs_no_chat(with: Chats, without: Chats, target: u32) -> bool {
    with.host_layers <= without.host_layers
        && with.state_slots >= without.state_slots
        && with.kv_blocks >= without.kv_blocks.min(target)
}

/// The KV blocks an automatic drafter must leave the chats ([`costs_no_chat`]'s `target`): every
/// seat's full context (`full`), or, unless LARCH_DRAFTER_KV_HALF=0 (`half`), the fewest of that,
/// half of the plain plan's pool (`plain`, rounded up) and, unless LARCH_DRAFTER_KV_CONTEXT=0
/// (`context`), one seat's full context (`one`), which any chat can still take whole. Since
/// multi-chat checks (PR 81) a drafter's seats pay for their KV: on the 24 GB M5 (q36, f16 KV, 4
/// seats, store off) the drafter at 4 seats left 1,276 blocks and still ran 4 chats at 125-131
/// tok/s against 88 without it, 8 chats at 117.6 and 16 conversations at 118.8-121.7 (10 Dec),
/// where a pool that must hold every seat's full serve context (tens of thousands of tokens each)
/// never let it load past one chat. Half the pool alone kept seats for a few blocks: on the same
/// M5 with q8_0 KV pages (serve's 32,768-token plan, 10 Dec) 4 seats left 2,498 of the plain
/// plan's 5,174 blocks and 1 seat 2,620, and half (2,587) took 1 seat where one context is 2,048
/// blocks; plain serve's 2 seats ran 16 conversations at 117.6 tok/s against the bench's 4 at
/// 135.4 (SP3c). Host layers and state slots still may not pay for it (a host layer costs about
/// the drafter's gain; 8 chats on one slot ran 40.4 against 77.2 tok/s).
// ponytail: half and one context are measured on one Mac (24 GB, 35B MoE). Revisit with a 16 GB
// or 64 GB Mac run, or when the guess-block reclaim's spills show up as a cost at 16 conversations.
pub(crate) fn drafter_kv_floor(full: u32, one: u32, plain: u32, half: bool, context: bool) -> u32 {
    match (half, context) {
        (true, true) => full.min(plain.div_ceil(2)).min(one),
        (true, false) => full.min(plain.div_ceil(2)),
        (false, _) => full,
    }
}

/// Whether LARCH_DRAFTER_KV_HALF leaves [`drafter_kv_floor`] at half the plain pool (unset or not 0).
pub(crate) fn drafter_kv_half() -> bool {
    !std::env::var("LARCH_DRAFTER_KV_HALF").is_ok_and(|v| v == "0")
}

/// Whether LARCH_DRAFTER_KV_CONTEXT leaves [`drafter_kv_floor`] at one seat's full context where
/// that is fewer blocks than half the plain pool (unset or not 0).
pub(crate) fn drafter_kv_context() -> bool {
    !std::env::var("LARCH_DRAFTER_KV_CONTEXT").is_ok_and(|v| v == "0")
}

/// What a load does with its drafter ([`plan_guessing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Guessing {
    /// Keeps it at this many guessing chats, which cost no chat ([`costs_no_chat`]).
    Keeps(u32),
    /// Keeps it at one guessing chat that costs chats, at no more host layers: the engine may
    /// turn the drafter off for a burst of chats.
    Switchable,
    /// Loads without it.
    Plain,
}

/// The plan for a drafter, from the plans `plan(k)` at `k` guessing chats (None where one does
/// not fit) and the plan `without` it: the most of `counts` (largest first) that costs no chat;
/// else, where `switch`, one guessing chat that fits at no more host layers (a host layer slows
/// every step by about the drafter's gain, which no switch for waiting chats would see); else
/// none. Also the chats of the plan it takes (or the last one tried).
pub(crate) fn plan_guessing<E>(
    counts: impl IntoIterator<Item = u32>,
    switch: bool,
    without: Chats,
    target: u32,
    mut plan: impl FnMut(u32) -> Result<Option<Chats>, E>,
) -> Result<(Guessing, Option<Chats>), E> {
    let mut last = None;
    for k in counts {
        last = plan(k)?;
        match last {
            Some(with) if costs_no_chat(with, without, target) => {
                return Ok((Guessing::Keeps(k), last));
            }
            Some(with) if k == 1 && switch && with.host_layers <= without.host_layers => {
                return Ok((Guessing::Switchable, last));
            }
            _ => {}
        }
    }
    Ok((Guessing::Plain, last))
}

/// [`larch_model::Placement::cpu_expert_layers`] for a load onto `before`: 0 when the `weights`
/// fit beside one full `max_context`, the mapped headroom and `reserve`; else the fewest leading layers whose
/// routed experts (`experts[i]` bytes) must stay in host memory so the rest fits; every layer
/// when even that is not enough, and the fit then refuses with `DoesNotFit`, as it would without
/// them. `seats` sizes the KV floor. On unified memory this is the GPU's working set; the CPU
/// reference keeps everything.
#[allow(clippy::too_many_arguments)] // the plan's inputs and the seats its KV floor holds
pub(crate) fn host_expert_layers(
    before: &DeviceProps,
    weights: u64,
    experts: &[u64],
    c: &ModelConfig,
    max_context: u32,
    kv_pool_fraction: f32,
    reserve: u64,
    seats: u32,
    kv: DType,
) -> u32 {
    // The fit clamps the context to the model's; so does the plan.
    let max_context = max_context.min(c.ctx_train);
    if before.backend == Backend::Cpu || max_context == 0 {
        return 0;
    }
    let budget = (max_context, kv_pool_fraction, seats);
    let room = |mapped| weights_room(before, c, budget, reserve, mapped, kv);
    // With no host layer the load maps the file, which earns the smaller headroom; with some, only
    // where it still maps ([`host_layers_mapped`]).
    if weights <= room(true) {
        return 0;
    }
    let room = room(host_layers_mapped(before));
    let mut need = weights;
    for (i, &e) in experts.iter().enumerate() {
        if need <= room {
            return i as u32;
        }
        need = need.saturating_sub(e);
    }
    experts.len() as u32
}

/// [`host_expert_layers`], or `None` where moving every layer still leaves the rest past the room
/// (`host_expert_layers` returns a count under `experts.len()` only where it fits, so the check
/// decides the all-layers case alone).
#[allow(clippy::too_many_arguments)] // host_expert_layers' inputs
pub(crate) fn host_expert_layers_that_fit(
    before: &DeviceProps,
    weights: u64,
    experts: &[u64],
    c: &ModelConfig,
    max_context: u32,
    kv_pool_fraction: f32,
    reserve: u64,
    seats: u32,
    kv: DType,
) -> Option<u32> {
    let (ctx, f) = (max_context, kv_pool_fraction);
    let n = host_expert_layers(before, weights, experts, c, ctx, f, reserve, seats, kv);
    let left = weights.saturating_sub(experts[..n as usize].iter().sum());
    let budget = (max_context.min(c.ctx_train), kv_pool_fraction, seats);
    let mapped = host_layers_mapped(before);
    let fits = (n as usize) < experts.len()
        || left <= weights_room(before, c, budget, reserve, mapped, kv);
    fits.then_some(n)
}

/// [`host_expert_layers`] for a plan that streams its host layers' experts through a `pool`-byte
/// prefill pool: a load that fits resident streams nothing and keeps the room; one that moves
/// layers moves those that leave room for the pool too, and keeps the plan without the pool when
/// moving every layer cannot cover it.
#[allow(clippy::too_many_arguments)] // host_expert_layers' inputs and the pool
pub(crate) fn host_expert_layers_with_pool(
    before: &DeviceProps,
    weights: u64,
    experts: &[u64],
    c: &ModelConfig,
    max_context: u32,
    kv_pool_fraction: f32,
    reserve: u64,
    seats: u32,
    pool: u64,
    kv: DType,
) -> u32 {
    let (ctx, f) = (max_context, kv_pool_fraction);
    let n = host_expert_layers(before, weights, experts, c, ctx, f, reserve, seats, kv);
    if n == 0 || pool == 0 {
        return n;
    }
    let with = reserve + pool;
    host_expert_layers_that_fit(before, weights, experts, c, ctx, f, with, seats, kv).unwrap_or(n)
}

/// A hybrid's recurrent state slots for a placement of `n` host layers: the most up to `cap` for
/// which the plan (`layers(slots)`, as [`host_expert_layers`]) still keeps `n`, at least one (the
/// check after the load gives up more when the device is short).
pub(crate) fn most_state_slots(cap: u32, n: u32, layers: impl Fn(u32) -> u32) -> u32 {
    (2..=cap)
        .rev()
        .find(|&s| layers(s) <= n)
        .unwrap_or(cap.min(1))
}

/// [`larch_model::ExpertPlan::resident`] for a load onto `before`, under the room
/// [`host_expert_layers`] plans with: `None` when the weights fit whole, when not even the weights
/// without their routed experts fit, or when no split's host experts are colder, route for byte,
/// than whole layers' (an even histogram); whole layers then decide. Else [`cheapest_split`] at the plan's
/// `seats` rows, by [`SPLIT_LAYER_US`] and [`COLD_PAIR_US`]: a few layers keep their hot experts on
/// the device and their cold ones on the host, `counts` (`[layers * m.experts]`, layer-major)
/// telling which, and every other layer stays whole on the device. `charge` is what a split costs
/// past `reserve` ([`expert_cache_bytes`]): a model that fits whole under `reserve` alone stays
/// whole, as [`host_expert_layers`] keeps it.
#[allow(clippy::too_many_arguments)] // host_expert_layers' inputs and the histogram
pub(crate) fn expert_residency(
    before: &DeviceProps,
    weights: u64,
    experts: &[u64],
    counts: &[u64],
    m: MoeCfg,
    c: &ModelConfig,
    max_context: u32,
    kv_pool_fraction: f32,
    reserve: u64,
    charge: u64,
    seats: u32,
    kv: DType,
) -> Option<Vec<Vec<u32>>> {
    let max_context = max_context.min(c.ctx_train);
    if before.backend == Backend::Cpu || max_context == 0 {
        return None;
    }
    let budget = (max_context, kv_pool_fraction, seats);
    if weights <= weights_room(before, c, budget, reserve, true, kv) {
        return None;
    }
    let (ctx, f) = (max_context, kv_pool_fraction);
    let left = resident_budget(
        before,
        weights,
        experts,
        c,
        ctx,
        f,
        reserve + charge,
        seats,
        kv,
    )?;
    if experts.iter().sum::<u64>() <= left {
        return Some(vec![(0..m.experts).collect(); experts.len()]);
    }
    let col = match seats {
        0..=1 => 0,
        2..=4 => 1,
        _ => 2,
    };
    let cost = [SPLIT_LAYER_US[col], COLD_PAIR_US[col]];
    cheapest_split(experts, counts, m, left, seats, cost)
}

/// What a split layer costs a decode step over the same layer whole on the device, in µs at 1, 4
/// and 8 rows: its experts run unfused (gate, up, silu_mul and down through `mmvq_id_mixed`) where
/// a whole layer's run fused (`fused_moe_gate_up`, `fused_moe_down`). Measured on the RTX 5070 Ti,
/// 28 Nov 2026 (the per-pair kernel), at the hybrid MoE target's shapes: fused_bench's unfused less
/// fused gate_up and down (Q3_K, Q4_K) plus `mmvq_id_mixed` with no cold pair less `mmvq_id`
/// (bench/results' 35b-moe-kernel g1.cu); 27 Nov's, before the kernel: 11.3, 18.1, 23.1.
/// Re-measure on another card.
pub(crate) const SPLIT_LAYER_US: [f64; 3] = [11.3, 25.3, 44.7];
/// What one cold (row, expert) pair costs a decode step, in µs at 1, 4 and 8 rows: its gate, up and
/// down read in place from page-locked host memory over the bus, inside `mmvq_id_mixed`. Measured
/// with g1.cu on the RTX 5070 Ti over PCIe 5.0, 28 Nov 2026 (the per-pair kernel): one cold pair in
/// the step against none; 27 Nov's, before it: 359.9, 369.4, 307.1. Re-measure on another card or
/// bus.
pub(crate) const COLD_PAIR_US: [f64; 3] = [189.7, 203.6, 161.7];

/// The routed experts' bytes a per-expert load can keep on the device under `reserve`: the room
/// less the weights without their experts and each layer's three 256-byte-aligned slot tables.
#[allow(clippy::too_many_arguments)] // host_expert_layers' inputs
pub(crate) fn resident_budget(
    before: &DeviceProps,
    weights: u64,
    experts: &[u64],
    c: &ModelConfig,
    max_context: u32,
    kv_pool_fraction: f32,
    reserve: u64,
    seats: u32,
    kv: DType,
) -> Option<u64> {
    let budget = (max_context.min(c.ctx_train), kv_pool_fraction, seats);
    let fixed = weights.saturating_sub(experts.iter().sum()) + 3 * 256 * experts.len() as u64;
    weights_room(before, c, budget, reserve, false, kv).checked_sub(fixed)
}

/// [`capped_split`] at the cap whose decode step of `rows` rows costs least: `split_us` a split layer
/// and `pair_us` an expected cold pair ([`cold_pairs`]); the fewer split layers on a tie. `None`
/// where no cap splits.
pub(crate) fn cheapest_split(
    experts: &[u64],
    counts: &[u64],
    m: MoeCfg,
    left: u64,
    rows: u32,
    [split_us, pair_us]: [f64; 2],
) -> Option<Vec<Vec<u32>>> {
    let e = m.experts as usize;
    let cost = |r: &Vec<Vec<u32>>| {
        let split = r.iter().filter(|l| l.len() < e).count() as f64;
        split * split_us + f64::from(rows) * cold_pairs(r, counts, m) * pair_us
    };
    (1..=experts.len())
        .filter_map(|n| capped_split(experts, counts, e, left, n))
        .min_by(|a, b| cost(a).total_cmp(&cost(b)))
}

/// The cold (row, expert) pairs a decode row is expected to make under `resident`: per layer, the
/// share of its routes (`counts`) on experts it does not keep, times the experts a token runs.
pub(crate) fn cold_pairs(resident: &[Vec<u32>], counts: &[u64], m: MoeCfg) -> f64 {
    let e = m.experts as usize;
    let share = resident.iter().enumerate().map(|(l, r)| {
        let c = &counts[l * e..][..e];
        let all: u64 = c.iter().sum();
        let kept: u64 = r.iter().map(|&x| c[x as usize]).sum();
        all.saturating_sub(kept) as f64 / all.max(1) as f64
    });
    share.sum::<f64>() * f64::from(m.used)
}

/// The routed experts (`experts[l]` bytes a layer, `e` each) split over at most `n` layers, the rest
/// whole on the device, keeping `left` bytes of them there: the host takes the bytes past `left`,
/// from the `n` layers whose coldest experts at that many bytes each (`host / n`) hold the fewest
/// routes, coldest first (ties to the earlier layer and the higher expert, as whole layers host the
/// leading ones). `None` where no `n` layers cover the host's bytes, or where their coldest experts
/// hold as many routes a byte as the whole layers covering the host's bytes do (an even histogram).
pub(crate) fn capped_split(
    experts: &[u64],
    counts: &[u64],
    e: usize,
    left: u64,
    n: usize,
) -> Option<Vec<Vec<u32>>> {
    let host = experts.iter().sum::<u64>().saturating_sub(left);
    if host == 0 || n == 0 || n > experts.len() {
        return None;
    }
    let count = |l: usize, x: usize| counts[l * e + x];
    let share = host.div_ceil(n as u64);
    // Per layer that can give `share`: the routes of its `k` coldest experts, the layer, their bytes.
    let mut layers: Vec<(u64, usize, u64)> = (0..experts.len())
        .filter_map(|l| {
            let each = experts[l] / e as u64;
            let k = usize::try_from(share.div_ceil(each.max(1))).ok()?;
            let mut cold: Vec<u64> = (0..e).map(|x| count(l, x)).collect();
            cold.sort_unstable();
            (each > 0 && k <= e).then(|| (cold[..k].iter().sum(), l, k as u64 * each))
        })
        .collect();
    layers.sort_unstable();
    layers.truncate(n);
    let mut sum = 0;
    let whole = experts.iter().take_while(|&&b| {
        let short = sum < host;
        sum += b;
        short
    });
    let whole = whole.count();
    let whole_routes = u128::from(counts[..whole * e].iter().sum::<u64>());
    let whole_bytes = u128::from(experts[..whole].iter().sum::<u64>());
    let covered: u64 = layers.iter().map(|&(_, l, _)| experts[l]).sum();
    let routes = u128::from(layers.iter().map(|p| p.0).sum::<u64>());
    let bytes = u128::from(layers.iter().map(|p| p.2).sum::<u64>());
    if layers.len() < n || covered < host || routes * whole_bytes >= whole_routes * bytes {
        return None;
    }
    let mut pool: Vec<(u64, usize, std::cmp::Reverse<usize>)> = (layers.iter())
        .flat_map(|&(_, l, _)| (0..e).map(move |x| (count(l, x), l, std::cmp::Reverse(x))))
        .collect();
    pool.sort_unstable();
    let mut on_host = vec![false; experts.len() * e];
    let mut moved = 0;
    for (_, l, std::cmp::Reverse(x)) in pool {
        if moved >= host {
            break;
        }
        on_host[l * e + x] = true;
        moved += experts[l] / e as u64;
    }
    let kept = |l: usize| -> Vec<u32> {
        (0..e as u32)
            .filter(|&x| !on_host[l * e + x as usize])
            .collect()
    };
    Some((0..experts.len()).map(kept).collect())
}

/// What a per-expert load allocates on the device past `reserve` and the `weights`' own bytes: the
/// `route_log` (charged even when a plan splits every layer and has none: the plan needs the figure
/// before it knows), the upload's alignment gaps at GGUF's usual 32 between `tensors` and its 16 KiB
/// page-rounded end, and for `dynamic` the copy stream's cuBLAS workspace, sized as
/// kernels/src/cuda/backend.cu's stream_create sizes it. Anything else shows as a shortfall, which
/// the load plans once more for.
pub(crate) fn expert_cache_bytes(
    props: &DeviceProps,
    route_log: u64,
    tensors: u64,
    dynamic: bool,
) -> u64 {
    let stream = match (dynamic, props.backend) {
        (true, Backend::Cuda | Backend::Hip) if props.arch_code >= 90 => 32 << 20,
        (true, Backend::Cuda | Backend::Hip) => 4 << 20,
        _ => 0,
    };
    route_log + tensors * 31 + (16 << 10) + stream
}

/// The state slots the documents plan asks for: the document's chat and one other.
pub(crate) const DOC_SLOTS: u32 = 2;

/// The fraction of memory the documents plan gives the KV pool (the knob's upper end); a reload
/// for the plan uses it too, so the reload and the fit cannot disagree.
pub const DOC_POOL_FRACTION: f32 = 0.95;

/// The tokens a dense model's pool holds under a memory budget (adaptive mode), beside a full context that is
/// longer: one chat gains nothing from more room, and parked chats go to a file. Beside m1 with room for 88,000
/// tokens an app that took 3 GB at once stopped another for 5.0 and 4.0 s, and with room for 27,000 not at all.
/// Four coding agents whose chats together filled it two and a half times took 4 % longer (24 GB M5 Pro, 23 Dec
/// 2026).
const BUDGET_TOKENS: u64 = 32_768;

/// The largest `max_context` a load takes: the knob's maximum, or the model's trained context.
pub(crate) fn context_cap(c: &ModelConfig) -> u32 {
    let most = larch_records::knob_spec(larch_records::knob_id::MAX_CONTEXT)
        .expect("registered")
        .max as u32;
    most.min(c.ctx_train)
}

/// The most context a load grows to when the caller leaves it to the load
/// ([`crate::EngineOptions::context_floor`]): [`context_cap`], and at most
/// [`DISCRETE_GROWN_CONTEXT`] on CUDA and HIP and under a memory budget (`budgeted`, adaptive
/// mode), where the KV of a longer context is memory the other apps lose: m18 at one seat grew to
/// 131,072 tokens on the 24 GB M5 and wired 19.3 GB (20 Dec 2026).
pub(crate) fn grown_context(c: &ModelConfig, backend: Backend, budgeted: bool) -> u32 {
    match backend {
        _ if budgeted => context_cap(c).min(plan_context()),
        Backend::Cuda | Backend::Hip => context_cap(c).min(DISCRETE_GROWN_CONTEXT),
        _ => context_cap(c),
    }
}

/// The most context a load grows to by itself under a memory budget.
fn plan_context() -> u32 {
    #[cfg(test)]
    if let Some(most) = FAKE_PLAN_CONTEXT.get() {
        return most;
    }
    DISCRETE_GROWN_CONTEXT
}

#[cfg(test)]
thread_local! {
    /// Stands in for the context a plan grows to, for a model whose own is shorter.
    pub(crate) static FAKE_PLAN_CONTEXT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The most context a CUDA or HIP load grows to by itself. Their decode attention (`attend` in
/// kernels/src/cuda/ops.cu) sizes its splits from the block table's width: past 64 splits of 512
/// tokens, each split takes more of a row, so a long row runs on fewer CTAs than at this window
/// (at 61,440, a 12k-token row on the HD256 tensor-core decode gets 16 instead of 24). A context
/// the caller sets still goes past it.
// ponytail: lift once `attend` keeps 512-token splits past 64 of them and a 5070 Ti A/B at the
// wider window shows no decode loss against this one.
pub(crate) const DISCRETE_GROWN_CONTEXT: u32 = 32_768;

/// The most context any load of a model with these routed `experts` (bytes a layer) takes on `p`, whoever asks: where
/// a Mac's GPU cannot hold even the experts (m18 on a 16 GB Mac, 14.8 of 11.5 GB), a longer one takes its memory from
/// them and from the other apps. 32,768 tokens of m18 cost 1 GB, and 65,536 twice that.
pub(crate) fn most_context(p: &DeviceProps, experts: &[u64]) -> u32 {
    let all = experts.iter().fold(0u64, |a, &b| a.saturating_add(b));
    match p.backend == Backend::Metal && all > p.vram_total {
        true => DISCRETE_GROWN_CONTEXT,
        false => u32::MAX,
    }
}

/// The most context the documents plan takes: [`context_cap`], at most [`DOC_CONTEXT_MAX`].
fn document_cap(c: &ModelConfig) -> u32 {
    context_cap(c).min(DOC_CONTEXT_MAX)
}

/// The most context the documents plan takes on any model: the knob's maximum before it rose to
/// 1,048,576, and the longest document run checked (Folio at 128k).
// ponytail: lift once a documents run past 131,072 passes on a large-memory device.
const DOC_CONTEXT_MAX: u32 = 131_072;

/// The documents plan's `max_context` for a document of `tokens`: with a turn's room rounded up
/// to a context step, at most [`document_cap`].
pub(crate) fn document_context(tokens: u32, c: &ModelConfig) -> u32 {
    let wanted = u64::from(tokens) + u64::from(crate::TURN_ROOM);
    let step = u64::from(crate::DOC_CONTEXT_STEP);
    wanted
        .next_multiple_of(step)
        .min(u64::from(document_cap(c))) as u32
}

/// What the documents plan holds on `before`: the same host-expert plan a load makes
/// ([`host_expert_layers_with_pool`], [`host_expert_layers_that_fit`]) at [`DOC_SLOTS`] slots and
/// [`DOC_POOL_FRACTION`], for each context step; `reserve(context, seats)` is the loader's reserve
/// there. The longest document is the largest step that fits less a turn's room, and a longer
/// request than that does not fit, whatever the knob would let a load try. The plan's seats are
/// the most up to `max_seats` that still fit the document's context with no more host layers than
/// [`DOC_SLOTS`] needs, and below the many-chats plan's seats when the plan keeps experts on the
/// host and counts on the streaming `pool` for them. `most_host_layers`, when set, is the most host layers a step may take to
/// count as fitting.
#[allow(clippy::too_many_arguments)] // the fit's device, model and terms, and the question
pub(crate) fn document_fit(
    before: &DeviceProps,
    weights: u64,
    experts: &[u64],
    c: &ModelConfig,
    reserve: impl Fn(u32, u32) -> u64,
    pool: u64,
    max_seats: u32,
    most_host_layers: Option<u32>,
    tokens: u32,
    kv: DType,
) -> crate::DocFit {
    let f = DOC_POOL_FRACTION;
    let fits = |ctx, s| {
        host_expert_layers_that_fit(before, weights, experts, c, ctx, f, reserve(ctx, s), s, kv)
            .is_some_and(|n| most_host_layers.is_none_or(|most| n <= most))
    };
    // The steps up to the largest context the plan takes, which the last of them is.
    let top = document_cap(c).min(most_context(before, experts));
    let steps =
        (1..=top.div_ceil(crate::DOC_CONTEXT_STEP)).map(|k| (k * crate::DOC_CONTEXT_STEP).min(top));
    let max_tokens = (steps.rev().find(|&ctx| fits(ctx, DOC_SLOTS)))
        .map_or(0, |ctx| ctx.saturating_sub(crate::TURN_ROOM));
    let ctx = document_context(tokens.min(max_tokens), c);
    let layers = |s| {
        host_expert_layers_with_pool(
            before,
            weights,
            experts,
            c,
            ctx,
            f,
            reserve(ctx, s),
            s,
            pool,
            kv,
        )
    };
    let base = layers(DOC_SLOTS);
    // A load at MANY_SEATS seats or more takes the many-chats plan, whose expert cache has no
    // streaming pool: its host experts then prefill on the CPU (Windows 5070 Ti, 23 Nov: a
    // 140-page read at 90 % CPU and 10 % GPU, ~10x the bench's time). A plan that counts on the
    // pool stops short of it. With every expert on the GPU there is nothing to stream: it keeps
    // its seats.
    let most = match (pool, base) {
        (0, _) | (_, 0) => max_seats,
        _ => max_seats.min(crate::engine::MANY_SEATS - 1),
    };
    let seats = (DOC_SLOTS..=most)
        .rev()
        .find(|&s| fits(ctx, s) && layers(s) <= base)
        .unwrap_or(DOC_SLOTS);
    crate::DocFit {
        fits: tokens <= max_tokens,
        max_tokens,
        host_layers: layers(seats),
        seats,
    }
}

/// The plan for a model just loaded: `before` is the device as it was before the load, `free` what
/// it reports free now, `scratch_bytes` the initial serving buffers, `max_seqs` the startup
/// `max_batch_seqs`: the decode buckets the graph quota covers and, on the CPU reference, whose
/// memory is host RAM, the full contexts the pool holds at most. `graphs`: decode_graphs is on at
/// load. `arena_held`: the stream already allocated its capture arena (a reload after a capture),
/// so it is outside `free` and not charged.
#[allow(clippy::too_many_arguments)] // 9.10's inputs, plus the stream's graph state, the map and pool
pub(crate) fn fit(
    before: &DeviceProps,
    free: u64,
    c: &ModelConfig,
    max_context: u32,
    kv_pool_fraction: f32,
    scratch_bytes: u64,
    max_seqs: u32,
    graphs: bool,
    arena_held: bool,
    mapped: bool,
    stream_want: u64,
    checks: u32,
    kv: DType,
) -> Result<FitPlan, LoadError> {
    let (ctx, f, s) = (max_context, kv_pool_fraction, scratch_bytes);
    let (held, w) = (arena_held, stream_want);
    let seats = (max_seqs, max_seqs);
    fit_seats(
        before,
        free,
        c,
        (ctx, ctx),
        f,
        s,
        seats,
        graphs,
        held,
        mapped,
        w,
        checks,
        kv,
    )
}

/// [`fit`] with decode graphs for `graph_seats` seats beside the KV pool's `max_seqs`: the gate's
/// floor ([`crate::engine`]'s `gated_plan`) plans one seat's capture where all of them do not fit.
/// `pool_context` is the context the pool must hold whole, `max_context` or less where a long
/// sequence's history pages may go to the SSD ([`crate::engine`]'s `pool_context`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_seats(
    before: &DeviceProps,
    free: u64,
    c: &ModelConfig,
    (max_context, pool_context): (u32, u32),
    kv_pool_fraction: f32,
    scratch_bytes: u64,
    (max_seqs, graph_seats): (u32, u32),
    graphs: bool,
    arena_held: bool,
    mapped: bool,
    stream_want: u64,
    checks: u32,
    kv: DType,
) -> Result<FitPlan, LoadError> {
    if max_context == 0 || pool_context == 0 {
        return Err(LoadError::Backend(KError::InvalidArg.code()));
    }
    let headroom = headroom(before, c, mapped);
    let block = kv_block_bytes(c, kv);
    let per_ctx = u64::from(max_context).div_ceil(BLOCK_TOKENS as u64);
    let per_pool = u64::from(pool_context.min(max_context)).div_ceil(BLOCK_TOKENS as u64);
    // Preserve one full context (what the pool keeps of one) and headroom before admitting optional
    // graphs. A discrete hybrid's peaks for its other seats come after the graphs, before the
    // streaming pool: on the 5070 Ti, eager decode ran Qwen 4's 4-chat step in 29.1 ms against 16.1
    // (W4@8 122 against 203 tok/s, free memory 150 MB lower at this fit than after the weights),
    // while a pool short of the peaks lost W4@4 11.6 % ([`SEAT_PEAK_BLOCKS`]).
    let one_seat = pool_min(before, c, pool_context, kv_pool_fraction, 1, kv);
    let pool_min = pool_min(before, c, pool_context, kv_pool_fraction, max_seqs, kv);
    // When decode_graphs is on at load; switching it on live reserves them from what is then free.
    // Buckets past the startup seats run eager if max_batch_seqs rises live.
    // ponytail: graph slots sized at load; graph_bucket_max knob if users raise max_batch_seqs live
    let (desired_graph_bytes, arena) = graph_need(before, graph_seats, graphs, arena_held, checks);
    let room = free.saturating_sub(headroom).saturating_sub(scratch_bytes);
    let graph_room = room.saturating_sub(one_seat);
    let whole = mapped && (c.arch == Arch::Qwen3Moe || c.arch.hybrid_moe());
    // The floor's one seat is charged at least the measured one-row capture, host layers or not.
    let floor = graphs && graph_seats < max_seqs;
    let graph_bytes = graph_quota(
        desired_graph_bytes,
        graph_room.saturating_sub(arena),
        whole || floor,
    );
    // No admitted slot means captures are prohibited, so the lazy arena need not be allocated.
    let graph_arena_bytes = if graph_bytes != 0 { arena } else { 0 };
    // The streaming pool is optional as the graphs are, after them: refused, those steps stay on
    // the CPU path, where a hard reserve would move about two more layers' experts to the host.
    let stream_room = room
        .saturating_sub(pool_min)
        .saturating_sub(graph_arena_bytes)
        .saturating_sub(graph_bytes);
    let stream_pool_bytes = if stream_want <= stream_room {
        stream_want
    } else {
        0
    };
    let model_bytes = before.vram_free.saturating_sub(free);
    let fixed = headroom + scratch_bytes + graph_bytes + graph_arena_bytes + stream_pool_bytes;
    let usable = (free.saturating_sub(fixed) as f64 * f64::from(kv_pool_fraction)) as u64;
    let charge = kv_block_charge(before.backend, c, kv);
    let mut blocks = (usable / charge).min(u64::from(u32::MAX));
    // Host RAM on the CPU reference, and a budget's memory (adaptive mode) that other apps keep:
    // blocks past what the seats fill would only take it from them. On the 24 GB M5 (21 Dec 2026)
    // m1 at one seat wired 8.4 GB against 15.3 without the cap, at the same tok/s.
    if before.backend == Backend::Cpu || before.budget.is_some() {
        let moe = c.arch == Arch::Qwen3Moe || c.arch.hybrid_moe() || c.arch == Arch::Inkling2Loop;
        let seats = per_ctx * u64::from(max_seqs);
        // A longer context, a document's or one set by hand, leaves the other chats as much beside it.
        let most = BUDGET_TOKENS / BLOCK_TOKENS as u64;
        let most = most + if per_ctx > most { per_ctx } else { 0 };
        blocks = blocks.min(match before.budget {
            Some(_) if !moe => seats.min(most),
            _ => seats,
        });
    }
    if blocks < per_pool {
        return Err(LoadError::DoesNotFit {
            need: model_bytes + fixed + pool_min,
            have: before.vram_free,
        });
    }
    Ok(FitPlan {
        model_bytes,
        scratch_bytes,
        graph_bytes,
        graph_arena_bytes,
        stream_pool_bytes,
        headroom_bytes: headroom,
        kv_block_bytes: block,
        kv_blocks: blocks as u32,
        // One sequence of `max_context` at least: the pool holds it whole, or pages its history.
        max_seqs_fit: (blocks / per_ctx).max(1) as u32,
        graph_floor: floor && graph_bytes != 0,
    })
}

#[cfg(test)]
mod tests {
    thread_local! {
        /// The system-wide GPU memory in use [`super::other_gpu_bytes`] reads in a test: none, unless
        /// set.
        pub(super) static GPU_IN_USE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    use larch_kernels::{Backend, DType, DeviceProps};
    use larch_model::{DraftShape, FakeModel, Model, ModelConfig, MoeCfg};
    use larch_records::LoadError;
    use proptest::prelude::*;

    use crate::guess::{DRAFT_SEATS, draft_seats};

    use super::{
        GRAPH_BYTES, capped_split, cheapest_split, draft_fits, expert_residency, fit,
        graph_arena_reserve, graph_reserve, grouped_scratch, host_expert_layers,
        host_expert_layers_with_pool, mixed_reserve, resident_budget,
    };

    /// The 3050's 8B row: 32 layers of 8 KV heads of 128, so 128 KiB of KV a token.
    fn m8b() -> ModelConfig {
        let mut c = FakeModel::new(128_256).config().clone();
        (
            c.n_layers,
            c.kv_layers,
            c.n_kv_heads,
            c.head_dim,
            c.ctx_train,
        ) = (32, 32, 8, 128, 131_072);
        c
    }

    fn card(backend: Backend, free: u64, flags: u32) -> DeviceProps {
        DeviceProps {
            name: String::new(),
            backend,
            arch_code: 0,
            compute_units: 0,
            warp_size: 32,
            max_threads_per_group: 1024,
            shared_mem_per_group: 0,
            l2_bytes: 0,
            vram_total: 8 << 30,
            vram_free: free,
            recommended_working_set: free,
            peak_gbps: 0.0,
            driver_version: 0,
            runtime_version: 0,
            flags,
            budget: None,
            over: 0,
        }
    }

    /// Metal's grouped scratch, against the bytes backend.mm allocates: 16-byte aligned lists, a
    /// one-row block past the 64 MiB cap, the cap's blocks, and nothing off Metal or for a dense model.
    #[test]
    fn moe_partial_bytes_matches_the_metal_header() {
        let header = include_str!("../../../kernels/src/metal/args.h");
        assert!(header.contains("#define MOE_PARTIAL_BYTES (64ull << 20)"));
        assert_eq!(super::MOE_PARTIAL_BYTES, 64 << 20);
        assert!(
            header
                .lines()
                .any(|l| l.trim_end() == "#define MOE_MM_K 64")
        );
        assert_eq!(super::MOE_MM_K, 64);
    }

    #[test]
    fn grouped_scratch_matches_the_metal_allocation() {
        let moe = |experts, used, ffn| Some(MoeCfg { experts, used, ffn });
        let (mut m5, mut m4) = (card(Backend::Metal, 0, 0), card(Backend::Metal, 0, 0));
        (m5.arch_code, m4.arch_code) = (1010, 1009);
        let g = |e, k, d, rows| grouped_scratch(&m5, moe(e, k, 768), d, rows);
        // Gate and up's lists and x rows of 2048, then down's lists, partials and x rows of 768,
        // both live while down grows the scratch.
        assert_eq!(
            g(128, 8, 2048, 64),
            2 * 2576 + 2 * 64 * 8 * 2048 + 4 * 64 * 8 * 2048 + 2 * 64 * 8 * 768
        );
        assert_eq!(
            g(128, 8, 2048, 1024),
            2 * 33296 + (32 << 20) + (64 << 20) + 2 * 1024 * 8 * 768
        );
        // Gate and up's x rows past down's (a one-row block past the 64 MiB cap; 1024-row blocks
        // under it): down fits in their scratch.
        assert_eq!(g(512, 512, 65536, 4), 10256 + (256 << 20));
        assert_eq!(g(128, 8, 2048, 4096), 131600 + (128 << 20));
        // x rows pad to MOE_MM_K: a d of 2000 takes 2048, an ffn of 712 takes 768.
        assert_eq!(
            grouped_scratch(&m5, moe(128, 8, 712), 2000, 64),
            2 * 2576 + 2 * 64 * 8 * 2048 + 4 * 64 * 8 * 2000 + 2 * 64 * 8 * 768
        );
        // Without the tensor API, lists and partials only.
        assert_eq!(
            grouped_scratch(&m4, moe(128, 8, 768), 2048, 64),
            2 * 2576 + 4 * 64 * 8 * 2048
        );
        let cuda = card(Backend::Cuda, 0, 0);
        assert_eq!(grouped_scratch(&cuda, moe(128, 8, 768), 2048, 64), 0);
        assert_eq!(grouped_scratch(&m5, None, 2048, 64), 0);
    }

    /// A drafter's bytes reach the placement: weights that fit alone move an expert layer once the
    /// drafter counts, so the fit after the load does not refuse a load more host layers could serve.
    #[test]
    fn a_drafter_moves_expert_layers() {
        let path = std::env::temp_dir().join(format!("larch-fit-{}.gguf", std::process::id()));
        std::fs::write(&path, larch_model::tiny::dflash_gguf(7)).unwrap();
        let shape = DraftShape::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let c = m8b();
        let (ctx, fraction, weights) = (8192, 0.85, 8u64 << 30);
        let mut before = card(Backend::Cuda, 0, 0);
        let room =
            super::serving_need(&before, &c, ctx, fraction, 0, true, 1, DType::F16) + weights;
        before.vram_free = room;
        let experts = [1u64 << 30; 4];
        let layers = |reserve| {
            host_expert_layers(
                &before,
                weights,
                &experts,
                &c,
                ctx,
                fraction,
                reserve,
                1,
                DType::F16,
            )
        };
        let n = DRAFT_SEATS;
        assert_eq!(layers(super::guess_bytes(0, None, None, &c, 64, ctx, n)), 0);
        assert!(layers(super::guess_bytes(0, Some(&shape), None, &c, 64, ctx, n)) > 0);
        assert!(layers(super::guess_bytes(1, None, None, &c, 64, ctx, n)) > 0);
        // The MTP block's caches count with its weights.
        assert!(layers(super::guess_bytes(0, None, Some(1), &c, 64, ctx, n)) > 0);
    }

    /// A load a little short at its startup chunk takes the 1024-token chunk and no host layer: a
    /// drafter's at its four draft seats, fewer seats after; one without a drafter at its own seats
    /// alone.
    #[test]
    fn a_load_takes_the_smaller_chunk_before_host_layers() {
        let path = std::env::temp_dir().join(format!("larch-chunk-{}.gguf", std::process::id()));
        std::fs::write(&path, larch_model::tiny::dflash_gguf(7)).unwrap();
        let shape = DraftShape::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let c = m8b();
        let (ctx, fraction, weights) = (8192, 0.85, 8u64 << 30);
        let (big, small) = (64 + 2048, 64 + 1024);
        let reserve = |rows, seats| {
            super::activation_bytes(&c, None, rows)
                + super::guess_bytes(0, Some(&shape), None, &c, rows, ctx, seats as usize)
        };
        let mut before = card(Backend::Cuda, 0, 0);
        let need =
            super::serving_need(&before, &c, ctx, fraction, 0, true, 1, DType::F16) + weights;
        // Short by half of what the smaller chunk saves.
        let short = (reserve(big, 4) - reserve(small, 4)) / 2;
        before.vram_free = need + reserve(big, 4) - short;
        let experts = [1u64 << 30; 4];
        let layers = |(rows, seats)| {
            let reserve = reserve(rows, seats);
            host_expert_layers(
                &before,
                weights,
                &experts,
                &c,
                ctx,
                fraction,
                reserve,
                1,
                DType::F16,
            )
        };
        let pick = |drafting| draft_fits(drafting, big, Some(small), 4).find(|&t| layers(t) == 0);
        assert!(layers((big, 4)) > 0);
        assert_eq!(pick(true), Some((small, 4)));
        // A plain load takes the smaller chunk too, at its own seats, before a host layer.
        assert_eq!(pick(false), Some((small, 4)));
        let tries = |drafting, rows, seats| draft_fits(drafting, rows, Some(small), seats);
        assert_eq!(
            tries(false, big, 4).collect::<Vec<_>>(),
            [(big, 4), (small, 4)]
        );
        assert_eq!(
            tries(false, big, 0).collect::<Vec<_>>(),
            [(big, 0), (small, 0)]
        );
        assert_eq!(tries(false, small, 0).collect::<Vec<_>>(), [(small, 0)]);
        assert_eq!(
            tries(true, big, 3).collect::<Vec<_>>(),
            [(big, 3), (small, 3), (small, 2), (small, 1)]
        );
        // A chunk set by hand (no smaller rows) or already as small gives up seats only.
        assert_eq!(
            draft_fits(true, big, None, 2).collect::<Vec<_>>(),
            [(big, 2), (big, 1)]
        );
        assert_eq!(tries(true, small, 1).collect::<Vec<_>>(), [(small, 1)]);
    }

    /// A drafter's attempts go most state slots first, draft_fits' order on a tie, and the first
    /// refusal of the plan stops the ranking.
    #[test]
    fn a_drafter_tries_the_most_state_slots_first() {
        let (big, small) = (64 + 2048, 64 + 1024);
        let slots = |t: (u32, u32)| match t {
            (r, _) if r == big => 1,
            (_, 4) => 2,
            (_, 3 | 2) => 3,
            _ => 0,
        };
        let ranked = super::most_slots_first(draft_fits(true, big, Some(small), 4), |r, s| {
            Ok::<_, ()>(slots((r, s)))
        });
        assert_eq!(
            ranked.unwrap(),
            [(small, 3), (small, 2), (small, 4), (big, 4), (small, 1)]
        );
        let refused = super::most_slots_first(draft_fits(true, big, Some(small), 4), |r, _| {
            if r == small { Err("refused") } else { Ok(1) }
        });
        assert_eq!(refused, Err("refused"));
    }

    /// Where more state slots leave chats without a draft seat, the attempt that seats more of
    /// its running chats goes first (G13: 4 slots and 4 seats beat 8 slots and 2 seats at 4 chats);
    /// on equal seated chats, more slots still win.
    #[test]
    fn a_drafter_seats_its_running_chats_before_more_slots() {
        let (big, small) = (64 + 2048, 64 + 1024);
        let slots = |t: (u32, u32)| match t {
            (r, 4) if r == big => 4,
            (_, 4) => 4,
            (_, 3) => 5,
            (_, 2) => 8,
            _ => 8,
        };
        let ranked = super::most_slots_first(draft_fits(true, big, Some(small), 4), |r, s| {
            Ok::<_, ()>(slots((r, s)))
        });
        assert_eq!(
            ranked.unwrap(),
            [(big, 4), (small, 4), (small, 3), (small, 2), (small, 1)]
        );
    }

    fn chats(host_layers: u32, state_slots: u32, kv_blocks: u32) -> super::Chats {
        super::Chats {
            host_layers,
            state_slots,
            kv_blocks,
        }
    }

    /// A drafter costs no chat at the plain load's host layers and state slots and its KV blocks
    /// up to every seat's full context; one block below the target, one state slot fewer or one
    /// host layer more costs one. A plain pool below the target lends no block.
    #[test]
    fn a_drafter_costs_no_chat_only_at_the_plain_plans_chats() {
        use super::costs_no_chat;
        // 8 seats of a 2,560-token context: 160 blocks each.
        let (plain, target) = (chats(0, 8, 1762), 1280);
        assert!(
            costs_no_chat(chats(0, 8, 1280), plain, target),
            "at the target"
        );
        assert!(costs_no_chat(chats(0, 8, 1281), plain, target), "above it");
        assert!(
            !costs_no_chat(chats(0, 8, 1279), plain, target),
            "one block below"
        );
        assert!(
            !costs_no_chat(chats(0, 1, 1762), plain, target),
            "fewer slots"
        );
        assert!(
            !costs_no_chat(chats(1, 8, 1762), plain, target),
            "more host layers"
        );
        let short = chats(0, 8, 900);
        assert!(
            costs_no_chat(chats(0, 8, 900), short, target),
            "the plain pool, below the target"
        );
        assert!(
            !costs_no_chat(chats(0, 8, 899), short, target),
            "one block of it"
        );
    }

    /// With half the plain pool lent, a drafter whose seats leave half the plain plan's blocks
    /// keeps its four guessing chats where the full-context target allowed one switchable chat.
    #[test]
    fn a_drafter_may_take_half_the_plain_pool() {
        use super::{Guessing, drafter_kv_floor, plan_guessing};
        let plain = chats(0, 4, 2400);
        // 4 seats of a 32,768-token serve context: 2,048 blocks each.
        let full = 4 * 2048;
        let floor = |full, plain, half| drafter_kv_floor(full, 2048, plain, half, false);
        assert_eq!(floor(full, plain.kv_blocks, false), full);
        assert_eq!(floor(full, plain.kv_blocks, true), 1200);
        assert_eq!(floor(1000, plain.kv_blocks, true), 1000, "a small target");
        assert_eq!(floor(full, 2401, true), 1201, "rounded up");
        // One context more than half the pool leaves it at half.
        assert_eq!(drafter_kv_floor(full, 2048, 2400, true, true), 1200);
        // Each guessing chat takes 280 blocks.
        let plan = |k: u32| Ok::<_, ()>(Some(chats(0, 4, 2400 - 280 * k)));
        let pick = |half| {
            let target = floor(full, plain.kv_blocks, half);
            plan_guessing((1..=4).rev(), true, plain, target, plan)
                .unwrap()
                .0
        };
        assert_eq!(pick(false), Guessing::Switchable);
        assert_eq!(pick(true), Guessing::Keeps(4));
        // Still no host layer nor state slot for it.
        let slots = |k: u32| Ok::<_, ()>(Some(chats(0, 4 - k.min(1), 2000)));
        let target = floor(full, plain.kv_blocks, true);
        let one = plan_guessing((1..=4).rev(), true, plain, target, slots)
            .unwrap()
            .0;
        assert_eq!(one, Guessing::Switchable);
    }

    /// A pool past two contexts lends the drafter down to one context: q8_0 KV pages on the 24 GB
    /// M5 (q36, serve's 32,768-token plan, 10 Dec) left 2,498 of 5,174 blocks at 4 seats, none fit
    /// at 3, 2,176 at 2 (the larger prompt chunk) and 2,620 at 1. Half the pool kept 1 seat; one
    /// context (2,048 blocks) keeps 4, and LARCH_DRAFTER_KV_CONTEXT=0 the half.
    #[test]
    fn a_drafter_may_take_the_pool_down_to_one_context() {
        use super::{Guessing, drafter_kv_floor, plan_guessing};
        let plain = chats(0, 4, 5174);
        let (one, full) = (2048, 4 * 2048);
        let tried = |k: u32| {
            Ok::<_, ()>(match k {
                4 => Some(chats(0, 4, 2498)),
                3 => None,
                2 => Some(chats(0, 4, 2176)),
                _ => Some(chats(0, 4, 2620)),
            })
        };
        let pick = |context| {
            let target = drafter_kv_floor(full, one, plain.kv_blocks, true, context);
            plan_guessing((1..=4).rev(), true, plain, target, tried)
                .unwrap()
                .0
        };
        assert_eq!(
            drafter_kv_floor(full, one, plain.kv_blocks, true, true),
            2048
        );
        assert_eq!(
            drafter_kv_floor(full, one, plain.kv_blocks, true, false),
            2587
        );
        assert_eq!(
            drafter_kv_floor(full, one, plain.kv_blocks, false, true),
            full
        );
        assert_eq!(pick(true), Guessing::Keeps(4));
        assert_eq!(pick(false), Guessing::Keeps(1));
        // Short of one context, fewer seats; none past it at all, the switch.
        let short = |k: u32| Ok::<_, ()>(Some(chats(0, 4, 2600 - 300 * k)));
        let target = drafter_kv_floor(full, one, plain.kv_blocks, true, true);
        let got = plan_guessing((1..=4).rev(), true, plain, target, short);
        assert_eq!(got.unwrap().0, Guessing::Keeps(1));
        let none = |k: u32| Ok::<_, ()>(Some(chats(0, 4, 2000 - k)));
        let got = plan_guessing((1..=4).rev(), true, plain, target, none);
        assert_eq!(got.unwrap().0, Guessing::Switchable);
    }

    /// The most guessing chats that cost no chat, from four down; else one that fits at no more
    /// host layers where the switch is allowed; else none. A hand-set count plans that count only.
    #[test]
    fn a_drafter_takes_the_most_guessing_chats_that_cost_no_chat() {
        use super::{Guessing, plan_guessing};
        let (plain, target) = (chats(0, 8, 1762), 1280);
        // Each guessing chat takes 300 blocks of a pool of `room`.
        let plan = |room: u32| {
            move |k: u32| Ok::<_, ()>(room.checked_sub(300 * k).map(|kv| chats(0, 8, kv)))
        };
        let auto = || (1..=4).rev();
        let pick = |room, switch| {
            plan_guessing(auto(), switch, plain, target, plan(room))
                .unwrap()
                .0
        };
        assert_eq!(pick(2480, true), Guessing::Keeps(4), "a big pool");
        assert_eq!(pick(2479, true), Guessing::Keeps(3));
        assert_eq!(pick(1580, true), Guessing::Keeps(1));
        assert_eq!(
            pick(1579, true),
            Guessing::Switchable,
            "one chat costs blocks"
        );
        assert_eq!(pick(1579, false), Guessing::Plain, "no switch here");
        assert_eq!(
            pick(299, true),
            Guessing::Plain,
            "one guessing chat does not fit"
        );
        let hand = plan_guessing([2], true, plain, target, plan(2479)).unwrap();
        assert_eq!(hand, (Guessing::Keeps(2), Some(chats(0, 8, 1879))));
        let hand = plan_guessing([2], true, plain, target, plan(1580))
            .unwrap()
            .0;
        assert_eq!(hand, Guessing::Plain, "a hand-set count costing blocks");
        let layer = |k: u32| Ok::<_, ()>(Some(chats(1, 8, 1762 - k)));
        let one = plan_guessing(auto(), true, plain, target, layer).unwrap().0;
        assert_eq!(one, Guessing::Plain, "a host layer more");
        let slots = |k: u32| Ok::<_, ()>(Some(chats(0, 8 - k, 1762)));
        let one = plan_guessing(auto(), true, plain, target, slots).unwrap().0;
        assert_eq!(
            one,
            Guessing::Switchable,
            "a state slot fewer: chats wait, the switch sees it"
        );
    }

    /// One chat reserves one draft cache: three fewer than the cap's four, the bytes its fit frees.
    #[test]
    fn one_chat_reserves_one_draft_cache() {
        let path = std::env::temp_dir().join(format!("larch-seats-{}.gguf", std::process::id()));
        std::fs::write(&path, larch_model::tiny::dflash_gguf(7)).unwrap();
        let shape = DraftShape::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let (d_model, rows, ctx) = (m8b().d_model, 64, 8192);
        let cache = (shape.cache_bytes_per_position() + 4) * u64::from(shape.cache_positions(ctx))
            + shape.context_bytes();
        let bytes = |n| super::drafter_bytes(&shape, d_model, rows, ctx, draft_seats(n, 8));
        assert!(cache > 0);
        assert_eq!(bytes(4) - bytes(1), 3 * cache);
        assert_eq!(draft_seats(0, 8), 1);
        assert_eq!(draft_seats(16, 8), DRAFT_SEATS);
        // One seat a chat that may check: at the default one chat, one cache whatever the seats.
        let one_chat = super::drafter_bytes(&shape, d_model, rows, ctx, draft_seats(8, 1));
        assert_eq!(one_chat, bytes(1));
        assert_eq!(draft_seats(16, 1), 1);
        assert_eq!(draft_seats(16, 2), 2);
        assert_eq!(draft_seats(0, 0), 1);
    }

    /// serving_need is exactly what the fit after a load needs free: one byte less refuses.
    #[test]
    fn serving_need_is_the_fits_boundary() {
        let c = m8b();
        for flags in [0, DeviceProps::CAP_UNIFIED] {
            let before = card(Backend::Metal, 8 << 30, flags);
            let need = super::serving_need(&before, &c, 8192, 0.85, 1 << 20, false, 1, DType::F16);
            let at = |free| {
                fit(
                    &before,
                    free,
                    &c,
                    8192,
                    0.85,
                    1 << 20,
                    1,
                    false,
                    true,
                    false,
                    0,
                    0,
                    DType::F16,
                )
            };
            assert!(at(need).is_ok(), "{flags}");
            assert!(
                matches!(at(need - 1), Err(LoadError::DoesNotFit { .. })),
                "{flags}"
            );
        }
    }

    /// A load whose history pages may go to the SSD keeps in its pool only what one sequence of
    /// its window holds there (its first and newest pages, a step's rows, the page store), so a
    /// window past the pool fits, for one sequence, where the pool holds that much and not less.
    #[test]
    fn a_paged_window_fits_past_its_pool() {
        use crate::engine::{pages_on, pool_context};
        use larch_model::PageSpec;
        // m18's: 129 first pages, 13 KV layers a block, 2 x top 512 x 10 sparse layers of cache,
        // 3 index groups, 4 positions a pooled key; outside the pool its page store's 57 MiB of
        // buffers (two 16 MiB stagings' worth, a 21.8 MiB page-out window), 496 bytes a page and
        // 12,376 a plane block (`Pages::spec` at a 1 KiB row).
        let spec = PageSpec {
            first_pages: 129,
            last_pages: 64,
            cells_per_block: 13,
            cache_cells: 10_240,
            plane_groups: 3,
            ghosts_per_cell: 4,
            outside_bytes: 59_858_659,
            outside_page_bytes: 496,
            outside_plane_bytes: 12_376,
        };
        assert_eq!(pages_on(Some(spec), Backend::Cuda, DType::F16, false), None);
        assert_eq!(
            pages_on(Some(spec), Backend::Metal, DType::Q8_0, false),
            None
        );
        assert_eq!(pages_on(Some(spec), Backend::Metal, DType::F16, true), None);
        let on = pages_on(Some(spec), Backend::Metal, DType::F16, false);
        assert_eq!(on, Some(spec));
        assert_eq!(pool_context(None, 262_144, 512), 262_144);
        // 16,384 pages: a cache of 16,384 cells (1,261 blocks) and 4,096 x 3 pooled keys (946).
        let pool = pool_context(on, 262_144, 512);
        assert_eq!(pool, (129 + 64 + 33 + 1_261 + 946) * 16);
        assert_eq!(pool_context(on, 8192, 512), 8192);
        let c = m8b();
        // The page store beside the pool: as much as a pool of all of free (4,096 of the 8B's 2 MiB
        // blocks in 8 GiB) and 16,384 ghosts ask, none where pages stay in the pool.
        let store = super::page_store_bytes(on, &c, DType::F16, 8 << 30, 262_144);
        assert_eq!(store, spec.outside(4_096, 16_384));
        assert_eq!(store, 59_858_659 + (4_096 + 16_384) * 496 + 946 * 12_376);
        assert_eq!(
            super::page_store_bytes(None, &c, DType::F16, 8 << 30, 262_144),
            0
        );
        let before = card(Backend::Metal, 8 << 30, DeviceProps::CAP_UNIFIED);
        let need = super::serving_need(&before, &c, pool, 0.85, 1 << 20, false, 1, DType::F16);
        let at = |free, contexts| {
            super::fit_seats(
                &before,
                free,
                &c,
                contexts,
                0.85,
                1 << 20,
                (1, 1),
                false,
                true,
                false,
                0,
                0,
                DType::F16,
            )
        };
        let p = at(need, (131_072, pool)).unwrap();
        assert!(p.kv_blocks < 131_072 / 16 && p.max_seqs_fit == 1, "{p:?}");
        let short = at(need - 1, (131_072, pool));
        assert!(
            matches!(short, Err(LoadError::DoesNotFit { .. })),
            "{short:?}"
        );
        let whole = at(need, (131_072, 131_072));
        assert!(
            matches!(whole, Err(LoadError::DoesNotFit { .. })),
            "{whole:?}"
        );
    }

    /// Under a budget (adaptive mode) a dense model's Metal pool holds what its seats' contexts fill, up to
    /// [`super::BUDGET_TOKENS`], and beside a longer context as many; without one it takes its share of what is free.
    #[test]
    fn a_budget_caps_the_pool_at_its_seats() {
        let c = m8b();
        let plan = |budget: Option<u64>, seats: u32, context: u32| {
            let mut card = card(Backend::Metal, 16 << 30, DeviceProps::CAP_UNIFIED);
            card.budget = budget;
            fit(
                &card,
                12 << 30,
                &c,
                context,
                0.85,
                0,
                seats,
                false,
                false,
                false,
                0,
                0,
                DType::F16,
            )
            .unwrap()
        };
        let blocks = |tokens: u32| tokens / super::BLOCK_TOKENS as u32;
        for (seats, context, tokens) in [
            (1, 8192, 8192),
            (2, 8192, 16_384),
            (8, 8192, 32_768),
            (8, 32_768, 32_768),
            (1, 40_960, 40_960),
            (8, 40_960, 73_728),
        ] {
            // Less than the card has, as a budget is.
            let kv = plan(Some(6 << 30), seats, context).kv_blocks;
            assert_eq!(kv, blocks(tokens), "{seats} {context}");
        }
        assert!(plan(None, 8, 8192).kv_blocks > blocks(65_536));
    }

    /// A hybrid's KV block holds only its attention layers: a quarter of the layers, a quarter of
    /// the bytes, and four times the full contexts in the same memory.
    #[test]
    fn a_hybrid_block_holds_only_its_attention_layers() {
        let (dense, mut hybrid) = (m8b(), m8b());
        hybrid.kv_layers = dense.n_layers / 4;
        let card = card(Backend::Cuda, 8 << 30, 0);
        let plan = |c: &ModelConfig| {
            fit(
                &card,
                4 << 30,
                c,
                8192,
                0.85,
                0,
                1,
                false,
                false,
                false,
                0,
                0,
                DType::F16,
            )
        };
        let (d, h) = (plan(&dense).unwrap(), plan(&hybrid).unwrap());
        assert_eq!(h.kv_block_bytes * 4, d.kv_block_bytes);
        assert!(h.max_seqs_fit >= 4 * d.max_seqs_fit, "{h:?} against {d:?}");
    }

    /// On Metal the headroom keeps free at least what other processes hold of the GPU when that is
    /// more than a desktop holds, so a plan beside another GPU app is smaller (18 Dec, M5 Pro: m18
    /// beside Blender ended its device with `Insufficient Memory`). A desktop's own use (a browser
    /// open) and this process's allocations change nothing, and CUDA ignores it.
    #[test]
    fn metal_headroom_keeps_what_other_apps_hold() {
        let mut moe = m8b();
        moe.arch = larch_model::Arch::Qwen3Moe;
        let metal = card(Backend::Metal, 8 << 30, DeviceProps::CAP_UNIFIED);
        let cuda = card(Backend::Cuda, 8 << 30, 0);
        let tuned = (8 << 30) / 25;
        GPU_IN_USE.set(100 << 20);
        assert_eq!(super::headroom(&metal, &moe, true), tuned);
        // A desktop with a browser: more than the tuned headroom, still under DESKTOP_GPU.
        GPU_IN_USE.set(966 << 20);
        assert_eq!(super::headroom(&metal, &moe, true), tuned);
        GPU_IN_USE.set(2 << 30);
        assert_eq!(super::headroom(&metal, &moe, true), 2 << 30);
        assert_eq!(super::headroom(&metal, &moe, false), 2 << 30);
        assert_eq!(super::headroom(&cuda, &moe, true), 512 << 20);
        // Above a desktop's but under a dense or unmapped MoE's tuned headroom: the tuned one.
        GPU_IN_USE.set(1100 << 20);
        assert_eq!(super::headroom(&metal, &moe, false), (8 << 30) / 20 * 3);
        // This process's own allocations (the app's window) are not another app's.
        let mut own = metal.clone();
        own.vram_free -= 1 << 30;
        GPU_IN_USE.set(2 << 30);
        assert_eq!(super::headroom(&own, &moe, true), tuned);
        GPU_IN_USE.set(3 << 30);
        assert_eq!(super::headroom(&own, &moe, true), 2 << 30);
        // What a memory budget leaves them counts towards it. Near all of the memory it leaves too little,
        // and a dense model then needs the rest of its fifth, as without a budget.
        let dense = m8b();
        let under = |budget: u64, c| {
            let mut p = metal.clone();
            p.budget = Some(budget << 20);
            super::headroom(&p, c, true)
        };
        assert_eq!([under(5 << 10, &moe), under(5 << 10, &dense)], [tuned; 2]);
        assert_eq!(under(7680, &moe), (3 << 30) - (512 << 20));
        GPU_IN_USE.set(0);
        assert_eq!([under(5 << 10, &dense), under(7680, &moe)], [tuned; 2]);
        assert_eq!(under(7680, &dense), (8 << 30) / 5 - (512 << 20));
        // With the whole GPU for a budget, a desktop's own use counts too: the tuned least is under it.
        GPU_IN_USE.set(966 << 20);
        assert_eq!(under(8 << 10, &moe), 966 << 20);
        // The weights get that much less room, as the plan beside the other app must.
        let room = || super::weights_room(&metal, &moe, (4096, 0.85, 1), 0, true, DType::F16);
        GPU_IN_USE.set(0);
        let quiet = room();
        GPU_IN_USE.set(2 << 30);
        assert_eq!(quiet - room(), (2 << 30) - tuned);
        // An estimate plans with the reading it brings, and leaves the loads' own as it was.
        let brought = super::with_others(3 << 30, || super::headroom(&metal, &moe, true));
        assert_eq!((brought, super::others_now(&metal)), (3 << 30, 2 << 30));
        assert_eq!(super::headroom(&metal, &moe, true), 2 << 30);
        GPU_IN_USE.set(0);
    }

    /// A load right after another Larch closed waits for the driver to take its memory back, and
    /// plans on what is left; beside an app that keeps its memory it waits a second, on a quiet
    /// machine not at all, and on one whose use never settles ten seconds.
    #[test]
    fn a_plan_waits_for_a_closed_apps_gpu_memory() {
        let settled = |readings: &[u64]| {
            let pauses = std::cell::Cell::new(0);
            let read = || readings[pauses.get().min(readings.len() - 1)] << 20;
            let held = super::settled(read, || pauses.set(pauses.get() + 1));
            (held >> 20, pauses.get())
        };
        assert_eq!(settled(&[700]), (700, 0));
        assert_eq!(settled(&[17_000, 17_000, 9_000, 4_000, 690]), (690, 4));
        assert_eq!(settled(&[2_300]), (2_300, 4));
        // The app that stays keeps its share after the one that closed is gone.
        assert_eq!(settled(&[19_000, 6_000, 2_300]), (2_300, 6));
        let falling: Vec<u64> = (0..100).map(|i| 17_000 - i).collect();
        assert_eq!(settled(&falling), (17_000 - 40, 40));
    }

    /// Any MoE on a unified GPU (Qwen 3 or Qwen 3.5) leaves 15 % to the OS, 4 % on Metal when its
    /// weights are the mapped file; a dense model or the CPU reference a fifth.
    #[test]
    fn a_unified_moe_leaves_less_headroom() {
        let (mut moe, dense) = (m8b(), m8b());
        moe.arch = larch_model::Arch::Qwen3Moe;
        let metal = card(Backend::Metal, 8 << 30, DeviceProps::CAP_UNIFIED);
        assert_eq!(super::headroom(&metal, &moe, false), (8 << 30) / 20 * 3);
        assert_eq!(super::headroom(&metal, &dense, false), (8 << 30) / 5);
        assert_eq!(super::headroom(&metal, &moe, true), (8 << 30) / 25);
        assert_eq!(super::headroom(&metal, &dense, true), (8 << 30) / 5);
        let mut hybrid = moe.clone();
        hybrid.arch = larch_model::Arch::Qwen35Moe;
        assert_eq!(super::headroom(&metal, &hybrid, false), (8 << 30) / 20 * 3);
        hybrid.arch = larch_model::Arch::Qwen35;
        assert_eq!(super::headroom(&metal, &hybrid, false), (8 << 30) / 5);
        assert_eq!(
            super::headroom(&card(Backend::Cpu, 8 << 30, 0), &moe, false),
            (8 << 30) / 5
        );
        assert_eq!(
            super::headroom(&card(Backend::Cuda, 8 << 30, 0), &moe, true),
            512 << 20
        );
        hybrid.arch = larch_model::Arch::Qwen35Moe;
        assert_eq!(
            super::headroom(&card(Backend::Cuda, 8 << 30, 0), &hybrid, false),
            112 << 20
        );
        assert_eq!(
            super::headroom(&card(Backend::Hip, 8 << 30, 0), &hybrid, false),
            512 << 20
        );
        assert_eq!(
            super::headroom(&card(Backend::Cuda, 8 << 30, 0), &dense, false),
            512 << 20
        );
    }

    /// The hybrid MoE target's layout: 40 layers, 10 of them attention with 2 KV heads of 256.
    fn m35b() -> ModelConfig {
        let mut c = m8b();
        (
            c.arch,
            c.n_layers,
            c.kv_layers,
            c.n_kv_heads,
            c.head_dim,
            c.ctx_train,
        ) = (larch_model::Arch::Qwen35Moe, 40, 10, 2, 256, 262_144);
        c
    }

    /// The hybrid MoE target on the 5070 Ti before its load: the free memory, the weights, one
    /// layer's experts, and the loader's measured reserve at `slots` state slots (1,468,568,960 at
    /// 16 slots with 16 seats' graphs; a slot is 64,389,120).
    fn target(slots: u32) -> (DeviceProps, u64, Vec<u64>, u64) {
        let mut before = card(Backend::Cuda, 15_631_122_432, 0);
        before.vram_total = 17_066_033_152;
        let reserve = 1_468_568_960
            - u64::from(16 - slots) * 64_389_120
            - graph_reserve(Backend::Cuda, 16, 0)
            + graph_reserve(Backend::Cuda, slots, 0);
        (before, 16_209_005_056, vec![381_681_664; 40], reserve)
    }

    /// The target plan at max_context 2304, with the check's swing and the KV floor for its slots:
    /// the fewest host layers at one state slot (4, where 8 slots took 6), then the most slots
    /// those layers leave room for.
    #[test]
    fn the_target_plan_fills_its_slack_with_state_slots() {
        let c = m35b();
        let layers = |slots| {
            let (before, weights, experts, reserve) = target(slots);
            let reserve = reserve + crate::FREE_SWING;
            host_expert_layers(
                &before,
                weights,
                &experts,
                &c,
                2304,
                0.85,
                reserve,
                slots,
                DType::F16,
            )
        };
        assert_eq!((layers(1), layers(8)), (4, 6));
        assert_eq!(super::most_state_slots(8, 4, layers), 3);
        assert_eq!(super::most_state_slots(8, 5, layers), 7);
        assert_eq!(super::most_state_slots(8, 6, layers), 8);
        assert_eq!(super::most_state_slots(1, 4, layers), 1);
    }

    /// On Metal a hybrid keeps a slot past its floor only with an agent's history of KV beside it:
    /// the M5 24 GB's 19.06 GB free (q36, 15,458 MiB mapped, 85 MiB a slot, 370 MiB scratch) feeds
    /// 4 slots at max_context 32768, where the old floor of one context gave 8; 32 GB keeps 8.
    #[test]
    fn a_metal_hybrid_keeps_the_slots_its_pool_feeds() {
        let c = m35b();
        let (weights, slot, scratch) = (15_458u64 << 20, 85u64 << 20, 370u64 << 20);
        let experts = vec![381_681_664; 40];
        let slots = |free: u64, agents: bool| {
            let before = card(Backend::Metal, free, DeviceProps::CAP_UNIFIED);
            super::most_state_slots(8, 0, |s| {
                let ctx = match agents {
                    true => super::seat_context(&before, true, 32_768, 32_768, s, 1),
                    false => 32_768,
                };
                let reserve = scratch + u64::from(s) * slot;
                host_expert_layers(
                    &before,
                    weights,
                    &experts,
                    &c,
                    ctx,
                    0.95,
                    reserve,
                    s,
                    DType::F16,
                )
            })
        };
        assert_eq!(slots(19_060_000_000, false), 8);
        assert_eq!(slots(19_060_000_000, true), 4);
        assert_eq!(slots(25_000_000_000, true), 8);
        // The floor's slots are never priced past max_context, and CUDA keeps its own floor.
        let metal = card(Backend::Metal, 1 << 30, DeviceProps::CAP_UNIFIED);
        assert_eq!(
            super::seat_context(&metal, true, 32_768, 32_768, 4, 4),
            32_768
        );
        assert_eq!(
            super::seat_context(&metal, false, 32_768, 32_768, 8, 1),
            32_768
        );
        let cuda = card(Backend::Cuda, 1 << 30, 0);
        assert_eq!(super::seat_context(&cuda, true, 2304, 2304, 8, 1), 2304);
        // A live grow stops at the slots the pool feeds.
        assert_eq!(super::fed_slots(Backend::Metal, 3_149, 32_768), 3);
        assert_eq!(super::fed_slots(Backend::Metal, 100, 32_768), 1);
        assert_eq!(super::fed_slots(Backend::Cuda, 100, 32_768), u32::MAX);
        // A seat never holds more than one context: at 4096 a slot is fed by 256 blocks.
        assert_eq!(super::fed_slots(Backend::Metal, 3_149, 4_096), 12);
        assert_eq!(super::fed_slots(Backend::Metal, 1_024, 4_096), 4);
        assert_eq!(
            super::seat_context(&metal, true, 4_096, 4_096, 4, 1),
            16_384
        );
        assert_eq!(
            super::seat_context(&metal, true, 32_768, 32_768, 4, 1),
            65_536
        );
        // An automatic target of four slots (priced from one slot, not from its floor of four) keeps
        // four 8K histories' KV, where a hand-set floor of four keeps one context's.
        assert_eq!(
            super::seat_context(&metal, true, 8_192, 8_192, 4, 1),
            32_768
        );
        assert_eq!(super::seat_context(&metal, true, 8_192, 8_192, 4, 4), 8_192);
        // A load whose context can grow past the one it plans keeps the full price.
        assert_eq!(
            super::seat_context(&metal, true, 4_096, u32::MAX, 4, 1),
            65_536
        );
    }

    /// The load's KV floor and the live grow price a seat in the same whole blocks: the pool a
    /// plan of `s` seats asks for feeds exactly `s` of them, at a context that is not a multiple
    /// of a block too (4,100 tokens: 8 seats need 2,056 blocks, not 2,050).
    #[test]
    fn a_planned_pool_feeds_the_seats_it_was_priced_for() {
        let metal = card(Backend::Metal, 1 << 30, DeviceProps::CAP_UNIFIED);
        let block = crate::sched::BLOCK_TOKENS as u32;
        for window in [
            4_096,
            4_100,
            5_000,
            8_192,
            8_193,
            16_383,
            16_384,
            20_000,
            u32::MAX,
        ] {
            let max_context = window.min(65_536);
            for s in 2..=8 {
                let blocks =
                    super::seat_context(&metal, true, max_context, window, s, 1).div_ceil(block);
                let fed = super::fed_slots(Backend::Metal, u64::from(blocks), window);
                assert!(
                    fed >= s,
                    "{s} seats at {window}: {blocks} blocks feed {fed}"
                );
                let one_short = super::fed_slots(Backend::Metal, u64::from(blocks - 1), window);
                assert!(
                    one_short < s || max_context > s * super::seat_blocks(window) * block,
                    "{s} seats at {window}: a block short still feeds {one_short}"
                );
            }
        }
        assert_eq!(
            super::seat_context(&metal, true, 4_100, 4_100, 8, 1),
            8 * 257 * 16
        );
        assert_eq!(super::fed_slots(Backend::Metal, 2_056, 4_100), 8);
        assert_eq!(super::fed_slots(Backend::Metal, 2_050, 4_100), 7);
    }

    /// A seat holds at most one context: on the M5 24 GB with the DFlash drafter's reserve beside
    /// q36 (7 Dec: the drafter load planned 2 slots at max_context 4096 when a slot was priced
    /// 16,384 tokens, and a 4-chat bench decoded at most 2 chats a step), max_context 4096 keeps
    /// at least 4 slots, and an agent's context keeps the old price.
    #[test]
    fn a_metal_hybrid_seat_is_priced_at_most_one_context() {
        let c = m35b();
        let (weights, slot, scratch) = (15_458u64 << 20, 85u64 << 20, 370u64 << 20);
        let drafter = 1_000u64 << 20;
        let experts = vec![381_681_664; 40];
        let before = card(Backend::Metal, 19_060_000_000, DeviceProps::CAP_UNIFIED);
        let slots = |max_context: u32| {
            super::most_state_slots(8, 0, |s| {
                let ctx = super::seat_context(&before, true, max_context, max_context, s, 1);
                let reserve = scratch + drafter + u64::from(s) * slot;
                host_expert_layers(
                    &before,
                    weights,
                    &experts,
                    &c,
                    ctx,
                    0.95,
                    reserve,
                    s,
                    DType::F16,
                )
            })
        };
        // The old price, 16,384 tokens a slot whatever the context, planned 2 here.
        assert_eq!(slots(16_384), 2);
        assert_eq!(slots(32_768), 2);
        assert!(slots(4_096) >= 4, "{}", slots(4_096));
    }

    /// The hybrid MoE target's KV floor at 2304 on the 5070 Ti: the measured per-chat peak for
    /// each seat the plan admits, one full context at least (the swing is the check's), where
    /// other arches and backends keep one full context and a longer context is not raised.
    #[test]
    fn the_hybrid_pool_floor_holds_the_measured_peak_a_seat() {
        let c = m35b();
        let (before, ..) = target(1);
        let blocks = |b: &DeviceProps, c: &ModelConfig, ctx, seats| {
            (super::pool_min(b, c, ctx, 0.85, seats, DType::F16) as f64 * f64::from(0.85f32)) as u64
                / super::kv_block_bytes(c, DType::F16)
        };
        assert_eq!(blocks(&before, &c, 2304, 1), 144);
        assert_eq!(blocks(&before, &c, 2304, 4), 300);
        assert_eq!(blocks(&before, &c, 2304, 8), 600);
        let mut dense = c.clone();
        dense.arch = larch_model::Arch::Qwen35;
        assert_eq!(blocks(&before, &dense, 2304, 8), 144);
        let metal = card(Backend::Metal, 8 << 30, DeviceProps::CAP_UNIFIED);
        assert_eq!(blocks(&metal, &c, 2304, 8), 144);
        assert_eq!(blocks(&before, &c, 16_384, 8), 1024);
    }

    /// The 5070 Ti W4@8 load whose free memory fell 150 MB after its weights: a hybrid's graphs
    /// come out of its other seats' peak blocks, never out of one full context, and the streaming
    /// pool still waits for every seat's peak.
    #[test]
    fn a_hybrids_graphs_come_before_its_other_seats_peaks() {
        let c = m35b();
        let before = card(Backend::Cuda, 15_631_122_432, DeviceProps::CAP_GRAPHS);
        let (ctx, scratch, seats, f16) = (2560, 69 << 20, 4, DType::F16);
        let (want, arena) = super::graph_need(&before, seats, true, false, 0);
        let head = super::headroom(&before, &c, false);
        let one = super::pool_min(&before, &c, ctx, 0.85, 1, f16);
        let all = super::pool_min(&before, &c, ctx, 0.85, seats, f16);
        assert!(want > 0 && one < all);
        let plan = |free, stream| {
            let (g, held, mapped) = (true, false, false);
            fit(
                &before, free, &c, ctx, 0.85, scratch, seats, g, held, mapped, stream, 0, f16,
            )
            .unwrap()
        };
        let free = head + scratch + one + arena + want;
        let p = plan(free, 0);
        assert_eq!((p.graph_bytes, p.graph_arena_bytes), (want, arena));
        assert!(
            u64::from(p.kv_blocks) >= u64::from(ctx).div_ceil(16),
            "{p:?}"
        );
        // A byte less and the graphs give way to the one full context.
        assert!(plan(free - 1, 0).graph_bytes < want);
        let pool = 32 << 20;
        assert_eq!(plan(free + pool, pool).stream_pool_bytes, 0);
        let peaks = head + scratch + all + arena + want;
        assert_eq!(plan(peaks + pool, pool).stream_pool_bytes, pool);
    }

    #[test]
    fn expert_residency_keeps_the_hottest_experts_within_the_budget() {
        let mut c = m8b();
        (c.n_layers, c.kv_layers, c.n_kv_heads) = (48, 48, 4);
        let (e, each) = (256usize, 360_000_000u64);
        let experts = vec![each; 48];
        let (weights, reserve, free) = (18_600_000_000u64, 1 << 30, 15_500_000_000u64);
        let m = MoeCfg {
            experts: e as u32,
            used: 8,
            ffn: 512,
        };
        let plan = |b: Backend, free: u64, counts: &[u64]| {
            let d = card(b, free, 0);
            expert_residency(
                &d,
                weights,
                &experts,
                counts,
                m,
                &c,
                8192,
                0.85,
                reserve,
                0,
                1,
                DType::F16,
            )
        };
        let room = free
            - (512 << 20)
            - super::pool_min(&card(Backend::Cuda, 0, 0), &c, 8192, 0.85, 1, DType::F16)
            - reserve;
        let fixed = weights - 48 * each + 3 * 256 * 48;
        let held = |r: &[Vec<u32>]| r.iter().map(|l| l.len() as u64).sum::<u64>() * (each / 256);
        // Skewed: expert x of every layer routed 256 - x times. Each layer keeps a prefix of its
        // hottest experts, the budget holds and less than one expert's bytes stay unused.
        let skew: Vec<u64> = (0..48 * e).map(|i| (e - i % e) as u64).collect();
        let r = plan(Backend::Cuda, free, &skew).unwrap();
        assert!(fixed + held(&r) <= room);
        assert!(room - fixed - held(&r) < each / 256);
        for l in &r {
            let mut l = l.clone();
            l.sort_unstable();
            assert_eq!(l, (0..l.len() as u32).collect::<Vec<_>>());
        }
        // Uniform (no histogram yet) or even: no split hosts fewer routes than whole layers do,
        // so whole layers decide.
        assert_eq!(plan(Backend::Cuda, free, &vec![0; 48 * e]), None);
        assert_eq!(plan(Backend::Cuda, free, &vec![7; 48 * e]), None);
        // A model that fits whole, one whose non-expert weights do not, and the CPU reference
        // place nothing per expert.
        assert_eq!(plan(Backend::Cuda, 40_000_000_000, &skew), None);
        assert_eq!(plan(Backend::Cuda, 1 << 30, &skew), None);
        assert_eq!(plan(Backend::Cpu, free, &skew), None);
    }

    /// The hybrid MoE target's split on its shipped histogram (bench/routes/m13.experts) and the 5070
    /// Ti's figures from a split load's plan line (27 Nov): 15,631,122,432 B free before the load,
    /// 15,890,541,056 B of weights, 381,681,664 B of experts a layer, 577,490,095 B of reserve and
    /// charge at 4 state slots and 2560 tokens. A cap of 8 splits exactly 8 layers within the budget
    /// and leaves under 0.5 % of routed pairs on the host; a uniform histogram keeps whole layers; the
    /// cost picks a cap between 6 and 20 for this test's figures; a thin tail (3 experts' bytes past
    /// the room) splits one layer and keeps every other whole. Prints the table the cost reads.
    #[test]
    fn a_capped_split_hosts_the_coldest_experts_of_few_layers() {
        let c = m35b();
        let (before, _, experts, _) = target(4);
        let (weights, reserve) = (15_890_541_056u64, 577_490_095);
        let m = MoeCfg {
            experts: 256,
            used: 8,
            ffn: 512,
        };
        let routes = include_bytes!("../../../bench/routes/m13.experts");
        let h = larch_model::Histogram::parse(routes, 17_117_951_808, 40, 256).unwrap();
        let left = resident_budget(
            &before,
            weights,
            &experts,
            &c,
            2560,
            0.85,
            reserve,
            4,
            DType::F16,
        )
        .unwrap();
        let split = |r: &[Vec<u32>]| r.iter().filter(|l| l.len() < 256).count();
        let on_host = |r: &[Vec<u32>]| r.iter().map(|l| 256 - l.len()).sum::<usize>();
        let share = |r: &[Vec<u32>]| super::cold_pairs(r, &h.counts, m) / 320.0;
        let each = experts[0] / 256;
        eprintln!("cap,split,experts on host,host share %,cold pairs a step at 1,4,8 rows");
        for n in [6, 8, 10, 12, 16, 20, 40] {
            let r = capped_split(&experts, &h.counts, 256, left, n).unwrap();
            let cp = super::cold_pairs(&r, &h.counts, m);
            eprintln!(
                "{n},{},{},{:.3},{:.2},{:.2},{:.2}",
                split(&r),
                on_host(&r),
                100.0 * share(&r),
                cp,
                4.0 * cp,
                8.0 * cp
            );
        }
        let r = capped_split(&experts, &h.counts, 256, left, 8).unwrap();
        assert_eq!(split(&r), 8);
        let held: u64 = r.iter().map(|l| l.len() as u64 * each).sum();
        assert!(held <= left, "{held} > {left}");
        assert!(share(&r) < 0.005, "{}", share(&r));
        // No histogram, or an even one, keeps whole layers.
        assert_eq!(
            capped_split(&experts, &vec![5; 40 * 256], 256, left, 8),
            None
        );
        assert_eq!(
            cheapest_split(&experts, &vec![0; 40 * 256], m, left, 4, [60.0, 150.0]),
            None
        );
        // 60 us a split layer and 150 us a cold pair at 4 rows.
        let r = cheapest_split(&experts, &h.counts, m, left, 4, [60.0, 150.0]).unwrap();
        assert!((6..=20).contains(&split(&r)), "{}", split(&r));
        // A thin tail: one layer's 3 coldest experts on the host, the rest whole on the device.
        let thin = experts.iter().sum::<u64>() - 3 * each;
        let r = cheapest_split(&experts, &h.counts, m, thin, 4, [60.0, 150.0]).unwrap();
        assert_eq!((split(&r), on_host(&r)), (1, 3));
    }

    /// What a per-expert load allocates past the plan's reserve is charged, so the check after the
    /// load passes its own plan, whatever slack (under one expert's bytes) the plan leaves.
    #[test]
    fn the_check_after_a_per_expert_load_passes_its_own_plan() {
        let mut c = m8b();
        (c.n_layers, c.kv_layers, c.n_kv_heads) = (48, 48, 4);
        let (e, each) = (256u64, 360_000_000u64);
        let experts = vec![each; 48];
        let (weights, reserve) = (18_600_000_000u64, 1u64 << 30);
        // CUDA's 64 + 1024 rows of 8 experts a layer, in i32.
        let (log, tensors) = (4 * 48 * 1088 * 8, 48 * 12 + 2);
        let skew: Vec<u64> = (0..48 * e).map(|i| e - i % e).collect();
        // The copy stream's cuBLAS workspace on sm_120.
        for (dynamic, stream) in [(false, 0), (true, 32u64 << 20)] {
            for step in 0..8 {
                let mut d = card(Backend::Cuda, 15_500_000_000 + step * (each / e) / 8, 0);
                d.arch_code = 120;
                let charge = super::expert_cache_bytes(&d, log, tensors, dynamic);
                let m = MoeCfg {
                    experts: e as u32,
                    used: 8,
                    ffn: 512,
                };
                let r = expert_residency(
                    &d,
                    weights,
                    &experts,
                    &skew,
                    m,
                    &c,
                    8192,
                    0.85,
                    reserve,
                    charge,
                    1,
                    DType::F16,
                )
                .unwrap();
                let held = r.iter().map(|l| l.len() as u64).sum::<u64>() * (each / e);
                // The load: the weights without their experts with the tensors' alignment gaps and
                // the upload's page-rounded end, the slot tables, then the reserve, log and stream.
                let gaps = tensors * 31 + (16 << 10);
                let taken = weights - 48 * each + gaps + 3 * 256 * 48 + held;
                let free = d.vram_free - taken - reserve - log - stream;
                let need = super::serving_need(&d, &c, 8192, 0.85, 0, false, 1, DType::F16);
                assert!(free >= need, "{dynamic} {step}: {free} < {need}");
            }
        }
    }

    /// The cache's own costs count only once a split is planned: a model that fits whole by less
    /// than them stays whole, as whole-layer placement keeps it.
    #[test]
    fn a_model_that_fits_whole_by_a_little_is_not_split() {
        let mut c = m8b();
        (c.n_layers, c.kv_layers, c.n_kv_heads) = (48, 48, 4);
        let (weights, reserve, charge) = (18_600_000_000u64, 1u64 << 30, 32u64 << 20);
        let experts = vec![360_000_000u64; 48];
        let counts = vec![0; 48 * 256];
        // Exactly the free memory whole placement needs, mapped.
        let headroom = super::headroom(&card(Backend::Cuda, 0, 0), &c, true);
        let free = weights
            + headroom
            + super::pool_min(&card(Backend::Cuda, 0, 0), &c, 8192, 0.85, 1, DType::F16)
            + reserve;
        let d = card(Backend::Cuda, free, 0);
        assert_eq!(
            host_expert_layers(
                &d,
                weights,
                &experts,
                &c,
                8192,
                0.85,
                reserve,
                1,
                DType::F16
            ),
            0
        );
        let m = MoeCfg {
            experts: 256,
            used: 8,
            ffn: 512,
        };
        let plan = expert_residency(
            &d,
            weights,
            &experts,
            &counts,
            m,
            &c,
            8192,
            0.85,
            reserve,
            charge,
            1,
            DType::F16,
        );
        assert_eq!(plan, None);
    }

    /// The streaming pool costs host layers only where the plan already moves some: resident
    /// stays resident, a plan short by a byte moves the layer that covers the pool too, and a pool
    /// no count of layers covers leaves the plan as it was.
    #[test]
    fn the_stream_pool_costs_layers_only_past_resident() {
        const LAYER: u64 = 360_000_000;
        const POOL: u64 = 200_000_000;
        let mut c = m8b();
        (c.n_layers, c.kv_layers, c.n_kv_heads) = (48, 48, 4);
        let experts = vec![LAYER; 48];
        let weights = 18_600_000_000;
        let reserve = 1 << 30;
        let plan = |free: u64, pool: u64| {
            let d = card(Backend::Cuda, free, 0);
            host_expert_layers_with_pool(
                &d,
                weights,
                &experts,
                &c,
                8192,
                0.85,
                reserve,
                1,
                pool,
                DType::F16,
            )
        };
        let resident = weights
            + super::DISCRETE_HEADROOM
            + super::pool_min(&card(Backend::Cuda, 0, 0), &c, 8192, 0.85, 1, DType::F16)
            + reserve;
        assert_eq!(plan(resident, 0), 0);
        assert_eq!(plan(resident, POOL), 0, "resident: no pool");
        // A layer short of resident moves one layer, and a pool under a layer takes a second;
        // with room for the pool beside the one layer, it stays at one.
        let short = resident - LAYER;
        assert_eq!(plan(short, 0), 1);
        assert_eq!(plan(short, POOL), 2, "the pool's layer");
        assert_eq!(plan(short + POOL, POOL), 1, "room for the pool");
        // A pool past every layer's experts reserves nothing.
        assert_eq!(plan(short, LAYER * 50), 1);
    }

    /// The documents plan on the large MoE fixture: a roomy card holds the model's whole context less
    /// the answer's room, a tight one a shorter document, and one with no room none; the context a
    /// document asks for rounds up to a step and stops at the model's.
    #[test]
    fn the_documents_plan_holds_the_context_less_the_answers_room() {
        use super::{document_context, document_fit};
        let mut c = m8b();
        (c.n_layers, c.kv_layers, c.n_kv_heads) = (48, 48, 4);
        let experts = vec![360_000_000u64; 48];
        let weights = 18_600_000_000;
        let plan = |free: u64, tokens: u32| {
            let d = card(Backend::Cuda, free, 0);
            document_fit(
                &d,
                weights,
                &experts,
                &c,
                |_, _| 1 << 30,
                0,
                8,
                None,
                tokens,
                DType::F16,
            )
        };
        // 131,072 tokens of context, 16,384 of them a turn's: the longest document.
        let roomy = plan(80 << 30, 100_000);
        assert_eq!(
            (roomy.fits, roomy.max_tokens),
            (true, 131_072 - crate::TURN_ROOM)
        );
        assert!(plan(80 << 30, roomy.max_tokens).fits);
        assert!(!plan(80 << 30, roomy.max_tokens + 1).fits);
        // 15.5 GB free holds the experts' rest and a shorter pool: fewer tokens, and every
        // document up to them fits while the next does not.
        let tight = plan(15_500_000_000, 1);
        assert!(tight.fits && tight.max_tokens > 0 && tight.max_tokens < roomy.max_tokens);
        assert!(plan(15_500_000_000, tight.max_tokens).fits);
        assert!(!plan(15_500_000_000, tight.max_tokens + 1).fits);
        assert!(tight.host_layers >= roomy.host_layers);
        let none = plan(1 << 30, 1);
        assert_eq!((none.fits, none.max_tokens), (false, 0));
        // Rounded up to a step with a turn's room; the model's context is the top.
        assert_eq!(document_context(1, &c), 32_768);
        assert_eq!(document_context(16_384, &c), 32_768);
        assert_eq!(document_context(16_385, &c), 49_152);
        assert_eq!(document_context(126_976, &c), 131_072);
        assert_eq!(document_context(u32::MAX - 16_384, &c), 131_072);
        c.ctx_train = 40_960;
        assert_eq!(document_context(126_976, &c), 40_960);
        // A model trained past 131,072 still stops there: no documents run has gone further.
        c.ctx_train = 262_144;
        assert_eq!(document_context(u32::MAX - 16_384, &c), 131_072);
    }

    /// A context left to the load grows to the model's own, but on CUDA and HIP to 32,768 at most.
    #[test]
    fn a_grown_context_stops_at_32k_on_cuda_and_hip() {
        use super::grown_context;
        let mut c = m8b();
        c.ctx_train = 262_144;
        for (backend, want) in [
            (Backend::Cuda, 32_768),
            (Backend::Hip, 32_768),
            (Backend::Metal, 262_144),
            (Backend::Cpu, 262_144),
        ] {
            assert_eq!(grown_context(&c, backend, false), want, "{backend:?}");
            assert_eq!(
                grown_context(&c, backend, true),
                32_768,
                "{backend:?}, budgeted"
            );
        }
        c.ctx_train = 16_384;
        assert_eq!(grown_context(&c, Backend::Cuda, false), 16_384);
        assert_eq!(grown_context(&c, Backend::Metal, true), 16_384);
    }

    /// Where a Mac's GPU holds less than the routed experts no load goes past 32,768 tokens, whoever asked: m18 (40
    /// layers, 14.8 GB of experts) on a 16 GB Mac, not on a 24 GB one, nor a dense model, nor on another backend.
    #[test]
    fn a_context_stops_at_32k_where_the_gpu_cannot_hold_the_experts() {
        let most = |backend, total, experts: &[u64]| {
            let mut p = card(backend, total, 0);
            p.vram_total = total;
            super::most_context(&p, experts)
        };
        let m18 = [368_900_000; 40];
        assert_eq!(most(Backend::Metal, 11_453_246_122, &m18), 32_768);
        assert_eq!(most(Backend::Metal, 19_069_665_280, &m18), u32::MAX);
        assert_eq!(most(Backend::Metal, 11_453_246_122, &[]), u32::MAX);
        assert_eq!(most(Backend::Cuda, 11_453_246_122, &m18), u32::MAX);
    }

    /// Where host experts prefill on the CPU, a document the plan could only hold with more host
    /// layers than the load outside it does not fit: the longest is what those layers hold, and a
    /// card that needs host layers for any document holds none at a cap of 0. A roomy card is not
    /// changed by the cap.
    #[test]
    fn a_cpu_prefill_plan_moves_no_more_experts_than_the_load_outside_it() {
        use super::document_fit;
        let mut c = m8b();
        (c.n_layers, c.kv_layers, c.n_kv_heads) = (48, 48, 4);
        let experts = vec![360_000_000u64; 48];
        let plan = |free: u64, most: Option<u32>, tokens: u32| {
            let d = card(Backend::Cuda, free, 0);
            document_fit(
                &d,
                18_600_000_000,
                &experts,
                &c,
                |_, _| 1 << 30,
                0,
                8,
                most,
                tokens,
                DType::F16,
            )
        };
        let roomy = plan(80 << 30, None, 100_000);
        assert_eq!(plan(80 << 30, Some(0), 100_000), roomy);
        let tight = plan(15_500_000_000, None, 1);
        assert!(tight.fits && tight.host_layers > 0);
        let none = plan(15_500_000_000, Some(0), 1);
        assert_eq!((none.fits, none.max_tokens), (false, 0));
        // The shortest document's layers hold a shorter longest document than no cap does.
        let held = plan(15_500_000_000, Some(tight.host_layers), 1);
        assert!(held.fits && held.host_layers <= tight.host_layers);
        assert!(held.max_tokens < tight.max_tokens);
        assert!(!plan(15_500_000_000, Some(tight.host_layers), tight.max_tokens).fits);
    }

    /// The documents plan seats as many as the device holds beside the document without moving more
    /// experts to the host than two seats do, up to the load's own cap; a tight card keeps two.
    #[test]
    fn the_documents_plan_seats_more_where_the_device_has_room() {
        let mut c = m8b();
        (c.n_layers, c.kv_layers, c.n_kv_heads) = (48, 48, 4);
        let experts = vec![360_000_000u64; 48];
        let plan = |free: u64, cap: u32| {
            let d = card(Backend::Cuda, free, 0);
            // Each seat's buffers cost a quarter of a gigabyte.
            let reserve = |_, seats| (1u64 << 30) + u64::from(seats) * (1 << 28);
            super::document_fit(
                &d,
                18_600_000_000,
                &experts,
                &c,
                reserve,
                0,
                cap,
                None,
                100_000,
                DType::F16,
            )
        };
        let roomy = plan(80 << 30, 8);
        assert_eq!((roomy.fits, roomy.seats), (true, 8));
        assert_eq!(plan(80 << 30, 1).seats, 2, "never under the plan's two");
        let tight = plan(15_500_000_000, 8);
        assert!(!tight.fits || tight.seats < 8);
        assert!(tight.seats >= 2);
    }

    /// A documents plan that keeps experts on the host and counts on the streaming pool seats
    /// fewer than the many-chats plan, whose expert cache has no pool and would prefill the host
    /// experts on the CPU. One with every expert on the GPU keeps its seats.
    #[test]
    fn a_documents_plan_with_the_pool_stays_under_the_many_chats_seats() {
        let mut c = m8b();
        (c.n_layers, c.kv_layers, c.n_kv_heads) = (48, 48, 4);
        let experts = vec![360_000_000u64; 48];
        let plan = |gib: u64, pool: u64| {
            let d = card(Backend::Cuda, gib << 30, 0);
            let reserve = |_, _| 1u64 << 30;
            super::document_fit(
                &d,
                18_600_000_000,
                &experts,
                &c,
                reserve,
                pool,
                8,
                None,
                100_000,
                DType::F16,
            )
        };
        let (offloaded, resident) = (plan(16, 1 << 30), plan(80, 1 << 30));
        assert!(offloaded.host_layers > 0 && resident.host_layers == 0);
        assert_eq!(plan(16, 0).seats, 8);
        assert_eq!(offloaded.seats, crate::engine::MANY_SEATS - 1);
        assert_eq!(resident.seats, 8);
    }

    /// A large MoE fixture: 48 layers of 4 KV heads of 128, about 18.6 GB, 17.3 GB of it routed
    /// experts.
    #[test]
    fn host_experts_are_the_fewest_leading_layers_that_fit() {
        let mut c = m8b();
        (c.n_layers, c.kv_layers, c.n_kv_heads) = (48, 48, 4);
        let experts = vec![360_000_000u64; 48];
        let weights = 18_600_000_000;
        let reserve = 1 << 30;
        let plan = |b: Backend, free: u64| {
            host_expert_layers(
                &card(b, free, 0),
                weights,
                &experts,
                &c,
                8192,
                0.85,
                reserve,
                1,
                DType::F16,
            )
        };
        // A 16 GiB card with 15.5 GB free: the rest of the model fits once n layers move, not n - 1.
        let free = 15_500_000_000;
        let n = plan(Backend::Cuda, free) as usize;
        let room = free
            - (512 << 20)
            - super::pool_min(&card(Backend::Cuda, 0, 0), &c, 8192, 0.85, 1, DType::F16)
            - reserve;
        let left = |n: usize| weights - experts[..n].iter().sum::<u64>();
        assert!(n > 0 && left(n) <= room && left(n - 1) > room, "{n}");
        // Room for everything moves nothing; no room at all moves every layer.
        assert_eq!(plan(Backend::Cuda, 40_000_000_000), 0);
        assert_eq!(plan(Backend::Cuda, 1 << 30), 48);
        // On Metal the whole model maps the file and needs only the 4 % headroom; a byte past
        // that moves one layer, as the map wraps around it and keeps the 4 % (the 15 % of a copy
        // would move seven of these 360 MB layers here).
        let mut moe = c.clone();
        moe.arch = larch_model::Arch::Qwen35Moe;
        let m5 = |free| {
            let mut d = card(Backend::Metal, free, DeviceProps::CAP_UNIFIED);
            d.vram_total = 20_000_000_000;
            host_expert_layers(
                &d,
                weights,
                &experts,
                &moe,
                8192,
                0.85,
                reserve,
                1,
                DType::F16,
            )
        };
        let fits = weights
            + 800_000_000
            + super::pool_min(
                &card(Backend::Metal, 0, DeviceProps::CAP_UNIFIED),
                &moe,
                8192,
                0.85,
                1,
                DType::F16,
            )
            + reserve;
        assert_eq!(m5(fits), 0);
        assert_eq!(m5(fits - 1), 1);
        assert_eq!(m5(fits - 360_000_000), 1);
        assert_eq!(m5(fits - 360_000_001), 2);
        // The CPU reference holds it all in host memory already.
        assert_eq!(plan(Backend::Cpu, 1 << 30), 0);
        // A longer context's pool leaves less room, so more layers move; past the model's own
        // context, the plan clamps as the fit does.
        let at = |ctx: u32| {
            host_expert_layers(
                &card(Backend::Cuda, free, 0),
                weights,
                &experts,
                &c,
                ctx,
                0.85,
                reserve,
                1,
                DType::F16,
            )
        };
        assert!(
            at(c.ctx_train) > at(8192),
            "{} {}",
            at(c.ctx_train),
            at(8192)
        );
        assert_eq!(at(u32::MAX), at(c.ctx_train));
        // A dense model has no experts to move.
        assert_eq!(
            host_expert_layers(
                &card(Backend::Cuda, 1 << 30, 0),
                weights,
                &[],
                &c,
                8192,
                0.85,
                0,
                1,
                DType::F16
            ),
            0
        );
    }

    /// A guessing load reserves its check slots beside the buckets on CUDA; a plain load, or
    /// another backend, keeps its reserve.
    #[test]
    fn a_guessing_load_reserves_check_slots_on_cuda_only() {
        assert_eq!(
            graph_reserve(Backend::Cuda, 8, 5),
            graph_reserve(Backend::Cuda, 8, 0) + 5 * GRAPH_BYTES
        );
        for b in [Backend::Hip, Backend::Metal] {
            assert_eq!(graph_reserve(b, 8, 5), graph_reserve(b, 8, 0));
        }
    }

    /// A one-seat load's quota is its one bucket's slot, short of the one-row capture an expert
    /// model with no host layer measured (6,291,456 bytes, one piece): that plan's quota holds it
    /// whenever the room does; a room short of it, or a plan with host layers, keeps its slots.
    #[test]
    fn a_one_seat_quota_holds_the_measured_one_row_capture() {
        let before = card(Backend::Cuda, 7_600_000_000, DeviceProps::CAP_GRAPHS);
        let eager = (512 << 20) + (34 << 20) + 1_263_225_640;
        let mut moe = m8b();
        moe.arch = larch_model::Arch::Qwen3Moe;
        let quota = |room, mapped| {
            let free = eager + (64 << 20) + room;
            let p = fit(
                &before,
                free,
                &moe,
                8192,
                0.85,
                34 << 20,
                1,
                true,
                false,
                mapped,
                0,
                0,
                DType::F16,
            );
            p.unwrap().graph_bytes
        };
        assert!(quota(64 << 20, true) >= 6_291_456);
        assert!(quota(super::ONE_ROW_GRAPH_BYTES, true) >= 6_291_456);
        assert_eq!(quota(GRAPH_BYTES, true), GRAPH_BYTES);
        assert_eq!(quota(64 << 20, false), GRAPH_BYTES);
    }

    #[test]
    fn exact_cuda_graph_reserve_counts_only_reachable_buckets() {
        for (max_seqs, powers, cuda) in [
            (1, 1, 1),
            (8, 4, 4),
            (9, 5, 5),
            (15, 5, 11),
            (16, 5, 12),
            (17, 6, 13),
            (31, 6, 27),
            (32, 6, 28),
            // 33 to 63 rows pad to the 64 bucket.
            (33, 7, 29),
            (63, 7, 29),
            (64, 7, 29),
        ] {
            assert_eq!(
                graph_reserve(Backend::Cuda, max_seqs, 0),
                cuda * GRAPH_BYTES
            );
            for backend in [Backend::Cpu, Backend::Metal, Backend::Hip] {
                assert_eq!(graph_reserve(backend, max_seqs, 0), powers * GRAPH_BYTES);
            }
        }
    }

    #[test]
    fn graph_reserve_changes_only_cuda_with_graph_support() {
        let c = m8b();
        for backend in [Backend::Cuda, Backend::Hip, Backend::Metal, Backend::Cpu] {
            for capable in [false, true] {
                let d = card(
                    backend,
                    7_600_000_000,
                    if capable { DeviceProps::CAP_GRAPHS } else { 0 },
                );
                let p = fit(
                    &d,
                    d.vram_free,
                    &c,
                    8192,
                    0.85,
                    34 << 20,
                    16,
                    true,
                    false,
                    false,
                    0,
                    0,
                    DType::F16,
                )
                .unwrap();
                let expected = if !capable {
                    0
                } else if backend == Backend::Cuda {
                    12
                } else {
                    5
                };
                assert_eq!(
                    p.graph_bytes,
                    expected * GRAPH_BYTES
                        + mixed_reserve(&d, larch_kernels::routes().mixed_graphs)
                );
            }
        }
    }

    #[test]
    fn mixed_reserve_is_four_estimated_slots_only_for_opted_in_cuda_graphs() {
        for backend in [Backend::Cpu, Backend::Hip, Backend::Metal, Backend::Cuda] {
            for capable in [false, true] {
                let d = card(
                    backend,
                    7_600_000_000,
                    if capable { DeviceProps::CAP_GRAPHS } else { 0 },
                );
                assert_eq!(super::mixed_reserve(&d, false), 0);
                assert_eq!(
                    super::mixed_reserve(&d, true),
                    if backend == Backend::Cuda && capable {
                        4 * GRAPH_BYTES
                    } else {
                        0
                    }
                );
            }
        }
    }

    #[test]
    fn arena_reserve_requires_cuda_or_hip_graph_capability() {
        for backend in [Backend::Cpu, Backend::Hip, Backend::Metal, Backend::Cuda] {
            for capable in [false, true] {
                let d = card(
                    backend,
                    7_600_000_000,
                    if capable { DeviceProps::CAP_GRAPHS } else { 0 },
                );
                assert_eq!(
                    graph_arena_reserve(&d),
                    if capable && matches!(backend, Backend::Cuda | Backend::Hip) {
                        64 << 20
                    } else {
                        0
                    }
                );
            }
        }
    }

    #[test]
    fn lazy_graph_arena_is_budgeted_once_beside_metadata() {
        let before = card(Backend::Cuda, 7_600_000_000, DeviceProps::CAP_GRAPHS);
        let p = fit(
            &before,
            before.vram_free,
            &m8b(),
            8192,
            0.85,
            34 << 20,
            16,
            true,
            false,
            false,
            0,
            0,
            DType::F16,
        )
        .unwrap();
        let metadata = graph_reserve(Backend::Cuda, 16, 0)
            + mixed_reserve(&before, larch_kernels::routes().mixed_graphs);
        let available = before.vram_free - (512 << 20) - (34 << 20) - metadata - (64 << 20);
        let expected = (available as f64 * f64::from(0.85_f32)) as u64 / p.kv_block_bytes;
        assert_eq!(u64::from(p.kv_blocks), expected);
    }

    /// Q8_0 pages are 34 bytes a 32 values: the 8B row's 128 KiB a token of f16 is 68 KiB. On Metal
    /// under LARCH_METAL_ATTN_NAX_Q8=0 the fit also charges one f16 layer a block (the prefill's
    /// decoded layer), so the same free memory holds f16 / charge as many blocks, and that fraction of
    /// the f16 pool's share holds the same blocks (an A/B at a fixed block count).
    #[test]
    fn q8_0_pages_price_a_block_by_their_bytes() {
        let c = m8b();
        let (f16, q8) = (
            super::kv_block_bytes(&c, DType::F16),
            super::kv_block_bytes(&c, DType::Q8_0),
        );
        assert_eq!((f16, q8), (16 * (128 << 10), 16 * (68 << 10)));
        let before = card(Backend::Metal, 24 << 30, DeviceProps::CAP_UNIFIED);
        let plan = |kv, fraction| {
            let free = before.vram_free - 5_027_783_488;
            fit(
                &before,
                free,
                &c,
                8192,
                fraction,
                34 << 20,
                4,
                false,
                false,
                true,
                0,
                0,
                kv,
            )
            .unwrap()
        };
        // Under LARCH_METAL_ATTN_NAX_Q8=0 Metal also charges each block one layer of f16 K and V, its
        // prefill's decoded layer; by default the prefill reads the Q8_0 pages in place and keeps none.
        assert_eq!(
            super::kv_block_charge_with(Backend::Metal, &c, DType::Q8_0, false),
            q8 + f16 / u64::from(c.kv_layers)
        );
        assert_eq!(
            super::kv_block_charge_with(Backend::Metal, &c, DType::Q8_0, true),
            q8
        );
        // The plans below price blocks as this process's switch does.
        let charge = super::kv_block_charge(Backend::Metal, &c, DType::Q8_0);
        let (a, b) = (plan(DType::F16, 0.85), plan(DType::Q8_0, 0.85));
        assert_eq!(b.kv_block_bytes, q8);
        assert!(u64::from(b.kv_blocks) * charge / f16 <= u64::from(a.kv_blocks) + 1);
        assert!(u64::from(b.kv_blocks) * charge / f16 + 1 >= u64::from(a.kv_blocks));
        let same = plan(DType::Q8_0, 0.85 * charge as f32 / f16 as f32);
        assert!(
            same.kv_blocks.abs_diff(a.kv_blocks) <= 1,
            "{} vs {}",
            same.kv_blocks,
            a.kv_blocks
        );
    }

    /// A held arena is outside `free` already (a reload after a capture): the refit keeps the same
    /// graph quota and gives the pool its share of the 64 MiB back instead of charging it twice.
    #[test]
    fn a_held_arena_is_not_charged_again() {
        let before = card(Backend::Cuda, 7_600_000_000, DeviceProps::CAP_GRAPHS);
        let free = before.vram_free - 4_920_739_232 - 300_000_000;
        let new = fit(
            &before,
            free,
            &m8b(),
            8192,
            0.85,
            34 << 20,
            16,
            true,
            false,
            false,
            0,
            0,
            DType::F16,
        )
        .unwrap();
        let held = fit(
            &before,
            free,
            &m8b(),
            8192,
            0.85,
            34 << 20,
            16,
            true,
            true,
            false,
            0,
            0,
            DType::F16,
        )
        .unwrap();
        assert_eq!(
            (new.graph_arena_bytes, held.graph_arena_bytes),
            (64 << 20, 0)
        );
        assert_eq!(held.graph_bytes, new.graph_bytes);
        let blocks = |arena: u64| {
            let rest = free - (512 << 20) - (34 << 20) - new.graph_bytes - arena;
            ((rest as f64 * f64::from(0.85_f32)) as u64 / new.kv_block_bytes) as u32
        };
        assert_eq!(
            (new.kv_blocks, held.kv_blocks),
            (blocks(64 << 20), blocks(0))
        );
        assert!(held.kv_blocks > new.kv_blocks);
    }

    #[test]
    fn a_borderline_fit_limits_graphs_instead_of_rejecting_context() {
        let before = card(Backend::Cuda, 7_600_000_000, DeviceProps::CAP_GRAPHS);
        // The eager budget (one full context, headroom, scratch) plus the arena and 5.5 slots.
        let free = (512 << 20) + (34 << 20) + 1_263_225_640 + (64 << 20) + 11 * GRAPH_BYTES / 2;
        let p = fit(
            &before,
            free,
            &m8b(),
            8192,
            0.85,
            34 << 20,
            16,
            true,
            false,
            false,
            0,
            0,
            DType::F16,
        )
        .unwrap();
        assert_eq!(p.graph_bytes, 5 * GRAPH_BYTES);
        assert_eq!(p.graph_arena_bytes, 64 << 20);
        assert!(p.kv_blocks >= 512 && p.max_seqs_fit == 1, "{p:?}");
        assert!(
            p.model_bytes
                + p.scratch_bytes
                + p.graph_bytes
                + p.graph_arena_bytes
                + p.headroom_bytes
                + u64::from(p.kv_blocks) * p.kv_block_bytes
                <= before.vram_free
        );
    }

    #[test]
    fn a_full_context_can_load_eagerly_when_no_graph_slot_fits() {
        let before = card(Backend::Cuda, 7_600_000_000, DeviceProps::CAP_GRAPHS);
        // Exact minimum pool budget for the unchanged 8k/F16 fixture at fraction 0.85.
        let eager = (512 << 20) + (34 << 20) + 1_263_225_640;
        let p = fit(
            &before,
            eager + (64 << 20) + GRAPH_BYTES - 1,
            &m8b(),
            8192,
            0.85,
            34 << 20,
            16,
            true,
            false,
            false,
            0,
            0,
            DType::F16,
        )
        .unwrap();
        assert_eq!(p.graph_bytes, 0);
        assert_eq!(p.graph_arena_bytes, 0);
        assert!(p.kv_blocks >= 512);
        let p = fit(
            &before,
            eager + (64 << 20) + GRAPH_BYTES,
            &m8b(),
            8192,
            0.85,
            34 << 20,
            16,
            true,
            false,
            false,
            0,
            0,
            DType::F16,
        )
        .unwrap();
        assert_eq!(p.graph_bytes, GRAPH_BYTES);
        assert_eq!(p.graph_arena_bytes, 64 << 20);
        assert_eq!(p.kv_blocks, 512);
        match fit(
            &before,
            eager - 1,
            &m8b(),
            8192,
            0.85,
            34 << 20,
            16,
            true,
            false,
            false,
            0,
            0,
            DType::F16,
        ) {
            Err(LoadError::DoesNotFit { need, have }) => assert_eq!(need, have + 1),
            other => panic!("even the eager context must fit its real budget: {other:?}"),
        }
    }

    /// The streaming pool is counted beside the graphs and admitted only past one full context and
    /// them; refused, the plan is the plan without it.
    #[test]
    fn a_streaming_pool_is_counted_after_the_graphs_or_dropped() {
        let c = m8b();
        let before = card(Backend::Cuda, 15_000_000_000, DeviceProps::CAP_GRAPHS);
        let plan = |free, want| {
            fit(
                &before,
                free,
                &c,
                8192,
                0.85,
                34 << 20,
                16,
                true,
                false,
                false,
                want,
                0,
                DType::F16,
            )
            .unwrap()
        };
        let free = 9_000_000_000;
        let pool = 800_000_000;
        let (none, with) = (plan(free, 0), plan(free, pool));
        assert_eq!((none.stream_pool_bytes, with.stream_pool_bytes), (0, pool));
        assert_eq!(with.graph_bytes, none.graph_bytes);
        let usable = free - (512 << 20) - (34 << 20) - with.graph_bytes - with.graph_arena_bytes;
        let blocks = |b: u64| (b as f64 * f64::from(0.85_f32)) as u64 / with.kv_block_bytes;
        assert_eq!(u64::from(with.kv_blocks), blocks(usable - pool));
        assert_eq!(u64::from(none.kv_blocks), blocks(usable));
        // Tight: the room past the graphs and one context is one byte short of the pool.
        let eager = (512 << 20) + (34 << 20) + 1_263_225_640 + none.graph_bytes + (64 << 20);
        let tight = plan(eager + pool - 1, pool);
        assert_eq!(tight, plan(eager + pool - 1, 0));
        assert_eq!(tight.stream_pool_bytes, 0);
        // Exactly the room admits it.
        assert_eq!(plan(eager + pool, pool).stream_pool_bytes, pool);
    }

    /// An 8 GB card with the 8B model on it holds one full 8k context beside the graphs, and refuses
    /// 16k with what it would need.
    #[test]
    fn eight_gb_card_holds_one_context_or_refuses() {
        let before = card(Backend::Cuda, 7_600_000_000, DeviceProps::CAP_GRAPHS);
        let free = before.vram_free - 4_920_739_232 - 300_000_000; // weights and the model's scratch
        let p = fit(
            &before,
            free,
            &m8b(),
            8192,
            0.85,
            34 << 20,
            16,
            true,
            false,
            false,
            0,
            0,
            DType::F16,
        )
        .unwrap();
        assert_eq!(p.graph_bytes, 12 * GRAPH_BYTES);
        assert!(p.kv_blocks >= 512 && p.max_seqs_fit == 1, "{p:?}");
        let kv = u64::from(p.kv_blocks) * p.kv_block_bytes;
        assert!(
            p.model_bytes
                + p.scratch_bytes
                + p.graph_bytes
                + p.graph_arena_bytes
                + p.headroom_bytes
                + kv
                <= before.vram_free
        );
        match fit(
            &before,
            free,
            &m8b(),
            16_384,
            0.85,
            34 << 20,
            16,
            true,
            false,
            false,
            0,
            0,
            DType::F16,
        ) {
            Err(LoadError::DoesNotFit { need, have }) => {
                assert!(need > have && have == before.vram_free, "{need} {have}")
            }
            r => panic!("{r:?}"),
        }
    }

    /// Where the division for the refusal's pool rounds down onto an integer, that many bytes past
    /// the fixed costs still miss one block by the pool's own rounding: the refusal needs one more.
    #[test]
    fn a_refusal_at_the_rounding_edge_needs_more() {
        // Found by a search over every fraction from 0.30 to 0.95: ceil(P / f) here is 54_571_415_383,
        // where P is the full context KV bytes.
        let f = f32::from_bits(0x3ea1_2a52); // 0.314776
        let free = 54_571_415_383 + (512 << 20);
        let d = card(Backend::Cuda, free, 0);
        match fit(
            &d,
            free,
            &m8b(),
            8191 * 16,
            f,
            0,
            16,
            true,
            false,
            false,
            0,
            0,
            DType::F16,
        ) {
            Err(LoadError::DoesNotFit { need, have }) => assert!(need > have, "{need} {have}"),
            r => panic!("{r:?}"),
        }
    }

    proptest! {
        /// Whatever the device and the load: a plan fits its budget with one full context in the
        /// pool, and a refusal needs more than the device had.
        #[test]
        fn plans_fit_and_refusals_need_more(
            before in 0u64..(64 << 30),
            took in 0u64..(32 << 30),
            scratch in 0u64..(1 << 30),
            ctx in 1u32..=1_048_576,
            fraction in 0.30f32..=0.95,
            flags in 0u32..16,
            cpu in any::<bool>(),
            pool in 0u64..(2 << 30),
        ) {
            let backend = if cpu { Backend::Cpu } else { Backend::Cuda };
            let d = card(backend, before, flags);
            match fit(&d, before.saturating_sub(took), &m8b(), ctx, fraction, scratch, 16, true, false, false, pool, 0, DType::F16) {
                Ok(p) => {
                    if flags & DeviceProps::CAP_GRAPHS == 0 {
                        prop_assert_eq!(p.graph_bytes, 0);
                        prop_assert_eq!(p.graph_arena_bytes, 0);
                    }
                    let kv = u64::from(p.kv_blocks) * p.kv_block_bytes;
                    let sum = p.model_bytes + p.scratch_bytes + p.graph_bytes + p.graph_arena_bytes + p.stream_pool_bytes + p.headroom_bytes + kv;
                    prop_assert!(sum <= before, "{p:?}");
                    prop_assert!(u64::from(p.kv_blocks) >= u64::from(ctx).div_ceil(16), "{p:?}");
                }
                Err(LoadError::DoesNotFit { need, have }) => prop_assert!(need > have, "{need} {have}"),
                Err(e) => prop_assert!(false, "{e:?}"),
            }
        }
    }
}
