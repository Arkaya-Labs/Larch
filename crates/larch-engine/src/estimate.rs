//! Whether a model fits this machine, from its header alone: before a load, and before a download.
//!
//! The numbers are the loader's: this follows `model_loader`'s plan and `Loaded::load`'s fit
//! through the helpers they plan with (`row_terms`, `plan_reserve`, [`crate::fit`]), and adds
//! nothing of its own but the order of the attempts. The tests load tiny models through the real
//! loader on fake cards and hold the two together, so a change to the plan that this file misses
//! fails there. It leaves out what a load treats as optional: a drafter, a vision projector and
//! decode graphs give way where they do not fit.

use larch_kernels::{Backend, DType, Device, DeviceProps, KError};
use larch_model::gguf::{Gguf, TensorInfo, Value, code};
use larch_model::{Arch, Inkling, InklingBytes, ModelConfig, MoeCfg, PageSpec, Transformer};
use larch_records::{LoadError, knob_id};

use crate::{EngineOptions, Refusal, RowTerms, Weights, engine, fit, sched};

/// The memory a [`fit_estimate`] plans on, as [`Machine::read`] found it.
#[derive(Clone, Debug)]
pub struct Machine {
    pub props: DeviceProps,
    /// What other processes hold of an Apple GPU's budget, which its free memory leaves out.
    pub others: u64,
    /// The machine's own memory, where the OS says.
    pub ram: Option<u64>,
}

impl Machine {
    /// `device` as it is now. Read it with no model loaded: a load frees the last model's memory
    /// first. None for the CPU reference, whose memory is a fixed figure and not a reading, and for
    /// a device that does not answer.
    pub fn read(device: &Device) -> Option<Machine> {
        let props = crate::device_props(device).ok()?;
        (props.backend != Backend::Cpu).then(|| Machine {
            others: fit::others_now(&props),
            ram: larch_sys::total_memory(),
            props,
        })
    }

    /// The same machine with no other program on its GPU.
    pub fn unshared(&self) -> Machine {
        let mut idle = self.clone();
        idle.props.vram_free = idle.props.vram_total;
        idle.others = 0;
        idle
    }

    /// Whether the machine's own memory holds what `e` keeps there: the CPU's experts, and on a GPU
    /// that shares that memory its part too. `DoesNotFit` where it cannot. The load has no such
    /// check, so this is not one of [`fit_estimate`]'s refusals, which a smaller context may lift.
    pub fn holds(&self, e: &FitEstimate) -> Result<(), LoadError> {
        // Experts run from the file are its pages, which the system drops and reads again.
        let held = if e.host_in_file { 0 } else { e.host_bytes };
        let need = match self.props.flags & DeviceProps::CAP_UNIFIED != 0 {
            true => e.need_bytes.saturating_add(held),
            false => held,
        };
        match self.ram {
            Some(have) if held > 0 && need > have => Err(LoadError::DoesNotFit { need, have }),
            _ => Ok(()),
        }
    }
}

/// What a load would do with a model that fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitEstimate {
    /// The weights the GPU holds.
    pub weights_bytes: u64,
    /// The KV pool the load would allocate, and the tokens it holds.
    pub kv_bytes: u64,
    pub kv_tokens: u64,
    /// Chats of a whole `max_context` the load runs at once: the pool's, at most its seats.
    pub max_seqs_fit: u32,
    /// Expert layers the CPU runs from host memory.
    pub host_layers: u32,
    /// The bytes of those layers' experts, which the load copies into host memory, or with
    /// `host_in_file` leaves in the file.
    pub host_bytes: u64,
    /// The load runs those experts from the mapped file ([`Transformer::host_experts_in_file`]).
    // ponytail: false for every split model, whose parts a header does not tell apart: its load copies
    // experts that lie in two. Tell the parts here when such a model is refused that would run.
    pub host_in_file: bool,
    /// Expert bytes the load leaves in the file and reads from the SSD as a chat needs them.
    pub ssd_bytes: u64,
    /// The least free GPU memory this load needs: one chat's, with the headroom.
    pub need_bytes: u64,
}

/// The plan [`crate::start`] would make for a load of the model with this `header` (a split
/// model's: every part's tensors) and `len` file bytes, `one_file` unless it is split. `DoesNotFit`
/// where that load would refuse; any other error where this cannot tell: the CPU reference's memory,
/// or a header that contradicts itself.
pub fn fit_estimate(
    header: &Gguf,
    len: u64,
    one_file: bool,
    opts: &EngineOptions,
    machine: &Machine,
) -> Result<FitEstimate, LoadError> {
    let mut props = machine.props.clone();
    // Adaptive mode starts from what the other apps leave, and goes up to all of the GPU for a model that
    // needs it: whether that holds the model is the question here.
    if opts.adaptive.is_some() && props.backend == Backend::Metal {
        props.budget = Some(props.vram_total);
    }
    let small = machine.ram.is_some_and(|ram| ram <= crate::SMALL_MAC);
    fit::with_others(machine.others, || {
        Plan::of(header, len, one_file, opts, &props)?.run(small)
    })
}

/// Whether `g`'s tensors have the widths its keys declare, as the loader checks when it takes each
/// one. The plan multiplies those keys before that, and a header read from the Hub is anyone's:
/// tensors that `len` file bytes hold bound the products.
fn coherent(g: &Gguf, c: &ModelConfig, moe: Option<MoeCfg>, len: u64) -> bool {
    let u = |k: &str| {
        let arch = g.get("general.architecture").and_then(Value::as_str);
        g.get(&format!("{}.{k}", arch.unwrap_or_default()))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    // The first tensor of the name in any layer.
    let dims = |name: &str| {
        let of = |t: &&TensorInfo| {
            let rest = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.'));
            rest.is_some_and(|(_, n)| n.strip_suffix(".weight") == Some(name))
        };
        g.tensors.iter().find(of).map(|t| &t.dims[..])
    };
    let is = |name: &str, want: [u64; 2]| dims(name) == Some(&want[..]);
    let d = u64::from(c.d_model);
    let (q, kv) = (
        u64::from(c.n_heads) * u64::from(c.head_dim),
        u64::from(c.n_kv_heads) * u64::from(c.head_dim),
    );
    let embed = g.tensor("token_embd.weight").map(|t| t.dims[0]) == Some(d);
    let attention = is("attn_k", [d, kv]) && (is("attn_q", [d, q]) || is("attn_q", [d, 2 * q]));
    let ffn = match moe {
        None => is("ffn_gate", [d, u64::from(c.ffn)]),
        Some(m) => {
            is("ffn_gate_inp", [d, u64::from(m.experts)])
                && dims("ffn_gate_exps").and_then(|e| e.get(..2)) == Some(&[d, u64::from(m.ffn)])
        }
    };
    let gdn = !c.arch.hybrid() || is("ssm_out", [u("ssm.inner_size"), d]);
    let streams = c.arch != Arch::Qwen4 || {
        let wide = u64::from(c.hc) * d;
        let grams = u128::from(u("ple.ngram_size").saturating_sub(1));
        let row = u128::from(u("ple.heads_per_ngram"))
            * u128::from(u("embedding_length_per_layer_input"));
        let table = dims("ple_key").is_none_or(|k| {
            u128::from(k[0]).checked_div(row) == Some(grams)
                && is("ple_conv1d", [u("ple.conv_kernel"), wide])
        });
        // No tensor has the sparse attention's budget of positions; the real one is 2,048.
        let budget = u("attention.indexer.top_k") <= 1 << 16;
        is("hc_attn_up", [u("hyper_connection.low_rank"), wide]) && table && budget
    };
    embed && attention && ffn && gdn && streams && fit::kv_block_bytes(c, DType::F16) <= len
}

/// The loader's inputs, read once.
struct Plan<'a> {
    header: &'a Gguf,
    before: &'a DeviceProps,
    c: ModelConfig,
    moe: Option<MoeCfg>,
    /// The weight bytes of the file's trunk, and each layer's routed experts.
    bytes: u64,
    experts: Vec<u64>,
    /// Whether Metal wraps the file's pages as the weights.
    maps: bool,
    kv: DType,
    /// `max_context` as asked for, which the placement plans with, and what the pool keeps of one
    /// sequence of it ([`engine::pool_context`]).
    max_context: u32,
    pool_context: u32,
    /// Both at the model's own context where that is shorter, as the engine's fit has them.
    served: (u32, u32),
    paging: Option<PageSpec>,
    /// Whether the context can grow past `max_context` after the weights are placed.
    grows: bool,
    fraction: f32,
    /// Startup `max_batch_seqs`, and the state slots a hybrid gets at most.
    seats: u32,
    cap: u32,
    /// The startup prompt chunk, and the rows a step holds with it.
    chunk: u32,
    chunk_set: bool,
    rows: u32,
    graphs: bool,
    one_file: bool,
    /// The prefill streaming pool a load with host layers asks for.
    pool: u64,
    routers: u64,
    /// Inkling 2's own sizes, whose loader has a plan of its own.
    inkling: Option<InklingBytes>,
}

impl<'a> Plan<'a> {
    fn of(
        header: &'a Gguf,
        len: u64,
        one_file: bool,
        opts: &EngineOptions,
        before: &'a DeviceProps,
    ) -> Result<Plan<'a>, LoadError> {
        // The CPU reference reports a fixed figure for its memory, not a reading.
        if before.backend == Backend::Cpu {
            return Err(LoadError::Backend(KError::Unsupported.code()));
        }
        let c = ModelConfig::from_gguf(header)?;
        let inkling = c.arch == Arch::Inkling2Loop;
        // The load refuses it there: no backend but Metal has its ops yet ([`Inkling::load`]).
        if inkling && before.backend != Backend::Metal {
            return Err(LoadError::UnsupportedArch);
        }
        let moe = MoeCfg::from_gguf(header, c.arch)?;
        // Inkling 2's sizes check every tensor ([`Inkling::load_bytes`]).
        if !inkling && !coherent(header, &c, moe, len) {
            return Err(LoadError::BadGguf(code::KEY, 0));
        }
        let weights = Weights::of(header);
        let knob = |id| larch_records::knob_spec(id).expect("registered");
        let (seats, seqs_cap) = {
            let k = knob(knob_id::MAX_BATCH_SEQS);
            (k.default as u32, k.max as u32)
        };
        // The chunk set by hand, else the one `start` picks, and the scratch `Engine::init` sizes
        // from it.
        let set = (opts.knob_overrides.iter().rev())
            .find(|&&(k, _)| k == knob_id::PREFILL_CHUNK_TOKENS)
            .map(|&(_, v)| v as u32);
        let chunk = match (set, before.backend, weights.experts.is_empty()) {
            (Some(chunk), ..) => chunk,
            _ if inkling => crate::INKLING_PREFILL_CHUNK as u32,
            (None, Backend::Metal, false) => crate::MOE_PREFILL_CHUNK as u32,
            _ => knob(knob_id::PREFILL_CHUNK_TOKENS).default as u32,
        };
        let chunk = match weights.moe.is_some() || inkling {
            true => chunk,
            false => chunk.max(engine::PREFILL_CHUNK_SCRATCH as u32),
        };
        let rows = seqs_cap + chunk;
        let kv = kv_dtype(opts.kv_dtype, &c, before.backend);
        let max_context = (opts.max_context).min(fit::most_context(before, &weights.experts));
        let spec = Transformer::page_spec_of(header, &c, sched::BLOCK_TOKENS as u32)?;
        let paging = engine::pages_on(spec, before.backend, kv, false);
        let maps = one_file && header.data_offset.is_multiple_of(32);
        let wrapped = maps && before.backend == Backend::Metal;
        Ok(Plan {
            inkling: match inkling {
                true => Some(Inkling::load_bytes(header, len, wrapped, rows)?),
                false => None,
            },
            header,
            before,
            one_file,
            moe,
            bytes: weights.bytes,
            experts: weights.experts,
            maps,
            kv,
            max_context,
            pool_context: engine::pool_context(paging, max_context, rows),
            served: {
                let ctx = max_context.min(c.ctx_train);
                (ctx, engine::pool_context(paging, ctx, rows))
            },
            paging,
            grows: opts.context_floor.is_some(),
            fraction: opts.kv_pool_fraction,
            seats,
            cap: engine::hybrid_slots(seats, Some(c.arch)),
            chunk,
            chunk_set: set.is_some(),
            rows,
            pool: match c.arch.hybrid() && crate::stream_rows_for(before) > 0 {
                true => crate::pool_bytes(header),
                false => 0,
            },
            graphs: before.backend == Backend::Cuda && before.flags & DeviceProps::CAP_GRAPHS != 0,
            routers: crate::routers_bytes(&c, moe),
            c,
        })
    }

    /// The SSD page store's buffers beside a pool of all of `free`, for a context of `ctx`.
    fn page_store(&self, free: u64, ctx: u32) -> u64 {
        fit::page_store_bytes(self.paging, &self.c, self.kv, free, ctx)
    }

    fn terms(&self, rows: u32) -> Result<RowTerms, LoadError> {
        let guess = (None, None, 0, 0);
        let t = crate::row_terms(
            self.header,
            &self.c,
            self.moe,
            self.before,
            self.bytes,
            self.max_context,
            rows,
            1,
            guess,
        )?;
        let pages = self.page_store(self.before.vram_free, self.max_context);
        Ok(RowTerms {
            scratch: t.scratch + pages,
            ..t
        })
    }

    /// The placement `model_loader` picks, in its order: the SSD expert store where the load takes
    /// one, no host layer at the startup chunk or the smaller one, then the fewest host layers. On a
    /// `small` Mac under a budget nothing comes after the store ([`crate::small_mac`]).
    fn run(&self, small: bool) -> Result<FitEstimate, LoadError> {
        if let Some(b) = self.inkling {
            return self.inkling(b).map_err(|r| r.0);
        }
        let first = self.terms(self.rows)?;
        if self.experts.is_empty() {
            return self.whole(&first, 0).map_err(|r| r.0);
        }
        let asked = crate::store_share(crate::store_env().as_deref());
        let share = asked.unwrap_or_else(|| {
            let seats_all = || self.layers_for(&first, self.cap.max(1)) == 0;
            let budgeted = self.before.budget.is_some();
            // The loader's rule: a few chats' seats, with its margin.
            let routed = crate::routed_layers(self.header, &self.c);
            let seats = self.cap.clamp(1, crate::PRICED_SEATS);
            let fits = |s| {
                self.moe.is_some_and(|m| {
                    let resident = crate::store_resident(&routed, m, s, None, None);
                    let left = crate::store_split(self.header, &resident, m.experts).0;
                    let bytes = first.bytes.saturating_sub(left) + crate::SHARE_MARGIN;
                    self.layers_for(&RowTerms { bytes, ..first }, seats) == 0
                })
            };
            crate::store_default(self.c.arch, self.before.backend, budgeted, seats_all, fits)
        });
        if let (Some(m), Some(mut share)) = (self.moe, share) {
            let budgeted = self.before.budget.is_some();
            loop {
                let got = self.store(&first, m, share);
                if asked.is_some() || !matches!(got, Err((LoadError::DoesNotFit { .. }, _))) {
                    return got.map_err(|r| r.0);
                }
                // A default store that does not fit gives way to whole layers, under a budget after the
                // smaller shares, as in the loader: a split file's margin is more than the choice counts.
                let smaller = crate::ADAPTIVE_SHARES.into_iter().find(|&s| s < share);
                match smaller {
                    Some(s) if budgeted => share = s,
                    None if budgeted && small => return got.map_err(|r| r.0),
                    _ => break,
                }
            }
        }
        let small = (!self.chunk_set)
            .then_some(self.rows - self.chunk + engine::PREFILL_CHUNK_SCRATCH as u32);
        let draft_seats = crate::guess::draft_seats(self.cap, 1) as u32;
        let tries = fit::draft_fits(false, self.rows, small, draft_seats);
        let ranked = fit::most_slots_first(tries, |rows, _| {
            let t = self.terms(rows)?;
            Ok::<_, LoadError>(match (self.c.arch.hybrid(), self.layers_for(&t, 1)) {
                (true, 0) => self.slots_with(&t, 0, t.bytes),
                _ => 0,
            })
        })?;
        for (rows, _) in ranked {
            let t = self.terms(rows)?;
            if self.layers_for(&t, 1) == 0
                && let Ok(e) = self.whole(&t, 0)
            {
                return Ok(e);
            }
        }
        let layers = self.layers_for(&first, 1);
        crate::more_host_layers_on_refusal(layers, &self.experts, true, |n| self.whole(&first, n))
    }

    /// Inkling 2's load: whole on the device, and the state slots that what is left holds beside one
    /// chat's pool.
    fn inkling(&self, b: InklingBytes) -> Result<FitEstimate, Refusal> {
        let (before, c) = (self.before, &self.c);
        let t = RowTerms {
            rows: self.rows,
            draft_seats: 0,
            bytes: b.weights,
            host_embed: false,
            checks: 0,
            scratch: fit::serving_scratch(before, c, None, self.rows, self.max_context),
            hybrid_base: 0,
            slot_bytes: b.slot,
            activation: b.scratch,
        };
        let (ctx, f) = (self.max_context, self.fraction);
        let need = fit::serving_need(before, c, ctx, f, t.scratch, true, 1, self.kv);
        let one = b.weights + b.scratch + b.slot + crate::load_growth(before.backend);
        let more = before.vram_free.saturating_sub(one).saturating_sub(need) / b.slot.max(1);
        let slots = (1 + more).min(u64::from(self.cap.max(1))) as u32;
        let placed = Placed {
            on_device: b.weights,
            host_layers: 0,
            host_bytes: 0,
            ssd_bytes: 0,
        };
        self.settle(&t, placed, slots)
    }

    /// The swing the plan keeps free, as the check after the load counts it.
    fn swing(&self) -> u64 {
        self.check_need(0)
    }

    fn check_need(&self, need: u64) -> u64 {
        crate::load_check_need(self.before.backend, self.c.arch.hybrid_moe(), false, need)
    }

    /// The seats whose decode graphs a plan reserves.
    fn graph_seats(&self, slots: u32) -> u32 {
        match (self.graphs, self.c.arch.hybrid()) {
            (false, _) => 0,
            (true, true) => self.seats.min(slots),
            (true, false) => self.seats,
        }
    }

    fn reserve(&self, t: &RowTerms, slots: u32) -> u64 {
        let graphs = (self.graph_seats(slots), false);
        crate::plan_reserve(self.before, t, self.routers, graphs, slots) + self.swing()
    }

    /// The KV a plan prices for `slots` state slots, the floor's one at one context.
    fn seat_context(&self, slots: u32) -> u32 {
        let window = if self.grows {
            u32::MAX
        } else {
            self.max_context
        };
        let hybrid = self.c.arch.hybrid();
        fit::seat_context(self.before, hybrid, self.pool_context, window, slots, 1)
    }

    /// The fewest host layers for `slots` state slots.
    fn layers_for(&self, t: &RowTerms, slots: u32) -> u32 {
        fit::host_expert_layers_with_pool(
            self.before,
            t.bytes,
            &self.experts,
            &self.c,
            self.pool_context,
            self.fraction,
            self.reserve(t, slots),
            slots,
            self.pool,
            self.kv,
        )
    }

    /// Whether `n` host layers at one slot leave the prefill streaming pool its room.
    fn covers(&self, t: &RowTerms, n: u32) -> bool {
        self.pool > 0
            && n > 0
            && fit::host_expert_layers_that_fit(
                self.before,
                t.bytes,
                &self.experts,
                &self.c,
                self.pool_context,
                self.fraction,
                self.reserve(t, 1) + self.pool,
                1,
                self.kv,
            )
            .is_some_and(|k| k <= n)
    }

    /// The most state slots `n` host layers leave room for, with `bytes` of weights on the GPU
    /// before those layers move.
    fn slots_with(&self, t: &RowTerms, n: u32, bytes: u64) -> u32 {
        let covers = self.covers(t, n);
        fit::most_state_slots(self.cap, n, |s| {
            let (before, experts, c) = (self.before, &self.experts, &self.c);
            let (ctx, f, kv) = (self.seat_context(s), self.fraction, self.kv);
            let reserve = self.reserve(t, s);
            match covers {
                true => {
                    let with = reserve + self.pool;
                    fit::host_expert_layers_that_fit(before, bytes, experts, c, ctx, f, with, s, kv)
                        .unwrap_or(u32::MAX)
                }
                false => fit::host_expert_layers(before, bytes, experts, c, ctx, f, reserve, s, kv),
            }
        })
    }

    /// Whether a load of the whole model on Metal rewrites its experts into planes, the one MoE load
    /// there that keeps the token embedding on the device.
    fn planes(&self) -> bool {
        self.moe.is_some()
            && !self.c.tie_embeddings
            && !Transformer::embeds_on_host(self.before, &self.c, true)
    }

    /// A load with the first `n` layers' experts in host memory.
    fn whole(&self, t: &RowTerms, n: u32) -> Result<FitEstimate, Refusal> {
        let host_bytes = self.experts[..n as usize].iter().sum();
        self.settle(
            t,
            Placed {
                on_device: t.bytes.saturating_sub(host_bytes),
                host_layers: n,
                host_bytes,
                ssd_bytes: 0,
            },
            self.slots_with(t, n, t.bytes),
        )
    }

    /// A load that keeps `share` of each layer's experts on the GPU and reads the rest from the
    /// file as they are picked.
    fn store(&self, t: &RowTerms, m: MoeCfg, share: f64) -> Result<FitEstimate, Refusal> {
        let routed = crate::routed_layers(self.header, &self.c);
        let resident = crate::store_resident(&routed, m, share, None, None);
        let (left, split) = crate::store_split(self.header, &resident, m.experts);
        let slots = self.slots_with(t, 0, t.bytes.saturating_sub(left));
        self.settle(
            t,
            Placed {
                on_device: t.bytes.saturating_sub(split)
                    + store_bytes(self.header, &resident, m.experts),
                host_layers: 0,
                host_bytes: 0,
                ssd_bytes: left,
            },
            slots,
        )
    }

    /// The check after a load placed as `p` with `slots` state slots (`settle` in the loader), then
    /// the engine's own fit.
    fn settle(&self, t: &RowTerms, p: Placed, slots: u32) -> Result<FitEstimate, Refusal> {
        let (before, hybrid) = (self.before, self.c.arch.hybrid());
        let planned = !self.experts.is_empty();
        let last = planned && p.host_layers as usize == self.experts.len();
        // Metal keeps the mapped margin only for the file's own pages, or for the planes a load
        // of a whole-resident model rewrites its experts into (`Model::expert_planes`).
        let mapped = match before.backend {
            Backend::Metal => {
                let whole = p.host_layers == 0 && p.ssd_bytes == 0;
                self.maps || (whole && self.planes())
            }
            _ => p.host_layers == 0,
        };
        let stream = crate::pool_checked(self.covers(t, p.host_layers), last, self.pool, self.pool);
        let need = |slots: u32| {
            let seats = self.graph_seats(slots);
            let beside = crate::kept_beside(before, t.scratch, seats, false, last, t.checks);
            let ctx = self.seat_context(slots);
            let need = fit::serving_need(
                before,
                &self.c,
                ctx,
                self.fraction,
                beside,
                mapped,
                slots,
                self.kv,
            );
            self.check_need(need + stream)
        };
        let taken = |slots: u32| {
            let state = t.hybrid_base + u64::from(slots) * t.slot_bytes;
            let growth = crate::load_growth(before.backend);
            p.on_device + t.activation + self.routers + state + growth
        };
        let free = |slots| before.vram_free.saturating_sub(taken(slots));
        // Inkling 2 has state slots too, which its plan counted ([`Plan::inkling`]).
        let slotted = hybrid || self.inkling.is_some();
        let mut slots = if slotted { slots } else { 0 };
        if hybrid && free(slots) < need(slots) {
            let keep = planned && !last && before.backend == Backend::Cuda;
            let low = crate::settle_low(slots, 1, keep);
            slots = crate::settle_slots(free(slots), slots, low, t.slot_bytes, need).unwrap_or(low);
        }
        // Added up rather than read off what is free, which stops at 0 for weights past the device.
        let refused = |need: u64| {
            let error = LoadError::DoesNotFit {
                need,
                have: before.vram_free,
            };
            (error, need.saturating_sub(before.vram_free))
        };
        let checked = taken(slots) + need(slots);
        // With no layer left to move, a context left to the load halves in the fit instead.
        if planned && !(last && self.grows) && checked > before.vram_free {
            return Err(refused(checked));
        }
        // One chat's, which the load comes down to before it refuses.
        let one = u32::from(slotted);
        let least = taken(one)
            + fit::serving_need(
                before,
                &self.c,
                self.pool_context,
                self.fraction,
                t.scratch,
                mapped,
                1,
                self.kv,
            );
        if taken(slots) > before.vram_free {
            return Err(refused(least));
        }
        // The engine's fit sizes the page store from what the load left free.
        let free = free(slots);
        let (ctx, pool_context) = self.served;
        let scratch = t.scratch - self.page_store(before.vram_free, self.max_context)
            + self.page_store(free, ctx);
        let seats = if slotted {
            slots.min(self.seats)
        } else {
            self.seats
        };
        let plan = fit::fit_seats(
            before,
            free,
            &self.c,
            (ctx, pool_context),
            self.fraction,
            scratch,
            (seats, seats),
            self.graphs,
            false,
            mapped,
            if p.host_layers > 0 { self.pool } else { 0 },
            0,
            self.kv,
        )
        .map_err(|e| match e {
            LoadError::DoesNotFit { need, .. } => refused(need.max(least)),
            e => (e, 0),
        })?;
        Ok(FitEstimate {
            weights_bytes: p.on_device,
            kv_bytes: u64::from(plan.kv_blocks) * plan.kv_block_bytes,
            kv_tokens: u64::from(plan.kv_blocks) * sched::BLOCK_TOKENS as u64,
            max_seqs_fit: plan.max_seqs_fit.min(seats),
            host_layers: p.host_layers,
            host_bytes: p.host_bytes,
            host_in_file: p.host_layers > 0
                && self.one_file
                && Transformer::host_experts_in_file(before.backend),
            ssd_bytes: p.ssd_bytes,
            // The fit takes a pool short of a chat's peaks, which `least` counts, where no layer is
            // left to move.
            need_bytes: least.min(before.vram_free),
        })
    }
}

/// Where a load puts the weights.
#[derive(Clone, Copy)]
struct Placed {
    on_device: u64,
    host_layers: u32,
    host_bytes: u64,
    ssd_bytes: u64,
}

/// The SSD expert store's buffer for the layers that keep `resident` of their `experts`
/// (`store::Layout::plan`): the kept experts, and a temporary area for one layer's others.
fn store_bytes(header: &Gguf, resident: &[Vec<u32>], experts: u32) -> u64 {
    let e = u64::from(experts);
    let (mut kept, mut most, mut biggest, mut end) = (0u64, 0u64, [0u64; 3], 0u64);
    for (i, r) in (resident.iter().enumerate()).filter(|(_, r)| (r.len() as u64) < e) {
        for (p, big) in ["gate", "up", "down"].into_iter().zip(&mut biggest) {
            let t = header.tensor(&format!("blk.{i}.ffn_{p}_exps.weight"));
            let slice = t.map_or(0, |t| t.bytes / e);
            *big = slice.max(*big);
            end = end.max(kept + e * slice);
            kept += (slice * r.len() as u64).next_multiple_of(256);
        }
        most = most.max(e - r.len() as u64);
    }
    let temp: u64 = (biggest.iter().map(|b| (b * most).next_multiple_of(256))).sum();
    (kept + temp).max(end)
}

/// [`engine::kv_dtype`] without a stream to probe: Q8_0 pages exist on Metal alone of the GPUs.
fn kv_dtype(want: DType, c: &ModelConfig, backend: Backend) -> DType {
    let f16_only = matches!(c.arch, Arch::Qwen4 | Arch::Inkling2Loop);
    match backend == Backend::Metal && !f16_only && c.head_dim.is_multiple_of(32) {
        true => want,
        false => DType::F16,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use larch_kernels::{Backend, CPU, DType, Device, DeviceProps};
    use larch_model::gguf::{Gguf, Value, ggml_type, header};
    use larch_model::{Arch, ModelConfig, tiny};
    use larch_records::{LoadError, knob_id};

    use super::{FitEstimate, Machine, fit_estimate};
    use crate::EngineOptions;

    /// A GPU of `backend` with `total` bytes, `free` of them free.
    // ponytail: no decode graphs on the CUDA card, though real ones capture them: the load runs on the
    // CPU, which captures none and so reserves nothing for them, and the two could not agree. The
    // reserve itself is `fit`'s, with its own tests. Compare on a real card if a label is off there.
    fn card(backend: Backend, total: u64, free: u64) -> DeviceProps {
        DeviceProps {
            backend,
            // An M4's family: without the planes load an M5 takes, which the CPU cannot stand in for.
            arch_code: if backend == Backend::Metal { 1009 } else { 120 },
            flags: match backend {
                Backend::Metal => DeviceProps::CAP_UNIFIED,
                _ => 0,
            },
            vram_total: total,
            vram_free: free,
            recommended_working_set: free,
            ..Device::open(CPU).unwrap().props().unwrap()
        }
    }

    /// A machine of that GPU, no other app on it, that does not say how much memory it has.
    fn machine(props: DeviceProps) -> Machine {
        Machine {
            props,
            others: 0,
            ram: None,
        }
    }

    /// What a load got.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Got {
        host_layers: u32,
        state_slots: u32,
        kv_blocks: u32,
    }

    /// A model file's path, removed when dropped.
    struct TempModel(PathBuf);
    impl TempModel {
        fn new(bytes: &[u8]) -> TempModel {
            static N: AtomicU32 = AtomicU32::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            let name = format!("larch-estimate-{}-{n}.gguf", std::process::id());
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, bytes).unwrap();
            TempModel(path)
        }
    }
    impl Drop for TempModel {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The KV pages asked for, and a prompt chunk set by hand.
    type Setup = (DType, Option<u32>);

    fn options(path: &std::path::Path, (kv, chunk): Setup) -> EngineOptions {
        let mut o = EngineOptions::new(path.into(), CPU);
        o.kv_dtype = kv;
        // As the app and `larch serve` leave the context to the load.
        o.context_floor = Some(o.max_context);
        let set = chunk.map(|n| (knob_id::PREFILL_CHUNK_TOKENS, f64::from(n)));
        o.knob_overrides.extend(set);
        o
    }

    /// The oracle: the engine's own load of `model` with `props` in place of the device's, whose
    /// free memory falls by what the load's ledger says it placed there (and what a first load's
    /// stream takes), as a real card's would.
    fn load(model: &TempModel, props: &DeviceProps, setup: Setup) -> Result<Got, LoadError> {
        let mut opts = options(&model.0, setup);
        let (load, weights) = crate::model_loader(&opts)?;
        let w = weights.as_ref().unwrap();
        let (ledger, moe) = (w.ledger.clone(), !w.experts.is_empty());
        if w.arch == Some(Arch::Inkling2Loop) {
            let chunk = (knob_id::PREFILL_CHUNK_TOKENS, crate::INKLING_PREFILL_CHUNK);
            opts.knob_overrides.insert(0, chunk);
        }
        // `start` sets a macOS GPU's chunk; the device here is the CPU's.
        if moe && props.backend == Backend::Metal {
            let chunk = (knob_id::PREFILL_CHUNK_TOKENS, crate::MOE_PREFILL_CHUNK);
            opts.knob_overrides.insert(0, chunk);
        }
        let fake = props.clone();
        crate::FAKE_PROPS.set(Some(Rc::new(move |_| {
            let l = *ledger.lock().unwrap();
            let taken = match l.weights_on_device {
                0 => 0,
                on => on + l.hybrid + l.activation + l.routers + crate::load_growth(fake.backend),
            };
            DeviceProps {
                vram_free: fake.vram_free.saturating_sub(taken),
                ..fake.clone()
            }
        })));
        let got = crate::engine::Engine::init(opts, load, weights);
        crate::FAKE_PROPS.set(None);
        got.map(|(_, h)| {
            let d = h.deployment();
            Got {
                host_layers: h.host_expert_layers(),
                state_slots: h.state_slots(),
                kv_blocks: d.kv_pool_blocks,
            }
        })
    }

    fn estimate(
        model: &TempModel,
        props: &DeviceProps,
        setup: Setup,
    ) -> Result<FitEstimate, LoadError> {
        let bytes = std::fs::read(&model.0).unwrap();
        let (g, len) = (Gguf::parse(&bytes).unwrap(), bytes.len() as u64);
        let m = machine(props.clone());
        fit_estimate(&g, len, false, &options(&model.0, setup), &m)
    }

    fn tiny_file(arch: Arch) -> Vec<u8> {
        match arch {
            Arch::Inkling2Loop => tiny::inkling_gguf(3),
            _ => tiny::gguf(arch, 3),
        }
    }

    /// The estimate says what the load does, at every free memory from too little to plenty: it fits
    /// where the load fits and refuses where the load refuses, with as many experts on the host.
    fn agrees(arch: Arch, backend: Backend, setup: Setup) -> u32 {
        let model = TempModel::new(&tiny_file(arch));
        let total = 4u64 << 30;
        let mut fits = [0, 0];
        let mut hosted = 0;
        // From the headroom up, in steps under a tiny expert layer.
        let c = ModelConfig::from_gguf(&Gguf::parse(&tiny_file(arch)).unwrap()).unwrap();
        let values = 16 * u64::from(c.n_kv_heads) * u64::from(c.head_dim);
        let block = 2 * u64::from(c.kv_layers) * setup.0.bytes(values);
        // The least free memory the load takes, then each side of it in steps under a tiny expert
        // layer's bytes, then on to plenty.
        let floor = crate::fit::headroom(&card(backend, total, total), &c, false);
        let loads = |free| load(&model, &card(backend, total, free), setup).is_ok();
        let (mut short, mut least) = (floor, floor + (256 << 20));
        assert!(loads(least) && !loads(short), "{arch:?} {backend:?}");
        while least - short > 50_000 {
            let mid = short + (least - short) / 2;
            match loads(mid) {
                true => least = mid,
                false => short = mid,
            }
        }
        let near = (0..40).map(|k| least - 200_000 + k * 50_000);
        let far = (1..20).map(|k| least + k * k * 400_000);
        for free in near.chain(far) {
            let props = card(backend, total, free);
            let (got, est) = (load(&model, &props, setup), estimate(&model, &props, setup));
            let at = format!("{arch:?} on {backend:?} at {} free", props.vram_free);
            match (got, est) {
                (Ok(g), Ok(e)) => {
                    fits[1] += 1;
                    hosted += u32::from(g.host_layers > 0);
                    let at = format!("{at}: the load {g:?}, the estimate {e:?}");
                    assert_eq!(e.host_layers, g.host_layers, "host layers, {at}");
                    assert_eq!(e.host_bytes > 0, g.host_layers > 0, "{at}");
                    // Every chat of a whole context the pool and the seats hold.
                    let seats = if g.state_slots > 0 { g.state_slots } else { 16 };
                    let chats = (g.kv_blocks / tiny::CTX.div_ceil(16)).clamp(1, seats.min(16));
                    assert_eq!(e.max_seqs_fit, chats, "chats, {at}");
                    let kv = u64::from(g.kv_blocks) * block;
                    assert!(e.kv_bytes.abs_diff(kv) <= kv / 50, "KV {kv}, {at}");
                    assert!(e.need_bytes <= props.vram_free, "{at}");
                }
                (Err(LoadError::DoesNotFit { .. }), Err(LoadError::DoesNotFit { need, have })) => {
                    fits[0] += 1;
                    assert!(need > have, "{at}: {need} of {have}");
                }
                (got, est) => panic!("{at}: the load {got:?}, the estimate {est:?}"),
            }
        }
        assert!(fits[0] > 3 && fits[1] > 3, "{arch:?} {backend:?}: {fits:?}");
        hosted
    }

    const PLAIN: Setup = (DType::F16, None);

    #[test]
    fn a_dense_models_estimate_agrees_with_its_load() {
        for backend in [Backend::Cuda, Backend::Metal] {
            assert_eq!(agrees(Arch::Qwen3, backend, PLAIN), 0);
        }
        agrees(Arch::Qwen3, Backend::Metal, (DType::Q8_0, None));
    }

    #[test]
    fn a_dense_hybrids_estimate_agrees_with_its_load() {
        for backend in [Backend::Cuda, Backend::Metal] {
            assert_eq!(agrees(Arch::Qwen35, backend, PLAIN), 0);
        }
    }

    /// An MoE's too, through its host layers. On Metal the smaller prompt chunk saves more than all
    /// of a tiny model's experts, so only a chunk set by hand moves them there.
    fn moe_agrees(arch: Arch) {
        assert!(agrees(arch, Backend::Cuda, PLAIN) > 0);
        agrees(arch, Backend::Metal, PLAIN);
        assert!(agrees(arch, Backend::Metal, (DType::F16, Some(64))) > 0);
    }

    #[test]
    fn an_moes_estimate_agrees_with_its_load() {
        moe_agrees(Arch::Qwen3Moe);
    }

    #[test]
    fn a_hybrid_moes_estimate_agrees_with_its_load() {
        moe_agrees(Arch::Qwen35Moe);
    }

    #[test]
    fn a_qwen4s_estimate_agrees_with_its_load() {
        moe_agrees(Arch::Qwen4);
    }

    /// Inkling 2's own loader too, whole on the device with the state slots that fit.
    #[test]
    fn an_inklings_estimate_agrees_with_its_load() {
        assert_eq!(agrees(Arch::Inkling2Loop, Backend::Metal, PLAIN), 0);
    }

    /// A card without its ops loads it at no size, so no label may say it fits.
    #[test]
    fn an_inkling_fits_no_card_without_its_ops() {
        let (g, len) = big_inkling();
        let opts = options(std::path::Path::new("m16.gguf"), PLAIN);
        for backend in [Backend::Cuda, Backend::Hip] {
            let m = machine(card(backend, 64 << 30, 64 << 30));
            let e = fit_estimate(&g, len, true, &opts, &m);
            assert_eq!(e, Err(LoadError::UnsupportedArch), "{backend:?}");
        }
    }

    /// With the SSD expert store too, which leaves experts in the file and none on the host.
    #[test]
    fn a_stores_estimate_agrees_with_its_load() {
        crate::FAKE_STORE.set(Some(Some("0.5")));
        for backend in [Backend::Cuda, Backend::Metal] {
            assert_eq!(agrees(Arch::Qwen4, backend, PLAIN), 0);
            let model = TempModel::new(&tiny::gguf(Arch::Qwen4, 3));
            let e = estimate(&model, &card(backend, 4 << 30, 3 << 30), PLAIN).unwrap();
            assert!(e.ssd_bytes > 0, "{e:?}");
        }
        crate::FAKE_STORE.set(None);
    }

    /// A 35B hybrid MoE's header at its real sizes, m13's or (`Qwen4`) m18's, and its file bytes.
    /// The matrices take one type each where the files mix a few, so the sums are near theirs.
    fn big(arch: Arch) -> (Gguf, u64) {
        let q4 = arch == Arch::Qwen4;
        let name = if q4 { "qwen4exp" } else { "qwen35moe" };
        let mut kv = vec![("general.architecture".to_string(), Value::Str(name.into()))];
        for (key, v) in [
            ("block_count", 40),
            ("context_length", 262_144),
            ("embedding_length", 2048),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("rope.dimension_count", 64),
            ("full_attention_interval", 4),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
        ] {
            kv.push((format!("{name}.{key}"), Value::U32(v)));
        }
        if q4 {
            for (key, v) in [
                ("hyper_connection.count", 4),
                ("hyper_connection.low_rank", 256),
                ("attention.indexer.head_count", 4),
                ("attention.indexer.key_length", 128),
                ("attention.indexer.top_k", 2048),
                ("ple.ngram_size", 3),
                ("ple.heads_per_ngram", 8),
                ("ple.conv_kernel", 4),
                ("embedding_length_per_layer_input", 128),
            ] {
                kv.push((format!("{name}.{key}"), Value::U32(v)));
            }
            let sections = Value::Arr([11, 11, 10, 0].map(Value::U32).to_vec());
            kv.push((format!("{name}.rope.dimension_sections"), sections));
            let ratios = (1..=40).map(|i| Value::U32(if i % 4 == 0 { 4 } else { 0 }));
            let ratios = Value::Arr(ratios.collect());
            kv.push((format!("{name}.attention.compress_ratios"), ratios));
            let layers = Value::Arr(vec![Value::U32(2)]);
            kv.push((format!("{name}.ple.layers"), layers));
        }
        let eps = format!("{name}.attention.layer_norm_rms_epsilon");
        kv.push((eps, Value::F32(1e-6)));
        let mut table: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
        let mut put = |name: String, dims: &[u64], t: DType| {
            let bytes = t.bytes(dims.iter().product());
            table.push((name, dims.to_vec(), ggml_type(t).unwrap(), bytes));
        };
        let (d, f32) = (2048, DType::F32);
        let (dense, up) = match q4 {
            true => (DType::Q8_0, DType::Q8_0),
            false => (DType::Q5K, DType::Q3K),
        };
        put("token_embd.weight".into(), &[d, 248_320], up);
        put("output.weight".into(), &[d, 248_320], DType::Q8_0);
        if q4 {
            let table = "per_layer_token_embd.weight";
            put(table.into(), &[128, 160_000_000], DType::Q4_0);
        }
        for i in 0..40u64 {
            let mut put = |s: &str, dims: &[u64], t| put(format!("blk.{i}.{s}.weight"), dims, t);
            if (i + 1) % 4 != 0 {
                match q4 {
                    true => put("attn_qkv_gate", &[d, 12_288], dense),
                    false => put("attn_qkv", &[d, 8192], dense),
                }
                put("ssm_out", &[4096, d], dense);
                put("ssm_conv1d", &[4, 8192], f32);
                put("ssm_beta_alpha", &[d, 64], f32);
            } else {
                put("attn_q", &[d, 8192], dense);
                put("attn_k", &[d, 512], dense);
                put("attn_v", &[d, 512], dense);
                put("attn_output", &[4096, d], dense);
            }
            if q4 && (i + 1) % 4 == 0 {
                put("indexer.q_proj", &[d, 512], f32);
                put("indexer.k_proj", &[d, 128], f32);
            }
            if q4 {
                for m in ["attn", "ffn"] {
                    put(&format!("hc_{m}_down_inject"), &[4 * d, 260], dense);
                    put(&format!("hc_{m}_up"), &[256, 4 * d], dense);
                }
            }
            put("ffn_gate_inp", &[d, 256], f32);
            put("ffn_gate_exps", &[d, 512, 256], DType::Q3K);
            put("ffn_up_exps", &[d, 512, 256], DType::Q3K);
            let down = if i < 26 { DType::Q4K } else { DType::Q3K };
            put("ffn_down_exps", &[512, d, 256], down);
            for (p, dims) in [("gate", [d, 512]), ("up", [d, 512]), ("down", [512, d])] {
                put(&format!("ffn_{p}_shexp"), &dims, dense);
            }
        }
        let head = header(&kv, &table);
        let len = head.len() as u64 + table.iter().map(|t| t.3.next_multiple_of(32)).sum::<u64>();
        (Gguf::read(&head[..], len + 32).unwrap(), len)
    }

    /// [`big`]'s estimate on `props`, loaded as the app loads it.
    fn big_fit(arch: Arch, props: DeviceProps) -> Result<FitEstimate, LoadError> {
        let (g, len) = big(arch);
        let opts = options(std::path::Path::new("35b.gguf"), PLAIN);
        fit_estimate(&g, len, true, &opts, &machine(props))
    }

    /// At real sizes, on the 24 GB M5 these loads were measured on: m13 fits whole, and m18 keeps a
    /// fifth of its experts on the SSD. m18's figures are the measured load's (9 and 13 Dec 2026,
    /// bench/results/m18-splash-2026-12-13/servers.txt), near which the header's one type a matrix
    /// comes.
    #[test]
    fn the_35bs_estimates_on_a_24_gb_mac_are_their_loads() {
        let m5 = || card(Backend::Metal, 19_063_701_504, 19_063_701_504);
        let near = |got: u64, want: u64, percent: u64| {
            assert!(got.abs_diff(want) <= want / 100 * percent, "{got}, {want}");
        };
        let e = big_fit(Arch::Qwen35Moe, m5()).unwrap();
        assert_eq!((e.host_layers, e.ssd_bytes), (0, 0), "{e:?}");
        let e = big_fit(Arch::Qwen4, m5()).unwrap();
        assert_eq!(e.host_layers, 0, "{e:?}");
        near(e.ssd_bytes, 2_939_584_512, 1);
        near(e.weights_bytes, 14_328_058_368, 2);
        near(e.kv_bytes, 5429 * 425_984, 5);
        assert!(e.max_seqs_fit >= 4, "{e:?}");
    }

    /// With adaptive mode a 16 GB Mac holds m18 with a part of its experts, the others on the SSD. Without it they would
    /// go to main memory, which holds less than that, and a GPU under the smallest load is refused with it too.
    #[test]
    fn adaptive_mode_fits_m18_on_a_16_gb_mac() {
        let (g, len) = big(Arch::Qwen4);
        let fit = |adaptive, vram: u64, one_file| {
            let mut opts = options(std::path::Path::new("35b.gguf"), PLAIN);
            opts.adaptive = adaptive;
            let mut mac = machine(card(Backend::Metal, vram, vram));
            mac.ram = Some(16 << 30);
            let e = fit_estimate(&g, len, one_file, &opts, &mac)?;
            mac.holds(&e).map(|()| e)
        };
        let (behind, gpu) = (Some(crate::MemoryPlan::Behind), 11_453_246_122);
        // A split file is copied, not mapped, which takes a larger margin and so a smaller share.
        for one_file in [true, false] {
            let e = fit(behind, gpu, one_file).unwrap();
            assert!(e.host_layers == 0 && e.ssd_bytes > 0, "{one_file}: {e:?}");
        }
        for refused in [fit(None, gpu, true), fit(behind, 6 << 30, true)] {
            assert!(
                matches!(refused, Err(LoadError::DoesNotFit { .. })),
                "{refused:?}"
            );
        }
    }

    /// m16's header at its real sizes, and near its file's bytes: the published config's widths, and
    /// the types the file mixes.
    fn big_inkling() -> (Gguf, u64) {
        let name = "inkling2_loop";
        let mut kv = vec![("general.architecture".to_string(), Value::Str(name.into()))];
        let mut key = |k: &str, v| kv.push((format!("{name}.{k}"), v));
        for (k, v) in [
            ("block_count", 24),
            ("context_length", 1_048_576),
            ("embedding_length", 2304),
            ("attention.head_count", 24),
            ("attention.head_count_kv", 8),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("attention.sliding_window", 1024),
            ("attn_res.block_size", 6),
            ("loop.start", 6),
            ("loop.end", 18),
            ("loop.count", 3),
            ("loop.gate_rank", 64),
            ("attention.relative_length", 16),
            ("attention.relative_extent", 1024),
            ("attention.log_scale_floor", 8192),
            ("expert_count", 128),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 1152),
            ("shortconv.l_cache", 4),
            ("vocab_size_unpadded", 200_058),
            ("vocab_size", 201_024),
        ] {
            key(k, Value::U32(v));
        }
        for (k, v) in [
            ("attention.relative_clip", 8.0),
            ("attention.qk_clip", 22.6),
            ("attention.log_scale_alpha", 0.1),
            ("activation.situ_beta", 4.0),
            ("activation.situ_linear_beta", 25.0),
            ("attention.layer_norm_rms_epsilon", 1e-6),
        ] {
            key(k, Value::F32(v));
        }
        let full = |i: u64| i % 6 == 5;
        let swa = (0..24).map(|i| Value::Bool(!full(i))).collect();
        key("attention.sliding_window_pattern", Value::Arr(swa));
        let (d, q, k) = (2304, 24 * 128, 8 * 128);
        let (f32, q8) = (DType::F32, DType::Q8_0);
        let mut table: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
        let mut put = |name: String, dims: &[u64], t: DType| {
            let n = dims.iter().product();
            let (ty, bytes) = match t {
                DType::BF16 => (larch_model::gguf::BF16, 2 * n),
                t => (ggml_type(t).unwrap(), t.bytes(n)),
            };
            table.push((name, dims.to_vec(), ty, bytes));
        };
        for (s, dims, t) in [
            ("token_embd", &[d, 201_024][..], q8),
            ("token_embd_norm", &[d], f32),
            ("output", &[d, 201_024], q8),
            ("output_norm", &[d], f32),
            ("output_res_query", &[d], f32),
        ] {
            put(format!("{s}.weight"), dims, t);
        }
        for i in 0..24 {
            let mut put = |s: &str, dims: &[u64], t| put(format!("blk.{i}.{s}.weight"), dims, t);
            for (s, dims, t) in [
                ("attn_q", [d, q], q8),
                ("attn_k", [d, k], q8),
                ("attn_v", [d, k], q8),
                ("attn_output", [q, d], q8),
                ("attn_gate", [d, q], q8),
                ("attn_q_clip", [128, 24], f32),
                ("attn_sink_proj", [d, 24], DType::BF16),
                ("attn_rel", [d, 16 * 24], q8),
                ("attn_rel_bias", [16, 1024], f32),
                ("attn_rel_clip", [16, 24], f32),
                ("attn_k_conv", [4, k], f32),
                ("attn_v_conv", [4, k], f32),
                ("attn_post_conv", [4, d], f32),
                ("ffn_post_conv", [4, d], f32),
                ("ffn_gate_inp", [d, 128], f32),
            ] {
                put(s, &dims, t);
            }
            put("ffn_res_query", &[d], f32);
            put("ffn_norm", &[d], f32);
            if full(i) {
                for s in ["q", "k", "v"] {
                    put(&format!("attn_{s}_inp_norm"), &[d], f32);
                }
                put("attn_k_conv_proj", &[d, 4 * 8], DType::BF16);
                put("attn_v_conv_proj", &[d, 4 * 8], DType::BF16);
                put("attn_res_query", &[d, 3], f32);
            } else {
                put("attn_norm", &[d], f32);
                if i > 0 {
                    put("attn_res_query", &[d], f32);
                }
            }
            let (up, down) = match i < 20 {
                true => (DType::Nvfp4, DType::Nvfp4),
                false => (DType::Q5K, q8),
            };
            put("ffn_gate_up_exps", &[d, 2 * 1152, 128], up);
            put("ffn_down_exps", &[1152, d, 128], down);
            if (6..18).contains(&i) {
                put("loop_msg_query", &[d, 4], f32);
                for c in ["q", "k", "v", "ffn"] {
                    put(&format!("loop_{c}_ctrl_down"), &[2 * d, 64], f32);
                    put(&format!("loop_{c}_ctrl_gain"), &[64, d], f32);
                    put(&format!("loop_{c}_ctrl_forget"), &[64, d], f32);
                }
            }
        }
        let head = header(&kv, &table);
        let len = head.len() as u64 + table.iter().map(|t| t.3.next_multiple_of(32)).sum::<u64>();
        (Gguf::read(&head[..], len + 32).unwrap(), len)
    }

    /// m16 on the same Mac, as its load of 16 Dec 2026 read
    /// (bench/results/m16-strata-2026-12-16/larch-slots/quiet.err.txt): four state slots, and the KV
    /// that the memory after them holds. One slot more or less moves that KV by 40%.
    #[test]
    fn m16s_estimate_on_a_24_gb_mac_is_its_load() {
        let (g, len) = big_inkling();
        assert!(len.abs_diff(16_610_544_608) < 166_000_000, "{len}");
        let opts = options(std::path::Path::new("m16.gguf"), PLAIN);
        let mac = |free| machine(card(Backend::Metal, 19_063_701_504, free));
        let e = fit_estimate(&g, len, true, &opts, &mac(19_063_701_504)).unwrap();
        let kv = 846 * 524_288;
        assert!(e.kv_bytes.abs_diff(kv) < kv / 20, "{e:?}");
        assert_eq!((e.host_layers, e.ssd_bytes, e.max_seqs_fit), (0, 0, 1));
        // A 16 GB Mac holds none of it.
        let e = fit_estimate(&g, len, true, &opts, &mac(12_713_115_648));
        assert!(matches!(e, Err(LoadError::DoesNotFit { need, .. }) if need > len));
    }

    /// Experts the CPU runs take the machine's memory, beside the GPU's own part where they share it.
    #[test]
    fn host_experts_need_the_machines_memory() {
        let gb = 1u64 << 30;
        let holds = |backend, vram: u64, ram: Option<u64>| {
            let props = card(backend, vram, vram);
            let e = big_fit(Arch::Qwen4, props.clone()).unwrap();
            assert!(e.host_bytes > 5 * gb, "{e:?}");
            let others = 0;
            Machine { props, others, ram }.holds(&e)
        };
        // A 16 GB Mac's GPU takes 12 GB of the memory that the CPU's 6 GB of experts need.
        let shared = holds(Backend::Metal, 12_713_115_648, Some(16 * gb));
        let Err(LoadError::DoesNotFit { need, have }) = shared else {
            panic!("{shared:?}");
        };
        assert!(need > have && have == 16 * gb, "{need} of {have}");
        assert_eq!(holds(Backend::Metal, 12_713_115_648, Some(24 * gb)), Ok(()));
        // An 8 GB card's own memory is not the CPU's.
        assert_eq!(holds(Backend::Cuda, 8 * gb, Some(16 * gb)), Ok(()));
        assert!(holds(Backend::Cuda, 8 * gb, Some(8 * gb)).is_err());
        assert_eq!(holds(Backend::Cuda, 8 * gb, None), Ok(()));
        // An AMD card's host experts stay in the file, whose pages need not fit.
        assert_eq!(holds(Backend::Hip, 8 * gb, Some(4 * gb)), Ok(()));
    }

    /// What another app holds of an Apple GPU leaves the plan that much less.
    #[test]
    fn another_apps_gpu_memory_is_not_the_models() {
        let (g, len) = big(Arch::Qwen35Moe);
        let opts = options(std::path::Path::new("35b.gguf"), PLAIN);
        let mut m = machine(card(Backend::Metal, 19_063_701_504, 19_063_701_504));
        let quiet = fit_estimate(&g, len, true, &opts, &m).unwrap();
        m.others = 4 << 30;
        let beside = fit_estimate(&g, len, true, &opts, &m).unwrap();
        assert_eq!(quiet.host_layers, 0, "{quiet:?}");
        assert!(beside.host_layers > 0, "{beside:?}");
    }

    /// The CPU reference reports a fixed figure, and a header whose keys its tensors contradict
    /// describes no model: neither gets a verdict.
    #[test]
    fn what_it_cannot_tell_is_no_verdict() {
        let unknown = |got: Result<FitEstimate, LoadError>| match got {
            Err(LoadError::DoesNotFit { .. }) | Ok(_) => panic!("{got:?}"),
            Err(_) => {}
        };
        assert!(Machine::read(&Device::open(CPU).unwrap()).is_none());
        unknown(big_fit(
            Arch::Qwen35Moe,
            card(Backend::Cpu, 2 << 30, 2 << 30),
        ));
        let opts = options(std::path::Path::new("m.gguf"), PLAIN);
        for arch in [
            Arch::Qwen3,
            Arch::Qwen3Moe,
            Arch::Qwen35Moe,
            Arch::Qwen4,
            Arch::Inkling2Loop,
        ] {
            let file = tiny_file(arch);
            // The one backend that runs Inkling 2.
            let backend = match arch {
                Arch::Inkling2Loop => Backend::Metal,
                _ => Backend::Cuda,
            };
            let gpu = machine(card(backend, 16 << 30, 15 << 30));
            let fit = |g: &Gguf| fit_estimate(g, file.len() as u64, true, &opts, &gpu);
            assert!(fit(&Gguf::parse(&file).unwrap()).is_ok(), "{arch:?}");
            let mut crafted = 0;
            let keys = Gguf::parse(&file).unwrap().kv;
            for key in keys
                .iter()
                .filter(|(_, v)| v.as_u64().is_some())
                .map(|(k, _)| k)
            {
                for v in [u32::MAX, 1 << 31, 1 << 20] {
                    let mut g = Gguf::parse(&file).unwrap();
                    g.kv.insert(key.clone(), Value::U32(v));
                    // No overflow, whatever the key; most make no model.
                    crafted += u32::from(fit(&g).is_err());
                }
            }
            assert!(crafted > 15, "{arch:?}: {crafted}");
        }
    }
}
