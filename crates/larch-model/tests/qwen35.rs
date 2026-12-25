//! Check chunks, every arch: each row is a one-row decode, bit for bit, on the CPU reference and (an
//! ignored test) on a real GGUF and device.
//!
//! Qwen 3.5 (`qwen35`, `qwen35moe`) on the CPU reference: the generated hybrid models give the same
//! logits however a sequence's rows are split into steps (one prefill, chunks, decode steps, beside
//! another sequence), the recurrent state is per slot, resets and copies, and a hybrid model refuses
//! a step without its state. `write_tiny_ggufs` writes the generated models with a byte vocabulary
//! llama.cpp loads, for tests/oracle.rs' `model_prefill_matches_llama_cpp`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use larch_kernels::{
    Buffer, CPU, CPU_COMPUTE, DType, Device, Graph, KError, KvPool, Stream, Tensor,
};
use larch_model::gguf::{Gguf, Value, write};
use larch_model::{
    Arch, ChatTemplate, ExpertPlan, Grown, Histogram, Message, Model, ModelConfig, MoeCfg,
    MtpDrafter, PageStep, Placement, QsaPages, StateBatch, StepBatch, Taps, Tokenizer, Transformer,
    context_rows, tiny,
};
use larch_records::LoadError;

/// Rows a step may hold, and positions per sequence.
const ROWS: u32 = 64;
const BLOCK: i64 = 16;
const CTX: i64 = 512;

/// One sequence's part of a step: its slot (state and KV), the position of its first row, its
/// tokens; `decode` makes it a decode row (one token), `pad` a padding decode row (no KV write,
/// nothing attended) whose recurrent state still runs in `slot`, as the engine pads.
struct Part {
    slot: i32,
    start: i32,
    tokens: Vec<i32>,
    decode: bool,
    pad: bool,
}

impl Part {
    fn prefill(slot: i32, start: i32, tokens: &[i32]) -> Part {
        let tokens = tokens.to_vec();
        Part {
            slot,
            start,
            tokens,
            decode: false,
            pad: false,
        }
    }

    fn decode(slot: i32, start: i32, token: i32) -> Part {
        Part {
            slot,
            start,
            tokens: vec![token],
            decode: true,
            pad: false,
        }
    }
}

/// A model on one device with a KV pool of `CTX` positions per slot and room for one step's inputs.
struct Run {
    s: Stream,
    model: Transformer,
    k: Buffer,
    v: Buffer,
    input: Buffer,
    out: Buffer,
    slots: u32,
    /// The steps' [`StepBatch::check`] and `attn_splits`.
    check: bool,
    /// The step's last prefill parts that are prompt chunks beside its checks ([`StepBatch::prompt_chunks`]).
    prompts: usize,
    splits: u32,
    /// Each row's four M-RoPE positions from its position, when the steps pass `[rows, 4]`.
    planes: Option<fn(i32) -> [i32; 4]>,
    /// Added to every row's position, not to its KV index: rows apart from their index.
    shift: i32,
    /// Each slot's tokens by position, for a model's n-gram context ([`Model::embed_context`]).
    seqs: HashMap<i32, Vec<i32>>,
    /// The parents of the step's last prefill part as a draft tree (row t at its start + depth),
    /// every other part a chain; the step then passes [`StepBatch::tree_mask`].
    tree: Option<Vec<i32>>,
    /// The slots' blocks interleave in the pool (block b of slot s at b * slots + s), so no
    /// sequence's blocks are consecutive; else slot s holds blocks s * per to (s + 1) * per - 1.
    spread: bool,
    /// (slot, page) in the block tables as these ids instead: pages moved to the SSD
    /// ([`larch_model::PageStep`]).
    ghosts: HashMap<(i32, i32), i32>,
}

impl Run {
    fn new(path: &Path, dev: &Device, slots: u32) -> Run {
        Run::placed(path, dev, slots, Placement::default())
    }

    /// [`Run::new`] with the weights where `place` puts them.
    fn placed(path: &Path, dev: &Device, slots: u32, place: Placement) -> Run {
        let s = Stream::new(dev).unwrap();
        let model = Transformer::load_placed(path, dev, &s, ROWS, place).unwrap();
        Run::on(s, model, dev, slots)
    }

    /// [`Run::placed`] with the token embedding in host memory exactly when `host_embed`.
    fn embedded(path: &Path, dev: &Device, slots: u32, place: Placement, host_embed: bool) -> Run {
        let s = Stream::new(dev).unwrap();
        let model =
            Transformer::load_planned(path, dev, &s, ROWS, place, None, host_embed).unwrap();
        Run::on(s, model, dev, slots)
    }

    /// [`Run::new`] with each layer's experts where `plan` puts them.
    fn cached(path: &Path, dev: &Device, slots: u32, plan: &ExpertPlan) -> Run {
        let s = Stream::new(dev).unwrap();
        let model = Transformer::load_cached(path, dev, &s, ROWS, plan).unwrap();
        Run::on(s, model, dev, slots)
    }

    /// A model of `rows` rows a step (past [`ROWS`]) on one device, as [`Run::new`].
    fn wide(path: &Path, dev: &Device, slots: u32, rows: u32) -> Run {
        let s = Stream::new(dev).unwrap();
        let model = Transformer::load_placed(path, dev, &s, rows, Placement::default()).unwrap();
        Run::on_rows(s, model, dev, slots, rows)
    }

    /// The loaded `model`'s state, KV pool and inputs.
    fn on(s: Stream, model: Transformer, dev: &Device, slots: u32) -> Run {
        Run::on_rows(s, model, dev, slots, ROWS)
    }

    /// [`Run::on`] with inputs for a model of `rows` rows a step.
    fn on_rows(s: Stream, mut model: Transformer, dev: &Device, slots: u32, rows: u32) -> Run {
        if model.config().arch.hybrid() {
            model.alloc_state(&s, slots).unwrap();
            model.alloc_checks(&s, Transformer::CHECK_SLOTS).unwrap();
            assert_eq!(model.state_slots(), slots);
        }
        let c = model.config().clone();
        let kv = DType::F16.bytes(
            u64::from(c.n_layers * c.n_kv_heads * c.head_dim) * (u64::from(slots) * CTX as u64),
        );
        let blocks = (CTX / BLOCK) as usize * slots as usize;
        let rows = rows as usize;
        let input = Buffer::alloc(dev, ((12 * rows + blocks + 8) * 4) as u64).unwrap();
        let out = Buffer::alloc(dev, (rows * c.vocab as usize * 4) as u64).unwrap();
        Run {
            k: Buffer::alloc(dev, kv).unwrap(),
            v: Buffer::alloc(dev, kv).unwrap(),
            s,
            model,
            input,
            out,
            slots,
            check: false,
            prompts: 0,
            splits: 0,
            planes: None,
            shift: 0,
            seqs: HashMap::new(),
            tree: None,
            spread: false,
            ghosts: HashMap::new(),
        }
    }

    /// This run with its hybrid's checks snapshotting into spares, as on a backend without the
    /// tree ops, its state zeroed.
    fn unfolded(mut self) -> Run {
        self.model.set_check_fold(false);
        if self.model.config().arch.hybrid() {
            self.model
                .alloc_checks(&self.s, Transformer::CHECK_SLOTS)
                .unwrap();
            assert!(!self.model.tree_checks());
        }
        self
    }

    /// The steps' pool's blocks.
    fn n_blocks(&self) -> u32 {
        (CTX / BLOCK) as u32 * self.slots
    }

    /// The K and V of slot `slot`'s positions `from` to positions `to`, one `ops::kv_copy` per
    /// move, as the engine moves a kept branch's.
    fn kv_move(&mut self, slot: i32, moves: &[(i32, i32)]) {
        let c = self.model.config().clone();
        let pool = KvPool {
            k: &self.k,
            v: &self.v,
            n_blocks: self.n_blocks(),
            block_tokens: BLOCK as u32,
            n_layers: c.n_layers,
            n_kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            dtype: DType::F16,
        };
        let at = |p: i32| slot * CTX as i32 + p;
        for &(f, t) in moves {
            self.s.upload(&self.input, 0, &[at(f), at(t)]).unwrap();
            let from = Tensor::new(&self.input, 0, DType::I32, &[1]).unwrap();
            let to = Tensor::new(&self.input, 4, DType::I32, &[1]).unwrap();
            larch_kernels::ops::kv_copy(&self.s, &from, &to, &pool).unwrap();
        }
    }

    /// [`Model::sync_pages`] on the steps' pool.
    fn sync_pages(&mut self, step: &PageStep) -> Result<bool, KError> {
        let c = self.model.config().clone();
        let pool = KvPool {
            k: &self.k,
            v: &self.v,
            n_blocks: self.n_blocks(),
            block_tokens: BLOCK as u32,
            n_layers: c.n_layers,
            n_kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            dtype: DType::F16,
        };
        self.model.sync_pages(&self.s, &pool, step)
    }

    /// Pool block `b` of `slot`'s pages, as the steps place them.
    fn block_of(&self, slot: i32, b: i32) -> i32 {
        let per = (CTX / BLOCK) as i32;
        match self.spread {
            true => b * self.slots as i32 + slot,
            false => slot * per + b,
        }
    }

    /// One step over `parts` (decode parts first): every row's logits, in row order.
    fn step(&mut self, parts: &[Part]) -> Vec<Vec<f32>> {
        self.step_with(parts, true).unwrap()
    }

    /// [`Run::step`] through `forward_state`, or through `forward` (no state) when `state` is false.
    fn step_with(&mut self, parts: &[Part], state: bool) -> Result<Vec<Vec<f32>>, KError> {
        self.step_by(parts, |m, s, b, st, kv, l| match state {
            true => m.forward_state(s, b, st, kv, l, None),
            false => m.forward(s, b, kv, l),
        })
    }

    /// [`Run::step`] with `run` in place of the forward pass: a graph's capture or replay.
    fn step_by(
        &mut self,
        parts: &[Part],
        run: impl FnOnce(
            &mut Transformer,
            &Stream,
            &StepBatch,
            &StateBatch,
            &KvPool,
            &Tensor,
        ) -> Result<(), KError>,
    ) -> Result<Vec<Vec<f32>>, KError> {
        let per = CTX / BLOCK;
        let (dec, pre): (Vec<&Part>, Vec<&Part>) = parts.iter().partition(|p| p.decode);
        assert!(dec.iter().all(|p| p.tokens.len() == 1));
        let seqs: Vec<&Part> = dec.iter().chain(&pre).copied().collect();
        let tokens: Vec<i32> = seqs.iter().flat_map(|p| p.tokens.clone()).collect();
        // Each row's parent in its part: the tree's for the last prefill part, else the row before.
        let last = seqs.len() - 1;
        let parent: Vec<Vec<i32>> = (seqs.iter().enumerate())
            .map(|(i, p)| match &self.tree {
                Some(t) if i == last && !p.decode => t.clone(),
                _ => (-1..p.tokens.len() as i32 - 1).collect(),
            })
            .collect();
        let depth = |ps: &[i32], t: usize| {
            let (mut d, mut at) = (0, ps[t]);
            while at >= 0 {
                (d, at) = (d + 1, ps[at as usize]);
            }
            d
        };
        let pos: Vec<i32> = (seqs.iter().zip(&parent))
            .flat_map(|(p, ps)| (0..p.tokens.len()).map(move |t| p.start + depth(ps, t)))
            .collect();
        // On a tree's step, each prefill row's mask over its part: its ancestors and itself.
        let mask: Vec<i32> = (seqs.iter().zip(&parent))
            .filter(|(p, _)| self.tree.is_some() && !p.decode)
            .flat_map(|(_, ps)| {
                (0..ps.len()).map(|t| {
                    let (mut bits, mut at) = (0u32, t as i32);
                    while at >= 0 {
                        (bits, at) = (bits | 1 << at, ps[at as usize]);
                    }
                    bits as i32
                })
            })
            .collect();
        let pos: Vec<i32> = pos.into_iter().map(|p| p + self.shift).collect();
        let (pos, pos_shape) = match self.planes {
            Some(f) => {
                let n = pos.len() as i64;
                (pos.into_iter().flat_map(f).collect(), vec![n, 4])
            }
            None => (pos.clone(), vec![pos.len() as i64]),
        };
        let (slots_n, spread) = (self.slots as i32, self.spread);
        let block_of = move |slot: i32, b: i32| match spread {
            true => b * slots_n + slot,
            false => slot * per as i32 + b,
        };
        let slot_ids: Vec<i32> = seqs
            .iter()
            .flat_map(|p| {
                (p.start..).take(p.tokens.len()).map(move |q| match p.pad {
                    true => -1,
                    false => block_of(p.slot, q / BLOCK as i32) * BLOCK as i32 + q % BLOCK as i32,
                })
            })
            .collect();
        let ghosts = &self.ghosts;
        let table: Vec<i32> = seqs
            .iter()
            .flat_map(|p| {
                (0..per as i32).map(move |b| match ghosts.get(&(p.slot, b)) {
                    Some(&g) => g,
                    None => block_of(p.slot, b),
                })
            })
            .collect();
        let rows = tokens.len() as i64;
        let all: Vec<i32> = (0..rows as i32).collect();
        let lens: Vec<i32> = dec
            .iter()
            .map(|p| if p.pad { 0 } else { p.start + 1 })
            .collect();
        let starts: Vec<i32> = pre.iter().map(|p| p.start).collect();
        let q_lens: Vec<i32> = pre.iter().map(|p| p.tokens.len() as i32).collect();
        let slots: Vec<i32> = seqs.iter().map(|p| p.slot).collect();
        let state_lens: Vec<i32> = seqs.iter().map(|p| p.tokens.len() as i32).collect();
        let n = seqs.len() as i64;
        let parts: [(&[i32], Vec<i64>); 12] = [
            (&tokens, vec![rows]),
            (&pos, pos_shape),
            (&slot_ids, vec![rows]),
            (&table, vec![n, per]),
            (&lens, vec![lens.len() as i64]),
            (&starts, vec![starts.len() as i64]),
            (&q_lens, vec![q_lens.len() as i64]),
            (&all, vec![rows]),
            (&slots, vec![n]),
            (&state_lens, vec![n]),
            (&mask, vec![mask.len() as i64]),
            (&[], vec![0]),
        ];
        let mut at = 0;
        let mut t = Vec::new();
        for (data, shape) in &parts {
            self.s.upload(&self.input, at, data).unwrap();
            t.push(Tensor::new(&self.input, at, DType::I32, shape).unwrap());
            at += data.len() as u64 * 4;
        }
        let batch = StepBatch {
            token_ids: t[0],
            positions: t[1],
            slot_ids: t[2],
            decode_rows: dec.len() as u32,
            prefill_rows: (rows - dec.len() as i64) as u32,
            block_table: t[3],
            seq_lens: t[4],
            prefill_q_start: t[5],
            prefill_q_len: t[6],
            logits_rows: t[7],
            attn_splits: self.splits,
            check: self.check,
            tree_mask: self.tree.as_ref().map(|_| t[10]),
            prompt_chunks: self.prompts as u32,
            prompt_rows: pre[pre.len() - self.prompts..]
                .iter()
                .map(|p| p.tokens.len() as u32)
                .sum(),
        };
        let batch_state = StateBatch {
            slots: t[8],
            q_lens: t[9],
        };
        let c = self.model.config().clone();
        let pool = KvPool {
            k: &self.k,
            v: &self.v,
            n_blocks: (per * i64::from(self.slots)) as u32,
            block_tokens: BLOCK as u32,
            n_layers: c.n_layers,
            n_kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            dtype: DType::F16,
        };
        let vocab = c.vocab as usize;
        let logits = Tensor::new(&self.out, 0, DType::F32, &[rows, vocab as i64]).unwrap();
        // The engine's host steps before each pass, eager or replayed: a host embedding's rows and
        // each row's n-gram context, a padding row's its own token alone.
        self.model.embed_tokens(&self.s, &tokens)?;
        let (n, block) = (self.model.context_tokens(), self.model.pool_block());
        let (mut context, mut pooled) = (Vec::new(), Vec::new());
        for p in &seqs {
            let at = p.start as usize..p.start as usize + p.tokens.len();
            // A pooled key ropes to its block's first position, as the row's own planes say there.
            let first = |q: usize| {
                let q = (q + 1)
                    .checked_sub(block.max(1))
                    .map_or(0, |q| q as i32 + self.shift);
                self.planes.map_or([q; 4], |f| f(q))
            };
            pooled.extend(at.clone().map(first));
            if p.pad {
                context.extend(context_rows(&p.tokens, 0..1, n));
                continue;
            }
            let seq = self.seqs.entry(p.slot).or_default();
            seq.resize(at.start, -1);
            seq.extend(&p.tokens);
            context.extend(context_rows(seq, at, n));
        }
        let host = larch_model::HostRows {
            context: &context,
            pooled: &pooled,
            block_table: &table,
            table_width: per as usize,
            decode_lens: &lens,
            prefill_q_start: &starts,
            prefill_q_len: &q_lens,
        };
        self.model.host_rows(&self.s, &host)?;
        run(
            &mut self.model,
            &self.s,
            &batch,
            &batch_state,
            &pool,
            &logits,
        )?;
        let mut l = vec![0f32; rows as usize * vocab];
        self.s.download(&self.out, 0, &mut l).unwrap();
        Ok(l.chunks(vocab).map(<[f32]>::to_vec).collect())
    }

    /// [`Run::sequence`] in a reset `slot`, its rows' four positions from `planes`.
    fn planes_at(
        &mut self,
        slot: i32,
        tokens: &[i32],
        planes: fn(i32) -> [i32; 4],
        chunk: usize,
    ) -> Vec<Vec<f32>> {
        self.model.reset_state(&self.s, slot as u32).unwrap();
        self.planes = Some(planes);
        let out = self.sequence(slot, tokens, chunk);
        self.planes = None;
        out
    }

    /// `tokens` from position 0 in slot `slot`, `chunk` rows per prefill step, or one decode step
    /// per token with `chunk` 0: every position's logits.
    fn sequence(&mut self, slot: i32, tokens: &[i32], chunk: usize) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        let step = chunk.max(1);
        for (i, c) in tokens.chunks(step).enumerate() {
            let start = (i * step) as i32;
            out.extend(self.step(&[if chunk == 0 {
                Part::decode(slot, start, c[0])
            } else {
                Part::prefill(slot, start, c)
            }]));
        }
        out
    }
}

fn model_file(arch: Arch, name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("larch-{name}-{}.gguf", std::process::id()));
    std::fs::write(&path, tiny::gguf(arch, 7)).unwrap();
    path
}

/// GPU 0, or none where this build lists no GPU it can use (below the floor, an old driver); any
/// other error opening it fails the test, which would else pass without its GPU half.
fn gpu() -> Option<Device> {
    if larch_kernels::device_count().unwrap() == 0 {
        return None;
    }
    match Device::open(0) {
        Err(KError::Unsupported | KError::Driver { .. }) => None,
        d => Some(d.unwrap()),
    }
}

/// [`gpu`] where it is Metal's.
fn metal() -> Option<Device> {
    gpu().filter(|d| d.props().unwrap().backend == larch_kernels::Backend::Metal)
}

fn tokens(n: usize, seed: i32) -> Vec<i32> {
    (0..n as i32)
        .map(|i| (i * 37 + seed * 11 + 5) % tiny::VOCAB as i32)
        .collect()
}

/// `a` and `b` are the same logits, bit for bit, and not trivially so.
fn same(a: &[Vec<f32>], b: &[Vec<f32>], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    assert!(
        a.iter().flatten().all(|x| x.is_finite()),
        "{what}: not finite"
    );
    assert!(a.iter().flatten().any(|&x| x != 0.0), "{what}: all zero");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(x == y, "{what}: row {i} differs");
    }
}

/// The fused layer entries (larch.h ABI 4) give the unfused ops' logits bit for bit on both CPU devices: every
/// arch's generated model over a prefill, decode steps and a step of two decode rows, all fused against none, and
/// the MoE models again with their first layer's experts in host memory. Qwen 4 takes the MoE block's entries in
/// their hyper-connected forms (ABI 6). Every entry refused
/// ([`Transformer::refuse_fused`]) gives them too, and so does the mix sm_86/89's H2 route leaves
/// ([`Transformer::refuse_h2_fused`]: gate_up and attn_in fused, the entries with an mmvq projection refused).
#[test]
fn fused_entries_give_the_unfused_logits() {
    let archs = [
        Arch::Qwen4,
        Arch::Qwen35Moe,
        Arch::Qwen35,
        Arch::Qwen3Moe,
        Arch::Qwen3,
        Arch::Qwen2,
        Arch::Llama,
    ];
    for arch in archs {
        let path = model_file(arch, &format!("fused-{arch:?}"));
        let moe = matches!(arch, Arch::Qwen4 | Arch::Qwen35Moe | Arch::Qwen3Moe);
        let hosts: &[u32] = if moe { &[0, 1] } else { &[0] };
        let runs = [CPU, CPU_COMPUTE].map(|o| hosts.iter().map(move |&h| (o, h)));
        for (ordinal, host) in runs.into_iter().flatten() {
            let dev = Device::open(ordinal).unwrap();
            let place = Placement {
                cpu_expert_layers: host,
                ..Placement::default()
            };
            let logits = |fused, refuse, h2| {
                let s = Stream::new(&dev).unwrap();
                let mut model = Transformer::load_placed(&path, &dev, &s, ROWS, place).unwrap();
                model.set_fused(Some(fused));
                model.refuse_fused(refuse);
                model.refuse_h2_fused(h2);
                let mut run = Run::on(s, model, &dev, 2);
                let toks = tokens(6, 3);
                let mut out = run.sequence(0, &toks[..3], 3);
                for (i, &t) in toks[3..5].iter().enumerate() {
                    out.extend(run.step(&[Part::decode(0, 3 + i as i32, t)]));
                }
                out.extend(run.step(&[Part::decode(0, 5, toks[5]), Part::decode(1, 0, toks[0])]));
                // Without this the arms could run the same ops and agree.
                let ran = run.model.fused_calls();
                assert_eq!(ran > 0, fused && !refuse, "{arch:?}: {ran} fused calls");
                out
            };
            let what = format!("{arch:?} on {ordinal}, {host} host layers");
            let unfused = logits(false, false, false);
            same(&logits(true, false, false), &unfused, &what);
            same(
                &logits(true, true, false),
                &unfused,
                &format!("{what}, every entry refused"),
            );
            same(
                &logits(true, false, true),
                &unfused,
                &format!("{what}, the H2 route's refusals"),
            );
        }
        std::fs::remove_file(path).unwrap();
    }
}

/// A mixed layer (`larch repack --cold-fraction`) runs its routed experts as their ops, since no fused entry
/// reads cold experts, so its shared expert's activation comes with the route: with the shared expert inside the
/// routed passes where it may ([`Transformer::set_moe_shared`], Metal's default), a step of 3 decode rows over a
/// qwen35moe file with every layer mixed gives the unfused logits bit for bit on both CPU devices.
#[test]
fn a_mixed_layer_makes_its_shared_activation_with_its_route() {
    let src = model_file(Arch::Qwen35Moe, "mixed-shared-src");
    let dst = src.with_extension("cold.gguf");
    let len = std::fs::metadata(&src).unwrap().len();
    let hist = Histogram::uniform(len, tiny::LAYERS, tiny::EXPERTS);
    let layers: Vec<u32> = (0..tiny::LAYERS).collect();
    larch_model::q2k::repack_cold(&src, &dst, &layers, 0.5, &hist).unwrap();
    for ordinal in [CPU, CPU_COMPUTE] {
        let dev = Device::open(ordinal).unwrap();
        let logits = |fused: bool| {
            let s = Stream::new(&dev).unwrap();
            let mut model =
                Transformer::load_placed(&dst, &dev, &s, ROWS, Placement::default()).unwrap();
            model.set_fused(Some(fused));
            model.set_moe_shared(fused);
            let mut run = Run::on(s, model, &dev, 3);
            let mut out = Vec::new();
            for slot in 0..3 {
                out.extend(run.sequence(slot, &tokens(3, slot), 3));
            }
            let toks = tokens(2, 9);
            for (i, &t) in toks.iter().enumerate() {
                let rows: Vec<_> = (0..3)
                    .map(|slot| Part::decode(slot, 3 + i as i32, t))
                    .collect();
                out.extend(run.step(&rows));
            }
            out
        };
        same(
            &logits(true),
            &logits(false),
            &format!("mixed layers on {ordinal}"),
        );
    }
    std::fs::remove_file(src).unwrap();
    std::fs::remove_file(dst).unwrap();
}

/// A plan for the SSD expert store that keeps `resident` of each layer's experts in memory.
fn store_plan(resident: &[&[u32]]) -> ExpertPlan {
    ExpertPlan {
        resident: resident.iter().map(|r| r.to_vec()).collect(),
        dynamic: false,
        store: true,
    }
}

/// The SSD expert store runs every MoE arch as its whole load, bit for bit, on the CPU reference,
/// fused and not: a prompt in chunks (whose picks outnumber the slots: the temporary area), decode
/// steps (on the slots, a missing expert read from the file over the coldest one), two decode rows
/// and a decode row beside a chunk, without read-ahead, with it (layer 1's guessed experts read
/// during layer 0, and a long chunk's layer 1 experts in the file), and with the device check (the
/// route on the device, which asks the answering thread for a missing expert) beside a long
/// chunk's read-ahead. Each layer keeps 2 or 3 of its 4 experts. On the optimized CPU
/// device the decode steps are bit for bit too; its prompts are not, since its `mmvq_id_mixed` sums
/// cold pairs in double (larch.h promises `mmvq_id`'s bytes on the reference and CUDA only).
#[test]
fn the_expert_store_runs_as_the_whole_load() {
    for arch in [Arch::Qwen3Moe, Arch::Qwen35Moe, Arch::Qwen4] {
        let path = model_file(arch, &format!("store-{arch:?}"));
        for (ordinal, fused) in [CPU, CPU_COMPUTE]
            .into_iter()
            .flat_map(|o| [(o, false), (o, true)])
        {
            let dev = Device::open(ordinal).unwrap();
            let reference = ordinal == CPU;
            let run = |plan: Option<&ExpertPlan>, ahead: bool, check: bool, chunk: bool| {
                let s = Stream::new(&dev).unwrap();
                let mut model = match plan {
                    Some(p) => Transformer::load_cached(&path, &dev, &s, ROWS, p),
                    None => Transformer::load_placed(&path, &dev, &s, ROWS, Placement::default()),
                }
                .unwrap();
                model.set_fused(Some(fused));
                model.set_store_ahead(ahead);
                model.set_store_chunk_ahead(chunk);
                model.set_store_check(&dev, check).unwrap();
                let mut r = Run::on(s, model, &dev, 2);
                let mut got = r.sequence(1, &tokens(8, 2), 0);
                if reference {
                    got.extend(r.sequence(0, &tokens(20, 1), 7));
                    got.extend(r.step(&[Part::decode(0, 20, 9), Part::decode(1, 8, 4)]));
                    let beside = [Part::decode(0, 21, 3), Part::prefill(1, 9, &tokens(3, 3))];
                    got.extend(r.step(&beside));
                }
                r.model.step_status().unwrap();
                (got, r.model.store_stats())
            };
            let (want, none) = run(None, false, false, false);
            assert_eq!(none, None);
            let kept: [&[&[u32]]; 2] = [&[&[0, 1], &[3, 2]], &[&[2, 0, 1], &[1, 3, 0]]];
            let modes = [
                (false, false, false),
                (true, false, true),
                (false, true, true),
            ];
            for (resident, (ahead, check, chunk)) in
                kept.into_iter().flat_map(|r| modes.map(|m| (r, m)))
            {
                let (got, stats) = run(Some(&store_plan(resident)), ahead, check, chunk);
                let what = format!(
                    "{arch:?} on {ordinal}, fused {fused}, {resident:?} kept, read-ahead {ahead}, \
                     device check {check}, long chunks' read-ahead {chunk}"
                );
                same(&got, &want, &what);
                let st = stats.expect("a store");
                let all = st.misses > 0 && st.hits > 0 && (st.temp_reads > 0 || !reference);
                assert!(all, "{what}: the steps miss nothing ({st:?})");
                assert_eq!(st.ahead_reads > 0, ahead, "{what}: {st:?}");
                // The reference's prompt runs in long chunks (7 rows of 2 picks: 14 of 4 experts),
                // whose layer 0 reads layer 1's experts in the file ahead, and layer 1 picks some.
                let long = chunk && reference;
                assert_eq!(st.chunk_ahead > 0, long, "{what}: {st:?}");
                assert_eq!(st.chunk_ahead_used > 0, long, "{what}: {st:?}");
                // The check asks only for missing experts, each ask reading at least one.
                assert_eq!(st.asks > 0, check, "{what}: {st:?}");
                assert!(st.asks <= st.reads, "{what}: {st:?}");
            }
        }
        std::fs::remove_file(&path).unwrap();
    }
}

/// A failed answer of the device check fails its step and every one after it: with the model file
/// truncated under the load, the answering thread cannot read a missing expert, so the step fails
/// (at its next store layer, or by its status once its results are back), and so does every step
/// after it (the store no longer trusts its slots).
#[test]
fn a_failed_answer_fails_the_step_and_every_one_after() {
    let path = model_file(Arch::Qwen3Moe, "store-check-fails");
    let dev = Device::open(CPU).unwrap();
    let mut run = Run::cached(&path, &dev, 2, &store_plan(&[&[0, 1], &[3, 2]]));
    run.model.set_store_check(&dev, true).unwrap();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(0).unwrap();
    let mut failed = None;
    for (pos, &t) in tokens(16, 5).iter().enumerate() {
        let step = run.step_with(&[Part::decode(0, pos as i32, t)], true);
        if let Err(e) = step.and_then(|_| run.model.step_status()) {
            failed = Some(e);
            break;
        }
    }
    assert_eq!(failed, Some(KError::InvalidArg), "no step missed an expert");
    let next = run.step_with(&[Part::decode(0, 16, 1)], true);
    assert_eq!(next.err(), Some(KError::InvalidArg));
    assert_eq!(run.model.step_status(), Err(KError::InvalidArg));
    std::fs::remove_file(&path).unwrap();
}

/// Runs decode steps of slot 0 from position 0 until one fails: every row's logits before it, and
/// its error.
fn decode_until_failed(run: &mut Run, steps: usize) -> (Vec<Vec<f32>>, Option<KError>) {
    let mut out = Vec::new();
    for (pos, &t) in tokens(steps, 5).iter().enumerate() {
        let step = run.step_with(&[Part::decode(0, pos as i32, t)], true);
        match step.and_then(|l| run.model.step_status().map(|()| l)) {
            Ok(l) => out.extend(l),
            Err(e) => return (out, Some(e)),
        }
    }
    (out, None)
}

/// A model file written over in place while the store reads it, with another model of the same
/// layout and length, fails the step that misses an expert, on the host steps and under the device
/// check: its experts among the loaded weights would answer wrongly with no error.
#[test]
fn a_model_file_written_over_fails_the_store() {
    let path = model_file(Arch::Qwen3Moe, "store-overwritten");
    let dev = Device::open(CPU).unwrap();
    for check in [false, true] {
        std::fs::write(&path, tiny::gguf(Arch::Qwen3Moe, 7)).unwrap();
        // Written long before the load: file times may be only milliseconds fine.
        let hour = std::time::Duration::from_secs(3600);
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_modified(std::time::SystemTime::now() - hour)
            .unwrap();
        let mut run = Run::cached(&path, &dev, 2, &store_plan(&[&[0, 1], &[3, 2]]));
        run.model.set_store_check(&dev, check).unwrap();
        std::fs::write(&path, tiny::gguf(Arch::Qwen3Moe, 8)).unwrap();
        let (_, failed) = decode_until_failed(&mut run, 16);
        assert_eq!(failed, Some(KError::InvalidArg), "device check {check}");
    }
    std::fs::remove_file(&path).unwrap();
}

/// A host step whose read fails leaves the store failed: the slot it moved never got its expert, so
/// no later step may run on it, not even once the file reads again. Nor does a new device check
/// clear a failure, whose tables would name that slot as good.
#[test]
fn a_failed_read_fails_every_step_after_it() {
    let path = model_file(Arch::Qwen3Moe, "store-read-fails");
    let dev = Device::open(CPU).unwrap();
    let whole = std::fs::read(&path).unwrap();
    let written = std::fs::metadata(&path).unwrap().modified().unwrap();
    for check in [false, true] {
        let mut run = Run::cached(&path, &dev, 2, &store_plan(&[&[0, 1], &[3, 2]]));
        run.model.set_store_check(&dev, check).unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(0).unwrap();
        let (_, failed) = decode_until_failed(&mut run, 16);
        assert_eq!(failed, Some(KError::InvalidArg), "device check {check}");
        std::fs::write(&path, &whole).unwrap();
        file.set_modified(written).unwrap();
        assert_eq!(run.model.step_status(), Err(KError::InvalidArg));
        let again = run.step_with(&[Part::decode(0, 0, tokens(1, 5)[0])], true);
        assert_eq!(again.err(), Some(KError::InvalidArg), "after it");
        let prompt = run.step_with(&[Part::prefill(1, 0, &tokens(8, 2))], true);
        assert_eq!(prompt.err(), Some(KError::InvalidArg), "a prompt after it");
        let anew = run.model.set_store_check(&dev, true);
        assert_eq!(anew, Err(KError::InvalidArg), "a new check");
    }
    std::fs::remove_file(&path).unwrap();
}

/// An answer the device stops waiting for fails its step and every one after it, as a failed one
/// does: with no wait, the device gives up on its first poll, before the answering thread has read
/// the expert, so the step fails with `Timeout` (the engine's fault for it), and so does every step
/// after it.
#[test]
fn a_timed_out_answer_fails_the_step_and_every_one_after() {
    let path = model_file(Arch::Qwen3Moe, "store-check-times-out");
    let dev = Device::open(CPU).unwrap();
    let mut run = Run::cached(&path, &dev, 2, &store_plan(&[&[0, 1], &[3, 2]]));
    run.model.set_store_wait(std::time::Duration::ZERO);
    run.model.set_store_check(&dev, true).unwrap();
    let mut failed = None;
    for (pos, &t) in tokens(16, 5).iter().enumerate() {
        let step = run.step_with(&[Part::decode(0, pos as i32, t)], true);
        if let Err(e) = step.and_then(|_| run.model.step_status()) {
            failed = Some((e, pos as i32, t));
            break;
        }
    }
    let Some((e, pos, t)) = failed else {
        panic!("no step missed an expert");
    };
    assert_eq!(e, KError::Timeout);
    // The same step again, and the step after it.
    let again = run.step_with(&[Part::decode(0, pos, t)], true);
    assert_eq!(again.err(), Some(KError::Timeout));
    assert_eq!(run.model.step_status(), Err(KError::Timeout));
    std::fs::remove_file(&path).unwrap();
}

/// The store's check steps give each row its one-row decode's logits, bit for bit: a check chunk's
/// picks outnumber the slots and run through the temporary area, each decode row on the slots.
#[test]
fn a_stored_check_chunk_is_decode_bit_for_bit() {
    for arch in [Arch::Qwen3Moe, Arch::Qwen35Moe, Arch::Qwen4] {
        let what = format!("{arch:?} stored");
        let path = model_file(arch, &format!("check-store-{arch:?}"));
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::cached(&path, &dev, 3, &store_plan(&[&[0, 1], &[3, 2]]));
        std::fs::remove_file(&path).unwrap();
        check_chunks_match_decode(&mut run, &what);
        let st = run.model.store_stats().unwrap();
        assert!(st.misses > 0 && st.temp_steps > 0, "{what}: {st:?}");
    }
}

/// The store keeps its routing profile beside the model: a load that never steps writes none, and
/// one that steps writes, when it drops, the counts it started from plus each routed row's picks,
/// in every layer (a prompt in chunks, through the temporary area, and decode steps on the slots).
#[test]
fn the_expert_store_records_its_routing_profile() {
    for arch in [Arch::Qwen3Moe, Arch::Qwen35Moe, Arch::Qwen4] {
        let path = model_file(arch, &format!("store-profile-{arch:?}"));
        let hist = Histogram::path(&path);
        let len = std::fs::metadata(&path).unwrap().len();
        let (layers, experts) = (tiny::LAYERS, tiny::EXPERTS);
        let mut base = Histogram::uniform(len, layers, experts);
        base.counts.fill(3);
        let dev = Device::open(CPU).unwrap();
        let load = || {
            let mut run = Run::cached(&path, &dev, 2, &store_plan(&[&[0, 1], &[3, 2]]));
            run.model
                .record_store_routes(hist.clone(), base.clone())
                .unwrap();
            run
        };
        drop(load());
        assert!(
            !hist.exists(),
            "{arch:?}: a load that never stepped wrote a profile"
        );
        let mut run = load();
        run.sequence(0, &tokens(6, 1), 3);
        run.sequence(1, &tokens(4, 2), 0);
        drop(run);
        let got = Histogram::read(&hist, len, layers, experts).expect("a whole profile");
        let picks = 10 * u64::from(tiny::EXPERTS_USED);
        for (l, (c, b)) in got
            .counts
            .chunks(experts as usize)
            .zip(base.counts.chunks(experts as usize))
            .enumerate()
        {
            assert!(
                c.iter().zip(b).all(|(c, b)| c >= b),
                "{arch:?} layer {l}: {c:?}"
            );
            let added = c.iter().sum::<u64>() - b.iter().sum::<u64>();
            assert_eq!(added, picks, "{arch:?} layer {l}: {c:?}");
        }
        std::fs::remove_file(&hist).unwrap();
        std::fs::remove_file(&path).unwrap();
    }
}

/// Qwen 4's fused mix steps (`LARCH_HC_FUSE`: a block's posts deferred into the next mix's
/// `larch_hc_post_norm`, silu in the down projection's `larch_mmvq_silu`) give the unfused logits bit for
/// bit on both CPU devices and on GPU 0 where there is one (Metal's fused kernels): a prefill, decode
/// steps and a step of two decode rows, with the first layer's experts on the device and in host
/// memory, with the ABI 4 fused entries on and off, and with every fused call refused (the ops a
/// backend without the steps runs).
#[test]
fn fused_mix_steps_give_the_unfused_logits() {
    let path = model_file(Arch::Qwen4, "hc-fuse");
    let ordinals = [CPU, CPU_COMPUTE].into_iter().chain(gpu().map(|_| 0));
    for (ordinal, host) in ordinals.flat_map(|o| [0, 1].map(|h| (o, h))) {
        let dev = Device::open(ordinal).unwrap();
        let place = Placement {
            cpu_expert_layers: host,
            ..Placement::default()
        };
        let logits = |hc_fuse, fused, refuse| {
            let s = Stream::new(&dev).unwrap();
            let mut model = Transformer::load_placed(&path, &dev, &s, ROWS, place).unwrap();
            model.set_hc_fuse(hc_fuse);
            model.set_fused(Some(fused));
            model.refuse_fused(refuse);
            let mut run = Run::on(s, model, &dev, 2);
            let toks = tokens(6, 3);
            let mut out = run.sequence(0, &toks[..3], 3);
            for (i, &t) in toks[3..5].iter().enumerate() {
                out.extend(run.step(&[Part::decode(0, 3 + i as i32, t)]));
            }
            out.extend(run.step(&[Part::decode(0, 5, toks[5]), Part::decode(1, 0, toks[0])]));
            let (ran, on) = (run.model.fused_calls(), (hc_fuse || fused) && !refuse);
            // The CPU devices have every fused call; a GPU's backend may lack the mix steps.
            let fine = if on {
                ran > 0 || ordinal == 0
            } else {
                ran == 0
            };
            assert!(fine, "{hc_fuse} {fused} {refuse}: {ran} fused calls");
            out
        };
        for fused in [false, true] {
            let what = format!("on {ordinal}, {host} host layers, fused entries {fused}");
            let unfused = logits(false, fused, false);
            same(&logits(true, fused, false), &unfused, &what);
            same(
                &logits(true, fused, true),
                &unfused,
                &format!("{what}, every fused call refused"),
            );
        }
    }
    std::fs::remove_file(path).unwrap();
}

/// On Metal a load with host-expert layers still wraps the file: the host experts sit in the gaps
/// between the wraps, copied from the map to the CPU device. It computes the logits of the same
/// layers uploaded, bit for bit (a stream pool from a row count no step reaches makes the load
/// upload, and changes no step):
///   cargo test -p larch-model --test qwen35 -- --ignored host_layers_keep
#[test]
#[ignore = "needs a Metal GPU"]
fn host_layers_keep_the_metal_map() {
    let dev = metal().expect("a Metal GPU");
    for arch in [Arch::Qwen4, Arch::Qwen35Moe, Arch::Qwen3Moe] {
        let path = model_file(arch, &format!("metal-host-{arch:?}"));
        for host in [1, 99] {
            let logits = |stream_rows| {
                let place = Placement {
                    cpu_expert_layers: host,
                    stream_rows,
                };
                let s = Stream::new(&dev).unwrap();
                let model = Transformer::load_placed(&path, &dev, &s, ROWS, place).unwrap();
                let mapped = model.file_mapped();
                // Host layers keep the experts native, so the fit after the load takes an upload's
                // margin, not a planes load's.
                assert!(!model.expert_planes(), "{arch:?}: host layers load planes");
                let mut run = Run::on(s, model, &dev, 2);
                let toks = tokens(6, 3);
                let mut out = run.sequence(0, &toks[..3], 3);
                for (i, &t) in toks[3..5].iter().enumerate() {
                    out.extend(run.step(&[Part::decode(0, 3 + i as i32, t)]));
                }
                out.extend(run.step(&[Part::decode(0, 5, toks[5]), Part::decode(1, 0, toks[0])]));
                (mapped, out)
            };
            let what = format!("{arch:?}, {host} host layers");
            let (mapped, got) = logits(0);
            let (uploaded, want) = logits(u32::MAX);
            assert!(
                mapped && !uploaded,
                "{what}: mapped {mapped}, uploaded {uploaded}"
            );
            same(&got, &want, &what);
        }
        std::fs::remove_file(path).unwrap();
    }
}

/// The hybrid MoE with its token embedding in host memory computes what the device's does, bit
/// for bit: a prefill, chunks and decode steps of two sequences, beside a host-expert layer.
#[test]
fn a_host_embedding_runs_the_hybrid_as_the_device_one() {
    let path = model_file(Arch::Qwen35Moe, "q35-embd");
    let dev = Device::open(CPU).unwrap();
    for layers in [0, 1] {
        let place = Placement {
            cpu_expert_layers: layers,
            ..Default::default()
        };
        let run = |host: bool| {
            let mut r = Run::embedded(&path, &dev, 2, place, host);
            assert_eq!(r.model.embed_and_head().is_none(), host);
            let mut got = r.sequence(0, &tokens(20, 1), 7);
            got.extend(r.sequence(1, &tokens(5, 2), 0));
            got.extend(r.step(&[Part::decode(0, 20, 9), Part::prefill(1, 5, &tokens(3, 3))]));
            got
        };
        same(&run(true), &run(false), &format!("{layers} host layers"));
    }
    std::fs::remove_file(&path).unwrap();
}

/// A split model (llama.cpp's gguf-split parts) runs as its whole file, bit for bit: the hybrid
/// MoE with its first layer's experts on the host too, and Qwen 4, whose n-gram table is read from
/// its own part's map.
#[test]
fn a_split_model_runs_as_the_whole_one() {
    let dev = Device::open(CPU).unwrap();
    for (arch, layers) in [(Arch::Qwen35Moe, 0), (Arch::Qwen35Moe, 1), (Arch::Qwen4, 0)] {
        let whole = model_file(arch, &format!("whole-{layers}"));
        let dir = std::env::temp_dir().join(format!("larch-parts-{layers}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (i, b) in tiny::split(&std::fs::read(&whole).unwrap(), 3)
            .iter()
            .enumerate()
        {
            std::fs::write(dir.join(format!("m-{:05}-of-00003.gguf", i + 1)), b).unwrap();
        }
        let place = Placement {
            cpu_expert_layers: layers,
            ..Default::default()
        };
        let run = |path: &Path| {
            let mut r = Run::placed(path, &dev, 2, place);
            let mut got = r.sequence(0, &tokens(20, 1), 7);
            got.extend(r.sequence(1, &tokens(4, 2), 0));
            got
        };
        let what = format!("{arch:?} {layers} host layers");
        same(
            &run(&dir.join("m-00001-of-00003.gguf")),
            &run(&whole),
            &what,
        );
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_file(&whole).unwrap();
    }
}

/// Qwen 4's MTP drafter against llama.cpp's on the same file: a prompt observed (position 0 with a
/// zero hidden state, each next one with the trunk's streams before it), then the anchor's guess and
/// one chained guess, whose logits match llama.cpp's within the f16 activations' rounding; dense,
/// and sparse (a budget of 2 blocks, so the block's own index picks). The references are the
/// generated MTP models ([`write_tiny_ggufs`]' `tiny-qwen4exp-mtp.gguf` and
/// `tiny-qwen4exp-mtp-sparse.gguf`) run through llama.cpp b13004's MTP context
/// (`LLAMA_CONTEXT_TYPE_MTP`, the same pairs, one batch) by `tools/llama-logits`' `llama-mtp`, as
/// JSON in `qwen4exp-mtp.json` and `qwen4exp-mtp-sparse.json`: `anchor`, `guess`, `tokens` and both
/// steps' logits (`step1`, `step2`). Tokens `(37 i + 16) % 256` for i < 24, anchor 23:
///   llama-mtp tiny-qwen4exp-mtp.gguf 23 16 53 90 ... > <dir>/qwen4exp-mtp.json
///   LARCH_QWEN4_MTP_REF=<dir> cargo test -p larch-model --test qwen35 -- --ignored qwen4_mtp
#[test]
#[ignore = "needs llama.cpp's MTP logits of the generated models: LARCH_QWEN4_MTP_REF"]
fn qwen4_mtp_matches_llama_cpp() {
    let dir = PathBuf::from(std::env::var("LARCH_QWEN4_MTP_REF").unwrap());
    for (top_k, name) in [(1024, "qwen4exp-mtp"), (8, "qwen4exp-mtp-sparse")] {
        mtp_matches(&dir.join(format!("{name}.json")), top_k);
    }
}

fn mtp_matches(reference: &Path, top_k: u32) {
    let text = std::fs::read_to_string(reference).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let ints = |k: &str| -> Vec<u32> {
        (json[k].as_array().unwrap().iter())
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    let floats = |k: &str| -> Vec<f32> {
        (json[k].as_array().unwrap().iter())
            .map(|v| v.as_f64().unwrap() as f32)
            .collect()
    };
    let (toks, anchor) = (ints("tokens"), json["anchor"].as_u64().unwrap() as u32);
    let path =
        std::env::temp_dir().join(format!("larch-q4-mtp-{top_k}-{}.gguf", std::process::id()));
    std::fs::write(&path, tiny::qwen4_with(7, top_k, true)).unwrap();
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    let model = Transformer::load_mtp(&path, &dev, &s, ROWS, Placement::default()).unwrap();
    std::fs::remove_file(&path).unwrap();
    let mut run = Run::on(s, model, &dev, 1);
    let dr = MtpDrafter::new(&run.model, &run.s, ROWS as usize, CTX as u32)
        .unwrap()
        .unwrap();
    let n = toks.len();
    let ids: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
    let taps = dr.taps(n).unwrap();
    run.step_by(&[Part::prefill(0, 0, &ids)], |m, s, b, st, kv, l| {
        m.forward_state(s, b, st, kv, l, Some(&taps))
    })
    .unwrap();
    let mut c = dr.cache(&run.model, &run.s).unwrap();
    dr.observe(&run.model, &run.s, &mut c, n, 0..n as u32, &toks)
        .unwrap();
    let (one, _) = dr
        .propose(&run.model, &run.s, &c, anchor, &toks, 1)
        .unwrap();
    let step1 = dr.last_logits(&run.s).unwrap();
    let (two, _) = dr
        .propose(&run.model, &run.s, &c, anchor, &toks, 2)
        .unwrap();
    let step2 = dr.last_logits(&run.s).unwrap();
    assert_eq!(
        one[0],
        json["guess"].as_u64().unwrap() as u32,
        "the first guess"
    );
    assert_eq!(two[0], one[0]);
    for (name, got) in [("step1", step1), ("step2", step2)] {
        let want = floats(name);
        assert_eq!(got.len(), want.len(), "{name}");
        assert!(got.iter().chain(&want).all(|x| x.is_finite()), "{name}");
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = (got.iter().zip(&want)).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let what = format!("{}: {name}", reference.display());
        println!("{what}: max error {err} against logits up to {scale}");
        assert!(
            err <= 0.02 * scale,
            "{what}: max error {err} against {scale}"
        );
        let argmax = |v: &[f32]| (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j]));
        assert_eq!(argmax(&got), argmax(&want), "{what}");
    }
}

/// Every split of a sequence into steps gives the same logits, bit for bit: one prefill, chunks,
/// decode steps, and prefill then decode, in either arch. A step over 16 rows multiplies by f16
/// weights (dequant + gemm) and one of up to 16 rows by the quantized weights (mmvq), which round
/// differently, as in every model: so each family is compared within itself, where a split changes
/// only which step a row is in, and the two with each other in [`the_two_matrix_routes_agree`]. Both
/// against llama.cpp is tests/oracle.rs', by hand.
#[test]
fn every_split_of_a_sequence_agrees() {
    for (arch, name) in [
        (Arch::Qwen35, "q35-split"),
        (Arch::Qwen35Moe, "q35moe-split"),
        (Arch::Qwen4, "q4-split"),
    ] {
        let path = model_file(arch, name);
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 6);
        std::fs::remove_file(&path).unwrap();
        let t = tokens(40, 1);
        // dequant + gemm: 40 rows in one step, then in two.
        let whole = run.sequence(0, &t, 40);
        same(&whole, &run.sequence(1, &t, 20), &format!("{name} halves"));
        // mmvq: steps of 16 rows, of 5, one decode row each, and 16 rows of prefill then decode.
        let sixteens = run.sequence(2, &t, 16);
        same(&sixteens, &run.sequence(3, &t, 5), &format!("{name} fives"));
        same(
            &sixteens,
            &run.sequence(4, &t, 0),
            &format!("{name} decode"),
        );
        let mut mixed = run.sequence(5, &t[..16], 16);
        for (i, &tok) in t.iter().enumerate().skip(16) {
            mixed.extend(run.step(&[Part::decode(5, i as i32, tok)]));
        }
        same(&sixteens, &mixed, &format!("{name} prefill then decode"));
    }
}

/// The hybrids' two matrix routes (dequant + gemm over 16 rows, mmvq up to 16) give the same logits
/// within 10% of the largest: they round differently (about 1% on these models, less on the
/// MoEs), and a route whose output is wrong as a whole moves them further.
#[test]
fn the_two_matrix_routes_agree() {
    for arch in [Arch::Qwen35, Arch::Qwen35Moe, Arch::Qwen4] {
        let path = model_file(arch, &format!("routes-{arch:?}"));
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 2);
        std::fs::remove_file(&path).unwrap();
        let t = tokens(40, 1);
        let [gemm, mmvq] = [(0, 40), (1, 16)].map(|(slot, n)| run.sequence(slot, &t, n).concat());
        assert_eq!(gemm.len(), mmvq.len());
        assert!(gemm.iter().chain(&mmvq).all(|x| x.is_finite()), "{arch:?}");
        let scale = mmvq.iter().fold(0f32, |m, x| m.max(x.abs()));
        let off = gemm.iter().zip(&mmvq).map(|(a, b)| (a - b).abs());
        let worst = off.fold(0f32, f32::max);
        println!("{arch:?}: worst logit difference {worst:e} of {scale}");
        assert!(worst < 0.1 * scale, "{arch:?}: {worst} of {scale}");
    }
}

/// Two sequences in one step, one decoding beside a padding row and one prefilling, each in its own
/// slot, give what each gives alone; a reset slot starts again from position 0. Every step holds at
/// most 16 rows, so all of them multiply alike (see `every_split_of_a_sequence_agrees`).
#[test]
fn slots_are_independent_and_reset() {
    for (arch, name) in [(Arch::Qwen35Moe, "q35-slots"), (Arch::Qwen4, "q4-slots")] {
        let path = model_file(arch, name);
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 4);
        std::fs::remove_file(&path).unwrap();
        let (a, b) = (tokens(16, 2), tokens(12, 3));
        let alone_a = run.sequence(0, &a, 16);
        let alone_b = run.sequence(1, &b, 12);
        // Slot 2 decodes a[..10]; then one step holds its next token, a padding row on slot 3, and all
        // of b in slot 1, reset.
        run.model.reset_state(&run.s, 1).unwrap();
        let mut got_a = run.sequence(2, &a[..10], 0);
        let pad = Part {
            pad: true,
            ..Part::decode(3, 0, 0)
        };
        let both = run.step(&[Part::decode(2, 10, a[10]), pad, Part::prefill(1, 0, &b)]);
        got_a.push(both[0].clone());
        same(&alone_a[..11], &got_a, "a beside b");
        same(&alone_b, &both[2..], "b beside a");
        // Without the reset, slot 1's state runs on from b and the same tokens predict otherwise.
        let again = run.sequence(1, &b, 12);
        let moved = again
            .iter()
            .zip(&alone_b)
            .any(|(x, y)| x.iter().zip(y).any(|(p, q)| (p - q).abs() > 1e-3));
        assert!(moved, "a state that was not reset changes nothing");
        run.model.reset_state(&run.s, 1).unwrap();
        same(&alone_b, &run.sequence(1, &b, 12), "b after a reset");
    }
}

/// A slot copied from another runs on exactly as its source, which the copy leaves as it was; a slot
/// out of range is refused.
#[test]
fn a_copied_slot_runs_on_as_its_source() {
    for (arch, name) in [(Arch::Qwen35Moe, "q35-copy"), (Arch::Qwen4, "q4-copy")] {
        let path = model_file(arch, name);
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 2);
        std::fs::remove_file(&path).unwrap();
        let t = tokens(16, 4);
        let alone = run.sequence(0, &t, 16);
        // Both slots hold t[..10]'s KV; slot 1's state is zeroed, then copied from slot 0's.
        run.model.reset_state(&run.s, 0).unwrap();
        run.sequence(0, &t[..10], 10);
        run.sequence(1, &t[..10], 10);
        run.model.reset_state(&run.s, 1).unwrap();
        let state = |run: &Run, slot| run.model.state_bytes(&run.s, slot).unwrap();
        assert!(
            state(&run, 1).iter().all(|&b| b == 0),
            "a reset slot reads zero"
        );
        run.model.copy_slot(&run.s, 0, 1).unwrap();
        assert!(state(&run, 0).iter().any(|&b| b != 0));
        assert!(
            state(&run, 1) == state(&run, 0),
            "the copy reads as its source"
        );
        assert_eq!(run.model.state_bytes(&run.s, 2), Err(KError::InvalidArg));
        // A saved state written back reads as it was; a wrong length writes nothing.
        let saved = state(&run, 0);
        run.model.reset_state(&run.s, 1).unwrap();
        run.model.set_state_bytes(&run.s, 1, &saved).unwrap();
        assert!(state(&run, 1) == saved, "the written state reads back");
        let short = &saved[1..];
        assert_eq!(
            run.model.set_state_bytes(&run.s, 1, short),
            Err(KError::InvalidArg)
        );
        assert_eq!(
            run.model
                .read_state(&run.s, 1, &mut vec![0; saved.len() + 1]),
            Err(KError::InvalidArg)
        );
        assert!(state(&run, 1) == saved, "a refused write leaves the slot");
        same(
            &alone[10..],
            &run.step(&[Part::prefill(1, 10, &t[10..])]),
            "the copy",
        );
        same(
            &alone[10..],
            &run.step(&[Part::prefill(0, 10, &t[10..])]),
            "the source",
        );
        assert_eq!(run.model.copy_slot(&run.s, 0, 2), Err(KError::InvalidArg));
        assert_eq!(run.model.copy_slot(&run.s, 2, 0), Err(KError::InvalidArg));
    }
}

/// A slot's state reads the same before and after a copy, the copy reads as its source and a written
/// state reads back, on the CPU reference and on a Metal GPU where there is one. Each device prints
/// its reads' digests, which match between runs with and without `LARCH_STATE_LINK=1` (link
/// memory read in place against a download a layer).
#[test]
fn a_state_reads_as_written() {
    for dev in [Some(Device::open(CPU).unwrap()), metal()]
        .into_iter()
        .flatten()
    {
        let path = model_file(Arch::Qwen35Moe, "q35-state-reads");
        let mut run = Run::new(&path, &dev, 2);
        std::fs::remove_file(&path).unwrap();
        let t = tokens(16, 4);
        // Both slots hold t[..10]'s KV; slot 1's state is zeroed, then copied from slot 0's.
        run.sequence(0, &t[..10], 10);
        run.sequence(1, &t[..10], 10);
        run.model.reset_state(&run.s, 1).unwrap();
        let state = |run: &Run, slot| run.model.state_bytes(&run.s, slot).unwrap();
        let a = state(&run, 0);
        assert!(a.iter().any(|&b| b != 0), "a run state is not all zero");
        run.model.copy_slot(&run.s, 0, 1).unwrap();
        assert!(state(&run, 1) == a, "the copy reads as its source");
        assert!(state(&run, 0) == a, "the copy leaves its source");
        run.step(&[Part::prefill(1, 10, &t[10..])]);
        let b = state(&run, 1);
        assert!(b != a, "a step moves the state");
        run.model.set_state_bytes(&run.s, 0, &b).unwrap();
        assert!(state(&run, 0) == b, "a written state reads back");
        let digest = |v: &[u8]| {
            (v.iter()).fold(0xcbf2_9ce4_8422_2325_u64, |h, &x| {
                (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3)
            })
        };
        let backend = dev.props().unwrap().backend;
        println!(
            "{backend:?} state digests {:016x} {:016x}",
            digest(&a),
            digest(&b)
        );
    }
}

/// A state queued into link memory ([`Model::queue_state`]) reads, once the stream syncs, as the
/// saved one did when it was queued, though a step queued after it moved the slot, and as bytes
/// written into a slot by uploads; a buffer short of the state or a slot out of range is refused.
/// On the CPU reference and a Metal GPU where there is one.
#[test]
fn a_queued_state_reads_as_it_stood() {
    for dev in [Some(Device::open(CPU).unwrap()), metal()]
        .into_iter()
        .flatten()
    {
        let path = model_file(Arch::Qwen35Moe, "q35-state-queued");
        let mut run = Run::new(&path, &dev, 2);
        std::fs::remove_file(&path).unwrap();
        let t = tokens(16, 4);
        run.sequence(0, &t[..10], 10);
        let n = run.model.state_size();
        let saved = run.model.state_bytes(&run.s, 0).unwrap();
        assert!(saved.iter().any(|&b| b != 0), "a run state is not all zero");
        let (buf, link) = Buffer::alloc_link(&dev, n as u64).unwrap();
        Model::queue_state(&run.model, &run.s, 0, &buf).unwrap();
        // Queued after the copies: the slot moves on, the copies hold it as it stood.
        run.step(&[Part::prefill(0, 10, &t[10..])]);
        run.s.sync().unwrap();
        let mut got = vec![0u8; n];
        link.read(0, &mut got).unwrap();
        assert!(got == saved, "the queued copy holds the state as queued");
        assert!(
            run.model.state_bytes(&run.s, 0).unwrap() != saved,
            "the step moved the slot"
        );
        // Against bytes written another way (an upload a layer): every byte lands where it goes.
        let written: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        run.model.set_state_bytes(&run.s, 1, &written).unwrap();
        Model::queue_state(&run.model, &run.s, 1, &buf).unwrap();
        run.s.sync().unwrap();
        link.read(0, &mut got).unwrap();
        assert!(got == written, "the queued copy holds the bytes written");
        let (short, _) = Buffer::alloc_link(&dev, n as u64 - 1).unwrap();
        assert_eq!(
            run.model.queue_state(&run.s, 0, &short),
            Err(KError::InvalidArg)
        );
        assert_eq!(
            run.model.queue_state(&run.s, 2, &buf),
            Err(KError::InvalidArg)
        );
    }
}

/// Growing the state between steps keeps every slot as it stood, a rewound one living in a spare
/// too: the steps after it match a run that never grew, bit for bit. The new slots read zero; a
/// grow stops at the room and is refused while a check is begun. Beside the old state the room
/// holds the whole new one; through the host (`via`), only the slots the grow adds.
#[test]
fn a_grown_state_runs_on_as_before() {
    for via in [false, true] {
        for (arch, name, fold) in [
            (Arch::Qwen35Moe, "q35-grow", true),
            (Arch::Qwen35Moe, "q35-grow-spares", false),
            (Arch::Qwen4, "q4-grow", false),
        ] {
            grown_state_runs_on(arch, &format!("{name}-{via}"), fold, via);
        }
    }
}

fn grown_state_runs_on(arch: Arch, name: &str, fold: bool, via: bool) {
    let path = model_file(arch, name);
    let dev = Device::open(CPU).unwrap();
    let (mut a, mut b) = (Run::new(&path, &dev, 2), Run::new(&path, &dev, 2));
    std::fs::remove_file(&path).unwrap();
    if !fold {
        (a, b) = (a.unfolded(), b.unfolded());
    }
    a.model.set_grow_via_host(via);
    let (p, g, q) = (tokens(10, 11), tokens(4, 12), tokens(6, 13));
    for run in [&mut a, &mut b] {
        run.sequence(0, &p, 10);
        run.sequence(1, &q[..4], 0);
        // Slot 0 keeps 1 of 4 rows: it lives in a spare until a step moves it home.
        check(run, 10, &g, 1, &[]);
    }
    let state = |run: &Run, slot| run.model.state_bytes(&run.s, slot).unwrap();
    let before = [state(&a, 0), state(&a, 1)];
    let slot = before[0].len() as u64;
    // A folding load holds no spares.
    let spares = u64::from(if fold { 0 } else { Transformer::CHECK_SLOTS });
    let grow = |run: &mut Run, want, room| run.model.grow_state(&run.s, want, room);
    match via {
        // The new buffers hold the spares too: a byte short of a third slot grows nothing, room
        // for it grows 3 of the 6 asked.
        false => {
            assert_eq!(grow(&mut a, 6, (spares + 3) * slot - 1), Ok(Grown::Kept(2)));
            assert_eq!(grow(&mut a, 6, (spares + 3) * slot), Ok(Grown::Moved(3)));
        }
        // Only the new slots: a byte short of one grows nothing, room for one grows one, though
        // beside the old state that room holds no new state; then 2 more slots' room past that
        // grows 2 more of the 6 asked and leaves no spare behind.
        true => {
            assert_eq!(grow(&mut a, 6, slot - 1), Ok(Grown::Kept(2)));
            assert_eq!(grow(&mut a, 3, slot), Ok(Grown::Moved(3)));
            assert_eq!(grow(&mut a, 6, 2 * slot), Ok(Grown::Moved(5)));
            assert_eq!(a.model.state_slots(), 5);
            assert!(state(&a, 3).iter().chain(&state(&a, 4)).all(|&x| x == 0));
        }
    }
    let grown = a.model.state_slots();
    assert_eq!(grow(&mut a, 2, u64::MAX), Ok(Grown::Kept(grown)));
    assert_eq!([state(&a, 0), state(&a, 1)], before);
    assert!(state(&a, 2).iter().all(|&x| x == 0));
    a.model.begin_check(&a.s, 1, 2).unwrap();
    assert_eq!(grow(&mut a, grown + 1, u64::MAX), Err(KError::InvalidArg));
    a.model.end_check(&a.s, 1, 1).unwrap_err();
    let at = 11;
    for i in 0..2 {
        let parts = [
            Part::decode(0, at + i, q[4 + i as usize]),
            Part::decode(1, 4 + i, q[4 + i as usize]),
        ];
        same(&b.step(&parts), &a.step(&parts), "after the grow");
    }
    // A check after the grow still finds its spares.
    same(
        &check(&mut b, 13, &g[..3], 1, &[]),
        &check(&mut a, 13, &g[..3], 1, &[]),
        "a check after the grow",
    );
}

/// A grow through the host whose new state finds no memory puts the old one back in new buffers,
/// every slot as it stood: the grow says so ([`Grown::Moved`] with the slots it had, so the engine
/// drops graphs captured on the old buffers), and the steps after it match a run that never grew,
/// bit for bit. One that cannot put it back either fails and holds no state, so no step reads the
/// 1-byte stand-ins. Debug builds: the kernels' allocation limit is a debug seam.
#[cfg(debug_assertions)]
#[test]
fn a_grow_with_no_memory_puts_the_state_back_or_fails() {
    for (arch, name) in [
        (Arch::Qwen35Moe, "q35-grow-oom"),
        (Arch::Qwen4, "q4-grow-oom"),
    ] {
        let path = model_file(arch, name);
        let dev = Device::open(CPU).unwrap();
        let mut runs = [0; 3].map(|_| Run::new(&path, &dev, 2));
        std::fs::remove_file(&path).unwrap();
        let (p, q) = (tokens(10, 11), tokens(6, 13));
        for run in &mut runs {
            run.model.set_grow_via_host(true);
            run.sequence(0, &p, 10);
            run.sequence(1, &q[..4], 0);
        }
        let [mut a, mut b, mut lost] = runs;
        let state = |run: &Run, slot| run.model.state_bytes(&run.s, slot).unwrap();
        let before = [state(&a, 0), state(&a, 1)];
        // A slot's bytes in every buffer: each old buffer holds at most 8 slots of one part, every
        // new one of 100 slots more.
        let slot = before[0].len() as u64;
        let grow = |run: &mut Run, most| {
            larch_kernels::fail_allocs_over(most);
            let grown = run.model.grow_state(&run.s, 1000, 100 * slot);
            larch_kernels::fail_allocs_over(None);
            grown
        };
        assert_eq!(grow(&mut a, Some(8 * slot)), Ok(Grown::Moved(2)), "{name}");
        assert_eq!(a.model.state_slots(), 2);
        assert_eq!([state(&a, 0), state(&a, 1)], before, "{name}");
        for i in 0..2 {
            let parts = [
                Part::decode(0, 10 + i, q[4 + i as usize]),
                Part::decode(1, 4 + i, q[4 + i as usize]),
            ];
            same(&b.step(&parts), &a.step(&parts), name);
        }
        // Only the 1-byte stand-ins find memory: the old state cannot come back.
        assert_eq!(grow(&mut lost, Some(1)), Err(KError::Oom), "{name}");
        assert_eq!(lost.model.state_slots(), 0, "{name}");
    }
}

/// Qwen 4's sparse attention refuses a budget that is not whole blocks, as llama.cpp does, rather
/// than round it down.
#[test]
fn qwen4_refuses_a_budget_of_part_blocks() {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    for top_k in [2, 6, 8] {
        let path =
            std::env::temp_dir().join(format!("larch-q4-top-{top_k}-{}.gguf", std::process::id()));
        std::fs::write(&path, tiny::qwen4(7, top_k)).unwrap();
        let m = Transformer::load(&path, &dev, &s, ROWS);
        std::fs::remove_file(&path).unwrap();
        let whole = top_k % tiny::IDX_BLOCK == 0;
        assert_eq!(
            matches!(m, Err(LoadError::UnsupportedArch)),
            !whole,
            "top_k {top_k}"
        );
        assert_eq!(m.is_ok(), whole, "top_k {top_k}");
    }
}

/// Qwen 4's history pages on the SSD give the logits the same steps give with every page in the
/// pool, bit for bit: slot 0's pages 1 to 9 move to the page file (its first page and newest stay),
/// then its decode rows, and a prompt chunk of it, read back the pages their sparse attention
/// picks, beside slot 1's rows, which attend fused (one beside it in the step's other rows, before
/// and after). The decode rows run on a cache of 2 cells (one block), so most picks evict; the
/// prompt chunk's, once the cache holds every ghost. The pages are every third pool block, so a
/// window of pages written together has gaps, and their ghost ids go in another order than they.
/// On the CPU reference, and on a Metal GPU where there is one.
/// An upload leaves Qwen 4's n-gram table out of the device buffer. Here the Q8_0 table is
/// 409 rows of one 34-byte block (13,906 bytes, 2 modulo 4), and the MTP block's f32 weights
/// follow it: the upload keeps them where their f32 views take them, so the model with its MTP
/// block loads and reads a prompt to finite logits. Leaving out the table's own bytes put the
/// next weight at 2 modulo 4, which `Tensor::new` refuses.
#[test]
fn qwen4_weights_after_an_odd_n_gram_table_stay_aligned() {
    let path = std::env::temp_dir().join(format!("larch-q4-odd-{}.gguf", std::process::id()));
    let rows = [97, 101, 103, 108];
    std::fs::write(&path, tiny::qwen4_ple(7, 8, true, 32, rows)).unwrap();
    // On a Mac, run with MTL_DEBUG_LAYER=1: Metal's API validation checks every blit.
    for dev in [Some(Device::open(CPU).unwrap()), metal()]
        .into_iter()
        .flatten()
    {
        odd_table_on(&path, &dev);
    }
    std::fs::remove_file(&path).unwrap();
}

/// [`qwen4_weights_after_an_odd_n_gram_table_stay_aligned`] on `dev`: the weights upload to 4-byte
/// offsets only, though the table's bytes end on an odd one, and the MTP block's weights after it
/// guess finite logits.
fn odd_table_on(path: &std::path::Path, dev: &Device) {
    let s = Stream::new(dev).unwrap();
    // A host layer whose experts stream to the device makes the load upload, not wrap the map.
    let place = Placement {
        cpu_expert_layers: 1,
        stream_rows: 64,
    };
    let unaligned = larch_model::unaligned_weight_uploads();
    let model = Transformer::load_mtp(path, dev, &s, ROWS, place);
    assert_eq!(
        larch_model::unaligned_weight_uploads(),
        unaligned,
        "an upload off 4-byte alignment"
    );
    let mut run = Run::on(s, model.expect("the model loads"), dev, 1);
    let dr = MtpDrafter::new(&run.model, &run.s, ROWS as usize, CTX as u32)
        .unwrap()
        .expect("the MTP block");
    let toks: Vec<u32> = tokens(40, 3).iter().map(|&t| t as u32).collect();
    let ids: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
    let n = toks.len();
    let taps = dr.taps(n).unwrap();
    run.step_by(&[Part::prefill(0, 0, &ids)], |m, s, b, st, kv, l| {
        m.forward_state(s, b, st, kv, l, Some(&taps))
    })
    .unwrap();
    // The MTP block's weights, after the table, in a guess.
    let mut c = dr.cache(&run.model, &run.s).unwrap();
    dr.observe(&run.model, &run.s, &mut c, n, 0..n as u32, &toks)
        .unwrap();
    dr.propose(&run.model, &run.s, &c, toks[n - 1], &toks, 2)
        .unwrap();
    let logits = dr.last_logits(&run.s).unwrap();
    assert!(!logits.is_empty() && logits.iter().all(|x| x.is_finite()));
}

#[test]
fn qwen4_history_pages_give_the_in_memory_logits() {
    for dev in [Some(Device::open(CPU).unwrap()), metal()]
        .into_iter()
        .flatten()
    {
        history_pages_on(&dev);
    }
}

fn history_pages_on(dev: &Device) {
    let path = std::env::temp_dir().join(format!("larch-q4-pages-{}.gguf", std::process::id()));
    std::fs::write(&path, tiny::qwen4(7, 2 * tiny::IDX_BLOCK)).unwrap();
    let prompt = tokens(200, 3);
    let other = tokens(90, 4);
    let steps = tokens(40, 5);
    let chunk = tokens(40, 6);
    let per = (CTX / BLOCK) as u32;
    let run = |paged: bool| {
        let mut r = Run::new(&path, dev, 3);
        r.spread = true;
        r.model.set_qsa_pages(paged.then(|| QsaPages {
            cache_cells: None,
            dir: std::env::temp_dir(),
        }));
        let mut out = r.sequence(0, &prompt, 64);
        out.extend(r.sequence(1, &other, 64));
        let nb = r.n_blocks() as i32;
        // Slot 2's blocks hold the store: a cache block, then a plane of two.
        let store = |r: &Run, n: i32| (0..n).map(|b| r.block_of(2, b) as u32).collect::<Vec<_>>();
        if paged {
            let spec = r.model.page_spec(BLOCK as u32).unwrap();
            assert_eq!(
                (
                    spec.cells_per_block,
                    spec.plane_groups,
                    spec.ghosts_per_cell
                ),
                (2, 1, 4)
            );
            let outs: Vec<(u32, u32)> = (1..10)
                .map(|b| (r.block_of(0, b) as u32, (nb + b * 5 % 11) as u32))
                .collect();
            let (cache, plane) = (store(&r, 1), store(&r, 3)[1..].to_vec());
            let step = PageStep {
                ghosts: per,
                outs: &outs,
                cache: &cache,
                plane: &plane,
            };
            assert!(r.sync_pages(&step).unwrap());
            r.ghosts = (1..10).map(|b| ((0, b), nb + b * 5 % 11)).collect();
        }
        let (mut n0, mut n1) = (prompt.len() as i32, other.len() as i32);
        for (i, &t) in steps.iter().enumerate() {
            let parts = match i % 3 {
                0 => vec![Part::decode(0, n0, t)],
                1 => vec![Part::decode(1, n1, t), Part::decode(0, n0, t)],
                _ => vec![Part::decode(0, n0, t), Part::decode(1, n1, t)],
            };
            n1 += i32::from(i % 3 != 0);
            n0 += 1;
            out.extend(r.step(&parts));
        }
        if paged {
            // Cells for every ghost: the cache grows (appended), the plane stays.
            let (cache, plane) = (store(&r, 8), store(&r, 3)[1..].to_vec());
            let cache = [&cache[..1], &cache[3..]].concat();
            let step = PageStep {
                ghosts: per,
                outs: &[],
                cache: &cache,
                plane: &plane,
            };
            assert!(r.sync_pages(&step).unwrap());
        }
        // Slot 0's chunk beside slot 1's (before it), then slot 1's after it.
        let parts = [
            Part::prefill(1, n1, &chunk[..20]),
            Part::prefill(0, n0, &chunk),
        ];
        out.extend(r.step(&parts));
        let n0 = n0 + chunk.len() as i32;
        let parts = [
            Part::prefill(0, n0, &chunk[..33]),
            Part::prefill(1, n1 + 20, &chunk[..9]),
        ];
        out.extend(r.step(&parts));
        (out, r.model.qsa_page_stats())
    };
    let (want, none) = run(false);
    assert_eq!(none, None);
    let (paged, st) = run(true);
    std::fs::remove_file(&path).unwrap();
    same(&want, &paged, "pages on the SSD");
    let st = st.unwrap();
    // Every decode step and both chunk steps routed slot 0; the decode rows' picks evicted.
    assert_eq!((st.steps, st.pages_written), (42, 9), "{st:?}");
    assert!(st.asks > 0 && st.misses > 2, "{st:?}");
    assert_eq!(st.pages_read, st.misses, "{st:?}");
}

/// A page the SSD cannot give back fails its step's status ([`Model::step_status`], which the engine
/// checks before it samples), and every later step fails: with the page file emptied once the pages
/// left, the first decode row that picks a page off the cache gets no bytes for it.
#[cfg(debug_assertions)]
#[test]
fn a_failed_page_read_fails_the_step_and_every_one_after() {
    let path = std::env::temp_dir().join(format!("larch-q4-badread-{}.gguf", std::process::id()));
    std::fs::write(&path, tiny::qwen4(7, 2 * tiny::IDX_BLOCK)).unwrap();
    let dev = Device::open(CPU).unwrap();
    let mut r = Run::new(&path, &dev, 3);
    std::fs::remove_file(&path).unwrap();
    r.model.set_qsa_pages(Some(QsaPages {
        cache_cells: None,
        dir: std::env::temp_dir(),
    }));
    let prompt = tokens(200, 3);
    r.sequence(0, &prompt, 64);
    let nb = r.n_blocks() as i32;
    let per = (CTX / BLOCK) as u32;
    let store = |r: &Run, n: i32| (0..n).map(|b| r.block_of(2, b) as u32).collect::<Vec<_>>();
    let outs: Vec<(u32, u32)> = (1..10)
        .map(|b| (r.block_of(0, b) as u32, (nb + b) as u32))
        .collect();
    let (cache, plane) = (store(&r, 1), store(&r, 3)[1..].to_vec());
    let step = PageStep {
        ghosts: per,
        outs: &outs,
        cache: &cache,
        plane: &plane,
    };
    assert!(r.sync_pages(&step).unwrap());
    r.ghosts = (1..10).map(|b| ((0, b), nb + b)).collect();
    assert_eq!(r.model.step_status(), Ok(()));
    r.model.empty_qsa_page_file().unwrap();
    let mut n = prompt.len() as i32;
    let mut failed = None;
    for &t in &tokens(20, 5) {
        // The pass itself runs: the route leaves the page's slot unfilled.
        r.step_with(&[Part::decode(0, n, t)], true).unwrap();
        if let Err(e) = r.model.step_status() {
            failed = Some(e);
            break;
        }
        n += 1;
    }
    assert_eq!(failed, Some(KError::InvalidArg), "no step read a page");
    let next = r.step_with(&[Part::decode(0, n + 1, 1)], true);
    assert_eq!(next.err(), Some(KError::InvalidArg));
    assert_eq!(r.model.step_status(), Err(KError::InvalidArg));
}

/// A hybrid model refuses a step without its state that it runs with it, and a slot out of range to
/// reset; an attention model has no state slots.
#[test]
fn a_hybrid_step_needs_its_state() {
    let path = model_file(Arch::Qwen35, "q35-nostate");
    let dev = Device::open(CPU).unwrap();
    let mut run = Run::new(&path, &dev, 1);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        run.model.reset_state(&run.s, 1).err(),
        Some(KError::InvalidArg)
    );
    let part = || [Part::prefill(0, 0, &[5, 9, 2])];
    assert_eq!(
        run.step_with(&part(), false).err(),
        Some(KError::InvalidArg)
    );
    assert!(run.step_with(&part(), true).is_ok());

    let path = model_file(Arch::Qwen3, "q3-nostate");
    let s = Stream::new(&dev).unwrap();
    let mut dense = Transformer::load(&path, &dev, &s, ROWS).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(dense.state_slots(), 0);
    assert!(matches!(
        dense.alloc_state(&s, 1),
        Err(LoadError::UnsupportedArch)
    ));
}

/// A check of `rows` rows on slot 0 (from position `at`, beside `beside`) rewound to `kept`.
fn check(run: &mut Run, at: i32, guess: &[i32], kept: usize, beside: &[Part]) -> Vec<Vec<f32>> {
    let rows = guess.len() as u32;
    run.model.begin_check(&run.s, 0, rows).unwrap();
    let mut parts: Vec<Part> = beside
        .iter()
        .map(|p| Part {
            tokens: p.tokens.clone(),
            ..*p
        })
        .collect();
    parts.push(Part::prefill(0, at, guess));
    run.check = true;
    let out = run.step(&parts);
    run.check = false;
    run.model.end_check(&run.s, 0, kept as u32).unwrap();
    out
}

/// A check step rewound to its first `kept` rows (every `kept` of every length up to the most a
/// check holds: [`Transformer::FOLD_ROWS`] folding, else [`Transformer::CHECK_ROWS`]) leaves the
/// state, recurrent and conv, as those rows alone would: the logits after it match a run that never
/// saw the other rows, bit for bit, through a second check on the rewound slot and decode steps
/// that move it home. Checks that fold and checks that snapshot into spares alike.
#[test]
fn a_check_rewinds_to_its_kept_rows() {
    // Qwen 4: its n-gram conv rewinds too, folding (its tree conv) and into spares.
    for (arch, name, fold) in [
        (Arch::Qwen35Moe, "q35-check", true),
        (Arch::Qwen35Moe, "q35-check-spares", false),
        (Arch::Qwen4, "q4-check", true),
        (Arch::Qwen4, "q4-check-spares", false),
    ] {
        check_rewinds(arch, name, fold);
    }
}

fn check_rewinds(arch: Arch, name: &str, fold: bool) {
    let path = model_file(arch, name);
    let dev = Device::open(CPU).unwrap();
    let mut run = Run::new(&path, &dev, 2);
    std::fs::remove_file(&path).unwrap();
    if !fold {
        run = run.unfolded();
    }
    assert_eq!(run.model.tree_checks(), fold, "{name}");
    let most = match fold {
        true => Transformer::FOLD_ROWS,
        false => Transformer::CHECK_ROWS,
    } as usize;
    let (p, g, next) = (tokens(10, 5), tokens(most, 6), tokens(5, 7));
    for rows in 1..=most {
        for kept in 1..=rows {
            let what = format!("{arch:?}: {rows} rows, {kept} kept");
            // Slot 1 runs only what slot 0 keeps: the prompt, the kept guesses, then the next
            // tokens, 3 of them as one chunk (the second check keeps 2), then decode rows.
            let at = p.len() as i32 + kept as i32;
            run.model.reset_state(&run.s, 1).unwrap();
            run.sequence(1, &p, 10);
            let mut want = run.step(&[Part::prefill(1, 10, &g[..kept])]);
            want.extend(run.step(&[Part::prefill(1, at, &next[..2])]));
            for (i, &t) in next.iter().enumerate().skip(2) {
                want.extend(run.step(&[Part::decode(1, at + i as i32, t)]));
            }
            run.model.reset_state(&run.s, 0).unwrap();
            run.sequence(0, &p, 10);
            let mut got = check(&mut run, 10, &g[..rows], kept, &[]);
            got.truncate(kept);
            got.extend(check(&mut run, at, &next[..3], 2, &[])[..2].to_vec());
            for (i, &t) in next.iter().enumerate().skip(2) {
                got.extend(run.step(&[Part::decode(0, at + i as i32, t)]));
            }
            same(&want, &got, &what);
        }
    }
}

/// A check that keeps only its first row leaves its sequence in the spare that holds it (checks that
/// do not fold). A row snapshot of the last row of that sequence's next chunk (a history end's, as
/// the engine plans it for a turn's first chunk) still holds the state after that row: the snapshot's
/// slot and the sequence's own read as a run that never guessed reads, byte for byte, and the
/// sequence runs on as that run does, freeing the spare at its next step.
#[test]
fn a_last_row_snapshot_after_a_rejected_guess_holds_its_state() {
    for (arch, name) in [
        (Arch::Qwen35Moe, "q35-end-snap"),
        (Arch::Qwen4, "q4-end-snap"),
    ] {
        let path = model_file(arch, name);
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 3).unfolded();
        std::fs::remove_file(&path).unwrap();
        let spares = run.model.check_spares_free().expect("checks take spares");
        let (p, g, next) = (tokens(10, 81), tokens(3, 82), tokens(5, 83));
        // Slot 1 runs what slot 0 keeps: the prompt, the guess's first row, a chunk of 4, a decode row.
        run.sequence(1, &p, 10);
        let mut want = run.step(&[Part::prefill(1, 10, &g[..1])]);
        want.extend(run.step(&[Part::prefill(1, 11, &next[..4])]));
        let state = run.model.state_bytes(&run.s, 1).unwrap();
        want.extend(run.step(&[Part::decode(1, 15, next[4])]));
        // Slot 0 checks 3 rows and keeps 1, then runs the chunk with its last row snapshot into 2.
        run.sequence(0, &p, 10);
        let mut got = check(&mut run, 10, &g, 1, &[]);
        got.truncate(1);
        assert_eq!(run.model.check_spares_free(), Some(spares - 1), "{name}");
        run.model.snapshot_row(0, 3, 2).unwrap();
        got.extend(run.step(&[Part::prefill(0, 11, &next[..4])]));
        let snap = run.model.state_bytes(&run.s, 2).unwrap();
        assert!(
            snap == state,
            "{name}: the snapshot is not the state after its row"
        );
        let live = run.model.state_bytes(&run.s, 0).unwrap();
        assert!(
            live == state,
            "{name}: the live state is not the state after the chunk"
        );
        got.extend(run.step(&[Part::decode(0, 15, next[4])]));
        same(&want, &got, name);
        assert_eq!(run.model.check_spares_free(), Some(spares), "{name}");
    }
}

/// A copy of a slot onto itself ([`Transformer::copy_slot`]) takes a slot that lives in a spare (a
/// check that kept only its first row, checks that do not fold) home and frees the spare, its state
/// as it was; the sequence then runs on as a run that never guessed. Onto itself again, a slot that
/// lives home moves nothing.
#[test]
fn a_copy_onto_itself_takes_a_spare_home() {
    for (arch, name) in [
        (Arch::Qwen35Moe, "q35-self-copy"),
        (Arch::Qwen4, "q4-self-copy"),
    ] {
        let path = model_file(arch, name);
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 3).unfolded();
        std::fs::remove_file(&path).unwrap();
        let spares = run.model.check_spares_free().expect("checks take spares");
        let (p, g, next) = (tokens(10, 91), tokens(3, 92), tokens(4, 93));
        // Slot 1 runs what slot 0 keeps: the prompt, the guess's first row, then the next rows.
        run.sequence(1, &p, 10);
        run.step(&[Part::prefill(1, 10, &g[..1])]);
        let want = run.step(&[Part::prefill(1, 11, &next)]);
        run.sequence(0, &p, 10);
        check(&mut run, 10, &g, 1, &[]);
        assert_eq!(
            run.model.check_spares_free(),
            Some(spares - 1),
            "{name}: slot 0 in a spare"
        );
        let state = run.model.state_bytes(&run.s, 0).unwrap();
        run.model.copy_slot(&run.s, 0, 0).unwrap();
        assert_eq!(
            run.model.check_spares_free(),
            Some(spares),
            "{name}: slot 0 home"
        );
        assert!(
            run.model.state_bytes(&run.s, 0).unwrap() == state,
            "{name}: the state moved as it was"
        );
        run.model.copy_slot(&run.s, 0, 0).unwrap();
        assert_eq!(run.model.check_spares_free(), Some(spares), "{name}");
        same(&want, &run.step(&[Part::prefill(0, 11, &next)]), name);
    }
}

/// A draft tree of 6 rows (rows 1 and 3 children of row 0, 2 and 5 of row 1, 4 of row 3) checked in
/// one step: each row's logits are its branch's alone, bit for bit, on the hybrid (whose checks
/// fold) and on an attention model. Kept to any branch, with its KV moved to its positions
/// (`ops::kv_copy`, as the engine moves it), the sequence then answers as a run that only saw that
/// branch, through a prefill chunk (on the hybrid a check of 3 rows that keeps 2) and decode steps.
/// A hybrid whose checks do not fold refuses the tree.
#[test]
fn a_tree_check_keeps_any_branch() {
    const PARENTS: [i32; 6] = [-1, 0, 1, 0, 3, 1];
    let branch = |t: usize| {
        let mut path = vec![t as u32];
        while PARENTS[path[0] as usize] >= 0 {
            path.insert(0, PARENTS[path[0] as usize] as u32);
        }
        path
    };
    for (arch, name) in [(Arch::Qwen35Moe, "q35-tree"), (Arch::Qwen3, "q3-tree")] {
        let path = model_file(arch, name);
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 2);
        let hybrid = arch.hybrid();
        if hybrid {
            let mut chains = Run::new(&path, &dev, 2).unfolded();
            let m = &mut chains.model;
            assert_eq!(
                m.begin_tree_check(&chains.s, 0, &PARENTS),
                Err(KError::Unsupported)
            );
        }
        std::fs::remove_file(&path).unwrap();
        let (p, g, next) = (tokens(10, 21), tokens(6, 22), tokens(5, 23));
        for t in 0..PARENTS.len() {
            let keep = branch(t);
            let what = format!("{name}: row {t}'s branch {keep:?}");
            let kept: Vec<i32> = keep.iter().map(|&r| g[r as usize]).collect();
            let at = 10 + keep.len() as i32;
            // Slot 1 runs only the branch, then the next tokens: 3 as a check that keeps 2, then
            // decode steps.
            if hybrid {
                run.model.reset_state(&run.s, 1).unwrap();
            }
            run.sequence(1, &p, 10);
            let mut want = run.step(&[Part::prefill(1, 10, &kept)]);
            want.extend(run.step(&[Part::prefill(1, at, &next[..2])]));
            for (i, &n) in next.iter().enumerate().skip(2) {
                want.extend(run.step(&[Part::decode(1, at + i as i32, n)]));
            }
            if hybrid {
                run.model.reset_state(&run.s, 0).unwrap();
            }
            run.sequence(0, &p, 10);
            if hybrid {
                run.model.begin_tree_check(&run.s, 0, &PARENTS).unwrap();
            }
            (run.check, run.tree) = (true, Some(PARENTS.to_vec()));
            let rows = run.step(&[Part::prefill(0, 10, &g)]);
            (run.check, run.tree) = (false, None);
            for (i, &r) in keep.iter().enumerate() {
                same(&want[i..=i], &rows[r as usize..=r as usize], &what);
            }
            if hybrid {
                run.model.end_tree_check(&run.s, 0, &keep).unwrap();
            }
            // The kept rows' K and V to positions 10.., where they are not already.
            let moved: Vec<(i32, i32)> = (keep.iter().enumerate())
                .map(|(i, &r)| (10 + r as i32, 10 + i as i32))
                .filter(|(f, t)| f != t)
                .collect();
            run.kv_move(0, &moved);
            // The hybrid checks again (a chain); the attention model only prefills.
            let mut got = match hybrid {
                true => check(&mut run, at, &next[..3], 2, &[])[..2].to_vec(),
                false => run.step(&[Part::prefill(0, at, &next[..2])]),
            };
            for (i, &n) in next.iter().enumerate().skip(2) {
                got.extend(run.step(&[Part::decode(0, at + i as i32, n)]));
            }
            same(&want[keep.len()..], &got, &what);
        }
    }
}

/// A check beside another sequence's decode rewinds only its own slot; the other runs as alone.
#[test]
fn a_check_beside_another_sequence() {
    let path = model_file(Arch::Qwen35, "q35-check2");
    let dev = Device::open(CPU).unwrap();
    let mut run = Run::new(&path, &dev, 2);
    std::fs::remove_file(&path).unwrap();
    let (p, g, b) = (tokens(10, 8), tokens(4, 9), tokens(8, 10));
    let alone_b = run.sequence(1, &b, 0);
    run.model.reset_state(&run.s, 0).unwrap();
    let want: Vec<_> = run.sequence(0, &[&p[..], &g[..2], &b[..3]].concat(), 0)[10..].to_vec();
    run.model.reset_state(&run.s, 0).unwrap();
    run.model.reset_state(&run.s, 1).unwrap();
    run.sequence(0, &p, 0);
    run.sequence(1, &b[..4], 0);
    let one = check(&mut run, 10, &g, 2, &[Part::decode(1, 4, b[4])]);
    let mut got = one[1..3].to_vec();
    let mut got_b = vec![one[0].clone()];
    for i in 0..3 {
        let both = run.step(&[
            Part::decode(1, 5 + i, b[5 + i as usize]),
            Part::decode(0, 12 + i, b[i as usize]),
        ]);
        got_b.push(both[0].clone());
        got.push(both[1].clone());
    }
    same(&want, &got, "the checked sequence");
    same(&alone_b[4..], &got_b, "the one beside it");
}

/// Two sequences check in one step and rewind apart: each to its own kept rows, every pair of kept
/// counts. Each then answers as a run that only saw its kept rows, through decode steps of both
/// that move them home, bit for bit; the spares all come back. Folding and not.
#[test]
fn two_checks_in_one_step_rewind_apart() {
    for fold in [true, false] {
        two_checks_rewind_apart(fold);
    }
}

fn two_checks_rewind_apart(fold: bool) {
    let path = model_file(Arch::Qwen35Moe, &format!("q35-two-checks-{fold}"));
    let dev = Device::open(CPU).unwrap();
    let mut run = Run::new(&path, &dev, 4);
    std::fs::remove_file(&path).unwrap();
    if !fold {
        run = run.unfolded();
    }
    let (pa, pb) = (tokens(10, 13), tokens(7, 14));
    let (ga, gb, next) = (tokens(4, 15), tokens(5, 16), tokens(3, 17));
    let free = run.model.check_spares_free();
    for ka in 1..=ga.len() {
        for kb in 1..=gb.len() {
            let what = format!("folding {fold}: {ka} and {kb} kept");
            // Slots 2 and 3 run only what slots 0 and 1 keep, as prefill chunks.
            let (aa, ab) = (10 + ka as i32, 7 + kb as i32);
            for slot in 0..4 {
                run.model.reset_state(&run.s, slot).unwrap();
            }
            run.sequence(2, &pa, 10);
            run.sequence(3, &pb, 7);
            let mut want_a = run.step(&[Part::prefill(2, 10, &ga[..ka])]);
            let mut want_b = run.step(&[Part::prefill(3, 7, &gb[..kb])]);
            for (i, &t) in next.iter().enumerate() {
                let i = i as i32;
                let both = run.step(&[Part::decode(2, aa + i, t), Part::decode(3, ab + i, t)]);
                want_a.push(both[0].clone());
                want_b.push(both[1].clone());
            }
            run.sequence(0, &pa, 10);
            run.sequence(1, &pb, 7);
            run.model.begin_check(&run.s, 0, ga.len() as u32).unwrap();
            run.model.begin_check(&run.s, 1, gb.len() as u32).unwrap();
            run.check = true;
            let two = run.step(&[Part::prefill(0, 10, &ga), Part::prefill(1, 7, &gb)]);
            run.check = false;
            run.model.end_check(&run.s, 0, ka as u32).unwrap();
            run.model.end_check(&run.s, 1, kb as u32).unwrap();
            let mut got_a = two[..ka].to_vec();
            let mut got_b = two[ga.len()..ga.len() + kb].to_vec();
            for (i, &t) in next.iter().enumerate() {
                let i = i as i32;
                let both = run.step(&[Part::decode(0, aa + i, t), Part::decode(1, ab + i, t)]);
                got_a.push(both[0].clone());
                got_b.push(both[1].clone());
            }
            same(&want_a, &got_a, &format!("{what}: the first"));
            same(&want_b, &got_b, &format!("{what}: the second"));
            assert_eq!(run.model.check_spares_free(), free, "{what}: spares back");
        }
    }
}

/// Two sequences that check in one step give each row, bit for bit, the logits of checking alone,
/// and after their rewinds (to each pair of `kept`) decode as if each had checked alone, on the
/// check kernels as a guessing load decodes on Metal. Slots 2 and 3 check alone, 0 and 1 together.
fn two_checks_match_alone(run: &mut Run, what: &str) {
    let (pa, pb) = (tokens(10, 13), tokens(7, 14));
    let (ga, gb, next) = (tokens(4, 15), tokens(5, 16), tokens(3, 17));
    run.splits = 2;
    for (ka, kb) in [(1, 5), (2, 3), (4, 1), (4, 5)] {
        let what = format!("{what}: {ka} and {kb} kept");
        let (aa, ab) = (10 + ka as i32, 7 + kb as i32);
        for slot in 0..4 {
            run.model.reset_state(&run.s, slot).unwrap();
        }
        for (a, b) in [(0, 1), (2, 3)] {
            run.sequence(a, &pa, 10);
            run.sequence(b, &pb, 7);
        }
        let alone = |run: &mut Run, slot: i32, at: i32, g: &[i32], kept: usize| {
            run.model
                .begin_check(&run.s, slot as u32, g.len() as u32)
                .unwrap();
            run.check = true;
            let out = run.step(&[Part::prefill(slot, at, g)]);
            run.model
                .end_check(&run.s, slot as u32, kept as u32)
                .unwrap();
            out
        };
        let mut want_a = alone(run, 2, 10, &ga, ka);
        let mut want_b = alone(run, 3, 7, &gb, kb);
        // Rewound slots that sit the next step out go home, as the engine moves them, freeing
        // their spares.
        for slot in [2, 3] {
            run.model.copy_state(&run.s, slot, slot).unwrap();
        }
        run.model.begin_check(&run.s, 0, ga.len() as u32).unwrap();
        run.model.begin_check(&run.s, 1, gb.len() as u32).unwrap();
        let two = run.step(&[Part::prefill(0, 10, &ga), Part::prefill(1, 7, &gb)]);
        run.model.end_check(&run.s, 0, ka as u32).unwrap();
        run.model.end_check(&run.s, 1, kb as u32).unwrap();
        let (mut got_a, mut got_b) = (two[..ga.len()].to_vec(), two[ga.len()..].to_vec());
        for (i, &t) in next.iter().enumerate() {
            let i = i as i32;
            let alone = run.step(&[Part::decode(2, aa + i, t), Part::decode(3, ab + i, t)]);
            let both = run.step(&[Part::decode(0, aa + i, t), Part::decode(1, ab + i, t)]);
            want_a.push(alone[0].clone());
            want_b.push(alone[1].clone());
            got_a.push(both[0].clone());
            got_b.push(both[1].clone());
        }
        run.check = false;
        same(&want_a, &got_a, &format!("{what}: the first"));
        same(&want_b, &got_b, &format!("{what}: the second"));
    }
}

#[test]
fn two_checks_in_one_step_match_alone() {
    for (arch, fold) in [
        (Arch::Qwen35, true),
        (Arch::Qwen35, false),
        (Arch::Qwen35Moe, true),
    ] {
        let what = format!("{arch:?} folding {fold}");
        let path = model_file(arch, &format!("q35-two-alone-{arch:?}-{fold}"));
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 4);
        std::fs::remove_file(&path).unwrap();
        if !fold {
            run = run.unfolded();
        }
        two_checks_match_alone(&mut run, &what);
    }
}

/// Batched replays ([`Transformer::set_batch_replays`], `LARCH_GDN_BATCH_REPLAY=1`) leave what one
/// replay a check leaves: two unfolded checks in a step beside a decode row, kept to different
/// counts over two check steps (so a check kept to one row checks again from its spare, then
/// replays home), give the same logits at every step and the same state bytes in every slot, bit
/// for bit, Qwen 4's n-gram conv included.
#[test]
fn batched_replays_match_one_at_a_time() {
    let (pa, pb, pc) = (tokens(10, 31), tokens(7, 32), tokens(8, 33));
    let (ga, gb) = (tokens(8, 34), tokens(10, 35));
    // (A's kept, B's kept) at the first check step, then at the second; A checks 4 rows a step,
    // B 5.
    let kept = [
        (2, 3, 3, 2),
        (1, 3, 2, 4),
        (3, 1, 4, 2),
        (1, 1, 3, 3),
        (4, 5, 4, 5),
        (2, 5, 1, 2),
    ];
    for arch in [Arch::Qwen35Moe, Arch::Qwen4] {
        let path = model_file(arch, &format!("batched-replays-{arch:?}"));
        let dev = Device::open(CPU).unwrap();
        let mut runs = [false, true].map(|batch| {
            let mut run = Run::new(&path, &dev, 3).unfolded();
            run.model.set_batch_replays(batch);
            run
        });
        std::fs::remove_file(&path).unwrap();
        for &(ka1, kb1, ka2, kb2) in &kept {
            let what = format!("{arch:?}: A keeps {ka1} then {ka2}, B {kb1} then {kb2}");
            let [one, batched] = runs.each_mut().map(|run| {
                for slot in 0..3 {
                    run.model.reset_state(&run.s, slot).unwrap();
                }
                run.sequence(0, &pa, 10);
                run.sequence(1, &pb, 7);
                run.sequence(2, &pc[..5], 5);
                let (mut a, mut b) = (10, 7);
                let mut logits = Vec::new();
                for (i, (ka, kb)) in [(ka1, kb1), (ka2, kb2)].into_iter().enumerate() {
                    let (ga, gb) = (&ga[4 * i..4 * i + 4], &gb[5 * i..5 * i + 5]);
                    run.model.begin_check(&run.s, 0, 4).unwrap();
                    run.model.begin_check(&run.s, 1, 5).unwrap();
                    run.check = true;
                    let c = 5 + i;
                    logits.extend(run.step(&[
                        Part::decode(2, c as i32, pc[c]),
                        Part::prefill(0, a, ga),
                        Part::prefill(1, b, gb),
                    ]));
                    run.check = false;
                    run.model.end_check(&run.s, 0, ka).unwrap();
                    run.model.end_check(&run.s, 1, kb).unwrap();
                    (a, b) = (a + ka as i32, b + kb as i32);
                }
                logits.extend(run.step(&[
                    Part::decode(2, 7, pc[7]),
                    Part::decode(0, a, pa[0]),
                    Part::decode(1, b, pb[0]),
                ]));
                let states: Vec<Vec<u8>> = (0..3)
                    .map(|slot| run.model.state_bytes(&run.s, slot).unwrap())
                    .collect();
                (logits, states)
            });
            same(&one.0, &batched.0, &what);
            for (slot, (x, y)) in one.1.iter().zip(&batched.1).enumerate() {
                assert!(x == y, "{what}: slot {slot}'s state differs");
            }
        }
    }
}

/// Batched folds ([`Transformer::set_batch_replays`] on a folding load) leave what one fold a check
/// leaves: two folding checks in a step beside a decode row, kept to different counts over two check
/// steps (rows between them and past a kept branch run on in the batch), give the same logits at
/// every step and the same state bytes in every slot, bit for bit.
#[test]
fn batched_folds_match_one_at_a_time() {
    let (pa, pb, pc) = (tokens(10, 41), tokens(7, 42), tokens(8, 43));
    let (ga, gb) = (tokens(8, 44), tokens(10, 45));
    let kept = [
        (2, 3, 3, 2),
        (1, 3, 2, 4),
        (4, 1, 1, 5),
        (1, 1, 3, 3),
        (4, 5, 4, 5),
    ];
    let path = model_file(Arch::Qwen35Moe, "batched-folds");
    let dev = Device::open(CPU).unwrap();
    let mut runs = [false, true].map(|batch| {
        let mut run = Run::new(&path, &dev, 3);
        assert!(run.model.tree_checks(), "the CPU's checks fold");
        run.model.set_batch_replays(batch);
        // Folds at the step's end, so the two arms compare batched folds with one at a time
        // (late folds have their own test).
        run.model.set_late_folds(false);
        run.model
            .alloc_checks(&run.s, Transformer::CHECK_SLOTS)
            .unwrap();
        run
    });
    std::fs::remove_file(&path).unwrap();
    for &(ka1, kb1, ka2, kb2) in &kept {
        let what = format!("A keeps {ka1} then {ka2}, B {kb1} then {kb2}");
        let [one, batched] = runs.each_mut().map(|run| {
            for slot in 0..3 {
                run.model.reset_state(&run.s, slot).unwrap();
            }
            run.sequence(0, &pa, 10);
            run.sequence(1, &pb, 7);
            run.sequence(2, &pc[..5], 5);
            let (mut a, mut b) = (10, 7);
            let mut logits = Vec::new();
            for (i, (ka, kb)) in [(ka1, kb1), (ka2, kb2)].into_iter().enumerate() {
                let (ga, gb) = (&ga[4 * i..4 * i + 4], &gb[5 * i..5 * i + 5]);
                run.model.begin_check(&run.s, 0, 4).unwrap();
                run.model.begin_check(&run.s, 1, 5).unwrap();
                run.check = true;
                let c = 5 + i;
                // A, the decode row, then B: B's fold runs on from A's over the row between them.
                logits.extend(run.step(&[
                    Part::prefill(0, a, ga),
                    Part::decode(2, c as i32, pc[c]),
                    Part::prefill(1, b, gb),
                ]));
                run.check = false;
                run.model.end_check(&run.s, 0, ka).unwrap();
                run.model.end_check(&run.s, 1, kb).unwrap();
                (a, b) = (a + ka as i32, b + kb as i32);
            }
            logits.extend(run.step(&[
                Part::decode(2, 7, pc[7]),
                Part::decode(0, a, pa[0]),
                Part::decode(1, b, pb[0]),
            ]));
            let states: Vec<Vec<u8>> = (0..3)
                .map(|slot| run.model.state_bytes(&run.s, slot).unwrap())
                .collect();
            (logits, states)
        });
        same(&one.0, &batched.0, &what);
        for (slot, (x, y)) in one.1.iter().zip(&batched.1).enumerate() {
            assert!(x == y, "{what}: slot {slot}'s state differs");
        }
    }
}

/// Late folds ([`Transformer::set_late_folds`], on unless `LARCH_LATE_FOLD=0`) leave what a fold at each check's
/// end leaves: two folding checks a step beside a decode row over two check steps, whose second step
/// holds both checks again (their folds run first in its layers), one of them as a decode row, or
/// only one (the other's fold runs before the step), then a decode step (the last folds run before
/// it), give the same logits at every step and the same state bytes in every slot, bit for bit.
#[test]
fn late_folds_match_folds_at_the_end() {
    // Qwen 4 too: its n-gram conv's pending rows fold in the step beside the layers'.
    for (arch, name) in [
        (Arch::Qwen35Moe, "late-folds"),
        (Arch::Qwen4, "late-folds-q4"),
    ] {
        let path = model_file(arch, name);
        let dev = Device::open(CPU).unwrap();
        let [at_end, late] =
            [false, true].map(|late| late_folds_run(&mut late_run(&path, &dev, late)));
        std::fs::remove_file(&path).unwrap();
        late_folds_agree(&at_end, &late, &format!("{arch:?} on the CPU"));
    }
}

/// [`late_folds_match_folds_at_the_end`] on a real hybrid GGUF and device (a Mac's Metal is device 0),
/// one load at a time, folding where the device would not by default:
///   LARCH_CHECK_GGUF=<model.gguf> cargo test --release -p larch-model --test qwen35 -- --ignored --nocapture late_folds_on
#[test]
#[ignore = "needs a hybrid GGUF: LARCH_CHECK_GGUF, LARCH_CHECK_DEVICE (default 0)"]
fn late_folds_on_a_device() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let dev = check_device();
    let [at_end, late] = [false, true].map(|late| late_folds_run(&mut late_run(&path, &dev, late)));
    late_folds_agree(&at_end, &late, &path.display().to_string());
}

/// A mixed-step case: late folds, the chunk's rows, a row snapshot of the chunk, A's and B's check rows,
/// A's and B's kept at each step.
type MixedCase = (
    bool,
    usize,
    Option<u32>,
    (usize, usize),
    (u32, u32, u32, u32),
);

/// One arm of a [`MixedCase`] on `run` (5 slots, 192 rows, folding checks): two folding checks (A in
/// slot 0, B in slot 1) beside a decode row (C, slot 2) over two check steps, each `mixed` with a chunk
/// of a prompt (P, slot 3) after the checks, or else followed by that chunk: as one prompt step when
/// `whole`, else its rows one decode step each; then a decode step of all four. Returns every row's
/// logits (per check step: C, A's rows, B's rows, the chunk's rows; then the last step's 4) and the
/// state bytes of the 5 slots (slot 4 takes the row snapshot).
fn mixed_arm(
    run: &mut Run,
    case: MixedCase,
    mixed: bool,
    whole: bool,
) -> (Vec<Vec<f32>>, Vec<Vec<u8>>) {
    let (late, len, snap, (ra, rb), (ka1, kb1, ka2, kb2)) = case;
    let (pa, pb, pc, pp) = (
        tokens(10, 71),
        tokens(7, 72),
        tokens(8, 73),
        tokens(320, 74),
    );
    let (ga, gb) = (tokens(8, 75), tokens(10, 76));
    // From the next alloc_checks: the checks again, so `late` holds for this arm's run.
    run.model.set_late_folds(late);
    run.model
        .alloc_checks(&run.s, Transformer::CHECK_SLOTS)
        .unwrap();
    for slot in 0..5 {
        run.model.reset_state(&run.s, slot).unwrap();
    }
    run.sequence(0, &pa, 10);
    run.sequence(1, &pb, 7);
    run.sequence(2, &pc[..5], 5);
    run.sequence(3, &pp[..6], 6);
    let (mut a, mut b, mut p) = (10, 7, 6);
    let mut logits = Vec::new();
    for (i, (ka, kb)) in [(ka1, kb1), (ka2, kb2)].into_iter().enumerate() {
        let (ga, gb) = (&ga[4 * i..4 * i + ra], &gb[5 * i..5 * i + rb]);
        let chunk = || Part::prefill(3, p as i32, &pp[p..p + len]);
        run.model.begin_check(&run.s, 0, ra as u32).unwrap();
        run.model.begin_check(&run.s, 1, rb as u32).unwrap();
        let c = 5 + i;
        let mut parts = vec![
            Part::decode(2, c as i32, pc[c]),
            Part::prefill(0, a, ga),
            Part::prefill(1, b, gb),
        ];
        run.check = true;
        if mixed {
            if let Some(row) = snap {
                run.model.snapshot_row(3, row, 4).unwrap();
            }
            parts.push(chunk());
            run.prompts = 1;
            logits.extend(run.step(&parts));
            run.prompts = 0;
        } else {
            logits.extend(run.step(&parts));
        }
        run.check = false;
        run.model.end_check(&run.s, 0, ka).unwrap();
        run.model.end_check(&run.s, 1, kb).unwrap();
        run.model.settle_checks(&run.s).unwrap();
        if !mixed && whole {
            if let Some(row) = snap {
                run.model.snapshot_row(3, row, 4).unwrap();
            }
            logits.extend(run.step(&[chunk()]));
        } else if !mixed {
            // The chunk's rows one decode step each, row-invariant on the CPU as the exact checks' kernels
            // are; a snapshot of a row is a copy of the state after it.
            for (t, &tok) in pp[p..p + len].iter().enumerate() {
                logits.extend(run.step(&[Part::decode(3, p as i32 + t as i32, tok)]));
                if snap == Some(t as u32) {
                    run.model.copy_state(&run.s, 3, 4).unwrap();
                }
            }
        }
        (a, b, p) = (a + ka as i32, b + kb as i32, p + len);
    }
    logits.extend(run.step(&[
        Part::decode(2, 7, pc[7]),
        Part::decode(0, a, pa[0]),
        Part::decode(1, b, pb[0]),
        Part::decode(3, p as i32, pp[0]),
    ]));
    let states = (0..5)
        .map(|slot| run.model.state_bytes(&run.s, slot).unwrap())
        .collect();
    (logits, states)
}

/// A 5-slot, 192-row run of `path` on `dev` whose checks fold.
fn mixed_run(path: &Path, dev: &Device) -> Run {
    let mut run = Run::wide(path, dev, 5, 192);
    run.model.set_check_fold(true);
    run.model
        .alloc_checks(&run.s, Transformer::CHECK_SLOTS)
        .unwrap();
    assert!(run.model.mixed_checks(), "the load takes mixed steps");
    run
}

/// A check step that feeds a prompt chunk after its checks ([`StepBatch::prompt_chunks`],
/// `LARCH_GUESS_IN_PROMPT=1`) leaves what its checks in one step and the chunk in the next leave: two
/// folding checks beside a decode row, then a prompt's chunk, over two such steps (the second takes the
/// first's late folds where it has the record's rows), then a decode step of all four, give the same
/// logits at every row and the same state bytes in every slot, bit for bit, with late folds or folds at
/// the end, chunks within and past the record's 96 rows (whose checks' part alone is recorded), and a
/// row snapshot (a cut save) in the chunk.
#[test]
fn a_mixed_step_matches_its_checks_then_its_prompt() {
    let path = model_file(Arch::Qwen35Moe, "mixed-steps");
    let dev = Device::open(CPU).unwrap();
    // Checks of one row alone do not fold.
    let cases: [MixedCase; 8] = [
        (true, 20, None, (4, 5), (2, 3, 3, 2)),
        (true, 100, Some(13), (4, 5), (4, 1, 1, 5)),
        (false, 100, None, (4, 5), (1, 5, 4, 4)),
        (false, 30, Some(29), (4, 5), (3, 3, 2, 1)),
        (true, 150, Some(0), (4, 5), (4, 5, 4, 5)),
        (true, 60, Some(7), (4, 5), (1, 1, 2, 3)),
        (true, 120, Some(3), (1, 1), (1, 1, 1, 1)),
        (true, 40, None, (4, 1), (3, 1, 4, 1)),
    ];
    for case in cases {
        let what = format!("{case:?}");
        let [split, mixed] =
            [false, true].map(|mixed| mixed_arm(&mut mixed_run(&path, &dev), case, mixed, false));
        same(&split.0, &mixed.0, &what);
        for (slot, (x, y)) in split.1.iter().zip(&mixed.1).enumerate() {
            assert!(x == y, "{what}: slot {slot}'s state differs");
        }
    }
    std::fs::remove_file(&path).unwrap();
}

/// A sequence whose last check left a late fold, its next turn a prompt chunk in the very next
/// check step (beside another sequence's check), runs that fold before the step, as before a step
/// of its own: the step's checks' part takes only its checks' folds. Its logits at every row and
/// every slot's state bytes match the chunk's rows one decode step each after the check step, bit
/// for bit. With the chunk's fold routed into the checks' part, the CPU's fold refused the step
/// (InvalidArg); Metal's, which clamps a count past its rows, would fold fewer rows.
#[test]
fn a_prompt_chunk_after_its_own_check_runs_its_fold_first() {
    let path = model_file(Arch::Qwen35Moe, "chunk-after-check");
    let dev = Device::open(CPU).unwrap();
    let (pa, pb) = (tokens(10, 81), tokens(7, 82));
    let (ga, gb, next) = (tokens(8, 83), tokens(5, 84), tokens(12, 85));
    let [split, mixed] = [false, true].map(|mixed| {
        let mut run = mixed_run(&path, &dev);
        run.sequence(0, &pa, 10);
        run.sequence(1, &pb, 7);
        // A and B check; B keeps 3 of its 5 rows, its fold queued.
        run.model.begin_check(&run.s, 0, 4).unwrap();
        run.model.begin_check(&run.s, 1, 5).unwrap();
        run.check = true;
        let mut logits = run.step(&[Part::prefill(0, 10, &ga[..4]), Part::prefill(1, 7, &gb)]);
        run.check = false;
        run.model.end_check(&run.s, 0, 2).unwrap();
        run.model.end_check(&run.s, 1, 3).unwrap();
        run.model.settle_checks(&run.s).unwrap();
        // A checks again; B's next turn reads its prompt, in the same step or after it.
        run.model.begin_check(&run.s, 0, 4).unwrap();
        run.check = true;
        let mut parts = vec![Part::prefill(0, 12, &ga[4..])];
        if mixed {
            parts.push(Part::prefill(1, 10, &next));
            run.prompts = 1;
        }
        logits.extend(run.step(&parts));
        (run.check, run.prompts) = (false, 0);
        run.model.end_check(&run.s, 0, 3).unwrap();
        run.model.settle_checks(&run.s).unwrap();
        if !mixed {
            for (t, &tok) in next.iter().enumerate() {
                logits.extend(run.step(&[Part::decode(1, 10 + t as i32, tok)]));
            }
        }
        logits.extend(run.step(&[Part::decode(0, 15, pa[0]), Part::decode(1, 22, pb[0])]));
        let states: Vec<Vec<u8>> = (0..5)
            .map(|slot| run.model.state_bytes(&run.s, slot).unwrap())
            .collect();
        (logits, states)
    });
    std::fs::remove_file(&path).unwrap();
    same(&split.0, &mixed.0, "a chunk after its own check");
    for (slot, (x, y)) in split.1.iter().zip(&mixed.1).enumerate() {
        assert!(x == y, "slot {slot}'s state differs");
    }
}

/// How far a device's logits for some rows sit from a reference's, per part of a step's rows: each row's largest
/// difference over its reference's largest |logit| (`rel`), and whether its top token is the reference's.
#[derive(Default)]
struct PartDiffs {
    /// (row, rel, largest difference, reference's largest |logit|, top token the same, reference's top-two gap).
    rows: Vec<(usize, f32, f32, f32, bool, f32)>,
}

impl PartDiffs {
    fn add(&mut self, i: usize, want: &[f32], got: &[f32]) {
        let argmax = |l: &[f32]| (0..l.len()).fold(0, |a, i| if l[i] > l[a] { i } else { a });
        let diff = (want.iter().zip(got))
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (wt, gt) = (argmax(want), argmax(got));
        let second = (want.iter().enumerate())
            .filter(|&(j, _)| j != wt)
            .fold(f32::MIN, |m, (_, &x)| m.max(x));
        self.rows
            .push((i, diff / scale, diff, scale, wt == gt, want[wt] - second));
    }

    /// The rows over `bound` (rel), as row indices.
    fn over(&self, bound: f32) -> Vec<usize> {
        self.rows
            .iter()
            .filter(|r| r.1 > bound)
            .map(|r| r.0)
            .collect()
    }

    /// The largest rel, 0 for no rows.
    fn max(&self) -> f32 {
        self.rows.iter().fold(0f32, |m, r| m.max(r.1))
    }

    /// max and p90 of rel, rows within 2%, rows over it, top-token agreement.
    fn line(&self) -> String {
        let mut rel: Vec<f32> = self.rows.iter().map(|r| r.1).collect();
        rel.sort_by(f32::total_cmp);
        let at = |q: f64| {
            rel.get(((rel.len() as f64 - 1.0) * q).round() as usize)
                .copied()
                .unwrap_or(0.0)
        };
        let over = self.over(0.02);
        let tops = self.rows.iter().filter(|r| r.4).count();
        format!(
            "{} rows: rel max {:.4} p90 {:.4}, {} within 2% (over: {over:?}), top token the same {tops}/{}",
            rel.len(),
            at(1.0),
            at(0.9),
            rel.len() - over.len(),
            rel.len()
        )
    }

    /// Prints [`Self::line`] for the part `name` of `what`, and with `diag` every row.
    fn print(&self, what: &str, name: &str, diag: bool) {
        println!("{what}: {name}: {}", self.line());
        if diag {
            for &(i, rel, diff, scale, top, gap) in &self.rows {
                println!(
                    "  {name} row {i}: rel {rel:.5} ({diff:.4} of {scale:.3}), top the same {top}, top-two gap {gap:.4}"
                );
            }
        }
    }
}

/// How far a mixed step may move a prompt's rows on a device ([`a_mixed_step_on_a_device`]), as a multiple of the
/// largest move ordinary batching makes at the same place ([`beside_another_prompt`]); the bound is never under
/// 2%. On q36 (M5, 11 Dec) a mixed step's largest move was 0.68 to 1.22 times ordinary batching's, step by step,
/// over chunks of 100 and 150 rows.
const MIXED_OVER_PLAIN: f32 = 1.5;

/// The parts [`beside_another_prompt`] measures, in its order.
const BESIDE_PARTS: [&str; 3] = [
    "step 1's chunk rows",
    "step 2's chunk rows",
    "decode row after",
];

/// What ordinary batching does to a prompt's rows on `run`'s device: two chunks of `len` rows of a prompt (slot 3,
/// after 6 rows of it, the chunks [`mixed_arm`] feeds), each in a plain prompt step of its own rows, against the
/// same chunks each after 10 rows of another sequence's prompt (slot 0, from its start) in one prompt step, no
/// checks, then a decode row of the prompt. The second step starts from the state the first left, as a mixed
/// arm's second check step does. Returns the rows' differences by [`BESIDE_PARTS`] and whether slot 3's state is
/// the same; asserts finite logits.
fn beside_another_prompt(run: &mut Run, len: usize) -> ([PartDiffs; 3], bool) {
    // The other prompt's 10 rows a step.
    let (pp, other, o) = (tokens(320, 74), tokens(20, 71), 10);
    let [alone, beside] = [false, true].map(|beside| {
        for slot in [0, 3] {
            run.model.reset_state(&run.s, slot).unwrap();
        }
        run.sequence(3, &pp[..6], 6);
        let mut logits = Vec::new();
        for step in 0..2 {
            let at = 6 + step * len;
            let chunk = Part::prefill(3, at as i32, &pp[at..at + len]);
            logits.extend(match beside {
                true => {
                    let rows = &other[o * step..o * (step + 1)];
                    let first = Part::prefill(0, (o * step) as i32, rows);
                    run.step(&[first, chunk]).split_off(o)
                }
                false => run.step(&[chunk]),
            });
        }
        logits.extend(run.step(&[Part::decode(3, (6 + 2 * len) as i32, pp[0])]));
        (logits, run.model.state_bytes(&run.s, 3).unwrap())
    });
    let mut parts: [PartDiffs; 3] = Default::default();
    for (i, (want, got)) in alone.0.iter().zip(&beside.0).enumerate() {
        assert!(
            got.iter().all(|x| x.is_finite()),
            "{len}-row chunks beside another prompt: row {i} not finite"
        );
        parts[(i / len).min(2)].add(i, want, got);
    }
    (parts, alone.1 == beside.1)
}

/// [`a_mixed_step_matches_its_checks_then_its_prompt`] on a real hybrid GGUF and device (a Mac's Metal is device 0),
/// one load, against the same check step followed by the chunk as its own prompt step (so the chunk's rows take a
/// prompt step's kernels in both arms where checks are not exact). A device kernel may compute a row by the step's
/// rows, and a mixed step has more rows than either step it replaces, so this asserts within bounds. Every check
/// row's logits are within 2% of the row's largest logit (the bound the drafter and learn references hold a
/// device's logits to: the same sums in another order). The chunk's rows of each step, and the prompt's row in the
/// last decode step, move no more than [`MIXED_OVER_PLAIN`] times as far as ordinary batching moves the same rows
/// ([`beside_another_prompt`]: the same chunks beside another prompt's rows, measured on the same load), and never
/// past 2% where that moves them less; the last step's other rows hold 2%. Every check row and the chunk's last
/// row keep the top token, unless the reference's top two are closer than the row's largest difference. Under
/// exact checks (LARCH_EXACT_CHECKS=1 on Metal) the check rows are row-invariant, so they must match bit for bit.
/// It prints, per part (check rows, each step's chunk rows, the last decode step) and for ordinary batching's,
/// max and p90 of each row's largest difference over its largest logit, the rows over 2% and top-token agreement,
/// and whether each slot's state is the same, for every case before it asserts; LARCH_MIXED_DIAG=1 also prints
/// every row:
///   LARCH_CHECK_GGUF=<model.gguf> cargo test --release -p larch-model --test qwen35 -- --ignored --nocapture a_mixed_step_on
#[test]
#[ignore = "needs a hybrid GGUF: LARCH_CHECK_GGUF, LARCH_CHECK_DEVICE (default 0); LARCH_MIXED_DIAG=1 prints every row"]
fn a_mixed_step_on_a_device() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let dev = check_device();
    let exact = larch_model::exact_checks(dev.props().unwrap().backend);
    let diag = std::env::var("LARCH_MIXED_DIAG").is_ok_and(|v| v == "1");
    let mut run = mixed_run(&path, &dev);
    let cases: [MixedCase; 3] = [
        (true, 100, None, (4, 5), (2, 3, 3, 2)),
        (true, 150, Some(13), (4, 5), (4, 1, 1, 5)),
        (false, 100, None, (4, 5), (1, 5, 4, 4)),
    ];
    let mut failed = Vec::new();
    for case in cases {
        let what = format!("{}: {case:?}", path.display());
        let (_, len, _, (ra, rb), _) = case;
        let split = mixed_arm(&mut run, case, false, true);
        let mixed = mixed_arm(&mut run, case, true, false);
        let (plain, _) = beside_another_prompt(&mut run, len);
        assert_eq!(split.0.len(), mixed.0.len(), "{what}");
        // Each check step's rows: C, A's, B's, then the chunk's; then the last step's 4 (C, A, B, the prompt).
        let checks = 1 + ra + rb;
        let mut parts: [PartDiffs; 3] = Default::default();
        // The chunk rows by check step, and the last step's prompt row apart from its other rows.
        let mut steps: [PartDiffs; 2] = Default::default();
        let mut last: [PartDiffs; 2] = Default::default();
        for (i, (want, got)) in split.0.iter().zip(&mixed.0).enumerate() {
            let at = i % (checks + len);
            let part = match i >= 2 * (checks + len) {
                true => 2,
                false if at < checks => 0,
                false => 1,
            };
            assert!(
                got.iter().all(|x| x.is_finite()),
                "{what}: row {i} not finite"
            );
            parts[part].add(i, want, got);
            match part {
                1 => steps[i / (checks + len)].add(i, want, got),
                2 => last[usize::from(i + 1 == split.0.len())].add(i, want, got),
                _ => {}
            }
            if exact && part == 0 && want != got {
                failed.push(format!("{what}: exact check row {i} differs"));
            }
        }
        for (name, p) in BESIDE_PARTS.iter().zip(&plain) {
            p.print(&what, &format!("ordinary batching, {name}"), false);
        }
        parts[1].print(&what, "chunk rows", false);
        parts[2].print(&what, "last step", false);
        let beyond = |p: &PartDiffs| (MIXED_OVER_PLAIN * p.max()).max(0.02);
        let bounded = [
            ("check rows", &parts[0], 0.02),
            ("step 1's chunk rows", &steps[0], beyond(&plain[0])),
            ("step 2's chunk rows", &steps[1], beyond(&plain[1])),
            ("last step's C, A and B", &last[0], 0.02),
            ("last step's prompt row", &last[1], beyond(&plain[2])),
        ];
        for (name, p, bound) in bounded {
            p.print(&what, &format!("{name} (bound {bound:.4})"), diag);
            for &(i, rel, diff, scale, _, _) in &p.rows {
                if rel > bound {
                    failed.push(format!(
                        "{what}: {name} row {i} off by {diff} against {scale} (bound {bound:.4})"
                    ));
                }
            }
        }
        // The top token of every check row and of each chunk's last row (rows checks + len - 1 of each step).
        let ends = |i: usize| i % (checks + len) == checks + len - 1;
        let tops = (parts[0].rows.iter()).chain(parts[1].rows.iter().filter(|r| ends(r.0)));
        for &(i, _, diff, _, top, gap) in tops {
            if !top && gap >= diff {
                failed.push(format!("{what}: row {i}'s top token differs (top-two gap {gap}, largest difference {diff})"));
            }
        }
        let same: Vec<bool> = split.1.iter().zip(&mixed.1).map(|(x, y)| x == y).collect();
        println!("{what}: exact checks {exact}; slots 0-4 state the same: {same:?}");
    }
    assert!(
        failed.is_empty(),
        "{} failed:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

/// [`beside_another_prompt`] on a real GGUF and device for chunks of 100 and 150 rows: what a step's row count
/// alone does to a prompt's rows, the reference [`a_mixed_step_on_a_device`] holds its chunk rows to. A
/// measurement: it prints each step's chunk rows and the decode row after as [`a_mixed_step_on_a_device`]'s
/// per-part lines, and whether slot 3's state is the same, and asserts only finite logits; LARCH_MIXED_DIAG=1
/// also prints every row:
///   LARCH_CHECK_GGUF=<model.gguf> cargo test --release -p larch-model --test qwen35 -- --ignored --nocapture prompt_rows_beside
#[test]
#[ignore = "needs a hybrid GGUF: LARCH_CHECK_GGUF, LARCH_CHECK_DEVICE (default 0); LARCH_MIXED_DIAG=1 prints every row"]
fn prompt_rows_beside_another_prompt_on_a_device() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let dev = check_device();
    let diag = std::env::var("LARCH_MIXED_DIAG").is_ok_and(|v| v == "1");
    let mut run = mixed_run(&path, &dev);
    for len in [100, 150] {
        let what = format!("{}: {len}-row chunks", path.display());
        let (parts, same) = beside_another_prompt(&mut run, len);
        for (name, p) in BESIDE_PARTS.iter().zip(&parts) {
            p.print(&what, name, diag);
        }
        println!("{what}: slot 3's state the same: {same}");
    }
}

/// A check step's prompt chunks need a load that takes them (a folding load's; `Unsupported` from one
/// whose checks snapshot into spares) and come after its checks, none of them a check and none past its
/// rows (`InvalidArg`), and a row snapshot in such a step names a prompt chunk's row; each refusal moves
/// no state.
#[test]
fn a_mixed_step_refuses_what_it_cannot_route() {
    let path = model_file(Arch::Qwen35Moe, "mixed-refused");
    let dev = Device::open(CPU).unwrap();
    let (pa, pp, g) = (tokens(10, 81), tokens(40, 82), tokens(4, 83));
    for on in [false, true] {
        let mut run = Run::new(&path, &dev, 3);
        if !on {
            run = run.unfolded();
        }
        assert_eq!(run.model.mixed_checks(), on);
        run.sequence(0, &pa, 10);
        run.sequence(1, &pp[..6], 6);
        let before: Vec<Vec<u8>> = (0..3)
            .map(|slot| run.model.state_bytes(&run.s, slot).unwrap())
            .collect();
        run.check = true;
        // (the refusal, the step's prompt chunks, its parts, a row snapshot before it)
        type Try = (KError, usize, Vec<Part>, Option<(u32, u32, u32)>);
        let mut tries: Vec<Try> = vec![
            // The check among the prompt chunks.
            (
                KError::InvalidArg,
                1,
                vec![Part::prefill(1, 6, &pp[6..20]), Part::prefill(0, 10, &g)],
                None,
            ),
            // Every chunk a prompt chunk.
            (
                KError::InvalidArg,
                2,
                vec![Part::prefill(0, 10, &g), Part::prefill(1, 6, &pp[6..20])],
                None,
            ),
            // A row snapshot of the check.
            (
                KError::InvalidArg,
                1,
                vec![Part::prefill(0, 10, &g), Part::prefill(1, 6, &pp[6..20])],
                Some((0, 1, 2)),
            ),
        ];
        if !on {
            // Off, a step the load would route is refused as such; the layout's own checks come first.
            tries.retain(|t| t.1 == 2);
            let fine = vec![Part::prefill(0, 10, &g), Part::prefill(1, 6, &pp[6..20])];
            tries.push((KError::Unsupported, 1, fine, None));
        }
        for (i, (want, prompts, parts, snap)) in tries.into_iter().enumerate() {
            run.model.begin_check(&run.s, 0, 4).unwrap();
            if let Some((slot, row, into)) = snap {
                run.model.snapshot_row(slot, row, into).unwrap();
            }
            run.prompts = prompts;
            let r = run.step_with(&parts, true);
            run.prompts = 0;
            assert_eq!(r.err(), Some(want), "{on} {i}");
            assert_eq!(run.model.end_check(&run.s, 0, 1), Err(KError::InvalidArg));
        }
        run.check = false;
        for (slot, b) in before.iter().enumerate() {
            let now = run.model.state_bytes(&run.s, slot as u32).unwrap();
            assert!(&now == b, "{on}: slot {slot} moved");
        }
    }
    std::fs::remove_file(&path).unwrap();
}

/// A late-folding step that fails after its routing took a check's fold (here at its embedding, an
/// out-of-range token) leaves the fold queued: the slot's state still takes the kept rows, the bytes a
/// run without the failed step leaves.
#[test]
fn a_failed_step_keeps_its_late_folds() {
    let path = model_file(Arch::Qwen35Moe, "late-fold-fail");
    let dev = Device::open(CPU).unwrap();
    let (prompt, guess) = (tokens(10, 61), tokens(4, 62));
    let [kept, failed] = [false, true].map(|fail| {
        let mut run = late_run(&path, &dev, true);
        run.sequence(0, &prompt, 10);
        run.model.begin_check(&run.s, 0, 4).unwrap();
        run.check = true;
        run.step(&[Part::prefill(0, 10, &guess)]);
        run.check = false;
        run.model.end_check(&run.s, 0, 3).unwrap();
        run.model.settle_checks(&run.s).unwrap();
        if fail {
            // The next check of slot 0 routes the fold as its pending rows, then fails.
            run.model.begin_check(&run.s, 0, 4).unwrap();
            run.check = true;
            let r = run.step_with(&[Part::prefill(0, 13, &[i32::MAX; 4])], true);
            run.check = false;
            assert!(r.is_err(), "an out-of-range token fails the step");
        }
        run.model.state_bytes(&run.s, 0).unwrap()
    });
    std::fs::remove_file(&path).unwrap();
    assert!(kept == failed, "the failed step lost slot 0's fold");
}

/// A run of 3 slots whose checks fold, late where `late`.
fn late_run(path: &Path, dev: &Device, late: bool) -> Run {
    let mut run = Run::new(path, dev, 3);
    run.model.set_check_fold(true);
    run.model.set_late_folds(late);
    run.model
        .alloc_checks(&run.s, Transformer::CHECK_SLOTS)
        .unwrap();
    assert!(run.model.tree_checks(), "the device's checks fold");
    run
}

/// The cases of [`late_folds_match_folds_at_the_end`] on `run`: each case's logits and slots' state
/// bytes, with what it is.
type LateCase = (String, Vec<Vec<f32>>, Vec<Vec<u8>>);

fn late_folds_run(run: &mut Run) -> Vec<LateCase> {
    let (pa, pb, pc) = (tokens(10, 51), tokens(7, 52), tokens(8, 53));
    let (ga, gb) = (tokens(8, 54), tokens(10, 55));
    let kept = [(2, 3, 3, 2), (1, 3, 2, 4), (4, 1, 1, 5), (4, 5, 4, 5)];
    // B's part of the second step: a check, a decode row, or none.
    let cases = [0, 1, 2].iter().cycle().zip(&kept);
    cases
        .map(|(b2, &(ka1, kb1, ka2, kb2))| {
            let what =
                format!("A keeps {ka1} then {ka2}, B {kb1} then {kb2} (B's second step {b2})");
            for slot in 0..3 {
                run.model.reset_state(&run.s, slot).unwrap();
            }
            run.sequence(0, &pa, 10);
            run.sequence(1, &pb, 7);
            run.sequence(2, &pc[..5], 5);
            let (mut a, mut b) = (10, 7);
            let mut logits = Vec::new();
            for (i, (ka, kb)) in [(ka1, kb1), (ka2, kb2)].into_iter().enumerate() {
                let (ga, gb) = (&ga[4 * i..4 * i + 4], &gb[5 * i..5 * i + 5]);
                let checks_b = i == 0 || *b2 == 0;
                run.model.begin_check(&run.s, 0, 4).unwrap();
                if checks_b {
                    run.model.begin_check(&run.s, 1, 5).unwrap();
                }
                run.check = true;
                let c = 5 + i;
                let mut parts = vec![Part::prefill(0, a, ga), Part::decode(2, c as i32, pc[c])];
                match (checks_b, b2) {
                    (true, _) => parts.push(Part::prefill(1, b, gb)),
                    (false, 1) => parts.push(Part::decode(1, b, gb[0])),
                    _ => {}
                }
                logits.extend(run.step(&parts));
                run.check = false;
                run.model.end_check(&run.s, 0, ka).unwrap();
                a += ka as i32;
                if checks_b {
                    run.model.end_check(&run.s, 1, kb).unwrap();
                    b += kb as i32;
                } else if *b2 == 1 {
                    b += 1;
                }
                run.model.settle_checks(&run.s).unwrap();
            }
            logits.extend(run.step(&[
                Part::decode(2, 7, pc[7]),
                Part::decode(0, a, pa[0]),
                Part::decode(1, b, pb[0]),
            ]));
            let states: Vec<Vec<u8>> = (0..3)
                .map(|slot| run.model.state_bytes(&run.s, slot).unwrap())
                .collect();
            (what, logits, states)
        })
        .collect()
}

/// Each case of `late` gives `at_end`'s logits and state bytes, bit for bit.
fn late_folds_agree(at_end: &[LateCase], late: &[LateCase], what: &str) {
    assert_eq!(at_end.len(), late.len());
    for ((case, x, xs), (_, y, ys)) in at_end.iter().zip(late) {
        let what = format!("{what}: {case}");
        same(x, y, &what);
        for (slot, (x, y)) in xs.iter().zip(ys).enumerate() {
            assert!(x == y, "{what}: slot {slot}'s state differs");
        }
    }
}

/// [`two_checks_match_alone`] on a real hybrid GGUF and device (a Mac's Metal is device 0):
///   LARCH_CHECK_GGUF=<model.gguf> cargo test --release -p larch-model --test qwen35 -- --ignored --nocapture two_checks_on
#[test]
#[ignore = "needs a hybrid GGUF: LARCH_CHECK_GGUF, LARCH_CHECK_DEVICE (default 0)"]
fn two_checks_on_a_device() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let mut run = Run::new(&path, &check_device(), 4);
    two_checks_match_alone(&mut run, &path.display().to_string());
}

/// Checks share the spares, one a check whatever its rows: once they are all taken another check
/// is refused and takes nothing, and a check of one row, which never rewinds, needs none. Folding
/// checks take none: every slot checks at once.
#[test]
fn checks_share_the_spares() {
    let path = model_file(Arch::Qwen35, "q35-spares");
    let dev = Device::open(CPU).unwrap();
    let spares = Transformer::CHECK_SLOTS;
    let mut folding = Run::new(&path, &dev, spares + 1);
    let mut run = Run::new(&path, &dev, spares + 1).unfolded();
    std::fs::remove_file(&path).unwrap();
    let (m, s) = (&mut folding.model, &folding.s);
    assert_eq!(m.check_spares_free(), None);
    for slot in 0..=spares {
        m.begin_check(s, slot, Transformer::CHECK_ROWS).unwrap();
    }
    let (m, s) = (&mut run.model, &run.s);
    assert_eq!(m.check_spares_free(), Some(spares));
    m.begin_check(s, 0, Transformer::CHECK_ROWS).unwrap();
    assert_eq!(m.check_spares_free(), Some(spares - 1));
    for slot in 1..spares {
        m.begin_check(s, slot, 2).unwrap();
    }
    assert_eq!(m.check_spares_free(), Some(0));
    assert_eq!(m.begin_check(s, spares, 2), Err(KError::Unsupported));
    m.begin_check(s, spares, 1).unwrap();
    assert_eq!(m.check_spares_free(), Some(0));
}

/// A check rewound to each `kept` of 8 rows leaves the state those rows alone leave: its rows and
/// the decode rows after it match decoding only the kept rows, one a step, bit for bit, on the
/// check kernels (a check row is a decode row there). Slot 0 checks, slot 1 decodes.
fn rewinds_match_decode(run: &mut Run, what: &str) {
    let (p, g, next) = (tokens(10, 5), tokens(8, 6), tokens(3, 7));
    run.splits = 2;
    for kept in 1..=g.len() {
        let what = format!("{what}: {kept} of {} kept", g.len());
        for slot in 0..2 {
            run.model.reset_state(&run.s, slot).unwrap();
            run.sequence(slot as i32, &p, 10);
        }
        run.check = true;
        let at = 10 + kept as i32;
        let mut want: Vec<_> = (0..kept)
            .flat_map(|i| run.step(&[Part::decode(1, 10 + i as i32, g[i])]))
            .collect();
        let mut got = check(run, 10, &g, kept, &[]);
        run.check = true;
        got.truncate(kept);
        for (i, &t) in next.iter().enumerate() {
            want.extend(run.step(&[Part::decode(1, at + i as i32, t)]));
            got.extend(run.step(&[Part::decode(0, at + i as i32, t)]));
        }
        run.check = false;
        same(&want, &got, &what);
    }
}

#[test]
fn a_rewound_check_is_decode_bit_for_bit() {
    for (arch, fold) in [
        (Arch::Qwen35, true),
        (Arch::Qwen35, false),
        (Arch::Qwen35Moe, true),
        (Arch::Qwen4, false),
    ] {
        let what = format!("{arch:?} folding {fold}");
        let path = model_file(arch, &format!("q35-rewind-{arch:?}-{fold}"));
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 2);
        std::fs::remove_file(&path).unwrap();
        if !fold {
            run = run.unfolded();
        }
        rewinds_match_decode(&mut run, &what);
    }
}

/// [`rewinds_match_decode`] on a real hybrid GGUF and device (a Mac's Metal is device 0):
///   LARCH_CHECK_GGUF=<model.gguf> cargo test --release -p larch-model --test qwen35 -- --ignored --nocapture rewinds_on
#[test]
#[ignore = "needs a hybrid GGUF: LARCH_CHECK_GGUF, LARCH_CHECK_DEVICE (default 0)"]
fn rewinds_on_a_device() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let mut run = Run::new(&path, &check_device(), 2);
    rewinds_match_decode(&mut run, &path.display().to_string());
}

/// Check steps give each row, bit for bit, the logits of decoding it alone at the same attention
/// splits: two chunks of 10 rows in one step (past every one-row kernel's row count), then a chunk
/// beside another sequence's decode row. After the same prompt prefill in three slots.
fn check_chunks_match_decode(run: &mut Run, what: &str) {
    let (p, g) = (tokens(8, 11), tokens(20, 12));
    run.splits = 2;
    for slot in 0..3 {
        if run.model.state_slots() > 0 {
            run.model.reset_state(&run.s, slot).unwrap();
        }
        run.step(&[Part::prefill(slot as i32, 0, &p)]);
    }
    let want: Vec<_> = (0..20)
        .flat_map(|i| run.step(&[Part::decode(0, 8 + i as i32, g[i])]))
        .collect();
    run.check = true;
    let two = run.step(&[Part::prefill(1, 8, &g[..10]), Part::prefill(2, 8, &g[..10])]);
    let beside = run.step(&[Part::decode(2, 18, g[10]), Part::prefill(1, 18, &g[10..])]);
    run.check = false;
    same(
        &want[..10],
        &two[..10],
        &format!("{what}: first of two chunks"),
    );
    same(
        &want[..10],
        &two[10..],
        &format!("{what}: second of two chunks"),
    );
    same(
        &want[10..11],
        &beside[..1],
        &format!("{what}: decode row beside"),
    );
    same(&want[10..], &beside[1..], &format!("{what}: chunk beside"));
}

#[test]
fn a_check_chunk_is_decode_bit_for_bit() {
    for arch in [
        Arch::Llama,
        Arch::Qwen2,
        Arch::Qwen3,
        Arch::Qwen3Moe,
        Arch::Qwen35,
        Arch::Qwen35Moe,
        Arch::Qwen4,
    ] {
        let what = format!("{arch:?}");
        let path = model_file(arch, &format!("check-{what}"));
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 3);
        std::fs::remove_file(&path).unwrap();
        check_chunks_match_decode(&mut run, &what);
    }
}

/// The same for the MoE archs on the optimized CPU device, which also runs a GPU model's host
/// experts: its mmvq_id groups a call's pairs by expert from 4 per expert used, which a 10-row chunk
/// over 4 experts reaches and a one-row decode never does.
#[test]
fn a_moe_check_chunk_is_decode_bit_for_bit_on_cpu_compute() {
    for arch in [Arch::Qwen3Moe, Arch::Qwen35Moe, Arch::Qwen4] {
        let what = format!("{arch:?} on CPU_COMPUTE");
        let path = model_file(arch, &format!("check-fast-{arch:?}"));
        let dev = Device::open(CPU_COMPUTE).unwrap();
        let mut run = Run::new(&path, &dev, 3);
        std::fs::remove_file(&path).unwrap();
        check_chunks_match_decode(&mut run, &what);
    }
}

/// A check step on a model with a pool stays on the CPU path: the bits of a model without one,
/// while the prefill-only step before it streams.
#[test]
fn a_check_step_does_not_stream() {
    let path = model_file(Arch::Qwen3Moe, "stream-check");
    let dev = Device::open(CPU).unwrap();
    let place = |stream_rows| Placement {
        cpu_expert_layers: tiny::LAYERS,
        stream_rows,
    };
    let (mut streamed, mut cpu) = (
        Run::placed(&path, &dev, 3, place(1)),
        Run::placed(&path, &dev, 3, place(0)),
    );
    std::fs::remove_file(&path).unwrap();
    assert!(streamed.model.alloc_stream_pool(&streamed.s).unwrap());
    let (p, g) = (tokens(8, 11), tokens(10, 12));
    streamed.step(&[Part::prefill(0, 0, &p)]);
    assert_eq!(streamed.model.streamed_steps(), 1, "a prefill step streams");
    streamed.check = true;
    cpu.check = true;
    same(
        &cpu.step(&[Part::prefill(1, 0, &g)]),
        &streamed.step(&[Part::prefill(1, 0, &g)]),
        "a check step",
    );
    assert_eq!(
        streamed.model.streamed_steps(),
        1,
        "the check step streamed"
    );
}

/// The same with every layer split on the CPU reference: a check step's device and host parts are
/// a one-row decode's, whichever side an expert is on.
#[test]
fn a_split_check_chunk_is_decode_bit_for_bit() {
    for arch in [Arch::Qwen3Moe, Arch::Qwen35Moe] {
        let what = format!("{arch:?} split");
        let path = model_file(arch, &format!("check-split-{arch:?}"));
        let dev = Device::open(CPU).unwrap();
        let plan = partial_plan(&path, 0.5);
        let mut run = Run::cached(&path, &dev, 3, &plan);
        std::fs::remove_file(&path).unwrap();
        check_chunks_match_decode(&mut run, &what);
        assert!(run.model.expert_hits().is_some_and(|(h, m)| h > 0 && m > 0));
    }
}

/// Every layer split on the CPU reference runs as the whole load: a prompt in chunks and whole, then
/// decode rows, where a step's experts lie on both sides. Qwen 4's residual is its hyper-connection
/// streams, so its device part must reach the block's post with the host's.
#[test]
fn split_layers_run_as_the_whole_load() {
    for arch in [Arch::Qwen3Moe, Arch::Qwen35Moe, Arch::Qwen4] {
        let path = model_file(arch, &format!("split-whole-{arch:?}"));
        let dev = Device::open(CPU).unwrap();
        let mut whole = Run::new(&path, &dev, 2);
        let mut split = Run::cached(&path, &dev, 2, &partial_plan(&path, 0.5));
        std::fs::remove_file(&path).unwrap();
        let run = |r: &mut Run| {
            let mut got = r.sequence(0, &tokens(20, 1), 7);
            got.extend(r.sequence(1, &tokens(9, 2), 9));
            got.extend(r.step(&[Part::decode(0, 20, 9), Part::decode(1, 9, 4)]));
            got
        };
        let (want, got) = (run(&mut whole), run(&mut split));
        assert!(
            split
                .model
                .expert_hits()
                .is_some_and(|(h, m)| h > 0 && m > 0)
        );
        assert_eq!(got.len(), want.len());
        // `f32::max` drops a NaN, so the difference alone would pass one.
        let mut all = got.iter().chain(&want).flatten();
        assert!(all.all(|x| x.is_finite()), "{arch:?}: not finite");
        // The whole load sums a row's experts in f32 and rounds once; split, each side rounds its own.
        let off = got.iter().flatten().zip(want.iter().flatten());
        let worst = off.map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
        println!("{arch:?}: split against whole, worst logit difference {worst:e}");
        assert!(worst < 5e-3, "{arch:?}: split logits off by {worst}");
    }
}

/// `check_chunks_match_decode` on a real GGUF and device (a Mac's Metal is device 0), with the
/// routed experts of the first LARCH_CHECK_HOST_LAYERS layers (default 0) on CPU_COMPUTE, as a
/// MoE too big for the device runs. Metal's checks are exact only with LARCH_EXACT_CHECKS=1:
///   LARCH_EXACT_CHECKS=1 LARCH_CHECK_GGUF=<model.gguf> cargo test --release -p larch-model --test qwen35 -- --ignored --nocapture a_check_chunk_on
#[test]
#[ignore = "needs a GGUF: LARCH_CHECK_GGUF, LARCH_CHECK_DEVICE (default 0), LARCH_CHECK_HOST_LAYERS (default 0); LARCH_EXACT_CHECKS=1 on Metal"]
fn a_check_chunk_on_a_device() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let device = std::env::var("LARCH_CHECK_DEVICE").map_or(0, |d| d.parse().unwrap());
    let dev = Device::open(device).unwrap();
    let backend = dev.props().unwrap().backend;
    assert!(
        larch_model::exact_checks(backend),
        "{backend:?} checks are not exact: run with LARCH_EXACT_CHECKS=1"
    );
    let host = std::env::var("LARCH_CHECK_HOST_LAYERS").map_or(0, |n| n.parse().unwrap());
    let place = Placement {
        cpu_expert_layers: host,
        ..Default::default()
    };
    let mut run = Run::placed(&path, &dev, 3, place);
    check_chunks_match_decode(&mut run, &path.display().to_string());
}

/// `l`'s log-probabilities, in f64.
fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l
        .iter()
        .fold(f64::NEG_INFINITY, |m, &x| m.max(f64::from(x)));
    let z = m + l
        .iter()
        .map(|&x| (f64::from(x) - m).exp())
        .sum::<f64>()
        .ln();
    l.iter().map(|&x| f64::from(x) - z).collect()
}

/// How far check rows' logits sit from decode's at the same positions of the same text.
#[derive(Default)]
struct Drift {
    rows: usize,
    /// Rows whose top token is not decode's: (conversation, position, decode's top, decode's top-two
    /// gap, the check's top, the check's logit for it over its logit for decode's top).
    flips: Vec<(usize, i32, usize, f32, usize, f32)>,
    /// Decode rows whose top two are under 0.05 and under 0.5 apart: the rows a rounding can flip.
    close: [usize; 2],
    kl_sum: f64,
    kl_max: f64,
    logit_max: f32,
}

impl Drift {
    fn add(&mut self, conv: usize, pos: i32, d: &[f32], c: &[f32]) {
        assert!(
            c.iter().all(|x| x.is_finite()),
            "conversation {conv} position {pos}: not finite"
        );
        let top2 = |l: &[f32]| {
            let (mut a, mut b) = (0, usize::MAX);
            for i in 1..l.len() {
                if l[i] > l[a] {
                    (a, b) = (i, a);
                } else if b == usize::MAX || l[i] > l[b] {
                    b = i;
                }
            }
            (a, l[a] - l[b])
        };
        let ((dt, gap), (ct, _)) = (top2(d), top2(c));
        self.rows += 1;
        self.close[0] += usize::from(gap < 0.05);
        self.close[1] += usize::from(gap < 0.5);
        if dt != ct {
            self.flips.push((conv, pos, dt, gap, ct, c[ct] - c[dt]));
        }
        let (ld, lc) = (log_softmax(d), log_softmax(c));
        let kl: f64 = ld.iter().zip(&lc).map(|(p, q)| p.exp() * (p - q)).sum();
        self.kl_sum += kl;
        self.kl_max = self.kl_max.max(kl);
        let diff = d.iter().zip(c).map(|(x, y)| (x - y).abs());
        self.logit_max = diff.fold(self.logit_max, f32::max);
    }

    fn line(&self) -> String {
        format!(
            "{} rows, {} top-token flips ({:.2} a 1,000), decode top two under 0.05 apart {} / under \
             0.5 {}, KL(decode || check) mean {:.3e} max {:.3e}, largest |logit difference| {:.4}",
            self.rows,
            self.flips.len(),
            1000.0 * self.flips.len() as f64 / self.rows.max(1) as f64,
            self.close[0],
            self.close[1],
            self.kl_sum / self.rows.max(1) as f64,
            self.kl_max,
            self.logit_max
        )
    }
}

/// Slot 0 decodes `prompt`'s greedy answer, one token a step, to the slot's end or a token of
/// `eog`; slot 1 reads the same prompt, then checks that answer in `rows`-row checks, every row
/// kept, as checks whose guesses all hold. Both slots' state is reset first. The answer, then for
/// each answer token but the last (at position prompt + j) decode's logits and the check's.
fn answer_both_ways(
    run: &mut Run,
    prompt: &[i32],
    eog: &[u32],
    rows: usize,
) -> (Vec<i32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let argmax = |l: &[f32]| (0..l.len()).fold(0, |a, i| if l[i] > l[a] { i } else { a }) as i32;
    // Only a model with recurrent state begins and ends a check.
    let hybrid = run.model.state_slots() > 0;
    if hybrid {
        for slot in 0..2 {
            run.model.reset_state(&run.s, slot).unwrap();
        }
    }
    let p = prompt.len();
    let last = run.sequence(0, prompt, ROWS as usize).pop().unwrap();
    run.sequence(1, prompt, ROWS as usize);
    let (mut answer, mut want) = (vec![argmax(&last)], Vec::new());
    while p + answer.len() < CTX as usize && !eog.contains(&(answer[answer.len() - 1] as u32)) {
        let (at, t) = ((p + answer.len() - 1) as i32, answer[answer.len() - 1]);
        let l = run.step(&[Part::decode(0, at, t)]).pop().unwrap();
        answer.push(argmax(&l));
        want.push(l);
    }
    let mut got = Vec::new();
    for (k, c) in answer[..want.len()].chunks(rows).enumerate() {
        if hybrid {
            run.model.begin_check(&run.s, 1, c.len() as u32).unwrap();
        }
        run.check = true;
        got.extend(run.step(&[Part::prefill(1, (p + k * rows) as i32, c)]));
        run.check = false;
        if hybrid {
            run.model.end_check(&run.s, 1, c.len() as u32).unwrap();
        }
    }
    (answer, want, got)
}

/// [`answer_both_ways`] on the CPU reference, where checks are exact: a whole greedy answer
/// checked 8 rows a check, check after check, gives decode's logits bit for bit (the control for
/// [`check_rows_against_decode_on_a_device`]).
#[test]
fn a_checked_answer_is_decode_bit_for_bit() {
    for arch in [Arch::Qwen35Moe, Arch::Qwen3Moe] {
        let path = model_file(arch, &format!("answer-{arch:?}"));
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 2);
        std::fs::remove_file(&path).unwrap();
        run.splits = 2;
        let (answer, want, got) = answer_both_ways(&mut run, &tokens(40, 3), &[], 8);
        assert_eq!(answer.len(), CTX as usize - 40, "{arch:?}");
        same(&want, &got, &format!("{arch:?}"));
    }
}

/// Check rows against decode on the same text, on a real GGUF and device (a Mac's Metal is device
/// 0). For each of the first LARCH_CHECK_CONVS (default 8) conversations of the bench's chat
/// prompts (LARCH_CHECK_PROMPTS) whose first prompt, rendered by the GGUF's template, fits in half
/// a slot: slot 0 decodes the greedy answer, one token a step at LARCH_CHECK_SPLITS (default 16, as
/// a drafter's load pins) attention splits, to the slot's end or an end-of-generation token; slot 1
/// reads the same prompt, then checks that answer in LARCH_CHECK_ROWS-row checks (default 8), every
/// row kept: checks whose guesses all hold. Prints, per conversation and in all, the rows whose top
/// token differs from decode's (with decode's top-two gap: a flip of a near tie is rounding), the
/// mean and largest KL(decode || check) and the largest logit difference. A measurement: it asserts
/// only finite logits, and decode's logits bit for bit under exact checks. Once per switch, as
/// LARCH_CHECK_SPAN is read once a process:
///   LARCH_CHECK_GGUF=<model.gguf> [LARCH_CHECK_SPAN=0 | LARCH_EXACT_CHECKS=1] cargo test --release
///   -p larch-model --test qwen35 -- --ignored --nocapture check_rows_against_decode
#[test]
#[ignore = "needs a GGUF: LARCH_CHECK_GGUF; LARCH_CHECK_DEVICE, LARCH_CHECK_PROMPTS, LARCH_CHECK_CONVS, LARCH_CHECK_SPLITS, LARCH_CHECK_ROWS"]
fn check_rows_against_decode_on_a_device() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let var = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let (convs, splits, rows) = (
        var("LARCH_CHECK_CONVS", 8),
        var("LARCH_CHECK_SPLITS", 16),
        var("LARCH_CHECK_ROWS", 8),
    );
    let prompts = std::env::var("LARCH_CHECK_PROMPTS").map_or_else(
        |_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/prompts/chat.jsonl"),
        PathBuf::from,
    );
    let (_, g) = larch_model::gguf::ModelFile::open(&path).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let chat = ChatTemplate::from_gguf(&g, &tok).unwrap();
    let dev = check_device();
    let exact = larch_model::exact_checks(dev.props().unwrap().backend);
    let mut run = Run::new(&path, &dev, 2);
    run.splits = splits as u32;
    let (mut all, mut done) = (Drift::default(), 0);
    let lines = std::fs::read_to_string(&prompts).unwrap();
    for (conv, line) in lines
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        if done == convs {
            break;
        }
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let messages: Vec<Message> = (v["messages"].as_array().unwrap().iter())
            .take_while(|m| m["role"] != "assistant")
            .map(|m| Message {
                role: m["role"].as_str().unwrap().into(),
                content: m["content"].as_str().unwrap().into(),
            })
            .collect();
        let rendered = chat.render(&messages, true).unwrap();
        let prompt: Vec<i32> = (tok.encode(&rendered, true).into_iter())
            .map(|t| t as i32)
            .collect();
        let p = prompt.len();
        if p > CTX as usize / 2 {
            continue;
        }
        done += 1;
        let (answer, want, got) = answer_both_ways(&mut run, &prompt, tok.eog(), rows);
        let what = format!("conversation {conv}");
        if exact && !want.is_empty() {
            same(&want, &got, &what);
        }
        let mut one = Drift::default();
        for (j, (d, c)) in want.iter().zip(&got).enumerate() {
            one.add(conv, (p + j) as i32, d, c);
            all.add(conv, (p + j) as i32, d, c);
        }
        println!(
            "{what}: prompt {p}, answer {}: {}",
            answer.len(),
            one.line()
        );
    }
    assert!(done > 0, "no conversation of {} fits", prompts.display());
    let span = std::env::var("LARCH_CHECK_SPAN").unwrap_or_default();
    println!(
        "ALL ({done} conversations; exact checks {exact}, LARCH_CHECK_SPAN={span:?}, decode splits {splits}, {rows}-row checks): {}",
        all.line()
    );
    for (conv, pos, dt, gap, ct, over) in &all.flips {
        println!(
            "  flip: conversation {conv} position {pos}: decode {dt} (top-two gap {gap:.4}), check {ct} ({over:.4} over decode's)"
        );
    }
}

/// A decode step captured in pieces, cut at each host-expert layer, replays (piece, host experts by
/// tag on the live rows, ..., last piece) as the eager step of the same device shape, bit for bit:
/// over 4 decode steps with new tokens, the live rows' logits, every KV byte and the live
/// sequences' recurrent state, then 2 eager steps after them. Twice: two sequences in a bucket of
/// 2, and three beside a padding row in a bucket of 4. A device kernel may compute a row by the
/// batch's row count, so each eager step runs the replay's rows, padding included; its host
/// sections then run the padding row too, which a replay skips. That changes no live row: at a
/// decode's few rows CPU_COMPUTE's mmvq_id runs each (row, expert) pair on its own (it groups by
/// expert only from 4 pairs per expert used, which 4 rows reach only by all choosing the same
/// experts). A hybrid runs `forward_state`, any other model `forward`, as the engine does:
/// With LARCH_CHECK_RESIDENT (a fraction, 0 to 1) every layer is split instead, that part of its
/// experts resident: a split layer's device part runs in its piece, so step-dependent routes replay
/// as eager too:
///   LARCH_CHECK_GGUF=<model.gguf> LARCH_CHECK_HOST_LAYERS=<n> cargo test --release
///   -p larch-model --test qwen35 -- --ignored --nocapture a_host_expert_step_replays
#[test]
#[ignore = "needs a GGUF and a device that captures graphs: LARCH_CHECK_GGUF, LARCH_CHECK_DEVICE (default 0), LARCH_CHECK_HOST_LAYERS (default 0) or LARCH_CHECK_RESIDENT (a fraction)"]
fn a_host_expert_step_replays_as_eager() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let dev = check_device();
    let fraction = check_fraction();
    let (mut run, host) = check_run(&path, &dev, fraction);
    for (live, pad) in [(2, false), (3, true)] {
        let (eager, bytes) = replay_phase(&mut run, None, live, pad, None, &[]);
        let (replayed, bytes_replayed) = replay_phase(&mut run, Some(host), live, pad, None, &[]);
        let what = format!("{}, {live} live rows, padded {pad}", path.display());
        same(&eager, &replayed, &what);
        assert!(bytes == bytes_replayed, "{what}: KV or state differs");
    }
    drop(run);
    // This device captured the plan above, so a None here is the model's refusal: a dynamic
    // plan's uploads map in the next pass, which a replay never makes.
    if let Some(fraction) = fraction {
        let plan = ExpertPlan {
            dynamic: true,
            ..partial_plan(&path, fraction)
        };
        let mut run = Run::cached(&path, &dev, 4, &plan);
        let hybrid = run.model.config().arch.hybrid();
        run.step_by(&[Part::decode(0, 0, 1)], |m, s, b, st, kv, l| {
            let captured = Graph::capture_pieces(s, |s| match hybrid {
                true => m.forward_state(s, b, st, kv, l, None),
                false => m.forward(s, b, kv, l),
            })?;
            assert!(captured.is_none(), "a dynamic plan captured");
            Ok(())
        })
        .unwrap();
    }
}

/// A step that taps what a drafter reads, target layers or only the final hidden state, replays
/// as it ran eagerly, the same env and shapes as [`a_host_expert_step_replays_as_eager`]: logits,
/// KV, state and the live rows' tap bytes, in a bucket of 3 live rows and a padding row too (blocks
/// at `k * (live + pad)`):
///   LARCH_CHECK_GGUF=<model.gguf> cargo test --release -p larch-model --test qwen35 --
///   --ignored --nocapture a_tapped_step_replays
#[test]
#[ignore = "needs a GGUF and a device that captures graphs: LARCH_CHECK_GGUF, LARCH_CHECK_DEVICE (default 0), LARCH_CHECK_HOST_LAYERS (default 0) or LARCH_CHECK_RESIDENT (a fraction)"]
fn a_tapped_step_replays_as_eager() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let dev = check_device();
    let (mut run, host) = check_run(&path, &dev, check_fraction());
    let c = run.model.config().clone();
    let layers: Vec<u16> = (0..c.n_layers as u16)
        .step_by(c.n_layers.div_ceil(3) as usize)
        .collect();
    // Qwen 4 taps only its final streams.
    let layers = (c.hc == 1).then_some(layers);
    let shapes = (layers.map(|l| (l, false)).into_iter()).chain([(Vec::new(), true)]);
    for (layers, final_state) in shapes {
        let tap = Tap::new(&dev, &run.s, layers, final_state, c.hc * c.d_model);
        for (live, pad) in [(2, false), (3, true)] {
            let (eager, bytes) = replay_phase(&mut run, None, live, pad, Some(&tap), &[]);
            let (replayed, replayed_bytes) =
                replay_phase(&mut run, Some(host), live, pad, Some(&tap), &[]);
            let what = format!(
                "{}, {live} live rows, padded {pad}, final state {final_state}",
                path.display()
            );
            same(&eager, &replayed, &what);
            assert!(bytes == replayed_bytes, "{what}: KV, state or taps differ");
        }
    }
}

/// A check step (decode rows, then chunks checked at decode's splits) replays as it ran eagerly: its
/// rows' logits, KV and state, over 4 steps with new tokens, then 2 eager decode steps. Per-chunk
/// lengths are data: two chunks swap their lengths each step on the same capture. A hybrid has one
/// check a step. The same env as [`a_host_expert_step_replays_as_eager`]:
///   LARCH_CHECK_GGUF=<model.gguf> LARCH_CHECK_HOST_LAYERS=<n> cargo test --release
///   -p larch-model --test qwen35 -- --ignored --nocapture a_check_step_replays
#[test]
#[ignore = "needs a GGUF and a device that captures graphs: LARCH_CHECK_GGUF, LARCH_CHECK_DEVICE (default 0), LARCH_CHECK_HOST_LAYERS (default 0) or LARCH_CHECK_RESIDENT (a fraction)"]
fn a_check_step_replays_as_eager() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let dev = check_device();
    let (mut run, host) = check_run(&path, &dev, check_fraction());
    run.splits = 16;
    let mut shapes: Vec<(usize, &[usize])> = vec![(0, &[5]), (2, &[5])];
    if !run.model.config().arch.hybrid() {
        shapes.push((1, &[3, 5]));
    }
    for (live, chunks) in shapes {
        let (eager, bytes) = replay_phase(&mut run, None, live, false, None, chunks);
        let (replayed, replayed_bytes) =
            replay_phase(&mut run, Some(host), live, false, None, chunks);
        let what = format!("{}, {live} decode rows, chunks {chunks:?}", path.display());
        same(&eager, &replayed, &what);
        assert!(bytes == replayed_bytes, "{what}: KV or state differs");
    }
}

/// A guessing hybrid replays as it runs eager: the live rows' logits and the state after every
/// step, and the KV pools, through checks beside decode rows and alone, rewinds that leave a slot
/// in a spare and steps that move it home, spares reused by a later check, and a padded bucket whose
/// padding row sits on a moved free slot.
#[test]
#[ignore = "needs a Qwen 3.5 GGUF and a device that captures graphs: LARCH_CHECK_GGUF, LARCH_CHECK_DEVICE (default 0), LARCH_CHECK_HOST_LAYERS (default 0) or LARCH_CHECK_RESIDENT (a fraction)"]
fn a_guessing_hybrid_replays_as_eager() {
    let path = PathBuf::from(std::env::var("LARCH_CHECK_GGUF").unwrap());
    let dev = check_device();
    let (mut run, _) = check_run(&path, &dev, check_fraction());
    assert!(run.model.config().arch.hybrid());
    run.splits = 16;
    let (eager, bytes) = rewound_phase(&mut run, false);
    let (replayed, replayed_bytes) = rewound_phase(&mut run, true);
    let what = path.display().to_string();
    same(&eager, &replayed, &what);
    assert!(bytes == replayed_bytes, "{what}: KV or state differs");
}

/// One step of [`rewound_phase`]: decode slots, a check as (slot, rows, kept), a padding row's slot.
type Rewound = (&'static [i32], Option<(i32, usize, usize)>, Option<i32>);

/// Three prefilled sequences through [`Rewound`] steps, eager or (each shape captured on its first
/// step) replayed, then 2 eager decode steps: the live rows' logits, then the state of the slots
/// still held after each step and the K and V pools. Slot 2 ends unheld, under the padding row.
fn rewound_phase(run: &mut Run, graphs: bool) -> (Vec<Vec<f32>>, Vec<u8>) {
    const STEPS: [Rewound; 9] = [
        (&[0, 1], None, None),
        (&[1], Some((0, 3, 2)), None),
        (&[0, 1], None, None),
        (&[0], Some((1, 3, 1)), None),
        (&[0, 1], None, None),
        (&[], Some((2, 3, 2)), None),
        (&[0, 1], None, Some(2)),
        (&[0, 1], None, Some(2)),
        (&[0, 1], None, None),
    ];
    let zero = vec![0u8; run.k.bytes() as usize];
    run.s.upload(&run.k, 0, &zero).unwrap();
    run.s.upload(&run.v, 0, &zero).unwrap();
    for slot in 0..4 {
        run.model.reset_state(&run.s, slot).unwrap();
    }
    let prompts = [tokens(9, 5), tokens(7, 6), tokens(5, 8)];
    let mut logits = Vec::new();
    for (slot, p) in prompts.iter().enumerate() {
        logits.extend(run.step(&[Part::prefill(slot as i32, 0, p)]));
    }
    let mut at: [i32; 3] = std::array::from_fn(|s| prompts[s].len() as i32);
    let (next, guess) = (tokens(64, 7), tokens(64, 13));
    let token = |slot: i32, at: i32| next[(at + slot) as usize % 64];
    let mut cache: HashMap<Vec<(bool, usize)>, Pieces> = HashMap::new();
    let mut bytes = Vec::new();
    let mut held = 3;
    for (decode, check, pad) in STEPS {
        let mut parts: Vec<Part> = decode
            .iter()
            .map(|&q| Part::decode(q, at[q as usize], token(q, at[q as usize])))
            .collect();
        if let Some((slot, rows, _)) = check {
            let from = at[slot as usize];
            parts.push(Part::prefill(
                slot,
                from,
                &guess[from as usize..from as usize + rows],
            ));
            run.model
                .begin_check(&run.s, slot as u32, rows as u32)
                .unwrap();
        }
        let live: usize = parts.iter().map(|p| p.tokens.len()).sum();
        if let Some(slot) = pad {
            parts.push(Part {
                pad: true,
                ..Part::decode(slot, 0, 0)
            });
            held = 2;
        }
        run.check = check.is_some();
        let got = run
            .step_by(&parts, |m, s, b, st, kv, l| {
                if !graphs {
                    return forward(m, s, b, st, kv, l, true, None);
                }
                let shape: Vec<_> = parts.iter().map(|p| (p.decode, p.tokens.len())).collect();
                if !cache.contains_key(&shape) {
                    let captured =
                        Graph::capture_pieces(s, |s| forward(m, s, b, st, kv, l, true, None))?;
                    let pieces = captured.expect("the device refused the capture");
                    cache.insert(shape.clone(), pieces);
                }
                replay(m, s, &parts, &cache[&shape], live as u32)
            })
            .unwrap();
        run.check = false;
        // The padding row's logits are never sampled, and a replay leaves its experts stale.
        logits.extend(got.into_iter().take(live));
        for &q in decode {
            at[q as usize] += 1;
        }
        if let Some((slot, _, kept)) = check {
            run.model
                .end_check(&run.s, slot as u32, kept as u32)
                .unwrap();
            at[slot as usize] += kept as i32;
        }
        for slot in 0..held {
            bytes.extend(run.model.state_bytes(&run.s, slot).unwrap());
        }
    }
    let mut k = zero.clone();
    run.s.download(&run.k, 0, &mut k).unwrap();
    let mut v = zero;
    run.s.download(&run.v, 0, &mut v).unwrap();
    bytes.extend(k);
    bytes.extend(v);
    for q in [0, 1] {
        logits.extend(run.step(&[Part::decode(q, at[q as usize], token(q, at[q as usize]))]));
    }
    (logits, bytes)
}

/// [`a_host_expert_step_replays_as_eager`]'s device.
fn check_device() -> Device {
    let device = std::env::var("LARCH_CHECK_DEVICE").map_or(0, |d| d.parse().unwrap());
    Device::open(device).unwrap()
}

/// LARCH_CHECK_RESIDENT.
fn check_fraction() -> Option<f64> {
    std::env::var("LARCH_CHECK_RESIDENT")
        .ok()
        .map(|f| f.parse::<f64>().unwrap())
}

/// A 4-slot run of the GGUF, split by `fraction` or with LARCH_CHECK_HOST_LAYERS on the host, and
/// the host layers it cut at.
fn check_run(path: &Path, dev: &Device, fraction: Option<f64>) -> (Run, u32) {
    match fraction {
        Some(fraction) => {
            let plan = partial_plan(path, fraction);
            let layers = plan.resident.len() as u32;
            (Run::cached(path, dev, 4, &plan), layers)
        }
        None => {
            let host = std::env::var("LARCH_CHECK_HOST_LAYERS").map_or(0, |n| n.parse().unwrap());
            let place = Placement {
                cpu_expert_layers: host,
                ..Default::default()
            };
            (Run::placed(path, dev, 4, place), host)
        }
    }
}

/// A graph's pieces, as [`Graph::capture_pieces`] returns them.
type Pieces = (Vec<(Graph, u64)>, Graph);

/// One replay as the engine runs it: a hybrid's slot table for `parts` first (a guessing load's
/// capture reads it), then each piece and its host step for the step's `live` rows.
fn replay(
    m: &mut Transformer,
    s: &Stream,
    parts: &[Part],
    pieces: &Pieces,
    live: u32,
) -> Result<(), KError> {
    if m.config().arch.hybrid() {
        let (dec, pre): (Vec<&Part>, Vec<&Part>) = parts.iter().partition(|p| p.decode);
        let (slots, lens): (Vec<i32>, Vec<i32>) = dec
            .iter()
            .chain(&pre)
            .map(|p| (p.slot, p.tokens.len() as i32))
            .unzip();
        m.route_table(s, &slots, &lens)?;
    }
    for (g, tag) in &pieces.0 {
        g.launch(s)?;
        m.run_host(s, *tag, live)?;
    }
    pieces.1.launch(s)
}

/// A plan that splits every layer of the GGUF at `path`, its first `fraction` of experts resident
/// (at least one, never all).
fn partial_plan(path: &Path, fraction: f64) -> ExpertPlan {
    let file = std::fs::File::open(path).unwrap();
    let len = file.metadata().unwrap().len();
    let g = Gguf::read(std::io::BufReader::new(file), len).unwrap();
    let c = ModelConfig::from_gguf(&g).unwrap();
    let m = MoeCfg::from_gguf(&g, c.arch).unwrap().expect("a MoE GGUF");
    let n = ((fraction * f64::from(m.experts)) as u32).clamp(1, m.experts - 1);
    ExpertPlan {
        resident: vec![(0..n).collect(); c.n_layers as usize],
        dynamic: false,
        store: false,
    }
}

/// `live` sequences (slots from 0) from a zeroed KV pool and state: prefills, 4 decode steps (with
/// `pad`, beside a padding row on slot 3; with `graphs`, the host layers, in graph pieces captured
/// on the first; with `tap`, every row tapped), then 2 eager decode steps of the live rows. The live
/// rows' logits, and the K and V pools, the live slots' state after the 4 steps and the live rows'
/// taps of each of the 4. With `chunks`, a check step: after the decode rows, one sequence per chunk
/// (slots from `live`), whose lengths rotate step by step; the eager steps then decode them too.
fn replay_phase(
    run: &mut Run,
    graphs: Option<u32>,
    live: usize,
    pad: bool,
    tap: Option<&Tap>,
    chunks: &[usize],
) -> (Vec<Vec<f32>>, Vec<u8>) {
    let hybrid = run.model.config().arch.hybrid();
    let zero = vec![0u8; run.k.bytes() as usize];
    run.s.upload(&run.k, 0, &zero).unwrap();
    run.s.upload(&run.v, 0, &zero).unwrap();
    if hybrid {
        for slot in 0..4 {
            run.model.reset_state(&run.s, slot).unwrap();
        }
    }
    let prompts = &[tokens(9, 5), tokens(7, 6), tokens(5, 8)][..live + chunks.len()];
    let mut logits = Vec::new();
    for (slot, p) in prompts.iter().enumerate() {
        let part = Part::prefill(slot as i32, 0, p);
        logits.extend(run.step_with(&[part], hybrid).unwrap());
    }
    let next = tokens(6, 7);
    let guess = tokens(64, 13);
    // The chunk length of chunk `c` at step `i`, and where it starts.
    let len = |c: usize, i: usize| chunks[(c + i) % chunks.len()];
    let start =
        |c: usize, i: usize| prompts[live + c].len() + (0..i).map(|j| len(c, j)).sum::<usize>();
    let step = |i: usize, pad: bool| {
        let mut parts: Vec<Part> = (0..live)
            .map(|q| Part::decode(q as i32, (prompts[q].len() + i) as i32, next[(i + q) % 6]))
            .collect();
        for c in 0..chunks.len() {
            let (slot, at) = ((live + c) as i32, start(c, i));
            parts.push(if i < 4 {
                Part::prefill(slot, at as i32, &guess[at..at + len(c, i)])
            } else {
                Part::decode(slot, at as i32, guess[at])
            });
        }
        if pad {
            parts.push(Part {
                pad: true,
                ..Part::decode(3, 0, 0)
            });
        }
        parts
    };
    let mut pieces = None;
    let live_rows = live + chunks.iter().sum::<usize>();
    let rows = live_rows + usize::from(pad);
    let taps = tap.map(|t| t.taps(rows));
    let taps = taps.as_ref();
    let mut tapped = Vec::new();
    run.check = !chunks.is_empty();
    for i in 0..4 {
        let got = match graphs {
            None => run.step_by(&step(i, pad), |m, s, b, st, kv, l| {
                forward(m, s, b, st, kv, l, hybrid, taps)
            }),
            Some(host) => {
                let parts = step(i, pad);
                run.step_by(&parts, |m, s, b, st, kv, l| {
                    if pieces.is_none() {
                        let captured = Graph::capture_pieces(s, |s| {
                            forward(m, s, b, st, kv, l, hybrid, taps)
                        })?;
                        pieces = Some(captured.expect("the device refused the capture"));
                    }
                    let got = pieces.as_ref().unwrap();
                    let layers = m.config().n_layers;
                    assert_eq!(got.0.len() as u32, host.min(layers), "a cut per host layer");
                    replay(m, s, &parts, got, live_rows as u32)
                })
            }
        };
        // The padding row's logits are never sampled, and a replay leaves its experts stale.
        logits.extend(got.unwrap().into_iter().take(live_rows));
        if let Some(t) = tap {
            t.live_bytes(&run.s, rows, live_rows, &mut tapped);
        }
    }
    run.check = false;
    let mut bytes = zero.clone();
    run.s.download(&run.k, 0, &mut bytes).unwrap();
    let mut v = zero;
    run.s.download(&run.v, 0, &mut v).unwrap();
    bytes.extend(v);
    if hybrid {
        for slot in 0..(live + chunks.len()) as u32 {
            bytes.extend(run.model.state_bytes(&run.s, slot).unwrap());
        }
    }
    bytes.extend(tapped);
    for i in 4..6 {
        logits.extend(run.step_with(&step(i, false), hybrid).unwrap());
    }
    (logits, bytes)
}

/// One forward as the engine runs it: a hybrid through `forward_state`, others through `forward_taps`.
#[allow(clippy::too_many_arguments)]
fn forward(
    m: &mut Transformer,
    s: &Stream,
    b: &StepBatch,
    st: &StateBatch,
    kv: &KvPool,
    l: &Tensor,
    hybrid: bool,
    taps: Option<&Taps>,
) -> Result<(), KError> {
    match hybrid {
        true => m.forward_state(s, b, st, kv, l, taps),
        false => m.forward_taps(s, b, kv, l, taps),
    }
}

/// A drafter's taps of every row of a step, in buffers the test owns: [`Taps::out`]'s layout.
struct Tap {
    layers: Vec<u16>,
    final_state: bool,
    iota: Buffer,
    out: Buffer,
    d: usize,
}

impl Tap {
    fn new(dev: &Device, s: &Stream, layers: Vec<u16>, final_state: bool, d_model: u32) -> Tap {
        let d = d_model as usize;
        let iota = Buffer::alloc(dev, 4 * u64::from(ROWS)).unwrap();
        s.upload(&iota, 0, &(0..ROWS as i32).collect::<Vec<_>>())
            .unwrap();
        let blocks = layers.len() + usize::from(final_state);
        let out = Buffer::alloc(dev, (4 * blocks * ROWS as usize * d) as u64).unwrap();
        Tap {
            layers,
            final_state,
            iota,
            out,
            d,
        }
    }

    /// `out`'s blocks.
    fn blocks(&self) -> usize {
        self.layers.len() + usize::from(self.final_state)
    }

    /// The taps of a step of `rows` rows.
    fn taps(&self, rows: usize) -> Taps<'_> {
        let (n, k, d) = (rows as i64, self.blocks() as i64, self.d as i64);
        Taps {
            layers: &self.layers,
            final_state: self.final_state,
            rows: Tensor::new(&self.iota, 0, DType::I32, &[n]).unwrap(),
            out: Tensor::new(&self.out, 0, DType::F32, &[k * n, d]).unwrap(),
        }
    }

    /// Appends to `to` the first `live` rows of every block of a step of `rows` rows.
    fn live_bytes(&self, s: &Stream, rows: usize, live: usize, to: &mut Vec<u8>) {
        let row = 4 * self.d;
        let mut all = vec![0u8; self.blocks() * rows * row];
        s.download(&self.out, 0, &mut all).unwrap();
        for block in all.chunks(rows * row) {
            to.extend_from_slice(&block[..live * row]);
        }
    }
}

/// What a check refuses: more than [`Transformer::FOLD_ROWS`] rows where checks fold, else more
/// than [`Transformer::CHECK_ROWS`], a second begin, an end without its step or with `kept` out of
/// range; a model without recurrent state has no checks.
#[test]
fn a_check_refuses_what_it_cannot_rewind() {
    let path = model_file(Arch::Qwen35, "q35-check3");
    let dev = Device::open(CPU).unwrap();
    let mut unfolded = Run::new(&path, &dev, 1).unfolded();
    let mut run = Run::new(&path, &dev, 1);
    std::fs::remove_file(&path).unwrap();
    let (m, s) = (&mut unfolded.model, &unfolded.s);
    let most = Transformer::CHECK_ROWS;
    assert_eq!(m.begin_check(s, 0, most + 1), Err(KError::Unsupported));
    m.begin_check(s, 0, most).unwrap();
    let (m, s) = (&mut run.model, &run.s);
    assert!(m.tree_checks());
    let most = Transformer::FOLD_ROWS;
    assert_eq!(m.begin_check(s, 0, most + 1), Err(KError::Unsupported));
    m.begin_check(s, 0, most).unwrap();
    m.end_check(s, 0, 1).unwrap_err();
    assert_eq!(m.begin_check(s, 1, 2), Err(KError::InvalidArg));
    assert_eq!(m.begin_check(s, 0, 0), Err(KError::InvalidArg));
    assert_eq!(m.end_check(s, 0, 1), Err(KError::InvalidArg));
    m.begin_check(s, 0, 3).unwrap();
    assert_eq!(m.begin_check(s, 0, 3), Err(KError::InvalidArg));
    assert_eq!(m.end_check(s, 0, 4), Err(KError::InvalidArg));
    assert_eq!(m.end_check(s, 0, 2), Err(KError::InvalidArg), "no step ran");
    // A step that is not the begun check's shape is refused before it runs.
    m.begin_check(s, 0, 3).unwrap();
    assert_eq!(
        run.step_with(&[Part::prefill(0, 0, &[1, 2])], true).err(),
        Some(KError::InvalidArg)
    );
    run.model.end_check(&run.s, 0, 1).unwrap_err();

    let path = model_file(Arch::Qwen3, "q3-check");
    let mut dense = Transformer::load(&path, &dev, &run.s, ROWS).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(dense.begin_check(&run.s, 0, 2), Err(KError::Unsupported));
}

/// What a hybrid load allocates beside the weights, for the plan before it: the scratch of its
/// one Gated DeltaNet layer and full-attention Q gate for `ROWS` rows, 3 slots of state, the f16
/// copies of its float alpha and its shared-expert gates, and the dequant copy of the gated Q.
/// A second recurrent layer adds 3 slots; a header whose state passes u64 is refused. The check
/// spares count apart.
#[test]
fn hybrid_bytes_counts_what_the_load_takes() {
    use tiny::{D, GDN_HEAD_DIM as GD, GDN_K_HEADS, GDN_KERNEL, GDN_V_HEADS, HEAD_DIM, HEADS};
    // The config comes from the tiny header before `keys`: with both of its 2 layers recurrent it
    // keeps no KV layer, which ModelConfig refuses; hybrid_bytes reads the layout from the header.
    let header = |arch, keys: &[(&str, u32)]| {
        let b = tiny::gguf(arch, 7);
        let mut g = Gguf::read(std::io::Cursor::new(&b), b.len() as u64).unwrap();
        let c = larch_model::ModelConfig::from_gguf(&g).unwrap();
        for &(k, v) in keys {
            g.kv.insert(format!("qwen35moe.{k}"), Value::U32(v));
        }
        (g, c)
    };
    let bytes = |arch, keys: &[(&str, u32)], slots| {
        let (g, c) = header(arch, keys);
        Transformer::hybrid_bytes(&g, &c, ROWS, slots)
    };
    let (rows, ch, vd, qd) = (
        u64::from(ROWS),
        (2 * GDN_K_HEADS + GDN_V_HEADS) * GD,
        GDN_V_HEADS * GD,
        HEADS * HEAD_DIM,
    );
    // f16 qkv, conv, z, o, gated, q pairs, gates and the shared gate; f32 alpha and beta; the
    // 0/1 selectors.
    let scratch = 2 * rows * (2 * ch + 3 * vd + 2 * qd + qd + 1)
        + 4 * rows * 2 * GDN_V_HEADS
        + 2 * (2 * HEAD_DIM) * (2 * HEAD_DIM);
    let slot = 2 * (GDN_KERNEL - 1) * ch + 4 * GDN_V_HEADS * GD * GD;
    // Layer 0's f32 alpha (its beta is quantized) and both layers' shared-expert gates.
    let side = 2 * GDN_V_HEADS * D + 2 * 2 * D;
    let dq = 2 * D * ((2 * qd).max(ch) - qd.max(D));
    // The 3 slots; the route of a step's slots, snapshots, parents and kept rows, and a late fold's
    // pending counts and rows.
    let slots = 3;
    let route = 6 * 4 * rows;
    let one = bytes(Arch::Qwen35Moe, &[], 3).unwrap();
    assert_eq!(one, scratch + slots * slot + side + dq + route);
    let two = bytes(Arch::Qwen35Moe, &[("full_attention_interval", 3)], 3).unwrap();
    assert_eq!(two - one, slots * slot);
    assert_eq!(bytes(Arch::Qwen3Moe, &[], 3).unwrap(), 0);
    let spares = |arch, n| {
        let (g, c) = header(arch, &[]);
        Transformer::check_bytes(&g, &c, n, false).unwrap()
    };
    let folded = |arch, n| {
        let (g, c) = header(arch, &[]);
        Transformer::check_bytes(&g, &c, n, true).unwrap()
    };
    // The spares, at most CHECK_SLOTS, and the record of a step's layer inputs: 96 rows of the
    // one recurrent layer's f16 conv input and f32 alpha and beta (to 256 bytes), then the
    // replay's four i32 tables of 96.
    let record_of = |rows: u64| {
        (2 * rows * ch + 2 * 4 * rows * GDN_V_HEADS).next_multiple_of(256) + 4 * 4 * rows
    };
    let record = record_of(96);
    assert_eq!(spares(Arch::Qwen35Moe, 4), 4 * slot + record);
    let most = u64::from(Transformer::CHECK_SLOTS);
    assert_eq!(spares(Arch::Qwen35Moe, 9), most * slot + record);
    assert_eq!(spares(Arch::Qwen35Moe, 0), 0);
    assert_eq!(spares(Arch::Qwen3Moe, 4), 0);
    // A folding load's checks take no spare: the record alone, in two halves of 96 rows where its
    // folds run late (unless LARCH_LATE_FOLD=0).
    let late = !std::env::var("LARCH_LATE_FOLD").is_ok_and(|v| v == "0");
    let halves = if late { 2 } else { 1 };
    assert_eq!(folded(Arch::Qwen35Moe, 4), record_of(halves * 96));
    assert_eq!(folded(Arch::Qwen35Moe, 0), 0);
    assert_eq!(folded(Arch::Qwen3Moe, 4), 0);
    let huge = [
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 1),
        ("ssm.state_size", 1 << 31),
        ("ssm.inner_size", 1 << 31),
    ];
    assert!(matches!(
        bytes(Arch::Qwen35Moe, &huge, 3),
        Err(LoadError::BadGguf(..))
    ));
    // Qwen 4: a slot counts what a loaded slot holds, the n-gram conv history with the layers'.
    let path = model_file(Arch::Qwen4, "q4-bytes");
    let run = Run::new(&path, &Device::open(CPU).unwrap(), 1);
    std::fs::remove_file(&path).unwrap();
    let slot = bytes(Arch::Qwen4, &[], 1).unwrap() - bytes(Arch::Qwen4, &[], 0).unwrap();
    assert_eq!(slot, run.model.state_size() as u64);
    // Its spares hold whole slots, and its record a step's conv inputs past the layers'.
    assert_eq!(spares(Arch::Qwen4, 4) - spares(Arch::Qwen4, 3), slot);
    let conv_inputs = 2 * 64 * tiny::HC * D;
    let record = spares(Arch::Qwen4, 1) - slot;
    assert!(record >= conv_inputs + 4 * 4 * 64);
    // Folding, as the hybrid's: no spare, the record alone, in halves where folds run late (each
    // half the record above: 96 rows of whole 256-byte tiles).
    assert_eq!(folded(Arch::Qwen4, 4), halves * record);
    assert_eq!(folded(Arch::Qwen4, 1), folded(Arch::Qwen4, 8));
    assert_eq!(folded(Arch::Qwen4, 0), 0);
}

/// Some row of `a` and `b` differs.
fn differ(a: &[Vec<f32>], b: &[Vec<f32>], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    assert!(
        a.iter().zip(b).any(|(x, y)| x != y),
        "{what}: no row differs"
    );
}

/// Qwen 3.5's attention layers take four positions a row (M-RoPE, interleaved sections): a text
/// row's (p, p, p, 0) is the one position p bit for bit, in prefill and decode, in either arch; the
/// t, h and w planes each turn some pairs (the e plane, with no section, none); and a sequence whose
/// rows sit at positions apart from their KV index (as the text after an image does) is the same
/// sequence at those positions.
#[test]
fn mrope_positions_rope_as_llama_cpp_lays_them_out() {
    for (arch, name) in [
        (Arch::Qwen35, "q35-mrope"),
        (Arch::Qwen35Moe, "q35moe-mrope"),
        (Arch::Qwen4, "q4-mrope"),
    ] {
        let path = model_file(arch, name);
        let dev = Device::open(CPU).unwrap();
        let mut run = Run::new(&path, &dev, 6);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(run.model.config().rope.sections, Some([6, 5, 5, 0]));
        let t = tokens(20, 4);
        let text = (run.sequence(0, &t, 20), run.sequence(1, &t, 0));
        let four: fn(i32) -> [i32; 4] = |p| [p, p, p, 0];
        same(
            &text.0,
            &run.planes_at(2, &t, four, 20),
            &format!("{name} prefill"),
        );
        same(
            &text.1,
            &run.planes_at(3, &t, four, 0),
            &format!("{name} decode"),
        );
        same(
            &text.0,
            &run.planes_at(4, &t, |p| [p, p, p, 77], 20),
            &format!("{name} e"),
        );
        for (plane, f) in [
            ("t", (|p| [p + 3, p, p, 0]) as fn(i32) -> [i32; 4]),
            ("h", |p| [p, p + 3, p, 0]),
            ("w", |p| [p, p, p + 3, 0]),
        ] {
            differ(
                &text.0,
                &run.planes_at(5, &t, f, 20),
                &format!("{name} {plane}"),
            );
        }
        // Positions 7.. on KV slots 0..: rope turns as the positions say, attention reads the KV
        // index; the same rows at one position each and at (p, p, p, 0) agree.
        run.shift = 7;
        run.model.reset_state(&run.s, 2).unwrap();
        let one = run.sequence(2, &t, 20);
        let four_shifted = run.planes_at(3, &t, four, 20);
        run.shift = 0;
        same(&one, &four_shifted, &format!("{name} shifted"));
        differ(&text.0, &one, &format!("{name} shifted from text"));
    }
}

/// Four positions a row are refused before any work by a model without rope sections, and in any
/// other shape by one with them; the refused step leaves the recurrent state as it was.
#[test]
fn four_positions_need_rope_sections() {
    let dev = Device::open(CPU).unwrap();
    let path = model_file(Arch::Qwen3, "q3-mrope");
    let mut run = Run::new(&path, &dev, 2);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(run.model.config().rope.sections, None);
    run.planes = Some(|p| [p, p, p, 0]);
    let t = tokens(8, 5);
    assert_eq!(
        run.step_with(&[Part::prefill(0, 0, &t)], false).err(),
        Some(KError::InvalidArg)
    );
    let path = model_file(Arch::Qwen35, "q35-mrope-shape");
    let mut run = Run::new(&path, &dev, 2);
    std::fs::remove_file(&path).unwrap();
    let alone = run.sequence(0, &t, 8);
    run.planes = Some(|p| [p, p, p, 0]);
    let refused = run.step_by(&[Part::prefill(1, 0, &t)], |m, s, b, st, kv, l| {
        let bad = StepBatch {
            positions: b.positions.reshape(&[b.token_ids.shape()[0] * 2, 2])?,
            ..*b
        };
        m.forward_state(s, &bad, st, kv, l, None)
    });
    assert_eq!(refused.err(), Some(KError::InvalidArg));
    run.planes = None;
    same(&alone, &run.sequence(1, &t, 8), "after a refused step");
}

/// `rope.dimension_sections`: read for Qwen 3.5, at most four counts with some t, h or w pairs, no
/// more pairs than the rope turns.
#[test]
fn rope_sections_are_checked() {
    let cfg = |v: Value| {
        let b = tiny::gguf(Arch::Qwen35, 7);
        let mut g = Gguf::read(std::io::Cursor::new(&b), b.len() as u64).unwrap();
        g.kv.insert("qwen35.rope.dimension_sections".into(), v);
        ModelConfig::from_gguf(&g)
    };
    let arr = |v: &[i32]| Value::Arr(v.iter().map(|&x| Value::I32(x)).collect());
    assert_eq!(cfg(arr(&[8, 8])).unwrap().rope.sections, Some([8, 8, 0, 0]));
    assert_eq!(
        cfg(arr(&[6, 5, 5, 0])).unwrap().rope.sections,
        Some([6, 5, 5, 0])
    );
    let key = Some(LoadError::BadGguf(larch_model::gguf::code::KEY, 0));
    for bad in [
        arr(&[0, 0, 0, 4]),
        arr(&[6, 5, 6, 0]),
        arr(&[4, 4, 4, 4, 0]),
        arr(&[-1, 5, 5, 0]),
        Value::U32(16),
    ] {
        assert_eq!(cfg(bad.clone()).err(), key, "{bad:?}");
    }
}

/// Qwen 4's sparse attention turns its index keys by the trunk's rope at four positions each, so a
/// file without the rope's sections, or whose rope is wider than an index key (the dimension count
/// left out: a whole head's), is refused at load, not at its first step.
#[test]
fn qwen4_rope_must_fit_its_index() {
    let cfg = |without: &str| {
        let mut g = Gguf::parse(&tiny::gguf(Arch::Qwen4, 7)).unwrap();
        g.kv.remove(&format!("qwen4exp.rope.{without}"));
        ModelConfig::from_gguf(&g).err()
    };
    let key = Some(LoadError::BadGguf(larch_model::gguf::code::KEY, 0));
    assert_eq!(cfg("nothing"), None);
    assert_eq!(cfg("dimension_sections"), key);
    assert_eq!(cfg("dimension_count"), key);
}

/// Qwen 4's mix norms are read as f32, so a file that stores one in another type is refused.
#[test]
fn qwen4_mix_norms_are_f32() {
    let file = tiny::gguf_mtp(Arch::Qwen4, 7);
    let g = Gguf::parse(&file).unwrap();
    let kv: Vec<_> = g.kv.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let (dev, path) = (
        Device::open(CPU).unwrap(),
        std::env::temp_dir().join(format!("larch-q4-norms-{}.gguf", std::process::id())),
    );
    let s = Stream::new(&dev).unwrap();
    for (name, ty) in [
        ("", 0),
        ("blk.0.hc_attn_norm.weight", 1),
        ("blk.1.hc_ffn_norm.weight", 30),
        ("output_hc_norm.weight", 30),
        ("blk.2.nextn.hc_head_norm.weight", 1),
    ] {
        let tensors: Vec<_> = (g.tensors.iter())
            .map(|t| {
                let at = (g.data_offset + t.offset) as usize;
                let (ty, bytes) = match t.name == name {
                    true => (ty, t.bytes / 2),
                    false => (t.ggml_type, t.bytes),
                };
                let data = file[at..at + bytes as usize].to_vec();
                (t.name.clone(), t.dims.clone(), ty, data)
            })
            .collect();
        std::fs::write(&path, larch_model::gguf::write(&kv, &tensors)).unwrap();
        let err = Transformer::load_mtp(&path, &dev, &s, ROWS, Placement::default()).err();
        let refused = (!name.is_empty()).then_some(LoadError::UnsupportedQuant(ty));
        assert_eq!(err, refused, "{name}");
    }
    std::fs::remove_file(&path).unwrap();
}

/// GPT-2's byte-to-unicode map: printable bytes stand for themselves, the rest for 256 + n.
fn byte_token(b: u8) -> String {
    let keep = |b: u8| (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    let c = if keep(b) {
        u32::from(b)
    } else {
        256 + (0..b).filter(|&x| !keep(x)).count() as u32
    };
    char::from_u32(c).unwrap().to_string()
}

/// The generated qwen35 and qwen35moe models, with a 256-token byte vocabulary (one unused merge) so that
/// llama.cpp loads them, into LARCH_QWEN35_TINY_OUT; then dump each with llama-logits on CPU and
/// run tests/oracle.rs' `model_prefill_matches_llama_cpp` on it.
///   LARCH_QWEN35_TINY_OUT=<dir> cargo test -p larch-model --test qwen35 -- --ignored write_tiny
#[test]
#[ignore = "writes GGUFs for a llama.cpp dump: LARCH_QWEN35_TINY_OUT"]
fn write_tiny_ggufs() {
    let dir = PathBuf::from(std::env::var("LARCH_QWEN35_TINY_OUT").unwrap());
    // qwen3 and qwen3moe: the attention models' agreement on the same vocabulary, for scale.
    let archs = [
        (Arch::Qwen35, "qwen35"),
        (Arch::Qwen35Moe, "qwen35moe"),
        (Arch::Qwen3, "qwen3"),
        (Arch::Qwen3Moe, "qwen3moe"),
        (Arch::Qwen4, "qwen4exp"),
    ];
    // Qwen 4 again with a top_k of 2 blocks: its sparse attention picks blocks past 11 positions.
    let files = (archs
        .iter()
        .map(|&(arch, name)| (tiny::gguf(arch, 7), name)))
    .chain([
        (tiny::qwen4(7, 8), "qwen4exp-sparse"),
        (tiny::gguf_mtp(Arch::Qwen4, 7), "qwen4exp-mtp"),
        (tiny::qwen4_with(7, 8, true), "qwen4exp-mtp-sparse"),
    ]);
    for (bytes, name) in files {
        let g = Gguf::parse(&bytes).unwrap();
        let mut kv: Vec<(String, Value)> = g.kv.clone().into_iter().collect();
        let tokens = (0..=255u8).map(|b| Value::Str(byte_token(b))).collect();
        kv.extend([
            ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::Str("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Arr(tokens)),
            (
                "tokenizer.ggml.token_type".into(),
                Value::Arr(vec![Value::I32(1); 256]),
            ),
            // One merge of two control bytes no prompt holds: llama.cpp refuses an empty list.
            (
                "tokenizer.ggml.merges".into(),
                Value::Arr(vec![Value::Str(format!(
                    "{} {}",
                    byte_token(1),
                    byte_token(2)
                ))]),
            ),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(10)),
            ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
        ]);
        let tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = g
            .tensors
            .iter()
            .map(|t| {
                let at = (g.data_offset + t.offset) as usize;
                let data = bytes[at..at + t.bytes as usize].to_vec();
                (t.name.clone(), t.dims.clone(), t.ggml_type, data)
            })
            .collect();
        std::fs::write(dir.join(format!("tiny-{name}.gguf")), write(&kv, &tensors)).unwrap();
    }
}
