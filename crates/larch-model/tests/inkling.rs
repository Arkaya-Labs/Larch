//! Inkling 2 Mini (`inkling2_loop`) on the CPU reference: the generated model ([`tiny::inkling_gguf`])
//! against llama.cpp b12723's dump of the same bytes (`tests/data/inkling`), and the same logits however a
//! sequence's rows are split into steps (one prefill, chunks, one-row decode, beside other sequences).

use std::fs::File;
use std::io::BufReader;
use std::io::Write;
use std::path::{Path, PathBuf};

use larch_kernels::{Backend, Buffer, CPU, DType, Device, KError, KvPool, Stream, Tensor, ops};
use larch_model::gguf::{Gguf, Value, code, write};
use larch_model::oracle::{self, Dump, Top, compare};
use larch_model::{EmbedRun, Inkling, InklingCfg, Model, StateBatch, StepBatch, Tokenizer, tiny};
use larch_records::LoadError;

/// Rows a step may hold; positions a sequence may reach (blocks of [`BLOCK`]); sequences.
const ROWS: u32 = 64;
const BLOCK: i64 = 16;
const CTX: i64 = 512;
const SEQS: u32 = 5;
/// Prompts in flight in the GGUF gate's `parallel` mode (D16's eight).
const PARALLEL: usize = 8;
/// The generated models' seed and the sha256 of their bytes, which the committed dumps were made from.
const SEED: u64 = 7;
const TINY_SHA256: &str = "68f4332972f4a574326b547b32d9d615c83d81b81d2309b249e25ebf068ec300";
const NVFP4_SHA256: &str = "06b2fd458a56d42f4838b3e0471244a68c923c4758c1f1a27cc4a771f4f2d7e3";

/// A generated model: its seed to its GGUF.
type Generator = fn(u64) -> Vec<u8>;

/// The generated models as llama.cpp's dumps name them: the base model, and its NVFP4 experts' variant.
const MODELS: [(&str, Generator, &str); 2] = [
    ("tiny", tiny::inkling_gguf, TINY_SHA256),
    ("tiny-nvfp4", tiny::inkling_gguf_nvfp4, NVFP4_SHA256),
];

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/inkling")
        .join(name)
}

/// The generated model at a path of its own (tests run in parallel).
fn tiny_file(tag: &str) -> PathBuf {
    model_file(tag, tiny::inkling_gguf)
}

fn temp(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("larch-inkling-{tag}-{}.gguf", std::process::id()))
}

fn model_file(tag: &str, gguf: Generator) -> PathBuf {
    let p = temp(tag);
    std::fs::write(&p, gguf(SEED)).unwrap();
    p
}

/// A tensor as [`write`] takes it: name, GGML dims, GGML type, bytes.
type RawTensor = (String, Vec<u64>, u32, Vec<u8>);

/// The GGUF `bytes` with `change` made to its keys and tensors.
fn edit(
    bytes: &[u8],
    change: impl FnOnce(&mut Vec<(String, Value)>, &mut Vec<RawTensor>),
) -> Vec<u8> {
    let g = Gguf::parse(bytes).unwrap();
    let mut kv = g.kv.clone().into_iter().collect();
    let mut tensors = (g.tensors.iter())
        .map(|t| {
            let at = (g.data_offset + t.offset) as usize;
            let data = bytes[at..at + t.bytes as usize].to_vec();
            (t.name.clone(), t.dims.clone(), t.ggml_type, data)
        })
        .collect();
    change(&mut kv, &mut tensors);
    write(&kv, &tensors)
}

/// `bytes` loaded onto the CPU reference, from a file of its own.
fn load(tag: &str, bytes: &[u8]) -> Result<Inkling, LoadError> {
    let p = temp(tag);
    std::fs::write(&p, bytes).unwrap();
    let dev = Device::open(CPU).unwrap();
    let r = Inkling::load(&p, &dev, &Stream::new(&dev).unwrap(), ROWS);
    std::fs::remove_file(&p).unwrap();
    r
}

/// One sequence's part of a step: its slot (state and KV blocks), the position of its first row, its
/// tokens; a decode part is one token.
struct Part {
    slot: i32,
    start: i32,
    tokens: Vec<i32>,
    decode: bool,
}

fn prefill(slot: i32, start: i32, tokens: &[i32]) -> Part {
    Part {
        slot,
        start,
        tokens: tokens.to_vec(),
        decode: false,
    }
}

fn decode(slot: i32, start: i32, token: i32) -> Part {
    Part {
        slot,
        start,
        tokens: vec![token],
        decode: true,
    }
}

/// The model on the CPU reference with a KV pool of [`CTX`] positions for each of [`SEQS`] sequences.
struct Run {
    s: Stream,
    model: Inkling,
    k: Buffer,
    v: Buffer,
    input: Buffer,
    out: Buffer,
    blocks: i64,
    /// Positions a sequence may reach.
    ctx: i64,
}

impl Run {
    fn new(path: &Path) -> Run {
        Run::on(path, CPU, CTX, SEQS)
    }

    /// The model `bytes` hold, from a file of its own.
    fn of(tag: &str, bytes: &[u8]) -> Run {
        let p = temp(tag);
        std::fs::write(&p, bytes).unwrap();
        let run = Run::new(&p);
        std::fs::remove_file(&p).unwrap();
        run
    }

    /// The model on device `ordinal` with `seqs` sequences of up to `ctx` positions.
    fn on(path: &Path, ordinal: i32, ctx: i64, seqs: u32) -> Run {
        let dev = Device::open(ordinal).unwrap();
        let s = Stream::new(&dev).unwrap();
        let mut model = Inkling::load(path, &dev, &s, ROWS).unwrap();
        model.alloc_state(&s, seqs).unwrap();
        let c = model.config().clone();
        let ctx = (ctx + BLOCK - 1) / BLOCK * BLOCK;
        let blocks = ctx / BLOCK * i64::from(seqs);
        let kv = (c.kv_layers * c.n_kv_heads * c.head_dim) as u64 * (blocks * BLOCK * 2) as u64;
        Run {
            k: Buffer::alloc(&dev, kv).unwrap(),
            v: Buffer::alloc(&dev, kv).unwrap(),
            input: Buffer::alloc(&dev, 64 << 10).unwrap(),
            out: Buffer::alloc(&dev, u64::from(ROWS * c.vocab) * 4).unwrap(),
            model,
            blocks,
            ctx,
            s,
        }
    }

    /// One step over `parts` (decode parts first), the logits of every row.
    fn step(&mut self, parts: &[Part]) -> Vec<Vec<f32>> {
        self.step_embeds(parts, &[])
    }

    /// [`Run::step`] with the rows `embeds` names fed an image's rows ([`Model::forward_embeds`]).
    fn step_embeds(&mut self, parts: &[Part], embeds: &[EmbedRun]) -> Vec<Vec<f32>> {
        self.forward(parts, embeds, false)
            .unwrap_or_else(|e| panic!("forward: {e:?}: {}", larch_kernels::last_error()))
    }

    /// The step itself, a check step where `check`.
    fn forward(
        &mut self,
        parts: &[Part],
        embeds: &[EmbedRun],
        check: bool,
    ) -> Result<Vec<Vec<f32>>, KError> {
        let per = self.ctx / BLOCK;
        let table = |slot: i32| (0..per as i32).map(move |b| slot * per as i32 + b);
        let slot_of = |slot: i32, p: i32| {
            (i64::from(slot) * per + i64::from(p) / BLOCK) * BLOCK + i64::from(p) % BLOCK
        };
        let (dec, pre): (Vec<&Part>, Vec<&Part>) = parts.iter().partition(|p| p.decode);
        assert!(
            parts.iter().take(dec.len()).all(|p| p.decode),
            "decode parts first"
        );
        let all: Vec<&Part> = dec.iter().chain(&pre).copied().collect();
        let tokens: Vec<i32> = all.iter().flat_map(|p| p.tokens.clone()).collect();
        let pos: Vec<i32> = all
            .iter()
            .flat_map(|p| (p.start..p.start + p.tokens.len() as i32).collect::<Vec<_>>())
            .collect();
        let kv_slots: Vec<i32> = all
            .iter()
            .flat_map(|p| (0..p.tokens.len() as i32).map(|i| slot_of(p.slot, p.start + i) as i32))
            .collect();
        let tables: Vec<i32> = all.iter().flat_map(|p| table(p.slot)).collect();
        let lens: Vec<i32> = dec.iter().map(|p| p.start + 1).collect();
        let q_start: Vec<i32> = pre.iter().map(|p| p.start).collect();
        let q_len: Vec<i32> = pre.iter().map(|p| p.tokens.len() as i32).collect();
        let rows = tokens.len() as i64;
        let every: Vec<i32> = (0..rows as i32).collect();
        let state_slots: Vec<i32> = all.iter().map(|p| p.slot).collect();
        let state_lens: Vec<i32> = all.iter().map(|p| p.tokens.len() as i32).collect();
        let parts: [(&[i32], Vec<i64>); 11] = [
            (&tokens, vec![rows]),
            (&pos, vec![rows]),
            (&kv_slots, vec![rows]),
            (&tables, vec![all.len() as i64, per]),
            (&lens, vec![lens.len() as i64]),
            (&q_start, vec![q_start.len() as i64]),
            (&q_len, vec![q_len.len() as i64]),
            (&every, vec![rows]),
            (&state_slots, vec![all.len() as i64]),
            (&state_lens, vec![all.len() as i64]),
            (&[], vec![0]),
        ];
        let mut at = 0;
        let mut t = Vec::new();
        for (data, shape) in &parts {
            self.s.upload(&self.input, at, data).unwrap();
            t.push(Tensor::new(&self.input, at, DType::I32, shape).unwrap());
            at += (data.len() as u64 * 4).next_multiple_of(16);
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
            attn_splits: 0,
            check,
            tree_mask: None,
            prompt_chunks: 0,
            prompt_rows: 0,
        };
        let state = StateBatch {
            slots: t[8],
            q_lens: t[9],
        };
        let vocab = i64::from(self.model.config().vocab);
        let logits = Tensor::new(&self.out, 0, DType::F32, &[rows, vocab]).unwrap();
        let pool = KvPool {
            k: &self.k,
            v: &self.v,
            n_blocks: self.blocks as u32,
            block_tokens: BLOCK as u32,
            n_layers: self.model.config().kv_layers,
            n_kv_heads: self.model.config().n_kv_heads,
            head_dim: self.model.config().head_dim,
            dtype: DType::F16,
        };
        // The window ring's addresses, as the engine gives them before each pass.
        let ring = (&state_slots, &state_lens, &pos, &kv_slots, per as usize);
        let (sl, ln, ps, ks, w) = ring;
        self.model.state_rows(&self.s, sl, ln, ps, ks, w).unwrap();
        match embeds {
            [] => self
                .model
                .forward_state(&self.s, &batch, &state, &pool, &logits, None),
            _ => (self.model).forward_embeds(
                &self.s,
                &batch,
                Some(&state),
                &pool,
                &logits,
                None,
                embeds,
            ),
        }?;
        let mut l = vec![0f32; (rows * vocab) as usize];
        self.s.download(&self.out, 0, &mut l).unwrap();
        Ok(l.chunks(vocab as usize).map(<[f32]>::to_vec).collect())
    }

    /// A whole sequence from a reset `slot`, in prefill chunks of at most `chunk` rows.
    fn sequence(&mut self, slot: i32, tokens: &[i32], chunk: usize) -> Vec<Vec<f32>> {
        self.model.reset_state(&self.s, slot as u32).unwrap();
        let mut rows = Vec::new();
        for start in (0..tokens.len()).step_by(chunk) {
            let end = (start + chunk).min(tokens.len());
            rows.extend(self.step(&[prefill(slot, start as i32, &tokens[start..end])]));
        }
        rows
    }
}

/// The top 64 of one row of logits, as `llama-logits` takes it: log-softmax in f64, by logit descending,
/// ties by id.
fn top64(logits: &[f32]) -> Top {
    let max = logits.iter().fold(f64::MIN, |m, &l| m.max(f64::from(l)));
    let lse = max
        + logits
            .iter()
            .map(|&l| (f64::from(l) - max).exp())
            .sum::<f64>()
            .ln();
    let by_logit = |a: &u32, b: &u32| {
        logits[*b as usize]
            .total_cmp(&logits[*a as usize])
            .then(a.cmp(b))
    };
    let mut ids: Vec<u32> = (0..logits.len() as u32).collect();
    if ids.len() > oracle::TOP_K {
        ids.select_nth_unstable_by(oracle::TOP_K, by_logit);
        ids.truncate(oracle::TOP_K);
    }
    ids.sort_by(by_logit);
    ids.iter()
        .map(|&i| (i, (f64::from(logits[i as usize]) - lse) as f32))
        .collect()
}

fn tokens(n: usize, seed: i32) -> Vec<i32> {
    (0..n as i32)
        .map(|i| (i * 37 + seed * 11 + 5) % 256)
        .collect()
}

fn same(a: &[Vec<f32>], b: &[Vec<f32>], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: rows");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert!(bits(x) == bits(y), "{what}: row {i} differs");
    }
}

#[test]
fn the_generated_models_are_the_dumps() {
    for (name, gguf, want) in MODELS {
        let p = model_file(&format!("sha-{name}"), gguf);
        let sha = oracle::sha256(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!(
            sha, want,
            "{name}: the generator changed: rewrite its dumps (tests/data/inkling)"
        );
    }
    let bytes = tiny::inkling_gguf(SEED);
    let c = InklingCfg::from_gguf(&Gguf::parse(&bytes).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!((c.layers, c.passes, c.loop_start, c.loop_end), (6, 3, 2, 4));
    assert_eq!(c.swa, [true, true, true, false, true, false]);
}

/// llama.cpp's checks on the keys, as load errors.
#[test]
fn malformed_keys_are_refused() {
    let bytes = tiny::inkling_gguf(SEED);
    let with = |key: &str, val: Option<Value>| {
        let edited = edit(&bytes, |kv, _| {
            kv.retain(|(k, _)| k != key);
            kv.extend(val.map(|v| (key.to_string(), v)));
        });
        InklingCfg::from_gguf(&Gguf::parse(&edited).unwrap())
    };
    let bad = Err(LoadError::BadGguf(8, 0));
    let k = |s: &str| format!("inkling2_loop.{s}");
    for (key, val) in [
        ("loop.start", Some(Value::U32(1))), // not a block boundary
        ("loop.end", Some(Value::U32(7))),   // past the layers
        ("loop.count", Some(Value::U32(1))), // a fixed loop runs at least twice
        ("loop.gate_rank", Some(Value::U32(0))),
        ("shortconv.l_cache", Some(Value::U32(1))),
        ("vocab_size_unpadded", Some(Value::U32(300))), // past the padded width
        ("attention.qk_clip", Some(Value::F32(0.0))),
        ("attention.log_scale_alpha", Some(Value::F32(-1.0))),
        (
            "attention.sliding_window_pattern",
            Some(Value::Arr(vec![Value::Bool(true); 5])),
        ),
        ("attention.relative_extent", None),
        ("embedding_length", Some(Value::U32(0))), // would leave the other counts unbounded
        ("attention.head_count", Some(Value::U32(0))),
    ] {
        assert_eq!(with(&k(key), val), bad, "{key}");
    }
    // Layers of differing widths are llama.cpp's, not this port's.
    let ragged = Value::Arr([4, 4, 4, 4, 4, 2].map(Value::I32).to_vec());
    assert_eq!(
        with(&k("attention.head_count"), Some(ragged)),
        Err(LoadError::UnsupportedArch)
    );
    // Not this architecture.
    assert_eq!(
        with("general.architecture", Some(Value::Str("llama".into()))),
        Ok(None)
    );
}

/// A file with a tensor the load does not read is refused: a `.scale` of a weight other than the two
/// expert stacks, which the forward would leave out, or any other.
#[test]
fn unread_tensors_are_refused() {
    let bytes = tiny::inkling_gguf(SEED);
    assert!(load("read", &bytes).is_ok());
    for name in ["blk.0.attn_q.scale", "output.scale", "blk.1.extra.weight"] {
        let more = edit(&bytes, |_, t| {
            t.push((name.into(), vec![1], 0, 4f32.to_le_bytes().to_vec()));
        });
        let g = Gguf::parse(&more).unwrap();
        let at = g.data_offset + g.tensor(name).unwrap().offset;
        let r = load("unread", &more).map(|_| ());
        assert_eq!(r, Err(LoadError::BadGguf(code::TENSOR, at)), "{name}");
    }
}

/// llama.cpp b12723's dumps of the generated model, all on the CPU: the reference (flash attention on, the whole
/// prompt one micro-batch, as `llama-logits` runs by default), then the same with flash attention off and at
/// micro-batches of 7, which differ from it only by rounding.
fn dumps(model: &str, sha: &str) -> (Dump, [Dump; 2]) {
    let read = |run: &str| {
        let f = File::open(data(&format!("{model}.b12723.{run}.jsonl"))).unwrap();
        Dump::read(BufReader::new(f), sha).unwrap()
    };
    (read("cpu"), [read("cpu-fa0"), read("cpu-ub7")])
}

/// The CPU reference against llama.cpp's dumps of the generated models, gated as `larch parity` gates, with the
/// bound and margin calibrated as [`oracle::calibrate`] calibrates them, on llama.cpp's own runs of these prompts
/// (the model is too small for the calibration protocol's prompt set): the bound 1.5 x the worst pair's p99 KL,
/// the margin the widest reference gap at which a pair's top-1 differs. That bound, a tail's, is some 25 times
/// the clean mean, so the mean is held to 1.5 x the worst pair's mean too. Random weights make this model chaotic:
/// llama.cpp's two attention paths alone disagree by a mean KL of about 1e-3, and rounding flips the experts of
/// near-tied tokens (tests/data/inkling's tensordump tool finds them), so the gate catches a wrong formula, not
/// rounding. The tokenizer is checked on the dump's prompts first.
#[test]
fn prefill_matches_llama_cpp() {
    for (name, gguf, sha) in MODELS {
        oracle_gate(name, gguf, sha);
    }
}

/// [`prefill_matches_llama_cpp`] for one model. The NVFP4 variant checks larch's NVFP4 decoding against
/// llama.cpp's in the model's own experts.
fn oracle_gate(name: &str, gguf: Generator, sha: &str) {
    let (d, others) = dumps(name, sha);
    let p = model_file(&format!("oracle-{name}"), gguf);
    let g = Gguf::parse(&std::fs::read(&p).unwrap()).unwrap();
    assert_eq!(
        d.tokcheck(&Tokenizer::from_gguf(&g).unwrap()),
        Ok(d.prompts.len())
    );
    let pairs: Vec<_> = others
        .iter()
        .map(|o| {
            let tops: Vec<Vec<Top>> = o.prompts.iter().map(|p| p.top.clone()).collect();
            compare(&d, &tops, 0.0).unwrap().all
        })
        .collect();
    let bound = oracle::BOUND_FACTOR * pairs.iter().map(|s| s.p99_kl).fold(0.0, f64::max);
    let mean_bound = oracle::BOUND_FACTOR * pairs.iter().map(|s| s.mean_kl).fold(0.0, f64::max);
    let margin = pairs.iter().map(|s| s.flip_gap).fold(0.0, f64::max);
    let mut run = Run::new(&p);
    std::fs::remove_file(&p).unwrap();
    let rows: Vec<Vec<Top>> = d
        .prompts
        .iter()
        .map(|pr| {
            let toks: Vec<i32> = pr.tokens.iter().map(|&t| t as i32).collect();
            run.sequence(0, &toks, ROWS as usize)
                .iter()
                .map(|l| top64(l))
                .collect()
        })
        .collect();
    let r = compare(&d, &rows, margin).unwrap();
    for (s, what) in pairs
        .iter()
        .zip(["flash attention off", "micro-batches of 7"])
    {
        eprintln!(
            "{name}, llama.cpp {what}: top-1 {:.4}, KL mean {:.3e} p99 {:.3e} max {:.3e}, flip gap {:.4}",
            s.top1_rate(),
            s.mean_kl,
            s.p99_kl,
            s.max_kl,
            s.flip_gap
        );
    }
    let a = &r.all;
    eprintln!(
        "{name}, larch's CPU reference: {} positions, top-1 {:.4}, {} decisive at margin {margin:.4} with top-1 {:.4}, KL mean \
         {:.3e} (bound {mean_bound:.3e}) p99 {:.3e} max {:.3e}; bound {bound:.3e}",
        a.positions,
        a.top1_rate(),
        a.decisive,
        a.decisive_top1_rate(),
        a.mean_kl,
        a.p99_kl,
        a.max_kl
    );
    assert!(
        a.mean_kl <= mean_bound,
        "{name}: the CPU reference is further from llama.cpp than its own runs are"
    );
    assert!(
        r.passes(bound),
        "{name}: the CPU reference misses llama.cpp's gate"
    );
}

/// A split model (`tiny::split`'s parts, as gguf-split writes them) gives the whole file's logits.
#[test]
fn a_split_file_answers_as_the_whole() {
    let p = tiny_file("whole");
    let toks = tokens(40, 3);
    let whole = Run::new(&p).sequence(0, &toks, ROWS as usize);
    std::fs::remove_file(&p).unwrap();
    for n in [2, 3] {
        let dir = temp(&format!("split{n}")).with_extension("");
        std::fs::create_dir_all(&dir).unwrap();
        let part = |i: usize| dir.join(format!("m-{i:05}-of-{n:05}.gguf"));
        for (i, b) in tiny::split(&tiny::inkling_gguf(SEED), n).iter().enumerate() {
            std::fs::write(part(i + 1), b).unwrap();
        }
        let mut run = Run::new(&part(1));
        std::fs::remove_dir_all(&dir).unwrap();
        same(
            &whole,
            &run.sequence(0, &toks, ROWS as usize),
            &format!("{n} parts"),
        );
    }
}

/// One prefill, chunks of 7, and a prefill then one-row decode steps give the same logits, bit for bit: the
/// state, the KV and the attention see the same inputs however the rows are split. On a loop core of one
/// depth-mix block and of two.
#[test]
fn every_split_of_a_sequence_agrees() {
    for gguf in [tiny::inkling_gguf, tiny::inkling_gguf_two_blocks] {
        let mut run = Run::of("split", &gguf(SEED));
        let toks = tokens(40, 1);
        let whole = run.sequence(1, &toks, ROWS as usize);
        same(&whole, &run.sequence(1, &toks, 7), "chunks of 7");
        run.model.reset_state(&run.s, 2).unwrap();
        let mut rows = run.step(&[prefill(2, 0, &toks[..30])]);
        for (i, &t) in toks.iter().enumerate().skip(30) {
            rows.extend(run.step(&[decode(2, i as i32, t)]));
        }
        same(&whole, &rows, "decode after a prefill");
    }
}

/// What a pass mixes in of the previous one is its blocks and its output, weighed by the layers' message
/// queries: other queries give other logits. On a core of one block the output is all there is, and a mix
/// of one state is that state whatever the queries.
#[test]
fn a_pass_mixes_the_blocks_of_the_previous_one() {
    let toks = tokens(20, 5);
    let answers = |bytes: &[u8]| Run::of("bank", bytes).sequence(0, &toks, ROWS as usize);
    let negated = |bytes: &[u8]| {
        edit(bytes, |_, tensors| {
            for t in (tensors.iter_mut()).filter(|t| t.0.ends_with("loop_msg_query.weight")) {
                t.3.chunks_exact_mut(4).for_each(|v| v[3] ^= 0x80);
            }
        })
    };
    let one = tiny::inkling_gguf(SEED);
    same(&answers(&one), &answers(&negated(&one)), "one block");
    let two = tiny::inkling_gguf_two_blocks(SEED);
    assert!(answers(&two) != answers(&negated(&two)), "two blocks");
}

/// Image rows take the place of their tokens' normed embeddings: rows that hold what the model makes of
/// some tokens answer, bit for bit, as those tokens, in one step and cut by a step's end. Another image
/// gives other logits from its first row on.
#[test]
fn image_rows_stand_in_for_their_tokens() {
    let bytes = tiny::inkling_gguf(SEED);
    let mut run = Run::of("embeds", &bytes);
    let d = i64::from(run.model.config().d_model);
    let (toks, image) = (tokens(30, 2), 9..21);
    let whole = run.sequence(0, &toks, ROWS as usize);
    // The image's own tokens are 0, as the engine packs them.
    let mut fed = toks.clone();
    fed[image.clone()].fill(0);
    let mut answer = |rows: &[i32], chunk: usize| {
        let (table, ids) = (normed(&run, &bytes, rows), iota(&run, rows.len()));
        run.model.reset_state(&run.s, 1).unwrap();
        let mut out = Vec::new();
        for start in (0..fed.len()).step_by(chunk) {
            let end = (start + chunk).min(fed.len());
            let (lo, hi) = (image.start.max(start), image.end.min(end));
            let runs: Vec<EmbedRun> = (lo < hi)
                .then(|| EmbedRun {
                    row: (lo - start) as u32,
                    table: (Tensor::new(&table, 0, DType::F32, &[rows.len() as i64, d]))
                        .and_then(|t| t.rows((lo - image.start) as i64, (hi - lo) as i64))
                        .unwrap(),
                    ids: Tensor::new(&ids, 0, DType::I32, &[(hi - lo) as i64]).unwrap(),
                })
                .into_iter()
                .collect();
            out.extend(run.step_embeds(&[prefill(1, start as i32, &fed[start..end])], &runs));
        }
        out
    };
    same(
        &answer(&toks[image.clone()], ROWS as usize),
        &whole,
        "whole",
    );
    same(&answer(&toks[image.clone()], 16), &whole, "cut at row 16");
    let other = answer(&tokens(image.len(), 3), ROWS as usize);
    same(
        &other[..image.start],
        &whole[..image.start],
        "before the image",
    );
    for row in image.start..toks.len() {
        assert!(other[row] != whole[row], "row {row} ignores the image");
    }
}

/// The i32 `0..n` on `run`'s device.
fn iota(run: &Run, n: usize) -> Buffer {
    let b = Buffer::alloc(run.s.device(), n as u64 * 4).unwrap();
    run.s
        .upload(&b, 0, &(0..n as i32).collect::<Vec<_>>())
        .unwrap();
    b
}

/// What the model of `bytes` makes of `toks` before its first layer, embedded and normed: f32 `[n, d]`.
fn normed(run: &Run, bytes: &[u8], toks: &[i32]) -> Buffer {
    let (g, s) = (Gguf::parse(bytes).unwrap(), &run.s);
    let alloc = |n: u64| Buffer::alloc(s.device(), n).unwrap();
    let weight = |name: &str| {
        let t = g.tensor(name).unwrap();
        let (b, at) = (alloc(t.bytes), (g.data_offset + t.offset) as usize);
        s.upload(&b, 0, &bytes[at..at + t.bytes as usize]).unwrap();
        (b, t.shape())
    };
    let (embd, norm) = (
        weight("token_embd.weight"),
        weight("token_embd_norm.weight"),
    );
    let (n, d) = (toks.len() as i64, norm.1[0]);
    let [ids, raw, out] = [n, n * d, n * d].map(|n| alloc(n as u64 * 4));
    s.upload(&ids, 0, toks).unwrap();
    let t = |b, dt, shape: &[i64]| Tensor::new(b, 0, dt, shape).unwrap();
    let rows = t(&raw, DType::F32, &[n, d]);
    let table = t(&embd.0, DType::Q8_0, &embd.1);
    ops::embed(s, &table, &t(&ids, DType::I32, &[n]), &rows).unwrap();
    let (w, eps) = (t(&norm.0, DType::F32, &norm.1), run.model.config().rms_eps);
    ops::rmsnorm_f32(s, &rows, &w, eps, &t(&out, DType::F32, &[n, d])).unwrap();
    out
}

/// A sequence decoded a token a step far past its window ring (the tiny model's: 6 blocks, 96 positions)
/// gives its prefill's logits, the ring wrapping three times.
#[test]
fn decode_past_the_window_ring_agrees() {
    let p = tiny_file("ring");
    let mut run = Run::new(&p);
    std::fs::remove_file(&p).unwrap();
    let toks = tokens(300, 4);
    let whole = run.sequence(3, &toks, ROWS as usize);
    run.model.reset_state(&run.s, 3).unwrap();
    let mut rows = run.step(&[prefill(3, 0, &toks[..1])]);
    for (i, &t) in toks.iter().enumerate().skip(1) {
        rows.extend(run.step(&[decode(3, i as i32, t)]));
    }
    same(&whole, &rows, "decode past the ring");
}

/// Four sequences decoding in one step, beside a prefill chunk of a fifth, each give their own run's logits.
#[test]
fn sequences_in_one_step_are_independent() {
    let p = tiny_file("seqs");
    let mut run = Run::new(&p);
    std::fs::remove_file(&p).unwrap();
    let toks: Vec<Vec<i32>> = (0..5).map(|s| tokens(20 + 3 * s, s as i32 + 2)).collect();
    let alone: Vec<Vec<Vec<f32>>> = toks
        .iter()
        .map(|t| run.sequence(0, t, ROWS as usize))
        .collect();
    // Slots 0-3 prefilled to all but their last token, which they decode beside slot 4's prefill.
    for (s, t) in toks.iter().enumerate().take(4) {
        run.model.reset_state(&run.s, s as u32).unwrap();
        run.step(&[prefill(s as i32, 0, &t[..t.len() - 1])]);
    }
    run.model.reset_state(&run.s, 4).unwrap();
    let mut parts: Vec<Part> = (0..4)
        .map(|s| {
            let t = &toks[s];
            decode(s as i32, t.len() as i32 - 1, t[t.len() - 1])
        })
        .collect();
    parts.push(prefill(4, 0, &toks[4]));
    let rows = run.step(&parts);
    for s in 0..4 {
        same(
            &rows[s..s + 1],
            &alone[s][alone[s].len() - 1..],
            &format!("decode row {s}"),
        );
    }
    same(&rows[4..], &alone[4], "the prefill beside them");
}

/// A copied state slot holds its source's bytes and a saved one reloads them; a reset slot's convolution
/// history is zeros (its ring keeps what it held); and the source runs on as an unbroken prefill.
#[test]
fn state_slots_copy_save_and_reset() {
    let p = tiny_file("copy");
    let mut run = Run::new(&p);
    std::fs::remove_file(&p).unwrap();
    let toks = tokens(24, 9);
    let whole = run.sequence(0, &toks, ROWS as usize);
    run.model.reset_state(&run.s, 0).unwrap();
    run.step(&[prefill(0, 0, &toks[..20])]);
    let save = |run: &Run, slot| {
        let mut b = vec![0u8; run.model.state_size()];
        run.model.save_state(&run.s, slot, &mut b).unwrap();
        b
    };
    let saved = save(&run, 0);
    assert!(saved.iter().any(|&b| b != 0));
    run.model.copy_state(&run.s, 0, 1).unwrap();
    run.model.load_state(&run.s, 2, &saved).unwrap();
    assert!(save(&run, 1) == saved && save(&run, 2) == saved);
    run.model.reset_state(&run.s, 1).unwrap();
    let ink = InklingCfg::from_gguf(&Gguf::parse(&tiny::inkling_gguf(SEED)).unwrap())
        .unwrap()
        .unwrap();
    let conv = (run.model.config().n_layers * (ink.conv - 1) * ink.channels() * 2) as usize;
    let reset = save(&run, 1);
    assert!(reset[..conv].iter().all(|&b| b == 0) && saved[..conv].iter().any(|&b| b != 0));
    assert!(reset[conv..] == saved[conv..]);
    run.model.copy_state(&run.s, 1, 1).unwrap();
    assert!(save(&run, 1) == reset, "a copy onto itself");
    let mut short = vec![0u8; 3];
    assert!(run.model.save_state(&run.s, 0, &mut short).is_err());
    same(
        &run.step(&[prefill(0, 20, &toks[20..])]),
        &whole[20..],
        "the source",
    );
}

/// A slot that ran far past its ring and was reset answers as a fresh slot, prefill and decode: the
/// reset keeps the old K and V in the ring, and no row reads a position its own sequence didn't write.
#[test]
fn a_reset_slot_answers_as_a_fresh_one() {
    let p = tiny_file("reset");
    let mut run = Run::new(&p);
    std::fs::remove_file(&p).unwrap();
    run.sequence(0, &tokens(300, 4), 50);
    let toks = tokens(40, 6);
    let mut answer = |slot: i32| {
        let mut rows = run.sequence(slot, &toks[..25], ROWS as usize);
        for (i, &t) in toks.iter().enumerate().skip(25) {
            rows.extend(run.step(&[decode(slot, i as i32, t)]));
        }
        rows
    };
    let fresh = answer(1);
    same(&answer(0), &fresh, "the reset slot");
}

/// A check step is `Unsupported`, which the engine takes as "no checks here" and decodes plainly (any
/// other error ends it), and leaves the sequence as it was.
#[test]
fn a_check_step_is_unsupported() {
    let p = tiny_file("check");
    let mut run = Run::new(&p);
    std::fs::remove_file(&p).unwrap();
    let toks = tokens(8, 1);
    let whole = run.sequence(0, &toks, ROWS as usize);
    run.sequence(0, &toks[..7], ROWS as usize);
    let last = [decode(0, 7, toks[7])];
    assert_eq!(run.forward(&last, &[], true), Err(KError::Unsupported));
    same(&run.step(&last), &whole[7..], "the plain step after it");
}

/// Writes the generated models into LARCH_INKLING_TINY_OUT for llama.cpp's dumps (`tests/data/inkling`):
///   LARCH_INKLING_TINY_OUT=<dir> cargo test -p larch-model --test inkling -- --ignored write_tiny
/// then, with `tools/llama-logits` built at b12723 (`-DLLAMA_TAG=b12723`), for each model `<m>` (`tiny`,
/// `tiny-nvfp4`): `llama-logits <dir>/<m>.gguf prompts.jsonl --threads 1 > <m>.b12723.cpu.jsonl`, the same
/// with `--fa off` into `<m>.b12723.cpu-fa0.jsonl` and with `--batch 7 --ubatch 7 --threads 4` into
/// `<m>.b12723.cpu-ub7.jsonl`. `tiny-two-blocks` has no dumps yet: with them it joins [`MODELS`].
#[test]
#[ignore = "writes the generated GGUFs for llama.cpp's dumps: LARCH_INKLING_TINY_OUT"]
fn write_tiny_ggufs() {
    let dir = PathBuf::from(std::env::var("LARCH_INKLING_TINY_OUT").unwrap());
    std::fs::write(dir.join("tiny.gguf"), tiny::inkling_gguf(SEED)).unwrap();
    std::fs::write(dir.join("tiny-nvfp4.gguf"), tiny::inkling_gguf_nvfp4(SEED)).unwrap();
    let two = tiny::inkling_gguf_two_blocks(SEED);
    std::fs::write(dir.join("tiny-two-blocks.gguf"), two).unwrap();
}

/// Step times of an `inkling2_loop` GGUF on a device: each of 1 and 8 sequences (LARCH_STEP_SEQS, a comma list)
/// prefilled to LARCH_STEP_CONTEXT positions (default 1,024) in chunks of LARCH_STEP_CHUNK rows (default 64; 16 is
/// a draft check's step), then LARCH_STEP_DECODES decode steps
/// (default 32) of a row each; prints the median prefill chunk and decode step, logits download included (as the
/// engine's sampler reads them). For the speed briefs' before and after, not a gate.
///   LARCH_ORACLE_GGUF=<gguf> LARCH_ORACLE_DEVICE=<ordinal>
///   cargo test --release -p larch-model --test inkling -- --ignored --nocapture gguf_step_times
#[test]
#[ignore = "needs an inkling2_loop GGUF: LARCH_ORACLE_GGUF"]
fn gguf_step_times() {
    let num = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let gguf = PathBuf::from(std::env::var("LARCH_ORACLE_GGUF").unwrap());
    let ordinal = std::env::var("LARCH_ORACLE_DEVICE").map_or(CPU, |o| o.parse().unwrap());
    let (ctx, decodes, chunk) = (
        num("LARCH_STEP_CONTEXT", 1024),
        num("LARCH_STEP_DECODES", 32),
        num("LARCH_STEP_CHUNK", ROWS as usize).min(ROWS as usize),
    );
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let counts = std::env::var("LARCH_STEP_SEQS").unwrap_or_else(|_| "1,8".into());
    for seqs in counts.split(',').map(|n| n.parse::<usize>().unwrap()) {
        let mut run = Run::on(&gguf, ordinal, (ctx + decodes) as i64, seqs as u32);
        let mut chunks = Vec::new();
        for s in 0..seqs {
            run.model.reset_state(&run.s, s as u32).unwrap();
            let toks = tokens(ctx, s as i32);
            for start in (0..ctx).step_by(chunk) {
                let end = (start + chunk).min(ctx);
                let t = std::time::Instant::now();
                run.step(&[prefill(s as i32, start as i32, &toks[start..end])]);
                chunks.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let mut steps = Vec::new();
        for i in 0..decodes {
            let parts: Vec<Part> = (0..seqs)
                .map(|s| decode(s as i32, (ctx + i) as i32, (i % 256) as i32))
                .collect();
            let t = std::time::Instant::now();
            run.step(&parts);
            steps.push(t.elapsed().as_secs_f64() * 1e3);
        }
        eprintln!(
            "{seqs} sequences at {ctx} positions: prefill chunk of {chunk} rows {:.1} ms (median of {}), decode step {:.2} ms (median of {decodes}): {:.1} tok/s",
            median(chunks.clone()),
            chunks.len(),
            median(steps.clone()),
            seqs as f64 * 1e3 / median(steps)
        );
    }
}

/// m15 (or another `inkling2_loop` GGUF) against its llama-logits dump, by the gate of
/// [`prefill_matches_llama_cpp`] with the calibrated bound and margin given (oracle-calibrate's), each prompt
/// from a reset state in one of D16's ways (LARCH_ORACLE_MODE): `prefill` (the default), 64-row chunks;
/// `chunked`, 16-row chunks (a draft check's width); `decode`, one token a step through the decode rows;
/// `parallel`, [`PARALLEL`] prompts in flight in their own slots (LARCH_ORACLE_PARALLEL: as many as the
/// device holds, each slot's window ring taking about 181 MB on m15), a decode row each a step. Each step's rows
/// shrink to their top 64 as they arrive, so a long prompt never holds its whole logits.
/// LARCH_ORACLE_DEVICE (an ordinal) runs it on a GPU; the CPU reference takes hours on m15.
/// LARCH_ORACLE_PROMPTS caps the prompts, LARCH_ORACLE_MAX_TOKENS their length (each slot's KV holds the longest:
/// m15 leaves ~1 GB of a 24 GB Mac's GPU budget, ~700 positions for each of 8 slots); LARCH_ORACLE_SAVE=<path> writes the run's top 64 rows there as the
/// dump's prompt lines.
///   LARCH_ORACLE_GGUF=<gguf> LARCH_ORACLE_DUMP=<dump.jsonl> LARCH_ORACLE_BOUND=<bound>
///   LARCH_ORACLE_MARGIN=<nats> [LARCH_ORACLE_DEVICE=<ordinal>] [LARCH_ORACLE_MODE=<mode>]
///   cargo test --release -p larch-model --test inkling -- --ignored --nocapture gguf_matches
#[test]
#[ignore = "needs an inkling2_loop GGUF and its llama-logits dump: LARCH_ORACLE_GGUF and LARCH_ORACLE_DUMP"]
fn gguf_matches_llama_cpp() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"));
    let gguf = PathBuf::from(env("LARCH_ORACLE_GGUF"));
    let f = File::open(env("LARCH_ORACLE_DUMP")).unwrap();
    let mut d = Dump::read(BufReader::new(f), &oracle::sha256(&gguf).unwrap()).unwrap();
    if let Ok(n) = std::env::var("LARCH_ORACLE_PROMPTS") {
        d.prompts.truncate(n.parse().unwrap());
    }
    if let Ok(n) = std::env::var("LARCH_ORACLE_MAX_TOKENS") {
        let n: usize = n.parse().unwrap();
        d.prompts.retain(|p| p.tokens.len() <= n);
    }
    let file = File::open(&gguf).unwrap();
    let g = Gguf::read(BufReader::new(&file), file.metadata().unwrap().len()).unwrap();
    assert_eq!(
        d.tokcheck(&Tokenizer::from_gguf(&g).unwrap()),
        Ok(d.prompts.len())
    );
    let ordinal = std::env::var("LARCH_ORACLE_DEVICE").map_or(CPU, |o| o.parse().unwrap());
    let mode = std::env::var("LARCH_ORACLE_MODE").unwrap_or_else(|_| "prefill".into());
    let (chunk, seqs) = match mode.as_str() {
        "prefill" => (ROWS as usize, 1),
        "chunked" => (16, 1),
        "decode" => (1, 1),
        "parallel" => (
            1,
            std::env::var("LARCH_ORACLE_PARALLEL").map_or(PARALLEL, |n| n.parse().unwrap()),
        ),
        m => panic!("LARCH_ORACLE_MODE {m}: prefill, chunked, decode or parallel"),
    };
    let longest = d.prompts.iter().map(|p| p.tokens.len()).max().unwrap_or(1) as i64;
    let mut run = Run::on(&gguf, ordinal, longest, seqs as u32);
    let toks: Vec<Vec<i32>> = d
        .prompts
        .iter()
        .map(|p| p.tokens.iter().map(|&t| t as i32).collect())
        .collect();
    let mut rows: Vec<Vec<Top>> = vec![Vec::new(); toks.len()];
    for (g, group) in toks.chunks(seqs).enumerate() {
        for s in 0..group.len() {
            run.model.reset_state(&run.s, s as u32).unwrap();
        }
        let len = group.iter().map(Vec::len).max().unwrap_or(0);
        for start in (0..len).step_by(chunk) {
            let live: Vec<(usize, &[i32])> = group
                .iter()
                .enumerate()
                .filter(|(_, t)| start < t.len())
                .map(|(s, t)| (s, &t[start..(start + chunk).min(t.len())]))
                .collect();
            let parts: Vec<Part> = live
                .iter()
                .map(|&(s, t)| match chunk {
                    1 => decode(s as i32, start as i32, t[0]),
                    _ => prefill(s as i32, start as i32, t),
                })
                .collect();
            let mut out = run.step(&parts).into_iter();
            for &(s, t) in &live {
                rows[g * seqs + s].extend(out.by_ref().take(t.len()).map(|l| top64(&l)));
            }
        }
    }
    // The run's rows as the dump's prompt lines, for a position-by-position look at a miss.
    if let Ok(path) = std::env::var("LARCH_ORACLE_SAVE") {
        let mut f = std::io::BufWriter::new(File::create(path).unwrap());
        for (i, (t, r)) in toks.iter().zip(&rows).enumerate() {
            let line = serde_json::json!({ "index": i, "tokens": t, "top64": r });
            writeln!(f, "{line}").unwrap();
        }
    }
    let (bound, margin): (f64, f64) = (
        env("LARCH_ORACLE_BOUND").parse().unwrap(),
        env("LARCH_ORACLE_MARGIN").parse().unwrap(),
    );
    let r = compare(&d, &rows, margin).unwrap();
    let a = &r.all;
    eprintln!(
        "{} positions, top-1 {:.4}, {} decisive at margin {margin} with top-1 {:.4}, KL mean {:.3e} p99 {:.3e} \
         max {:.3e}; bound {bound:.3e}",
        a.positions,
        a.top1_rate(),
        a.decisive,
        a.decisive_top1_rate(),
        a.mean_kl,
        a.p99_kl,
        a.max_kl
    );
    assert!(r.passes(bound), "misses llama.cpp's gate");
}

/// The image gate for Inkling 2 Mini against a `llama-logits --mmproj` dump (sequential positions, each
/// image in a message block of its own): larch's projector rows against llama.cpp's, and every row's
/// logits with the image rows fed in 64-row chunks. LARCH_VISION_ORACLE holds reference.jsonl (its
/// embedding files beside it), the images it names and bounds.json; LARCH_VISION_MODEL and
/// LARCH_VISION_MMPROJ the files, LARCH_VISION_DEVICE the device (0 by default; -1 the CPU
/// reference). With LARCH_VISION_MUTATION one step breaks on purpose and the gate must fail:
/// `normalization` (ImageNet's mean and std for 0.5), `offset` (the image one row late).
///
/// llama.cpp decodes JPEGs with stb_image, larch with its own decoder, and their pixels differ. The
/// gate proper gives larch stb's pixels (each JPEG name a link to stb's decode written as PNG). With
/// LARCH_VISION_OWN_JPEG=1 the JPEGs are the originals, which larch decodes: their rows are reported
/// but not held to the embedding bound, which compares encoders on the same pixels; every other
/// image's rows and both logit gates are. So a decoder change that moves answers fails here.
#[test]
#[ignore = "needs Inkling 2 Mini, its projector and a llama-logits dump: LARCH_VISION_*"]
fn inkling_image_oracle() {
    use larch_model::inkling_vision::{InklingPixels, InklingVision};
    use larch_model::oracle::IMAGE_ROW;
    use larch_model::vision::Image;

    let var =
        |k: &str| PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set")));
    let (dir, model, mmproj) = (
        var("LARCH_VISION_ORACLE"),
        var("LARCH_VISION_MODEL"),
        var("LARCH_VISION_MMPROJ"),
    );
    let device: i32 = std::env::var("LARCH_VISION_DEVICE").map_or(0, |v| v.parse().unwrap());
    let mutation = std::env::var("LARCH_VISION_MUTATION").ok();
    let own_jpeg = std::env::var("LARCH_VISION_OWN_JPEG").is_ok_and(|v| v == "1");
    let mut own_decoded = std::collections::BTreeSet::new();
    let bounds: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("bounds.json")).unwrap()).unwrap();
    let f = |a: &str, b: &str| {
        bounds[a][b]
            .as_f64()
            .unwrap_or_else(|| panic!("bounds.json: {a}.{b}"))
    };
    let (min_cos, max_abs) = (f("embd", "min_cos"), f("embd", "max_abs"));
    let (bound, margin) = (f("logits", "bound"), f("logits", "margin"));
    let (text_bound, text_margin) = (f("logits_text", "bound"), f("logits_text", "margin"));
    let d = Dump::read(
        BufReader::new(File::open(dir.join("reference.jsonl")).unwrap()),
        &oracle::sha256(&model).unwrap(),
    )
    .unwrap();
    let longest = d.prompts.iter().map(|p| p.tokens.len()).max().unwrap() as i64;
    let mut run = Run::on(&model, device, longest, 1);
    let dm = i64::from(run.model.config().d_model);
    let vision = InklingVision::load(&mmproj, run.s.device(), &run.s, dm as u32).unwrap();
    let (mut worst_cos, mut worst_abs, mut encode_ms, mut encoded) = (1.0f64, 0.0f64, 0.0, 0usize);
    // Each image file's lowest row cosine (and that row) and largest difference.
    let mut per_file: std::collections::BTreeMap<String, (f64, usize, f64)> = Default::default();
    let mut rows: Vec<Vec<Top>> = Vec::new();
    for (pi, p) in d.prompts.iter().enumerate() {
        let mut held = Vec::new();
        for im in &p.images {
            let file = im.file.strip_suffix(".oracle.png").unwrap_or(&im.file);
            let bytes = std::fs::read(dir.join(file)).unwrap();
            // A `.oracle.png` stands in for its source in both modes (exif6.jpg turned upright),
            // so the source's rows are gated as always.
            let own = own_jpeg && file == im.file && bytes.starts_with(&[0xFF, 0xD8, 0xFF]);
            if own {
                own_decoded.insert(im.file.clone());
            }
            let rgb = Image::new(bytes.into()).unwrap().decode().unwrap();
            let mut cfg = *vision.config();
            if mutation.as_deref() == Some("normalization") {
                (cfg.mean, cfg.std) = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
            }
            let px = InklingPixels::new(&rgb, &cfg);
            assert_eq!(px.tokens(&cfg) as usize, im.n, "prompt {pi}: {}", im.file);
            let buf = Buffer::alloc(run.s.device(), (im.n as i64 * dm * 4) as u64).unwrap();
            let out = Tensor::new(&buf, 0, DType::F32, &[im.n as i64, dm]).unwrap();
            let t0 = larch_kernels::Event::record(&run.s).unwrap();
            vision.encode(&run.s, &px, &out).unwrap();
            let t1 = larch_kernels::Event::record(&run.s).unwrap();
            let mut got = vec![0f32; im.n * dm as usize];
            run.s.download(&buf, 0, &mut got).unwrap();
            encode_ms += t0.elapsed_ns(&t1).unwrap() as f64 / 1e6;
            encoded += im.n;
            let want: Vec<f32> = std::fs::read(dir.join(&im.embd))
                .unwrap()
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            assert_eq!(want.len(), got.len());
            let per = per_file.entry(im.file.clone()).or_insert((1.0, 0, 0.0));
            let rows = got
                .chunks_exact(dm as usize)
                .zip(want.chunks_exact(dm as usize));
            for (r, (g, w)) in rows.enumerate() {
                let n = |x: &[f32]| x.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>().sqrt();
                let dot: f64 = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                let cos = dot / (n(g) * n(w));
                if cos < per.0 {
                    (per.0, per.1) = (cos, r);
                }
                let abs = g.iter().zip(w).map(|(a, b)| f64::from(a - b).abs());
                per.2 = abs.fold(per.2, f64::max);
            }
            if !own {
                worst_cos = worst_cos.min(per.0);
                worst_abs = worst_abs.max(per.2);
            }
            held.push((im, buf));
        }
        run.model.reset_state(&run.s, 0).unwrap();
        let toks: Vec<i32> = (p.tokens.iter())
            .map(|&t| if t == IMAGE_ROW { 0 } else { t as i32 })
            .collect();
        let mut out_rows = Vec::new();
        for start in (0..toks.len()).step_by(ROWS as usize) {
            let end = (start + ROWS as usize).min(toks.len());
            let runs: Vec<EmbedRun> = held
                .iter()
                .flat_map(|(im, buf)| {
                    let (lo, hi) = (im.at.max(start), (im.at + im.n).min(end));
                    let table = Tensor::new(buf, 0, DType::F32, &[im.n as i64, dm]).unwrap();
                    let run = |at: usize, from: usize, n: usize| EmbedRun {
                        row: (at - start) as u32,
                        table: table.rows(from as i64, n as i64).unwrap(),
                        ids: vision.ids(n as u32).unwrap(),
                    };
                    let first = lo.saturating_sub(im.at);
                    match () {
                        _ if lo >= hi => Vec::new(),
                        // One row late: each row reads the one before it (the first its own).
                        _ if mutation.as_deref() == Some("offset") && first == 0 => {
                            let mut v = vec![run(lo, 0, 1)];
                            if hi - lo > 1 {
                                v.push(run(lo + 1, 0, hi - lo - 1));
                            }
                            v
                        }
                        _ if mutation.as_deref() == Some("offset") => {
                            vec![run(lo, first - 1, hi - lo)]
                        }
                        _ => vec![run(lo, first, hi - lo)],
                    }
                })
                .collect();
            let part = prefill(0, start as i32, &toks[start..end]);
            out_rows.extend(run.step_embeds(&[part], &runs).iter().map(|l| top64(l)));
        }
        rows.push(out_rows);
    }
    let r = compare(&d, &rows, margin).unwrap();
    let td = oracle::text_only(&d);
    let trows: Vec<Vec<Top>> = (d.prompts.iter().zip(&rows))
        .map(|(p, r)| {
            oracle::text_positions(p)
                .into_iter()
                .map(|i| r[i].clone())
                .collect()
        })
        .collect();
    let tr = compare(&td, &trows, text_margin).unwrap();
    let (a, t) = (&r.all, &tr.all);
    eprintln!(
        "inkling image gate: {} prompts, {encoded} image rows (encode {:.3} ms/row); embeddings min cos \
         {worst_cos:.6} (bound {min_cos}), max abs {worst_abs:.4} (bound {max_abs}); all rows: KL mean {:.3e} p99 \
         {:.3e} (bound {bound:.3e}), decisive top-1 {:.4} of {}; text rows: KL mean {:.3e} p99 {:.3e} (bound \
         {text_bound:.3e}), decisive top-1 {:.4} of {}",
        d.prompts.len(),
        encode_ms / encoded.max(1) as f64,
        a.mean_kl,
        a.p99_kl,
        a.decisive_top1_rate(),
        a.decisive,
        t.mean_kl,
        t.p99_kl,
        t.decisive_top1_rate(),
        t.decisive,
    );
    let mut files: Vec<_> = per_file.iter().collect();
    files.sort_by(|a, b| a.1.0.total_cmp(&b.1.0));
    for (f, (cos, row, abs)) in &files {
        let own = match own_decoded.contains(*f) {
            true => " (larch's JPEG decode: not gated)",
            false => "",
        };
        eprintln!("  {f}: min cos {cos:.6} (row {row}), max abs {abs:.4}{own}");
    }
    let (embd_ok, all_ok, text_ok) = (
        worst_cos >= min_cos && worst_abs <= max_abs,
        r.passes(bound),
        tr.passes(text_bound),
    );
    if let Some(m) = mutation {
        eprintln!(
            "mutation {m}: embeddings pass {embd_ok}, all rows pass {all_ok}, text rows pass {text_ok}"
        );
        assert!(
            !(embd_ok && all_ok && text_ok),
            "the gate missed the mutation {m}"
        );
        return;
    }
    assert!(text_ok, "text logits past their bound");
    assert!(embd_ok, "embeddings past their bounds");
    assert!(all_ok, "logits past the oracle's bound");
}

/// Inkling 2's image chats rendered as larch renders them (the GGUF's template, then
/// [`split_media`](larch_model::inkling_vision::split_media), then each piece tokenised with the
/// projector's marker before an image, as the facade's `encode_images` does) are llama.cpp's: the same
/// text and the same tokens as a `llama-logits --mmproj` dump of the same chats.
/// LARCH_VISION_PROMPTS is the prompts file (`tools/llama-logits/images/prompts-inkling.jsonl`), and
/// LARCH_VISION_ORACLE and LARCH_VISION_MODEL as [`inkling_image_oracle`]'s.
#[test]
#[ignore = "needs Inkling 2 Mini and a llama-logits dump: LARCH_VISION_*"]
fn inkling_image_chat_is_llama_cpps() {
    use larch_model::inkling_vision::{IMAGE_BEGIN, split_media};
    use larch_model::oracle::IMAGE_ROW;
    use larch_model::{ChatTemplate, ToolMessage};

    let var =
        |k: &str| PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set")));
    let (dir, model) = (var("LARCH_VISION_ORACLE"), var("LARCH_VISION_MODEL"));
    let d = Dump::read(
        BufReader::new(File::open(dir.join("reference.jsonl")).unwrap()),
        &oracle::sha256(&model).unwrap(),
    )
    .unwrap();
    let file = File::open(&model).unwrap();
    let g = Gguf::read(BufReader::new(&file), file.metadata().unwrap().len()).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let template = ChatTemplate::from_gguf(&g, &tok).unwrap();
    let lines = std::fs::read_to_string(var("LARCH_VISION_PROMPTS")).unwrap();
    const MEDIA: &str = "<__media__>";
    let mark = "\u{FFFC}";
    assert_eq!(lines.lines().count(), d.prompts.len(), "chats and prompts");
    for (i, (line, p)) in lines.lines().zip(&d.prompts).enumerate() {
        let j: serde_json::Value = serde_json::from_str(line).unwrap();
        let messages: Vec<ToolMessage> = (j["messages"].as_array().unwrap().iter())
            .map(|m| ToolMessage {
                role: m["role"].as_str().unwrap().into(),
                content: m["content"].as_str().unwrap().replace(MEDIA, mark),
                tool_calls: Vec::new(),
                tool_call_id: String::new(),
            })
            .collect();
        let rendered = template
            .render_tools_thinking(&messages, &[], true, None)
            .unwrap();
        let laid = split_media(&rendered, mark);
        assert_eq!(laid.replace(mark, MEDIA), p.text, "prompt {i}: the text");
        let parts: Vec<&str> = laid.split(mark).collect();
        assert_eq!(parts.len(), p.images.len() + 1, "prompt {i}: its images");
        let mut tokens = Vec::new();
        for (k, part) in parts.iter().enumerate() {
            let after = if k < p.images.len() { IMAGE_BEGIN } else { "" };
            tokens.extend(tok.encode(&format!("{part}{after}"), k == 0));
            if let Some(im) = p.images.get(k) {
                assert_eq!(tokens.len(), im.at, "prompt {i}: image {k}'s place");
                tokens.extend(std::iter::repeat_n(IMAGE_ROW, im.n));
            }
        }
        assert_eq!(tokens, p.tokens, "prompt {i}: the tokens");
    }
    eprintln!(
        "{} image chats render and tokenise as llama.cpp's",
        d.prompts.len()
    );
}

/// The fit gives weights that are Metal's wrap of the file a mapped load's headroom (4 %, not a
/// copy's 15 %, which cost m16 its context on a 24 GB Mac): Inkling reports its wrap on Metal and no
/// wrap on the CPU devices, which copy.
#[test]
fn inkling_reports_its_file_wrap() {
    let path = tiny_file("wrap");
    for ordinal in [CPU, 0] {
        let Ok(dev) = Device::open(ordinal) else {
            continue;
        };
        let metal = dev.props().unwrap().backend == Backend::Metal;
        if ordinal != CPU && !metal {
            continue;
        }
        let s = Stream::new(&dev).unwrap();
        let model = Inkling::load(&path, &dev, &s, ROWS).unwrap();
        assert_eq!(model.file_mapped(), metal, "device {ordinal}");
    }
    std::fs::remove_file(&path).unwrap();
}
