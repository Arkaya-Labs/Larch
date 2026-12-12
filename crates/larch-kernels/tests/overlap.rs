//! Measuring only: whether a device runs two streams' work at the same time. A prompt-shaped
//! projection (an f16 gemm of 1,024 rows, bound by the matrix units, as a prompt step's dense
//! projections are) runs on one stream beside a 16-row GEMV over Q4_K weights larger than the
//! caches (bound by memory reads, as a check step's expert passes are) on another: each alone, then
//! both at once, in rounds that change their order. A prompt step beside the check steps on a
//! second stream can only pay if the device overlaps these two kinds of work, so this measures that
//! before any engine change. It prints each round and the medians:
//! `larch_overlap,<a ms>,<b ms>,<together ms>,<overlap>`, overlap being (a + b) / together: 1.0
//! when the device runs the two in turn, up to 2.0 when each runs beside the other as fast as alone.
//! Each output's bytes must be the same alone and together.
//!   cargo test --release -p larch-kernels --test overlap -- --ignored --nocapture
//! `LARCH_OVERLAP_SHARED=1` puts both outputs in one buffer, the gemm's first, as a prompt step and a
//! check step would share the KV pool and the state slots: where a device orders two streams' work by
//! the buffers they write, the two run in turn there whatever they do apart.
//! `LARCH_OVERLAP_DEVICE` picks the device (default 0, a Mac's Metal; -1 is the CPU reference, at
//! small shapes, which checks only that the probe runs).

use larch_kernels::DType::{F16, Q4K};
use larch_kernels::{Buffer, CPU, Device, Event, Stream, Tensor, ops};
use std::time::Instant;

/// f16 bits of a normal `x` (or zero).
fn h(x: f32) -> u16 {
    let b = x.to_bits();
    if x == 0.0 {
        return 0;
    }
    ((b >> 16) & 0x8000 | (((b >> 23) & 0xff) - 112) << 10 | (b >> 13) & 0x3ff) as u16
}

/// A xorshift stream, so the weights are not all one value.
struct Bits(u32);

impl Bits {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// f16 values in (-0.25, 0.25).
    fn halves(&mut self, n: usize) -> Vec<u16> {
        (0..n)
            .map(|_| h((self.next() % 1000) as f32 / 2000.0 - 0.25))
            .collect()
    }
}

/// Q4_K blocks (256 weights in 144 bytes: f16 d, f16 dmin, 12 scale bytes, 128 quant bytes) of an
/// `n` x `k` weight, with small finite scales and random quants.
fn q4k(bits: &mut Bits, n: usize, k: usize) -> Vec<u8> {
    let mut w = vec![0u8; n * k / 256 * 144];
    for block in w.chunks_mut(144) {
        block[0..2].copy_from_slice(&h(1.0 / 256.0).to_le_bytes());
        block[2..4].copy_from_slice(&h(1.0 / 1024.0).to_le_bytes());
        for b in &mut block[4..] {
            *b = bits.next() as u8;
        }
    }
    w
}

fn up<T: bytemuck::Pod>(dev: &Device, s: &Stream, data: &[T]) -> Buffer {
    let b = Buffer::alloc(dev, size_of_val(data) as u64).unwrap();
    s.upload(&b, 0, data).unwrap();
    b
}

/// The two workloads and their shapes.
struct Shapes {
    /// gemm rows, width and columns.
    m: usize,
    k: usize,
    n: usize,
    /// GEMV rows, columns of each weight, and how many weights it cycles through.
    rows: usize,
    cols: usize,
    pool: usize,
}

struct Work<'a> {
    x: Tensor<'a>,
    w16: Tensor<'a>,
    c: Tensor<'a>,
    v: Tensor<'a>,
    pool: Vec<Tensor<'a>>,
    o: Tensor<'a>,
}

impl Work<'_> {
    /// Queues `calls` gemms on `s`.
    fn gemms(&self, s: &Stream, calls: usize) {
        for _ in 0..calls {
            ops::gemm(s, &self.x, &self.w16, None, &self.c, 1.0, 0.0).unwrap();
        }
    }

    /// Queues `calls` GEMVs on `s`, each reading the next weight of the pool.
    fn gemvs(&self, s: &Stream, calls: usize, at: &mut usize) {
        for _ in 0..calls {
            ops::mmvq(s, &self.pool[*at % self.pool.len()], &self.v, None, &self.o).unwrap();
            *at += 1;
        }
    }
}

/// Wall time of one round: `a` gemms on `s1` and/or `b` GEMVs on `s2`, in `chunks` interleaved
/// parts each committed as it is queued, then both streams' syncs.
fn round(work: &Work, (s1, s2): (&Stream, &Stream), (a, b): (usize, usize), chunks: usize) -> f64 {
    let t0 = Instant::now();
    let mut at = 0;
    for i in 0..chunks {
        let (a_part, b_part) = (part(a, chunks, i), part(b, chunks, i));
        if a_part > 0 {
            work.gemms(s1, a_part);
            Event::record(s1).unwrap();
        }
        if b_part > 0 {
            work.gemvs(s2, b_part, &mut at);
            Event::record(s2).unwrap();
        }
    }
    s1.sync().unwrap();
    s2.sync().unwrap();
    t0.elapsed().as_secs_f64() * 1e3
}

/// The `i`th of `chunks` near-equal parts of `n`.
fn part(n: usize, chunks: usize, i: usize) -> usize {
    n * (i + 1) / chunks - n * i / chunks
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Where an output lies: its buffer, its offset and its bytes.
type At<'a> = (&'a Buffer, u64, u64);

/// An f16 tensor of `shape` at `at`.
fn f16_at<'a>((b, at, _): At<'a>, shape: &[i64]) -> Tensor<'a> {
    Tensor::new(b, at, F16, shape).unwrap()
}

/// The outputs' bytes after a round, for the alone/together comparison.
fn outputs(s: &Stream, (c_at, o_at): (At, At)) -> (Vec<u8>, Vec<u8>) {
    let mut c = vec![0u8; c_at.2 as usize];
    let mut o = vec![0u8; o_at.2 as usize];
    s.download(c_at.0, c_at.1, &mut c).unwrap();
    s.download(o_at.0, o_at.1, &mut o).unwrap();
    (c, o)
}

#[test]
#[ignore = "measuring only: LARCH_OVERLAP_DEVICE (default 0), --nocapture for its lines"]
fn two_streams_overlap_on_a_device() {
    let ordinal = std::env::var("LARCH_OVERLAP_DEVICE")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(0);
    let dev = Device::open(ordinal).unwrap();
    let sh = match ordinal == CPU {
        true => Shapes {
            m: 32,
            k: 256,
            n: 256,
            rows: 16,
            cols: 512,
            pool: 2,
        },
        false => Shapes {
            m: 1024,
            k: 2048,
            n: 8192,
            rows: 16,
            cols: 32768,
            pool: 8,
        },
    };
    let s1 = Stream::new(&dev).unwrap();
    let s2 = Stream::new(&dev).unwrap();
    let mut bits = Bits(0x9e37_79b9);
    let x = up(&dev, &s1, &bits.halves(sh.m * sh.k));
    let w16 = up(&dev, &s1, &bits.halves(sh.n * sh.k));
    let v = up(&dev, &s1, &bits.halves(sh.rows * sh.k));
    let pool: Vec<Buffer> = (0..sh.pool)
        .map(|_| up(&dev, &s1, &q4k(&mut bits, sh.cols, sh.k)))
        .collect();
    let shared = std::env::var("LARCH_OVERLAP_SHARED").is_ok_and(|v| v == "1");
    let (c_len, o_len) = ((sh.m * sh.n * 2) as u64, (sh.rows * sh.cols * 2) as u64);
    let outs: Vec<Buffer> = match shared {
        true => vec![Buffer::alloc(&dev, c_len + o_len).unwrap()],
        false => vec![
            Buffer::alloc(&dev, c_len).unwrap(),
            Buffer::alloc(&dev, o_len).unwrap(),
        ],
    };
    let ats: (At, At) = match shared {
        true => ((&outs[0], 0, c_len), (&outs[0], c_len, o_len)),
        false => ((&outs[0], 0, c_len), (&outs[1], 0, o_len)),
    };
    s1.sync().unwrap();
    let t = f16_at;
    let work = Work {
        x: t((&x, 0, 0), &[sh.m as i64, sh.k as i64]),
        w16: t((&w16, 0, 0), &[sh.n as i64, sh.k as i64]),
        c: t(ats.0, &[sh.m as i64, sh.n as i64]),
        v: t((&v, 0, 0), &[sh.rows as i64, sh.k as i64]),
        pool: (pool.iter())
            .map(|b| Tensor::new(b, 0, Q4K, &[sh.cols as i64, sh.k as i64]).unwrap())
            .collect(),
        o: t(ats.1, &[sh.rows as i64, sh.cols as i64]),
    };
    let streams = (&s1, &s2);
    // Warm both up, then size each side to about 200 ms alone (the CPU's to one call a part).
    for _ in 0..2 {
        round(&work, streams, (2, 2 * sh.pool), 2);
    }
    let one_a = round(&work, streams, (8, 0), 8) / 8.0;
    let one_b = round(&work, streams, (0, 8 * sh.pool), 8) / (8 * sh.pool) as f64;
    let chunks = 16;
    let (a, b) = match ordinal == CPU {
        true => (chunks, chunks),
        false => (
            ((200.0 / one_a) as usize).max(chunks),
            ((200.0 / one_b) as usize).max(chunks),
        ),
    };
    println!(
        "larch_overlap_shape,gemm {}x{}x{} {a} calls ({one_a:.3} ms each),gemv {} rows x {}x{} Q4_K, \
         {} weights, {b} calls ({one_b:.3} ms each),outputs in one buffer {shared}",
        sh.m, sh.k, sh.n, sh.rows, sh.cols, sh.k, sh.pool
    );
    let alone = round(&work, streams, (a, 0), chunks);
    let a_bytes = outputs(&s1, ats).0;
    let alone_b = round(&work, streams, (0, b), chunks);
    let b_bytes = outputs(&s2, ats).1;
    let (mut ta, mut tb, mut tab) = (vec![alone], vec![alone_b], Vec::new());
    for r in 0..5 {
        let together = || {
            let ms = round(&work, streams, (a, b), chunks);
            let (cb, ob) = outputs(&s1, ats);
            assert!(cb == a_bytes, "the gemm's bytes changed beside the GEMV");
            assert!(ob == b_bytes, "the GEMV's bytes changed beside the gemm");
            ms
        };
        let (x, y, z) = match r % 2 {
            0 => {
                let z = together();
                let y = round(&work, streams, (0, b), chunks);
                let x = round(&work, streams, (a, 0), chunks);
                (x, y, z)
            }
            _ => {
                let x = round(&work, streams, (a, 0), chunks);
                let y = round(&work, streams, (0, b), chunks);
                (x, y, together())
            }
        };
        println!(
            "larch_overlap_round,{r},{x:.1},{y:.1},{z:.1},{:.3}",
            (x + y) / z
        );
        ta.push(x);
        tb.push(y);
        tab.push(z);
    }
    let (ma, mb, mab) = (median(ta), median(tb), median(tab));
    println!(
        "larch_overlap,{ma:.1},{mb:.1},{mab:.1},{:.3}",
        (ma + mb) / mab
    );
}
