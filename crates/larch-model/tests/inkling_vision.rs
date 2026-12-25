//! Inkling 2's image input on the CPU reference: a generated inkling2v projector against its graph
//! written out naively in f64 from llama.cpp's inkling2v.cpp (patches in raster order with the CLS row
//! first, the position grid resized bilinearly at half-pixel centres, ggml's normal rope on each half of
//! a head, the layer scales as multiplies, the exact GELU, the 2 x 2 merge's channel order without the
//! CLS row), the preprocessor's fit and padding against llama.cpp's, the chat's media split, and the
//! mmproj trust boundary.

use larch_kernels::{Buffer, CPU, DType, Device, KError, Stream, Tensor};
use larch_model::gguf::{Value, code};
use larch_model::inkling_vision::{
    InklingPixels, InklingVision, InklingVisionConfig, MAX_IMAGE_TOKENS, rope_order, split_media,
};
use larch_model::projector::ProjectorConfig;
use larch_model::tiny;
use larch_model::vision::Rgb;
use larch_records::LoadError;

const E: usize = tiny::INKLING_VIT as usize;
const HEADS: usize = tiny::INKLING_HEADS as usize;
const HD: usize = E / HEADS;
const LAYERS: usize = tiny::INKLING_VIT_LAYERS as usize;
const SIDE: usize = tiny::INKLING_POS_SIDE as usize;
const P: usize = tiny::INKLING_PATCH as usize;
const DM: usize = 32;
const EPS: f64 = 1e-5;

type Tiny = tiny::Projector;

/// `bytes` in a fresh temporary file, which lives as long as the path.
struct TempFile(std::path::PathBuf);

impl TempFile {
    fn new(bytes: &[u8]) -> TempFile {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("larch-inkling-v-{}-{n}.gguf", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        TempFile(p)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn load(bytes: &[u8], d_model: u32) -> Result<(Device, Stream, InklingVision), LoadError> {
    let f = TempFile::new(bytes);
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    let v = InklingVision::load(&f.0, &dev, &s, d_model)?;
    Ok((dev, s, v))
}

fn layernorm(x: &[f64], w: &[f32], b: &[f32]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    x.iter()
        .enumerate()
        .map(|(i, v)| (v - mean) / (var + EPS).sqrt() * f64::from(w[i]) + f64::from(b[i]))
        .collect()
}

/// `w` `[rows, cols]` (rows the output) times x, plus b when given.
fn linear(w: &[f32], b: Option<&[f32]>, x: &[f64]) -> Vec<f64> {
    let cols = x.len();
    (0..w.len() / cols)
        .map(|r| {
            b.map_or(0.0, |b| f64::from(b[r]))
                + (0..cols)
                    .map(|c| f64::from(w[r * cols + c]) * x[c])
                    .sum::<f64>()
        })
        .collect()
}

/// erf by its Taylor series (f64::erf is not stable on the pinned toolchain): within 1e-9 for
/// |x| <= 5, and 1 - erf(5) is under 2e-12.
fn erf(x: f64) -> f64 {
    if x.abs() > 5.0 {
        return x.signum();
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..200 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

fn gelu_erf(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

/// `v` rounded to f16 and back.
fn half(v: f32) -> f32 {
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    let e = v.abs().log2().floor().max(-14.0);
    let q = 2f32.powi(e as i32 - 10);
    (v / q).round_ties_even() * q
}

/// The position table resized to `gx` x `gy` in f64, row y · gx + x: bilinear at half-pixel centres
/// (output i at source (i + 1/2) SIDE / out - 1/2, clamped to the table).
fn grid_f64(pos: &[f32], gx: usize, gy: usize) -> Vec<Vec<f64>> {
    let at = |i: usize, out: usize| (i as f64 + 0.5) * SIDE as f64 / out as f64 - 0.5;
    let taps = |s: f64| {
        let f = s.floor() as i64;
        let (lo, hi) = (
            f.clamp(0, SIDE as i64 - 1),
            (f + 1).clamp(0, SIDE as i64 - 1),
        );
        (lo as usize, hi as usize, (s - lo as f64).clamp(0.0, 1.0))
    };
    let mut rows = Vec::new();
    for y in 0..gy {
        for x in 0..gx {
            let ((x0, x1, dx), (y0, y1, dy)) = (taps(at(x, gx)), taps(at(y, gy)));
            let v = |x: usize, y: usize, j: usize| f64::from(pos[(y * SIDE + x) * E + j]);
            rows.push(
                (0..E)
                    .map(|j| {
                        v(x0, y0, j) * (1.0 - dx) * (1.0 - dy)
                            + v(x1, y0, j) * dx * (1.0 - dy)
                            + v(x0, y1, j) * (1.0 - dx) * dy
                            + v(x1, y1, j) * dx * dy
                    })
                    .collect(),
            );
        }
    }
    rows
}

/// The projector on an image under the cap (so at its own size), as llama.cpp's graph reads: f64
/// throughout, with the pixels rounded to f16 as its im2col rounds them.
fn reference(t: &Tiny, img: &Rgb) -> Vec<Vec<f64>> {
    let cell = 2 * P;
    let (w, h) = (img.width as usize, img.height as usize);
    let (gx, gy) = (w.div_ceil(cell) * 2, h.div_ceil(cell) * 2);
    let n = gx * gy;
    // Padding is -1 before the normalization: (-1 - 127.5) / 127.5.
    let px = |x: usize, y: usize, ch: usize| {
        let v = match x < w && y < h {
            true => f32::from(img.data[(y * w + x) * 3 + ch]),
            false => -1.0,
        };
        f64::from(half((v - 127.5) / 127.5))
    };
    let grid = grid_f64(t.get("v.position_embd.weight"), gx, gy);
    let cls: Vec<f64> = (t.get("v.class_embd").iter())
        .zip(t.get("v.class_position_embd.weight"))
        .map(|(a, b)| f64::from(a + b))
        .collect();
    // Row 0 the CLS row; row 1 + i patch i in raster order: (i % gx, i / gx).
    let mut x: Vec<Vec<f64>> = std::iter::once(cls)
        .chain((0..n).map(|i| {
            let (cx, cy) = (i % gx, i / gx);
            let v: Vec<f64> = (0..3)
                .flat_map(|ch| (0..P).flat_map(move |ky| (0..P).map(move |kx| (ch, ky, kx))))
                .map(|(ch, ky, kx)| px(cx * P + kx, cy * P + ky, ch))
                .collect();
            let a = linear(t.get("v.patch_embd.weight"), None, &v);
            (0..E).map(|j| a[j] + grid[i][j]).collect()
        }))
        .collect();
    for r in x.iter_mut() {
        *r = layernorm(r, t.get("v.pre_ln.weight"), t.get("v.pre_ln.bias"));
    }
    // build_rope_2d: ggml's normal rope (pairs (2j, 2j + 1)) over each half of a head, n_dims half
    // the head, base 10000: the first half by x + 1, the second by y + 1, the CLS row by 0.
    let rope = |v: &[f64], row: usize| -> Vec<f64> {
        let (cx, cy) = match row {
            0 => (0.0, 0.0),
            r => (((r - 1) % gx + 1) as f64, ((r - 1) / gx + 1) as f64),
        };
        let mut o = v.to_vec();
        for hh in 0..HEADS {
            for (base, p) in [(hh * HD, cx), (hh * HD + HD / 2, cy)] {
                for j in 0..HD / 4 {
                    let theta = p * 10000f64.powf(-2.0 * j as f64 / (HD / 2) as f64);
                    let (a, c) = (v[base + 2 * j], v[base + 2 * j + 1]);
                    o[base + 2 * j] = a * theta.cos() - c * theta.sin();
                    o[base + 2 * j + 1] = a * theta.sin() + c * theta.cos();
                }
            }
        }
        o
    };
    let rows = n + 1;
    for l in 0..LAYERS {
        let w = |s: &str| t.get(&format!("v.blk.{l}.{s}"));
        let ln: Vec<Vec<f64>> = (x.iter())
            .map(|r| layernorm(r, w("ln1.weight"), w("ln1.bias")))
            .collect();
        let proj = |name: &str, r: usize| {
            linear(
                w(&format!("{name}.weight")),
                Some(w(&format!("{name}.bias"))),
                &ln[r],
            )
        };
        let q: Vec<_> = (0..rows).map(|r| rope(&proj("attn_q", r), r)).collect();
        let k: Vec<_> = (0..rows).map(|r| rope(&proj("attn_k", r), r)).collect();
        let v: Vec<_> = (0..rows).map(|r| proj("attn_v", r)).collect();
        for i in 0..rows {
            let mut a = vec![0.0; E];
            for hh in 0..HEADS {
                let r = hh * HD..(hh + 1) * HD;
                let s: Vec<f64> = (k.iter())
                    .map(|kr| {
                        (q[i][r.clone()].iter().zip(&kr[r.clone()]))
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            / (HD as f64).sqrt()
                    })
                    .collect();
                let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for j in r {
                    a[j] = (0..rows).map(|m| e[m] / z * v[m][j]).sum();
                }
            }
            let o = linear(w("attn_out.weight"), Some(w("attn_out.bias")), &a);
            for j in 0..E {
                x[i][j] += o[j] * f64::from(w("ls1.weight")[j]);
            }
        }
        for row in x.iter_mut() {
            let h = layernorm(row, w("ln2.weight"), w("ln2.bias"));
            let u: Vec<f64> = linear(w("ffn_up.weight"), Some(w("ffn_up.bias")), &h)
                .into_iter()
                .map(gelu_erf)
                .collect();
            let d = linear(w("ffn_down.weight"), Some(w("ffn_down.bias")), &u);
            for j in 0..E {
                row[j] += d[j] * f64::from(w("ls2.weight")[j]);
            }
        }
    }
    // The CLS row dropped; the merge: row (y / 2) (gx / 2) + x / 2, channel c + E (x % 2) + 2 E (y % 2).
    let mut merged = vec![vec![0.0; 4 * E]; n / 4];
    for (i, row) in x[1..].iter().enumerate() {
        let (cx, cy) = (i % gx, i / gx);
        let base = E * (cx % 2) + 2 * E * (cy % 2);
        merged[(cy / 2) * (gx / 2) + cx / 2][base..base + E].copy_from_slice(row);
    }
    (merged.iter())
        .map(|m| {
            let y: Vec<f64> = linear(t.get("mm.1.weight"), None, m)
                .into_iter()
                .map(gelu_erf)
                .collect();
            linear(t.get("mm.2.weight"), None, &y)
        })
        .collect()
}

/// An image with structure in every channel, so a wrong patch or channel order shows.
fn pattern(w: u32, h: u32) -> Rgb {
    let mut img = Rgb::filled(w, h, [0, 0, 0]);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let i = (y * w as usize + x) * 3;
            img.data[i] = (x * 7 + y * 3) as u8;
            img.data[i + 1] = (x * y % 251) as u8;
            img.data[i + 2] = 255u8.wrapping_sub((x * 2 + y) as u8);
        }
    }
    img
}

fn encode(v: &InklingVision, s: &Stream, dev: &Device, px: &InklingPixels) -> Vec<f32> {
    let rows = i64::from(px.tokens(v.config()));
    let buf = Buffer::alloc(dev, (rows * DM as i64 * 4) as u64).unwrap();
    let out = Tensor::new(&buf, 0, DType::F32, &[rows, DM as i64]).unwrap();
    v.encode(s, px, &out).unwrap();
    let mut host = vec![0f32; (rows * DM as i64) as usize];
    s.download(&buf, 0, &mut host).unwrap();
    host
}

#[test]
fn encoder_matches_the_graph_written_out() {
    let t = Tiny::inkling(DM as u32, 0x1417);
    let (dev, s, v) = load(&t.gguf(), DM as u32).unwrap();
    let c = *v.config();
    assert_eq!(
        (c.patch, c.merge, c.pos_side, c.max_pixels),
        (8, 2, 4, MAX_IMAGE_TOKENS * 256)
    );
    // The grid at the table's size (no resize), stretched across, both ways, and an image that is
    // not whole cells (padded right and down with -1).
    for (iw, ih) in [(32, 32), (48, 32), (16, 64), (40, 24)] {
        let img = pattern(iw, ih);
        assert_eq!(c.fit(iw, ih), (iw, ih));
        let px = InklingPixels::new(&img, &c);
        assert_eq!((px.gx, px.gy), (iw.div_ceil(16) * 2, ih.div_ceil(16) * 2));
        let got = encode(&v, &s, &dev, &px);
        let want = reference(&t, &img);
        assert_eq!(got.len(), want.len() * DM);
        for (r, w) in want.iter().enumerate() {
            let g = &got[r * DM..(r + 1) * DM];
            let dot: f64 = g.iter().zip(w).map(|(a, b)| f64::from(*a) * b).sum();
            let (ng, nw) = (
                g.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>().sqrt(),
                w.iter().map(|b| b * b).sum::<f64>().sqrt(),
            );
            let cos = dot / (ng * nw);
            let max = g
                .iter()
                .zip(w)
                .map(|(a, b)| (f64::from(*a) - b).abs())
                .fold(0.0, f64::max);
            // f16 activations at every linear input, the layer scales folded into f16 weights and the
            // pre LayerNorm's f16 rows, against f64: a wrong patch, channel, position row, rope pair or
            // CLS row would each move a row far past this (4 times the worst clean row's).
            assert!(
                cos > 0.9995 && max < 0.01 * nw / (DM as f64).sqrt(),
                "{iw}x{ih} row {r}: cos {cos}, max {max}"
            );
        }
    }
}

/// The layers' GELU and the merger's are the exact one, not its tanh approximation. On random weights
/// f16 rounding hides the difference, so every weight here is 0 but a path of the GELUs alone, read in
/// their negative tails, where the two differ by up to a tenth: each layer adds GELU(p) to every row, p
/// from -1 to -3 over the channels, and an output is GELU(8 x) of one channel.
#[test]
fn the_gelu_is_the_exact_one() {
    let mut t = Tiny::inkling(DM as u32, 0x1417);
    for (name, dims, v, _) in t.tensors.iter_mut() {
        let cols = dims[0] as usize;
        v.fill(0.0);
        match name.rsplit_once("blk.").map_or(&name[..], |(_, n)| &n[2..]) {
            "ffn_up.bias" => (0..E).for_each(|r| v[r] = -1.0 - r as f32 / 64.0),
            "ffn_down.weight" => (0..E).for_each(|r| v[r * cols + r] = 1.0),
            "ls2.weight" => v.fill(1.0),
            "mm.1.weight" => (0..E).for_each(|r| v[r * cols + r] = 8.0),
            "mm.2.weight" => (0..DM).for_each(|r| v[r * cols + r * E / DM] = 1.0),
            _ => {}
        }
    }
    let (dev, s, v) = load(&t.gguf(), DM as u32).unwrap();
    let img = pattern(16, 16);
    let got = encode(&v, &s, &dev, &InklingPixels::new(&img, v.config()));
    let want = reference(&t, &img).concat();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        // f16 rounding moves an output by up to 1.6e-3 of itself, the approximation in either place by
        // 3e-2 or more.
        let off = (f64::from(*g) / w - 1.0).abs();
        assert!(off < 5e-3, "output {i}: {g}, not {w}");
    }
}

/// An encode in slices of layers writes the rows the whole encode writes, bit for bit; a finish
/// before the last layer, or into the wrong shape, is refused.
#[test]
fn an_encode_in_slices_is_the_whole_encode() {
    let t = Tiny::inkling(DM as u32, 0x1417);
    let (dev, s, v) = load(&t.gguf(), DM as u32).unwrap();
    let c = *v.config();
    let px = InklingPixels::new(&pattern(48, 32), &c);
    let whole = encode(&v, &s, &dev, &px);
    let rows = i64::from(px.tokens(&c));
    let buf = Buffer::alloc(&dev, (rows * DM as i64 * 4) as u64).unwrap();
    let out = Tensor::new(&buf, 0, DType::F32, &[rows, DM as i64]).unwrap();
    for slice in [1, 2, 5] {
        let mut job = v.begin(&s, &px).unwrap();
        while !v.advance(&s, &mut job, slice).unwrap() {}
        assert_eq!(job.layers_done(), LAYERS as u32);
        v.finish(&s, job, &out).unwrap();
        let mut got = vec![0f32; whole.len()];
        s.download(&buf, 0, &mut got).unwrap();
        assert_eq!(got, whole, "slices of {slice}");
    }
    let mut early = v.begin(&s, &px).unwrap();
    v.advance(&s, &mut early, 1).unwrap();
    assert_eq!(v.finish(&s, early, &out), Err(KError::InvalidArg));
    let mut job = v.begin(&s, &px).unwrap();
    v.advance(&s, &mut job, u32::MAX).unwrap();
    let small = Tensor::new(&buf, 0, DType::F32, &[rows - 1, DM as i64]).unwrap();
    assert_eq!(v.finish(&s, job, &small), Err(KError::InvalidArg));
}

#[test]
fn a_bad_image_or_output_is_refused() {
    let t = Tiny::inkling(DM as u32, 7);
    let (dev, s, v) = load(&t.gguf(), DM as u32).unwrap();
    let c = *v.config();
    let px = InklingPixels::new(&pattern(32, 32), &c);
    let buf = Buffer::alloc(&dev, 64 * DM as u64 * 4).unwrap();
    let out = |rows: i64| Tensor::new(&buf, 0, DType::F32, &[rows, DM as i64]).unwrap();
    assert_eq!(v.encode(&s, &px, &out(3)), Err(KError::InvalidArg));
    let odd = InklingPixels {
        gx: 3,
        gy: 4,
        patches: px.patches[..12 * 192].to_vec(),
    };
    assert_eq!(v.encode(&s, &odd, &out(3)), Err(KError::InvalidArg));
    let short = InklingPixels {
        patches: px.patches[1..].to_vec(),
        ..px.clone()
    };
    assert_eq!(v.encode(&s, &short, &out(4)), Err(KError::InvalidArg));
    v.encode(&s, &px, &out(4)).unwrap();
}

/// Inkling 2 Mini's own geometry (its mmproj's header): 20-pixel patches, 40-pixel cells.
fn mini() -> InklingVisionConfig {
    InklingVisionConfig {
        patch: 20,
        merge: 2,
        n_embd: 1024,
        n_ff: 4096,
        n_head: 16,
        n_layer: 23,
        eps: 1e-5,
        proj_dim: 2304,
        mean: [0.5; 3],
        std: [0.5; 3],
        pos_side: 32,
        max_pixels: MAX_IMAGE_TOKENS * 1600,
    }
}

/// llama.cpp's inkling2v preprocessor: an image whose cells fit the cap keeps its size; one over it
/// goes through calc_size_preserved_ratio (round to cells, then floor after scaling by beta). The
/// sizes here are worked by hand from its f32 expressions.
#[test]
fn fit_is_llama_cpps() {
    let c = mini();
    // 1920 x 1080: 48 x 27 cells, 1,296 rows, no resize. A 30-pixel image pads to one cell.
    assert_eq!(c.fit(1920, 1080), (1920, 1080));
    assert_eq!(c.tokens_for(1920, 1080), 1296);
    assert_eq!((c.fit(30, 30), c.tokens_for(30, 30)), ((30, 30), 1));
    // 2,000 x 1,280 is 50 x 32 cells exactly: 1,600 rows, the cap, kept.
    assert_eq!(c.tokens_for(2000, 1280), 1600);
    // 4,000 x 3,000: beta = sqrt(12e6 / 2.56e6) = 2.165; 1,847.5 -> 1,840 and 1,385.6 -> 1,360.
    assert_eq!(c.fit(4000, 3000), (1840, 1360));
    assert_eq!(c.tokens_for(4000, 3000), 46 * 34);
    // 1,601 x 1,600 pads to 41 x 40 cells, over the cap, but rounds to 40 x 40: resized to 1,600².
    assert_eq!(c.fit(1601, 1600), (1600, 1600));
    assert_eq!(c.tokens_for(1601, 1600), 1600);
    assert_eq!(c.max_tokens(), 1600);
}

/// The pixels: a value is (v - 127.5) / 127.5 rounded to f16, padding (-1 - 127.5) / 127.5, and the
/// patches come in merge order (the 2 x 2 patches of each row together).
#[test]
fn pixels_pad_with_minus_one_in_merge_order() {
    let t = Tiny::inkling(DM as u32, 3);
    let g = larch_model::gguf::Gguf::read(std::io::Cursor::new(t.gguf()), t.gguf().len() as u64)
        .unwrap();
    let c = InklingVisionConfig::from_gguf(&g).unwrap();
    let img = pattern(24, 8);
    let px = InklingPixels::new(&img, &c);
    assert_eq!((px.gx, px.gy), (4, 2));
    let pl = c.patch_len() as usize;
    let at = |patch: usize, ch: usize, ky: usize, kx: usize| {
        f16_value(px.patches[patch * pl + ch * P * P + ky * P + kx])
    };
    let norm = |v: f32| half((v - 127.5) / 127.5);
    let pixel = |x: usize, y: usize, ch: usize| f32::from(img.data[(y * 24 + x) * 3 + ch]);
    // Padded to 32 x 16 (two cells by one), 4 x 2 patches in merge order: (0, 0), (1, 0), (0, 1),
    // (1, 1), then (2, 0), (3, 0), (2, 1), (3, 1). The image covers x < 24, y < 8.
    assert_eq!(at(1, 0, 3, 5), norm(pixel(13, 3, 0)));
    assert_eq!(at(2, 2, 0, 0), norm(-1.0));
    assert_eq!(at(4, 1, 7, 7), norm(pixel(23, 7, 1)));
    assert_eq!(at(5, 0, 0, 0), norm(-1.0));
}

/// An f16's exact value.
fn f16_value(h: u16) -> f32 {
    let (e, m) = (i32::from(h >> 10 & 31), f32::from(h & 1023));
    let v = match e {
        0 => m * 2f32.powi(-24),
        _ => (m + 1024.0) * 2f32.powi(e - 25),
    };
    if h & 0x8000 != 0 { -v } else { v }
}

/// The rope order sends ggml's normal pairs to the vision form's: pair (2j, 2j + 1) to (j, j + hd/2)
/// and (hd/2 + 2j, hd/2 + 2j + 1) to (hd/4 + j, hd/4 + j + hd/2); a permutation.
#[test]
fn rope_order_is_a_permutation_of_pairs() {
    let o = rope_order(64);
    let mut seen = o.clone();
    seen.sort();
    assert_eq!(seen, (0..64).collect::<Vec<_>>());
    for j in 0..16 {
        assert_eq!((o[j], o[j + 32]), (2 * j, 2 * j + 1));
        assert_eq!((o[16 + j], o[48 + j]), (32 + 2 * j, 33 + 2 * j));
    }
}

/// llama.cpp's inkling_split_media: an image in a text block gets a message block of its own, the
/// text either side keeps its own, and an empty text part is dropped.
#[test]
fn split_media_is_llama_cpps() {
    const M: &str = "<__media__>";
    let u = "<|message_user|>";
    let (t, e) = ("<|content_text|>", "<|end_message|>");
    let sys = "<|message_system|><|content_text|>Be brief.<|end_message|>";
    let cases = [
        (
            format!("{sys}{u}{t}{M}What is it?{e}"),
            format!("{sys}{u}{M}{e}{u}{t}What is it?{e}"),
        ),
        (
            format!("{u}{t}Look: {M}{e}"),
            format!("{u}{t}Look: {e}{u}{M}{e}"),
        ),
        (
            format!("{u}{t}{M}{M}Both?{e}"),
            format!("{u}{M}{e}{u}{M}{e}{u}{t}Both?{e}"),
        ),
        (
            format!("{u}{t}a{M}b{e}<|message_model|>{t}ok{e}"),
            format!("{u}{t}a{e}{u}{M}{e}{u}{t}b{e}<|message_model|>{t}ok{e}"),
        ),
        (
            format!("{sys}{u}{t}no image{e}"),
            format!("{sys}{u}{t}no image{e}"),
        ),
    ];
    for (input, want) in cases {
        assert_eq!(split_media(&input, M), want, "{input}");
    }
}

/// The header picks the projector: an inkling2v file is Inkling's, with its markers; the trust
/// boundary refuses a wrong type, a missing tensor, a mismatched width and an unsupported head.
#[test]
fn bad_projectors_are_load_errors() {
    let t = Tiny::inkling(DM as u32, 11);
    let read = |bytes: Vec<u8>| {
        larch_model::gguf::Gguf::read(std::io::Cursor::new(bytes.clone()), bytes.len() as u64)
            .unwrap()
    };
    let pc = ProjectorConfig::from_gguf(&read(t.gguf())).unwrap();
    assert!(matches!(pc, ProjectorConfig::Inkling(_)));
    assert_eq!(pc.markers(), ("<|content_image|>", ""));
    assert_eq!(pc.tokens_for(48, 32), 6);
    assert_eq!(pc.grid_for(48, 32), None);
    let with = |key: &str, v: Value| {
        let mut b = Tiny::inkling(DM as u32, 11);
        b.kv.retain(|e| e.0 != key);
        b.kv.push((key.into(), v));
        b.gguf()
    };
    assert_eq!(
        load(
            &with(
                "clip.vision.projector_type",
                Value::Str("qwen3vl_merger".into())
            ),
            32
        )
        .err(),
        Some(LoadError::UnsupportedArch)
    );
    assert_eq!(
        load(&with("clip.vision.attention.head_count", Value::U32(4)), 32).err(),
        Some(LoadError::BadGguf(code::KEY, 0))
    );
    assert_eq!(
        load(&t.gguf(), 64).err(),
        Some(LoadError::BadGguf(code::MISMATCH, 0))
    );
    let mut missing = Tiny::inkling(DM as u32, 11);
    missing.tensors.retain(|e| e.0 != "v.blk.1.ls2.weight");
    assert_eq!(
        load(&missing.gguf(), 32).err(),
        Some(LoadError::BadGguf(code::MISSING_TENSOR, 0))
    );
}
