//! Image input through Inkling 2's projector (`clip.vision.projector_type = inkling2v`, the mmproj
//! of Inkling 2 Mini), as llama.cpp's mtmd builds it at the oracle's tag (b12723:
//! tools/mtmd/models/inkling2v.cpp and the inkling2v preprocessor in mtmd-image.cpp):
//! - [`InklingPixels`]: the image at its own size (resized, bicubic with the aspect kept, only over
//!   the row cap), padded right and down to whole merge cells with -1 before the normalization, cut
//!   into patches in 2 x 2 merge order.
//! - [`InklingVision`]: the ViT on the device's ops. A CLS row, then the patches through the conv
//!   plus the learned position grid resized bilinearly (half-pixel centres) to the image's grid; the
//!   pre LayerNorm; per layer LayerNorm, q, k and v with biases, a 2D rope (x on each head's first
//!   half, y on its second, from 1; the CLS row at 0), non-causal attention over every row, out
//!   (times ls1), LayerNorm, up, the exact GELU, down (times ls2); the CLS row dropped; the merger (4
//!   patches into one row, fc, the exact GELU, fc): [`InklingVisionConfig::tokens_for`] f32 rows.
//!
//! The rope is ggml's normal (adjacent-pair) rope on each half of a head, where `rope_multi`'s
//! vision form pairs dim i with i + head_dim / 2. So q's and k's rows are permuted within each head
//! at load ([`rope_order`]): each pair lands where the vision form turns it, at the same frequency,
//! and q · k is unchanged because both move alike.

use std::borrow::Cow;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use larch_kernels::ops::{self, RopeMode, RopeParams};
use larch_kernels::{Buffer, DType, Device, KError, Stream, Tensor};
use larch_records::LoadError;

use crate::gguf::{Gguf, TensorInfo, Value, code};
use crate::qwen_vision::{EncodeJob, position_grid_with};
use crate::transformer::{backend, f16_bits, fit_err, flat};
use crate::vision::{Plan, Rgb, W, clip_eps, clip_three, clip_u32, merge_order, resize};

/// The most rows one image takes, as Qwen's ([`crate::qwen_vision::MAX_IMAGE_TOKENS`]): a 1920 x
/// 1080 screenshot (1,296 rows) at its own size. llama.cpp's limit is 4,096; the gate passes this
/// cap to llama.cpp (`--image-max-tokens`).
// ponytail: a fixed cap, as Qwen's; raise it if larger images read better and the encoder's
// scratch (about 100 MB at 1,600 rows) fits.
pub const MAX_IMAGE_TOKENS: u32 = 1600;

/// The text before an image's rows in a prompt (llama.cpp's mtmd for inkling2v); the image's
/// message block ends after them ([`split_media`]), so there is no text after.
pub const IMAGE_BEGIN: &str = "<|content_image|>";
/// See [`IMAGE_BEGIN`].
pub const IMAGE_END: &str = "";

/// The projector's geometry, from the mmproj GGUF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InklingVisionConfig {
    /// Patch side in pixels (20).
    pub patch: u32,
    /// Merge side (2): merge² patches make one row.
    pub merge: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_layer: u32,
    pub eps: f32,
    /// The projector's output width: the text model's d_model.
    pub proj_dim: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Side of the learned position grid in patches (image_size / patch: 32).
    pub pos_side: u32,
    /// The most pixels an image keeps before it is resized: [`MAX_IMAGE_TOKENS`] merge cells.
    pub max_pixels: u32,
}

impl InklingVisionConfig {
    /// Reads and range-checks the `clip.*` keys of an inkling2v projector. `UnsupportedArch` for
    /// another projector; `BadGguf(KEY, 0)` for a missing or out-of-range key.
    pub fn from_gguf(g: &Gguf) -> Result<InklingVisionConfig, LoadError> {
        let s = |k: &str| g.get(k).and_then(Value::as_str);
        // The file names its type under clip.vision (llama.cpp reads either key) and has no use_gelu.
        let kind = s("clip.vision.projector_type").or(s("clip.projector_type"));
        if s("general.architecture") != Some("clip")
            || kind != Some("inkling2v")
            || g.get("clip.has_vision_encoder") != Some(&Value::Bool(true))
        {
            return Err(LoadError::UnsupportedArch);
        }
        let u = |k: &str, lo: u64, hi: u64| clip_u32(g, k, lo, hi);
        let (image_size, patch) = (u("image_size", 1, 8192)?, u("patch_size", 1, 64)?);
        let merge = u("spatial_merge_size", 1, 8)?;
        let c = InklingVisionConfig {
            patch,
            merge,
            n_embd: u("embedding_length", 1, 8192)?,
            n_ff: u("feed_forward_length", 1, 65536)?,
            n_head: u("attention.head_count", 1, 256)?,
            n_layer: u("block_count", 1, 256)?,
            eps: clip_eps(g)?,
            proj_dim: u("projection_dim", 1, 65536)?,
            mean: clip_three(g, "image_mean")?,
            std: clip_three(g, "image_std")?,
            pos_side: image_size / patch,
            max_pixels: MAX_IMAGE_TOKENS * (patch * merge).pow(2),
        };
        // Whole patches; a 2 x 2 merge (the merger's input is four rows); a head width attn_full
        // takes, in quarters for the rope's two halves of pairs; stds that divide; a position grid
        // that resizes.
        let ok = image_size.is_multiple_of(patch)
            && c.merge == 2
            && c.n_embd.is_multiple_of(c.n_head)
            && matches!(c.n_embd / c.n_head, 64 | 72)
            && c.std.iter().all(|&v| v != 0.0)
            && (2..=128).contains(&c.pos_side);
        if !ok {
            return Err(LoadError::BadGguf(code::KEY, 0));
        }
        Ok(c)
    }

    /// Values per patch: 3 channels of patch².
    pub fn patch_len(&self) -> u32 {
        3 * self.patch * self.patch
    }

    /// The side of one row's merge cell in pixels (40).
    fn cell(&self) -> u32 {
        self.patch * self.merge
    }

    /// The most rows an image takes.
    pub fn max_tokens(&self) -> u32 {
        self.max_pixels / self.cell().pow(2)
    }

    /// The size the preprocessor resizes a `w` x `h` image to: its own, unless its padded area is
    /// over the cap; then llama.cpp's calc_size_preserved_ratio (each side the nearest multiple of
    /// the cell, then both scaled down to at most `max_pixels`), f32 as the reference.
    pub fn fit(&self, w: u32, h: u32) -> (u32, u32) {
        let a = self.cell();
        let up = |x: u32| u64::from(x.div_ceil(a) * a);
        if w == 0 || h == 0 || up(w) * up(h) <= u64::from(self.max_pixels) {
            return (w, h);
        }
        let (f, (wf, hf)) = (a as f32, (w as f32, h as f32));
        let by = |x: f32, op: fn(f32) -> f32| (op(x / f) as i64 * i64::from(a)).max(i64::from(a));
        let (mut wb, mut hb) = (by(wf, f32::round), by(hf, f32::round));
        if wb * hb > i64::from(self.max_pixels) {
            let beta = (hf * wf / self.max_pixels as f32).sqrt();
            hb = by(hf / beta, f32::floor);
            wb = by(wf / beta, f32::floor);
        }
        (wb as u32, hb as u32)
    }

    /// Patches across and down for a `w` x `h` image: its [`Self::fit`] size padded to whole cells.
    pub fn grid_for(&self, w: u32, h: u32) -> (u32, u32) {
        let (w, h) = self.fit(w, h);
        let a = self.cell();
        (w.div_ceil(a) * self.merge, h.div_ceil(a) * self.merge)
    }

    /// Embedding rows of a `w` x `h` image.
    pub fn tokens_for(&self, w: u32, h: u32) -> u32 {
        let (gx, gy) = self.grid_for(w, h);
        gx * gy / (self.merge * self.merge)
    }
}

/// An image cut into the encoder's input: f16 patch rows in merge order (the merge² patches of one
/// output row together), so the merger's concatenation is a reshape.
#[derive(Clone, Debug, PartialEq)]
pub struct InklingPixels {
    /// Patches across and down, each a multiple of the merge side.
    pub gx: u32,
    pub gy: u32,
    /// f16 bits, `[gx * gy, 3 * patch²]`.
    pub patches: Vec<u16>,
}

impl InklingPixels {
    /// `img` as llama.cpp's inkling2v preprocessor makes it: resized to [`InklingVisionConfig::fit`]
    /// (bicubic, only over the cap), its pixels at the top left of whole cells whose rest is -1, all
    /// normalized ((v - 255 mean) / (255 std) in f32) and cut into patches. A patch is
    /// c · p² + ky · p + kx, rounded to f16 (im2col's).
    pub fn new(img: &Rgb, c: &InklingVisionConfig) -> InklingPixels {
        let (w, h) = c.fit(img.width, img.height);
        let r = match (w, h) == (img.width, img.height) {
            true => Cow::Borrowed(img),
            false => Cow::Owned(resize(img, w, h)),
        };
        let (p, m, a) = (c.patch as usize, c.merge as usize, c.cell());
        let (pw, ph) = ((w.div_ceil(a) * a) as usize, (h.div_ceil(a) * a) as usize);
        let (gx, gy) = (pw / p, ph / p);
        let planes: [Vec<f32>; 3] = std::array::from_fn(|ch| {
            let norm = |v: f32| (v - c.mean[ch] * 255.0) / (c.std[ch] * 255.0);
            (0..pw * ph)
                .map(|i| {
                    let (x, y) = (i % pw, i / pw);
                    match x < w as usize && y < h as usize {
                        true => norm(f32::from(r.data[(y * w as usize + x) * 3 + ch])),
                        false => norm(-1.0),
                    }
                })
                .collect()
        });
        let mut patches = Vec::with_capacity(gx * gy * c.patch_len() as usize);
        for (px, py) in merge_order(gx, gy, m) {
            for plane in &planes {
                for ky in 0..p {
                    let row = &plane[(py * p + ky) * pw + px * p..][..p];
                    patches.extend(row.iter().map(|&v| f16_bits(v)));
                }
            }
        }
        InklingPixels {
            gx: gx as u32,
            gy: gy as u32,
            patches,
        }
    }

    /// Embedding rows of the image.
    pub fn tokens(&self, c: &InklingVisionConfig) -> u32 {
        self.gx * self.gy / (c.merge * c.merge)
    }
}

/// `rendered` with each image mark in a `<|content_text|>` block moved into a message block of its
/// own, as llama.cpp's inkling_split_media does (common/parsers/inkling.cpp): `<header><|content_
/// text|>a{mark}b<|end_message|>` becomes `<header><|content_text|>a<|end_message|><header>{mark}
/// <|end_message|><header><|content_text|>b<|end_message|>`, an empty text part dropped. Marks
/// outside such a block are left where they are.
pub fn split_media(rendered: &str, mark: &str) -> String {
    const TEXT: &str = "<|content_text|>";
    const END: &str = "<|end_message|>";
    let mut out = String::with_capacity(rendered.len() + 64);
    let mut rest = rendered;
    while let Some(t) = rest.find(TEXT) {
        let body = &rest[t + TEXT.len()..];
        let (Some(e), Some(h)) = (body.find(END), rest[..t].rfind("<|message_")) else {
            break;
        };
        let content = &body[..e];
        if !content.contains(mark) {
            out.push_str(&rest[..t + TEXT.len() + e]);
            rest = &body[e..];
            continue;
        }
        let header = &rest[h..t];
        out.push_str(&rest[..t]);
        let chunks = content.split(mark).enumerate().flat_map(|(i, text)| {
            let media = (i > 0).then_some(None);
            media
                .into_iter()
                .chain((!text.is_empty()).then_some(Some(text)))
        });
        for (i, chunk) in chunks.enumerate() {
            if i > 0 {
                out.push_str(END);
                out.push_str(header);
            }
            match chunk {
                Some(text) => {
                    out.push_str(TEXT);
                    out.push_str(text);
                }
                None => out.push_str(mark),
            }
        }
        rest = &body[e..];
    }
    out.push_str(rest);
    out
}

/// Row order within a head of `hd` for the rope: permuted row n holds the file's row
/// `rope_order(hd)[n]`. The normal rope turns pairs (2j, 2j + 1) by x and (hd/2 + 2j, hd/2 + 2j + 1)
/// by y, at frequency j; the vision form turns (i, i + hd/2), i < hd/4 by its first position and
/// the rest by its second, each from frequency 0.
pub fn rope_order(hd: usize) -> Vec<usize> {
    let (half, q) = (hd / 2, hd / 4);
    let mut o = vec![0; hd];
    for j in 0..q {
        o[j] = 2 * j;
        o[j + half] = 2 * j + 1;
        o[q + j] = half + 2 * j;
        o[q + j + half] = half + 2 * j + 1;
    }
    o
}

/// One encoder layer: LayerNorm, the fused q, k, v (rows q, k, v; q and k in [`rope_order`]), out
/// (scaled by ls1), LayerNorm, up, down (scaled by ls2).
struct ILayer {
    ln1: (W, W),
    qkv: (W, W),
    o: (W, W),
    ln2: (W, W),
    up: (W, W),
    down: (W, W),
}

/// The encoder and merger on a device, with scratch for the largest image.
pub struct InklingVision {
    cfg: InklingVisionConfig,
    weights: Buffer,
    patch: W,
    /// The CLS row (class_embd + class_position_embd) and the learned position grid, f32 `[pos_side²,
    /// n_embd]`, on the host.
    cls: Vec<f32>,
    pos: Vec<f32>,
    pre_ln: (W, W),
    layers: Vec<ILayer>,
    mm1: (W, Option<W>),
    mm2: (W, Option<W>),
    /// mm.1's output width.
    mm_mid: i64,
    sc: Scratch,
}

/// The scratch for up to [`InklingVisionConfig::max_tokens`] rows: the residual (f32) and the
/// LayerNorm output (f16) of every patch and the CLS row; `work` holds each phase's buffers in turn
/// (the patches, then q k v and the attention output `slot` bytes apart, then the FFN's middle,
/// then the merger's), each phase's last reader before the next phase's first writer.
struct Scratch {
    x: Buffer,
    h: Buffer,
    work: Buffer,
    slot: u64,
    /// i32 `[rows, 4]`: each row's (x, y, x, y) from 1, the CLS row's 0, the rope's positions.
    rope: Buffer,
    /// i32 `0..rows`: the identity the pre LayerNorm's rows and an image's rows are gathered through.
    ids: Buffer,
}

impl InklingVision {
    /// Loads the projector at `path` onto `dev` for a text model of width `d_model`. Every key, tensor
    /// name, dtype and shape is checked; `BadGguf(MISMATCH, 0)` when its output is not `d_model` wide,
    /// `Backend(Unsupported)` on a device without the exact GELU or the f16 rounding (CUDA and HIP so
    /// far), so the engine loads the model alone rather than fail its first image.
    pub fn load(
        path: &Path,
        dev: &Device,
        s: &Stream,
        d_model: u32,
    ) -> Result<InklingVision, LoadError> {
        let file = File::open(path).map_err(|_| LoadError::Io)?;
        let len = file.metadata().map_err(|_| LoadError::Io)?.len();
        let g = Gguf::read(BufReader::new(&file), len)?;
        let cfg = InklingVisionConfig::from_gguf(&g)?;
        if cfg.proj_dim != d_model {
            return Err(LoadError::BadGguf(code::MISMATCH, 0));
        }
        let (e, f, pl) = (
            i64::from(cfg.n_embd),
            i64::from(cfg.n_ff),
            i64::from(cfg.patch_len()),
        );
        let mm_in = e * i64::from(cfg.merge * cfg.merge);
        let mm_mid = g
            .tensor("mm.1.weight")
            .and_then(|t| t.dims.get(1).copied())
            .filter(|&d| (1..=65536).contains(&d))
            .ok_or(LoadError::BadGguf(code::MISSING_TENSOR, 0))? as i64;
        let mut plan = Plan {
            g: &g,
            file: &file,
            bytes: 0,
            uploads: Vec::new(),
        };
        let [pd, ed, fd, side] = [cfg.patch, cfg.n_embd, cfg.n_ff, cfg.pos_side];
        let patch = plan.mat("v.patch_embd.weight", e, pl, &[pd, pd, 3, ed], None)?;
        let class = plan.host_f32("v.class_embd", &[ed])?;
        let class_pos = plan.host_f32("v.class_position_embd.weight", &[ed])?;
        let cls = class.iter().zip(&class_pos).map(|(a, b)| a + b).collect();
        let pos = plan.host_f32("v.position_embd.weight", &[ed, side * side])?;
        let norm = |plan: &mut Plan, name: &str| {
            Ok::<_, LoadError>((
                plan.vec(&format!("{name}.weight"), e, None)?,
                plan.vec(&format!("{name}.bias"), e, None)?,
            ))
        };
        let pre_ln = norm(&mut plan, "v.pre_ln")?;
        // q, k and v into one [3e, e] matrix and one [3e] bias, written after the plan's uploads
        // (q's and k's rows in rope order).
        let order = rope_order((cfg.n_embd / cfg.n_head) as usize);
        let mut fused: Vec<(u64, TensorInfo, usize, bool)> = Vec::new();
        let mut layers = Vec::new();
        for l in 0..cfg.n_layer {
            let b = |t: &str| format!("v.blk.{l}.{t}");
            let ls1: std::sync::Arc<[f32]> = plan.host_f32(&b("ls1.weight"), &[ed])?.into();
            let ls2: std::sync::Arc<[f32]> = plan.host_f32(&b("ls2.weight"), &[ed])?.into();
            let qkv = (
                plan.alloc(DType::F16, 3 * e, e),
                plan.alloc(DType::F32, 3 * e, 0),
            );
            for (i, name) in ["attn_q", "attn_k", "attn_v"].into_iter().enumerate() {
                let i = i as u64;
                let (we, eb) = (e as u64 * e as u64 * 2, e as u64 * 4);
                let w = plan.find(&b(&format!("{name}.weight")), &[ed, ed], DType::F16)?;
                let bias = plan.find(&b(&format!("{name}.bias")), &[ed], DType::F32)?;
                fused.push((qkv.0.at + i * we, w, e as usize * 2, i < 2));
                fused.push((qkv.1.at + i * eb, bias, 4, i < 2));
            }
            let mut lin = |name: &str, rows: i64, cols: i64, dims: &[u32], ls: Option<_>| {
                Ok::<_, LoadError>((
                    plan.mat(&b(&format!("{name}.weight")), rows, cols, dims, ls.clone())?,
                    plan.vec(&b(&format!("{name}.bias")), rows, ls)?,
                ))
            };
            let o = lin("attn_out", e, e, &[ed, ed], Some(ls1))?;
            let up = lin("ffn_up", f, e, &[ed, fd], None)?;
            let down = lin("ffn_down", e, f, &[fd, ed], Some(ls2))?;
            let (ln1, ln2) = (norm(&mut plan, &b("ln1"))?, norm(&mut plan, &b("ln2"))?);
            layers.push(ILayer {
                ln1,
                qkv,
                o,
                ln2,
                up,
                down,
            });
        }
        // The merger's biases are optional in llama.cpp; this file has none.
        let fc = |plan: &mut Plan, name: &str, rows: i64, cols: i64| {
            let w = plan.mat(
                &format!("{name}.weight"),
                rows,
                cols,
                &[cols as u32, rows as u32],
                None,
            )?;
            let b = match g.tensor(&format!("{name}.bias")) {
                Some(_) => Some(plan.vec(&format!("{name}.bias"), rows, None)?),
                None => None,
            };
            Ok::<_, LoadError>((w, b))
        };
        let mm1 = fc(&mut plan, "mm.1", mm_mid, mm_in)?;
        let mm2 = fc(&mut plan, "mm.2", i64::from(d_model), mm_mid)?;
        let weights = plan.upload(dev, s)?;
        for (at, info, row, permute) in &fused {
            let bytes = plan.read(info)?;
            let bytes = match permute {
                true => permute_rows(&bytes, *row, &order),
                false => bytes,
            };
            s.upload(&weights, *at, &bytes).map_err(backend)?;
        }
        let need = Scratch::sizes(&cfg, mm_mid).0.iter().sum();
        let sc = Scratch::alloc(dev, s, &cfg, mm_mid).map_err(|e| fit_err(dev, need, e))?;
        // The two entries a GPU backend may lack, tried once on the scratch.
        let one = Tensor::new(&sc.x, 0, DType::F32, &[1, e]).map_err(backend)?;
        let half = Tensor::new(&sc.h, 0, DType::F16, &[1, e]).map_err(backend)?;
        ops::to_f16(s, &one, &half)
            .and_then(|()| ops::gelu_erf(s, &half, &half))
            .map_err(backend)?;
        s.sync().map_err(backend)?;
        Ok(InklingVision {
            cfg,
            weights,
            patch,
            cls,
            pos,
            pre_ln,
            layers,
            mm1,
            mm2,
            mm_mid,
            sc,
        })
    }

    /// The projector's geometry.
    pub fn config(&self) -> &InklingVisionConfig {
        &self.cfg
    }

    /// The i32 identity `0..n` on the device, for gathering `n` rows of an image's embeddings
    /// (`n` at most [`InklingVisionConfig::max_tokens`]).
    pub fn ids(&self, n: u32) -> Result<Tensor<'_>, KError> {
        Tensor::new(&self.sc.ids, 0, DType::I32, &[i64::from(n)])
    }

    /// Encodes `px` into `out`, f32 `[px.tokens(), proj_dim]`, the whole image in one pass on `s`.
    pub fn encode(&self, s: &Stream, px: &InklingPixels, out: &Tensor) -> Result<(), KError> {
        self.check_out(px.gx, px.gy, out)?;
        let mut job = self.begin(s, px)?;
        self.advance(s, &mut job, u32::MAX)?;
        self.finish(s, job, out)
    }

    fn check_out(&self, gx: u32, gy: u32, out: &Tensor) -> Result<(), KError> {
        let rows = i64::from(gx) * i64::from(gy) / i64::from(self.cfg.merge * self.cfg.merge);
        match out.dtype() == DType::F32 && out.shape() == [rows, i64::from(self.cfg.proj_dim)] {
            true => Ok(()),
            false => Err(KError::InvalidArg),
        }
    }

    /// Starts encoding `px`: the CLS row, its patches through the conv onto their position rows,
    /// the pre LayerNorm. [`Self::advance`] then runs its layers, and [`Self::finish`] writes its
    /// rows. The scratch holds one image: any other encode before this one finishes clobbers it.
    pub fn begin(&self, s: &Stream, px: &InklingPixels) -> Result<EncodeJob, KError> {
        let c = &self.cfg;
        let m = c.merge;
        let (gx, gy) = (px.gx, px.gy);
        let n = i64::from(gx) * i64::from(gy);
        let pl = i64::from(c.patch_len());
        if n == 0
            || !gx.is_multiple_of(m)
            || !gy.is_multiple_of(m)
            || n / i64::from(m * m) > i64::from(c.max_tokens())
            || px.patches.len() as i64 != n * pl
        {
            return Err(KError::InvalidArg);
        }
        let (sc, ew) = (&self.sc, c.n_embd as usize);
        let w = |w: W| w.t(&self.weights);
        let t = self.tensors(n + 1)?;
        // Row 0 the CLS row, then each patch's position row in merge order: the conv lands on them
        // (beta 1), llama.cpp's sum of the conv and the resized grid, the CLS row in front.
        let grid = position_grid_with(
            &self.pos,
            c.pos_side as usize,
            ew,
            gx as usize,
            gy as usize,
            false,
        );
        let order: Vec<(usize, usize)> =
            merge_order(gx as usize, gy as usize, m as usize).collect();
        let mut rows = self.cls.clone();
        rows.extend((order.iter()).flat_map(|&(x, y)| &grid[(y * gx as usize + x) * ew..][..ew]));
        s.upload(&sc.x, 0, &rows)?;
        let at: Vec<i32> = [0; 4]
            .into_iter()
            .chain(order.iter().flat_map(|&(x, y)| {
                let (x, y) = (x as i32 + 1, y as i32 + 1);
                [x, y, x, y]
            }))
            .collect();
        s.upload(&sc.rope, 0, &at)?;
        s.upload(&sc.work, 0, &px.patches)?;
        let pxt = Tensor::new(&sc.work, 0, DType::F16, &[n, pl])?;
        ops::gemm(s, &pxt, &w(self.patch)?, None, &t.x.rows(1, n)?, 1.0, 1.0)?;
        // The pre LayerNorm is the residual from here: its f16 rows widened back (exactly) to f32.
        // shortcut: llama.cpp keeps this residual f32, so every row starts one f16 rounding (about
        // 2^-11 relative) from it; the gate passes with it (worst row cos 0.997914, bound 0.996709).
        // Revisit with an f32-out layernorm, an ABI entry, if a larger image or another inkling2v
        // file moves the encoder's cosine toward the bound.
        let (lw, lb) = self.pre_ln;
        ops::layernorm(s, &t.x, &w(lw)?, Some(&w(lb)?), c.eps, &t.h)?;
        let ids = Tensor::new(&sc.ids, 0, DType::I32, &[n + 1])?;
        ops::embed(s, &t.h, &ids, &t.x)?;
        Ok(EncodeJob { gx, gy, layer: 0 })
    }

    /// Runs up to `layers` more of `job`'s encoder layers; whether all have run.
    pub fn advance(&self, s: &Stream, job: &mut EncodeJob, layers: u32) -> Result<bool, KError> {
        let c = &self.cfg;
        let n = i64::from(job.gx) * i64::from(job.gy) + 1;
        let w = |w: W| w.t(&self.weights);
        let t = self.tensors(n)?;
        let hd = i64::from(c.n_embd / c.n_head);
        // ggml_rope_ext twice as inkling2v.cpp's build_rope_2d calls it (normal pairs, n_dims
        // head_dim / 2 on each half, base 10000, no YaRN), as one vision-form rope_multi over the
        // rope-ordered rows: sections of head_dim / 4, positions (x, y, x, y).
        let rope = RopeParams {
            n_dims: (hd / 2) as u32,
            neox: true,
            n_ctx_orig: 32768,
            freq_base: 10_000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            freq_factors: None,
        };
        let sections = [(hd / 4) as u32; 4];
        let scale = 1.0 / (hd as f32).sqrt();
        let end = (job.layer as usize)
            .saturating_add(layers as usize)
            .min(self.layers.len());
        for l in &self.layers[job.layer as usize..end] {
            ops::layernorm(s, &t.x, &w(l.ln1.0)?, Some(&w(l.ln1.1)?), c.eps, &t.h)?;
            ops::gemm(s, &t.h, &w(l.qkv.0)?, Some(&w(l.qkv.1)?), &t.qkv, 1.0, 0.0)?;
            ops::rope_multi(s, &t.qk, &t.pos, &rope, sections, RopeMode::Vision)?;
            ops::attn_full(s, &t.q, &t.k, &t.v, n as u32, scale, &t.attn)?;
            let attn = flat(&t.attn)?;
            ops::gemm(s, &attn, &w(l.o.0)?, Some(&w(l.o.1)?), &t.x, 1.0, 1.0)?;
            ops::layernorm(s, &t.x, &w(l.ln2.0)?, Some(&w(l.ln2.1)?), c.eps, &t.h)?;
            ops::gemm(s, &t.h, &w(l.up.0)?, Some(&w(l.up.1)?), &t.u, 1.0, 0.0)?;
            ops::gelu_erf(s, &t.u, &t.u)?;
            ops::gemm(s, &t.u, &w(l.down.0)?, Some(&w(l.down.1)?), &t.x, 1.0, 1.0)?;
        }
        job.layer = end as u32;
        Ok(job.layer as usize == self.layers.len())
    }

    /// The merger of `job`, every layer run, into `out`, f32 `[rows, proj_dim]`: the patch rows
    /// (the CLS row dropped) rounded to f16, four to a row, fc, the exact GELU, fc.
    pub fn finish(&self, s: &Stream, job: EncodeJob, out: &Tensor) -> Result<(), KError> {
        if job.layer as usize != self.layers.len() {
            return Err(KError::InvalidArg);
        }
        self.check_out(job.gx, job.gy, out)?;
        let c = &self.cfg;
        let (m, e) = (c.merge, i64::from(c.n_embd));
        let n = i64::from(job.gx) * i64::from(job.gy);
        let tokens = n / i64::from(m * m);
        let w = |w: W| w.t(&self.weights);
        let wo = |w: Option<W>| w.map(|w| w.t(&self.weights)).transpose();
        let t = self.tensors(n + 1)?;
        let patches = t.h.rows(0, n)?;
        ops::to_f16(s, &t.x.rows(1, n)?, &patches)?;
        let merged = patches.reshape(&[tokens, e * i64::from(m * m)])?;
        let mid = Tensor::new(&self.sc.work, 0, DType::F16, &[tokens, self.mm_mid])?;
        let (w1, b1) = self.mm1;
        ops::gemm(s, &merged, &w(w1)?, wo(b1)?.as_ref(), &mid, 1.0, 0.0)?;
        ops::gelu_erf(s, &mid, &mid)?;
        let (w2, b2) = self.mm2;
        ops::gemm(s, &mid, &w(w2)?, wo(b2)?.as_ref(), out, 1.0, 0.0)?;
        Ok(())
    }

    /// The scratch as `n` rows' activations (the CLS row and the patches).
    fn tensors(&self, n: i64) -> Result<Acts<'_>, KError> {
        let (sc, c) = (&self.sc, &self.cfg);
        let (e, f) = (i64::from(c.n_embd), i64::from(c.n_ff));
        let nh = i64::from(c.n_head);
        let qkv = Tensor::new(&sc.work, 0, DType::F16, &[n, 3 * e])?;
        let part = |i: i64, w: i64, heads: i64| qkv.cols(i * e, w)?.heads(heads);
        Ok(Acts {
            x: Tensor::new(&sc.x, 0, DType::F32, &[n, e])?,
            h: Tensor::new(&sc.h, 0, DType::F16, &[n, e])?,
            qk: part(0, 2 * e, 2 * nh)?,
            q: part(0, e, nh)?,
            k: part(1, e, nh)?,
            v: part(2, e, nh)?,
            qkv,
            attn: Tensor::new(&sc.work, 3 * sc.slot, DType::F16, &[n, nh, e / nh])?,
            u: Tensor::new(&sc.work, 0, DType::F16, &[n, f])?,
            pos: Tensor::new(&sc.rope, 0, DType::I32, &[n, 4])?,
        })
    }
}

/// `bytes`, rows of `row` bytes, with each run of `order.len()` rows permuted: row n of a run takes
/// the run's row `order[n]`.
fn permute_rows(bytes: &[u8], row: usize, order: &[usize]) -> Vec<u8> {
    let run = row * order.len();
    let mut out = Vec::with_capacity(bytes.len());
    for chunk in bytes.chunks_exact(run) {
        for &o in order {
            out.extend_from_slice(&chunk[o * row..][..row]);
        }
    }
    out
}

/// One image's activations in the scratch (see [`Scratch`]).
struct Acts<'a> {
    x: Tensor<'a>,
    h: Tensor<'a>,
    /// f16 `[n, 3 e]`, the QKV gemm's output; `qk`, `q`, `k` and `v` are views of its rows.
    qkv: Tensor<'a>,
    qk: Tensor<'a>,
    q: Tensor<'a>,
    k: Tensor<'a>,
    v: Tensor<'a>,
    attn: Tensor<'a>,
    u: Tensor<'a>,
    pos: Tensor<'a>,
}

impl Scratch {
    /// The bytes of x, h, work, rope and ids, and work's attention slot, for the largest image (its
    /// patches and the CLS row) and a merger of `mm_mid` wide.
    fn sizes(c: &InklingVisionConfig, mm_mid: i64) -> ([u64; 5], u64) {
        let tokens = u64::from(c.max_tokens());
        let n = tokens * u64::from(c.merge * c.merge) + 1;
        let (e, f) = (u64::from(c.n_embd), u64::from(c.n_ff));
        let slot = (n * e * 2).next_multiple_of(256);
        let work = (n * u64::from(c.patch_len()) * 2)
            .max(4 * slot)
            .max(n * f * 2)
            .max(tokens * mm_mid as u64 * 2);
        ([n * e * 4, n * e * 2, work, n * 4 * 4, n * 4], slot)
    }

    fn alloc(
        dev: &Device,
        s: &Stream,
        c: &InklingVisionConfig,
        mm_mid: i64,
    ) -> Result<Scratch, KError> {
        let ([x, h, work, rope, ids], slot) = Self::sizes(c, mm_mid);
        let a = |bytes: u64| Buffer::alloc(dev, bytes);
        let sc = Scratch {
            x: a(x)?,
            h: a(h)?,
            work: a(work)?,
            slot,
            rope: a(rope)?,
            ids: a(ids)?,
        };
        let n = (ids / 4) as i32;
        s.upload(&sc.ids, 0, &(0..n).collect::<Vec<_>>())?;
        Ok(sc)
    }
}
