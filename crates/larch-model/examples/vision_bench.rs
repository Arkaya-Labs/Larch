//! Times a whole-image encoder alone (no text model), Qwen 3.5's or Inkling 2's by the projector's
//! header: host prep (resize, patches) and the device encode (ViT + merger), per image size, warm,
//! median of N. With LARCH_METAL_PROFILE=1 the Metal backend also prints each kernel's GPU time at
//! exit.
//!   cargo run --release -p larch-model --example vision_bench -- <mmproj.gguf> <d_model> \
//!       [device: 0] [reps: 5] [sizes: 640x480,1280x720,max]
//! `max` is the largest image the cap allows (MAX_IMAGE_TOKENS rows). d_model is the text model's
//! width (0.8B 1024, 2B 2048, 35B-A3B 2048, Inkling 2 Mini 2304).

use std::path::Path;
use std::time::Instant;

use larch_kernels::{Buffer, DType, Device, Stream, Tensor};
use larch_model::projector::{ImagePixels, Projector, ProjectorConfig};
use larch_model::vision::Rgb;

fn pattern(w: u32, h: u32) -> Rgb {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.extend([
                (x * 7 + y) as u8,
                (y * 5 + x / 3) as u8,
                ((x ^ y) * 3) as u8,
            ]);
        }
    }
    Rgb {
        width: w,
        height: h,
        data,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(
        a.len() >= 3,
        "usage: vision_bench <mmproj.gguf> <d_model> [device] [reps] [sizes]"
    );
    let d_model: u32 = a[2].parse().unwrap();
    let device: i32 = a.get(3).map_or(0, |d| d.parse().unwrap());
    let reps: usize = a.get(4).map_or(5, |n| n.parse().unwrap());
    let sizes = a.get(5).map_or("640x480,1280x720,max", |s| s.as_str());
    let dev = Device::open(device).unwrap();
    let s = Stream::new(&dev).unwrap();
    let t = Instant::now();
    let v = Projector::load(Path::new(&a[1]), &dev, &s, d_model).unwrap();
    let c = v.config();
    let (layers, width, ff, heads) = match c {
        ProjectorConfig::Qwen(q) => (q.n_layer, q.n_embd, q.n_ff, q.n_head),
        ProjectorConfig::Inkling(q) => (q.n_layer, q.n_embd, q.n_ff, q.n_head),
        ProjectorConfig::InternVl(_) => {
            panic!("InternVL encodes in tiles: not a whole-image encoder")
        }
    };
    println!(
        "loaded in {:.2} s: {layers} layers, width {width}, ff {ff}, heads {heads}, cap {} rows",
        t.elapsed().as_secs_f64(),
        c.max_unit_rows()
    );
    let out = Buffer::alloc(&dev, u64::from(c.max_unit_rows()) * u64::from(d_model) * 4).unwrap();
    println!("size,resized,patches,rows,prep_ms,encode_ms_median,encode_ms_min");
    for size in sizes.split(',') {
        let (w, h) = match size {
            // A 16:9 image past the cap: smart resize brings it to the cap.
            "max" => (3840, 2160),
            _ => {
                let (w, h) = size.split_once('x').expect("WxH");
                (w.parse().unwrap(), h.parse().unwrap())
            }
        };
        let img = pattern(w, h);
        let t = Instant::now();
        let px = c.cut(&img);
        let prep = t.elapsed().as_secs_f64() * 1e3;
        let rows = px.unit_rows(&c);
        let o = Tensor::new(&out, 0, DType::F32, &[i64::from(rows), i64::from(d_model)]).unwrap();
        let mut times = Vec::new();
        for i in 0..reps + 2 {
            s.sync().unwrap();
            let t = Instant::now();
            v.encode_unit(&s, &px, 0, &o).unwrap();
            s.sync().unwrap();
            if i >= 2 {
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let min = times.iter().cloned().fold(f64::INFINITY, f64::min);
        let ((fw, fh), patches) = match (&c, &px) {
            (ProjectorConfig::Qwen(q), ImagePixels::Qwen(p)) => (q.fit(w, h), p.gx * p.gy),
            (ProjectorConfig::Inkling(q), ImagePixels::Inkling(p)) => (q.fit(w, h), p.gx * p.gy),
            _ => unreachable!("a whole-image projector cuts its own pixels"),
        };
        println!(
            "{size},{fw}x{fh},{patches},{rows},{prep:.1},{:.1},{min:.1}",
            median(times)
        );
    }
}
