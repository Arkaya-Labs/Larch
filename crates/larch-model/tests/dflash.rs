//! The DFlash drafter on the CPU reference against the NumPy reference of z-lab's model_mlx.py
//! (`tests/dflash/gen.py`, which writes both fixtures): three rounds on one sequence, with an
//! observe past one op's 16 rows, a short block and a cache cut back.

use std::path::Path;

use larch_kernels::{Buffer, CPU, DType, Device, Stream, Tensor};
use larch_model::gguf::{Gguf, Value};
use larch_model::{DflashDrafter, tiny};
use larch_records::LoadError;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");

#[test]
fn drafter_matches_the_reference() {
    let (drafter, ..) = rounds("dflash", 64);
    assert_eq!(
        (drafter.target_layers(), drafter.block()),
        (&[1, 3, 5][..], 16)
    );
}

/// DFlash2 against the NumPy reference of Splash's draft (gen.py): its convs, a block whose rows
/// see each other, the ring of its window wrapped and cut back, and the selector's guesses wherever
/// the reference's best candidate leads by more than the logits' tolerance.
#[test]
fn dflash2_matches_the_reference() {
    let (drafter, cache) = rounds("dflash2", 1024);
    assert_eq!(drafter.block(), 8);
    // A ring of the 20-token window, not the 1024 positions asked for.
    assert!(cache.len() > drafter.shape().cache_positions(1024));
}

/// Runs fixture `name`'s rounds on a cache for `positions`, checking each against the reference.
fn rounds(name: &str, positions: u32) -> (DflashDrafter, larch_model::DraftCache) {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    let path = Path::new(DATA).join(format!("{name}-tiny.gguf"));
    let drafter = DflashDrafter::load(&path, &dev, &s).unwrap();

    let bytes = std::fs::read(Path::new(DATA).join(format!("{name}-case.gguf"))).unwrap();
    let g = Gguf::parse(&bytes).unwrap();
    let int = |k: &str| g.get(k).and_then(Value::as_u64).unwrap() as u32;
    // Each case tensor in a buffer of its own.
    let bufs: Vec<(String, Buffer, DType, Vec<i64>)> = g
        .tensors
        .iter()
        .map(|t| {
            let at = (g.data_offset + t.offset) as usize;
            let b = Buffer::alloc(&dev, t.bytes).unwrap();
            s.upload(&b, 0, &bytes[at..at + t.bytes as usize]).unwrap();
            let dt = larch_model::gguf::dtype(t.ggml_type).unwrap();
            (t.name.clone(), b, dt, t.shape())
        })
        .collect();
    let tensor = |name: &str| {
        let (_, b, dt, shape) = bufs.iter().find(|e| e.0 == name).unwrap();
        Tensor::new(b, 0, *dt, shape).unwrap()
    };
    let f32s = |name: &str| -> Option<Vec<f32>> {
        let t = g.tensor(name)?;
        let at = (g.data_offset + t.offset) as usize;
        Some(
            bytes[at..at + t.bytes as usize]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
        )
    };
    let (embed, head) = (tensor("token_embd.weight"), tensor("output.weight"));
    let vocab = head.shape()[0] as usize;

    let mut cache = drafter.cache(&dev, &s, positions).unwrap();
    for i in 0..int("case.rounds") {
        let key = |k: &str| int(&format!("case.{i}.{k}"));
        cache.truncate(key("truncate"));
        drafter
            .observe(
                &s,
                &mut cache,
                &tensor(&format!("taps.{i}")),
                key("first")..key("end"),
            )
            .unwrap();
        let n = key("guesses");
        let (ids, conf) = drafter
            .propose(&s, &cache, &embed, &head, key("anchor"), &[], n)
            .unwrap();
        // A chance for each guess, of its own candidate's softmax.
        assert_eq!(conf.len(), ids.len(), "{name} round {i}");
        assert!(
            conf.iter().all(|&p| p > 0.0 && p <= 1.0),
            "{name} round {i}: {conf:?}"
        );
        let got = drafter.last_logits(&s, n).unwrap();
        // Under LARCH_DRAFT_ASKED_ROWS=1 a DFlash2 round of fewer guesses than its block holds
        // runs its anchor and guesses only: the reference's block of those rows (gen.py).
        let short = asked_rows() && g.tensor(&format!("short.{i}")).is_some();
        let (logits, guesses, margins) = match short {
            true => ("short", "short_guesses", "short_margins"),
            false => ("logits", "guesses", "margins"),
        };
        let want = f32s(&format!("{logits}.{i}")).unwrap();
        // f16 activations against f64: 0.5 % of the logits' spread, and the guess wherever the
        // reference's top two are further apart than that.
        let spread = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let tol = 0.005 * spread;
        let worst = got
            .iter()
            .zip(&want)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst <= tol,
            "{name} round {i}: logits off by {worst}, spread {spread}"
        );
        match (
            f32s(&format!("{guesses}.{i}")),
            f32s(&format!("{margins}.{i}")),
        ) {
            // The selector: each guess follows the one before, so only up to the first near tie.
            (Some(guesses), Some(margins)) => {
                let sure = margins.iter().take_while(|&&m| m > 2.0 * tol).count();
                let want: Vec<u32> = guesses[..sure].iter().map(|&g| g as u32).collect();
                assert_eq!(ids[..sure], want, "{name} round {i}");
                assert_eq!(ids.len(), n as usize);
            }
            _ => {
                for (r, row) in want.chunks(vocab).enumerate() {
                    let mut order: Vec<usize> = (0..vocab).collect();
                    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                    if row[order[0]] - row[order[1]] > 2.0 * tol {
                        assert_eq!(ids[r], order[0] as u32, "round {i} guess {r}");
                    }
                }
            }
        }
        println!(
            "{name} round {i} ({logits}): worst {worst:.4} of spread {spread:.2}, guesses {ids:?}"
        );
    }
    (drafter, cache)
}

/// LARCH_DRAFT_ASKED_ROWS, read as the drafter reads it: a DFlash2 ask runs its anchor and the
/// guesses it asks for, not its whole block. On by default on a Mac, off elsewhere; =0 turns it
/// off, any other value on.
fn asked_rows() -> bool {
    std::env::var("LARCH_DRAFT_ASKED_ROWS").map_or(cfg!(target_os = "macos"), |v| v != "0")
}

/// A ring cut back past its K and V ring's own reach (a chat's next turn past the last turn's
/// answer) rebuilds the window from its context rows: the next proposal's logits are the ones it
/// had at that length before the cut, with fc's f32 rows in the ring or the normed f16 ones, on
/// f16 or q8_0 K and V pages, after a proposal and after an earlier cut too. The normed f16 rows
/// propose what the f32 ones do, bit for bit, and so do a drafter's wide passes
/// ([`DflashDrafter::set_observe_wide`]: 128 rows a pass, not 16).
#[test]
fn a_ring_cut_past_its_reach_rebuilds_the_window() {
    for kv in [DType::F16, DType::Q8_0] {
        let f32_rows = ring_cut_past_its_reach(false, kv, false);
        let f16_rows = ring_cut_past_its_reach(true, kv, false);
        assert_eq!(f16_rows, f32_rows, "{kv:?} pages: the f16 ring's proposal");
        for ring16 in [false, true] {
            let wide = ring_cut_past_its_reach(ring16, kv, true);
            assert_eq!(
                wide, f32_rows,
                "{kv:?} pages, f16 ring {ring16}: wide passes"
            );
        }
    }
}

/// A drafter of the tiny DFlash2 fixture: its activations for one block, observing in passes of
/// ROWS, or for 8 blocks (128 rows) observing in wide passes.
fn tiny_dflash2(dev: &Device, s: &Stream, wide: bool) -> DflashDrafter {
    let path = Path::new(DATA).join("dflash2-tiny.gguf");
    let mut d = match wide {
        true => DflashDrafter::load_for(&path, dev, s, 8),
        false => DflashDrafter::load(&path, dev, s),
    }
    .unwrap();
    d.set_observe_wide(wide);
    d
}

/// The logits the uncut cache proposes.
fn ring_cut_past_its_reach(ring16: bool, kv: DType, wide: bool) -> Vec<f32> {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    let mut drafter = tiny_dflash2(&dev, &s, wide);
    drafter.set_ring_f16(ring16);
    drafter.set_kv_dtype(kv);
    assert_eq!(drafter.shape().kv_dtype(), kv);
    // q8_0 pages: 34 bytes for each 32 values in place of 64.
    let mut f16 = drafter.shape().clone();
    f16.set_kv_dtype(DType::F16);
    let (per, f16_per) = (
        drafter.shape().cache_bytes_per_position(),
        f16.cache_bytes_per_position(),
    );
    match kv {
        DType::Q8_0 => assert_eq!(per * 64, f16_per * 34),
        _ => assert_eq!(per, f16_per),
    }
    let drafter = drafter;
    let bytes = std::fs::read(Path::new(DATA).join("dflash2-case.gguf")).unwrap();
    let g = Gguf::parse(&bytes).unwrap();
    let load = |name: &str| {
        let t = g.tensor(name).unwrap();
        let at = (g.data_offset + t.offset) as usize;
        let b = Buffer::alloc(&dev, t.bytes).unwrap();
        s.upload(&b, 0, &bytes[at..at + t.bytes as usize]).unwrap();
        (b, larch_model::gguf::dtype(t.ggml_type).unwrap(), t.shape())
    };
    let ((tb, tdt, ts), (eb, edt, es), (hb, hdt, hs)) = (
        load("taps.0"),
        load("token_embd.weight"),
        load("output.weight"),
    );
    let taps = Tensor::new(&tb, 0, tdt, &ts).unwrap();
    let (embed, head) = (
        Tensor::new(&eb, 0, edt, &es).unwrap(),
        Tensor::new(&hb, 0, hdt, &hs).unwrap(),
    );
    let n = (ts[0] / drafter.target_layers().len() as i64) as u32;
    let feed = |c: &mut larch_model::DraftCache, times: u32| {
        for _ in 0..times {
            drafter.observe(&s, c, &taps, 0..n).unwrap();
        }
    };
    let logits = |c: &larch_model::DraftCache| {
        drafter.propose(&s, c, &embed, &head, 1, &[], 3).unwrap();
        drafter.last_logits(&s, 3).unwrap()
    };
    // Past the window (20) and the ring's reach (44 positions of its 96).
    let base = 64u32.div_ceil(n);
    let mut a = drafter.cache(&dev, &s, 1024).unwrap();
    feed(&mut a, base);
    let want = logits(&a);
    // A cut that took some of the window's slots, and one that took them all.
    for cut in [50, 120] {
        let mut b = drafter.cache(&dev, &s, 1024).unwrap();
        feed(&mut b, base + u32::div_ceil(cut, n));
        b.truncate(base * n);
        assert_eq!(b.len(), base * n, "the cut of {cut} keeps its positions");
        drafter.observe(&s, &mut b, &taps, 0..0).unwrap();
        assert_eq!(
            logits(&b),
            want,
            "cut {cut}, f16 ring {ring16}, {kv:?} pages, wide {wide}"
        );
    }
    // A cut right after a proposal, whose block took slots past the length, and two cuts in a row
    // with fewer rows between them than the first took off: later rows took slots of the window
    // that the cache's length alone does not show.
    let to = |c: &mut larch_model::DraftCache, len: u32| {
        let rows: Vec<u32> = (c.len()..len).map(|p| p % n).collect();
        drafter.observe_rows(&s, c, &taps, &rows).unwrap();
    };
    for (first, second) in [(0, 80), (40, 40), (100, 60)] {
        let mut b = drafter.cache(&dev, &s, 1024).unwrap();
        to(&mut b, base * n + first + second);
        if first > 0 {
            b.truncate(base * n + second - 1);
            to(&mut b, base * n + second);
        }
        logits(&b);
        b.truncate(base * n);
        assert_eq!(b.len(), base * n, "cuts of {first} and {second}");
        to(&mut b, base * n);
        assert_eq!(logits(&b), want, "cuts of {first} and {second}");
    }
    // Past the context rows too, it forgets every position, as before, and `keeps` says from where:
    // rows the cut positions took stay gone after a cut that kept its own, and in a save of it.
    let mut c = drafter.cache(&dev, &s, 1024).unwrap();
    feed(&mut c, base + 2000u32.div_ceil(n));
    let least = (1..c.len()).find(|&len| c.keeps(len)).unwrap();
    c.truncate(least);
    assert_eq!(c.len(), least);
    let mut b = drafter.cache(&dev, &s, 1024).unwrap();
    b.restore(&s, c.save(&s).unwrap().unwrap()).unwrap();
    for mut c in [b, c] {
        assert!(c.keeps(least) && !c.keeps(least - 1) && !c.keeps(base * n));
        c.truncate(base * n);
        assert_eq!(c.len(), 0);
    }
    want
}

/// A ring's context saved off its seat and restored into a cache that held another chat's
/// positions proposes as the cache it came from did, before and after a cut back (a next turn's),
/// past the window and the ring's reach alike; a cache with nothing observed has nothing to save.
/// The same with the normed f16 rows in the ring, in half the bytes, on q8_0 K and V pages, and
/// with a restore's whole K and V ring rebuilt in one wide pass ([`DflashDrafter::set_observe_wide`]).
#[test]
fn a_saved_ring_comes_back_in_another_cache() {
    for kv in [DType::F16, DType::Q8_0] {
        for ring16 in [false, true] {
            for wide in [false, true] {
                saved_ring_comes_back(ring16, kv, wide);
            }
        }
    }
}

fn saved_ring_comes_back(ring16: bool, kv: DType, wide: bool) {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    let mut drafter = tiny_dflash2(&dev, &s, wide);
    drafter.set_ring_f16(ring16);
    drafter.set_kv_dtype(kv);
    let drafter = drafter;
    let bytes = std::fs::read(Path::new(DATA).join("dflash2-case.gguf")).unwrap();
    let g = Gguf::parse(&bytes).unwrap();
    let load = |name: &str| {
        let t = g.tensor(name).unwrap();
        let at = (g.data_offset + t.offset) as usize;
        let b = Buffer::alloc(&dev, t.bytes).unwrap();
        s.upload(&b, 0, &bytes[at..at + t.bytes as usize]).unwrap();
        (b, larch_model::gguf::dtype(t.ggml_type).unwrap(), t.shape())
    };
    let ((tb, tdt, ts), (eb, edt, es), (hb, hdt, hs)) = (
        load("taps.0"),
        load("token_embd.weight"),
        load("output.weight"),
    );
    let taps = Tensor::new(&tb, 0, tdt, &ts).unwrap();
    let (embed, head) = (
        Tensor::new(&eb, 0, edt, &es).unwrap(),
        Tensor::new(&hb, 0, hdt, &hs).unwrap(),
    );
    let n = (ts[0] / drafter.target_layers().len() as i64) as u32;
    let feed = |c: &mut larch_model::DraftCache, times: u32| {
        for _ in 0..times {
            drafter.observe(&s, c, &taps, 0..n).unwrap();
        }
    };
    // Another chat's context: the taps' rows shifted by one, so its K and V at a position differ.
    let feed_other = |c: &mut larch_model::DraftCache, times: u32| {
        for _ in 0..times {
            drafter.observe(&s, c, &taps, 1..n).unwrap();
        }
    };
    let logits = |c: &larch_model::DraftCache| {
        drafter.propose(&s, c, &embed, &head, 1, &[], 3).unwrap();
        drafter.last_logits(&s, 3).unwrap()
    };
    let empty = drafter.cache(&dev, &s, 1024).unwrap();
    let shape = drafter.shape();
    assert_eq!(empty.context_bytes(), shape.context_bytes_for(ring16));
    assert_eq!(
        2 * shape.context_bytes_for(true),
        shape.context_bytes_for(false)
    );
    assert!(empty.save(&s).unwrap().is_none());
    let into = Buffer::alloc(&dev, empty.context_bytes().max(4)).unwrap();
    assert!(empty.save_into(&s, into).unwrap().is_err());
    // Within the K and V ring (96 positions), and wrapped past it.
    for rounds in [64u32.div_ceil(n), 200u32.div_ceil(n)] {
        let mut a = drafter.cache(&dev, &s, 1024).unwrap();
        feed(&mut a, rounds);
        let len = a.len();
        assert_eq!(
            a.save(&s).unwrap().expect("a ring with positions").len(),
            len
        );
        let want = logits(&a);
        // The same cut on the cache it came from: within the ring's reach (44) and past it.
        let cuts: Vec<_> = [10, 50]
            .map(|cut| {
                let mut c = drafter.cache(&dev, &s, 1024).unwrap();
                feed(&mut c, rounds);
                c.truncate(len - cut);
                drafter.observe(&s, &mut c, &taps, 0..0).unwrap();
                (cut, logits(&c))
            })
            .into();
        // A host save, or a device one ([`DraftCache::save_into`]) that a restore takes by
        // reference, handing back the ring it replaced.
        let save = |device: bool| match device {
            false => a.save(&s).unwrap().expect("a ring with positions"),
            true => {
                let into = Buffer::alloc(&dev, a.context_bytes()).unwrap();
                let saved = a.save_into(&s, into).unwrap().ok().expect("a ring");
                assert_eq!(saved.bytes(), a.context_bytes());
                saved
            }
        };
        let restored = |other: u32, device: bool| {
            let mut b = drafter.cache(&dev, &s, 1024).unwrap();
            feed_other(&mut b, other);
            assert_ne!(
                logits(&b),
                want,
                "another chat's context proposes differently"
            );
            let freed = b.restore(&s, save(device)).unwrap();
            assert_eq!(freed.is_some(), device);
            assert_eq!(b.len(), len);
            b
        };
        // Over another chat's longer and shorter context.
        for (other, device) in [rounds + 5, 1]
            .into_iter()
            .flat_map(|o| [(o, false), (o, true)])
        {
            let mut b = restored(other, device);
            drafter.observe(&s, &mut b, &taps, 0..0).unwrap();
            assert_eq!(
                logits(&b),
                want,
                "{rounds} rounds over {other} ({device}), f16 ring {ring16}, {kv:?} pages, wide {wide}"
            );
            for (cut, want) in &cuts {
                let mut b = restored(other, device);
                b.truncate(len - cut);
                drafter.observe(&s, &mut b, &taps, 0..0).unwrap();
                assert_eq!(
                    &logits(&b),
                    want,
                    "{rounds} rounds over {other} ({device}), cut {cut}, f16 ring {ring16}, {kv:?}, wide {wide}"
                );
            }
        }
        // A cache with no ring, or a buffer not a ring's bytes, gives the buffer back.
        let wrong = Buffer::alloc(&dev, a.context_bytes() + 4).unwrap();
        assert!(a.save_into(&s, wrong).unwrap().is_err());
    }
}

/// A mask token past the vocabulary is refused at load, whatever its width: `propose` feeds it to
/// `embed`, which does not check ids on the device.
#[test]
fn a_mask_token_past_the_vocabulary_is_refused() {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    let path = std::env::temp_dir().join(format!("larch-mask-{}.gguf", std::process::id()));
    let load = |mask| {
        std::fs::write(&path, tiny::dflash_gguf_with(7, "mask_token_id", mask)).unwrap();
        DflashDrafter::load(&path, &dev, &s)
    };
    assert!(load(Value::U32(tiny::VOCAB - 1)).is_ok());
    for bad in [
        Value::U32(tiny::VOCAB),
        Value::U64(1 << 63),
        Value::U64(u64::MAX),
    ] {
        assert!(matches!(load(bad), Err(LoadError::BadGguf(..))));
    }
    std::fs::remove_file(&path).unwrap();
}

/// A drafter that cannot run its first pass is refused at load, where the target can still load
/// without it, not at a request's first guess: the CPU runs every weight format, so a norm that is
/// not a number stands in for the format a GPU lacks. So is a header whose epsilon or rope base no
/// pass can use.
#[test]
fn a_drafter_that_cannot_run_is_refused_at_load() {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    let path = std::env::temp_dir().join(format!("larch-first-{}.gguf", std::process::id()));
    let load = |bytes: &[u8]| {
        std::fs::write(&path, bytes).unwrap();
        DflashDrafter::load(&path, &dev, &s)
    };
    for good in [tiny::dflash_gguf(7), tiny::dflash2_gguf(7)] {
        assert!(load(&good).is_ok());
        // One read by the observe, one by the propose.
        for name in ["hidden_norm.weight", "output_norm.weight"] {
            let g = Gguf::parse(&good).unwrap();
            let at = (g.data_offset + g.tensor(name).unwrap().offset) as usize;
            let mut bad = good.clone();
            bad[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(matches!(load(&bad), Err(LoadError::Backend(_))), "{name}");
        }
    }
    for key in ["attention.layer_norm_rms_epsilon", "rope.freq_base"] {
        for v in [f32::NAN, f32::INFINITY, 0.0, -1.0] {
            let bad = tiny::dflash_gguf_with(7, key, Value::F32(v));
            assert!(
                matches!(load(&bad), Err(LoadError::BadGguf(..))),
                "{key} {v}"
            );
        }
    }
    std::fs::remove_file(&path).unwrap();
}

/// Window lists the drafter cannot run are refused at load: mixed windows, a list of the wrong
/// length or type, and a window whose table would not fit a cache.
#[test]
fn unsupported_sliding_windows_are_refused() {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    let path = std::env::temp_dir().join(format!("larch-window-{}.gguf", std::process::id()));
    let load = |windows| {
        std::fs::write(
            &path,
            tiny::dflash_gguf_with(7, "attention.sliding_window", windows),
        )
        .unwrap();
        DflashDrafter::load(&path, &dev, &s)
    };
    let arr = |w: &[u32]| Value::Arr(w.iter().map(|&w| Value::U32(w)).collect());
    assert!(load(arr(&[24, 0])).is_ok());
    assert!(load(arr(&[0, 0])).is_ok());
    for bad in [
        arr(&[24, 32]),
        arr(&[24]),
        arr(&[24, 0, 0]),
        Value::U32(24),
        arr(&[(1 << 31) - 1, 0]),
    ] {
        assert!(matches!(load(bad), Err(LoadError::BadGguf(..))));
    }
    std::fs::remove_file(&path).unwrap();
}

/// The converter's `--quant q4_k` drafter (gen.py's dflash2-q4k.gguf): its Q4_K matrices, beside
/// the Q8_0 ones whose rows are not whole Q4_K blocks, load and propose on the CPU backend.
#[test]
fn a_q4_k_drafter_proposes() {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    let path = Path::new(DATA).join("dflash2-q4k.gguf");
    let g = Gguf::parse(&std::fs::read(&path).unwrap()).unwrap();
    let ty = |n: &str| larch_model::gguf::dtype(g.tensor(n).unwrap().ggml_type).unwrap();
    assert_eq!(
        (ty("blk.0.attn_q.weight"), ty("blk.0.attn_output.weight")),
        (DType::Q4K, DType::Q8_0)
    );
    let drafter = DflashDrafter::load(&path, &dev, &s).unwrap();
    let (vocab, d) = (128, 256);
    // One Q8_0 table as both embedding and head: scales of 2^-7 (f16 0x2000), patterned values.
    let table: Vec<u8> = (0..vocab * d / 32)
        .flat_map(|b| {
            [0, 0x20]
                .into_iter()
                .chain((0..32).map(move |j| (b * 31 + j * 57) as u8))
        })
        .collect();
    let buf = Buffer::alloc(&dev, table.len() as u64).unwrap();
    s.upload(&buf, 0, &table).unwrap();
    let embed = Tensor::new(&buf, 0, DType::Q8_0, &[vocab, d]).unwrap();
    let taps: Vec<f32> = (0..4 * d).map(|i| (i % 7) as f32 - 3.0).collect();
    let tbuf = Buffer::alloc(&dev, 4 * taps.len() as u64).unwrap();
    s.upload(&tbuf, 0, &taps).unwrap();
    let taps = Tensor::new(&tbuf, 0, DType::F32, &[4, d]).unwrap();

    let mut cache = drafter.cache(&dev, &s, 64).unwrap();
    drafter.observe(&s, &mut cache, &taps, 0..4).unwrap();
    let (ids, conf) = drafter
        .propose(&s, &cache, &embed, &embed, 5, &[], 7)
        .unwrap();
    assert_eq!((ids.len(), conf.len()), (7, 7));
    assert!(conf.iter().all(|&p| p > 0.0 && p <= 1.0), "{conf:?}");
    assert!(ids.iter().all(|&t| t < vocab as u32));
    let logits = drafter.last_logits(&s, 7).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()) && logits.iter().any(|&v| v != 0.0));
}

/// One pass for several sequences gives each the guesses and chances it gets alone, bit for bit on
/// the CPU, which computes each row on its own: DFlash and DFlash2 (its window's ring, its convs
/// and selector), caches of different lengths, anchors and guess counts, caches in one store (one
/// attention call for every ask) and of their own. Past the rows its load made room for, a pass is
/// refused.
#[test]
fn a_batched_proposal_is_each_ones_own() {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    for name in ["dflash", "dflash2"] {
        let path = Path::new(DATA).join(format!("{name}-tiny.gguf"));
        let one = DflashDrafter::load(&path, &dev, &s).unwrap();
        let many = DflashDrafter::load_for(&path, &dev, &s, 3).unwrap();
        let bytes = std::fs::read(Path::new(DATA).join(format!("{name}-case.gguf"))).unwrap();
        let g = Gguf::parse(&bytes).unwrap();
        let load = |name: &str| {
            let t = g.tensor(name).unwrap();
            let at = (g.data_offset + t.offset) as usize;
            let b = Buffer::alloc(&dev, t.bytes).unwrap();
            s.upload(&b, 0, &bytes[at..at + t.bytes as usize]).unwrap();
            (b, larch_model::gguf::dtype(t.ggml_type).unwrap(), t.shape())
        };
        let ((tb, tdt, ts), (eb, edt, es), (hb, hdt, hs)) = (
            load("taps.0"),
            load("token_embd.weight"),
            load("output.weight"),
        );
        let taps = Tensor::new(&tb, 0, tdt, &ts).unwrap();
        let embed = Tensor::new(&eb, 0, edt, &es).unwrap();
        let head = Tensor::new(&hb, 0, hdt, &hs).unwrap();
        let rows = (ts[0] / one.target_layers().len() as i64) as u32;
        // Three sequences fed the taps 1, 2 and 5 times, on each drafter: caches of their own on
        // the one-block load, one store of three (one attention call for all) on the larger.
        let caches = |d: &DflashDrafter, store: bool| -> Vec<larch_model::DraftCache> {
            let mut cs = match store {
                true => d.caches(&dev, &s, 256, 3).unwrap(),
                false => (0..3).map(|_| d.cache(&dev, &s, 256).unwrap()).collect(),
            };
            for (c, times) in cs.iter_mut().zip([1, 2, 5]) {
                for _ in 0..times {
                    d.observe(&s, c, &taps, 0..rows).unwrap();
                }
            }
            cs
        };
        let (alone, together) = (caches(&one, false), caches(&many, true));
        let block = one.block();
        let wants = [(1, block - 1), (5, 3), (9, 2)];
        let ask = |c, (anchor, n): (u32, u32)| larch_model::Ask {
            cache: c,
            anchor,
            before: &[],
            n,
        };
        let want: Vec<_> = (alone.iter().zip(wants))
            .map(|(c, w)| {
                let a = ask(c, w);
                one.propose(&s, a.cache, &embed, &head, a.anchor, a.before, a.n)
                    .unwrap()
            })
            .collect();
        let asks: Vec<_> = (together.iter().zip(wants))
            .map(|(c, w)| ask(c, w))
            .collect();
        let got = many.propose_many(&s, &embed, &head, &asks).unwrap();
        assert_eq!(got, want, "{name}");
        // One at a time on the larger load too, and past its rows in more passes: on the load
        // for one block, and one full block more than three blocks of 16 rows hold.
        let first = many.propose_many(&s, &embed, &head, &asks[..1]).unwrap();
        assert_eq!(first[..], want[..1], "{name}");
        let asks_alone: Vec<_> = (alone.iter().zip(wants)).map(|(c, w)| ask(c, w)).collect();
        let passes = one.propose_many(&s, &embed, &head, &asks_alone).unwrap();
        assert_eq!(passes, want, "{name}");
        // Asks of the same count, fewer guesses than a block holds: under LARCH_DRAFT_ASKED_ROWS a
        // DFlash2 pass's conv takes their 4-row blocks in one call, as each ask's alone.
        let each: Vec<_> = (alone.iter().zip([1, 5, 9]))
            .map(|(c, anchor)| one.propose(&s, c, &embed, &head, anchor, &[], 3).unwrap())
            .collect();
        let short: Vec<_> = (together.iter().zip([1, 5, 9]))
            .map(|(c, anchor)| ask(c, (anchor, 3)))
            .collect();
        let got = many.propose_many(&s, &embed, &head, &short);
        assert_eq!(got.unwrap(), each, "{name}");
        let (full, own) = (
            ask(&together[2], (1, block - 1)),
            ask(&alone[2], (1, block - 1)),
        );
        let its = one.propose_many(&s, &embed, &head, &[own]).unwrap();
        let most = (3 * 16 / block) as usize;
        let got = many.propose_many(&s, &embed, &head, &vec![full; most + 1]);
        assert_eq!(got.unwrap(), vec![its[0].clone(); most + 1], "{name}");
        assert!(
            many.propose_many(&s, &embed, &head, &[])
                .unwrap()
                .is_empty()
        );
    }
}

/// Several caches observed in one pass ([`DflashDrafter::observe_caches`]) each end as observing
/// it alone leaves it, bit for bit on the CPU: consecutive and skipping rows, caches of different
/// lengths, and passes whose 16 rows mix caches, or a drafter's wide passes of all their rows
/// ([`DflashDrafter::set_observe_wide`]). A cache named twice is refused before any runs.
#[test]
fn caches_observed_together_match_each_alone() {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    for name in ["dflash", "dflash2"] {
        let path = Path::new(DATA).join(format!("{name}-tiny.gguf"));
        let mut d = DflashDrafter::load(&path, &dev, &s).unwrap();
        d.set_observe_wide(false);
        let d = d;
        let mut w = DflashDrafter::load_for(&path, &dev, &s, 8).unwrap();
        w.set_observe_wide(true);
        let w = w;
        let bytes = std::fs::read(Path::new(DATA).join(format!("{name}-case.gguf"))).unwrap();
        let g = Gguf::parse(&bytes).unwrap();
        let load = |name: &str| {
            let t = g.tensor(name).unwrap();
            let at = (g.data_offset + t.offset) as usize;
            let b = Buffer::alloc(&dev, t.bytes).unwrap();
            s.upload(&b, 0, &bytes[at..at + t.bytes as usize]).unwrap();
            (b, larch_model::gguf::dtype(t.ggml_type).unwrap(), t.shape())
        };
        let ((tb, tdt, ts), (eb, edt, es), (hb, hdt, hs)) = (
            load("taps.0"),
            load("token_embd.weight"),
            load("output.weight"),
        );
        let taps = Tensor::new(&tb, 0, tdt, &ts).unwrap();
        let embed = Tensor::new(&eb, 0, edt, &es).unwrap();
        let head = Tensor::new(&hb, 0, hdt, &hs).unwrap();
        let rows = (ts[0] / d.target_layers().len() as i64) as u32;
        // Each cache's history first (1, 2 and 3 feeds of every row), then one step's rows.
        let fresh_of = |d: &DflashDrafter| -> Vec<larch_model::DraftCache> {
            [1, 2, 3]
                .map(|times| {
                    let mut c = d.cache(&dev, &s, 256).unwrap();
                    for _ in 0..times {
                        d.observe(&s, &mut c, &taps, 0..rows).unwrap();
                    }
                    c
                })
                .into()
        };
        let fresh = || fresh_of(&d);
        let all: Vec<u32> = (0..rows).collect();
        let skip: Vec<u32> = (0..rows).rev().step_by(2).collect();
        let step: [&[u32]; 3] = [&all, &skip, &all[..rows.min(3) as usize]];
        let mut alone = fresh();
        for (c, r) in alone.iter_mut().zip(step) {
            d.observe_rows(&s, c, &taps, r).unwrap();
        }
        let mut together = fresh();
        let parts: Vec<(usize, &[u32])> = vec![(2, step[2]), (0, step[0]), (1, step[1])];
        d.observe_caches(&s, &mut together, &taps, &parts).unwrap();
        // The wide drafter's history and step: every step row in one pass.
        let mut wide = fresh_of(&w);
        assert!(parts.iter().map(|p| p.1.len()).sum::<usize>() > 16);
        w.observe_caches(&s, &mut wide, &taps, &parts).unwrap();
        for (i, ((a, t), x)) in alone.iter().zip(&together).zip(&wide).enumerate() {
            assert_eq!(a.len(), t.len(), "{name} cache {i}");
            assert_eq!(a.len(), x.len(), "{name} cache {i}, wide");
            let want = d.propose(&s, a, &embed, &head, 1, &[], 3).unwrap();
            let got = d.propose(&s, t, &embed, &head, 1, &[], 3).unwrap();
            assert_eq!(got, want, "{name} cache {i}");
            let got = w.propose(&s, x, &embed, &head, 1, &[], 3).unwrap();
            assert_eq!(got, want, "{name} cache {i}, wide");
        }
        let lens: Vec<u32> = together.iter().map(|c| c.len()).collect();
        let twice: Vec<(usize, &[u32])> = vec![(0, &all[..1]), (0, &all[..1])];
        assert!(d.observe_caches(&s, &mut together, &taps, &twice).is_err());
        assert!(
            d.observe_caches(&s, &mut together, &taps, &[(3, &all[..1])])
                .is_err()
        );
        assert_eq!(together.iter().map(|c| c.len()).collect::<Vec<_>>(), lens);
    }
}

/// DFlash2's draft tree holds its chain as the likeliest path from the anchor, as far as that path
/// reaches in the tree's rows, each row after its parent, its chances never above its parent's; a
/// drafter without the selector grows none. A tree's kept branch observed by its rows (not
/// consecutive) leaves the cache that those rows' taps observed in order leave, bit for bit.
#[test]
fn a_tree_holds_the_chain_and_observes_its_branch() {
    let dev = Device::open(CPU).unwrap();
    let s = Stream::new(&dev).unwrap();
    let prior = larch_model::odds::Acceptance::PRIOR;
    for name in ["dflash", "dflash2"] {
        let path = Path::new(DATA).join(format!("{name}-tiny.gguf"));
        let d = DflashDrafter::load(&path, &dev, &s).unwrap();
        let bytes = std::fs::read(Path::new(DATA).join(format!("{name}-case.gguf"))).unwrap();
        let g = Gguf::parse(&bytes).unwrap();
        let raw = |name: &str| {
            let t = g.tensor(name).unwrap();
            let at = (g.data_offset + t.offset) as usize;
            let dt = larch_model::gguf::dtype(t.ggml_type).unwrap();
            (&bytes[at..at + t.bytes as usize], dt, t.shape())
        };
        let upload = |b: &[u8]| {
            let buf = Buffer::alloc(&dev, b.len() as u64).unwrap();
            s.upload(&buf, 0, b).unwrap();
            buf
        };
        let ((tb, tdt, ts), (eb, edt, es), (hb, hdt, hs)) = (
            raw("taps.0"),
            raw("token_embd.weight"),
            raw("output.weight"),
        );
        let (taps_buf, eb, hb) = (upload(tb), upload(eb), upload(hb));
        assert_eq!(tdt, DType::F32);
        let taps = Tensor::new(&taps_buf, 0, tdt, &ts).unwrap();
        let embed = Tensor::new(&eb, 0, edt, &es).unwrap();
        let head = Tensor::new(&hb, 0, hdt, &hs).unwrap();
        let k = d.target_layers().len();
        let rows = ts[0] as usize / k;
        let mut c = d.cache(&dev, &s, 256).unwrap();
        d.observe(&s, &mut c, &taps, 0..rows as u32).unwrap();
        let block = d.block();
        let tree = d.propose_tree(&s, &c, &embed, &head, 1, &[], 10_000, &prior);
        if !d.grows_trees() {
            assert_eq!(tree, Err(larch_kernels::KError::Unsupported), "{name}");
        } else {
            let (chain, _) = d.propose(&s, &c, &embed, &head, 1, &[], block - 1).unwrap();
            let (tokens, parents, odds) = tree.unwrap();
            assert!(tokens.len() < 16 && tokens.len() >= chain.len(), "{name}");
            assert_eq!((parents.len(), odds.len()), (tokens.len(), tokens.len()));
            for (i, &p) in parents.iter().enumerate() {
                assert!(
                    (0..=i as i32).contains(&p),
                    "{name}: row {} after its parent",
                    i + 1
                );
                let up = if p == 0 {
                    1.0
                } else {
                    odds[p as usize - 1].chance
                };
                assert!(
                    odds[i].chance > 0.0 && odds[i].chance <= up,
                    "{name}: row {}",
                    i + 1
                );
            }
            // Rows 1, 2, .. each the child of the row before: the likeliest path.
            let deep = (parents.iter().enumerate()).take_while(|&(i, &p)| p == i as i32);
            let deep = deep.count();
            assert!(deep >= 1, "{name}: {parents:?}");
            assert_eq!(tokens[..deep], chain[..deep], "{name}");
        }
        // Rows 0, 2 and 3 observed in place, and observed in order from taps that hold them.
        let branch = [0u32, 2, 3];
        let mut f = vec![0f32; ts[0] as usize * ts[1] as usize];
        s.download(&taps_buf, 0, &mut f).unwrap();
        let width = ts[1] as usize;
        let mut moved = Vec::new();
        for j in 0..k {
            for &r in &branch {
                moved.extend_from_slice(&f[(j * rows + r as usize) * width..][..width]);
            }
        }
        let moved_buf = Buffer::alloc(&dev, 4 * moved.len() as u64).unwrap();
        s.upload(&moved_buf, 0, &moved).unwrap();
        let in_order = Tensor::new(&moved_buf, 0, DType::F32, &[(k * 3) as i64, ts[1]]).unwrap();
        let (mut a, mut b) = (
            d.cache(&dev, &s, 256).unwrap(),
            d.cache(&dev, &s, 256).unwrap(),
        );
        d.observe(&s, &mut a, &taps, 0..rows as u32).unwrap();
        d.observe(&s, &mut b, &taps, 0..rows as u32).unwrap();
        d.observe_rows(&s, &mut a, &taps, &branch).unwrap();
        d.observe(&s, &mut b, &in_order, 0..3).unwrap();
        assert_eq!(a.len(), b.len(), "{name}");
        let next = |c| d.propose(&s, c, &embed, &head, 7, &[], block - 1).unwrap();
        assert_eq!(next(&a), next(&b), "{name}");
        assert!(d.observe_rows(&s, &mut a, &taps, &[rows as u32]).is_err());
    }
}
