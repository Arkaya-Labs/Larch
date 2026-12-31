//! The larch facade: library API, CLI commands and the supervisor.

/// The release version and source commit, including source archives without Git metadata.
pub const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (", env!("LARCH_COMMIT"), ")");

pub mod adaptive;
pub mod api;
pub mod bench;
pub mod chat;
pub mod faster;
pub mod info;
pub mod knob;
pub mod launch;
pub mod parity;
pub mod pin;
pub mod repack;
pub mod routes_check;
pub mod serve;
pub mod session;
pub mod supervise;
pub mod text;
pub mod tokcheck;
pub mod toolcall;

pub use api::{
    DocFit, EngineError, GenParams, Larch, LoadError, LoadOptions, MemoryPlan, MemoryPlanStatus,
    Prompt, ToolMessage,
};
pub use larch_engine::{BehindRoom, behind_learned, behind_room, behind_settle, slow_disk};

/// The machine's wired memory, the GPU's buffers in use among it, and this process's memory on the GPU,
/// wired or not, but for a mapped model's weights; None where they cannot be read.
pub fn gpu_memory() -> Option<(u64, u64)> {
    larch_sys::system_memory().map(|m| (m.wired, m.own.saturating_sub(m.resident)))
}

/// Lets macOS's file cache go of the model file at `path`, which this app no longer runs
/// ([`larch_kernels::Mmap::evict`]; another program that maps it reads it from the disk again): macOS keeps
/// up to a third of the memory for such pages, and the next model's would come out of the other apps'.
// shortcut: a split model's first part only; all of them once people run split models behind.
pub fn let_go(path: &std::path::Path) {
    let map = std::fs::File::open(path).and_then(|f| larch_kernels::Mmap::map(&f));
    if let Ok(m) = map {
        m.evict(0..m.bytes());
    }
}
pub use larch_sys::{Activity, display_asleep, input_idle, on_battery, open_apps};
pub use pin::{Pin, PinError};
pub use session::{ChatMessage, Overflow, Role, Session, SessionOptions};
pub use text::{Finish, TextEvent, TextStream, Timings, TokenLogprob, Usage};

/// The GGUF `-m` names, looked up as [`larch_fetch::find_model`] does with Larch's own models folder.
pub fn find_model(name: &std::path::Path) -> anyhow::Result<std::path::PathBuf> {
    let models = larch_fetch::data_dir().ok().map(|d| d.join("models"));
    larch_fetch::find_model(name, models.as_deref())
}

/// Lets conversations' KV move to disk when the pool is short of it: its unnamed files go in
/// `data`'s `spill` folder ([`LoadOptions::kv_spill_dir`]; the temp folder where `data` is None or
/// the folder cannot be made), and at most a quarter of that disk's free space past 10 GiB, up to
/// 32 GiB ([`LoadOptions::kv_spill_bytes`]), a hybrid's prompt checkpoints included (up to half,
/// at most 8 GiB). A full disk keeps room for the user's own files; the 24 GiB left at the cap
/// holds about 1.2M tokens of a 35B MoE's f16 KV. `LARCH_KV_SPILL_BYTES` sets the bytes instead (0
/// turns it off; a value that is not a number warns and turns it off too, since it is the off
/// switch). The free space is read here, at each load: a write that later finds the disk full
/// drops that conversation's KV, as with no budget.
pub fn set_kv_spill(opts: &mut LoadOptions, data: Option<&std::path::Path>) {
    let dir = data.map(|d| d.join("spill")).filter(|d| {
        std::fs::create_dir_all(d)
            .inspect_err(|e| {
                eprintln!(
                    "larch: {} could not be made ({e}); conversations' KV moves to the temp folder",
                    d.display()
                )
            })
            .is_ok()
    });
    let free = || fs2::available_space(dir.clone().unwrap_or_else(std::env::temp_dir));
    let set = std::env::var_os("LARCH_KV_SPILL_BYTES");
    opts.kv_spill_bytes = spill_bytes(set, || spill_budget(free().unwrap_or(0)));
    opts.kv_spill_dir = dir;
}

/// `LARCH_KV_SPILL_BYTES`' value `set`: its bytes, `budget` where it is unset, and 0 with a warning
/// where it is not a number.
fn spill_bytes(set: Option<std::ffi::OsString>, budget: impl FnOnce() -> usize) -> usize {
    let Some(v) = set else {
        return budget();
    };
    v.to_str()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| {
            eprintln!(
                "larch: LARCH_KV_SPILL_BYTES={v:?} is not a number of bytes; KV stays off disk"
            );
            0
        })
}

/// Serve's and the app's KV pages on a Mac: q8_0 (8 bits a value and an f16 scale a 32, larch.h
/// `larch_kv_pool`) where LARCH_KV_DTYPE does not choose (`f16` keeps 16-bit pages). The same
/// memory holds about 1.9x the tokens, so a drafter seats more chats beside the context: on the
/// 24 GB M5 (q36, 10 Dec) serve's plan kept 4 draft seats beside a 48,128-token context where f16
/// kept 2 beside 38,912, and ran 16 conversations at 129.0 tok/s against 117.6 and 4 chats at
/// 133.2 against 114.3, with llama.cpp parity, recall and replies as f16's. The engine loads f16
/// pages where the backend or the model has none ([`LoadOptions::kv_dtype`]). Other systems keep
/// f16: no other backend's q8_0 pages are measured.
pub fn set_kv_dtype(opts: &mut LoadOptions) {
    opts.kv_dtype = kv_dtype(std::env::var_os("LARCH_KV_DTYPE").is_some(), opts.kv_dtype);
}

/// The pages [`set_kv_dtype`] picks: `chosen` (LoadOptions::new's reading of LARCH_KV_DTYPE) where
/// the variable is `set`, else q8_0 on a Mac.
fn kv_dtype(set: bool, chosen: larch_kernels::DType) -> larch_kernels::DType {
    if set || !cfg!(target_os = "macos") {
        chosen
    } else {
        larch_kernels::DType::Q8_0
    }
}

/// Where `opts` names no drafter (`drafter`, `drafter_auto`, LARCH_DRAFTER, LARCH_DRAFTER_AUTO), a
/// DFlash drafter GGUF beside the model becomes its automatic drafter
/// ([`LoadOptions::drafter_auto`]), so the load keeps it at the guessing chats memory allows
/// (`larch_drafter_auto`) and loads without it where it would cost a host layer or a state slot. A
/// candidate's file name holds "draft" or "dflash" (any case), its header is a DFlash drafter's,
/// and it fits the model ([`larch_model::DraftShape::fits`]: its width, vocabulary and layers, on a
/// model that lends a drafter those layers' residuals, as Qwen 4 and Inkling 2 do not); of several,
/// the one sharing the longest name prefix with the model, then the first by name. Without one, on
/// a Mac a Qwen 4 model's own multi-token-prediction block is its automatic drafter (`mtp`, as
/// LARCH_DRAFTER names it). On a Mac only unless LARCH_DRAFTER_BESIDE says (`1` looks elsewhere
/// too, `0` nowhere): every run behind it was on a Mac. The drafter found, if any.
pub fn set_drafter_beside(opts: &mut LoadOptions) -> Option<std::path::PathBuf> {
    let looks = looks_beside(
        std::env::var("LARCH_DRAFTER_BESIDE").ok().as_deref(),
        cfg!(target_os = "macos"),
    );
    if opts.drafter.is_some() || opts.drafter_auto.is_some() || !looks {
        return None;
    }
    // ponytail: the block is timed on Metal only; other systems take it once it is timed there.
    let found = drafter_beside(&opts.model, cfg!(target_os = "macos"))?;
    opts.drafter_auto = Some(found.clone());
    Some(found)
}

/// Whether [`set_drafter_beside`] looks beside the model, given LARCH_DRAFTER_BESIDE's value: `0`
/// never, any other value always, unset on a Mac (`mac`) only.
// ponytail: the drafter beside the model, its 8 serve seats and the guess pool were measured on one
// 24 GB Mac; on by default elsewhere once a run there (CUDA: 1/4/8 chats with and without the
// drafter) measures them.
fn looks_beside(var: Option<&str>, mac: bool) -> bool {
    match var {
        Some("0") => false,
        Some(_) => true,
        None => mac,
    }
}

/// The drafter [`set_drafter_beside`] picks for the model at `model`, None where none fits; Qwen 4's
/// own block only where `block`.
fn drafter_beside(model: &std::path::Path, block: bool) -> Option<std::path::PathBuf> {
    use larch_model::{Arch, DraftShape, ModelConfig, gguf::Gguf};
    let file = std::fs::File::open(model).ok()?;
    let len = file.metadata().ok()?.len();
    let header = Gguf::read(std::io::BufReader::new(file), len).ok()?;
    let config = ModelConfig::from_gguf(&header).ok()?;
    // The block past the trunk, as the loader finds it. On m18 (24 GB M5, 13 Dec) the automatic
    // plan kept it for one chat at 37.4 tok/s against 33.8 without it.
    // ponytail: Qwen 4's block only, the one timed; another model's block once it is timed.
    let mtp = format!("blk.{}.nextn.eh_proj.weight", config.n_layers);
    let own = block && config.arch == Arch::Qwen4 && header.tensor(&mtp).is_some();
    let own = own.then(|| "mtp".into());
    let name = |p: &std::path::Path| p.file_name().map(|n| n.to_string_lossy().to_lowercase());
    let stem = name(model)?;
    // A folder that cannot be listed holds no drafter; the model's own block still serves.
    let mut found: Vec<_> = std::fs::read_dir(model_folder(model))
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name() != model.file_name())
        .filter_map(|p| Some((name(&p)?, p)))
        .filter(|(n, _)| n.ends_with(".gguf") && (n.contains("draft") || n.contains("dflash")))
        .filter(|(_, p)| DraftShape::read(p).is_ok_and(|d| d.fits(&config)))
        .map(|(n, p)| {
            let shared = n
                .bytes()
                .zip(stem.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            (std::cmp::Reverse(shared), n, p)
        })
        .collect();
    found.sort();
    found.into_iter().next().map(|(_, _, p)| p).or(own)
}

/// The folder the model at `model` lies in: its parent, or the current folder for a bare file
/// name (`larch serve m.gguf` run beside the file), whose parent `Path::parent` gives as an empty
/// path that `read_dir` refuses.
fn model_folder(model: &std::path::Path) -> &std::path::Path {
    match model.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => std::path::Path::new("."),
    }
}

/// The budget [`set_kv_spill`] gives for `free` bytes free.
fn spill_budget(free: u64) -> usize {
    let budget = (free.saturating_sub(10 << 30) / 4).min(32 << 30);
    usize::try_from(budget).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::{drafter_beside, kv_dtype, looks_beside, model_folder, spill_budget, spill_bytes};

    /// A drafter beside the model is looked for on a Mac unless LARCH_DRAFTER_BESIDE=0, and
    /// elsewhere where it is set to anything else.
    #[test]
    fn the_drafter_beside_the_model_is_looked_for_on_a_mac() {
        assert!(looks_beside(None, true));
        assert!(!looks_beside(None, false), "measured on a Mac only");
        assert!(looks_beside(Some("1"), false));
        assert!(!looks_beside(Some("0"), true));
    }

    /// A DFlash drafter beside the model is found by name and header, one sharing more of the
    /// model's name first; another GGUF, a drafter of another width or a file without "draft" or
    /// "dflash" in its name is not.
    #[test]
    fn a_drafter_beside_the_model_is_found() {
        use larch_model::{Arch, tiny};
        let dir = std::env::temp_dir().join(format!("larch-drafter-beside-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("q-model.gguf");
        std::fs::write(&model, tiny::gguf(Arch::Qwen35, 3)).unwrap();
        assert_eq!(drafter_beside(&model, true), None, "nothing beside it");
        std::fs::write(dir.join("other-model.gguf"), tiny::gguf(Arch::Qwen35, 4)).unwrap();
        std::fs::write(dir.join("not-a-drafter.gguf"), tiny::gguf(Arch::Qwen35, 5)).unwrap();
        std::fs::write(dir.join("unnamed.gguf"), tiny::dflash_gguf(7)).unwrap();
        assert_eq!(drafter_beside(&model, true), None, "no named drafter");
        std::fs::write(dir.join("a-dflash.gguf"), tiny::dflash_gguf(7)).unwrap();
        assert_eq!(
            drafter_beside(&model, true),
            Some(dir.join("a-dflash.gguf"))
        );
        std::fs::write(dir.join("q-model-DFlash.gguf"), tiny::dflash_gguf(8)).unwrap();
        assert_eq!(
            drafter_beside(&model, true),
            Some(dir.join("q-model-DFlash.gguf")),
            "longest prefix"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A Qwen 4 model guesses with its own MTP block (`mtp`) where the block is asked, a DFlash
    /// drafter beside it or not: Qwen 4 lends a drafter no layer's residuals, so none fits it. A
    /// Qwen 4 file without the block, or a Qwen 3.5 file with one, guesses with none.
    #[test]
    fn a_qwen_4_model_guesses_with_its_own_block() {
        use larch_model::{Arch, tiny};
        let dir = std::env::temp_dir().join(format!("larch-own-block-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("q4-model.gguf");
        std::fs::write(&model, tiny::qwen4_with(3, tiny::IDX_BLOCK, true)).unwrap();
        assert_eq!(drafter_beside(&model, true), Some("mtp".into()));
        assert_eq!(drafter_beside(&model, false), None, "no block asked");
        let dflash = dir.join("q4-model-dflash.gguf");
        std::fs::write(&dflash, tiny::dflash_gguf(7)).unwrap();
        assert_eq!(
            drafter_beside(&model, true),
            Some("mtp".into()),
            "a drafter beside"
        );
        assert_eq!(
            drafter_beside(&model, false),
            None,
            "a drafter, no block asked"
        );
        std::fs::remove_file(&dflash).unwrap();
        std::fs::write(&model, tiny::qwen4(3, tiny::IDX_BLOCK)).unwrap();
        assert_eq!(drafter_beside(&model, true), None, "no block");
        std::fs::write(&model, tiny::gguf_mtp(Arch::Qwen35Moe, 3)).unwrap();
        assert_eq!(drafter_beside(&model, true), None, "Qwen 3.5's block");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A model named without a folder lies in the current one, which `drafter_beside` lists for a
    /// drafter before it falls back to the model's own block.
    #[test]
    fn a_bare_model_name_lies_in_the_current_folder() {
        use std::path::Path;
        assert_eq!(model_folder(Path::new("m18.gguf")), Path::new("."));
        assert_eq!(
            model_folder(Path::new("models/m18.gguf")),
            Path::new("models")
        );
        assert_eq!(
            model_folder(Path::new("/models/m18.gguf")),
            Path::new("/models")
        );
    }

    /// The off switch fails closed: a value that is not a number turns spilling off.
    #[test]
    fn larch_kv_spill_bytes_sets_the_budget() {
        let set = |v: &str| spill_bytes(Some(v.into()), || 7);
        assert_eq!(spill_bytes(None, || 7), 7);
        assert_eq!((set("0"), set(" 1048576 ")), (0, 1 << 20));
        for off in ["off", "false", "0B", ""] {
            assert_eq!(set(off), 0, "{off}");
        }
    }

    /// LARCH_KV_DTYPE chooses where it is set; unset, serve and the app take q8_0 pages on a Mac
    /// and keep the engine's f16 elsewhere.
    #[test]
    fn serve_takes_q8_0_kv_pages_on_a_mac() {
        use larch_kernels::DType;
        assert_eq!(kv_dtype(true, DType::F16), DType::F16);
        assert_eq!(kv_dtype(true, DType::Q8_0), DType::Q8_0);
        let unset = if cfg!(target_os = "macos") {
            DType::Q8_0
        } else {
            DType::F16
        };
        assert_eq!(kv_dtype(false, DType::F16), unset);
    }

    #[test]
    fn the_spill_budget_follows_free_disk_space() {
        assert_eq!(spill_budget(0), 0);
        assert_eq!(spill_budget(10 << 30), 0);
        assert_eq!(spill_budget(42 << 30), 8 << 30);
        assert_eq!(spill_budget(500 << 30), 32 << 30);
    }
}
