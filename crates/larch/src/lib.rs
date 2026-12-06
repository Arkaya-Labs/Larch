//! The larch facade: library API, CLI commands and the supervisor.

/// The release version and source commit, including source archives without Git metadata.
pub const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (", env!("LARCH_COMMIT"), ")");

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

pub use api::{DocFit, EngineError, GenParams, Larch, LoadError, LoadOptions, Prompt, ToolMessage};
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
/// 32 GiB ([`LoadOptions::kv_spill_bytes`]). A full disk keeps room for the user's own files; 32 GiB
/// holds about 1.6M tokens of a 35B MoE's f16 KV. `LARCH_KV_SPILL_BYTES` sets the bytes instead (0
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

/// The budget [`set_kv_spill`] gives for `free` bytes free.
fn spill_budget(free: u64) -> usize {
    let budget = (free.saturating_sub(10 << 30) / 4).min(32 << 30);
    usize::try_from(budget).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::{spill_budget, spill_bytes};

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

    #[test]
    fn the_spill_budget_follows_free_disk_space() {
        assert_eq!(spill_budget(0), 0);
        assert_eq!(spill_budget(10 << 30), 0);
        assert_eq!(spill_budget(42 << 30), 8 << 30);
        assert_eq!(spill_budget(500 << 30), 32 << 30);
    }
}
