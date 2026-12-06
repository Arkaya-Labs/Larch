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
/// turns it off). The free space is read here, at each load: a write that later finds the disk full
/// drops that conversation's KV, as with no budget.
pub fn set_kv_spill(opts: &mut LoadOptions, data: Option<&std::path::Path>) {
    let dir = data
        .map(|d| d.join("spill"))
        .filter(|d| std::fs::create_dir_all(d).is_ok());
    let free = || fs2::available_space(dir.clone().unwrap_or_else(std::env::temp_dir));
    opts.kv_spill_bytes = match std::env::var("LARCH_KV_SPILL_BYTES").map(|v| v.parse()) {
        Ok(Ok(bytes)) => bytes,
        _ => spill_budget(free().unwrap_or(0)),
    };
    opts.kv_spill_dir = dir;
}

/// The budget [`set_kv_spill`] gives for `free` bytes free.
fn spill_budget(free: u64) -> usize {
    let budget = (free.saturating_sub(10 << 30) / 4).min(32 << 30);
    usize::try_from(budget).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::spill_budget;

    #[test]
    fn the_spill_budget_follows_free_disk_space() {
        assert_eq!(spill_budget(0), 0);
        assert_eq!(spill_budget(10 << 30), 0);
        assert_eq!(spill_budget(42 << 30), 8 << 30);
        assert_eq!(spill_budget(500 << 30), 32 << 30);
    }
}
