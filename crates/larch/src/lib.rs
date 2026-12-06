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

/// The most bytes of parked conversations' KV that may move to disk
/// ([`LoadOptions::kv_spill_bytes`]), from the free space of the disk its unnamed files go on (the
/// temp folder's): a quarter of what is free past 10 GiB, at most 32 GiB. A full disk keeps room
/// for the user's own files; 32 GiB holds about 1.6M tokens of a 35B MoE's f16 KV. 0 (nothing moves
/// to disk) where the free space cannot be read.
pub fn kv_spill_budget() -> usize {
    spill_budget(fs2::available_space(std::env::temp_dir()).unwrap_or(0))
}

/// [`kv_spill_budget`] for `free` bytes free.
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
