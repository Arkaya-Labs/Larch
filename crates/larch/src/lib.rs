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
