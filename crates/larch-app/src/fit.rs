//! Whether a model fits this machine, asked before it is loaded or downloaded: the engine's plan
//! of the load the app would make ([`fit_estimate`]).

use larch::{LoadError, LoadOptions};
use larch_engine::{Machine, fit_estimate};
use larch_model::gguf::Gguf;

use crate::contract::{Fit, Short};

/// What a load of the model with this `header` (every part's tensors) and `len` file bytes, in
/// `one_file` or more, gets on `machine`: at `opts`' context or the smaller one the app falls back
/// to ([`larch_agent::load_fitting`]). `Unknown` where the engine cannot tell.
pub(crate) fn check(
    header: &Gguf,
    len: u64,
    one_file: bool,
    opts: &LoadOptions,
    machine: &Machine,
) -> Fit {
    let plan = |m: &Machine| {
        let at = |o| fit_estimate(header, len, one_file, &o, m);
        larch_agent::load_fitting(opts.clone(), at).map(|(e, _)| e)
    };
    let refused = |e, short| match e {
        LoadError::DoesNotFit { need, have } => Fit::TooBig {
            need_bytes: need,
            have_bytes: have,
            short,
        },
        _ => Fit::Unknown,
    };
    match plan(machine) {
        Ok(e) => match machine.holds(&e) {
            Ok(()) => Fit::Fits {
                need_bytes: e.need_bytes,
                kv_bytes: e.kv_bytes,
                kv_tokens: e.kv_tokens,
                max_seqs: e.max_seqs_fit,
                cpu_layers: e.host_layers,
                ssd_bytes: e.ssd_bytes,
            },
            Err(e) => refused(e, Short::Memory),
        },
        Err(e @ LoadError::DoesNotFit { .. }) => refused(
            e,
            match plan(&machine.unshared()) {
                Ok(_) => Short::GpuNow,
                Err(_) => Short::Gpu,
            },
        ),
        Err(_) => Fit::Unknown,
    }
}
