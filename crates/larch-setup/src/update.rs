use crate::{
    cli::files,
    detect,
    effects::Roots,
    fetch::{Client, PointerDocument},
    manifest::{self, Error, Result},
    plan::{self, Request},
    txn,
};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};
/// A verified channel change and the archives needed by installed components.
#[derive(Debug, Serialize, Deserialize)]
pub struct UpdateCheck {
    /// Newer release, absent when no upgrade is offered.
    pub version: Option<String>,
    /// Compressed bytes for changed components and runtimes.
    pub download_size: u64,
    /// Names of components whose archives would change.
    pub components: Vec<String>,
}
/// The last channel pointer and its ETag. It only saves a download, so one that does not read counts
/// as none.
fn cached(root: &Path) -> Option<PointerDocument> {
    serde_json::from_slice(&fs::read(root.join("check-cache.json")).ok()?).ok()
}
/// Keeps `head` for the next check, unless setup is changing or removing this installation.
fn cache(root: &Path, head: &PointerDocument) -> Result<()> {
    let guard = files::try_shared(root)?;
    if files::receipt(root)?.is_some() {
        txn::atomic_write(&root.join("check-cache.json"), &serde_json::to_vec(head)?)?;
    }
    drop(guard);
    Ok(())
}
/// Checks signed channel metadata with ETags; never changes receipt.json or installed programs. The
/// installation lock is held only to read and write files, never while the network answers: the app
/// and the installer window check as they open, and would hold up any change until it did.
pub fn check() -> Result<UpdateCheck> {
    let root = larch_fetch::install_root().map_err(|e| Error::Refused(e.to_string()))?;
    let nothing = || Error::Refused("nothing is installed".into());
    // Replaced whole by setup, so it reads without the lock.
    let receipt = files::receipt(&root)?.ok_or_else(nothing)?;
    let root = fs::canonicalize(root)?;
    let mut client = Client::from_env()?;
    let head = client.pointer(&receipt.channel, cached(&root).as_ref())?;
    // Best effort: without it the next check downloads the pointer again.
    let _ = cache(&root, &head);
    let current = files::version(&receipt)?;
    if current.as_ref().is_some_and(|v| {
        manifest::compare_versions(&head.pointer.version, v).is_ok_and(|o| !o.is_gt())
    }) {
        return Ok(UpdateCheck {
            version: None,
            download_size: 0,
            components: vec![],
        });
    }
    let release = client.release_from_head(&receipt.channel, None, head)?;
    let machine = detect::detect_machine()?;
    let roots = Roots::from_env()?;
    let _guard = files::try_shared(&root)?;
    let mut receipt = files::receipt(&root)?.ok_or_else(nothing)?;
    receipt.pinned = None;
    let choice = detect::choose_kept(&machine, &release.manifest, &receipt.detect)?;
    let paths = files::snapshot(&root, &roots, &machine.target, "check", machine.os)?;
    let plan = plan::plan(
        Some(&receipt),
        &release.manifest,
        &Request::Update,
        &choice,
        &paths,
        machine.os,
    )?;
    Ok(UpdateCheck {
        version: Some(release.manifest.version),
        download_size: plan.download_size,
        components: plan.downloads.into_iter().map(|d| d.0).collect(),
    })
}
