//! The PDF table readers: Docling and the tiny models of Indra OCR, which Larch runs to read the
//! tables in a PDF (docs/documents.md#tables). A release offers them as its `tables` runtime, one
//! archive per target (scripts/release-manifest.py `--tables`). Like a model they are optional and
//! large, so they install after the components commit, into the data directory where Larch looks
//! for them (`<data dir>/docling`, `<data dir>/indra`), and an error leaves the installation as
//! it was.
//!
//! The archive holds the license files, the readers as a nested archive (`payload.tar.zst`), and
//! that archive's inventory (`payload.json`): the signed manifest lists the archive's few files,
//! the archive's inventory carries the payload's hash, and the payload's inventory every reader
//! file, which unpacking checks one by one. The signed manifest also carries the payload's unpacked
//! size, so that setup checks the free space before it downloads. Updates leave the readers as they
//! are; `tables get` replaces them with a release's own, and keeps readers it did not install (from
//! `scripts/install-table-readers.sh`) under another name. Revisit when a release changes them in a
//! way older copies must not keep.
use super::*;
use manifest::Artifact;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The readers' folders in the data directory, which a purge deletes with the rest of Larch's data.
pub(super) const READERS: [&str; 2] = ["docling", "indra"];
/// Where `get` keeps a reader folder that setup did not install, `<name>` then this. A purge
/// deletes these too: models.rs names them in its `TREES`.
pub(super) const KEPT: &str = ".before-setup";
/// What setup installed, read to tell whether a release's readers are in place.
pub(super) const RECORD: &str = "tables.json";
/// Where a download waits, and what it unpacks to, before the readers move into place.
pub(super) const STAGING: &str = ".tables-staging";
/// The nested archive and its inventory in a tables archive.
const PAYLOAD: &str = "payload.tar.zst";
const INVENTORY: &str = "payload.json";

/// The readers setup put in the data directory.
#[derive(Deserialize, Serialize)]
struct Record {
    /// The release that offered them.
    version: String,
    /// The tables archive's SHA-256.
    sha256: String,
    /// Every reader file with its SHA-256 and size, as the archive's payload.json lists them.
    files: Vec<(String, String, u64)>,
}

/// The release's table readers for `target`, if it offers them: their archive, and the bytes its
/// payload unpacks to. An entry without that size offers none, as setup could not check the space.
pub(super) fn offered<'a>(manifest: &'a Manifest, target: &str) -> Option<(&'a Artifact, u64)> {
    let runtime = manifest
        .runtimes
        .get("tables")?
        .get(&format!("{target}-cpu"))?;
    Some((&runtime.artifact, runtime.unpacked?))
}

/// The free space installing the readers of archive `a` takes at most, with the ten percent margin
/// of a plan (`Plan::required_space`): the download, the archive unpacked beside it and the
/// `unpacked` bytes of readers from that, before the download and the unpacked archive go.
pub(super) fn required(a: &Artifact, unpacked: u64) -> Result<u64> {
    let total = (a.files.iter().map(|f| f.2))
        .chain([a.size, unpacked])
        .try_fold(0u64, u64::checked_add)
        .ok_or_else(|| Error::Refused("tables size overflow".into()))?;
    total
        .checked_add(total.div_ceil(10))
        .ok_or_else(|| Error::Refused("tables size overflow".into()))
}

fn record(data: &Path) -> Result<Option<Record>> {
    match fs::read(data.join(RECORD)) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes).ok()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Whether the data directory holds the readers of the archive `a`, as setup recorded them, in both
/// their folders; the files themselves are checked by `get`.
pub(super) fn installed(roots: &Roots, a: &Artifact) -> Result<bool> {
    let data = roots.data_dir();
    Ok(
        record(&data)?.is_some_and(|r| r.sha256.eq_ignore_ascii_case(&a.sha256))
            && READERS.iter().all(|name| data.join(name).is_dir()),
    )
}

/// Whether nothing is at `path`, not even a dangling link.
fn absent(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(false),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(true),
        Err(e) => Err(e.into()),
    }
}

/// Puts back an old reader that a `get` stopped between moving it aside and moving the new one in
/// (a crash, a kill), before anything clears the staging folder that holds its only copy.
fn restore(data: &Path, staging: &Path) -> Result<()> {
    for name in READERS {
        let (live, old) = (data.join(name), staging.join(format!("old-{name}")));
        if absent(&live)? && !absent(&old)? {
            fs::rename(&old, &live)?;
            txn::sync_parent(&live)?;
        }
    }
    Ok(())
}

/// Deletes a file or a whole folder, if it is there. Unlike a purge, which goes on past what it
/// cannot delete, a failure here stops the install: the readers must not unpack over leftovers.
fn remove(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.is_dir() => fs::remove_dir_all(path)?,
        Ok(_) => fs::remove_file(path)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    }
    txn::sync_parent(path)?;
    Ok(())
}

/// Whether every reader folder holds exactly the files `files` lists for it.
fn intact(data: &Path, files: &[(String, String, u64)]) -> bool {
    READERS.iter().all(|name| {
        let prefix = format!("{name}/");
        let own: Vec<_> = (files.iter())
            .filter_map(|(p, h, s)| Some((p.strip_prefix(&prefix)?.to_owned(), h.clone(), *s)))
            .collect();
        !own.is_empty() && unpack::verify_tree(&data.join(name), &own).is_ok()
    })
}

/// Installs the release's table readers in the data directory, unless the ones there are its own
/// file for file. The old readers stay until the new ones are unpacked and checked.
pub(super) fn get(
    client: &mut Client,
    roots: &Roots,
    manifest: &Manifest,
    target: &str,
    json: bool,
) -> Result<()> {
    let (a, unpacked) = offered(manifest, target).ok_or_else(|| {
        Error::Refused(format!(
            "release {} has no PDF table readers for {target}",
            manifest.version
        ))
    })?;
    let data = roots.data_dir();
    let staging = data.join(STAGING);
    restore(&data, &staging)?;
    let recorded = record(&data)?;
    if let Some(r) = &recorded
        && r.sha256.eq_ignore_ascii_case(&a.sha256)
        && intact(&data, &r.files)
    {
        eprintln!(
            "The PDF table readers of release {} are installed",
            r.version
        );
        return Ok(());
    }
    // Readers setup did not install, as the script puts them there, are the user's: they stay,
    // under another name, where nothing they hold is lost.
    let foreign: Vec<_> = if recorded.is_some() {
        Vec::new()
    } else {
        (READERS.iter())
            .filter_map(|name| match absent(&data.join(name)) {
                Ok(true) => None,
                Ok(false) => Some(Ok(*name)),
                Err(e) => Some(Err(e)),
            })
            .collect::<Result<_>>()?
    };
    for name in &foreign {
        let kept = data.join(format!("{name}{KEPT}"));
        if !absent(&kept)? {
            return Err(Error::Refused(format!(
                "{} holds PDF table readers setup did not install, and {} is taken: move or delete \
                 one of them, then retry tables get",
                data.join(name).display(),
                kept.display()
            )));
        }
    }
    txn::create_dir_all(&staging)?;
    // One name for the release's archive, so a cut download resumes on the next try; anything
    // else here is an older try's, and goes.
    let name = format!("tables-{target}-cpu-{}.tar.zst", manifest.version);
    manifest::relative_path(&name)?;
    let archive = staging.join(&name);
    for entry in fs::read_dir(&staging)? {
        let path = entry?.path();
        if !path
            .file_name()
            .is_some_and(|f| f.to_string_lossy().starts_with(&name))
        {
            remove(&path)?;
        }
    }
    // What an earlier try downloaded counts as space already taken.
    let present = [archive.clone(), larch_fetch::part_path(&archive)]
        .iter()
        .map(|p| fs::metadata(p).map_or(0, |m| m.len()))
        .fold(0, u64::max)
        .min(a.size);
    let need = required(a, unpacked)? - present;
    if need > detect::free_space(&staging)? {
        remove(&staging)?;
        return Err(Error::Refused(format!(
            "the PDF table readers need {:.1} GB free in {} while they install, with the ten \
             percent safety margin",
            need as f64 / 1e9,
            data.display()
        )));
    }
    if !fs::metadata(&archive).is_ok_and(|m| m.len() == a.size)
        || !larch_fetch::sha256_file(&archive).is_ok_and(|h| h.eq_ignore_ascii_case(&a.sha256))
    {
        client.download(a, &archive, progress(json, "tables", a.size))?;
    }
    let (package, fresh) = (staging.join("package"), staging.join("readers"));
    let swapped = swap(a, unpacked, &archive, &staging, &data, &foreign, json);
    if swapped.is_err() {
        // What the download unpacked to goes; the checked download stays for the next try, and
        // old readers a failed move left in the staging folder stay too.
        for dir in [&package, &fresh] {
            if let Err(e) = remove(dir) {
                eprintln!("could not delete {}: {e}", dir.display());
            }
        }
    }
    let files = swapped?;
    for name in &foreign {
        eprintln!(
            "Kept the PDF table readers that were in {}, which setup did not install, as {}. \
             Larch now uses setup's: delete that folder when you no longer need it.",
            data.join(name).display(),
            data.join(format!("{name}{KEPT}")).display()
        );
    }
    txn::atomic_write(
        &data.join(RECORD),
        &serde_json::to_vec(&Record {
            version: manifest.version.clone(),
            sha256: a.sha256.clone(),
            files,
        })?,
    )?;
    remove(&staging)?;
    eprintln!(
        "Installed the PDF table readers of release {} in {}",
        manifest.version,
        data.display()
    );
    Ok(())
}

/// Unpacks the downloaded `archive` of the readers `a` in `staging`, checks the payload against
/// the signed size `unpacked` and every file against its inventory, and moves each reader into
/// `data`; returns that inventory. Each old reader moves aside before its new one moves in, and
/// comes back if that fails: a `foreign` one, which setup did not install, to `<name>` + `KEPT`
/// for good, the others into `staging` until the new readers are recorded.
fn swap(
    a: &Artifact,
    unpacked: u64,
    archive: &Path,
    staging: &Path,
    data: &Path,
    foreign: &[&str],
    json: bool,
) -> Result<Vec<(String, String, u64)>> {
    emit(
        json,
        serde_json::json!({"event": "unpack", "component": "tables"}),
    );
    let package = staging.join("package");
    unpack::unpack(archive, a, &package)?;
    // The archive's inventory, which the signed manifest carries, holds the payload's hash and
    // size, and its payload.json each file's.
    let (sha256, size) = (a.files.iter())
        .find(|f| f.0 == PAYLOAD)
        .map(|f| (f.1.clone(), f.2))
        .ok_or_else(|| Error::Refused("tables archive has no payload".into()))?;
    let files: Vec<(String, String, u64)> =
        serde_json::from_slice(&fs::read(package.join(INVENTORY))?)?;
    let readers: BTreeSet<_> = files
        .iter()
        .map(|f| f.0.split('/').next().unwrap_or_default())
        .collect();
    if readers != BTreeSet::from(READERS) {
        return Err(Error::Refused(
            "tables payload holds other folders than the readers".into(),
        ));
    }
    let total = files.iter().try_fold(0u64, |sum, f| {
        sum.checked_add(f.2)
            .ok_or_else(|| Error::Refused("tables payload size overflow".into()))
    })?;
    // The space was checked for the signed size: a payload that unpacks to more is refused.
    if total != unpacked {
        return Err(Error::Refused(format!(
            "tables payload unpacks to {total} bytes, not the {unpacked} its release lists"
        )));
    }
    let payload = Artifact {
        url: String::new(),
        sha256,
        size,
        files: files.clone(),
    };
    let fresh = staging.join("readers");
    unpack::unpack(&package.join(PAYLOAD), &payload, &fresh)?;
    for name in READERS {
        let live = data.join(name);
        let old = if foreign.contains(&name) {
            data.join(format!("{name}{KEPT}"))
        } else {
            staging.join(format!("old-{name}"))
        };
        let moved = !absent(&live)?;
        if moved {
            fs::rename(&live, &old)?;
        }
        if let Err(e) = fs::rename(fresh.join(name), &live) {
            if moved {
                fs::rename(&old, &live)?;
            }
            return Err(e.into());
        }
        txn::sync_parent(&live)?;
    }
    Ok(files)
}

/// `larch-setup tables get` under the installation lock, with the saved signed release.
pub(super) fn command(roots: &Roots, root: &Path, args: &Args) -> Result<()> {
    let t = acquire(root, args.txn_child, args.txn_child)?;
    if cfg!(windows) && !args.txn_child {
        let child = running::restart(&t, &id(), Os::current()?, None, args)?;
        drop(t);
        return running::forward(child);
    }
    begin(&t, roots, args.json)?;
    let machine = detect::detect_machine()?;
    let mut client = Client::from_env()?;
    let manifest = saved(&client, t.root())?;
    get(&mut client, roots, &manifest, &machine.target, args.json)
}
