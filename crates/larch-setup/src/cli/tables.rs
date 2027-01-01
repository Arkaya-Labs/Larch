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
//! file, which unpacking checks one by one. Updates leave the readers as they are; `tables get`
//! replaces them with a release's own. Revisit when a release changes them in a way older
//! copies must not keep.
use super::*;
use manifest::Artifact;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The readers' folders in the data directory, which a purge deletes with the rest of Larch's data.
pub(super) const READERS: [&str; 2] = ["docling", "indra"];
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

/// The release's table readers for `target`, if it offers them.
pub(super) fn offered<'a>(manifest: &'a Manifest, target: &str) -> Option<&'a Artifact> {
    let runtime = manifest.runtimes.get("tables")?;
    runtime.get(&format!("{target}-cpu")).map(|r| &r.artifact)
}

fn record(data: &Path) -> Result<Option<Record>> {
    match fs::read(data.join(RECORD)) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes).ok()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Whether the data directory holds the readers of the archive `a`, as setup recorded them; the
/// files themselves are checked by `get`.
pub(super) fn installed(roots: &Roots, a: &Artifact) -> Result<bool> {
    Ok(record(&roots.data_dir())?.is_some_and(|r| r.sha256.eq_ignore_ascii_case(&a.sha256)))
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
    let a = offered(manifest, target).ok_or_else(|| {
        Error::Refused(format!(
            "release {} has no PDF table readers for {target}",
            manifest.version
        ))
    })?;
    let data = roots.data_dir();
    if let Some(r) = record(&data)?
        && r.sha256.eq_ignore_ascii_case(&a.sha256)
        && intact(&data, &r.files)
    {
        eprintln!(
            "The PDF table readers of release {} are installed",
            r.version
        );
        return Ok(());
    }
    let staging = data.join(STAGING);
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
    if !fs::metadata(&archive).is_ok_and(|m| m.len() == a.size)
        || !larch_fetch::sha256_file(&archive).is_ok_and(|h| h.eq_ignore_ascii_case(&a.sha256))
    {
        client.download(a, &archive, progress(json, "tables", a.size))?;
    }
    emit(
        json,
        serde_json::json!({"event": "unpack", "component": "tables"}),
    );
    let package = staging.join("package");
    unpack::unpack(&archive, a, &package)?;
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
    let unpacked = files.iter().try_fold(0u64, |sum, f| {
        sum.checked_add(f.2)
            .ok_or_else(|| Error::Refused("tables payload size overflow".into()))
    })?;
    if unpacked.saturating_add(unpacked / 10) > detect::free_space(&staging)? {
        return Err(Error::Refused(format!(
            "the PDF table readers need {:.1} GB free in {}, with the ten percent safety margin",
            unpacked as f64 * 1.1 / 1e9,
            data.display()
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
    // Each old reader moves aside before its new one moves in, and comes back if that fails.
    for name in READERS {
        let live = data.join(name);
        let old = staging.join(format!("old-{name}"));
        let moved = fs::symlink_metadata(&live).is_ok();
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
