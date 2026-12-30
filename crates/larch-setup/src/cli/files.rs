use super::*;
use crate::plan::Previous;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{File, OpenOptions},
    io,
    path::{Path, PathBuf},
};
/// Reads committed state without creating installation or user directories.
pub(crate) fn receipt(root: &Path) -> Result<Option<Receipt>> {
    match fs::read(root.join("receipt.json")) {
        Ok(b) => Ok(Some(serde_json::from_slice(&b)?)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}
/// Whether a transaction was stopped at `root`, or an uninstall before it deleted its own records.
pub(super) fn unfinished(root: &Path) -> bool {
    root.join("journal.json").exists()
        || receipt(root).is_ok_and(|r| r.is_some_and(|r| r.components.is_empty()))
}
/// Captures existing paths without following directory symlinks.
pub(crate) fn snapshot(
    root: &Path,
    roots: &Roots,
    target: &str,
    txn: &str,
    os: Os,
) -> Result<Paths> {
    let mut existing = BTreeSet::new();
    let mut pending = vec![root.to_owned()];
    if os == Os::Macos {
        pending.push(roots.home.join("Applications/Larch.app"));
        pending.push(roots.home.join("Applications/.larch-staging"));
    }
    while let Some(p) = pending.pop() {
        match fs::symlink_metadata(&p) {
            Ok(m) => {
                existing.insert(p.clone());
                if m.is_dir() {
                    for e in fs::read_dir(p)? {
                        pending.push(e?.path());
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    let mut previous = BTreeMap::new();
    for name in ["cli", "app", "setup"] {
        let p = root.join(".previous").join(format!("{name}.json"));
        if existing.contains(&p) {
            let before: Previous = serde_json::from_slice(&fs::read(p)?)?;
            previous.insert(name.into(), before);
        }
    }
    Ok(Paths {
        root: root.into(),
        home: roots.home.clone(),
        target: target.into(),
        txn: txn.into(),
        existing,
        previous,
    })
}
/// Finds the newest committed component release for channel-level downgrade checks.
pub(crate) fn version(receipt: &Receipt) -> Result<Option<String>> {
    newest(receipt.components.values())
}
/// The release a repair of a pinned copy is of: the pinned one where the CLI or the app has it,
/// else the newest of the two. Setup itself does not count: a rollback leaves it newer.
pub(crate) fn pinned_version(receipt: &Receipt) -> Result<Option<String>> {
    let programs = || {
        ["cli", "app"]
            .iter()
            .filter_map(|n| receipt.components.get(*n))
    };
    match &receipt.pinned {
        Some(pin) if programs().any(|c| c.version == *pin) => Ok(Some(pin.clone())),
        _ => newest(programs()),
    }
}
fn newest<'a>(components: impl Iterator<Item = &'a txn::Component>) -> Result<Option<String>> {
    let mut newest: Option<String> = None;
    for c in components {
        manifest::accept_version(None, &c.version, true)?;
        if match &newest {
            Some(old) => manifest::compare_versions(&c.version, old)?.is_gt(),
            None => true,
        } {
            newest = Some(c.version.clone());
        }
    }
    Ok(newest)
}
fn regular(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.is_file())
}
/// Reuses only an archive with the same canonical name, under the installation lock.
pub(crate) fn resume(t: &Transaction, dest: &Path, a: &manifest::Artifact) -> Result<()> {
    if dest.exists() || larch_fetch::part_path(dest).exists() {
        return Ok(());
    }
    let base = t.root().join(".staging");
    if !base.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(&base)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() || entry.path() == dest.parent().unwrap() {
            continue;
        }
        let old = entry.path().join(dest.file_name().unwrap());
        t.check_path(&old)?;
        if regular(&old)
            && fs::metadata(&old)?.len() == a.size
            && larch_fetch::sha256_file(&old)?.eq_ignore_ascii_case(&a.sha256)
        {
            fs::rename(&old, dest)?;
            txn::sync_parent(&old)?;
            txn::sync_parent(dest)?;
            return Ok(());
        }
        let part = larch_fetch::part_path(&old);
        let mut etag = part.as_os_str().to_owned();
        etag.push(".etag");
        let etag = PathBuf::from(etag);
        if regular(&part) && regular(&etag) {
            let to = larch_fetch::part_path(dest);
            let mut tag = to.as_os_str().to_owned();
            tag.push(".etag");
            fs::rename(&part, &to)?;
            fs::rename(&etag, PathBuf::from(tag))?;
            txn::sync_parent(&part)?;
            txn::sync_parent(&to)?;
            return Ok(());
        }
    }
    Ok(())
}
/// Whether `name` is a transaction's (`id`): digits and dashes. Setup deletes no other folder whole.
pub(super) fn is_txn(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_digit())
        && name.bytes().all(|b| b.is_ascii_digit() || b == b'-')
}
/// The staging folders transactions left under `base`: real folders, never links.
fn transactions(base: &Path) -> Result<Vec<PathBuf>> {
    if !fs::symlink_metadata(base).is_ok_and(|m| m.is_dir()) {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in fs::read_dir(base)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() && is_txn(&entry.file_name().to_string_lossy()) {
            out.push(entry.path());
        }
    }
    Ok(out)
}
/// Bytes of the plan's archives that are already in staging, whole or in part: the free space they
/// need is spent, so a stopped install that is run again does not need it twice.
pub(crate) fn staged_bytes(root: &Path, names: &[(PathBuf, u64)]) -> Result<u64> {
    let folders = transactions(&root.join(".staging"))?;
    Ok(names
        .iter()
        .map(|(name, size)| {
            folders
                .iter()
                .flat_map(|d| [d.join(name), larch_fetch::part_path(&d.join(name))])
                .filter_map(|p| fs::symlink_metadata(p).ok().filter(|m| m.is_file()))
                .map(|m| m.len().min(*size))
                .max()
                .unwrap_or(0)
        })
        .sum())
}
/// Deletes what stopped or refused transactions unpacked, a whole copy of Larch each; the archives
/// stay for `resume`. With `keep`, only that transaction's staging folder is left. Waits for an
/// unfinished journal, which still moves these files. A failure is logged and the space is freed on
/// a later run: it must not stop the change that was asked for.
pub(crate) fn clean_staging(t: &Transaction, roots: &Roots, keep: Option<&str>) -> Result<()> {
    if t.root().join("journal.json").exists() {
        return Ok(());
    }
    let mut old = Vec::new();
    for folder in transactions(&t.root().join(".staging"))? {
        if keep.is_some() {
            if folder.file_name() != keep.map(std::ffi::OsStr::new) {
                old.push(folder);
            }
            continue;
        }
        for entry in fs::read_dir(&folder)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                old.push(entry.path());
            }
        }
    }
    if cfg!(target_os = "macos") {
        old.extend(transactions(
            &roots.home.join("Applications/.larch-staging"),
        )?);
    }
    for path in old {
        t.check_path(&path)?;
        if let Err(e) = fs::remove_dir_all(&path) {
            t.log(&format!("left {}: {e}", path.display()));
        }
    }
    empty_dirs(&t.root().join(".staging"))
}
/// Removes empty directories only; foreign files and symlinks survive. One that cannot be removed
/// (Windows keeps a program's working folder) is only empty, so it is named and left.
pub(crate) fn empty_dirs(root: &Path) -> Result<()> {
    if !fs::symlink_metadata(root).is_ok_and(|m| m.is_dir()) {
        return Ok(());
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            empty_dirs(&entry.path())?;
        }
    }
    match fs::remove_dir(root) {
        Err(e)
            if !matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::DirectoryNotEmpty
            ) =>
        {
            eprintln!("Left folder {}: {e}", root.display());
        }
        _ => {}
    }
    Ok(())
}
/// Reports every remaining non-directory without following a symlink.
pub(crate) fn leftovers(root: &Path) -> Result<()> {
    if !root.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            leftovers(&entry.path())?;
        } else {
            eprintln!("Left user or unrecorded file: {}", entry.path().display());
        }
    }
    Ok(())
}
/// Takes the existing lock shared to read or cache files, or says that setup is changing them.
pub(crate) fn try_shared(root: &Path) -> Result<File> {
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(root.join(".lock"))?;
    match f.try_lock_shared() {
        Ok(()) => Ok(f),
        Err(fs::TryLockError::WouldBlock) => Err(Error::Busy),
        Err(fs::TryLockError::Error(e)) => Err(e.into()),
    }
}
/// Cleans known staging downloads after commit, leaving anything unrecognized.
pub(crate) fn clean_downloads(paths: &[PathBuf]) -> Result<()> {
    for p in paths {
        for path in [p.clone(), larch_fetch::part_path(p)] {
            match fs::remove_file(&path) {
                Ok(()) => txn::sync_parent(&path)?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        let mut tag = larch_fetch::part_path(p).into_os_string();
        tag.push(".etag");
        match fs::remove_file(PathBuf::from(tag)) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A finished install and an empty folder need no recovery; a journal or an empty record does.
    #[test]
    fn a_stopped_change_is_unfinished() {
        let root = env::temp_dir().join(format!("larch-unfinished-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let mut receipt = Receipt::empty(root.clone(), "stable".into());
        let write = |r: &Receipt| {
            fs::write(root.join("receipt.json"), serde_json::to_vec(r).unwrap()).unwrap()
        };
        assert!(!unfinished(&root));
        let cli = crate::txn::Component {
            version: "0.1.0".into(),
            flavour: "cpu".into(),
            dest: root.join("cli"),
            files: Vec::new(),
        };
        receipt.components.insert("cli".into(), cli);
        write(&receipt);
        assert!(!unfinished(&root));
        fs::write(root.join("journal.json"), "{}").unwrap();
        assert!(unfinished(&root));
        fs::remove_file(root.join("journal.json")).unwrap();
        receipt.components.clear();
        write(&receipt);
        assert!(unfinished(&root));
        fs::remove_dir_all(&root).unwrap();
    }
    #[test]
    fn staged_archives_count_once_and_only_from_transaction_folders() {
        let root = env::temp_dir().join(format!("larch-staged-{}", std::process::id()));
        for (path, size) in [
            ("1-2/cli.tar.zst", 40),
            ("1-2/app.tar.zst.part", 30),
            ("3-4/app.tar.zst.part", 20),
            ("mine/setup.tar.zst", 10),
        ] {
            let path = root.join(".staging").join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, vec![0; size]).unwrap();
        }
        let plan = ["cli", "app", "setup"].map(|n| (PathBuf::from(format!("{n}.tar.zst")), 35));
        // The whole cli archive is longer than this release's, so only its own size counts.
        assert_eq!(staged_bytes(&root, &plan).unwrap(), 35 + 30);
        assert_eq!(staged_bytes(&root.join("absent"), &plan).unwrap(), 0);
        fs::remove_dir_all(root).unwrap();
    }
}
