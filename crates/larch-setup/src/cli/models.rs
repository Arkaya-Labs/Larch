use super::*;
use manifest::CatalogModel;
use std::collections::BTreeSet;
fn index(roots: &Roots) -> Result<Vec<larch_fetch::IndexEntry>> {
    let data = roots.data_dir();
    if !data.join("models").exists() {
        return Ok(vec![]);
    }
    larch_fetch::index_read(&data).map_err(|e| Error::Refused(format!("model index: {e}")))
}
/// The catalog models this machine's memory can run.
pub(super) fn fitting(manifest: &Manifest, memory: u64) -> Vec<&CatalogModel> {
    manifest
        .models
        .iter()
        .filter(|m| m.min_mem_gb.saturating_mul(1024 * 1024 * 1024) <= memory)
        .collect()
}
/// The memory models get on the graphics this choice uses. A Mac shares all of its memory, and the
/// catalog's `min_mem_gb` already says which Macs a model suits.
pub(super) fn graphics_memory(choice: &detect::Choice, machine: &detect::Machine) -> u64 {
    match (choice.flavour.as_str(), &choice.gpu) {
        ("metal", _) => machine.memory,
        ("cpu", _) | (_, None) => 0,
        (_, Some(gpu)) => gpu.memory,
    }
}
/// Lists a fitting catalog with an explicit skip and license acknowledgement.
pub(super) fn pick(
    manifest: &Manifest,
    memory: u64,
    graphics: u64,
) -> Result<Option<CatalogModel>> {
    let fitting = fitting(manifest, memory);
    if fitting.is_empty() {
        return Ok(None);
    }
    let first = manifest::first_model(fitting.iter().copied(), graphics);
    for (n, m) in fitting.iter().enumerate() {
        eprintln!(
            "{}: {} ({} bytes, {} GiB memory){}",
            n + 1,
            m.display,
            m.size,
            m.min_mem_gb,
            if first.is_some_and(|f| std::ptr::eq(f, *m)) {
                ", recommended for this computer"
            } else {
                ""
            }
        );
    }
    eprint!("0: Skip\nModel [Skip]: ");
    io::stderr().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    if matches!(line.trim(), "" | "0" | "Skip" | "skip") {
        return Ok(None);
    }
    let n = line
        .trim()
        .parse::<usize>()
        .map_err(|_| Error::Refused("choose a model number or Skip".into()))?;
    let m = fitting
        .get(n.wrapping_sub(1))
        .ok_or_else(|| Error::Refused("model choice is out of range".into()))?;
    if ask(&format!(
        "License: {}. Accept and download {} after commit?",
        m.license_url, m.display
    ))? {
        Ok(Some((*m).clone()))
    } else {
        Ok(None)
    }
}
/// Downloads only a revision-pinned licensed catalog file, then updates index and receipt.
pub(super) fn get(
    t: &Transaction,
    roots: &Roots,
    m: &CatalogModel,
    yes: bool,
    json: bool,
) -> Result<()> {
    manifest::relative_path(&m.file)?;
    if m.revision.len() != 40 || !m.revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::Refused(
            "catalog revision is not pinned; ask the release owner for a pinned catalog".into(),
        ));
    }
    if !m.repo.split('/').all(|s| {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_ .".contains(&b))
            && !s.contains(' ')
    }) || m.repo.split('/').count() != 2
    {
        return Err(Error::Refused("invalid catalog repository".into()));
    }
    eprintln!("License: {}", m.license_url);
    if !yes && !ask("Accept this license and download?")? {
        return Ok(());
    }
    let data = roots.data_dir();
    let dest = data.join("models").join(manifest::relative_path(&m.file)?);
    txn::create_dir_all(dest.parent().unwrap())?;
    let url = format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        m.repo, m.revision, m.file
    );
    let mut progress = progress(json, "model", m.size);
    // A model an earlier install or the app already downloaded is checked and recorded, not fetched
    // again: these are up to 30 GB.
    if fs::metadata(&dest).is_ok_and(|f| f.is_file() && f.len() == m.size)
        && larch_fetch::sha256_file(&dest).is_ok_and(|h| h.eq_ignore_ascii_case(&m.sha256))
    {
        progress(m.size, m.size);
    } else {
        larch_fetch::download(&url, None, &dest, &m.sha256, m.size, progress)
            .map_err(|e| Error::Refused(format!("model download: {e}")))?;
    }
    larch_fetch::index_add(
        &data,
        larch_fetch::IndexEntry {
            file: dest.to_string_lossy().into_owned(),
            repo: m.repo.clone(),
            revision: m.revision.clone(),
            sha256: m.sha256.clone(),
            size: m.size,
            alias: None,
        },
    )
    .map_err(|e| Error::Refused(format!("model index: {e}")))?;
    if let Some(mut receipt) = t.receipt()? {
        receipt.models.retain(|e| e.file != dest.to_string_lossy());
        receipt.models.push(txn::Model {
            file: dest.to_string_lossy().into_owned(),
            repo: m.repo.clone(),
            revision: m.revision.clone(),
            sha256: m.sha256.clone(),
        });
        txn::atomic_write(
            &t.root().join("receipt.json"),
            &serde_json::to_vec(&receipt)?,
        )?;
    }
    Ok(())
}
/// Handles model commands under the installation lock; components never roll back on download errors.
pub(super) fn command(
    command: &ModelCommand,
    roots: &Roots,
    root: &Path,
    args: &Args,
) -> Result<()> {
    match command {
        ModelCommand::List => {
            let _guard = files::try_shared(root)?;
            let client = Client::from_env()?;
            for m in saved(&client, root)?.models {
                println!(
                    "{} {} {} bytes license={}",
                    m.file, m.display, m.size, m.license_url
                );
            }
            Ok(())
        }
        ModelCommand::Get { file } => {
            let t = acquire(root, args.txn_child, args.txn_child)?;
            if cfg!(windows) && !args.txn_child {
                let child = running::restart(&t, &id(), Os::current()?, None, args)?;
                drop(t);
                return running::forward(child);
            }
            begin(&t, roots, args.json)?;
            let _machine = detect::detect_machine()?;
            let client = Client::from_env()?;
            let manifest = saved(&client, t.root())?;
            let m = manifest
                .models
                .iter()
                .find(|m| &m.file == file)
                .ok_or_else(|| Error::Refused("file is not in the signed model catalog".into()))?;
            get(&t, roots, m, args.yes, args.json)
        }
    }
}
/// The path an index entry or a receipt names; a relative one is under `models`.
fn model_path(models: &Path, file: &str) -> Result<PathBuf> {
    let p = PathBuf::from(file);
    Ok(if p.is_absolute() {
        p
    } else {
        models.join(manifest::relative_path(file)?)
    })
}
/// Whether the folder holding `p` really is in `dir`, not reached through a link out of it.
fn inside(dir: &Path, p: &Path) -> bool {
    let real = |p: &Path| fs::canonicalize(p).ok();
    match (p.parent().and_then(real), real(dir)) {
        (Some(parent), Some(dir)) => parent.starts_with(dir),
        _ => false,
    }
}
/// Whether a purge deletes the model at `p`: one in the data directory's own models folder. One
/// Larch only lists, in another app's folder or behind a link, stays.
fn purges(data: &Path, p: &Path) -> bool {
    p.starts_with(data.join("models")) && inside(data, p)
}
/// Bytes of the recorded models a purge deletes.
pub(super) fn data_size(roots: &Roots) -> Result<u64> {
    let data = roots.data_dir();
    let mut size = 0;
    for e in index(roots)? {
        if purges(&data, &model_path(&data.join("models"), &e.file)?) {
            size += e.size;
        }
    }
    Ok(size)
}
/// Asks the one installation-data question with a default of keeping everything.
pub(super) fn ask_purge(roots: &Roots) -> Result<bool> {
    let size = data_size(roots)?;
    ask(&format!(
        "Also delete your data: models {:.2} GB, chats, memory, logs and Larch's settings at {}?",
        size as f64 / 1e9,
        roots.data_dir().display()
    ))
}
/// Deletes `path`, a folder with everything in it, never through a link. What cannot be deleted is
/// added to `left`, and the rest still goes.
fn delete(path: &Path, left: &mut Vec<String>) {
    let result = match fs::symlink_metadata(path) {
        Ok(m) if m.is_dir() => fs::remove_dir_all(path).or_else(|_| {
            for entry in fs::read_dir(path)? {
                delete(&entry?.path(), left);
            }
            match fs::remove_dir(path) {
                // The files in it are in `left`.
                Err(e) if e.kind() == io::ErrorKind::DirectoryNotEmpty => Ok(()),
                other => other,
            }
        }),
        Ok(_) => fs::remove_file(path),
        Err(e) => Err(e),
    };
    match result.and_then(|()| txn::sync_parent(path)) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => {
            left.push(format!("{}: {e}", path.display()));
        }
        _ => {}
    }
}
fn unknown(dir: &Path, known: &BTreeSet<PathBuf>, out: &mut Vec<PathBuf>) -> Result<()> {
    if !fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let e = entry?;
        let p = e.path();
        if known.contains(&p) {
            continue;
        }
        if e.file_type()?.is_dir() {
            unknown(&p, known, out)?;
        } else {
            out.push(p);
        }
    }
    Ok(())
}
/// What Larch writes in the data directory (the CLI, agent, app and task service), which a purge
/// deletes whole without naming its files. Not `dashboard`: docs/dashboard.md promises its files are
/// named in the plan and deleted only on a yes, so they are unrecognized here. Nor `unsaved`: the
/// user's own edits, which are nowhere else. The full text of the statements the dashboard read is a
/// cache, as `agent`'s is.
const TREES: [&str; 29] = [
    // The Hugging Face sign-in token.
    "hf-token.json",
    "chat",
    "agent",
    "memory",
    "logs",
    "doc-cache",
    "spill",
    "runtime-service",
    "settings.json",
    "desktop.json",
    "mcp.json",
    "mcp-auth.json",
    "mcp.lock",
    "mcp-auth.lock",
    "mcp-logs",
    "dashboard/text",
    // Copies set aside when they could not be read (mcp.rs, prefs.rs), and "Faster on this
    // computer"'s model copies (faster.rs), as big as the models.
    "mcp.json.bad",
    "desktop.json.bad",
    "faster",
    // The PDF table readers setup installs (tables.rs), its record of them, a download of them
    // that has not moved into place, and readers it found there and kept (tables::KEPT).
    "docling",
    "indra",
    tables::RECORD,
    tables::STAGING,
    "docling.before-setup",
    "indra.before-setup",
    // The scan reader setup installs (scans.rs), what it is put together in, and one it kept.
    scans::READER,
    scans::STAGING,
    scans::KEPT,
    scans::INPUTS,
];
/// Every recorded model file: the index's and the receipt's.
fn recorded(roots: &Roots, receipt: Option<&Receipt>) -> Result<BTreeSet<PathBuf>> {
    let models = roots.data_dir().join("models");
    let mut files = BTreeSet::new();
    for e in index(roots)? {
        files.insert(model_path(&models, &e.file)?);
    }
    for m in receipt.iter().flat_map(|r| &r.models) {
        files.insert(model_path(&models, &m.file)?);
    }
    Ok(files)
}
/// What a purge deletes without naming each file: the model index, the data trees, later copies of
/// the app's unreadable settings (`desktop.json.bad2` and so on), and a failed download's `.part` and
/// `.part.etag` (larch_fetch::part_path) anywhere under `models`.
fn known(data: &Path) -> Result<BTreeSet<PathBuf>> {
    let models = data.join("models");
    let mut known = BTreeSet::from([models.join("index.json"), models.join(".index.lock")]);
    known.extend(TREES.map(|name| data.join(name)));
    // The app numbers them from 2, each time the first name that is free.
    let copies = (2..).map(|n| data.join(format!("desktop.json.bad{n}")));
    known.extend(copies.take_while(|p| p.exists()));
    let mut files = Vec::new();
    unknown(&models, &known, &mut files)?;
    known.extend(files.into_iter().filter(|p| {
        let name = p.to_string_lossy();
        name.ends_with(".part") || name.ends_with(".part.etag")
    }));
    Ok(known)
}
/// Prints the plan's purge lines: what it deletes from the data directory, then each file setup does
/// not recognize. A purge asks nothing after the plan's one question, so it deletes only these, and
/// none under --yes, as no one has read their names; returns the ones it deletes.
pub(super) fn plan_purge(
    roots: &Roots,
    receipt: Option<&Receipt>,
    yes: bool,
) -> Result<Vec<PathBuf>> {
    eprintln!(
        "Delete your data at {}: models {:.2} GB, chats, memory, logs and Larch's settings",
        roots.data_dir().display(),
        data_size(roots)? as f64 / 1e9
    );
    let found = unrecognized(roots, receipt)?;
    for p in &found {
        // A symlink goes as a link: what it points to stays.
        let kind = if fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink()) {
            "link (not what it points to)"
        } else {
            "file"
        };
        if yes {
            eprintln!(
                "Keep unrecognized {kind} {}: --yes never deletes one",
                p.display()
            );
        } else {
            eprintln!("Delete unrecognized {kind} {}", p.display());
        }
    }
    Ok(if yes { Vec::new() } else { found })
}
/// Files in the data directory setup does not recognize (not a recorded model, the index or a data
/// tree), which the plan names before its one question.
fn unrecognized(roots: &Roots, receipt: Option<&Receipt>) -> Result<Vec<PathBuf>> {
    let data = roots.data_dir();
    let mut known = known(&data)?;
    known.extend(recorded(roots, receipt)?);
    let mut out = Vec::new();
    unknown(&data, &known, &mut out)?;
    Ok(out)
}
/// The files a purge that was agreed to deletes by name, in setup's folder from before the
/// uninstall changes anything until the purge is done: a run stopped between them is finished by
/// the next command (`begin`), which has neither the old receipt nor the user's answer.
pub(super) const PURGE: &str = "purge.json";
/// Records the purge of `named` and the models of `receipt`.
pub(super) fn record_purge(
    t: &Transaction,
    roots: &Roots,
    receipt: Option<&Receipt>,
    named: &[PathBuf],
) -> Result<()> {
    let data = roots.data_dir();
    let mut files = recorded(roots, receipt)?;
    files.retain(|p| purges(&data, p));
    files.extend(named.iter().cloned());
    let path = t.root().join(PURGE);
    t.check_path(&path)?;
    txn::atomic_write(&path, &serde_json::to_vec(&files)?)
}
/// The files of a purge that was stopped; None where there is none to finish.
pub(super) fn purge_left(t: &Transaction) -> Result<Option<Vec<PathBuf>>> {
    let path = t.root().join(PURGE);
    t.check_path(&path)?;
    match fs::read(&path) {
        Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}
/// Drops the record of a purge whose uninstall was undone.
pub(super) fn forget_purge(t: &Transaction) -> Result<()> {
    match fs::remove_file(t.root().join(PURGE)) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}
/// Purges recorded model files and the data trees, and of the unrecognized files only those in
/// `named`, the ones the plan named and the user agreed to; any other is left and reported. A file
/// that cannot be deleted does not stop the rest: they are all named in the error.
pub(super) fn purge(
    roots: &Roots,
    receipt: Option<&Receipt>,
    named: &[PathBuf],
    json: bool,
) -> Result<()> {
    let data = roots.data_dir();
    if !data.exists() {
        return Ok(());
    }
    let mut left = Vec::new();
    let mut in_place = Vec::new();
    for p in recorded(roots, receipt)? {
        if !purges(&data, &p) {
            if p.exists() {
                in_place.push(p);
            }
        } else if fs::symlink_metadata(&p).is_ok_and(|m| m.is_dir()) {
            eprintln!("Left unexpected model directory: {}", p.display());
        } else {
            delete(&p, &mut left);
        }
    }
    for p in in_place {
        let message = format!("Left model outside the data directory: {}", p.display());
        eprintln!("{message}");
        emit_warning(json, &message);
    }
    // The index and its lock go too (reading the index made the lock), so nothing of Larch's is left;
    // a symlinked models folder keeps its index with the models left outside the data directory.
    for p in known(&data)?.iter().filter(|p| inside(&data, p)) {
        delete(p, &mut left);
    }
    // The files the plan named and the user approved; one that has since become a folder, or is
    // reached through a symlink out of the data directory, is left, and reported with the rest.
    for p in named
        .iter()
        .filter(|p| inside(&data, p) && !fs::symlink_metadata(p).is_ok_and(|m| m.is_dir()))
    {
        delete(p, &mut left);
    }
    files::empty_dirs(&data)?;
    files::leftovers(&data)?;
    if left.is_empty() {
        Ok(())
    } else {
        Err(Error::DataLeft(left.join("; ")))
    }
}
