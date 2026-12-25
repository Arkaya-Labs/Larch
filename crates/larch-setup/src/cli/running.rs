use super::*;
use std::process::{Child, Command};
/// Moves this process's working folder out of the installation on Windows. Windows keeps a
/// process's working folder open, and no process can rename a folder another one works in (os
/// error 32). The Start menu shortcut starts the app in its own `app` folder and the app starts
/// `update --relaunch-app`, so this process, and the copy `restart` starts after it, would hold
/// the very folder the update moves aside. The temp folder is never part of a plan, and leaves an
/// uninstall free to remove the root.
pub(super) fn leave_install() -> Result<()> {
    if cfg!(windows) {
        env::set_current_dir(env::temp_dir())?;
    }
    Ok(())
}
/// Where a run copy holds its turn at the installation lock. Windows cannot give a lock to another
/// process, so between the parent's release and the copy's lock a second setup could take it, and
/// the copy then waited behind that one. The copy locks this file first, the parent keeps the
/// installation lock until it has, and a setup that finds the file locked is told setup is busy.
/// `clean_old` removes it.
// ponytail: Unix replaces the parent with the copy (`exec`), which lets the lock go the same way for
// an instant, with no parent left to wait; the copy plans from what it finds once it has the lock,
// so only the order of two setups can change there.
fn turn(root: &Path) -> PathBuf {
    root.join(".run/next")
}
/// This copy's turn, when its parent made one: held until it has the installation lock.
pub(super) fn take_turn(root: &Path) -> Result<Option<fs::File>> {
    match fs::File::options().read(true).write(true).open(turn(root)) {
        Ok(file) => {
            file.lock()?;
            Ok(Some(file))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}
/// Whether a run copy holds its turn. One that ended without the lock let go of it.
fn turn_taken(root: &Path) -> Result<bool> {
    let file = match fs::File::open(turn(root)) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    match file.try_lock_shared() {
        Ok(()) => Ok(false),
        Err(fs::TryLockError::WouldBlock) => Ok(true),
        Err(fs::TryLockError::Error(e)) => Err(e.into()),
    }
}
/// The installation lock without waiting: `Busy` too while a run copy other than this one
/// (`child`) has the next turn.
pub(super) fn acquire(root: &Path, child: bool) -> Result<Transaction> {
    let t = Transaction::acquire(root)?;
    if !child && turn_taken(t.root())? {
        return Err(Error::Busy);
    }
    Ok(t)
}
/// Runs from a stable copy before a transaction replaces setup itself; on Windows returns the
/// copy for the caller to wait on once it has released the lock, unless this is the installed
/// setup, which exits so its folder can be swapped.
pub(super) fn restart(
    t: &Transaction,
    txn: &str,
    os: Os,
    install: Option<&super::Command>,
    args: &Args,
) -> Result<Option<Child>> {
    let dir = t.root().join(".run");
    t.check_path(&dir)?;
    txn::create_dir_all(&dir)?;
    let exe = dir.join(format!(
        "larch-setup-{txn}{}",
        if os == Os::Windows { ".exe" } else { "" }
    ));
    t.check_path(&exe)?;
    let current = env::current_exe()?;
    let bytes = fs::read(&current)?;
    txn::atomic_write(&exe, &bytes)?;
    fs::set_permissions(&exe, fs::metadata(&current)?.permissions())?;
    fs::File::options()
        .read(true)
        .write(true)
        .open(&exe)?
        .sync_all()?;
    let mut command = Command::new(&exe);
    if let Some(super::Command::Install {
        cli,
        app,
        flavour,
        channel,
        version,
    }) = install
    {
        command.args(["install", "--interactive-install", "--channel", channel]);
        if *cli {
            command.arg("--cli");
        }
        if *app {
            command.arg("--app");
        }
        if let Some(f) = flavour {
            command.args(["--flavour", f]);
        }
        if let Some(v) = version {
            command.args(["--version", v]);
        }
        if args.bootstrap {
            command.arg("--bootstrap");
        }
        if args.yes {
            command.arg("--yes");
        }
        if args.json {
            command.arg("--json");
        }
    } else {
        command.args(env::args_os().skip(1));
    }
    command.args(["--txn-child", "--txn-id", txn]);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(command.exec().into())
    }
    #[cfg(windows)]
    {
        fs::File::create(turn(t.root()))?;
        let mut child = command.spawn()?;
        // A copy takes seconds to start when its first scan does; one that never says it is there
        // ends, or is let run as before.
        let limit = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !turn_taken(t.root())?
            && child.try_wait()?.is_none()
            && std::time::Instant::now() < limit
        {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let installed = fs::canonicalize(&current)?.starts_with(t.root());
        Ok((!installed).then_some(child))
    }
    #[cfg(not(any(unix, windows)))]
    {
        Err(Error::Refused("unsupported OS".into()))
    }
}
/// Waits for the copy `restart` started and exits with its status, so callers such as
/// install.ps1 see the transaction's result.
pub(super) fn forward(child: Option<Child>) -> Result<()> {
    if let Some(mut child) = child {
        let status = child.wait()?;
        if !status.success() {
            std::process::exit(status.code().unwrap_or(1));
        }
    }
    Ok(())
}
/// Removes only older setup copies, never a directory recursively.
pub(super) fn clean_old(t: &Transaction) -> Result<()> {
    let dir = t.root().join(".run");
    t.check_path(&dir.join("scope"))?;
    match fs::remove_file(turn(t.root())) {
        // Held open by another program, as an old copy below can be; no lock is on it, so it
        // holds up no later command.
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            t.log(&format!("left {}: {e}", turn(t.root()).display()));
        }
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    // None once the running setup's own file is gone, as after the uninstall it just finished.
    let current = fs::canonicalize(env::current_exe()?).ok();
    let entries = match fs::read_dir(&dir) {
        Ok(v) => v,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    for entry in entries {
        let e = entry?;
        let name = e.file_name().to_string_lossy().into_owned();
        // A copy, or the temporary file of one that was never finished (txn::atomic_write).
        let copy = name
            .rsplit_once(".larch-")
            .filter(|(_, rest)| rest.ends_with(".tmp"))
            .map_or(name.as_str(), |(copy, _)| copy);
        let stem = copy.strip_prefix("larch-setup-").and_then(|s| {
            if cfg!(windows) {
                s.strip_suffix(".exe")
            } else {
                Some(s)
            }
        });
        if stem.is_some_and(files::is_txn)
            && e.file_type()?.is_file()
            && fs::canonicalize(e.path()).ok() != current
        {
            match fs::remove_file(e.path()) {
                Ok(()) => txn::sync_parent(&e.path())?,
                // A copy still running (its window left open on Windows) cannot be deleted; it
                // goes on a later run, and must not stop this one. Logged, as an uninstall has no
                // later run and a Unix permission error is a real one.
                Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                    t.log(&format!("left {}: {err}", e.path().display()));
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(())
}
/// Deletes the running copy on Unix or schedules one-file Windows cleanup after exit.
pub(super) fn finish_uninstall(t: &Transaction) -> Result<()> {
    clean_old(t)?;
    let dir = t.root().join(".run");
    let Ok(exe) = fs::canonicalize(env::current_exe()?) else {
        return Ok(());
    };
    if exe.parent() != Some(dir.as_path()) {
        return Ok(());
    }
    #[cfg(unix)]
    {
        fs::remove_file(exe)?;
        txn::sync_parent(&dir.join("removed"))?;
        files::empty_dirs(&dir)?;
    }
    #[cfg(windows)]
    {
        // No recursive rmdir: only the run copy, then the folders if they are empty.
        crate::command::after_exit(
            "del /q \"%LARCH_RUN_FILE%\" & rmdir \"%LARCH_RUN_DIR%\" & rmdir \"%LARCH_ROOT%\"",
            &[
                ("LARCH_RUN_FILE", exe.as_os_str()),
                ("LARCH_RUN_DIR", dir.as_os_str()),
                ("LARCH_ROOT", t.root().as_os_str()),
            ],
        )?;
    }
    Ok(())
}
/// Relaunches the app after releasing the setup lock, including a transaction error marker.
pub(super) fn launch(app: &txn::Component, error: Option<&str>, roots: &Roots) -> Result<()> {
    let exe = if cfg!(target_os = "macos") {
        app.dest.join("Contents/MacOS/larch-desktop")
    } else {
        app.dest.join(if cfg!(windows) {
            "larch-desktop.exe"
        } else {
            "larch-desktop"
        })
    };
    let mut c = Command::new(exe);
    // The app starts where its Start menu shortcut starts it, not in setup's temp folder.
    #[cfg(windows)]
    c.current_dir(&app.dest);
    if let Some(txn) = error {
        c.args(["--setup-error", txn]);
    }
    roots.isolate(&mut c);
    c.env_remove("LARCH_RELEASES_TOKEN").spawn()?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    /// The installation lock is free for a moment while a run copy takes it over; a second setup
    /// that starts just then is told setup is busy, and does not go first.
    #[test]
    fn a_second_setup_never_takes_the_lock_a_run_copy_is_next_for() {
        let root = env::temp_dir().join(format!("larch-turn-{}", std::process::id()));
        fs::create_dir_all(root.join(".run")).unwrap();
        let busy = || matches!(acquire(&root, false), Err(Error::Busy));
        let parent = acquire(&root, false).unwrap();
        // No parent offered a turn, as on Unix: the copy only waits for the lock.
        assert!(take_turn(&root).unwrap().is_none());
        fs::File::create(turn(&root)).unwrap();
        assert!(!turn_taken(&root).unwrap());
        let next = take_turn(&root).unwrap().unwrap();
        assert!(turn_taken(&root).unwrap());
        drop(parent);
        assert!(busy());
        let copy = acquire(&root, true).unwrap();
        drop(next);
        assert!(busy());
        clean_old(&copy).unwrap();
        assert!(!turn(&root).exists());
        drop(copy);
        // A turn whose copy ended before it had the lock holds no one up.
        fs::File::create(turn(&root)).unwrap();
        drop(take_turn(&root).unwrap());
        drop(acquire(&root, false).unwrap());
        fs::remove_dir_all(&root).unwrap();
    }
    /// An update the app started from its own folder (a Start menu launch) can still move that
    /// folder aside.
    #[test]
    #[cfg(windows)]
    fn an_update_started_in_the_app_folder_can_move_it() {
        let root = env::temp_dir().join(format!("larch-cwd-{}", std::process::id()));
        let app = root.join("app");
        fs::create_dir_all(&app).unwrap();
        env::set_current_dir(&app).unwrap();
        // Working in the folder holds it, as in the 0.1.4 report (os error 32).
        assert!(fs::rename(&app, root.join("moved")).is_err());
        leave_install().unwrap();
        fs::rename(&app, root.join("moved")).unwrap();
        fs::remove_dir_all(&root).unwrap();
    }
}
