//! Command-line coordination keeps planning pure and commits components before optional models.
pub(crate) mod files;
mod models;
mod running;
mod scans;
mod tables;
mod window;
use crate::{
    detect::{self, Os},
    effects::{self, Effects, Roots},
    fetch::Client,
    manifest::{self, Error, Manifest, Result},
    plan::{self, Paths, Request},
    selftest::{Limits, SystemHooks},
    txn::{self, Journal, Receipt, Transaction},
    unpack,
};
use clap::{Parser, Subcommand};
use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
#[derive(Parser)]
#[command(
    name = "larch-setup",
    version,
    about = "Install and maintain Larch for this user"
)]
struct Args {
    #[arg(long, global = true)]
    yes: bool,
    #[arg(long, global = true)]
    json: bool,
    /// Show the plan and stop before changing anything; an interrupted change is still recovered.
    #[arg(long, global = true)]
    dry_run: bool,
    #[arg(long, global = true, hide = true)]
    bootstrap: bool,
    #[arg(long, global = true, hide = true)]
    txn_child: bool,
    #[arg(long, global = true, hide = true)]
    txn_id: Option<String>,
    #[arg(long, global = true, hide = true)]
    interactive_install: bool,
    #[command(subcommand)]
    command: Option<Command>,
}
#[derive(Subcommand)]
enum Command {
    Install {
        #[arg(long)]
        cli: bool,
        #[arg(long)]
        app: bool,
        #[arg(long)]
        flavour: Option<String>,
        /// Release channel: stable, or candidate for testers.
        #[arg(long, env = "LARCH_SETUP_CHANNEL", default_value = "stable")]
        channel: String,
        #[arg(long)]
        version: Option<String>,
    },
    Modify {
        #[arg(long,value_parser=["cli","app"],num_args=1..)]
        add: Vec<String>,
        #[arg(long,value_parser=["cli","app"],num_args=1..)]
        remove: Vec<String>,
    },
    Repair,
    Update {
        #[arg(long)]
        check: bool,
        #[arg(long)]
        relaunch_app: bool,
    },
    Rollback {
        #[arg(value_parser=["cli","app","setup"])]
        component: String,
    },
    Uninstall {
        #[arg(value_parser=["cli","app"])]
        component: Option<String>,
        #[arg(long)]
        purge: bool,
    },
    Status,
    /// Finish or undo a change that was stopped, then print the installed state as `status` does.
    #[command(hide = true)]
    Recover,
    /// Open the installer window from this release's signed setup package.
    Window {
        /// Release channel: stable, or candidate for testers.
        #[arg(long, env = "LARCH_SETUP_CHANNEL", default_value = "stable")]
        channel: String,
    },
    Pin {
        version: String,
    },
    Unpin,
    Model {
        #[command(subcommand)]
        command: ModelCommand,
    },
    /// The PDF table readers, Docling and Indra OCR's tiny models: an optional download.
    Tables {
        #[command(subcommand)]
        command: TablesCommand,
    },
    /// PaddleOCR-VL, the reader of scanned pages for /meta-analysis: an optional download on
    /// Apple silicon Macs.
    Scans {
        #[command(subcommand)]
        command: ScansCommand,
    },
}
#[derive(Subcommand)]
enum ModelCommand {
    List,
    Get { file: String },
}
#[derive(Subcommand)]
enum TablesCommand {
    /// Install the saved release's table readers in the data directory, or check the ones there.
    Get,
}
#[derive(Subcommand)]
enum ScansCommand {
    /// Download PaddleOCR-VL into the data directory, each file checked against its pin.
    Get,
}
/// One line for the installer window under --json, whose stdout carries nothing else.
fn emit(json: bool, value: serde_json::Value) {
    if json {
        println!("{value}");
    }
}
/// What the user should know about a change that went through: text already printed on stderr.
fn emit_warning(json: bool, message: &str) {
    emit(
        json,
        serde_json::json!({"event": "warning", "message": message}),
    );
}
/// Download progress as `event` lines, at most one per whole percent.
fn progress(json: bool, component: &str, total: u64) -> impl FnMut(u64, u64) -> bool {
    let component = component.to_owned();
    let mut shown = None;
    move |done, _| {
        let percent = done.saturating_mul(100).checked_div(total).unwrap_or(100);
        if shown != Some(percent) {
            shown = Some(percent);
            emit(
                json,
                serde_json::json!({"event": "download", "component": component, "done": done, "total": total}),
            );
        }
        true
    }
}
/// A default-No answer is safe for EOF, redirected input and unattended runs.
fn ask(question: &str) -> Result<bool> {
    eprint!("{question} [y/n] ");
    io::stderr().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(matches!(
        line.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}
fn id() -> String {
    format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    )
}
fn request(command: &Command) -> Result<Request> {
    Ok(match command {
        Command::Install {
            cli,
            app,
            channel,
            version,
            ..
        } => Request::Install {
            cli: *cli,
            app: *app,
            channel: channel.clone(),
            version: version.clone(),
        },
        Command::Modify { add, remove } => Request::Modify {
            add: add.clone(),
            remove: remove.clone(),
        },
        Command::Repair => Request::Repair,
        Command::Update { .. } => Request::Update,
        Command::Rollback { component } => Request::Rollback {
            component: component.clone(),
        },
        Command::Uninstall { component, purge } => Request::Uninstall {
            component: component.clone(),
            purge: *purge,
        },
        Command::Pin { version } => Request::Pin(version.clone()),
        Command::Unpin => Request::Unpin,
        _ => {
            return Err(Error::Refused(
                "this command does not mutate an installation".into(),
            ));
        }
    })
}
/// How long an update waits for the app that asked for it to quit, and setup's copy for the setup
/// that started it. Past it something else, such as `larch serve` in a terminal, keeps the
/// installation in use and may for days, while the app stays closed.
const QUIT: Duration = Duration::from_secs(30);
/// How long any other command waits: an update check or a download that is only starting holds the
/// lock for a moment.
const MOMENT: Duration = Duration::from_secs(1);
/// The installation lock for this command, or with `child` for the copy of setup that runs it;
/// `wait` waits for it `QUIT` long.
fn acquire(root: &Path, wait: bool, child: bool) -> Result<Transaction> {
    // Held until this copy has the lock its parent lets go. The wait starts once it has its turn.
    let _turn = if child {
        running::take_turn(root)?
    } else {
        None
    };
    let quit = QUIT;
    #[cfg(any(test, feature = "test-roots"))]
    let quit = env::var("LARCH_SETUP_TEST_WAIT_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(quit, Duration::from_millis);
    let deadline = Instant::now() + if wait { quit } else { MOMENT };
    let mut shown = false;
    loop {
        match running::acquire(root, child) {
            Err(Error::Busy) if Instant::now() < deadline => {
                if wait && !shown {
                    eprintln!("Waiting for the app and installation lock to close");
                    shown = true;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(Error::Busy) => {
                let mut holders = effects::holders(root, Os::current()?)?;
                // This very program can run from the installation, as can a setup window that waits
                // for the user. Neither is what the user has to close.
                holders.retain(|h| {
                    !h.name.starts_with("larch-setup") && !h.name.starts_with("larch-installer")
                });
                if holders.is_empty() {
                    return Err(Error::Busy);
                }
                return Err(Error::InUse(
                    holders
                        .iter()
                        .map(|h| format!("{} (pid {})", h.name, h.pid))
                        .collect::<Vec<_>>()
                        .join(", "),
                ));
            }
            other => return other,
        }
    }
}
fn hooks(
    to: Receipt,
    previous: Option<Receipt>,
    txn: String,
    roots: &Roots,
) -> Result<SystemHooks> {
    Ok(SystemHooks::new(
        to,
        previous,
        txn,
        roots.clone(),
        Effects::from_env()?,
        Limits::default(),
    ))
}
fn recover(t: &Transaction, roots: &Roots, json: bool) -> Result<()> {
    let path = t.root().join("journal.json");
    if !path.exists() {
        return Ok(());
    }
    let j: Journal = serde_json::from_slice(&fs::read(path)?)?;
    let mut h = hooks(j.to.clone(), t.receipt()?, j.txn.clone(), roots)?;
    let direction = t.recover(&mut h, unpack::staged_ok)?;
    for warning in h.report_warnings() {
        emit_warning(json, &warning);
    }
    eprintln!("Recovered transaction {}: {direction:?}", j.txn);
    Ok(())
}
/// Settles what an earlier run left, before a new change: finishes or undoes a transaction that was
/// stopped, and finishes an uninstall that has removed every component but not its own records, or
/// not all of the data it was to purge.
/// Returns the installed state, and whether it finished an uninstall.
fn begin(t: &Transaction, roots: &Roots, json: bool) -> Result<(Option<Receipt>, bool)> {
    running::clean_old(t)?;
    recover(t, roots, json)?;
    files::clean_staging(t, roots, None)?;
    let receipt = t.receipt()?;
    let purge = models::purge_left(t)?;
    match &receipt {
        // The uninstall was undone, and its purge with it.
        Some(r) if !r.components.is_empty() => {
            models::forget_purge(t)?;
            return Ok((receipt, false));
        }
        None if purge.is_none() => return Ok((None, false)),
        _ => {}
    }
    if let Some(files) = purge
        && let Err(e) = models::purge(roots, None, &files, json)
    {
        emit_warning(json, &e.to_string());
    }
    cleanup_install(t, roots)?;
    eprintln!("Finished removing Larch");
    Ok((None, true))
}
fn saved(client: &Client, root: &Path) -> Result<Manifest> {
    client.saved(
        &fs::read(root.join("manifest.json"))?,
        &fs::read_to_string(root.join("manifest.minisig"))?,
    )
}
fn store_release(
    paths: &Paths,
    release: &crate::fetch::Release,
    plan: &mut plan::Plan,
) -> Result<()> {
    for (name, bytes) in [
        ("manifest.json", release.body.clone()),
        ("manifest.minisig", release.signature.as_bytes().to_vec()),
    ] {
        let live = paths.root.join(name);
        if paths.existing.contains(&live) {
            plan.steps.push(txn::Step::Rename {
                from: live.clone(),
                to: paths
                    .root
                    .join(".trash")
                    .join(&paths.txn)
                    .join(format!("release-cache-{name}")),
            });
        }
        let staged = paths
            .root
            .join(".staging")
            .join(&paths.txn)
            .join("release")
            .join(name);
        plan.metadata.push((staged.clone(), bytes));
        plan.steps.push(txn::Step::Rename {
            from: staged,
            to: live,
        });
    }
    Ok(())
}
fn archive_path(p: &Paths, name: &str, c: &txn::Component) -> Result<PathBuf> {
    let file = format!("{name}-{}-{}-{}.tar.zst", p.target, c.flavour, c.version);
    manifest::relative_path(&file)?;
    Ok(p.root.join(".staging").join(&p.txn).join(file))
}
/// Moves what earlier runs downloaded of this plan into its own staging folder, then deletes
/// everything else they staged, before the free space is measured.
fn reuse(t: &Transaction, p: &Paths, plan: &plan::Plan, roots: &Roots) -> Result<()> {
    for (name, a) in &plan.downloads {
        let archive = archive_path(p, name, &plan.to.components[name])?;
        t.check_path(&archive)?;
        txn::create_dir_all(archive.parent().unwrap())?;
        files::resume(t, &archive, a)?;
    }
    files::clean_staging(t, roots, Some(&p.txn))
}
/// Free space at `at`, with the plan's archives already in staging counted as free: the plan's
/// total still has them.
fn free_space(at: &Path, p: &Paths, plan: &plan::Plan) -> Result<u64> {
    let mut names = Vec::new();
    for (name, a) in &plan.downloads {
        let archive = archive_path(p, name, &plan.to.components[name])?;
        names.push((archive.file_name().unwrap().into(), a.size));
    }
    Ok(detect::free_space(at)?.saturating_add(files::staged_bytes(&p.root, &names)?))
}
fn stage(
    t: &Transaction,
    p: &Paths,
    plan: &plan::Plan,
    client: &mut Client,
    os: Os,
    json: bool,
) -> Result<Vec<PathBuf>> {
    let mut archives = Vec::new();
    for (name, a) in &plan.downloads {
        let c = &plan.to.components[name];
        let archive = archive_path(p, name, c)?;
        t.check_path(&archive)?;
        txn::create_dir_all(archive.parent().unwrap())?;
        if !fs::metadata(&archive).is_ok_and(|m| m.len() == a.size)
            || !larch_fetch::sha256_file(&archive).is_ok_and(|h| h.eq_ignore_ascii_case(&a.sha256))
        {
            client.download(a, &archive, progress(json, name, a.size))?;
        }
        emit(
            json,
            serde_json::json!({"event": "unpack", "component": name}),
        );
        let dest = p.stage(name, os);
        t.check_path(&dest)?;
        unpack::unpack(&archive, a, &dest)?;
        archives.push(archive);
    }
    for (path, bytes) in &plan.metadata {
        t.check_path(path)?;
        txn::create_dir_all(path.parent().unwrap())?;
        txn::atomic_write(path, bytes)?;
    }
    Ok(archives)
}
/// Removes setup's own records of an installation whose components are gone, the receipt last, so
/// that a run stopped here is finished by the next one.
fn cleanup_install(t: &Transaction, roots: &Roots) -> Result<()> {
    files::clean_staging(t, roots, Some(""))?;
    for name in [
        "manifest.json",
        "manifest.minisig",
        "check-cache.json",
        "check-cache.lock",
        "setup.log",
        "setup.log.1",
        "setup.log.2",
        "setup.log.3",
        "setup.log.lock",
        "receipt.json.tmp",
        "journal.json.tmp",
        models::PURGE,
        "receipt.json",
    ] {
        let p = t.root().join(name);
        t.check_path(&p)?;
        match fs::symlink_metadata(&p) {
            Ok(m) if !m.is_dir() => {
                fs::remove_file(&p)?;
                txn::sync_parent(&p)?;
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    // The programs an uninstall removed: it can be stopped while it deletes them.
    let trash = t.root().join(".trash");
    t.check_path(&trash)?;
    if let Err(e) = fs::remove_dir_all(&trash)
        && e.kind() != io::ErrorKind::NotFound
    {
        eprintln!("Left folder {}: {e}", trash.display());
    }
    // The components' folders, and those setup worked in. The lock keeps the root itself.
    files::empty_dirs(t.root())?;
    if cfg!(target_os = "macos") {
        let applications = roots.home.join("Applications");
        files::empty_dirs(&applications.join("Larch.app"))?;
        files::empty_dirs(&applications.join(".larch-staging"))?;
    }
    Ok(())
}
/// The end of an uninstall: the data when `purge` names the unrecognized files to delete with it,
/// setup's own records, then its folder. The records go after the data, so that a run stopped here
/// is finished by the next one. They go even if some of the data stays, which is reported last.
fn leave(
    t: Transaction,
    old: Option<&Receipt>,
    roots: &Roots,
    purge: Option<&[PathBuf]>,
    json: bool,
) -> Result<()> {
    let purged = purge.map_or(Ok(()), |files| models::purge(roots, old, files, json));
    cleanup_install(&t, roots)?;
    running::finish_uninstall(&t)?;
    let root = t.root().to_owned();
    fs::remove_file(root.join(".lock"))?;
    drop(t);
    files::empty_dirs(&root)?;
    files::leftovers(&root)?;
    purged
}
/// An uninstall with no component left to remove: one that was stopped and `begin` finished, or a
/// purge of the data an earlier uninstall kept.
fn uninstall_rest(
    t: Transaction,
    roots: &Roots,
    args: &Args,
    purge: bool,
    finished: bool,
) -> Result<()> {
    if !purge && !finished {
        return Err(Error::Refused("nothing is installed".into()));
    }
    let purge = purge || (!args.yes && !args.dry_run && models::ask_purge(roots)?);
    let files = if purge {
        models::plan_purge(roots, None, args.yes)?
    } else {
        Vec::new()
    };
    if args.dry_run {
        return Ok(());
    }
    if purge && !args.yes && !ask("Apply this plan?")? {
        eprintln!("Nothing changed.");
        return Ok(());
    }
    if purge {
        models::record_purge(&t, roots, None, &files)?;
    }
    leave(t, None, roots, purge.then_some(files.as_slice()), args.json)
}
/// The review screen's line under --dry-run --json: the plan's sizes, the hardware choice, the
/// models that fit and the table readers on offer.
fn review(
    plan: &plan::Plan,
    choice: &detect::Choice,
    manifest: &Manifest,
    machine: &detect::Machine,
    roots: &Roots,
    root: &Path,
    paths: &Paths,
) -> Result<serde_json::Value> {
    let components: serde_json::Map<_, _> = plan
        .downloads
        .iter()
        .map(|(name, a)| {
            let unpack = a.files.iter().map(|f| f.2).sum::<u64>();
            (
                name.clone(),
                serde_json::json!({"download": a.size, "unpack": unpack}),
            )
        })
        .collect();
    let order: Vec<_> = plan.downloads.iter().map(|(name, _)| name).collect();
    let fitting = models::fitting(manifest, machine.memory);
    let graphics = models::graphics_memory(choice, machine);
    let first = manifest::first_model(fitting.iter().copied(), graphics);
    Ok(serde_json::json!({
        "version": manifest.version,
        "flavour": choice.flavour,
        "gpu": choice.gpu,
        "why": choice.why,
        "gpu_memory": graphics,
        "components": components,
        // `components` is sorted by name; this is the order they download in.
        "order": order,
        "download": plan.download_size,
        "required": plan.required_space()?,
        "free": free_space(root, paths, plan)?,
        "root": root,
        "data": roots.data_dir(),
        "data_size": models::data_size(roots)?,
        "models": fitting,
        "first_model": first.map(|m| &m.file),
        // The readers' download, the bytes they take once installed, and the free space their
        // install needs at most (tables::required).
        "tables": match tables::offered(manifest, &machine.target) {
            Some((a, unpacked)) => serde_json::json!({
                "download": a.size,
                "unpacked": unpacked,
                "required": tables::required(a, unpacked)?,
                "installed": tables::installed(roots, a)?,
            }),
            None => serde_json::Value::Null,
        },
        // The scan reader, offered on Apple silicon Macs (scans::offered), in the same sizes.
        "scans": scans::offered(roots),
    }))
}
fn mutate(
    args: &Args,
    command: &Command,
    roots: &Roots,
    root: &Path,
    flavour: Option<&str>,
    interactive: bool,
) -> Result<()> {
    let relaunch = matches!(
        command,
        Command::Update {
            relaunch_app: true,
            ..
        }
    );
    // The app quit to be updated, so it must come back however the update ends, even when it could
    // not start: read before the lock, as the receipt is replaced whole.
    let app = relaunch
        .then(|| files::receipt(root).ok().flatten())
        .flatten()
        .and_then(|r| r.components.get("app").cloned());
    let txn = args.txn_id.clone().unwrap_or_else(id);
    let outcome = change(args, command, roots, root, flavour, interactive, &txn);
    // On Windows the copy `change` started has relaunched it, unless none could be started.
    let handed_over = cfg!(windows) && !args.txn_child && !args.dry_run;
    if let Some(app) = app
        && (outcome.is_err() || !handed_over)
    {
        running::launch(&app, outcome.is_err().then_some(txn.as_str()), roots)?;
    }
    outcome
}
fn change(
    args: &Args,
    command: &Command,
    roots: &Roots,
    root: &Path,
    flavour: Option<&str>,
    interactive: bool,
    txn: &str,
) -> Result<()> {
    let mut req = request(command)?;
    let relaunch = matches!(
        command,
        Command::Update {
            relaunch_app: true,
            ..
        }
    );
    running::leave_install()?;
    let t = acquire(root, relaunch || args.txn_child, args.txn_child)?;
    let os = Os::current()?;
    if cfg!(windows) && !args.txn_child && !args.dry_run {
        let child = running::restart(
            &t,
            txn,
            os,
            if interactive { Some(command) } else { None },
            args,
        )?;
        drop(t);
        return running::forward(child);
    }
    let (old, finished) = begin(&t, roots, args.json)?;
    if let (
        None,
        Request::Uninstall {
            component: None,
            purge,
        },
    ) = (&old, &req)
    {
        return uninstall_rest(t, roots, args, *purge, finished);
    }
    if old.is_none() && !matches!(req, Request::Install { .. }) {
        return Err(Error::Refused("nothing is installed; run install".into()));
    }
    if finished && !env::current_exe().is_ok_and(|exe| exe.exists()) {
        return Err(Error::Refused(
            "an uninstall that was stopped is finished now, and this program went with it. Download \
             Larch again to install it"
                .into(),
        ));
    }
    let machine = detect::detect_machine()?;
    let mut client = Client::from_env()?;
    let channel = match command {
        Command::Install { channel, .. } => channel.as_str(),
        _ => old.as_ref().map_or("stable", |r| r.channel.as_str()),
    };
    let offline = matches!(
        req,
        Request::Uninstall { .. } | Request::Pin(_) | Request::Unpin | Request::Rollback { .. }
    ) || matches!(&req,Request::Modify{add,..} if add.is_empty());
    let release = if offline {
        None
    } else {
        let selected = match (command, &old) {
            (Command::Install { version: v, .. }, _) if v.is_some() => v.clone(),
            // A repair, a part or another flavour of a pinned copy is of the installed release.
            (_, Some(r)) if r.pinned.is_some() && r.channel == channel => files::pinned_version(r)?,
            _ => None,
        };
        Some(client.release(channel, selected.as_deref())?)
    };
    let manifest = match &release {
        Some(r) => r.manifest.clone(),
        None => saved(&client, t.root())?,
    };
    if manifest.channel != channel {
        return Err(Error::Refused(
            "stored release channel differs from the receipt".into(),
        ));
    }
    if args.bootstrap {
        let r = release
            .as_ref()
            .ok_or_else(|| Error::Refused("bootstrap requires install".into()))?;
        client.bootstrap(&r.head, &machine.target, &env::current_exe()?)?;
    }
    let choice = if matches!(
        req,
        Request::Uninstall { .. } | Request::Pin(_) | Request::Unpin
    ) {
        detect::Choice {
            flavour: "cpu".into(),
            gpu: None,
            why: "maintenance of recorded files; existing backends are preserved".into(),
        }
    } else {
        match &old {
            Some(r) if !matches!(req, Request::Install { .. }) => {
                detect::choose_kept(&machine, &manifest, &r.detect)?
            }
            _ => detect::choose(&machine, &manifest, flavour)?,
        }
    };
    if let Request::Install { cli, app, .. } = &mut req
        && !*cli
        && !*app
    {
        if !cfg!(windows) && !args.txn_child && !args.dry_run {
            let key = format!("{}-cpu", machine.target);
            let a = manifest
                .components
                .get("setup")
                .and_then(|m| m.get(&key))
                .ok_or_else(|| {
                    Error::Refused("release has no setup archive for this target".into())
                })?;
            let version =
                plan::artifact_version(a, "setup", &machine.target, "cpu", &manifest.version)?;
            let files = manifest::inventory(&a.files)?;
            let changed = match old.as_ref().and_then(|r| r.components.get("setup")) {
                Some(c) => {
                    c.version != version
                        || c.flavour != "cpu"
                        || manifest::inventory(&c.files)? != files
                }
                None => true,
            };
            if changed {
                return running::restart(&t, txn, os, None, args).map(drop);
            }
        }
        if args.yes {
            *cli = true;
            *app = true;
        } else {
            eprint!("Install CLI, app, or both? [both] ");
            io::stderr().flush()?;
            let mut line = String::new();
            io::stdin().read_line(&mut line)?;
            (*cli, *app) = match line.trim() {
                "cli" => (true, false),
                "app" => (false, true),
                "both" | "" => (true, true),
                _ => return Err(Error::Refused("choose cli, app, or both".into())),
            };
        }
    }
    let paths = files::snapshot(t.root(), roots, &machine.target, txn, os)?;
    let mut plan = plan::plan(old.as_ref(), &manifest, &req, &choice, &paths, os)?;
    let purge = matches!(
        req,
        Request::Uninstall {
            component: None,
            purge: true
        }
    );
    if args.dry_run {
        for line in &plan.lines {
            eprintln!("{}", crate::log::sentence(line));
        }
        emit(
            args.json,
            review(&plan, &choice, &manifest, &machine, roots, root, &paths)?,
        );
        // The purge lines are the plan's too: text on stderr, so --json is unchanged.
        if purge {
            models::plan_purge(roots, old.as_ref(), args.yes)?;
        }
        return Ok(());
    }
    // Deleting setup's own files (an uninstall) needs the run copy as much as replacing them
    // when the installed setup runs it (from PATH, or the installed Larch Setup window): it
    // would delete itself, then fail to find itself. A copy outside setup's folder (a downloaded
    // installer window, a test build) deletes them in place.
    let setup = paths.dest("setup", os);
    let exe = fs::canonicalize(env::current_exe()?)?;
    let installed = fs::canonicalize(&setup).is_ok_and(|s| exe.starts_with(s));
    let changes_setup = plan.steps.iter().any(|s| match s {
        txn::Step::Rename { to, .. } => to == &setup,
        txn::Step::Delete { path } => installed && path.starts_with(&setup),
        _ => false,
    });
    if !cfg!(windows) && changes_setup && !args.txn_child {
        return running::restart(
            &t,
            txn,
            os,
            if interactive { Some(command) } else { None },
            args,
        )
        .map(drop);
    }
    for line in &plan.lines {
        eprintln!("{}", crate::log::sentence(line));
    }
    if let Request::Uninstall {
        component: None, ..
    } = &req
        && let Some(r) = &old
    {
        for (name, c) in &r.components {
            eprintln!(
                "Remove {name}: {} bytes at {}",
                c.files.iter().map(|f| f.2).sum::<u64>(),
                c.dest.display()
            );
        }
    }
    let purge = purge
        || (matches!(
            req,
            Request::Uninstall {
                component: None,
                ..
            }
        ) && !args.yes
            && models::ask_purge(roots)?);
    let unrecognized = if purge {
        models::plan_purge(roots, old.as_ref(), args.yes)?
    } else {
        Vec::new()
    };
    if !args.yes && !ask("Apply this plan?")? {
        eprintln!("Nothing changed.");
        return Ok(());
    }
    let model = if interactive {
        models::pick(
            &manifest,
            machine.memory,
            models::graphics_memory(&choice, &machine),
        )?
    } else {
        None
    };
    let readers = interactive
        && match tables::offered(&manifest, &machine.target) {
            Some((a, unpacked)) if !tables::installed(roots, a)? => ask(&format!(
                "Also download the PDF table readers, a {:.1} GB download that takes {:.1} GB of disk? \
                 Docling reads the tables in PDFs; Indra OCR comes with it, a second reader Larch \
                 does not use yet.",
                a.size as f64 / 1e9,
                unpacked as f64 / 1e9
            ))?,
            _ => false,
        };
    reuse(&t, &paths, &plan, roots)?;
    if plan.required_space()? > free_space(t.root(), &paths, &plan)? {
        return Err(Error::Refused(
            "not enough free space including the ten percent safety margin".into(),
        ));
    }
    if os == Os::Macos
        && plan.downloads.iter().any(|(n, _)| n == "app")
        && plan.required_space()? > free_space(&paths.dest("app", os), &paths, &plan)?
    {
        return Err(Error::Refused(
            "not enough free space on the Applications volume".into(),
        ));
    }
    if let Some(r) = &release {
        store_release(&paths, r, &mut plan)?;
    }
    let archives = match stage(&t, &paths, &plan, &mut client, os, args.json) {
        Ok(archives) => archives,
        Err(e) => {
            files::clean_staging(&t, roots, None)?;
            return Err(e);
        }
    };
    emit(args.json, serde_json::json!({"event": "apply"}));
    if purge {
        models::record_purge(&t, roots, old.as_ref(), &unrecognized)?;
    }
    let mut h = hooks(plan.to.clone(), old.clone(), txn.into(), roots)?;
    let journal = Journal::new(txn.into(), t.receipt_digest()?, plan.to.clone(), plan.steps);
    let result = t.run(journal, &mut h);
    if let Err(error) = result {
        files::clean_staging(&t, roots, None)?;
        if h.failed_gpu() {
            emit(args.json, serde_json::json!({"event": "gpu_failed"}));
            eprintln!(
                "GPU acceptance was refused and rolled back; install the cpu flavour as a new transaction with larch-setup install --flavour cpu"
            );
        }
        if h.failed_gpu()
            && !args.yes
            && ask(
                "GPU acceptance failed and was rolled back. Install the cpu flavour as a new transaction?",
            )?
        {
            drop(t);
            let retry = Args {
                txn_child: true,
                txn_id: None,
                bootstrap: false,
                yes: args.yes,
                json: args.json,
                dry_run: false,
                command: None,
                interactive_install: false,
            };
            let command = Command::Install {
                cli: plan.to.components.contains_key("cli"),
                app: plan.to.components.contains_key("app"),
                flavour: Some("cpu".into()),
                channel: channel.into(),
                version: None,
            };
            return mutate(&retry, &command, roots, root, Some("cpu"), false);
        }
        return Err(error);
    }
    for warning in h.report_warnings() {
        emit_warning(args.json, &warning);
    }
    files::clean_downloads(&archives)?;
    files::empty_dirs(&t.root().join(".staging"))?;
    if matches!(
        req,
        Request::Uninstall {
            component: None,
            ..
        }
    ) {
        leave(
            t,
            old.as_ref(),
            roots,
            purge.then_some(unrecognized.as_slice()),
            args.json,
        )?;
    } else {
        // Each optional download gets its try, whatever the one before did, and its own line.
        let mut failed = Vec::new();
        if let Some(model) = model
            && let Err(e) = models::get(&t, roots, &model, true, args.json)
        {
            failed.push(format!("model download failed: {e}; retry model get"));
        }
        if readers
            && let Err(e) = tables::get(&mut client, roots, &manifest, &machine.target, args.json)
        {
            failed.push(format!(
                "table reader download failed: {e}; retry tables get"
            ));
        }
        if !failed.is_empty() {
            return Err(Error::Refused(format!(
                "components committed; {}",
                failed.join("; ")
            )));
        }
        if args.json {
            println!("{}", serde_json::to_string(&t.receipt()?)?);
        } else {
            eprintln!("Committed transaction {txn}");
        }
    }
    Ok(())
}
/// Runs the documented CLI; executable boundaries report a single sanitized failure line.
pub fn run() -> Result<()> {
    let mut args = Args::parse();
    let roots = Roots::from_env()?;
    let root = larch_fetch::install_root().map_err(|e| Error::Refused(e.to_string()))?;
    let interactive = args.command.is_none()
        || args.interactive_install
        || matches!(
            args.command,
            Some(Command::Install {
                cli: false,
                app: false,
                ..
            })
        ) && !args.yes;
    if args.command.is_none() {
        // A double-click installs with install's own defaults, its channel variable included.
        args.command = Args::parse_from(["larch-setup", "install"]).command;
    }
    let command = args.command.as_ref().unwrap();
    match command {
        Command::Status => {
            // Setup replaces the receipt whole, so it reads while another setup works.
            let r = files::receipt(&root)?.filter(|r| !r.components.is_empty());
            if args.json {
                println!("{}", serde_json::to_string(&r)?);
            } else if let Some(r) = r {
                eprintln!(
                    "Channel: {}; pin: {:?}; flavour: {}; why: {}; last_txn: {}",
                    r.channel, r.pinned, r.detect.flavour, r.detect.why, r.last_txn
                );
                for (n, c) in r.components {
                    println!("{n} {} {} {}", c.version, c.flavour, c.dest.display());
                }
            } else {
                println!("Not installed");
            }
            Ok(())
        }
        Command::Recover => {
            let t = acquire(&root, args.txn_child, args.txn_child)?;
            if cfg!(windows) && !args.txn_child {
                let child = running::restart(&t, &id(), Os::current()?, None, &args)?;
                drop(t);
                return running::forward(child);
            }
            let (receipt, _) = begin(&t, &roots, args.json)?;
            emit(args.json, serde_json::to_value(receipt)?);
            Ok(())
        }
        Command::Update { check: true, .. } => {
            let result = crate::check()?;
            if args.json {
                println!("{}", serde_json::to_string(&result)?);
            } else if let Some(v) = result.version {
                println!(
                    "{v}: {} bytes for {}",
                    result.download_size,
                    result.components.join(", ")
                );
            } else {
                println!("Up to date");
            }
            Ok(())
        }
        Command::Model { command } => models::command(command, &roots, &root, &args),
        Command::Tables {
            command: TablesCommand::Get,
        } => tables::command(&roots, &root, &args),
        Command::Scans {
            command: ScansCommand::Get,
        } => scans::command(&roots, &root, &args),
        Command::Window { channel } => window::open(&args, channel, &roots),
        Command::Install { flavour, .. } => mutate(
            &args,
            command,
            &roots,
            &root,
            flavour.as_deref(),
            interactive,
        ),
        _ => mutate(&args, command, &roots, &root, None, interactive),
    }
}
/// Whether an earlier run was stopped part way, so `recover` has something to finish or undo: the
/// installer window asks before it shows what is installed.
pub fn unfinished() -> bool {
    larch_fetch::install_root().is_ok_and(|root| files::unfinished(&root))
}
/// Starts the installed app, as `update --relaunch-app` does: the installer window's last button.
pub fn open_app() -> Result<()> {
    let root = larch_fetch::install_root().map_err(|e| Error::Refused(e.to_string()))?;
    let app = files::receipt(&root)?
        .and_then(|r| r.components.get("app").cloned())
        .ok_or_else(|| Error::Refused("the app is not installed".into()))?;
    running::launch(&app, None, &Roots::from_env()?)
}
/// The larch-setup program: one actionable failure line, and under --json an `error` line for
/// the installer window. It never loads an engine.
pub fn main() {
    let interactive =
        env::args_os().len() == 1 || env::args_os().any(|a| a == "--interactive-install");
    let child = env::args_os().any(|a| a == "--txn-child");
    let result = run();
    if let Err(error) = &result {
        let token = env::var("LARCH_RELEASES_TOKEN").ok();
        let busy = matches!(error, Error::Busy | Error::InUse(_));
        let removed = matches!(error, Error::DataLeft(_));
        emit(
            env::args_os().any(|a| a == "--json"),
            serde_json::json!({
                "event": "error",
                "message": crate::log::clean(&error.to_string(), token.as_deref()),
                "busy": busy,
                // Another setup holds the lock, rather than Larch itself.
                "setup": matches!(error, Error::Busy),
                // Larch is gone all the same; only data is left.
                "removed": removed,
            }),
        );
        if busy {
            eprintln!(
                "{}; state: unchanged; next: close the holder and retry",
                crate::log::sentence(&crate::log::clean(&error.to_string(), token.as_deref()))
            );
        } else if removed {
            // Not logged: setup's folder is gone, and its log would make it again.
            eprintln!(
                "{}",
                crate::log::clean(&error.to_string(), token.as_deref())
            );
        } else {
            let root =
                larch_fetch::install_root().unwrap_or_else(|_| env::temp_dir().join("larch-setup"));
            crate::log::Log::new(&root).failure(
                &error.to_string(),
                "inspect status; any in-flight journal is retained for recovery",
                "run larch-setup repair, or retry the command",
            );
        }
    }
    if cfg!(windows) && interactive && (child || result.is_err()) {
        eprintln!("Press Enter to close");
        let mut line = String::new();
        let _ = io::stdin().read_line(&mut line);
    }
    if result.is_err() {
        std::process::exit(1);
    }
}
