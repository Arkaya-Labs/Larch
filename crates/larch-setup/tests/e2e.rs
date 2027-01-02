//! The real command coordinator runs only against generated signatures and isolated fake programs.
#[path = "support/release.rs"]
mod release;
#[path = "support/mod.rs"]
mod support;
use larch_setup::{
    effects::Roots,
    manifest::Artifact,
    txn::{Receipt, Transaction},
};
use minisign::KeyPair;
use release::*;
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Command, Output, Stdio},
    sync::{OnceLock, atomic::Ordering},
};
/// The flavour detection picks on this OS: macOS has no `cpu` flavour (architecture 4).
const FLAVOUR: &str = if cfg!(target_os = "macos") {
    "metal"
} else {
    "cpu"
};
fn program() -> &'static [u8] {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(||{let t=Temp::new();let src=t.0.join("fake.rs");fs::write(&src,r#"
use std::{env,fs,io::{self,Write}};
fn main(){let arg=env::args().nth(1).unwrap_or_default();if arg.is_empty() && env::var_os("LARCH_TEST_WINDOW_FAILS").is_some() {eprintln!("cannot open a display");std::process::exit(3);}if arg.is_empty() || arg=="--setup-error" {fs::write(std::path::Path::new(&env::var("LARCH_INSTALL_ROOT").unwrap()).join("relaunch-marker"),&arg).unwrap();return;}if arg=="--hold" {let lock=fs::File::options().read(true).write(true).open(std::path::Path::new(&env::var("LARCH_INSTALL_ROOT").unwrap()).join(".lock")).unwrap();lock.lock_shared().unwrap();println!("ready");io::stdout().flush().unwrap();let mut s=String::new();io::stdin().read_line(&mut s).unwrap();return;}assert!(env::var("LARCH_SETUP_SELFTEST").is_ok());assert!(env::var("LARCH_RELEASES_TOKEN").is_err());match arg.as_str(){"--version"=>{let p=env::current_exe().unwrap();println!("larch {}",fs::read_to_string(p.parent().unwrap().join("version")).unwrap().trim());},"info"=>println!("{{\"backend\":\"FLAVOUR\"}}"),"--self-test"=>{},_=>std::process::exit(2)}}
"#.replace("FLAVOUR",FLAVOUR)).unwrap();let exe=t.0.join(if cfg!(windows){"fake.exe"}else{"fake"});let status=Command::new("rustc").args(["--edition=2024","-C","strip=symbols","-O"]).arg(&src).arg("-o").arg(&exe).status().unwrap();assert!(status.success());fs::read(exe).unwrap()})
}
struct Fixture {
    temp: Temp,
    root: PathBuf,
    roots: Roots,
    server: Server,
    key: KeyPair,
    keys_path: PathBuf,
    target: String,
}
impl Fixture {
    fn new() -> Self {
        let temp = Temp::new();
        let root = temp.0.join("install");
        let roots = Roots::in_test_root(&temp.0).unwrap();
        let server = Server::new();
        let (key, keys) = signing();
        let keys_path = temp.0.join("keys.json");
        fs::write(&keys_path, serde_json::to_vec(&keys).unwrap()).unwrap();
        let target = if cfg!(windows) {
            "x86_64-pc-windows-msvc"
        } else if cfg!(target_os = "macos") {
            "aarch64-apple-darwin"
        } else {
            "x86_64-unknown-linux-gnu"
        }
        .into();
        Self {
            temp,
            root,
            roots,
            server,
            key,
            keys_path,
            target,
        }
    }
    fn command(&self, args: &[&str]) -> Command {
        self.command_at(env!("CARGO_BIN_EXE_larch-setup"), args)
    }
    /// The same command, run by the setup program at `exe`.
    fn command_at(&self, exe: impl AsRef<std::ffi::OsStr>, args: &[&str]) -> Command {
        let mut c = Command::new(exe);
        c.args(args)
            .env("LARCH_INSTALL_ROOT", &self.root)
            .env("LARCH_SETUP_TEST_ROOTS", &self.temp.0)
            .env("LARCH_SETUP_TEST_KEYS", &self.keys_path)
            .env("LARCH_SETUP_RELEASES_URL", &self.server.base)
            // A tester's machine sets both (candidate channel, read token); the fixture serves stable.
            .env_remove("LARCH_RELEASES_TOKEN")
            .env_remove("LARCH_SETUP_CHANNEL")
            .env("SHELL", "/bin/bash");
        self.roots.isolate(&mut c);
        c
    }
    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }
    fn good(&self, args: &[&str]) -> Output {
        let o = self.run(args);
        assert!(
            o.status.success(),
            "{args:?}\n{}\n{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
        o
    }
    fn receipt(&self) -> Receipt {
        serde_json::from_slice(&fs::read(self.root.join("receipt.json")).unwrap()).unwrap()
    }
    fn artifact(&self, name: &str, version: &str) -> Artifact {
        let exe = if cfg!(windows) { ".exe" } else { "" };
        let cli = format!("larch{exe}");
        let agent = format!("larch-agent{exe}");
        let app = if cfg!(target_os = "macos") {
            "Contents/MacOS/larch-desktop".into()
        } else {
            format!("larch-desktop{exe}")
        };
        let setup = format!("larch-setup{exe}");
        let entries = match name {
            "cli" => vec![
                (cli.as_str(), program(), b'0', None),
                (agent.as_str(), program(), b'0', None),
                ("version", version.as_bytes(), b'0', None),
            ],
            "app" => vec![(app.as_str(), program(), b'0', None)],
            _ => vec![(setup.as_str(), program(), b'0', None)],
        };
        let bytes = archive(&entries);
        let flavour = if name == "setup" { "cpu" } else { FLAVOUR };
        let path = format!("/{name}-{}-{flavour}-{version}.tar.zst", self.target);
        self.server.put(&path, bytes.clone());
        artifact(
            format!("{}{path}", self.server.base),
            &bytes,
            entries.iter().map(|(n, b, _, _)| file(n, b)).collect(),
        )
    }
    fn publish(&self, version: &str, app: &Artifact, setup: &Artifact) -> serde_json::Value {
        self.publish_on("stable", version, app, setup)
    }
    fn publish_on(
        &self,
        channel: &str,
        version: &str,
        app: &Artifact,
        setup: &Artifact,
    ) -> serde_json::Value {
        let cli = self.artifact("cli", version);
        let mut m = serde_json::to_value(support::manifest()).unwrap();
        m["channel"] = channel.into();
        m["version"] = version.into();
        m["flavours"] = serde_json::json!({self.target.clone():[FLAVOUR]});
        m["gated"] = serde_json::json!([FLAVOUR]);
        // The Windows CI runner is Windows 10; the floor itself is tested in detect.rs.
        m["floors"]["windows_min_build"] = 0.into();
        m["components"] = serde_json::json!({"cli":{format!("{}-{FLAVOUR}",self.target):cli},"app":{format!("{}-{FLAVOUR}",self.target):app},"setup":{format!("{}-cpu",self.target):setup}});
        self.server.publish(&self.key, version, m.clone());
        m
    }
    fn initial(&self) -> (Artifact, Artifact) {
        let app = self.artifact("app", "1.2.3");
        let setup = self.artifact("setup", "1.2.3");
        self.publish("1.2.3", &app, &setup);
        (app, setup)
    }
}
#[test]
fn install_cli_both_update_only_cli_rollback_modify_and_preserve_user_files() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    f.good(&["install", "--cli", "--flavour", FLAVOUR, "--yes"]);
    assert!(f.receipt().components.contains_key("cli"));
    assert!(!f.receipt().components.contains_key("app"));
    f.good(&["modify", "--add", "app", "--yes"]);
    let app_before = f.receipt().components["app"].clone();
    let app_file = app_before.dest.join(&app_before.files[0].0);
    let app_bytes = fs::read(&app_file).unwrap();
    f.publish("1.2.4", &app, &setup);
    // A flavour the user picked over setup's own choice: the update below keeps it as that.
    let mut asked = f.receipt();
    asked.detect.why = format!("explicit {FLAVOUR}; the runtime self-test decides");
    fs::write(
        f.root.join("receipt.json"),
        serde_json::to_vec(&asked).unwrap(),
    )
    .unwrap();
    let before = fs::read(f.root.join("receipt.json")).unwrap();
    let check = f.good(&["update", "--check", "--json"]);
    let value: serde_json::Value = serde_json::from_slice(&check.stdout).unwrap();
    assert_eq!(value["version"], "1.2.4");
    assert_eq!(value["components"], serde_json::json!(["cli"]));
    assert_eq!(fs::read(f.root.join("receipt.json")).unwrap(), before);
    f.good(&["update", "--check"]);
    assert!(
        f.server
            .requests
            .lock()
            .unwrap()
            .iter()
            .any(|r| r.to_ascii_lowercase().contains("if-none-match:"))
    );
    f.good(&["update", "--yes"]);
    assert_eq!(f.receipt().components["cli"].version, "1.2.4");
    assert_eq!(f.receipt().components["app"], app_before);
    assert_eq!(f.receipt().detect.why, asked.detect.why);
    assert_eq!(fs::read(app_file).unwrap(), app_bytes);
    f.good(&["rollback", "cli", "--yes"]);
    assert_eq!(f.receipt().components["cli"].version, "1.2.3");
    assert_eq!(f.receipt().detect.why, asked.detect.why);
    f.good(&["modify", "--remove", "app", "--yes"]);
    assert!(!f.receipt().components.contains_key("app"));
    let a = f.root.join("cli").join("user.txt");
    let b = f.root.join("user.txt");
    fs::write(&a, "user-cli").unwrap();
    fs::write(&b, "user-root").unwrap();
    let out = f.good(&["uninstall", "--yes"]);
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains(a.to_str().unwrap()));
    assert!(stderr.contains(b.to_str().unwrap()));
    assert_eq!(fs::read_to_string(a).unwrap(), "user-cli");
    assert_eq!(fs::read_to_string(b).unwrap(), "user-root");
    assert!(!f.root.join("receipt.json").exists());
    assert!(!f.root.join(".lock").exists());
}
/// The installer window's protocol: every stdout line under --json is one JSON value.
fn lines(o: &Output) -> Vec<serde_json::Value> {
    o.stdout
        .lines()
        .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
        .collect()
}
#[test]
fn dry_run_changes_nothing_and_json_streams_progress_errors_and_the_receipt() {
    let f = Fixture::new();
    f.initial();
    let install = [
        "install",
        "--cli",
        "--app",
        "--flavour",
        FLAVOUR,
        "--yes",
        "--json",
    ];
    let plan = &lines(&f.good(&[&install[..], &["--dry-run"]].concat()))[0];
    assert_eq!(plan["flavour"], FLAVOUR);
    assert_eq!(plan["version"], "1.2.3");
    let parts: Vec<_> = plan["components"].as_object().unwrap().keys().collect();
    assert_eq!(parts, ["app", "cli", "setup"]);
    // The order they download in, which the window's progress list follows.
    let order = plan["order"].as_array().unwrap();
    let mut sorted: Vec<_> = order.iter().map(|v| v.as_str().unwrap()).collect();
    sorted.sort_unstable();
    assert_eq!(sorted, ["app", "cli", "setup"]);
    assert!(plan["required"].as_u64().unwrap() > plan["download"].as_u64().unwrap());
    assert!(!f.root.join("receipt.json").exists());
    f.server.cut.store(true, Ordering::Relaxed);
    let fail = f.run(&install);
    assert!(!fail.status.success());
    let error = lines(&fail).pop().unwrap();
    assert_eq!(
        (&error["event"], &error["busy"]),
        (&"error".into(), &false.into())
    );
    let out = lines(&f.good(&install));
    assert!(
        out.iter()
            .any(|l| l["event"] == "download" && l["done"] == l["total"])
    );
    assert!(out.iter().any(|l| l["event"] == "apply"));
    let mut seen: Vec<_> = (out.iter().filter(|l| l["event"] == "unpack"))
        .map(|l| l["component"].clone())
        .collect();
    seen.dedup();
    assert_eq!(&seen, order);
    let receipt: Receipt = serde_json::from_value(out.last().unwrap().clone()).unwrap();
    assert_eq!(receipt, f.receipt());
}
#[test]
fn pin_downgrade_and_a_cut_download_are_safe_and_resumable() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    f.server.cut.store(true, Ordering::Relaxed);
    let fail = f.run(&["install", "--cli", "--app", "--flavour", FLAVOUR, "--yes"]);
    assert!(!fail.status.success());
    assert!(!f.root.join("receipt.json").exists());
    f.good(&["install", "--cli", "--app", "--flavour", FLAVOUR, "--yes"]);
    assert!(
        f.server
            .requests
            .lock()
            .unwrap()
            .iter()
            .any(|r| r.to_ascii_lowercase().contains("if-range:"))
    );
    f.publish("1.2.4", &app, &setup);
    f.good(&["update", "--yes"]);
    f.good(&["pin", "1.2.4", "--yes"]);
    let pinned = fs::read(f.root.join("receipt.json")).unwrap();
    assert!(!f.run(&["update", "--yes"]).status.success());
    assert_eq!(fs::read(f.root.join("receipt.json")).unwrap(), pinned);
    // Only an update is refused: a repair puts the pinned release back, not the newest.
    f.publish("1.2.5", &app, &setup);
    f.good(&["repair", "--yes"]);
    assert_eq!(f.receipt().components["cli"].version, "1.2.4");
    assert_eq!(f.receipt().pinned.as_deref(), Some("1.2.4"));
    // So does another flavour, which the installer window offers after a failed GPU check.
    f.good(&["install", "--cli", "--flavour", FLAVOUR, "--yes"]);
    assert_eq!(f.receipt().components["cli"].version, "1.2.4");
    f.good(&["unpin", "--yes"]);
    f.publish("1.2.3", &app, &setup);
    let before = fs::read(f.root.join("receipt.json")).unwrap();
    assert!(!f.run(&["update", "--yes"]).status.success());
    assert_eq!(fs::read(f.root.join("receipt.json")).unwrap(), before);
    f.good(&[
        "install",
        "--cli",
        "--version",
        "1.2.3",
        "--flavour",
        FLAVOUR,
        "--yes",
    ]);
    assert_eq!(f.receipt().components["cli"].version, "1.2.3");
}
/// A rollback leaves setup at the newer release, which a repair of the pinned copy then put back
/// over the program that was rolled back.
#[test]
fn a_repair_keeps_the_release_rolled_back_to_and_pinned() {
    for app_too in [false, true] {
        let f = Fixture::new();
        f.initial();
        let mut install = vec!["install", "--cli", "--flavour", FLAVOUR, "--yes"];
        if app_too {
            install.push("--app");
        }
        f.good(&install);
        f.publish(
            "1.2.4",
            &f.artifact("app", "1.2.4"),
            &f.artifact("setup", "1.2.4"),
        );
        f.good(&["update", "--yes"]);
        f.good(&["rollback", "cli", "--yes"]);
        assert_eq!(f.receipt().components["setup"].version, "1.2.4");
        f.good(&["pin", "1.2.3", "--yes"]);
        f.good(&["repair", "--yes"]);
        let r = f.receipt();
        assert_eq!(r.pinned.as_deref(), Some("1.2.3"));
        for name in ["cli", "app"] {
            let got = r.components.get(name).map(|c| c.version.as_str());
            assert!(got.is_none_or(|v| v == "1.2.3"), "{name} {got:?}");
        }
    }
}
/// A candidate's manifest has a name of its own, so that is the one a pinned candidate is read from.
#[test]
fn a_pinned_candidate_is_repaired_from_its_own_release() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    f.publish_on("candidate", "1.2.3", &app, &setup);
    f.good(&[
        "install",
        "--cli",
        "--channel",
        "candidate",
        "--flavour",
        FLAVOUR,
        "--yes",
    ]);
    f.good(&["pin", "1.2.3", "--yes"]);
    f.publish_on("candidate", "1.2.4", &app, &setup);
    f.good(&["repair", "--yes"]);
    assert_eq!(f.receipt().components["cli"].version, "1.2.3");
    assert_eq!(f.receipt().channel, "candidate");
}
#[test]
fn locks_refuse_without_writes_and_name_the_shared_holder() {
    let f = Fixture::new();
    f.initial();
    f.good(&["install", "--cli", "--flavour", FLAVOUR, "--yes"]);
    let before = fs::read(f.root.join("receipt.json")).unwrap();
    let log = fs::read(f.root.join("setup.log")).unwrap();
    let guard = Transaction::acquire(&f.root).unwrap();
    let out = f.run(&["repair", "--yes"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("Another larch-setup is running"));
    assert_eq!(fs::read(f.root.join("setup.log")).unwrap(), log);
    drop(guard);
    let exe = f
        .root
        .join("cli")
        .join(if cfg!(windows) { "larch.exe" } else { "larch" });
    let mut holder = Command::new(exe)
        .arg("--hold")
        .env("LARCH_INSTALL_ROOT", &f.root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(holder.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert_eq!(line.trim(), "ready");
    let out = f.run(&["update", "--yes"]);
    assert!(!out.status.success());
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(text.contains("larch") && text.contains(&holder.id().to_string()));
    assert_eq!(fs::read(f.root.join("receipt.json")).unwrap(), before);
    assert_eq!(fs::read(f.root.join("setup.log")).unwrap(), log);
    // The setup that asks runs from the installation too, and is not what holds it.
    #[cfg(unix)]
    {
        let setup = installed_setup(&f);
        let repair = |exe: &std::path::Path| {
            let out = f
                .command_at(exe, &["repair", "--yes", "--json"])
                .output()
                .unwrap();
            lines(&out).pop().unwrap()
        };
        let error = repair(&setup);
        assert_eq!(error["setup"], false, "{error}");
        let message = error["message"].as_str().unwrap();
        assert!(message.contains(&holder.id().to_string()), "{error}");
        assert!(!message.contains("larch-setup"), "{error}");
        writeln!(holder.stdin.take().unwrap(), "exit").unwrap();
        assert!(holder.wait().unwrap().success());
        let window = f.root.join("setup/larch-installer");
        fs::copy(&setup, &window).unwrap();
        let _guard = Transaction::acquire(&f.root).unwrap();
        for exe in [&setup, &window] {
            assert_eq!(repair(exe)["setup"], true);
        }
    }
    #[cfg(not(unix))]
    {
        writeln!(holder.stdin.take().unwrap(), "exit").unwrap();
        assert!(holder.wait().unwrap().success());
    }
}
/// The folders and files Larch writes in the data directory, which a purge deletes without naming.
const LARCH_DIRS: [&str; 10] = [
    "faster",
    "chat",
    "agent",
    "memory",
    "logs",
    "doc-cache",
    "spill",
    "runtime-service",
    "mcp-logs",
    "dashboard/text",
];
const LARCH_FILES: [&str; 12] = [
    "hf-token.json",
    "mcp.json.bad",
    "desktop.json.bad",
    "desktop.json.bad2",
    "settings.json",
    "desktop.json",
    "mcp.json",
    "mcp-auth.json",
    "mcp.lock",
    "mcp-auth.lock",
    "models/m4.gguf.part",
    "models/m4.gguf.part.etag",
];
/// Installs, then fills the data directory with a recorded model, Larch's own files and two files
/// setup does not recognize (one the Dashboard's, which docs/dashboard.md says the plan names);
/// returns the data directory, the model and those two files.
fn purge_fixture(f: &Fixture) -> (PathBuf, PathBuf, [PathBuf; 2]) {
    f.initial();
    f.good(&["install", "--cli", "--app", "--flavour", FLAVOUR, "--yes"]);
    let data = f.roots.data_dir();
    fs::create_dir_all(data.join("models")).unwrap();
    let model = data.join("models/m3.gguf");
    fs::write(&model, "fixture").unwrap();
    larch_fetch::index_add(
        &data,
        larch_fetch::IndexEntry {
            file: model.to_string_lossy().into_owned(),
            repo: "org/repo".into(),
            revision: "a".repeat(40),
            sha256: larch_fetch::sha256_bytes(b"fixture"),
            size: 7,
            alias: Some("m3".into()),
        },
    )
    .unwrap();
    for name in LARCH_DIRS {
        fs::create_dir_all(data.join(name)).unwrap();
        fs::write(data.join(name).join("known"), "fixture").unwrap();
    }
    for name in LARCH_FILES {
        fs::write(data.join(name), "fixture").unwrap();
    }
    let unknown = [
        data.join("user.txt"),
        data.join("dashboard").join("entries.jsonl"),
    ];
    fs::create_dir_all(data.join("dashboard")).unwrap();
    for p in &unknown {
        fs::write(p, "keep").unwrap();
    }
    (data, model, unknown)
}
/// The known data goes either way; the uninstall finishes and leaves no install root behind.
fn assert_purged(f: &Fixture, data: &std::path::Path, model: &std::path::Path) {
    assert!(!model.exists());
    for name in LARCH_DIRS.iter().chain(&LARCH_FILES) {
        assert!(!data.join(name).exists(), "{name} left");
    }
    // The index goes with the models: no models folder is left (reading the index would remake it).
    assert!(!data.join("models").exists());
    // Windows removes the run copy and the root just after setup exits (command::after_exit).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while f.root.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(!f.root.exists(), "install root left behind");
}
#[test]
fn purge_under_yes_keeps_unrecognized_files() {
    let f = Fixture::new();
    let (data, model, unknown) = purge_fixture(&f);
    // The dry run prints the same purge lines, as text: --json still prints one line.
    let dry = f.good(&["uninstall", "--purge", "--yes", "--dry-run", "--json"]);
    assert_eq!(lines(&dry).len(), 1);
    let text = String::from_utf8_lossy(&dry.stderr);
    assert!(
        text.contains(&format!("Delete your data at {}", data.display())),
        "{text}"
    );
    for p in &unknown {
        assert!(
            text.contains(&format!("Keep unrecognized file {}", p.display())),
            "{text}"
        );
    }
    let out = f.run(&["uninstall", "--purge", "--yes"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(!err.contains("[y/n]"), "--yes asked: {err}");
    assert_purged(&f, &data, &model);
    for p in unknown {
        assert!(err.contains(&format!("Keep unrecognized file {}", p.display())));
        assert_eq!(fs::read_to_string(p).unwrap(), "keep");
    }
}
#[test]
fn purge_asks_once_and_deletes_only_the_files_its_plan_named() {
    let f = Fixture::new();
    let (data, model, unknown) = purge_fixture(&f);
    let dry = f.good(&["uninstall", "--purge", "--dry-run"]);
    let text = String::from_utf8_lossy(&dry.stderr);
    assert!(!text.contains("[y/n]"), "the dry run asked: {text}");
    for p in &unknown {
        assert!(
            text.contains(&format!("Delete unrecognized file {}", p.display())),
            "{text}"
        );
        assert!(p.exists(), "the dry run deleted {}", p.display());
    }
    let mut child = f
        .command(&["uninstall", "--purge"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(child.stdin.take().unwrap(), "y").unwrap();
    let out = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert_eq!(err.matches("[y/n]").count(), 1, "{err}");
    assert_purged(&f, &data, &model);
    for p in unknown {
        assert!(err.contains(&format!("Delete unrecognized file {}", p.display())));
        assert!(!p.exists());
    }
    assert!(!data.exists(), "data directory left behind");
}
/// Installs, then stops an uninstall part way, as closing the installer window does.
fn stopped_uninstall() -> Fixture {
    let f = Fixture::new();
    f.initial();
    f.good(&["install", "--cli", "--app", "--flavour", FLAVOUR, "--yes"]);
    let out = f
        .command(&["uninstall", "--yes"])
        .env("LARCH_SETUP_CRASH_AT", "1")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(f.root.join("journal.json").exists());
    f
}
/// The next command finishes a stopped uninstall to the end: no empty record that reads as
/// "installed" stays, whichever command it is.
#[test]
fn a_stopped_uninstall_is_finished_by_the_next_command() {
    let f = stopped_uninstall();
    let out = f.good(&["recover", "--json"]);
    assert_eq!(lines(&out), [serde_json::Value::Null]);
    assert!(!f.root.join("receipt.json").exists());
    assert!(!f.root.join("cli").exists() && !f.root.join("manifest.json").exists());

    let f = stopped_uninstall();
    f.good(&["uninstall", "--yes"]);
    assert_eq!(files_under(&f.root), [""; 0]);

    // From the installed setup, whose own file the rest of the uninstall deletes.
    #[cfg(unix)]
    {
        let f = stopped_uninstall();
        let out = f
            .command_at(installed_setup(&f), &["uninstall", "--yes"])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{err}");
        assert!(!f.root.exists(), "install root left behind");
    }

    // An install cannot go on from there: the program it runs in is gone with the rest.
    #[cfg(unix)]
    {
        let f = stopped_uninstall();
        let out = f
            .command_at(
                installed_setup(&f),
                &["install", "--cli", "--flavour", FLAVOUR, "--yes"],
            )
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success());
        assert!(err.contains("Download Larch again to install it"), "{err}");
    }

    let f = stopped_uninstall();
    let out = f.run(&["repair", "--yes"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("Nothing is installed"), "{err}");

    let f = stopped_uninstall();
    f.good(&["install", "--cli", "--flavour", FLAVOUR, "--yes"]);
    assert_eq!(f.receipt().components.len(), 2);
}
/// An empty record without a journal (a purge that stopped) is not an installed copy either.
#[test]
fn a_record_with_no_components_is_not_installed() {
    let f = Fixture::new();
    f.initial();
    f.good(&["install", "--cli", "--flavour", FLAVOUR, "--yes"]);
    let mut receipt = f.receipt();
    receipt.components.clear();
    let bytes = serde_json::to_vec(&receipt).unwrap();
    fs::write(f.root.join("receipt.json"), bytes).unwrap();
    // The removed programs, when it stopped while it deleted them.
    let trash = f.root.join(".trash/1-2/0");
    fs::create_dir_all(&trash).unwrap();
    fs::write(trash.join("larch"), "removed").unwrap();
    let status = f.good(&["status", "--json"]);
    assert_eq!(lines(&status), [serde_json::Value::Null]);
    f.good(&["recover", "--json"]);
    assert!(!f.root.join("receipt.json").exists());
    assert!(!f.root.join(".trash").exists());
}
/// A purge that was stopped is finished by the next command: before the data was reached, and part
/// way through it, when no program is left and the record of the installation is empty or gone.
#[test]
fn a_stopped_purge_is_finished_by_the_next_command() {
    for state in ["journal", "empty receipt", "no receipt"] {
        let f = Fixture::new();
        let (data, model, unknown) = purge_fixture(&f);
        if state == "journal" {
            let out = f
                .command(&["uninstall", "--purge", "--yes"])
                .env("LARCH_SETUP_CRASH_AT", "1")
                .output()
                .unwrap();
            assert!(!out.status.success() && model.exists());
        } else {
            let mut receipt = f.receipt();
            f.good(&["uninstall", "--yes"]);
            fs::create_dir_all(&f.root).unwrap();
            let write = |name: &str, bytes| fs::write(f.root.join(name), bytes).unwrap();
            write("purge.json", serde_json::to_vec(&[&model]).unwrap());
            if state == "empty receipt" {
                receipt.components.clear();
                write("receipt.json", serde_json::to_vec(&receipt).unwrap());
            }
        }
        f.good(&["recover", "--json"]);
        // `recover` keeps the lock, and on Windows the copy of itself that ran, which the next
        // command deletes.
        let mut left = files_under(&f.root);
        left.retain(|p| !(cfg!(windows) && p.starts_with(".run")));
        assert_eq!(left, [".lock"], "{state}");
        fs::remove_dir_all(&f.root).unwrap();
        assert_purged(&f, &data, &model);
        assert!(unknown.iter().all(|p| p.exists()), "{state}");
    }
}
/// The record of a purge whose uninstall was undone deletes nothing: the copy is still installed.
#[test]
fn an_undone_purge_deletes_nothing() {
    let f = Fixture::new();
    let (_, model, _) = purge_fixture(&f);
    let record = f.root.join("purge.json");
    fs::write(&record, serde_json::to_vec(&[&model]).unwrap()).unwrap();
    f.good(&["repair", "--yes"]);
    assert!(model.exists() && !record.exists());
}
/// The data can still be deleted after an uninstall that kept it.
#[test]
fn a_purge_after_the_uninstall_deletes_the_data() {
    let f = Fixture::new();
    let (data, model, unknown) = purge_fixture(&f);
    f.good(&["uninstall", "--yes"]);
    assert!(model.exists());
    let out = f.run(&["uninstall", "--yes"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("Nothing is installed"), "{err}");
    f.good(&["uninstall", "--purge", "--yes"]);
    assert_purged(&f, &data, &model);
    assert!(unknown.iter().all(|p| p.exists()));
}
/// One file that cannot be deleted leaves the others deleted and Larch removed, and is named.
#[cfg(unix)]
#[test]
fn a_purge_goes_on_past_a_file_it_cannot_delete() {
    use std::os::unix::fs::PermissionsExt;
    let f = Fixture::new();
    let (data, model, _) = purge_fixture(&f);
    let chat = data.join("chat");
    let mode = |m| fs::set_permissions(&chat, fs::Permissions::from_mode(m)).unwrap();
    mode(0o555);
    // Root ignores the folder's mode, so the case cannot be set up there.
    if fs::write(chat.join("probe"), "").is_ok() {
        fs::remove_file(chat.join("probe")).unwrap();
        mode(0o755);
        eprintln!("not checked: running as root");
        return;
    }
    let out = f.run(&["uninstall", "--purge", "--yes", "--json"]);
    mode(0o755);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{err}");
    let last = lines(&out).pop().unwrap();
    assert_eq!(
        (&last["event"], &last["removed"]),
        (&"error".into(), &true.into())
    );
    let left = chat.join("known");
    assert!(err.contains("Larch was removed"), "{err}");
    assert!(err.contains(left.to_str().unwrap()), "{err}");
    assert_eq!(fs::read_to_string(left).unwrap(), "fixture");
    for name in LARCH_DIRS.iter().chain(&LARCH_FILES) {
        assert!(*name == "chat" || !data.join(name).exists(), "{name} left");
    }
    assert!(!model.exists());
    assert!(!f.root.exists(), "install root left behind");
}
/// Puts this build of setup where the install put setup's (a fake), so a command runs from the
/// installed setup, as `larch-setup` on PATH does; an uninstall's Delete steps check no hashes.
#[cfg(unix)]
fn installed_setup(f: &Fixture) -> PathBuf {
    let exe = f.root.join("setup/larch-setup");
    // A new file, not one written over: macOS kills a program whose signed file changed in place.
    fs::remove_file(&exe).unwrap();
    // `cp` writes it, not this process: a child another test forks meanwhile would inherit the write
    // handle, and Linux refuses to run a file open for writing (ETXTBSY).
    let mut cp = Command::new("cp");
    cp.args([env!("CARGO_BIN_EXE_larch-setup").as_ref(), exe.as_os_str()]);
    assert!(cp.status().unwrap().success());
    exe
}
/// The installed setup deletes its own folder, so it finishes the uninstall from a copy. (On
/// Windows the installed setup hands over to its copy and exits; that is not awaited here.)
#[cfg(unix)]
#[test]
fn uninstall_finishes_from_the_installed_setup() {
    let f = Fixture::new();
    f.initial();
    f.good(&["install", "--cli", "--app", "--flavour", FLAVOUR, "--yes"]);
    // Run from a copy outside setup's folder (a downloaded installer window, a test build), it copies
    // nothing to restart from:
    // a declined plan (no input is No) says so and leaves no run copy (it clears the install's).
    let out = f.good(&["uninstall"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("Apply this plan? [y/n] Nothing changed."),
        "{err}"
    );
    assert_eq!(
        fs::read_dir(f.root.join(".run")).map_or(0, |d| d.count()),
        0,
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(f.root.join("receipt.json").exists());
    let out = f
        .command_at(installed_setup(&f), &["uninstall", "--yes"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!f.root.exists(), "install root left behind");
}
#[cfg(unix)]
#[test]
fn purge_finishes_from_the_installed_setup() {
    let f = Fixture::new();
    let (data, model, unknown) = purge_fixture(&f);
    let out = f
        .command_at(installed_setup(&f), &["uninstall", "--purge", "--yes"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_purged(&f, &data, &model);
    assert!(unknown.iter().all(|p| p.exists()));
}
/// A models folder that is a symlink keeps its index with the models it leaves outside the data
/// directory: nothing is deleted through the link.
#[cfg(unix)]
#[test]
fn purge_leaves_a_symlinked_models_folders_index() {
    let f = Fixture::new();
    let (data, model, _) = purge_fixture(&f);
    let outside = f.temp.0.join("outside-models");
    fs::rename(data.join("models"), &outside).unwrap();
    std::os::unix::fs::symlink(&outside, data.join("models")).unwrap();
    let plan = &lines(&f.good(&["uninstall", "--yes", "--dry-run", "--json"]))[0];
    assert_eq!(plan["data_size"], 0, "counted a model it does not delete");
    let out = f.run(&["uninstall", "--purge", "--yes", "--json"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    let left = format!("Left model outside the data directory: {}", model.display());
    assert!(err.contains(&left), "{err}");
    let told = |l: &serde_json::Value| l["event"] == "warning" && l["message"] == left.as_str();
    assert!(lines(&out).iter().any(told));
    for name in ["m3.gguf", "index.json", ".index.lock"] {
        assert!(
            outside.join(name).exists(),
            "{name} deleted through the link"
        );
    }
    assert!(!f.root.exists(), "install root left behind");
}

/// Every file under `dir`, as paths relative to it.
fn files_under(dir: &std::path::Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut pending = vec![dir.to_owned()];
    while let Some(d) = pending.pop() {
        for e in fs::read_dir(&d).into_iter().flatten() {
            let p = e.unwrap().path();
            if p.is_dir() {
                pending.push(p);
            } else {
                out.push(p.strip_prefix(dir).unwrap().to_string_lossy().into());
            }
        }
    }
    out.sort();
    out
}
/// What a stopped install leaves: a whole unpacked copy, a finished archive, and one of a release
/// that is gone. Each is as big as a component, and nothing else would ever delete them.
fn stopped_install(f: &Fixture) -> String {
    let name = format!("cli-{}-{FLAVOUR}-1.2.3.tar.zst", f.target);
    let old = f.root.join(".staging/123-456");
    fs::create_dir_all(old.join("cli")).unwrap();
    fs::write(old.join("cli/larch"), "unpacked").unwrap();
    let bytes = f.server.files.lock().unwrap()[&format!("/{name}")].clone();
    fs::write(old.join(&name), bytes).unwrap();
    fs::write(old.join("cli-gone-1.0.0.tar.zst"), "old").unwrap();
    fs::create_dir_all(f.root.join(".staging/mine")).unwrap();
    fs::write(f.root.join(".staging/mine/keep.txt"), "user").unwrap();
    name
}
#[test]
fn an_install_reuses_what_a_stopped_one_downloaded_and_deletes_the_rest() {
    let f = Fixture::new();
    f.initial();
    let name = stopped_install(&f);
    fs::create_dir_all(f.root.join(".run")).unwrap();
    let copy = format!(
        "larch-setup-123-456{}.larch-9-0.tmp",
        if cfg!(windows) { ".exe" } else { "" }
    );
    fs::write(f.root.join(".run").join(&copy), "half a copy").unwrap();
    f.good(&["install", "--cli", "--flavour", FLAVOUR, "--yes"]);
    let requests = f.server.requests.lock().unwrap();
    assert!(!requests.iter().any(|r| r.contains(&name)), "{requests:?}");
    drop(requests);
    let keep = PathBuf::from("mine").join("keep.txt");
    assert_eq!(
        files_under(&f.root.join(".staging")),
        [keep.to_string_lossy()]
    );
    assert!(!f.root.join(".run").join(copy).exists());
}
#[test]
fn an_uninstall_deletes_what_a_stopped_install_left() {
    let f = Fixture::new();
    f.initial();
    f.good(&["install", "--cli", "--flavour", FLAVOUR, "--yes"]);
    stopped_install(&f);
    fs::remove_dir_all(f.root.join(".staging/mine")).unwrap();
    f.good(&["uninstall", "--yes"]);
    assert_eq!(files_under(&f.root), [""; 0]);
}
#[test]
fn explicit_selftest_failure_restores_components_receipt_and_offline_manifest() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    f.good(&["install", "--yes", "--flavour", FLAVOUR]);
    let receipt = fs::read(f.root.join("receipt.json")).unwrap();
    let manifest = fs::read(f.root.join("manifest.json")).unwrap();
    let old_cli = fs::read(f.root.join("cli/version")).unwrap();
    let mut m = f.publish("1.2.4", &app, &setup);
    let exe = if cfg!(windows) { "larch.exe" } else { "larch" };
    let agent = if cfg!(windows) {
        "larch-agent.exe"
    } else {
        "larch-agent"
    };
    let entries = [
        (exe, program(), b'0', None),
        (agent, program(), b'0', None),
        ("version", &b"9.9.9"[..], b'0', None),
    ];
    let bytes = archive(&entries);
    let path = format!("/cli-{}-{FLAVOUR}-1.2.4.tar.zst", f.target);
    f.server.put(&path, bytes.clone());
    let a = artifact(
        format!("{}{path}", f.server.base),
        &bytes,
        entries.iter().map(|(n, b, _, _)| file(n, b)).collect(),
    );
    m["components"]["cli"][format!("{}-{FLAVOUR}", f.target)] = serde_json::to_value(a).unwrap();
    f.server.publish(&f.key, "1.2.4", m);
    let out = f.run(&["update", "--yes"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("version mismatch"));
    assert_eq!(fs::read(f.root.join("receipt.json")).unwrap(), receipt);
    assert_eq!(fs::read(f.root.join("manifest.json")).unwrap(), manifest);
    assert_eq!(fs::read(f.root.join("cli/version")).unwrap(), old_cli);
    assert!(!f.root.join("journal.json").exists());
    // The refused release is not left unpacked; its archives stay for the next try.
    let staged = files_under(&f.root.join(".staging"));
    assert!(
        !staged.is_empty() && staged.iter().all(|p| p.ends_with(".tar.zst")),
        "{staged:?}"
    );
}
#[test]
fn interactive_model_failure_happens_after_commit_and_yes_keeps_data() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    let mut m = f.publish("1.2.3", &app, &setup);
    m["models"] = serde_json::json!([{"display":"m3","repo":"org/repo","file":"m3.gguf","revision":"","sha256":"a".repeat(64),"size":1,"min_mem_gb":0,"license_url":"https://example.invalid/license"}]);
    f.server.publish(&f.key, "1.2.3", m);
    let mut child = f
        .command(&[])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    write!(child.stdin.take().unwrap(), "cli\ny\n1\ny\n").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(
        text.contains("Components committed; model download failed"),
        "{text}"
    );
    assert!(text.contains("https://example.invalid/license"));
    assert!(f.receipt().components.contains_key("cli"));
    assert!(!f.receipt().components.contains_key("app"));
    let data = f.roots.data_dir();
    fs::create_dir_all(data.join("chat")).unwrap();
    fs::write(data.join("chat/user"), "keep").unwrap();
    f.good(&["uninstall", "--yes"]);
    assert_eq!(fs::read_to_string(data.join("chat/user")).unwrap(), "keep");
}
/// The window ticks the model the plan names, by the graphics memory it also gives; a model that is
/// already on disk, whole, is only recorded.
#[test]
fn the_plan_names_a_first_model_and_one_on_disk_is_not_downloaded_again() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    let mut m = f.publish("1.2.3", &app, &setup);
    let model = |name: &str, gpu_gb: u64| {
        serde_json::json!({"display": name, "repo": "org/repo", "file": format!("{name}.gguf"),
            "revision": "a".repeat(40), "sha256": larch_fetch::sha256_bytes(b"fixture"), "size": 7,
            "min_mem_gb": 0, "gpu_gb": gpu_gb, "license_url": "https://example.invalid/license"})
    };
    m["models"] = serde_json::json!([model("huge", 9000), model("small", 0)]);
    f.server.publish(&f.key, "1.2.3", m);
    let args = ["install", "--cli", "--flavour", FLAVOUR, "--yes"];
    let plan = &lines(&f.good(&[&args[..], &["--dry-run", "--json"]].concat()))[0];
    assert_eq!(plan["first_model"], "small.gguf");
    assert!(plan["gpu_memory"].is_u64());
    f.good(&args);
    let file = f.roots.data_dir().join("models").join("small.gguf");
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    fs::write(&file, "fixture").unwrap();
    // The catalog's repository does not exist, so a download would fail.
    let out = lines(&f.good(&["model", "get", "small.gguf", "--yes", "--json"]));
    assert!(
        out.iter()
            .any(|l| l["component"] == "model" && l["done"] == 7)
    );
    assert_eq!(f.receipt().models[0].file, file.to_string_lossy());
}
#[test]
fn a_double_click_takes_its_channel_from_larch_setup_channel() {
    let f = Fixture::new();
    f.initial();
    let mut child = f
        .command(&[])
        .env("LARCH_SETUP_CHANNEL", "candidate")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    write!(child.stdin.take().unwrap(), "cli\ny\n").unwrap();
    assert!(!child.wait_with_output().unwrap().status.success());
    let requests = f.server.requests.lock().unwrap();
    assert!(
        requests
            .iter()
            .any(|r| r.contains("/channels/candidate.json"))
    );
    assert!(!requests.iter().any(|r| r.contains("/channels/stable.json")));
}
#[test]
fn relaunch_waits_for_the_app_shared_lock_then_starts_the_app() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    f.good(&["install", "--app", "--cli", "--flavour", FLAVOUR, "--yes"]);
    f.publish("1.2.4", &app, &setup);
    let c = &f.receipt().components["app"];
    let exe = c.dest.join(&c.files[0].0);
    let mut holder = Command::new(exe)
        .arg("--hold")
        .env("LARCH_INSTALL_ROOT", &f.root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(holder.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert_eq!(line.trim(), "ready");
    let mut update = f
        .command(&["update", "--relaunch-app", "--yes"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(update.try_wait().unwrap().is_none());
    writeln!(holder.stdin.take().unwrap(), "exit").unwrap();
    assert!(holder.wait().unwrap().success());
    let out = update.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(f.root.join("relaunch-marker").exists());
    assert_eq!(f.receipt().components["cli"].version, "1.2.4");
}

#[test]
fn uninstall_uses_signed_offline_cache_even_when_install_floors_are_no_longer_met() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    let mut m = f.publish("1.2.3", &app, &setup);
    f.good(&["install", "--cli", "--yes", "--flavour", FLAVOUR]);
    m["floors"]["glibc_min"] = "999.0".into();
    m["floors"]["macos_min"] = "999.0".into();
    m["floors"]["windows_min_build"] = u32::MAX.into();
    let bytes = serde_json::to_vec(&m).unwrap();
    fs::write(f.root.join("manifest.json"), &bytes).unwrap();
    fs::write(
        f.root.join("manifest.minisig"),
        sign(&f.key, &bytes, "1.2.3"),
    )
    .unwrap();
    f.server.files.lock().unwrap().clear();
    let count = f.server.requests.lock().unwrap().len();
    f.good(&["uninstall", "--yes"]);
    assert_eq!(f.server.requests.lock().unwrap().len(), count);
    assert!(!f.root.join("receipt.json").exists());
}

/// A child process that is killed and reaped if its test leaves before taking its output: a
/// failed assertion must not leave a setup running, holding the install lock and the test's files.
struct Reaped(Option<std::process::Child>);

impl Reaped {
    fn child(&mut self) -> &mut std::process::Child {
        self.0.as_mut().expect("output not taken")
    }
    /// Waits for the child to exit and gives what it wrote.
    fn output(&mut self) -> Output {
        let child = self.0.take().expect("output not taken");
        child.wait_with_output().unwrap()
    }
}

impl Drop for Reaped {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            // Already gone is fine; there is nothing more to do for a child that will not die.
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Runs `command`, which must end by itself within a minute rather than wait on a lock.
fn ends(command: &mut Command) -> Output {
    let child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut child = Reaped(Some(child));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while child.child().try_wait().unwrap().is_none() {
        assert!(std::time::Instant::now() < deadline, "still running");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    child.output()
}
/// The app and the installer window both check for updates as they open: on a slow network an
/// uninstall or a repair must not be refused meanwhile.
#[test]
fn an_update_check_holds_no_lock_while_it_waits_for_the_network() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    f.good(&["install", "--cli", "--yes", "--flavour", FLAVOUR]);
    f.publish("1.2.4", &app, &setup);
    let server_files = f.server.files.lock().unwrap();
    let asked = f.server.requests.lock().unwrap().len();
    let child = f
        .command(&["update", "--check", "--json"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut check = Reaped(Some(child));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while f.server.requests.lock().unwrap().len() == asked {
        assert!(check.child().try_wait().unwrap().is_none());
        assert!(std::time::Instant::now() < deadline, "no request");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    drop(Transaction::acquire(&f.root).expect("the check holds the lock"));
    drop(server_files);
    let out = check.output();
    assert!(out.status.success());
    assert_eq!(lines(&out)[0]["version"], "1.2.4");
}
/// The installer window reads the status first: it opens while another setup works.
#[test]
fn status_answers_while_another_setup_holds_the_lock() {
    let f = Fixture::new();
    f.initial();
    f.good(&["install", "--cli", "--yes", "--flavour", FLAVOUR]);
    let _guard = Transaction::acquire(&f.root).unwrap();
    let out = ends(&mut f.command(&["status", "--json"]));
    let got: Receipt = serde_json::from_value(lines(&out)[0].clone()).unwrap();
    assert_eq!(got, f.receipt());
}
/// The cache only saves a download, so one that does not read is as good as none.
#[test]
fn a_damaged_check_cache_does_not_stop_update_checks() {
    let f = Fixture::new();
    f.initial();
    f.good(&["install", "--cli", "--yes", "--flavour", FLAVOUR]);
    let cache = f.root.join("check-cache.json");
    fs::write(&cache, "{").unwrap();
    f.good(&["update", "--check"]);
    let cached: serde_json::Value = serde_json::from_slice(&fs::read(cache).unwrap()).unwrap();
    assert_eq!(cached["pointer"]["version"], "1.2.3");
}
/// "Restart to update" quits the app first, so whatever stops the update the app must come back,
/// with the marker it shows a failed update for.
#[test]
fn a_relaunching_update_that_cannot_start_reopens_the_app() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    f.good(&["install", "--app", "--cli", "--flavour", FLAVOUR, "--yes"]);
    f.publish("1.2.4", &app, &setup);
    let receipt = f.receipt();
    let marker = f.root.join("relaunch-marker");
    let reopened = |out: Output| {
        assert!(!out.status.success());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !fs::read_to_string(&marker).is_ok_and(|s| s == "--setup-error") {
            assert!(
                std::time::Instant::now() < deadline,
                "the app was not reopened: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        fs::remove_file(&marker).unwrap();
    };
    let update = ["update", "--relaunch-app", "--yes"];
    // `larch serve` in a terminal keeps the installation in use.
    let held = fs::File::open(f.root.join(".lock")).unwrap();
    held.lock_shared().unwrap();
    reopened(ends(
        f.command(&update).env("LARCH_SETUP_TEST_WAIT_MS", "300"),
    ));
    drop(held);
    // An unfinished journal that does not read.
    fs::write(f.root.join("journal.json"), "{}").unwrap();
    reopened(ends(&mut f.command(&update)));
    assert_eq!(f.receipt(), receipt);
}
#[test]
fn a_second_setup_process_exits_busy_while_the_first_fetches() {
    let f = Fixture::new();
    let (app, setup) = f.initial();
    f.good(&["install", "--cli", "--yes", "--flavour", FLAVOUR]);
    f.publish("1.2.4", &app, &setup);
    let server_files = f.server.files.lock().unwrap();
    let asked = f.server.requests.lock().unwrap().len();
    let update = || {
        let child = f
            .command(&["update", "--yes"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        Reaped(Some(child))
    };
    let mut first = update();
    // Only the setup holding the lock fetches, so its request for the channel waiting on the held
    // files means the first holds it. Seeing the lock busy is not enough: on Windows the first
    // takes it, starts its run copy and lets it go for the copy to take, and a second setup can
    // start in between. Freshly written binaries can take seconds to start on Windows (their
    // first scan).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let fetching = || {
        let requests = f.server.requests.lock().unwrap();
        (requests[asked..].iter()).any(|r| r.contains("/channels/stable.json"))
    };
    while !fetching() {
        if first.child().try_wait().unwrap().is_some() {
            let out = first.output();
            panic!(
                "first setup exited: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        assert!(
            std::time::Instant::now() < deadline,
            "first setup did not ask for the channel"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let receipt = fs::read(f.root.join("receipt.json")).unwrap();
    let log = fs::read(f.root.join("setup.log")).unwrap();
    // A second setup that wrongly got the lock would fetch, and wait out its network timeout on
    // the held files: it is given a minute, then stopped, so the failure is prompt and says why.
    let mut second = update();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while second.child().try_wait().unwrap().is_none() {
        assert!(
            std::time::Instant::now() < deadline,
            "second setup did not exit busy: it is still running"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let second = second.output();
    assert!(!second.status.success());
    let err = String::from_utf8_lossy(&second.stderr);
    assert!(err.contains("Another larch-setup is running"), "{err}");
    assert_eq!(fs::read(f.root.join("receipt.json")).unwrap(), receipt);
    assert_eq!(fs::read(f.root.join("setup.log")).unwrap(), log);
    drop(server_files);
    let out = first.output();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(f.receipt().components["cli"].version, "1.2.4");
}
#[test]
fn window_opens_the_installer_from_the_signed_setup_package_and_installs_nothing() {
    let f = Fixture::new();
    let exe = if cfg!(windows) { ".exe" } else { "" };
    let setup_name = format!("larch-setup{exe}");
    let window = if cfg!(target_os = "macos") {
        "Larch Setup.app/Contents/MacOS/larch-installer".to_owned()
    } else {
        format!("larch-installer{exe}")
    };
    let entries = [
        (setup_name.as_str(), program(), b'0', None),
        (window.as_str(), program(), b'0', None),
    ];
    let bytes = archive(&entries);
    let path = format!("/setup-{}-cpu-1.2.3.tar.zst", f.target);
    f.server.put(&path, bytes.clone());
    let setup = artifact(
        format!("{}{path}", f.server.base),
        &bytes,
        entries.iter().map(|(n, b, _, _)| file(n, b)).collect(),
    );
    let app = f.artifact("app", "1.2.3");
    f.publish("1.2.3", &app, &setup);
    // The fake window, started with no arguments, writes its marker into the install root.
    fs::create_dir_all(&f.root).unwrap();
    let temp = f.temp.0.join("tmp");
    fs::create_dir(&temp).unwrap();
    let o = f
        .command(&["window"])
        .env("TMPDIR", &temp)
        .env("TEMP", &temp)
        .env("TMP", &temp)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let marker = f.root.join("relaunch-marker");
    let start = std::time::Instant::now();
    while !marker.exists() && start.elapsed() < std::time::Duration::from_secs(20) {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(marker.exists(), "the window never started");
    let dirs: Vec<PathBuf> = fs::read_dir(&temp)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(dirs.len(), 1, "{dirs:?}");
    assert!(dirs[0].join("setup").join(&window).is_file());
    assert!(!dirs[0].join("setup.tar.zst").exists());
    assert!(!f.root.join("receipt.json").exists());
    fs::remove_dir_all(&dirs[0]).unwrap();
    // A window that exits at once with a failure is reported with its log, and leaves no folder.
    let o = f
        .command(&["window"])
        .env("TMPDIR", &temp)
        .env("TEMP", &temp)
        .env("TMP", &temp)
        .env("LARCH_TEST_WINDOW_FAILS", "1")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success());
    assert!(err.contains("did not start"), "{err}");
    assert!(err.contains("cannot open a display"), "{err}");
    assert!(err.contains("--terminal"), "{err}");
    assert_eq!(fs::read_dir(&temp).unwrap().count(), 0);
    // A package without the window is refused, and leaves no folder behind.
    let bare = f.artifact("setup", "1.2.4");
    f.publish("1.2.4", &app, &bare);
    let o = f
        .command(&["window"])
        .env("TMPDIR", &temp)
        .env("TEMP", &temp)
        .env("TMP", &temp)
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("no installer window"),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert_eq!(fs::read_dir(&temp).unwrap().count(), 0);
}
/// A release that offers the PDF table readers: an archive holding license files, the readers as a
/// nested archive and that archive's inventory, as release-manifest.py --tables packs them. `extra`
/// is one more payload file, `wrong` lists a reader file with another hash than it has, and
/// `unpacked` is the payload's size the manifest signs, else the right one.
fn tables_release(
    f: &Fixture,
    extra: Option<&str>,
    wrong: bool,
    unpacked: Option<u64>,
) -> (Artifact, Vec<u8>) {
    let mut entries: Vec<(&str, &[u8], u8, Option<&str>)> = vec![
        (
            "docling/venv/bin/docling",
            b"#!/bin/sh\necho docling\n",
            b'0',
            None,
        ),
        (
            "docling/models/layout/model.safetensors",
            b"weights",
            b'0',
            None,
        ),
        (
            "indra/venv/bin/indra-ocr",
            b"#!/bin/sh\necho indra\n",
            b'0',
            None,
        ),
        ("indra/models/det.onnx", b"onnx", b'0', None),
    ];
    if let Some(path) = extra {
        entries.push((path, b"extra", b'0', None));
    }
    let payload = archive(&entries);
    let mut listed: Vec<_> = entries.iter().map(|(n, b, _, _)| file(n, b)).collect();
    if wrong {
        listed[0].1 = "0".repeat(64);
    }
    let inventory = serde_json::to_vec(&listed).unwrap();
    let outer = [
        ("LICENSE", &b"license"[..]),
        ("payload.json", &inventory[..]),
        ("payload.tar.zst", &payload[..]),
    ];
    let bytes = archive(&outer.map(|(n, b)| (n, b, b'0', None)));
    let path = format!("/tables-{}-cpu-1.2.3.tar.zst", f.target);
    f.server.put(&path, bytes.clone());
    let a = artifact(
        format!("{}{path}", f.server.base),
        &bytes,
        outer.iter().map(|(n, b)| file(n, b)).collect(),
    );
    let (app, setup) = (f.artifact("app", "1.2.3"), f.artifact("setup", "1.2.3"));
    let mut m = f.publish("1.2.3", &app, &setup);
    let mut runtime = serde_json::to_value(&a).unwrap();
    runtime["provenance"] = "[]".into();
    runtime["unpacked"] = unpacked.unwrap_or(listed.iter().map(|f| f.2).sum()).into();
    m["runtimes"] = serde_json::json!({"tables": {format!("{}-cpu", f.target): runtime}});
    f.server.publish(&f.key, "1.2.3", m);
    (a, payload)
}
#[test]
fn table_readers_install_after_the_components_and_check_every_file() {
    let f = Fixture::new();
    let (a, _) = tables_release(&f, None, false, None);
    let plan = &lines(&f.good(&["install", "--cli", "--yes", "--json", "--dry-run"]))[0];
    // The download, the archive unpacked beside it and the readers from that, with the margin.
    let (unpacked, peak) = (55, a.size + a.files.iter().map(|f| f.2).sum::<u64>() + 55);
    assert_eq!(
        plan["tables"],
        serde_json::json!({"download": a.size, "unpacked": unpacked,
                           "required": peak + peak.div_ceil(10), "installed": false})
    );
    f.good(&["install", "--cli", "--yes"]);
    let data = f.roots.data_dir();
    assert!(!data.join("docling").exists(), "installed without asking");
    let out = f.good(&["tables", "get", "--json"]);
    let events = lines(&out);
    assert!(
        events
            .iter()
            .any(|l| l["event"] == "download" && l["component"] == "tables" && l["done"] == a.size)
    );
    assert!(
        events
            .iter()
            .any(|l| l["event"] == "unpack" && l["component"] == "tables")
    );
    assert_eq!(
        fs::read_to_string(data.join("docling/venv/bin/docling")).unwrap(),
        "#!/bin/sh\necho docling\n"
    );
    assert_eq!(
        fs::read(data.join("indra/models/det.onnx")).unwrap(),
        b"onnx"
    );
    assert!(!data.join(".tables-staging").exists());
    let plan = &lines(&f.good(&["install", "--cli", "--yes", "--json", "--dry-run"]))[0];
    assert_eq!(plan["tables"]["installed"], true);
    // The same release's readers, intact: nothing to download.
    let again = f.good(&["tables", "get", "--json"]);
    assert!(!lines(&again).iter().any(|l| l["event"] == "download"));
    assert!(String::from_utf8_lossy(&again.stderr).contains("are installed"));
    // A changed file, or one the package does not have, brings the package's own back.
    fs::write(data.join("indra/models/det.onnx"), "changed").unwrap();
    fs::write(data.join("docling/models/stray"), "stray").unwrap();
    let repair = f.good(&["tables", "get"]);
    assert!(String::from_utf8_lossy(&repair.stderr).contains("Installed the PDF table readers"));
    assert_eq!(
        fs::read(data.join("indra/models/det.onnx")).unwrap(),
        b"onnx"
    );
    assert!(!data.join("docling/models/stray").exists());
    // A purge takes them with the rest of Larch's data, and names none of their files.
    let out = f.good(&["uninstall", "--purge", "--yes"]);
    assert!(!String::from_utf8_lossy(&out.stderr).contains("unrecognized"));
    for name in ["docling", "indra", "tables.json"] {
        assert!(!data.join(name).exists(), "{name} survived the purge");
    }
}
#[test]
fn table_readers_that_differ_from_their_inventory_leave_the_old_ones() {
    for (extra, wrong, says) in [
        (None, true, "mismatch"),
        (Some("elsewhere/file"), false, "other folders"),
    ] {
        let f = Fixture::new();
        tables_release(&f, extra, wrong, None);
        f.good(&["install", "--cli", "--yes"]);
        let data = f.roots.data_dir();
        fs::create_dir_all(data.join("docling")).unwrap();
        fs::write(data.join("docling/old"), "old").unwrap();
        let out = f.run(&["tables", "get"]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains(says), "{err}");
        assert_eq!(fs::read_to_string(data.join("docling/old")).unwrap(), "old");
        assert!(!data.join("indra").exists() && !data.join("tables.json").exists());
    }
}
#[test]
fn table_readers_left_aside_by_a_stopped_install_come_back_before_anything_is_deleted() {
    let f = Fixture::new();
    tables_release(&f, None, false, None);
    f.good(&["install", "--cli", "--yes"]);
    f.good(&["tables", "get"]);
    let data = f.roots.data_dir();
    // Setup stopped between moving the old Docling aside and moving a newer release's in.
    let staging = data.join(".tables-staging");
    fs::create_dir_all(&staging).unwrap();
    fs::rename(data.join("docling"), staging.join("old-docling")).unwrap();
    let plan = &lines(&f.good(&["install", "--cli", "--yes", "--json", "--dry-run"]))[0];
    assert_eq!(plan["tables"]["installed"], false);
    // The next try is for that newer release, and its download fails.
    let record = data.join("tables.json");
    let mut r: serde_json::Value = serde_json::from_slice(&fs::read(&record).unwrap()).unwrap();
    r["sha256"] = "0".repeat(64).into();
    fs::write(&record, serde_json::to_vec(&r).unwrap()).unwrap();
    let path = format!("/tables-{}-cpu-1.2.3.tar.zst", f.target);
    f.server.put(&path, b"cut short".to_vec());
    let out = f.run(&["tables", "get"]);
    assert!(!out.status.success());
    assert_eq!(
        fs::read_to_string(data.join("docling/venv/bin/docling")).unwrap(),
        "#!/bin/sh\necho docling\n"
    );
    assert!(!staging.join("old-docling").exists());
}
#[test]
fn table_readers_setup_did_not_install_are_kept_under_another_name() {
    let f = Fixture::new();
    tables_release(&f, None, false, None);
    f.good(&["install", "--cli", "--yes"]);
    let data = f.roots.data_dir();
    // As scripts/install-table-readers.sh leaves them: no record of setup's.
    fs::create_dir_all(data.join("docling/venv/bin")).unwrap();
    fs::write(data.join("docling/venv/bin/docling"), "script").unwrap();
    fs::write(data.join("docling/notes"), "mine").unwrap();
    // A name already taken stops the install before it downloads, and changes nothing.
    fs::create_dir_all(data.join("docling.before-setup")).unwrap();
    let out = f.run(&["tables", "get", "--json"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("is taken"), "{err}");
    assert!(!lines(&out).iter().any(|l| l["event"] == "download"));
    assert_eq!(
        fs::read_to_string(data.join("docling/notes")).unwrap(),
        "mine"
    );
    fs::remove_dir(data.join("docling.before-setup")).unwrap();
    let out = f.good(&["tables", "get"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("Kept the PDF table readers"), "{err}");
    assert_eq!(
        fs::read_to_string(data.join("docling.before-setup/notes")).unwrap(),
        "mine"
    );
    assert_eq!(
        fs::read_to_string(data.join("docling/venv/bin/docling")).unwrap(),
        "#!/bin/sh\necho docling\n"
    );
    assert!(!data.join("indra.before-setup").exists());
    // A purge takes the kept copy with the rest of Larch's data.
    f.good(&["uninstall", "--purge", "--yes"]);
    assert!(!data.join("docling.before-setup").exists());
}
#[test]
fn table_readers_without_room_are_refused_before_they_download() {
    let f = Fixture::new();
    tables_release(&f, None, false, Some(u64::MAX / 4));
    f.good(&["install", "--cli", "--yes"]);
    let out = f.run(&["tables", "get", "--json"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("GB free"), "{err}");
    assert!(!lines(&out).iter().any(|l| l["event"] == "download"));
    assert!(!f.roots.data_dir().join(".tables-staging").exists());
}
#[test]
fn table_readers_that_unpack_to_more_than_their_signed_size_are_refused_and_cleared() {
    let f = Fixture::new();
    tables_release(&f, None, false, Some(54));
    f.good(&["install", "--cli", "--yes"]);
    let out = f.run(&["tables", "get"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("not the 54"), "{err}");
    let data = f.roots.data_dir();
    let staging = data.join(".tables-staging");
    assert!(!staging.join("package").exists() && !staging.join("readers").exists());
    // The checked download stays for the next try.
    let name = format!("tables-{}-cpu-1.2.3.tar.zst", f.target);
    assert!(staging.join(name).is_file());
    assert!(!data.join("docling").exists() && !data.join("tables.json").exists());
}
#[test]
fn a_release_without_table_readers_says_so() {
    let f = Fixture::new();
    f.initial();
    let plan = &lines(&f.good(&["install", "--cli", "--yes", "--json", "--dry-run"]))[0];
    assert!(plan["tables"].is_null());
    f.good(&["install", "--cli", "--yes"]);
    let out = f.run(&["tables", "get"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && err.contains("no PDF table readers"),
        "{err}"
    );
}
#[test]
fn a_double_click_install_asks_for_the_table_readers_after_the_plan() {
    let f = Fixture::new();
    tables_release(&f, None, false, None);
    let mut child = f
        .command(&[])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    write!(child.stdin.take().unwrap(), "cli\ny\ny\n").unwrap();
    let out = child.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{text}");
    assert!(
        text.contains("Also download the PDF table readers"),
        "{text}"
    );
    assert!(f.roots.data_dir().join("indra/models/det.onnx").is_file());
}
