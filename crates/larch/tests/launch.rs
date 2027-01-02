//! `-m` by name and `larch launch` through the CLI.

use std::{
    fs,
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Command, Output},
};

/// A folder of this test's own, empty.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("larch-launch-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// `larch args`, with every place models are looked for moved into `home`, run to its end.
fn larch(home: &Path, args: &[&str], path: Option<&Path>) -> Output {
    larch_command(home, args, path).output().unwrap()
}

/// The command [`larch`] runs, to start it some other way.
fn larch_command(home: &Path, args: &[&str], path: Option<&Path>) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_larch"));
    cmd.args(args)
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("XDG_DATA_HOME", home.join("data"))
        .env("XDG_CACHE_HOME", home.join("cache"))
        .env("LOCALAPPDATA", home.join("local"))
        .env("APPDATA", home.join("roaming"))
        .env("OLLAMA_MODELS", home.join("ollama"))
        .env_remove("HF_HOME")
        .env_remove("HF_HUB_CACHE")
        .env_remove("HUGGINGFACE_HUB_CACHE")
        .env_remove("LLAMA_CACHE")
        .env_remove("LARCH_API_KEY")
        .env_remove("CLAUDE_CODE_MAX_OUTPUT_TOKENS");
    if let Some(dir) = path {
        let paths = std::env::var_os("PATH").unwrap_or_default();
        let mut all = vec![dir.to_path_buf()];
        all.extend(std::env::split_paths(&paths));
        cmd.env("PATH", std::env::join_paths(all).unwrap());
    }
    cmd
}

/// Stands in for `larch serve` on a free port: its `/v1/models`, once.
fn models_once(context: u32) -> u16 {
    use std::io::{Read, Write};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        // The whole head, as serve reads it, before the answer.
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") && conn.read(&mut byte).is_ok_and(|n| n == 1) {
            head.push(byte[0]);
        }
        let body = format!(
            r#"{{"object":"list","data":[{{"id":"m12","object":"model","owned_by":"larch","context_length":{context}}}]}}"#
        );
        let reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        conn.write_all(reply.as_bytes()).unwrap();
    });
    port
}

/// An executable `bin/claude` in `home` running `script`.
#[cfg(unix)]
fn fake_claude(home: &Path, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let bin = home.join("bin");
    fs::create_dir_all(&bin).unwrap();
    let claude = bin.join("claude");
    fs::write(&claude, format!("#!/bin/sh\n{script}")).unwrap();
    fs::set_permissions(&claude, fs::Permissions::from_mode(0o755)).unwrap();
    bin
}

#[test]
fn serve_finds_an_ollama_model_by_its_tag() {
    let home = scratch("ollama");
    let ollama = home.join("ollama");
    let manifest = ollama.join("manifests/registry.ollama.ai/library/qwen3.5");
    fs::create_dir_all(&manifest).unwrap();
    fs::create_dir_all(ollama.join("blobs")).unwrap();
    fs::write(ollama.join("blobs/sha256-ab12"), "not a model").unwrap();
    fs::write(
        manifest.join("9b"),
        r#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:ab12"}]}"#,
    )
    .unwrap();
    let out = larch(
        &home,
        &["serve", "-m", "qwen3.5:9b", "--cpu", "--port", "0"],
        None,
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    let blob = ollama.join("blobs").join("sha256-ab12");
    // Found and read in place; the file itself is not a GGUF, so the load then fails.
    assert!(
        stderr.contains(&format!("larch: qwen3.5:9b is {}", blob.display())),
        "{stderr}"
    );
    assert_eq!(out.status.code(), Some(larch::supervise::STARTUP_EXIT));
    assert!(
        stderr.contains("ERROR: server failed to start; server stopped:"),
        "{stderr}"
    );
    assert!(
        !stderr
            .lines()
            .any(|line| line == larch::supervise::READY_LINE),
        "{stderr}"
    );
    let out = larch(
        &home,
        &["serve", "-m", "nothing:1b", "--cpu", "--port", "0"],
        None,
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("model not found; looked in: nothing:1b"),
        "{stderr}"
    );
    fs::remove_dir_all(&home).unwrap();
}

/// An agent that is not installed is said before the model loads, which can take minutes.
#[test]
fn launch_looks_for_the_agent_before_it_starts_a_server() {
    let home = scratch("no-agent");
    // A port nothing listens on: bound, then let go.
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr();
    let port = port.unwrap().port().to_string();
    let args = ["launch", "codex", "-m", "nothing:1b", "--port", &port];
    // PATH without the folders that hold a codex. The rest stays: a CUDA build of larch.exe loads
    // its runtime DLLs from it, and without them it ends before it says anything.
    let paths = std::env::var_os("PATH").unwrap_or_default();
    let names = ["codex", "codex.exe", "codex.cmd"];
    let rest = std::env::split_paths(&paths)
        .filter(|dir| !names.iter().any(|name| dir.join(name).is_file()));
    let out = larch_command(&home, &args, None)
        .env("PATH", std::env::join_paths(rest).unwrap())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("codex is not on PATH"), "{stderr}");
    assert!(!stderr.contains("model not found"), "{stderr}");
    fs::remove_dir_all(&home).unwrap();
}

/// `larch serve` with no GPU names the option that runs without one.
#[test]
fn serve_without_a_gpu_names_the_cpu_option() {
    if larch_kernels::device_count() != Ok(0) {
        return; // this machine has one
    }
    let home = scratch("no-gpu");
    let model = home.join("m.gguf");
    fs::write(&model, "").unwrap();
    let out = larch(
        &home,
        &["serve", "-m", model.to_str().unwrap(), "--port", "0"],
        None,
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(larch::supervise::STARTUP_EXIT));
    assert!(stderr.contains("use --cpu"), "{stderr}");
    fs::remove_dir_all(&home).unwrap();
}

#[test]
fn launch_without_a_server_or_a_model_says_what_to_pass() {
    let home = scratch("none");
    // A port nothing listens on: bound, then let go.
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let out = larch(
        &home,
        &["launch", "claude", "--port", &port.to_string()],
        None,
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(
        stderr.contains("pass -m with the model to serve"),
        "{stderr}"
    );
    // Codex runs as the others do: it starts a server for its model, which is not found here.
    let port = port.to_string();
    let bin = home.join("bin");
    fs::create_dir_all(&bin).unwrap();
    fs::write(bin.join("codex"), "").unwrap();
    fs::write(bin.join("codex.exe"), "").unwrap();
    let out = larch(
        &home,
        &["launch", "codex", "-m", "nothing:1b", "--port", &port],
        Some(&bin),
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("model not found"), "{stderr}");
    assert!(
        stderr.contains("ERROR: server failed to start; server stopped:"),
        "{stderr}"
    );
    assert!(stderr.contains("agent not started"), "{stderr}");
    assert!(
        !stderr
            .lines()
            .any(|line| line == larch::supervise::READY_LINE),
        "{stderr}"
    );
    fs::remove_dir_all(&home).unwrap();
}

/// A running `larch serve` is used as it is, and the agent's exit code is launch's.
#[cfg(unix)]
#[test]
fn launch_runs_claude_against_a_running_server() {
    let home = scratch("claude");
    let bin = fake_claude(
        &home,
        "echo \"url=$ANTHROPIC_BASE_URL sonnet=$ANTHROPIC_DEFAULT_SONNET_MODEL context=$CLAUDE_CODE_MAX_CONTEXT_TOKENS output=$CLAUDE_CODE_MAX_OUTPUT_TOKENS\"\nargs=\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = --settings ]; then cat \"$2\"; shift; args=\"$args SETTINGS\"; else args=\"$args $1\"; fi\n  shift\ndone\necho\necho \"args=$args\"\nexit 7\n",
    );
    for (context, output) in [(65_536, 16_384), (262_144, 32_000)] {
        let port = models_once(context).to_string();
        // The user's own `--settings`, which would be the only one Claude Code reads, joins larch's,
        // in its place: there it ends the list of tools before the prompt.
        let own = r#"{"env": {"FOO": "1"}, "includeCoAuthoredBy": false}"#;
        let args = [
            "launch",
            "claude",
            "--port",
            &port,
            "--",
            "-p",
            "--allowedTools",
            "Read",
            "--settings",
            own,
            "hi",
        ];
        let out = larch(&home, &args, Some(&bin));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(7), "{out:?}");
        let lines: Vec<&str> = stdout.lines().collect();
        assert_eq!(
            lines[0],
            format!("url=http://127.0.0.1:{port} sonnet=m12 context={context} output={output}")
        );
        // The same through its settings, which the user's own settings file does not beat.
        let settings: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(
            settings["env"]["ANTHROPIC_BASE_URL"],
            format!("http://127.0.0.1:{port}")
        );
        assert_eq!(settings["env"]["FOO"], "1");
        assert_eq!(settings["includeCoAuthoredBy"], false);
        assert_eq!(lines[2..], ["args= -p --allowedTools Read SETTINGS hi"]);
    }
    // The settings file, which may hold the server's key, goes with the launch.
    let left = fs::read_dir(home.join("data/larch/launch")).map_or(0, Iterator::count);
    assert_eq!(left, 0);
    fs::remove_dir_all(&home).unwrap();
}

/// On Windows npm installs a .cmd shim. It must receive the same environment as a native agent.
#[cfg(windows)]
#[test]
fn launch_runs_claude_command_shim() {
    let home = scratch("claude-cmd");
    let bin = home.join("bin");
    fs::create_dir_all(&bin).unwrap();
    fs::write(
        bin.join("claude.cmd"),
        "@echo off\r\necho context=%CLAUDE_CODE_MAX_CONTEXT_TOKENS% output=%CLAUDE_CODE_MAX_OUTPUT_TOKENS%\r\nexit /b 7\r\n",
    )
    .unwrap();
    let port = models_once(65_536).to_string();
    let mut cmd = larch_command(&home, &["launch", "claude", "--port", &port], None);
    // The test shim first, and no folder with a real claude.exe, which would satisfy the test. The
    // rest of PATH stays: a CUDA build of larch.exe loads its runtime DLLs from it, and without them
    // it exits STATUS_DLL_NOT_FOUND (0xC0000135) before it runs.
    let paths = std::env::var_os("PATH").unwrap_or_default();
    let rest = std::env::split_paths(&paths).filter(|dir| !dir.join("claude.exe").is_file());
    cmd.env(
        "PATH",
        std::env::join_paths(std::iter::once(bin).chain(rest)).unwrap(),
    );
    let out = cmd.output().unwrap();
    assert_eq!(out.status.code(), Some(7), "{out:?}");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "context=65536 output=16384"
    );
    fs::remove_dir_all(&home).unwrap();
}

/// The terminal's Ctrl-C reaches the whole foreground process group. A TUI agent stops its turn on
/// it and runs on, and so must launch, which holds its server and the terminal for it.
#[cfg(unix)]
#[test]
fn ctrl_c_stops_the_agents_turn_not_launch() {
    use std::{
        os::unix::process::CommandExt,
        process::Stdio,
        thread,
        time::{Duration, Instant},
    };
    let home = scratch("ctrl-c");
    let ready = home.join("ready");
    // Ready a moment after the spawn, past launch's own setup for Ctrl-C.
    let script = format!(
        "got=0\ntrap 'got=1' INT\nsleep 0.2\n: > '{}'\nwhile [ $got = 0 ]; do sleep 0.05; done\n\
         echo kept running\nexit 7\n",
        ready.display()
    );
    let bin = fake_claude(&home, &script);
    let port = models_once(65_536).to_string();
    let mut launch = larch_command(&home, &["launch", "claude", "--port", &port], Some(&bin));
    // A process group of its own, as a shell gives a foreground job.
    let child = launch
        .process_group(0)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let begun = Instant::now();
    while !ready.exists() {
        assert!(
            begun.elapsed() < Duration::from_secs(30),
            "the agent never started"
        );
        thread::sleep(Duration::from_millis(20));
    }
    let group = format!("-{}", child.id());
    let kill = Command::new("kill").args(["-INT", "--", &group]).status();
    assert!(kill.unwrap().success());
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(7), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "kept running");
    fs::remove_dir_all(&home).unwrap();
}
