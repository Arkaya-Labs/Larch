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

/// `larch args`, with every place models are looked for moved into `home`.
fn larch(home: &Path, args: &[&str], path: Option<&Path>) -> Output {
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
        .env_remove("LARCH_API_KEY");
    if let Some(dir) = path {
        let paths = std::env::var_os("PATH").unwrap_or_default();
        let mut all = vec![dir.to_path_buf()];
        all.extend(std::env::split_paths(&paths));
        cmd.env("PATH", std::env::join_paths(all).unwrap());
    }
    cmd.output().unwrap()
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
    assert!(!out.status.success());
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
    fs::remove_dir_all(&home).unwrap();
}

/// A running `larch serve` is used as it is, and the agent's exit code is launch's.
#[cfg(unix)]
#[test]
fn launch_runs_claude_against_a_running_server() {
    use std::{
        io::{Read, Write},
        os::unix::fs::PermissionsExt,
        thread,
    };
    let home = scratch("claude");
    let bin = home.join("bin");
    fs::create_dir_all(&bin).unwrap();
    let claude = bin.join("claude");
    fs::write(
        &claude,
        "#!/bin/sh\necho \"url=$ANTHROPIC_BASE_URL sonnet=$ANTHROPIC_DEFAULT_SONNET_MODEL args=$*\"\nexit 7\n",
    )
    .unwrap();
    fs::set_permissions(&claude, fs::Permissions::from_mode(0o755)).unwrap();
    // Stands in for larch serve: its /v1/models, once.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        // The whole head, as serve reads it, before the answer.
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") && conn.read(&mut byte).is_ok_and(|n| n == 1) {
            head.push(byte[0]);
        }
        let body = r#"{"object":"list","data":[{"id":"m12","object":"model"}]}"#;
        let reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        conn.write_all(reply.as_bytes()).unwrap();
    });
    let port = port.to_string();
    let args = ["launch", "claude", "--port", &port, "--", "-p", "hi"];
    let out = larch(&home, &args, Some(&bin));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(7), "{out:?}");
    assert_eq!(
        stdout.trim(),
        format!("url=http://127.0.0.1:{port} sonnet=m12 args=-p hi")
    );
    fs::remove_dir_all(&home).unwrap();
}
