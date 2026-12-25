//! The service outlives a moment without free file descriptors.
#![cfg(unix)]
use larch_task::{host, ipc::Client};
use std::{
    fs::File,
    os::unix::net::UnixStream,
    time::{Duration, Instant},
};

/// Alone in a process with few descriptors: it uses them all.
#[test]
fn few_descriptors_child() {
    if std::env::var_os("LARCH_TEST_FEW_DESCRIPTORS").is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("larch-descriptors-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.clone();
    let server = std::thread::spawn(move || host::serve(&target));
    let deadline = Instant::now() + Duration::from_secs(10);
    while Client::connect(&dir).is_err() {
        assert!(Instant::now() < deadline, "service never listened");
        std::thread::sleep(Duration::from_millis(20));
    }
    let mut held = Vec::new();
    while let Ok(file) = File::open("/dev/null") {
        held.push(file);
        assert!(held.len() < 4096, "the limit did not hold");
    }
    // One descriptor is left for a client's end; the service's was set aside before it blocked.
    // Others in the process then take each one the moment it is free, as a busy app does.
    held.pop();
    let client = UnixStream::connect(dir.join("runtime-service/service.sock")).unwrap();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let takers: Vec<_> = (0..4)
        .map(|_| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut mine = Vec::new();
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    mine.extend(File::open("/dev/null"));
                }
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(100));
    drop(client);
    std::thread::sleep(Duration::from_millis(500));
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for taker in takers {
        taker.join().unwrap();
    }
    drop(held);
    let ended = server.is_finished();
    let how = ended.then(|| server.join().unwrap());
    if !ended {
        Client::connect(&dir).unwrap().shutdown().unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!ended, "the service ended: {how:?}");
}

#[test]
fn the_service_outlives_a_moment_without_file_descriptors() {
    let status = std::process::Command::new("sh")
        .args([
            "-c",
            "ulimit -n 64; exec \"$0\" --exact few_descriptors_child",
        ])
        .arg(std::env::current_exe().unwrap())
        .env("LARCH_TEST_FEW_DESCRIPTORS", "1")
        .status()
        .unwrap();
    assert!(status.success());
}
