//! Filesystem and HTTP boundaries, using subprocess environments and local servers only.

use larch_fetch::{
    DownloadError, IndexEntry, download, download_parallel, hex, index_add, index_read, part_path,
};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    thread,
};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "larch-fetch-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn child_command(mode: &str) -> Command {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "child", "--nocapture"])
        .env("LARCH_FETCH_CHILD", mode)
        .stdout(Stdio::null());
    cmd
}

#[test]
fn child() {
    match std::env::var("LARCH_FETCH_CHILD").as_deref() {
        Ok("directories") => {
            assert_eq!(
                larch_fetch::data_dir().unwrap(),
                PathBuf::from(std::env::var_os("EXPECT_DATA").unwrap())
            );
            assert_eq!(
                larch_fetch::install_root().unwrap(),
                PathBuf::from(std::env::var_os("EXPECT_ROOT").unwrap())
            );
        }
        Ok("missing") => {
            assert_eq!(
                larch_fetch::data_dir().unwrap_err().to_string(),
                "set --data-dir: no per-user data directory"
            );
        }
        Ok("add") => {
            let data = PathBuf::from(std::env::var_os("INDEX_DATA").unwrap());
            let worker = std::env::var("INDEX_WORKER").unwrap();
            for i in 0..50 {
                index_add(&data, entry(format!("{worker}-{i}"))).unwrap();
            }
        }
        _ => {}
    }
}

#[test]
fn per_user_directories_and_overrides() {
    let dir = Temp::new();
    #[cfg(windows)]
    let (data, root) = (
        dir.0.join("local/larch"),
        dir.0.join("local/Programs/larch"),
    );
    #[cfg(target_os = "macos")]
    let (data, root) = (
        dir.0.join("Library/Application Support/larch"),
        dir.0.join("Library/Application Support/larch-install"),
    );
    #[cfg(all(unix, not(target_os = "macos")))]
    let (data, root) = (dir.0.join("xdg/larch"), dir.0.join("xdg/larch-install"));
    let mut cmd = child_command("directories");
    cmd.env("HOME", &dir.0)
        .env("LOCALAPPDATA", dir.0.join("local"))
        .env("XDG_DATA_HOME", dir.0.join("xdg"))
        .env_remove("LARCH_INSTALL_ROOT")
        .env("EXPECT_DATA", &data)
        .env("EXPECT_ROOT", &root);
    assert!(cmd.status().unwrap().success());
    assert!(
        cmd.env("LARCH_INSTALL_ROOT", dir.0.join("override"))
            .env("EXPECT_ROOT", dir.0.join("override"))
            .status()
            .unwrap()
            .success()
    );
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        cmd.env_remove("LARCH_INSTALL_ROOT")
            .env("EXPECT_DATA", dir.0.join(".local/share/larch"))
            .env("EXPECT_ROOT", dir.0.join(".local/share/larch-install"));
        for xdg in ["relative/path", ""] {
            assert!(cmd.env("XDG_DATA_HOME", xdg).status().unwrap().success());
        }
    }
    assert!(
        child_command("missing")
            .env_remove("HOME")
            .env_remove("LOCALAPPDATA")
            .env_remove("XDG_DATA_HOME")
            .status()
            .unwrap()
            .success()
    );
}

fn entry(file: String) -> IndexEntry {
    IndexEntry {
        file,
        repo: "org/model".into(),
        revision: "revision".into(),
        sha256: "a".repeat(64),
        size: 7,
        alias: None,
    }
}

#[test]
fn concurrent_processes_keep_every_index_entry_and_replace_by_file() {
    let dir = Temp::new();
    let mut a = child_command("add")
        .env("INDEX_DATA", &dir.0)
        .env("INDEX_WORKER", "a")
        .spawn()
        .unwrap();
    let mut b = child_command("add")
        .env("INDEX_DATA", &dir.0)
        .env("INDEX_WORKER", "b")
        .spawn()
        .unwrap();
    assert!(a.wait().unwrap().success());
    assert!(b.wait().unwrap().success());
    let entries = index_read(&dir.0).unwrap();
    assert_eq!(entries.len(), 100);
    for worker in ["a", "b"] {
        for i in 0..50 {
            assert!(entries.contains(&entry(format!("{worker}-{i}"))));
        }
    }
    let mut replacement = entry("a-0".into());
    replacement.size = 99;
    index_add(&dir.0, replacement.clone()).unwrap();
    let entries = index_read(&dir.0).unwrap();
    assert_eq!(entries.len(), 100);
    assert!(entries.contains(&replacement));
    fs::write(dir.0.join("models/index.json"), "broken").unwrap();
    assert!(index_add(&dir.0, entry("new".into())).is_err());
    assert_eq!(
        fs::read(dir.0.join("models/index.json")).unwrap(),
        b"broken"
    );
}

fn request(stream: &TcpStream) -> String {
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .unwrap();
    let mut reader = BufReader::new(stream);
    let mut request = String::new();
    loop {
        let mut line = String::new();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
        request.push_str(&line);
        if line == "\r\n" {
            return request.to_ascii_lowercase();
        }
    }
}

#[test]
fn a_half_download_resumes_with_if_range_and_verifies_all_bytes() {
    let dir = Temp::new();
    let dest = dir.0.join("artifact");
    fs::write(&dest, b"old installation").unwrap();
    let data: Vec<u8> = (0..512 * 1024).map(|i| (i % 251) as u8).collect();
    let hash = hex(&Sha256::digest(&data));
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/file", server.local_addr().unwrap());
    let served = data.clone();
    let worker = thread::spawn(move || {
        for i in 0..2 {
            let (mut stream, _) = server.accept().unwrap();
            let req = request(&stream);
            let start = if i == 0 { 0 } else { served.len() / 2 };
            assert!(req.contains(&format!("range: bytes={start}-\r\n")));
            if i == 1 {
                assert!(req.contains("if-range: \"v1\"\r\n"));
            }
            write!(stream, "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n", served.len()-start, start, served.len()-1, served.len()).unwrap();
            let end = if i == 0 {
                served.len() / 2
            } else {
                served.len()
            };
            stream.write_all(&served[start..end]).unwrap();
        }
    });
    // The torn body is tried again at once, from where the `.part` file ends; the destination
    // stays the old file until the whole is verified.
    let mut resumed = false;
    download(&url, None, &dest, &hash, data.len() as u64, |have, got| {
        resumed |= have == (data.len() / 2) as u64 && got == 0;
        if !resumed {
            assert_eq!(fs::read(&dest).unwrap(), b"old installation");
        }
        true
    })
    .unwrap();
    assert!(resumed);
    assert_eq!(fs::read(&dest).unwrap(), data);
    assert!(!part_path(&dest).exists());
    worker.join().unwrap();
}

#[test]
fn cancel_holds_while_the_first_range_trickles_in() {
    let dir = Temp::new();
    let dest = dir.0.join("model.gguf");
    let size: u64 = 32 << 20;
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/file", server.local_addr().unwrap());
    // The first 8 MiB range at 80 KiB/s: about 100 s if Cancel waited for it.
    thread::spawn(move || {
        let (mut stream, _) = server.accept().unwrap();
        assert!(request(&stream).contains(&format!("range: bytes=0-{}\r\n", (8 << 20) - 1)));
        write!(stream, "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 0-{}/{size}\r\nConnection: close\r\n\r\n", 8 << 20, (8 << 20) - 1).unwrap();
        while stream.write_all(&[7; 4096]).is_ok() {
            thread::sleep(std::time::Duration::from_millis(50));
        }
    });
    let request = |start: u64, end: Option<u64>, _: Option<&str>| {
        let end = end.map_or(String::new(), |e| e.to_string());
        ureq::get(&url)
            .set("Range", &format!("bytes={start}-{end}"))
            .call()
            .map_err(Box::new)
    };
    let at = std::time::Instant::now();
    let mut moved = false;
    let r = download_parallel(&dest, None, size, request, |_, got| {
        moved |= got > 0;
        !moved
    });
    assert!(matches!(r, Err(DownloadError::Cancelled)), "{r:?}");
    assert!(moved, "progress never saw the first range's bytes");
    assert!(at.elapsed() < std::time::Duration::from_secs(10));
    assert!(!dest.exists());
}

#[test]
fn redirect_to_another_port_never_gets_the_bearer_token() {
    let dir = Temp::new();
    let origin = TcpListener::bind("127.0.0.1:0").unwrap();
    let cdn = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/file", origin.local_addr().unwrap());
    let redirected = format!("http://{}/file", cdn.local_addr().unwrap());
    let a = thread::spawn(move || {
        let (mut stream, _) = origin.accept().unwrap();
        assert!(request(&stream).contains("authorization: bearer test-token\r\n"));
        write!(stream, "HTTP/1.1 302 Found\r\nLocation: {redirected}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
    });
    let b = thread::spawn(move || {
        let (mut stream, _) = cdn.accept().unwrap();
        assert!(!request(&stream).contains("authorization:"));
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndata")
            .unwrap();
    });
    download(
        &url,
        Some("test-token"),
        &dir.0.join("artifact"),
        &hex(&Sha256::digest(b"data")),
        4,
        |_, _| true,
    )
    .unwrap();
    a.join().unwrap();
    b.join().unwrap();
}

#[test]
fn a_large_download_takes_ranges_at_once_straight_from_where_it_redirected() {
    use std::sync::{Arc, atomic::AtomicUsize};
    let dir = Temp::new();
    let dest = dir.0.join("model.gguf");
    // Three 8 MiB pieces.
    let data: Arc<Vec<u8>> = Arc::new((0..24 << 20).map(|i| (i % 251) as u8).collect());
    let hash = hex(&Sha256::digest(&*data));
    let origin = TcpListener::bind("127.0.0.1:0").unwrap();
    let cdn = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/file", origin.local_addr().unwrap());
    let redirected = format!("http://{}/signed", cdn.local_addr().unwrap());
    let origin_hits = Arc::new(AtomicUsize::new(0));
    let hits = origin_hits.clone();
    thread::spawn(move || {
        for stream in origin.incoming() {
            let mut stream = stream.unwrap();
            assert!(request(&stream).contains("authorization: bearer test-token\r\n"));
            hits.fetch_add(1, Ordering::SeqCst);
            write!(stream, "HTTP/1.1 302 Found\r\nLocation: {redirected}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
        }
    });
    let (cdn_hits, open, peak) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let (served, hits, now, most) = (data.clone(), cdn_hits.clone(), open.clone(), peak.clone());
    thread::spawn(move || {
        for stream in cdn.incoming() {
            let mut stream = stream.unwrap();
            let (served, hits, now, most) =
                (served.clone(), hits.clone(), now.clone(), most.clone());
            thread::spawn(move || {
                let req = request(&stream);
                assert!(!req.contains("authorization:"));
                let range = req.split("range: bytes=").nth(1).unwrap();
                let range = range.split("\r\n").next().unwrap();
                let (a, b) = range.split_once('-').unwrap();
                let a: usize = a.parse().unwrap();
                let b: usize = b.parse().map_or(served.len() - 1, |b: usize| b);
                hits.fetch_add(1, Ordering::SeqCst);
                most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                // Long enough that the connections a parallel download keeps busy overlap here.
                thread::sleep(std::time::Duration::from_millis(300));
                write!(stream, "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {a}-{b}/{}\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n", b + 1 - a, served.len()).unwrap();
                stream.write_all(&served[a..=b]).unwrap();
                now.fetch_sub(1, Ordering::SeqCst);
            });
        }
    });
    download(
        &url,
        Some("test-token"),
        &dest,
        &hash,
        data.len() as u64,
        |_, _| true,
    )
    .unwrap();
    assert!(fs::read(&dest).unwrap() == *data);
    assert_eq!(
        origin_hits.load(Ordering::SeqCst),
        1,
        "only the first range asks the origin"
    );
    assert_eq!(
        cdn_hits.load(Ordering::SeqCst),
        3,
        "one request per 8 MiB piece"
    );
    assert!(
        peak.load(Ordering::SeqCst) >= 2,
        "the pieces after the first were fetched one at a time"
    );
}

#[test]
fn bad_sizes_ranges_and_hashes_never_replace_the_destination() {
    for (headers, body, size, hash) in [
        (
            "200 OK\r\nContent-Length: 4",
            "data",
            3,
            hex(&Sha256::digest(b"dat")),
        ),
        (
            "200 OK\r\nContent-Length: 4",
            "data",
            4,
            hex(&Sha256::digest(b"nope")),
        ),
        (
            "206 Partial Content\r\nContent-Length: 4\r\nContent-Range: bytes 4-3/4",
            "data",
            4,
            hex(&Sha256::digest(b"data")),
        ),
    ] {
        let dir = Temp::new();
        let dest = dir.0.join("artifact");
        fs::write(&dest, b"old").unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            request(&stream);
            write!(
                stream,
                "HTTP/1.1 {headers}\r\nConnection: close\r\n\r\n{body}"
            )
            .unwrap();
        });
        assert!(download(&url, None, &dest, &hash, size, |_, _| true).is_err());
        assert_eq!(fs::read(dest).unwrap(), b"old");
        server.join().unwrap();
    }
}

#[cfg(unix)]
#[test]
fn partial_files_never_follow_symlinks_or_modify_hardlinked_user_files() {
    use std::os::unix::fs::symlink;
    for (etag, hard) in [(false, false), (true, false), (false, true), (true, true)] {
        let dir = Temp::new();
        let dest = dir.0.join("artifact");
        let user = dir.0.join("user");
        fs::write(&user, "keep").unwrap();
        let mut path = part_path(&dest);
        if etag {
            let mut name = path.into_os_string();
            name.push(".etag");
            path = PathBuf::from(name);
        }
        if hard {
            fs::hard_link(&user, &path).unwrap();
        } else {
            symlink(&user, &path).unwrap();
        }
        assert!(
            download(
                "http://127.0.0.1:1/not-contacted",
                None,
                &dest,
                &"a".repeat(64),
                4,
                |_, _| true
            )
            .is_err()
        );
        assert_eq!(fs::read_to_string(user).unwrap(), "keep");
    }
}

/// How the test server answers the nth request for a range start: what failed before it served.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    /// 503 Service Unavailable.
    Busy,
    /// The connection closes before any header.
    Dropped,
    /// A 206 (or a 200 for a single stream) whose body stops half-way.
    Torn,
    /// A whole body, 64 KiB every 100 ms, until the client goes.
    Slow,
}

/// A server for `data` that answers the requests starting at each offset in `faults` with those
/// faults first, in order, then serves; and records every range start asked for.
fn faulty(
    data: std::sync::Arc<Vec<u8>>,
    faults: Vec<(usize, Vec<Fault>)>,
    ranges: bool,
) -> (String, std::sync::Arc<std::sync::Mutex<Vec<usize>>>) {
    use std::sync::{Arc, Mutex};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/file", listener.local_addr().unwrap());
    let asked = Arc::new(Mutex::new(Vec::new()));
    let faults = Arc::new(Mutex::new(faults));
    let log = asked.clone();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let (served, faults, log) = (data.clone(), faults.clone(), log.clone());
            thread::spawn(move || {
                let req = request(&stream);
                let range = req.split("range: bytes=").nth(1).unwrap();
                let range = range.split("\r\n").next().unwrap();
                let (a, b) = range.split_once('-').unwrap();
                let a: usize = a.parse().unwrap();
                let b: usize = b.parse().map_or(served.len() - 1, |b: usize| b);
                log.lock().unwrap().push(a);
                let fault = {
                    let mut faults = faults.lock().unwrap();
                    faults
                        .iter_mut()
                        .find(|(at, f)| *at == a && !f.is_empty())
                        .map(|(_, f)| f.remove(0))
                };
                let (a, head) = match ranges {
                    true => (
                        a,
                        format!(
                            "206 Partial Content\r\nContent-Range: bytes {a}-{b}/{}\r\nETag: \"v1\"",
                            served.len()
                        ),
                    ),
                    false => (0, "200 OK".to_owned()),
                };
                let body = &served[a..=if ranges { b } else { served.len() - 1 }];
                match fault {
                    Some(Fault::Busy) => {
                        write!(stream, "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                    }
                    Some(Fault::Dropped) => {}
                    Some(Fault::Slow) => {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 {head}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        for chunk in body.chunks(64 << 10) {
                            if stream.write_all(chunk).is_err() {
                                break;
                            }
                            thread::sleep(std::time::Duration::from_millis(100));
                        }
                    }
                    torn => {
                        write!(
                            stream,
                            "HTTP/1.1 {head}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .unwrap();
                        let end = if torn.is_some() {
                            body.len() / 2
                        } else {
                            body.len()
                        };
                        let _ = stream.write_all(&body[..end]);
                    }
                }
            });
        }
    });
    (url, asked)
}

/// A busy server, a dropped connection and a body torn off half-way are each tried again after a
/// short wait, on the first piece and on a later one, instead of ending a model's download.
#[test]
fn busy_dropped_and_torn_ranges_are_tried_again() {
    let dir = Temp::new();
    let dest = dir.0.join("model.gguf");
    // Three 8 MiB pieces.
    let data = std::sync::Arc::new((0..24 << 20).map(|i| (i % 253) as u8).collect::<Vec<u8>>());
    let hash = hex(&Sha256::digest(&*data));
    let (url, asked) = faulty(
        data.clone(),
        vec![
            (0, vec![Fault::Busy, Fault::Torn]),
            (16 << 20, vec![Fault::Dropped, Fault::Torn]),
        ],
        true,
    );
    download(&url, None, &dest, &hash, data.len() as u64, |_, _| true).unwrap();
    assert!(fs::read(&dest).unwrap() == *data);
    let asked = asked.lock().unwrap();
    assert_eq!(asked.iter().filter(|&&a| a == 0).count(), 3, "{asked:?}");
    assert_eq!(
        asked.iter().filter(|&&a| a == 16 << 20).count(),
        3,
        "{asked:?}"
    );
}

/// A download too small for pieces, and one from a server that ignores ranges, take one stream;
/// a body torn off there resumes from the `.part` file.
#[test]
fn a_torn_single_stream_resumes_from_its_part() {
    for ranges in [true, false] {
        let dir = Temp::new();
        let dest = dir.0.join("model.gguf");
        let size = if ranges { 4 << 20 } else { 24 << 20 };
        let data = std::sync::Arc::new((0..size).map(|i| (i % 241) as u8).collect::<Vec<u8>>());
        let hash = hex(&Sha256::digest(&*data));
        // Without ranges, the first piece's probe takes the first fault unread: one more tears.
        let torn = vec![Fault::Torn; if ranges { 1 } else { 2 }];
        let (url, asked) = faulty(data.clone(), vec![(0, torn)], ranges);
        download(&url, None, &dest, &hash, data.len() as u64, |_, _| true).unwrap();
        assert!(fs::read(&dest).unwrap() == *data);
        let asked = asked.lock().unwrap();
        // With ranges, the second try asks from where the torn body stopped.
        if ranges {
            assert_eq!(*asked, [0, size / 2], "{asked:?}");
        }
    }
}

/// A download larger than the disk's free space is refused before a byte is fetched. Not on macOS,
/// where the free count leaves out purgeable space and a full disk is caught as it fills.
#[cfg(not(target_os = "macos"))]
#[test]
fn a_download_bigger_than_the_free_space_is_refused_at_once() {
    let dir = Temp::new();
    let dest = dir.0.join("model.gguf");
    let r = download_parallel(
        &dest,
        None,
        u64::MAX / 2,
        |_, _, _| panic!("nothing is requested"),
        |_, _| true,
    );
    assert!(matches!(r, Err(DownloadError::NoSpace { .. })), "{r:?}");
    assert!(!part_path(&dest).exists());
}

/// A request that panics on the first piece ends the download with that panic, not a wait that
/// never ends (its reader thread held no sender to drop).
#[test]
fn a_panicking_first_request_does_not_hang() {
    let dir = Temp::new();
    let dest = dir.0.join("model.gguf");
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let r = std::panic::catch_unwind(|| {
            download_parallel(
                &dest,
                None,
                32 << 20,
                |_, _, _| panic!("the request fails"),
                |_, _| true,
            )
        });
        tx.send(r.is_err()).unwrap();
    });
    let panicked = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("the download never ended");
    assert!(panicked);
}

/// A request that panics on a later piece ends the download with that panic too, while the other
/// pieces come in: the piece its worker took never lands, and the writer waited for it for good.
/// What came down before it stays in the `.part` file.
#[test]
fn a_panicking_later_request_does_not_hang() {
    let dir = Temp::new();
    let dest = dir.0.join("model.gguf");
    let part = part_path(&dest);
    let size: u64 = 32 << 20;
    let (url, _) = faulty(
        std::sync::Arc::new(vec![7; size as usize]),
        Vec::new(),
        true,
    );
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let r = std::panic::catch_unwind(|| {
            download_parallel(
                &dest,
                None,
                size,
                |start, end: Option<u64>, _: Option<&str>| {
                    assert_ne!(start, 8 << 20, "the request fails");
                    let end = end.map_or(String::new(), |e| e.to_string());
                    ureq::get(&url)
                        .set("Range", &format!("bytes={start}-{end}"))
                        .call()
                        .map_err(Box::new)
                },
                |_, _| true,
            )
        });
        tx.send(r.is_err()).unwrap();
    });
    let panicked = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("the download never ended");
    assert!(panicked);
    assert_eq!(fs::metadata(part).unwrap().len(), 8 << 20);
}

/// A progress callback that panics ends the download with that panic: the workers stop instead of
/// waiting on a full read-ahead window for good (160 MiB is more than the window holds). The
/// `.part` file keeps the pieces written before it, with the validator a resume sends.
/// A progress callback that panics while the first piece is still coming (slowly: about 13 s for
/// its 8 MiB) ends the download at once, not when the piece is done.
#[test]
fn a_panicking_progress_during_the_first_piece_ends_at_once() {
    let dir = Temp::new();
    let dest = dir.0.join("model.gguf");
    let data = std::sync::Arc::new(vec![7u8; 16 << 20]);
    let (url, _) = faulty(data, vec![(0, vec![Fault::Slow])], true);
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            download_parallel(
                &dest,
                None,
                16 << 20,
                |start, end: Option<u64>, _: Option<&str>| {
                    let end = end.map_or(String::new(), |e| e.to_string());
                    ureq::get(&url)
                        .set("Range", &format!("bytes={start}-{end}"))
                        .call()
                        .map_err(Box::new)
                },
                |_, _| {
                    // The first call is before any piece; the third comes as the first piece reads.
                    let n = calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    assert!(n < 2, "the callback fails");
                    true
                },
            )
        }));
        tx.send(r.is_err()).unwrap();
    });
    let panicked = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("the download waited for the whole first piece");
    assert!(panicked);
}

#[test]
fn a_panicking_progress_callback_does_not_hang() {
    let dir = Temp::new();
    let dest = dir.0.join("model.gguf");
    let part = part_path(&dest);
    let mut data = vec![0; 160 << 20];
    for (i, mib) in data.chunks_mut(1 << 20).enumerate() {
        mib.fill(i as u8);
    }
    let data = std::sync::Arc::new(data);
    let (url, _) = faulty(data.clone(), Vec::new(), true);
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let r = std::panic::catch_unwind(|| {
            download_parallel(
                &dest,
                None,
                160 << 20,
                |start, end: Option<u64>, _: Option<&str>| {
                    let end = end.map_or(String::new(), |e| e.to_string());
                    ureq::get(&url)
                        .set("Range", &format!("bytes={start}-{end}"))
                        .call()
                        .map_err(Box::new)
                },
                |have, _| {
                    assert!(have < 8 << 20, "the callback fails");
                    true
                },
            )
        });
        tx.send(r.is_err()).unwrap();
    });
    let panicked = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("the download never ended");
    assert!(panicked);
    assert!(fs::read(&part).unwrap() == data[..8 << 20]);
    let mut etag = part.into_os_string();
    etag.push(".etag");
    assert_eq!(fs::read_to_string(etag).unwrap(), "\"v1\"");
}

/// A weak validator never goes in `If-Range`: a server that keeps to RFC 9110 answers it with the
/// whole file, and every piece after the first was then refused.
#[test]
fn a_weak_etag_is_not_sent_as_if_range() {
    let dir = Temp::new();
    let body: Vec<u8> = (0..20u32 << 20).map(|i| (i / 7) as u8).collect();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/m", listener.local_addr().unwrap());
    let served = body.clone();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let (mut stream, body) = (stream.unwrap(), served.clone());
            thread::spawn(move || {
                let head = request(&stream).to_ascii_lowercase();
                let range = (head.split("range: bytes=").nth(1))
                    .and_then(|r| r.split("\r\n").next()?.split_once('-'))
                    .map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>()));
                let (status, part, at) = match range {
                    Some((a, b)) if !head.contains("if-range: w/") => {
                        let end = b.map_or(body.len(), |b| (b + 1).min(body.len()));
                        let at = format!("Content-Range: bytes {a}-{}/{}\r\n", end - 1, body.len());
                        ("206 Partial Content", &body[a..end], at)
                    }
                    _ => ("200 OK", &body[..], String::new()),
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nETag: W/\"v1\"\r\n{at}Content-Length: {}\r\nConnection: close\r\n\r\n",
                    part.len()
                );
                let _ = stream.write_all(part);
            });
        }
    });
    let dest = dir.0.join("m.gguf");
    let hash = hex(&Sha256::digest(&body));
    download(&url, None, &dest, &hash, body.len() as u64, |_, _| true).unwrap();
    assert_eq!(fs::read(&dest).unwrap(), body);
}
