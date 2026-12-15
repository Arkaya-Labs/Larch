//! What the data folder and the model libraries take on disk (Settings › Advanced › Storage).
//!
//! Sizes are the files' lengths, read without following links, so a library linked into another
//! folder, or a model another app keeps, is not counted twice. A file or folder that cannot be read
//! counts as nothing: the figure is for the person deciding what to clear, never for a decision the
//! app takes.

use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::contract::DiskUse;

/// The folders under the data folder, by kind (`DiskUse`'s fields other than models and other).
const FASTER: &[&str] = &["faster"];
const DOC_CACHE: &[&str] = &["doc-cache"];
const WEB: &[&str] = &["agent/web"];
const LOGS: &[&str] = &["agent/log", "agent/trace", "mcp-logs"];
const CHATS: &[&str] = &["chat", "agent/memory"];

/// The bytes of every file under `path` (or `path` itself, if it is a file); links are not
/// followed, and what cannot be read counts as 0.
pub(crate) fn size(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if !meta.is_dir() {
        return if meta.is_file() { meta.len() } else { 0 };
    }
    // An explicit stack, so a deep tree cannot overflow the thread's stack.
    let mut stack = vec![path.to_path_buf()];
    let mut total = 0u64;
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                stack.push(entry.path());
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn sum(data: &Path, dirs: &[&str]) -> u64 {
    dirs.iter().map(|d| size(&data.join(d))).sum()
}

/// `data`'s use by kind, with the libraries' files as models. A library inside the data folder
/// (`<data>/models`, the first) is counted once, as models.
pub(crate) fn disk_use(data: &Path, libraries: &[PathBuf]) -> DiskUse {
    let models = libraries.iter().map(|l| size(l)).sum();
    let in_data: u64 = (libraries.iter())
        .filter(|l| l.starts_with(data))
        .map(|l| size(l))
        .sum();
    let mut use_ = DiskUse {
        models,
        faster: sum(data, FASTER),
        doc_cache: sum(data, DOC_CACHE),
        web: sum(data, WEB),
        logs: sum(data, LOGS),
        chats: sum(data, CHATS),
        other: 0,
    };
    let named = in_data + use_.faster + use_.doc_cache + use_.web + use_.logs + use_.chats;
    use_.other = size(data).saturating_sub(named);
    use_
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new empty folder of the test's own, as the crate's other tests make one.
    fn scratch(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("larch-disk-{name}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write(path: &Path, bytes: usize) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, vec![0u8; bytes]).unwrap();
    }

    /// Each kind holds its folders' files; the first library counts once, as models; the rest of
    /// the data folder is other; and an outside library adds to models alone.
    #[test]
    fn each_kind_counts_its_folders_once() {
        let dir = scratch("kinds");
        let (data, outside) = (dir.join("data"), dir.join("lib"));
        write(&data.join("models/a.gguf"), 1000);
        write(&outside.join("b/c.gguf"), 500);
        write(&data.join("faster/a.faster.gguf"), 300);
        write(&data.join("doc-cache/k.pin"), 200);
        write(&data.join("agent/web/ab/cd.json"), 40);
        write(&data.join("agent/log/2026-12-15.jsonl"), 30);
        write(&data.join("mcp-logs/s.log"), 20);
        write(&data.join("chat/x.jsonl"), 10);
        write(&data.join("agent/memory/MEMORY.md"), 5);
        write(&data.join("desktop.json"), 7);
        let got = disk_use(&data, &[data.join("models"), outside.clone()]);
        assert_eq!(
            got,
            DiskUse {
                models: 1500,
                faster: 300,
                doc_cache: 200,
                web: 40,
                logs: 50,
                chats: 15,
                other: 7,
            }
        );
        fs::remove_dir_all(dir).unwrap();
    }

    /// A missing folder is nothing, and a link is not followed into what it names.
    #[test]
    fn a_missing_folder_or_a_link_counts_nothing() {
        let dir = scratch("links");
        assert_eq!(size(&dir.join("none")), 0);
        write(&dir.join("real/m.gguf"), 64);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.join("real"), dir.join("link")).unwrap();
            assert_eq!(size(&dir.join("link")), 0);
        }
        assert_eq!(size(&dir), 64);
        fs::remove_dir_all(dir).unwrap();
    }
}
