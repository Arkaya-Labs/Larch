//! What the data folder and the model libraries take on disk (Settings › Advanced › Storage).
//!
//! Sizes are the files' lengths. A library counts only the files directly in it, where Larch lists
//! and downloads models, so a library set to a big folder is not read through. A folder counted
//! here (a library, the data folder, one of its kinds) is followed where it is a link, as one moved
//! to a bigger disk often is, and counted once however many of them lead to it. Links found inside
//! those folders are not followed, so a model another app keeps is not counted twice. A file or
//! folder that cannot be read counts as nothing: the figure is for the person deciding what to
//! clear, never for a decision the app takes.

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

/// The bytes of every file under `path` (or `path` itself, if it is a file), or only of the files
/// directly in it unless `deep`. `path` is followed if it is a link; links under it are not. What
/// cannot be read counts as 0.
pub(crate) fn size(path: &Path, deep: bool) -> u64 {
    let Ok(meta) = fs::metadata(path) else {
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
            // The entry's own metadata: a link reads as a link, neither a folder nor a file.
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                if deep {
                    stack.push(entry.path());
                }
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// The folders counted so far: where each really is, what it added, and whether it was counted
/// whole (`deep`) or only by the files directly in it.
struct Count {
    seen: Vec<(PathBuf, u64, bool)>,
}

impl Count {
    /// What `path` adds, counted whole if `deep`, else only by the files directly in it: nothing if
    /// a folder counted whole before holds it, or it was counted before by its own files; else its
    /// size less what the folders counted before inside it added, so overlapping folders count
    /// once in either order.
    fn add(&mut self, path: &Path, deep: bool) -> u64 {
        let Ok(real) = fs::canonicalize(path) else {
            return 0;
        };
        // A folder's own files lie in no folder below it, so only one counted whole holds others.
        let counted = |(s, _, whole): &(PathBuf, u64, bool)| {
            if *whole {
                real.starts_with(s)
            } else {
                !deep && real == *s
            }
        };
        if self.seen.iter().any(counted) {
            return 0;
        }
        let inner: u64 = (self.seen.iter())
            .filter(|(s, ..)| deep && s.starts_with(&real))
            .map(|(_, n, _)| n)
            .sum();
        let n = size(&real, deep).saturating_sub(inner);
        self.seen.push((real, n, deep));
        n
    }

    fn sum(&mut self, data: &Path, dirs: &[&str]) -> u64 {
        dirs.iter().map(|d| self.add(&data.join(d), true)).sum()
    }
}

/// `data`'s use by kind, with the files directly in the libraries as models. A library inside the
/// data folder (`<data>/models`, the first) counts as models and not again in the data folder; a
/// library that holds the data folder does not reach into it.
pub(crate) fn disk_use(data: &Path, libraries: &[PathBuf]) -> DiskUse {
    let mut c = Count { seen: Vec::new() };
    DiskUse {
        models: libraries.iter().map(|l| c.add(l, false)).sum(),
        faster: c.sum(data, FASTER),
        doc_cache: c.sum(data, DOC_CACHE),
        web: c.sum(data, WEB),
        logs: c.sum(data, LOGS),
        chats: c.sum(data, CHATS),
        // The rest of the data folder: what the libraries and kinds above did not count.
        other: c.add(data, true),
    }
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

    /// Each kind holds its folders' files; the first library's own files count once, as models;
    /// the rest of the data folder (a folder inside that library too) is other; and an outside
    /// library adds to models only the files directly in it.
    #[test]
    fn each_kind_counts_its_folders_once() {
        let dir = scratch("kinds");
        let (data, outside) = (dir.join("data"), dir.join("lib"));
        write(&data.join("models/a.gguf"), 1000);
        write(&data.join("models/old/x.gguf"), 3);
        write(&outside.join("c.gguf"), 500);
        write(&outside.join("b/d.gguf"), 9);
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
                other: 10,
            }
        );
        fs::remove_dir_all(dir).unwrap();
    }

    /// A missing folder is nothing, and a link inside a folder is not followed into what it
    /// names.
    #[test]
    fn a_missing_folder_or_a_link_inside_counts_nothing() {
        let dir = scratch("links");
        assert_eq!(size(&dir.join("none"), true), 0);
        write(&dir.join("real/m.gguf"), 64);
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("real"), dir.join("link")).unwrap();
        assert_eq!(size(&dir, true), 64);
        fs::remove_dir_all(dir).unwrap();
    }

    /// A library added inside another is counted once, whichever was added first.
    #[test]
    fn a_library_inside_another_counts_once_in_either_order() {
        let dir = scratch("nested");
        let (outer, inner) = (dir.join("lib"), dir.join("lib/sub"));
        write(&outer.join("a.gguf"), 100);
        write(&inner.join("b.gguf"), 10);
        let data = dir.join("data");
        fs::create_dir_all(&data).unwrap();
        for libs in [
            [outer.clone(), inner.clone()],
            [inner.clone(), outer.clone()],
        ] {
            assert_eq!(disk_use(&data, &libs).models, 110, "{libs:?}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// A library that holds the data folder adds to models only the files directly in it: the
    /// data folder's files count once, by kind.
    #[test]
    fn a_library_holding_the_data_folder_counts_its_files_once() {
        let dir = scratch("holds-data");
        let data = dir.join("data");
        write(&dir.join("a.gguf"), 1000);
        write(&data.join("models/b.gguf"), 100);
        write(&data.join("chat/x.jsonl"), 10);
        write(&data.join("desktop.json"), 7);
        let got = disk_use(&data, &[data.join("models"), dir.clone()]);
        assert_eq!(
            got,
            DiskUse {
                models: 1100,
                chats: 10,
                other: 7,
                ..DiskUse::default()
            }
        );
        fs::remove_dir_all(dir).unwrap();
    }

    /// A library or data folder that is itself a link (moved to a bigger disk) is counted where it
    /// leads, and a library two paths lead to is counted once.
    #[cfg(unix)]
    #[test]
    fn a_linked_folder_is_counted_where_it_leads_once() {
        use std::os::unix::fs::symlink;
        let dir = scratch("linked");
        let (big, real_data, data) = (dir.join("big"), dir.join("real-data"), dir.join("data"));
        write(&big.join("a.gguf"), 1000);
        write(&real_data.join("chat/x.jsonl"), 10);
        write(&real_data.join("desktop.json"), 7);
        symlink(&real_data, &data).unwrap();
        symlink(&big, data.join("models")).unwrap();
        assert_eq!(size(&data.join("models"), true), 1000);
        let got = disk_use(&data, &[data.join("models"), big.clone()]);
        assert_eq!(
            got,
            DiskUse {
                models: 1000,
                chats: 10,
                other: 7,
                ..DiskUse::default()
            }
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
