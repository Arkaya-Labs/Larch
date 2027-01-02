//! PaddleOCR-VL, the reader /meta-analysis uses for scanned pages and tables kept as pictures when
//! it is installed in `<data dir>/paddleocr` (larch-agent `folio::paddle`). Apple silicon Macs
//! only. Unlike the table readers, no release packages it: `scans get` runs
//! scripts/install-scan-reader.sh, built into setup, which downloads each file from where its
//! maker publishes it (python-build-standalone, PyPI, Hugging Face, llama.cpp's releases) and
//! refuses any whose SHA-256 differs from its pin. One package the reader needs
//! (opencv-contrib-python) bundles libraries under the GPL, which Larch would otherwise have to
//! redistribute with their source. Revisit when a release packages the reader as it does the
//! table readers.
use super::*;

/// The reader's folder in the data directory, which a purge deletes with the rest of Larch's data.
pub(super) const READER: &str = "paddleocr";
/// Where the script puts the reader together, and where it keeps a reader it did not install.
pub(super) const STAGING: &str = ".paddleocr-staging";
pub(super) const KEPT: &str = "paddleocr.before-setup";
/// Where setup writes the script and its inputs while it runs.
pub(super) const INPUTS: &str = ".paddleocr-inputs";

const SCRIPT: &str = include_str!("../../../../scripts/install-scan-reader.sh");
const LOCK: &str = include_str!("../../release/scans/paddleocr-aarch64-apple-darwin.txt");
const READER_SCRIPT: &str = include_str!("../../../../scripts/paddle-pages.py");

/// What installing the reader downloads and then takes on disk, in bytes, for the plan the
/// installer window shows: measured with the script's Linux copy (2 Jan 2027: 3.6 GB installed;
/// the pinned models are 1.95 GB and the packages' wheels 0.27 GB). Revisit when the pins change.
const DOWNLOAD: u64 = 2_300_000_000;
const UNPACKED: u64 = 3_600_000_000;

/// The reader as the plan offers it, on Apple silicon Macs: its download, what it takes once
/// installed, the free space its install needs at most (it is put together beside the reader
/// there, with its downloads, and a ten percent margin), and whether this lock's reader is there.
pub(super) fn offered(roots: &Roots) -> Option<serde_json::Value> {
    if !(cfg!(target_os = "macos") && cfg!(target_arch = "aarch64")) {
        return None;
    }
    let need = UNPACKED + DOWNLOAD / 10;
    Some(serde_json::json!({
        "download": DOWNLOAD,
        "unpacked": UNPACKED,
        "required": need + need.div_ceil(10),
        "installed": installed(&roots.data_dir()),
    }))
}

/// Whether `data` holds the reader this setup installs: the one its lock put there.
fn installed(data: &Path) -> bool {
    fs::read_to_string(data.join(READER).join("packages.txt")).is_ok_and(|l| l == LOCK)
}

/// `larch-setup scans get`: installs the reader in the data directory, replacing one there.
pub(super) fn command(roots: &Roots, root: &Path, args: &Args) -> Result<()> {
    if !(cfg!(target_os = "macos") && cfg!(target_arch = "aarch64")) {
        return Err(Error::Refused(
            "PaddleOCR-VL is installed on Apple silicon Macs only".into(),
        ));
    }
    // The install lock, so that no other setup run changes the data directory meanwhile.
    let _t = acquire(root, args.txn_child, args.txn_child)?;
    let data = roots.data_dir();
    fs::create_dir_all(&data)?;
    run(&data)
}

/// Writes the script and its inputs to a folder of their own in `data`, runs it, and removes the
/// folder; the script's own failure is the error, with what it printed on the terminal.
fn run(data: &Path) -> Result<()> {
    let inputs = data.join(INPUTS);
    let _ = fs::remove_dir_all(&inputs);
    fs::create_dir_all(&inputs)?;
    let written = (|| -> Result<std::process::ExitStatus> {
        for (name, text) in [
            ("install-scan-reader.sh", SCRIPT),
            ("packages.txt", LOCK),
            ("paddle-pages.py", READER_SCRIPT),
        ] {
            fs::write(inputs.join(name), text)?;
        }
        Ok(std::process::Command::new("/bin/sh")
            .arg(inputs.join("install-scan-reader.sh"))
            .arg("--data-dir")
            .arg(data)
            .arg("--lock")
            .arg(inputs.join("packages.txt"))
            .arg("--script")
            .arg(inputs.join("paddle-pages.py"))
            .status()?)
    })();
    let _ = fs::remove_dir_all(&inputs);
    match written? {
        s if s.success() => Ok(()),
        s => Err(Error::Refused(format!(
            "installing PaddleOCR-VL failed ({s}); the reader that was there, if any, is unchanged"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What setup runs is the repository's own script, lock and reader, and the lock pins every
    /// package by hash, as the script's pip install requires.
    #[test]
    fn only_this_lock_is_installed() {
        let data = std::env::temp_dir().join(format!("larch scans {}", std::process::id()));
        let _ = fs::remove_dir_all(&data);
        assert!(!installed(&data));
        let reader = data.join(READER);
        fs::create_dir_all(&reader).unwrap();
        fs::write(reader.join("packages.txt"), "paddleocr==3.7.0\n").unwrap();
        assert!(!installed(&data), "another lock's reader is offered again");
        fs::write(reader.join("packages.txt"), LOCK).unwrap();
        assert!(installed(&data));
        fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn the_built_in_files_are_the_repositorys() {
        assert!(SCRIPT.starts_with("#!/bin/sh"));
        assert!(READER_SCRIPT.contains("def main()"));
        let packages = LOCK
            .lines()
            .filter(|l| l.contains("==") && !l.starts_with('#'));
        let hashed = LOCK.matches("--hash=sha256:").count();
        let count = packages.count();
        assert!(
            count > 90 && hashed >= count,
            "{count} packages, {hashed} hashes"
        );
        assert!(LOCK.contains("paddleocr==3.8.0") && LOCK.contains("paddlepaddle==3.3.1"));
    }
}
