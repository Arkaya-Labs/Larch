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
