//! A copy of a PDF with the fixes its readers need, which every reader then reads.
//!
//! Each fix has a switch of its own while the meta-analysis checks measure it: symbol fonts that
//! draw "±" at the code of a "6" (`symbols`, `LARCH_PDF_SYMBOLS=1`), and pages whose text runs up
//! the page (`upright`, `LARCH_PDF_UPRIGHT=1`). The copy has the file's pages in the file's order,
//! so a page number read from it is the file's.

use std::{borrow::Cow, collections::BTreeSet, io::Write, path::Path};

use pdf_extract::Document;

use super::{symbols, upright};

/// Which fixes a copy makes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fixes {
    /// Give symbol fonts a Unicode map (`symbols::repair`).
    pub symbols: bool,
    /// Turn pages whose text runs up or down the page (`upright::turn`).
    pub upright: bool,
}

impl Fixes {
    /// The fixes whose switches are on.
    pub fn enabled() -> Self {
        Self {
            symbols: symbols::enabled(),
            upright: upright::enabled(),
        }
    }

    /// What the extract caches add to a key for these fixes, so a text read without them is not
    /// served with them, or the other way round: empty for none.
    pub fn tag(self) -> String {
        let symbols = self.symbols.then(|| format!("symbols{}", symbols::VERSION));
        let upright = self.upright.then(|| format!("upright{}", upright::VERSION));
        (symbols.into_iter().chain(upright))
            .collect::<Vec<_>>()
            .join("+")
    }
}

/// `Fixes::tag` for the fixes whose switches are on.
pub fn tag() -> String {
    Fixes::enabled().tag()
}

/// A PDF with fixes made.
#[derive(Debug)]
pub struct Fixed {
    /// The copy's bytes.
    pub bytes: Vec<u8>,
    /// The fonts given a new Unicode map, by `symbols::base_name`.
    pub fonts: BTreeSet<String>,
    /// The pages turned, from 1.
    pub turned: Vec<u32>,
}

/// `bytes`, a PDF, with `fixes` made: None when none of them changes it. An encrypted file that
/// opens with no password is saved without its encryption.
pub fn fix(bytes: &[u8], fixes: Fixes) -> Result<Option<Fixed>, String> {
    let run = || -> Result<Option<Fixed>, String> {
        let mut doc = Document::load_mem(bytes).map_err(|e| e.to_string())?;
        if doc.is_encrypted() && doc.encryption_state.is_none() {
            doc.decrypt("").map_err(|e| e.to_string())?;
        }
        let fonts = match fixes.symbols {
            true => symbols::repair(&mut doc),
            false => BTreeSet::new(),
        };
        let turned = match fixes.upright {
            true => upright::turn(&mut doc),
            false => Vec::new(),
        };
        if fonts.is_empty() && turned.is_empty() {
            return Ok(None);
        }
        if doc.encryption_state.is_some() {
            doc.trailer.remove(b"Encrypt");
            doc.encryption_state = None;
        }
        let mut out = Vec::with_capacity(bytes.len());
        doc.save_to(&mut out).map_err(|e| e.to_string())?;
        Ok(Some(Fixed {
            bytes: out,
            fonts,
            turned,
        }))
    };
    // The parser panics on some malformed files, as in `read_papers::pdf_text`.
    std::panic::catch_unwind(run).unwrap_or_else(|_| Err("the PDF could not be read".into()))
}

/// A PDF as the readers read it: the file itself, or with a fix's switch on and the fix made, a
/// copy in a temporary file that goes when this does.
pub struct Readable<'a> {
    /// Where the readers find it.
    pub path: Cow<'a, Path>,
    /// Its bytes.
    pub bytes: Cow<'a, [u8]>,
    /// The fonts repaired, by `symbols::base_name`: none for the file itself.
    pub fonts: BTreeSet<String>,
    /// The pages turned, from 1: none for the file itself.
    pub turned: Vec<u32>,
    copy: Option<tempfile::TempPath>,
}

impl Readable<'_> {
    /// Whether the readers read a copy, not the file itself.
    pub fn is_copy(&self) -> bool {
        self.copy.is_some()
    }
}

/// `file`, whose bytes are `bytes`, as the readers read it (`Readable`), with the fixes whose
/// switches are on. A file the fixes cannot read, or a copy that cannot be written, is read as it
/// is: the readers then read what they read without the fixes.
pub fn readable<'a>(file: &'a Path, bytes: &'a [u8]) -> Readable<'a> {
    let original = || Readable {
        path: Cow::Borrowed(file),
        bytes: Cow::Borrowed(bytes),
        fonts: BTreeSet::new(),
        turned: Vec::new(),
        copy: None,
    };
    let fixes = Fixes::enabled();
    if fixes == Fixes::default() {
        return original();
    }
    let Ok(Some(fixed)) = fix(bytes, fixes) else {
        return original();
    };
    let copy = (tempfile::Builder::new()
        .prefix("larch-fixed-")
        .suffix(".pdf")
        .tempfile())
    .and_then(|mut f| f.write_all(&fixed.bytes).and_then(|_| f.flush()).map(|_| f));
    match copy {
        Ok(f) => {
            let path = f.into_temp_path();
            Readable {
                path: Cow::Owned(path.to_path_buf()),
                bytes: Cow::Owned(fixed.bytes),
                fonts: fixed.fonts,
                turned: fixed.turned,
                copy: Some(path),
            }
        }
        Err(_) => original(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tag_names_each_fix() {
        let tag = |symbols, upright| Fixes { symbols, upright }.tag();
        assert_eq!(tag(false, false), "");
        assert_eq!(tag(true, false), format!("symbols{}", symbols::VERSION));
        assert_eq!(
            tag(true, true),
            format!("symbols{}+upright{}", symbols::VERSION, upright::VERSION)
        );
    }

    #[test]
    fn a_file_that_is_not_a_pdf_is_an_error() {
        let all = Fixes {
            symbols: true,
            upright: true,
        };
        assert!(fix(b"%PDF-1.7 not a pdf", all).is_err());
    }
}
