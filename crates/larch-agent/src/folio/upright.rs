//! Pages whose text runs up or down the page, and the turn that makes it read across.
//!
//! Journals set a wide table across a portrait page with its lines running up the page, often
//! with the page's `/Rotate` left at 0, so a viewer shows it on its side. Docling then reads such
//! a table as columns of loose numbers without its headers, and poppler's text puts its cells out
//! of order; with the page turned by its `/Rotate`, both read it across, captions and headers
//! first (PMC4038602's three tables, 30 Dec 2026). 16 of 256 random open-access papers from 168
//! journals have such a page. `turn` sets `/Rotate` on each, in a copy of the file
//! (`fixed::readable`); the page's drawing and numbers stay as they are.
//!
//! On unless `LARCH_PDF_UPRIGHT=0` (`enabled`).

use std::collections::BTreeMap;

use pdf_extract::{Document, MediaBox, Object, ObjectId, OutputDev, OutputError, Transform};

/// Bumped when which pages turn changes, so text and tables read before are read again.
pub const VERSION: u32 = 1;

/// Fewer characters than this on a page say too little about which way it reads: a page of one
/// sideways figure label is left alone.
const MIN_CHARS: usize = 200;

/// Whether reading a PDF turns its sideways pages first: on unless `LARCH_PDF_UPRIGHT=0`. The meta-analysis checks kept it (every
/// Mac run since 30 Dec read with it), and the app, opened from Finder, gets no environment, so it
/// is on by default. Revisit (drop the switch) once no comparison run needs it off.
pub fn enabled() -> bool {
    std::env::var_os("LARCH_PDF_UPRIGHT").is_none_or(|v| v != "0")
}

/// The characters drawn on each page, by the way their baseline runs on the page before its
/// `/Rotate`: across, up, backwards (upside down) and down.
#[derive(Default)]
struct Directions {
    page: u32,
    counts: BTreeMap<u32, [usize; 4]>,
}

impl OutputDev for Directions {
    fn begin_page(
        &mut self,
        n: u32,
        _: &MediaBox,
        _: Option<(f64, f64, f64, f64)>,
    ) -> Result<(), OutputError> {
        self.page = n;
        Ok(())
    }
    fn end_page(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
    fn output_character(
        &mut self,
        trm: &Transform,
        _: f64,
        _: f64,
        _: f64,
        text: &str,
    ) -> Result<(), OutputError> {
        let n = text.chars().filter(|c| !c.is_whitespace()).count();
        // The baseline's direction in the page's own space, y up: (1, 0) reads across.
        let (x, y) = (trm.m11, trm.m12);
        if n == 0 || (x == 0.0 && y == 0.0) {
            return Ok(());
        }
        let quarter = match x.abs() >= y.abs() {
            true if x > 0.0 => 0,
            true => 2,
            false if y > 0.0 => 1,
            false => 3,
        };
        self.counts.entry(self.page).or_default()[quarter] += n;
        Ok(())
    }
    fn begin_word(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
    fn end_word(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
    fn end_line(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
}

/// The `/Rotate` of page `id`, its own or the nearest parent's, in quarter turns clockwise.
pub(super) fn quarters(doc: &Document, id: ObjectId) -> i64 {
    let mut at = doc.get_dictionary(id).ok();
    for _ in 0..32 {
        let Some(dict) = at else { break };
        if let Ok(r) = dict
            .get(b"Rotate")
            .and_then(|r| doc.dereference(r))
            .and_then(|(_, r)| r.as_i64())
        {
            return (r / 90).rem_euclid(4);
        }
        at = (dict.get(b"Parent").and_then(Object::as_reference))
            .and_then(|p| doc.get_dictionary(p))
            .ok();
    }
    0
}

/// The page whose characters are counted in `counts` turned so that most of them read across:
/// the `/Rotate` in degrees that does it, or None when the page already reads across, has fewer
/// than `MIN_CHARS`, or runs no one way with more than half of them.
fn turned(counts: [usize; 4], rotate: i64) -> Option<i64> {
    let total: usize = counts.iter().sum();
    let (most, &n) = counts
        .iter()
        .enumerate()
        .max_by_key(|&(q, n)| (n, std::cmp::Reverse(q)))?;
    // A page turned a quarter clockwise shows text that runs up the page as running across, so
    // the turn that reads across is the quarter the text runs in.
    let most = most as i64;
    (total >= MIN_CHARS && 2 * n > total && most != rotate).then_some(90 * most)
}

/// Sets `/Rotate` on each page of `doc` whose text mostly runs up, down or upside down as a viewer
/// shows it, so that it reads across. The pages turned, from 1. A page that cannot be read is
/// left as it is.
pub fn turn(doc: &mut Document) -> Vec<u32> {
    let mut turns = Vec::new();
    for (n, id) in doc.get_pages() {
        let mut dirs = Directions::default();
        // The parser panics on some malformed pages, as in `read_papers::pdf_text`.
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pdf_extract::output_doc_page(doc, &mut dirs, n)
        }));
        if !matches!(read, Ok(Ok(()))) {
            continue;
        }
        let counts = dirs.counts.get(&n).copied().unwrap_or_default();
        if let Some(rotate) = turned(counts, quarters(doc, id)) {
            turns.push((n, id, rotate));
        }
    }
    let mut pages = Vec::new();
    for (n, id, rotate) in turns {
        if let Ok(page) = doc.get_dictionary_mut(id) {
            page.set("Rotate", Object::Integer(rotate));
            pages.push(n);
        }
    }
    pages
}

#[cfg(test)]
mod tests {
    use pdf_extract::{Dictionary, Stream, dictionary};

    use super::*;

    #[test]
    fn a_page_turns_the_way_most_of_its_text_runs() {
        // Up the page on an unturned page: a quarter turn clockwise.
        assert_eq!(turned([20, 400, 0, 0], 0), Some(90));
        // Already turned to read across, or reading across: left as it is.
        assert_eq!(turned([20, 400, 0, 0], 1), None);
        assert_eq!(turned([400, 20, 0, 0], 0), None);
        // Down the page, and a page turned the wrong way.
        assert_eq!(turned([0, 0, 0, 300], 0), Some(270));
        assert_eq!(turned([300, 0, 0, 0], 2), Some(0));
        // Too little text, or no way with more than half of it.
        assert_eq!(turned([0, 150, 0, 0], 0), None);
        assert_eq!(turned([200, 200, 0, 0], 0), None);
    }

    /// A one-page PDF that draws `text` with the text matrix `tm`, its page's `/Rotate` set to
    /// `rotate` on the page tree's root when given.
    fn pdf(tm: &str, text: &str, rotate: Option<i64>) -> Document {
        let mut doc = Document::with_version("1.5");
        let font = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
        });
        let content = format!("BT /F1 10 Tf {tm} Tm ({text}) Tj ET");
        let content = doc.add_object(Stream::new(Dictionary::new(), content.into_bytes()));
        let pages_id = doc.new_object_id();
        let page = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Contents" => content,
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } },
        });
        let mut pages = dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page.into()],
            "Count" => 1,
            "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()],
        };
        if let Some(r) = rotate {
            pages.set("Rotate", r);
        }
        doc.objects.insert(pages_id, Object::Dictionary(pages));
        let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog);
        doc
    }

    fn rotate(doc: &Document) -> Option<i64> {
        let (_, id) = doc.get_pages().into_iter().next()?;
        doc.get_dictionary(id)
            .ok()?
            .get(b"Rotate")
            .ok()?
            .as_i64()
            .ok()
    }

    #[test]
    fn a_sideways_page_is_turned_and_an_upright_one_is_not() {
        let line = "1263 195 8.91 32 115 182 50 347 ".repeat(12);
        let mut up = pdf("0 1 -1 0 300 100", &line, None);
        assert_eq!(turn(&mut up), vec![1]);
        assert_eq!(rotate(&up), Some(90));
        // The same page already turned by its parent reads across: left as it is.
        let mut done = pdf("0 1 -1 0 300 100", &line, Some(90));
        assert_eq!(turn(&mut done), Vec::<u32>::new());
        assert_eq!(rotate(&done), None);
        let mut across = pdf("1 0 0 1 72 700", &line, None);
        assert_eq!(turn(&mut across), Vec::<u32>::new());
    }
}
