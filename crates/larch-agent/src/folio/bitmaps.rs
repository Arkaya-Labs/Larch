//! Where a PDF page draws pictures, and which lines OCR reads there that the page's own text
//! lacks: Docling's rule for the parts of a page to OCR (docling 2.30, `models/base_ocr_model.py`,
//! `BaseOcrModel.get_ocr_rects` and `post_process_cells`, MIT), so a table kept only as a picture
//! on a page of text is read too. The thin-page rule (`ocr::needs_ocr`) misses such a page: a 1985
//! paper's Table 7 was a picture on a page with 1,771 characters of text (Mac, 31 Dec).
//!
//! Docling draws each picture's box into a mask of the page, one pixel a point, and grows the mask
//! by 10 points so near pictures join. The mask's share of the page decides: over 75% the whole
//! page is read, over 5% (`bitmap_area_threshold`) each joined part's bounds are, else none of it.
//! An OCR line is then kept only where it touches none of the page's own characters.
//!
//! Docling's layout model then tells a table from a chart, and its text export leaves a chart's
//! OCR out. Larch has no such model, so a part is read only when its caption names a table, by
//! PDFFigures 2.0's caption start (allenai/pdffigures2, `CaptionDetector.scala`, Apache-2.0; Clark
//! and Divvala 2016): a line whose first word is Table or TABLE (Figure, Fig. and FIG name a
//! figure) and whose next is a number such as 3, 3. or IV. The caption nearest the part, above or
//! below it and across from it, or else the first caption OCR reads inside it, is the part's. On
//! 14 practice crop papers (cloud, 1 Jan 2027) 8 drew charts large enough to read, whose OCR was
//! axis numbers and broken legends, and it pushed pages of the paper's text out of the prompt.
//!
//! A part's text then goes under its caption (`table_caption`), as Docling's export keeps a table
//! with its caption and PDFFigures 2.0 returns a figure with its caption's paragraph. On a practice
//! rice paper the OCR came last on its page, far from its caption, and the model put one site's
//! table on the other site's rows.
//!
//! Limits, as in Docling: a table picture under 5% of its page (with the 10 points around it) is
//! not read, as two small tables of a practice paper were not; nor is a picture with no caption
//! across from it that OCR does not find one in. Revisit the share if such tables prove common.

use std::{collections::VecDeque, sync::LazyLock};

use pdf_extract::{
    Dictionary, Document, MediaBox, Object, ObjectId, OutputDev, OutputError, Transform,
    content::Content,
};

use regex::Regex;

use super::{table::Word, upright};

/// Bumped when which lines are kept, or how they reach the prompt, changes, so a paper read
/// before is read again.
pub const VERSION: u32 = 5;

/// Over this share of the page, pictures make it a scan, read whole (`BITMAP_COVERAGE_TRESHOLD`).
const WHOLE: f64 = 0.75;

/// Under this share of the page, its pictures are left unread (`bitmap_area_threshold`).
const SOME: f64 = 0.05;

/// How far the mask grows to join near pictures, in points (Docling's 20 by 20 dilation).
const GROW: usize = 10;

/// The largest mask, in pixels: a bigger page is measured at a coarser scale.
const MOST_PIXELS: f64 = 4_000_000.0;

/// How deep form XObjects may nest before their pictures are not looked for.
const DEPTH: usize = 8;

/// A taller line is not a caption, in points (`MaxHeightForCaptionLines`).
const CAPTION_HEIGHT: f64 = 60.0;

/// The first word of a caption (`captionStartRegex`, whose `.` is any character).
static CAPTION_START: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(Figure.|Figure|FIGURE|Table|TABLE||Fig.|Fig|FIG.|FIG)$").unwrap()
});

/// The caption's number, the word after its first (`captionNumberRegex`).
static CAPTION_NUMBER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^([1-9][0-9]*.[1-9][0-9]*|[1-9][0-9]*|[IVX]+|[1-9I][0-9I]*|[A-D].[1-9][0-9]*)($|:|.)?",
    )
    .unwrap()
});

/// A box in points from the top-left corner of the page as it is shown (turned by its `/Rotate`),
/// as OCR places its lines (`ocr::Ocr`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    /// The left edge.
    pub x0: f64,
    /// The top edge.
    pub y0: f64,
    /// The right edge.
    pub x1: f64,
    /// The bottom edge.
    pub y1: f64,
}

impl Rect {
    fn touches(&self, o: &Rect) -> bool {
        self.x0 <= o.x1 && o.x0 <= self.x1 && self.y0 <= o.y1 && o.y0 <= self.y1
    }
}

/// One page as shown: its size, its pictures' boxes and its characters' boxes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Page {
    /// Its width in points.
    pub width: f64,
    /// Its height in points.
    pub height: f64,
    /// Where it draws pictures (image XObjects and inline images).
    pub pictures: Vec<Rect>,
    /// Where it draws characters other than spaces, visible or not.
    pub chars: Vec<Rect>,
    /// Its lines of text, each with the box of its characters, broken as `pdf_extract`'s plain
    /// text breaks them.
    pub lines: Vec<(String, Rect)>,
}

/// What of a page OCR should read.
#[derive(Clone, Debug, PartialEq)]
pub enum Read {
    /// Nothing: its pictures cover too little of it.
    Nothing,
    /// All of it: pictures cover most of it.
    Whole,
    /// These parts: its pictures, near ones joined.
    Parts(Vec<Rect>),
}

/// What of `page` OCR should read, by Docling's rule (the module's comment).
pub fn to_read(page: &Page) -> Read {
    if page.pictures.is_empty() || page.width < 1.0 || page.height < 1.0 {
        return Read::Nothing;
    }
    let k = (page.width * page.height / MOST_PIXELS).sqrt().max(1.0);
    let (w, h) = (
        (page.width / k).round() as usize,
        (page.height / k).round() as usize,
    );
    let grow = (GROW as f64 / k).round() as usize;
    let mut mask = vec![false; w * h];
    for r in &page.pictures {
        let at = |v: f64, n: usize| ((v / k).round().max(0.0) as usize).min(n.saturating_sub(1));
        let (x0, x1) = (
            at(r.x0, w).saturating_sub(grow),
            (at(r.x1, w) + grow).min(w - 1),
        );
        let (y0, y1) = (
            at(r.y0, h).saturating_sub(grow),
            (at(r.y1, h) + grow).min(h - 1),
        );
        for y in y0..=y1 {
            mask[y * w + x0..=y * w + x1].fill(true);
        }
    }
    let share = mask.iter().filter(|&&m| m).count() as f64 / (w * h) as f64;
    if share > WHOLE {
        return Read::Whole;
    }
    if share <= SOME {
        return Read::Nothing;
    }
    // Each part's bounds: the mask's pieces that touch side by side (scipy's `label`).
    let mut seen = vec![false; w * h];
    let mut parts = Vec::new();
    for start in 0..w * h {
        if !mask[start] || seen[start] {
            continue;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        let mut queue = VecDeque::from([start]);
        seen[start] = true;
        while let Some(i) = queue.pop_front() {
            let (x, y) = (i % w, i / w);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            let next = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            for j in next.into_iter().flatten() {
                if mask[j] && !seen[j] {
                    seen[j] = true;
                    queue.push_back(j);
                }
            }
        }
        let p = |v: usize| v as f64 * k;
        parts.push(Rect {
            x0: p(x0),
            y0: p(y0),
            x1: p(x1),
            y1: p(y1),
        });
    }
    Read::Parts(parts)
}

/// The lines of `lines`, OCR's of `page`, that `read` takes: those whose middle is in a part read
/// (any, when the whole page is), and that touch none of the page's own characters, whose text the
/// page already has (Docling's `_filter_ocr_cells`).
pub fn kept(lines: &[Word], page: &Page, read: &Read) -> Vec<Word> {
    let box_of = |l: &Word| Rect {
        x0: l.x0,
        y0: l.y0,
        x1: l.x1,
        y1: l.y1,
    };
    (lines.iter())
        .filter(|l| match read {
            Read::Nothing => false,
            Read::Whole => true,
            Read::Parts(parts) => {
                let (x, y) = ((l.x0 + l.x1) / 2.0, (l.y0 + l.y1) / 2.0);
                (parts.iter()).any(|p| p.x0 <= x && x <= p.x1 && p.y0 <= y && y <= p.y1)
            }
        })
        .filter(|l| !page.chars.iter().any(|c| c.touches(&box_of(l))))
        .cloned()
        .collect()
}

/// Whether `line` starts a caption, by PDFFigures 2.0's `findCaptionCandidates`: `Some(true)` for a
/// table's, `Some(false)` for a figure's.
fn caption(line: &str) -> Option<bool> {
    let words: Vec<&str> = line.split_whitespace().collect();
    // The number follows a "." split from the first word ("Fig . 2"), as PDFBox may space it.
    let (first, number) = match &words[..] {
        [first, ".", number, ..] => (*first, *number),
        [first, number, ..] => (*first, *number),
        _ => return None,
    };
    let start = CAPTION_START.captures(first)?;
    CAPTION_NUMBER.is_match(number).then_some(())?;
    Some(!start[1].starts_with('F'))
}

/// Whether the caption of `part`, a part of `page` to read, names a table (`Some(true)`) or a
/// figure, by the nearest of the page's captions above or below it and across from it; `None`
/// when no caption is across from it.
pub fn captioned(part: &Rect, page: &Page) -> Option<bool> {
    nearest_caption(part, page).map(|(table, _)| table)
}

/// `captioned`'s caption: whether it names a table, and its line in `page.lines`.
fn nearest_caption(part: &Rect, page: &Page) -> Option<(bool, usize)> {
    let across = |r: &Rect| r.x0 < part.x1 && part.x0 < r.x1;
    let gap = |r: &Rect| (r.y0 - part.y1).max(part.y0 - r.y1).max(0.0);
    (page.lines.iter().enumerate())
        .filter(|(_, (_, r))| r.y1 - r.y0 < CAPTION_HEIGHT && across(r))
        .filter_map(|(i, (text, r))| Some((caption(text)?, gap(r), i)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(table, _, i)| (table, i))
}

/// The most lines a caption runs to, its first included.
const CAPTION_LINES: usize = 8;

/// The caption of `part` when it names a table (`captioned`), as the page prints it: its first
/// line and each line just under the one before, across from it, as PDFFigures 2.0 takes a
/// caption's paragraph, so the table's site or year in its caption goes with its numbers. On a
/// practice rice paper, OCR's Table 3 at the end of its page went to the other site's rows.
pub fn table_caption(part: &Rect, page: &Page) -> Option<String> {
    let (true, first) = nearest_caption(part, page)? else {
        return None;
    };
    let (mut text, column) = page.lines[first].clone();
    let mut last = column;
    for _ in 1..CAPTION_LINES {
        let height = last.y1 - last.y0;
        let next = (page.lines.iter())
            .filter(|(_, r)| {
                r.x0 < column.x1
                    && column.x0 < r.x1
                    && r.y0 >= last.y1 - 0.5 * height
                    && r.y0 <= last.y1 + 0.5 * height
            })
            .min_by(|a, b| a.1.y0.total_cmp(&b.1.y0));
        let Some((line, r)) = next else { break };
        text.push(' ');
        text.push_str(line);
        last = *r;
    }
    Some(text)
}

/// The parts of `read` whose caption names a table (the module's comment): by `captioned`, or else
/// by the first caption in `ocr`, OCR's lines of the page, inside the part. A whole page is read
/// whole.
pub fn tables(read: Read, page: &Page, ocr: &[Word]) -> Read {
    let Read::Parts(parts) = read else {
        return read;
    };
    let table = |p: &Rect| {
        captioned(p, page).unwrap_or_else(|| {
            let inside = |l: &&Word| {
                let (x, y) = ((l.x0 + l.x1) / 2.0, (l.y0 + l.y1) / 2.0);
                p.x0 <= x && x <= p.x1 && p.y0 <= y && y <= p.y1
            };
            (ocr.iter().filter(inside)).find_map(|l| caption(&l.text)) == Some(true)
        })
    };
    Read::Parts(parts.into_iter().filter(table).collect())
}

/// Each page of the PDF in `bytes`, from the first; a page that cannot be read has no pictures.
pub fn pages(bytes: &[u8]) -> Result<Vec<Page>, String> {
    let read = || -> Result<Vec<Page>, String> {
        let mut doc = Document::load_mem(bytes).map_err(|e| e.to_string())?;
        if doc.is_encrypted() && doc.encryption_state.is_none() {
            doc.decrypt("").map_err(|e| e.to_string())?;
        }
        Ok((doc.get_pages().into_iter())
            .map(|(n, id)| page(&doc, n, id).unwrap_or_default())
            .collect())
    };
    // The parser panics on some malformed files, as in `read_papers::pdf_text`.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(read))
        .unwrap_or_else(|_| Err("the PDF could not be read".into()))
}

/// Page `n` (from 1), object `id`, of `doc`: None when its content cannot be read.
fn page(doc: &Document, n: u32, id: ObjectId) -> Option<Page> {
    let media = inherited(doc, id, b"MediaBox")?;
    let b: Vec<f64> = (media.as_array().ok()?.iter()).filter_map(number).collect();
    let &[llx, lly, urx, ury] = &b[..] else {
        return None;
    };
    let shown = Shown {
        llx,
        ury,
        width: urx - llx,
        height: ury - lly,
        quarters: upright::quarters(doc, id),
    };
    let mut boxes = Vec::new();
    let (own, inherited) = doc.get_page_resources(id).ok()?;
    let mut resources: Vec<&Dictionary> = own.into_iter().collect();
    resources.extend(inherited.iter().filter_map(|r| doc.get_dictionary(*r).ok()));
    let content = doc.get_page_content(id).ok()?;
    pictures(doc, &content, &resources, IDENTITY, 0, &mut boxes);
    let mut chars = Chars::default();
    // The parser panics on some malformed pages, as in `upright::turn`.
    let drawn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pdf_extract::output_doc_page(doc, &mut chars, n)
    }));
    if !matches!(drawn, Ok(Ok(()))) {
        return None;
    }
    let (width, height) = match shown.quarters % 2 {
        0 => (shown.width, shown.height),
        _ => (shown.height, shown.width),
    };
    Some(Page {
        width,
        height,
        pictures: boxes.iter().map(|b| shown.rect(b)).collect(),
        chars: chars.boxes.iter().map(|b| shown.rect(b)).collect(),
        lines: (chars.lines.into_iter())
            .filter_map(|(text, b)| Some((text.trim().to_owned(), shown.rect(&b?))))
            .collect(),
    })
}

/// The entry `key` of page `id` or of the nearest page-tree node above it that has one.
fn inherited<'a>(doc: &'a Document, id: ObjectId, key: &[u8]) -> Option<&'a Object> {
    let mut at = doc.get_dictionary(id).ok();
    for _ in 0..32 {
        let dict = at?;
        if let Ok(v) = dict.get(key) {
            return doc.dereference(v).ok().map(|(_, v)| v);
        }
        at = (dict.get(b"Parent").and_then(Object::as_reference))
            .and_then(|p| doc.get_dictionary(p))
            .ok();
    }
    None
}

fn number(o: &Object) -> Option<f64> {
    match o {
        Object::Integer(i) => Some(*i as f64),
        Object::Real(r) => Some(f64::from(*r)),
        _ => None,
    }
}

/// A PDF matrix [a b c d e f]: a point (x, y) goes to (a x + c y + e, b x + d y + f).
type Matrix = [f64; 6];

const IDENTITY: Matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// `m` then `n`: the matrix `cm` makes of the current one (`m` the operand, `n` the CTM).
fn then(m: Matrix, n: Matrix) -> Matrix {
    [
        m[0] * n[0] + m[1] * n[2],
        m[0] * n[1] + m[1] * n[3],
        m[2] * n[0] + m[3] * n[2],
        m[2] * n[1] + m[3] * n[3],
        m[4] * n[0] + m[5] * n[2] + n[4],
        m[4] * n[1] + m[5] * n[3] + n[5],
    ]
}

/// The bounds, in user space (x0, y0, x1, y1), of the unit square through `m`: where an image is.
fn unit_square(m: Matrix) -> [f64; 4] {
    let at = |x: f64, y: f64| (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]);
    let corners = [at(0.0, 0.0), at(1.0, 0.0), at(0.0, 1.0), at(1.0, 1.0)];
    let xs = corners.map(|c| c.0);
    let ys = corners.map(|c| c.1);
    let lo = |v: [f64; 4]| v.iter().copied().fold(f64::MAX, f64::min);
    let hi = |v: [f64; 4]| v.iter().copied().fold(f64::MIN, f64::max);
    [lo(xs), lo(ys), hi(xs), hi(ys)]
}

/// Adds to `out` the user-space box of each picture `content` draws with `resources` (the
/// nearest first) under the matrix `ctm`, looking into form XObjects to `DEPTH`.
fn pictures(
    doc: &Document,
    content: &[u8],
    resources: &[&Dictionary],
    ctm: Matrix,
    depth: usize,
    out: &mut Vec<[f64; 4]>,
) {
    let Ok(content) = Content::decode(content) else {
        return;
    };
    let (mut ctm, mut saved) = (ctm, Vec::new());
    for op in &content.operations {
        match op.operator.as_str() {
            "q" => saved.push(ctm),
            "Q" => ctm = saved.pop().unwrap_or(ctm),
            "cm" => {
                let m: Vec<f64> = op.operands.iter().filter_map(number).collect();
                if let &[a, b, c, d, e, f] = &m[..] {
                    ctm = then([a, b, c, d, e, f], ctm);
                }
            }
            "BI" => out.push(unit_square(ctm)),
            "Do" => {
                let Some(name) = op.operands.first().and_then(|o| o.as_name().ok()) else {
                    continue;
                };
                let Some(stream) = (resources.iter())
                    .find_map(|r| xobject(doc, r, name))
                    .and_then(|o| o.as_stream().ok())
                else {
                    continue;
                };
                match stream.dict.get(b"Subtype").and_then(Object::as_name) {
                    Ok(b"Image") => out.push(unit_square(ctm)),
                    Ok(b"Form") if depth < DEPTH => {
                        let m: Vec<f64> = (stream.dict.get(b"Matrix"))
                            .and_then(Object::as_array)
                            .map(|a| a.iter().filter_map(number).collect())
                            .unwrap_or_default();
                        let matrix = match &m[..] {
                            &[a, b, c, d, e, f] => [a, b, c, d, e, f],
                            _ => IDENTITY,
                        };
                        let own = (stream.dict.get(b"Resources").ok())
                            .and_then(|r| doc.dereference(r).ok())
                            .and_then(|(_, r)| r.as_dict().ok());
                        let mut inner: Vec<&Dictionary> = own.into_iter().collect();
                        inner.extend_from_slice(resources);
                        let body = stream
                            .decompressed_content()
                            .unwrap_or_else(|_| stream.content.clone());
                        pictures(doc, &body, &inner, then(matrix, ctm), depth + 1, out);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

/// The XObject `name` of `resources`, dereferenced.
fn xobject<'a>(doc: &'a Document, resources: &'a Dictionary, name: &[u8]) -> Option<&'a Object> {
    let (_, all) = doc.dereference(resources.get(b"XObject").ok()?).ok()?;
    let (_, x) = doc.dereference(all.as_dict().ok()?.get(name).ok()?).ok()?;
    Some(x)
}

/// How a page's user space is shown: its media box's top-left corner and size, and its turn.
struct Shown {
    llx: f64,
    ury: f64,
    width: f64,
    height: f64,
    quarters: i64,
}

impl Shown {
    /// The user-space box `b` (x0, y0, x1, y1) in points from the shown page's top-left corner.
    fn rect(&self, b: &[f64; 4]) -> Rect {
        let at = |x: f64, y: f64| {
            let (u, v) = (x - self.llx, self.ury - y);
            match self.quarters {
                1 => (self.height - v, u),
                2 => (self.width - u, self.height - v),
                3 => (v, self.width - u),
                _ => (u, v),
            }
        };
        let (a, c) = (at(b[0], b[1]), at(b[2], b[3]));
        Rect {
            x0: a.0.min(c.0),
            y0: a.1.min(c.1),
            x1: a.0.max(c.0),
            y1: a.1.max(c.1),
        }
    }
}

/// The user-space box of each character but a space that `pdf_extract` draws on a page.
#[derive(Default)]
struct Chars {
    boxes: Vec<[f64; 4]>,
    /// Each line's text and the box of its characters other than spaces.
    lines: Vec<(String, Option<[f64; 4]>)>,
    /// Whether the next character starts a text-showing operator, where lines break.
    first: bool,
    last_y: f64,
    last_end: f64,
}

impl OutputDev for Chars {
    fn begin_page(
        &mut self,
        _: u32,
        _: &MediaBox,
        _: Option<(f64, f64, f64, f64)>,
    ) -> Result<(), OutputError> {
        Ok(())
    }
    fn end_page(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
    fn output_character(
        &mut self,
        trm: &Transform,
        width: f64,
        _: f64,
        size: f64,
        text: &str,
    ) -> Result<(), OutputError> {
        // Where lines and words break, as `pdf_extract::PlainTextOutput` decides it (with the font
        // size's square kept positive, so a sideways line is not one with the whole page).
        let (x, y) = (trm.m31, trm.m32);
        let (vx, vy) = (size * (trm.m11 + trm.m21), size * (trm.m12 + trm.m22));
        let shown_size = (vx * vy).abs().sqrt();
        if self.lines.is_empty() {
            self.lines.push((String::new(), None));
        }
        if self.first {
            let moved = (y - self.last_y).abs();
            if moved > shown_size * 1.5 || (x < self.last_end && moved > shown_size * 0.5) {
                self.lines.push((String::new(), None));
            } else if x > self.last_end + shown_size * 0.1 {
                self.lines.last_mut().expect("a line").0.push(' ');
            }
        }
        self.first = false;
        self.last_y = y;
        self.last_end = x + width * shown_size;
        let line = self.lines.last_mut().expect("a line");
        line.0.push_str(text);
        if text.trim().is_empty() {
            return Ok(());
        }
        // The glyph's box in text space, the font's size a unit: its advance, and from below
        // the baseline to about the capitals' top.
        let (w, lo, hi) = ((width * size).max(0.0), -0.2 * size, 0.8 * size);
        let m = [trm.m11, trm.m12, trm.m21, trm.m22, trm.m31, trm.m32];
        let at = |x: f64, y: f64| (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]);
        let corners = [at(0.0, lo), at(w, lo), at(0.0, hi), at(w, hi)];
        let xs = corners.map(|c| c.0);
        let ys = corners.map(|c| c.1);
        let lo = |v: [f64; 4]| v.iter().copied().fold(f64::MAX, f64::min);
        let hi = |v: [f64; 4]| v.iter().copied().fold(f64::MIN, f64::max);
        let glyph = [lo(xs), lo(ys), hi(xs), hi(ys)];
        self.boxes.push(glyph);
        line.1 = Some(match line.1 {
            None => glyph,
            Some(b) => [
                b[0].min(glyph[0]),
                b[1].min(glyph[1]),
                b[2].max(glyph[2]),
                b[3].max(glyph[3]),
            ],
        });
        Ok(())
    }
    fn begin_word(&mut self) -> Result<(), OutputError> {
        self.first = true;
        Ok(())
    }
    fn end_word(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
    fn end_line(&mut self) -> Result<(), OutputError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use pdf_extract::{Stream, dictionary};

    use super::*;

    /// A one-page 612 by 792 PDF that draws `content` with a 1 by 1 image `Im0`, a form `Fm0` that
    /// draws `Im0` at 10 by 10 from (5, 5) under the matrix [2 0 0 2 0 0], and Helvetica as `F1`;
    /// its page turned by `rotate` when given.
    fn pdf(content: &str, rotate: Option<i64>) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let font = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
        });
        let image = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Image", "Width" => 1, "Height" => 1,
                "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
            },
            vec![0],
        ));
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 50.into(), 50.into()],
                "Matrix" => vec![2.into(), 0.into(), 0.into(), 2.into(), 0.into(), 0.into()],
                "Resources" => dictionary! { "XObject" => dictionary! { "Im0" => image } },
            },
            b"q 10 0 0 10 5 5 cm /Im0 Do Q".to_vec(),
        ));
        let content = doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));
        let pages_id = doc.new_object_id();
        let mut page = dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Contents" => content,
            "Resources" => dictionary! {
                "Font" => dictionary! { "F1" => font },
                "XObject" => dictionary! { "Im0" => image, "Fm0" => form },
            },
        };
        if let Some(r) = rotate {
            page.set("Rotate", r);
        }
        let page = doc.add_object(page);
        let pages = dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page.into()],
            "Count" => 1,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        };
        doc.objects.insert(pages_id, Object::Dictionary(pages));
        let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog);
        let mut out = Vec::new();
        doc.save_to(&mut out).unwrap();
        out
    }

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Rect {
        Rect { x0, y0, x1, y1 }
    }

    fn near(a: &Rect, b: &Rect) -> bool {
        [(a.x0, b.x0), (a.y0, b.y0), (a.x1, b.x1), (a.y1, b.y1)]
            .iter()
            .all(|(p, q)| (p - q).abs() < 0.01)
    }

    #[test]
    fn a_page_s_pictures_and_characters_are_placed_as_shown() {
        let text = "BT /F1 10 Tf 1 0 0 1 72 720 Tm (Hello) Tj 0 -14 Td (Table) Tj 30 0 Td (3. Yield) Tj ET";
        let drawn = format!(
            "q 200 0 0 100 50 600 cm /Im0 Do Q q 1 0 0 1 100 100 cm /Fm0 Do Q \
             q 20 0 0 20 300 300 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \u{0} EI Q {text}"
        );
        let read = pages(&pdf(&drawn, None)).unwrap();
        let [page] = &read[..] else {
            panic!("{read:?}")
        };
        assert_eq!((page.width, page.height), (612.0, 792.0));
        let want = [
            rect(50.0, 92.0, 250.0, 192.0),
            // The form's image: (5, 5) to (15, 15), doubled, moved by (100, 100).
            rect(110.0, 662.0, 130.0, 682.0),
            // The inline image.
            rect(300.0, 472.0, 320.0, 492.0),
        ];
        assert_eq!(page.pictures.len(), 3, "{:?}", page.pictures);
        for (got, want) in page.pictures.iter().zip(&want) {
            assert!(near(got, want), "{got:?} is not {want:?}");
        }
        // "Hello": five characters on the baseline 72 points from the top; then a line under it.
        assert_eq!(page.chars.len(), 5 + 12);
        let lines: Vec<&str> = page.lines.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(lines, ["Hello", "Table 3. Yield"]);
        let (_, under) = &page.lines[1];
        // Its baseline is 86 points from the top; a glyph runs from 0.2 of its size under it. The
        // gap after "Table" (25 points wide) to the "3" 30 points on is a space.
        assert!(near(under, &rect(72.0, 78.0, 135.35, 88.0)), "{under:?}");
        assert!(
            page.chars[..5]
                .iter()
                .all(|c| c.y0 < 72.0 && c.y1 > 70.0 && c.x0 >= 72.0)
        );
        // Turned a quarter clockwise, the page is 792 wide and the picture moves with it.
        let turned = pages(&pdf("q 200 0 0 100 50 600 cm /Im0 Do Q", Some(90))).unwrap();
        assert_eq!((turned[0].width, turned[0].height), (792.0, 612.0));
        assert!(near(
            &turned[0].pictures[0],
            &rect(600.0, 50.0, 700.0, 250.0)
        ));
    }

    #[test]
    fn pictures_are_read_by_the_share_of_the_page_they_cover() {
        let page = |pictures: Vec<Rect>| Page {
            width: 612.0,
            height: 792.0,
            pictures,
            chars: vec![],
            lines: vec![],
        };
        // 200 by 100, grown by 10 on each side: 221 by 121 of 612 by 792 is 5.5%.
        assert_eq!(
            to_read(&page(vec![rect(50.0, 92.0, 250.0, 192.0)])),
            Read::Parts(vec![rect(40.0, 82.0, 260.0, 202.0)])
        );
        // 100 by 100 is 3%.
        assert_eq!(
            to_read(&page(vec![rect(50.0, 92.0, 150.0, 192.0)])),
            Read::Nothing
        );
        assert_eq!(
            to_read(&page(vec![rect(0.0, 0.0, 612.0, 700.0)])),
            Read::Whole
        );
        assert_eq!(to_read(&page(vec![])), Read::Nothing);
        // Pictures 15 points apart join; 40 apart do not.
        let joined = to_read(&page(vec![
            rect(50.0, 92.0, 250.0, 192.0),
            rect(50.0, 207.0, 250.0, 307.0),
        ]));
        assert_eq!(joined, Read::Parts(vec![rect(40.0, 82.0, 260.0, 317.0)]));
        let apart = to_read(&page(vec![
            rect(50.0, 92.0, 250.0, 192.0),
            rect(50.0, 232.0, 250.0, 332.0),
        ]));
        let Read::Parts(parts) = apart else {
            panic!("{apart:?}")
        };
        assert_eq!(parts.len(), 2);
    }

    #[test]
    fn a_caption_starts_with_table_or_figure_and_a_number() {
        for (line, table) in [
            ("Table 3. Mean number of weevils", Some(true)),
            ("TABLE IV", Some(true)),
            ("Table 2: Yield", Some(true)),
            ("Figure 1. Densities", Some(false)),
            ("Fig. 2", Some(false)),
            ("Fig . 2 Yield", Some(false)),
            ("FIG. 5", Some(false)),
            ("Table shows the yield", None),
            ("Tables 2 and 3", None),
            ("(Table 3)", None),
            ("Table", None),
        ] {
            assert_eq!(caption(line), table, "{line}");
        }
    }

    #[test]
    fn a_picture_is_read_when_its_caption_names_a_table() {
        let part = rect(50.0, 100.0, 250.0, 200.0);
        let page = |lines: Vec<(&str, Rect)>| Page {
            width: 612.0,
            height: 792.0,
            pictures: vec![],
            chars: vec![],
            lines: lines.into_iter().map(|(t, r)| (t.into(), r)).collect(),
        };
        let above = ("Table 3. Yield", rect(50.0, 85.0, 200.0, 95.0));
        // A figure's caption in the other column is not across from the part.
        let beside = ("Figure 1. Weevils", rect(300.0, 205.0, 500.0, 215.0));
        assert_eq!(captioned(&part, &page(vec![above, beside])), Some(true));
        let under = ("Figure 2. Weevils", rect(50.0, 203.0, 200.0, 213.0));
        assert_eq!(captioned(&part, &page(vec![above, under])), Some(false));
        assert_eq!(captioned(&part, &page(vec![beside])), None);
        // With no caption across, one that OCR reads inside the picture names it.
        let ocr = |text: &str, y0: f64| Word {
            text: text.into(),
            x0: 60.0,
            y0,
            x1: 200.0,
            y1: y0 + 10.0,
        };
        let other = rect(50.0, 400.0, 250.0, 500.0);
        let read = Read::Parts(vec![part, other]);
        let lines = [ocr("TABLE 7 Yield", 105.0), ocr("Control 4.87", 120.0)];
        assert_eq!(
            tables(read.clone(), &page(vec![beside]), &lines),
            Read::Parts(vec![part])
        );
        assert_eq!(
            tables(read, &page(vec![above, under]), &lines),
            Read::Parts(vec![])
        );
        assert_eq!(tables(Read::Whole, &page(vec![]), &[]), Read::Whole);
    }

    #[test]
    fn a_table_s_caption_is_its_first_line_and_the_lines_just_under_it() {
        let part = rect(50.0, 130.0, 250.0, 230.0);
        let page = |lines: Vec<(&str, Rect)>| Page {
            width: 612.0,
            height: 792.0,
            pictures: vec![],
            chars: vec![],
            lines: lines.into_iter().map(|(t, r)| (t.into(), r)).collect(),
        };
        let first = ("Table 3. Weevils per core", rect(50.0, 85.0, 250.0, 95.0));
        let second = (
            "and yield, in Stuttgart, 2008.",
            rect(50.0, 97.0, 230.0, 107.0),
        );
        // Beside the caption, in the other column, and under a gap: not the caption.
        let beside = ("rice was flooded at", rect(300.0, 97.0, 500.0, 107.0));
        let body = ("Seeds were drilled", rect(50.0, 116.0, 250.0, 126.0));
        let lines = vec![body, beside, second, first];
        assert_eq!(
            table_caption(&part, &page(lines.clone())).as_deref(),
            Some("Table 3. Weevils per core and yield, in Stuttgart, 2008.")
        );
        let figure = ("Figure 3. Weevils per core", first.1);
        assert_eq!(table_caption(&part, &page(vec![figure, second])), None);
        assert_eq!(table_caption(&part, &page(vec![second, beside])), None);
    }

    #[test]
    fn ocr_keeps_lines_in_the_parts_read_that_the_page_does_not_print() {
        let line = |text: &str, x0: f64, y0: f64| Word {
            text: text.into(),
            x0,
            y0,
            x1: x0 + 150.0,
            y1: y0 + 10.0,
        };
        let page = Page {
            width: 612.0,
            height: 792.0,
            pictures: vec![rect(50.0, 92.0, 250.0, 192.0)],
            // The page prints "Table 7" over its picture's top.
            chars: vec![rect(60.0, 95.0, 100.0, 105.0)],
            lines: vec![],
        };
        let lines = [
            line("Table 7. Yield", 55.0, 95.0),
            line("Control 4.87 5.42", 55.0, 120.0),
            line("a paragraph", 55.0, 400.0),
        ];
        let parts = Read::Parts(vec![rect(40.0, 82.0, 260.0, 202.0)]);
        let texts = |read: &Read| -> Vec<String> {
            kept(&lines, &page, read)
                .into_iter()
                .map(|w| w.text)
                .collect()
        };
        assert_eq!(texts(&parts), ["Control 4.87 5.42"]);
        assert_eq!(texts(&Read::Whole), ["Control 4.87 5.42", "a paragraph"]);
        assert!(texts(&Read::Nothing).is_empty());
    }
}
