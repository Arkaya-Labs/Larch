//! PDF tables as rows and columns from word boxes, or "layout uncertain".

use std::{
    collections::HashSet,
    path::Path,
    process::Command,
    sync::{LazyLock, atomic::AtomicBool},
};

use regex::Regex;
use serde::{Deserialize, Serialize};

use super::ocr::{self, LIMIT};
use crate::{skills::read_papers::output_until, tool::no_window};

/// One word on a page and its box, in points from the page's top-left corner.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    /// The word as printed; an OCR line is one word.
    pub text: String,
    /// The left edge.
    pub x0: f64,
    /// The top edge.
    pub y0: f64,
    /// The right edge.
    pub x1: f64,
    /// The bottom edge.
    pub y1: f64,
}

/// A table read from word boxes: its rows and columns when they line up, else its lines.
#[derive(Clone, Debug, PartialEq)]
pub enum Table {
    /// Rows and columns that line up.
    Rows(Grid),
    /// The lines in reading order, as the rows and columns do not line up.
    Uncertain(Vec<String>),
}

/// The rows and columns of a table that lines up.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Grid {
    /// The lines above the header that name the table ("Table 3. Electrical characteristics").
    pub caption: Vec<String>,
    /// The header rows as written, top first; a merged header is one cell over the columns it
    /// spans.
    pub header: Vec<Vec<Cell>>,
    /// The body rows, one text per column, never empty; a blank cell stays blank.
    pub body: Vec<Vec<String>>,
    /// The lines under the table: its footnotes.
    pub notes: Vec<String>,
}

/// A header cell and the columns it spans.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cell {
    /// Its text; blank over a column this row names nothing for.
    pub text: String,
    /// How many columns it spans, at least 1.
    pub span: usize,
}

/// A gap wider than this many word heights ends a cell: a word space is about a third of one.
// ponytail: CELL_GAP and MOST are set by hand on the fixtures below; the gate's hand-labeled
// tables set them, and a loose table whose cells come out joined is the trigger.
const CELL_GAP: f64 = 0.8;

/// The share of the rows with two cells or more that must leave a gap empty for it to divide two
/// columns: a merged header or a long label may cross it in the others.
const MOST: f64 = 0.8;

/// What the reader is told before the lines of a table that does not line up.
const UNCERTAIN: &str =
    "(layout uncertain: the rows and columns do not line up; these are its lines in reading order)";

/// A run of words on one line with no gap wider than a word space in it.
#[derive(Debug)]
struct Seg {
    text: String,
    x0: f64,
    x1: f64,
    /// Each word's start in `text`, its left edge and its right edge.
    words: Vec<(usize, f64, f64)>,
}

/// A segment placed in the columns: the first and the last column it is over, and its text.
type Placed = (usize, usize, String);

/// The table that `words` make: one table's words, with its caption above it and its footnotes
/// under it. Rows are the lines, columns the gaps that line up across most rows. When a row does
/// not fit the columns, it is `Table::Uncertain`: a guessed table would be read as a fact.
pub fn table(words: &[Word]) -> Table {
    let lines = lines(words);
    let text: Vec<String> = (lines.iter())
        .map(|l| {
            l.iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    let mut heights: Vec<f64> = words.iter().map(|w| w.y1 - w.y0).collect();
    heights.sort_by(f64::total_cmp);
    let h = heights.get(heights.len() / 2).copied().unwrap_or(0.0);
    let segs: Vec<Vec<Seg>> = lines.iter().map(|l| segments(l, CELL_GAP * h)).collect();
    let cols = columns(&segs);
    if h <= 0.0 || cols.len() < 2 {
        return Table::Uncertain(text);
    }
    let placed: Vec<Option<Vec<Placed>>> = segs.iter().map(|s| place(s, &cols)).collect();
    // A row label may span the label columns, as "Control" or "LSD (0.05)" under two of them
    // does, or a section row ("Experiment 2") the whole width: it is the row's first cell, in the
    // first column, a word or alone. A value over two columns is no row.
    fn label(p: &[Placed], (i, e): (usize, &Placed)) -> bool {
        e.0 == e.1
            || (i == 0 && e.0 == 0)
                && (p.len() == 1 || e.2.chars().next().is_some_and(char::is_alphabetic))
    }
    fn row(p: &Option<Vec<Placed>>) -> Option<&Vec<Placed>> {
        p.as_ref()
            .filter(|p| p.iter().enumerate().all(|e| label(p, e)))
    }
    let values = |p: &Option<Vec<Placed>>| row(p).is_some_and(|p| p.iter().any(|e| e.0 > 0));
    // A header names columns: nothing in it spans from the row labels but its first cell, and it
    // has no row label, or no number but years and names with one in a few of its cells ("25% Q",
    // "NO 3 −"). A body counts.
    let header_like = |p: &Option<Vec<Placed>>| {
        p.as_ref().is_some_and(|p| {
            let cells = || p.iter().filter(|e| e.0 > 0);
            let numbered = cells().filter(|e| counts(&e.2)).count();
            (cells().next().is_some() && p.iter().enumerate().all(|e| label(p, e) || e.1.0 > 0))
                && (p[0].0 > 0
                    || numbered == 0
                    || 2 * numbered < cells().count()
                        && cells().all(|e| !counts(&e.2) || named(&e.2)))
        })
    };
    let top = (0..placed.len())
        .find(|&i| header_like(&placed[i]) || values(&placed[i]))
        .unwrap_or(placed.len());
    let mut first = (top..placed.len())
        .find(|&i| !header_like(&placed[i]))
        .unwrap_or(placed.len());
    // The footnotes end the body: a line under them that reads as a row, as a running footer set
    // in a value column ("ACS Omega 2023, 8, 208-218") does, is the page's and no row. A footnote
    // runs over the columns; a section row in the label column ("(a) Fragment") is no footnote.
    let footnote = |i: usize| {
        note(&text[i]) && (placed[i].as_ref()).is_none_or(|p| matches!(p[..], [(a, b, _)] if b > a))
    };
    let end = (first..placed.len())
        .find(|&i| footnote(i))
        .unwrap_or(placed.len());
    let last_values = |from: usize| (from..end).rev().find(|&i| values(&placed[i]));
    let last = match last_values(first) {
        Some(last) => last,
        // Every row reads as a header: a table of words, whose first row is its header.
        None if first > top + 1 => {
            first = top + 1;
            match last_values(first) {
                Some(last) => last,
                None => return Table::Uncertain(text),
            }
        }
        None => return Table::Uncertain(text),
    };
    let Some(body) = (placed[first..=last].iter())
        .map(|p| row(p).map(|p| fill(p, cols.len())))
        .collect::<Option<Vec<_>>>()
    else {
        return Table::Uncertain(text);
    };
    let head: Vec<&Vec<Placed>> = placed[top..first].iter().flatten().collect();
    let (mut caption, mut notes) = (text[..top].to_vec(), text[last + 1..].to_vec());
    // A caption under its table, as Nature's journals set it, is its caption all the same.
    if caption.is_empty()
        && let Some(at) = notes.iter().position(|l| CAPTION.is_match(l))
    {
        caption = notes.split_off(at);
    }
    Table::Rows(Grid {
        caption,
        header: header(&head, cols.len()),
        body,
        notes,
    })
}

/// The first line of a table's caption: "Table 3.", "TABLE 3 |", "Table S2:", "Tab. 3", "Table 1
/// Weather data", "Table 2 (continued)". A sentence that starts so ("Table 2 shows ...", "Table 2
/// and Figure 3 ...") goes on in lower case, so it is none: its rows would be the next table's.
static CAPTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:Table|TABLE|Tab\.)\s*S?\d+[A-Za-z]?(?:$|[.:|(]|\s+(?:$|[^a-z\s]|cont))")
        .expect("a valid pattern")
});

/// The first line of a figure's caption, which ends a table above it.
static FIGURE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:Figure|FIGURE|Fig\.)\s*S?\d+").expect("a valid pattern"));

/// Lines after a caption line that may still be its caption, before the first row.
const CAPTION_LINES: usize = 6;

/// Lines under a table's last row that may be its footnotes.
const NOTE_LINES: usize = 10;

/// A line of running text has at least this many words in one segment...
const PROSE_WORDS: usize = 8;

/// ...over at least this share of the width the table may take.
const PROSE_WIDTH: f64 = 0.6;

/// Caption lines past this many on one page make it one table, as a page with none is: no page
/// holds so many tables, and each caption reads the page again.
const MAX_CAPTIONS: usize = 50;

/// The words of each table on a page of `words`, one table's in each, as `table` reads them, in
/// reading order: from each line that starts a table's caption down to its rows' end and the
/// footnotes under them (or up to the rows above it, when the page's captions are under their
/// tables), in the page's column the caption is in when the page has two and the rows keep to it;
/// then the runs of rows no caption took, such as a table continued from the page before, each a
/// table of its own. A page whose tables have no such caption (a datasheet, a statement) is one
/// table, as before: its words are all of it. Without this, a journal page's running text above
/// and beside a table was read as part of it, so nearly every table there was "layout uncertain"
/// (28 Dec 2026: 75 of 99 tables in 26 crop-science papers).
pub fn regions(words: &[Word]) -> Vec<Vec<Word>> {
    let all = lines(words);
    let h = median(words.iter().map(|w| w.y1 - w.y0));
    let (left, right) = (
        words.iter().map(|w| w.x0).fold(f64::INFINITY, f64::min),
        words.iter().map(|w| w.x1).fold(f64::NEG_INFINITY, f64::max),
    );
    if h <= 0.0 || left >= right {
        return vec![words.to_vec()];
    }
    let mid = (left + right) / 2.0;
    let gap = CELL_GAP * h;
    // Two columns when more lines of running text are two runs, one each side of the middle, than
    // one run over it; a table's rows, of many cells, count for neither.
    let (mut one, mut two) = (0, 0);
    for l in &all {
        let runs = segments(l, gap);
        let words = |s: &Seg| s.text.split_whitespace().count();
        match &runs[..] {
            [a] if words(a) >= 4 && a.x0 < mid && a.x1 > mid => one += 1,
            [a, b] if words(a) >= 3 && words(b) >= 3 && a.x1 < mid && b.x0 > mid => two += 1,
            _ => {}
        }
    }
    let two = two > one;
    let text = |l: &[Word]| {
        l.iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };
    // Each caption's line and first word, in the order of the lines and, on a page of two columns,
    // the left column's first.
    let mut captions: Vec<(usize, Word)> = Vec::new();
    for (k, line) in all.iter().enumerate() {
        let halves: Vec<Vec<Word>> = match two {
            true => {
                let (l, r): (Vec<Word>, Vec<Word>) = line
                    .iter()
                    .cloned()
                    .partition(|w| (w.x0 + w.x1) / 2.0 < mid);
                vec![l, r]
            }
            false => vec![line.clone()],
        };
        for half in halves {
            if let Some(first) = half.first()
                && CAPTION.is_match(&text(&half))
            {
                captions.push((k, first.clone()));
            }
        }
    }
    if captions.is_empty() || captions.len() > MAX_CAPTIONS {
        return vec![words.to_vec()];
    }
    let left_of = |w: &Word| (w.x0 + w.x1) / 2.0 < mid;
    // A line of a table across both columns: a word over the middle, or cells on each side with
    // neither a run of running text; and a line of a table in one column beside running text.
    let spans = |l: &[Word]| {
        let (a, b) = sides(l, gap, mid);
        l.iter().any(|w| w.x0 < mid - h && w.x1 > mid + h)
            || !a.is_empty() && !b.is_empty() && !running(&a) && !running(&b)
    };
    let beside = |l: &[Word]| {
        let (a, b) = sides(l, gap, mid);
        (running(&a) && !b.is_empty() && !running(&b))
            || (running(&b) && !a.is_empty() && !running(&a))
    };
    // Of `lines`, read away from a caption, the first of a table across both columns, when the
    // lines near it are more often such lines than lines of a table beside running text.
    let across = |lines: &[&Vec<Word>]| -> Option<usize> {
        let near = &lines[..lines.len().min(CAPTION_LINES + 4)];
        let wide = near.iter().filter(|l| spans(l)).count();
        let narrow = near.iter().filter(|l| beside(l)).count();
        (two && wide > narrow)
            .then(|| near.iter().position(|l| spans(l)))
            .flatten()
    };
    // The caption's own column, and the other column's words on the caption's line when the
    // caption runs over the middle.
    let own = |k: usize, first: &Word| {
        let run = segments(&all[k], gap)
            .into_iter()
            .find(|s| s.x0 <= first.x0 && first.x0 <= s.x1);
        let line = &all[k];
        let side = left_of(first);
        move |w: &Word| {
            !two || left_of(w) == side
                || run.as_ref().is_some_and(|s| w.x0 >= s.x0 && w.x1 <= s.x1) && line.contains(w)
        }
    };
    let flip = |w: &Word| Word {
        y0: -w.y1,
        y1: -w.y0,
        ..w.clone()
    };
    // The table under the caption at line `k`, from its first word `first`.
    let down = |k: usize, first: &Word| -> Option<Vec<Word>> {
        let below: Vec<&Vec<Word>> = all[k + 1..].iter().collect();
        let from =
            across(&below).map(|i| (below[i].iter().map(|w| w.y0)).fold(f64::INFINITY, f64::min));
        let own = own(k, first);
        let mine: Vec<Word> = (words.iter())
            .filter(|w| w.y0 >= first.y0 - h / 2.0)
            .filter(|w| own(w) || from.is_some_and(|y| w.y0 >= y - h / 2.0))
            .cloned()
            .collect();
        region(&mine, h, true, from.map(|_| mid))
    };
    // The table above the caption at line `k`, as a caption under its table (Nature's journals)
    // has it: its rows are read upward, as the same lines turned upside down, with the caption's
    // own lines under it.
    let up = |k: usize, first: &Word| -> Option<Vec<Word>> {
        let above: Vec<&Vec<Word>> = all[..k].iter().rev().collect();
        let to = across(&above)
            .map(|i| (above[i].iter().map(|w| w.y1)).fold(f64::NEG_INFINITY, f64::max));
        let own = own(k, first);
        let up: Vec<Word> = (words.iter())
            .filter(|w| w.y1 <= first.y1 + h / 2.0)
            .filter(|w| own(w) || to.is_some_and(|y| w.y1 <= y + h / 2.0))
            .map(flip)
            .collect();
        let rows = region(&up, h, false, to.map(|_| mid))?;
        let mut region: Vec<Word> = rows.iter().map(flip).collect();
        let caption: Vec<Word> = (words.iter())
            .filter(|w| w.y0 >= first.y0 - h / 2.0 && own(w))
            .cloned()
            .collect();
        region.extend(tail(&caption, h));
        Some(region)
    };
    // Captions are under their tables when the last one has rows above it and none under it. A
    // caption reads its own way first, then the other, and never takes rows another one has.
    let under = captions
        .last()
        .is_some_and(|(k, first)| down(*k, first).is_none() && up(*k, first).is_some());
    let mut used: HashSet<Key> = HashSet::new();
    let mut out: Vec<Vec<Word>> = Vec::new();
    for (k, first) in &captions {
        // A caption line inside a table already read is a row of it ("Table 2 (continued)").
        if used.contains(&key(first)) {
            continue;
        }
        let fresh = |r: &Vec<Word>| !r.iter().any(|w| used.contains(&key(w)));
        let found = match under {
            true => (up(*k, first).filter(&fresh)).or_else(|| down(*k, first).filter(&fresh)),
            false => (down(*k, first).filter(&fresh)).or_else(|| up(*k, first).filter(&fresh)),
        };
        if let Some(region) = found {
            used.extend(region.iter().map(key));
            out.push(region);
        }
    }
    if out.is_empty() {
        return vec![words.to_vec()];
    }
    let rest: Vec<Word> = (words.iter())
        .filter(|w| !used.contains(&key(w)))
        .cloned()
        .collect();
    let rest_lines = lines(&rest);
    let wide = rest_lines.iter().filter(|l| spans(l)).count()
        > rest_lines.iter().filter(|l| beside(l)).count();
    match two && !wide {
        true => {
            let (l, r): (Vec<Word>, Vec<Word>) = rest.into_iter().partition(left_of);
            out.extend(loose(&l, h, None));
            out.extend(loose(&r, h, None));
        }
        false => out.extend(loose(&rest, h, two.then_some(mid))),
    }
    // Reading order: the left column (and what runs across both) top to bottom, then the right.
    let place = |r: &Vec<Word>| {
        let x0 = r.iter().map(|w| w.x0).fold(f64::INFINITY, f64::min);
        let y0 = r.iter().map(|w| w.y0).fold(f64::INFINITY, f64::min);
        (two && x0 >= mid - h, y0)
    };
    out.sort_by(|a, b| {
        let (a, b) = (place(a), place(b));
        a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
    });
    out
}

/// A word by its box and text: the same word in each copy of it.
type Key = (u64, u64, u64, u64, String);

fn key(w: &Word) -> Key {
    (
        w.x0.to_bits(),
        w.y0.to_bits(),
        w.x1.to_bits(),
        w.y1.to_bits(),
        w.text.clone(),
    )
}

/// The words of `line` in segments split at gaps wider than `gap`, on each side of `mid`.
fn sides(line: &[Word], gap: f64, mid: f64) -> (Vec<Seg>, Vec<Seg>) {
    segments(line, gap)
        .into_iter()
        .partition(|s| (s.x0 + s.x1) / 2.0 < mid)
}

/// Whether `side`, the segments of a line on one side of the middle, is a run of running text:
/// one segment of three words of letters or more. A cell of numbers ("9.3 ± 0.75 a") is none.
fn running(side: &[Seg]) -> bool {
    let wordy = |t: &&str| {
        let t = t.trim_matches(|c: char| !c.is_alphanumeric());
        t.chars().count() >= 2 && t.chars().all(char::is_alphabetic)
    };
    matches!(side, [s] if s.text.split_whitespace().filter(wordy).count() >= 3)
}

/// Whether `line` is a line of running text in each of two columns, one each side of `mid`, each
/// over most of `half`, a column's width: a table's cells of words ("Shine et al., 2011") are
/// narrower.
fn pair(line: &[Word], gap: f64, mid: f64, half: f64) -> bool {
    let (a, b) = sides(line, gap, mid);
    let wide = |side: &[Seg]| running(side) && side[0].x1 - side[0].x0 >= PROSE_WIDTH * half;
    wide(&a) && wide(&b)
}

/// The runs of table rows in `words`, the words of a page that no caption's table took, each as a
/// table of its own: lines of two cells or more and the short lines between them, as `region`
/// reads rows; running text, a caption or a wide gap ends them, and a run needs two such lines.
/// On a page of two columns whose rows run across both, a line of running text in each column,
/// one each side of `mid`, is no row.
fn loose(words: &[Word], h: f64, mid: Option<f64>) -> Vec<Vec<Word>> {
    let lines = lines(words);
    let width = (words.iter().map(|w| w.x1).fold(f64::NEG_INFINITY, f64::max))
        - (words.iter().map(|w| w.x0).fold(f64::INFINITY, f64::min));
    let cells = |l: &[Word]| segments(l, CELL_GAP * median(l.iter().map(|w| w.y1 - w.y0))).len();
    // Lines that are no row and end a run: a caption, running text, or one run of it in each column.
    let text = |l: &[Word]| {
        (l.iter().map(|w| w.text.as_str()))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let no_row = |l: &[Word]| {
        let s = segments(l, CELL_GAP * median(l.iter().map(|w| w.y1 - w.y0)));
        let prose =
            s.len() == 1 && l.len() >= PROSE_WORDS && s[0].x1 - s[0].x0 >= PROSE_WIDTH * width;
        let pair = mid.is_some_and(|mid| pair(l, CELL_GAP * h, mid, width / 2.0));
        CAPTION.is_match(&text(l)) || FIGURE.is_match(&text(l)) || prose || pair
    };
    let wide_gap = |i: usize| {
        (lines[i].iter().map(|w| w.y0)).fold(f64::INFINITY, f64::min)
            - (lines[i - 1].iter().map(|w| w.y1)).fold(f64::NEG_INFINITY, f64::max)
            > 2.5 * h
    };
    // Each run as its lines' first and last row.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    for (i, l) in lines.iter().enumerate() {
        let (row, end) = match no_row(l) {
            true => (false, true),
            false => (cells(l) >= 2, i > 0 && wide_gap(i)),
        };
        // A wide gap, a line that is no row, or three lines of one cell each in a row end it.
        if let Some((_, last)) = run
            && (end || (!row && i > last + 2))
        {
            runs.extend(run.take());
        }
        if row {
            run = Some(run.map_or((i, i), |(first, _)| (first, i)));
        }
    }
    runs.extend(run);
    (runs.into_iter())
        .filter(|&(first, last)| (first..=last).filter(|&i| cells(&lines[i]) >= 2).count() >= 2)
        .map(|(first, last)| lines[first..=last].iter().flatten().cloned().collect())
        .collect()
}

/// The words of the table whose caption is the first line of `words`, which are the words at and
/// under it in its column; `None` when no row follows the caption.
/// Rows are lines of two cells or more and the short lines between them (a row label alone, a
/// wrapped header); running text, the next caption or a wide gap ends them. Footnotes are the
/// lines after that in a smaller font than the running text of height `h`, or that start like one.
/// For a table across both columns of a page split at `pairs`, a line of running text in each
/// column ends it too.
fn region(words: &[Word], h: f64, notes: bool, pairs: Option<f64>) -> Option<Vec<Word>> {
    let lines = lines(words);
    let width = (words.iter().map(|w| w.x1).fold(f64::NEG_INFINITY, f64::max))
        - (words.iter().map(|w| w.x0).fold(f64::INFINITY, f64::min));
    let text = |l: &[Word]| {
        l.iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let tall = |l: &[Word]| median(l.iter().map(|w| w.y1 - w.y0));
    let segs = |l: &[Word]| segments(l, CELL_GAP * tall(l));
    let prose = |l: &[Word]| {
        let s = segs(l);
        s.len() == 1 && l.len() >= PROSE_WORDS && s[0].x1 - s[0].x0 >= PROSE_WIDTH * width
    };
    let start = |l: &[Word]| {
        let t = text(l);
        let pair = pairs.is_some_and(|mid| pair(l, CELL_GAP * tall(l), mid, width / 2.0));
        CAPTION.is_match(&t) || FIGURE.is_match(&t) || pair
    };
    // The space between line `i` and the one above it.
    let gap = |i: usize| {
        (lines[i].iter().map(|w| w.y0)).fold(f64::INFINITY, f64::min)
            - (lines[i - 1].iter().map(|w| w.y1)).fold(f64::NEG_INFINITY, f64::max)
    };
    let wide_gap = |i: usize| gap(i) > 2.5 * tall(&lines[i - 1]).max(h / 2.0);
    // The first row, in the caption's next lines: not past the next caption, whose rows they are.
    let top = (1..lines.len().min(CAPTION_LINES + 1))
        .take_while(|&i| !start(&lines[i]))
        .find(|&i| segs(&lines[i]).len() >= 2)?;
    let mut last = top;
    let mut i = top + 1;
    while i < lines.len() {
        let l = &lines[i];
        if start(l) || prose(l) || wide_gap(i) {
            break;
        }
        if segs(l).len() >= 2 {
            last = i;
        } else if i > last + 2 {
            // Three lines of one cell each in a row: no longer the table.
            break;
        }
        i += 1;
    }
    let mut end = last;
    for (j, l) in lines
        .iter()
        .enumerate()
        .skip(last + 1)
        .take(NOTE_LINES * usize::from(notes))
    {
        let small = tall(l) < 0.92 * h;
        if start(l) || wide_gap(j) || !(small || note(&text(l))) {
            break;
        }
        end = j;
    }
    Some(lines[..=end].iter().flatten().cloned().collect())
}

/// The words of the lines of a caption under its table that follow its first line, the first of
/// `words`:
/// each close under the one above, until a gap, running text in the font of the page's text of
/// height `h`, or the next caption.
fn tail(words: &[Word], h: f64) -> Vec<Word> {
    let lines = lines(words);
    let mut out = Vec::new();
    for (i, l) in lines
        .iter()
        .enumerate()
        .skip(1)
        .take(CAPTION_LINES + NOTE_LINES)
    {
        let tall = median(l.iter().map(|w| w.y1 - w.y0));
        let gap = (l.iter().map(|w| w.y0)).fold(f64::INFINITY, f64::min)
            - (lines[i - 1].iter().map(|w| w.y1)).fold(f64::NEG_INFINITY, f64::max);
        let text: String = l
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        // A row, of two cells or more, is the next table's, or the running text's.
        if gap > 1.2 * tall
            || CAPTION.is_match(&text)
            || FIGURE.is_match(&text)
            || segments(l, CELL_GAP * tall).len() >= 2
        {
            break;
        }
        // Running text set as the page's is the end; a caption is set smaller (or is the start).
        if tall >= 0.98 * h && i > CAPTION_LINES {
            break;
        }
        out.extend(l.iter().cloned());
    }
    out
}

/// Whether a line starts as a table's footnote does: a mark, or the words that say what its
/// values are.
fn note(line: &str) -> bool {
    static NOTE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"^(?:[*†‡§¶#]|[a-z]\s|\(?[a-z1-9]\)|Note|Notes|Values|Data|Means?\b|Different|Within|Columns?|Abbreviations|LSD|SE|SD|SEM|CV|ns\b|NS\b|n\s*=|Source)",
        )
        .expect("a valid pattern")
    });
    NOTE.is_match(line)
}

/// The middle of `values`, 0 with none.
fn median(values: impl Iterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = values.collect();
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// `tables`, each with its page, in reading order, each joined onto the one before when it
/// continues it across a page break: it is the first table of its page and the one before is the
/// last of the page before, with the same number of columns, no new caption ("continued" is
/// none), and no header but the one it repeats. Two tables on one page stay two.
pub fn join(tables: Vec<(usize, Table)>) -> Vec<Table> {
    let mut out: Vec<Table> = Vec::new();
    let mut last_page = None;
    for (page, t) in tables {
        let turned = last_page.is_some_and(|p: usize| p + 1 == page);
        last_page = Some(page);
        match (out.last_mut(), t) {
            (Some(Table::Rows(a)), Table::Rows(b))
                if turned
                    && a.body[0].len() == b.body[0].len()
                    && (b.caption.iter()).all(|l| l.to_lowercase().contains("continued"))
                    && (b.header.is_empty() || b.header == a.header) =>
            {
                a.body.extend(b.body);
                a.notes.extend(b.notes);
            }
            (_, t) => out.push(t),
        }
    }
    out
}

impl Table {
    /// The table as the reader is shown it: its caption, a MultiMarkdown table whose merged
    /// header cell ends in one `|` for each column it spans, then its notes; or the "layout
    /// uncertain" line and the lines.
    pub fn markdown(&self) -> String {
        let g = match self {
            Table::Uncertain(lines) => return format!("{UNCERTAIN}\n{}", lines.join("\n")),
            Table::Rows(g) => g,
        };
        let cell = |t: &str| t.replace('|', "\\|");
        let mut out = g.caption.clone();
        if !out.is_empty() {
            out.push(String::new());
        }
        out.extend((g.header.iter()).map(|r| {
            let cells = r
                .iter()
                .map(|c| format!(" {} {}", cell(&c.text), "|".repeat(c.span)));
            format!("|{}", cells.collect::<String>())
        }));
        out.push(format!("|{}", "---|".repeat(g.body[0].len())));
        out.extend((g.body.iter()).map(|r| {
            format!(
                "|{}",
                r.iter()
                    .map(|c| format!(" {} |", cell(c)))
                    .collect::<String>()
            )
        }));
        if !g.notes.is_empty() {
            out.push(String::new());
            out.extend(g.notes.iter().cloned());
        }
        out.join("\n")
    }
}

/// Whether `words` can run on this machine: poppler's pdftotext is installed, or it is a Mac.
pub fn available() -> bool {
    ocr::poppler() || cfg!(target_os = "macos")
}

/// The words of page `page` (from 0) of `pdf` with their boxes: by poppler's
/// `pdftotext -bbox-layout` when it is installed, else by Vision on the rendered page on macOS
/// (`ocr::vision`). `stop` ends either.
pub fn words(pdf: &Path, page: usize, stop: &AtomicBool) -> Result<Vec<Word>, String> {
    if ocr::poppler() {
        let n = (page + 1).to_string();
        let mut cmd = Command::new("pdftotext");
        no_window(&mut cmd)
            .args(["-q", "-enc", "UTF-8", "-bbox-layout", "-f", &n, "-l", &n])
            .arg(pdf)
            .arg("-");
        let out = output_until(cmd, LIMIT, stop).map_err(|e| format!("pdftotext: {e}"))?;
        return bbox_words(&String::from_utf8_lossy(&out));
    }
    if cfg!(target_os = "macos") {
        return ocr::vision(pdf, page, "words", stop).map_err(|e| format!("Vision: {e}"));
    }
    Err("word boxes need poppler's pdftotext, which is not installed on this machine".into())
}

/// The words in the XHTML that `pdftotext -bbox-layout` prints, in its order.
fn bbox_words(xhtml: &str) -> Result<Vec<Word>, String> {
    static WORD: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r#"<word xMin="([^"]*)" yMin="([^"]*)" xMax="([^"]*)" yMax="([^"]*)">([^<]*)</word>"#,
        )
        .expect("the word pattern is valid")
    });
    (WORD.captures_iter(xhtml))
        .map(|c| word(&unescape(&c[5]), [&c[1], &c[2], &c[3], &c[4]]))
        .filter(|w| w.as_ref().map_or(true, |w| !w.text.is_empty()))
        .collect()
}

/// `s` with the five XML entities poppler writes decoded, `&amp;` last so `&amp;lt;` stays `&lt;`.
// ponytail: web::extract's decoder is private to its file; use it once it is pub(crate).
fn unescape(s: &str) -> String {
    (s.replace("&lt;", "<").replace("&gt;", ">"))
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// The words, or OCR lines, in `tsv`: one a line, its left, top, right and bottom edges in points
/// from the page's top-left corner, then its text, tab separated. Every script here prints this,
/// and the OCR cache keeps it.
pub(super) fn boxes(tsv: &str) -> Result<Vec<Word>, String> {
    (tsv.lines().filter(|l| !l.trim().is_empty()))
        .map(|l| match l.splitn(5, '\t').collect::<Vec<_>>()[..] {
            [x0, y0, x1, y1, text] => word(text, [x0, y0, x1, y1]),
            _ => Err(format!("a box line is not 5 tab-separated fields: {l:?}")),
        })
        .filter(|w| w.as_ref().map_or(true, |w| !w.text.is_empty()))
        .collect()
}

/// `words` as `boxes` reads them.
pub(super) fn tsv(words: &[Word]) -> String {
    (words.iter())
        .map(|w| {
            let text = w.text.replace(['\t', '\n', '\r'], " ");
            format!(
                "{:.2}\t{:.2}\t{:.2}\t{:.2}\t{text}\n",
                w.x0, w.y0, w.x1, w.y1
            )
        })
        .collect()
}

/// A word from its text and its four edges as printed, which must be numbers in order.
fn word(text: &str, edges: [&str; 4]) -> Result<Word, String> {
    let bad = || format!("a word box is not four numbers in order: {edges:?}");
    let mut n = [0.0; 4];
    for (n, e) in n.iter_mut().zip(edges) {
        *n = (e.trim().parse::<f64>().ok())
            .filter(|n| n.is_finite())
            .ok_or_else(bad)?;
    }
    let [x0, y0, x1, y1] = n;
    if x1 < x0 || y1 < y0 {
        return Err(bad());
    }
    let text = text.trim().to_owned();
    Ok(Word {
        text,
        x0,
        y0,
        x1,
        y1,
    })
}

/// `words` in lines, top to bottom, each left to right: a word is on a line when half of the
/// smaller height is shared with the line's tallest word, so a raised footnote mark stays on its
/// line. The line's band is that word's, not all its words' together: poppler's boxes are taller
/// than the line pitch, so a grown band took in the line under it, and the one under that (a
/// three-line caption beside its table read as one line, 28 Dec 2026).
fn lines(words: &[Word]) -> Vec<Vec<Word>> {
    let mut sorted: Vec<&Word> = words.iter().collect();
    sorted.sort_by(|a, b| (a.y0 + a.y1).total_cmp(&(b.y0 + b.y1)));
    let mut lines: Vec<(f64, f64, Vec<Word>)> = Vec::new();
    for w in sorted {
        match lines.last_mut() {
            Some((y0, y1, line))
                if 2.0 * (y1.min(w.y1) - y0.max(w.y0)) >= (w.y1 - w.y0).min(*y1 - *y0) =>
            {
                if w.y1 - w.y0 > *y1 - *y0 {
                    (*y0, *y1) = (w.y0, w.y1);
                }
                line.push(w.clone());
            }
            _ => lines.push((w.y0, w.y1, vec![w.clone()])),
        }
    }
    (lines.into_iter())
        .map(|(_, _, mut line)| {
            line.sort_by(|a, b| a.x0.total_cmp(&b.x0));
            line
        })
        .collect()
}

/// `line`'s words in segments split at gaps wider than `gap`. A lone currency sign joins the
/// number after it and a lone footnote symbol the cell before it: a 10-K sets its `$` apart.
fn segments(line: &[Word], gap: f64) -> Vec<Seg> {
    let mut segs: Vec<Seg> = Vec::new();
    let mut sign = false;
    for w in line {
        let mark = w.text.chars().all(|c| "*†‡§".contains(c));
        match segs.last_mut() {
            Some(s) if sign || w.x0 - s.x1 <= gap || mark => {
                s.text.push(' ');
                s.words.push((s.text.len(), w.x0, w.x1));
                s.text.push_str(&w.text);
                s.x1 = s.x1.max(w.x1);
            }
            _ => segs.push(Seg {
                text: w.text.clone(),
                x0: w.x0,
                x1: w.x1,
                words: vec![(0, w.x0, w.x1)],
            }),
        }
        sign = w.text.chars().all(|c| "$€£¥".contains(c));
    }
    segs
}

/// The columns, left to right, as x ranges, from the rows with two segments or more: where more
/// than all but `MOST` of them have ink, so a gap that lines up across most rows divides two
/// columns; and, in those gaps, where two cells or more that are in no such column overlap: a MIN
/// column that most rows leave blank.
fn columns(rows: &[Vec<Seg>]) -> Vec<(f64, f64)> {
    let grid: Vec<&Vec<Seg>> = rows.iter().filter(|r| r.len() >= 2).collect();
    if grid.len() < 2 {
        return Vec::new();
    }
    let allowed = grid.len() - (MOST * grid.len() as f64).ceil() as usize;
    let dense = inked(grid.iter().copied().flatten(), allowed);
    let rest = (grid.iter().copied().flatten())
        .filter(|s| !dense.iter().any(|c| s.x0 < c.1 && s.x1 > c.0));
    let mut cols = inked(rest, 1);
    cols.extend(dense);
    cols.sort_by(|a, b| a.0.total_cmp(&b.0));
    cols
}

/// The x ranges where more than `over` of `segs` overlap.
fn inked<'a>(segs: impl Iterator<Item = &'a Seg>, over: usize) -> Vec<(f64, f64)> {
    let mut edges: Vec<(f64, isize)> = segs.flat_map(|s| [(s.x0, 1), (s.x1, -1)]).collect();
    // At one x, a segment that starts there counts before one that ends there leaves.
    edges.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
    let (mut ink, mut start, mut out) = (0, 0.0, Vec::new());
    for (x, step) in edges {
        let was = ink > over as isize;
        ink += step;
        match (was, ink > over as isize) {
            (false, true) => start = x,
            (true, false) => out.push((start, x)),
            _ => {}
        }
    }
    out
}

/// `segs` placed in `cols`, or `None` when one is over no column or shares a column with another:
/// then the gaps do not line up. A row's label and a value set close after it are one segment;
/// they are split when the value is right of the columns the label can span.
fn place(segs: &[Seg], cols: &[(f64, f64)]) -> Option<Vec<Placed>> {
    let mut out: Vec<Placed> = Vec::new();
    for s in segs {
        let mut over = (cols.iter().enumerate())
            .filter(|(_, c)| s.x0 < c.1 && s.x1 > c.0)
            .map(|(i, _)| i);
        let first = over.next()?;
        let last = over.next_back().unwrap_or(first);
        if out.last().is_some_and(|p| p.1 >= first) {
            return None;
        }
        match split(s, cols, first, last) {
            Some(parts) if out.is_empty() && segs.len() > 1 => out.extend(parts),
            _ => out.push((first, last, s.text.clone())),
        }
    }
    Some(out)
}

/// `s`, over columns `first..=last`, as a label and the value at its end, when the value starts
/// right of the column before `last`: "Manure and wheat straws 4.11" under the label and Yield
/// columns. The value is a number, maybe with its spread ("3.92 ± 0.12") and letters of
/// significance ("4.11 ab"), and a number in brackets ("LSD (0.05)") is the label's.
fn split(s: &Seg, cols: &[(f64, f64)], first: usize, last: usize) -> Option<[Placed; 2]> {
    let word = |k: usize| {
        let end = s.words.get(k + 1).map_or(s.text.len(), |w| w.0);
        s.text[s.words[k].0..end].trim_end()
    };
    let number = |w: &str| counts(w) && !(w.starts_with('(') && w.ends_with(')'));
    let letters = |w: &str| w.len() <= 3 && w.chars().all(|c| c.is_ascii_lowercase() && c <= 'h');
    let mut k = s.words.len();
    while k > 0 && letters(word(k - 1)) {
        k -= 1;
    }
    let mut k = k.checked_sub(1).filter(|&k| number(word(k)))?;
    if k >= 2 && word(k - 1) == "±" && number(word(k - 2)) {
        k -= 2;
    }
    let (start, x0, _) = s.words[k];
    let label = s.text[..start].trim_end();
    if last == first || k == 0 || x0 < cols[last - 1].1 || !label.starts_with(char::is_alphabetic) {
        return None;
    }
    let x1 = s.words[k - 1].2;
    let end = (first..last)
        .rev()
        .find(|&c| cols[c].0 < x1)
        .unwrap_or(first);
    Some([
        (first, end, label.to_owned()),
        (last, last, s.text[start..].to_owned()),
    ])
}

/// A body row: each segment's text in its column, the rest blank.
fn fill(row: &[Placed], width: usize) -> Vec<String> {
    let mut cells = vec![String::new(); width];
    for (c, _, text) in row {
        cells[*c].clone_from(text);
    }
    cells
}

/// The header rows as cells. A merged header sits over some of the columns it spans, so each
/// column with no cell of its own in a row, but one in a row below, goes to the nearest cell of
/// the row over that run of columns with headers below.
fn header(rows: &[&Vec<Placed>], width: usize) -> Vec<Vec<Cell>> {
    (0..rows.len())
        .map(|k| {
            let below = |c: usize| {
                rows[k + 1..]
                    .iter()
                    .any(|r| r.iter().any(|e| e.0 <= c && c <= e.1))
            };
            let mut owner: Vec<Option<usize>> = vec![None; width];
            for (j, e) in rows[k].iter().enumerate() {
                owner[e.0..=e.1].fill(Some(j));
            }
            let own = owner.clone();
            for c in (0..width).filter(|&c| own[c].is_none() && below(c)) {
                let near = |run: &mut dyn Iterator<Item = usize>| {
                    (run.take_while(|&d| below(d)))
                        .enumerate()
                        .find_map(|(i, d)| own[d].map(|j| (i, j)))
                };
                let left = near(&mut (0..c).rev());
                let right = near(&mut (c + 1..width));
                owner[c] = match (left, right) {
                    (Some(l), Some(r)) if r.0 < l.0 => Some(r.1),
                    (Some(l), _) => Some(l.1),
                    (None, r) => r.map(|r| r.1),
                };
            }
            let mut cells: Vec<Cell> = Vec::new();
            for (c, o) in owner.iter().enumerate() {
                match (o, cells.last_mut()) {
                    (Some(_), Some(last)) if c > 0 && owner[c - 1] == *o => last.span += 1,
                    _ => cells.push(Cell {
                        text: o.map_or_else(String::new, |j| rows[k][j].2.clone()),
                        span: 1,
                    }),
                }
            }
            cells
        })
        .collect()
}

/// Whether `cell` is a name with a number in it, as the header cells "25% Q" and "NO 3 −" are: one
/// number and a word that is no letters of significance ("4.11 ab", "0.37 B").
fn named(cell: &str) -> bool {
    let word = |t: &&str| {
        let t = t.trim_matches(|c: char| !c.is_alphanumeric());
        !t.is_empty()
            && t.chars().all(char::is_alphabetic)
            && !(t.len() <= 3 && t.chars().all(|c| matches!(c, 'a'..='h' | 'A'..='H')))
    };
    let tokens = || cell.split_whitespace();
    tokens().filter(|t| counts(t)).count() == 1 && tokens().any(|t| word(&t))
}

/// Whether `cell` holds a number that is not a year: a header names years, a body counts.
fn counts(cell: &str) -> bool {
    cell.split_whitespace().any(|t| {
        let t = t.trim_matches(|c: char| !c.is_alphanumeric());
        let year = t.len() == 4 && t.parse::<u16>().is_ok_and(|y| (1900..2100).contains(&y));
        !t.is_empty()
            && !year
            && t.chars()
                .all(|c| c.is_ascii_digit() || c == ',' || c == '.')
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// Five points a character and a 2.5-point space, 9 points high: a 9-point sans font.
    fn width(text: &str) -> f64 {
        let words = text.split(' ').count() as f64;
        5.0 * text.chars().filter(|&c| c != ' ').count() as f64 + 2.5 * (words - 1.0)
    }

    /// A page laid out by hand: each row is its top and its cells, each cell its left edge and
    /// its text, whose words become words.
    fn page(rows: &[(f64, &[(f64, &str)])]) -> Vec<Word> {
        let mut words = Vec::new();
        for &(y, cells) in rows {
            for &(mut x, text) in cells {
                for w in text.split(' ') {
                    let (x0, x1) = (x, x + width(w));
                    words.push(Word {
                        text: w.into(),
                        x0,
                        y0: y,
                        x1,
                        y1: y + 9.0,
                    });
                    x = x1 + 2.5;
                }
            }
        }
        words
    }

    /// A cell whose right edge is at `right`, as numbers are set.
    fn r(right: f64, text: &str) -> (f64, &str) {
        (right - width(text), text)
    }

    /// The (value, row header, column header) of each filled body cell: the row header is the
    /// row's first cell, the column header the lowest header cell over the column with text.
    fn triples(t: &Table) -> BTreeSet<(String, String, String)> {
        let Table::Rows(g) = t else {
            return BTreeSet::new();
        };
        let name = |c: usize| {
            (g.header.iter().rev())
                .find_map(|row| {
                    let mut at = 0;
                    let cell = row.iter().find(|cell| {
                        at += cell.span;
                        c < at
                    })?;
                    Some(cell.text.clone()).filter(|t| !t.is_empty())
                })
                .unwrap_or_default()
        };
        (g.body.iter())
            .flat_map(|row| {
                (row.iter().enumerate().skip(1))
                    .filter(|(_, v)| !v.is_empty())
                    .map(move |(c, v)| (v.clone(), row[0].clone(), name(c)))
            })
            .collect()
    }

    /// The triples of a hand-labeled table: its column headers, then each row's header and
    /// values, a blank value being a blank cell.
    fn gold(columns: &[&str], rows: &[(&str, &[&str])]) -> BTreeSet<(String, String, String)> {
        (rows.iter())
            .flat_map(|&(head, values)| {
                (values.iter().zip(columns))
                    .filter(|(v, _)| !v.is_empty())
                    .map(move |(v, c)| (v.to_string(), head.to_string(), c.to_string()))
            })
            .collect()
    }

    fn grid(t: &Table) -> &Grid {
        match t {
            Table::Rows(g) => g,
            Table::Uncertain(lines) => panic!("layout uncertain: {lines:#?}"),
        }
    }

    #[rustfmt::skip]
    fn income_statement() -> Vec<Word> {
        page(&[
            (40.0, &[(50.0, "CONSOLIDATED STATEMENTS OF OPERATIONS")]),
            (54.0, &[(50.0, "(In millions, except per share data)")]),
            (76.0, &[(380.0, "Year Ended December 31,")]),
            (90.0, &[r(380.0, "2023"), r(460.0, "2022"), r(540.0, "2021")]),
            (108.0, &[
                (50.0, "Revenues"),
                (330.0, "$"),
                r(380.0, "96,773"),
                (410.0, "$"),
                r(460.0, "81,462"),
                (490.0, "$"),
                r(540.0, "53,823"),
            ]),
            (122.0, &[
                (50.0, "Cost of revenues"),
                r(380.0, "79,113"),
                r(460.0, "65,121"),
                r(540.0, "40,217"),
            ]),
            (136.0, &[
                (50.0, "Gross profit"),
                r(380.0, "17,660"),
                r(460.0, "16,341"),
                r(540.0, "13,606"),
            ]),
            (150.0, &[(50.0, "Operating expenses:")]),
            (164.0, &[
                (60.0, "Research and development"),
                r(380.0, "3,969"),
                r(460.0, "3,075"),
                r(540.0, "2,593"),
            ]),
            (178.0, &[
                (60.0, "Selling, general and administrative"),
                r(380.0, "4,800"),
                r(460.0, "3,946"),
                r(540.0, "4,517"),
            ]),
            (192.0, &[
                (60.0, "Restructuring and other"),
                r(380.0, "—"),
                r(460.0, "(34)"),
                r(540.0, "(27)"),
            ]),
            (206.0, &[
                (50.0, "Income from operations"),
                r(380.0, "8,891"),
                r(460.0, "9,354"),
                r(540.0, "6,523"),
            ]),
            (220.0, &[
                (50.0, "Net income"),
                (330.0, "$"),
                r(380.0, "14,997"),
                (410.0, "$"),
                r(460.0, "12,556"),
                (490.0, "$"),
                r(540.0, "5,519"),
            ]),
            (234.0, &[(50.0, "Earnings per share:")]),
            (248.0, &[
                (60.0, "Diluted (1)"),
                (330.0, "$"),
                r(380.0, "4.30"),
                (410.0, "$"),
                r(460.0, "3.62"),
                (490.0, "$"),
                r(540.0, "1.63"),
            ]),
            (268.0, &[(
                50.0,
                "(1) Diluted earnings per share include the effect of convertible notes.",
            )]),
            (280.0, &[(50.0, "See accompanying notes to consolidated financial statements.")]),
        ])
    }

    #[test]
    #[rustfmt::skip]
    fn an_income_statement_scores_every_triple() {
        let t = table(&income_statement());
        let g = grid(&t);
        let want = gold(
            &["2023", "2022", "2021"],
            &[
                ("Revenues", &["$ 96,773", "$ 81,462", "$ 53,823"]),
                ("Cost of revenues", &["79,113", "65,121", "40,217"]),
                ("Gross profit", &["17,660", "16,341", "13,606"]),
                ("Research and development", &["3,969", "3,075", "2,593"]),
                ("Selling, general and administrative", &["4,800", "3,946", "4,517"]),
                ("Restructuring and other", &["—", "(34)", "(27)"]),
                ("Income from operations", &["8,891", "9,354", "6,523"]),
                ("Net income", &["$ 14,997", "$ 12,556", "$ 5,519"]),
                ("Diluted (1)", &["$ 4.30", "$ 3.62", "$ 1.63"]),
            ],
        );
        assert_eq!(triples(&t), want);
        assert_eq!(g.caption.len(), 2);
        // The period header stays one cell over the three years, never copied into each.
        let span = |text: &str, span| Cell {
            text: text.into(),
            span,
        };
        assert_eq!(g.header[0], [span("", 1), span("Year Ended December 31,", 3)]);
        // Section labels stay rows of their own, their cells blank.
        assert!(g.body.contains(&vec!["Operating expenses:".into(), String::new(), String::new(), String::new()]));
        assert_eq!(g.notes.len(), 2);
        assert!(g.notes[0].starts_with("(1) Diluted"));
    }

    #[rustfmt::skip]
    fn datasheet() -> Vec<Word> {
        let mut words = page(&[
            (40.0, &[(40.0, "Table 5. Electrical Characteristics")]),
            (54.0, &[(40.0, "VDD = 3.3 V, TA = 25 °C, unless otherwise noted.")]),
            (76.0, &[
                (40.0, "Parameter"),
                (170.0, "Symbol"),
                (220.0, "Conditions"),
                (372.5, "Limits"),
                (470.0, "Unit"),
            ]),
            (90.0, &[(330.0, "Min"), (380.0, "Typ"), (430.0, "Max")]),
            (108.0, &[
                (40.0, "Supply voltage"),
                (170.0, "VDD"),
                (330.0, "2.7"),
                (380.0, "3.3"),
                (430.0, "3.6"),
                (470.0, "V"),
            ]),
            (122.0, &[
                (40.0, "Quiescent current"),
                (170.0, "IQ"),
                (220.0, "No load"),
                (380.0, "45"),
                (430.0, "60"),
                (470.0, "µA"),
            ]),
            (136.0, &[
                (40.0, "Shutdown current"),
                (170.0, "ISD"),
                (220.0, "EN = 0 V"),
                (380.0, "0.1"),
                (430.0, "1"),
                (470.0, "µA"),
            ]),
            (150.0, &[
                (40.0, "Output voltage accuracy"),
                (220.0, "IOUT = 1 mA"),
                (330.0, "-2"),
                (430.0, "+2"),
                (470.0, "%"),
            ]),
            (164.0, &[
                (40.0, "Dropout voltage"),
                (170.0, "VDO"),
                (220.0, "IOUT = 150 mA"),
                (380.0, "120"),
                (430.0, "200"),
                (470.0, "mV"),
            ]),
            (182.0, &[(40.0, "(1) Guaranteed by design; not tested in production.")]),
            (194.0, &[(40.0, "(2) At TA = 85 °C.")]),
        ]);
        // Raised footnote marks, set smaller: after "Quiescent current" and after the "1" µA.
        for (x, y) in [(40.0 + width("Quiescent current") + 1.0, 120.0), (436.0, 134.0)] {
            let text = if y < 130.0 { "(1)" } else { "(2)" };
            words.push(Word {
                text: text.into(),
                x0: x,
                y0: y,
                x1: x + 9.0,
                y1: y + 6.0,
            });
        }
        words
    }

    #[test]
    #[rustfmt::skip]
    fn a_datasheet_keeps_its_merged_limits_header_units_and_footnotes() {
        let t = table(&datasheet());
        let g = grid(&t);
        let want = gold(
            &["Symbol", "Conditions", "Min", "Typ", "Max", "Unit"],
            &[
                ("Supply voltage", &["VDD", "", "2.7", "3.3", "3.6", "V"]),
                ("Quiescent current (1)", &["IQ", "No load", "", "45", "60", "µA"]),
                ("Shutdown current", &["ISD", "EN = 0 V", "", "0.1", "1 (2)", "µA"]),
                ("Output voltage accuracy", &["", "IOUT = 1 mA", "-2", "", "+2", "%"]),
                ("Dropout voltage", &["VDO", "IOUT = 150 mA", "", "120", "200", "mV"]),
            ],
        );
        assert_eq!(triples(&t), want);
        let texts = |row: &[Cell]| row.iter().map(|c| (c.text.clone(), c.span)).collect::<Vec<_>>();
        let cell = |t: &str, span| (t.to_string(), span);
        assert_eq!(
            texts(&g.header[0]),
            [cell("Parameter", 1), cell("Symbol", 1), cell("Conditions", 1), cell("Limits", 3), cell("Unit", 1)]
        );
        assert_eq!(g.caption[0], "Table 5. Electrical Characteristics");
        assert_eq!(g.notes, ["(1) Guaranteed by design; not tested in production.", "(2) At TA = 85 °C."]);
        let md = t.markdown();
        assert!(md.contains("| Parameter | Symbol | Conditions | Limits ||| Unit |\n|  |  |  | Min | Typ | Max |  |\n|---|---|---|---|---|---|---|\n| Supply voltage | VDD |  | 2.7 | 3.3 | 3.6 | V |"), "{md}");
        assert!(md.ends_with("|\n\n(1) Guaranteed by design; not tested in production.\n(2) At TA = 85 °C."), "{md}");
    }

    #[test]
    #[rustfmt::skip]
    fn a_min_column_most_rows_leave_blank_keeps_each_value_under_its_header() {
        // An adjustable regulator's table: the text layer drops a blank MIN, which shifts TYP
        // and MAX one column left (both of today's paths, on the Mac); boxes keep x.
        let t = table(&page(&[
            (40.0, &[(40.0, "PARAMETER"), (150.0, "TEST CONDITIONS"), (330.0, "MIN"), (370.0, "TYP"), (410.0, "MAX"), (450.0, "UNIT")]),
            (58.0, &[(40.0, "Line regulation"), (150.0, "3 V ≤ VI − VO ≤ 40 V"), (370.0, "0.01"), (410.0, "0.04"), (450.0, "%/V")]),
            (72.0, &[(40.0, "Load regulation"), (150.0, "IO = 10 mA to 1.5 A"), (370.0, "0.1"), (410.0, "0.5"), (450.0, "%")]),
            (86.0, &[(40.0, "Thermal regulation"), (150.0, "20-ms pulse"), (370.0, "0.03"), (410.0, "0.07"), (450.0, "%/W")]),
            (100.0, &[(40.0, "Adjustment pin current"), (370.0, "50"), (410.0, "100"), (450.0, "µA")]),
            (114.0, &[(40.0, "Reference voltage"), (150.0, "IO = 10 mA to 1.5 A"), (330.0, "1.2"), (370.0, "1.25"), (410.0, "1.3"), (450.0, "V")]),
            (128.0, &[(40.0, "Temperature stability"), (150.0, "TJ = 0 °C to 125 °C"), (370.0, "1"), (450.0, "%")]),
            (142.0, &[(40.0, "Minimum load current"), (150.0, "VI − VO = 40 V"), (370.0, "3.5"), (410.0, "10"), (450.0, "mA")]),
            (156.0, &[(40.0, "Ripple rejection"), (150.0, "VO = 10 V, f = 120 Hz"), (370.0, "65"), (450.0, "dB")]),
            (170.0, &[(40.0, "RMS output noise"), (150.0, "f = 10 Hz to 10 kHz"), (370.0, "0.003"), (450.0, "%")]),
        ]));
        let want = gold(
            &["TEST CONDITIONS", "MIN", "TYP", "MAX", "UNIT"],
            &[
                ("Line regulation", &["3 V ≤ VI − VO ≤ 40 V", "", "0.01", "0.04", "%/V"]),
                ("Load regulation", &["IO = 10 mA to 1.5 A", "", "0.1", "0.5", "%"]),
                ("Thermal regulation", &["20-ms pulse", "", "0.03", "0.07", "%/W"]),
                ("Adjustment pin current", &["", "", "50", "100", "µA"]),
                ("Reference voltage", &["IO = 10 mA to 1.5 A", "1.2", "1.25", "1.3", "V"]),
                ("Temperature stability", &["TJ = 0 °C to 125 °C", "", "1", "", "%"]),
                ("Minimum load current", &["VI − VO = 40 V", "", "3.5", "10", "mA"]),
                ("Ripple rejection", &["VO = 10 V, f = 120 Hz", "", "65", "", "dB"]),
                ("RMS output noise", &["f = 10 Hz to 10 kHz", "", "0.003", "", "%"]),
            ],
        );
        assert_eq!(triples(&t), want);
        // One MIN in ten rows is too little ink for a dense column: the sparse one holds it.
        assert_eq!(grid(&t).body[4][2], "1.2");
    }

    fn revenue_page(caption: &str, rows: &[(&str, &str, &str)]) -> Vec<Word> {
        let mut layout: Vec<(f64, Vec<(f64, &str)>)> = vec![
            (40.0, vec![(50.0, caption)]),
            (
                60.0,
                vec![(50.0, "Region"), r(300.0, "2023"), r(380.0, "2022")],
            ),
        ];
        for (i, &(region, a, b)) in rows.iter().enumerate() {
            layout.push((
                78.0 + 14.0 * i as f64,
                vec![(50.0, region), r(300.0, a), r(380.0, b)],
            ));
        }
        let rows: Vec<(f64, &[(f64, &str)])> =
            layout.iter().map(|(y, c)| (*y, c.as_slice())).collect();
        page(&rows)
    }

    #[test]
    #[rustfmt::skip]
    fn a_table_that_continues_on_the_next_page_is_joined_once() {
        let first = revenue_page(
            "Table 3. Revenue by region (in millions)",
            &[("Americas", "1,204", "1,118"), ("Europe", "830", "792"), ("Japan", "301", "288")],
        );
        let next = revenue_page(
            "Table 3. Revenue by region (continued)",
            &[("Greater China", "512", "547"), ("Rest of Asia", "199", "176"), ("Total", "3,046", "2,921")],
        );
        let joined = join(vec![(1, table(&first)), (2, table(&next))]);
        assert_eq!(joined.len(), 1, "{joined:#?}");
        let want = gold(
            &["2023", "2022"],
            &[
                ("Americas", &["1,204", "1,118"]),
                ("Europe", &["830", "792"]),
                ("Japan", &["301", "288"]),
                ("Greater China", &["512", "547"]),
                ("Rest of Asia", &["199", "176"]),
                ("Total", &["3,046", "2,921"]),
            ],
        );
        assert_eq!(triples(&joined[0]), want);
        assert_eq!(grid(&joined[0]).header.len(), 1);
        // A new caption starts a new table, whatever its columns.
        let other = revenue_page("Table 4. Headcount by region", &[("Americas", "410", "388"), ("Europe", "120", "97")]);
        assert_eq!(join(vec![(1, table(&first)), (2, table(&other))]).len(), 2);
        // Only a page break joins: the same rows a page further on, or on the same page, are
        // another table.
        assert_eq!(join(vec![(1, table(&first)), (3, table(&next))]).len(), 2);
    }

    /// Docling and the caption regions can find several tables on one page: one with no caption
    /// and no header under another is not its continuation (#117 review).
    #[test]
    #[rustfmt::skip]
    fn two_tables_on_one_page_are_not_joined() {
        let mut words = set(40.0, 40.0, 9.0, "Table 1. Yield.");
        words.extend(page(&[
            (56.0, &[(40.0, "Dose"), (160.0, "Yield"), (240.0, "Protein")]),
            (70.0, &[(40.0, "N0"), (160.0, "3.9"), (240.0, "10.4")]),
            (84.0, &[(40.0, "N60"), (160.0, "5.4"), (240.0, "11.2")]),
        ]));
        let soil = page(&[
            (40.0, &[(40.0, "North"), (160.0, "6.1"), (240.0, "1.9")]),
            (54.0, &[(40.0, "South"), (160.0, "7.0"), (240.0, "1.4")]),
        ]);
        let (yield_, soil) = (table(&regions(&words)[0]), table(&soil));
        assert!(grid(&soil).caption.is_empty() && grid(&soil).header.is_empty());
        let joined = join(vec![(4, yield_.clone()), (4, soil.clone())]);
        assert_eq!(joined.len(), 2, "{joined:#?}");
        assert_eq!(grid(&joined[0]).body.len(), 2);
        // The same table on the next page is its continuation.
        assert_eq!(join(vec![(4, yield_), (5, soil)]).len(), 1);
    }

    #[test]
    #[rustfmt::skip]
    fn a_misaligned_table_is_layout_uncertain_with_its_lines_in_reading_order() {
        let t = table(&page(&[
            (40.0, &[(40.0, "Item"), (150.0, "Qty"), (220.0, "Price")]),
            (54.0, &[(40.0, "Widget, large"), (170.0, "12"), (240.0, "4.50")]),
            (68.0, &[(40.0, "Bolt"), (100.0, "300"), (160.0, "0.05")]),
            (82.0, &[(40.0, "Gasket set for pumps"), (160.0, "7"), (200.0, "18.00")]),
        ]));
        let lines = ["Item Qty Price", "Widget, large 12 4.50", "Bolt 300 0.05", "Gasket set for pumps 7 18.00"];
        assert_eq!(t, Table::Uncertain(lines.map(String::from).into()));
        assert_eq!(t.markdown(), format!("{UNCERTAIN}\n{}", lines.join("\n")));
    }

    /// `pdftotext -bbox-layout` (poppler 24.02) on a datasheet table made with ReportLab, a
    /// raised "(1)" after "Supply current"; the head and the flow, block and line elements left
    /// out, as the parser reads only words.
    const POPPLER: &str = r#"<body>
<doc>
  <page width="400.000000" height="220.000000">
          <word xMin="20.000000" yMin="13.538000" xMax="42.509000" yMax="21.863000">Table</word>
          <word xMin="45.011000" yMin="13.538000" xMax="52.517000" yMax="21.863000">2.</word>
          <word xMin="55.019000" yMin="13.538000" xMax="91.523000" yMax="21.863000">Electrical</word>
          <word xMin="94.025000" yMin="13.538000" xMax="151.535000" yMax="21.863000">characteristics</word>
          <word xMin="20.000000" yMin="37.538000" xMax="62.012000" yMax="45.863000">Parameter</word>
          <word xMin="120.000000" yMin="37.538000" xMax="150.006000" yMax="45.863000">Symbol</word>
          <word xMin="212.000000" yMin="37.538000" xMax="235.499000" yMax="45.863000">Limits</word>
          <word xMin="300.000000" yMin="37.538000" xMax="316.002000" yMax="45.863000">Unit</word>
          <word xMin="170.000000" yMin="51.538000" xMax="184.499000" yMax="59.863000">Min</word>
          <word xMin="215.000000" yMin="51.538000" xMax="230.003000" yMax="59.863000">Typ</word>
          <word xMin="260.000000" yMin="51.538000" xMax="277.001000" yMax="59.863000">Max</word>
          <word xMin="170.000000" yMin="69.538000" xMax="182.510000" yMax="77.863000">2.7</word>
          <word xMin="20.000000" yMin="69.538000" xMax="47.513000" yMax="77.863000">Supply</word>
          <word xMin="50.015000" yMin="69.538000" xMax="79.031000" yMax="77.863000">voltage</word>
          <word xMin="120.000000" yMin="69.538000" xMax="138.999000" yMax="77.863000">VDD</word>
          <word xMin="215.000000" yMin="69.538000" xMax="227.510000" yMax="77.863000">3.3</word>
          <word xMin="260.000000" yMin="69.538000" xMax="272.510000" yMax="77.863000">3.6</word>
          <word xMin="300.000000" yMin="69.538000" xMax="306.003000" yMax="77.863000">V</word>
          <word xMin="20.000000" yMin="83.538000" xMax="47.513000" yMax="91.863000">Supply</word>
          <word xMin="50.015000" yMin="83.538000" xMax="78.023000" yMax="91.863000">current</word>
          <word xMin="83.500000" yMin="82.692000" xMax="90.832000" yMax="88.242000">(1)</word>
          <word xMin="120.000000" yMin="83.538000" xMax="135.498000" yMax="91.863000">IDD</word>
          <word xMin="215.000000" yMin="83.538000" xMax="225.008000" yMax="91.863000">45</word>
          <word xMin="260.000000" yMin="83.538000" xMax="270.008000" yMax="91.863000">60</word>
          <word xMin="300.000000" yMin="83.538000" xMax="311.007000" yMax="91.863000">µA</word>
          <word xMin="20.000000" yMin="97.538000" xMax="60.023000" yMax="105.863000">Shutdown</word>
          <word xMin="62.525000" yMin="97.538000" xMax="90.533000" yMax="105.863000">current</word>
          <word xMin="120.000000" yMin="97.538000" xMax="135.003000" yMax="105.863000">ISD</word>
          <word xMin="215.000000" yMin="97.538000" xMax="227.510000" yMax="105.863000">0.1</word>
          <word xMin="260.000000" yMin="97.538000" xMax="265.004000" yMax="105.863000">1</word>
          <word xMin="300.000000" yMin="97.538000" xMax="311.007000" yMax="105.863000">µA</word>
          <word xMin="20.000000" yMin="117.538000" xMax="30.998000" yMax="125.863000">(1)</word>
          <word xMin="33.500000" yMin="117.538000" xMax="45.002000" yMax="125.863000">No</word>
          <word xMin="47.504000" yMin="117.538000" xMax="67.016000" yMax="125.863000">load,</word>
          <word xMin="69.518000" yMin="117.538000" xMax="88.517000" yMax="125.863000">VDD</word>
          <word xMin="91.019000" yMin="117.538000" xMax="96.275000" yMax="125.863000">=</word>
          <word xMin="98.777000" yMin="117.538000" xMax="111.287000" yMax="125.863000">3.3</word>
          <word xMin="113.789000" yMin="117.538000" xMax="119.792000" yMax="125.863000">V</word>
          <word xMin="122.294000" yMin="117.538000" xMax="128.297000" yMax="125.863000">&amp;</word>
          <word xMin="130.799000" yMin="117.538000" xMax="142.301000" yMax="125.863000">TA</word>
          <word xMin="144.803000" yMin="117.538000" xMax="150.059000" yMax="125.863000">=</word>
          <word xMin="152.561000" yMin="117.538000" xMax="162.569000" yMax="125.863000">25</word>
          <word xMin="165.071000" yMin="117.538000" xMax="177.671000" yMax="125.863000">°C.</word>
  </page>
</doc>
</body>"#;

    #[test]
    fn poppler_word_boxes_parse_and_make_their_table() {
        let words = bbox_words(POPPLER).unwrap();
        assert_eq!(words.len(), 43);
        assert_eq!(
            words[38],
            Word {
                text: "&".into(),
                x0: 122.294,
                y0: 117.538,
                x1: 128.297,
                y1: 125.863
            }
        );
        let t = table(&words);
        let want = gold(
            &["Symbol", "Min", "Typ", "Max", "Unit"],
            &[
                ("Supply voltage", &["VDD", "2.7", "3.3", "3.6", "V"]),
                ("Supply current (1)", &["IDD", "", "45", "60", "µA"]),
                ("Shutdown current", &["ISD", "", "0.1", "1", "µA"]),
            ],
        );
        assert_eq!(triples(&t), want);
        assert_eq!(
            grid(&t).header[0][2],
            Cell {
                text: "Limits".into(),
                span: 3
            }
        );
        assert_eq!(grid(&t).notes, ["(1) No load, VDD = 3.3 V & TA = 25 °C."]);
        // Poppler's own escapes, as it printed them, and an escaped escape.
        let escaped = bbox_words(
            r#"<word xMin="20.000000" yMin="43.538000" xMax="35.516000" yMax="51.863000">&lt;a&gt;</word>
          <word xMin="38.018000" yMin="43.538000" xMax="49.412000" yMax="51.863000">&quot;b&quot;</word>
          <word xMin="51.914000" yMin="43.538000" xMax="59.852000" yMax="51.863000">&apos;c&apos;</word>
          <word xMin="62.354000" yMin="43.538000" xMax="80.357000" yMax="51.863000">&amp;lt;</word>"#,
        )
        .unwrap();
        let texts: Vec<&str> = escaped.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["<a>", "\"b\"", "'c'", "&lt;"]);
    }

    /// VISION's words of an adjustable regulator's electrical characteristics, as it prints them:
    /// a 612-point page, its MIN, TYP and MAX headers at x 478 to 548 as on LM317's, each value
    /// centered under its header, and MIN left blank in most rows.
    // ponytail: written in the script's format, as no Mac is here; replace it with the words the
    // Mac records on LM317's electrical-characteristics page.
    const VISION_WORDS: &str = "41.53\t91.78\t53.56\t100.72\t6.5\n\
                                54.82\t91.62\t87.94\t100.87\tElectrical\n\
                                89.29\t92.05\t141.79\t100.46\tCharacteristics\n\
                                41.72\t110.36\t91.66\t118.31\tPARAMETER\n\
                                209.66\t110.18\t231.72\t118.53\tTEST\n\
                                233.25\t110.24\t281.21\t118.91\tCONDITIONS\n\
                                477.81\t109.78\t492.95\t118.72\tMIN\n\
                                502.27\t109.62\t519.29\t118.87\tTYP\n\
                                530.35\t110.05\t548.42\t118.46\tMAX\n\
                                565.60\t110.36\t584.42\t118.31\tUNIT\n\
                                41.66\t124.18\t57.81\t132.53\tLine\n\
                                59.34\t124.24\t93.47\t132.91\tregulation\n\
                                209.53\t123.78\t218.00\t132.72\tVI\n\
                                219.26\t123.62\t224.95\t132.87\t−\n\
                                226.30\t124.05\t237.71\t132.46\tVO\n\
                                239.30\t124.36\t244.55\t132.31\t=\n\
                                246.13\t124.18\t251.30\t132.53\t3\n\
                                252.82\t124.24\t258.98\t132.91\tV\n\
                                260.23\t123.78\t267.70\t132.72\tto\n\
                                268.96\t123.62\t278.87\t132.87\t40\n\
                                280.22\t124.05\t286.30\t132.46\tV\n\
                                502.74\t124.36\t518.89\t132.31\t0.01\n\
                                531.28\t124.18\t547.56\t132.53\t0.04\n\
                                567.34\t124.24\t582.84\t132.91\t%/V\n\
                                41.53\t137.78\t95.79\t146.72\tADJUSTMENT\n\
                                97.05\t137.62\t108.16\t146.87\tpin\n\
                                109.51\t138.05\t134.09\t146.46\tcurrent\n\
                                506.07\t138.36\t515.55\t146.31\t50\n\
                                532.39\t138.18\t546.45\t146.53\t100\n\
                                569.79\t138.24\t580.40\t146.91\tµA\n\
                                41.53\t151.78\t77.54\t160.72\tReference\n\
                                78.79\t151.62\t104.79\t160.87\tvoltage\n\
                                209.62\t152.05\t217.91\t160.46\tIO\n\
                                219.50\t152.36\t224.76\t160.31\t=\n\
                                226.34\t152.18\t235.95\t160.53\t10\n\
                                237.48\t152.24\t250.04\t160.91\tmA\n\
                                251.29\t151.78\t258.76\t160.72\tto\n\
                                260.02\t151.62\t272.15\t160.87\t1.5\n\
                                273.50\t152.05\t279.58\t160.46\tA\n\
                                479.56\t152.36\t491.26\t160.31\t1.2\n\
                                502.68\t152.18\t518.96\t160.53\t1.25\n\
                                533.52\t152.24\t545.46\t160.91\t1.3\n\
                                571.86\t151.78\t578.11\t160.72\tV\n\
                                41.47\t165.62\t86.39\t174.87\tTemperature\n\
                                87.74\t166.05\t115.24\t174.46\tstability\n\
                                209.72\t166.36\t219.64\t174.31\tTJ\n\
                                221.22\t166.18\t226.61\t174.53\t=\n\
                                228.14\t166.24\t241.94\t174.91\t0°C\n\
                                243.19\t165.78\t250.66\t174.72\tto\n\
                                251.92\t165.62\t274.82\t174.87\t125°C\n\
                                504.86\t166.05\t516.71\t174.46\t0.7\n\
                                565.83\t166.36\t584.20\t174.31\t%VO\n\
                                41.66\t180.18\t73.71\t188.53\tMinimum\n\
                                75.24\t180.24\t90.32\t188.91\tload\n\
                                91.57\t179.78\t116.32\t188.72\tcurrent\n\
                                209.47\t179.62\t218.05\t188.87\tVI\n\
                                219.40\t180.05\t224.81\t188.46\t−\n\
                                226.40\t180.36\t237.66\t188.31\tVO\n\
                                239.24\t180.18\t244.62\t188.53\t=\n\
                                246.15\t180.24\t255.87\t188.91\t40\n\
                                257.12\t179.78\t263.37\t188.72\tV\n\
                                504.71\t179.62\t516.85\t188.87\t3.5\n\
                                534.57\t180.05\t544.20\t188.46\t10\n\
                                568.85\t180.36\t581.17\t188.31\tmA\n\
                                41.66\t194.18\t76.10\t202.53\tMaximum\n\
                                77.62\t194.24\t99.89\t202.91\toutput\n\
                                101.13\t193.78\t125.89\t202.72\tcurrent\n\
                                209.47\t193.62\t218.05\t202.87\tVI\n\
                                219.40\t194.05\t224.81\t202.46\t−\n\
                                226.40\t194.36\t237.66\t202.31\tVO\n\
                                239.24\t194.18\t244.34\t202.53\t≤\n\
                                245.87\t194.24\t255.59\t202.91\t15\n\
                                256.84\t193.78\t263.09\t202.72\tV\n\
                                479.31\t193.62\t491.45\t202.87\t1.5\n\
                                504.86\t194.05\t516.71\t202.46\t2.2\n\
                                572.05\t194.36\t577.97\t202.31\tA\n";

    #[test]
    #[rustfmt::skip]
    fn vision_words_put_a_sparse_min_column_and_its_neighbours_under_their_headers() {
        let words = boxes(VISION_WORDS).unwrap();
        assert_eq!(words.len(), 76);
        let t = table(&words);
        let want = gold(
            &["TEST CONDITIONS", "MIN", "TYP", "MAX", "UNIT"],
            &[
                ("Line regulation", &["VI − VO = 3 V to 40 V", "", "0.01", "0.04", "%/V"]),
                ("ADJUSTMENT pin current", &["", "", "50", "100", "µA"]),
                ("Reference voltage", &["IO = 10 mA to 1.5 A", "1.2", "1.25", "1.3", "V"]),
                ("Temperature stability", &["TJ = 0°C to 125°C", "", "0.7", "", "%VO"]),
                ("Minimum load current", &["VI − VO = 40 V", "", "3.5", "10", "mA"]),
                ("Maximum output current", &["VI − VO ≤ 15 V", "1.5", "2.2", "", "A"]),
            ],
        );
        assert_eq!(triples(&t), want);
        assert_eq!(grid(&t).caption, ["6.5 Electrical Characteristics"]);
    }

    #[test]
    fn word_boxes_parse_and_bad_boxes_are_errors() {
        // In the shape VISION prints: a turned page's words come out in the turned frame.
        let words =
            boxes("72.00\t90.25\t101.40\t99.75\tRevenue\n\n310.10\t90.25\t340.00\t99.75\t96,773\n")
                .unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(
            (words[1].text.as_str(), words[1].x0, words[1].y1),
            ("96,773", 310.1, 99.75)
        );
        assert_eq!(boxes(&tsv(&words)).unwrap(), words);
        assert!(boxes("72\t90\t60\t99\tbackwards").is_err());
        assert!(boxes("72\t90\tNaN\t99\tx").is_err());
        assert!(boxes("72 90 101 99 Revenue").is_err());
    }

    #[test]
    fn years_name_columns_and_amounts_count() {
        assert!(!counts("2023") && !counts("Q1") && !counts("FY2023") && !counts("—"));
        assert!(counts("$ 96,773") && counts("(34)") && counts("-2") && counts("December 31,"));
    }

    /// `text` set from `x` at the top `y` in a font `size` points high, 5/9 of that a character.
    fn set(y: f64, x: f64, size: f64, text: &str) -> Vec<Word> {
        let (char_w, space) = (size * 5.0 / 9.0, size * 2.5 / 9.0);
        let mut x = x;
        (text.split(' '))
            .map(|w| {
                let x0 = x;
                x += char_w * w.chars().count() as f64;
                let word = Word {
                    text: w.into(),
                    x0,
                    y0: y,
                    x1: x,
                    y1: y + size,
                };
                x += space;
                word
            })
            .collect()
    }

    /// A results page as journals set it: running text, a table under its caption, its
    /// footnote in a smaller font, then running text again.
    #[rustfmt::skip]
    fn journal_page() -> Vec<Word> {
        let prose = "seeds treated for ten minutes at both field strengths germinated faster than the control";
        let mut words = Vec::new();
        for (i, y) in [40.0, 52.0, 64.0].into_iter().enumerate() {
            words.extend(set(y, 40.0, 9.0, &format!("{prose} {i}")));
        }
        words.extend(set(84.0, 40.0, 9.0, "Table 1. Effect of magnetic seed stimulation on germination."));
        words.extend(page(&[
            (100.0, &[(40.0, "Field"), (110.0, "Time"), (170.0, "MGT (days)"), (280.0, "FG (%)")]),
            (114.0, &[(40.0, "50 mT"), (110.0, "5"), (170.0, "9.3 ± 0.75 a"), (280.0, "70 ± 2.88 b")]),
            (128.0, &[(110.0, "10"), (170.0, "8.75 ± 0.43 a"), (280.0, "67 ± 1.73 b")]),
            (142.0, &[(40.0, "100 mT"), (110.0, "5"), (170.0, "6.45 ± 0.25 b"), (280.0, "76 ± 3.46 ab")]),
            // A row label set over the two label columns.
            (156.0, &[(60.0, "Control"), (170.0, "9.46 ± 0.26"), (280.0, "63 ± 1.15")]),
        ]));
        words.extend(set(172.0, 40.0, 7.0, "Means not sharing a letter in a column differ at p ≤ 0.05; ± SE, n = 4."));
        for (i, y) in [192.0, 204.0].into_iter().enumerate() {
            words.extend(set(y, 40.0, 9.0, &format!("{prose} {i}")));
        }
        words
    }

    #[test]
    #[rustfmt::skip]
    fn a_journal_table_is_read_apart_from_the_running_text_around_it() {
        let words = journal_page();
        let regions = regions(&words);
        assert_eq!(regions.len(), 1);
        let t = table(&regions[0]);
        let g = grid(&t);
        assert_eq!(g.caption, ["Table 1. Effect of magnetic seed stimulation on germination."]);
        assert_eq!(g.notes.len(), 1);
        assert!(g.notes[0].starts_with("Means not sharing"));
        assert!(!t.markdown().contains("germinated faster"));
        let want = gold(
            &["Time", "MGT (days)", "FG (%)"],
            &[
                ("50 mT", &["5", "9.3 ± 0.75 a", "70 ± 2.88 b"]),
                ("", &["10", "8.75 ± 0.43 a", "67 ± 1.73 b"]),
                ("100 mT", &["5", "6.45 ± 0.25 b", "76 ± 3.46 ab"]),
                ("Control", &["", "9.46 ± 0.26", "63 ± 1.15"]),
            ],
        );
        assert_eq!(triples(&t), want);
    }

    #[test]
    #[rustfmt::skip]
    fn a_table_in_one_column_of_two_leaves_the_other_out() {
        let left = "the plots were sown in late April on silt loam soil";
        let right = "yield rose with the dose in both years of the trial here";
        let mut words = Vec::new();
        for i in 0..6 {
            let y = 40.0 + 12.0 * i as f64;
            words.extend(set(y, 40.0, 9.0, left));
            words.extend(set(y, 330.0, 9.0, right));
        }
        words.extend(set(120.0, 40.0, 9.0, "Table 2. Soil at the site."));
        words.extend(page(&[
            (136.0, &[(40.0, "Depth"), (120.0, "pH"), (180.0, "SOC (%)")]),
            (150.0, &[(40.0, "0-15 cm"), (120.0, "6.8"), (180.0, "1.92")]),
            (164.0, &[(40.0, "15-30 cm"), (120.0, "7.1"), (180.0, "−0.15")]),
        ]));
        for i in 6..14 {
            words.extend(set(40.0 + 12.0 * i as f64, 330.0, 9.0, right));
        }
        let regions = regions(&words);
        assert_eq!(regions.len(), 1);
        assert!(regions[0].iter().all(|w| w.x1 < 300.0), "the right column stays out");
        let t = table(&regions[0]);
        let want = gold(
            &["pH", "SOC (%)"],
            &[("0-15 cm", &["6.8", "1.92"]), ("15-30 cm", &["7.1", "−0.15"])],
        );
        assert_eq!(triples(&t), want);
    }

    #[test]
    #[rustfmt::skip]
    fn a_caption_under_its_table_reads_the_rows_above_it() {
        let prose = "the grain yield of both cultivars rose with each added dose of nitrogen";
        let mut words = set(40.0, 40.0, 9.0, prose);
        words.extend(page(&[
            (70.0, &[(40.0, "Cultivar"), (160.0, "C"), (240.0, "AMF")]),
            (84.0, &[(40.0, "MAVKA"), (160.0, "75.00 a ± 5.18"), (240.0, "81.67 a ± 4.41")]),
            (98.0, &[(40.0, "MERLIN"), (160.0, "50.00 a ± 5.93"), (240.0, "51.67 a ± 7.39")]),
        ]));
        words.extend(set(116.0, 40.0, 8.0, "Table 3. Seed germination (%), ± standard deviation, n = 4."));
        words.extend(set(144.0, 40.0, 9.0, prose));
        let regions = regions(&words);
        assert_eq!(regions.len(), 1);
        let t = table(&regions[0]);
        let g = grid(&t);
        assert_eq!(g.caption, ["Table 3. Seed germination (%), ± standard deviation, n = 4."]);
        let want = gold(
            &["C", "AMF"],
            &[("MAVKA", &["75.00 a ± 5.18", "81.67 a ± 4.41"]), ("MERLIN", &["50.00 a ± 5.93", "51.67 a ± 7.39"])],
        );
        assert_eq!(triples(&t), want);
    }

    #[test]
    fn a_page_with_no_table_caption_is_one_table_and_a_sentence_is_no_caption() {
        let words = income_statement();
        assert_eq!(regions(&words), vec![words.clone()]);
        let mut text = set(
            40.0,
            40.0,
            9.0,
            "Table 2 shows that yield rose with the dose in every year",
        );
        text.extend(set(
            52.0,
            40.0,
            9.0,
            "of the trial, and the rise was largest on the sandy plots",
        ));
        assert_eq!(regions(&text), vec![text.clone()]);
    }

    #[test]
    fn a_caption_beside_its_table_stays_lines_of_its_own() {
        // Poppler's boxes are taller than the line pitch: 12.8 high, 10 apart.
        let line = |y: f64, text: &str| {
            let mut w = set(y, 40.0, 9.0, text);
            w.iter_mut().for_each(|w| w.y1 = w.y0 + 12.8);
            w
        };
        let words: Vec<Word> = [
            (0.0, "Table 1 Weather data at the"),
            (10.0, "experimental station during"),
            (20.0, "course of experimentation"),
        ]
        .iter()
        .flat_map(|&(y, t)| line(y, t))
        .collect();
        assert_eq!(lines(&words).len(), 3);
    }

    /// Two columns of running text at `x` 40 and 330, one line every 12 points from `from` to
    /// before `to`.
    fn two_columns(from: f64, to: f64) -> Vec<Word> {
        let left = "the plots were sown in late April on silt loam soil";
        let right = "yield rose with the dose in both years of the trial here";
        let mut words = Vec::new();
        let mut y = from;
        while y < to {
            words.extend(set(y, 40.0, 9.0, left));
            words.extend(set(y, 330.0, 9.0, right));
            y += 12.0;
        }
        words
    }

    #[test]
    #[rustfmt::skip]
    fn a_table_across_both_columns_keeps_all_of_its_columns() {
        let mut words = two_columns(40.0, 100.0);
        words.extend(set(104.0, 40.0, 9.0, "Table 1. Soil and crop at the two sites."));
        words.extend(page(&[
            (120.0, &[(40.0, "Site"), (110.0, "pH"), (180.0, "SOC"), (250.0, "N"), (340.0, "Yield"), (420.0, "Protein"), (500.0, "Oil")]),
            (134.0, &[(40.0, "A"), (110.0, "6.1"), (180.0, "1.92"), (250.0, "0.18"), (340.0, "4.11"), (420.0, "12.3"), (500.0, "41.2")]),
            (148.0, &[(40.0, "B"), (110.0, "7.0"), (180.0, "1.40"), (250.0, "0.12"), (340.0, "3.87"), (420.0, "11.9"), (500.0, "40.5")]),
        ]));
        words.extend(two_columns(170.0, 250.0));
        let regions = regions(&words);
        assert_eq!(regions.len(), 1);
        let t = table(&regions[0]);
        assert_eq!(grid(&t).caption, ["Table 1. Soil and crop at the two sites."]);
        let want = gold(
            &["pH", "SOC", "N", "Yield", "Protein", "Oil"],
            &[("A", &["6.1", "1.92", "0.18", "4.11", "12.3", "41.2"]), ("B", &["7.0", "1.40", "0.12", "3.87", "11.9", "40.5"])],
        );
        assert_eq!(triples(&t), want);
        assert!(!t.markdown().contains("yield rose"), "the running text stays out");
    }

    #[test]
    #[rustfmt::skip]
    fn a_table_of_words_across_both_columns_is_no_running_text() {
        let mut words = two_columns(40.0, 100.0);
        words.extend(set(104.0, 40.0, 9.0, "Table 1. Effects of magnetic fields on seedlings."));
        words.extend(page(&[
            (120.0, &[(40.0, "Species"), (130.0, "Dose"), (250.0, "Effects described"), (420.0, "Reference")]),
            (134.0, &[(40.0, "Zea mays"), (130.0, "100 mT"), (250.0, "Improved seedling growth"), (420.0, "Anand et al., 2012")]),
            (148.0, &[(250.0, "and leaf water status"), (420.0, "Rajendra et al., 2005")]),
            (162.0, &[(40.0, "Vicia faba"), (130.0, "0.1 mT"), (250.0, "Improved seedling growth"), (420.0, "Podlesny et al., 2004")]),
        ]));
        words.extend(two_columns(184.0, 250.0));
        let regions = regions(&words);
        assert_eq!(regions.len(), 1);
        let t = table(&regions[0]);
        let g = grid(&t);
        assert_eq!(g.body.len(), 3, "{}", t.markdown());
        assert_eq!(g.body[1], ["", "", "and leaf water status", "Rajendra et al., 2005"]);
        assert_eq!(g.body[2], ["Vicia faba", "0.1 mT", "Improved seedling growth", "Podlesny et al., 2004"]);
    }

    #[test]
    #[rustfmt::skip]
    fn captions_under_two_tables_each_name_their_own() {
        let prose = "the grain yield of both cultivars rose with each added dose of nitrogen";
        let mut words = set(40.0, 40.0, 9.0, prose);
        words.extend(page(&[
            (60.0, &[(40.0, "Cultivar"), (160.0, "Early"), (240.0, "Late")]),
            (74.0, &[(40.0, "MAVKA"), (160.0, "41.0"), (240.0, "75.0")]),
            (88.0, &[(40.0, "MERLIN"), (160.0, "32.5"), (240.0, "50.0")]),
        ]));
        words.extend(set(104.0, 40.0, 8.0, "Table 1. Germination of two cultivars."));
        words.extend(page(&[
            (126.0, &[(40.0, "Site"), (160.0, "pH"), (240.0, "SOC")]),
            (140.0, &[(40.0, "North"), (160.0, "6.8"), (240.0, "1.92")]),
            (154.0, &[(40.0, "South"), (160.0, "7.1"), (240.0, "1.40")]),
        ]));
        words.extend(set(170.0, 40.0, 8.0, "Table 2. Soil at the two sites."));
        words.extend(set(196.0, 40.0, 9.0, prose));
        let regions = regions(&words);
        assert_eq!(regions.len(), 2);
        let (first, second) = (table(&regions[0]), table(&regions[1]));
        assert_eq!(grid(&first).caption, ["Table 1. Germination of two cultivars."]);
        assert_eq!(
            triples(&first),
            gold(&["Early", "Late"], &[("MAVKA", &["41.0", "75.0"]), ("MERLIN", &["32.5", "50.0"])])
        );
        assert_eq!(grid(&second).caption, ["Table 2. Soil at the two sites."]);
        assert_eq!(
            triples(&second),
            gold(&["pH", "SOC"], &[("North", &["6.8", "1.92"]), ("South", &["7.1", "1.40"])])
        );
    }

    #[test]
    #[rustfmt::skip]
    fn rows_a_caption_does_not_claim_are_read_and_join_the_table_before() {
        let rows = |top: f64, labels: &[&str]| -> Vec<Word> {
            let lines: Vec<(f64, Vec<(f64, &str)>)> = (labels.iter().enumerate())
                .map(|(i, &l)| (top + 14.0 * i as f64, vec![(40.0, l), (160.0, "6.8"), (240.0, "1.92")]))
                .collect();
            let lines: Vec<(f64, &[(f64, &str)])> = lines.iter().map(|(y, c)| (*y, c.as_slice())).collect();
            page(&lines)
        };
        let prose = "the grain yield of both cultivars rose with each added dose of nitrogen";
        // The page before ends in the first rows of Table 3.
        let mut before = set(40.0, 40.0, 9.0, "Table 3. Soil at the four sites.");
        before.extend(page(&[(56.0, &[(40.0, "Site"), (160.0, "pH"), (240.0, "SOC")])]));
        before.extend(rows(70.0, &["North", "South"]));
        // This page starts with its last rows, then running text and Table 4.
        let mut words = rows(40.0, &["East", "West", "Centre"]);
        words.extend(set(96.0, 40.0, 9.0, prose));
        words.extend(set(116.0, 40.0, 9.0, "Table 4. Yield of two cultivars."));
        words.extend(page(&[
            (132.0, &[(40.0, "Cultivar"), (160.0, "2019"), (240.0, "2020")]),
            (146.0, &[(40.0, "MAVKA"), (160.0, "4.1"), (240.0, "4.4")]),
        ]));
        let regions = regions(&words);
        assert_eq!(regions.len(), 2, "the rows no caption claims are a table of their own");
        let tables: Vec<(usize, Table)> = (super::regions(&before).iter().map(|r| (1, table(r))))
            .chain(regions.iter().map(|r| (2, table(r))))
            .collect();
        let joined = join(tables);
        assert_eq!(joined.len(), 2);
        let g = grid(&joined[0]);
        let labels: Vec<&str> = g.body.iter().map(|r| r[0].as_str()).collect();
        assert_eq!(labels, ["North", "South", "East", "West", "Centre"]);
        assert_eq!(grid(&joined[1]).caption, ["Table 4. Yield of two cultivars."]);
    }

    #[test]
    #[rustfmt::skip]
    fn a_value_set_close_to_a_long_label_goes_to_its_column() {
        // Values set flush right; "Manure and wheat straws" ends 5 points before its value, so
        // the two are one segment over the label and Yield columns.
        let words = page(&[
            (40.0, &[(40.0, "Treatment"), r(175.0, "Yield"), r(240.0, "Protein")]),
            (54.0, &[(40.0, "Control"), r(175.0, "3.92"), r(240.0, "10.1")]),
            (68.0, &[(40.0, "Straw"), r(175.0, "4.02"), r(240.0, "10.5")]),
            (82.0, &[(40.0, "Manure"), r(175.0, "4.07"), r(240.0, "10.6")]),
            (96.0, &[(40.0, "Compost"), r(175.0, "3.98"), r(240.0, "10.4")]),
            (110.0, &[(42.5, "Manure and wheat straws"), r(175.0, "4.11"), r(240.0, "10.8")]),
        ]);
        let t = table(&words);
        let Table::Rows(g) = &t else { panic!("{}", t.markdown()) };
        assert_eq!(g.body.last().unwrap(), &["Manure and wheat straws", "4.11", "10.8"]);
        // A label with a qualifier in brackets still spans the label columns.
        let words = page(&[
            (40.0, &[(40.0, "Field"), (110.0, "Time"), (170.0, "MGT"), (230.0, "FG")]),
            (54.0, &[(40.0, "50 mT"), (110.0, "5"), (170.0, "9.3"), (230.0, "70")]),
            (68.0, &[(40.0, "100 mT"), (110.0, "5"), (170.0, "6.4"), (230.0, "76")]),
            (82.0, &[(40.0, "150 mT"), (110.0, "5"), (170.0, "6.1"), (230.0, "78")]),
            (96.0, &[(40.0, "Control"), (110.0, "0"), (170.0, "9.5"), (230.0, "63")]),
            (110.0, &[(63.0, "LSD (0.05)"), (170.0, "0.8"), (230.0, "4")]),
        ]);
        let t = table(&words);
        let Table::Rows(g) = &t else { panic!("{}", t.markdown()) };
        assert_eq!(g.body.last().unwrap(), &["LSD (0.05)", "", "0.8", "4"], "{}", t.markdown());
    }

    #[test]
    fn a_label_keeps_its_own_numbers_and_gives_up_the_value_after_it() {
        let cols = [(40.0, 98.0), (110.0, 200.0)];
        let seg = |text: &str| segments(&set(40.0, 40.0, 9.0, text), CELL_GAP * 9.0).remove(0);
        let parts = |text: &str| split(&seg(text), &cols, 0, 1);
        assert_eq!(
            parts("N 75 +OICF 25 1,432.5"),
            Some([(0, 0, "N 75 +OICF 25".into()), (1, 1, "1,432.5".into())])
        );
        assert_eq!(
            parts("Cattle manure 3.92 ± 0.12 ab"),
            Some([
                (0, 0, "Cattle manure".into()),
                (1, 1, "3.92 ± 0.12 ab".into())
            ])
        );
        // A number in brackets, or one over the label column, is the label's.
        assert_eq!(parts("LSD (0.05)"), None);
        assert_eq!(parts("N 75 +OICF 25"), None);
    }

    #[test]
    #[rustfmt::skip]
    fn the_footnotes_end_the_body_and_a_page_number_under_them_is_no_row() {
        let mut words = page(&[
            (40.0, &[(40.0, "Treatment"), r(175.0, "Yield"), r(240.0, "Protein")]),
            (54.0, &[(40.0, "(a) Sand")]),
            (68.0, &[(40.0, "Control"), r(175.0, "3.92"), r(240.0, "10.1")]),
            (82.0, &[(40.0, "Straw"), r(175.0, "4.02"), r(240.0, "10.5")]),
            (96.0, &[(40.0, "(b) Loam")]),
            (110.0, &[(40.0, "Manure"), r(175.0, "4.07"), r(240.0, "10.6")]),
        ]);
        words.extend(set(128.0, 40.0, 9.0, "a Values are means of four plots."));
        words.extend(page(&[(148.0, &[r(240.0, "209")])]));
        let t = table(&words);
        let g = grid(&t);
        assert_eq!(g.body.len(), 5, "{}", t.markdown());
        assert_eq!(g.body[3], ["(b) Loam", "", ""]);
        assert_eq!(g.body.last().unwrap(), &["Manure", "4.07", "10.6"]);
        assert_eq!(g.notes, ["a Values are means of four plots.", "209"]);
    }

    #[test]
    #[rustfmt::skip]
    fn a_sentence_that_names_a_table_is_no_caption_of_the_next_one() {
        let mut words = set(40.0, 40.0, 9.0, "Table 2 shows that yield rose with the dose in every year");
        words.extend(set(52.0, 40.0, 9.0, "of the trial, and the rise was largest on the sandy plots."));
        words.extend(set(68.0, 40.0, 9.0, "Table 3. Soil at the site."));
        words.extend(page(&[
            (84.0, &[(40.0, "Depth"), (120.0, "pH"), (180.0, "SOC (%)")]),
            (98.0, &[(40.0, "0-15 cm"), (120.0, "6.8"), (180.0, "1.92")]),
        ]));
        let regions = regions(&words);
        assert_eq!(regions.len(), 1);
        assert_eq!(grid(&table(&regions[0])).caption, ["Table 3. Soil at the site."]);
    }

    #[test]
    fn a_page_of_caption_lines_is_one_table_read_at_once() {
        let words: Vec<Word> = (0..4000)
            .flat_map(|i| set(12.0 * f64::from(i), 40.0, 9.0, &format!("Table {i}. Soil.")))
            .collect();
        let started = std::time::Instant::now();
        assert_eq!(regions(&words), vec![words.clone()]);
        assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
    }
}
