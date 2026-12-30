//! A PDF's table cells, each with where it is and how two readers read it: Docling when it is
//! installed (`docling`), and a second reader, Indra's tiny models when they are installed
//! (`indra`; POTATR in their place with `LARCH_PDF_POTATR=1`, `potatr`), else Larch's own
//! (`table::table` on the page's word boxes). A value both read the same can be trusted more than
//! one only one reads, and one they read differently is for a person to check.
//!
//! On 52 open-access crop papers (28 Dec 2026), Docling's value was right 93.5% of the time.
//! With Indra second, it was right 98.0% where Indra read the same, on 35% of the answer key's
//! cells; Indra read otherwise on 3.6% of Docling's wrong cells and 7.0% of its right ones. With
//! Larch's own reader second: 98.1% on 19% of the cells, 2.3% and 9.1%. So `Second::Same` can be
//! trusted more, but neither reader finds Docling's mistakes: most are a table's rows or columns
//! read wrong, where the second reader has no single value or the same wrong one.
//! `Second::Differs` and `Second::Unread` are both a value only Docling vouches for.

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt, fs,
    path::Path,
    sync::{LazyLock, atomic::AtomicBool},
};

use regex::Regex;

use super::{
    docling, fixed, indra, potatr,
    table::{self, Grid, Table},
};
use crate::skills::read_papers;

/// Which reader found a table's rows and columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reader {
    /// Docling's table model.
    Docling,
    /// Larch's own, from the places of the words.
    Larch,
    /// Indra OCR's tiny models.
    Indra,
    /// POTATR (`potatr`), with `LARCH_PDF_POTATR=1`.
    Potatr,
}

/// Where a cell is: its page from 1, its table's place among the tables on that page from 0, and
/// its row and column in the table's body from 0. Shown as "p7.t0.r2.c1".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CellId {
    /// The page, from 1.
    pub page: usize,
    /// The table's place on its page, from 0.
    pub table: usize,
    /// The body row, from 0.
    pub row: usize,
    /// The column, from 0; column 0 holds the row labels.
    pub col: usize,
}

impl fmt::Display for CellId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "p{}.t{}.r{}.c{}",
            self.page, self.table, self.row, self.col
        )
    }
}

/// How Larch's own reader read a cell that Docling read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Second {
    /// The same text, up to spaces, the minus sign, thousands commas and trailing zeros.
    Same,
    /// Other text, as printed: the two readers disagree.
    Differs(String),
    /// The same text in the same place, but under another row label or other headers, as
    /// "row label / header / header": the two readers disagree on what the value is of. Most of
    /// Docling's mistakes are of this kind, a table's rows or headers read wrong.
    Elsewhere(String),
    /// No single value under that row label and those headers, or the table was read once, or
    /// the same text with a character no font maps (U+FFFD or private use), which the second
    /// reader read from the same text layer and so cannot vouch for: "1.23\u{fffd}" for "1.23*".
    Unread,
}

/// A body cell of a table, with its row label and column headers.
#[derive(Clone, Debug, PartialEq)]
pub struct PdfCell {
    /// Where it is.
    pub id: CellId,
    /// The row's label, from column 0, where a blank one takes the label above it, and from
    /// column 1 too when that names rows as well ("Shandaweel, Control").
    pub row_label: String,
    /// The headers over its column, top first, blank ones left out.
    pub header: Vec<String>,
    /// Its text as printed, never blank.
    pub text: String,
    /// How the second reader read it.
    pub second: Second,
}

/// A table of a PDF and its cells.
#[derive(Clone, Debug, PartialEq)]
pub struct PdfTable {
    /// Its page, from 1.
    pub page: usize,
    /// Its place among the tables on its page, from 0.
    pub index: usize,
    /// "Table 2" when its caption names it so, else blank.
    pub label: String,
    /// Which reader found its rows and columns.
    pub reader: Reader,
    /// Its caption, header, body and notes.
    pub grid: Grid,
    /// Its body cells from column 1 on that are not blank, row by row.
    pub cells: Vec<PdfCell>,
}

/// A PDF's tables, the symbol-font flags of its pages, and what was not read.
#[derive(Clone, Debug, PartialEq)]
pub struct PdfTables {
    /// The tables in page order.
    pub tables: Vec<PdfTable>,
    /// For each page from 0, the fonts that can turn ± and − into digits there
    /// (`read_papers::unmapped_fonts`): a value on such a page cannot be checked by its text.
    pub fonts: Vec<Vec<String>>,
    /// The reader each of Docling's cells was compared with: `Reader::Potatr` with
    /// `LARCH_PDF_POTATR=1` when it is installed and read the file, else `Reader::Indra` when it
    /// is, else `Reader::Larch`.
    pub second_reader: Reader,
    /// What was not installed or could not be read, when something was not.
    pub note: Option<String>,
    /// Each page's text as Docling read it, from page 1, with a mark where each of its tables
    /// is (`docling::Reading::pages`): `PdfTables::page_texts` writes the tables there. Empty
    /// when Docling did not read the file.
    pub pages: Vec<String>,
}

/// The tables of `pdf`, whose bytes hash to `sha256`: Docling's when it is installed and reads
/// them, each cell compared with the second reader's on the same page (`second_reader`), and
/// Larch's own captioned tables on pages where Docling found none; else Larch's own, with `note`
/// saying why. A table read once has every cell `Second::Unread`. `stop` ends either reader. An error only when the
/// file cannot be read as a PDF.
pub fn read(
    pdf: &Path,
    sha256: &str,
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<PdfTables, String> {
    let bytes = fs::read(pdf).map_err(|e| format!("{}: {e}", pdf.display()))?;
    let fonts = read_papers::unmapped_fonts(&bytes)?;
    // With LARCH_PDF_SYMBOLS=1 or LARCH_PDF_UPRIGHT=1, the readers read a copy whose symbol fonts
    // say what they draw, or whose sideways pages are turned: a copy has a hash of its own, so the
    // table caches keep its tables apart from the file's.
    let read = fixed::readable(pdf, &bytes);
    let copy_sha = (read.is_copy()).then(|| larch::bench::hex(&larch::bench::sha256(&read.bytes)));
    let (pdf, sha256) = (&*read.path, copy_sha.as_deref().unwrap_or(sha256));
    let mut notes = Vec::new();
    let read = match docling::program(data_dir) {
        None => {
            notes.push("Docling is not installed (scripts/install-table-readers.sh)".to_owned());
            None
        }
        Some(program) => (docling::read(&program, pdf, sha256, data_dir, stop))
            .map_err(|e| notes.push(format!("Docling could not read the tables: {e}")))
            .ok(),
    };
    let (found, pages) = match read {
        Some(r) => (Some(r.tables), r.pages),
        None => (None, Vec::new()),
    };
    // Larch's own tables on every page: to compare with Docling's, and for a table with a
    // caption that Docling did not find (it can miss a plain table set like the text around it).
    let mut own: BTreeMap<usize, Vec<Grid>> = BTreeMap::new();
    for page in 1..=fonts.len() {
        match table::words(pdf, page - 1, stop) {
            Ok(words) => {
                let grids = (table::regions(&words).iter())
                    .filter_map(|r| match table::table(r) {
                        Table::Rows(g) => Some(g),
                        Table::Uncertain(_) => None,
                    })
                    .collect();
                own.insert(page, grids);
            }
            Err(e) => {
                notes.push(format!("Larch's own table reader could not read them: {e}"));
                own.clear();
                break;
            }
        }
    }
    // The second reader of Docling's cells.
    let mut second_reader = Reader::Larch;
    let mut theirs: BTreeMap<usize, Vec<Grid>> = BTreeMap::new();
    let larch = "so Docling's cells are compared with Larch's own reader";
    if found.is_some() && potatr::enabled() {
        match potatr::program(data_dir) {
            None => notes.push(
                "POTATR is not installed (scripts/install-table-readers.sh), so Indra is the second reader"
                    .to_owned(),
            ),
            Some(program) => match potatr::tables(&program, pdf, sha256, data_dir, stop) {
                Ok(read) => {
                    second_reader = Reader::Potatr;
                    for f in read {
                        theirs.entry(f.page).or_default().push(f.grid);
                    }
                }
                Err(e) => notes.push(format!(
                    "POTATR could not read the tables ({e}), so Indra is the second reader"
                )),
            },
        }
    }
    match (&found, indra::program(data_dir)) {
        _ if second_reader == Reader::Potatr => {}
        (None, _) => {}
        (Some(_), None) => notes.push(format!(
            "Indra is not installed (scripts/install-table-readers.sh), {larch}"
        )),
        (Some(_), Some(program)) => match indra::tables(&program, pdf, sha256, data_dir, stop) {
            Ok(read) => {
                second_reader = Reader::Indra;
                for f in read {
                    theirs.entry(f.page).or_default().push(f.grid);
                }
            }
            Err(e) => notes.push(format!("Indra could not read the tables ({e}), {larch}")),
        },
    }
    if second_reader == Reader::Larch {
        theirs = own.clone();
    }
    let mut tables = Vec::new();
    let mut on_page: HashMap<usize, usize> = HashMap::new();
    let mut add = |page: usize, reader, grid: Grid| {
        let index = on_page.entry(page).or_default();
        let t = PdfTable {
            page,
            index: *index,
            label: label(&grid.caption),
            reader,
            cells: cells_of(&grid, page, *index),
            grid,
        };
        *index += 1;
        t
    };
    match found {
        Some(found) => {
            let pages: BTreeSet<usize> = found.iter().map(|t| t.page).collect();
            let mut all: Vec<(usize, Reader, Grid)> = (found.into_iter())
                .map(|f| (f.page, Reader::Docling, f.grid))
                .collect();
            for (page, grids) in own.iter().filter(|(p, _)| !pages.contains(p)) {
                let named = grids.iter().filter(|g| !label(&g.caption).is_empty());
                all.extend(named.map(|g| (*page, Reader::Larch, g.clone())));
            }
            // Stable, so a page's tables keep Docling's reading order.
            all.sort_by_key(|(page, _, _)| *page);
            for (page, reader, grid) in all {
                let mut t = add(page, reader, grid);
                if let (Reader::Docling, Some(grids)) = (reader, theirs.get(&page)) {
                    second(&mut t.cells, grids, second_reader == Reader::Potatr);
                }
                tables.push(t);
            }
        }
        None => {
            for (page, grids) in own {
                tables.extend(grids.into_iter().map(|g| add(page, Reader::Larch, g)));
            }
        }
    }
    let note = (!notes.is_empty()).then(|| format!("{}.", notes.join("; ")));
    Ok(PdfTables {
        tables,
        fonts,
        second_reader,
        note,
        pages,
    })
}

impl PdfTables {
    /// Each page's text as Docling read it, from page 1, with each table it found written once
    /// by `render` where the table is: no page shows a table twice, as page text and as a table.
    /// A table on a page where Docling found none (`Reader::Larch`) is not in it: Docling read it
    /// as text. Empty when Docling did not read the file.
    pub fn page_texts(&self, render: impl Fn(&PdfTable) -> String) -> Vec<String> {
        let by_mark: HashMap<String, &PdfTable> = (self.tables.iter())
            .filter(|t| t.reader == Reader::Docling)
            .map(|t| (docling::mark(t.page, t.index), t))
            .collect();
        (self.pages.iter())
            .map(|page| {
                (page.split_inclusive('\n'))
                    .map(|line| match by_mark.get(line.trim_end_matches('\n')) {
                        Some(t) => {
                            let mut table = render(t);
                            if !table.ends_with('\n') {
                                table.push('\n');
                            }
                            table
                        }
                        None => line.to_owned(),
                    })
                    .collect()
            })
            .collect()
    }
}

impl PdfTable {
    /// The table for a prompt: its label, page and caption, then one line per cell with its id,
    /// label, page, row label, column headers and text as printed, then its notes.
    pub fn lines(&self) -> String {
        let name = match self.label.is_empty() {
            true => "Table",
            false => &self.label,
        };
        let caption = self.grid.caption.join(" ");
        let mut out = vec![match caption.is_empty() {
            true => format!("{name}, page {}", self.page),
            false => format!("{name}, page {}: {caption}", self.page),
        }];
        out.extend(self.cells.iter().map(|c| {
            format!(
                "[{}] {name}, page {} | {} | {} | {}",
                c.id,
                self.page,
                c.row_label,
                c.header.join(" > "),
                c.text
            )
        }));
        if !self.grid.notes.is_empty() {
            out.push(format!("Notes: {}", self.grid.notes.join(" ")));
        }
        out.join("\n")
    }
}

/// How many columns from the left of `grid`'s body name its rows: 2 when column 1 is words too,
/// as a treatment beside its site ("Shandaweel | Control | 5.4"), else 1. Column 1 is words when
/// at least two of its cells are filled, every one has a letter, and none starts as a number or
/// is a value's stand-in ("ns", "nd", "na"); a table needs a third column for its values.
fn label_columns(grid: &Grid) -> usize {
    let filled: Vec<&str> = (grid.body.iter())
        .filter_map(|r| r.get(1))
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .collect();
    let number = |t: &str| {
        let t = t.trim_start_matches(|c: char| "+<>≤≥~(.±".contains(c) || is_dash(c));
        t.starts_with(|c: char| c.is_ascii_digit())
    };
    let stand_in = |t: &str| {
        let t = t.to_lowercase().replace('.', "");
        matches!(t.as_str(), "ns" | "nd" | "na" | "nm" | "nr")
    };
    let words = |t: &&str| t.chars().any(char::is_alphabetic) && !number(t) && !stand_in(t);
    let width = grid.body.first().map_or(0, Vec::len);
    match width > 2 && filled.len() >= 2 && filled.iter().all(words) {
        true => 2,
        false => 1,
    }
}

/// "Table 2" from a caption that starts "Table 2." or "TABLE S1:", else blank.
pub(crate) fn label(caption: &[String]) -> String {
    static LABEL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\s*(?:supplementary\s+)?(?:table|tab\.)\s*(S?\d+[a-z]?)\b")
            .expect("the label pattern is valid")
    });
    (caption.first())
        .and_then(|c| LABEL.captures(c))
        .map(|c| format!("Table {}", &c[1]))
        .unwrap_or_default()
}

/// The cells of `grid`, the `index`th table on `page`, each `Second::Unread`. A row label is
/// column 0, the one above when blank, joined with column 1 when that names rows too
/// (`label_columns`), whose cells are then labels, not values.
fn cells_of(grid: &Grid, page: usize, index: usize) -> Vec<PdfCell> {
    let width = grid.body.first().map_or(0, Vec::len);
    // The headers over each column, top first.
    let mut heads = vec![Vec::new(); width];
    for row in &grid.header {
        let mut k = 0;
        for cell in row {
            for col in heads.iter_mut().skip(k).take(cell.span) {
                if !cell.text.trim().is_empty() {
                    col.push(cell.text.clone());
                }
            }
            k += cell.span;
        }
    }
    let mut out = Vec::new();
    let labels = label_columns(grid);
    let mut first_label = String::new();
    for (r, row) in grid.body.iter().enumerate() {
        if let Some(first) = row.first().filter(|l| !l.trim().is_empty()) {
            first_label = first.clone();
        }
        // A second label column names the row within the first's group: "Shandaweel, Control".
        let row_label = match (labels, row.get(1).map(|l| l.trim())) {
            (2, Some(second)) if !second.is_empty() && !first_label.is_empty() => {
                format!("{first_label}, {second}")
            }
            (2, Some(second)) if !second.is_empty() => second.to_owned(),
            _ => first_label.clone(),
        };
        for (c, text) in row.iter().enumerate().skip(labels) {
            if text.trim().is_empty() {
                continue;
            }
            out.push(PdfCell {
                id: CellId {
                    page,
                    table: index,
                    row: r,
                    col: c,
                },
                row_label: row_label.clone(),
                header: heads.get(c).cloned().unwrap_or_default(),
                text: text.clone(),
                second: Second::Unread,
            });
        }
    }
    out
}

/// `cells` with how the second reader read each, from `own`, its tables on the same page: the
/// one that holds most of their values. With `by_place`, a cell is compared first with the one in
/// its place there (`places`), row label and headers too. Any other cell takes the value under a
/// matching row label and every header over its column (else the lowest one); a label and headers
/// that recur in a table ("Control" in two groups) pair the k-th with the k-th when both have as
/// many.
///
/// Only POTATR is paired by place: on 58 open-access crop papers (30 Dec 2026), it then flagged
/// 38 and 46% of Docling's wrong cells, against 12 and 4% by label, and 4 and 5% of its right
/// ones; `Second::Same` covered 50 and 61% of the cells, 98.8 and 99.2% right. Indra's labels and
/// headers, read from the picture, differ from Docling's too often: by place it flagged 9 to 13%
/// of Docling's right cells. Revisit with a better OCR reader.
fn second(cells: &mut [PdfCell], own: &[Grid], by_place: bool) {
    let want: HashSet<String> = cells.iter().map(|c| value(&c.text)).collect();
    let theirs = (own.iter())
        .map(|g| cells_of(g, 0, 0))
        .map(|cs| {
            (
                cs.iter().filter(|c| want.contains(&value(&c.text))).count(),
                cs,
            )
        })
        .max_by_key(|(n, _)| *n);
    let Some((1.., theirs)) = theirs else {
        return;
    };
    let key = |c: &PdfCell| {
        let heads = c.header.iter().map(|h| label_key(h));
        (
            label_key(&c.row_label),
            heads.filter(|h| !h.is_empty()).collect::<Vec<_>>(),
        )
    };
    let mut total: HashMap<_, usize> = HashMap::new();
    for c in cells.iter() {
        *total.entry(key(c)).or_default() += 1;
    }
    let placed = match by_place {
        true => places(cells, &theirs),
        false => vec![None; cells.len()],
    };
    let mut seen: HashMap<_, usize> = HashMap::new();
    for (c, place) in cells.iter_mut().zip(placed) {
        let k = key(c);
        let (row, heads) = &k;
        let joined = |o: &PdfCell| o.header.iter().map(|h| label_key(h)).collect::<String>();
        let rows: Vec<&PdfCell> = (theirs.iter())
            .filter(|o| same_label(row, &label_key(&o.row_label)))
            .collect();
        let mut got: Vec<&str> = (rows.iter())
            .filter(|o| heads.iter().all(|h| joined(o).contains(h.as_str())))
            .map(|o| o.text.as_str())
            .collect();
        if let (true, Some(leaf)) = (got.is_empty(), heads.last()) {
            got = (rows.iter())
                .filter(|o| {
                    let j = joined(o);
                    j.contains(leaf.as_str()) || (!j.is_empty() && leaf.contains(&j))
                })
                .map(|o| o.text.as_str())
                .collect();
        }
        let i = seen.entry(k.clone()).or_default();
        let distinct: HashSet<String> = got.iter().map(|t| value(t)).collect();
        let pick = match (distinct.len(), got.len() == total[&k]) {
            (1, _) => got.first().copied(),
            (_, true) => got.get(*i).copied(),
            _ => None,
        };
        *i += 1;
        if let Some(o) = place.map(|k| &theirs[k]) {
            c.second = at_place(c, o);
            continue;
        }
        c.second = match pick {
            None => Second::Unread,
            Some(t) if value(t) == value(&c.text) && unmapped(&c.text) => Second::Unread,
            Some(t) if value(t) == value(&c.text) => Second::Same,
            Some(t) => Second::Differs(t.to_owned()),
        };
    }
}

/// A row label or header as two readers are matched on: lower case, with no spaces or dashes.
fn label_key(s: &str) -> String {
    (s.chars())
        .filter(|c| !c.is_whitespace() && !is_dash(*c))
        .flat_map(char::to_lowercase)
        .collect()
}

/// Whether two row labels name the same row: equal, or one starts the other and both have 4
/// letters or more (a label one reader cut short).
fn same_label(a: &str, b: &str) -> bool {
    a == b
        || (a.chars().count().min(b.chars().count()) >= 4 && (a.starts_with(b) || b.starts_with(a)))
}

/// Each of `cells`' place among `theirs`, the other reader's cells of the same table, by index:
/// rows matched by the values they share (two at least, and half the row's), then columns by the
/// values of matched rows (half the column's). None where the row or column has no match or the
/// place there is blank. A place does not hang on the labels and headers, which are what Docling
/// most often reads wrong (30 Dec 2026).
fn places(cells: &[PdfCell], theirs: &[PdfCell]) -> Vec<Option<usize>> {
    let mine: Vec<String> = cells.iter().map(|c| value(&c.text)).collect();
    let other: Vec<String> = theirs.iter().map(|c| value(&c.text)).collect();
    let rows_of = |cs: &[PdfCell], vs: &[String]| {
        let mut rows: BTreeMap<usize, HashMap<String, usize>> = BTreeMap::new();
        for (c, v) in cs.iter().zip(vs) {
            *rows
                .entry(c.id.row)
                .or_default()
                .entry(v.clone())
                .or_default() += 1;
        }
        rows
    };
    let (my_rows, their_rows) = (rows_of(cells, &mine), rows_of(theirs, &other));
    let shared = |a: &HashMap<String, usize>, b: &HashMap<String, usize>| -> usize {
        (a.iter())
            .map(|(v, n)| (*n).min(b.get(v).copied().unwrap_or(0)))
            .sum()
    };
    let row_of: HashMap<usize, usize> = (my_rows.iter())
        .filter_map(|(&i, vs)| {
            let (j, n) = (their_rows.iter())
                .map(|(&j, ws)| (j, shared(vs, ws)))
                .max_by_key(|&(j, n)| (n, Reverse(j.abs_diff(i))))?;
            (n >= 2 && 2 * n >= vs.values().sum::<usize>()).then_some((i, j))
        })
        .collect();
    let at: HashMap<(usize, usize), usize> = (theirs.iter().enumerate())
        .map(|(k, o)| ((o.id.row, o.id.col), k))
        .collect();
    let mut votes: BTreeMap<usize, BTreeMap<usize, usize>> = BTreeMap::new();
    let mut count: HashMap<usize, usize> = HashMap::new();
    for (c, v) in cells.iter().zip(&mine) {
        let Some(&j) = row_of.get(&c.id.row) else {
            continue;
        };
        *count.entry(c.id.col).or_default() += 1;
        let same = (theirs.iter().zip(&other)).filter(|(o, w)| o.id.row == j && *w == v);
        for (o, _) in same {
            *votes
                .entry(c.id.col)
                .or_default()
                .entry(o.id.col)
                .or_default() += 1;
        }
    }
    let col_of: HashMap<usize, usize> = (votes.iter())
        .filter_map(|(&c, vs)| {
            let (&k, &n) = vs.iter().max_by_key(|&(&k, &n)| (n, Reverse(k)))?;
            (2 * n >= count[&c]).then_some((c, k))
        })
        .collect();
    (cells.iter())
        .map(|c| {
            let place = (*row_of.get(&c.id.row)?, *col_of.get(&c.id.col)?);
            at.get(&place).copied()
        })
        .collect()
}

/// How the other reader read `c`, from `o`, its cell in the same place.
fn at_place(c: &PdfCell, o: &PdfCell) -> Second {
    if value(&o.text) != value(&c.text) {
        return Second::Differs(o.text.clone());
    }
    // A character no font maps says nothing: "S. rolfsii\u{fffd}1" is "S. rolfsii-1".
    let key = |s: &str| -> String {
        let mapped = s.chars().filter(|c| !unmapped(c.encode_utf8(&mut [0; 4])));
        label_key(&mapped.collect::<String>())
    };
    let heads = |x: &PdfCell| x.header.iter().map(|h| key(h)).collect::<String>();
    let (a, b) = (heads(c), heads(o));
    let same_heads =
        a == b || (!a.is_empty() && !b.is_empty() && (a.contains(&b) || b.contains(&a)));
    if !same_heads || !same_label(&key(&c.row_label), &key(&o.row_label)) {
        let mut at = vec![o.row_label.as_str()];
        at.extend(o.header.iter().map(String::as_str));
        return Second::Elsewhere(at.join(" / "));
    }
    match unmapped(&c.text) {
        true => Second::Unread,
        false => Second::Same,
    }
}

/// Whether `s` has a character no font maps: U+FFFD, or one of Unicode's private use.
fn unmapped(s: &str) -> bool {
    s.chars()
        .any(|c| c == '\u{fffd}' || ('\u{e000}'..='\u{f8ff}').contains(&c))
}

/// A cell's text as two readers are compared on: no spaces, every minus or dash a hyphen, no
/// thousands commas, and no trailing zeros after a decimal point ("1,234.50 − 2" is "1234.5-2").
fn value(s: &str) -> String {
    static THOUSANDS: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(\d),(\d{3})").expect("the thousands pattern is valid"));
    static DECIMAL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\d+\.\d+").expect("the decimal pattern is valid"));
    let s: String = (s.chars())
        .filter(|c| !c.is_whitespace())
        .map(|c| if is_dash(c) { '-' } else { c })
        .collect();
    // Twice: "1,234,567" has two commas that share a digit group.
    let s = THOUSANDS.replace_all(&s, "$1$2");
    let s = THOUSANDS.replace_all(&s, "$1$2");
    (DECIMAL.replace_all(&s, |m: &regex::Captures| {
        m[0].trim_end_matches('0').trim_end_matches('.').to_owned()
    }))
    .into_owned()
}

/// Whether `c` is a hyphen, a minus sign or a dash.
fn is_dash(c: char) -> bool {
    matches!(
        c,
        '-' | '\u{2010}'..='\u{2015}' | '\u{2212}' | '\u{fe63}' | '\u{ff0d}'
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folio::table::Cell;

    /// A grid with `header` rows of (text, span) and `body`.
    fn grid(caption: &str, header: &[&[(&str, usize)]], body: &[&[&str]]) -> Grid {
        Grid {
            caption: vec![caption.into()],
            header: (header.iter())
                .map(|r| {
                    (r.iter())
                        .map(|(t, s)| Cell {
                            text: (*t).into(),
                            span: *s,
                        })
                        .collect()
                })
                .collect(),
            body: (body.iter())
                .map(|r| r.iter().map(|c| (*c).to_owned()).collect())
                .collect(),
            notes: vec!["Means ± SE.".into()],
        }
    }

    #[test]
    fn values_match_up_to_spaces_minus_signs_thousands_commas_and_trailing_zeros() {
        assert_eq!(value("5.420 a"), value("5.42a"));
        assert_eq!(value("\u{2212}0.10"), value("-0.1"));
        assert_eq!(value("1,234,567"), "1234567");
        assert_eq!(value("10.0 ± 2.50"), "10±2.5");
        // A thousands comma is not a decimal comma, and letters keep their case.
        assert_ne!(value("1,5"), value("15"));
        assert_ne!(value("5.42 a"), value("5.42 A"));
        assert_ne!(value("5.42"), value("5.24"));
    }

    #[test]
    fn a_second_label_column_joins_the_row_label_and_a_value_column_does_not() {
        let g = |rows: &[[&str; 3]]| Grid {
            caption: Vec::new(),
            header: vec![
                (["Site", "Treatment", "Yield"].iter())
                    .map(|t| table::Cell {
                        text: (*t).to_owned(),
                        span: 1,
                    })
                    .collect(),
            ],
            body: (rows.iter())
                .map(|r| r.iter().map(|t| (*t).to_owned()).collect())
                .collect(),
            notes: Vec::new(),
        };
        let sites = g(&[
            ["Shandaweel", "Control", "5.4"],
            ["", "LSS", "6.1"],
            ["Mean", "", "5.8"],
        ]);
        let cells = cells_of(&sites, 3, 0);
        let got: Vec<(&str, usize, &str)> = (cells.iter())
            .map(|c| (c.row_label.as_str(), c.id.col, c.text.as_str()))
            .collect();
        assert_eq!(
            got,
            [
                ("Shandaweel, Control", 2, "5.4"),
                ("Shandaweel, LSS", 2, "6.1"),
                ("Mean", 2, "5.8")
            ]
        );
        // Values, and "ns" among them, are not labels.
        let values = g(&[["N0", "5.4 a", "6.1"], ["N1", "ns", "6.3"]]);
        assert_eq!(label_columns(&values), 1);
        assert_eq!(cells_of(&values, 3, 0)[0].row_label, "N0");
        assert_eq!(
            label_columns(&g(&[["N0", "−2.1", "6.1"], ["N1", "C", "6.3"]])),
            1
        );
    }

    #[test]
    fn a_cell_has_its_id_row_label_and_header_path_and_a_blank_label_takes_the_one_above() {
        let g = grid(
            "Table 2. Grain yield.",
            &[
                &[("Treatment", 1), ("Yield", 2)],
                &[("", 1), ("2019", 1), ("2020", 1)],
            ],
            &[&["Control", "5.42 a", "4.87 b"], &["", "5.10", ""]],
        );
        let cells = cells_of(&g, 7, 1);
        assert_eq!(cells.len(), 3);
        assert_eq!(cells[0].id.to_string(), "p7.t1.r0.c1");
        assert_eq!(cells[0].header, ["Yield", "2019"]);
        assert_eq!(cells[1].header, ["Yield", "2020"]);
        assert_eq!(
            (cells[2].row_label.as_str(), cells[2].text.as_str()),
            ("Control", "5.10")
        );
        assert_eq!(cells[2].id.to_string(), "p7.t1.r1.c1");
        assert_eq!(label(&g.caption), "Table 2");
        assert_eq!(label(&["TABLE S1: Soil.".into()]), "Table S1");
        assert_eq!(label(&["Tablespoons used".into()]), "");
    }

    #[test]
    fn cells_are_compared_in_their_place_with_their_labels_and_headers() {
        // Docling lost the "ZD958" label of the first two rows and gave the next block's first
        // row the label above. The other reader read the labels right, one header otherwise
        // ("Grains"), one ("Weight (g)") longer, one with a glyph no font maps, and one value
        // otherwise.
        let docling = grid(
            "Table 2. Yield.",
            &[&[("Hybrid", 1), ("Ears", 1), ("Kernels", 1), ("Weight", 1)]],
            &[
                &["", "7.5 a", "444 b", "27.9 a"],
                &["", "7.5 a", "476 a", "28.1 a"],
                &["ZD958", "7.6 a", "490 a", "28.3 a"],
                &["", "7.5 a", "435 c", "31.2 b"],
                &["DH605", "7.6 a", "467 b", "30.8 b"],
            ],
        );
        let theirs = grid(
            "Table 2. Yield.",
            &[&[
                ("Hybrid", 1),
                ("Ears\u{fffd}", 1),
                ("Grains", 1),
                ("Weight (g)", 1),
            ]],
            &[
                &["ZD958", "7.5 a", "444 b", "27.9 a"],
                &["", "7.5 a", "476 a", "28.1 a"],
                &["", "7.6 a", "490 a", "28.3 a"],
                &["DH605", "7.5 a", "435 c", "31.2 b"],
                &["", "7.6 a", "467 b", "30.9 b"],
            ],
        );
        let mut cells = cells_of(&docling, 6, 0);
        second(&mut cells, &[theirs], true);
        let at = |r: usize, c: usize| {
            let cell = cells
                .iter()
                .find(|x| (x.id.row, x.id.col) == (r, c))
                .unwrap();
            cell.second.clone()
        };
        let moved = |s: &str| Second::Elsewhere(s.to_owned());
        assert_eq!(at(0, 1), moved("ZD958 / Ears\u{fffd}"));
        assert_eq!(at(1, 3), moved("ZD958 / Weight (g)"));
        assert_eq!(at(2, 1), Second::Same);
        assert_eq!(at(2, 3), Second::Same);
        assert_eq!(at(2, 2), moved("ZD958 / Grains"));
        assert_eq!(at(3, 1), moved("DH605 / Ears\u{fffd}"));
        assert_eq!(at(4, 1), Second::Same);
        assert_eq!(at(4, 3), Second::Differs("30.9 b".into()));
        // A row that shares one value only, or a table that shares none, has no place: the labels
        // pair it as before.
        let one = grid(
            "Table 2. Yield.",
            &[&[("Hybrid", 1), ("Ears", 1), ("Kernels", 1), ("Weight", 1)]],
            &[&["ZD958", "7.5 a", "9", "9"]],
        );
        let mut cells = cells_of(&docling, 6, 0);
        second(&mut cells, &[one], true);
        assert_eq!(cells[0].second, Second::Unread);
    }

    #[test]
    fn the_second_reader_agrees_differs_or_has_no_single_value() {
        let docling = grid(
            "Table 1. Yield.",
            &[&[("Treatment", 1), ("Yield 2019", 1), ("Height", 1)]],
            &[
                &["Control", "5.42 a", "101"],
                &["N 120", "6.10 a", "99"],
                &["Site B", "", ""],
                &["Control", "4.10", "88\u{fffd}"],
            ],
        );
        // Larch's own read a header line apart, one value otherwise, missed a row, and has the
        // repeated "Control" rows in the same order. Both lost the same star to U+FFFD.
        let own = grid(
            "Table 1. Yield.",
            &[
                &[("Treatment", 1), ("Yield", 1), ("Height", 1)],
                &[("", 1), ("2019", 1), ("", 1)],
            ],
            &[
                &["Control", "5.420 a", "101"],
                &["N 120", "6.01 a", "99"],
                &["Control", "4.10", "88\u{fffd}"],
            ],
        );
        let other = grid("Table 2. Other.", &[&[("A", 1), ("B", 1)]], &[&["x", "1"]]);
        let mut cells = cells_of(&docling, 3, 0);
        second(&mut cells, &[other, own], false);
        let got: Vec<(String, Second)> = (cells.iter())
            .map(|c| (format!("{} {}", c.row_label, c.text), c.second.clone()))
            .collect();
        assert_eq!(
            got,
            [
                ("Control 5.42 a".into(), Second::Same),
                ("Control 101".into(), Second::Same),
                ("N 120 6.10 a".into(), Second::Differs("6.01 a".into())),
                ("N 120 99".into(), Second::Same),
                ("Control 4.10".into(), Second::Same),
                ("Control 88\u{fffd}".into(), Second::Unread),
            ]
        );
        // With no table of its own on the page that shares a value, every cell stays unread.
        let mut cells = cells_of(&docling, 3, 0);
        second(
            &mut cells,
            &[grid("Table 9.", &[&[("A", 1), ("B", 1)]], &[&["x", "7"]])],
            false,
        );
        assert!(cells.iter().all(|c| c.second == Second::Unread));
    }

    /// The fixture's page 2 holds "Table 1. Service levels": Level, Response and Fix over three
    /// rows. With `LARCH_DOCLING` naming a docling program, Docling reads it and Larch's own reader
    /// agrees where it can; without, Larch's own reader reads it once, or says why it cannot.
    #[test]
    fn a_pdfs_table_cells_come_from_docling_checked_by_a_second_reader_else_from_larch_once() {
        let pdf = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pages/scanned.pdf");
        let sha = larch::bench::hex(&larch::bench::sha256(&fs::read(&pdf).unwrap()));
        let dir = tempfile::tempdir().unwrap();
        let got = read(&pdf, &sha, dir.path(), &AtomicBool::new(false)).unwrap();
        assert_eq!(got.fonts.len(), 3);
        let severe = |t: &PdfTable| {
            (t.cells.iter())
                .find(|c| c.row_label == "Severe" && c.header == ["Response"])
                .cloned()
        };
        if docling::program(dir.path()).is_none() {
            let note = got.note.unwrap();
            assert!(note.starts_with("Docling is not installed"), "{note}");
            assert!((got.tables.iter()).all(|t| t.reader == Reader::Larch));
            let cells = || got.tables.iter().flat_map(|t| &t.cells);
            assert!(cells().all(|c| c.second == Second::Unread));
            assert!(got.pages.is_empty());
            if table::available() && !note.contains("could not read them") {
                let t = &got.tables[0];
                assert_eq!((t.page, t.label.as_str()), (2, "Table 1"));
                assert_eq!(severe(t).unwrap().text, "1 hour");
            }
            println!("Docling is not installed: read by Larch's own reader only");
            return;
        }
        // Indra checks Docling when it is installed, else Larch's own reader does.
        match indra::program(dir.path()) {
            Some(_) => assert_eq!((got.second_reader, &got.note), (Reader::Indra, &None)),
            None => {
                assert_eq!(got.second_reader, Reader::Larch);
                let note = got.note.as_deref().unwrap_or_default();
                assert!(note.starts_with("Indra is not installed"), "{note}");
            }
        }
        // Docling's text of each page, with a table it found once.
        assert_eq!(got.pages.len(), 3);
        let texts = got.page_texts(PdfTable::lines);
        assert_eq!(texts[1].matches("Severe").count(), 1, "{}", texts[1]);
        let t = (got.tables.iter()).find(|t| t.page == 2).unwrap();
        let cell = severe(t).unwrap();
        assert_eq!(cell.text, "1 hour");
        assert_eq!(
            cell.id,
            CellId {
                page: 2,
                table: 0,
                row: 0,
                col: 1
            }
        );
        match t.reader {
            // poppler's word boxes read this clean table the same.
            Reader::Docling
                if got.second_reader == Reader::Larch && crate::folio::ocr::poppler() =>
            {
                assert_eq!(cell.second, Second::Same)
            }
            Reader::Docling | Reader::Indra | Reader::Potatr => {}
            // Docling 2.159 reads this plain table as a paragraph: Larch's own keeps it.
            Reader::Larch => {
                assert_eq!(t.label, "Table 1");
                assert_eq!(cell.second, Second::Unread);
            }
        }
        // A second read comes from the cache, the same.
        let again = read(&pdf, &sha, dir.path(), &AtomicBool::new(false)).unwrap();
        assert_eq!(again, got);
    }

    #[test]
    fn a_table_for_a_prompt_has_one_line_per_cell_with_its_place() {
        let g = grid(
            "Table 2. Grain yield.",
            &[&[("Treatment", 1), ("Yield", 1)]],
            &[&["Control", "5.42 a"]],
        );
        let t = PdfTable {
            page: 7,
            index: 0,
            label: label(&g.caption),
            reader: Reader::Docling,
            cells: cells_of(&g, 7, 0),
            grid: g,
        };
        assert_eq!(
            t.lines(),
            "Table 2, page 7: Table 2. Grain yield.\n\
             [p7.t0.r0.c1] Table 2, page 7 | Control | Yield | 5.42 a\n\
             Notes: Means ± SE."
        );
    }

    #[test]
    fn each_page_text_shows_each_docling_table_once_where_it_is() {
        let g = grid(
            "Table 1. pH.",
            &[&[("Site", 1), ("pH", 1)]],
            &[&["A", "6.1"]],
        );
        let t = PdfTable {
            page: 2,
            index: 0,
            label: label(&g.caption),
            reader: Reader::Docling,
            cells: cells_of(&g, 2, 0),
            grid: g,
        };
        let got = PdfTables {
            tables: vec![t],
            fonts: vec![Vec::new(); 2],
            second_reader: Reader::Indra,
            note: None,
            pages: vec![
                "Intro.\n".into(),
                format!("Before.\n{}\nAfter.\n", docling::mark(2, 0)),
            ],
        };
        let texts = got.page_texts(|t| format!("<{} on page {}>", t.label, t.page));
        assert_eq!(
            texts,
            ["Intro.\n", "Before.\n<Table 1 on page 2>\nAfter.\n"]
        );
        assert!(
            PdfTables {
                pages: Vec::new(),
                ..got
            }
            .page_texts(PdfTable::lines)
            .is_empty()
        );
    }
}
