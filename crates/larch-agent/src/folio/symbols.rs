//! Symbol fonts whose codes read as other characters, and a copy of a PDF that reads them right.
//!
//! The Advent fonts many journals were set in until about 2019, and the Pi and TeX symbol fonts,
//! draw "±", "−", "<" or "×" at the code of a "6", a "2", a comma or a letter, with no Unicode
//! map or a wrong one. Every reader here (poppler, pdf-extract, PDFKit, docling-parse) read
//! "8.91±1.19" as "8.9161.19" and "−0.01" as "20.01" (28 Dec 2026). `repair` gives each font
//! that `glyph` knows a Unicode map (`ToUnicode`) with the characters its glyphs show, in a copy
//! of the file that every reader then reads (`readable`).
//!
//! A font's glyphs are the same in every file that embeds it: Advent names a font by a hash of it
//! ("AdvPS586B"), so a name seen in one paper is the same drawing in the next. The table was read
//! by eye from the rendered glyphs of 404 open-access papers from 168 journals (30 Dec 2026),
//! none of them a paper the PDF checks score as held out.
//!
//! Off unless `LARCH_PDF_SYMBOLS=1` (`enabled`), until the meta-analysis checks have measured it.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    io::Write,
    path::Path,
};

use pdf_extract::{Dictionary, Document, Object, Stream};

/// Bumped when the table or the copy changes, so text and tables read before are read again.
pub const VERSION: u32 = 1;

/// Whether reading a PDF repairs its symbol fonts first: `LARCH_PDF_SYMBOLS=1`.
// ponytail: a switch while the meta-analysis checks measure it; on by default (and this goes)
// once they keep it
pub fn enabled() -> bool {
    std::env::var_os("LARCH_PDF_SYMBOLS").is_some_and(|v| v == "1")
}

/// What the extract caches add to a key while `enabled`, so a text read without the repair is not
/// served with it, or the other way round.
pub fn tag() -> String {
    match enabled() {
        true => format!("symbols{VERSION}"),
        false => String::new(),
    }
}

/// The positions of TeX's math symbol font (OMS, `cmsy`), which Elsevier's AdvP4C4E74 and the
/// TeX symbol fonts follow: the character at each code below 128, where it is one a paper's text
/// uses. "C6" is the glyph at 6 (±).
const CMSY: &[(u8, &str)] = &[
    (0, "−"),
    (1, "·"),
    (2, "×"),
    (3, "∗"),
    (4, "÷"),
    (6, "±"),
    (7, "∓"),
    (15, "•"),
    (17, "≡"),
    (20, "≤"),
    (21, "≥"),
    (24, "∼"),
    (25, "≈"),
    (32, "←"),
    (33, "→"),
    (34, "↑"),
    (35, "↓"),
    (36, "↔"),
    (41, "⇒"),
    (47, "∝"),
    (48, "′"),
    (49, "∞"),
    (50, "∈"),
    (106, "|"),
    (107, "‖"),
    (112, "√"),
    (120, "§"),
    (121, "†"),
    (122, "‡"),
    (123, "¶"),
];

/// Glyphs of named fonts, by the glyph's name (`key`): what each draws, as the rendered pages show.
/// A name not here, or a font not here, keeps what its file says.
const FONTS: &[(&str, &[(&str, &str)])] = &[
    ("AdvMathSymb", &[("onequarter", "=")]),
    ("AdvOT3f84ef53", &[("F", "Φ"), ("h", "η"), ("m", "μ")]),
    ("AdvOT53816ac6", &[("c", "•"), ("bar", "‖")]),
    ("AdvP0003", &[("ordmasculine", "∝")]),
    ("AdvP3D3256", &[("six", "±")]),
    ("AdvP3EAA99", &[("V", "Ω"), ("a", "α")]),
    ("AdvP3F4C13", &[("a", "α"), ("h", "η")]),
    (
        "AdvP40798",
        &[
            ("z", "+"),
            ("braceleft", "−"),
            ("bar", "×"),
            ("asciitilde", "="),
            ("exclamdown", "±"),
        ],
    ),
    ("AdvP4072C", &[("six", "°")]),
    (
        "AdvP414BFB",
        &[
            ("one", "+"),
            ("two", "−"),
            ("three", "×"),
            ("five", "="),
            ("six", "±"),
        ],
    ),
    ("AdvP42A1B7", &[("exclam", "©")]),
    (
        "AdvP43B38B",
        &[
            ("a", "α"),
            ("b", "β"),
            ("d", "δ"),
            ("e", "ε"),
            ("h", "θ"),
            ("r", "ρ"),
            ("s", "σ"),
        ],
    ),
    ("AdvP44E6F4", &[("u", "°")]),
    ("AdvP4980C", &[("w", ">")]),
    (
        "AdvP4C4E51",
        &[("colon", "."), ("semicolon", ","), ("equal", "/")],
    ),
    ("AdvP4C9543", &[("sterling", "×")]),
    (
        "AdvP7DA6",
        &[
            ("comma", "<"),
            ("period", ">"),
            ("two", "−"),
            ("a", "α"),
            ("m", "μ"),
            ("D", "Δ"),
            ("nine", "′"),
            ("zero", "″"),
        ],
    ),
    ("AdvP7DB7", &[("comma", "∼"), ("less", "≈")]),
    ("AdvP7DED", &[("five", "=")]),
    ("AdvP80516", &[("V", "©")]),
    (
        "AdvP80675",
        &[("comma", "<"), ("period", ">"), ("two", "−")],
    ),
    (
        "AdvPi1",
        &[
            ("plus", "±"),
            ("six", "×"),
            ("a", "α"),
            ("b", "β"),
            ("g", "γ"),
            ("m", "μ"),
            ("w", "χ"),
            ("four", ">"),
            ("asterisk", "∼"),
            ("braceleft", "†"),
        ],
    ),
    ("AdvPi2", &[("braceleft", "‡"), ("question", "→")]),
    ("AdvPi3", &[("numbersign", "©")]),
    (
        "AdvPS3F4C13",
        &[("F", "Φ"), ("m", "μ"), ("a", "α"), ("b", "β"), ("c", "χ")],
    ),
    ("AdvPS3FDD77", &[("w", "∼")]),
    (
        "AdvPS40C6FB",
        &[("Y", "↓"), ("slash", "→"), ("numbersign", "⇌")],
    ),
    (
        "AdvPS44A44B",
        &[
            ("L", "−"),
            ("bracketright", "="),
            ("d", "—"),
            ("e", "–"),
            ("dollar", "·"),
        ],
    ),
    ("AdvPS4721B4", &[("a", "α"), ("b", "β"), ("q", "θ")]),
    ("AdvPS4BD310", &[("m", "μ")]),
    ("AdvPS4C9543", &[("difference", "∼")]),
    (
        "AdvPS586B",
        &[("comma", "<"), ("period", ">"), ("two", "−"), ("six", "±")],
    ),
    ("AdvPS586D", &[("w", "®")]),
    ("AdvPS697C", &[("ordfeminine", "©")]),
    (
        "AdvPS7DA6",
        &[
            ("comma", "<"),
            ("period", ">"),
            ("numbersign", "≤"),
            ("dollar", "≥"),
        ],
    ),
    ("AdvPS7DED", &[("five", "=")]),
    ("AdvPSMP10", &[("b", "β"), ("l", "μ"), ("r", "σ")]),
    ("AdvPSMP13", &[("D", "Δ"), ("a", "α")]),
    (
        "AdvPSSym",
        &[
            ("C176", "°"),
            ("C210", "®"),
            ("C211", "©"),
            ("C212", "™"),
            ("ordfeminine", "©"),
            ("sterling", "≤"),
        ],
    ),
    ("AdvPSUnvGMP", &[("one", "±")]),
    ("AdvT377", &[("C223", "©")]),
    (
        "MathematicalPi-One",
        &[("#03", "≤"), ("#04", "≥"), ("#0C", "<"), ("#0E", ">")],
    ),
    ("MinionMathSymbols", &[("#88", "=")]),
    (
        "TeX_CM_Maths_Symbols",
        &[
            ("#85", "("),
            ("#86", ")"),
            ("#87", "+"),
            ("#88", "="),
            ("#89", "["),
            ("#8A", "]"),
        ],
    ),
];

/// The glyphs of Linotype's Pi fonts ("MathematicalPi-One", "Universal-GreekwithMathPi"), by the
/// names they share across the family.
const PI: &[(&str, &str)] = &[
    ("H11001", "+"),
    ("H11002", "−"),
    ("H11003", "×"),
    ("H11005", "="),
    ("H11006", "±"),
    ("H11011", "∼"),
    ("H11021", "<"),
    ("H11022", ">"),
    ("H11350", "≥"),
    ("H9251", "α"),
    ("H9257", "η"),
    ("H9273", "χ"),
];

/// The names of the printable ASCII codes in the standard Latin encodings, from 0x20.
const ASCII: [&str; 95] = [
    "space",
    "exclam",
    "quotedbl",
    "numbersign",
    "dollar",
    "percent",
    "ampersand",
    "quotesingle",
    "parenleft",
    "parenright",
    "asterisk",
    "plus",
    "comma",
    "hyphen",
    "period",
    "slash",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "colon",
    "semicolon",
    "less",
    "equal",
    "greater",
    "question",
    "at",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "bracketleft",
    "backslash",
    "bracketright",
    "asciicircum",
    "underscore",
    "grave",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
    "braceleft",
    "bar",
    "braceright",
    "asciitilde",
];

/// The names of the codes above 127 that the table uses, in WinAnsiEncoding (Latin-1's places).
const WIN_ANSI_HIGH: &[(u8, &str)] = &[
    (0xA1, "exclamdown"),
    (0xA3, "sterling"),
    (0xAA, "ordfeminine"),
    (0xBA, "ordmasculine"),
    (0xBC, "onequarter"),
    (0xBD, "onehalf"),
    (0xDE, "Thorn"),
    (0xF0, "eth"),
    (0xFE, "thorn"),
];

/// A font's name as `glyph` knows it: the file's BaseFont without a subset prefix ("ABCDEF+") or
/// the random letters some typesetters put before an Advent name ("FqslmqAdvPi1").
pub fn base_name(raw: &[u8]) -> String {
    let name = String::from_utf8_lossy(raw);
    let name = name.split_once('+').map_or(&*name, |(_, b)| b);
    match name.find("Adv") {
        Some(at)
            if at > 0
                && at.is_multiple_of(6)
                && name[..at].bytes().all(|b| b.is_ascii_alphabetic()) =>
        {
            name[at..].to_owned()
        }
        _ => name.to_owned(),
    }
}

/// The character the glyph `key` of the font `font` (a `base_name`) shows, when the table knows
/// it: `key` is the glyph's name, or "#xx" (hex) for a code its encoding does not name.
pub fn glyph(font: &str, key: &str) -> Option<&'static str> {
    if let Some((_, glyphs)) = FONTS.iter().find(|(f, _)| *f == font)
        && let Some((_, c)) = glyphs.iter().find(|(k, _)| *k == key)
    {
        return Some(c);
    }
    if font.contains("Pi")
        && let Some((_, c)) = PI.iter().find(|(k, _)| *k == key)
    {
        return Some(c);
    }
    let tex = font == "AdvP4C4E74"
        || font.starts_with("CMSY")
        || font.starts_with("MTSY")
        || font == "TeX_CM_Maths_Symbols";
    if !tex {
        return None;
    }
    // Elsevier's own places above 127, and its "∘" for a degree sign.
    if font == "AdvP4C4E74" {
        let own = match key {
            "onequarter" => Some("="),
            "Thorn" => Some(")"),
            "eth" => Some("("),
            "thorn" => Some("+"),
            "C14" => Some("°"),
            _ => None,
        };
        if own.is_some() {
            return own;
        }
    }
    let code = match (key.strip_prefix('C'), key.strip_prefix('#')) {
        (Some(n), _) if font == "AdvP4C4E74" => n.parse::<u8>().ok(),
        (_, Some(hex)) => u8::from_str_radix(hex, 16).ok(),
        // AdvP4C4E74 set in a Latin encoding: its "x" is the glyph at 120 (§).
        _ if font == "AdvP4C4E74" => {
            (ASCII.iter().position(|n| *n == key)).and_then(|i| u8::try_from(i + 0x20).ok())
        }
        _ => None,
    }?;
    CMSY.iter().find(|(c, _)| *c == code).map(|(_, s)| *s)
}

/// The key of each code of the simple font `font` for `glyph`: the name its `Differences` give,
/// else the name its Latin base encoding gives, else "#xx".
pub fn keys(doc: &Document, font: &Dictionary) -> Vec<String> {
    let deref = |o: &Object| -> Option<Object> {
        match o {
            Object::Reference(r) => doc.get_object(*r).ok().cloned(),
            o => Some(o.clone()),
        }
    };
    let mut names: Vec<Option<String>> = vec![None; 256];
    let latin = |names: &mut Vec<Option<String>>| {
        for (i, n) in ASCII.iter().enumerate() {
            names[i + 0x20] = Some((*n).to_owned());
        }
    };
    let base = |names: &mut Vec<Option<String>>, name: &[u8]| match name {
        b"WinAnsiEncoding" => {
            latin(names);
            for (c, n) in WIN_ANSI_HIGH {
                names[*c as usize] = Some((*n).to_owned());
            }
        }
        b"StandardEncoding" | b"MacRomanEncoding" | b"PDFDocEncoding" => latin(names),
        _ => {}
    };
    match font.get(b"Encoding").ok().and_then(deref) {
        Some(Object::Name(n)) => base(&mut names, &n),
        Some(Object::Dictionary(d)) => {
            if let Some(Object::Name(n)) = d.get(b"BaseEncoding").ok().and_then(deref) {
                base(&mut names, &n);
            }
            if let Some(Object::Array(diffs)) = d.get(b"Differences").ok().and_then(deref) {
                let mut code: Option<usize> = None;
                for d in diffs.iter().filter_map(deref) {
                    match d {
                        Object::Integer(i) => code = usize::try_from(i).ok(),
                        Object::Name(n) => {
                            if let Some(c) = code.filter(|c| *c < 256) {
                                names[c] = Some(String::from_utf8_lossy(&n).into_owned());
                                code = Some(c + 1);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        _ => {}
    }
    (names.into_iter().enumerate())
        .map(|(c, n)| n.unwrap_or_else(|| format!("#{c:02X}")))
        .collect()
}

/// A PDF whose symbol fonts were repaired.
#[derive(Debug)]
pub struct Repaired {
    /// The copy's bytes.
    pub bytes: Vec<u8>,
    /// The fonts given a new Unicode map, by `base_name`.
    pub fonts: BTreeSet<String>,
}

/// `bytes`, a PDF, with a Unicode map for each simple font that has a glyph `glyph` knows: its
/// old map's characters, with the table's in place of theirs for those glyphs. None when no font
/// has one. An encrypted file that opens with no password is saved without its encryption. A font
/// with two-byte codes, or a map no code of which is one byte, is left as it is.
pub fn repair(bytes: &[u8]) -> Result<Option<Repaired>, String> {
    let run = || -> Result<Option<Repaired>, String> {
        let mut doc = Document::load_mem(bytes).map_err(|e| e.to_string())?;
        if doc.is_encrypted() && doc.encryption_state.is_none() {
            doc.decrypt("").map_err(|e| e.to_string())?;
        }
        let mut fixes: Vec<(pdf_extract::ObjectId, String, BTreeMap<u8, String>)> = Vec::new();
        for (id, object) in &doc.objects {
            let Object::Dictionary(font) = object else {
                continue;
            };
            let simple = matches!(
                font.get(b"Subtype").and_then(Object::as_name),
                Ok(b"Type1" | b"TrueType" | b"MMType1")
            );
            if !font.has_type(b"Font") || !simple {
                continue;
            }
            let base = base_name(
                font.get(b"BaseFont")
                    .and_then(Object::as_name)
                    .unwrap_or(b""),
            );
            let keys = keys(&doc, font);
            let fixed: BTreeMap<u8, &str> = (0..=255u8)
                .filter_map(|c| glyph(&base, &keys[c as usize]).map(|g| (c, g)))
                .collect();
            if fixed.is_empty() {
                continue;
            }
            let mut map = match font.get(b"ToUnicode") {
                Ok(Object::Reference(r)) => match doc.get_object(*r).and_then(Object::as_stream) {
                    Ok(s) => match old_map(s) {
                        Some(m) => m,
                        None => continue,
                    },
                    Err(_) => BTreeMap::new(),
                },
                Ok(Object::Stream(s)) => match old_map(s) {
                    Some(m) => m,
                    None => continue,
                },
                _ => BTreeMap::new(),
            };
            map.extend(fixed.into_iter().map(|(c, g)| (c, g.to_owned())));
            fixes.push((*id, base, map));
        }
        if fixes.is_empty() {
            return Ok(None);
        }
        let mut fonts = BTreeSet::new();
        for (id, base, map) in fixes {
            let cmap = doc.add_object(Stream::new(Dictionary::new(), cmap(&map)));
            if let Ok(Object::Dictionary(font)) = doc.get_object_mut(id) {
                font.set("ToUnicode", Object::Reference(cmap));
                fonts.insert(base);
            }
        }
        if doc.encryption_state.is_some() {
            doc.trailer.remove(b"Encrypt");
            doc.encryption_state = None;
        }
        let mut out = Vec::with_capacity(bytes.len());
        doc.save_to(&mut out).map_err(|e| e.to_string())?;
        Ok(Some(Repaired { bytes: out, fonts }))
    };
    // The parser panics on some malformed files, as in `read_papers::pdf_text`.
    std::panic::catch_unwind(run)
        .unwrap_or_else(|_| Err("the PDF's fonts could not be read".into()))
}

/// The one-byte codes of a `ToUnicode` map and their text: `bfchar` and `bfrange` entries. None
/// when a code is longer than a byte or the stream cannot be read, so the font is left alone.
fn old_map(stream: &Stream) -> Option<BTreeMap<u8, String>> {
    let content = stream.get_plain_content().ok()?;
    let text = String::from_utf8_lossy(&content);
    let mut map = BTreeMap::new();
    let hex = |t: &str| -> Option<Vec<u8>> {
        let t = t.trim_start_matches('<').trim_end_matches('>');
        let t: String = t.chars().filter(|c| !c.is_whitespace()).collect();
        if t.is_empty() || !t.len().is_multiple_of(2) {
            return None;
        }
        (0..t.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&t[i..i + 2], 16).ok())
            .collect()
    };
    let utf16 = |b: &[u8]| -> String {
        let units: Vec<u16> = b
            .chunks(2)
            .map(|c| u16::from_be_bytes([c[0], *c.get(1).unwrap_or(&0)]))
            .collect();
        String::from_utf16_lossy(&units)
    };
    let one = |b: &[u8]| -> Option<u8> { (b.len() == 1).then(|| b[0]) };
    let spaced = text.replace('[', " [ ").replace(']', " ] ");
    let tokens: Vec<&str> = spaced.split_whitespace().collect();
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "beginbfchar" => {
                i += 1;
                while i + 1 < tokens.len() && tokens[i] != "endbfchar" {
                    let code = one(&hex(tokens[i])?)?;
                    map.insert(code, utf16(&hex(tokens[i + 1])?));
                    i += 2;
                }
            }
            "beginbfrange" => {
                i += 1;
                while i + 2 < tokens.len() && tokens[i] != "endbfrange" {
                    let (lo, hi) = (one(&hex(tokens[i])?)?, one(&hex(tokens[i + 1])?)?);
                    i += 2;
                    if tokens[i] == "[" {
                        // "[<0041> <0042>]": a destination for each code in turn.
                        i += 1;
                        let mut c = lo;
                        while i < tokens.len() && tokens[i] != "]" {
                            map.insert(c, utf16(&hex(tokens[i])?));
                            (c, i) = (c.saturating_add(1), i + 1);
                        }
                    } else {
                        // "<0041>": the first code's, counting up in the last byte.
                        let mut dst = hex(tokens[i])?;
                        for c in lo..=hi {
                            map.insert(c, utf16(&dst));
                            if let Some(last) = dst.last_mut() {
                                *last = last.wrapping_add(1);
                            }
                        }
                    }
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    Some(map)
}

/// A `ToUnicode` CMap for one-byte codes that gives each code in `map` its text.
fn cmap(map: &BTreeMap<u8, String>) -> Vec<u8> {
    let mut out = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<00> <FF>\nendcodespacerange\n",
    );
    let entries: Vec<(&u8, &String)> = map.iter().filter(|(_, t)| !t.is_empty()).collect();
    // A CMap section holds at most 100 entries.
    for part in entries.chunks(100) {
        out.push_str(&format!("{} beginbfchar\n", part.len()));
        for (code, text) in part {
            let dst: String = text.encode_utf16().map(|u| format!("{u:04X}")).collect();
            out.push_str(&format!("<{code:02X}> <{dst}>\n"));
        }
        out.push_str("endbfchar\n");
    }
    out.push_str("endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    out.into_bytes()
}

/// A PDF as the readers read it: the file itself, or with `enabled` and a font repaired, a
/// repaired copy in a temporary file that goes when this does.
pub struct Readable<'a> {
    /// Where the readers find it.
    pub path: Cow<'a, Path>,
    /// Its bytes.
    pub bytes: Cow<'a, [u8]>,
    /// The fonts repaired, by `base_name`: none for the file itself.
    pub fonts: BTreeSet<String>,
    _copy: Option<tempfile::TempPath>,
}

/// `file`, whose bytes are `bytes`, as the readers read it (`Readable`). A file the repair cannot
/// read, or a copy that cannot be written, is read as it is: the readers then read what they read
/// without the repair.
pub fn readable<'a>(file: &'a Path, bytes: &'a [u8]) -> Readable<'a> {
    let original = || Readable {
        path: Cow::Borrowed(file),
        bytes: Cow::Borrowed(bytes),
        fonts: BTreeSet::new(),
        _copy: None,
    };
    if !enabled() {
        return original();
    }
    let Ok(Some(fixed)) = repair(bytes) else {
        return original();
    };
    let copy = (tempfile::Builder::new()
        .prefix("larch-symbols-")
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
                _copy: Some(path),
            }
        }
        Err(_) => original(),
    }
}

#[cfg(test)]
mod tests {
    use pdf_extract::dictionary;

    use super::*;

    #[test]
    fn names_lose_their_prefixes() {
        assert_eq!(base_name(b"ABCDEF+AdvPS586B"), "AdvPS586B");
        assert_eq!(base_name(b"FqslmqAdvPi1"), "AdvPi1");
        assert_eq!(base_name(b"HqvxrgCvsfqhAdvPi3"), "AdvPi3");
        assert_eq!(base_name(b"TimesAdv"), "TimesAdv");
        assert_eq!(base_name(b"Helvetica"), "Helvetica");
    }

    #[test]
    fn the_table_reads_each_kind_of_key() {
        assert_eq!(glyph("AdvPS586B", "six"), Some("±"));
        assert_eq!(glyph("AdvPS586B", "seven"), None);
        assert_eq!(glyph("AdvP4C4E74", "C0"), Some("−"));
        assert_eq!(glyph("AdvP4C4E74", "C6"), Some("±"));
        assert_eq!(glyph("AdvP4C4E74", "x"), Some("§"));
        assert_eq!(glyph("AdvP4C4E74", "onequarter"), Some("="));
        assert_eq!(glyph("CMSY10", "#06"), Some("±"));
        assert_eq!(glyph("Universal-GreekwithMathPi", "H11006"), Some("±"));
        // A Pi name in a font that is no Pi font, and a TeX place in another font, stay.
        assert_eq!(glyph("Helvetica", "H11006"), None);
        assert_eq!(glyph("AdvP4C4E46", "C6"), None);
        assert_eq!(glyph("TimesNewRomanPSMT", "six"), None);
    }

    #[test]
    fn an_old_map_is_read_from_chars_and_ranges() {
        let s = Stream::new(
            Dictionary::new(),
            b"2 beginbfchar\n<36> <00B1>\n<41> <0041>\nendbfchar\n1 beginbfrange\n<61> <63> <0061>\nendbfrange\n\
              1 beginbfrange\n<30> <31> [<0030> <2032>]\nendbfrange\n"
                .to_vec(),
        );
        let m = old_map(&s).unwrap();
        assert_eq!(m[&0x36], "±");
        assert_eq!(m[&0x41], "A");
        assert_eq!(m[&0x63], "c");
        assert_eq!(m[&0x31], "′");
        // Two-byte codes are a CID font's: left alone.
        let two = Stream::new(
            Dictionary::new(),
            b"1 beginbfchar\n<0036> <00B1>\nendbfchar\n".to_vec(),
        );
        assert_eq!(old_map(&two), None);
    }

    /// A one-page PDF that prints "8.91", "6" and "1.19" in Helvetica, the "6" in a font named as
    /// Advent's AdvPS586B with WinAnsiEncoding and no Unicode map, as such papers print "±".
    fn advent_pdf() -> Vec<u8> {
        use pdf_extract::content::{Content, Operation};
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let helv = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
            "Encoding" => "WinAnsiEncoding",
        });
        let sym = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "ABCDEF+AdvPS586B",
            "Encoding" => "WinAnsiEncoding",
        });
        let ops = vec![
            Operation::new("BT", vec![]),
            Operation::new("Tf", vec!["F1".into(), 12.into()]),
            Operation::new("Td", vec![72.into(), 700.into()]),
            Operation::new("Tj", vec![Object::string_literal("8.91")]),
            Operation::new("Tf", vec!["F2".into(), 12.into()]),
            Operation::new("Tj", vec![Object::string_literal("6")]),
            Operation::new("Tf", vec!["F1".into(), 12.into()]),
            Operation::new("Tj", vec![Object::string_literal("1.19")]),
            Operation::new("ET", vec![]),
        ];
        let content = Content { operations: ops };
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content.encode().unwrap()));
        let page = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages_id, "Contents" => content_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! {
                "Font" => dictionary! { "F1" => helv, "F2" => sym },
            },
        });
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1,
            }),
        );
        let catalog = doc.add_object(dictionary! {
            "Type" => "Catalog", "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog);
        let mut out = Vec::new();
        doc.save_to(&mut out).unwrap();
        out
    }

    #[test]
    fn a_repaired_copy_reads_the_sign_in_every_reader_here() {
        let pdf = advent_pdf();
        let before = crate::skills::read_papers::pdf_text(&pdf).unwrap();
        assert!(before.contains("8.9161.19"), "{before:?}");
        let fixed = repair(&pdf).unwrap().expect("the font is in the table");
        assert_eq!(fixed.fonts, BTreeSet::from(["AdvPS586B".to_owned()]));
        let after = crate::skills::read_papers::pdf_text(&fixed.bytes).unwrap();
        assert!(after.contains("8.91±1.19"), "{after:?}");
        // A file with no font the table knows is not copied.
        let mut plain = Document::load_mem(&pdf).unwrap();
        for o in plain.objects.values_mut() {
            if let Object::Dictionary(d) = o
                && d.get(b"BaseFont")
                    .is_ok_and(|b| b.as_name().is_ok_and(|n| n.ends_with(b"586B")))
            {
                d.set("BaseFont", "Times-Roman");
            }
        }
        let mut out = Vec::new();
        plain.save_to(&mut out).unwrap();
        assert!(repair(&out).unwrap().is_none());
        assert!(repair(b"%PDF-1.7 not a pdf").is_err());
    }

    #[test]
    fn a_wrong_map_keeps_its_other_codes() {
        let mut doc = Document::load_mem(&advent_pdf()).unwrap();
        let old = doc.add_object(Stream::new(
            Dictionary::new(),
            b"2 beginbfchar\n<36> <0036>\n<37> <00E9>\nendbfchar\n".to_vec(),
        ));
        for o in doc.objects.values_mut() {
            if let Object::Dictionary(d) = o
                && d.get(b"BaseFont")
                    .is_ok_and(|b| b.as_name().is_ok_and(|n| n.ends_with(b"586B")))
            {
                d.set("ToUnicode", old);
            }
        }
        let mut pdf = Vec::new();
        doc.save_to(&mut pdf).unwrap();
        let fixed = repair(&pdf).unwrap().unwrap();
        let doc = Document::load_mem(&fixed.bytes).unwrap();
        let font = (doc.objects.values())
            .filter_map(|o| o.as_dict().ok())
            .find(|d| {
                d.get(b"BaseFont")
                    .is_ok_and(|b| b.as_name().is_ok_and(|n| n.ends_with(b"586B")))
            })
            .unwrap();
        let map = doc
            .get_object(font.get(b"ToUnicode").unwrap().as_reference().unwrap())
            .and_then(Object::as_stream)
            .map(|s| old_map(s).unwrap())
            .unwrap();
        assert_eq!(map[&0x36], "±");
        assert_eq!(map[&0x37], "é");
    }
}
