//! Citations in a reader's answer and the check of each quote against the span it cites.

use std::{borrow::Cow, cell::OnceCell, sync::LazyLock};

use regex::{Captures, Match, Regex};

use super::{Doc, Range};
use crate::skills::{
    ask_docs,
    read_papers::{self, Held},
    web_answer,
};

/// What one quote's citation came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CiteResult {
    /// The quote is on the cited span.
    Matched,
    /// The quote is in no document.
    NotFound,
    /// The quote is in the text, but not where it was cited: this range is the first place.
    FoundElsewhere(Range),
}

/// One quote of an answer, and what its citation came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    /// The quote, as the answer wrote it.
    pub quote: String,
    /// The position in the documents of the one the citation names; none when it names none.
    pub doc: Option<usize>,
    /// The place the citation names, as a note says it ("on p. 12").
    pub place: String,
    /// What the citation came to, or why it could not be checked ("no page given").
    pub result: Result<CiteResult, String>,
    /// Where to look for a checked quote: its own range when it was found (on the cited span, or
    /// elsewhere), else the span its citation names. None when it was not checked.
    pub at: Option<Range>,
}

/// The result of checking an answer's quotes: one verdict each, the notes for the user built from
/// them, and the counts the trace keeps. `ran` is false when there was nothing the check could
/// run on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Checked {
    /// The verdict of each quote of the answer, in order.
    pub results: Vec<Verdict>,
    /// One note per quote that was not matched on its cited span, or had no citation.
    pub notes: Vec<String>,
    /// Quotes with a citation.
    pub cited: usize,
    /// Of those, quotes matched on their cited span.
    pub matched: usize,
    /// The check ran on at least one cited quote.
    pub ran: bool,
}

/// A citation as the reader writes it, 1-based pages or printed labels, or a part by its label:
/// "[p. 12]", "[pp. 12-13]", "[B, p. iv]", "[p. F-3]", "[§4.1]", "[Section 4.1]", "[B, Table 3]". What
/// follows a page after a comma is the section the reader names ("[p. 12, Section 3]"): the page
/// is the span.
static CITE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\[(?:([A-Z]{1,2}),\s*)?(?:pp?\.\s*([A-Z]-[0-9]+|[0-9A-Za-z]+)(?:\s*[\-\u{2013}]\s*([A-Z]-[0-9]+|[0-9A-Za-z]+))?(?:,[^\[\]]*)?|(§\s*[0-9A-Z][0-9.]*[a-z]?|[A-Z][a-z]+\s+(?:[0-9]+|[A-Z])[0-9.]*[a-z]?))\]",
    )
    .expect("a valid pattern")
});

/// What a quote may hold in brackets that its page does not: "[...]" for words left out, and a
/// letter whose case it changed.
static BRACKETS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[\[(](\.\.\.|\u{2026})[\])]|\[(\p{L})\]").expect("a valid pattern")
});

/// Signs that make a line a formula's, where a hyphen at its end is a minus sign.
pub(super) const FORMULA: [char; 8] = ['=', '+', '\u{2212}', '\u{d7}', '^', '_', '\\', '|'];

/// Checks each quote of `answer` against the span its citation names in `docs` (`sections` are
/// headings and labels with their ranges), with formula characters kept: one verdict each, and
/// the notes built from them. The answer itself is never changed.
pub fn check(answer: &str, docs: &[Doc], sections: &[(String, Range)]) -> Checked {
    let mut out = Checked::default();
    // Made once, and only when a quote cites a place.
    let texts = OnceCell::new();
    let texts = || -> &Vec<Forms> { texts.get_or_init(|| docs.iter().map(forms).collect()) };
    // Made once, and only when a quote is not in a document as written.
    let words = OnceCell::new();
    let words = || -> &Vec<Vec<Word>> {
        words.get_or_init(|| {
            (docs.iter())
                .map(|d| loose_words(&d.text, marked(d)))
                .collect()
        })
    };
    for (quote, after) in web_answer::quoted(answer, web_answer::QUOTE_CHARS) {
        // A quote across paragraphs may carry the block's page marks: they are not the page's words.
        // Markdown emphasis is the answer's, not the page's; an ellipsis, bare or in brackets, is
        // words left out, and a letter in brackets one the answer changed the case of ("[T]he").
        let bare = CITE
            .replace_all(quote, " ")
            .replace("**", "")
            .replace("__", "");
        let bare = BRACKETS.replace_all(&bare, "$1$2");
        let wanted = compared(bare.trim_matches(['*', '_']), true).0;
        let wanted: Vec<&str> = (wanted.split('\u{2026}'))
            .flat_map(|p| p.split("..."))
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .collect();
        if wanted.is_empty() {
            continue;
        }
        let solid: Vec<String> = (wanted.iter())
            .map(|p| unhyphened(&((*p).to_owned(), (0..p.len()).collect())).0)
            .collect();
        let solid: Vec<&str> = solid.iter().map(String::as_str).collect();
        // The cite right after the quote (past bold or italic marks), else the one it ends with, else
        // the one right before it.
        let emphasis = ['*', '_'];
        let after = after.trim_start().trim_start_matches(emphasis).trim_start();
        let at = quote.as_ptr() as usize - answer.as_ptr() as usize;
        let before = (answer[..at].trim_end_matches(['"', '\u{201c}', '\u{201d}', '\u{201e}']))
            .trim_end()
            .trim_end_matches(emphasis)
            .trim_end();
        let cite = (CITE.captures(after))
            .filter(|c| c.get(0).is_some_and(|m| m.start() == 0))
            .or_else(|| ends_with_cite(quote.trim_end()))
            .or_else(|| ends_with_cite(before));
        let mut verdict = Verdict {
            quote: quote.trim().to_owned(),
            doc: None,
            place: String::new(),
            result: Err("no page given".into()),
            at: None,
        };
        if let Some(c) = cite {
            out.cited += 1;
            verdict.place = place(&c);
            // A quote whose citation names no page is looked for on them all.
            let named = spans(&c, docs, sections)
                .or_else(|why| Ok((past_the_end(&c, docs).ok_or(why)?, Vec::new())));
            match named {
                Err(why) => verdict.result = Err(why),
                Ok((d, spans)) => {
                    out.ran = true;
                    let texts = texts();
                    // As written, else over a slip that changes no word that carries meaning (a
                    // dropped "the", a comma, case, emphasis): a quote a word off was "not
                    // found", and the note taught the reader to skip the notes.
                    // A quote with words left out (an ellipsis) is checked as written only.
                    let loose = |marked: bool| match wanted.len() {
                        1 => loose_words(bare.trim_matches(['*', '_']), marked),
                        _ => Vec::new(),
                    };
                    let quote_words = [loose(false), loose(true)];
                    let slipped = |i: usize| {
                        loose_hits(&words()[i], &quote_words[usize::from(marked(&docs[i]))])
                    };
                    let written = |i: usize| {
                        let [plain @ .., last] = &texts[i];
                        (plain.iter().flat_map(|t| hits(t, &wanted))).chain(hits(last, &solid))
                    };
                    let first =
                        |i: usize| (written(i).min()).or_else(|| slipped(i).into_iter().min());
                    // `z` is where the last character starts: the range ends after the whole of
                    // it, which may be more than a byte (€, é, CJK), so it slices the text.
                    let range = |i: usize, (a, z): (usize, usize)| Range {
                        doc: docs[i].index,
                        start: a,
                        end: docs[i].text.ceil_char_boundary(z + 1),
                    };
                    let within =
                        |&(a, z): &(usize, usize)| spans.iter().any(|&(s, e)| s <= a && z < e);
                    let inside =
                        (written(d).find(within)).or_else(|| slipped(d).into_iter().find(within));
                    let elsewhere = || {
                        (0..docs.len())
                            .filter(|&i| i != d)
                            .find_map(|i| Some(range(i, first(i)?)))
                    };
                    verdict.doc = Some(d);
                    let found = match (inside, first(d)) {
                        (Some(_), _) => CiteResult::Matched,
                        (None, Some(hit)) => CiteResult::FoundElsewhere(range(d, hit)),
                        (None, None) => {
                            elsewhere().map_or(CiteResult::NotFound, CiteResult::FoundElsewhere)
                        }
                    };
                    verdict.at = match (found, inside) {
                        (CiteResult::FoundElsewhere(r), _) => Some(r),
                        (_, Some(hit)) => Some(range(d, hit)),
                        (_, None) => (spans.first()).map(|&(a, z)| range(d, (a, z - 1))),
                    };
                    verdict.result = Ok(found);
                }
            }
        }
        out.matched += usize::from(verdict.result == Ok(CiteResult::Matched));
        if let Some(note) = note(&verdict, docs)
            && !out.notes.contains(&note)
        {
            out.notes.push(note);
        }
        out.results.push(verdict);
    }
    out
}

/// The note on `v`, or none when its quote is on the span it cites.
fn note(v: &Verdict, docs: &[Doc]) -> Option<String> {
    let several = docs.len() > 1;
    let why = match &v.result {
        Ok(CiteResult::Matched) => return None,
        Err(why) => format!("not checked: {why}"),
        Ok(CiteResult::NotFound) if several => {
            format!("not found in {}", docs[v.doc?].letter())
        }
        Ok(CiteResult::NotFound) => "not found".into(),
        Ok(CiteResult::FoundElsewhere(r)) => {
            let cited = &docs[v.doc?];
            let doc = docs.iter().find(|d| d.index == r.doc).unwrap_or(cited);
            match doc.index == cited.index {
                true => format!(
                    "found {}, not {}",
                    at(doc, r.start, r.end - 1, several),
                    v.place
                ),
                false => format!(
                    "found {}, not in {}",
                    at(doc, r.start, r.end - 1, true),
                    cited.letter()
                ),
            }
        }
    };
    Some(format!("_Quote \"{}\": {why}._", v.quote))
}

/// The spans the citations in `text` name in `docs`, as `check` reads them; one that names
/// none is left out.
pub fn cited(text: &str, docs: &[Doc], sections: &[(String, Range)]) -> Vec<Range> {
    (CITE.captures_iter(text))
        .filter_map(|c| spans(&c, docs, sections).ok())
        .flat_map(|(d, spans)| {
            let doc = docs[d].index;
            spans
                .into_iter()
                .map(move |(start, end)| Range { doc, start, end })
        })
        .collect()
}

/// A number of an answer that its documents do not back (`misses`).
struct Miss {
    number: String,
    /// Where it is, "on p. 2", when its sentence cites another place; `None` when no document
    /// has it.
    at: Option<String>,
    /// Its sentence cites a place.
    cited: bool,
    /// Its sentence's words, without citations, as a retry is told where it is (`to_fix`).
    said: String,
}

/// The most characters of a sentence a retry is shown (`to_fix`).
const SAID_CHARS: usize = 100;

/// The notes on the numbers of `answer` that its documents do not back: one on the numbers no
/// document's text has, and one on the numbers that are not on the place their sentence cites
/// (a page, or a part of `sections`), saying where they are (`misses`).
pub fn numbers(
    answer: &str,
    docs: &[Doc],
    asked: &str,
    sections: &[(String, Range)],
) -> Vec<String> {
    let (mut nowhere, mut elsewhere): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    for m in misses(answer, docs, asked, sections) {
        let (list, item) = match m.at {
            Some(at) => (&mut elsewhere, format!("{} ({at})", m.number)),
            None => (&mut nowhere, m.number),
        };
        if !list.contains(&item) {
            list.push(item);
        }
    }
    let mut notes = Vec::new();
    if !nowhere.is_empty() {
        let (s, _) = ask_docs::plural(nowhere.len(), "", "");
        notes.push(format!(
            "_Number{s} not found anywhere in the text: {}._",
            nowhere.join(", ")
        ));
    }
    if !elsewhere.is_empty() {
        let (s, _) = ask_docs::plural(elsewhere.len(), "", "");
        notes.push(format!(
            "_Number{s} not on the page its sentence cites: {}._",
            elsewhere.join(", ")
        ));
    }
    notes
}

/// The numbers of `answer` its documents do not back, sentence by sentence: a number a sentence
/// gives must be on the place its citation names (a page, or a part of `sections`). A number
/// found is not proven to be the right one: it is the one the page it cites gives. A sentence
/// with no citation that names a place is checked against every document; a number the user
/// gave in `asked` (the turn's question) is theirs to repeat, and a page the sentence names in words
/// is its place; one the answer worked out from two numbers it gave that are on their places
/// (`worked_out`) is checked by that sum, and one that says its place's own in another form or
/// follows from it (`follows`) by that. What comes after a sentence changes nothing about it: a
/// streaming answer is checked again at each sentence's end, and one that passed must still pass.
/// A wrong number from another page passed while any page had it (the mutation check, 7 Dec: 142
/// of 152).
fn misses(answer: &str, docs: &[Doc], asked: &str, sections: &[(String, Range)]) -> Vec<Miss> {
    static PAGE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)\b(?:page|seite)\s+[0-9]+\b|\b(?:(?:pages|seiten)\s+|pp?\.\s*)[0-9]+(?:\s*(?:,|[\-\u{2013}]|to|and|&|bis|und)\s*[0-9]+\b)*",
        )
        .expect("a valid pattern")
    });
    let all = OnceCell::new();
    let all = || -> &String {
        all.get_or_init(|| {
            let texts: Vec<&str> = docs.iter().map(|d| d.text.as_str()).collect();
            format!("{}\n{asked}", texts.join("\n"))
        })
    };
    let held = OnceCell::new();
    let held = || -> &Held { held.get_or_init(|| Held::of(all())) };
    let pieces = sentences(answer);
    // The numbers each sentence so far gives that are where it says: what a sum may be worked from.
    let mut found: Vec<Vec<f64>> = Vec::new();
    let mut out = Vec::new();
    for (k, piece) in pieces.iter().enumerate() {
        // A citation right after the sentence's stop is the sentence's, and not the next's.
        let next = pieces.get(k + 1).map_or("", |p| leading_cites(p));
        let own = match k {
            0 => piece,
            _ => (piece.trim_start())
                .strip_prefix(leading_cites(piece))
                .unwrap_or(""),
        };
        let bare = CITE.replace_all(piece, " ").into_owned();
        let given = PAGE.replace_all(&bare, " ");
        let gives = read_papers::unchecked(&given, "");
        if gives.is_empty() {
            continue;
        }
        let cites: Vec<_> = (CITE.captures_iter(own).chain(CITE.captures_iter(next)))
            .filter_map(|c| spans(&c, docs, sections).ok())
            .collect();
        // The text its numbers must be in.
        let place = (!cites.is_empty()).then(|| {
            let mut text = String::from(asked);
            for (d, spans) in &cites {
                for &(a, z) in spans {
                    text.push('\n');
                    text.push_str(docs[*d].text.get(a..z).unwrap_or_default());
                }
            }
            text
        });
        let missing = match &place {
            Some(text) => read_papers::missing(&given, &Held::of(text)),
            None => read_papers::missing(&given, held()),
        };
        found.push(
            (gives.iter())
                .filter(|n| !missing.contains(n))
                .filter_map(|n| n.parse().ok())
                .collect(),
        );
        if missing.is_empty() {
            continue;
        }
        let words = bare.split_whitespace().collect::<Vec<_>>().join(" ");
        let words = words.trim_matches(['"', '\u{201c}', '\u{201d}', '.', '!', '?', ' ']);
        let mut said: String = words.chars().take(SAID_CHARS).collect();
        if said.len() < words.len() {
            said.push_str("...");
        }
        let place_of = place.as_deref().unwrap_or_else(|| all());
        for number in missing {
            if worked_out(&number, &bare, &found) || follows(&number, &bare, place_of, all()) {
                continue;
            }
            let at = match place.is_some() && (number.len() == 1 || held().has(&number)) {
                true => found_at(&number, docs),
                false => None,
            };
            out.push(Miss {
                number,
                at,
                cited: place.is_some(),
                said: said.clone(),
            });
        }
    }
    out
}

/// What a retry of `answer` must fix (C2), said plainly for the model: each quote that is not on
/// the place it cites (`check`), and each number of a sentence that cites a place the number is
/// not on (`misses`), and each citation of a page past the last (`past_the_end`), which leads the
/// reader nowhere. A number of a sentence that cites nothing gets the note alone (`numbers`): it
/// may be the model's own knowledge, which a chat on documents may still give.
pub fn to_fix(
    answer: &str,
    docs: &[Doc],
    asked: &str,
    sections: &[(String, Range)],
) -> Vec<String> {
    let checked = check(answer, docs, sections);
    let quotes = (checked.results.iter())
        .filter(|v| {
            matches!(
                v.result,
                Ok(CiteResult::NotFound | CiteResult::FoundElsewhere(_))
            )
        })
        .filter_map(|v| note(v, docs))
        .map(|n| n.trim_matches('_').trim_end_matches('.').to_owned());
    let numbers = (misses(answer, docs, asked, sections).into_iter())
        .filter(|m| m.cited)
        .map(|m| match m.at {
            Some(at) => format!(
                "\"{}\" gives {}, which is not on the page it cites; it is {at}",
                m.said, m.number
            ),
            None => format!(
                "\"{}\" gives {}, which is in none of the documents",
                m.said, m.number
            ),
        });
    let pages = CITE.captures_iter(answer).filter_map(|c| {
        let d = &docs[past_the_end(&c, docs)?];
        let whose = match docs.len() {
            1 => "the document".to_owned(),
            _ => format!("document {}", d.letter()),
        };
        Some(format!(
            "{} names no page: {whose} has {}",
            &c[0],
            d.pages.len()
        ))
    });
    let mut out: Vec<String> = Vec::new();
    for problem in quotes.chain(numbers).chain(pages) {
        if !out.contains(&problem) {
            out.push(problem);
        }
    }
    out
}

/// What is still wrong with a retried `answer` (C2), in one line for the user: the quotes and the
/// numbers that are not on the places it cites, or the page it cites that is not there.
pub fn not_found(
    answer: &str,
    docs: &[Doc],
    asked: &str,
    sections: &[(String, Range)],
) -> Option<String> {
    let mut items: Vec<String> = (check(answer, docs, sections).results.into_iter())
        .filter(|v| {
            matches!(
                v.result,
                Ok(CiteResult::NotFound | CiteResult::FoundElsewhere(_))
            )
        })
        .map(|v| {
            let mut quote: String = v.quote.chars().take(SAID_CHARS).collect();
            if quote.len() < v.quote.len() {
                quote.push_str("...");
            }
            format!("\"{quote}\"")
        })
        .collect();
    let quotes = items.concat();
    for m in misses(answer, docs, asked, sections) {
        let written = read_papers::as_written(&m.number, answer).unwrap_or(&m.number);
        if m.cited && !quotes.contains(written) && !items.iter().any(|i| i == written) {
            items.push(written.to_owned());
        }
    }
    if let Some((last, rest)) = items.split_last() {
        let list = match rest {
            [] => last.clone(),
            _ => format!("{} and {last}", rest.join(", ")),
        };
        return Some(format!(
            "Larch could not find {list} on the page the answer cites."
        ));
    }
    let past = (CITE.captures_iter(answer)).find(|c| past_the_end(c, docs).is_some())?;
    Some(format!(
        "The answer cites a page that is not there: {}.",
        &past[0]
    ))
}

/// Whether `text` cites a place.
pub(crate) fn cites(text: &str) -> bool {
    CITE.is_match(text)
}

/// `text` without what only says that the documents, pages or sources do not show or answer it, up
/// to the next comma, each with its citations: what a retry still answers. A model told to take its
/// numbers from the page or say that the documents do not show it writes "The documents do not show
/// it [1]." too, which backs nothing.
pub(crate) fn answers(text: &str) -> Cow<'_, str> {
    static GIVES_UP: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?xi) [^.,;!?\n\[\]]* \b(?:documents?|files?|pages?|sources?)(?:\s+\w+)?
            \s+(?:do|does)(?:\s+not|n['\u{2019}]t)
            \s+(?:answer|contain|give|mention|provide|say|show|specify|state)\b
            [^.,;!?\n\[\]]* [.!?]? (?:\s*\[[^\]\n]*\])*",
        )
        .expect("a valid pattern")
    });
    GIVES_UP.replace_all(text, "")
}

/// The end of the part of `text`, an answer as it streams, whose sentences are whole: each
/// sentence's stop, the citations after it and the space after those, once the next sentence
/// has begun. Its sentences can be checked (`to_fix`): a citation after a stop may still come.
pub fn settled(text: &str) -> usize {
    // A citation still being written is no citation yet: its "p." is not a stop.
    let text = match text.rfind('[') {
        Some(i) if !text[i..].contains(']') => &text[..i],
        _ => text,
    };
    let pieces = sentences(text);
    let mut end = 0;
    let mut at = 0;
    for (k, piece) in pieces.iter().enumerate() {
        at += piece.len();
        let Some(next) = pieces.get(k + 1) else {
            break;
        };
        // The next sentence's own words have begun after its leading citations and spaces.
        let cites = leading_cites(next);
        let lead = next.len() - next.trim_start().len() + cites.len();
        let rest = &next[lead..];
        let begun = rest.trim_start();
        if !begun.is_empty() && !begun.starts_with('[') {
            end = at + lead + (rest.len() - begun.len());
        }
    }
    end
}

/// Whether `sentence`, with the citations after it, cites a place of `docs` and every number it
/// gives is on it: what it says is the documents', not the model's own memory.
pub(crate) fn on_its_place(sentence: &str, docs: &[Doc], sections: &[(String, Range)]) -> bool {
    CITE.captures_iter(sentence)
        .any(|c| spans(&c, docs, sections).is_ok())
        && misses(sentence, docs, "", sections).is_empty()
}

/// `text` without its citations.
pub(crate) fn uncited(text: &str) -> String {
    CITE.replace_all(text, " ").into_owned()
}

/// The sentences of `text`, each with the citations written after its stop.
pub(crate) fn cited_sentences(text: &str) -> Vec<String> {
    let pieces = sentences(text);
    (pieces.iter().enumerate())
        .map(|(k, piece)| match pieces.get(k + 1) {
            Some(next) => format!("{piece} {}", leading_cites(next)),
            None => (*piece).to_owned(),
        })
        .collect()
}

/// `answer`, ask_docs's on `docs` read by parts (`[a.pdf, p. 3]`, `[a.pdf, p. 3; b.pdf, p. 9]`
/// as `ask_docs::with_pages` writes them), with each citation of a page of one of `docs` as the
/// chat writes its own: `[p. 3]`, or `[B, p. 9]` when there are several. Those are the
/// citations the app shows as pills and `check` and `numbers` read: a long document's answer
/// had neither (the ease and speed report, 7 Dec). A citation of a line (`notes.md:7`), or of
/// a file not in `docs`, stays as it is. Both count pages from 1 by the text's page breaks.
pub fn lettered(answer: &str, docs: &[Doc]) -> String {
    let several = docs.len() > 1;
    let page = |part: &str| {
        let (file, page) = part.rsplit_once(", p. ")?;
        let n = page.parse::<usize>().ok()?;
        let doc = docs.iter().find(|d| d.name == file)?;
        Some(match several {
            true => format!("{}, p. {n}", doc.letter()),
            false => format!("p. {n}"),
        })
    };
    ask_docs::bracketed(answer, |inner| {
        let parts: Vec<&str> = inner.split("; ").collect();
        parts.iter().any(|p| page(p).is_some()).then(|| {
            let shown: Vec<String> = (parts.iter())
                .map(|p| page(p).unwrap_or_else(|| (*p).to_owned()))
                .collect();
            // One citation a bracket, as the chat cites.
            (shown.join("] ["), 0)
        })
    })
    .0
}

/// Where the first document page that has `number` is: "on p. 5", "in B on p. 5". A lone digit is
/// a result ("5%"), so it is one on that page too: a "5" is on most.
fn found_at(number: &str, docs: &[Doc]) -> Option<String> {
    let several = docs.len() > 1;
    let result = (number.len() == 1).then(|| {
        Regex::new(&format!(
            r"(?i)(?:^|[^0-9.,]){number}\s*(?:%|\x{{d7}}|x\b|per\s?cent)"
        ))
        .expect("a digit in a valid pattern")
    });
    for doc in docs {
        for p in &doc.pages {
            let text = doc.text.get(p.start..p.end).unwrap_or_default();
            let has = match &result {
                Some(result) => result.is_match(text),
                None => Held::of(text).has(number),
            };
            if p.start < p.end && has {
                return Some(at(doc, p.start, p.end - 1, several));
            }
        }
    }
    // Over a page's end, or in what the user said.
    result.is_none().then(|| "elsewhere".into())
}

/// `text` cut into sentences for the number check: at a stop, "!" or "?" before a space or the
/// end, and at a line break, but never inside a citation ("[p. 12]" holds a stop and a space).
fn sentences(text: &str) -> Vec<&str> {
    let cites: Vec<(usize, usize)> = CITE.find_iter(text).map(|m| (m.start(), m.end())).collect();
    let (mut out, mut start) = (Vec::new(), 0);
    for (i, c) in text.char_indices() {
        let then_space = || {
            text[i + c.len_utf8()..]
                .chars()
                .next()
                .is_none_or(char::is_whitespace)
        };
        let ends = match c {
            '\n' => true,
            '.' | '!' | '?' => then_space(),
            // A quote that is the whole sentence ends after its closing mark: `"... a month." [p. 1]`.
            '"' | '\u{201c}' | '\u{201d}' => text[..i].ends_with(['.', '!', '?']) && then_space(),
            _ => false,
        };
        if ends && !cites.iter().any(|&(a, z)| a <= i && i < z) {
            out.push(&text[start..=i]);
            start = i + 1;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// The citations `piece` opens with, past spaces: a citation written after its sentence's stop.
fn leading_cites(piece: &str) -> &str {
    let rest = piece.trim_start();
    let mut end = 0;
    for m in CITE.find_iter(rest) {
        if rest[end..m.start()].trim().is_empty() {
            end = m.end();
        } else {
            break;
        }
    }
    &rest[..end]
}

/// The sentences with numbers `worked_out` pairs up: the one checked and the two before it. The
/// numbers of a whole answer give any number by some pair.
const WORKED_FROM: usize = 3;

/// Whether `number`, as the last sentence of `found` writes it, is what two numbers of its last
/// sentences (`WORKED_FROM`) give by one step of arithmetic, to the digits it is written with:
/// their sum, difference, product, ratio, or the ratio or change as a percentage ("rose 18%" from
/// 4.2 and 4.956); or, in a sentence `said` of months, weeks or years, one of `found` over the year's
/// 12 months or 52 weeks ("$1,200 a month, or $14,400 a year"). A wrong sum is still missing.
// ponytail: one step from two numbers; a total of three is still noted. Chain steps when the note
// is seen on a right answer.
fn worked_out(number: &str, said: &str, found: &[Vec<f64>]) -> bool {
    static RATE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:years?|yearly|annual|annually|months?|monthly|weeks?|weekly)\b")
            .expect("a valid pattern")
    });
    let Ok(n) = number.parse::<f64>() else {
        return false;
    };
    let close = |x: f64| x.is_finite() && (x.abs() - n).abs() <= half_a_digit(number);
    let rated = RATE.is_match(said)
        && (found.iter().flatten()).any(|a| {
            [a * 12.0, a / 12.0, a * 52.0, a / 52.0]
                .into_iter()
                .any(close)
        });
    let near: Vec<f64> = (found[found.len().saturating_sub(WORKED_FROM)..].iter())
        .flatten()
        .copied()
        .collect();
    rated
        || (near.iter().enumerate()).any(|(i, &a)| {
            (near[i + 1..].iter()).any(|&b| {
                let steps = [
                    a + b,
                    a - b,
                    a * b,
                    a / b,
                    b / a,
                    a / b * 100.0,
                    b / a * 100.0,
                    (a - b) / b * 100.0,
                    (b - a) / a * 100.0,
                ];
                steps.into_iter().any(close)
            })
        })
}

/// Half of the last digit `number` is written to: what rounding to it may move a value by.
fn half_a_digit(number: &str) -> f64 {
    let decimals = number.split_once('.').map_or(0, |(_, d)| d.len());
    0.5 * 0.1f64.powi(decimals as i32)
}

/// Whether `number`, of the sentence `said`, says what `place`, the text its numbers must be in,
/// gives another way: a number spelled out there ("ninety days"); a year that is one there plus or
/// less a stated time ("five years" from 2023); a figure in millions, say, of one there written
/// in full, or in the units the documents (`all`) say their tables are in ("in thousands"); or one
/// written in full of one there in thousands or millions ("128K").
fn follows(number: &str, said: &str, place: &str, all: &str) -> bool {
    spelled(number, said, place)
        || years_on(number, said, place)
        || in_units(number, said, place, all)
        || in_full(number, place)
}

/// Number words under a hundred: the tens, and the ones below twenty by their value.
const TENS: [&str; 8] = [
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const ONES: [&str; 19] = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

/// A number below a hundred in words, as a pattern matches it ("thirty-six").
static WORDS: LazyLock<String> = LazyLock::new(|| {
    let (tens, ones) = (TENS.join("|"), ONES.join("|"));
    format!(r"(?:{tens})(?:[\s-](?:{ones}))?|{ones}")
});

/// The value of `word`, digits or a match of `WORDS`.
fn small(word: &str) -> Option<u32> {
    if let Ok(n) = word.parse() {
        return Some(n);
    }
    let one = |w: &str| ONES.iter().position(|o| w.eq_ignore_ascii_case(o));
    let ten = |w: &str| TENS.iter().position(|t| w.eq_ignore_ascii_case(t));
    let mut parts = word.split(|c: char| c == '-' || c.is_whitespace());
    let first = parts.next()?;
    let value = match ten(first) {
        Some(t) => (t + 2) * 10 + parts.next().and_then(one).map_or(0, |o| o + 1),
        None => one(first)? + 1,
    };
    u32::try_from(value).ok()
}

/// Whether `place` spells out `number`, a whole one below a hundred, of the same thing as the
/// sentence `said`: the word after both is one ("90 days", "ninety (90) days", "5%").
fn spelled(number: &str, said: &str, place: &str) -> bool {
    static WORD: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(&format!(
            r"(?i)\b({}|[0-9]{{1,2}})\b\s*(?:\([0-9]{{1,3}}%?\))?[\s-]*(%|per\s?cent|[a-z]+)",
            *WORDS
        ))
        .expect("a valid pattern")
    });
    let Some(n) = number.parse().ok().filter(|n| (1..100).contains(n)) else {
        return false;
    };
    let after = |c: &Captures| match c[2]
        .to_lowercase()
        .replace(char::is_whitespace, "")
        .as_str()
    {
        "%" => "percent".to_owned(),
        word => word.trim_end_matches('s').to_owned(),
    };
    let digits = |c: &Captures| c[1].starts_with(|c: char| c.is_ascii_digit());
    let of: Vec<String> = (WORD.captures_iter(said))
        .filter(|c| &c[1] == number)
        .map(|c| after(&c))
        .collect();
    (WORD.captures_iter(place))
        .any(|c| !digits(&c) && small(&c[1]) == Some(n) && of.contains(&after(&c)))
}

/// Whether `number` is a year that lies a time stated in `said` or `place` from a year of either:
/// "began in 2023" with "a five-year term" gives 2028, and 18 months from 2023 end in 2024 or 2025.
/// A year apart must be said by `said` itself: most contracts' pages say "one year" somewhere.
fn years_on(number: &str, said: &str, place: &str) -> bool {
    static YEAR: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\b(?:1[89]|2[01])[0-9]{2}\b").expect("a valid pattern"));
    static TIME: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(&format!(
            r"(?i)\b({}|[0-9]{{1,3}})\s*(?:\([0-9]{{1,3}}\))?[\s-]*(?:[a-z]+\s+)?(year|month)s?\b",
            *WORDS
        ))
        .expect("a valid pattern")
    });
    if !YEAR.is_match(number) {
        return false;
    }
    let Ok(year) = number.parse::<u32>() else {
        return false;
    };
    let gaps: Vec<u32> = [said, place]
        .into_iter()
        .flat_map(|t| YEAR.find_iter(t))
        .filter_map(|m| Some(m.as_str().parse::<u32>().ok()?.abs_diff(year)))
        .filter(|&gap| gap > 0)
        .collect();
    let stated = |c: Captures| {
        let n = small(&c[1])?;
        Some(match c[2].eq_ignore_ascii_case("year") {
            true => (n, n),
            false => (n / 12, n.div_ceil(12)),
        })
    };
    if gaps.is_empty() {
        return false;
    }
    let lies = |text: &str, least: u32| {
        (TIME.captures_iter(text).filter_map(stated))
            .any(|(a, z)| (gaps.iter()).any(|&g| g >= least && (g == a || g == z)))
    };
    lies(said, 1) || lies(place, 2)
}

/// Whether `said` gives `number` in thousands, millions, billions or trillions and `place` has it,
/// to the digits it is written with, in full or in the units `all` says its tables are in.
fn in_units(number: &str, said: &str, place: &str, all: &str) -> bool {
    static UNIT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)([0-9][0-9,]*(?:\.[0-9]+)?)[\s-]*(thousand|million|billion|trillion)\b")
            .expect("a valid pattern")
    });
    static TABLES: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\bin (thousand|million|billion)s\b").expect("a valid pattern")
    });
    static NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[0-9][0-9,]*(?:\.[0-9]+)?").expect("a valid pattern"));
    let size = |unit: &str| match unit.to_ascii_lowercase().as_str() {
        "thousand" => 1e3,
        "million" => 1e6,
        "billion" => 1e9,
        _ => 1e12,
    };
    let Some((n, unit)) = (UNIT.captures_iter(said))
        .find(|c| c[1].replace(',', "") == number)
        .and_then(|c| Some((number.parse::<f64>().ok()?, size(&c[2]))))
    else {
        return false;
    };
    let mut scales = vec![1.0];
    scales.extend(TABLES.captures_iter(all).map(|c| size(&c[1])));
    scales.sort_by(f64::total_cmp);
    scales.dedup();
    (NUMBER.find_iter(place))
        .filter_map(|m| m.as_str().replace(',', "").parse::<f64>().ok())
        .any(|x| (scales.iter()).any(|s| (x * s / unit - n).abs() <= half_a_digit(number)))
}

/// Whether `place` has `number` in thousands, millions, billions or trillions: "128,000" of its
/// "128K", "4500000" of its "$4.5 million".
fn in_full(number: &str, place: &str) -> bool {
    static SHORT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)\b([0-9][0-9,]*(?:\.[0-9]+)?)[\s-]*(k|m|mn|b|bn|tn|thousand|million|billion|trillion)\b",
        )
        .expect("a valid pattern")
    });
    let Some(n) = number.parse::<f64>().ok().filter(|n| *n >= 1e3) else {
        return false;
    };
    (SHORT.captures_iter(place)).any(|c| {
        let size = match c[2].to_ascii_lowercase().as_bytes()[0] {
            b'k' => 1e3,
            b't' if c[2].eq_ignore_ascii_case("thousand") => 1e3,
            b'm' => 1e6,
            b'b' => 1e9,
            _ => 1e12,
        };
        (c[1].replace(',', "").parse::<f64>()).is_ok_and(|x| (x * size - n).abs() < 0.5)
    })
}

/// The document (its position in `docs`) and the byte ranges citation `c` names, or why it
/// names none it can be checked on.
fn spans(
    c: &Captures,
    docs: &[Doc],
    sections: &[(String, Range)],
) -> Result<(usize, Vec<(usize, usize)>), String> {
    let cite = &c[0];
    let d = match c.get(1) {
        Some(letter) => docs.iter().position(|d| d.letter() == letter.as_str()),
        None if docs.len() == 1 => Some(0),
        None => return Err(format!("{cite} names no document")),
    };
    let d = d.ok_or_else(|| format!("cannot find {cite}"))?;
    let doc = &docs[d];
    let spans: Vec<(usize, usize)> = match (c.get(2), c.get(4)) {
        (Some(from), _) => {
            // A number is the page's place, from 1; one past the last page, and anything else, is
            // the label a page prints.
            let page = |x: &str| {
                let place = x.parse::<usize>().ok().and_then(|n| n.checked_sub(1));
                (place.filter(|&i| i < doc.pages.len())).or_else(|| {
                    (doc.pages.iter()).position(|p| {
                        (p.label.as_deref()).is_some_and(|l| l.eq_ignore_ascii_case(x))
                    })
                })
            };
            let to = c.get(3).unwrap_or(from);
            (std::iter::once((from.as_str(), to.as_str())).chain(more_pages(c)))
                .filter_map(|(a, z)| match (page(a), page(z)) {
                    (Some(a), Some(z)) if a <= z => Some((doc.pages[a].start, doc.pages[z].end)),
                    _ => None,
                })
                .collect()
        }
        (None, Some(label)) => {
            let label = part(label.as_str());
            (sections.iter())
                .filter(|(name, r)| {
                    let rest = part(name);
                    r.doc == doc.index
                        && (rest.strip_prefix(&label))
                            .is_some_and(|rest| !rest.starts_with(char::is_alphanumeric))
                })
                .map(|(_, r)| (r.start, r.end))
                .collect()
        }
        (None, None) => Vec::new(),
    };
    if spans.is_empty() {
        return Err(format!("cannot find {cite}"));
    }
    // A page with no text (a scan) proves nothing either way.
    if (spans.iter()).all(|&(s, e)| doc.text.get(s..e).is_none_or(|t| t.trim().is_empty())) {
        return Err(format!("{cite} has no text"));
    }
    Ok((d, spans))
}

/// The pages citation `c` names after its first, "3" and "5-6" in "[pp. 1, 3, 5-6]", each as its
/// first and last. What else follows a comma is a section.
fn more_pages<'a>(c: &Captures<'a>) -> impl Iterator<Item = (&'a str, &'a str)> {
    static PAGES: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^\s*(?:and\s+|&\s*)?(?:pp?\.\s*)?([0-9]+)(?:\s*[\-\u{2013}]\s*([0-9]+))?\s*$")
            .expect("a valid pattern")
    });
    let whole = c.get(0).expect("a whole match");
    let first = c.get(3).or(c.get(2)).map_or(whole.end(), |m| m.end());
    let rest = whole.as_str()[first - whole.start()..].trim_end_matches(']');
    rest.split(',').filter_map(|part| {
        let p = PAGES.captures(part)?;
        let from = p.get(1)?;
        Some((from.as_str(), p.get(2).unwrap_or(from).as_str()))
    })
}

/// The citation that `text` ends with.
fn ends_with_cite(text: &str) -> Option<Captures<'_>> {
    (CITE.captures_iter(text).last()).filter(|c| c.get(0).is_some_and(|m| m.end() == text.len()))
}

/// The document (its position in `docs`) whose pages citation `c` counts past, when no page prints
/// the number it gives either: a citation of a page that is not there. A part or a label that is
/// not found is no such one, as `map::labels` may miss it.
fn past_the_end(c: &Captures, docs: &[Doc]) -> Option<usize> {
    let d = match c.get(1) {
        Some(letter) => (docs.iter()).position(|d| d.letter() == letter.as_str())?,
        None => (docs.len() == 1).then_some(0)?,
    };
    let pages = docs[d].pages.len();
    let over = |m: Match| m.as_str().parse::<usize>().is_ok_and(|n| n > pages);
    let past = over(c.get(2)?) || c.get(3).is_some_and(over);
    (past && spans(c, docs, &[]).is_err()).then_some(d)
}

/// A part's label as a citation and a heading are compared: lower case, without "§" or
/// "section" before it or a full stop after it ("4.1", "table 3").
fn part(label: &str) -> String {
    let l = label.trim().to_lowercase();
    let l = (l.strip_prefix('§').or_else(|| l.strip_prefix("section"))).unwrap_or(&l);
    l.trim().trim_end_matches('.').to_string()
}

/// The span citation `c` names, as a note says it: "on pp. 12-13", "on pp. 1, 3", "in Table 3".
fn place(c: &Captures) -> String {
    let Some(from) = c.get(2) else {
        return format!("in {}", c.get(4).map_or("", |l| l.as_str()));
    };
    let to = c.get(3).unwrap_or(from);
    let pages: Vec<String> = std::iter::once((from.as_str(), to.as_str()))
        .chain(more_pages(c))
        .map(|(a, z)| match a == z {
            true => a.to_owned(),
            false => format!("{a}-{z}"),
        })
        .collect();
    let s = match pages.len() == 1 && c.get(3).is_none() {
        true => "",
        false => "p",
    };
    format!("on p{s}. {}", pages.join(", "))
}

/// Where bytes `a` to `z` of `doc` are: "on p. 3", "on pp. 3-4", and "in B on p. 3" when
/// `named`.
fn at(doc: &Doc, a: usize, z: usize, named: bool) -> String {
    let (a, z) = (doc.page_of(a) + 1, doc.page_of(z) + 1);
    let pages = match a == z {
        true => format!("p. {a}"),
        false => format!("pp. {a}-{z}"),
    };
    match named {
        true => format!("in {} on {pages}", doc.letter()),
        false => format!("on {pages}"),
    }
}

/// The most bytes an ellipsis in a quote stands for: its parts must be this close on the page.
const ELLIPSIS_GAP: usize = 2_000;

/// A text as a quote is looked for in it, each with the offsets it came from: with the hyphen of a
/// word broken at a line's end dropped, with it kept (`compared`), and with no hyphen inside a word
/// (`unhyphened`), for a quote that has both ("pre-training" and "information", each broken).
type Forms = [(String, Vec<usize>); 3];

fn forms(doc: &Doc) -> Forms {
    let kept = compared(&doc.text, false);
    let solid = unhyphened(&kept);
    [compared(&doc.text, true), kept, solid]
}

/// `text`, as `compared` made it, without the hyphens between two letters.
fn unhyphened((text, from): &(String, Vec<usize>)) -> (String, Vec<usize>) {
    let mut out = (String::with_capacity(text.len()), Vec::new());
    for (i, c) in text.char_indices() {
        let inside = c == '-'
            && text[..i].ends_with(char::is_alphabetic)
            && text[i + 1..].starts_with(char::is_alphabetic);
        if !inside {
            out.0.push(c);
            out.1.extend_from_slice(&from[i..i + c.len_utf8()]);
        }
    }
    out
}

/// Each place `quote` is in a text as `compared` made it, as its first and last byte in the text's
/// own offsets. A quote of several parts (an ellipsis between them) is there when they follow each
/// other in order, each within `ELLIPSIS_GAP` of the last. A number at its start without the minus
/// sign it has there is another number.
fn hits<'a>(
    (text, from): &'a (String, Vec<usize>),
    quote: &'a [&'a str],
) -> impl Iterator<Item = (usize, usize)> + 'a {
    let number = quote[0].starts_with(|c: char| c.is_ascii_digit());
    (text.match_indices(quote[0])).filter_map(move |(i, _)| {
        let before = text[..i].strip_suffix(['-', '\u{2212}']);
        if number && before.is_some_and(|b| !b.ends_with(char::is_alphanumeric)) {
            return None;
        }
        let mut end = i + quote[0].len();
        for part in &quote[1..] {
            let window = &text[end..text.floor_char_boundary(end + ELLIPSIS_GAP)];
            end += window.find(part)? + part.len();
        }
        Some((from[i], from[end - 1]))
    })
}

/// A word of a text as the loose quote match reads it, with where it starts and where its last
/// character starts in the text.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Word {
    /// Lower case, a ligature as its letters; a number without its thousands commas.
    text: String,
    /// Its first byte.
    start: usize,
    /// Where its last character starts.
    last: usize,
}

/// Words a loose match passes over: an article dropped or added changes no fact.
const SLIP_WORDS: [&str; 3] = ["a", "an", "the"];

/// Signs a loose match keeps as words of their own: they change what a number means.
const SIGN_WORDS: [char; 6] = ['$', '\u{20ac}', '\u{a3}', '\u{a5}', '\u{20b9}', '%'];

/// The comparison sign that `rest` starts with, as a loose match compares it, and its bytes: "p >
/// 0.05" and "p < 0.05" are opposite claims. "<=" and the other forms fonts give "≤" are one sign.
fn comparison(rest: &str) -> Option<(char, usize)> {
    let sign = rest.chars().next()?;
    let or_equal = rest[sign.len_utf8()..].starts_with('=');
    Some(match sign {
        '<' if or_equal => ('\u{2264}', 2),
        '>' if or_equal => ('\u{2265}', 2),
        '<' | '>' => (sign, 1),
        '\u{2264}' | '\u{2266}' | '\u{2a7d}' => ('\u{2264}', 3),
        '\u{2265}' | '\u{2267}' | '\u{2a7e}' => ('\u{2265}', 3),
        // Much less, much greater, not equal.
        '\u{226a}' | '\u{226b}' | '\u{2260}' => (sign, 3),
        _ => return None,
    })
}

/// Whether `doc`'s stars and underscores may be Markdown emphasis or a redaction ("*****") and
/// not its words: in a text or web page, yes; in a PDF, scan or LaTeX source they are kept, as
/// the exact match keeps them ("*b*", "x_i").
fn marked(doc: &Doc) -> bool {
    matches!(doc.rep, super::Rep::Text | super::Rep::Html)
}

/// The words of `text` as `loose_hits` compares them: runs of letters and digits in lower case,
/// a ligature as its letters; a number with its decimal point, without its thousands commas,
/// and with its minus sign ("-4,210.5" is "-4210.5"); each currency sign, "%", comparison, formula
/// sign (`FORMULA`) and star as a word, less the stars, underscores and quoted lines' ">" of a
/// `marked` text. The articles are left out, and the rest of the punctuation is not words.
fn loose_words(text: &str, marked: bool) -> Vec<Word> {
    let sign = |c: char| {
        SIGN_WORDS.contains(&c)
            || (FORMULA.contains(&c) || c == '*') && !(marked && "*_".contains(c))
    };
    let push = |c: char, word: &mut String| match ligature(c) {
        Some(letters) => word.push_str(letters),
        None => word.extend(c.to_lowercase()),
    };
    let mut out: Vec<Word> = Vec::new();
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let (mut word, mut last) = (String::new(), i);
        // A minus sign starts a number; a hyphen between words ("COVID-19") is not one.
        let minus = matches!(c, '-' | '\u{2212}')
            && chars.peek().is_some_and(|&(_, d)| d.is_ascii_digit())
            && !text[..i].ends_with(char::is_alphanumeric);
        // ">" at the start of a line after the first marks a quoted line, as in Markdown and mail.
        let quoted =
            marked && c == '>' && (text[..i].trim_end_matches([' ', '\t', '>'])).ends_with('\n');
        if minus {
            word.push('-');
        } else if let Some((s, len)) = comparison(&text[i..]).filter(|_| !quoted) {
            word.push(s);
            // The "=" of "<=" is the sign's.
            if len > c.len_utf8() {
                last = i + 1;
                chars.next();
            }
        } else if sign(c) {
            word.push(c);
        } else if c.is_alphanumeric() {
            push(c, &mut word);
        }
        while (minus || c.is_alphanumeric())
            && let Some(&(j, d)) = chars.peek()
        {
            // A comma or point between digits is the number's.
            let joins = matches!(d, ',' | '.')
                && word.ends_with(|c: char| c.is_ascii_digit())
                && text[j + 1..].starts_with(|c: char| c.is_ascii_digit());
            match (d.is_alphanumeric(), joins) {
                (true, _) => push(d, &mut word),
                (false, true) if d == '.' => word.push('.'),
                (false, true) => {}
                (false, false) => break,
            }
            last = j;
            chars.next();
        }
        if !word.is_empty() && !SLIP_WORDS.contains(&word.as_str()) {
            out.push(Word {
                text: word,
                start: i,
                last,
            });
        }
    }
    out
}

/// Each place in `doc` (its `loose_words`) where `quote`'s words come in the same order with
/// nothing between, as `hits` gives a place: its first byte and where its last character starts.
/// A quote of fewer than three words matches nothing: too short to say where it is.
fn loose_hits(doc: &[Word], quote: &[Word]) -> Vec<(usize, usize)> {
    if quote.len() < 3 {
        return Vec::new();
    }
    (doc.windows(quote.len()))
        .filter(|w| w.iter().zip(quote).all(|(a, b)| a.text == b.text))
        .map(|w| (w[0].start, w[w.len() - 1].last))
        .collect()
}

/// Whether `c` is of a script written without spaces: Chinese characters, kana and their marks.
fn unspaced(c: char) -> bool {
    matches!(u32::from(c), 0x3001..=0x30ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff
        | 0xf900..=0xfaff | 0xff00..=0xffef | 0x20000..=0x3ffff)
}

/// `text` as a quote is compared with it: curly quote marks straight, each run of whitespace and
/// line breaks one space (none between two `unspaced` ones), the ends trimmed, and a word that a hyphen breaks at a line end
/// joined, with the hyphen dropped when `drop` and kept when not ("infor-mation" and
/// "state-of-the-art" both read either way). Letters are lower case and a PDF's ligatures
/// (U+FB00 to U+FB06) and a formula's mathematical letters their plain ones, so a quote that
/// starts its sentence anew or a page whose "ffi" is one character still matches (#590 F9). For
/// each byte of the result, the offset in `text` it came from.
pub(crate) fn compared(text: &str, drop: bool) -> (String, Vec<usize>) {
    let (mut out, mut from) = (String::new(), Vec::new());
    let (mut gap, mut glued, mut at) = (false, false, 0);
    // A page break ends a line too.
    let mut lines = text.split_inclusive(['\n', '\x0c']).peekable();
    while let Some(line) = lines.next() {
        let start = at;
        at += line.len();
        let next = lines.peek().copied().unwrap_or("");
        let body = line.trim_end();
        // Only between two letters: before a digit, or on either line of a formula, the hyphen
        // is a minus sign or a range.
        let joins = (body.strip_suffix('-').and_then(|w| w.chars().next_back()))
            .is_some_and(char::is_alphabetic)
            && next.trim_start().starts_with(char::is_alphabetic)
            && !line.contains(FORMULA)
            && !next.contains(FORMULA);
        let body = match joins && drop {
            true => &body[..body.len() - 1],
            false => body,
        };
        // The rest of a broken word starts where its line's indent ends.
        let lead = match glued {
            true => body.len() - body.trim_start().len(),
            false => 0,
        };
        for (i, c) in body[lead..].char_indices() {
            let i = start + lead + i;
            if c.is_whitespace() {
                gap = !out.is_empty();
                continue;
            }
            if gap {
                // Chinese and Japanese have no spaces: a line's end in a sentence is none either.
                if !(unspaced(c) && out.ends_with(unspaced)) {
                    out.push(' ');
                    from.push(i);
                }
                gap = false;
            }
            match c {
                '\u{201c}' | '\u{201d}' | '\u{201e}' => out.push('"'),
                '\u{2010}' | '\u{2011}' => out.push('-'),
                '\u{2018}' | '\u{2019}' => out.push('\''),
                c => match (ligature(c), mathematical(c)) {
                    (Some(letters), _) => out.push_str(letters),
                    (_, Some(letter)) => out.push(letter),
                    _ => out.extend(c.to_lowercase()),
                },
            }
            from.resize(out.len(), i);
        }
        glued = joins;
        if !joins {
            gap = !out.is_empty();
        }
    }
    (out, from)
}

/// The plain letter, in lower case, or digit of a mathematical one (U+1D400 to U+1D7FF: italic,
/// bold and so on), which a formula in a PDF's text mixes with plain ones. Greek ones stay.
fn mathematical(c: char) -> Option<char> {
    // Each style is A to Z, then a to z; each style of digits 0 to 9.
    let of = |first: u8, at: u32| char::from_u32(u32::from(first) + at);
    match u32::from(c) {
        n @ 0x1d400..=0x1d6a3 => of(b'a', (n - 0x1d400) % 52 % 26),
        n @ 0x1d7ce..=0x1d7ff => of(b'0', (n - 0x1d7ce) % 10),
        _ => None,
    }
}

/// The letters of a Latin ligature a PDF's text may carry as one character.
fn ligature(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{fb00}' => "ff",
        '\u{fb01}' => "fi",
        '\u{fb02}' => "fl",
        '\u{fb03}' => "ffi",
        '\u{fb04}' => "ffl",
        '\u{fb05}' | '\u{fb06}' => "st",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folio::{Page, Rep};

    const QUOTE: usize = web_answer::QUOTE_CHARS;

    /// Document `index`, one page per string, with a page break between.
    fn doc(index: usize, pages: &[&str]) -> Doc {
        let (mut text, mut spans) = (String::new(), Vec::new());
        for p in pages {
            let start = text.len();
            text.push_str(p);
            spans.push(Page {
                start,
                end: text.len(),
                label: None,
            });
            text.push('\x0c');
        }
        Doc {
            index,
            name: "a.pdf".into(),
            sha256: String::new(),
            rep: Rep::Pdf,
            text,
            pages: spans,
        }
    }

    /// `c` without its verdicts, which `each_quote_has_its_verdict` reads.
    fn without(c: Checked) -> Checked {
        Checked {
            results: vec![],
            ..c
        }
    }

    fn notes(answer: &str, docs: &[Doc]) -> Vec<String> {
        check(answer, docs, &[]).notes
    }

    /// What only says that the documents do not show it backs nothing, its citation with it; what
    /// the answer does say keeps its own.
    #[test]
    fn a_sentence_that_gives_up_cites_nothing() {
        for gone in [
            "The documents do not show it [p. 1].",
            "Unfortunately, the sources do not answer this question [1, 2].",
            "**The documents do not show the rent. [p. 1]**",
            "The pages don\u{2019}t give it [1][2].",
            "The cited page does not say so [B, p. 3].",
        ] {
            assert!(
                !answers(gone).contains(['[', ']']),
                "{gone}: {}",
                answers(gone)
            );
        }
        for kept in [
            "The rent is $1,850 [p. 1].",
            "The rent is $1,850 [p. 1], though the documents do not show the fee.",
            "The documents do not show the fee, but the rent is $1,850 [p. 1].",
            "The sources do not give the fee. The rent is $1,850 [p. 1].",
            "The study does not show a benefit [p. 1].",
        ] {
            assert!(cites(&answers(kept)), "{kept}: {}", answers(kept));
        }
        assert_eq!(answers("It is so [1]."), "It is so [1].");
    }

    /// True quotes the answer writes its own way still match their page: a lower-case first
    /// letter, an ellipsis, a PDF ligature, bold inside or around the marks, and a cite before the
    /// quote (#590 F9). A quote not on the page is still not found.
    #[test]
    fn a_true_quote_written_the_answers_way_matches() {
        let a = [doc(
            0,
            &[
                "Intro.",
                "The Transformer allows for significantly more parallelization. The e\u{fb03}cient \
                 model reaches a new state of the art.",
            ],
        )];
        let matched = |answer: &str| check(answer, &a, &[]).matched;
        for answer in [
            r#""the Transformer allows for significantly more parallelization" [p. 2]"#,
            r#""The Transformer allows for ... more parallelization" [p. 2]"#,
            "\"The Transformer allows for \u{2026} more parallelization\" [p. 2]",
            r#""The efficient model reaches" [p. 2]"#,
            r#""**reaches a new state of the art**" [p. 2]"#,
            r#"**"reaches a new state of the art"** [p. 2]"#,
            r#"[p. 2] "reaches a new state of the art""#,
        ] {
            assert_eq!(matched(answer), 1, "{answer}");
        }
        assert_eq!(matched(r#""reaches a new state of the sea" [p. 2]"#), 0);
        // An ellipsis's parts out of order, or the cite on the wrong page, are no match.
        assert_eq!(
            matched(r#""more parallelization ... The Transformer" [p. 2]"#),
            0
        );
        assert_eq!(matched(r#""reaches a new state of the art" [p. 1]"#), 0);
    }

    /// A quote that ends in a character of more than one byte (€, a CJK one) ranges over the
    /// whole of it, matched on its page or found elsewhere: `start..end` slices the text and ends
    /// with that character, so the page view can mark it (#590 Mac review).
    #[test]
    fn a_quote_ending_in_a_wide_character_ranges_over_all_of_it() {
        let a = [doc(
            0,
            &[
                "Intro.",
                "The rent is 1200 € a month. 東京は日本の首都で、大きな都市です。",
            ],
        )];
        for (answer, last, result) in [
            ("\"The rent is 1200 €\" [p. 2]", '€', CiteResult::Matched),
            (
                "\"東京は日本の首都で、大きな都市\" [p. 2]",
                '市',
                CiteResult::Matched,
            ),
        ] {
            let c = check(answer, &a, &[]);
            assert_eq!(c.results[0].result, Ok(result), "{answer}");
            let r = c.results[0].at.expect("checked");
            let text = &a[0].text;
            assert!(text.is_char_boundary(r.end), "{answer}: {r:?}");
            assert!(text[r.start..r.end].ends_with(last), "{answer}: {r:?}");
        }
        // Cited on the wrong page: the range it was found at instead.
        let c = check("\"The rent is 1200 €\" [p. 1]", &a, &[]);
        let Ok(CiteResult::FoundElsewhere(r)) = c.results[0].result else {
            panic!("{:?}", c.results[0]);
        };
        assert!(a[0].text[r.start..r.end].ends_with('€'), "{r:?}");
    }

    #[test]
    fn a_page_citation_survives_the_quote_mark_parser() {
        assert_eq!(
            web_answer::quoted(r#""the model learns fast" [p. 12]."#, QUOTE),
            [("the model learns fast", " [p. 12].")]
        );
    }

    #[test]
    fn each_quote_has_its_verdict_and_its_note_is_built_from_it() {
        let a = [
            doc(0, &["Intro.", "The model learns fast."]),
            doc(1, &["Other.", "The rate is 4%."]),
        ];
        let said = r#""The model learns fast" [A, p. 2], "The model learns" [A, p. 1], "The rate is 4%" [A, p. 2], "no such words" [A, p. 1] and "The model learns fast" [B]."#;
        let c = check(said, &a, &[]);
        let results: Vec<_> = c.results.iter().map(|v| v.result.clone()).collect();
        let at = |doc, start, end| Range { doc, start, end };
        assert_eq!(
            results,
            [
                Ok(CiteResult::Matched),
                Ok(CiteResult::FoundElsewhere(at(0, 7, 23))),
                Ok(CiteResult::FoundElsewhere(at(1, 7, 21))),
                Ok(CiteResult::NotFound),
                Err("no page given".into()),
            ]
        );
        // Matched: the quote's own bytes; not found: the cited page; unchecked: none.
        let places: Vec<_> = c.results.iter().map(|v| v.at).collect();
        assert_eq!(
            places,
            [
                Some(at(0, 7, 28)),
                Some(at(0, 7, 23)),
                Some(at(1, 7, 21)),
                Some(at(0, 0, 6)),
                None
            ]
        );
        assert_eq!(c.notes.len(), 4, "{:?}", c.notes);
        assert!(
            c.notes[1].ends_with("found in B on p. 2, not in A._"),
            "{:?}",
            c.notes
        );
    }

    #[test]
    fn a_quote_is_matched_on_its_cited_page_only() {
        let a = [doc(
            0,
            &["Intro.", "The model 'learns'\n  fast on data.", "End."],
        )];
        assert_eq!(
            without(check(
                "It says \u{201c}The model \u{2018}learns\u{2019} fast\u{201d} [p. 2].",
                &a,
                &[]
            )),
            Checked {
                results: vec![],
                notes: vec![],
                cited: 1,
                matched: 1,
                ran: true
            }
        );
        let said =
            r#""The model 'learns'" [p. 3], "The model unlearns" [p. 2] and "fast on data.""#;
        assert_eq!(
            without(check(said, &a, &[])),
            Checked {
                results: vec![],
                notes: vec![
                    "_Quote \"The model 'learns'\": found on p. 2, not on p. 3._".into(),
                    "_Quote \"The model unlearns\": not found._".into(),
                    "_Quote \"fast on data.\": not checked: no page given._".into(),
                ],
                cited: 2,
                matched: 0,
                ran: true
            }
        );
        // No quote whose citation can be checked: the check did not run.
        assert!(!check(r#""fast on data." [Table 9]"#, &a, &[]).ran);
    }

    #[test]
    fn pipes_and_stars_are_kept() {
        let a = [doc(0, &["Then the norm x is small, and *b* is too."])];
        assert_eq!(
            notes(r#""the norm |x| is small" [p. 1]"#, &a),
            ["_Quote \"the norm |x| is small\": not found._"]
        );
        assert_eq!(notes(r#""and *b* is too." [p. 1]"#, &a), [""; 0]);
        assert_eq!(notes(r#""and b is too." [p. 1]"#, &a).len(), 1);
    }

    #[test]
    fn a_hyphen_at_a_line_end_joins_two_letters_only() {
        let a = [doc(
            0,
            &[
                "The infor-\n  mation is kept. A state-of-the-\nart model.\nSo y = a-\nb holds; the range x-\n2 is open.",
            ],
        )];
        assert_eq!(notes(r#""The information is kept" [p. 1]"#, &a), [""; 0]);
        assert_eq!(notes(r#""A state-of-the-art model" [p. 1]"#, &a), [""; 0]);
        // A minus sign at a formula's line end, and a hyphen before a digit, are not joined.
        assert_eq!(notes(r#""So y = ab holds" [p. 1]"#, &a).len(), 1);
        assert_eq!(notes(r#""the range x2 is open" [p. 1]"#, &a).len(), 1);
    }

    #[test]
    fn the_same_quote_in_two_documents_is_checked_in_the_one_cited() {
        let docs = [
            doc(0, &["A shared sentence here."]),
            doc(1, &["Other text.", "A shared sentence here."]),
        ];
        assert_eq!(notes(r#""A shared sentence" [B, p. 2]"#, &docs), [""; 0]);
        assert_eq!(
            notes(r#""A shared sentence" [B, p. 1]"#, &docs),
            ["_Quote \"A shared sentence\": found in B on p. 2, not on p. 1._"]
        );
    }

    #[test]
    fn a_quote_cited_to_the_wrong_document_says_where_it_is() {
        let docs = [
            doc(0, &["x", "y", "Only A says this."]),
            doc(1, &["Other text."]),
        ];
        let n = |said: &str| notes(said, &docs);
        assert_eq!(
            n(r#""Only A says this" [B, p. 1]"#),
            ["_Quote \"Only A says this\": found in A on p. 3, not in B._"]
        );
        assert_eq!(
            n(r#""Nobody says this" [B, p. 1]"#),
            ["_Quote \"Nobody says this\": not found in B._"]
        );
        assert_eq!(
            n(r#""Only A says this" [p. 3]"#),
            ["_Quote \"Only A says this\": not checked: [p. 3] names no document._"]
        );
        assert_eq!(
            n(r#""Only A says this" [C, p. 3]"#),
            ["_Quote \"Only A says this\": not checked: cannot find [C, p. 3]._"]
        );
    }

    /// A quote across two paragraphs may copy the page mark the block put between them; the mark
    /// is not the page's words, so the quote still holds.
    #[test]
    fn a_page_mark_inside_a_quote_is_not_part_of_it() {
        let a = [doc(0, &["Rates rose.\n\nThen they fell."])];
        let said = r#""Rates rose. [p. 1] Then they fell" [p. 1]"#;
        assert_eq!(check(said, &a, &[]).notes, [""; 0]);
    }

    /// A small model's rewrite put its page inside the quote marks (25 Dec), and the quote it had
    /// made up passed as one with no page.
    #[test]
    fn a_page_at_a_quotes_end_is_its_page() {
        let a = [doc(0, &["Rates rose.", "Then they fell."])];
        let fix = |answer: &str| to_fix(answer, &a, "", &[]);
        assert_eq!(fix(r#""Rates rose. [p. 1]""#), [""; 0]);
        assert_eq!(
            fix(r#""Rates rose by half. [p. 1]""#),
            ["Quote \"Rates rose by half. [p. 1]\": not found"]
        );
        // The one after the quote is the answer's; one it ends with may be the page's own mark.
        assert_eq!(fix(r#""Then they fell. [p. 1]" [p. 2]"#), [""; 0]);
    }

    /// A contract's pages print "Page 26 of 80", which a small model cited in place of the page
    /// marks (25 Dec): the button led nowhere, and the answer passed as unchecked.
    #[test]
    fn a_page_past_the_last_is_the_one_that_prints_it_or_is_to_fix() {
        let mut a = [doc(0, &["Rent is $1,200 a month.", "It ends in May."])];
        let quoted = r#""Rent is $1,200 a month" [p. 26]"#;
        let plain = "The lease ends in May [p. 22].";
        let fix = |answer: &str, a: &[Doc]| to_fix(answer, a, "", &[]);
        assert_eq!(
            fix(quoted, &a),
            [
                "Quote \"Rent is $1,200 a month\": found on p. 1, not on p. 26",
                "[p. 26] names no page: the document has 2"
            ]
        );
        assert_eq!(
            fix(plain, &a),
            ["[p. 22] names no page: the document has 2"]
        );
        assert_eq!(fix("The lease ends in May [p. 2].", &a), [""; 0]);
        let two = [doc(0, &["Rent."]), doc(1, &["Pets."])];
        assert_eq!(
            fix("No pets [B, p. 3].", &two),
            ["[B, p. 3] names no page: document B has 1"]
        );
        // A page that prints the number is the one meant; the marks' own numbers come first.
        a[0].pages[0].label = Some("26".into());
        a[0].pages[1].label = Some("1".into());
        assert_eq!(fix(quoted, &a), [""; 0]);
        assert_eq!(
            fix(&quoted.replace("26", "1"), &a),
            [""; 0],
            "p. 1 is the first page"
        );
    }

    /// A paper's formula mixes plain and italic letters, and a model writes them all one way: right
    /// quotes of it were "not found" (a small model, 25 Dec).
    #[test]
    fn a_formula_matches_in_plain_or_mathematical_letters() {
        let a = [doc(
            0,
            &["L\u{1d43c} =\nDKL \u{1d45d}\u{1d461},: Softmax \u{1d43c}\u{1d461},: ."],
        )];
        for said in [
            "\"\u{1d43f}\u{1d43c} = \u{1d437}\u{1d43e}\u{1d43f} \u{1d45d}\u{1d461},: Softmax \u{1d43c}\u{1d461},:\" [p. 1]",
            "\"LI = DKL pt,: Softmax It,:\" [p. 1]",
        ] {
            let checked = check(said, &a, &[]);
            assert_eq!((checked.matched, checked.notes.len()), (1, 0), "{said}");
        }
    }

    #[test]
    fn printed_labels_page_ranges_and_parts_name_their_spans() {
        let mut a = doc(
            0,
            &[
                "Roman page text.",
                "Results end here",
                "and go on here.",
                "",
            ],
        );
        a.pages[0].label = Some("iv".into());
        let (start, end) = (a.pages[1].start, a.pages[2].end);
        let sections = [
            ("4.1 Results".to_string(), Range { doc: 0, start, end }),
            ("Table 3: Errors".to_string(), Range { doc: 0, start, end }),
        ];
        let a = [a];
        let n = |said: &str| check(said, &a, &sections).notes;
        assert_eq!(n(r#""Roman page text" [p. iv]"#), [""; 0]);
        // A filing's appendix numbers its own pages: "F-3".
        let mut filing = [doc(0, &["Intro.", "Revenue was 4,210 in all of 2023."])];
        filing[0].pages[1].label = Some("F-3".into());
        let quote = r#""Revenue was 4,210 in all of 2023" [p. F-3]"#;
        let checked = check(quote, &filing, &[]);
        assert!(
            checked.ran && checked.notes.is_empty(),
            "{:?}",
            checked.notes
        );
        let across = r#""Results end here and go on""#;
        assert_eq!(n(&format!("{across} [pp. 2-3]")), [""; 0]);
        assert_eq!(n(&format!("{across} [p. 2\u{2013}3]")), [""; 0]);
        assert_eq!(
            n(&format!("{across} [p. 2]")),
            ["_Quote \"Results end here and go on\": found on pp. 2-3, not on p. 2._"]
        );
        for part in ["§4.1", "Section 4.1", "Table 3"] {
            assert_eq!(n(&format!("{across} [{part}]")), [""; 0], "{part}");
        }
        assert_eq!(
            n(r#""Roman page text" [§4.1]"#),
            ["_Quote \"Roman page text\": found on p. 1, not in §4.1._"]
        );
        assert_eq!(
            n(r#""Roman page text" [Table 30]"#),
            ["_Quote \"Roman page text\": not checked: cannot find [Table 30]._"]
        );
        assert_eq!(
            n(r#""Roman page text" [p. 4]"#),
            ["_Quote \"Roman page text\": not checked: [p. 4] has no text._"]
        );
    }

    #[test]
    fn a_page_with_its_section_after_it_is_checked_on_the_page() {
        let one = [doc(0, &["Intro.", "The rate is 4% on the test set."])];
        assert_eq!(
            without(check(r#""The rate is 4%" [p. 2, Section 3.4]"#, &one, &[])),
            Checked {
                results: vec![],
                notes: vec![],
                cited: 1,
                matched: 1,
                ran: true
            }
        );
        // The section's numbers are places, not numbers the answer gives.
        assert!(numbers("It is 4% [p. 2, Section 3.4].", &one, "", &[]).is_empty());
        let two = [one[0].clone(), doc(1, &["Other.", "x", "The rate is 3%."])];
        assert_eq!(
            notes(r#""The rate is 3%" [B, p. 2, Table 2]"#, &two),
            ["_Quote \"The rate is 3%\": found in B on p. 3, not on p. 2._"]
        );
        let cited = cited("[B, pp. 2-3, Table 2] and [p. 9]", &two, &[]);
        assert_eq!(
            cited,
            [Range {
                doc: 1,
                start: two[1].pages[1].start,
                end: two[1].pages[2].end
            }]
        );
    }

    #[test]
    fn a_number_not_in_the_text_is_named_and_a_found_one_is_not_vouched_for() {
        let a = [doc(0, &["It scored 93.4 on the test."])];
        // A page the document lacks: its sentence is checked on the whole text.
        assert_eq!(
            numbers("It scored 93.4 and 85.2 [p. 12].", &a, "", &[]),
            ["_Number not found anywhere in the text: 85.2._"]
        );
        assert!(numbers("It scored 93.4 [p. 12].", &a, "", &[]).is_empty());
    }

    /// A number the user's question gave, and one the answer worked out from two the text has,
    /// get no note; a wrong sum and a made-up number still do.
    #[test]
    fn a_number_from_the_question_or_worked_out_from_the_text_is_not_noted() {
        let a = [doc(
            0,
            &["Rent is $1,200 a month and parking is $150. Revenue was 4.2 then 4.956."],
        )];
        let on = |answer: &str, asked: &str| numbers(answer, &a, asked, &[]);
        let missing = |n: &str| vec![format!("_Number not found anywhere in the text: {n}._")];
        let none = Vec::<String>::new;
        // The user's own number, repeated.
        assert_eq!(
            on("Over 24 months, rent is $1,200 a month.", ""),
            missing("24")
        );
        assert_eq!(
            on("Over 24 months, rent is $1,200 a month.", "For 24 months?"),
            none()
        );
        // A sum, a product with the question's number and a change in percent.
        assert_eq!(on("Rent $1,200 plus parking $150 is $1,350.", ""), none());
        assert_eq!(on("Revenue rose 18% from 4.2 to 4.956.", ""), none());
        // A wrong sum is still a number the text lacks, and so is one from nowhere.
        assert_eq!(
            on("Rent $1,200 plus parking $150 is $1,450.", ""),
            missing("1450")
        );
        assert_eq!(
            on("Rent is $1,200 and the deposit is $2,500.", ""),
            missing("2500")
        );
    }

    /// A year a stated number of years from one the text has, a month's or a week's amount for the
    /// year, and a figure written in millions of one the text writes in thousands or in full are the
    /// text's own; one that is off by anything is not.
    #[test]
    fn a_later_year_a_yearly_amount_and_a_figure_in_millions_are_worked_out_too() {
        let a = [doc(
            0,
            &[
                "The five-year period began in 2023. Rent is $1,200 a month. In thousands, revenue \
               was 4,210. Assets were 1,234,567,000. Notice is ninety days \
                (Section 10.29). It renews for one year.",
            ],
        )];
        let on = |answer: &str| {
            let sentence = format!("{answer} [p. 1].");
            to_fix(&sentence, &a, "", &[]).len()
        };
        for right in [
            "The five-year period began in 2023 and ends in 2028",
            "Since 2023, 5 years run to 2028",
            "Rent is $1,200 a month, or $14,400 a year",
            "Revenue was $4.21 million",
            "Revenue was about $4.2 million",
            "Assets were $1.23 billion",
            "Notice is 90 days",
        ] {
            assert_eq!(on(right), 0, "{right}");
        }
        for wrong in [
            "The five-year period began in 2023 and ends in 2029",
            "Rent is $1,200 a month, or $15,400 a year",
            "Revenue was $4.31 million",
            "Assets were $1.33 billion",
            "Notice is 60 days",
            // The page's "ninety" is days, its 10.29 a section, and its "one year" a renewal's.
            "The deposit is $90",
            "Notice is 29 days",
            "The five-year period began in 2024",
        ] {
            assert_eq!(on(wrong), 1, "{wrong}");
        }
    }

    /// A cited sentence's numbers are checked on the page it cites, and the note says where a
    /// number from another page is; a sentence that cites nothing is checked on the whole text,
    /// and a sum is worked out only from numbers on their pages.
    #[test]
    fn a_number_is_checked_on_the_page_its_sentence_cites() {
        let a = [doc(
            0,
            &["Revenue was 4,210 in 2023.", "Costs were 3,100 in 2023."],
        )];
        let on = |answer: &str| numbers(answer, &a, "", &[]);
        let elsewhere =
            |n: &str| vec![format!("_Number not on the page its sentence cites: {n}._")];
        assert!(on("Revenue was 4,210 [p. 1]. Costs were 3,100 [p. 2].").is_empty());
        assert_eq!(on("Revenue was 3,100 [p. 1]."), elsewhere("3100 (on p. 2)"));
        // A citation after the stop is its sentence's; one in it does not end it.
        assert_eq!(on("Revenue was 3,100. [p. 1]"), elsewhere("3100 (on p. 2)"));
        assert!(on("Revenue was 4,210 [p. 1, Table 2], and costs 3,100 [p. 2].").is_empty());
        // No citation: anywhere in the text, as before.
        assert!(on("Revenue was 3,100.").is_empty());
        // The gap from two numbers on their pages; from a number on the wrong page it is noted.
        assert!(
            on("Revenue was 4,210 [p. 1]. Costs were 3,100 [p. 2]. The gap is 1,110.").is_empty()
        );
        assert_eq!(
            on("Revenue was 4,210 [p. 1]. Costs were 3,100 [p. 1]. The gap is 1,110."),
            [
                "_Number not found anywhere in the text: 1110._",
                "_Number not on the page its sentence cites: 3100 (on p. 2)._"
            ]
        );
        // Two documents: the note names the one the number is in.
        let two = [a[0].clone(), doc(1, &["Staff were 88 people."])];
        assert_eq!(
            numbers("Staff were 88 [A, p. 1].", &two, "", &[]),
            ["_Number not on the page its sentence cites: 88 (in B on p. 1)._"]
        );
    }

    /// A quote a slip off the page (case, a comma, an article, emphasis, a thousands comma) is
    /// matched on it; a changed number, sign, comparison or formula is not, nor is a quote of the
    /// right words on another page.
    #[test]
    fn a_quote_a_slip_off_its_page_matches_and_a_changed_fact_does_not() {
        let mut a = doc(
            0,
            &[
                "The Licensee **MUST** pay the fee of $4,210.50, within 30 days.",
                "Growth was -5% in the COVID-19 year.",
            ],
        );
        a.rep = crate::folio::Rep::Text;
        let a = [a];
        let matched = |answer: &str| notes(answer, &a).is_empty();
        assert!(matched(
            r#""licensee must pay a fee of $4210.50 within 30 days" [p. 1]"#
        ));
        assert!(matched(r#""Growth was -5% in the COVID 19 year" [p. 2]"#));
        assert!(!matched(
            r#""licensee must pay a fee of $4210.60 within 30 days" [p. 1]"#
        ));
        assert!(!matched(
            r#""licensee must pay a fee of 4210.50 within 30 days" [p. 1]"#
        ));
        assert!(!matched(r#""Growth was 5% in the COVID 19 year" [p. 2]"#));
        assert_eq!(
            notes(
                r#""licensee must pay a fee of $4210.50 within 30 days" [p. 2]"#,
                &a
            ),
            [
                "_Quote \"licensee must pay a fee of $4210.50 within 30 days\": found on p. 1, not on p. 2._"
            ]
        );
        // A comparison turned round, or left out, is another claim; "<=" and a font's own form of
        // the sign are the same one.
        let c = [doc(
            0,
            &["Yield did not differ (p > 0.05) at doses \u{2a7d} 5 mg, and n <= 12 per arm."],
        )];
        let same = |quote: &str| notes(&format!("\"{quote}\" [p. 1]"), &c).is_empty();
        assert!(same("yield did not differ (p>0.05) at doses \u{2264} 5 mg"));
        assert!(same("at doses <= 5 mg, and n \u{2264} 12 per arm"));
        for turned in [
            "yield did not differ (p < 0.05)",
            "yield did not differ (p 0.05)",
            "yield did not differ (p \u{2265} 0.05)",
            "at doses \u{2265} 5 mg",
            "at doses < 5 mg",
            "and n < 12 per arm",
        ] {
            assert!(!same(turned), "{turned}");
        }
        // The mark of a quoted line in a text file is not a sign, and one inside a line is.
        let mut d = doc(0, &["> The dose was > 5 mg\n> in every trial."]);
        d.rep = crate::folio::Rep::Text;
        let d = [d];
        assert!(notes(r#""the dose was > 5 mg in every trial" [p. 1]"#, &d).is_empty());
        assert!(!notes(r#""the dose was < 5 mg in every trial" [p. 1]"#, &d).is_empty());
        // A redacted amount in a text file, quoted with its stars.
        let b = [{
            let mut b = doc(0, &["The fee is $***** per month for the term."]);
            b.rep = crate::folio::Rep::Text;
            b
        }];
        assert!(notes(r#""The fee is $***** per month" [p. 1]"#, &b).is_empty());
    }

    /// ask_docs's page citations on the chat's documents are written as the chat's own, one a
    /// bracket, and the checks read them; a line's citation and another file's stay.
    #[test]
    fn a_long_documents_answer_cites_pages_as_the_chat_does() {
        let mut guide = doc(
            0,
            &["The limit is $7,000.", "It is phased out above $150,000."],
        );
        guide.name = "guide.pdf".into();
        let mut notes = doc(1, &["Notes."]);
        notes.name = "notes.md".into();
        let one = [guide.clone()];
        assert_eq!(
            lettered(
                "It is $7,000 [guide.pdf, p. 1]. Out [guide.pdf, p. 2; guide.pdf, p. 1].",
                &one
            ),
            "It is $7,000 [p. 1]. Out [p. 2] [p. 1]."
        );
        let two = [guide, notes];
        assert_eq!(
            lettered(
                "Out [guide.pdf, p. 2; notes.md:7]. See [1] and [other.pdf, p. 3].",
                &two
            ),
            "Out [A, p. 2] [notes.md:7]. See [1] and [other.pdf, p. 3]."
        );
        let shown = lettered("The limit is $150,000 [guide.pdf, p. 1].", &one);
        assert_eq!(
            crate::folio::check_notes(&shown, &one, ""),
            ["_Number not on the page its sentence cites: 150000 (on p. 2)._"]
        );
    }

    /// A streaming answer's sentences are whole once the next one has begun past the citations
    /// after their stop; a citation still coming holds its sentence back.
    #[test]
    fn a_sentence_is_whole_once_the_next_has_begun() {
        let at = |t: &str, word: &str| t.find(word).unwrap();
        let t = "Rent is 1,200 [p. 1]. The lease";
        assert_eq!(settled(t), at(t, "The"));
        let t = "Rent is 1,200. [p. 1] The";
        assert_eq!(settled(t), at(t, "The"));
        assert_eq!(settled("Rent is 1,200. [p"), 0);
        assert_eq!(settled("Rent is 1,200."), 0);
        let t = "One [p. 3].\n- Two";
        assert_eq!(settled(t), at(t, "- Two"));
        // A citation still being written: its "p." ends nothing yet.
        let t = "Ends 3 March [p. 1]. Rent is 1,500 [p. 1";
        assert_eq!(settled(t), at(t, "Rent"));
        // A quote that is its sentence ends after the closing mark; the citation after it is its.
        let t = "\"Rent is 1,200 a month.\" [p. 1] \"The lease";
        assert_eq!(settled(t), at(t, "\"The"));
    }

    /// The retry is told a cited sentence's wrong number and a quote not on its page, and not a
    /// number of a sentence that cites nothing, which may be the model's own knowledge.
    #[test]
    fn a_retry_fixes_what_a_citation_claims_and_not_an_uncited_number() {
        let a = [doc(
            0,
            &["Revenue was 4,210 in 2023.", "Costs were 3,100 in 2023."],
        )];
        let fix = |answer: &str| to_fix(answer, &a, "", &[]);
        assert!(fix("Revenue was 4,210 [p. 1]. Light travels 299,792 km a second.").is_empty());
        // A citation after the stop is its sentence's, not the next one's.
        assert!(fix("Revenue was 4,210. [p. 1] Light travels 299,792 km a second.").is_empty());
        assert!(fix("\"Revenue was 4,210 in 2023.\" [p. 1] Light travels 299,792 km.").is_empty());
        assert_eq!(
            fix("Revenue was 3,100 [p. 1]. Staff were 88 [p. 2]."),
            [
                "\"Revenue was 3,100\" gives 3100, which is not on the page it cites; it is on p. 2",
                "\"Staff were 88\" gives 88, which is in none of the documents"
            ]
        );
        assert_eq!(
            fix(r#""Revenue was 5,000 in 2023" [p. 1]"#),
            [
                "Quote \"Revenue was 5,000 in 2023\": not found",
                "\"Revenue was 5,000 in 2023\" gives 5000, which is in none of the documents"
            ]
        );
    }

    /// Right answers that write a quote or a number another way than their page pass; each wrong
    /// number beside them does not. The check rejected all the right ones, and an answer that gave
    /// up then took their place (the review of PR 115).
    #[test]
    fn a_right_answer_that_writes_its_page_another_way_passes() {
        let a = [doc(
            0,
            &[
                "Rent is $1,200. The sweep covers k in {10,50,100}. Zins 3,5 %, Miete 1.234,56 Euro, \
                 loyer 12 500 euros. The error is .038. Released 3.3.2027 as 1.2.3.",
                "\u{6771}\u{4eac}\u{306f}\u{65e5}\u{672c}\u{306e}\n\u{9996}\u{90fd}\u{3067}\u{3059}\u{3002} \
                 It has five percent and 128K tokens, and 25,000 lakh is 12,34,567.",
                "The deposit is $900. A pre-\ntraining step reads infor-\nmation first. \
                 Die Miete betr\u{e4}gt 800 Euro im Monat. The loss was -4,210 in May.",
            ],
        )];
        let wrong = |answer: &str| to_fix(answer, &a, "", &[]);
        for right in [
            "The sweep covers k of 10, 50 and 100 [p. 1].",
            "Interest is 3.5% and rent 1,234.56 [p. 1].",
            "Zins 3,5%, Miete 1.234,56 Euro [p. 1].",
            "Rent is 12,500 euros [p. 1].",
            "The error is 0.038 [p. 1].",
            "It came out on 3 March 2027 as version 1.2.3 [p. 1].",
            "\"\u{6771}\u{4eac}\u{306f}\u{65e5}\u{672c}\u{306e}\u{9996}\u{90fd}\u{3067}\u{3059}\" [p. 2]",
            "It is 5% and 128,000 tokens [p. 2].",
            "That is 1,234,567 [p. 2].",
            "Rent is $1,200 and the deposit $900 [pp. 1, 3].",
            "Rent is $1,200 and the deposit $900 [p. 1, p. 3].",
            "On page 3, the contract sets a deposit of $900 [p. 3].",
            "\"A pre-training step reads information first\" [p. 3]",
            "\"The sweep [...] in {10,50,100}\" [p. 1]",
            "\"[t]he deposit is $900\" [p. 3]",
            "\u{201e}Die Miete betr\u{e4}gt 800 Euro\u{201c} [p. 3] und \u{201e}800 Euro im Monat\u{201c} [p. 3].",
        ] {
            assert_eq!(wrong(right), [""; 0], "{right}");
        }
        for not in [
            "The sweep covers k of 10, 50 and 150 [p. 1].",
            "Interest is 35% [p. 1].",
            "Rent is 12,600 euros [p. 1].",
            "It is 6% [p. 2].",
            "It has 129,000 tokens [p. 2].",
            "Rent is $1,200 and the deposit $900 [pp. 1, 2].",
            "\"4,210 in May\" [p. 3]",
            "\u{201e}Die Miete betr\u{e4}gt 900 Euro\u{201c} [p. 3].",
            "The delay is 250ms [p. 1].",
        ] {
            assert!(!wrong(not).is_empty(), "{not}");
        }
    }

    /// A sentence that passed as it streamed still passes when more numbers follow it, a figure
    /// far from the numbers it could come from by chance does not, and a percentage that is on no
    /// page is not said to be on one.
    #[test]
    fn a_sentence_is_checked_by_itself_and_the_two_before_it() {
        let a = [doc(
            0,
            &[
                "Revenue was 4,200 in 2023 and 4,956 in 2024. Staff: 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23.",
                "Section 5.",
            ],
        )];
        let mut answer =
            "Revenue rose 18%, from 4,200 in 2023 to 4,956 in 2024 [p. 1].\n".to_owned();
        assert_eq!(to_fix(&answer, &a, "", &[]), [""; 0]);
        for n in [11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23] {
            answer.push_str(&format!("- Staff were {n} [p. 1].\n"));
        }
        assert_eq!(to_fix(&answer, &a, "", &[]), [""; 0]);
        // 34 is 11 + 23, ten lines apart.
        answer.push_str("- Offices were 34 [p. 1].\n");
        assert_eq!(to_fix(&answer, &a, "", &[]).len(), 1);
        assert_eq!(
            to_fix("Costs rose 5% [p. 1].", &a, "", &[]),
            ["\"Costs rose 5%\" gives 5, which is in none of the documents"]
        );
    }

    /// What a retry still gets wrong is said to the user in one line, as the answer writes it.
    #[test]
    fn what_is_still_not_found_is_said_in_one_line() {
        let a = [doc(0, &["Rent is $1,200 a month.", "It ends in May."])];
        let said = |answer: &str| not_found(answer, &a, "", &[]);
        assert_eq!(said("Rent is $1,200 [p. 1]."), None);
        assert_eq!(
            said("Rent is $1,500 [p. 1]. It ends in 2028 [p. 2].").unwrap(),
            "Larch could not find 1,500 and 2028 on the page the answer cites."
        );
        assert_eq!(
            said("\"Rent is $1,500 a month\" [p. 1]").unwrap(),
            "Larch could not find \"Rent is $1,500 a month\" on the page the answer cites."
        );
        assert_eq!(
            said("It ends in May [p. 9].").unwrap(),
            "The answer cites a page that is not there: [p. 9]."
        );
    }
}
