//! The form a model fills for each paper, and the checks on what it filled. The model copies each
//! value as the paper prints it, with the page and a short quote it stands in. Code then checks
//! that the quote is on that page and the value is in the quote (its receipt), that the spread is
//! named as the page names it, and that the row's numbers can give the p value the paper prints.
//! A failure that is sure goes back to the model once, as feedback that names the place, what
//! the check found and what would pass; the model fixes the value or keeps it with a reason.
//! Nothing here changes a value.

use std::{collections::BTreeSet, sync::LazyLock};

use regex::Regex;
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use serde_json::{Value, json};

use super::{
    Printed,
    checks::{PCheck, PrintedArm, ReportedP, SD_RATIO, Spread, TTest, check_arms_p, sd_ratio_flag},
    units::YieldUnit,
};
use crate::folio::{
    Doc,
    cells::{PdfCell, Second},
    cite::compared,
};

/// What a row's spread values are, as the model reads the paper's words for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpreadType {
    /// Standard deviation.
    #[serde(rename = "SD")]
    Sd,
    /// Standard error of the mean.
    #[serde(rename = "SE")]
    Se,
    /// Least significant difference, one value for the whole comparison.
    #[serde(rename = "LSD")]
    Lsd,
    /// Coefficient of variation, in percent.
    #[serde(rename = "CV")]
    Cv,
    /// A confidence interval of each arm's own mean, as printed ("0.60–0.94"); code makes the SD
    /// (`convert::sd_from_ci`). Asked for only with `run::ci_spreads`; a model may still write it
    /// unasked (no answer format), and without the switch such a row gets no SD
    /// (`run::converted` refuses it), so off is as before.
    #[serde(rename = "CI")]
    Ci,
    /// The paper prints no spread.
    #[serde(rename = "none")]
    None,
}

/// What a row's means are: each arm's own value, or a number made from it. Only each arm's own
/// value, as measured or adjusted, gives a response ratio; a change from baseline can be zero or
/// negative and a percent of the control is not an arm's mean. LLM extractions of trials take
/// baseline or change values for endpoint means more than any other wrong-place error (arXiv
/// 2405.01686; ASPIRE, Res Synth Methods 2026), so the model names what it copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Measure {
    /// Each arm's value as measured at the time point.
    #[serde(rename = "mean")]
    Mean,
    /// Each arm's value adjusted by the paper's model (least-squares or covariate-adjusted).
    #[serde(rename = "adjusted mean")]
    Adjusted,
    /// Each arm's change from its baseline.
    #[serde(rename = "change")]
    Change,
    /// A percent of, or over, the control or the baseline.
    #[serde(rename = "percent")]
    Percent,
    /// A median.
    #[serde(rename = "median")]
    Median,
    /// Anything else (a ratio, an index of the control, a score difference).
    #[serde(rename = "other")]
    Other,
}

/// One value as the model copied it: as printed, the 1-based page it is on, and a short quote
/// from that page that holds it (a table cell or row, or the sentence).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Cited {
    /// The value exactly as printed ("5.42", "<0.05").
    pub value: String,
    /// The page, from 1, as a PDF viewer counts it; 0 when the model gave the value alone.
    pub page: u32,
    /// Words copied from the page that hold the value.
    pub quote: String,
}

/// A value may also come alone, as text or a number, with no page or quote: m18 wrote
/// `"treatment_n": "456"` and `"p_value": "<0.001"` with thinking on, and two papers' whole lists
/// could not be read (Mac, held-out run, 30 Dec). Such a value is kept with page 0 and no quote,
/// so its receipt fails (`Receipt::NoSuchPage`) and the feedback asks for its page and quote.
/// Either way, the value loses the letters after its number (`without_letters`).
impl<'de> Deserialize<'de> for Cited {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        /// The form the instructions ask for.
        #[derive(Deserialize)]
        struct Form {
            #[serde(deserialize_with = "text_or_number")]
            value: Option<String>,
            page: u32,
            quote: String,
        }
        let alone = |value: String| Cited {
            value: without_letters(value),
            page: 0,
            quote: String::new(),
        };
        match Value::deserialize(d)? {
            Value::String(s) => Ok(alone(s)),
            Value::Number(n) => Ok(alone(n.to_string())),
            form @ Value::Object(_) => {
                let f = Form::deserialize(form).map_err(D::Error::custom)?;
                let value = f.value.ok_or_else(|| D::Error::custom("a value of null"))?;
                Ok(Cited {
                    value: without_letters(value),
                    page: f.page,
                    quote: f.quote,
                })
            }
            other => Err(D::Error::custom(format!(
                "invalid type: {other}, expected a value with its page and quote"
            ))),
        }
    }
}

/// The most letters read as a mean's separation letters ("abcd").
const MOST_LETTERS: usize = 4;

/// Letters OCR reads in place of a 1 or a 0 ("0.0l" for 0.01, "0.000 l" for 0.0001, on practice
/// papers' picture tables, Mac, 1 Jan 2027): a value ending in one is left as it is, so it is not
/// read as a shorter number that its quote, which holds the same digits, would confirm.
const DIGIT_LIKE: [char; 4] = ['l', 'I', 'O', 'o'];

/// `value` without the mean-separation letters after its number: "45.8a", "12.3 bc" and "7.1ᵃᵇ"
/// read as "45.8", "12.3" and "7.1". Crop tables print the letters beside each mean, and the model
/// copies them into the value as printed, which was then not a number: no row of a practice paper
/// could be pooled, and all 54 of its ratios were lost (Mac, hold-out pd02, 1 Jan 2027). The quote
/// keeps the letters. Any other value, one with more letters than `MOST_LETTERS` and one with a
/// letter of `DIGIT_LIKE`, is left as it is.
fn without_letters(value: String) -> String {
    let number = value.trim_end_matches(|c: char| c.is_alphabetic() || c.is_whitespace());
    let letters: Vec<char> = (value[number.len()..].chars())
        .filter(|c| c.is_alphabetic())
        .collect();
    let digit_like = letters.iter().any(|c| DIGIT_LIKE.contains(c));
    match (1..=MOST_LETTERS).contains(&letters.len())
        && !digit_like
        && Printed::parse(number).is_some()
    {
        true => number.trim().to_owned(),
        false => value,
    }
}

/// One comparison of a treatment with its control, as the model extracts it. A value the paper
/// does not report is `null`, never a guess.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Row {
    /// The treatment, as the paper names it (product, dose, method).
    pub treatment: String,
    /// The control it is compared with.
    pub control: String,
    /// The outcome measured ("grain yield").
    pub outcome: String,
    /// The site or location, when the paper has several.
    #[serde(default, deserialize_with = "text_or_number")]
    pub site: Option<String>,
    /// The year or season.
    #[serde(default, deserialize_with = "text_or_number")]
    pub year: Option<String>,
    /// The unit as printed ("t ha-1").
    #[serde(default, deserialize_with = "text_or_number")]
    pub unit: Option<String>,
    /// When the values were measured, as the paper names it ("at harvest", "week 12"). Before
    /// the numbers, so the model names the time point it copies them from. `None` in rows from
    /// before it was asked for.
    #[serde(default, deserialize_with = "text_or_number")]
    pub time_point: Option<String>,
    /// What the means are; `None` in rows from before it was asked for, read as `Measure::Mean`.
    #[serde(default, deserialize_with = "measure_named")]
    pub measure: Option<Measure>,
    /// What the spread values are; `null` reads as `none` (`spread_or_null`).
    #[serde(deserialize_with = "spread_or_null")]
    pub spread_type: SpreadType,
    /// The treatment's mean.
    pub treatment_mean: Option<Cited>,
    /// The treatment's spread: SD, SE or CV as `spread_type` says; for an LSD, the LSD.
    pub treatment_spread: Option<Cited>,
    /// The treatment's replicates (or plants, plots) behind the mean.
    pub treatment_n: Option<Cited>,
    /// The control's mean.
    pub control_mean: Option<Cited>,
    /// The control's spread.
    pub control_spread: Option<Cited>,
    /// The control's replicates.
    pub control_n: Option<Cited>,
    /// The p value the paper prints for this comparison ("0.03", "<0.05", "ns").
    pub p_value: Option<Cited>,
    /// Why a value stays as it is after feedback, or anything else the reader should know.
    pub note: Option<String>,
}

/// A label that may come as a number: m18 wrote `"year": 2012` in both turns, and the whole list
/// could not be read (Mac, arm A, 28 Dec). A number's text is the label; a value keeps its form.
pub(crate) fn text_or_number<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(Value::Number(n)) => Ok(Some(n.to_string())),
        Some(other) => Err(D::Error::custom(format!(
            "invalid type: {other}, expected a string"
        ))),
    }
}

/// A measure by its name in any case, or a usual name for one: "Mean", "adjusted",
/// "least squares mean", "change from baseline". With no grammar (a thinking reading, or a server
/// sent no format) one row's measure outside the six exact names lost the whole list, as an
/// unknown spread type did (`spread_named`); any other name still fails, so the feedback asks
/// again.
fn measure_named<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Measure>, D::Error> {
    let Some(s) = Option::<String>::deserialize(d)? else {
        return Ok(None);
    };
    let words: String = (s.to_lowercase().split(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    Ok(Some(match words.as_str() {
        "mean" | "means" | "mean value" => Measure::Mean,
        "adjusted mean" | "adjusted" | "least squares mean" | "ls mean" | "lsmean" => {
            Measure::Adjusted
        }
        "change" | "change from baseline" | "mean change" | "mean change from baseline" => {
            Measure::Change
        }
        "percent" => Measure::Percent,
        "median" => Measure::Median,
        "other" => Measure::Other,
        _ => {
            return Err(D::Error::custom(format!(
                "unknown measure \"{s}\", expected one of mean, adjusted mean, change, percent, \
                 median, other"
            )));
        }
    }))
}

/// A spread type given as `null` is `none`: the prompt asks for null wherever the paper prints
/// nothing, and m18 wrote `"spread_type": null` in both turns of two medical trials, so neither
/// list could be read and 14 right values were lost (Mac, 35B on the 16 GB setup, 30 Dec). A
/// spread type of none gives no SD, so this cannot make a value wrong. The key itself is still
/// required. A name is read as `spread_named` reads it.
fn spread_or_null<'de, D: Deserializer<'de>>(d: D) -> Result<SpreadType, D::Error> {
    match Option::<String>::deserialize(d)? {
        None => Ok(SpreadType::None),
        Some(s) => spread_named(&s).ok_or_else(|| {
            D::Error::custom(format!(
                "unknown spread_type \"{s}\", expected one of {}",
                spread_types().join(", ")
            ))
        }),
    }
}

/// A spread type from its name in any case, its long name or a mark around it ("s.d.", "± SD",
/// "SEM", "standard error"), and "95% CI" for CI: m18 wrote `"spread_type": "95% CI"` in both
/// turns of a trial, so neither list could be read and its 12 values were lost (Mac, MED-FULL,
/// 31 Dec). An interval of another level is not read: code makes an SD only from a 95% interval
/// (`convert::sd_from_ci`). The words a crop paper's table note puts around the name read too, as
/// the prompt asks for the name "as said in the table's note": "mean ± SE", "SE (n = 4)",
/// "Standard error (SE)" (PMC8189154 prints "Data presented as mean ± SE, n = 4"), and an LSD with
/// its level, "LSD0.05", "LSD (P < 0.05)" or "LSD 5%".
fn spread_named(s: &str) -> Option<SpreadType> {
    static AROUND: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\([^)]*\)|,?\s*\bn\s*=\s*\d+").expect("a valid pattern"));
    static LEVEL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)^lsd\s*(?:[(\[]?\s*(?:p|α|alpha)?\s*[<≤=]?\s*(?:0?\.0[15]|[15]\s*%)\s*[)\]]?)$",
        )
        .expect("a valid pattern")
    });
    let lower = s.trim().to_lowercase();
    if LEVEL.is_match(&lower) {
        return Some(SpreadType::Lsd);
    }
    let kind = |w: &str| -> Option<SpreadType> {
        Some(match w {
            "sd" | "standarddeviation" => SpreadType::Sd,
            "se" | "sem" | "standarderror" | "standarderrorofthemean" | "standarderrorofmean" => {
                SpreadType::Se
            }
            "lsd" | "leastsignificantdifference" => SpreadType::Lsd,
            "cv" | "coefficientofvariation" => SpreadType::Cv,
            "ci" | "confidenceinterval" => SpreadType::Ci,
            "none" => SpreadType::None,
            _ => return None,
        })
    };
    let named = |text: &str| -> Option<SpreadType> {
        let words: String = (text.replace("95%", "").chars())
            .filter(|c| c.is_alphanumeric())
            .collect();
        // "mean ± SE", "means ± SD": the name after the word for what it spreads.
        kind(&words)
            .or_else(|| kind(words.strip_prefix("mean")?))
            .or_else(|| kind(words.strip_prefix("means")?))
    };
    named(&lower).or_else(|| {
        // Only words around the name, never a level: "CI (90%)" stays unread.
        let bare = AROUND.replace_all(&lower, "");
        let t = named(&bare)?;
        (t != SpreadType::Ci).then_some(t)
    })
}

/// The JSON schema of one row for this run's prompt (`run::pick_values`): what the model's
/// grammar holds it to, in this key order.
pub fn row_schema() -> Value {
    row_schema_for(super::run::pick_values())
}

/// The spread types the form allows: "CI" too with `run::ci_spreads`.
pub(crate) fn spread_types() -> Vec<&'static str> {
    let mut out = vec!["SD", "SE", "LSD", "CV"];
    if super::run::ci_spreads() {
        out.push("CI");
    }
    out.push("none");
    out
}

/// The JSON schema of one row, with `time_point` and `measure` when `pick` (`run::SYSTEM_PICK`
/// asks for them) and without them as `run::SYSTEM` asks.
pub fn row_schema_for(pick: bool) -> Value {
    let cited = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "value": {"type": "string"},
                    "page": {"type": "integer"},
                    "quote": {"type": "string"}
                },
                "required": ["value", "page", "quote"]
            },
            {"type": "null"}
        ]
    });
    let text_or_null = json!({"type": ["string", "null"]});
    let mut schema = json!({
        "type": "object",
        "properties": {
            "treatment": {"type": "string"},
            "control": {"type": "string"},
            "outcome": {"type": "string"},
            "site": text_or_null,
            "year": text_or_null,
            "unit": text_or_null,
            "time_point": text_or_null,
            "measure": {"enum": ["mean", "adjusted mean", "change", "percent", "median", "other"]},
            "spread_type": {"enum": spread_types()},
            "treatment_mean": cited,
            "treatment_spread": cited,
            "treatment_n": cited,
            "control_mean": cited,
            "control_spread": cited,
            "control_n": cited,
            "p_value": cited,
            "note": text_or_null
        },
        "required": [
            "treatment", "control", "outcome", "site", "year", "unit", "time_point", "measure",
            "spread_type",
            "treatment_mean", "treatment_spread", "treatment_n", "control_mean",
            "control_spread", "control_n", "p_value", "note"
        ]
    });
    if !pick {
        for key in ["time_point", "measure"] {
            if let Some(p) = schema["properties"].as_object_mut() {
                p.remove(key);
            }
            if let Some(r) = schema["required"].as_array_mut() {
                r.retain(|k| k != key);
            }
        }
    }
    schema
}

/// What a value's receipt came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Receipt {
    /// The quote is on the cited page and the value is in the quote, as printed.
    Holds,
    /// The quote is not on the page word for word, but the value is printed on the cited page.
    /// It passes, with a note: a table's text often comes out of a PDF in another order.
    OnPage,
    /// The quote is on the page, but the value is not in it as printed.
    NotInQuote,
    /// The quote is on another page (from 1), and the value is not on the cited one.
    OtherPage(u32),
    /// Neither the quote nor the value is on the cited page.
    NotOnPage,
    /// The page number is not a page of the document.
    NoSuchPage,
    /// The value is not a number as printed.
    NotANumber,
    /// The page's text cannot show the value: its fonts may print ± or a minus sign as a digit.
    /// It passes, flagged soft (`check_row`), so a person checks it.
    CannotCheck,
    /// The quote is on the page and prints the number, but after the other sign: "<0.05" quoted
    /// from "p > 0.05", for a threshold whose sign is the result, or "0.38" quoted from "–0.38".
    OtherSign,
}

impl Receipt {
    /// Whether the value passes: it holds, or it is on its page.
    pub fn passes(self) -> bool {
        matches!(
            self,
            Receipt::Holds | Receipt::OnPage | Receipt::CannotCheck
        )
    }
}

/// Numbers as a page prints them: an optional minus sign (a hyphen, the Unicode minus or an en
/// dash, as `Printed::parse` reads them), digits with optional thousands commas, and an optional
/// decimal part (".05" counts). A dash right after a digit is a range's ("0.60–0.94", "3-5"),
/// which `numbers_in` reads as no sign.
static NUMBER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"[-\u{2212}\u{2013}]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-\u{2212}\u{2013}]?\.\d+",
    )
    .expect("a valid pattern")
});

/// The numbers in `text`, as printed, each with its sign: the second number of a range ("3–5")
/// is 5, not -5, as a dash right after a digit is no minus sign.
pub(crate) fn numbers_in(text: &str) -> Vec<Printed> {
    (NUMBER.find_iter(text))
        .filter_map(|m| {
            let n = m.as_str();
            let range = n.starts_with(['-', '\u{2212}', '\u{2013}'])
                && (text[..m.start()].chars().next_back()).is_some_and(|c| c.is_ascii_digit());
            Printed::parse(match range {
                true => &n[n.chars().next()?.len_utf8()..],
                false => n,
            })
        })
        .collect()
}

/// Counts that papers spell out ("four replicates").
const SPELLED: [&str; 20] = [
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
    "twenty",
];

/// A value as a number: as `Printed::parse` reads it, or a whole number up to twenty spelled out as
/// the methods print a count ("four replicates"; five of the six dev crop papers spell theirs).
/// The prompt asks for each value exactly as printed, so "four" is a count like "4", not a value
/// that is no number.
pub fn printed_value(s: &str) -> Option<Printed> {
    let s = s.trim();
    Printed::parse(s).or_else(|| {
        let i = SPELLED.iter().position(|w| w.eq_ignore_ascii_case(s))?;
        Some(Printed {
            value: (i + 1) as f64,
            decimals: 0,
        })
    })
}

/// Whether `value` is printed in `text`: the same number with the same decimals, or a whole
/// number up to twenty spelled out. A minus sign in the text that the value does not have is a
/// hyphen ("ha-1") as often as a sign, so the value without one matches either.
pub(crate) fn printed_in(value: Printed, text: &str) -> bool {
    // With its sign: "0.38" is not printed in "–0.38", and "-5" is not in the range "3–5" (PR
    // 118 review, finding 9).
    let digits =
        (numbers_in(text).iter()).any(|n| n.decimals == value.decimals && n.value == value.value);
    let spelled = value.decimals == 0
        && (1.0..=20.0).contains(&value.value)
        && text
            .split(|c: char| !c.is_alphabetic())
            .any(|w| w.eq_ignore_ascii_case(SPELLED[value.value as usize - 1]));
    digits || spelled
}

/// Whether `text` prints the negative `value` with its minus sign read as a "2" ("-0.1" as "20.1"):
/// a font whose minus and ± glyphs come out of the PDF as "2" and "6" ("20.1 6 0.6" for
/// "−0.1 ± 0.6") though the font has a Unicode map, so `unmapped_fonts` misses it. A right value
/// was flagged, and feedback then made it wrong (Mac, arm A, 28 Dec).
fn minus_as_two(value: Printed, text: &str) -> bool {
    let twin = format!("2{:.*}", value.decimals as usize, -value.value);
    value.value < 0.0
        && Printed::parse(&twin).is_some_and(|t| {
            numbers_in(text)
                .iter()
                .any(|n| n.decimals == t.decimals && n.value == t.value)
        })
}

/// The text of page `index` (from 0) of `doc`.
fn page_text(doc: &Doc, index: usize) -> &str {
    let p = &doc.pages[index];
    doc.text.get(p.start..p.end).unwrap_or("")
}

/// Whether `quote`'s words are all on one line of `page`, in order: for a quote the page does not
/// hold word for word, the row's label and then a cell further along its line, as a model cites a
/// table cell ("LREX 5.1 \u{b1} 0.2 a", or with "\u{2026}" between them). Of the practice values a
/// loose quote flagged (Mac, 31 Dec), 108 of 109 quotes were such, and 11 of the 37 scored were
/// wrong, mostly another column of the right row, so the flag says to check the column.
fn along_a_line(quote: &str, page: &str) -> bool {
    let words = |text: &str| -> Vec<String> {
        let text = text.replace('\u{2026}', " ").replace("...", " ");
        (compared(&text, false).0.split(' '))
            .filter(|w| !w.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let quote = words(quote);
    quote.len() >= 2
        && page.lines().any(|line| {
            let mut line = words(line).into_iter();
            quote.iter().all(|w| line.any(|x| x == *w))
        })
}

/// The number a p value's text stands for: "0.03", "p = 0.03", "<0.05", "P < .001", "> 0.05",
/// "ns" (taken as p > 0.05).
pub fn reported_p(value: &str) -> Option<ReportedP> {
    let v = value.trim().trim_start_matches(['p', 'P']).trim();
    if matches!(
        v.to_ascii_lowercase().as_str(),
        "ns" | "n.s." | "n.s" | "not significant"
    ) {
        return Some(ReportedP::Above(0.05));
    }
    let (kind, rest) = match v.chars().next()? {
        '<' | '\u{2264}' => ('<', &v[v.chars().next()?.len_utf8()..]),
        '>' | '\u{2265}' => ('>', &v[v.chars().next()?.len_utf8()..]),
        '=' => ('=', &v[1..]),
        _ => ('=', v),
    };
    let p = Printed::parse(rest.trim())?;
    Some(match kind {
        '<' => ReportedP::Below(p.value),
        '>' => ReportedP::Above(p.value),
        _ => ReportedP::Equals(p),
    })
}

/// The direction of a sign before a number: below ("<", "≤", "⩽") or above (">", "≥", "⩾").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Direction {
    Below,
    Above,
}

/// The direction `c` gives, if it is one of those signs.
fn direction(c: char) -> Option<Direction> {
    match c {
        '<' | '\u{2264}' | '\u{2a7d}' => Some(Direction::Below),
        '>' | '\u{2265}' | '\u{2a7e}' => Some(Direction::Above),
        _ => None,
    }
}

/// Whether `quote` prints `value` only after a sign of the other direction than `wants`: the sign
/// right before each place it prints the number, past spaces. A quote that prints it with no sign,
/// or with the same one too, passes, so a threshold named in words ("the 0.05 level") is no alarm.
fn other_sign(value: Printed, wants: Direction, quote: &str) -> bool {
    let signs: Vec<Option<Direction>> = (NUMBER.find_iter(quote))
        .filter(|m| {
            Printed::parse(m.as_str()).is_some_and(|n| {
                n.decimals == value.decimals && (n.value == value.value || n.value == -value.value)
            })
        })
        .map(|m| {
            quote[..m.start()]
                .trim_end()
                .chars()
                .next_back()
                .and_then(direction)
        })
        .collect();
    signs.iter().any(|&s| s.is_some_and(|s| s != wants)) && !signs.contains(&Some(wants))
}

/// The two ends of an interval as printed: "0.60–0.94", "0.60 to 0.94", "(−0.20, 0.10)" or
/// "0.60-0.94"; a minus before a number stays its sign ("−0.20 to 0.10", "-1.2--0.4").
pub fn interval(value: &str) -> Option<(&str, &str)> {
    static RANGE: LazyLock<Regex> = LazyLock::new(|| {
        let num = r"[-\u{2212}+]?(?:\d+(?:\.\d+)?|\.\d+)";
        let dash = r"\u{2013}|\u{2014}|\u{2012}|\bto\b|,|;|-";
        Regex::new(&format!(
            r"^\s*[(\[]?\s*({num})\s*({dash})\s*({num})\s*[)\]]?\s*$"
        ))
        .expect("a valid pattern")
    });
    static THOUSANDS: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\d{3}(?:\.\d+)?$").expect("a valid pattern"));
    let c = RANGE.captures(value)?;
    let upper = c.get(3)?.as_str();
    // "1,234" and "4,520.5" are one number with a thousands comma, not two ends.
    if &c[2] == "," && THOUSANDS.is_match(upper) {
        return None;
    }
    Some((c.get(1)?.as_str(), upper))
}

/// The receipt of a confidence interval ("0.60–0.94"): it holds when both its ends do, and the
/// first end that fails says why. A value that is no interval is checked as one number.
pub fn interval_receipt(c: &Cited, doc: &Doc, cannot_check: &[bool]) -> Receipt {
    let Some((lower, upper)) = interval(&c.value) else {
        return receipt(c, doc, cannot_check);
    };
    let end = |v: &str| {
        let one = Cited {
            value: v.to_owned(),
            ..c.clone()
        };
        receipt(&one, doc, cannot_check)
    };
    let (a, b) = (end(lower), end(upper));
    match a.passes() {
        true => b,
        false => a,
    }
}

/// The receipt of one cited value in `doc`. `cannot_check` marks the pages (from 0) whose text
/// cannot show numbers right; a value cited there is not checked. A p value may carry its sign
/// ("<0.05"): the number after it is the value checked.
pub fn receipt(c: &Cited, doc: &Doc, cannot_check: &[bool]) -> Receipt {
    let number = c
        .value
        .trim()
        .trim_start_matches(['p', 'P', '<', '>', '=', ' ', '\u{2264}', '\u{2265}']);
    let Some(value) = printed_value(number) else {
        return Receipt::NotANumber;
    };
    let Some(index) = (c.page as usize)
        .checked_sub(1)
        .filter(|&i| i < doc.pages.len())
    else {
        return Receipt::NoSuchPage;
    };
    if cannot_check.get(index).copied().unwrap_or(false) {
        return Receipt::CannotCheck;
    }
    let page = compared(page_text(doc, index), false).0;
    let quote = compared(&c.quote, false).0;
    // The sign the value carries, if any ("<0.05", "P ≥ 0.1").
    let wants = (c
        .value
        .trim()
        .trim_start_matches(['p', 'P', ' '])
        .chars()
        .next())
    .and_then(direction);
    if !quote.is_empty() && page.contains(&quote) {
        let flipped = Printed {
            value: -value.value,
            ..value
        };
        return match printed_in(value, &quote) {
            true if wants.is_some_and(|w| other_sign(value, w, &quote)) => Receipt::OtherSign,
            true => Receipt::Holds,
            false if minus_as_two(value, &quote) => Receipt::CannotCheck,
            false if printed_in(flipped, &quote) => Receipt::OtherSign,
            false => Receipt::NotInQuote,
        };
    }
    if printed_in(value, &page) {
        return Receipt::OnPage;
    }
    if minus_as_two(value, &page) {
        return Receipt::CannotCheck;
    }
    let elsewhere = (!quote.is_empty())
        .then(|| {
            (0..doc.pages.len()).find(|&i| compared(page_text(doc, i), false).0.contains(&quote))
        })
        .flatten();
    match elsewhere {
        Some(i) => Receipt::OtherPage(i as u32 + 1),
        None => Receipt::NotOnPage,
    }
}

/// A p value printed as a significance mark, not a number: stars, daggers, or "ns".
fn mark(value: &str) -> Option<&str> {
    let v = value.trim();
    let stars = !v.is_empty()
        && v.chars()
            .all(|c| matches!(c, '*' | '\u{2020}' | '\u{2021}'));
    (stars || ns(v)).then_some(v)
}

/// Whether `word` is "ns" or "n.s.", in any case.
fn ns(word: &str) -> bool {
    matches!(
        word.trim_end_matches('.').to_ascii_lowercase().as_str(),
        "ns" | "n.s" | "not significant"
    )
}

/// Whether `text` prints `mark`: stars anywhere, "ns" only as a word of its own ("means" has none).
fn prints_mark(text: &str, mark: &str) -> bool {
    match ns(mark) {
        true => (text.split(|c: char| c.is_whitespace() || "(),;:[]".contains(c))).any(ns),
        false => text.contains(mark),
    }
}

/// The receipt of a p value printed as a mark (`mark`): its quote is on the page and holds the
/// mark. A page with U+FFFD in its text may have lost its marks ("-.893**" read as "-.893" and
/// two U+FFFD), so a mark missing from it cannot be checked.
fn mark_receipt(c: &Cited, mark: &str, doc: &Doc, cannot_check: &[bool]) -> Receipt {
    let Some(index) = (c.page as usize)
        .checked_sub(1)
        .filter(|&i| i < doc.pages.len())
    else {
        return Receipt::NoSuchPage;
    };
    if cannot_check.get(index).copied().unwrap_or(false) {
        return Receipt::CannotCheck;
    }
    let text = page_text(doc, index);
    let lost = text.contains('\u{fffd}');
    let page = compared(text, false).0;
    let quote = compared(&c.quote, false).0;
    let mark = compared(mark, false).0;
    if !quote.is_empty() && page.contains(&quote) {
        return match prints_mark(&quote, &mark) {
            true => Receipt::Holds,
            false if lost => Receipt::CannotCheck,
            false => Receipt::NotInQuote,
        };
    }
    match () {
        _ if prints_mark(&page, &mark) => Receipt::OnPage,
        _ if lost => Receipt::CannotCheck,
        _ => Receipt::NotOnPage,
    }
}

/// The page's words for each kind of spread.
static SAYS_SE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bS\.?E\.?M?\b|\bs\.e\.(?:m\.)?|(?i:standard errors?)").expect("a valid pattern")
});
static SAYS_SD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bS\.?D\.?\b|\bs\.d\.|(?i:standard deviations?)").expect("a valid pattern")
});
static SAYS_LSD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bLSD\b|(?i:least significant difference)").expect("a valid pattern")
});

static SAYS_CI: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bC\.?I\.?\b|(?i:confidence (?:interval|limit))").expect("a valid pattern")
});

/// The levels a text prints for confidence intervals ("95% CI", "90 % confidence"), in percent.
fn ci_levels(text: &str) -> BTreeSet<String> {
    static LEVEL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(\d{2}(?:\.\d+)?)\s*%\s*(?:CI\b|C\.I\.|confidence|CL\b)")
            .expect("a valid pattern")
    });
    (LEVEL.captures_iter(text))
        .map(|c| c[1].to_owned())
        .collect()
}

/// The level of a row's intervals as its note or its spreads' quotes say ("90% CI"), as a
/// fraction; `None` when they say none, or more than one.
pub fn ci_level(row: &Row) -> Option<f64> {
    let mut text = row.note.clone().unwrap_or_default();
    for c in [&row.treatment_spread, &row.control_spread]
        .into_iter()
        .flatten()
    {
        text.push(' ');
        text.push_str(&c.quote);
    }
    let levels = ci_levels(&text);
    match levels.len() {
        1 => levels.first()?.parse::<f64>().ok().map(|l| l / 100.0),
        _ => None,
    }
}

/// The spread type a page's words name, when they name exactly one of SD, SE and LSD, or none of
/// them and a confidence interval by its level or in words ("95% CI", "confidence limits"): a
/// half-width named SE on a page of "mean ± 95% CI" passed with no flag (PR 118 review, finding
/// 8). A bare "CI" is no name, as a crop paper's "chlorophyll index (CI)" is none.
fn page_names(text: &str) -> Option<SpreadType> {
    static CONFIDENCE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\bconfidence (?:intervals?|limits?)\b").expect("a valid pattern")
    });
    let named = [
        (SpreadType::Sd, SAYS_SD.is_match(text)),
        (SpreadType::Se, SAYS_SE.is_match(text)),
        (SpreadType::Lsd, SAYS_LSD.is_match(text)),
    ];
    let mut said = named.iter().filter(|(_, yes)| *yes).map(|(t, _)| *t);
    match (said.next(), said.next()) {
        (Some(t), None) => Some(t),
        (None, _) if !ci_levels(text).is_empty() || CONFIDENCE.is_match(text) => {
            Some(SpreadType::Ci)
        }
        _ => None,
    }
}

/// One problem a check found in a row, with what it found.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "problem", rename_all = "snake_case")]
pub enum Problem {
    /// A value's receipt failed.
    Receipt {
        /// The field ("treatment_mean").
        field: &'static str,
        /// The value as the model gave it.
        value: String,
        /// The page it cited, from 1.
        page: u32,
        /// What the receipt came to.
        receipt: Receipt,
    },
    /// The row names its spreads one way, and the page of a spread value names only another.
    SpreadNamed {
        /// What the row says.
        said: SpreadType,
        /// What the page says.
        page_says: SpreadType,
        /// The page, from 1.
        page: u32,
    },
    /// A count of replicates is not a whole number of at least 1.
    NotACount {
        /// The field.
        field: &'static str,
        /// The value as given.
        value: String,
    },
    /// Soft: a t test on the row's means, spreads and replicates disagrees on significance (at
    /// 0.05) with the p value the paper prints. Papers often test otherwise (adjusted, change
    /// scores, rank tests): on the Mac (arm A, 28 Dec) the 19 medicine rows that any p mismatch
    /// flagged held 104 right fields and 4 wrong ones, so a mismatch is only shown, and only when
    /// significance differs. Revisit when a row can say which test its p is from.
    PMismatch {
        /// The p a t test gives on the row's values.
        computed: f64,
        /// The p as the paper prints it.
        printed: String,
    },
    /// Soft: the two arms' SDs differ more than `SD_RATIO` times. Shown to the person only.
    SdRatio,
    /// Soft: a value's quote is not on its page word for word, though the value is.
    QuoteLoose {
        /// The field.
        field: &'static str,
        /// Whether the quote's words are on one line of the page with others between them
        /// (`along_a_line`): a row's label joined to a cell further along the row.
        along: bool,
    },
    /// Soft: the value is quoted from a table cell that two PDF readers read differently
    /// (`folio::cells::Second::Differs`), so a person should look at the cell.
    ReadersDiffer {
        /// The field.
        field: &'static str,
        /// The cell, as "p7.t0.r2.c1".
        cell: String,
        /// The cell's text as the prompt showed it (Docling's).
        text: String,
        /// The other reader's text.
        other: String,
    },
    /// Soft: a second reading of the paper gave this value otherwise (`other`, "none" when it gave
    /// none), so a person should look: on the Mac (28 Dec), of the values two readings of a paper
    /// gave differently, 21 of 22 (same text twice) and 37 of 41 (PDF and publisher text) held a
    /// wrong one, while 91 to 95% of the values they agreed on were right.
    ReadingsDiffer {
        /// The field ("treatment_mean", or "spread_type").
        field: &'static str,
        /// What the other reading gave.
        other: String,
    },
    /// Soft: only one of two readings of the paper gave this row.
    OneReading,
    /// Soft: the extra reading of what the readings missed (`gaps`) gave this value (`field`), or
    /// this whole row (`None`), and its receipt passed; no earlier reading gave it.
    FoundLate {
        /// The field it filled, or `None` for a row it added.
        field: Option<&'static str>,
    },
    /// Soft: the value is quoted from a chart line (`charts`): read from a picture of a chart,
    /// with a range, not printed, so a person should look at the chart.
    FromChart {
        /// The field.
        field: &'static str,
        /// The chart mark, as "p3.c0.0.m1".
        mark: String,
    },
    /// Soft: the value is quoted from text OCR read from a picture of its page
    /// (`run::from_picture`), not from the PDF's text, so a person should look at the page.
    FromPicture {
        /// The field.
        field: &'static str,
        /// The page, from 1.
        page: u32,
    },
    /// Soft: the row's spreads are confidence intervals, but the page of its spread does not
    /// name a confidence interval, so they may be an IQR or a range printed the same way.
    CiUnnamed {
        /// The page, from 1.
        page: u32,
    },
    /// Soft: the row's intervals are taken as 95%, but neither the row nor the page of its
    /// spread says 95% alone: the page prints `found` levels (none, or several).
    CiLevel {
        /// The page, from 1.
        page: u32,
        /// The levels the page prints, in percent.
        found: Vec<String>,
    },
    /// Soft: the quote of one arm's mean or spread names the other arm and not its own, as
    /// "Control 4.87 \u{b1} 0.28" for the treatment's mean does: arms swapped this way turned
    /// +11.3% into -10.1% and passed every receipt (PR 118 review, finding 9).
    OtherArm {
        /// The field.
        field: &'static str,
    },
    /// Soft: the value is quoted from a table that also gives another measure of its outcome for
    /// its arm (`measures::other_measures`): a change beside a score, or another analysis
    /// population, so a person checks which one the question wants.
    OtherMeasure {
        /// The field.
        field: &'static str,
        /// What else the table gives, as "Mean change from BL; % MCID".
        other: String,
    },
    /// The row's own words break a rule of the review's protocol (`protocol::check`): a change
    /// score where the rules take final values, a weight per plant where they take yields per
    /// area, a mean over years where they take each year.
    Rule {
        /// The protocol's key ("Form").
        rule: &'static str,
        /// What the rule takes ("final value").
        want: String,
        /// What the row gives instead ("measure \"change\"").
        found: String,
    },
    /// Soft: the row's note says the paper gives it only outside the review's rules
    /// (`protocol::OUTSIDE`), so a person decides whether it goes in.
    OutsideRules {
        /// The note's words after the marker.
        why: String,
    },
    /// Soft: the row's note says the reading was not sure of a value it gave (`run::UNSURE`), as
    /// the prompt asks with `LARCH_META_NULLS=soft` in place of leaving the value empty.
    Unsure {
        /// The note's words after the marker.
        why: String,
    },
    /// Soft: the paper prints the row's spreads as a bare "±" that it never names, and the
    /// review's rules take such a spread as an SD (`protocol` key "Spread: yes"), so the row is
    /// pooled with it, and a person checks the paper does not mean an SE.
    SpreadTakenAsSd,
}

impl Problem {
    /// Whether the check is sure, so the model gets feedback on it. Soft ones are only shown.
    pub fn sure(&self) -> bool {
        !matches!(
            self,
            Problem::SdRatio
                | Problem::Receipt {
                    receipt: Receipt::CannotCheck,
                    ..
                }
                | Problem::PMismatch { .. }
                | Problem::QuoteLoose { .. }
                | Problem::ReadersDiffer { .. }
                | Problem::ReadingsDiffer { .. }
                | Problem::OneReading
                | Problem::FoundLate { .. }
                | Problem::FromChart { .. }
                | Problem::FromPicture { .. }
                | Problem::CiUnnamed { .. }
                | Problem::CiLevel { .. }
                | Problem::OtherArm { .. }
                | Problem::OtherMeasure { .. }
                | Problem::OutsideRules { .. }
                | Problem::Unsure { .. }
                | Problem::SpreadTakenAsSd
        )
    }
}

/// The words of `row`'s note after `marker`, when the note starts with it (case ignored): how a
/// model marks a row for the person ("outside the rules:", "unsure:").
pub(crate) fn note_after<'a>(row: &'a Row, marker: &str) -> Option<&'a str> {
    let note = row.note.as_deref()?.trim_start();
    let head = note.get(..marker.len())?;
    head.eq_ignore_ascii_case(marker)
        .then(|| note[marker.len()..].trim())
}

/// Every cited value of `row`, by field.
pub(crate) fn cited(row: &Row) -> [(&'static str, Option<&Cited>); 7] {
    [
        ("treatment_mean", row.treatment_mean.as_ref()),
        ("treatment_spread", row.treatment_spread.as_ref()),
        ("treatment_n", row.treatment_n.as_ref()),
        ("control_mean", row.control_mean.as_ref()),
        ("control_spread", row.control_spread.as_ref()),
        ("control_n", row.control_n.as_ref()),
        ("p_value", row.p_value.as_ref()),
    ]
}

/// A count as printed, when it is a whole number of at least 1.
fn count(c: &Cited) -> Option<f64> {
    let p = printed_value(&c.value)?;
    (p.value >= 1.0 && p.value.fract() == 0.0).then_some(p.value)
}

/// Every check on one row against its paper, sure ones first in field order, then the soft
/// ones. `cannot_check` as for [`receipt`].
pub fn check_row(row: &Row, doc: &Doc, cannot_check: &[bool]) -> Vec<Problem> {
    let mut out = Vec::new();
    let mut loose = Vec::new();
    for (field, c) in cited(row) {
        let Some(c) = c else { continue };
        let r = match (field, mark(&c.value)) {
            ("p_value", Some(m)) => mark_receipt(c, m, doc, cannot_check),
            ("treatment_spread" | "control_spread", _) if row.spread_type == SpreadType::Ci => {
                interval_receipt(c, doc, cannot_check)
            }
            _ => receipt(c, doc, cannot_check),
        };
        match r {
            Receipt::Holds => {}
            // Soft: code could not check the value, and a person must (PR 118 review, finding 7:
            // invented values on such a page passed with no flag and were pooled).
            Receipt::CannotCheck => loose.push(Problem::Receipt {
                field,
                value: c.value.clone(),
                page: c.page,
                receipt: r,
            }),
            Receipt::OnPage => loose.push(Problem::QuoteLoose {
                field,
                along: (c.page as usize)
                    .checked_sub(1)
                    .filter(|&i| i < doc.pages.len())
                    .is_some_and(|i| along_a_line(&c.quote, page_text(doc, i))),
            }),
            _ => out.push(Problem::Receipt {
                field,
                value: c.value.clone(),
                page: c.page,
                receipt: r,
            }),
        }
    }
    for (field, c, own, other) in [
        (
            "treatment_mean",
            &row.treatment_mean,
            &row.treatment,
            &row.control,
        ),
        (
            "treatment_spread",
            &row.treatment_spread,
            &row.treatment,
            &row.control,
        ),
        (
            "control_mean",
            &row.control_mean,
            &row.control,
            &row.treatment,
        ),
        (
            "control_spread",
            &row.control_spread,
            &row.control,
            &row.treatment,
        ),
    ] {
        if c.as_ref()
            .is_some_and(|c| names_other_arm(&c.quote, own, other))
        {
            loose.push(Problem::OtherArm { field });
        }
    }
    for (field, c) in [
        ("treatment_n", row.treatment_n.as_ref()),
        ("control_n", row.control_n.as_ref()),
    ] {
        if let Some(c) = c
            && count(c).is_none()
        {
            out.push(Problem::NotACount {
                field,
                value: c.value.clone(),
            });
        }
    }
    // The spread's name, on the page of the treatment's spread (the control's is most often on
    // the same page).
    if matches!(
        row.spread_type,
        SpreadType::Sd | SpreadType::Se | SpreadType::Lsd
    ) && let Some(c) = row
        .treatment_spread
        .as_ref()
        .or(row.control_spread.as_ref())
        && let Some(index) = (c.page as usize)
            .checked_sub(1)
            .filter(|&i| i < doc.pages.len())
        && !cannot_check.get(index).copied().unwrap_or(false)
        && let Some(page_says) = page_names(page_text(doc, index))
        && page_says != row.spread_type
    {
        out.push(Problem::SpreadNamed {
            said: row.spread_type,
            page_says,
            page: c.page,
        });
    }
    if row.spread_type == SpreadType::Ci
        && let Some(c) = row
            .treatment_spread
            .as_ref()
            .or(row.control_spread.as_ref())
        && let Some(index) = (c.page as usize)
            .checked_sub(1)
            .filter(|&i| i < doc.pages.len())
    {
        let page = page_text(doc, index);
        if !SAYS_CI.is_match(page) {
            loose.push(Problem::CiUnnamed { page: c.page });
        }
        let found = ci_levels(page);
        if ci_level(row).is_none() && !(found.len() == 1 && found.contains("95")) {
            loose.push(Problem::CiLevel {
                page: c.page,
                found: found.into_iter().collect(),
            });
        }
    }
    if let Some((a, b)) = arms(row) {
        if let Some(p) = row.p_value.as_ref()
            && let Some(reported) = reported_p(&p.value)
            && let Ok(check) = check_arms_p(&a, &b, TTest::Either, reported, 0.05)
            && let PCheck::DecisionError { computed } = check
        {
            loose.push(Problem::PMismatch {
                computed,
                printed: p.value.clone(),
            });
        }
        if sd_ratio_flag(sd_of(&a), sd_of(&b)) {
            loose.push(Problem::SdRatio);
        }
    }
    out.extend(loose);
    out
}

/// The row's two arms as printed, when both have a mean, an SD or SE, and a count.
pub fn arms(row: &Row) -> Option<(PrintedArm, PrintedArm)> {
    let arm = |mean: Option<&Cited>, spread: Option<&Cited>, n: Option<&Cited>| {
        let spread = Printed::parse(spread?.value.trim())?;
        Some(PrintedArm {
            mean: Printed::parse(mean?.value.trim())?,
            spread: match row.spread_type {
                SpreadType::Sd => Spread::Sd(spread),
                SpreadType::Se => Spread::Se(spread),
                _ => return None,
            },
            n: count(n?)?,
        })
    };
    Some((
        arm(
            row.treatment_mean.as_ref(),
            row.treatment_spread.as_ref(),
            row.treatment_n.as_ref(),
        )?,
        arm(
            row.control_mean.as_ref(),
            row.control_spread.as_ref(),
            row.control_n.as_ref(),
        )?,
    ))
}

/// An arm's SD from its printed spread.
pub fn sd_of(a: &PrintedArm) -> f64 {
    match a.spread {
        Spread::Sd(p) => p.value,
        Spread::Se(p) => p.value * a.n.sqrt(),
    }
}

/// The name a spread type has in the form and in feedback.
pub(crate) fn name(t: SpreadType) -> &'static str {
    match t {
        SpreadType::Sd => "SD",
        SpreadType::Se => "SE",
        SpreadType::Lsd => "LSD",
        SpreadType::Cv => "CV",
        SpreadType::Ci => "CI",
        SpreadType::None => "none",
    }
}

/// How the feedback names a row: its number from 1 and what it compares.
pub fn label(i: usize, row: &Row) -> String {
    let mut out = format!("Row {} ({} vs {}", i + 1, row.treatment, row.control);
    for part in [&row.site, &row.year].into_iter().flatten() {
        out.push_str(", ");
        out.push_str(part);
    }
    out.push(')');
    out
}

/// One line of feedback for a sure problem: the place, what the check found, and what passes.
fn line(problem: &Problem) -> Option<String> {
    Some(match problem {
        Problem::Receipt {
            field,
            value,
            page,
            receipt,
        } => match receipt {
            Receipt::NotInQuote => format!(
                "{field} \"{value}\" is not in your quote on page {page}. Copy the number \
                 exactly as printed, with all its decimals, and quote the words around it."
            ),
            Receipt::OtherPage(p) => format!(
                "{field} \"{value}\": your quote is on page {p}, not page {page}. Give the page \
                 the value is on."
            ),
            Receipt::NotOnPage => format!(
                "{field} \"{value}\" is not printed on page {page}. Find the page that prints \
                 it and copy it from there, or give null if the paper does not report it."
            ),
            Receipt::NoSuchPage if *page == 0 => format!(
                "{field} \"{value}\" came alone. Give it as {{\"value\", \"page\", \"quote\"}}: \
                 the page it is printed on and the words around it, or null if the paper does not \
                 report it."
            ),
            Receipt::NoSuchPage => format!(
                "{field} \"{value}\": the paper has no page {page}. Give the page as a PDF \
                 viewer counts it, from 1."
            ),
            Receipt::NotANumber => format!(
                "{field} \"{value}\" is not a number as printed. Give the number alone, as the \
                 paper prints it."
            ),
            Receipt::OtherSign => format!(
                "{field} \"{value}\": your quote on page {page} prints this number after the other \
                 sign. Give the sign as the paper prints it."
            ),
            Receipt::Holds | Receipt::OnPage | Receipt::CannotCheck => return None,
        },
        Problem::SpreadNamed {
            said,
            page_says,
            page,
        } => format!(
            "spread_type is \"{}\", but page {page} names only {} for its spreads. Read what the \
             table or its note says the ± values are.",
            name(*said),
            name(*page_says)
        ),
        Problem::NotACount { field, value } => format!(
            "{field} \"{value}\" is not a whole count. Give the number of replicates (plots, \
             plants) behind each mean."
        ),
        Problem::Rule { rule, want, found } => format!(
            "the row gives {found}, but the review's rules take {rule}: {want}. Give the values \
             the rules take where the paper prints them. If it prints none, keep the values and \
             start the row's note with \"{}\" and the rule.",
            super::protocol::OUTSIDE
        ),
        Problem::SdRatio
        | Problem::PMismatch { .. }
        | Problem::QuoteLoose { .. }
        | Problem::ReadersDiffer { .. }
        | Problem::ReadingsDiffer { .. }
        | Problem::OneReading
        | Problem::FoundLate { .. }
        | Problem::FromChart { .. }
        | Problem::FromPicture { .. }
        | Problem::CiUnnamed { .. }
        | Problem::CiLevel { .. }
        | Problem::OtherArm { .. }
        | Problem::OtherMeasure { .. }
        | Problem::OutsideRules { .. }
        | Problem::Unsure { .. }
        | Problem::SpreadTakenAsSd => {
            return None;
        }
    })
}

/// A table row's id as the prompt's table lines print it, "[p7.t0.r2]", or a cell's,
/// "[p7.t0.r2.c1]".
static CELL_ID: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\[p(\d+)\.t(\d+)\.r(\d+)(?:\.c(\d+))?\]").expect("a valid pattern")
});

/// The soft problems of `row` that two PDF readers show: a value quoted from a table row (by the
/// row's or cell's id its quote starts with) whose one cell holding the value the two readers
/// read differently. A cell both read the same, or only one read, gives none. On 52 crop papers
/// Docling's text was right in 97.7% of the cells the readers read differently, against 98.1%
/// where they agreed, so this is a note for the person, not a failure. Revisit with a stronger
/// second reader.
pub fn two_readers(row: &Row, cells: &[PdfCell]) -> Vec<Problem> {
    let mut out = Vec::new();
    for (field, c) in cited(row) {
        let Some(c) = c else { continue };
        let Some(m) = CELL_ID.captures(&c.quote) else {
            continue;
        };
        let n = |i: usize| m.get(i).and_then(|g| g.as_str().parse::<usize>().ok());
        let (Some(page), Some(table), Some(r)) = (n(1), n(2), n(3)) else {
            continue;
        };
        let Some(value) = Printed::parse(c.value.trim()) else {
            continue;
        };
        // The one cell of that row (or the cell named) that holds the value.
        let mut holding = cells.iter().filter(|cell| {
            (cell.id.page, cell.id.table, cell.id.row) == (page, table, r)
                && n(4).is_none_or(|col| cell.id.col == col)
                && printed_in(value, &cell.text)
        });
        if let (Some(cell), None) = (holding.next(), holding.next())
            && let Second::Differs(other) = &cell.second
        {
            out.push(Problem::ReadersDiffer {
                field,
                cell: cell.id.to_string(),
                text: cell.text.clone(),
                other: other.clone(),
            });
        }
    }
    out
}

/// Words of two letters or more and numbers of `text`, lower case: what two readings of one label
/// share.
fn tokens(text: &str) -> BTreeSet<String> {
    static TOKEN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[a-z]{2,}|\d+(?:\.\d+)?").expect("a valid pattern"));
    let text = text.to_lowercase();
    (TOKEN.find_iter(&text))
        .map(|m| m.as_str().to_owned())
        .collect()
}

/// How alike two labels are, from 0 to 1: the share of the shorter one's words in the other, so
/// "CZP 200" and "CZP 200 mg" are alike. Two empty labels are alike, and an empty one is half
/// like any other (one reading may leave a site out).
fn alike(a: &str, b: &str) -> f64 {
    let (a, b) = (tokens(a), tokens(b));
    match a.len().min(b.len()) {
        0 if a.len() == b.len() => 1.0,
        0 => 0.5,
        n => a.intersection(&b).count() as f64 / n as f64,
    }
}

/// The numbers of `text` ("Kelpak 4 L/ha" has 4, "2012/2013" has 2012 and 2013).
fn label_numbers(text: &str) -> BTreeSet<String> {
    (tokens(text).into_iter())
        .filter(|t| t.starts_with(|c: char| c.is_ascii_digit()))
        .collect()
}

/// Whether `quote` names the arm labelled `other` and not the one labelled `own`, by the words
/// each label has that the other has not: "Control 4.87" for "Kelpak" against "Control". A quote
/// with neither arm's words, as a table cell's numbers alone, or with both, names no other arm.
fn names_other_arm(quote: &str, own: &str, other: &str) -> bool {
    let words = |t: &str| -> BTreeSet<String> {
        (tokens(t).into_iter())
            .filter(|w| w.starts_with(|c: char| c.is_ascii_alphabetic()))
            .collect()
    };
    let (quote, own, other) = (words(quote), words(own), words(other));
    let names =
        |a: &BTreeSet<String>, b: &BTreeSet<String>| a.difference(b).any(|w| quote.contains(w));
    names(&other, &own) && !names(&own, &other)
}

/// Whether two labels name different things by their numbers: both have numbers and share none,
/// as two doses ("Kelpak 2 L/ha" and "Kelpak 4 L/ha") or two years ("2012" and "2013") do.
fn numbers_differ(a: &str, b: &str) -> bool {
    let (a, b) = (label_numbers(a), label_numbers(b));
    !a.is_empty() && !b.is_empty() && a.is_disjoint(&b)
}

/// How alike two rows' labels are: treatment, control, outcome, and site with year, each from 0
/// to 1; `None` unless their treatments and outcomes are more than half alike ("grain yield" and
/// "straw yield" are not), and when their treatments or years name different numbers or their
/// sites share no word: another dose, year or site is another comparison, never the same one read
/// otherwise. Without that, a row the gap reading found for a dose or year no reading gave took
/// the place of the dose or year read, filled its empty values with its own and was never added.
fn rows_alike(a: &Row, b: &Row) -> Option<f64> {
    let year = |r: &Row| r.year.clone().unwrap_or_default();
    let sites_differ = matches!((&a.site, &b.site), (Some(x), Some(y))
        if !tokens(x).is_empty() && !tokens(y).is_empty() && alike(x, y) == 0.0);
    if numbers_differ(&a.treatment, &b.treatment)
        || numbers_differ(&year(a), &year(b))
        || sites_differ
    {
        return None;
    }
    let place = |r: &Row| {
        format!(
            "{} {} {}",
            r.site.as_deref().unwrap_or(""),
            r.year.as_deref().unwrap_or(""),
            r.time_point.as_deref().unwrap_or("")
        )
    };
    let (treatment, outcome) = (
        alike(&a.treatment, &b.treatment),
        alike(&a.outcome, &b.outcome),
    );
    (treatment > 0.5 && outcome > 0.5)
        .then(|| treatment + outcome + alike(&a.control, &b.control) + alike(&place(a), &place(b)))
}

/// Whether two rows give one comparison's numbers, whatever they call its arms: both give both
/// arms' means and spreads and they are the same, the counts are the same where both give them,
/// their outcomes are more than half alike (`alike`), and their years do not name different
/// numbers (`numbers_differ`). Two readings can name a treatment by its name in one and by the
/// paper's code for it in the other ("Kelpak" and "T2"), and a list that the token limit cut can
/// start again from its first row: each is one comparison, and pooled as two it counts twice
/// (PR 118 review, finding 1). Two comparisons of one paper seldom print the same four means and
/// spreads.
pub fn same_values(a: &Row, b: &Row) -> bool {
    let both = |x: &Option<Cited>, y: &Option<Cited>| {
        matches!((reading_of(x.as_ref()), reading_of(y.as_ref())),
            (Some(Ok(u)), Some(Ok(v))) if u == v)
    };
    let counts = |x: &Option<Cited>, y: &Option<Cited>| match (x, y) {
        (Some(_), Some(_)) => both(x, y),
        _ => true,
    };
    let year = |r: &Row| r.year.clone().unwrap_or_default();
    both(&a.treatment_mean, &b.treatment_mean)
        && both(&a.control_mean, &b.control_mean)
        && both(&a.treatment_spread, &b.treatment_spread)
        && both(&a.control_spread, &b.control_spread)
        && counts(&a.treatment_n, &b.treatment_n)
        && counts(&a.control_n, &b.control_n)
        && alike(&a.outcome, &b.outcome) > 0.5
        && !numbers_differ(&year(a), &year(b))
}

/// For each row of `first`, the row of `second` that reads the same comparison, each used once:
/// pairs go best first by how alike their labels are (`rows_alike`), then by nearness in the
/// lists. Values play no part, so a value two readings gave differently still pairs its rows.
pub fn pair_rows(first: &[Row], second: &[Row]) -> Vec<Option<usize>> {
    let mut pairs = Vec::new();
    for (i, a) in first.iter().enumerate() {
        for (j, b) in second.iter().enumerate() {
            if let Some(score) = rows_alike(a, b) {
                pairs.push((score, i.abs_diff(j), i, j));
            }
        }
    }
    pairs.sort_by(|p, q| {
        q.0.total_cmp(&p.0)
            .then((p.1, p.2, p.3).cmp(&(q.1, q.2, q.3)))
    });
    let (mut out, mut used) = (vec![None; first.len()], vec![false; second.len()]);
    for (_, _, i, j) in pairs {
        if out[i].is_none() && !used[j] {
            out[i] = Some(j);
            used[j] = true;
        }
    }
    out
}

/// A cited value for comparing two readings: its number, or its text when it is none.
fn reading_of(c: Option<&Cited>) -> Option<Result<f64, String>> {
    c.map(|c| {
        let v = c.value.trim().replace('\u{2212}', "-");
        printed_value(&v).map(|p| p.value).ok_or(v)
    })
}

/// Whether two readings give the same value of `field`: the same number, or for a p value the
/// same sign and number however it is spaced or prefixed ("<0.05", "< 0.05", "P<0.05"; "ns" and
/// "NS"), or the same text.
pub(crate) fn same_reading(field: &str, a: Option<&Cited>, b: Option<&Cited>) -> bool {
    let p = |c: Option<&Cited>| {
        let v = c?.value.replace('\u{2212}', "-");
        let v = v.trim();
        reported_p(v).or_else(|| reported_p(&v.replace(' ', "")))
    };
    match (field, a, b) {
        ("p_value", Some(_), Some(_)) if p(a).is_some() && p(b).is_some() => {
            let num = |r: ReportedP| match r {
                ReportedP::Equals(p) => ('=', p.value),
                ReportedP::Below(v) => ('<', v),
                ReportedP::Above(v) => ('>', v),
            };
            p(a).map(num) == p(b).map(num)
        }
        _ => reading_of(a) == reading_of(b),
    }
}

/// The values a second reading `other` of `row` gives otherwise: each cited field whose number
/// (or text) differs, or that only one gives (`same_reading`), and the spreads' name.
pub fn readings_differ(row: &Row, other: &Row) -> Vec<Problem> {
    let mut out = Vec::new();
    for ((field, a), (_, b)) in cited(row).into_iter().zip(cited(other)) {
        if !same_reading(field, a, b) {
            out.push(Problem::ReadingsDiffer {
                field,
                other: b.map_or("none".into(), |c| format!("\"{}\"", c.value)),
            });
        }
    }
    if row.spread_type != other.spread_type {
        out.push(Problem::ReadingsDiffer {
            field: "spread_type",
            other: format!("\"{}\"", name(other.spread_type)),
        });
    }
    // Two readings that took the means from different time points or as different measures
    // disagree on where the numbers come from, even when the numbers happen to agree.
    let measure = |r: &Row| r.measure.unwrap_or(Measure::Mean);
    if measure(row) != measure(other) {
        out.push(Problem::ReadingsDiffer {
            field: "measure",
            other: serde_json::to_string(&measure(other)).unwrap_or_default(),
        });
    }
    // Another week ("week 12" and "week 24"), dose ("200 mg" and "400 mg") or unit names another
    // comparison, or the same numbers read from another place (PR 118 review, finding 10).
    if let (Some(a), Some(b)) = (&row.time_point, &other.time_point)
        && (alike(a, b) < 0.5 || numbers_differ(a, b))
    {
        out.push(Problem::ReadingsDiffer {
            field: "time_point",
            other: format!("\"{b}\""),
        });
    }
    if let (Some(a), Some(b)) = (&row.unit, &other.unit)
        && !same_unit(a, b)
    {
        out.push(Problem::ReadingsDiffer {
            field: "unit",
            other: format!("\"{b}\""),
        });
    }
    for (field, a, b) in [
        ("treatment", &row.treatment, &other.treatment),
        ("control", &row.control, &other.control),
    ] {
        if numbers_differ(a, b) {
            out.push(Problem::ReadingsDiffer {
                field,
                other: format!("\"{b}\""),
            });
        }
    }
    out
}

/// Whether two units as printed name one unit: the same yield unit (`YieldUnit`: "t ha-1" and
/// "Mg/ha"), or the same text once spaces and case are set aside and "x-1" is read as "/x"
/// ("g plant-1" and "g/plant").
fn same_unit(a: &str, b: &str) -> bool {
    if let (Some(x), Some(y)) = (YieldUnit::parse(a, None), YieldUnit::parse(b, None)) {
        return x == y;
    }
    let plain = |s: &str| -> String {
        (s.split_whitespace())
            .map(|w| {
                let w = (w.to_lowercase())
                    .replace(['\u{207b}', '\u{2212}'], "-")
                    .replace('\u{b9}', "1");
                match w.strip_suffix("-1") {
                    Some(stem) if !stem.is_empty() => format!("/{stem}"),
                    _ => w,
                }
            })
            .collect()
    };
    plain(a) == plain(b)
}

/// A problem's check and the field it is on, if any: two problems with the same key are the same
/// check failing on the same value, whatever they found.
fn key(problem: &Problem) -> (&'static str, Option<&'static str>) {
    match problem {
        Problem::Receipt { field, .. } => ("receipt", Some(*field)),
        Problem::SpreadNamed { .. } => ("spread_named", None),
        Problem::NotACount { field, .. } => ("not_a_count", Some(*field)),
        Problem::PMismatch { .. } => ("p_mismatch", None),
        Problem::SdRatio => ("sd_ratio", None),
        Problem::QuoteLoose { field, .. } => ("quote_loose", Some(*field)),
        Problem::ReadersDiffer { field, .. } => ("readers_differ", Some(*field)),
        Problem::ReadingsDiffer { field, .. } => ("readings_differ", Some(*field)),
        Problem::OneReading => ("one_reading", None),
        Problem::FoundLate { field } => ("found_late", *field),
        Problem::FromChart { field, .. } => ("from_chart", Some(*field)),
        Problem::FromPicture { field, .. } => ("from_picture", Some(*field)),
        Problem::CiUnnamed { .. } => ("ci_unnamed", None),
        Problem::CiLevel { .. } => ("ci_level", None),
        Problem::OtherArm { field } => ("other_arm", Some(*field)),
        Problem::OtherMeasure { field, .. } => ("other_measure", Some(*field)),
        Problem::Rule { rule, .. } => ("rule", Some(*rule)),
        Problem::OutsideRules { .. } => ("outside_rules", None),
        Problem::Unsure { .. } => ("unsure", None),
        Problem::SpreadTakenAsSd => ("spread_taken_as_sd", None),
    }
}

/// Whether a row's answer after feedback, with problems `new`, may take the place of the first
/// answer's row, with problems `old`: it fails no sure check the first row passed, and passes at
/// least one that it failed. Else the first row stands, so feedback never makes a row worse by
/// the checks. On the Mac (arm A, 28 Dec), rows taken as they came back fixed none of 41 wrong
/// values and made 3 right ones wrong.
pub fn better(old: &[Problem], new: &[Problem]) -> bool {
    let sure =
        |ps: &[Problem]| -> BTreeSet<_> { ps.iter().filter(|p| p.sure()).map(key).collect() };
    let (old, new) = (sure(old), sure(new));
    new.is_subset(&old) && new.len() < old.len()
}

/// The rows, from 0, that feedback names: those with a sure problem it has a line for.
pub fn named(problems: &[Vec<Problem>]) -> Vec<usize> {
    (problems.iter().enumerate())
        .filter(|(_, ps)| ps.iter().any(|p| p.sure() && line(p).is_some()))
        .map(|(i, _)| i)
        .collect()
}

/// The feedback turn's message for one paper, or `None` when no row has a sure problem. It asks
/// for the named rows (`named`) alone, in order, so a second answer costs only what failed.
pub fn feedback(rows: &[Row], problems: &[Vec<Problem>]) -> Option<String> {
    let named = named(problems);
    if named.is_empty() {
        return None;
    }
    let mut lines = Vec::new();
    for &i in &named {
        for l in problems[i].iter().filter(|p| p.sure()).filter_map(line) {
            lines.push(format!("- {}: {l}", label(i, &rows[i])));
        }
    }
    let which: Vec<_> = named.iter().map(|i| format!("Row {}", i + 1)).collect();
    Some(format!(
        "Code checked your rows against the paper, and these values did not pass:\n{}\n\nRead \
         those places in the paper again. Then answer with a JSON list of only these {} rows, in \
         this order: {}. In each, fix every value that was wrong, or keep it and say why in the \
         row's note. Change nothing else in the row.",
        lines.join("\n"),
        named.len(),
        which.join(", ")
    ))
}

/// A soft problem's note for the person.
pub fn soft_note(problem: &Problem) -> Option<String> {
    match problem {
        Problem::SdRatio => Some(format!(
            "The two arms' SDs differ more than {SD_RATIO:.0}-fold."
        )),
        Problem::PMismatch { computed, printed } => Some(format!(
            "A t test on the row's numbers gives p = {computed:.3}, but the paper prints p \
             {printed}: check the test the paper used and the row's values."
        )),
        Problem::QuoteLoose { field, along: true } => Some(format!(
            "{field}: the quote joins a row's label to a cell further along its line: check \
             that the value is from the right column."
        )),
        Problem::QuoteLoose { field, along: false } => Some(format!(
            "{field}: the value is on its page, but the quote is not word for word."
        )),
        Problem::ReadersDiffer {
            field,
            cell,
            text,
            other,
        } => Some(format!(
            "{field}: two PDF readers read table cell {cell} as \"{text}\" and \"{other}\"."
        )),
        Problem::ReadingsDiffer { field, other } => Some(format!(
            "{field}: a second reading of the paper gave {other}."
        )),
        Problem::OneReading => Some("Only one of two readings of the paper gave this row.".into()),
        Problem::FoundLate { field: Some(field) } => Some(format!(
            "{field}: only the extra reading of what was missing gave this value."
        )),
        Problem::FoundLate { field: None } => {
            Some("Only the extra reading of what was missing gave this row.".into())
        }
        Problem::FromChart { field, mark } => Some(format!(
            "{field}: read from a chart ({mark}), not printed: check it against the chart."
        )),
        Problem::FromPicture { field, page } => Some(format!(
            "{field}: read by OCR from a picture of page {page}, not from the PDF's text: check it \
             against the page."
        )),
        Problem::CiUnnamed { page } => Some(format!(
            "The spreads are read as confidence intervals, but page {page} does not name one: \
             check they are not an IQR or a range."
        )),
        Problem::CiLevel { page, found } if found.is_empty() => Some(format!(
            "The intervals are taken as 95%, but page {page} prints no level: check it."
        )),
        Problem::CiLevel { page, found } => Some(format!(
            "The intervals are taken as 95%, but page {page} prints {}% intervals: check which.",
            found.join("%, ")
        )),
        Problem::OtherArm { field } => Some(format!(
            "{field}: its quote names the other arm and not this one: check that the arms are \
             not swapped."
        )),
        Problem::OtherMeasure { field, other } => Some(format!(
            "{field}: the table also gives {other} for this arm: check which the question wants."
        )),
        Problem::OutsideRules { why } => Some(format!(
            "Outside the review's rules: {why}. Decide whether the row goes in."
        )),
        Problem::Unsure { why } => Some(format!(
            "The reading was not sure of a value: {why}. Check it against the paper."
        )),
        Problem::SpreadTakenAsSd => Some(
            "The paper prints a bare \u{b1} it does not name; the review's rules take it as an SD: \
             check the paper does not mean an SE."
                .into(),
        ),
        _ => None,
    }
}

/// A problem as the person sees it flagged beside its row, sure or soft.
pub fn flag(problem: &Problem) -> String {
    match problem {
        Problem::Receipt {
            field,
            value,
            page,
            receipt,
        } => {
            let what = match receipt {
                Receipt::NotInQuote => "is not in its quote".to_owned(),
                Receipt::OtherPage(p) => format!("is quoted from page {p}"),
                Receipt::NotOnPage => "is not on its page".to_owned(),
                Receipt::NoSuchPage if *page == 0 => {
                    return format!("{field} {value} has no page or quote");
                }
                Receipt::NoSuchPage => "cites a page the paper does not have".to_owned(),
                Receipt::NotANumber => "is not a number".to_owned(),
                Receipt::OtherSign => "has the other sign than its quote".to_owned(),
                Receipt::CannotCheck => "could not be checked: the page's text may print ± or a \
                                         minus sign as a digit, so check it in the paper"
                    .to_owned(),
                Receipt::Holds | Receipt::OnPage => "passed".to_owned(),
            };
            format!("{field} {value} (page {page}) {what}")
        }
        Problem::SpreadNamed {
            said,
            page_says,
            page,
        } => format!(
            "spread named {}, but page {page} names only {}",
            name(*said),
            name(*page_says)
        ),
        Problem::NotACount { field, value } => format!("{field} {value} is not a count"),
        Problem::Rule { rule, want, found } => {
            format!("{found} breaks the review's rule {rule}: {want}")
        }
        Problem::SdRatio
        | Problem::PMismatch { .. }
        | Problem::QuoteLoose { .. }
        | Problem::ReadersDiffer { .. }
        | Problem::ReadingsDiffer { .. }
        | Problem::OneReading
        | Problem::FoundLate { .. }
        | Problem::FromChart { .. }
        | Problem::FromPicture { .. }
        | Problem::CiUnnamed { .. }
        | Problem::CiLevel { .. }
        | Problem::OtherArm { .. }
        | Problem::OtherMeasure { .. }
        | Problem::OutsideRules { .. }
        | Problem::Unsure { .. }
        | Problem::SpreadTakenAsSd => soft_note(problem).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folio::{Page, Rep};

    /// A two-page document: a results table on page 2.
    fn doc() -> Doc {
        let p1 = "Materials and methods. Each treatment had four replicate plots.\n";
        let p2 = "Table 2. Grain yield (t ha-1). Values are means \u{b1} SE (n = 4).\n\
                  Control 4.87 \u{b1} 0.28 b\nKelpak 5.42 \u{b1} 0.31 a\np = 0.23\n";
        let text = format!("{p1}{p2}");
        Doc {
            index: 0,
            name: "trial.pdf".into(),
            sha256: String::new(),
            rep: Rep::Pdf,
            pages: vec![
                Page {
                    start: 0,
                    end: p1.len(),
                    label: None,
                },
                Page {
                    start: p1.len(),
                    end: text.len(),
                    label: None,
                },
            ],
            text,
        }
    }

    /// A mean copied with its separation letters is its number, and its quote, which keeps the
    /// letters, still holds it; a value that is not a number and letters stays as it was.
    #[test]
    fn a_mean_s_letters_are_not_its_value() {
        let cited = |v: &str| -> Cited {
            serde_json::from_value(
                serde_json::json!({"value": v, "page": 2, "quote": "Kelpak 5.42 \u{b1} 0.31 a"}),
            )
            .unwrap()
        };
        for (printed, value) in [
            ("5.42 a", "5.42"),
            ("5.42a", "5.42"),
            ("5.42 ab", "5.42"),
            ("5.42\u{1d43}\u{1d47}", "5.42"),
            ("5.42 a b", "5.42"),
            ("12.3 abcd", "12.3"),
            ("\u{2212}0.4 bc", "\u{2212}0.4"),
            ("5.42", "5.42"),
            ("ns", "ns"),
            ("<0.05", "<0.05"),
            ("5.42 abcde", "5.42 abcde"),
            ("0.0l", "0.0l"),
            ("0.000 l", "0.000 l"),
            ("4.O", "4.O"),
            ("12.5 bI", "12.5 bI"),
            ("a 5.42", "a 5.42"),
        ] {
            assert_eq!(cited(printed).value, value, "{printed}");
        }
        assert_eq!(receipt(&cited("5.42 a"), &doc(), &[]), Receipt::Holds);
        let alone: Cited = serde_json::from_value(serde_json::json!("4.87b")).unwrap();
        assert_eq!(alone.value, "4.87");
    }

    /// A threshold's sign is the result: the other one fails even when the number is in the
    /// quote; no sign, or the same one, holds (the PR 115 review, 29 Dec).
    #[test]
    fn a_threshold_needs_the_sign_its_quote_prints() {
        let mut d = doc();
        d.text
            .push_str("Protein did not differ (p > 0.05); yield did (p<0.05) at the 0.05 level.\n");
        d.pages[1].end = d.text.len();
        let r = |v: &str, q: &str| receipt(&c(v, 2, q).unwrap(), &d, &[]);
        assert_eq!(r("<0.05", "did not differ (p > 0.05)"), Receipt::OtherSign);
        assert_eq!(
            r("P \u{2265} 0.05", "yield did (p<0.05)"),
            Receipt::OtherSign
        );
        assert_eq!(r("<0.05", "yield did (p<0.05)"), Receipt::Holds);
        assert_eq!(r("\u{2264}0.05", "yield did (p<0.05)"), Receipt::Holds);
        assert_eq!(r(">0.05", "did not differ (p > 0.05)"), Receipt::Holds);
        assert_eq!(r("<0.05", "at the 0.05 level"), Receipt::Holds);
        assert_eq!(r("0.23", "p = 0.23"), Receipt::Holds);
        assert!(!Receipt::OtherSign.passes());
    }

    fn c(value: &str, page: u32, quote: &str) -> Option<Cited> {
        Some(Cited {
            value: value.into(),
            page,
            quote: quote.into(),
        })
    }

    fn row() -> Row {
        Row {
            treatment: "Kelpak".into(),
            control: "Control".into(),
            outcome: "grain yield".into(),
            site: None,
            year: None,
            unit: Some("t ha-1".into()),
            time_point: None,
            measure: None,
            spread_type: SpreadType::Se,
            treatment_mean: c("5.42", 2, "Kelpak 5.42 \u{b1} 0.31 a"),
            treatment_spread: c("0.31", 2, "Kelpak 5.42 \u{b1} 0.31 a"),
            treatment_n: c("4", 2, "(n = 4)"),
            control_mean: c("4.87", 2, "Control 4.87 \u{b1} 0.28 b"),
            control_spread: c("0.28", 2, "Control 4.87 \u{b1} 0.28 b"),
            control_n: c("4", 1, "four replicate plots"),
            p_value: c("0.23", 2, "p = 0.23"),
            note: None,
        }
    }

    #[test]
    fn receipts() {
        let d = doc();
        let r = |v: &str, page: u32, q: &str| receipt(&c(v, page, q).unwrap(), &d, &[]);
        assert_eq!(r("5.42", 2, "Kelpak 5.42 \u{b1} 0.31"), Receipt::Holds);
        // Typed with a digit swapped: the quote is the page's, the value is not in it.
        assert_eq!(r("5.24", 2, "Kelpak 5.42 \u{b1} 0.31"), Receipt::NotInQuote);
        // A retyped decimal is not the printed number.
        assert_eq!(r("5.420", 2, "Kelpak 5.42"), Receipt::NotInQuote);
        // A loose quote, but the value is printed on the page.
        assert_eq!(r("5.42", 2, "Kelpak yield 5.42"), Receipt::OnPage);
        // A count spelled out holds.
        assert_eq!(r("4", 1, "four replicate plots"), Receipt::Holds);
        assert_eq!(r("3", 2, "four replicate plots"), Receipt::OtherPage(1));
        assert_eq!(r("6.10", 2, "Kelpak 6.10"), Receipt::NotOnPage);
        assert_eq!(r("5.42", 3, "Kelpak 5.42"), Receipt::NoSuchPage);
        assert_eq!(r("high", 2, "Kelpak"), Receipt::NotANumber);
        assert_eq!(r("<0.05", 2, "p = 0.23"), Receipt::NotInQuote);
        // A minus set as an en dash, copied as printed or typed as a hyphen, holds, and the end
        // of a range with an en dash still holds a positive value.
        let mut d = doc();
        d.text
            .push_str("Subsidence \u{2013}0.38 (0.37) mm; CI 0.60\u{2013}0.94.\n");
        d.pages[1].end = d.text.len();
        let r = |v: &str, q: &str| receipt(&c(v, 2, q).unwrap(), &d, &[]);
        assert_eq!(
            r("\u{2013}0.38", "Subsidence \u{2013}0.38 (0.37)"),
            Receipt::Holds
        );
        assert_eq!(r("-0.38", "Subsidence \u{2013}0.38 (0.37)"), Receipt::Holds);
        assert_eq!(r("0.94", "CI 0.60\u{2013}0.94"), Receipt::Holds);
        // A page whose fonts may misprint numbers is not checked.
        assert_eq!(
            receipt(&c("6.10", 2, "x").unwrap(), &d, &[false, true]),
            Receipt::CannotCheck
        );
    }

    #[test]
    fn reads_p_values() {
        assert_eq!(reported_p("<0.05"), Some(ReportedP::Below(0.05)));
        assert_eq!(reported_p("P < .001"), Some(ReportedP::Below(0.001)));
        assert_eq!(reported_p("ns"), Some(ReportedP::Above(0.05)));
        assert!(matches!(reported_p("p = 0.23"), Some(ReportedP::Equals(p)) if p.value == 0.23));
        assert_eq!(reported_p("high"), None);
    }

    #[test]
    fn a_right_row_passes() {
        let problems = check_row(&row(), &doc(), &[]);
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!(feedback(&[row()], &[problems]), None);
    }

    #[test]
    fn an_se_named_as_sd_is_caught_twice() {
        let bad = Row {
            spread_type: SpreadType::Sd,
            ..row()
        };
        let problems = check_row(&bad, &doc(), &[]);
        // The page says SE only, and the SEs taken as SDs cannot give the printed p.
        assert!(problems.contains(&Problem::SpreadNamed {
            said: SpreadType::Sd,
            page_says: SpreadType::Se,
            page: 2
        }));
        assert!(
            problems
                .iter()
                .any(|p| matches!(p, Problem::PMismatch { .. })),
            "{problems:?}"
        );
        let text = feedback(std::slice::from_ref(&bad), &[problems]).unwrap();
        assert!(text.contains("Row 1 (Kelpak vs Control)"), "{text}");
        assert!(text.contains("page 2 names only SE"), "{text}");
    }

    /// "−0.1 ± 0.6" as one font's text reads it: the minus as "2", the ± as "6".
    #[test]
    fn a_minus_printed_as_a_two_cannot_be_checked() {
        let page = "Change from baseline to 26 weeks 20.1 6 0.6 20.1 6 0.6\n";
        let doc = Doc {
            index: 0,
            name: "trial.pdf".into(),
            sha256: String::new(),
            rep: Rep::Pdf,
            pages: vec![Page {
                start: 0,
                end: page.len(),
                label: None,
            }],
            text: page.into(),
        };
        let quoted = |value: &str, quote: &str| Cited {
            value: value.into(),
            page: 1,
            quote: quote.into(),
        };
        let quote = "Change from baseline to 26 weeks 20.1 6 0.6";
        assert_eq!(
            receipt(&quoted("-0.1", quote), &doc, &[]),
            Receipt::CannotCheck
        );
        assert_eq!(
            receipt(&quoted("-0.1", "26 weeks -0.1"), &doc, &[]),
            Receipt::CannotCheck
        );
        // Another negative value is still caught, and so is a positive one.
        assert_eq!(
            receipt(&quoted("-0.2", quote), &doc, &[]),
            Receipt::NotInQuote
        );
        assert_eq!(
            receipt(&quoted("0.3", quote), &doc, &[]),
            Receipt::NotInQuote
        );
    }

    /// Rows pair by label, not by value: the same dose with other words, never another dose or
    /// another outcome when the right one is there.
    #[test]
    fn rows_pair_by_their_labels() {
        let with = |treatment: &str, outcome: &str| Row {
            treatment: treatment.into(),
            outcome: outcome.into(),
            ..row()
        };
        let first = [
            with("Kelpak 2 L/ha", "grain yield"),
            with("Kelpak 4 L/ha", "grain yield"),
            with("Kelpak 2 L/ha", "straw yield"),
        ];
        let second = [
            with("Kelpak SL 4 L/ha", "Grain yield, t/ha"),
            with("Kelpak SL 2 L/ha", "Grain yield, t/ha"),
            with("Terra Sorb 1 L/ha", "Grain yield, t/ha"),
        ];
        assert_eq!(pair_rows(&first, &second), [Some(1), Some(0), None]);
        assert_eq!(pair_rows(&first, &[]), [None, None, None]);
    }

    /// Two readings of the same arms at two time points pair by their time points, and two
    /// readings of one comparison that name another time point or measure are flagged, even
    /// when their numbers agree: the numbers may come from the wrong place in both.
    #[test]
    fn readings_that_differ_on_where_the_numbers_come_from_are_flagged() {
        let at = |time: &str, measure: Measure| Row {
            time_point: Some(time.into()),
            measure: Some(measure),
            ..row()
        };
        let first = [at("week 0", Measure::Mean), at("week 12", Measure::Mean)];
        let second = [at("week 12", Measure::Mean), at("week 0", Measure::Mean)];
        assert_eq!(pair_rows(&first, &second), [Some(1), Some(0)]);
        assert!(readings_differ(&first[1], &second[0]).is_empty());
        assert_eq!(
            readings_differ(&first[1], &at("at week 12", Measure::Change)),
            [Problem::ReadingsDiffer {
                field: "measure",
                other: "\"change\"".into()
            }]
        );
        assert_eq!(
            readings_differ(&first[1], &at("harvest", Measure::Mean)),
            [Problem::ReadingsDiffer {
                field: "time_point",
                other: "\"harvest\"".into()
            }]
        );
        // A row from before the keys were asked for reads as each arm's mean at no named time.
        assert!(readings_differ(&row(), &at("harvest", Measure::Mean)).is_empty());
    }

    /// A page that names only a confidence interval names its spreads, so a spread called SE or
    /// SD there is flagged (PR 118 review, finding 8); a page that names an SD too, or a "CI" with
    /// no level, names none by its interval.
    #[test]
    fn a_page_of_intervals_names_its_spreads() {
        assert_eq!(
            page_names("Values are means \u{b1} 95% CI."),
            Some(SpreadType::Ci)
        );
        assert_eq!(
            page_names("with 90 % confidence limits"),
            Some(SpreadType::Ci)
        );
        assert_eq!(
            page_names("Means \u{b1} SD; 95% CI of the difference"),
            Some(SpreadType::Sd)
        );
        assert_eq!(page_names("chlorophyll index (CI) at flowering"), None);
        let text =
            "Table 2. Grain yield. Values are means \u{b1} 95% CI.\nKelpak 5.42 \u{b1} 0.31\n";
        let d = Doc {
            index: 0,
            name: "trial.pdf".into(),
            sha256: String::new(),
            rep: Rep::Pdf,
            pages: vec![Page {
                start: 0,
                end: text.len(),
                label: None,
            }],
            text: text.into(),
        };
        let r = Row {
            treatment_spread: c("0.31", 1, "Kelpak 5.42 \u{b1} 0.31"),
            control_spread: None,
            ..row()
        };
        assert!(check_row(&r, &d, &[]).contains(&Problem::SpreadNamed {
            said: SpreadType::Se,
            page_says: SpreadType::Ci,
            page: 1,
        }));
    }

    /// Code checks a value's sign, and which arm its quote names (PR 118 review, finding 9):
    /// "0.38" passed on "–0.38", "-5" passed on the range "3–5", and the treatment's mean quoted
    /// as "Control 4.87 ± 0.28" passed with no flag.
    #[test]
    fn a_lost_sign_and_a_swapped_arm_are_flagged() {
        let text = "Subsidence (mm) was \u{2013}0.38 (0.37) at week 12; range 3\u{2013}5 mm.\n";
        let d = Doc {
            index: 0,
            name: "hip.pdf".into(),
            sha256: String::new(),
            rep: Rep::Pdf,
            pages: vec![Page {
                start: 0,
                end: text.len(),
                label: None,
            }],
            text: text.into(),
        };
        let r = |v: &str, q: &str| receipt(&c(v, 1, q).unwrap(), &d, &[]);
        assert_eq!(r("-0.38", "was \u{2013}0.38 (0.37)"), Receipt::Holds);
        assert_eq!(r("\u{2212}0.38", "was \u{2013}0.38 (0.37)"), Receipt::Holds);
        assert_eq!(r("0.38", "was \u{2013}0.38 (0.37)"), Receipt::OtherSign);
        assert!(!Receipt::OtherSign.passes());
        assert_eq!(r("5", "range 3\u{2013}5 mm"), Receipt::Holds);
        assert_eq!(r("-5", "range 3\u{2013}5 mm"), Receipt::OtherSign);
        assert_eq!(r("0.37", "was \u{2013}0.38 (0.37)"), Receipt::Holds);
        // The treatment's values quoted from the control's line: soft, for a person to check.
        let swapped = Row {
            treatment_mean: c("4.87", 2, "Control 4.87 \u{b1} 0.28 b"),
            treatment_spread: c("0.28", 2, "Control 4.87 \u{b1} 0.28 b"),
            control_mean: c("5.42", 2, "Kelpak 5.42 \u{b1} 0.31 a"),
            control_spread: c("0.31", 2, "Kelpak 5.42 \u{b1} 0.31 a"),
            ..row()
        };
        let other: Vec<Problem> = (check_row(&swapped, &doc(), &[]).into_iter())
            .filter(|p| matches!(p, Problem::OtherArm { .. }))
            .collect();
        let field = |f| Problem::OtherArm { field: f };
        assert_eq!(
            other,
            [
                field("treatment_mean"),
                field("treatment_spread"),
                field("control_mean"),
                field("control_spread")
            ]
        );
        assert!(other.iter().all(|p| !p.sure()));
        assert!(flag(&other[0]).contains("swapped"), "{}", flag(&other[0]));
        let right = check_row(&row(), &doc(), &[]);
        assert!(!right.iter().any(|p| matches!(p, Problem::OtherArm { .. })));
        // A quote with both arms' words, or with neither, names no other arm.
        assert!(!names_other_arm(
            "Kelpak 5.42 vs control 4.87",
            "Kelpak",
            "Control"
        ));
        assert!(!names_other_arm("5.42 \u{b1} 0.31 a", "Kelpak", "Control"));
        assert!(names_other_arm(
            "untreated 4.87",
            "Kelpak 2 L/ha",
            "untreated control"
        ));
    }

    /// Two readings of one comparison that name another dose, week or unit are flagged, even
    /// when their numbers agree (PR 118 review, finding 10): "200 mg, week 12, t/ha" and "400 mg,
    /// week 24, kg/plot" gave no flag. One unit written two ways, or one week, gives none.
    #[test]
    fn readings_that_name_another_dose_week_or_unit_are_flagged() {
        let with = |dose: &str, week: &str, unit: &str| Row {
            treatment: format!("Kelpak {dose}"),
            time_point: Some(week.into()),
            unit: Some(unit.into()),
            ..row()
        };
        let fields = |a: &Row, b: &Row| -> Vec<&'static str> {
            (readings_differ(a, b).iter())
                .map(|p| match p {
                    Problem::ReadingsDiffer { field, .. } => *field,
                    _ => "",
                })
                .collect()
        };
        let a = with("200 mg", "week 12", "t/ha");
        assert!(fields(&a, &with("200 mg", "at week 12", "t ha-1")).is_empty());
        assert!(fields(&a, &with("200 mg", "week 12", "Mg ha\u{207b}\u{b9}")).is_empty());
        let g = with("", "", "g plant-1");
        assert!(fields(&g, &with("", "", "g / plant")).is_empty());
        assert_eq!(fields(&g, &with("", "", "g pot-1")), ["unit"]);
        assert_eq!(
            fields(&a, &with("400 mg", "week 24", "kg/plot")),
            ["time_point", "unit", "treatment"]
        );
        let on = |control: &str| Row {
            control: control.into(),
            ..a.clone()
        };
        assert_eq!(fields(&on("Control 0 N"), &on("Control 60 N")), ["control"]);
        assert!(fields(&on("Control"), &on("Control 60 N")).is_empty());
    }

    /// Rows saved before the row named its time point and measure still read.
    #[test]
    fn a_row_without_a_time_point_or_measure_still_reads() {
        let mut old = serde_json::to_value(row()).unwrap();
        let map = old.as_object_mut().unwrap();
        map.remove("time_point");
        map.remove("measure");
        let back: Row = serde_json::from_value(old).unwrap();
        assert_eq!(back, row());
    }

    /// A retried row takes the first's place only when it fails fewer sure checks and none new.
    #[test]
    fn a_retried_row_must_pass_more_checks() {
        let receipt = |field| Problem::Receipt {
            field,
            value: "1".into(),
            page: 1,
            receipt: Receipt::NotOnPage,
        };
        let old = [receipt("treatment_mean"), Problem::SdRatio];
        assert!(better(&old, &[]));
        assert!(better(&old, &[Problem::SdRatio]));
        assert!(!better(&old, &[receipt("treatment_mean")]));
        assert!(!better(&old, &[receipt("control_mean")]));
        assert!(!better(&[], &[]));
        let two = [receipt("treatment_mean"), receipt("control_mean")];
        assert!(better(&two, &[receipt("control_mean")]));
        assert!(!better(
            &two,
            &[receipt("control_mean"), receipt("treatment_n")]
        ));
    }

    #[test]
    fn a_count_that_is_not_one() {
        let bad = Row {
            treatment_n: c("4.5", 2, "x"),
            ..row()
        };
        assert!(check_row(&bad, &doc(), &[]).contains(&Problem::NotACount {
            field: "treatment_n",
            value: "4.5".into()
        }));
    }

    /// Two readings that write one p value two ways ("<0.05" and "P < 0.05", "ns" and "NS") agree;
    /// another sign or number still differs.
    #[test]
    fn a_p_value_written_two_ways_is_one_reading() {
        let with_p = |p: &str| Row {
            p_value: c(p, 2, "p = 0.23"),
            ..row()
        };
        for (a, b) in [
            ("<0.05", "< 0.05"),
            ("<0.05", "P < 0.05"),
            ("p<0.001", "<0.001"),
            ("ns", "NS"),
            ("0.23", "p = 0.23"),
            ("\u{2264}0.05", "≤ 0.05"),
            ("**", "**"),
        ] {
            assert!(
                readings_differ(&with_p(a), &with_p(b)).is_empty(),
                "{a} {b}"
            );
        }
        for (a, b) in [
            ("<0.05", ">0.05"),
            ("<0.05", "<0.01"),
            ("0.23", "0.32"),
            ("*", "**"),
        ] {
            assert_eq!(
                readings_differ(&with_p(a), &with_p(b)),
                [Problem::ReadingsDiffer {
                    field: "p_value",
                    other: format!("\"{b}\"")
                }],
                "{a} {b}"
            );
        }
    }

    /// A count copied as the methods spell it ("four replicate plots"), as the prompt asks for
    /// each value exactly as printed, is the count 4: its receipt holds, the row has its arms, and
    /// a second reading that gave "4" agrees.
    #[test]
    fn a_count_spelled_out_is_a_count() {
        let spelled = Row {
            treatment_n: c("four", 1, "four replicate plots"),
            control_n: c("Four", 1, "four replicate plots"),
            ..row()
        };
        assert_eq!(
            check_row(&spelled, &doc(), &[]),
            check_row(&row(), &doc(), &[])
        );
        assert_eq!(arms(&spelled).map(|(t, _)| t.n), Some(4.0));
        assert!(readings_differ(&spelled, &row()).is_empty());
        // A word that is no count stays no number.
        let bad = Row {
            treatment_n: c("several", 1, "four replicate plots"),
            ..row()
        };
        assert!(check_row(&bad, &doc(), &[]).contains(&Problem::NotACount {
            field: "treatment_n",
            value: "several".into()
        }));
    }

    /// A one-page document of `text`.
    fn page(text: &str) -> Doc {
        crate::folio::source::doc(0, "t.pdf", "", Rep::Pdf, text.into())
    }

    /// A loose quote that joins a row's label to a later cell of its line says to check the
    /// column; another loose quote keeps the plain note.
    #[test]
    fn a_label_joined_to_a_later_cell_asks_for_the_column() {
        let mean = |quote: &str, text: &str| {
            let r = Row {
                treatment_mean: c("6.3", 1, quote),
                treatment_spread: None,
                treatment_n: None,
                control_mean: None,
                control_spread: None,
                control_n: None,
                p_value: None,
                ..row()
            };
            check_row(&r, &page(text), &[])
        };
        let loose = |along: bool| {
            vec![Problem::QuoteLoose {
                field: "treatment_mean",
                along,
            }]
        };
        let table =
            "Site Treatment 2012 2013\nShandaweel LREX 5.1 \u{b1} 0.2 a 6.3 \u{b1} 0.4 ab\n";
        assert_eq!(mean("LREX 6.3 \u{b1} 0.4 ab", table), loose(true));
        assert_eq!(mean("LREX \u{2026} 6.3 \u{b1} 0.4 ab", table), loose(true));
        assert_eq!(mean("Shandaweel ... 6.3", table), loose(true));
        // Word for word: no flag.
        assert_eq!(mean("5.1 \u{b1} 0.2 a 6.3 \u{b1} 0.4 ab", table), vec![]);
        // Words from two lines, or written otherwise, are not one line's cells.
        assert_eq!(mean("2013 6.3", table), loose(false));
        assert_eq!(mean("LREX: 6.3 (0.4)", table), loose(false));
        let note = soft_note(&loose(true)[0]).unwrap();
        assert!(note.contains("right column"), "{note}");
    }

    #[test]
    fn a_p_value_printed_as_a_mark_is_checked_as_text() {
        let p = |value: &str, quote: &str, text: &str| {
            let at = |c: Option<Cited>| c.map(|c| Cited { page: 1, ..c });
            let r = Row {
                treatment_mean: None,
                treatment_spread: None,
                treatment_n: None,
                control_mean: None,
                control_spread: None,
                control_n: None,
                p_value: at(c(value, 1, quote)),
                ..row()
            };
            check_row(&r, &page(text), &[])
        };
        let table = "Yield 5.42 4.87 **\nHeight 101 99 ns\n";
        assert_eq!(p("**", "Yield 5.42 4.87 **", table), vec![]);
        assert_eq!(p("ns", "Height 101 99 ns", table), vec![]);
        let failed = |r: Vec<Problem>| {
            r.iter().any(|x| {
                matches!(
                    x,
                    Problem::Receipt {
                        field: "p_value",
                        ..
                    }
                ) && x.sure()
            })
        };
        // Quoted from another row of the table: the quote is on the page, the mark is not in it.
        assert!(failed(p("ns", "Yield 5.42", table)));
        // A quote not word for word, on a page that prints the mark, passes loosely.
        assert_eq!(
            p("ns", "Height: 101, 99 (ns)", table),
            vec![Problem::QuoteLoose {
                field: "p_value",
                along: false
            }]
        );
        // "means" holds no "ns", and the page prints no stars.
        let plain = "Values are means of four replicates.\n";
        assert!(failed(p("ns", "means of four", plain)));
        assert!(failed(p("*", "Values are means", plain)));
        // The PDF's text lost its stars to U+FFFD: a mark not found there cannot be checked, and
        // is flagged soft for a person to check; it passed with no flag (PR 118 review, finding 7).
        let lost = "Yield -.893\u{fffd}\u{fffd}\n";
        let unchecked = vec![Problem::Receipt {
            field: "p_value",
            value: "**".into(),
            page: 1,
            receipt: Receipt::CannotCheck,
        }];
        assert!(!unchecked[0].sure());
        assert!(flag(&unchecked[0]).contains("could not be checked"));
        assert_eq!(p("**", "Yield -.893", lost), unchecked);
        assert_eq!(p("**", "something else", lost), unchecked);
    }

    #[test]
    fn the_schema_makes_a_grammar_and_parses_back() {
        let item = row_schema_for(false);
        crate::skills::ask_docs::list_grammar(&item).expect("the row schema has a regex");
        let pick = row_schema_for(true);
        crate::skills::ask_docs::list_grammar(&pick).expect("the picking schema has a regex");
        assert_eq!(pick["required"].as_array().unwrap().len(), 17);
        assert_eq!(item["required"].as_array().unwrap().len(), 15);
        let text = serde_json::to_string(&vec![row()]).unwrap();
        let back: Vec<Row> = crate::skills::ask_docs::parse_list(&text, false).unwrap();
        assert_eq!(back, vec![row()]);
    }

    #[test]
    fn a_value_from_a_cell_two_readers_read_differently_is_flagged_for_the_person() {
        use crate::folio::cells::CellId;
        let cell = |row: usize, text: &str, second: Second| PdfCell {
            id: CellId {
                page: 2,
                table: 0,
                row,
                col: 1,
            },
            row_label: ["Control", "Kelpak"][row].into(),
            header: vec!["Grain yield".into()],
            text: text.into(),
            second,
        };
        let cells = [
            cell(0, "4.87 \u{b1} 0.28 b", Second::Same),
            cell(
                1,
                "5.42 \u{b1} 0.31 a",
                Second::Differs("5.47 \u{b1} 0.31 a".into()),
            ),
        ];
        let line = "[p2.t0.r1] Kelpak | 5.42 \u{b1} 0.31 a";
        let mut r = row();
        r.treatment_mean = c("5.42", 2, line);
        r.control_mean = c("4.87", 2, "[p2.t0.r0] Control | 4.87 \u{b1} 0.28 b");
        let flagged = two_readers(&r, &cells);
        assert_eq!(
            flagged,
            vec![Problem::ReadersDiffer {
                field: "treatment_mean",
                cell: "p2.t0.r1.c1".into(),
                text: "5.42 \u{b1} 0.31 a".into(),
                other: "5.47 \u{b1} 0.31 a".into(),
            }]
        );
        assert!(!flagged[0].sure());
        assert!(flag(&flagged[0]).contains("two PDF readers"));
        // A cell's own id names it too.
        r.treatment_mean = c("5.42", 2, "[p2.t0.r1.c1] 5.42 \u{b1} 0.31 a");
        assert_eq!(two_readers(&r, &cells), flagged);
        // The same cell, but the value is not in it: the receipt says so, not this check.
        r.treatment_mean = c("6.10", 2, line);
        assert!(two_readers(&r, &cells).is_empty());
        // No cell id in the quote, or no such cell: nothing.
        r.treatment_mean = c("5.42", 2, "Kelpak 5.42 \u{b1} 0.31 a");
        assert!(two_readers(&r, &cells).is_empty());
        r.treatment_mean = c("5.42", 2, "[p9.t0.r1] Kelpak | 5.42");
        assert!(two_readers(&r, &cells).is_empty());
    }
}
