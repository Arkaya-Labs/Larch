//! One extraction run over a set of papers (`extract`). Each paper's pages go to one worker turn
//! that fills the form (`extract::Row`, held to its schema by a grammar, thinking off). Code
//! checks every row against the paper (`extract::check_row`), and the sure failures go back once,
//! in the same session, as feedback (`extract::feedback`). The model fixes a value or keeps it
//! with a reason; code checks the second answer again, and what still fails stays on the row as
//! a flag for the person. Nothing here changes a value the model copied: the SDs and effects
//! after (`converted`) are code's, and say how they were made.

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        LazyLock, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use larch::{EngineError, Finish, GenParams, Larch};
use regex::Regex;
use serde::Serialize;

use super::{
    Printed, chart_labels, charts,
    convert::{sd_from_ci, sd_from_cv},
    effect::{Arms, log_response_ratio},
    extract::{
        Cited, Measure, Problem, Row, SpreadType, arms, better, check_row, ci_level, cited,
        feedback, flag, interval, label, named, note_after, pair_rows, readings_differ, row_schema,
        same_values, sd_of, two_readers,
    },
    gaps::{self, PageTable},
    measures, protocol,
};
use crate::{
    config::Thinking,
    folio::{
        Doc, Rep, bitmaps,
        cells::{self, PdfCell, PdfTable, PdfTables},
        cite::compared,
        docling, fixed, ocr, paddle, source,
        table::{self, Table},
    },
    parse::Family,
    skills::{
        ask_docs::{self, FactsError},
        read_papers,
    },
    workers::{Answer, Workers},
};

/// What every paper's worker is told, so the workers of a run share its KV.
pub const SYSTEM: &str = "You extract data for a meta-analysis from one paper. The user gives the \
review's question and the paper's pages, each after a [Page N] line.

Answer with a JSON list of rows, one row for each comparison of a treatment with its control that \
the question asks for. Give a separate row for each outcome, site, year, dose and time point that \
the paper reports separately. Answer [] when the paper reports none.

Each row is a JSON object with all of these keys, in this order: treatment, control, outcome, site, \
year, unit, spread_type, treatment_mean, treatment_spread, treatment_n, control_mean, \
control_spread, control_n, p_value, note. treatment is the product with its dose and method, \
control what it is compared with and outcome what was measured, as the paper names them; site, \
year, unit and note are text or null. Each of the seven keys from treatment_mean to p_value is \
null or an object {\"value\": \"5.40\", \"page\": 7, \"quote\": \"...\"}.

For each number, give three things: value, the number exactly as the paper prints it, with all \
its decimals (\"5.40\", not \"5.4\"); page, the N of the [Page N] line before it; and quote, a few \
words copied exactly from that page around the number, such as its table row or its sentence.

Use null for anything the paper does not print. Never compute, round or guess a value. \
spread_type is what the paper calls both arms' spread values: \"SD\", \"SE\", \"LSD\", \"CV\" (in \
percent) or \"none\", in double quotes. \
treatment_n and control_n are the replicates, plots or participants behind each mean. p_value is \
the p value the paper prints for this comparison (such as \"0.03\" or \"<0.05\"), or its stars or \
\"ns\". Letters after means (a, b, ab) mark each arm, not a p value: keep them in the means' \
quotes, and give null for p_value when the paper prints no p, stars or ns for the comparison.";

/// `SYSTEM` with rules for picking each number (`pick_values`). Most wrong values in
/// the runs so far were real numbers from the wrong place: another time point, measure, arm or
/// spread (Mac, pair scores, 29 Dec), as in published LLM extractions of trials (baseline for
/// endpoint, change for final value, arms pooled, completers for randomised; arXiv 2405.01686,
/// ASPIRE in Res Synth Methods 2026). So the prompt says how to pick each number, has the row name
/// its time point and measure before its numbers, and asks a model that thinks to map the paper
/// first. The review's own question overrides these defaults. On unless `LARCH_META_PICK=0`.
pub const SYSTEM_PICK: &str = "You extract data for a meta-analysis from one paper. The user gives the \
review's question and the paper's pages, each after a [Page N] line.

Answer with a JSON list of rows, one row for each comparison of a treatment with its control that \
the question asks for. Give a separate row for each outcome, site, year, dose and time point that \
the paper reports separately. Answer [] when the paper reports none.

If you think before answering, first find in the paper: each outcome it measured, each arm (every \
treatment level and the control), each site, year and time point, the tables and figures that \
hold their results, and what the paper says its spread values are. Then choose the rows.

Each row is a JSON object with all of these keys, in this order: treatment, control, outcome, site, \
year, unit, time_point, measure, spread_type, treatment_mean, treatment_spread, treatment_n, \
control_mean, control_spread, control_n, p_value, note. treatment is the product with its dose and \
method, control what it is compared with and outcome what was measured, as the paper names them; \
site, year, unit, time_point and note are text or null. Each of the seven keys from treatment_mean \
to p_value is null or an object {\"value\": \"5.40\", \"page\": 7, \"quote\": \"...\"}.

For each number, give three things: value, the number exactly as the paper prints it, with all \
its decimals (\"5.40\", not \"5.4\"); page, the N of the [Page N] line before it; and quote, a few \
words copied exactly from that page around the number, such as its table row or its sentence.

Use null for anything the paper does not print. Never compute, round or guess a value.

How to pick each number, unless the question says otherwise:
- The arms: treatment_mean is the arm the row's treatment names, and control_mean the arm \
without it (untreated, water only, or the base rate every arm got), from the same site, year and \
time point. Never average or pool arms, doses or sites.
- time_point is when the values were measured, as the paper names it (\"at harvest\", \"60 days \
after sowing\", \"week 12\"). Take the outcome where the paper reports it for the end of the trial \
(at harvest for a yield), and give another row for each other time the paper reports it, never \
a value from before the treatment began.
- measure is what the two means are: \"mean\", each arm's value as measured; \"adjusted mean\"; \
\"change\", each arm's change from baseline; \"percent\", a percent of or over the control or the \
baseline; \"median\"; or \"other\". Copy each arm's measured mean when the paper prints it, \
and another measure only when it does not. A rate or share that each arm has on its own, printed \
in percent (germination, disease incidence, a share of participants), is that arm's \"mean\" with \
unit \"%\"; \"percent\" is only a value stated relative to the control or the baseline.
- spread_type is what the paper calls both arms' spread values, as said in the table's note or \
headers, the figure's legend or the statistics section: \"SD\", \"SE\" (also SEM or standard error), \
\"LSD\", \"CV\" (in percent) or \"none\", in double quotes. A ± alone does not say which.
- treatment_n and control_n are the replicates, plots or participants behind each arm's mean, as \
the paper's statistics used them (blocks or replicates of a field trial; participants analysed \
in each arm). A replicate count the methods give once for every treatment (\"four replicates\", \
\"three blocks\", \"each plot was replicated 4 times\") is each arm's n: quote that sentence. null \
only when the paper gives one total that several arms share (\"120 plots in all\") and no count per \
arm.
- p_value is the p value the paper prints for this comparison (such as \"0.03\" or \"<0.05\"), or \
its stars or \"ns\". Letters after means (a, b, ab) mark each arm, not a p value: keep them in the \
means' quotes, and give null for p_value when the paper prints no p, stars or ns for the \
comparison.
- In note, say which choice you made when the paper offered more than one (two tables, two \
time points, two kinds of spread).";

/// Whether a run asks for each row's time point and measure and gives the rules for picking
/// each number (`SYSTEM_PICK`, `extract::row_schema`): on unless `LARCH_META_PICK=0`. Every Mac
/// baseline and arm since 30 Dec ran with it, and the app, opened from Finder, gets no
/// environment, so it is on by default to read as those runs did. Revisit (make it the only
/// prompt) once no run needs the old one.
pub fn pick_values() -> bool {
    std::env::var_os("LARCH_META_PICK").is_none_or(|v| v != "0")
}

/// Whether a paper's thin pages get the text OCR reads from their pictures (`ocr::needs_ocr`), as
/// folio reads a document for ask_docs: on unless `LARCH_META_OCR=0`, where this machine has an OCR
/// engine (`ocr::available`: Vision on a Mac, with nothing to install). In the fresh-paper check
/// (Mac, 31 Dec) 36 of 74 crop values left to fill in were in one 1985 paper whose text layer
/// holds its tables' titles but not their numbers, and a scanned paper was not read at all.
/// The app, opened from Finder, gets no environment, so it is on by default.
pub fn ocr() -> bool {
    std::env::var_os("LARCH_META_OCR").is_none_or(|v| v != "0") && ocr::available()
}

/// Whether rows may give each arm's 95% confidence interval as its spread (`SpreadType::Ci`), for
/// code to make the SD from: `LARCH_META_CI=1`. People computed SDs from intervals that the 35B
/// left empty (PMC1574360 "0.77 (0.60–0.94)", SD 1.37; Mac, 30 Dec). Off by default until a 35B
/// run on the development papers shows it recovers such SDs without wrong ones unflagged.
pub fn ci_spreads() -> bool {
    std::env::var("LARCH_META_CI").is_ok_and(|v| v == "1")
}

/// What `SYSTEM` says of intervals with `ci_spreads`.
const CI_RULE: &str = " \"CI\" when each arm's value is printed with its own confidence interval, \
such as \"0.77 (0.60–0.94)\": give the interval exactly as printed as that arm's spread, and say \
its level in note if it is not 95%. A confidence interval of the difference between the arms is \
not an arm's spread: give \"none\" for that.";

/// `SYSTEM` and `SYSTEM_PICK` with the interval rule (`CI_RULE`) after their spread kinds.
static WITH_CI: LazyLock<[String; 2]> = LazyLock::new(|| {
    let plain = SYSTEM.replacen(
        "\"CV\" (in percent) or \"none\", in double quotes.",
        &format!("\"CV\" (in percent), \"CI\" or \"none\", in double quotes.{CI_RULE}"),
        1,
    );
    let pick = SYSTEM_PICK.replacen(
        "A ± alone does not say which.",
        &format!("A ± alone does not say which. Also{CI_RULE}"),
        1,
    );
    [plain, pick]
});

/// What both prompts say of a value the model is not sure of (`Nulls`).
const NULL_RULE: &str =
    "Use null for anything the paper does not print. Never compute, round or guess a value.";

/// What a row's note starts with when the reading was not sure of a value it gave
/// (`Nulls::Soft`).
pub const UNSURE: &str = "unsure:";

/// `NULL_RULE` with `Nulls::Soft`: give the value with a mark instead of leaving it empty.
const SOFT_NULL_RULE: &str = "Use null only when the paper prints no value for a key. When it \
prints one you are not sure is the right one (such as a count it gives once for the whole trial, or \
a spread it does not name), give it with its quote, and start the row's note with \"unsure:\", \
the key and why. Never compute or round a value.";

/// How the prompt says to treat a value the model is not sure of: `LARCH_META_NULLS`. The models
/// left values empty that the paper prints, under "never guess": the 35B and the gap reading saw a
/// trial's group sizes printed once and gave null (dev, 30 Dec), and a reading gave the treatment's
/// replicate count but not the control's from the same sentence (lx042, Mac, 31 Dec). Open models
/// swing between answering almost nothing and almost everything on such a line, rather than
/// following a stated threshold (arXiv 2611.14661), so the soft form asks for the value and a mark,
/// and code's checks and the person decide. Strict until a run on the development papers shows
/// that a form fills more values right without more wrong ones unflagged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nulls {
    /// `NULL_RULE`, as measured: null for anything not printed, never a guess.
    Strict,
    /// `plain`: the rule left out; the schema still allows null.
    Plain,
    /// `soft`: `SOFT_NULL_RULE`, with the note's mark flagged (`Problem::Unsure`).
    Soft,
}

/// This run's `Nulls`; any value but `plain` or `soft` is `Strict`.
pub fn nulls() -> Nulls {
    match std::env::var("LARCH_META_NULLS").as_deref() {
        Ok("plain") => Nulls::Plain,
        Ok("soft") => Nulls::Soft,
        _ => Nulls::Strict,
    }
}

/// The system prompt for these switches: `SYSTEM_PICK` when `pick`, else `SYSTEM`, with the
/// interval rule when `ci`, and the null rule as `nulls` says.
fn system_with(pick: bool, ci: bool, nulls: Nulls) -> String {
    let base = match (pick, ci) {
        (true, false) => SYSTEM_PICK,
        (false, false) => SYSTEM,
        (pick, true) => WITH_CI[usize::from(pick)].as_str(),
    };
    let at = base
        .find(NULL_RULE)
        .expect("both prompts state the null rule");
    let (head, rest) = (&base[..at], &base[at + NULL_RULE.len()..]);
    match nulls {
        Nulls::Strict => base.to_owned(),
        Nulls::Plain => format!("{head}{}", rest.trim_start()),
        Nulls::Soft => format!("{head}{SOFT_NULL_RULE}{rest}"),
    }
}

/// The system prompt of this run's workers (`system_with`), for `pick_values`, `ci_spreads` and
/// `nulls`.
pub fn system() -> &'static str {
    static PROMPTS: [OnceLock<String>; 12] = [const { OnceLock::new() }; 12];
    let (pick, ci, nulls) = (pick_values(), ci_spreads(), nulls());
    let i = usize::from(pick) * 6 + usize::from(ci) * 3 + nulls as usize;
    PROMPTS[i].get_or_init(|| system_with(pick, ci, nulls))
}

/// The soft flag of a row whose note says the reading was not sure of a value (`UNSURE`), with
/// `Nulls::Soft` only, so the measured runs flag nothing new.
fn unsure(row: &Row) -> Option<Problem> {
    (nulls() == Nulls::Soft)
        .then(|| note_after(row, UNSURE))
        .flatten()
        .map(|why| Problem::Unsure {
            why: why.to_owned(),
        })
}

/// The most tokens one answer takes: a row with its quotes is about 300 to 400, and a field
/// trial can have two dozen. A smaller context gives a fifth of itself (`answer_tokens`).
pub const ANSWER_TOKENS: u32 = 12_000;

/// Tokens kept for the feedback message and the chat template's turns around the prompts.
pub const FEEDBACK_TOKENS: u32 = 2_048;

/// The smallest context a meta-analysis reads its papers in. Every measured run had 32,768 (Mac,
/// 28 to 30 Dec); at 12,288 a paper's pages got about 3,760 tokens and a wheat trial gave no rows
/// (Mac, 16 GB setup in process, 30 Dec). Lower it only after a run at a smaller context scores as
/// well on the development papers.
pub const MIN_CONTEXT: u32 = 32_768;

/// The most tokens one answer of a run takes, after its thinking, in a context of `ctx` tokens.
pub fn answer_tokens(ctx: u32) -> u32 {
    ANSWER_TOKENS.min(ctx / 5)
}

/// The tokens a paper's pages may take in a context of `ctx`: the session holds the system
/// prompt (`system` tokens), the pages, the first answer with its `thinking`, the feedback and a
/// second answer with its thinking, and a worker's session fails rather than drop any of them.
pub fn page_tokens(ctx: u32, system: u32, thinking: u32) -> u32 {
    ctx.saturating_sub(
        system + 2 * (answer_tokens(ctx) + thinking) + FEEDBACK_TOKENS + outline_room(),
    )
}

/// Whether a reading first gets a study skeleton from a call of its own, LUMEN's round 1
/// (`SKELETON_SYSTEM`), and reads the rows with it before the pages, as LUMEN's round 2 does:
/// `LARCH_META_OUTLINE=1`, over a server only (`serve::extract`). Blank counts and wrong arms were
/// most of the 35B's misses (dev, 30 Dec), and LUMEN (arXiv 2606.28362) outlines arms, counts and
/// tables before any number. Only LUMEN's whole four rounds were measured, so this is the first
/// test of round 1 alone. Off until a run on the development papers shows a gain; port it to the
/// in-process reading then.
pub fn outline() -> bool {
    std::env::var("LARCH_META_OUTLINE").is_ok_and(|v| v == "1")
}

/// The most tokens the skeleton call may answer with.
pub const OUTLINE_TOKENS: u32 = 1_500;

/// The room the skeleton takes from the pages of the rows' reading: the skeleton and its head.
fn outline_room() -> u32 {
    match outline() {
        true => OUTLINE_TOKENS + 64,
        false => 0,
    }
}

/// The skeleton call's system prompt: LUMEN's `prompts/extractor_round1.yaml` word for word
/// (github.com/YHHuan/LUMEN, MIT; see THIRD_PARTY_NOTICES), and, for field trials, two rules from
/// Halpern's extraction skill, rules 2 and 5 (github.com/halpernmoshe/Meta-analysis-extractor-
/// agriculture, MIT, Copyright (c) 2026 Moshe Halpern), the second word for word, the first with
/// "observation" read as "arm". The user turn is the pages alone, as LUMEN sends the PDF's text.
pub const SKELETON_SYSTEM: &str =
    "You are a data extraction agent for systematic reviews. This is \
Round 1: Study Skeleton.

Extract the high-level structure of this study from the PDF content.

Respond with valid JSON:
{
  \"design\": \"<RCT|quasi-experimental|cohort|cross-sectional|other>\",
  \"arms\": [{\"name\": \"<arm name>\", \"description\": \"<brief>\"}],
  \"n_per_arm\": {\"<arm_name>\": <int>},
  \"primary_outcomes\": [\"<outcome1>\", \"<outcome2>\"],
  \"secondary_outcomes\": [\"<outcome1>\"],
  \"key_tables_location\": [\"Table 1: baseline\", \"Table 2: outcomes\"],
  \"follow_up_duration\": \"<e.g., 12 weeks>\",
  \"setting\": \"<e.g., hospital, community>\",
  \"country\": \"<country>\"
}

Rules:
- Be precise with numbers — extract exactly what the paper reports.
- If information is not found, use null (not a guess).
- List ALL reported outcomes, not just those matching PICO.
- Many papers use factorial designs (e.g., CO2 level x nitrogen level x cultivar). Extract ALL \
relevant combinations: each unique combination of treatment x cultivar x tissue x time point is a \
separate arm.
- Sample size is critical for meta-analysis weighting. Look in: the Methods section (\"n = X per \
treatment\" or \"X replicates\"); table footnotes (\"Each value is the mean of n \
determinations\"); the experimental design section (\"randomized block with X replications\"); \
figure legends (\"n = X\").";

/// What heads the skeleton in the rows' reading, between the question and the pages.
pub const SKELETON_HEAD: &str = "Study skeleton, from a first reading of this paper:";

/// Whether a reading that thinks keeps its thinking budget in a context bigger than
/// `MIN_CONTEXT`, its pages taking only what that budget leaves (`reading_pages`):
/// `LARCH_META_THINK_ROOM=1`. Without it a paper's pages fill any context, so a long paper is read
/// with thinking off at 64K as at 32K (Mac, 30 Dec: the crop papers' prompts took 32K to 39K
/// tokens at 64K). Off by default until the app's thinking reading at 32K and 64K is measured on
/// the development papers.
pub fn think_room() -> bool {
    std::env::var("LARCH_META_THINK_ROOM").is_ok_and(|v| v == "1")
}

/// The tokens a paper's pages may take in a reading that thinks up to `thinking` tokens in a
/// context of `ctx`: `page_tokens(ctx, system, 0)`, as in the measured runs; with `think_room`,
/// what is left after that budget, but never fewer than a `MIN_CONTEXT` reading's pages. So at
/// 32K nothing changes, and at 64K a long paper gets about 22K tokens of pages (32K gives 16K)
/// and about its full thinking budget (the prompt's own words take a few hundred of it).
pub fn reading_pages(ctx: u32, system: u32, thinking: u32) -> u32 {
    reading_pages_as(ctx, system, thinking, think_room())
}

/// [`reading_pages`], with the thinking budget kept only when `room` (`think_room`).
fn reading_pages_as(ctx: u32, system: u32, thinking: u32, room: bool) -> u32 {
    let all = page_tokens(ctx, system, 0);
    match room && thinking > 0 {
        false => all,
        true => {
            let floor = page_tokens(MIN_CONTEXT, system, 0).min(all);
            all.saturating_sub(thinking + CLOSE_TOKENS).max(floor)
        }
    }
}

/// The fewest tokens worth thinking: with less room a paper is read with thinking off.
pub const MIN_THINKING: u32 = 1_024;

/// Tokens kept for the sentence and the block's end the facade feeds when a budget cuts the
/// thinking (`larch::text::THINKING_CLOSE`, about 30).
const CLOSE_TOKENS: u32 = 64;

/// Tokens each turn may think on a prompt of `prompt` tokens in a context of `ctx`, at most
/// `most`. The pages are sized as with thinking off (`page_tokens(ctx, system, 0)`), as in the
/// measured runs (Mac, 28 to 29 Dec): thinking takes the room that the paper's pages leave beside
/// two answers and the feedback, as the session keeps only an answer's text, not its thinking.
/// Below `MIN_THINKING` it is 0: a long paper in a small context is read with thinking off rather
/// than with fewer of its pages. Revisit if a run shows long papers read with thinking off too often:
/// the second turn's room could then be sized from the first answer.
pub fn thinking_tokens(ctx: u32, system: u32, prompt: u32, most: u32) -> u32 {
    let used =
        system + prompt + 2 * answer_tokens(ctx) + FEEDBACK_TOKENS + CLOSE_TOKENS + outline_room();
    match ctx.saturating_sub(used).min(most) {
        t if t < MIN_THINKING => 0,
        t => t,
    }
}

/// How a run reads its papers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// Send each paper's sure failures back once (`retry_for`). Off, a run shows the checks off.
    pub feedback: bool,
    /// The most tokens each answer may think before it fills the form, which the room the
    /// pages leave may lower (`thinking_tokens`); 0 turns thinking off. Inkling 2
    /// thinks in a message of its own, which the form's grammar cannot follow, so it never thinks
    /// here.
    pub thinking: u32,
    /// `None` decodes greedily; a seed samples as Qwen 4's card says for the mode (thinking:
    /// temperature 1.0, top_p 0.95; otherwise 0.7 and 0.8; top_k 20), so a second reading of a
    /// paper is not the first one again.
    pub seed: Option<u64>,
}

/// One paper to extract from.
#[derive(Clone, Debug)]
pub struct Paper {
    /// Its text by page.
    pub doc: Doc,
    /// For each page from the first, whether its text cannot be checked: a font with no Unicode
    /// map prints symbols as other characters ("±" as "6"), so a value could match a wrong number.
    pub cannot_check: Vec<bool>,
    /// What the review extracts from it: the question, the treatment, control and outcomes.
    pub question: String,
    /// The table cells its prompt shows before each page's text (`with_tables`), when the paper
    /// was read with its tables; else empty.
    pub cells: Vec<PdfCell>,
    /// Why its tables were read by one reader, or not at all (`cells::PdfTables::note`).
    pub tables_note: Option<String>,
    /// Why its charts were not read, when the chart reader is there and failed on it.
    pub charts_note: Option<String>,
    /// With `chart_labels::on`, what a vision model needs to name its charts' marks: its text
    /// before the chart lines, the lines and the pictures they were read from. `chart_labels::label`
    /// rebuilds `doc` from them; else None.
    pub charts: Option<chart_labels::Charts>,
    /// Its tables for the check of other measures (`measures::other_measures`), as
    /// `gaps::tables_of` reads them, when `measures::on`; else empty.
    pub tables: Vec<PageTable>,
    /// The review's rules it is read and checked by (`protocol`): those `LARCH_META_PROTOCOL`
    /// names, as `read` sets them, or a chat's, set after it; `None` reads it as before the rules.
    pub rules: Option<protocol::Rules>,
}

impl Paper {
    /// The file at `file` as paper `index`, read as folio reads a file (through its extract cache
    /// under `data_dir`, with the text OCR reads from its thin pages' pictures when `ocr`), with
    /// the question it is read for. A PDF's fonts say which pages cannot
    /// be checked; a text file's form feeds, if any, split its pages, and every page can be.
    /// With `tables`, a PDF's tables (`cells::read`: Docling's, each cell compared with Larch's
    /// own reader) go before each page's text, one line per cell (`with_tables`).
    pub fn read(
        data_dir: &Path,
        file: &Path,
        index: usize,
        question: &str,
        tables: bool,
        stop: &AtomicBool,
    ) -> Result<Paper, String> {
        // No progress line for each page OCR reads: a page takes seconds, beside minutes a reading.
        let quiet = |_: &str| {};
        let pictures: Option<&dyn Fn(&str)> = ocr().then_some(&quiet);
        let mut read = source::text(data_dir, file, stop, pictures)?;
        // A scanned PDF's pages are empty without OCR: two readings of nothing give no rows, which
        // reads as a paper with no data, so it is listed as not read, with why.
        if read.text.trim().is_empty() {
            return Err(read_papers::no_text(pictures.is_some()).into());
        }
        // With `LARCH_META_PAGES=docling`, Docling's text and tables stand in for Larch's own page
        // text (`docling_pages`); a reader that fails leaves Larch's, with why.
        let mut pages_note = None;
        if docling_pages() && read.rep == Rep::Pdf {
            match docling_text(file, &read.sha256, &read.text, data_dir, stop) {
                Ok(text) => read.text = text,
                Err(e) => {
                    pages_note = Some(format!("its pages were read by Larch's own reader: {e}"))
                }
            }
        }
        if pictures.is_some() && read.rep == Rep::Pdf {
            read.text = with_picture_parts(file, &read.sha256, &read.text, data_dir, stop);
        }
        // When PaddleOCR-VL is installed (`scans_paddle`), it reads the pages OCR read (`paddle_text`); a
        // reader that fails leaves this machine's OCR, with why.
        let mut scans_note = None;
        if scans_paddle(data_dir) && read.rep == Rep::Pdf {
            match paddle_text(file, &read.sha256, &read.text, data_dir, stop) {
                Ok(text) => read.text = text,
                Err(e) => {
                    scans_note = Some(format!(
                        "its scanned pages were read by this machine's OCR: {e}"
                    ))
                }
            }
        }
        let name = file.file_name().map_or_else(
            || file.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        let cannot_check = match read.rep {
            Rep::Pdf => read_papers::unmapped_fonts(&read_papers::bytes_of(file)?)
                .map_err(|e| format!("reading the fonts of {name}: {e}"))?
                .iter()
                .map(|f| !f.is_empty())
                .collect(),
            _ => Vec::new(),
        };
        let (mut cells, mut tables_note) = (Vec::new(), None);
        if tables && read.rep == Rep::Pdf {
            let found = cells::read(file, &read.sha256, data_dir, stop)
                .map_err(|e| format!("reading the tables of {name}: {e}"))?;
            read.text = if tables_keep_text() {
                tables_before(&read.text, &found)
            } else {
                with_tables(&read.text, &found)
            };
            cells = found.tables.into_iter().flat_map(|t| t.cells).collect();
            tables_note = found.note;
        }
        // When the chart reader is there (`charts::reader`). Charts only add lines, so a reader
        // that fails (a Python without its packages, a picture it cannot open) costs this paper
        // its chart lines, never the paper: the paper reads as with no chart reader.
        let mut charts_note = None;
        let mut for_labels = None;
        if let Some(script) = charts::reader(data_dir)
            && read.rep == Rep::Pdf
        {
            let images =
                chart_labels::on().then(|| chart_labels::images_dir(data_dir, &read.sha256));
            match charts::read(&script, file, data_dir, images.as_deref(), stop) {
                Ok((lines, pictures)) => {
                    let text = charts::with_charts(&read.text, &lines);
                    if images.is_some() && !pictures.is_empty() {
                        for_labels = Some(chart_labels::Charts {
                            text: std::mem::take(&mut read.text),
                            lines,
                            pictures,
                        });
                    }
                    read.text = text;
                }
                Err(e) => charts_note = Some(format!("its charts were not read: {e}")),
            }
        }
        let mut paper = Paper {
            doc: source::doc(index, &name, &read.sha256, read.rep, read.text),
            cannot_check,
            question: question.to_owned(),
            cells,
            tables_note: tables_note.or(pages_note).or(scans_note),
            charts_note,
            charts: for_labels,
            tables: Vec::new(),
            rules: protocol::rules().as_ref().ok().cloned().flatten(),
        };
        // Off by default: `LARCH_META_MEASURES=1` (`measures::on`).
        if measures::on() && read.rep == Rep::Pdf {
            paper.tables = gaps::tables_of(&paper, file, stop);
        }
        Ok(paper)
    }
}

/// Whether a PDF's page text is Docling's instead of Larch's own reader's (`docling_text`):
/// `LARCH_META_PAGES=docling`. Off by default. Larch's reader prints many tables one cell per
/// line, so a row's values lose their row: on the 10 born-digital crop practice papers a key
/// mean shared a table row or column with its other arm in 48 of 447 cases, and in 307 with
/// Docling (cloud, no model, 1 Jan 2027). Revisit (make it the default, or drop it) once a Mac
/// smoke test on practice papers says whether the model gets more values right from it.
pub fn docling_pages() -> bool {
    std::env::var("LARCH_META_PAGES").is_ok_and(|v| v == "docling")
}

/// `own`, a PDF's text with a form feed between pages, with each page that has text replaced by
/// Docling's reading of it (`docling::read`, text layer only): its paragraphs in reading order and
/// each table where it sits, as a Markdown table with its caption and notes (`Table::markdown`).
/// A page Docling reads as empty, or that OCR read (`ocr::mark`: a scan, a page of pictures),
/// keeps `own`, so scans keep this machine's OCR. Docling reads the copy with repaired symbol
/// fonts and turned pages when those fixes are on (`fixed::readable`), as `cells::read` does.
/// Err when Docling is not installed, fails, or gives a different number of pages, so page
/// numbers (and the quotes checked against this text) stay the PDF's.
fn docling_text(
    file: &Path,
    sha256: &str,
    own: &str,
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<String, String> {
    let program = docling::program(data_dir)
        .ok_or("Docling is not installed (scripts/install-table-readers.sh)")?;
    let bytes = read_papers::bytes_of(file)?;
    let read = fixed::readable(file, &bytes);
    let copy_sha = (read.is_copy()).then(|| larch::bench::hex(&larch::bench::sha256(&read.bytes)));
    let reading = docling::read(
        &program,
        &read.path,
        copy_sha.as_deref().unwrap_or(sha256),
        data_dir,
        stop,
    )
    .map_err(|e| format!("Docling could not read it: {e}"))?;
    let own: Vec<&str> = own.split('\u{c}').collect();
    if reading.pages.len() != own.len() {
        return Err(format!(
            "Docling read {} pages, the PDF has {}",
            reading.pages.len(),
            own.len()
        ));
    }
    let mut marks = BTreeMap::new();
    let mut on_page: BTreeMap<usize, usize> = BTreeMap::new();
    for t in &reading.tables {
        let index = on_page.entry(t.page).or_default();
        marks.insert(
            docling::mark(t.page, *index),
            Table::Rows(t.grid.clone()).markdown(),
        );
        *index += 1;
    }
    let pages: Vec<String> = (reading.pages.iter().zip(&own).enumerate())
        .map(|(i, (theirs, own))| {
            let text: String = (theirs.lines())
                .map(|line| marks.get(line).map_or(line, String::as_str))
                .collect::<Vec<_>>()
                .join("\n");
            match text.trim().is_empty() || own.contains(&ocr::mark(i)) {
                true => (*own).to_owned(),
                false => format!("{text}\n"),
            }
        })
        .collect();
    Ok(pages.join("\u{c}"))
}

/// Whether PaddleOCR-VL reads the pages OCR reads (`paddle_text`): on whenever it is installed
/// (`paddle::program`), unless `LARCH_META_SCANS=0`, because the app opened from Finder gets no
/// environment. On 4 scanned and picture-table crop practice papers the 35B got 401 of 455 key
/// values right with it against 247 with this machine's OCR, with no wrong value unflagged either
/// way (M5, 1 Jan 2027).
pub fn scans_paddle(data_dir: &Path) -> bool {
    std::env::var_os("LARCH_META_SCANS").is_none_or(|v| v != "0")
        && paddle::program(data_dir).is_some()
}

/// `text`, a PDF's with a form feed between pages, with each page that OCR read (it holds
/// `ocr::mark`) read again by PaddleOCR-VL (`paddle::pages`), under the same mark, so its values
/// are still flagged as read from a picture. A page whose text layer is too thin
/// (`ocr::needs_ocr`: a scan) gets PaddleOCR-VL's whole page; a page of text with a table kept as a
/// picture keeps its text and gets PaddleOCR-VL's tables in place of the OCR lines. A page the
/// reader gives nothing for keeps its OCR. Err when the reader is not installed or fails.
fn paddle_text(
    file: &Path,
    sha256: &str,
    text: &str,
    data_dir: &Path,
    stop: &AtomicBool,
) -> Result<String, String> {
    let mut pages: Vec<String> = text.split('\u{c}').map(str::to_owned).collect();
    let read: Vec<usize> = (0..pages.len())
        .filter(|&i| pages[i].contains(&ocr::mark(i)))
        .collect();
    if read.is_empty() {
        return Ok(text.to_owned());
    }
    let program = paddle::program(data_dir)
        .ok_or("PaddleOCR-VL is not installed (scripts/paddle-pages.py)")?;
    let found = paddle::pages(&program, file, sha256, &read, data_dir, stop)?;
    for (i, page) in found {
        let mark = ocr::mark(i);
        let Some(at) = pages[i].find(&mark) else {
            continue;
        };
        let before = pages[i][..at].to_owned();
        pages[i] = match ocr::needs_ocr(&before) {
            true if !page.text.trim().is_empty() => {
                format!("{before}{mark}\n{}\n", page.text.trim_end())
            }
            false if !page.tables.is_empty() => {
                // Each table its own block, as `picture_block` writes them; the caption lines the
                // OCR blocks had (`bitmaps::table_caption`) stay with their tables when there are as
                // many tables as captions, so the model reads each table's numbers as that table's.
                let captions: Vec<&str> = (pages[i][at..].lines())
                    .filter(|l| l.starts_with(CAPTION_LINE))
                    .collect();
                let blocks: Vec<String> = (page.tables.iter().enumerate())
                    .map(|(n, t)| match captions.get(n) {
                        Some(c) if captions.len() == page.tables.len() => {
                            format!("{mark}\n{c}\n{}", t.trim_end())
                        }
                        _ => format!("{mark}\n{}", t.trim_end()),
                    })
                    .collect();
                format!("{before}{}\n", blocks.join("\n"))
            }
            _ => continue,
        };
    }
    Ok(pages.join("\u{c}"))
}

/// `text`, a PDF's with a form feed between pages, with the lines OCR reads in the pictures of each
/// page that Docling's rule reads (`bitmaps::to_read`), that a table's caption names
/// (`bitmaps::tables`) and that the page's own text lacks (`bitmaps::kept`), after that page's text
/// and marked as read from a picture (`ocr::mark`): a table kept as a picture on a page of text. A
/// page OCR already read whole (`ocr::needs_ocr`), or that the file or OCR fails on, keeps its text;
/// a page whose pictures are all figures by their captions is not read.
fn with_picture_parts(
    file: &Path,
    sha256: &str,
    text: &str,
    data_dir: &Path,
    stop: &AtomicBool,
) -> String {
    let Some(pages) = (read_papers::bytes_of(file).ok()).and_then(|b| bitmaps::pages(&b).ok())
    else {
        return text.to_owned();
    };
    let mut texts: Vec<String> = text.split('\u{c}').map(str::to_owned).collect();
    for (i, page) in pages.iter().enumerate() {
        let Some(own) = texts.get(i) else { break };
        let read = bitmaps::to_read(page);
        let worth = match &read {
            bitmaps::Read::Nothing => false,
            bitmaps::Read::Whole => true,
            bitmaps::Read::Parts(parts) => {
                (parts.iter()).any(|p| bitmaps::captioned(p, page) != Some(false))
            }
        };
        if own.contains(&ocr::mark(i)) || !worth {
            continue;
        }
        let Ok(found) = ocr::read(Some(file), sha256, i, data_dir, stop) else {
            continue;
        };
        let blocks: Vec<String> = match bitmaps::tables(read, page, &found.lines) {
            bitmaps::Read::Parts(parts) => {
                // A table's words, laid out in its rows and columns by the reader's own table
                // builder, as for a page with no text layer (`table::words`): OCR's lines of a
                // practice paper's table ran into one list of numbers with no row labels, and the
                // model took another row's cell for 31 of 36 values (Mac, 1 Jan 2027).
                let words = (!parts.is_empty())
                    .then(|| ocr::words(file, i, stop).ok())
                    .flatten();
                (parts.iter())
                    .map(|p| {
                        let part = bitmaps::Read::Parts(vec![*p]);
                        let grid =
                            (words.as_ref()).and_then(|w| laid_out(&bitmaps::kept(w, page, &part)));
                        let text = match grid {
                            Some(t) => t,
                            None => ocr::Ocr {
                                page: i,
                                lines: bitmaps::kept(&found.lines, page, &part),
                            }
                            .text(),
                        };
                        (text, bitmaps::table_caption(p, page))
                    })
                    .filter(|(text, _)| !text.is_empty())
                    .map(|(text, caption)| picture_block(i, &text, caption.as_deref()))
                    .collect()
            }
            read => {
                let lines = bitmaps::kept(&found.lines, page, &read);
                (!lines.is_empty())
                    .then(|| picture_block(i, &ocr::Ocr { page: i, lines }.text(), None))
                    .into_iter()
                    .collect()
            }
        };
        if !blocks.is_empty() {
            texts[i] = format!("{}\n{}\n", own.trim_end(), blocks.join("\n"));
        }
    }
    texts.join("\u{c}")
}

/// A table's OCR `words` in its rows and columns, as the reader shows a table (`Table::markdown`),
/// when they line up; None when they do not, so OCR's lines are shown as before.
fn laid_out(words: &[table::Word]) -> Option<String> {
    match table::table(words) {
        t @ Table::Rows(_) => Some(t.markdown()),
        Table::Uncertain(_) => None,
    }
}

/// What starts the line under a picture block's mark that gives its table's caption.
const CAPTION_LINE: &str = "Its caption, printed on the page: ";

/// OCR's `text` of a picture on page `page` (from 0), marked as read from a picture
/// (`ocr::mark`), under its table's `caption` as the page prints it when there is one, so the
/// model reads the numbers as that table's.
fn picture_block(page: usize, text: &str, caption: Option<&str>) -> String {
    match caption {
        Some(c) => format!("{}\n{CAPTION_LINE}{c}\n{text}", ocr::mark(page)),
        None => format!("{}\n{text}", ocr::mark(page)),
    }
}

/// What heads a page's tables in a prompt: how to read a cell line and how to quote one.
const TABLE_HEAD: &str = "A table, as a table reader read it: its [columns] line gives the column \
headers, then one line per row gives the row's id, its label and its cells in the columns' order, \
with | between them. To use a value from it, quote its row's line from the [row id].";

/// One table for a prompt, a line per body row so its headers are said once: its label, page and
/// caption; "[p7.t0 columns] head | head > head"; "[p7.t0.r2] row label | cell | cell"; its notes.
/// A row's id with the column's place names a cell (`cells::CellId`), as `two_readers` reads it.
fn table_lines(t: &PdfTable) -> String {
    let cols = t.cells.iter().map(|c| c.id.col).max().unwrap_or(0);
    // Columns before the first cell hold row labels (`cells` joins a second label column in).
    let first = t.cells.iter().map(|c| c.id.col).min().unwrap_or(1);
    let mut heads = vec![String::new(); cols + 1];
    let mut rows: BTreeMap<usize, (&str, Vec<&str>)> = BTreeMap::new();
    for c in &t.cells {
        if heads[c.id.col].is_empty() {
            heads[c.id.col] = c.header.join(" > ");
        }
        let row = rows
            .entry(c.id.row)
            .or_insert_with(|| (c.row_label.as_str(), vec![""; cols + 1]));
        row.1[c.id.col] = &c.text;
    }
    let name = match t.label.is_empty() {
        true => "Table",
        false => &t.label,
    };
    let caption = t.grid.caption.join(" ");
    let mut out = vec![match caption.is_empty() {
        true => format!("{name}, page {}", t.page),
        false => format!("{name}, page {}: {caption}", t.page),
    }];
    let id = format!("p{}.t{}", t.page, t.index);
    out.push(format!("[{id} columns] {}", heads[first..].join(" | ")));
    out.extend(rows.iter().map(|(r, (label, cells))| {
        format!("[{id}.r{r}] {label} | {}", cells[first..].join(" | "))
    }));
    if !t.grid.notes.is_empty() {
        out.push(format!("Notes: {}", t.grid.notes.join(" ")));
    }
    out.join("\n")
}

/// A table for a prompt with the line that says how to read and quote it (`TABLE_HEAD`).
fn table_text(t: &PdfTable) -> String {
    format!("{TABLE_HEAD}\n{}", table_lines(t))
}

/// Whether `--tables` keeps the paper's own page text and puts each page's tables before it
/// (`tables_before`) even when Docling read the file, instead of Docling's page text
/// (`with_tables`): `LARCH_META_TABLES_KEEP_TEXT=1`. Off by default. The first tables test
/// changed the page text and the tables at once (Docling's text of every page in place of
/// Larch's), so its result could not say which change hurt; with this switch only the tables
/// change. Revisit (drop the switch, or keep one form only) once a test on the development crop
/// papers says which form reads better.
pub fn tables_keep_text() -> bool {
    std::env::var("LARCH_META_TABLES_KEEP_TEXT").is_ok_and(|v| v == "1")
}

/// The paper's text (pages split by form feeds) with its `tables`: Docling's text of each page
/// with each of its tables once, where it sits (`PdfTables::page_texts`), when Docling read the
/// file; else `tables_before`. The receipts check quotes against this same text.
pub fn with_tables(text: &str, tables: &PdfTables) -> String {
    let docling = tables.page_texts(table_text);
    if !docling.is_empty() {
        return docling.join("\u{c}");
    }
    tables_before(text, tables)
}

/// `text` with each page's tables before its own text, so a page's last line, which holds its
/// printed number, stays last.
fn tables_before(text: &str, tables: &PdfTables) -> String {
    let mut pages: Vec<String> = text.split('\u{c}').map(str::to_owned).collect();
    for (i, page) in pages.iter_mut().enumerate() {
        let lines: Vec<String> = (tables.tables.iter())
            .filter(|t| t.page == i + 1 && !t.cells.is_empty())
            .map(table_text)
            .collect();
        if !lines.is_empty() {
            *page = format!("{}\n\n{page}", lines.join("\n\n"));
        }
    }
    pages.join("\u{c}")
}

/// Every check of `row` against `paper`: its receipts and sure checks (`check_row`), then the
/// soft flag of table cells two readers read differently (`two_readers`).
pub fn checks(paper: &Paper, row: &Row) -> Vec<Problem> {
    let mut out = check_row(row, &paper.doc, &paper.cannot_check);
    out.extend(two_readers(row, &paper.cells));
    out.extend(charts::from_chart(row, &paper.doc));
    out.extend(from_picture(row, &paper.doc));
    out.extend(measures::other_measures(row, &paper.tables));
    out.extend((paper.rules.as_ref()).map_or_else(Vec::new, |r| protocol::check(r, row)));
    out.extend(unsure(row));
    out
}

/// The soft problems of `row` for values quoted from text OCR read from a picture of the page
/// (`ocr::mark` and the lines after it, which `Paper::read` adds to thin pages): OCR can read a
/// digit as another, and the quote then matches what OCR read, so a person should look at the page.
/// A quote the page's own text layer holds too is printed, not read from the picture.
pub fn from_picture(row: &Row, doc: &Doc) -> Vec<Problem> {
    let mut out = Vec::new();
    for (field, c) in cited(row) {
        let Some(c) = c else { continue };
        let Some(i) = (c.page as usize).checked_sub(1) else {
            continue;
        };
        let Some(text) = (doc.pages.get(i)).and_then(|p| doc.text.get(p.start..p.end)) else {
            continue;
        };
        let Some((printed, read)) = text.split_once(&ocr::mark(i)) else {
            continue;
        };
        let quote = compared(&c.quote, false).0;
        if !quote.is_empty()
            && compared(read, false).0.contains(&quote)
            && !compared(printed, false).0.contains(&quote)
        {
            out.push(Problem::FromPicture {
                field,
                page: c.page,
            });
        }
    }
    out
}

/// Two readings of `paper` as one list, as two people extract a paper and compare: the first
/// reading's rows, each value the second gave otherwise flagged (`Problem::ReadingsDiffer`), then
/// the second's rows the first lacks, flagged (`Problem::OneReading`), each row with its checks
/// too. No value the first reading gave changes: a person decides each flagged one. A value the
/// first left empty and the paired second row gives is filled in (`fill_blanks`), still flagged
/// as the readings differing, so it reaches the person to check rather than staying a blank.
pub fn two_readings(paper: &Paper, first: &[Row], second: &[Row]) -> (Vec<Row>, Vec<Vec<Problem>>) {
    let mut pairs = pair_rows(first, second);
    // A second row whose labels pair with no first row but that gives a first row's numbers
    // (`same_values`) reads that comparison under another name: it pairs with that row, or when
    // that row has its pair, it is a repeat and is not added.
    let mut by_values = vec![false; first.len()];
    let mut repeats = vec![false; second.len()];
    for (j, b) in second.iter().enumerate() {
        if pairs.contains(&Some(j)) {
            continue;
        }
        let same: Vec<usize> = (0..first.len())
            .filter(|&i| same_values(&first[i], b))
            .collect();
        match same.iter().find(|&&i| pairs[i].is_none()) {
            Some(&i) => {
                pairs[i] = Some(j);
                by_values[i] = true;
            }
            None => repeats[j] = !same.is_empty(),
        }
    }
    let mut rows = first.to_vec();
    for (row, pair) in rows.iter_mut().zip(&pairs) {
        if let Some(j) = pair {
            fill_blanks(row, &second[*j]);
        }
    }
    let mut problems: Vec<Vec<Problem>> = (rows.iter().zip(first).zip(&pairs).zip(&by_values))
        .map(|(((row, read), pair), &by_values)| {
            let mut out = checks(paper, row);
            match pair {
                // Compared with what the first reading gave, so a filled value keeps its flag.
                Some(j) => {
                    out.extend(readings_differ(read, &second[*j]));
                    if by_values {
                        // A dose told apart by its number is flagged once.
                        for p in names_differ(read, &second[*j]) {
                            if !out.contains(&p) {
                                out.push(p);
                            }
                        }
                    }
                }
                None => out.push(Problem::OneReading),
            }
            out
        })
        .collect();
    for (j, row) in second.iter().enumerate() {
        if !pairs.contains(&Some(j)) && !repeats[j] {
            let mut out = checks(paper, row);
            out.push(Problem::OneReading);
            rows.push(row.clone());
            problems.push(out);
        }
    }
    (rows, problems)
}

/// The arms and outcome that `other`, a second reading paired with `row` by its numbers
/// (`same_values`), names otherwise, each flagged as the readings differing, so a person sees
/// that the two readings called one comparison by two names ("Kelpak" and "T2").
fn names_differ(row: &Row, other: &Row) -> Vec<Problem> {
    let text = |s: &str| {
        s.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
    };
    [
        ("treatment", &row.treatment, &other.treatment),
        ("control", &row.control, &other.control),
        ("outcome", &row.outcome, &other.outcome),
    ]
    .into_iter()
    .filter(|(_, a, b)| text(a) != text(b))
    .map(|(field, _, b)| Problem::ReadingsDiffer {
        field,
        other: format!("\"{b}\""),
    })
    .collect()
}

/// Fills each value `row` leaves empty that `other`, a second reading of the same comparison,
/// gives: a mean, spread, count or p value with its own page and quote, which `checks` then
/// checks as any value. A spread comes with its name when `row` names none. Double extraction
/// resolves a value one extractor left blank and the other gave by checking it in the paper
/// (Cochrane Handbook 5.5.2); keeping the blank lost values the second reading read right: a rice
/// trial's yields (both means empty in reading 1, 9964.6 and 10193.8 in reading 2; Mac, ps04, 1 Jan).
fn fill_blanks(row: &mut Row, other: &Row) {
    let spread_before = row.treatment_spread.is_some() || row.control_spread.is_some();
    let pairs = [
        (&mut row.treatment_mean, &other.treatment_mean),
        (&mut row.treatment_spread, &other.treatment_spread),
        (&mut row.treatment_n, &other.treatment_n),
        (&mut row.control_mean, &other.control_mean),
        (&mut row.control_spread, &other.control_spread),
        (&mut row.control_n, &other.control_n),
        (&mut row.p_value, &other.p_value),
    ];
    for (mine, theirs) in pairs {
        if mine.is_none() && theirs.is_some() {
            mine.clone_from(theirs);
        }
    }
    let spread_after = row.treatment_spread.is_some() || row.control_spread.is_some();
    if !spread_before && spread_after && row.spread_type == SpreadType::None {
        row.spread_type = other.spread_type;
    }
}

/// The numbers with a decimal point in `text`: results and tables have many, an introduction
/// or a discussion few.
fn decimals(text: &str) -> usize {
    let b = text.as_bytes();
    (1..b.len().saturating_sub(1))
        .filter(|&i| b[i] == b'.' && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit())
        .count()
}

/// Fewer decimal numbers than this on a page is an introduction or a discussion, not results.
const FEW_RESULTS: usize = 10;

/// A table's caption at the head of a line, as "Table 2. Yield of ...".
static TABLE_CAPTION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^\s*Table\s+[0-9IVX]").expect("a valid pattern"));

/// Whether a kept page may be left out so a chart of `marks` values fits: only a page that prints
/// fewer decimals than `FEW_RESULTS` and than the chart has values, holds no table and does not
/// describe the design (`design`). So a chart never costs a printed table or the replicates.
/// Revisit if a paper is seen to lose a printed value for a chart.
fn spare_for_chart(page: &str, marks: usize) -> bool {
    decimals(page) < FEW_RESULTS.min(marks) && !TABLE_CAPTION.is_match(page) && !design(page)
}

/// Whether `text` describes a trial's design, where its replicates or arm sizes are: such a page
/// is kept before others with as few decimals.
pub(crate) fn design(text: &str) -> bool {
    let text = text.to_lowercase();
    [
        "replicat",
        "randomi",
        "block design",
        "plots",
        "participants",
        "sample size",
    ]
    .iter()
    .any(|w| text.contains(w))
}

/// `doc`'s pages, each after its "[Page N]" line, within `tokens` as `count` counts them, and
/// whether any were left out. A paper that does not fit loses its references first (its tables
/// can follow them, so they stay when the paper fits). Then the pages with the fewest decimal
/// numbers go, a page that describes the design (its replicates) after the others and the first
/// page last of all. Each leaves its "[Page N]" line and a note, so the page numbers stay the
/// PDF's. A paper still too long is cut in the middle (`read_papers::fit`), which the text says.
/// Values read from charts (`charts::with_charts`) never cost printed ones: pages are picked on
/// their text without chart lines, and a kept page gets its charts back, one panel at a time
/// (`charts::panels`), each where it fits, if need be in place of a kept page that prints almost
/// no results (`spare_for_chart`). With charts on for every paper, ranking them as page text left
/// out an apple paper's results table for its 196 chart lines (cloud, 16 dev papers, 30 Dec).
/// Giving charts only the room left after the pages left out a field trial's only yield chart,
/// whose 41 lines needed 1,460 tokens where 1,100 were free (Mac, 17 crop papers, 31 Dec).
pub fn pages_text(doc: &Doc, tokens: u32, count: &dyn Fn(&str) -> usize) -> (String, bool) {
    let fits = |text: &str| count(text) <= tokens as usize;
    let pages = |end: usize| -> Vec<&str> {
        (doc.pages.iter().enumerate())
            .take_while(|(i, page)| page.start < end || *i == 0)
            .map(|(_, page)| doc.text[page.start..page.end.min(end).max(page.start)].trim())
            .collect()
    };
    let render = |pages: &[&str], keep: &[bool]| {
        let mut out = String::new();
        for (i, (text, kept)) in pages.iter().zip(keep).enumerate() {
            let text = match kept {
                true => text,
                false => "(Left out to fit: this page has few result numbers.)",
            };
            out.push_str(&format!("[Page {}]\n{text}\n\n", i + 1));
        }
        out
    };
    let all = pages(doc.text.len());
    let whole = render(&all, &vec![true; all.len()]);
    if fits(&whole) {
        return (whole, false);
    }
    let with_charts = pages(read_papers::without_references(&doc.text).len());
    let pages: Vec<&str> = with_charts
        .iter()
        .map(|p| charts::without_charts(p))
        .collect();
    let mut keep = vec![true; pages.len()];
    let mut order: Vec<usize> = (1..pages.len()).collect();
    // Pages that do not describe the design first, then the fewest decimals; of those, the
    // longest, which frees the most.
    order.sort_by_key(|&i| {
        let page = pages[i];
        (design(page), decimals(page), std::cmp::Reverse(page.len()))
    });
    let mut text = render(&pages, &keep);
    for i in order.into_iter().chain([0]) {
        if fits(&text) {
            // Charts back on the kept pages, in page order, each panel only if it fits, if need be
            // in place of kept pages that print almost no results (`spare_for_chart`).
            let mut shown: Vec<String> = pages.iter().map(|p| p.to_string()).collect();
            let charted: Vec<usize> = (0..shown.len())
                .filter(|&j| keep[j] && with_charts[j] != pages[j])
                .collect();
            for j in charted {
                let mut panels: Vec<&str> = Vec::new();
                for panel in charts::panels(with_charts[j]) {
                    let tried = [&panels[..], &[panel]].concat();
                    let old = std::mem::replace(
                        &mut shown[j],
                        format!("{}\n\n{}", tried.join("\n"), pages[j]),
                    );
                    let marks = panel.lines().filter(|l| !l.contains(" chart] ")).count();
                    let mut spare: Vec<usize> = (1..pages.len())
                        .filter(|&k| keep[k] && with_charts[k] == pages[k])
                        .filter(|&k| spare_for_chart(pages[k], marks))
                        .collect();
                    spare.sort_by_key(|&k| (decimals(pages[k]), std::cmp::Reverse(pages[k].len())));
                    let render_shown = |keep: &[bool]| {
                        render(&shown.iter().map(String::as_str).collect::<Vec<_>>(), keep)
                    };
                    let mut more = render_shown(&keep);
                    let mut left_out = Vec::new();
                    for k in spare {
                        if fits(&more) {
                            break;
                        }
                        keep[k] = false;
                        left_out.push(k);
                        more = render_shown(&keep);
                    }
                    match fits(&more) {
                        true => (text, panels) = (more, tried),
                        false => {
                            shown[j] = old;
                            left_out.iter().for_each(|&k| keep[k] = true);
                        }
                    }
                }
            }
            return (text, true);
        }
        keep[i] = false;
        text = render(&pages, &keep);
    }
    // `fit` counts 4 bytes a token; a page of numbers tokenizes near 2 (36 KB of a field trial
    // took 22.7K tokens), so it gets half the tokens.
    // ponytail: cut by tokens if a dev-set paper has a page that alone is over the budget
    (
        read_papers::fit(&render(&pages, &vec![true; pages.len()]), tokens / 2).0,
        true,
    )
}

/// The user turn for `paper`, within `tokens` as `count` counts them, and whether pages were left
/// out.
pub fn prompt(paper: &Paper, tokens: u32, count: &dyn Fn(&str) -> usize) -> (String, bool) {
    let (question, pages, cut) = prompt_parts(paper, tokens, count);
    (format!("{question}{pages}"), cut)
}

/// `prompt` in its two parts: the question with the review's rules, and the pages.
pub fn prompt_parts(
    paper: &Paper,
    tokens: u32,
    count: &dyn Fn(&str) -> usize,
) -> (String, String, bool) {
    let question = format!(
        "Question: {}\n\n{}",
        paper.question.trim(),
        paper
            .rules
            .as_ref()
            .map(protocol::Rules::block)
            .unwrap_or_default()
    );
    let left = (tokens as usize).saturating_sub(count(&question)) as u32;
    let (pages, cut) = pages_text(&paper.doc, left, count);
    (question, pages, cut)
}

/// The rows of an answer, or why it gives none, in a row's terms. `parse_list`'s own message
/// asks for a worker's facts (`[{"line", "claim"}]`), and m18, told that, repeated the same broken
/// list (Mac, arm A2, 28 Dec), so a syntax error names the line of the list it is on. The error is
/// the list of rows' own (`LIST`): `parse_list` names the parse that read furthest, which can start
/// at a `[` inside a quote, and m18, told "floating point `0.58`, expected struct Row" for the
/// "[0.58–0.68]" of a cost row, kept the unknown spread type that broke its list (PMC1574360, Mac,
/// MED-FULL, 31 Dec).
fn rows_of(a: &Answer) -> Result<Vec<Row>, String> {
    ask_docs::parse_list::<Row>(&a.text, matches!(a.finish, Finish::Length)).map_err(|e| match e {
        FactsError::Cut => "it was cut off at the token limit before the list was complete".into(),
        FactsError::Json(e) => {
            let e = (LIST.find(&a.text))
                .and_then(|m| {
                    let mut list = serde_json::Deserializer::from_str(&a.text[m.start()..])
                        .into_iter::<Vec<Row>>();
                    list.next()?.err()
                })
                .unwrap_or(e);
            let line = (LIST.find(&a.text))
                .and_then(|m| a.text[m.start()..].lines().nth(e.line().checked_sub(1)?))
                .map(str::trim)
                .filter(|l| !l.is_empty());
            match line {
                Some(l) => format!("{e}, in the line {l}"),
                None => e.to_string(),
            }
        }
    })
}

/// Where a list of rows starts: a `[` before its first object.
static LIST: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[\s*\{").expect("a valid pattern"));

/// The whole rows of a list that the token limit cut off, in order, when `a` was cut and its list
/// cannot be read whole; `None` if it holds no whole row. A field trial's table can need more
/// rows than one answer holds: m18 found all 24 of a sugarcane paper's rows and ran out after
/// about half (Mac, arm B, 28 Dec).
fn whole_rows(a: &Answer) -> Option<Vec<Row>> {
    if !matches!(a.finish, Finish::Length) || rows_of(a).is_ok() {
        return None;
    }
    let text = a.text.as_str();
    let (rows, _) = objects(text, LIST.find(text)?.end() - 1);
    (!rows.is_empty()).then_some(rows)
}

/// The rest of a cut list when it does not open with `[`: m18 may go on from the list's next
/// object (8 rows of an apple trial were lost that way, Mac, arm C, 29 Dec). Its whole rows from
/// its first object on, and whether nothing but the list's end follows them; `None` if it opens
/// a list of its own or holds no whole row.
fn bare_rows(a: &Answer) -> Option<(Vec<Row>, bool)> {
    let text = a.text.as_str();
    if LIST.is_match(text) {
        return None;
    }
    let (rows, end) = objects(text, text.find('{')?);
    let all = text[end..].trim_matches(|c: char| c.is_whitespace() || c == ']' || c == '`');
    (!rows.is_empty()).then_some((rows, all.is_empty()))
}

/// The rows of `text` from byte `at`, one object after another with commas between, as far as
/// they are whole, and the byte after the last.
fn objects(text: &str, mut at: usize) -> (Vec<Row>, usize) {
    let (mut rows, mut end) = (Vec::new(), at);
    loop {
        let mut one = serde_json::Deserializer::from_str(&text[at..]).into_iter::<Row>();
        match one.next() {
            Some(Ok(row)) => rows.push(row),
            _ => break,
        }
        at += one.byte_offset();
        end = at;
        let Some(next) = text[at..].trim_start().strip_prefix(',') else {
            break;
        };
        at = text.len() - next.trim_start().len();
    }
    (rows, end)
}

/// The turn that asks for the rest of a list cut off after `rows`.
fn continue_for(rows: &[Row]) -> String {
    let n = rows.len();
    format!(
        "Your list was cut off at the token limit after {}. Answer with a JSON list of only the \
         rows after it, from Row {} to the last, with no words before the list.",
        label(n - 1, &rows[n - 1]),
        n + 1
    )
}

/// What a paper's note starts with when its list may lack rows the paper has, because the token
/// limit cut it or its rest could not be read whole. The report gives the note under the paper,
/// and the chat's answer names the paper, so a person knows to look for the rest.
pub const ROWS_MAY_BE_MISSING: &str = "rows may be missing";

/// The note for a list that `why` left short, whose rows are `rows`: where it stops, by the last
/// row's labels, as the report numbers rows after pairing, not as the reading did, and its page,
/// since the labels may fit a row of another table too (two varieties' tables of a practice
/// paper, Mac, 1 Jan 2027).
fn short_list(rows: &[Row], why: &str) -> String {
    let last = match rows.last() {
        None => "none".to_owned(),
        Some(r) => {
            let place = [&r.site, &r.year, &r.time_point].into_iter().flatten();
            let place: String = place.map(|p| format!(", {p}")).collect();
            let page = (cited(r).into_iter())
                .find_map(|(_, c)| c.filter(|c| c.page > 0).map(|c| c.page))
                .map_or(String::new(), |p| format!(", on page {p}"));
            format!(
                "{} vs {}, {}{place}{page}",
                r.treatment, r.control, r.outcome
            )
        }
    };
    format!(
        "{ROWS_MAY_BE_MISSING}: {why}. The last whole row it holds is {last}; look in the paper for \
         the rows after it"
    )
}

/// The most fresh readings that go on with a list still short after its rest turn (`rest_prompt`).
/// A list goes on until it ends or a reading adds no row it lacks; this limit only stops a reading
/// that never ends, and a list it stops keeps its note that rows may be missing. Each reading holds
/// two answers' rows, about 46 rows of a practice paper at 32K, so 8 hold about 370 more. Two
/// practice papers' lists stopped at 48 of 63 rows and 46 of 72, with both answers at the token
/// limit (Mac, hold-out, 1 Jan 2027).
pub const REST_READINGS: usize = 8;

/// The most tokens the earlier rows' labels take in a rest reading's turn: within the room the
/// reading kept for its feedback (`FEEDBACK_TOKENS`), with the turn that asks for the rest of a
/// cut list beside them.
const REST_LABEL_TOKENS: usize = 1_500;

/// Whether `x`'s list may lack rows the paper has (`ROWS_MAY_BE_MISSING`).
pub fn is_short(x: &Extracted) -> bool {
    (x.error.as_deref()).is_some_and(|e| e.contains(ROWS_MAY_BE_MISSING))
}

/// The user turn of a fresh reading that goes on with `rows`, a list the token limit left short:
/// `prompt`, the reading's own turn (question and pages), then the labels of as many of the last
/// rows as fit in `REST_LABEL_TOKENS`, by `count`, and the ask for only the rows after them. As
/// the gap reading's (`gaps::prompt`), it shows the earlier rows' labels, never their values, and
/// the whole turn asks for the rest as the reading's rest turn does (`continue_for`).
pub fn rest_prompt(prompt: &str, rows: &[Row], count: &dyn Fn(&str) -> usize) -> String {
    let line = |r: &Row| {
        let time = r
            .time_point
            .as_deref()
            .map_or(String::new(), |t| format!(", {t}"));
        let page = (cited(r).into_iter())
            .find_map(|(_, c)| c.filter(|c| c.page > 0).map(|c| c.page))
            .map_or(String::new(), |p| format!(" (page {p})"));
        format!("- {}{time}{page}", gaps::label(r))
    };
    let (mut shown, mut used) = (Vec::new(), 0);
    for r in rows.iter().rev() {
        let l = line(r);
        used += count(&l) + 1;
        if used > REST_LABEL_TOKENS && !shown.is_empty() {
            break;
        }
        shown.push(l);
    }
    let before = match rows.len() - shown.len() {
        0 => String::new(),
        n => format!(" The first {n} rows are left out here; these are the last ones."),
    };
    shown.reverse();
    format!(
        "{}\n\nAn earlier answer to this question gave {} rows, and the token limit cut it off \
         after the last of them.{before} Its rows, in its order:\n{}\n\nAnswer with a JSON list \
         of only the rows the question asks for that come after the last row above, to the end, \
         with no words before the list. Leave out every row listed above.",
        prompt.trim_end(),
        rows.len(),
        shown.join("\n")
    )
}

/// Whether `b`, from the rest of a list or a rest reading, repeats `a`, a row the list has: the
/// same labels and values, or the same numbers under other names (`same_values`). A rest never
/// sees the list's values, and a model asked for the rest of a cut list can start it again from
/// its first row (PR 118 review, finding 1), so a repeat is one comparison given twice.
fn repeats(a: &Row, b: &Row) -> bool {
    let values = |r: &Row| cited(r).map(|(_, c)| c.map(|c| c.value.clone()));
    let labels = |r: &Row| {
        let place = (
            r.site.clone(),
            r.year.clone(),
            r.unit.clone(),
            r.time_point.clone(),
        );
        (
            r.treatment.clone(),
            r.control.clone(),
            r.outcome.clone(),
            place,
        )
    };
    let exact = labels(a) == labels(b)
        && (a.measure, a.spread_type) == (b.measure, b.spread_type)
        && values(a) == values(b);
    exact || same_values(a, b)
}

/// `rows`, a list the token limit cut, with `rest`, the rows the turn after it gave, joined on
/// without the rows that repeat one of the list's (`repeats`).
fn joined(rows: &mut Vec<Row>, rest: Vec<Row>) {
    let before = rows.len();
    for row in rest {
        if !rows[..before].iter().any(|r| repeats(r, &row)) {
            rows.push(row);
        }
    }
}

/// `x`, a list the token limit left short, with `rest`, what a rest reading of it gave
/// (`rest_prompt`), joined on: its rows and their checks, except rows that repeat one of `x`'s
/// (the same labels and values: the rest reading never saw `x`'s values, so it may give a row
/// again), and its note, which says whether the list is still short. Whether any row was added.
pub fn go_on(x: &mut Extracted, rest: Extracted) -> bool {
    let before = x.rows.len();
    for (row, problems) in rest.rows.into_iter().zip(rest.problems) {
        if !x.rows[..before].iter().any(|r| repeats(r, &row)) {
            x.rows.push(row);
            x.problems.push(problems);
        }
    }
    x.prompt_tokens += rest.prompt_tokens;
    x.generated_tokens += rest.generated_tokens;
    x.engine_failed |= rest.engine_failed;
    let added = x.rows.len() > before;
    if added {
        x.error = match rest.error {
            None => None,
            Some(e) if e.contains(ROWS_MAY_BE_MISSING) => Some(e),
            Some(e) => Some(format!("rest reading: {e}")),
        };
    }
    added
}

/// What the run made of one paper.
#[derive(Clone, Debug, Serialize)]
pub struct Extracted {
    /// The paper's file name.
    pub paper: String,
    /// Whether its pages were cut to fit the prompt.
    pub cut: bool,
    /// The first answer's rows, or why they could not be read.
    pub first: Result<Vec<Row>, String>,
    /// Each first row's problems.
    pub first_problems: Vec<Vec<Problem>>,
    /// What went back to the model after the first answer, if anything did.
    pub feedback: Option<String>,
    /// The final rows: the first answer's, with each row named in the feedback replaced by its
    /// answer after feedback when that answer passes more checks (`extract::better`).
    pub rows: Vec<Row>,
    /// The rows, from 0, whose answer after feedback was not better by the checks, so their first
    /// answer stands.
    pub kept_first: Vec<usize>,
    /// Each final row's problems, sure and soft: what the person sees flagged.
    pub problems: Vec<Vec<Problem>>,
    /// Why the second answer was not used, or why the paper has no answer.
    pub error: Option<String>,
    /// Prompt tokens over both turns.
    pub prompt_tokens: u32,
    /// Generated tokens over both turns.
    pub generated_tokens: u32,
    /// Tokens each turn could think (`thinking_tokens`); 0 read it with thinking off.
    pub thinking: u32,
    /// What code finds still missing after every reading (`gaps::finish`), for the person to
    /// check in the paper; empty when no gaps were looked for.
    pub missing: Vec<super::gaps::Gap>,
    /// Whether the engine failed a turn in a way that need not happen again (`passing`): the
    /// reading is then not saved for a later run to reuse, so the paper is read again rather than
    /// kept with no rows after a lost GPU or a restart.
    pub engine_failed: bool,
}

/// Whether `e` says the engine could not answer this time, not that the paper's turn cannot be
/// answered: a lost device, an engine not ready or overloaded, a stop, or an internal fault. A
/// prompt too long or a request refused would fail the same way again.
pub fn passing(e: &EngineError) -> bool {
    matches!(
        e,
        EngineError::DeviceLost
            | EngineError::NotReady(_)
            | EngineError::Overloaded { .. }
            | EngineError::Cancelled
            | EngineError::Internal(_)
    )
}

/// The feedback for an answer to `paper`: a list the token limit cut off is asked for its rest
/// (`whole_rows`), a turn that thought to the limit is asked to think for less, a reply that
/// cannot be read gets its parse error, and rows get their sure failures (`extract::feedback`);
/// `None` when nothing failed.
pub fn retry_for(paper: &Paper, a: &Answer) -> Option<String> {
    if let Some(rows) = whole_rows(a) {
        return Some(continue_for(&rows));
    }
    // The server sends no thinking back, so the model cannot see that it ran out while thinking:
    // 5 of 16 papers spent the whole turn thinking and wrote nothing (Mac, arm C, 29 Dec).
    if matches!(a.finish, Finish::Length) && a.text.trim().is_empty() {
        return Some(
            "Your thinking reached the token limit before you wrote the list, so your reply held \
             no rows. Answer again, thinking for less, with the whole JSON list of rows and no \
             words before it: each row with every key the instructions list."
                .into(),
        );
    }
    match rows_of(a) {
        Err(e) => Some(format!(
            "Your answer could not be read as a list of rows: {e}. Give the whole list of rows \
             again as JSON, with no words before it: each row with every key the instructions \
             list, null where the paper prints nothing, and every text in double quotes."
        )),
        Ok(rows) => {
            let problems: Vec<_> = rows.iter().map(|r| checks(paper, r)).collect();
            feedback(&rows, &problems)
        }
    }
}

/// Extracts rows from each of `papers`: one worker turn each, and at most one feedback turn.
/// `family` and `namespace` are the model's, for the parameters (greedy and seeded; a worker's
/// with thinking off, an answer's with a thinking budget).
pub fn extract(
    larch: &Larch,
    workers: &Workers,
    (family, namespace): (Option<Family>, u64),
    papers: &[Paper],
    options: Options,
    stop: &AtomicBool,
) -> Result<Vec<Extracted>, larch::api::GrammarError> {
    let ctx = larch.deployment().ctx_max;
    let count = |text: &str| larch.token_ids(text).len();
    let system = count(system()) as u32;
    let thinks = match family {
        Some(Family::Inkling) => 0,
        _ => options.thinking,
    };
    let pages = reading_pages(ctx, system, thinks);
    let prompts: Vec<_> = (papers.iter()).map(|x| prompt(x, pages, &count)).collect();
    let mut out = extract_prompts(
        larch,
        workers,
        (family, namespace),
        papers,
        prompts.clone(),
        options,
        stop,
    )?;
    // A list still short after its rest turn goes on in fresh readings (`rest_prompt`).
    let mut going: Vec<usize> = (0..out.len()).filter(|&i| is_short(&out[i])).collect();
    for _ in 0..REST_READINGS {
        if going.is_empty() || stop.load(Ordering::Relaxed) {
            break;
        }
        let some: Vec<Paper> = going.iter().map(|&i| papers[i].clone()).collect();
        let turns = (going.iter())
            .map(|&i| {
                (
                    rest_prompt(&prompts[i].0, &out[i].rows, &count),
                    prompts[i].1,
                )
            })
            .collect();
        let rest = extract_prompts(
            larch,
            workers,
            (family, namespace),
            &some,
            turns,
            options,
            stop,
        )?;
        going = (going.into_iter().zip(rest))
            .filter_map(|(i, r)| (go_on(&mut out[i], r) && is_short(&out[i])).then_some(i))
            .collect();
    }
    Ok(out)
}

/// `extract` with each paper's user turn given: `prompts` holds, for each of `papers`, its text
/// and whether pages were left out of it. The extra reading of what the readings missed
/// (`gaps::prompt`) reads this way.
pub fn extract_prompts(
    larch: &Larch,
    workers: &Workers,
    (family, namespace): (Option<Family>, u64),
    papers: &[Paper],
    prompts: Vec<(String, bool)>,
    options: Options,
    stop: &AtomicBool,
) -> Result<Vec<Extracted>, larch::api::GrammarError> {
    let ctx = larch.deployment().ctx_max;
    let answer = answer_tokens(ctx);
    let mut grammar = ask_docs::list_grammar(&row_schema())?;
    let count = |text: &str| larch.token_ids(text).len();
    let prompt_system = system();
    let system = count(prompt_system) as u32;
    let (prompts, cuts): (Vec<_>, Vec<_>) = prompts.into_iter().unzip();
    // One budget for every paper of the call: the room the longest prompt leaves.
    let longest = (prompts.iter()).map(|x| count(x) as u32).max().unwrap_or(0);
    let thinking = match family {
        Some(Family::Inkling) => 0,
        _ => thinking_tokens(ctx, system, longest, options.thinking),
    };
    let p = match thinking {
        0 => GenParams {
            max_tokens: answer,
            ..ask_docs::params(family, namespace)
        },
        budget => {
            // The form starts after the think block; a grammar from the first token would forbid it.
            grammar.trigger = Some("</think>".into());
            let thinking = Thinking {
                budget,
                answer_max_tokens: answer,
            };
            ask_docs::answer_params(family, thinking, namespace)
        }
    };
    let mut p = GenParams {
        grammar: Some(grammar),
        ..p
    };
    if let Some(seed) = options.seed {
        let (t, top_p) = match thinking {
            0 => (0.7, 0.8),
            _ => (1.0, 0.95),
        };
        (p.temperature, p.top_p, p.top_k, p.seed) = (Some(t), Some(top_p), Some(20), Some(seed));
    }
    let tasks: Vec<_> = (papers.iter())
        .map(|x| format!("Extracting data from {}", x.doc.name))
        .collect();
    let retry = |i: usize, a: &Answer| {
        (options.feedback)
            .then(|| retry_for(&papers[i], a))
            .flatten()
    };
    let replies = workers.run_helpers_indexed(
        larch,
        prompt_system,
        &prompts,
        &tasks,
        &p,
        retry,
        |_, _| {},
        stop,
    );
    Ok((papers.iter().zip(cuts).zip(replies))
        .map(|((paper, cut), (answers, error))| Extracted {
            thinking,
            ..judged(paper, cut, &answers, error)
        })
        .collect())
}

/// One paper's `Extracted` from its answers: the first, and the one after feedback if any.
/// `cut` says its pages were left out to fit; `error` is the engine's, if a turn failed.
pub fn judged(
    paper: &Paper,
    cut: bool,
    answers: &[Answer],
    error: Option<EngineError>,
) -> Extracted {
    let engine_failed = error.as_ref().is_some_and(passing);
    let check =
        |rows: &[Row]| -> Vec<Vec<Problem>> { rows.iter().map(|r| checks(paper, r)).collect() };
    let sum = |f: fn(&Answer) -> u32| answers.iter().map(f).sum();
    // A cut list and its rest are one answer: the turn after it was no feedback on checks.
    if let Some(mut rows) = answers.first().and_then(whole_rows) {
        let sent = answers.get(1).map(|_| continue_for(&rows));
        let cut_too = "the list was cut off at the token limit, and the rest of the list was cut \
                       off at the token limit too";
        let error = match answers.get(1) {
            None => {
                let note = short_list(&rows, "the list was cut off at the token limit");
                Some(error.map_or(note.clone(), |e| format!("{note}; {e}")))
            }
            Some(a) => match (rows_of(a), whole_rows(a)) {
                (Ok(rest), _) => {
                    joined(&mut rows, rest);
                    error.map(|e| e.to_string())
                }
                (Err(_), Some(rest)) => {
                    joined(&mut rows, rest);
                    Some(short_list(&rows, cut_too))
                }
                (Err(e), None) => match bare_rows(a) {
                    Some((rest, all)) => {
                        joined(&mut rows, rest);
                        match (a.finish, all) {
                            (Finish::Length, _) => Some(short_list(&rows, cut_too)),
                            (_, true) => error.map(|e| e.to_string()),
                            (_, false) => Some(short_list(
                                &rows,
                                &format!("the rest of the list could be read only in part: {e}"),
                            )),
                        }
                    }
                    None => Some(short_list(
                        &rows,
                        &format!("the rest of the list could not be read: {e}"),
                    )),
                },
            },
        };
        let problems = check(&rows);
        return Extracted {
            paper: paper.doc.name.clone(),
            cut,
            first: Ok(rows.clone()),
            first_problems: problems.clone(),
            feedback: sent,
            rows,
            kept_first: Vec::new(),
            problems,
            error,
            prompt_tokens: sum(|a| a.usage.prompt_tokens),
            generated_tokens: sum(|a| a.usage.completion_tokens),
            thinking: 0,
            missing: Vec::new(),
            engine_failed,
        };
    }
    let first = answers.first().map_or_else(
        || Err(error.as_ref().map_or("no answer".into(), |e| e.to_string())),
        rows_of,
    );
    let first_rows = first.as_ref().map_or(&[][..], Vec::as_slice);
    let first_problems = check(first_rows);
    let sent = (answers.len() > 1)
        .then(|| answers.first().and_then(|a| retry_for(paper, a)))
        .flatten();
    let mut kept_first = Vec::new();
    // The whole list after an unreadable first answer, when the token limit cut it too: m18 gave
    // 29 whole rows of an arthritis trial that way, and all were dropped (Mac, arm C, 29 Dec).
    let cut_whole = match &first {
        Err(_) => answers.get(1).and_then(whole_rows),
        Ok(_) => None,
    };
    let (rows, error) = match (answers.get(1).map(rows_of), &first, cut_whole) {
        // The first answer could not be read, so the second is the whole list.
        (Some(Ok(rows)), Err(_), _) => (rows, error.map(|e| e.to_string())),
        (Some(Err(_)), Err(_), Some(rows)) => {
            let n = rows.len();
            let why = format!(
                "the list after feedback was cut off at the token limit after {n} whole rows"
            );
            let note = short_list(&rows, &why);
            (rows, Some(note))
        }
        // The named rows alone, in their order: each takes its row's place.
        (Some(Ok(again)), Ok(_), _) => {
            let named = named(&first_problems);
            match again.len() == named.len() {
                true => {
                    let mut rows = first_rows.to_vec();
                    for (i, row) in named.into_iter().zip(again) {
                        match better(&first_problems[i], &checks(paper, &row)) {
                            true => rows[i] = row,
                            false => kept_first.push(i),
                        }
                    }
                    (rows, error.map(|e| e.to_string()))
                }
                false => (
                    first_rows.to_vec(),
                    Some(format!(
                        "after feedback the model gave {} rows for the {} named, so the first \
                         answer's rows are kept",
                        again.len(),
                        named.len()
                    )),
                ),
            }
        }
        (Some(Err(e)), ..) => (
            first_rows.to_vec(),
            Some(format!("the answer after feedback could not be read: {e}")),
        ),
        (None, ..) => (first_rows.to_vec(), error.map(|e| e.to_string())),
    };
    let problems = check(&rows);
    Extracted {
        paper: paper.doc.name.clone(),
        cut,
        first,
        first_problems,
        feedback: sent,
        rows,
        kept_first,
        problems,
        error,
        prompt_tokens: sum(|a| a.usage.prompt_tokens),
        generated_tokens: sum(|a| a.usage.completion_tokens),
        thinking: 0,
        missing: Vec::new(),
        engine_failed,
    }
}

/// Where each of `row`'s values was read: "treatment_mean 5.42, page 7: \"Kelpak 5.42 ± 0.31
/// a\"", one value after another, so a person can find each number in the paper.
pub fn receipts(row: &Row) -> String {
    (super::extract::cited(row).into_iter())
        .filter_map(|(field, c)| {
            let c = c?;
            Some(format!(
                "{field} {}, page {}: \"{}\"",
                c.value, c.page, c.quote
            ))
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// One paper as two readings give it (`two_readings`): `first`'s rows with their checks, each
/// value `second` gives otherwise and each row only one gives flagged, beside `first`'s own first
/// answer. Without `second`, `first` as it is. The errors of both readings are kept.
pub fn paired(paper: &Paper, first: &Extracted, second: Option<&Extracted>) -> Extracted {
    let Some(second) = second else {
        return first.clone();
    };
    let (rows, problems) = two_readings(paper, &first.rows, &second.rows);
    let error = match (&first.error, &second.error) {
        (None, None) => None,
        (a, b) => Some(
            [("first reading", a), ("second reading", b)]
                .iter()
                .filter_map(|(n, e)| e.as_ref().map(|e| format!("{n}: {e}")))
                .collect::<Vec<_>>()
                .join("; "),
        ),
    };
    Extracted {
        rows,
        problems,
        error,
        prompt_tokens: first.prompt_tokens + second.prompt_tokens,
        generated_tokens: first.generated_tokens + second.generated_tokens,
        engine_failed: first.engine_failed || second.engine_failed,
        ..first.clone()
    }
}

/// A row's numbers as code makes them for pooling: the means, SDs and replicates, how each SD was
/// made, and the log response ratio with its variance when both means are positive.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Converted {
    /// Treatment mean, SD and replicates.
    pub treatment: (f64, f64, f64),
    /// Control mean, SD and replicates.
    pub control: (f64, f64, f64),
    /// How the SDs were made: "SD" as printed, "SE x sqrt(n)", or "CV x mean".
    pub sd_from: &'static str,
    /// ln(treatment / control), bias-corrected as metafor's ROM, and its variance.
    pub lnrr: Option<(f64, f64)>,
}

/// `row`'s numbers for pooling, or why it has none: a row with an LSD or no spread needs an SD
/// filled in from the other studies, which is not built yet.
// ponytail: LSD rows need the error df and no-spread rows a pooled CV (convert.rs has both); add
// them when the crop dev set shows how many rows lack an SD
pub fn converted(row: &Row) -> Result<Converted, &'static str> {
    converted_as(row, ci_spreads())
}

/// [`converted`], with intervals read as spreads only when `ci` (`ci_spreads`).
fn converted_as(row: &Row, ci: bool) -> Result<Converted, &'static str> {
    let (m1, sd1, n1, m2, sd2, n2, sd_from) = match row.spread_type {
        SpreadType::Sd | SpreadType::Se => {
            let (t, c) = arms(row).ok_or("a mean, spread or count is missing or not a number")?;
            let from = match row.spread_type {
                SpreadType::Sd => "SD",
                _ => "SE x sqrt(n)",
            };
            (
                t.mean.value,
                sd_of(&t),
                t.n,
                c.mean.value,
                sd_of(&c),
                c.n,
                from,
            )
        }
        SpreadType::Cv => {
            let num = |c: &Option<Cited>| {
                c.as_ref()
                    .and_then(|c| super::extract::printed_value(&c.value))
                    .map(|p| p.value)
            };
            let get = |m, s, n| -> Option<(f64, f64, f64)> {
                let (m, cv, n) = (num(m)?, num(s)?, num(n)?);
                Some((m, sd_from_cv(cv, m).ok()?, n))
            };
            let (t, c) = (
                get(&row.treatment_mean, &row.treatment_spread, &row.treatment_n),
                get(&row.control_mean, &row.control_spread, &row.control_n),
            );
            let ((m1, sd1, n1), (m2, sd2, n2)) = t
                .zip(c)
                .ok_or("a mean, CV or count is missing or not a number")?;
            (m1, sd1, n1, m2, sd2, n2, "CV x mean")
        }
        SpreadType::Ci if !ci => {
            return Err("intervals are read only with LARCH_META_CI=1");
        }
        SpreadType::Ci => {
            let num = |c: &Option<Cited>| {
                c.as_ref()
                    .and_then(|c| super::extract::printed_value(&c.value.replace('\u{2212}', "-")))
                    .map(|p| p.value)
            };
            let ends = |c: &Option<Cited>| {
                let (a, b) = interval(&c.as_ref()?.value)?;
                let end = |v: &str| Printed::parse(&v.replace('\u{2212}', "-")).map(|p| p.value);
                Some((end(a)?, end(b)?))
            };
            let level = ci_level(row).unwrap_or(0.95);
            let get = |m, s, n| -> Option<(f64, f64, f64)> {
                let (m, (lo, hi), n) = (num(m)?, ends(s)?, num(n)?);
                Some((m, sd_from_ci(lo, hi, n, level).ok()?, n))
            };
            let (t, c) = (
                get(&row.treatment_mean, &row.treatment_spread, &row.treatment_n),
                get(&row.control_mean, &row.control_spread, &row.control_n),
            );
            let ((m1, sd1, n1), (m2, sd2, n2)) = t
                .zip(c)
                .ok_or("a mean, interval or count is missing or not a number")?;
            (m1, sd1, n1, m2, sd2, n2, "CI: sqrt(n) x width / 2t")
        }
        SpreadType::Lsd => return Err("the paper gives an LSD, which needs the error df"),
        SpreadType::None => return Err("the paper prints no spread"),
    };
    // Only each arm's own value gives a response ratio: a change from baseline can be zero or
    // negative, and a percent of the control or a median is no arm's mean. Their SDs still come
    // out, as a mean difference of changes needs them.
    let ratio = matches!(row.measure, None | Some(Measure::Mean | Measure::Adjusted));
    let lnrr = ratio
        .then(|| {
            log_response_ratio(&Arms {
                m1,
                sd1,
                n1,
                m2,
                sd2,
                n2,
            })
            .ok()
        })
        .flatten()
        .map(|e| (e.yi, e.vi));
    Ok(Converted {
        treatment: (m1, sd1, n1),
        control: (m2, sd2, n2),
        sd_from,
        lnrr,
    })
}

/// The CSV a spreadsheet opens: one line per final row of `papers`, with its numbers as printed,
/// code's conversions, and its flags.
pub fn csv(papers: &[Extracted]) -> String {
    let quote = |s: &str| format!("\"{}\"", s.replace('"', "\"\""));
    let value = |c: &Option<Cited>| c.as_ref().map_or("", |c| c.value.as_str()).to_owned();
    let mut out = String::from(
        "paper,treatment,control,outcome,site,year,unit,time_point,measure,spread_type,\
         treatment_mean,\
         treatment_spread,treatment_n,control_mean,control_spread,control_n,p_value,treatment_sd,\
         control_sd,sd_from,lnrr,lnrr_variance,flags,note,receipts\n",
    );
    for x in papers {
        for (row, problems) in x.rows.iter().zip(&x.problems) {
            let c = converted(row);
            let (sd1, sd2, from, yi, vi) = match &c {
                Ok(c) => (
                    c.treatment.1.to_string(),
                    c.control.1.to_string(),
                    c.sd_from.to_owned(),
                    c.lnrr.map_or(String::new(), |l| l.0.to_string()),
                    c.lnrr.map_or(String::new(), |l| l.1.to_string()),
                ),
                Err(why) => (
                    String::new(),
                    String::new(),
                    (*why).to_owned(),
                    String::new(),
                    String::new(),
                ),
            };
            let flags: Vec<_> = problems.iter().map(flag).collect();
            let spread = serde_json::to_value(row.spread_type)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            let fields = [
                x.paper.clone(),
                row.treatment.clone(),
                row.control.clone(),
                row.outcome.clone(),
                row.site.clone().unwrap_or_default(),
                row.year.clone().unwrap_or_default(),
                row.unit.clone().unwrap_or_default(),
                row.time_point.clone().unwrap_or_default(),
                row.measure.map_or(String::new(), |m| {
                    serde_json::to_value(m)
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_owned))
                        .unwrap_or_default()
                }),
                spread,
                value(&row.treatment_mean),
                value(&row.treatment_spread),
                value(&row.treatment_n),
                value(&row.control_mean),
                value(&row.control_spread),
                value(&row.control_n),
                value(&row.p_value),
                sd1,
                sd2,
                from,
                yi,
                vi,
                flags.join("; "),
                row.note.clone().unwrap_or_default(),
                receipts(row),
            ];
            let line: Vec<_> = fields.iter().map(|f| quote(f)).collect();
            out.push_str(&line.join(","));
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use larch::{Timings, Usage};
    use serde_json::{Value, json};

    use super::*;
    use crate::folio::Rep;

    /// The scan reader needs no switch: the app opened from Finder gets no environment, so it is on
    /// once installed in the data folder and off (today's OCR) when it is not.
    #[cfg(unix)]
    #[test]
    fn the_scan_reader_is_on_when_installed() {
        if std::env::var_os("LARCH_PADDLE").is_some()
            || std::env::var_os("LARCH_META_SCANS").is_some()
        {
            return;
        }
        let data = tempfile::tempdir().expect("a temp dir");
        assert!(!scans_paddle(data.path()));
        let dir = data.path().join("paddleocr");
        std::fs::create_dir_all(dir.join("venv/bin")).unwrap();
        std::fs::write(dir.join("venv/bin/python"), "").unwrap();
        assert!(
            !scans_paddle(data.path()),
            "a Python with no script is not installed"
        );
        std::fs::write(dir.join("paddle-pages.py"), "").unwrap();
        assert!(scans_paddle(data.path()));
    }

    /// An installed chart reader whose Python fails costs a paper its chart lines, never the
    /// paper: before, `Paper::read` returned the error and the run skipped every PDF.
    #[cfg(unix)]
    #[test]
    fn a_failing_chart_reader_keeps_the_paper() {
        use std::os::unix::fs::PermissionsExt as _;
        if std::env::var_os(charts::ENV).is_some() || std::env::var_os(charts::PYTHON_ENV).is_some()
        {
            return;
        }
        let data = tempfile::tempdir().expect("a temp dir");
        let dir = data.path().join(charts::DIR);
        std::fs::create_dir_all(dir.join("python/bin")).unwrap();
        std::fs::write(dir.join("chart_text.py"), "").unwrap();
        let python = dir.join("python/bin/python3");
        std::fs::write(
            &python,
            "#!/bin/sh\necho 'No module named onnxruntime' >&2\nexit 1\n",
        )
        .unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
        let pdf = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pages/paper-01.pdf");
        let plain = Paper::read(
            tempfile::tempdir().unwrap().path(),
            &pdf,
            0,
            "q",
            false,
            &AtomicBool::new(false),
        )
        .expect("reads with no chart reader");
        let paper = Paper::read(data.path(), &pdf, 0, "q", false, &AtomicBool::new(false))
            .expect("a failing chart reader keeps the paper");
        assert_eq!(paper.doc.text, plain.doc.text);
        let note = paper.charts_note.expect("says why");
        assert!(note.contains("charts were not read"), "{note}");
        assert!(plain.charts_note.is_none());
    }

    #[test]
    fn values_quoted_from_text_ocr_read_are_flagged() {
        let row: Row = serde_json::from_value(row("5.42")).unwrap();
        // Printed text: no flag.
        assert!(from_picture(&row, &paper().doc).is_empty());
        // Page 2's text layer holds the caption and the p; its table is a picture OCR read.
        let methods = "Materials and methods. Each treatment had four replicate plots.\n";
        let caption = "Table 2. Grain yield (t ha-1). Values are means \u{b1} SE; p = 0.23\n";
        let table = "Control 4.87 \u{b1} 0.28 b\nKelpak 5.42 \u{b1} 0.31 a\np = 0.23\n";
        let text = format!("{methods}\u{c}{caption}{}\n{table}\u{c}", ocr::mark(1));
        let doc = source::doc(0, "t.pdf", "", Rep::Pdf, text);
        let found = from_picture(&row, &doc);
        let fields: Vec<&str> = (found.iter())
            .map(|p| match p {
                Problem::FromPicture { field, page: 2 } => *field,
                other => panic!("{other:?}"),
            })
            .collect();
        // The means and spreads from the table; not the p, which the text layer prints too, nor
        // the counts, which neither gives ("(n = 4)": a receipt's problem, not this one's).
        assert_eq!(
            fields,
            [
                "treatment_mean",
                "treatment_spread",
                "control_mean",
                "control_spread"
            ]
        );
        // The same quotes on a page OCR did not read are printed.
        let text = format!(
            "{methods}{}\n{table}\u{c}{caption}{table}\u{c}",
            ocr::mark(0)
        );
        let doc = source::doc(0, "t.pdf", "", Rep::Pdf, text);
        assert!(from_picture(&row, &doc).is_empty());
    }

    #[test]
    fn a_picture_table_s_ocr_words_keep_their_rows() {
        let word = |text: &str, x0: f64, y0: f64| table::Word {
            text: text.into(),
            x0,
            y0,
            x1: x0 + 6.0 * text.len() as f64,
            y1: y0 + 10.0,
        };
        let words = [
            word("Treatment", 50.0, 100.0),
            word("Tunnels", 150.0, 100.0),
            word("Larvae", 250.0, 100.0),
            word("Untreated", 50.0, 115.0),
            word("18.2", 150.0, 115.0),
            word("15.7", 250.0, 115.0),
            word("Aerial", 50.0, 130.0),
            word("14.8", 150.0, 130.0),
            word("9.7", 250.0, 130.0),
        ];
        let md = laid_out(&words).expect("the words line up");
        assert!(md.contains("| Untreated | 18.2 | 15.7 |"), "{md}");
        assert!(md.contains("| Aerial | 14.8 | 9.7 |"), "{md}");
        // Words with no columns that line up keep OCR's lines.
        let loose = [word("Tunnels", 50.0, 100.0), word("were", 90.0, 100.0)];
        assert_eq!(laid_out(&loose), None);
    }

    /// A three-page paper: methods, a results table, and references.
    fn paper() -> Paper {
        let methods = "Materials and methods. Each treatment had four replicate plots, laid out \
                       in randomized complete blocks at one site in 2021.\n";
        let results = "Table 2. Grain yield (t ha-1). Values are means \u{b1} SE (n = 4).\n\
                       Control 4.87 \u{b1} 0.28 b\nKelpak 5.42 \u{b1} 0.31 a\np = 0.23\n";
        let refs = "References\n1. A. Smith. 2001.\n";
        let text = format!("{methods}\u{c}{results}\u{c}{refs}\u{c}");
        Paper {
            doc: source::doc(0, "trial.pdf", "", Rep::Pdf, text),
            cannot_check: vec![],
            cells: vec![],
            tables_note: None,
            charts_note: None,
            charts: None,
            tables: vec![],
            rules: None,
            question: "Biostimulant vs untreated control: grain yield.".into(),
        }
    }

    fn cited(value: &str, page: u32, quote: &str) -> Value {
        json!({"value": value, "page": page, "quote": quote})
    }

    /// The table's row as a model gives it, with the treatment mean as `mean`.
    fn row(mean: &str) -> Value {
        json!({
            "treatment": "Kelpak", "control": "Control", "outcome": "grain yield",
            "site": null, "year": "2021", "unit": "t ha-1", "spread_type": "SE",
            "treatment_mean": cited(mean, 2, "Kelpak 5.42 \u{b1} 0.31 a"),
            "treatment_spread": cited("0.31", 2, "Kelpak 5.42 \u{b1} 0.31 a"),
            "treatment_n": cited("4", 2, "(n = 4)"),
            "control_mean": cited("4.87", 2, "Control 4.87 \u{b1} 0.28 b"),
            "control_spread": cited("0.28", 2, "Control 4.87 \u{b1} 0.28 b"),
            "control_n": cited("4", 2, "(n = 4)"),
            "p_value": cited("0.23", 2, "p = 0.23"),
            "note": null
        })
    }

    fn answer(text: &str) -> Answer {
        Answer {
            session: 1,
            text: text.into(),
            finish: Finish::Eos,
            usage: Usage {
                prompt_tokens: 100,
                completion_tokens: 50,
                cached_tokens: 0,
            },
            timings: Timings::default(),
            thinking: None,
        }
    }

    #[test]
    fn pages_are_numbered_from_one_and_references_go_only_when_too_long() {
        let bytes = |t: &str| t.len() / 4;
        let p = paper();
        let (text, cut) = pages_text(&p.doc, 10_000, &bytes);
        assert!(!cut);
        assert!(
            text.starts_with("[Page 1]\nMaterials and methods."),
            "{text}"
        );
        assert!(text.contains("[Page 2]\nTable 2. Grain yield"), "{text}");
        assert!(text.contains("[Page 3]\nReferences"), "{text}");
        // Too long for the budget: the references go first.
        let short = (bytes(&text) - 5) as u32;
        let (text, cut) = pages_text(&p.doc, short, &bytes);
        assert!(cut);
        assert!(!text.contains("A. Smith"), "{text}");
        assert!(text.contains("Kelpak 5.42"), "{text}");
        let (prompt, _) = prompt(&p, 10_000, &bytes);
        assert!(prompt.starts_with("Question: Biostimulant vs untreated control"));
    }

    #[test]
    fn chart_lines_never_push_out_a_printed_table() {
        let bytes = |t: &str| t.len() / 4;
        let text = "Title: yield rose 9.1%.\n\u{c}Fig. 2. Yield by year.\n\u{c}Table 2. Yield 5.42 \u{b1} \
                    0.31 and 4.87 \u{b1} 0.28.\n\u{c}References\n1. A. Smith. Yield. 2001.\n\u{c}";
        let marks = (0..40)
            .map(|i| format!("[p2.c0.0.m{i}] C: {i}.5 \u{b1} 0.1"))
            .collect();
        let charts = charts::ChartLines::from([(2, marks)]);
        let doc = |t: &str| source::doc(0, "t.pdf", "", Rep::Pdf, t.to_owned());
        let plain = doc(text);
        let charted = doc(&charts::with_charts(text, &charts));
        let (whole, _) = pages_text(&plain, 100_000, &bytes);
        // Room for every page's text but not the chart lines: the same pages as without charts.
        let room = bytes(&whole) as u32 - 1;
        let (got, cut) = pages_text(&charted, room, &bytes);
        assert_eq!((got.clone(), cut), pages_text(&plain, room, &bytes));
        assert!(got.contains("Table 2") && !got.contains("[p2.c0"), "{got}");
        // Room for the chart lines once the references go: they come back on their page.
        let (all, _) = pages_text(&charted, 100_000, &bytes);
        let (got, cut) = pages_text(&charted, bytes(&all) as u32 - 1, &bytes);
        assert!(cut && !got.contains("A. Smith"), "{got}");
        assert!(
            got.contains("[p2.c0.0.m39]") && got.contains("Table 2"),
            "{got}"
        );
    }

    #[test]
    fn a_page_keeps_the_charts_that_fit() {
        let bytes = |t: &str| t.len() / 4;
        let text = "Title: yield rose 9.1%.\n\u{c}Fig. 2. Yield and height.\n\u{c}Table 2. Yield 5.42 \
                    \u{b1} 0.31.\n\u{c}References\n1. A. Smith. Yield. 2001.\n\u{c}";
        let yield_ = [
            "[p2.c0.0 chart] Yield (t/ha)".to_owned(),
            "[p2.c0.0.m0] C: 4.5 \u{b1} 0.1".into(),
        ];
        let height: Vec<String> = (0..40)
            .map(|i| format!("[p2.c0.1.m{i}] C: {i}.5 \u{b1} 0.1"))
            .collect();
        let charts = charts::ChartLines::from([(2, [&yield_[..], &height[..]].concat())]);
        let doc = |t: &str| source::doc(0, "t.pdf", "", Rep::Pdf, t.to_owned());
        let charted = doc(&charts::with_charts(text, &charts));
        let (whole, _) = pages_text(&doc(text), 100_000, &bytes);
        // Room for the text and the small yield chart once the references go, not the height one.
        let room = (bytes(&whole) + yield_.join("\n").len() / 4) as u32;
        let (got, cut) = pages_text(&charted, room, &bytes);
        assert!(cut && !got.contains("A. Smith"), "{got}");
        assert!(
            got.contains(&format!("{}\n\nFig. 2", yield_.join("\n"))),
            "{got}"
        );
        assert!(
            !got.contains("[p2.c0.1") && got.contains("Table 2"),
            "{got}"
        );
    }

    #[test]
    fn a_chart_takes_the_place_of_a_page_with_no_results() {
        let bytes = |t: &str| t.len() / 4;
        let intro = "Introduction. Biostimulants are used more and more. ".repeat(20);
        let text = format!(
            "Title: yield rose 9.1%.\n\u{c}{intro}\n\u{c}Fig. 2. Yield by year.\n\u{c}Table 2. \
             Yield 5.42 \u{b1} 0.31.\n\u{c}Methods: four replicates.\n\u{c}References\n1. A. \
             Smith. 2001.\n\u{c}"
        );
        let marks: Vec<String> = (0..20)
            .map(|i| format!("[p3.c0.0.m{i}] C: {i}.5 \u{b1} 0.1"))
            .collect();
        let charts = charts::ChartLines::from([(3, marks.clone())]);
        let doc = |t: &str| source::doc(0, "t.pdf", "", Rep::Pdf, t.to_owned());
        let charted = doc(&charts::with_charts(&text, &charts));
        let (whole, _) = pages_text(&doc(&text), 100_000, &bytes);
        // Room for every page's text, or for the chart in place of the introduction.
        let (got, cut) = pages_text(&charted, bytes(&whole) as u32, &bytes);
        assert!(cut && got.contains("[p3.c0.0.m19]"), "{got}");
        assert!(!got.contains("Introduction"), "{got}");
        for kept in ["[Page 1]\nTitle", "Table 2", "[Page 5]\nMethods"] {
            assert!(got.contains(kept), "{kept}: {got}");
        }
        // A page with a table, results or the design is never left out for a chart.
        let table = format!("Table 1. Soil. {}\n", "pH 6.1, ".repeat(60));
        let text = text.replace(&intro, &table);
        let (whole, _) = pages_text(&doc(&text), 100_000, &bytes);
        let charted = doc(&charts::with_charts(&text, &charts));
        let (got, _) = pages_text(&charted, bytes(&whole) as u32, &bytes);
        assert!(
            got.contains("Table 1. Soil") && !got.contains("[p3.c0"),
            "{got}"
        );
        assert!(!spare_for_chart("Methods: plots in four replicates.", 20));
        assert!(!spare_for_chart("Yield was 1.1, 2.2 and 3.3 t/ha.", 2));
        assert!(!spare_for_chart("Table 3. Yield 1.1 and 2.2 t/ha.", 20));
        assert!(spare_for_chart("Yield was 1.1, 2.2 and 3.3 t/ha.", 20));
    }

    #[test]
    fn the_pages_with_fewest_results_go_next() {
        let bytes = |t: &str| t.len() / 4;
        let intro = "Introduction. Biostimulants are used more and more. ".repeat(20);
        let text = format!(
            "Title and abstract: yield rose 9.1%.\n\u{c}{intro}\n\u{c}Table 2. Yield 5.42 \u{b1} 0.31 \
             and 4.87 \u{b1} 0.28.\n\u{c}Methods: four replicates.\n\u{c}References\n1. A. Smith. \
             2001.\n\u{c}"
        );
        let doc = source::doc(0, "t.pdf", "", Rep::Pdf, text);
        let (all, _) = pages_text(&doc, 100_000, &bytes);
        let (text, cut) = pages_text(&doc, (bytes(&all) - intro.len() / 4 + 30) as u32, &bytes);
        assert!(cut);
        assert!(
            text.contains("[Page 2]\n(Left out to fit: this page has few result numbers.)"),
            "{text}"
        );
        for kept in ["[Page 1]\nTitle", "[Page 3]\nTable 2", "[Page 4]\nMethods"] {
            assert!(text.contains(kept), "{kept}: {text}");
        }
        assert!(
            !text.contains("A. Smith") && !text.contains("[Page 5]"),
            "{text}"
        );
    }

    #[test]
    fn the_context_holds_two_answers_with_their_thinking() {
        // The measured runs' room, without an outline turn's (`outline`).
        if outline() {
            return;
        }
        let answer = answer_tokens(32_768);
        assert_eq!(answer, 6_553);
        assert_eq!(
            page_tokens(32_768, 300, 0),
            32_768 - 300 - 2 * answer - FEEDBACK_TOKENS
        );
        assert_eq!(
            page_tokens(32_768, 300, 0) - page_tokens(32_768, 300, 2_048),
            4_096
        );
        assert_eq!(answer_tokens(131_072), ANSWER_TOKENS);
        assert_eq!(page_tokens(4_096, 300, 4_096), 0);
    }

    /// Thinking takes what the pages leave and never shrinks them: a short paper thinks up to the
    /// most, a long one less, and one that leaves too little reads with thinking off.
    #[test]
    fn thinking_takes_the_room_the_pages_leave() {
        // The measured runs' room, without an outline turn's (`outline`).
        if outline() {
            return;
        }
        let (ctx, system) = (32_768, 300);
        let pages = page_tokens(ctx, system, 0);
        let left = |prompt: u32| pages - prompt - CLOSE_TOKENS;
        assert_eq!(thinking_tokens(ctx, system, 1_000, 16_000), 16_000);
        assert_eq!(thinking_tokens(ctx, system, 7_000, 16_000), left(7_000));
        assert_eq!(thinking_tokens(ctx, system, pages - 2_000, 16_000), 1_936);
        assert_eq!(thinking_tokens(ctx, system, pages - 1_000, 16_000), 0);
        assert_eq!(thinking_tokens(ctx, system, pages, 16_000), 0);
        assert_eq!(thinking_tokens(ctx, system, 1_000, 0), 0);
        // A context that holds the most beside full pages gives it whole.
        assert_eq!(thinking_tokens(131_072, system, 60_000, 16_000), 16_000);
    }

    /// Without the switch a reading's pages fill the context, so a long paper thinks no more at
    /// 64K than at 32K. With it, a 64K reading keeps its budget and still gets more pages than a
    /// 32K one; at 32K, and with thinking off, nothing changes.
    #[test]
    fn a_bigger_context_keeps_the_thinking_budget_only_with_the_switch() {
        let (system, most) = (300, 16_000);
        let think = |ctx: u32, pages: u32| thinking_tokens(ctx, system, pages, most);
        for ctx in [32_768, 65_536, 131_072] {
            let all = page_tokens(ctx, system, 0);
            assert_eq!(reading_pages_as(ctx, system, most, false), all);
            assert_eq!(reading_pages_as(ctx, system, 0, true), all);
        }
        assert_eq!(think(65_536, page_tokens(65_536, system, 0)), 0);
        assert_eq!(
            reading_pages_as(32_768, system, most, true),
            page_tokens(32_768, system, 0)
        );
        let pages = reading_pages_as(65_536, system, most, true);
        assert!(pages > page_tokens(MIN_CONTEXT, system, 0), "{pages}");
        assert_eq!(think(65_536, pages), most);
        // Between the two, the pages never fall below a 32K reading's.
        assert_eq!(
            reading_pages_as(40_000, system, most, true),
            page_tokens(MIN_CONTEXT, system, 0)
        );
    }

    #[test]
    fn a_right_answer_gets_no_feedback() {
        let text = serde_json::to_string(&json!([row("5.42")])).unwrap();
        assert_eq!(retry_for(&paper(), &answer(&text)), None);
    }

    #[test]
    fn a_mistyped_value_gets_feedback_with_its_place() {
        let text = serde_json::to_string(&json!([row("5.24")])).unwrap();
        let fb = retry_for(&paper(), &answer(&text)).expect("feedback");
        assert!(fb.contains("Row 1 (Kelpak vs Control, 2021)"), "{fb}");
        assert!(
            fb.contains("treatment_mean \"5.24\" is not in your quote on page 2"),
            "{fb}"
        );
    }

    /// A list the token limit cut off is asked for its rest, and the two are one answer.
    #[test]
    fn a_cut_list_is_continued_and_joined() {
        let p = paper();
        // Rows of one comparison in years from 2019: the list's own, then those after it.
        let whole_in = |year: usize| {
            let mut r = row("5.42");
            r["year"] = json!(year.to_string());
            serde_json::to_string_pretty(&r).unwrap()
        };
        let (whole, next) = (whole_in(2021), whole_in(2022));
        let cut = |rows: usize| {
            let mut text = String::from("Table 2 holds the yields.\n```json\n[\n");
            for k in 0..rows {
                text.push_str(&whole_in(2019 + k));
                text.push_str(",\n");
            }
            text.push_str(&whole[..whole.len() / 2]);
            Answer {
                finish: Finish::Length,
                ..answer(&text)
            }
        };
        let fb = retry_for(&p, &cut(2)).expect("a turn for the rest");
        assert!(fb.starts_with("Your list was cut off"), "{fb}");
        assert!(fb.contains("after Row 2 (Kelpak vs Control"), "{fb}");
        assert!(fb.contains("from Row 3 to the last"), "{fb}");
        let rest = format!("[{whole}]");
        let x = judged(&p, false, &[cut(2), answer(&rest)], None);
        assert_eq!(x.first.as_ref().map(Vec::len), Ok(3));
        assert_eq!(x.rows.len(), 3);
        // A rest that starts again from the list's first row, even under another name for its
        // treatment, gives each comparison once (PR 118 review, finding 1: 2 rows became 3).
        let t2 = whole_in(2019).replace("\"Kelpak\"", "\"T2\"");
        let again = format!("[{t2}, {}, {whole}]", whole_in(2020));
        let x = judged(&p, false, &[cut(2), answer(&again)], None);
        let years: Vec<_> = (x.rows.iter())
            .map(|r| r.year.as_deref().unwrap())
            .collect();
        assert_eq!(years, ["2019", "2020", "2021"]);
        assert_eq!(x.rows[0].treatment, "Kelpak");
        assert!(x.error.is_none(), "{:?}", x.error);
        assert!(
            x.feedback
                .is_some_and(|f| f.starts_with("Your list was cut off"))
        );
        // A rest that is cut too keeps its whole rows, and says so.
        let rest_cut = Answer {
            finish: Finish::Length,
            ..answer(&format!(
                "```json\n[\n{whole},\n{}",
                &next[..next.len() / 2]
            ))
        };
        let x = judged(&p, false, &[cut(2), rest_cut], None);
        assert_eq!(x.rows.len(), 3);
        let e = x.error.expect("a note");
        assert!(e.contains("cut off at the token limit too"), "{e}");
        // The note says rows may be missing, and where the list stops.
        assert!(e.starts_with(ROWS_MAY_BE_MISSING), "{e}");
        assert!(
            e.contains(
                "The last whole row it holds is Kelpak vs Control, grain yield, 2021, on page 2;"
            ),
            "{e}"
        );
        // A cut list with no turn for its rest says so too.
        let x = judged(&p, false, &[cut(2)], None);
        assert!(
            (x.error.as_deref())
                .is_some_and(|e| e.starts_with("rows may be missing: the list was cut off")),
            "{:?}",
            x.error
        );
        // A rest that goes on with the next object and leaves out the list's `[` is joined too.
        let bare = format!("```json\n  {whole},\n  {next}\n]\n```");
        let x = judged(&p, false, &[cut(2), answer(&bare)], None);
        assert_eq!(x.rows.len(), 4);
        assert!(x.error.is_none(), "{:?}", x.error);
        // A broken object in it keeps the rows before it, and says the rest was read in part.
        let broken = format!("  {whole},\n  {{\"treatment\": Kelpak}},\n  {whole}\n]");
        let x = judged(&p, false, &[cut(2), answer(&broken)], None);
        assert_eq!(x.rows.len(), 3);
        assert!(
            x.error
                .as_deref()
                .is_some_and(|e| e.contains("only in part")),
            "{:?}",
            x.error
        );
        let bare_cut = Answer {
            finish: Finish::Length,
            ..answer(&format!("  {whole},\n  {}", &whole[..whole.len() / 2]))
        };
        let x = judged(&p, false, &[cut(2), bare_cut], None);
        assert_eq!(x.rows.len(), 3);
        assert!(
            x.error
                .is_some_and(|e| e.contains("cut off at the token limit too"))
        );
        // A cut reply with no whole row is still asked for the whole list.
        let none = Answer {
            finish: Finish::Length,
            ..answer("[{\"treatment\": \"Kel")
        };
        let fb = retry_for(&p, &none).expect("feedback");
        assert!(fb.starts_with("Your answer could not be read"), "{fb}");
    }

    /// A list still short after its rest turn goes on in a fresh reading: its turn shows the
    /// reading's own turn, then the last rows' labels with their pages, and asks for the rows after
    /// them; what it gives is joined on without the rows it repeats, and its note stands.
    #[test]
    fn a_short_list_goes_on_in_a_rest_reading() {
        let p = paper();
        let year = |y: &str| {
            let mut r = row("5.42");
            r["year"] = json!(y);
            r
        };
        let list = |years: &[&str], cut: bool| {
            let rows: Vec<String> = (years.iter())
                .map(|y| serde_json::to_string_pretty(&year(y)).unwrap())
                .collect();
            let text = match cut {
                true => format!("[\n{},\n{}", rows.join(",\n"), &rows[0][..20]),
                false => format!("[\n{}\n]", rows.join(",\n")),
            };
            Answer {
                finish: if cut { Finish::Length } else { Finish::Eos },
                ..answer(&text)
            }
        };
        let mut x = judged(
            &p,
            false,
            &[list(&["2019", "2020"], true), list(&["2021"], true)],
            None,
        );
        assert!(is_short(&x), "{:?}", x.error);
        let count = |t: &str| t.len() / 4;
        let turn = rest_prompt("Question: yield.\n\n[Page 2]\nTable 2", &x.rows, &count);
        assert!(turn.starts_with("Question: yield.\n\n[Page 2]\nTable 2\n\nAn earlier answer"));
        assert!(
            turn.contains("gave 3 rows, and the token limit cut it off"),
            "{turn}"
        );
        assert!(
            turn.contains("\n- Kelpak vs Control, grain yield, 2021 (page 2)\n"),
            "{turn}"
        );
        assert!(
            turn.ends_with("Leave out every row listed above."),
            "{turn}"
        );
        assert!(!turn.contains("are left out here"), "{turn}");
        // Labels past the budget show only the last rows, and say how many come before.
        let many: Vec<Row> = (0..200).map(|_| x.rows[0].clone()).collect();
        let turn = rest_prompt("Question: yield.", &many, &count);
        let shown = turn.matches("\n- Kelpak").count();
        assert!(shown > 0 && shown < 200, "{shown}");
        assert!(turn.contains(&format!("The first {} rows are left out here", 200 - shown)));
        // A rest that gives the list's last row again and one new row adds only the new one, and
        // the list is whole.
        let rest = judged(&p, false, &[list(&["2021", "2022"], false)], None);
        assert!(go_on(&mut x, rest));
        let years: Vec<_> = (x.rows.iter())
            .map(|r| r.year.as_deref().unwrap())
            .collect();
        assert_eq!(years, ["2019", "2020", "2021", "2022"]);
        assert_eq!(x.problems.len(), 4);
        assert!(x.error.is_none(), "{:?}", x.error);
        // A rest that is short too says where the list now stops; one that adds nothing changes
        // nothing.
        let rest = judged(&p, false, &[list(&["2023"], true)], None);
        assert!(go_on(&mut x, rest));
        assert!(is_short(&x));
        assert!((x.error.as_deref()).is_some_and(|e| e.contains("grain yield, 2023, on page 2")));
        let before = x.error.clone();
        let rest = judged(&p, false, &[answer("[]")], None);
        assert!(!go_on(&mut x, rest));
        assert_eq!((x.rows.len(), &x.error), (5, &before));
    }

    /// A turn that spent its whole limit thinking is told so, and when the whole list it then
    /// gives is cut too, its whole rows are kept.
    #[test]
    fn a_turn_that_thought_to_the_limit_is_asked_again_and_its_cut_list_kept() {
        let p = paper();
        let thought = Answer {
            finish: Finish::Length,
            thinking: Some("Table 2 has ...".into()),
            ..answer("")
        };
        let fb = retry_for(&p, &thought).expect("feedback");
        assert!(
            fb.starts_with("Your thinking reached the token limit"),
            "{fb}"
        );
        let whole = serde_json::to_string_pretty(&row("5.42")).unwrap();
        let cut = Answer {
            finish: Finish::Length,
            ..answer(&format!("[\n{whole},\n{whole},\n{}", &whole[..20]))
        };
        let x = judged(&p, false, &[thought.clone(), cut], None);
        assert!(x.first.is_err());
        assert_eq!(x.rows.len(), 2);
        assert!(
            x.error
                .as_deref()
                .is_some_and(|e| e.contains("after 2 whole rows")),
            "{:?}",
            x.error
        );
        // A whole list after it is used as it is.
        let list = serde_json::to_string(&json!([row("5.42")])).unwrap();
        let x = judged(&p, false, &[thought, answer(&list)], None);
        assert_eq!(x.rows.len(), 1);
        assert!(x.error.is_none(), "{:?}", x.error);
    }

    #[test]
    fn an_unreadable_answer_gets_its_parse_error() {
        let fb = retry_for(&paper(), &answer("[{\"treatment\": 3}]")).expect("feedback");
        assert!(fb.starts_with("Your answer could not be read"), "{fb}");
        assert!(fb.contains("every key the instructions list"), "{fb}");
        // In a row's terms, never a worker's facts, and naming the broken line.
        let mut bare = serde_json::to_string_pretty(&json!([row("5.42")])).unwrap();
        bare = bare.replace("\"spread_type\": \"SE\"", "\"spread_type\": none");
        let fb = retry_for(
            &paper(),
            &answer(&format!("Table 2.\n```json\n{bare}\n```")),
        )
        .unwrap();
        assert!(!fb.contains("claim"), "{fb}");
        assert!(fb.contains("in the line \"spread_type\": none,"), "{fb}");
    }

    /// A value given alone, as text or a number, is read with page 0 and kept, and the feedback
    /// asks for its page and quote: `"treatment_n": "456"` and `"p_value": "<0.001"` lost two
    /// papers' whole lists (Mac, held-out run, 30 Dec).
    #[test]
    fn a_value_given_alone_is_kept_and_asked_for_its_page() {
        let mut r = row("5.42");
        r["treatment_n"] = json!("4");
        r["control_n"] = json!(4);
        r["p_value"] = json!("<0.001");
        let a = answer(&serde_json::to_string(&json!([r])).unwrap());
        let rows = rows_of(&a).expect("the list is read");
        let alone = |c: &Option<Cited>| {
            c.as_ref()
                .map(|c| (c.value.clone(), c.page, c.quote.clone()))
        };
        assert_eq!(
            alone(&rows[0].treatment_n),
            Some(("4".into(), 0, String::new()))
        );
        assert_eq!(
            alone(&rows[0].control_n),
            Some(("4".into(), 0, String::new()))
        );
        assert_eq!(
            alone(&rows[0].p_value),
            Some(("<0.001".into(), 0, String::new()))
        );
        // The values the row cites in full still hold.
        assert_eq!(rows[0].treatment_mean.as_ref().map(|c| c.page), Some(2));
        let fb = retry_for(&paper(), &a).expect("feedback");
        assert!(fb.contains("treatment_n \"4\" came alone"), "{fb}");
        assert!(fb.contains("p_value \"<0.001\" came alone"), "{fb}");
        let flags: Vec<String> = checks(&paper(), &rows[0]).iter().map(flag).collect();
        assert!(
            flags.contains(&"control_n 4 has no page or quote".to_string()),
            "{flags:?}"
        );
        // A value of null in the asked form, or a value of another type, is still unreadable.
        for bad in [
            json!({"value": null, "page": 2, "quote": "n = 4"}),
            json!(true),
        ] {
            let mut r = row("5.42");
            r["treatment_n"] = bad;
            let a = answer(&serde_json::to_string(&json!([r])).unwrap());
            assert!(rows_of(&a).is_err());
        }
    }

    /// A spread type of null reads as none, so the list is read; a row without the key is not.
    #[test]
    fn a_spread_type_of_null_reads_as_none() {
        let mut r = row("5.42");
        r["spread_type"] = Value::Null;
        let rows = rows_of(&answer(&serde_json::to_string(&json!([r])).unwrap()))
            .expect("the list is read");
        assert_eq!(rows[0].spread_type, SpreadType::None);
        assert_eq!(rows[0].treatment_mean.as_ref().map(|c| c.page), Some(2));
        r.as_object_mut().unwrap().remove("spread_type");
        let a = answer(&serde_json::to_string(&json!([r])).unwrap());
        assert!(rows_of(&a).is_err());
    }

    /// A spread type reads by its usual names; an interval of another level or an unknown name
    /// does not, and the error names the list's own failure, not a bracket in a quote before it.
    #[test]
    fn spread_types_read_by_their_usual_names() {
        for (name, want) in [
            ("95% CI", SpreadType::Ci),
            ("sd", SpreadType::Sd),
            ("± SD", SpreadType::Sd),
            ("s.d.", SpreadType::Sd),
            ("SEM", SpreadType::Se),
            ("standard error", SpreadType::Se),
            ("None", SpreadType::None),
            // As a crop table's note names them (PMC8189154 "mean ± SE, n = 4").
            ("mean ± SE", SpreadType::Se),
            ("SE (n = 4)", SpreadType::Se),
            ("Mean ± SE, n = 4", SpreadType::Se),
            ("Standard error (SE)", SpreadType::Se),
            ("standard error of mean", SpreadType::Se),
            ("Mean ± SD", SpreadType::Sd),
            ("LSD0.05", SpreadType::Lsd),
            ("LSD (P < 0.05)", SpreadType::Lsd),
            ("LSD (p≤0.05)", SpreadType::Lsd),
            ("LSD 5%", SpreadType::Lsd),
        ] {
            let mut r = row("5.42");
            r["spread_type"] = json!(name);
            let rows = rows_of(&answer(&serde_json::to_string(&json!([r])).unwrap()))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(rows[0].spread_type, want, "{name}");
        }
        for name in ["90% CI", "IQR", "CI (90%)", "LSD 10%", "SD or SE", "range"] {
            let mut r = row("5.42");
            r["spread_type"] = json!(name);
            let mut cost = row("5.42");
            cost["note"] = json!("cost AUD$0.63 [0.58–0.67]/100 g");
            let list = serde_json::to_string_pretty(&json!([r, cost])).unwrap();
            let text = format!("The cost was AUD$0.63 [0.58–0.68]/100 g.\n\n```json\n{list}\n```");
            let e = rows_of(&answer(&text)).expect_err(name);
            assert!(
                e.contains(&format!("unknown spread_type \"{name}\"")),
                "{e}"
            );
        }
    }

    /// A measure reads by its name in any case and by its usual names; an unknown one does not.
    #[test]
    fn measures_read_by_their_usual_names() {
        for (name, want) in [
            ("mean", Measure::Mean),
            ("Mean", Measure::Mean),
            ("Adjusted mean", Measure::Adjusted),
            ("least-squares mean", Measure::Adjusted),
            ("Change from baseline", Measure::Change),
            ("Percent", Measure::Percent),
        ] {
            let mut r = row("5.42");
            r["measure"] = json!(name);
            let rows = rows_of(&answer(&serde_json::to_string(&json!([r])).unwrap()))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(rows[0].measure, Some(want), "{name}");
        }
        let mut r = row("5.42");
        r["measure"] = Value::Null;
        let rows = rows_of(&answer(&serde_json::to_string(&json!([r])).unwrap())).unwrap();
        assert_eq!(rows[0].measure, None);
        r["measure"] = json!("ratio of means");
        let e = rows_of(&answer(&serde_json::to_string(&json!([r])).unwrap())).unwrap_err();
        assert!(e.contains("unknown measure \"ratio of means\""), "{e}");
    }

    /// Two readings pair their rows by label, flag each value they give otherwise, and keep the
    /// rows only one gave, flagged.
    #[test]
    fn two_readings_flag_what_they_give_otherwise() {
        let p = paper();
        let a: Row = serde_json::from_value(row("5.42")).unwrap();
        let mut other = a.clone();
        other.treatment_mean.as_mut().unwrap().value = "5.24".into();
        other.treatment = "Kelpak (1 L/ha)".into();
        let mut straw = a.clone();
        straw.outcome = "straw yield".into();
        let (rows, problems) = two_readings(&p, std::slice::from_ref(&a), &[straw, other]);
        assert_eq!(rows.len(), 2);
        assert!(problems[0].contains(&Problem::ReadingsDiffer {
            field: "treatment_mean",
            other: "\"5.24\"".into()
        }));
        assert_eq!(rows[1].outcome, "straw yield");
        assert!(problems[1].contains(&Problem::OneReading));
        // Readings that agree add no flag.
        let (_, problems) = two_readings(&p, std::slice::from_ref(&a), std::slice::from_ref(&a));
        assert_eq!(problems, [checks(&p, &a)]);
    }

    /// A comparison that the second reading names otherwise ("T2", the paper's code for
    /// Kelpak) but gives with the same numbers is one row, paired by its numbers, with the other
    /// name flagged; given twice by the second reading, it is still one row. Pooled as two, it
    /// counted twice and its SE fell from 0.0811 to 0.0573 (PR 118 review, finding 1).
    #[test]
    fn two_readings_pair_one_comparison_named_two_ways_by_its_numbers() {
        let p = paper();
        let a: Row = serde_json::from_value(row("5.42")).unwrap();
        let mut t2 = a.clone();
        t2.treatment = "T2".into();
        let (rows, problems) =
            two_readings(&p, std::slice::from_ref(&a), std::slice::from_ref(&t2));
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert!(
            !problems[0].contains(&Problem::OneReading),
            "{:?}",
            problems[0]
        );
        assert!(problems[0].contains(&Problem::ReadingsDiffer {
            field: "treatment",
            other: "\"T2\"".into()
        }));
        let (rows, _) = two_readings(&p, std::slice::from_ref(&a), &[a.clone(), t2.clone()]);
        assert_eq!(rows.len(), 1, "{rows:?}");
        // Another outcome, or the same numbers in another year, is another comparison.
        let mut straw = t2.clone();
        straw.outcome = "straw yield".into();
        let mut later = t2;
        later.year = Some("2022".into());
        let (rows, _) = two_readings(&p, std::slice::from_ref(&a), &[straw, later]);
        assert_eq!(rows.len(), 3, "{rows:?}");
    }

    /// A value the first reading left empty and the paired second gives is filled in, flagged
    /// as the readings differing; a value the first gave is never replaced.
    #[test]
    fn two_readings_fill_what_the_first_left_empty() {
        let p = paper();
        let mut a: Row = serde_json::from_value(row("5.42")).unwrap();
        let other = a.clone();
        a.control_mean = None;
        a.treatment_spread = None;
        a.control_spread = None;
        a.spread_type = SpreadType::None;
        let mut b = other.clone();
        b.treatment_mean.as_mut().unwrap().value = "5.24".into();
        let (rows, problems) = two_readings(&p, std::slice::from_ref(&a), std::slice::from_ref(&b));
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].treatment_mean.as_ref().unwrap().value, "5.42");
        assert_eq!(rows[0].control_mean, other.control_mean);
        assert_eq!(rows[0].treatment_spread, other.treatment_spread);
        assert_eq!(rows[0].spread_type, other.spread_type);
        for (field, value) in [("treatment_mean", "\"5.24\""), ("control_mean", "\"")] {
            assert!(
                problems[0]
                    .iter()
                    .any(|q| matches!(q, Problem::ReadingsDiffer { field: f, other }
                    if *f == field && other.starts_with(value))),
                "{field}: {:?}",
                problems[0]
            );
        }
    }

    /// A year given as a number is read as its text.
    #[test]
    fn a_year_may_come_as_a_number() {
        let mut r = row("5.42");
        r["year"] = json!(2012);
        let r: Row = serde_json::from_value(r).unwrap();
        assert_eq!(r.year.as_deref(), Some("2012"));
        let mut r = row("5.42");
        r.as_object_mut().unwrap().remove("site");
        let r: Row = serde_json::from_value(r).unwrap();
        assert_eq!(r.site, None);
    }

    /// A model held to no grammar (thinking on, or a server whose format it cannot follow) knows
    /// a row's keys only from the instructions: without them m18 wrote its own (dose,
    /// treatment_spread_type, no control) and no row could be read (Mac, 28 Dec).
    #[test]
    fn the_instructions_list_every_key_of_a_row_in_its_order() {
        for (pick, system) in [(false, SYSTEM), (true, SYSTEM_PICK)] {
            let schema = crate::meta_analysis::extract::row_schema_for(pick);
            let keys: Vec<&str> = (schema["required"].as_array().unwrap().iter())
                .map(|k| k.as_str().unwrap())
                .collect();
            let listed = system.replace('\n', " ");
            assert!(listed.contains(&keys.join(", ")), "{listed}");
        }
    }

    /// Field trials mark each arm's mean with letters (a, b, ab). Told only "p value or
    /// significance mark", m18 thinking put them in p_value on all 32 such rows of two crop papers
    /// ("a", "SE1 = b, CK = ba (...)"), so each failed as not a number and cost a feedback turn
    /// (Mac, arm C, 29 Dec). The letters stay in the means' quotes, where code can read them.
    #[test]
    fn the_instructions_keep_letters_out_of_p_value() {
        for system in [SYSTEM, SYSTEM_PICK] {
            let listed = system.replace('\n', " ");
            assert!(listed.contains("Letters after means (a, b, ab) mark each arm, not a p value"));
            assert!(listed.contains("give null for p_value when the paper prints no p"));
        }
    }

    #[test]
    fn a_replicate_count_given_once_is_each_arms_n() {
        // With "null when the paper gives only a total", m18 left the replicate n empty on new
        // crop studies whose methods give it once for all plots (Mac, wider dev set, 30 Dec).
        let listed = SYSTEM_PICK.replace('\n', " ");
        assert!(listed.contains("A replicate count the methods give once for every treatment"));
        assert!(
            listed.contains("null only when the paper gives one total that several arms share")
        );
    }

    #[test]
    fn an_arms_own_rate_in_percent_is_its_mean() {
        // m18 with the measure rule read "rate rose from 11.5% to 13.6%" as a percent of the
        // control and left both means empty (Mac, pick-r1, PMC3195393 row 1, 30 Dec).
        let listed = SYSTEM_PICK.replace('\n', " ");
        assert!(listed.contains("printed in percent (germination, disease incidence"));
        assert!(listed.contains("\"percent\" is only a value stated relative to the control"));
    }

    #[test]
    fn judged_keeps_both_answers_and_checks_the_second() {
        let p = paper();
        let mut other = row("5.42");
        other["outcome"] = json!("straw yield");
        let wrong = serde_json::to_string(&json!([other, row("5.24")])).unwrap();
        // The feedback names only the second row, and the second answer gives it alone.
        let right = serde_json::to_string(&json!([row("5.42")])).unwrap();
        let x = judged(&p, false, &[answer(&wrong), answer(&right)], None);
        let fb = x.feedback.as_deref().unwrap();
        assert!(
            fb.contains("only these 1 rows, in this order: Row 2."),
            "{fb}"
        );
        assert!(x.first_problems[1].iter().any(Problem::sure));
        assert!(
            !x.problems.iter().flatten().any(Problem::sure),
            "{:?}",
            x.problems
        );
        assert_eq!(x.rows.len(), 2);
        assert_eq!(x.rows[0].outcome, "straw yield");
        assert_eq!(x.rows[1].treatment_mean.as_ref().unwrap().value, "5.42");
        assert_eq!((x.prompt_tokens, x.generated_tokens), (200, 100));
        // A second answer that fails the same check keeps the first's row.
        let same = serde_json::to_string(&json!([row("5.25")])).unwrap();
        let x = judged(&p, false, &[answer(&wrong), answer(&same)], None);
        assert_eq!(x.rows[1].treatment_mean.as_ref().unwrap().value, "5.24");
        assert_eq!(x.kept_first, [1]);
        // A second answer of another length keeps the first's rows, and says so.
        let two = serde_json::to_string(&json!([row("5.42"), row("5.42")])).unwrap();
        let x = judged(&p, false, &[answer(&wrong), answer(&two)], None);
        assert_eq!(x.rows[1].treatment_mean.as_ref().unwrap().value, "5.24");
        assert!(
            x.error
                .is_some_and(|e| e.contains("gave 2 rows for the 1 named"))
        );
        // A second answer that cannot be read keeps the first's rows, and says so.
        let x = judged(&p, false, &[answer(&wrong), answer("[{")], None);
        assert_eq!(x.rows[1].treatment_mean.as_ref().unwrap().value, "5.24");
        assert!(x.error.is_some_and(|e| e.contains("after feedback")));
        // A first answer that could not be read: the second is the whole list.
        let x = judged(&p, false, &[answer("[{"), answer(&right)], None);
        assert_eq!(x.rows.len(), 1);
        // No answer at all.
        let x = judged(&p, false, &[], Some(EngineError::Cancelled));
        assert!(x.first.is_err() && x.rows.is_empty());
    }

    #[test]
    fn conversions_say_how_the_sd_was_made() {
        let r: Row = serde_json::from_value(row("5.42")).unwrap();
        let c = converted(&r).unwrap();
        assert_eq!(c.sd_from, "SE x sqrt(n)");
        assert!((c.treatment.1 - 0.62).abs() < 1e-12 && (c.control.1 - 0.56).abs() < 1e-12);
        // ln(5.42 / 4.87) + (0.62²/(4·5.42²) − 0.56²/(4·4.87²)) / 2, as metafor's ROM.
        let (r1, r2) = (
            0.62f64.powi(2) / (4.0 * 5.42f64.powi(2)),
            0.56f64.powi(2) / (4.0 * 4.87f64.powi(2)),
        );
        let (yi, vi) = c.lnrr.unwrap();
        assert!((yi - ((5.42f64 / 4.87).ln() + (r1 - r2) / 2.0)).abs() < 1e-15);
        assert!((vi - (r1 + r2)).abs() < 1e-15);
        let mut cv = r.clone();
        cv.spread_type = SpreadType::Cv;
        cv.treatment_spread.as_mut().unwrap().value = "10".into();
        cv.control_spread.as_mut().unwrap().value = "10".into();
        let c = converted(&cv).unwrap();
        assert_eq!(c.sd_from, "CV x mean");
        assert!((c.treatment.1 - 0.542).abs() < 1e-12);
        let mut lsd = r.clone();
        lsd.spread_type = SpreadType::Lsd;
        assert!(converted(&lsd).is_err());
        // A change from baseline or a percent of the control is no arm's mean: it gives no
        // response ratio, but its SDs (a change row's SE x sqrt(n)) still come out. An
        // adjusted mean gives both.
        for (m, ok) in [
            (Measure::Mean, true),
            (Measure::Adjusted, true),
            (Measure::Change, false),
            (Measure::Percent, false),
            (Measure::Median, false),
        ] {
            let mut x = r.clone();
            x.measure = Some(m);
            let c = converted(&x).expect("its SDs come out");
            assert_eq!(c.lnrr.is_some(), ok, "{m:?}");
        }
        let mut missing = r;
        missing.control_n = None;
        assert!(converted(&missing).is_err());
    }

    #[test]
    fn the_csv_quotes_every_field_and_carries_the_flags() {
        let p = paper();
        let wrong = serde_json::to_string(&json!([row("5.24")])).unwrap();
        let mut x = judged(&p, false, &[answer(&wrong)], None);
        x.rows[0].note = Some("said \"5.24\"".into());
        let csv = csv(&[x]);
        let mut lines = csv.lines();
        assert!(
            lines
                .next()
                .unwrap()
                .starts_with("paper,treatment,control,outcome")
        );
        let line = lines.next().unwrap();
        assert!(
            line.starts_with("\"trial.pdf\",\"Kelpak\",\"Control\""),
            "{line}"
        );
        assert!(
            line.contains("treatment_mean 5.24 (page 2) is not in its quote"),
            "{line}"
        );
        assert!(line.contains("\"said \"\"5.24\"\"\""), "{line}");
        assert_eq!(lines.next(), None);
    }

    #[test]
    fn a_page_shows_its_tables_before_its_own_text() {
        use crate::folio::{
            cells::{CellId, PdfTable, Reader, Second},
            table::Grid,
        };
        let cell = PdfCell {
            id: CellId {
                page: 2,
                table: 0,
                row: 0,
                col: 1,
            },
            row_label: "Kelpak".into(),
            header: vec!["Grain yield".into()],
            text: "5.42 a".into(),
            second: Second::Same,
        };
        let tables = PdfTables {
            tables: vec![PdfTable {
                page: 2,
                index: 0,
                label: "Table 2".into(),
                reader: Reader::Docling,
                grid: Grid {
                    caption: vec!["Table 2. Grain yield".into()],
                    header: vec![],
                    body: vec![],
                    notes: vec![],
                },
                cells: vec![cell],
            }],
            fonts: vec![vec![], vec![]],
            second_reader: Reader::Larch,
            note: None,
            pages: vec![],
        };
        let text = with_tables("Methods.\n1\u{c}Kelpak 5.42 a\n2", &tables);
        let pages: Vec<&str> = text.split('\u{c}').collect();
        assert_eq!(pages[0], "Methods.\n1");
        assert!(pages[1].starts_with(TABLE_HEAD));
        assert!(pages[1].contains(
            "Table 2, page 2: Table 2. Grain yield\n[p2.t0 columns] Grain yield\n\
             [p2.t0.r0] Kelpak | 5.42 a\n"
        ));
        // The page's own text, with its printed number last, follows the tables.
        assert!(pages[1].ends_with("\n\nKelpak 5.42 a\n2"));
        let doc = source::doc(0, "t.pdf", "", Rep::Pdf, text.clone());
        assert_eq!(doc.pages[1].label.as_deref(), Some("2"));

        // When Docling read the file, its page text holds each table once, where it sits.
        let mark = crate::folio::docling::mark(2, 0);
        let docling = PdfTables {
            pages: vec![
                "Methods.\n".into(),
                format!("Results.\n{mark}\nDiscussion.\n"),
            ],
            ..tables.clone()
        };
        let text = with_tables("ignored\u{c}ignored", &docling);
        let pages: Vec<&str> = text.split('\u{c}').collect();
        assert_eq!(pages[0], "Methods.\n");
        assert!(
            pages[1].starts_with(&format!("Results.\n{TABLE_HEAD}\n")),
            "{}",
            pages[1]
        );
        assert!(
            pages[1].contains("[p2.t0.r0] Kelpak | 5.42 a\nDiscussion."),
            "{}",
            pages[1]
        );
        assert!(!text.contains("ignored") && !text.contains('\u{1}'));
        // `tables_before` keeps the paper's own text though Docling read the file, so a run with
        // `LARCH_META_TABLES_KEEP_TEXT=1` changes only the tables.
        let kept = tables_before("Methods.\n1\u{c}Kelpak 5.42 a\n2", &docling);
        let pages: Vec<&str> = kept.split('\u{c}').collect();
        assert_eq!(pages[0], "Methods.\n1");
        assert!(pages[1].starts_with(TABLE_HEAD));
        assert!(pages[1].ends_with("\n\nKelpak 5.42 a\n2"));
        assert!(!kept.contains("Results.") && !kept.contains("Discussion."));

        // Cells from column 2 on, when column 1 is joined into the row labels.
        let mut joined = tables.tables[0].clone();
        joined.cells[0].id.col = 2;
        joined.cells[0].row_label = "Shandaweel, Kelpak".into();
        assert!(table_lines(&joined).contains("[p2.t0.r0] Shandaweel, Kelpak | 5.42 a"));
        assert!(table_lines(&joined).contains("[p2.t0 columns] Grain yield\n"));
    }

    /// A trial that prints each arm's change with its 95% interval (PMC1574360's form).
    fn ci_paper(note: &str) -> Paper {
        let text = format!(
            "Methods. 497 were randomised (251 intervention and 246 control).\u{c}Table 2. Change \
             in saturated fat, mean (95% CI){note}.\nIntervention 0.77 (0.60\u{2013}0.94)\n\
             Control 0.04 (\u{2212}0.12\u{2013}0.20)\n"
        );
        Paper {
            doc: source::doc(0, "trial.pdf", "", Rep::Pdf, text),
            cannot_check: vec![],
            cells: vec![],
            tables_note: None,
            charts_note: None,
            charts: None,
            tables: vec![],
            rules: None,
            question: "Advice vs general advice: saturated fat.".into(),
        }
    }

    fn ci_row(level_note: Option<&str>) -> Row {
        serde_json::from_value(json!({
            "treatment": "Advice", "control": "General advice", "outcome": "saturated fat",
            "site": null, "year": null, "unit": "%", "spread_type": "CI",
            "treatment_mean": cited("0.77", 2, "Intervention 0.77 (0.60\u{2013}0.94)"),
            "treatment_spread": cited("0.60\u{2013}0.94", 2, "Intervention 0.77 (0.60\u{2013}0.94)"),
            "treatment_n": cited("251", 1, "251 intervention"),
            "control_mean": cited("0.04", 2, "Control 0.04 (\u{2212}0.12\u{2013}0.20)"),
            "control_spread": cited("\u{2212}0.12\u{2013}0.20", 2, "Control 0.04 (\u{2212}0.12\u{2013}0.20)"),
            "control_n": cited("246", 1, "246 control"),
            "p_value": null,
            "note": level_note
        }))
        .unwrap()
    }

    /// A thousands comma is no interval, and only a CI row's spreads are split into two ends.
    #[test]
    fn a_number_with_a_thousands_comma_is_one_value() {
        use super::super::extract::{Receipt, interval, receipt};
        assert_eq!(interval("1,234"), None);
        assert_eq!(interval("4,520.5"), None);
        assert_eq!(interval("1.2, 3.4"), Some(("1.2", "3.4")));
        let doc = source::doc(
            0,
            "y.pdf",
            "",
            Rep::Pdf,
            "Table 3. Yield\nNPK 1,234 kg/ha\n".into(),
        );
        let c = cited("1,234", 1, "NPK 1,234 kg/ha");
        let c: Cited = serde_json::from_value(c).unwrap();
        assert_eq!(receipt(&c, &doc, &[]), Receipt::Holds);
        let p = Paper {
            doc,
            ..ci_paper("")
        };
        let mut row: Row = serde_json::from_value(row("1,234")).unwrap();
        row.treatment_mean = Some(c.clone());
        assert!(
            !checks(&p, &row).iter().any(|x| matches!(
                x,
                Problem::Receipt {
                    field: "treatment_mean",
                    ..
                }
            )),
            "{:?}",
            checks(&p, &row)
        );
    }

    #[test]
    fn intervals_are_read_with_their_signs() {
        use super::super::extract::interval;
        assert_eq!(interval("0.60\u{2013}0.94"), Some(("0.60", "0.94")));
        assert_eq!(interval("0.60 to 0.94"), Some(("0.60", "0.94")));
        assert_eq!(
            interval("(\u{2212}0.20, 0.10)"),
            Some(("\u{2212}0.20", "0.10"))
        );
        assert_eq!(interval("-1.2--0.4"), Some(("-1.2", "-0.4")));
        assert_eq!(
            interval("\u{2212}0.20 to 0.10"),
            Some(("\u{2212}0.20", "0.10"))
        );
        assert_eq!(interval("0.60"), None);
        assert_eq!(interval("<0.05"), None);
    }

    /// The SD from a 95% interval over 251 people: √251 × 0.34 / (2 × t(0.975, 250)) = 1.37, the
    /// SD people computed for PMC1574360.
    #[test]
    fn an_arm_s_interval_becomes_its_sd_by_code() {
        let p = ci_paper("");
        let row = ci_row(None);
        let problems = checks(&p, &row);
        assert!(problems.is_empty(), "{problems:?}");
        let c = converted_as(&row, true).unwrap();
        assert!((c.treatment.1 - 1.367).abs() < 0.001, "{}", c.treatment.1);
        assert!((c.control.1 - 1.274).abs() < 0.001, "{}", c.control.1);
        assert_eq!(c.sd_from, "CI: sqrt(n) x width / 2t");
        // A 90% interval, as the note says, is narrower for the same SD.
        let ninety = converted_as(&ci_row(Some("90% CI")), true).unwrap();
        assert!(ninety.treatment.1 > c.treatment.1);
        // Without the switch a row the model calls "CI" unasked gets no SD.
        assert!(converted_as(&row, false).is_err());
    }

    #[test]
    fn an_interval_needs_both_ends_printed_and_a_named_level() {
        use super::super::extract::Receipt;
        let p = ci_paper("");
        let mut row = ci_row(None);
        row.treatment_spread.as_mut().unwrap().value = "0.60\u{2013}0.95".into();
        assert!(checks(&p, &row).iter().any(|x| matches!(
            x,
            Problem::Receipt {
                field: "treatment_spread",
                receipt: Receipt::NotInQuote,
                ..
            }
        )));
        // A page with no interval named, and no level, gets both soft flags; never a silent 95%.
        let bare = Paper {
            doc: source::doc(
                0,
                "t.pdf",
                "",
                Rep::Pdf,
                "Methods. 251 intervention and 246 control.\u{c}Intervention 0.77 \
                 (0.60\u{2013}0.94)\nControl 0.04 (\u{2212}0.12\u{2013}0.20)\n"
                    .into(),
            ),
            ..ci_paper("")
        };
        let flags = checks(&bare, &ci_row(None));
        assert!(flags.contains(&Problem::CiUnnamed { page: 2 }), "{flags:?}");
        assert!(
            flags.contains(&Problem::CiLevel {
                page: 2,
                found: vec![]
            }),
            "{flags:?}"
        );
        assert!(flags.iter().all(|f| !f.sure()));
        // A page that prints two levels is asked about, unless the row's note names one.
        let two = ci_paper("; 99% CI in the text");
        assert!(
            checks(&two, &ci_row(None))
                .iter()
                .any(|x| matches!(x, Problem::CiLevel { .. }))
        );
        assert!(checks(&two, &ci_row(Some("95% CI"))).is_empty());
    }

    /// Off by default: the prompt and the answer schema stay as measured.
    #[test]
    fn without_the_switch_no_interval_kind_is_offered() {
        if ci_spreads() {
            return;
        }
        assert!(!system().contains(CI_RULE.trim()));
        assert!(!super::super::extract::spread_types().contains(&"CI"));
    }

    /// The null rule's forms: as measured, left out with no gap left behind, or soft with its mark.
    #[test]
    fn the_null_rule_is_kept_left_out_or_softened() {
        assert_eq!(system_with(false, false, Nulls::Strict), SYSTEM);
        assert_eq!(system_with(true, false, Nulls::Strict), SYSTEM_PICK);
        assert_eq!(system_with(true, true, Nulls::Strict), WITH_CI[1]);
        for (pick, ci) in [(false, false), (true, false), (false, true), (true, true)] {
            let plain = system_with(pick, ci, Nulls::Plain);
            assert!(
                !plain.contains("guess") && !plain.contains("Use null"),
                "{plain}"
            );
            assert!(
                !plain.contains("\n\n ") && !plain.contains("\n\n\n\n"),
                "{plain}"
            );
            let soft = system_with(pick, ci, Nulls::Soft);
            assert!(soft.contains(SOFT_NULL_RULE) && !soft.contains(NULL_RULE));
            assert!(soft.contains(UNSURE));
        }
        assert!(system_with(true, false, Nulls::Plain).contains("sentence.\n\nHow to pick"));
        assert!(system_with(false, false, Nulls::Plain).contains("sentence.\n\nspread_type"));
    }

    #[test]
    fn the_interval_rule_goes_after_the_spread_kinds_of_both_prompts() {
        for (with, base) in WITH_CI.iter().zip([SYSTEM, SYSTEM_PICK]) {
            assert!(with.contains(CI_RULE.trim()), "{with}");
            assert!(with.len() > base.len() + CI_RULE.len() - 8);
        }
        assert!(WITH_CI[0].contains("\"CV\" (in percent), \"CI\" or \"none\""));
        assert!(WITH_CI[1].contains("A ± alone does not say which. Also \"CI\" when"));
    }
}
