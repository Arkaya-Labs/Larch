//! The review's rules (its protocol), set by the person before any paper is read: which outcome,
//! on which basis, at which time point, in which form, with which count. A question alone leaves
//! these open, and a model that settles one the same wrong way in both readings passes every check,
//! because the wrong number is printed: the 35B and a stronger model both took change scores where
//! the people took final scores (PMC3003523, 20 values), a per-plant root weight for a yield per
//! hectare (PMC7571039) and three-year means where the people took each year (lx085, 6 values;
//! Mac and cloud, 30 Dec). The rules go into every reading's user turn (`block`), and code checks
//! each row against the ones it can read off the row (`checks`). A row the paper cannot give within
//! the rules is kept, with its note saying so, and flagged for the person (`Problem::OutsideRules`).
//!
//! The rules are a text file of "Key: value" lines (`parse`; `#` starts a note line), named by
//! `LARCH_META_PROTOCOL=<file>`. Off when unset, so one build runs with and without them.

use std::sync::LazyLock;

use regex::Regex;

use std::fmt::Write as _;

use super::{
    extract::{Measure, Problem, Row, SpreadType, note_after},
    units::YieldUnit,
};

/// The keys a protocol may set, each with its allowed choices (empty: free text) and, for each
/// choice, what the rule tells the model.
const KEYS: &[(&str, &[(&str, &str)])] = &[
    ("Comparison", &[]),
    ("Outcome", &[]),
    (
        "Basis",
        &[
            (
                "per area",
                "values per area (such as t/ha, kg/ha or g/m²), not per plant, per fruit or per pot",
            ),
            ("per plant", "values per plant"),
            ("as printed", "the basis the paper prints"),
        ],
    ),
    (
        "Weight",
        &[
            ("fresh", "fresh weight as harvested, not dry weight"),
            ("dry", "dry weight, not fresh weight"),
            ("as printed", "the weight the paper prints"),
        ],
    ),
    ("Time point", &[]),
    (
        "Other times",
        &[
            (
                "own rows",
                "a separate row for each other time the paper reports",
            ),
            ("leave out", "no rows for other times"),
        ],
    ),
    (
        "Form",
        &[
            (
                "final value",
                "each arm's value at the time point (measure \"mean\" or \"adjusted mean\"), also \
                 when the question names the outcome as an improvement or a change; a change from \
                 baseline or a percent only when the paper prints no value at the time point",
            ),
            (
                "change from baseline",
                "each arm's change from its baseline (measure \"change\")",
            ),
            (
                "either",
                "a value at the time point or a change from baseline; when the paper gives both, \
                 the value at the time point, and say in note that it also gives the change",
            ),
        ],
    ),
    (
        "Years and sites",
        &[
            (
                "each its own row",
                "a separate row for each year, season and site, never a mean over years or sites",
            ),
            (
                "mean over years when printed",
                "one row with the mean over years where the paper prints one, and rows for single \
                 years only where it prints no mean",
            ),
        ],
    ),
    (
        "Doses",
        &[
            (
                "each its own row",
                "a separate row for each dose and each product",
            ),
            (
                "best dose only",
                "one row per product, for the dose the paper names as best",
            ),
        ],
    ),
    (
        "Count",
        &[
            (
                "replicates per treatment",
                "each arm's n, the control's too, is its replicates (blocks or plots) as the \
                 methods state them, and a count they give once is every arm's n; not the plants or \
                 samples measured, and not replicates added up over years or sites",
            ),
            (
                "participants analysed",
                "each arm's n is the participants analysed for this outcome",
            ),
            (
                "participants randomised",
                "each arm's n is the participants randomised to it",
            ),
        ],
    ),
    (
        "Adjusted",
        &[
            (
                "unadjusted",
                "unadjusted values; adjusted ones only when the paper gives no others, and then say \
                 so in note",
            ),
            (
                "adjusted",
                "values adjusted by the paper's model when it gives them",
            ),
            (
                "either",
                "adjusted or unadjusted values, as the paper reports them",
            ),
        ],
    ),
    (
        "Charts",
        &[
            ("yes", "values read from a chart may be used"),
            ("no", "no values read from a chart"),
        ],
    ),
    ("Studies", &[]),
    (
        "Spread",
        &[
            ("yes", "a bare ± the paper never names is taken as an SD"),
            ("no", "a bare ± the paper never names is not pooled"),
        ],
    ),
];

/// Keys code alone acts on, so `Rules::block` leaves them out of the prompt: "Spread" changes only
/// which rows are pooled (`bare_spread_as_sd`), never what the model reads.
const CODE_ONLY: &[&str] = &["Spread"];

/// What the chat asks for each key, in `KEYS` order, and what a key left at "default" does: Larch's
/// own instructions decide it, paper by paper, as before the rules (a "default" line adds nothing
/// to the prompt). From the design doc's 14 questions (31 Dec).
pub const QUESTIONS: &[(&str, &str)] = &[
    (
        "Comparison",
        "What is compared with what, and what counts as the control?",
    ),
    ("Outcome", "What was measured, and how?"),
    ("Basis", "Per area or per plant?"),
    ("Weight", "Fresh or dry weight?"),
    (
        "Time point",
        "When was it measured? When a trial reports both, the end of treatment or the end of \
         follow-up?",
    ),
    ("Other times", "Rows for other times the paper reports?"),
    ("Form", "Final value or change from baseline?"),
    (
        "Years and sites",
        "Each year and site its own row, or a mean over years?",
    ),
    ("Doses", "Each dose its own row, or the best dose only?"),
    ("Count", "Which count is each arm's n?"),
    (
        "Spread",
        "When a paper prints a mean ± a number and never says whether it is an SD or an SE, take \
         it as an SD?",
    ),
    ("Adjusted", "Adjusted or unadjusted results?"),
    ("Charts", "Use values read from charts?"),
    ("Studies", "Which studies count (field, greenhouse, pot)?"),
];

/// What a row's note starts with when the paper cannot give the row within the rules.
pub const OUTSIDE: &str = "outside the rules:";

/// A review's rules, in the order the file gives them. Keys left as "default" are not kept, so
/// Larch's own defaults (`run::SYSTEM_PICK`) hold for them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rules {
    /// Each rule: its key as `KEYS` spells it, its value (for a key with choices, the choice), and
    /// the person's comment after " - ", if any.
    rules: Vec<(&'static str, String, Option<String>)>,
}

impl Rules {
    /// Reads a protocol file's text. An unknown key, a value that is not one of its key's choices,
    /// or a key given twice is an error naming the line, so a typo never drops a rule silently.
    pub fn parse(text: &str) -> Result<Rules, String> {
        let mut rules: Vec<(&'static str, String, Option<String>)> = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let at = |what: String| format!("protocol line {}: {what}", i + 1);
            let (key, value) =
                (line.split_once(':')).ok_or_else(|| at("no \"Key: value\"".into()))?;
            let (key, value) = (key.trim(), value.trim());
            let (name, choices) = (KEYS.iter())
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .ok_or_else(|| at(format!("unknown key \"{key}\"")))?;
            if rules.iter().any(|(k, ..)| k == name) {
                return Err(at(format!("\"{name}\" is given twice")));
            }
            let (value, comment) = match value.split_once(" - ") {
                Some((v, c)) => (
                    v.trim(),
                    Some(c.trim().to_owned()).filter(|c| !c.is_empty()),
                ),
                None => (value, None),
            };
            if value.is_empty() || value.eq_ignore_ascii_case("default") {
                continue;
            }
            let value = match choices.is_empty() {
                true => value.to_owned(),
                false => (choices.iter())
                    .find(|(c, _)| c.eq_ignore_ascii_case(value))
                    .map(|(c, _)| (*c).to_owned())
                    .ok_or_else(|| {
                        let allowed: Vec<_> = choices.iter().map(|(c, _)| *c).collect();
                        at(format!(
                            "\"{name}\" takes {}, not \"{value}\"",
                            allowed.join(" | ")
                        ))
                    })?,
            };
            rules.push((name, value, comment));
        }
        Ok(Rules { rules })
    }

    /// The choice or text of `key`, if the protocol sets it.
    pub fn get(&self, key: &str) -> Option<&str> {
        (self.rules.iter())
            .find(|(k, ..)| *k == key)
            .map(|(_, v, _)| v.as_str())
    }

    /// The rules as the user turn gives them, after the question: one line per rule, a choice in
    /// the words it tells the model, then what to do with a row the paper cannot give within them.
    /// Empty when no rule is set.
    pub fn block(&self) -> String {
        let prompted: Vec<_> = (self.rules.iter())
            .filter(|(k, ..)| !CODE_ONLY.contains(k))
            .collect();
        if prompted.is_empty() {
            return String::new();
        }
        let lines: Vec<String> = (prompted.into_iter())
            .map(|(key, value, comment)| {
                let choices = KEYS
                    .iter()
                    .find(|(k, _)| k == key)
                    .map_or(&[][..], |(_, c)| c);
                let said = match choices.iter().find(|(c, _)| c == value) {
                    Some((_, words)) => format!("{value}: {words}"),
                    None => value.clone(),
                };
                match comment {
                    Some(c) => format!("- {key}: {said} ({c})"),
                    None => format!("- {key}: {said}"),
                }
            })
            .collect();
        format!(
            "The review's rules, set before any paper was read. Where they differ from the rules \
             in your instructions, follow these:\n{}\nThe rules choose among the values the paper \
             prints: look in its tables, figures and text for values that fit before you decide \
             that none do. If none do (such as only change scores, only weights per plant or only \
             a mean over years), still give the row with the values as printed, and start its note \
             with \"{OUTSIDE}\" and the rule it breaks. Never leave out a row, or leave a value \
             empty, because of a rule.\n\n",
            lines.join("\n")
        )
    }
}

impl Rules {
    /// Whether no rule is set: every key is left to Larch.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// The rules as "Key: value" lines (with " - comment"), in the file's order: what a run is
    /// keyed by, and what is saved as the person's answers. Empty when no rule is set.
    pub fn lines(&self) -> String {
        (self.rules.iter())
            .map(|(k, v, c)| match c {
                Some(c) => format!("{k}: {v} - {c}\n"),
                None => format!("{k}: {v}\n"),
            })
            .collect()
    }

    /// The keys no rule sets, in `QUESTIONS` order: those Larch decides itself, paper by paper.
    pub fn left_to_larch(&self) -> Vec<&'static str> {
        (QUESTIONS.iter())
            .map(|(k, _)| *k)
            .filter(|k| self.get(k).is_none())
            .collect()
    }

    /// The rules with the person's `changes` applied, each a line of a protocol ("Form: final
    /// value"); a line set to "default" takes its rule away. An unknown key or choice is an error
    /// naming the line, as in `parse`.
    pub fn changed(&self, changes: &str) -> Result<Rules, String> {
        let mut rules = self.rules.clone();
        for (i, line) in changes.lines().enumerate() {
            let line = line.trim().trim_start_matches(['-', '*', '•']).trim();
            if line.is_empty() {
                continue;
            }
            let one = Rules::parse(line)
                .map_err(|e| e.replacen("line 1", &format!("line {}", i + 1), 1))?;
            let key = line.split_once(':').map_or("", |(k, _)| k.trim());
            let name = (KEYS.iter())
                .map(|(k, _)| *k)
                .find(|k| k.eq_ignore_ascii_case(key))
                .unwrap_or_default();
            rules.retain(|(k, ..)| *k != name);
            rules.extend(one.rules);
        }
        rules.sort_by_key(|(k, ..)| QUESTIONS.iter().position(|(q, _)| q == k));
        Ok(Rules { rules })
    }

    /// Whether `text` is only lines of a protocol ("Key: value" with a known key), as a reply that
    /// changes rules is.
    pub fn is_changes(text: &str) -> bool {
        let mut lines = (text.lines())
            .map(|l| l.trim().trim_start_matches(['-', '*', '•']).trim())
            .filter(|l| !l.is_empty())
            .peekable();
        lines.peek().is_some()
            && lines.all(|l| {
                l.split_once(':').is_some_and(|(k, _)| {
                    (KEYS.iter()).any(|(name, _)| name.eq_ignore_ascii_case(k.trim()))
                })
            })
    }

    /// The protocol file for these rules: a note on how to answer, then for each key its question
    /// and choices as a note line, and its "Key: value" line ("default" where no rule is set), so a
    /// scientist can edit it and `parse` reads it back as the same rules.
    pub fn file(&self, question: &str) -> String {
        let mut out = format!(
            "# The review's rules (its protocol) for: {}\n# Larch reads this file before it reads \
             any paper. Write your answer after each key, or leave \"default\" to let Larch\n# \
             decide that rule itself, paper by paper. Add a comment after \" - \". Lines \
             starting with # are notes.\n\n",
            question.trim()
        );
        for (key, ask) in QUESTIONS {
            let choices = choices_of(key);
            let _ = match choices.is_empty() {
                true => writeln!(out, "# {ask} (your words)"),
                false => writeln!(out, "# {ask} ({})", choices.join(" | ")),
            };
            let line = (self.rules.iter()).find(|(k, ..)| k == key);
            let _ = match line {
                Some((k, v, Some(c))) => writeln!(out, "{k}: {v} - {c}\n"),
                Some((k, v, None)) => writeln!(out, "{k}: {v}\n"),
                None => writeln!(out, "{key}: default\n"),
            };
        }
        out
    }

    /// The rules as the chat shows them: one numbered line per question, with the answer or
    /// "default (Larch decides)".
    pub fn shown(&self) -> String {
        let mut out = String::new();
        for (i, (key, ask)) in QUESTIONS.iter().enumerate() {
            let choices = choices_of(key);
            let answer = match (self.rules.iter()).find(|(k, ..)| k == key) {
                Some((_, v, Some(c))) => format!("**{v}** ({c})"),
                Some((_, v, None)) => format!("**{v}**"),
                None => "default (Larch decides)".into(),
            };
            let _ = match choices.is_empty() {
                true => writeln!(out, "{}. {key}: {ask} {answer}", i + 1),
                false => writeln!(
                    out,
                    "{}. {key}: {ask} [{}] {answer}",
                    i + 1,
                    choices.join(" | ")
                ),
            };
        }
        out
    }

    /// The report's section on the rules: those set and where they came from, and the keys Larch
    /// decided itself; `None` when the run had no rules (`report_section_none`).
    pub fn report_section(&self, from: &str) -> String {
        let mut out =
            format!("## The review's rules\n\nSet before any paper was read, from {from}:\n\n");
        for (k, v, c) in &self.rules {
            let _ = match c {
                Some(c) => writeln!(out, "- {k}: {v} ({c})"),
                None => writeln!(out, "- {k}: {v}"),
            };
        }
        let left = self.left_to_larch();
        if !left.is_empty() {
            let _ = writeln!(
                out,
                "\nLarch decided the rest itself, paper by paper: {}. Each paper's \"Larch took\" \
                 line says what it chose.",
                left.join(", ")
            );
        }
        out.push('\n');
        out
    }
}

/// The report's section for a run with no rules: Larch decided every one itself.
pub fn report_section_none() -> String {
    format!(
        "## The review's rules\n\nNo rules were given, so Larch decided each one itself, paper by \
         paper: {}. Each paper's \"Larch took\" line says what it chose.\n\n",
        Rules::default().left_to_larch().join(", ")
    )
}

/// The choices `key` takes, empty for free text.
fn choices_of(key: &str) -> Vec<&'static str> {
    (KEYS.iter())
        .find(|(k, _)| *k == key)
        .map_or_else(Vec::new, |(_, c)| c.iter().map(|(c, _)| *c).collect())
}

/// With "Spread: yes", takes `row`'s unnamed spreads as SDs: a row whose type is "none" but that
/// gives both arms' spreads (the paper prints a bare "±", 12 right values unpooled in one practice
/// trial, 31 Dec) becomes an SD row, and the change is returned so it is flagged
/// (`Problem::SpreadTakenAsSd`). Without that rule, nothing changes: such a row stays unpooled, as
/// before. Beside `run::converted`, not in it, so the scorer's SDs are scored as before.
pub fn bare_spread_as_sd(rules: Option<&Rules>, row: &mut Row) -> bool {
    let yes = rules.is_some_and(|r| r.get("Spread") == Some("yes"));
    let bare = row.spread_type == SpreadType::None
        && row.treatment_spread.is_some()
        && row.control_spread.is_some();
    if yes && bare {
        row.spread_type = SpreadType::Sd;
    }
    yes && bare
}

/// This run's rules: the file `LARCH_META_PROTOCOL` names, `None` when it is unset, or why the file
/// cannot be read. Read once, so every paper of a run has the same rules.
pub fn rules() -> &'static Result<Option<Rules>, String> {
    static RULES: LazyLock<Result<Option<Rules>, String>> = LazyLock::new(|| {
        let Some(path) = std::env::var_os("LARCH_META_PROTOCOL") else {
            return Ok(None);
        };
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read the protocol {}: {e}", path.to_string_lossy()))?;
        Rules::parse(&text).map(Some)
    });
    &RULES
}

/// A unit with no area in it that names a plant, a fruit or another part ("g plant-1", "g/fruit"),
/// or a bare mass ("g", "kg FW"): a weight that is not per area.
static NOT_PER_AREA: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(plants?|fruits?|pots?|trees?|seedlings?|heads?|tubers?|ears?|spikes?|bunch(es)?|hills?|roots?|bulbs?)\b|^\s*(mg|g|kg)\s*(fw|dw|fresh|dry)?\s*$",
    )
    .expect("a valid pattern")
});

/// A unit that is per area by its last part, whatever names the crop before it: "t ha-1 of
/// tubers", "fresh fruit yield (t ha-1)", "kg fruits plot-1", "heads/m²". The crop's word in such
/// a unit is what is weighed, not what it is per.
static PER_AREA: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:/|\bper\s+|\s|·)\s*(?:ha|hectares?|m2|m²|acres?|plots?)\b(?:\s*[-−⁻]?\s*[12¹²])?|\b(?:ha|m|plot)\s*[-−⁻]\s*[12¹²]")
        .expect("a valid pattern")
});

/// Words or a second year that make a row's year or site a mean over several.
static POOLED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(mean|average|pooled|combined|across|over|both|all)\b|(19|20)\d\d\D+(19|20)\d\d",
    )
    .expect("a valid pattern")
});

/// One growing season written with the two calendar years it spans: "2012/2013", or "2016–2017
/// season". Winter crops and sugarcane are sown in one year and harvested in the next, and a crop
/// trial names each season so (PMC5078835 prints "growing season 2012/2013", PMC8189154
/// "2018/2019"), so such a year is one season, not a mean over years. A dash alone is not read as
/// one season: a bean trial prints "2016–2017" for two summers (PMC7575559).
fn one_season(year: &str) -> bool {
    static SEASON: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\D*?((?:19|20)\d\d)\s*(/|[-\u{2013}]\s*(?:(?:19|20)\d\d)\s*(?:growing\s+)?season)")
            .expect("a valid pattern")
    });
    static YEARS: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?:19|20)\d\d").expect("a valid pattern"));
    let years: Vec<u32> = (YEARS.find_iter(year))
        .filter_map(|m| m.as_str().parse().ok())
        .collect();
    static WORDS: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(mean|average|pooled|combined|across|over|both|all)\b")
            .expect("a valid pattern")
    });
    matches!(years.as_slice(), [a, b] if *b == a + 1)
        && SEASON.is_match(year)
        && !WORDS.is_match(year)
}

/// The problems of `row` against `rules`: for a row whose note says it is outside the rules, only
/// that soft flag; else a sure problem for each rule the row's own words show it breaks, so the
/// model is asked again (`extract::feedback`). Only what the row states is checked: its measure
/// against the form, its unit against the basis, and its year and site against the row level.
pub fn check(rules: &Rules, row: &Row) -> Vec<Problem> {
    if let Some(why) = note_after(row, OUTSIDE) {
        return vec![Problem::OutsideRules {
            why: why.to_owned(),
        }];
    }
    let mut out = Vec::new();
    let broke = |rule: &'static str, found: String| Problem::Rule {
        rule,
        want: rules.get(rule).unwrap_or_default().to_owned(),
        found,
    };
    let measure = row.measure.unwrap_or(Measure::Mean);
    let form_broken = match rules.get("Form") {
        Some("final value") => matches!(measure, Measure::Change | Measure::Percent),
        Some("change from baseline") => !matches!(measure, Measure::Change),
        _ => false,
    };
    if form_broken {
        let name = serde_json::to_value(measure).ok();
        let name = name.as_ref().and_then(|v| v.as_str()).unwrap_or("other");
        out.push(broke("Form", format!("measure \"{name}\"")));
    }
    if rules.get("Basis") == Some("per area")
        && let Some(unit) = row.unit.as_deref()
        && YieldUnit::parse(unit, None).is_none()
        && NOT_PER_AREA.is_match(unit)
        && !PER_AREA.is_match(unit)
    {
        out.push(broke("Basis", format!("unit \"{unit}\"")));
    }
    if rules.get("Years and sites") == Some("each its own row") {
        for (what, value) in [("year", &row.year), ("site", &row.site)] {
            if let Some(v) = (value.as_deref())
                .filter(|v| POOLED.is_match(v) && !(what == "year" && one_season(v)))
            {
                out.push(broke("Years and sites", format!("{what} \"{v}\"")));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(json: serde_json::Value) -> Row {
        let mut base = serde_json::json!({
            "treatment": "Biostimulant", "control": "Untreated", "outcome": "yield",
            "spread_type": "SD", "treatment_mean": null, "treatment_spread": null,
            "treatment_n": null, "control_mean": null, "control_spread": null,
            "control_n": null, "p_value": null, "note": null
        });
        for (k, v) in json.as_object().expect("an object") {
            base[k] = v.clone();
        }
        serde_json::from_value(base).expect("a row")
    }

    const CROP: &str = "# a note\nComparison: any biostimulant vs none - base fertiliser is control\n\
        Basis: per area\nWeight: default\nForm: Final value\nYears and sites: each its own row\n\
        Count: replicates per treatment\n";

    /// Choices are matched without case and kept as `KEYS` spells them; "default" sets nothing.
    #[test]
    fn a_protocol_reads_its_rules_and_skips_defaults() {
        let r = Rules::parse(CROP).expect("rules");
        assert_eq!(r.get("Form"), Some("final value"));
        assert_eq!(r.get("Weight"), None);
        assert_eq!(r.get("Comparison"), Some("any biostimulant vs none"));
        let block = r.block();
        assert!(
            block.contains("- Comparison: any biostimulant vs none (base fertiliser is control)")
        );
        assert!(block.contains("- Form: final value: each arm's value at the time point"));
        assert!(
            block.contains("- Count: replicates per treatment: each arm's n, the control's too")
        );
        assert!(block.contains(OUTSIDE) && block.contains("Never leave out a row"));
        assert_eq!(Rules::default().block(), "");
    }

    /// A typo, a choice the key does not take, or a key given twice is an error naming its line.
    #[test]
    fn a_protocol_refuses_what_it_cannot_read() {
        let e = Rules::parse("Basis: per hectare").unwrap_err();
        assert!(
            e.contains("line 1") && e.contains("per area | per plant | as printed"),
            "{e}"
        );
        assert!(
            Rules::parse("Fomr: final value")
                .unwrap_err()
                .contains("unknown key")
        );
        assert!(
            Rules::parse("Form: either\nform: either")
                .unwrap_err()
                .contains("twice")
        );
        assert!(Rules::parse("just words").unwrap_err().contains("line 1"));
    }

    /// The rows the dev papers got wrong both times break a rule the row itself states.
    #[test]
    fn a_row_against_the_rules() {
        let r = Rules::parse(CROP).expect("rules");
        let found = |j| check(&r, &row(j));
        // A change score where the review takes final values (PMC3003523).
        assert!(matches!(
            found(serde_json::json!({"measure": "change"})).as_slice(),
            [Problem::Rule { rule: "Form", .. }]
        ));
        // A weight per plant, or a bare mass, where it takes yields per area (PMC7571039).
        for unit in ["g plant-1", "g", "kg FW", "g/fruit"] {
            assert!(
                matches!(
                    found(serde_json::json!({"unit": unit})).as_slice(),
                    [Problem::Rule { rule: "Basis", .. }]
                ),
                "{unit}"
            );
        }
        // A mean over years where it takes each year (lx085).
        assert!(matches!(
            found(serde_json::json!({"year": "2015-2017"})).as_slice(),
            [Problem::Rule {
                rule: "Years and sites",
                ..
            }]
        ));
        assert!(!found(serde_json::json!({"site": "mean of three sites"})).is_empty());
        // One growing season names the two years it spans (PMC5078835 "growing season
        // 2012/2013"): it is that season's own row. Two summers, or a mean, still break the rule.
        for season in [
            "2012/2013",
            "2018 / 2019",
            "2016-2017 season",
            "season 2013/2014",
        ] {
            assert!(
                found(serde_json::json!({"year": season})).is_empty(),
                "{season}"
            );
        }
        for pooled in [
            "2016\u{2013}2017",
            "2012/2014",
            "2012/2013 mean",
            "2015-2017",
            "mean of 2012/2013 and 2013/2014",
        ] {
            assert!(
                !found(serde_json::json!({"year": pooled})).is_empty(),
                "{pooled}"
            );
        }
        // A unit per area that names what is weighed stays per area.
        for unit in [
            "t ha-1 of tubers",
            "fresh fruit yield (t ha-1)",
            "t/ha fresh fruits",
            "kg fruits plot-1",
            "heads ha\u{207b}\u{b9}",
            "bunches/ha",
        ] {
            assert!(
                found(serde_json::json!({"unit": unit})).is_empty(),
                "{unit}"
            );
        }
        for unit in [
            "kg tree-1",
            "fruits per plant",
            "g per pot",
            "kg fruit per tree",
        ] {
            assert!(
                !found(serde_json::json!({"unit": unit})).is_empty(),
                "{unit}"
            );
        }
        // What the rules take passes.
        for ok in [
            serde_json::json!({"measure": "mean", "unit": "t ha-1", "year": "2016", "site": "Lublin"}),
            serde_json::json!({"unit": "kg/plot"}),
            serde_json::json!({"unit": "%"}),
        ] {
            assert!(found(ok.clone()).is_empty(), "{ok}");
        }
        // A row the paper cannot give within the rules says so, and is only flagged.
        let p = found(
            serde_json::json!({"measure": "change", "note": "Outside the rules: only change"}),
        );
        assert_eq!(
            p,
            vec![Problem::OutsideRules {
                why: "only change".into()
            }]
        );
        assert!(!p[0].sure());
        // Without the rule, nothing is checked.
        assert!(
            check(
                &Rules::default(),
                &row(serde_json::json!({"measure": "change"}))
            )
            .is_empty()
        );
    }

    /// The file the chat writes reads back as the same rules, a key left at "default" sets
    /// nothing, and every question is in it.
    #[test]
    fn a_protocol_file_reads_back_as_its_rules() {
        let r = Rules::parse(CROP).expect("rules");
        let text = r.file("Biostimulant vs control: yield");
        assert_eq!(Rules::parse(&text).expect("the file"), r);
        for (key, _) in QUESTIONS {
            assert!(text.contains(&format!("\n{key}: ")), "{key}");
        }
        assert!(text.contains("Weight: default"), "{text}");
        let none = Rules::default().file("q");
        assert!(Rules::parse(&none).expect("defaults").is_empty());
        assert_eq!(QUESTIONS.len(), KEYS.len());
        assert_eq!(Rules::default().left_to_larch().len(), 14);
    }

    /// A reply's lines change the rules they name, "default" takes one away, and only lines with
    /// known keys are a change.
    #[test]
    fn a_reply_changes_the_rules_it_names() {
        let r = Rules::parse(CROP).expect("rules");
        let c = r
            .changed("Form: change from baseline\n- Basis: default\nSpread: yes")
            .expect("changed");
        assert_eq!(c.get("Form"), Some("change from baseline"));
        assert_eq!(c.get("Basis"), None);
        assert_eq!(c.get("Spread"), Some("yes"));
        assert_eq!(c.get("Count"), Some("replicates per treatment"));
        assert!(r.changed("Form: final\n").unwrap_err().contains("takes"));
        assert!(Rules::is_changes(
            "Form: final value\nCount: participants analysed"
        ));
        assert!(!Rules::is_changes("yes"));
        assert!(!Rules::is_changes("Note: what is this?"));
        assert!(!Rules::is_changes("Form: final value\nwhat about yield?"));
    }

    /// "Spread" acts in code only: it never adds a line to the prompt.
    #[test]
    fn the_spread_rule_never_reaches_the_prompt() {
        assert_eq!(Rules::parse("Spread: yes").expect("rules").block(), "");
        let both = Rules::parse("Spread: no\nForm: final value").expect("rules");
        assert!(!both.block().contains("Spread") && both.block().contains("Form"));
    }

    /// A bare "±" becomes an SD only with "Spread: yes"; with no answer, or "no", or a named
    /// spread, the row is as read, so pooling is as before.
    #[test]
    fn a_bare_spread_is_an_sd_only_when_the_rules_say_so() {
        let bare = || {
            row(serde_json::json!({
                "spread_type": "none",
                "treatment_spread": {"value": "0.3", "page": 1, "quote": "5.1 ± 0.3"},
                "control_spread": {"value": "0.2", "page": 1, "quote": "4.2 ± 0.2"}
            }))
        };
        for rules in [
            None,
            Some(Rules::parse("Spread: no").expect("rules")),
            Some(Rules::default()),
        ] {
            let mut r = bare();
            assert!(!bare_spread_as_sd(rules.as_ref(), &mut r));
            assert_eq!(r, bare());
        }
        let yes = Rules::parse("Spread: yes").expect("rules");
        let mut r = bare();
        assert!(bare_spread_as_sd(Some(&yes), &mut r));
        assert_eq!(r.spread_type, SpreadType::Sd);
        // A row with no spreads, or a named one, is left as it is.
        let mut none = row(serde_json::json!({"spread_type": "none"}));
        assert!(!bare_spread_as_sd(Some(&yes), &mut none));
        let mut se = bare();
        se.spread_type = SpreadType::Se;
        assert!(!bare_spread_as_sd(Some(&yes), &mut se));
        assert_eq!(se.spread_type, SpreadType::Se);
    }
}
