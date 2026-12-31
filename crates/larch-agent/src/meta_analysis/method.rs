//! A published extraction method run whole, to compare with Larch's own reading on the same pages:
//! Halpern's extraction skill (Environmental Evidence 2026; github.com/halpernmoshe/Meta-analysis-
//! extractor-agriculture, MIT), built for crop and plant studies. With `LARCH_META_METHOD=halpern`
//! a reading over a server (`serve::extract`) sends his Phase 2 steps and rules 1 to 11
//! (`halpern/skill.md`) and his observation schema (`halpern/observation_schema.json`) as the
//! system prompt, the question and the same pages as Larch's reading as the user turn, and reads
//! his per-paper JSON into Larch's rows (`rows`), so the run is scored as any other.
//!
//! What differs from the published workflow, and why: the model reads Larch's page text, not the
//! PDF's images (the 35B reads text; charts come as Larch's chart text); one pass, because his
//! cross-check and re-extract passes ran in a session with no published prompt; no feedback turn,
//! which is Larch's, not his. His values carry no quote, so Larch's receipts fail on every one of
//! them and the run is compared by values right, wrong and missed, not by flags.

use serde_json::{Map, Value};

use super::extract::Row;

/// Which published method reads the papers instead of Larch's reading: `LARCH_META_METHOD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Halpern's extraction skill (`HALPERN_SKILL`).
    Halpern,
}

/// This run's method, if any: `LARCH_META_METHOD=halpern`; unset or any other value is none.
pub fn method() -> Option<Method> {
    match std::env::var("LARCH_META_METHOD").as_deref() {
        Ok("halpern") => Some(Method::Halpern),
        _ => None,
    }
}

/// Halpern's skill as copied, with its source line at the top.
const HALPERN_SKILL: &str = include_str!("halpern/skill.md");

/// His observation schema, unchanged.
const HALPERN_SCHEMA: &str = include_str!("halpern/observation_schema.json");

/// The system prompt of a Halpern reading: the skill from its Phase 2 heading, then the schema.
pub fn halpern_system() -> String {
    let skill = HALPERN_SKILL
        .find("### Phase 2")
        .map_or(HALPERN_SKILL, |at| &HALPERN_SKILL[at..]);
    format!(
        "{}\n\n## Output schema\n\n```json\n{}\n```",
        skill.trim(),
        HALPERN_SCHEMA.trim()
    )
}

/// Larch's rows from a Halpern reading's reply: the JSON object in `text` (a fence or words
/// around it are skipped), one row per observation. His description fields name the arms; his
/// moderators give the site (a key with "site" or "location"), the year (a key with "year" or
/// "season"), the time point (a key with "time"), and the rest follow the treatment's name in
/// brackets, so rows of a factorial design stay apart. His one variance value is each arm's
/// spread unless he gives each arm's own; a 95% interval's half-width has no Larch spread, so it is
/// left out. His `n` is each arm's. Values come without page or quote.
pub fn rows(text: &str) -> Result<Vec<Row>, String> {
    let (Some(start), Some(end)) = (text.find('{'), text.rfind('}')) else {
        return Err("the reply holds no JSON object".into());
    };
    let paper: Value = serde_json::from_str(&text[start..=end])
        .map_err(|e| format!("the reply's JSON could not be read: {e}"))?;
    let observations = (paper.get("observations").and_then(Value::as_array))
        .ok_or("the reply has no list of observations")?;
    let notes = paper.get("notes").and_then(Value::as_str);
    observations
        .iter()
        .enumerate()
        .map(|(i, o)| row(o, notes).map_err(|e| format!("observation {}: {e}", i + 1)))
        .collect()
}

/// One observation as a Larch row (`rows`).
fn row(o: &Value, notes: Option<&str>) -> Result<Row, String> {
    let text = |k: &str| o.get(k).and_then(Value::as_str).map(str::to_owned);
    let value = |k: &str| match o.get(k) {
        Some(Value::Number(n)) => Some(Value::String(n.to_string())),
        Some(Value::String(s)) if !s.trim().is_empty() => Some(Value::String(s.clone())),
        _ => None,
    };
    let (mut site, mut year, mut time) = (None, None, None);
    let mut rest = Vec::new();
    if let Some(Value::Object(m)) = o.get("moderators") {
        for (k, v) in m {
            let v = match v {
                Value::String(s) => s.clone(),
                Value::Null => continue,
                v => v.to_string(),
            };
            let key = k.to_lowercase();
            if key.contains("site") || key.contains("location") {
                site = Some(v);
            } else if key.contains("year") || key.contains("season") {
                year = Some(v);
            } else if key.contains("time") {
                time = Some(v);
            } else {
                rest.push(format!("{k}: {v}"));
            }
        }
    }
    let mut treatment = text("treatment_description").unwrap_or_default();
    if !rest.is_empty() {
        treatment = format!("{treatment} ({})", rest.join("; "));
    }
    let spread_type = (o.get("variance_type").and_then(Value::as_str))
        .filter(|t| matches!(*t, "SE" | "SD" | "LSD" | "CV"))
        .unwrap_or("none");
    let spread = |own: &str| match spread_type {
        "none" => None,
        _ => value(own).or_else(|| value("variance_value")),
    };
    let note: Vec<String> = [
        text("data_source"),
        text("significance"),
        notes.map(Into::into),
    ]
    .into_iter()
    .flatten()
    .collect();
    let mut m = Map::new();
    for (k, v) in [
        ("treatment", Some(Value::String(treatment))),
        ("control", text("control_description").map(Value::String)),
        ("outcome", text("outcome").map(Value::String)),
        ("site", site.map(Value::String)),
        ("year", year.map(Value::String)),
        ("unit", text("unit").map(Value::String)),
        ("time_point", time.map(Value::String)),
        ("spread_type", Some(Value::String(spread_type.into()))),
        ("treatment_mean", value("treatment_mean")),
        ("treatment_spread", spread("variance_treatment")),
        ("treatment_n", value("n")),
        ("control_mean", value("control_mean")),
        ("control_spread", spread("variance_control")),
        ("control_n", value("n")),
        ("p_value", value("p_value")),
        (
            "note",
            (!note.is_empty()).then(|| Value::String(note.join("; "))),
        ),
    ] {
        m.insert(k.into(), v.unwrap_or(Value::Null));
    }
    if m["control"].is_null() {
        m["control"] = Value::String(String::new());
    }
    if m["outcome"].is_null() {
        return Err("no outcome".into());
    }
    serde_json::from_value(Value::Object(m)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta_analysis::extract::SpreadType;

    /// The skill goes in from its Phase 2 heading, rules and schema whole, with no source comment.
    #[test]
    fn the_system_prompt_is_the_skill_and_its_schema() {
        let s = halpern_system();
        assert!(s.starts_with("### Phase 2: Extraction (Per Paper)"));
        assert!(s.contains("### Rule 11: Source Type Labeling"));
        assert!(s.contains("the table header wins"));
        assert!(s.contains("\"variance_control\""));
        assert!(!s.contains("<!--"));
    }

    /// An observation becomes a row: arms from the descriptions, site and year from the
    /// moderators and the rest beside the treatment, one variance as both spreads, n as both.
    #[test]
    fn an_observation_reads_as_a_row() {
        let reply = r#"Here it is:
```json
{"paper_id": "p", "notes": "n from Methods", "observations": [
  {"outcome": "grain_yield", "treatment_mean": 5.4, "control_mean": "4.87", "n": 4,
   "variance_type": "SE", "variance_value": 0.3, "variance_control": 0.28, "unit": "t/ha",
   "data_source": "Table 2", "treatment_description": "Kelpak 2 L/ha",
   "control_description": "untreated", "moderators": {"site": "Lublin", "study_year": 2021,
   "cultivar": "Tybalt"}, "p_value": "<0.05"},
  {"outcome": "grain_yield", "treatment_mean": null, "control_mean": null,
   "variance_type": "CI_95", "variance_value": 1.2, "treatment_description": "K2",
   "control_description": "untreated"}
]}
```"#;
        let got = rows(reply).expect("rows");
        assert_eq!(got.len(), 2);
        let r = &got[0];
        assert_eq!(r.treatment, "Kelpak 2 L/ha (cultivar: Tybalt)");
        assert_eq!(
            (r.site.as_deref(), r.year.as_deref()),
            (Some("Lublin"), Some("2021"))
        );
        assert_eq!(r.spread_type, SpreadType::Se);
        let v = |c: &Option<crate::meta_analysis::extract::Cited>| {
            c.as_ref().map(|c| (c.value.clone(), c.page))
        };
        assert_eq!(v(&r.treatment_mean), Some(("5.4".into(), 0)));
        assert_eq!(v(&r.control_mean), Some(("4.87".into(), 0)));
        assert_eq!(v(&r.treatment_spread), Some(("0.3".into(), 0)));
        assert_eq!(v(&r.control_spread), Some(("0.28".into(), 0)));
        assert_eq!(
            (v(&r.treatment_n), v(&r.control_n)),
            (Some(("4".into(), 0)), Some(("4".into(), 0)))
        );
        assert_eq!(r.note.as_deref(), Some("Table 2; n from Methods"));
        // A 95% interval's half-width has no Larch spread.
        assert_eq!(got[1].spread_type, SpreadType::None);
        assert_eq!(got[1].treatment_spread, None);
        assert!(rows("no JSON here").is_err());
        assert!(rows(r#"{"observations": [{"treatment_mean": 1}]}"#).is_err());
    }
}
