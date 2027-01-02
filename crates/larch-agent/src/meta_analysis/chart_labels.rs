//! Names for the chart reader's marks, read from the chart's picture by a vision model (a
//! prototype, off by default: `LARCH_CHART_LABELS=1`).
//!
//! The chart reader (`charts`) measures bar tops and error bars in pixels, to about 0.2% on the
//! values it keeps, but names bars only from the OCR'd legend and axis text, so most of its lines
//! say "mark 3 from the left". A vision model reads names well and numbers badly. So each picture
//! the reader read charts from goes to the model twice, as printed and with each measured mark
//! numbered in red (Set-of-Mark prompting, Yang et al. 2023, arXiv 2310.11441), and the model says
//! what each number is: its panel's quantity, its group and series, whether it is a real data bar,
//! and whether it is read on a second y axis. It also lists the bars the reader missed.
//!
//! The numbers stay the reader's. A mark the model reads on a right-hand axis is left out, since
//! the reader measured it on the left one; a mark it calls no data bar keeps its value with a
//! check note. A missed bar gets a "[p3.c0.0.v0]" line with the model's rough value, marked as read
//! by eye, and `charts::from_chart` flags any value quoted from it like every chart value. On the
//! M5 smoke test (m18 thinking, llama.cpp b13880, 9 charts, 1 Jan 2027) the model named the series
//! of 100 of 114 marks (the reader 12), found all 38 missed bars with 2 false ones, but its own
//! values for them were up to 125% off: so never unflagged.
//!
//! Revisit (make it the default or drop it) once a before/after run on practice papers with charts
//! says whether /meta-analysis gets more values right with it, and once Larch's own image output
//! on a Mac has passed the check against llama.cpp (`qwen_image_oracle`).

use std::{collections::BTreeMap, env, path::Path, path::PathBuf, sync::atomic::AtomicBool};

use base64::Engine as _;
use larch::{GenParams, Larch, SessionOptions, TextEvent};
use larch_model::vision::Image;
use serde_json::Value;

use super::{
    charts::{CHART_LINE, ChartLines, Picture, with_charts},
    run::Paper,
};
use crate::folio::source;

/// The environment variable that turns the labels on: `1`, or a folder of lines named on an
/// earlier run (`saved`).
pub const ENV: &str = "LARCH_CHART_LABELS";

/// Whether the reader's marks are named: `LARCH_CHART_LABELS` is `1` or a folder.
pub fn on() -> bool {
    env::var_os(ENV).is_some_and(|v| v == "1" || Path::new(&v).is_dir())
}

/// The folder `LARCH_CHART_LABELS` names, when it names one: each paper's chart lines as an
/// earlier run named them (`chart_lines`), in `<paper>.txt`, for a test run to reuse (`use_saved`)
/// with one model in memory at a time, one environment variable being all its runner passes.
pub fn saved() -> Option<PathBuf> {
    env::var_os(ENV).map(PathBuf::from).filter(|p| p.is_dir())
}

/// Where the reader writes the pictures of the paper whose bytes hash to `sha256`.
pub fn images_dir(data_dir: &Path, sha256: &str) -> PathBuf {
    data_dir.join("chart-labels").join(sha256)
}

/// What `label` needs of a paper's charts, kept by `run::Paper::read`: its text before the chart
/// lines, the lines by page, and the pictures they were read from.
#[derive(Clone, Debug, PartialEq)]
pub struct Charts {
    /// The paper's text (pages split by form feeds) without chart lines.
    pub text: String,
    /// Each page's chart lines.
    pub lines: ChartLines,
    /// The pictures the lines were read from.
    pub pictures: Vec<Picture>,
}

/// The most tokens a labelling turn may write, its thinking included: the M5 smoke test's thinking
/// arm took up to 334 s a chart within 12,000 (1 Jan 2027).
pub const MAX_TOKENS: u32 = 12_000;

/// The most marks a picture may have for the model to name them one by one. A picture with more
/// is not a bar chart the reader read well (pd05's page 15 map gave 643 marks, cloud, 2 Jan 2027),
/// and its answer would not fit `MAX_TOKENS`; the smoke test's charts had at most 40.
pub const MAX_MARKS: usize = 80;

/// One vision turn: a prompt and its PNG pictures in, the reply's text (thinking left out) out.
pub type See<'a> = dyn FnMut(&str, &[Vec<u8>]) -> Result<String, String> + 'a;

/// The prompt of the smoke test, with the figure's caption. The model answers one JSON object.
pub fn prompt(caption: Option<&str>) -> String {
    let caption = caption
        .filter(|c| !c.trim().is_empty())
        .unwrap_or("(none found)");
    format!(
        r#"You are helping a meta-analysis read a bar or point chart from a scientific paper.
A pixel-measuring chart reader has already measured the chart. You get two images: (1) the chart as printed,
(2) the same chart with the reader's marks drawn on it: each red number sits just above one bar top or point
that the reader measured. The reader's numbers are measured in pixels and are more precise than reading by eye,
so your job is NOT to re-read the numbers. Your job is to say WHAT each mark is, and to point out what the
reader missed.

Caption and nearby text printed with the figure:
{caption}

Answer with ONE JSON object and nothing else:
{{
 "panels": [{{"panel": "a", "quantity": "the y-axis quantity and unit, as printed"}}],
 "error_bars": "SD, SE, CI or unknown, as the caption says (quote it), else unknown",
 "marks": [{{"id": 0, "panel": "a", "group": "x-axis label of its group (outer label too, joined with /)",
            "series": "legend entry, or the treatment the bar stands for", "axis": "left", "real": true}}],
 "missed": [{{"panel": "a", "group": "...", "series": "...", "after_id": 3, "approx_value": 1.23}}]
}}
Rules:
- One entry in "marks" for EVERY red number, in order. "real": false if the red number is not on a bar top or
  point of the data (for example on a legend swatch, a letter, a second mark on the same bar, or a gridline).
- "axis": "right" if the mark is read on a second y axis on the right (a different quantity), else "left".
- Name series from the legend. If the legend swatches look the same (e.g. all white), use the order of the
  legend, which is the order of the bars inside each group.
- If there are no x-axis labels, use "group 1", "group 2", ... from left to right.
- "missed": every data bar or point with NO red number on or just above it, with "after_id" the id of the red
  number just to its left (or -1). approx_value is your rough reading from the axis.
- Use null for anything you cannot see. Do not guess names that are not in the image or the caption."#
    )
}

/// Names `paper`'s chart marks (`Paper::charts`) with `see`, one turn a picture, and rebuilds its
/// text with the named lines. A picture whose turn fails or whose answer is not the JSON asked for
/// keeps the reader's lines; each such picture gets a note, returned.
pub fn label(paper: &mut Paper, see: &mut See, stop: &AtomicBool) -> Vec<String> {
    let Some(mut charts) = paper.charts.take() else {
        return Vec::new();
    };
    let mut notes = Vec::new();
    for pic in &charts.pictures {
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        if pic.marks.len() > MAX_MARKS {
            notes.push(format!(
                "chart {} keeps the reader's names: {} marks, more than {MAX_MARKS}",
                pic.picture,
                pic.marks.len()
            ));
            continue;
        }
        let answer = (std::fs::read(&pic.chart).and_then(|a| Ok((a, std::fs::read(&pic.marked)?))))
            .map_err(|e| format!("its pictures: {e}"))
            .and_then(|(a, b)| see(&prompt(pic.caption.as_deref()), &[a, b]))
            .and_then(|reply| answer_of(&reply));
        match answer {
            Ok(a) => apply(&mut charts.lines, pic, &a),
            Err(e) => notes.push(format!(
                "chart {} keeps the reader's names: {e}",
                pic.picture
            )),
        }
    }
    let doc = &paper.doc;
    let text = with_charts(&charts.text, &charts.lines);
    paper.doc = source::doc(doc.index, &doc.name, &doc.sha256, doc.rep, text);
    notes
}

/// Puts `saved`, the chart lines `chart_lines` gave for `paper` on an earlier run (one a line), in
/// place of its reader's lines, so a run can name the marks on one server and read the papers on
/// another. Err when a line is not a chart line.
pub fn use_saved(paper: &mut Paper, saved: &str) -> Result<(), String> {
    let Some(charts) = paper.charts.take() else {
        return Ok(());
    };
    let mut lines = ChartLines::new();
    for line in saved.lines().filter(|l| !l.trim().is_empty()) {
        let page = (CHART_LINE.captures(line))
            .and_then(|c| c[1][1..].split('.').next()?.parse::<u32>().ok())
            .ok_or_else(|| format!("not a chart line: {line}"))?;
        lines.entry(page).or_default().push(line.to_owned());
    }
    let doc = &paper.doc;
    let text = with_charts(&charts.text, &lines);
    paper.doc = source::doc(doc.index, &doc.name, &doc.sha256, doc.rep, text);
    Ok(())
}

/// The chart lines of `text`, in order: those `charts::with_charts` put at the head of its pages.
pub fn chart_lines(text: &str) -> Vec<&str> {
    text.lines().filter(|l| CHART_LINE.is_match(l)).collect()
}

/// The JSON object of a reply: from its first "{" to its last "}", after any think block.
fn answer_of(reply: &str) -> Result<Value, String> {
    let reply = reply.rsplit_once("</think>").map_or(reply, |(_, r)| r);
    let (Some(a), Some(b)) = (reply.find('{'), reply.rfind('}')) else {
        return Err("the answer holds no JSON object".into());
    };
    let v: Value = serde_json::from_str(reply.get(a..=b).unwrap_or(""))
        .map_err(|e| format!("the answer's JSON: {e}"))?;
    match v.is_object() {
        true => Ok(v),
        false => Err("the answer is not a JSON object".into()),
    }
}

/// A text field of an answer entry, trimmed; None when missing, null, empty or "null".
fn text<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    let s = v.get(key)?.as_str()?.trim();
    (!s.is_empty() && !s.eq_ignore_ascii_case("null") && !s.eq_ignore_ascii_case("unknown"))
        .then_some(s)
}

/// A number field of an answer entry, given as a number or as a numeral.
fn number(v: &Value, key: &str) -> Option<f64> {
    match v.get(key)? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// "group | series" from an answer entry, None when it names neither.
fn who(v: &Value) -> Option<String> {
    let parts: Vec<&str> = [text(v, "group"), text(v, "series")]
        .into_iter()
        .flatten()
        .collect();
    (!parts.is_empty()).then(|| parts.join(" | "))
}

/// The panel of a line id: "p3.c0.1" of "p3.c0.1.m4".
fn panel_of(id: &str) -> &str {
    id.rsplit_once('.').map_or(id, |(p, _)| p)
}

/// `lines` with `answer`'s names, notes and missed bars for the marks of `pic`.
fn apply(lines: &mut ChartLines, pic: &Picture, answer: &Value) {
    let Some(page) = lines.get_mut(&pic.page) else {
        return;
    };
    let empty = Vec::new();
    let marks = answer
        .get("marks")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    // The model's panel letter for each reader panel, by most of its marks.
    let mut letters: BTreeMap<&str, BTreeMap<String, usize>> = BTreeMap::new();
    for (i, m) in marks.iter().enumerate() {
        let n = number(m, "id").map_or(i, |n| n as usize);
        let (Some(id), Some(letter)) = (pic.marks.get(n), text(m, "panel")) else {
            continue;
        };
        *letters
            .entry(panel_of(id))
            .or_default()
            .entry(letter.to_owned())
            .or_default() += 1;
        let prefix = format!("[{id}] ");
        let Some(line) = page.iter_mut().find(|l| l.starts_with(&prefix)) else {
            continue;
        };
        let Some((old, rest)) = line[prefix.len()..].split_once(": ") else {
            continue;
        };
        let name = who(m).unwrap_or_else(|| old.to_owned());
        let mut rest = rest.to_owned();
        let left_out = rest.starts_with("left out");
        if !left_out && text(m, "axis").is_some_and(|a| a.eq_ignore_ascii_case("right")) {
            rest = "left out (the vision model reads it on a second y axis on the right, and the \
                    reader measured it on the left one)"
                .to_owned();
        } else if !left_out && m.get("real").and_then(Value::as_bool) == Some(false) {
            rest.push_str(" (check: the vision model says this mark may not be a data bar)");
        }
        *line = format!("{prefix}{name}: {rest}");
    }
    let letter_of = |panel: &str| {
        (letters.get(panel)?.iter())
            .max_by_key(|(_, n)| **n)
            .map(|(l, _)| l.clone())
    };
    let panels: Vec<&str> = {
        let mut p: Vec<&str> = pic.marks.iter().map(|m| panel_of(m)).collect();
        p.dedup();
        p
    };
    let quantities = answer.get("panels").and_then(Value::as_array);
    for panel in &panels {
        let quantity = letter_of(panel).and_then(|l| {
            quantities?
                .iter()
                .find(|q| text(q, "panel") == Some(l.as_str()))
                .and_then(|q| text(q, "quantity"))
        });
        let head = format!("[{panel} chart] ");
        if let Some(line) = page.iter_mut().find(|l| l.starts_with(&head)) {
            if let Some(q) = quantity {
                line.push_str(&format!(" The vision model reads its y axis as: {q}."));
            }
            line.push_str(
                " The names of its bars are the vision model's reading of the picture; the \
                 values are the reader's.",
            );
        }
    }
    // Missed bars, each after the line of the mark to its left, else at the end of its panel.
    let missed = answer.get("missed").and_then(Value::as_array);
    let mut count: BTreeMap<String, usize> = BTreeMap::new();
    for m in missed.into_iter().flatten() {
        let Some(value) = number(m, "approx_value").filter(|v| v.is_finite()) else {
            continue;
        };
        let after = number(m, "after_id")
            .filter(|n| *n >= 0.0)
            .and_then(|n| pic.marks.get(n as usize));
        let by_letter = text(m, "panel")
            .and_then(|l| panels.iter().find(|p| letter_of(p).as_deref() == Some(l)));
        let Some(panel) = by_letter
            .copied()
            .or(after.map(|a| panel_of(a)))
            .or(panels.first().copied())
        else {
            continue;
        };
        let k = count.entry(panel.to_owned()).or_default();
        let name = who(m).unwrap_or_else(|| "a bar the reader missed".to_owned());
        let line = format!(
            "[{panel}.v{k}] {name}: about {value}, read BY EYE from the picture by the vision \
             model, not measured; no error bar read (check: a reading by eye may be far off, \
             measure it on the chart)"
        );
        *k += 1;
        let in_panel = |l: &String| CHART_LINE.captures(l).is_some_and(|c| &c[1] == panel);
        let anchor = after
            .filter(|a| panel_of(a) == panel)
            .and_then(|a| page.iter().position(|l| l.starts_with(&format!("[{a}] "))));
        let mut at = match anchor {
            Some(i) => i + 1,
            None => match page.iter().rposition(in_panel) {
                Some(i) => i + 1,
                None => continue,
            },
        };
        // After the missed bars already put there, so they keep their order.
        while page.get(at).is_some_and(|l| {
            in_panel(l) && l.contains(".v") && l.starts_with(&format!("[{panel}.v"))
        }) {
            at += 1;
        }
        page.insert(at, line);
    }
}

/// A `See` on `larch`'s own projector: thinking on, greedy, the think block hidden, as the smoke
/// test's thinking arm asked. Err without a projector.
pub fn in_process<'a>(
    larch: &'a Larch,
    stop: &'a AtomicBool,
) -> impl FnMut(&str, &[Vec<u8>]) -> Result<String, String> + 'a {
    move |prompt, pngs| {
        if !larch.sees_images() {
            return Err("the model was loaded without its image projector".into());
        }
        let images = (pngs.iter())
            .map(|b| Image::new(b.clone().into()).map(std::sync::Arc::new))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("a picture: {e}"))?;
        let params = GenParams {
            max_tokens: MAX_TOKENS,
            temperature: Some(0.0),
            thinking: Some(true),
            hide_thinking: true,
            ..GenParams::default()
        };
        let mut session = larch.session(SessionOptions::default());
        let stream = (session.send_images(prompt, &images, params)).map_err(|e| e.to_string())?;
        let mut out = String::new();
        for ev in stream {
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                return Err("stopped".into());
            }
            match ev {
                TextEvent::Text { delta, .. } => out.push_str(&delta),
                TextEvent::Done { .. } => return Ok(out),
                other => return Err(format!("{other:?}")),
            }
        }
        Ok(out)
    }
}

/// A `See` on a server with OpenAI's /v1/chat/completions that takes images (llama.cpp's
/// llama-server with `--mmproj`): the same turn as `in_process`.
pub fn over_server(url: &str) -> impl FnMut(&str, &[Vec<u8>]) -> Result<String, String> + '_ {
    move |prompt, pngs| {
        let mut content = vec![serde_json::json!({"type": "text", "text": prompt})];
        for png in pngs {
            let b64 = base64::engine::general_purpose::STANDARD.encode(png);
            content.push(serde_json::json!({
                "type": "image_url",
                "image_url": {"url": format!("data:image/png;base64,{b64}")},
            }));
        }
        let body = serde_json::json!({
            "model": "local",
            "messages": [{"role": "user", "content": content}],
            "stream": false,
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "seed": 0,
            "chat_template_kwargs": {"enable_thinking": true},
        });
        let agent = ureq::AgentBuilder::new()
            .timeout_read(std::time::Duration::from_secs(3600))
            .build();
        let url = format!("{}/v1/chat/completions", url.trim_end_matches('/'));
        let reply = match agent
            .post(&url)
            .set("Content-Type", "application/json")
            .send_string(&body.to_string())
        {
            Ok(r) => r.into_string().map_err(|e| e.to_string())?,
            Err(ureq::Error::Status(code, r)) => {
                let why = r.into_string().unwrap_or_default();
                return Err(format!("{url}: status code {code}: {}", why.trim()));
            }
            Err(e) => return Err(e.to_string()),
        };
        let reply: Value = serde_json::from_str(&reply).map_err(|e| e.to_string())?;
        Ok(reply["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pic() -> Picture {
        Picture {
            page: 3,
            picture: "p3.c0".into(),
            chart: PathBuf::from("c.png"),
            marked: PathBuf::from("m.png"),
            caption: Some("Fig. 2. Yield (a) and height (b). Mean ± SD.".into()),
            marks: vec![
                "p3.c0.0.m0".into(),
                "p3.c0.0.m1".into(),
                "p3.c0.1.m0".into(),
                "p3.c0.1.m1".into(),
            ],
        }
    }

    fn lines() -> ChartLines {
        ChartLines::from([(
            3,
            vec![
                "[p3.c0.0 chart] Values below were READ FROM A CHART.".into(),
                "[p3.c0.0.m0] mark 1 from the left: 10.2 (read to within 0.1); no error bar read"
                    .into(),
                "[p3.c0.0.m1] mark 2 from the left: 12.5 (read to within 0.1); no error bar read"
                    .into(),
                "[p3.c0.1 chart] Values below were READ FROM A CHART.".into(),
                "[p3.c0.1.m0] Control: 80 (read to within 1); no error bar read".into(),
                "[p3.c0.1.m1] mark 2 from the left: left out (range too wide)".into(),
            ],
        )])
    }

    const ANSWER: &str = r#"<think>the legend says</think>```json
{"panels": [{"panel": "a", "quantity": "Yield (t/ha)"}, {"panel": "b", "quantity": "Height (cm)"}],
 "marks": [{"id": 0, "panel": "a", "group": "2016", "series": "Control", "axis": "left", "real": true},
           {"id": 1, "panel": "a", "group": "2016", "series": "MF", "axis": "right", "real": true},
           {"id": 2, "panel": "b", "group": null, "series": null, "axis": "left", "real": false},
           {"id": "3", "panel": "b", "group": "", "series": "MF", "axis": "left", "real": true}],
 "missed": [{"panel": "a", "group": "2017", "series": "Control", "after_id": 1, "approx_value": 11},
            {"panel": "b", "group": null, "series": "MF2", "after_id": -1, "approx_value": "90"},
            {"panel": "a", "series": "no value", "after_id": 0, "approx_value": null}]}
```"#;

    #[test]
    fn names_marks_and_keeps_the_reader_s_values() {
        let mut l = lines();
        apply(&mut l, &pic(), &answer_of(ANSWER).unwrap());
        let page = &l[&3];
        assert_eq!(
            page[1],
            "[p3.c0.0.m0] 2016 | Control: 10.2 (read to within 0.1); no error bar read"
        );
        // Read on a right-hand axis: the left axis's value is left out.
        assert!(page[2].starts_with("[p3.c0.0.m1] 2016 | MF: left out (the vision model reads it"));
        // A missed bar goes after the mark to its left, read by eye and flagged.
        assert!(page[3].starts_with("[p3.c0.0.v0] 2017 | Control: about 11, read BY EYE"));
        assert!(page[0].contains("reads its y axis as: Yield (t/ha)."));
        assert!(page[4].contains("reads its y axis as: Height (cm)."));
        // No names given: the reader's stay; not a data bar: a check note, the value kept.
        assert_eq!(
            page[5],
            "[p3.c0.1.m0] Control: 80 (read to within 1); no error bar read (check: the vision \
             model says this mark may not be a data bar)"
        );
        // Left out stays left out, with the model's name.
        assert_eq!(page[6], "[p3.c0.1.m1] MF: left out (range too wide)");
        // A missed bar with no mark to its left goes at the end of its panel; one with no value is
        // not added.
        assert!(page[7].starts_with("[p3.c0.1.v0] MF2: about 90, read BY EYE"));
        assert_eq!(page.len(), 8);
    }

    #[test]
    fn a_reply_without_json_is_refused() {
        assert!(answer_of("I cannot see the chart.").is_err());
        assert!(answer_of("[1, 2]").is_err());
        assert!(answer_of("{not json}").is_err());
    }

    #[test]
    fn a_missed_bar_line_is_a_chart_line() {
        assert!(CHART_LINE.is_match("[p3.c0.0.v0] 2017 | Control: about 11"));
        assert!(CHART_LINE.is_match("[p3.c0.0.m1] 2017 | Control: 11"));
    }

    #[test]
    fn a_failed_turn_keeps_the_reader_s_lines_with_a_note() {
        let dir = tempfile::tempdir().unwrap();
        let mut p = pic();
        p.chart = dir.path().join("c.png");
        p.marked = dir.path().join("m.png");
        std::fs::write(&p.chart, b"png").unwrap();
        std::fs::write(&p.marked, b"png").unwrap();
        let text = "page one\u{c}page two\u{c}page three".to_owned();
        let mut paper = paper_of(&with_charts(&text, &lines()));
        paper.charts = Some(Charts {
            text: text.clone(),
            lines: lines(),
            pictures: vec![p],
        });
        let before = paper.doc.text.clone();
        let mut see = |_: &str, _: &[Vec<u8>]| Err::<String, String>("no projector".into());
        let notes = label(&mut paper, &mut see, &AtomicBool::new(false));
        assert_eq!(
            notes,
            ["chart p3.c0 keeps the reader's names: no projector"]
        );
        assert_eq!(paper.doc.text, before);
        assert!(paper.charts.is_none());

        let mut paper = paper_of(&with_charts(&text, &lines()));
        paper.charts = Some(Charts {
            text,
            lines: lines(),
            pictures: vec![pic_in(dir.path())],
        });
        let mut see = |_: &str, pngs: &[Vec<u8>]| {
            assert_eq!(pngs.len(), 2);
            Ok(ANSWER.to_owned())
        };
        assert!(label(&mut paper, &mut see, &AtomicBool::new(false)).is_empty());
        assert!(paper.doc.text.contains("[p3.c0.0.m0] 2016 | Control: 10.2"));
        let page3 = &paper.doc.text[paper.doc.pages[2].start..paper.doc.pages[2].end];
        assert!(page3.contains("[p3.c0.0.v0] 2017 | Control: about 11"));
        assert!(page3.trim_end().ends_with("page three"));
    }

    #[test]
    fn saved_lines_take_the_place_of_the_reader_s() {
        let text = "page one\u{c}page two\u{c}page three".to_owned();
        let mut paper = paper_of(&with_charts(&text, &lines()));
        paper.charts = Some(Charts {
            text,
            lines: lines(),
            pictures: vec![pic()],
        });
        let mut named = lines();
        apply(&mut named, &pic(), &answer_of(ANSWER).unwrap());
        let saved = named[&3].join("\n");
        use_saved(&mut paper, &saved).unwrap();
        assert_eq!(chart_lines(&paper.doc.text), named[&3]);
        assert!(use_saved(&mut paper_of("x"), "not a line").is_ok());
        let mut bad = paper_of("x");
        bad.charts = Some(Charts {
            text: "x".into(),
            lines: lines(),
            pictures: Vec::new(),
        });
        assert!(use_saved(&mut bad, "not a line").is_err());
    }

    fn paper_of(text: &str) -> Paper {
        Paper {
            doc: source::doc(
                0,
                "trial.pdf",
                "00",
                crate::folio::Rep::Pdf,
                text.to_owned(),
            ),
            cannot_check: Vec::new(),
            question: String::new(),
            cells: Vec::new(),
            tables_note: None,
            charts_note: None,
            charts: None,
            tables: Vec::new(),
            rules: None,
        }
    }

    fn pic_in(dir: &Path) -> Picture {
        Picture {
            chart: dir.join("c.png"),
            marked: dir.join("m.png"),
            ..pic()
        }
    }
}
