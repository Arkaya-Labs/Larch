//! Extraction turns sent to a running server instead of a model in this process: `larch serve`,
//! or another server with OpenAI's /v1/chat/completions. A run then uses that server's build and
//! memory settings, such as the 16 GB setup that keeps a fifth of a 35B's experts in memory.
//!
//! One paper is read as `run::extract` reads it in process: one turn, and one feedback turn on
//! its sure failures. Its pages are sized as a thinking-off run sizes them, so a thinking run
//! reads the same text, and the server sends no thinking back in the history, so a thinking turn
//! has what is left of the context.
//!
//! Thinking off, the first reading is greedy and, with `format`, held to the form by
//! `response_format`. Qwen 4 opens a JSON answer with a ```` ```json ```` fence, and the server's
//! `response_format` holds the reply to `[` first, so m18 answered `[]` for every crop paper (Mac,
//! 28 Dec): send no format for it. The in-process grammar (`ask_docs::list_grammar`) allows the
//! fence; revisit when the server's does. With thinking on, the server renders a JSON answer with
//! thinking off, so the turn asks for thinking (`enable_thinking`) with no `response_format` and
//! samples as the model card says. It sends the turn's thinking budget (`thinking_budget`), which
//! `larch serve` closes the think block at, as the app does in process; a server that ignores it
//! lets a long think spend the answer's tokens, as two test readings did (Mac, 31 Dec and 1 Jan).

use std::time::{Duration, Instant};

use anyhow::bail;
use larch::{Finish, Timings, Usage};
use serde::Serialize;

use super::{
    extract::{Row, row_schema},
    method::{self, Method},
    protocol,
    run::{self, Extracted, Paper},
    verify,
};
use crate::workers::Answer;

/// How one reading of a paper samples its turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Sampling {
    /// Thinking off, greedy: a first reading.
    Greedy,
    /// Thinking off, sampled as Qwen 4's card says for its non-thinking mode (temperature 0.7,
    /// top_p 0.8, top_k 20) with this seed: a second reading that greedy decoding would repeat.
    Plain(u64),
    /// Thinking on, sampled as the card says for thinking (temperature 1.0, top_p 0.95, top_k 20)
    /// with this seed.
    Thinking(u64),
}

impl Sampling {
    /// Whether the turns think.
    pub fn thinks(self) -> bool {
        matches!(self, Sampling::Thinking(_))
    }
}

/// One turn's measurements and text, for the audit.
#[derive(Clone, Debug, Default, Serialize)]
pub struct TurnStat {
    /// Wall time of the request.
    pub seconds: f64,
    /// Prompt tokens, as the server counted them.
    pub prompt_tokens: u32,
    /// Generated tokens, thinking included, as the server counted them.
    pub completion_tokens: u32,
    /// Tokens of `reasoning_content`, as the run's tokenizer counts them.
    pub thinking_tokens: usize,
    /// The server's finish reason ("stop", "length").
    pub finish_reason: String,
    /// The token limit the turn was sent with.
    pub max_tokens: u32,
    /// The reply's text as the server sent it (its thinking left out).
    pub reply: String,
    /// The thinking the server sent beside the reply, to tell long thinking from a loop when a
    /// turn thinks to its limit.
    pub thinking: String,
    /// For the turn that lists the candidates (`verified`), each change the rules made, by row.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub picks: Vec<String>,
    /// For the turn that lists the candidates, the rows as read, before the rules picked.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rows_before: Option<Vec<Row>>,
}

/// The most tokens a thinking turn may take: what the context leaves after the messages, less
/// 512 for the template, and at most 16,000 (the 16 GB setup's room for thinking and answer).
pub const THINK_TURN_TOKENS: u32 = 16_000;

/// One model turn: `messages` to `url`'s /v1/chat/completions, as an `Answer`, with at most
/// `max_tokens`. `count` counts tokens of the thinking for the audit.
pub fn turn(
    url: &str,
    messages: &[serde_json::Value],
    (sampling, format): (Sampling, bool),
    max_tokens: u32,
    count: &dyn Fn(&str) -> usize,
) -> anyhow::Result<(Answer, TurnStat)> {
    turn_within(url, messages, (sampling, format), (max_tokens, None), count)
}

/// [`turn`], a thinking turn's think block closed after `budget` tokens when given.
fn turn_within(
    url: &str,
    messages: &[serde_json::Value],
    (sampling, format): (Sampling, bool),
    (max_tokens, budget): (u32, Option<u32>),
    count: &dyn Fn(&str) -> usize,
) -> anyhow::Result<(Answer, TurnStat)> {
    let mut body = serde_json::json!({
        "model": "local",
        "messages": messages,
        "stream": false,
        "max_tokens": max_tokens,
    });
    let sampled = |body: &mut serde_json::Value, (t, p): (f64, f64), seed: u64| {
        for (k, v) in [
            ("temperature", t),
            ("top_p", p),
            ("min_p", 0.0),
            ("presence_penalty", 0.0),
        ] {
            body[k] = v.into();
        }
        // An integer: the server refuses top_k 20.0 (Mac, arm C, 28 Dec).
        body["top_k"] = 20.into();
        body["seed"] = seed.into();
    };
    match sampling {
        Sampling::Greedy | Sampling::Plain(_) => {
            body["reasoning_effort"] = "none".into();
            match sampling {
                Sampling::Plain(seed) => sampled(&mut body, (0.7, 0.8), seed),
                _ => {
                    body["temperature"] = 0.into();
                    body["seed"] = 0.into();
                }
            }
            if format {
                body["response_format"] = serde_json::json!({
                    "type": "json_schema",
                    "json_schema": {"name": "rows", "schema": {"type": "array", "items": row_schema()}},
                });
            }
        }
        Sampling::Thinking(seed) => {
            body["chat_template_kwargs"] = serde_json::json!({"enable_thinking": true});
            sampled(&mut body, (1.0, 0.95), seed);
            if let Some(budget) = budget {
                body["thinking_budget"] = budget.into();
            }
        }
    }
    let agent = ureq::AgentBuilder::new()
        .timeout_read(Duration::from_secs(4 * 3600))
        .build();
    let url = format!("{}/v1/chat/completions", url.trim_end_matches('/'));
    let start = Instant::now();
    // A refusal's reason is in its body, which ureq's error leaves out: keep it in the error.
    let reply = match (agent.post(&url))
        .set("Content-Type", "application/json")
        .send_string(&serde_json::to_string(&body)?)
    {
        Ok(r) => r.into_string()?,
        Err(ureq::Error::Status(code, r)) => {
            let why = r.into_string().unwrap_or_default();
            bail!("{url}: status code {code}: {}", why.trim());
        }
        Err(e) => return Err(e.into()),
    };
    let reply: serde_json::Value = serde_json::from_str(&reply)?;
    let choice = &reply["choices"][0];
    let text = choice["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let reasoning = choice["message"]["reasoning_content"]
        .as_str()
        .unwrap_or("");
    let tokens = |k: &str| reply["usage"][k].as_u64().unwrap_or(0) as u32;
    let finish = choice["finish_reason"].as_str().unwrap_or("").to_owned();
    let stat = TurnStat {
        seconds: start.elapsed().as_secs_f64(),
        prompt_tokens: tokens("prompt_tokens"),
        completion_tokens: tokens("completion_tokens"),
        thinking_tokens: count(reasoning),
        finish_reason: finish.clone(),
        max_tokens,
        reply: text.clone(),
        thinking: reasoning.to_owned(),
        ..TurnStat::default()
    };
    let answer = Answer {
        session: 0,
        text,
        finish: match finish.as_str() {
            "length" => Finish::Length,
            _ => Finish::Eos,
        },
        usage: Usage {
            prompt_tokens: stat.prompt_tokens,
            completion_tokens: stat.completion_tokens,
            cached_tokens: 0,
        },
        timings: Timings::default(),
        thinking: (!reasoning.is_empty()).then(|| reasoning.to_owned()),
    };
    Ok((answer, stat))
}

/// `paper` read once over `url` in a context of `ctx` tokens: one turn, and one feedback turn
/// when `feedback` and the first answer has sure failures (`run::retry_for`). `count` counts
/// tokens as the server's model does. A failed turn is kept as the paper's error, so one paper
/// does not stop a run.
pub fn extract(
    url: &str,
    paper: &Paper,
    ctx: u32,
    (sampling, format, feedback): (Sampling, bool, bool),
    count: &dyn Fn(&str) -> usize,
) -> (Extracted, Vec<TurnStat>) {
    let pages = run::page_tokens(ctx, count(run::system()) as u32, 0);
    if method::method() == Some(Method::Halpern) {
        return halpern(url, paper, (pages, ctx), count);
    }
    let (prompt, cut, sketch) = match outlined(url, paper, pages, count) {
        Ok(x) => x,
        Err(failed) => return (*failed, Vec::new()),
    };
    let read = |turn: String| {
        extract_prompt(
            url,
            paper,
            (turn, cut),
            ctx,
            (sampling, format, feedback),
            count,
        )
    };
    let (x, stats) = rest_of(&prompt, read(prompt.clone()), read, count);
    let (x, stats) = verified(url, paper, (pages, ctx), (x, stats), count);
    (x, sketch.into_iter().chain(stats).collect())
}

/// `read` (a reading of one user turn) of `prompt`, with its list gone on in fresh readings while
/// the token limit leaves it short, as `run::extract` goes on in process: each reads
/// `run::rest_prompt` over `prompt`, and its turns follow the reading's.
fn rest_of(
    prompt: &str,
    (mut x, mut stats): (Extracted, Vec<TurnStat>),
    read: impl Fn(String) -> (Extracted, Vec<TurnStat>),
    count: &dyn Fn(&str) -> usize,
) -> (Extracted, Vec<TurnStat>) {
    for _ in 0..run::REST_READINGS {
        if !run::is_short(&x) {
            break;
        }
        let (rest, more) = read(run::rest_prompt(prompt, &x.rows, count));
        stats.extend(more);
        if !run::go_on(&mut x, rest) {
            break;
        }
    }
    (x, stats)
}

/// The reading `x` with the review's rules picking each row's form and count among the sets of
/// values the paper prints (`verify`), when `verify::verify` is on and the run has rules: one
/// greedy turn with no format, at most `run::answer_tokens(ctx)`, lists the candidates from the
/// question, the rows and the pages within `pages` tokens, and code picks (`verify::pick`), with a
/// sure problem the row did not have stopping a pick. The turn has no rules in it, so their
/// wording cannot move the list. Its stat follows the reading's, with the picks and the rows as
/// read. A failed turn leaves the rows as read, and says so in the paper's error.
fn verified(
    url: &str,
    paper: &Paper,
    (pages, ctx): (u32, u32),
    (x, stats): (Extracted, Vec<TurnStat>),
    count: &dyn Fn(&str) -> usize,
) -> (Extracted, Vec<TurnStat>) {
    match protocol::rules() {
        Ok(Some(rules)) if verify::verify() => {
            listed(url, paper, rules, (pages, ctx), (x, stats), count)
        }
        _ => (x, stats),
    }
}

/// `verified` with the run's `rules`.
fn listed(
    url: &str,
    paper: &Paper,
    rules: &protocol::Rules,
    (pages, ctx): (u32, u32),
    (mut x, mut stats): (Extracted, Vec<TurnStat>),
    count: &dyn Fn(&str) -> usize,
) -> (Extracted, Vec<TurnStat>) {
    if x.rows.is_empty() {
        return (x, stats);
    }
    let ask = verify::ask(&x.rows);
    let left = pages.saturating_sub(count(&ask) as u32 + 16);
    let (_, text, _) = run::prompt_parts(paper, left, count);
    let user = format!("Question: {}\n\n{ask}\n\n{text}", paper.question.trim());
    let messages = [
        serde_json::json!({"role": "system", "content": verify::CANDIDATES_SYSTEM}),
        serde_json::json!({"role": "user", "content": user}),
    ];
    match turn(
        url,
        &messages,
        (Sampling::Greedy, false),
        run::answer_tokens(ctx),
        count,
    ) {
        Ok((answer, mut stat)) => {
            let found = verify::candidates(&answer.text);
            let passes = |r: &Row| !run::checks(paper, r).iter().any(|p| p.sure());
            let (rows, picks) = verify::pick(rules, &x.rows, &found, &passes);
            x.problems = rows.iter().map(|r| run::checks(paper, r)).collect();
            stat.rows_before = Some(std::mem::replace(&mut x.rows, rows));
            stat.picks = picks;
            x.prompt_tokens += stat.prompt_tokens;
            x.generated_tokens += stat.completion_tokens;
            stats.push(stat);
        }
        Err(e) => {
            x.error
                .get_or_insert(format!("the candidate list failed: {e}"));
        }
    }
    (x, stats)
}

/// `paper` read whole by Halpern's method (`method`): his skill and schema as the system prompt,
/// Larch's user turn within `pages` tokens as the user turn, one greedy turn with no format and
/// at most `run::answer_tokens(ctx)`, and his observations read as rows (`method::rows`). There is
/// no feedback turn. A reply that cannot be read is the paper's error, and stays in its stat.
fn halpern(
    url: &str,
    paper: &Paper,
    (pages, ctx): (u32, u32),
    count: &dyn Fn(&str) -> usize,
) -> (Extracted, Vec<TurnStat>) {
    let (prompt, cut) = run::prompt(paper, pages, count);
    let messages = [
        serde_json::json!({"role": "system", "content": method::halpern_system()}),
        serde_json::json!({"role": "user", "content": prompt}),
    ];
    let reply = turn(
        url,
        &messages,
        (Sampling::Greedy, false),
        run::answer_tokens(ctx),
        count,
    );
    let (mut answer, stat) = match reply {
        Ok(x) => x,
        Err(e) => {
            let mut x = run::judged(paper, cut, &[], None);
            x.error = Some(e.to_string());
            return (x, Vec::new());
        }
    };
    let read = method::rows(&answer.text);
    if let Ok(rows) = &read {
        answer.text = serde_json::to_string(rows).unwrap_or_default();
    }
    let mut x = run::judged(paper, cut, &[answer], None);
    if let Err(e) = read {
        x.error = Some(format!("Halpern's JSON could not be read: {e}"));
    }
    (x, vec![stat])
}

/// `paper`'s user turn within `pages` tokens (`run::prompt`), and with `run::outline` the study
/// skeleton before its pages, from a greedy call of its own (`skeleton`), whose stat comes back
/// beside it. A failed skeleton call is the paper's error: the `Err` is the paper's `Extracted`.
fn outlined(
    url: &str,
    paper: &Paper,
    pages: u32,
    count: &dyn Fn(&str) -> usize,
) -> Result<(String, bool, Option<TurnStat>), Box<Extracted>> {
    if !run::outline() {
        let (prompt, cut) = run::prompt(paper, pages, count);
        return Ok((prompt, cut, None));
    }
    let (question, text, cut) = run::prompt_parts(paper, pages, count);
    match skeleton(url, &text, count) {
        Ok((sketch, stat)) => {
            let prompt = format!(
                "{question}{}\n{}\n\n{text}",
                run::SKELETON_HEAD,
                sketch.trim()
            );
            Ok((prompt, cut, Some(stat)))
        }
        Err(e) => {
            let mut x = run::judged(paper, cut, &[], None);
            x.error = Some(format!("the skeleton call failed: {e}"));
            Err(Box::new(x))
        }
    }
}

/// LUMEN's round 1 over `url`: `run::SKELETON_SYSTEM` and the paper's `pages`, greedy, with no
/// format and at most `run::OUTLINE_TOKENS`. The skeleton is its reply as written.
pub fn skeleton(
    url: &str,
    pages: &str,
    count: &dyn Fn(&str) -> usize,
) -> anyhow::Result<(String, TurnStat)> {
    let messages = [
        serde_json::json!({"role": "system", "content": run::SKELETON_SYSTEM}),
        serde_json::json!({"role": "user", "content": pages}),
    ];
    let (answer, stat) = turn(
        url,
        &messages,
        (Sampling::Greedy, false),
        run::OUTLINE_TOKENS,
        count,
    )?;
    Ok((answer.text, stat))
}

/// `paper` read over `url` as the app reads it in process (`run::extract`), for a run that
/// measures what the app does: pages from `run::reading_pages`, and a reading with `thinking` on
/// has turns of at most `run::thinking_tokens` plus an answer, or is read with thinking off,
/// sampled with `seed`, where the pages leave no room to think. At 32K a long paper leaves none,
/// though `extract` gives its thinking turn what is left of the context (about 13,500 tokens on
/// the crop papers). Each thinking turn sends its budget, which `larch serve` closes the thinking
/// at, as the app does, so the turn still answers.
pub fn extract_as_app(
    url: &str,
    paper: &Paper,
    ctx: u32,
    (thinking, seed, format): (u32, u64, bool),
    count: &dyn Fn(&str) -> usize,
) -> (Extracted, Vec<TurnStat>) {
    let system = count(run::system()) as u32;
    let pages = run::reading_pages(ctx, system, thinking);
    if method::method() == Some(Method::Halpern) {
        return halpern(url, paper, (pages, ctx), count);
    }
    let (prompt, cut, sketch) = match outlined(url, paper, pages, count) {
        Ok(x) => x,
        Err(failed) => return (*failed, Vec::new()),
    };
    let budget = run::thinking_tokens(ctx, system, count(&prompt) as u32, thinking);
    let sampling = match (thinking, budget) {
        (0, _) => Sampling::Greedy,
        (_, 0) => Sampling::Plain(seed),
        _ => Sampling::Thinking(seed),
    };
    let read = |turn: String| {
        // A rest reading's turn is longer, so its thinking has what that leaves.
        let budget = match sampling {
            Sampling::Thinking(_) => {
                run::thinking_tokens(ctx, system, count(&turn) as u32, thinking)
            }
            _ => budget,
        };
        let most = budget + run::answer_tokens(ctx);
        extract_turns(
            url,
            paper,
            (turn, cut),
            ctx,
            (sampling, format, true),
            most,
            count,
        )
    };
    let mut x = rest_of(&prompt, read(prompt.clone()), read, count);
    x.0.thinking = budget;
    let (x, stats) = verified(url, paper, (pages, ctx), x, count);
    (x, sketch.into_iter().chain(stats).collect())
}

/// `extract` with the paper's user turn given (`prompt`, and whether pages were left out of it):
/// the extra reading of what the readings missed (`gaps::prompt`) reads this way.
pub fn extract_prompt(
    url: &str,
    paper: &Paper,
    (prompt, cut): (String, bool),
    ctx: u32,
    (sampling, format, feedback): (Sampling, bool, bool),
    count: &dyn Fn(&str) -> usize,
) -> (Extracted, Vec<TurnStat>) {
    extract_turns(
        url,
        paper,
        (prompt, cut),
        ctx,
        (sampling, format, feedback),
        THINK_TURN_TOKENS,
        count,
    )
}

/// `extract_prompt` with a thinking turn's tokens at most `think_most` (thinking and answer).
fn extract_turns(
    url: &str,
    paper: &Paper,
    (prompt, cut): (String, bool),
    ctx: u32,
    (sampling, format, feedback): (Sampling, bool, bool),
    think_most: u32,
    count: &dyn Fn(&str) -> usize,
) -> (Extracted, Vec<TurnStat>) {
    let answer = run::answer_tokens(ctx);
    let mut messages = vec![
        serde_json::json!({"role": "system", "content": run::system()}),
        serde_json::json!({"role": "user", "content": prompt}),
    ];
    let thinking = sampling.thinks();
    // A thinking turn's tokens and, as the app's, its think block's budget: what is left after
    // the answer's, so a long think still leaves the answer its tokens.
    let max = |messages: &[serde_json::Value]| -> (u32, Option<u32>) {
        if !thinking {
            return (answer, None);
        }
        let used: usize = (messages.iter())
            .map(|m| count(m["content"].as_str().unwrap_or("")) + 8)
            .sum();
        let most = think_most.min(ctx.saturating_sub(used as u32 + 512));
        (most, Some(most.saturating_sub(answer)))
    };
    let (mut answers, mut stats, mut error) = (Vec::new(), Vec::new(), None);
    match turn_within(url, &messages, (sampling, format), max(&messages), count) {
        Ok((first, stat)) => {
            let again = feedback.then(|| run::retry_for(paper, &first)).flatten();
            messages.push(serde_json::json!({"role": "assistant", "content": first.text}));
            answers.push(first);
            stats.push(stat);
            if let Some(again) = again {
                messages.push(serde_json::json!({"role": "user", "content": again}));
                match turn_within(url, &messages, (sampling, format), max(&messages), count) {
                    Ok((second, stat)) => {
                        answers.push(second);
                        stats.push(stat);
                    }
                    Err(e) => error = Some(e.to_string()),
                }
            }
        }
        Err(e) => error = Some(e.to_string()),
    }
    let mut x = run::judged(paper, cut, &answers, None);
    if let Some(e) = error {
        x.error.get_or_insert(e);
    }
    (x, stats)
}

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        thread,
    };

    use super::*;
    use crate::folio::{Rep, source};

    /// A server that answers each request with the next of `replies`' texts, and returns the
    /// request bodies it got.
    fn server(replies: Vec<&'static str>) -> (String, thread::JoinHandle<Vec<serde_json::Value>>) {
        server_ending(replies.into_iter().map(|t| (t, "stop")).collect())
    }

    /// `server`, with each reply's finish reason given beside its text.
    fn server_ending(
        replies: Vec<(&'static str, &'static str)>,
    ) -> (String, thread::JoinHandle<Vec<serde_json::Value>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a port");
        let url = format!("http://{}", listener.local_addr().expect("an address"));
        let handle = thread::spawn(move || {
            let mut bodies = Vec::new();
            for (text, finish) in replies {
                let (stream, _) = listener.accept().expect("a request");
                let mut reader = BufReader::new(stream.try_clone().expect("a stream"));
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).expect("a header");
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        length = v.trim().parse().expect("a length");
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).expect("a body");
                bodies.push(serde_json::from_slice(&body).expect("JSON"));
                let reply = serde_json::json!({
                    "choices": [{"message": {"content": text}, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                })
                .to_string();
                let mut stream = stream;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{reply}",
                    reply.len()
                )
                .expect("a reply");
            }
            bodies
        });
        (url, handle)
    }

    /// With the skeleton on, a call of its own reads the pages under LUMEN's round-1 prompt with no
    /// format, and the reading has the skeleton between the question and the pages.
    #[test]
    fn a_skeleton_call_comes_before_the_reading() {
        let paper = Paper {
            doc: source::doc(
                0,
                "trial.pdf",
                "",
                Rep::Pdf,
                "Four replicate plots.\u{c}".into(),
            ),
            cannot_check: Vec::new(),
            question: "Biostimulant vs untreated control: grain yield.".into(),
            cells: Vec::new(),
            tables_note: None,
            charts_note: None,
            charts: None,
            tables: Vec::new(),
            rules: None,
        };
        let sketch = r#"{"arms": [{"name": "Kelpak"}], "n_per_arm": {"Kelpak": 4}}"#;
        let (url, bodies) = server(vec![sketch, "[]"]);
        let count = |t: &str| t.len() / 4;
        let (question, text, _) = run::prompt_parts(&paper, 10_000, &count);
        let (got, stat) = skeleton(&url, &text, &count).expect("a skeleton");
        assert_eq!(
            (got.as_str(), stat.max_tokens),
            (sketch, run::OUTLINE_TOKENS)
        );
        let prompt = format!("{question}{}\n{got}\n\n{text}", run::SKELETON_HEAD);
        let (x, stats) = extract_prompt(
            &url,
            &paper,
            (prompt, false),
            32_768,
            (Sampling::Greedy, true, true),
            &count,
        );
        let bodies = bodies.join().expect("the server");
        assert_eq!((bodies.len(), stats.len()), (2, 1));
        let first = &bodies[0];
        assert!(first.get("response_format").is_none());
        assert_eq!(first["messages"][0]["content"], run::SKELETON_SYSTEM);
        assert_eq!(first["messages"][1]["content"], text.as_str());
        let reading = bodies[1]["messages"][1]["content"]
            .as_str()
            .expect("a user turn");
        assert!(reading.starts_with("Question: Biostimulant"));
        let at = |part: &str| reading.find(part).expect(part);
        assert!(at(run::SKELETON_HEAD) < at(sketch) && at(sketch) < at("[Page 1]"));
        assert!(bodies[1].get("response_format").is_some());
        assert_eq!((x.first, x.error), (Ok(Vec::new()), None));
    }

    /// A reading whose list the token limit leaves short after its rest turn goes on in fresh
    /// readings of its own turn and the rows' labels, as the app's does, until the list ends, more
    /// than two readings if it needs them, and the rows are joined.
    #[test]
    fn a_short_list_goes_on_over_the_server() {
        let text = "Table 2. Yield. Kelpak 5.42 and Control 4.87 (n = 4).\u{c}";
        let paper = Paper {
            doc: source::doc(0, "trial.pdf", "", Rep::Pdf, text.into()),
            cannot_check: Vec::new(),
            question: "Biostimulant vs untreated control: grain yield.".into(),
            cells: Vec::new(),
            tables_note: None,
            charts_note: None,
            charts: None,
            tables: Vec::new(),
            rules: None,
        };
        const ROW: &str = r#"{"treatment": "Kelpak", "control": "Control", "outcome": "grain yield",
 "site": null, "year": "YEAR", "unit": "t ha-1", "spread_type": "none",
 "treatment_mean": {"value": "5.42", "page": 1, "quote": "Kelpak 5.42"},
 "treatment_spread": null, "treatment_n": {"value": "4", "page": 1, "quote": "(n = 4)"},
 "control_mean": {"value": "4.87", "page": 1, "quote": "Control 4.87"},
 "control_spread": null, "control_n": {"value": "4", "page": 1, "quote": "(n = 4)"},
 "p_value": null, "note": null}"#;
        let rows = |years: &[&str]| -> String {
            let all: Vec<String> = years.iter().map(|y| ROW.replace("YEAR", y)).collect();
            all.join(",\n")
        };
        let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
        let cut =
            |years: &[&str]| -> &'static str { leak(format!("[\n{},\n{{\"treat", rows(years))) };
        let (url, bodies) = server_ending(vec![
            (cut(&["2019", "2020"]), "length"),
            (cut(&["2021"]), "length"),
            (cut(&["2022"]), "length"),
            (cut(&["2023"]), "length"),
            (cut(&["2024"]), "length"),
            (cut(&["2025"]), "length"),
            (leak(format!("[\n{}\n]", rows(&["2026"]))), "stop"),
        ]);
        let count = |t: &str| t.len() / 4;
        let (x, stats) = extract(
            &url,
            &paper,
            32_768,
            (Sampling::Greedy, false, true),
            &count,
        );
        let bodies = bodies.join().expect("the server");
        // The first reading and two rest readings each end at the limit; a third ends the list.
        assert_eq!((bodies.len(), stats.len()), (7, 7));
        let years: Vec<_> = (x.rows.iter())
            .map(|r| r.year.as_deref().unwrap())
            .collect();
        let all = [
            "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026",
        ];
        assert_eq!(years, all);
        assert!(!run::is_short(&x), "{:?}", x.error);
        let first = bodies[0]["messages"][1]["content"]
            .as_str()
            .expect("a turn");
        let rest = bodies[2]["messages"][1]["content"]
            .as_str()
            .expect("a turn");
        assert_eq!(bodies[2]["messages"].as_array().map(Vec::len), Some(2));
        assert!(rest.starts_with(first.trim_end()), "{rest}");
        assert!(rest.contains("gave 3 rows"), "{rest}");
        // Each later rest reading names all the rows read before it.
        for (body, given) in [(4, 5), (6, 7)] {
            let turn = bodies[body]["messages"][1]["content"].as_str();
            let turn = turn.expect("a turn");
            assert!(turn.contains(&format!("gave {given} rows")), "{turn}");
        }
    }

    /// A thinking reading sends its think block's budget, its tokens less the answer's, as the
    /// app closes its thinking there; a reading with thinking off sends none.
    #[test]
    fn a_thinking_reading_sends_its_budget() {
        let paper = Paper {
            doc: source::doc(0, "trial.pdf", "", Rep::Pdf, "Four plots.\u{c}".into()),
            cannot_check: Vec::new(),
            question: "Biostimulant vs untreated control: grain yield.".into(),
            cells: Vec::new(),
            tables_note: None,
            charts_note: None,
            charts: None,
            tables: Vec::new(),
            rules: None,
        };
        let count = |t: &str| t.len() / 4;
        let (url, bodies) = server(vec!["[]", "[]"]);
        for sampling in [Sampling::Thinking(1), Sampling::Greedy] {
            extract_prompt(
                &url,
                &paper,
                ("Question: yield.".into(), false),
                32_768,
                (sampling, false, false),
                &count,
            );
        }
        let bodies = bodies.join().expect("the server");
        let answer = run::answer_tokens(32_768);
        assert_eq!(bodies[0]["max_tokens"], THINK_TURN_TOKENS);
        assert_eq!(bodies[0]["thinking_budget"], THINK_TURN_TOKENS - answer);
        assert!(bodies[1].get("thinking_budget").is_none(), "{}", bodies[1]);
    }

    /// With the rules picking, a turn of its own lists the other sets for the rows read, with no
    /// rules and no format, and the rules' form replaces the row's when one set fits.
    #[test]
    fn the_rules_pick_from_the_listed_candidates() {
        let paper = Paper {
            doc: source::doc(
                0,
                "trial.pdf",
                "",
                Rep::Pdf,
                "Week 52 change 7.8 (0.4) and 1.7 (0.6). Week 52 score 38.1 (9.5) and 31.5 \
                 (7.4).\u{c}"
                    .into(),
            ),
            cannot_check: Vec::new(),
            question: "Drug vs placebo: score at week 52.".into(),
            cells: Vec::new(),
            tables_note: None,
            charts_note: None,
            charts: None,
            tables: Vec::new(),
            rules: None,
        };
        let cite = |v: &str, q: &str| serde_json::json!({"value": v, "page": 1, "quote": q});
        let read = serde_json::json!([{
            "treatment": "Drug", "control": "Placebo", "outcome": "score", "time_point": "week 52",
            "measure": "change", "spread_type": "SD",
            "treatment_mean": cite("7.8", "change 7.8 (0.4)"),
            "treatment_spread": cite("0.4", "change 7.8 (0.4)"), "treatment_n": null,
            "control_mean": cite("1.7", "1.7 (0.6)"), "control_spread": cite("0.6", "1.7 (0.6)"),
            "control_n": null, "p_value": null, "note": "outside the rules: only change"
        }]);
        let listed_json = serde_json::json!([{
            "row": 1, "kind": "values", "form": "mean", "time_point": "Week 52", "spread_type": "SD",
            "treatment_mean": cite("38.1", "score 38.1 (9.5)"),
            "treatment_spread": cite("9.5", "score 38.1 (9.5)"),
            "control_mean": cite("31.5", "31.5 (7.4)"), "control_spread": cite("7.4", "31.5 (7.4)")
        }]);
        let replies: Vec<&'static str> = vec![
            Box::leak(read.to_string().into_boxed_str()),
            Box::leak(listed_json.to_string().into_boxed_str()),
        ];
        let (url, bodies) = server(replies);
        let count = |t: &str| t.len() / 4;
        let (x, stats) = extract_prompt(
            &url,
            &paper,
            run::prompt(&paper, 10_000, &count),
            32_768,
            (Sampling::Greedy, false, false),
            &count,
        );
        let rules = protocol::Rules::parse("Form: final value").expect("rules");
        let (x, stats) = listed(&url, &paper, &rules, (10_000, 32_768), (x, stats), &count);
        let bodies = bodies.join().expect("the server");
        assert_eq!((bodies.len(), stats.len()), (2, 2));
        let listing = &bodies[1];
        assert!(listing.get("response_format").is_none());
        assert_eq!(listing["messages"][0]["content"], verify::CANDIDATES_SYSTEM);
        let user = listing["messages"][1]["content"]
            .as_str()
            .expect("a user turn");
        assert!(user.starts_with("Question: Drug vs placebo"));
        assert!(user.contains("Row 1: Drug vs Placebo, score, time point week 52: change 7.8"));
        assert!(!user.contains("The review's rules"));
        let row = &x.rows[0];
        assert_eq!(
            row.treatment_mean.as_ref().map(|c| c.value.as_str()),
            Some("38.1")
        );
        assert_eq!(stats[1].picks.len(), 1);
        let before = stats[1].rows_before.as_ref().expect("the rows as read");
        assert_eq!(
            before[0].treatment_mean.as_ref().map(|c| c.value.as_str()),
            Some("7.8")
        );
        assert_eq!(x.problems.len(), 1);
        assert_eq!(x.error, None);
    }
}
