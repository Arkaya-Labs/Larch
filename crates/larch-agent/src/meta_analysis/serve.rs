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
//! fence; revisit when the server's does. With thinking on, the server ignores a thinking budget
//! and renders a JSON answer with thinking off, so the turn asks for thinking
//! (`enable_thinking`) with no `response_format` and samples as the model card says.

use std::time::{Duration, Instant};

use anyhow::bail;
use larch::{Finish, Timings, Usage};
use serde::Serialize;

use super::{
    extract::row_schema,
    run::{self, Extracted, Paper},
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
    let (prompt, cut) = run::prompt(paper, pages, count);
    extract_prompt(
        url,
        paper,
        (prompt, cut),
        ctx,
        (sampling, format, feedback),
        count,
    )
}

/// `paper` read over `url` as the app reads it in process (`run::extract`), for a run that
/// measures what the app does: pages from `run::reading_pages`, and a reading with `thinking` on
/// has turns of at most `run::thinking_tokens` plus an answer, or is read with thinking off,
/// sampled with `seed`, where the pages leave no room to think. At 32K a long paper leaves none,
/// though `extract` gives its thinking turn what is left of the context (about 13,500 tokens on
/// the crop papers). The server takes no thinking budget, so a turn that thinks past it eats into
/// its answer, where the app closes the thinking at the budget and still answers.
pub fn extract_as_app(
    url: &str,
    paper: &Paper,
    ctx: u32,
    (thinking, seed, format): (u32, u64, bool),
    count: &dyn Fn(&str) -> usize,
) -> (Extracted, Vec<TurnStat>) {
    let system = count(run::system()) as u32;
    let pages = run::reading_pages(ctx, system, thinking);
    let (prompt, cut) = run::prompt(paper, pages, count);
    let budget = run::thinking_tokens(ctx, system, count(&prompt) as u32, thinking);
    let sampling = match (thinking, budget) {
        (0, _) => Sampling::Greedy,
        (_, 0) => Sampling::Plain(seed),
        _ => Sampling::Thinking(seed),
    };
    let most = budget + run::answer_tokens(ctx);
    let mut x = extract_turns(
        url,
        paper,
        (prompt, cut),
        ctx,
        (sampling, format, true),
        most,
        count,
    );
    x.0.thinking = budget;
    x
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
    let max = |messages: &[serde_json::Value]| -> u32 {
        if !thinking {
            return answer;
        }
        let used: usize = (messages.iter())
            .map(|m| count(m["content"].as_str().unwrap_or("")) + 8)
            .sum();
        think_most.min(ctx.saturating_sub(used as u32 + 512))
    };
    let (mut answers, mut stats, mut error) = (Vec::new(), Vec::new(), None);
    match turn(url, &messages, (sampling, format), max(&messages), count) {
        Ok((first, stat)) => {
            let again = feedback.then(|| run::retry_for(paper, &first)).flatten();
            messages.push(serde_json::json!({"role": "assistant", "content": first.text}));
            answers.push(first);
            stats.push(stat);
            if let Some(again) = again {
                messages.push(serde_json::json!({"role": "user", "content": again}));
                match turn(url, &messages, (sampling, format), max(&messages), count) {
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
