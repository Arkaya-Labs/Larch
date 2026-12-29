//! Tool calls read from the model's text in its own format, shared by `larch serve` and the agent.
//! Every error's `Display` is the sentence an agent loop feeds back to the model.

use std::fmt;

use larch_engine::grammar::escape;
use serde_json::{Value, json};

use crate::api::{Grammar, GrammarError, json_schema_regex};

/// The tool-call format a model was trained on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`
    Qwen3,
    /// `<|python_tag|>{"name": ..., "parameters": {...}}`, or that object bare, ending the reply.
    Llama3,
    /// `[TOOL_CALLS][{"name": ..., "arguments": {...}}]`, or that array bare, ending the reply.
    Mistral,
    /// Inkling 2's messages: `<|message_model|>NAME<|content_invoke_tool_json|>{"name":...,
    /// "args":{...}}<|end_message|>`, one message per call, beside `<|content_thinking|>` and
    /// `<|content_text|>` messages of the same shape. Its GGUFs make every tag a control token;
    /// the tokenizer shows [`INKLING_TAGS`] as text, so the reply reads.
    Inkling,
}

pub use larch_model::INKLING_TAGS;

impl Family {
    /// The text that opens a call in this format.
    pub fn marker(self) -> &'static str {
        match self {
            Self::Qwen3 => "<tool_call>",
            Self::Llama3 => "<|python_tag|>",
            Self::Mistral => "[TOOL_CALLS]",
            Self::Inkling => "<|content_invoke_tool_json|>",
        }
    }

    /// Each text that opens a call in this format, with its closing tag: the marker, and for
    /// Qwen3 the `<function-call>` wrapper Qwen3-30B-A3B writes at times outside the grammar
    /// (twice on the M5's source-files-003, 31 Oct), read as the same call. Inkling 2's call opens
    /// at its message's start, before the name: the stream strips the other messages' tags, so
    /// `<|message_model|>` in an answer starts a call.
    pub fn wrappers(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::Qwen3 => &[
                ("<tool_call>", "</tool_call>"),
                ("<function-call>", "</function-call>"),
            ],
            Self::Llama3 => &[("<|python_tag|>", "")],
            Self::Mistral => &[("[TOOL_CALLS]", "")],
            Self::Inkling => &[("<|message_model|>", "<|end_message|>")],
        }
    }
}

/// One tool call: the name and its arguments object.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    /// The tool's name as the model wrote it.
    pub name: String,
    /// The arguments object.
    pub args: Value,
}

/// A malformed reply; `Display` is the message the model gets back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    /// The reply ended inside `<think>`, usually at `max_tokens`.
    UnclosedThinking,
    /// The call is not JSON; `byte` is where the JSON parser stopped, counted from 1.
    InvalidJson {
        /// serde_json's reason, without its position.
        message: String,
        /// Position in the call's JSON text.
        byte: usize,
    },
    /// The call is JSON but has no `name` string.
    MissingName,
    /// The arguments are not a JSON object.
    ArgsNotObject,
    /// More calls than were read: a second one in a format that takes one per reply, or a Qwen
    /// call after `Parsed::later`'s that does not read. The first is still returned.
    MultipleCalls,
    /// An XML-body call's `<function=...>` or `<parameter=...>` tag is broken; says how.
    MalformedTag(String),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnclosedThinking => f.write_str(
                "the reply ran out of space inside <think>; answer or call a tool directly, without thinking first",
            ),
            Self::InvalidJson { message, byte } => {
                write!(f, "tool call is not valid JSON: {message} at byte {byte}")
            }
            Self::MissingName => f.write_str("tool call has no \"name\" string"),
            Self::ArgsNotObject => f.write_str("tool call arguments must be a JSON object"),
            Self::MultipleCalls => f.write_str(
                "only one tool call per reply: the first call is used and the others are ignored",
            ),
            Self::MalformedTag(why) => write!(f, "tool call has a malformed tag: {why}"),
        }
    }
}

/// One reply, split into thinking, the text before the call, the call and what went wrong.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Parsed {
    /// The text up to `</think>`, after the reply's `<think>` or the template's; it goes to the
    /// audit log, never to the user.
    pub thinking: Option<String>,
    /// The text before the call, or the whole answer when there is no call.
    pub text_before: String,
    /// The first call, if any.
    pub call: Option<ToolCall>,
    /// The calls after the first, in order: the Qwen format writes one block per call.
    pub later: Vec<ToolCall>,
    /// What was wrong, if anything; `MultipleCalls` comes with `call` set.
    pub error: Option<ParseError>,
}

/// Splits a reply into thinking, text and its tool calls in `family`'s format.
/// `think_open` says the rendered prompt ends with an open `<think>`: the reply up to its first
/// `</think>` is then thinking. Otherwise only a leading `<think>...</think>` block is.
pub fn parse(family: Family, text: &str, think_open: bool) -> Parsed {
    if family == Family::Inkling {
        return parse_inkling(text);
    }
    let mut parsed = Parsed::default();
    let mut rest = text.trim_start();
    let block = if think_open {
        Some(rest)
    } else {
        rest.strip_prefix("<think>")
    };
    if let Some(block) = block {
        // Markers inside a closed block are the model considering a call, not making one.
        let Some((thinking, after)) = block.split_once("</think>") else {
            parsed.thinking = Some(block.trim().into());
            parsed.error = Some(ParseError::UnclosedThinking);
            return parsed;
        };
        parsed.thinking = Some(thinking.trim().into());
        rest = after;
    }
    let Some((before, found)) = find_call(family, rest) else {
        parsed.text_before = rest.trim().into();
        return parsed;
    };
    parsed.text_before = before.trim().into();
    match found {
        Ok((call, mut more)) => {
            parsed.call = Some(call);
            // Qwen writes one block per call; a later one that does not read ends them, also when
            // a good one follows it.
            while family == Family::Qwen3
                && let Some(Some((before, Ok((call, next))))) = more.map(|r| find_call(family, r))
                && !(family.wrappers().iter()).any(|(open, _)| before.contains(open))
            {
                parsed.later.push(call);
                more = next;
            }
            parsed.error = more.map(|_| ParseError::MultipleCalls);
        }
        Err(error) => parsed.error = Some(error),
    }
    parsed
}

/// An Inkling 2 reply, message by message: its thinking messages joined as the thinking, its text
/// messages (`content_text`, a tool error, a text-invoked tool's text) joined as the answer, and its
/// call messages in order. A reply without tags (a detokenizer that hid them) is all answer. A
/// message cut off at `max_tokens` keeps what it holds: thinking as `UnclosedThinking`, a call's JSON
/// checked as written.
fn parse_inkling(text: &str) -> Parsed {
    const OPEN: &str = "<|message_model|>";
    const END: &str = "<|end_message|>";
    let mut parsed = Parsed::default();
    let (mut thinking, mut answer, mut calls) = (Vec::new(), Vec::new(), Vec::new());
    // Text before the first message has no kind; the model opens its own messages, so it is the
    // answer's, as a reply without tags is.
    let mut messages = text.split(OPEN);
    if let Some(head) = messages.next().map(str::trim)
        && !head.is_empty()
    {
        answer.push(head.trim_end_matches(END).trim());
    }
    for message in messages {
        let (body, closed) = match message.split_once(END) {
            Some((body, rest)) => {
                // Text between messages (none in the format) stays the answer's.
                let rest = rest.trim();
                if !rest.is_empty() {
                    answer.push(rest);
                }
                (body, true)
            }
            None => (message, false),
        };
        if let Some(t) = body.strip_prefix("<|content_thinking|>") {
            thinking.push(t.trim());
            if !closed {
                parsed.error = Some(ParseError::UnclosedThinking);
            }
        } else if let Some((_name, json)) = body.split_once(Family::Inkling.marker()) {
            // The call's name is the JSON's: llama.cpp b12723's parser (common/parsers/inkling.cpp)
            // matches the header's NAME but keeps the JSON's, and the model may write no header name.
            calls.push(first_json(json).and_then(|(v, _)| to_call(v)));
        } else {
            let t = [
                "<|content_text|>",
                "<|content_tool_error|>",
                "<|content_invoke_tool_text|>",
            ]
            .iter()
            .find_map(|tag| body.strip_prefix(tag))
            .unwrap_or(body);
            answer.push(t.trim());
        }
    }
    parsed.thinking = (!thinking.is_empty()).then(|| thinking.join("\n\n"));
    parsed.text_before = answer.join("\n\n");
    let mut calls = calls.into_iter();
    match calls.next() {
        Some(Ok(call)) => parsed.call = Some(call),
        Some(Err(e)) => parsed.error = Some(e),
        None => {}
    }
    for call in calls {
        match call {
            Ok(c) if parsed.call.is_some() => parsed.later.push(c),
            // A later call that does not read ends them, as in the Qwen format.
            _ => {
                parsed.error.get_or_insert(ParseError::MultipleCalls);
                break;
            }
        }
    }
    parsed
}

/// A call, and the text after it when another call follows (empty outside the Qwen format).
type Found<'a> = Result<(ToolCall, Option<&'a str>), ParseError>;

/// The text before the call, and the call; `None` when the reply has no call.
fn find_call(family: Family, text: &str) -> Option<(&str, Found<'_>)> {
    match family {
        Family::Qwen3 => {
            // Prose may name the tag before the call, so each tag is tried in turn; a broken
            // call is reported only when no tag holds a call, at the first tag whose text starts
            // like a call (a tag in prose is followed by words), else at the first tag. A broken
            // call that does not close before the next tag ends the search: what follows may be a
            // call its own argument quotes (a file about tool calls, cut off at `max_tokens`),
            // which is never made. A closing tag in an argument's text closes nothing. A call shown
            // in a code block that more words follow is an example.
            // ponytail: a call that opens with <function= and no <tool_call> (Qwen3-Coder does at
            // times, llama.cpp reads it) is text; read it when IR-07d's parse rate shows it.
            fn more(rest: &str) -> Option<&str> {
                let wrappers = Family::Qwen3.wrappers().iter();
                wrappers
                    .clone()
                    .any(|(o, _)| rest.contains(o))
                    .then_some(rest)
            }
            let (mut braced, mut first) = (None, None);
            let mut tags: Vec<(usize, &str, &str)> = (family.wrappers().iter())
                .flat_map(|&(open, close)| {
                    text.match_indices(open)
                        .map(move |(at, _)| (at, open, close))
                })
                .collect();
            tags.sort_unstable();
            for (at, tag, close) in tags {
                let after = &text[at + tag.len()..];
                // Whether a broken call closes, in the text left where its reading stopped.
                let closes = |rest: &str, end: Option<usize>| {
                    let next = (family.wrappers().iter())
                        .filter_map(|(o, _)| rest.find(o))
                        .min();
                    end.is_some_and(|end| next.is_none_or(|next| end < next))
                };
                if let Some(body) = after.trim_start().strip_prefix("<function=") {
                    let call = xml_call(body);
                    if let Ok((_, rest)) = &call
                        && example(&text[..at], rest)
                    {
                        continue;
                    }
                    let (error, rest) = match call {
                        Ok((c, rest)) => return Some((&text[..at], Ok((c, more(rest))))),
                        Err(broken) => broken,
                    };
                    braced.get_or_insert((&text[..at], Err(error)));
                    if !closes(rest, rest.find(close)) {
                        break;
                    }
                    continue;
                }
                // The JSON ends where its value ends, so a "</tool_call>" inside a string
                // argument is text. A broken call is read up to its closing tag; an unclosed tag
                // (the step hit max_tokens) still gets its JSON checked.
                let json = first_json(after).or_else(|e| match after.split_once(close) {
                    Some((inside, _)) => first_json(inside),
                    None => Err(e),
                });
                let call = json.and_then(|(v, rest)| Ok((to_call(v)?, rest)));
                if let Ok((_, rest)) = &call
                    && example(&text[..at], rest)
                {
                    continue;
                }
                let call = call.map(|(c, rest)| (c, more(rest)));
                if call.is_ok() {
                    return Some((&text[..at], call));
                }
                let body = after.trim_start().starts_with('{');
                let slot = if body { &mut braced } else { &mut first };
                slot.get_or_insert((&text[..at], call));
                if body && !closes(after, close_outside_strings(after, close)) {
                    break;
                }
            }
            braced.or(first)
        }
        Family::Mistral => {
            // A link or any other bracket after the call is text, not a second call.
            let more = |rest: &str| {
                rest.contains(family.marker())
                    || first_json(rest).is_ok_and(|(v, _)| v.is_array() && call_shaped(&v))
            };
            let Some((before, after)) = text.split_once(family.marker()) else {
                return bare_call(text, more);
            };
            let call = first_json(after).and_then(|(v, rest)| first_call(v, more(rest)));
            Some((before, call))
        }
        // parse() reads Inkling's messages itself.
        Family::Inkling => None,
        Family::Llama3 => {
            // Other JSON after the call (a result in a code fence) is not a second call.
            let more = |rest: &str| {
                let rest = rest.trim_start().trim_start_matches(';');
                rest.contains(family.marker()) || starts_call(rest)
            };
            if let Some((before, after)) = text.split_once(family.marker()) {
                let call = first_json(after)
                    .and_then(|(v, rest)| Ok((to_call(v)?, more(rest).then_some(""))));
                return Some((before, call));
            }
            if names_call(text)
                && let Err(e) = first_json(text)
            {
                return Some(("", Err(e)));
            }
            bare_call(text, more)
        }
    }
}

/// Where `close` first stands in the JSON at the start of `text`, broken or not, but outside its
/// strings.
fn close_outside_strings(text: &str, close: &str) -> Option<usize> {
    let (mut quoted, mut escaped) = (false, false);
    text.char_indices()
        .find(|&(i, c)| {
            match c {
                _ if escaped => escaped = false,
                '\\' if quoted => escaped = true,
                '"' => quoted = !quoted,
                _ => return !quoted && text[i..].starts_with(close),
            }
            false
        })
        .map(|(i, _)| i)
}

/// Whether a call between `before` and `after` is an example the answer shows: it sits in a code
/// block that is closed after it, and more words follow the block. Further calls are no words, in
/// blocks of their own or not.
fn example(before: &str, after: &str) -> bool {
    let fence = |line: &&str| line.trim_start().starts_with("```");
    if before.lines().filter(fence).count() % 2 == 0 {
        return false;
    }
    let mut lines = after.lines();
    if !lines.any(|line| fence(&line)) {
        return false;
    }
    let after = lines.collect::<Vec<_>>().join("\n");
    let (mut rest, mut words) = (&*after, String::new());
    while let Some((at, close)) = (Family::Qwen3.wrappers().iter())
        .filter_map(|&(open, close)| Some((rest.find(open)?, close)))
        .min()
    {
        words += &rest[..at];
        rest = rest[at..].split_once(close).map_or("", |(_, rest)| rest);
    }
    words += rest;
    (words.lines()).any(|line| !line.trim().is_empty() && !fence(&line))
}

/// The Qwen3.5/3.6 XML body after its `<function=`: the call and the text after `</function>`.
/// Each value is the text between the newlines that wrap it, kept as a string (`coerce` types it);
/// [`value_end`] finds where it ends. A call that does not read gives why, and the text left where
/// that shows: none when the reply ended inside the call.
fn xml_call(body: &str) -> Result<(ToolCall, &str), (ParseError, &str)> {
    let (name, mut rest) = tag_name(body, "<function=").map_err(|e| (e, body))?;
    if name.is_empty() {
        return Err((ParseError::MissingName, rest));
    }
    let mut args = serde_json::Map::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix("</function>") {
            let call = ToolCall {
                name: name.into(),
                args: Value::Object(args),
            };
            return Ok((call, after));
        }
        let Some(param) = rest.strip_prefix("<parameter=") else {
            let why = ParseError::MalformedTag(match rest.is_empty() {
                true => format!("<function={name}> has no </function>"),
                false => format!("<function={name}> holds text outside <parameter=...> tags"),
            });
            return Err((why, rest));
        };
        let (key, after) = tag_name(param, "<parameter=").map_err(|e| (e, param))?;
        if key.is_empty() {
            let why = ParseError::MalformedTag("<parameter=> has no name".into());
            return Err((why, after));
        }
        let Some(end) = value_end(after) else {
            let why = format!("<parameter={key}> has no </parameter>");
            return Err((ParseError::MalformedTag(why), ""));
        };
        let value = &after[..end];
        let value = value.strip_prefix('\n').unwrap_or(value);
        args.insert(key.into(), value.strip_suffix('\n').unwrap_or(value).into());
        rest = &after[end + PARAM_CLOSE.len()..];
    }
}

/// The tag that ends an XML-body value.
const PARAM_CLOSE: &str = "</parameter>";
/// What opens an element of that name, in a value's text.
const PARAM_OPEN: &str = "<parameter";

/// Where the value at the start of `text` ends, the byte of its `</parameter>`. The templates write
/// that tag as a whole line of its own; a model may leave out the break before it, so the tag also
/// closes at the end of a line of words, or the break after it, so it closes where the call goes on
/// on its line. In a Maven or Jenkins file, which has `<parameter>` elements, it is the value's text
/// where its line holds the element's start or goes on after it with anything else, and where it is
/// indented and the call does not go on after it. A value written without its line breaks ends at
/// the first tag.
// ponytail: a value whose own text has another such tag still ends there, as in llama.cpp: the
// format has no escape. The grammar ends it at the same place.
fn value_end(text: &str) -> Option<usize> {
    let closes = || text.match_indices(PARAM_CLOSE).map(|(i, _)| i);
    let first = closes().next()?;
    if !text[..first].contains('\n') {
        return Some(first);
    }
    let line = |i: usize| &text[text[..i].rfind('\n').map_or(0, |n| n + 1)..i];
    let words = |i: usize| {
        ![PARAM_OPEN, PARAM_CLOSE]
            .iter()
            .any(|tag| line(i).contains(tag))
    };
    let after = |i: usize| &text[i + PARAM_CLOSE.len()..];
    let goes_on = |next: &str| next.starts_with("<parameter=") || next.starts_with("</function>");
    // The call goes on after a tag that its line does not open.
    let last = |i: usize| words(i) && goes_on(after(i).trim_start());
    closes()
        .find(|&i| {
            let ends = after(i).is_empty() || after(i).starts_with('\n');
            words(i)
                && (goes_on(after(i).trim_start_matches(' '))
                    || ends && (!line(i).ends_with([' ', '\t']) || last(i)))
        })
        .or_else(|| closes().find(|&i| last(i)))
}

/// The name in a tag that `open` starts, and the text after its `>`.
fn tag_name<'a>(text: &'a str, open: &str) -> Result<(&'a str, &'a str), ParseError> {
    match text.split_once('>') {
        Some((name, rest)) if !name.contains(['<', '\n']) => Ok((name.trim(), rest)),
        _ => Err(ParseError::MalformedTag(format!(
            "{open} is not closed by >"
        ))),
    }
}

/// Whether `text` starts with a call: JSON shaped like one, or a broken one (cut off at
/// `max_tokens`, say).
fn starts_call(text: &str) -> bool {
    match first_json(text) {
        Ok((value, _)) => call_shaped(&value),
        Err(_) => names_call(text),
    }
}

/// Whether `text` starts with an object and names a tool and its arguments: when it is not JSON,
/// a broken call; a name alone (a package manifest) is an answer.
fn names_call(text: &str) -> bool {
    text.trim_start().starts_with('{')
        && text.contains("\"name\"")
        && (text.contains("\"parameters\"") || text.contains("\"arguments\""))
}

/// A call whose marker never reached the text (the detokenizer drops control tokens such as
/// `<|python_tag|>` and `[TOOL_CALLS]`): an object with a name and arguments, or an array that
/// starts with one, at the start of a line and with only another call after it. Any other JSON,
/// such as an example in a code fence, is an answer.
fn bare_call(text: &str, more: impl Fn(&str) -> bool) -> Option<(&str, Found<'_>)> {
    line_starts(text).find_map(|at| {
        let line = text[at..].trim_start();
        if !line.starts_with(['{', '[']) {
            return None;
        }
        let (value, rest) = first_json(line).ok()?;
        let more = more(rest);
        let last = more || rest.trim().is_empty();
        (call_shaped(&value) && last).then(|| (&text[..at], first_call(value, more)))
    })
}

/// The calls `text` ends with, read strictly: from a line that opens with one of `family`'s
/// wrappers to the end of `text`, nothing but whole calls, each closed by its own tag, with only
/// whitespace between them. The byte where that line starts, and the calls in order; `None`
/// when `text` does not end so, or for a format whose wrappers do not close (only Qwen's do).
/// Every opener is read in order, at a line's start or not, each to its close: one inside a call
/// that closed is part of that call, and one that does not read as a whole call (cut off, broken,
/// or a tag named in words) ends the reading with `None`, so a call quoted in its arguments is
/// never made. Only the run of calls that ends `text` must open its line. The agent reads a
/// think block the model ended its reply in with it, and the app hides that same span from the
/// reasoning it shows.
pub fn terminal_calls(family: Family, text: &str) -> Option<(usize, Vec<ToolCall>)> {
    if family != Family::Qwen3 {
        return None;
    }
    // first_json reads a trimmed body, so a call's end is only right where the text has no
    // whitespace past it: without this, the scan went on past the next opener by that much.
    let text = text.trim_end();
    // One wrapped call at the start of `s`, and the text after its close tag.
    let one = |s: &str| -> Option<(ToolCall, usize)> {
        let (body, close) = (family.wrappers().iter())
            .find_map(|(open, close)| Some((s.strip_prefix(open)?.trim_start(), *close)))?;
        let (call, after) = match body.strip_prefix("<function=") {
            Some(xml) => xml_call(xml).ok()?,
            None => {
                let (value, after) = first_json(body).ok()?;
                (to_call(value).ok()?, after)
            }
        };
        let rest = after.trim_start().strip_prefix(close)?;
        Some((call, s.len() - rest.len()))
    };
    let mut from = 0;
    loop {
        // The next opener, after words on its line too: skipping one could make a call that
        // its arguments only quote.
        let start = (family.wrappers().iter())
            .filter_map(|(open, _)| text[from..].find(open))
            .min()
            .map(|i| from + i)?;
        let (mut calls, mut end) = (Vec::new(), start);
        // The calls from this opener on, one after another; words after one end the run.
        while let Some((call, used)) = one(&text[end..]) {
            calls.push(call);
            end += used;
            end = text.len() - text[end..].trim_start().len();
        }
        match (calls.is_empty(), end == text.len()) {
            (true, _) => return None,
            // The calls that end the text, made only from their line's start.
            (false, true) => {
                let at = text[..start].rfind('\n').map_or(0, |i| i + 1);
                return text[at..start]
                    .trim_matches([' ', '\t'])
                    .is_empty()
                    .then_some((at, calls));
            }
            // A call considered, then words: read on after it.
            (false, false) => from = end,
        }
    }
}

/// The byte where each line of `text` starts, where a bare call may begin.
pub fn line_starts(text: &str) -> impl Iterator<Item = usize> + '_ {
    std::iter::once(0).chain(text.match_indices('\n').map(|(i, _)| i + 1))
}

/// Whether `value` is an object with a name and arguments, or an array that starts with one.
fn call_shaped(value: &Value) -> bool {
    let head = match value {
        Value::Array(calls) => calls.first(),
        one => Some(one),
    };
    head.is_some_and(|h| {
        h.get("name").is_some() && (h.get("arguments").is_some() || h.get("parameters").is_some())
    })
}

/// The first call in an object or an array of them, and whether another follows.
fn first_call(value: Value, more: bool) -> Found<'static> {
    let (one, more) = match value {
        Value::Array(calls) => {
            let more = more || calls.len() > 1;
            (calls.into_iter().next().unwrap_or(Value::Null), more)
        }
        one => (one, more),
    };
    Ok((to_call(one)?, more.then_some("")))
}

/// The first JSON value in `text` and the text after it.
fn first_json(text: &str) -> Result<(Value, &str), ParseError> {
    let text = text.trim();
    let mut values = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let error = match values.next() {
        Some(Ok(value)) => return Ok((value, &text[values.byte_offset()..])),
        Some(Err(e)) => e,
        None => serde_json::from_str::<Value>(text).expect_err("no value in blank text"),
    };
    let shown = error.to_string();
    let message = shown.rsplit_once(" at line ").map_or(&*shown, |(m, _)| m);
    // serde_json counts lines from 1 and bytes within the line; the model gets one offset.
    let before: usize = text
        .split_inclusive('\n')
        .take(error.line().saturating_sub(1))
        .map(str::len)
        .sum();
    Err(ParseError::InvalidJson {
        message: message.into(),
        byte: before + error.column(),
    })
}

fn to_call(value: Value) -> Result<ToolCall, ParseError> {
    let Value::Object(mut o) = value else {
        return Err(ParseError::MissingName);
    };
    let Some(Value::String(name)) = o.remove("name") else {
        return Err(ParseError::MissingName);
    };
    // Each family has its own key; accepting both costs nothing and saves a retry.
    let args = o
        .remove("arguments")
        .or_else(|| o.remove("parameters"))
        .or_else(|| o.remove("args"));
    // A call without arguments may say null, and some models write the object as JSON text, as
    // the OpenAI API does.
    let args = match args {
        Some(Value::String(text)) => serde_json::from_str(&text).unwrap_or(Value::String(text)),
        args => args.unwrap_or_default(),
    };
    let args = if args.is_null() { json!({}) } else { args };
    if !args.is_object() {
        return Err(ParseError::ArgsNotObject);
    }
    Ok(ToolCall { name, args })
}

/// Whether a model's chat template asks for the XML body (`<function=NAME>` and
/// `<parameter=KEY>` tags inside `<tool_call>`: Qwen3.5/3.6, Qwen3-Coder), as llama.cpp detects it.
pub fn xml_body(template: &str) -> bool {
    template.contains("<function=") && template.contains("<parameter=")
}

/// Types an XML-body call's string arguments: each one whose schema in `tools` (OpenAI function
/// specs) admits more than a string is read as JSON (number, integer, boolean, null, object,
/// array), or with `python` as Python's `True`, `False` or `None`, which the Qwen 3.5 template
/// writes into the history; a value that does not read stays a string, for the agent's validation
/// to report. JSON-body arguments come typed, so it changes nothing there, except a non-string value
/// the model quoted (`"3"` for an integer), which it reads as the agent's `ToolRegistry::coerce`
/// does for integers: the word `None` that a JSON body quotes is text, so `python` is for the XML
/// body. Callers run it after `parse`.
pub fn coerce(call: &mut ToolCall, tools: &[Value], python: bool) {
    let Some(f) = (tools.iter().map(|t| &t["function"])).find(|f| f["name"] == call.name.as_str())
    else {
        return;
    };
    let params = &f["parameters"];
    let (Some(props), Some(args)) = (params["properties"].as_object(), call.args.as_object_mut())
    else {
        return;
    };
    for (key, value) in args {
        let (Some(schema), Some(text)) = (props.get(key), value.as_str()) else {
            continue;
        };
        let types = types(schema, params, 0);
        // A value of a type the schema does not admit stays as the model wrote it.
        let admits = |v: &Value| {
            let t = json_type(v);
            (types.as_ref()).is_none_or(|ts| {
                t != "string" && (ts.contains(&t) || t == "integer" && ts.contains(&"number"))
            })
        };
        let text = match text {
            text if !python => text,
            "True" => "true",
            "False" => "false",
            "None" => "null",
            text => text,
        };
        if let Ok(v) = serde_json::from_str(text)
            && admits(&v)
        {
            *value = v;
        }
    }
}

/// How [`grammar`] holds a reply to a tool call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Free text until the family's marker, then one call through its close, re-armed after it.
    Auto,
    /// A call from the first answer token; more in the Qwen format.
    Required,
    /// [`Mode::Required`] with this one tool.
    Named(String),
}

/// The grammar that makes the model's call in `family`'s format (the XML body when `xml`, see
/// [`xml_body`]; Qwen3 only) parse as a call of one of `tools` (OpenAI function specs) whose
/// arguments fit its `parameters`.
///
/// - Auto triggers at `family.marker()`, and the pattern runs through the call's close: Qwen3's
///   `</tool_call>`, Mistral's `]`, Llama3's object, after which its reply ends on a stop token
///   (a triggered grammar re-arms after the call rather than forcing the end). A bare Llama3
///   object or Mistral array, written without its marker, stays unconstrained: a `{` trigger
///   would constrain every JSON in prose.
/// - Required is untriggered: the reply is the call, after at most two newlines; the Llama3 and
///   Mistral marker is optional, as the detokenizer may hide it. With thinking on, the caller sets
///   `trigger` to `Some("</think>".into())`, so the reply thinks freely and the call follows the
///   think block; a prompt that already ends in `</think>` needs nothing more.
/// - JSON body: `{"name": "<tool>", "arguments": <json_schema_regex(parameters)>}` (Llama3:
///   `"parameters"`; Mistral: the template's `"id"` may follow) as the template spaces it.
///   XML body: `<function=NAME>`, the properties as `<parameter=KEY>`, the required ones all
///   present and in schema order, the optional ones anywhere among them (any names when the schema
///   lists no properties), a value that admits a string any lines but a bare `</parameter>` (one
///   of a string `enum` or `const`), any other `json_schema_regex` of its schema, then
///   `</function>`.
///   A tool without `parameters` takes an empty object, as llama-server reads it.
///
/// An unknown `Named` tool, no tools, a tool without a name and a schema `json_schema_regex`
/// refuses are errors, never an unconstrained grammar.
// ponytail: under Auto with thinking on, a marker written inside the think block arms the pattern
// too; arm only after </think> when IR-07d's real-model rows show calls forced inside thinking.
pub fn grammar(
    family: Family,
    tools: &[Value],
    xml: bool,
    mode: Mode,
) -> Result<Grammar, GrammarError> {
    if xml && family != Family::Qwen3 {
        return Err(GrammarError::Unsupported(format!(
            "the XML tool-call body in the {family:?} format"
        )));
    }
    let (mut calls, mut names) = (Vec::new(), Vec::new());
    for t in tools {
        let f = &t["function"];
        let Some(name) = f["name"].as_str() else {
            return Err(GrammarError::Unsupported(format!(
                "tool without a name: {t}"
            )));
        };
        if matches!(&mode, Mode::Named(n) if n != name) {
            continue;
        }
        names.push(name);
        let mut params = (f.get("parameters").cloned())
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        if let Some(o) = params.as_object_mut() {
            o.entry("type").or_insert_with(|| "object".into());
        }
        // Inkling's template writes a call's arguments with their keys sorted (`dictsort`), so its
        // model writes them so too.
        if family == Family::Inkling {
            sort_properties(&mut params);
        }
        // Checked for the XML body too, so both bodies refuse the same schemas.
        let args = json_schema_regex(&params)?;
        calls.push(match xml {
            true => xml_call_regex(name, &params)?,
            false => {
                let name_json = escape(&json!(name).to_string());
                if family == Family::Inkling {
                    // As the template writes it, compact. The message's name before the marker is
                    // the caller's: Auto triggers at the marker, Required writes it.
                    format!(
                        r#"\{{"name":{name_json},"args":{args}\}}{}"#,
                        escape("<|end_message|>")
                    )
                } else {
                    let (key, id) = match family {
                        Family::Llama3 => ("parameters", ""),
                        Family::Mistral => ("arguments", r#"(?:, "id": "[a-zA-Z0-9]{9}")?"#),
                        _ => ("arguments", ""),
                    };
                    format!(r#"\{{"name": {name_json}, "{key}": {args}{id}\}}"#)
                }
            }
        });
    }
    if calls.is_empty() {
        return Err(match mode {
            Mode::Named(n) => GrammarError::Unsupported(format!("no tool named {n}")),
            _ => GrammarError::Empty,
        });
    }
    let call = format!("(?:{})", calls.join("|"));
    if family == Family::Inkling {
        // Each call is a message of its own. Auto triggers at the marker, after the message's
        // name, and holds the body; a required call opens its message, named for its tool, from
        // the first answer token, and more may follow.
        if mode == Mode::Auto {
            return Ok(Grammar {
                trigger: Some(family.marker().into()),
                pattern: call,
            });
        }
        let (open, marker) = (escape("<|message_model|>"), escape(family.marker()));
        let named: Vec<String> = (names.iter().zip(&calls))
            .map(|(name, body)| format!("{open}{}{marker}{body}", escape(name)))
            .collect();
        let one = format!("(?:{})", named.join("|"));
        return Ok(Grammar {
            trigger: None,
            pattern: match mode {
                Mode::Required => format!("{one}+"),
                _ => one,
            },
        });
    }
    let pattern = match family {
        Family::Qwen3 => format!("{QWEN_GAP}{call}\n</tool_call>"),
        Family::Mistral => format!(r" ?\[{call}\]"),
        _ => call,
    };
    let marker = escape(family.marker());
    Ok(match (mode, family) {
        (Mode::Auto, _) => Grammar {
            trigger: Some(family.marker().into()),
            pattern,
        },
        // Qwen writes one block per call, so a reply may hold several; a forced tool takes one.
        (Mode::Required, Family::Qwen3) => Grammar {
            trigger: None,
            pattern: format!(r"\n{{0,2}}{marker}{pattern}(?:\n{marker}{pattern})*"),
        },
        (_, Family::Qwen3) => Grammar {
            trigger: None,
            pattern: format!(r"\n{{0,2}}{marker}{pattern}"),
        },
        _ => Grammar {
            trigger: None,
            pattern: format!(r"\n{{0,2}}(?:{marker})?{pattern}"),
        },
    })
}

/// What Qwen writes between its marker and the call.
const QWEN_GAP: &str = "\n";

/// [`grammar`] under Auto for tools another program sent, which this one has not chosen and whose
/// prompts may be about these formats:
/// - a tool whose schema `json_schema_regex` refuses takes any arguments, where one such tool among
///   a client's many would leave every other's calls unheld;
/// - Qwen3's arms at its marker with the line break after it. A tag that words follow is an answer
///   that names it, and a pattern armed there could only go on to write a call.
pub fn offered(family: Family, tools: &[Value], xml: bool) -> Result<Grammar, GrammarError> {
    let tools: Vec<Value> = (tools.iter().cloned())
        .map(|mut tool| {
            let one = grammar(family, std::slice::from_ref(&tool), xml, Mode::Auto);
            if one.is_err() {
                tool["function"]["parameters"] = json!({"type": "object"});
            }
            tool
        })
        .collect();
    let mut g = grammar(family, &tools, xml, Mode::Auto)?;
    if family == Family::Qwen3
        && let (Some(trigger), Some(rest)) = (&mut g.trigger, g.pattern.strip_prefix(QWEN_GAP))
    {
        trigger.push_str(QWEN_GAP);
        g.pattern = rest.into();
    }
    Ok(g)
}

/// `schema`'s `properties`, and those of every object nested in it, in key order.
fn sort_properties(schema: &mut Value) {
    match schema {
        Value::Object(o) => {
            if let Some(Value::Object(props)) = o.get_mut("properties") {
                let mut sorted: Vec<(String, Value)> = std::mem::take(props).into_iter().collect();
                sorted.sort_by(|a, b| a.0.cmp(&b.0));
                props.extend(sorted);
            }
            o.values_mut().for_each(sort_properties);
        }
        Value::Array(a) => a.iter_mut().for_each(sort_properties),
        _ => {}
    }
}

/// The pattern bytes that a tool's optional parameters may add after its required ones, to be
/// written in any order: room for many plain values, not for two free-form objects.
const ORDER_BYTES: usize = 4 << 10;

/// One tool's XML body, `<function=NAME>` through `</function>`.
fn xml_call_regex(name: &str, params: &Value) -> Result<String, GrammarError> {
    let (free, open) = (free_value(), format!("<function={}>\n", escape(name)));
    let Some(props) = params["properties"].as_object() else {
        if ["$ref", "anyOf", "oneOf"]
            .iter()
            .any(|k| params.get(k).is_some())
        {
            let why = format!("the XML body of {name} needs its properties at the top level");
            return Err(GrammarError::Unsupported(why));
        }
        let param = format!("<parameter=[^<>\n]+>\n{free}");
        return Ok(format!("{open}(?:{param})*</function>"));
    };
    let required = params["required"].as_array().map_or(&[][..], Vec::as_slice);
    // A model writes them in an order of its own. Held to the schema's, it could not go back to an
    // earlier one once a later one was written, and had to give a value to one it never meant.
    // ponytail: a parameter may repeat (the parser keeps the last), and required ones keep the
    // schema's order: a regex would need one branch per order.
    let (mut needed, mut optional, mut ordered) = (Vec::new(), Vec::new(), String::new());
    for (key, schema) in props {
        let strings = types(schema, params, 0).is_some_and(|ts| ts.contains(&"string"));
        let value = match (strings, &schema["enum"], &schema["const"]) {
            (true, Value::Array(e), _) if e.iter().all(Value::is_string) => {
                let e: Vec<String> = e.iter().filter_map(Value::as_str).map(escape).collect();
                format!("(?:{})\n{PARAM_CLOSE}\n", e.join("|"))
            }
            (true, _, Value::String(c)) => format!("{}\n{PARAM_CLOSE}\n", escape(c)),
            (true, ..) => free.clone(),
            (false, ..) => {
                // Referenced from the whole schema, so the value's local `$ref`s still resolve.
                let mut root = params.clone();
                let pointer = key.replace('~', "~0").replace('/', "~1");
                root["$ref"] = format!("#/properties/{pointer}").into();
                format!("{}\n{PARAM_CLOSE}\n", json_schema_regex(&root)?)
            }
        };
        let param = format!("<parameter={}>\n{value}", escape(key));
        match required.contains(&json!(key)) {
            true => {
                ordered += &param;
                needed.push(param);
            }
            false => {
                ordered += &format!("(?:{param})?");
                optional.push(param);
            }
        }
    }
    // The optional ones are written out again after each required one. Free-form objects are the
    // large ones, and copies of them alone could pass the size a grammar may have, which refuses
    // every tool: such a tool's parameters keep the schema's order, each written once.
    if needed.len() * optional.iter().map(String::len).sum::<usize>() > ORDER_BYTES {
        return Ok(format!("{open}{ordered}</function>"));
    }
    let any = match optional.is_empty() {
        true => String::new(),
        false => format!("(?:{})*", optional.join("|")),
    };
    let needed: String = needed.iter().map(|param| format!("{param}{any}")).collect();
    Ok(format!("{open}{any}{needed}</function>"))
}

/// A string value and the `</parameter>` that ends it, where [`value_end`] ends it: any text, with
/// the tag inside it where its line opens it too or goes on after it with other than the call, or
/// where a space or tab stands before it. Held to be still inside a value whose tag ends a line of
/// words, or that the call goes on after, a reply could not end after its call and ran on to its
/// token limit.
// Each text reads one way only, past the few characters that show what follows a tag. Were the rest
// of a value to read both ways, every parameter would double the DFA.
// ponytail: a value whose own close tag stands after a space or tab, its line's last word, reads as
// text still, so such a reply runs on to its token limit, though the parser would end it there.
// Telling the two apart took a third more DFA (11.2 to 15.0 MB for Claude Code's twelve tools), and
// a tool list past the limit has no grammar at all. Take it when a model is seen to write that.
fn free_value() -> String {
    let (opens, closes) = (&PARAM_OPEN[1..], &PARAM_CLOSE[1..]);
    // A tag's start and no more of it, which another `<` follows: neither tag whole.
    let part = format!("<(?:[a-z]{{0,{}}}|/[a-z]*)", opens.len() - 1);
    // The characters that show a tag's start was none.
    let other = |tag: &str| {
        (tag[1..].chars().rev()).fold(String::new(), |rest, c| match rest.is_empty() {
            true => format!("[^{c}<]"),
            false => format!("(?:[^{c}<]|{c}{rest})"),
        })
    };
    let other = format!("[^p/<]|p{}|/{}", other(opens), other(closes));
    // What stands after a close tag on its line: not the call's own `<parameter=` or `</function>`.
    // ponytail: nor an element whose name only starts as `function` does, to keep this short.
    let word = r"[^ \n<]|<(?:[^p/\n]|p[a-z]*[^a-z=\n]|/(?:[^f\n]|f[^u\n]))";
    let tag = format!(r"{other}|{opens}[^\n]*\n|{closes} *(?: |(?:{word})[^\n]*)\n");
    let text = format!(r"[ \t]*(?:[^ \t<]|(?:{part})*<(?:{tag}))|[ \t]+{PARAM_CLOSE}\n");
    // The tag ends its line, or the call goes on after it there.
    let end = format!(r"(?:[ \t]*(?:{part})+)?{PARAM_CLOSE}(?:\n| *)|[ \t]+{PARAM_CLOSE} *");
    format!("(?:{text})*(?:{end})")
}

/// The JSON types `schema` admits, from its `type`, `enum` or `const` values, or the members of
/// its `anyOf`/`oneOf`/`allOf` when it names no `type` itself, with local `$ref`s resolved in
/// `root`. None takes any value: the schema names no type, or its references nest past eight.
fn types<'a>(schema: &'a Value, root: &'a Value, depth: u8) -> Option<Vec<&'a str>> {
    if depth > 8 {
        return None;
    }
    // Its own `type` bounds a value, whatever stands beside it.
    match &schema["type"] {
        Value::String(t) => return Some(vec![t.as_str()]),
        Value::Array(ts) => return Some(ts.iter().filter_map(Value::as_str).collect()),
        _ => {}
    }
    if let Some(r) = schema["$ref"].as_str() {
        let target = r.strip_prefix('#').and_then(|p| root.pointer(p))?;
        return types(target, root, depth + 1);
    }
    if let Some(Value::Array(members)) = schema.get("anyOf").or(schema.get("oneOf")) {
        let each = members.iter().map(|m| types(m, root, depth + 1));
        return each.collect::<Option<Vec<_>>>().map(|ts| ts.concat());
    }
    match (&schema["enum"], schema.get("const")) {
        (Value::Array(e), _) => Some(e.iter().map(json_type).collect()),
        (_, Some(c)) => Some(vec![json_type(c)]),
        // Each member of an `allOf` narrows the last, so the first that names types bounds them.
        _ => (schema["allOf"].as_array()?.iter()).find_map(|m| types(m, root, depth + 1)),
    }
}

/// The JSON Schema type name of `v`.
fn json_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_f64() => "number",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The format family for a model architecture (`ModelConfig.arch` or GGUF `general.architecture`),
/// unless config.toml names one. Qwen 3.5 (`qwen35`, `qwen35moe`) and Qwen 4 (`qwen4`, GGUF
/// `qwen4exp`) write the Qwen format with the XML body (`xml_body`). Mistral GGUFs say `llama`, so
/// Mistral needs the override. `None` for an architecture with no row and no override, or an
/// override that names no family: that model's chats run without tools. A deployment names Inkling
/// 2 `inkling2loop` (its `Arch`).
pub fn family_for(arch: &str, config_override: Option<&str>) -> Option<Family> {
    match config_override
        .unwrap_or(arch)
        .to_ascii_lowercase()
        .as_str()
    {
        "qwen2" | "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" | "qwen4" | "qwen4exp" => {
            Some(Family::Qwen3)
        }
        "llama" | "llama3" => Some(Family::Llama3),
        "mistral" => Some(Family::Mistral),
        "inkling2" | "inkling2_loop" | "inkling2loop" => Some(Family::Inkling),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The XML body as vLLM's Qwen3 parser reads it (vllm/parser/qwen3.py, which serves
    // `qwen3_coder`, at 059e2de6d81750551dc8fdc82365eb031bab1086) and llama.cpp's Qwen3-Coder
    // format writes it (common/chat.cpp, common/parsers/qwen3-coder.cpp at
    // d854d98bae598388ecea1ed84396587e5edc326d).
    const XML: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";

    fn qwen(text: &str) -> Parsed {
        parse(Family::Qwen3, text, false)
    }

    #[test]
    fn qwen_35_ggufs_take_the_qwen_format() {
        // #369: a Qwen 3.5 chat ran with no tools.
        for arch in ["qwen35", "qwen35moe", "qwen4", "qwen4exp"] {
            assert_eq!(family_for(arch, None), Some(Family::Qwen3), "{arch}");
        }
    }

    #[test]
    fn a_function_call_wrapper_is_a_qwen_call() {
        // The M5's source-files-003 reply, twice (31 Oct): printed, not run.
        let text = "<function-call>\n{\"name\": \"recall\", \"arguments\": {\"query\": \"my name\", \"source\": \"fact\"}}\n</function-call>";
        let p = qwen(text);
        assert_eq!(p.error, None);
        let call = p.call.unwrap();
        assert_eq!(
            (call.name.as_str(), &call.args["query"]),
            ("recall", &json!("my name"))
        );
        // Its closing tag ends a broken call's JSON, as </tool_call> does.
        let broken = qwen("<function-call>{\"name\": \"recall\", }</function-call>");
        assert!(
            matches!(broken.error, Some(ParseError::InvalidJson { .. })),
            "{broken:?}"
        );
        // Two calls in either wrapper are one reply's calls, in order.
        let two = qwen(&format!(
            "{text}\n<tool_call>\n{{\"name\": \"recall\", \"arguments\": {{\"query\": \"x\"}}}}\n</tool_call>"
        ));
        assert_eq!(two.later.len(), 1, "{two:?}");
    }

    #[test]
    fn xml_body_parses() {
        let p = qwen(&format!("Let me check.\n{XML}"));
        assert_eq!(p.text_before, "Let me check.");
        assert_eq!(p.error, None);
        let call = ToolCall {
            name: "get_weather".into(),
            args: json!({"city": "New York", "days": "3"}),
        };
        assert_eq!(p.call, Some(call));
        // One wrapping newline goes on each side; other closing tags inside a value are text.
        let text = "<tool_call>\n<function=write>\n<parameter=body>\n\nline</tool_call>\n</function>\n\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            qwen(text).call.unwrap().args,
            json!({"body": "\nline</tool_call>\n</function>\n"})
        );
        // No parameters, and cut off after </function> (as an unclosed JSON call still reads).
        let p = qwen("<tool_call>\n<function=now>\n</function>");
        assert_eq!((p.call.unwrap().args, p.error), (json!({}), None));
    }

    /// After a JSON call the scan goes on where the call ends, whatever whitespace ends the text:
    /// it neither skips the next opener (and runs a call another one's argument only quotes), nor
    /// lands inside a character, nor drops the calls that end the text.
    #[test]
    fn terminal_calls_after_a_json_call_keep_their_place() {
        let calls = |text: &str| terminal_calls(Family::Qwen3, text);
        let json = |name: &str| {
            format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {{}}}}\n</tool_call>")
        };
        // A broken call quoting a whole one, after a JSON call: the quoted call never runs.
        let quoted = format!(
            "{}\n<tool_call>\n{{\"name\": \"write_file\", \"arguments\": {{\"text\": \"Example:\n{}\n\n",
            json("list_dir"),
            json("read_file")
        );
        assert!(calls(&quoted).is_none());
        // Words with a multi-byte character after a JSON call: no call, and no panic.
        let words = format!(
            "I could:\n{}\n\u{201c}No,\u{201d} I decide.\n\n",
            json("list_dir")
        );
        assert!(calls(&words).is_none());
        // Two JSON calls ending the text before a blank line: both are read.
        let (at, two) = calls(&format!("Two.\n{}\n{}\n\n", json("a"), json("b"))).unwrap();
        let names: Vec<_> = two.into_iter().map(|c| c.name).collect();
        assert_eq!((at, names), (5, vec!["a".to_string(), "b".to_string()]));
    }

    #[test]
    fn terminal_calls_read_only_whole_calls_that_end_the_text() {
        let calls = |text: &str| terminal_calls(Family::Qwen3, text);
        let names = |text: &str| {
            let (at, calls) = calls(text).unwrap();
            (at, calls.into_iter().map(|c| c.name).collect::<Vec<_>>())
        };
        let json = |name: &str| {
            format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {{}}}}\n</tool_call>")
        };
        // After words, on their own line; an XML body too.
        assert_eq!(
            names(&format!("Let me look.\n{XML}\n")),
            (13, vec!["get_weather".into()])
        );
        // Consecutive calls are all read, in order.
        let two = format!("Two.\n{}\n{}", json("a"), json("b"));
        assert_eq!(names(&two), (5, vec!["a".into(), "b".into()]));
        // An opener inside a string argument, at a line's start, stays part of its call.
        let literal = "<tool_call>\n<function=note>\n<parameter=text>\nx\n<tool_call>\n{}\n</tool_call>\n</parameter>\n</function>\n</tool_call>";
        let (at, found) = calls(literal).unwrap();
        assert_eq!(
            (at, found[0].args["text"].as_str()),
            (0, Some("x\n<tool_call>\n{}\n</tool_call>"))
        );
        // A call the text goes on past was being considered; trailing text inside a wrapper,
        // a call after words on the same line, a broken call and no call are none.
        assert_eq!(calls(&format!("{}\nOr maybe not.", json("a"))), None);
        let trailing = "<tool_call>\n{\"name\": \"a\", \"arguments\": {}} and then\n</tool_call>";
        assert_eq!(calls(trailing), None);
        let xml_trailing = "<tool_call>\n<function=a>\n</function>\nmore\n</tool_call>";
        assert_eq!(calls(xml_trailing), None);
        assert_eq!(calls(&format!("Let me look. {}", json("a"))), None);
        assert_eq!(
            calls("<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\"</tool_call>"),
            None
        );
        assert_eq!(calls("Just words."), None);
        // A considered call, then words, then the call made: the made one only.
        let both = format!("{}\nNo, this one.\n{}", json("a"), json("b"));
        assert_eq!(names(&both).1, vec!["b".to_owned()]);
        assert_eq!(terminal_calls(Family::Llama3, &json("a")), None);
        // A call cut off whose argument quotes a whole call: the quoted one is never made.
        let quoting = format!(
            "<tool_call>\n{{\"name\": \"write_file\", \"arguments\": {{\"text\": \"Example:\n{}",
            json("read_file")
        );
        assert_eq!(calls(&quoting), None);
        // In the XML body a value ends at its first </parameter>, after </think> as here, so the
        // outer call reads, with the value up to there; the quoted call is not made on its own.
        let xml_quoting = "<tool_call>\n<function=write_file>\n<parameter=content>\nExample:\n<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(names(xml_quoting), (0, vec!["write_file".to_owned()]));
        // The same after words on its line (a reviewer's probe, PR 87): the line-start opener is
        // inside write_file's value, so read_file is never made; write_file opens no line, so
        // nothing is, and the agent asks again as for any block cut off.
        assert_eq!(calls(&format!("Sure. {xml_quoting}")), None);
    }

    #[test]
    fn terminal_calls_hold_a_call_after_words_on_its_line_to_the_line_start_rule() {
        let calls = |text: &str| terminal_calls(Family::Qwen3, text);
        let json = |name: &str| {
            format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {{}}}}\n</tool_call>")
        };
        // A whole call that ends the text after words on its line is not made.
        assert_eq!(calls(&format!("Let me look. {}", json("a"))), None);
        assert_eq!(calls(&format!("Hm.\nLet me look. {}\n", json("a"))), None);
        // One considered after words, then words, then a call that opens its line: that one.
        let (at, found) = calls(&format!("I could {} but no.\n{}", json("a"), json("b"))).unwrap();
        let text = format!("I could {} but no.\n", json("a"));
        assert_eq!((at, found[0].name.as_str()), (text.len(), "b"));
        // A tag named in words reads as no call, so nothing after it is made.
        assert_eq!(
            calls(&format!("Wrap it in <tool_call> tags.\n{}", json("a"))),
            None
        );
    }

    #[test]
    fn xml_parse_errors() {
        let err = |text: &str| qwen(text).error;
        let tag = |why: &str| Some(ParseError::MalformedTag(why.into()));
        assert_eq!(
            err(&format!("<think>hmm {XML}")),
            Some(ParseError::UnclosedThinking)
        );
        assert_eq!(
            err("<tool_call>\n<function=>\n</function>\n</tool_call>"),
            Some(ParseError::MissingName)
        );
        let p = qwen(&format!("{XML}\n{XML}"));
        assert_eq!((p.error, p.later.len()), (None, 1));
        assert_eq!(p.call.unwrap().name, "get_weather");
        // A broken call between two good ones ends them there, and is said to be left out.
        let p = qwen(&format!("{XML}\n<tool_call>\n<function=f>\n{XML}"));
        assert_eq!(
            (p.error.clone(), p.later.len()),
            (Some(ParseError::MultipleCalls), 0)
        );
        // A later call that does not read is left out, and said to be.
        let p = qwen(&format!("{XML}\n<tool_call>\n<function=f>\n"));
        assert_eq!(
            (p.error, p.later.len()),
            (Some(ParseError::MultipleCalls), 0)
        );
        // InvalidJson and ArgsNotObject have no XML form: no JSON is read and the arguments are
        // always an object. The new error is for a broken tag.
        assert_eq!(
            err(
                "<tool_call>\n<function=get_weather\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
            ),
            tag("<function= is not closed by >")
        );
        assert_eq!(
            err("<tool_call>\n<function=f>\n<parameter=city\nParis\n</parameter>\n</function>"),
            tag("<parameter= is not closed by >")
        );
        assert_eq!(
            err("<tool_call>\n<function=f>\n<parameter=>\nParis\n</parameter>\n</function>"),
            tag("<parameter=> has no name")
        );
        assert_eq!(
            err("<tool_call>\n<function=f>\n<parameter=city>\nParis\n</function>\n</tool_call>"),
            tag("<parameter=city> has no </parameter>")
        );
        assert_eq!(
            err("<tool_call>\n<function=f>\n<parameter=city>\nParis\n</parameter>\n"),
            tag("<function=f> has no </function>")
        );
        assert_eq!(
            err("<tool_call>\n<function=f>\n{\"city\": \"Paris\"}\n</function>\n</tool_call>"),
            tag("<function=f> holds text outside <parameter=...> tags")
        );
        assert_eq!(
            ParseError::MalformedTag("x".into()).to_string(),
            "tool call has a malformed tag: x"
        );
    }

    #[test]
    fn coerce_reads_each_type() {
        let tools = [
            json!({"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {
                "n": {"type": "number"}, "i": {"type": "integer"}, "b": {"type": "boolean"},
                "z": {"type": "null"}, "o": {"type": "object"}, "a": {"type": "array"},
                "s": {"type": "string"}, "e": {"enum": ["1", "2"]}, "u": {"type": ["integer", "string"]},
                "any": {}, "bad": {"type": "integer"}}}}}),
        ];
        let mut call = ToolCall {
            name: "f".into(),
            args: json!({"n": "1.5", "i": "-2", "b": "true", "z": "null", "o": "{\"k\": [1]}",
                "a": "[1, \"x\"]", "s": "42", "e": "1", "u": "7", "any": "{}", "bad": "three",
                "extra": "5"}),
        };
        coerce(&mut call, &tools, true);
        let typed = json!({"n": 1.5, "i": -2, "b": true, "z": null, "o": {"k": [1]}, "a": [1, "x"],
            "s": "42", "e": "1", "u": 7, "any": {}, "bad": "three", "extra": "5"});
        assert_eq!(call.args, typed);
        // A JSON-body call comes typed, and an unknown tool's call is left alone.
        coerce(&mut call, &tools, true);
        assert_eq!(call.args, typed);
        let mut other = ToolCall {
            name: "g".into(),
            args: json!({"i": "1"}),
        };
        coerce(&mut other, &tools, true);
        assert_eq!(other.args, json!({"i": "1"}));
    }

    /// A union with string keeps a value only as a type it admits; `anyOf`, `oneOf` and local
    /// `$ref`s count, as Pydantic writes `Optional[str]`.
    #[test]
    fn coerce_keeps_only_admitted_types() {
        let tools = [
            json!({"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {
                "zip": {"type": ["string", "null"]},
                "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "ref": {"$ref": "#/$defs/n"}, "rs": {"$ref": "#/$defs/s"},
                // A type beside an `allOf` is the argument's, and one inside it bounds the rest.
                "name": {"type": "string", "allOf": [{"minLength": 1}]},
                "code": {"type": "string", "anyOf": [{"minLength": 2}, {"maxLength": 0}]},
                "id": {"type": ["string", "null"], "oneOf": [{"pattern": "^4"}, {"type": "null"}]},
                "all": {"allOf": [{"minLength": 1}, {"type": "string"}]}},
            "$defs": {"n": {"type": "integer"}, "s": {"type": "string"}}}}}),
        ];
        let mut c = call(
            "f",
            json!({"zip": "12345", "opt": "123", "ref": "4", "rs": "5", "name": "42", "all": "7",
                "code": "42", "id": "42"}),
        );
        coerce(&mut c, &tools, true);
        assert_eq!(
            c.args,
            json!({"zip": "12345", "opt": "123", "ref": 4, "rs": "5", "name": "42", "all": "7",
                "code": "42", "id": "42"})
        );
        let mut c = call("f", json!({"zip": "null", "opt": "null"}));
        coerce(&mut c, &tools, true);
        assert_eq!(c.args, json!({"zip": null, "opt": null}));
        // Python's words are the XML body's: in a JSON one the model quoted them as text.
        for (python, opt) in [(true, Value::Null), (false, "None".into())] {
            let mut c = call("f", json!({"opt": "None"}));
            coerce(&mut c, &tools, python);
            assert_eq!(c.args, json!({"opt": opt}));
        }
    }

    #[test]
    fn xml_grammar_takes_unions_enums_and_free_form_objects() {
        let params = json!({"type": "object", "properties": {
            "unit": {"type": "string", "enum": ["c", "f"]},
            "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}}, "required": ["unit"]});
        let tools = [
            json!({"type": "function", "function": {"name": "t", "parameters": params}}),
            json!({"type": "function", "function": {"name": "free", "parameters": {}}}),
        ];
        let g = grammar(Family::Qwen3, &tools, true, Mode::Required).unwrap();
        let xml = |c: &ToolCall| render(Family::Qwen3, true, c);
        assert!(ok(
            &g,
            &xml(&call("t", json!({"unit": "c", "note": "raw text"})))
        ));
        assert!(!ok(&g, &xml(&call("t", json!({"unit": "kelvin"})))));
        let free = call("free", json!({"any": "thing", "n": "2"}));
        assert!(ok(&g, &xml(&free)));
        assert_eq!(parse(Family::Qwen3, &xml(&free), false).call, Some(free));
        // A schema whose properties sit behind a top-level reference has no XML form here.
        let behind =
            json!({"$ref": "#/$defs/a", "$defs": {"a": {"type": "object", "properties": {}}}});
        let tool = json!({"type": "function", "function": {"name": "r", "parameters": behind}});
        let g = grammar(Family::Qwen3, &[tool], true, Mode::Auto);
        assert!(matches!(g, Err(GrammarError::Unsupported(_))), "{g:?}");
    }

    /// Mistral's template writes the call's id after its arguments; the grammar lets it.
    #[test]
    fn mistral_calls_may_carry_an_id() {
        let tools = tools();
        let text = r#"[TOOL_CALLS][{"name": "now", "arguments": {}, "id": "call00001"}]"#;
        for mode in [Mode::Auto, Mode::Required] {
            let g = grammar(Family::Mistral, &tools, false, mode).unwrap();
            assert!(ok(&g, text));
        }
        assert_eq!(
            parse(Family::Mistral, text, false).call.unwrap().name,
            "now"
        );
    }

    #[test]
    fn xml_body_detects_the_template() {
        // Qwen3's template asks for the JSON body; Qwen3.5's, as Qwen3-Coder's, for the XML one.
        let qwen3 =
            r#"{{- '<tool_call>\n{"name": "' }}{{- tool_call.name }}{{- '", "arguments": ' }}"#;
        let qwen35 = r"{{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}{%- for args_name, args_value in tool_call.arguments|items %}{{- '<parameter=' + args_name + '>\n' }}";
        assert!(!xml_body(qwen3));
        assert!(xml_body(qwen35));
    }

    const BODIES: [(Family, bool); 5] = [
        (Family::Qwen3, false),
        (Family::Qwen3, true),
        (Family::Llama3, false),
        (Family::Mistral, false),
        (Family::Inkling, false),
    ];

    fn tools() -> Vec<Value> {
        let weather = json!({"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
            "limit": {"$ref": "#/$defs/count"}, "tags": {"type": "array", "items": {"type": "string"}}},
            "required": ["city", "days"], "$defs": {"count": {"type": "integer", "minimum": 0}}});
        vec![
            json!({"type": "function", "function": {"name": "get_weather", "description": "w",
                "parameters": weather}}),
            json!({"type": "function", "function": {"name": "now", "description": "t"}}),
        ]
    }

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall {
            name: name.into(),
            args,
        }
    }

    /// `c` as the family's template writes a call: a string value raw in the XML body, any
    /// other as JSON.
    fn render(family: Family, xml: bool, c: &ToolCall) -> String {
        let (name, args) = (json!(c.name), &c.args);
        match (family, xml) {
            (Family::Qwen3, true) => {
                let params: String = (args.as_object().unwrap().iter())
                    .map(|(k, v)| match v {
                        Value::String(s) => format!("<parameter={k}>\n{s}\n</parameter>\n"),
                        v => format!("<parameter={k}>\n{v}\n</parameter>\n"),
                    })
                    .collect();
                let name = &c.name;
                format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
            }
            (Family::Qwen3, false) => {
                format!("<tool_call>\n{{\"name\": {name}, \"arguments\": {args}}}\n</tool_call>")
            }
            (Family::Llama3, _) => {
                format!("<|python_tag|>{{\"name\": {name}, \"parameters\": {args}}}")
            }
            (Family::Mistral, _) => {
                format!("[TOOL_CALLS][{{\"name\": {name}, \"arguments\": {args}}}]")
            }
            (Family::Inkling, _) => {
                // The template's `dictsort` order.
                let mut sorted: Vec<_> = args.as_object().unwrap().iter().collect();
                sorted.sort_by_key(|(k, _)| *k);
                let args: serde_json::Map<String, Value> = sorted
                    .into_iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let args = Value::Object(args);
                format!(
                    "<|message_model|>{}<|content_invoke_tool_json|>{{\"name\":{name},\"args\":{args}}}<|end_message|>",
                    c.name
                )
            }
        }
    }

    fn ok(g: &Grammar, text: &str) -> bool {
        crate::api::grammar::matches(g, text).unwrap()
    }

    #[test]
    fn grammar_round_trips_every_family_body_and_mode() {
        let tools = tools();
        let calls = [
            call(
                "get_weather",
                json!({"city": "New York", "days": 3, "metric": true, "limit": 5, "tags": ["a", "b"]}),
            ),
            call("get_weather", json!({"city": "Oslo\nwest <b>", "days": 0})),
            call("now", json!({})),
        ];
        for (family, xml) in BODIES {
            for c in &calls {
                for mode in [Mode::Auto, Mode::Required, Mode::Named(c.name.clone())] {
                    let g = grammar(family, &tools, xml, mode.clone()).unwrap();
                    let rendered = render(family, xml, c);
                    let mut texts = vec![format!("Checking.\n{rendered}")];
                    if mode != Mode::Auto {
                        texts = vec![rendered.clone()];
                        // The control token the detokenizer may hide: the bare form passes too.
                        if !matches!(family, Family::Qwen3 | Family::Inkling) {
                            texts.push(rendered.replacen(family.marker(), "", 1));
                        }
                    }
                    for text in texts {
                        let what = format!("{family:?} xml={xml} {mode:?}: {text:?}");
                        assert!(ok(&g, &text), "{what}");
                        let mut parsed = parse(family, &text, false).call.expect(&what);
                        coerce(&mut parsed, &tools, true);
                        assert_eq!(&parsed, c, "{what}");
                    }
                }
            }
        }
        // With thinking on, Required is armed at </think>; a marker in the thinking is free.
        let mut g = grammar(Family::Qwen3, &tools, true, Mode::Required).unwrap();
        g.trigger = Some("</think>".into());
        let text = format!(
            "<think>\nuse <tool_call> maybe\n</think>\n\n{}",
            render(Family::Qwen3, true, &calls[0])
        );
        assert!(ok(&g, &text));
        let mut parsed = parse(Family::Qwen3, &text, false).call.unwrap();
        coerce(&mut parsed, &tools, true);
        assert_eq!(parsed, calls[0]);
    }

    /// The Qwen format writes one block per call: Auto re-arms after each and Required repeats,
    /// and the parser reads every call in order.
    #[test]
    fn qwen_replies_hold_several_calls() {
        let tools = tools();
        let (a, b) = (
            call("get_weather", json!({"city": "Oslo", "days": 1})),
            call("now", json!({})),
        );
        for xml in [false, true] {
            let two = format!(
                "{}\n{}",
                render(Family::Qwen3, xml, &a),
                render(Family::Qwen3, xml, &b)
            );
            for mode in [Mode::Auto, Mode::Required] {
                let g = grammar(Family::Qwen3, &tools, xml, mode.clone()).unwrap();
                assert!(ok(&g, &two), "xml={xml} {mode:?}");
            }
            let g = grammar(Family::Qwen3, &tools, xml, Mode::Named("now".into())).unwrap();
            assert!(!ok(&g, &two), "xml={xml}: a forced tool takes one call");
            let mut p = qwen(&format!("Both.\n{two}"));
            assert_eq!((p.text_before.as_str(), p.error.clone()), ("Both.", None));
            for c in p.call.iter_mut().chain(&mut p.later) {
                coerce(c, &tools, true);
            }
            assert_eq!(
                (p.call, p.later),
                (Some(a.clone()), vec![b.clone()]),
                "xml={xml}"
            );
        }
    }

    #[test]
    fn grammar_rejects_wrong_name_missing_arg_wrong_type() {
        let tools = tools();
        let bad = [
            call("get_wether", json!({"city": "Oslo", "days": 1})),
            call("get_weather", json!({"city": "Oslo"})),
            call("get_weather", json!({"city": "Oslo", "days": "three"})),
            call(
                "get_weather",
                json!({"city": "Oslo", "days": 1, "limit": true}),
            ),
        ];
        for (family, xml) in BODIES {
            for mode in [
                Mode::Auto,
                Mode::Required,
                Mode::Named("get_weather".into()),
            ] {
                let g = grammar(family, &tools, xml, mode.clone()).unwrap();
                for c in &bad {
                    let text = render(family, xml, c);
                    assert!(!ok(&g, &text), "{family:?} xml={xml} {mode:?}: {text:?}");
                }
            }
            // Named holds the reply to that one tool.
            let g = grammar(family, &tools, xml, Mode::Named("now".into())).unwrap();
            let weather = call("get_weather", json!({"city": "Oslo", "days": 1}));
            assert!(!ok(&g, &render(family, xml, &weather)));
        }
    }

    #[test]
    fn xml_string_values_stop_only_at_the_close_tag() {
        let g = grammar(Family::Qwen3, &tools(), true, Mode::Required).unwrap();
        let text = |city: &str| {
            render(
                Family::Qwen3,
                true,
                &call("get_weather", json!({"city": city, "days": 1})),
            )
        };
        for city in [
            "",
            "<",
            "<<",
            "</par",
            "</</parameter",
            "a\n</parameter b",
            "</parameter",
            "a</parameter>b",
            "<parameter>a</parameter>",
            "  </parameter>\n</parameters>",
            "</parameter> ",
        ] {
            let text = text(city);
            assert!(ok(&g, &text), "{city:?}");
            // The parser ends the value where the grammar did.
            let read = parse(Family::Qwen3, &text, false).call.unwrap();
            assert_eq!(read.args["city"], city);
        }
        for city in ["</parameter>", "<</parameter>", "a\n</parameter>\nb"] {
            assert!(!ok(&g, &text(city)), "{city:?}");
        }
    }

    /// A model may leave out the line break before a value's close. The grammar ends the value there
    /// as the parser does: held to be still inside it, the reply could not end after its call and ran
    /// on to its token limit.
    #[test]
    fn a_reply_ends_after_a_value_closed_on_its_own_line() {
        let days = "<parameter=days>\n1\n</parameter>\n";
        for mode in [Mode::Auto, Mode::Required] {
            let g = grammar(Family::Qwen3, &tools(), true, mode).unwrap();
            for city in ["Oslo", "Oslo\nwest", "<b>a</b>", ""] {
                let city_line = format!("<parameter=city>\n{city}</parameter>\n");
                let text = format!(
                    "<tool_call>\n<function=get_weather>\n{city_line}{days}</function>\n</tool_call>"
                );
                assert!(ok(&g, &text), "{text}");
                let read = parse(Family::Qwen3, &text, false).call.unwrap();
                assert_eq!(read.args["city"], city);
            }
        }
    }

    /// The call may go on right after a value's close tag, on its line: the next parameter is one of
    /// its own, never the text of the value before it. The grammar and the parser read it alike.
    #[test]
    fn a_call_may_go_on_after_a_values_close_on_its_line() {
        let params = json!({"type": "object", "required": ["path", "text"],
            "properties": {"path": {"type": "string"}, "text": {"type": "string"}}});
        let tool = json!({"type": "function", "function": {"name": "write", "parameters": params}});
        let g = grammar(Family::Qwen3, &[tool], true, Mode::Required).unwrap();
        for path in [
            "a.txt\n",
            "a.txt",
            "a.txt\nb.txt\n",
            "a.txt\nb.txt",
            "",
            "<b>\n</parameters>\n",
            "<parameter>a</parameter>\n",
            "<parameter>\n  a\n  </parameter>\n",
            "</parameter></parameters>\n",
        ] {
            for gap in ["", " "] {
                let text = format!(
                    "<tool_call>\n<function=write>\n<parameter=path>\n{path}</parameter>{gap}<parameter=text>\nhello\nthere\n</parameter>{gap}</function>\n</tool_call>"
                );
                assert!(ok(&g, &text), "{text}");
                let read = parse(Family::Qwen3, &text, false).call.unwrap().args;
                let path = path.strip_suffix('\n').unwrap_or(path);
                assert_eq!(
                    read,
                    json!({"path": path, "text": "hello\nthere"}),
                    "{text}"
                );
            }
        }
    }

    /// A tool with many parameters of both kinds keeps a grammar that fits: they keep the schema's
    /// order, each written once.
    #[test]
    fn many_xml_parameters_keep_the_grammar_small() {
        let key = |i: usize| format!("p{i:03}");
        let props: serde_json::Map<_, _> = (0..200)
            .map(|i| (key(i), json!({"type": "string"})))
            .collect();
        let required: Vec<String> = (0..100).map(key).collect();
        let params = json!({"type": "object", "properties": props, "required": required});
        let tool = json!({"type": "function", "function": {"name": "big", "parameters": params}});
        let g = grammar(Family::Qwen3, &[tool], true, Mode::Auto).unwrap();
        assert!(g.pattern.len() < 100_000, "{}", g.pattern.len());
        let text = |args| render(Family::Qwen3, true, &call("big", args));
        let mut args: serde_json::Map<_, _> = (0..100).map(|i| (key(i), "a".into())).collect();
        assert!(ok(&g, &text(args.clone().into())));
        args.insert("p150".into(), "b".into());
        assert!(ok(&g, &text(args.clone().into())));
        args.insert("other".into(), "c".into());
        assert!(!ok(&g, &text(args.into())));
    }

    /// The tools of a connector that takes free-form objects share one grammar that compiles: over
    /// its size, no chat turn that lists them could run.
    #[test]
    fn a_connectors_free_form_arguments_fit_the_grammar() {
        let (object, string) = (json!({"type": "object"}), json!({"type": "string"}));
        let tools: Vec<Value> = ["get", "post", "put", "patch", "delete"]
            .iter()
            .map(|method| {
                let mut props = json!({"url": string, "headers": object, "query": object});
                if !["get", "delete"].contains(method) {
                    props["body"] = object.clone();
                }
                let params = json!({"type": "object", "properties": props, "required": ["url"]});
                let name = format!("rest__{method}");
                json!({"type": "function", "function": {"name": name, "parameters": params}})
            })
            .collect();
        let g = grammar(Family::Qwen3, &tools, true, Mode::Auto).unwrap();
        assert!(
            larch_engine::grammar::Compiled::new(&g.pattern, vec![b"a".to_vec()].into()).is_ok()
        );
    }

    /// A tool's own `properties` and `required` say nothing about an argument that is an object or
    /// of any type: its headers may hold any names.
    #[test]
    fn an_object_argument_takes_names_of_its_own() {
        let params = json!({"type": "object", "required": ["url"],
            "properties": {"url": {"type": "string"}, "headers": {"type": "object"}, "body": {}}});
        let tool = json!({"type": "function", "function": {"name": "post", "parameters": params}});
        let g = grammar(Family::Qwen3, &[tool], true, Mode::Auto).unwrap();
        let args = json!({"url": "https://a.b", "headers": {"Accept": "text/html", "n": 1},
            "body": [1, {"url": 2}]});
        assert!(ok(&g, &render(Family::Qwen3, true, &call("post", args))));
    }

    #[test]
    fn grammar_errors() {
        let tools = tools();
        let unsupported =
            |r: Result<Grammar, GrammarError>| matches!(r, Err(GrammarError::Unsupported(_)));
        let named = Mode::Named("nope".into());
        assert!(unsupported(grammar(Family::Qwen3, &tools, false, named)));
        assert_eq!(
            grammar(Family::Qwen3, &[], false, Mode::Auto),
            Err(GrammarError::Empty)
        );
        assert!(unsupported(grammar(
            Family::Llama3,
            &tools,
            true,
            Mode::Auto
        )));
        let nameless = json!({"type": "function", "function": {"description": "x"}});
        assert!(unsupported(grammar(
            Family::Qwen3,
            &[nameless],
            false,
            Mode::Auto
        )));
        // json_schema_regex's refusals hold for both bodies, also on a string-only schema the XML
        // body writes as free text.
        let all_of =
            json!({"type": "object", "properties": {"a": {"allOf": [{"type": "integer"}]}}});
        let missing =
            json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["b"]});
        for params in [all_of, missing] {
            let tool = json!({"type": "function", "function": {"name": "f", "parameters": params}});
            for xml in [false, true] {
                let g = grammar(Family::Qwen3, std::slice::from_ref(&tool), xml, Mode::Auto);
                assert!(unsupported(g), "{params} xml={xml}");
            }
        }
    }

    /// Another program's tools: one with a schema that has no pattern takes any arguments, and the
    /// others keep theirs; a tag that words follow is text.
    #[test]
    fn offered_tools_keep_their_grammar_beside_one_without() {
        let all_of =
            json!({"type": "object", "properties": {"a": {"allOf": [{"type": "integer"}]}}});
        let behind = json!({"$ref": "#/$defs/a", "$defs": {"a": {"type": "object"}}});
        for params in [all_of, behind] {
            let tool = json!({"type": "function", "function": {"name": "f", "parameters": params}});
            for xml in [false, true] {
                let both = [tool.clone(), tools()[0].clone()];
                let g = offered(Family::Qwen3, &both, xml).unwrap();
                let any = call("f", json!({"x": "y"}));
                assert!(ok(&g, &render(Family::Qwen3, xml, &any)), "{params}");
                let bad = call("get_weather", json!({"days": "soon"}));
                assert!(!ok(&g, &render(Family::Qwen3, xml, &bad)), "{params}");
                assert!(ok(&g, "A call opens with <tool_call> and a line break."));
            }
        }
        assert_eq!(offered(Family::Qwen3, &[], false), Err(GrammarError::Empty));
    }

    /// Inkling 2's reply as its template lays a turn out (data/inkling2.jinja in larch-model): its
    /// messages read by kind, as llama.cpp's parser (common/parsers/inkling.cpp) reads them.
    #[test]
    fn inkling_replies_read_by_message() {
        let ink = |t: &str| parse(Family::Inkling, t, false);
        let think = "<|message_model|><|content_thinking|>Need the weather.<|end_message|>";
        let text = "<|message_model|><|content_text|>Checking.<|end_message|>";
        let a = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}<|end_message|>";
        let b = "<|message_model|>now<|content_invoke_tool_json|>{\"name\":\"now\",\"args\":{}}<|end_message|>";
        let p = ink(&format!("{think}{text}{a}{b}"));
        assert_eq!(p.thinking.as_deref(), Some("Need the weather."));
        assert_eq!(p.text_before, "Checking.");
        assert_eq!(p.call, Some(call("get_weather", json!({"city": "Oslo"}))));
        assert_eq!(p.later, [call("now", json!({}))]);
        assert_eq!(p.error, None);
        // Reasoning may come again after text; both parts join.
        let p = ink(&format!(
            "{think}{text}{think}<|message_model|><|content_text|>Done.<|end_message|>"
        ));
        assert_eq!(
            p.thinking.as_deref(),
            Some("Need the weather.\n\nNeed the weather.")
        );
        assert_eq!(
            (p.text_before.as_str(), p.call),
            ("Checking.\n\nDone.", None)
        );
        // Cut off at max_tokens inside its thinking.
        let p = ink("<|message_model|><|content_thinking|>Still think");
        assert_eq!(p.thinking.as_deref(), Some("Still think"));
        assert_eq!(p.error, Some(ParseError::UnclosedThinking));
        // A broken call, and text whose tags a detokenizer hid.
        let p = ink("<|message_model|>x<|content_invoke_tool_json|>{\"name\":");
        assert!(
            matches!(p.error, Some(ParseError::InvalidJson { .. })),
            "{p:?}"
        );
        assert_eq!(ink("plain answer").text_before, "plain answer");
        // The GGUF's names and the deployment's (`DeploymentSnapshot::arch`).
        let deployed = format!("{:?}", larch_model::Arch::Inkling2Loop).to_lowercase();
        for arch in ["inkling2", "inkling2_loop", &deployed] {
            assert_eq!(family_for(arch, None), Some(Family::Inkling), "{arch}");
        }
    }
}
