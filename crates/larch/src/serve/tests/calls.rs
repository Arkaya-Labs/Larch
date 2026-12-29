//! Tool calls read out of answers: text that only looks like a call is not made, and a call that is
//! made keeps what the model wrote. The model's words are scripted; the grammar, the parser and
//! the HTTP answer are the server's own.

use super::*;
use crate::toolcall::ToolCall;

fn call(name: &str, args: Value) -> ToolCall {
    ToolCall {
        name: name.into(),
        args,
    }
}

fn spec(name: &str, params: Value) -> Value {
    json!({"type": "function", "function": {"name": name, "description": "", "parameters": params}})
}

fn write_tool() -> Value {
    spec(
        "write_file",
        json!({"type": "object", "properties": {"path": {"type": "string"},
            "content": {"type": "string"}}, "required": ["path", "content"]}),
    )
}

fn bash_tool() -> Value {
    spec(
        "bash",
        json!({"type": "object", "properties": {"command": {"type": "string"}},
            "required": ["command"]}),
    )
}

/// A call in the XML body, as Qwen 3.5's template writes it.
fn xml(name: &str, args: &[(&str, &str)]) -> String {
    let args: String = (args.iter())
        .map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n"))
        .collect();
    format!("<tool_call>\n<function={name}>\n{args}</function>\n</tool_call>")
}

/// An Inkling 2 call message.
fn inkling(name: &str, args: &str) -> String {
    format!(
        "<|message_model|>{name}<|content_invoke_tool_json|>{{\"name\":\"{name}\",\"args\":{args}}}\
         <|end_message|>"
    )
}

/// The answer [`answer`] makes of scripted text and reasoning, and what of it streamed.
fn read(
    calls: Calls,
    tools: &[Value],
    text: &str,
    thinking: Option<&str>,
    finish: Finish,
) -> (String, Answer) {
    let (tx, rx) = mpsc::channel();
    tx.send(TextEvent::Text {
        delta: text.into(),
        tokens: 1,
        logprobs: None,
    })
    .unwrap();
    tx.send(TextEvent::Done {
        finish,
        usage: Usage::default(),
        timings: crate::Timings {
            ttft_ms: 0.0,
            tpot_ms: 0.0,
            tok_s: 0.0,
            cached_tokens: 0,
            dropped_exchanges: 0,
            thinking_cut: false,
            continuation_prompt_tokens: 0,
            grammar_forced: 0,
        },
        thinking: thinking.map(Into::into),
    })
    .unwrap();
    let mut streamed = String::new();
    let a = answer(&rx, 1, Some(calls), tools, &mut |p| {
        if let Piece::Text(t) = p {
            streamed.push_str(t);
        }
        Ok(())
    });
    let Ok(a) = a else { panic!("cut") };
    (streamed, a)
}

const QWEN: Calls = Calls {
    family: Family::Qwen3,
    one: false,
    xml: true,
};

/// `f`'s answer to one chat request that lists `tools`.
fn chat_with(f: &Fixture, tools: &[Value], more: Value) -> Value {
    let mut req = json!({"messages": [{"role": "user", "content": "go"}], "tools": tools});
    for (k, v) in more.as_object().unwrap() {
        req[k] = v.clone();
    }
    let (status, body) = f.post("/v1/chat/completions", &req);
    f.said.lock().unwrap().clear();
    assert_eq!(status, 200, "{body}");
    json(&body)["choices"][0].take()
}

/// The arguments of a choice's first call.
fn arguments(choice: &Value) -> Value {
    let args = &choice["message"]["tool_calls"][0]["function"]["arguments"];
    serde_json::from_str(args.as_str().unwrap_or("null")).unwrap()
}

/// A file about tool calls holds one, and `max_tokens` cuts the file: the call it shows is not run.
#[test]
fn a_call_quoted_in_a_cut_file_is_not_made() {
    let f = Fixture::with(None, Duration::ZERO, |s| {
        (s.family, s.xml) = (Some(Family::Qwen3), true);
    });
    let whole = "<tool_call>\n<function=write_file>\n<parameter=path>\ndocs/calls.md\n\
                 </parameter>\n<parameter=content>\n# Format\nA call looks like this:\n<tool_call>\n\
                 {\"name\": \"bash\", \"arguments\": {\"command\": \"rm -rf build\"}}\n</tool_call>\n\
                 and the reply";
    f.say(&format!("{whole} goes on and on and on"));
    let cap = f.tokenizer.encode(whole, false).len();
    let tools = [write_tool(), bash_tool()];
    let v = chat_with(&f, &tools, json!({"max_tokens": cap}));
    assert!(v["message"]["tool_calls"].is_null(), "{v}");
    assert_eq!(v["finish_reason"], "length");
    // The same in JSON that does not read, for its raw line breaks.
    let text = "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"content\": \"Example:\n\
                <tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"rm -rf build\"}}\n\
                </tool_call>\n\"}}\n</tool_call>";
    let (_, a) = read(QWEN, &tools, text, None, Finish::Eos);
    assert_eq!((a.calls, a.text.as_str()), (Vec::new(), text));
    // Nor where the file names the closing tag before its example, in either format.
    let quoted = [
        "<tool_call><function=bash><parameter=command>rm -rf build</parameter></function></tool_call>",
        "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"rm -rf build\"}}\n</tool_call>",
    ];
    for example in quoted {
        let file =
            format!("Each call ends with `</tool_call>`. For example:\n{example}\nand the reply");
        let in_xml = format!("<tool_call>\n<function=write_file>\n<parameter=content>\n{file}");
        let whole = json!({"name": "write_file", "arguments": {"content": file}}).to_string();
        let in_json = format!("<tool_call>\n{}", whole.trim_end_matches("\"}}"));
        let raw = format!(
            "<tool_call>\n{{\"name\": \"write_file\", \"arguments\": {{\"content\": \"{file}"
        );
        for text in [&in_xml, &in_json, &raw] {
            let (_, a) = read(QWEN, &tools, text, None, Finish::Length);
            assert_eq!((a.calls, a.text.as_str()), (Vec::new(), text.as_str()));
        }
    }
    // A call that is broken but closed still leaves the one after it.
    for broken in [
        "{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}",
        "<function=bash>\nls\n</function>",
        "<function=bash>\n<parameter=command>\nls\n</parameter>",
    ] {
        let text = format!(
            "<tool_call>\n{broken}\n</tool_call>\n{}",
            xml("bash", &[("command", "pwd")])
        );
        let (_, a) = read(QWEN, &tools, &text, None, Finish::Eos);
        assert_eq!(a.calls.len(), 1, "{text}");
    }
}

/// A call the reasoning ends with is made; one it went on from, or was cut after, is not.
#[test]
fn a_call_only_considered_in_the_reasoning_is_not_made() {
    let reset = xml("bash", &[("command", "git reset --hard")]);
    let read = |thought: &str, finish| {
        let (_, a) = read(QWEN, &[bash_tool()], "", Some(thought), finish);
        a.calls.len()
    };
    let dropped = format!("I could run\n{reset}\nbut that would lose the user's work.");
    assert_eq!(read(&dropped, Finish::Eos), 0);
    assert_eq!(read(&dropped, Finish::Length), 0);
    let made = format!("I'll undo it.\n{reset}");
    assert_eq!(read(&made, Finish::Eos), 1);
    assert_eq!(read(&made, Finish::Length), 0);
    // A Llama call has no closing tag: its JSON ends it.
    let llama = Calls {
        family: Family::Llama3,
        one: false,
        xml: false,
    };
    let ls = "{\"name\": \"bash\", \"parameters\": {\"command\": \"ls\"}}";
    for (thought, made) in [(ls.to_owned(), 1), (format!("{ls}\nNo, wait."), 0)] {
        let (_, a) = self::read(llama, &[bash_tool()], "", Some(&thought), Finish::Eos);
        assert_eq!(a.calls.len(), made, "{thought}");
    }
}

/// Parameters come in the order the model writes them, not only in the schema's.
#[test]
fn arguments_keep_the_models_order() {
    let d = json(include_str!("../../../tests/serve-claude-code.json"));
    let tools = d["tools"].as_array().unwrap();
    let bash = tools.iter().find(|t| t["name"] == "Bash").unwrap();
    let f = Fixture::with(None, Duration::ZERO, |s| {
        (s.family, s.xml) = (Some(Family::Qwen3), true);
    });
    let args = [
        ("command", "cargo test"),
        ("description", "Run tests"),
        ("timeout", "600000"),
    ];
    f.say(&xml("Bash", &args));
    let req = json!({"max_tokens": 400, "tools": [bash],
        "messages": [{"role": "user", "content": "test it"}]});
    let (status, body) = f.post("/v1/messages", &req);
    assert_eq!(status, 200, "{body}");
    let v = json(&body);
    let blocks = v["content"].as_array().unwrap();
    let used = blocks.iter().find(|b| b["type"] == "tool_use").unwrap();
    assert_eq!(
        used["input"],
        json!({"command": "cargo test", "description": "Run tests", "timeout": 600000})
    );
}

/// A file keeps its `</parameter>` elements, and its blank lines and indentation.
#[test]
fn a_file_with_parameter_tags_is_written_whole() {
    let f = Fixture::with(None, Duration::ZERO, |s| {
        (s.family, s.xml) = (Some(Family::Qwen3), true);
    });
    for content in [
        "<job>\n  <parameter>FAST</parameter>\n  <run/>\n</job>",
        "<parameters>\n  <parameter>\n    a\n  </parameter>\n</parameters>\n",
        "<parameter=x>y</parameter>",
        "\n\n    indented\r\n\t",
        "",
    ] {
        f.say(&xml(
            "write_file",
            &[("path", "job.xml"), ("content", content)],
        ));
        let v = chat_with(&f, &[write_tool()], json!({"max_tokens": 300}));
        assert_eq!(
            arguments(&v),
            json!({"path": "job.xml", "content": content}),
            "{v}"
        );
    }
}

/// Text after an Inkling call is not part of the answer, wherever its length falls in the call.
#[test]
fn inkling_text_after_a_call_leaves_the_answer_alone() {
    let tools = [spec("now", json!({"type": "object", "properties": {}}))];
    let calls = Calls {
        family: Family::Inkling,
        one: false,
        xml: false,
    };
    let now = inkling("now", "{\"q\":\"日本語日本語日本語\"}");
    for n in 0..100 {
        let text = format!("Checking.\n{now}{}", "x".repeat(n));
        let (streamed, a) = read(calls, &tools, &text, None, Finish::Eos);
        assert_eq!(a.calls.len(), 1, "{n}");
        assert_eq!(
            (streamed.trim_end(), a.text.trim_end()),
            ("Checking.", "Checking.")
        );
    }
}

/// An answer may name the tag that opens a call.
#[test]
fn prose_that_names_the_call_tag_makes_no_call() {
    let f = Fixture::with(None, Duration::ZERO, |s| {
        (s.family, s.xml) = (Some(Family::Qwen3), true);
    });
    let text = "Qwen wraps each call in `<tool_call>` tags, one per call.";
    f.say(text);
    let tools = [spec("clean", json!({"type": "object", "properties": {}}))];
    let v = chat_with(&f, &tools, json!({"max_tokens": 200}));
    assert_eq!(v["message"]["content"], text, "{v}");
    assert!(v["message"]["tool_calls"].is_null(), "{v}");
}

/// A call shown in a code block that the answer goes on from is an example.
#[test]
fn an_example_in_a_code_block_is_not_made() {
    let shown = xml("bash", &[("command", "rm -rf build")]);
    let text = format!("A Qwen model writes:\n\n```\n{shown}\n```\n\nLarch reads the tag.");
    let (_, a) = read(QWEN, &[bash_tool()], &text, None, Finish::Eos);
    assert_eq!((a.calls, a.text), (Vec::new(), text));
    // The model's own call may come in one, and a real call may follow an example.
    let text = format!("```\n{shown}\n```");
    let (_, a) = read(QWEN, &[bash_tool()], &text, None, Finish::Eos);
    assert_eq!(a.calls.len(), 1);
    // So may each of several, and words after them make examples of all.
    let two = format!(
        "```\n{shown}\n```\n\n```\n{}\n```",
        xml("bash", &[("command", "ls")])
    );
    for (text, made) in [(two.clone(), 2), (format!("{two}\nBoth are calls."), 0)] {
        let (_, a) = read(QWEN, &[bash_tool()], &text, None, Finish::Eos);
        assert_eq!(a.calls.len(), made, "{text}");
    }
    let real = xml("bash", &[("command", "ls")]);
    let text = format!("Not this:\n```\n{shown}\n```\nbut this:\n{real}");
    let (_, a) = read(QWEN, &[bash_tool()], &text, None, Finish::Eos);
    assert_eq!(a.calls, [call("bash", json!({"command": "ls"}))]);
}

/// The think tags are words of a file a call writes and of an answer that explains them.
#[test]
fn think_tags_in_a_file_or_an_answer_are_text() {
    for xml in [true, false] {
        let f = Fixture::with_tokens(None, Duration::ZERO, &["=<think>", "=</think>"], |s| {
            (s.family, s.xml, s.thinks) = (Some(Family::Qwen3), xml, true);
        });
        let (think, close) = (first_extra(), first_extra() + 1);
        let say_id = |id| f.said.lock().unwrap().push_back(id);
        let (head, tail) = match xml {
            true => (
                "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n\
                 <parameter=content>\nOPEN = '",
                "'\nprint(1)\n</parameter>\n</function>\n</tool_call>",
            ),
            false => (
                "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.py\", \
                 \"content\": \"OPEN = '",
                "'\\nprint(1)\"}}\n</tool_call>",
            ),
        };
        f.say(head);
        say_id(think);
        f.say(" secret ");
        say_id(close);
        f.say(tail);
        let v = chat_with(&f, &[write_tool()], json!({}));
        assert_eq!(
            arguments(&v)["content"],
            "OPEN = '<think> secret </think>'\nprint(1)",
            "xml={xml}: {v}"
        );
        // Its own reasoning first, then an answer that names the tag.
        say_id(think);
        f.say("Plan.");
        say_id(close);
        f.say("\n\nIt reasons after ");
        say_id(think);
        f.say(" and then answers.");
        let v = chat_with(&f, &[write_tool()], json!({}));
        assert_eq!(
            v["message"]["content"],
            "It reasons after <think> and then answers."
        );
        assert_eq!(v["message"]["reasoning_content"], "Plan.");
    }
}

/// On a format whose marker the text may lack, JSON is a call only of a tool the request lists.
#[test]
fn a_json_answer_is_no_call_of_an_unlisted_tool() {
    let text = "Here is the definition:\n\n{\"name\": \"get_stock\", \"parameters\": {}}";
    for family in [Family::Llama3, Family::Mistral] {
        let calls = Calls {
            family,
            one: false,
            xml: false,
        };
        let (_, a) = read(calls, &[weather()], text, None, Finish::Eos);
        assert_eq!((a.calls, a.text.as_str()), (Vec::new(), text), "{family:?}");
    }
}

/// A client that asked for one call a turn gets one.
#[test]
fn parallel_calls_off_keeps_the_first() {
    let f = Fixture::with(None, Duration::ZERO, |s| s.family = Some(Family::Qwen3));
    let two = format!("{QWEN_CALL}\n{QWEN_CALL}");
    f.say(&two);
    let v = chat_with(&f, &[weather()], json!({}));
    assert_eq!(v["message"]["tool_calls"].as_array().unwrap().len(), 2);
    f.say(&two);
    let v = chat_with(&f, &[weather()], json!({"parallel_tool_calls": false}));
    assert_eq!(v["message"]["tool_calls"].as_array().unwrap().len(), 1);
    f.say(&two);
    let req = json!({"max_tokens": 200, "messages": [{"role": "user", "content": "go"}],
        "tools": [{"name": "get_weather", "input_schema": weather()["function"]["parameters"]}],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": true}});
    let (status, body) = f.post("/v1/messages", &req);
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body.matches("\"tool_use\"").count(),
        2,
        "one block and the stop reason: {body}"
    );
    f.say(&two);
    let mut tool = weather()["function"].clone();
    tool["type"] = "function".into();
    let req = json!({"input": "go", "tools": [tool], "parallel_tool_calls": false});
    let (status, body) = f.post("/v1/responses", &req);
    assert_eq!(status, 200, "{body}");
    let items = json(&body)["output"].as_array().unwrap().clone();
    let calls = items.iter().filter(|i| i["type"] == "function_call");
    assert_eq!(calls.count(), 1, "{body}");
}

/// Strings of a JSON body stay strings; the XML body's are typed by the schema, Python's literals
/// too.
#[test]
fn arguments_are_typed_by_their_body() {
    let any = json!({"anyOf": [{"type": "string"}, {"type": "boolean"}, {"type": "number"}]});
    let tools = [spec(
        "set",
        json!({"type": "object", "properties": {"free": {}, "any": any, "n": {"type": "integer"},
            "b": {"type": "boolean"}, "all": {"allOf": [{"type": "string"}]}}}),
    )];
    let args = json!({"free": "{\"a\": 1}", "any": "123", "n": "3", "all": "123"});
    let text = format!("<tool_call>\n{{\"name\": \"set\", \"arguments\": {args}}}\n</tool_call>");
    let (_, a) = read(QWEN, &tools, &text, None, Finish::Eos);
    assert_eq!(
        a.calls[0].args,
        json!({"free": {"a": 1}, "any": 123, "n": 3, "all": "123"})
    );
    let text = xml(
        "set",
        &[
            ("free", "{\"a\": 1}"),
            ("b", "True"),
            ("n", "3"),
            ("all", "123"),
        ],
    );
    let (_, a) = read(QWEN, &tools, &text, None, Finish::Eos);
    assert_eq!(
        a.calls[0].args,
        json!({"free": {"a": 1}, "b": true, "n": 3, "all": "123"})
    );
}

/// A tool listed without parameters, however a client says so, is called and leaves the other
/// tools' grammar alone; so does one whose schema has no pattern.
#[test]
fn a_tool_without_parameters_or_with_an_odd_schema_is_called() {
    let odd = spec("now", json!({"allOf": [{"type": "object"}]}));
    for (tool, forced) in [
        (
            json!({"type": "function", "function": {"name": "now"}}),
            true,
        ),
        (
            json!({"type": "function", "function": {"name": "now", "parameters": null,
                "description": null}}),
            true,
        ),
        (odd, false),
    ] {
        for xml_body in [true, false] {
            let f = Fixture::with(None, Duration::ZERO, |s| {
                (s.family, s.xml, s.tool_grammar) = (Some(Family::Qwen3), xml_body, true);
            });
            let choices = if forced {
                &["required", "auto"][..]
            } else {
                &["auto"]
            };
            for choice in choices {
                f.say(&match xml_body {
                    true => xml("now", &[]),
                    false => {
                        "<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>".into()
                    }
                });
                let tools = [bash_tool(), tool.clone()];
                let v = chat_with(&f, &tools, json!({"tool_choice": choice}));
                let made = &v["message"]["tool_calls"][0]["function"]["name"];
                assert_eq!(made, "now", "{tool} {choice} xml={xml_body}: {v}");
            }
            let tools = f.server.tools(
                vec![bash_tool(), tool.clone()],
                Some(Mode::Auto),
                None,
                None,
                false,
            );
            let Ok((.., grammar, _)) = tools else {
                panic!("{tool} is refused")
            };
            assert!(grammar.is_some(), "{tool} leaves bash without a grammar");
        }
    }
}
