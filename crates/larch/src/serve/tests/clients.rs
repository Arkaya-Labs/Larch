//! Requests as Claude Code, Codex and other agent clients send them, in the shapes recorded from
//! Claude Code 2.1.358 and Codex CLI 0.180.0 (25 Dec 2026).

use super::*;

/// The text of `f`'s prompt for an Anthropic request.
fn anthropic_text(f: &Fixture, req: &Value) -> String {
    let Ok((prompt, ..)) = anthropic_prompt(
        f.server,
        serde_json::from_value(req.clone()).unwrap(),
        None,
        false,
    ) else {
        panic!("refused: {req}")
    };
    let bytes: Vec<u8> = (prompt.tokens.iter())
        .flat_map(|&id| f.tokenizer.decode_piece(id).to_vec())
        .collect();
    String::from_utf8(bytes).unwrap()
}

fn png() -> Value {
    let data = PNG.split_once(',').unwrap().1;
    json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
}

/// A picture a tool returned does not end the session of a model that cannot see: the request, and
/// each later one that repeats it, is answered, with a note in the picture's place.
#[test]
fn a_picture_in_a_tool_result_is_a_note_to_a_blind_model() {
    let f = Fixture::new(None, Duration::ZERO);
    let used =
        json!({"type": "tool_use", "id": "abcdefghi", "name": "Read", "input": {"file": "a.png"}});
    let pdf = json!({"type": "document", "source": {"type": "base64", "data": "AAAA"}});
    let result = json!({"type": "tool_result", "tool_use_id": "abcdefghi",
        "content": [{"type": "text", "text": "a.png:"}, png(), pdf]});
    let req = json!({"max_tokens": 8, "messages": [{"role": "user", "content": "look"},
        {"role": "assistant", "content": [used]}, {"role": "user", "content": [result]}]});
    f.say("ok");
    let (status, body) = f.post("/v1/messages", &req);
    assert_eq!(status, 200, "{body}");
    let text = anthropic_text(&f, &req);
    assert!(text.contains("a.png:"), "{text}");
    assert!(text.contains("this model cannot see images"), "{text}");
    assert!(text.contains("document content was left out"), "{text}");
    // OpenAI's tool message, and Codex's view_image.
    let part = json!({"type": "image_url", "image_url": {"url": PNG}});
    let call = json!({"id": "abcdefghi", "type": "function",
        "function": {"name": "Read", "arguments": "{}"}});
    let req = json!({"messages": [{"role": "user", "content": "look"},
        {"role": "assistant", "content": null, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "abcdefghi", "content": [part]}]});
    f.say("ok");
    let (status, body) = f.post("/v1/chat/completions", &req);
    assert_eq!(status, 200, "{body}");
    let input = json!([{"role": "user", "content": "look"},
        {"type": "function_call", "call_id": "c1", "name": "view_image", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1",
            "output": [{"type": "input_image", "image_url": PNG}]}]);
    f.say("ok");
    let (status, body) = f.post("/v1/responses", &json!({"input": input}));
    assert_eq!(status, 200, "{body}");
}

/// A model that sees gets the tool's picture, and a note for one that does not read.
#[test]
fn a_picture_in_a_tool_result_is_shown_to_a_model_that_sees() {
    let against = History {
        sees: true,
        thinks: false,
        tools: &[],
    };
    let mut images = Vec::new();
    let broken = json!({"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}});
    let Ok(text) = result_of(&json!([png(), broken]), &against, &mut images) else {
        panic!("refused")
    };
    assert_eq!(images.len(), 1);
    assert!(
        text.starts_with(&format!("{IMAGE_MARK}\n[an image was left out: ")),
        "{text}"
    );
}

/// Claude Code's tool search: a deferred tool is not in the prompt until a result refers to it,
/// which writes its definition there and lets the model call it.
#[test]
fn a_deferred_tool_is_loaded_by_the_result_that_refers_to_it() {
    let f = Fixture::new(None, Duration::ZERO);
    let schema = json!({"type": "object", "properties": {"address": {"type": "string"}}});
    let tools = json!([
        {"name": "ToolSearch", "description": "Finds tools", "input_schema": {"type": "object"}},
        {"name": "WebFetch", "description": "Gets a page", "input_schema": schema,
            "defer_loading": true},
        {"name": "Placeholder", "description": "never call this", "input_schema": {},
            "defer_loading": true}]);
    let ask = json!({"role": "user", "content": "get the page"});
    let mut req = json!({"max_tokens": 64, "messages": [ask], "tools": tools});
    let before = anthropic_text(&f, &req);
    assert!(before.contains("ToolSearch"), "{before}");
    assert!(
        !before.contains("WebFetch") && !before.contains("Placeholder"),
        "{before}"
    );
    // Called before it was found, it is no tool of this request.
    f.say("{\"name\": \"WebFetch\", \"parameters\": {\"address\": \"a.test\"}}");
    let (status, body) = f.post("/v1/messages", &req);
    assert_eq!(status, 200, "{body}");
    assert_eq!(json(&body)["stop_reason"], "end_turn", "{body}");
    let search = json!({"type": "tool_use", "id": "abcdefghi", "name": "ToolSearch", "input": {}});
    let found = json!({"type": "tool_result", "tool_use_id": "abcdefghi",
        "content": [{"type": "tool_reference", "tool_name": "WebFetch"},
            {"type": "tool_reference", "tool_name": "Gone"}]});
    req["messages"] = json!([ask, {"role": "assistant", "content": [search]},
        {"role": "user", "content": [found]}]);
    let after = anthropic_text(&f, &req);
    assert!(after.contains("You can now call WebFetch:"), "{after}");
    assert!(after.contains("Gets a page"), "{after}");
    assert!(
        after.contains("Gone is not among this request's tools"),
        "{after}"
    );
    assert!(!after.contains("Placeholder"), "{after}");
    // The tool list at the prompt's start did not change, so the cache holds.
    let ask_at = before.find("get the page").unwrap();
    assert_eq!(before[..ask_at], after[..ask_at]);
    f.say("{\"name\": \"WebFetch\", \"parameters\": {\"address\": \"a.test\"}}");
    let (status, body) = f.post("/v1/messages", &req);
    assert_eq!(status, 200, "{body}");
    let v = json(&body);
    assert_eq!(v["stop_reason"], "tool_use", "{v}");
    assert!(body.contains("\"name\":\"WebFetch\""), "{v}");
}

/// Codex lists an MCP server's tools as a namespace, and runs a call that names both.
#[test]
fn a_namespaces_functions_are_called_by_both_names() {
    let f = Fixture::new(None, Duration::ZERO);
    let add = json!({"type": "function", "name": "add_up", "description": "Adds", "strict": false,
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}});
    let tools = json!([flat_weather(), {"type": "web_search"},
        {"type": "namespace", "name": "mcp__calc", "description": "Sums", "tools": [add]}]);
    let said = "{\"name\": \"mcp__calc__add_up\", \"parameters\": {\"a\": 2}}";
    let is_call = |item: &Value| {
        assert_eq!(
            (&item["name"], &item["namespace"], &item["arguments"]),
            (&json!("add_up"), &json!("mcp__calc"), &json!("{\"a\":2}")),
            "{item}"
        );
    };
    let mut req = json!({"input": "add", "tools": tools});
    f.say(said);
    let (status, body) = f.post("/v1/responses", &req);
    assert_eq!(status, 200, "{body}");
    is_call(&json(&body)["output"][0]);
    req["stream"] = true.into();
    f.say(said);
    let (_, body) = f.post("/v1/responses", &req);
    let events = response_events(&body);
    let done = (events.iter()).find(|e| e["type"] == "response.output_item.done");
    is_call(&done.unwrap()["item"]);
    is_call(&events.last().unwrap()["response"]["output"][0]);
    // A tool outside a namespace has none.
    f.say(CALL);
    let (_, body) = f.post(
        "/v1/responses",
        &json!({"input": "weather", "tools": tools}),
    );
    let item = json(&body)["output"][0].take();
    assert_eq!(item["name"], "get_weather");
    assert!(item.get("namespace").is_none(), "{item}");
    // It comes back in the history under the name the model called it by.
    let input = json!([{"role": "user", "content": "add"},
        {"type": "function_call", "call_id": "c1", "name": "add_up", "namespace": "mcp__calc",
            "arguments": "{\"a\": 2}"}]);
    let against = f.server.history(&[]);
    let Ok(m) = responses_input(input, None, &against, &mut Vec::new()) else {
        panic!("refused")
    };
    assert_eq!(m[1].tool_calls[0].name, "mcp__calc__add_up");
    // One may be forced by both names.
    let forced = json!({"type": "function", "name": "add_up", "namespace": "mcp__calc"});
    f.say(said);
    let (status, body) = f.post(
        "/v1/responses",
        &json!({"input": "add", "tools": tools, "tool_choice": forced}),
    );
    assert_eq!(status, 200, "{body}");
    is_call(&json(&body)["output"][0]);
}

/// Reasoning a client sends back reaches the prompt through every endpoint, for a model that reads
/// it.
#[test]
fn reasoning_goes_back_through_chat_and_messages() {
    let against = |thinks| History {
        sees: false,
        thinks,
        tools: &[],
    };
    for (thinks, want) in [
        (true, "<think>\nPlan.\n</think>\n\nDone."),
        (false, "Done."),
    ] {
        let m = json!({"role": "assistant", "content": "Done.", "reasoning_content": "Plan."});
        let m = serde_json::from_value(m).unwrap();
        let Ok(m) = openai_message(m, &against(thinks), &mut Vec::new()) else {
            panic!("refused")
        };
        assert_eq!(m.content, want);
        let content = json!([{"type": "thinking", "thinking": "Plan.", "signature": ""},
            {"type": "redacted_thinking", "data": "x"}, {"type": "text", "text": "Done."}]);
        let m = serde_json::from_value(json!({"role": "assistant", "content": content})).unwrap();
        let mut into = Vec::new();
        let read = anthropic_message(m, &against(thinks), &mut into, &mut Vec::new());
        assert!(read.is_ok());
        assert_eq!(into[0].content, want);
    }
}

/// A past call without arguments, as other servers write one.
#[test]
fn a_past_call_without_arguments_is_read() {
    let f = Fixture::new(None, Duration::ZERO);
    for arguments in [json!(""), json!(null), json!("{}")] {
        f.say("ok");
        let call = json!({"id": "abcdefghi", "type": "function",
            "function": {"name": "now", "arguments": arguments}});
        let req = json!({"messages": [{"role": "user", "content": "time?"},
            {"role": "assistant", "content": null, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "abcdefghi", "content": "12:00"}]});
        let (status, body) = f.post("/v1/chat/completions", &req);
        assert_eq!(status, 200, "{arguments}: {body}");
    }
}

/// Claude Code sends the user's own Anthropic key beside the one for this server.
#[test]
fn either_key_header_opens_the_server() {
    let f = Fixture::new(Some("k"), Duration::ZERO);
    let status = |headers: &str| f.call("GET", "/v1/models", headers, "").0;
    let (right, other) = ("Authorization: Bearer k\r\n", "x-api-key: other\r\n");
    assert_eq!(status(&format!("{right}{other}")), 200);
    assert_eq!(status(&format!("{other}{right}")), 200);
    assert_eq!(status("x-api-key: k\r\n"), 200);
    assert_eq!(status(other), 401);
    assert_eq!(status(""), 401);
}

/// `/api/status` until `done` holds, or as it is after 3 seconds.
fn status_when(f: &Fixture, done: impl Fn(&Value) -> bool) -> Value {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let v = json(&f.call("GET", "/api/status", "", "").1);
        if done(&v) || Instant::now() > deadline {
            return v;
        }
        thread::sleep(Duration::from_millis(20));
    }
}

/// The load is there before the first request, and is idle again once an answer is cancelled or
/// ended by the client's stop string, which no step of the engine reports.
#[test]
fn the_load_is_idle_when_nothing_runs() {
    let f = Fixture::new(None, Duration::from_millis(5));
    let v = json(&f.call("GET", "/api/status", "", "").1);
    for count in ["running", "waiting", "parked", "new_conversations"] {
        assert_eq!(v["load"][count], 0, "{count}: {}", v["load"]);
    }
    assert_eq!(v["model"]["full_context_chats"], v["model"]["max_seqs"]);
    f.say(&"word ".repeat(400));
    let req = json!({"messages": [{"role": "user", "content": "go"}], "stream": true});
    let mut conn = f.send("POST", "/v1/chat/completions", "", &req.to_string());
    let (mut seen, mut b) = (String::new(), [0; 256]);
    while !seen.contains(r#""content":"w"#) {
        let n = conn.read(&mut b).unwrap();
        assert!(n > 0, "{seen}");
        seen.push_str(&String::from_utf8_lossy(&b[..n]));
    }
    let v = status_when(&f, |v| v["load"]["running"] == 1);
    assert_eq!(v["load"]["running"], 1, "{}", v["load"]);
    drop(conn);
    let v = status_when(&f, |v| v["traffic"]["cancelled"] == 1);
    assert_eq!(v["traffic"]["cancelled"], 1, "{}", v["traffic"]);
    assert_eq!(v["load"]["running"], 0, "{}", v["load"]);
    f.said.lock().unwrap().clear();
    f.say(&format!("one two three {}", "word ".repeat(400)));
    let req = json!({"messages": [{"role": "user", "content": "go"}], "stop": ["three"]});
    let (status, body) = f.post("/v1/chat/completions", &req);
    assert_eq!(status, 200, "{body}");
    let v = status_when(&f, |v| v["requests"][0]["finish"] == "stopseq");
    assert_eq!(v["requests"][0]["finish"], "stopseq", "{}", v["requests"]);
    assert_eq!(v["load"]["running"], 0, "{}", v["load"]);
}

/// A monitor is answered at once while the engine is in a long step.
#[test]
fn status_does_not_wait_for_the_engine() {
    let f = Fixture::new(None, Duration::from_secs(3));
    f.say("a b c");
    let req = json!({"messages": [{"role": "user", "content": "go"}], "stream": true});
    let conn = f.send("POST", "/v1/chat/completions", "", &req.to_string());
    thread::sleep(Duration::from_millis(500));
    let start = Instant::now();
    let (status, _) = f.call("GET", "/api/status", "", "");
    let took = start.elapsed();
    drop(conn);
    assert_eq!(status, 200);
    assert!(took < Duration::from_secs(1), "{took:?}");
}
