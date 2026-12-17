// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Replays the chat-stream cases the 0.2.12 Swift app recorded (`BehaviourRecorderTests.testRecordChatStream`).

use serde_json::{json, Value};
use xl_engine::stream::{self, Accumulator, LineSplitter};

fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w))),
        _ => a == b,
    }
}

fn run(input: &Value) -> Value {
    let body = input["body"].as_str().unwrap().as_bytes();
    let mut splitter = LineSplitter::default();
    let mut lines = vec![];
    for piece in body.chunks(7) {
        lines.extend(splitter.push(piece));
    }
    lines.extend(splitter.finish());
    let mut acc = Accumulator::default();
    let mut events = vec![];
    let mut error = Value::Null;
    for line in lines {
        match acc.consume(&line) {
            Ok(Some(e)) => events.push(json!({"content": e.received_content, "toolCall": e.received_tool_call,
                "progress": e.progress, "completed": e.completed})),
            Ok(None) => events.push(json!({"ignored": line})),
            Err(e) => {
                error = json!({"message": e.message, "fromServer": e.from_server, "gpu": e.gpu, "contextTokens": e.context_tokens});
                break;
            }
        }
    }
    let timings = acc.timings.as_ref().map(|t| json!({"cachedTokens": t.cached_tokens, "promptTokens": t.prompt_tokens,
        "promptMilliseconds": t.prompt_milliseconds, "generatedTokens": t.generated_tokens,
        "generationMilliseconds": t.generation_milliseconds, "promptTokensPerSecond": t.prompt_tokens_per_second(),
        "generationTokensPerSecond": t.generation_tokens_per_second()}));
    json!({"events": events, "error": error, "reasoning": acc.reasoning, "visible": acc.visible,
        "usage": acc.usage.map(|(p, c)| json!([p, c])), "timings": timings, "mtpAccept": acc.mtp_accept,
        "finishReason": acc.finish_reason,
        "toolCalls": acc.tool_calls.iter().map(|t| json!({"serverID": t.server_id, "name": t.name, "arguments": t.arguments})).collect::<Vec<_>>()})
}

#[test]
fn chat_stream_matches_the_swift_app() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/chat-stream.jsonl")).unwrap();
    let mut failures = vec![];
    let mut n = 0;
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let c: Value = serde_json::from_str(line).unwrap();
        let (f, input, want) = (c["fn"].as_str().unwrap(), &c["input"], &c["output"]);
        let got = match f {
            "ChatStreamAccumulator.consume" => run(input),
            "ChatStore.cutByContext" => json!(stream::cut_by_context(
                Some((input["prompt"].as_i64().unwrap(), input["completion"].as_i64().unwrap())),
                input["maxTokens"].as_i64().unwrap(), input["context"].as_i64().unwrap())),
            "ChatStreamIdentity" => {
                let id = stream::stream_identity(input["conversationID"].as_str().unwrap(), input["model"].as_str());
                json!({"identity": id, "resume": format!("http://127.0.0.1:18099{}", stream::resume_path(&id, 42)),
                    "stop": format!("http://127.0.0.1:18099{}", stream::stop_path(&id))})
            }
            other => panic!("line {}: {other} is not ported", i + 1),
        };
        n += 1;
        if !same(&got, want) {
            failures.push(format!("line {}: {f}\n  want {want}\n  got  {got}", i + 1));
        }
    }
    assert!(failures.is_empty(), "{} of {n} differ\n{}", failures.len(), failures.join("\n"));
}
