// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The engine's chat stream as the app reads it: server-sent event lines, and the answer they add up to.
//! Port of `Sources/Chat/StreamLines.swift`, `ChatStreamProtocol.swift` and the error helpers of
//! `ChatNative.swift` (0.2.12). Golden cases in `tests/golden/chat-stream.jsonl`.

use serde_json::{Map, Value};
use std::sync::LazyLock;

/// Splits bytes into SSE lines at LF, dropping a CR before it and leaving empty lines out. Only LF breaks a line:
/// U+2028, U+2029 and U+0085 may sit unescaped inside a JSON string.
#[derive(Debug, Default)]
pub struct LineSplitter {
    pending: Vec<u8>,
}

impl LineSplitter {
    /// Feeds bytes and returns the lines they complete.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        let mut out = vec![];
        for &b in bytes {
            if b != b'\n' {
                self.pending.push(b);
                continue;
            }
            if self.pending.last() == Some(&b'\r') {
                self.pending.pop();
            }
            if !self.pending.is_empty() {
                out.push(String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned());
            }
        }
        out
    }

    /// The last line when the stream ends without a newline.
    pub fn finish(&mut self) -> Option<String> {
        (!self.pending.is_empty()).then(|| String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned())
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamEvent {
    pub received_content: bool,
    pub received_tool_call: bool,
    pub progress: Option<f64>,
    pub completed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamError {
    pub message: String,
    /// The server ended the turn with this error: resuming would only replace it.
    pub from_server: bool,
    /// The engine failed on the GPU.
    pub gpu: bool,
    /// Cut before the answer ended and not resumable.
    pub cut: bool,
    /// The request did not fit the context: the tokens the engine counted for it.
    pub context_tokens: Option<i64>,
}

impl std::fmt::Display for StreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for StreamError {}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Timings {
    pub cached_tokens: Option<i64>,
    pub prompt_tokens: Option<i64>,
    pub prompt_milliseconds: Option<f64>,
    pub generated_tokens: Option<i64>,
    pub generation_milliseconds: Option<f64>,
    /// Wall time from sending the request to the first visible token, measured by the app.
    pub time_to_first_token_milliseconds: Option<f64>,
}

impl Timings {
    /// From the engine's `timings` object; None when it carries none of the token counts.
    pub fn from_json(j: &Map<String, Value>) -> Option<Timings> {
        let int = |k: &str| j.get(k).and_then(number).map(|v| v as i64);
        let dbl = |k: &str| j.get(k).and_then(number);
        let t = Timings {
            cached_tokens: int("cache_n"),
            prompt_tokens: int("prompt_n"),
            prompt_milliseconds: dbl("prompt_ms"),
            generated_tokens: int("predicted_n"),
            generation_milliseconds: dbl("predicted_ms"),
            time_to_first_token_milliseconds: None,
        };
        (t.cached_tokens.is_some() || t.prompt_tokens.is_some() || t.generated_tokens.is_some()).then_some(t)
    }

    fn rate(tokens: Option<i64>, ms: Option<f64>) -> Option<f64> {
        match (tokens, ms) {
            (Some(t), Some(m)) if t > 0 && m > 0.0 => Some(t as f64 * 1000.0 / m),
            _ => None,
        }
    }

    pub fn prompt_tokens_per_second(&self) -> Option<f64> {
        Self::rate(self.prompt_tokens, self.prompt_milliseconds)
    }

    pub fn generation_tokens_per_second(&self) -> Option<f64> {
        Self::rate(self.generated_tokens, self.generation_milliseconds)
    }
}

/// A JSON number as `NSNumber` reads it: a bool counts as 0 or 1.
fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(*b as i64 as f64),
        _ => None,
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCallFragment {
    pub server_id: Option<String>,
    pub name: String,
    pub arguments: String,
}

/// The answer so far: reasoning, visible text, usage, timings, MTP acceptance, finish reason and tool calls.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Accumulator {
    pub reasoning: String,
    pub visible: String,
    pub usage: Option<(i64, i64)>,
    pub timings: Option<Timings>,
    pub mtp_accept: Option<f64>,
    pub finish_reason: Option<String>,
    pub tool_calls: Vec<ToolCallFragment>,
}

impl Accumulator {
    /// One SSE line. None for a line that is not a `data: ` JSON object; an error the engine streamed is returned as Err.
    pub fn consume(&mut self, line: &str) -> Result<Option<StreamEvent>, StreamError> {
        let Some(payload) = line.strip_prefix("data: ") else { return Ok(None) };
        if payload == "[DONE]" {
            return Ok(Some(StreamEvent { completed: true, ..Default::default() }));
        }
        let Ok(Value::Object(object)) = serde_json::from_str::<Value>(payload) else { return Ok(None) };

        if let Some(message) = streamed_error(&object) {
            let error = object.get("error").and_then(Value::as_object);
            return Err(StreamError {
                message,
                from_server: true,
                gpu: is_gpu_failure(error),
                cut: false,
                context_tokens: context_tokens(error),
            });
        }
        if let Some(u) = object.get("usage").and_then(Value::as_object) {
            if let (Some(p), Some(c)) = (u.get("prompt_tokens").and_then(number), u.get("completion_tokens").and_then(number)) {
                self.usage = Some((p as i64, c as i64));
            }
        }
        if let Some(t) = object.get("timings").and_then(Value::as_object) {
            if let Some(parsed) = Timings::from_json(t) {
                self.timings = Some(parsed);
            }
            if let Some(drafted) = t.get("draft_n").and_then(number).map(|v| v as i64).filter(|&d| d > 0) {
                if let Some(accepted) = t.get("draft_n_accepted").and_then(number) {
                    self.mtp_accept = Some(accepted as i64 as f64 / drafted as f64);
                }
            }
        }
        let mut event = StreamEvent::default();
        if let Some(p) = object.get("prompt_progress").and_then(Value::as_object) {
            if let (Some(done), Some(total)) = (p.get("processed").and_then(number), p.get("total").and_then(number)) {
                let (done, total) = (done as i64, total as i64);
                if total > 0 {
                    event.progress = Some(1f64.min(done as f64 / total as f64));
                }
            }
        }
        let Some(choice) = object.get("choices").and_then(Value::as_array).and_then(|c| c.first()).and_then(Value::as_object) else {
            return Ok(Some(event));
        };
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str).filter(|r| !r.is_empty()) {
            self.finish_reason = Some(reason.to_owned());
        }
        if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
            if let Some(text) = delta.get("reasoning_content").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                self.reasoning.push_str(text);
                event.received_content = true;
            }
            if let Some(text) = delta.get("content").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                self.visible.push_str(text);
                event.received_content = true;
            }
            if let Some(fragments) = delta.get("tool_calls").and_then(Value::as_array) {
                let objects: Vec<&Map<String, Value>> = fragments.iter().filter_map(Value::as_object).collect();
                self.merge_tool_calls(&objects);
                event.received_tool_call = !objects.is_empty();
            }
        }
        Ok(Some(event))
    }

    fn merge_tool_calls(&mut self, fragments: &[&Map<String, Value>]) {
        for f in fragments {
            let index = f.get("index").and_then(number).map_or(self.tool_calls.len(), |i| i as usize);
            while self.tool_calls.len() <= index {
                self.tool_calls.push(ToolCallFragment::default());
            }
            let call = &mut self.tool_calls[index];
            if let Some(id) = f.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                call.server_id = Some(id.to_owned());
            }
            let Some(function) = f.get("function").and_then(Value::as_object) else { continue };
            if let Some(name) = function.get("name").and_then(Value::as_str) {
                call.name.push_str(name);
            }
            if let Some(args) = function.get("arguments").and_then(Value::as_str) {
                call.arguments.push_str(args);
            }
        }
    }
}

static GPU_FAILURE: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r"(?i)^compute error|error state|kIOAccel|failed to process mtmd|non-finite logits").unwrap());

/// A failure the engine reports as a GPU fault, by its type or its message.
pub fn is_gpu_failure(error: Option<&Map<String, Value>>) -> bool {
    let Some(e) = error else { return false };
    e.get("type").and_then(Value::as_str) == Some("engine_gpu_error")
        || GPU_FAILURE.is_match(e.get("message").and_then(Value::as_str).unwrap_or(""))
}

pub const GPU_FAILED: &str = "The engine failed on the GPU while processing the request, so it did not finish.";
pub const INVALID_RESULTS: &str = "The GPU returned invalid numbers for this answer, so it was stopped.";

/// The message for an error object the engine put in the stream; None when there is no `error` key.
pub fn streamed_error(object: &Map<String, Value>) -> Option<String> {
    let error = object.get("error")?;
    if let Some(details) = error.as_object() {
        if let Some(message) = details.get("message").and_then(Value::as_str).filter(|m| !m.is_empty()) {
            return Some(failure_message(details).unwrap_or_else(|| message.to_owned()));
        }
    }
    if let Some(message) = error.as_str().filter(|m| !m.is_empty()) {
        return Some(message.to_owned());
    }
    Some("the engine interrupted the response".into())
}

/// The engine's own failures, worded for the chat: a GPU fault and a request too large for the context.
pub fn failure_message(error: &Map<String, Value>) -> Option<String> {
    let kind = error.get("type").and_then(Value::as_str).unwrap_or("");
    let message = error.get("message").and_then(Value::as_str).unwrap_or("");
    if is_gpu_failure(Some(error)) {
        return Some(if kind == "engine_gpu_error" { message.to_owned() } else { GPU_FAILED.to_owned() });
    }
    if kind == "exceed_context_size_error" {
        if let (Some(tokens), Some(context)) = (error.get("n_prompt_tokens").and_then(number), error.get("n_ctx").and_then(number)) {
            return Some(format!(
                "The request needs {} tokens but the context holds {}: the message, attachments and history do not fit. If there are older messages, the app summarizes them now and the message can be sent again; otherwise raise the context size in Settings, attach less, or start a new chat.",
                tokens as i64, context as i64
            ));
        }
    }
    None
}

pub fn context_tokens(error: Option<&Map<String, Value>>) -> Option<i64> {
    let e = error?;
    if e.get("type").and_then(Value::as_str) != Some("exceed_context_size_error") {
        return None;
    }
    e.get("n_prompt_tokens").and_then(number).map(|v| v as i64)
}

/// Whether an answer stopped for "length" ran out of context rather than of its own limit.
pub fn cut_by_context(usage: Option<(i64, i64)>, max_tokens: i64, context: i64) -> bool {
    let Some((prompt, completion)) = usage else { return false };
    if context > 0 && prompt + completion + 1 >= context {
        return true;
    }
    max_tokens > 0 && completion < max_tokens
}

/// The key the engine files a resumable stream under: the conversation, and the model when one is named.
pub fn stream_identity(conversation_id: &str, model: Option<&str>) -> String {
    match model.filter(|m| !m.is_empty()) {
        Some(m) => format!("{conversation_id}::{m}"),
        None => conversation_id.to_owned(),
    }
}

/// Query-value encoding as 0.2.x did it: URL-query-allowed characters minus `/&=+?#`.
fn encode_identity(identity: &str) -> String {
    let mut out = String::new();
    for c in identity.chars() {
        let allowed = c.is_ascii_alphanumeric() || "-._~!$'()*,;:@".contains(c);
        if allowed {
            out.push(c);
        } else {
            let mut buf = [0u8; 4];
            for b in c.encode_utf8(&mut buf).bytes() {
                out.push_str(&format!("%{b:02X}"));
            }
        }
    }
    out
}

/// Where a dropped client picks a keyed stream up again.
pub fn resume_path(identity: &str, from: i64) -> String {
    format!("/v1/stream?conv_id={}&from={from}", encode_identity(identity))
}

/// DELETE here stops the generation; closing the connection does not.
pub fn stop_path(identity: &str) -> String {
    format!("/v1/stream?conv_id={}", encode_identity(identity))
}
