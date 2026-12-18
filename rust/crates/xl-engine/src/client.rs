// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Streaming a chat completion from the engine: send the request, read the SSE body as it arrives, hand each event
//! to the caller, and finish with the accumulated answer. Cancelling closes the connection and asks the engine to
//! stop the keyed stream (closing alone leaves it running for a resume).

use crate::http::{self, Request, Timeouts};
use crate::stream::{self, Accumulator, LineSplitter, StreamError, StreamEvent};
use serde_json::Value;
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub port: u16,
    pub api_key: Option<String>,
    /// The OpenAI-style body; `stream` is forced on.
    pub body: Value,
    /// The key the engine files the stream under (see `stream::stream_identity`), for stop and resume.
    pub identity: Option<String>,
    /// Longest silence tolerated; a long prompt keeps the engine quiet while it reads.
    pub idle_timeout: Duration,
}

/// Cancels a running stream from another thread.
#[derive(Clone, Default)]
pub struct Cancel {
    flag: Arc<AtomicBool>,
    socket: Arc<Mutex<Option<std::net::TcpStream>>>,
}

impl Cancel {
    pub fn new() -> Cancel {
        Cancel::default()
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        if let Some(s) = self.socket.lock().unwrap().take() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// `[DONE]` or the body ended after a finish reason.
    Finished,
    Cancelled,
}

#[derive(Debug)]
pub enum ChatError {
    /// No connection or a broken one before any answer.
    Connect(std::io::Error),
    /// The engine answered with a non-200 status.
    Status { status: u16, error: StreamError },
    /// An error the engine streamed, or a stream cut short.
    Stream(StreamError),
}

impl std::fmt::Display for ChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChatError::Connect(e) => write!(f, "could not reach the engine: {e}"),
            ChatError::Status { status, error } => write!(f, "{status}: {}", error.message),
            ChatError::Stream(e) => f.write_str(&e.message),
        }
    }
}

impl std::error::Error for ChatError {}

pub const CUT_CONNECTION: &str =
    "The connection to the server was cut before the answer ended, so it is incomplete. Send the message again.";

/// An error body from a failed request, read the way the stream's errors are.
fn status_error(status: u16, body: &[u8]) -> StreamError {
    let object = serde_json::from_slice::<Value>(body).ok().and_then(|v| v.as_object().cloned());
    let message = object
        .as_ref()
        .and_then(stream::streamed_error)
        .unwrap_or_else(|| {
            let text = String::from_utf8_lossy(body).trim().to_owned();
            if text.is_empty() { format!("the engine answered {status}") } else { text }
        });
    let error = object.as_ref().and_then(|o| o.get("error")).and_then(Value::as_object);
    StreamError { message, from_server: true, gpu: stream::is_gpu_failure(error), cut: false, context_tokens: stream::context_tokens(error) }
}

/// Runs one streamed chat completion. `on_event` sees every event with the answer so far.
pub fn stream_chat(
    req: &ChatRequest,
    cancel: &Cancel,
    mut on_event: impl FnMut(&StreamEvent, &Accumulator),
) -> Result<(Accumulator, Outcome), ChatError> {
    let mut body = req.body.clone();
    if let Some(o) = body.as_object_mut() {
        o.insert("stream".into(), Value::Bool(true));
    }
    let bytes = serde_json::to_vec(&body).expect("serialisable");
    let mut request = Request::post_json("/v1/chat/completions", &bytes).bearer(req.api_key.as_deref());
    // the engine files a keyed stream under this, for stop and resume (ChatNative)
    if let Some(id) = &req.identity {
        request.headers.push(("X-Conversation-Id", id.clone()));
    }
    let timeouts = Timeouts { connect: Duration::from_secs(3), read: req.idle_timeout };
    let started = Instant::now();
    let mut response = http::send(req.port, &request, timeouts).map_err(ChatError::Connect)?;
    if response.status != 200 {
        let status = response.status;
        let body = response.bytes().unwrap_or_default();
        return Err(ChatError::Status { status, error: status_error(status, &body) });
    }
    *cancel.socket.lock().unwrap() = response.interrupter().ok();
    if cancel.is_cancelled() {
        response.close();
        return Ok((Accumulator::default(), Outcome::Cancelled));
    }

    let mut acc = Accumulator::default();
    let mut lines = LineSplitter::default();
    let mut buf = [0u8; 16 * 1024];
    let mut first_visible: Option<f64> = None;
    let mut handle = |line: &str, acc: &mut Accumulator| -> Result<bool, ChatError> {
        match acc.consume(line) {
            Ok(Some(event)) => {
                if event.received_content && first_visible.is_none() && !acc.visible.is_empty() {
                    first_visible = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                on_event(&event, acc);
                Ok(event.completed)
            }
            Ok(None) => Ok(false),
            Err(e) => Err(ChatError::Stream(e)),
        }
    };
    let ended_cleanly = loop {
        let n = match response.read(&mut buf) {
            Ok(n) => n,
            Err(_) if cancel.is_cancelled() => return Ok((acc, Outcome::Cancelled)),
            Err(_) => break false,
        };
        if n == 0 {
            if let Some(last) = lines.finish() {
                if handle(&last, &mut acc)? {
                    break true;
                }
            }
            break acc.finish_reason.is_some();
        }
        let mut done = false;
        for line in lines.push(&buf[..n]) {
            if handle(&line, &mut acc)? {
                done = true;
                break;
            }
        }
        if done {
            break true;
        }
    };
    cancel.socket.lock().unwrap().take();
    if let (Some(t), Some(ms)) = (acc.timings.as_mut(), first_visible) {
        t.time_to_first_token_milliseconds = Some(ms);
    }
    if cancel.is_cancelled() {
        return Ok((acc, Outcome::Cancelled));
    }
    if !ended_cleanly {
        return Err(ChatError::Stream(StreamError {
            message: CUT_CONNECTION.into(),
            from_server: false,
            gpu: false,
            cut: true,
            context_tokens: None,
        }));
    }
    Ok((acc, Outcome::Finished))
}

/// Asks the engine to stop the keyed stream (closing the connection does not).
pub fn stop_stream(port: u16, identity: &str, api_key: Option<&str>) -> std::io::Result<u16> {
    let path = stream::stop_path(identity);
    let r = http::send(port, &Request::delete(&path).bearer(api_key), Timeouts::default())?;
    Ok(r.status)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::testserver::serve;
    use serde_json::json;

    fn sse(lines: &[&str]) -> Vec<u8> {
        let body: String = lines.iter().map(|l| format!("{l}\n\n")).collect();
        let mut chunked = String::new();
        for piece in body.as_bytes().chunks(11) {
            chunked.push_str(&format!("{:x}\r\n{}\r\n", piece.len(), String::from_utf8_lossy(piece)));
        }
        chunked.push_str("0\r\n\r\n");
        format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{chunked}").into_bytes()
    }

    fn request(port: u16) -> ChatRequest {
        ChatRequest {
            port,
            api_key: None,
            body: json!({"messages": [{"role": "user", "content": "hi"}]}),
            identity: None,
            idle_timeout: Duration::from_secs(5),
        }
    }

    #[test]
    fn streams_an_answer() {
        let (port, server) = serve(vec![sse(&[
            r#"data: {"choices":[{"index":0,"delta":{"content":"Hel"}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}"#,
            r#"data: {"choices":[],"timings":{"prompt_n":3,"prompt_ms":10,"predicted_n":2,"predicted_ms":20}}"#,
            "data: [DONE]",
        ])]);
        let mut seen = vec![];
        let (acc, outcome) = stream_chat(&request(port), &Cancel::new(), |_, a| seen.push(a.visible.clone())).unwrap();
        assert_eq!(outcome, Outcome::Finished);
        assert_eq!(acc.visible, "Hello");
        assert_eq!(seen.first().map(String::as_str), Some("Hel"));
        assert!(acc.timings.unwrap().time_to_first_token_milliseconds.is_some());
        let req = &server.join().unwrap()[0];
        assert!(req.contains(r#""stream":true"#));
        assert!(!req.contains("X-Conversation-Id"));
    }

    #[test]
    fn sends_the_stream_identity() {
        let (port, server) = serve(vec![sse(&["data: [DONE]"])]);
        let mut r = request(port);
        r.identity = Some("conv::model".into());
        stream_chat(&r, &Cancel::new(), |_, _| {}).unwrap();
        assert!(server.join().unwrap()[0].contains("X-Conversation-Id: conv::model\r\n"));
    }

    #[test]
    fn a_streamed_gpu_error_is_an_error() {
        let (port, _s) = serve(vec![sse(&[r#"data: {"error":{"type":"engine_gpu_error","message":"compute error"}}"#])]);
        match stream_chat(&request(port), &Cancel::new(), |_, _| {}) {
            Err(ChatError::Stream(e)) => assert!(e.gpu && e.from_server),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_cut_stream_is_reported_as_cut() {
        let cut = b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"par\"}}]}\n\n".to_vec();
        let (port, _s) = serve(vec![cut]);
        match stream_chat(&request(port), &Cancel::new(), |_, _| {}) {
            Err(ChatError::Stream(e)) => assert!(e.cut),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_rejected_request_reads_the_error_body() {
        let body = r#"{"error":{"type":"exceed_context_size_error","message":"x","n_prompt_tokens":9000,"n_ctx":4096}}"#;
        let resp = format!("HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\n\r\n{body}", body.len()).into_bytes();
        let (port, _s) = serve(vec![resp]);
        match stream_chat(&request(port), &Cancel::new(), |_, _| {}) {
            Err(ChatError::Status { status: 400, error }) => {
                assert_eq!(error.context_tokens, Some(9000));
                assert!(error.message.starts_with("The request needs 9000 tokens"));
            }
            other => panic!("{other:?}"),
        }
    }
}
