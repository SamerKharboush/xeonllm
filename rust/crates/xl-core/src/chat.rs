// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! A conversation as the chat holds it, and the request the engine gets for it.

use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub fn raw(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub role: Role,
    pub content: String,
    /// The model's reasoning, shown apart and never sent back (history turns go without it).
    pub reasoning: String,
    /// Set while the answer streams, and on an answer that ended early.
    pub incomplete: bool,
    pub error: Option<String>,
}

impl Turn {
    pub fn new(role: Role, content: &str) -> Turn {
        Turn { role, content: content.into(), reasoning: String::new(), incomplete: false, error: None }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Conversation {
    pub id: String,
    pub system: String,
    pub turns: Vec<Turn>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    pub temperature: f64,
    pub max_tokens: i64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.7, max_tokens: 2048 }
    }
}

impl Conversation {
    pub fn with_id(id: &str) -> Conversation {
        Conversation { id: id.into(), ..Default::default() }
    }

    /// Adds the user's message and an empty assistant turn to stream into; `None` for an empty message.
    pub fn ask(&mut self, text: &str) -> Option<usize> {
        let text = text.trim();
        if text.is_empty() || self.streaming() {
            return None;
        }
        self.turns.push(Turn::new(Role::User, text));
        let mut answer = Turn::new(Role::Assistant, "");
        answer.incomplete = true;
        self.turns.push(answer);
        Some(self.turns.len() - 1)
    }

    pub fn streaming(&self) -> bool {
        self.turns.last().is_some_and(|t| t.role == Role::Assistant && t.incomplete && t.error.is_none())
    }

    /// The OpenAI-style body for the answer at `answer`: system prompt, then the turns before it. Failed answers
    /// and reasoning stay out.
    pub fn request(&self, answer: usize, sampling: &Sampling) -> Value {
        let mut messages = vec![];
        if !self.system.trim().is_empty() {
            messages.push(json!({"role": "system", "content": self.system}));
        }
        for t in self.turns.iter().take(answer) {
            if t.error.is_some() || (t.role == Role::Assistant && t.content.is_empty()) {
                continue;
            }
            messages.push(json!({"role": t.role.raw(), "content": t.content}));
        }
        json!({
            "messages": messages,
            "stream": true,
            "temperature": sampling.temperature,
            "max_tokens": sampling.max_tokens,
            "stream_options": {"include_usage": true},
        })
    }

    /// Replaces the streaming answer's text with what has arrived so far.
    pub fn update_answer(&mut self, answer: usize, visible: &str, reasoning: &str) {
        if let Some(t) = self.turns.get_mut(answer) {
            t.content = visible.into();
            t.reasoning = reasoning.into();
        }
    }

    pub fn finish_answer(&mut self, answer: usize, error: Option<String>, cut: bool) {
        if let Some(t) = self.turns.get_mut(answer) {
            t.incomplete = cut || error.is_some();
            t.error = error;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_leave_out_reasoning_failures_and_the_answer_itself() {
        let mut c = Conversation::with_id("c1");
        c.system = "Be brief.".into();
        assert_eq!(c.ask("   "), None);
        let a = c.ask("Hi").unwrap();
        assert!(c.streaming());
        assert_eq!(c.ask("again"), None, "one answer at a time");
        c.update_answer(a, "Hello!", "thinking…");
        c.finish_answer(a, None, false);
        assert!(!c.streaming());
        let b = c.ask("Fail please").unwrap();
        c.finish_answer(b, Some("GPU failed".into()), false);
        let d = c.ask("Next").unwrap();
        let body = c.request(d, &Sampling::default());
        let roles: Vec<_> = body["messages"].as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap().to_owned()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "user", "user"]);
        assert_eq!(body["messages"][2]["content"], "Hello!");
        assert!(!body.to_string().contains("thinking"));
        assert_eq!(body["stream"], true);
    }
}
