// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Conversations on disk, in the 0.2 app's formats.
//!
//! - `conversations.json` / `projects.json`: what the store writes (Swift `JSONEncoder` defaults: dates as seconds
//!   since 2001-01-01, absent optionals left out).
//! - The export archive: `{version, exportedAt, conversations, projects}`, pretty, sorted keys, ISO-8601 dates in
//!   whole seconds.
//!
//! Compatible, not byte-identical: the fields the chat uses are typed, and every other field (tool calls, maps,
//! sketches, drafts, fields a later build adds) is kept as it was read and written back unchanged. v0.3 reads the
//! 0.2 files as a read-only import and writes only its own copy.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Seconds between 1970-01-01 and 2001-01-01 (Foundation's reference date).
pub const REFERENCE_DATE_UNIX: f64 = 978_307_200.0;

/// The keys that hold a date anywhere in the conversation model.
pub const DATE_KEYS: [&str; 6] = ["date", "created", "updated", "startedAt", "finishedAt", "exportedAt"];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attachment {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub content: String,
    #[serde(rename = "mimeType", default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(rename = "durationSeconds", default, skip_serializing_if = "Option::is_none")]
    pub duration_seconds: Option<f64>,
    #[serde(rename = "videoFrameArea", default, skip_serializing_if = "Option::is_none")]
    pub video_frame_area: Option<i64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Attachment {
    pub fn media_kind(&self) -> Option<&'static str> {
        let m = self.mime_type.as_deref()?;
        if m.starts_with("audio/") {
            Some("audio")
        } else if m.starts_with("video/") {
            Some("video")
        } else {
            None
        }
    }

    pub fn fence_hint(&self) -> String {
        match self.name.rfind('.') {
            Some(i) if i + 1 < self.name.len() && !self.name[i + 1..].contains('/') => self.name[i + 1..].to_lowercase(),
            _ => String::new(),
        }
    }

    /// Rough tokens for the context bar: chars/4 for text; frames and area for video.
    pub fn estimated_tokens(&self) -> i64 {
        if self.media_kind() == Some("video") {
            if let Some(seconds) = self.duration_seconds.filter(|s| *s > 0.0) {
                let area = self.video_frame_area.unwrap_or(1120 * 1024);
                let per_frame = (area / 1024).min(1120);
                return 1.max((seconds * 4.0) as i64 * per_frame);
            }
        }
        1.max(self.content.chars().count() as i64 / 4)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub id: String,
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub date: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attachments: Option<Vec<Attachment>>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl Message {
    /// The `<think>…</think>` block apart from the visible answer (assistant messages only).
    pub fn parts(&self) -> (Option<String>, String) {
        if self.role != "assistant" || !self.content.starts_with("<think>") {
            return (None, self.content.clone());
        }
        let rest = &self.content[7..];
        match rest.find("</think>") {
            Some(end) => (Some(rest[..end].trim().to_owned()), rest[end + 8..].trim().to_owned()),
            None => (Some(rest.trim().to_owned()), String::new()),
        }
    }

    /// What the engine gets for this message: text attachments as fenced blocks before the text.
    pub fn wire_content(&self) -> String {
        let Some(att) = self.attachments.as_ref().filter(|a| !a.is_empty()) else { return self.content.clone() };
        let blocks: Vec<String> = att
            .iter()
            .filter(|a| a.media_kind().is_none())
            .map(|a| format!("File: {}\n```{}\n{}\n```", a.name, a.fence_hint(), a.content))
            .collect();
        let head = if blocks.is_empty() { String::new() } else { blocks.join("\n\n") + "\n\n" };
        (head + &self.content).trim().to_owned()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Branch {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub messages: Vec<Message>,
    #[serde(default)]
    pub created: f64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conversation {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub messages: Vec<Message>,
    #[serde(default)]
    pub created: f64,
    #[serde(default)]
    pub updated: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned: Option<bool>,
    #[serde(rename = "projectID", default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    #[serde(rename = "systemPrompt", default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branches: Option<Vec<Branch>>,
    #[serde(rename = "activeBranchID", default, skip_serializing_if = "Option::is_none")]
    pub active_branch_id: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub id: String,
    pub name: String,
    #[serde(rename = "systemPrompt", default)]
    pub system_prompt: String,
    #[serde(default)]
    pub created: f64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug)]
pub struct Unsupported;

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("The selected file is not a compatible XeonLLM conversation archive.")
    }
}

impl std::error::Error for Unsupported {}

/// `conversations.json` as the store reads it.
pub fn decode_store(data: &[u8]) -> Result<Vec<Conversation>, serde_json::Error> {
    serde_json::from_slice(data)
}

/// `conversations.json` as the store writes it.
pub fn encode_store(conversations: &[Conversation]) -> Vec<u8> {
    serde_json::to_vec(conversations).expect("serialisable")
}

pub fn decode_projects(data: &[u8]) -> Result<Vec<Project>, serde_json::Error> {
    serde_json::from_slice(data)
}

pub fn encode_projects(projects: &[Project]) -> Vec<u8> {
    serde_json::to_vec(projects).expect("serialisable")
}

/// ISO-8601 in whole seconds (Swift's `.iso8601` strategy truncates).
pub fn iso_from_reference(seconds: f64) -> String {
    crate::settings::iso8601((seconds + REFERENCE_DATE_UNIX).floor() as i64)
}

/// `YYYY-MM-DDTHH:MM:SS[.fff](Z|±HH:MM)` → seconds since 2001.
pub fn reference_from_iso(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    if b.len() < 20 || b[4] != b'-' || b[7] != b'-' || (b[10] != b'T' && b[10] != b't') || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let num = |r: std::ops::Range<usize>| s.get(r)?.parse::<i64>().ok();
    let (y, mo, d, h, mi, se) = (num(0..4)?, num(5..7)?, num(8..10)?, num(11..13)?, num(14..16)?, num(17..19)?);
    let mut rest = &s[19..];
    let mut frac = 0.0;
    if let Some(r) = rest.strip_prefix('.') {
        let digits = r.chars().take_while(|c| c.is_ascii_digit()).count();
        frac = format!("0.{}", &r[..digits]).parse().ok()?;
        rest = &r[digits..];
    }
    let offset = match rest {
        "Z" | "z" => 0,
        o if o.len() == 6 && (o.starts_with('+') || o.starts_with('-')) => {
            let v = o[1..3].parse::<i64>().ok()? * 3600 + o[4..6].parse::<i64>().ok()? * 60;
            if o.starts_with('-') { -v } else { v }
        }
        _ => return None,
    };
    // days-from-civil (Howard Hinnant)
    let y2 = if mo <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let mp = (mo + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let unix = days * 86_400 + h * 3600 + mi * 60 + se - offset;
    Some(unix as f64 + frac - REFERENCE_DATE_UNIX)
}

/// Rewrites every date under the date keys: numbers to ISO strings (`to_iso`) or back.
pub fn convert_dates(v: &mut Value, to_iso: bool) {
    match v {
        Value::Object(map) => {
            for (k, val) in map.iter_mut() {
                if DATE_KEYS.contains(&k.as_str()) {
                    match (to_iso, &*val) {
                        (true, Value::Number(n)) => *val = Value::String(iso_from_reference(n.as_f64().unwrap_or(0.0))),
                        (false, Value::String(s)) => {
                            if let Some(t) = reference_from_iso(s) {
                                *val = serde_json::Number::from_f64(t).map_or(Value::Null, Value::Number);
                            }
                        }
                        _ => {}
                    }
                } else {
                    convert_dates(val, to_iso);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|i| convert_dates(i, to_iso)),
        _ => {}
    }
}

/// The export archive, as the 0.2 app writes it.
pub fn export_archive(conversations: &[Conversation], projects: &[Project], exported_at: f64) -> String {
    let mut v = serde_json::json!({
        "version": 1,
        "exportedAt": exported_at,
        "conversations": conversations,
        "projects": projects,
    });
    convert_dates(&mut v, true);
    // serde_json's Map is sorted (no preserve_order), which is the archive's key order
    serde_json::to_string_pretty(&v).expect("serialisable")
}

/// An archive, the plain store list, or nothing this build understands.
pub fn import_archive(data: &[u8]) -> Result<(Vec<Conversation>, Vec<Project>), Unsupported> {
    let mut v: Value = serde_json::from_slice(data).map_err(|_| Unsupported)?;
    if v.is_object() {
        convert_dates(&mut v, false);
        let conversations = serde_json::from_value(v["conversations"].take()).map_err(|_| Unsupported)?;
        let projects = serde_json::from_value(v["projects"].take()).map_err(|_| Unsupported)?;
        return Ok((conversations, projects));
    }
    let conversations = serde_json::from_value(v).map_err(|_| Unsupported)?;
    Ok((conversations, vec![]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_dates_round_trip_in_whole_seconds() {
        assert_eq!(iso_from_reference(787708800.5), "2025-12-18T00:00:00Z");
        assert_eq!(reference_from_iso("2025-12-18T00:00:00Z"), Some(787708800.0));
        assert_eq!(reference_from_iso("2025-12-18T01:00:00+01:00"), Some(787708800.0));
        assert_eq!(reference_from_iso("2025-12-18T00:00:00.25Z"), Some(787708800.25));
        assert_eq!(reference_from_iso("2000-12-31T23:59:59Z"), Some(-1.0));
        assert_eq!(reference_from_iso("nope"), None);
    }

    #[test]
    fn unknown_fields_survive() {
        let src = br#"[{"id":"A","title":"t","messages":[{"id":"m","role":"user","content":"x","date":1,"future":{"k":[1,2]}}],
            "created":0,"updated":0,"laterField":"kept"}]"#;
        let c = decode_store(src).unwrap();
        let again: Value = serde_json::from_slice(&encode_store(&c)).unwrap();
        assert_eq!(again[0]["laterField"], "kept");
        assert_eq!(again[0]["messages"][0]["future"]["k"][1], 2);
        assert!(import_archive(b"42").is_err());
    }
}
