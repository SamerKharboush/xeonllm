// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Subtitle cues: SRT parsing and SRT, WebVTT and plain-text export.
//! Port of `Sources/Subtitles/SubtitleCue.swift` (0.2.12); golden cases in `tests/golden/subtitles.jsonl`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubtitleCue {
    pub id: i64,
    pub start: f64,
    pub end: f64,
    pub text: String,
}

impl SubtitleCue {
    pub fn srt_block(&self) -> String {
        format!("{}\n{} --> {}\n{}", self.id, timestamp(self.start, ","), timestamp(self.end, ","), self.text)
    }

    pub fn vtt_block(&self) -> String {
        format!("{} --> {}\n{}", timestamp(self.start, "."), timestamp(self.end, "."), self.text)
    }
}

/// Blocks are separated by a blank line; a block that is not `id`, `start --> end` and some text is skipped.
pub fn parse_srt(raw: &str) -> Vec<SubtitleCue> {
    raw.replace("\r\n", "\n").split("\n\n").filter_map(parse_block).collect()
}

pub fn srt(cues: &[SubtitleCue]) -> String {
    let body: Vec<String> = cues.iter().map(SubtitleCue::srt_block).collect();
    body.join("\n\n") + if cues.is_empty() { "" } else { "\n" }
}

pub fn vtt(cues: &[SubtitleCue]) -> String {
    let body: Vec<String> = cues.iter().map(SubtitleCue::vtt_block).collect();
    format!("WEBVTT\n\n{}{}", body.join("\n\n"), if cues.is_empty() { "" } else { "\n" })
}

/// One paragraph per stretch of speech: a gap of more than 2 s starts a new one.
pub fn plain_text(cues: &[SubtitleCue]) -> String {
    if cues.is_empty() {
        return String::new();
    }
    let mut paragraphs: Vec<String> = Vec::new();
    let mut current = String::new();
    for (index, cue) in cues.iter().enumerate() {
        if index > 0 && cue.start - cues[index - 1].end > 2.0 && !current.is_empty() {
            paragraphs.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(&cue.text.replace('\n', " / "));
    }
    if !current.is_empty() {
        paragraphs.push(current);
    }
    paragraphs.join("\n\n") + "\n"
}

/// `HH:MM:SS<decimal>mmm`, rounded to the millisecond, never negative.
pub fn timestamp(seconds: f64, decimal: &str) -> String {
    let ms = ((seconds * 1_000.0).round() as i64).max(0);
    format!(
        "{:02}:{:02}:{:02}{}{:03}",
        ms / 3_600_000,
        (ms / 60_000) % 60,
        (ms / 1_000) % 60,
        decimal,
        ms % 1_000
    )
}

fn parse_block(block: &str) -> Option<SubtitleCue> {
    let lines: Vec<&str> = block.split('\n').collect();
    if lines.len() < 3 {
        return None;
    }
    let id = swift_int(lines[0])?;
    let bounds: Vec<&str> = lines[1].split(" --> ").collect();
    if bounds.len() != 2 {
        return None;
    }
    let start = seconds(bounds[0])?;
    let end = seconds(bounds[1])?;
    let joined = lines[2..].join(" ");
    let text = joined.split(char::is_whitespace).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return None;
    }
    Some(SubtitleCue { id, start, end, text })
}

fn seconds(value: &str) -> Option<f64> {
    let replaced = value.replace(',', ".");
    // Swift's split omits empty pieces
    let parts: Vec<&str> = replaced.split(':').filter(|s| !s.is_empty()).collect();
    if parts.len() != 3 {
        return None;
    }
    Some(swift_double(parts[0])? * 3_600.0 + swift_double(parts[1])? * 60.0 + swift_double(parts[2])?)
}

/// `Int(String)` in Swift: an optional sign and ASCII digits, nothing else.
pub(crate) fn swift_int(s: &str) -> Option<i64> {
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

/// `Double(String)` in Swift: no surrounding whitespace, decimal or the inf/nan words.
pub(crate) fn swift_double(s: &str) -> Option<f64> {
    if s.is_empty() || s.trim() != s {
        return None;
    }
    s.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_and_padding() {
        assert_eq!(timestamp(3661.0015, ","), "01:01:01,002");
        assert_eq!(timestamp(-4.0, "."), "00:00:00.000");
    }

    #[test]
    fn a_block_without_text_is_skipped() {
        assert!(parse_srt("1\n00:00:01,000 --> 00:00:02,000\n   ").is_empty());
    }
}
