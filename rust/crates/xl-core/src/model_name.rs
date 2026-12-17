// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Model titles from file names: title, size, quantisation, badges and family.
//! Port of `Sources/Models/ModelName.swift` (0.2.12); golden cases in `tests/golden/model-names.jsonl`.

use crate::hub;
use crate::subtitles::swift_double;
use crate::url::Url;
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

const SEP: &str = r"[-_.\s]";

static QUANT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)(?:^|{SEP})((?:UD-)?(?:IQ|Q)\d+(?:_\d+)?(?:_[KSMNLX]+)*|BF16|F16|F32|FP16|FP8|MXFP4|TQ\d+_\d+[A-Za-z]*)(?:$|{SEP})"
    ))
    .unwrap()
});
static SIZE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)(?:^|{SEP})((?:\d+(?:\.\d+)?[BM]-\d+(?:\.\d+)?[BM])|(?:\d+x)?E?\d+(?:\.\d+)?[BM](?:-A\d+(?:\.\d+)?B)?)(?:$|{SEP})"
    ))
    .unwrap()
});
static MMPROJ: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)[-.]?mmproj|^mmproj-|^mtp-").unwrap());
static SHARD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)-\d{5}-of-\d{5}").unwrap());
static ACTIVE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)[-_.]a(\d+(?:\.\d+)?)b(?:[-_.]|$)").unwrap());
static ACTIVE_TOTAL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:^|[-_.])(\d+(?:\.\d+)?)([BM])-(\d+(?:\.\d+)?)[BM](?:[-_.]|$)").unwrap());
static MOE_TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)(^|[-_.])a\d+(?:\.\d+)?b($|[-_.])").unwrap());
static EXPERTS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)(^|[-_.])\d+x\d").unwrap());
static GGUF_TAIL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)[-_.]*gguf.*$").unwrap());

const ATTR_BADGES: &[(&str, &str)] = &[
    ("uncensored", "Uncensored"), ("abliterated", "Abliterated"), ("thinking", "Thinking"),
    ("reasoning", "Reasoning"), ("instruct", "Instruct"), ("coder", "Coder"), ("chat", "Chat"),
    ("distill", "Distill"), ("reap", "REAP"), ("base", "Base"), ("qat", "QAT"),
];
const STRIP_FROM_BASE: &[&str] = &["uncensored", "abliterated", "distill", "reap", "thinking", "reasoning", "qat"];
const ACRONYMS: &[(&str, &str)] =
    &[("gpt", "GPT"), ("oss", "OSS"), ("vl", "VL"), ("glm", "GLM"), ("qwq", "QwQ"), ("moe", "MoE"), ("qat", "QAT")];

/// Bucket for makers the table does not know.
pub const OTHER_FAMILY: &str = "Others";

/// Longest and most specific keys first: a token is matched by prefix.
const FAMILIES: &[(&str, &str)] = &[
    ("qwq", "Qwen"), ("qwen", "Qwen"), ("chatglm", "GLM"), ("glm", "GLM"),
    ("tinyllama", "Llama"), ("codellama", "Llama"), ("llama", "Llama"), ("codegemma", "Gemma"), ("gemma", "Gemma"),
    ("mixtral", "Mistral"), ("ministral", "Mistral"), ("magistral", "Mistral"), ("devstral", "Mistral"),
    ("codestral", "Mistral"), ("pixtral", "Mistral"), ("mistral", "Mistral"),
    ("deepseek", "DeepSeek"), ("dflash", "DeepSeek"), ("phi", "Phi"), ("granite", "Granite"), ("gpt", "GPT"),
    ("olmo", "OLMo"), ("hunyuan", "Hunyuan"), ("falcon", "Falcon"), ("nemotron", "Nemotron"),
    ("command", "Command"), ("cohere", "Command"), ("aya", "Command"),
    ("smol", "SmolLM"), ("stablelm", "StableLM"), ("stablecode", "StableLM"),
    ("internlm", "InternLM"), ("exaone", "EXAONE"), ("seed", "Seed"), ("kimi", "Kimi"), ("minimax", "MiniMax"),
    ("minicpm", "MiniCPM"), ("ernie", "ERNIE"), ("dots", "dots"), ("apriel", "Apriel"), ("bailing", "Ling"),
    ("ling", "Ling"), ("openchat", "OpenChat"), ("vicuna", "Vicuna"), ("zephyr", "Zephyr"), ("solar", "Solar"),
    ("orion", "Orion"), ("jamba", "Jamba"), ("mamba", "Mamba"), ("rwkv", "RWKV"), ("arwkv", "RWKV"),
    ("arcee", "Arcee"), ("afm", "Arcee"), ("apertus", "Apertus"), ("arctic", "Arctic"), ("baichuan", "Baichuan"),
    ("bitnet", "BitNet"), ("bloom", "BLOOM"), ("chameleon", "Chameleon"), ("codeshell", "CodeShell"),
    ("cogvlm", "CogVLM"), ("dbrx", "DBRX"), ("deci", "Deci"), ("dream", "Dream"), ("grok", "Grok"),
    ("grove", "GroveMoE"), ("jais", "Jais"), ("laguna", "Laguna"), ("lfm", "LFM"), ("llada", "LLaDA"),
    ("maincoder", "Maincoder"), ("mellum", "Mellum"), ("mimo", "MiMo"), ("mpt", "MPT"), ("nanbeige", "Nanbeige"),
    ("openelm", "OpenELM"), ("pangu", "PanGu"), ("plamo", "PLaMo"), ("refact", "Refact"),
    ("smallthinker", "SmallThinker"), ("starcoder", "StarCoder"), ("step", "Step"), ("xverse", "XVERSE"),
    ("yi", "Yi"), ("plm", "PLM"), ("moonlight", "Kimi"),
];

const RESERVED_HUB_PATHS: &[&str] = &[
    "api", "datasets", "spaces", "models", "docs", "blog", "collections", "papers", "organizations", "settings",
    "join", "login", "pricing", "posts",
];

#[derive(Debug, Clone, PartialEq)]
pub struct ModelName {
    pub title: String,
    pub quant: String,
    pub badges: Vec<String>,
    pub author: Option<String>,
    pub repository: Option<String>,
    pub explicit_family: Option<String>,
    size_token: String,
}

/// Group-1 ranges of `(?:^|sep)(token)(?=$|sep)` over the whole string, as NSRegularExpression lists them.
/// The pattern consumes the trailing separator, so each search resumes at the end of the token itself.
fn token_matches(re: &Regex, s: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = 0;
    while at <= s.len() {
        let Some(c) = re.captures_at(s, at) else { break };
        let g = c.get(1).unwrap();
        out.push((g.start(), g.end()));
        at = if g.end() > at { g.end() } else { at + 1 };
        while at < s.len() && !s.is_char_boundary(at) {
            at += 1;
        }
    }
    out
}

fn boundary_hit(token: &str, s: &str) -> bool {
    Regex::new(&format!("(?i)(^|{SEP}){token}($|{SEP})")).unwrap().is_match(s)
}

fn cap(token: &str) -> String {
    let lower = token.to_lowercase();
    if let Some((_, a)) = ACRONYMS.iter().find(|(k, _)| *k == lower) {
        return (*a).to_owned();
    }
    let mut chars = token.chars();
    match chars.next() {
        Some(first) if first.is_lowercase() => first.to_uppercase().chain(chars).collect(),
        _ => token.to_owned(),
    }
}

impl ModelName {
    pub fn new(raw_name: &str) -> ModelName {
        Self::with(raw_name, None, None, None)
    }

    pub fn with(raw_name: &str, author: Option<String>, repository: Option<String>, explicit_family: Option<String>) -> ModelName {
        let mut s = raw_name.to_owned();
        for ext in [".gguf", ".safetensors"] {
            if s.to_lowercase().ends_with(ext) {
                s.truncate(s.len() - ext.len());
            }
        }
        s = MMPROJ.replace_all(&s, "").into_owned();
        s = SHARD.replace_all(&s, "").into_owned();

        let mut quant_token = String::new();
        let mut quant_start = s.len();
        if let Some(&(a, b)) = token_matches(&QUANT, &s).last() {
            quant_token = s[a..b].to_uppercase();
            quant_start = a;
        }
        let mut size_token = String::new();
        let mut size_start = None;
        for (a, b) in token_matches(&SIZE, &s) {
            if a < quant_start {
                size_token = s[a..b].to_uppercase();
                size_start = Some(a);
                break;
            }
        }
        let base = &s[..size_start.unwrap_or(quant_start)];

        let mut seen = HashSet::new();
        let clean_base: Vec<String> = base
            .split(['-', '_', ' '])
            .filter(|t| !t.is_empty())
            .filter(|t| !STRIP_FROM_BASE.contains(&t.to_lowercase().as_str()))
            .filter(|t| seen.insert(t.to_lowercase()))
            .map(cap)
            .collect();
        let title_parts: Vec<&str> =
            clean_base.iter().map(String::as_str).chain(std::iter::once(size_token.as_str())).filter(|t| !t.is_empty()).collect();
        let title = if title_parts.is_empty() {
            s.trim_matches(['-', '_', '.', ' ']).to_owned()
        } else {
            title_parts.join(" ")
        };

        let lower = s.to_lowercase();
        let title_lower = clean_base.join(" ").to_lowercase();
        let mut badges: Vec<String> = Vec::new();
        if size_token.contains("-A") || size_token.contains('X') || lower.contains("moe") || lower.contains("a3b") {
            badges.push("MoE".into());
        }
        let has_vl = boundary_hit("vl", &lower);
        if !has_vl && lower.contains("vision") {
            badges.push("Vision".into());
        }
        if boundary_hit("it", &lower) && !title_lower.contains("it") {
            badges.push("Instruct".into());
        }
        for (token, badge) in ATTR_BADGES {
            if lower.contains(token) && !title_lower.contains(token) && !badges.iter().any(|b| b == badge) {
                badges.push((*badge).into());
            }
        }
        ModelName { title, quant: quant_token, badges, author, repository, explicit_family, size_token }
    }

    pub fn repository_url(&self) -> Option<String> {
        self.repository.as_ref().filter(|r| !r.is_empty()).map(|r| format!("https://huggingface.co/{r}"))
    }

    pub fn display(&self) -> String {
        let mut s = self.title.clone();
        if let Some(a) = self.author.as_ref().filter(|a| !a.is_empty()) {
            s += &format!(" · {a}");
        }
        if !self.badges.is_empty() {
            s += &format!(" · {}", self.badges.join(" · "));
        }
        if !self.quant.is_empty() {
            s += &format!(" · {}", self.quant);
        }
        s
    }

    /// Total parameters in billions from the size label ("0.6B" → 0.6, "8x7B" → 56, "E4B" → 4, "70M" → 0.07).
    pub fn params_b(&self) -> Option<f64> {
        let mut token = self.size_token.to_uppercase();
        if let Some(a) = token.find("-A") {
            token.truncate(a);
        }
        if token.contains('-') {
            if let Some(total) = token.split('-').filter(|p| !p.is_empty()).last() {
                token = total.to_owned();
            }
        }
        let mut multiplier = 1.0;
        if let Some(x) = token.find('X') {
            if let Some(n) = swift_double(&token[..x]) {
                multiplier = n;
                token = token[x + 1..].to_owned();
            }
        }
        if let Some(rest) = token.strip_prefix('E') {
            token = rest.to_owned();
        }
        let millions = token.ends_with('M');
        let mut body = token.clone();
        body.pop();
        let value = swift_double(&body)?;
        Some(multiplier * value / if millions { 1000.0 } else { 1.0 })
    }

    pub fn family(&self) -> String {
        match &self.explicit_family {
            Some(f) if f != OTHER_FAMILY => f.clone(),
            _ => family_for_text(&self.title),
        }
    }
}

/// The family a picker groups under; merges a maker's generations and spellings.
pub fn family_for_text(text: &str) -> String {
    let lower = text.to_lowercase();
    let tokens: Vec<&str> = lower.split(|c: char| !c.is_alphabetic() && !c.is_numeric()).filter(|t| !t.is_empty()).collect();
    if tokens.contains(&"gpt") && tokens.contains(&"oss") {
        return "GPT-OSS".into();
    }
    for (key, name) in FAMILIES {
        let hit = if key.chars().count() <= 2 { tokens.contains(key) } else { tokens.iter().any(|t| t.starts_with(key)) };
        if hit {
            return (*name).into();
        }
    }
    OTHER_FAMILY.into()
}

/// Active parameters in billions from an A<n>B tag ("35B-A3B" → 3.0) or an active-total pair ("1B-7B" → 1).
pub fn active_params_b(name: &str) -> Option<f64> {
    if let Some(c) = ACTIVE.captures(name) {
        return swift_double(c.get(1)?.as_str());
    }
    let c = ACTIVE_TOTAL.captures(name)?;
    let value = swift_double(c.get(1)?.as_str())?;
    Some(if c.get(2)?.as_str().to_uppercase() == "M" { value / 1000.0 } else { value })
}

/// An A<n>B tag, an NxM expert count, or an explicit moe/oss marker.
pub fn looks_moe(name: &str) -> bool {
    let l = name.to_lowercase();
    MOE_TAG.is_match(&l) || EXPERTS.is_match(&l) || l.contains("moe") || l.contains("-oss") || l.contains("gpt-oss")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubRepo {
    pub author: String,
    /// Without the GGUF suffix, for titles.
    pub repo: String,
    /// The real name, for links.
    pub raw_repo: String,
}

/// Owner and repository of a model page or file on huggingface.co or a mirror (`base`, then hf-mirror.com).
pub fn parse_hugging_face_url(url_string: &str, base: Option<&Url>) -> Option<HubRepo> {
    let parsed = Url::parse(url_string.trim_matches([' ', '\t']))?;
    let url = hub::canonical(&parsed, base);
    if !hub::is_hub(&url) {
        return None;
    }
    let components = url.path_components();
    match components.iter().position(|c| matches!(c.as_str(), "resolve" | "blob" | "tree")) {
        Some(marker) if marker != 2 => return None,
        Some(_) => {}
        None if components.len() != 2 => return None,
        None => {}
    }
    let (author, raw_repo) = (components[0].clone(), components[1].clone());
    if RESERVED_HUB_PATHS.contains(&author.to_lowercase().as_str()) {
        return None;
    }
    let cleaned = GGUF_TAIL.replace_all(&raw_repo, "").into_owned();
    Some(HubRepo { author, repo: if cleaned.is_empty() { raw_repo.clone() } else { cleaned }, raw_repo })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles() {
        let n = ModelName::new("Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf");
        assert_eq!(n.title, "Qwen3 30B-A3B");
        assert_eq!(n.quant, "UD-Q4_K_XL");
        assert_eq!(n.badges, vec!["MoE", "Instruct"]);
        assert_eq!(n.params_b(), Some(30.0));
        assert_eq!(ModelName::new("Mixtral-8x7B-v0.1.Q5_K_M.gguf").params_b(), Some(56.0));
        assert_eq!(ModelName::new("gemma-3n-E4B-it-Q8_0").params_b(), Some(4.0));
    }
}
