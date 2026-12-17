// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Hugging Face endpoint: the mirror choice, and mapping hub addresses to and from a mirror.
//! Port of `Sources/Models/HubEndpoint.swift` (0.2.12).

use crate::url::Url;

pub const HUGGING_FACE: &str = "huggingface";
pub const HF_MIRROR: &str = "hf-mirror";
pub const CUSTOM: &str = "custom";
pub const HF_MIRROR_URL: &str = "https://hf-mirror.com";
pub const ENVIRONMENT_KEY: &str = "HF_ENDPOINT";

/// Where huggingface.co requests go instead, or None to use huggingface.co itself.
pub fn base(choice: Option<&str>, custom: Option<&str>, environment_value: Option<&str>) -> Option<Url> {
    match choice {
        Some(HF_MIRROR) => Url::parse(HF_MIRROR_URL),
        Some(CUSTOM) => valid_base(custom),
        _ => valid_base(environment_value),
    }
}

/// An http(s) address with a host and nothing after its path; anything else is ignored.
pub fn valid_base(text: Option<&str>) -> Option<Url> {
    let mut text = text?.trim().to_owned();
    if text.is_empty() {
        return None;
    }
    while text.ends_with('/') {
        text.pop();
    }
    let url = Url::parse(&text)?;
    let scheme = url.scheme.as_deref()?.to_lowercase();
    if scheme != "https" && scheme != "http" {
        return None;
    }
    if url.host.as_deref().map_or(true, str::is_empty) || url.query.is_some() || url.fragment.is_some() {
        return None;
    }
    if is_hub(&url) && url.path.is_empty() {
        return None;
    }
    Some(url)
}

pub fn is_hub(url: &Url) -> bool {
    matches!(url.host_lowercased().as_deref(), Some("huggingface.co") | Some("www.huggingface.co"))
}

/// `url` aimed at `base` when it is a huggingface.co address, unchanged otherwise.
pub fn resolve(url: &Url, base: Option<&Url>) -> Url {
    let Some(base) = base else { return url.clone() };
    if !is_hub(url) {
        return url.clone();
    }
    let mut parts = url.clone();
    parts.scheme = base.scheme.clone();
    parts.host = base.host.clone();
    parts.port = base.port;
    parts.user = base.user.clone();
    parts.password = base.password.clone();
    parts.path = format!("{}{}", base.path, url.path);
    parts
}

/// A link copied from hf-mirror.com or the chosen mirror, written back as its huggingface.co address.
pub fn canonical(url: &Url, base: Option<&Url>) -> Url {
    let mirror = Url::parse(HF_MIRROR_URL).expect("constant");
    for m in base.into_iter().chain(std::iter::once(&mirror)) {
        if url.host_lowercased() != m.host_lowercased() || url.port != m.port {
            continue;
        }
        let prefix = &m.path;
        if !url.path.starts_with(&format!("{prefix}/")) {
            continue;
        }
        let mut parts = url.clone();
        parts.path = url.path[prefix.len()..].to_owned();
        parts.scheme = Some("https".into());
        parts.host = Some("huggingface.co".into());
        parts.port = None;
        parts.user = None;
        parts.password = None;
        return parts;
    }
    url.clone()
}
